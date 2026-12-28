// Ticket 25: wide copy-block verify -- host policy tests (CPU only, no device).
#include "test_harness.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include "arcjet/token_constraint.h"
#include "copy_block.h"
#include "mtp_runner.h"
#include "prompt_lookup.h"

namespace {

using arcjet::models::qwen4::CopyBlockConfig;
using arcjet::models::qwen4::CopyBlockCostModel;
using arcjet::models::qwen4::CopyBlockPolicy;
using arcjet::models::qwen4::PromptLookupConfig;
using arcjet::models::qwen4::PromptLookupProposer;

CopyBlockConfig enabled_cfg(uint32_t max_len = 24u) {
  CopyBlockConfig c{};
  c.enabled = true;
  c.max_len = max_len;
  return c;
}

}  // namespace

ARCJET_TEST(copy_block_ladder_rungs_extension_thresholds_and_pick) {
  using namespace arcjet::models::qwen4;
  static_assert(kCopyLadderRungs == 9u, "ladder has 9 rungs (4..8, 12, 16, 24, 32)");
  ASSERT_EQ(kCopyLadderLen[0], 4u);
  ASSERT_EQ(kCopyLadderLen[1], 5u);
  ASSERT_EQ(kCopyLadderLen[2], 6u);
  ASSERT_EQ(kCopyLadderLen[3], 7u);
  ASSERT_EQ(kCopyLadderLen[4], 8u);
  ASSERT_EQ(kCopyLadderLen[5], 12u);
  ASSERT_EQ(kCopyLadderLen[6], 16u);
  ASSERT_EQ(kCopyLadderLen[7], 24u);
  ASSERT_EQ(kCopyLadderLen[8], 32u);
  // Rows verified = drafts + 1: 5, 6, 7, 8, 9, 13, 17, 25, 33.
  for (uint32_t i = 0; i < kCopyLadderRungs; ++i) {
    ASSERT_EQ(copy_rows_for_len(kCopyLadderLen[i]), kCopyLadderLen[i] + 1u);
    ASSERT_TRUE(copy_rows_for_len(kCopyLadderLen[i]) <= kCopyMaxRows);
  }
  ASSERT_EQ(copy_rows_for_len(4u), 5u);
  ASSERT_EQ(copy_rows_for_len(7u), 8u);
  ASSERT_EQ(copy_rows_for_len(8u), 9u);
  ASSERT_EQ(copy_rows_for_len(12u), 13u);
  ASSERT_EQ(copy_rows_for_len(16u), 17u);
  ASSERT_EQ(copy_rows_for_len(24u), 25u);
  ASSERT_EQ(copy_rows_for_len(32u), 33u);
  ASSERT_EQ(kCopyMaxRows, 33u);

  for (uint32_t i = 0; i < kCopyLadderRungs; ++i) {
    ASSERT_EQ(copy_ladder_index(kCopyLadderLen[i]), i);
  }
  ASSERT_EQ(copy_ladder_index(4u), 0u);
  ASSERT_EQ(copy_ladder_index(32u), 8u);
  for (uint32_t bad : {0u, 1u, 2u, 3u, 9u, 10u, 11u, 13u, 33u, 100u}) {
    ASSERT_EQ(copy_ladder_index(bad), kCopyLadderRungs);
  }

  // ceil(3 * len / 4)
  ASSERT_EQ(copy_min_extension(4u), 3u);
  ASSERT_EQ(copy_min_extension(5u), 4u);
  ASSERT_EQ(copy_min_extension(6u), 5u);
  ASSERT_EQ(copy_min_extension(7u), 6u);
  ASSERT_EQ(copy_min_extension(8u), 6u);
  ASSERT_EQ(copy_min_extension(12u), 9u);
  ASSERT_EQ(copy_min_extension(16u), 12u);
  ASSERT_EQ(copy_min_extension(24u), 18u);
  ASSERT_EQ(copy_min_extension(32u), 24u);

  // Not enough agreeing history -> no wide block.
  ASSERT_EQ(copy_pick_rung(2u, 100u, 32u), 0u);
  // Extension unlocks rungs one by one.
  ASSERT_EQ(copy_pick_rung(3u, 100u, 32u), 4u);
  ASSERT_EQ(copy_pick_rung(4u, 100u, 32u), 5u);
  ASSERT_EQ(copy_pick_rung(5u, 100u, 32u), 6u);
  ASSERT_EQ(copy_pick_rung(6u, 100u, 32u), 8u);  // 7 and 8 share threshold 6 -> largest wins
  ASSERT_EQ(copy_pick_rung(6u, 100u, 7u), 7u);
  ASSERT_EQ(copy_pick_rung(8u, 100u, 32u), 8u);
  ASSERT_EQ(copy_pick_rung(9u, 100u, 32u), 12u);
  ASSERT_EQ(copy_pick_rung(12u, 100u, 32u), 16u);
  ASSERT_EQ(copy_pick_rung(18u, 100u, 32u), 24u);
  ASSERT_EQ(copy_pick_rung(24u, 100u, 32u), 32u);
  ASSERT_EQ(copy_pick_rung(48u, 100u, 32u), 32u);
  // The continuation must be long enough for the rung (rung <= avail).
  ASSERT_EQ(copy_pick_rung(48u, 3u, 32u), 0u);
  ASSERT_EQ(copy_pick_rung(48u, 4u, 32u), 4u);
  ASSERT_EQ(copy_pick_rung(48u, 5u, 32u), 5u);
  ASSERT_EQ(copy_pick_rung(48u, 7u, 32u), 7u);
  ASSERT_EQ(copy_pick_rung(48u, 8u, 32u), 8u);
  ASSERT_EQ(copy_pick_rung(48u, 15u, 32u), 12u);
  ASSERT_EQ(copy_pick_rung(48u, 31u, 32u), 24u);
  // The cap limits the rung; a cap that is not a rung rounds down.
  ASSERT_EQ(copy_pick_rung(48u, 100u, 3u), 0u);
  ASSERT_EQ(copy_pick_rung(48u, 100u, 4u), 4u);
  ASSERT_EQ(copy_pick_rung(48u, 100u, 7u), 7u);
  ASSERT_EQ(copy_pick_rung(48u, 100u, 8u), 8u);
  ASSERT_EQ(copy_pick_rung(48u, 100u, 11u), 8u);
  ASSERT_EQ(copy_pick_rung(48u, 100u, 24u), 24u);
}

ARCJET_TEST(copy_block_extended_rungs_4_to_7_feasibility_and_graph_bounds) {
  using namespace arcjet::models::qwen4;
  // Every ladder rung must have a unique verified row count (M = len + 1) that fits the wide
  // buffer cap, so graph-slot lookup by M can never collide and no row writes past the arena.
  for (uint32_t i = 0; i < kCopyLadderRungs; ++i) {
    ASSERT_TRUE(kCopyLadderLen[i] >= 1u);
    ASSERT_TRUE(kCopyLadderLen[i] < kCopyMaxRows);
    if (i > 0) ASSERT_TRUE(kCopyLadderLen[i] > kCopyLadderLen[i - 1u]);
    for (uint32_t j = i + 1u; j < kCopyLadderRungs; ++j) {
      ASSERT_TRUE(copy_rows_for_len(kCopyLadderLen[i]) != copy_rows_for_len(kCopyLadderLen[j]));
    }
  }
  ASSERT_EQ(kCopyMaxLen, kCopyLadderLen[kCopyLadderRungs - 1u]);

  // Rungs 4..7: extension/avail/cap thresholds, policy selection at their own cap, telemetry slot,
  // and measured-cost update all work without crossing kCopyMaxRows.
  for (uint32_t len = 4u; len <= 7u; ++len) {
    const uint32_t idx = copy_ladder_index(len);
    ASSERT_EQ(idx, len - 4u);
    ASSERT_EQ(copy_min_extension(len), (3u * len + 3u) / 4u);
    ASSERT_EQ(copy_pick_rung(copy_min_extension(len), len, len), len);
    ASSERT_EQ(copy_pick_rung(copy_min_extension(len) - 1u, len, len),
              len == 4u ? 0u : len - 1u);
    ASSERT_TRUE(copy_rows_for_len(len) <= kCopyMaxRows);

    CopyBlockConfig cfg = enabled_cfg(len);
    cfg.gate_enabled = false;
    CopyBlockPolicy p(cfg);
    ASSERT_EQ(p.cap_len(), len);  // probation rounds down to the largest rung <= max_len
    const auto d = p.decide(copy_min_extension(len), len);
    ASSERT_EQ(d.len, len);
    ASSERT_EQ(d.rows, len + 1u);
    ASSERT_TRUE(d.rows <= kCopyMaxRows);
    p.observe_wide(len, len, len + 1u, 40.0 + static_cast<double>(len));
    ASSERT_EQ(p.rung_steps(idx), 1u);
    ASSERT_NEAR(p.rung_cost_ms(len), 40.0 + static_cast<double>(len), 1e-9);
  }

  // With the default probation cap (8) weaker extensions pick the new short rungs; strength 6
  // reaches rung 8 because 7 and 8 share min_extension 6 (7 is selected when avail or cap is 7).
  CopyBlockConfig c = enabled_cfg(24u);
  c.gate_enabled = false;
  CopyBlockPolicy p(c);
  ASSERT_EQ(p.cap_len(), 8u);
  ASSERT_EQ(p.decide(2u, 100u).len, 0u);
  ASSERT_EQ(p.decide(3u, 100u).len, 4u);
  ASSERT_EQ(p.decide(4u, 100u).len, 5u);
  ASSERT_EQ(p.decide(5u, 100u).len, 6u);
  ASSERT_EQ(p.decide(6u, 100u).len, 8u);
  ASSERT_EQ(p.decide(16u, 7u).len, 7u);

  // Think cap 6 now admits rungs 4/5/6 (previously it blocked every rung >= 8).
  CopyBlockPolicy think_p(enabled_cfg(24u));
  think_p.set_phase(CopyPhase::kThink);
  ASSERT_EQ(think_p.phase_draft_cap(CopyPhase::kThink), 6u);
  ASSERT_EQ(think_p.decide(3u, 100u).len, 4u);
  ASSERT_EQ(think_p.decide(4u, 100u).len, 5u);
  ASSERT_EQ(think_p.decide(5u, 100u).len, 6u);
  ASSERT_EQ(think_p.decide(100u, 100u).len, 6u);
}

ARCJET_TEST(copy_block_config_env_parsing_is_strict_and_default_on) {
  using namespace arcjet::models::qwen4;
  auto r = parse_copy_block_config(nullptr, nullptr, nullptr);
  ASSERT_TRUE(r.ok());
  ASSERT_TRUE(r.value().enabled);
  ASSERT_EQ(r.value().max_len, 24u);
  ASSERT_EQ(r.value().probation_len, 8u);
  ASSERT_TRUE(r.value().gate_enabled);
  // Ticket 22: recalibrated prior makes a 5% gate margin the measured-best safe default.
  ASSERT_NEAR(r.value().gate_margin, 0.05, 1e-12);

  r = parse_copy_block_config("1", nullptr, nullptr);
  ASSERT_TRUE(r.ok());
  ASSERT_TRUE(r.value().enabled);
  r = parse_copy_block_config("0", "32", "0");
  ASSERT_TRUE(r.ok());
  ASSERT_TRUE(!r.value().enabled);
  ASSERT_EQ(r.value().max_len, 32u);
  ASSERT_TRUE(!r.value().gate_enabled);
  for (const char* ok_len : {"4", "5", "6", "7", "8", "12", "16", "24", "32"}) {
    r = parse_copy_block_config("1", ok_len, "1");
    ASSERT_TRUE(r.ok());
  }

  // Ticket 22: ARCJET_COPY_BLOCK_PROBATION_LEN (ladder rung, <= max_len) and
  // ARCJET_COPY_BLOCK_GATE_MARGIN (strict decimal in [0, 10]) parse and validate strictly.
  r = parse_copy_block_config("1", "32", "1", "12", "0");
  ASSERT_TRUE(r.ok());
  ASSERT_EQ(r.value().probation_len, 12u);
  ASSERT_NEAR(r.value().gate_margin, 0.0, 1e-12);
  r = parse_copy_block_config("1", nullptr, nullptr, "4", "0.125");
  ASSERT_TRUE(r.ok());
  ASSERT_EQ(r.value().probation_len, 4u);
  ASSERT_NEAR(r.value().gate_margin, 0.125, 1e-12);
  r = parse_copy_block_config("1", nullptr, nullptr, "24", "10");
  ASSERT_TRUE(r.ok());
  ASSERT_NEAR(r.value().gate_margin, 10.0, 1e-12);
  r = parse_copy_block_config("1", nullptr, nullptr, "8", "0.05");
  ASSERT_TRUE(r.ok());
  ASSERT_NEAR(r.value().gate_margin, 0.05, 1e-12);
  // Default probation (8) with a smaller max_len rounds probation down to max_len.
  r = parse_copy_block_config("1", "4", nullptr, nullptr, nullptr);
  ASSERT_TRUE(r.ok());
  ASSERT_EQ(r.value().probation_len, 4u);
  // Explicit probation longer than max_len is a hard error.
  ASSERT_TRUE(!parse_copy_block_config("1", "8", nullptr, "12", nullptr).ok());
  for (const char* bad_prob : {"", "3", "9", "10", "13", "33", "0", "abc", "-8", "24 "}) {
    ASSERT_TRUE(!parse_copy_block_config("1", "32", nullptr, bad_prob, nullptr).ok());
  }
  for (const char* bad_margin : {"", "abc", "-0.1", " 0.1", "0.1 ", "1e-2", "nan", "11", "10.01",
                                 ".5", "1.", "0.1234567", "+0.1"}) {
    ASSERT_TRUE(!parse_copy_block_config("1", nullptr, nullptr, nullptr, bad_margin).ok());
  }

  // Anything else is a hard error, never a silent default.
  for (const char* bad : {"", "true", "on", "2", "yes", " 1"}) {
    ASSERT_TRUE(!parse_copy_block_config(bad, nullptr, nullptr).ok());
  }
  for (const char* bad : {"", "3", "9", "10", "13", "20", "31", "33", "0", "abc", "-8", "24 "}) {
    ASSERT_TRUE(!parse_copy_block_config("1", bad, nullptr).ok());
  }
  for (const char* bad : {"", "2", "off", "yes"}) {
    ASSERT_TRUE(!parse_copy_block_config("1", nullptr, bad).ok());
  }
}

ARCJET_TEST(copy_block_cost_model_reproduces_m4_profile_and_scales) {
  using arcjet::models::qwen4::CopyBlockCostModel;
  const CopyBlockCostModel m{};
  // The anchor: the saved M=4 stage profile sums to 68.504 ms (verification/v11-perf/09_w4_xe_v3_final.log).
  ASSERT_NEAR(m.predict_verify_ms(4u), 68.5, 0.5);
  // Ticket 22: recalibrated prior must match measured NAS wide-verify times within ~10-15%.
  // Measured anchors: M=5 = 73.2/74.7 ms (window 11 / window 09), M=17 = 235 ms (window 09 PART F:
  // rung 16, 17 rows, 13.8 ms/row); M=9 ~134 ms (rung-8 server logs 132-145 steady); M=13 185 and
  // M=25 325 / M=33 410 are extrapolated from the measured M=5..17 slope (~12.5 ms/row total).
  struct FitAnchor {
    uint32_t rows;
    double measured_ms;
  };
  const FitAnchor anchors[] = {{4u, 68.5},  {5u, 74.0},  {9u, 134.0}, {13u, 185.0},
                               {17u, 235.0}, {25u, 325.0}, {33u, 410.0}};
  for (const FitAnchor& a : anchors) {
    const double pred = m.predict_verify_ms(a.rows);
    const double rel_err = std::fabs(pred - a.measured_ms) / a.measured_ms;
    ASSERT_TRUE(rel_err <= 0.15);
  }
  ASSERT_NEAR(m.predict_verify_ms(17u), 235.0, 235.0 * 0.05);
  ASSERT_TRUE(m.predict_verify_ms(9u) > 120.0 && m.predict_verify_ms(9u) < 145.0);
  // Expected unique experts per layer: 8 of 256 per token, uniform random routing.
  ASSERT_NEAR(CopyBlockCostModel::unique_experts(4u), 30.14, 0.05);
  ASSERT_NEAR(CopyBlockCostModel::unique_experts(17u), 105.7, 0.2);
  ASSERT_NEAR(CopyBlockCostModel::unique_experts(33u), 164.9, 0.3);

  // Monotonic in rows, and the cost PER ROW falls as the weights are shared by more rows.
  double prev = 0.0;
  double prev_per_row = 1e9;
  for (uint32_t rows : {4u, 5u, 6u, 7u, 8u, 9u, 13u, 17u, 25u, 33u}) {
    const double t = m.predict_verify_ms(rows);
    ASSERT_TRUE(t > prev);
    ASSERT_TRUE(t / rows < prev_per_row);
    prev = t;
    prev_per_row = t / rows;
  }
  // Re-reading the dense weights ceil(rows / 5) times (chunked dispatch) is strictly worse.
  CopyBlockCostModel chunked = m;
  chunked.dense_single_pass = false;
  ASSERT_TRUE(chunked.predict_verify_ms(17u) > m.predict_verify_ms(17u) + 15.0);
  ASSERT_NEAR(chunked.predict_verify_ms(4u), m.predict_verify_ms(4u), 1e-9);
  // Correlated routing (copied tokens share experts) is cheaper than random routing.
  CopyBlockCostModel corr = m;
  corr.expert_reuse = 0.6;
  ASSERT_TRUE(corr.predict_verify_ms(17u) < m.predict_verify_ms(17u) - 30.0);
  // A slower assumed SIMT throughput only matters once the dense part is compute bound.
  CopyBlockCostModel slow = m;
  slow.dense_tflops = 0.75;
  ASSERT_NEAR(slow.predict_verify_ms(4u), m.predict_verify_ms(4u), 1e-9);
  ASSERT_TRUE(slow.predict_verify_ms(33u) > m.predict_verify_ms(33u));
  // The old unmeasured 1.5 TFLOPS prior under-predicted M=17 (~182 ms) by >20%.
  CopyBlockCostModel old{};
  old.dense_tflops = 1.5;
  ASSERT_NEAR(old.predict_verify_ms(17u), 181.6, 1.5);
  ASSERT_TRUE(old.predict_verify_ms(17u) < 235.0 * 0.85);

  // Replay rollback: measured ~7.5 ms at ~2.5 committed rows; grows ~1 ms per committed row.
  ASSERT_NEAR(m.predict_rollback_ms(3u), 7.7, 0.6);
  ASSERT_TRUE(m.predict_rollback_ms(20u) > m.predict_rollback_ms(3u) + 15.0);
  ASSERT_TRUE(m.predict_rollback_ms(20u) < 30.0);
}

ARCJET_TEST(copy_block_probation_widens_only_after_proven_wide_accepts) {
  using namespace arcjet::models::qwen4;
  CopyBlockPolicy p(enabled_cfg(24u));
  ASSERT_EQ(p.cap_len(), 8u);

  // Plenty of evidence (ext 100, avail 100) still starts at the probation cap.
  auto d = p.decide(100u, 100u);
  ASSERT_EQ(d.len, 8u);
  ASSERT_EQ(d.rows, 9u);

  // Ticket 22: a perfect (or at/above-probation) proven block widens by two rungs; a non-perfect
  // block below probation widens by one. 8/8 -> 16, 12/12 -> 24, 16/16 -> 24 (max_len cap).
  p.observe_wide(8u, 8u, 9u, 100.0);
  ASSERT_EQ(p.cap_len(), 16u);
  ASSERT_EQ(p.decide(100u, 100u).len, 16u);
  p.observe_wide(12u, 12u, 13u, 140.0);
  ASSERT_EQ(p.cap_len(), 24u);
  p.observe_wide(16u, 16u, 17u, 180.0);
  ASSERT_EQ(p.cap_len(), 24u);
  p.observe_wide(24u, 24u, 25u, 250.0);
  ASSERT_EQ(p.cap_len(), 24u);  // max_len = 24 stops here
  ASSERT_EQ(p.decide(100u, 100u).len, 24u);
  ASSERT_EQ(p.wide_steps(), 4u);

  // With max_len 32 the ladder continues to the last rung: 8/8 -> 16, 12/12 -> 24, 16/16 -> 32.
  CopyBlockPolicy q(enabled_cfg(32u));
  q.observe_wide(8u, 8u, 9u, 100.0);
  ASSERT_EQ(q.cap_len(), 16u);
  q.observe_wide(12u, 12u, 13u, 140.0);
  ASSERT_EQ(q.cap_len(), 24u);
  q.observe_wide(16u, 16u, 17u, 180.0);
  ASSERT_EQ(q.cap_len(), 32u);
  q.observe_wide(24u, 24u, 25u, 250.0);
  ASSERT_EQ(q.cap_len(), 32u);

  // Evidence (extension) still limits the rung below the cap.
  ASSERT_EQ(q.decide(9u, 100u).len, 12u);
  // 75 % accepted counts as proven; between 50 % and 75 % keeps the cap; < 50 % fails.
  CopyBlockPolicy r(enabled_cfg(24u));
  r.observe_wide(8u, 6u, 7u, 100.0);  // at probation length -> two-rung climb
  ASSERT_EQ(r.cap_len(), 16u);
  // A proven block below probation with a non-perfect acceptance climbs one rung only.
  CopyBlockPolicy r2(enabled_cfg(24u));
  r2.observe_wide(5u, 4u, 5u, 80.0);
  ASSERT_EQ(r2.cap_len(), 8u);  // probation 8 floor
  r2.observe_wide(7u, 6u, 7u, 100.0);  // 6/7 proven, len 7 < probation 8, not perfect -> +1
  ASSERT_EQ(r2.cap_len(), 8u);
  CopyBlockPolicy s(enabled_cfg(24u));
  s.observe_wide(8u, 5u, 6u, 100.0);  // 5/8: neither proven nor failed
  ASSERT_EQ(s.cap_len(), 8u);
  ASSERT_EQ(s.cooldown(), 0u);
}

ARCJET_TEST(copy_block_failure_drops_to_probation_and_cools_down_exponentially) {
  using namespace arcjet::models::qwen4;
  CopyBlockPolicy p(enabled_cfg(24u));
  p.observe_wide(8u, 8u, 9u, 100.0);
  ASSERT_EQ(p.cap_len(), 16u);
  p.observe_wide(12u, 12u, 13u, 140.0);
  ASSERT_EQ(p.cap_len(), 24u);

  // 2 of 16 accepted (< half): Ticket 22 drops the cap one rung below the failed block (16 -> 12,
  // floor probation 8) instead of resetting straight to probation, and cools down 4 narrow steps.
  p.observe_wide(16u, 2u, 3u, 180.0);
  ASSERT_EQ(p.cap_len(), 12u);
  ASSERT_EQ(p.cooldown(), 4u);
  ASSERT_EQ(p.wide_failures(), 1u);
  auto d = p.decide(100u, 100u);
  ASSERT_EQ(d.len, 0u);
  ASSERT_TRUE(std::strcmp(d.why, "cooldown") == 0);

  // Only narrow steps tick the cool-down.
  for (int i = 0; i < 3; ++i) p.observe_narrow(4u, 70.0);
  ASSERT_EQ(p.cooldown(), 1u);
  ASSERT_EQ(p.decide(100u, 100u).len, 0u);
  p.observe_narrow(4u, 70.0);
  ASSERT_EQ(p.cooldown(), 0u);
  ASSERT_EQ(p.decide(100u, 100u).len, 8u);

  // A second consecutive failure doubles the cool-down (8, 16, 32, capped at 32) and resets the
  // cap to probation (Ticket 22: cap 12 -> 8).
  p.observe_wide(8u, 0u, 1u, 100.0);
  ASSERT_EQ(p.cooldown(), 8u);
  ASSERT_EQ(p.consecutive_failures(), 2u);
  ASSERT_EQ(p.cap_len(), 8u);
  for (int i = 0; i < 8; ++i) p.observe_narrow(4u, 70.0);
  p.observe_wide(8u, 1u, 2u, 100.0);
  ASSERT_EQ(p.cooldown(), 16u);
  for (int i = 0; i < 16; ++i) p.observe_narrow(4u, 70.0);
  p.observe_wide(8u, 1u, 2u, 100.0);
  ASSERT_EQ(p.cooldown(), 32u);
  for (int i = 0; i < 32; ++i) p.observe_narrow(4u, 70.0);
  p.observe_wide(8u, 1u, 2u, 100.0);
  ASSERT_EQ(p.cooldown(), 32u);

  // A success clears the failure streak.
  for (int i = 0; i < 32; ++i) p.observe_narrow(4u, 70.0);
  p.observe_wide(8u, 8u, 9u, 100.0);
  ASSERT_EQ(p.consecutive_failures(), 0u);
  ASSERT_EQ(p.cap_len(), 16u);  // perfect block at probation -> two-rung climb
}

ARCJET_TEST(copy_block_cost_gate_compares_tokens_per_ms_with_narrow_baseline) {
  using namespace arcjet::models::qwen4;
  // Fast narrow baseline (5 tokens per 25 ms = 0.2 tok/ms): a ~110 ms wide block cannot win.
  {
    CopyBlockPolicy p(enabled_cfg());
    for (int i = 0; i < 3; ++i) p.observe_narrow(5u, 25.0);
    auto d = p.decide(100u, 100u);
    ASSERT_EQ(d.len, 0u);
    ASSERT_TRUE(std::strcmp(d.why, "gate") == 0);
  }
  // Slow baseline (1 token per 40 ms): the same wide block wins.
  {
    CopyBlockPolicy p(enabled_cfg());
    for (int i = 0; i < 3; ++i) p.observe_narrow(1u, 40.0);
    ASSERT_EQ(p.decide(100u, 100u).len, 8u);
  }
  // No baseline yet: the probation trial is allowed (nothing to compare against).
  {
    CopyBlockPolicy p(enabled_cfg());
    p.observe_narrow(4u, 25.0);  // a single narrow sample is not a baseline yet
    ASSERT_EQ(p.decide(100u, 100u).len, 8u);
  }
  // Gate switched off: probation alone decides.
  {
    CopyBlockConfig c = enabled_cfg();
    c.gate_enabled = false;
    CopyBlockPolicy p(c);
    for (int i = 0; i < 3; ++i) p.observe_narrow(5u, 25.0);
    ASSERT_EQ(p.decide(100u, 100u).len, 8u);
  }
  // A measured wide cost replaces the prior: a 500 ms wide step makes the next one lose the gate.
  {
    CopyBlockPolicy p(enabled_cfg());
    for (int i = 0; i < 3; ++i) p.observe_narrow(4u, 70.0);  // 17.5 ms/token
    ASSERT_EQ(p.decide(100u, 100u).len, 8u);
    p.observe_wide(8u, 8u, 9u, 500.0);
    ASSERT_NEAR(p.rung_cost_ms(8u), 500.0, 1e-9);
    ASSERT_EQ(p.decide(100u, 100u).len, 0u);
  }
  // Mediocre measured acceptance (5 of 8: neither proven nor failed) shrinks the expected emitted
  // tokens and flips the SAME decision through the gate, not through the failure cool-down.
  {
    CopyBlockPolicy good(enabled_cfg());
    CopyBlockPolicy mid(enabled_cfg());
    for (int i = 0; i < 3; ++i) {
      good.observe_narrow(4u, 70.0);
      mid.observe_narrow(4u, 70.0);
    }
    good.observe_wide(8u, 8u, 9u, 110.0);
    mid.observe_wide(8u, 5u, 6u, 110.0);
    ASSERT_TRUE(good.per_token_accept() > 0.95);
    ASSERT_TRUE(mid.per_token_accept() > 0.8 && mid.per_token_accept() < 0.92);
    ASSERT_TRUE(good.expected_emitted(8u) > 7.5);
    ASSERT_TRUE(mid.expected_emitted(8u) < 6.5);
    ASSERT_EQ(mid.cooldown(), 0u);
    ASSERT_TRUE(good.decide(100u, 100u).len > 0u);
    const auto d = mid.decide(100u, 100u);
    ASSERT_EQ(d.len, 0u);
    ASSERT_TRUE(std::strcmp(d.why, "gate") == 0);
  }
}

// Ticket 22: recalibrated prior + smooth calibration must admit a high-acceptance copy-block loop
// at a ~18 ms/tok narrow baseline while the old under-predicting prior rejected small rungs there.
ARCJET_TEST(t22_cost_gate_admits_high_acceptance_loop_and_prior_fixes_flake) {
  using namespace arcjet::models::qwen4;
  const CopyBlockCostModel model{};
  const CopyBlockPolicy p0(enabled_cfg(24u));

  // Sanity: the recalibrated prior predicts the measured rung-16 time (235 ms) within 5%.
  ASSERT_NEAR(model.predict_verify_ms(17u), 235.0, 12.0);

  // High-accept loop: narrow baseline 4 tokens / 72 ms = 18 ms/tok (prod neural MTP K=3 range).
  CopyBlockPolicy p(enabled_cfg(24u));
  for (int i = 0; i < 3; ++i) p.observe_narrow(4u, 72.0);
  ASSERT_NEAR(p.narrow_ms_per_token(), 18.0, 1e-9);
  // First candidate: probation cap 8, near-tie preference picks rung 8 and the gate passes.
  auto d = p.decide(24u, 24u);
  ASSERT_EQ(d.len, 8u);
  ASSERT_EQ(d.rows, 9u);
  ASSERT_TRUE(std::strcmp(d.why, "wide") == 0);

  // Simulate the measured loop: wide steps take the calibrated prior time (no rollback on accept).
  p.observe_wide(8u, 8u, 9u, model.predict_verify_ms(9u));
  ASSERT_NEAR(p.calibration(), 1.0, 0.02);
  d = p.decide(24u, 24u);  // cap widened 8 -> 16
  ASSERT_EQ(d.len, 16u);
  p.observe_wide(16u, 16u, 17u, model.predict_verify_ms(17u));
  d = p.decide(24u, 24u);  // cap widened 16 -> 24
  ASSERT_EQ(d.len, 24u);
  p.observe_wide(24u, 24u, 25u, model.predict_verify_ms(25u));
  ASSERT_EQ(p.decide(24u, 24u).len, 24u);

  // Why window 12 retry D5 (lookup_hit 6/25, 50.48 tok/s) vs window 14 E1 (14/33, 53.47 tok/s): at the same 18 ms/tok narrow baseline the
  // old 1.5-TFLOPS prior + 10% margin rejects rung 4 (score 0.0578 < 1.10/18 = 0.0611) and rung 24
  // (0.0547 < 0.0611) and sits on a razor-thin edge for rung 5/6 (~0.0612-0.0636) and rung 16
  // (~0.0609 < 0.0611), so whether a small/large rung was admitted flipped with calib/narrow noise.
  // The new prior + 5% margin admits every rung from 4 through 24 (scores 0.0597-0.0629 >= 1.05/18
  // = 0.0583) and rejects nothing profitable on a high-accept loop.
  auto expected_q = [](uint32_t len, double q) {
    return 1.0 + q * (1.0 - std::pow(q, static_cast<double>(len))) / (1.0 - q);
  };
  CopyBlockCostModel old_model{};
  old_model.dense_tflops = 1.5;
  const double old_threshold = (1.0 + 0.10) / 18.0;
  const double new_threshold = (1.0 + p0.config().gate_margin) / 18.0;
  for (uint32_t len : {4u, 24u}) {
    const double e_old = expected_q(len, 0.95);
    const double c_old = old_model.predict_verify_ms(copy_rows_for_len(len)) +
                         (1.0 - std::pow(0.95, static_cast<double>(len))) *
                             old_model.predict_rollback_ms(static_cast<uint32_t>(std::lround(e_old)));
    ASSERT_TRUE(e_old / c_old < old_threshold);  // old policy rejects this rung at 18 ms/tok
  }
  for (uint32_t len : {4u, 5u, 6u, 7u, 8u, 12u, 16u, 24u}) {
    const double e_new = expected_q(len, 0.98);
    const double c_new = model.predict_verify_ms(copy_rows_for_len(len)) +
                         (1.0 - std::pow(0.98, static_cast<double>(len))) *
                             model.predict_rollback_ms(static_cast<uint32_t>(std::lround(e_new)));
    ASSERT_TRUE(e_new / c_new >= new_threshold);  // new policy admits it
  }
  // Rung 32 stays gated at 18 ms/tok (matches maxlen24 default being the measured-best cap).
  const double e32 = expected_q(32u, 0.98);
  const double c32 = model.predict_verify_ms(33u) +
                     (1.0 - std::pow(0.98, 32u)) *
                         model.predict_rollback_ms(static_cast<uint32_t>(std::lround(e32)));
  ASSERT_TRUE(e32 / c32 < new_threshold);
}

// Ticket 22: calibration is bounded/smooth, and low-acceptance real-text candidates are rejected
// quickly by the gate (expected_emitted collapses) plus the failure cool-down.
ARCJET_TEST(t22_calibration_bounded_and_low_acceptance_rejected) {
  using namespace arcjet::models::qwen4;
  const CopyBlockCostModel model{};
  // One wildly slow observation (load spike / one-time graph record) is clamped to 2x and moves the
  // EMA by only 25% from 1.0 -> 1.25; the measured rung itself is still used for its own cost.
  CopyBlockPolicy spike(enabled_cfg(24u));
  for (int i = 0; i < 3; ++i) spike.observe_narrow(4u, 72.0);
  ASSERT_EQ(spike.decide(24u, 24u).len, 8u);
  spike.observe_wide(8u, 8u, 9u, 10000.0);
  ASSERT_TRUE(spike.calibration() >= 1.0 && spike.calibration() <= 1.3);
  ASSERT_NEAR(spike.rung_cost_ms(8u), 10000.0, 1e-9);
  ASSERT_EQ(spike.decide(24u, 24u).len, 0u);

  // Normal calibration stays within a few percent of 1.0 across measured rungs.
  CopyBlockPolicy calm(enabled_cfg(24u));
  for (int i = 0; i < 3; ++i) calm.observe_narrow(4u, 72.0);
  calm.observe_wide(8u, 8u, 9u, 134.0);
  calm.observe_wide(8u, 8u, 9u, 136.0);
  ASSERT_TRUE(calm.calibration() > 0.95 && calm.calibration() < 1.08);

  // Low-acceptance real text: a wide block accepts 1 of 8 (failure -> cooldown 4, <50% resets the
  // learned acceptance). After cool-down, the gate rejects both rung 4 and rung 8 at a fast narrow
  // baseline (18 ms/tok), so no further misfires cost time.
  CopyBlockPolicy low(enabled_cfg(24u));
  for (int i = 0; i < 3; ++i) low.observe_narrow(4u, 72.0);
  ASSERT_TRUE(low.decide(24u, 24u).len > 0u);
  low.observe_wide(8u, 1u, 2u, model.predict_verify_ms(9u) + model.predict_rollback_ms(2u));
  ASSERT_EQ(low.cooldown(), 4u);
  ASSERT_TRUE(low.per_token_accept() < 0.88);
  ASSERT_EQ(low.decide(24u, 24u).len, 0u);  // cooldown
  ASSERT_TRUE(std::strcmp(low.decide(24u, 24u).why, "cooldown") == 0);
  for (int i = 0; i < 4; ++i) low.observe_narrow(4u, 72.0);
  ASSERT_EQ(low.cooldown(), 0u);
  auto d = low.decide(24u, 24u);
  ASSERT_EQ(d.len, 0u);
  ASSERT_TRUE(std::strcmp(d.why, "gate") == 0);
  ASSERT_EQ(low.wide_failures(), 1u);

  // Even a non-failing mediocre block (5/8 accepted, 0.892 per-token prior) is rejected by the gate
  // at 18 ms/tok without waiting for a failure.
  CopyBlockPolicy mid(enabled_cfg(24u));
  for (int i = 0; i < 3; ++i) mid.observe_narrow(4u, 72.0);
  mid.observe_wide(8u, 5u, 6u, 110.0);
  ASSERT_EQ(mid.cooldown(), 0u);
  d = mid.decide(24u, 24u);
  ASSERT_EQ(d.len, 0u);
  ASSERT_TRUE(std::strcmp(d.why, "gate") == 0);
}

// Ticket 22: synthetic pp2048 loop scenario (1 vs 6 wide steps on identical flags). Six lookup
// candidates with a long extension all get admitted, reaching rungs 8/16/24 with no failures.
ARCJET_TEST(t22_synthetic_loop_admits_multiple_wide_steps) {
  using namespace arcjet::models::qwen4;
  const CopyBlockCostModel model{};
  CopyBlockPolicy p(enabled_cfg(24u));
  // 19 narrow neural steps emitted ~3.6 tok in ~72 ms on the synth pp2048 run -> ~20 ms/tok;
  // use 18 ms/tok (4 tok / 72 ms) as the conservative fast end of that range.
  for (int i = 0; i < 3; ++i) p.observe_narrow(4u, 72.0);

  uint64_t rung_hist[kCopyLadderRungs] = {};
  uint64_t wide = 0u;
  uint64_t emitted = 0u;
  for (int cand = 0; cand < 6; ++cand) {
    const auto d = p.decide(/*extension=*/24u, /*avail=*/24u);
    ASSERT_TRUE(d.len >= 4u);
    ASSERT_EQ(std::strcmp(d.why, "wide"), 0);
    ++wide;
    ++rung_hist[copy_ladder_index(d.len)];
    emitted += d.len + 1u;
    // Measured step time = calibrated prior verify (no rejection on the loop).
    p.observe_wide(d.len, d.len, d.len + 1u, model.predict_verify_ms(d.rows));
  }
  ASSERT_EQ(wide, 6u);
  ASSERT_EQ(p.wide_failures(), 0u);
  ASSERT_EQ(p.cooldown(), 0u);
  ASSERT_TRUE(rung_hist[copy_ladder_index(8u)] >= 1u);
  ASSERT_TRUE(rung_hist[copy_ladder_index(16u)] >= 1u);
  ASSERT_TRUE(rung_hist[copy_ladder_index(24u)] >= 1u);
  ASSERT_TRUE(emitted >= 6u * 17u);  // after rung 24 is reached each step emits ~25 tokens
}

// Ticket 22: sampled and greedy requests share the same CopyBlockPolicy decisions and exact
// verification contract; a rejection only changes policy state, never the emitted tokens.
ARCJET_TEST(t22_sampled_greedy_policy_shared_and_rejection_only_costs) {
  using namespace arcjet::models::qwen4;
  // Greedy and sampled verification agree bit-for-bit for a deterministic proposal.
  const uint32_t K = 8u;
  uint32_t draft[16] = {};
  uint32_t target[17] = {};
  for (uint32_t i = 0; i < K; ++i) draft[i] = 100u + i;
  for (uint32_t i = 0; i <= K; ++i) target[i] = (i == 5u) ? 777u : (100u + i);
  uint32_t em_g[17] = {}, em_s[17] = {};
  uint32_t n_g = 0u, n_s = 0u;
  const uint32_t acc_g = verify_copy_block_greedy(draft, K, target, em_g, &n_g, nullptr);
  const uint32_t acc_s = verify_copy_block_sampled(draft, K, target, em_s, &n_s, nullptr);
  ASSERT_EQ(acc_g, 5u);
  ASSERT_EQ(acc_s, 5u);
  ASSERT_EQ(n_g, 6u);
  ASSERT_EQ(n_s, 6u);
  for (uint32_t i = 0; i < n_g; ++i) ASSERT_EQ(em_g[i], em_s[i]);

  // Policy has no mode input: the same decisions and observations apply to greedy and sampled.
  CopyBlockConfig c = enabled_cfg(24u);
  CopyBlockPolicy greedy(c);
  CopyBlockPolicy sampled(c);
  for (int i = 0; i < 3; ++i) {
    greedy.observe_narrow(4u, 72.0);
    sampled.observe_narrow(4u, 72.0);
  }
  const auto dg = greedy.decide(24u, 24u);
  const auto ds = sampled.decide(24u, 24u);
  ASSERT_EQ(dg.len, ds.len);
  ASSERT_EQ(dg.rows, ds.rows);
  // A rejected wide block (5/8) costs rollback + cooldown and drops the prior; emitted tokens from
  // verify were exact above. The next decision is identical for both modes.
  greedy.observe_wide(K, acc_g, n_g, 170.0);
  sampled.observe_wide(K, acc_s, n_s, 170.0);
  ASSERT_EQ(greedy.cooldown(), sampled.cooldown());
  ASSERT_EQ(greedy.cooldown(), 0u);  // 5/8 is >= half, not a failure cool-down
  ASSERT_EQ(greedy.cap_len(), sampled.cap_len());
  ASSERT_EQ(greedy.decide(24u, 24u).len, sampled.decide(24u, 24u).len);
}

ARCJET_TEST(copy_block_policy_reset_forgets_the_previous_request) {
  using namespace arcjet::models::qwen4;
  CopyBlockPolicy p(enabled_cfg());
  for (int i = 0; i < 3; ++i) p.observe_narrow(4u, 70.0);
  p.observe_wide(8u, 8u, 9u, 100.0);
  p.observe_wide(12u, 1u, 2u, 140.0);
  ASSERT_TRUE(p.cooldown() > 0u);
  p.reset_request();
  ASSERT_EQ(p.cap_len(), 8u);
  ASSERT_EQ(p.cooldown(), 0u);
  ASSERT_EQ(p.consecutive_failures(), 0u);
  ASSERT_EQ(p.narrow_samples(), 0u);
  ASSERT_EQ(p.wide_steps(), 0u);
  ASSERT_EQ(p.rung_steps(0u), 0u);

  // Disabled policy never goes wide (deploy #5: the default config is enabled, so say it).
  CopyBlockConfig off_cfg{};
  off_cfg.enabled = false;
  CopyBlockPolicy off(off_cfg);
  auto d = off.decide(100u, 100u);
  ASSERT_EQ(d.len, 0u);
  ASSERT_TRUE(std::strcmp(d.why, "disabled") == 0);
}

ARCJET_TEST(copy_block_greedy_verify_matches_verify_draft_greedy_for_every_wide_k) {
  using namespace arcjet::models::qwen4;
  std::mt19937 rng(25u);
  for (uint32_t K : {1u, 4u, 5u, 6u, 7u, 8u, 12u, 16u, 24u, 32u}) {
    for (uint32_t reject_at = 0u; reject_at <= K; ++reject_at) {  // K == full accept
      std::vector<uint32_t> draft(K), argmax(K + 1u);
      for (auto& t : draft) t = rng() % 1000u;
      for (uint32_t i = 0; i < K; ++i) argmax[i] = draft[i];
      argmax[K] = rng() % 1000u;
      if (reject_at < K) argmax[reject_at] = (draft[reject_at] + 1u) % 1000u;
      // Rows after the rejection are garbage (they were computed from a wrong prefix).
      for (uint32_t i = reject_at + 1u; i <= K; ++i) argmax[i] = rng() % 1000u;

      const auto ref = verify_draft_greedy(draft, argmax);
      uint32_t emitted[kCopyMaxRows] = {};
      uint32_t emitted_n = 0u;
      const uint32_t acc =
          verify_copy_block_greedy(draft.data(), K, argmax.data(), emitted, &emitted_n);
      ASSERT_EQ(acc, ref.accepted_count);
      ASSERT_EQ(acc, reject_at);
      ASSERT_EQ(static_cast<size_t>(emitted_n), ref.emitted_tokens.size());
      for (uint32_t i = 0; i < emitted_n; ++i) ASSERT_EQ(emitted[i], ref.emitted_tokens[i]);
    }
  }
}

// ---------------------------------------------------------------------------------------------
// PromptLookupProposer::propose_long
// ---------------------------------------------------------------------------------------------

namespace {
PromptLookupConfig long_cfg() {
  PromptLookupConfig c{};
  c.enabled = true;
  c.min_ngram = 4u;
  c.max_ngram = 4u;
  c.min_draft = 1u;
  return c;
}

void feed(PromptLookupProposer& p, const std::vector<uint32_t>& v) {
  p.feed_tokens(v.data(), v.size());
}
}  // namespace

ARCJET_TEST(propose_long_prefers_longest_backward_extension_over_recency) {
  PromptLookupProposer p(long_cfg());
  // Older region R1: [5, 9, 9, 50, 51, 1, 2, 3, 4] then a 40-token continuation 101..140.
  // Newer region R2: [7, 60, 61, 62, 1, 2, 3, 4] then 201..240.
  // Current tail:    [8, 9, 9, 50, 51, 1, 2, 3] + cur_token 4.
  std::vector<uint32_t> h = {5, 9, 9, 50, 51, 1, 2, 3, 4};
  for (uint32_t i = 101; i <= 140; ++i) h.push_back(i);
  for (uint32_t t : {7u, 60u, 61u, 62u, 1u, 2u, 3u, 4u}) h.push_back(t);
  for (uint32_t i = 201; i <= 240; ++i) h.push_back(i);
  for (uint32_t t : {8u, 9u, 9u, 50u, 51u, 1u, 2u, 3u}) h.push_back(t);
  feed(p, h);

  uint32_t out[32] = {};
  uint32_t ext = 0u, n = 0u;
  const uint32_t got = p.propose_long(4u, 32u, out, &ext, &n);
  ASSERT_EQ(got, 32u);
  ASSERT_EQ(n, 4u);
  // R1 agrees on 4 (the 4-gram) + 4 more tokens (51, 50, 9, 9) = 8; R2 agrees on only 4.
  ASSERT_EQ(ext, 8u);
  for (uint32_t j = 0; j < 32u; ++j) ASSERT_EQ(out[j], 101u + j);
}

ARCJET_TEST(propose_long_follows_the_true_source_after_its_ngrams_left_the_mru_bucket) {
  // A templated file: header H (8 unique tokens) then 12 functions of 12 shared template tokens plus
  // 2 function-specific tokens. Every template 4-gram occurs in all 12 functions (more than the 8
  // MRU ways), so the oldest occurrences are no longer in the bucket.
  std::vector<uint32_t> prompt;
  for (uint32_t i = 0; i < 8u; ++i) prompt.push_back(1000u + i);
  auto func = [](uint32_t f) {
    std::vector<uint32_t> v;
    for (uint32_t t = 0; t < 12u; ++t) v.push_back(300u + t);
    v.push_back(5000u + 2u * f);
    v.push_back(5001u + 2u * f);
    return v;
  };
  for (uint32_t f = 0; f < 12u; ++f) {
    for (uint32_t t : func(f)) prompt.push_back(t);
  }

  // The answer copies the file verbatim. Walk it: the header 4-grams are unique, so the first call
  // anchors on the true source; then keep calling at template positions inside function 1.
  std::vector<uint32_t> hist = prompt;
  std::vector<uint32_t> answer;
  for (uint32_t i = 0; i < 8u; ++i) answer.push_back(1000u + i);
  for (uint32_t f = 0; f < 3u; ++f) {
    for (uint32_t t : func(f)) answer.push_back(t);
  }

  PromptLookupProposer p(long_cfg());
  auto call_at = [&](PromptLookupProposer& pr, size_t pos, uint32_t* out, uint32_t* ext) {
    // history = prompt + answer[0..pos), current token = answer[pos]
    std::vector<uint32_t> h = prompt;
    h.insert(h.end(), answer.begin(), answer.begin() + static_cast<std::ptrdiff_t>(pos));
    pr.sync_to_history(h.data(), h.size());
    return pr.propose_long(answer[pos], 24u, out, ext, nullptr);
  };
  uint32_t out[24] = {};
  uint32_t ext = 0u;
  // Anchor: at the end of the header the 4-gram is unique to the prompt's header.
  ASSERT_TRUE(call_at(p, 7u, out, &ext) >= 8u);
  ASSERT_EQ(out[0], 300u);  // function 0 of the prompt follows the header

  // Inside the copy of function 1 (offset 14 + 5 of the answer's body).
  const size_t body = 8u;                      // answer index of function 0's first token
  const size_t pos = body + 14u + 5u;          // 6th token of function 1
  const uint32_t got = call_at(p, pos, out, &ext);
  ASSERT_EQ(got, 24u);
  // True continuation = the prompt's function 1 from offset 6, then function 2...
  const size_t src = 8u + 14u + 5u;            // prompt index of the same token
  for (uint32_t j = 0; j < 24u; ++j) ASSERT_EQ(out[j], prompt[src + 1u + j]);

  // Control: a proposer with no anchor sees a bucket that has lost function 1 and proposes a
  // different function's continuation (the function-specific tokens differ).
  PromptLookupProposer fresh(long_cfg());
  uint32_t out2[24] = {};
  uint32_t ext2 = 0u;
  const uint32_t got2 = call_at(fresh, pos, out2, &ext2);
  ASSERT_TRUE(got2 > 0u);
  bool identical = true;
  for (uint32_t j = 0; j < std::min(got2, 24u); ++j) {
    if (out2[j] != out[j]) identical = false;
  }
  ASSERT_TRUE(!identical);
}

ARCJET_TEST(propose_long_breaks_extension_ties_by_continuation_then_recency) {
  PromptLookupProposer p(long_cfg());
  // Two candidates with the same extension (4). R1 (older) has a 30-token continuation, R2 (newer)
  // only 15 (201..210, 9, 1, 2, 3 and the current token 4).
  std::vector<uint32_t> h = {1, 2, 3, 4, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110,
                             7, 1, 2, 3, 4, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210,
                             9, 1, 2, 3};
  feed(p, h);
  uint32_t out[32] = {};
  uint32_t ext = 0u;

  // max_len 32: more continuation wins -> the older R1 (30 tokens, then the current token 4).
  uint32_t got = p.propose_long(4u, 32u, out, &ext, nullptr);
  ASSERT_EQ(ext, 4u);
  ASSERT_EQ(got, 30u);
  ASSERT_EQ(out[0], 101u);
  ASSERT_EQ(out[9], 110u);
  ASSERT_EQ(out[10], 7u);
  ASSERT_EQ(out[29], 4u);  // the current token is part of the sequence the match continues into

  // max_len 8: both candidates supply 8 tokens -> the newer R2 wins on recency.
  got = p.propose_long(4u, 8u, out, &ext, nullptr);
  ASSERT_EQ(got, 8u);
  ASSERT_EQ(out[0], 201u);
  ASSERT_EQ(out[7], 208u);

  // max_len 15 is exactly what R2 can give; R1 can give 15 as well -> recency again.
  got = p.propose_long(4u, 15u, out, &ext, nullptr);
  ASSERT_EQ(got, 15u);
  ASSERT_EQ(out[0], 201u);
}

ARCJET_TEST(propose_long_caps_extension_misses_cleanly_and_leaves_propose_untouched) {
  PromptLookupProposer p(long_cfg());
  // A period-5 repetition: every candidate extends far; the count is capped at kMaxExtension.
  std::vector<uint32_t> h;
  for (int r = 0; r < 40; ++r) {
    for (uint32_t t : {11u, 12u, 13u, 14u, 15u}) h.push_back(t);
  }
  h.pop_back();  // ...11 12 13 14 | cur_token 15
  feed(p, h);
  uint32_t out[32] = {};
  uint32_t ext = 0u;
  // The 8-way bucket keeps the 8 newest occurrences (starts 191, 186, ..., 156); the older ones
  // supply a full 32-token continuation, so `max_len` (32) is reached on the extension tie.
  const uint32_t got = p.propose_long(15u, 32u, out, &ext, nullptr);
  ASSERT_EQ(got, 32u);
  ASSERT_EQ(ext, PromptLookupProposer::kMaxExtension);
  ASSERT_EQ(out[0], 11u);
  ASSERT_EQ(out[1], 12u);
  ASSERT_EQ(out[4], 15u);  // period-5 continuation 11, 12, 13, 14, 15, ...

  // Miss: a token sequence never seen before.
  uint32_t ext2 = 99u, n2 = 99u;
  ASSERT_EQ(p.propose_long(7777u, 32u, out, &ext2, &n2), 0u);
  ASSERT_EQ(ext2, 0u);
  ASSERT_EQ(n2, 0u);

  // The narrow `propose` is unaffected: same answer before and after a long query.
  PromptLookupProposer a(long_cfg());
  PromptLookupProposer b(long_cfg());
  feed(a, h);
  feed(b, h);
  uint32_t oa[4] = {}, ob[4] = {};
  uint32_t na = 0u, nb = 0u;
  (void)b.propose_long(15u, 32u, out, &ext, nullptr);
  const uint32_t ga = a.propose(15u, 4u, oa, &na);
  const uint32_t gb = b.propose(15u, 4u, ob, &nb);
  ASSERT_EQ(ga, gb);
  ASSERT_EQ(na, nb);
  for (uint32_t i = 0; i < ga; ++i) ASSERT_EQ(oa[i], ob[i]);

  // Disabled -> 0.
  PromptLookupConfig off = long_cfg();
  off.enabled = false;
  PromptLookupProposer c(off);
  feed(c, h);
  ASSERT_EQ(c.propose_long(15u, 32u, out, &ext, nullptr), 0u);
}

ARCJET_TEST(propose_long_never_reads_outside_the_ring_window) {
  PromptLookupProposer p(long_cfg());
  // Longer than the 524K ring: the oldest tokens are gone. The newest region must still match and
  // its backward extension must stop at the window edge, never read stale slots.
  std::vector<uint32_t> h;
  h.reserve(540100u);
  std::mt19937 rng(7u);
  for (uint32_t i = 0; i < 540000u; ++i) h.push_back(1000u + (rng() % 50000u));
  // Plant a copyable 40-token region near the end, and repeat its start as the current tail.
  std::vector<uint32_t> region;
  for (uint32_t i = 0; i < 40u; ++i) region.push_back(70000u + i);
  h.insert(h.end(), region.begin(), region.end());
  for (uint32_t i = 0; i < 30u; ++i) h.push_back(1000u + (rng() % 50000u));
  h.insert(h.end(), region.begin(), region.begin() + 10);
  feed(p, h);
  uint32_t out[32] = {};
  uint32_t ext = 0u;
  const uint32_t got = p.propose_long(region[10], 32u, out, &ext, nullptr);
  ASSERT_EQ(got, 32u);
  for (uint32_t j = 0; j < 29u; ++j) ASSERT_EQ(out[j], region[11u + j]);  // region[11..39]
  ASSERT_EQ(ext, 11u);  // 10 fed tokens + the current one; the token before them differs
}

// ---------------------------------------------------------------------------------------------
// Ticket 23: prompt-lookup long-candidate ranking (usable projected length over max strict ext).
// ---------------------------------------------------------------------------------------------
namespace {

uint32_t alt_loop_tok(size_t pos) noexcept {
  return (pos % 2u == 0u) ? 82u : 484u;
}

// Exact mirror of the pre-Ticket-23 `propose_long` filter: keep only candidates tied for the
// absolute maximum (tol, strict) backward extension and return the largest `take` among them.
// On an alternating loop the newest occurrence is the unique max-extension candidate, with a tiny
// `avail`; this returns that small take to prove the old ranking cannot unlock a wide rung early.
uint32_t old_propose_long_alt_take(size_t hist_len, uint32_t max_len) {
  const size_t n = 4u;
  const uint32_t cur = alt_loop_tok(hist_len);
  uint32_t query[4] = {alt_loop_tok(hist_len - 3u), alt_loop_tok(hist_len - 2u),
                       alt_loop_tok(hist_len - 1u), cur};
  uint32_t max_tol = 0u;
  uint32_t max_strict = 0u;
  uint32_t old_take = 0u;
  for (size_t m = 0u; m + n <= hist_len; ++m) {
    bool exact = true;
    for (size_t i = 0u; i < n; ++i) {
      if (alt_loop_tok(m + i) != query[i]) {
        exact = false;
        break;
      }
    }
    if (!exact) continue;
    uint32_t strict = 4u;
    uint32_t tol = 4u;
    bool skipped = false;
    bool in_strict = true;
    for (uint32_t k = 4u; k < PromptLookupProposer::kMaxExtension; ++k) {
      if (m + n - 1u < k || hist_len < k) break;
      const size_t pc = m + n - 1u - k;
      const size_t pq = hist_len - k;
      if (alt_loop_tok(pc) == alt_loop_tok(pq)) {
        ++tol;
        if (in_strict) ++strict;
      } else if (!skipped) {
        skipped = true;
        in_strict = false;
      } else {
        break;
      }
    }
    const uint32_t avail = static_cast<uint32_t>((hist_len + 1u) - (m + n));
    const uint32_t take = std::min(avail, max_len);
    if (tol > max_tol || (tol == max_tol && strict > max_strict)) {
      max_tol = tol;
      max_strict = strict;
      old_take = take;
    } else if (tol == max_tol && strict == max_strict) {
      old_take = std::max(old_take, take);
    }
  }
  return old_take;
}

// Pre-Ticket-23 narrow `propose()` filter: max strict extension first; return max take among ties.
uint32_t old_propose_alt_take(size_t hist_len, uint32_t max_draft) {
  const size_t n = 4u;
  const uint32_t cur = alt_loop_tok(hist_len);
  uint32_t query[4] = {alt_loop_tok(hist_len - 3u), alt_loop_tok(hist_len - 2u),
                       alt_loop_tok(hist_len - 1u), cur};
  uint32_t max_ext = 0u;
  uint32_t old_take = 0u;
  for (size_t m = 0u; m + n <= hist_len; ++m) {
    bool exact = true;
    for (size_t i = 0u; i < n; ++i) {
      if (alt_loop_tok(m + i) != query[i]) {
        exact = false;
        break;
      }
    }
    if (!exact) continue;
    uint32_t ext = 4u;
    for (uint32_t k = 4u; k < PromptLookupProposer::kMaxExtension; ++k) {
      if (m + n - 1u < k || hist_len < k) break;
      if (alt_loop_tok(m + n - 1u - k) != alt_loop_tok(hist_len - k)) break;
      ++ext;
    }
    const uint32_t avail = static_cast<uint32_t>((hist_len + 1u) - (m + n));
    const uint32_t take = std::min(avail, max_draft);
    if (take == 0u) continue;
    if (ext > max_ext) {
      max_ext = ext;
      old_take = take;
    } else if (ext == max_ext) {
      old_take = std::max(old_take, take);
    }
  }
  return old_take;
}

}  // namespace

ARCJET_TEST(t23_propose_long_alternating_loop_unlocks_long_continuation_early) {
  using namespace arcjet::models::qwen4;
  // Window-18 regression: [82, 484, 82, 484, ...] after only ~25-35 loop tokens. The old ranking
  // kept only the newest max-extension occurrence (take <= 2, no rung 4), so copy-block declined
  // until strict extension hit the 64 cap (~65 tokens). Ranking by projected usable length must
  // return a long usable continuation with a real strict backward extension much earlier.
  for (size_t hist_len : {size_t(25), size_t(30), size_t(35)}) {
    PromptLookupProposer p(long_cfg());
    std::vector<uint32_t> h(hist_len);
    for (size_t i = 0u; i < hist_len; ++i) h[i] = alt_loop_tok(i);
    feed(p, h);
    const uint32_t cur = alt_loop_tok(hist_len);
    uint32_t out[32] = {};
    uint32_t ext = 0u;
    uint32_t n = 0u;
    const uint32_t got = p.propose_long(cur, 24u, out, &ext, &n);
    const uint32_t old_take = old_propose_long_alt_take(hist_len, 24u);

    ASSERT_EQ(n, 4u);
    ASSERT_TRUE(old_take < 4u);  // old max-tol/strict ranking could not even unlock rung 4
    ASSERT_TRUE(got >= (hist_len == 25u ? 12u : 16u));
    ASSERT_TRUE(ext >= 12u);
    ASSERT_TRUE(ext >= copy_min_extension(8u));
    for (uint32_t j = 0u; j < got; ++j) {
      ASSERT_EQ(out[j], alt_loop_tok(hist_len + 1u + j));  // exact ring/loop continuation
    }
  }
}

ARCJET_TEST(t23_propose_short_alternating_loop_returns_full_draft_early) {
  using namespace arcjet::models::qwen4;
  // The narrow `propose()` path had the same max-extension bottleneck: the newest occurrence has
  // avail=2 and shadows older occurrences that can supply the full 4-token draft.
  PromptLookupProposer p(long_cfg());
  const size_t hist_len = 20u;
  std::vector<uint32_t> h(hist_len);
  for (size_t i = 0u; i < hist_len; ++i) h[i] = alt_loop_tok(i);
  feed(p, h);
  const uint32_t cur = alt_loop_tok(hist_len);
  ASSERT_EQ(old_propose_alt_take(hist_len, 4u), 2u);
  uint32_t out[4] = {};
  uint32_t mn = 0u;
  const uint32_t got = p.propose(cur, 4u, out, &mn);
  ASSERT_EQ(got, 4u);
  ASSERT_EQ(mn, 4u);
  for (uint32_t j = 0u; j < 4u; ++j) ASSERT_EQ(out[j], alt_loop_tok(hist_len + 1u + j));
  // Single-candidate non-repetitive text still proposes its exact continuation.
  PromptLookupProposer q(long_cfg());
  std::vector<uint32_t> uniq;
  for (uint32_t i = 0u; i < 80u; ++i) uniq.push_back(10000u + i * 3u);
  uniq.push_back(10u);
  uniq.push_back(20u);
  uniq.push_back(30u);
  uniq.push_back(40u);
  for (uint32_t i = 0u; i < 12u; ++i) uniq.push_back(50000u + i);
  feed(q, uniq);
  // Tail [10,20,30] + cur=40 matches only the planted 4-gram.
  q.feed_token(10u);
  q.feed_token(20u);
  q.feed_token(30u);
  uint32_t out2[4] = {};
  ASSERT_EQ(q.propose(40u, 4u, out2, &mn), 4u);
  ASSERT_EQ(mn, 4u);
  for (uint32_t j = 0u; j < 4u; ++j) ASSERT_EQ(out2[j], 50000u + j);
}

ARCJET_TEST(t23_propose_long_non_repetitive_misses_and_deterministic_tie_break) {
  using namespace arcjet::models::qwen4;
  // 1. Non-repetitive history: unseen suffix -> zero proposal (no false matches).
  PromptLookupProposer p(long_cfg());
  std::vector<uint32_t> uniq;
  uniq.reserve(220u);
  for (uint32_t i = 0u; i < 200u; ++i) uniq.push_back(30000u + i * 7u);
  // Plant exactly one exact 4-gram with a known continuation, plus unrelated tail.
  uniq.push_back(10u);
  uniq.push_back(20u);
  uniq.push_back(30u);
  uniq.push_back(40u);
  for (uint32_t i = 0u; i < 12u; ++i) uniq.push_back(60000u + i);
  for (uint32_t i = 0u; i < 16u; ++i) uniq.push_back(80000u + i * 5u);
  uniq.push_back(10u);
  uniq.push_back(20u);
  uniq.push_back(30u);
  feed(p, uniq);
  uint32_t out[32] = {};
  uint32_t ext = 99u;
  uint32_t n = 99u;
  ASSERT_EQ(p.propose_long(999999u, 24u, out, &ext, &n), 0u);
  ASSERT_EQ(ext, 0u);
  ASSERT_EQ(n, 0u);
  const uint32_t got = p.propose_long(40u, 24u, out, &ext, &n);
  ASSERT_EQ(got, 24u);
  ASSERT_EQ(n, 4u);
  const size_t cont_start = 200u + 4u;  // continuation after the planted [10,20,30,40]
  for (uint32_t j = 0u; j < got; ++j) ASSERT_EQ(out[j], uniq[cont_start + j]);
  // Repeat call and a separately fed proposer must be byte-for-byte deterministic (follow anchor
  // from the first local selection must not change the ranked answer).
  uint32_t out_b[32] = {};
  uint32_t ext_b = 0u, n_b = 0u;
  ASSERT_EQ(p.propose_long(40u, 24u, out_b, &ext_b, &n_b), got);
  ASSERT_EQ(ext_b, ext);
  ASSERT_EQ(n_b, n);
  for (uint32_t j = 0u; j < got; ++j) ASSERT_EQ(out_b[j], out[j]);
  PromptLookupProposer synced(long_cfg());
  synced.sync_to_history(uniq.data(), uniq.size());
  uint32_t out_c[32] = {};
  uint32_t ext_c = 0u, n_c = 0u;
  ASSERT_EQ(synced.propose_long(40u, 24u, out_c, &ext_c, &n_c), got);
  ASSERT_EQ(ext_c, ext);
  for (uint32_t j = 0u; j < got; ++j) ASSERT_EQ(out_c[j], out[j]);

  // 2. Equal projected/take/strict ties on periodic text remain deterministic and exact.
  PromptLookupProposer loop(long_cfg());
  std::vector<uint32_t> h;
  for (int r = 0; r < 6; ++r) {
    for (uint32_t t : {7u, 8u, 9u, 10u, 11u}) h.push_back(t);
  }
  h.pop_back();  // ... 7 8 9 10 | cur=11
  feed(loop, h);
  uint32_t o1[24] = {}, o2[24] = {};
  uint32_t e1 = 0u, e2 = 0u, n1 = 0u, n2 = 0u;
  const uint32_t g1 = loop.propose_long(11u, 16u, o1, &e1, &n1);
  const uint32_t g2 = loop.propose_long(11u, 16u, o2, &e2, &n2);
  ASSERT_EQ(g1, 15u);  // best projected candidate (strict 15, avail 15) beats newest/max-strict
  ASSERT_EQ(g2, g1);
  ASSERT_EQ(e1, e2);
  ASSERT_EQ(n1, n2);
  for (uint32_t j = 0u; j < g1; ++j) {
    ASSERT_EQ(o1[j], o2[j]);
    ASSERT_EQ(o1[j], 7u + (j % 5u));
  }
}

ARCJET_TEST(t23_alternating_loop_copy_block_policy_greedy_sampled_exact_early) {
  using namespace arcjet::models::qwen4;
  // End-to-end host glue: early loop propose_long -> CopyBlockPolicy probation trial -> exact
  // greedy AND sampled verification agree and emit the true alternating continuation.
  PromptLookupProposer p(long_cfg());
  const size_t hist_len = 35u;
  std::vector<uint32_t> h(hist_len);
  for (size_t i = 0u; i < hist_len; ++i) h[i] = alt_loop_tok(i);
  feed(p, h);
  const uint32_t cur = alt_loop_tok(hist_len);
  uint32_t out[32] = {};
  uint32_t ext = 0u, n = 0u;
  const uint32_t avail = p.propose_long(cur, 24u, out, &ext, &n);
  ASSERT_TRUE(avail >= 16u);
  ASSERT_TRUE(ext >= 12u);
  CopyBlockPolicy policy(enabled_cfg(24u));
  const auto dec = policy.decide(ext, avail);
  ASSERT_TRUE(dec.len >= 4u);
  ASSERT_TRUE(dec.len <= avail);
  ASSERT_TRUE(ext >= copy_min_extension(dec.len));
  const uint32_t K = dec.len;
  uint32_t drafts[kCopyMaxLen] = {};
  uint32_t target_match[kCopyMaxRows] = {};
  uint32_t target_mismatch[kCopyMaxRows] = {};
  for (uint32_t j = 0u; j < K; ++j) drafts[j] = out[j];
  for (uint32_t i = 0u; i <= K; ++i) target_match[i] = alt_loop_tok(hist_len + 1u + i);
  for (uint32_t i = 0u; i <= K; ++i) target_mismatch[i] = target_match[i];
  target_mismatch[2] = 7777u;  // inject one mismatch at draft index 2

  uint32_t em_g[kCopyMaxRows] = {}, em_s[kCopyMaxRows] = {};
  uint32_t ng = 0u, ns = 0u;
  const uint32_t acc_g = verify_copy_block_greedy(drafts, K, target_match, em_g, &ng, nullptr);
  const uint32_t acc_s = verify_copy_block_sampled(drafts, K, target_match, em_s, &ns, nullptr);
  ASSERT_EQ(acc_g, K);  // all drafts exactly equal the loop continuation
  ASSERT_EQ(acc_s, acc_g);
  ASSERT_EQ(ng, K + 1u);
  ASSERT_EQ(ns, ng);
  for (uint32_t i = 0u; i < ng; ++i) {
    ASSERT_EQ(em_g[i], target_match[i]);
    ASSERT_EQ(em_s[i], em_g[i]);
  }

  uint32_t mg[kCopyMaxRows] = {}, ms[kCopyMaxRows] = {};
  uint32_t nmg = 0u, nms = 0u;
  const uint32_t amg = verify_copy_block_greedy(drafts, K, target_mismatch, mg, &nmg, nullptr);
  const uint32_t ams = verify_copy_block_sampled(drafts, K, target_mismatch, ms, &nms, nullptr);
  ASSERT_EQ(amg, 2u);
  ASSERT_EQ(ams, amg);
  ASSERT_EQ(nmg, 3u);
  ASSERT_EQ(nms, nmg);
  for (uint32_t i = 0u; i < nmg; ++i) {
    ASSERT_EQ(mg[i], ms[i]);
    ASSERT_EQ(mg[i], i == 2u ? 7777u : target_match[i]);
  }
}

namespace {

// A dormant constraint that becomes active once it has accepted `trigger` (a tool-call opener) and
// records every accepted token, in order.
class FakeActivatingConstraint final : public arcjet::TokenConstraint {
 public:
  explicit FakeActivatingConstraint(uint32_t trigger) : trigger_(trigger) {}
  bool active() const noexcept override { return active_; }
  bool allows(uint32_t) const noexcept override { return true; }
  void accept(uint32_t token) noexcept override {
    accepted_log.push_back(token);
    if (token == trigger_) active_ = true;
  }
  uint32_t allowed_prefix(const uint32_t*, uint32_t n) const noexcept override { return n; }
  uint32_t propose_drafts(uint32_t*, uint32_t) const override { return 0u; }
  uint32_t fallback_token() const noexcept override { return 0u; }
  std::vector<uint32_t> accepted_log;

 private:
  uint32_t trigger_;
  bool active_ = false;
};

}  // namespace

ARCJET_TEST(copy_block_verify_with_dormant_constraint_stops_at_activation) {
  using namespace arcjet::models::qwen4;
  constexpr uint32_t K = 12u;
  std::vector<uint32_t> draft(K), argmax(K + 1u);
  for (uint32_t i = 0; i < K; ++i) draft[i] = 100u + i;
  for (uint32_t i = 0; i <= K; ++i) argmax[i] = 100u + i;  // every draft matches, bonus = 112

  // (a) never activates: identical to the unconstrained result, every emitted token accept()ed in order.
  {
    FakeActivatingConstraint c(/*trigger=*/9999u);
    uint32_t em_a[kCopyMaxRows] = {}, em_b[kCopyMaxRows] = {};
    uint32_t na = 0u, nb = 0u;
    const uint32_t acc_a =
        verify_copy_block_greedy(draft.data(), K, argmax.data(), em_a, &na, nullptr);
    const uint32_t acc_b = verify_copy_block_greedy(draft.data(), K, argmax.data(), em_b, &nb, &c);
    ASSERT_EQ(acc_a, acc_b);
    ASSERT_EQ(na, nb);
    ASSERT_EQ(nb, K + 1u);
    for (uint32_t i = 0; i < nb; ++i) ASSERT_EQ(em_a[i], em_b[i]);
    ASSERT_EQ(c.accepted_log.size(), static_cast<size_t>(nb));
    for (uint32_t i = 0; i < nb; ++i) ASSERT_EQ(c.accepted_log[i], em_b[i]);
  }

  // (b) activates on an ACCEPTED draft (token 105 = draft[5]): the block ends there as if it had
  // been drafted with 5 tokens: accepted = 5, emitted = 100..105, bonus slot is the activating token.
  {
    FakeActivatingConstraint c(/*trigger=*/105u);
    uint32_t em[kCopyMaxRows] = {};
    uint32_t n = 0u;
    const uint32_t acc = verify_copy_block_greedy(draft.data(), K, argmax.data(), em, &n, &c);
    ASSERT_EQ(acc, 5u);
    ASSERT_EQ(n, 6u);
    for (uint32_t i = 0; i < n; ++i) ASSERT_EQ(em[i], 100u + i);
    ASSERT_EQ(c.accepted_log.size(), static_cast<size_t>(6));  // nothing past the activating token
    ASSERT_TRUE(c.active());
  }

  // (c) activates on the correction token of a normal mismatch: unchanged (accepted = mismatch index).
  {
    std::vector<uint32_t> am = argmax;
    am[3] = 777u;  // mismatch at row 3: emits 777
    FakeActivatingConstraint c(/*trigger=*/777u);
    uint32_t em[kCopyMaxRows] = {};
    uint32_t n = 0u;
    const uint32_t acc = verify_copy_block_greedy(draft.data(), K, am.data(), em, &n, &c);
    ASSERT_EQ(acc, 3u);
    ASSERT_EQ(n, 4u);
    ASSERT_EQ(em[3], 777u);
    ASSERT_EQ(c.accepted_log.size(), static_cast<size_t>(4));
  }

  // (d) activates on the very first accepted draft (draft[0]): accepted = 0, one token emitted.
  {
    FakeActivatingConstraint c(/*trigger=*/100u);
    uint32_t em[kCopyMaxRows] = {};
    uint32_t n = 0u;
    const uint32_t acc = verify_copy_block_greedy(draft.data(), K, argmax.data(), em, &n, &c);
    ASSERT_EQ(acc, 0u);
    ASSERT_EQ(n, 1u);
    ASSERT_EQ(em[0], 100u);
  }

  // (e) activates on the final bonus token: nothing left to truncate (full accept).
  {
    FakeActivatingConstraint c(/*trigger=*/112u);
    uint32_t em[kCopyMaxRows] = {};
    uint32_t n = 0u;
    const uint32_t acc = verify_copy_block_greedy(draft.data(), K, argmax.data(), em, &n, &c);
    ASSERT_EQ(acc, K);
    ASSERT_EQ(n, K + 1u);
  }
}

namespace {

// ---------------------------------------------------------------------------------------------
// Host-side simulation of the whole wide-step decision glue (propose_long -> decide ->
// verify_copy_block_greedy -> observe_*), driven by an oracle "model" that emits a known stream.
// The step TIMES are cost-model numbers (unmeasured), so the speed-up ratios are model numbers
// only. The rung histogram, the exactness of the emitted stream and the misfire behaviour are real
// logic: they exercise the same policy/proposer code the runner uses.
// ---------------------------------------------------------------------------------------------
struct SimResult {
  std::vector<uint32_t> emitted;
  uint64_t rung_steps[arcjet::models::qwen4::kCopyLadderRungs] = {};
  uint64_t wide_steps = 0;
  uint64_t wide_failures = 0;
  uint64_t narrow_steps = 0;
  double total_ms = 0.0;
};

SimResult simulate_stream(const std::vector<uint32_t>& prompt,
                          const std::vector<uint32_t>& truth,
                          const CopyBlockConfig& cfg,
                          bool allow_wide) {
  using namespace arcjet::models::qwen4;
  constexpr double kNeuralDraftMs = 10.0;  // MTP head draft cost of a non-lookup narrow step
  CopyBlockCostModel model;
  CopyBlockPolicy policy(cfg);
  PromptLookupConfig lcfg{};
  lcfg.enabled = true;
  lcfg.min_ngram = 4u;
  lcfg.max_ngram = 4u;
  lcfg.min_draft = 1u;
  PromptLookupProposer prop(lcfg);

  SimResult res;
  std::vector<uint32_t> hist = prompt;  // committed tokens BEFORE `cur`
  size_t pos = 0;                       // truth[pos] is `cur`
  res.emitted.push_back(truth[0]);
  while (pos + 1 < truth.size()) {
    const uint32_t cur = truth[pos];
    prop.sync_to_history(hist.data(), hist.size());
    const size_t left = truth.size() - pos - 1;
    bool did_wide = false;
    if (allow_wide && cfg.enabled && policy.cooldown() == 0u &&
        left >= copy_rows_for_len(kCopyLadderLen[0])) {
      uint32_t out[kCopyMaxLen] = {};
      uint32_t ext = 0u, n = 0u;
      const uint32_t cap = static_cast<uint32_t>(std::min<size_t>(cfg.max_len, left - 1u));
      const uint32_t avail = prop.propose_long(cur, cap, out, &ext, &n);
      if (avail >= kCopyLadderLen[0]) {
        const auto dec = policy.decide(ext, avail);
        if (dec.len > 0u) {
          uint32_t argmax[kCopyMaxRows] = {};
          for (uint32_t i = 0; i <= dec.len; ++i) {
            argmax[i] = (pos + 1 + i < truth.size()) ? truth[pos + 1 + i] : 0u;
          }
          uint32_t em[kCopyMaxRows] = {};
          uint32_t emn = 0u;
          const uint32_t acc = verify_copy_block_greedy(out, dec.len, argmax, em, &emn);
          for (uint32_t i = 0; i < emn; ++i) res.emitted.push_back(em[i]);
          for (uint32_t i = 0; i < emn; ++i) hist.push_back(truth[pos + i]);
          pos += emn;
          double ms = model.predict_verify_ms(dec.rows);
          if (emn < dec.rows) {
            ms += model.predict_rollback_ms(emn);
            ++res.wide_failures;
          }
          policy.observe_wide(dec.len, acc, emn, ms);
          prop.observe_outcome(n, dec.len, acc);
          res.total_ms += ms;
          ++res.wide_steps;
          const uint32_t ri = copy_ladder_index(dec.len);
          if (ri < kCopyLadderRungs) ++res.rung_steps[ri];
          did_wide = true;
        }
      }
    }
    if (did_wide) continue;
    // Narrow step: a lookup draft of up to 4 tokens when the 4-gram hits (verified as a narrow
    // M = drafts + 1 batch), else a neural-style K=2 step that confirms one extra token on average.
    uint32_t d[4] = {};
    uint32_t nn = 0u;
    const uint32_t got = prop.propose(cur, 4u, d, &nn);
    uint32_t acc = 0u;
    double ms = 0.0;
    if (got >= 2u) {
      while (acc < got && pos + 1 + acc < truth.size() && d[acc] == truth[pos + 1 + acc]) ++acc;
      prop.observe_outcome(nn, got, acc);
      ms = model.predict_verify_ms(got + 1u);
      if (acc < got) ms += model.predict_rollback_ms(acc + 1u);
    } else {
      acc = (pos + 2 < truth.size()) ? 1u : 0u;
      prop.tick_fallback_step();
      ms = model.predict_verify_ms(3u) + kNeuralDraftMs;
    }
    const uint32_t emn =
        std::min<uint32_t>(acc + 1u, static_cast<uint32_t>(truth.size() - pos - 1));
    for (uint32_t i = 0; i < emn; ++i) res.emitted.push_back(truth[pos + 1 + i]);
    for (uint32_t i = 0; i < emn; ++i) hist.push_back(truth[pos + i]);
    pos += emn;
    policy.observe_narrow(emn, ms);
    res.total_ms += ms;
    ++res.narrow_steps;
  }
  return res;
}

void print_sim(const char* label, const SimResult& wide, const SimResult& narrow) {
  std::printf("  [sim %s] wide_steps=%llu failures=%llu narrow_steps=%llu rungs=[",
              label, static_cast<unsigned long long>(wide.wide_steps),
              static_cast<unsigned long long>(wide.wide_failures),
              static_cast<unsigned long long>(wide.narrow_steps));
  for (uint32_t i = 0; i < arcjet::models::qwen4::kCopyLadderRungs; ++i) {
    std::printf("%s%llu", i == 0u ? "" : ",",
                static_cast<unsigned long long>(wide.rung_steps[i]));
  }
  std::printf("] model_ms=%.0f narrow_only=%.0f (model speed-up x%.2f)\n", wide.total_ms,
              narrow.total_ms, narrow.total_ms / std::max(1.0, wide.total_ms));
}

// A synthetic 34-function file (55 tokens per function: a shared template plus tokens unique to the
// function) and the rename task: the answer copies the file but changes ONE token per function.
void build_rename_stream(std::vector<uint32_t>& prompt, std::vector<uint32_t>& truth) {
  prompt.clear();
  truth.clear();
  for (uint32_t i = 0; i < 12u; ++i) prompt.push_back(50u + i);  // instruction-ish header
  auto func_tok = [](uint32_t f, uint32_t t) -> uint32_t {
    if (t % 2u == 1u) return 300u + t;                // shared template token
    return 10000u + f * 64u + t;                      // unique to the function
  };
  for (uint32_t f = 0; f < 34u; ++f) {
    for (uint32_t t = 0; t < 55u; ++t) prompt.push_back(t == 2u ? 200u : func_tok(f, t));
  }
  for (uint32_t i = 0; i < 6u; ++i) truth.push_back(90u + i);  // "Here is the file:" etc.
  for (uint32_t f = 0; f < 34u; ++f) {
    for (uint32_t t = 0; t < 55u; ++t) truth.push_back(t == 2u ? 201u : func_tok(f, t));
  }
}

// A TEMPLATED file, shaped like real generated code and like the A/B harness prompts: `funcs`
// functions of `len` tokens that share every token except `uniq` positions (identifier / constant
// tokens that differ per function; repeated uses of an identifier inside one function are modelled
// by reusing the same unique token). `rename_at` (< len, or len = none) is a token that the answer
// substitutes in every function (the rename task).
struct TemplatedFile {
  std::vector<uint32_t> prompt, body;
};
TemplatedFile build_templated_file(uint32_t funcs, uint32_t len, uint32_t uniq, uint32_t rename_at) {
  TemplatedFile f;
  for (uint32_t i = 0; i < 12u; ++i) f.prompt.push_back(50u + i);  // instruction + file header
  for (uint32_t fn = 0; fn < funcs; ++fn) {
    for (uint32_t t = 0; t < len; ++t) {
      uint32_t tok = 300u + (t % 40u);  // shared template token (positions repeat a little too)
      // `uniq` positions spread over the function carry function-specific tokens.
      for (uint32_t u = 0; u < uniq; ++u) {
        if (t == (u * len) / uniq + 1u) tok = 10000u + fn * 64u + u;
      }
      if (t == rename_at) tok = 200u;
      f.body.push_back(tok);
    }
  }
  f.prompt.insert(f.prompt.end(), f.body.begin(), f.body.end());
  return f;
}

}  // namespace

ARCJET_TEST(copy_block_glue_simulation_templated_code_like_the_harness_prompts) {
  using namespace arcjet::models::qwen4;
  struct Shape {
    const char* name;
    uint32_t funcs, len, uniq;
  };
  // file_rewrite_2k ~ 34 x 65 with ~4 function-specific tokens; verbatim_copy ~ 14 x 80 with ~10.
  const Shape shapes[] = {{"34x65/u4", 34u, 65u, 4u}, {"14x80/u10", 14u, 80u, 10u}};
  for (const Shape& sh : shapes) {
    // Verbatim copy: one comment line added, the body copied exactly.
    TemplatedFile f = build_templated_file(sh.funcs, sh.len, sh.uniq, sh.len);
    std::vector<uint32_t> vtruth;
    for (uint32_t i = 0; i < 12u; ++i) vtruth.push_back(70u + i);
    vtruth.insert(vtruth.end(), f.body.begin(), f.body.end());
    // Rename: the token at position 2 of every function changes (1:1 substitution).
    TemplatedFile r = build_templated_file(sh.funcs, sh.len, sh.uniq, 2u);
    std::vector<uint32_t> rtruth;
    for (uint32_t i = 0; i < 6u; ++i) rtruth.push_back(90u + i);
    for (uint32_t fn = 0; fn < sh.funcs; ++fn) {
      for (uint32_t t = 0; t < sh.len; ++t) {
        const size_t at = 12u + static_cast<size_t>(fn) * sh.len + t;
        rtruth.push_back(t == 2u ? 201u : r.prompt[at]);
      }
    }
    for (bool gate : {true, false}) {
      CopyBlockConfig cfg = enabled_cfg(32u);
      cfg.gate_enabled = gate;
      for (int kind = 0; kind < 2; ++kind) {
        const auto& prompt = (kind == 0) ? f.prompt : r.prompt;
        const auto& truth = (kind == 0) ? vtruth : rtruth;
        const SimResult narrow = simulate_stream(prompt, truth, cfg, false);
        const SimResult wide = simulate_stream(prompt, truth, cfg, true);
        ASSERT_EQ(wide.emitted.size(), truth.size());
        for (size_t i = 0; i < truth.size(); ++i) ASSERT_EQ(wide.emitted[i], truth[i]);
        char label[96];
        std::snprintf(label, sizeof(label), "templated %s %s gate=%d", sh.name,
                      kind == 0 ? "verbatim" : "rename  ", gate ? 1 : 0);
        print_sim(label, wide, narrow);
        if (kind == 0) {
          // A verbatim copy never diverges from its source: the lookup must keep following the
          // true source even when every template 4-gram occurs in many functions (the 4-way MRU
          // bucket no longer holds it), so rejected blocks stay a handful and the model speed-up
          // is large.
          ASSERT_TRUE(wide.wide_failures <= 4u);
          ASSERT_TRUE(wide.total_ms <= narrow.total_ms * 0.75);
          ASSERT_TRUE(wide.rung_steps[kCopyLadderRungs - 1u] > 0u);
        } else if (gate) {
          ASSERT_TRUE(wide.total_ms <= narrow.total_ms);  // a rename rewrite is never a loss
        }
      }
    }
  }
}

ARCJET_TEST(copy_block_glue_simulation_rename_vs_verbatim_rung_reach_and_exactness) {
  using namespace arcjet::models::qwen4;
  std::vector<uint32_t> prompt, truth;
  build_rename_stream(prompt, truth);

  for (uint32_t cap : {24u, 32u}) {
    for (bool gate : {true, false}) {
      CopyBlockConfig cfg = enabled_cfg(cap);
      cfg.gate_enabled = gate;
      const SimResult narrow = simulate_stream(prompt, truth, cfg, /*allow_wide=*/false);
      const SimResult wide = simulate_stream(prompt, truth, cfg, /*allow_wide=*/true);
      // Exactness of the glue: the emitted stream is exactly the oracle stream, wide or not.
      ASSERT_EQ(wide.emitted.size(), truth.size());
      for (size_t i = 0; i < truth.size(); ++i) ASSERT_EQ(wide.emitted[i], truth[i]);
      ASSERT_EQ(narrow.emitted.size(), truth.size());
      char label[64];
      std::snprintf(label, sizeof(label), "rename cap=%u gate=%d", cap, gate ? 1 : 0);
      print_sim(label, wide, narrow);
      ASSERT_TRUE(wide.wide_steps > 0u);
    }
  }

  // Verbatim span: "add one comment line at the top, output the rest unchanged" -> the whole prompt
  // body is copied. A unique body must let every rung up to the cap be reached with no rejection.
  std::vector<uint32_t> vprompt, vtruth;
  for (uint32_t i = 0; i < 12u; ++i) vprompt.push_back(50u + i);
  for (uint32_t i = 0; i < 600u; ++i) vprompt.push_back(3000u + i);
  for (uint32_t i = 0; i < 12u; ++i) vtruth.push_back(70u + i);  // the new comment line
  vtruth.insert(vtruth.end(), vprompt.begin() + 12, vprompt.end());
  {
    CopyBlockConfig cfg = enabled_cfg(32u);
    cfg.gate_enabled = true;
    const SimResult narrow = simulate_stream(vprompt, vtruth, cfg, false);
    const SimResult wide = simulate_stream(vprompt, vtruth, cfg, true);
    ASSERT_EQ(wide.emitted.size(), vtruth.size());
    for (size_t i = 0; i < vtruth.size(); ++i) ASSERT_EQ(wide.emitted[i], vtruth[i]);
    print_sim("verbatim cap=32 gate=1", wide, narrow);
    ASSERT_TRUE(wide.rung_steps[kCopyLadderRungs - 1u] > 0u);  // the 33-row rung is reached
    ASSERT_EQ(wide.wide_failures, static_cast<uint64_t>(0));
    ASSERT_TRUE(wide.total_ms < narrow.total_ms);  // and it pays off in the cost model
  }
}

ARCJET_TEST(copy_block_glue_simulation_prose_misfires_are_bounded) {
  using namespace arcjet::models::qwen4;
  // Prose / JSON-like output: mostly novel tokens, with scattered 4-gram repeats that do NOT
  // continue (the lookup matches by accident). In model time the wide path may cost at most a
  // couple of percent against narrow-only, and must not run away.
  std::mt19937 rng(31337u);
  std::vector<uint32_t> prompt, truth;
  for (uint32_t i = 0; i < 1500u; ++i) prompt.push_back(2000u + rng() % 4000u);
  for (uint32_t i = 0; i < 800u; ++i) {
    if (i % 53u == 7u) {  // replay a 14-token prompt span (a real lookup hit), then diverge
      const uint32_t at = rng() % 1400u;
      for (uint32_t j = 0; j < 14u; ++j) truth.push_back(prompt[at + j]);
      i += 13u;
    } else {
      truth.push_back(2000u + rng() % 4000u);
    }
  }
  for (bool gate : {true, false}) {
    CopyBlockConfig cfg = enabled_cfg(24u);
    cfg.gate_enabled = gate;
    const SimResult narrow = simulate_stream(prompt, truth, cfg, false);
    const SimResult wide = simulate_stream(prompt, truth, cfg, true);
    for (size_t i = 0; i < truth.size(); ++i) ASSERT_EQ(wide.emitted[i], truth[i]);
    char label[64];
    std::snprintf(label, sizeof(label), "prose gate=%d", gate ? 1 : 0);
    print_sim(label, wide, narrow);
    if (!gate) ASSERT_TRUE(wide.wide_steps > 0u);  // not vacuous: the misfire path really runs
    ASSERT_TRUE(wide.total_ms <= narrow.total_ms * (gate ? 1.03 : 1.15));
  }
}

ARCJET_TEST(t23_alternating_loop_simulation_unlocks_early_wide_steps) {
  using namespace arcjet::models::qwen4;
  // Window-18 prod K3 synthetic scenario: 130 generated tokens of exact alternating loop
  // [82, 484, 82, 484, ...] after a non-repetitive prompt. With T23 ranking, copy-block must fire
  // wide steps early in the loop (multiple wide steps / higher rungs), not only near the end.
  std::vector<uint32_t> prompt;
  for (uint32_t i = 0u; i < 160u; ++i) prompt.push_back(20000u + i * 17u);
  std::vector<uint32_t> truth;
  for (uint32_t i = 0u; i < 130u; ++i) truth.push_back(alt_loop_tok(i));
  CopyBlockConfig cfg = enabled_cfg(24u);
  cfg.gate_enabled = true;
  const SimResult narrow = simulate_stream(prompt, truth, cfg, /*allow_wide=*/false);
  const SimResult wide = simulate_stream(prompt, truth, cfg, /*allow_wide=*/true);
  ASSERT_EQ(narrow.emitted.size(), truth.size());
  ASSERT_EQ(wide.emitted.size(), truth.size());
  for (size_t i = 0u; i < truth.size(); ++i) {
    ASSERT_EQ(narrow.emitted[i], truth[i]);
    ASSERT_EQ(wide.emitted[i], truth[i]);
  }
  print_sim("t23 alt loop 130 gate=1", wide, narrow);
  ASSERT_TRUE(wide.wide_steps >= 4u);
  ASSERT_EQ(wide.wide_failures, static_cast<uint64_t>(0));
  ASSERT_TRUE(wide.rung_steps[copy_ladder_index(16u)] > 0u);
  ASSERT_TRUE(wide.total_ms < narrow.total_ms);
}

ARCJET_TEST(copy_block_is_on_by_default_and_env_zero_turns_it_off) {
  using namespace arcjet::models::qwen4;
  // Deploy #5: the wide path is the default (it coexists with Ticket 14 tape rollback: wide steps
  // use snapshot + replay, narrow steps the tape). ARCJET_COPY_BLOCK=0 is the off switch.
  auto unset = parse_copy_block_config(nullptr, nullptr, nullptr);
  ASSERT_TRUE(unset.ok());
  ASSERT_TRUE(unset.value().enabled);
  auto off = parse_copy_block_config("0", nullptr, nullptr);
  ASSERT_TRUE(off.ok());
  ASSERT_TRUE(!off.value().enabled);
  auto on = parse_copy_block_config("1", nullptr, nullptr);
  ASSERT_TRUE(on.ok());
  ASSERT_TRUE(on.value().enabled);
}

// =============================================================================================
// Ticket 40: Full-524K Suffix Index, Frequency Voting, GlobalSuffixCorpus & Ouroboros Tail Cache
// =============================================================================================

ARCJET_TEST(t40_suffix_index_matches_spans_over_200k_and_500k_tokens_back) {
  using namespace arcjet::models::qwen4;
  static_assert(PromptLookupProposer::kRingCapacity == 524288u, "524K ring capacity");
  static_assert(PromptLookupProposer::kNumBuckets == 16384u, "16K buckets");
  static_assert(PromptLookupProposer::kWays == 8u, "8-way associative index");
  static_assert(PromptLookupProposer::kMaxExtension == 64u, "64-token max backward extension");

  PromptLookupProposer p(long_cfg());
  ASSERT_EQ(p.memory_bytes(), PromptLookupProposer::kStaticMemoryBytes);
  ASSERT_TRUE(p.memory_bytes() <= 4ULL * 1024ULL * 1024ULL);

  // Plant a unique 48-token file block at offset 0, followed by 500,000 filler tokens (> 16K, up to 500K).
  std::vector<uint32_t> history;
  history.reserve(500100u);
  for (uint32_t i = 0; i < 48u; ++i) history.push_back(90000u + i);
  for (uint32_t i = 0; i < 500000u; ++i) {
    history.push_back(2000u + ((i * 131u + 17u) % 40000u));
  }
  // Repeat the first 12 tokens of that early file block at the tail (11 in history + cur_token).
  for (uint32_t i = 0; i < 11u; ++i) history.push_back(90000u + i);
  p.sync_to_history(history.data(), history.size());

  // Both narrow `propose()` and wide `propose_long()` must find the 500K-back file block!
  uint32_t narrow_out[4] = {};
  uint32_t matched_n = 0u;
  const uint32_t narrow_got = p.propose(90011u, 4u, narrow_out, &matched_n);
  ASSERT_EQ(narrow_got, 4u);
  ASSERT_EQ(matched_n, 4u);
  for (uint32_t j = 0; j < 4u; ++j) ASSERT_EQ(narrow_out[j], 90012u + j);

  uint32_t wide_out[32] = {};
  uint32_t ext = 0u, wide_n = 0u;
  const uint32_t wide_got = p.propose_long(90011u, 32u, wide_out, &ext, &wide_n);
  ASSERT_EQ(wide_got, 32u);
  ASSERT_EQ(wide_n, 4u);
  ASSERT_EQ(ext, 12u);
  for (uint32_t j = 0; j < 32u; ++j) ASSERT_EQ(wide_out[j], 90012u + j);
}

ARCJET_TEST(t40_propose_and_propose_long_backward_extension_and_frequency_voting) {
  using namespace arcjet::models::qwen4;
  PromptLookupProposer p(long_cfg());

  // 1. Narrow `propose()` uses backward extension: an older 8-token suffix match beats a newer
  //    4-token accidental match!
  std::vector<uint32_t> h1 = {
      50, 51, 52, 53, 1, 2, 3, 4, 701, 702, 703, 704,  // older, 8-token match
      99, 88, 77, 66, 1, 2, 3, 4, 801, 802, 803, 804,  // newer, only 4-token match
      50, 51, 52, 53, 1, 2, 3                          // query tail + cur_token = 4
  };
  p.feed_tokens(h1.data(), h1.size());
  uint32_t out4[4] = {};
  uint32_t mn = 0u;
  ASSERT_EQ(p.propose(4u, 4u, out4, &mn), 4u);
  ASSERT_EQ(mn, 4u);
  for (uint32_t j = 0; j < 4u; ++j) ASSERT_EQ(out4[j], 701u + j);

  // 2. Empirical continuation frequency voting on equal extension:
  //    Three earlier occurrences of [60, 61, 10, 20, 30, 40] continue with [500, 501, 502, 503],
  //    while ONE most-recent occurrence continues with outlier [999, 998, 997, 996].
  //    Both `propose()` and `propose_long()` must pick the 3x majority continuation [500..]!
  p.clear();
  std::vector<uint32_t> h2;
  for (int rep = 0; rep < 3; ++rep) {
    for (uint32_t t : {uint32_t(100 + rep), 60u, 61u, 10u, 20u, 30u, 40u,
                       500u, 501u, 502u, 503u, 504u, 505u, 506u, 507u}) {
      h2.push_back(t);
    }
  }
  // Most recent outlier with identical 6-token suffix extension:
  for (uint32_t t : {199u, 60u, 61u, 10u, 20u, 30u, 40u,
                     999u, 998u, 997u, 996u, 995u, 994u, 993u, 992u}) {
    h2.push_back(t);
  }
  for (uint32_t t : {299u, 60u, 61u, 10u, 20u, 30u}) h2.push_back(t);
  p.feed_tokens(h2.data(), h2.size());

  ASSERT_EQ(p.propose(40u, 4u, out4, &mn), 4u);
  ASSERT_EQ(out4[0], 500u);
  ASSERT_EQ(out4[1], 501u);
  ASSERT_EQ(out4[2], 502u);
  ASSERT_EQ(out4[3], 503u);

  uint32_t out8[8] = {};
  uint32_t ext = 0u;
  ASSERT_EQ(p.propose_long(40u, 8u, out8, &ext, &mn), 8u);
  ASSERT_EQ(ext, 6u);
  for (uint32_t j = 0; j < 8u; ++j) ASSERT_EQ(out8[j], 500u + j);
}

ARCJET_TEST(t40_global_suffix_corpus_shares_across_instances_only_when_opted_in) {
  using namespace arcjet::models::qwen4;
  GlobalSuffixCorpus::instance().clear();

  // Agent A publishes a learned code phrase into the global corpus.
  std::vector<uint32_t> phrase;
  for (uint32_t i = 0; i < 24u; ++i) phrase.push_back(44000u + i);
  PromptLookupProposer::publish_to_global_corpus(phrase.data(), phrase.size());

  // 1. Default isolated proposer (`use_global_corpus == false`, env unset): zero cross-test pollution!
  std::vector<uint32_t> query_prefix(phrase.begin(), phrase.begin() + 7);  // 7 tokens, cur = phrase[7]
  {
    PromptLookupProposer isolated(long_cfg());
    isolated.feed_tokens(query_prefix.data(), query_prefix.size());
    uint32_t out[8] = {};
    ASSERT_EQ(isolated.propose(phrase[7], 4u, out, nullptr), 0u);
    ASSERT_EQ(isolated.propose_long(phrase[7], 8u, out, nullptr, nullptr), 0u);
  }

  // 2. Opted-in sibling agent (`use_global_corpus == true`): hits the global corpus with ext == 8!
  {
    PromptLookupConfig gcfg = long_cfg();
    gcfg.use_global_corpus = true;
    PromptLookupProposer sibling(gcfg);
    sibling.feed_tokens(query_prefix.data(), query_prefix.size());

    uint32_t nout[4] = {};
    uint32_t mn = 0u;
    ASSERT_EQ(sibling.propose(phrase[7], 4u, nout, &mn), 4u);
    ASSERT_EQ(mn, 4u);
    for (uint32_t j = 0; j < 4u; ++j) ASSERT_EQ(nout[j], phrase[8u + j]);

    uint32_t wout[16] = {};
    uint32_t ext = 0u;
    ASSERT_EQ(sibling.propose_long(phrase[7], 16u, wout, &ext, &mn), 16u);
    ASSERT_EQ(ext, 8u);
    for (uint32_t j = 0; j < 16u; ++j) ASSERT_EQ(wout[j], phrase[8u + j]);

    // Operator kill-switch `ARCJET_GLOBAL_SUFFIX_RING=0` cleanly disables cross-request matching.
    setenv("ARCJET_GLOBAL_SUFFIX_RING", "0", 1);
    ASSERT_EQ(sibling.propose(phrase[7], 4u, nout, nullptr), 0u);
    ASSERT_EQ(sibling.propose_long(phrase[7], 16u, wout, nullptr, nullptr), 0u);
    unsetenv("ARCJET_GLOBAL_SUFFIX_RING");
  }

  // 3. Server default `ARCJET_GLOBAL_SUFFIX_RING=1` enables global corpus even when
  //    `PromptLookupConfig::use_global_corpus` is left false (as `Qwen4MtpRunner::set_config` does),
  //    and copy-assignment preserves full proposer state cleanly.
  {
    setenv("ARCJET_GLOBAL_SUFFIX_RING", "1", 1);
    PromptLookupProposer env_proposer(long_cfg());
    env_proposer.feed_tokens(query_prefix.data(), query_prefix.size());
    PromptLookupProposer parked_copy;
    parked_copy = env_proposer;
    uint32_t nout[4] = {};
    ASSERT_EQ(parked_copy.propose(phrase[7], 4u, nout, nullptr), 4u);
    for (uint32_t j = 0; j < 4u; ++j) ASSERT_EQ(nout[j], phrase[8u + j]);
    unsetenv("ARCJET_GLOBAL_SUFFIX_RING");
  }

  GlobalSuffixCorpus::instance().clear();
}

ARCJET_TEST(t40_ouroboros_verified_tail_cache_takes_priority_and_invalidates_on_reject) {
  using namespace arcjet::models::qwen4;
  PromptLookupProposer p(long_cfg());

  // History has an old continuation [301..312] after [10, 20, 30, 201].
  std::vector<uint32_t> hist = {10, 20, 30, 201, 301, 302, 303, 304, 305, 306, 307, 308,
                                99, 10, 20, 30};
  p.feed_tokens(hist.data(), hist.size());

  // Simulate a wide copy-block rejection at j = 0 (draft 200 -> target 201) where target backbone
  // verified the post-rename tail [201, 601..610].
  const uint32_t drafts[10] = {200, 601, 602, 603, 604, 605, 606, 607, 608, 609};
  const uint32_t target[11] = {201, 601, 602, 603, 604, 605, 606, 607, 608, 609, 610};
  uint32_t tail[16] = {};
  const uint32_t tail_len = extract_verified_tail(drafts, 10u, target, /*accepted=*/0u, tail, 16u);
  ASSERT_EQ(tail_len, 11u);
  ASSERT_EQ(tail[0], 201u);
  p.record_verified_tail(tail, tail_len);

  // `propose()` and `propose_long()` check the Ouroboros verified tail FIRST when cur_token == 201!
  uint32_t nout[4] = {};
  uint32_t mn = 0u;
  ASSERT_EQ(p.propose(201u, 4u, nout, &mn), 4u);
  for (uint32_t j = 0; j < 4u; ++j) ASSERT_EQ(nout[j], 601u + j);

  uint32_t wout[10] = {};
  uint32_t ext = 0u;
  ASSERT_EQ(p.propose_long(201u, 10u, wout, &ext, &mn), 10u);
  ASSERT_TRUE(ext >= copy_min_extension(8u));  // unlocks wide CopyBlockPolicy rung!
  for (uint32_t j = 0; j < 10u; ++j) ASSERT_EQ(wout[j], 601u + j);

  // If the verified tail is completely rejected (`accepted == 0`), it invalidates and falls back to ring!
  p.observe_outcome(mn, 4u, 0u);
  ASSERT_EQ(p.propose(201u, 4u, nout, &mn), 4u);
  for (uint32_t j = 0; j < 4u; ++j) ASSERT_EQ(nout[j], 301u + j);
}

ARCJET_TEST(t40_full_bucket_collision_still_preserves_majority_frequency_vote) {
  using namespace arcjet::models::qwen4;
  GlobalSuffixCorpus::instance().clear();

  const uint32_t target4[4] = {10u, 20u, 30u, 40u};
  const uint32_t target_bucket =
      static_cast<uint32_t>(PromptLookupProposer::hash_ngram(target4, 4u) &
                            PromptLookupProposer::kBucketMask);

  // Deterministically find 8 distinct 4-grams that collide in `target_bucket` to pre-fill all 8 ways!
  std::vector<std::array<uint32_t, 4>> colliders;
  for (uint32_t base = 5000u; colliders.size() < PromptLookupProposer::kWays; base += 7u) {
    const uint32_t cand[4] = {base, base + 1u, base + 2u, base + 3u};
    const uint32_t b =
        static_cast<uint32_t>(PromptLookupProposer::hash_ngram(cand, 4u) &
                              PromptLookupProposer::kBucketMask);
    if (b == target_bucket) {
      colliders.push_back({cand[0], cand[1], cand[2], cand[3]});
    }
  }

  PromptLookupProposer p(long_cfg());
  std::vector<uint32_t> stream;
  for (const auto& c : colliders) {
    for (uint32_t tok : c) stream.push_back(tok);
    stream.push_back(88888u);
    uint32_t span[8] = {c[0], c[1], c[2], c[3], 88888u, 88889u, 88890u, 88891u};
    PromptLookupProposer::publish_to_global_corpus(span, 8u);
  }

  // Now all 8 ways of `target_bucket` are occupied by distinct colliding keys (`!= kEmptySlot`).
  // Feed/publish 3 occurrences continuing with [500..507] and 1 most-recent outlier [999..992].
  for (int rep = 0; rep < 3; ++rep) {
    const uint32_t occ[] = {uint32_t(100 + rep), 60u, 61u, 62u, 63u, 10u, 20u, 30u, 40u,
                            500u, 501u, 502u, 503u, 504u, 505u, 506u, 507u};
    for (uint32_t tok : occ) stream.push_back(tok);
    PromptLookupProposer::publish_to_global_corpus(occ, sizeof(occ) / sizeof(occ[0]));
  }
  {
    const uint32_t outlier[] = {199u, 60u, 61u, 62u, 63u, 10u, 20u, 30u, 40u,
                                999u, 998u, 997u, 996u, 995u, 994u, 993u, 992u};
    for (uint32_t tok : outlier) stream.push_back(tok);
    PromptLookupProposer::publish_to_global_corpus(outlier, sizeof(outlier) / sizeof(outlier[0]));
  }
  for (uint32_t tok : {299u, 60u, 61u, 62u, 63u, 10u, 20u, 30u}) stream.push_back(tok);
  p.feed_tokens(stream.data(), stream.size());

  uint32_t out4[4] = {};
  uint32_t mn = 0u;
  ASSERT_EQ(p.propose(40u, 4u, out4, &mn), 4u);
  for (uint32_t j = 0; j < 4u; ++j) ASSERT_EQ(out4[j], 500u + j);

  uint32_t out8[8] = {};
  uint32_t ext = 0u;
  ASSERT_EQ(p.propose_long(40u, 8u, out8, &ext, &mn), 8u);
  ASSERT_EQ(ext, 8u);
  for (uint32_t j = 0; j < 8u; ++j) ASSERT_EQ(out8[j], 500u + j);

  // Also verify GlobalSuffixCorpus full-bucket majority voting on a fresh opted-in sibling proposer.
  PromptLookupConfig gcfg = long_cfg();
  gcfg.use_global_corpus = true;
  PromptLookupProposer sibling(gcfg);
  const uint32_t qprefix[] = {60u, 61u, 62u, 63u, 10u, 20u, 30u};
  sibling.feed_tokens(qprefix, 7u);
  ASSERT_EQ(sibling.propose(40u, 4u, out4, &mn), 4u);
  for (uint32_t j = 0; j < 4u; ++j) ASSERT_EQ(out4[j], 500u + j);

  GlobalSuffixCorpus::instance().clear();
}

ARCJET_TEST(t40_global_corpus_batches_publish_dedupes_self_echo_and_resets_on_rewind) {
  using namespace arcjet::models::qwen4;
  GlobalSuffixCorpus::instance().clear();

  // 1. Null `local_tail` safety guard in `GlobalSuffixCorpus::query`.
  {
    const uint32_t span[] = {11u, 12u, 13u, 14u, 15u, 16u, 17u, 18u};
    GlobalSuffixCorpus::instance().publish(span, 8u);
    GlobalSuffixCorpus::MatchCandidate cands[GlobalSuffixCorpus::kWays];
    const uint32_t q4[4] = {11u, 12u, 13u, 14u};
    const uint32_t got = GlobalSuffixCorpus::instance().query(
        q4, /*local_tail=*/nullptr, /*local_tail_len=*/12u, 64u, /*min_strict_ext=*/4u, 4u, cands);
    ASSERT_EQ(got, 1u);
    ASSERT_EQ(cands[0].first_tok, 15u);
    GlobalSuffixCorpus::instance().clear();
  }

  // 2. `feed_token` batches until >= 256 tokens, then auto-publishes; incremental 3-token
  //    `sync_to_history` steps do NOT amplify global ring writes; `clear()` flushes unpublished tail.
  PromptLookupConfig gcfg = long_cfg();
  gcfg.use_global_corpus = true;
  PromptLookupProposer writer(gcfg);

  std::vector<uint32_t> hist;
  for (uint32_t i = 0; i < 100u; ++i) {
    const uint32_t tok = 30000u + i;
    hist.push_back(tok);
    writer.feed_token(tok);
  }
  ASSERT_EQ(GlobalSuffixCorpus::instance().total_published(), 0ULL);

  for (uint32_t i = 100u; i < 260u; ++i) {
    const uint32_t tok = 30000u + i;
    hist.push_back(tok);
    writer.feed_token(tok);
  }
  const uint64_t after_first_batch = GlobalSuffixCorpus::instance().total_published();
  ASSERT_TRUE(after_first_batch >= 256ULL && after_first_batch <= 330ULL);

  // 60 decode steps of 3 tokens each (180 tokens < 256 batch threshold): zero extra global writes!
  for (uint32_t step = 0; step < 60u; ++step) {
    for (uint32_t j = 0; j < 3u; ++j) {
      hist.push_back(31000u + step * 3u + j);
    }
    writer.sync_to_history(hist.data(), hist.size());
  }
  ASSERT_EQ(GlobalSuffixCorpus::instance().total_published(), after_first_batch);

  // `clear()` flushes the unpublished 180-token tail so a sibling agent can immediately match it!
  writer.clear();
  const uint64_t after_flush = GlobalSuffixCorpus::instance().total_published();
  ASSERT_TRUE(after_flush > after_first_batch);
  {
    PromptLookupProposer reader(gcfg);
    reader.feed_tokens(hist.data() + 300u, 8u);
    uint32_t nout[4] = {};
    ASSERT_EQ(reader.propose(hist[308], 4u, nout, nullptr), 4u);
    for (uint32_t j = 0; j < 4u; ++j) ASSERT_EQ(nout[j], hist[309u + j]);
  }

  // 3. Zero self-echo vote inflation: 1 published occurrence of outlier [999..] (< 256) vs
  //    2 unpublished local occurrences of majority [500..] (>= 256, < 512) must vote 2-to-1 for [500..]!
  GlobalSuffixCorpus::instance().clear();
  PromptLookupProposer session(gcfg);
  std::vector<uint32_t> s_hist;
  for (uint32_t t : {70u, 71u, 72u, 73u, 10u, 20u, 30u, 40u, 999u, 998u, 997u, 996u}) {
    s_hist.push_back(t);
  }
  while (s_hist.size() < 260u) {
    s_hist.push_back(50000u + static_cast<uint32_t>(s_hist.size()));
  }
  session.sync_to_history(s_hist.data(), s_hist.size());
  ASSERT_TRUE(GlobalSuffixCorpus::instance().total_published() >= 260ULL);

  // Append 2 unpublished occurrences of [500..] (< 256 delta, so only local ring holds them).
  for (int rep = 0; rep < 2; ++rep) {
    for (uint32_t t : {uint32_t(80 + rep), 70u, 71u, 72u, 73u, 10u, 20u, 30u, 40u,
                       500u, 501u, 502u, 503u}) {
      s_hist.push_back(t);
    }
  }
  for (uint32_t t : {95u, 70u, 71u, 72u, 73u, 10u, 20u, 30u}) s_hist.push_back(t);
  session.sync_to_history(s_hist.data(), s_hist.size());

  uint32_t out4[4] = {};
  ASSERT_EQ(session.propose(40u, 4u, out4, nullptr), 4u);
  for (uint32_t j = 0; j < 4u; ++j) ASSERT_EQ(out4[j], 500u + j);
  uint32_t out4_long[4] = {};
  ASSERT_EQ(session.propose_long(40u, 4u, out4_long, nullptr, nullptr), 4u);
  for (uint32_t j = 0; j < 4u; ++j) ASSERT_EQ(out4_long[j], 500u + j);

  // 4. Rewind (`target_len < total_len_`) clamps `published_len_` without re-publishing and clears
  //    stale verified tails + `follow_*` anchors!
  const uint32_t vtail[6] = {777u, 881u, 882u, 883u, 884u, 885u};
  session.record_verified_tail(vtail, 6u);
  const uint64_t pub_before_rewind = GlobalSuffixCorpus::instance().total_published();
  session.sync_to_history(s_hist.data(), 120u);  // rewind!
  ASSERT_EQ(GlobalSuffixCorpus::instance().total_published(), pub_before_rewind);
  ASSERT_EQ(session.propose(777u, 4u, out4, nullptr), 0u);

  GlobalSuffixCorpus::instance().clear();
}

ARCJET_TEST(t40_ouroboros_position_anchor_expires_on_partial_reject_and_never_hijacks_later_tokens) {
  using namespace arcjet::models::qwen4;
  PromptLookupProposer p(long_cfg());

  std::vector<uint32_t> hist = {100u, 101u, 102u, 103u, 104u, 105u};
  p.feed_tokens(hist.data(), hist.size());

  // 1. Partial reject (`0 < accepted < proposed`) immediately expires the verified tail and does NOT
  //    penalize 4-gram cooldown/consecutive_rejects.
  const uint32_t vtail1[6] = {44u, 701u, 702u, 703u, 704u, 705u};
  p.record_verified_tail(vtail1, 6u);
  uint32_t out[4] = {};
  uint32_t mn = 0u;
  ASSERT_EQ(p.propose(44u, 4u, out, &mn), 4u);
  ASSERT_EQ(out[0], 701u);
  p.observe_outcome(mn, /*proposed=*/4u, /*accepted=*/2u);
  // Even at the same history length (or after advancing), vtail1 is now expired:
  ASSERT_EQ(p.propose(44u, 4u, out, nullptr), 0u);

  // 2. Multi-step aligned consumption + post-consumption / unaligned bare-token non-hijack:
  //    Common token `44` (e.g. `,` or `\n`) recorded at `origin_len = 6` must advance cleanly at
  //    `off = 3` when `[44, 801, 802]` are committed, expire on full consumption, and NEVER fire
  //    when bare token `44` appears 20 tokens later!
  const uint32_t vtail2[7] = {44u, 801u, 802u, 803u, 804u, 805u, 806u};
  p.record_verified_tail(vtail2, 7u);
  ASSERT_EQ(p.propose(44u, 2u, out, &mn), 2u);
  ASSERT_EQ(out[0], 801u);
  ASSERT_EQ(out[1], 802u);
  p.observe_outcome(mn, /*proposed=*/2u, /*accepted=*/2u);  // 2 accepted + bonus 803 -> still 3 left!

  const uint32_t committed_step1[3] = {44u, 801u, 802u};
  p.feed_tokens(committed_step1, 3u);  // total_len_ is now 6 + 3 = 9 -> aligned off == 3 (cur = 803)!
  ASSERT_EQ(p.propose(803u, 4u, out, &mn), 3u);
  ASSERT_EQ(out[0], 804u);
  ASSERT_EQ(out[1], 805u);
  ASSERT_EQ(out[2], 806u);
  p.observe_outcome(mn, /*proposed=*/3u, /*accepted=*/3u);  // fully consumed -> expired!

  // Also record a fresh tail `[44, 901..905]`, leave it unconsumed by `observe_outcome`, advance
  // 20 unrelated tokens, and verify bare token `44` later in generation is NEVER hijacked!
  p.record_verified_tail(vtail1, 6u);
  for (uint32_t i = 0; i < 20u; ++i) p.feed_token(60000u + i);
  ASSERT_EQ(p.propose(44u, 4u, out, nullptr), 0u);
  uint32_t ext = 99u;
  ASSERT_EQ(p.propose_long(44u, 4u, out, &ext, nullptr), 0u);
  ASSERT_EQ(ext, 0u);
}

// ---------------------------------------------------------------------------------------------
// Ticket 42: Position-Keyed Philox-4x32-10 Sampled Copy-Block (Analytical TV == 0.0 + 50K Empirical)
// ---------------------------------------------------------------------------------------------
namespace {

// Independent FP64 oracle for filtered (temperature, top_k, top_p) categorical probabilities.
// Does NOT call any `xe_token_select` or `copy_block` code (zero tautology).
std::vector<double> independent_filtered_target_probs(const std::vector<float>& logits,
                                                      float temperature,
                                                      uint32_t top_k,
                                                      float top_p) {
  const uint32_t V = static_cast<uint32_t>(logits.size());
  std::vector<double> probs(V, 0.0);
  if (V == 0u) return probs;

  if (temperature <= 0.0f || top_k == 1u || top_p <= 0.0f) {
    uint32_t best_id = 0u;
    float best_v = -std::numeric_limits<float>::infinity();
    bool found = false;
    for (uint32_t i = 0; i < V; ++i) {
      if (std::isnan(logits[i])) continue;
      if (!found || logits[i] > best_v) {
        best_v = logits[i];
        best_id = i;
        found = true;
      }
    }
    if (found) probs[best_id] = 1.0;
    return probs;
  }

  struct Item {
    float l;
    uint32_t id;
  };
  std::vector<Item> valid;
  valid.reserve(V);
  for (uint32_t i = 0; i < V; ++i) {
    if (!std::isnan(logits[i]) && logits[i] > -std::numeric_limits<float>::infinity()) {
      valid.push_back({logits[i], i});
    }
  }
  if (valid.empty()) return probs;
  std::sort(valid.begin(), valid.end(), [](const Item& a, const Item& b) {
    if (a.l != b.l) return a.l > b.l;
    return a.id < b.id;
  });
  if (top_k > 0u && top_k < valid.size()) {
    valid.resize(top_k);
  }
  const double max_l = static_cast<double>(valid[0].l);
  const double inv_t = 1.0 / static_cast<double>(temperature);
  std::vector<double> w(valid.size(), 0.0);
  double z = 0.0;
  double sum_top256 = 0.0;
  for (size_t i = 0; i < valid.size(); ++i) {
    w[i] = std::exp((static_cast<double>(valid[i].l) - max_l) * inv_t);
    z += w[i];
    if (i < arcjet::xe::gemv::kTokenSelectMaxTopK) sum_top256 += w[i];
  }
  const bool use_wide = (top_k == 0u || top_k > arcjet::xe::gemv::kTokenSelectMaxTopK);
  if (use_wide && valid.size() > arcjet::xe::gemv::kTokenSelectMaxTopK) {
    const bool nucleus_in_256 =
        (top_k == 0u && top_p > 0.0f && top_p < 1.0f &&
         sum_top256 >= static_cast<double>(top_p) * z);
    if (!nucleus_in_256) {
      // Ticket 42 §1: when the `top_k == 0` nucleus exceeds 256 tokens (or `top_p == 1.0` /
      // `top_k > 256`), the GPU sampler runs 2-stage full-vocab Gumbel-max (`w[i] / z`).
      for (size_t i = 0; i < valid.size(); ++i) probs[valid[i].id] = w[i] / z;
      return probs;
    }
  }
  size_t active = valid.size();
  if (top_p > 0.0f && top_p < 1.0f) {
    double cum = 0.0;
    for (size_t i = 0; i < valid.size(); ++i) {
      cum += w[i] / z;
      active = i + 1u;
      if (cum >= static_cast<double>(top_p)) break;
    }
  }
  double active_sum = 0.0;
  for (size_t i = 0; i < active; ++i) active_sum += w[i];
  for (size_t i = 0; i < active; ++i) probs[valid[i].id] = w[i] / active_sum;
  return probs;
}

}  // namespace

ARCJET_TEST(t42_position_keyed_sampled_copy_block_tv_zero_and_50k_empirical_parity) {
  using namespace arcjet::models::qwen4;
  using namespace arcjet::xe::gemv;

  // Use V = 300 (> 256) so `top_k == 0` exercises BOTH the top-256 Z_all fast-path AND the
  // >256 full-vocab Gumbel-max path on high-entropy logits!
  constexpr uint32_t V = 300u;
  constexpr uint64_t kDraws = 50000ULL;

  // Context-dependent logits generator (depends on position & prior token, mimicking autoregressive LM).
  auto make_logits_for_ctx = [&](uint32_t pos, uint32_t prev_tok, bool flat_tail) {
    std::vector<float> l(V);
    for (uint32_t v = 0; v < V; ++v) {
      const uint32_t mix = (v * 73u + pos * 31u + prev_tok * 17u) % V;
      if (flat_tail) {
        // High-entropy distribution across all 300 tokens (forces Gumbel-max when top_k=0, top_p>=0.95)
        l[v] = 0.35f * std::cos(0.11f * static_cast<float>(mix)) +
               0.20f * std::sin(0.07f * static_cast<float>(v + prev_tok));
      } else {
        // Realistic peaked LLM logits (top ~40 tokens carry >96% mass, all 300 non-zero)
        l[v] = (mix < 32u) ? (4.0f - 0.14f * static_cast<float>(mix))
                           : (-1.5f - 0.02f * static_cast<float>(mix));
      }
    }
    return l;
  };

  const float temps[] = {0.2f, 0.6f, 1.0f};
  const uint32_t top_ks[] = {1u, 20u, 0u};
  const float top_ps[] = {0.8f, 0.95f, 1.0f};
  constexpr uint32_t K = 4u;

  // Precompute context-dependent logit tables [2 (peaked/flat)][K + 1][V] once so all 27 * 50,000
  // multi-token trials execute with zero inner-loop vector allocations or cos/sin recomputation.
  std::vector<float> ctx_table[2][K + 1u][V];
  for (int ft = 0; ft < 2; ++ft) {
    for (uint32_t step = 0u; step <= K; ++step) {
      for (uint32_t prev = 0u; prev < V; ++prev) {
        ctx_table[ft][step][prev] = make_logits_for_ctx(10u + step, prev, ft == 1);
      }
    }
  }

  bool gumbel_top_p_fallback_exercised = false;
  for (int ft = 0; ft < 2; ++ft) {
    for (float temp : temps) {
      for (uint32_t tk : top_ks) {
        for (float tp : top_ps) {
          // `ft == 0` exercises peaked logits (`sum_top256 >= top_p * z_all` nucleus fast-path),
          // while `ft == 1` (`flat_tail = true`) actively forces `top_k == 0 && top_p < 1.0 &&
          // sum_top256 < top_p * z_all` into the 2-stage full-vocab Gumbel-max fallback!
          const std::vector<float>& logits0 = ctx_table[ft][0][7u];
          const std::vector<double> p_exact =
              independent_filtered_target_probs(logits0, temp, tk, tp);

          // Pick arbitrary deterministic proposals: high-prob token, mid-prob token, zero-prob token
          uint32_t argmax_tok = 0u;
          uint32_t nonzero_bins = 0u;
          for (uint32_t v = 0u; v < V; ++v) {
            if (p_exact[v] > p_exact[argmax_tok]) argmax_tok = v;
            if (p_exact[v] > 0.0) ++nonzero_bins;
          }
          if (ft == 1 && tk == 0u && tp < 1.0f && nonzero_bins > kTokenSelectMaxTopK) {
            gumbel_top_p_fallback_exercised = true;
          }
          const uint32_t draft_cases[3][4] = {
              {argmax_tok, 3u, 9u, 15u},                  // match-heavy prefix
              {(argmax_tok + 137u) % V, 1u, 2u, 3u},      // mismatch / tail-prob prefix
              {V - 1u, V - 2u, argmax_tok, argmax_tok},   // zero-prob (or tail) draft token
          };

          constexpr uint64_t kMultiStepCouplingTrials = 2000ULL;
          std::vector<uint64_t> emp_counts(V, 0ULL);
          for (uint64_t trial = 0ULL; trial < kDraws; ++trial) {
            const uint64_t seed64 =
                0x9E3779B97F4A7C15ULL ^ (trial * 0xBF58476D1CE4E5B9ULL + (ft == 1 ? 7ULL : 1ULL));
            const uint32_t* drafts = draft_cases[trial % 3u];

            if (trial < kMultiStepCouplingTrials) {
              // Full 5-row multi-token ancestral trajectory vs wide copy-block verify evaluated on
              // the exact same position-keyed Philox schedule, proving analytical TV == 0.0:
              uint32_t anc_seq[K + 1u] = {};
              uint32_t target_sampled[K + 1u] = {};
              uint32_t prev = 7u;
              for (uint32_t step = 0u; step <= K; ++step) {
                const auto& anc_l = ctx_table[ft][step][prev];
                anc_seq[step] = token_select_sample_cpu_ref(anc_l.data(), V, temp, tk, tp, seed64,
                                                            10u + step, /*subseq=*/0u);
                const uint32_t row_prev = (step == 0u) ? 7u : drafts[step - 1u];
                if (row_prev == prev) {
                  target_sampled[step] = anc_seq[step];
                } else {
                  const auto& row_l = ctx_table[ft][step][row_prev];
                  target_sampled[step] = token_select_sample_cpu_ref(
                      row_l.data(), V, temp, tk, tp, seed64, 10u + step, /*subseq=*/0u);
                }
                prev = anc_seq[step];
              }
              uint32_t emitted[K + 1u] = {};
              uint32_t emitted_n = 0u;
              const uint32_t acc =
                  verify_copy_block_sampled(drafts, K, target_sampled, emitted, &emitted_n);
              ASSERT_EQ(emitted_n, acc + 1u);
              for (uint32_t j = 0u; j < emitted_n; ++j) {
                ASSERT_EQ(emitted[j], anc_seq[j]);
              }
              emp_counts[emitted[0]]++;
            } else {
              uint32_t target_sampled[K + 1u] = {};
              target_sampled[0] = token_select_sample_cpu_ref(logits0.data(), V, temp, tk, tp,
                                                              seed64, 10u, /*subseq=*/0u);
              for (uint32_t step = 1u; step <= K; ++step) {
                target_sampled[step] = (drafts[step - 1u] + 1u) % V;
              }
              uint32_t emitted[K + 1u] = {};
              uint32_t emitted_n = 0u;
              const uint32_t acc =
                  verify_copy_block_sampled(drafts, K, target_sampled, emitted, &emitted_n);
              ASSERT_EQ(emitted_n, acc + 1u);
              ASSERT_EQ(emitted[0], target_sampled[0]);
              emp_counts[emitted[0]]++;
            }
          }

          // Empirical Total Variation distance vs independent FP64 analytical target distribution:
          // Note: for `N` i.i.d. multinomial draws over `V` bins, `E[TV] = 0.5 * sqrt(2 / (pi * N))
          // * sum_v sqrt(p_v * (1 - p_v))` (~0.006 for peaked `ft == 0`, ~0.0305 for flat 300-bin
          // `ft == 1` at `N = 50,000`), while `chi2` tests all active bins simultaneously.
          double tv = 0.0;
          double chi2 = 0.0;
          double sum_sqrt_var = 0.0;
          uint32_t dof_bins = 0u;
          for (uint32_t v = 0u; v < V; ++v) {
            const double p_emp = static_cast<double>(emp_counts[v]) / static_cast<double>(kDraws);
            tv += 0.5 * std::fabs(p_emp - p_exact[v]);
            if (p_exact[v] > 0.0 && p_exact[v] < 1.0) {
              sum_sqrt_var += std::sqrt(p_exact[v] * (1.0 - p_exact[v]));
            }
            if (p_exact[v] == 0.0) {
              ASSERT_EQ(emp_counts[v], 0ULL);  // Zero probability tokens must NEVER be emitted!
            } else if (p_exact[v] * static_cast<double>(kDraws) >= 10.0) {
              const double exp_c = p_exact[v] * static_cast<double>(kDraws);
              const double diff = static_cast<double>(emp_counts[v]) - exp_c;
              chi2 += (diff * diff) / exp_c;
              ++dof_bins;
            }
          }
          const double expected_multinomial_tv =
              0.5 * std::sqrt(2.0 / (3.14159265358979323846 * static_cast<double>(kDraws))) *
              sum_sqrt_var;
          const double tv_cap =
              (ft == 0) ? 0.01 : std::max(0.01, 1.5 * expected_multinomial_tv);
          ASSERT_TRUE(tv < tv_cap);
          if (dof_bins > 1u) {
            const double dof = static_cast<double>(dof_bins - 1u);
            const double max_chi2 = dof + 6.0 * std::sqrt(2.0 * dof) + 12.0;
            ASSERT_TRUE(chi2 <= max_chi2);
          }
        }
      }
    }
  }
  ASSERT_TRUE(gumbel_top_p_fallback_exercised);
}

ARCJET_TEST(t42_sampled_copy_block_env_and_masked_vocab_invariants) {
  using namespace arcjet::models::qwen4;
  using namespace arcjet::xe::gemv;

  ASSERT_TRUE(parse_sampled_copy_block_env(nullptr));
  ASSERT_TRUE(parse_sampled_copy_block_env(""));
  ASSERT_TRUE(parse_sampled_copy_block_env("1"));
  ASSERT_TRUE(parse_sampled_copy_block_env("true"));
  ASSERT_TRUE(parse_sampled_copy_block_env("ON"));
  ASSERT_TRUE(!parse_sampled_copy_block_env("0"));
  ASSERT_TRUE(!parse_sampled_copy_block_env("false"));
  ASSERT_TRUE(!parse_sampled_copy_block_env("OFF"));

  // Masked vocab entries (`vocab_map[r] == 0xFFFFFFFFu`) must NEVER be sampled even if they hold
  // the largest raw logit (+100.0f).
  const float logits[6] = {100.0f, -2.0f, 1.0f, 99.0f, 2.0f, 88.0f};
  const uint32_t vmap[6] = {0xFFFFFFFFu, 10u, 20u, 0xFFFFFFFFu, 40u, 0xFFFFFFFFu};
  for (uint32_t step = 0u; step < 64u; ++step) {
    const uint32_t idx = token_select_sample_cpu_ref(logits, 6u, 0.7f, 4u, 0.95f, 12345ULL, step,
                                                     0u, vmap);
    ASSERT_TRUE(idx == 1u || idx == 2u || idx == 4u);
  }

  // IEEE-754 binary32 open-interval `(0, 1)` & finite Gumbel-score invariant across extreme words:
  // `philox_uniform_01(0xFFFFFFFFu)` MUST stay strictly `< 1.0f` (`1 - 2^-24`, never half-ULP
  // rounding up to `1.0f` where `-log(-log(1.0f)) == +Inf`).
  for (uint32_t r : {0u, 1u, 0x1FFu, 0x7FFFFFFFu, 0xFFFFFC00u, 0xFFFFFE00u, 0xFFFFFF00u,
                     0xFFFFFFFFu}) {
    const float u = philox_uniform_01(r);
    ASSERT_TRUE(u > 0.0f);
    ASSERT_TRUE(u < 1.0f);
    const float gumbel = -std::log(-std::log(u));
    ASSERT_TRUE(std::isfinite(gumbel));
  }
}

ARCJET_TEST(t42_sampled_committed_only_lookup_sync_preserves_multi_step_tv_zero) {
  using namespace arcjet::models::qwen4;
  using namespace arcjet::xe::gemv;

  // Regression test for MUST-FIX 2 (TV == 0.0 across Fast Path A <-> Neural MTP transitions):
  // Step 0 at pos0 = 8 proposes deterministic lookup [2, 1] (`cur_token = 5`), rejects at j = 0
  // when `target_sampled[0] == 0 != 2`, and commits `0` to history (pos 8).
  // At Step 1 (`pos1 = 9`, `cur_token = 0`), `lookup_proposer_` is synced ONLY to committed history
  // (NOT rejected `target_sampled[1]`), so the decision to enter Fast Path A (`Philox(..., pos=9,
  // subseq=0)`) vs Neural MTP (`verify_draft_stochastic_sparse_topk` using `subseq >= 1`) is
  // conditionally independent of `Philox(..., pos=9, subseq=0)`!
  constexpr uint32_t V = 4u;
  const float logits[V] = {0.0f, 0.0f, 0.0f, 0.0f};  // Exact uniform 0.25 each
  TokenSelectTopKOutput target_tk[2]{};
  target_tk[0].header.count = V;
  for (uint32_t i = 0; i < V; ++i) target_tk[0].candidates[i] = {logits[i], i};
  target_tk[1] = target_tk[0];

  TokenSelectTopKOutput draft_probs{};
  draft_probs.header.count = V;
  for (uint32_t i = 0; i < V; ++i) draft_probs.candidates[i] = {0.25f, i};

  PromptLookupConfig lcfg{};
  lcfg.enabled = true;
  lcfg.min_ngram = 2u;
  lcfg.max_ngram = 3u;
  lcfg.min_draft = 1u;
  PromptLookupProposer proposer_fixed(lcfg);
  PromptLookupProposer proposer_leaked(lcfg);

  constexpr uint64_t kTrials = 40000ULL;
  uint64_t counts_fixed[V] = {};
  uint64_t counts_leaked[V] = {};
  uint64_t n_after_reject0 = 0ULL;
  std::vector<uint32_t> hist;
  hist.reserve(16u);

  auto sample_neural_step = [&](uint64_t seed, uint32_t pos) -> uint32_t {
    // Sample draft `d0 ~ draft_probs` on `subseq = 1`, then Leviathan-Chen verify on `subseq >= 16`.
    const float u_d = philox_uniform_01(
        philox4x32_10(static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32u), pos, 1u)
            .v[0]);
    uint32_t d0 = std::min<uint32_t>(V - 1u, static_cast<uint32_t>(u_d * static_cast<float>(V)));
    const auto dec = verify_draft_stochastic_sparse_topk(&d0, &draft_probs, 1u, target_tk, 1.0f,
                                                         1.0f, V, seed, pos);
    return dec.emitted_tokens[0];
  };

  for (uint64_t t = 0ULL; t < kTrials; ++t) {
    const uint64_t seed = 0x517CC1B727220A95ULL ^ (t * 0x9E3779B97F4A7C15ULL + 3ULL);
    proposer_fixed.clear();
    proposer_leaked.clear();
    // Committed history has `[3, 5, 2, 1, 1]` twice and no prior `0`, ending in `3` (len = 11);
    // `cur_token = 5` at `pos0 = 11` matches 2-gram `[3, 5]` and proposes `lookup0 = [2, 1, 1]`.
    // When `target0[0] == 0 != 2` (reject at `j = 0`), Step 1 is at `pos1 = 12` with `cur_token = 0`:
    //   - Leaked Ouroboros records `[0, 1, ...]` iff `target0[1] == 1` (`Philox(seed, 12, 0) -> 1`),
    //     routing Step 1 to Fast Path A (`Philox(seed, 12, 0) == 1`) 100% of the time when `U_12 -> 1`
    //     plus 25% of the remaining 75% via independent Neural MTP -> `P(tok1 == 1) = 0.4375` (`TV = 0.1875`).
    //   - Fixed committed-only `sync_to_history` never touches `target0[1..]`, preserving `TV == 0.0`!
    hist.assign({3u, 5u, 2u, 1u, 1u, 3u, 5u, 2u, 1u, 1u, 3u});
    proposer_fixed.sync_to_history(hist.data(), hist.size());
    proposer_leaked.sync_to_history(hist.data(), hist.size());

    uint32_t lookup0[3] = {};
    uint32_t mn0 = 0u;
    const uint32_t k0 = proposer_fixed.propose(5u, 3u, lookup0, &mn0);
    ASSERT_EQ(k0, 3u);

    uint32_t target0[4] = {};
    for (uint32_t r = 0u; r <= k0; ++r) {
      target0[r] = token_select_sample_cpu_ref(logits, V, 1.0f, V, 1.0f, seed, 11u + r, 0u);
    }
    uint32_t em0[4] = {};
    uint32_t em0_n = 0u;
    const uint32_t acc0 = verify_copy_block_sampled(lookup0, k0, target0, em0, &em0_n);
    hist.push_back(5u);
    for (uint32_t i = 0u; i < acc0; ++i) hist.push_back(em0[i]);

    // Fixed production path (`temp > 0`): committed-only `sync_to_history`, NO `record_verified_tail`.
    proposer_fixed.sync_to_history(hist.data(), hist.size());

    // Counterfactual leaked path (demonstrating why Ouroboros rejected-tail is greedy-only):
    proposer_leaked.sync_to_history(hist.data(), hist.size());
    if (acc0 < k0) {
      uint32_t tail_buf[PromptLookupProposer::kVerifiedTailCapacity] = {};
      const uint32_t tail_n = extract_verified_tail(
          lookup0, k0, target0, acc0, tail_buf, PromptLookupProposer::kVerifiedTailCapacity);
      if (tail_n >= 2u) proposer_leaked.record_verified_tail(tail_buf, tail_n);
    }

    if (acc0 == 0u && em0[0] == 0u) {
      uint32_t lookup1[3] = {};
      uint32_t mn1 = 0u;
      const uint32_t k1_fixed = proposer_fixed.propose(0u, 2u, lookup1, &mn1);
      const uint32_t tok1_fixed =
          (k1_fixed > 0u)
              ? token_select_sample_cpu_ref(logits, V, 1.0f, V, 1.0f, seed, 12u, 0u)
              : sample_neural_step(seed, 12u);
      counts_fixed[tok1_fixed]++;

      const uint32_t k1_leaked = proposer_leaked.propose(0u, 2u, lookup1, &mn1);
      const uint32_t tok1_leaked =
          (k1_leaked > 0u)
              ? token_select_sample_cpu_ref(logits, V, 1.0f, V, 1.0f, seed, 12u, 0u)
              : sample_neural_step(seed, 12u);
      counts_leaked[tok1_leaked]++;
      n_after_reject0++;
    }
  }
  ASSERT_TRUE(n_after_reject0 > 5000ULL);
  double tv_fixed = 0.0;
  double tv_leaked = 0.0;
  for (uint32_t v = 0; v < V; ++v) {
    const double emp_fixed =
        static_cast<double>(counts_fixed[v]) / static_cast<double>(n_after_reject0);
    const double emp_leaked =
        static_cast<double>(counts_leaked[v]) / static_cast<double>(n_after_reject0);
    tv_fixed += 0.5 * std::fabs(emp_fixed - 0.25);
    tv_leaked += 0.5 * std::fabs(emp_leaked - 0.25);
  }
  ASSERT_TRUE(tv_fixed < 0.015);
  ASSERT_TRUE(tv_leaked > 0.15);
}

ARCJET_TEST(t50_agspec_dual_shadow_corpus_persistence_and_copy_phase_caps) {
  using arcjet::models::qwen4::CopyBlockConfig;
  using arcjet::models::qwen4::CopyBlockPolicy;
  using arcjet::models::qwen4::CopyPhase;
  using arcjet::models::qwen4::PromptLookupConfig;
  using arcjet::models::qwen4::PromptLookupProposer;

  // 1. Build a small byte-level piece table so AgSpec can convert raw tokens -> text -> escaped/diff tokens
  std::vector<std::string> id_to_piece(256);
  for (uint32_t c = 0; c < 256; ++c) id_to_piece[c] = std::string(1, static_cast<char>(c));
  auto encode_bytes = [](std::string_view s) {
    std::vector<uint32_t> out;
    out.reserve(s.size());
    for (unsigned char c : s) out.push_back(static_cast<uint32_t>(c));
    return out;
  };
  auto encode_callback = [&](std::string_view s, std::vector<uint32_t>* out) -> bool {
    *out = encode_bytes(s);
    return true;
  };

  PromptLookupConfig lcfg;
  lcfg.min_ngram = 3u;
  lcfg.max_ngram = 4u;
  lcfg.use_global_corpus = false;
  lcfg.agspec_shadow = true;
  lcfg.max_draft_len = 24u;
  PromptLookupProposer proposer(lcfg);
  proposer.set_shadow_piece_table(&id_to_piece, encode_callback);

  // Ingest raw source code containing quotes, backslashes, and newlines.
  const std::string raw_code =
      "int answer() {\n"
      "  const char* msg = \"hello\\world\";\n"
      "  return 42;\n"
      "}\n";
  const auto raw_toks = encode_bytes(raw_code);
  proposer.ingest_prompt(raw_toks.data(), raw_toks.size(), /*is_code_or_tool=*/true);

  // Query with JSON-escaped prefix `\"hello\\\\world\";\\n  return ` -> must hit AgSpec shadow index!
  const auto json_prefix = encode_bytes(R"(msg = \"hello\\world\";\n)");
  std::vector<uint32_t> drafts(24, 0u);
  uint32_t match_len = 0u;
  uint32_t n = proposer.propose(json_prefix.data(), json_prefix.size(), drafts.data(), &match_len);
  ASSERT_TRUE(match_len >= 6u);
  ASSERT_TRUE(n >= 4u);
  std::string drafted;
  for (uint32_t i = 0; i < n; ++i) drafted.push_back(static_cast<char>(drafts[i]));
  ASSERT_TRUE(drafted.rfind("  return 42;", 0) == 0);

  // Query with unified-diff `+` prefix -> also hits shadow diff index!
  const auto diff_prefix = encode_bytes("+\tint answer() {\n+  const char* msg = ");
  // Check raw newline diff `+  const char* msg = ` matches!
  const auto diff_line_prefix = encode_bytes("+int answer() {\n+  const char* ");
  n = proposer.propose(diff_line_prefix.data(), diff_line_prefix.size(), drafts.data(), &match_len);
  ASSERT_TRUE(match_len >= 4u);
  ASSERT_TRUE(n >= 3u);

  // 2. Persistent workspace corpus atomic save / load + CRC32C corruption check
  const std::string tmp_path = "/tmp/arcjet_t50_suffix_corpus_test.bin";
  arcjet::models::qwen4::GlobalSuffixCorpus::instance().clear();
  std::remove(tmp_path.c_str());
  ASSERT_TRUE(proposer.save_global_corpus(tmp_path));

  PromptLookupProposer restored(lcfg);
  ASSERT_TRUE(restored.load_global_corpus(tmp_path));
  uint32_t rmatch = 0u;
  const uint32_t rn = restored.propose(json_prefix.data(), json_prefix.size(), drafts.data(), &rmatch);
  ASSERT_TRUE(rmatch >= 6u);
  ASSERT_TRUE(rn >= 4u);

  // Also verify GlobalSuffixCorpus::instance() itself is persisted/restored (even if saved from an empty proposer)
  const auto global_phrase = encode_bytes("cross_request_global_corpus_persistence_token_span();");
  arcjet::models::qwen4::GlobalSuffixCorpus::instance().clear();
  arcjet::models::qwen4::GlobalSuffixCorpus::instance().publish(
      global_phrase.data(), global_phrase.size());
  PromptLookupConfig gcfg = lcfg;
  gcfg.use_global_corpus = true;
  PromptLookupProposer empty_saver(gcfg);
  ASSERT_TRUE(empty_saver.save_global_corpus(tmp_path));
  arcjet::models::qwen4::GlobalSuffixCorpus::instance().clear();
  ASSERT_EQ(arcjet::models::qwen4::GlobalSuffixCorpus::instance().total_published(), uint64_t(0));
  ASSERT_TRUE(empty_saver.load_global_corpus(tmp_path));
  ASSERT_TRUE(arcjet::models::qwen4::GlobalSuffixCorpus::instance().total_published() >=
              global_phrase.size());

  // Verify copy-ctor & copy-assignment preserve shadow_ring_ AND propose(cur_token) queries shadow_ring_!
  PromptLookupProposer copied_proposer(proposer);
  uint32_t cmatch = 0u;
  ASSERT_TRUE(copied_proposer.propose(json_prefix.data(), json_prefix.size(), drafts.data(), &cmatch) >= 4u);
  for (size_t i = 0; i + 1 < json_prefix.size(); ++i) copied_proposer.feed_token(json_prefix[i]);
  uint32_t matched_n_cur = 0u;
  ASSERT_TRUE(copied_proposer.propose(json_prefix.back(), 16u, drafts.data(), &matched_n_cur) >= 4u);

  // Empty corpus paths must be rejected cleanly
  ASSERT_TRUE(!empty_saver.save_global_corpus(""));
  ASSERT_TRUE(!empty_saver.load_global_corpus(""));

  // Flip a byte in the file -> CRC32C check must reject cleanly!
  {
    FILE* fp = std::fopen(tmp_path.c_str(), "r+b");
    ASSERT_TRUE(fp != nullptr);
    std::fseek(fp, -4, SEEK_END);
    int b = std::fgetc(fp);
    std::fseek(fp, -4, SEEK_END);
    std::fputc(b ^ 0xFF, fp);
    std::fclose(fp);
  }
  PromptLookupProposer corrupted(lcfg);
  ASSERT_TRUE(!corrupted.load_global_corpus(tmp_path));
  std::remove(tmp_path.c_str());

  // 3. CopyBlockPolicy phase-aware draft cap: kThink <= 6 vs kCodeOrTool up to 24..32
  CopyBlockConfig ccfg;
  ccfg.probe_window = 0u;
  ccfg.think_max_draft_len = 6u;
  ccfg.code_max_draft_len = 24u;
  CopyBlockPolicy policy(ccfg);

  const uint32_t long_lookup[24] = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,
                                    22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33};
  policy.set_phase(CopyPhase::kThink);
  auto plan_think = policy.plan_step(long_lookup, 24u, /*match_len=*/16u);
  ASSERT_EQ(plan_think.draft_len, uint32_t(6));

  policy.set_phase(CopyPhase::kCodeOrTool);
  auto plan_code = policy.plan_step(long_lookup, 24u, /*match_len=*/16u);
  ASSERT_EQ(plan_code.draft_len, uint32_t(24));

  // observe_emitted_text auto-switches phases across <think>, </think>, <tool_call>, and ``` without 64B oscillation
  policy.observe_emitted_text("<think>pondering");
  ASSERT_EQ(static_cast<int>(policy.phase()), static_cast<int>(CopyPhase::kThink));
  // decide() enforces phase_draft_cap(kThink) == 6: the extended ladder now maps that cap to rung 6
  // (previously cap 6 blocked every rung >= 8, so the think phase never went wide).
  ASSERT_EQ(policy.phase_draft_cap(CopyPhase::kThink), uint32_t(6));
  ASSERT_EQ(policy.decide(/*extension=*/16u, /*avail=*/24u).len, uint32_t(6));
  policy.observe_emitted_text("</think>Calling tool:\n<tool_call>");
  ASSERT_EQ(static_cast<int>(policy.phase()), static_cast<int>(CopyPhase::kCodeOrTool));
  ASSERT_EQ(policy.decide(/*extension=*/16u, /*avail=*/24u).len, uint32_t(8));
  policy.observe_emitted_text("</tool_call>");
  ASSERT_EQ(static_cast<int>(policy.phase()), static_cast<int>(CopyPhase::kProse));
  policy.observe_emitted_text("```cpp\n");
  ASSERT_EQ(static_cast<int>(policy.phase()), static_cast<int>(CopyPhase::kCodeOrTool));
  // Subsequent plain characters must NOT re-trigger the ``` fence toggle!
  for (int k = 0; k < 20; ++k) policy.observe_emitted_text("int x = 1; ");
  ASSERT_EQ(static_cast<int>(policy.phase()), static_cast<int>(CopyPhase::kCodeOrTool));
  policy.reset_request();
  ASSERT_EQ(static_cast<int>(policy.phase()), static_cast<int>(CopyPhase::kProse));
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
