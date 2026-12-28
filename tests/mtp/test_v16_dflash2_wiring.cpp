#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <string>
#include <vector>

#include "arcjet/engine_iface.h"
#include "dflash2_config.h"
#include "mtp_runner.h"
#include "test_harness.h"

namespace {

using namespace arcjet;
using namespace arcjet::models::qwen4;

std::vector<double> compute_exact_target_probs(const std::vector<float>& logits,
                                               float temperature,
                                               uint32_t top_k,
                                               float top_p,
                                               float min_p) {
  const size_t V = logits.size();
  std::vector<std::pair<uint32_t, double>> cands;
  cands.reserve(V);
  double max_l = -1e30;
  for (size_t i = 0u; i < V; ++i) {
    if (std::isfinite(logits[i])) {
      cands.emplace_back(static_cast<uint32_t>(i), static_cast<double>(logits[i]));
      if (logits[i] > max_l) max_l = logits[i];
    }
  }
  std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
    if (a.second != b.second) return a.second > b.second;
    return a.first < b.first;
  });
  if (top_k > 0u && top_k < cands.size()) cands.resize(top_k);
  const double inv_t = 1.0 / static_cast<double>(temperature);
  if (min_p > 0.0f && !cands.empty()) {
    const double thresh = cands[0].second + std::log(static_cast<double>(min_p)) * temperature;
    size_t keep = 1u;
    while (keep < cands.size() && cands[keep].second >= thresh) ++keep;
    cands.resize(keep);
  }
  double sum = 0.0;
  std::vector<double> ps(cands.size(), 0.0);
  const double m = cands[0].second;
  for (size_t i = 0u; i < cands.size(); ++i) {
    ps[i] = std::exp((cands[i].second - m) * inv_t);
    sum += ps[i];
  }
  for (double& p : ps) p /= sum;
  if (top_p > 0.0f && top_p < 1.0f && cands.size() > 1u) {
    double cum = 0.0;
    size_t keep = 0u;
    for (size_t i = 0u; i < cands.size(); ++i) {
      cum += ps[i];
      keep = i + 1u;
      if (cum >= static_cast<double>(top_p)) break;
    }
    cands.resize(keep);
    ps.resize(keep);
    double renorm = 0.0;
    for (double p : ps) renorm += p;
    for (double& p : ps) p /= renorm;
  }
  std::vector<double> out(V, 0.0);
  for (size_t i = 0u; i < cands.size(); ++i) out[cands[i].first] = ps[i];
  return out;
}

uint32_t sample_categorical(const std::vector<double>& probs, uint64_t& rng_state) {
  rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
  const double u = static_cast<double>((rng_state >> 11) * (1.0 / 9007199254740992.0));
  double cum = 0.0;
  for (size_t i = 0u; i < probs.size(); ++i) {
    cum += probs[i];
    if (u < cum) return static_cast<uint32_t>(i);
  }
  return static_cast<uint32_t>(probs.size() - 1u);
}

ARCJET_TEST(draft_provider_env_accepts_mtp_dflash2_auto) {
  {
    auto r = parse_draft_provider_env(nullptr);
    ASSERT_TRUE(r.ok());
    ASSERT_EQ(r.value(), DraftProviderKind::kMtp);
  }
  ASSERT_EQ(parse_draft_provider_env("").value(), DraftProviderKind::kMtp);
  ASSERT_EQ(parse_draft_provider_env("mtp").value(), DraftProviderKind::kMtp);
  ASSERT_EQ(parse_draft_provider_env("dflash2").value(), DraftProviderKind::kDflash2);
  ASSERT_EQ(parse_draft_provider_env("AUTO").value(), DraftProviderKind::kAuto);
  ASSERT_EQ(parse_draft_provider_env("Auto").value(), DraftProviderKind::kAuto);
  ASSERT_EQ(std::string(draft_provider_kind_name(DraftProviderKind::kMtp)), std::string("mtp"));
  ASSERT_EQ(std::string(draft_provider_kind_name(DraftProviderKind::kDflash2)),
            std::string("dflash2"));
  ASSERT_EQ(std::string(draft_provider_kind_name(DraftProviderKind::kAuto)), std::string("auto"));
  for (const char* bad : {"mtp2", "dflash", "auto2", " auto", "auto "}) {
    auto r = parse_draft_provider_env(bad);
    ASSERT_TRUE(!r.ok());
    ASSERT_TRUE(r.error() == ErrorCode::INVALID_ARGUMENT);
  }
}

ARCJET_TEST(dflash2_k_env_parser) {
  ASSERT_EQ(parse_dflash2_k_env(nullptr).value(), 6u);
  ASSERT_EQ(parse_dflash2_k_env("").value(), 6u);
  ASSERT_EQ(parse_dflash2_k_env("auto").value(), 0u);
  ASSERT_EQ(parse_dflash2_k_env("AUTO").value(), 0u);
  for (uint32_t k = 1u; k <= 7u; ++k) {
    const std::string s = std::to_string(k);
    auto r = parse_dflash2_k_env(s.c_str());
    ASSERT_TRUE(r.ok());
    ASSERT_EQ(r.value(), k);
  }
  for (const char* bad : {"0", "8", "9", "-1", "+4", " 4", "4 ", "4x", "k4", "10"}) {
    auto r = parse_dflash2_k_env(bad);
    ASSERT_TRUE(!r.ok());
    ASSERT_TRUE(r.error() == ErrorCode::INVALID_ARGUMENT);
  }
}

ARCJET_TEST(dflash2_tap_capture_indices_match_dari_ai_agent_spec) {
  // dari-ai/Qwen4-35B-A3B-DFlash2-Agent: target_layer_ids = [19, 23, 27, 31, 35]
  // Captured at attention inputs (HC4 attn_mix output) of layers [20, 24, 28, 32, 36].
  const Dflash2Config cfg{};
  ASSERT_EQ(Dflash2Config::kNumTargetLayers, 5u);
  const std::array<uint32_t, 5> expected_target = {19u, 23u, 27u, 31u, 35u};
  const std::array<uint32_t, 5> expected_attn = {20u, 24u, 28u, 32u, 36u};
  for (size_t i = 0u; i < 5u; ++i) {
    ASSERT_EQ(cfg.target_layer_ids[i], expected_target[i]);
  }
  uint32_t matched = 0u;
  for (uint32_t l = 0u; l < 48u; ++l) {
    uint32_t slot = 99u;
    const bool hit = dflash2_tap_slot_for_attention_layer(l, &slot);
    bool should_hit = false;
    uint32_t expected_slot = 0u;
    for (uint32_t s = 0u; s < 5u; ++s) {
      if (l == expected_attn[s]) {
        should_hit = true;
        expected_slot = s;
      }
    }
    ASSERT_EQ(hit, should_hit);
    if (hit) {
      ASSERT_EQ(slot, expected_slot);
      ++matched;
    }
  }
  ASSERT_EQ(matched, 5u);
}

ARCJET_TEST(dflash2_choose_k_cost_model_v18) {
  ASSERT_EQ(dflash2_choose_k(0.8, 7.5, 34.0, 7.5, 1u, 7u), 0u);
  ASSERT_EQ(dflash2_choose_k(0.8, 7.5, 34.0, 7.5, 32u, 0u), 0u);
  ASSERT_TRUE(dflash2_choose_k(1.0, 0.5, 1.0, 0.01, 4u, 7u) <= 3u);
  ASSERT_TRUE(dflash2_choose_k(1.0, 0.5, 1.0, 0.01, 32u, 4u) <= 4u);
  ASSERT_EQ(dflash2_choose_k(0.0, 7.5, 34.0, 7.5, 32u, 7u), 1u);
  ASSERT_EQ(dflash2_choose_k(1.0, 0.5, 1.0, 0.01, 32u, 7u), 7u);
  // v1.8 single-pass M<=8 + 2LVL=cpu: high-accept coding/agent chooses K >= 5; low-accept <= 2.
  const uint32_t k_agent = dflash2_choose_k(0.85, 7.5, 34.0, 7.5, 64u, 7u);
  const uint32_t k_cold = dflash2_choose_k(0.20, 7.5, 34.0, 7.5, 64u, 7u);
  ASSERT_TRUE(k_agent >= 5u);
  ASSERT_TRUE(k_cold <= 2u);
  ASSERT_TRUE(k_agent > k_cold);
}

ARCJET_TEST(dflash2_t07_leviathan_chen_sparse_topk_exact_tv_zero) {
  constexpr uint32_t V = 40u;
  constexpr float T = 0.7f;
  constexpr uint32_t top_k = 20u;
  constexpr float top_p = 0.95f;

  // Target logits (moderately flat so point-mass greedy collapses to ~25% while Leviathan-Chen
  // calibrated sampling preserves >= 75% acceptance with exact analytical TV == 0.0!).
  std::vector<float> target_logits(V, -6.0f);
  for (uint32_t i = 0u; i < 16u; ++i) {
    target_logits[i] = 2.0f - 0.18f * static_cast<float>(i);
  }
  const std::vector<double> p_exact =
      compute_exact_target_probs(target_logits, T, top_k, top_p, 0.0f);

  // Build TokenSelectTopKOutput rows (K=7 draft positions + 1 bonus row = M=8).
  auto build_topk_row = [&](const std::vector<float>& logits) {
    xe::gemv::TokenSelectTopKOutput row{};
    std::vector<std::pair<uint32_t, float>> items;
    for (uint32_t i = 0u; i < V; ++i) items.emplace_back(i, logits[i]);
    std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
      return a.second > b.second;
    });
    const uint32_t cnt = std::min<uint32_t>(top_k, V);
    row.header.count = cnt;
    for (uint32_t i = 0u; i < cnt; ++i) {
      row.candidates[i].id = items[i].first;
      row.candidates[i].logit = items[i].second;
    }
    return row;
  };

  // Part A: When q == p identically across all K=7 positions, acceptance is 100% (7/7 -> 8 emitted).
  {
    std::array<xe::gemv::TokenSelectTopKOutput, 8> tgt_rows{};
    for (uint32_t r = 0u; r < 8u; ++r) tgt_rows[r] = build_topk_row(target_logits);
    Dflash2BlockResult blk{};
    blk.count = 7u;
    uint32_t max_c = 0u;
    for (uint32_t j = 0u; j < 7u; ++j) {
      blk.tokens[j] = j % 5u;
      uint32_t c = 0u;
      for (uint32_t t = 0u; t < V && c < kDflash2MaxSelectorTopK; ++t) {
        if (p_exact[t] > 0.0) {
          blk.candidates[j][c] = t;
          blk.probs[j][c] = static_cast<float>(p_exact[t]);
          ++c;
        }
      }
      if (c > max_c) max_c = c;
    }
    blk.candidate_count = max_c;
    for (uint64_t seed = 1ULL; seed <= 32ULL; ++seed) {
      const VerifyDecision dec = verify_dflash2_block_sampled_sparse_topk(
          blk, tgt_rows.data(), V, T, top_p, top_k, seed, 100u);
      ASSERT_EQ(dec.accepted_count, 7u);
      ASSERT_EQ(dec.emitted_tokens.size(), 8u);
    }
  }

  // Part B: Perturbed draft q != p (realistic KL-trained DFlash2 draft head at T=0.7):
  // Prove Monte Carlo TV(emitted_pos0, p_exact) -> 0 AND acceptance rate >= 75%!
  std::vector<float> draft_logits = target_logits;
  for (uint32_t i = 0u; i < 16u; ++i) {
    draft_logits[i] += ((i & 1u) == 0u) ? 0.25f : -0.22f;
  }
  const std::vector<double> q_draft =
      compute_exact_target_probs(draft_logits, T, kDflash2MaxSelectorTopK, 1.0f, 0.0f);

  std::array<xe::gemv::TokenSelectTopKOutput, 2> tgt_rows{};
  tgt_rows[0] = build_topk_row(target_logits);
  tgt_rows[1] = build_topk_row(target_logits);

  Dflash2BlockResult blk{};
  blk.count = 1u;
  uint32_t c = 0u;
  for (uint32_t t = 0u; t < V && c < kDflash2MaxSelectorTopK; ++t) {
    if (q_draft[t] > 0.0) {
      blk.candidates[0][c] = t;
      blk.probs[0][c] = static_cast<float>(q_draft[t]);
      ++c;
    }
  }
  blk.candidate_count = c;

  constexpr uint64_t kTrials = 60000ULL;
  std::vector<uint64_t> hist(V, 0ULL);
  uint64_t accepted_total = 0ULL;
  uint64_t rng_state = 0x123456789ABCDEFULL;
  for (uint64_t t = 0ULL; t < kTrials; ++t) {
    blk.tokens[0] = sample_categorical(q_draft, rng_state);
    const VerifyDecision dec = verify_dflash2_block_sampled_sparse_topk(
        blk, tgt_rows.data(), V, T, top_p, top_k, 0xA11CE000ULL + t, 42u);
    ASSERT_TRUE(!dec.emitted_tokens.empty());
    const uint32_t emitted0 = dec.emitted_tokens[0];
    ASSERT_TRUE(emitted0 < V);
    hist[emitted0]++;
    accepted_total += dec.accepted_count;
  }

  double tv = 0.0;
  for (uint32_t i = 0u; i < V; ++i) {
    const double emp = static_cast<double>(hist[i]) / static_cast<double>(kTrials);
    tv += 0.5 * std::fabs(emp - p_exact[i]);
  }
  const double accept_rate = static_cast<double>(accepted_total) / static_cast<double>(kTrials);
  // Analytical TV == 0.0; Monte Carlo error at 60k trials is ~0.004 (< 0.015).
  ASSERT_TRUE(tv < 0.015);
  // Acceptance must stay high (>= 75%), far above point-mass argmax collapse (~p_exact[0] ~ 24%).
  ASSERT_TRUE(accept_rate >= 0.75);
  ASSERT_TRUE(accept_rate > p_exact[0] * 2.5);
}

ARCJET_TEST(dflash2_t07_leviathan_chen_full_logits_exact_tv_zero_and_minp) {
  constexpr uint32_t V = 32u;
  constexpr float T = 0.7f;
  constexpr float top_p = 0.95f;

  std::vector<float> target_logits(V, -5.0f);
  for (uint32_t i = 0u; i < 14u; ++i) {
    target_logits[i] = 2.2f - 0.20f * static_cast<float>(i);
  }
  std::vector<float> draft_logits = target_logits;
  for (uint32_t i = 0u; i < 14u; ++i) {
    draft_logits[i] += ((i % 3u) == 0u) ? 0.28f : -0.18f;
  }

  // Test both `top_k = 0, min_p = 0.0` (--bench-tg --temp 0.7) AND `top_k = 0, min_p = 0.08`.
  for (const float min_p : {0.0f, 0.08f}) {
    const std::vector<double> p_exact =
        compute_exact_target_probs(target_logits, T, /*top_k=*/0u, top_p, min_p);
    const std::vector<double> q_draft =
        compute_exact_target_probs(draft_logits, T, kDflash2MaxSelectorTopK, 1.0f, 0.0f);

    std::vector<float> target_rows(2u * V, 0.0f);
    std::copy(target_logits.begin(), target_logits.end(), target_rows.begin());
    std::copy(target_logits.begin(), target_logits.end(), target_rows.begin() + V);

    Dflash2BlockResult blk{};
    blk.count = 1u;
    uint32_t c = 0u;
    for (uint32_t t = 0u; t < V && c < kDflash2MaxSelectorTopK; ++t) {
      if (q_draft[t] > 0.0) {
        blk.candidates[0][c] = t;
        blk.probs[0][c] = static_cast<float>(q_draft[t]);
        ++c;
      }
    }
    blk.candidate_count = c;

    constexpr uint64_t kTrials = 40000ULL;
    std::vector<uint64_t> hist(V, 0ULL);
    uint64_t accepted_total = 0ULL;
    uint64_t rng_state = (min_p > 0.0f) ? 0xBEEF1234ULL : 0xCAFE5678ULL;
    for (uint64_t t = 0ULL; t < kTrials; ++t) {
      blk.tokens[0] = sample_categorical(q_draft, rng_state);
      const VerifyDecision dec = verify_dflash2_block_sampled_full_logits(
          blk, target_rows.data(), V, T, top_p, /*top_k=*/0u, min_p, 0xD00D0000ULL + t, 17u);
      ASSERT_TRUE(!dec.emitted_tokens.empty());
      hist[dec.emitted_tokens[0]]++;
      accepted_total += dec.accepted_count;
    }

    double tv = 0.0;
    for (uint32_t i = 0u; i < V; ++i) {
      const double emp = static_cast<double>(hist[i]) / static_cast<double>(kTrials);
      tv += 0.5 * std::fabs(emp - p_exact[i]);
    }
    const double accept_rate = static_cast<double>(accepted_total) / static_cast<double>(kTrials);
    ASSERT_TRUE(tv < 0.015);
    ASSERT_TRUE(accept_rate >= 0.72);
  }
}

ARCJET_TEST(auto_draft_regime_cold_chat_safe_and_coding_switch_hysteresis) {
  // 1. Cold short prose chat (`structured_context = false`): MUST stay on blk.40 (zero regression!).
  {
    AutoDraftRegimeController c;
    c.reset();
    for (uint32_t step = 0u; step < 20u; ++step) {
      ASSERT_TRUE(!c.use_dflash2(/*dflash2_available=*/true, /*structured_context=*/false));
      c.observe_mtp(/*emitted=*/2u, /*step_ms=*/62.0, /*accepted=*/1u, /*drafted=*/3u);
    }
    ASSERT_EQ(c.dflash2_samples(), 0u);
    ASSERT_EQ(c.mtp_samples(), 20u);
    ASSERT_TRUE(!c.dflash2_is_current_arm());
  }

  // 2. Structured coding/tool/agent turn (`structured_context = true`):
  //    Probes DFlash2 first, measures MTP once, then keeps DFlash2 when tau >= 3.2 and faster!
  {
    AutoDraftRegimeController c;
    c.reset();
    c.set_probe_interval(6u);
    ASSERT_TRUE(c.use_dflash2(/*dflash2_available=*/true, /*structured_context=*/true));
    c.observe_dflash2(/*emitted=*/5u, /*step_ms=*/85.0, /*accepted=*/4u, /*drafted=*/6u);
    // Second step measures MTP once to ground live tok/ms.
    ASSERT_TRUE(!c.use_dflash2(true, true));
    c.observe_mtp(/*emitted=*/3u, /*step_ms=*/72.0, /*accepted=*/2u, /*drafted=*/3u);
    // DFlash2: 5/85 = 0.0588 tok/ms (tau=5.0 >= 3.2) vs MTP: 3/72 = 0.0417 tok/ms -> DFlash2 wins!
    ASSERT_TRUE(c.use_dflash2(true, true));
    ASSERT_TRUE(c.dflash2_is_current_arm());

    // Anti-thrash dwell + hysteresis band: a single mediocre step (tau = 3.0 >= 2.75) MUST NOT
    // immediately bounce back to MTP!
    c.observe_dflash2(/*emitted=*/3u, /*step_ms=*/80.0, /*accepted=*/2u, /*drafted=*/6u);
    ASSERT_TRUE(c.use_dflash2(true, true));
    ASSERT_TRUE(c.dflash2_is_current_arm());

    // Sustained cold low-accept drop (tau = 2.0 < 2.75): drops cleanly back to blk.40!
    bool exited_to_mtp = false;
    for (uint32_t i = 0u; i < 12u; ++i) {
      const bool choose_df = c.use_dflash2(true, true);
      if (!choose_df && !c.last_decision_was_probe()) {
        exited_to_mtp = true;
        break;
      }
      if (choose_df) {
        c.observe_dflash2(/*emitted=*/2u, /*step_ms=*/95.0, /*accepted=*/1u, /*drafted=*/6u);
      } else {
        c.observe_mtp(/*emitted=*/3u, /*step_ms=*/72.0, /*accepted=*/2u, /*drafted=*/3u);
      }
    }
    ASSERT_TRUE(exited_to_mtp);
    ASSERT_TRUE(!c.dflash2_is_current_arm());

    // Periodic probe re-enters DFlash2 when acceptance & speed recover!
    bool saw_probe = false;
    for (uint32_t i = 0u; i < 10u; ++i) {
      if (c.use_dflash2(true, true)) {
        saw_probe = true;
        c.observe_dflash2(/*emitted=*/6u, /*step_ms=*/85.0, /*accepted=*/5u, /*drafted=*/6u);
      } else {
        c.observe_mtp(/*emitted=*/3u, /*step_ms=*/72.0, /*accepted=*/2u, /*drafted=*/3u);
      }
    }
    ASSERT_TRUE(saw_probe);
    // Feed sustained fast DFlash2 steps until EMA recovers above 3.20 & >1.05x MTP.
    for (uint32_t i = 0u; i < 16u; ++i) {
      c.observe_dflash2(/*emitted=*/6u, /*step_ms=*/80.0, /*accepted=*/5u, /*drafted=*/6u);
    }
    bool reentered = false;
    for (uint32_t i = 0u; i < 8u; ++i) {
      if (c.use_dflash2(true, true) && c.dflash2_is_current_arm()) {
        reentered = true;
        break;
      }
    }
    ASSERT_TRUE(reentered);
  }
}

ARCJET_TEST(wide_copy_block_priority_before_dflash2_and_cache_key_isolation) {
  // Wide copy-block priority remains ON before DFlash2/cascade on both greedy & sampled runs.
  ASSERT_TRUE(v18_prefer_wide_copy_block_before_cascade(
      /*copy_block_active=*/true, /*prompt_lookup=*/true, /*sampled=*/false,
      /*sampled_copy_block_enabled=*/true));
  ASSERT_TRUE(v18_prefer_wide_copy_block_before_cascade(
      /*copy_block_active=*/true, /*prompt_lookup=*/true, /*sampled=*/true,
      /*sampled_copy_block_enabled=*/true));

  // TreeVerifyGraphKey and HeteroLegacyGraphKey MUST isolate dflash2_capture = false vs true.
  TreeVerifyGraphKey tk_off{};
  tk_off.valid = true;
  tk_off.B = 8u;
  tk_off.linear_chain = true;
  tk_off.readout_mode = VerifyReadoutMode::kGreedyArgmax;
  tk_off.dflash2_capture = false;

  TreeVerifyGraphKey tk_on = tk_off;
  tk_on.dflash2_capture = true;
  ASSERT_TRUE(!(tk_off == tk_on));
  ASSERT_TRUE(tk_off == tk_off);
  ASSERT_TRUE(tk_on == tk_on);

  HeteroLegacyGraphKey hk_off{};
  hk_off.valid = true;
  hk_off.M = 8u;
  hk_off.readout_mode = VerifyReadoutMode::kSparseTopK;
  hk_off.dflash2_capture = false;

  HeteroLegacyGraphKey hk_on = hk_off;
  hk_on.dflash2_capture = true;
  ASSERT_TRUE(!(hk_off == hk_on));
  ASSERT_TRUE(hk_off == hk_off);
  ASSERT_TRUE(hk_on == hk_on);
}

ARCJET_TEST(dflash2_provider_slot_virtual_defaults_and_topk_conversion) {
  struct MockProvider : DFlash2DraftProvider {
    bool ready() const noexcept override { return true; }
    uint32_t propose_block(const float*, uint32_t, uint32_t, uint32_t*) override { return 0u; }
  };
  MockProvider p;
  ASSERT_TRUE(p.select_slot(3u).ok());
  ASSERT_TRUE(p.reset_slot(3u).ok());
  ASSERT_TRUE(p.rollback_active(2u).ok());
  ASSERT_EQ(p.slot_context_len(3u), 0u);
  ASSERT_EQ(p.slot_ring_rows(3u), 0u);
  ASSERT_EQ(p.max_block_drafts(), kDflash2NarrowMaxDrafts);
  ASSERT_TRUE(!p.wants_taps());

  // Point-mass fallback when candidate_count == 0; calibrated distribution when candidate_count > 0.
  Dflash2BlockResult blk_pm{};
  blk_pm.count = 1u;
  blk_pm.tokens[0] = 7u;
  blk_pm.candidate_count = 0u;
  xe::gemv::TokenSelectTopKOutput out_pm[1]{};
  dflash2_block_to_draft_topk_probs(blk_pm, 100u, out_pm);
  ASSERT_EQ(out_pm[0].header.count, 1u);
  ASSERT_EQ(out_pm[0].candidates[0].id, 7u);
  ASSERT_TRUE(std::fabs(out_pm[0].candidates[0].logit - 1.0f) < 1e-6f);

  Dflash2BlockResult blk{};
  blk.count = 2u;
  blk.tokens[0] = 7u;
  blk.tokens[1] = 11u;
  blk.candidate_count = 2u;
  blk.candidates[0][0] = 7u;
  blk.probs[0][0] = 0.8f;
  blk.candidates[0][1] = 8u;
  blk.probs[0][1] = 0.2f;
  blk.candidates[1][0] = 11u;
  blk.probs[1][0] = 0.6f;
  blk.candidates[1][1] = 12u;
  blk.probs[1][1] = 0.4f;
  xe::gemv::TokenSelectTopKOutput out[2]{};
  dflash2_block_to_draft_topk_probs(blk, 100u, out);
  ASSERT_EQ(out[0].header.count, 2u);
  ASSERT_EQ(out[0].candidates[0].id, 7u);
  ASSERT_TRUE(std::fabs(out[0].candidates[0].logit - 0.8f) < 1e-6f);
  ASSERT_EQ(out[1].header.count, 2u);
  ASSERT_EQ(out[1].candidates[0].id, 11u);
  ASSERT_TRUE(std::fabs(out[1].candidates[0].logit - 0.6f) < 1e-6f);
  ASSERT_EQ(out[1].candidates[1].id, 12u);
  ASSERT_TRUE(std::fabs(out[1].candidates[1].logit - 0.4f) < 1e-6f);
}

}  // namespace

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
