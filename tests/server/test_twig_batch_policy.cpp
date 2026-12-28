// Ticket 45b: Twig dynamic batch-wide speculative slot budgeter, emitted-token BatchDecodePolicy,
// and multi-token pending_mtp_tokens drain + stop-token / cancellation safety.
#include "arcjet/types.h"
#include "engine_scheduler.h"
#include "http_server.h"
#include "json.h"
#include "test_harness.h"
#include "tokenizer.h"
#ifdef ARCJET_HAS_QWEN4_ENGINE
#include "runner.h"
#endif

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using arcjet::server::TwigBatchPlanner;

namespace {

void assert_valid_twig_plan(const TwigBatchPlanner::Plan& plan, uint32_t M) {
  ASSERT_TRUE(plan.valid);
  ASSERT_EQ(plan.num_seqs, M);
  ASSERT_TRUE(plan.total_rows == 8u || plan.total_rows == 12u || plan.total_rows == 16u);
  if (M == 2u) {
    ASSERT_TRUE(plan.total_rows == 8u || plan.total_rows == 12u);
  } else if (M == 3u) {
    ASSERT_EQ(plan.total_rows, 12u);
  } else if (M == 4u) {
    ASSERT_TRUE(plan.total_rows == 12u || plan.total_rows == 16u);
  }
  uint32_t sum_rows = 0u;
  for (uint32_t i = 0u; i < M; ++i) {
    ASSERT_TRUE(plan.draft_k[i] >= 1u);
    ASSERT_TRUE(plan.draft_k[i] <= 7u);
    ASSERT_EQ(plan.row_offset[i], sum_rows);
    sum_rows += (1u + plan.draft_k[i]);
  }
  ASSERT_EQ(sum_rows, plan.total_rows);
}

}  // namespace

ARCJET_TEST(t45b_twig_partition_invariants_and_confidence_monotonicity) {
  // 1. Invalid M (< 2 or > 4) or null input rejected cleanly.
  TwigBatchPlanner::SeqInput single[1] = {{0u, 0u, 0.75, 64u}};
  ASSERT_TRUE(!TwigBatchPlanner::plan(nullptr, 2u).valid);
  ASSERT_TRUE(!TwigBatchPlanner::plan(single, 1u).valid);
  TwigBatchPlanner::SeqInput five[5] = {};
  ASSERT_TRUE(!TwigBatchPlanner::plan(five, 5u).valid);

  // 2. M = 2 asymmetric: coding agent with 7-token SuffixDecoding match + high EMA (0.90)
  // vs open-ended <think> prose agent with 0 lookup match + low EMA (0.42).
  // Must promote to N_tot = 12 so the Suffix agent receives K = 7 while keeping prose K >= 1.
  TwigBatchPlanner::SeqInput m2_asym[2] = {
      {/*lookup_match_len=*/7u, /*lookup_extension=*/12u, /*ema_accept_rate=*/0.90, /*max_rem_rows=*/64u},
      {/*lookup_match_len=*/0u, /*lookup_extension=*/0u, /*ema_accept_rate=*/0.42, /*max_rem_rows=*/64u},
  };
  const auto p2_asym = TwigBatchPlanner::plan(m2_asym, 2u);
  assert_valid_twig_plan(p2_asym, 2u);
  ASSERT_EQ(p2_asym.total_rows, 12u);
  ASSERT_EQ(p2_asym.draft_k[0], 7u);
  ASSERT_EQ(p2_asym.draft_k[1], 3u);
  ASSERT_TRUE(p2_asym.draft_k[0] > p2_asym.draft_k[1]);

  // 3. M = 2 low-EMA prose pair (no Suffix matches, low EMA 0.45): keeps compact N_tot = 8
  // (avoids wasting deep neural blk.40 draft steps) and splits evenly [3, 3].
  TwigBatchPlanner::SeqInput m2_low[2] = {
      {0u, 0u, 0.45, 64u},
      {0u, 0u, 0.45, 64u},
  };
  const auto p2_low = TwigBatchPlanner::plan(m2_low, 2u);
  assert_valid_twig_plan(p2_low, 2u);
  ASSERT_EQ(p2_low.total_rows, 8u);
  ASSERT_EQ(p2_low.draft_k[0], 3u);
  ASSERT_EQ(p2_low.draft_k[1], 3u);

  // 4. M = 3 mixed confidence (N_tot = 12 -> total drafts = 9):
  // Seq 0: Suffix match 6, EMA 0.88 (coding)
  // Seq 1: No Suffix match, EMA 0.74 (structured prose)
  // Seq 2: No Suffix match, EMA 0.35 (<think> exploration)
  TwigBatchPlanner::SeqInput m3_mix[3] = {
      {6u, 8u, 0.88, 64u},
      {0u, 0u, 0.74, 64u},
      {0u, 0u, 0.35, 64u},
  };
  const auto p3_mix = TwigBatchPlanner::plan(m3_mix, 3u);
  assert_valid_twig_plan(p3_mix, 3u);
  ASSERT_EQ(p3_mix.total_rows, 12u);
  ASSERT_TRUE(p3_mix.draft_k[0] >= 5u);
  ASSERT_TRUE(p3_mix.draft_k[0] > p3_mix.draft_k[1]);
  ASSERT_TRUE(p3_mix.draft_k[1] >= p3_mix.draft_k[2]);
  ASSERT_TRUE(p3_mix.draft_k[2] >= 1u);

  // 5. M = 4 mixed vs low-confidence:
  // Low-EMA <think> swarm (no lookup, EMA 0.48) chooses N_tot = 12 -> [2, 2, 2, 2].
  TwigBatchPlanner::SeqInput m4_low[4] = {
      {0u, 0u, 0.48, 64u},
      {0u, 0u, 0.48, 64u},
      {0u, 0u, 0.48, 64u},
      {0u, 0u, 0.48, 64u},
  };
  const auto p4_low = TwigBatchPlanner::plan(m4_low, 4u);
  assert_valid_twig_plan(p4_low, 4u);
  ASSERT_EQ(p4_low.total_rows, 12u);
  for (uint32_t i = 0u; i < 4u; ++i) ASSERT_EQ(p4_low.draft_k[i], 2u);

  // High-confidence / Suffix-active 4-agent coding swarm promotes to N_tot = 16,
  // allocating strictly more drafts to Suffix + high-EMA agents than <think> agents.
  TwigBatchPlanner::SeqInput m4_coding[4] = {
      {7u, 16u, 0.92, 64u},
      {4u, 6u, 0.85, 64u},
      {0u, 0u, 0.65, 64u},
      {0u, 0u, 0.38, 64u},
  };
  const auto p4_coding = TwigBatchPlanner::plan(m4_coding, 4u);
  assert_valid_twig_plan(p4_coding, 4u);
  ASSERT_EQ(p4_coding.total_rows, 16u);
  ASSERT_TRUE(p4_coding.draft_k[0] >= p4_coding.draft_k[1]);
  ASSERT_TRUE(p4_coding.draft_k[1] > p4_coding.draft_k[2]);
  ASSERT_TRUE(p4_coding.draft_k[2] >= p4_coding.draft_k[3]);
  ASSERT_TRUE(p4_coding.draft_k[3] >= 1u);
}

ARCJET_TEST(t45b_twig_deterministic_tie_breaking_and_slot_capacity_clamp) {
  // Deterministic tie-breaking: identical inputs always produce identical plans, and when an
  // asymmetric remainder exists (e.g. M = 3 with 2 tied high-confidence and 1 capped low-confidence),
  // lower sequence index wins ties deterministically.
  TwigBatchPlanner::SeqInput m3_tie[3] = {
      {0u, 0u, 0.80, 64u},
      {0u, 0u, 0.80, 64u},
      {0u, 0u, 0.80, /*max_rem_rows=*/2u},  // capped at 1 + K_2 <= 2 -> K_2 == 1, leaving 8 drafts for seqs 0 & 1 -> [4, 4, 1]
  };
  const auto p_a = TwigBatchPlanner::plan(m3_tie, 3u);
  const auto p_b = TwigBatchPlanner::plan(m3_tie, 3u);
  assert_valid_twig_plan(p_a, 3u);
  for (uint32_t i = 0u; i < 3u; ++i) {
    ASSERT_EQ(p_a.draft_k[i], p_b.draft_k[i]);
    ASSERT_EQ(p_a.row_offset[i], p_b.row_offset[i]);
  }
  ASSERT_EQ(p_a.draft_k[2], 1u);
  ASSERT_EQ(p_a.draft_k[0], 4u);
  ASSERT_EQ(p_a.draft_k[1], 4u);

  // Odd remainder tie-break (K_2 capped at 2 -> 7 drafts split across identical seq 0 and seq 1 -> [4, 3, 2]):
  m3_tie[2].max_rem_rows = 3u;
  m3_tie[2].ema_accept_rate = 0.95;  // fills K_2 = 2, leaving 7 drafts across tied seq 0 & seq 1
  const auto p_odd = TwigBatchPlanner::plan(m3_tie, 3u);
  assert_valid_twig_plan(p_odd, 3u);
  ASSERT_EQ(p_odd.draft_k[2], 2u);
  ASSERT_EQ(p_odd.draft_k[0], 4u);
  ASSERT_EQ(p_odd.draft_k[1], 3u);

  // NaN EMA safety + insufficient slot rows (< 2 rows left on a slot, or sum < 8) fails closed cleanly.
  TwigBatchPlanner::SeqInput nan_in[2] = {
      {0u, 0u, std::numeric_limits<double>::quiet_NaN(), 64u},
      {0u, 0u, 0.70, 64u},
  };
  assert_valid_twig_plan(TwigBatchPlanner::plan(nan_in, 2u), 2u);

  TwigBatchPlanner::SeqInput full_slot[2] = {
      {5u, 8u, 0.90, /*max_rem_rows=*/1u},  // cannot even hold K_0 >= 1!
      {5u, 8u, 0.90, 64u},
  };
  ASSERT_TRUE(!TwigBatchPlanner::plan(full_slot, 2u).valid);
}

ARCJET_TEST(t45b_batch_decode_policy_emitted_token_accounting_and_hysteresis) {
  using Policy = arcjet::server::BatchDecodePolicy;
  Policy::Config pcfg;
  pcfg.probe_interval = 48u;
  pcfg.max_consecutive_copy = 1u;
  pcfg.hysteresis = 1.03;
  Policy p(pcfg);

  // Warm solo EMA at 36.0 tok/s (3 tokens / 83.3333 ms x 2 = 6 tokens / 166.6667 ms).
  p.observe_solo(3u, 83.333333, 1u);
  p.observe_solo(3u, 83.333333, 1u);
  ASSERT_TRUE(p.stats().solo_tok_s > 35.8 && p.stats().solo_tok_s < 36.2);

  // Leftover 0.03 ms host drains when no solo GPU window is open must not inflate solo_tok_s.
  p.observe_solo(1u, 0.03, 2u);
  p.observe_solo(1u, 0.03, 2u);
  ASSERT_TRUE(p.stats().solo_tok_s > 35.8 && p.stats().solo_tok_s < 36.2);

  // M = 2 batched speculative verify emitting 5 tokens (e.g. 3 + 2) in 85 ms = 58.82 tok/s
  // beats 36.0 * 1.03 = 37.08 tok/s -> chooses Batched!
  p.observe_batch(2u, 85.0, /*total_emitted_tokens=*/5u);
  const auto st = p.stats();
  ASSERT_TRUE(st.batch_tok_s[2] > 58.7 && st.batch_tok_s[2] < 59.0);
  ASSERT_EQ(st.batched_steps, uint64_t(1));
  ASSERT_EQ(st.batched_tokens, uint64_t(5));
  ASSERT_EQ(st.avg_batch_size, 2.0);
  ASSERT_EQ(static_cast<int>(p.choose(2u, 0.0)), static_cast<int>(Policy::Mode::Batched));

  // A solo 82 tok/s (0.082 tok/ms) hot copy-block still preempts 58.82 tok/s batch (82 > 58.82 * 1.03),
  // subject to max_consecutive_copy fairness.
  ASSERT_EQ(static_cast<int>(p.choose(2u, 0.082)), static_cast<int>(Policy::Mode::SoloCopy));
  p.observe_solo_copy(16u, 195.0);
  ASSERT_EQ(static_cast<int>(p.choose(2u, 0.082)), static_cast<int>(Policy::Mode::Batched));
  p.observe_batch(2u, 85.0, 5u);
  ASSERT_EQ(static_cast<int>(p.choose(2u, 0.082)), static_cast<int>(Policy::Mode::SoloCopy));

  // Honest 1.03 hysteresis check: if solo rises to 58.0 tok/s, 58.82 < 58.0 * 1.03 (59.74) -> Solo.
  Policy p2(pcfg);
  p2.observe_solo(4u, 68.9655, 1u);
  p2.observe_solo(4u, 68.9655, 1u);  // ~58.0 tok/s
  p2.observe_batch(2u, 85.0, 5u);     // 58.82 tok/s (within 1.4% of solo < 3% hysteresis)
  ASSERT_EQ(static_cast<int>(p2.choose(2u, 0.0)), static_cast<int>(Policy::Mode::Solo));

  // Transition double-count immunity (review regression):
  // 1) `burst_complete=true` (`gpu_count == 1` inside `finish_batch`) counts all `1 + bonus = 4`
  //    tokens upfront in 80 ms (50.0 tok/s) and closes `solo_win_`, so 3 subsequent `< 2 ms`
  //    survivor drains in Solo mode do NOT double-count to 7/80 = 87.5 tok/s!
  Policy p3(pcfg);
  p3.observe_solo(4u, 80.0, 2u, /*burst_complete=*/true);
  p3.observe_solo(1u, 0.02, 1u);
  p3.observe_solo(1u, 0.02, 1u);
  p3.observe_solo(1u, 0.02, 1u);
  ASSERT_TRUE(p3.stats().solo_tok_s > 49.8 && p3.stats().solo_tok_s < 50.2);

  // 2) An open partial `solo_win_` (1 tok in 60 ms) interrupted by `observe_batch` is cleared so
  //    post-batch `< 2 ms` survivor drains never fold into the stale partial window.
  p3.observe_solo(1u, 60.0, 1u);
  p3.observe_batch(2u, 85.0, 5u);
  p3.observe_solo(1u, 0.02, 1u);
  p3.observe_solo(1u, 0.02, 1u);
  p3.observe_solo(1u, 0.02, 1u);
  ASSERT_TRUE(p3.stats().solo_tok_s > 49.8 && p3.stats().solo_tok_s < 50.2);
}

ARCJET_TEST(t45b_pending_mtp_stop_token_truncation_and_cancel_history_exactness) {
  const uint32_t kStop = arcjet::Qwen4Config::im_end_token_id;
  const std::vector<uint32_t> stops = {kStop, arcjet::Qwen4Config::eos_token_id};

  // 1. Pre-commit truncation when token 1 in pending_mtp_tokens (emitted[2]) is a stop token:
  // Verify produced [10, 11, kStop, 99] (raw_accepted = 3). Must truncate to [10, 11, kStop]
  // with accepted_drafts = 2 (commit_n = 3: [cur_tok, 10, 11]; kStop and 99 NEVER committed!).
  {
    std::vector<uint32_t> emitted = {10u, 11u, kStop, 99u};
    const auto tr = arcjet::truncate_speculative_emitted(emitted, 3u, stops, /*max_rem=*/0ULL);
    ASSERT_TRUE(tr.hit_stop_token);
    ASSERT_EQ(tr.accepted_drafts, 2u);
    ASSERT_EQ(tr.emitted_count, 3u);
    ASSERT_EQ(emitted.size(), size_t(3));
    ASSERT_EQ(emitted[0], 10u);
    ASSERT_EQ(emitted[1], 11u);
    ASSERT_EQ(emitted[2], kStop);
  }

  // 2. Mid-drain stop-token safety: suppose verify committed [cur=9, 10, 11, kStop, 98] into
  // history (prompt [1, 2, 3] + [9, 10, 11, kStop, 98] = 8 tokens), emitted 10 immediately,
  // and queued pending_mtp_tokens = [11, kStop, 98, 99] (where index 1 = kStop!).
  {
    std::vector<uint32_t> history = {1u, 2u, 3u, 9u, 10u, 11u, kStop, 98u};
    std::deque<uint32_t> pending = {11u, kStop, 98u, 99u};

    // Drain token 0 (11u): normal token, queue still holds [kStop, 98, 99].
    const auto d0 = arcjet::drain_pending_mtp_token(pending, stops);
    ASSERT_EQ(d0.token, 11u);
    ASSERT_TRUE(!d0.hit_stop_token);
    ASSERT_EQ(d0.rollback_history_tokens, 0u);
    ASSERT_EQ(pending.size(), size_t(3));

    // Drain token 1 (kStop): hits stop token! Remaining [98, 99] MUST be discarded cleanly and
    // rollback_history_tokens == 2 trims [kStop, 98] off history -> exact [1, 2, 3, 9, 10, 11]!
    const auto d1 = arcjet::drain_pending_mtp_token(pending, stops);
    ASSERT_EQ(d1.token, kStop);
    ASSERT_TRUE(d1.hit_stop_token);
    ASSERT_TRUE(pending.empty());
    ASSERT_EQ(d1.rollback_history_tokens, 2u);
    history.resize(history.size() - d1.rollback_history_tokens);
    const std::vector<uint32_t> expected_hist = {1u, 2u, 3u, 9u, 10u, 11u};
    ASSERT_EQ(history.size(), expected_hist.size());
    for (size_t i = 0; i < expected_hist.size(); ++i) ASSERT_EQ(history[i], expected_hist[i]);
  }

  // 3. Mid-drain cancellation safety: verify committed [cur=9, 10, 11, 12] into history
  // ([1, 2, 3, 9, 10, 11, 12] = 7 tokens), returned 10, queued pending = [11, 12, 13].
  // After draining 11 (so [10, 11] were emitted, pending = [12, 13]), client cancels:
  // discard_unconsumed_pending_mtp_tokens returns 1 -> trims un-emitted 12 -> [1, 2, 3, 9, 10, 11]!
  {
    std::vector<uint32_t> history = {1u, 2u, 3u, 9u, 10u, 11u, 12u};
    std::deque<uint32_t> pending = {11u, 12u, 13u};
    const auto d0 = arcjet::drain_pending_mtp_token(pending, stops);
    ASSERT_EQ(d0.token, 11u);
    const uint32_t rb = arcjet::discard_unconsumed_pending_mtp_tokens(pending);
    ASSERT_TRUE(pending.empty());
    ASSERT_EQ(rb, 1u);
    history.resize(history.size() - rb);
    ASSERT_EQ(history.size(), size_t(6));
    ASSERT_EQ(history.back(), 11u);
  }
}

namespace {

/// Multi-sequence engine simulating batched speculative multi-token emission (`pending_mtp_tokens`)
/// with exact history tracking, mid-queue stop-token injection, and mid-stream cancellation.
class SpecBatchFakeEngine final : public arcjet::InferenceEngine {
 public:
  struct SeqState {
    std::vector<uint32_t> prompt;
    std::vector<uint32_t> history;
    uint32_t pending_token = 0u;
    bool has_pending = false;
    std::deque<uint32_t> pending_mtp_tokens;
    uint32_t letter = 'A';
    uint32_t target_visible = 18u;
    uint32_t generated_non_stop = 0u;
    bool inject_mid_queue_stop = false;
  };

  arcjet::Result<void> load(const arcjet::LoadOptions&) override {
    return arcjet::Result<void>::Ok();
  }
  arcjet::Result<void> prefill(const std::vector<uint32_t>&) override {
    return arcjet::Result<void>::Ok();
  }
  void reset() override {}
  arcjet::EngineStats stats() const override { return arcjet::EngineStats{}; }
  uint32_t max_concurrent_sequences() const override { return 4u; }
  uint32_t max_batch_decode_size() const override { return 4u; }

  arcjet::Result<void> activate_sequence(uint64_t seq) override {
    std::lock_guard<std::mutex> lk(mu_);
    cur_ = seq;
    return arcjet::Result<void>::Ok();
  }

  void end_sequence(uint64_t seq) override {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = seqs_.find(seq);
    if (it != seqs_.end()) {
      const uint32_t rb = arcjet::discard_unconsumed_pending_mtp_tokens(it->second.pending_mtp_tokens);
      if (rb > 0u && it->second.history.size() >= rb) {
        it->second.history.resize(it->second.history.size() - rb);
      }
      final_history_by_letter_[it->second.letter] = it->second.history;
      final_pending_left_by_letter_[it->second.letter] = it->second.pending_mtp_tokens.size();
      seqs_.erase(it);
    }
    if (cur_ == seq) cur_ = 0u;
  }

  arcjet::Result<uint32_t> prefill_begin(const std::vector<uint32_t>& tokens,
                                         const std::vector<uint32_t>&,
                                         uint32_t) override {
    std::lock_guard<std::mutex> lk(mu_);
    SeqState st;
    st.prompt = tokens;
    st.history = tokens;
    const std::string m = "marker:";
    for (size_t i = 0; i + m.size() < tokens.size(); ++i) {
      bool hit = true;
      for (size_t k = 0; k < m.size() && hit; ++k) {
        hit = (tokens[i + k] == static_cast<uint32_t>(m[k]));
      }
      if (hit) {
        st.letter = tokens[i + m.size()];
        break;
      }
    }
    // Letter 'A' hits a stop token at index 1 of pending_mtp_tokens after 5 tokens!
    if (st.letter == 'A') {
      st.target_visible = 5u;
      st.inject_mid_queue_stop = true;
    } else if (st.letter == 'B') {
      st.target_visible = 40u;  // client B will cancel mid-stream while pending_mtp_tokens is non-empty
    } else {
      st.target_visible = 16u;
    }
    seqs_[cur_] = std::move(st);
    return arcjet::Result<uint32_t>::Ok(0u);
  }

  arcjet::Result<uint32_t> prefill_continue() override { return arcjet::Result<uint32_t>::Ok(0u); }

  arcjet::Result<uint32_t> decode_step(const arcjet::GenerationRequest& req) override {
    std::this_thread::sleep_for(std::chrono::milliseconds(8));
    std::lock_guard<std::mutex> lk(mu_);
    return step_one_locked(seqs_[cur_], req, nullptr);
  }

  arcjet::Result<void> decode_batch(const BatchDecodeItem* items,
                                    uint32_t count,
                                    BatchDecodeResult* out) override {
    uint32_t need_gpu = 0u;
    {
      std::lock_guard<std::mutex> lk(mu_);
      for (uint32_t i = 0u; i < count; ++i) {
        auto it = seqs_.find(items[i].seq_id);
        if (it != seqs_.end() && it->second.has_pending && it->second.pending_mtp_tokens.empty()) {
          ++need_gpu;
        }
      }
    }
    if (need_gpu >= 2u) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      ++gpu_batch_calls;
    }
    std::lock_guard<std::mutex> lk(mu_);
    for (uint32_t i = 0u; i < count; ++i) {
      auto it = seqs_.find(items[i].seq_id);
      if (it == seqs_.end()) {
        out[i].token = arcjet::Result<uint32_t>::Err(arcjet::ErrorCode::INVALID_ARGUMENT, "missing");
        out[i].ran_gpu_batch = false;
        out[i].emitted_tokens = 0u;
        continue;
      }
      SeqState& st = it->second;
      if (!st.pending_mtp_tokens.empty()) {
        const auto dr = arcjet::drain_pending_mtp_token(st.pending_mtp_tokens, items[i].req->stop_tokens);
        if (dr.rollback_history_tokens > 0u && st.history.size() >= dr.rollback_history_tokens) {
          st.history.resize(st.history.size() - dr.rollback_history_tokens);
        }
        if (dr.hit_stop_token) {
          st.has_pending = false;
        } else {
          st.pending_token = dr.token;
          st.has_pending = true;
        }
        out[i].token = arcjet::Result<uint32_t>::Ok(dr.token);
        out[i].ran_gpu_batch = false;
        out[i].emitted_tokens = 0u;
        continue;
      }
      uint32_t burst_emitted = 1u;
      out[i].token = step_one_locked(st, *items[i].req, &burst_emitted);
      out[i].ran_gpu_batch = (need_gpu >= 2u && burst_emitted >= 1u);
      out[i].emitted_tokens = burst_emitted;
    }
    return arcjet::Result<void>::Ok();
  }

  std::vector<uint32_t> final_history(char letter) {
    std::lock_guard<std::mutex> lk(mu_);
    return final_history_by_letter_[static_cast<uint32_t>(static_cast<unsigned char>(letter))];
  }
  size_t final_pending_left(char letter) {
    std::lock_guard<std::mutex> lk(mu_);
    return final_pending_left_by_letter_[static_cast<uint32_t>(static_cast<unsigned char>(letter))];
  }
  size_t prompt_len(char letter) {
    std::lock_guard<std::mutex> lk(mu_);
    return prompt_len_by_letter_[static_cast<uint32_t>(static_cast<unsigned char>(letter))];
  }
  void record_prompt_len(char letter, size_t n) {
    std::lock_guard<std::mutex> lk(mu_);
    prompt_len_by_letter_[static_cast<uint32_t>(static_cast<unsigned char>(letter))] = n;
  }

  std::atomic<uint64_t> gpu_batch_calls{0};

 private:
  arcjet::Result<uint32_t> step_one_locked(SeqState& st,
                                           const arcjet::GenerationRequest& req,
                                           uint32_t* out_emitted_count) {
    prompt_len_by_letter_[st.letter] = st.prompt.size();
    if (!st.pending_mtp_tokens.empty()) {
      const auto dr = arcjet::drain_pending_mtp_token(st.pending_mtp_tokens, req.stop_tokens);
      if (dr.rollback_history_tokens > 0u && st.history.size() >= dr.rollback_history_tokens) {
        st.history.resize(st.history.size() - dr.rollback_history_tokens);
      }
      if (dr.hit_stop_token) {
        st.has_pending = false;
      } else {
        st.pending_token = dr.token;
        st.has_pending = true;
      }
      if (out_emitted_count) *out_emitted_count = 0u;
      return arcjet::Result<uint32_t>::Ok(dr.token);
    }
    if (!st.has_pending) {
      st.pending_token = st.letter;
      st.has_pending = true;
      st.generated_non_stop = 1u;
      if (out_emitted_count) *out_emitted_count = 1u;
      return arcjet::Result<uint32_t>::Ok(st.letter);
    }

    // Speculative verify burst of 4 candidate tokens (`1 + K = 4` rows):
    // Deliberately inject a stop token at index 2 (which becomes token 1 in pending_mtp_tokens!)
    // followed by trailing post-stop garbage token 'X' to test mid-queue stop truncation!
    std::vector<uint32_t> cand;
    for (uint32_t j = 0u; j < 4u; ++j) {
      if (st.generated_non_stop + j >= st.target_visible) {
        cand.push_back(arcjet::Qwen4Config::im_end_token_id);
        cand.push_back(static_cast<uint32_t>('X'));  // post-stop garbage draft that must NEVER leak!
        break;
      }
      cand.push_back(st.letter);
    }
    if (st.inject_mid_queue_stop && cand.size() >= 4u &&
        cand[2] == arcjet::Qwen4Config::im_end_token_id) {
      // Simulate an un-pretruncated queue (like solo MTP or mid-drain stop) to prove drain_pending_mtp_token
      // ALSO truncates history & discards 'X' cleanly if a stop token ever sits mid-queue!
      st.history.push_back(st.pending_token);
      for (size_t j = 0u; j + 1u < cand.size(); ++j) st.history.push_back(cand[j]);
      for (size_t j = 1u; j < cand.size(); ++j) st.pending_mtp_tokens.push_back(cand[j]);
      st.generated_non_stop += 2u;
      st.pending_token = cand[0];
      st.has_pending = true;
      if (out_emitted_count) *out_emitted_count = 3u;
      return arcjet::Result<uint32_t>::Ok(cand[0]);
    }

    const uint32_t raw_acc = static_cast<uint32_t>(cand.size() - 1u);
    const auto tr = arcjet::truncate_speculative_emitted(cand, raw_acc, req.stop_tokens);
    st.history.push_back(st.pending_token);
    for (uint32_t j = 0u; j < tr.accepted_drafts; ++j) {
      st.history.push_back(cand[j]);
    }
    const uint32_t non_stop_added = tr.hit_stop_token ? (tr.emitted_count - 1u) : tr.emitted_count;
    st.generated_non_stop += non_stop_added;
    for (uint32_t j = 1u; j < tr.emitted_count; ++j) {
      st.pending_mtp_tokens.push_back(cand[j]);
    }
    if (tr.hit_stop_token && tr.emitted_count == 1u) {
      st.has_pending = false;
    } else {
      st.pending_token = cand[0];
      st.has_pending = true;
    }
    if (out_emitted_count) *out_emitted_count = tr.emitted_count;
    return arcjet::Result<uint32_t>::Ok(cand[0]);
  }

  std::mutex mu_;
  uint64_t cur_ = 0u;
  std::map<uint64_t, SeqState> seqs_;
  std::map<uint32_t, std::vector<uint32_t>> final_history_by_letter_;
  std::map<uint32_t, size_t> final_pending_left_by_letter_;
  std::map<uint32_t, size_t> prompt_len_by_letter_;
};

int connect_local(uint16_t port) {
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return -1;
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
    ::close(fd);
    return -1;
  }
  return fd;
}

std::string sse_content(const std::string& raw) {
  std::string out;
  size_t pos = 0;
  const std::string key = "\"content\":\"";
  while ((pos = raw.find(key, pos)) != std::string::npos) {
    pos += key.size();
    const size_t end = raw.find('"', pos);
    if (end == std::string::npos) break;
    out += raw.substr(pos, end - pos);
    pos = end;
  }
  return out;
}

std::string post_stream(uint16_t port, char letter, int close_after_ms = 0) {
  int fd = connect_local(port);
  if (fd < 0) return {};
  const std::string body = std::string(R"({"messages":[{"role":"user","content":"marker:)") +
                           letter +
                           R"( hello"}],"reasoning_effort":"off","max_tokens":64,"stream":true})";
  std::ostringstream req;
  req << "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n"
      << "Content-Type: application/json\r\nContent-Length: " << body.size() << "\r\n\r\n"
      << body;
  const std::string s = req.str();
  ::send(fd, s.data(), s.size(), 0);
  if (close_after_ms > 0) {
    std::this_thread::sleep_for(std::chrono::milliseconds(close_after_ms));
    ::close(fd);
    return {};
  }
  std::string out;
  char buf[4096];
  for (;;) {
    ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n <= 0) break;
    out.append(buf, static_cast<size_t>(n));
  }
  ::close(fd);
  return out;
}

}  // namespace

ARCJET_TEST(t45b_http_batched_multi_token_pending_mtp_drain_stop_and_cancel) {
  auto engine = std::make_shared<SpecBatchFakeEngine>();
  arcjet::server::ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.max_active_requests = 4u;
  cfg.max_batch_decode = 4u;
  cfg.batch_decode_enabled = true;
  cfg.decode_slice_ms = 25u;
  cfg.keepalive_interval_ms = 5000u;

  arcjet::server::HttpServer srv(cfg, arcjet::server::BpeTokenizer::create_qwen4_byte_fallback(),
                                 engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();

  std::string raw_a, raw_c;
  std::thread ta([&] { raw_a = post_stream(port, 'A', /*close_after_ms=*/0); });
  std::thread tb([&] { (void)post_stream(port, 'B', /*close_after_ms=*/18); });
  std::thread tc([&] { raw_c = post_stream(port, 'C', /*close_after_ms=*/0); });
  ta.join();
  tb.join();
  tc.join();

  // Wait briefly for cancelled stream B's worker teardown, then stop server cleanly.
  std::this_thread::sleep_for(std::chrono::milliseconds(80));
  srv.stop();

  // Stream A: hit stop token at token 1 in pending_mtp_tokens -> exact 5 'A's, zero 'X' garbage,
  // zero leftover pending_mtp_tokens, and exact committed history = prompt + 5 'A's!
  ASSERT_EQ(sse_content(raw_a), std::string(5, 'A'));
  ASSERT_EQ(engine->final_pending_left('A'), size_t(0));
  const auto hist_a = engine->final_history('A');
  const size_t plen_a = engine->prompt_len('A');
  ASSERT_EQ(hist_a.size(), plen_a + 5u);
  for (size_t i = plen_a; i < hist_a.size(); ++i) {
    ASSERT_EQ(hist_a[i], static_cast<uint32_t>('A'));
  }

  // Stream B: cancelled mid-stream -> zero leftover pending_mtp_tokens, every committed suffix token is 'B'!
  ASSERT_EQ(engine->final_pending_left('B'), size_t(0));
  const auto hist_b = engine->final_history('B');
  const size_t plen_b = engine->prompt_len('B');
  ASSERT_TRUE(hist_b.size() >= plen_b);
  for (size_t i = plen_b; i < hist_b.size(); ++i) {
    ASSERT_EQ(hist_b[i], static_cast<uint32_t>('B'));
  }

  // Stream C: completed full 16 'C's despite sibling stop & sibling cancel, with exact history!
  ASSERT_EQ(sse_content(raw_c), std::string(16, 'C'));
  ASSERT_EQ(engine->final_pending_left('C'), size_t(0));
  const auto hist_c = engine->final_history('C');
  const size_t plen_c = engine->prompt_len('C');
  ASSERT_EQ(hist_c.size(), plen_c + 16u);
  for (size_t i = plen_c; i < hist_c.size(); ++i) {
    ASSERT_EQ(hist_c[i], static_cast<uint32_t>('C'));
  }
  ASSERT_TRUE(engine->gpu_batch_calls.load() >= 1u);
}

#ifdef ARCJET_HAS_QWEN4_ENGINE
ARCJET_TEST(t45b_runner_batched_spec_decode_env_gate_and_unloaded_guards) {
  using arcjet::models::qwen4::ParkedSequence;
  using arcjet::models::qwen4::Qwen4Runner;
  using arcjet::models::qwen4::resolve_batched_spec_decode;

  // Strict operator env parser (default ON = true).
  ASSERT_TRUE(resolve_batched_spec_decode(nullptr));
  ASSERT_TRUE(resolve_batched_spec_decode(""));
  ASSERT_TRUE(resolve_batched_spec_decode("1"));
  ASSERT_TRUE(resolve_batched_spec_decode("true"));
  ASSERT_TRUE(resolve_batched_spec_decode("ON"));
  ASSERT_TRUE(!resolve_batched_spec_decode("0"));
  ASSERT_TRUE(!resolve_batched_spec_decode("false"));
  ASSERT_TRUE(!resolve_batched_spec_decode("OFF"));
  // Invalid values warn and preserve default.
  ASSERT_TRUE(resolve_batched_spec_decode("auto", /*default_val=*/true));
  ASSERT_TRUE(!resolve_batched_spec_decode("auto", /*default_val=*/false));

  Qwen4Runner runner;
  ASSERT_TRUE(!runner.batched_spec_decode_ready());
  ASSERT_TRUE(runner.batched_spec_decode_enabled());
  runner.set_batched_spec_decode(false);
  ASSERT_TRUE(!runner.batched_spec_decode_enabled());
  runner.set_batched_spec_decode(true);

  // Bad argument validation on unloaded runner fails cleanly without crashing.
  Qwen4Runner::BatchedSpecOutput outs[2];
  auto bad = runner.batched_speculative_decode_step(nullptr, 2u, outs);
  ASSERT_TRUE(!bad.ok());
  ASSERT_EQ(runner.host_handoff_bytes(), uint64_t(0));

  // Verify Qwen4-35B-A3B BatchSpecWorkspace single-arena USM_Device budget (`~52.9 MiB << 2 GiB`).
  arcjet::ArcjetModelConfig cfg35b{};
  cfg35b.hidden_size = 2048u;
  cfg35b.hc_count = 4u;
  cfg35b.num_hidden_layers = 40u;
  cfg35b.vocab_size = 248320u;
  cfg35b.deltanet_num_k_heads = 16u;
  cfg35b.deltanet_head_k_dim = 128u;
  cfg35b.deltanet_num_v_heads = 32u;
  cfg35b.deltanet_head_v_dim = 128u;
  const uint64_t ws_bytes = Qwen4Runner::batch_spec_workspace_bytes(cfg35b, /*num_deltanet_layers=*/30u);
  ASSERT_TRUE(ws_bytes > (50ULL << 20));
  ASSERT_TRUE(ws_bytes < (64ULL << 20));   // ~52.9 MiB (0 x 60 MiB shadow arenas!)
  ASSERT_TRUE(ws_bytes <= (2ULL << 30));   // strictly <= 2 GiB/arena ADR-0003 cap
}
#endif

ARCJET_TEST(t50_twig_planner_moe_caps_and_decode_batch_burst_fallback) {
  // 1. ARCJET_TWIG_MOE_CAP=1 tightens total rows on low-confidence prose (N_tot=4 non-spec or 8 K=1)
  // while opening to N_tot=10..12 only when at least one sequence has strong Suffix/copy confidence.
  TwigBatchPlanner::SeqInput m4_low[4] = {
      {0u, 0u, 0.30, 64u},
      {0u, 0u, 0.30, 64u},
      {0u, 0u, 0.30, 64u},
      {0u, 0u, 0.30, 64u},
  };
  const auto p_low = TwigBatchPlanner::plan(m4_low, 4u, /*moe_cap=*/true);
  ASSERT_TRUE(p_low.valid);
  ASSERT_EQ(p_low.total_rows, 4u);  // M=4 low-confidence prose -> non-speculative K=0!
  for (uint32_t i = 0; i < 4u; ++i) ASSERT_EQ(p_low.draft_k[i], 0u);

  TwigBatchPlanner::SeqInput m2_norm[2] = {
      {0u, 0u, 0.65, 64u},
      {0u, 0u, 0.65, 64u},
  };
  const auto p_norm = TwigBatchPlanner::plan(m2_norm, 2u, /*moe_cap=*/true);
  ASSERT_TRUE(p_norm.valid);
  ASSERT_TRUE(p_norm.total_rows <= 8u);

  TwigBatchPlanner::SeqInput m4_suffix[4] = {
      {8u, 12u, 0.92, 64u},
      {0u, 0u, 0.60, 64u},
      {0u, 0u, 0.55, 64u},
      {0u, 0u, 0.50, 64u},
  };
  const auto p_sfx = TwigBatchPlanner::plan(m4_suffix, 4u, /*moe_cap=*/true);
  ASSERT_TRUE(p_sfx.valid);
  ASSERT_TRUE(p_sfx.total_rows >= 10u && p_sfx.total_rows <= 12u);
  ASSERT_TRUE(p_sfx.draft_k[0] > p_sfx.draft_k[1]);

  // 2. Default InferenceEngine::decode_batch_burst delegates cleanly to decode_batch.
  SpecBatchFakeEngine eng;
  eng.activate_sequence(1u);
  const std::vector<uint32_t> prompt = {'m', 'a', 'r', 'k', 'e', 'r', ':', 'C'};
  eng.prefill_begin(prompt, {}, 64u);
  arcjet::GenerationRequest req;
  arcjet::InferenceEngine::BatchDecodeItem item{1u, &req};
  std::vector<arcjet::InferenceEngine::BatchDecodeBurstResult> bout(1);
  auto br = eng.decode_batch_burst(&item, 1u, bout.data());
  ASSERT_TRUE(br.ok());
  ASSERT_EQ(bout[0].tokens.size(), size_t(1));
  ASSERT_TRUE(bout[0].status.ok());

  // 3. ARCJET_TWIG_MOE_CAP parses case-insensitively and defaults off cleanly.
  unsetenv("ARCJET_TWIG_MOE_CAP");
  ASSERT_TRUE(!TwigBatchPlanner::moe_cap_enabled());
  setenv("ARCJET_TWIG_MOE_CAP", "TrUe", 1);
  ASSERT_TRUE(TwigBatchPlanner::moe_cap_enabled());
  setenv("ARCJET_TWIG_MOE_CAP", "OfF", 1);
  ASSERT_TRUE(!TwigBatchPlanner::moe_cap_enabled());
  unsetenv("ARCJET_TWIG_MOE_CAP");
}

ARCJET_TEST(v141_twig_batch_max_rows_cap_and_replay_stats) {
  TwigBatchPlanner::SeqInput m4_high[4] = {
      {4u, 8u, 0.90, 64u},
      {4u, 8u, 0.90, 64u},
      {4u, 8u, 0.90, 64u},
      {4u, 8u, 0.90, 64u},
  };
  // Default max_rows=16 picks N_tot=16 (K=3 each) on high-confidence 4-agent batches.
  const auto p16 = TwigBatchPlanner::plan(m4_high, 4u, /*moe_cap=*/false, 16u);
  ASSERT_TRUE(p16.valid);
  ASSERT_EQ(p16.total_rows, 16u);
  // max_rows=12 caps M=4 cleanly to N_tot=12 (K=2 each, cutting MoE expert union).
  const auto p12 = TwigBatchPlanner::plan(m4_high, 4u, /*moe_cap=*/false, 12u);
  ASSERT_TRUE(p12.valid);
  ASSERT_EQ(p12.total_rows, 12u);
  for (uint32_t i = 0u; i < 4u; ++i) ASSERT_EQ(p12.draft_k[i], 2u);
  // max_rows=8 caps M=4 cleanly to N_tot=8 (K=1 each, stays >= 8 XMX-aligned).
  const auto p8 = TwigBatchPlanner::plan(m4_high, 4u, /*moe_cap=*/false, 8u);
  ASSERT_TRUE(p8.valid);
  ASSERT_EQ(p8.total_rows, 8u);
  for (uint32_t i = 0u; i < 4u; ++i) ASSERT_EQ(p8.draft_k[i], 1u);

  // ARCJET_BATCH_MAX_ROWS strict env parser: accepts 8/12/16, warns & defaults to 16 on invalid.
  unsetenv("ARCJET_BATCH_MAX_ROWS");
  ASSERT_EQ(TwigBatchPlanner::batch_max_rows(), 16u);
  setenv("ARCJET_BATCH_MAX_ROWS", "12", 1);
  ASSERT_EQ(TwigBatchPlanner::batch_max_rows(), 12u);
  setenv("ARCJET_BATCH_MAX_ROWS", "8", 1);
  ASSERT_EQ(TwigBatchPlanner::batch_max_rows(), 8u);
  setenv("ARCJET_BATCH_MAX_ROWS", "99", 1);
  ASSERT_EQ(TwigBatchPlanner::batch_max_rows(), 16u);
  unsetenv("ARCJET_BATCH_MAX_ROWS");

  // SlotStats exposes batched verify/draft graph replay & rebuild counters (default 0).
  arcjet::SlotStats ss{};
  ASSERT_EQ(ss.batched_verify_replays, uint64_t(0));
  ASSERT_EQ(ss.batched_verify_rebuilds, uint64_t(0));
  ASSERT_EQ(ss.batched_draft_replays, uint64_t(0));
  ASSERT_EQ(ss.batched_draft_rebuilds, uint64_t(0));
}

ARCJET_TEST(v19_twig_plan_suffix_heterogeneous_zero_neural_m2_to_m12) {
  ASSERT_EQ(TwigBatchPlanner::kMaxM, 4u);  // legacy plan()/plan_stable() max preserved
  ASSERT_EQ(TwigBatchPlanner::kMaxHeteroM, 12u);
  ASSERT_EQ(TwigBatchPlanner::kMaxSuffixDraftK, 3u);

  // 1. Invalid inputs fail closed cleanly.
  TwigBatchPlanner::SeqInput dummy[13] = {};
  ASSERT_TRUE(!TwigBatchPlanner::plan_suffix_heterogeneous(nullptr, 4u).valid);
  ASSERT_TRUE(!TwigBatchPlanner::plan_suffix_heterogeneous(dummy, 1u).valid);
  ASSERT_TRUE(!TwigBatchPlanner::plan_suffix_heterogeneous(dummy, 13u).valid);
  ASSERT_TRUE(!TwigBatchPlanner::plan_suffix_heterogeneous(dummy, 9u, /*max_total_rows=*/8u).valid);
  TwigBatchPlanner::SeqInput zero_rem[2] = {
      {4u, 8u, 0.90, 0u},
      {4u, 8u, 0.90, 64u},
  };
  ASSERT_TRUE(!TwigBatchPlanner::plan_suffix_heterogeneous(zero_rem, 2u).valid);

  // 2. Zero qualifying suffix hits -> total_rows == M (clean BatchedNoDraft fast-path signal),
  //    K_i == 0 for every stream, max_neural_steps == 0 even with high EMA (0.99)!
  for (uint32_t M : {2u, 4u, 9u, 12u}) {
    std::array<TwigBatchPlanner::SeqInput, 12> no_hits{};
    for (uint32_t i = 0u; i < M; ++i) {
      no_hits[i] = {0u, 0u, 0.99, 64u};
    }
    const auto p = TwigBatchPlanner::plan_suffix_heterogeneous(no_hits.data(), M);
    ASSERT_TRUE(p.valid);
    ASSERT_EQ(p.num_seqs, M);
    ASSERT_EQ(p.total_rows, M);
    ASSERT_EQ(p.max_neural_steps, 0u);
    ASSERT_EQ(p.expected_accepted, 0.0);
    for (uint32_t i = 0u; i < M; ++i) {
      ASSERT_EQ(p.draft_k[i], 0u);
      ASSERT_EQ(p.row_offset[i], i);
    }
  }

  // 3. Mixed hitters vs non-hitters at M=4 with ample budget (max_total_rows=16):
  //    Only suffix-hitting streams get K_i in {1..3}; high-EMA non-hitter gets K_i == 0.
  TwigBatchPlanner::SeqInput m4_mix[4] = {
      {/*lookup_match_len=*/6u, /*ext=*/10u, /*ema=*/0.80, /*rem=*/64u},
      {/*lookup_match_len=*/0u, /*ext=*/0u, /*ema=*/0.98, /*rem=*/64u},
      {/*lookup_match_len=*/2u, /*ext=*/4u, /*ema=*/0.50, /*rem=*/64u},
      {/*lookup_match_len=*/1u, /*ext=*/2u, /*ema=*/0.40, /*rem=*/64u},
  };
  const auto p4 = TwigBatchPlanner::plan_suffix_heterogeneous(m4_mix, 4u);
  ASSERT_TRUE(p4.valid);
  ASSERT_EQ(p4.num_seqs, 4u);
  ASSERT_EQ(p4.total_rows, 10u);
  ASSERT_EQ(p4.max_neural_steps, 0u);
  ASSERT_EQ(p4.draft_k[0], 3u);
  ASSERT_EQ(p4.draft_k[1], 0u);
  ASSERT_EQ(p4.draft_k[2], 2u);
  ASSERT_EQ(p4.draft_k[3], 1u);
  ASSERT_EQ(p4.row_offset[0], 0u);
  ASSERT_EQ(p4.row_offset[1], 4u);
  ASSERT_EQ(p4.row_offset[2], 5u);
  ASSERT_EQ(p4.row_offset[3], 8u);
  ASSERT_TRUE(p4.expected_accepted > 0.0);

  // 4. Budget-contended M=12 (max_total_rows=16 -> 4 free suffix draft rows):
  //    Prioritizes longest suffix hits first while keeping 1 anchor row for all 12 streams.
  std::array<TwigBatchPlanner::SeqInput, 12> m12{};
  for (auto& s : m12) s = {0u, 0u, 0.70, 64u};
  m12[0].lookup_match_len = 2u;
  m12[1].lookup_match_len = 8u;
  m12[3].lookup_match_len = 5u;
  m12[5].lookup_match_len = 4u;
  const auto p12 = TwigBatchPlanner::plan_suffix_heterogeneous(m12.data(), 12u, 16u);
  ASSERT_TRUE(p12.valid);
  ASSERT_EQ(p12.num_seqs, 12u);
  ASSERT_EQ(p12.total_rows, 16u);
  ASSERT_EQ(p12.max_neural_steps, 0u);
  ASSERT_EQ(p12.draft_k[1], 3u);  // longest hit (8) gets full K=3
  ASSERT_EQ(p12.draft_k[3], 1u);  // second longest (5) gets remaining 1 row
  ASSERT_EQ(p12.draft_k[5], 0u);  // budget exhausted
  ASSERT_EQ(p12.draft_k[0], 0u);
  uint32_t expected_off = 0u;
  for (uint32_t i = 0u; i < 12u; ++i) {
    ASSERT_TRUE(p12.draft_k[i] <= 3u);
    ASSERT_TRUE(p12.draft_k[i] <= m12[i].lookup_match_len);
    ASSERT_EQ(p12.row_offset[i], expected_off);
    expected_off += 1u + p12.draft_k[i];
  }
  ASSERT_EQ(expected_off, 16u);

  // 5. Budget-contended M=9 (max_total_rows=16 -> 7 free draft rows):
  std::array<TwigBatchPlanner::SeqInput, 9> m9{};
  for (auto& s : m9) s = {0u, 0u, 0.70, 64u};
  m9[1].lookup_match_len = 7u;
  m9[3].lookup_match_len = 6u;
  m9[5].lookup_match_len = 3u;
  m9[6].lookup_match_len = 2u;
  const auto p9 = TwigBatchPlanner::plan_suffix_heterogeneous(m9.data(), 9u, 16u);
  ASSERT_TRUE(p9.valid);
  ASSERT_EQ(p9.num_seqs, 9u);
  ASSERT_EQ(p9.total_rows, 16u);
  ASSERT_EQ(p9.max_neural_steps, 0u);
  ASSERT_EQ(p9.draft_k[1], 3u);
  ASSERT_EQ(p9.draft_k[3], 3u);
  ASSERT_EQ(p9.draft_k[5], 1u);
  ASSERT_EQ(p9.draft_k[6], 0u);
  for (uint32_t i : {0u, 2u, 4u, 7u, 8u}) ASSERT_EQ(p9.draft_k[i], 0u);

  // 6. Slot capacity clamping (max_rem_rows) releases unused budget to next longest hitter.
  std::array<TwigBatchPlanner::SeqInput, 12> m12_clamp{};
  for (auto& s : m12_clamp) s = {0u, 0u, 0.70, 64u};
  m12_clamp[0] = {8u, 10u, 0.90, /*max_rem_rows=*/2u};  // anchor + at most 1 draft
  m12_clamp[11] = {6u, 8u, 0.85, /*max_rem_rows=*/64u}; // gets remaining 3 drafts!
  const auto p12_c = TwigBatchPlanner::plan_suffix_heterogeneous(m12_clamp.data(), 12u, 16u);
  ASSERT_TRUE(p12_c.valid);
  ASSERT_EQ(p12_c.total_rows, 16u);
  ASSERT_EQ(p12_c.draft_k[0], 1u);
  ASSERT_EQ(p12_c.draft_k[11], 3u);
  ASSERT_EQ(p12_c.max_neural_steps, 0u);

  // same_shape detects shape changes at high indices (index 11) for M=12.
  auto m12_clamp2 = m12_clamp;
  m12_clamp2[11].max_rem_rows = 3u;  // K_11 drops 3 -> 2
  const auto p12_c2 = TwigBatchPlanner::plan_suffix_heterogeneous(m12_clamp2.data(), 12u, 16u);
  ASSERT_TRUE(p12_c2.valid);
  ASSERT_EQ(p12_c2.draft_k[11], 2u);
  ASSERT_TRUE(!p12_c.same_shape(p12_c2));
  ASSERT_TRUE(p12_c.same_shape(p12_c));

  // 7. Optional min_suffix_hit threshold filters weak 1-token hits cleanly.
  TwigBatchPlanner::SeqInput weak[4] = {
      {1u, 0u, 0.90, 64u},
      {1u, 0u, 0.90, 64u},
      {0u, 0u, 0.90, 64u},
      {0u, 0u, 0.90, 64u},
  };
  const auto p_weak =
      TwigBatchPlanner::plan_suffix_heterogeneous(weak, 4u, 16u, /*min_suffix_hit=*/2u);
  ASSERT_TRUE(p_weak.valid);
  ASSERT_EQ(p_weak.total_rows, 4u);
  for (uint32_t i = 0u; i < 4u; ++i) ASSERT_EQ(p_weak.draft_k[i], 0u);

  TwigBatchPlanner::SeqInput mixed_min2[4] = {
      {3u, 6u, 0.85, 64u},
      {1u, 1u, 0.90, 64u},
      {2u, 4u, 0.80, 64u},
      {0u, 0u, 0.90, 64u},
  };
  const auto p_min2 =
      TwigBatchPlanner::plan_suffix_heterogeneous(mixed_min2, 4u, 16u, /*min_suffix_hit=*/2u);
  ASSERT_TRUE(p_min2.valid);
  ASSERT_EQ(p_min2.total_rows, 9u);
  ASSERT_EQ(p_min2.draft_k[0], 3u);
  ASSERT_EQ(p_min2.draft_k[1], 0u);
  ASSERT_EQ(p_min2.draft_k[2], 2u);
  ASSERT_EQ(p_min2.draft_k[3], 0u);
  ASSERT_EQ(p_min2.max_neural_steps, 0u);
}

ARCJET_TEST(v21_twig_max_total_rows_32_and_env_overrides) {
  ASSERT_EQ(TwigBatchPlanner::kMaxTotalRows, 32u);
  ASSERT_EQ(TwigBatchPlanner::kDefaultMaxTotalRows, 16u);

  // Legacy `batch_max_rows()` accepts 8/12/16/24/32 and defaults to 16 when unset/invalid.
  unsetenv("ARCJET_BATCH_MAX_ROWS");
  ASSERT_EQ(TwigBatchPlanner::batch_max_rows(), 16u);
  ASSERT_EQ(TwigBatchPlanner::v21_batch_max_rows(), 32u);
  setenv("ARCJET_BATCH_MAX_ROWS", "24", 1);
  ASSERT_EQ(TwigBatchPlanner::batch_max_rows(), 24u);
  ASSERT_EQ(TwigBatchPlanner::v21_batch_max_rows(), 24u);
  setenv("ARCJET_BATCH_MAX_ROWS", "32", 1);
  ASSERT_EQ(TwigBatchPlanner::batch_max_rows(), 32u);
  ASSERT_EQ(TwigBatchPlanner::v21_batch_max_rows(), 32u);
  setenv("ARCJET_BATCH_MAX_ROWS", "99", 1);
  ASSERT_EQ(TwigBatchPlanner::batch_max_rows(), 16u);
  ASSERT_EQ(TwigBatchPlanner::v21_batch_max_rows(), 32u);
  unsetenv("ARCJET_BATCH_MAX_ROWS");

  // M=12 heterogeneous suffix plan with max_total_rows=32 allocates up to 32 rows cleanly!
  std::array<TwigBatchPlanner::SeqInput, 12> m12{};
  for (uint32_t i = 0u; i < 12u; ++i) {
    m12[i] = {4u, 8u, 0.90, 64u};
  }
  const auto p32 = TwigBatchPlanner::plan_suffix_heterogeneous(m12.data(), 12u, 32u);
  ASSERT_TRUE(p32.valid);
  ASSERT_EQ(p32.total_rows, 32u);
  uint32_t expected_off = 0u;
  for (uint32_t i = 0u; i < 12u; ++i) {
    ASSERT_EQ(p32.row_offset[i], expected_off);
    ASSERT_TRUE(p32.draft_k[i] <= 3u);
    expected_off += 1u + p32.draft_k[i];
  }
  ASSERT_EQ(expected_off, 32u);
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
