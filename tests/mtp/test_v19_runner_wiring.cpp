#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "arcjet/engine_iface.h"
#include "arcjet/token_constraint.h"
#include "mtp_runner.h"
#include "prompt_lookup.h"
#include "runner.h"
#include "slot_pool.h"
#include "test_harness.h"
#include "v19_batch_policy.h"
#include "xe_two_level_head.h"

namespace {

using namespace arcjet;
using namespace arcjet::models::qwen4;

class MockDormantConstraint final : public TokenConstraint {
 public:
  explicit MockDormantConstraint(uint32_t activate_on_tok) : activate_on_tok_(activate_on_tok) {}

  bool active() const noexcept override { return active_; }
  bool allows(uint32_t token_id) const noexcept override {
    if (!active_) return true;
    return token_id == fallback_;
  }
  void accept(uint32_t token_id) noexcept override {
    accepted_.push_back(token_id);
    if (token_id == activate_on_tok_) {
      active_ = true;
    }
  }
  uint32_t allowed_prefix(const uint32_t* tokens, uint32_t n) const noexcept override {
    if (!active_) return n;
    uint32_t i = 0u;
    while (i < n && tokens[i] == fallback_) ++i;
    return i;
  }
  uint32_t propose_drafts(uint32_t*, uint32_t) const override { return 0u; }
  uint32_t fallback_token() const noexcept override { return fallback_; }

  const std::vector<uint32_t>& accepted() const noexcept { return accepted_; }

 private:
  uint32_t activate_on_tok_ = 0xFFFFFFFFu;
  uint32_t fallback_ = 999u;
  bool active_ = false;
  std::vector<uint32_t> accepted_;
};

class MockLazyDFlash2Provider final : public DFlash2DraftProvider {
 public:
  bool ready() const noexcept override { return true; }
  uint32_t propose_block(const float*, uint32_t, uint32_t, uint32_t*) override { return 0u; }
  uint32_t max_block_drafts() const noexcept override { return kDflash2MaxBlockDrafts; }
  bool wants_taps() const noexcept override { return true; }

  uint32_t propose_block_v2(const Dflash2BlockRequest&, Dflash2BlockResult& out) override {
    if (pending_rows_ > 0u) {
      ring_rows_ += pending_rows_;
      pending_rows_ = 0u;
      ++flush_count_;
    }
    out = next_block_;
    return out.count;
  }

  Result<void> append_context_taps(const float* const[kDflash2MaxTaps],
                                   uint32_t rows,
                                   const uint32_t*) override {
    ++eager_calls_;
    ring_rows_ += rows;
    ctx_len_ += rows;
    return Result<void>::Ok();
  }

  Result<void> append_context_taps_lazy(const float* const[kDflash2MaxTaps],
                                        uint32_t rows,
                                        const uint32_t*) override {
    ++lazy_calls_;
    pending_rows_ += rows;
    ctx_len_ += rows;
    return Result<void>::Ok();
  }

  uint32_t slot_context_len(uint32_t) const noexcept override { return ctx_len_; }
  uint32_t slot_ring_rows(uint32_t) const noexcept override { return ring_rows_; }
  uint32_t lazy_pending_tap_rows(uint32_t) const noexcept override { return pending_rows_; }
  uint32_t lazy_dropped_tap_rows(uint32_t) const noexcept override { return dropped_rows_; }
  uint64_t lazy_tap_flush_count() const noexcept override { return flush_count_; }

  Result<void> rollback_active(uint32_t drop_rows) noexcept override {
    last_rollback_drop_ = drop_rows;
    const uint32_t dp = std::min(drop_rows, pending_rows_);
    pending_rows_ -= dp;
    const uint32_t rem1 = drop_rows - dp;
    const uint32_t dd = std::min(rem1, dropped_rows_);
    dropped_rows_ -= dd;
    const uint32_t rem2 = rem1 - dd;
    const uint32_t dr = std::min(rem2, ring_rows_);
    ring_rows_ -= dr;
    ctx_len_ = (drop_rows <= ctx_len_) ? (ctx_len_ - drop_rows) : 0u;
    return Result<void>::Ok();
  }

  void set_ring_and_lazy_state(uint32_t ring_rows,
                               uint32_t pending_rows,
                               uint32_t dropped_rows) noexcept {
    ring_rows_ = ring_rows;
    pending_rows_ = pending_rows;
    dropped_rows_ = dropped_rows;
    ctx_len_ = ring_rows + pending_rows + dropped_rows;
  }

  uint32_t eager_calls() const noexcept { return eager_calls_; }
  uint32_t lazy_calls() const noexcept { return lazy_calls_; }
  uint32_t pending_rows() const noexcept { return pending_rows_; }
  uint32_t dropped_rows() const noexcept { return dropped_rows_; }
  uint32_t last_rollback_drop() const noexcept { return last_rollback_drop_; }
  uint64_t flush_count() const noexcept { return flush_count_; }
  void set_next_block(const Dflash2BlockResult& b) noexcept { next_block_ = b; }

 private:
  uint32_t eager_calls_ = 0u;
  uint32_t lazy_calls_ = 0u;
  uint32_t ring_rows_ = 0u;
  uint32_t pending_rows_ = 0u;
  uint32_t dropped_rows_ = 0u;
  uint32_t ctx_len_ = 0u;
  uint32_t last_rollback_drop_ = 0u;
  uint64_t flush_count_ = 0ULL;
  Dflash2BlockResult next_block_{};
};

}  // namespace

ARCJET_TEST(t06a_batched_graph_lru_scrub_and_aba_generation) {
  Qwen4MtpRunner mtp;

  // Build M=12 rows with distinct slot bases and monotonic rec_gen values.
  std::array<uint8_t, 12> dummy_rec{};
  std::array<float, 12> dummy_hb{};
  std::array<Qwen4MtpRunner::BatchedRow, Qwen4MtpRunner::kMaxBatchRows> rows{};
  std::array<uint8_t, Qwen4MtpRunner::kMaxBatchRows> masks{};
  for (uint32_t i = 0u; i < 12u; ++i) {
    rows[i].slot_base = (11u - i) * 64u;  // reverse order to exercise canonical sorting
    rows[i].recurrent = &dummy_rec[i];
    rows[i].rec_gen = 100ULL + i;
    rows[i].h_backbone = &dummy_hb[i];
    rows[i].update_mtp_kv = (i % 2u == 0u);
    masks[i] = static_cast<uint8_t>(i % 3u == 0u ? 1u : 0u);
  }

  const auto plan = Qwen4MtpRunner::plan_batched_dispatch(
      12u, /*need_logits=*/false, /*allow_screened_logits=*/true, /*want_full_logits=*/false,
      xe::gemv::TwoLevelHeadBackend::GpuXe, /*has_i8_qsa=*/true, /*has_compact_qsa=*/true,
      /*dual_tier_moe_enabled=*/true);

  const auto slot0 = mtp.prepare_batched_graph_slot(rows.data(), 12u, masks.data(), plan);
  ASSERT_TRUE(slot0.valid);
  ASSERT_TRUE(!slot0.hit);
  ASSERT_EQ(mtp.stats().batched_graph_lru_misses, uint64_t(1));
  ASSERT_EQ(mtp.stats().batched_graph_lru_hits, uint64_t(0));

  // Reverse/rotate caller order of the EXACT same 12 streams -> MUST hit the same LRU slot!
  std::array<Qwen4MtpRunner::BatchedRow, 12> permuted{};
  std::array<uint8_t, 12> permuted_masks{};
  for (uint32_t i = 0u; i < 12u; ++i) {
    const uint32_t src = (i + 5u) % 12u;
    permuted[i] = rows[src];
    permuted_masks[i] = masks[src];
  }
  const auto slot1 =
      mtp.prepare_batched_graph_slot(permuted.data(), 12u, permuted_masks.data(), plan);
  ASSERT_TRUE(slot1.valid);
  ASSERT_TRUE(slot1.hit);
  ASSERT_EQ(slot1.entry_idx, slot0.entry_idx);
  ASSERT_EQ(mtp.stats().batched_graph_lru_hits, uint64_t(1));

  // Verify permutation maps un-permute canonical argmax cleanly back to caller order.
  std::array<uint32_t, 12> canon_argmax{};
  for (uint32_t c = 0u; c < 12u; ++c) {
    canon_argmax[c] = 5000u + slot1.canon_map.key.slot_base[c];
  }
  std::array<uint32_t, 12> caller_argmax{};
  for (uint32_t orig = 0u; orig < 12u; ++orig) {
    const uint32_t c = slot1.canon_map.orig_to_canon[orig];
    caller_argmax[orig] = canon_argmax[c];
    ASSERT_EQ(caller_argmax[orig], 5000u + permuted[orig].slot_base);
  }

  // Insert an unrelated M=2 entry that does NOT reference &dummy_rec[3].
  std::array<Qwen4MtpRunner::BatchedRow, 2> other_rows{};
  std::array<uint8_t, 2> other_masks{0u, 0u};
  other_rows[0] = rows[0];
  other_rows[1] = rows[1];
  const auto slot_other =
      mtp.prepare_batched_graph_slot(other_rows.data(), 2u, other_masks.data(), plan);
  ASSERT_TRUE(slot_other.valid);
  ASSERT_TRUE(!slot_other.hit);
  ASSERT_TRUE(slot_other.entry_idx != slot0.entry_idx);

  // Scrubbing &dummy_rec[3] MUST invalidate the M=12 entry while leaving the M=2 entry resident!
  const uint32_t scrubbed = mtp.invalidate_batched_graphs_for_dev(&dummy_rec[3]);
  ASSERT_EQ(scrubbed, 1u);
  ASSERT_EQ(mtp.stats().batched_graph_dev_invalidations, uint64_t(1));

  // Re-querying M=2 still hits; re-querying M=12 with bumped ABA generation misses!
  const auto slot_other_hit =
      mtp.prepare_batched_graph_slot(other_rows.data(), 2u, other_masks.data(), plan);
  ASSERT_TRUE(slot_other_hit.hit);
  ASSERT_EQ(slot_other_hit.entry_idx, slot_other.entry_idx);

  rows[3].rec_gen = 999ULL;  // recycled VA after free_parked + realloc
  const auto slot_aba = mtp.prepare_batched_graph_slot(rows.data(), 12u, masks.data(), plan);
  ASSERT_TRUE(slot_aba.valid);
  ASSERT_TRUE(!slot_aba.hit);

  // invalidate_graphs() MUST scrub every remaining cached batched graph.
  mtp.invalidate_graphs();
  const auto slot_post_inv =
      mtp.prepare_batched_graph_slot(other_rows.data(), 2u, other_masks.data(), plan);
  ASSERT_TRUE(slot_post_inv.valid);
  ASSERT_TRUE(!slot_post_inv.hit);

  // Verify Qwen4Runner::free_parked scrubs parked_gen_ AND mtp_runner_ batched LRU cleanly on host.
  Qwen4Runner runner;
  uint8_t fake_arena_a[16] = {};
  const uint64_t gen1 = runner.parked_dev_tracker().on_alloc(fake_arena_a);
  ASSERT_TRUE(gen1 > 0ULL);
  ASSERT_EQ(runner.parked_dev_tracker().generation(fake_arena_a), gen1);

  ParkedSequence parked{};
  parked.dev = fake_arena_a;
  parked.dev_bytes = sizeof(fake_arena_a);
  parked.parked = true;
  runner.free_parked(parked);
  ASSERT_TRUE(parked.dev == nullptr);
  ASSERT_TRUE(!parked.parked);
  ASSERT_EQ(runner.parked_dev_tracker().generation(fake_arena_a), uint64_t(0));

  // Reallocating the exact same VA MUST yield a strictly higher monotonic generation (ABA-safe).
  const uint64_t gen2 = runner.parked_dev_tracker().on_alloc(fake_arena_a);
  ASSERT_TRUE(gen2 > gen1);
}

ARCJET_TEST(t06a_b12_constants_slot_pool_and_dispatch_plan) {
  ASSERT_EQ(Qwen4MtpRunner::kMaxBatchRows, 12u);
  ASSERT_EQ(v19::kV19MaxBatchRows, 12u);

  // Default SlotPool max_slots raised from 8 -> 12 and handles 12 active agents in 819,200 rows.
  SlotPool pool(819200u);
  ASSERT_EQ(pool.max_slots(), 12u);
  for (uint32_t i = 0u; i < 12u; ++i) {
    const auto res = pool.admit_new(/*prompt_tokens=*/512u, /*max_new_tokens=*/4096u,
                                    /*mark_fixed=*/true);
    ASSERT_EQ(res.status, SlotPoolStatus::Ok);
  }
  ASSERT_EQ(pool.resident_count(), size_t(12));
  // 13th concurrent agent while all 12 slots are fixed/busy MUST return WaitForActiveSlots.
  const auto res13 = pool.admit_new(/*prompt_tokens=*/512u, /*max_new_tokens=*/4096u,
                                    /*mark_fixed=*/true);
  ASSERT_EQ(res13.status, SlotPoolStatus::WaitForActiveSlots);

  // BatchedDispatchPlan covers GpuXe greedy/sampled, CpuTmac greedy/sampled, and FullUnscreened,
  // with distinct (dispatch_flags, head_k2) keys for every dispatch combination.
  const auto p_gpu_g = Qwen4MtpRunner::plan_batched_dispatch(
      8u, /*need_logits=*/false, /*allow_screened_logits=*/true, /*want_full_logits=*/false,
      xe::gemv::TwoLevelHeadBackend::GpuXe, true, true, true);
  ASSERT_EQ(p_gpu_g.head_mode, Qwen4MtpRunner::BatchedHeadMode::kGpuTwoLevelGreedy);
  ASSERT_EQ(p_gpu_g.head_k2, xe::gemv::kTwoLevelDefaultK2Greedy);
  ASSERT_TRUE(p_gpu_g.use_i8_qsa);
  ASSERT_TRUE(p_gpu_g.use_compact_qsa);
  ASSERT_TRUE(p_gpu_g.use_dual_tier_moe);

  const auto p_gpu_s = Qwen4MtpRunner::plan_batched_dispatch(
      8u, /*need_logits=*/true, /*allow_screened_logits=*/true, /*want_full_logits=*/false,
      xe::gemv::TwoLevelHeadBackend::GpuXe, true, true, true);
  ASSERT_EQ(p_gpu_s.head_mode, Qwen4MtpRunner::BatchedHeadMode::kGpuTwoLevelSampled);
  ASSERT_EQ(p_gpu_s.head_k2, xe::gemv::kTwoLevelDefaultK2Sampled);
  ASSERT_TRUE(p_gpu_s.dispatch_flags != p_gpu_g.dispatch_flags);

  const auto p_full = Qwen4MtpRunner::plan_batched_dispatch(
      8u, /*need_logits=*/true, /*allow_screened_logits=*/false, /*want_full_logits=*/false,
      xe::gemv::TwoLevelHeadBackend::GpuXe, true, true, true);
  ASSERT_EQ(p_full.head_mode, Qwen4MtpRunner::BatchedHeadMode::kFullUnscreened);
  ASSERT_EQ(p_full.head_k2, 0u);
  ASSERT_TRUE(p_full.dispatch_flags != p_gpu_s.dispatch_flags);

  const auto p_want_full = Qwen4MtpRunner::plan_batched_dispatch(
      8u, /*need_logits=*/false, /*allow_screened_logits=*/true, /*want_full_logits=*/true,
      xe::gemv::TwoLevelHeadBackend::GpuXe, true, true, true);
  ASSERT_EQ(p_want_full.head_mode, Qwen4MtpRunner::BatchedHeadMode::kFullUnscreened);

  const auto p_no_dual = Qwen4MtpRunner::plan_batched_dispatch(
      8u, /*need_logits=*/false, /*allow_screened_logits=*/true, /*want_full_logits=*/false,
      xe::gemv::TwoLevelHeadBackend::GpuXe, true, true, false);
  ASSERT_TRUE(p_no_dual.dispatch_flags != p_gpu_g.dispatch_flags);

  // QSA split scratch capacity MUST cover M=1..16 across both Qwen4 (16,2) and 1-KV-head (8,1).
  const auto check_qsa_cap = [](uint32_t max_m, uint32_t qh, uint32_t kvh) {
    const uint64_t cap = Qwen4MtpRunner::compute_qsa_split_cap_slices(max_m, qh, kvh);
    const uint32_t gqa = qh / kvh;
    const uint32_t q_chunks = (gqa + 7u) >> 3;
    for (uint32_t m = 1u; m <= max_m; ++m) {
      const uint32_t base_wgs = m * kvh * q_chunks;
      uint32_t splits = (64u + base_wgs - 1u) / base_wgs;
      if (splits < 1u) splits = 1u;
      if (splits > 32u) splits = 32u;
      ASSERT_TRUE(static_cast<uint64_t>(m) * qh * splits <= cap);
    }
  };
  check_qsa_cap(12u, 16u, 2u);
  check_qsa_cap(16u, 16u, 2u);
  check_qsa_cap(12u, 8u, 1u);
  check_qsa_cap(16u, 8u, 1u);

  // BatchSpecWorkspace bytes with kMaxSeqs=12 stay well below 64 MiB.
  ArcjetModelConfig cfg35b{};
  cfg35b.hidden_size = 2048u;
  cfg35b.hc_count = 4u;
  cfg35b.num_hidden_layers = 40u;
  cfg35b.vocab_size = 248320u;
  cfg35b.deltanet_num_k_heads = 16u;
  cfg35b.deltanet_head_k_dim = 128u;
  cfg35b.deltanet_num_v_heads = 32u;
  cfg35b.deltanet_head_v_dim = 128u;
  const uint64_t ws_bytes = Qwen4Runner::batch_spec_workspace_bytes(cfg35b, 30u);
  ASSERT_TRUE(ws_bytes < (64ULL << 20));
}

ARCJET_TEST(t06a_hetero_suffix_batched_spec_m2_to_m12) {
  // 12 concurrent streams: 2 hit suffix lookup (len 3 and 2), 10 miss -> zero neural drafts,
  // total_rows = 12 + 4 = 16 (budget = 16 - 12 = 4 -> top hitter gets 3, second gets 1).
  std::array<TwigBatchPlanner::SeqInput, 12> seqs{};
  for (uint32_t i = 0u; i < 12u; ++i) {
    seqs[i].lookup_match_len = 0u;
    seqs[i].ema_accept_rate = 0.70;
    seqs[i].max_rem_rows = 64u;
  }
  seqs[4].lookup_match_len = 5u;
  seqs[9].lookup_match_len = 2u;
  const auto plan = TwigBatchPlanner::plan_suffix_heterogeneous(seqs.data(), 12u, 16u);
  ASSERT_TRUE(plan.valid);
  ASSERT_EQ(plan.max_neural_steps, 0u);
  ASSERT_EQ(plan.total_rows, 16u);
  ASSERT_EQ(plan.draft_k[4], 3u);
  ASSERT_EQ(plan.draft_k[9], 1u);
  for (uint32_t i = 0u; i < 12u; ++i) {
    if (i != 4u && i != 9u) ASSERT_EQ(plan.draft_k[i], 0u);
  }
  ASSERT_TRUE(twig_plan_eligible_for_batch_spec(plan, 12u));

  // When NO stream hits suffix lookup, total_rows == M -> ineligible -> falls back to 1-token batch.
  seqs[4].lookup_match_len = 0u;
  seqs[9].lookup_match_len = 0u;
  const auto plan_none = TwigBatchPlanner::plan_suffix_heterogeneous(seqs.data(), 12u, 16u);
  ASSERT_TRUE(plan_none.valid);
  ASSERT_EQ(plan_none.total_rows, 12u);
  ASSERT_TRUE(!twig_plan_eligible_for_batch_spec(plan_none, 12u));

  // Unloaded runner argument validation admits M in [2, 12] and rejects M=1 / M=13.
  Qwen4Runner runner;
  Qwen4Runner::BatchedSpecRequest dummy_reqs[13]{};
  Qwen4Runner::BatchedSpecOutput dummy_outs[13]{};
  ASSERT_EQ(runner.batched_speculative_decode_step(dummy_reqs, 1u, dummy_outs).error(),
            ErrorCode::INVALID_ARGUMENT);
  ASSERT_EQ(runner.batched_speculative_decode_step(dummy_reqs, 13u, dummy_outs).error(),
            ErrorCode::INVALID_ARGUMENT);
  ASSERT_EQ(runner.batched_speculative_decode_step(dummy_reqs, 12u, dummy_outs).error(),
            ErrorCode::INTERNAL_ERROR);  // passed arg validation, hit !loaded_
}

ARCJET_TEST(t06a_dflash2_phase_lock_lazy_taps_and_truncation) {
  constexpr uint32_t kTokThinkOpen = 248068u;
  constexpr uint32_t kTokThinkClose = 248069u;
  constexpr uint32_t kTokToolCallOpen = 248058u;

  // 1. StreamPhase classification: strict <think> lock, instant exit on </think>, <tool_call>.
  const std::vector<uint32_t> hist_in_think = {10u, kTokThinkOpen, 42u, 43u};
  ASSERT_EQ(classify_dflash2_stream_phase(44u, hist_in_think.data(), hist_in_think.size(), true),
            v19::Dflash2PhasePolicy::StreamPhase::Think);
  ASSERT_EQ(classify_dflash2_stream_phase(kTokThinkClose, hist_in_think.data(),
                                          hist_in_think.size(), true),
            v19::Dflash2PhasePolicy::StreamPhase::CodeOrTool);
  ASSERT_EQ(classify_dflash2_stream_phase(kTokThinkClose, hist_in_think.data(),
                                          hist_in_think.size(), false),
            v19::Dflash2PhasePolicy::StreamPhase::PostThinkProse);
  const std::vector<uint32_t> hist_prose = {10u, 11u, 12u};
  ASSERT_EQ(classify_dflash2_stream_phase(kTokToolCallOpen, hist_prose.data(), hist_prose.size(),
                                          false),
            v19::Dflash2PhasePolicy::StreamPhase::CodeOrTool);

  // 2. Phase-locked routing + lazy tap buffering during <think> + 0-step </think> snap.
  Qwen4MtpRunner mtp;
  MockLazyDFlash2Provider mock;
  mtp.set_draft_provider_kind(DraftProviderKind::kAuto);
  mtp.set_dflash2_provider(&mock);

  // 50 steps inside <think> -> ALWAYS blk.40 (false), ZERO DFlash2 probes, lazy taps active!
  for (uint32_t step = 0u; step < 50u; ++step) {
    const bool use_df = mtp.dflash2_select_step_regime(
        /*dflash2_available=*/true, v19::Dflash2PhasePolicy::StreamPhase::Think,
        /*cold_plain_chat=*/false);
    ASSERT_TRUE(!use_df);
    ASSERT_TRUE(mtp.dflash2_should_buffer_taps_lazy());
  }

  // Routing taps while in <think> calls append_context_taps_lazy (NOT eager append_context_taps).
  const float* dummy_taps[kDflash2MaxTaps] = {nullptr, nullptr, nullptr, nullptr, nullptr};
  const uint32_t dummy_pos[2] = {10u, 11u};
  ASSERT_TRUE(mtp.dflash2_route_committed_taps(dummy_taps, 2u, dummy_pos).ok());
  ASSERT_EQ(mock.lazy_calls(), 1u);
  ASSERT_EQ(mock.eager_calls(), 0u);
  ASSERT_EQ(mock.pending_rows(), 2u);

  // Step 0 on </think>: instant snap to DFlash2 (`true`), lazy mode switches off -> eager append!
  const bool snapped = mtp.dflash2_select_step_regime(
      /*dflash2_available=*/true, v19::Dflash2PhasePolicy::StreamPhase::PostThinkProse,
      /*cold_plain_chat=*/false);
  ASSERT_TRUE(snapped);
  ASSERT_TRUE(!mtp.dflash2_should_buffer_taps_lazy());

  // 3. Pre-verify confidence truncation: sharp confidence drop truncates M=8 -> M=3 (k_eff=2).
  Dflash2BlockResult block{};
  block.count = 7u;
  block.has_top1_probs = true;
  const float drop_probs[7] = {0.96f, 0.94f, 0.08f, 0.05f, 0.04f, 0.03f, 0.02f};
  for (uint32_t i = 0u; i < 7u; ++i) {
    block.tokens[i] = 100u + i;
    block.top1_probs[i] = drop_probs[i];
  }
  const uint32_t k_eff = mtp.apply_dflash2_confidence_truncation(block);
  ASSERT_EQ(k_eff, 2u);
  ASSERT_EQ(block.count, 2u);
  ASSERT_EQ(mtp.stats().dflash2_truncations, uint64_t(1));

  // High confidence across all 7 positions preserves full k_eff = 7 (no extra truncation).
  Dflash2BlockResult hi_block{};
  hi_block.count = 7u;
  hi_block.has_top1_probs = true;
  for (uint32_t i = 0u; i < 7u; ++i) {
    hi_block.tokens[i] = 200u + i;
    hi_block.top1_probs[i] = 0.99f;
  }
  const uint32_t k_hi = mtp.apply_dflash2_confidence_truncation(hi_block);
  ASSERT_EQ(k_hi, 7u);
  ASSERT_EQ(hi_block.count, 7u);
  ASSERT_EQ(mtp.stats().dflash2_truncations, uint64_t(1));
}

ARCJET_TEST(t06a_workspace_shadow_ingestion_via_engine_iface) {
  GlobalSuffixCorpus::instance().clear();

  // Deterministic character-level tokenizer mapping bytes to distinct token IDs (1000 + byte).
  auto encode_fn = [](std::string_view text, std::vector<uint32_t>* out) -> bool {
    out->clear();
    out->reserve(text.size());
    for (unsigned char c : text) {
      out->push_back(1000u + static_cast<uint32_t>(c));
    }
    return !out->empty();
  };

  auto engine = create_qwen4_engine();
  ASSERT_TRUE(engine != nullptr);

  const std::string doc =
      "int compute_fast_v19(int alpha, int beta) {\n"
      "  return alpha * 3 + beta;\n"
      "}\n";
  std::vector<uint32_t> raw_toks;
  ASSERT_TRUE(encode_fn(doc, &raw_toks));

  const uint64_t total_indexed = engine->ingest_workspace_document_with_shadows(doc, encode_fn);
  ASSERT_TRUE(total_indexed > raw_toks.size());  // raw + JSON + diff shadows all published

  // Query space-prefixed unified diff context line ("   return alpha * 3") in GlobalSuffixCorpus!
  std::vector<uint32_t> spaced_line;
  ASSERT_TRUE(encode_fn("   return alpha * 3", &spaced_line));
  ASSERT_TRUE(spaced_line.size() >= 8u);
  uint32_t cont_out[8] = {};
  uint32_t match_len = 0u;
  const uint32_t got_cont = GlobalSuffixCorpus::instance().query_prefix(
      spaced_line.data(), 10u, 8u, cont_out, &match_len);
  ASSERT_TRUE(got_cont >= 1u);
  ASSERT_TRUE(match_len >= 4u);
}

ARCJET_TEST(t06a_treewy_dormant_constraint_accept_and_midburst_truncation) {
  // Build a real branched hybrid tree (primary + secondary + suffix) so we test BOTH
  // linear-chain AND branched `accepted_secondary` / `accepted_suffix` truncation paths!
  HybridTreeBuildInput in{};
  in.cur_token = 10u;
  const uint32_t prim[3] = {20u, 30u, 40u};
  const uint32_t sec[2] = {21u, 31u};
  const uint32_t suf[2] = {22u, 32u};
  in.primary_tokens = prim;
  in.primary_len = 3u;
  in.step1_p1 = 0.65f;
  in.secondary_tokens = sec;
  in.secondary_len = 2u;
  in.step1_p2 = 0.25f;
  in.suffix_tokens = suf;
  in.suffix_len = 2u;
  in.suffix_score = 0.80f;
  in.max_rem = 16u;
  const HybridCandidateTree tree = build_hybrid_candidate_tree(in);
  ASSERT_TRUE(tree.is_tree);
  ASSERT_TRUE(tree.active_b >= 4u);

  // Target argmax walks root(0)->prim1(20)->prim2(30)->prim3(40)->bonus(50).
  std::array<uint32_t, kMaxTreeNodes> argmax{};
  argmax.fill(50u);
  argmax[0] = 20u;
  for (uint32_t i = 1u; i < tree.active_b; ++i) {
    if (tree.tokens[i] == 20u) argmax[i] = 30u;
    if (tree.tokens[i] == 30u) argmax[i] = 40u;
    if (tree.tokens[i] == 40u) argmax[i] = 50u;
  }

  // Case 1: Constraint stays dormant across the entire burst -> ALL 4 tokens accepted into
  // constraint, decision stays completely intact.
  {
    TreeVerifyDecision dec = verify_tree_greedy(tree, argmax.data());
    ASSERT_EQ(dec.commit_n, 4u);
    ASSERT_EQ(dec.accepted_count, 3u);
    MockDormantConstraint dormant(/*activate_on_tok=*/9999u);
    apply_dormant_constraint_to_tree_decision(dec, tree, &dormant);
    ASSERT_EQ(dec.commit_n, 4u);
    ASSERT_EQ(dec.accepted_count, 3u);
    ASSERT_EQ(dormant.accepted().size(), size_t(4));
    ASSERT_EQ(dormant.accepted()[0], 20u);
    ASSERT_EQ(dormant.accepted()[1], 30u);
    ASSERT_EQ(dormant.accepted()[2], 40u);
    ASSERT_EQ(dormant.accepted()[3], 50u);
  }

  // Case 2: Token `30` (emitted index 1) activates the constraint (e.g. ForceCloseThinkConstraint
  // hitting think_budget or ToolCallGuard seeing <tool_call>) -> MUST accept [20, 30] and truncate
  // BEFORE committing tokens [40, 50], updating commit_n, accepted_count, terminal_node, and
  // packed path_lo / path_hi nibbles!
  {
    TreeVerifyDecision dec = verify_tree_greedy(tree, argmax.data());
    const uint8_t node0 = dec.path_nodes[0];
    const uint8_t node1 = dec.path_nodes[1];
    MockDormantConstraint activating(/*activate_on_tok=*/30u);
    apply_dormant_constraint_to_tree_decision(dec, tree, &activating);
    ASSERT_TRUE(activating.active());
    ASSERT_EQ(activating.accepted().size(), size_t(2));
    ASSERT_EQ(activating.accepted()[0], 20u);
    ASSERT_EQ(activating.accepted()[1], 30u);
    ASSERT_EQ(dec.emitted_tokens.size(), size_t(2));
    ASSERT_EQ(dec.emitted_tokens[0], 20u);
    ASSERT_EQ(dec.emitted_tokens[1], 30u);
    ASSERT_EQ(dec.commit_n, 2u);
    ASSERT_EQ(dec.accepted_count, 1u);
    ASSERT_EQ(dec.terminal_node, node1);
    ASSERT_EQ(dec.path_nodes[0], node0);
    ASSERT_EQ(dec.path_nodes[1], node1);
    ASSERT_EQ(dec.path_nodes[2], uint8_t(0xFu));
    const uint32_t expected_lo =
        0xFFFFFF00u | (static_cast<uint32_t>(node1 & 0xFu) << 4u) | (static_cast<uint32_t>(node0 & 0xFu));
    ASSERT_EQ(dec.path_lo, expected_lo);
    ASSERT_EQ(dec.path_hi, 0xFFFFFFFFu);
  }

  // Case 3: Branched secondary walk truncated at root -> accepted_secondary cleared back to false!
  {
    std::array<uint32_t, kMaxTreeNodes> sec_argmax{};
    sec_argmax.fill(60u);
    sec_argmax[0] = 21u;
    for (uint32_t i = 1u; i < tree.active_b; ++i) {
      if (tree.tokens[i] == 21u) sec_argmax[i] = 31u;
    }
    TreeVerifyDecision dec = verify_tree_greedy(tree, sec_argmax.data());
    ASSERT_TRUE(dec.accepted_secondary);
    ASSERT_EQ(dec.commit_n, 3u);
    MockDormantConstraint act_at_root(/*activate_on_tok=*/21u);
    apply_dormant_constraint_to_tree_decision(dec, tree, &act_at_root);
    ASSERT_EQ(dec.commit_n, 1u);
    ASSERT_EQ(dec.accepted_count, 0u);
    ASSERT_EQ(dec.terminal_node, 0u);
    ASSERT_TRUE(!dec.accepted_secondary);
    ASSERT_EQ(dec.path_lo, 0xFFFFFFF0u);
    ASSERT_EQ(dec.path_hi, 0xFFFFFFFFu);
  }
}

ARCJET_TEST(t06a_contended_prefill_chunk_cap_and_telemetry_defaults) {
  // Uncapped solo prefill (`cap == 0` or `cap >= hw_max_chunk`) preserves hw_max_chunk.
  ASSERT_EQ(effective_prefill_chunk_size(2048u, 0u, true), 2048u);
  ASSERT_EQ(effective_prefill_chunk_size(2048u, 4096u, true), 2048u);

  // Contended cap clamps cleanly while preserving 64-token chunk alignment when align64 == true.
  ASSERT_EQ(effective_prefill_chunk_size(2048u, 512u, true), 512u);
  ASSERT_EQ(effective_prefill_chunk_size(2048u, 500u, true), 448u);
  ASSERT_EQ(effective_prefill_chunk_size(2048u, 32u, true), 64u);
  ASSERT_EQ(effective_prefill_chunk_size(48u, 32u, true), 48u);
  ASSERT_EQ(effective_prefill_chunk_size(2048u, 32u, false), 32u);

  // Runner + InferenceEngine seam accepts set_prefill_chunk_cap cleanly.
  Qwen4Runner runner;
  ASSERT_EQ(runner.prefill_chunk_cap(), 0u);
  runner.set_prefill_chunk_cap(512u);
  ASSERT_EQ(runner.prefill_chunk_cap(), 512u);
  runner.set_prefill_chunk_cap(0u);
  ASSERT_EQ(runner.prefill_chunk_cap(), 0u);

  auto engine = create_qwen4_engine();
  engine->set_prefill_chunk_cap(512u);
  engine->set_prefill_chunk_cap(0u);

  // Additive v1.9 telemetry defaults to 0 on SlotStats & DraftProviderStats.
  const SlotStats ss{};
  ASSERT_EQ(ss.batched_graph_lru_hits, uint64_t(0));
  ASSERT_EQ(ss.batched_graph_lru_misses, uint64_t(0));
  ASSERT_EQ(ss.batched_graph_lru_evictions, uint64_t(0));
  ASSERT_EQ(ss.batched_graph_dev_invalidations, uint64_t(0));
  const DraftProviderStats dp{};
  ASSERT_EQ(dp.dflash2_truncations, uint64_t(0));
  ASSERT_EQ(dp.dflash2_lazy_flushes, uint64_t(0));
}

ARCJET_TEST(t06a_lru_eviction_shuts_down_cl_and_abandon_prevents_stale_hit) {
  Qwen4MtpRunner mtp;
  const auto plan = Qwen4MtpRunner::plan_batched_dispatch(
      1u, /*need_logits=*/false, /*allow_screened_logits=*/true, /*want_full_logits=*/false,
      xe::gemv::TwoLevelHeadBackend::GpuXe, /*has_i8_qsa=*/true, /*has_compact_qsa=*/true,
      /*dual_tier_moe_enabled=*/true);

  std::array<uint8_t, 10> recs{};
  const uint8_t mask = 0u;
  std::array<uint32_t, v19::BatchedGraphLruPolicy::kCapacity> filled_slots{};
  for (uint32_t k = 0u; k < v19::BatchedGraphLruPolicy::kCapacity; ++k) {
    Qwen4MtpRunner::BatchedRow row{};
    row.slot_base = k * 64u;
    row.recurrent = &recs[k];
    row.rec_gen = 1ULL + k;
    const auto res = mtp.prepare_batched_graph_slot(&row, 1u, &mask, plan);
    ASSERT_TRUE(res.valid);
    ASSERT_TRUE(!res.hit);
    ASSERT_TRUE(!res.evicted);
    ASSERT_TRUE(!mtp.batched_graph_slot_recorded(res.entry_idx));
    mtp.mark_batched_graph_slot_recorded_for_test(res.entry_idx);
    ASSERT_TRUE(mtp.batched_graph_slot_recorded(res.entry_idx));
    filled_slots[k] = res.entry_idx;
  }

  // 9th distinct key evicts LRU slot 0: prepare_batched_graph_slot MUST immediately clear
  // `recorded` (and `.cl.shutdown()`) BEFORE any prefetch/record step can fail!
  Qwen4MtpRunner::BatchedRow row8{};
  row8.slot_base = 8u * 64u;
  row8.recurrent = &recs[8];
  row8.rec_gen = 9ULL;
  const auto ev = mtp.prepare_batched_graph_slot(&row8, 1u, &mask, plan);
  ASSERT_TRUE(ev.valid);
  ASSERT_TRUE(!ev.hit);
  ASSERT_TRUE(ev.evicted);
  ASSERT_EQ(ev.entry_idx, filled_slots[0]);
  ASSERT_TRUE(!mtp.batched_graph_slot_recorded(ev.entry_idx));

  // Simulate mid-step failure (e.g. engram_->prefetch_async or record_batched_graph error) via
  // abandon_batched_graph_slot: the next lookup of `row8` MUST miss (never falsely hit an
  // unrecorded CL!).
  mtp.abandon_batched_graph_slot(ev.entry_idx);
  ASSERT_TRUE(!mtp.batched_graph_slot_recorded(ev.entry_idx));
  const auto retry = mtp.prepare_batched_graph_slot(&row8, 1u, &mask, plan);
  ASSERT_TRUE(retry.valid);
  ASSERT_TRUE(!retry.hit);
  ASSERT_EQ(retry.entry_idx, ev.entry_idx);
  ASSERT_TRUE(!mtp.batched_graph_slot_recorded(retry.entry_idx));
}

ARCJET_TEST(t06a_decode_batch_top_k_zero_requires_exact_full_logits) {
  // Greedy (temp <= 0 or top_k == 1) always allows fast 2LVL greedy head even when top_k == 0.
  {
    GenerationRequest req{};
    req.temperature = 0.0f;
    req.top_k = 0u;
    req.min_p = 0.0f;
    ASSERT_TRUE(batch_row_allows_screened_logits(req));
    const auto plan = Qwen4MtpRunner::plan_batched_dispatch(
        8u, /*need_logits=*/false, /*allow_screened_logits=*/batch_row_allows_screened_logits(req),
        /*want_full_logits=*/false, xe::gemv::TwoLevelHeadBackend::GpuXe, true, true, true);
    ASSERT_EQ(plan.head_mode, Qwen4MtpRunner::BatchedHeadMode::kGpuTwoLevelGreedy);
  }
  {
    GenerationRequest req{};
    req.temperature = 0.7f;
    req.top_k = 1u;
    ASSERT_TRUE(batch_row_allows_screened_logits(req));
  }

  // Bounded sampled (default top_k = 20, or up to kTwoLevelDefaultK2Sampled = 128) uses 2LVL=gpu.
  {
    GenerationRequest req{};
    req.temperature = 0.7f;
    req.top_k = 20u;
    req.min_p = 0.0f;
    ASSERT_TRUE(batch_row_allows_screened_logits(req));
    const auto plan = Qwen4MtpRunner::plan_batched_dispatch(
        8u, /*need_logits=*/true, /*allow_screened_logits=*/batch_row_allows_screened_logits(req),
        /*want_full_logits=*/false, xe::gemv::TwoLevelHeadBackend::GpuXe, true, true, true);
    ASSERT_EQ(plan.head_mode, Qwen4MtpRunner::BatchedHeadMode::kGpuTwoLevelSampled);
    ASSERT_EQ(plan.head_k2, xe::gemv::kTwoLevelDefaultK2Sampled);
  }
  {
    GenerationRequest req{};
    req.temperature = 0.7f;
    req.top_k = xe::gemv::kTwoLevelDefaultK2Sampled;
    req.min_p = 0.0f;
    ASSERT_TRUE(batch_row_allows_screened_logits(req));
  }

  // Unbounded sampled (`top_k == 0`, `temp > 0`) MUST disable screened logits so 248,192 vocab
  // tokens are never silently truncated to -INF (`TV == 0.0`, matching solo decode).
  {
    GenerationRequest req{};
    req.temperature = 0.7f;
    req.top_p = 0.95f;
    req.top_k = 0u;
    req.min_p = 0.0f;
    ASSERT_TRUE(!batch_row_allows_screened_logits(req));
    const auto plan = Qwen4MtpRunner::plan_batched_dispatch(
        8u, /*need_logits=*/true, /*allow_screened_logits=*/batch_row_allows_screened_logits(req),
        /*want_full_logits=*/false, xe::gemv::TwoLevelHeadBackend::GpuXe, true, true, true);
    ASSERT_EQ(plan.head_mode, Qwen4MtpRunner::BatchedHeadMode::kFullUnscreened);
  }

  // Wide `top_k > 128` and `min_p > 0` MUST also require exact full logits.
  {
    GenerationRequest req{};
    req.temperature = 0.7f;
    req.top_k = xe::gemv::kTwoLevelDefaultK2Sampled + 1u;
    ASSERT_TRUE(!batch_row_allows_screened_logits(req));
  }
  {
    GenerationRequest req{};
    req.temperature = 0.7f;
    req.top_k = 40u;
    req.min_p = 0.05f;
    ASSERT_TRUE(!batch_row_allows_screened_logits(req));
  }
}

ARCJET_TEST(t06a_batched_qsa_i8_pool_advance_gated_on_verify_flag) {
  // Active only when BOTH state i8 pool AND verify i8 flag AND 4x128/kpool=4 geometry hold.
  ASSERT_TRUE(Qwen4MtpRunner::batched_qsa_i8_active(
      /*state_i8_enabled=*/true, /*verify_i8_enabled=*/true, 4u, 128u, 4u));
  // ARCJET_QSA_INDEXER_I8_VERIFY=0 MUST gate off both kernel launch and s.qsa_i8_built_pools!
  ASSERT_TRUE(!Qwen4MtpRunner::batched_qsa_i8_active(
      /*state_i8_enabled=*/true, /*verify_i8_enabled=*/false, 4u, 128u, 4u));
  ASSERT_TRUE(!Qwen4MtpRunner::batched_qsa_i8_active(
      /*state_i8_enabled=*/false, /*verify_i8_enabled=*/true, 4u, 128u, 4u));
  ASSERT_TRUE(!Qwen4MtpRunner::batched_qsa_i8_active(true, true, 2u, 128u, 4u));
  ASSERT_TRUE(!Qwen4MtpRunner::batched_qsa_i8_active(true, true, 4u, 64u, 4u));
  ASSERT_TRUE(!Qwen4MtpRunner::batched_qsa_i8_active(true, true, 4u, 128u, 8u));
}

ARCJET_TEST(t06a_dflash2_rollback_includes_dropped_lazy_rows) {
  Qwen4MtpRunner mtp;
  MockLazyDFlash2Provider mock;
  // Simulate >2048 <think> tokens: 100 pre-think KV ring rows + 2048 pending + 500 wrapped/dropped.
  mock.set_ring_and_lazy_state(/*ring_rows=*/100u, /*pending_rows=*/2048u, /*dropped_rows=*/500u);
  mtp.set_dflash2_provider(&mock);
  ASSERT_EQ(mtp.dflash2_slot_context_len(0u), 2648u);

  // Dropping 2550 rows must NOT clamp prematurely at ring + pending (2148); it must drop all 2550
  // rows so logical context_len == 98!
  mtp.dflash2_rollback_slot(0u, 2550u);
  ASSERT_EQ(mock.last_rollback_drop(), 2550u);
  ASSERT_EQ(mock.pending_rows(), 0u);
  ASSERT_EQ(mock.dropped_rows(), 0u);
  ASSERT_EQ(mock.slot_ring_rows(0u), 98u);
  ASSERT_EQ(mtp.dflash2_slot_context_len(0u), 98u);

  // Oversized drop still clamps safely to total_avail (ring + pending + dropped).
  mock.set_ring_and_lazy_state(/*ring_rows=*/10u, /*pending_rows=*/20u, /*dropped_rows=*/5u);
  mtp.dflash2_rollback_slot(0u, 100u);
  ASSERT_EQ(mock.last_rollback_drop(), 35u);
  ASSERT_EQ(mtp.dflash2_slot_context_len(0u), 0u);
}

// ============================================================================
// v2.0 Speed Track S4: Fast Slot Parking (O(1) swap + 1-submit GPU batching),
// Fast batched_speculative_decode_step (2LVL=gpu + dispatch_verify_linear +
// fused HC + ARCJET_FAST_BATCH_SPEC kill switch), and ingest_prompt() wiring.
// ============================================================================

ARCJET_TEST(s4_park_unpark_host_state_zero_copy_swap_and_fresh_slot_clean) {
  Qwen4MtpRunner runner;
  MtpConfig cfg{};
  cfg.prompt_lookup = true;
  cfg.lookup_min_ngram = 3u;
  cfg.lookup_max_ngram = 4u;
  runner.set_config(cfg);

  // Attach shadow hooks so we also prove swap preserves runtime hooks across park/unpark.
  std::vector<std::string> pieces(1024u);
  for (uint32_t c = 1u; c < 128u; ++c) pieces[200u + c] = std::string(1u, static_cast<char>(c));
  auto enc = [](std::string_view sv, std::vector<uint32_t>* out) -> bool {
    for (unsigned char c : sv) out->push_back(200u + static_cast<uint32_t>(c));
    return !sv.empty();
  };
  runner.set_shadow_piece_table(&pieces, enc);

  // Feed Slot A prompt with a recognizable repeating continuation [500..505] -> [600..607].
  const std::vector<uint32_t> prompt_a = {
      500u, 501u, 502u, 503u, 504u, 505u, 600u, 601u, 602u, 603u, 604u, 605u,
      700u, 701u, 500u, 501u, 502u, 503u, 504u};
  (void)runner.ingest_prompt(prompt_a.data(), prompt_a.size(), /*is_code_or_tool=*/true);
  const uint32_t* const ring_ptr_a = runner.lookup_proposer().ring_data();
  const uint32_t* const tables_ptr_a = runner.lookup_proposer().tables_data();
  ASSERT_TRUE(ring_ptr_a != nullptr);
  ASSERT_TRUE(tables_ptr_a != nullptr);
  ASSERT_EQ(runner.lookup_proposer().total_fed(), prompt_a.size());

  // Park Slot A -> O(1) pointer transfer into slot_a.lookup (ZERO deep copy!).
  MtpParkedState slot_a{};
  const uint32_t* const spare_ring_a = slot_a.lookup.ring_data();
  runner.park_host_state(&slot_a);
  ASSERT_TRUE(slot_a.valid);
  ASSERT_EQ(slot_a.lookup.ring_data(), ring_ptr_a);
  ASSERT_EQ(slot_a.lookup.tables_data(), tables_ptr_a);
  ASSERT_EQ(slot_a.lookup.total_fed(), prompt_a.size());
  // Runner received slot_a's clean spare buffer with zero indexed tokens and intact hooks!
  ASSERT_EQ(runner.lookup_proposer().ring_data(), spare_ring_a);
  ASSERT_EQ(runner.lookup_proposer().total_fed(), 0ULL);
  ASSERT_EQ(runner.lookup_proposer().shadow_piece_table(), &pieces);

  // Feed Slot B (different tokens, plain chat prose) and park into slot_b.
  const std::vector<uint32_t> prompt_b = {
      800u, 801u, 802u, 803u, 804u, 900u, 901u, 902u, 903u, 800u, 801u, 802u, 803u};
  (void)runner.ingest_prompt(prompt_b.data(), prompt_b.size(), /*is_code_or_tool=*/false);
  const uint32_t* const ring_ptr_b = runner.lookup_proposer().ring_data();
  ASSERT_EQ(ring_ptr_b, spare_ring_a);
  MtpParkedState slot_b{};
  runner.park_host_state(&slot_b);
  ASSERT_EQ(slot_b.lookup.ring_data(), ring_ptr_b);
  ASSERT_EQ(runner.lookup_proposer().total_fed(), 0ULL);

  // Unpark Slot A -> EXACT original ring & table pointers come back with ZERO reallocation/copy!
  runner.unpark_host_state(slot_a);
  ASSERT_EQ(runner.lookup_proposer().ring_data(), ring_ptr_a);
  ASSERT_EQ(runner.lookup_proposer().tables_data(), tables_ptr_a);
  ASSERT_EQ(runner.lookup_proposer().total_fed(), prompt_a.size());
  ASSERT_TRUE(runner.last_prompt_is_code_or_tool());

  // Re-park Slot A and unpark Slot B -> steady-state pointer stability across repeated cycles.
  runner.park_host_state(&slot_a);
  ASSERT_EQ(slot_a.lookup.ring_data(), ring_ptr_a);
  ASSERT_EQ(runner.lookup_proposer().total_fed(), 0ULL);
  runner.unpark_host_state(slot_b);
  ASSERT_EQ(runner.lookup_proposer().ring_data(), ring_ptr_b);
  ASSERT_TRUE(!runner.last_prompt_is_code_or_tool());

  // Edge case: unpark A, then unpark B without parking A, then park B ->
  // slot_b received A's dirty buffer during the second unpark, so parking B MUST clear
  // the dirty buffer swapped back into runner so a fresh slot NEVER sees Slot A's tokens!
  runner.park_host_state(&slot_b);
  runner.unpark_host_state(slot_a);
  runner.unpark_host_state(slot_b);  // slot_b.lookup temporarily receives A's dirty buffer
  runner.park_host_state(&slot_b);   // swaps A's dirty buffer back to runner and MUST clear it!
  ASSERT_EQ(runner.lookup_proposer().total_fed(), 0ULL);
  ASSERT_TRUE(!runner.lookup_proposer().has_indexed_data());
  ASSERT_EQ(slot_b.lookup.total_fed(), prompt_b.size());
  ASSERT_EQ(runner.lookup_proposer().shadow_piece_table(), &pieces);
}

ARCJET_TEST(s4_park_copy_batch_plan_fuses_normalize_and_partial_res_hc) {
  // 1. Parity 0 (normal): 1 submission batches recurrent_arena + h_backbone + partial_res_hc.
  const auto p0 = plan_park_copy_batch(
      /*has_lazy_pending=*/false, /*shadow_parity_odd=*/false, /*num_deltanet_layers=*/30u,
      /*h_backbone_bytes=*/32768u, /*partial_res_hc_bytes=*/16777216u);
  ASSERT_EQ(p0.num_submissions, 1u);
  ASSERT_TRUE(!p0.needs_lazy_flush);
  ASSERT_TRUE(!p0.direct_from_shadow);
  ASSERT_TRUE(p0.includes_h_backbone);
  ASSERT_TRUE(p0.includes_partial_res_hc);
  ASSERT_EQ(p0.num_copy_ops, 3u);

  // 2. Parity 1 (tape mode) + pending lazy flush: STILL 1 single submission, copying S directly
  //    from ssm_shadow into parked->dev (eliminating the 120 MiB double-copy through state arena!).
  const auto p1 = plan_park_copy_batch(
      /*has_lazy_pending=*/true, /*shadow_parity_odd=*/true, /*num_deltanet_layers=*/30u,
      /*h_backbone_bytes=*/32768u, /*partial_res_hc_bytes=*/0u);
  ASSERT_EQ(p1.num_submissions, 1u);
  ASSERT_TRUE(p1.needs_lazy_flush);
  ASSERT_TRUE(p1.direct_from_shadow);
  ASSERT_TRUE(p1.includes_h_backbone);
  ASSERT_TRUE(!p1.includes_partial_res_hc);
  // 30 S shadows + 30 dn conv + 1 engram conv + 1 h_backbone = 62 concurrent copy ops in 1 CL.
  ASSERT_EQ(p1.num_copy_ops, 62u);

  // 3. Unpark batches recurrent_arena + h_backbone + optional partial_res_hc into 1 submission.
  const auto u0 = plan_unpark_copy_batch(/*h_backbone_bytes=*/32768u,
                                         /*partial_res_hc_bytes=*/16777216u);
  ASSERT_EQ(u0.num_submissions, 1u);
  ASSERT_EQ(u0.num_copy_ops, 3u);
  ASSERT_TRUE(u0.includes_h_backbone);
  ASSERT_TRUE(u0.includes_partial_res_hc);
}

ARCJET_TEST(s4_ingest_prompt_classification_wiring_and_vision_fencing) {
  constexpr uint32_t kToolCallOpen = 248058u;
  constexpr uint32_t kToolResponseOpen = 248066u;
  constexpr uint32_t kImagePad = 248056u;
  constexpr uint32_t kVideoPad = 248057u;

  // 1. Pure token-ID classification (no piece table): tool tags -> true, plain chat -> false.
  const std::vector<uint32_t> plain_toks = {10u, 11u, 12u, 13u, 14u, 15u, 16u};
  ASSERT_TRUE(!classify_prompt_is_code_or_tool(plain_toks.data(), plain_toks.size(), nullptr));

  const std::vector<uint32_t> tool_toks = {10u, 11u, kToolCallOpen, 12u, 13u};
  ASSERT_TRUE(classify_prompt_is_code_or_tool(tool_toks.data(), tool_toks.size(), nullptr));

  const std::vector<uint32_t> tool_resp_toks = {10u, kToolResponseOpen, 12u};
  ASSERT_TRUE(classify_prompt_is_code_or_tool(tool_resp_toks.data(), tool_resp_toks.size(), nullptr));

  // Image/video placeholders surrounded by plain chat must NEVER trigger code_or_tool=true!
  std::vector<uint32_t> pic_chat = {10u, 11u, 12u};
  for (int i = 0; i < 32; ++i) pic_chat.push_back(kImagePad);
  for (int i = 0; i < 8; ++i) pic_chat.push_back(kVideoPad);
  pic_chat.push_back(13u);
  pic_chat.push_back(14u);
  ASSERT_TRUE(!classify_prompt_is_code_or_tool(pic_chat.data(), pic_chat.size(), nullptr));

  // 2. Piece-table classification detects code fences, diffs, and code syntax while keeping
  //    plain English prose false.
  std::vector<std::string> vocab(248070u);
  vocab[10u] = "What";
  vocab[11u] = " is";
  vocab[12u] = " the";
  vocab[13u] = " capital";
  vocab[14u] = " of";
  vocab[15u] = " France";
  vocab[16u] = "?";
  vocab[20u] = "```";
  vocab[21u] = "cpp\n";
  vocab[22u] = "int main() { return 0; }\n";
  vocab[30u] = "diff --git a/foo.cc b/foo.cc\n";
  vocab[kImagePad] = "<|image_pad|>";
  vocab[kVideoPad] = "<|video_pad|>";

  ASSERT_TRUE(!classify_prompt_is_code_or_tool(plain_toks.data(), plain_toks.size(), &vocab));
  ASSERT_TRUE(!classify_prompt_is_code_or_tool(pic_chat.data(), pic_chat.size(), &vocab));

  const std::vector<uint32_t> fenced_code = {10u, 20u, 21u, 22u, 20u};
  ASSERT_TRUE(classify_prompt_is_code_or_tool(fenced_code.data(), fenced_code.size(), &vocab));

  const std::vector<uint32_t> diff_prompt = {10u, 30u, 22u};
  ASSERT_TRUE(classify_prompt_is_code_or_tool(diff_prompt.data(), diff_prompt.size(), &vocab));

  // 3. Qwen4Runner::ingest_prompt_tokens wires ingest_prompt() cleanly, updates
  //    last_prompt_is_code_or_tool(), activates AgSpec shadows on code/tool prompts, and fences
  //    248056/248057 media placeholders so shadows never contain or bridge across placeholders!
  std::vector<std::string> char_vocab(248070u);
  constexpr uint32_t kCharBase = 1000u;
  for (uint32_t c = 1u; c < 128u; ++c) {
    char_vocab[kCharBase + c] = std::string(1u, static_cast<char>(c));
  }
  char_vocab[kImagePad] = "<|image_pad|>";
  char_vocab[kVideoPad] = "<|video_pad|>";
  auto char_encode = [](std::string_view text, std::vector<uint32_t>* out) -> bool {
    for (unsigned char c : text) out->push_back(kCharBase + static_cast<uint32_t>(c));
    return !text.empty();
  };
  auto to_toks = [](std::string_view s) {
    std::vector<uint32_t> v;
    for (unsigned char c : s) v.push_back(kCharBase + static_cast<uint32_t>(c));
    return v;
  };

  Qwen4Runner runner;
  MtpConfig mcfg{};
  mcfg.enabled = true;
  mcfg.prompt_lookup = true;
  runner.set_mtp_config(mcfg);
  runner.set_shadow_piece_table(&char_vocab, char_encode);

  // Plain chat prompt -> last_prompt_is_code_or_tool() MUST switch from default true -> false,
  // and zero AgSpec shadow spans are synthesized!
  const std::vector<uint32_t> chat_prompt = to_toks("Hello there, explain gravity briefly.");
  const PromptIngestStats st_chat =
      runner.ingest_prompt_tokens(chat_prompt.data(), chat_prompt.size());
  ASSERT_TRUE(!runner.last_prompt_is_code_or_tool());
  ASSERT_EQ(st_chat.tokens_indexed, chat_prompt.size());
  ASSERT_EQ(st_chat.shadow_spans, 0ULL);

  // Code prompt containing image/video placeholders -> classified true, AgSpec shadows activate
  // on the code chunks around the placeholders, and NO placeholder ever appears in shadow drafts!
  std::vector<uint32_t> pic_code = to_toks("```cpp\nint alpha = beta_end;\n");
  for (int i = 0; i < 16; ++i) pic_code.push_back(kImagePad);
  for (int i = 0; i < 4; ++i) pic_code.push_back(kVideoPad);
  const std::vector<uint32_t> after = to_toks("int gamma = delta();\n```\n");
  pic_code.insert(pic_code.end(), after.begin(), after.end());

  const PromptIngestStats st_code =
      runner.ingest_prompt_tokens(pic_code.data(), pic_code.size());
  ASSERT_TRUE(runner.last_prompt_is_code_or_tool());
  ASSERT_TRUE(st_code.shadow_spans >= 8ULL);  // 2 fenced code chunks x 4 AgSpec shadow projections!
  ASSERT_TRUE(st_code.shadow_tokens > 0ULL);

  // Querying "+int gamma" hits the post-image AgSpec '+' diff shadow and returns " = delta();\n",
  // while querying the unique boundary immediately before the image ("_end;\n") NEVER bridges
  // across `<|image_pad|>` / `<|video_pad|>` into placeholders or "int gamma"!
  PromptLookupProposer proposer_copy = runner.lookup_proposer();
  const std::vector<uint32_t> q_diff = to_toks("+int gamma");
  uint32_t out_toks[32] = {};
  uint32_t match_len = 0u;
  const uint32_t got = proposer_copy.propose(q_diff.data(), q_diff.size(), out_toks, &match_len, 16u);
  ASSERT_TRUE(got >= 4u);
  for (uint32_t i = 0u; i < got; ++i) {
    ASSERT_TRUE(out_toks[i] != kImagePad && out_toks[i] != kVideoPad);
  }
  const std::vector<uint32_t> q_bridge = to_toks("beta_end;\n");
  uint32_t bridge_out[32] = {};
  const uint32_t got_bridge =
      proposer_copy.propose(q_bridge.data(), q_bridge.size(), bridge_out, &match_len, 16u);
  // Must NOT bridge across the image placeholder into "<|image_pad|>" or "int gamma"!
  ASSERT_EQ(got_bridge, 0u);

  // 4. Embedded vocab JSON parser handles both HuggingFace `tokenizer_json` and GGUF
  //    `tokenizer_tokens` layouts cleanly and rejects invalid inputs safely.
  {
    const std::string hf_json =
        R"({"tokenizer_json":{"model":{"vocab":{"hello":0,"Ġworld":1,"Ċ":2,"```":3}},"added_tokens":[{"id":248058,"content":"<tool_call>"}]}})";
    auto vr = parse_embedded_vocab_json(hf_json);
    ASSERT_TRUE(vr.ok());
    ASSERT_TRUE(vr.value() != nullptr);
    ASSERT_EQ(vr.value()->id_to_piece[0], std::string("hello"));
    ASSERT_EQ(vr.value()->id_to_piece[1], std::string(" world"));
    ASSERT_EQ(vr.value()->id_to_piece[2], std::string("\n"));
    ASSERT_EQ(vr.value()->id_to_piece[3], std::string("```"));
    ASSERT_EQ(vr.value()->id_to_piece[248058u], std::string("<tool_call>"));
    std::vector<uint32_t> encoded;
    ASSERT_TRUE(vr.value()->encode("hello world\n", &encoded));
    ASSERT_EQ(encoded.size(), size_t(3));
    ASSERT_EQ(encoded[0], 0u);
    ASSERT_EQ(encoded[1], 1u);
    ASSERT_EQ(encoded[2], 2u);
  }
  {
    const std::string gguf_json =
        R"({"tokenizer_tokens":["foo","Ġbar","Ċ","int"]})";
    auto vr = parse_embedded_vocab_json(gguf_json);
    ASSERT_TRUE(vr.ok());
    ASSERT_EQ(vr.value()->id_to_piece.size(), size_t(4));
    ASSERT_EQ(vr.value()->id_to_piece[1], std::string(" bar"));
  }
}

ARCJET_TEST(s4_fast_batch_spec_env_plan_routing_and_signature_isolation) {
  // 1. ARCJET_FAST_BATCH_SPEC kill-switch parser (default ON = true; 0/false/off = legacy).
  ASSERT_TRUE(resolve_fast_batch_spec_env(nullptr, true));
  ASSERT_TRUE(resolve_fast_batch_spec_env("", true));
  ASSERT_TRUE(resolve_fast_batch_spec_env("1", false));
  ASSERT_TRUE(resolve_fast_batch_spec_env("true", false));
  ASSERT_TRUE(resolve_fast_batch_spec_env("ON", false));
  ASSERT_TRUE(!resolve_fast_batch_spec_env("0", true));
  ASSERT_TRUE(!resolve_fast_batch_spec_env("false", true));
  ASSERT_TRUE(!resolve_fast_batch_spec_env("OFF", true));
  ASSERT_TRUE(resolve_fast_batch_spec_env("invalid_val", true));

  // 2. Kill switch OFF (`ARCJET_FAST_BATCH_SPEC=0`) reverts cleanly to legacy path.
  const auto p_legacy = plan_fast_batch_spec(
      /*fast_enabled=*/false, /*N_tot=*/12u, /*hidden_size=*/2048u, /*all_greedy=*/true,
      /*all_screened_sampled_ok=*/true, /*use_stochastic_draft=*/false,
      xe::gemv::TwoLevelHeadBackend::GpuXe);
  ASSERT_TRUE(!p_legacy.fast_enabled);
  ASSERT_TRUE(!p_legacy.use_fast_linear);
  ASSERT_TRUE(!p_legacy.use_fused_hc_norm);
  ASSERT_TRUE(!p_legacy.eliminate_redundant_dn_copies);
  ASSERT_EQ(p_legacy.head_mode, Qwen4MtpRunner::BatchedHeadMode::kFullUnscreened);
  ASSERT_EQ(p_legacy.head_k2, 0u);

  // 3. Fast ON + 2LVL=gpu + greedy (M=4..12, N_tot <= 16): full fast path!
  const auto p_gpu_g = plan_fast_batch_spec(
      true, 16u, 2048u, /*all_greedy=*/true, /*all_screened_sampled_ok=*/true, false,
      xe::gemv::TwoLevelHeadBackend::GpuXe);
  ASSERT_TRUE(p_gpu_g.fast_enabled);
  ASSERT_TRUE(p_gpu_g.use_fast_linear);
  ASSERT_TRUE(p_gpu_g.use_fused_hc_norm);
  ASSERT_TRUE(p_gpu_g.eliminate_redundant_dn_copies);
  ASSERT_EQ(p_gpu_g.head_mode, Qwen4MtpRunner::BatchedHeadMode::kGpuTwoLevelGreedy);
  ASSERT_EQ(p_gpu_g.head_k2, xe::gemv::kTwoLevelDefaultK2Greedy);
  ASSERT_TRUE(p_gpu_g.signature_bits() != p_legacy.signature_bits());

  // 4. Fast ON + 2LVL=gpu + bounded sampled (top_k <= 128, min_p == 0): 2LVL=gpu K2=128!
  const auto p_gpu_s = plan_fast_batch_spec(
      true, 12u, 2048u, /*all_greedy=*/false, /*all_screened_sampled_ok=*/true, false,
      xe::gemv::TwoLevelHeadBackend::GpuXe);
  ASSERT_EQ(p_gpu_s.head_mode, Qwen4MtpRunner::BatchedHeadMode::kGpuTwoLevelSampled);
  ASSERT_EQ(p_gpu_s.head_k2, xe::gemv::kTwoLevelDefaultK2Sampled);
  ASSERT_TRUE(p_gpu_s.signature_bits() != p_gpu_g.signature_bits());

  // 5. Fast ON + unbounded sampled (`top_k == 0` or `min_p > 0`) or stochastic draft:
  //    MUST keep exact full-vocab LM head (`TV == 0.0`) while retaining fast linear + fused HC!
  const auto p_unbounded = plan_fast_batch_spec(
      true, 12u, 2048u, /*all_greedy=*/false, /*all_screened_sampled_ok=*/false, false,
      xe::gemv::TwoLevelHeadBackend::GpuXe);
  ASSERT_TRUE(p_unbounded.use_fast_linear);
  ASSERT_TRUE(p_unbounded.use_fused_hc_norm);
  ASSERT_EQ(p_unbounded.head_mode, Qwen4MtpRunner::BatchedHeadMode::kFullUnscreened);
  ASSERT_TRUE(p_unbounded.signature_bits() != p_gpu_s.signature_bits());

  const auto p_stoch = plan_fast_batch_spec(
      true, 12u, 2048u, /*all_greedy=*/false, /*all_screened_sampled_ok=*/true,
      /*use_stochastic_draft=*/true, xe::gemv::TwoLevelHeadBackend::GpuXe);
  ASSERT_EQ(p_stoch.head_mode, Qwen4MtpRunner::BatchedHeadMode::kFullUnscreened);

  // 6. Fast ON + 2LVL=cpu + greedy -> kCpuTwoLevelGreedy; sampled -> kFullUnscreened (GPU Philox).
  const auto p_cpu_g = plan_fast_batch_spec(
      true, 12u, 2048u, /*all_greedy=*/true, true, false,
      xe::gemv::TwoLevelHeadBackend::CpuTmac);
  ASSERT_EQ(p_cpu_g.head_mode, Qwen4MtpRunner::BatchedHeadMode::kCpuTwoLevelGreedy);
  ASSERT_EQ(p_cpu_g.head_k2, xe::gemv::kTwoLevelDefaultK2Greedy);
  const auto p_cpu_s = plan_fast_batch_spec(
      true, 12u, 2048u, /*all_greedy=*/false, true, false,
      xe::gemv::TwoLevelHeadBackend::CpuTmac);
  ASSERT_EQ(p_cpu_s.head_mode, Qwen4MtpRunner::BatchedHeadMode::kFullUnscreened);

  // 7. Fused HC+RMSNorm safety guard for D > 2048 or unaligned D.
  const auto p_big_d = plan_fast_batch_spec(
      true, 12u, 4096u, true, true, false, xe::gemv::TwoLevelHeadBackend::GpuXe);
  ASSERT_TRUE(!p_big_d.use_fused_hc_norm);
  ASSERT_TRUE(p_big_d.use_fast_linear);
}

ARCJET_TEST(s4_embedded_vocab_trie_parity_speed_and_surrogates) {
  // 1. Greedy longest-match trie parity vs brute-force oracle, lowest-ID tie break, rollback on
  //    unmatchable byte, and exclusion of vision media placeholder IDs (248056 / 248057).
  {
    auto tbl = std::make_shared<EmbeddedVocabTable>();
    tbl->id_to_piece.resize(248060u);
    tbl->id_to_piece[1u] = "a";
    tbl->id_to_piece[2u] = "ab";
    tbl->id_to_piece[3u] = "abc";
    tbl->id_to_piece[4u] = "abcd";
    tbl->id_to_piece[5u] = "b";
    tbl->id_to_piece[6u] = "cd";
    tbl->id_to_piece[99u] = "ab";  // duplicate piece with higher ID -> must keep lowest ID (2)
    tbl->id_to_piece[248056u] = "<|image_pad|>";
    tbl->id_to_piece[248057u] = "<|video_pad|>";
    tbl->build_trie();

    std::vector<uint32_t> out;
    ASSERT_TRUE(tbl->encode("abcdabcbcd", &out));
    // Expected greedy longest-match: "abcd"(4), "abc"(3), "b"(5), "cd"(6)
    ASSERT_EQ(out.size(), size_t(4));
    ASSERT_EQ(out[0], 4u);
    ASSERT_EQ(out[1], 3u);
    ASSERT_EQ(out[2], 5u);
    ASSERT_EQ(out[3], 6u);

    // Duplicate piece keeps lowest ID.
    out.clear();
    ASSERT_TRUE(tbl->encode("ab", &out));
    ASSERT_EQ(out.size(), size_t(1));
    ASSERT_EQ(out[0], 2u);

    // Unmatchable byte rolls back `out` cleanly to its prior size.
    out = {777u};
    ASSERT_TRUE(!tbl->encode("abz", &out));
    ASSERT_EQ(out.size(), size_t(1));
    ASSERT_EQ(out[0], 777u);

    // Vision media placeholder tokens are excluded from the trie.
    out.clear();
    ASSERT_TRUE(!tbl->encode("<|image_pad|>", &out));
    ASSERT_TRUE(!tbl->encode("<|video_pad|>", &out));
  }

  // 2. [NIT-2] Lone UTF-16 high-surrogate escape preserves following `\u0041`, while valid
  //    surrogate pairs decode to exact 4-byte UTF-8.
  {
    const std::string json =
        R"({"tokenizer_tokens":["\uD800\u0041","\uD83D\uDE00","ok"]})";
    auto vr = parse_embedded_vocab_json(json);
    ASSERT_TRUE(vr.ok());
    ASSERT_EQ(vr.value()->id_to_piece.size(), size_t(3));
    // Must end with 'A' (the \u0041 was NOT swallowed after the lone high surrogate).
    ASSERT_TRUE(!vr.value()->id_to_piece[0].empty());
    ASSERT_EQ(vr.value()->id_to_piece[0].back(), 'A');
    // Valid surrogate pair U+1F600 == UTF-8 F0 9F 98 80.
    const std::string expected_emoji("\xF0\x9F\x98\x80", 4);
    ASSERT_EQ(vr.value()->id_to_piece[1], expected_emoji);
    ASSERT_EQ(vr.value()->id_to_piece[2], std::string("ok"));
  }

  // 3. [MAJ-1] Flat contiguous byte-trie throughput & memory bound on a large realistic vocab
  //    containing 64–128 byte long tokens (which previously caused ~124 failed hash probes/tok):
  //    32,768-token encoding MUST finish well under 50 ms!
  {
    auto tbl = std::make_shared<EmbeddedVocabTable>();
    tbl->id_to_piece.reserve(65536u);
    // 256 single-byte fallback pieces (ids 0..255).
    for (uint32_t b = 0u; b < 256u; ++b) {
      tbl->id_to_piece.emplace_back(1u, static_cast<char>(b));
    }
    // Realistic code subwords (avg ~5 bytes) + 128-byte long tokens.
    const char* kWords[] = {
        "int ",     "const ",   "return ",  "uint32_t ", "size_t ",  "for (",
        "if (",     "else ",    "struct ",  "auto ",     "void ",    "std::",
        "vector<",  "float ",   "double ",  "nullptr",   "result",   "buffer",
        "offset",   "length",   "stride",   "kernel",    "shadow",   "prompt",
        "tokens",   "verify",   "draft_",   "batch_",    " -> ",     " == ",
        " != ",     " += ",     "++i",      ";\n",       " {\n",     "}\n",
        "  // ",    "alpha",    "beta_",    "gamma_",    "delta_",   "value",
    };
    for (const char* w : kWords) {
      tbl->id_to_piece.emplace_back(w);
    }
    // Add 32,000 synthetic multi-byte vocab pieces including 64-128 byte entries to stress fanout
    // and ensure global max piece length >= 128 bytes.
    for (uint32_t i = 0u; i < 32000u; ++i) {
      std::string p = "tok_" + std::to_string(i);
      if ((i & 511u) == 0u) {
        p.append(120u, 'x');  // 128+ byte token!
      }
      tbl->id_to_piece.push_back(std::move(p));
    }
    tbl->build_trie();
    ASSERT_TRUE(tbl->trie_bytes() < 25ULL * 1024ULL * 1024ULL);

    // Build a 32,768-token text payload (~170 KiB) from realistic code pieces.
    std::string payload;
    payload.reserve(200000u);
    const size_t n_words = sizeof(kWords) / sizeof(kWords[0]);
    for (uint32_t t = 0u; t < 32768u; ++t) {
      payload.append(kWords[t % n_words]);
    }

    std::vector<uint32_t> encoded;
    encoded.reserve(40000u);
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = tbl->encode(payload, &encoded);
    const auto t1 = std::chrono::steady_clock::now();
    const double encode_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("  [s4-trie] vocab=%zu trie_mib=%.2f payload_bytes=%zu tokens=%zu encode_ms=%.2f\n",
                tbl->id_to_piece.size(),
                static_cast<double>(tbl->trie_bytes()) / (1024.0 * 1024.0), payload.size(),
                encoded.size(), encode_ms);
    ASSERT_TRUE(ok);
    ASSERT_TRUE(encoded.size() >= 32768u);

    // Verify exact round-trip decode equality!
    std::string decoded;
    decoded.reserve(payload.size());
    for (uint32_t id : encoded) {
      decoded.append(tbl->id_to_piece[id]);
    }
    ASSERT_EQ(decoded, payload);
    ASSERT_TRUE(encode_ms < 50.0);
  }
}

ARCJET_TEST(s4_shadow_isolation_across_prompt_truncation_slot_end_and_tail_cap) {
  std::vector<std::string> char_vocab(1200u);
  constexpr uint32_t kCharBase = 1000u;
  for (uint32_t c = 1u; c < 128u; ++c) {
    char_vocab[kCharBase + c] = std::string(1u, static_cast<char>(c));
  }
  auto char_encode = [](std::string_view text, std::vector<uint32_t>* out) -> bool {
    for (unsigned char c : text) out->push_back(kCharBase + static_cast<uint32_t>(c));
    return !text.empty();
  };
  auto to_toks = [](std::string_view s) {
    std::vector<uint32_t> v;
    v.reserve(s.size());
    for (unsigned char c : s) v.push_back(kCharBase + static_cast<uint32_t>(c));
    return v;
  };

  // 1. [MIN-1] Diverged shared-prefix prompt clears stale AgSpec shadows in `truncate_index_from`.
  {
    PromptLookupConfig lcfg{};
    lcfg.enabled = true;
    lcfg.agspec_shadow = true;
    PromptLookupProposer p(lcfg);
    p.set_shadow_piece_table(&char_vocab, char_encode);

    const std::vector<uint32_t> prompt_a =
        to_toks("```cpp\nshared_hdr_fn();\nsecret_branch_a = 42;\n```\n");
    const auto st_a = p.ingest_prompt_prefix_delta(prompt_a.data(), prompt_a.size(), true);
    ASSERT_TRUE(st_a.shadow_spans >= 4u);

    // Confirm shadow-only 4-grams ("+sha" and "+sec", absent from raw ring) hit before divergence.
    uint32_t out[32] = {};
    uint32_t mlen = 0u;
    const std::vector<uint32_t> q_shared_shadow = to_toks("+sha");
    const std::vector<uint32_t> q_a = to_toks("+sec");
    ASSERT_TRUE(p.propose(q_shared_shadow.data(), q_shared_shadow.size(), out, &mlen, 16u) >= 4u);
    ASSERT_TRUE(p.propose(q_a.data(), q_a.size(), out, &mlen, 16u) >= 4u);

    // Diverge at shared prefix into branch B -> stale shadows from branch A (and pre-divergence
    // prompt) MUST be cleared in `truncate_index_from`, while branch B's new shadows activate!
    const std::vector<uint32_t> prompt_b =
        to_toks("```cpp\nshared_hdr_fn();\nclean_branch_b = 99;\n```\n");
    const auto st_b = p.ingest_prompt_prefix_delta(prompt_b.data(), prompt_b.size(), true);
    ASSERT_TRUE(st_b.rewound);
    ASSERT_EQ(p.propose(q_a.data(), q_a.size(), out, &mlen, 16u), 0u);
    ASSERT_EQ(p.propose(q_shared_shadow.data(), q_shared_shadow.size(), out, &mlen, 16u), 0u);
    const std::vector<uint32_t> q_b = to_toks("+cle");
    ASSERT_TRUE(p.propose(q_b.data(), q_b.size(), out, &mlen, 16u) >= 4u);
  }

  // 2. [MIN-1] `Qwen4Runner::end_bound_sequence()` clears live lookup + AgSpec shadow index so
  //    non-parked requests never inherit stale shadows from a completed conversation.
  {
    Qwen4Runner runner;
    MtpConfig mcfg{};
    mcfg.enabled = true;
    mcfg.prompt_lookup = true;
    runner.set_mtp_config(mcfg);
    runner.set_shadow_piece_table(&char_vocab, char_encode);

    const std::vector<uint32_t> prompt_a =
        to_toks("```cpp\nprior_slot_secret = 12345;\n```\n");
    const auto st = runner.ingest_prompt_tokens(prompt_a.data(), prompt_a.size());
    ASSERT_TRUE(st.shadow_spans >= 4u);
    ASSERT_TRUE(runner.lookup_proposer().has_indexed_data());

    runner.end_bound_sequence();
    ASSERT_EQ(runner.lookup_proposer().total_fed(), 0ULL);
    ASSERT_TRUE(!runner.lookup_proposer().has_indexed_data());
    PromptLookupProposer probe = runner.lookup_proposer();
    const std::vector<uint32_t> q_secret = to_toks("+pri");
    uint32_t out[32] = {};
    uint32_t mlen = 0u;
    ASSERT_EQ(probe.propose(q_secret.data(), q_secret.size(), out, &mlen, 16u), 0u);
  }

  // 3. [MAJ-1b] Oversized cold prompt (> 256 KiB decoded bytes) caps synchronous
  //    `ingest_shadow_delta` to the tail <= 256 KiB so cold 200K-500K prefill_begin stays O(1)!
  {
    // Use 8-byte pieces so 40,000 tokens = 320 KiB (> 256 KiB kMaxRawShadowBytes).
    std::vector<std::string> big_vocab(2000u);
    for (uint32_t c = 1u; c < 128u; ++c) {
      big_vocab[1000u + c] = std::string(1u, static_cast<char>(c));
    }
    big_vocab[1500u] = "filler;\n";  // 8 bytes
    auto big_encode = [](std::string_view text, std::vector<uint32_t>* out) -> bool {
      for (unsigned char c : text) out->push_back(1000u + static_cast<uint32_t>(c));
      return !text.empty();
    };

    PromptLookupConfig lcfg{};
    lcfg.enabled = true;
    lcfg.agspec_shadow = true;
    PromptLookupProposer p(lcfg);
    p.set_shadow_piece_table(&big_vocab, big_encode);

    std::vector<uint32_t> huge_prompt = to_toks("```cpp\nhead_ancient_fn = 1;\n");
    huge_prompt.insert(huge_prompt.end(), 40000u, 1500u);  // +320 KiB filler
    const std::vector<uint32_t> tail = to_toks("tail_recent_fn = 2;\n```\n");
    huge_prompt.insert(huge_prompt.end(), tail.begin(), tail.end());

    const auto st = p.ingest_prompt_prefix_delta(huge_prompt.data(), huge_prompt.size(), true);
    // Strictly 1 capped tail chunk (<= 256 KiB) x 4 AgSpec projections = 4 shadow spans!
    ASSERT_EQ(st.shadow_spans, 4ULL);

    // Shadow-only 4-grams ("+tai" / "+hea", absent from raw ring) verify only the tail <= 256 KiB
    // entered the synchronous AgSpec shadow table!
    uint32_t out[32] = {};
    uint32_t mlen = 0u;
    const std::vector<uint32_t> q_tail = to_toks("+tai");
    ASSERT_TRUE(p.propose(q_tail.data(), q_tail.size(), out, &mlen, 16u) >= 4u);
    const std::vector<uint32_t> q_head = to_toks("+hea");
    ASSERT_EQ(p.propose(q_head.data(), q_head.size(), out, &mlen, 16u), 0u);
  }
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
