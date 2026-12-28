#include "test_harness.h"

#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <new>
#include <numeric>
#include <string>
#include <string_view>
#include <vector>

#include "dflash2_gpu.h"
#include "dflash2_reference.h"
#include "dflash2_seam.h"
#include "prompt_lookup.h"
#include "v19_batch_policy.h"
#include "xe_dflash2_dispatch.h"

namespace {

std::atomic<bool> g_track_allocs{false};
std::atomic<uint64_t> g_alloc_count{0ULL};

struct ScopedAllocCounter {
  ScopedAllocCounter() {
    g_alloc_count.store(0ULL, std::memory_order_relaxed);
    g_track_allocs.store(true, std::memory_order_release);
  }
  ~ScopedAllocCounter() { g_track_allocs.store(false, std::memory_order_release); }
  uint64_t count() const noexcept { return g_alloc_count.load(std::memory_order_acquire); }
};

}  // namespace

#if defined(__GNUC__) && !defined(__clang__)
#define ARCJET_V19_TEST_NOINLINE __attribute__((noinline))
#else
#define ARCJET_V19_TEST_NOINLINE
#endif

ARCJET_V19_TEST_NOINLINE void* operator new(std::size_t n) {
  if (g_track_allocs.load(std::memory_order_relaxed)) {
    g_alloc_count.fetch_add(1ULL, std::memory_order_relaxed);
  }
  void* p = std::malloc(n == 0 ? 1 : n);
  if (!p) throw std::bad_alloc();
  return p;
}
ARCJET_V19_TEST_NOINLINE void operator delete(void* p) noexcept { std::free(p); }
ARCJET_V19_TEST_NOINLINE void operator delete(void* p, std::size_t) noexcept { std::free(p); }
ARCJET_V19_TEST_NOINLINE void* operator new[](std::size_t n) { return ::operator new(n); }
ARCJET_V19_TEST_NOINLINE void operator delete[](void* p) noexcept { std::free(p); }
ARCJET_V19_TEST_NOINLINE void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

namespace {

using namespace arcjet::models::qwen4::v19;

const void* fake_dev(uintptr_t addr) noexcept {
  return reinterpret_cast<const void*>(addr);
}

// ============================================================================
// Slice 1: CanonicalBatchedKey + ABA Generation Safety + 8-way BatchedGraphLruPolicy
// ============================================================================

ARCJET_TEST(v19_canonical_batched_key_permutation_invariance_and_aba_gen) {
  BatchedRowKeyInput a{64u, fake_dev(0x1000), 10ULL, fake_dev(0x1100), 0u, 1u};
  BatchedRowKeyInput b{128u, fake_dev(0x2000), 20ULL, fake_dev(0x2100), 1u, 0u};
  BatchedRowKeyInput c{256u, fake_dev(0x3000), 30ULL, fake_dev(0x3100), 1u, 1u};

  const std::array<BatchedRowKeyInput, 3> order1 = {a, b, c};
  const std::array<BatchedRowKeyInput, 3> order2 = {c, a, b};
  const std::array<BatchedRowKeyInput, 3> order3 = {b, c, a};

  const CanonicalBatchMap m1 = canonicalize_batch_rows(order1.data(), 3u);
  const CanonicalBatchMap m2 = canonicalize_batch_rows(order2.data(), 3u);
  const CanonicalBatchMap m3 = canonicalize_batch_rows(order3.data(), 3u);

  ASSERT_TRUE(m1.valid);
  ASSERT_TRUE(m2.valid);
  ASSERT_TRUE(m3.valid);
  ASSERT_TRUE(m1.key == m2.key);
  ASSERT_TRUE(m2.key == m3.key);

  // Verify permutation maps invert cleanly for order2 = {c, a, b} -> canonical {a, b, c}.
  ASSERT_EQ(m2.canon_to_orig[0], 1u);  // a was at index 1
  ASSERT_EQ(m2.canon_to_orig[1], 2u);  // b was at index 2
  ASSERT_EQ(m2.canon_to_orig[2], 0u);  // c was at index 0
  for (uint32_t i = 0u; i < 3u; ++i) {
    ASSERT_EQ(m2.canon_to_orig[m2.orig_to_canon[i]], i);
    ASSERT_EQ(m2.orig_to_canon[m2.canon_to_orig[i]], i);
  }

  // Full M = 12 permutation invariance (forward vs shuffled).
  std::array<BatchedRowKeyInput, kV19MaxBatchRows> full12{};
  std::array<BatchedRowKeyInput, kV19MaxBatchRows> rev12{};
  for (uint32_t i = 0u; i < kV19MaxBatchRows; ++i) {
    full12[i] = BatchedRowKeyInput{
        (i + 1u) * 64u,
        fake_dev(0x10000u + static_cast<uintptr_t>(i) * 0x1000u),
        100ULL + i,
        fake_dev(0x90000u + static_cast<uintptr_t>(i) * 0x1000u),
        static_cast<uint8_t>(i & 1u),
        static_cast<uint8_t>((i >> 1) & 1u),
    };
    rev12[kV19MaxBatchRows - 1u - i] = full12[i];
  }
  const CanonicalBatchMap mf = canonicalize_batch_rows(full12.data(), kV19MaxBatchRows);
  const CanonicalBatchMap mr = canonicalize_batch_rows(rev12.data(), kV19MaxBatchRows);
  ASSERT_TRUE(mf.valid);
  ASSERT_TRUE(mr.valid);
  ASSERT_TRUE(mf.key == mr.key);
  for (uint32_t i = 0u; i < kV19MaxBatchRows; ++i) {
    ASSERT_EQ(mr.canon_to_orig[i], kV19MaxBatchRows - 1u - i);
    ASSERT_EQ(mr.orig_to_canon[i], kV19MaxBatchRows - 1u - i);
  }

  // ABA VA reuse protection: identical rec_ptr with different rec_gen MUST NOT match!
  BatchedRowKeyInput b_reused = b;
  b_reused.rec_gen = 21ULL;  // recycled VA 0x2000 with bumped monotonic generation
  const std::array<BatchedRowKeyInput, 3> order_aba = {a, b_reused, c};
  const CanonicalBatchMap m_aba = canonicalize_batch_rows(order_aba.data(), 3u);
  ASSERT_TRUE(m_aba.valid);
  ASSERT_TRUE(m1.key != m_aba.key);

  // Dispatch flags & head_k2 changes MUST invalidate equality.
  const CanonicalBatchMap m_k2_64 = canonicalize_batch_rows(order1.data(), 3u, /*flags=*/1u, 64u);
  const CanonicalBatchMap m_k2_128 = canonicalize_batch_rows(order1.data(), 3u, /*flags=*/1u, 128u);
  ASSERT_TRUE(m_k2_64.key != m_k2_128.key);

  // references_dev checks active rec and h_backbone pointers, ignores nullptr and unrelated devs.
  ASSERT_TRUE(m1.key.references_dev(fake_dev(0x2000)));
  ASSERT_TRUE(m1.key.references_dev(fake_dev(0x3100)));
  ASSERT_TRUE(!m1.key.references_dev(fake_dev(0x9999)));
  ASSERT_TRUE(!m1.key.references_dev(nullptr));

  // Invalid inputs rejected cleanly.
  ASSERT_TRUE(!canonicalize_batch_rows(nullptr, 2u).valid);
  ASSERT_TRUE(!canonicalize_batch_rows(order1.data(), 0u).valid);
  ASSERT_TRUE(!canonicalize_batch_rows(full12.data(), kV19MaxBatchRows + 1u).valid);
}

ARCJET_TEST(v19_batched_graph_lru_hit_miss_evict_and_dev_invalidation) {
  BatchedGraphLruPolicy lru;
  ASSERT_EQ(lru.capacity(), BatchedGraphLruPolicy::kCapacity);
  ASSERT_EQ(lru.live_count(), 0u);

  auto make_key = [](uint32_t tag, const void* dev_a, uint64_t gen_a, const void* dev_b,
                     uint64_t gen_b) {
    const std::array<BatchedRowKeyInput, 2> rows = {
        BatchedRowKeyInput{64u * (tag + 1u), dev_a, gen_a, nullptr, 0u, 0u},
        BatchedRowKeyInput{64u * (tag + 20u), dev_b, gen_b, nullptr, 1u, 1u},
    };
    return canonicalize_batch_rows(rows.data(), 2u).key;
  };

  ScopedAllocCounter alloc_guard;

  // Fill all 8 LRU slots -> 8 misses, 0 evictions.
  std::array<CanonicalBatchedKey, 9> keys{};
  for (uint32_t i = 0u; i < 8u; ++i) {
    keys[i] = make_key(i, fake_dev(0x1000u + i * 0x100u), 1ULL + i,
                       fake_dev(0x8000u + (i % 2u) * 0x100u), 100ULL + (i % 2u));
    const auto r = lru.lookup_or_allocate(keys[i]);
    ASSERT_TRUE(!r.hit);
    ASSERT_TRUE(!r.evicted_dirty);
    ASSERT_EQ(r.entry_idx, i);
  }
  ASSERT_EQ(lru.live_count(), 8u);
  ASSERT_EQ(lru.misses(), 8ULL);
  ASSERT_EQ(lru.hits(), 0ULL);
  ASSERT_EQ(lru.evictions(), 0ULL);

  // Touch slot 0 so slot 1 becomes the true LRU entry.
  {
    const auto h0 = lru.lookup_or_allocate(keys[0]);
    ASSERT_TRUE(h0.hit);
    ASSERT_TRUE(!h0.evicted_dirty);
    ASSERT_EQ(h0.entry_idx, 0u);
    ASSERT_EQ(lru.hits(), 1ULL);
  }

  // 9th distinct key MUST evict slot 1 (oldest untouched) with evicted_dirty == true.
  keys[8] = make_key(8u, fake_dev(0x9000u), 99ULL, fake_dev(0x8000u), 100ULL);
  {
    const auto ev = lru.lookup_or_allocate(keys[8]);
    ASSERT_TRUE(!ev.hit);
    ASSERT_TRUE(ev.evicted_dirty);
    ASSERT_EQ(ev.entry_idx, 1u);
    ASSERT_EQ(lru.evictions(), 1ULL);
  }

  // ABA generation bump on keys[0]'s dev_a MUST miss (never hit stale entry 0!).
  const CanonicalBatchedKey aba_key =
      make_key(0u, fake_dev(0x1000u), 999ULL, fake_dev(0x8000u), 100ULL);
  {
    const auto r_aba = lru.lookup_or_allocate(aba_key);
    ASSERT_TRUE(!r_aba.hit);
    ASSERT_TRUE(r_aba.evicted_dirty);
    ASSERT_EQ(r_aba.entry_idx, 2u);  // next LRU was slot 2
  }

  // invalidate_for_dev(0x8000) MUST scrub EVERY entry referencing 0x8000 (slots 0, 1, 2, 4, 6)
  // while keeping entries referencing only 0x8100 (slots 3, 5, 7) resident!
  uint32_t scrubbed[BatchedGraphLruPolicy::kCapacity] = {};
  const uint32_t n_scrub =
      lru.invalidate_for_dev(fake_dev(0x8000u), scrubbed, BatchedGraphLruPolicy::kCapacity);
  ASSERT_EQ(n_scrub, 5u);
  ASSERT_EQ(lru.dev_invalidations(), 5ULL);
  ASSERT_EQ(lru.live_count(), 3u);
  const std::array<uint32_t, 5> expected_scrub = {0u, 1u, 2u, 4u, 6u};
  for (uint32_t i = 0u; i < 5u; ++i) {
    ASSERT_EQ(scrubbed[i], expected_scrub[i]);
    ASSERT_TRUE(!lru.is_valid(expected_scrub[i]));
  }
  for (uint32_t kept : {3u, 5u, 7u}) {
    ASSERT_TRUE(lru.is_valid(kept));
    const auto h = lru.lookup_or_allocate(keys[kept]);
    ASSERT_TRUE(h.hit);
    ASSERT_EQ(h.entry_idx, kept);
  }

  // Re-inserting scrubbed key[0] now misses cleanly into freed slot 0 (evicted_dirty == false).
  {
    const auto re = lru.lookup_or_allocate(keys[0]);
    ASSERT_TRUE(!re.hit);
    ASSERT_TRUE(!re.evicted_dirty);
    ASSERT_EQ(re.entry_idx, 0u);
  }

  // mark_invalid drops a failed-recording slot cleanly without disturbing other entries.
  lru.mark_invalid(0u);
  ASSERT_TRUE(!lru.is_valid(0u));
  ASSERT_EQ(lru.live_count(), 3u);

  // invalidate_for_dev with max_out < matching MUST NOT silently clear unreturned slots (no CL
  // handle leak); draining in a loop cleanly invalidates every matching slot.
  ASSERT_EQ(lru.invalidate_for_dev(fake_dev(0x8100u), nullptr, 0u), 0u);
  ASSERT_EQ(lru.live_count(), 3u);
  ASSERT_EQ(lru.count_for_dev(fake_dev(0x8100u)), 3u);
  uint32_t small_buf[1] = {};
  std::array<uint32_t, BatchedGraphLruPolicy::kCapacity> drained{};
  uint32_t drained_n = 0u;
  while (uint32_t n = lru.invalidate_for_dev(fake_dev(0x8100u), small_buf, 1u)) {
    ASSERT_EQ(n, 1u);
    drained[drained_n++] = small_buf[0];
  }
  ASSERT_EQ(drained_n, 3u);
  ASSERT_EQ(drained[0], 3u);
  ASSERT_EQ(drained[1], 5u);
  ASSERT_EQ(drained[2], 7u);
  ASSERT_EQ(lru.live_count(), 0u);

  // invalidate_all clears all entries.
  lru.invalidate_all();
  ASSERT_EQ(lru.live_count(), 0u);
  ASSERT_EQ(alloc_guard.count(), 0ULL);
}

// ============================================================================
// Slice 1b: DualTierMoeSplitPlan (cnt <= 7 SIMT vs cnt >= 8 XMX)
// ============================================================================

ARCJET_TEST(v19_dual_tier_moe_split_plan_across_m1_to_m16) {
  ScopedAllocCounter alloc_guard;

  // Mixed M = 12 multi-agent distribution with zeros, boundary 7, boundary 8, and max 16.
  const std::array<uint32_t, 10> counts = {0u, 1u, 4u, 7u, 8u, 12u, 2u, 16u, 7u, 9u};
  const DualTierMoeSplitPlan plan =
      partition_moe_expert_tiers(static_cast<uint32_t>(counts.size()), counts.data());

  ASSERT_EQ(plan.threshold, 7u);
  ASSERT_EQ(plan.sparse_count, 5u);
  ASSERT_EQ(plan.dense_count, 4u);
  ASSERT_TRUE(plan.has_sparse());
  ASSERT_TRUE(plan.has_dense());

  const std::array<uint32_t, 5> expected_sparse = {1u, 2u, 3u, 6u, 8u};
  const std::array<uint32_t, 4> expected_dense = {4u, 5u, 7u, 9u};
  for (uint32_t i = 0u; i < 5u; ++i) ASSERT_EQ(plan.sparse_indices[i], expected_sparse[i]);
  for (uint32_t i = 0u; i < 4u; ++i) ASSERT_EQ(plan.dense_indices[i], expected_dense[i]);
  ASSERT_EQ(plan.total_sparse_tokens, 1u + 4u + 7u + 2u + 7u);
  ASSERT_EQ(plan.total_dense_tokens, 8u + 12u + 16u + 9u);

  // M = 4 (max count <= 4): strictly sparse, zero dense dispatches.
  const std::array<uint32_t, 6> m4_counts = {1u, 2u, 3u, 4u, 1u, 2u};
  const DualTierMoeSplitPlan p_m4 =
      partition_moe_expert_tiers(static_cast<uint32_t>(m4_counts.size()), m4_counts.data());
  ASSERT_EQ(p_m4.sparse_count, 6u);
  ASSERT_EQ(p_m4.dense_count, 0u);
  ASSERT_TRUE(!p_m4.has_dense());

  // M = 16 fully coalesced shared coding experts: strictly dense, zero sparse dispatches.
  const std::array<uint32_t, 8> m16_counts = {16u, 15u, 12u, 10u, 9u, 8u, 14u, 16u};
  const DualTierMoeSplitPlan p_m16 =
      partition_moe_expert_tiers(static_cast<uint32_t>(m16_counts.size()), m16_counts.data());
  ASSERT_EQ(p_m16.sparse_count, 0u);
  ASSERT_EQ(p_m16.dense_count, 8u);
  ASSERT_TRUE(!p_m16.has_sparse());
  ASSERT_EQ(p_m16.total_dense_tokens, 100u);

  // Null / empty safety.
  const DualTierMoeSplitPlan p_empty = partition_moe_expert_tiers(0u, nullptr);
  ASSERT_EQ(p_empty.sparse_count, 0u);
  ASSERT_EQ(p_empty.dense_count, 0u);
  ASSERT_EQ(alloc_guard.count(), 0ULL);
}

// ============================================================================
// Slice 1c: Dflash2PhasePolicy (<think> lock, 0-step instant snap, truncation)
// ============================================================================

ARCJET_TEST(v19_dflash2_phase_policy_think_lock_and_zero_step_snap) {
  ScopedAllocCounter alloc_guard;
  Dflash2PhasePolicy policy;

  // 1. Strict <think> lock: 100 steps inside <think> NEVER probe DFlash2 (even if structured=true).
  for (uint32_t step = 0u; step < 100u; ++step) {
    ASSERT_EQ(policy.select_regime(/*dflash2_available=*/true, /*in_think=*/true,
                                   /*structured_or_post_think=*/(step % 2u == 0u)),
              Dflash2PhasePolicy::Regime::Mtp);
  }

  // 2. 0-step instant snap the instant </think> closes (in_think=false, post_think=true).
  ASSERT_EQ(policy.select_regime(/*dflash2_available=*/true, /*in_think=*/false,
                                 /*structured_or_post_think=*/true),
            Dflash2PhasePolicy::Regime::Dflash2);

  // Productive DFlash2 step keeps it locked on DFlash2.
  policy.observe_dflash2_outcome(/*emitted_tokens=*/5u);
  ASSERT_EQ(policy.select_regime(true, false, true), Dflash2PhasePolicy::Regime::Dflash2);

  // 3. Two consecutive low-accept steps (emitted <= 2) inside SAME non-think phase enter cooldown.
  policy.observe_dflash2_outcome(2u);
  ASSERT_EQ(policy.select_regime(true, false, true), Dflash2PhasePolicy::Regime::Dflash2);
  policy.observe_dflash2_outcome(1u);
  ASSERT_EQ(policy.cooldown_remaining(), policy.config().cooldown_steps);

  for (uint32_t i = 0u; i < policy.config().cooldown_steps; ++i) {
    ASSERT_EQ(policy.select_regime(true, false, true), Dflash2PhasePolicy::Regime::Mtp);
  }
  // Cooldown expired -> automatically retries DFlash2.
  ASSERT_EQ(policy.select_regime(true, false, true), Dflash2PhasePolicy::Regime::Dflash2);

  // 4. Re-entering <think> then closing </think> clears any active cooldown for 0-step instant snap!
  policy.observe_dflash2_outcome(1u);
  policy.observe_dflash2_outcome(1u);
  ASSERT_TRUE(policy.cooldown_remaining() > 0u);
  ASSERT_EQ(policy.select_regime(true, /*in_think=*/true, true), Dflash2PhasePolicy::Regime::Mtp);
  ASSERT_EQ(policy.select_regime(true, /*in_think=*/false, true),
            Dflash2PhasePolicy::Regime::Dflash2);

  // 5. Cold non-think plain prose stays on MTP; opening <tool_call>/code fence snaps on step 0!
  policy.reset();
  for (uint32_t i = 0u; i < 20u; ++i) {
    ASSERT_EQ(policy.select_regime(true, false, false), Dflash2PhasePolicy::Regime::Mtp);
  }
  ASSERT_EQ(policy.select_regime(true, false, /*structured=*/true),
            Dflash2PhasePolicy::Regime::Dflash2);

  // Explicit phase boundary (e.g. entering <tool_call> from post-think prose during cooldown)
  // immediately clears cooldown for 0-step instant snap.
  policy.observe_dflash2_outcome(1u);
  policy.observe_dflash2_outcome(1u);
  ASSERT_TRUE(policy.cooldown_remaining() > 0u);
  policy.on_phase_boundary();
  ASSERT_EQ(policy.cooldown_remaining(), 0u);
  ASSERT_EQ(policy.select_regime(true, false, true), Dflash2PhasePolicy::Regime::Dflash2);

  // Unavailable DFlash2 always selects MTP.
  ASSERT_EQ(policy.select_regime(/*dflash2_available=*/false, false, true),
            Dflash2PhasePolicy::Regime::Mtp);

  // 6. 3-state StreamPhase API: PostThinkProse cooldown is automatically cleared on transition to
  //    CodeOrTool (e.g., <tool_call> or code fence opening mid-response)!
  policy.reset();
  ASSERT_EQ(policy.select_regime(true, Dflash2PhasePolicy::StreamPhase::Think),
            Dflash2PhasePolicy::Regime::Mtp);
  ASSERT_EQ(policy.select_regime(true, Dflash2PhasePolicy::StreamPhase::PostThinkProse),
            Dflash2PhasePolicy::Regime::Dflash2);
  policy.observe_dflash2_outcome(1u);
  policy.observe_dflash2_outcome(1u);
  ASSERT_TRUE(policy.cooldown_remaining() > 0u);
  ASSERT_EQ(policy.select_regime(true, Dflash2PhasePolicy::StreamPhase::PostThinkProse),
            Dflash2PhasePolicy::Regime::Mtp);
  // Entering CodeOrTool from PostThinkProse MUST automatically clear cooldown and snap on step 0!
  ASSERT_EQ(policy.select_regime(true, Dflash2PhasePolicy::StreamPhase::CodeOrTool),
            Dflash2PhasePolicy::Regime::Dflash2);
  ASSERT_EQ(policy.cooldown_remaining(), 0u);
  ASSERT_EQ(alloc_guard.count(), 0ULL);
}

ARCJET_TEST(v19_dflash2_confidence_truncation_cost_model) {
  ScopedAllocCounter alloc_guard;
  Dflash2PhasePolicy policy;

  // High confidence across all 7 drafts -> keeps full M = 8 (k* = 7).
  const std::array<float, 7> high_p = {0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f};
  const auto plan_high = policy.plan_truncation(high_p.data(), 7u);
  ASSERT_EQ(plan_high.k, 7u);
  ASSERT_EQ(plan_high.verify_rows, 8u);
  ASSERT_TRUE(!plan_high.truncated);
  ASSERT_EQ(policy.choose_truncated_k(high_p.data(), 7u), 7u);
  ASSERT_EQ(policy.truncations(), 0ULL);

  // Sharp confidence drop at position 3 -> truncates M = 8 (115 ms) -> M = 4 (70 ms), saving 45 ms!
  const std::array<float, 7> drop3_p = {0.95f, 0.92f, 0.90f, 0.15f, 0.10f, 0.10f, 0.10f};
  const auto plan_drop3 = policy.plan_truncation(drop3_p.data(), 7u);
  ASSERT_EQ(plan_drop3.k, 3u);
  ASSERT_EQ(plan_drop3.verify_rows, 4u);
  ASSERT_TRUE(plan_drop3.truncated);
  ASSERT_EQ(policy.choose_truncated_k(drop3_p.data(), 7u), 3u);
  ASSERT_EQ(policy.truncations(), 1ULL);

  // Sharp confidence drop at position 2 -> truncates to k* = 2 (M = 3).
  const std::array<float, 7> drop2_p = {0.95f, 0.90f, 0.10f, 0.10f, 0.10f, 0.10f, 0.10f};
  ASSERT_EQ(policy.choose_truncated_k(drop2_p.data(), 7u), 2u);
  ASSERT_EQ(policy.truncations(), 2ULL);

  // Uniform low confidence -> truncates aggressively to k* = 1 (M = 2).
  const std::array<float, 7> low_p = {0.10f, 0.10f, 0.10f, 0.10f, 0.10f, 0.10f, 0.10f};
  ASSERT_EQ(policy.choose_truncated_k(low_p.data(), 7u), 1u);
  ASSERT_EQ(policy.truncations(), 3ULL);

  // Edge cases: got == 0, nullptr probs, NaN / out-of-range sanitization.
  ASSERT_EQ(policy.choose_truncated_k(high_p.data(), 0u), 0u);
  ASSERT_EQ(policy.choose_truncated_k(nullptr, 5u), 5u);
  const std::array<float, 7> nan_p = {
      1.5f, 0.95f, std::numeric_limits<float>::quiet_NaN(), -0.5f, 0.99f, 0.99f, 0.99f};
  ASSERT_EQ(policy.choose_truncated_k(nan_p.data(), 7u), 2u);
  ASSERT_EQ(alloc_guard.count(), 0ULL);
}

// ============================================================================
// Slice 2: Unified-Diff ' ' Context-Line Shadow & Workspace Shadow Indexing
// ============================================================================

ARCJET_TEST(v19_prompt_lookup_space_diff_context_shadow_and_stripped_diff) {
  using arcjet::models::qwen4::PromptIngestStats;
  using arcjet::models::qwen4::PromptLookupConfig;
  using arcjet::models::qwen4::PromptLookupProposer;

  std::vector<std::string> id_to_piece(256u);
  for (uint32_t c = 0u; c < 256u; ++c) {
    id_to_piece[c] = std::string(1u, static_cast<char>(c));
  }
  auto encode_bytes = [](std::string_view s) {
    std::vector<uint32_t> out;
    out.reserve(s.size());
    for (unsigned char c : s) out.push_back(static_cast<uint32_t>(c));
    return out;
  };
  auto encode_cb = [&](std::string_view s, std::vector<uint32_t>* out) -> bool {
    *out = encode_bytes(s);
    return !out->empty();
  };

  PromptLookupConfig cfg{};
  cfg.min_ngram = 3u;
  cfg.max_ngram = 4u;
  cfg.use_global_corpus = false;
  cfg.agspec_shadow = true;
  cfg.max_draft_len = 24u;

  // 1. Raw source code -> ' ' space-prefixed unified diff context-line shadow hit!
  PromptLookupProposer proposer(cfg);
  proposer.set_shadow_piece_table(&id_to_piece, encode_cb);

  const std::string raw_code =
      "int compute_sum(int a, int b) {\n"
      "  const int partial = a + b;\n"
      "  return partial;\n"
      "}\n";
  const auto raw_toks = encode_bytes(raw_code);
  const PromptIngestStats st =
      proposer.ingest_prompt_prefix_delta(raw_toks.data(), raw_toks.size(), true);
  ASSERT_EQ(st.shadow_spans, 4u);  // JSON, '+', '-', and ' ' context-line shadow!

  const auto space_diff_prefix =
      encode_bytes(" int compute_sum(int a, int b) {\n   const int partial = ");
  std::array<uint32_t, 24> drafts{};
  uint32_t match_len = 0u;
  const uint32_t got = proposer.propose(space_diff_prefix.data(), space_diff_prefix.size(),
                                        drafts.data(), &match_len);
  ASSERT_TRUE(match_len >= 6u);
  ASSERT_TRUE(got >= 8u);
  std::string out_str;
  for (uint32_t i = 0u; i < got; ++i) out_str.push_back(static_cast<char>(drafts[i]));
  ASSERT_TRUE(out_str.rfind("a + b;\n   return", 0) == 0);

  // Streaming propose_long(cur_token) MUST also hit the ' ' context-line shadow!
  for (size_t i = 0u; i + 1u < space_diff_prefix.size(); ++i) {
    proposer.feed_token(space_diff_prefix[i]);
  }
  uint32_t ext_long = 0u;
  uint32_t n_long = 0u;
  const uint32_t got_long =
      proposer.propose_long(space_diff_prefix.back(), 20u, drafts.data(), &ext_long, &n_long);
  ASSERT_TRUE(ext_long >= 6u);
  ASSERT_TRUE(got_long >= 8u);
  std::string out_long;
  for (uint32_t i = 0u; i < got_long; ++i) out_long.push_back(static_cast<char>(drafts[i]));
  ASSERT_TRUE(out_long.rfind("a + b;\n   return", 0) == 0);

  // 2. Unified diff in prompt -> stripped clean-code shadow view (drops '-', keeps ' ' & '+')!
  PromptLookupProposer diff_proposer(cfg);
  diff_proposer.set_shadow_piece_table(&id_to_piece, encode_cb);
  const std::string unified_diff =
      "@@ -1,4 +1,4 @@\n"
      " int clamp_value(int x) {\n"
      "   const int lo = 0;\n"
      "-  return x < lo ? lo : x + 1;\n"
      "+  return x < lo ? lo : x;\n"
      " }\n";
  const auto diff_toks = encode_bytes(unified_diff);
  diff_proposer.ingest_prompt(diff_toks.data(), diff_toks.size(), true);

  const auto clean_prefix = encode_bytes("int clamp_value(int x) {\n  const int lo = 0;\n  ");
  uint32_t clean_match = 0u;
  const uint32_t clean_got = diff_proposer.propose(clean_prefix.data(), clean_prefix.size(),
                                                   drafts.data(), &clean_match);
  ASSERT_TRUE(clean_match >= 6u);
  ASSERT_TRUE(clean_got >= 8u);
  std::string clean_out;
  for (uint32_t i = 0u; i < clean_got; ++i) clean_out.push_back(static_cast<char>(drafts[i]));
  ASSERT_TRUE(clean_out.rfind("return x < lo ? lo : x;", 0) == 0);

  // 3. Plain Markdown bullet lists + indented continuations MUST NOT trigger stripped-diff shadow!
  PromptLookupProposer md_proposer(cfg);
  md_proposer.set_shadow_piece_table(&id_to_piece, encode_cb);
  const std::string markdown_doc =
      "- First item in list\n"
      "  indented continuation line\n"
      "- Second item in list\n"
      "  another indented line\n";
  const auto md_toks = encode_bytes(markdown_doc);
  const PromptIngestStats md_st =
      md_proposer.ingest_prompt_prefix_delta(md_toks.data(), md_toks.size(), true);
  ASSERT_EQ(md_st.shadow_spans, 4u);  // Strictly JSON, '+', '-', ' ' (no stripped-diff 5th span!)
}

ARCJET_TEST(v19_workspace_document_with_shadows_indexes_local_and_global) {
  using arcjet::models::qwen4::GlobalSuffixCorpus;
  using arcjet::models::qwen4::PromptLookupConfig;
  using arcjet::models::qwen4::PromptLookupProposer;
  using arcjet::models::qwen4::WorkspaceShadowStats;
  using arcjet::models::qwen4::add_workspace_document_with_shadows;

  auto encode_bytes = [](std::string_view s) {
    std::vector<uint32_t> out;
    out.reserve(s.size());
    for (unsigned char c : s) out.push_back(static_cast<uint32_t>(c));
    return out;
  };
  auto encode_cb = [&](std::string_view s, std::vector<uint32_t>* out) -> bool {
    *out = encode_bytes(s);
    return !out->empty();
  };

  const std::string ws_doc =
      "struct BatchSlot {\n"
      "  uint32_t slot_base = 0u;\n"
      "  uint64_t rec_gen = 0ULL;\n"
      "};\n";

  // 1. Standalone helper (used by /admin/index-workspace): emits raw + 4 shadow spans into sink
  //    AND publishes directly to GlobalSuffixCorpus when sink is omitted.
  GlobalSuffixCorpus::instance().clear();
  std::vector<std::vector<uint32_t>> captured_spans;
  const WorkspaceShadowStats sink_st = add_workspace_document_with_shadows(
      ws_doc, encode_cb, [&](const uint32_t* toks, size_t n) {
        captured_spans.emplace_back(toks, toks + n);
      });
  ASSERT_EQ(sink_st.raw_tokens, ws_doc.size());
  ASSERT_EQ(sink_st.shadow_spans, 4u);
  ASSERT_TRUE(sink_st.shadow_tokens > ws_doc.size() * 4u);
  ASSERT_EQ(captured_spans.size(), 5u);  // 1 raw + 4 shadow views

  // Default sink publishes directly into GlobalSuffixCorpus so a fresh request's proposer hits it!
  const WorkspaceShadowStats global_st = add_workspace_document_with_shadows(ws_doc, encode_cb);
  ASSERT_EQ(global_st.raw_tokens, ws_doc.size());
  ASSERT_EQ(global_st.shadow_spans, 4u);

  PromptLookupConfig gcfg{};
  gcfg.use_global_corpus = true;
  gcfg.agspec_shadow = true;
  PromptLookupProposer reader(gcfg);
  const auto ctx_diff_prefix = encode_bytes(" struct BatchSlot {\n   uint32_t slot_base = ");
  std::array<uint32_t, 24> drafts{};
  uint32_t match_len = 0u;
  const uint32_t got = reader.propose(ctx_diff_prefix.data(), ctx_diff_prefix.size(),
                                      drafts.data(), &match_len);
  ASSERT_TRUE(match_len >= 6u);
  ASSERT_TRUE(got >= 6u);
  std::string drafted;
  for (uint32_t i = 0u; i < got; ++i) drafted.push_back(static_cast<char>(drafts[i]));
  ASSERT_TRUE(drafted.rfind("0u;\n   uint64_t", 0) == 0);

  // 2. Member method on PromptLookupProposer populates local + shadow rings without global leakage.
  GlobalSuffixCorpus::instance().clear();
  PromptLookupConfig local_cfg{};
  local_cfg.use_global_corpus = false;
  local_cfg.agspec_shadow = true;
  PromptLookupProposer local_proposer(local_cfg);
  const WorkspaceShadowStats local_st = local_proposer.add_workspace_document_with_shadows(
      ws_doc, encode_cb, /*publish_global=*/false);
  ASSERT_EQ(local_st.raw_tokens, ws_doc.size());
  ASSERT_EQ(local_st.shadow_spans, 4u);
  ASSERT_EQ(GlobalSuffixCorpus::instance().total_published(), 0ULL);

  uint32_t local_match = 0u;
  const uint32_t local_got = local_proposer.propose(ctx_diff_prefix.data(), ctx_diff_prefix.size(),
                                                    drafts.data(), &local_match);
  ASSERT_TRUE(local_match >= 6u);
  ASSERT_TRUE(local_got >= 6u);

  // 3. Regression guard (cold-review Finding 4):
  //    a) `publish_global == false` MUST NOT leak into GlobalSuffixCorpus even when
  //       `cfg.use_global_corpus == true` and document exceeds kPublishBatchTokens (256)!
  //    b) `publish_global == true` MUST NOT double-publish when `cfg.use_global_corpus == true`!
  //    c) Subsequent `ingest_prompt_prefix_delta` MUST NOT truncate indexed workspace tokens!
  std::string long_ws;
  for (int i = 0; i < 12; ++i) long_ws += ws_doc;  // > 600 tokens (> kPublishBatchTokens = 256)

  GlobalSuffixCorpus::instance().clear();
  PromptLookupConfig global_on_cfg{};
  global_on_cfg.use_global_corpus = true;
  global_on_cfg.agspec_shadow = true;
  PromptLookupProposer no_leak_proposer(global_on_cfg);
  const auto prompt_before = encode_bytes("previous_turn_prompt_tokens_for_tracking_check();");
  (void)no_leak_proposer.ingest_prompt_prefix_delta(prompt_before.data(), prompt_before.size(),
                                                    false);
  const WorkspaceShadowStats nl_st = no_leak_proposer.add_workspace_document_with_shadows(
      long_ws, encode_cb, /*publish_global=*/false);
  ASSERT_EQ(nl_st.raw_tokens, long_ws.size());
  ASSERT_EQ(GlobalSuffixCorpus::instance().total_published(), 0ULL);
  // Feeding one more token later must still not retroactively publish the private workspace span.
  no_leak_proposer.feed_token(static_cast<uint32_t>('x'));
  ASSERT_EQ(GlobalSuffixCorpus::instance().total_published(), 0ULL);

  // Subsequent divergent prompt ingest MUST NOT rewind/truncate the workspace tokens!
  const uint64_t total_before_new_prompt = no_leak_proposer.total_fed();
  const auto new_prompt = encode_bytes("unrelated_new_turn_prompt();");
  const auto delta_st = no_leak_proposer.ingest_prompt_prefix_delta(
      new_prompt.data(), new_prompt.size(), false);
  ASSERT_TRUE(!delta_st.rewound);
  ASSERT_EQ(no_leak_proposer.total_fed(), total_before_new_prompt + new_prompt.size());

  // `publish_global == true` publishes raw + 4 shadow spans ONCE (no duplicate raw publish!).
  GlobalSuffixCorpus::instance().clear();
  PromptLookupProposer pub_proposer(global_on_cfg);
  const WorkspaceShadowStats pub_st =
      pub_proposer.add_workspace_document_with_shadows(long_ws, encode_cb, /*publish_global=*/true);
  // Each published span adds `span_len + 1` (boundary token) -> exact total = raw + shadow + 5.
  ASSERT_EQ(GlobalSuffixCorpus::instance().total_published(),
            pub_st.raw_tokens + pub_st.shadow_tokens + 5ULL);
}

// ============================================================================
// Slice 3: Dflash2BlockResult::top1_probs & Lazy Tap Ring State Machine
// ============================================================================

namespace lazy_mock {

struct Counters {
  uint32_t concat_calls = 0u;
  uint32_t gemm_calls = 0u;
  uint32_t kv_append_calls = 0u;
  std::vector<uint32_t> appended_positions;
  std::vector<float> appended_first_elems;
};

Counters* g_counters = nullptr;

void concat_taps(const float* t0, const float* t1, const float* t2, const float* t3,
                 const float* t4, float* out, uint32_t rows, uint32_t hidden_size) {
  if (g_counters) ++g_counters->concat_calls;
  const float* src[5] = {t0, t1, t2, t3, t4};
  for (uint32_t r = 0u; r < rows; ++r) {
    for (uint32_t s = 0u; s < 5u; ++s) {
      for (uint32_t h = 0u; h < hidden_size; ++h) {
        out[(r * 5u + s) * hidden_size + h] = src[s][r * hidden_size + h];
      }
    }
  }
}

void gemm_fp32(const float* W, const float* A, float* C, uint32_t M, uint32_t N, uint32_t K) {
  (void)W;
  if (g_counters) ++g_counters->gemm_calls;
  for (uint32_t m = 0u; m < M; ++m) {
    for (uint32_t n = 0u; n < N; ++n) {
      C[m * N + n] = A[m * K];  // propagate row marker A[m, 0] cleanly through ctx_hidden -> ctx_k
    }
  }
}

void rmsnorm_f32(const float* x, const float* weight, float* out, uint32_t rows, uint32_t dim,
                 float eps, uint32_t local_x) {
  (void)weight;
  (void)eps;
  (void)local_x;
  for (uint32_t r = 0u; r < rows; ++r) {
    for (uint32_t d = 0u; d < dim; ++d) out[r * dim + d] = x[r * dim + d];
  }
}

void kv_ring_append(const float* k_raw, const float* v_raw, const float* k_norm_w,
                    const float* inv_freq, const uint32_t* positions, uint16_t* k_ring,
                    uint16_t* v_ring, uint32_t* ring_pos, uint32_t rows, uint32_t num_kv_heads,
                    uint32_t head_dim, uint32_t ring_next, uint32_t ring_capacity,
                    uint32_t base_position, uint32_t use_positions_buf, uint32_t write_ring_pos,
                    float eps) {
  (void)v_raw;
  (void)k_norm_w;
  (void)inv_freq;
  (void)k_ring;
  (void)v_ring;
  (void)eps;
  if (g_counters) ++g_counters->kv_append_calls;
  const uint32_t kv_dim = num_kv_heads * head_dim;
  if (write_ring_pos != 0u) {
    for (uint32_t r = 0u; r < rows; ++r) {
      const uint32_t pos = (use_positions_buf != 0u && positions != nullptr)
                               ? positions[r]
                               : (base_position + r);
      ring_pos[(ring_next + r) % ring_capacity] = pos;
      if (g_counters) {
        g_counters->appended_positions.push_back(pos);
        g_counters->appended_first_elems.push_back(k_raw[r * kv_dim]);
      }
    }
  }
}

struct ScopedMockExecutor {
  arcjet::xe::dflash2::HostExecutor exec{};
  const arcjet::xe::dflash2::HostExecutor* prev = nullptr;
  explicit ScopedMockExecutor(Counters& c) {
    g_counters = &c;
    exec.concat_taps_f32 = &concat_taps;
    exec.gemm_fp32 = &gemm_fp32;
    exec.rmsnorm_f32 = &rmsnorm_f32;
    exec.kv_ring_append_f16 = &kv_ring_append;
    prev = arcjet::xe::dflash2::get_host_executor();
    arcjet::xe::dflash2::set_host_executor(&exec);
  }
  ~ScopedMockExecutor() {
    arcjet::xe::dflash2::set_host_executor(prev);
    g_counters = nullptr;
  }
};

}  // namespace lazy_mock

ARCJET_TEST(v19_dflash2_block_result_top1_probs_defaults_and_truncation) {
  using arcjet::models::qwen4::Dflash2BlockResult;
  using arcjet::models::qwen4::kDflash2MaxBlockDrafts;

  Dflash2BlockResult def{};
  ASSERT_EQ(def.count, 0u);
  ASSERT_TRUE(!def.has_top1_probs);
  for (uint32_t i = 0u; i < kDflash2MaxBlockDrafts; ++i) {
    ASSERT_EQ(def.top1_probs[i], 0.0f);
  }

  def.count = 7u;
  def.has_top1_probs = true;
  const std::array<float, 7> p = {0.96f, 0.94f, 0.91f, 0.12f, 0.08f, 0.07f, 0.05f};
  for (uint32_t i = 0u; i < 7u; ++i) def.top1_probs[i] = p[i];

  Dflash2PhasePolicy policy;
  ASSERT_EQ(policy.choose_truncated_k(def.top1_probs, def.count), 3u);
  ASSERT_EQ(policy.truncations(), 1ULL);
}

ARCJET_TEST(v19_dflash2_lazy_tap_ring_wrap_flush_discard_and_rollback) {
  using arcjet::ArcjetDType;
  using arcjet::models::qwen4::Dflash2GpuDrafter;
  using arcjet::models::qwen4::Dflash2GpuInitConfig;
  using arcjet::models::qwen4::Dflash2RefDims;
  using arcjet::models::qwen4::Dflash2RefWeights;
  using arcjet::models::qwen4::make_dflash2_ref_weights;

  lazy_mock::Counters counters{};
  counters.appended_positions.reserve(128u);
  counters.appended_first_elems.reserve(128u);
  lazy_mock::ScopedMockExecutor mock_guard(counters);

  Dflash2RefDims dims{};
  dims.num_hidden_layers = 2u;
  dims.hidden_size = 16u;
  dims.intermediate_size = 32u;
  dims.vocab_size = 32u;
  dims.num_attention_heads = 2u;
  dims.num_key_value_heads = 1u;
  dims.head_dim = 8u;
  dims.block_size = 8u;
  dims.conv_kernel_size = 2u;
  dims.conv_group_size = 4u;
  dims.selector_rank = 8u;
  dims.selector_top_k = 4u;
  dims.sliding_window = 16u;
  dims.mask_token_id = 31u;
  const Dflash2RefWeights weights = make_dflash2_ref_weights(dims, /*seed=*/19u, false);

  Dflash2GpuDrafter drafter;
  Dflash2GpuInitConfig icfg{};
  icfg.linear_dtype = ArcjetDType::FP32;
  icfg.codebook_dtype = arcjet::xe::dflash2::CodebookDType::kFP32;
  icfg.max_slots = 2u;
  icfg.max_context_chunk = 4u;
  icfg.lazy_tap_ring_capacity = 6u;  // small capacity to force ring wrap-around!
  ASSERT_TRUE(drafter.init_from_ref_weights(dims, weights, icfg).ok());
  ASSERT_EQ(drafter.lazy_tap_capacity(), 6u);
  ASSERT_EQ(drafter.pending_tap_rows(), 0u);
  ASSERT_EQ(drafter.total_lazy_flushes(), 0ULL);

  // Build 10 distinct tap rows (row r has marker value 100.0f + r in tap 0, elem 0).
  constexpr uint32_t kTotalRows = 10u;
  std::array<std::vector<float>, 5> taps;
  for (uint32_t s = 0u; s < 5u; ++s) {
    taps[s].assign(kTotalRows * dims.hidden_size, 0.0f);
    for (uint32_t r = 0u; r < kTotalRows; ++r) {
      taps[s][r * dims.hidden_size] = 100.0f + static_cast<float>(r);
    }
  }
  auto row_ptrs = [&](uint32_t off) {
    std::array<const float*, 5> p{};
    for (uint32_t s = 0u; s < 5u; ++s) p[s] = taps[s].data() + off * dims.hidden_size;
    return p;
  };

  // 1. Buffer 9 rows across 3 calls (3 + 3 + 3) into a 6-row lazy ring -> wraps and drops 3 oldest!
  //    MUST execute ZERO fc.weight GEMMs and ZERO kv_ring_append_f16 calls while buffering!
  {
    ScopedAllocCounter alloc_guard;
    for (uint32_t call = 0u; call < 3u; ++call) {
      const auto ptrs = row_ptrs(call * 3u);
      ASSERT_TRUE(drafter.buffer_context_taps_lazy(ptrs.data(), 3u).ok());
    }
    ASSERT_EQ(alloc_guard.count(), 0ULL);
  }
  ASSERT_EQ(counters.gemm_calls, 0u);
  ASSERT_EQ(counters.kv_append_calls, 0u);
  ASSERT_EQ(drafter.pending_tap_rows(), 6u);
  ASSERT_EQ(drafter.dropped_lazy_tap_rows(0u), 3u);
  // Finding 3: slot_context_len reports logical length (committed + dropped + pending == 9) so
  // dflash2_taps_available() passes on step-0 </think> snap, while committed stays 0 until flush!
  ASSERT_EQ(drafter.slot_context_len(0u), 9u);
  ASSERT_EQ(drafter.slot_committed_context_len(0u), 0u);
  ASSERT_EQ(drafter.slot_ring_rows(0u), 0u);

  // 2. Shared active-slot lazy ring: switching to slot 1 automatically flushes slot 0's 6 pending
  //    rows in exact chronological order (positions 3..8), then slot 1 buffers & discards cleanly!
  ASSERT_TRUE(drafter.select_slot(1u).ok());
  ASSERT_EQ(drafter.pending_tap_rows(0u), 0u);
  ASSERT_EQ(drafter.slot_ring_rows(0u), 6u);
  ASSERT_EQ(drafter.slot_committed_context_len(0u), 9u);
  ASSERT_EQ(drafter.slot_context_len(0u), 9u);
  ASSERT_EQ(drafter.total_lazy_flushes(), 1ULL);
  ASSERT_EQ(counters.appended_positions.size(), 6u);
  for (uint32_t i = 0u; i < 6u; ++i) {
    ASSERT_EQ(counters.appended_positions[i], 3u + i);
    ASSERT_EQ(counters.appended_first_elems[i], 103.0f + static_cast<float>(i));
  }

  ASSERT_EQ(drafter.pending_tap_rows(), 0u);
  {
    const auto ptrs = row_ptrs(0u);
    ASSERT_TRUE(drafter.buffer_context_taps_lazy(ptrs.data(), 2u).ok());
  }
  ASSERT_EQ(drafter.pending_tap_rows(), 2u);
  ASSERT_EQ(drafter.slot_context_len(1u), 2u);
  drafter.discard_pending_taps();
  ASSERT_EQ(drafter.pending_tap_rows(), 0u);
  ASSERT_EQ(drafter.slot_context_len(1u), 0u);
  ASSERT_EQ(drafter.slot_ring_rows(0u), 6u);

  // 3. Switch back to slot 0: idempotent no-op flush when nothing is pending.
  ASSERT_TRUE(drafter.select_slot(0u).ok());
  const uint32_t gemm_before = counters.gemm_calls;
  ASSERT_TRUE(drafter.flush_pending_taps().ok());
  ASSERT_EQ(counters.gemm_calls, gemm_before);
  ASSERT_EQ(drafter.total_lazy_flushes(), 1ULL);

  // 4. Finding 1 (CRIT): Rollback across wrapped lazy ring (pending + dropped + committed KV)!
  //    Pre-commit 4 rows (pos 0..3), buffer 9 lazy rows into 6-row ring (pos 4..12 -> pending=6
  //    [7..12], dropped=3 [4..6], logical len=13). Rolling back 7 rows MUST absorb all 6 pending
  //    + 1 dropped WITHOUT corrupting committed KV (still 4 rows, pos 0..3!) and keep next_pos=6!
  ASSERT_TRUE(drafter.reset_slot(0u).ok());
  counters.appended_positions.clear();
  counters.appended_first_elems.clear();
  {
    const auto p0 = row_ptrs(0u);
    ASSERT_TRUE(drafter.append_context_taps(p0.data(), 4u).ok());
  }
  ASSERT_EQ(drafter.slot_ring_rows(0u), 4u);
  ASSERT_EQ(drafter.slot_committed_context_len(0u), 4u);
  counters.appended_positions.clear();
  counters.appended_first_elems.clear();

  for (uint32_t step = 0u; step < 3u; ++step) {
    const auto ps = row_ptrs(step * 3u);
    ASSERT_TRUE(drafter.buffer_context_taps_lazy(ps.data(), 3u).ok());
  }
  ASSERT_EQ(drafter.pending_tap_rows(), 6u);
  ASSERT_EQ(drafter.dropped_lazy_tap_rows(0u), 3u);
  ASSERT_EQ(drafter.slot_context_len(0u), 13u);

  // Roll back 7 rows (all 6 pending [7..12] + 1 dropped [6]) -> committed KV MUST stay intact (4)!
  ASSERT_TRUE(drafter.rollback_slot(0u, 7u).ok());
  ASSERT_EQ(drafter.pending_tap_rows(), 0u);
  ASSERT_EQ(drafter.dropped_lazy_tap_rows(0u), 2u);
  ASSERT_EQ(drafter.slot_ring_rows(0u), 4u);
  ASSERT_EQ(drafter.slot_committed_context_len(0u), 4u);
  ASSERT_EQ(drafter.slot_context_len(0u), 6u);

  // Next lazily buffered row MUST land at logical position 6 (NOT snapped back to 4)!
  {
    const auto p_next = row_ptrs(9u);
    ASSERT_TRUE(drafter.buffer_context_taps_lazy(p_next.data(), 1u).ok());
  }
  ASSERT_EQ(drafter.pending_tap_rows(), 1u);
  ASSERT_EQ(drafter.slot_context_len(0u), 7u);
  {
    ScopedAllocCounter alloc_guard;
    ASSERT_TRUE(drafter.flush_pending_taps().ok());
    ASSERT_EQ(alloc_guard.count(), 0ULL);
  }
  ASSERT_EQ(counters.appended_positions.size(), 1u);
  ASSERT_EQ(counters.appended_positions[0], 6u);
  ASSERT_EQ(counters.appended_first_elems[0], 109.0f);
  ASSERT_EQ(drafter.slot_ring_rows(0u), 5u);
  ASSERT_EQ(drafter.slot_committed_context_len(0u), 7u);

  // Roll back into committed KV after exhausting lazy pending + dropped rows.
  ASSERT_TRUE(drafter.rollback_slot(0u, 2u).ok());
  ASSERT_EQ(drafter.slot_ring_rows(0u), 3u);

  // 5. Finding 2 (MAJ): external_exec GPU-mode mismatch rejected; valid external_exec works on wrap.
  {
    arcjet::xe::XeExecContext bad_exec{};
    bad_exec.ctx = reinterpret_cast<arcjet::runtime::ZeContext*>(0x1234);
    const auto p0 = row_ptrs(0u);
    auto br = drafter.buffer_context_taps_lazy(p0.data(), 2u, nullptr, &bad_exec);
    ASSERT_TRUE(!br.ok());
    ASSERT_EQ(br.error(), arcjet::ErrorCode::INVALID_ARGUMENT);
  }
  {
    ASSERT_TRUE(drafter.reset_slot(0u).ok());
    counters.appended_positions.clear();
    counters.appended_first_elems.clear();
    arcjet::xe::XeExecContext host_exec{};
    host_exec.auto_barrier = true;
    const auto p0 = row_ptrs(0u);
    const auto p4 = row_ptrs(4u);
    ASSERT_TRUE(drafter.buffer_context_taps_lazy(p0.data(), 4u, nullptr, &host_exec).ok());
    // Wraps 6-row ring (write_pos=4, take=4 -> seg1=2 [4..5], seg2=2 [0..1])!
    ASSERT_TRUE(drafter.buffer_context_taps_lazy(p4.data(), 4u, nullptr, &host_exec).ok());
    ASSERT_EQ(drafter.pending_tap_rows(), 6u);
    ASSERT_EQ(drafter.dropped_lazy_tap_rows(0u), 2u);
    ASSERT_TRUE(drafter.flush_pending_taps().ok());
    ASSERT_EQ(counters.appended_positions.size(), 6u);
    for (uint32_t i = 0u; i < 6u; ++i) {
      ASSERT_EQ(counters.appended_positions[i], 2u + i);
      ASSERT_EQ(counters.appended_first_elems[i], 102.0f + static_cast<float>(i));
    }
  }

  // 6. Default lazy_tap_ring_capacity == kDflash2MaxTapRows (2048, clamped to ring_capacity_).
  {
    Dflash2RefDims big_dims = dims;
    big_dims.sliding_window = 2048u;
    Dflash2GpuDrafter big_drafter;
    Dflash2GpuInitConfig big_cfg{};
    big_cfg.linear_dtype = ArcjetDType::FP32;
    big_cfg.codebook_dtype = arcjet::xe::dflash2::CodebookDType::kFP32;
    big_cfg.max_slots = 2u;
    ASSERT_TRUE(big_drafter.init_from_ref_weights(big_dims, weights, big_cfg).ok());
    ASSERT_EQ(big_drafter.lazy_tap_capacity(), arcjet::models::qwen4::kDflash2MaxTapRows);
  }

  // 7. Oversized single-call buffer (rows > lazy_tap_capacity) retains trailing `lazy_tap_capacity`
  //    rows cleanly, and subsequent eager append_context_taps auto-flushes pending lazy rows first!
  ASSERT_TRUE(drafter.reset_slot(0u).ok());
  counters.appended_positions.clear();
  counters.appended_first_elems.clear();
  {
    const auto all_ptrs = row_ptrs(0u);
    ASSERT_TRUE(drafter.buffer_context_taps_lazy(all_ptrs.data(), 8u).ok());
  }
  ASSERT_EQ(drafter.pending_tap_rows(), 6u);
  ASSERT_EQ(drafter.dropped_lazy_tap_rows(0u), 2u);
  {
    const auto tail_ptrs = row_ptrs(8u);
    ASSERT_TRUE(drafter.append_context_taps(tail_ptrs.data(), 2u).ok());
  }
  ASSERT_EQ(drafter.pending_tap_rows(), 0u);
  ASSERT_EQ(drafter.slot_context_len(0u), 10u);
  ASSERT_EQ(counters.appended_positions.size(), 8u);  // 6 flushed (pos 2..7) + 2 eager (pos 8..9)
  for (uint32_t i = 0u; i < 8u; ++i) {
    ASSERT_EQ(counters.appended_positions[i], 2u + i);
    ASSERT_EQ(counters.appended_first_elems[i], 102.0f + static_cast<float>(i));
  }
}

}  // namespace

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
