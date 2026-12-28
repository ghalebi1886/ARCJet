// v1.8 Ticket 05: TDD unit tests for 3-stage hybrid N-gram cascade (`NgramCascade`) and
// `DraftTreeProposal` topology invariants + zero-allocation hot-path discipline.

#include "test_harness.h"

#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <new>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "mtp_runner.h"
#include "ngram_cascade.h"
#include "ze_module.h"

namespace {

thread_local bool g_count_allocs = false;
thread_local uint64_t g_alloc_count = 0ULL;

struct ScopedAllocCounter {
  ScopedAllocCounter() {
    g_alloc_count = 0ULL;
    g_count_allocs = true;
  }
  ~ScopedAllocCounter() { g_count_allocs = false; }
  uint64_t count() const noexcept { return g_alloc_count; }
};

}  // namespace

#if defined(__GNUC__) && !defined(__clang__)
#define ARCJET_NGRAM_TEST_NOINLINE __attribute__((noinline))
#else
#define ARCJET_NGRAM_TEST_NOINLINE
#endif

ARCJET_NGRAM_TEST_NOINLINE void* operator new(std::size_t sz) {
  if (g_count_allocs) {
    ++g_alloc_count;
  }
  if (sz == 0u) sz = 1u;
  void* p = std::malloc(sz);
  if (!p) throw std::bad_alloc();
  return p;
}

ARCJET_NGRAM_TEST_NOINLINE void operator delete(void* p) noexcept { std::free(p); }
ARCJET_NGRAM_TEST_NOINLINE void operator delete(void* p, std::size_t) noexcept { std::free(p); }

using namespace arcjet::models::qwen4;

namespace {

void check_draft_tree_invariants(const DraftTreeProposal& t) {
  ASSERT_TRUE(t.active_b >= 1u && t.active_b <= kDraftTreeMaxNodes);
  ASSERT_EQ(static_cast<int>(t.parent[0]), -1);
  ASSERT_EQ(t.depth[0], 0u);
  ASSERT_EQ(t.ancestor_mask[0], 1u);

  uint32_t ngram_seen = 0u;
  for (uint32_t i = 1u; i < t.active_b; ++i) {
    const int p = static_cast<int>(t.parent[i]);
    ASSERT_TRUE(p >= 0 && static_cast<uint32_t>(p) < i);
    ASSERT_EQ(t.depth[i], static_cast<uint8_t>(t.depth[static_cast<uint32_t>(p)] + 1u));
    const uint16_t expected_mask = static_cast<uint16_t>(
        t.ancestor_mask[static_cast<uint32_t>(p)] | static_cast<uint16_t>(1u << i));
    ASSERT_EQ(t.ancestor_mask[i], expected_mask);
    ASSERT_EQ(static_cast<uint32_t>(__builtin_popcount(t.ancestor_mask[i])),
              static_cast<uint32_t>(t.depth[i]) + 1u);
    if (t.is_ngram[i] != 0u) ++ngram_seen;
  }
  ASSERT_EQ(t.ngram_nodes, ngram_seen);

  // Inactive tail slots [active_b..15] must have zero mask and parent == -1.
  for (uint32_t i = t.active_b; i < kDraftTreeMaxNodes; ++i) {
    ASSERT_EQ(t.ancestor_mask[i], 0u);
    ASSERT_EQ(static_cast<int>(t.parent[i]), -1);
  }

  // Sibling lists must match parent links and have strictly distinct token IDs.
  for (uint32_t u = 0u; u < t.active_b; ++u) {
    ASSERT_TRUE(t.num_children[u] <= 4u);
    for (uint32_t a = 0u; a < t.num_children[u]; ++a) {
      const uint32_t ca = t.children[u][a];
      ASSERT_TRUE(ca > u && ca < t.active_b);
      ASSERT_EQ(static_cast<uint32_t>(t.parent[ca]), u);
      for (uint32_t b = a + 1u; b < t.num_children[u]; ++b) {
        const uint32_t cb = t.children[u][b];
        ASSERT_TRUE(t.tokens[ca] != t.tokens[cb]);
      }
    }
  }

  // Packed TreeTopologyPacked must match unpacked arrays bit-for-bit.
  for (uint32_t k = 0u; k < 8u; ++k) {
    const uint32_t lo = t.packed_topo.anc_packed[k] & 0xFFFFu;
    const uint32_t hi = t.packed_topo.anc_packed[k] >> 16u;
    ASSERT_EQ(lo, static_cast<uint32_t>(t.ancestor_mask[2u * k]));
    ASSERT_EQ(hi, static_cast<uint32_t>(t.ancestor_mask[2u * k + 1u]));
  }
  for (uint32_t i = 0u; i < kDraftTreeMaxNodes; ++i) {
    const uint32_t w = (i < 8u) ? t.packed_topo.parent_lo : t.packed_topo.parent_hi;
    const uint32_t nib = (w >> (4u * (i & 7u))) & 0xFu;
    if (i < t.active_b && t.parent[i] >= 0) {
      ASSERT_EQ(nib, static_cast<uint32_t>(t.parent[i]));
    } else {
      ASSERT_EQ(nib, 0xFu);
    }
  }
}

HybridCandidateTree to_hybrid_tree(const DraftTreeProposal& p) {
  HybridCandidateTree h{};
  h.is_tree = true;
  h.active_b = p.active_b;
  h.padded_b = p.active_b;
  h.tokens = p.tokens;
  h.parent = p.parent;
  h.depth = p.depth;
  h.ancestor_mask = p.ancestor_mask;
  h.num_children = p.num_children;
  h.children = p.children;
  h.packed_topo = p.packed_topo;
  for (uint32_t i = 0u; i < kDraftTreeMaxNodes; ++i) {
    switch (p.source[i]) {
      case DraftNodeSource::kRoot:
        h.source[i] = TreeNodeSource::kRoot;
        break;
      case DraftNodeSource::kMtpPrimary:
      case DraftNodeSource::kEaglePrimary:
        h.source[i] = TreeNodeSource::kMtpPrimary;
        break;
      case DraftNodeSource::kEagleSecondary:
        h.source[i] = TreeNodeSource::kMtpSecondary;
        break;
      case DraftNodeSource::kNgramGraft:
        h.source[i] = TreeNodeSource::kSuffix;
        break;
    }
  }
  return h;
}

}  // namespace

ARCJET_TEST(ngram_stage0_pre_mtp_long_copy) {
  NgramCascade cascade;
  ASSERT_TRUE(cascade.static_memory_bytes() >= NgramCascade::kRingCapacity * sizeof(uint32_t));
  ASSERT_NEAR(cascade.ema(), 0.72, 1e-9);

  // Build history: 10-token anchor [100..109] followed by 16 continuation tokens [200..215],
  // then unrelated separator tokens, then repeat anchor [100..109] at tail.
  std::vector<uint32_t> hist;
  for (uint32_t t = 100u; t < 110u; ++t) hist.push_back(t);
  for (uint32_t t = 200u; t < 216u; ++t) hist.push_back(t);
  for (uint32_t t = 900u; t < 910u; ++t) hist.push_back(t);
  for (uint32_t t = 100u; t < 110u; ++t) hist.push_back(t);
  cascade.feed_tokens(hist.data(), hist.size());

  // Default ema=0.72 >= 0.70 -> Stage 0 MUST fire IMMEDIATELY on cold start (no cold-start deadlock)!
  {
    const NgramProposal p = cascade.propose_stage0(16u);  // hard-capped at 14
    ASSERT_EQ(p.stage, NgramStage::kStage0PreMtp);
    ASSERT_EQ(p.len, 14u);
    ASSERT_EQ(p.ngram_count, 14u);
    ASSERT_TRUE(p.match_len >= 8u);
    for (uint32_t i = 0u; i < 14u; ++i) {
      ASSERT_EQ(p.tokens[i], 200u + i);
    }

    DraftTreeProposal tree{};
    NgramCascade::build_linear_proposal_tree(hist.back(), p, tree);
    check_draft_tree_invariants(tree);
    ASSERT_EQ(tree.active_b, 15u);
    ASSERT_EQ(tree.ngram_nodes, 14u);
    ASSERT_TRUE(!tree.is_tree);
  }

  // Explicitly lowering EMA to 0.60 (< 0.70) MUST gate Stage 0 OFF while Stage 1.5 remains open.
  cascade.set_ema(0.60);
  {
    const NgramProposal p = cascade.propose_stage0(14u);
    ASSERT_EQ(p.len, 0u);
    ASSERT_EQ(p.stage, NgramStage::kNone);
  }

  // Raising EMA back to 0.70 unlocks Stage 0 again.
  cascade.set_ema(0.70);
  {
    const NgramProposal p = cascade.propose_stage0(16u);  // hard-capped at 14
    ASSERT_EQ(p.stage, NgramStage::kStage0PreMtp);
    ASSERT_EQ(p.len, 14u);
  }

  // Match length == 7 (< 8) must NOT trigger Stage 0 even when EMA == 0.95.
  cascade.reset();
  cascade.set_ema(0.95);
  std::vector<uint32_t> short_hist;
  for (uint32_t t = 300u; t < 307u; ++t) short_hist.push_back(t);
  for (uint32_t t = 400u; t < 416u; ++t) short_hist.push_back(t);
  for (uint32_t t = 950u; t < 960u; ++t) short_hist.push_back(t);
  for (uint32_t t = 300u; t < 307u; ++t) short_hist.push_back(t);
  cascade.feed_tokens(short_hist.data(), short_hist.size());
  {
    const NgramProposal p = cascade.propose_stage0(14u);
    ASSERT_EQ(p.len, 0u);
  }
}

ARCJET_TEST(ngram_stage15_post_mtp_copy) {
  NgramCascade cascade;
  // Anchor [500, 501, 502, 503, 504, 505] + 15 continuation tokens [600..614], separator,
  // then prefix [500, 501, 502, 503, 504] (missing 505, which MTP supplies!).
  std::vector<uint32_t> hist;
  for (uint32_t t = 500u; t < 506u; ++t) hist.push_back(t);
  for (uint32_t t = 600u; t < 615u; ++t) hist.push_back(t);
  for (uint32_t t = 980u; t < 990u; ++t) hist.push_back(t);
  for (uint32_t t = 500u; t < 505u; ++t) hist.push_back(t);
  cascade.feed_tokens(hist.data(), hist.size());

  // Gate 1: mtp_p1 < 0.45 -> rejected.
  cascade.set_ema(0.60);
  ASSERT_EQ(cascade.propose_stage15(505u, 0.44f, 14u).len, 0u);

  // Gate 2: ema < 0.50 -> rejected.
  cascade.set_ema(0.49);
  ASSERT_EQ(cascade.propose_stage15(505u, 0.80f, 14u).len, 0u);

  // Gate 3: match == 6, ema == 0.60 -> fires, N-gram tail capped at 8 (so 1 MTP + 8 NG = 9).
  cascade.set_ema(0.60);
  {
    const NgramProposal p = cascade.propose_stage15(505u, 0.45f, 14u);
    ASSERT_EQ(p.stage, NgramStage::kStage15PostMtp);
    ASSERT_EQ(p.match_len, 6u);
    ASSERT_EQ(p.tokens[0], 505u);
    ASSERT_EQ(p.ngram_count, 8u);
    ASSERT_EQ(p.len, 9u);
    for (uint32_t i = 0u; i < 8u; ++i) {
      ASSERT_EQ(p.tokens[1u + i], 600u + i);
    }
  }

  // Gate 4: long match >= 8 AND ema >= 0.70 -> unlocks full 1 MTP + 13 NG = 14 tokens!
  cascade.reset();
  std::vector<uint32_t> long_hist;
  for (uint32_t t = 500u; t < 509u; ++t) long_hist.push_back(t);
  for (uint32_t t = 600u; t < 620u; ++t) long_hist.push_back(t);
  for (uint32_t t = 980u; t < 990u; ++t) long_hist.push_back(t);
  for (uint32_t t = 500u; t < 508u; ++t) long_hist.push_back(t);
  cascade.feed_tokens(long_hist.data(), long_hist.size());
  cascade.set_ema(0.75);
  {
    const NgramProposal p = cascade.propose_stage15(508u, 0.60f, 14u);
    ASSERT_EQ(p.stage, NgramStage::kStage15PostMtp);
    ASSERT_TRUE(p.match_len >= 8u);
    ASSERT_EQ(p.tokens[0], 508u);
    ASSERT_EQ(p.ngram_count, 13u);
    ASSERT_EQ(p.len, 14u);
    for (uint32_t i = 0u; i < 13u; ++i) {
      ASSERT_EQ(p.tokens[1u + i], 600u + i);
    }
  }
}

ARCJET_TEST(ngram_stage3_leaf_grafting_invariants_and_b16_cap) {
  NgramCascade cascade;
  // History contains two 3-token patterns:
  //   - Branch A leaf suffix [11, 12, 13] -> [801..806]
  //   - Branch B leaf suffix [21, 22, 23] -> [701..708]
  // Branch B has the SAME depth (3) as Branch A, but HIGHER reach (0.72 vs 0.45),
  // so Stage 3 MUST pick Branch B's leaf and graft +6 tokens [701..706]!
  const std::vector<uint32_t> hist = {
      1001, 1002, 11, 12, 13, 801, 802, 803, 804, 805, 806,
      1003, 1004, 21, 22, 23, 701, 702, 703, 704, 705, 706, 707, 708,
      1005, 1006, 1007, 10};
  cascade.feed_tokens(hist.data(), hist.size());
  cascade.set_ema(0.45);

  DraftTreeProposal tree{};
  tree.reset_with_root(10u);
  const int a1 = tree.add_node(0u, 11u, 0.60f, 0.60f, DraftNodeSource::kEaglePrimary, false);
  const int b1 = tree.add_node(0u, 21u, 0.85f, 0.85f, DraftNodeSource::kEagleSecondary, false);
  const int a2 = tree.add_node(static_cast<uint32_t>(a1), 12u, 0.85f, 0.51f,
                               DraftNodeSource::kEaglePrimary, false);
  const int b2 = tree.add_node(static_cast<uint32_t>(b1), 22u, 0.90f, 0.765f,
                               DraftNodeSource::kEaglePrimary, false);
  const int a3 = tree.add_node(static_cast<uint32_t>(a2), 13u, 0.88f, 0.45f,
                               DraftNodeSource::kEaglePrimary, false);
  const int b3 = tree.add_node(static_cast<uint32_t>(b2), 23u, 0.94f, 0.72f,
                               DraftNodeSource::kEaglePrimary, false);
  ASSERT_TRUE(a3 > 0 && b3 > 0);
  tree.finalize_topology();
  check_draft_tree_invariants(tree);
  ASSERT_EQ(tree.active_b, 7u);

  const uint32_t grafted = cascade.graft_tree_leaf(tree, kDraftTreeMaxNodes);
  ASSERT_EQ(grafted, 6u);
  ASSERT_EQ(tree.active_b, 13u);
  ASSERT_EQ(tree.cascade_stage, NgramStage::kStage3LeafGraft);
  ASSERT_TRUE(tree.is_tree);
  check_draft_tree_invariants(tree);

  // Grafted nodes 7..12 must attach linearly under b3 (node 6) with tokens 701..706.
  uint32_t expected_parent = static_cast<uint32_t>(b3);
  for (uint32_t k = 0u; k < 6u; ++k) {
    const uint32_t idx = 7u + k;
    ASSERT_EQ(static_cast<uint32_t>(tree.parent[idx]), expected_parent);
    ASSERT_EQ(tree.tokens[idx], 701u + k);
    ASSERT_EQ(tree.is_ngram[idx], 1u);
    ASSERT_EQ(tree.source[idx], DraftNodeSource::kNgramGraft);
    expected_parent = idx;
  }

  // Verify the grafted tree works directly with ARCJet's TreeWY greedy verifier!
  const HybridCandidateTree ht = to_hybrid_tree(tree);
  uint32_t target_argmax[16]{};
  target_argmax[0] = 21u;
  target_argmax[b1] = 22u;
  target_argmax[b2] = 23u;
  target_argmax[b3] = 701u;
  target_argmax[7] = 702u;
  target_argmax[8] = 703u;
  target_argmax[9] = 9999u;  // diverge after 3 grafted tokens
  const TreeVerifyDecision dec = verify_tree_greedy(ht, target_argmax);
  ASSERT_EQ(dec.accepted_count, 6u);
  ASSERT_EQ(dec.commit_n, 7u);
  ASSERT_TRUE(dec.accepted_suffix);
  ASSERT_EQ(dec.emitted_tokens.size(), 7u);
  ASSERT_EQ(dec.emitted_tokens[3], 701u);
  ASSERT_EQ(dec.emitted_tokens[5], 703u);
  ASSERT_EQ(dec.emitted_tokens[6], 9999u);

  // Hard B <= 16 cap check: starting from active_b == 13, grafting at most 3 tokens reaches 16.
  DraftTreeProposal full_tree{};
  full_tree.reset_with_root(10u);
  uint32_t p = 0u;
  for (uint32_t i = 0u; i < 9u; ++i) {
    const int n = full_tree.add_node(p, 3000u + i, 0.5f, 0.1f, DraftNodeSource::kEaglePrimary, false);
    ASSERT_TRUE(n > 0);
    p = static_cast<uint32_t>(n);
  }
  // Now active_b == 10; add 3-node branch [21, 22, 23] at depth 10..12 under node 9 -> active_b == 13!
  const int g1 = full_tree.add_node(p, 21u, 0.8f, 0.5f, DraftNodeSource::kEaglePrimary, false);
  const int g2 = full_tree.add_node(static_cast<uint32_t>(g1), 22u, 0.8f, 0.4f,
                                    DraftNodeSource::kEaglePrimary, false);
  const int g3 = full_tree.add_node(static_cast<uint32_t>(g2), 23u, 0.8f, 0.3f,
                                    DraftNodeSource::kEaglePrimary, false);
  ASSERT_TRUE(g3 > 0);
  full_tree.finalize_topology();
  ASSERT_EQ(full_tree.active_b, 13u);
  const uint32_t capped = cascade.graft_tree_leaf(full_tree, 16u);
  ASSERT_EQ(capped, 3u);
  ASSERT_EQ(full_tree.active_b, 16u);
  check_draft_tree_invariants(full_tree);
}

ARCJET_TEST(ngram_ema_decay_on_prose_and_zero_alloc_hot_path) {
  NgramCascade cascade;
  // Feed a repeated 8-gram pattern so matches exist, then simulate misses on non-repetitive prose.
  std::vector<uint32_t> base;
  for (uint32_t i = 0u; i < 40u; ++i) base.push_back(100u + (i % 20u));
  cascade.feed_tokens(base.data(), base.size());

  // 2 consecutive zero-accept misses decay EMA: 0.72 -> 0.504 -> 0.3528 (< 0.40!).
  cascade.observe_ngram_outcome(6u, 0u);
  ASSERT_NEAR(cascade.ema(), 0.504, 1e-6);
  cascade.observe_ngram_outcome(6u, 0u);
  ASSERT_NEAR(cascade.ema(), 0.3528, 1e-6);
  ASSERT_TRUE(cascade.ema() < 0.40);

  // All 3 stages MUST be silenced when EMA < 0.40 (must not spam false N-gram drafts on chat!).
  ASSERT_EQ(cascade.propose_stage0(14u).len, 0u);
  ASSERT_EQ(cascade.propose_stage15(100u, 0.90f, 14u).len, 0u);
  DraftTreeProposal t{};
  t.reset_with_root(base.back());
  (void)t.add_node(0u, 100u, 0.8f, 0.8f, DraftNodeSource::kEaglePrimary, false);
  (void)t.add_node(1u, 101u, 0.8f, 0.64f, DraftNodeSource::kEaglePrimary, false);
  (void)t.add_node(2u, 102u, 0.8f, 0.51f, DraftNodeSource::kEaglePrimary, false);
  t.finalize_topology();
  ASSERT_EQ(cascade.graft_tree_leaf(t, 16u), 0u);

  // Recovery on hits: 0.60 + full-accept hit -> 0.72 >= 0.70 unlocks Stage 0.
  cascade.reset();
  ASSERT_NEAR(cascade.ema(), 0.72, 1e-9);
  cascade.set_ema(0.60);
  cascade.observe_ngram_outcome(6u, 6u);
  ASSERT_NEAR(cascade.ema(), 0.72, 1e-6);

  // Zero steady-state heap allocations across 1,000 hot-path cascade operations!
  std::vector<uint32_t> stream(2048u);
  for (uint32_t i = 0u; i < stream.size(); ++i) stream[i] = 50u + (i % 32u);
  cascade.reset();
  cascade.feed_tokens(stream.data(), 64u);

  DraftTreeProposal hot_tree{};
  {
    ScopedAllocCounter allocs;
    for (uint32_t step = 64u; step < 1064u; ++step) {
      cascade.feed_token(stream[step]);
      const NgramProposal p0 = cascade.propose_stage0(14u);
      const NgramProposal p15 = cascade.propose_stage15(stream[step + 1u], 0.75f, 14u);
      (void)p0;
      (void)p15;
      hot_tree.reset_with_root(stream[step]);
      (void)hot_tree.add_node(0u, stream[step + 1u], 0.8f, 0.8f, DraftNodeSource::kEaglePrimary,
                              false);
      (void)hot_tree.add_node(1u, stream[step + 2u], 0.8f, 0.64f, DraftNodeSource::kEaglePrimary,
                              false);
      (void)hot_tree.add_node(2u, stream[step + 3u], 0.8f, 0.51f, DraftNodeSource::kEaglePrimary,
                              false);
      hot_tree.finalize_topology();
      const uint32_t g = cascade.graft_tree_leaf(hot_tree, 16u);
      if (g > 0u) cascade.observe_ngram_outcome(g, g);
    }
    cascade.sync_history(stream.data(), 256u);
    cascade.reset();
    ASSERT_EQ(allocs.count(), 0ULL);
  }
}

ARCJET_TEST(ngram_v18_cascade_and_tree_verify_zero_alloc_200_step_slot_switch) {
  // v1.8 T08b regression: 220-step greedy + stochastic TreeWY verify + 3-stage NgramCascade
  // across alternating multi-slot conversations (>4,096 tokens) MUST perform ZERO heap allocs!
  NgramCascade cascade;
  cascade.set_ema(0.85);

  std::vector<uint32_t> slot_a(4600u);
  for (size_t i = 0u; i < slot_a.size(); ++i) {
    slot_a[i] = 100u + static_cast<uint32_t>(i % 24u);
  }
  std::vector<uint32_t> slot_b(3200u);
  for (size_t i = 0u; i < slot_b.size(); ++i) {
    slot_b[i] = 500u + static_cast<uint32_t>(i % 20u);
  }

  std::vector<uint32_t> emitted;
  emitted.reserve(33u);

  std::array<uint32_t, kMaxTreeNodes> argmax_rows{};
  std::array<arcjet::xe::gemv::TokenSelectTopKOutput, kMaxTreeNodes> tgt_topk{};
  std::array<arcjet::xe::gemv::TokenSelectTopKOutput, kMaxTreeNodes> dummy_draft{};
  std::array<bool, kMaxTreeNodes> dummy_has_neural{};

  auto noop_root = [](MtpRootCandidates& out_root,
                      arcjet::xe::gemv::TokenSelectTopKOutput*) -> arcjet::Result<void> {
    out_root.valid = true;
    out_root.count = 1u;
    out_root.ids[0] = 101u;
    out_root.probs[0] = 0.80f;
    return arcjet::Result<void>::Ok();
  };
  auto noop_fb = [](uint32_t k, uint32_t* out_toks, uint32_t* out_n) -> arcjet::Result<void> {
    const uint32_t n = std::min<uint32_t>(k, 3u);
    for (uint32_t i = 0u; i < n; ++i) out_toks[i] = 700u + i;
    *out_n = n;
    return arcjet::Result<void>::Ok();
  };

  // Warm up cascade once before measuring steady state.
  cascade.sync_history(slot_a.data(), 4200u);

  {
    ScopedAllocCounter allocs;
    for (uint32_t step = 0u; step < 220u; ++step) {
      // Alternate between Slot A (>4,096 tokens) and Slot B every 55 steps to exercise slot switches.
      const bool use_a = ((step / 55u) & 1u) == 0u;
      const auto& hist = use_a ? slot_a : slot_b;
      const size_t len = (use_a ? 4200u : 2800u) + static_cast<size_t>(step % 55u);
      const uint32_t cur_tok = hist[len - 1u];

      V18CascadeContext cctx{};
      cctx.cur_token = cur_tok;
      cctx.history = hist.data();
      cctx.history_len = len;
      cctx.max_rem = kMaxTreeNodes;
      cctx.ngram_cascade_enabled = true;
      cctx.sampled_mode = (step & 1u) != 0u;
      cctx.sample_seed = 0x123456789ABCDEF0ULL;
      cctx.sample_pos0 = static_cast<uint32_t>(len - 1u);

      auto pres = propose_v18_cascade_tree(cctx, cascade, /*eagle3=*/nullptr, noop_root, noop_fb);
      ASSERT_TRUE(pres.ok());
      const auto& cres = pres.value();
      ASSERT_TRUE(cres.tree.active_b >= 2u);

      for (uint32_t i = 0u; i < cres.tree.active_b; ++i) {
        const uint32_t fav = (cres.tree.num_children[i] > 0u)
                                 ? cres.tree.tokens[cres.tree.children[i][0]]
                                 : (cur_tok + 1u);
        argmax_rows[i] = fav;
        tgt_topk[i].header.count = 2u;
        tgt_topk[i].candidates[0] = {10.0f, fav};
        tgt_topk[i].candidates[1] = {1.0f, fav + 1u};
      }

      if (!cctx.sampled_mode) {
        const TreeVerifyDecision dec = verify_tree_greedy(cres.tree, argmax_rows.data());
        ASSERT_TRUE(dec.commit_n >= 2u);
        emitted.assign(dec.emitted_tokens.begin(), dec.emitted_tokens.end());
      } else {
        const TreeVerifyDecision dec = verify_tree_stochastic_multicandidate(
            cres.tree, dummy_draft.data(), dummy_has_neural.data(), tgt_topk.data(),
            /*temperature=*/0.7f, /*top_p=*/0.95f, /*top_k=*/64u, cctx.sample_seed,
            cctx.sample_pos0);
        ASSERT_TRUE(dec.commit_n >= 1u);
        emitted.assign(dec.emitted_tokens.begin(), dec.emitted_tokens.end());
      }
      ASSERT_TRUE(!emitted.empty());
    }
    ASSERT_EQ(allocs.count(), 0ULL);
  }
}

ARCJET_TEST(ngram_sync_history_with_tail_parity_and_propose_into_zero_alloc) {
  // Verify bit-exact parity of `sync_history_with_tail` vs `sync_history` across empty prefix,
  // incremental extension, and multi-slot switches (>4,096 tokens), plus ZERO heap allocations
  // for `propose_v18_cascade_tree_into` (`has_tail_token=true`, raw `V18CascadeCallbacks`) and
  // full 15-token `TreeVerifyDecision::emitted_tokens` (`FixedTokenList<16>`).
  NgramCascade c_tail;
  NgramCascade c_ref;
  c_tail.set_ema(0.85);
  c_ref.set_ema(0.85);

  // Empty prefix edge case: `[tail_token]` (length 1).
  const uint32_t single_tok = 42u;
  c_tail.sync_history_with_tail(nullptr, 0u, single_tok);
  c_ref.sync_history(&single_tok, 1u);
  ASSERT_EQ(c_tail.total_tokens(), 1ULL);
  ASSERT_EQ(c_ref.total_tokens(), 1ULL);

  std::vector<uint32_t> slot_a(6000u);
  for (size_t i = 0u; i < slot_a.size(); ++i) {
    slot_a[i] = 100u + static_cast<uint32_t>(i % 24u);
  }
  std::vector<uint32_t> slot_b(3200u);
  for (size_t i = 0u; i < slot_b.size(); ++i) {
    slot_b[i] = 500u + static_cast<uint32_t>(i % 20u);
  }

  // Parity check across slot switches and incremental steps.
  for (uint32_t step = 0u; step < 60u; ++step) {
    const bool use_a = ((step / 15u) & 1u) == 0u;
    const auto& hist = use_a ? slot_a : slot_b;
    const size_t len = (use_a ? 5600u : 2800u) + static_cast<size_t>(step % 15u);
    c_tail.sync_history_with_tail(hist.data(), len - 1u, hist[len - 1u]);
    c_ref.sync_history(hist.data(), len);
    ASSERT_EQ(c_tail.total_tokens(), c_ref.total_tokens());

    const NgramProposal p0_t = c_tail.propose_stage0(14u);
    const NgramProposal p0_r = c_ref.propose_stage0(14u);
    ASSERT_EQ(p0_t.len, p0_r.len);
    ASSERT_EQ(p0_t.match_len, p0_r.match_len);
    ASSERT_EQ(p0_t.period, p0_r.period);
    for (uint32_t j = 0u; j < p0_r.len; ++j) ASSERT_EQ(p0_t.tokens[j], p0_r.tokens[j]);

    const uint32_t probe_next = hist[len];
    const NgramProposal p15_t = c_tail.propose_stage15(probe_next, 0.85f, 14u);
    const NgramProposal p15_r = c_ref.propose_stage15(probe_next, 0.85f, 14u);
    ASSERT_EQ(p15_t.len, p15_r.len);
    for (uint32_t j = 0u; j < p15_r.len; ++j) ASSERT_EQ(p15_t.tokens[j], p15_r.tokens[j]);
  }

  // Zero-alloc steady-state 250-step `propose_v18_cascade_tree_into` + full 15-token verify.
  V18CascadeResult reusable_out{};
  V18CascadeCallbacks cbs{};
  cbs.blk40_root_fn = [](void*, MtpRootCandidates& out_root,
                         arcjet::xe::gemv::TokenSelectTopKOutput*) -> arcjet::Result<void> {
    out_root.valid = true;
    out_root.count = 1u;
    out_root.ids[0] = 101u;
    out_root.probs[0] = 0.80f;
    return arcjet::Result<void>::Ok();
  };
  cbs.blk40_fallback_fn = [](void*, uint32_t k, uint32_t* out_toks,
                             uint32_t* out_n) -> arcjet::Result<void> {
    const uint32_t n = std::min<uint32_t>(k, 3u);
    for (uint32_t i = 0u; i < n; ++i) out_toks[i] = 700u + i;
    *out_n = n;
    return arcjet::Result<void>::Ok();
  };

  std::array<uint32_t, kMaxTreeNodes> argmax_rows{};
  std::vector<uint32_t> emitted;
  emitted.reserve(33u);
  uint32_t max_emitted_seen = 0u;

  {
    ScopedAllocCounter allocs;
    for (uint32_t step = 0u; step < 250u; ++step) {
      const bool use_a = ((step / 50u) & 1u) == 0u;
      const auto& hist = use_a ? slot_a : slot_b;
      const size_t pos0 = (use_a ? 5400u : 2600u) + static_cast<size_t>(step % 50u);
      const uint32_t cur_tok = hist[pos0];

      V18CascadeContext cctx{};
      cctx.cur_token = cur_tok;
      cctx.history = hist.data();
      cctx.history_len = pos0;
      cctx.has_tail_token = true;
      cctx.max_rem = kMaxTreeNodes;
      cctx.ngram_cascade_enabled = true;
      cctx.sampled_mode = false;

      auto r = propose_v18_cascade_tree_into(cctx, c_tail, /*eagle3=*/nullptr, cbs, reusable_out);
      ASSERT_TRUE(r.ok());
      ASSERT_EQ(reusable_out.stage, NgramStage::kStage0PreMtp);
      ASSERT_EQ(reusable_out.tree.active_b, 15u);

      for (uint32_t i = 0u; i < reusable_out.tree.active_b; ++i) {
        argmax_rows[i] = (reusable_out.tree.num_children[i] > 0u)
                             ? reusable_out.tree.tokens[reusable_out.tree.children[i][0]]
                             : (cur_tok + 1u);
      }
      const TreeVerifyDecision dec = verify_tree_greedy(reusable_out.tree, argmax_rows.data());
      ASSERT_EQ(dec.commit_n, 15u);
      ASSERT_EQ(dec.emitted_tokens.size(), 15u);
      max_emitted_seen = std::max<uint32_t>(max_emitted_seen, static_cast<uint32_t>(dec.emitted_tokens.size()));
      emitted.assign(dec.emitted_tokens.begin(), dec.emitted_tokens.end());
      ASSERT_EQ(emitted.size(), 15u);
    }
    ASSERT_EQ(allocs.count(), 0ULL);
  }
  ASSERT_EQ(max_emitted_seen, 15u);
}

ARCJET_TEST(ze_module_transparent_key_lookup_zero_alloc) {
  // Verify `ZeModuleCache`'s C++20 transparent `std::string_view` lookup + stack key formatting
  // allocates ZERO heap bytes on cached kernel hits (including long >15B module/kernel names).
  using KernelMap = std::unordered_map<std::string, uint64_t, arcjet::runtime::TransparentStringHash,
                                       std::equal_to<>>;
  constexpr std::array<std::pair<std::string_view, std::string_view>, 6> kPairs = {{
      {"xe_screened_lm_head", "lm_head_2lvl_stage1_bm8_kernel"},
      {"xe_screened_lm_head", "lm_head_2lvl_stage2_topk_kernel"},
      {"xe_seq_deltanet", "deltanet_fused_verify_tape_kernel"},
      {"xe_seq_qsa", "qsa_flash_compact_gqa8_split_q8g32_kernel"},
      {"xe_gemv_w4_g32", "gemv_w4_g32_small_m_hc_inject_kernel"},
      {"xe_mtp_moe", "moe_expert_union_w4_g32_verify_kernel"},
  }};

  KernelMap cache;
  cache.reserve(16u);
  for (size_t i = 0u; i < kPairs.size(); ++i) {
    std::string key(kPairs[i].first);
    key.append("::");
    key.append(kPairs[i].second);
    cache.emplace(std::move(key), static_cast<uint64_t>(0x1000u + i));
  }

  {
    ScopedAllocCounter allocs;
    char stack_buf[256];
    std::string overflow;
    for (uint32_t iter = 0u; iter < 250u; ++iter) {
      const auto& p = kPairs[iter % kPairs.size()];
      const std::string_view key = arcjet::runtime::format_kernel_cache_key(
          p.first, p.second, stack_buf, sizeof(stack_buf), overflow);
      const auto it = cache.find(key);
      ASSERT_TRUE(it != cache.end());
      ASSERT_EQ(it->second, static_cast<uint64_t>(0x1000u + (iter % kPairs.size())));
    }
    ASSERT_EQ(allocs.count(), 0ULL);
  }

  // Exact stack-buffer boundary tests: total == 256 fits on stack (0 heap allocs);
  // total == 257 overflows cleanly to `overflow_out`, and tiny caps (< 2) never underflow.
  {
    const std::string mod127(127u, 'm');
    const std::string kern127(127u, 'k');
    const std::string mod128(128u, 'm');
    std::string expected256 = mod127 + "::" + kern127;
    std::string expected257 = mod128 + "::" + kern127;
    ASSERT_EQ(expected256.size(), 256u);
    ASSERT_EQ(expected257.size(), 257u);

    char stack_buf[256];
    std::string ov256;
    {
      ScopedAllocCounter allocs;
      const std::string_view k256 = arcjet::runtime::format_kernel_cache_key(
          mod127, kern127, stack_buf, sizeof(stack_buf), ov256);
      ASSERT_EQ(k256.size(), 256u);
      ASSERT_EQ(k256, std::string_view(expected256));
      ASSERT_TRUE(ov256.empty());
      ASSERT_EQ(allocs.count(), 0ULL);
    }

    std::string ov257;
    const std::string_view k257 = arcjet::runtime::format_kernel_cache_key(
        mod128, kern127, stack_buf, sizeof(stack_buf), ov257);
    ASSERT_EQ(k257.size(), 257u);
    ASSERT_EQ(k257, std::string_view(expected257));
    ASSERT_EQ(ov257, expected257);

    // stack_cap < 2 must never underflow `stack_cap - 2u`.
    char cap1[1];
    std::string ov0, ov1;
    ASSERT_EQ(arcjet::runtime::format_kernel_cache_key("a", "b", cap1, 0u, ov0),
              std::string_view("a::b"));
    ASSERT_EQ(arcjet::runtime::format_kernel_cache_key("a", "b", cap1, 1u, ov1),
              std::string_view("a::b"));
  }

  // Overflow fallback path when caller supplies a tiny stack buffer.
  char tiny_buf[8];
  std::string overflow;
  const std::string_view ov = arcjet::runtime::format_kernel_cache_key(
      "xe_screened_lm_head", "lm_head_2lvl_stage1_bm8_kernel", tiny_buf, sizeof(tiny_buf), overflow);
  ASSERT_EQ(ov, std::string_view("xe_screened_lm_head::lm_head_2lvl_stage1_bm8_kernel"));
  ASSERT_TRUE(cache.find(ov) != cache.end());
}

ARCJET_TEST(ngram_sync_tail_non_periodic_boundary_and_prompt_lookup_gate) {
  // 1. Non-periodic history where an 8-token repeated motif spans `prefix[prefix_len - 1]` and
  //    `tail_token` strictly across the seam, ensuring `sync_history_with_tail` indexes and
  //    matches the exact cross-boundary suffix and rejects mismatched tail tokens.
  std::vector<uint32_t> non_periodic;
  non_periodic.reserve(256u);
  for (uint32_t i = 0u; i < 40u; ++i) non_periodic.push_back(1000u + i);
  // Unique motif [9001..9008] followed by unique continuation [9101..9106].
  const std::array<uint32_t, 8> motif = {9001u, 9002u, 9003u, 9004u, 9005u, 9006u, 9007u, 9008u};
  const std::array<uint32_t, 6> cont = {9101u, 9102u, 9103u, 9104u, 9105u, 9106u};
  for (uint32_t t : motif) non_periodic.push_back(t);
  for (uint32_t t : cont) non_periodic.push_back(t);
  for (uint32_t i = 0u; i < 60u; ++i) non_periodic.push_back(2000u + i);
  // Append ONLY the first 7 tokens of the motif into `prefix`; the 8th token (`9008u`) is passed
  // strictly as `tail_token`!
  for (uint32_t i = 0u; i < 7u; ++i) non_periodic.push_back(motif[i]);

  NgramCascade c_tail;
  c_tail.set_ema(0.85);
  c_tail.sync_history_with_tail(non_periodic.data(), non_periodic.size(), motif[7]);
  const NgramProposal p_hit = c_tail.propose_stage0(14u);
  ASSERT_EQ(p_hit.stage, NgramStage::kStage0PreMtp);
  ASSERT_EQ(p_hit.match_len, 8u);
  ASSERT_TRUE(p_hit.len >= 6u);
  for (uint32_t i = 0u; i < 6u; ++i) ASSERT_EQ(p_hit.tokens[i], cont[i]);

  // Changing ONLY `tail_token` breaks the boundary match immediately.
  c_tail.sync_history_with_tail(non_periodic.data(), non_periodic.size(), 9999u);
  const NgramProposal p_miss = c_tail.propose_stage0(14u);
  ASSERT_EQ(p_miss.len, 0u);

  // 2. `cfg_.prompt_lookup == false` (`v18_effective_ngram_cascade_enabled`) suppresses ALL
  //    N-gram cascade stages even with high EMA (0.90) and exact 8-token match!
  ASSERT_TRUE(v18_effective_ngram_cascade_enabled(true, true));
  ASSERT_TRUE(!v18_effective_ngram_cascade_enabled(true, false));
  ASSERT_TRUE(!v18_effective_ngram_cascade_enabled(false, true));
  ASSERT_TRUE(!v18_effective_ngram_cascade_enabled(false, false));

  c_tail.set_ema(0.90);
  V18CascadeContext ctx_off{};
  ctx_off.cur_token = motif[7];
  ctx_off.history = non_periodic.data();
  ctx_off.history_len = non_periodic.size();
  ctx_off.has_tail_token = true;
  ctx_off.max_rem = kMaxTreeNodes;
  ctx_off.ngram_cascade_enabled =
      v18_effective_ngram_cascade_enabled(/*env_enabled=*/true, /*prompt_lookup_enabled=*/false);

  V18CascadeCallbacks cbs{};
  cbs.blk40_fallback_fn = [](void*, uint32_t k, uint32_t* toks, uint32_t* n) -> arcjet::Result<void> {
    const uint32_t cnt = std::min<uint32_t>(k, 3u);
    for (uint32_t i = 0u; i < cnt; ++i) toks[i] = 5000u + i;
    *n = cnt;
    return arcjet::Result<void>::Ok();
  };
  V18CascadeResult out_off{};
  ASSERT_TRUE(propose_v18_cascade_tree_into(ctx_off, c_tail, nullptr, cbs, out_off).ok());
  ASSERT_EQ(out_off.stage, NgramStage::kNone);
  ASSERT_TRUE(!out_off.skipped_mtp_draft);
  ASSERT_TRUE(out_off.used_blk40_fallback);
  ASSERT_EQ(out_off.tree.active_b, 4u);  // Root + 3 neural blk.40 fallback tokens, 0 N-gram!
  ASSERT_EQ(out_off.proposal.ngram_nodes, 0u);
}

ARCJET_TEST(ngram_code_refactor_prompt_cold_start_8way_t23_and_recovery) {
  // 1. Simulate a 1,466-token code_refactor_inventory prompt where a common 4-gram suffix
  //    [800, 801, 802, 803] occurs 6 times across different functions (2-way tables evict the
  //    earlier full-function match!). The earliest occurrence has an exact 10-token anchor
  //    [794..803] followed by 16 unique continuation tokens [900..915].
  ASSERT_TRUE(NgramCascade::kWays >= 8u);
  NgramCascade cascade;
  ASSERT_TRUE(cascade.ema() >= cascade.config().stage0_min_ema);

  std::vector<uint32_t> prompt;
  prompt.reserve(1500u);
  // Preamble
  for (uint32_t i = 0u; i < 200u; ++i) prompt.push_back(1000u + i);
  // Target function block at offset 200: 10-token anchor [794..803] + 16 continuation [900..915].
  for (uint32_t t = 794u; t <= 803u; ++t) prompt.push_back(t);
  for (uint32_t t = 900u; t < 916u; ++t) prompt.push_back(t);
  // 5 later functions reuse the SAME 4-gram suffix [800..803] with different prefixes!
  for (uint32_t f = 0u; f < 5u; ++f) {
    for (uint32_t i = 0u; i < 220u; ++i) prompt.push_back(2000u + f * 300u + i);
    prompt.push_back(700u + f);
    prompt.push_back(800u);
    prompt.push_back(801u);
    prompt.push_back(802u);
    prompt.push_back(803u);
    for (uint32_t i = 0u; i < 10u; ++i) prompt.push_back(5000u + f * 20u + i);
  }
  while (prompt.size() < 1466u) prompt.push_back(9000u + static_cast<uint32_t>(prompt.size()));
  cascade.sync_history(prompt.data(), prompt.size());

  // Now the model starts outputting the target function: [794..803].
  std::vector<uint32_t> stream = prompt;
  for (uint32_t t = 794u; t <= 803u; ++t) stream.push_back(t);
  {
    ScopedAllocCounter allocs;
    cascade.sync_history_with_tail(stream.data(), stream.size() - 1u, stream.back());
    const NgramProposal p0 = cascade.propose_stage0(14u);
    ASSERT_EQ(allocs.count(), 0ULL);
    ASSERT_EQ(p0.stage, NgramStage::kStage0PreMtp);
    ASSERT_EQ(p0.len, 14u);
    ASSERT_TRUE(p0.match_len >= 10u);
    for (uint32_t i = 0u; i < 14u; ++i) ASSERT_EQ(p0.tokens[i], 900u + i);
  }

  // 2. T23 projected usable length ranking: an earlier prompt match with avail=14, ml=8 (proj=10)
  //    MUST beat a newer short-period tail stutter with period=2, ml=10 (proj=2)!
  cascade.reset();
  std::vector<uint32_t> t23_hist;
  const std::array<uint32_t, 8> anchor = {601u, 602u, 603u, 604u, 605u, 606u, 607u, 608u};
  for (uint32_t t : anchor) t23_hist.push_back(t);
  for (uint32_t i = 0u; i < 14u; ++i) t23_hist.push_back(6100u + i);  // full 14-tok continuation
  for (uint32_t i = 0u; i < 30u; ++i) t23_hist.push_back(7100u + i);
  // Newer occurrence of [601..608] followed by only 2 tokens [607, 608] right before tail!
  // Wait: put a 2-token gap before repeating anchor so period=10? Even sharper: construct
  // periodic [601,602,601,602,...] vs earlier prompt match with same 4-gram [601,602,601,602] -> 14 unique tokens!
  t23_hist.clear();
  const std::array<uint32_t, 8> pat = {61u, 62u, 61u, 62u, 61u, 62u, 61u, 62u};
  for (uint32_t t : pat) t23_hist.push_back(t);
  for (uint32_t i = 0u; i < 14u; ++i) t23_hist.push_back(6200u + i);  // real prompt copy!
  for (uint32_t i = 0u; i < 20u; ++i) t23_hist.push_back(7200u + i);
  // Repeating tail: 10 tokens of alternating 61,62 -> end_pos at len-2 has ml=8, period=2 (avail=2, proj=2),
  // whereas earlier prompt match has ml=8, period=40 (avail=14, proj=10)!
  for (uint32_t i = 0u; i < 5u; ++i) {
    t23_hist.push_back(61u);
    t23_hist.push_back(62u);
  }
  cascade.sync_history(t23_hist.data(), t23_hist.size());
  {
    const NgramProposal p0 = cascade.propose_stage0(14u);
    ASSERT_EQ(p0.stage, NgramStage::kStage0PreMtp);
    ASSERT_EQ(p0.len, 14u);
    for (uint32_t i = 0u; i < 14u; ++i) ASSERT_EQ(p0.tokens[i], 6200u + i);
  }

  // 3. No permanent EMA death after <think> misses: 2 misses silence all 3 stages during cooldown,
  //    then `tick_non_ngram_step()` gradually recovers EMA (and `on_phase_exit_think()` restores
  //    immediately upon `</think>`) with ZERO heap allocations!
  cascade.observe_ngram_outcome(6u, 0u);
  cascade.observe_ngram_outcome(6u, 0u);
  ASSERT_TRUE(cascade.ema() < 0.40);
  ASSERT_EQ(cascade.propose_stage0(14u).len, 0u);
  {
    ScopedAllocCounter allocs;
    // Stay silenced during cooldown (steps 1..7).
    for (uint32_t s = 0u; s < 7u; ++s) cascade.tick_non_ngram_step();
    ASSERT_TRUE(cascade.ema() < 0.40);
    // Past cooldown, EMA smoothly heals back to stage0_min_ema!
    for (uint32_t s = 0u; s < 12u; ++s) cascade.tick_non_ngram_step();
    ASSERT_TRUE(cascade.ema() >= cascade.config().stage0_min_ema);
    ASSERT_EQ(cascade.propose_stage0(14u).stage, NgramStage::kStage0PreMtp);

    // Immediate recovery on `</think>` transition.
    cascade.observe_ngram_outcome(6u, 0u);
    cascade.observe_ngram_outcome(6u, 0u);
    ASSERT_TRUE(cascade.ema() < 0.40);
    cascade.on_phase_exit_think();
    ASSERT_TRUE(cascade.ema() >= cascade.config().stage0_min_ema);
    ASSERT_EQ(allocs.count(), 0ULL);
  }
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
