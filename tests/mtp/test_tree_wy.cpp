// Ticket 45a -- TDD host unit & Monte-Carlo verification suite for:
//   1. `parse_mtp_tree_env` (`ARCJET_MTP_TREE` strict boolean operator gate)
//   2. `resolve_wide_verify_xmx` `M >= 8` fix (routing `B in {8, 12}` through 128-GRF XMX)
//   3. `PromptLookupProposer::propose_branch` confidence scoring (`score >= tau`)
//   4. `build_hybrid_candidate_tree` (Branch A neural top-2 subtree + Branch B SuffixDecoding
//      disjoint continuation + prefix-trie sibling deduplication + `EVICT` `p_1 > 0.92` collapse
//      + XMX `{8, 12}` zero-mask padding)
//   5. `plan_tree_engram_chains` (Engram Layer-2 maximal linear chain decomposition & exact
//      8-token ancestor context windows without sibling contamination)
//   6. `verify_tree_greedy` (`temp == 0` exact greedy tree walk & packed nibble paths)
//   7. `verify_tree_stochastic_multicandidate` (`temp > 0` sequential multi-candidate
//      Leviathan-Chen / SpecInfer residual rejection across mixed neural + deterministic Suffix
//      branches: analytical `TV == 0.0` and empirical Monte-Carlo `TV < 0.01`)

#include "test_harness.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

#include "mtp_runner.h"
#include "prompt_lookup.h"

using namespace arcjet;
using namespace arcjet::models::qwen4;

namespace {

void check_tree_invariants(const HybridCandidateTree& t) {
  ASSERT_TRUE(t.is_tree);
  ASSERT_TRUE(t.active_b >= 2u && t.active_b <= kMaxHybridTreeActiveNodes);
  ASSERT_TRUE(t.padded_b == 5u || t.padded_b == 6u || t.padded_b == 8u || t.padded_b == 12u);
  ASSERT_TRUE(t.active_b <= t.padded_b);

  ASSERT_EQ(static_cast<int>(t.parent[0]), -1);
  ASSERT_EQ(t.depth[0], 0u);
  ASSERT_EQ(t.ancestor_mask[0], 1u);

  for (uint32_t i = 1u; i < t.active_b; ++i) {
    const int p = static_cast<int>(t.parent[i]);
    ASSERT_TRUE(p >= 0 && static_cast<uint32_t>(p) < i);
    ASSERT_EQ(t.depth[i], static_cast<uint8_t>(t.depth[p] + 1u));
    const uint16_t expected_anc =
        static_cast<uint16_t>(t.ancestor_mask[p] | static_cast<uint16_t>(1u << i));
    ASSERT_EQ(t.ancestor_mask[i], expected_anc);
    ASSERT_EQ(static_cast<uint32_t>(__builtin_popcount(t.ancestor_mask[i])),
              static_cast<uint32_t>(t.depth[i]) + 1u);
  }

  // Padded dummy slots [active_b .. kMaxTreeNodes - 1] MUST have zero ancestor_mask and parent = -1
  for (uint32_t i = t.active_b; i < kMaxTreeNodes; ++i) {
    ASSERT_EQ(t.ancestor_mask[i], 0u);
    ASSERT_EQ(static_cast<int>(t.parent[i]), -1);
  }

  // Sibling tokens under every active node MUST be strictly distinct
  for (uint32_t u = 0u; u < t.active_b; ++u) {
    const uint32_t nc = t.num_children[u];
    for (uint32_t a = 0u; a < nc; ++a) {
      const uint32_t ca = t.children[u][a];
      ASSERT_TRUE(ca > u && ca < t.active_b);
      ASSERT_EQ(static_cast<uint32_t>(t.parent[ca]), u);
      for (uint32_t b = a + 1u; b < nc; ++b) {
        const uint32_t cb = t.children[u][b];
        ASSERT_TRUE(t.tokens[ca] != t.tokens[cb]);
      }
    }
  }

  // Verify packed 4-byte uint32_t topology matches unpacked arrays
  for (uint32_t k = 0u; k < 8u; ++k) {
    const uint32_t lo = t.packed_topo.anc_packed[k] & 0xFFFFu;
    const uint32_t hi = t.packed_topo.anc_packed[k] >> 16u;
    ASSERT_EQ(lo, static_cast<uint32_t>(t.ancestor_mask[2u * k]));
    ASSERT_EQ(hi, static_cast<uint32_t>(t.ancestor_mask[2u * k + 1u]));
  }
  for (uint32_t i = 0u; i < kMaxTreeNodes; ++i) {
    const uint32_t w = (i < 8u) ? t.packed_topo.parent_lo : t.packed_topo.parent_hi;
    const uint32_t nib = (w >> (4u * (i & 7u))) & 0xFu;
    if (i < t.active_b && t.parent[i] >= 0) {
      ASSERT_EQ(nib, static_cast<uint32_t>(t.parent[i]));
    } else {
      ASSERT_EQ(nib, 0xFu);
    }
  }
}

xe::gemv::TokenSelectTopKOutput make_topk_probs(const std::vector<double>& probs) {
  xe::gemv::TokenSelectTopKOutput out{};
  std::vector<uint32_t> order(probs.size());
  std::iota(order.begin(), order.end(), 0u);
  std::stable_sort(order.begin(), order.end(),
                   [&](uint32_t a, uint32_t b) { return probs[a] > probs[b]; });
  uint32_t cnt = 0u;
  for (uint32_t idx : order) {
    if (probs[idx] > 0.0 && cnt < xe::gemv::kTokenSelectMaxTopK) {
      out.candidates[cnt].id = idx;
      out.candidates[cnt].logit = static_cast<float>(probs[idx]);
      ++cnt;
    }
  }
  out.header.count = cnt;
  return out;
}

xe::gemv::TokenSelectTopKOutput make_target_topk_logits(const std::vector<double>& probs) {
  xe::gemv::TokenSelectTopKOutput out{};
  std::vector<uint32_t> order(probs.size());
  std::iota(order.begin(), order.end(), 0u);
  std::stable_sort(order.begin(), order.end(),
                   [&](uint32_t a, uint32_t b) { return probs[a] > probs[b]; });
  uint32_t cnt = 0u;
  for (uint32_t idx : order) {
    if (cnt < xe::gemv::kTokenSelectMaxTopK) {
      out.candidates[cnt].id = idx;
      out.candidates[cnt].logit =
          (probs[idx] > 1e-15) ? static_cast<float>(std::log(probs[idx])) : -100.0f;
      ++cnt;
    }
  }
  out.header.count = cnt;
  return out;
}

}  // namespace

ARCJET_TEST(tree_wy_env_parser_and_xmx_m8_gate) {
  {
    auto r = parse_mtp_tree_env(nullptr);
    ASSERT_TRUE(r.ok());
    ASSERT_TRUE(!r.value());
  }
  {
    auto r = parse_mtp_tree_env("");
    ASSERT_TRUE(r.ok());
    ASSERT_TRUE(!r.value());
  }
  for (const char* s : {"1", "true", "TRUE", "on", "ON"}) {
    auto r = parse_mtp_tree_env(s);
    ASSERT_TRUE(r.ok());
    ASSERT_TRUE(r.value());
  }
  for (const char* s : {"0", "false", "FALSE", "off", "OFF"}) {
    auto r = parse_mtp_tree_env(s, /*default_enabled=*/true);
    ASSERT_TRUE(r.ok());
    ASSERT_TRUE(!r.value());
  }
  for (const char* bad : {"2", "maybe", "yes_please"}) {
    auto r = parse_mtp_tree_env(bad);
    ASSERT_TRUE(!r.ok());
    ASSERT_EQ(r.error(), ErrorCode::INVALID_ARGUMENT);
  }

  // Ticket 45a fix: B=8 and B=12 hybrid trees MUST route through 128-GRF XMX!
  ASSERT_TRUE(!resolve_wide_verify_xmx(5u, 2048u, false, nullptr, nullptr));
  ASSERT_TRUE(resolve_wide_verify_xmx(8u, 2048u, false, nullptr, nullptr));
  ASSERT_TRUE(resolve_wide_verify_xmx(12u, 2048u, false, nullptr, nullptr));
}

ARCJET_TEST(tree_wy_prompt_lookup_propose_branch_confidence_scoring) {
  PromptLookupConfig cfg{};
  cfg.enabled = true;
  cfg.min_ngram = 2u;
  cfg.max_ngram = 4u;
  cfg.use_global_corpus = false;
  PromptLookupProposer proposer(cfg);

  // Feed a repeated 7-token pattern [100, 101, 102, 103, 201, 202, 203, 204, 205]
  const uint32_t seq[] = {10,  100, 101, 102, 103, 201, 202, 203, 204, 205,
                          20,  100, 101, 102, 103, 201, 202, 203, 204, 205,
                          30,  100, 101, 102};
  proposer.feed_tokens(seq, sizeof(seq) / sizeof(seq[0]));

  const SuffixBranchProposal p4 = proposer.propose_branch(/*cur_token=*/103u, /*max_len=*/5u);
  ASSERT_EQ(p4.len, 5u);
  ASSERT_EQ(p4.matched_n, 4u);
  ASSERT_TRUE(p4.score >= kTreeSuffixDefaultTau);
  ASSERT_EQ(p4.tokens[0], 201u);
  ASSERT_EQ(p4.tokens[4], 205u);

  // Noisy 2-gram with conflicting continuations -> score < tau
  proposer.clear();
  const uint32_t noisy[] = {500, 501, 601, 700, 500, 501, 602, 800, 500};
  proposer.feed_tokens(noisy, sizeof(noisy) / sizeof(noisy[0]));
  const SuffixBranchProposal p2 = proposer.propose_branch(/*cur_token=*/501u, /*max_len=*/4u);
  ASSERT_TRUE(p2.len > 0u);
  ASSERT_EQ(p2.matched_n, 2u);
  ASSERT_TRUE(p2.score < kTreeSuffixDefaultTau);

  // Ouroboros target-verified tail -> score == 1.0f
  const uint32_t tail[] = {501, 901, 902, 903, 904};
  proposer.record_verified_tail(tail, 5u);
  const SuffixBranchProposal pv = proposer.propose_branch(/*cur_token=*/501u, /*max_len=*/4u);
  ASSERT_EQ(pv.len, 4u);
  ASSERT_TRUE(std::fabs(pv.score - 1.0f) < 1e-6f);
  ASSERT_EQ(pv.tokens[0], 901u);
}

ARCJET_TEST(tree_wy_hybrid_builder_evict_dedup_and_padding) {
  const uint32_t prim[4] = {11, 12, 13, 14};
  const uint32_t sec[2] = {21, 22};
  const uint32_t suf[5] = {31, 32, 33, 34, 35};

  // 1. Full Hybrid (Branch A top-2 + Branch B Suffix -> 12 active nodes, padded_b = 12)
  {
    HybridTreeBuildInput in{};
    in.cur_token = 10u;
    in.primary_tokens = prim;
    in.primary_len = 4u;
    in.step1_p1 = 0.50f;
    in.secondary_tokens = sec;
    in.secondary_len = 2u;
    in.step1_p2 = 0.25f;  // 0.25 / 0.50 = 0.50 >= 0.18
    in.suffix_tokens = suf;
    in.suffix_len = 5u;
    in.suffix_score = 0.85f;
    const HybridCandidateTree t = build_hybrid_candidate_tree(in);
    check_tree_invariants(t);
    ASSERT_TRUE(t.has_secondary_branch);
    ASSERT_TRUE(t.has_suffix_branch);
    ASSERT_EQ(t.active_b, 12u);
    ASSERT_EQ(t.padded_b, 12u);
    ASSERT_EQ(t.num_children[0], 3u);
  }

  // 2. Branch A only (no Suffix -> 7 active nodes, padded_b = 8 with 1 zero-mask dummy node)
  {
    HybridTreeBuildInput in{};
    in.cur_token = 10u;
    in.primary_tokens = prim;
    in.primary_len = 4u;
    in.step1_p1 = 0.55f;
    in.secondary_tokens = sec;
    in.secondary_len = 2u;
    in.step1_p2 = 0.15f;  // 0.15 / 0.55 = 0.273 >= 0.18
    const HybridCandidateTree t = build_hybrid_candidate_tree(in);
    check_tree_invariants(t);
    ASSERT_TRUE(t.has_secondary_branch);
    ASSERT_TRUE(!t.has_suffix_branch);
    ASSERT_EQ(t.active_b, 7u);
    ASSERT_EQ(t.padded_b, 8u);
    ASSERT_EQ(t.ancestor_mask[7], 0u);
  }

  // 3. EVICT dynamic collapse when p_1 > 0.92 and NO disjoint Suffix branch exists
  {
    HybridTreeBuildInput in{};
    in.cur_token = 10u;
    in.primary_tokens = prim;
    in.primary_len = 4u;
    in.step1_p1 = 0.95f;
    in.secondary_tokens = sec;
    in.secondary_len = 2u;
    in.step1_p2 = 0.04f;
    // Even if Suffix matches primary[0] (not disjoint!), EVICT MUST still collapse to K=4!
    const uint32_t same_suf[4] = {11, 99, 98, 97};
    in.suffix_tokens = same_suf;
    in.suffix_len = 4u;
    in.suffix_score = 0.95f;
    const HybridCandidateTree t = build_hybrid_candidate_tree(in);
    ASSERT_TRUE(!t.is_tree);
    ASSERT_TRUE(t.evicted_to_linear);
    ASSERT_EQ(t.linear_k, 4u);
  }

  // 4. High p_1 > 0.92 WITH a disjoint high-score Suffix branch -> tree stays active (2 branches)!
  {
    HybridTreeBuildInput in{};
    in.cur_token = 10u;
    in.primary_tokens = prim;
    in.primary_len = 4u;
    in.step1_p1 = 0.95f;
    in.secondary_tokens = sec;
    in.secondary_len = 2u;
    in.step1_p2 = 0.03f;  // < 0.18 ratio -> no secondary Branch A
    in.suffix_tokens = suf;
    in.suffix_len = 4u;
    in.suffix_score = 0.90f;
    const HybridCandidateTree t = build_hybrid_candidate_tree(in);
    check_tree_invariants(t);
    ASSERT_TRUE(!t.evicted_to_linear);
    ASSERT_TRUE(!t.has_secondary_branch);
    ASSERT_TRUE(t.has_suffix_branch);
    ASSERT_EQ(t.active_b, 9u);
    ASSERT_EQ(t.padded_b, 12u);
  }

  // 5. Prefix-trie deduplication when Suffix shares prefix [21, 22] with Branch A secondary!
  {
    const uint32_t overlap_suf[4] = {21, 22, 88, 89};
    HybridTreeBuildInput in{};
    in.cur_token = 10u;
    in.primary_tokens = prim;
    in.primary_len = 4u;
    in.step1_p1 = 0.50f;
    in.secondary_tokens = sec;
    in.secondary_len = 2u;
    in.step1_p2 = 0.25f;
    in.suffix_tokens = overlap_suf;
    in.suffix_len = 4u;
    in.suffix_score = 0.80f;
    const HybridCandidateTree t = build_hybrid_candidate_tree(in);
    check_tree_invariants(t);
    ASSERT_EQ(t.num_children[0], 2u);  // Deduplicated: only 11 and 21 under root!
    ASSERT_EQ(t.active_b, 9u);         // 1 root + 4 primary + 2 secondary + 2 suffix tail [88, 89]
    ASSERT_EQ(t.padded_b, 12u);
  }
}

ARCJET_TEST(tree_wy_engram_chain_decomposition_preserves_exact_8gram_windows) {
  const uint32_t prim[4] = {11, 12, 13, 14};
  const uint32_t sec[2] = {21, 22};
  const uint32_t suf[5] = {31, 32, 33, 34, 35};
  HybridTreeBuildInput in{};
  in.cur_token = 10u;
  in.primary_tokens = prim;
  in.primary_len = 4u;
  in.step1_p1 = 0.50f;
  in.secondary_tokens = sec;
  in.secondary_len = 2u;
  in.step1_p2 = 0.25f;
  in.suffix_tokens = suf;
  in.suffix_len = 5u;
  in.suffix_score = 0.90f;
  const HybridCandidateTree t = build_hybrid_candidate_tree(in);
  check_tree_invariants(t);

  const std::vector<uint32_t> prefix = {101, 102, 103, 104, 105, 106, 107, 108, 109};
  const uint32_t pos0 = static_cast<uint32_t>(prefix.size());

  TreeEngramChainPlan plan{};
  plan_tree_engram_chains(t, prefix.data(), pos0, plan);
  ASSERT_TRUE(plan.num_chains >= 1u && plan.num_chains <= 4u);

  // Every active node i in 0..active_b-1 must be covered by exactly one chain and see the EXACT
  // same trailing up-to-8-token window as its true committed-prefix + root-to-node lineage!
  std::vector<uint32_t> seen(t.active_b, 0u);
  for (uint32_t c = 0u; c < plan.num_chains; ++c) {
    const auto& ch = plan.chains[c];
    ASSERT_TRUE(ch.count > 0u);
    for (uint32_t k = 0u; k < ch.count; ++k) {
      const uint32_t node = ch.start_node + k;
      ASSERT_TRUE(node < t.active_b);
      seen[node]++;

      // Build true lineage sequence [prefix..., root..node]
      std::vector<uint32_t> anc_rev;
      int cur = static_cast<int>(node);
      while (cur >= 0) {
        anc_rev.push_back(t.tokens[cur]);
        cur = t.parent[cur];
      }
      std::vector<uint32_t> true_seq = prefix;
      for (auto it = anc_rev.rbegin(); it != anc_rev.rend(); ++it) true_seq.push_back(*it);

      const uint32_t ctx_pos = ch.pos0 + k;
      const uint32_t win = std::min<uint32_t>(8u, static_cast<uint32_t>(true_seq.size()));
      ASSERT_TRUE(ctx_pos + 1u >= win);
      for (uint32_t w = 0u; w < win; ++w) {
        ASSERT_EQ(ch.ctx[ctx_pos + 1u - win + w], true_seq[true_seq.size() - win + w]);
      }
    }
  }
  for (uint32_t i = 0u; i < t.active_b; ++i) {
    ASSERT_EQ(seen[i], 1u);
  }
}

ARCJET_TEST(tree_wy_greedy_verifier_all_branches_and_packed_paths) {
  const uint32_t prim[4] = {11, 12, 13, 14};
  const uint32_t sec[2] = {21, 22};
  const uint32_t suf[4] = {31, 32, 33, 34};
  HybridTreeBuildInput in{};
  in.cur_token = 10u;
  in.primary_tokens = prim;
  in.primary_len = 4u;
  in.step1_p1 = 0.45f;
  in.secondary_tokens = sec;
  in.secondary_len = 2u;
  in.step1_p2 = 0.25f;
  in.suffix_tokens = suf;
  in.suffix_len = 4u;
  in.suffix_score = 0.90f;
  const HybridCandidateTree t = build_hybrid_candidate_tree(in);
  check_tree_invariants(t);
  // Node indices: 0=root(10), 1..4=prim(11..14), 5..6=sec(21..22), 7..10=suf(31..34)

  // Case A: Secondary branch full accept (0 -> 5 -> 6 -> bonus 99)
  {
    uint32_t argmax[16] = {};
    argmax[0] = 21u;
    argmax[5] = 22u;
    argmax[6] = 99u;
    const TreeVerifyDecision dec = verify_tree_greedy(t, argmax);
    ASSERT_EQ(dec.accepted_count, 2u);
    ASSERT_EQ(dec.commit_n, 3u);
    ASSERT_EQ(dec.terminal_node, 6u);
    ASSERT_TRUE(dec.accepted_secondary);
    ASSERT_TRUE(!dec.accepted_suffix);
    ASSERT_EQ(dec.emitted_tokens.size(), 3u);
    ASSERT_EQ(dec.emitted_tokens[0], 21u);
    ASSERT_EQ(dec.emitted_tokens[1], 22u);
    ASSERT_EQ(dec.emitted_tokens[2], 99u);
    ASSERT_EQ(dec.path_lo & 0xFFFu, (0u) | (5u << 4u) | (6u << 8u));
  }

  // Case B: Suffix branch partial accept (0 -> 7 -> 8 -> 9 -> bonus 77, rejecting node 10=34)
  {
    uint32_t argmax[16] = {};
    argmax[0] = 31u;
    argmax[7] = 32u;
    argmax[8] = 33u;
    argmax[9] = 77u;
    const TreeVerifyDecision dec = verify_tree_greedy(t, argmax);
    ASSERT_EQ(dec.accepted_count, 3u);
    ASSERT_EQ(dec.commit_n, 4u);
    ASSERT_EQ(dec.terminal_node, 9u);
    ASSERT_TRUE(!dec.accepted_secondary);
    ASSERT_TRUE(dec.accepted_suffix);
    ASSERT_EQ(dec.emitted_tokens.size(), 4u);
    ASSERT_EQ(dec.emitted_tokens[0], 31u);
    ASSERT_EQ(dec.emitted_tokens[1], 32u);
    ASSERT_EQ(dec.emitted_tokens[2], 33u);
    ASSERT_EQ(dec.emitted_tokens[3], 77u);
    ASSERT_EQ(dec.path_lo & 0xFFFFu, (0u) | (7u << 4u) | (8u << 8u) | (9u << 12u));
  }

  // Case C: Immediate root rejection (0 -> bonus 42)
  {
    uint32_t argmax[16] = {};
    argmax[0] = 42u;
    const TreeVerifyDecision dec = verify_tree_greedy(t, argmax);
    ASSERT_EQ(dec.accepted_count, 0u);
    ASSERT_EQ(dec.commit_n, 1u);
    ASSERT_EQ(dec.terminal_node, 0u);
    ASSERT_EQ(dec.emitted_tokens.size(), 1u);
    ASSERT_EQ(dec.emitted_tokens[0], 42u);
    ASSERT_EQ(dec.path_lo & 0xFu, 0u);
  }
}

ARCJET_TEST(tree_wy_stochastic_multicandidate_tv_zero_analytical_and_monte_carlo) {
  // Context-dependent Markov target & neural MTP distributions over V = 5 tokens (125 joint
  // 3-token sequences!) with BOTH skewed neural q != P AND a deterministic Suffix branch!
  constexpr uint32_t V = 5u;
  auto target_probs_for_ctx = [](uint32_t prev2, uint32_t prev1) -> std::vector<double> {
    std::vector<double> p(V, 0.0);
    double sum = 0.0;
    for (uint32_t v = 0u; v < V; ++v) {
      const double score =
          0.4 * std::sin(static_cast<double>((prev2 + 1u) * 7u + (prev1 + 1u) * 13u + v * 5u)) +
          ((v == ((prev1 + 1u) % V)) ? 1.15 : 0.0) +
          ((v == ((prev2 + 3u) % V)) ? 0.65 : 0.0);
      p[v] = std::exp(score);
      sum += p[v];
    }
    for (double& x : p) x /= sum;
    return p;
  };

  auto draft_probs_for_ctx = [](uint32_t prev2, uint32_t prev1) -> std::vector<double> {
    // Deliberately different / imperfect neural MTP draft distribution!
    std::vector<double> q(V, 0.0);
    double sum = 0.0;
    for (uint32_t v = 0u; v < V; ++v) {
      const double score =
          0.5 * std::cos(static_cast<double>((prev2 + 2u) * 11u + (prev1 + 1u) * 5u + v * 3u)) +
          ((v == ((prev1 + 2u) % V)) ? 0.90 : 0.0);
      q[v] = std::exp(score);
      sum += q[v];
    }
    for (double& x : q) x /= sum;
    return q;
  };

  // Exact joint 3-token probabilities P_exact(w0, w1, w2 | ctx = (1, 2))
  constexpr uint32_t init_prev2 = 1u;
  constexpr uint32_t init_prev1 = 2u;  // root cur_token = 2
  std::vector<double> exact_joint(V * V * V, 0.0);
  const auto p0 = target_probs_for_ctx(init_prev2, init_prev1);
  for (uint32_t w0 = 0u; w0 < V; ++w0) {
    const auto p1 = target_probs_for_ctx(init_prev1, w0);
    for (uint32_t w1 = 0u; w1 < V; ++w1) {
      const auto p2 = target_probs_for_ctx(w0, w1);
      for (uint32_t w2 = 0u; w2 < V; ++w2) {
        exact_joint[(w0 * V + w1) * V + w2] = p0[w0] * p1[w1] * p2[w2];
      }
    }
  }

  // Monte Carlo simulation (N = 200,000 independent trials): at each step until 3 tokens are
  // generated, draft a full hybrid tree (Branch A top-2 sampled without replacement + neural
  // depth continuations + deterministic SuffixDecoding continuation `[4, 0, 3]`) and verify with
  // `verify_tree_stochastic_multicandidate`!
  constexpr uint32_t kTrials = 200000u;
  std::vector<uint64_t> counts(V * V * V, 0ULL);
  uint64_t multi_token_steps = 0ULL;
  uint64_t secondary_accepts = 0ULL;
  uint64_t suffix_accepts = 0ULL;

  for (uint32_t trial = 0u; trial < kTrials; ++trial) {
    const uint64_t seed64 = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(trial) * 0xBF58476D1CE4E5B9ULL);
    uint32_t hist[6] = {init_prev2, init_prev1, 0, 0, 0, 0};
    uint32_t hlen = 2u;

    while (hlen < 5u) {
      const uint32_t pos0 = hlen - 1u;
      const uint32_t cur_tok = hist[hlen - 1u];
      const uint32_t prev_tok = hist[hlen - 2u];

      // Step-1 neural MTP draft distribution at root
      const xe::gemv::TokenSelectTopKOutput q_root =
          make_topk_probs(draft_probs_for_ctx(prev_tok, cur_tok));
      uint32_t p_tok0 = 0u, s_tok0 = 0u;
      float p1_top = 0.0f, p2_top = 0.0f;
      const bool has_sec = sample_tree_neural_top2_without_replacement(
          q_root, seed64, pos0, &p_tok0, &p1_top, &s_tok0, &p2_top);

      // Depth-2 & depth-3 primary continuations
      const xe::gemv::TokenSelectTopKOutput q_p1 =
          make_topk_probs(draft_probs_for_ctx(cur_tok, p_tok0));
      uint32_t p_tok1 = 0u, dummy_t = 0u;
      float dummy_p1 = 0.0f, dummy_p2 = 0.0f;
      (void)sample_tree_neural_top2_without_replacement(
          q_p1, seed64, pos0 + 1u, &p_tok1, &dummy_p1, &dummy_t, &dummy_p2, /*subseq_base=*/0x61u);

      const xe::gemv::TokenSelectTopKOutput q_p2 =
          make_topk_probs(draft_probs_for_ctx(p_tok0, p_tok1));
      uint32_t p_tok2 = 0u;
      (void)sample_tree_neural_top2_without_replacement(
          q_p2, seed64, pos0 + 2u, &p_tok2, &dummy_p1, &dummy_t, &dummy_p2, /*subseq_base=*/0x71u);

      // Depth-2 secondary continuation
      xe::gemv::TokenSelectTopKOutput q_s1{};
      uint32_t s_tok1 = 0u;
      if (has_sec) {
        q_s1 = make_topk_probs(draft_probs_for_ctx(cur_tok, s_tok0));
        (void)sample_tree_neural_top2_without_replacement(
            q_s1, seed64, pos0 + 1u, &s_tok1, &dummy_p1, &dummy_t, &dummy_p2,
            /*subseq_base=*/0x81u);
      }

      const uint32_t prim_chain[3] = {p_tok0, p_tok1, p_tok2};
      const uint32_t sec_chain[2] = {s_tok0, s_tok1};
      const uint32_t suf_chain[3] = {(cur_tok + 1u) % V, (cur_tok + 2u) % V, (cur_tok + 3u) % V};

      HybridTreeBuildInput bin{};
      bin.cur_token = cur_tok;
      bin.primary_tokens = prim_chain;
      bin.primary_len = 3u;
      bin.step1_p1 = p1_top;
      bin.secondary_tokens = has_sec ? sec_chain : nullptr;
      bin.secondary_len = has_sec ? 2u : 0u;
      bin.step1_p2 = p2_top;
      bin.suffix_tokens = suf_chain;
      bin.suffix_len = 3u;
      bin.suffix_score = 0.90f;
      bin.evict_p1_thresh = 0.99f;  // Force hybrid tree path in MC test
      bin.max_rem = 16u;

      const HybridCandidateTree tree = build_hybrid_candidate_tree(bin);
      ASSERT_TRUE(tree.is_tree);

      // Populate per-node neural draft distributions and per-node target top-K logits
      std::array<xe::gemv::TokenSelectTopKOutput, kMaxTreeNodes> node_draft_probs{};
      std::array<bool, kMaxTreeNodes> node_has_neural_draft{};
      std::array<xe::gemv::TokenSelectTopKOutput, kMaxTreeNodes> target_topk{};

      for (uint32_t i = 0u; i < tree.active_b; ++i) {
        const uint32_t tok_i = tree.tokens[i];
        const uint32_t prev_i =
            (i == 0u) ? prev_tok : tree.tokens[static_cast<uint32_t>(tree.parent[i])];
        target_topk[i] = make_target_topk_logits(target_probs_for_ctx(prev_i, tok_i));
      }
      node_draft_probs[0] = q_root;
      node_has_neural_draft[0] = true;
      for (uint32_t c = 0u; c < tree.num_children[0]; ++c) {
        const uint32_t ch = tree.children[0][c];
        if (tree.source[ch] == TreeNodeSource::kMtpPrimary) {
          node_draft_probs[ch] = q_p1;
          node_has_neural_draft[ch] = true;
          for (uint32_t c2 = 0u; c2 < tree.num_children[ch]; ++c2) {
            const uint32_t ch2 = tree.children[ch][c2];
            if (tree.source[ch2] == TreeNodeSource::kMtpPrimary) {
              node_draft_probs[ch2] = q_p2;
              node_has_neural_draft[ch2] = true;
            }
          }
        } else if (tree.source[ch] == TreeNodeSource::kMtpSecondary && has_sec) {
          node_draft_probs[ch] = q_s1;
          node_has_neural_draft[ch] = true;
        }
      }

      const TreeVerifyDecision dec = verify_tree_stochastic_multicandidate(
          tree, node_draft_probs.data(), node_has_neural_draft.data(), target_topk.data(),
          /*temperature=*/1.0f, /*top_p=*/1.0f, /*top_k=*/V, seed64, pos0);
      if (dec.emitted_tokens.size() > 1u) ++multi_token_steps;
      if (dec.accepted_secondary) ++secondary_accepts;
      if (dec.accepted_suffix) ++suffix_accepts;

      for (uint32_t tok : dec.emitted_tokens) {
        if (hlen < 5u) hist[hlen++] = tok;
      }
    }

    const uint32_t idx = (hist[2] * V + hist[3]) * V + hist[4];
    counts[idx]++;
  }

  double tv = 0.0;
  for (size_t idx = 0; idx < exact_joint.size(); ++idx) {
    const double emp = static_cast<double>(counts[idx]) / static_cast<double>(kTrials);
    tv += 0.5 * std::fabs(emp - exact_joint[idx]);
  }
  // Confirm all 3 branches actively contributed AND joint 3-token TV < 0.01!
  ASSERT_TRUE(multi_token_steps > kTrials / 2u);
  ASSERT_TRUE(secondary_accepts > 1000u);
  ASSERT_TRUE(suffix_accepts > 1000u);
  ASSERT_TRUE(tv < 0.01);
}

ARCJET_TEST(t53_compact_tree_wy_b5_and_b6) {
  // Ticket 53 (v1.4): Unpadded compact TreeWY `B in {5, 6}` controlled by
  // `ARCJET_TREE_SPEC_COMPACT_B=1` (default ON when TreeWY is enabled).
  ASSERT_TRUE(parse_tree_spec_compact_b_env(nullptr));
  ASSERT_TRUE(parse_tree_spec_compact_b_env("1"));
  ASSERT_TRUE(!parse_tree_spec_compact_b_env("0"));

  // B = 5: root + 3 primary + 1 secondary = 5 active nodes -> padded_b == 5 (0 dummy nodes!)
  {
    const uint32_t prim[3] = {10u, 11u, 12u};
    const uint32_t sec[1] = {20u};
    HybridTreeBuildInput in{};
    in.cur_token = 1u;
    in.primary_tokens = prim;
    in.primary_len = 3u;
    in.step1_p1 = 0.60f;
    in.secondary_tokens = sec;
    in.secondary_len = 1u;
    in.step1_p2 = 0.25f;
    in.compact_b = true;
    const HybridCandidateTree t = build_hybrid_candidate_tree(in);
    ASSERT_TRUE(t.is_tree);
    ASSERT_EQ(t.active_b, 5u);
    ASSERT_EQ(t.padded_b, 5u);
    check_tree_invariants(t);
  }

  // B = 6: root + 3 primary + 2 secondary = 6 active nodes -> padded_b == 6 (0 dummy nodes!)
  {
    const uint32_t prim[3] = {10u, 11u, 12u};
    const uint32_t sec[2] = {20u, 21u};
    HybridTreeBuildInput in{};
    in.cur_token = 1u;
    in.primary_tokens = prim;
    in.primary_len = 3u;
    in.step1_p1 = 0.60f;
    in.secondary_tokens = sec;
    in.secondary_len = 2u;
    in.step1_p2 = 0.25f;
    in.compact_b = true;
    const HybridCandidateTree t = build_hybrid_candidate_tree(in);
    ASSERT_TRUE(t.is_tree);
    ASSERT_EQ(t.active_b, 6u);
    ASSERT_EQ(t.padded_b, 6u);
    check_tree_invariants(t);
  }

  // Kill-switch (`compact_b = false`): B=5 still pads to 8!
  {
    const uint32_t prim[3] = {10u, 11u, 12u};
    const uint32_t sec[1] = {20u};
    HybridTreeBuildInput in{};
    in.cur_token = 1u;
    in.primary_tokens = prim;
    in.primary_len = 3u;
    in.step1_p1 = 0.60f;
    in.secondary_tokens = sec;
    in.secondary_len = 1u;
    in.step1_p2 = 0.25f;
    in.compact_b = false;
    const HybridCandidateTree t = build_hybrid_candidate_tree(in);
    ASSERT_TRUE(t.is_tree);
    ASSERT_EQ(t.active_b, 5u);
    ASSERT_EQ(t.padded_b, 8u);
    check_tree_invariants(t);
  }
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
