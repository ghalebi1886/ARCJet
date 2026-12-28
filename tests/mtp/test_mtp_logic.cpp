#include "test_harness.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <random>
#include <vector>

namespace {
thread_local bool g_logic_track_allocs = false;
thread_local uint64_t g_logic_alloc_count = 0;
}  // namespace

#if defined(__GNUC__) && !defined(__clang__)
#define ARCJET_LOGIC_TEST_NOINLINE __attribute__((noinline))
#else
#define ARCJET_LOGIC_TEST_NOINLINE
#endif

ARCJET_LOGIC_TEST_NOINLINE void* operator new(std::size_t sz) {
  if (g_logic_track_allocs) {
    ++g_logic_alloc_count;
  }
  void* p = std::malloc(sz == 0 ? 1 : sz);
  if (!p) throw std::bad_alloc();
  return p;
}
ARCJET_LOGIC_TEST_NOINLINE void operator delete(void* p) noexcept { std::free(p); }
ARCJET_LOGIC_TEST_NOINLINE void operator delete(void* p, std::size_t) noexcept { std::free(p); }
ARCJET_LOGIC_TEST_NOINLINE void* operator new[](std::size_t sz) {
  if (g_logic_track_allocs) {
    ++g_logic_alloc_count;
  }
  void* p = std::malloc(sz == 0 ? 1 : sz);
  if (!p) throw std::bad_alloc();
  return p;
}
ARCJET_LOGIC_TEST_NOINLINE void operator delete[](void* p) noexcept { std::free(p); }
ARCJET_LOGIC_TEST_NOINLINE void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

#include "decode_graph.h"
#include "mtp_runner.h"
#include "prompt_lookup.h"
#include "xe_mtp_dispatch.h"

#include <algorithm>
#include <set>

#include "arcjet/token_constraint.h"

namespace {

// Test constraint: a fixed set of banned token ids, always active. Records accepted tokens.
class BanConstraint final : public arcjet::TokenConstraint {
 public:
  explicit BanConstraint(std::set<uint32_t> banned, bool active = true)
      : banned_(std::move(banned)), active_(active) {}
  bool active() const noexcept override { return active_; }
  bool allows(uint32_t t) const noexcept override { return !active_ || banned_.count(t) == 0; }
  void accept(uint32_t t) noexcept override { accepted.push_back(t); }
  void note_refused(uint32_t t) const noexcept override { refused.push_back(t); }
  uint32_t allowed_prefix(const uint32_t* toks, uint32_t n) const noexcept override {
    for (uint32_t i = 0; i < n; ++i) {
      if (!allows(toks[i])) return i;
    }
    return n;
  }
  uint32_t propose_drafts(uint32_t*, uint32_t) const override { return 0; }
  uint32_t fallback_token() const noexcept override {
    uint32_t t = 0;
    while (banned_.count(t)) ++t;
    return t;
  }
  std::vector<uint32_t> accepted;
  mutable std::vector<uint32_t> refused;  // diagnostics hook: tokens the engine refused

 private:
  std::set<uint32_t> banned_;
  bool active_;
};

}  // namespace

ARCJET_TEST(mtp_greedy_verify_all_cases) {
  using arcjet::models::qwen4::verify_draft_greedy;

  // Draft tokens: [10, 20, 30] (K = 3), target argmaxes: [10, 20, 30, 40] (M = 4)
  {
    const std::vector<uint32_t> draft = {10, 20, 30};
    const std::vector<uint32_t> target = {10, 20, 30, 40};
    auto res = verify_draft_greedy(draft, target);
    ASSERT_EQ(res.accepted_count, 3u);
    ASSERT_EQ(res.emitted_tokens.size(), 4u);
    ASSERT_EQ(res.emitted_tokens[0], 10u);
    ASSERT_EQ(res.emitted_tokens[1], 20u);
    ASSERT_EQ(res.emitted_tokens[2], 30u);
    ASSERT_EQ(res.emitted_tokens[3], 40u);
  }

  // Reject at position 0 (accept = 0)
  {
    const std::vector<uint32_t> draft = {10, 20, 30};
    const std::vector<uint32_t> target = {99, 20, 30, 40};
    auto res = verify_draft_greedy(draft, target);
    ASSERT_EQ(res.accepted_count, 0u);
    ASSERT_EQ(res.emitted_tokens.size(), 1u);
    ASSERT_EQ(res.emitted_tokens[0], 99u);
  }

  // Reject at position 1 (accept = 1)
  {
    const std::vector<uint32_t> draft = {10, 20, 30};
    const std::vector<uint32_t> target = {10, 88, 30, 40};
    auto res = verify_draft_greedy(draft, target);
    ASSERT_EQ(res.accepted_count, 1u);
    ASSERT_EQ(res.emitted_tokens.size(), 2u);
    ASSERT_EQ(res.emitted_tokens[0], 10u);
    ASSERT_EQ(res.emitted_tokens[1], 88u);
  }

  // Reject at position 2 (accept = 2)
  {
    const std::vector<uint32_t> draft = {10, 20, 30};
    const std::vector<uint32_t> target = {10, 20, 77, 40};
    auto res = verify_draft_greedy(draft, target);
    ASSERT_EQ(res.accepted_count, 2u);
    ASSERT_EQ(res.emitted_tokens.size(), 3u);
    ASSERT_EQ(res.emitted_tokens[0], 10u);
    ASSERT_EQ(res.emitted_tokens[1], 20u);
    ASSERT_EQ(res.emitted_tokens[2], 77u);
  }
}

ARCJET_TEST(mtp_rejection_sampling_preserves_target_distribution) {
  using arcjet::models::qwen4::verify_draft_stochastic;

  // 4-token vocabulary: draft differs sharply from target.
  // Exact speculative rejection sampling must recover exact target distribution p_target!
  const uint32_t V = 4;
  const std::vector<float> p_target = {0.10f, 0.25f, 0.45f, 0.20f};
  const std::vector<float> p_draft = {0.40f, 0.30f, 0.15f, 0.15f};

  std::vector<float> target_logits(V), draft_logits(V);
  for (uint32_t i = 0; i < V; ++i) {
    target_logits[i] = std::log(p_target[i]);
    draft_logits[i] = std::log(p_draft[i]);
  }

  // Test K=1 over 20,000 trials and verify empirical distribution of first emitted token == p_target
  std::mt19937_64 rng(12345ULL);
  std::discrete_distribution<uint32_t> draft_dist(p_draft.begin(), p_draft.end());
  std::vector<uint64_t> counts(V, 0);
  const uint64_t trials = 20000;

  // Target logits for [pos0, pos1] (only pos0 matters for first emitted token)
  std::vector<float> target_all(2 * V);
  for (uint32_t i = 0; i < V; ++i) {
    target_all[i] = target_logits[i];
    target_all[V + i] = target_logits[i];
  }

  for (uint64_t t = 0; t < trials; ++t) {
    const uint32_t d0 = draft_dist(rng);
    auto res = verify_draft_stochastic({d0}, {draft_logits}, target_all.data(), V,
                                       /*temperature=*/1.0f, /*top_p=*/1.0f, /*top_k=*/0, rng);
    ASSERT_TRUE(!res.emitted_tokens.empty());
    ASSERT_TRUE(res.emitted_tokens[0] < V);
    counts[res.emitted_tokens[0]]++;
  }

  for (uint32_t i = 0; i < V; ++i) {
    const double emp = static_cast<double>(counts[i]) / static_cast<double>(trials);
    ASSERT_NEAR(emp, static_cast<double>(p_target[i]), 0.015);
  }
}

ARCJET_TEST(mtp_config_clamp_and_stats) {
  arcjet::models::qwen4::MtpConfig cfg{};
  cfg.draft_k = 3;
  ASSERT_EQ(cfg.clamped_k(), 3u);
  cfg.draft_k = 1;
  ASSERT_EQ(cfg.clamped_k(), 1u);
  cfg.draft_k = 99;
  ASSERT_EQ(cfg.clamped_k(), 4u);

  arcjet::models::qwen4::MtpStats st{};
  st.total_drafted = 30;
  st.total_accepted = 21;
  st.total_steps = 10;
  st.total_emitted = 31;
  st.k_histogram[3] = 10;
  ASSERT_NEAR(st.accept_rate(), 0.70, 1e-9);
  ASSERT_NEAR(st.avg_tokens_per_step(), 3.1, 1e-9);
  ASSERT_NEAR(st.avg_k(), 3.0, 1e-9);
}

ARCJET_TEST(mtp_adaptive_k_controller_policy_and_hysteresis) {
  using arcjet::models::qwen4::AdaptiveKController;

  // 1. High acceptance (code / JSON): starts at K=3, scales up quickly to K=4 and stays at K=4.
  // Ticket 19: pin the legacy V1 policy here; V2 per-depth policy is covered separately below.
  {
    AdaptiveKController ctrl(3u);
    ctrl.set_adaptive_v2(false);
    ASSERT_EQ(ctrl.current_k(), 3u);
    uint32_t k = ctrl.observe(3u, 3u);  // full accept #1
    ASSERT_TRUE(k == 3u || k == 4u);
    k = ctrl.observe(k, k);             // full accept #2 -> must reach K=4
    ASSERT_EQ(k, 4u);
    // Repeated high acceptance (3/4 or 4/4) keeps K=4
    for (int i = 0; i < 6; ++i) {
      k = ctrl.observe(4u, (i % 3 == 0) ? 3u : 4u);
      ASSERT_EQ(k, 4u);
    }
    ASSERT_TRUE(ctrl.ema_accept() >= 0.75);
  }

  // 2. Moderate acceptance (per-token p ~ 0.67): drops from K=3 -> K=2 and stays at K=2.
  {
    AdaptiveKController ctrl(3u);
    ctrl.set_adaptive_v2(false);
    uint32_t k = ctrl.current_k();
    for (int i = 0; i < 10; ++i) {
      k = ctrl.observe(3u, 2u);  // fixed K=3 batch, 2 accepted -> p -> 2/3
    }
    ASSERT_EQ(k, 2u);
    ASSERT_TRUE(ctrl.ema_accept() >= 0.63 && ctrl.ema_accept() <= 0.70);
  }

  // 3. Very low acceptance: drops K=3 -> 2 -> 1 -> 0 (plain decode park, Ticket 04).
  {
    AdaptiveKController ctrl(3u);
    ctrl.set_adaptive_v2(false);
    uint32_t k = ctrl.current_k();
    for (int i = 0; i < 12; ++i) {
      k = ctrl.observe(3u, 0u);  // fixed K=3 batch, 0 accepted
    }
    ASSERT_EQ(k, 0u);
    // K=0 stays parked until the periodic probe interval, then asks for one K=1 probe.
    for (uint32_t i = 0; i + 1u < AdaptiveKController::kZeroProbeInterval; ++i) {
      ASSERT_TRUE(!ctrl.should_probe_from_zero(0u));
    }
    ASSERT_TRUE(ctrl.should_probe_from_zero(0u));
    ASSERT_TRUE(!ctrl.should_probe_from_zero(0u));  // counter reset after the probe
    // A successful K=1 probe (EMA p ~ 0.30 > break-even ~0.256) resumes MTP at K=1.
    k = ctrl.observe(1u, 1u);
    ASSERT_EQ(k, 1u);
    // Sustained full acceptance then scales back up K=1 -> 2 -> 3 -> 4.
    for (int i = 0; i < 10; ++i) {
      k = ctrl.observe(k, k);
    }
    ASSERT_EQ(k, 4u);
  }

  // 3b. `allow_zero=false` keeps K >= 1 even at zero acceptance.
  {
    AdaptiveKController ctrl(3u);
    ctrl.set_adaptive_v2(false);
    ctrl.set_allow_zero(false);
    uint32_t k = ctrl.current_k();
    for (int i = 0; i < 12; ++i) {
      k = ctrl.observe(3u, 0u);
    }
    ASSERT_EQ(k, 1u);
  }

  // 4. Reset restores clean counters/counters and clamps out-of-range initial K, preserving policy.
  {
    AdaptiveKController ctrl(99u);
    ctrl.set_adaptive_v2(false);
    ASSERT_EQ(ctrl.current_k(), 4u);
    (void)ctrl.observe(4u, 0u);
    ctrl.reset(0u);
    ASSERT_EQ(ctrl.current_k(), 1u);
    ASSERT_EQ(ctrl.steps_observed(), 0u);
    ctrl.set_allow_zero(false);
    ctrl.set_long_context_policy(32768u, 2u);
    ctrl.reset(3u);
    ASSERT_EQ(ctrl.current_k(), 3u);
    ASSERT_TRUE(!ctrl.allow_zero());
    ASSERT_EQ(ctrl.effective_max_k(32768u), 2u);
    ASSERT_EQ(ctrl.effective_max_k(100u), 4u);
  }
}

ARCJET_TEST(mtp_adaptive_k_union_cost_model_caps_and_env) {
  using namespace arcjet::models::qwen4;

  // 1. Union growth U(M) = (8, 15, 23, 30, 37) for M = 1..5.
  ASSERT_EQ(adaptive_k_unique_experts(0u), 0u);
  ASSERT_EQ(adaptive_k_unique_experts(1u), 8u);
  ASSERT_EQ(adaptive_k_unique_experts(2u), 15u);
  ASSERT_EQ(adaptive_k_unique_experts(3u), 23u);
  ASSERT_EQ(adaptive_k_unique_experts(4u), 30u);
  ASSERT_EQ(adaptive_k_unique_experts(5u), 37u);

  // 2. Union-aware verify cost: calibrated against measured M=1..4 profiles + QSA context growth.
  ASSERT_NEAR(adaptive_k_verify_ms(1u, 0u), 43.85, 0.02);
  ASSERT_NEAR(adaptive_k_verify_ms(4u, 0u), 69.97, 0.02);
  ASSERT_TRUE(adaptive_k_verify_ms(1u, 0u) < adaptive_k_verify_ms(2u, 0u));
  ASSERT_TRUE(adaptive_k_verify_ms(2u, 0u) < adaptive_k_verify_ms(3u, 0u));
  ASSERT_TRUE(adaptive_k_verify_ms(3u, 0u) < adaptive_k_verify_ms(4u, 0u));
  ASSERT_TRUE(adaptive_k_verify_ms(4u, 0u) < adaptive_k_verify_ms(5u, 0u));
  ASSERT_NEAR(adaptive_k_verify_ms(1u, 32768u), 52.49, 0.05);
  ASSERT_NEAR(adaptive_k_verify_ms(1u, 65536u), 61.13, 0.05);
  ASSERT_TRUE(adaptive_k_verify_ms(5u, 65536u) > adaptive_k_verify_ms(5u, 0u));
  ASSERT_NEAR(adaptive_k_draft_ms(0u), 0.0, 1e-9);
  ASSERT_NEAR(adaptive_k_draft_ms(3u), 8.4, 1e-9);

  // 3. Expected emitted tokens E(K, p) = sum_{i=0..K} p^i.
  ASSERT_NEAR(adaptive_k_expected_tokens(0u, 0.9), 1.0, 1e-12);
  ASSERT_NEAR(adaptive_k_expected_tokens(1u, 0.9), 1.9, 1e-12);
  ASSERT_NEAR(adaptive_k_expected_tokens(2u, 0.5), 1.75, 1e-12);
  ASSERT_NEAR(adaptive_k_expected_tokens(4u, 1.0), 5.0, 1e-12);
  ASSERT_NEAR(adaptive_k_expected_tokens(3u, 0.0), 1.0, 1e-12);

  // 4. tok/ms selection (short context): K=0 below the MTP break-even p (~0.256).
  ASSERT_EQ(adaptive_k_select(0.10, 0u), 0u);
  ASSERT_EQ(adaptive_k_select(0.25, 0u), 0u);
  ASSERT_EQ(adaptive_k_select(0.30, 0u), 1u);
  ASSERT_EQ(adaptive_k_select(0.50, 0u), 1u);
  ASSERT_EQ(adaptive_k_select(0.65, 0u), 2u);
  ASSERT_EQ(adaptive_k_select(0.80, 0u), 3u);
  ASSERT_EQ(adaptive_k_select(0.90, 0u), 4u);
  AdaptiveKPolicyCaps no_zero{};
  no_zero.allow_zero = false;
  ASSERT_EQ(adaptive_k_select(0.05, 0u, AdaptiveKCostModel{}, no_zero), 1u);

  // 5. Long-context cap (default K <= 3 at/above 64K) and context-dependent K=0.
  ASSERT_EQ(adaptive_k_max_k(65535u), 4u);
  ASSERT_EQ(adaptive_k_max_k(65536u), 3u);
  ASSERT_EQ(adaptive_k_select(0.95, 65536u), 3u);  // capped at 3
  ASSERT_EQ(adaptive_k_select(0.30, 65536u), 0u);  // QSA cost makes MTP lose
  AdaptiveKPolicyCaps uncapped{};
  uncapped.long_ctx_threshold = 0u;
  ASSERT_EQ(adaptive_k_max_k(200000u, uncapped), 4u);
  ASSERT_EQ(adaptive_k_select(0.95, 65536u, AdaptiveKCostModel{}, uncapped), 4u);
  AdaptiveKPolicyCaps cap2{};
  cap2.long_ctx_max_k = 2u;
  ASSERT_EQ(adaptive_k_select(0.95, 70000u, AdaptiveKCostModel{}, cap2), 2u);

  // 6. Env parsers: safe defaults and documented overrides.
  ASSERT_TRUE(parse_adaptive_k_allow_zero_env(nullptr));
  ASSERT_TRUE(parse_adaptive_k_allow_zero_env("1"));
  ASSERT_TRUE(!parse_adaptive_k_allow_zero_env("0"));
  ASSERT_TRUE(!parse_adaptive_k_allow_zero_env("Off"));
  ASSERT_EQ(parse_adaptive_k_long_ctx_env(nullptr), 65536u);
  ASSERT_EQ(parse_adaptive_k_long_ctx_env("0"), 0u);  // disable long-context cap
  ASSERT_EQ(parse_adaptive_k_long_ctx_env("32768"), 32768u);
  ASSERT_EQ(parse_adaptive_k_long_ctx_env("abc"), 65536u);
  ASSERT_EQ(parse_adaptive_k_long_ctx_env("-1"), 65536u);
  ASSERT_EQ(parse_adaptive_k_long_max_env(nullptr), 3u);
  ASSERT_EQ(parse_adaptive_k_long_max_env("1"), 1u);
  ASSERT_EQ(parse_adaptive_k_long_max_env("4"), 4u);
  ASSERT_EQ(parse_adaptive_k_long_max_env("0"), 3u);
  ASSERT_EQ(parse_adaptive_k_long_max_env("5"), 3u);
  ASSERT_EQ(parse_adaptive_k_long_max_env("x"), 3u);

  // 7. Controller integration: long-context clamp + overrides + probe/stay-zero behavior.
  // Ticket 19: pin these legacy V1 expectations; V2 equivalents live in the mtp_t19_* tests below.
  {
    AdaptiveKController ctrl(3u);
    ctrl.set_adaptive_v2(false);
    for (int i = 0; i < 8; ++i) (void)ctrl.observe(ctrl.current_k(), ctrl.current_k(), 0u);
    ASSERT_EQ(ctrl.current_k(), 4u);
    ASSERT_EQ(ctrl.observe(ctrl.current_k(), ctrl.current_k(), 70000u), 3u);
    ASSERT_EQ(ctrl.current_k(), 3u);
    ASSERT_EQ(ctrl.effective_max_k(70000u), 3u);
  }
  {
    AdaptiveKController ctrl(3u);
    ctrl.set_adaptive_v2(false);
    ctrl.set_long_context_policy(0u, 4u);  // env override: disable cap, allow K=4 at long ctx
    for (int i = 0; i < 8; ++i) (void)ctrl.observe(ctrl.current_k(), ctrl.current_k(), 70000u);
    ASSERT_EQ(ctrl.current_k(), 4u);
  }
  {
    // Parked at K=0: a failed K=1 probe leaves it parked; a successful probe resumes K=1.
    AdaptiveKController ctrl(3u);
    ctrl.set_adaptive_v2(false);
    for (int i = 0; i < 12; ++i) (void)ctrl.observe(3u, 0u, 0u);
    ASSERT_EQ(ctrl.current_k(), 0u);
    for (uint32_t i = 0; i + 1u < AdaptiveKController::kZeroProbeInterval; ++i) {
      ASSERT_TRUE(!ctrl.should_probe_from_zero(0u));
    }
    ASSERT_TRUE(ctrl.should_probe_from_zero(0u));
    ASSERT_EQ(ctrl.observe(1u, 0u, 0u), 0u);
    for (uint32_t i = 0; i + 1u < AdaptiveKController::kZeroProbeInterval; ++i) {
      ASSERT_TRUE(!ctrl.should_probe_from_zero(0u));
    }
    ASSERT_TRUE(ctrl.should_probe_from_zero(0u));
    ASSERT_EQ(ctrl.observe(1u, 1u, 0u), 1u);
  }
}

ARCJET_TEST(mtp_nonfinite_logits_guarded) {
  using arcjet::models::qwen4::verify_draft_stochastic;
  const uint32_t V = 8;
  const float nan_v = std::numeric_limits<float>::quiet_NaN();
  const float inf_v = std::numeric_limits<float>::infinity();
  std::vector<float> draft_logits = {nan_v, 1.0f, -inf_v, 2.0f, inf_v, 0.5f, nan_v, -1.0f};
  std::vector<float> target_all(2 * V, 0.0f);
  target_all[0] = nan_v;
  target_all[3] = 3.0f;
  target_all[V + 1] = inf_v;
  target_all[V + 2] = 1.5f;
  std::mt19937_64 rng(999ULL);
  auto res = verify_draft_stochastic({3u}, {draft_logits}, target_all.data(), V,
                                     /*temperature=*/0.8f, /*top_p=*/0.9f, /*top_k=*/4, rng);
  ASSERT_TRUE(!res.emitted_tokens.empty());
  for (uint32_t tok : res.emitted_tokens) {
    ASSERT_TRUE(tok < V);
  }
}

ARCJET_TEST(prompt_lookup_longest_match_and_most_recent_priority) {
  using arcjet::models::qwen4::PromptLookupConfig;
  using arcjet::models::qwen4::PromptLookupProposer;

  PromptLookupConfig cfg{};
  cfg.enabled = true;
  cfg.min_ngram = 2u;
  cfg.max_ngram = 4u;
  cfg.min_draft = 1u;

  PromptLookupProposer proposer(cfg);
  ASSERT_TRUE(proposer.memory_bytes() > 0u);
  ASSERT_TRUE(proposer.memory_bytes() <= 4ULL * 1024ULL * 1024ULL);

  // Feed sequence containing:
  // - Early 4-gram: [10, 20, 30, 40] -> [101, 102, 103, 104]
  // - Later 3-gram: [20, 30, 40]     -> [201, 202, 203, 204]
  // - Later 2-gram: [30, 40]         -> [301, 302, 303, 304]
  // - Tail prefix:  [10, 20, 30] with cur_token = 40
  // Longest-match-first MUST pick the 4-gram [101, 102, 103, 104] over newer 3-gram & 2-gram!
  const std::vector<uint32_t> seq1 = {
      10, 20, 30, 40, 101, 102, 103, 104,
      99, 20, 30, 40, 201, 202, 203, 204,
      88, 30, 40, 301, 302, 303, 304,
      77, 10, 20, 30,
  };
  proposer.feed_tokens(seq1.data(), seq1.size());
  uint32_t out[4] = {};
  uint32_t matched_n = 0u;
  uint32_t got = proposer.propose(40u, 4u, out, &matched_n);
  ASSERT_EQ(got, 4u);
  ASSERT_EQ(matched_n, 4u);
  ASSERT_EQ(out[0], 101u);
  ASSERT_EQ(out[1], 102u);
  ASSERT_EQ(out[2], 103u);
  ASSERT_EQ(out[3], 104u);

  // Now append a NEWER 4-gram [10, 20, 30, 40] -> [401, 402, 403, 404] and query again:
  // Most-recent tie-breaking MUST pick [401, 402, 403, 404]!
  const std::vector<uint32_t> seq2 = {40, 401, 402, 403, 404, 55, 10, 20, 30};
  proposer.feed_tokens(seq2.data(), seq2.size());
  got = proposer.propose(40u, 4u, out, &matched_n);
  ASSERT_EQ(got, 4u);
  ASSERT_EQ(matched_n, 4u);
  ASSERT_EQ(out[0], 401u);
  ASSERT_EQ(out[1], 402u);
  ASSERT_EQ(out[2], 403u);
  ASSERT_EQ(out[3], 404u);

  // Query suffix [66, 20, 30] + cur=40 -> no 4-gram match, MUST fall back to 3-gram [20, 30, 40]!
  // Most recent 3-gram [20, 30, 40] is inside the newer 4-gram -> [401, 402, 403, 404].
  const std::vector<uint32_t> seq3 = {66, 20, 30};
  proposer.feed_tokens(seq3.data(), seq3.size());
  got = proposer.propose(40u, 4u, out, &matched_n);
  ASSERT_EQ(got, 4u);
  ASSERT_EQ(matched_n, 3u);
  ASSERT_EQ(out[0], 401u);

  // Query suffix [66, 67, 30] + cur=40 -> only 2-gram [30, 40] matches (most recent -> [401..]).
  const std::vector<uint32_t> seq4 = {66, 67, 30};
  proposer.feed_tokens(seq4.data(), seq4.size());
  got = proposer.propose(40u, 4u, out, &matched_n);
  ASSERT_EQ(got, 4u);
  ASSERT_EQ(matched_n, 2u);
  ASSERT_EQ(out[0], 401u);

  // Unseen suffix -> miss (0 tokens proposed).
  const std::vector<uint32_t> seq5 = {900, 901, 902};
  proposer.feed_tokens(seq5.data(), seq5.size());
  got = proposer.propose(903u, 4u, out, &matched_n);
  ASSERT_EQ(got, 0u);
  ASSERT_EQ(matched_n, 0u);
}

ARCJET_TEST(prompt_lookup_min_n_defaults_clamping_and_2_3_behavior) {
  using arcjet::models::qwen4::MtpConfig;
  using arcjet::models::qwen4::PromptLookupConfig;
  using arcjet::models::qwen4::PromptLookupProposer;

  // Defaults: PromptLookupConfig::min_ngram and MtpConfig::lookup_min_ngram both default to 3
  // (trigram matches for chat/RAG prose; 2-gram false positives remain an opt-in A/B arm).
  PromptLookupConfig def_cfg{};
  ASSERT_EQ(def_cfg.min_ngram, 3u);
  ASSERT_EQ(def_cfg.clamped_min_ngram(), 3u);
  ASSERT_EQ(def_cfg.clamped_max_ngram(), 4u);
  MtpConfig mtp_cfg{};
  ASSERT_EQ(mtp_cfg.lookup_min_ngram, 3u);
  ASSERT_EQ(mtp_cfg.lookup_max_ngram, 4u);

  // clamped_min_ngram clamps to [2,4]; clamped_max_ngram clamps to [clamped_min_ngram,4].
  PromptLookupConfig cl{};
  for (uint32_t in : {0u, 1u, 2u, 3u, 4u, 5u, 99u}) {
    const uint32_t expect = std::max<uint32_t>(2u, std::min<uint32_t>(4u, in));
    cl.min_ngram = in;
    ASSERT_EQ(cl.clamped_min_ngram(), expect);
    cl.max_ngram = 0u;
    ASSERT_EQ(cl.clamped_max_ngram(), expect);
    cl.max_ngram = 9u;
    ASSERT_EQ(cl.clamped_max_ngram(), 4u);
  }

  auto make_proposer = [](uint32_t min_n) {
    PromptLookupConfig cfg{};
    cfg.enabled = true;
    cfg.min_ngram = min_n;
    cfg.max_ngram = 4u;
    cfg.min_draft = 1u;
    return PromptLookupProposer(cfg);
  };

  // 2-gram-only repeat: [20, 21] -> [900,901,902,903], tail ends with 20 and cur=21.
  {
    const std::vector<uint32_t> hist = {10, 11, 20, 21, 900, 901, 902, 903, 77, 20};
    uint32_t out[4] = {};
    uint32_t mn = 0u;
    PromptLookupProposer p2 = make_proposer(2u);
    p2.feed_tokens(hist.data(), hist.size());
    ASSERT_EQ(p2.propose(21u, 4u, out, &mn), 4u);
    ASSERT_EQ(mn, 2u);
    ASSERT_EQ(out[0], 900u);
    ASSERT_EQ(out[3], 903u);
    // Deterministic on repeated queries.
    uint32_t out_b[4] = {};
    uint32_t mn_b = 0u;
    ASSERT_EQ(p2.propose(21u, 4u, out_b, &mn_b), 4u);
    ASSERT_EQ(mn_b, 2u);
    for (int j = 0; j < 4; ++j) ASSERT_EQ(out_b[j], out[j]);

    PromptLookupProposer p3 = make_proposer(3u);
    p3.feed_tokens(hist.data(), hist.size());
    ASSERT_EQ(p3.propose(21u, 4u, out, &mn), 0u);
    ASSERT_EQ(mn, 0u);
    PromptLookupProposer p4 = make_proposer(4u);
    p4.feed_tokens(hist.data(), hist.size());
    ASSERT_EQ(p4.propose(21u, 4u, out, &mn), 0u);
    ASSERT_EQ(mn, 0u);
    // Out-of-range config values clamp to the same behavior as 2/4.
    PromptLookupProposer p0 = make_proposer(0u);
    p0.feed_tokens(hist.data(), hist.size());
    ASSERT_EQ(p0.propose(21u, 4u, out, &mn), 4u);
    ASSERT_EQ(mn, 2u);
    PromptLookupProposer p9 = make_proposer(9u);
    p9.feed_tokens(hist.data(), hist.size());
    ASSERT_EQ(p9.propose(21u, 4u, out, &mn), 0u);
  }

  // 3-gram-only repeat: [20, 30, 40] -> [700..703], tail ends with [20,30], cur=40.
  {
    const std::vector<uint32_t> hist = {10, 20, 30, 40, 700, 701, 702, 703, 99, 20, 30};
    uint32_t out[4] = {};
    uint32_t mn = 0u;
    for (uint32_t min_n : {2u, 3u}) {
      PromptLookupProposer p = make_proposer(min_n);
      p.feed_tokens(hist.data(), hist.size());
      ASSERT_EQ(p.propose(40u, 4u, out, &mn), 4u);
      ASSERT_EQ(mn, 3u);
      ASSERT_EQ(out[0], 700u);
      ASSERT_EQ(out[3], 703u);
    }
    PromptLookupProposer p4 = make_proposer(4u);
    p4.feed_tokens(hist.data(), hist.size());
    ASSERT_EQ(p4.propose(40u, 4u, out, &mn), 0u);
    ASSERT_EQ(mn, 0u);
  }

  // 4-gram repeat still matches at every min_n (including the new default 3).
  {
    const std::vector<uint32_t> hist = {10, 20, 30, 40, 50, 800, 801, 802, 803, 99, 20, 30, 40};
    uint32_t out[4] = {};
    uint32_t mn = 0u;
    for (uint32_t min_n : {2u, 3u, 4u}) {
      PromptLookupProposer p = make_proposer(min_n);
      p.feed_tokens(hist.data(), hist.size());
      ASSERT_EQ(p.propose(50u, 4u, out, &mn), 4u);
      ASSERT_EQ(mn, 4u);
      ASSERT_EQ(out[0], 800u);
      ASSERT_EQ(out[3], 803u);
    }
  }
}

ARCJET_TEST(prompt_lookup_bounded_memory_40_turns_and_100k_tokens) {
  using arcjet::models::qwen4::PromptLookupConfig;
  using arcjet::models::qwen4::PromptLookupProposer;

  PromptLookupConfig cfg{};
  cfg.enabled = true;
  cfg.min_ngram = 3u;
  cfg.max_ngram = 4u;
  PromptLookupProposer proposer(cfg);

  const uint64_t init_bytes = proposer.memory_bytes();
  ASSERT_TRUE(init_bytes > 0u);
  ASSERT_TRUE(init_bytes <= 4ULL * 1024ULL * 1024ULL);

  // 1. 40-turn multi-turn session simulation (clear + sync growing history up to 8K tokens):
  //    memory_bytes() MUST stay constant and steady-state heap allocations MUST be 0!
  std::vector<uint32_t> history;
  history.reserve(8192u);
  for (uint32_t i = 0; i < 200u; ++i) history.push_back(100u + (i % 50u));

  uint32_t out[4] = {};
  uint32_t matched_n = 0u;

  for (uint32_t turn = 0; turn < 40u; ++turn) {
    // Grow history outside allocation tracking (simulating server prompt buffer)
    for (uint32_t j = 0; j < 180u; ++j) {
      history.push_back(500u + ((turn * 31u + j * 7u) % 2048u));
    }
    g_logic_alloc_count = 0u;
    g_logic_track_allocs = true;
    proposer.clear();
    proposer.sync_to_history(history.data(), history.size());
    (void)proposer.propose(history.back(), 4u, out, &matched_n);
    g_logic_track_allocs = false;
    ASSERT_EQ(g_logic_alloc_count, 0u);
    ASSERT_EQ(proposer.memory_bytes(), init_bytes);
  }

  // 2. Continuous 550,000-token stream (> 524,288 ring capacity) without clear(): ring wraps
  //    cleanly, evicted old n-grams never produce false matches, recent n-grams still hit,
  //    ZERO heap allocations!
  proposer.clear();
  const std::vector<uint32_t> sentinel_old = {70001u, 70002u, 70003u, 70004u, 70005u, 70006u};
  g_logic_alloc_count = 0u;
  g_logic_track_allocs = true;
  proposer.feed_tokens(sentinel_old.data(), sentinel_old.size());
  for (uint32_t i = 0; i < 550000u; ++i) {
    proposer.feed_token(1000u + (i % 4096u));
  }
  // Old sentinel was evicted > 524K tokens ago -> MUST NOT match!
  proposer.feed_token(70001u);
  proposer.feed_token(70002u);
  proposer.feed_token(70003u);
  uint32_t got_old = proposer.propose(70004u, 4u, out, &matched_n);

  // Recent pattern inside ring window -> MUST match!
  const uint32_t recent[8] = {80001u, 80002u, 80003u, 80004u, 80005u, 80006u, 80007u, 80008u};
  proposer.feed_tokens(recent, 8u);
  proposer.feed_token(99999u);
  proposer.feed_token(80001u);
  proposer.feed_token(80002u);
  proposer.feed_token(80003u);
  uint32_t got_recent = proposer.propose(80004u, 4u, out, &matched_n);
  g_logic_track_allocs = false;

  ASSERT_EQ(g_logic_alloc_count, 0u);
  ASSERT_EQ(proposer.memory_bytes(), init_bytes);
  ASSERT_EQ(got_old, 0u);
  ASSERT_EQ(got_recent, 4u);
  ASSERT_EQ(matched_n, 4u);
  ASSERT_EQ(out[0], 80005u);
  ASSERT_EQ(out[1], 80006u);
  ASSERT_EQ(out[2], 80007u);
  ASSERT_EQ(out[3], 80008u);
  ASSERT_TRUE(proposer.work_ns() > 0u);
}

ARCJET_TEST(prompt_lookup_runtime_toggle_and_reject_backoff) {
  using arcjet::models::qwen4::PromptLookupConfig;
  using arcjet::models::qwen4::PromptLookupProposer;

  PromptLookupConfig cfg{};
  cfg.enabled = false;
  cfg.min_ngram = 2u;
  cfg.max_ngram = 4u;
  PromptLookupProposer proposer(cfg);

  const std::vector<uint32_t> seq = {1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3};
  proposer.feed_tokens(seq.data(), seq.size());
  uint32_t out[4] = {};
  uint32_t matched_n = 99u;
  // Disabled -> must propose 0 tokens
  ASSERT_EQ(proposer.propose(4u, 4u, out, &matched_n), 0u);
  ASSERT_EQ(matched_n, 0u);

  // Re-enable at runtime -> immediately hits 4-gram [1, 2, 3, 4] -> [5, 6, 7, 8]
  cfg.enabled = true;
  proposer.set_config(cfg);
  ASSERT_EQ(proposer.propose(4u, 4u, out, &matched_n), 4u);
  ASSERT_EQ(matched_n, 4u);
  ASSERT_EQ(out[0], 5u);

  // Adaptive reject backoff: a 2-gram false positive (accepted=0) puts n=2 into cooldown,
  // while n=4 remains unaffected; ticking fallback steps restores n=2.
  const std::vector<uint32_t> seq2 = {50, 51, 52, 53, 54, 55, 60, 50};
  proposer.clear();
  proposer.feed_tokens(seq2.data(), seq2.size());
  ASSERT_EQ(proposer.propose(51u, 4u, out, &matched_n), 4u);
  ASSERT_EQ(matched_n, 2u);
  proposer.observe_outcome(2u, 4u, 0u);
  ASSERT_EQ(proposer.propose(51u, 4u, out, &matched_n), 0u);
  for (int i = 0; i < 16; ++i) proposer.tick_fallback_step();
  ASSERT_EQ(proposer.propose(51u, 4u, out, &matched_n), 4u);
  ASSERT_EQ(matched_n, 2u);
}

ARCJET_TEST(prompt_lookup_stochastic_deterministic_draft_preserves_target_distribution) {
  using arcjet::models::qwen4::verify_draft_stochastic_deterministic;

  const uint32_t V = 4;
  const std::vector<float> p_target = {0.10f, 0.25f, 0.45f, 0.20f};
  std::vector<float> target_all(2 * V);
  for (uint32_t i = 0; i < V; ++i) {
    target_all[i] = std::log(p_target[i]);
    target_all[V + i] = std::log(p_target[i]);
  }

  // Test deterministic point-mass draft proposals cycling through all tokens (even low-prob ones!):
  // Exact rejection sampling MUST still recover p_target identically!
  std::mt19937_64 rng(54321ULL);
  std::vector<uint64_t> counts(V, 0);
  const uint64_t trials = 20000;
  for (uint64_t t = 0; t < trials; ++t) {
    const uint32_t d0 = static_cast<uint32_t>(t % V);
    auto res = verify_draft_stochastic_deterministic({d0}, target_all.data(), V,
                                                     /*temperature=*/1.0f, /*top_p=*/1.0f,
                                                     /*top_k=*/0u, rng);
    ASSERT_TRUE(!res.emitted_tokens.empty());
    ASSERT_TRUE(res.emitted_tokens[0] < V);
    counts[res.emitted_tokens[0]]++;
  }
  for (uint32_t i = 0; i < V; ++i) {
    const double emp = static_cast<double>(counts[i]) / static_cast<double>(trials);
    ASSERT_NEAR(emp, static_cast<double>(p_target[i]), 0.015);
  }
}

// Ticket 13: a cheaper draft-only head (4-bit shadow or vocab-pruned) only changes the draft
// distribution q. Because the draft token is sampled from exactly the q used in the acceptance
// math, the emitted distribution must still equal the (filtered) target distribution p.
ARCJET_TEST(mtp_shadow_and_pruned_draft_head_preserve_sampled_target_distribution) {
  using arcjet::models::qwen4::sample_draft_token;
  using arcjet::models::qwen4::verify_draft_stochastic;

  constexpr uint32_t V = 64;
  constexpr uint32_t kPruned = 40;  // pruned draft vocabulary: ids [0, 40) only
  const float temperature = 0.8f;
  const float top_p = 0.95f;
  const uint32_t top_k = 20u;

  std::mt19937_64 init_rng(1313ULL);
  std::normal_distribution<float> nd(0.0f, 1.5f);
  std::normal_distribution<float> noise(0.0f, 0.35f);  // stand-in for 4-bit head error
  std::vector<float> target_all(2u * V);
  for (uint32_t i = 0; i < V; ++i) target_all[i] = nd(init_rng);
  // Put real target mass outside the pruned subset so q(t) = 0 < p(t) is exercised.
  target_all[50] = 3.0f;
  target_all[61] = 2.6f;
  for (uint32_t i = 0; i < V; ++i) target_all[V + i] = target_all[i];

  std::vector<float> shadow_logits(V);
  for (uint32_t i = 0; i < V; ++i) shadow_logits[i] = target_all[i] + noise(init_rng);
  const std::vector<float> pruned_logits(shadow_logits.begin(), shadow_logits.begin() + kPruned);

  constexpr uint64_t kTrials = 120000;
  // Reference: direct sampling from the filtered target distribution.
  std::vector<double> ref(V, 0.0);
  {
    std::mt19937_64 rng(99ULL);
    for (uint64_t t = 0; t < kTrials; ++t) {
      const uint32_t tok = sample_draft_token(target_all.data(), V, temperature, top_p, top_k, rng);
      ASSERT_TRUE(tok < V);
      ref[tok] += 1.0 / static_cast<double>(kTrials);
    }
  }

  for (int variant = 0; variant < 2; ++variant) {
    const std::vector<float>& dl = (variant == 0) ? shadow_logits : pruned_logits;
    const uint32_t dn = static_cast<uint32_t>(dl.size());
    std::mt19937_64 rng(4242ULL + static_cast<uint64_t>(variant));
    std::vector<double> emp(V, 0.0);
    uint64_t accepted = 0;
    for (uint64_t t = 0; t < kTrials; ++t) {
      const uint32_t d0 = sample_draft_token(dl.data(), dn, temperature, top_p, top_k, rng);
      ASSERT_TRUE(d0 < dn);  // a pruned head never proposes ids outside its subset
      auto res = verify_draft_stochastic({d0}, {dl}, target_all.data(), V, temperature, top_p,
                                         top_k, rng);
      ASSERT_TRUE(!res.emitted_tokens.empty());
      ASSERT_TRUE(res.emitted_tokens[0] < V);
      accepted += res.accepted_count;
      emp[res.emitted_tokens[0]] += 1.0 / static_cast<double>(kTrials);
    }
    double tv = 0.0;
    for (uint32_t i = 0; i < V; ++i) tv += 0.5 * std::fabs(emp[i] - ref[i]);
    std::printf("[T13] sampled draft head variant=%s accept=%.3f TV(emitted, target)=%.4f\n",
                variant == 0 ? "shadow-noise" : "pruned-vocab",
                static_cast<double>(accepted) / static_cast<double>(kTrials), tv);
    ASSERT_TRUE(tv < 0.02);
    // Tokens outside the pruned subset are still emitted at their target rate (via residual).
    ASSERT_NEAR(emp[50], ref[50], 0.01);
  }
}

ARCJET_TEST(constrained_greedy_verify_is_identical_when_nothing_is_refused) {
  using namespace arcjet::models::qwen4;
  const uint32_t V = 8;
  const std::vector<float> logits(5 * V, 0.0f);
  uint32_t row_fetches = 0;
  RowLogitsFn fetch = [&](uint32_t r) {
    ++row_fetches;
    return logits.data() + static_cast<size_t>(r) * V;
  };
  const std::vector<std::vector<uint32_t>> drafts = {{1, 2, 3}, {1, 5, 3}, {4, 2, 3}, {1, 2, 3, 6}};
  const std::vector<std::vector<uint32_t>> targets = {{1, 2, 3, 7}, {1, 2, 3, 7}, {1, 2, 3, 7},
                                                      {1, 2, 3, 6, 0}};
  for (size_t c = 0; c < drafts.size(); ++c) {
    BanConstraint none({});
    std::vector<uint32_t> got;
    const uint32_t acc = verify_draft_greedy_constrained(
        drafts[c].data(), static_cast<uint32_t>(drafts[c].size()), targets[c].data(), V, none,
        fetch, got);
    const auto ref = verify_draft_greedy(drafts[c], targets[c]);
    ASSERT_EQ(acc, ref.accepted_count);
    ASSERT_TRUE(got == ref.emitted_tokens);
    ASSERT_TRUE(none.accepted == ref.emitted_tokens);
  }
  ASSERT_EQ(row_fetches, 0u);  // zero mask cost on valid output
}

ARCJET_TEST(constrained_stochastic_verify_reports_the_refused_candidate_once_per_row) {
  using namespace arcjet::models::qwen4;
  const uint32_t V = 5;
  std::vector<float> target(2 * V);
  const std::vector<double> w = {6.0, 3.0, 1.0, 0.5, 0.25};
  for (uint32_t i = 0; i < V; ++i) target[i] = target[V + i] = static_cast<float>(std::log(w[i]));
  std::mt19937_64 rng(5);
  BanConstraint ban({0});
  (void)verify_draft_stochastic_deterministic({1u}, target.data(), V, 1.0f, 1.0f, 2u, rng, &ban);
  ASSERT_TRUE(!ban.refused.empty());
  for (uint32_t t : ban.refused) ASSERT_EQ(t, 0u);
  // Nothing refused -> the hook is never called (valid output pays nothing).
  BanConstraint none({});
  std::mt19937_64 rng2(5);
  (void)verify_draft_stochastic_deterministic({1u}, target.data(), V, 1.0f, 1.0f, 2u, rng2, &none);
  ASSERT_TRUE(none.refused.empty());
}

ARCJET_TEST(constrained_greedy_verify_redraws_only_the_refused_row) {
  using namespace arcjet::models::qwen4;
  const uint32_t V = 8;
  std::vector<float> logits(4 * V, -1.0f);
  // Row 1: argmax 5 (banned); next best allowed is 6, then 2.
  logits[1 * V + 5] = 9.0f;
  logits[1 * V + 6] = 4.0f;
  logits[1 * V + 2] = 3.0f;
  std::vector<uint32_t> fetched;
  RowLogitsFn fetch = [&](uint32_t r) {
    fetched.push_back(r);
    return logits.data() + static_cast<size_t>(r) * V;
  };
  BanConstraint ban({5});
  const uint32_t draft[3] = {1, 5, 3};  // the draft agrees with the (refused) argmax
  const uint32_t target[4] = {1, 5, 3, 7};
  std::vector<uint32_t> got;
  uint64_t redraws = 0;
  const uint32_t acc = verify_draft_greedy_constrained(draft, 3, target, V, ban, fetch, got, &redraws);
  ASSERT_EQ(acc, 1u);
  ASSERT_TRUE(got == (std::vector<uint32_t>{1, 6}));
  ASSERT_TRUE(ban.accepted == got);
  ASSERT_TRUE(fetched == std::vector<uint32_t>{1});
  ASSERT_EQ(redraws, uint64_t{1});
  // The diagnostics hook saw exactly the refused argmax, once.
  ASSERT_TRUE(ban.refused == std::vector<uint32_t>{5});
}

ARCJET_TEST(constrained_stochastic_verify_identical_rng_when_nothing_refused) {
  using namespace arcjet::models::qwen4;
  const uint32_t V = 6;
  std::vector<float> target(3 * V);
  for (uint32_t i = 0; i < 3 * V; ++i) target[i] = 0.3f * static_cast<float>((i * 7) % 5);
  for (int trial = 0; trial < 500; ++trial) {
    std::mt19937_64 a(1000 + trial), b(1000 + trial);
    const std::vector<uint32_t> d = {static_cast<uint32_t>(trial % V), 2u};
    BanConstraint inactive({0, 1, 2, 3}, /*active=*/false);
    auto r1 = verify_draft_stochastic_deterministic(d, target.data(), V, 0.8f, 0.9f, 4u, a);
    auto r2 = verify_draft_stochastic_deterministic(d, target.data(), V, 0.8f, 0.9f, 4u, b,
                                                    &inactive);
    ASSERT_TRUE(r1.emitted_tokens == r2.emitted_tokens);
    ASSERT_TRUE(inactive.accepted == r2.emitted_tokens);
    ASSERT_EQ(a(), b());
  }
}

ARCJET_TEST(constrained_stochastic_verify_matches_masked_target_distribution) {
  using namespace arcjet::models::qwen4;
  // Row distribution p over V=5 with top_k=2: tokens 0 (0.5 logit-share) and 1 survive.
  // Token 0 is banned. Constrained target = p(1) + p(0) * q, where q = top-2 over ALLOWED tokens
  // (mask before shaping) = renormalized {1, 2}.
  const uint32_t V = 5;
  const std::vector<double> w = {6.0, 3.0, 1.0, 0.5, 0.25};
  std::vector<float> target(2 * V);
  for (uint32_t i = 0; i < V; ++i) {
    target[i] = static_cast<float>(std::log(w[i]));
    target[V + i] = target[i];
  }
  const double p0 = 6.0 / 9.0, p1 = 3.0 / 9.0;
  const double q1 = 3.0 / 4.0, q2 = 1.0 / 4.0;
  const std::vector<double> expect = {0.0, p1 + p0 * q1, p0 * q2, 0.0, 0.0};
  std::mt19937_64 rng(777);
  std::vector<uint64_t> counts(V, 0);
  const uint64_t trials = 60000;
  for (uint64_t t = 0; t < trials; ++t) {
    BanConstraint ban({0});
    const uint32_t d0 = static_cast<uint32_t>(t % 3);  // includes the banned token as a draft
    auto res = verify_draft_stochastic_deterministic({d0}, target.data(), V, 1.0f, 1.0f, 2u, rng,
                                                     &ban);
    ASSERT_TRUE(!res.emitted_tokens.empty());
    for (uint32_t tk : res.emitted_tokens) ASSERT_TRUE(tk != 0u);
    counts[res.emitted_tokens[0]]++;
  }
  for (uint32_t i = 0; i < V; ++i) {
    ASSERT_NEAR(static_cast<double>(counts[i]) / static_cast<double>(trials), expect[i], 0.01);
  }
}

ARCJET_TEST(masked_argmax_skips_refused_and_falls_back_when_nothing_finite) {
  using namespace arcjet::models::qwen4;
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float ninf = -std::numeric_limits<float>::infinity();
  const std::vector<float> l = {1.0f, 5.0f, 5.0f, nan, 4.0f};
  BanConstraint ban({1});
  ASSERT_EQ(masked_argmax(l.data(), 5, ban), 2u);  // tie at 5.0 -> lowest allowed id
  BanConstraint ban2({0, 1, 2, 4});
  const std::vector<float> l2 = {1.0f, 5.0f, 5.0f, ninf, 4.0f};
  ASSERT_EQ(masked_argmax(l2.data(), 5, ban2), ban2.fallback_token());
}

namespace {

// Ticket 19: constraint whose canonical continuation is / is not the only token the mask admits.
class ForcedDraftConstraint final : public arcjet::TokenConstraint {
 public:
  ForcedDraftConstraint(std::vector<uint32_t> drafts, bool unique, bool active = true)
      : drafts_(std::move(drafts)), unique_(unique), active_(active) {}
  bool active() const noexcept override { return active_; }
  bool allows(uint32_t t) const noexcept override { return t < 64u; }
  void accept(uint32_t) noexcept override {}
  uint32_t allowed_prefix(const uint32_t* toks, uint32_t n) const noexcept override {
    for (uint32_t i = 0; i < n; ++i) {
      if (!allows(toks[i])) return i;
    }
    return n;
  }
  uint32_t propose_drafts(uint32_t* out, uint32_t max_tokens) const override {
    uint32_t n = 0;
    for (uint32_t t : drafts_) {
      if (n == max_tokens) break;
      out[n++] = t;
    }
    return n;
  }
  bool drafts_are_forced() const noexcept override { return unique_; }
  uint32_t fallback_token() const noexcept override { return 0u; }

 private:
  std::vector<uint32_t> drafts_;
  bool unique_;
  bool active_;
};

}  // namespace

ARCJET_TEST(t19_grammar_forced_drafts_are_used_only_when_the_continuation_is_unique) {
  using arcjet::models::qwen4::pick_grammar_forced_drafts;
  uint32_t drafts[8] = {};
  bool forced = true;

  // 1. Ambiguous continuation: the canonical guess must NOT displace prompt lookup / neural MTP.
  ForcedDraftConstraint guess({7u, 8u}, /*unique=*/false);
  ASSERT_EQ(pick_grammar_forced_drafts(guess, 16u, drafts, 8u, &forced), 0u);
  ASSERT_TRUE(!forced);

  // 2. Unique continuation (point mass): take it, even as a single token.
  ForcedDraftConstraint unique({7u}, /*unique=*/true);
  ASSERT_EQ(pick_grammar_forced_drafts(unique, 16u, drafts, 8u, &forced), 1u);
  ASSERT_TRUE(forced);
  ASSERT_EQ(drafts[0], 7u);

  // 3. Out-of-vocabulary draft ids are refused (the engine would index past the logits row).
  ForcedDraftConstraint oov({99u}, /*unique=*/true);
  ASSERT_EQ(pick_grammar_forced_drafts(oov, 16u, drafts, 8u, &forced), 0u);
  ASSERT_TRUE(!forced);

  // 4. Dormant constraint: nothing forced.
  ForcedDraftConstraint dormant({7u}, /*unique=*/true, /*active=*/false);
  ASSERT_EQ(pick_grammar_forced_drafts(dormant, 16u, drafts, 8u, &forced), 0u);
  ASSERT_TRUE(!forced);

  // 5. Nothing to propose.
  ForcedDraftConstraint none({}, /*unique=*/true);
  ASSERT_EQ(pick_grammar_forced_drafts(none, 16u, drafts, 8u, &forced), 0u);
  ASSERT_TRUE(!forced);
}

// Ticket 21: per-depth draft/accept telemetry. Depth d counts one draft whenever the step
// drafted at least d tokens and one accept whenever at least d drafts were accepted, so
// sum(depth_drafted) == total_drafted and sum(depth_accepted) == total_accepted always holds.
ARCJET_TEST(mtp_per_depth_acceptance_counters) {
  using arcjet::models::qwen4::accumulate_mtp_depth_stats;
  using arcjet::models::qwen4::format_mtp_depth_telemetry;
  using arcjet::models::qwen4::MtpStats;

  MtpStats st{};
  ASSERT_EQ(st.depth_drafted[1], 0u);
  ASSERT_EQ(st.depth_accepted[1], 0u);

  // Known accept pattern (K, accepted) per step:
  //   step 1: K=3 accepted=3  -> d1,d2,d3 drafted+accepted
  //   step 2: K=3 accepted=1  -> d1,d2,d3 drafted; only d1 accepted
  //   step 3: K=2 accepted=0  -> d1,d2 drafted; nothing accepted
  //   step 4: K=4 accepted=2  -> d1..d4 drafted; d1,d2 accepted
  struct Step {
    uint32_t k;
    uint32_t accepted;
  };
  const Step steps[] = {{3u, 3u}, {3u, 1u}, {2u, 0u}, {4u, 2u}};
  for (const Step& s : steps) {
    accumulate_mtp_depth_stats(st, s.k, s.accepted);
    st.total_steps++;
    st.total_drafted += s.k;
    st.total_accepted += s.accepted;
  }

  // Expected per-depth (drafted, accepted):
  //   d1: drafted 4 (all steps), accepted 3 (steps 1, 2, 4)
  //   d2: drafted 4 (all steps), accepted 2 (steps 1, 4)
  //   d3: drafted 3 (steps 1, 2, 4), accepted 1 (step 1)
  //   d4: drafted 1 (step 4), accepted 0
  ASSERT_EQ(st.depth_drafted[1], 4u);
  ASSERT_EQ(st.depth_accepted[1], 3u);
  ASSERT_EQ(st.depth_drafted[2], 4u);
  ASSERT_EQ(st.depth_accepted[2], 2u);
  ASSERT_EQ(st.depth_drafted[3], 3u);
  ASSERT_EQ(st.depth_accepted[3], 1u);
  ASSERT_EQ(st.depth_drafted[4], 1u);
  ASSERT_EQ(st.depth_accepted[4], 0u);
  // Index 0 is unused and must stay zero.
  ASSERT_EQ(st.depth_drafted[0], 0u);
  ASSERT_EQ(st.depth_accepted[0], 0u);

  // The per-depth sums must reproduce the existing aggregate counters exactly.
  uint64_t sum_drafted = 0, sum_accepted = 0;
  for (uint32_t d = 1; d <= 4; ++d) {
    sum_drafted += st.depth_drafted[d];
    sum_accepted += st.depth_accepted[d];
  }
  ASSERT_EQ(sum_drafted, st.total_drafted);
  ASSERT_EQ(sum_accepted, st.total_accepted);
  ASSERT_EQ(sum_drafted, 12u);
  ASSERT_EQ(sum_accepted, 6u);

  // Out-of-range K / accepted must clamp instead of writing past the arrays.
  accumulate_mtp_depth_stats(st, 9u, 9u);
  ASSERT_EQ(st.depth_drafted[1], 5u);
  ASSERT_EQ(st.depth_drafted[4], 2u);
  ASSERT_EQ(st.depth_accepted[4], 1u);

  // Formatter shape: "depth=[d1 a/b pct%, ...]" up to the deepest drafted depth only.
  const std::string s = format_mtp_depth_telemetry(st);
  ASSERT_TRUE(s.find("depth=[d1 4/5 80.0%") != std::string::npos);
  ASSERT_TRUE(s.find("d2 3/5 60.0%") != std::string::npos);
  ASSERT_TRUE(s.find("d3 2/4 50.0%") != std::string::npos);
  ASSERT_TRUE(s.find("d4 1/2 50.0%") != std::string::npos);

  // Allocation-free overload used by the server request log: same text, truncated safely.
  char buf[256];
  format_mtp_depth_telemetry(st, buf, sizeof(buf));
  ASSERT_EQ(std::string(buf), s);
  char tiny[8];
  format_mtp_depth_telemetry(st, tiny, sizeof(tiny));
  ASSERT_TRUE(std::strlen(tiny) < sizeof(tiny));

  // A fresh stats block formats as an empty depth list (no MTP steps ran).
  const MtpStats empty{};
  ASSERT_EQ(format_mtp_depth_telemetry(empty), std::string("depth=[]"));
}

// ============================================================================
// Ticket 21 -- KV-only MTP prompt pass: host-side decision helpers
// ============================================================================
//
// Slot convention under test (read from the decode path, mtp_runner.cpp record_draft_greedy_graph):
// a draft step writes MTP KV slot `s` from the Backbone hidden state AT position `s` and the
// embedding of the token AT position `s + 1` (the first draft after a prefill of N tokens writes
// slot N - 1 from hidden[N - 1] and the first generated token, token N).

ARCJET_TEST(mtp_prompt_kv_env_parsing) {
  using arcjet::models::qwen4::MtpPromptKvEnv;
  using arcjet::models::qwen4::mtp_prompt_kv_resolve;
  using arcjet::models::qwen4::parse_mtp_prompt_kv_env;

  ASSERT_TRUE(parse_mtp_prompt_kv_env(nullptr) == MtpPromptKvEnv::Unset);
  ASSERT_TRUE(parse_mtp_prompt_kv_env("") == MtpPromptKvEnv::Unset);
  ASSERT_TRUE(parse_mtp_prompt_kv_env("1") == MtpPromptKvEnv::On);
  ASSERT_TRUE(parse_mtp_prompt_kv_env("true") == MtpPromptKvEnv::On);
  ASSERT_TRUE(parse_mtp_prompt_kv_env("on") == MtpPromptKvEnv::On);
  ASSERT_TRUE(parse_mtp_prompt_kv_env("0") == MtpPromptKvEnv::Off);
  ASSERT_TRUE(parse_mtp_prompt_kv_env("false") == MtpPromptKvEnv::Off);
  ASSERT_TRUE(parse_mtp_prompt_kv_env("off") == MtpPromptKvEnv::Off);
  // No trimming, no case folding, nothing "close enough": a typo must not silently enable it.
  ASSERT_TRUE(parse_mtp_prompt_kv_env("yes") == MtpPromptKvEnv::Invalid);
  ASSERT_TRUE(parse_mtp_prompt_kv_env(" 1") == MtpPromptKvEnv::Invalid);
  ASSERT_TRUE(parse_mtp_prompt_kv_env("ON") == MtpPromptKvEnv::Invalid);
  ASSERT_TRUE(parse_mtp_prompt_kv_env("2") == MtpPromptKvEnv::Invalid);

  // Resolution: only Unset follows the compiled-in default; Invalid always fails closed (off).
  ASSERT_TRUE(!mtp_prompt_kv_resolve(MtpPromptKvEnv::Unset, false));
  ASSERT_TRUE(mtp_prompt_kv_resolve(MtpPromptKvEnv::Unset, true));
  ASSERT_TRUE(mtp_prompt_kv_resolve(MtpPromptKvEnv::On, false));
  ASSERT_TRUE(mtp_prompt_kv_resolve(MtpPromptKvEnv::On, true));
  ASSERT_TRUE(!mtp_prompt_kv_resolve(MtpPromptKvEnv::Off, true));
  ASSERT_TRUE(!mtp_prompt_kv_resolve(MtpPromptKvEnv::Off, false));
  ASSERT_TRUE(!mtp_prompt_kv_resolve(MtpPromptKvEnv::Invalid, true));
  ASSERT_TRUE(!mtp_prompt_kv_resolve(MtpPromptKvEnv::Invalid, false));

  // Ticket 21 default decision (NAS A/B 2026-12-10): ON unless ARCJET_MTP_PROMPT_KV opts out.
  using arcjet::models::qwen4::kMtpPromptKvDefaultOn;
  ASSERT_TRUE(kMtpPromptKvDefaultOn);
  ASSERT_TRUE(mtp_prompt_kv_resolve(parse_mtp_prompt_kv_env(nullptr), kMtpPromptKvDefaultOn));
  ASSERT_TRUE(mtp_prompt_kv_resolve(parse_mtp_prompt_kv_env(""), kMtpPromptKvDefaultOn));
  ASSERT_TRUE(!mtp_prompt_kv_resolve(parse_mtp_prompt_kv_env("0"), kMtpPromptKvDefaultOn));
  ASSERT_TRUE(!mtp_prompt_kv_resolve(parse_mtp_prompt_kv_env("off"), kMtpPromptKvDefaultOn));
  ASSERT_TRUE(!mtp_prompt_kv_resolve(parse_mtp_prompt_kv_env("false"), kMtpPromptKvDefaultOn));
  ASSERT_TRUE(!mtp_prompt_kv_resolve(parse_mtp_prompt_kv_env("bogus"), kMtpPromptKvDefaultOn));
}

ARCJET_TEST(mtp_prompt_kv_chunk_plan) {
  using arcjet::models::qwen4::MtpPromptChunkInfo;
  using arcjet::models::qwen4::plan_mtp_prompt_kv_chunk;
  const uint32_t max_seq = 8192u;
  MtpPromptChunkInfo mid{};
  mid.is_prompt = true;
  mid.has_next = true;
  mid.next_token = 7u;
  MtpPromptChunkInfo last{};
  last.is_prompt = true;

  // Feature off: nothing runs and nothing is reported as a fallback.
  {
    const auto p = plan_mtp_prompt_kv_chunk(false, true, mid, 0u, 512u, max_seq, 256u);
    ASSERT_TRUE(!p.run);
    ASSERT_TRUE(!p.fallback);
  }
  // A decode step (forward_chunk with T == 1 from decode_step_fast / forward_tokens(&tok, 1)) is
  // not a prompt chunk: it must be a silent no-op even with the feature on.
  {
    const MtpPromptChunkInfo decode{};  // is_prompt == false
    const auto p = plan_mtp_prompt_kv_chunk(true, true, decode, 4096u, 1u, max_seq, 256u);
    ASSERT_TRUE(!p.run);
    ASSERT_TRUE(!p.fallback);
    ASSERT_EQ(p.rows, 0u);
  }
  // Interior chunk: all T slots are filled (the last one pairs with the next chunk's first token).
  {
    const auto p = plan_mtp_prompt_kv_chunk(true, true, mid, 1024u, 1024u, max_seq, 256u);
    ASSERT_TRUE(p.run);
    ASSERT_TRUE(!p.fallback);
    ASSERT_EQ(p.slot_lo, 1024u);
    ASSERT_EQ(p.rows, 1024u);
    ASSERT_EQ(p.batches, 4u);
  }
  // Final prompt chunk: the last slot belongs to the first draft step (it needs the first
  // generated token), so the pass fills T - 1 slots.
  {
    const auto p = plan_mtp_prompt_kv_chunk(true, true, last, 1024u, 1000u, max_seq, 256u);
    ASSERT_TRUE(p.run);
    ASSERT_EQ(p.slot_lo, 1024u);
    ASSERT_EQ(p.rows, 999u);
    ASSERT_EQ(p.batches, 4u);  // ceil(999 / 256)
  }
  // Final chunk of one token has nothing to fill; that is not a fallback.
  {
    const auto p = plan_mtp_prompt_kv_chunk(true, true, last, 2047u, 1u, max_seq, 256u);
    ASSERT_TRUE(!p.run);
    ASSERT_TRUE(!p.fallback);
  }
  // Interior chunk of one token fills exactly one slot.
  {
    const auto p = plan_mtp_prompt_kv_chunk(true, true, mid, 2047u, 1u, max_seq, 256u);
    ASSERT_TRUE(p.run);
    ASSERT_EQ(p.rows, 1u);
    ASSERT_EQ(p.batches, 1u);
  }
  // T == 0 never runs.
  {
    const auto p = plan_mtp_prompt_kv_chunk(true, true, mid, 0u, 0u, max_seq, 256u);
    ASSERT_TRUE(!p.run);
    ASSERT_TRUE(!p.fallback);
  }
  // Runner not ready (scratch rejected / MTP off): fallback, never a crash.
  {
    const auto p = plan_mtp_prompt_kv_chunk(true, false, mid, 0u, 512u, max_seq, 256u);
    ASSERT_TRUE(!p.run);
    ASSERT_TRUE(p.fallback);
  }
  // A chunk that would write past the arena must fall back, including uint32 overflow cases.
  {
    const auto p = plan_mtp_prompt_kv_chunk(true, true, mid, 8000u, 512u, max_seq, 256u);
    ASSERT_TRUE(!p.run);
    ASSERT_TRUE(p.fallback);
  }
  {
    const auto p = plan_mtp_prompt_kv_chunk(true, true, mid, 8192u, 1u, max_seq, 256u);
    ASSERT_TRUE(!p.run);
    ASSERT_TRUE(p.fallback);
  }
  {
    const auto p = plan_mtp_prompt_kv_chunk(true, true, mid, 16u, 0xFFFFFFFFu, max_seq, 256u);
    ASSERT_TRUE(!p.run);
    ASSERT_TRUE(p.fallback);
  }
  // Exactly filling the arena is allowed.
  {
    const auto p = plan_mtp_prompt_kv_chunk(true, true, mid, 7680u, 512u, max_seq, 256u);
    ASSERT_TRUE(p.run);
    ASSERT_EQ(p.rows, 512u);
  }
  // batch == 0 must not divide by zero.
  {
    const auto p = plan_mtp_prompt_kv_chunk(true, true, mid, 0u, 4u, max_seq, 0u);
    ASSERT_TRUE(p.run);
    ASSERT_EQ(p.batches, 4u);
  }
}

// One-by-one decode oracle versus the chunked prompt pass. For every way of chunking a prompt the
// pass must write each slot s in [0, N - 1) exactly once, from hidden position s and token s + 1,
// and must leave slot N - 1 to the first draft step.
ARCJET_TEST(mtp_prompt_kv_pairing_matches_one_by_one_decode) {
  using arcjet::models::qwen4::fill_mtp_prompt_kv_ids;
  using arcjet::models::qwen4::MtpPromptChunkInfo;
  using arcjet::models::qwen4::plan_mtp_prompt_kv_chunk;

  struct Write {
    int count = 0;
    uint32_t hidden_pos = 0;
    uint32_t token = 0;
  };

  const uint32_t kN = 37u;
  std::vector<uint32_t> prompt(kN);
  for (uint32_t i = 0; i < kN; ++i) prompt[i] = 1000u + 7u * i;  // distinct, position-revealing

  const std::vector<std::vector<uint32_t>> chunkings = {
      {37u}, {1u, 36u}, {36u, 1u}, {16u, 16u, 5u}, {8u, 8u, 8u, 8u, 5u}, {1u, 1u, 1u, 34u},
      {5u, 1u, 31u}, {32u, 4u, 1u}};

  for (const auto& chunks : chunkings) {
    for (const uint32_t batch : {1u, 3u, 256u}) {
      std::vector<Write> slot(kN);
      uint32_t pos0 = 0u;
      for (const uint32_t T : chunks) {
        MtpPromptChunkInfo info{};
        info.is_prompt = true;
        info.has_next = (pos0 + T) < kN;
        info.next_token = info.has_next ? prompt[pos0 + T] : 0u;
        const auto plan = plan_mtp_prompt_kv_chunk(true, true, info, pos0, T, 8192u, batch);
        if (plan.run) {
          for (uint32_t first = 0u; first < plan.rows; first += batch) {
            const uint32_t n = std::min(batch, plan.rows - first);
            std::vector<uint32_t> ids(n);
            fill_mtp_prompt_kv_ids(prompt.data() + pos0, T, info, first, n, ids.data());
            for (uint32_t i = 0u; i < n; ++i) {
              const uint32_t row = first + i;           // row of this chunk's hidden states
              const uint32_t s = plan.slot_lo + row;    // MTP KV slot written for that row
              ASSERT_TRUE(s < kN);
              slot[s].count++;
              slot[s].hidden_pos = pos0 + row;          // row r of a chunk is position pos0 + r
              slot[s].token = ids[i];
            }
          }
        }
        pos0 += T;
      }
      ASSERT_EQ(pos0, kN);
      for (uint32_t s = 0u; s + 1u < kN; ++s) {
        ASSERT_EQ(slot[s].count, 1);
        ASSERT_EQ(slot[s].hidden_pos, s);          // hidden state of position s
        ASSERT_EQ(slot[s].token, prompt[s + 1u]);  // embedding of token s + 1
      }
      ASSERT_EQ(slot[kN - 1u].count, 0);  // written by the first draft step, not by the pass
    }
  }
}

ARCJET_TEST(mtp_prompt_kv_restore_plan) {
  using arcjet::models::qwen4::plan_mtp_prompt_kv_restore;

  // Feature off: always today's reset(), whatever the state.
  {
    const auto d = plan_mtp_prompt_kv_restore(false, 64u, 100u, 99u, 120u);
    ASSERT_TRUE(!d.keep);
  }
  // Checkpoint strictly inside the shared prefix: every slot below restore_pos is kept (slot R-1
  // pairs with token R, which is inside the shared prefix because R < lcp).
  {
    const auto d = plan_mtp_prompt_kv_restore(true, 64u, 100u, 200u, 150u);
    ASSERT_TRUE(d.keep);
    ASSERT_EQ(d.keep_slots, 64u);
    ASSERT_EQ(d.zero_lo, 64u);
    ASSERT_EQ(d.zero_hi, 150u);
  }
  // Restore exactly at the end of the shared prefix (live hit): slot R-1 would pair with a token
  // that is not part of the shared prefix, so only R-1 slots are kept.
  {
    const auto d = plan_mtp_prompt_kv_restore(true, 100u, 100u, 99u, 100u);
    ASSERT_TRUE(d.keep);
    ASSERT_EQ(d.keep_slots, 99u);
    ASSERT_EQ(d.zero_lo, 99u);
    ASSERT_EQ(d.zero_hi, 100u);
  }
  // Restore into the generated region (prompt was 50, decode ran on to 130): kept, no provenance
  // vector is needed because the shared-prefix check already proved the lineage.
  {
    const auto d = plan_mtp_prompt_kv_restore(true, 128u, 130u, 129u, 140u);
    ASSERT_TRUE(d.keep);
    ASSERT_EQ(d.keep_slots, 128u);
    ASSERT_EQ(d.zero_hi, 140u);
  }
  // Never keep slots the MTP layer has not reached: bounded by the live MTP position.
  {
    const auto d = plan_mtp_prompt_kv_restore(true, 128u, 130u, 60u, 70u);
    ASSERT_TRUE(d.keep);
    ASSERT_EQ(d.keep_slots, 60u);
    ASSERT_EQ(d.zero_lo, 60u);
    ASSERT_EQ(d.zero_hi, 70u);
  }
  // Nothing worth keeping -> reset().
  ASSERT_TRUE(!plan_mtp_prompt_kv_restore(true, 0u, 0u, 0u, 0u).keep);
  ASSERT_TRUE(!plan_mtp_prompt_kv_restore(true, 64u, 1u, 99u, 99u).keep);
  ASSERT_TRUE(!plan_mtp_prompt_kv_restore(true, 64u, 0u, 99u, 99u).keep);
  ASSERT_TRUE(!plan_mtp_prompt_kv_restore(true, 64u, 100u, 0u, 99u).keep);
  // Empty stale tail when nothing was dirtied beyond the kept range.
  {
    const auto d = plan_mtp_prompt_kv_restore(true, 64u, 100u, 99u, 10u);
    ASSERT_TRUE(d.keep);
    ASSERT_EQ(d.keep_slots, 64u);
    ASSERT_EQ(d.zero_lo, 64u);
    ASSERT_EQ(d.zero_hi, 64u);
  }
}


// ---------------------------------------------------------------------------------------------
// Ticket 21 follow-up: MTP prompt rows in the SSD checkpoint + RAM-restore alignment checks.
// ---------------------------------------------------------------------------------------------

ARCJET_TEST(mtp_prompt_kv_restore_plan_gap_and_pooled_rows_at_off_grid_positions) {
  using arcjet::models::qwen4::kMtpPromptKvMaxHoleSlots;
  using arcjet::models::qwen4::mtp_prompt_kv_pool_rows_kept;
  using arcjet::models::qwen4::plan_mtp_prompt_kv_restore;
  constexpr uint32_t kPool = 4u;
  ASSERT_EQ(kMtpPromptKvMaxHoleSlots, 1u);

  // Checkpoint rewind at 7744 (64-aligned, 7744 % 1024 = 576): the shared prefix runs past it.
  {
    const auto d = plan_mtp_prompt_kv_restore(true, 7744u, 7800u, 8191u, 8200u);
    ASSERT_TRUE(d.keep);
    ASSERT_EQ(d.keep_slots, 7744u);  // slot 7743 pairs with token 7744 < lcp: still valid
    ASSERT_EQ(d.zero_lo, 7744u);
    ASSERT_EQ(d.zero_hi, 8200u);
    ASSERT_TRUE(!d.gap);
    // 7744 is a multiple of 4: pooled rows [0, 1936) kept, row 1936 on is zeroed.
    ASSERT_EQ(mtp_prompt_kv_pool_rows_kept(d.zero_lo, kPool), 1936u);
  }
  // Live hit at 8256 (restore_pos == lcp, 8256 % 1024 = 64): slot 8255 pairs with token 8256, which
  // is not part of the shared prefix, so it is dropped: exactly one hole, not a gap.
  {
    const auto d = plan_mtp_prompt_kv_restore(true, 8256u, 8256u, 8300u, 8310u);
    ASSERT_TRUE(d.keep);
    ASSERT_EQ(d.keep_slots, 8255u);
    ASSERT_EQ(d.zero_lo, 8255u);
    ASSERT_TRUE(!d.gap);
    // Pooled row 2063 covers slots 8252..8255 and contains the dropped slot: rows [0, 2063) stay.
    ASSERT_EQ(mtp_prompt_kv_pool_rows_kept(d.zero_lo, kPool), 2063u);
    ASSERT_EQ(mtp_prompt_kv_pool_rows_kept(d.zero_lo, kPool) * kPool, 8252u);
  }
  // The MTP layer never reached the restore point (decode ran without MTP): a real gap.
  {
    const auto d = plan_mtp_prompt_kv_restore(true, 8256u, 8256u, 6000u, 6010u);
    ASSERT_TRUE(d.keep);
    ASSERT_EQ(d.keep_slots, 6000u);
    ASSERT_TRUE(d.gap);
  }
  // The boundary of the tolerated hole: one slot is fine, two are not.
  ASSERT_TRUE(!plan_mtp_prompt_kv_restore(true, 100u, 100u, 99u, 99u).gap);   // keep = 99
  ASSERT_TRUE(plan_mtp_prompt_kv_restore(true, 100u, 100u, 98u, 99u).gap);    // keep = 98
  ASSERT_TRUE(!plan_mtp_prompt_kv_restore(true, 100u, 200u, 150u, 99u).gap);  // keep = restore_pos
  ASSERT_EQ(mtp_prompt_kv_pool_rows_kept(10u, 0u), 0u);                       // kpool guard
}

ARCJET_TEST(mtp_prompt_kv_restore_then_suffix_pass_keeps_slots_paired_with_the_new_prompt) {
  using arcjet::models::qwen4::fill_mtp_prompt_kv_ids;
  using arcjet::models::qwen4::MtpPromptChunkInfo;
  using arcjet::models::qwen4::plan_mtp_prompt_kv_chunk;
  using arcjet::models::qwen4::plan_mtp_prompt_kv_restore;

  // A slot as the arena holds it: the (hidden-state position, token id) pair it was computed from.
  struct Slot {
    bool set = false;
    uint32_t hidden_pos = 0;
    uint32_t token = 0;
  };
  struct Case {
    uint32_t restore_pos;
    uint32_t lcp;        // shared prefix with the live lineage (>= restore_pos)
    uint32_t old_len;    // live lineage length (prompt + decode)
    uint32_t suffix;     // new tokens after restore_pos
  };
  // 7744 and 8256 are 64-aligned but off the 1024 prefill-chunk grid.
  const Case cases[] = {{7744u, 7800u, 8300u, 700u}, {8256u, 8256u, 8256u, 300u},
                        {8256u, 8256u, 8700u, 2600u}, {64u, 64u, 700u, 90u},
                        {7744u, 7744u, 7744u, 1500u}};
  for (const auto& c : cases) {
    const uint32_t N = c.restore_pos + c.suffix;
    std::vector<uint32_t> fresh(N), old_stream(c.old_len);
    for (uint32_t i = 0; i < N; ++i) fresh[i] = 1000u + 7u * i;
    for (uint32_t i = 0; i < c.old_len; ++i) {
      old_stream[i] = (i < c.lcp) ? fresh[i] : 900000u + i;  // diverges at lcp
    }
    // Live lineage arena: slot s holds (s, old_stream[s + 1]) for s < old_len - 1; the last drafts
    // left rejected rows in [old_len - 1, old_len + 3) that no accepted token produced.
    const uint32_t mtp_seq_len = c.old_len - 1u;
    const uint32_t dirty_end = c.old_len + 3u;
    std::vector<Slot> arena(N + dirty_end + 8u);
    for (uint32_t s = 0; s + 1u < c.old_len; ++s) arena[s] = {true, s, old_stream[s + 1u]};
    for (uint32_t s = c.old_len - 1u; s < dirty_end; ++s) arena[s] = {true, s, 424242u};

    const auto plan = plan_mtp_prompt_kv_restore(true, c.restore_pos, c.lcp, mtp_seq_len, dirty_end);
    ASSERT_TRUE(plan.keep);
    for (uint32_t s = plan.zero_lo; s < plan.zero_hi; ++s) arena[s] = Slot{};

    // The safety property of a kept slot: its token (s + 1) lies inside the shared prefix.
    for (uint32_t s = 0; s < plan.keep_slots; ++s) {
      ASSERT_TRUE(arena[s].set);
      ASSERT_TRUE(s + 1u < c.lcp);
      ASSERT_EQ(arena[s].token, fresh[s + 1u]);
    }
    // Everything the restore did not keep is zero (no rejected-draft or old-suffix row survives).
    for (uint32_t s = plan.keep_slots; s < dirty_end; ++s) ASSERT_TRUE(!arena[s].set);

    // Suffix prefill from restore_pos over the chunk grid restore_pos + k * 1024.
    uint32_t pos0 = c.restore_pos;
    while (pos0 < N) {
      const uint32_t T = std::min<uint32_t>(1024u, N - pos0);
      MtpPromptChunkInfo info{};
      info.is_prompt = true;
      info.has_next = (pos0 + T) < N;
      info.next_token = info.has_next ? fresh[pos0 + T] : 0u;
      const auto pp = plan_mtp_prompt_kv_chunk(true, true, info, pos0, T, 16384u, 256u);
      if (pp.run) {
        for (uint32_t first = 0u; first < pp.rows; first += 256u) {
          const uint32_t n = std::min<uint32_t>(256u, pp.rows - first);
          std::vector<uint32_t> ids(n);
          fill_mtp_prompt_kv_ids(fresh.data() + pos0, T, info, first, n, ids.data());
          for (uint32_t i = 0u; i < n; ++i) {
            const uint32_t s = pp.slot_lo + first + i;
            arena[s] = {true, s, ids[i]};
          }
        }
      }
      pos0 += T;
    }
    // Every slot below N - 1 now holds (hidden s, token s + 1 of the NEW prompt), except the one
    // documented hole at restore_pos - 1 when the shared prefix ended exactly at the restore point.
    for (uint32_t s = 0; s + 1u < N; ++s) {
      if (plan.keep_slots < c.restore_pos && s >= plan.keep_slots && s < c.restore_pos) {
        ASSERT_TRUE(!arena[s].set);
        ASSERT_TRUE(c.restore_pos - plan.keep_slots <= 1u);  // at most the tolerated hole
        continue;
      }
      ASSERT_TRUE(arena[s].set);
      ASSERT_EQ(arena[s].hidden_pos, s);
      ASSERT_EQ(arena[s].token, fresh[s + 1u]);
    }
    ASSERT_TRUE(!arena[N - 1u].set);  // the first draft step writes the last prompt slot
  }
}

ARCJET_TEST(qsa_disk_geometry_pins_the_per_token_bytes_the_ssd_format_stores) {
  using arcjet::models::qwen4::kMtpPromptKvDiskSections;
  using arcjet::models::qwen4::MtpPromptKvDiskView;
  using arcjet::models::qwen4::mtp_prompt_kv_disk_layout;
  using arcjet::models::qwen4::qsa_disk_geometry;
  using arcjet::models::qwen4::QsaDiskGeometry;
  // The shipped Qwen4 geometry (types.h): 2 KV heads x 256 dim, Indexer dim 128, pool ratio 4.
  // Ticket 21 documents +2,368 B per token for the MTP layer (docs/deployment-ugos.md) and
  // 23,680 B for the ten Backbone QSA layers; a change here is a change of the on-disk format.
  const QsaDiskGeometry g =
      qsa_disk_geometry(arcjet::Qwen4Config::qsa_num_kv_heads, arcjet::Qwen4Config::qsa_head_dim,
                        arcjet::Qwen4Config::indexer_head_dim,
                        arcjet::Qwen4Config::indexer_compress_ratio);
  ASSERT_EQ(g.kv_row, 1024u);
  ASSERT_EQ(g.idx_row, 256u);
  ASSERT_EQ(g.kpool, 4u);
  ASSERT_EQ(g.bytes_per_token(), 2368u);
  ASSERT_EQ(10u * g.bytes_per_token(), 23680u);

  // The four sections the MTP layer adds, from the same layout the device views use.
  MtpPromptKvDiskView v[kMtpPromptKvDiskSections];
  mtp_prompt_kv_disk_layout(g, v);
  ASSERT_EQ(v[0].row_bytes, 1024u);
  ASSERT_EQ(v[1].row_bytes, 1024u);
  ASSERT_EQ(v[2].row_bytes, 256u);
  ASSERT_EQ(v[3].row_bytes, 256u);
  ASSERT_EQ(v[0].tokens_per_row, 1u);
  ASSERT_EQ(v[1].tokens_per_row, 1u);
  ASSERT_EQ(v[2].tokens_per_row, 1u);
  ASSERT_EQ(v[3].tokens_per_row, 4u);
  for (const auto& view : v) ASSERT_TRUE(view.base == nullptr);
  // Bytes stored per token follow from the layout alone: K + V + raw + pooled / kpool.
  ASSERT_EQ(v[0].row_bytes + v[1].row_bytes + v[2].row_bytes + v[3].row_bytes / v[3].tokens_per_row,
            g.bytes_per_token());

  // A compress ratio of 0 means the default 4 (same rule as every other kpool site).
  ASSERT_EQ(qsa_disk_geometry(2u, 256u, 128u, 0u).kpool, 4u);
  ASSERT_EQ(qsa_disk_geometry(2u, 256u, 128u, 8u).bytes_per_token(), 2u * 1024u + 256u + 256u / 8u);
}

ARCJET_TEST(mtp_prompt_kv_disk_rows_follow_the_token_dependency) {
  using arcjet::models::qwen4::mtp_prompt_kv_disk_rows;
  constexpr uint32_t kPool = 4u;
  auto r = mtp_prompt_kv_disk_rows(0u, kPool);
  ASSERT_EQ(r.slots, 0u);
  ASSERT_EQ(r.pool_rows, 0u);
  r = mtp_prompt_kv_disk_rows(1u, kPool);
  ASSERT_EQ(r.slots, 0u);
  r = mtp_prompt_kv_disk_rows(8256u, kPool);
  ASSERT_EQ(r.slots, 8255u);       // slot 8255 pairs with token 8256, which is not compared
  ASSERT_EQ(r.pool_rows, 2063u);   // pooled row 2063 covers slots 8252..8255
  r = mtp_prompt_kv_disk_rows(7744u, kPool);
  ASSERT_EQ(r.slots, 7743u);
  ASSERT_EQ(r.pool_rows, 1935u);
  r = mtp_prompt_kv_disk_rows(64u, 0u);  // kpool guard
  ASSERT_EQ(r.pool_rows, 0u);
}

ARCJET_TEST(mtp_prompt_kv_disk_capture_plan_requires_a_complete_history) {
  using arcjet::models::qwen4::mtp_prompt_kv_disk_zero_ranges;
  using arcjet::models::qwen4::plan_mtp_prompt_kv_disk_capture;
  // Pass off or history incomplete: never persist the arena (its rows are fallback zeros).
  auto d = plan_mtp_prompt_kv_disk_capture(false, true, 8256u, 8300u);
  ASSERT_TRUE(!d.include);
  d = plan_mtp_prompt_kv_disk_capture(true, false, 8256u, 8300u);
  ASSERT_TRUE(!d.include);
  ASSERT_TRUE(d.reason[0] != '\0');
  // Too short / MTP layer has not reached anything.
  ASSERT_TRUE(!plan_mtp_prompt_kv_disk_capture(true, true, 1u, 10u).include);
  ASSERT_TRUE(!plan_mtp_prompt_kv_disk_capture(true, true, 8256u, 0u).include);
  // Normal: every slot below P - 1 is real.
  d = plan_mtp_prompt_kv_disk_capture(true, true, 8256u, 8300u);
  ASSERT_TRUE(d.include);
  ASSERT_EQ(d.valid_slots, 8255u);
  // The MTP layer stopped short of P - 1: only what it reached is real, the rest is zeroed.
  d = plan_mtp_prompt_kv_disk_capture(true, true, 8256u, 5000u);
  ASSERT_TRUE(d.include);
  ASSERT_EQ(d.valid_slots, 5000u);
  const auto z = mtp_prompt_kv_disk_zero_ranges(d.valid_slots, 4u);
  ASSERT_EQ(z.raw_lo, 5000u);
  ASSERT_EQ(z.pool_lo, 1250u);
}

ARCJET_TEST(mtp_prompt_kv_disk_restore_plan_and_capture_agree_for_every_snapshot_position) {
  using arcjet::models::qwen4::mtp_prompt_kv_disk_zero_ranges;
  using arcjet::models::qwen4::plan_mtp_prompt_kv_disk_capture;
  using arcjet::models::qwen4::plan_mtp_prompt_kv_disk_restore;
  constexpr uint32_t kPool = 4u;
  // Pass off / entry without rows / too short: restore nothing (zero history, as before).
  ASSERT_TRUE(!plan_mtp_prompt_kv_disk_restore(false, true, 8256u, kPool).restore);
  ASSERT_TRUE(!plan_mtp_prompt_kv_disk_restore(true, false, 8256u, kPool).restore);
  ASSERT_TRUE(!plan_mtp_prompt_kv_disk_restore(true, true, 1u, kPool).restore);
  ASSERT_TRUE(plan_mtp_prompt_kv_disk_restore(false, true, 8256u, kPool).reason[0] != '\0');
  // For a job of P tokens and any snapshot p <= P, the restored rows lie inside the real rows the
  // capture kept (never in the zeroed tail), for both the raw slots and the pooled rows.
  for (uint32_t P = 64u; P <= 4096u; P += 64u) {
    const auto cap = plan_mtp_prompt_kv_disk_capture(true, true, P, P + 40u);
    ASSERT_TRUE(cap.include);
    const auto z = mtp_prompt_kv_disk_zero_ranges(cap.valid_slots, kPool);
    for (uint32_t p = 64u; p <= P; p += 64u) {
      const auto rp = plan_mtp_prompt_kv_disk_restore(true, true, p, kPool);
      ASSERT_TRUE(rp.restore);
      ASSERT_TRUE(rp.rows.slots <= z.raw_lo);
      ASSERT_TRUE(rp.rows.pool_rows <= z.pool_lo);
      ASSERT_TRUE(rp.rows.slots + 1u == p);
    }
  }
}


ARCJET_TEST(mtp_prompt_history_slots_expected_matches_the_chunk_plan) {
  using arcjet::models::qwen4::mtp_prompt_kv_slots_expected;
  using arcjet::models::qwen4::MtpPromptChunkInfo;
  using arcjet::models::qwen4::plan_mtp_prompt_kv_chunk;
  for (const bool has_next : {false, true}) {
    for (const uint32_t T : {0u, 1u, 2u, 255u, 256u, 1024u}) {
      MtpPromptChunkInfo info{};
      info.is_prompt = true;
      info.has_next = has_next;
      const auto plan = plan_mtp_prompt_kv_chunk(true, true, info, 0u, T, 1u << 20, 256u);
      ASSERT_EQ(mtp_prompt_kv_slots_expected(info, T), plan.run ? plan.rows : 0u);
    }
  }
  MtpPromptChunkInfo decode{};  // a decode step owns no slot
  ASSERT_EQ(mtp_prompt_kv_slots_expected(decode, 1u), 0u);
}

// The production sequence the SSD checkpoint depends on: prefill (pass fills every slot), decode
// (MTP steps advance mtp_seq_len), restore (live hit / rewind), capture. The history flag must stay
// true through all of it, or every entry after turn 1 is written without MTP rows and nothing fails.
ARCJET_TEST(mtp_prompt_history_flag_survives_prefill_decode_restore_capture_turns) {
  using arcjet::models::qwen4::MtpPromptChunkInfo;
  using arcjet::models::qwen4::MtpPromptHistory;
  using arcjet::models::qwen4::mtp_prompt_kv_slots_expected;
  using arcjet::models::qwen4::plan_mtp_prompt_kv_disk_capture;
  using arcjet::models::qwen4::plan_mtp_prompt_kv_restore;

  // Prefill `[pos0, total)` in chunks of at most 1024; the pass runs for every chunk.
  auto prefill = [](MtpPromptHistory& h, uint32_t pos0, uint32_t total, bool pass_runs) {
    while (pos0 < total) {
      const uint32_t T = std::min<uint32_t>(1024u, total - pos0);
      MtpPromptChunkInfo info{};
      info.is_prompt = true;
      info.has_next = (pos0 + T) < total;
      h.on_prompt_chunk(mtp_prompt_kv_slots_expected(info, T), pass_runs);
      pos0 += T;
    }
  };

  MtpPromptHistory h;
  // Turn 1: cold prompt of 9000 tokens, then 200 tokens decoded with MTP: seq_len = 9200 and
  // mtp_seq_len = seq_len - 1 after every speculative step.
  h.on_reset();
  prefill(h, 0u, 9000u, true);
  ASSERT_TRUE(h.ok());
  uint32_t seq_len = 9000u + 200u;
  uint32_t mtp_seq_len = seq_len - 1u;
  // Capture at the prompt-end checkpoint 8960: rows [0, 8959) are real.
  auto cap = plan_mtp_prompt_kv_disk_capture(true, h.ok(), 8960u, mtp_seq_len);
  ASSERT_TRUE(cap.include);
  ASSERT_EQ(cap.valid_slots, 8959u);

  // Turn 2, live hit: the next prompt repeats all 9200 live tokens (prompt + answer) and adds 300.
  {
    const auto plan = plan_mtp_prompt_kv_restore(true, seq_len, seq_len, mtp_seq_len, seq_len + 3u);
    ASSERT_TRUE(plan.keep);
    ASSERT_EQ(plan.keep_slots, seq_len - 1u);
    ASSERT_TRUE(!plan.gap);
    h.on_restore_keep(plan.gap);
    ASSERT_TRUE(h.ok());
    prefill(h, seq_len, seq_len + 300u, true);
    ASSERT_TRUE(h.ok());
    seq_len += 300u;                // prompt end, nothing decoded yet at capture time of this model
    mtp_seq_len = seq_len - 1u;
    cap = plan_mtp_prompt_kv_disk_capture(true, h.ok(), 9472u, mtp_seq_len + 120u);
    ASSERT_TRUE(cap.include);       // after 120 more decoded tokens
    ASSERT_EQ(cap.valid_slots, 9471u);
  }
  // Turn 3, checkpoint rewind at 8960 (off the 1024 grid) inside a longer shared prefix.
  {
    const uint32_t live = 9472u + 120u;
    const auto plan = plan_mtp_prompt_kv_restore(true, 8960u, 9300u, live - 1u, live + 3u);
    ASSERT_TRUE(plan.keep);
    ASSERT_EQ(plan.keep_slots, 8960u);
    ASSERT_TRUE(!plan.gap);
    h.on_restore_keep(plan.gap);
    prefill(h, 8960u, 9700u, true);
    ASSERT_TRUE(h.ok());
    ASSERT_TRUE(plan_mtp_prompt_kv_disk_capture(true, h.ok(), 9664u, 9699u + 80u).include);
  }
  // A turn whose answer was decoded WITHOUT MTP (mtp_seq_len stayed at the prompt end): the next
  // live hit leaves a real gap, the flag drops, and no later entry carries rows until a reset().
  {
    const uint32_t prompt_end = 9700u;
    const uint32_t live = prompt_end + 300u;
    const auto plan = plan_mtp_prompt_kv_restore(true, live, live, prompt_end - 1u, live);
    ASSERT_TRUE(plan.keep);
    ASSERT_TRUE(plan.gap);
    h.on_restore_keep(plan.gap);
    ASSERT_TRUE(!h.ok());
    prefill(h, live, live + 100u, true);
    ASSERT_TRUE(!h.ok());           // the pass for later chunks does not repair the gap
    ASSERT_TRUE(!plan_mtp_prompt_kv_disk_capture(true, h.ok(), 9984u, 20000u).include);
    h.on_restore_keep(false);       // a later clean restore inherits "incomplete"
    ASSERT_TRUE(!h.ok());
    h.on_reset();                   // an unrelated conversation starts from a full reset
    ASSERT_TRUE(h.ok());
  }
}

ARCJET_TEST(mtp_prompt_history_flag_covers_pass_failures_and_ssd_restores) {
  using arcjet::models::qwen4::MtpPromptChunkInfo;
  using arcjet::models::qwen4::MtpPromptHistory;
  using arcjet::models::qwen4::mtp_prompt_kv_slots_expected;

  MtpPromptHistory h;
  // The pass did not run for a chunk that owns slots (feature off, MTP disabled at run time).
  MtpPromptChunkInfo mid{};
  mid.is_prompt = true;
  mid.has_next = true;
  h.on_prompt_chunk(mtp_prompt_kv_slots_expected(mid, 512u), false);
  ASSERT_TRUE(!h.ok());
  h.on_reset();
  // A final one-token chunk owns no slot, a decode step owns none: legitimate no-ops.
  MtpPromptChunkInfo last{};
  last.is_prompt = true;
  last.has_next = false;
  h.on_prompt_chunk(mtp_prompt_kv_slots_expected(last, 1u), false);
  h.on_prompt_chunk(mtp_prompt_kv_slots_expected(MtpPromptChunkInfo{}, 1u), false);
  ASSERT_TRUE(h.ok());
  // A pass that failed midway leaves partial rows.
  h.on_failure();
  ASSERT_TRUE(!h.ok());
  h.on_reset();
  // restore_prompt_kv's reset() branch with a prefix to keep: nothing below the restore position.
  h.on_restore_reset(8256u);
  ASSERT_TRUE(!h.ok());
  h.on_restore_reset(0u);
  ASSERT_TRUE(h.ok());
  // SSD restore: rows put back -> complete; entry without rows (or rows withheld) -> incomplete.
  h.on_disk_restore(8256u, 8255u);
  ASSERT_TRUE(h.ok());
  h.on_disk_restore(8256u, 0u);
  ASSERT_TRUE(!h.ok());
  h.on_disk_restore(0u, 0u);
  ASSERT_TRUE(h.ok());
}

ARCJET_TEST(mtp_t34_moe_eu_v2_env_toggle) {
  const char* orig = std::getenv("ARCJET_T34_MOE_EU_V2");
  std::string saved = orig ? orig : "";
  const bool had_orig = (orig != nullptr);

  unsetenv("ARCJET_T34_MOE_EU_V2");
  ASSERT_TRUE(!arcjet::xe::mtp::moe_eu_v2_enabled());

  for (const char* on_val : {"1", "true", "TRUE", "on", "On"}) {
    setenv("ARCJET_T34_MOE_EU_V2", on_val, 1);
    ASSERT_TRUE(arcjet::xe::mtp::moe_eu_v2_enabled());
  }

  for (const char* off_val : {"0", "false", "FALSE", "off", "Off", ""}) {
    setenv("ARCJET_T34_MOE_EU_V2", off_val, 1);
    ASSERT_TRUE(!arcjet::xe::mtp::moe_eu_v2_enabled());
  }

  // Unrecognized spelling logs a one-time warning and falls back to default (disabled).
  setenv("ARCJET_T34_MOE_EU_V2", "maybe", 1);
  ASSERT_TRUE(!arcjet::xe::mtp::moe_eu_v2_enabled());

  if (had_orig) {
    setenv("ARCJET_T34_MOE_EU_V2", saved.c_str(), 1);
  } else {
    unsetenv("ARCJET_T34_MOE_EU_V2");
  }
}

// ============================================================================
// Ticket 42 TDD Suite:
//   1. Fixed-41,312-row (+1,024 dynamic ring) Draft Vocab Tracker + 0xFFFFFFFFu masking
//   2. Zero-hole MTP Decode KV Upkeep Planner (skipped_mtp_draft 1..33, partial reject, bonus)
//   3. 4-Way per-slot_base LRU Graph Cache Policy (hit, evict, recency, invalidate_all)
//   4. XMX Wide Verify resolver + Sparse Top-K Leviathan-Chen rejection/residual TV == 0.0
// ============================================================================

ARCJET_TEST(t42_dynamic_draft_vocab_41312_ring_dedup_wrap_mask_and_rewind_zero_alloc) {
  using namespace arcjet::models::qwen4;

  constexpr uint32_t kFullVocab = 248320u;
  constexpr uint32_t kStaticCount = 40282u;
  std::vector<uint32_t> static_ids(kStaticCount);
  for (uint32_t i = 0; i < kStaticCount; ++i) {
    static_ids[i] = i * 5u;  // Sorted unique static IDs: 0, 5, 10, ..., 201405
  }

  DynamicDraftVocabTracker tracker;
  tracker.init(kFullVocab, static_ids.data(), kStaticCount);

  // 1. Geometry & initial 0xFFFFFFFFu masking invariants (W4_XE Plane 2 p2_offset stays fixed!)
  ASSERT_EQ(tracker.static_rows(), 40282u);
  ASSERT_EQ(tracker.static_padded_rows(), 40288u);
  ASSERT_EQ(tracker.dynamic_capacity(), 1024u);
  ASSERT_EQ(tracker.fixed_total_rows(), 41312u);  // 5,164 8-row W4_XE blocks
  ASSERT_EQ(tracker.active_dynamic_count(), 0u);
  ASSERT_EQ(tracker.active_vocab_rows(), 40282u);

  const uint32_t* vmap = tracker.vocab_map();
  ASSERT_TRUE(vmap != nullptr);
  for (uint32_t i = 0; i < kStaticCount; ++i) {
    ASSERT_EQ(vmap[i], i * 5u);
    ASSERT_TRUE(tracker.contains(i * 5u));
  }
  // Padding rows [40282..40287] and all unused dynamic rows [40288..41311] MUST be 0xFFFFFFFFu!
  for (uint32_t r = kStaticCount; r < 41312u; ++r) {
    ASSERT_EQ(vmap[r], kDraftVocabMaskedId);
  }
  ASSERT_TRUE(!tracker.contains(1u));
  ASSERT_TRUE(!tracker.contains(240000u));

  // 2. Incremental OOV insertion + deduplication against static vocab & existing dynamic entries,
  //    with ZERO steady-state heap allocations!
  std::vector<uint32_t> history;
  history.reserve(4096u);
  // Mix static tokens (0, 25, 500) and repeated OOV tokens (1, 2, 240001, 2, 25, 240001, 3)
  history = {0u, 1u, 25u, 2u, 500u, 240001u, 2u, 25u, 240001u, 3u};

  std::vector<DynamicVocabSlotUpdate> updates(kDynamicDraftVocabCap);
  bool rewound = false;

  g_logic_alloc_count = 0u;
  g_logic_track_allocs = true;
  uint32_t n_up = tracker.sync_history(history.data(), history.size(), /*slot_base=*/0u,
                                       updates.data(), kDynamicDraftVocabCap, &rewound);
  g_logic_track_allocs = false;
  ASSERT_EQ(g_logic_alloc_count, 0u);
  ASSERT_TRUE(!rewound);
  ASSERT_EQ(n_up, 4u);  // Unique OOVs: 1, 2, 240001, 3
  ASSERT_EQ(tracker.active_dynamic_count(), 4u);
  ASSERT_EQ(tracker.active_vocab_rows(), 40286u);
  ASSERT_EQ(updates[0].dst_row, 40288u);
  ASSERT_EQ(updates[0].token_id, 1u);
  ASSERT_EQ(updates[1].dst_row, 40289u);
  ASSERT_EQ(updates[1].token_id, 2u);
  ASSERT_EQ(updates[2].dst_row, 40290u);
  ASSERT_EQ(updates[2].token_id, 240001u);
  ASSERT_EQ(updates[3].dst_row, 40291u);
  ASSERT_EQ(updates[3].token_id, 3u);
  // Padding [40282..40287] and unused [40292..41311] stay masked!
  for (uint32_t r = 40282u; r < 40288u; ++r) ASSERT_EQ(vmap[r], kDraftVocabMaskedId);
  for (uint32_t r = 40292u; r < 41312u; ++r) ASSERT_EQ(vmap[r], kDraftVocabMaskedId);

  // Re-syncing identical history length is a 0-update O(1) no-op:
  g_logic_alloc_count = 0u;
  g_logic_track_allocs = true;
  ASSERT_EQ(tracker.sync_history(history.data(), history.size(), 0u, updates.data(),
                                 kDynamicDraftVocabCap, &rewound),
            0u);
  g_logic_track_allocs = false;
  ASSERT_EQ(g_logic_alloc_count, 0u);

  // 3. Wrap-around eviction past 1,024 unique OOV tokens:
  //    Insert 1,025 more unique OOV tokens (210000 .. 211024) -> total 1,029 unique OOVs.
  //    The oldest 5 OOVs (1, 2, 240001, 3, 210000) must be evicted from bitset & overwritten in ring!
  for (uint32_t k = 0; k < 1025u; ++k) {
    history.push_back(210000u + k);
  }
  g_logic_alloc_count = 0u;
  g_logic_track_allocs = true;
  n_up = tracker.sync_history(history.data(), history.size(), 0u, updates.data(),
                              kDynamicDraftVocabCap, &rewound);
  g_logic_track_allocs = false;
  ASSERT_EQ(g_logic_alloc_count, 0u);
  ASSERT_EQ(tracker.active_dynamic_count(), 1024u);
  ASSERT_EQ(tracker.active_vocab_rows(), 40282u + 1024u);
  ASSERT_EQ(n_up, 1024u);  // Coalesced to at most 1,024 dirty GPU row updates!

  ASSERT_TRUE(!tracker.contains(1u));
  ASSERT_TRUE(!tracker.contains(2u));
  ASSERT_TRUE(!tracker.contains(240001u));
  ASSERT_TRUE(!tracker.contains(3u));
  ASSERT_TRUE(!tracker.contains(210000u));
  ASSERT_TRUE(tracker.contains(210001u));
  ASSERT_TRUE(tracker.contains(211024u));
  // Evicted token 1 can now be re-inserted cleanly when seen again:
  history.push_back(1u);
  n_up = tracker.sync_history(history.data(), history.size(), 0u, updates.data(),
                              kDynamicDraftVocabCap, &rewound);
  ASSERT_EQ(n_up, 1u);
  ASSERT_TRUE(tracker.contains(1u));
  ASSERT_TRUE(!tracker.contains(210001u));

  // 4. History rewind (or slot switch) resyncs cleanly and re-masks unused slots back to 0xFFFFFFFFu!
  history.resize(6u);  // Only {0, 1, 25, 2, 500, 240001} -> 3 OOVs (1, 2, 240001)
  g_logic_alloc_count = 0u;
  g_logic_track_allocs = true;
  n_up = tracker.sync_history(history.data(), history.size(), 0u, updates.data(),
                              kDynamicDraftVocabCap, &rewound);
  g_logic_track_allocs = false;
  ASSERT_EQ(g_logic_alloc_count, 0u);
  ASSERT_TRUE(rewound);
  ASSERT_EQ(tracker.active_dynamic_count(), 3u);
  ASSERT_TRUE(tracker.contains(1u));
  ASSERT_TRUE(tracker.contains(2u));
  ASSERT_TRUE(tracker.contains(240001u));
  ASSERT_TRUE(!tracker.contains(3u));
  ASSERT_TRUE(!tracker.contains(211024u));
  ASSERT_EQ(vmap[40288u], 1u);
  ASSERT_EQ(vmap[40289u], 2u);
  ASSERT_EQ(vmap[40290u], 240001u);
  for (uint32_t r = 40291u; r < 41312u; ++r) {
    ASSERT_EQ(vmap[r], kDraftVocabMaskedId);
  }

  // 5. Rolling FNV-1a prefix hash catches interior history replacement on the SAME slot_base
  //    even when 3-point anchors (`history[0]`, `history[len/2]`, `history[len-1]`) match, and
  //    `extra_token` (`cur_token` before push_back) inserts OOV without 1-step lag or dupes!
  history[1] = 245000u;  // Replaces OOV `1` while keeping [0]=0, [3]=2, [5]=240001 identical!
  g_logic_alloc_count = 0u;
  g_logic_track_allocs = true;
  n_up = tracker.sync_history(history.data(), history.size(), 0u, updates.data(),
                              kDynamicDraftVocabCap, &rewound, /*extra_token=*/246000u);
  g_logic_track_allocs = false;
  ASSERT_EQ(g_logic_alloc_count, 0u);
  ASSERT_TRUE(rewound);
  ASSERT_TRUE(!tracker.contains(1u));
  ASSERT_TRUE(tracker.contains(245000u));
  ASSERT_TRUE(tracker.contains(246000u));
  ASSERT_EQ(tracker.active_dynamic_count(), 4u);
  ASSERT_EQ(n_up, 4u);

  // Pushing `extra_token` (`246000u`) into committed history on the next step emits 0 updates:
  history.push_back(246000u);
  g_logic_alloc_count = 0u;
  g_logic_track_allocs = true;
  n_up = tracker.sync_history(history.data(), history.size(), 0u, updates.data(),
                              kDynamicDraftVocabCap, &rewound);
  g_logic_track_allocs = false;
  ASSERT_EQ(g_logic_alloc_count, 0u);
  ASSERT_TRUE(!rewound);
  ASSERT_EQ(n_up, 0u);
}

ARCJET_TEST(t42_zero_hole_mtp_kv_slot_planner_skipped_draft_partial_and_bonus) {
  using namespace arcjet::models::qwen4;

  // 1. skipped_mtp_draft = true (lookup / wide copy-block):
  //    Verify at pos0 = 100 (`old_mtp_seq = 99`), M = 33 (32 wide drafts):
  //    - Full accept (accepted = 32, commit_n = 33, new_mtp_seq = 132):
  //      Must fill all 33 slots [99..131] from old h_backbone_last (row 0) + res_hc[0..31]
  //      paired with token_history[100..132]!
  {
    const auto p = plan_mtp_decode_kv_upkeep(/*prompt_kv_enabled=*/true, /*zero_hole_enabled=*/true,
                                             /*skipped_mtp_draft=*/true, /*pos0=*/100u, /*M=*/33u,
                                             /*accepted_count=*/32u, /*old_mtp_seq=*/99u,
                                             /*max_seq_len=*/4096u);
    ASSERT_TRUE(p.run);
    ASSERT_EQ(p.slot_lo, 99u);
    ASSERT_EQ(p.rows, 33u);
    ASSERT_TRUE(p.prepend_prev_backbone_last);
    ASSERT_EQ(p.res_hc_first_row, 0u);
    ASSERT_EQ(p.res_hc_rows, 32u);
    ASSERT_EQ(p.token_hist_first_pos, 100u);
    ASSERT_TRUE(!p.zero_skipped_in_commit);
  }

  //    - Immediate reject on wide/narrow lookup (accepted = 0, commit_n = 1, new_mtp_seq = 100):
  //      Must fill 1 slot [99] from old h_backbone_last + token_history[100] (0 res_hc rows).
  {
    const auto p = plan_mtp_decode_kv_upkeep(true, true, /*skipped_mtp_draft=*/true, /*pos0=*/100u,
                                             /*M=*/9u, /*accepted_count=*/0u, /*old_mtp_seq=*/99u,
                                             4096u);
    ASSERT_TRUE(p.run);
    ASSERT_EQ(p.slot_lo, 99u);
    ASSERT_EQ(p.rows, 1u);
    ASSERT_TRUE(p.prepend_prev_backbone_last);
    ASSERT_EQ(p.res_hc_rows, 0u);
    ASSERT_EQ(p.token_hist_first_pos, 100u);
    ASSERT_TRUE(!p.zero_skipped_in_commit);
  }

  // 2. Neural MTP partial reject (skipped_mtp_draft = false, K = 3 -> M = 4, accepted = 1 < 3):
  //    Neural draft already populated slots [99, 100, 101]; new_mtp_seq = 101 -> 0 missing slots!
  {
    const auto p = plan_mtp_decode_kv_upkeep(true, true, /*skipped_mtp_draft=*/false, /*pos0=*/100u,
                                             /*M=*/4u, /*accepted_count=*/1u, /*old_mtp_seq=*/99u,
                                             4096u);
    ASSERT_TRUE(!p.run);
    ASSERT_EQ(p.rows, 0u);
    ASSERT_TRUE(!p.zero_skipped_in_commit);
  }

  // 3. Neural MTP full accept (skipped_mtp_draft = false, K = 3 -> M = 4, accepted = 3 == K):
  //    Neural draft populated [99, 100, 101]; new_mtp_seq = 103 -> 1 missing bonus slot [102]
  //    from res_hc[2] (`pos0 + K - 1`) paired with token_history[103] (`d_{K-1}`), and
  //    `zero_skipped_in_commit` MUST be false so full_accept_commit does NOT zero slot 102!
  {
    const auto p = plan_mtp_decode_kv_upkeep(true, true, /*skipped_mtp_draft=*/false, /*pos0=*/100u,
                                             /*M=*/4u, /*accepted_count=*/3u, /*old_mtp_seq=*/99u,
                                             4096u);
    ASSERT_TRUE(p.run);
    ASSERT_EQ(p.slot_lo, 102u);
    ASSERT_EQ(p.rows, 1u);
    ASSERT_TRUE(!p.prepend_prev_backbone_last);
    ASSERT_EQ(p.res_hc_first_row, 2u);
    ASSERT_EQ(p.res_hc_rows, 1u);
    ASSERT_EQ(p.token_hist_first_pos, 103u);
    ASSERT_TRUE(!p.zero_skipped_in_commit);
  }

  // 4. Fallback when prompt_kv_enabled = false or zero_hole_enabled = false:
  //    Preserves legacy `zero_skipped_in_commit = true` at `pos0 + K - 1` on neural full accept!
  {
    const auto p = plan_mtp_decode_kv_upkeep(/*prompt_kv_enabled=*/false, true,
                                             /*skipped_mtp_draft=*/false, /*pos0=*/100u, /*M=*/4u,
                                             /*accepted_count=*/3u, /*old_mtp_seq=*/99u, 4096u);
    ASSERT_TRUE(!p.run);
    ASSERT_TRUE(p.zero_skipped_in_commit);
    ASSERT_EQ(p.zero_skipped_pos, 102u);
  }
}

ARCJET_TEST(t42_slot_graph_lru_cache_4way_hit_evict_invalidate_and_1way_mode) {
  using namespace arcjet::models::qwen4;

  ASSERT_EQ(parse_slot_graph_cache_ways(nullptr), 4u);
  ASSERT_EQ(parse_slot_graph_cache_ways(""), 4u);
  ASSERT_EQ(parse_slot_graph_cache_ways("1"), 1u);
  ASSERT_EQ(parse_slot_graph_cache_ways("2"), 2u);
  ASSERT_EQ(parse_slot_graph_cache_ways("4"), 4u);
  ASSERT_EQ(parse_slot_graph_cache_ways("99"), 4u);  // clamped to max 4 ways
  ASSERT_EQ(parse_slot_graph_cache_ways("0"), 1u);   // clamped to min 1 way

  SlotGraphLruPolicy cache(4u);
  const uint32_t bases[5] = {0u, 65536u, 131072u, 196608u, 262144u};

  // Cold-fill 4 distinct conversation slots: 4 misses, 0 evictions
  for (uint32_t i = 0; i < 4u; ++i) {
    const auto r = cache.lookup_or_assign(bases[i]);
    ASSERT_TRUE(!r.hit);
    ASSERT_TRUE(!r.evicted);
    ASSERT_EQ(r.entry_index, i);
  }
  ASSERT_EQ(cache.hits(), 0ULL);
  ASSERT_EQ(cache.misses(), 4ULL);
  ASSERT_EQ(cache.evictions(), 0ULL);

  // Interleave across all 4 active agents (20 switches): 100% cache hits, 0 rerecords!
  // Touch order at end of loop leaves bases[1] (65536) as least-recently-used:
  // touch 0, then 2, then 3 (leaving 1 oldest).
  for (int round = 0; round < 5; ++round) {
    for (uint32_t idx : {3u, 1u, 0u, 2u, 3u}) {
      const auto r = cache.lookup_or_assign(bases[idx]);
      ASSERT_TRUE(r.hit);
      ASSERT_TRUE(!r.evicted);
      ASSERT_EQ(r.entry_index, idx);
    }
  }
  ASSERT_EQ(cache.hits(), 25ULL);
  ASSERT_EQ(cache.misses(), 4ULL);
  ASSERT_EQ(cache.evictions(), 0ULL);

  // 5th distinct slot_base (262144) must evict LRU victim bases[1] (entry 1)!
  {
    const auto r = cache.lookup_or_assign(bases[4]);
    ASSERT_TRUE(!r.hit);
    ASSERT_TRUE(r.evicted);
    ASSERT_EQ(r.entry_index, 1u);
    ASSERT_EQ(r.evicted_slot_base, bases[1]);
    ASSERT_TRUE(!cache.is_resident(bases[1]));
    ASSERT_TRUE(cache.is_resident(bases[0]));
    ASSERT_TRUE(cache.is_resident(bases[2]));
    ASSERT_TRUE(cache.is_resident(bases[3]));
    ASSERT_TRUE(cache.is_resident(bases[4]));
  }
  ASSERT_EQ(cache.evictions(), 1ULL);

  // Model swap / engine reset (`invalidate_all()`): MUST clear all 4 entries!
  cache.invalidate_all();
  ASSERT_EQ(cache.invalidations(), 1ULL);
  for (uint32_t b : bases) {
    ASSERT_TRUE(!cache.is_resident(b));
  }
  {
    const auto r = cache.lookup_or_assign(bases[0]);
    ASSERT_TRUE(!r.hit);
    ASSERT_TRUE(!r.evicted);
  }

  // `ARCJET_SLOT_GRAPH_CACHE=1` restores single-slot rerecord on every base change:
  SlotGraphLruPolicy single(1u);
  ASSERT_TRUE(!single.lookup_or_assign(0u).hit);
  ASSERT_TRUE(single.lookup_or_assign(0u).hit);
  const auto ev = single.lookup_or_assign(65536u);
  ASSERT_TRUE(!ev.hit);
  ASSERT_TRUE(ev.evicted);
  ASSERT_EQ(ev.entry_index, 0u);
  ASSERT_EQ(ev.evicted_slot_base, 0u);

  // Public `Qwen4DecodeGraph::invalidate_recorded()` & `Qwen4MtpRunner::invalidate_graphs()` seams
  // execute with zero heap allocations and increment invalidation counters cleanly:
  Qwen4DecodeGraph dg;
  Qwen4MtpRunner mr;
  g_logic_alloc_count = 0;
  g_logic_track_allocs = true;
  dg.invalidate_recorded();
  mr.invalidate_graphs();
  g_logic_track_allocs = false;
  ASSERT_EQ(g_logic_alloc_count, 0ULL);
  ASSERT_EQ(dg.slot_cache_invalidations(), 1ULL);
  ASSERT_EQ(mr.graph_invalidations(), 1ULL);
}

ARCJET_TEST(t42_wide_verify_xmx_gate_and_sparse_topk_leviathan_chen_tv_zero) {
  using namespace arcjet::models::qwen4;
  using namespace arcjet::xe::gemv;

  // 1. Wide verify XMX gate: M >= 9 only; default ON when D >= 512 or sampled; SIMT=1 overrides.
  ASSERT_TRUE(!resolve_wide_verify_xmx(/*M=*/5u, /*D=*/2048u, /*sampled=*/true, nullptr, nullptr));
  ASSERT_TRUE(resolve_wide_verify_xmx(/*M=*/9u, /*D=*/2048u, /*sampled=*/false, nullptr, nullptr));
  ASSERT_TRUE(!resolve_wide_verify_xmx(/*M=*/9u, /*D=*/128u, /*sampled=*/false, nullptr, nullptr));
  ASSERT_TRUE(resolve_wide_verify_xmx(/*M=*/9u, /*D=*/128u, /*sampled=*/true, nullptr, nullptr));
  ASSERT_TRUE(!resolve_wide_verify_xmx(/*M=*/25u, /*D=*/2048u, /*sampled=*/true, nullptr, "1"));
  ASSERT_TRUE(!resolve_wide_verify_xmx(/*M=*/25u, /*D=*/2048u, /*sampled=*/false, "0", nullptr));
  ASSERT_TRUE(resolve_wide_verify_xmx(/*M=*/25u, /*D=*/128u, /*sampled=*/false, "1", nullptr));

  // 2. Sparse Top-K Leviathan-Chen rejection + residual `(p_t - p_d)_+` verification over 50,000
  //    draws where draft head only covers a subset of tokens with heavily skewed probabilities:
  //    marginal of emitted[0] MUST recover exact target distribution (`TV < 0.01`)!
  constexpr uint32_t V = 12u;
  const float target_logits[V] = {2.2f, 1.8f, 1.5f, 1.1f, 0.7f, 0.4f,
                                  0.1f, -0.3f, -0.8f, -1.2f, -2.0f, -3.5f};
  // Pruned draft head completely misses tokens 0 and 3 (OOV) and over-weights token 5!
  TokenSelectTopKOutput draft_probs{};
  draft_probs.header.count = 4u;
  draft_probs.candidates[0] = {0.55f, 5u};
  draft_probs.candidates[1] = {0.25f, 1u};
  draft_probs.candidates[2] = {0.15f, 2u};
  draft_probs.candidates[3] = {0.05f, 4u};

  constexpr uint32_t kTopK = 6u;
  constexpr float kTemp = 0.8f;
  constexpr float kTopP = 0.90f;

  // Build sorted top-6 target candidates (rows 0 and 1)
  TokenSelectTopKOutput target_tk[2]{};
  target_tk[0].header.count = kTopK;
  for (uint32_t i = 0; i < kTopK; ++i) {
    target_tk[0].candidates[i] = {target_logits[i], i};
  }
  target_tk[1] = target_tk[0];

  // Independent exact target probabilities for top_k=6, temp=0.8, top_p=0.90:
  double w[kTopK]{};
  double z = 0.0;
  for (uint32_t i = 0; i < kTopK; ++i) {
    w[i] = std::exp(static_cast<double>(target_logits[i] - target_logits[0]) / kTemp);
    z += w[i];
  }
  uint32_t active = kTopK;
  double cum = 0.0;
  for (uint32_t i = 0; i < kTopK; ++i) {
    cum += w[i] / z;
    active = i + 1u;
    if (cum >= kTopP) break;
  }
  double asum = 0.0;
  for (uint32_t i = 0; i < active; ++i) asum += w[i];
  std::vector<double> p_exact(V, 0.0);
  for (uint32_t i = 0; i < active; ++i) p_exact[i] = w[i] / asum;

  constexpr uint64_t kTrials = 50000ULL;
  std::vector<uint64_t> counts(V, 0ULL);
  for (uint64_t t = 0ULL; t < kTrials; ++t) {
    const uint64_t seed = 0x123456789ABCDEF0ULL + t * 0x9E3779B97F4A7C15ULL;
    // Draw d0 from draft_probs using independent Philox subseq = 1
    const float u_d = philox_uniform_01(philox4x32_10(static_cast<uint32_t>(seed),
                                                      static_cast<uint32_t>(seed >> 32),
                                                      /*c0=*/50u, /*c1=*/1u).v[0]);
    float csum = 0.0f;
    uint32_t d0 = draft_probs.candidates[draft_probs.header.count - 1u].id;
    for (uint32_t i = 0; i < draft_probs.header.count; ++i) {
      csum += draft_probs.candidates[i].logit;
      if (u_d <= csum) {
        d0 = draft_probs.candidates[i].id;
        break;
      }
    }
    const auto dec = verify_draft_stochastic_sparse_topk(
        &d0, &draft_probs, /*K=*/1u, target_tk, kTemp, kTopP, kTopK, seed, /*pos0=*/50u);
    ASSERT_TRUE(!dec.emitted_tokens.empty());
    counts[dec.emitted_tokens[0]]++;
  }

  double tv = 0.0;
  for (uint32_t v = 0; v < V; ++v) {
    const double emp = static_cast<double>(counts[v]) / static_cast<double>(kTrials);
    tv += 0.5 * std::fabs(emp - p_exact[v]);
    if (p_exact[v] == 0.0) ASSERT_EQ(counts[v], 0ULL);
  }
  ASSERT_TRUE(tv < 0.01);
}

ARCJET_TEST(t42_dynamic_draft_vocab_small_vocab_cap_prevents_oob) {
  using namespace arcjet::models::qwen4;

  // 1. Small-vocab test model (V = 128, static_count = 64):
  //    `max_oov_aligned = ((128 - 64) + 7) & ~7 = 64` -> `dyn_cap == 64`, `fixed_total_rows == 128`
  //    (strictly `<= kMaxVerifyM * V = 640`, eliminating OOB past `verify_logits_{dev,host}_`!).
  {
    std::vector<uint32_t> static_ids(64u);
    for (uint32_t i = 0u; i < 64u; ++i) static_ids[i] = i * 2u;  // even IDs 0..126
    DynamicDraftVocabTracker tracker;
    tracker.init(128u, static_ids.data(), 64u);
    ASSERT_EQ(tracker.static_rows(), 64u);
    ASSERT_EQ(tracker.static_padded_rows(), 64u);
    ASSERT_EQ(tracker.dynamic_capacity(), 64u);
    ASSERT_EQ(tracker.fixed_total_rows(), 128u);
    ASSERT_TRUE(tracker.fixed_total_rows() <= Qwen4MtpRunner::kMaxVerifyM * 128u);

    // Insert all 64 odd OOV tokens, then rewind and re-insert to verify ring wrap at cap = 64
    std::vector<uint32_t> hist;
    for (uint32_t i = 0u; i < 64u; ++i) hist.push_back(i * 2u + 1u);
    std::vector<DynamicVocabSlotUpdate> ups(tracker.dynamic_capacity());
    bool rewound = false;
    g_logic_alloc_count = 0u;
    g_logic_track_allocs = true;
    const uint32_t n_up = tracker.sync_history(hist.data(), hist.size(), 0u, ups.data(),
                                               tracker.dynamic_capacity(), &rewound);
    g_logic_track_allocs = false;
    ASSERT_EQ(g_logic_alloc_count, 0u);
    ASSERT_EQ(n_up, 64u);
    ASSERT_EQ(tracker.active_dynamic_count(), 64u);
    for (uint32_t i = 0u; i < 64u; ++i) {
      ASSERT_TRUE(ups[i].dst_row >= 64u && ups[i].dst_row < 128u);
      ASSERT_TRUE(tracker.contains(i * 2u + 1u));
    }
  }

  // 2. Unaligned small vocab (V = 130, static_count = 61):
  //    `static_padded_rows = 64`, `max_oov_aligned = ((130 - 61) + 7) & ~7 = 72` ->
  //    `fixed_total_rows = 136 <= 5 * 130 = 650`.
  {
    std::vector<uint32_t> static_ids(61u);
    for (uint32_t i = 0u; i < 61u; ++i) static_ids[i] = i;
    DynamicDraftVocabTracker tracker;
    tracker.init(130u, static_ids.data(), 61u);
    ASSERT_EQ(tracker.static_padded_rows(), 64u);
    ASSERT_EQ(tracker.dynamic_capacity(), 72u);
    ASSERT_EQ(tracker.fixed_total_rows(), 136u);
    ASSERT_TRUE(tracker.fixed_total_rows() <= Qwen4MtpRunner::kMaxVerifyM * 130u);
    for (uint32_t r = 61u; r < 136u; ++r) {
      ASSERT_EQ(tracker.vocab_map()[r], kDraftVocabMaskedId);
    }
  }

  // 3. Tiny OOV headroom (V = 256, static_count = 250 -> 6 OOV tokens -> `dyn_cap = 8`, wrap at 8)
  //    and zero OOV headroom (`static_count == V` -> `dyn_cap = 0`).
  {
    std::vector<uint32_t> static_ids(250u);
    for (uint32_t i = 0u; i < 250u; ++i) static_ids[i] = i;
    DynamicDraftVocabTracker tracker;
    tracker.init(256u, static_ids.data(), 250u);
    ASSERT_EQ(tracker.static_padded_rows(), 256u);
    ASSERT_EQ(tracker.dynamic_capacity(), 8u);
    ASSERT_EQ(tracker.fixed_total_rows(), 264u);
    ASSERT_TRUE(tracker.fixed_total_rows() <= Qwen4MtpRunner::kMaxVerifyM * 256u);

    DynamicDraftVocabTracker full_tracker;
    std::vector<uint32_t> all_ids(128u);
    for (uint32_t i = 0u; i < 128u; ++i) all_ids[i] = i;
    full_tracker.init(128u, all_ids.data(), 128u);
    ASSERT_EQ(full_tracker.dynamic_capacity(), 0u);
    ASSERT_EQ(full_tracker.fixed_total_rows(), 128u);
  }
}

// ============================================================================
// Ticket 53 (v1.4) -- Slice 1: Lazy 1-row constrained redraw, grammar fast-forward & CopyPhase
// ============================================================================

namespace {

class MockSeqConstraint final : public arcjet::TokenConstraint {
 public:
  MockSeqConstraint(bool active_init,
                    std::vector<std::vector<uint32_t>> allowed_per_step,
                    uint32_t fallback_tok,
                    std::vector<uint32_t> forced_drafts = {})
      : active_(active_init),
        allowed_per_step_(std::move(allowed_per_step)),
        fallback_tok_(fallback_tok),
        forced_drafts_(std::move(forced_drafts)) {}

  bool active() const noexcept override { return active_; }

  bool allows(uint32_t token) const noexcept override {
    if (!active_) return true;
    if (step_ >= allowed_per_step_.size()) return true;
    const auto& s = allowed_per_step_[step_];
    return std::find(s.begin(), s.end(), token) != s.end();
  }

  void accept(uint32_t token) noexcept override {
    accepted_.push_back(token);
    if (active_) ++step_;
  }

  uint32_t allowed_prefix(const uint32_t* tokens, uint32_t n) const noexcept override {
    if (!active_) return n;
    uint32_t ok = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
      const size_t st = step_ + i;
      if (st < allowed_per_step_.size()) {
        const auto& s = allowed_per_step_[st];
        if (std::find(s.begin(), s.end(), tokens[i]) == s.end()) break;
      }
      ++ok;
    }
    return ok;
  }

  uint32_t propose_drafts(uint32_t* out, uint32_t max_tokens) const override {
    if (!active_ || forced_drafts_.empty()) return 0u;
    const uint32_t n =
        static_cast<uint32_t>(std::min<size_t>(forced_drafts_.size(), max_tokens));
    for (uint32_t i = 0u; i < n; ++i) out[i] = forced_drafts_[i];
    return n;
  }

  bool drafts_are_forced() const noexcept override {
    return active_ && !forced_drafts_.empty();
  }

  void note_refused(uint32_t token) const noexcept override { refused_.push_back(token); }

  uint32_t fallback_token() const noexcept override { return fallback_tok_; }

  const std::vector<uint32_t>& accepted() const noexcept { return accepted_; }
  const std::vector<uint32_t>& refused() const noexcept { return refused_; }

 private:
  bool active_ = true;
  std::vector<std::vector<uint32_t>> allowed_per_step_;
  uint32_t fallback_tok_ = 0u;
  std::vector<uint32_t> forced_drafts_;
  size_t step_ = 0u;
  std::vector<uint32_t> accepted_;
  mutable std::vector<uint32_t> refused_;
};

}  // namespace

ARCJET_TEST(t53_lazy_one_row_constrained_redraw_greedy_and_sampled) {
  using namespace arcjet::models::qwen4;

  // (a) Greedy: all 8 drafts + bonus allowed -> 0 full-logit downloads!
  {
    MockSeqConstraint c(/*active=*/true,
                        {{10}, {11}, {12}, {13}, {14}, {15}, {16}, {17}, {18}},
                        /*fallback=*/0u);
    const uint32_t drafts[8] = {10, 11, 12, 13, 14, 15, 16, 17};
    const uint32_t target[9] = {10, 11, 12, 13, 14, 15, 16, 17, 18};
    uint32_t fetch_calls = 0u;
    std::vector<uint32_t> emitted;
    uint64_t redraws = 0u;
    const uint32_t acc = verify_sequence_lazy_constrained_greedy(
        drafts, 8u, target, 32u, c,
        [&](uint32_t) -> const float* {
          ++fetch_calls;
          return nullptr;
        },
        emitted, &redraws);
    ASSERT_EQ(acc, 8u);
    ASSERT_EQ(fetch_calls, 0u);
    ASSERT_EQ(redraws, 0u);
    ASSERT_EQ(emitted.size(), size_t(9));
    ASSERT_EQ(c.accepted().size(), size_t(9));
    ASSERT_TRUE(c.refused().empty());
  }

  // (b1) Greedy: first refusal at row j=3 -> downloads ONLY row 3, redraws, truncates to j+1=4!
  {
    MockSeqConstraint c(/*active=*/true,
                        {{10}, {11}, {12}, {5, 6}, {14}},
                        /*fallback=*/5u);
    const uint32_t drafts[8] = {10, 11, 12, 13, 14, 15, 16, 17};
    const uint32_t target[9] = {10, 11, 12, 13, 14, 15, 16, 17, 18};
    std::vector<float> row3_logits(32u, -5.0f);
    row3_logits[13] = 10.0f;  // highest overall, but refused
    row3_logits[6] = 4.5f;    // highest allowed
    row3_logits[5] = 2.0f;    // allowed but lower
    uint32_t fetch_calls = 0u;
    uint32_t last_fetched_row = 999u;
    std::vector<uint32_t> emitted;
    uint64_t redraws = 0u;
    const uint32_t acc = verify_sequence_lazy_constrained_greedy(
        drafts, 8u, target, 32u, c,
        [&](uint32_t row) -> const float* {
          ++fetch_calls;
          last_fetched_row = row;
          return row3_logits.data();
        },
        emitted, &redraws);
    ASSERT_EQ(acc, 3u);
    ASSERT_EQ(fetch_calls, 1u);
    ASSERT_EQ(last_fetched_row, 3u);
    ASSERT_EQ(redraws, 1u);
    ASSERT_EQ(emitted.size(), size_t(4));
    ASSERT_EQ(emitted[0], 10u);
    ASSERT_EQ(emitted[1], 11u);
    ASSERT_EQ(emitted[2], 12u);
    ASSERT_EQ(emitted[3], 6u);
    ASSERT_EQ(c.refused().size(), size_t(1));
    ASSERT_EQ(c.refused()[0], 13u);
    ASSERT_EQ(c.accepted().size(), size_t(4));
    ASSERT_EQ(c.accepted()[3], 6u);
  }

  // (b2) Sampled: honors min_p on single-row refusal redraw and truncates cleanly!
  {
    MockSeqConstraint c(/*active=*/true,
                        {{10}, {11}, {5, 6}},
                        /*fallback=*/5u);
    const uint32_t drafts[4] = {10, 11, 12, 13};
    const uint32_t target[5] = {10, 11, 12, 13, 14};
    std::vector<float> row2_logits(32u, -20.0f);
    row2_logits[12] = 10.0f;  // refused
    row2_logits[6] = 5.0f;    // allowed, dominates min_p=0.5
    row2_logits[5] = 0.0f;    // allowed, exp(-5) = 0.0067 < 0.5 -> filtered out by min_p!
    uint32_t fetch_calls = 0u;
    uint32_t last_row = 999u;
    std::vector<uint32_t> emitted;
    uint64_t redraws = 0u;
    const uint32_t acc = verify_sequence_lazy_constrained_sampled(
        drafts, 4u, target, 32u, /*temperature=*/1.0f, /*top_p=*/1.0f, /*top_k=*/0u,
        /*min_p=*/0.5f, /*seed64=*/12345ULL, /*pos0=*/100u, c,
        [&](uint32_t row) -> const float* {
          ++fetch_calls;
          last_row = row;
          return row2_logits.data();
        },
        emitted, &redraws);
    ASSERT_EQ(acc, 2u);
    ASSERT_EQ(fetch_calls, 1u);
    ASSERT_EQ(last_row, 2u);
    ASSERT_EQ(redraws, 1u);
    ASSERT_EQ(emitted.size(), size_t(3));
    ASSERT_EQ(emitted[2], 6u);
    ASSERT_EQ(c.refused().size(), size_t(1));
    ASSERT_EQ(c.refused()[0], 12u);
  }

  // (c) Deterministic grammar fast-forward drafting (`drafts_are_forced()`).
  {
    MockSeqConstraint c(/*active=*/true, {{20}, {21}, {22}}, /*fallback=*/20u, {20, 21, 22});
    uint32_t out_drafts[4] = {};
    bool forced = false;
    const uint32_t got = pick_grammar_forced_drafts(c, 100u, out_drafts, 4u, &forced);
    ASSERT_TRUE(forced);
    ASSERT_EQ(got, 3u);
    ASSERT_EQ(out_drafts[0], 20u);
    ASSERT_EQ(out_drafts[1], 21u);
    ASSERT_EQ(out_drafts[2], 22u);
  }

  // (d) CopyPhase inference from active constraint and structural tokens.
  {
    const uint32_t think_hist[] = {10u, 248068u, 42u, 43u};
    ASSERT_EQ(static_cast<uint8_t>(infer_copy_phase(false, think_hist, 4u)),
              static_cast<uint8_t>(CopyPhase::kThink));
    const uint32_t prose_hist[] = {10u, 248068u, 42u, 248069u, 99u};
    ASSERT_EQ(static_cast<uint8_t>(infer_copy_phase(false, prose_hist, 5u)),
              static_cast<uint8_t>(CopyPhase::kProse));
    const uint32_t tool_hist[] = {10u, 248058u, 77u};
    ASSERT_EQ(static_cast<uint8_t>(infer_copy_phase(false, tool_hist, 3u)),
              static_cast<uint8_t>(CopyPhase::kCodeOrTool));
    ASSERT_EQ(static_cast<uint8_t>(infer_copy_phase(true, prose_hist, 5u)),
              static_cast<uint8_t>(CopyPhase::kCodeOrTool));

    // Item #5 regression: 400-token <think> block (exceeding old 256-token cap) stays in kThink!
    std::vector<uint32_t> long_think;
    long_think.push_back(248068u);  // <think>
    for (uint32_t i = 0u; i < 400u; ++i) long_think.push_back(100u + (i % 50u));
    ASSERT_EQ(static_cast<uint8_t>(infer_copy_phase(false, long_think.data(), long_think.size())),
              static_cast<uint8_t>(CopyPhase::kThink));

    // Item #9 regression: min_p == 1.0f keeps only max_l token(s) in sample_logits_host_masked.
    MockSeqConstraint minp1_c(/*active=*/true, {{3u, 4u}}, /*fallback=*/3u);
    std::vector<float> l1(16u, -10.0f);
    l1[3] = 5.0f;
    l1[4] = 4.99f;
    for (uint32_t p = 0u; p < 16u; ++p) {
      ASSERT_EQ(sample_logits_host_masked(l1.data(), 16u, 1.0f, 1.0f, 0u, 1.0f, 999ULL, p, minp1_c),
                3u);
    }
  }
}

// ============================================================================
// Ticket 53 (v1.4) -- Slice 2: Fast Path B top_k==0 & DecodeGraph DualPivotSample
// ============================================================================

ARCJET_TEST(t53_fast_path_b_dual_pivot_and_decode_graph_sample_contract) {
  using namespace arcjet::models::qwen4;

  // 1. Fast Path B Dual-Pivot eligibility:
  //    - top_k == 0 with top_p < 1.0 or min_p > 0.0
  //    - Item #4 regression: ANY top_k (including 0 < top_k <= 256) with min_p > 0.0!
  ASSERT_TRUE(mtp_fast_path_b_dual_pivot_eligible(/*temperature=*/0.8f, /*top_k=*/0u,
                                                  /*top_p=*/0.95f, /*min_p=*/0.0f));
  ASSERT_TRUE(mtp_fast_path_b_dual_pivot_eligible(/*temperature=*/0.8f, /*top_k=*/0u,
                                                  /*top_p=*/1.0f, /*min_p=*/0.05f));
  ASSERT_TRUE(mtp_fast_path_b_dual_pivot_eligible(/*temperature=*/0.8f, /*top_k=*/0u,
                                                  /*top_p=*/0.9f, /*min_p=*/0.05f));
  ASSERT_TRUE(mtp_fast_path_b_dual_pivot_eligible(/*temperature=*/0.8f, /*top_k=*/40u,
                                                  /*top_p=*/0.95f, /*min_p=*/0.05f));
  ASSERT_TRUE(!mtp_fast_path_b_dual_pivot_eligible(/*temperature=*/0.0f, /*top_k=*/0u,
                                                   /*top_p=*/0.95f, /*min_p=*/0.0f));
  ASSERT_TRUE(!mtp_fast_path_b_dual_pivot_eligible(/*temperature=*/0.8f, /*top_k=*/40u,
                                                   /*top_p=*/0.95f, /*min_p=*/0.0f));

  // 2. DecodeSelectMode::DualPivotSample enum & Qwen4DecodeGraph::execute_step_sample contract
  ASSERT_EQ(static_cast<uint8_t>(DecodeSelectMode::DualPivotSample), uint8_t(3));
  Qwen4DecodeGraph graph;
  uint32_t tok_out = 0u;
  size_t bytes_out = 999u;
  auto r = graph.execute_step_sample(/*token_id=*/42u, /*temperature=*/0.7f, /*top_k=*/0u,
                                     /*top_p=*/0.95f, /*min_p=*/0.05f, /*seed64=*/777ULL,
                                     &tok_out, &bytes_out);
  ASSERT_TRUE(!r.ok());  // Uninitialized / non-GPU cleanly returns error without crashing
}

// ============================================================================
// Ticket 53 (v1.4) -- Slice 4: MoE AdaptiveK, SVIP, HybridSpec, LeapQuant,
//                     DFlash2DraftProvider, HI4/LO4 concept, and T54 accessors
// ============================================================================

namespace {

class MockDFlash2Provider final : public arcjet::models::qwen4::DFlash2DraftProvider {
 public:
  explicit MockDFlash2Provider(std::vector<uint32_t> block) : block_(std::move(block)) {}
  bool ready() const noexcept override { return !block_.empty(); }
  uint32_t propose_block(const float* h_backbone,
                         uint32_t cur_tok,
                         uint32_t k,
                         uint32_t* out_drafts) override {
    (void)h_backbone;
    last_cur_tok_ = cur_tok;
    ++calls_;
    if (!out_drafts || k == 0u) return 0u;
    const uint32_t n = static_cast<uint32_t>(std::min<size_t>(block_.size(), k));
    for (uint32_t i = 0u; i < n; ++i) out_drafts[i] = block_[i];
    return n;
  }
  uint32_t calls() const noexcept { return calls_; }
  uint32_t last_cur_tok() const noexcept { return last_cur_tok_; }

 private:
  std::vector<uint32_t> block_;
  uint32_t calls_ = 0u;
  uint32_t last_cur_tok_ = 0u;
};

struct MockWeightsNoHi4 {};
struct MockWeightsWithHi4 {
  bool has_hi4_lo4_lm_head() const noexcept { return true; }
  arcjet::xe::gemv::Hi4Lo4MatrixView hi4_lo4_lm_head() const noexcept { return {}; }
};

}  // namespace

ARCJET_TEST(t53_moe_adaptive_k_svip_hybridspec_leapquant_dflash2_and_t54_accessors) {
  using namespace arcjet::models::qwen4;

  // 1. MoE-Aware AdaptiveK (`ARCJET_ADAPTIVE_K_MOE=1` default ON, kill-switch `0`)
  ASSERT_TRUE(parse_adaptive_k_moe_env(nullptr));
  ASSERT_TRUE(parse_adaptive_k_moe_env("1"));
  ASSERT_TRUE(!parse_adaptive_k_moe_env("0"));
  ASSERT_EQ(adaptive_k_moe_optimal(0.20, 0.14), 1u);
  ASSERT_EQ(adaptive_k_moe_optimal(0.50, 0.14), 2u);
  ASSERT_EQ(adaptive_k_moe_optimal(0.65, 0.14), 3u);
  ASSERT_EQ(adaptive_k_moe_optimal(0.85, 0.14), 4u);

  // Union-aware model (Ticket 04 default): p ~ 0.52 -> short-context tok/ms optimum is K=1.
  // Ticket 19: pin the legacy V1 policy path (V2 is covered by the mtp_t19_v2_* tests).
  AdaptiveKController moe_ctrl(3u);
  moe_ctrl.set_adaptive_v2(false);
  moe_ctrl.set_moe_cost_enabled(true);
  for (int i = 0; i < 8; ++i) (void)moe_ctrl.observe(3u, 1u);  // p ~ 0.52 -> K=1
  ASSERT_EQ(moe_ctrl.current_k(), 1u);

  // Legacy linear-model kill-switch (`ARCJET_ADAPTIVE_K_MOE=0`): original thresholds -> K=2.
  AdaptiveKController legacy_ctrl(3u);
  legacy_ctrl.set_moe_cost_enabled(false);
  legacy_ctrl.set_alpha_moe(0.14);
  for (int i = 0; i < 8; ++i) (void)legacy_ctrl.observe(3u, 1u);
  ASSERT_EQ(legacy_ctrl.current_k(), 2u);

  // 2. SVIP draft-entropy early stop (`ARCJET_SVIP_ENTROPY` opt-in default OFF = 0.0f)
  ASSERT_EQ(parse_svip_entropy_env(nullptr), 0.0f);
  ASSERT_EQ(parse_svip_entropy_env("0"), 0.0f);
  ASSERT_TRUE(std::fabs(parse_svip_entropy_env("1.5") - 1.5f) < 1e-6f);
  // Item #8 regression: reject trailing garbage, negative, NaN/Inf
  ASSERT_EQ(parse_svip_entropy_env("1.5abc"), 0.0f);
  ASSERT_EQ(parse_svip_entropy_env("-0.25"), 0.0f);
  ASSERT_EQ(parse_svip_entropy_env("nan"), 0.0f);
  ASSERT_EQ(parse_svip_entropy_env("inf"), 0.0f);

  // 3. HybridSpec router-boundary truncation (`ARCJET_HYBRID_SPEC` opt-in default OFF)
  // Item #8 regression: case-insensitive 1/0/true/false/yes/no/on/off
  ASSERT_TRUE(!parse_hybrid_spec_env(nullptr));
  ASSERT_TRUE(!parse_hybrid_spec_env("0"));
  ASSERT_TRUE(!parse_hybrid_spec_env("No"));
  ASSERT_TRUE(!parse_hybrid_spec_env("OFF"));
  ASSERT_TRUE(parse_hybrid_spec_env("1"));
  ASSERT_TRUE(parse_hybrid_spec_env("Yes"));
  ASSERT_TRUE(parse_hybrid_spec_env("True"));
  ASSERT_EQ(hybrid_spec_trim_draft_k(/*proposed_k=*/4u, /*est_unique=*/30u, /*budget=*/0u), 4u);
  ASSERT_EQ(hybrid_spec_trim_draft_k(/*proposed_k=*/4u, /*est_unique=*/20u, /*budget=*/24u), 4u);
  ASSERT_TRUE(hybrid_spec_trim_draft_k(/*proposed_k=*/4u, /*est_unique=*/32u, /*budget=*/16u) < 4u);
  ASSERT_TRUE(hybrid_spec_trim_draft_k(/*proposed_k=*/4u, /*est_unique=*/64u, /*budget=*/8u) >= 1u);

  // 4. LeapQuant opt-in hook (`ARCJET_LEAP_QUANT` default OFF)
  ASSERT_TRUE(!parse_leap_quant_env(nullptr));
  ASSERT_TRUE(!parse_leap_quant_env("0"));
  ASSERT_TRUE(parse_leap_quant_env("1"));

  // 5. DFlash2DraftProvider seam + try_dflash2_propose hook + Qwen4MtpRunner T54 accessors
  MockDFlash2Provider dflash({101u, 102u, 103u});
  Qwen4MtpRunner runner;
  ASSERT_TRUE(runner.dflash2_provider() == nullptr);
  ASSERT_EQ(try_dflash2_propose(nullptr, nullptr, 55u, 4u, 200u, nullptr), 0u);
  runner.set_dflash2_provider(&dflash);
  ASSERT_TRUE(runner.dflash2_provider() == &dflash);
  uint32_t out_d[4] = {};
  const uint32_t got = try_dflash2_propose(runner.dflash2_provider(), nullptr, 55u, 4u, 200u, out_d);
  ASSERT_EQ(got, 3u);
  ASSERT_EQ(out_d[0], 101u);
  ASSERT_EQ(out_d[2], 103u);
  ASSERT_EQ(dflash.last_cur_tok(), 55u);
  ASSERT_EQ(dflash.calls(), 1u);
  // Out-of-vocab draft ID must be rejected cleanly (returns 0 -> fallback to neural MTP)
  ASSERT_EQ(try_dflash2_propose(runner.dflash2_provider(), nullptr, 55u, 4u, 102u, out_d), 0u);

  // Read-only T54 accessors (safe on default-constructed runner)
  ASSERT_TRUE(!runner.has_sub4_draft_head());
  ASSERT_EQ(runner.draft_head().rows, 0u);
  ASSERT_TRUE(runner.draft_vocab_map_dev() == nullptr);
  ASSERT_EQ(runner.draft_head_active_rows(), 0u);
  ASSERT_EQ(runner.draft_head_rows(), 0u);
  ASSERT_TRUE(runner.copy_block_sampled_enabled());

  // 6. C++20 `HasHi4Lo4LmHead` concept verification
  static_assert(!HasHi4Lo4LmHead<MockWeightsNoHi4>);
  static_assert(HasHi4Lo4LmHead<MockWeightsWithHi4>);
}


// ============================================================================
// Ticket 19 (v15): Adaptive-K V2 - per-depth acceptance EMA, fresh measured
// costs, direct jump/hysteresis, lookup exclusion and V1 fallback.
// ============================================================================

ARCJET_TEST(mtp_t19_v2_per_depth_ema_and_expected_tokens) {
  using namespace arcjet::models::qwen4;
  AdaptiveKAcceptance acc;
  ASSERT_NEAR(acc.at(1u), 0.75, 1e-12);
  ASSERT_NEAR(acc.at(2u), 0.5625, 1e-12);
  ASSERT_NEAR(acc.at(3u), 0.421875, 1e-12);
  ASSERT_NEAR(acc.at(4u), 0.31640625, 1e-12);
  ASSERT_NEAR(acc.expected_tokens(0u), 1.0, 1e-12);
  ASSERT_NEAR(acc.expected_tokens(1u), 1.75, 1e-12);
  ASSERT_NEAR(acc.expected_tokens(2u), 1.0 + 0.75 + 0.5625, 1e-12);
  ASSERT_NEAR(acc.expected_tokens(4u),
              1.0 + 0.75 + 0.5625 + 0.421875 + 0.31640625, 1e-12);

  // One step drafting 3 tokens and accepting 2 updates depths 1..3 only.
  acc.observe(3u, 2u);
  ASSERT_NEAR(acc.at(1u), 0.8125, 1e-12);
  ASSERT_NEAR(acc.at(2u), 0.671875, 1e-12);
  ASSERT_NEAR(acc.at(3u), 0.421875 * 0.75, 1e-12);
  ASSERT_NEAR(acc.at(4u), 0.31640625, 1e-12);
  // Drafted K=2 updates depths 1..2 only; deeper estimates stay untouched.
  const double p1_after_32 = acc.at(1u);
  const double p2_after_32 = acc.at(2u);
  const double p3_before = acc.at(3u);
  const double p4_before = acc.at(4u);
  acc.observe(2u, 1u);
  ASSERT_NEAR(acc.at(1u), 0.75 * p1_after_32 + 0.25, 1e-12);
  ASSERT_NEAR(acc.at(2u), 0.75 * p2_after_32, 1e-12);
  ASSERT_NEAR(acc.at(3u), p3_before, 1e-12);
  ASSERT_NEAR(acc.at(4u), p4_before, 1e-12);
  // accepted > drafted clamps to drafted.
  const double p1_before_clamp = acc.at(1u);
  const double p2_before_clamp = acc.at(2u);
  acc.observe(2u, 99u);
  ASSERT_NEAR(acc.at(1u), 0.75 * p1_before_clamp + 0.25, 1e-12);
  ASSERT_NEAR(acc.at(2u), 0.75 * p2_before_clamp + 0.25, 1e-12);
  // drafted 0 is a no-op; clamping holds [0,1] on saturation.
  const double p1_before_zero = acc.at(1u);
  acc.observe(0u, 0u);
  ASSERT_NEAR(acc.at(1u), p1_before_zero, 1e-12);
  AdaptiveKAcceptance sat;
  for (int i = 0; i < 200; ++i) sat.observe(4u, 4u);
  ASSERT_NEAR(sat.at(1u), 1.0, 1e-12);
  ASSERT_NEAR(sat.at(4u), 1.0, 1e-12);
  for (int i = 0; i < 200; ++i) sat.observe(4u, 0u);
  ASSERT_NEAR(sat.at(1u), 0.0, 1e-12);
  ASSERT_NEAR(sat.at(4u), 0.0, 1e-12);

  // Non-geometric E(K) from the prompt-A per-depth curve P=(.815,.407,.111,.030).
  const std::array<double, 5> prompt_a = {0.0, 0.815, 0.407, 0.111, 0.030};
  ASSERT_NEAR(adaptive_k_v2_expected_tokens(prompt_a, 0u), 1.0, 1e-12);
  ASSERT_NEAR(adaptive_k_v2_expected_tokens(prompt_a, 1u), 1.815, 1e-12);
  ASSERT_NEAR(adaptive_k_v2_expected_tokens(prompt_a, 2u), 2.222, 1e-12);
  ASSERT_NEAR(adaptive_k_v2_expected_tokens(prompt_a, 3u), 2.333, 1e-12);
  ASSERT_NEAR(adaptive_k_v2_expected_tokens(prompt_a, 4u), 2.363, 1e-12);
  // A single geometric p=0.815 fit would give E(3)=3.020 != 2.333.
  ASSERT_TRUE(std::fabs(adaptive_k_v2_expected_tokens(prompt_a, 3u) - 3.020225) > 0.5);
  // Out-of-range probabilities are clamped.
  const std::array<double, 5> wild = {0.0, 2.0, -1.0, 1.5, -3.0};
  ASSERT_NEAR(adaptive_k_v2_expected_tokens(wild, 4u), 1.0 + 1.0 + 0.0 + 1.0 + 0.0, 1e-12);
}

ARCJET_TEST(mtp_t19_v2_cost_model_selection_and_caps) {
  using namespace arcjet::models::qwen4;
  AdaptiveKCostModelV2 m{};
  // Verify table at ~2K: fresh M=1/M=4/M=5 anchors from windows 13/14/15 (M=5 90 ms V3
  // single-pass); M=2/M=3 are window-10b anchors pending fresh NAS fixed-K1/K2 profiles.
  ASSERT_NEAR(adaptive_k_v2_verify_ms(1u, 2048u, m), 43.8, 1e-9);
  ASSERT_NEAR(adaptive_k_v2_verify_ms(2u, 2048u, m), 52.6, 1e-9);
  ASSERT_NEAR(adaptive_k_v2_verify_ms(3u, 2048u, m), 59.0, 1e-9);
  ASSERT_NEAR(adaptive_k_v2_verify_ms(4u, 2048u, m), 64.5, 1e-9);
  ASSERT_NEAR(adaptive_k_v2_verify_ms(5u, 2048u, m), 90.0, 1e-9);
  ASSERT_NEAR(adaptive_k_v2_verify_ms(4u, 16384u, m), 64.5 + 0.20 * 4.0 * 14.0, 1e-9);
  ASSERT_NEAR(adaptive_k_v2_verify_ms(4u, 65536u, m), 64.5 + 0.20 * 4.0 * 62.0, 1e-9);
  ASSERT_NEAR(adaptive_k_v2_verify_ms(4u, 0u, m), 64.5, 1e-9);  // no credit below ref
  ASSERT_TRUE(adaptive_k_v2_verify_ms(2u, 2048u, m) > adaptive_k_v2_verify_ms(1u, 2048u, m));
  ASSERT_TRUE(adaptive_k_v2_verify_ms(3u, 2048u, m) > adaptive_k_v2_verify_ms(2u, 2048u, m));
  ASSERT_TRUE(adaptive_k_v2_verify_ms(4u, 2048u, m) > adaptive_k_v2_verify_ms(3u, 2048u, m));
  ASSERT_TRUE(adaptive_k_v2_verify_ms(5u, 2048u, m) > adaptive_k_v2_verify_ms(4u, 2048u, m));
  ASSERT_NEAR(adaptive_k_v2_draft_ms(0u, m), 0.0, 1e-12);
  ASSERT_NEAR(adaptive_k_v2_draft_ms(1u, m), 2.6, 1e-12);
  ASSERT_NEAR(adaptive_k_v2_draft_ms(3u, m), 7.8, 1e-12);
  ASSERT_NEAR(adaptive_k_v2_draft_ms(4u, m), 10.4, 1e-12);

  const std::array<double, 5> prompt_a = {0.0, 0.815, 0.407, 0.111, 0.030};
  const std::array<double, 5> pp2048 = {0.0, 0.75, 0.73, 0.73, 0.69};
  const std::array<double, 5> loop_high = {0.0, 0.94, 0.94, 0.94, 0.94};
  const std::array<double, 5> low_512 = {0.0, 0.486, 0.216, 0.081, 0.030};

  // Fresh costs: K=4 (M=5=90 ms) is dominated by K=3 on flat/high curves, steep prompt-A
  // picks K=2, low-accept pp512 picks K=1, and very low p parks at K=0.
  ASSERT_EQ(adaptive_k_v2_select(prompt_a, 2048u, m), 2u);
  ASSERT_EQ(adaptive_k_v2_select(pp2048, 2048u, m), 3u);
  ASSERT_EQ(adaptive_k_v2_select(loop_high, 2048u, m), 3u);
  ASSERT_EQ(adaptive_k_v2_select(low_512, 2048u, m), 1u);
  ASSERT_EQ(adaptive_k_v2_select(std::array<double, 5>{0.0, 0.10, 0.05, 0.01, 0.0}, 2048u, m), 0u);
  ASSERT_EQ(adaptive_k_v2_select(
                std::array<double, 5>{0.0, 0.25, 0.0625, 0.015625, 0.00390625}, 2048u, m),
            0u);
  ASSERT_EQ(adaptive_k_v2_select(std::array<double, 5>{0.0, 0.30, 0.09, 0.027, 0.0081}, 2048u, m),
            1u);

  // In-request calibration (measured/predicted) with fast M=5 (74/90) flips flat/high curves
  // to K=4 while steep prompt-A remains K=2.
  const std::array<double, 6> cal_fast = {0.0, 1.0, 1.0, 1.0, 1.0, 74.0 / 90.0};
  ASSERT_EQ(adaptive_k_v2_select(pp2048, 2048u, m, AdaptiveKPolicyCaps{}, &cal_fast), 4u);
  ASSERT_EQ(adaptive_k_v2_select(loop_high, 2048u, m, AdaptiveKPolicyCaps{}, &cal_fast), 4u);
  ASSERT_EQ(adaptive_k_v2_select(prompt_a, 2048u, m, AdaptiveKPolicyCaps{}, &cal_fast), 2u);
  ASSERT_NEAR(adaptive_k_v2_verify_ms(5u, 2048u, m, &cal_fast), 74.0, 1e-9);

  // Long-context cap preserved (default K <= 3 at >=64K); QSA growth makes K=0 win at p=.30.
  ASSERT_EQ(adaptive_k_max_k(65535u), 4u);
  ASSERT_EQ(adaptive_k_max_k(65536u), 3u);
  ASSERT_TRUE(adaptive_k_v2_select(loop_high, 65536u, m) <= 3u);
  AdaptiveKPolicyCaps cap2{};
  cap2.long_ctx_max_k = 2u;
  ASSERT_EQ(adaptive_k_v2_select(loop_high, 70000u, m, cap2), 2u);
  ASSERT_EQ(adaptive_k_v2_select(std::array<double, 5>{0.0, 0.30, 0.09, 0.027, 0.0081}, 65536u, m),
            0u);
  AdaptiveKPolicyCaps no_zero{};
  no_zero.allow_zero = false;
  ASSERT_EQ(adaptive_k_v2_select(std::array<double, 5>{0.0, 0.05, 0.01, 0.0, 0.0}, 2048u, m,
                                 no_zero),
            1u);

  // Ties prefer smaller K (ascending scan with 1e-12 strict-improvement epsilon).
  const double p1_tie = 55.2 / 43.8 - 1.0;
  const std::array<double, 5> tie01 = {0.0, p1_tie, 0.0, 0.0, 0.0};
  ASSERT_NEAR(adaptive_k_v2_score(0u, tie01, 2048u, m),
              adaptive_k_v2_score(1u, tie01, 2048u, m), 1e-13);
  ASSERT_EQ(adaptive_k_v2_select(tie01, 2048u, m), 0u);
  const double p1 = 0.8;
  const double cost1 = 52.6 + 2.6;
  const double cost2 = 59.0 + 5.2;
  const double p2 = (1.0 + p1) * (cost2 - cost1) / cost1;
  const std::array<double, 5> tie12 = {0.0, p1, p2, 0.0, 0.0};
  ASSERT_NEAR(adaptive_k_v2_score(1u, tie12, 2048u, m),
              adaptive_k_v2_score(2u, tie12, 2048u, m), 1e-13);
  ASSERT_EQ(adaptive_k_v2_select(tie12, 2048u, m), 1u);
}

ARCJET_TEST(mtp_t19_v2_controller_direct_jump_hysteresis_lookup_park_cap_and_calibration) {
  using namespace arcjet::models::qwen4;

  // Env parsing: default ON; explicit false spellings restore V1; invalid falls back to default.
  ASSERT_TRUE(!parse_mtp_adaptive_v2_env(nullptr));
  ASSERT_TRUE(!parse_mtp_adaptive_v2_env(""));
  ASSERT_TRUE(parse_mtp_adaptive_v2_env("1"));
  ASSERT_TRUE(parse_mtp_adaptive_v2_env("true"));
  ASSERT_TRUE(parse_mtp_adaptive_v2_env("Yes"));
  ASSERT_TRUE(parse_mtp_adaptive_v2_env("ON"));
  ASSERT_TRUE(!parse_mtp_adaptive_v2_env("0"));
  ASSERT_TRUE(!parse_mtp_adaptive_v2_env("false"));
  ASSERT_TRUE(!parse_mtp_adaptive_v2_env("No"));
  ASSERT_TRUE(!parse_mtp_adaptive_v2_env("off"));
  ASSERT_TRUE(!parse_mtp_adaptive_v2_env("2"));      // invalid -> default OFF
  ASSERT_TRUE(!parse_mtp_adaptive_v2_env("truee"));  // trailing garbage -> default OFF
  ASSERT_TRUE(parse_mtp_adaptive_v2_env("1", false));
  ASSERT_TRUE(!parse_mtp_adaptive_v2_env("2", false));

  AdaptiveKController ctrl(3u);
  ASSERT_TRUE(ctrl.adaptive_v2());
  ASSERT_NEAR(ctrl.p_hat(1u), 0.75, 1e-12);
  ASSERT_EQ(ctrl.neural_steps_observed(), 0u);

  // Direct upward jump: starting at K=1, one full accept jumps straight to K=3 (past K=2).
  {
    AdaptiveKController jump(1u);
    const uint32_t k = jump.observe(1u, 1u, 2048u);
    ASSERT_EQ(k, 3u);
    ASSERT_EQ(jump.current_k(), 3u);
    ASSERT_EQ(jump.last_opt_k(), 3u);
  }

  // High-accept loop: fresh M=5=90 ms dominates K=4 -> stays K=3; with faster M=5 the
  // optimistic K+1 probe learns depth 4 and K=4 wins and stays.
  {
    AdaptiveKController loop_default(3u);
    for (int i = 0; i < 10; ++i) {
      (void)loop_default.observe(loop_default.current_k(), loop_default.current_k(), 2048u);
    }
    ASSERT_EQ(loop_default.current_k(), 3u);
    ASSERT_NEAR(loop_default.p_hat(1u), 1.0, 0.05);

    AdaptiveKController loop_fast(3u);
    AdaptiveKCostModelV2 fast{};
    fast.verify_ms_ref[5] = 74.0;
    loop_fast.set_cost_model_v2(fast);
    for (int i = 0; i < 10; ++i) {
      (void)loop_fast.observe(loop_fast.current_k(), loop_fast.current_k(), 2048u);
    }
    ASSERT_EQ(loop_fast.current_k(), 4u);
    ASSERT_TRUE(loop_fast.p_hat(4u) > 0.6);
  }

  // Hysteresis: a small relative score drop (<20%) moves down only ONE step even when argmax
  // is 2 steps lower (default model, starting K=4, accepted depths 0,1,0,0 -> final K=2).
  {
    AdaptiveKController hyst(4u);
    const uint32_t acc[4] = {0u, 1u, 0u, 0u};
    uint32_t k = 4u;
    for (uint32_t a : acc) {
      const uint32_t drafted = hyst.current_k();
      k = hyst.observe(drafted, a > drafted ? drafted : a, 2048u);
    }
    ASSERT_EQ(k, 2u);
  }
  // Large score drop (>=20%) jumps directly to argmax (opt=2, drop~49% from K=4).
  {
    AdaptiveKController big(4u);
    AdaptiveKCostModelV2 model{};
    model.verify_ms_ref[4] = 80.0;
    model.verify_ms_ref[5] = 150.0;
    big.set_cost_model_v2(model);
    const uint32_t k = big.observe(4u, 0u, 2048u);
    ASSERT_EQ(k, 2u);
    ASSERT_EQ(big.last_opt_k(), 2u);
  }

  // Lookup and grammar-forced steps do not feed P_hat or move K under V2; they are counted.
  {
    AdaptiveKController c(3u);
    for (int i = 0; i < 3; ++i) (void)c.observe(3u, 3u, 2048u);
    const double p1 = c.p_hat(1u), p2 = c.p_hat(2u), p3 = c.p_hat(3u), p4 = c.p_hat(4u);
    const uint32_t k_before = c.current_k();
    const uint32_t neural_before = c.neural_steps_observed();
    const uint32_t steps_before = c.steps_observed();
    for (int i = 0; i < 5; ++i) {
      ASSERT_EQ(c.observe(3u, 0u, 2048u, AdaptiveKStepSource::kLookup), k_before);
      ASSERT_EQ(c.observe(3u, 0u, 2048u, AdaptiveKStepSource::kForced), k_before);
    }
    ASSERT_NEAR(c.p_hat(1u), p1, 1e-12);
    ASSERT_NEAR(c.p_hat(2u), p2, 1e-12);
    ASSERT_NEAR(c.p_hat(3u), p3, 1e-12);
    ASSERT_NEAR(c.p_hat(4u), p4, 1e-12);
    ASSERT_EQ(c.current_k(), k_before);
    ASSERT_EQ(c.neural_steps_observed(), neural_before);
    ASSERT_EQ(c.steps_observed(), steps_before);
    ASSERT_EQ(c.skipped_lookup_steps(), 5u);
    ASSERT_EQ(c.skipped_forced_steps(), 5u);
    (void)c.observe(3u, 0u, 2048u);  // next neural step feeds P_hat again
    ASSERT_TRUE(c.p_hat(1u) < p1);
    ASSERT_EQ(c.neural_steps_observed(), neural_before + 1u);
    MtpStats st{};
    ASSERT_EQ(st.adaptive_v2, 0u);
    ASSERT_EQ(st.adaptive_feed_steps, 0u);
    ASSERT_EQ(st.adaptive_lookup_skipped, 0u);
    ASSERT_EQ(st.adaptive_forced_skipped, 0u);
  }

  // V1 fallback (ARCJET_MTP_ADAPTIVE_V2=0 semantics) restores the old policy: lookup steps
  // still feed the old geometric EMA and can move K.
  {
    AdaptiveKController v1(3u);
    v1.set_adaptive_v2(false);
    v1.reset(3u);  // reset clears per-request state but preserves the policy flag
    ASSERT_TRUE(!v1.adaptive_v2());
    ASSERT_NEAR(v1.p_hat(1u), 0.75, 1e-12);
    for (int i = 0; i < 12; ++i) {
      (void)v1.observe(3u, 0u, 2048u, AdaptiveKStepSource::kLookup);
    }
    ASSERT_TRUE(v1.current_k() < 3u);
    ASSERT_EQ(v1.skipped_lookup_steps(), 0u);
    ASSERT_TRUE(v1.ema_accept() < 0.5);
  }

  // Low acceptance parks at K=0; probe-every-16 preserved (failed probe stays parked,
  // successful K=1 probe resumes K=1).
  {
    AdaptiveKController park(3u);
    uint32_t k = park.current_k();
    for (int i = 0; i < 12; ++i) k = park.observe(3u, 0u, 2048u);
    ASSERT_EQ(k, 0u);
    for (uint32_t i = 0; i + 1u < AdaptiveKController::kZeroProbeInterval; ++i) {
      ASSERT_TRUE(!park.should_probe_from_zero(2048u));
    }
    ASSERT_TRUE(park.should_probe_from_zero(2048u));
    ASSERT_EQ(park.observe(1u, 0u, 2048u), 0u);
    for (uint32_t i = 0; i + 1u < AdaptiveKController::kZeroProbeInterval; ++i) {
      ASSERT_TRUE(!park.should_probe_from_zero(2048u));
    }
    ASSERT_TRUE(park.should_probe_from_zero(2048u));
    ASSERT_EQ(park.observe(1u, 1u, 2048u), 1u);
  }
  // allow_zero=false never parks at 0.
  {
    AdaptiveKController c(3u);
    c.set_allow_zero(false);
    uint32_t k = 3u;
    for (int i = 0; i < 12; ++i) k = c.observe(3u, 0u, 2048u);
    ASSERT_EQ(k, 1u);
  }
  // Long-context cap applies immediately; explicit overrides preserved.
  {
    AdaptiveKController c(4u);
    ASSERT_EQ(c.effective_max_k(70000u), 3u);
    ASSERT_EQ(c.observe(4u, 4u, 70000u), 3u);
    ASSERT_EQ(c.current_k(), 3u);
    c.set_long_context_policy(0u, 4u);
    c.reset(4u);
    ASSERT_EQ(c.effective_max_k(200000u), 4u);
    ASSERT_EQ(c.observe(4u, 4u, 200000u), 4u);
    c.set_long_context_policy(65536u, 2u);
    c.reset(4u);
    ASSERT_EQ(c.observe(4u, 4u, 70000u), 2u);
  }

  // In-request verify calibration tracks measured_verify/predicted_verify per M and clamps.
  {
    AdaptiveKController c(4u);
    ASSERT_NEAR(c.verify_calibration(5u), 1.0, 1e-12);
    for (int i = 0; i < 6; ++i) {
      (void)c.observe(4u, 4u, 2048u, AdaptiveKStepSource::kNeural, 74.0);
    }
    ASSERT_TRUE(c.verify_calibration(5u) < 0.95);
    ASSERT_TRUE(c.verify_calibration(5u) >= 0.5);
    ASSERT_NEAR(c.verify_calibration(4u), 1.0, 1e-12);
    for (int i = 0; i < 100; ++i) {
      (void)c.observe(4u, 4u, 2048u, AdaptiveKStepSource::kNeural, 0.001);
    }
    ASSERT_NEAR(c.verify_calibration(5u), 0.5, 1e-9);
    c.reset(3u);
    ASSERT_NEAR(c.verify_calibration(5u), 1.0, 1e-12);
  }
}


ARCJET_TEST(mtp_t19_v2_bounded_cost_probe_and_active_stats) {
  using namespace arcjet::models::qwen4;

  // B1: real controller observe path (measured verify timing passed each step, no injected
  // calibration). With M=5 ~74 ms the unobserved-depth probe samples depth 4, calibrates
  // calib[5] below 1 and flips the high-accept loop to K=4.
  {
    AdaptiveKController fast(3u);
    uint32_t k4_steps = 0u;
    for (int i = 0; i < 10; ++i) {
      const uint32_t k = fast.current_k();
      if (k == 4u) k4_steps++;
      const double measured = (k == 4u) ? 74.0 : 64.5;  // M=K+1 (K=4 -> M=5, K=3 -> M=4)
      (void)fast.observe(k, k, 2048u, AdaptiveKStepSource::kNeural, measured);
    }
    ASSERT_EQ(fast.current_k(), 4u);
    ASSERT_TRUE(k4_steps >= 4u);
    ASSERT_TRUE(fast.verify_calibration(5u) < 0.86);
    ASSERT_TRUE(fast.p_hat(4u) > 0.8);
  }
  // Same path with M=5 ~90 ms: the bounded probe runs one K=4 step, calibration confirms the
  // probe depth cannot beat K=3, and the controller returns to and stays at K=3.
  {
    AdaptiveKController slow(3u);
    uint32_t k4_steps = 0u;
    for (int i = 0; i < 20; ++i) {
      const uint32_t k = slow.current_k();
      if (k == 4u) k4_steps++;
      const double measured = (k == 4u) ? 90.0 : 64.5;
      (void)slow.observe(k, k, 2048u, AdaptiveKStepSource::kNeural, measured);
    }
    ASSERT_EQ(slow.current_k(), 3u);
    ASSERT_EQ(k4_steps, 1u);  // bounded probe cost: one K=4 sample, then stays K=3
    ASSERT_TRUE(slow.verify_calibration(5u) >= 0.98 && slow.verify_calibration(5u) <= 1.02);
    ASSERT_TRUE(slow.p_hat(4u) > 0.4);  // probe observed depth-4 acceptance once
  }

  // adaptive_v2_active() reflects adaptive_v2_ && moe_cost_enabled_.
  {
    AdaptiveKController c(3u);
    ASSERT_TRUE(c.adaptive_v2_active());
    c.set_moe_cost_enabled(false);
    ASSERT_TRUE(!c.adaptive_v2_active());
    c.set_moe_cost_enabled(true);
    c.set_adaptive_v2(false);
    ASSERT_TRUE(!c.adaptive_v2_active());
  }

  // stats_.adaptive_v2 is restored by Qwen4MtpRunner::reset_stats() from cfg_.adaptive_k &&
  // adaptive_v2_active() (not left at the MtpStats{} default 0).
  {
    Qwen4MtpRunner runner;
    MtpConfig cfg{};
    cfg.adaptive_k = true;
    runner.set_config(cfg);
    runner.reset_stats();
    ASSERT_EQ(runner.stats().adaptive_v2, 1u);
    cfg.adaptive_k = false;
    runner.set_config(cfg);
    runner.reset_stats();
    ASSERT_EQ(runner.stats().adaptive_v2, 0u);
    cfg.adaptive_k = true;
    runner.set_config(cfg);
    runner.reset_stats();
    ASSERT_EQ(runner.stats().adaptive_v2, 1u);
  }
}

namespace {

struct ScopedEnvVar {
  std::string name;
  bool had_old = false;
  std::string old_val;

  ScopedEnvVar(const char* env_name, const char* new_val) : name(env_name) {
    if (const char* cur = std::getenv(env_name)) {
      had_old = true;
      old_val = cur;
    }
    if (new_val != nullptr) {
      setenv(env_name, new_val, 1);
    } else {
      unsetenv(env_name);
    }
  }

  ~ScopedEnvVar() {
    if (had_old) {
      setenv(name.c_str(), old_val.c_str(), 1);
    } else {
      unsetenv(name.c_str());
    }
  }
};

// Exact double-precision reference filtered softmax matching ARCJet's `top_k` -> `min_p` -> `top_p`
// operator order (`TV == 0.0` oracle for small test vocabularies).
std::vector<double> exact_filtered_dist_ref(const float* logits,
                                            uint32_t V,
                                            float temperature,
                                            float top_p,
                                            uint32_t top_k,
                                            float min_p = 0.0f) {
  std::vector<double> p(V, 0.0);
  if (V == 0u) return p;
  uint32_t best_id = 0u;
  float max_l = -std::numeric_limits<float>::infinity();
  for (uint32_t i = 0u; i < V; ++i) {
    if (std::isfinite(logits[i]) && logits[i] > max_l) {
      max_l = logits[i];
      best_id = i;
    }
  }
  if (!std::isfinite(max_l) || temperature <= 0.0f || top_k == 1u || top_p <= 0.0f ||
      min_p >= 1.0f) {
    p[best_id] = 1.0;
    return p;
  }

  const float thresh = max_l - 20.0f * temperature;
  std::vector<std::pair<uint32_t, float>> cands;
  for (uint32_t i = 0u; i < V; ++i) {
    const float v = logits[i];
    if (std::isfinite(v) && v >= thresh) {
      cands.emplace_back(i, v);
    }
  }
  if (cands.empty()) {
    p[best_id] = 1.0;
    return p;
  }
  std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
    if (a.second != b.second) return a.second > b.second;
    return a.first < b.first;
  });
  if (top_k > 0u && top_k < cands.size()) {
    cands.resize(top_k);
  }

  const double inv_t = 1.0 / static_cast<double>(temperature);
  std::vector<std::pair<uint32_t, double>> weights;
  double z = 0.0;
  for (size_t i = 0u; i < cands.size(); ++i) {
    const double w = std::exp(static_cast<double>(cands[i].second - max_l) * inv_t);
    if (i > 0u && min_p > 0.0f && w < static_cast<double>(min_p)) break;
    weights.emplace_back(cands[i].first, w);
    z += w;
  }
  if (weights.empty() || !(z > 0.0)) {
    p[best_id] = 1.0;
    return p;
  }
  for (auto& kv : weights) kv.second /= z;

  size_t keep = weights.size();
  if (top_p > 0.0f && top_p < 1.0f) {
    double cum = 0.0;
    for (size_t i = 0u; i < weights.size(); ++i) {
      cum += weights[i].second;
      if (cum >= static_cast<double>(top_p)) {
        keep = i + 1u;
        break;
      }
    }
  }
  weights.resize(keep);
  double renorm = 0.0;
  for (const auto& kv : weights) renorm += kv.second;
  for (const auto& kv : weights) p[kv.first] = kv.second / renorm;
  return p;
}

arcjet::xe::gemv::TokenSelectTopKOutput make_sorted_topk_logits(const float* logits,
                                                                uint32_t V,
                                                                float temperature,
                                                                bool fill_z_all = true) {
  arcjet::xe::gemv::TokenSelectTopKOutput out{};
  std::vector<std::pair<uint32_t, float>> cands;
  cands.reserve(V);
  float max_l = -std::numeric_limits<float>::infinity();
  for (uint32_t i = 0u; i < V; ++i) {
    if (std::isfinite(logits[i])) {
      cands.emplace_back(i, logits[i]);
      if (logits[i] > max_l) max_l = logits[i];
    }
  }
  std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
    if (a.second != b.second) return a.second > b.second;
    return a.first < b.first;
  });
  out.header.total_valid = static_cast<uint32_t>(cands.size());
  const uint32_t take =
      std::min<uint32_t>(static_cast<uint32_t>(cands.size()), arcjet::xe::gemv::kTokenSelectMaxTopK);
  out.header.count = take;
  for (uint32_t i = 0u; i < take; ++i) {
    out.candidates[i].id = cands[i].first;
    out.candidates[i].logit = cands[i].second;
  }
  if (fill_z_all && std::isfinite(max_l) && temperature > 0.0f) {
    const double inv_t = 1.0 / static_cast<double>(temperature);
    double z_all = 0.0;
    for (const auto& kv : cands) {
      z_all += std::exp(static_cast<double>(kv.second - max_l) * inv_t);
    }
    const float hi = static_cast<float>(z_all);
    const float lo = static_cast<float>(z_all - static_cast<double>(hi));
    out.header.z_all_hi = hi;
    out.header.z_all_lo = lo;
  }
  return out;
}

arcjet::xe::gemv::TokenSelectTopKOutput make_draft_prob_topk(const std::vector<double>& probs) {
  arcjet::xe::gemv::TokenSelectTopKOutput out{};
  uint32_t cnt = 0u;
  for (uint32_t i = 0u; i < static_cast<uint32_t>(probs.size()); ++i) {
    if (probs[i] > 0.0 && cnt < arcjet::xe::gemv::kTokenSelectMaxTopK) {
      out.candidates[cnt].id = i;
      out.candidates[cnt].logit = static_cast<float>(probs[i]);
      ++cnt;
    }
  }
  out.header.count = cnt;
  out.header.total_valid = cnt;
  return out;
}

class ForcedPrefixMockConstraint final : public arcjet::TokenConstraint {
 public:
  ForcedPrefixMockConstraint(std::vector<uint32_t> forced_seq,
                             std::set<uint32_t> banned_after,
                             uint32_t fallback_tok = 0u)
      : forced_(std::move(forced_seq)),
        banned_after_(std::move(banned_after)),
        fallback_(fallback_tok) {}

  bool active() const noexcept override { return true; }
  bool drafts_are_forced() const noexcept override { return pos_ < forced_.size(); }

  bool allows(uint32_t t) const noexcept override {
    if (pos_ < forced_.size()) return t == forced_[pos_];
    return banned_after_.count(t) == 0u;
  }

  void accept(uint32_t t) noexcept override {
    accepted_log.push_back(t);
    ++pos_;
  }

  uint32_t allowed_prefix(const uint32_t* toks, uint32_t n) const noexcept override {
    size_t sim_pos = pos_;
    for (uint32_t i = 0u; i < n; ++i) {
      const bool ok =
          (sim_pos < forced_.size()) ? (toks[i] == forced_[sim_pos])
                                     : (banned_after_.count(toks[i]) == 0u);
      if (!ok) return i;
      ++sim_pos;
    }
    return n;
  }

  uint32_t propose_drafts(uint32_t* out, uint32_t max_tokens) const override {
    if (pos_ >= forced_.size()) return 0u;
    const uint32_t avail = static_cast<uint32_t>(forced_.size() - pos_);
    const uint32_t take = std::min<uint32_t>(avail, max_tokens);
    for (uint32_t i = 0u; i < take; ++i) out[i] = forced_[pos_ + i];
    return take;
  }

  uint32_t fallback_token() const noexcept override { return fallback_; }

  std::vector<uint32_t> accepted_log;

 private:
  std::vector<uint32_t> forced_;
  std::set<uint32_t> banned_after_;
  uint32_t fallback_ = 0u;
  size_t pos_ = 0u;
};

}  // namespace

ARCJET_TEST(mtp_v21_spec3a_block_verify_20_markov_chains_tv_and_dominance) {
  using namespace arcjet::models::qwen4;

  ASSERT_TRUE(parse_block_verify_env(nullptr));
  ASSERT_TRUE(parse_block_verify_env(""));
  ASSERT_TRUE(parse_block_verify_env("1"));
  ASSERT_TRUE(parse_block_verify_env("true"));
  ASSERT_TRUE(parse_block_verify_env("ON"));
  ASSERT_TRUE(!parse_block_verify_env("0"));
  ASSERT_TRUE(!parse_block_verify_env("false"));
  ASSERT_TRUE(!parse_block_verify_env("OFF"));

  constexpr float kTemps[3] = {0.6f, 0.7f, 1.0f};
  uint32_t strict_gain_chains = 0u;

  for (uint32_t chain_id = 0u; chain_id < 20u; ++chain_id) {
    std::mt19937_64 gen(0xA2C1E72100ULL + chain_id * 977ULL);
    std::normal_distribution<float> norm(0.0f, 0.9f);

    const uint32_t V = 5u;
    const uint32_t K = 2u + (chain_id % 3u);  // K in {2, 3, 4}
    const float temperature = kTemps[chain_id % 3u];
    const float top_p = (chain_id % 4u == 0u) ? 1.0f : ((chain_id % 4u == 1u) ? 0.95f : 0.90f);
    const uint32_t top_k = (chain_id % 4u == 0u) ? 0u : (4u + (chain_id % 2u));  // 0, 4, 5
    // Vary draft/target vocab overlap: full overlap on 15 chains + pruned draft vocab on 5 chains!
    const uint32_t draft_v = (chain_id % 4u == 3u) ? (V - 1u - (chain_id % 2u)) : V;

    // Build a state-dependent Markov chain of depth K + 1: prefix index in [0 .. sum_{t=0..K} V^t).
    uint32_t pow_v[6] = {1u, 1u, 1u, 1u, 1u, 1u};
    for (uint32_t t = 1u; t <= K + 1u; ++t) pow_v[t] = pow_v[t - 1u] * V;
    auto state_key = [&](uint32_t depth, const uint32_t* prefix) -> size_t {
      size_t code = 0u;
      for (uint32_t i = 0u; i < depth; ++i) code = code * V + prefix[i];
      size_t offset = 0u;
      for (uint32_t d = 0u; d < depth; ++d) offset += pow_v[d];
      return offset + code;
    };
    size_t total_states = 0u;
    for (uint32_t d = 0u; d <= K; ++d) total_states += pow_v[d];

    std::vector<std::array<float, 5>> target_logits_tbl(total_states);
    std::vector<std::array<float, 5>> draft_logits_tbl(total_states);
    std::vector<std::vector<double>> P_tbl(total_states);
    std::vector<std::vector<double>> Q_tbl(total_states);

    for (size_t s = 0u; s < total_states; ++s) {
      for (uint32_t v = 0u; v < V; ++v) {
        const float base = norm(gen);
        target_logits_tbl[s][v] = base;
        // Perturb draft logits around target (realistic imperfect drafter) + optional pruned vocab.
        draft_logits_tbl[s][v] =
            (v < draft_v) ? (base + 0.85f * norm(gen)) : -std::numeric_limits<float>::infinity();
      }
      P_tbl[s] = exact_filtered_dist_ref(target_logits_tbl[s].data(), V, temperature, top_p, top_k);
      Q_tbl[s] =
          exact_filtered_dist_ref(draft_logits_tbl[s].data(), draft_v, temperature, top_p, top_k);
      Q_tbl[s].resize(V, 0.0);
    }

    // 1. Exact autoregressive target distribution over V^(K+1) trajectories:
    const uint32_t num_seqs = pow_v[K + 1u];
    std::vector<double> p_auto(num_seqs, 0.0);
    for (uint32_t seq_code = 0u; seq_code < num_seqs; ++seq_code) {
      uint32_t y[5]{};
      uint32_t tmp = seq_code;
      for (int t = static_cast<int>(K); t >= 0; --t) {
        y[t] = tmp % V;
        tmp /= V;
      }
      double prob = 1.0;
      for (uint32_t t = 0u; t <= K; ++t) {
        prob *= P_tbl[state_key(t, y)][y[t]];
      }
      p_auto[seq_code] = prob;
    }

    // 2. Exact analytical transition law of Algorithm 2 Block Verification AND Leviathan-Chen
    //    extended to horizon K + 1 by autoregressive target draws after rejection:
    std::vector<double> p_block(num_seqs, 0.0);
    std::vector<double> p_lc(num_seqs, 0.0);
    double expected_acc_block = 0.0;
    double expected_acc_lc = 0.0;

    const uint32_t num_drafts = pow_v[K];
    for (uint32_t d_code = 0u; d_code < num_drafts; ++d_code) {
      uint32_t d[4]{};
      uint32_t tmp = d_code;
      for (int j = static_cast<int>(K) - 1; j >= 0; --j) {
        d[j] = tmp % V;
        tmp /= V;
      }
      double q_path = 1.0;
      for (uint32_t j = 0u; j < K; ++j) {
        q_path *= Q_tbl[state_key(j, d)][d[j]];
      }
      if (!(q_path > 0.0)) continue;

      // Helper: accumulate probability `mass` for emitted prefix `emit[0..tau]` extended to K+1.
      auto accumulate_extended = [&](std::vector<double>& dist_out, const uint32_t* emit,
                                     uint32_t tau, double mass) {
        if (!(mass > 0.0)) return;
        const uint32_t rem = K - tau;
        const uint32_t ext_cnt = pow_v[rem];
        for (uint32_t e_code = 0u; e_code < ext_cnt; ++e_code) {
          uint32_t full_y[5]{};
          for (uint32_t i = 0u; i <= tau; ++i) full_y[i] = emit[i];
          uint32_t et = e_code;
          for (int t = static_cast<int>(K); t > static_cast<int>(tau); --t) {
            full_y[t] = et % V;
            et /= V;
          }
          double ext_p = mass;
          for (uint32_t t = tau + 1u; t <= K; ++t) {
            ext_p *= P_tbl[state_key(t, full_y)][full_y[t]];
          }
          uint32_t idx = 0u;
          for (uint32_t t = 0u; t <= K; ++t) idx = idx * V + full_y[t];
          dist_out[idx] += ext_p;
        }
      };

      // --- Algorithm 2 Block Verification analytical transitions for draft path `d` ---
      double r_arr[5]{};
      double s_arr[5]{};
      r_arr[0] = 1.0;
      for (uint32_t j = 0u; j < K; ++j) {
        const auto& Pj = P_tbl[state_key(j, d)];
        const auto& Qj = Q_tbl[state_key(j, d)];
        const double pt = Pj[d[j]];
        const double pd = Qj[d[j]];
        r_arr[j + 1u] =
            (r_arr[j] > 0.0 && pt > 0.0) ? ((pd > 0.0) ? std::min(1.0, (r_arr[j] * pt) / pd) : 1.0)
                                         : 0.0;
        double sv = 0.0;
        for (uint32_t v = 0u; v < V; ++v) {
          sv += std::max(0.0, r_arr[j] * Pj[v] - Qj[v]);
        }
        s_arr[j + 1u] = std::clamp(sv, 0.0, r_arr[j]);
      }

      double h_arr[5]{};
      h_arr[K] = r_arr[K];
      for (uint32_t idx = K - 1u; idx >= 1u; --idx) {
        const double omr = std::max(0.0, 1.0 - r_arr[idx]);
        const double sn = s_arr[idx + 1u];
        const double denom = omr + sn;
        if (sn > 0.0 && denom > 0.0) {
          h_arr[idx] = std::min(1.0, sn / denom);
        } else if (omr <= 0.0 && r_arr[idx] >= 1.0) {
          h_arr[idx] = 1.0;
        } else {
          h_arr[idx] = 0.0;
        }
      }

      double reach_prob = 1.0;
      for (uint32_t step = 0u; step < K; ++step) {
        const uint32_t idx = K - step;
        const double win_p = reach_prob * h_arr[idx];
        reach_prob *= (1.0 - h_arr[idx]);
        expected_acc_block += q_path * win_p * static_cast<double>(idx);
        if (idx == K) {
          const auto& PK = P_tbl[state_key(K, d)];
          for (uint32_t b = 0u; b < V; ++b) {
            uint32_t emit[5]{};
            for (uint32_t j = 0u; j < K; ++j) emit[j] = d[j];
            emit[K] = b;
            accumulate_extended(p_block, emit, K, q_path * win_p * PK[b]);
          }
        } else {
          const auto& Ptau = P_tbl[state_key(idx, d)];
          const auto& Qtau = Q_tbl[state_key(idx, d)];
          double rsum = 0.0;
          double res_w[5]{};
          for (uint32_t v = 0u; v < V; ++v) {
            res_w[v] = std::max(0.0, r_arr[idx] * Ptau[v] - Qtau[v]);
            rsum += res_w[v];
          }
          for (uint32_t v = 0u; v < V; ++v) {
            const double pv = (rsum > 1e-12) ? (res_w[v] / rsum) : Ptau[v];
            uint32_t emit[5]{};
            for (uint32_t j = 0u; j < idx; ++j) emit[j] = d[j];
            emit[idx] = v;
            accumulate_extended(p_block, emit, idx, q_path * win_p * pv);
          }
        }
      }
      // tau == 0:
      {
        const double win_p = reach_prob;
        const auto& P0 = P_tbl[state_key(0u, d)];
        const auto& Q0 = Q_tbl[state_key(0u, d)];
        double rsum = 0.0;
        double res_w[5]{};
        for (uint32_t v = 0u; v < V; ++v) {
          res_w[v] = std::max(0.0, P0[v] - Q0[v]);
          rsum += res_w[v];
        }
        for (uint32_t v = 0u; v < V; ++v) {
          const double pv = (rsum > 1e-12) ? (res_w[v] / rsum) : P0[v];
          uint32_t emit[5] = {v, 0u, 0u, 0u, 0u};
          accumulate_extended(p_block, emit, 0u, q_path * win_p * pv);
        }
      }

      // --- Token-by-token Leviathan-Chen analytical transitions for draft path `d` ---
      double surv = 1.0;
      for (uint32_t j = 0u; j < K; ++j) {
        const auto& Pj = P_tbl[state_key(j, d)];
        const auto& Qj = Q_tbl[state_key(j, d)];
        const double alpha =
            (Qj[d[j]] > 0.0) ? std::min(1.0, Pj[d[j]] / Qj[d[j]]) : (Pj[d[j]] > 0.0 ? 1.0 : 0.0);
        const double rej_p = surv * (1.0 - alpha);
        expected_acc_lc += q_path * rej_p * static_cast<double>(j);
        double rsum = 0.0;
        double res_w[5]{};
        for (uint32_t v = 0u; v < V; ++v) {
          res_w[v] = std::max(0.0, Pj[v] - Qj[v]);
          rsum += res_w[v];
        }
        for (uint32_t v = 0u; v < V; ++v) {
          const double pv = (rsum > 1e-12) ? (res_w[v] / rsum) : Pj[v];
          uint32_t emit[5]{};
          for (uint32_t i = 0u; i < j; ++i) emit[i] = d[i];
          emit[j] = v;
          accumulate_extended(p_lc, emit, j, q_path * rej_p * pv);
        }
        surv *= alpha;
      }
      expected_acc_lc += q_path * surv * static_cast<double>(K);
      {
        const auto& PK = P_tbl[state_key(K, d)];
        for (uint32_t b = 0u; b < V; ++b) {
          uint32_t emit[5]{};
          for (uint32_t j = 0u; j < K; ++j) emit[j] = d[j];
          emit[K] = b;
          accumulate_extended(p_lc, emit, K, q_path * surv * PK[b]);
        }
      }
    }

    double tv_block = 0.0;
    double tv_lc = 0.0;
    for (uint32_t s = 0u; s < num_seqs; ++s) {
      tv_block += 0.5 * std::abs(p_block[s] - p_auto[s]);
      tv_lc += 0.5 * std::abs(p_lc[s] - p_auto[s]);
    }
    ASSERT_TRUE(tv_block < 1e-12);
    ASSERT_TRUE(tv_lc < 1e-12);
    ASSERT_TRUE(expected_acc_block >= expected_acc_lc - 1e-14);
    if (expected_acc_block > expected_acc_lc + 1e-4) {
      ++strict_gain_chains;
    }

    // 3. Direct C++ execution test on BOTH `verify_draft_stochastic_sparse_topk` (sparse top-k)
    //    AND `verify_draft_stochastic` (full logits) across `ARCJET_BLOCK_VERIFY=1` vs `=0`:
    constexpr uint32_t kTrials = 25000u;
    std::vector<double> emp_sparse_first2(V * V, 0.0);
    std::vector<double> emp_full_first2(V * V, 0.0);
    std::vector<double> exact_first2(V * V, 0.0);
    for (uint32_t a = 0u; a < V; ++a) {
      const uint32_t p1[1] = {a};
      for (uint32_t b = 0u; b < V; ++b) {
        exact_first2[a * V + b] = P_tbl[state_key(0u, nullptr)][a] * P_tbl[state_key(1u, p1)][b];
      }
    }

    double sum_acc_sparse_block = 0.0;
    double sum_acc_sparse_lc = 0.0;
    double sum_acc_full_block = 0.0;
    double sum_acc_full_lc = 0.0;
    std::mt19937_64 sim_rng_block(0x55AA0000ULL + chain_id);
    std::mt19937_64 sim_rng_lc(0x55AA0000ULL + chain_id);

    for (uint32_t tr = 0u; tr < kTrials; ++tr) {
      // Sample draft trajectory d[0..K-1] from Q:
      std::vector<uint32_t> d_vec(K);
      std::vector<std::vector<float>> d_logits_vec(K, std::vector<float>(V));
      std::vector<arcjet::xe::gemv::TokenSelectTopKOutput> d_probs_tk(K);
      std::vector<float> t_logits_flat((K + 1u) * V);
      std::vector<arcjet::xe::gemv::TokenSelectTopKOutput> t_topk_rows(K + 1u);

      for (uint32_t j = 0u; j < K; ++j) {
        const size_t sk = state_key(j, d_vec.data());
        for (uint32_t v = 0u; v < V; ++v) {
          d_logits_vec[j][v] = draft_logits_tbl[sk][v];
          t_logits_flat[j * V + v] = target_logits_tbl[sk][v];
        }
        d_probs_tk[j] = make_draft_prob_topk(Q_tbl[sk]);
        t_topk_rows[j] = make_sorted_topk_logits(&t_logits_flat[j * V], V, temperature);
        d_vec[j] = sample_draft_token(draft_logits_tbl[sk].data(), draft_v, temperature, top_p,
                                      top_k, sim_rng_block);
      }
      {
        const size_t sk_k = state_key(K, d_vec.data());
        for (uint32_t v = 0u; v < V; ++v) t_logits_flat[K * V + v] = target_logits_tbl[sk_k][v];
        t_topk_rows[K] = make_sorted_topk_logits(&t_logits_flat[K * V], V, temperature);
      }

      const uint64_t philox_seed = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(chain_id) << 32u);
      const uint32_t pos0 = tr * 8u;

      {
        ScopedEnvVar env_on("ARCJET_BLOCK_VERIFY", "1");
        const auto dec_sp = verify_draft_stochastic_sparse_topk(
            d_vec.data(), d_probs_tk.data(), K, t_topk_rows.data(), temperature, top_p, top_k,
            philox_seed, pos0);
        sum_acc_sparse_block += static_cast<double>(dec_sp.accepted_count);
        const uint32_t y0 = dec_sp.emitted_tokens[0];
        uint32_t y1 = 0u;
        if (dec_sp.emitted_tokens.size() >= 2u) {
          y1 = dec_sp.emitted_tokens[1];
        } else {
          const uint32_t p1[1] = {y0};
          y1 = sample_draft_token(target_logits_tbl[state_key(1u, p1)].data(), V, temperature,
                                  top_p, top_k, sim_rng_block);
        }
        emp_sparse_first2[y0 * V + y1] += 1.0 / static_cast<double>(kTrials);

        const auto dec_fl =
            verify_draft_stochastic(d_vec, d_logits_vec, t_logits_flat.data(), V, temperature,
                                    top_p, top_k, sim_rng_block);
        sum_acc_full_block += static_cast<double>(dec_fl.accepted_count);
        const uint32_t f0 = dec_fl.emitted_tokens[0];
        uint32_t f1 = 0u;
        if (dec_fl.emitted_tokens.size() >= 2u) {
          f1 = dec_fl.emitted_tokens[1];
        } else {
          const uint32_t p1[1] = {f0};
          f1 = sample_draft_token(target_logits_tbl[state_key(1u, p1)].data(), V, temperature,
                                  top_p, top_k, sim_rng_block);
        }
        emp_full_first2[f0 * V + f1] += 1.0 / static_cast<double>(kTrials);
      }

      {
        ScopedEnvVar env_off("ARCJET_BLOCK_VERIFY", "0");
        const auto dec_sp_lc = verify_draft_stochastic_sparse_topk(
            d_vec.data(), d_probs_tk.data(), K, t_topk_rows.data(), temperature, top_p, top_k,
            philox_seed, pos0);
        sum_acc_sparse_lc += static_cast<double>(dec_sp_lc.accepted_count);

        const auto dec_fl_lc = verify_draft_stochastic(d_vec, d_logits_vec, t_logits_flat.data(), V,
                                                       temperature, top_p, top_k, sim_rng_lc);
        sum_acc_full_lc += static_cast<double>(dec_fl_lc.accepted_count);
      }
    }

    double emp_tv_sparse = 0.0;
    double emp_tv_full = 0.0;
    for (size_t i = 0u; i < V * V; ++i) {
      emp_tv_sparse += 0.5 * std::abs(emp_sparse_first2[i] - exact_first2[i]);
      emp_tv_full += 0.5 * std::abs(emp_full_first2[i] - exact_first2[i]);
    }
    ASSERT_TRUE(emp_tv_sparse < 0.045);
    ASSERT_TRUE(emp_tv_full < 0.045);

    const double mean_sp_block = sum_acc_sparse_block / static_cast<double>(kTrials);
    const double mean_sp_lc = sum_acc_sparse_lc / static_cast<double>(kTrials);
    const double mean_fl_block = sum_acc_full_block / static_cast<double>(kTrials);
    const double mean_fl_lc = sum_acc_full_lc / static_cast<double>(kTrials);
    ASSERT_NEAR(mean_sp_block, expected_acc_block, 0.05);
    ASSERT_NEAR(mean_sp_lc, expected_acc_lc, 0.05);
    ASSERT_NEAR(mean_fl_block, expected_acc_block, 0.05);
    ASSERT_NEAR(mean_fl_lc, expected_acc_lc, 0.05);
  }

  // Non-degenerate chains strictly gain accepted tokens over token-by-token Leviathan-Chen.
  ASSERT_TRUE(strict_gain_chains >= 15u);
}

ARCJET_TEST(mtp_v21_spec3a_block_verify_edge_cases_k1_to_k6_and_zero_alloc) {
  using namespace arcjet::models::qwen4;

  constexpr uint32_t V = 6u;
  // 1. K = 1 equivalence: Algorithm 2 and Leviathan-Chen are bit-for-bit identical for every seed.
  {
    const float t_row[2 * V] = {1.8f, 1.1f, 0.4f, -0.2f, -1.0f, -2.0f,
                                0.5f, 1.5f, 0.9f, -0.4f, -1.2f, -2.5f};
    const std::vector<double> q0 = {0.10, 0.55, 0.20, 0.10, 0.05, 0.0};
    arcjet::xe::gemv::TokenSelectTopKOutput tk_t[2] = {
        make_sorted_topk_logits(t_row, V, 0.8f),
        make_sorted_topk_logits(t_row + V, V, 0.8f)};
    arcjet::xe::gemv::TokenSelectTopKOutput tk_q[1] = {make_draft_prob_topk(q0)};
    const uint32_t draft[1] = {1u};

    for (uint32_t s = 0u; s < 128u; ++s) {
      VerifyDecision d_on, d_off;
      {
        ScopedEnvVar e1("ARCJET_BLOCK_VERIFY", "1");
        d_on = verify_draft_stochastic_sparse_topk(draft, tk_q, 1u, tk_t, 0.8f, 1.0f, 0u,
                                                   0x1234ULL + s, s * 4u);
      }
      {
        ScopedEnvVar e0("ARCJET_BLOCK_VERIFY", "0");
        d_off = verify_draft_stochastic_sparse_topk(draft, tk_q, 1u, tk_t, 0.8f, 1.0f, 0u,
                                                    0x1234ULL + s, s * 4u);
      }
      ASSERT_EQ(d_on.accepted_count, d_off.accepted_count);
      ASSERT_EQ(d_on.emitted_tokens, d_off.emitted_tokens);
    }
  }

  // 2. Identical distributions (`P_j == Q_j`) across K = 1 .. 6 -> 100% acceptance (`tau == K`).
  for (uint32_t K = 1u; K <= 6u; ++K) {
    ScopedEnvVar e1("ARCJET_BLOCK_VERIFY", "1");
    std::vector<arcjet::xe::gemv::TokenSelectTopKOutput> tk_t(K + 1u);
    std::vector<arcjet::xe::gemv::TokenSelectTopKOutput> tk_q(K);
    std::vector<uint32_t> drafts(K);
    for (uint32_t j = 0u; j <= K; ++j) {
      float row[V];
      for (uint32_t v = 0u; v < V; ++v) row[v] = 2.0f - 0.35f * static_cast<float>((v + j) % V);
      tk_t[j] = make_sorted_topk_logits(row, V, 0.7f);
      if (j < K) {
        const auto p = exact_filtered_dist_ref(row, V, 0.7f, 0.95f, 4u);
        tk_q[j] = make_draft_prob_topk(p);
        drafts[j] = j % 3u;
        // Pick a draft token strictly in support of `p`:
        for (uint32_t v = 0u; v < V; ++v) {
          if (p[v] > 0.0) {
            drafts[j] = v;
            break;
          }
        }
      }
    }
    for (uint32_t s = 0u; s < 32u; ++s) {
      const auto dec = verify_draft_stochastic_sparse_topk(
          drafts.data(), tk_q.data(), K, tk_t.data(), 0.7f, 0.95f, 4u, 0xBEEFULL + s, s * 10u);
      ASSERT_EQ(dec.accepted_count, K);
      ASSERT_EQ(dec.emitted_tokens.size(), static_cast<size_t>(K + 1u));
    }
  }

  // 3. Disjoint distributions (`supp(P_j) \cap supp(Q_j) == empty`) -> 0% acceptance (`tau == 0`),
  //    correction token drawn purely from `P_0`!
  {
    ScopedEnvVar e1("ARCJET_BLOCK_VERIFY", "1");
    constexpr uint32_t K = 4u;
    std::vector<arcjet::xe::gemv::TokenSelectTopKOutput> tk_t(K + 1u);
    std::vector<arcjet::xe::gemv::TokenSelectTopKOutput> tk_q(K);
    uint32_t drafts[K] = {3u, 4u, 5u, 3u};
    for (uint32_t j = 0u; j <= K; ++j) {
      // Target puts 100% mass on {0, 1, 2} (top_k = 3); Draft puts 100% mass on {3, 4, 5}!
      const float row[V] = {4.0f, 3.5f, 3.0f, -10.0f, -11.0f, -12.0f};
      tk_t[j] = make_sorted_topk_logits(row, V, 1.0f);
      if (j < K) {
        tk_q[j] = make_draft_prob_topk({0.0, 0.0, 0.0, 0.5, 0.3, 0.2});
      }
    }
    for (uint32_t s = 0u; s < 64u; ++s) {
      const auto dec = verify_draft_stochastic_sparse_topk(drafts, tk_q.data(), K, tk_t.data(),
                                                           1.0f, 1.0f, 3u, 0xCAFEULL + s, s * 8u);
      ASSERT_EQ(dec.accepted_count, 0u);
      ASSERT_EQ(dec.emitted_tokens.size(), 1u);
      ASSERT_TRUE(dec.emitted_tokens[0] <= 2u);
    }
  }

  // 4. Zero-prob draft token (`Q_0(d_0) == 0`: a broken draft contract -> `r_1 = 0.0`, rejected,
  //    residual draw only) AND zero-prob target token at step 1 (`P_1(d_1) == 0, Q_1(d_1) > 0` ->
  //    `r_2 = 0.0`, never accepts `d_1` even if `r_0 * P_0(d_0) / Q_0(d_0)` was huge!).
  {
    ScopedEnvVar e1("ARCJET_BLOCK_VERIFY", "1");
    const float r0[V] = {3.0f, 2.0f, 1.0f, 0.0f, -1.0f, -2.0f};
    const float r1[V] = {4.0f, 3.0f, -50.0f, -50.0f, -50.0f, -50.0f};  // token 2 has P_1(2) == 0
    const float r2[V] = {1.0f, 2.0f, 3.0f, 0.0f, 0.0f, 0.0f};
    arcjet::xe::gemv::TokenSelectTopKOutput tk_t[3] = {
        make_sorted_topk_logits(r0, V, 1.0f),
        make_sorted_topk_logits(r1, V, 1.0f),
        make_sorted_topk_logits(r2, V, 1.0f)};
    arcjet::xe::gemv::TokenSelectTopKOutput tk_q[2] = {
        make_draft_prob_topk({0.1, 0.7, 0.2, 0.0, 0.0, 0.0}),  // P_0(0) / Q_0(0) > 7
        make_draft_prob_topk({0.1, 0.1, 0.8, 0.0, 0.0, 0.0})   // Q_1(2) == 0.8 while P_1(2) == 0!
    };
    const arcjet::xe::gemv::TokenSelectTopKOutput tk_q_zero[2] = {
        make_draft_prob_topk({0.0, 0.7, 0.3, 0.0, 0.0, 0.0}),  // Q_0(0) == 0 while d_0 = 0!
        tk_q[1]};
    const uint32_t drafts[2] = {0u, 2u};
    for (uint32_t s = 0u; s < 64u; ++s) {
      const auto rej = verify_draft_stochastic_sparse_topk(drafts, tk_q_zero, 2u, tk_t, 1.0f, 1.0f,
                                                           2u, 0x7777ULL + s, s * 4u);
      ASSERT_EQ(rej.accepted_count, 0u);
      ASSERT_EQ(rej.emitted_tokens.size(), 1u);
      ASSERT_EQ(rej.emitted_tokens[0], 0u);  // max(0, P_0 - Q_0) is positive only at token 0

      const auto dec = verify_draft_stochastic_sparse_topk(drafts, tk_q, 2u, tk_t, 1.0f, 1.0f, 2u,
                                                           0x7777ULL + s, s * 4u);
      // Step 0 (`P_0(0) > Q_0(0)`) always accepts (`tau >= 1`), Step 1 (`P_1(2)=0`) NEVER accepts!
      ASSERT_EQ(dec.accepted_count, 1u);
      ASSERT_EQ(dec.emitted_tokens.size(), 2u);
      ASSERT_EQ(dec.emitted_tokens[0], 0u);
      ASSERT_TRUE(dec.emitted_tokens[1] == 0u || dec.emitted_tokens[1] == 1u);
    }
  }

  // 5. Stack-only allocation check: `verify_draft_stochastic_sparse_topk` performs at most 1
  //    `emitted_tokens.reserve(K + 1)` allocation on the returned `VerifyDecision` (0 internal heap
  //    allocations for `r_arr`/`s_arr`/distributions!).
  {
    ScopedEnvVar e1("ARCJET_BLOCK_VERIFY", "1");
    const float row[V] = {2.0f, 1.5f, 1.0f, 0.5f, 0.0f, -0.5f};
    arcjet::xe::gemv::TokenSelectTopKOutput tk_t[5];
    arcjet::xe::gemv::TokenSelectTopKOutput tk_q[4];
    for (uint32_t j = 0u; j < 5u; ++j) tk_t[j] = make_sorted_topk_logits(row, V, 0.7f);
    for (uint32_t j = 0u; j < 4u; ++j) {
      tk_q[j] = make_draft_prob_topk({0.35, 0.25, 0.20, 0.10, 0.05, 0.05});
    }
    const uint32_t drafts[4] = {0u, 1u, 2u, 0u};
    g_logic_alloc_count = 0u;
    g_logic_track_allocs = true;
    const auto dec = verify_draft_stochastic_sparse_topk(drafts, tk_q, 4u, tk_t, 0.7f, 0.95f, 4u,
                                                         0x9999ULL, 0u);
    g_logic_track_allocs = false;
    ASSERT_TRUE(!dec.emitted_tokens.empty());
    ASSERT_EQ(g_logic_alloc_count, 1u);  // Only VerifyDecision::emitted_tokens.reserve(K + 1)
  }
}

ARCJET_TEST(mtp_v21_spec3b_stochastic_topk0_and_minp_routing_and_tail_exactness) {
  using namespace arcjet::models::qwen4;

  ASSERT_TRUE(parse_stochastic_topk0_draft_env(nullptr));
  ASSERT_TRUE(parse_stochastic_topk0_draft_env("1"));
  ASSERT_TRUE(parse_stochastic_topk0_draft_env("true"));
  ASSERT_TRUE(!parse_stochastic_topk0_draft_env("0"));
  ASSERT_TRUE(!parse_stochastic_topk0_draft_env("off"));

  ASSERT_EQ(mtp_effective_stochastic_draft_topk(0u), 128u);
  ASSERT_EQ(mtp_effective_stochastic_draft_topk(200u), 128u);
  ASSERT_EQ(mtp_effective_stochastic_draft_topk(40u), 40u);
  ASSERT_EQ(mtp_effective_stochastic_draft_topk(1u), 1u);

  // OpenAI / Claude Code default (`T=0.7, top_p=0.95, top_k=0`) and `min_p > 0` now route to
  // stochastic `sub4` neural drafting when `ARCJET_STOCHASTIC_TOPK0_DRAFT=1`, and revert cleanly
  // to legacy Dual-Pivot when `=0`.
  ASSERT_TRUE(mtp_should_route_stochastic_draft(0.7f, 0u, 0.95f, 0.0f, 128u, /*enabled=*/true,
                                                /*has_scratch=*/true));
  ASSERT_TRUE(mtp_should_route_stochastic_draft(0.7f, 0u, 1.0f, 0.05f, 128u, /*enabled=*/true,
                                                /*has_scratch=*/true));
  ASSERT_TRUE(mtp_should_route_stochastic_draft(0.7f, 40u, 0.95f, 0.05f, 128u, /*enabled=*/true,
                                                /*has_scratch=*/true));
  ASSERT_TRUE(!mtp_should_route_stochastic_draft(0.7f, 0u, 0.95f, 0.0f, 128u, /*enabled=*/false,
                                                 /*has_scratch=*/true));
  ASSERT_TRUE(!mtp_should_route_stochastic_draft(0.7f, 40u, 0.95f, 0.05f, 128u, /*enabled=*/false,
                                                 /*has_scratch=*/true));
  ASSERT_TRUE(!mtp_should_route_stochastic_draft(0.0f, 0u, 0.95f, 0.0f, 128u, /*enabled=*/true,
                                                 /*has_scratch=*/true));

  // Verify `v18_cascade_step_eligible` never intercepts `sampled && top_k == 0` with `K2=128` truncation.
  ASSERT_TRUE(!v18_cascade_step_eligible(/*treewy_enabled=*/true, /*max_rem=*/16u,
                                         /*constraint_active=*/false, /*pos0=*/64u,
                                         /*indexer_budget=*/2048u, /*qsa_i8_enabled=*/true,
                                         /*sampled=*/true, /*min_p=*/0.0f, /*top_k=*/0u));

  // Verify `resolve_verify_screen_plan` disables `TwoLevelScreenedHead` when `top_k == 0` or `min_p > 0`
  // on `kSparseTopK` so unscreened full-vocab `z_all` + exact `verify_logits_dev_` are produced.
  const auto sp_tk0 = resolve_verify_screen_plan(4u, VerifyReadoutMode::kSparseTopK, 0u, 0.0f,
                                                 /*tl_active=*/true, /*has_legacy=*/true,
                                                 /*forced_rows=*/true);
  ASSERT_TRUE(!sp_tk0.any_screened());
  const auto sp_minp = resolve_verify_screen_plan(4u, VerifyReadoutMode::kSparseTopK, 40u, 0.05f,
                                                  /*tl_active=*/true, /*has_legacy=*/true,
                                                  /*forced_rows=*/true);
  ASSERT_TRUE(!sp_minp.any_screened());

  // Case A: Concentrated full-vocab distribution (`V = 400 > 256`, top-256 holds > 99.999% mass)
  // with `top_k = 0, top_p = 0.92` and `top_k = 0, min_p = 0.04`: `used_full_logits` MUST be false!
  {
    constexpr uint32_t V = 400u;
    constexpr uint32_t K = 3u;
    std::vector<float> full_rows((K + 1u) * V, -25.0f);
    std::vector<arcjet::xe::gemv::TokenSelectTopKOutput> topk_rows(K + 1u);
    std::vector<arcjet::xe::gemv::TokenSelectTopKOutput> draft_probs(K);
    uint32_t drafts[K] = {0u, 1u, 2u};
    for (uint32_t r = 0u; r <= K; ++r) {
      for (uint32_t i = 0u; i < 16u; ++i) {
        full_rows[r * V + i] = 5.0f - 0.45f * static_cast<float>(i);
      }
      topk_rows[r] = make_sorted_topk_logits(&full_rows[r * V], V, 0.7f, /*fill_z_all=*/true);
      if (r < K) {
        std::vector<double> q(32u, 0.0);
        q[0] = 0.50;
        q[1] = 0.30;
        q[2] = 0.20;
        draft_probs[r] = make_draft_prob_topk(q);
      }
    }
    bool used_full = true;
    const auto d1 = verify_draft_stochastic_auto_topk_or_full(
        drafts, draft_probs.data(), K, topk_rows.data(), full_rows.data(), V, 0.7f, 0.92f, 0u,
        0.0f, 0x1111ULL, 0u, &used_full);
    ASSERT_TRUE(!used_full);
    ASSERT_TRUE(!d1.emitted_tokens.empty());

    used_full = true;
    const auto d2 = verify_draft_stochastic_auto_topk_or_full(
        drafts, draft_probs.data(), K, topk_rows.data(), full_rows.data(), V, 0.7f, 1.0f, 0u,
        0.04f, 0x2222ULL, 0u, &used_full);
    ASSERT_TRUE(!used_full);
    ASSERT_TRUE(!d2.emitted_tokens.empty());
  }

  // Case B: Heavy-tail distribution (`V = 320 > 256` uniform logits!) where top-256 holds only
  // `256 / 320 = 0.80 < top_p = 0.95` while draft `K2 = 128` only covers tokens `0..127`:
  // `verify_draft_stochastic_auto_topk_or_full` MUST set `used_full_logits = true` and emit tail
  // tokens `>= 256` at their exact target rate (zero `K2=128` or `top-256` truncation bias!).
  {
    ScopedEnvVar e1("ARCJET_BLOCK_VERIFY", "1");
    constexpr uint32_t V = 320u;
    constexpr uint32_t K = 2u;
    // Uniform logits 0.0 across all 320 tokens -> top_p = 0.95 keeps `ceil(0.95 * 320) = 304`
    // tokens (`0 .. 303`), each with exact probability `1 / 304`! Tail `[256 .. 303]` has mass
    // `48 / 304 = 0.1578947...`!
    std::vector<float> full_rows((K + 1u) * V, 0.0f);
    std::vector<arcjet::xe::gemv::TokenSelectTopKOutput> topk_rows(K + 1u);
    for (uint32_t r = 0u; r <= K; ++r) {
      topk_rows[r] = make_sorted_topk_logits(&full_rows[r * V], V, 1.0f, /*fill_z_all=*/true);
    }
    // Draft `sub4` truncated to `K2 = 128` uniform over `0 .. 127`:
    std::vector<double> q128(128u, 1.0 / 128.0);
    arcjet::xe::gemv::TokenSelectTopKOutput draft_probs[K] = {make_draft_prob_topk(q128),
                                                              make_draft_prob_topk(q128)};

    uint32_t tail_hits_256_303 = 0u;
    uint32_t cutoff_hits_304_319 = 0u;
    constexpr uint32_t kTrials = 12000u;
    std::mt19937_64 drng(0x424242ULL);
    std::uniform_int_distribution<uint32_t> d128(0u, 127u);
    for (uint32_t tr = 0u; tr < kTrials; ++tr) {
      const uint32_t drafts[K] = {d128(drng), d128(drng)};
      bool used_full = false;
      const auto dec = verify_draft_stochastic_auto_topk_or_full(
          drafts, draft_probs, K, topk_rows.data(), full_rows.data(), V, 1.0f, 0.95f, 0u, 0.0f,
          0xABCD1234ULL, tr * 4u, &used_full);
      ASSERT_TRUE(used_full);
      const uint32_t y0 = dec.emitted_tokens[0];
      if (y0 >= 256u && y0 < 304u) ++tail_hits_256_303;
      if (y0 >= 304u) ++cutoff_hits_304_319;
    }
    const double emp_tail_rate =
        static_cast<double>(tail_hits_256_303) / static_cast<double>(kTrials);
    ASSERT_NEAR(emp_tail_rate, 48.0 / 304.0, 0.02);
    ASSERT_EQ(cutoff_hits_304_319, 0u);  // Strictly honors top_p = 0.95 nucleus boundary!
  }

  // Case C (MIN-4b): Heavy-tail `min_p > 0` (`V = 320 > 256`, `top_k = 0, top_p = 1.0, min_p = 0.05`)
  // where tokens `0..299` all have equal logit `0.0` (`w_255 = 1.0 >= min_p = 0.05`!) and tokens
  // `300..319` have logit `-10.0` (`exp(-10) < 0.05`): MUST trigger `used_full_logits = true` and
  // emit tail tokens `256..299` at exact target rate `44 / 300` while emitting `0` tokens `>= 300`!
  {
    ScopedEnvVar e1("ARCJET_BLOCK_VERIFY", "1");
    constexpr uint32_t V = 320u;
    constexpr uint32_t K = 2u;
    std::vector<float> full_rows((K + 1u) * V, -10.0f);
    std::vector<arcjet::xe::gemv::TokenSelectTopKOutput> topk_rows(K + 1u);
    for (uint32_t r = 0u; r <= K; ++r) {
      for (uint32_t i = 0u; i < 300u; ++i) full_rows[r * V + i] = 0.0f;
      topk_rows[r] = make_sorted_topk_logits(&full_rows[r * V], V, 1.0f, /*fill_z_all=*/true);
    }
    std::vector<double> q128(128u, 1.0 / 128.0);
    arcjet::xe::gemv::TokenSelectTopKOutput draft_probs[K] = {make_draft_prob_topk(q128),
                                                              make_draft_prob_topk(q128)};
    uint32_t tail_hits_256_299 = 0u;
    uint32_t cutoff_hits_300_319 = 0u;
    constexpr uint32_t kTrials = 12000u;
    std::mt19937_64 drng(0x515151ULL);
    std::uniform_int_distribution<uint32_t> d128(0u, 127u);
    for (uint32_t tr = 0u; tr < kTrials; ++tr) {
      const uint32_t drafts[K] = {d128(drng), d128(drng)};
      bool used_full = false;
      const auto dec = verify_draft_stochastic_auto_topk_or_full(
          drafts, draft_probs, K, topk_rows.data(), full_rows.data(), V, 1.0f, 1.0f, 0u, 0.05f,
          0x77881234ULL, tr * 4u, &used_full);
      ASSERT_TRUE(used_full);
      const uint32_t y0 = dec.emitted_tokens[0];
      if (y0 >= 256u && y0 < 300u) ++tail_hits_256_299;
      if (y0 >= 300u) ++cutoff_hits_300_319;
    }
    const double emp_tail_rate =
        static_cast<double>(tail_hits_256_299) / static_cast<double>(kTrials);
    ASSERT_NEAR(emp_tail_rate, 44.0 / 300.0, 0.02);
    ASSERT_EQ(cutoff_hits_300_319, 0u);
  }
}

ARCJET_TEST(mtp_v21_spec3a_dormant_constraint_mid_burst_and_k33_fallback) {
  using namespace arcjet::models::qwen4;

  // 1. MIN-4c: Dormant `TokenConstraint` activating mid-burst under `ARCJET_BLOCK_VERIFY=1` in
  //    `verify_draft_stochastic` (`verify_draft_stochastic_with_cached_draft`):
  //    Starts dormant (`!active()`), activates as soon as `trigger_tok = 1u` is accepted, and once
  //    active forbids `2u` (allowing `{0u, 3u}`). Even when unconstrained `P == Q` accepts all
  //    `K = 3` drafts `{1u, 2u, 0u}`, post-block constraint validation MUST stop at index 1 (`2u`),
  //    record the refusal, redraw row 1 from `{0u, 3u}`, and truncate (`accepted_count == 1`).
  class DormantActivateConstraint final : public arcjet::TokenConstraint {
   public:
    bool active() const noexcept override { return active_; }
    bool allows(uint32_t t) const noexcept override { return !active_ || (t != 2u); }
    void accept(uint32_t t) noexcept override {
      accepted.push_back(t);
      if (t == 1u) active_ = true;
    }
    void note_refused(uint32_t t) const noexcept override { refused.push_back(t); }
    uint32_t allowed_prefix(const uint32_t* toks, uint32_t n) const noexcept override {
      bool sim_act = active_;
      for (uint32_t i = 0u; i < n; ++i) {
        if (sim_act && toks[i] == 2u) return i;
        if (toks[i] == 1u) sim_act = true;
      }
      return n;
    }
    uint32_t propose_drafts(uint32_t*, uint32_t) const override { return 0u; }
    uint32_t fallback_token() const noexcept override { return 0u; }

    bool active_ = false;
    std::vector<uint32_t> accepted;
    mutable std::vector<uint32_t> refused;
  };

  {
    ScopedEnvVar env_on("ARCJET_BLOCK_VERIFY", "1");
    constexpr uint32_t V = 4u;
    constexpr uint32_t K = 3u;
    // Unconstrained P == Q strongly favors {1u, 2u, 0u, 3u} so block verify accepts all 3 drafts:
    const std::vector<uint32_t> drafts = {1u, 2u, 0u};
    const std::vector<std::vector<float>> draft_logits = {
        {0.0f, 6.0f, 0.0f, 0.0f},
        {1.0f, -5.0f, 6.0f, 2.0f},
        {6.0f, 0.0f, 0.0f, 0.0f},
    };
    const float target_logits[(K + 1u) * V] = {
        0.0f, 6.0f, 0.0f, 0.0f,
        1.0f, -5.0f, 6.0f, 2.0f,  // row 1: unconstrained favors banned 2u; masked favors 3u/0u!
        6.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 6.0f,
    };

    for (uint32_t trial = 0u; trial < 32u; ++trial) {
      DormantActivateConstraint dc;
      ASSERT_TRUE(!dc.active());
      std::mt19937_64 rng(0x13572468ULL + trial);
      uint64_t redraws = 0u;
      const auto dec = verify_draft_stochastic(drafts, draft_logits, target_logits, V, 0.7f, 1.0f,
                                               0u, rng, &dc, &redraws);
      ASSERT_TRUE(dc.active());
      ASSERT_EQ(dec.accepted_count, 1u);
      ASSERT_EQ(dec.emitted_tokens.size(), 2u);
      ASSERT_EQ(dec.emitted_tokens[0], 1u);
      ASSERT_TRUE(dec.emitted_tokens[1] == 0u || dec.emitted_tokens[1] == 3u);
      ASSERT_EQ(redraws, 1ULL);
      ASSERT_EQ(dc.refused.size(), 1u);
      ASSERT_EQ(dc.refused[0], 2u);
      ASSERT_EQ(dc.accepted, dec.emitted_tokens);
    }
  }

  // 2. MIN-4d: `K > kMaxStackBlockK` (`K = 33 > 32`) in `verify_draft_stochastic_sparse_topk`
  //    falls back cleanly to token-by-token Leviathan-Chen (bit-exact with `ARCJET_BLOCK_VERIFY=0`,
  //    zero stack overflow under ASan/UBSan).
  {
    constexpr uint32_t V = 6u;
    constexpr uint32_t K = 33u;
    std::vector<arcjet::xe::gemv::TokenSelectTopKOutput> tk_t(K + 1u);
    std::vector<arcjet::xe::gemv::TokenSelectTopKOutput> tk_q(K);
    std::vector<uint32_t> drafts(K);
    for (uint32_t j = 0u; j <= K; ++j) {
      const float row[V] = {2.5f, 1.8f, 1.1f, 0.3f, -0.5f, -1.2f};
      tk_t[j] = make_sorted_topk_logits(row, V, 0.8f);
      if (j < K) {
        tk_q[j] = make_draft_prob_topk({0.40, 0.25, 0.15, 0.10, 0.05, 0.05});
        drafts[j] = j % 4u;
      }
    }
    for (uint32_t s = 0u; s < 16u; ++s) {
      VerifyDecision d_on, d_off;
      {
        ScopedEnvVar e1("ARCJET_BLOCK_VERIFY", "1");
        d_on = verify_draft_stochastic_sparse_topk(drafts.data(), tk_q.data(), K, tk_t.data(),
                                                   0.8f, 0.95f, 5u, 0xABCDEFULL + s, s * 64u);
      }
      {
        ScopedEnvVar e0("ARCJET_BLOCK_VERIFY", "0");
        d_off = verify_draft_stochastic_sparse_topk(drafts.data(), tk_q.data(), K, tk_t.data(),
                                                    0.8f, 0.95f, 5u, 0xABCDEFULL + s, s * 64u);
      }
      ASSERT_EQ(d_on.accepted_count, d_off.accepted_count);
      ASSERT_EQ(d_on.emitted_tokens, d_off.emitted_tokens);
    }

    // Also check `P == Q` across all 33 drafts -> accepts all 33 drafts + 1 bonus = 34 tokens:
    const float eq_row[V] = {2.0f, 1.5f, 1.0f, 0.5f, 0.0f, -0.5f};
    const auto eq_p = exact_filtered_dist_ref(eq_row, V, 0.8f, 1.0f, 0u);
    for (uint32_t j = 0u; j <= K; ++j) {
      tk_t[j] = make_sorted_topk_logits(eq_row, V, 0.8f);
      if (j < K) {
        tk_q[j] = make_draft_prob_topk(eq_p);
        drafts[j] = j % V;
      }
    }
    ScopedEnvVar e1("ARCJET_BLOCK_VERIFY", "1");
    const auto dec33 = verify_draft_stochastic_sparse_topk(drafts.data(), tk_q.data(), K,
                                                           tk_t.data(), 0.8f, 1.0f, 0u, 77ULL, 0u);
    ASSERT_EQ(dec33.accepted_count, 33u);
    ASSERT_EQ(dec33.emitted_tokens.size(), 34u);
  }
}

ARCJET_TEST(mtp_v21_spec4a_8gram_long_context_anchor_rescue_and_o1_hygiene) {
  using namespace arcjet::models::qwen4;

  ASSERT_TRUE(parse_lookup_8gram_env(true));
  ASSERT_TRUE(!parse_lookup_8gram_env(false));

  // Build a 40,000-token long-file repository context (`>= 32K`):
  // - Position ~500 holds a unique 8-gram anchor `[501, 502, 503, 504, 10, 20, 30, 40]` followed
  //   by 24 target body tokens `[9000 .. 9023]`.
  // - Over the next 38,000 tokens, 24 different functions share the trailing 4-gram
  //   `[10, 20, 30, 40]` (with different preceding 4 tokens `[600+f, ...]`), completely evicting
  //   the position-500 entry from the 8-way 4-gram MRU bucket (`24 > 8`) while leaving the unique
  //   8-gram intact in `table8_`!
  std::vector<uint32_t> long_ctx;
  long_ctx.reserve(41000u);
  for (uint32_t i = 0u; i < 500u; ++i) long_ctx.push_back(1000u + (i % 97u));
  const uint32_t anchor_prefix7[7] = {501u, 502u, 503u, 504u, 10u, 20u, 30u};
  for (uint32_t t : anchor_prefix7) long_ctx.push_back(t);
  long_ctx.push_back(40u);
  for (uint32_t j = 0u; j < 24u; ++j) long_ctx.push_back(9000u + j);

  for (uint32_t fn = 0u; fn < 24u; ++fn) {
    for (uint32_t pad = 0u; pad < 1550u; ++pad) {
      long_ctx.push_back(2000u + ((fn * 131u + pad) % 251u));
    }
    long_ctx.push_back(600u + fn);
    long_ctx.push_back(700u + fn);
    long_ctx.push_back(800u + fn);
    long_ctx.push_back(900u + fn);
    long_ctx.push_back(10u);
    long_ctx.push_back(20u);
    long_ctx.push_back(30u);
    long_ctx.push_back(40u);
    for (uint32_t j = 0u; j < 24u; ++j) long_ctx.push_back(15000u + fn * 32u + j);
  }
  for (uint32_t t : anchor_prefix7) long_ctx.push_back(t);
  ASSERT_TRUE(long_ctx.size() >= 38000u);

  // 1. With `ARCJET_LOOKUP_8GRAM=0`, the 4-gram bucket evicted position 500 (`out[0] != 9000u`).
  {
    ScopedEnvVar env_off("ARCJET_LOOKUP_8GRAM", "0");
    PromptLookupProposer p_off;
    p_off.feed_tokens(long_ctx.data(), long_ctx.size());
    uint32_t out[4]{};
    uint32_t matched_n = 0u;
    const uint32_t got = p_off.propose(40u, 4u, out, &matched_n);
    ASSERT_EQ(got, 4u);
    ASSERT_TRUE(out[0] != 9000u);
    ASSERT_EQ(p_off.anchor8_hits(), 0ULL);
  }

  // 2. With `ARCJET_LOOKUP_8GRAM=1` (default), BOTH `propose()` and `propose_long()` rescue the
  //    exact 24-token continuation `[9000 .. 9023]` with zero steady-state heap allocations!
  {
    ScopedEnvVar env_on("ARCJET_LOOKUP_8GRAM", "1");
    PromptLookupProposer p_on;
    ASSERT_EQ(p_on.anchor8_memory_bytes(), PromptLookupProposer::kAnchor8TableBytes);
    ASSERT_TRUE(p_on.anchor8_memory_bytes() <= 1536ULL * 1024ULL);  // <= 1.5 MiB spec budget
    ASSERT_EQ(p_on.memory_bytes(), PromptLookupProposer::kStaticMemoryBytes);
    ASSERT_TRUE(p_on.memory_bytes() <= 4ULL * 1024ULL * 1024ULL);

    p_on.feed_tokens(long_ctx.data(), long_ctx.size());

    uint32_t out_narrow[4]{};
    uint32_t matched_n = 0u;
    uint32_t out_wide[24]{};
    uint32_t ext = 0u;

    g_logic_alloc_count = 0u;
    g_logic_track_allocs = true;
    const uint32_t got_narrow = p_on.propose(40u, 4u, out_narrow, &matched_n);
    const uint32_t order_narrow = p_on.last_matched_order();
    const uint32_t got_wide = p_on.propose_long(40u, 24u, out_wide, &ext, &matched_n);
    const uint32_t order_wide = p_on.last_matched_order();
    g_logic_track_allocs = false;

    ASSERT_EQ(g_logic_alloc_count, 0u);
    ASSERT_EQ(got_narrow, 4u);
    ASSERT_EQ(order_narrow, 8u);
    for (uint32_t j = 0u; j < 4u; ++j) ASSERT_EQ(out_narrow[j], 9000u + j);

    ASSERT_EQ(got_wide, 24u);
    ASSERT_EQ(order_wide, 8u);
    ASSERT_TRUE(ext >= 8u);
    for (uint32_t j = 0u; j < 24u; ++j) ASSERT_EQ(out_wide[j], 9000u + j);
    ASSERT_TRUE(p_on.anchor8_hits() >= 2ULL);

    // MIN-1: After an 8-gram hit in `propose()`, `follow_cont_` is armed so the immediate next
    // step follows the true source in O(1) even if its own 8-gram were absent:
    p_on.feed_token(40u);
    uint32_t out_follow[4]{};
    const uint32_t got_follow = p_on.propose(9000u, 4u, out_follow);
    ASSERT_EQ(got_follow, 4u);
    for (uint32_t j = 0u; j < 4u; ++j) ASSERT_EQ(out_follow[j], 9001u + j);

    // MIN-2: When `ARCJET_LOOKUP_8GRAM=0`, a 4-gram hit in `propose_long()` whose backward
    // extension happens to reach `strict >= 8` MUST NOT increment `anchor8_hits()` or report
    // `last_matched_order() == 8u` (preserving 4-gram reject-cooldown accounting).
    {
      ScopedEnvVar env_tmp_off("ARCJET_LOOKUP_8GRAM", "0");
      PromptLookupConfig cfg4{};
      cfg4.anchor8_min_context = 8u;
      PromptLookupProposer p4(cfg4);
      std::vector<uint32_t> h4 = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 50, 51, 52, 53,
                                  1, 2, 3, 4, 5, 6, 7, 8, 9};
      p4.feed_tokens(h4.data(), h4.size());
      uint32_t out4[4]{};
      uint32_t ext4 = 0u;
      ASSERT_EQ(p4.propose_long(10u, 4u, out4, &ext4), 4u);
      ASSERT_TRUE(ext4 >= 8u);
      ASSERT_EQ(p4.last_matched_order(), 4u);
      ASSERT_EQ(p4.anchor8_hits(), 0ULL);
    }

    // 3. O(1) pointer-swapping `swap()` and `clear()` with 0 heap allocations:
    PromptLookupProposer p_other;
    g_logic_alloc_count = 0u;
    g_logic_track_allocs = true;
    p_on.swap(p_other);
    p_other.clear();
    p_other.clear();  // Second clear is O(1) dirty-flag short-circuit
    g_logic_track_allocs = false;
    ASSERT_EQ(g_logic_alloc_count, 0u);
    ASSERT_EQ(p_other.total_fed(), 0ULL);

    // 4. `sync_to_history` tail rollback purges rolled-back 8-grams cleanly (`truncate_index_from`):
    PromptLookupConfig cfg_small{};
    cfg_small.anchor8_min_context = 8u;
    PromptLookupProposer p_rb(cfg_small);
    std::vector<uint32_t> h_rb = {1, 2, 3, 4, 5, 6, 7, 8, 99, 100, 101};
    p_rb.sync_to_history(h_rb.data(), h_rb.size());
    // Rewind before token `8` + `99..101`, then query `[1..8]`: must NOT propose stale `99`!
    p_rb.sync_to_history(h_rb.data(), 7u);
    uint32_t rb_out[3]{};
    ASSERT_EQ(p_rb.propose(8u, 3u, rb_out), 0u);
  }
}

ARCJET_TEST(mtp_v21_spec4b_forced_fusion_and_masked_draft_selection) {
  using namespace arcjet::models::qwen4;

  ASSERT_TRUE(parse_grammar_fuse_mtp_env(nullptr));
  ASSERT_TRUE(parse_grammar_fuse_mtp_env("1"));
  ASSERT_TRUE(parse_grammar_fuse_mtp_env("ON"));
  ASSERT_TRUE(!parse_grammar_fuse_mtp_env("0"));
  ASSERT_TRUE(!parse_grammar_fuse_mtp_env("false"));

  // 1. `fuse_forced_and_lookup_drafts`: `1 <= f < K` forced singletons (`{21, 22}`) fused with
  //    suffix-lookup continuation (`{23, 24}`) on the same `K = 4` verify chain!
  {
    const std::vector<uint32_t> hist = {5, 6, 20, 21, 22, 23, 24, 25, 9, 5, 6};
    PromptLookupProposer lookup;
    lookup.sync_to_history(hist.data(), hist.size());

    // Ban token `99`, force `{21, 22}` first (`f = 2 < K = 4`):
    ForcedPrefixMockConstraint c_ok({21u, 22u}, /*banned_after=*/{99u});
    uint32_t drafts[4]{};
    bool forced = false;
    uint32_t matched_n = 0u;
    uint32_t forced_only = 0u;

    g_logic_alloc_count = 0u;
    g_logic_track_allocs = true;
    const uint32_t got_fused = fuse_forced_and_lookup_drafts(
        /*cur_token=*/20u, hist.data(), hist.size(), /*lookup_max_k=*/4u, /*min_k_req=*/4u,
        /*vocab_size=*/128u, &c_ok, &lookup, /*prompt_lookup_enabled=*/true,
        /*fuse_enabled=*/true, drafts, &forced, &matched_n, &forced_only);
    g_logic_track_allocs = false;

    ASSERT_EQ(g_logic_alloc_count, 0u);
    ASSERT_TRUE(forced);
    ASSERT_EQ(forced_only, 2u);
    ASSERT_EQ(got_fused, 4u);
    ASSERT_EQ(drafts[0], 21u);
    ASSERT_EQ(drafts[1], 22u);
    ASSERT_EQ(drafts[2], 23u);
    ASSERT_EQ(drafts[3], 24u);
    ASSERT_TRUE(c_ok.accepted_log.empty());  // Must never mutate `constraint` during drafting!

    // When `ARCJET_GRAMMAR_FUSE_MTP=0` (`fuse_enabled = false`), truncates back to `K = f = 2`:
    const uint32_t got_unfused = fuse_forced_and_lookup_drafts(
        20u, hist.data(), hist.size(), 4u, 4u, 128u, &c_ok, &lookup, true,
        /*fuse_enabled=*/false, drafts, &forced, &matched_n, &forced_only);
    ASSERT_TRUE(forced);
    ASSERT_EQ(forced_only, 2u);
    ASSERT_EQ(got_unfused, 2u);

    // If suffix-lookup proposes `24` at index 3 and `constraint` forbids `24`, prunes cleanly to 3:
    ForcedPrefixMockConstraint c_ban24({21u, 22u}, /*banned_after=*/{24u});
    const uint32_t got_pruned = fuse_forced_and_lookup_drafts(
        20u, hist.data(), hist.size(), 4u, 4u, 128u, &c_ban24, &lookup, true,
        /*fuse_enabled=*/true, drafts, &forced, &matched_n, &forced_only);
    ASSERT_TRUE(forced);
    ASSERT_EQ(forced_only, 2u);
    ASSERT_EQ(got_pruned, 3u);
    ASSERT_EQ(drafts[0], 21u);
    ASSERT_EQ(drafts[1], 22u);
    ASSERT_EQ(drafts[2], 23u);
  }

  // 2. `select_masked_greedy_draft_from_topk`: skips higher-logit forbidden tokens, 0 allocs.
  {
    ForcedPrefixMockConstraint c_mask({21u}, /*banned_after=*/{10u, 11u});
    const float logits[6] = {0.1f, 0.2f, 5.0f, 1.0f, 9.0f, 8.0f};
    // Build custom top-k sorted descending: id 10 (9.0), id 11 (8.0), id 12 (5.0), id 13 (1.0)
    arcjet::xe::gemv::TokenSelectTopKOutput tk{};
    tk.header.count = 4u;
    tk.candidates[0] = {9.0f, 10u};  // banned!
    tk.candidates[1] = {8.0f, 11u};  // banned!
    tk.candidates[2] = {5.0f, 12u};  // first legal!
    tk.candidates[3] = {1.0f, 13u};
    (void)logits;

    uint32_t chain[3] = {21u, 0u, 0u};
    g_logic_alloc_count = 0u;
    g_logic_track_allocs = true;
    const bool ok = select_masked_greedy_draft_from_topk(tk, 64u, c_mask, chain, /*slot_idx=*/1u);
    g_logic_track_allocs = false;
    ASSERT_TRUE(ok);
    ASSERT_EQ(g_logic_alloc_count, 0u);
    ASSERT_EQ(chain[1], 12u);
  }

  // 3. `select_masked_sampled_draft_from_topk`: exact conditional rejection-sampling identity
  //    (`keep_existing_if_allowed = true` AND `false` both match exact `q|_A(v) = q(v)/q(A)`!).
  {
    BanConstraint ban({0u, 2u});  // Legal tokens: {1, 3, 4} with raw probs {0.20, 0.15, 0.05} -> sum 0.40
    const std::vector<double> raw_q = {0.35, 0.20, 0.25, 0.15, 0.05};
    const auto raw_tk = make_draft_prob_topk(raw_q);
    const double exact_masked[5] = {0.0, 0.20 / 0.40, 0.0, 0.15 / 0.40, 0.05 / 0.40};

    constexpr uint32_t kTrials = 20000u;
    double emp_keep[5]{};
    double emp_fresh[5]{};
    std::mt19937_64 gpu_rng(0x778899ULL);
    std::discrete_distribution<uint32_t> raw_dist(raw_q.begin(), raw_q.end());

    for (uint32_t tr = 0u; tr < kTrials; ++tr) {
      uint32_t chain_keep[1] = {raw_dist(gpu_rng)};  // Simulates unconstrained GPU sample ~ raw_q
      arcjet::xe::gemv::TokenSelectTopKOutput masked_keep{};
      ASSERT_TRUE(select_masked_sampled_draft_from_topk(raw_tk, 5u, ban, 0xCAFEBABEULL, tr, 0x50u,
                                                        chain_keep, 0u, masked_keep,
                                                        /*keep_existing_if_allowed=*/true));
      ASSERT_TRUE(ban.allows(chain_keep[0]));
      emp_keep[chain_keep[0]] += 1.0 / static_cast<double>(kTrials);

      uint32_t chain_fresh[1] = {0u};
      arcjet::xe::gemv::TokenSelectTopKOutput masked_fresh{};
      ASSERT_TRUE(select_masked_sampled_draft_from_topk(raw_tk, 5u, ban, 0xCAFEBABEULL, tr, 0x60u,
                                                        chain_fresh, 0u, masked_fresh,
                                                        /*keep_existing_if_allowed=*/false));
      ASSERT_TRUE(ban.allows(chain_fresh[0]));
      emp_fresh[chain_fresh[0]] += 1.0 / static_cast<double>(kTrials);

      if (tr == 0u) {
        ASSERT_EQ(masked_keep.header.count, 3u);
        ASSERT_NEAR(static_cast<double>(masked_keep.candidates[0].logit), exact_masked[1], 1e-6);
        ASSERT_NEAR(static_cast<double>(masked_keep.candidates[1].logit), exact_masked[3], 1e-6);
        ASSERT_NEAR(static_cast<double>(masked_keep.candidates[2].logit), exact_masked[4], 1e-6);
      }
    }

    double tv_keep = 0.0;
    double tv_fresh = 0.0;
    for (uint32_t v = 0u; v < 5u; ++v) {
      tv_keep += 0.5 * std::abs(emp_keep[v] - exact_masked[v]);
      tv_fresh += 0.5 * std::abs(emp_fresh[v] - exact_masked[v]);
    }
    ASSERT_EQ(emp_keep[0], 0.0);
    ASSERT_EQ(emp_keep[2], 0.0);
    ASSERT_TRUE(tv_keep < 0.015);
    ASSERT_TRUE(tv_fresh < 0.015);
  }
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
