#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

#include "arcjet/token_constraint.h"
#include "arcjet/types.h"
#include "mtp_runner.h"
#include "test_harness.h"

namespace {

using namespace arcjet;
using namespace arcjet::models::qwen4;

struct ScopedEnv {
  std::string name;
  bool had_old = false;
  std::string old_val;

  explicit ScopedEnv(const char* n, const char* v) : name(n) {
    if (const char* cur = std::getenv(n); cur != nullptr) {
      had_old = true;
      old_val = cur;
    }
    if (v != nullptr) {
      setenv(n, v, 1);
    } else {
      unsetenv(n);
    }
  }
  ~ScopedEnv() {
    if (had_old) {
      setenv(name.c_str(), old_val.c_str(), 1);
    } else {
      unsetenv(name.c_str());
    }
  }
};

class BurstConstraint final : public TokenConstraint {
 public:
  BurstConstraint(std::vector<uint32_t> drafts,
                  bool unique,
                  bool active = true,
                  uint32_t allow_limit = ~0U)
      : drafts_(std::move(drafts)),
        unique_(unique),
        active_(active),
        allow_limit_(allow_limit) {}

  bool active() const noexcept override { return active_; }
  bool allows(uint32_t token) const noexcept override {
    return pos_ < drafts_.size() && token == drafts_[pos_];
  }
  void accept(uint32_t token) noexcept override {
    ++accepted_;
    if (pos_ < drafts_.size() && token == drafts_[pos_]) {
      ++pos_;
    }
  }
  uint32_t allowed_prefix(const uint32_t* tokens, uint32_t n) const noexcept override {
    const uint32_t cap = std::min(n, allow_limit_);
    uint32_t matched = 0u;
    for (uint32_t i = 0u; i < cap; ++i) {
      if (pos_ + i >= drafts_.size()) break;
      if (tokens[i] != drafts_[pos_ + i]) break;
      ++matched;
    }
    return matched;
  }
  uint32_t propose_drafts(uint32_t* out, uint32_t max_tokens) const override {
    if (out == nullptr || max_tokens == 0u) return 0u;
    uint32_t n = 0u;
    while (n < max_tokens && pos_ + n < drafts_.size()) {
      out[n] = drafts_[pos_ + n];
      ++n;
    }
    return n;
  }
  bool drafts_are_forced() const noexcept override { return unique_ && pos_ < drafts_.size(); }
  uint32_t fallback_token() const noexcept override {
    return (pos_ < drafts_.size()) ? drafts_[pos_] : 0u;
  }

  size_t pos() const noexcept { return pos_; }
  uint32_t accepted() const noexcept { return accepted_; }

 private:
  std::vector<uint32_t> drafts_;
  bool unique_;
  bool active_;
  uint32_t allow_limit_;
  size_t pos_ = 0u;
  uint32_t accepted_ = 0u;
};

ARCJET_TEST(v17_t05_qsa_compact_split_eligibility_and_shared_verify_suppression) {
  // Env toggle parser: default ON = true; explicit false spellings disable.
  ASSERT_TRUE(parse_qsa_compact_split_env(nullptr));
  ASSERT_TRUE(parse_qsa_compact_split_env(""));
  ASSERT_TRUE(parse_qsa_compact_split_env("1", false));
  ASSERT_TRUE(parse_qsa_compact_split_env("TRUE", false));
  ASSERT_TRUE(parse_qsa_compact_split_env("on", false));
  ASSERT_TRUE(!parse_qsa_compact_split_env("0", true));
  ASSERT_TRUE(!parse_qsa_compact_split_env("false", true));
  ASSERT_TRUE(!parse_qsa_compact_split_env("OFF", true));
  ASSERT_TRUE(parse_qsa_compact_split_env("invalid", true));

  // Eligibility matrix across M = 1..8 (M=1 decode_graph, M=2..5 narrow, M=5..8 copy_block).
  for (uint32_t m = 1u; m <= 8u; ++m) {
    ASSERT_TRUE(qsa_compact_split_verify_active(
        /*compact_scratch=*/true, KvQuantMode::Q8G32, /*use_qsa_mask=*/true,
        /*radix_active=*/true, m, /*head_dim=*/256u, /*kpool=*/4u,
        /*num_q_heads=*/16u, /*num_kv_heads=*/2u, /*env_enabled=*/true));
  }

  // Fallback cases (must return false).
  ASSERT_TRUE(!qsa_compact_split_verify_active(
      true, KvQuantMode::Q8G32, true, true, 0u, 256u, 4u, 16u, 2u, true));
  ASSERT_TRUE(!qsa_compact_split_verify_active(
      true, KvQuantMode::Q8G32, true, true, 9u, 256u, 4u, 16u, 2u, true));
  ASSERT_TRUE(!qsa_compact_split_verify_active(
      false, KvQuantMode::Q8G32, true, true, 4u, 256u, 4u, 16u, 2u, true));
  ASSERT_TRUE(!qsa_compact_split_verify_active(
      true, KvQuantMode::Fp16, true, true, 4u, 256u, 4u, 16u, 2u, true));
  ASSERT_TRUE(!qsa_compact_split_verify_active(
      true, KvQuantMode::Q8G32, false, true, 4u, 256u, 4u, 16u, 2u, true));
  ASSERT_TRUE(!qsa_compact_split_verify_active(
      true, KvQuantMode::Q8G32, true, false, 4u, 256u, 4u, 16u, 2u, true));
  ASSERT_TRUE(!qsa_compact_split_verify_active(
      true, KvQuantMode::Q8G32, true, true, 4u, 128u, 4u, 16u, 2u, true));
  ASSERT_TRUE(!qsa_compact_split_verify_active(
      true, KvQuantMode::Q8G32, true, true, 4u, 256u, 8u, 16u, 2u, true));
  ASSERT_TRUE(!qsa_compact_split_verify_active(
      true, KvQuantMode::Q8G32, true, true, 4u, 256u, 4u, 16u, 0u, true));
  ASSERT_TRUE(!qsa_compact_split_verify_active(
      true, KvQuantMode::Q8G32, true, true, 4u, 256u, 4u, 15u, 2u, true));
  ASSERT_TRUE(!qsa_compact_split_verify_active(
      true, KvQuantMode::Q8G32, true, true, 4u, 256u, 4u, 16u, 2u, false));

  // Suppresses legacy use_shared_verify whenever compact-split is active.
  ArcjetModelConfig cfg{};
  cfg.qsa_head_dim = 256u;
  cfg.qsa_num_attention_heads = 16u;
  cfg.qsa_num_kv_heads = 2u;
  ScopedEnv shared_on("ARCJET_QSA_VERIFY_SHARED_KV", "1");
  for (uint32_t m = 2u; m <= 5u; ++m) {
    ASSERT_TRUE(mtp_verify_should_use_shared_kv(
        /*compact_split_active=*/false, 200000u, m, cfg, KvQuantMode::Q8G32));
    ASSERT_TRUE(!mtp_verify_should_use_shared_kv(
        /*compact_split_active=*/true, 200000u, m, cfg, KvQuantMode::Q8G32));
  }
}

ARCJET_TEST(v17_t05_pick_grammar_forced_drafts_delegates_to_burst) {
  // 1. Multi-token forced burst extracted cleanly without mutating live constraint state.
  BurstConstraint forced_c({700u, 701u, 702u, 703u}, /*unique=*/true, /*active=*/true);
  uint32_t drafts[6] = {};
  bool forced = false;
  const uint32_t got = pick_grammar_forced_drafts(forced_c, 1000u, drafts, 6u, &forced);
  ASSERT_TRUE(forced);
  ASSERT_EQ(got, 4u);
  ASSERT_EQ(drafts[0], 700u);
  ASSERT_EQ(drafts[1], 701u);
  ASSERT_EQ(drafts[2], 702u);
  ASSERT_EQ(drafts[3], 703u);
  ASSERT_EQ(forced_c.pos(), size_t(0));
  ASSERT_EQ(forced_c.accepted(), 0u);

  // 2. OOV refusal leaves caller buffer untouched.
  for (uint32_t i = 0u; i < 6u; ++i) drafts[i] = 0xBEEF0000u + i;
  forced = true;
  ASSERT_EQ(pick_grammar_forced_drafts(forced_c, /*vocab_size=*/702u, drafts, 6u, &forced), 0u);
  ASSERT_TRUE(!forced);
  for (uint32_t i = 0u; i < 6u; ++i) ASSERT_EQ(drafts[i], 0xBEEF0000u + i);

  // 3. Partial allowed_prefix refusal rejects the burst and leaves caller buffer untouched.
  BurstConstraint mid_refusal({700u, 701u, 702u, 703u}, /*unique=*/true, /*active=*/true,
                              /*allow_limit=*/2u);
  for (uint32_t i = 0u; i < 6u; ++i) drafts[i] = 0xCAFE0000u + i;
  forced = true;
  ASSERT_EQ(pick_grammar_forced_drafts(mid_refusal, 1000u, drafts, 6u, &forced), 0u);
  ASSERT_TRUE(!forced);
  for (uint32_t i = 0u; i < 6u; ++i) ASSERT_EQ(drafts[i], 0xCAFE0000u + i);

  // 4. Non-forced / dormant constraints yield 0 without touching drafts.
  BurstConstraint non_forced({700u, 701u}, /*unique=*/false, /*active=*/true);
  ASSERT_EQ(pick_grammar_forced_drafts(non_forced, 1000u, drafts, 6u, &forced), 0u);
  ASSERT_TRUE(!forced);
  BurstConstraint dormant({700u, 701u}, /*unique=*/true, /*active=*/false);
  ASSERT_EQ(pick_grammar_forced_drafts(dormant, 1000u, drafts, 6u, &forced), 0u);
  ASSERT_TRUE(!forced);
}

ARCJET_TEST(v17_t05_v17_spec_policy_bridge_and_fallback) {
  ASSERT_TRUE(parse_v17_spec_policy_env(nullptr));
  ASSERT_TRUE(parse_v17_spec_policy_env("1", false));
  ASSERT_TRUE(!parse_v17_spec_policy_env("0", true));
  ASSERT_TRUE(!parse_v17_spec_policy_env("off", true));
  ASSERT_TRUE(parse_v17_spec_policy_env("bogus", true));

  // Across short (2K), 64K, and 200K contexts: high acceptance keeps K=3 (avoiding M=5 cliff),
  // low acceptance drops to K=0.
  for (uint32_t ctx : {2048u, 64000u, 200000u}) {
    AdaptiveKController high(3u);
    high.set_v17_spec_policy(true);
    ASSERT_TRUE(high.v17_spec_policy_active());
    uint32_t k_high = high.current_k();
    for (int i = 0; i < 8; ++i) {
      k_high = high.observe(k_high > 0u ? k_high : 1u, k_high > 0u ? k_high : 1u, ctx);
    }
    ASSERT_EQ(k_high, 3u);

    AdaptiveKController low(3u);
    low.set_v17_spec_policy(true);
    uint32_t k_low = low.current_k();
    for (int i = 0; i < 8; ++i) {
      if (k_low == 0u) break;
      k_low = low.observe(k_low, 0u, ctx);
    }
    ASSERT_EQ(k_low, 0u);
  }

  // Lookup / forced steps do not pollute neural P_hat or move K under v17 policy.
  {
    AdaptiveKController c(3u);
    c.set_v17_spec_policy(true);
    (void)c.observe(3u, 3u, 2048u, AdaptiveKStepSource::kNeural);
    const double p1_before = c.p_hat(1u);
    const uint32_t k_before = c.current_k();
    for (int i = 0; i < 4; ++i) {
      ASSERT_EQ(c.observe(3u, 0u, 2048u, AdaptiveKStepSource::kLookup), k_before);
      ASSERT_EQ(c.observe(3u, 0u, 2048u, AdaptiveKStepSource::kForced), k_before);
    }
    ASSERT_NEAR(c.p_hat(1u), p1_before, 1e-12);
    ASSERT_EQ(c.skipped_lookup_steps(), 4u);
    ASSERT_EQ(c.skipped_forced_steps(), 4u);
  }

  // Multi-agent cap: 3+ agents -> K=0; 2 agents -> K=0 (1 with strong lookup hit).
  {
    AdaptiveKController multi(3u);
    multi.set_v17_spec_policy(true);
    multi.set_v17_agents(3u);
    ASSERT_EQ(multi.effective_max_k(2048u), 0u);
    ASSERT_EQ(multi.select_v17_draft_plan(2048u, false).k, 0u);
    multi.set_v17_agents(2u);
    ASSERT_EQ(multi.select_v17_draft_plan(2048u, false).k, 0u);
    ASSERT_TRUE(multi.select_v17_draft_plan(2048u, true).k <= 1u);
  }

  // Qwen4MtpRunner wires ARCJET_V17_SPEC_POLICY (default ON, 0 = v1.6 fallback).
  {
    ScopedEnv v17_unset("ARCJET_V17_SPEC_POLICY", nullptr);
    Qwen4MtpRunner r_on;
    MtpConfig cfg{};
    cfg.adaptive_k = true;
    r_on.set_config(cfg);
    ASSERT_TRUE(r_on.adaptive_controller().v17_spec_policy_active());
  }
  {
    ScopedEnv v17_off("ARCJET_V17_SPEC_POLICY", "0");
    Qwen4MtpRunner r_off;
    MtpConfig cfg{};
    cfg.adaptive_k = true;
    r_off.set_config(cfg);
    ASSERT_TRUE(!r_off.adaptive_controller().v17_spec_policy_active());
  }
}

ARCJET_TEST(v17_t05_runner_multiturn_ingest_prompt_preserves_prefix_delta) {
  Qwen4MtpRunner runner;
  MtpConfig cfg{};
  cfg.prompt_lookup = true;
  cfg.lookup_min_ngram = 3u;
  cfg.lookup_max_ngram = 4u;
  runner.set_config(cfg);

  // Turn 1: initial 128-token prompt with a distinctive repeating tail pattern.
  std::vector<uint32_t> turn1(128u);
  for (uint32_t i = 0u; i < 128u; ++i) {
    turn1[i] = 1000u + (i % 32u);
  }
  const PromptIngestStats st1 = runner.ingest_prompt(turn1.data(), turn1.size(), true);
  ASSERT_EQ(st1.tokens_seen, uint64_t(128));
  ASSERT_EQ(st1.tokens_verified, uint64_t(0));
  ASSERT_EQ(st1.tokens_indexed, uint64_t(128));
  ASSERT_EQ(runner.lookup_proposer().indexed_prompt_len(), uint64_t(128));

  // Extending Turn 2: prefix-cache restore with lcp = 128 must NOT wipe lookup_proposer_.
  runner.restore_prompt_kv(/*restore_pos=*/128u, /*lcp=*/128u);
  std::vector<uint32_t> turn2 = turn1;
  for (uint32_t i = 0u; i < 16u; ++i) {
    turn2.push_back(2000u + i);
  }
  const PromptIngestStats st2 = runner.ingest_prompt(turn2.data(), turn2.size(), true);
  ASSERT_EQ(st2.tokens_seen, uint64_t(144));
  ASSERT_EQ(st2.tokens_verified, uint64_t(128));
  ASSERT_EQ(st2.tokens_indexed, uint64_t(16));
  ASSERT_TRUE(!st2.rewound);
  ASSERT_EQ(runner.lookup_proposer().indexed_prompt_len(), uint64_t(144));

  // reset_stats() + extending Turn 3 also preserve prefix-delta reuse.
  runner.reset_stats();
  runner.restore_prompt_kv(/*restore_pos=*/144u, /*lcp=*/144u);
  std::vector<uint32_t> turn3 = turn2;
  for (uint32_t i = 0u; i < 8u; ++i) {
    turn3.push_back(3000u + i);
  }
  const PromptIngestStats st3 = runner.ingest_prompt(turn3.data(), turn3.size(), true);
  ASSERT_EQ(st3.tokens_verified, uint64_t(144));
  ASSERT_EQ(st3.tokens_indexed, uint64_t(8));
  ASSERT_TRUE(!st3.rewound);

  // Unrelated session switch (lcp = 0) or explicit reset() DOES clear lookup_proposer_.
  runner.restore_prompt_kv(/*restore_pos=*/0u, /*lcp=*/0u);
  ASSERT_EQ(runner.lookup_proposer().indexed_prompt_len(), uint64_t(0));
  ASSERT_EQ(runner.lookup_proposer().total_fed(), uint64_t(0));

  (void)runner.ingest_prompt(turn1.data(), turn1.size(), true);
  ASSERT_EQ(runner.lookup_proposer().indexed_prompt_len(), uint64_t(128));
  runner.reset();
  ASSERT_EQ(runner.lookup_proposer().indexed_prompt_len(), uint64_t(0));
  ASSERT_EQ(runner.lookup_proposer().total_fed(), uint64_t(0));
}

}  // namespace

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
