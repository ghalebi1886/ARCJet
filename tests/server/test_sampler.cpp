#include "sampler.h"
#include "test_harness.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <set>
#include <vector>

using arcjet::ErrorCode;
using arcjet::server::Sampler;
using arcjet::server::SamplingParams;

ARCJET_TEST(sampler_greedy_argmax_deterministic_and_tie_break) {
  Sampler s1(123);
  Sampler s2(999);

  SamplingParams params;
  params.temperature = 0.0f;

  std::vector<float> logits = {-2.0f, 3.5f, 1.0f, 3.5f, 0.0f};
  auto r1 = s1.sample(logits, params);
  auto r2 = s2.sample(logits, params);
  ASSERT_TRUE(r1.ok());
  ASSERT_TRUE(r2.ok());
  // Smallest index (1) wins tie on 3.5f
  ASSERT_EQ(r1.value(), uint32_t(1));
  ASSERT_EQ(r2.value(), uint32_t(1));
}

ARCJET_TEST(sampler_seeded_prng_reproducibility) {
  std::vector<float> logits = {1.0f, 1.2f, 1.4f, 1.6f, 1.8f, 2.0f};
  SamplingParams params;
  params.temperature = 1.0f;
  params.top_k = 20;
  params.top_p = 0.95f;

  Sampler a(42);
  Sampler b(42);
  for (int step = 0; step < 32; ++step) {
    auto ra = a.sample(logits, params);
    auto rb = b.sample(logits, params);
    ASSERT_TRUE(ra.ok());
    ASSERT_TRUE(rb.ok());
    ASSERT_EQ(ra.value(), rb.value());
  }
}

ARCJET_TEST(sampler_top_k_and_top_p_truncation) {
  // Token 3 has highest logit, token 1 second highest, others much lower
  std::vector<float> logits = {-100.0f, 5.0f, -100.0f, 5.1f, 0.0f, -100.0f};

  // top_k = 2 with temperature = 1.0, top_p = 1.0 must only ever emit {1, 3}
  SamplingParams topk_params;
  topk_params.temperature = 1.0f;
  topk_params.top_k = 2;
  topk_params.top_p = 1.0f;

  Sampler s(77);
  std::set<uint32_t> seen;
  for (int i = 0; i < 64; ++i) {
    auto r = s.sample(logits, topk_params);
    ASSERT_TRUE(r.ok());
    ASSERT_TRUE(r.value() == 1u || r.value() == 3u);
    seen.insert(r.value());
  }
  ASSERT_EQ(seen.size(), size_t(2));

  // top_p = 0.50 when top-1 has > 0.9 probability must only emit token 3
  std::vector<float> peaked = {0.0f, 1.0f, 0.0f, 10.0f};
  SamplingParams topp_params;
  topp_params.temperature = 1.0f;
  topp_params.top_k = 0;
  topp_params.top_p = 0.50f;
  for (int i = 0; i < 32; ++i) {
    auto r = s.sample(peaked, topp_params);
    ASSERT_TRUE(r.ok());
    ASSERT_EQ(r.value(), uint32_t(3));
  }
}

ARCJET_TEST(sampler_rejects_empty_and_handles_nans) {
  Sampler s(1);
  SamplingParams params;
  std::vector<float> empty;
  auto err = s.sample(empty, params);
  ASSERT_TRUE(!err.ok());
  ASSERT_EQ(static_cast<int>(err.error()), static_cast<int>(ErrorCode::INVALID_ARGUMENT));

  float nan_val = std::numeric_limits<float>::quiet_NaN();
  std::vector<float> with_nan = {nan_val, -5.0f, 2.0f};
  params.temperature = 0.0f;
  auto ok = s.sample(with_nan, params);
  ASSERT_TRUE(ok.ok());
  ASSERT_EQ(ok.value(), uint32_t(2));
}

ARCJET_TEST(sampler_candidates_exact_match_greedy_and_edges) {
  using arcjet::server::TokenCandidate;
  const float nan_v = std::numeric_limits<float>::quiet_NaN();
  const float ninf = -std::numeric_limits<float>::infinity();
  const float pinf = std::numeric_limits<float>::infinity();

  SamplingParams greedy{};
  greedy.temperature = 0.0f;

  // Tie-break with negative logits and NaNs
  std::vector<float> logits = {nan_v, -12.5f, -3.25f, -3.25f, ninf, -100.0f};
  std::vector<arcjet::server::TokenCandidate> cands;
  for (uint32_t i = 0; i < logits.size(); ++i) {
    cands.push_back({logits[i], i});
  }
  Sampler s_full(11), s_cand(11);
  auto r_full = s_full.sample(logits, greedy);
  auto r_cand = s_cand.sample_candidates(cands, greedy, /*already_sorted=*/false);
  ASSERT_TRUE(r_full.ok());
  ASSERT_TRUE(r_cand.ok());
  ASSERT_EQ(r_full.value(), uint32_t(2));
  ASSERT_EQ(r_cand.value(), r_full.value());

  // +Inf beats finite, smallest index wins tie on +Inf
  std::vector<float> inf_logits = {100.0f, pinf, 50.0f, pinf};
  std::vector<TokenCandidate> inf_cands = {{pinf, 1u}, {pinf, 3u}, {100.0f, 0u}, {50.0f, 2u}};
  auto ri_full = s_full.sample(inf_logits, greedy);
  auto ri_cand = s_cand.sample_candidates(inf_cands, greedy, /*already_sorted=*/true);
  ASSERT_TRUE(ri_full.ok());
  ASSERT_TRUE(ri_cand.ok());
  ASSERT_EQ(ri_full.value(), uint32_t(1));
  ASSERT_EQ(ri_cand.value(), uint32_t(1));

  // Empty candidate list rejected
  std::vector<TokenCandidate> empty_cands;
  auto re = s_cand.sample_candidates(empty_cands, greedy, false);
  ASSERT_TRUE(!re.ok());
}

ARCJET_TEST(sampler_candidates_exact_match_128_steps_fixed_seed) {
  using arcjet::server::TokenCandidate;
  constexpr uint32_t kVocab = 4096u;
  constexpr uint32_t kSteps = 128u;
  constexpr uint32_t kTopK = 40u;

  SamplingParams params{};
  params.temperature = 1.0f;
  params.top_k = kTopK;
  params.top_p = 0.95f;

  Sampler s_full(20261209ULL);
  Sampler s_cand(20261209ULL);
  std::mt19937 gen(777u);
  std::normal_distribution<float> nd(0.0f, 3.0f);

  std::vector<float> logits(kVocab);
  for (uint32_t step = 0; step < kSteps; ++step) {
    for (uint32_t i = 0; i < kVocab; ++i) {
      logits[i] = nd(gen);
    }
    // Inject deliberate ties, NaN, and -Inf
    logits[17] = 11.5f;
    logits[2049] = 11.5f;
    logits[3] = std::numeric_limits<float>::quiet_NaN();
    logits[99] = -std::numeric_limits<float>::infinity();

    auto r_full = s_full.sample(logits, params);
    ASSERT_TRUE(r_full.ok());

    // Build exact top-K candidates in descending (logit, -id) order (simulating GPU output)
    std::vector<TokenCandidate> all_valid;
    all_valid.reserve(kVocab);
    for (uint32_t i = 0; i < kVocab; ++i) {
      if (!std::isnan(logits[i]) && logits[i] > -std::numeric_limits<float>::infinity()) {
        all_valid.push_back({logits[i], i});
      }
    }
    std::partial_sort(all_valid.begin(), all_valid.begin() + kTopK, all_valid.end(),
                      [](const TokenCandidate& a, const TokenCandidate& b) {
                        if (a.logit != b.logit) return a.logit > b.logit;
                        return a.id < b.id;
                      });
    all_valid.resize(kTopK);

    auto r_cand = s_cand.sample_candidates(all_valid, params, /*already_sorted=*/true);
    ASSERT_TRUE(r_cand.ok());
    ASSERT_EQ(r_cand.value(), r_full.value());
  }
}

ARCJET_TEST(sampler_candidates_with_z_nucleus_exact_and_lossless_fallback) {
  using arcjet::server::TokenCandidate;
  constexpr uint32_t kVocab = 2048u;
  constexpr uint32_t kTopCap = 64u;

  SamplingParams params{};
  params.temperature = 1.0f;
  params.top_k = 0u;  // Unlimited top-k, pure nucleus top_p
  params.top_p = 0.95f;

  // Case 1: Peaked LLM-like logits -> top-64 easily covers > 99.9% mass; must match 128/128!
  Sampler s_full(98765ULL);
  Sampler s_cand(98765ULL);
  std::mt19937 gen(12345u);
  std::normal_distribution<float> bg(-6.0f, 1.0f);

  std::vector<float> logits(kVocab);
  for (uint32_t step = 0; step < 128u; ++step) {
    for (uint32_t i = 0; i < kVocab; ++i) logits[i] = bg(gen);
    for (uint32_t j = 0; j < 12u; ++j) {
      logits[(step * 17u + j * 131u) % kVocab] = 8.0f - 0.35f * static_cast<float>(j);
    }

    auto r_full = s_full.sample(logits, params);
    ASSERT_TRUE(r_full.ok());

    std::vector<TokenCandidate> sorted;
    sorted.reserve(kVocab);
    for (uint32_t i = 0; i < kVocab; ++i) sorted.push_back({logits[i], i});
    std::sort(sorted.begin(), sorted.end(), [](const TokenCandidate& a, const TokenCandidate& b) {
      if (a.logit != b.logit) return a.logit > b.logit;
      return a.id < b.id;
    });
    const float max_l = sorted[0].logit;
    double z_all = 0.0;
    for (const auto& c : sorted) {
      z_all += std::exp(static_cast<double>(c.logit - max_l));
    }
    sorted.resize(kTopCap);

    auto r_cand = s_cand.sample_candidates_with_z(sorted, params, z_all, 1e-4);
    ASSERT_TRUE(r_cand.ok());
    ASSERT_EQ(r_cand.value(), r_full.value());
  }

  // Case 2: Completely flat logits -> top-64 has only 64/2048 = 3.1% mass (< 0.95);
  // must return UNSUPPORTED WITHOUT advancing RNG so full fallback matches bit-exact!
  std::vector<float> flat(kVocab, 1.0f);
  std::vector<TokenCandidate> flat_top(kTopCap);
  for (uint32_t i = 0; i < kTopCap; ++i) flat_top[i] = {1.0f, i};

  auto r_fb = s_cand.sample_candidates_with_z(flat_top, params, static_cast<double>(kVocab), 1e-4);
  ASSERT_TRUE(!r_fb.ok());
  ASSERT_EQ(static_cast<int>(r_fb.error()), static_cast<int>(ErrorCode::UNSUPPORTED));

  auto r_full_flat = s_full.sample(flat, params);
  auto r_cand_fallback = s_cand.sample(flat, params);
  ASSERT_TRUE(r_full_flat.ok());
  ASSERT_TRUE(r_cand_fallback.ok());
  ASSERT_EQ(r_cand_fallback.value(), r_full_flat.value());

  // Case 3: top_p <= 0 with leading NaN or -Inf must reject with INVALID_ARGUMENT (CODING_STANDARDS §4.3)
  SamplingParams zero_topp{};
  zero_topp.temperature = 1.0f;
  zero_topp.top_k = 0u;
  zero_topp.top_p = 0.0f;

  std::vector<TokenCandidate> nan_lead = {{std::numeric_limits<float>::quiet_NaN(), 5u}, {1.0f, 1u}};
  auto r_nan = s_cand.sample_candidates_with_z(nan_lead, zero_topp, 1.0, 1e-4);
  ASSERT_TRUE(!r_nan.ok());
  ASSERT_EQ(static_cast<int>(r_nan.error()), static_cast<int>(ErrorCode::INVALID_ARGUMENT));

  std::vector<TokenCandidate> ninf_lead = {{-std::numeric_limits<float>::infinity(), 7u}};
  auto r_ninf = s_cand.sample_candidates_with_z(ninf_lead, zero_topp, 1.0, 1e-4);
  ASSERT_TRUE(!r_ninf.ok());
  ASSERT_EQ(static_cast<int>(r_ninf.error()), static_cast<int>(ErrorCode::INVALID_ARGUMENT));
}

ARCJET_TEST(t50_sampler_min_p_filtering_across_all_paths) {
  std::vector<float> logits = {10.0f, 9.0f, 8.3f, 7.0f, 1.0f};
  // exp(0)=1.0, exp(-1)=0.3679, exp(-1.7)=0.1827, exp(-3)=0.0498, exp(-9)=0.00012
  // With min_p = 0.25: threshold p >= 0.25 * p_max accepts only token 0 (1.0) and token 1 (0.3679).
  SamplingParams params;
  params.temperature = 1.0f;
  params.top_k = 0u;
  params.top_p = 1.0f;
  params.min_p = 0.25f;

  Sampler sampler_full(12345ULL);
  Sampler sampler_cand(12345ULL);
  std::vector<arcjet::server::TokenCandidate> cands;
  for (uint32_t i = 0; i < logits.size(); ++i) cands.push_back({logits[i], i});

  bool saw_tok0 = false;
  bool saw_tok1 = false;
  for (int i = 0; i < 200; ++i) {
    auto r1 = sampler_full.sample(logits, params);
    ASSERT_TRUE(r1.ok());
    ASSERT_TRUE(r1.value() <= 1u);
    if (r1.value() == 0u) saw_tok0 = true;
    if (r1.value() == 1u) saw_tok1 = true;

    auto r2 = sampler_cand.sample_candidates(cands, params);
    ASSERT_TRUE(r2.ok());
    ASSERT_EQ(r2.value(), r1.value());
  }
  ASSERT_TRUE(saw_tok0 && saw_tok1);

  // sample_candidates_with_z also honors min_p
  double z = 0.0;
  for (float x : logits) z += std::exp(static_cast<double>(x - 10.0f));
  Sampler s_z(777ULL);
  for (int i = 0; i < 64; ++i) {
    auto rz = s_z.sample_candidates_with_z(cands, params, z, 10.0);
    ASSERT_TRUE(rz.ok());
    ASSERT_TRUE(rz.value() <= 1u);
  }

  // min_p = 0.9999f keeps at least the top-1 token cleanly.
  params.min_p = 0.9999f;
  auto r_top = sampler_full.sample(logits, params);
  ASSERT_TRUE(r_top.ok());
  ASSERT_EQ(r_top.value(), uint32_t(0));
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
