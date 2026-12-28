#pragma once

#include <cstdint>
#include <random>
#include <span>

#include "arcjet/types.h"

namespace arcjet::server {

/// Sampling parameters matching Qwen4 `generation_config.json` defaults.
struct SamplingParams {
  float temperature = 1.0f;
  float top_p = 0.95f;
  uint32_t top_k = 20;
  float min_p = 0.0f;
};

/// Pre-selected `(logit, id)` candidate produced on-device for exact host sampling.
struct TokenCandidate {
  float logit = 0.0f;
  uint32_t id = 0;
};

/// Seeded token sampler supporting exact greedy argmax (`temperature == 0`),
/// top-k truncation, and nucleus (`top_p`) sampling.
class Sampler {
 public:
  explicit Sampler(uint64_t seed = 0) : rng_(seed) {}

  void reseed(uint64_t seed) { rng_.seed(seed); }

  Result<uint32_t> sample(std::span<const float> logits, const SamplingParams& params);

  /// Sample directly from a candidate list (e.g., GPU-selected top-K candidates), matching
  /// `sample(full_logits, params)` bit-for-bit for the same seed when the candidate list contains
  /// the exact top-K valid logits.
  Result<uint32_t> sample_candidates(std::span<const TokenCandidate> candidates,
                                     const SamplingParams& params,
                                     bool already_sorted = false);

  /// Lossless nucleus (`top_p`) sampling from a sorted top-K candidate prefix using an on-device
  /// full-vocabulary partition function estimate `z_total_est` with relative tolerance `z_rel_tol`.
  /// Returns `Ok(token_id)` ONLY if the nucleus cutoff is provably invariant across
  /// `[z_total_est * (1 - z_rel_tol), z_total_est * (1 + z_rel_tol)]` and contained within
  /// `sorted_candidates`. Otherwise returns `ErrorCode::UNSUPPORTED` WITHOUT advancing the RNG
  /// so the caller can fall back losslessly to full logits.
  Result<uint32_t> sample_candidates_with_z(std::span<const TokenCandidate> sorted_candidates,
                                            const SamplingParams& params,
                                            double z_total_est,
                                            double z_rel_tol = 1e-4);

 private:
  std::mt19937_64 rng_;
};

}  // namespace arcjet::server
