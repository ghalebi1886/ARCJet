#include "sampler.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace arcjet::server {
namespace {

struct Candidate {
  float val;
  uint32_t id;
};

bool candidate_better(const Candidate& a, const Candidate& b) noexcept {
  if (a.val != b.val) return a.val > b.val;
  return a.id < b.id;
}

Result<uint32_t> sample_sorted_candidates_impl(std::vector<Candidate>& cands,
                                               const SamplingParams& params,
                                               std::mt19937_64& rng) {
  if (cands.empty()) {
    return Result<uint32_t>::Err(ErrorCode::INVALID_ARGUMENT,
                                 "No finite candidate logits available");
  }

  if (params.min_p < 0.0f || params.min_p > 1.0f || std::isnan(params.min_p)) {
    return Result<uint32_t>::Err(ErrorCode::INVALID_ARGUMENT,
                                 "min_p must be within [0.0, 1.0]");
  }

  const float inv_temp = 1.0f / params.temperature;
  const float max_logit = cands[0].val;
  double prob_sum = 0.0;
  for (auto& c : cands) {
    const double p = std::exp(static_cast<double>((c.val - max_logit) * inv_temp));
    c.val = static_cast<float>(p);
    prob_sum += p;
  }
  if (prob_sum <= 0.0 || !std::isfinite(prob_sum)) {
    return Result<uint32_t>::Ok(cands[0].id);
  }

  // Apply min_p relative-probability cutoff before nucleus (retaining at least top-1).
  size_t active = cands.size();
  if (params.min_p > 0.0f) {
    const double threshold = static_cast<double>(params.min_p) * static_cast<double>(cands[0].val);
    size_t kept = 1;
    double kept_sum = static_cast<double>(cands[0].val);
    while (kept < cands.size() && static_cast<double>(cands[kept].val) >= threshold) {
      kept_sum += static_cast<double>(cands[kept].val);
      ++kept;
    }
    active = kept;
    prob_sum = kept_sum;
  }

  // Apply top_p (nucleus) cutoff while always retaining at least top-1
  if (params.top_p > 0.0f && params.top_p < 1.0f) {
    double cum = 0.0;
    size_t nuc_active = 0;
    for (size_t i = 0; i < active; ++i) {
      cum += static_cast<double>(cands[i].val) / prob_sum;
      nuc_active = i + 1;
      if (cum >= static_cast<double>(params.top_p)) {
        break;
      }
    }
    active = nuc_active;
  } else if (params.top_p <= 0.0f) {
    return Result<uint32_t>::Ok(cands[0].id);
  }

  double active_sum = 0.0;
  for (size_t i = 0; i < active; ++i) {
    active_sum += static_cast<double>(cands[i].val);
  }
  std::uniform_real_distribution<double> dist(0.0, active_sum);
  const double r = dist(rng);
  double running = 0.0;
  for (size_t i = 0; i < active; ++i) {
    running += static_cast<double>(cands[i].val);
    if (r <= running) {
      return Result<uint32_t>::Ok(cands[i].id);
    }
  }
  return Result<uint32_t>::Ok(cands[active - 1].id);
}

}  // namespace

Result<uint32_t> Sampler::sample(std::span<const float> logits, const SamplingParams& params) {
  if (logits.empty()) {
    return Result<uint32_t>::Err(ErrorCode::INVALID_ARGUMENT,
                                 "Cannot sample from empty logits");
  }

  // Greedy deterministic argmax (smallest index wins ties).
  if (params.temperature <= 0.0f) {
    uint32_t best_id = 0;
    float best_val = -std::numeric_limits<float>::infinity();
    bool found_finite = false;
    for (size_t i = 0; i < logits.size(); ++i) {
      const float v = logits[i];
      if (std::isnan(v)) continue;
      if (!found_finite || v > best_val) {
        best_val = v;
        best_id = static_cast<uint32_t>(i);
        found_finite = true;
      }
    }
    if (!found_finite) {
      return Result<uint32_t>::Err(ErrorCode::INVALID_ARGUMENT, "All logits are NaN");
    }
    return Result<uint32_t>::Ok(best_id);
  }

  std::vector<Candidate> cands;
  cands.reserve(logits.size());
  for (size_t i = 0; i < logits.size(); ++i) {
    const float v = logits[i];
    if (!std::isnan(v) && v > -std::numeric_limits<float>::infinity()) {
      cands.push_back({v, static_cast<uint32_t>(i)});
    }
  }
  if (cands.empty()) {
    return Result<uint32_t>::Err(ErrorCode::INVALID_ARGUMENT,
                                 "No finite candidate logits available");
  }

  // Apply top_k truncation (or sort all if top_p < 1.0 needs descending order anyway)
  if (params.top_k > 0 && params.top_k < cands.size()) {
    std::partial_sort(cands.begin(), cands.begin() + static_cast<ptrdiff_t>(params.top_k),
                      cands.end(), candidate_better);
    cands.resize(params.top_k);
  } else {
    std::sort(cands.begin(), cands.end(), candidate_better);
  }

  return sample_sorted_candidates_impl(cands, params, rng_);
}

Result<uint32_t> Sampler::sample_candidates(std::span<const TokenCandidate> candidates,
                                            const SamplingParams& params,
                                            bool already_sorted) {
  if (candidates.empty()) {
    return Result<uint32_t>::Err(ErrorCode::INVALID_ARGUMENT,
                                 "Cannot sample from empty candidates");
  }

  if (params.temperature <= 0.0f) {
    if (already_sorted) {
      if (std::isnan(candidates[0].logit)) {
        return Result<uint32_t>::Err(ErrorCode::INVALID_ARGUMENT, "All logits are NaN");
      }
      return Result<uint32_t>::Ok(candidates[0].id);
    }
    uint32_t best_id = 0;
    float best_val = -std::numeric_limits<float>::infinity();
    bool found = false;
    for (const auto& c : candidates) {
      if (std::isnan(c.logit)) continue;
      if (!found || c.logit > best_val || (c.logit == best_val && c.id < best_id)) {
        best_val = c.logit;
        best_id = c.id;
        found = true;
      }
    }
    if (!found) {
      return Result<uint32_t>::Err(ErrorCode::INVALID_ARGUMENT, "All logits are NaN");
    }
    return Result<uint32_t>::Ok(best_id);
  }

  std::vector<Candidate> cands;
  cands.reserve(candidates.size());
  if (already_sorted) {
    const size_t lim =
        (params.top_k > 0 && params.top_k < candidates.size()) ? params.top_k : candidates.size();
    for (size_t i = 0; i < lim; ++i) {
      const float v = candidates[i].logit;
      if (!std::isnan(v) && v > -std::numeric_limits<float>::infinity()) {
        cands.push_back({v, candidates[i].id});
      }
    }
  } else {
    for (const auto& c : candidates) {
      if (!std::isnan(c.logit) && c.logit > -std::numeric_limits<float>::infinity()) {
        cands.push_back({c.logit, c.id});
      }
    }
    if (cands.empty()) {
      return Result<uint32_t>::Err(ErrorCode::INVALID_ARGUMENT,
                                   "No finite candidate logits available");
    }
    if (params.top_k > 0 && params.top_k < cands.size()) {
      std::partial_sort(cands.begin(), cands.begin() + static_cast<ptrdiff_t>(params.top_k),
                        cands.end(), candidate_better);
      cands.resize(params.top_k);
    } else {
      std::sort(cands.begin(), cands.end(), candidate_better);
    }
  }

  return sample_sorted_candidates_impl(cands, params, rng_);
}

Result<uint32_t> Sampler::sample_candidates_with_z(
    std::span<const TokenCandidate> sorted_candidates,
    const SamplingParams& params,
    double z_total_est,
    double z_rel_tol) {
  if (sorted_candidates.empty()) {
    return Result<uint32_t>::Err(ErrorCode::INVALID_ARGUMENT,
                                 "Cannot sample from empty candidates");
  }
  if (params.temperature <= 0.0f) {
    return sample_candidates(sorted_candidates, params, /*already_sorted=*/true);
  }
  const float max_logit = sorted_candidates[0].logit;
  if (std::isnan(max_logit) || max_logit <= -std::numeric_limits<float>::infinity()) {
    return Result<uint32_t>::Err(ErrorCode::INVALID_ARGUMENT,
                                 "No finite candidate logits available");
  }
  if (params.min_p < 0.0f || params.min_p > 1.0f || std::isnan(params.min_p)) {
    return Result<uint32_t>::Err(ErrorCode::INVALID_ARGUMENT,
                                 "min_p must be within [0.0, 1.0]");
  }
  if (params.top_p <= 0.0f) {
    return Result<uint32_t>::Ok(sorted_candidates[0].id);
  }
  if (params.top_p >= 1.0f && params.min_p <= 0.0f) {
    return Result<uint32_t>::Err(ErrorCode::UNSUPPORTED,
                                 "top_p >= 1.0 without top_k requires full vocabulary");
  }

  const float inv_temp = 1.0f / params.temperature;

  std::vector<Candidate> cands;
  cands.reserve(sorted_candidates.size());
  double z_prefix = 0.0;
  for (const auto& sc : sorted_candidates) {
    if (std::isnan(sc.logit) || sc.logit <= -std::numeric_limits<float>::infinity()) continue;
    const double p = std::exp(static_cast<double>((sc.logit - max_logit) * inv_temp));
    cands.push_back({static_cast<float>(p), sc.id});
    z_prefix += p;
  }
  if (cands.empty()) {
    return Result<uint32_t>::Err(ErrorCode::INVALID_ARGUMENT,
                                 "No finite candidate logits available");
  }
  if (z_prefix <= 0.0 || !std::isfinite(z_prefix)) {
    return Result<uint32_t>::Ok(cands[0].id);
  }

  // If min_p trims inside the sorted prefix (last element < min_p * p_max), all surviving
  // candidates are provably contained inside `cands`, so sampling needs no external Z bound.
  if (params.min_p > 0.0f) {
    const double threshold = static_cast<double>(params.min_p) * static_cast<double>(cands[0].val);
    if (static_cast<double>(cands.back().val) < threshold) {
      size_t kept = 1;
      double kept_sum = static_cast<double>(cands[0].val);
      while (kept < cands.size() && static_cast<double>(cands[kept].val) >= threshold) {
        kept_sum += static_cast<double>(cands[kept].val);
        ++kept;
      }
      size_t active = kept;
      if (params.top_p > 0.0f && params.top_p < 1.0f) {
        double cum = 0.0;
        active = 0;
        for (size_t i = 0; i < kept; ++i) {
          cum += static_cast<double>(cands[i].val) / kept_sum;
          active = i + 1;
          if (cum >= static_cast<double>(params.top_p)) break;
        }
      }
      double active_sum = 0.0;
      for (size_t i = 0; i < active; ++i) active_sum += static_cast<double>(cands[i].val);
      std::uniform_real_distribution<double> dist(0.0, active_sum);
      const double r = dist(rng_);
      double running = 0.0;
      for (size_t i = 0; i < active; ++i) {
        running += static_cast<double>(cands[i].val);
        if (r <= running) return Result<uint32_t>::Ok(cands[i].id);
      }
      return Result<uint32_t>::Ok(cands[active - 1].id);
    }
    if (params.top_p >= 1.0f) {
      return Result<uint32_t>::Err(ErrorCode::UNSUPPORTED,
                                   "min_p threshold did not terminate within candidate prefix");
    }
  }
  if (!std::isfinite(z_total_est) || z_total_est <= 0.0) {
    return Result<uint32_t>::Err(ErrorCode::UNSUPPORTED, "Invalid partition function estimate");
  }

  const double tol = (z_rel_tol >= 0.0 && z_rel_tol < 0.5) ? z_rel_tol : 1e-4;
  const double z_lo = std::max(z_prefix, z_total_est * (1.0 - tol));
  const double z_hi = std::max(z_prefix, z_total_est * (1.0 + tol));

  auto find_active = [&](double denom) -> size_t {
    double cum = 0.0;
    for (size_t i = 0; i < cands.size(); ++i) {
      cum += static_cast<double>(cands[i].val) / denom;
      if (cum >= static_cast<double>(params.top_p)) {
        return i + 1;
      }
    }
    return cands.size() + 1;  // Not reached within candidate prefix
  };

  const size_t active_lo = find_active(z_lo);
  const size_t active_hi = find_active(z_hi);
  if (active_lo > cands.size() || active_hi > cands.size() || active_lo != active_hi) {
    // Do NOT advance rng_ — caller falls back losslessly to full logits.
    return Result<uint32_t>::Err(ErrorCode::UNSUPPORTED,
                                 "top_p nucleus cutoff not provably covered by top-K prefix");
  }

  const size_t active = active_lo;
  double active_sum = 0.0;
  for (size_t i = 0; i < active; ++i) {
    active_sum += static_cast<double>(cands[i].val);
  }
  std::uniform_real_distribution<double> dist(0.0, active_sum);
  const double r = dist(rng_);
  double running = 0.0;
  for (size_t i = 0; i < active; ++i) {
    running += static_cast<double>(cands[i].val);
    if (r <= running) {
      return Result<uint32_t>::Ok(cands[i].id);
    }
  }
  return Result<uint32_t>::Ok(cands[active - 1].id);
}

}  // namespace arcjet::server
