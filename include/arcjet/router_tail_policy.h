#pragma once

#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace arcjet {

/// Sentinel expert ID written by token-local adaptive top-K tail pruning for dropped slots.
/// Downstream MoE union, SIMT, decode GEMV, and prefill sort/reduce kernels skip slots carrying
/// `kRouterDroppedExpertId` with zero OOB reads and zero `0 * NaN` poison propagation.
inline constexpr uint32_t kRouterDroppedExpertId = 0xFFFFFFFFu;

/// Maximum `top_k` supported by stack/SLM-resident token-local router tail pruning.
inline constexpr uint32_t kRouterTailMaxTopK = 32u;

/// Pure token-local norm-weighted adaptive top-K + orthogonal shrinkage configuration.
///
/// Guarantees exact batch invariance (`TV == 0.0` across `M = 1` decode, `M = 4` MTP verify,
/// `B = 4..9` multi-agent, and `T = 16+` prefill) because pruning and shrinkage depend strictly on
/// each token's own top-K weights `r_0..r_{k-1}` and static per-expert output norms `expert_nu`.
struct RouterTailConfig {
  const float* expert_nu = nullptr;  ///< Optional [num_experts] FP32 norms (`nullptr` => `nu_e = 1`)
  float rho_out = 0.0f;              ///< Pairwise expert output correlation in `[0, 1)` (`0` => `alpha* = 1`)
  float eps2_tail = 0.0f;            ///< Max dropped norm-weighted tail energy share in `[0, 1)` (`<= 0` => OFF)

  constexpr bool enabled() const noexcept { return eps2_tail > 0.0f; }
};

/// Diagnostic summary returned by host `router_tail_apply_token`.
struct RouterTailStats {
  uint32_t k_kept = 0u;
  float alpha_star = 1.0f;
  float tail_energy_frac = 0.0f;
};

namespace detail {

inline bool router_tail_eq_icase(const char* a, const char* b) noexcept {
  while (*a != '\0' && *b != '\0') {
    if (std::tolower(static_cast<unsigned char>(*a)) !=
        std::tolower(static_cast<unsigned char>(*b))) {
      return false;
    }
    ++a;
    ++b;
  }
  return *a == '\0' && *b == '\0';
}

inline bool router_tail_parse_unit_open_f32(const char* raw, float* out_val, bool* out_explicit_off) noexcept {
  *out_val = 0.0f;
  *out_explicit_off = false;
  if (raw == nullptr) {
    *out_explicit_off = true;
    return true;
  }
  const char* p = raw;
  while (*p != '\0' && std::isspace(static_cast<unsigned char>(*p))) ++p;
  if (*p == '\0') {
    *out_explicit_off = true;
    return true;
  }
  // Check explicit off tokens (after trimming trailing whitespace).
  char trimmed[32] = {};
  size_t n = 0;
  for (const char* q = p; *q != '\0' && n + 1u < sizeof(trimmed); ++q) {
    trimmed[n++] = *q;
  }
  while (n > 0u && std::isspace(static_cast<unsigned char>(trimmed[n - 1u]))) {
    trimmed[--n] = '\0';
  }
  if (router_tail_eq_icase(trimmed, "off") || router_tail_eq_icase(trimmed, "false")) {
    *out_explicit_off = true;
    return true;
  }

  char* end = nullptr;
  const float v = std::strtof(p, &end);
  if (end == p) return false;
  while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end))) ++end;
  if (*end != '\0' || !std::isfinite(v)) return false;
  if (v == 0.0f) {
    *out_explicit_off = true;
    return true;
  }
  if (v > 0.0f && v < 1.0f) {
    *out_val = v;
    return true;
  }
  return false;
}

}  // namespace detail

/// Parse `ARCJET_MOE_TAIL_ENERGY_TAU` (`0.0` default = 0-ULP bit-identical OFF; valid active range
/// `(0.0, 1.0)`, e.g. `0.003` or `0.01`). Any invalid, negative, NaN/Inf, or `>= 1.0` string falls
/// back safely to `0.0f`.
inline float parse_router_tail_tau_env(const char* env_value) noexcept {
  float v = 0.0f;
  bool explicit_off = false;
  if (detail::router_tail_parse_unit_open_f32(env_value, &v, &explicit_off)) {
    return explicit_off ? 0.0f : v;
  }
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr,
                 "[arcjet] warning: invalid ARCJET_MOE_TAIL_ENERGY_TAU='%s' "
                 "(expected 0 or float in (0, 1)); defaulting to 0.0 (disabled)\n",
                 env_value ? env_value : "");
  }
  return 0.0f;
}

inline float router_tail_tau_from_env() noexcept {
  return parse_router_tail_tau_env(std::getenv("ARCJET_MOE_TAIL_ENERGY_TAU"));
}

/// Parse optional `ARCJET_MOE_TAIL_RHO_OUT` (`0.0` default => `alpha* == 1.0f`; valid `(0.0, 1.0)`).
inline float parse_router_tail_rho_env(const char* env_value) noexcept {
  float v = 0.0f;
  bool explicit_off = false;
  if (detail::router_tail_parse_unit_open_f32(env_value, &v, &explicit_off)) {
    return explicit_off ? 0.0f : v;
  }
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr,
                 "[arcjet] warning: invalid ARCJET_MOE_TAIL_RHO_OUT='%s' "
                 "(expected 0 or float in (0, 1)); defaulting to 0.0\n",
                 env_value ? env_value : "");
  }
  return 0.0f;
}

inline float router_tail_rho_from_env() noexcept {
  return parse_router_tail_rho_env(std::getenv("ARCJET_MOE_TAIL_RHO_OUT"));
}

/// Build `RouterTailConfig` from process environment (`ARCJET_MOE_TAIL_ENERGY_TAU`,
/// `ARCJET_MOE_TAIL_RHO_OUT`) and optional per-expert norm table `expert_nu`.
inline RouterTailConfig router_tail_config_from_env(const float* expert_nu = nullptr) noexcept {
  RouterTailConfig cfg{};
  cfg.expert_nu = expert_nu;
  cfg.rho_out = router_tail_rho_from_env();
  cfg.eps2_tail = router_tail_tau_from_env();
  return cfg;
}

/// Optimal orthogonal shrinkage factor `alpha* = 1 + C / A` minimizing `E[||y - alpha * y_K||_2^2]`
/// for kept norm-weighted sums `(s1_kept, s2_kept)`, dropped norm-weighted sum `s1_tail`, and
/// pairwise expert output correlation `rho_out`. Returns exact `1.0f` when `rho_out <= 0.0f` or
/// `s1_tail <= 0.0f`.
inline float router_tail_alpha_star(float s1_kept,
                                    float s2_kept,
                                    float s1_tail,
                                    float rho_out) noexcept {
  if (!(rho_out > 0.0f) || !(s1_tail > 0.0f)) return 1.0f;
  const float rho = (rho_out < 0.999999f) ? rho_out : 0.999999f;
  const float denom = (1.0f - rho) * s2_kept + rho * (s1_kept * s1_kept);
  if (!(denom > 1.0e-30f)) return 1.0f;
  return 1.0f + (rho * s1_kept * s1_tail) / denom;
}

/// Apply token-local norm-weighted adaptive top-K tail pruning + `alpha*` shrinkage in-place on a
/// single token's `top_k` (`<= 32`) softmax-normalized `(expert_ids, expert_weights)` arrays.
///
/// Matches the OpenCL `apply_router_tail_policy_inplace` helper in `hc_and_norm.cl` and
/// `xe_mtp_ops.cl` 0-ULP bit-for-bit:
///   - When `cfg.eps2_tail <= 0.0f` or `top_k <= 1u`, leaves `ids` and `wts` untouched (`0` ULP).
///   - Always retains at least 1 expert (`k_kept >= 1`).
///   - Dropped slots receive `ids[s] = 0xFFFFFFFFu` and `wts[s] = 0.0f`; kept slots are scaled by
///     `alpha*` (exact `1.0f` pass-through when `rho_out <= 0.0f` or `k_kept == top_k`).
inline RouterTailStats router_tail_apply_token(uint32_t* ids,
                                               float* wts,
                                               uint32_t top_k,
                                               uint32_t num_experts,
                                               const RouterTailConfig& cfg) noexcept {
  RouterTailStats st{};
  st.k_kept = top_k;
  st.alpha_star = 1.0f;
  st.tail_energy_frac = 0.0f;
  if (ids == nullptr || wts == nullptr || !(cfg.eps2_tail > 0.0f) || top_k <= 1u ||
      top_k > kRouterTailMaxTopK) {
    return st;
  }

  float a[kRouterTailMaxTopK];
  uint32_t ord[kRouterTailMaxTopK];
  for (uint32_t s = 0u; s < top_k; ++s) {
    const uint32_t e = ids[s];
    const float nu =
        (cfg.expert_nu != nullptr && e < num_experts) ? std::fmax(cfg.expert_nu[e], 0.0f) : 1.0f;
    a[s] = wts[s] * nu;
    ord[s] = s;
  }

  if (cfg.expert_nu != nullptr) {
    for (uint32_t i = 1u; i < top_k; ++i) {
      const uint32_t cur = ord[i];
      const float ca = a[cur];
      uint32_t j = i;
      while (j > 0u && a[ord[j - 1u]] < ca) {
        ord[j] = ord[j - 1u];
        --j;
      }
      ord[j] = cur;
    }
  }

  float e_tot = 0.0f;
  for (uint32_t j = 0u; j < top_k; ++j) {
    const float aj = a[ord[j]];
    e_tot = std::fma(aj, aj, e_tot);
  }
  if (!(e_tot > 0.0f)) return st;

  const float budget = cfg.eps2_tail * e_tot;
  float tail_e = 0.0f;
  uint32_t k_keep = top_k;
  for (uint32_t step = 0u; step + 1u < top_k; ++step) {
    const uint32_t j = top_k - 1u - step;
    const float aj = a[ord[j]];
    const float next_tail = std::fma(aj, aj, tail_e);
    if (next_tail <= budget) {
      tail_e = next_tail;
      k_keep = j;
    } else {
      break;
    }
  }

  st.k_kept = k_keep;
  st.tail_energy_frac = tail_e / e_tot;
  if (k_keep >= top_k) return st;

  float alpha = 1.0f;
  if (cfg.rho_out > 0.0f) {
    float s1k = 0.0f;
    float s2k = 0.0f;
    for (uint32_t j = 0u; j < k_keep; ++j) {
      const float aj = a[ord[j]];
      s1k += aj;
      s2k = std::fma(aj, aj, s2k);
    }
    float s1t = 0.0f;
    for (uint32_t j = k_keep; j < top_k; ++j) {
      s1t += a[ord[j]];
    }
    alpha = router_tail_alpha_star(s1k, s2k, s1t, cfg.rho_out);
  }
  st.alpha_star = alpha;

  if (alpha != 1.0f) {
    for (uint32_t j = 0u; j < k_keep; ++j) {
      wts[ord[j]] *= alpha;
    }
  }
  for (uint32_t j = k_keep; j < top_k; ++j) {
    const uint32_t s = ord[j];
    ids[s] = kRouterDroppedExpertId;
    wts[s] = 0.0f;
  }
  return st;
}

}  // namespace arcjet
