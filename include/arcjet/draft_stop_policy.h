#pragma once
// ARCJet v3.0 Exact TV == 0.0 Draft-Confidence Stop & Row-Less Leaf Policy
//
// Pure header-only C++20 deep module: zero GPU/Level-Zero headers, zero heap allocations,
// `noexcept` everywhere, `-Wall -Wextra -Wpedantic -Werror` clean.
//
// MATHEMATICAL GUARANTEE (Prompt 3 Theorem 2 / Exact Speculative Truncation):
//   Let x_0, ..., x_{K-1} be sequentially drafted tokens from q_j(. | x_{<j}).
//   A truncation rule preserves exact target distribution (Total Variation TV == 0.0 at EVERY
//   temperature T >= 0) if and only if, conditioned on the verified chain continuing to position
//   k, the conditional law of x_k equals q_k(. | x_{<k}).
//
//   This module enforces that invariant BY CONSTRUCTION across two exact modes:
//     1. Pre-sample stop (`use_drawn_qx == false`):
//        Reads ONLY pre-sample `max_q[j] = max_c q_j(c | x_{<j})` (independent of x_j).
//        Stopping at first failing depth j emits:
//          verify_tokens = j, verify_rows = j + 1, emit_bonus_at_leaf = true.
//     2. Post-sample row-less leaf (`use_drawn_qx == true`, default):
//        At T > 0 (`sampled == true`), reads `drawn_qx[j] = q_j(x_j | x_{<j})` (and `max_q[j]`).
//        When depth j fails, token x_j is KEPT as a row-less leaf (verified on row j, NO row
//        executed for x_j itself, NO bonus token emitted if all j+1 tokens accept):
//          verify_tokens = j + 1, verify_rows = j + 1, emit_bonus_at_leaf = false.
//        Whether token x_k enters the verified chain depends ONLY on depths < k (x_0..x_{k-1}),
//        never on x_k -> literal TV == 0.0 with identical verify row count `j + 1`!
//        At T == 0 (`sampled == false`), nothing leaks; dropping failing token j emits:
//          verify_tokens = j, verify_rows = j + 1, emit_bonus_at_leaf = true.

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace arcjet {

inline constexpr uint32_t kDraftStopMaxDepth = 12u;

/// Configuration for calibrated draft-confidence pre-verify truncation (`truncOnly`).
/// Default thresholds match Prompt 3 / `audit_p3.md` for Qwen4-35B-A3B updated `blk.40`
/// on Arc Pro 140T `V(M)` (including the `M = 4 -> 5` latency jump at depth 4).
struct DraftStopConfig {
  bool enabled = true;
  /// When true (default), sampled mode (`T > 0`) scores the realized drawn token probability
  /// `drawn_qx[j]` and emits an exact `TV == 0.0` row-less leaf (`emit_bonus_at_leaf = false`)
  /// on stop. When false, stops strictly on pre-sample `max_q[j]` and keeps the bonus row.
  bool use_drawn_qx = true;
  /// Calibrated logistic acceptance model (matching `arcjet_exit_diag.py::stop_rule`):
  ///   - Pre-sample or greedy:
  ///       z(d) = slope_logit_maxq * logit(max_q[d]) + bias[d]
  ///   - Post-sample row-less leaf (`use_drawn_qx && sampled`):
  ///       if slope_log_qx != 0:
  ///         z(d) = slope_logit_maxq * logit(max_q[d]) + slope_log_qx * ln(drawn_qx[d]) + bias[d]
  ///       else (uncalibrated prior before NAS fit):
  ///         z(d) = slope_logit_maxq * logit(drawn_qx[d]) + bias[d]
  ///   conf(d) = sigmoid(clamp(z(d), -30, 30)).
  float slope_logit_maxq = 1.0f;
  float slope_log_qx = 0.0f;
  std::array<float, kDraftStopMaxDepth> bias = {};
  std::array<float, kDraftStopMaxDepth> theta = {
      0.38f, 0.38f, 0.38f, 0.58f, 0.48f, 0.48f,
      0.41f, 0.19f, 0.19f, 0.19f, 0.19f, 0.19f};

  static constexpr DraftStopConfig blk40_default() noexcept { return DraftStopConfig{}; }

  static constexpr DraftStopConfig disabled() noexcept {
    DraftStopConfig cfg{};
    cfg.enabled = false;
    return cfg;
  }
};

/// Result of pre-verify draft confidence evaluation for a K-token neural draft chain.
struct DraftStopDecision {
  /// Number of draft tokens to pass to verification (`0 <= verify_tokens <= K`).
  uint32_t verify_tokens = 0u;
  /// Number of target verify rows to execute (`1 <= verify_rows <= K + 1`):
  ///   - `verify_tokens + 1` when `emit_bonus_at_leaf == true` (standard verify + bonus row)
  ///   - `verify_tokens`     when `emit_bonus_at_leaf == false` (exact `TV == 0.0` row-less leaf!)
  uint32_t verify_rows = 1u;
  /// Whether verification emits a bonus token from row `verify_tokens` if all `verify_tokens`
  /// drafts accept. Always `false` on a sampled post-sample stop; always `true` otherwise.
  bool emit_bonus_at_leaf = true;
  /// True iff fewer verify rows than `K + 1` will be executed (`verify_rows < K + 1`).
  bool truncated = false;
  /// 0 when not truncated; otherwise 1-indexed depth `J in [1..K]` of the first failing token.
  uint32_t stop_depth = 0u;
};

namespace detail {

inline bool ascii_iequals(const char* a, const char* b) noexcept {
  if (a == nullptr || b == nullptr) return false;
  while (*a != '\0' && *b != '\0') {
    const unsigned char ca = static_cast<unsigned char>(*a++);
    const unsigned char cb = static_cast<unsigned char>(*b++);
    if (std::tolower(ca) != std::tolower(cb)) return false;
  }
  return *a == '\0' && *b == '\0';
}

inline float sanitize_unit_prob(float p) noexcept {
  if (!std::isfinite(p)) return 0.0f;
  return std::clamp(p, 0.0f, 1.0f);
}

inline float safe_logit_f32(float p) noexcept {
  constexpr float kEps = 1e-6f;
  const float pc = std::clamp(sanitize_unit_prob(p), kEps, 1.0f - kEps);
  return std::log(pc / (1.0f - pc));
}

inline float safe_log_f32(float p) noexcept {
  constexpr float kEps = 1e-6f;
  const float pc = std::clamp(sanitize_unit_prob(p), kEps, 1.0f);
  return std::log(pc);
}

inline float safe_sigmoid_f32(float z) noexcept {
  if (!std::isfinite(z)) return 0.0f;
  const float zc = std::clamp(z, -30.0f, 30.0f);
  return 1.0f / (1.0f + std::exp(-zc));
}

inline bool parse_csv_floats(const char* str,
                             float* out_vals,
                             uint32_t max_vals,
                             uint32_t* out_count,
                             bool require_non_negative) noexcept {
  *out_count = 0u;
  if (str == nullptr || str[0] == '\0') return true;
  const char* p = str;
  uint32_t count = 0u;
  for (;;) {
    while (*p == ' ' || *p == '\t') ++p;
    if (*p == '\0' || *p == ',') return false;  // reject empty/leading/trailing/consecutive commas
    if (count >= max_vals) return false;
    char* end = nullptr;
    const float val = std::strtof(p, &end);
    if (end == p || !std::isfinite(val)) return false;
    if (require_non_negative && val < 0.0f) return false;
    out_vals[count++] = val;
    p = end;
    while (*p == ' ' || *p == '\t') ++p;
    if (*p == '\0') break;
    if (*p != ',') return false;  // reject trailing junk (e.g. "0.38x")
    ++p;
  }
  *out_count = count;
  return count > 0u;
}

}  // namespace detail

/// Parse status for `apply_draft_stop_env`, letting callers emit diagnostic warnings when an
/// environment override was malformed (malformed fields leave `cfg` atomically unchanged).
struct DraftStopEnvStatus {
  bool enabled_valid = true;
  bool mode_valid = true;
  bool theta_valid = true;
  bool logit_valid = true;

  constexpr bool all_valid() const noexcept {
    return enabled_valid && mode_valid && theta_valid && logit_valid;
  }
};

/// Parse `ARCJET_DRAFT_CONF_STOP` (`1/true/yes/on` -> true, `0/false/no/off` -> false,
/// `nullptr`/empty -> `default_val`, unrecognized -> `default_val` with `*out_valid = false`).
inline bool parse_draft_conf_stop_env(const char* env_value,
                                      bool default_val = true,
                                      bool* out_valid = nullptr) noexcept {
  if (out_valid != nullptr) *out_valid = true;
  if (env_value == nullptr || env_value[0] == '\0') return default_val;
  if (detail::ascii_iequals(env_value, "1") || detail::ascii_iequals(env_value, "true") ||
      detail::ascii_iequals(env_value, "yes") || detail::ascii_iequals(env_value, "on")) {
    return true;
  }
  if (detail::ascii_iequals(env_value, "0") || detail::ascii_iequals(env_value, "false") ||
      detail::ascii_iequals(env_value, "no") || detail::ascii_iequals(env_value, "off")) {
    return false;
  }
  if (out_valid != nullptr) *out_valid = false;
  return default_val;
}

/// Apply optional runtime environment overrides onto `cfg` without heap allocation:
///   - `ARCJET_DRAFT_CONF_STOP`: boolean (`1/true/yes/on`, `0/false/no/off`)
///   - `ARCJET_DRAFT_CONF_STOP_MODE`: `"rowless"` (`row_less`/`leaf`) or `"presample"` (`pre_sample`/`maxq`)
///   - `ARCJET_DRAFT_CONF_STOP_THETA`: strict CSV of 1..12 finite non-negative floats
///   - `ARCJET_DRAFT_CONF_STOP_LOGIT`: strict CSV of finite logistic calibration floats:
///       * 2 values `"slope,bias"`: sets `slope_logit_maxq=slope`, `slope_log_qx=0`, `bias[]=bias`
///       * 3 values `"slope_maxq,slope_qx,bias"`: sets both slopes and broadcasts `bias`
///       * 4..14 values `"slope_maxq,slope_qx,b0,b1,..."`: sets both slopes and per-depth biases
/// Malformed values (trailing junk, consecutive/leading/trailing commas, NaN/Inf) are rejected
/// atomically without partially mutating `cfg`, and reported in the returned `DraftStopEnvStatus`.
inline DraftStopEnvStatus apply_draft_stop_env(DraftStopConfig& cfg,
                                               const char* enabled_env,
                                               const char* mode_env = nullptr,
                                               const char* theta_env = nullptr,
                                               const char* logit_env = nullptr) noexcept {
  DraftStopEnvStatus status{};
  cfg.enabled = parse_draft_conf_stop_env(enabled_env, cfg.enabled, &status.enabled_valid);

  if (mode_env != nullptr && mode_env[0] != '\0') {
    if (detail::ascii_iequals(mode_env, "presample") ||
        detail::ascii_iequals(mode_env, "pre_sample") ||
        detail::ascii_iequals(mode_env, "maxq")) {
      cfg.use_drawn_qx = false;
    } else if (detail::ascii_iequals(mode_env, "rowless") ||
               detail::ascii_iequals(mode_env, "row_less") ||
               detail::ascii_iequals(mode_env, "leaf")) {
      cfg.use_drawn_qx = true;
    } else {
      status.mode_valid = false;
    }
  }

  if (theta_env != nullptr && theta_env[0] != '\0') {
    std::array<float, kDraftStopMaxDepth> parsed_theta{};
    uint32_t cnt = 0u;
    if (detail::parse_csv_floats(theta_env, parsed_theta.data(), kDraftStopMaxDepth, &cnt,
                                 /*require_non_negative=*/true) &&
        cnt > 0u) {
      for (uint32_t i = 0u; i < cnt; ++i) {
        cfg.theta[i] = parsed_theta[i];
      }
    } else {
      status.theta_valid = false;
    }
  }

  if (logit_env != nullptr && logit_env[0] != '\0') {
    constexpr uint32_t kMaxLogitArgs = 2u + kDraftStopMaxDepth;
    std::array<float, kMaxLogitArgs> parsed_logit{};
    uint32_t cnt = 0u;
    if (detail::parse_csv_floats(logit_env, parsed_logit.data(), kMaxLogitArgs, &cnt,
                                 /*require_non_negative=*/false) &&
        cnt >= 2u) {
      if (cnt == 2u) {
        cfg.slope_logit_maxq = parsed_logit[0];
        cfg.slope_log_qx = 0.0f;
        cfg.bias.fill(parsed_logit[1]);
      } else if (cnt == 3u) {
        cfg.slope_logit_maxq = parsed_logit[0];
        cfg.slope_log_qx = parsed_logit[1];
        cfg.bias.fill(parsed_logit[2]);
      } else {
        cfg.slope_logit_maxq = parsed_logit[0];
        cfg.slope_log_qx = parsed_logit[1];
        for (uint32_t d = 0u; d < cnt - 2u; ++d) {
          cfg.bias[d] = parsed_logit[2u + d];
        }
      }
    } else {
      status.logit_valid = false;
    }
  }

  return status;
}

/// Compute calibrated single-step acceptance confidence `c(depth) in [0, 1]`.
/// Strictly ignores `drawn_qx` whenever `!cfg.use_drawn_qx || !sampled`.
inline float draft_stop_step_confidence(const DraftStopConfig& cfg,
                                        uint32_t depth,
                                        float max_q,
                                        float drawn_qx,
                                        bool sampled) noexcept {
  const uint32_t idx = (depth < kDraftStopMaxDepth) ? depth : (kDraftStopMaxDepth - 1u);
  const float b = std::isfinite(cfg.bias[idx]) ? cfg.bias[idx] : 0.0f;
  const float s_max = std::isfinite(cfg.slope_logit_maxq) ? cfg.slope_logit_maxq : 1.0f;
  const float s_qx = std::isfinite(cfg.slope_log_qx) ? cfg.slope_log_qx : 0.0f;

  if (!cfg.use_drawn_qx || !sampled) {
    if (!std::isfinite(max_q)) return 0.0f;
    const float z = s_max * detail::safe_logit_f32(max_q) + b;
    return detail::safe_sigmoid_f32(z);
  }

  // Post-sample row-less leaf mode (`sampled == true && cfg.use_drawn_qx == true`):
  if (s_qx != 0.0f) {
    if (!std::isfinite(max_q) || !std::isfinite(drawn_qx)) return 0.0f;
    const float z =
        s_max * detail::safe_logit_f32(max_q) + s_qx * detail::safe_log_f32(drawn_qx) + b;
    return detail::safe_sigmoid_f32(z);
  }
  if (!std::isfinite(drawn_qx)) return 0.0f;
  const float z = s_max * detail::safe_logit_f32(drawn_qx) + b;
  return detail::safe_sigmoid_f32(z);
}

/// Evaluate pre-verify draft confidence stop for a K-token draft chain (`truncOnly`).
/// Guarantees `TV == 0.0` by construction at both `T == 0` (`sampled == false`) and `T > 0`
/// (`sampled == true`).
inline DraftStopDecision evaluate_draft_stop(const DraftStopConfig& cfg,
                                             const float* max_q,
                                             const float* drawn_qx,
                                             uint32_t K,
                                             bool sampled) noexcept {
  DraftStopDecision dec{};
  if (K == 0u) {
    dec.verify_tokens = 0u;
    dec.verify_rows = 1u;
    dec.emit_bonus_at_leaf = true;
    dec.truncated = false;
    dec.stop_depth = 0u;
    return dec;
  }

  dec.verify_tokens = K;
  dec.verify_rows = K + 1u;
  dec.emit_bonus_at_leaf = true;
  dec.truncated = false;
  dec.stop_depth = 0u;

  if (!cfg.enabled) {
    return dec;
  }

  const bool use_post_sample = cfg.use_drawn_qx && sampled;
  const bool need_maxq = !use_post_sample || (cfg.slope_log_qx != 0.0f) || (drawn_qx == nullptr);
  if (need_maxq && max_q == nullptr) {
    return dec;  // fail-open when no confidence signal was provided
  }
  if (use_post_sample && drawn_qx == nullptr && max_q == nullptr) {
    return dec;
  }

  double survival = 1.0;
  for (uint32_t j = 0u; j < K; ++j) {
    const uint32_t idx = (j < kDraftStopMaxDepth) ? j : (kDraftStopMaxDepth - 1u);
    const float th_raw = cfg.theta[idx];
    const float th = (std::isfinite(th_raw) && th_raw > 0.0f) ? th_raw : 0.0f;
    const float mq = (max_q != nullptr) ? max_q[j] : 1.0f;
    const float qx = (drawn_qx != nullptr) ? drawn_qx[j] : mq;
    const float conf = draft_stop_step_confidence(cfg, j, mq, qx, sampled);
    survival *= static_cast<double>(conf);

    if (survival < static_cast<double>(th)) {
      dec.truncated = true;
      dec.stop_depth = j + 1u;
      if (use_post_sample) {
        // Exact TV == 0.0 row-less leaf: keep failing token j verified on row j, drop row j+1!
        dec.verify_tokens = j + 1u;
        dec.verify_rows = j + 1u;
        dec.emit_bonus_at_leaf = false;
      } else {
        // Pre-sample or T == 0 greedy: drop failing token j, emit target bonus from row j!
        dec.verify_tokens = j;
        dec.verify_rows = j + 1u;
        dec.emit_bonus_at_leaf = true;
      }
      return dec;
    }
  }

  return dec;
}

/// Causal pre-sample rate-maximizing truncation for Markov block drafters (such as DFlash2's
/// codebook `selector_walk` in sampled mode).
///
/// Unlike global `argmax_{k=1..got} E[accepted(k)] / (draft_ms + verify_ms[k+1])` (which can
/// peek at `pre_sample_max_q[j]` conditioned on `x_{j-1}` across a non-convex `verify_ms` dip
/// and leak TV > 0), stopping at the FIRST `k` whose marginal rate fails to improve guarantees
/// `1{k_eff >= m}` depends strictly on `pre_sample_max_q[0..m-1]` (i.e. `x_0..x_{m-2}`,
/// completely independent of `x_{m-1}`) -> literal `TV == 0.0` for every cost curve!
inline uint32_t choose_causal_rate_truncated_k(const float* pre_sample_max_q,
                                               uint32_t got,
                                               double draft_ms,
                                               const double* verify_ms,
                                               uint32_t verify_ms_len,
                                               double confidence_scale = 1.0) noexcept {
  if (got == 0u) return 0u;
  if (pre_sample_max_q == nullptr || verify_ms == nullptr || verify_ms_len < 3u) {
    return got;
  }
  const uint32_t max_k = verify_ms_len - 2u;
  const uint32_t capped = (got <= max_k) ? got : max_k;
  if (capped <= 1u) return capped;

  const double d_ms = (std::isfinite(draft_ms) && draft_ms >= 0.0) ? draft_ms : 0.0;
  const double scale =
      (std::isfinite(confidence_scale) && confidence_scale > 0.0)
          ? std::clamp(confidence_scale, 0.0, 1.0)
          : 1.0;

  auto step_cost = [&](uint32_t k) noexcept -> double {
    const double v = verify_ms[k + 1u];
    return d_ms + ((std::isfinite(v) && v > 0.0) ? v : 0.0);
  };

  double survive = std::clamp(
      static_cast<double>(detail::sanitize_unit_prob(pre_sample_max_q[0])) * scale, 0.0, 1.0);
  double expected = 1.0 + survive;
  const double c1 = step_cost(1u);
  double best_rate = (c1 > 0.0) ? (expected / c1) : -1.0;
  uint32_t k_eff = 1u;

  for (uint32_t k = 2u; k <= capped; ++k) {
    const double pk = std::clamp(
        static_cast<double>(detail::sanitize_unit_prob(pre_sample_max_q[k - 1u])) * scale, 0.0,
        1.0);
    survive *= pk;
    expected += survive;
    const double ck = step_cost(k);
    if (!(ck > 0.0)) break;
    const double rate = expected / ck;
    if (rate > best_rate) {
      best_rate = rate;
      k_eff = k;
    } else {
      break;
    }
  }
  return k_eff;
}

}  // namespace arcjet
