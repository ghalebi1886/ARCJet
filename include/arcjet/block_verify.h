#pragma once
// ARCJet v3.5 Exact Adaptive-Depth Block Verification (Sun et al., ICLR 2025 + Adaptive Lemma)
//
// Pure header-only C++20 deep module: zero GPU/Level-Zero headers, zero heap allocations,
// `noexcept` everywhere, `-Wall -Wextra -Wpedantic -Werror` clean.
//
// MATHEMATICAL GUARANTEE (`TV == 0.000` at every `T > 0`, fixed OR adaptive draft length):
//   Given draft chain `x_0, ..., x_{K-1}` drawn sequentially from `q_0, ..., q_{K-1}` and target
//   distributions `p_0, ..., p_K` (where `p_K` is only required when `emit_bonus == true` or
//   `K == 0`):
//     r_0 = 1
//     r_{j+1} = min(1, r_j * p_j(x_j) / q_j(x_j))          for j = 0 .. K - 1
//     S_j     = sum_y max(0, r_j * p_j(y) - q_j(y))        for j = 0 .. K - 1
//   Backward induction (idx = K down to 1):
//     h_K     = r_K
//     h_idx   = S_idx / (S_idx + 1 - r_idx)                for idx = K - 1 .. 1
//               (safe 0 when S_idx + 1 - r_idx == 0; by induction a level > idx accepts w.p. 1)
//   Stopping at first idx accepting coin `u < h_idx` yields `tau = idx` (else `tau = 0`):
//     - If `tau == K` and `emit_bonus`: emit `x_0..x_{K-1}` plus bonus sample from `p_K`.
//     - If `tau == K` and `!emit_bonus` (`K > 0`, row-less leaf): emit `x_0..x_{K-1}` only.
//     - If `tau < K`: emit `x_0..x_{tau-1}` plus 1 correction token from the exact residual law
//       proportional to `max(0, r_tau * p_tau(y) - q_tau(y))`.
//   Identity `(r_k - S_k) + (1 - r_k + S_k) * h_k = r_k` guarantees adding or stopping a tested
//   draft step leaves the future target law unchanged (`TV == 0.000`) for both fixed `K` and any
//   causal / row-less-leaf adaptive stopping rule (`DraftStopDecision`).
//
//   `q_j` must be the law `x_j` was drawn from, so `q_j(x_j) > 0`. For a deterministic proposal
//   (lookup, grammar-forced) pass the point mass `q_j(x_j) = 1`, 0 elsewhere. `q_j(x_j) == 0` breaks
//   that contract: the draft is rejected and counted in `BlockVerifySchedule::zero_q_drafts`.

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>

namespace arcjet {

inline constexpr uint32_t kBlockVerifyMaxK = 32u;

namespace detail {

inline bool bv_ascii_iequals(const char* a, const char* b) noexcept {
  if (a == nullptr || b == nullptr) return false;
  while (*a != '\0' && *b != '\0') {
    const unsigned char ca = static_cast<unsigned char>(*a++);
    const unsigned char cb = static_cast<unsigned char>(*b++);
    if (std::tolower(ca) != std::tolower(cb)) return false;
  }
  return *a == '\0' && *b == '\0';
}

}  // namespace detail

/// Parse `ARCJET_BLOCK_VERIFY` (`1/true/yes/on` -> true, `0/false/no/off` -> false,
/// `nullptr`/empty -> `default_val`, unrecognized -> `default_val` with `*out_valid = false`).
inline bool parse_block_verify_flag(const char* env_value,
                                    bool default_val = true,
                                    bool* out_valid = nullptr) noexcept {
  if (out_valid != nullptr) *out_valid = true;
  if (env_value == nullptr || env_value[0] == '\0') return default_val;
  if (detail::bv_ascii_iequals(env_value, "1") || detail::bv_ascii_iequals(env_value, "true") ||
      detail::bv_ascii_iequals(env_value, "yes") || detail::bv_ascii_iequals(env_value, "on")) {
    return true;
  }
  if (detail::bv_ascii_iequals(env_value, "0") || detail::bv_ascii_iequals(env_value, "false") ||
      detail::bv_ascii_iequals(env_value, "no") || detail::bv_ascii_iequals(env_value, "off")) {
    return false;
  }
  if (out_valid != nullptr) *out_valid = false;
  return default_val;
}

/// Exact prefix likelihood ratio step `r_{j+1} = min(1, r_j * p_j(x_j) / q_j(x_j))`
/// with full guards for `q_x == 0` (rejects: ratio 0), `p_x == 0`, `r_prev == 0`, negative, and non-finite inputs.
inline double block_verify_next_ratio(double r_prev, double p_x, double q_x) noexcept {
  if (!std::isfinite(r_prev) || !(r_prev > 0.0)) return 0.0;
  if (!std::isfinite(p_x) || !(p_x > 0.0)) return 0.0;
  if (!std::isfinite(q_x) || !(q_x > 0.0)) return 0.0;
  const double rp = std::min(1.0, r_prev);
  const double ratio = (rp * p_x) / q_x;
  return std::isfinite(ratio) ? std::clamp(ratio, 0.0, 1.0) : 1.0;
}

/// Backward-induction level acceptance coin `h_k = S_k / (S_k + 1 - r_k)` for `1 <= k < K`.
/// Safely returns `0.0` whenever `S_k <= 0`, `S_k + 1 - r_k <= 0`, or inputs are non-finite.
inline double block_verify_level_coin(double r_k, double s_k) noexcept {
  if (!std::isfinite(r_k) || !std::isfinite(s_k)) return 0.0;
  const double rc = std::clamp(r_k, 0.0, 1.0);
  if (!(s_k > 0.0)) return 0.0;
  const double sc = std::clamp(s_k, 0.0, rc);
  const double denom = sc + (1.0 - rc);
  if (!(denom > 0.0) || !std::isfinite(denom)) return 0.0;
  return std::clamp(sc / denom, 0.0, 1.0);
}

/// Fixed-capacity stack schedule for exact adaptive-depth block verification (`K <= 32`).
struct BlockVerifySchedule {
  uint32_t k = 0u;
  bool emit_bonus = true;
  uint32_t zero_q_drafts = 0u;  // observed drafts with q_j(x_j) not > 0 (contract violations)
  std::array<double, kBlockVerifyMaxK + 1u> r{};  // r[0] = 1.0, r[1..k]
  std::array<double, kBlockVerifyMaxK> s{};       // s[j] = sum_y max(0, r[j]*p_j(y) - q_j(y))
  std::array<double, kBlockVerifyMaxK + 1u> h{};  // h[1..k] backward-induction coins
};

/// Result of running backward-induction block verification coins.
struct BlockVerifyOutcome {
  uint32_t accepted_count = 0u;   // tau in [0..K]
  bool sample_bonus = false;      // true iff caller should draw bonus from p_K (or p_0 when K == 0)
  bool sample_residual = false;   // true iff tau < K (caller draws from residual at pos tau)
  double residual_scale_r = 1.0;  // r[tau] scaling p_tau in max(0, r[tau]*p_tau(y) - q_tau(y))
};

/// Observe one draft position `j` (`0 <= j < K`) during a forward scan, computing
/// `s[j] = sum_y max(0, r[j] * p_j(y) - q_j(y))` and `r[j + 1]`.
/// `for_each_target_prob` invokes `emit(uint32_t token_id, double p_y)` over `supp(p_j)`.
/// `draft_prob(uint32_t token_id)` returns `q_j(token_id)` (0 outside draft support/shortlist).
template <typename ForEachTargetProbFn, typename DraftProbFn>
inline void block_verify_observe_position(BlockVerifySchedule& sched,
                                          uint32_t j,
                                          uint32_t draft_token,
                                          ForEachTargetProbFn&& for_each_target_prob,
                                          DraftProbFn&& draft_prob) noexcept {
  if (j >= kBlockVerifyMaxK) return;
  if (j == 0u) {
    sched.r[0] = 1.0;
  }
  const double r_prev =
      (std::isfinite(sched.r[j]) && sched.r[j] > 0.0) ? std::min(1.0, sched.r[j]) : 0.0;
  double p_x = 0.0;
  double s_val = 0.0;

  for_each_target_prob([&](uint32_t token_id, double p_y) noexcept {
    if (!std::isfinite(p_y) || !(p_y > 0.0)) return;
    if (token_id == draft_token) {
      p_x += p_y;
    }
    if (r_prev > 0.0) {
      const double q_raw = static_cast<double>(draft_prob(token_id));
      const double q_y = (std::isfinite(q_raw) && q_raw > 0.0) ? q_raw : 0.0;
      const double diff = r_prev * p_y - q_y;
      if (diff > 0.0 && std::isfinite(diff)) {
        s_val += diff;
      }
    }
  });

  const double q_x = static_cast<double>(draft_prob(draft_token));
  if (!(std::isfinite(q_x) && q_x > 0.0)) ++sched.zero_q_drafts;
  sched.r[j + 1u] = block_verify_next_ratio(r_prev, p_x, q_x);
  sched.s[j] = (std::isfinite(s_val) && s_val > 0.0) ? std::min(s_val, r_prev) : 0.0;
}

/// Finalize backward-induction acceptance coins `h[1..K]` from observed `r[0..K]` and `s[0..K-1]`.
inline void block_verify_finalize(BlockVerifySchedule& sched,
                                  uint32_t K,
                                  bool emit_bonus = true) noexcept {
  const uint32_t k_eff = (K <= kBlockVerifyMaxK) ? K : kBlockVerifyMaxK;
  sched.k = k_eff;
  sched.emit_bonus = emit_bonus;
  sched.r[0] = 1.0;
  sched.h[0] = 0.0;
  if (k_eff == 0u) return;

  sched.h[k_eff] =
      std::isfinite(sched.r[k_eff]) ? std::clamp(sched.r[k_eff], 0.0, 1.0) : 0.0;
  for (uint32_t idx = 1u; idx < k_eff; ++idx) {
    sched.h[idx] = block_verify_level_coin(sched.r[idx], sched.s[idx]);
  }
}

/// Execute backward-induction coins (`idx = K` down to `1`), invoking `draw_u01(j_pos)` with
/// `j_pos = idx - 1` (`K - 1 .. 0`) to preserve exact position-keyed RNG/Philox stream alignment.
template <typename DrawU01Fn>
inline BlockVerifyOutcome block_verify_select_level(const BlockVerifySchedule& sched,
                                                    DrawU01Fn&& draw_u01) noexcept {
  BlockVerifyOutcome out{};
  const uint32_t K = (sched.k <= kBlockVerifyMaxK) ? sched.k : kBlockVerifyMaxK;
  if (K == 0u) {
    out.accepted_count = 0u;
    out.sample_bonus = true;
    out.sample_residual = false;
    out.residual_scale_r = 1.0;
    return out;
  }

  uint32_t tau = 0u;
  for (uint32_t step = 0u; step < K; ++step) {
    const uint32_t idx = K - step;  // K .. 1
    const uint32_t j_pos = idx - 1u;
    const double u_raw = static_cast<double>(draw_u01(j_pos));
    const double u = std::isfinite(u_raw) ? u_raw : 1.0;
    if (u < sched.h[idx]) {
      tau = idx;
      break;
    }
  }

  out.accepted_count = tau;
  if (tau == K) {
    out.sample_bonus = sched.emit_bonus;
    out.sample_residual = false;
    out.residual_scale_r =
        std::isfinite(sched.r[K]) ? std::clamp(sched.r[K], 0.0, 1.0) : 0.0;
  } else {
    out.sample_bonus = false;
    out.sample_residual = true;
    out.residual_scale_r =
        std::isfinite(sched.r[tau]) ? std::clamp(sched.r[tau], 0.0, 1.0) : 0.0;
  }
  return out;
}

/// Compute unnormalized residual weights `max(0, r_tau * p_tau(y) - q_tau(y))` for `y in supp(p_tau)`.
/// Invokes `emit_residual(uint32_t token_id, double weight)` for each strictly positive weight and
/// returns the finite total residual mass `rsum` (`>= 0.0`). Zero heap allocations.
template <typename ForEachTargetProbFn, typename DraftProbFn, typename EmitResidualFn>
inline double block_verify_build_residual(double r_tau,
                                          ForEachTargetProbFn&& for_each_target_prob,
                                          DraftProbFn&& draft_prob,
                                          EmitResidualFn&& emit_residual) noexcept {
  if (!std::isfinite(r_tau) || !(r_tau > 0.0)) return 0.0;
  const double rc = std::min(1.0, r_tau);
  double rsum = 0.0;
  for_each_target_prob([&](uint32_t token_id, double p_y) noexcept {
    if (!std::isfinite(p_y) || !(p_y > 0.0)) return;
    const double q_raw = static_cast<double>(draft_prob(token_id));
    const double q_y = (std::isfinite(q_raw) && q_raw > 0.0) ? q_raw : 0.0;
    const double diff = rc * p_y - q_y;
    if (diff > 0.0 && std::isfinite(diff)) {
      emit_residual(token_id, diff);
      rsum += diff;
    }
  });
  return (std::isfinite(rsum) && rsum > 0.0) ? rsum : 0.0;
}

/// One-shot exact adaptive-depth block verification: scans `j = 0 .. K-1`, finalizes coins,
/// evaluates backward-induction acceptance, and optionally writes out the populated schedule.
template <typename ForEachTargetRowFn, typename DraftProbRowFn, typename DrawU01Fn>
inline BlockVerifyOutcome block_verify_run(uint32_t K,
                                           const uint32_t* draft_tokens,
                                           bool emit_bonus,
                                           ForEachTargetRowFn&& for_each_target_row,
                                           DraftProbRowFn&& draft_prob_row,
                                           DrawU01Fn&& draw_u01,
                                           BlockVerifySchedule* out_schedule = nullptr) noexcept {
  BlockVerifySchedule sched{};
  sched.r[0] = 1.0;
  const uint32_t k_eff = (K <= kBlockVerifyMaxK) ? K : kBlockVerifyMaxK;
  for (uint32_t j = 0u; j < k_eff; ++j) {
    const uint32_t d = (draft_tokens != nullptr) ? draft_tokens[j] : 0u;
    block_verify_observe_position(
        sched, j, d,
        [&](auto&& emit) noexcept { for_each_target_row(j, emit); },
        [&](uint32_t token_id) noexcept { return draft_prob_row(j, token_id); });
  }
  block_verify_finalize(sched, k_eff, emit_bonus);
  if (out_schedule != nullptr) *out_schedule = sched;
  return block_verify_select_level(sched, draw_u01);
}

}  // namespace arcjet
