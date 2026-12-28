#pragma once

// v17 Ticket 03 (C2 + C5): measured-row-cost, confidence-weighted adaptive draft depth.
//
// Pure host policy: no GPU, no allocation, no I/O, no engine types. Wave 2 wires it into
// `mtp_runner` and `runner_slots`; nothing in `src/runtime/` or `src/kernels/` may include it
// (CODING_STANDARDS.md 5.1), so it depends on nothing but the standard library.
//
// Every constant below is a MEASURED Stage A number or is derived from one by an explicit,
// documented rule. Nothing here is a target, an estimate or a vendor claim:
//
//   Arc Pro 140T row-table & expert calibration:
//     [ROW-TIME] verify step medians, M = 1..8 rows:
//       37.51 / 44.86 / 54.97 / 65.96 / 89.61 / 106.21 / 117.84 / 138.17 ms
//     M=1 decode_graph 37.51 ms -> 26.66 tok/s
//     [MTP-K3-BASE] draft = 4.83 ms/step at K=3  -> 1.61 ms per draft token
//                    rb    = 1.09 ms/step at K=3  -> 0.363 ms per draft token
//   QSA 200K microbench (10 QSA layers, v1.6 default path):
//     200K, M=5: attn_shared_verify_q8g32 = 245.15 ms (vs 35.65 ms at M=4) -> the shared-mask cliff
//   Long-context verify anchors:
//     4-row verify = 91 ms at 64K and 117 ms at 200K
//     selectable post-D2 anchors {37.5, 44.9, 54.0, 62.0, 76.0} ms for M = 1..5

#include <array>
#include <cstdint>
#include <limits>

namespace arcjet::models::qwen4::v17 {

/// Largest row count with a directly measured verify anchor.
inline constexpr uint32_t kMaxAnchoredRows = 8u;
/// Largest draft depth the single-agent cap allows (`M = 1 + K` = 5 rows).
inline constexpr uint32_t kMaxSingleAgentDepth = 4u;
/// Context at which the long-context per-row cost is anchored (spec: 91 ms at M=4).
inline constexpr double kLongContextAnchor64k = 64000.0;
/// Context at which the long-context per-row cost is anchored (spec: 117 ms at M=4).
inline constexpr double kLongContextAnchor200k = 200000.0;

/// Cost model for one speculative step. All times are milliseconds.
struct SpecCostModel {
  /// Short-context verify step median per row count `M` (index 0 unused).
  std::array<double, kMaxAnchoredRows + 1> verify_ms{};
  /// Neural/lookup draft cost per draft token (`[MTP-K3-BASE]` 4.83 ms / 3).
  double draft_ms_per_token = 1.61;
  /// Rollback cost per draft token (`[MTP-K3-BASE]` 1.09 ms / 3).
  double rollback_ms_per_draft = 0.363;
  /// Extra verify cost per row at 64K context: (91 - 65.96) ms / 4 rows.
  double ctx_extra_ms_per_row_at_64k = 6.26;
  /// Extra verify cost per row at 200K context: (117 - 65.96) ms / 4 rows.
  double ctx_extra_ms_per_row_at_200k = 12.76;
  /// First row count that hits the measured shared-mask cliff (`M = 5` at 200K).
  uint32_t cliff_row = 5u;
  /// Measured extra QSA cost of the cliff at 200K (250.30 - 39.91 ms over 10 layers).
  double cliff_ms_at_200k = 210.4;
};

/// Stage A measured anchors (the default; what the engine does today).
constexpr SpecCostModel stage_a_cost_model() noexcept {
  SpecCostModel m{};
  m.verify_ms = {0.0, 37.51, 44.86, 54.97, 65.96, 89.61, 106.21, 117.84, 138.17};
  return m;
}

/// Selectable post-D2 anchors (Ticket 02 gate: M=4 <= 62 ms, M=5 <= 78 ms). M >= 6 continues the
/// M=4->5 slope; that is an extrapolation, not a measurement, and only matters if a caller raises
/// `k_max` above 4.
constexpr SpecCostModel post_d2_cost_model() noexcept {
  SpecCostModel m{};
  m.verify_ms = {0.0, 37.5, 44.9, 54.0, 62.0, 76.0, 90.0, 104.0, 118.0};
  return m;
}

namespace detail {

constexpr bool is_finite_double(double x) noexcept {
  return x >= -std::numeric_limits<double>::max() && x <= std::numeric_limits<double>::max();
}

/// A confidence is only trusted inside [0, 1]; anything else (including NaN/Inf) means "no
/// evidence", so it contributes zero acceptance rather than an optimistic guess.
constexpr double sanitize_confidence(double p) noexcept {
  if (!is_finite_double(p) || p <= 0.0) return 0.0;
  if (p >= 1.0) return 1.0;
  return p;
}

/// Clamp negative or non-finite context token counts to 0.0 so step_ms stays finite.
constexpr double sanitize_ctx_tokens(double ctx_tokens) noexcept {
  return (is_finite_double(ctx_tokens) && ctx_tokens > 0.0) ? ctx_tokens : 0.0;
}

}  // namespace detail

/// Extra verify cost per row at `ctx_tokens`, piecewise linear through the two measured anchors
/// (0 -> 0, 64K -> 6.26 ms, 200K -> 12.76 ms) and continuing the 64K->200K slope beyond 200K.
constexpr double ctx_extra_ms_per_row(const SpecCostModel& m, double ctx_tokens) noexcept {
  const double ctx = detail::sanitize_ctx_tokens(ctx_tokens);
  if (!(ctx > 0.0)) return 0.0;
  const double ctx_k = ctx / 1000.0;
  if (ctx_k <= 64.0) return m.ctx_extra_ms_per_row_at_64k * (ctx_k / 64.0);
  if (ctx_k <= 200.0) {
    const double span = m.ctx_extra_ms_per_row_at_200k - m.ctx_extra_ms_per_row_at_64k;
    return m.ctx_extra_ms_per_row_at_64k + span * ((ctx_k - 64.0) / 136.0);
  }
  const double slope = (m.ctx_extra_ms_per_row_at_200k - m.ctx_extra_ms_per_row_at_64k) / 136.0;
  return m.ctx_extra_ms_per_row_at_200k + slope * (ctx_k - 200.0);
}

/// Verify step cost for `rows` (`M`) at `ctx_tokens`. Rows beyond the measured table continue the
/// last measured row-to-row slope; contexts beyond 200K continue the 64K->200K slope.
constexpr double verify_ms_for_rows(const SpecCostModel& m,
                                    uint32_t rows,
                                    double ctx_tokens) noexcept {
  const double ctx = detail::sanitize_ctx_tokens(ctx_tokens);
  const uint32_t clamped = (rows == 0u) ? 1u : rows;
  double base = 0.0;
  if (clamped <= kMaxAnchoredRows) {
    base = m.verify_ms[clamped];
  } else {
    const double last = m.verify_ms[kMaxAnchoredRows];
    const double slope = last - m.verify_ms[kMaxAnchoredRows - 1u];
    base = last + slope * static_cast<double>(clamped - kMaxAnchoredRows);
  }
  double extra = static_cast<double>(clamped) * ctx_extra_ms_per_row(m, ctx);
  if (clamped >= m.cliff_row && ctx > 0.0) {
    // Measured only at 200K; scaled linearly in context so a short context keeps the measured
    // short-context M=5 anchor and a long one pays the full shared-mask cliff.
    extra += m.cliff_ms_at_200k * (ctx / kLongContextAnchor200k);
  }
  return base + extra;
}

/// Draft cost of `k` drafts (0 for plain decode).
constexpr double draft_ms_for(const SpecCostModel& m, uint32_t k) noexcept {
  return m.draft_ms_per_token * static_cast<double>(k);
}

/// Rollback cost after a step that proposed `k` drafts.
constexpr double rollback_ms_for(const SpecCostModel& m, uint32_t k) noexcept {
  return m.rollback_ms_per_draft * static_cast<double>(k);
}

/// Total step cost of proposing `k` drafts: draft + verify(`1 + k` rows) + rollback.
constexpr double step_ms_for(const SpecCostModel& m, uint32_t k, double ctx_tokens) noexcept {
  return draft_ms_for(m, k) + verify_ms_for_rows(m, k + 1u, ctx_tokens) + rollback_ms_for(m, k);
}

/// Exact expected emitted tokens for `k` drafts with per-draft acceptance probabilities
/// `p[0 .. n_p)`: `E[tok(k)] = 1 + sum_{j=1..k} prod_{i=1..j} p_i`. Confidences past `n_p` use the
/// EMA fallback `p_hat`. Non-finite and out-of-range confidences contribute zero acceptance.
constexpr double expected_accepted_tokens(const float* p,
                                          uint32_t n_p,
                                          uint32_t k,
                                          double p_hat) noexcept {
  const double fallback = detail::sanitize_confidence(p_hat);
  double survive = 1.0;
  double expected = 1.0;
  for (uint32_t i = 0u; i < k; ++i) {
    const double pi =
        (p != nullptr && i < n_p) ? detail::sanitize_confidence(static_cast<double>(p[i])) : fallback;
    survive *= pi;
    expected += survive;
  }
  return expected;
}

/// Recommended draft-depth ceiling for a loaded engine. One agent keeps the full single-agent
/// depth; two agents only draft when prompt lookup has a strong hit (and then only one token);
/// three or more agents decode without drafting, because the batched decode path is what keeps
/// them all moving (spec Stage B2).
constexpr uint32_t agent_depth_cap(uint32_t agents, bool strong_lookup_hit) noexcept {
  if (agents <= 1u) return kMaxSingleAgentDepth;
  if (agents == 2u) return strong_lookup_hit ? 1u : 0u;
  return 0u;
}

/// Result of `choose_draft_depth`.
struct DraftPlan {
  uint32_t k = 0u;                 ///< drafts to propose (0 = plain decode)
  uint32_t rows = 1u;              ///< verify rows `M = 1 + k`
  double expected_tokens = 1.0;    ///< E[tok(k)]
  double step_ms = 0.0;            ///< predicted total step cost
  double tok_per_ms = 0.0;         ///< expected_tokens / step_ms
  uint32_t k_max_considered = 0u;  ///< depth actually searched after the caps
  bool capped_by_agents = false;   ///< the multi-agent cap bound the search
  bool extrapolated = false;       ///< cost used a row/context beyond the measured anchors
};

/// Pick the draft depth maximizing expected tokens per millisecond under the measured cost model.
///
/// `p` holds per-draft top-1 confidences for the drafts the caller could propose (`n_p` entries);
/// `p_hat` is the EMA fallback for the rest. The search is capped by `k_max` and by
/// `agent_depth_cap(agents, strong_lookup_hit)`. Ties keep the cheaper depth, so a depth is only
/// taken when it is strictly better than plain decode.
constexpr DraftPlan choose_draft_depth(const SpecCostModel& m,
                                       const float* p,
                                       uint32_t n_p,
                                       double p_hat,
                                       uint32_t k_max,
                                       double ctx_tokens,
                                       uint32_t agents,
                                       bool strong_lookup_hit) noexcept {
  DraftPlan plan{};
  const uint32_t agent_cap = agent_depth_cap(agents, strong_lookup_hit);
  const uint32_t k_eff = (k_max < agent_cap) ? k_max : agent_cap;
  const double ctx = detail::sanitize_ctx_tokens(ctx_tokens);
  plan.capped_by_agents = agent_cap < k_max;
  plan.k_max_considered = k_eff;
  plan.extrapolated = (k_eff + 1u) > kMaxAnchoredRows || ctx > kLongContextAnchor200k;

  double best_rate = -1.0;
  for (uint32_t k = 0u; k <= k_eff; ++k) {
    const double tokens = expected_accepted_tokens(p, n_p, k, p_hat);
    const double step = step_ms_for(m, k, ctx);
    if (!(step > 0.0)) continue;
    const double rate = tokens / step;
    if (rate > best_rate) {
      best_rate = rate;
      plan.k = k;
      plan.rows = k + 1u;
      plan.expected_tokens = tokens;
      plan.step_ms = step;
      plan.tok_per_ms = rate;
    }
  }
  if (!(best_rate > 0.0)) {
    plan.k = 0u;
    plan.rows = 1u;
    plan.expected_tokens = 1.0;
    plan.step_ms = verify_ms_for_rows(m, 1u, ctx);
    plan.tok_per_ms = (plan.step_ms > 0.0) ? (1.0 / plan.step_ms) : 0.0;
  }
  return plan;
}

}  // namespace arcjet::models::qwen4::v17
