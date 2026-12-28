#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include "arcjet/token_constraint.h"
#include "arcjet/types.h"

namespace arcjet::vision {
struct VisionInput;  // src/vision/vision_rows.h: where a request's pictures are and their rows
}  // namespace arcjet::vision

namespace arcjet {

/// Track D (T36): selectable virtual context tiers (e.g. `:200k` for sub-agents, `:500k` for main).
inline constexpr uint32_t kContextCap200k = 204800u;  // 200 * 1024
inline constexpr uint32_t kContextCap500k = 524288u;  // 512 * 1024 (500K tier)

/// Track D (T36): parse an optional virtual context-tier suffix (`:200k` / `:500k`, case-insensitive)
/// off a requested model name so callers can pick 200K vs 500K per request without triggering a model
/// swap. Returns true iff a recognized context suffix was stripped (writing the prefix to `base_model`
/// and the cap in tokens to `cap_out`). Unrecognized suffixes (e.g. `:latest`, `:abliterated`) are
/// left intact and return false with `*cap_out = 0`.
inline bool parse_model_context_suffix(std::string_view model, std::string* base_model,
                                       uint32_t* cap_out) {
  auto eq_ci = [](std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
      const char ca = (a[i] >= 'A' && a[i] <= 'Z') ? static_cast<char>(a[i] + ('a' - 'A')) : a[i];
      const char cb = (b[i] >= 'A' && b[i] <= 'Z') ? static_cast<char>(b[i] + ('a' - 'A')) : b[i];
      if (ca != cb) return false;
    }
    return true;
  };
  const size_t colon = model.rfind(':');
  if (colon != std::string_view::npos && colon > 0u) {
    const std::string_view suffix = model.substr(colon + 1u);
    uint32_t cap = 0u;
    if (eq_ci(suffix, "200k")) {
      cap = kContextCap200k;
    } else if (eq_ci(suffix, "500k")) {
      cap = kContextCap500k;
    }
    if (cap > 0u) {
      if (base_model) *base_model = std::string(model.substr(0u, colon));
      if (cap_out) *cap_out = cap;
      return true;
    }
  }
  if (base_model) *base_model = std::string(model);
  if (cap_out) *cap_out = 0u;
  return false;
}

/// Effective per-request context cap: clamps `req_cap` (when non-zero) to `engine_max_ctx`.
inline uint32_t effective_request_context_cap(uint32_t req_cap, uint32_t engine_max_ctx) noexcept {
  if (req_cap == 0u) return engine_max_ctx;
  return std::min(req_cap, engine_max_ctx);
}

/// Ticket 45b: `Twig` dynamic batch-wide speculative slot budgeter (`N_tot in {8, 12, 16}`).
/// Given `M in {2, 3, 4}` concurrent sequences, their SuffixDecoding / prompt-lookup match lengths,
/// and their `AdaptiveKController` EMA acceptance probabilities (`p_hat`), chooses an XMX-aligned
/// total verify row count `N_tot in {8, 12, 16}` (`M=2 -> 8|12`, `M=3 -> 12`, `M=4 -> 12|16`) and
/// partitions `sum_{i=0}^{M-1} (1 + K_i) == N_tot` with `1 <= K_i <= 7` (`N_tot >= 8` always so
/// 128-GRF INT8 XMX `dpas` engages on every dense projection and grouped MoE sweep).
class TwigBatchPlanner {
 public:
  static constexpr uint32_t kMinM = 2u;
  static constexpr uint32_t kMaxM = 4u;
  static constexpr uint32_t kMaxHeteroM = 12u;
  static constexpr uint32_t kMinK = 1u;
  static constexpr uint32_t kMaxK = 7u;
  static constexpr uint32_t kMaxSuffixDraftK = 3u;
  static constexpr uint32_t kMaxTotalRows = 32u;
  static constexpr uint32_t kDefaultMaxTotalRows = 16u;
  static constexpr uint32_t kInvalidDraftK = 0xFFFFFFFFu;
  // Canonical draft-depth calibration thresholds (Stage A / Gate A2).
  static constexpr uint32_t kM3HoldLookupHits = 4u;
  static constexpr uint32_t kM3EnterLookupHits = 6u;
  static constexpr uint32_t kM3ForceLookupHits = 8u;
  static constexpr double kM3HoldMinEma = 0.60;
  static constexpr double kM3EnterMinEma = 0.65;
  static constexpr uint32_t kM2EnterK1LookupHits = 2u;
  static constexpr uint32_t kM2HoldHighLookupHits = 3u;
  static constexpr uint32_t kM2HighLookupHits = 4u;
  static constexpr uint32_t kM2ForceHighLookupHits = 6u;
  static constexpr double kM2DropK0Ema = 0.40;
  static constexpr double kM2InitEnterK1Ema = 0.48;
  static constexpr double kM2EnterK1Ema = 0.52;
  static constexpr double kM2HoldHighLookupEma = 0.65;
  static constexpr double kM2HoldHighEma = 0.80;
  static constexpr double kM2InitHighLookupEma = 0.86;
  static constexpr double kM2InitHighEma = 0.88;
  static constexpr double kM2EnterHighLookupEma = 0.88;
  static constexpr double kM2EnterHighEma = 0.90;

  struct SeqInput {
    uint32_t lookup_match_len = 0u;  // available 0ms SuffixDecoding / lookup draft tokens
    uint32_t lookup_extension = 0u;  // backward-extension match quality (0 when unknown)
    double ema_accept_rate = 0.70;   // AdaptiveKController::ema_accept() p_hat in [0, 1]
    uint32_t max_rem_rows = 64u;     // remaining KV rows in conversation slot (caps 1 + K_i)
  };

  struct Plan {
    bool valid = false;
    uint32_t num_seqs = 0u;
    uint32_t total_rows = 0u;  // N_tot in [M, kMaxTotalRows]
    std::array<uint32_t, kMaxHeteroM> draft_k{};
    std::array<uint32_t, kMaxHeteroM> row_offset{};
    double expected_accepted = 0.0;
    uint32_t max_neural_steps = 0u;

    /// Returns true iff `other` produces the identical verify-graph signature shape
    /// (same validity, concurrency `num_seqs`, `total_rows`, and per-sequence `draft_k`).
    bool same_shape(const Plan& other) const noexcept {
      if (valid != other.valid || num_seqs != other.num_seqs || total_rows != other.total_rows) {
        return false;
      }
      for (uint32_t i = 0u; i < num_seqs && i < kMaxHeteroM; ++i) {
        if (draft_k[i] != other.draft_k[i]) return false;
      }
      return true;
    }
  };

  /// Ticket 04 (v1.7): load-aware canonical uniform draft depth for `M in {2, 3, 4}` concurrent
  /// sequences with hysteresis (`prev_k == kInvalidDraftK` when no prior bucket is active):
  /// - `M >= 3`: prefers `K = 0` (non-speculative fast small-M `batched_decode_step`) unless an
  ///   explicit strong prompt-lookup/copy hit warrants speculative batching.
  /// - `M == 2`: canonical buckets `K in {0, 1, 3}` (`N_tot in {2, 4, 8}`) with wide hysteresis
  ///   bands so fluctuating EMA acceptance does not thrash `CachedBatchedGraph` signatures.
  static uint32_t recommended_batch_draft_k(uint32_t M,
                                            double min_ema,
                                            uint32_t lookup_hits,
                                            uint32_t prev_k = kInvalidDraftK) noexcept {
    if (M < kMinM || M > kMaxM) return 0u;
    const double ema = sanitize_ema(min_ema);
    if (M >= 3u) {
      if (prev_k != kInvalidDraftK && prev_k >= 1u) {
        return (lookup_hits >= kM3HoldLookupHits && ema >= kM3HoldMinEma) ||
                       (lookup_hits >= kM3EnterLookupHits)
                   ? 1u
                   : 0u;
      }
      return ((lookup_hits >= kM3EnterLookupHits && ema >= kM3EnterMinEma) ||
              lookup_hits >= kM3ForceLookupHits)
                 ? 1u
                 : 0u;
    }
    // M == 2 canonical buckets: K = 0 (N_tot=2), K = 1 (N_tot=4), K = 3 (N_tot=8).
    const bool enter_high = (lookup_hits >= kM2ForceHighLookupHits) ||
                            (ema >= kM2EnterHighLookupEma && lookup_hits >= kM2HoldHighLookupHits) ||
                            (ema >= kM2EnterHighEma);
    if (prev_k == kInvalidDraftK) {
      if ((lookup_hits >= kM2ForceHighLookupHits) ||
          (ema >= kM2InitHighLookupEma && lookup_hits >= kM2HoldHighLookupHits) ||
          (ema >= kM2InitHighEma)) {
        return 3u;
      }
      return (ema >= kM2InitEnterK1Ema || lookup_hits >= kM2EnterK1LookupHits) ? 1u : 0u;
    }
    if (prev_k == 0u) {
      if (enter_high) return 3u;
      return (ema >= kM2EnterK1Ema || lookup_hits >= kM2EnterK1LookupHits) ? 1u : 0u;
    }
    if (prev_k == 1u) {
      if (ema < kM2DropK0Ema && lookup_hits == 0u) return 0u;
      if (enter_high) return 3u;
      return 1u;
    }
    // prev_k >= 2u (N_tot=8 bucket): hold until clear drop below hysteresis floor.
    if (ema < kM2DropK0Ema && lookup_hits == 0u) return 0u;
    if (lookup_hits >= kM2HighLookupHits && ema >= kM2HoldHighLookupEma) return 3u;
    return (ema >= kM2HoldHighEma || lookup_hits >= kM2ForceHighLookupHits) ? 3u : 1u;
  }

  /// Ticket 04 (v1.7): rebuild-stable canonical batch planner. Uses uniform canonical `K` buckets
  /// via `recommended_batch_draft_k` with hysteresis against `prev_plan`, avoiding per-step
  /// slot shuffling across minor EMA fluctuations.
  static Plan plan_stable(const SeqInput* seqs,
                          uint32_t M,
                          const Plan* prev_plan = nullptr,
                          uint32_t max_rows = kDefaultMaxTotalRows) noexcept {
    if (seqs == nullptr || M < kMinM || M > kMaxM) return Plan{};
    const uint32_t cap_rows = std::min(max_rows, kMaxTotalRows);
    if (cap_rows < M) return Plan{};

    double min_ema = 1.0;
    uint32_t max_lookup = 0u;
    for (uint32_t i = 0u; i < M; ++i) {
      if (seqs[i].max_rem_rows < 1u) return Plan{};
      min_ema = std::min(min_ema, sanitize_ema(seqs[i].ema_accept_rate));
      max_lookup = std::max(max_lookup, seqs[i].lookup_match_len);
    }

    uint32_t prev_k = kInvalidDraftK;
    if (prev_plan != nullptr && prev_plan->valid && prev_plan->num_seqs == M) {
      prev_k = 0u;
      for (uint32_t i = 0u; i < M; ++i) {
        prev_k = std::max(prev_k, prev_plan->draft_k[i]);
      }
    }

    uint32_t k = recommended_batch_draft_k(M, min_ema, max_lookup, prev_k);
    while (k > 0u && M * (1u + k) > cap_rows) {
      k = (k > 1u) ? 1u : 0u;
    }

    Plan out{};
    out.valid = true;
    out.num_seqs = M;
    uint32_t cursor = 0u;
    for (uint32_t i = 0u; i < M; ++i) {
      const uint32_t max_seq_k = std::min<uint32_t>(kMaxK, seqs[i].max_rem_rows - 1u);
      const uint32_t ki = std::min(k, max_seq_k);
      out.draft_k[i] = ki;
      out.row_offset[i] = cursor;
      cursor += (1u + ki);

      const double p_ema = sanitize_ema(seqs[i].ema_accept_rate);
      double surv = 1.0;
      for (uint32_t d = 1u; d <= ki; ++d) {
        surv *= step_cond_prob(seqs[i], p_ema, d);
        out.expected_accepted += surv;
      }
      if (ki > seqs[i].lookup_match_len) {
        out.max_neural_steps = std::max(out.max_neural_steps, ki);
      }
    }
    out.total_rows = cursor;
    return out;
  }

  /// v1.9: Zero-neural heterogeneous suffix-only batch planner across `M in [2, 12]` streams.
  /// Assigns `K_i in {0..3}` strictly from zero-cost lookup/suffix hits (`lookup_match_len >=
  /// min_suffix_hit`), setting `K_i = 0` (`1` anchor row only, zero `blk.40` neural draft) for
  /// every stream without a qualifying suffix hit. Respects `max_total_rows` (default `16u`),
  /// prioritizes streams with longest suffix hits while guaranteeing every stream gets its 1
  /// anchor row, and returns `total_rows == M` (signaling `BatchedNoDraft`) when no stream qualifies.
  static Plan plan_suffix_heterogeneous(const SeqInput* seqs,
                                        uint32_t M,
                                        uint32_t max_total_rows = kDefaultMaxTotalRows,
                                        uint32_t min_suffix_hit = 1u) noexcept {
    if (seqs == nullptr || M < kMinM || M > kMaxHeteroM) return Plan{};
    const uint32_t cap_rows = std::min(max_total_rows, kMaxTotalRows);
    if (cap_rows < M) return Plan{};
    const uint32_t min_hit = std::max<uint32_t>(1u, min_suffix_hit);

    std::array<uint32_t, kMaxHeteroM> order{};
    std::array<uint32_t, kMaxHeteroM> cap_k{};
    for (uint32_t i = 0u; i < M; ++i) {
      if (seqs[i].max_rem_rows < 1u) return Plan{};
      order[i] = i;
      if (seqs[i].lookup_match_len >= min_hit) {
        const uint32_t max_seq_k = seqs[i].max_rem_rows - 1u;
        cap_k[i] = std::min(kMaxSuffixDraftK, std::min(seqs[i].lookup_match_len, max_seq_k));
      } else {
        cap_k[i] = 0u;
      }
    }

    auto higher_priority = [&](uint32_t a, uint32_t b) noexcept {
      if (seqs[a].lookup_match_len != seqs[b].lookup_match_len) {
        return seqs[a].lookup_match_len > seqs[b].lookup_match_len;
      }
      if (seqs[a].lookup_extension != seqs[b].lookup_extension) {
        return seqs[a].lookup_extension > seqs[b].lookup_extension;
      }
      const double ea = sanitize_ema(seqs[a].ema_accept_rate);
      const double eb = sanitize_ema(seqs[b].ema_accept_rate);
      if (std::abs(ea - eb) > 1e-12) return ea > eb;
      return a < b;
    };
    for (uint32_t i = 1u; i < M; ++i) {
      const uint32_t key = order[i];
      uint32_t j = i;
      while (j > 0u && higher_priority(key, order[j - 1u])) {
        order[j] = order[j - 1u];
        --j;
      }
      order[j] = key;
    }

    Plan out{};
    out.valid = true;
    out.num_seqs = M;
    uint32_t budget = cap_rows - M;
    for (uint32_t idx = 0u; idx < M && budget > 0u; ++idx) {
      const uint32_t i = order[idx];
      if (cap_k[i] == 0u) continue;
      const uint32_t take = std::min(cap_k[i], budget);
      out.draft_k[i] = take;
      budget -= take;
    }

    uint32_t cursor = 0u;
    for (uint32_t i = 0u; i < M; ++i) {
      out.row_offset[i] = cursor;
      const uint32_t ki = out.draft_k[i];
      cursor += (1u + ki);
      if (ki > 0u) {
        const double p_ema = sanitize_ema(seqs[i].ema_accept_rate);
        double surv = 1.0;
        for (uint32_t d = 1u; d <= ki; ++d) {
          surv *= step_cond_prob(seqs[i], p_ema, d);
          out.expected_accepted += surv;
        }
      }
    }
    out.total_rows = cursor;
    out.max_neural_steps = 0u;
    return out;
  }

  /// Returns whether `ARCJET_TWIG_MOE_CAP` is enabled (`1/true/on`, case-insensitive). Default false
  /// with one-time warning on invalid values so baseline callers keep pre-calibration behavior.
  static bool moe_cap_enabled() noexcept {
    const char* raw = std::getenv("ARCJET_TWIG_MOE_CAP");
    if (raw == nullptr || raw[0] == '\0') return false;
    auto eq_ci = [](std::string_view a, std::string_view lower_b) noexcept {
      if (a.size() != lower_b.size()) return false;
      for (size_t i = 0; i < a.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(a[i]);
        const char lc = (c >= 'A' && c <= 'Z') ? static_cast<char>(c + ('a' - 'A')) : static_cast<char>(c);
        if (lc != lower_b[i]) return false;
      }
      return true;
    };
    const std::string_view sv(raw);
    if (eq_ci(sv, "1") || eq_ci(sv, "true") || eq_ci(sv, "on")) return true;
    if (eq_ci(sv, "0") || eq_ci(sv, "false") || eq_ci(sv, "off")) return false;
    static std::atomic<bool> warned{false};
    if (!warned.exchange(true, std::memory_order_relaxed)) {
      std::fprintf(stderr,
                   "WARNING: invalid ARCJET_TWIG_MOE_CAP='%s' "
                   "(expected 1/true/on or 0/false/off), using default 0\n",
                   raw);
    }
    return false;
  }

  static uint32_t batch_max_rows() noexcept {
    const char* raw = std::getenv("ARCJET_BATCH_MAX_ROWS");
    if (raw == nullptr || raw[0] == '\0') return kDefaultMaxTotalRows;
    char* end = nullptr;
    const unsigned long v = std::strtoul(raw, &end, 10);
    if (end != raw && *end == '\0' &&
        (v == 8ul || v == 12ul || v == 16ul || v == 24ul || v == 32ul)) {
      return static_cast<uint32_t>(v);
    }
    static std::atomic<bool> warned{false};
    if (!warned.exchange(true, std::memory_order_relaxed)) {
      std::fprintf(stderr,
                   "WARNING: invalid ARCJET_BATCH_MAX_ROWS='%s' "
                   "(expected 8, 12, 16, 24, or 32), using default %u\n",
                   raw, kDefaultMaxTotalRows);
    }
    return kDefaultMaxTotalRows;
  }

  /// v2.1: Multi-agent verify row cap defaulting to `kMaxTotalRows` (`32u`), honoring explicit
  /// `ARCJET_BATCH_MAX_ROWS` overrides in `{8, 12, 16, 24, 32}`.
  static uint32_t v21_batch_max_rows() noexcept {
    const char* raw = std::getenv("ARCJET_BATCH_MAX_ROWS");
    if (raw == nullptr || raw[0] == '\0') return kMaxTotalRows;
    char* end = nullptr;
    const unsigned long v = std::strtoul(raw, &end, 10);
    if (end != raw && *end == '\0' &&
        (v == 8ul || v == 12ul || v == 16ul || v == 24ul || v == 32ul)) {
      return static_cast<uint32_t>(v);
    }
    return kMaxTotalRows;
  }

  static Plan plan(const SeqInput* seqs, uint32_t M) noexcept {
    return plan(seqs, M, moe_cap_enabled(), batch_max_rows());
  }

  static Plan plan(const SeqInput* seqs, uint32_t M, bool moe_cap) noexcept {
    return plan(seqs, M, moe_cap, kDefaultMaxTotalRows);
  }

  static Plan plan(const SeqInput* seqs, uint32_t M, bool moe_cap, uint32_t max_rows) noexcept {
    if (seqs == nullptr || M < kMinM || M > kMaxM) return Plan{};
    const uint32_t cap_rows =
        std::clamp<uint32_t>(max_rows, std::max<uint32_t>(8u, 2u * M), kMaxTotalRows);
    if (moe_cap) {
      bool any_strong_suffix = false;
      bool any_normal_confidence = false;
      for (uint32_t i = 0u; i < M; ++i) {
        const double ema = sanitize_ema(seqs[i].ema_accept_rate);
        if (seqs[i].lookup_match_len >= 3u) any_strong_suffix = true;
        if (ema >= 0.50 || seqs[i].lookup_match_len >= 1u) any_normal_confidence = true;
      }
      if (!any_normal_confidence) {
        // Low-confidence prose: cap at N_tot = 4 (non-speculative K=0 for M=4, K=0..1 otherwise).
        const uint32_t target = std::max<uint32_t>(M, 4u);
        return plan_for_total_with_min_k(seqs, M, target, 0u);
      }
      if (!any_strong_suffix) {
        // Normal prose without strong Suffix matches: cap at N_tot = 8 (or 2*M if smaller).
        const uint32_t target = std::min<uint32_t>(8u, cap_rows);
        const uint32_t min_k = (target >= 2u * M) ? 1u : 0u;
        return plan_for_total_with_min_k(seqs, M, std::max<uint32_t>(M, target), min_k);
      }
      // Strong Suffix/copy confidence present: allow N_tot in 10..12 (bounded by cap_rows).
      const uint32_t lo_rows = std::min<uint32_t>(cap_rows, std::max<uint32_t>(2u * M, 10u));
      const uint32_t hi_rows = std::min<uint32_t>(12u, cap_rows);
      const Plan lo = plan_for_total_with_min_k(seqs, M, lo_rows, 1u);
      if (!lo.valid) return plan_for_total_with_min_k(seqs, M, std::max<uint32_t>(M, 8u), 0u);
      if (hi_rows <= lo_rows) return lo;
      const Plan hi = plan_for_total_with_min_k(seqs, M, hi_rows, 1u);
      if (!hi.valid) return lo;
      const double gain = hi.expected_accepted - lo.expected_accepted;
      return (gain >= 0.85) ? hi : lo;
    }
    if (M == 3u) return plan_for_total(seqs, 3u, std::min<uint32_t>(12u, cap_rows));
    const uint32_t lo_rows = std::min<uint32_t>((M == 2u) ? 8u : 12u, cap_rows);
    const uint32_t hi_rows = std::min<uint32_t>((M == 2u) ? 12u : 16u, cap_rows);
    const Plan lo = plan_for_total(seqs, M, lo_rows);
    if (!lo.valid) return Plan{};
    if (hi_rows <= lo_rows) return lo;
    const Plan hi = plan_for_total(seqs, M, hi_rows);
    if (!hi.valid) return lo;

    const double gain = hi.expected_accepted - lo.expected_accepted;
    const uint32_t extra_neural =
        (hi.max_neural_steps > lo.max_neural_steps) ? (hi.max_neural_steps - lo.max_neural_steps) : 0u;
    const double min_gain = 0.85 + 0.25 * static_cast<double>(extra_neural);
    return (gain >= min_gain) ? hi : lo;
  }

 private:
  static double sanitize_ema(double raw) noexcept {
    if (!std::isfinite(raw)) return 0.70;
    return std::clamp(raw, 0.05, 0.99);
  }

  static double step_cond_prob(const SeqInput& s, double p_ema, uint32_t depth) noexcept {
    if (depth <= s.lookup_match_len) {
      const double len_bonus = (s.lookup_match_len >= 4u) ? 0.05 : 0.0;
      const double ext_bonus =
          0.03 * std::min<double>(1.0, static_cast<double>(s.lookup_extension) / 8.0);
      return std::clamp(std::max(p_ema, 0.82) + len_bonus + ext_bonus, 0.05, 0.995);
    }
    return p_ema;
  }

  static Plan plan_for_total(const SeqInput* seqs, uint32_t M, uint32_t target_rows) noexcept {
    if (target_rows < 2u * M) return Plan{};
    return plan_for_total_with_min_k(seqs, M, target_rows, kMinK);
  }

  static Plan plan_for_total_with_min_k(const SeqInput* seqs,
                                        uint32_t M,
                                        uint32_t target_rows,
                                        uint32_t min_k) noexcept {
    Plan out{};
    const uint32_t min_rows_per_seq = 1u + min_k;
    if (target_rows < min_rows_per_seq * M || target_rows > kMaxTotalRows) return out;

    std::array<uint32_t, kMaxM> max_k{};
    std::array<double, kMaxM> p_ema{};
    std::array<double, kMaxM> surv{};
    uint32_t max_sum_rows = 0u;
    for (uint32_t i = 0u; i < M; ++i) {
      if (seqs[i].max_rem_rows < min_rows_per_seq) return out;
      max_k[i] = std::min<uint32_t>(kMaxK, seqs[i].max_rem_rows - 1u);
      max_sum_rows += (1u + max_k[i]);
      p_ema[i] = sanitize_ema(seqs[i].ema_accept_rate);
      out.draft_k[i] = min_k;
      surv[i] = (min_k > 0u) ? step_cond_prob(seqs[i], p_ema[i], 1u) : 1.0;
      if (min_k > 0u) out.expected_accepted += surv[i];
    }
    if (max_sum_rows < target_rows) return out;

    const uint32_t extra_slots = target_rows - min_rows_per_seq * M;
    for (uint32_t step = 0u; step < extra_slots; ++step) {
      uint32_t best = M;
      double best_score = -1.0;
      for (uint32_t i = 0u; i < M; ++i) {
        if (out.draft_k[i] >= max_k[i]) continue;
        const uint32_t next_d = out.draft_k[i] + 1u;
        const double q = step_cond_prob(seqs[i], p_ema[i], next_d);
        const double next_surv = surv[i] * q;
        const bool lookup_backed = (next_d <= seqs[i].lookup_match_len);
        const double weight = lookup_backed ? 1.25 : ((next_d > 4u) ? 0.50 : 1.0);
        const double score = next_surv * weight;

        bool take = false;
        if (best == M || score > best_score + 1e-12) {
          take = true;
        } else if (std::abs(score - best_score) <= 1e-12) {
          if (seqs[i].lookup_match_len != seqs[best].lookup_match_len) {
            take = seqs[i].lookup_match_len > seqs[best].lookup_match_len;
          } else if (std::abs(p_ema[i] - p_ema[best]) > 1e-12) {
            take = p_ema[i] > p_ema[best];
          } else if (out.draft_k[i] != out.draft_k[best]) {
            take = out.draft_k[i] < out.draft_k[best];
          } else {
            take = i < best;
          }
        }
        if (take) {
          best = i;
          best_score = score;
        }
      }
      if (best == M) return Plan{};
      out.draft_k[best] += 1u;
      surv[best] *= step_cond_prob(seqs[best], p_ema[best], out.draft_k[best]);
      out.expected_accepted += surv[best];
    }

    uint32_t cursor = 0u;
    uint32_t max_neural = 0u;
    for (uint32_t i = 0u; i < M; ++i) {
      out.row_offset[i] = cursor;
      cursor += (1u + out.draft_k[i]);
      if (out.draft_k[i] > seqs[i].lookup_match_len) {
        max_neural = std::max(max_neural, out.draft_k[i]);
      }
    }
    if (cursor != target_rows) return Plan{};
    out.valid = true;
    out.num_seqs = M;
    out.total_rows = target_rows;
    out.max_neural_steps = max_neural;
    return out;
  }
};

struct SpeculativeTruncateResult {
  uint32_t accepted_drafts = 0u;  // clamped accepted draft count `a_i` (0 .. raw_accepted)
  uint32_t emitted_count = 0u;    // clamped emitted count `1 .. raw_accepted + 1`
  bool hit_stop_token = false;    // true iff `emitted.back()` matched `stop_tokens`
};

inline bool is_stop_token(uint32_t tok, const std::vector<uint32_t>& stop_tokens) noexcept {
  return std::find(stop_tokens.begin(), stop_tokens.end(), tok) != stop_tokens.end();
}

/// Ticket 45b: Pre-commit truncation of speculative verified output `emitted[0 .. raw_accepted]`
/// against `stop_tokens` and optional `max_remaining_tokens` (`0` = unlimited).
/// Guarantees neither a stop token nor any post-stop bonus tokens are ever committed to Backbone
/// KV / DeltaNet `S` / conversation history or queued behind a stop token in `pending_mtp_tokens`.
inline SpeculativeTruncateResult truncate_speculative_emitted(
    std::vector<uint32_t>& emitted,
    uint32_t raw_accepted,
    const std::vector<uint32_t>& stop_tokens,
    uint64_t max_remaining_tokens = 0ULL) {
  SpeculativeTruncateResult out{};
  if (emitted.empty()) return out;
  const size_t cap = std::min<size_t>(emitted.size(), static_cast<size_t>(raw_accepted) + 1u);
  emitted.resize(cap);
  out.accepted_drafts = static_cast<uint32_t>(cap - 1u);
  out.emitted_count = static_cast<uint32_t>(cap);

  for (size_t m = 0u; m < emitted.size(); ++m) {
    if (is_stop_token(emitted[m], stop_tokens)) {
      emitted.resize(m + 1u);
      out.accepted_drafts = static_cast<uint32_t>(m);
      out.emitted_count = static_cast<uint32_t>(m + 1u);
      out.hit_stop_token = true;
      break;
    }
  }
  if (max_remaining_tokens > 0ULL &&
      static_cast<uint64_t>(emitted.size()) > max_remaining_tokens) {
    const size_t keep = static_cast<size_t>(max_remaining_tokens);
    emitted.resize(keep);
    out.accepted_drafts = static_cast<uint32_t>(keep - 1u);
    out.emitted_count = static_cast<uint32_t>(keep);
    out.hit_stop_token = is_stop_token(emitted.back(), stop_tokens);
  }
  return out;
}

struct PendingMtpDrainResult {
  uint32_t token = 0u;
  bool hit_stop_token = false;
  uint32_t rollback_history_tokens = 0u;  // excess already-committed history tokens to trim
};

/// Ticket 45b: Pop one verified token from `pending_mtp_tokens`. If it matches `stop_tokens`,
/// immediately discards all remaining queued tokens and returns `rollback_history_tokens` equal to
/// the remaining unpopped count (`0` when pre-truncated by `truncate_speculative_emitted`, or the
/// exact number of un-emitted committed tokens when draining an un-pretruncated queue).
template <typename DequeLike>
inline PendingMtpDrainResult drain_pending_mtp_token(
    DequeLike& pending_mtp_tokens,
    const std::vector<uint32_t>& stop_tokens) {
  PendingMtpDrainResult res{};
  res.token = pending_mtp_tokens.front();
  pending_mtp_tokens.pop_front();
  if (is_stop_token(res.token, stop_tokens)) {
    res.hit_stop_token = true;
    res.rollback_history_tokens = static_cast<uint32_t>(pending_mtp_tokens.size());
    pending_mtp_tokens.clear();
  }
  return res;
}

/// Ticket 45b: Discard any remaining `pending_mtp_tokens` on request completion, string-stop, or
/// cancellation, returning how many already-committed history tokens (`max(0, rem - 1)`) were
/// never emitted to the caller.
template <typename DequeLike>
inline uint32_t discard_unconsumed_pending_mtp_tokens(DequeLike& pending_mtp_tokens) noexcept {
  const size_t rem = pending_mtp_tokens.size();
  pending_mtp_tokens.clear();
  return (rem > 1u) ? static_cast<uint32_t>(rem - 1u) : 0u;
}

/// Options passed when loading an `.arcjet` model into the runtime.
struct LoadOptions {
  std::string model_path;
  std::string engram_path;
  uint32_t context_length = 32768;
  bool enable_mtp = true;
  bool mtp_adaptive = true;
  uint32_t mtp_draft_k = 3;
  bool enable_prompt_lookup = true;
  /// v1.8 Wave 4: DFlash2 block drafter selection. Empty = read ARCJET_DRAFT_PROVIDER / default mtp.
  std::string draft_provider;        // "mtp" | "dflash2" | "auto"
  std::string dflash2_weights_path;  // empty = read ARCJET_DFLASH2_WEIGHTS
  std::string dflash2_k;             // empty = read ARCJET_DFLASH2_K ("auto" or "1".."7")
  bool pin_engram_ram = false;
  uint64_t min_host_headroom_bytes = 6ULL * 1024 * 1024 * 1024;
  /// Persistent SSD cold tier for the prefix cache (empty = disabled). Must live on an NVMe/SSD volume.
  std::string kv_cache_dir;
  uint64_t kv_cache_cap_bytes = 50ULL * 1000 * 1000 * 1000;
  uint64_t kv_cache_min_free_bytes = 25ULL * 1000 * 1000 * 1000;
};

/// Request-level generation parameters at the HTTP server boundary.
struct GenerationRequest {
  std::vector<uint32_t> prompt_tokens;
  uint32_t max_new_tokens = 512;
  float temperature = 1.0f;
  float top_p = 0.95f;
  uint32_t top_k = 20;
  uint64_t seed = 0;
  std::vector<uint32_t> stop_tokens = {Qwen4Config::im_end_token_id,
                                       Qwen4Config::eos_token_id};
  /// Ticket 19: optional per-request grammar guard (tool calls). Not owned; outlives the request's
  /// decode loop. nullptr = unconstrained (bit-identical to the pre-ticket-19 engine).
  TokenConstraint* constraint = nullptr;
  /// Ticket 50 (v1.4): optional min_p truncation threshold in [0, 1] (`0.0` = disabled).
  float min_p = 0.0f;
};

/// SSD cold-tier prefix-cache counters (ticket 16), reported on `/health` as `ssd_prefix_cache`.
struct SsdCacheStats {
  bool enabled = false;
  uint64_t cached_tokens = 0;  // tokens of the last request restored from SSD
  uint64_t entries = 0;        // restorable recurrent checkpoints
  uint64_t foreign_entries = 0;
  uint64_t bytes = 0;
  uint64_t cap_bytes = 0;
  uint64_t hits = 0;
  uint64_t misses = 0;
  uint64_t writes = 0;
  uint64_t write_bytes = 0;
  uint64_t writes_refused = 0;
  uint64_t writes_dropped = 0;
  uint64_t write_errors = 0;
  uint64_t evictions = 0;
  uint64_t orphan_blocks_removed = 0;  // block clean-up, kept apart from LRU evictions
  uint64_t blocks = 0;
  uint64_t blocks_written = 0;
  uint64_t blocks_deduped = 0;
  uint64_t corrupt_deleted = 0;
  uint64_t obsolete_purged = 0;
  uint64_t pending_writes = 0;
  double restore_ms = 0.0;    // last SSD restore wall time
  double restore_gbps = 0.0;  // last SSD restore bytes / time
  double capture_ms = 0.0;    // last request-complete D2H capture time
};

/// Ticket 32a (ADR-0005): conversation slots in the one KV row pool, reported on `/health` as
/// `conversation_slots`.
struct SlotStats {
  bool enabled = false;
  const char* binding = "none";  // how a slot switch reaches the recorded graphs ("rerecord")
  uint32_t max_slots = 0;
  uint32_t resident = 0;          // conversations whose KV rows are resident now
  uint64_t pool_rows = 0;         // rows of the pool (ARCJET_CTX_LEN)
  uint64_t rows_used = 0;         // rows reserved by resident slots
  uint64_t switches = 0;          // requests served by a different slot than the previous one
  uint64_t new_slots = 0;
  uint64_t in_place = 0;          // a conversation's own next turn reused its slot
  uint64_t forks = 0;             // a shared prefix copied into a new slot (another agent)
  uint64_t moves = 0;             // a slot moved to grow
  uint64_t sticky_relocations = 0;  // idle conversation copied away so a new one keeps the bound rows
  uint64_t early_captures = 0;    // deferred SSD capture written before leaving its conversation
  uint64_t compactions = 0;       // slots slid down to merge free rows instead of evicting
  uint64_t evictions = 0;         // idle slots dropped for room (their prefix stays on SSD when captured)
  uint64_t copied_rows = 0;       // KV rows copied by forks and moves
  uint64_t parks = 0;             // ticket 32b: a request in flight set aside for another one's turn
  uint64_t unparks = 0;           // ticket 32b: a parked request continued
  double park_ms = 0.0;           // ticket 32b: total time parking (device copy of the recurrent state)
  double unpark_ms = 0.0;         // ticket 32b: total time continuing (rebind + copy back; graph
                                  // re-recording happens lazily in the next steps, not counted here)
  uint64_t batched_steps = 0;     // ticket 32c: decode steps that served several conversations at once
  uint64_t batched_verify_replays = 0;  // v1.4.1: M=2..4 cached mutable verify graph replays
  uint64_t batched_verify_rebuilds = 0; // v1.4.1: M=2..4 verify graph records
  uint64_t batched_draft_replays = 0;   // v1.4.1: M=2..4 cached mutable draft graph replays
  uint64_t batched_draft_rebuilds = 0;  // v1.4.1: M=2..4 draft graph records
  uint64_t batched_graph_lru_hits = 0;          // v1.9: 8-way canonical batched decode LRU hits
  uint64_t batched_graph_lru_misses = 0;        // v1.9: 8-way canonical batched decode LRU misses
  uint64_t batched_graph_lru_evictions = 0;     // v1.9: 8-way canonical batched decode LRU evictions
  uint64_t batched_graph_dev_invalidations = 0; // v1.9: pre-zeMemFree batched graph scrubs
  int32_t last_slot = -1;
  const char* last_action = "none";
  uint32_t last_reuse_tokens = 0; // tokens the chosen slot offered (before the SSD tier is consulted)
  double last_bind_ms = 0.0;      // placement + copies + rebind of the last request
};

/// v1.8 Wave 4: Active draft provider & DFlash2 block drafter telemetry reported on `/health`.
struct DraftProviderStats {
  std::string configured = "mtp";  // "mtp" | "dflash2" | "auto"
  std::string active_regime = "mtp";  // "mtp" | "dflash2"
  bool dflash2_ready = false;
  uint32_t dflash2_draft_k = 0;  // 0 = adaptive, 1..7 = fixed K
  uint64_t dflash2_steps = 0;
  uint64_t dflash2_drafted = 0;
  uint64_t dflash2_accepted = 0;
  uint64_t dflash2_emitted = 0;
  double dflash2_draft_ms = 0.0;
  double dflash2_verify_ms = 0.0;
  double dflash2_rollback_ms = 0.0;
  uint32_t dflash2_tap_rows = 0;
  uint32_t auto_dflash2_steps = 0;
  uint32_t auto_mtp_steps = 0;
  uint64_t dflash2_weight_bytes = 0;
  uint64_t dflash2_kv_ring_bytes = 0;
  uint64_t dflash2_scratch_bytes = 0;
  uint64_t dflash2_truncations = 0;   // v1.9: pre-verify confidence truncations (M=8 -> M*)
  uint64_t dflash2_lazy_flushes = 0;  // v1.9: deferred lazy tap ring flushes on </think>
};

/// Observable timing and memory statistics reported by `/health` and `/v1/chat/completions`.
struct EngineStats {
  double pp_tok_s = 0.0;
  double tg_tok_s = 0.0;
  double mtp_accept_rate = 0.0;
  uint64_t prompt_tokens = 0;
  uint64_t cached_prompt_tokens = 0;
  uint64_t completion_tokens = 0;
  uint64_t resident_device_bytes = 0;
  uint64_t mem_available_bytes = 0;
  bool prompt_lookup_enabled = false;
  /// Ticket 21: the MTP layer's KV is filled for prompt positions (`ARCJET_MTP_PROMPT_KV`).
  bool mtp_prompt_kv_enabled = false;
  uint64_t lookup_proposals = 0;
  uint64_t lookup_accepted = 0;
  uint64_t lookup_steps = 0;
  uint64_t lookup_total_steps = 0;
  double lookup_hit_rate = 0.0;
  uint64_t lookup_index_bytes = 0;
  double lookup_work_ms = 0.0;
  // Ticket 14: MTP rollback recovery in force (0 = snapshot + replay, 1 = ping-pong + delta tape,
  // 0xFF = MTP off / not applicable) and what ARCJET_MTP_ROLLBACK asked for (same encoding; they
  // differ when `tape` was requested on a shape it cannot serve).
  uint32_t mtp_rollback_mode = 0xFFu;
  uint32_t mtp_rollback_requested = 0xFFu;
  /// SSD cold-tier prefix cache (ticket 16). `cached_prompt_tokens` already includes
  /// `ssd.cached_tokens` (tokens of the last request restored from SSD).
  SsdCacheStats ssd{};
  SlotStats slots{};
  // Grammar-guarded tool calls (ticket 19), per request.
  uint64_t grammar_redraws = 0;           // tokens refused by the guard and redrawn under the mask
  uint64_t grammar_forced_steps = 0;      // speculative steps drafted from grammar-forced tokens
  uint64_t grammar_forced_proposals = 0;  // grammar-forced draft tokens proposed
  uint64_t grammar_forced_accepted = 0;   // grammar-forced draft tokens accepted by verify
  DraftProviderStats draft_provider{};
};

/// Ticket 55 (v1.4): Active v1.4 optimization & runtime binding telemetry reported on `/health.v14`.
struct V14RuntimeTelemetry {
  std::string kv_quant_mode = "fp16";     // "fp16", "q8_g32", "nvfp4"
  std::string kv_binding = "contiguous";  // "contiguous" or "paged_mutable"
  bool hi4_lo4_lm_head = false;
  bool hadamard_w4 = false;
  bool qk_smooth_fold = false;
  bool io_uring_weights = false;
  bool dual_pivot_sampling = false;
  bool cb_events = false;
};

/// Coarse request-boundary session contract used strictly by `arcjet-server`.
/// NEVER called inside layer or kernel hot loops.
class InferenceEngine {
 public:
  virtual ~InferenceEngine() = default;

  virtual Result<void> load(const LoadOptions& opts) = 0;
  /// Ticket 31: cheap check that `opts.model_path` could be loaded (file readable, header and
  /// checksums valid, right architecture). It must not allocate device memory and must not touch the
  /// currently loaded model. The server runs it BEFORE unloading the running model, so a typo or a
  /// truncated file costs nothing. Default: no check.
  virtual Result<void> validate_model(const LoadOptions& opts) {
    (void)opts;
    return Result<void>::Ok();
  }
  /// Ticket 31: release the loaded model completely (device memory, pinned/mapped host memory, SSD
  /// cache handle, RAM prefix checkpoints, per-request state) so `load()` can be called again with
  /// another model. Idempotent: unloading an unloaded engine is Ok. Returns UNSUPPORTED when the
  /// engine cannot switch models (the server then refuses every swap before doing anything).
  virtual Result<void> unload() {
    return Result<void>::Err(ErrorCode::UNSUPPORTED, "this engine cannot unload its model");
  }
  /// Ticket 43: fast in-place weight swap when the loaded model and `opts.model_path` share
  /// identical architecture, context, Engram, and arena geometry, preserving resident Engram and
  /// KV/scratch/MTP USM_Device arenas. Returns UNSUPPORTED when ineligible (the server then falls
  /// back to `unload()` -> `load()` -> `warmup()`).
  virtual Result<void> swap_model(const LoadOptions& opts) {
    (void)opts;
    return Result<void>::Err(ErrorCode::UNSUPPORTED, "in-place model swap not supported");
  }
  virtual Result<void> prefill(const std::vector<uint32_t>& tokens) = 0;
  /// Prefill `tokens`, reusing any matching cached prefix KV + recurrent state.
  /// `checkpoint_hints` are optional token-offset boundaries (e.g. end of system prompt or
  /// prior turn boundaries) where the engine should snapshot recurrent state for future reuse.
  virtual Result<void> prefill_cached(const std::vector<uint32_t>& tokens,
                                      const std::vector<uint32_t>& checkpoint_hints) {
    (void)checkpoint_hints;
    reset();
    return prefill(tokens);
  }
  /// Ticket 32a: `prefill_cached` plus the request's answer budget, so an engine with conversation
  /// slots can reserve `prompt + max_new_tokens` rows. Default: the budget is ignored.
  virtual Result<void> prefill_cached_with_budget(const std::vector<uint32_t>& tokens,
                                                  const std::vector<uint32_t>& checkpoint_hints,
                                                  uint32_t max_new_tokens) {
    (void)max_new_tokens;
    return prefill_cached(tokens, checkpoint_hints);
  }
  // ---- Ticket 32b: several requests in flight, interleaved by the server's scheduler ----
  /// How many requests may be in flight at once. 1 = the server serializes whole requests (the
  /// pre-32b behaviour; engines without the calls below).
  virtual uint32_t max_concurrent_sequences() const { return 1u; }
  /// Make request `seq` (non-zero, chosen by the server) the one the engine serves now: the request
  /// that used the engine until now is parked when it is still in flight, and a parked `seq` is
  /// continued. A new id starts an empty request context. Every call for a request (prefill_*,
  /// decode_step, stats, on_request_complete) happens after `activate_sequence(seq)`.
  virtual Result<void> activate_sequence(uint64_t seq) {
    (void)seq;
    return Result<void>::Ok();
  }
  /// Request `seq` is over (finished, failed or cancelled; whether active or parked): forget its context.
  /// Its conversation stays cached (an idle slot). Never needs `seq` to be active.
  virtual void end_sequence(uint64_t seq) { (void)seq; }
  // ---- V07: requests with pictures. Never called for a text request. ----
  /// Why this engine cannot take pictures now, or an empty string when it can. Asked before the
  /// pictures are encoded; changes nothing.
  virtual std::string picture_refusal() const { return "this engine cannot take pictures"; }
  /// The pictures of the active sequence's next `prefill_begin`, which consumes them whatever it
  /// returns: set them again before a retry. Spans are absolute token positions in that prompt.
  virtual Result<void> set_next_request_vision(const vision::VisionInput& pictures) {
    (void)pictures;
    return Result<void>::Err(ErrorCode::UNSUPPORTED, "this engine cannot take pictures");
  }
  /// Chunked prefill: place the request and restore its cached prefix. Returns the prompt tokens still
  /// to read (0 = done). UNAVAILABLE: no room right now while other requests are in flight (retry
  /// after one ends; nothing changed). Default: the whole prefill in one call.
  virtual Result<uint32_t> prefill_begin(const std::vector<uint32_t>& tokens,
                                         const std::vector<uint32_t>& checkpoint_hints,
                                         uint32_t max_new_tokens) {
    auto r = prefill_cached_with_budget(tokens, checkpoint_hints, max_new_tokens);
    if (!r.ok()) return Result<uint32_t>::Err(r.error(), r.message());
    return Result<uint32_t>::Ok(0u);
  }
  /// Reads the next chunk (the scheduler may run other requests in between). Returns the tokens still
  /// to read; 0 = done (the first `decode_step` may follow).
  virtual Result<uint32_t> prefill_continue() { return Result<uint32_t>::Ok(0u); }
  /// Tokens one `prefill_continue` reads at most (scheduler estimate for the short-prompt boost).
  virtual uint32_t prefill_chunk_tokens() const { return 1024u; }
  /// v1.9: Optional scheduler cap on tokens processed per `prefill_continue()` chunk (`0` = uncapped
  /// engine default for solo prefill; e.g. `<= 512` when `>= 2` decoders wait).
  virtual void set_prefill_chunk_cap(uint32_t max_tokens) noexcept { (void)max_tokens; }

  virtual Result<uint32_t> decode_step(const GenerationRequest& req) = 0;

  /// Ticket 02 (v1.6): number of verified tokens already committed and still buffered on the host
  /// for `seq_id` (an MTP speculative burst awaiting delivery). The HTTP handler keeps the
  /// scheduler turn until this reaches 0 so a concurrent peer cannot park the sequence mid-burst.
  virtual uint32_t pending_burst_tokens(uint64_t seq_id) const {
    (void)seq_id;
    return 0u;
  }

  // ---- Ticket 32c/32d: batched decode across concurrent sequences ----
  /// Maximum number of sequences `decode_batch` can advance in one GPU step (1 = no batched decode).
  virtual uint32_t max_batch_decode_size() const { return 1u; }
  struct BatchDecodeItem {
    uint64_t seq_id = 0;
    const GenerationRequest* req = nullptr;
    bool allow_speculation = true;  // Ticket 04 (v1.7): false when scheduler picks BatchedNoDraft (K=0)
  };
  struct BatchDecodeResult {
    Result<uint32_t> token = Result<uint32_t>::Err(ErrorCode::INTERNAL_ERROR, "unset");
    bool ran_gpu_batch = false;    // true if this row ran inside a multi-row GPU batched step
    uint32_t emitted_tokens = 1u;  // total verified tokens produced for this sequence by this GPU step (0 on host drain of already-accounted batch tokens)
    std::vector<uint32_t> burst_tokens;  // optional full speculative burst (`tokens[0..emitted-1]`); empty => single `token`
    bool verify_replayed = false;  // Ticket 04 (v1.7): true if cached mutable verify graph replayed
    bool verify_rebuilt = false;   // Ticket 04 (v1.7): true if mutable verify graph rebuilt
  };
  /// Advance `count` (1..max_batch_decode_size()) active decoding sequences by 1 token. Sequences with
  /// host-buffered MTP tokens or unsampled post-prefill logits are served on the host; the rest run
  /// together in one GPU batched decode step (each with its own sampling params, RNG and grammar guard).
  virtual Result<void> decode_batch(const BatchDecodeItem* items,
                                    uint32_t count,
                                    BatchDecodeResult* out) {
    if (items == nullptr || out == nullptr || count == 0u) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "decode_batch: empty");
    }
    for (uint32_t i = 0; i < count; ++i) {
      auto ar = activate_sequence(items[i].seq_id);
      if (!ar.ok()) {
        out[i].token = Result<uint32_t>::Err(ar.error(), ar.message());
        out[i].ran_gpu_batch = false;
        continue;
      }
      out[i].token = decode_step(*items[i].req);
      out[i].ran_gpu_batch = false;
    }
    return Result<void>::Ok();
  }
  struct BatchDecodeBurstResult {
    std::vector<uint32_t> tokens;
    Result<void> status = Result<void>::Ok();
    bool ran_gpu_batch = false;
    bool verify_replayed = false;
    bool verify_rebuilt = false;
  };
  /// Ticket 50 (v1.4): lock-step burst-draining API for Wave 2 (`T54`). Default implementation
  /// delegates cleanly to `decode_batch` and emits 1 token per sequence.
  virtual Result<void> decode_batch_burst(const BatchDecodeItem* items,
                                          uint32_t count,
                                          BatchDecodeBurstResult* out) {
    if (items == nullptr || out == nullptr || count == 0u) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "decode_batch_burst: empty");
    }
    std::vector<BatchDecodeResult> single(count);
    auto br = decode_batch(items, count, single.data());
    if (!br.ok()) return br;
    for (uint32_t i = 0u; i < count; ++i) {
      out[i].ran_gpu_batch = single[i].ran_gpu_batch;
      out[i].verify_replayed = single[i].verify_replayed;
      out[i].verify_rebuilt = single[i].verify_rebuilt;
      out[i].tokens.clear();
      if (single[i].token.ok()) {
        out[i].tokens.push_back(single[i].token.value());
        out[i].status = Result<void>::Ok();
      } else {
        out[i].status = Result<void>::Err(single[i].token.error(), single[i].token.message());
      }
    }
    return Result<void>::Ok();
  }
  /// Ticket 32d: if `seq_id` is greedy and currently has a hot wide copy-block match, returns its
  /// expected solo throughput (tokens/ms); otherwise 0.0. Pure host check (no GPU work).
  virtual double sequence_copy_hot_rate(uint64_t seq_id, const GenerationRequest& req) {
    (void)seq_id;
    (void)req;
    return 0.0;
  }
  /// Track D (T36): optional per-request context cap (e.g. 204,800 for `:200k` or 524,288 for
  /// `:500k`; 0 = engine default), clamped to the engine's configured context length. Scoped to the
  /// currently active sequence (after `activate_sequence`) and applied to its `prefill_begin`.
  virtual void set_next_request_context_cap(uint32_t max_context_tokens) {
    (void)max_context_tokens;
  }
  /// Called once after a request's final response bytes were sent (still under the engine
  /// lock). Engines use it for off-the-critical-path work such as persisting the prefix cache.
  virtual void on_request_complete() {}
  /// Ticket 32a: work the engine wants to do when no request is waiting (the server calls
  /// `run_idle_work` under the engine lock after about a second without requests).
  virtual bool idle_work_pending() const { return false; }
  virtual void run_idle_work() {}
  /// Ticket 43: optional preemption predicate polled between streamed SSD prefix-cache blocks
  /// during `run_idle_work()`, plus lock-free notification when a new generation request arrives.
  virtual void set_idle_abort_callback(std::function<bool()> should_abort) {
    (void)should_abort;
  }
  virtual void notify_incoming_request() noexcept {}
  /// Ticket 50 (v1.4): optional AgSpec workspace suffix ingestion and corpus persistence hooks.
  virtual void ingest_suffix_tokens(const uint32_t* /*tokens*/, size_t /*count*/) {}
  /// v1.9: Index a workspace document together with AgSpec shadow projections (JSON-escaped,
  /// `+`/`-`/` ` unified-diff lines, clean code) into the global suffix corpus. Returns total
  /// tokens indexed (raw + shadow spans). Default encodes and publishes raw text only.
  virtual uint64_t ingest_workspace_document_with_shadows(
      std::string_view raw_text,
      const std::function<bool(std::string_view, std::vector<uint32_t>*)>& encode_fn) {
    if (raw_text.empty() || !encode_fn) return 0ULL;
    std::vector<uint32_t> toks;
    if (!encode_fn(raw_text, &toks) || toks.empty()) return 0ULL;
    ingest_suffix_tokens(toks.data(), toks.size());
    return static_cast<uint64_t>(toks.size());
  }
  virtual bool save_suffix_corpus(const std::string& /*path*/) const { return false; }
  virtual bool load_suffix_corpus(const std::string& /*path*/) { return false; }
  virtual void reset() = 0;
  virtual EngineStats stats() const = 0;
  /// Ticket 55 (v1.4): Active v1.4 runtime telemetry reported on `/health.v14`.
  virtual V14RuntimeTelemetry v14_telemetry() const { return V14RuntimeTelemetry{}; }
};

}  // namespace arcjet
