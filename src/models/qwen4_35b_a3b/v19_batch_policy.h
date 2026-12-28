#pragma once

// v1.9 Ticket 03: Pure-host deep policies for crash-proof B=12 batched decode,
// dual-tier M=5..16 MoE dispatch, and phase-locked DFlash2 confidence truncation.
//
// Zero GPU dependencies, zero heap allocations in hot methods, zero Qwen4 runtime/kernel
// dependencies (pure C++20 standard library). Wave 2 T06 wires these policies into
// `Qwen4MtpRunner`, `Qwen4Runner`, and `/health` telemetry.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace arcjet::models::qwen4::v19 {

/// Maximum concurrent rows in v1.9 batched decode (`B=4 -> 12`, ADR-0008).
inline constexpr uint32_t kV19MaxBatchRows = 12u;

/// Maximum routed experts in Qwen4-35B-A3B MoE layers (fixed stack capacity, zero heap allocs).
inline constexpr uint32_t kV19MaxExperts = 256u;

/// Default token-count cutoff separating single-pass SIMT (`cnt <= 7`) from `m16` XMX/DPAS
/// (`cnt >= 8`) in dual-tier MoE routed-expert union dispatch.
inline constexpr uint32_t kV19DefaultMoeDenseThreshold = 7u;

/// Maximum DFlash2 block draft proposals (`block_size = 8` -> anchor + 7 drafts, M <= 8).
inline constexpr uint32_t kV19Dflash2MaxDrafts = 7u;

// ============================================================================
// 1. CanonicalBatchedKey & canonicalize_batch_rows (Permutation + ABA-Gen Safe)
// ============================================================================

/// Per-row input fields describing one stream participating in a batched decode graph.
struct BatchedRowKeyInput {
  uint32_t slot_base = 0u;
  const void* rec = nullptr;
  uint64_t rec_gen = 0ULL;  ///< Monotonic allocation generation from `ParkedDevGenerationTracker`
  const void* h_backbone = nullptr;
  uint8_t mask = 0u;
  uint8_t mtp_kv = 0u;
  uint8_t mrope = 0u;       ///< 1 when row uses 3-axis M-RoPE kernels (picture conversation)
};

/// Slot-sorted, ABA-safe cache key for pre-recorded batched decode command lists (`M = 1..12`).
///
/// Equality strictly compares `rec_gen[i]` in addition to `rec[i]` so recycled `USM_Device`
/// virtual addresses after `free_parked()` + `park_sequence()` NEVER collide with a stale
/// command list holding a freed `NEO::GraphicsAllocation*` handle.
struct CanonicalBatchedKey {
  uint32_t M = 0u;
  uint32_t dispatch_flags = 0u;
  uint32_t head_k2 = 0u;
  std::array<uint32_t, kV19MaxBatchRows> slot_base{};
  std::array<const void*, kV19MaxBatchRows> rec{};
  std::array<uint64_t, kV19MaxBatchRows> rec_gen{};
  std::array<const void*, kV19MaxBatchRows> h_backbone{};
  std::array<uint8_t, kV19MaxBatchRows> mask{};
  std::array<uint8_t, kV19MaxBatchRows> mtp_kv{};
  std::array<uint8_t, kV19MaxBatchRows> mrope{};

  bool operator==(const CanonicalBatchedKey& o) const noexcept {
    if (M != o.M || dispatch_flags != o.dispatch_flags || head_k2 != o.head_k2) {
      return false;
    }
    const uint32_t count = (M <= kV19MaxBatchRows) ? M : kV19MaxBatchRows;
    for (uint32_t i = 0u; i < count; ++i) {
      if (slot_base[i] != o.slot_base[i] || rec[i] != o.rec[i] || rec_gen[i] != o.rec_gen[i] ||
          h_backbone[i] != o.h_backbone[i] || mask[i] != o.mask[i] || mtp_kv[i] != o.mtp_kv[i] ||
          mrope[i] != o.mrope[i]) {
        return false;
      }
    }
    return true;
  }

  bool operator!=(const CanonicalBatchedKey& o) const noexcept { return !(*this == o); }

  /// Returns true iff any active row `[0..M)` references `dev` (as `rec` or `h_backbone`).
  /// Used by `free_parked()` to `.shutdown()` every cached graph referencing `dev` BEFORE
  /// calling `zeMemFree(dev)`.
  bool references_dev(const void* dev) const noexcept {
    if (dev == nullptr) return false;
    const uint32_t count = (M <= kV19MaxBatchRows) ? M : kV19MaxBatchRows;
    for (uint32_t i = 0u; i < count; ++i) {
      if (rec[i] == dev || h_backbone[i] == dev) return true;
    }
    return false;
  }
};

/// Result of canonicalizing `M` caller-ordered batch rows into a deterministic sorted key plus
/// bidirectional permutation maps (`canon_to_orig` / `orig_to_canon`).
struct CanonicalBatchMap {
  CanonicalBatchedKey key{};
  std::array<uint32_t, kV19MaxBatchRows> canon_to_orig{};
  std::array<uint32_t, kV19MaxBatchRows> orig_to_canon{};
  bool valid = false;
};

namespace detail {

inline bool row_input_less(const BatchedRowKeyInput& a,
                           uint32_t idx_a,
                           const BatchedRowKeyInput& b,
                           uint32_t idx_b) noexcept {
  if (a.slot_base != b.slot_base) return a.slot_base < b.slot_base;
  if (a.rec_gen != b.rec_gen) return a.rec_gen < b.rec_gen;
  const uintptr_t ra = reinterpret_cast<uintptr_t>(a.rec);
  const uintptr_t rb = reinterpret_cast<uintptr_t>(b.rec);
  if (ra != rb) return ra < rb;
  const uintptr_t ha = reinterpret_cast<uintptr_t>(a.h_backbone);
  const uintptr_t hb = reinterpret_cast<uintptr_t>(b.h_backbone);
  if (ha != hb) return ha < hb;
  if (a.mask != b.mask) return a.mask < b.mask;
  if (a.mtp_kv != b.mtp_kv) return a.mtp_kv < b.mtp_kv;
  if (a.mrope != b.mrope) return a.mrope < b.mrope;
  return idx_a < idx_b;
}

constexpr bool is_finite_double(double x) noexcept {
  return x >= -std::numeric_limits<double>::max() && x <= std::numeric_limits<double>::max();
}

constexpr double clamp_prob_unit(double p) noexcept {
  if (!is_finite_double(p) || p <= 0.0) return 0.0;
  if (p >= 1.0) return 1.0;
  return p;
}

}  // namespace detail

/// Sort `M` batch rows (`1 <= M <= 12`) into canonical order by `(slot_base, rec_gen, rec_ptr)`
/// so any permutation of the same active agent set hits the identical cached command list.
/// Zero heap allocations.
inline CanonicalBatchMap canonicalize_batch_rows(const BatchedRowKeyInput* rows,
                                                 uint32_t M,
                                                 uint32_t dispatch_flags = 0u,
                                                 uint32_t head_k2 = 0u) noexcept {
  CanonicalBatchMap out{};
  if (rows == nullptr || M == 0u || M > kV19MaxBatchRows) {
    return out;
  }

  std::array<uint32_t, kV19MaxBatchRows> order{};
  for (uint32_t i = 0u; i < M; ++i) order[i] = i;

  // Insertion sort over M <= 12 rows: deterministic, branch-light, zero allocations.
  for (uint32_t i = 1u; i < M; ++i) {
    const uint32_t cur = order[i];
    uint32_t j = i;
    while (j > 0u && detail::row_input_less(rows[cur], cur, rows[order[j - 1u]], order[j - 1u])) {
      order[j] = order[j - 1u];
      --j;
    }
    order[j] = cur;
  }

  out.key.M = M;
  out.key.dispatch_flags = dispatch_flags;
  out.key.head_k2 = head_k2;
  for (uint32_t c = 0u; c < M; ++c) {
    const uint32_t orig = order[c];
    out.canon_to_orig[c] = orig;
    out.orig_to_canon[orig] = c;
    out.key.slot_base[c] = rows[orig].slot_base;
    out.key.rec[c] = rows[orig].rec;
    out.key.rec_gen[c] = rows[orig].rec_gen;
    out.key.h_backbone[c] = rows[orig].h_backbone;
    out.key.mask[c] = rows[orig].mask;
    out.key.mtp_kv[c] = rows[orig].mtp_kv;
    out.key.mrope[c] = rows[orig].mrope;
  }
  out.valid = true;
  return out;
}

// ============================================================================
// 2. BatchedGraphLruPolicy (Fixed 8-Way LRU + Pre-zeMemFree Dev Scrubbing)
// ============================================================================

/// Fixed-capacity 8-way LRU cache policy for pre-recorded batched decode graphs keyed by
/// `CanonicalBatchedKey`. Zero heap allocations.
class BatchedGraphLruPolicy {
 public:
  static constexpr uint32_t kCapacity = 8u;

  struct LookupResult {
    uint32_t entry_idx = 0u;
    bool hit = false;
    bool evicted_dirty = false;
  };

  explicit BatchedGraphLruPolicy(uint32_t ways = kCapacity) noexcept { set_capacity(ways); }

  void set_capacity(uint32_t ways) noexcept {
    if (ways == 0u) ways = 1u;
    if (ways > kCapacity) ways = kCapacity;
    if (ways != ways_) {
      invalidate_all();
      ways_ = ways;
    }
  }

  uint32_t capacity() const noexcept { return ways_; }

  /// Look up `key` or allocate an LRU slot. On a miss, an invalid slot is preferred (`evicted_dirty
  /// == false`); if all `ways_` slots are occupied, the least-recently-used slot is replaced
  /// (`evicted_dirty == true`).
  LookupResult lookup_or_allocate(const CanonicalBatchedKey& key) noexcept {
    LookupResult res{};
    if (key.M == 0u || key.M > kV19MaxBatchRows) {
      return res;
    }

    // 1. Check resident entries for an exact ABA-safe match.
    for (uint32_t i = 0u; i < ways_; ++i) {
      if (entries_[i].valid && entries_[i].key == key) {
        entries_[i].last_touch = ++clock_;
        ++hits_;
        res.entry_idx = i;
        res.hit = true;
        res.evicted_dirty = false;
        return res;
      }
    }

    // 2. Miss: claim first invalid slot if available, otherwise evict oldest LRU slot.
    ++misses_;
    uint32_t victim = ways_;
    for (uint32_t i = 0u; i < ways_; ++i) {
      if (!entries_[i].valid) {
        victim = i;
        break;
      }
    }
    bool evicted = false;
    if (victim == ways_) {
      victim = 0u;
      uint64_t oldest = entries_[0].last_touch;
      for (uint32_t i = 1u; i < ways_; ++i) {
        if (entries_[i].last_touch < oldest) {
          oldest = entries_[i].last_touch;
          victim = i;
        }
      }
      evicted = true;
      ++evictions_;
    }

    entries_[victim].key = key;
    entries_[victim].last_touch = ++clock_;
    entries_[victim].valid = true;
    res.entry_idx = victim;
    res.hit = false;
    res.evicted_dirty = evicted;
    return res;
  }

  /// Mark a single slot invalid (e.g., if recording the command list for that slot failed).
  void mark_invalid(uint32_t entry_idx) noexcept {
    if (entry_idx >= ways_) return;
    entries_[entry_idx].valid = false;
    entries_[entry_idx].key = CanonicalBatchedKey{};
    entries_[entry_idx].last_touch = 0ULL;
  }

  /// Count how many currently valid LRU slots reference `dev` (read-only).
  uint32_t count_for_dev(const void* dev) const noexcept {
    if (dev == nullptr) return 0u;
    uint32_t count = 0u;
    for (uint32_t i = 0u; i < ways_; ++i) {
      if (entries_[i].valid && entries_[i].key.references_dev(dev)) ++count;
    }
    return count;
  }

  /// Invalidate up to `max_out` slots whose key references `dev` and write their exact indices
  /// into `out_indices` so the caller can `.shutdown()` every returned command list BEFORE
  /// `zeMemFree(dev)`. NEVER clears a slot whose index could not be written into `out_indices`,
  /// preventing silent Level Zero handle leaks when `max_out < kCapacity` (callers with smaller
  /// buffers may drain in a loop until this returns 0).
  uint32_t invalidate_for_dev(const void* dev,
                              uint32_t* out_indices,
                              uint32_t max_out) noexcept {
    if (dev == nullptr || out_indices == nullptr || max_out == 0u) return 0u;
    uint32_t written = 0u;
    for (uint32_t i = 0u; i < ways_; ++i) {
      if (entries_[i].valid && entries_[i].key.references_dev(dev)) {
        if (written >= max_out) break;
        out_indices[written++] = i;
        entries_[i].valid = false;
        entries_[i].key = CanonicalBatchedKey{};
        entries_[i].last_touch = 0ULL;
        ++dev_invalidations_;
      }
    }
    return written;
  }

  /// Clear all resident slots without resetting cumulative telemetry counters.
  void invalidate_all() noexcept {
    for (uint32_t i = 0u; i < kCapacity; ++i) {
      entries_[i].valid = false;
      entries_[i].key = CanonicalBatchedKey{};
      entries_[i].last_touch = 0ULL;
    }
  }

  bool is_valid(uint32_t entry_idx) const noexcept {
    return (entry_idx < ways_) && entries_[entry_idx].valid;
  }

  const CanonicalBatchedKey& entry_key(uint32_t entry_idx) const noexcept {
    static const CanonicalBatchedKey kEmpty{};
    return (entry_idx < ways_) ? entries_[entry_idx].key : kEmpty;
  }

  uint32_t live_count() const noexcept {
    uint32_t n = 0u;
    for (uint32_t i = 0u; i < ways_; ++i) {
      if (entries_[i].valid) ++n;
    }
    return n;
  }

  uint64_t hits() const noexcept { return hits_; }
  uint64_t misses() const noexcept { return misses_; }
  uint64_t evictions() const noexcept { return evictions_; }
  uint64_t dev_invalidations() const noexcept { return dev_invalidations_; }

  void reset_counters() noexcept {
    hits_ = 0ULL;
    misses_ = 0ULL;
    evictions_ = 0ULL;
    dev_invalidations_ = 0ULL;
  }

 private:
  struct Entry {
    CanonicalBatchedKey key{};
    uint64_t last_touch = 0ULL;
    bool valid = false;
  };

  uint32_t ways_ = kCapacity;
  uint64_t clock_ = 0ULL;
  uint64_t hits_ = 0ULL;
  uint64_t misses_ = 0ULL;
  uint64_t evictions_ = 0ULL;
  uint64_t dev_invalidations_ = 0ULL;
  std::array<Entry, kCapacity> entries_{};
};

// ============================================================================
// 3. DualTierMoeSplitPlan & partition_moe_expert_tiers (cnt <= 7 SIMT vs >= 8 XMX)
// ============================================================================

/// Zero-allocation partition of active unique routed experts into sparse (`cnt <= threshold`,
/// routed to single-pass coalesced SIMT) and dense (`cnt > threshold`, routed to `m16` XMX/DPAS).
struct DualTierMoeSplitPlan {
  std::array<uint32_t, kV19MaxExperts> sparse_indices{};
  std::array<uint32_t, kV19MaxExperts> dense_indices{};
  uint32_t sparse_count = 0u;
  uint32_t dense_count = 0u;
  uint32_t total_sparse_tokens = 0u;
  uint32_t total_dense_tokens = 0u;
  uint32_t threshold = kV19DefaultMoeDenseThreshold;

  bool has_sparse() const noexcept { return sparse_count > 0u; }
  bool has_dense() const noexcept { return dense_count > 0u; }
};

/// Partition `unique_count` active experts (`<= 256`) using per-expert token counts `counts[]`.
/// Experts with `counts[u] == 0` are skipped; `1..sparse_max_tokens` go to `sparse_indices`;
/// `> sparse_max_tokens` (default `>= 8`) go to `dense_indices`. Zero heap allocations.
inline DualTierMoeSplitPlan partition_moe_expert_tiers(
    uint32_t unique_count,
    const uint32_t* counts,
    uint32_t sparse_max_tokens = kV19DefaultMoeDenseThreshold) noexcept {
  DualTierMoeSplitPlan plan{};
  plan.threshold = sparse_max_tokens;
  if (counts == nullptr || unique_count == 0u) {
    return plan;
  }
  const uint32_t n = (unique_count <= kV19MaxExperts) ? unique_count : kV19MaxExperts;
  for (uint32_t u = 0u; u < n; ++u) {
    const uint32_t c = counts[u];
    if (c == 0u) continue;
    if (c <= sparse_max_tokens) {
      plan.sparse_indices[plan.sparse_count++] = u;
      plan.total_sparse_tokens += c;
    } else {
      plan.dense_indices[plan.dense_count++] = u;
      plan.total_dense_tokens += c;
    }
  }
  return plan;
}

// ============================================================================
// 4. Dflash2PhasePolicy (<think> Lock, 0-Step Instant Snap, Confidence Truncation)
// ============================================================================

/// Configuration for `Dflash2PhasePolicy`, anchored to measured `arl-h` verify step latencies.
struct Dflash2PhaseConfig {
  /// Measured Arrow Lake-P Arc Pro 140T (`arl-h`) verify step latencies (ms) for M = 0..8 rows
  /// (index 0 unused; M = k + 1).
  std::array<double, kV19Dflash2MaxDrafts + 2u> verify_ms = {
      0.0, 43.0, 52.0, 61.0, 70.0, 82.0, 92.0, 104.0, 115.0};
  /// Fixed DFlash2 block draft overhead (ms) amortized across the proposed block.
  double draft_ms = 6.5;
  /// Optional calibration multiplier in (0, 1] applied to `top1_probs` when inputs come from a
  /// top-K (`K = selector_top_k = 16`) relative softmax rather than full-vocab softmax.
  /// Defaults to `1.0` (exact probabilities); may be tuned from live `arl-h` acceptance curves.
  double confidence_scale = 1.0;
  /// Emitted tokens (`1 + accepted`) at or below this count as a low-acceptance DFlash2 step.
  uint32_t low_accept_emitted_max = 2u;
  /// Consecutive low-acceptance DFlash2 steps inside the SAME non-think phase before cooldown.
  uint32_t low_accept_streak_limit = 2u;
  /// Number of MTP steps to cool down before retrying DFlash2 in the same non-think phase.
  uint32_t cooldown_steps = 12u;
};

/// Result of pre-verify adaptive confidence truncation (`M = 8 -> M* in {2..8}`).
struct Dflash2TruncationPlan {
  uint32_t k = 0u;               ///< Optimal draft count in [0..got]
  uint32_t verify_rows = 1u;     ///< Optimal verify width M* = k + 1
  double expected_tokens = 1.0;  ///< E[accepted(k)] = 1 + sum_{j=1..k} prod_{i=1..j} p_i
  double step_ms = 0.0;          ///< draft_ms + verify_ms[k + 1]
  double tok_per_ms = 0.0;       ///< expected_tokens / step_ms
  bool truncated = false;        ///< true iff k < min(got, 7)
};

/// Phase-locked `DFlash2-Agent` `auto` controller & pre-verify confidence truncator.
///
/// Guarantees:
///   1. Strict `<think>` phase-lock: while `StreamPhase::Think` (`in_think == true`), ALWAYS
///      selects `Regime::Mtp` (zero DFlash2 probes inside reasoning!).
///   2. 0-step instant snap: transitioning out of `Think` (`</think>`) OR transitioning from
///      `PostThinkProse` -> `CodeOrTool` (`<tool_call>` / code fence / unified diff) automatically
///      clears intra-phase cooldown and switches immediately to `Regime::Dflash2` on step 0.
///   3. Pre-verify confidence truncation: chooses `k* in {1..got}` maximizing
///      `E[accepted(k)] / (draft_ms + verify_ms[k + 1])` so sharp confidence drops truncate
///      `M=8 (115 ms) -> M=3..4 (61..70 ms)` with zero quality loss.
class Dflash2PhasePolicy {
 public:
  enum class Regime : uint8_t {
    Mtp = 0,
    Dflash2 = 1,
  };

  /// 3-state generation stream phase for automatic phase-boundary cooldown clearing.
  enum class StreamPhase : uint8_t {
    Think = 0,
    PostThinkProse = 1,
    CodeOrTool = 2,
  };

  explicit Dflash2PhasePolicy(const Dflash2PhaseConfig& cfg = Dflash2PhaseConfig{}) noexcept
      : cfg_(cfg) {}

  void set_config(const Dflash2PhaseConfig& cfg) noexcept { cfg_ = cfg; }
  const Dflash2PhaseConfig& config() const noexcept { return cfg_; }

  void reset() noexcept {
    cooldown_remaining_ = 0u;
    low_accept_streak_ = 0u;
    has_last_phase_ = false;
    last_phase_ = StreamPhase::Think;
    was_plain_cold_chat_ = false;
  }

  /// Clear intra-phase cooldown immediately (e.g., manual phase boundary hint).
  void on_phase_boundary() noexcept {
    cooldown_remaining_ = 0u;
    low_accept_streak_ = 0u;
  }

  /// Select the neural drafter arm for the next step using the explicit 3-state `StreamPhase`.
  Regime select_regime(bool dflash2_available, StreamPhase phase) noexcept {
    if (!dflash2_available) {
      has_last_phase_ = true;
      last_phase_ = phase;
      was_plain_cold_chat_ = false;
      return Regime::Mtp;
    }

    // 1. Strict <think> lock: NEVER probe DFlash2 inside <think>.
    if (phase == StreamPhase::Think) {
      has_last_phase_ = true;
      last_phase_ = StreamPhase::Think;
      was_plain_cold_chat_ = false;
      return Regime::Mtp;
    }

    // 2. 0-step instant snap on </think> close (Think -> PostThinkProse/CodeOrTool), on opening
    //    CodeOrTool from PostThinkProse, or on leaving cold plain chat: clear stale cooldown!
    const bool leaving_think = !has_last_phase_ || (last_phase_ == StreamPhase::Think);
    const bool entering_code_or_tool =
        (phase == StreamPhase::CodeOrTool) && (last_phase_ != StreamPhase::CodeOrTool);
    if (leaving_think || entering_code_or_tool || was_plain_cold_chat_) {
      cooldown_remaining_ = 0u;
      low_accept_streak_ = 0u;
    }
    has_last_phase_ = true;
    last_phase_ = phase;
    was_plain_cold_chat_ = false;

    if (cooldown_remaining_ > 0u) {
      --cooldown_remaining_;
      return Regime::Mtp;
    }
    return Regime::Dflash2;
  }

  /// Convenience bool wrapper for callers distinguishing `<think>`, plain cold prose, and
  /// structured / post-`</think>` phases.
  Regime select_regime(bool dflash2_available,
                       bool in_think,
                       bool structured_or_post_think) noexcept {
    if (in_think) {
      return select_regime(dflash2_available, StreamPhase::Think);
    }
    if (!structured_or_post_think) {
      // Plain cold prose outside <think> without structure stays safely on blk.40 MTP.
      was_plain_cold_chat_ = true;
      has_last_phase_ = true;
      last_phase_ = StreamPhase::PostThinkProse;
      return Regime::Mtp;
    }
    return select_regime(dflash2_available, StreamPhase::CodeOrTool);
  }

  /// Observe one completed DFlash2 step's emitted token count (`1 + accepted`) for intra-phase
  /// low-acceptance cooldown gating.
  void observe_dflash2_outcome(uint32_t emitted_tokens) noexcept {
    if (emitted_tokens <= cfg_.low_accept_emitted_max) {
      ++low_accept_streak_;
      if (cfg_.low_accept_streak_limit > 0u &&
          low_accept_streak_ >= cfg_.low_accept_streak_limit) {
        cooldown_remaining_ = cfg_.cooldown_steps;
        low_accept_streak_ = 0u;
      }
    } else {
      low_accept_streak_ = 0u;
    }
  }

  /// Pure stateless pre-verify confidence truncation planner over `cfg`.
  static Dflash2TruncationPlan plan_truncation(const Dflash2PhaseConfig& cfg,
                                               const float* top1_probs,
                                               uint32_t got) noexcept {
    Dflash2TruncationPlan best{};
    const uint32_t capped = (got <= kV19Dflash2MaxDrafts) ? got : kV19Dflash2MaxDrafts;
    if (capped == 0u) {
      best.k = 0u;
      best.verify_rows = 1u;
      best.expected_tokens = 1.0;
      best.step_ms = cfg.verify_ms[1];
      best.tok_per_ms = (best.step_ms > 0.0) ? (1.0 / best.step_ms) : 0.0;
      best.truncated = false;
      return best;
    }
    if (top1_probs == nullptr) {
      // Without per-position probabilities, preserve the full proposed block cleanly.
      best.k = capped;
      best.verify_rows = capped + 1u;
      best.expected_tokens = 1.0 + static_cast<double>(capped);
      best.step_ms = cfg.draft_ms + cfg.verify_ms[capped + 1u];
      best.tok_per_ms = (best.step_ms > 0.0) ? (best.expected_tokens / best.step_ms) : 0.0;
      best.truncated = false;
      return best;
    }

    const double draft_ms = (detail::is_finite_double(cfg.draft_ms) && cfg.draft_ms >= 0.0)
                                ? cfg.draft_ms
                                : 0.0;
    const double conf_scale =
        (detail::is_finite_double(cfg.confidence_scale) && cfg.confidence_scale > 0.0)
            ? detail::clamp_prob_unit(cfg.confidence_scale)
            : 1.0;
    double survive = 1.0;
    double expected = 1.0;
    double best_rate = -1.0;

    for (uint32_t k = 1u; k <= capped; ++k) {
      const double pk =
          detail::clamp_prob_unit(static_cast<double>(top1_probs[k - 1u]) * conf_scale);
      survive *= pk;
      expected += survive;

      const double vms = cfg.verify_ms[k + 1u];
      const double step_ms = draft_ms + ((detail::is_finite_double(vms) && vms > 0.0) ? vms : 0.0);
      if (!(step_ms > 0.0)) continue;
      const double rate = expected / step_ms;
      // Strict `>` keeps the smaller (cheaper) k on exact ties.
      if (rate > best_rate) {
        best_rate = rate;
        best.k = k;
        best.verify_rows = k + 1u;
        best.expected_tokens = expected;
        best.step_ms = step_ms;
        best.tok_per_ms = rate;
      }
    }

    if (!(best_rate >= 0.0)) {
      best.k = 1u;
      best.verify_rows = 2u;
      best.expected_tokens = 1.0 + detail::clamp_prob_unit(static_cast<double>(top1_probs[0]));
      best.step_ms = draft_ms + cfg.verify_ms[2];
      best.tok_per_ms = (best.step_ms > 0.0) ? (best.expected_tokens / best.step_ms) : 0.0;
    }
    best.truncated = (best.k < capped);
    return best;
  }

  Dflash2TruncationPlan plan_truncation(const float* top1_probs, uint32_t got) const noexcept {
    return plan_truncation(cfg_, top1_probs, got);
  }

  /// Choose optimal truncated draft width `k* in {1..got}` (0 when `got == 0`) and record
  /// truncation telemetry when `k* < min(got, 7)`.
  uint32_t choose_truncated_k(const float* top1_probs, uint32_t got) noexcept {
    const Dflash2TruncationPlan plan = plan_truncation(cfg_, top1_probs, got);
    if (plan.truncated) {
      ++truncations_;
    }
    return plan.k;
  }

  uint32_t cooldown_remaining() const noexcept { return cooldown_remaining_; }
  uint32_t low_accept_streak() const noexcept { return low_accept_streak_; }
  uint64_t truncations() const noexcept { return truncations_; }
  void reset_counters() noexcept { truncations_ = 0ULL; }

 private:
  Dflash2PhaseConfig cfg_{};
  uint32_t cooldown_remaining_ = 0u;
  uint32_t low_accept_streak_ = 0u;
  bool has_last_phase_ = false;
  StreamPhase last_phase_ = StreamPhase::Think;
  bool was_plain_cold_chat_ = false;
  uint64_t truncations_ = 0ULL;
};

// ============================================================================
// 5. v2.1 SPEC-1: Cached Mutable commit_cl Key & ABA-Safe LRU Cache Policy
// ============================================================================

/// Structural key for cached mutable multi-agent `commit_cl` command lists.
/// Depends ONLY on `(M, flags, slot_base[i], row_offset[i], rec[i], rec_gen[i], h_backbone[i])`
/// -- completely independent of per-step `commit_n[i]`, `accepted_k[i]`, `dn_conv_pos`,
/// `engram_conv_pos`, and `zero_skipped_slot` / `skipped_pos` (all patched via mutable u32 args!).
struct BatchSpecCommitKey {
  uint32_t M = 0u;
  uint32_t flags = 0u;  // bit 0: use_ple, bit 1: dn_bf16
  std::array<uint32_t, kV19MaxBatchRows> slot_base{};
  std::array<uint32_t, kV19MaxBatchRows> row_offset{};
  std::array<const void*, kV19MaxBatchRows> rec{};
  std::array<uint64_t, kV19MaxBatchRows> rec_gen{};
  std::array<const void*, kV19MaxBatchRows> h_backbone{};

  bool operator==(const BatchSpecCommitKey& o) const noexcept {
    if (M != o.M || flags != o.flags) return false;
    const uint32_t n = (M <= kV19MaxBatchRows) ? M : kV19MaxBatchRows;
    for (uint32_t i = 0u; i < n; ++i) {
      if (slot_base[i] != o.slot_base[i] || row_offset[i] != o.row_offset[i] ||
          rec[i] != o.rec[i] || rec_gen[i] != o.rec_gen[i] || h_backbone[i] != o.h_backbone[i]) {
        return false;
      }
    }
    return true;
  }

  bool operator!=(const BatchSpecCommitKey& o) const noexcept { return !(*this == o); }

  bool references_dev(const void* dev) const noexcept {
    if (dev == nullptr) return false;
    const uint32_t n = (M <= kV19MaxBatchRows) ? M : kV19MaxBatchRows;
    for (uint32_t i = 0u; i < n; ++i) {
      if (rec[i] == dev || h_backbone[i] == dev) return true;
    }
    return false;
  }
};

/// 16-way ABA-safe LRU cache policy for cached mutable multi-agent `commit_cl` graphs.
class BatchSpecCommitLruPolicy {
 public:
  static constexpr uint32_t kCapacity = 16u;

  struct LookupResult {
    uint32_t entry_idx = 0u;
    bool hit = false;
    bool evicted_dirty = false;
  };

  LookupResult lookup_or_allocate(const BatchSpecCommitKey& key) noexcept {
    LookupResult res{};
    if (key.M == 0u || key.M > kV19MaxBatchRows) return res;

    for (uint32_t i = 0u; i < kCapacity; ++i) {
      if (entries_[i].valid && entries_[i].key == key) {
        entries_[i].last_touch = ++clock_;
        ++hits_;
        res.entry_idx = i;
        res.hit = true;
        return res;
      }
    }

    ++misses_;
    uint32_t victim = kCapacity;
    for (uint32_t i = 0u; i < kCapacity; ++i) {
      if (!entries_[i].valid) {
        victim = i;
        break;
      }
    }
    bool evicted = false;
    if (victim == kCapacity) {
      victim = 0u;
      for (uint32_t i = 1u; i < kCapacity; ++i) {
        if (entries_[i].last_touch < entries_[victim].last_touch) victim = i;
      }
      evicted = true;
      ++evictions_;
    }

    entries_[victim].valid = true;
    entries_[victim].key = key;
    entries_[victim].last_touch = ++clock_;
    res.entry_idx = victim;
    res.hit = false;
    res.evicted_dirty = evicted;
    return res;
  }

  void mark_invalid(uint32_t entry_idx) noexcept {
    if (entry_idx < kCapacity) {
      entries_[entry_idx] = Entry{};
    }
  }

  uint32_t invalidate_for_dev(const void* dev,
                              uint32_t* out_indices,
                              uint32_t max_out) noexcept {
    if (dev == nullptr || out_indices == nullptr || max_out == 0u) return 0u;
    uint32_t written = 0u;
    for (uint32_t i = 0u; i < kCapacity; ++i) {
      if (entries_[i].valid && entries_[i].key.references_dev(dev)) {
        if (written >= max_out) break;
        out_indices[written++] = i;
        entries_[i] = Entry{};
        ++dev_invalidations_;
      }
    }
    return written;
  }

  void invalidate_all() noexcept {
    for (auto& e : entries_) e = Entry{};
  }

  uint64_t hits() const noexcept { return hits_; }
  uint64_t misses() const noexcept { return misses_; }
  uint64_t evictions() const noexcept { return evictions_; }
  uint64_t dev_invalidations() const noexcept { return dev_invalidations_; }

 private:
  struct Entry {
    BatchSpecCommitKey key{};
    uint64_t last_touch = 0ULL;
    bool valid = false;
  };

  std::array<Entry, kCapacity> entries_{};
  uint64_t clock_ = 0ULL;
  uint64_t hits_ = 0ULL;
  uint64_t misses_ = 0ULL;
  uint64_t evictions_ = 0ULL;
  uint64_t dev_invalidations_ = 0ULL;
};

// ============================================================================
// 6. v2.1 SPEC-2: Compact Screened Candidate (K2 <= 128) Distribution Builder
// ============================================================================

/// Builds normalized filtered probabilities from compact screened `(cand_ids[0..count-1],
/// cand_logits[0..count-1])` pairs (`1 KB/row` for `K2 = 128`) applying descending `(logit, -id)`
/// sort, `top_k`, `min_p` (before `top_p`), and `top_p` nucleus truncation.
/// Matches full-vocab `build_filtered_probs_min_p` identically whenever `top_k in [1, count]`
/// and `min_p == 0.0f` (the exact `kGpuTwoLevelSampled` domain).
template <typename SparseProbT>
inline void build_filtered_probs_from_screened_candidates(
    const uint32_t* cand_ids,
    const float* cand_logits,
    uint32_t count,
    uint32_t vocab_size,
    float temperature,
    uint32_t top_k,
    float top_p,
    float min_p,
    std::vector<SparseProbT>& out) {
  out.clear();
  if (cand_ids == nullptr || cand_logits == nullptr || count == 0u || vocab_size == 0u) return;

  struct Cand {
    float val;
    uint32_t id;
  };
  std::vector<Cand> cands;
  cands.reserve(count);
  for (uint32_t i = 0u; i < count; ++i) {
    const uint32_t id = cand_ids[i];
    const float v = cand_logits[i];
    if (id >= vocab_size || !std::isfinite(v)) continue;
    cands.push_back(Cand{v, id});
  }
  if (cands.empty()) return;

  auto cmp = [](const Cand& a, const Cand& b) noexcept {
    return (a.val != b.val) ? (a.val > b.val) : (a.id < b.id);
  };
  std::sort(cands.begin(), cands.end(), cmp);

  // Deduplicate any repeated IDs (keep highest logit, already first after sort).
  size_t uniq = 0u;
  for (size_t i = 0u; i < cands.size(); ++i) {
    bool dup = false;
    for (size_t j = 0u; j < uniq; ++j) {
      if (cands[j].id == cands[i].id) {
        dup = true;
        break;
      }
    }
    if (!dup) cands[uniq++] = cands[i];
  }
  cands.resize(uniq);

  if (top_k > 0u && top_k < cands.size()) {
    cands.resize(top_k);
  }
  if (temperature <= 0.0f || top_k == 1u || top_p <= 0.0f || cands.size() == 1u) {
    out.push_back(SparseProbT{cands[0].id, 1.0f});
    return;
  }

  const float max_logit = cands[0].val;
  const float inv_t = 1.0f / temperature;
  const float min_p_clamped = std::clamp(min_p, 0.0f, 1.0f);
  const float min_p_thresh =
      (min_p_clamped > 0.0f) ? (max_logit + temperature * std::log(min_p_clamped))
                             : -std::numeric_limits<float>::infinity();

  std::vector<double> weights;
  weights.reserve(cands.size());
  double total_w = 0.0;
  for (size_t i = 0u; i < cands.size(); ++i) {
    if (i > 0u && cands[i].val < min_p_thresh) break;
    const double w = std::exp(static_cast<double>((cands[i].val - max_logit) * inv_t));
    weights.push_back(w);
    total_w += w;
  }
  if (weights.empty() || !(total_w > 0.0)) {
    out.push_back(SparseProbT{cands[0].id, 1.0f});
    return;
  }

  const double eff_top_p = (top_p < 1.0f) ? static_cast<double>(top_p) : 1.0;
  double keep_w = 0.0;
  size_t keep_n = 0u;
  for (size_t i = 0u; i < weights.size(); ++i) {
    keep_w += weights[i];
    keep_n = i + 1u;
    if (eff_top_p < 1.0 && (keep_w / total_w) >= eff_top_p) break;
  }

  out.reserve(keep_n);
  for (size_t i = 0u; i < keep_n; ++i) {
    out.push_back(SparseProbT{cands[i].id, static_cast<float>(weights[i] / keep_w)});
  }
}

/// Exact QSA sparse-indexer regime predicate matching `run_qsa_slice` in `runner_slots.cpp`:
/// returns true iff `(pos0 + T)` crosses into the masked sparse-indexer regime (`> indexer_budget`).
/// Must be hashed into both `row_set_sig` (using `actual_T`) and `verify_sig` (using `verify_T`)
/// so short-context graphs recorded without `qsa_indexer_scores` NEVER replay past `indexer_budget`.
inline bool qsa_verify_uses_indexer_mask(uint32_t pos0,
                                         uint32_t T,
                                         uint32_t kpool,
                                         uint32_t indexer_budget) noexcept {
  const uint32_t kp = (kpool > 0u) ? kpool : 4u;
  return ((pos0 + T) / kp) > (indexer_budget / kp);
}

}  // namespace arcjet::models::qwen4::v19
