#pragma once

// Ticket 25: wide copy-block verify for prompt lookup.
//
// Pure host-side policy (no GPU, no I/O): which block length to verify in ONE pass when prompt
// lookup finds a long match, when to widen it (probation), and when the measured tokens/ms of
// wide rounds justify the extra width (in-request cost gate). The GPU side lives in
// `Qwen4MtpRunner` (`mtp_copy_block.cpp`); everything here is unit-tested without a device.
//
// Scope (deliberate): GREEDY requests only. A sampled request keeps today's path unchanged,
// because its RNG-to-token mapping depends on where speculative step boundaries fall.

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include "arcjet/token_constraint.h"
#include "arcjet/types.h"

namespace arcjet::models::qwen4 {

/// Ticket 42: Parse `ARCJET_SAMPLED_COPY_BLOCK` (`1/true/on` -> true, `0/false/off` -> false,
/// unset/empty -> `default_val` = true, unrecognized -> one-time warning + `default_val`).
bool parse_sampled_copy_block_env(const char* env_value, bool default_val = true) noexcept;

/// Copied-token block lengths verifiable in one wide pass (MTPLX "confidence ladder").
/// A rung of length `L` is verified as `M = L + 1` rows: `[cur_token, d_0 .. d_{L-1}]`.
inline constexpr uint32_t kCopyLadderRungs = 9u;
inline constexpr uint32_t kCopyLadderLen[kCopyLadderRungs] = {4u, 5u, 6u, 7u, 8u,
                                                             12u, 16u, 24u, 32u};
inline constexpr uint32_t kCopyMaxLen = 32u;
inline constexpr uint32_t kCopyMaxRows = kCopyMaxLen + 1u;  // 33

/// Rows verified for a block of `len` drafts (`len + 1`).
inline constexpr uint32_t copy_rows_for_len(uint32_t len) noexcept { return len + 1u; }

/// Index of `len` in the ladder, or `kCopyLadderRungs` when `len` is not a rung.
uint32_t copy_ladder_index(uint32_t len) noexcept;

/// Smallest backward match extension (tokens agreeing with the history, ending at the current
/// token) that unlocks a rung: `ceil(3 * len / 4)` -> 3, 4, 5, 6, 6, 9, 12, 18, 24. A heuristic,
/// tunable from the per-rung telemetry; not a measured constant.
uint32_t copy_min_extension(uint32_t len) noexcept;

/// Largest rung `L` with `L <= cap_len`, `L <= avail` (continuation tokens the match provides) and
/// `extension >= copy_min_extension(L)`. 0 = no wide block (stay on the narrow path).
uint32_t copy_pick_rung(uint32_t extension, uint32_t avail, uint32_t cap_len) noexcept;

/// Ticket 50 (v1.4): Generation phase for dynamic wide copy-block draft length caps.
enum class CopyPhase : uint8_t {
  kThink = 0,
  kProse = 1,
  kCodeOrTool = 2,
};

/// Runtime configuration, from the environment (`ARCJET_COPY_BLOCK*`). Default ON since deploy #5
/// (`ARCJET_COPY_BLOCK=0` turns it off).
struct CopyBlockConfig {
  bool enabled = true;
  uint32_t max_len = 24u;        // ARCJET_COPY_BLOCK_MAX_LEN: 4|5|6|7|8|12|16|24|32
  uint32_t probation_len = 8u;   // ARCJET_COPY_BLOCK_PROBATION_LEN: cap until a wide block is proven
  uint32_t cooldown_base = 4u;   // narrow steps skipped after a failed wide block (doubles, max 32)
  // ARCJET_COPY_BLOCK_GATE_MARGIN: wide must beat narrow tokens/ms by this fraction. The recalibrated
  // prior is within ~5% of the measured NAS verify times, so 5% guards model error without rejecting
  // profitable high-acceptance copy-block loops (the old 10% margin + under-predicting prior flipped
  // rung-4..8 admission at ~17.5 ms/tok narrow baselines).
  double gate_margin = 0.05;
  bool gate_enabled = true;      // ARCJET_COPY_BLOCK_GATE=0 turns the cost gate off (probation stays)
  uint32_t probe_window = 0u;
  uint32_t think_max_draft_len = 6u;   // L <= 6 inside <think> (uses rungs 4, 5, 6)
  uint32_t code_max_draft_len = 24u;   // L <= 24..32 in code fences / <tool_call> payloads
};

/// Parse the copy-block environment knobs; any unrecognized value is a hard error, never a silent
/// default. Official keys/defaults:
///   `ARCJET_COPY_BLOCK`              0|1                 (unset = 1, ON)
///   `ARCJET_COPY_BLOCK_MAX_LEN`      4|5|6|7|8|12|16|24|32 (unset = 24)
///   `ARCJET_COPY_BLOCK_GATE`         0|1                 (unset = 1, gate on)
///   `ARCJET_COPY_BLOCK_PROBATION_LEN` 4|5|6|7|8|12|16|24|32 (unset = 8)
///   `ARCJET_COPY_BLOCK_GATE_MARGIN`  decimal in [0, 10], up to 6 fractional digits (unset = 0.05)
/// Null pointers mean "unset" (use the default). Existing 3-argument callers keep working.
Result<CopyBlockConfig> parse_copy_block_config(const char* enable,
                                                const char* max_len,
                                                const char* gate,
                                                const char* probation_len = nullptr,
                                                const char* gate_margin = nullptr);

/// Cost model for one wide verify, anchored on measured NAS stage profiles and wide-step logs:
/// `predict_verify_ms(rows) = fixed_ms + per_row_ms*rows + max(dense_mem_ms, rows*dense_gflop_per_row/
/// dense_tflops) + expert_ms*unique_experts(rows)`.
///
/// 2026-12-17 recalibration (window 09 PART F / window 11 / window 15 & server wide logs):
///   rows   measured ms   model ms
///     4      68.5           68.5   (v11 profile anchor, M=4)
///     5      74.0           76.5   (window 09 74.7 / window 11 73.2)
///     9     134.0          130.2   (rung-8 server logs ~132-145 steady + slope fit)
///    13     185.0 (fit)    181.4
///    17     235.0          230.4   (window 09 PART F rung 16: 235 ms / 17 rows = 13.8 ms/row)
///    25     325.0 (extrap) 322.5
///    33     410.0 (extrap) 408.3
/// The old `dense_tflops = 1.5` (unmeasured) made the dense compute term 3.03 ms/row and
/// under-predicted M=17 by 23% (182 ms vs 235 ms). Measured M=5..17 slope is ~12.5 ms/row total,
/// ~4.9 ms/row of it the MoE expert-union term, leaving ~5.9 ms/row dense -> 4.54/5.9 = 0.77 TFLOPS.
/// The model is ONLY the prior used before a rung is measured in the request; measured step times
/// replace it per rung.
struct CopyBlockCostModel {
  double fixed_ms = 4.934;            // snapshot + engram + embed + hc head (M-independent)
  double per_row_ms = 0.0532 + 1.030 + 0.986;  // argmax + DeltaNet recurrent + QSA sweep, per row
  double dense_mem_ms = 29.607;       // dense weights read once (wide kernel) at memory speed
  double dense_gflop_per_row = 4.54;  // dense MACs per token x 2 (DeltaNet, QSA, lm_head, HC, shared)
  double dense_tflops = 0.77;         // effective dense throughput calibrated from measured M=5..17 slope
  double expert_ms = 0.8523;          // 40 layers x 21.3 us per unique expert per layer
  double expert_reuse = 1.0;          // fraction of the random-routing unique expert count (<= 1)
  bool dense_single_pass = true;      // false = weights re-read ceil(M/5) times (chunked dispatch)
  double rollback_fixed_ms = 4.614;   // restore of the 63 MiB recurrent snapshot (same as snap_upload)
  double rollback_per_row_ms = 1.030; // conv + DeltaNet replay of one committed row, 30 layers

  /// Expected unique experts per layer for `rows` tokens, 8 of 256 each, uniform random routing.
  static double unique_experts(uint32_t rows) noexcept;
  double predict_verify_ms(uint32_t rows) const noexcept;
  /// Replay-rollback cost after a rejection that commits `commit_n` rows (measured 7.5 ms at ~2.5).
  double predict_rollback_ms(uint32_t commit_n) const noexcept;
};

/// Per-request wide-block policy: probation cap, cost gate, failure cool-down, telemetry.
/// Timings are injected, so every decision is reproducible in tests.
class CopyBlockPolicy {
 public:
  struct Decision {
    uint32_t len = 0;   // drafts to verify (0 = narrow path)
    uint32_t rows = 0;  // len + 1
    const char* why = "";  // short reason, for logs and tests
  };

  CopyBlockPolicy() = default;
  explicit CopyBlockPolicy(const CopyBlockConfig& cfg) noexcept : cfg_(cfg) { reset_request(); }

  void set_config(const CopyBlockConfig& cfg) noexcept {
    cfg_ = cfg;
    reset_request();
  }
  const CopyBlockConfig& config() const noexcept { return cfg_; }

  /// Forget everything learned inside the previous request (probation, EMAs, cool-down).
  void reset_request() noexcept;

  /// Decide the block length for a lookup candidate with `extension` agreeing tokens and `avail`
  /// continuation tokens. Does not change state except the narrow/wide counters of the decision.
  Decision decide(uint32_t extension, uint32_t avail) const noexcept;

  /// A wide block of `len` drafts finished: `accepted` of them were confirmed, `emitted` tokens
  /// were committed, the whole step (verify + rollback) took `step_ms`.
  /// Proven blocks (accepted >= ceil(3*len/4)) widen the cap by two rungs when the block was perfect
  /// or at least the probation length (one rung otherwise). A failed block (< half accepted) drops
  /// the cap one rung below the failed length (floor = probation) and starts the cool-down; a second
  /// consecutive failure resets the cap to probation. Cooldown doubles per consecutive failure.
  void observe_wide(uint32_t len, uint32_t accepted, uint32_t emitted, double step_ms) noexcept;

  /// A narrow step (lookup, neural MTP or plain decode) emitted `emitted` tokens in `step_ms`.
  /// Feeds the baseline tokens/ms and ticks the failure cool-down.
  void observe_narrow(uint32_t emitted, double step_ms) noexcept;

  /// Ticket 50 (v1.4): Phase-aware dynamic draft cap control.
  struct StepPlan {
    uint32_t draft_len = 0u;
    CopyPhase phase = CopyPhase::kProse;
  };
  void set_phase(CopyPhase p) noexcept { phase_ = p; }
  CopyPhase phase() const noexcept { return phase_; }
  void observe_emitted_text(std::string_view chunk) noexcept;
  uint32_t phase_draft_cap(CopyPhase p) const noexcept;
  StepPlan plan_step(const uint32_t* lookup_drafts,
                     uint32_t avail_len,
                     uint32_t match_len) const noexcept;

  // --- introspection (tests and telemetry) ---
  uint32_t cap_len() const noexcept { return cap_len_; }
  uint32_t cooldown() const noexcept { return cooldown_; }
  uint32_t consecutive_failures() const noexcept { return consecutive_failures_; }
  double narrow_ms_per_token() const noexcept { return narrow_ms_per_tok_; }
  uint32_t narrow_samples() const noexcept { return narrow_samples_; }
  double per_token_accept() const noexcept {
    return (ema_accepts_ + kPriorTrials * kPriorAccept) / (ema_trials_ + kPriorTrials);
  }
  double rung_cost_ms(uint32_t len) const noexcept;  // measured EMA, else calibrated prior
  double expected_emitted(uint32_t len) const noexcept;
  uint64_t wide_steps() const noexcept { return wide_steps_; }
  uint64_t wide_failures() const noexcept { return wide_failures_; }
  uint64_t rung_steps(uint32_t rung_index) const noexcept {
    return rung_index < kCopyLadderRungs ? rung_steps_[rung_index] : 0u;
  }
  /// Smoothed measured/predicted verify ratio used for unmeasured rungs (1.0 until an observation).
  double calibration() const noexcept { return calib_; }

  /// Exploration prior for the per-token acceptance: a lookup match with >= 6 agreeing tokens is
  /// strong evidence, so a request's first wide trial is judged as if `kPriorAccept` held. It is
  /// worth `kPriorTrials` pseudo-trials and is outvoted by the first few real wide steps. 0.98
  /// matches the measured 100% acceptance of high-accept lookup/copy loops (window 09/12/15); any
  /// real rejection pulls the EMA down on the first observed step.
  static constexpr double kPriorAccept = 0.98;
  static constexpr double kPriorTrials = 4.0;
  static constexpr double kAcceptDecay = 0.85;

 private:
  static double ema(double prev, double x, double alpha, bool first) noexcept {
    return first ? x : (1.0 - alpha) * prev + alpha * x;
  }
  uint32_t probation_rung_len() const noexcept;

  CopyBlockConfig cfg_{};
  CopyBlockCostModel prior_{};
  uint32_t cap_len_ = 8u;
  uint32_t cooldown_ = 0u;
  uint32_t consecutive_failures_ = 0u;
  double narrow_ms_per_tok_ = 0.0;
  uint32_t narrow_samples_ = 0u;
  double ema_accepts_ = 0.0;
  double ema_trials_ = 0.0;
  double rung_ms_[kCopyLadderRungs] = {};
  uint32_t rung_samples_[kCopyLadderRungs] = {};
  uint64_t rung_steps_[kCopyLadderRungs] = {};
  double calib_ = 1.0;  // measured / predicted, EMA over rungs seen
  bool calib_valid_ = false;
  uint64_t wide_steps_ = 0u;
  uint64_t wide_failures_ = 0u;
  static constexpr size_t kPhaseTailCap = 64u;
  CopyPhase phase_ = CopyPhase::kProse;
  std::array<char, kPhaseTailCap> phase_tail_{};
  size_t phase_tail_len_ = 0u;
};

/// Exact greedy verification of a wide block: draft `i` is accepted iff it equals `target_argmax[i]`
/// (the argmax of verify row `i`); the first mismatch emits the row's argmax and stops; a fully
/// accepted block also emits `target_argmax[K]`. Writes the emitted tokens (`accepted + 1` of them)
/// into `emitted_out` (capacity `>= K + 1`) and returns `accepted`. Same rule as
/// `verify_draft_greedy` for any `K`, without heap allocation.
///
/// `constraint` (optional, Ticket 19 grammar guard) MUST be dormant (`!active()`) on entry, so every
/// token is allowed and no row needs a masked redraw. Each emitted token is `accept()`ed in order.
/// If accepting an emitted token activates the constraint before the block is exhausted, the block
/// ends right there: that token becomes the block's bonus slot (`accepted` = its row index), because
/// the rows after it were computed without the grammar mask and cannot be trusted.
uint32_t verify_copy_block_greedy(const uint32_t* draft_tokens,
                                  uint32_t K,
                                  const uint32_t* target_argmax,
                                  uint32_t* emitted_out,
                                  uint32_t* emitted_count,
                                  TokenConstraint* constraint = nullptr) noexcept;

/// Ticket 42: Exact lossless (`TV == 0.0`) sampled verification of a deterministic proposal
/// `draft_tokens[0 .. K - 1]` (`p_draft(d_i) = 1.0`) against `target_sampled[0 .. K]` where each
/// `target_sampled[t]` was drawn on-GPU from `p_target(. | x_{<= pos0 + t})` using position-keyed
/// Philox `(req_seed64, pos0 + t, subseq = 0)`. Accepts while `target_sampled[i] == draft_tokens[i]`
/// and emits the first mismatch `target_sampled[i]` (or bonus `target_sampled[K]` on full accept),
/// stopping early if a dormant `constraint` opens mid-block.
inline uint32_t verify_copy_block_sampled(const uint32_t* draft_tokens,
                                          uint32_t K,
                                          const uint32_t* target_sampled,
                                          uint32_t* emitted_out,
                                          uint32_t* emitted_count,
                                          TokenConstraint* constraint = nullptr) noexcept {
  return verify_copy_block_greedy(draft_tokens, K, target_sampled, emitted_out, emitted_count,
                                  constraint);
}

/// Ticket 40 (*Ouroboros*): When a wide copy block rejects at `j = accepted < K` (e.g. a 1-token
/// identifier rename where `target_argmax[j] != draft_tokens[j]`), extract the longest contiguous
/// post-rejection suffix `[target_argmax[j], target_argmax[j+1], ...]` where `target_argmax[r] ==
/// draft_tokens[r]` for `r > j` (plus the trailing verified prediction row `r_end + 1`). Writes up
/// to `tail_cap` tokens into `tail_out` (starting with the emitted head token `target_argmax[j]`)
/// and returns the token count (`>= 2` when recyclable, `0` otherwise). Zero heap allocations.
uint32_t extract_verified_tail(const uint32_t* draft_tokens,
                               uint32_t K,
                               const uint32_t* target_argmax,
                               uint32_t accepted,
                               uint32_t* tail_out,
                               uint32_t tail_cap) noexcept;

}  // namespace arcjet::models::qwen4
