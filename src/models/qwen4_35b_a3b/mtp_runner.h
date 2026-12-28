#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <optional>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

#include "arcjet/block_verify.h"
#include "arcjet/draft_shortlist.h"
#include "arcjet/draft_stop_policy.h"
#include "arcjet/engine_iface.h"
#include "arcjet/engram_prefetch.h"
#include "arcjet/token_constraint.h"
#include "arcjet/types.h"
#include "arcjet/xe_dispatch.h"
#include "constrained_select.h"
#include "copy_block.h"
#include "dflash2_seam.h"
#include "eagle3_cpu_drafter.h"
#include "ngram_cascade.h"
#include "prerecorded_cmdlist.h"
#include "prompt_lookup.h"
#include "state.h"
#include "v17_spec_policy.h"
#include "v19_batch_policy.h"
#include "weights.h"
#include "xe_mtp_dispatch.h"
#include "xe_screened_lm_head.h"
#include "xe_token_select.h"
#include "xe_two_level_head.h"
#include "ze_arena.h"
#include "ze_context.h"
#include "ze_module.h"

namespace arcjet::models::qwen4 {

class Dflash2GpuDrafter;

/// Ticket 14: how a rejected MTP draft recovers the DeltaNet recurrent state `S` and the conv rings.
///
/// `kReplaySnapshot` is the exact pre-ticket behaviour: every verify step uploads a full copy of
/// the recurrent arena and a rejection restores it and re-runs the recurrent kernel for the
/// accepted rows in place (one barrier-chained dispatch per DeltaNet layer).
///
/// `kPingPongTape` (opt-in) never copies `S`: the verify kernel writes the updated `S` into the
/// OTHER buffer of a ping-pong pair (the pre-verify `S` stays untouched) and records the per-row
/// `delta` / `decay` it used on a small tape. A full accept just flips which buffer is
/// authoritative; a rejection rebuilds `S` after the accepted prefix in ONE concurrent dispatch per
/// layer (`S = fma(k, delta, S * decay)` per row, one read + one write of `S`) -- the recurrent
/// kernel is NOT re-run. The conv1d + Engram rings are still snapshotted before every verify step
/// (small), but a rejection fixes them with one pure-move dispatch each instead of copy + advance.
enum class MtpRollbackMode : uint8_t {
  kReplaySnapshot = 0,
  kPingPongTape = 1,
};

/// Ticket 14: parse `ARCJET_MTP_ROLLBACK` (read once by `Qwen4MtpRunner::init`).
///
/// Unset -> `kReplaySnapshot`, the exact pre-ticket snapshot + replay path: `tape` stays opt-in
/// until a NAS A/B has proven it. Accepted spellings are `replay` / `REPLAY` / `0` / `off` and
/// `tape` / `TAPE` / `1` / `on`. ANY other value (`Replay`, `2`, the empty string, ...) is a hard
/// error, never a silent default.
Result<MtpRollbackMode> parse_mtp_rollback_mode(const char* env_value);

/// Runtime configuration for native 1-layer MTP Head speculative decoding.
struct MtpConfig {
  bool enabled = false;
  bool adaptive_k = false;
  bool prompt_lookup = true;  // Layer zero-draft-cost prompt-lookup proposer beside MTP
  uint32_t draft_k = 3;  // Draft tokens per step (clamped to 1..4; initial K when adaptive_k=true)
  uint32_t lookup_min_ngram = 3u;  // Clamped to 2..4 (3 = chat/RAG default; 2/4 are A/B arms)
  uint32_t lookup_max_ngram = 4u;  // Clamped to 2..4

  uint32_t clamped_k() const noexcept {
    if (draft_k < 1u) return 1u;
    if (draft_k > 4u) return 4u;
    return draft_k;
  }
};

/// Ticket 53 (v1.4): Parse `ARCJET_ADAPTIVE_K_MOE` (`1/true/on` default ON; `0/false/off` legacy).
bool parse_adaptive_k_moe_env(const char* env_value, bool default_val = true) noexcept;

/// Ticket 53 (v1.4): Pick optimal `K in 1..4` maximizing `E[tokens(K, p_hat)] / (1 + alpha_moe * K)`
/// accounting for LPDDR5X MoE unique-expert cost (`alpha_moe ~ 0.14` for `8 -> ~31` experts at `K=4`).
/// Legacy linear cost model, kept for `ARCJET_ADAPTIVE_K_MOE=0` and the Ticket 53 contract.
uint32_t adaptive_k_moe_optimal(double p_hat, double alpha_moe = 0.14) noexcept;

/// Ticket 04 (v15): Unique-expert union `U(M)` of an `M`-token verify batch (`M in 1..5`).
/// Defaults: `U(0)=0, U(1)=8, U(2)=15, U(3)=23, U(4)=30, U(5)=37`.
uint32_t adaptive_k_unique_experts(uint32_t m) noexcept;

/// Ticket 04 (v15): Union-aware Adaptive-K cost model (replaces the linear 0.14 ms/row model).
///
/// Expert-union MoE weight reads scale with the *unique-expert union* `U(M)`, not linearly with
/// `M`: `U = (8, 15, 23, 30, 37)` unique experts for `M = 1..5`. Qwen4-35B-A3B has 40 MoE layers
/// and ~2.25 MB of W4 gate+up+down weights per expert per layer, streamed from LPDDR5X at the
/// measured bandwidth ceiling. Dense layers, QSA (grows with `M` and context length), the MTP
/// draft chain, and lm-head/host fixed work complete the per-step model. Defaults are calibrated
/// against v11/v15 verify profiles (`M=1 ~43.8 ms`, `M=4 ~65-72 ms`, `M=1 @ 32K ~51 ms`).
struct AdaptiveKCostModel {
  double union_experts[6] = {0.0, 8.0, 15.0, 23.0, 30.0, 37.0};
  uint32_t moe_layers = 40u;            // MoE layers in Qwen4-35B-A3B
  double expert_layer_mb = 2.25;        // W4 gate+up+down MB per expert per MoE layer
  double moe_bandwidth_gbps = 93.51;    // measured LPDDR5X streaming ceiling (GB/s)
  double dense_base_ms = 36.0;          // M=1 non-MoE fixed cost (dense, head, host)
  double dense_per_row_ms = 1.5;        // non-MoE cost per additional verify row
  double qsa_row_ms = 0.15;             // QSA per-row fixed cost
  double qsa_per_ktok_row_ms = 0.27;    // QSA per-row cost per 1K context tokens
  double draft_per_token_ms = 2.8;      // MTP draft chain cost per drafted token
  double m5_cliff_ms = 0.0;             // v1.6: extra M=5 verify wall penalty (legacy default 0)
};

/// Ticket 04 (v15): Policy caps for union-aware Adaptive-K.
/// `long_ctx_threshold == 0` disables the long-context cap; `long_ctx_max_k` caps K at/above
/// that context (default `K <= 3` above 64K until Ticket 03 lands). `allow_zero` permits `K = 0`
/// (plain decode) when MTP is predicted slower than plain decode.
struct AdaptiveKPolicyCaps {
  uint32_t max_k = 4u;
  uint32_t long_ctx_threshold = 65536u;
  uint32_t long_ctx_max_k = 3u;
  bool allow_zero = true;
};

/// Ticket 04 (v15): Effective `K` cap at `context_tokens` (`max_k` plus the long-context cap).
uint32_t adaptive_k_max_k(uint32_t context_tokens, const AdaptiveKPolicyCaps& caps = {}) noexcept;

/// Ticket 04 (v15): Predicted verify stage cost (ms) for an `M = K + 1` batch (`M in 1..5`) at
/// `context_tokens`: dense + QSA (context dependent) + union-aware MoE expert streaming.
double adaptive_k_verify_ms(uint32_t m,
                            uint32_t context_tokens,
                            const AdaptiveKCostModel& model = {}) noexcept;

/// Ticket 04 (v15): Predicted MTP draft-chain cost (ms) for `K` drafted tokens (`0` for `K = 0`).
double adaptive_k_draft_ms(uint32_t k, const AdaptiveKCostModel& model = {}) noexcept;

/// Ticket 04 (v15): Expected emitted tokens per verify step for draft length `K` at per-token
/// acceptance probability `p_hat`: `E(K, p) = sum_{i=0..K} p^i` (`1.0` for `K = 0`).
double adaptive_k_expected_tokens(uint32_t k, double p_hat) noexcept;

/// Ticket 04 (v15): Pick `K in 0..max_k` maximizing expected emitted tokens per millisecond:
/// `E(K, p_hat) / (verify_ms(K + 1, ctx) + draft_ms(K))`, including `K = 0` when `caps.allow_zero`.
/// Ties prefer the smaller `K` (deterministic).
uint32_t adaptive_k_select(double p_hat,
                           uint32_t context_tokens,
                           const AdaptiveKCostModel& model = {},
                           const AdaptiveKPolicyCaps& caps = {}) noexcept;

/// Ticket 04 (v15): Parse `ARCJET_ADAPTIVE_K_ALLOW_ZERO` (`1/true/on` default ON; `0` keeps K >= 1).
bool parse_adaptive_k_allow_zero_env(const char* env_value, bool default_val = true) noexcept;

/// Ticket 04 (v15): Parse `ARCJET_ADAPTIVE_K_LONG_CTX` context threshold in tokens (default 65536;
/// `0` disables the long-context K cap; invalid falls back to the default with a warning).
uint32_t parse_adaptive_k_long_ctx_env(const char* env_value) noexcept;

/// Ticket 04 (v15): Parse `ARCJET_ADAPTIVE_K_LONG_MAX` max K at/above the long-context threshold
/// (default 3, valid 1..4; invalid falls back to the default with a warning).
uint32_t parse_adaptive_k_long_max_env(const char* env_value) noexcept;

/// Ticket 19 (v15): Parse `ARCJET_MTP_ADAPTIVE_V2` (`1/true/yes/on` enables V2; unset/default and
/// `0/false/no/off` keep the pre-Ticket-19 policy. Default OFF after window-18 NAS gate showed V2
/// loop regression 37.2 vs 43.8 tok/s fixed K3; unrecognized values warn once and use default).
bool parse_mtp_adaptive_v2_env(const char* env_value, bool default_val = false) noexcept;

/// v1.7 Ticket 05: Parse `ARCJET_QSA_COMPACT_SPLIT` (`1/true/yes/on` default ON; `0/false/no/off`
/// reverts cleanly to legacy visible-mask / shared-KV path for NAS A/B).
bool parse_qsa_compact_split_env(const char* env_value, bool default_val = true) noexcept;

/// v1.7 Ticket 05: Pure host eligibility gate for T01's `qsa_flash_compact_gqa8_split_q8g32`
/// (`M in [1, 8]`, `Q8G32`, `head_dim == 256`, `kpool == 4`, `use_qsa_mask && radix_active`,
/// `compact_scratch`, valid GQA geometry, and `ARCJET_QSA_COMPACT_SPLIT` enabled).
bool qsa_compact_split_verify_active(bool compact_scratch,
                                     KvQuantMode kv_quant,
                                     bool use_qsa_mask,
                                     bool radix_active,
                                     uint32_t M,
                                     uint32_t head_dim,
                                     uint32_t kpool,
                                     uint32_t num_q_heads,
                                     uint32_t num_kv_heads,
                                     bool env_enabled) noexcept;

/// Ticket 15: Legacy shared-KV verify eligibility (`M in 2..5`, `Q8G32`, `head_dim == 256`,
/// GQA-8, and `qsa_verify_shared_kv_active(pos0, M)`).
bool mtp_verify_shared_kv_active(uint32_t pos0,
                                 uint32_t M,
                                 const ArcjetModelConfig& cfg,
                                 KvQuantMode kv_mode) noexcept;

/// v1.7 Ticket 05: Suppresses legacy `use_shared_verify` whenever `compact_split_active` is true,
/// avoiding the 35.6 ms (M=4) / 245.15 ms (M=5) `qsa_flash_verify_gqa8_split_q8g32_kernel` cliff.
bool mtp_verify_should_use_shared_kv(bool compact_split_active,
                                     uint32_t pos0,
                                     uint32_t M,
                                     const ArcjetModelConfig& cfg,
                                     KvQuantMode kv_mode) noexcept;

/// v1.7 Ticket 05: Parse `ARCJET_V17_SPEC_POLICY` (`1/true/yes/on` default ON; `0/false/no/off`
/// keeps v1.6 `AdaptiveKController` behavior for NAS A/B).
bool parse_v17_spec_policy_env(const char* env_value, bool default_val = true) noexcept;

/// Ticket 19 (v15): Narrow-step source for an Adaptive-K observation. Only `kNeural` updates the
/// V2 per-depth acceptance EMA; lookup and grammar-forced steps are excluded (V1 fallback keeps
/// observing every step exactly as before).
enum class AdaptiveKStepSource : uint8_t {
  kNeural = 0,
  kLookup = 1,
  kForced = 2,
};

/// Ticket 19 (v15): Per-depth acceptance state P_hat(d), d=1..4 (index 0 unused).
/// Priors ~0.75^d = {0.75, 0.5625, 0.421875, 0.31640625}; alpha = 0.25; E(K) = 1 + sum_{d<=K} P_hat(d).
/// A step drafting K updates only observed depths d <= min(K, 4) with [accepted >= d], clamped
/// to [0,1]; deeper depths keep their prior/last estimate until actually drafted.
struct AdaptiveKAcceptance {
  static constexpr uint32_t kMaxDepth = 4u;
  static constexpr double kAlpha = 0.25;
  std::array<double, 5> p_hat = {0.0, 0.75, 0.5625, 0.421875, 0.31640625};

  void reset() noexcept { p_hat = {0.0, 0.75, 0.5625, 0.421875, 0.31640625}; }
  void observe(uint32_t drafted, uint32_t accepted) noexcept;
  double at(uint32_t depth) const noexcept;
  double expected_tokens(uint32_t k) const noexcept;
};

/// Ticket 19 (v15): Recalibrated V2 cost model. Neural verify wall at ~2K context for
/// M=1..5 = 43.8 / 52.6 / 59.0 / 64.5 / 90.0 ms. Provenance is mixed and documented honestly:
/// fresh merged-HEAD windows 13/14/15 provide M=1=43.8 ms (window 15 no-MTP 43.8-44.0),
/// M=4 anchor 64.5 ms (profiles 63.5-68.5 ms across windows 13/14/15; avg 64.0-64.9) and
/// M=5=90.0 ms (window 15 profile 92.4 / per-step avg 85.7; window 14 99.2 / 88.3; V3
/// single-pass; window 10b/11a 73-74 ms was the pre-T11/T12 build). M=2=52.6 ms and M=3=59.0 ms
/// remain window-10b anchors (K=1/K=2 verify averages) pending fresh NAS fixed-K1/K2 profiles.
/// QSA growth 0.20 ms per verify row per 1K tokens above ref context, draft 2.6 ms/token.
/// Independent of the legacy Ticket 04 `AdaptiveKCostModel` so V1 fallback is bit-for-bit old.
struct AdaptiveKCostModelV2 {
  std::array<double, 6> verify_ms_ref = {0.0, 43.8, 52.6, 59.0, 64.5, 90.0};
  uint32_t ref_context_tokens = 2048u;
  double qsa_per_ktok_row_ms = 0.20;
  double draft_per_token_ms = 2.6;
};

/// Ticket 19 (v15): V2 cost/score helpers. `calibration` is an optional per-M multiplier array
/// (index 1..5, clamp [0.5, 2.0]) carrying measured_verify_ms / predicted_verify_ms.
double adaptive_k_v2_verify_ms(uint32_t m,
                               uint32_t context_tokens,
                               const AdaptiveKCostModelV2& model = {},
                               const std::array<double, 6>* calibration = nullptr) noexcept;
double adaptive_k_v2_draft_ms(uint32_t k, const AdaptiveKCostModelV2& model = {}) noexcept;
double adaptive_k_v2_expected_tokens(const std::array<double, 5>& p_hat, uint32_t k) noexcept;
double adaptive_k_v2_score(uint32_t k,
                           const std::array<double, 5>& p_hat,
                           uint32_t context_tokens,
                           const AdaptiveKCostModelV2& model = {},
                           const std::array<double, 6>* calibration = nullptr) noexcept;

/// Ticket 19 (v15): Direct argmax over K in 0..max_k of
/// E(K) / (verify_ms(K+1, ctx) + draft_ms(K)); ties prefer the smaller K (strict 1e-12 epsilon).
uint32_t adaptive_k_v2_select(const std::array<double, 5>& p_hat,
                              uint32_t context_tokens,
                              const AdaptiveKCostModelV2& model = {},
                              const AdaptiveKPolicyCaps& caps = {},
                              const std::array<double, 6>* calibration = nullptr) noexcept;

/// v1.6 Ticket 07: Calibrated union-aware `AdaptiveKCostModel` & `AdaptiveKCostModelV2` reflecting
/// active Wave-1/Wave-2 Arc 140T (`DRIVER=xe`) cycle-time reductions (`M = 1..5`, `K = 0,2,3,4`)
/// without altering legacy default constructors tested by v1.5 unit tests.
AdaptiveKCostModel v16_adaptive_k_cost_model(bool xmx_verify,
                                             bool screened_lm_head,
                                             bool dn_bf16,
                                             bool qsa_i8) noexcept;
AdaptiveKCostModelV2 v16_adaptive_k_cost_model_v2(bool xmx_verify,
                                                  bool screened_lm_head,
                                                  bool dn_bf16,
                                                  bool qsa_i8) noexcept;

/// v1.6 Ticket 07: Strict case-insensitive boolean parser for `ARCJET_DRAFT_BONUS_ROWS`
/// (default OFF until NAS A/B gate; enables 512-row exact `W8_XE` bonus prompt-token head).
bool parse_draft_bonus_rows_env(const char* env_value, bool default_val = false) noexcept;

/// Verify readout mode (public enum so the host gating helper takes the typed enum, not a raw
/// uint8_t). 0=FullLogits, 1=GreedyArgmax, 2=PositionSampled, 3=PositionSampledWide, 4=SparseTopK.
enum class VerifyReadoutMode : uint8_t {
  kFullLogits = 0,
  kGreedyArgmax = 1,
  kPositionSampled = 2,
  kPositionSampledWide = 3,
  kSparseTopK = 4,
};

/// v1.6 Ticket 07 cold-review fix: Pure host gate returning the effective `screen_k` (`1..64`)
/// when `Qwen4MtpRunner` verify may route `lm_head` through the Screened LM Head (`HI6`/`Proxy3`),
/// or `0` when full exact `W8_XE` `lm_head` MUST run:
/// - `kFullLogits` / `kPositionSampledWide` / `M > 8`: always full.
/// - `min_p > 0`: bypass (min_p needs the full-vocab tail).
/// - `kGreedyArgmax`: `1` (no forced rescue needed).
/// - sampled/sparse with `requested_top_k >= 64` or `0`: bypass.
/// - sampled/sparse `requested_top_k == 1`: `1`.
/// - sampled/sparse `2 <= requested_top_k <= 63`: `requested_top_k + 1` (forced rescue writes an
///   out-of-top-K forced id into slot `screen_k - 1`, so slots `0..requested_top_k-1` keep the
///   true top-K without evicting candidate `requested_top_k - 1`); requires the forced-row-id
///   buffers (`forced_rows_available`), else returns `0` (unscreened LM head fallback).
uint32_t mtp_verify_screened_top_k(uint32_t M,
                                   VerifyReadoutMode readout_mode,
                                   uint32_t requested_top_k,
                                   float min_p = 0.0f,
                                   bool forced_rows_available = true) noexcept;

/// Ticket 53 (v1.4): Parse opt-in `ARCJET_SVIP_ENTROPY` threshold (`0.0f` = OFF default).
float parse_svip_entropy_env(const char* env_value) noexcept;

/// Ticket 53 (v1.4): Parse opt-in `ARCJET_HYBRID_SPEC` (`0`/off default).
bool parse_hybrid_spec_env(const char* env_value) noexcept;

/// Ticket 53 (v1.4): Pure host `HybridSpec` router-boundary truncation helper: trims tail draft
/// steps when estimated unique experts exceed `expert_budget` (preserving at least 1 draft step).
uint32_t hybrid_spec_trim_draft_k(uint32_t proposed_k,
                                  uint32_t est_unique_experts,
                                  uint32_t expert_budget) noexcept;

/// Ticket 53 (v1.4): Parse opt-in `ARCJET_LEAP_QUANT` (`0`/off default).
bool parse_leap_quant_env(const char* env_value) noexcept;

/// Ticket 53 (v1.4): Parse `ARCJET_TREE_SPEC_COMPACT_B` (`1`/on default when TreeWY is enabled).
bool parse_tree_spec_compact_b_env(const char* env_value, bool default_val = true) noexcept;

/// Ticket 53 (v1.4): Lightweight abstract block-draft sidecar seam (`DFlash2`) so an external
/// block-diffusion drafter weight file can drop in with zero runner refactoring.
class DFlash2DraftProvider {
 public:
  virtual ~DFlash2DraftProvider() = default;
  virtual bool ready() const noexcept = 0;
  virtual uint32_t propose_block(const float* h_backbone,
                                 uint32_t cur_tok,
                                 uint32_t k,
                                 uint32_t* out_drafts) = 0;

  /// Ticket 07 (v15): seam v2 defaults keep existing v1 providers (and the default path) working
  /// unchanged.  A DFlash2 provider overrides these to advertise up to 7 block drafts, request
  /// the five target-layer taps, and propose a full block.
  virtual uint32_t max_block_drafts() const noexcept { return kDflash2NarrowMaxDrafts; }
  virtual bool wants_taps() const noexcept { return false; }
  virtual uint32_t propose_block_v2(const Dflash2BlockRequest& req, Dflash2BlockResult& out) {
    (void)req;
    (void)out;
    return 0u;
  }

  /// v1.8 Wave 4: optional per-conversation-slot KV ring management. Providers with a
  /// sliding-window context ring per conversation slot (e.g. Dflash2GpuDrafter) override these;
  /// defaults keep legacy v1/v2 providers without slots working unchanged.
  virtual Result<void> select_slot(uint32_t slot_id) noexcept {
    (void)slot_id;
    return Result<void>::Ok();
  }
  virtual Result<void> reset_slot(uint32_t slot_id) noexcept {
    (void)slot_id;
    return Result<void>::Ok();
  }
  virtual Result<void> rollback_active(uint32_t drop_rows) noexcept {
    (void)drop_rows;
    return Result<void>::Ok();
  }
  virtual uint32_t slot_context_len(uint32_t slot_id) const noexcept {
    (void)slot_id;
    return 0u;
  }
  virtual uint32_t slot_ring_rows(uint32_t slot_id) const noexcept {
    (void)slot_id;
    return 0u;
  }
  /// Append captured target tap rows to the provider's context ring (device pointers in GPU mode).
  virtual Result<void> append_context_taps(const float* const taps[kDflash2MaxTaps],
                                           uint32_t rows,
                                           const uint32_t* positions) {
    (void)taps;
    (void)rows;
    (void)positions;
    return Result<void>::Ok();
  }
  /// v1.9: Optional lazy tap buffering hook (zero per-step projection GEMM during `<think>`).
  /// Default delegates to eager `append_context_taps`; `Qwen4MtpRunner` dynamically routes
  /// `Dflash2GpuDrafter` through `buffer_context_taps_lazy` when backed by the GPU drafter.
  virtual Result<void> append_context_taps_lazy(const float* const taps[kDflash2MaxTaps],
                                                uint32_t rows,
                                                const uint32_t* positions) {
    return append_context_taps(taps, rows, positions);
  }
  virtual uint32_t lazy_pending_tap_rows(uint32_t slot_id) const noexcept {
    (void)slot_id;
    return 0u;
  }
  virtual uint32_t lazy_dropped_tap_rows(uint32_t slot_id) const noexcept {
    (void)slot_id;
    return 0u;
  }
  virtual uint64_t lazy_tap_flush_count() const noexcept { return 0ULL; }
};

/// Draft provider selection from ARCJET_DRAFT_PROVIDER (unset/empty/mtp -> kMtp,
/// dflash2 -> kDflash2, auto -> kAuto online regime arbitration; anything else is a hard error).
enum class DraftProviderKind : uint8_t {
  kMtp = 0,
  kDflash2 = 1,
  kAuto = 2,
};
Result<DraftProviderKind> parse_draft_provider_env(const char* env_value);
const char* draft_provider_kind_name(DraftProviderKind kind) noexcept;

/// v1.8 Wave 4: Pure-host online regime arbitration for `ARCJET_DRAFT_PROVIDER=auto`.
/// Routes between `DFlash2` (`K = 5..7`, ideal for coding/tools/agent/high-accept turns yielding
/// `tok/step >= 3.2`) and native `blk.40` (`K = 3`, ideal for cold low-accept short chat).
/// Never regresses cold short chat: starts on native `blk.40` when `!structured_context`,
/// starts probing `DFlash2` on structured (code/tool/agent) context or high-accept MTP, switches
/// strictly with throughput + `tok/step` hysteresis and minimum dwell (`kMinDwellSteps`) to
/// prevent thrashing. Wide copy-block runs BEFORE both arms. Deterministic and allocation-free.
class AutoDraftRegimeController {
 public:
  static constexpr uint32_t kDefaultProbeInterval = 24u;
  static constexpr uint32_t kLowAcceptProbeInterval = 32u;
  static constexpr double kSwitchMargin = 1.05;           // challenger must beat incumbent by 5%
  static constexpr double kEmaAlpha = 0.30;
  static constexpr double kEnterDflash2TokPerStep = 3.20; // enter/keep DFlash2 at tau >= 3.2
  static constexpr double kExitDflash2TokPerStep = 2.75;  // hysteresis exit floor to blk.40
  static constexpr double kMtpHighAcceptForProbe = 0.65;  // high-accept MTP warrants DFlash2 probe
  static constexpr uint32_t kMinDwellSteps = 4u;          // anti-thrash dwell after arm switch

  void reset() noexcept {
    ema_rate_[0] = 0.0;
    ema_rate_[1] = 0.0;
    ema_tok_per_step_[0] = 0.0;
    ema_tok_per_step_[1] = 0.0;
    ema_accept_[0] = 0.0;
    ema_accept_[1] = 0.0;
    samples_[0] = 0u;
    samples_[1] = 0u;
    steps_ = 0u;
    dwell_steps_ = 0u;
    consecutive_low_dflash2_ = 0u;
    dflash2_arm_ = false;
    initial_decided_ = false;
    last_decision_was_probe_ = false;
  }

  /// Decide which neural arm to run on the next step (`true` => DFlash2, `false` => native blk.40).
  /// `dflash2_available` = provider attached, ready, and tap-capable.
  /// `structured_context` = coding / tools / agent / copy context (starts probing DFlash2 first;
  ///                        when `false`, cold short chat starts safely on native blk.40!).
  bool use_dflash2(bool dflash2_available, bool structured_context = true) noexcept {
    last_decision_was_probe_ = false;
    if (!dflash2_available) {
      dflash2_arm_ = false;
      return false;
    }

    // Cold start before both arms have been observed:
    if (samples_[0] == 0u && samples_[1] == 0u) {
      dflash2_arm_ = structured_context;
      dwell_steps_ = 1u;
      ++steps_;
      return dflash2_arm_;
    }

    // DFlash2 observed first (structured context), MTP not yet observed: measure MTP once so
    // live tok/ms comparison is grounded on both arms.
    if (samples_[1] > 0u && samples_[0] == 0u) {
      dflash2_arm_ = false;
      dwell_steps_ = 1u;
      ++steps_;
      return false;
    }

    // MTP observed first (cold prose chat), DFlash2 not yet observed:
    // Stay on native blk.40 during cold low-accept short chat; only probe DFlash2 if context
    // becomes structured, MTP acceptance is already high (>= 65%), or the long probe interval hits.
    if (samples_[0] > 0u && samples_[1] == 0u) {
      const bool high_accept_mtp =
          (ema_accept_[0] >= kMtpHighAcceptForProbe || ema_tok_per_step_[0] >= 2.85);
      const uint32_t cold_probe =
          (probe_interval_ > 0u) ? std::max<uint32_t>(probe_interval_, kLowAcceptProbeInterval)
                                 : 0u;
      const bool due_probe = (cold_probe > 0u && ((steps_ + 1u) % cold_probe) == 0u);
      if (structured_context || high_accept_mtp || due_probe) {
        dflash2_arm_ = true;
        last_decision_was_probe_ = due_probe && !structured_context && !high_accept_mtp;
        dwell_steps_ = 1u;
        ++steps_;
        return true;
      }
      dflash2_arm_ = false;
      ++dwell_steps_;
      ++steps_;
      return false;
    }

    // Both arms have live observations: evaluate initial winner immediately after warm-up, then
    // enforce anti-thrash hysteresis dwell + periodic challenger probe.
    const double d_rate = ema_rate_[1];
    const double m_rate = ema_rate_[0];
    const double d_tau = ema_tok_per_step_[1];

    if (!initial_decided_) {
      initial_decided_ = true;
      dflash2_arm_ = (d_tau >= kEnterDflash2TokPerStep) && (d_rate > m_rate * kSwitchMargin);
      dwell_steps_ = 1u;
      ++steps_;
      return dflash2_arm_;
    }

    // Fast bail-out if DFlash2 hits repeated low-accept steps (<= 2 emitted twice in a row).
    if (dflash2_arm_ && consecutive_low_dflash2_ >= 2u && d_tau < kExitDflash2TokPerStep) {
      dflash2_arm_ = false;
      dwell_steps_ = 1u;
      ++steps_;
      return false;
    }

    const uint32_t eff_probe =
        (probe_interval_ == 0u)
            ? 0u
            : ((structured_context || ema_accept_[0] >= kMtpHighAcceptForProbe || dflash2_arm_)
                   ? probe_interval_
                   : std::max<uint32_t>(probe_interval_, kLowAcceptProbeInterval));
    if (eff_probe > 0u && ((steps_ + 1u) % eff_probe) == 0u) {
      last_decision_was_probe_ = true;
      ++steps_;
      return !dflash2_arm_;
    }

    if (dwell_steps_ >= kMinDwellSteps) {
      if (dflash2_arm_) {
        if (d_tau < kExitDflash2TokPerStep || m_rate > d_rate * kSwitchMargin) {
          dflash2_arm_ = false;
          dwell_steps_ = 1u;
          ++steps_;
          return false;
        }
      } else {
        const bool tau_ok = (d_tau >= kEnterDflash2TokPerStep);
        const bool speed_ok = (d_rate > m_rate * kSwitchMargin);
        if (tau_ok && speed_ok) {
          dflash2_arm_ = true;
          dwell_steps_ = 1u;
          ++steps_;
          return true;
        }
      }
    }
    ++dwell_steps_;
    ++steps_;
    return dflash2_arm_;
  }

  /// Record one completed step's emitted tokens, wall time (ms), and optional accept/draft counts.
  void observe_dflash2(uint32_t emitted_tokens,
                       double step_ms,
                       uint32_t accepted = 0u,
                       uint32_t drafted = 0u) noexcept {
    observe_arm(1u, emitted_tokens, step_ms, accepted, drafted);
    if (emitted_tokens <= 2u) {
      ++consecutive_low_dflash2_;
    } else {
      consecutive_low_dflash2_ = 0u;
    }
  }
  void observe_mtp(uint32_t emitted_tokens,
                   double step_ms,
                   uint32_t accepted = 0u,
                   uint32_t drafted = 0u) noexcept {
    observe_arm(0u, emitted_tokens, step_ms, accepted, drafted);
  }

  void set_probe_interval(uint32_t interval) noexcept { probe_interval_ = interval; }
  uint32_t probe_interval() const noexcept { return probe_interval_; }

  double dflash2_tokens_per_ms() const noexcept { return ema_rate_[1]; }
  double mtp_tokens_per_ms() const noexcept { return ema_rate_[0]; }
  double dflash2_tokens_per_step() const noexcept { return ema_tok_per_step_[1]; }
  double mtp_tokens_per_step() const noexcept { return ema_tok_per_step_[0]; }
  double dflash2_accept_ema() const noexcept { return ema_accept_[1]; }
  double mtp_accept_ema() const noexcept { return ema_accept_[0]; }
  uint64_t dflash2_samples() const noexcept { return samples_[1]; }
  uint64_t mtp_samples() const noexcept { return samples_[0]; }
  bool dflash2_is_current_arm() const noexcept { return dflash2_arm_; }
  bool last_decision_was_probe() const noexcept { return last_decision_was_probe_; }

 private:
  void observe_arm(uint32_t arm,
                   uint32_t emitted_tokens,
                   double step_ms,
                   uint32_t accepted,
                   uint32_t drafted) noexcept {
    const double rate =
        (step_ms > 1e-3) ? (static_cast<double>(emitted_tokens) / step_ms) : 0.0;
    const double tau = static_cast<double>(emitted_tokens);
    const double acc = (drafted > 0u)
                           ? std::clamp(static_cast<double>(accepted) / static_cast<double>(drafted),
                                        0.0, 1.0)
                           : ((emitted_tokens > 1u) ? 1.0 : 0.0);
    if (samples_[arm] == 0u) {
      ema_rate_[arm] = rate;
      ema_tok_per_step_[arm] = tau;
      ema_accept_[arm] = acc;
    } else {
      ema_rate_[arm] = kEmaAlpha * rate + (1.0 - kEmaAlpha) * ema_rate_[arm];
      ema_tok_per_step_[arm] = kEmaAlpha * tau + (1.0 - kEmaAlpha) * ema_tok_per_step_[arm];
      ema_accept_[arm] = kEmaAlpha * acc + (1.0 - kEmaAlpha) * ema_accept_[arm];
    }
    ++samples_[arm];
  }
  double ema_rate_[2] = {0.0, 0.0};         // [0] = MTP, [1] = DFlash2 (tokens / ms)
  double ema_tok_per_step_[2] = {0.0, 0.0}; // [0] = MTP, [1] = DFlash2 (tokens / step)
  double ema_accept_[2] = {0.0, 0.0};       // [0] = MTP, [1] = DFlash2 (accept rate)
  uint64_t samples_[2] = {0u, 0u};
  uint64_t steps_ = 0u;
  uint32_t dwell_steps_ = 0u;
  uint32_t consecutive_low_dflash2_ = 0u;
  uint32_t probe_interval_ = kDefaultProbeInterval;
  bool dflash2_arm_ = false;
  bool initial_decided_ = false;
  bool last_decision_was_probe_ = false;
};

/// Pick the DFlash2 proposal width K in [1, max_k] (clamped to [1, 7] and max_rem - 1)
/// maximizing expected emitted tokens per millisecond given acceptance probability and latency.
uint32_t dflash2_choose_k(double p_accept,
                          double draft_ms,
                          double verify_fixed_ms,
                          double verify_per_row_ms,
                          uint32_t max_rem,
                          uint32_t max_k = kDflash2MaxBlockDrafts) noexcept;

/// Parse ARCJET_DFLASH2_K: unset/empty -> default 6; "auto" -> 0 (adaptive);
/// integer in 1..7 -> that K; anything else -> INVALID_ARGUMENT.
Result<uint32_t> parse_dflash2_k_env(const char* env_value);

/// v1.8 Wave 4: Convert a DFlash2 block proposal's calibrated per-position candidate probabilities
/// into `TokenSelectTopKOutput[block.count]` for zero-allocation Leviathan-Chen verification.
void dflash2_block_to_draft_topk_probs(const Dflash2BlockResult& block,
                                       uint32_t vocab_size,
                                       xe::gemv::TokenSelectTopKOutput* out_draft_probs) noexcept;

/// v1.9: Classify current generation stream into 3-state `Dflash2PhasePolicy::StreamPhase`
/// (`Think`, `PostThinkProse`, `CodeOrTool`) from `cur_token`, `history[0..history_len)`,
/// and `prompt_is_code_or_tool`. Zero heap allocations.
v19::Dflash2PhasePolicy::StreamPhase classify_dflash2_stream_phase(
    uint32_t cur_token,
    const uint32_t* history,
    size_t history_len,
    bool prompt_is_code_or_tool) noexcept;

/// v2.0 Speed Track S4: Classify whether `tokens[0..count)` represents a code/tool/agent prompt
/// (`true`) vs plain chat/prose (`false`). Zero heap allocations; fences media placeholder IDs
/// (`<|image_pad|>` / `<|video_pad|>`) so picture chat prompts never misclassify as code/tool.
bool classify_prompt_is_code_or_tool(
    const uint32_t* tokens,
    size_t count,
    const std::vector<std::string>* id_to_piece = nullptr) noexcept;

/// v2.0 T04: The one constraint gate for DFlash2 block steps (step routing and both step bodies).
inline bool dflash2_constraint_permits(const TokenConstraint* constraint) noexcept {
  return constraint == nullptr || !constraint->blocks_speculative_block_drafter();
}

struct VerifyDecision;

struct SparseProb {
  uint32_t token_id = 0u;
  double prob = 0.0;
};

/// v1.8 Wave 4: Exact analytical `TV == 0.0` Leviathan-Chen sampled verification of a DFlash2
/// block against compact `TokenSelectTopKOutput[K + 1]` target rows (`top_k <= 128/256`, `min_p == 0`).
VerifyDecision verify_dflash2_block_sampled_sparse_topk(
    const Dflash2BlockResult& block,
    const xe::gemv::TokenSelectTopKOutput* target_topk_rows,
    uint32_t vocab_size,
    float temperature,
    float top_p,
    uint32_t top_k,
    uint64_t seed64,
    uint32_t pos0);

/// v1.8 Wave 4: Exact analytical `TV == 0.0` Leviathan-Chen sampled verification of a DFlash2
/// block against full-vocab FP32 target logits `[K + 1, vocab_size]` (supports `top_k == 0`,
/// arbitrary `top_k`, `top_p`, and `min_p >= 0`).
VerifyDecision verify_dflash2_block_sampled_full_logits(
    const Dflash2BlockResult& block,
    const float* target_logits_rows,
    uint32_t vocab_size,
    float temperature,
    float top_p,
    uint32_t top_k,
    float min_p,
    uint64_t seed64,
    uint32_t pos0);

/// Ticket 53 (v1.4): Safe host wrapper invoking `DFlash2DraftProvider::propose_block` when ready,
/// validating count `1..k` and `draft[i] < vocab_size` (returns 0 on fallback).
uint32_t try_dflash2_propose(DFlash2DraftProvider* provider,
                             const float* h_backbone,
                             uint32_t cur_tok,
                             uint32_t k,
                             uint32_t vocab_size,
                             uint32_t* out_drafts) noexcept;

/// Ticket 07 (v15): Validated seam-v2 wrapper.  Clamps req.max_drafts to [1, min(7,
/// provider.max_block_drafts())], requires tap_count == 5 and non-null taps when the provider
/// wants taps and tap_rows > 0, validates count 1..requested and token ids < vocab_size.  Always
/// clears `out` on failure and returns 0 (caller falls back to neural MTP).  Not yet
/// called by the runner (NOT WIRED).
uint32_t try_dflash2_propose_v2(DFlash2DraftProvider* provider,
                                const Dflash2BlockRequest& req,
                                Dflash2BlockResult& out,
                                uint32_t vocab_size) noexcept;

/// K-invariant rolling-EMA adaptive speculation-depth controller (`K in 0..4`; `K = 0` is
/// plain decode and is only selected when the union-aware model predicts MTP is slower).
/// Estimates per-token acceptance probability `p_hat = ema_accepts / ema_trials` (where each
/// step contributes `accepted` successes and `accepted + (accepted < drafted ? 1 : 0)` observed
/// Bernoulli trials) so the decision is invariant to `K`. Never alters verification or rejection
/// semantics, guaranteeing 100% greedy parity (`128/128`).
class AdaptiveKController {
 public:
  /// Ticket 04: while parked at `K = 0`, run one `K = 1` probe every this many plain steps.
  static constexpr uint32_t kZeroProbeInterval = 16u;

  explicit AdaptiveKController(uint32_t initial_k = 3u) noexcept { reset(initial_k); }

  void reset(uint32_t initial_k = 3u) noexcept;
  void set_moe_cost_enabled(bool enabled) noexcept { moe_cost_enabled_ = enabled; }
  bool moe_cost_enabled() const noexcept { return moe_cost_enabled_; }
  void set_alpha_moe(double alpha) noexcept { alpha_moe_ = (alpha >= 0.0) ? alpha : 0.14; }
  double alpha_moe() const noexcept { return alpha_moe_; }
  void set_cost_model(const AdaptiveKCostModel& model) noexcept { cost_model_ = model; }
  const AdaptiveKCostModel& cost_model() const noexcept { return cost_model_; }
  void set_allow_zero(bool allow_zero) noexcept { allow_zero_ = allow_zero; }
  bool allow_zero() const noexcept { return allow_zero_; }
  void set_long_context_policy(uint32_t threshold_tokens, uint32_t max_k) noexcept;
  uint32_t long_context_threshold() const noexcept { return long_ctx_threshold_; }
  uint32_t long_context_max_k() const noexcept { return long_ctx_max_k_; }
  uint32_t effective_max_k(uint32_t context_tokens) const noexcept;
  uint32_t current_k() const noexcept { return current_k_; }
  double ema_accept() const noexcept {
    return (ema_trials_ > 1e-9) ? (ema_accepts_ / ema_trials_) : 0.70;
  }
  uint32_t steps_observed() const noexcept { return steps_observed_; }

  /// Ticket 19 (v15): V2 policy toggle (`ARCJET_MTP_ADAPTIVE_V2`; default OFF in runner after
  /// window-18 NAS regression). Disabled restores the pre-Ticket-19 geometric EMA + hysteresis path
  /// exactly (also selected by `ARCJET_ADAPTIVE_K_MOE=0`). V2 active iff `adaptive_v2_ && moe_cost_enabled_`.
  void set_adaptive_v2(bool enabled) noexcept { adaptive_v2_ = enabled; }
  bool adaptive_v2() const noexcept { return adaptive_v2_; }
  bool adaptive_v2_active() const noexcept { return adaptive_v2_ && moe_cost_enabled_; }
  void set_v17_spec_policy(bool enabled) noexcept { v17_spec_policy_enabled_ = enabled; }
  bool v17_spec_policy_enabled() const noexcept { return v17_spec_policy_enabled_; }
  bool v17_spec_policy_active() const noexcept {
    return v17_spec_policy_enabled_ && moe_cost_enabled_;
  }
  void set_v17_cost_model(const v17::SpecCostModel& model) noexcept { v17_cost_model_ = model; }
  const v17::SpecCostModel& v17_cost_model() const noexcept { return v17_cost_model_; }
  void set_v17_agents(uint32_t agents) noexcept { v17_agents_ = (agents > 0u) ? agents : 1u; }
  uint32_t v17_agents() const noexcept { return v17_agents_; }
  v17::DraftPlan select_v17_draft_plan(uint32_t context_tokens,
                                       bool strong_lookup_hit = false) const noexcept;
  const v17::DraftPlan& last_v17_plan() const noexcept { return last_v17_plan_; }
  void set_cost_model_v2(const AdaptiveKCostModelV2& model) noexcept { cost_model_v2_ = model; }
  const AdaptiveKCostModelV2& cost_model_v2() const noexcept { return cost_model_v2_; }
  double p_hat(uint32_t depth) const noexcept { return acceptance_.at(depth); }
  double expected_tokens_v2(uint32_t k) const noexcept { return acceptance_.expected_tokens(k); }
  double verify_calibration(uint32_t m) const noexcept {
    return (m >= 1u && m <= 5u) ? verify_calibration_[m] : 1.0;
  }
  uint32_t neural_steps_observed() const noexcept { return neural_steps_observed_; }
  uint32_t skipped_lookup_steps() const noexcept { return skipped_lookup_steps_; }
  uint32_t skipped_forced_steps() const noexcept { return skipped_forced_steps_; }
  uint32_t last_opt_k() const noexcept { return last_opt_k_; }

  /// Ticket 19: cooldown between upper-bound-gated K+1 probes once the depth has been observed.
  static constexpr uint32_t kUpProbeCooldown = 16u;
  /// Ticket 19: bounded exploration dwell when probing K+1 (samples M=K+2 verify wall so the
  /// per-M calibration can learn actual cost; exited early when the optimistic upper bound no
  /// longer beats the best alternative, e.g. one K=4 step on M=5 ~90 ms).
  static constexpr uint32_t kProbeDwellSteps = 3u;
  /// Ticket 19: relative score improvement of argmax over current K at/above which a downward
  /// move jumps directly to argmax instead of stepping down one K (hysteresis 0.20).
  static constexpr double kJumpDownScoreDrop = 0.20;

  /// Update acceptance telemetry after a narrow speculative step (`drafted >= 1`) at
  /// `context_tokens` and return the next recommended draft length `K in [0..max_k]`.
  /// V2 (active when `adaptive_v2_ && moe_cost_enabled_`): only `kNeural` steps update
  /// P_hat(1..4) / verify calibration; lookup/forced steps return current K untouched. Selection
  /// is direct argmax of E(K)/(verify_ms(K+1,ctx)+draft_ms(K)) with tie -> smaller K:
  ///  - opt_k > current_k: jump directly up to opt_k;
  ///  - opt_k == current_k: stay, unless consecutive full accepts >= 2 and current_k < max_k, in
  ///    which case probe current_k+1: immediately for an unobserved depth (one bounded cost /
  ///    acceptance sample so per-M calibration can become reachable), otherwise after
  ///    `kUpProbeCooldown` neural steps only when the optimistic score (P_hat(K+1)=1) beats
  ///    current. A probe dwells at most `kProbeDwellSteps` steps and aborts to the selected
  ///    lower K as soon as its optimistic score cannot beat the best alternative (so M=5~90 ms
  ///    costs one K=4 probe step, while M=5~74 ms can flip to K=4);
  ///  - opt_k < current_k: full-accept steps hold (no downward move); on a non-full step or a
  ///    probe exit let drop = (score(opt_k) - score(current_k)) / score(opt_k); if drop >=
  ///    kJumpDownScoreDrop jump directly to opt_k, else move down exactly one K.
  ///  - current_k == 0 (post-probe): resume K=1 iff opt_k > 0, else stay parked at K=0.
  /// V1 fallback (`adaptive_v2_ == false` or `moe_cost_enabled_ == false`): exact old behavior.
  uint32_t observe(uint32_t drafted,
                   uint32_t accepted,
                   uint32_t context_tokens = 0u,
                   AdaptiveKStepSource source = AdaptiveKStepSource::kNeural,
                   double measured_verify_ms = -1.0) noexcept;

  /// Ticket 04: while parked at `K = 0` (plain decode), count plain steps and return true once
  /// every `kZeroProbeInterval` steps so the caller can run one `K = 1` probe and re-measure.
  bool should_probe_from_zero(uint32_t context_tokens = 0u) noexcept;

 private:
  uint32_t current_k_ = 3u;
  uint32_t steps_at_k_ = 0u;
  uint32_t steps_observed_ = 0u;
  uint32_t consecutive_full_ = 0u;
  double ema_accepts_ = 2.1;
  double ema_trials_ = 3.0;
  bool moe_cost_enabled_ = true;
  double alpha_moe_ = 0.14;
  AdaptiveKCostModel cost_model_{};
  bool allow_zero_ = true;
  uint32_t long_ctx_threshold_ = 65536u;
  uint32_t long_ctx_max_k_ = 3u;
  uint32_t zero_plain_steps_ = 0u;
  // Ticket 19 V2 state (copied with the controller across slot park/unpark; reset per request).
  AdaptiveKAcceptance acceptance_{};
  AdaptiveKCostModelV2 cost_model_v2_{};
  std::array<double, 6> verify_calibration_ = {0.0, 1.0, 1.0, 1.0, 1.0, 1.0};
  std::array<bool, 5> depth_observed_ = {false, false, false, false, false};
  bool adaptive_v2_ = true;
  uint32_t neural_steps_observed_ = 0u;
  uint32_t skipped_lookup_steps_ = 0u;
  uint32_t skipped_forced_steps_ = 0u;
  uint32_t steps_since_up_probe_ = 0u;
  uint32_t probe_steps_remaining_ = 0u;
  uint32_t last_opt_k_ = 0u;
  // v1.7 Ticket 05 (C2 + C5): measured-cost v17_spec_policy bridge (preserved across reset()).
  bool v17_spec_policy_enabled_ = false;
  bool v17_up_probe_rejected_ = false;
  v17::SpecCostModel v17_cost_model_ = v17::stage_a_cost_model();
  uint32_t v17_agents_ = 1u;
  v17::DraftPlan last_v17_plan_{};
};

/// Cumulative speculative decoding telemetry.
struct MtpStats {
  uint64_t total_steps = 0;
  uint64_t total_drafted = 0;
  uint64_t total_accepted = 0;
  uint64_t total_emitted = 0;
  uint64_t total_rollbacks = 0;
  uint64_t k_histogram[5] = {};  // k_histogram[k] = steps executed with K = k (k in 0..4)
  // Ticket 21 per-depth telemetry: depth d (1..4) counts one draft whenever the step drafted
  // at least d tokens and one accept whenever at least d drafts were accepted. Index 0 is
  // unused. Counters only: they never change which tokens are drafted, verified or accepted.
  uint64_t depth_drafted[5] = {};
  uint64_t depth_accepted[5] = {};
  // Ticket 21 prompt-KV pass telemetry: MTP KV slots filled during prefill and the host wall
  // time that cost (the cost of the pass itself; 0/0.0 when the pass is off).
  uint64_t prompt_kv_rows = 0;
  double prompt_kv_ms = 0.0;
  uint32_t current_k = 0;
  // Ticket 19 Adaptive-K V2 telemetry (policy-only; no effect on drafted/accepted tokens).
  uint32_t adaptive_v2 = 0;              // 1 when the V2 per-depth policy is active
  uint64_t adaptive_feed_steps = 0;      // neural narrow steps fed into P_hat
  uint64_t adaptive_lookup_skipped = 0;  // lookup steps excluded from P_hat (V2)
  uint64_t adaptive_forced_skipped = 0;  // grammar-forced steps excluded from P_hat (V2)
  double draft_ms = 0.0;
  double verify_ms = 0.0;
  double rollback_ms = 0.0;
  double verify_record_ms = 0.0;
  double verify_mutate_ms = 0.0;
  double draft_record_ms = 0.0;
  /// Ticket 32a: time spent re-recording the eagerly recorded graphs after a conversation-slot switch.
  double slot_rebind_record_ms = 0.0;
  double draft_mutate_ms = 0.0;
  uint64_t verify_graph_replays = 0;
  uint64_t verify_graph_rebuilds = 0;
  uint64_t draft_graph_replays = 0;
  uint64_t draft_graph_rebuilds = 0;
  uint64_t lookup_steps = 0;         // Speculative steps proposed by prompt-lookup
  uint64_t lookup_proposals = 0;     // Draft tokens proposed by prompt-lookup
  uint64_t lookup_accepted = 0;      // Prompt-lookup draft tokens accepted by target verify
  uint64_t lookup_index_bytes = 0;   // Bounded static memory footprint of lookup index
  double lookup_work_ms = 0.0;       // Per-request CPU time spent in lookup feed/propose
  uint64_t draft_head_bytes = 0;     // USM_Device bytes of the draft-only shadow lm_head (0 = full head)
  uint32_t draft_head_rows = 0;      // Vocabulary rows the MTP draft head can propose
  uint64_t grammar_redraws = 0;      // Ticket 19: verify rows whose constraint mask was built
  uint64_t forced_steps = 0;         // Ticket 19: steps drafted from grammar-forced tokens
  uint64_t forced_proposals = 0;     // Ticket 19: grammar-forced draft tokens proposed
  uint64_t forced_accepted = 0;      // Ticket 19: grammar-forced draft tokens accepted

  // Ticket 14 rollback telemetry. S and the conv1d / Engram rings are reported separately because
  // the ping-pong + tape mode removes only (most of) the S traffic: the rings are still
  // snapshotted before every verify step in both modes.
  uint32_t rollback_mode = 0;                  // EFFECTIVE mode: 0 = snapshot + replay, 1 = ping-pong + tape
  uint32_t rollback_requested = 0;             // what ARCJET_MTP_ROLLBACK asked for (same encoding)
  uint64_t ssm_snapshot_bytes_per_step = 0;    // S bytes copied (read + write) before every verify step
  uint64_t ssm_restore_bytes_per_rollback = 0;  // S bytes copied (read + write) back on every rejection
  uint64_t conv_snapshot_bytes_per_step = 0;   // conv1d + Engram ring bytes copied per verify step
  uint64_t conv_restore_bytes_per_rollback = 0;  // ring bytes written per rejection (replay: restore + advance)
  uint64_t ssm_rewind_bytes_per_rollback = 0;  // tape mode: S bytes streamed (read + write) by the rewind
  uint64_t tape_bytes_per_row = 0;             // tape mode: delta + decay bytes written per verify row
  uint64_t tape_bytes = 0;                     // tape mode: USM_Device bytes of the delta tape
  uint64_t ssm_shadow_bytes = 0;               // USM_Device bytes of the ping-pong partner arena
  uint64_t conv_snapshot_bytes = 0;            // USM_Device bytes of the conv1d ring snapshot arena
  uint64_t recurrent_arena_bytes = 0;          // state arena bytes (S + conv + Engram) for reference
  // Ticket 25 wide copy-block verify (greedy only, default on, `ARCJET_COPY_BLOCK=0` off). A wide step is ALSO
  // counted in total_* / lookup_* above (but not in k_histogram, which is the neural K = 1..4 view,
  // and it never feeds AdaptiveKController).
  bool copy_block_active = false;     // wide path allocated and wired (flag on + GPU graphs ok)
  uint64_t wide_steps = 0;            // wide blocks verified
  uint64_t wide_drafted = 0;          // draft tokens in wide blocks
  uint64_t wide_accepted = 0;         // draft tokens accepted by wide blocks
  uint64_t wide_emitted = 0;          // tokens committed by wide blocks
  uint64_t wide_rollbacks = 0;        // wide blocks that rejected (replay rollback)
  uint64_t wide_rung_steps[kCopyLadderRungs] = {};  // wide blocks per ladder rung (4..8,12,16,24,32)
  double wide_verify_ms = 0.0;        // verify wall time of wide blocks
  double wide_rollback_ms = 0.0;      // commit/rollback wall time of wide blocks
  // v1.8 Wave 4: GPU Block Drafter (DFlash2) telemetry. DFlash2 steps are also counted in
  // total_steps / total_drafted / total_accepted / total_emitted.
  uint64_t dflash2_steps = 0;
  uint64_t dflash2_drafted = 0;
  uint64_t dflash2_accepted = 0;
  uint64_t dflash2_emitted = 0;
  double dflash2_draft_ms = 0.0;
  double dflash2_verify_ms = 0.0;
  double dflash2_rollback_ms = 0.0;
  uint32_t dflash2_tap_rows = 0;
  uint32_t auto_draft_regime = 0;     // 0 = mtp, 1 = dflash2
  uint32_t auto_dflash2_steps = 0;
  uint32_t auto_mtp_steps = 0;
  // Ticket 42 telemetry: 4-way per-slot_base graph cache + dynamic draft vocab + zero-hole KV upkeep
  uint64_t slot_graph_cache_hits = 0;
  uint64_t slot_graph_cache_misses = 0;
  uint64_t slot_graph_cache_evictions = 0;
  uint64_t decode_kv_upkeep_rows = 0;
  double decode_kv_upkeep_ms = 0.0;
  uint32_t dynamic_draft_vocab_active = 0;
  // Ticket 45a telemetry: TreeWY snapshot-free hybrid MTP + SuffixDecoding tree verification
  bool tree_spec_active = false;
  uint64_t tree_steps = 0;
  uint64_t tree_drafted_nodes = 0;
  uint64_t tree_accepted_tokens = 0;
  uint64_t tree_secondary_accepts = 0;
  uint64_t tree_suffix_accepts = 0;
  uint64_t tree_evict_linear_steps = 0;
  // v1.8 perf-boost telemetry: 32-way TreeWY + cached Hetero MoE command-list hit/miss counters
  uint64_t tree_cache_hits = 0;
  uint64_t tree_cache_misses = 0;
  uint64_t tree_cache_evictions = 0;
  uint64_t hetero_cache_hits = 0;
  uint64_t hetero_cache_misses = 0;
  // v1.9 telemetry: 8-way canonical batched decode LRU + pre-zeMemFree scrubs + DFlash2 phase
  uint64_t batched_graph_lru_hits = 0;
  uint64_t batched_graph_lru_misses = 0;
  uint64_t batched_graph_lru_evictions = 0;
  uint64_t batched_graph_dev_invalidations = 0;
  uint64_t dflash2_truncations = 0;
  uint64_t dflash2_lazy_flushes = 0;
  // v3.0 telemetry: pre-verify DraftStopPolicy (`ARCJET_DRAFT_CONF_STOP`) truncations & saved rows
  uint64_t draft_conf_truncations = 0;
  uint64_t draft_conf_rows_saved = 0;

  double tree_cache_hit_rate() const noexcept {
    const uint64_t total = tree_cache_hits + tree_cache_misses;
    return (total > 0ULL) ? (static_cast<double>(tree_cache_hits) / static_cast<double>(total))
                          : 0.0;
  }

  double accept_rate() const noexcept {
    return (total_drafted > 0)
               ? (static_cast<double>(total_accepted) / static_cast<double>(total_drafted))
               : 0.0;
  }

  double lookup_hit_rate() const noexcept {
    return (total_steps > 0)
               ? (static_cast<double>(lookup_steps) / static_cast<double>(total_steps))
               : 0.0;
  }

  double lookup_accept_rate() const noexcept {
    return (lookup_proposals > 0)
               ? (static_cast<double>(lookup_accepted) / static_cast<double>(lookup_proposals))
               : 0.0;
  }

  double avg_tokens_per_step() const noexcept {
    return (total_steps > 0)
               ? (static_cast<double>(total_emitted) / static_cast<double>(total_steps))
               : 0.0;
  }

  double avg_k() const noexcept {
    return (total_steps > 0)
               ? (static_cast<double>(total_drafted) / static_cast<double>(total_steps))
               : 0.0;
  }
};

/// Ticket 21: fold one speculative step (`drafted` drafts, `accepted` accepted) into the
/// per-depth counters of `stats`. `drafted` / `accepted` are clamped to the 1..4 depth range,
/// so `sum(depth_drafted[1..4]) == total_drafted` and `sum(depth_accepted[1..4]) ==
/// total_accepted` for every step the decode loop records. O(4), zero heap allocation.
void accumulate_mtp_depth_stats(MtpStats& stats, uint32_t drafted, uint32_t accepted) noexcept;

/// Ticket 21: render the per-depth counters as `depth=[d1 <accepted>/<drafted> <pct>%, ...]`
/// for depths `1 .. deepest drafted depth` into `buf` (always NUL-terminated, truncated to
/// `buf_bytes`). `depth=[]` when no drafts were recorded. Reporting-only: called once per
/// request / benchmark line, never inside the decode loop. `noexcept`, zero heap allocation.
void format_mtp_depth_telemetry(const MtpStats& stats, char* buf, size_t buf_bytes) noexcept;

/// Ticket 21: convenience wrapper returning the same text as a `std::string` (benchmark and
/// unit-test paths; the server request log uses the allocation-free overload above).
std::string format_mtp_depth_telemetry(const MtpStats& stats);

/// v1.8 perf-boost: allocation-free formatting of TreeWY & Hetero MoE command-list cache hits,
/// misses, evictions, and hit rate into `buf` (always NUL-terminated).
void format_mtp_tree_cache_telemetry(const MtpStats& stats, char* buf, size_t buf_bytes) noexcept;

/// v1.8 Cold Review fix: true whenever any TreeWY or Hetero MoE cache counter is non-zero
/// (so `hetero_cache` telemetry is logged even when `ARCJET_TREEWY=0` -> `tree_steps == 0`).
bool mtp_should_log_tree_cache_stats(const MtpStats& stats) noexcept;

/// v1.8 spec-opt: calibrated v1.8 `v17::SpecCostModel` reflecting W8_XE dense + 2LVL CPU head
/// flatter M=1..4 slope (prevents `mode=auto` K=1 collapse while still avoiding the M=5 cliff).
v17::SpecCostModel v18_spec_cost_model(bool w8_dense, bool screened_lm_head) noexcept;

/// v1.8 spec-opt: env parsers for `ARCJET_TREE_LINEAR_FAST` (default ON), `ARCJET_MTP_PROFILE`
/// (default OFF; zero-cost per-stage GPU timing when ON), and `ARCJET_MTP_DRAFT_2LVL` (default
/// OFF; opt-in 16,384-row GPU 2LVL draft head — default keeps full 41,312-row W4_XE draft vocab).
bool parse_tree_linear_fast_env(const char* raw, bool default_val = true) noexcept;
bool parse_mtp_profile_env(const char* raw, bool default_val = false) noexcept;
bool parse_mtp_draft_2lvl_env(const char* raw, bool default_val = false) noexcept;

/// v1.8 spec-opt: exact eligibility gate for `TwoLevelScreenedHead` verify across `M = 1..16`
/// (`kGreedyArgmax` K2=64, `kSparseTopK` K2=128 with `min_p == 0` and forced-row buffers, and
/// `kPositionSampled` with `min_p == 0` and `1 <= top_k <= 128`).
bool verify_two_level_head_eligible(uint32_t M,
                                    VerifyReadoutMode readout_mode,
                                    uint32_t requested_top_k,
                                    float min_p,
                                    bool forced_rows_available) noexcept;

/// Unified screened-LM-head decision shared verbatim by `run_verify_batch` and
/// `record_verify_graph` so host dispatch and recorded command list can never diverge
/// (e.g. `kSparseTopK` with `top_k > 128` or legacy `top_k >= 64` at `min_p == 0`).
struct VerifyScreenPlan {
  bool two_level_ok = false;
  uint32_t legacy_screen_top_k = 0u;
  bool any_screened() const noexcept { return two_level_ok || legacy_screen_top_k > 0u; }
};

VerifyScreenPlan resolve_verify_screen_plan(uint32_t M,
                                            VerifyReadoutMode readout_mode,
                                            uint32_t requested_top_k,
                                            float min_p,
                                            bool tl_active,
                                            bool has_legacy_screened_head,
                                            bool forced_rows_available) noexcept;

/// Bit-exact position-keyed Philox-4x32-10 sampling from a sorted `TokenSelectTopKOutput`
/// candidate list (shared by `Qwen4DecodeGraph` and `Qwen4MtpRunner`, analytical `TV == 0.0`,
/// zero heap allocations).
uint32_t sample_sparse_topk_philox(const xe::gemv::TokenSelectTopKOutput& topk,
                                   float temperature,
                                   float top_p,
                                   uint32_t top_k,
                                   uint64_t seed64,
                                   uint32_t seq_pos,
                                   uint32_t subseq = 0u) noexcept;

/// Describe the 8-row-block plane geometry of any `*_XE` matrix supported by `build_draft_head`.
struct XeMatrixPlaneLayout {
  uint32_t n_planes = 0u;
  uint16_t eff_group_size = 32u;
  std::array<uint64_t, 4> plane_per_nb{};
  std::array<uint64_t, 4> plane_offset{};
  uint64_t total_bytes = 0ULL;
};

bool xe_matrix_plane_layout(ArcjetDType dtype,
                            size_t N,
                            size_t K,
                            uint16_t group_size,
                            bool has_zero_point,
                            XeMatrixPlaneLayout& out) noexcept;

/// Gather and requantize `count` ascending rows `src_rows[0..count)` within source 8-row-blocks
/// `[src_nb0, src_nb0 + src_nb_count)` of any supported `*_XE` matrix (`Q6_K_XE`, `Q5_K_XE`,
/// `Q4_K_XE`, `IQ4_XS_XE`, `FP16_XE`, `W8_XE`, `Q8_0_XE`, `W4_XE`) directly into symmetric
/// `W4_XE(g32)` planes `w4_p1`/`w4_p2` starting at destination row `dst_row0`.
bool requant_xe_chunk_rows_to_w4_xe_sym(ArcjetDType dtype,
                                        const uint8_t* const* chunk_planes,
                                        uint32_t n_planes,
                                        const uint64_t* plane_per_nb,
                                        size_t src_nb0,
                                        size_t src_nb_count,
                                        const uint32_t* src_rows,
                                        size_t count,
                                        size_t dst_row0,
                                        uint8_t* w4_p1,
                                        uint8_t* w4_p2,
                                        size_t K,
                                        uint16_t src_group_size = 32u,
                                        bool src_has_zero_point = false);

/// Return true when wide `CopyBlockPolicy` (`M = 5..33`) should run before `try_v18_cascade_step_*`
/// so Stage 0 `len <= 14` never starves `M = 17, 25, 33` verbatim copy blocks on repetitive prompts.
bool v18_prefer_wide_copy_block_before_cascade(bool copy_block_active,
                                               bool prompt_lookup_enabled,
                                               bool sampled,
                                               bool sampled_copy_block_enabled) noexcept;

/// v1.8 spec-opt: fold one `v18` cascade speculative step into `MtpStats` (accurately wiring
/// `lookup_steps`, `lookup_proposals`, `lookup_accepted`, `tree_suffix_accepts`,
/// `tree_secondary_accepts`, `k_histogram`, and per-depth counters).
void record_v18_cascade_step_stats(MtpStats& stats,
                                   uint32_t drafted_nodes,
                                   uint32_t accepted_tokens,
                                   uint32_t emitted_tokens,
                                   uint32_t ng_drafted,
                                   uint32_t ng_accepted,
                                   bool is_tree,
                                   bool accepted_secondary,
                                   double draft_ms,
                                   double verify_ms,
                                   double rollback_ms) noexcept;

// ============================================================================
// Ticket 21 -- KV-only MTP prompt pass (pure host-side decision helpers)
// ============================================================================
// Why: prefill never runs the MTP layer, so its own attention KV holds nothing for the prompt and
// every draft attends over zero rows. The prompt pass fills those rows with the same K/V a draft
// step would have produced one position at a time. These helpers carry every non-GPU decision so
// they are unit tested on the host (`tests/mtp/test_mtp_logic.cpp`); none touches device memory.
//
// Slot convention (read from the decode path, `record_draft_greedy_graph`): MTP KV slot `s` is
// written from the Backbone hidden state AT position `s` and the embedding of the token AT
// position `s + 1`. After a prefill of N tokens the first draft writes slot N - 1 from
// `hidden[N - 1]` and the first generated token; the prompt pass therefore owns slots
// `[0, N - 1)` and never slot N - 1.

/// Compiled-in default of the prompt pass when `ARCJET_MTP_PROMPT_KV` is unset. `true` since the
/// NAS A/B of 2026-12-10 (verification/v11-perf/21_mtp_ab_run3_full.log): acceptance on real
/// 2K/8K documents 42-45% -> 60-64%, synthetic 8192 1.4% -> 97%, output identical to `--no-mtp`
/// everywhere, pass cost 1.2-1.7% of prefill. Known cost: ~6 points lower acceptance on the
/// synthetic 512/2048 token-cycle prompts (nonsense text); real-chat results decided it.
/// `ARCJET_MTP_PROMPT_KV=0|false|off` is the opt-out.
inline constexpr bool kMtpPromptKvDefaultOn = true;

enum class MtpPromptKvEnv : uint8_t { Unset, On, Off, Invalid };

/// `ARCJET_MTP_PROMPT_KV` parser: `1|true|on` -> On, `0|false|off` -> Off, null/empty -> Unset,
/// anything else (no trimming, no case folding) -> Invalid.
MtpPromptKvEnv parse_mtp_prompt_kv_env(const char* env_value) noexcept;

/// Unset follows `default_on`; On enables; Off and Invalid disable (a typo fails closed).
bool mtp_prompt_kv_resolve(MtpPromptKvEnv env, bool default_on) noexcept;

/// What the prefill loop knows about the chunk `forward_chunk` is running. A decode step (the
/// default-constructed value) is never a prompt chunk, so the pass stays a no-op there.
struct MtpPromptChunkInfo {
  bool is_prompt = false;    // the chunk is part of a multi-token prompt prefill
  bool has_next = false;     // the prompt continues after this chunk
  uint32_t next_token = 0u;  // first token after the chunk (valid iff `has_next`)
};

/// Slots the pass must fill for a chunk of `T` tokens: `T` when the prompt continues, `T - 1` for
/// the last chunk (its last slot belongs to the first draft step), 0 for a decode step.
inline uint32_t mtp_prompt_kv_slots_expected(const MtpPromptChunkInfo& info, uint32_t T) noexcept {
  if (!info.is_prompt || T == 0u) return 0u;
  return info.has_next ? T : T - 1u;
}

/// What one prefill chunk `[pos0, pos0 + T)` must do for the MTP KV + Indexer caches.
struct MtpPromptKvPlan {
  bool run = false;        // run the pass for this chunk
  bool fallback = false;   // feature is on but cannot run for this shape (warn once, skip)
  uint32_t slot_lo = 0u;   // first MTP KV slot to write (== pos0)
  uint32_t rows = 0u;      // slots to write: T when the prompt continues, T - 1 for the last chunk
  uint32_t batches = 0u;   // sub-batches of at most `batch` rows
};

MtpPromptKvPlan plan_mtp_prompt_kv_chunk(bool enabled,
                                         bool ready,
                                         const MtpPromptChunkInfo& info,
                                         uint32_t pos0,
                                         uint32_t T,
                                         uint32_t max_seq_len,
                                         uint32_t batch) noexcept;

/// Token ids for rows `[first_row, first_row + n)` of a chunk: row `r` pairs with the token at
/// position `pos0 + r + 1`, i.e. `chunk_tokens[r + 1]`, or `info.next_token` for the last row.
void fill_mtp_prompt_kv_ids(const uint32_t* chunk_tokens,
                            uint32_t T,
                            const MtpPromptChunkInfo& info,
                            uint32_t first_row,
                            uint32_t n,
                            uint32_t* out) noexcept;

/// What a prefix restore to `restore_pos` may keep of the MTP KV arena.
/// Most slots between the kept rows and the restore position that the pass does not refill
/// (`restore_pos - keep_slots`) before the history counts as incomplete. The live-hit case
/// (`restore_pos == lcp`) leaves exactly one such slot (`restore_pos - 1`); anything more means a
/// stretch of the conversation (e.g. tokens decoded without MTP) never reached the MTP layer.
inline constexpr uint32_t kMtpPromptKvMaxHoleSlots = 1u;

struct MtpPromptKvRestorePlan {
  bool keep = false;       // keep slots `[0, keep_slots)` instead of zeroing the whole arena
  uint32_t keep_slots = 0u;
  uint32_t zero_lo = 0u;   // stale tail to zero: slots `[zero_lo, zero_hi)` (empty when equal)
  uint32_t zero_hi = 0u;
  bool gap = false;        // `restore_pos - keep_slots > kMtpPromptKvMaxHoleSlots`: history incomplete
};

/// Whether every prompt row the MTP layer should hold is really there (see
/// `Qwen4MtpRunner::prompt_hist_ok`). Pure state machine so the production sequence (prefill,
/// decode, restore, capture) can be replayed on the host.
class MtpPromptHistory {
 public:
  bool ok() const noexcept { return ok_; }
  /// A full `reset()`: a zeroed arena at position 0 misses nothing yet.
  void on_reset() noexcept { ok_ = true; }
  /// A prompt chunk expected `slots_expected` slots; `filled` says whether the pass wrote them. A
  /// chunk that owns no slot (decode step, final one-token chunk) never changes anything.
  void on_prompt_chunk(uint32_t slots_expected, bool filled) noexcept {
    if (slots_expected > 0u && !filled) ok_ = false;
  }
  /// The pass failed midway: its rows are partial.
  void on_failure() noexcept { ok_ = false; }
  /// A restore that zeroed the whole arena (`reset()` branch): the suffix pass only fills slots
  /// from `restore_pos` on, so a restore at `restore_pos > 0` has no history below it.
  void on_restore_reset(uint32_t restore_pos) noexcept { ok_ = (restore_pos == 0u); }
  /// A restore that kept slots `[0, keep_slots)`: the flag is inherited, except that slots between
  /// `keep_slots` and `restore_pos` are not refilled (`plan.gap`: more than one tolerated hole).
  void on_restore_keep(bool gap) noexcept {
    if (gap) ok_ = false;
  }
  /// An SSD restore to `pos` that put back `slots_restored` slots (0 = none).
  void on_disk_restore(uint32_t pos, uint32_t slots_restored) noexcept {
    ok_ = (slots_restored > 0u) || (pos == 0u);
  }

 private:
  bool ok_ = true;
};

/// Pooled Indexer-K rows that stay valid when raw slots `[0, keep_slots)` are kept: pooled row `r`
/// covers raw slots `[r * kpool, (r + 1) * kpool)`, so it is valid iff that whole block lies below
/// `keep_slots`, i.e. rows `[0, keep_slots / kpool)`; rows from there on must be zero.
inline uint32_t mtp_prompt_kv_pool_rows_kept(uint32_t keep_slots, uint32_t kpool) noexcept {
  return kpool == 0u ? 0u : keep_slots / kpool;
}

/// Slot `s` was derived from tokens `0 .. s + 1` of the live lineage, so it is valid for the new
/// prompt iff `s + 1 < lcp` (`lcp` = shared prefix length already proven by the caller), iff
/// `s < restore_pos` (the new suffix rewrites the rest) and iff the MTP layer had reached it
/// (`s < mtp_seq_len`: slots at or beyond it may hold rows of rejected drafts). Whoever wrote the
/// slot (prompt pass or accepted draft) does not matter. Otherwise the caller must `reset()`.
MtpPromptKvRestorePlan plan_mtp_prompt_kv_restore(bool enabled,
                                                  uint32_t restore_pos,
                                                  uint32_t lcp,
                                                  uint32_t mtp_seq_len,
                                                  uint32_t dirty_end) noexcept;

// ---------------------------------------------------------------------------------------------
// SSD cold tier: the MTP layer's prompt rows travel with the prefix checkpoint.
//
// The four MTP caches (K, V, Indexer raw-K, Indexer pooled-K) are written as four extra sections
// after the Backbone's QSA sections of a job, and restored from them. A slot `s` was derived from
// tokens `0 .. s + 1`, so a prefix of `pos` tokens owns slots `[0, pos - 1)` (slot `pos - 1`
// depends on the token AT `pos`, which no lookup compared) and pooled rows `[0, (pos - 1) / kpool)`.
// ---------------------------------------------------------------------------------------------

/// Sections the MTP layer adds to an SSD job, in order: K, V, Indexer raw-K, Indexer pooled-K.
inline constexpr uint32_t kMtpPromptKvDiskSections = 4u;

/// One MTP cache as an SSD section: device base address, bytes per row, tokens per row.
struct MtpPromptKvDiskView {
  uint8_t* base = nullptr;
  uint64_t row_bytes = 0;
  uint32_t tokens_per_row = 1u;
};

/// Row sizes of one QSA layer's four caches as the SSD cache stores them. This is the ONE place the
/// arithmetic lives: the Backbone's per-layer sections, the MTP layer's sections, the live MTP
/// device views and the start-up size log all read it, so they cannot drift apart (a drift would
/// corrupt restored MTP rows and only a NAS run would notice).
struct QsaDiskGeometry {
  uint64_t kv_row = 0;   // bytes per token of K (and of V): kv_heads * head_dim * 2 (fp16)
  uint64_t idx_row = 0;  // bytes per token of the raw Indexer-K: indexer_head_dim * 2 (fp16)
  uint32_t kpool = 4u;   // tokens per pooled Indexer-K row
  /// K + V + raw Indexer-K + pooled Indexer-K bytes one layer stores per token.
  uint64_t bytes_per_token() const noexcept { return 2u * kv_row + idx_row + idx_row / kpool; }
};

/// `compress_ratio == 0` means the default pool ratio 4 (same rule everywhere).
QsaDiskGeometry qsa_disk_geometry(uint32_t kv_heads, uint32_t head_dim, uint32_t indexer_head_dim,
                                  uint32_t compress_ratio) noexcept;

/// Fills `out` with the K, V, Indexer raw-K and pooled Indexer-K row layout (`base` left null).
/// Both the SSD section list (`Qwen4Runner::mtp_disk_sections`) and the device views
/// (`Qwen4MtpRunner::prompt_kv_disk_views`) are built from this single layout.
void mtp_prompt_kv_disk_layout(const QsaDiskGeometry& g,
                               MtpPromptKvDiskView (&out)[kMtpPromptKvDiskSections]) noexcept;

/// Rows of the four MTP sections that carry data for a prefix of `pos` tokens.
struct MtpPromptKvDiskRows {
  uint32_t slots = 0u;      // K, V and Indexer raw-K rows `[0, slots)`
  uint32_t pool_rows = 0u;  // pooled Indexer-K rows `[0, pool_rows)`
};
MtpPromptKvDiskRows mtp_prompt_kv_disk_rows(uint32_t pos, uint32_t kpool) noexcept;

/// Whether a job for a prefix of `P` tokens may carry the MTP sections, and which rows are real.
struct MtpPromptKvDiskCapturePlan {
  bool include = false;
  uint32_t valid_slots = 0u;    // slots `[0, valid_slots)` hold real rows; the rest is zeroed
  const char* reason = "";      // why `include` is false
};

/// `history_ok` is the MTP runner's own record that no prompt chunk was skipped or failed and no
/// restore left a gap (`Qwen4MtpRunner::prompt_hist_ok`): without it the arena holds fallback
/// zeros, and persisting those as "MTP rows" would make a later reopen report success at collapsed
/// acceptance. `mtp_seq_len` bounds the slots the MTP layer reached (slots at or beyond it may hold
/// rows of rejected drafts).
MtpPromptKvDiskCapturePlan plan_mtp_prompt_kv_disk_capture(bool pass_enabled,
                                                           bool history_ok,
                                                           uint32_t P,
                                                           uint32_t mtp_seq_len) noexcept;

/// Host-copy ranges to zero before a job for `P` tokens is written, given `valid_slots` real slots:
/// raw slots `[raw_lo, P)` and pooled rows `[pool_lo, ceil(P / kpool))`.
struct MtpPromptKvDiskZeroRanges {
  uint32_t raw_lo = 0u;
  uint32_t pool_lo = 0u;
};
MtpPromptKvDiskZeroRanges mtp_prompt_kv_disk_zero_ranges(uint32_t valid_slots, uint32_t kpool) noexcept;

/// What a restore of a snapshot at `pos` does with the MTP sections.
struct MtpPromptKvDiskRestorePlan {
  bool restore = false;
  MtpPromptKvDiskRows rows{};
  const char* reason = "";  // why `restore` is false
};
MtpPromptKvDiskRestorePlan plan_mtp_prompt_kv_disk_restore(bool pass_enabled,
                                                           bool entry_has_rows,
                                                           uint32_t pos,
                                                           uint32_t kpool) noexcept;

/// Outcome of verifying `K` drafted tokens against `K + 1` target Backbone predictions.
struct VerifyDecision {
  uint32_t accepted_count = 0;           // 0 .. K
  std::vector<uint32_t> emitted_tokens;  // 1 .. K + 1 tokens (accepted prefix + bonus/correction)
};

/// Exact greedy speculative verification (`temperature == 0`).
/// Guarantees 100% token-for-token equivalence with non-speculative greedy decoding.
VerifyDecision verify_draft_greedy(const std::vector<uint32_t>& draft_tokens,
                                   const std::vector<uint32_t>& target_argmax);

/// Exact stochastic speculative rejection sampling (`temperature > 0`).
/// Preserves the exact target distribution `p_target` (accept with `min(1, p_t / p_d)`,
/// residual bonus token from `norm(max(0, p_t - p_d))`).
///
/// With a ticket-19 `constraint`, each row's target is the constrained distribution
/// `p_c = p * 1[allowed] + p(refused) * q`, where `q` is the distribution of the masked logits
/// (mask before temperature / top-k / top-p). `p_c == p` whenever no nucleus token is refused, so
/// valid output consumes the RNG identically. Every emitted token is `accept()`ed, in order.
/// `redraws` (optional) counts rows whose mask had to be built.
VerifyDecision verify_draft_stochastic(const std::vector<uint32_t>& draft_tokens,
                                       const std::vector<std::vector<float>>& draft_logits,
                                       const float* target_logits_flat,
                                       uint32_t vocab_size,
                                       float temperature,
                                       float top_p,
                                       uint32_t top_k,
                                       std::mt19937_64& rng,
                                       TokenConstraint* constraint = nullptr,
                                       uint64_t* redraws = nullptr);

/// Sample one draft token from the filtered draft distribution `q` (same temperature / top-p /
/// top-k filter that `verify_draft_stochastic` applies to `draft_logits`). `draft_vocab` may be
/// smaller than the target vocabulary (pruned draft head): ids `>= draft_vocab` have `q = 0`.
uint32_t sample_draft_token(const float* draft_logits,
                            uint32_t draft_vocab,
                            float temperature,
                            float top_p,
                            uint32_t top_k,
                            std::mt19937_64& rng);

/// Exact stochastic speculative rejection sampling for deterministic point-mass proposals
/// (`p_draft(d_i) = 1.0`, as produced by prompt-lookup drafting). Provably preserves `p_target`.
VerifyDecision verify_draft_stochastic_deterministic(const std::vector<uint32_t>& draft_tokens,
                                                     const float* target_logits_flat,
                                                     uint32_t vocab_size,
                                                     float temperature,
                                                     float top_p,
                                                     uint32_t top_k,
                                                     std::mt19937_64& rng,
                                                     TokenConstraint* constraint = nullptr,
                                                     uint64_t* redraws = nullptr);

/// Returns the logits of verify row `row` (`vocab_size` floats). Called only for refused rows.
using RowLogitsFn = std::function<const float*(uint32_t row)>;

/// Ticket 19 exact constrained greedy verification: row `i`'s target is its argmax, or the masked
/// argmax when the constraint refuses it (row logits fetched only then); a draft is accepted iff
/// it equals that target. Bit-identical to constrained non-speculative greedy decoding and to
/// `verify_draft_greedy` when nothing is refused. Every emitted token is `accept()`ed, in order.
uint32_t verify_draft_greedy_constrained(const uint32_t* draft_tokens,
                                         uint32_t K,
                                         const uint32_t* target_argmax,
                                         uint32_t vocab_size,
                                         TokenConstraint& constraint,
                                         const RowLogitsFn& row_logits,
                                         std::vector<uint32_t>& emitted_out,
                                         uint64_t* redraws = nullptr);

/// Ticket 53 (v1.4): Lazy 1-row constrained greedy verification for narrow & wide copy-block
/// bursts. Walks `j = 0 .. K`: while `constraint.allows(target_argmax[j])` is true, calls
/// `constraint.accept(t)` with ZERO full-logit downloads. ONLY on the first refusal `j`, calls
/// `constraint.note_refused(t)`, downloads ONLY row `j` via `row_logits(j)`, redraws with
/// `masked_argmax`, calls `constraint.accept(redrawn)`, increments `*redraws`, and truncates the
/// burst at `j + 1` (returning `accepted = j` so rows `> j` roll back cleanly).
uint32_t verify_sequence_lazy_constrained_greedy(const uint32_t* draft_tokens,
                                                 uint32_t K,
                                                 const uint32_t* target_argmax,
                                                 uint32_t vocab_size,
                                                 TokenConstraint& constraint,
                                                 const RowLogitsFn& row_logits,
                                                 std::vector<uint32_t>& emitted_out,
                                                 uint64_t* redraws = nullptr);

/// Ticket 53 (v1.4): Lazy 1-row constrained sampled verification for graphed position-keyed
/// narrow & wide bursts. Walks `j = 0 .. K`: while `constraint.allows(target_sampled[j])` is true,
/// calls `constraint.accept(t)` with ZERO full-logit downloads. ONLY on the first refusal `j`,
/// calls `constraint.note_refused(t)`, downloads ONLY row `j` via `row_logits(j)`, redraws with
/// `sample_logits_host_masked` (honoring `temperature`, `top_p`, `top_k`, and `min_p`), calls
/// `constraint.accept(redrawn)`, increments `*redraws`, and truncates the burst at `j + 1`
/// (returning `accepted = j`).
uint32_t verify_sequence_lazy_constrained_sampled(const uint32_t* draft_tokens,
                                                  uint32_t K,
                                                  const uint32_t* target_sampled,
                                                  uint32_t vocab_size,
                                                  float temperature,
                                                  float top_p,
                                                  uint32_t top_k,
                                                  float min_p,
                                                  uint64_t seed64,
                                                  uint32_t pos0,
                                                  TokenConstraint& constraint,
                                                  const RowLogitsFn& row_logits,
                                                  std::vector<uint32_t>& emitted_out,
                                                  uint64_t* redraws = nullptr);

/// Ticket 53 (v1.4): Infer `CopyPhase` (`kThink`, `kCodeOrTool`, `kProse`) from active grammar
/// constraint state and recent Qwen4 structural special tokens (`<think>` = 248068,
/// `</think>` = 248069, `<tool_call>` = 248058, `</tool_call>` = 248059). Zero heap allocations.
CopyPhase infer_copy_phase(bool constraint_active,
                           const uint32_t* recent_tokens,
                           size_t count) noexcept;

/// Ticket 53 (v1.4): Returns true when Graphed MTP Fast Path B Dual-Pivot Rejection Sampling
/// should run: `temperature > 0.0f` and either `min_p > 0.0f` (any `top_k`) or
/// `top_k == 0 && top_p < 1.0f`.
inline constexpr bool mtp_fast_path_b_dual_pivot_eligible(float temperature,
                                                          uint32_t top_k,
                                                          float top_p,
                                                          float min_p) noexcept {
  if (!(temperature > 0.0f)) return false;
  if (min_p > 0.0f) return true;
  return (top_k == 0u) && (top_p < 1.0f);
}

/// v2.1 SPEC-3A: Parse `ARCJET_BLOCK_VERIFY` (`1/true/on` default ON; `0/false/off` falls back to
/// token-by-token Leviathan-Chen for interleaved `O N N O` NAS A/B).
bool parse_block_verify_env(const char* env_value, bool default_val = true) noexcept;

/// v2.1 SPEC-3B: Parse `ARCJET_STOCHASTIC_TOPK0_DRAFT` (`1/true/on` default ON; `0/false/off`
/// restores legacy greedy Dual-Pivot drafting when `top_k == 0` or `min_p > 0`).
bool parse_stochastic_topk0_draft_env(const char* env_value, bool default_val = true) noexcept;

/// v2.1 SPEC-3B: Effective compact draft `top_k` (`1 .. 256`, default cap `K2 = 128`) used by
/// stochastic `sub4` neural drafting when the client requests `top_k == 0` or `top_k > draft_cap`.
inline constexpr uint32_t mtp_effective_stochastic_draft_topk(
    uint32_t requested_top_k,
    uint32_t draft_cap = xe::gemv::kTwoLevelDefaultK2Sampled) noexcept {
  const uint32_t clamped_cap =
      (draft_cap == 0u)
          ? 1u
          : ((draft_cap > xe::gemv::kTokenSelectMaxTopK) ? xe::gemv::kTokenSelectMaxTopK
                                                         : draft_cap);
  return (requested_top_k > 0u && requested_top_k < clamped_cap) ? requested_top_k : clamped_cap;
}

/// v2.1 SPEC-3B: Pure routing gate selecting stochastic `sub4` neural drafting + Block Verification
/// over greedy point-mass Dual-Pivot drafting. When `stochastic_topk0_enabled` is true (default),
/// routes `top_k == 0` and `min_p > 0` through stochastic drafting while keeping `=0` fallback
/// identical to pre-v2.1 routing.
inline constexpr bool mtp_should_route_stochastic_draft(float temperature,
                                                        uint32_t top_k,
                                                        float top_p,
                                                        float min_p,
                                                        uint32_t sparse_topk_cap,
                                                        bool stochastic_topk0_enabled,
                                                        bool has_stochastic_scratch) noexcept {
  (void)top_p;
  if (!(temperature > 0.0f) || top_k == 1u || !has_stochastic_scratch) return false;
  if (!stochastic_topk0_enabled) {
    return (top_k > 0u) && (top_k <= sparse_topk_cap) && (min_p <= 0.0f);
  }
  if (top_k == 0u) return true;
  if (min_p > 0.0f) return true;
  return top_k <= sparse_topk_cap;
}

/// v2.1 SPEC-4B: Parse `ARCJET_GRAMMAR_FUSE_MTP` (`1/true/on` default ON; `0/false/off` truncates
/// steps with `1 <= f < K` grammar-forced singletons to `K = f` and disables draft-side masking).
bool parse_grammar_fuse_mtp_env(const char* env_value, bool default_val = true) noexcept;

/// v2.1 SPEC-4B: Fuse `1 <= f < lookup_max_k` certain grammar-forced singleton tokens with up to
/// `lookup_max_k - f` grammar-legal SuffixDecoding continuation tokens on the same verify chain
/// (or fall back to normal prompt-lookup when `f == 0`). Zero heap allocations; never mutates
/// `constraint`. Writes `*forced_only_len_out` = exact count `f` of certain forced prefix tokens.
uint32_t fuse_forced_and_lookup_drafts(uint32_t cur_token,
                                       const uint32_t* history,
                                       size_t history_len,
                                       uint32_t lookup_max_k,
                                       uint32_t min_k_req,
                                       uint32_t vocab_size,
                                       const TokenConstraint* constraint,
                                       PromptLookupProposer* lookup,
                                       bool prompt_lookup_enabled,
                                       bool fuse_enabled,
                                       uint32_t* drafts_out,
                                       bool* forced_out,
                                       uint32_t* matched_n_out,
                                       uint32_t* forced_only_len_out = nullptr);

/// v2.1 SPEC-4B: Host-side greedy draft candidate masking over sorted `TokenSelectTopKOutput`
/// (`candidates[0..count)` already mapped to real vocab IDs). Picks the highest-logit candidate
/// allowed by `constraint` at `chain_tokens[slot_idx]`. Zero heap allocations.
bool select_masked_greedy_draft_from_topk(const xe::gemv::TokenSelectTopKOutput& topk,
                                          uint32_t vocab_size,
                                          const TokenConstraint& constraint,
                                          uint32_t* chain_tokens,
                                          uint32_t slot_idx) noexcept;

/// v2.1 SPEC-4B: Host-side stochastic draft candidate masking over normalized `TokenSelectTopKOutput`
/// probabilities (`candidates[i].logit` = probability, `id` = real vocab ID). Filters out tokens
/// forbidden by `constraint` at `chain_tokens[slot_idx]`, renormalizes surviving probabilities into
/// `masked_probs_out`, and samples `chain_tokens[slot_idx]` via position-keyed Philox `(seed64,
/// seq_pos, subseq)` (or preserves an already-legal draw when `keep_existing_if_allowed` is true,
/// exact conditional rejection-sampling law `TV == 0.0`). Zero heap allocations.
bool select_masked_sampled_draft_from_topk(const xe::gemv::TokenSelectTopKOutput& raw_probs,
                                           uint32_t vocab_size,
                                           const TokenConstraint& constraint,
                                           uint64_t seed64,
                                           uint32_t seq_pos,
                                           uint32_t subseq,
                                           uint32_t* chain_tokens,
                                           uint32_t slot_idx,
                                           xe::gemv::TokenSelectTopKOutput& masked_probs_out,
                                           bool keep_existing_if_allowed = false) noexcept;

/// v2.0 T04: Applies `constraint` to an already sampled verify burst. Accepts tokens in order; the
/// first refused token is redrawn from its own full logits row under the mask and ends the burst.
/// Returns the accepted draft count (`accepted_count`, or the index of the redrawn token).
/// `row_logits(row)` returns the row's logits or nullptr. A template, not `RowLogitsFn`: the caller's
/// captures would make `std::function` allocate on every sampled step.
template <typename RowLogits>
uint32_t constrain_sampled_burst(std::vector<uint32_t>& emitted,
                                 uint32_t accepted_count,
                                 uint32_t vocab_size,
                                 float temperature,
                                 float top_p,
                                 uint32_t top_k,
                                 float min_p,
                                 uint64_t seed64,
                                 uint32_t pos0,
                                 TokenConstraint& constraint,
                                 const RowLogits& row_logits,
                                 uint64_t* redraws = nullptr) {
  static_assert(!std::is_same_v<std::remove_cv_t<RowLogits>, RowLogitsFn>,
                "pass the lambda itself: std::function allocates for these captures");
  for (size_t i = 0u; i < emitted.size(); ++i) {
    const uint32_t t = emitted[i];
    if (constraint.active() && !constraint.allows(t)) {
      constraint.note_refused(t);
      const uint32_t row_idx = static_cast<uint32_t>(i);
      const float* row = row_logits(row_idx);
      const uint32_t redrawn =
          row ? sample_logits_host_masked(row, vocab_size, temperature, top_p, top_k, min_p, seed64,
                                          pos0 + row_idx, constraint)
              : constraint.fallback_token();
      constraint.accept(redrawn);
      if (redraws) ++*redraws;
      emitted[i] = redrawn;
      emitted.resize(i + 1u);
      return row_idx;
    }
    constraint.accept(t);
  }
  return accepted_count;
}

/// One constrained sampled draw from a full logits row: sample exactly as unconstrained; only if
/// the token is refused, redraw from the masked distribution (mask before shaping). Accepts the
/// token into the constraint when one is given.
uint32_t sample_row_constrained(const float* logits,
                                uint32_t vocab_size,
                                float temperature,
                                float top_p,
                                uint32_t top_k,
                                std::mt19937_64& rng,
                                TokenConstraint* constraint,
                                uint64_t* redraws = nullptr);

/// Ticket 19 draft gate: writes grammar-forced drafts for this step and returns how many, but only
/// when `constraint` proves the continuation is unique (`drafts_are_forced()`), i.e. a point mass
/// the verify cannot refuse. Otherwise it writes nothing and returns 0 (`*forced = false`) so the
/// caller keeps prompt lookup / neural MTP drafting: a canonical continuation that is merely
/// grammar-legal displaced a 61.2%-accurate drafter on the NAS (2026-12-10). Draft ids `>= vocab_size`
/// are refused.
uint32_t pick_grammar_forced_drafts(const TokenConstraint& constraint,
                                    uint32_t vocab_size,
                                    uint32_t* drafts,
                                    uint32_t max_tokens,
                                    bool* forced);

// ============================================================================
// Ticket 42 -- Pure host-side seams:
//   1. Fixed-41,312-row (+1,024 dynamic ring) Draft Vocab Tracker
//   2. Zero-hole MTP Decode KV Upkeep Planner
//   3. 4-Way per-slot_base LRU Recorded-Graph Cache Policy
//   4. XMX Wide Verify gate + Sparse Top-K Leviathan-Chen verifier
// ============================================================================

inline constexpr uint32_t kDynamicDraftVocabCap = 1024u;
inline constexpr uint32_t kDraftVocabMaskedId = 0xFFFFFFFFu;
inline constexpr uint32_t kMaxSlotGraphCacheWays = 4u;

struct DynamicVocabSlotUpdate {
  uint32_t dst_row = 0u;
  uint32_t token_id = kDraftVocabMaskedId;
};

/// Pre-allocated, zero-steady-state-allocation tracker for the fixed-capacity (`+1,024`) dynamic
/// draft vocabulary ring appended after the static sorted draft vocabulary (`40,282` padded to
/// `40,288` -> `41,312` fixed `W4_XE` rows so Plane 2 `p2_offset` never moves).
class DynamicDraftVocabTracker {
 public:
  void init(uint32_t full_vocab_size, const uint32_t* static_ids, uint32_t static_count);
  void clear_dynamic() noexcept;
  /// Request a full resync (and GPU re-masking of unused dynamic lanes) on the next `sync_history`.
  void request_resync() noexcept {
    has_synced_ = false;
    force_resync_on_next_ = true;
  }

  uint32_t full_vocab_size() const noexcept { return full_vocab_size_; }
  uint32_t static_rows() const noexcept { return static_rows_; }
  uint32_t static_padded_rows() const noexcept { return static_padded_rows_; }
  uint32_t dynamic_capacity() const noexcept { return dyn_cap_; }
  uint32_t fixed_total_rows() const noexcept { return fixed_total_rows_; }
  uint32_t active_dynamic_count() const noexcept { return dyn_count_; }
  uint32_t active_vocab_rows() const noexcept { return static_rows_ + dyn_count_; }
  const uint32_t* vocab_map() const noexcept {
    return vocab_map_.empty() ? nullptr : vocab_map_.data();
  }
  bool contains(uint32_t token_id) const noexcept;

  /// Incrementally scan `history[0..history_len)` (plus optional `extra_token`, e.g. `cur_token`
  /// not yet pushed to `history`) for out-of-static tokens and return at most
  /// `min(max_updates, dyn_cap_)` coalesced `(dst_row, token_id)` updates for GPU quantization.
  /// Detects any prefix divergence, history rewind, or `slot_base` switch via a rolling 64-bit
  /// FNV-1a prefix hash and emits `kDraftVocabMaskedId` updates for newly unused dynamic lanes.
  /// Zero heap allocations.
  uint32_t sync_history(const uint32_t* history,
                        size_t history_len,
                        uint32_t slot_base,
                        DynamicVocabSlotUpdate* updates_out,
                        uint32_t max_updates,
                        bool* out_rewound = nullptr,
                        uint32_t extra_token = kDraftVocabMaskedId) noexcept;

 private:
  uint32_t full_vocab_size_ = 0u;
  uint32_t static_rows_ = 0u;
  uint32_t static_padded_rows_ = 0u;
  uint32_t dyn_cap_ = 0u;
  uint32_t fixed_total_rows_ = 0u;
  uint32_t bitset_words_ = 0u;
  uint32_t dyn_head_ = 0u;
  uint32_t dyn_count_ = 0u;

  bool has_synced_ = false;
  bool force_resync_on_next_ = false;
  uint32_t synced_slot_base_ = 0u;
  size_t synced_len_ = 0u;
  uint64_t synced_prefix_hash_ = 0ULL;

  std::vector<uint64_t> static_bitset_;
  std::vector<uint64_t> present_bitset_;
  std::vector<uint32_t> vocab_map_;
  std::array<uint32_t, kDynamicDraftVocabCap> dyn_ring_{};
  std::array<uint16_t, kDynamicDraftVocabCap> dirty_order_{};
  std::array<uint8_t, kDynamicDraftVocabCap> dirty_flags_{};
};

/// v1.6 Ticket 07: Zero-allocation fixed-512-slot dynamic prompt-context bonus token tracker
/// paired with `xe::gemv::draft_head_with_bonus_f32` (`W4_XE` static pruned head + up to 512
/// exact `W8_XE` conversation-specific rows, unused slots padded with `0xFFFFFFFFu`).
class DynamicDraftBonusTracker {
 public:
  static constexpr uint32_t kCapacity = xe::gemv::kScreenedMaxBonusTokens;  // 512

  /// Overflow-safe bitset word count for `full_vocab_size` tokens (0 if invalid).
  static uint32_t bitset_words_for(uint32_t full_vocab_size) noexcept;
  void init(uint32_t full_vocab_size, const uint32_t* static_ids, uint32_t static_count);
  void clear_dynamic() noexcept;
  void request_resync() noexcept {
    has_synced_ = false;
    force_resync_on_next_ = true;
  }

  uint32_t full_vocab_size() const noexcept { return full_vocab_size_; }
  uint32_t static_rows() const noexcept { return static_rows_; }
  uint32_t total_logit_rows() const noexcept { return static_rows_ + kCapacity; }
  uint32_t active_bonus_count() const noexcept { return bonus_count_; }
  const uint32_t* bonus_ids() const noexcept { return bonus_ids_.data(); }
  const uint32_t* vocab_map() const noexcept {
    return vocab_map_.empty() ? nullptr : vocab_map_.data();
  }
  bool contains(uint32_t token_id) const noexcept;

  /// Incrementally scan `history[0..history_len)` (+ optional `extra_token`) and update the
  /// fixed 512-slot `0xFFFFFFFFu`-padded `bonus_ids()` + `vocab_map()`. Returns true iff any slot
  /// changed since the previous sync (requiring a `2 KiB` H2D copy). Zero heap allocations.
  bool sync_history(const uint32_t* history,
                    size_t history_len,
                    uint32_t slot_base,
                    bool* out_rewound = nullptr,
                    uint32_t extra_token = xe::gemv::kScreenedInvalidTokenId) noexcept;

 private:
  uint32_t full_vocab_size_ = 0u;
  uint32_t static_rows_ = 0u;
  uint32_t bitset_words_ = 0u;
  uint32_t bonus_head_ = 0u;
  uint32_t bonus_count_ = 0u;

  bool has_synced_ = false;
  bool force_resync_on_next_ = false;
  uint32_t synced_slot_base_ = 0u;
  size_t synced_len_ = 0u;
  uint64_t synced_prefix_hash_ = 0ULL;

  std::vector<uint64_t> present_bitset_;
  std::vector<uint32_t> vocab_map_;
  std::array<uint32_t, kCapacity> bonus_ids_{};
};

struct MtpDecodeKvUpkeepPlan {
  bool run = false;
  uint32_t slot_lo = 0u;
  uint32_t rows = 0u;
  bool prepend_prev_backbone_last = false;
  uint32_t res_hc_first_row = 0u;
  uint32_t res_hc_rows = 0u;
  uint32_t token_hist_first_pos = 0u;
  bool zero_skipped_in_commit = false;
  uint32_t zero_skipped_pos = 0u;
};

/// Ticket 02 (v1.6) cold-review fix: a rewind re-commits a prefix whose MTP KV + Indexer slots
/// `[0, pos0 + keep_n)` are already populated by the verify's draft chain, so it must NOT run the
/// skipped-draft upkeep (which would prepend the already-overwritten h_backbone_last into slot
/// `pos0 - 1`). Pure seam for `Qwen4MtpRunner::rewind_committed_tail` and unit tests.
inline bool rewind_committed_tail_skipped_mtp_draft() noexcept { return false; }

/// Pure host planner for zero-hole MTP KV upkeep in `commit_and_rollback`.
MtpDecodeKvUpkeepPlan plan_mtp_decode_kv_upkeep(bool prompt_kv_enabled,
                                                bool zero_hole_enabled,
                                                bool skipped_mtp_draft,
                                                uint32_t pos0,
                                                uint32_t M,
                                                uint32_t accepted_count,
                                                uint32_t old_mtp_seq,
                                                uint32_t max_seq_len) noexcept;

/// Parse `ARCJET_SLOT_GRAPH_CACHE` (default `4`, clamped to `1..4`; `1` restores single-slot rerecord).
uint32_t parse_slot_graph_cache_ways(const char* env_val,
                                     uint32_t default_ways = kMaxSlotGraphCacheWays) noexcept;

/// 4-way per-`slot_base` LRU recorded-graph cache policy (shared by `Qwen4DecodeGraph` and
/// `Qwen4MtpRunner`). Zero heap allocations.
class SlotGraphLruPolicy {
 public:
  struct LookupResult {
    uint32_t entry_index = 0u;
    bool hit = false;
    bool evicted = false;
    uint32_t evicted_slot_base = 0u;
  };

  explicit SlotGraphLruPolicy(uint32_t ways = kMaxSlotGraphCacheWays) noexcept { set_ways(ways); }

  void set_ways(uint32_t ways) noexcept;
  uint32_t ways() const noexcept { return ways_; }
  LookupResult lookup_or_assign(uint32_t slot_base) noexcept;
  void invalidate_all() noexcept;
  bool is_resident(uint32_t slot_base) const noexcept;

  uint64_t hits() const noexcept { return hits_; }
  uint64_t misses() const noexcept { return misses_; }
  uint64_t evictions() const noexcept { return evictions_; }
  uint64_t invalidations() const noexcept { return invalidations_; }

 private:
  struct Entry {
    uint32_t slot_base = 0u;
    uint64_t last_touch = 0ULL;
    bool valid = false;
  };

  uint32_t ways_ = kMaxSlotGraphCacheWays;
  uint64_t clock_ = 0ULL;
  uint64_t hits_ = 0ULL;
  uint64_t misses_ = 0ULL;
  uint64_t evictions_ = 0ULL;
  uint64_t invalidations_ = 0ULL;
  std::array<Entry, kMaxSlotGraphCacheWays> entries_{};
};

/// Decide whether wide/tree verify (`M >= 8`) routes dense projections + routed MoE through XMX
/// (`xe::gemm::matmul_f32` / `xe::gemm::moe_swiglu_prefill` with `auto_barrier = true`).
bool resolve_wide_verify_xmx(uint32_t M,
                             uint32_t hidden_size,
                             bool is_sampled,
                             const char* env_xmx,
                             const char* env_simt) noexcept;

/// Exact position-keyed Philox ICLR-2025 Block Verification (or Leviathan-Chen when
/// `ARCJET_BLOCK_VERIFY=0`) operating purely on compact on-device `TokenSelectTopKOutput`
/// target candidates and `K` normalized sparse draft distributions (`0 < top_k <= 256`, zero
/// full-logit D2H downloads!).
/// `draft_active_probs == nullptr` means every draft token is a point mass (`q(d) = 1`).
/// When `emit_bonus_at_leaf == false` (v3.0 exact `TV == 0.0` row-less leaf), only `K` target
/// rows (`0..K-1`) are read and when all `K` draft tokens accept (`tau == K`), returns
/// `accepted_count = K` with `emitted_tokens = draft_tokens[0..K-1]` and NO bonus token.
VerifyDecision verify_draft_stochastic_sparse_topk(
    const uint32_t* draft_tokens,
    const xe::gemv::TokenSelectTopKOutput* draft_active_probs,
    uint32_t K,
    const xe::gemv::TokenSelectTopKOutput* target_topk_rows,
    float temperature,
    float top_p,
    uint32_t top_k,
    uint64_t seed64,
    uint32_t pos0,
    float min_p = 0.0f,
    bool emit_bonus_at_leaf = true);

/// v2.1 SPEC-3B + v3.0 row-less leaf (zero-alloc `*_into` hot path): Lossless `TV == 0.0`
/// stochastic Block Verification writing directly into caller-owned `emitted_out` (and optionally
/// reusing caller-owned full-logit scratch vectors to avoid per-step heap allocations).
uint32_t verify_draft_stochastic_auto_topk_or_full_into(
    const uint32_t* draft_tokens,
    const xe::gemv::TokenSelectTopKOutput* draft_active_probs,
    uint32_t K,
    const xe::gemv::TokenSelectTopKOutput* target_topk_rows,
    const float* target_full_logits_rows,
    uint32_t vocab_size,
    float temperature,
    float top_p,
    uint32_t top_k,
    float min_p,
    uint64_t seed64,
    uint32_t pos0,
    std::vector<uint32_t>& emitted_out,
    bool* out_used_full_logits = nullptr,
    bool emit_bonus_at_leaf = true,
    std::vector<std::pair<uint32_t, float>>* cands_scratch = nullptr,
    std::vector<SparseProb>* target_probs_scratch = nullptr,
    std::vector<SparseProb>* residual_scratch = nullptr);

/// v2.1 SPEC-3B + v3.0 row-less leaf: Lossless `TV == 0.0` stochastic Block Verification for
/// `top_k == 0` / `min_p > 0` / arbitrary `top_k`: uses compact `target_topk_rows`
/// (`count <= 256` + `z_all_{hi,lo}`) whenever top-256 mathematically covers 100% of the
/// full-vocabulary `top_k`/`min_p`/`top_p` target mass, and seamlessly falls back to
/// `target_full_logits_rows` (`[num_rows, vocab_size]`) whenever tail probability mass outside
/// top-256 is non-zero (`*out_used_full_logits = true`). When `emit_bonus_at_leaf == false` and
/// `K > 0`, `num_rows == K` (row `K` is never read and no bonus token is emitted at `tau == K`).
VerifyDecision verify_draft_stochastic_auto_topk_or_full(
    const uint32_t* draft_tokens,
    const xe::gemv::TokenSelectTopKOutput* draft_active_probs,
    uint32_t K,
    const xe::gemv::TokenSelectTopKOutput* target_topk_rows,
    const float* target_full_logits_rows,
    uint32_t vocab_size,
    float temperature,
    float top_p,
    uint32_t top_k,
    float min_p,
    uint64_t seed64,
    uint32_t pos0,
    bool* out_used_full_logits = nullptr,
    bool emit_bonus_at_leaf = true);

/// v3.0 Track W1-3: Compact 24-byte greedy draft confidence staging row matching the leading
/// `token_select_topk_copy_bytes(1u)` bytes of `TokenSelectTopKOutput` (16-byte header + top-1
/// candidate). Avoids copying `2,040 B/step` of uninitialized tail over D2H on greedy drafts.
struct DraftGreedyConfRow {
  xe::gemv::TokenSelectTopKHeader header{};
  xe::gemv::TokenSelectCandidate top0{};
};
static_assert(sizeof(DraftGreedyConfRow) == xe::gemv::token_select_topk_copy_bytes(1u),
              "DraftGreedyConfRow must match token_select_topk_copy_bytes(1u) (24 bytes)");

/// Sentinel `DraftGreedyConfRow` pre-seeded into `topk_out_dev->candidates[0]` before
/// `token_select_topk(..., top_k=1, compute_z_all=true)` so an all-`-Inf`/NaN logit row
/// (`actual_k == 0`) deterministically yields `kTokenSelectInvalidId` (`0xFFFFFFFFu`) instead of
/// leaking a stale scratch token ID.
constexpr DraftGreedyConfRow make_draft_greedy_conf_sentinel() noexcept {
  DraftGreedyConfRow row{};
  row.top0.logit = 0.0f;
  row.top0.id = xe::gemv::kTokenSelectInvalidId;
  return row;
}

/// v3.0 Track W1-3: Extract greedy full-vocab `1 / (z_all_hi + z_all_lo)` confidence from a
/// compact 24-byte `DraftGreedyConfRow` (returns `false` and fail-open `1.0f` if `count == 0`
/// or `z_all` is non-finite / `< 1.0`).
bool extract_draft_greedy_confidence(const DraftGreedyConfRow& row,
                                     float* out_max_q,
                                     float* out_drawn_qx) noexcept;

/// v3.0 Track W1-3: Extract pre-sample `max_q` and realized `drawn_qx` from a `TokenSelectTopKOutput`
/// row (`is_sampled_probs == true` reads active candidate probabilities from `token_select_sample`;
/// `is_sampled_probs == false` reads exact full-vocab `1 / (z_all_hi + z_all_lo)` from greedy
/// `token_select_topk(..., top_k=1, compute_z_all=true)`). Returns `false` (setting outputs to
/// `1.0f` fail-open) when the row lacks valid confidence data.
bool extract_draft_topk_confidence(const xe::gemv::TokenSelectTopKOutput& topk,
                                   uint32_t drawn_token,
                                   bool is_sampled_probs,
                                   float* out_max_q,
                                   float* out_drawn_qx) noexcept;

/// v3.0 Track W1-3: Allocation-free JSONL formatter for opt-in `ARCJET_DUMP_DRAFT_LOG=<path>`.
/// Formats `(depth, draft_pmax, accepted_len)` plus calibration fields into `buf[0..buf_bytes-1]`
/// (always NUL-terminated, finite-clamped). Returns bytes written excluding NUL.
size_t format_draft_log_jsonl_line(char* buf,
                                   size_t buf_bytes,
                                   uint32_t pos0,
                                   bool sampled,
                                   uint32_t drafted_k,
                                   uint32_t verified_k,
                                   uint32_t verify_rows,
                                   bool emit_bonus,
                                   uint32_t accepted_len,
                                   uint32_t emitted_len,
                                   const float* draft_pmax,
                                   const float* draft_qx) noexcept;

// ============================================================================
// Ticket 45a -- `TreeWY` Snapshot-Free Hybrid MTP + SuffixDecoding Tree Seams
// ============================================================================

inline constexpr uint32_t kMaxTreeNodes = 16u;
inline constexpr uint32_t kMaxHybridTreeActiveNodes = 12u;
inline constexpr float kTreeSecondaryRatioMin = 0.18f;
inline constexpr float kTreeEvictTop1Prob = 0.92f;
inline constexpr float kTreeSuffixDefaultTau = 0.45f;

/// Strict boolean parser for `ARCJET_MTP_TREE`:
///   - `nullptr` or `""` -> `Ok(default_enabled)` (opt-in default `false` for clean A/B)
///   - `"1" | "true" | "on"` (case-insensitive) -> `Ok(true)`
///   - `"0" | "false" | "off"` (case-insensitive) -> `Ok(false)`
///   - anything else -> `Err(ErrorCode::INVALID_ARGUMENT)`
Result<bool> parse_mtp_tree_env(const char* env_value, bool default_enabled = false);

enum class TreeNodeSource : uint8_t {
  kRoot = 0,
  kMtpPrimary = 1,
  kMtpSecondary = 2,
  kSuffix = 3,
};

struct HybridTreeBuildInput {
  uint32_t cur_token = 0u;
  const uint32_t* primary_tokens = nullptr;
  uint32_t primary_len = 0u;
  float step1_p1 = 0.0f;
  const uint32_t* secondary_tokens = nullptr;
  uint32_t secondary_len = 0u;
  float step1_p2 = 0.0f;
  const uint32_t* suffix_tokens = nullptr;
  uint32_t suffix_len = 0u;
  float suffix_score = 0.0f;
  float suffix_tau = kTreeSuffixDefaultTau;
  float secondary_ratio_min = kTreeSecondaryRatioMin;
  float evict_p1_thresh = kTreeEvictTop1Prob;
  uint32_t max_rem = 16u;
  bool compact_b = true;  // Ticket 53: unpadded B in {5, 6} when ARCJET_TREE_SPEC_COMPACT_B=1
};

struct HybridCandidateTree {
  bool is_tree = false;
  bool evicted_to_linear = false;
  bool has_secondary_branch = false;
  bool has_suffix_branch = false;
  uint32_t linear_k = 0u;
  uint32_t active_b = 0u;
  uint32_t padded_b = 0u;

  std::array<uint32_t, kMaxTreeNodes> tokens{};
  std::array<int8_t, kMaxTreeNodes> parent{};
  std::array<uint8_t, kMaxTreeNodes> depth{};
  std::array<uint16_t, kMaxTreeNodes> ancestor_mask{};
  std::array<TreeNodeSource, kMaxTreeNodes> source{};

  std::array<uint8_t, kMaxTreeNodes> num_children{};
  std::array<std::array<uint8_t, 4>, kMaxTreeNodes> children{};

  xe::seq::TreeTopologyPacked packed_topo{};
};

/// Build a compact `B <= 12` (padded to XMX `B in {8, 12}`) hybrid `MTP Subtree + Suffix Branch`
/// candidate tree with prefix-trie sibling deduplication and `EVICT` (`p_1 > 0.92` without
/// disjoint Suffix) automatic collapse to linear `K <= 4` verification. Zero heap allocations.
HybridCandidateTree build_hybrid_candidate_tree(const HybridTreeBuildInput& in) noexcept;

struct TreeEngramChain {
  std::array<uint32_t, 24> ctx{};
  uint32_t pos0 = 0u;
  uint32_t start_node = 0u;
  uint32_t count = 0u;
};

struct TreeEngramChainPlan {
  std::array<TreeEngramChain, kMaxTreeNodes> chains{};
  uint32_t num_chains = 0u;
};

/// Decompose a `B <= 16` candidate tree into contiguous linear ancestor-to-descendant chains
/// (`parent[t] == t - 1`), prepending up to 7 true committed-prefix + tree-ancestor tokens per
/// chain so `EngramPrefetcher::prefetch_async` hashes exact 2..8-gram lineage windows without
/// sibling contamination. Zero heap allocations.
void plan_tree_engram_chains(const HybridCandidateTree& tree,
                             const uint32_t* committed_history,
                             uint32_t pos0,
                             TreeEngramChainPlan& out) noexcept;

/// Stack-backed fixed-capacity token list for zero-allocation hot-path tree verification.
template <size_t Cap>
struct FixedTokenList {
  static_assert(Cap > 0u, "FixedTokenList capacity must be non-zero");

  std::array<uint32_t, Cap> data_{};
  uint32_t len_ = 0u;

  size_t size() const noexcept { return static_cast<size_t>(len_); }
  static constexpr size_t capacity() noexcept { return Cap; }
  bool empty() const noexcept { return len_ == 0u; }

  uint32_t* data() noexcept { return data_.data(); }
  const uint32_t* data() const noexcept { return data_.data(); }
  uint32_t* begin() noexcept { return data_.data(); }
  uint32_t* end() noexcept { return data_.data() + len_; }
  const uint32_t* begin() const noexcept { return data_.data(); }
  const uint32_t* end() const noexcept { return data_.data() + len_; }

  uint32_t& operator[](size_t i) noexcept { return data_[i]; }
  const uint32_t& operator[](size_t i) const noexcept { return data_[i]; }
  uint32_t& front() noexcept { return data_[0]; }
  const uint32_t& front() const noexcept { return data_[0]; }
  uint32_t& back() noexcept { return data_[len_ - 1u]; }
  const uint32_t& back() const noexcept { return data_[len_ - 1u]; }

  void clear() noexcept { len_ = 0u; }
  void reserve(size_t) noexcept {}
  void push_back(uint32_t tok) noexcept {
    if (len_ < static_cast<uint32_t>(Cap)) {
      data_[len_++] = tok;
    }
  }

  bool operator==(const FixedTokenList& o) const noexcept {
    if (len_ != o.len_) return false;
    for (uint32_t i = 0u; i < len_; ++i) {
      if (data_[i] != o.data_[i]) return false;
    }
    return true;
  }

  bool operator==(const std::vector<uint32_t>& v) const noexcept {
    if (static_cast<size_t>(len_) != v.size()) return false;
    for (uint32_t i = 0u; i < len_; ++i) {
      if (data_[i] != v[i]) return false;
    }
    return true;
  }
};

struct TreeVerifyDecision {
  uint32_t accepted_count = 0u;
  uint32_t commit_n = 1u;
  uint32_t terminal_node = 0u;
  uint32_t path_lo = 0u;
  uint32_t path_hi = 0u;
  std::array<uint8_t, kMaxTreeNodes> path_nodes{};
  FixedTokenList<kMaxTreeNodes> emitted_tokens{};
  bool accepted_secondary = false;
  bool accepted_suffix = false;
};

/// Exact greedy (`temperature == 0`) candidate tree verification (`100%` greedy identity).
TreeVerifyDecision verify_tree_greedy(const HybridCandidateTree& tree,
                                      const uint32_t* target_argmax);

/// v1.9: Advance a dormant `TokenConstraint` across all committed tokens of a solo `TreeWY`
/// `TreeVerifyDecision` BEFORE GPU/KV commit. If accepting an intermediate token activates
/// `constraint->active()`, truncates `dec` (`emitted_tokens`, `commit_n`, `accepted_count`,
/// `terminal_node`, `accepted_secondary`, `accepted_suffix`, `path_nodes`, `path_lo`, `path_hi`)
/// at that boundary so zero unconstrained tokens leak past activation.
void apply_dormant_constraint_to_tree_decision(TreeVerifyDecision& dec,
                                               const HybridCandidateTree& tree,
                                               TokenConstraint* constraint);

/// Exact position-keyed Philox deterministic-proposal (`q_r = delta_{x_r}`) sampled tree walk for
/// wide-vocab sampling (`top_k == 0 || top_k > 256`, matching on-device `target_sampled[cur]` at
/// logical depth `pos0 + depth[cur]`; provably equivalent to sequential point-mass Leviathan-Chen
/// with analytical `TV == 0.0`).
TreeVerifyDecision verify_tree_sampled_pointmass(const HybridCandidateTree& tree,
                                                 const uint32_t* target_sampled_per_node);

/// Sample `(tok1, tok2)` without replacement from a normalized/unnormalized sparse MTP draft
/// distribution `step_probs` (`tok1 ~ q`, and when `p_top2 / p_top1 >= secondary_ratio_min` and
/// `1 - q(tok1) > 1e-12`, `tok2 ~ q(. != tok1) / (1 - q(tok1))`). Returns true when `tok2` is a
/// valid distinct secondary branch token.
bool sample_tree_neural_top2_without_replacement(
    const xe::gemv::TokenSelectTopKOutput& step_probs,
    uint64_t seed64,
    uint32_t seq_pos,
    uint32_t* out_tok1,
    float* out_top1_prob,
    uint32_t* out_tok2,
    float* out_top2_prob,
    uint32_t subseq_base = 0x51u,
    float secondary_ratio_min = kTreeSecondaryRatioMin) noexcept;

/// Exact sequential multi-candidate Leviathan-Chen / SpecInfer residual rejection across mixed
/// neural (`kMtpPrimary` ~ `q_1`, `kMtpSecondary` ~ `q_2(. | x_1)`) and deterministic SuffixDecoding
/// (`kSuffix` ~ `delta_d`) children at `temperature > 0` (`analytical TV == 0.0`, `0 B` full-logit
/// D2H).
TreeVerifyDecision verify_tree_stochastic_multicandidate(
    const HybridCandidateTree& tree,
    const xe::gemv::TokenSelectTopKOutput* node_neural_draft_probs,
    const bool* node_has_neural_draft,
    const xe::gemv::TokenSelectTopKOutput* target_topk_rows,
    float temperature,
    float top_p,
    uint32_t top_k,
    uint64_t seed64,
    uint32_t pos0);

/// v1.8 Ticket 08: Fused small-M (`M = 1..16`) Hyper-Connection dispatch mode.
enum class HcFusedSmallMMode : uint8_t {
  kUnfused = 0,
  kW4G32Fp16Inj = 1,   // T04 W4_XE(g32) sym/asym + optional separate FP16_XE hc_inject
  kW8G32Fp16Inj = 2,   // T04 W8_XE/Q8_0_XE(g32) + optional separate FP16_XE hc_inject
  kLegacySmallM = 3,   // Legacy M = 1..5 fused down_inject / up_mix_collapse
};

/// Decoupled `M = 1..16` fused HC down+SiLU+split dispatch mode (supports mixed-dtype HC layers
/// such as `Q8_0_XE` down + `Q6_K_XE` up and `Q5_K_XE` down + `Q5_K_XE` up across all `M = 1..16`).
enum class HcFusedDownMode : uint8_t {
  kUnfused = 0,
  kW4G32Fp16Inj = 1,
  kW8G32Fp16Inj = 2,
  kQ5KXe = 3,
  kLegacySmallM = 4,
};

/// Decoupled `M = 1..16` fused HC up+sigmoid+collapse dispatch mode.
enum class HcFusedUpMode : uint8_t {
  kUnfused = 0,
  kW4G32 = 1,
  kW8G32 = 2,
  kQ5KXe = 3,
  kQ6KXe = 4,
  kLegacySmallM = 5,
};

/// v1.8 Ticket 08: Resolve single-pass fused HC mode for `M` rows (`1..16`), supporting both
/// fused `hc_*_down_inject` and split `W4_XE(g32)`/`W8_XE(g32)` + `FP16_XE` `hc_inject`.
HcFusedSmallMMode hc_fused_small_m_mode(const HcLayerWeights& hc,
                                        uint32_t M,
                                        bool with_inject) noexcept;

HcFusedDownMode hc_fused_down_mode(const HcLayerWeights& hc,
                                   uint32_t M,
                                   bool with_inject,
                                   uint32_t hc_lowrank,
                                   uint32_t hc_count) noexcept;

HcFusedUpMode hc_fused_up_mode(const HcLayerWeights& hc,
                               uint32_t M,
                               uint32_t hidden_size,
                               uint32_t hc_count) noexcept;

/// v1.8 Ticket 08: Resolve `VerifyLinearRoute` via T04 `VerifyDispatchPlan` (`is_router=true`
/// guarantees FP32/FP16_XE routers NEVER route to `kGemmPrefill` or `kXmxVerify`).
xe::mtp::VerifyLinearRoute resolve_verify_linear_route(
    const xe::QuantMatrixView& W,
    uint32_t M,
    bool is_router,
    const xe::mtp::VerifyDispatchOptions& opts) noexcept;

/// v1.8 Ticket 08: True when `M` rows fit inside the DeltaNet delta tape (`1..16`, raised from 5).
bool verify_tape_supports_rows(MtpRollbackMode mode, uint32_t M) noexcept;

/// v1.8 Ticket 08: T07 `SlotPool` `809,088 / 819,200` near-capacity speculative verification clamp.
/// Delegates directly to `clamp_speculative_verify_rows(...)` so speculative trees and copy blocks
/// can NEVER overrun `slot_rows` or `pool_rows`.
uint32_t safe_speculative_verify_budget(uint32_t slot_base,
                                        uint32_t slot_rows,
                                        uint32_t seq_len,
                                        uint32_t pool_rows,
                                        uint32_t requested_m) noexcept;

/// v1.8 Ticket 08: Strict case-insensitive env parsers for TreeWY, HCW_LAZY, and QSA_SKIP.
bool parse_treewy_env(const char* raw, bool default_val = true) noexcept;
bool parse_hcw_lazy_env(const char* raw, bool default_val = true) noexcept;
bool parse_qsa_skip_env(const char* raw, bool default_val = true) noexcept;

/// v1.8 Ticket 08: Double-buffered `TreeWY + HCW_LAZY` deferred DeltaNet commit controller.
/// Alternates `active_slot` in `{0, 1}` so `prev_tape_*` NEVER aliases `cur_tape_*` across
/// consecutive speculative verification steps, and tracks idempotent explicit flushes.
struct LazyDeltaNetState {
  uint32_t active_slot = 0u;
  uint32_t pending_slot = 0u;
  uint32_t pending_commit_n = 0u;
  uint32_t pending_path_lo = 0u;
  uint32_t pending_path_hi = 0u;
  uint64_t flush_count = 0ULL;

  bool has_pending() const noexcept { return pending_commit_n > 0u; }

  /// v1.8 Review 1 (#4): Always returns a slot strictly distinct from `active_slot` so
  /// `prev_tape_decay_dev` NEVER aliases `tape_decay_dev` even on step 0 or post-flush!
  uint32_t non_aliasing_prev_slot() const noexcept {
    return has_pending() ? (pending_slot & 1u) : ((active_slot & 1u) ^ 1u);
  }

  void defer_commit(uint32_t commit_n, uint32_t path_lo, uint32_t path_hi) noexcept {
    if (commit_n == 0u) return;
    pending_slot = active_slot;
    pending_commit_n = commit_n;
    pending_path_lo = path_lo;
    pending_path_hi = path_hi;
    active_slot ^= 1u;
  }

  void consume_in_fused_verify() noexcept {
    pending_commit_n = 0u;
    pending_path_lo = 0u;
    pending_path_hi = 0u;
  }

  bool mark_flushed() noexcept {
    if (pending_commit_n == 0u) return false;
    pending_commit_n = 0u;
    pending_path_lo = 0u;
    pending_path_hi = 0u;
    ++flush_count;
    return true;
  }

  void reset() noexcept {
    active_slot = 0u;
    pending_slot = 0u;
    pending_commit_n = 0u;
    pending_path_lo = 0u;
    pending_path_hi = 0u;
  }
};

/// v1.8 Ticket 08: Exact lossless `QSA_SKIP` plan for a verify/decode step of `B` tokens at `pos0`.
/// - `skip_idx_q_and_score` is 100% lossless whenever `pos0 + B <= budget`.
/// - `skip_idx_k_proj` is 100% lossless ONLY when `pos0 + B <= budget` AND `max_seq_len <= budget`
///   (if the conversation can later grow past `budget`, `idx_k` pools `[0..511]` stay populated).
struct QsaSkipDecision {
  bool skip_idx_q_and_score = false;
  bool skip_idx_k_proj = false;
  uint32_t use_compact_arg = 0u;
};

QsaSkipDecision plan_qsa_skip(uint32_t pos0,
                              uint32_t B,
                              uint32_t budget,
                              uint32_t max_seq_len,
                              bool qsa_skip_env_enabled,
                              bool include_tree_pools = true) noexcept;

/// v1.8 Review 1 (#4, #5): Pure runtime eligibility gate for `TreeWY` verification.
/// Requires `ARCJET_TREEWY=1`, FP32 DeltaNet state, ping-pong tape rollback mode,
/// `KvQuantMode::Q8G32`, and supported DeltaNet head dims (`head_k_dim == 128 && head_v_dim == 128`).
bool treewy_runtime_eligible(bool env_enabled,
                             bool deltanet_bf16,
                             MtpRollbackMode rollback_mode,
                             KvQuantMode kv_quant,
                             uint32_t head_k_dim,
                             uint32_t head_v_dim) noexcept;

/// v1.8 Review 1 (#10): Pure host gate deciding whether a greedy/sampled speculative step enters
/// the v1.8 `TreeWY + HCW_LAZY + QSA_SKIP + TwoLevelScreenedHead + NgramCascade` path (default ON
/// even in GPU-only mode without EAGLE-3 or hetero MoE!).
bool v18_cascade_step_eligible(bool treewy_enabled,
                               uint32_t max_rem,
                               bool constraint_active,
                               uint32_t pos0,
                               uint32_t indexer_budget,
                               bool qsa_i8_enabled,
                               bool sampled,
                               float min_p,
                               uint32_t top_k) noexcept;

/// v1.8 Review 1 (#12): Maximal primary linear prefix `[0 .. lin_n)` of `tree` where
/// `tree.parent[i] == i - 1` (safe slice to overlap with `Eagle3CpuDrafter::submit_fc_async`).
uint32_t eagle3_linear_prefix_len(const HybridCandidateTree& tree) noexcept;

/// v1.8 spec-opt: True iff `tree` has `active_b >= 2` and forms a branchless linear chain
/// (`parent[0] == -1` and `parent[i] == i - 1` for all `i in 1..active_b-1`).
bool tree_is_linear_chain(const HybridCandidateTree& tree) noexcept;

/// v1.8 spec-opt: Pure host gate selecting the fast linear-chain verify + commit path
/// (`run_verify_batch` + `commit_and_rollback` with `deltanet_recurrent_pingpong_f4_v2`,
/// `qsa_flash_decode_gqa8_split_q8g32`, async Engram overlap, and pre-recorded mutable commit)
/// whenever a cascade proposal is a branchless linear chain and EAGLE-3 taps are inactive.
bool v18_cascade_should_use_linear_verify(const HybridCandidateTree& tree,
                                          bool eagle3_active,
                                          bool sampled,
                                          uint32_t verify_rows_cap,
                                          uint32_t verify_topk_cap,
                                          bool env_linear_fast_enabled = true) noexcept;

/// v1.8 Review 1 (#12): Returns `true` iff the accepted path diverged from the linear prefix
/// submitted to `submit_fc_async`, requiring async `fc.q8` cache invalidation before `push_aux`.
bool eagle3_decision_diverges_from_linear_prefix(const TreeVerifyDecision& dec,
                                                 uint32_t submitted_lin_n) noexcept;

/// v1.8 Ticket 08 (Req 3): Effective Stage-3 K2 for TwoLevelScreenedHead (`K2=64` greedy,
/// `K2=128` sampled `temp > 0` for exact `TV == 0.0` `verify_tree_stochastic_multicandidate`).
uint32_t two_level_head_k2_for_mode(bool is_greedy, uint32_t requested_top_k = 0u) noexcept;

/// v1.8 Ticket 08 (Req 3): Build `blk.40` draft-head TwoLevelHeadConfig (`MTP_SCREEN_V=16384`,
/// `K1=512`, `K2=32`, `top_outl=32`, clamped cleanly to small test vocabs).
xe::gemv::TwoLevelHeadConfig two_level_draft_head_config(
    uint32_t vocab_rows,
    uint32_t hidden_size,
    uint32_t top_outl = xe::gemv::kTwoLevelMaxOutliers) noexcept;

/// v1.8 Ticket 08 (Req 3): Score `M` (`1..16`) backbone verify rows on CPU T-MAC via
/// `TwoLevelScreenedHead` (`K2=64` greedy / `K2=128` sampled with `forced_row_ids` so draft
/// candidate tokens always receive exact W8_XE Stage-3 logits for `TV == 0.0`).
Result<void> score_verify_rows_two_level_cpu(const xe::gemv::TwoLevelScreenedHead& head,
                                             const float* X_rows,
                                             uint32_t M,
                                             bool is_greedy,
                                             const uint32_t* forced_row_ids,
                                             uint32_t* argmax_out,
                                             xe::gemv::TokenSelectTopKOutput* topk_out);

/// v1.8 Ticket 08 (Req 4): Resolve 0-indexed EAGLE-3 backbone tap layers dynamically from model
/// depth and optional `.e3` header (returns `{1, 19, 37}` on 40-layer Qwen4, independent of
/// `ArcjetModelConfig::ple_layer_id`).
std::array<uint32_t, 3> resolve_eagle3_tap_layers(
    uint32_t num_hidden_layers,
    const Eagle3HeaderInfo* hdr = nullptr) noexcept;

/// v1.8 Ticket 08 (Req 4): Strict boolean parser for `ARCJET_NGRAM_CASCADE` (default `true`).
bool parse_ngram_cascade_env(const char* raw, bool default_val = true) noexcept;

/// v1.8 Ticket 08 (Req 4): Convert `DraftTreeProposal` (from `Eagle3CpuDrafter` / `NgramCascade`)
/// into `HybridCandidateTree` consumable by `TreeWY` verification (`active_b <= min(16, max_rem)`).
HybridCandidateTree draft_tree_proposal_to_hybrid(const DraftTreeProposal& prop,
                                                  uint32_t max_rem = kMaxTreeNodes) noexcept;

/// v1.8 Ticket 08 (Req 4): Full 3-stage `ARCJET_NGRAM_CASCADE` + `Eagle3CpuDrafter` + screened
/// `blk.40` drafting seam (gracefully falls back to screened `blk.40` `K=3` when `eagle3 == nullptr`).
struct V18CascadeContext {
  uint32_t cur_token = 0u;
  const uint32_t* history = nullptr;
  size_t history_len = 0u;
  uint32_t max_rem = kMaxTreeNodes;
  bool ngram_cascade_enabled = true;
  bool sampled_mode = false;
  uint64_t sample_seed = 0ULL;
  uint32_t sample_pos0 = 0u;
  /// When `true`, `history[0..history_len)` is the committed prefix strictly before `cur_token`
  /// (logical suffix `[history..., cur_token]`), allowing `NgramCascade::sync_history_with_tail`
  /// to run with zero copy/mutation/allocation at any context length when EAGLE-3 is inactive.
  bool has_tail_token = false;
  /// When `eagle3 == nullptr`, Stage 3 leaf grafting caps `B <= 8` and requires `>= 4`-token
  /// suffix matches on code/tool (`true`) or `>= 6`-token matches on non-code prose (`false`).
  bool is_code_or_tool = true;
  /// Desired neural fallback draft depth `K in 1..4` (honors Adaptive-K / configured `draft_k`).
  uint32_t neural_k = 3u;
};

// ============================================================================
// v1.8 perf-boost: 32-way TreeWY + Cached Hetero MoE Command-List LRU & Plans
// ============================================================================

inline constexpr uint32_t kTreeVerifyCacheSlots = 32u;
inline constexpr uint32_t kHeteroTreeCacheSlots = 16u;
inline constexpr uint32_t kHeteroLegacyCacheSlots = 8u;

struct TreeVerifyGraphKey {
  bool valid = false;
  uint32_t B = 0u;
  bool qsa_skip = false;
  bool skip_idx_k = false;
  uint32_t active_slot = 0u;
  uint32_t prev_slot = 0u;
  VerifyReadoutMode readout_mode = VerifyReadoutMode::kGreedyArgmax;
  uint32_t slot_base = 0u;
  bool eagle3_overlap = false;
  bool linear_chain = false;
  bool use_qsa_mask = false;
  bool use_shared_verify = false;
  bool radix_active = false;
  bool screened_head = false;
  bool min_p_active = false;
  bool dflash2_capture = false;
  bool mrope_active = false;

  bool operator==(const TreeVerifyGraphKey& o) const noexcept {
    return valid && o.valid && B == o.B && qsa_skip == o.qsa_skip &&
           skip_idx_k == o.skip_idx_k && active_slot == o.active_slot &&
           prev_slot == o.prev_slot && readout_mode == o.readout_mode &&
           slot_base == o.slot_base && eagle3_overlap == o.eagle3_overlap &&
           linear_chain == o.linear_chain && use_qsa_mask == o.use_qsa_mask &&
           use_shared_verify == o.use_shared_verify && radix_active == o.radix_active &&
           screened_head == o.screened_head && min_p_active == o.min_p_active &&
           dflash2_capture == o.dflash2_capture && mrope_active == o.mrope_active;
  }
};

struct HeteroLegacyGraphKey {
  bool valid = false;
  uint32_t M = 0u;
  bool use_qsa_mask = false;
  bool use_shared_verify = false;
  bool radix_active = false;
  bool min_p_active = false;
  bool screened_head = false;
  bool dflash2_capture = false;
  bool mrope_active = false;
  VerifyReadoutMode readout_mode = VerifyReadoutMode::kGreedyArgmax;
  uint32_t slot_base = 0u;

  bool operator==(const HeteroLegacyGraphKey& o) const noexcept {
    return valid && o.valid && M == o.M && use_qsa_mask == o.use_qsa_mask &&
           use_shared_verify == o.use_shared_verify && radix_active == o.radix_active &&
           min_p_active == o.min_p_active && screened_head == o.screened_head &&
           dflash2_capture == o.dflash2_capture && mrope_active == o.mrope_active &&
           readout_mode == o.readout_mode && slot_base == o.slot_base;
  }
};

/// Fixed-capacity zero-allocation LRU graph cache policy (shared by 32-way TreeWY and cached
/// Hetero MoE per-layer command-list caches).
template <typename Key, uint32_t Capacity>
class FixedGraphLruPolicy {
 public:
  static_assert(Capacity > 0u, "FixedGraphLruPolicy capacity must be non-zero");

  struct LookupResult {
    uint32_t entry_index = 0u;
    bool hit = false;
    bool evicted = false;
  };

  static constexpr uint32_t capacity() noexcept { return Capacity; }

  LookupResult lookup_or_assign(const Key& key) noexcept {
    for (uint32_t i = 0u; i < Capacity; ++i) {
      if (entries_[i].key == key) {
        entries_[i].lru_tick = ++clock_;
        ++hits_;
        return {i, true, false};
      }
    }
    uint32_t victim = 0u;
    bool found_free = false;
    for (uint32_t i = 0u; i < Capacity; ++i) {
      if (!entries_[i].key.valid) {
        victim = i;
        found_free = true;
        break;
      }
      if (entries_[i].lru_tick < entries_[victim].lru_tick) {
        victim = i;
      }
    }
    const bool evicted = !found_free && entries_[victim].key.valid;
    entries_[victim].key = Key{};
    entries_[victim].lru_tick = ++clock_;
    ++misses_;
    if (evicted) ++evictions_;
    return {victim, false, evicted};
  }

  void commit_valid(uint32_t entry_index, const Key& key) noexcept {
    if (entry_index >= Capacity) return;
    entries_[entry_index].key = key;
    entries_[entry_index].key.valid = true;
    entries_[entry_index].lru_tick = ++clock_;
  }

  void invalidate_all() noexcept {
    for (auto& e : entries_) {
      e.key = Key{};
      e.lru_tick = 0ULL;
    }
  }

  void reset_counters() noexcept {
    hits_ = 0ULL;
    misses_ = 0ULL;
    evictions_ = 0ULL;
  }

  uint64_t hits() const noexcept { return hits_; }
  uint64_t misses() const noexcept { return misses_; }
  uint64_t evictions() const noexcept { return evictions_; }

 private:
  struct Entry {
    Key key{};
    uint64_t lru_tick = 0ULL;
  };

  uint64_t clock_ = 0ULL;
  uint64_t hits_ = 0ULL;
  uint64_t misses_ = 0ULL;
  uint64_t evictions_ = 0ULL;
  std::array<Entry, Capacity> entries_{};
};

using TreeVerifyGraphLruPolicy = FixedGraphLruPolicy<TreeVerifyGraphKey, kTreeVerifyCacheSlots>;
using HeteroTreeGraphLruPolicy = FixedGraphLruPolicy<TreeVerifyGraphKey, kHeteroTreeCacheSlots>;
using HeteroLegacyGraphLruPolicy =
    FixedGraphLruPolicy<HeteroLegacyGraphKey, kHeteroLegacyCacheSlots>;

/// Exact `USM_Host` staging bytes for folded Hetero MoE D2H/H2D transfers (`mixed_in`,
/// `cpu_out`, `expert_ids`, `expert_weights`, 64B-aligned; `~257 KiB` for `M=16, D=2048, K=8`,
/// strictly `<< 16 MiB` ADR-0003 limit; returns `0` on invalid/zero geometry).
uint64_t hetero_staging_host_bytes(uint32_t max_tokens,
                                   uint32_t hidden_size,
                                   uint32_t top_k) noexcept;

/// Pure host execution plan summary for cached per-layer Hetero MoE verification:
/// folds D2H into `pre_moe_cl[l]` and H2D + `hc_combine` into `pre_moe_cl[l+1]` / `head_cl`,
/// reducing steady-state per-step driver work from `121` CL re-records + `281` submits down to
/// `0` CL re-records + `2 * L + 1` pre-recorded submits (`81` for `L = 40`).
struct HeteroVerifyStepPlan {
  uint32_t pre_moe_records = 0u;
  uint32_t post_moe_records = 0u;
  uint32_t head_records = 0u;
  uint32_t separate_d2h_submits = 0u;
  uint32_t separate_h2d_submits = 0u;
  uint32_t separate_commit_submits = 0u;
  uint32_t total_submits = 0u;

  uint32_t total_re_records() const noexcept {
    return pre_moe_records + post_moe_records + head_records;
  }
};

HeteroVerifyStepPlan plan_hetero_verify_step(uint32_t num_layers,
                                             bool cache_hit,
                                             bool mutable_supported) noexcept;

struct V18CascadeResult {
  DraftTreeProposal proposal{};
  HybridCandidateTree tree{};
  NgramStage stage = NgramStage::kNone;
  bool used_eagle3 = false;
  bool used_blk40_fallback = false;
  bool skipped_mtp_draft = false;
  uint32_t blk40_calls = 0u;
  uint32_t mtp_kv_written = 0u;  // Contiguous linear MTP KV slots already written at [old_mtp_seq..)
};

/// v1.8 T08 Re-Review 2 (#2): Exact zero-hole `blk.40` MTP KV upkeep planner for tree commits
/// across Stage 0 (`mtp_kv_written=0`), Stage 1.5 / EAGLE-3 (`mtp_kv_written=1`), and
/// `blk.40 K=3` + Stage 3 Leaf Graft (`mtp_kv_written=fb_cnt`). Sets `*valid_mtp_end_out` to the
/// first unpopulated slot in `[old_mtp_seq, new_mtp_seq]`.
MtpDecodeKvUpkeepPlan plan_tree_mtp_kv_upkeep(bool upkeep_usable,
                                              uint32_t pos0,
                                              uint32_t commit_n,
                                              uint32_t old_mtp_seq,
                                              uint32_t mtp_kv_written,
                                              bool path_is_branched,
                                              uint32_t slot_ceiling,
                                              uint32_t* valid_mtp_end_out = nullptr) noexcept;

/// v1.8 T08 Re-Review 2 (#4): Position-aligned `Eagle3CpuDrafter::push_aux` helper for multi-turn
/// prefill. Rewinds to `expected_pos0` BEFORE pushing (clearing any stale Turn-1 rejected
/// `async_valid` `fc.q8` cache at `>= expected_pos0`) and skips cleanly if drafter is behind.
Result<void> push_eagle3_aux_aligned(Eagle3CpuDrafter& drafter,
                                     const float* aux_rows_3h,
                                     uint32_t count,
                                     uint32_t expected_pos0);

using Blk40RootFn = std::function<Result<void>(MtpRootCandidates& out_root,
                                               xe::gemv::TokenSelectTopKOutput* out_sparse)>;
using Blk40FallbackChainFn =
    std::function<Result<void>(uint32_t k, uint32_t* out_tokens, uint32_t* out_count)>;

/// Zero-allocation function-pointer callbacks for `propose_v18_cascade_tree_into`.
struct V18CascadeCallbacks {
  using RootFn = Result<void> (*)(void* user,
                                  MtpRootCandidates& out_root,
                                  xe::gemv::TokenSelectTopKOutput* out_sparse);
  using FallbackChainFn = Result<void> (*)(void* user,
                                           uint32_t k,
                                           uint32_t* out_tokens,
                                           uint32_t* out_count);
  using FallbackSampleChainFn = Result<void> (*)(void* user,
                                                 uint32_t k,
                                                 uint32_t* out_tokens,
                                                 xe::gemv::TokenSelectTopKOutput* out_probs,
                                                 uint32_t* out_count);
  void* user = nullptr;
  RootFn blk40_root_fn = nullptr;
  FallbackChainFn blk40_fallback_fn = nullptr;
  FallbackSampleChainFn blk40_fallback_sample_fn = nullptr;
};

/// Zero-allocation in-place variant of `propose_v18_cascade_tree` reusing caller-owned `out`
/// and raw callbacks (eliminates `std::function` heap risk and ~32 KiB per-step return copies).
Result<void> propose_v18_cascade_tree_into(const V18CascadeContext& ctx,
                                           NgramCascade& cascade,
                                           Eagle3CpuDrafter* eagle3,
                                           const V18CascadeCallbacks& cbs,
                                           V18CascadeResult& out);

Result<V18CascadeResult> propose_v18_cascade_tree(
    const V18CascadeContext& ctx,
    NgramCascade& cascade,
    Eagle3CpuDrafter* eagle3,
    const Blk40RootFn& blk40_root_fn,
    const Blk40FallbackChainFn& blk40_fallback_fn);

/// v3.0 Track W1-3: True iff `cres` is a pure linear `blk.40` neural draft chain (`k_drafted >= 1`,
/// no branching, no Stage 3 N-gram graft, and valid neural draft distributions for every depth
/// `0..k_drafted-1`). Both truncated and non-truncated sampled cascade steps on such chains MUST
/// run the identical verifier (`verify_v18_cascade_linear_sample_decision`) so BV cross-trajectory
/// cancellation is preserved (`TV == 0.0` instead of a BV/LC split leak).
bool v18_cascade_is_linear_blk40_neural(const V18CascadeResult& cres,
                                        uint32_t k_drafted) noexcept;

/// v3.0 Track W1-3: Linear greedy verification helper for truncated cascade bursts. Populates a
/// valid `TreeVerifyDecision` (`path_nodes`, `terminal_node`, `path_lo`/`path_hi`) and enforces
/// dormant `TokenConstraint` boundaries via `apply_dormant_constraint_to_tree_decision`.
TreeVerifyDecision verify_v18_cascade_linear_greedy_decision(const HybridCandidateTree& tree,
                                                             uint32_t verify_tokens,
                                                             const uint32_t* target_argmax,
                                                             TokenConstraint* constraint);

/// v3.0 Track W1-3: Unified linear stochastic verification helper for `blk.40` cascade chains
/// (`1 <= top_k <= 128, min_p == 0`). Runs `verify_draft_stochastic_sparse_topk_into` with
/// `emit_bonus_at_leaf` for BOTH truncated and non-truncated chains, populates `TreeVerifyDecision`
/// (`commit_n == emitted_tokens.size()`), and enforces dormant `TokenConstraint` boundaries via
/// `apply_dormant_constraint_to_tree_decision`.
TreeVerifyDecision verify_v18_cascade_linear_sample_decision(
    const HybridCandidateTree& tree,
    const xe::gemv::TokenSelectTopKOutput* draft_probs,
    uint32_t verify_tokens,
    uint32_t verify_rows,
    bool emit_bonus_at_leaf,
    const xe::gemv::TokenSelectTopKOutput* target_topk_rows,
    float temperature,
    float top_p,
    uint32_t top_k,
    uint64_t seed64,
    uint32_t pos0,
    float min_p,
    TokenConstraint* constraint,
    std::vector<uint32_t>& emitted_scratch);

/// v1.8 T08b: Effective N-gram cascade enable gate (respects both `ARCJET_NGRAM_CASCADE` env and
/// per-request `MtpConfig::prompt_lookup`).
inline bool v18_effective_ngram_cascade_enabled(bool env_enabled,
                                                bool prompt_lookup_enabled) noexcept {
  return env_enabled && prompt_lookup_enabled;
}

/// v1.8 T08b: Pure gate for multi-WG partitioned radix top-K inside `record_verify_graph`.
/// Partitioned radix scratch is pre-allocated for `T <= xe::seq::kQsaRadixMaxPartitionedT` (16);
/// wide copy-block rungs `M >= 17` at `seq_len >= 32768` fall back to single-WG
/// `qsa_indexer_select_from_scores_kernel` so they never OOM the 2.10 MiB radix scratch.
bool verify_uses_radix_partitioned(bool radix_active, uint32_t M) noexcept;

/// v1.8 T08b: Pure refresh planner for `Qwen4MtpRunner::refresh_graphs_after_rebind()`.
/// Arms `sg.radix_regime` to the current `seq_len` BEFORE recording so subsequent verify steps
/// never wipe pre-recorded wide graphs, and pre-records reachable greedy wide verify graphs on
/// greedy rebinds with prompt lookup enabled to eliminate steady-state lazy allocations without
/// taxing sampled multi-agent rebinds.
struct MtpRebindGraphRefreshPlan {
  bool arm_radix_regime = false;
  bool radix_active = false;
  bool record_greedy_wide = false;
};

MtpRebindGraphRefreshPlan plan_mtp_rebind_graph_refresh(bool copy_block_active,
                                                        bool mutable_supported,
                                                        bool qsa_radix_topk_enabled,
                                                        uint32_t seq_len,
                                                        bool for_greedy = true,
                                                        bool prompt_lookup_enabled = true) noexcept;

/// Ticket 32a: the MTP layer's per-conversation bookkeeping, saved when the engine leaves a slot and
/// restored when it comes back (`valid == false`: a range never used by this conversation).
struct MtpSlotState {
  uint32_t seq_len = 0;
  uint32_t dirty_end = 0;
  uint32_t i8_built_pools = 0;  // v1.6 T07: complete INT8 indexer pools built for this slot
  MtpPromptHistory hist{};
  bool valid = false;
};

/// Ticket 32b: the per-request host state of the speculative decoder that a request in flight keeps
/// while another request uses the engine (the KV rows stay in its slot, the slot table keeps
/// `MtpSlotState`, and `h_backbone_last` is parked on the device by the runner). Without it a second
/// request's `reset_stats()` would reset the first one's adaptive K mid-answer, and the lookup proposer
/// (which only compares history lengths) would index the wrong conversation.
struct MtpParkedState {
  AdaptiveKController adaptive{3u};
  CopyBlockPolicy copy_policy{};

  // v1.6 T07 cold-review fix: a freshly created parked slot starts with the calibrated v1.6 cost
  // models (default-on HI6 Screened LM Head + INT8 verify QSA, no XMX verify / BF16 DeltaNet).
  MtpParkedState() noexcept {
    adaptive.set_cost_model(v16_adaptive_k_cost_model(false, true, false, true));
    adaptive.set_cost_model_v2(v16_adaptive_k_cost_model_v2(false, true, false, true));
  }
  MtpParkedState(const MtpParkedState&) = default;
  MtpParkedState& operator=(const MtpParkedState&) = default;
  MtpParkedState(MtpParkedState&&) = default;
  MtpParkedState& operator=(MtpParkedState&&) = default;
  PromptLookupProposer lookup{};
  MtpStats stats{};
  uint64_t latched_seed64 = 0ULL;
  bool seed_latched = false;
  bool last_prompt_is_code_or_tool = true;
  bool in_think_phase = false;
  double ngram_cascade_ema = NgramCascadeConfig{}.initial_ema;
  v19::Dflash2PhasePolicy dflash2_phase_policy{};
  v19::Dflash2PhasePolicy::StreamPhase dflash2_cur_phase =
      v19::Dflash2PhasePolicy::StreamPhase::PostThinkProse;
  bool dflash2_last_arm_was_dflash2 = false;
  bool dflash2_saw_think_close = false;
  bool valid = false;
};

/// Native 1-layer Qwen4 MTP Head speculative decoding engine:
/// - Drafts `K = 1..4` candidate tokens with a pre-recorded mutable chained K-step MTP graph
///   (zero inter-draft host syncs, zero per-step CL rebuilds, on-device GPU argmax).
/// - Verifies all `M = K + 1` tokens in a pre-recorded mutable Backbone graph using fused
///   small-M HC, 256B GPU expert-union MoE deduplication, GQA-8 Split-S QSA, and multi-WG argmax.
/// - Supports adaptive `K` selection (`AdaptiveKController`) with zero change to rejection
///   semantics (`128/128` greedy parity).
/// - Rolls back rejected QSA KV/Indexer, DeltaNet `S`/`conv1d`, Engram `conv1d`, and MTP
///   QSA KV/Indexer states bit-accurately on any rejection (`accepted < K`).
class Qwen4MtpRunner {
  friend struct Dflash2StepTestPeer;  // tests/mtp: runs the DFlash2 step bodies up to the drafter

 public:
  static constexpr uint32_t kMaxDraftK = 4u;
  static constexpr uint32_t kMaxVerifyM = kMaxDraftK + 1u;

  Qwen4MtpRunner() = default;
  ~Qwen4MtpRunner();

  Qwen4MtpRunner(const Qwen4MtpRunner&) = delete;
  Qwen4MtpRunner& operator=(const Qwen4MtpRunner&) = delete;

  Result<void> init(runtime::ZeContext* ctx,
                    runtime::ZeModuleCache* modules,
                    runtime::ZeArenaAllocator* allocator,
                    runtime::EngramPrefetcher* engram,
                    const Qwen4Weights* weights,
                    Qwen4State* state,
                    bool deltanet_sigmoid_gate);

  void shutdown() noexcept;

  /// Per-request bookkeeping reset (MTP KV zeroing, counters, lookup proposer).
  ///
  /// Ticket 14: this deliberately does NOT touch the ping-pong parity, because it cannot report a
  /// device error and must not pay a ~60 MiB S copy for nothing. Callers MUST pick one:
  ///  - keep the state arena valid across the reset (live prefix-cache hit) -> call
  ///    `normalize_recurrent_state()` first and propagate its error;
  ///  - zero or overwrite the state arena right after -> call `discard_shadow_authority()`.
  void reset() noexcept;

  /// Ticket 14: drop ping-pong authority WITHOUT copying the shadow arena back. Only valid when
  /// the caller is about to zero or fully overwrite the state arena (e.g. `Qwen4State::reset()`
  /// or a prefix-checkpoint upload). No-op unless ping-pong left the parity odd.
  void discard_shadow_authority() noexcept {
    ssm_parity_ = 0u;
    lazy_dn_state_.reset();
  }

  bool is_ready() const noexcept { return ready_; }

  /// Ticket 32a (ADR-0005): bind the MTP layer's KV / Indexer views to rows `[base, base + rows)` of
  /// its arena (the same range as the Backbone's slot). A different base marks every recorded graph
  /// stale: lazily recorded ones are re-recorded on first use, eagerly recorded ones (commit, rollback,
  /// wide ladder) before the next speculative step.
  Result<void> bind_kv_rows(uint32_t base, uint32_t rows);
  /// Device copy of MTP KV rows `[0, n)` from the slot at `src_base` to the slot at `dst_base` (fork;
  /// the ranges must not overlap).
  Result<void> copy_kv_rows(uint32_t src_base, uint32_t dst_base, uint32_t n);
  MtpSlotState save_slot_state() const noexcept;
  void load_slot_state(const MtpSlotState& st) noexcept;
  /// v1.6 T07: clamp the MTP INT8 built-pool watermark after a rollback / tail trim.
  void clamp_mtp_i8_built_pools(uint32_t max_pos) noexcept;
  /// Ticket 32b + v2.0 S4: O(1) move/swap of per-request decoder host state out of / back into
  /// the runner (swaps `PromptLookupProposer` buffers by pointer with zero multi-MiB CPU copy).
  void park_host_state(MtpParkedState* out);
  void unpark_host_state(MtpParkedState& in);
  /// Ticket 32b: the last Backbone hidden state the next draft starts from (`[HC * D]` FP32, device).
  uint64_t h_backbone_last_bytes() const noexcept { return h_backbone_last_bytes_; }
  /// v2.0 S4: Attach optional vocabulary piece table + encoder callback for AgSpec prompt shadows.
  void set_shadow_piece_table(const std::vector<std::string>* id_to_piece,
                              PromptLookupProposer::ShadowEncodeFn encode_fn) {
    lookup_proposer_.set_shadow_piece_table(id_to_piece, std::move(encode_fn));
  }
  /// v2.0 S4: Clear live prompt-lookup + AgSpec shadow index (O(1) no-op when already clean).
  void clear_lookup_proposer() noexcept { lookup_proposer_.clear(); }
  /// Mark every recorded graph stale (see `bind_kv_rows`).
  void invalidate_graphs() noexcept;
  uint64_t graph_invalidations() const noexcept { return graph_invalidations_; }
  uint32_t kv_slot_rows() const noexcept { return mtp_slot_rows_; }

  void set_config(const MtpConfig& cfg) noexcept {
    cfg_ = cfg;
    v17_spec_policy_enabled_ = parse_v17_spec_policy_env(std::getenv("ARCJET_V17_SPEC_POLICY"));
    adaptive_ctrl_.set_v17_spec_policy(v17_spec_policy_enabled_);
    adaptive_ctrl_.reset(cfg_.clamped_k());
    PromptLookupConfig lcfg{};
    lcfg.enabled = cfg_.prompt_lookup;
    lcfg.min_ngram = cfg_.lookup_min_ngram;
    lcfg.max_ngram = cfg_.lookup_max_ngram;
    lcfg.min_draft = 1u;
    lookup_proposer_.set_config(lcfg);
    stats_.lookup_index_bytes = lookup_proposer_.memory_bytes();
    stats_.adaptive_v2 = (cfg_.adaptive_k && adaptive_ctrl_.adaptive_v2_active()) ? 1u : 0u;
  }
  const MtpConfig& config() const noexcept { return cfg_; }
  void set_v17_active_agents(uint32_t agents) noexcept { adaptive_ctrl_.set_v17_agents(agents); }
  const AdaptiveKController& adaptive_controller() const noexcept { return adaptive_ctrl_; }
  AdaptiveKController& adaptive_controller() noexcept { return adaptive_ctrl_; }
  PromptIngestStats ingest_prompt(const uint32_t* tokens,
                                  size_t count,
                                  bool is_code_or_tool = true);
  const PromptIngestStats& last_prompt_ingest() const noexcept {
    return lookup_proposer_.last_ingest();
  }
  const PromptLookupProposer& lookup_proposer() const noexcept { return lookup_proposer_; }
  const NgramCascade& ngram_cascade() const noexcept { return ngram_cascade_; }
  bool last_prompt_is_code_or_tool() const noexcept { return last_prompt_is_code_or_tool_; }
  const MtpStats& stats() const noexcept { return stats_; }
  void reset_stats() noexcept {
    log_tree_cache_stats();
    lookup_proposer_.reset_work_counters();
    stats_ = MtpStats{};
    stats_.lookup_index_bytes = lookup_proposer_.memory_bytes();
    stats_.draft_head_bytes = draft_head_bytes_;
    stats_.draft_head_rows = (draft_vocab_tracker_.fixed_total_rows() > 0u)
                                 ? draft_vocab_tracker_.active_vocab_rows()
                                 : draft_head_.rows;
    stats_.dynamic_draft_vocab_active = draft_vocab_tracker_.active_dynamic_count();
    stats_.slot_graph_cache_hits = slot_cache_policy_.hits();
    stats_.slot_graph_cache_misses = slot_cache_policy_.misses();
    stats_.slot_graph_cache_evictions = slot_cache_policy_.evictions();
    stats_.batched_graph_lru_hits = batched_graph_lru_policy_.hits();
    stats_.batched_graph_lru_misses = batched_graph_lru_policy_.misses();
    stats_.batched_graph_lru_evictions = batched_graph_lru_policy_.evictions();
    stats_.batched_graph_dev_invalidations = batched_graph_lru_policy_.dev_invalidations();
    refresh_rollback_stats();
    stats_.copy_block_active = copy_block_active_;
    copy_policy_.reset_request();  // Ticket 25: probation/cost gate are per request
    adaptive_ctrl_.reset(cfg_.clamped_k());
    stats_.adaptive_v2 = (cfg_.adaptive_k && adaptive_ctrl_.adaptive_v2_active()) ? 1u : 0u;
    dflash2_phase_policy_.reset();
    dflash2_cur_phase_ = v19::Dflash2PhasePolicy::StreamPhase::PostThinkProse;
    dflash2_last_arm_was_dflash2_ = false;
    dflash2_saw_think_close_ = false;
    stats_.dflash2_truncations = dflash2_phase_policy_.truncations() + dflash2_sampled_truncations_;
    stats_.dflash2_lazy_flushes = dflash2_lazy_flush_count();
    stats_.dflash2_tap_rows =
        (dflash2_attached_ && dflash2_provider_ != nullptr)
            ? dflash2_provider_->slot_context_len(dflash2_active_slot_)
            : 0u;
    stats_.auto_draft_regime =
        (draft_provider_kind_ == DraftProviderKind::kDflash2 && dflash2_attached_) ? 1u : 0u;
    latched_req_seed64_ = 0ULL;
    req_seed_latched_ = false;
  }
  uint64_t lookup_index_bytes() const noexcept { return lookup_proposer_.memory_bytes(); }
  bool is_mutable_enabled() const noexcept { return mutable_supported_; }

  float* h_backbone_last_dev() noexcept { return h_backbone_last_dev_; }
  void set_mtp_seq_len(uint32_t pos) noexcept { mtp_seq_len_ = pos; }
  uint32_t mtp_seq_len() const noexcept { return mtp_seq_len_; }

  /// Ticket 02 (v1.6): exact rewind of the most recent solo speculative verify's committed tail
  /// from `pos0 + commit_n` back to `pos0 + keep_n` (`1 <= keep_n < commit_n`), reusing the
  /// pre-verify snapshot / tape captured by that same step. Caller must guarantee no later verify
  /// ran since. `used_tape` selects the narrow ping-pong tape source vs the replay snapshot.
  Result<void> rewind_committed_tail(uint32_t pos0,
                                     uint32_t commit_n,
                                     uint32_t keep_n,
                                     bool used_tape) {
    if (!ready_) {
      return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "rewind_committed_tail: MTP not ready");
    }
    if (keep_n == 0u || keep_n >= commit_n) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "rewind_committed_tail: bad keep_n");
    }
    auto fl = flush_lazy_deltanet_commit();
    if (!fl.ok()) return fl;
    const uint32_t old_mtp = mtp_seq_len_;
    const uint32_t old_parity = ssm_parity_;
    if (used_tape) {
      // commit_and_rollback sets patched_rb_ssm_swap_ = ssm_parity_ as the pre-verify S source;
      // the post-commit parity is flipped, so flip back for this rewind and let it flip forward again.
      ssm_parity_ ^= 1u;
    }
    const uint32_t m_arg =
        used_tape ? commit_n
                  : ((commit_n > xe::seq::kDeltaNetTapeMaxRows)
                         ? commit_n
                         : (xe::seq::kDeltaNetTapeMaxRows + 1u));
    auto res = commit_and_rollback(pos0, m_arg, keep_n - 1u, rewind_committed_tail_skipped_mtp_draft());
    if (!res.ok()) {
      if (used_tape) ssm_parity_ = old_parity;
      return res;
    }
    // Tail MTP slots beyond the rewound boundary hold stale rows: mark them dirty for zeroing.
    const uint32_t stale_end = mtp_slot_rows_;
    const uint32_t keep_end = (old_mtp + 1u < stale_end) ? (old_mtp + 1u) : stale_end;
    if (keep_end > mtp_kv_dirty_end_) mtp_kv_dirty_end_ = keep_end;
    return Result<void>::Ok();
  }

  /// Ticket 21: is the KV-only prompt pass active (`ARCJET_MTP_PROMPT_KV`, scratch allocated)?
  bool prompt_kv_enabled() const noexcept { return prompt_kv_enabled_; }

  /// Ticket 21: right after a prefill chunk `[pos0, pos0 + T)` finished, fill the MTP layer's own
  /// QSA KV + Indexer slots for those prompt positions, as a draft step would have written them
  /// one position at a time: slot `s` from `state_->res_hc_dev` row `s - pos0` (hidden state at
  /// position `s`) and the token at position `s + 1` (`chunk_tokens[s - pos0 + 1]`, or
  /// `info.next_token` for the chunk's last slot). Only the INPUT side of the MTP layer runs
  /// (embed, e_norm/h_norm, eh_proj, hc_attn mix, wq/wk/wv/idx_q/idx_k, K/V + Indexer writes):
  /// no attention, no MoE, no head, no argmax, nothing the Backbone reads. The last prompt slot
  /// (N - 1) is left to the first draft step, which needs the first generated token.
  ///
  /// A no-op (`Ok()`) when the feature is off, the chunk is not a prompt chunk (`info.is_prompt`
  /// false: decode steps), or MTP is not ready. A shape it cannot handle logs one warning and
  /// returns `Ok()` with today's behaviour (zero MTP prompt history). Must run after the chunk's
  /// GPU work completed (it reuses the Backbone chunk scratch) and before any decode work.
  Result<void> run_prompt_kv_chunk(uint32_t pos0,
                                   const uint32_t* chunk_tokens,
                                   uint32_t T,
                                   const MtpPromptChunkInfo& info,
                                   const vision::VisionInput* vision = nullptr);

  /// Ticket 21: prefix-cache restore to `restore_pos` of a prompt sharing `lcp` tokens with the
  /// live lineage. Behaves exactly like `reset()` unless the feature is on and
  /// `plan_mtp_prompt_kv_restore` finds slots worth keeping, in which case it keeps those slots,
  /// zeroes only the stale tail and performs every other part of `reset()`.
  void restore_prompt_kv(uint32_t restore_pos, uint32_t lcp) noexcept;

  /// Ticket 21 follow-up (SSD): is every prompt row the MTP layer should hold really there? True
  /// after a full `reset()`; false once a prompt chunk's pass was skipped or failed, a restore left
  /// a gap larger than `kMtpPromptKvMaxHoleSlots`, took its `reset()` branch with a prefix to keep,
  /// or an SSD restore fell back to zero rows. An SSD checkpoint carries MTP rows only while true.
  bool prompt_hist_ok() const noexcept { return prompt_hist_.ok(); }
  /// V05: the prompt pass was skipped on purpose (a picture request), so its MTP KV rows are empty.
  void mark_prompt_history_missing() noexcept { prompt_hist_.on_failure(); }

  /// The four MTP caches as SSD sections (K, V, Indexer raw-K, pooled Indexer-K). False when the
  /// MTP arena does not exist.
  bool prompt_kv_disk_views(MtpPromptKvDiskView (&out)[kMtpPromptKvDiskSections]) const noexcept;

  /// SSD restore protocol: `reset()` the arena first, let the cache sink upload the rows
  /// `mtp_prompt_kv_disk_rows(pos)` into the views, then call this with the slot count actually
  /// uploaded (0 = the entry had no MTP rows, or the pass is off: zero history, as before this
  /// follow-up). Sets the request state exactly as `restore_prompt_kv` does after a keep.
  void finish_disk_restore(uint32_t pos, uint32_t slots_restored) noexcept;

  /// Run one greedy speculative decode step (`K` MTP drafts + batched `K + 1` Backbone verify).
  /// `cur_token` is the latest committed token to feed into the Backbone at `state_->seq_len()`.
  /// Writes `1 .. K + 1` exact greedy tokens into `emitted_out` (reusing its capacity for zero
  /// steady-state heap allocations when caller pre-reserves `>= kMaxVerifyM`).
  /// `constraint` (ticket 19, optional): exact constrained verification; emitted tokens are
  /// `accept()`ed into it.
  Result<void> speculative_step_greedy(uint32_t cur_token,
                                       std::vector<uint32_t>& emitted_out,
                                       TokenConstraint* constraint = nullptr);

  /// Run one stochastic speculative decode step (`temperature > 0` rejection sampling).
  Result<void> speculative_step_sample(uint32_t cur_token,
                                       const GenerationRequest& req,
                                       std::mt19937_64& rng,
                                       std::vector<uint32_t>& emitted_out);

  /// Debug/test entrypoint: execute 1 GPU MTP layer step from host `h_in_host` (`[HC * D]`),
  /// downloading updated `h_out_host` (`[HC * D]`) and `logits_out_host` (`[vocab_size]`).
  Result<void> forward_step_debug(uint32_t token_id,
                                  const float* h_in_host,
                                  float* h_out_host,
                                  float* logits_out_host);

  /// Debug/test entrypoint: verify caller-supplied `forced_draft` tokens in greedy mode
  /// to torture-test rollback at every rejection index `0 .. K`.
  Result<void> verify_forced_draft_greedy_debug(uint32_t cur_token,
                                                const std::vector<uint32_t>& forced_draft,
                                                std::vector<uint32_t>& emitted_out,
                                                uint32_t* accepted_out = nullptr);

  /// Ticket 14: make the state arena DeltaNet S authoritative again.
  ///
  /// In ping-pong mode the authoritative S alternates between the state arena and the shadow arena
  /// owned by this runner. Any consumer that reads or writes state_->recurrent_arena_dev() directly
  /// (prefix-cache checkpoint save/restore, prefill, the non-MTP decode graph) MUST call this first,
  /// otherwise it sees a stale buffer. No-op when parity is even or in snapshot + replay mode.
  Result<void> normalize_recurrent_state();

  /// v1.8 Ticket 08: Materialize any pending `HCW_LAZY` DeltaNet commit into the authoritative
  /// recurrent state buffer. Strictly idempotent (zero-launch no-op when nothing is pending).
  /// Guaranteed to run before ANY slot park, prefix checkpoint capture, context switch, rewind,
  /// or turn end.
  Result<void> flush_lazy_deltanet_commit();

  /// v2.0 S4: True when ping-pong tape mode left DeltaNet `S` authoritative in `ssm_shadow_layer_`.
  bool has_pending_shadow_parity() const noexcept {
    return rollback_mode_ == MtpRollbackMode::kPingPongTape && ssm_parity_ != 0u;
  }
  bool needs_recurrent_normalize() const noexcept {
    return lazy_dn_state_.has_pending() || has_pending_shadow_parity();
  }
  /// v2.0 S4: Append pending lazy DeltaNet commit + direct-from-shadow (or contiguous arena)
  /// recurrent-state copies into caller's single-submission `cl` for `park_sequence`, eliminating
  /// extra command-list syncs and the 120 MiB double-copy through `state_->recurrent_arena_dev()`.
  /// Caller MUST call `discard_shadow_authority()` ONLY AFTER `cl.execute_sync()` succeeds.
  Result<void> append_park_recurrent_copies(runtime::PreRecordedCmdList& cl,
                                            uint8_t* dst_rec_dev,
                                            uint64_t rec_arena_bytes);

  /// v2.0 S4: Shared fast-decode helpers reused by `batched_speculative_decode_step` (`M = 1..16`).
  Result<void> record_hc_mix_small_m(runtime::PreRecordedCmdList& cl,
                                     const xe::XeExecContext& exec_nb,
                                     const HcLayerWeights& hc,
                                     const float* res_hc_dev,
                                     uint32_t M,
                                     bool with_inject,
                                     bool skip_norm,
                                     bool use_xmx_wide = false,
                                     const xe::mtp::VerifyDispatchOptions* dispatch_opts = nullptr);
  Result<void> append_hc_combine_rms_norm_f4(const xe::XeExecContext& exec_nb,
                                             float* res_hc_dev,
                                             const float* y_dev,
                                             const float* inject_dev,
                                             const float* w_norm_dev,
                                             float* x_norm_dev,
                                             uint32_t T,
                                             uint32_t hc_count,
                                             uint32_t hidden_size,
                                             float eps) const;
  bool has_two_level_lm_head_gpu_ready() const noexcept {
    return weights_ != nullptr && weights_->has_two_level_lm_head_gpu() &&
           two_level_scratch_.device_buf != nullptr && two_level_cand_ids_dev_ != nullptr &&
           two_level_cand_logits_dev_ != nullptr;
  }
  bool has_two_level_lm_head_cpu_ready() const noexcept {
    return weights_ != nullptr && weights_->has_two_level_lm_head_cpu() &&
           verify_mixed_host_ != nullptr;
  }
  float* verify_mixed_host() noexcept { return verify_mixed_host_; }
  Result<void> append_two_level_lm_head_gpu(const xe::XeExecContext& exec,
                                            const float* mixed_dev,
                                            uint32_t M,
                                            uint32_t k2,
                                            uint32_t* argmax_ids_dev,
                                            float* scatter_logits_dev,
                                            uint32_t scatter_vocab_stride) const;
  Result<void> score_two_level_cpu_greedy(uint32_t M, uint32_t* argmax_out);

  bool has_pending_lazy_deltanet_commit() const noexcept { return lazy_dn_state_.has_pending(); }
  const LazyDeltaNetState& lazy_deltanet_state() const noexcept { return lazy_dn_state_; }
  bool treewy_enabled() const noexcept { return treewy_enabled_; }
  bool hcw_lazy_enabled() const noexcept { return hcw_lazy_enabled_; }
  bool qsa_skip_enabled() const noexcept { return qsa_skip_enabled_; }
  bool ngram_cascade_enabled() const noexcept { return ngram_cascade_enabled_; }
  bool eagle3_loaded() const noexcept { return eagle3_drafter_.is_loaded(); }
  std::array<uint32_t, 3> eagle3_tap_layers() const noexcept { return eagle3_tap_layers_; }
  Result<void> push_eagle3_aux(const float* aux_rows_3h, uint32_t count, uint32_t expected_pos0) {
    return push_eagle3_aux_aligned(eagle3_drafter_, aux_rows_3h, count, expected_pos0);
  }
  Result<void> rewind_eagle3(uint32_t reuse_pos) noexcept {
    if (!eagle3_drafter_.is_loaded()) return Result<void>::Ok();
    return eagle3_drafter_.rewind(reuse_pos);
  }
  /// v1.8 Review 1 (#15): Synchronize `Eagle3CpuDrafter` KV to `target_pos` (resets cleanly if
  /// `target_pos == 0` or if `rewind()` rejects an evicted/out-of-range position).
  void sync_eagle3_to_pos(uint32_t target_pos) noexcept {
    if (!eagle3_drafter_.is_loaded()) return;
    if (target_pos == 0u || !eagle3_drafter_.rewind(target_pos).ok()) {
      eagle3_drafter_.reset();
    }
  }

  /// Ticket 14 rollback mode in force after any downgrade (ARCJET_MTP_ROLLBACK=tape|replay,
  /// default replay). Reported at server startup and on `/health`.
  MtpRollbackMode rollback_mode() const noexcept { return rollback_mode_; }
  /// What ARCJET_MTP_ROLLBACK asked for; differs from `rollback_mode()` when `tape` was requested
  /// but the model shape cannot use it (the runner then runs `replay` and says so on stderr).
  MtpRollbackMode rollback_requested() const noexcept { return rollback_requested_; }
  /// Ticket 25: true when the wide copy-block path is allocated and wired for this model
  /// (default on / `ARCJET_COPY_BLOCK!=0`, mutable graphs supported, enough scratch rows). Greedy only.
  bool copy_block_active() const noexcept { return copy_block_active_; }
  const CopyBlockPolicy& copy_policy() const noexcept { return copy_policy_; }
  /// Rows (`M`) the shared verify buffers can hold: `kMaxVerifyM`, or `kCopyMaxRows` when active.
  uint32_t verify_rows_cap() const noexcept { return verify_rows_cap_; }
  /// v1.9: Read-only accessors for sibling `batched_speculative_decode_step` dual-tier MoE & router.
  const xe::mtp::ExpertUnionScratch& expert_union_scratch() const noexcept { return eu_scratch_; }
  const xe::mtp::VerifyDispatchOptions& verify_dispatch_options() const noexcept {
    return verify_dispatch_opts_;
  }
  /// v1.9: Catch up Backbone INT8 indexer pools `[built[l], pool_begin)` for a specific slot base.
  Result<void> ensure_backbone_i8_pools_at(uint32_t slot_base,
                                           std::vector<uint32_t>& built,
                                           uint32_t pool_begin);

  /// Ticket 53 (v1.4): Read-only draft-head & copy-block accessors for sibling T54 (`runner_slots.cpp`).
  bool has_sub4_draft_head() const noexcept {
    return draft_head_arena_ != nullptr && draft_head_.data != nullptr && draft_head_.rows > 0u;
  }
  const xe::QuantMatrixView& draft_head() const noexcept { return draft_head_; }
  const uint32_t* draft_vocab_map_dev() const noexcept { return draft_vocab_map_dev_; }
  uint32_t draft_head_active_rows() const noexcept {
    if (draft_two_level_gpu_active()) {
      return draft_two_level_dev_.view.V;
    }
    if (draft_bonus_rows_enabled_ && draft_bonus_tracker_.static_rows() > 0u) {
      return draft_bonus_tracker_.static_rows() + draft_bonus_tracker_.active_bonus_count();
    }
    return (draft_vocab_tracker_.fixed_total_rows() > 0u)
               ? draft_vocab_tracker_.active_vocab_rows()
               : draft_head_.rows;
  }
  uint32_t draft_head_rows() const noexcept { return draft_head_logit_rows(); }
  bool copy_block_sampled_enabled() const noexcept { return sampled_copy_block_enabled_; }

  /// Ticket 53 (v1.4): Optional `DFlash2` block-draft sidecar seam (not owned).
  void set_dflash2_provider(DFlash2DraftProvider* provider) noexcept;
  DFlash2DraftProvider* dflash2_provider() const noexcept { return dflash2_provider_; }

  /// v1.8 Wave 4: `ARCJET_DRAFT_PROVIDER` selection (set BEFORE `init()` by `Qwen4Runner::load`).
  void set_draft_provider_kind(DraftProviderKind kind) noexcept { draft_provider_kind_ = kind; }
  DraftProviderKind draft_provider_kind() const noexcept { return draft_provider_kind_; }
  /// DFlash2 block width K in 1..7; 0 = adaptive (maximize expected tokens/ms).
  void set_dflash2_draft_k(uint32_t k) noexcept {
    dflash2_draft_k_ = (k > kDflash2MaxBlockDrafts) ? kDflash2MaxBlockDrafts : k;
  }
  uint32_t dflash2_draft_k() const noexcept { return dflash2_draft_k_; }
  /// Attach a ready tap-capable DFlash2 provider: pre-allocates USM_Device tap-capture buffers
  /// (`5 x 2048 x H` prefill + `5 x 33 x H` verify) and invalidates cached graphs so verify tap
  /// capture is recorded cleanly. Zero steady-state allocations.
  Result<void> attach_dflash2_provider(DFlash2DraftProvider* provider);
  void detach_dflash2_provider() noexcept;
  bool dflash2_attached() const noexcept { return dflash2_provider_ != nullptr && dflash2_attached_; }
  bool dflash2_taps_available() const noexcept {
    if (dflash2_prefill_taps_dev_ == nullptr || dflash2_verify_taps_dev_ == nullptr ||
        dflash2_provider_ == nullptr || state_ == nullptr) {
      return false;
    }
    const uint32_t ctx_len = dflash2_provider_->slot_context_len(dflash2_active_slot_);
    const uint32_t ring_rows = dflash2_provider_->slot_ring_rows(dflash2_active_slot_);
    const uint32_t pending_rows = dflash2_lazy_pending_rows(dflash2_active_slot_);
    return (ring_rows + pending_rows) > 0u && ctx_len == state_->seq_len();
  }
  bool dflash2_regime_is_dflash2() const noexcept {
    if (!dflash2_attached()) return false;
    if (draft_provider_kind_ == DraftProviderKind::kDflash2) return true;
    if (draft_provider_kind_ == DraftProviderKind::kAuto) return dflash2_last_arm_was_dflash2_;
    return false;
  }
  /// v1.9: Phase-locked DFlash2 `auto` regime selection, lazy tap routing, and truncation seams.
  bool dflash2_select_step_regime(bool dflash2_available,
                                  v19::Dflash2PhasePolicy::StreamPhase phase,
                                  bool cold_plain_chat) noexcept;
  /// v2.0 T04: Per-step DFlash2 routing shared by the greedy and sampled steps: records a closed
  /// `<think>`, applies the constraint gate, then selects the regime for the current phase.
  bool dflash2_route_step(uint32_t cur_token,
                          const TokenConstraint* constraint,
                          bool dflash2_ready) noexcept;
  bool dflash2_saw_think_close() const noexcept { return dflash2_saw_think_close_; }
  bool dflash2_should_buffer_taps_lazy() const noexcept;
  Result<void> dflash2_route_committed_taps(const float* const taps[kDflash2MaxTaps],
                                            uint32_t rows,
                                            const uint32_t* positions);
  uint32_t apply_dflash2_confidence_truncation(Dflash2BlockResult& block,
                                               bool sampled = false) noexcept;
  /// v3.0 Track W1-3: Pre-verify `DraftStopPolicy` configuration & opt-in JSONL draft logger.
  const DraftStopConfig& draft_stop_config() const noexcept { return draft_stop_cfg_; }
  void set_draft_stop_config(const DraftStopConfig& cfg) noexcept;
  bool draft_log_enabled() const noexcept { return draft_log_fp_ != nullptr; }
  bool open_draft_log(const char* path) noexcept;
  void close_draft_log() noexcept;
  void record_draft_log_step(uint32_t pos0,
                             bool sampled,
                             uint32_t drafted_k,
                             uint32_t verified_k,
                             uint32_t verify_rows,
                             bool emit_bonus,
                             uint32_t accepted_len,
                             uint32_t emitted_len,
                             const float* draft_pmax,
                             const float* draft_qx) noexcept;
  uint32_t dflash2_lazy_pending_rows(uint32_t slot) const noexcept;
  uint64_t dflash2_lazy_flush_count() const noexcept;
  void dflash2_select_slot(uint32_t slot) noexcept;
  void dflash2_reset_slot(uint32_t slot) noexcept;
  void dflash2_rollback_slot(uint32_t slot, uint32_t drop_rows) noexcept;
  uint32_t dflash2_active_slot() const noexcept { return dflash2_active_slot_; }
  uint32_t dflash2_slot_context_len(uint32_t slot) const noexcept;
  uint32_t dflash2_slot_ring_rows(uint32_t slot) const noexcept;
  float* dflash2_prefill_tap_slot(uint32_t slot) const noexcept;
  void dflash2_begin_prefill(uint32_t slot) noexcept;
  Result<void> dflash2_finish_prefill(uint32_t capture_start, uint32_t capture_rows);

  /// Debug/test entrypoint for the wide path: verify a caller-supplied block of a ladder length
  /// (4..32) draft tokens in ONE pass, exactly like `verify_forced_draft_greedy_debug` but not
  /// limited to `kMaxDraftK`. Requires `copy_block_active()`.
  Result<void> verify_forced_copy_block_greedy_debug(uint32_t cur_token,
                                                     const std::vector<uint32_t>& forced_draft,
                                                     std::vector<uint32_t>& emitted_out,
                                                     uint32_t* accepted_out = nullptr);

  // ---- Ticket 32c + v1.9: batched decode across up to 12 conversations ----
  /// Maximum concurrent rows one batched decode step can hold (raised 4 -> 12 in v1.9, ADR-0008).
  static constexpr uint32_t kMaxBatchRows = v19::kV19MaxBatchRows;
  /// One row of a batched decode step: one token of one conversation. The row's KV / Indexer rows are
  /// its slot (`slot_base`, logical positions inside it, as in the solo path); its recurrent state is a
  /// device copy of the state arena (same layout, e.g. a parked request's copy).
  struct BatchedRow {
    uint32_t token = 0;
    uint32_t pos = 0;                       // the row's length before this token = KV row it writes
    uint32_t slot_base = 0;                 // first arena row of the row's conversation slot
    uint8_t* recurrent = nullptr;           // device copy of the recurrent arena (DeltaNet S, conv, Engram conv)
    uint64_t rec_gen = 0ULL;                // v1.9: monotonic ParkedDevGenerationTracker ID (ABA-safe)
    const uint32_t* dn_conv_pos = nullptr;  // [num_hidden_layers] conv1d ring cursors (DeltaNet layers)
    uint32_t engram_conv_pos = 0;           // Engram dilated-conv ring cursor
    const uint32_t* history = nullptr;      // tokens [0, pos] (this row's token at index pos)
    float* h_backbone = nullptr;            // [HC * D] device buffer for h_backbone_last (updated on exit)
    uint32_t mtp_pos = 0;                   // MTP KV slot to write for this row (= s.mtp.seq_len)
    bool update_mtp_kv = false;             // run MTP KV-only update using h_backbone[pos-1] + embed(token)
    const vision::RopeState* rope = nullptr;  // non-null + active() => row uses 3-axis M-RoPE kernels
  };
  /// v1.9: LM head execution mode for batched decode (encoded in `CanonicalBatchedKey::dispatch_flags`).
  enum class BatchedHeadMode : uint8_t {
    kFullUnscreened = 0,
    kGpuTwoLevelGreedy = 1,
    kGpuTwoLevelSampled = 2,
    kCpuTwoLevelGreedy = 3,
    kCpuTwoLevelSampled = 4,
  };
  struct BatchedDispatchPlan {
    BatchedHeadMode head_mode = BatchedHeadMode::kFullUnscreened;
    uint32_t head_k2 = 0u;
    uint32_t dispatch_flags = 0u;
    bool use_i8_qsa = false;
    bool use_compact_qsa = false;
    bool use_dual_tier_moe = false;
  };
  struct BatchedGraphSlotLookup {
    uint32_t entry_idx = 0u;
    bool hit = false;
    bool evicted = false;
    bool valid = false;
    v19::CanonicalBatchMap canon_map{};
  };
  /// Pure host planner selecting batched head mode, QSA/MoE fast-path flags, and sound cache key bits.
  static BatchedDispatchPlan plan_batched_dispatch(uint32_t M,
                                                   bool need_logits,
                                                   bool allow_screened_logits,
                                                   bool want_full_logits,
                                                   xe::gemv::TwoLevelHeadBackend tl_backend,
                                                   bool has_i8_qsa,
                                                   bool has_compact_qsa,
                                                   bool dual_tier_moe_enabled) noexcept;
  /// Pure host QSA split scratch slice capacity covering ALL `M in [1, max_rows]` across any GQA geometry.
  static uint64_t compute_qsa_split_cap_slices(uint32_t max_rows,
                                               uint32_t num_q_heads,
                                               uint32_t num_kv_heads) noexcept;
  /// v1.9: Pure helper gating INT8 QSA indexer pool mirror & scoring in batched decode
  /// (shared by `Qwen4MtpRunner::run_batched_decode` and `Qwen4Runner::batched_decode_step`).
  static bool batched_qsa_i8_active(bool state_i8_enabled,
                                    bool verify_i8_enabled,
                                    uint32_t idx_nh,
                                    uint32_t idx_hd,
                                    uint32_t kpool) noexcept;
  bool qsa_i8_verify_enabled() const noexcept { return qsa_i8_verify_enabled_; }
  /// Canonicalize incoming rows and query/allocate an 8-way LRU graph slot (host & GPU shared seam).
  /// On miss/eviction (`!hit`), immediately destroys the victim slot's command list (`cl.shutdown()`)
  /// and clears `recorded` before any prefetch or record step runs.
  BatchedGraphSlotLookup prepare_batched_graph_slot(const BatchedRow* rows,
                                                    uint32_t M,
                                                    const uint8_t* row_mask,
                                                    const BatchedDispatchPlan& plan) noexcept;
  /// Destroy & mark invalid a batched LRU slot (e.g. if prefetch/init/record fails mid-step).
  void abandon_batched_graph_slot(uint32_t entry_idx) noexcept;
  bool batched_graph_slot_recorded(uint32_t entry_idx) const noexcept;
  void mark_batched_graph_slot_recorded_for_test(uint32_t entry_idx) noexcept;
  /// v1.9: Destroy & invalidate EVERY cached batched decode command list referencing `dev`
  /// BEFORE `zeMemFree(dev)` in `Qwen4Runner::free_parked()` (prevents overnight NEO UAF/ABA SIGSEGV).
  uint32_t invalidate_batched_graphs_for_dev(const void* dev) noexcept;
  /// Optional diagnostics of one batched step (profiling records a separate, timestamped graph).
  struct BatchedProfile {
    bool stages = false;                    // GPU timestamps per stage (verify stage names)
    bool experts = false;                   // routed expert ids per layer and row
    bool want_logits = false;               // download every row's logits (`[M][vocab]`) after the step
    double stage_us[21] = {};
    double gpu_us = 0.0;
    double engram_gather_us = 0.0;
    double record_us = 0.0;
    std::vector<uint32_t> expert_ids;       // [num_hidden_layers][M][num_experts_per_tok]
    std::vector<float> logits;              // [M][vocab_size] when `want_logits`
  };
  /// Run one batched decode step for `M` (1..kMaxBatchRows) different conversations at once: rows
  /// are canonicalized via `v19::canonicalize_batch_rows` into an 8-way LRU cache and outputs are
  /// transparently un-permuted back to caller order. Writes each row's argmax to `argmax_out`.
  Result<void> run_batched_decode(const BatchedRow* rows,
                                  uint32_t M,
                                  uint32_t* argmax_out,
                                  BatchedProfile* prof = nullptr,
                                  bool need_logits = false,
                                  bool allow_screened_logits = true);
  /// Download caller row `row_idx`'s logits (`[vocab_size]`) computed by the last `run_batched_decode`
  /// call into `verify_logits_host_` (offset 0), transparent to canonical permutation. When
  /// `require_exact_unscreened` is true (or the step ran greedy screened), recomputes 1-row exact
  /// full-vocab logits on device so grammar redraws never miss allowed tokens outside top-K2.
  Result<const float*> download_batched_logits_row(uint32_t row_idx,
                                                   bool require_exact_unscreened = false);
  /// Pure host guard: when 3-axis M-RoPE is active (picture conversation), v1.8 cascade may only
  /// run when linear fast verify (`run_verify_batch`) is enabled (TreeWY branched verify has no
  /// 3-axis kernel).
  static constexpr bool v18_cascade_vision_allows_step(bool mrope_active,
                                                       bool tree_linear_fast_enabled) noexcept {
    return !mrope_active || tree_linear_fast_enabled;
  }

  /// MTP QSA KV/Indexer view at slot arena row `base`, without mutating `mtp_qsa_state_`.
  QsaLayerState mtp_qsa_view_at(uint32_t base) const noexcept;
  uint64_t batched_graph_records() const noexcept { return batched_records_; }

 private:
  struct SavedDeltaNetSlice {
    float* qkv_dev = nullptr;
    float* k_dev = nullptr;
    float* v_dev = nullptr;
    float* gd_dev = nullptr;
    float* beta_dev = nullptr;
    uint32_t qkv_stride = 0;
  };

  struct CachedGraph {
    runtime::PreRecordedCmdList cl;
    bool recorded = false;
  };

  struct PerSlotMtpGraphs {
    // Ticket 15: verify graphs are keyed by the shared-KV verify verdict so the short-context
    // per-row kernel/grid and the long-context shared-KV kernel/grid never collide in the cache.
    // Layout: [M-2][pruned_qsa][shared_verify][readout_mode] and
    // [ladder_rung][pruned_qsa][shared_verify][wide_mode].
    CachedGraph verify_graphs[4][2][2][5];
    CachedGraph draft_graphs[4][2];
    CachedGraph sample_draft_graphs[4][2];
    CachedGraph wide_verify_graphs[kCopyLadderRungs][2][2][3];
    CachedGraph full_accept_graph;
    CachedGraph rollback_graph;
    CachedGraph wide_rollback_graph;
    CachedGraph decode_kv_upkeep_hb_graph;
    CachedGraph decode_kv_upkeep_res_graph;
    CachedGraph decode_kv_upkeep_res_graphs[4];  // Ticket 53: single-graph upkeep for n = 1..4
    CachedGraph decode_kv_upkeep_wide8_graph;
    CachedGraph tree_commit_graphs[2];  // v1.8 spec-opt: pre-recorded mutable TreeWY commit [skip_idx_k]
    bool eager_stale = true;
    // v1.6 T07 cold-review fix: radix_active = qsa_radix_topk_ && (pos >= 32768) regime key.
    bool radix_regime = false;
    bool radix_regime_valid = false;
    // v2.0 vision drafting: M-RoPE regime key (false = untouched legacy kernels, true = *_mrope).
    bool mrope_regime = false;
    bool mrope_regime_valid = false;

    void clear_recorded() noexcept;
    void shutdown_all() noexcept;
  };

  PerSlotMtpGraphs& cur_slot_graphs() noexcept {
    return slot_graph_cache_[active_slot_cache_idx_];
  }
  const PerSlotMtpGraphs& cur_slot_graphs() const noexcept {
    return slot_graph_cache_[active_slot_cache_idx_];
  }
  Result<void> ensure_mutable_cl(CachedGraph& g);
  void arm_radix_regime(bool radix_active) noexcept;
  void arm_mrope_regime(bool mrope_active) noexcept;

  uint32_t active_draft_k(uint32_t max_rem) noexcept;

  /// Ticket 14: re-derive the rollback telemetry fields after `stats_` is reset.
  void refresh_rollback_stats() noexcept;

  /// Ticket 14 (both modes): append the pre-verify snapshot of the conv1d + Engram rings
  /// (`conv_snapshot_layer_` / `conv_snapshot_engram_`) to `cl`. Shared by the pre-recorded verify
  /// graph and any future non-graph verify so the two cannot drift.
  Result<void> append_conv_ring_snapshot(runtime::PreRecordedCmdList& cl);

  /// Ticket 14 tape mode: append the whole rejection fix-up to `cl` -- conv1d + Engram ring rewind
  /// and the per-layer delta-tape `S` rewind. No barriers between the dispatches (they touch
  /// disjoint buffers and write no shared scratch). With `as_graph` the cursor / `T` / `swap`
  /// arguments are registered as mutable patches that read `saved_dn_conv_pos_`,
  /// `saved_engram_conv_pos_`, `patched_rb_commit_n_` and `patched_rb_ssm_swap_` at replay time;
  /// otherwise `commit_n` / `swap` are baked in. Used by the pre-recorded rollback graph and by the
  /// non-graph rollback path.
  Result<void> append_tape_rollback(runtime::PreRecordedCmdList& cl,
                                    const xe::XeExecContext& exec,
                                    bool as_graph,
                                    uint32_t commit_n,
                                    uint32_t swap);

  Result<void> record_draft_greedy_graph(runtime::PreRecordedCmdList& cl,
                                         uint32_t K,
                                         bool use_qsa_mask,
                                         runtime::GpuTimestampProfiler* profiler,
                                         std::vector<uint32_t>* ts_slots,
                                         std::vector<uint8_t>* ts_tags,
                                         bool sampled = false,
                                         float sample_temperature = 1.0f,
                                         float sample_top_p = 1.0f,
                                         float sample_min_p = 0.0f);

  /// Deterministic drafts for this step: grammar-forced tokens inside a constrained call (fused
  /// with suffix-lookup when `ARCJET_GRAMMAR_FUSE_MTP=1`), else prompt-lookup (pruned at the first
  /// refused token). Returns the count (0 = use neural MTP). Optional `forced_only_len` receives
  /// the count `f` of certain grammar-forced prefix tokens (`0 <= f <= returned count`).
  uint32_t pick_deterministic_drafts(uint32_t cur_token,
                                     uint32_t neural_k,
                                     uint32_t max_rem,
                                     const TokenConstraint* constraint,
                                     uint32_t* drafts,
                                     bool* forced,
                                     uint32_t* matched_n,
                                     uint32_t* forced_only_len = nullptr);
  /// Copies ONLY single verify row `row`'s `[vocab_size]` FP32 logits from device into host
  /// staging offset 0 (bounds-safe for both narrow `0..4` and wide `0..32` verify rows).
  const float* download_verify_logits_row(uint32_t row);
  /// Alias kept for existing narrow constrained call sites.
  const float* fetch_verify_row(uint32_t row);
  void record_draft_source_stats(bool used_lookup, bool forced, uint32_t matched_n, uint32_t K,
                                 uint32_t accepted);

  Result<void> run_draft_chain_greedy(uint32_t cur_token,
                                      uint32_t K,
                                      uint32_t* draft_tokens_out);
  void finalize_greedy_draft_outputs(uint32_t K,
                                     uint32_t vocab_size,
                                     uint32_t* draft_tokens_out) noexcept;

  Result<void> record_draft_sample_graph(runtime::PreRecordedCmdList& cl,
                                         uint32_t K,
                                         bool use_qsa_mask,
                                         float temperature,
                                         float top_p,
                                         float min_p = 0.0f);

  Result<void> run_draft_chain_sample(uint32_t cur_token,
                                      uint32_t K,
                                      uint32_t pos0,
                                      float temperature,
                                      uint32_t top_k,
                                      float top_p,
                                      uint64_t seed64,
                                      uint32_t* draft_tokens_out,
                                      xe::gemv::TokenSelectTopKOutput* draft_probs_out,
                                      float min_p = 0.0f);

  /// v2.1 SPEC-4B: Execute 1 GPU MTP `blk.40` draft step, either advancing KV + `h_mtp_cur_dev_`
  /// only (`skip_head == true`, used for known forced/suffix prefix tokens) or downloading compact
  /// top-`top_k_cands` (`<= 256`) remapped `sub4` candidates into `*topk_out` (`<= 2 KiB` D2H).
  Result<void> run_mtp_draft_step_topk(uint32_t token_id,
                                       const float* h_in_dev,
                                       uint32_t mtp_pos,
                                       bool skip_head,
                                       uint32_t top_k_cands,
                                       xe::gemv::TokenSelectTopKOutput* topk_out);

  /// v2.1 SPEC-4B: Greedy single-chain fusion (`prefix_k` forced/suffix tokens + `target_k - prefix_k`
  /// neural `blk.40` tokens) & draft-side `TokenConstraint` masking.
  Result<void> run_draft_chain_fused_constrained_greedy(uint32_t cur_token,
                                                        uint32_t prefix_k,
                                                        uint32_t target_k,
                                                        const TokenConstraint* constraint,
                                                        uint32_t* draft_tokens_io,
                                                        uint32_t* out_final_k,
                                                        bool* out_ran_mtp_draft);

  /// v2.1 SPEC-4B: Stochastic single-chain fusion (`prefix_k` forced/suffix tokens +
  /// `target_k - prefix_k` masked `blk.40` sampled tokens) preserving exact `TV == 0.0`.
  Result<void> run_draft_chain_fused_constrained_sample(
      uint32_t cur_token,
      uint32_t prefix_k,
      uint32_t target_k,
      uint32_t pos0,
      float temperature,
      uint32_t draft_top_k,
      float top_p,
      float min_p,
      uint64_t seed64,
      const TokenConstraint* constraint,
      uint32_t* draft_tokens_io,
      xe::gemv::TokenSelectTopKOutput* draft_probs_out,
      uint32_t* out_final_k);

  Result<void> sync_dynamic_draft_vocab_gpu(uint32_t cur_token);
  Result<void> record_dyn_vocab_update_graph();

  Result<void> record_decode_kv_upkeep_graph(CachedGraph& g, uint32_t n, bool from_hb);
  Result<void> record_eager_upkeep_graphs();
  Result<void> run_decode_mtp_kv_upkeep(const MtpDecodeKvUpkeepPlan& plan,
                                        bool* out_filled = nullptr);

  /// `use_draft_head == false` uses the full-precision `lm_head` (CPU-reference parity seam);
  /// `true` uses the draft-only head and returns `draft_head_.rows` logits indexed by draft row
  /// (map through `draft_vocab_ids_` when non-empty); `argmax_out` is always a real token id.
  Result<void> run_mtp_draft_step(uint32_t token_id,
                                  const float* h_in_dev,
                                  uint32_t mtp_pos,
                                  bool argmax_only,
                                  bool use_draft_head,
                                  uint32_t* argmax_out,
                                  std::vector<float>* logits_out);

  enum class TreeVerifyPhase : uint8_t {
    kFull = 0,
    kPreMoe = 1,
    kPostMoe = 2,
  };

  Result<void> record_verify_graph(runtime::PreRecordedCmdList& cl,
                                   uint32_t M,
                                   bool use_qsa_mask,
                                   bool use_shared_verify,
                                   VerifyReadoutMode readout_mode,
                                   runtime::GpuTimestampProfiler* profiler,
                                   std::vector<uint32_t>* ts_slots,
                                   std::vector<uint8_t>* ts_tags,
                                   float sample_temperature = 1.0f,
                                   float sample_top_p = 1.0f,
                                   float sample_min_p = 0.0f,
                                   uint32_t sample_top_k = 0u,
                                   uint32_t l_begin = 0u,
                                   uint32_t l_end = 0u,
                                   bool run_embed = true,
                                   bool run_head = true,
                                   TreeVerifyPhase phase = TreeVerifyPhase::kFull,
                                   bool hetero_per_layer = false);

  Result<void> run_verify_batch(const uint32_t* tokens,
                                uint32_t M,
                                VerifyReadoutMode readout_mode,
                                uint32_t* selected_tokens_out,
                                float temperature = 1.0f,
                                uint32_t top_k = 0u,
                                float top_p = 1.0f,
                                uint64_t seed64 = 0ULL,
                                float min_p = 0.0f);

  /// Ticket 13: build the draft vocabulary head at load time from the 8-bit head
  /// (`ARCJET_MTP_DRAFT_HEAD=sub4` default | `full`; optional `ARCJET_MTP_DRAFT_VOCAB_FILE`).
  /// Verify, normal decode and prefill always keep `weights_->lm_head()`.
  Result<void> build_draft_head();

  /// Draft-head row index -> real token id (identity for the `full` head). Caller guarantees
  /// `row < draft_head_logit_rows()`.
  uint32_t draft_row_to_token(uint32_t row) const noexcept {
    if (draft_bonus_rows_enabled_ && draft_bonus_tracker_.static_rows() > 0u) {
      const uint32_t* vmap = draft_bonus_tracker_.vocab_map();
      if (vmap != nullptr && row < draft_bonus_tracker_.total_logit_rows()) {
        const uint32_t tid = vmap[row];
        return (tid != xe::gemv::kScreenedInvalidTokenId) ? tid : 0u;
      }
    }
    if (draft_vocab_tracker_.fixed_total_rows() > 0u) {
      const uint32_t* vmap = draft_vocab_tracker_.vocab_map();
      if (vmap != nullptr && row < draft_vocab_tracker_.fixed_total_rows()) {
        const uint32_t tid = vmap[row];
        return (tid != kDraftVocabMaskedId) ? tid : 0u;
      }
    }
    return draft_vocab_ids_.empty() ? row : draft_vocab_ids_[row];
  }

  bool draft_two_level_gpu_active() const noexcept {
    return !draft_bonus_rows_enabled_ && draft_two_level_dev_.arena_buf != nullptr &&
           draft_two_level_scratch_.device_buf != nullptr &&
           draft_two_level_cand_ids_dev_ != nullptr &&
           draft_two_level_cand_logits_dev_ != nullptr && draft_two_level_dev_.view.V > 0u &&
           draft_two_level_dev_.view.V <= draft_head_.rows && weights_ != nullptr &&
           weights_->two_level_lm_head_backend() != xe::gemv::TwoLevelHeadBackend::Disabled;
  }

  /// Total logit rows written by `draft_head_matvec` (includes fixed 512 bonus slots when active,
  /// or `MTP_SCREEN_V=16384` when `blk.40` TwoLevelScreenedHead is active).
  uint32_t draft_head_logit_rows() const noexcept {
    if (draft_two_level_gpu_active()) {
      return draft_two_level_dev_.view.V;
    }
    if (draft_bonus_rows_enabled_ && draft_bonus_ids_dev_ != nullptr &&
        draft_bonus_tracker_.static_rows() > 0u) {
      return draft_head_.rows + DynamicDraftBonusTracker::kCapacity;
    }
    return draft_head_.rows;
  }

  bool has_screened_verify_lm_head() const noexcept {
    return (weights_ != nullptr) &&
           ((weights_->has_two_level_lm_head_gpu() && two_level_scratch_.device_buf != nullptr &&
             two_level_cand_ids_dev_ != nullptr && two_level_cand_logits_dev_ != nullptr) ||
            (weights_->has_two_level_lm_head_cpu() && verify_mixed_host_ != nullptr) ||
            (weights_->has_proxy3_lm_head() && proxy3_scratch_.device_buf != nullptr &&
             proxy3_cand_ids_dev_ != nullptr && proxy3_cand_logits_dev_ != nullptr) ||
            (weights_->has_hi6_lm_head() && hi6_scratch_.device_buf != nullptr));
  }

  /// Record the draft head GEMV `y = draft_head_ * state_->mixed_dev`.
  Result<void> draft_head_matvec(const xe::XeExecContext& exec, float* y_dev) const;

  Result<void> record_full_accept_graph();
  /// Ticket 32a: re-record the eagerly recorded graphs after `bind_kv_rows` moved the slot.
  Result<void> refresh_graphs_after_rebind(bool for_greedy = true);
  /// v1.6 T07: catch up the MTP layer's INT8 indexer pools [built, mtp_pos / kpool) before scoring
  /// (any gap left by batched decode, prefill prompt-KV, or SSD restore).
  Result<void> ensure_mtp_i8_ready(uint32_t mtp_pos);
  /// Ticket 03: catch up the Backbone INT8 indexer pools to `pool_begin` complete pools.
  Result<void> ensure_backbone_i8_pools(uint32_t pool_begin);
  /// Records a rollback graph into `g`: the delta-tape form (`tape` = true, narrow steps in tape
  /// mode) or the snapshot + replay form (replay mode, and wide copy-block steps in tape mode).
  Result<void> record_rollback_graph(CachedGraph& g, bool tape);
  /// True when a verify step of `M` rows uses the Ticket 14 / v1.8 ping-pong + delta tape.
  /// v1.8 T08 raises tape capacity from 5 -> 16 (`xe::seq::kDeltaNetTapeMaxRows`) so `B <= 16`
  /// speculative trees and `M <= 16` copy blocks skip full 63 MiB recurrent snapshot copies.
  bool tape_rows(uint32_t M) const noexcept {
    return verify_tape_supports_rows(rollback_mode_, M);
  }

  Result<void> commit_and_rollback(uint32_t pos0,
                                   uint32_t M,
                                   uint32_t accepted_count,
                                   bool skipped_mtp_draft = false,
                                   int32_t mtp_kv_written_override = -1);

  Result<void> record_tree_commit_graph(CachedGraph& g, bool skip_idx_k);

  // --- v1.8 Ticket 08: TreeWY + HCW_LAZY + Compact Split-S 200K Tree QSA + QSA_SKIP + Eagle3 ---
  Result<void> record_verify_tree_graph(runtime::PreRecordedCmdList& cl,
                                        uint32_t B,
                                        bool qsa_skip_active,
                                        bool skip_idx_k,
                                        uint32_t active_tape_slot,
                                        uint32_t prev_tape_slot,
                                        VerifyReadoutMode readout_mode,
                                        float sample_temperature = 1.0f,
                                        float sample_top_p = 1.0f,
                                        float sample_min_p = 0.0f,
                                        uint32_t l_begin = 0u,
                                        uint32_t l_end = 0u,
                                        bool run_embed = true,
                                        bool run_head = true,
                                        bool capture_eagle3_taps = false,
                                        TreeVerifyPhase phase = TreeVerifyPhase::kFull,
                                        bool fuse_hetero_cpu_out = false,
                                        runtime::GpuTimestampProfiler* profiler = nullptr,
                                        std::vector<uint32_t>* ts_slots = nullptr,
                                        std::vector<uint8_t>* ts_tags = nullptr);
  Result<void> run_draft_step1_screened_root(uint32_t cur_token,
                                             MtpRootCandidates& out_root,
                                             xe::gemv::TokenSelectTopKOutput* out_sparse = nullptr);
  Result<void> try_v18_cascade_step_greedy(uint32_t cur_token,
                                           uint32_t pos0,
                                           uint32_t max_rem,
                                           uint32_t neural_k,
                                           TokenConstraint* constraint,
                                           std::vector<uint32_t>& emitted_out,
                                           bool* handled);
  Result<void> try_v18_cascade_step_sample(uint32_t cur_token,
                                           uint32_t pos0,
                                           uint32_t max_rem,
                                           uint32_t neural_k,
                                           const GenerationRequest& req,
                                           uint64_t seed64,
                                           std::vector<uint32_t>& emitted_out,
                                           bool* handled);
  Result<void> run_verify_tree_batch(const HybridCandidateTree& tree,
                                     VerifyReadoutMode readout_mode,
                                     uint32_t* selected_tokens_out,
                                     float temperature = 0.0f,
                                     uint32_t top_k = 0u,
                                     float top_p = 1.0f,
                                     uint64_t seed64 = 0ULL,
                                     float min_p = 0.0f);
  Result<void> commit_tree_decision(uint32_t pos0,
                                    const HybridCandidateTree& tree,
                                    const TreeVerifyDecision& dec,
                                    uint32_t mtp_kv_written,
                                    bool skip_idx_k = false);

  // --- Ticket 25 wide copy-block verify (implemented in mtp_copy_block.cpp) ---
  /// Reads `ARCJET_COPY_BLOCK*` and, when enabled, allocates the wide-only device buffers and
  /// rebinds the verify/rollback buffer pointers to `kCopyMaxRows`-row versions. Called from
  /// `init()` BEFORE any graph is recorded. A no-op (zero allocations) when the flag is off.
  Result<void> init_wide_resources();
  /// Called at the end of `init()` once mutable-graph support is known: turns the path off (with a
  /// stderr line) when it cannot work.
  void finish_wide_init() noexcept;
  /// v1.8 T08b: Pre-record reachable greedy wide verify graphs into `sg` for `seq_len`'s shared-KV
  /// regime (shared by `finish_wide_init()` and `refresh_graphs_after_rebind()`).
  Result<void> prerecord_greedy_wide_graphs(PerSlotMtpGraphs& sg,
                                            uint32_t seq_len,
                                            uint32_t* recorded_out = nullptr,
                                            uint32_t* failed_rows_out = nullptr);
  /// Tries one wide block for a greedy step; sets `*handled` when it consumed the step.
  Result<void> try_copy_block_step_greedy(uint32_t cur_token,
                                          uint32_t pos0,
                                          uint32_t max_rem,
                                          TokenConstraint* constraint,
                                          std::vector<uint32_t>& emitted_out,
                                          bool* handled);
  /// Verify + commit one wide block of `len` drafts (the part of a wide step after the policy has
  /// chosen the rung): stats, policy feedback and the replay rollback live here so the debug
  /// entrypoint exercises exactly the production code.
  Result<void> run_copy_block(uint32_t cur_token,
                              uint32_t pos0,
                              const uint32_t* drafts,
                              uint32_t len,
                              uint32_t matched_n,
                              TokenConstraint* constraint,
                              std::vector<uint32_t>& emitted_out,
                              std::chrono::steady_clock::time_point t_start,
                              bool* handled);
  /// Tries one wide block for a sampled (`temp > 0`) step; sets `*handled` when it consumed the step.
  Result<void> try_copy_block_step_sample(uint32_t cur_token,
                                          uint32_t pos0,
                                          uint32_t max_rem,
                                          const GenerationRequest& req,
                                          uint64_t seed64,
                                          std::vector<uint32_t>& emitted_out,
                                          bool* handled);
  /// Verify + commit one sampled wide block of `len` deterministic drafts using position-keyed
  /// Philox on-GPU sampling (`36..132 B` D2H, analytical `TV == 0.0`).
  Result<void> run_copy_block_sample(uint32_t cur_token,
                                     uint32_t pos0,
                                     const uint32_t* drafts,
                                     uint32_t len,
                                     uint32_t matched_n,
                                     const GenerationRequest& req,
                                     uint64_t seed64,
                                     std::vector<uint32_t>& emitted_out,
                                     std::chrono::steady_clock::time_point t_start,
                                     bool* handled);
  /// Graph slot for a verify of `M` rows in the active per-`slot_base` LRU cache entry,
  /// keyed by the QSA pruned flag and the shared-KV verify verdict.
  CachedGraph* verify_graph_slot(uint32_t M,
                                 bool pruned,
                                 bool shared_verify,
                                 VerifyReadoutMode readout_mode) noexcept;

  runtime::ZeContext* ctx_ = nullptr;
  runtime::ZeModuleCache* modules_ = nullptr;
  runtime::ZeArenaAllocator* allocator_ = nullptr;
  runtime::EngramPrefetcher* engram_ = nullptr;
  const Qwen4Weights* weights_ = nullptr;
  Qwen4State* state_ = nullptr;
  bool deltanet_sigmoid_gate_ = true;
  bool use_ple_ = false;
  bool mutable_supported_ = false;
  bool ready_ = false;

  MtpConfig cfg_{};
  MtpStats stats_{};
  AdaptiveKController adaptive_ctrl_{3u};
  PromptLookupProposer lookup_proposer_{};
  uint32_t mtp_seq_len_ = 0;
  uint32_t mtp_kv_dirty_end_ = 0;

  // Ticket 21: KV-only prompt pass (additive; nothing is allocated unless the feature is on).
  // Only the two buffers the Backbone chunk scratch cannot lend are carved here; everything else
  // (tok_emb, x_norm, lo, mixed, qsa_* raw/q/gate, idx_*) is the Backbone's own chunk scratch,
  // idle once the chunk finished.
  bool prompt_kv_enabled_ = false;
  MtpPromptHistory prompt_hist_{};  // see `prompt_hist_ok()`
  bool prompt_kv_warned_ = false;
  /// ARCJET_MTP_PROMPT_KV_EXACT=1 (diagnostic, default off): run the pass's eh_proj/wq/wk/wv/idx
  /// projections through the small-M kernels the draft/verify steps use instead of the batched
  /// INT8-activation GEMM, to test whether the pass-vs-decode numerics gap costs acceptance.
  bool prompt_kv_exact_ = false;
  uint32_t prompt_kv_batch_ = 256u;
  void* prompt_kv_arena_ = nullptr;
  uint64_t prompt_kv_arena_bytes_ = 0;
  uint32_t* pk_ids_dev_ = nullptr;   // [batch]            token ids of the sub-batch
  float* pk_eh_cat_dev_ = nullptr;   // [batch * HC, 2 D]  eh_fuse_concat output
  float* pk_h_mtp_dev_ = nullptr;    // [batch, HC, D]     eh_proj output (res_hc_mtp)
  runtime::PreRecordedCmdList prompt_kv_cl_;
  uint32_t prompt_kv_check_left_ = 0u;  // ARCJET_MTP_PROMPT_KV_CHECK=1: chunks still to self-check

  /// Diagnostic only (ARCJET_MTP_PROMPT_KV_CHECK=1): for a few rows of the chunk just filled, run
  /// the real T=1 draft step with the same (hidden, token) pair on the same slot and log how far
  /// the pass-written K / V / Indexer-K rows are from it. The draft step leaves its rows in place.
  void check_prompt_kv_rows(const MtpPromptKvPlan& plan,
                            const uint32_t* chunk_tokens,
                            uint32_t T,
                            const MtpPromptChunkInfo& info);

  /// Everything `reset()` does except zeroing the KV arena. `dirty_end` is the first MTP KV slot
  /// from which the arena is known to be all-zero (0 after a full reset()). When `clear_lookup` is
  /// false (extending prefix restore), `lookup_proposer_` is preserved for prefix-delta reuse.
  void reset_request_state(uint32_t dirty_end, bool clear_lookup = true) noexcept;
  void zero_mtp_kv_arena() noexcept;

  // MTP QSA KV + Indexer cache (USM_Device)
  void* mtp_kv_arena_ = nullptr;
  uint64_t mtp_kv_arena_bytes_ = 0;
  QsaLayerState mtp_qsa_state_{};
  // Ticket 32a: arena geometry and the bound conversation slot.
  QsaLayerState mtp_arena_views_{};  // views at row 0
  uint32_t mtp_arena_rows_ = 0;
  uint32_t mtp_slot_base_ = 0;
  uint32_t mtp_slot_rows_ = 0;
  uint64_t mtp_kv_row_bytes_ = 0;
  uint64_t mtp_idx_row_bytes_ = 0;
  uint32_t mtp_kpool_ = 4;
  uint32_t mtp_idx_hd_ = 0u;              // indexer head dim (I8 pool / view pointer arithmetic)
  bool mtp_i8_enabled_ = false;           // ARCJET_QSA_INDEXER_I8 && 4x128 indexer shape
  uint32_t mtp_i8_built_pools_ = 0u;      // complete INT8 indexer pools built for the bound MTP slot
  bool graphs_stale_ = false;
  uint64_t graph_invalidations_ = 0;

  // MTP scratch + verify logits + expert-union + QSA Split-S scratch (USM_Device)
  void* mtp_scratch_arena_ = nullptr;
  float* h_backbone_last_dev_ = nullptr;
  uint64_t h_backbone_last_bytes_ = 0;
  float* h_mtp_cur_dev_ = nullptr;
  float* eh_cat_dev_ = nullptr;
  float* verify_logits_dev_ = nullptr;
  uint32_t* verify_argmax_dev_ = nullptr;
  uint32_t* draft_tokens_dev_ = nullptr;  // [kMaxVerifyM]: [cur_token, d0, ..., d_{K-1}]
  float* qsa_split_scratch_dev_ = nullptr;
  xe::mtp::ExpertUnionScratch eu_scratch_{};
  xe::gemv::TokenSelectScratch select_scratch_{};
  xe::gemv::Hi6ScreenScratch hi6_scratch_{};
  xe::gemv::Proxy3Scratch proxy3_scratch_{};
  void* proxy3_cand_arena_ = nullptr;
  uint32_t* proxy3_cand_ids_dev_ = nullptr;
  float* proxy3_cand_logits_dev_ = nullptr;
  // v1.8 T08 (Req 3): TwoLevelScreenedHead GPU scratch & USM_Host mixed staging (`M <= 16`).
  xe::gemv::TwoLevelHeadGpuScratch two_level_scratch_{};
  void* two_level_cand_arena_ = nullptr;
  uint32_t* two_level_cand_ids_dev_ = nullptr;
  float* two_level_cand_logits_dev_ = nullptr;
  float* verify_mixed_host_ = nullptr;
  // v1.8 T08 (Req 3): blk.40 screened draft head (`MTP_SCREEN_V=16384`, `K1=512`, `K2=32`).
  std::vector<uint8_t> draft_two_level_w4_raw_;
  void* draft_two_level_w4_arena_ = nullptr;
  std::unique_ptr<xe::gemv::TwoLevelScreenedHead> draft_two_level_head_;
  xe::gemv::TwoLevelHeadDeviceBuffer draft_two_level_dev_{};
  xe::gemv::TwoLevelHeadGpuScratch draft_two_level_scratch_{};
  void* draft_two_level_cand_arena_ = nullptr;
  uint32_t* draft_two_level_cand_ids_dev_ = nullptr;
  float* draft_two_level_cand_logits_dev_ = nullptr;
  static constexpr uint32_t kForcedVerifyRowsCap = 16u;
  uint32_t* verify_forced_row_ids_dev_ = nullptr;
  uint32_t* verify_forced_row_ids_host_ = nullptr;
  bool last_verify_used_screened_ = false;
  bool qsa_i8_verify_enabled_ = false;
  bool qsa_radix_topk_enabled_ = false;
  bool qsa_compact_split_enabled_ = true;
  bool v17_spec_policy_enabled_ = true;
  bool hc_fuse_mix_norm_enabled_ = false;

  // Draft-only lm_head (Ticket 13 + Ticket 42 + v1.6 Ticket 07): W4_XE shadow of the 8-bit head
  // (optionally a fixed 41,312-row W4 dynamic ring OR static W4 + 512 exact W8_XE bonus rows).
  void* draft_head_arena_ = nullptr;
  uint64_t draft_head_bytes_ = 0;
  xe::QuantMatrixView draft_head_{};
  std::vector<uint32_t> draft_vocab_ids_;   // subset index -> token id (empty = identity prefix)
  uint32_t* draft_vocab_map_dev_ = nullptr;  // same map on device (inside draft_head_arena_)
  DynamicDraftVocabTracker draft_vocab_tracker_{};
  DynamicDraftBonusTracker draft_bonus_tracker_{};
  bool dynamic_draft_vocab_enabled_ = true;
  bool draft_bonus_rows_enabled_ = false;
  bool w4_draft_fast_enabled_ = false;
  uint32_t* draft_bonus_ids_dev_ = nullptr;
  uint32_t* draft_bonus_ids_host_ = nullptr;
  xe::gemv::DynamicW4RowUpdate* dyn_vocab_updates_dev_ = nullptr;
  xe::gemv::DynamicW4RowUpdate* dyn_vocab_updates_host_ = nullptr;
  std::vector<DynamicVocabSlotUpdate> dyn_vocab_scratch_updates_;

  bool zero_hole_mtp_kv_enabled_ = true;
  bool sampled_copy_block_enabled_ = true;
  bool coschedule_moe_enabled_ = true;
  bool hybrid_spec_enabled_ = false;
  uint32_t moe_spec_budget_ = 0u;
  RouterTailConfig router_tail_cfg_{};
  DFlash2DraftProvider* dflash2_provider_ = nullptr;
  Dflash2GpuDrafter* dflash2_gpu_drafter_ = nullptr;  // cached at attach_dflash2_provider (0 dynamic_cast)
  // v1.8 Wave 4 + v1.9: DFlash2 phase-locked block drafter runtime state
  void wait_dflash2_lazy_copy() noexcept;
  uint32_t dflash2_lazy_dropped_rows(uint32_t slot) const noexcept;
  v19::Dflash2PhasePolicy::StreamPhase dflash2_current_phase(uint32_t cur_token,
                                                             bool* out_cold_plain_chat) const noexcept;
  uint32_t dflash2_active_k(uint32_t max_rem) noexcept;
  Result<bool> try_dflash2_step_greedy(uint32_t cur_token,
                                       uint32_t pos0,
                                       uint32_t max_rem,
                                       TokenConstraint* constraint,
                                       std::vector<uint32_t>& emitted_out);
  Result<bool> try_dflash2_step_sample(uint32_t cur_token,
                                       uint32_t pos0,
                                       uint32_t max_rem,
                                       const GenerationRequest& req,
                                       uint64_t seed64,
                                       std::vector<uint32_t>& emitted_out);
  Result<void> dflash2_append_committed_taps(uint32_t pos0, uint32_t rows);
  void free_dflash2_tap_arena() noexcept;
  DraftProviderKind draft_provider_kind_ = DraftProviderKind::kMtp;
  uint32_t dflash2_draft_k_ = 6u;  // 0 = adaptive; default K = 6 (M = 7)
  uint32_t dflash2_active_slot_ = 0u;
  bool dflash2_attached_ = false;
  runtime::PreRecordedCmdList dflash2_lazy_copy_cl_;
  bool dflash2_lazy_copy_in_flight_ = false;
  void* dflash2_tap_arena_ = nullptr;
  float* dflash2_prefill_taps_dev_ = nullptr;  // [5][kDflash2MaxTapRows][H]
  float* dflash2_verify_taps_dev_ = nullptr;   // [5][kDflash2MaxVerifyTapRows][H]
  uint32_t dflash2_taps_h_ = 0u;
  v19::Dflash2PhasePolicy dflash2_phase_policy_{};
  v19::Dflash2PhasePolicy::StreamPhase dflash2_cur_phase_ =
      v19::Dflash2PhasePolicy::StreamPhase::PostThinkProse;
  bool dflash2_last_arm_was_dflash2_ = false;
  bool dflash2_saw_think_close_ = false;
  double dflash2_accept_ema_ = 0.0;
  uint64_t dflash2_accept_samples_ = 0u;
  double dflash2_verify_ema_ms_ = 0.0;
  double dflash2_draft_ema_ms_ = 0.0;
  std::vector<uint32_t> dflash2_pos_scratch_;
  std::vector<std::pair<uint32_t, float>> dflash2_cands_scratch_;
  std::vector<SparseProb> dflash2_target_probs_scratch_;
  std::vector<SparseProb> dflash2_residual_scratch_;
  uint64_t latched_req_seed64_ = 0ULL;
  bool req_seed_latched_ = false;
  xe::gemv::TokenSelectTopKOutput* verify_topk_dev_ = nullptr;
  xe::gemv::TokenSelectTopKOutput* draft_topk_dev_ = nullptr;
  DraftGreedyConfRow* draft_greedy_conf_dev_ = nullptr;
  DraftGreedyConfRow* draft_greedy_sentinel_dev_ = nullptr;

  // Pre-verify recurrent state snapshot + per-token rollback vectors (USM_Device)
  void* recurrent_snapshot_dev_ = nullptr;
  void* rollback_vectors_arena_ = nullptr;

  // Ticket 14: ping-pong partner of the state arena DeltaNet S blocks, the small conv1d ring
  // snapshot (both rollback modes' ring recovery source) and the delta tape (USM_Device).
  void* ssm_shadow_dev_ = nullptr;
  uint64_t ssm_shadow_bytes_ = 0;
  std::vector<float*> ssm_shadow_layer_;
  std::vector<uint16_t*> ssm_shadow_layer_bf16_;
  uint64_t* bf16_tape_offsets_dev_ = nullptr;
  uint32_t num_dn_layers_ = 0u;
  void* conv_snapshot_dev_ = nullptr;
  uint64_t conv_snapshot_bytes_ = 0;
  std::vector<float*> conv_snapshot_layer_;
  float* conv_snapshot_engram_ = nullptr;
  void* tape_dev_ = nullptr;  // per DeltaNet layer: [2] slots x (delta [16][v_dim] + decay [16][num_v_heads])
  uint64_t tape_bytes_ = 0;
  std::vector<float*> tape_delta_layer_;
  std::vector<float*> tape_decay_layer_;
  std::array<std::vector<float*>, 2> tape_delta_slots_{};
  std::array<std::vector<float*>, 2> tape_decay_slots_{};
  std::array<std::vector<float*>, 2> saved_dn_k_slots_{};
  void* lazy_k_slot1_arena_ = nullptr;
  LazyDeltaNetState lazy_dn_state_{};
  bool treewy_enabled_ = true;
  bool hcw_lazy_enabled_ = true;
  bool qsa_skip_enabled_ = true;
  bool tree_linear_fast_enabled_ = true;
  bool mtp_profile_enabled_ = false;
  uint32_t verify_topk_cap_ = kMaxVerifyM;
  uint32_t patched_tree_b_ = 1u;
  uint32_t patched_tree_use_compact_ = 0u;
  std::array<uint32_t, 8> patched_tree_anc_{};
  uint32_t patched_tree_parent_lo_ = 0xFFFFFFFFu;
  uint32_t patched_tree_parent_hi_ = 0xFFFFFFFFu;
  uint32_t patched_tree_prev_path_lo_ = 0u;
  uint32_t patched_tree_prev_path_hi_ = 0u;
  uint32_t patched_tree_prev_commit_n_ = 0u;
  uint32_t patched_tree_commit_term_row_ = 0u;
  uint32_t patched_tree_commit_path_lo_ = 0u;
  uint32_t patched_tree_commit_path_hi_ = 0u;
  uint32_t patched_tree_commit_n_ = 1u;
  uint32_t patched_tree_commit_first_pool_ = 0u;
  uint32_t patched_tree_commit_num_pools_ = 0u;
  runtime::PreRecordedCmdList tree_verify_cl_;
  runtime::PreRecordedCmdList tree_verify_prefix_cl_;
  runtime::PreRecordedCmdList tree_verify_tail_cl_;
  runtime::PreRecordedCmdList tree_commit_cl_;
  // v1.8 perf-boost: 32-way LRU mutable TreeWY graph cache (B=1..16 x 2 tape slots never thrash!).
  struct TreeVerifyCacheEntry {
    runtime::PreRecordedCmdList cl;
    runtime::PreRecordedCmdList prefix_cl;
    runtime::PreRecordedCmdList tail_cl;
  };
  std::array<TreeVerifyCacheEntry, kTreeVerifyCacheSlots> tree_verify_cache_{};
  TreeVerifyGraphLruPolicy tree_verify_cache_policy_{};

  // v1.8 perf-boost: Cached per-layer mutable Hetero MoE command lists (0 B / 0 handles when
  // `has_hetero_moe() == false`; eliminates all 120 per-step CL re-records, 160 D2H/H2D submits,
  // and 40 `tree_commit_cl_` submits when `ARCJET_HETERO_MOE=1`!).
  struct HeteroLayerCmdEntry {
    uint32_t num_layers = 0u;
    std::unique_ptr<runtime::PreRecordedCmdList[]> pre_moe_cl;
    std::unique_ptr<runtime::PreRecordedCmdList[]> post_moe_cl;
    runtime::PreRecordedCmdList head_cl;

    void allocate_slots(uint32_t L) {
      shutdown();
      if (L > 0u) {
        pre_moe_cl = std::make_unique<runtime::PreRecordedCmdList[]>(L);
        post_moe_cl = std::make_unique<runtime::PreRecordedCmdList[]>(L);
        num_layers = L;
      }
    }

    void shutdown() noexcept {
      if (pre_moe_cl) {
        for (uint32_t l = 0u; l < num_layers; ++l) pre_moe_cl[l].shutdown();
        pre_moe_cl.reset();
      }
      if (post_moe_cl) {
        for (uint32_t l = 0u; l < num_layers; ++l) post_moe_cl[l].shutdown();
        post_moe_cl.reset();
      }
      head_cl.shutdown();
      num_layers = 0u;
    }
  };
  std::array<HeteroLayerCmdEntry, kHeteroTreeCacheSlots> hetero_tree_cache_{};
  HeteroTreeGraphLruPolicy hetero_tree_cache_policy_{};
  std::array<HeteroLayerCmdEntry, kHeteroLegacyCacheSlots> hetero_legacy_cache_{};
  HeteroLegacyGraphLruPolicy hetero_legacy_cache_policy_{};
  void* hetero_staging_host_ = nullptr;
  uint64_t hetero_staging_bytes_ = 0ULL;
  float* hetero_in_host_ = nullptr;
  float* hetero_cpu_out_host_ = nullptr;
  uint32_t* hetero_eids_host_ = nullptr;
  float* hetero_ewts_host_ = nullptr;

  void invalidate_tree_verify_cache() noexcept {
    tree_verify_cache_policy_.invalidate_all();
    hetero_tree_cache_policy_.invalidate_all();
    hetero_legacy_cache_policy_.invalidate_all();
  }
  void log_tree_cache_stats() const noexcept;
  // v1.8 Review 1 (#16) + T08b: Pre-allocated steady-state scratch (ZERO hot-path heap allocs).
  std::vector<uint32_t> cascade_hist_scratch_;
  V18CascadeResult v18_cascade_result_scratch_{};
  std::vector<float> draft_root_logits_scratch_;
  uint32_t eagle3_last_async_lin_n_ = 0u;
  bool last_tree_skip_idx_k_ = false;
  bool last_prompt_is_code_or_tool_ = true;
  bool in_think_phase_ = false;
  // v1.8 T08 (Req 4): Eagle3CpuDrafter + 3-stage NgramCascade + {1, 19, 37} 4-stream mean tap.
  bool ngram_cascade_enabled_ = true;
  NgramCascade ngram_cascade_{};
  Eagle3CpuDrafter eagle3_drafter_{};
  std::array<uint32_t, 3> eagle3_tap_layers_{1u, 19u, 37u};
  float* eagle3_tap_res_hc_host_ = nullptr;  // USM_Host [3, 16, FLAT] (allocated only if eagle3 loaded)
  std::vector<float> eagle3_aux_host_;       // [16, 3 * D]
  std::vector<float> eagle3_commit_aux_scratch_;  // [16, 3 * D]
  uint32_t ssm_parity_ = 0;  // 0 = state arena authoritative, 1 = shadow arena authoritative
  uint32_t patched_verify_ssm_swap_ = 0;
  uint32_t patched_rb_ssm_swap_ = 0;
  MtpRollbackMode rollback_mode_ = MtpRollbackMode::kReplaySnapshot;
  MtpRollbackMode rollback_requested_ = MtpRollbackMode::kReplaySnapshot;
  uint64_t ssm_state_bytes_ = 0;   // S-only bytes across all DeltaNet layers (one full pass)
  uint64_t conv_state_bytes_ = 0;  // conv1d + Engram ring bytes copied per step/restore
  float* saved_engram_normed_dev_ = nullptr;
  std::vector<SavedDeltaNetSlice> saved_dn_slices_;
  std::vector<uint32_t> saved_dn_conv_pos_;
  uint32_t saved_engram_conv_pos_ = 0;

  // Tiny USM_Host handoff buffers
  uint32_t* verify_argmax_host_ = nullptr;
  uint32_t* draft_tokens_host_ = nullptr;
  float* verify_logits_host_ = nullptr;
  xe::gemv::TokenSelectTopKOutput* verify_topk_host_ = nullptr;
  xe::gemv::TokenSelectTopKOutput* draft_topk_host_ = nullptr;
  DraftGreedyConfRow* draft_greedy_conf_host_ = nullptr;

  // v3.0 Track W1-3: Pre-verify `DraftStopPolicy` state & opt-in `ARCJET_DUMP_DRAFT_LOG` sink.
  DraftStopConfig draft_stop_cfg_ = DraftStopConfig::blk40_default();
  std::array<float, kMaxDraftK> last_draft_pmax_{};
  std::array<float, kMaxDraftK> last_draft_qx_{};
  uint32_t last_draft_conf_count_ = 0u;
  std::FILE* draft_log_fp_ = nullptr;
  uint64_t dflash2_sampled_truncations_ = 0ULL;

  // Pre-allocated mutable scalar storage (zero heap allocations on replay!)
  uint32_t patched_verify_pos0_ = 0;
  uint32_t patched_verify_ple_conv_pos_ = 0;
  uint32_t patched_verify_first_pool_ = 0;
  uint32_t patched_verify_num_new_pools_ = 0;
  uint32_t patched_verify_score_blocks_ = 0;
  std::vector<uint32_t> patched_verify_dn_conv_pos_;

  std::array<uint32_t, kMaxDraftK> patched_draft_pos_{};
  std::array<uint32_t, kMaxDraftK> patched_draft_splits_{};
  std::array<uint32_t, kMaxDraftK> patched_draft_pool_{};
  std::array<uint32_t, kMaxDraftK> patched_draft_num_pools_{};
  std::array<uint32_t, kMaxDraftK> patched_draft_score_blocks_{};
  std::array<uint32_t, kMaxDraftK> patched_draft_sample_pos_{};
  std::array<uint32_t, kCopyMaxRows> patched_verify_row_pos_{};
  uint32_t patched_sample_inv_temp_bits_ = 0u;
  uint32_t patched_sample_top_p_bits_ = 0u;
  uint32_t patched_sample_min_p_bits_ = 0u;
  uint32_t patched_sample_top_k_ = 0u;
  uint32_t patched_sample_seed_lo_ = 0u;
  uint32_t patched_sample_seed_hi_ = 0u;
  uint32_t patched_commit_accepted_ = 0;
  uint32_t patched_commit_zero_flag_ = 0;
  uint32_t patched_commit_skipped_pos_ = 0;
  uint32_t patched_commit_i8_pool_ = 0;
  uint32_t patched_commit_i8_num_ = 0;
  uint32_t patched_rb_commit_n_ = 1;
  uint32_t patched_dyn_vocab_num_updates_ = 0u;
  uint32_t patched_upkeep_slot_ = 0u;
  uint32_t patched_upkeep_res_row_ = 0u;
  uint32_t patched_upkeep_first_pool_ = 0u;
  uint32_t patched_upkeep_num_new_pools_ = 0u;
  std::array<uint32_t, 8> patched_upkeep_wide_rows_{};
  CachedGraph dyn_vocab_update_graph_;

  // Ticket 42: 4-way per-slot_base LRU recorded-graph cache (`ARCJET_SLOT_GRAPH_CACHE`, default 4)
  SlotGraphLruPolicy slot_cache_policy_{kMaxSlotGraphCacheWays};
  uint32_t active_slot_cache_idx_ = 0u;
  std::array<PerSlotMtpGraphs, kMaxSlotGraphCacheWays> slot_graph_cache_{};

  // Ticket 32c + v1.9: 8-way canonicalized batched decode graph LRU cache (ABA-safe, pre-zeMemFree scrubbed).
  Result<void> record_batched_graph(runtime::PreRecordedCmdList& cl,
                                    const BatchedRow* rows,
                                    uint32_t M,
                                    const uint8_t* row_mask,
                                    const BatchedDispatchPlan& plan,
                                    runtime::GpuTimestampProfiler* profiler,
                                    std::vector<uint32_t>* ts_slots,
                                    std::vector<uint8_t>* ts_tags,
                                    uint32_t* expert_dbg_dev);
  std::array<CachedGraph, v19::BatchedGraphLruPolicy::kCapacity> batched_graph_lru_{};
  v19::BatchedGraphLruPolicy batched_graph_lru_policy_{};
  std::array<uint32_t, kMaxBatchRows> last_batched_orig_to_canon_{};
  std::array<uint32_t, kMaxBatchRows> last_batched_canon_to_orig_{};
  uint32_t last_batched_m_ = 0u;
  BatchedHeadMode last_batched_head_mode_ = BatchedHeadMode::kFullUnscreened;
  uint64_t batched_records_ = 0;
  uint32_t patched_batch_pos_[kMaxBatchRows] = {};
  uint32_t patched_batch_qsa_pool_[kMaxBatchRows] = {};
  uint32_t patched_batch_qsa_num_pools_[kMaxBatchRows] = {};
  uint32_t patched_batch_mtp_pos_[kMaxBatchRows] = {};
  uint32_t patched_batch_mtp_pool_[kMaxBatchRows] = {};
  uint32_t patched_batch_mtp_num_pools_[kMaxBatchRows] = {};
  uint32_t patched_batch_ple_conv_pos_[kMaxBatchRows] = {};
  std::vector<uint32_t> patched_batch_dn_conv_pos_;  // [kMaxBatchRows][num_hidden_layers]

  // --- Ticket 25 + Ticket 42 wide copy-block verify state (all unused / zero-cost while flag off) ---
  bool copy_block_active_ = false;
  CopyBlockPolicy copy_policy_{};
  uint32_t verify_rows_cap_ = kMaxVerifyM;   // rows the verify/rollback buffers were sized for
  uint64_t qsa_split_cap_slices_ = 0;        // QSA split scratch capacity in (row x q-head x split)
  void* wide_arena_ = nullptr;               // USM_Device: 33-row logits/eu/qsa/rollback buffers
  uint64_t wide_arena_bytes_ = 0;
  uint32_t* narrow_argmax_host_ = nullptr;   // original 5-row argmax handoff once rebound to 33 rows

  // Fallback regular command lists (used for M=1, sampling draft, debug, profiling, or rollback)
  xe::mtp::VerifyDispatchOptions verify_dispatch_opts_{};  // v1.8 T08: VerifyDispatchPlan options
  runtime::PreRecordedCmdList mtp_cl_;
  runtime::PreRecordedCmdList verify_cl_;
  runtime::PreRecordedCmdList rollback_cl_;
  runtime::GpuHostEvent verify_engram_event_;
};

}  // namespace arcjet::models::qwen4
