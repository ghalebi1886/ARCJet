#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "arcjet/types.h"
#include "arcjet/xe_dispatch.h"

namespace arcjet::runtime {
class ZeArenaAllocator;
}  // namespace arcjet::runtime

namespace arcjet::xe::gemv {

// ============================================================================
// ARCJet v1.6 — Screened LM Head (M = 1..8) & High-Bandwidth Dynamic Draft
// Vocabulary Head API (model-agnostic Intel Xe GEMV layer)
// ============================================================================

inline constexpr uint32_t kScreenedMaxM = 8u;
inline constexpr uint32_t kScreenedMaxTopK = 64u;
inline constexpr uint32_t kScreenedTopKGroups = 32u;
inline constexpr uint32_t kScreenedDefaultMaxSurvivors = 4096u;
inline constexpr uint32_t kHi6BoundChunkCols = 256u;
inline constexpr uint32_t kScreenedMaxBonusTokens = 512u;
inline constexpr uint32_t kScreenedInvalidTokenId = 0xFFFFFFFFu;
inline constexpr uint32_t kDraftFastTallMaxRows = 65536u;

/// Preload AOT `xe_screened_lm_head` OpenCL module into `exec.modules`.
Result<void> screened_lm_head_init(const XeExecContext& exec);

/// Env toggle for exact 6-bit (`HI6`) upper-bound Screened LM Head (`ARCJET_LM_HEAD_HI6`).
/// v1.6 T07: default ON (NAS A/B: ~1.5% faster short-context decode, 128/128 greedy parity,
/// KLD unchanged; set `ARCJET_LM_HEAD_HI6=0` to disable).
bool lm_head_hi6_enabled() noexcept;

/// Env toggle for opt-in coarse 3-bit proxy top-64 exact rescore (`ARCJET_LM_HEAD_PROXY3`,
/// default disabled).
bool lm_head_proxy3_enabled() noexcept;

/// Env toggle for routing generic `matvec_f32_tall` (pruned shapes `rows <= 65536`) through the
/// SLM+Split-K draft-head fast path (`ARCJET_W4_DRAFT_FAST`, default disabled inside generic
/// `matvec_f32_tall` until NAS A/B gate; callers can always invoke `draft_head_w4_fast_f32` or
/// `draft_head_with_bonus_f32` directly).
bool w4_draft_fast_enabled() noexcept;

// ----------------------------------------------------------------------------
// 1. Exact 6-Bit Upper-Bound Screened LM Head (HI6 + per-256-col L2 bound +
//    exact 0-ULP W8_XE survivor rescore, M = 1..8, 1 <= top_k <= 64)
// ----------------------------------------------------------------------------

/// Host-side packed representation of `W8_XE` (or `Q8_0_XE`) for exact 6-bit screening:
///   - `q_int8 = (4 * u_hi - 126.5) + (u_lo - 1.5)`, `u_hi in [0, 63]`, `u_lo in [0, 3]`.
///   - `hi6_p1`: `[nb_cnt, kb32, 6, 8]` SG=8 coalesced words (`4` words `ql` + `2` words `qh`).
///   - `p2_scales`: `[nb_cnt, num_kg, 8]` FP16 scales (verbatim from `W8_XE` Plane 2).
///   - `chunk_bound_f32`: `[nb_cnt, num_bound_chunks, 8]` SG=8 coalesced FP32 Cauchy-Schwarz
///     upper-bound coefficients per 256-col chunk (`||r_c||_2 + 2.5e-4 * ||w_c||_2`, inflated by
///     `(1 + 1e-4)` so IEEE-754 FP32 dot rounding is rigorously covered even under cancellation).
struct Hi6PackedHost {
  uint32_t rows = 0u;
  uint32_t cols = 0u;
  uint16_t group_size = 32u;
  uint32_t bound_chunk_cols = kHi6BoundChunkCols;
  uint32_t num_bound_chunks = 0u;
  std::vector<uint32_t> hi6_p1;
  std::vector<uint16_t> p2_scales;
  std::vector<float> chunk_bound_f32;
};

/// Device view for exact 6-bit (`HI6`) Screened LM Head (`M = 1..8`).
struct Hi6MatrixView {
  const uint32_t* hi6_p1_dev = nullptr;
  const uint16_t* p2_scales_dev = nullptr;
  const float* chunk_bound_f32_dev = nullptr;
  QuantMatrixView w8_full{};
  uint32_t rows = 0u;
  uint32_t cols = 0u;
  uint16_t group_size = 32u;
  uint32_t bound_chunk_cols = kHi6BoundChunkCols;
};

/// Owned `ZeArenaAllocator`-backed `USM_Device` sidecar arena holding a packed `HI6` table
/// (`~421 MiB` for `248,320 x 2048`, strictly `<= 2 GiB` with `>= 6 GiB` host headroom guard).
struct Hi6DeviceBuffer {
  void* arena_buf = nullptr;
  size_t arena_bytes = 0u;
  Hi6MatrixView view{};
};

/// Pre-allocated caller-owned `USM_Device` scratchpad (backed by `ZeArenaAllocator`) for
/// zero-allocation steady-state `HI6` screening across `1 <= M <= max_m` (`max_m <= 8`).
struct Hi6ScreenScratch {
  void* device_buf = nullptr;
  size_t device_bytes = 0u;
  uint32_t max_rows = 0u;
  uint32_t max_cols = 0u;
  uint32_t max_m = 0u;
  uint32_t max_survivors = 0u;

  float* x_sum_g32_dev = nullptr;       // [max_m, kb32]
  float* x_chunk_norm_dev = nullptr;    // [max_m, num_bound_chunks]
  float* z_lb_dev = nullptr;            // [max_m, max_rows]
  float* z_ub_dev = nullptr;            // [max_m, max_rows]
  float* topk_part_val_dev = nullptr;   // [max_m, kScreenedTopKGroups * kScreenedMaxTopK]
  uint32_t* topk_part_id_dev = nullptr; // [max_m, kScreenedTopKGroups * kScreenedMaxTopK]
  float* cutoff_dev = nullptr;          // [max_m]
  uint32_t* surv_ids_dev = nullptr;     // [max_m, max_survivors]
  uint32_t* surv_count_dev = nullptr;   // [max_m]
  uint32_t* surv_overflow_dev = nullptr;// [max_m]
};

/// Pack a `W8_XE` / `Q8_0_XE` (`group_size` in `{32, 128}`) matrix into `HI6` plane + scales +
/// per-256-col L2 residual bounds.
bool pack_w8_to_hi6(const uint8_t* w8_xe_data,
                    uint32_t rows,
                    uint32_t cols,
                    uint16_t group_size,
                    Hi6PackedHost& out);

/// Compute contiguous 256B-aligned `USM_Device` arena bytes for uploading `packed` (0 on invalid).
size_t hi6_packed_device_bytes(const Hi6PackedHost& packed) noexcept;

/// Allocate and upload a `HI6` sidecar into `USM_Device` via `ZeArenaAllocator` (enforcing
/// ADR-0002 `<= 2 GiB` arena cap and ADR-0003 `>= 6 GiB` host RAM headroom guard).
Result<void> upload_hi6_to_device(runtime::ZeArenaAllocator* alloc,
                                  const Hi6PackedHost& packed,
                                  const QuantMatrixView& w8_full,
                                  Hi6DeviceBuffer& out);

/// Free a `ZeArenaAllocator`-backed `HI6` sidecar (call ONLY after GPU sync / in shutdown).
void free_hi6_device_buffer(runtime::ZeArenaAllocator* alloc, Hi6DeviceBuffer& buf) noexcept;

/// Compute total `USM_Device` scratch bytes required for `Hi6ScreenScratch` (0 on invalid/overflow).
size_t hi6_screen_scratch_bytes(uint32_t V,
                                uint32_t K,
                                uint32_t max_m = kScreenedMaxM,
                                uint32_t max_survivors = kScreenedDefaultMaxSurvivors) noexcept;

/// Allocate `USM_Device` scratchpad once in `init()` via `ZeArenaAllocator` (ADR-0002/0003 guarded).
Result<void> alloc_hi6_screen_scratch(runtime::ZeArenaAllocator* alloc,
                                      uint32_t V,
                                      uint32_t K,
                                      uint32_t max_m,
                                      uint32_t max_survivors,
                                      Hi6ScreenScratch& scratch);

/// Free `USM_Device` scratchpad (call ONLY after GPU sync / in shutdown).
void free_hi6_screen_scratch(runtime::ZeArenaAllocator* alloc, Hi6ScreenScratch& scratch) noexcept;

/// End-to-end exact 6-bit upper-bound Screened LM Head for `1 <= M <= 8` rows and `1 <= top_k <= 64`:
/// Writes **0-ULP bit-identical** `W8_XE` logits to `logits_out_dev[m * V + v]` for every surviving
/// row (`isnan(z_ub) || z_ub[m, v] >= tau_k[m]`) and `-INFINITY` for provably pruned rows.
/// When `forced_row_ids_dev != nullptr` (`[M]` vocab IDs, `kScreenedInvalidTokenId` = none),
/// row `forced_row_ids_dev[m]` is ALWAYS force-rescored with exact 0-ULP `W8_XE` even if below
/// `tau_k[m]` (required for Leviathan-Chen sampled MTP verification `p_target(draft_tok)`).
Result<void> lm_head_hi6_screen_f32(const XeExecContext& exec,
                                    const Hi6MatrixView& view,
                                    const float* X_dev,
                                    uint32_t M,
                                    uint32_t top_k,
                                    const Hi6ScreenScratch& scratch,
                                    float* logits_out_dev,
                                    const uint32_t* forced_row_ids_dev = nullptr);

// ----------------------------------------------------------------------------
// 2. Opt-In Coarse 3-Bit Proxy Top-64 Exact W8_XE Rescore (FlashHead-style,
//    g128 ~197 MiB for 248,320 x 2048, M = 1..8)
// ----------------------------------------------------------------------------

inline constexpr uint32_t kProxy3GroupSize = 128u;

/// Host-side packed 3-bit `g128` asymmetric MSE-optimal proxy table:
///   - `q3_p1`: `[nb_cnt, kb32, 3, 8]` SG=8 coalesced uint32 words (`w0` = lo2[0..15],
///     `w1` = lo2[16..31], `w2` = hi1[0..31], byte-aligned for zero-shuffle float4 SIMD unpack).
///   - `p2_scale_zp`: `[nb_cnt, num_kg128, 2, 8]` SG=8 coalesced FP16 `(scale, min)` per 128 cols.
struct Proxy3PackedHost {
  uint32_t rows = 0u;
  uint32_t cols = 0u;
  uint16_t group_size = kProxy3GroupSize;
  std::vector<uint32_t> q3_p1;
  std::vector<uint16_t> p2_scale_zp;
};

/// Device view for coarse 3-bit proxy top-64 exact rescore (`M = 1..8`).
struct Proxy3MatrixView {
  const uint32_t* q3_p1_dev = nullptr;
  const uint16_t* p2_scale_zp_dev = nullptr;
  QuantMatrixView w8_full{};
  uint32_t rows = 0u;
  uint32_t cols = 0u;
  uint16_t group_size = kProxy3GroupSize;
};

/// Owned `ZeArenaAllocator`-backed `USM_Device` sidecar arena holding a packed `Proxy3` table
/// (`~197 MiB` for `248,320 x 2048`, strictly `<= 2 GiB` with `>= 6 GiB` host headroom guard).
struct Proxy3DeviceBuffer {
  void* arena_buf = nullptr;
  size_t arena_bytes = 0u;
  Proxy3MatrixView view{};
};

/// Pre-allocated caller-owned `USM_Device` scratchpad (backed by `ZeArenaAllocator`) for
/// zero-allocation steady-state 3-bit proxy scoring + top-K selection across `1 <= M <= max_m`.
struct Proxy3Scratch {
  void* device_buf = nullptr;
  size_t device_bytes = 0u;
  uint32_t max_rows = 0u;
  uint32_t max_cols = 0u;
  uint32_t max_m = 0u;

  float* x_sum_g128_dev = nullptr;      // [max_m, num_kg128]
  float* proxy_scores_dev = nullptr;    // [max_m, max_rows]
  float* topk_part_val_dev = nullptr;   // [max_m, kScreenedTopKGroups * kScreenedMaxTopK]
  uint32_t* topk_part_id_dev = nullptr; // [max_m, kScreenedTopKGroups * kScreenedMaxTopK]
};

/// Compute exact packed byte size (`q3_p1` + `p2_scale_zp`) of a 3-bit `g128` proxy table.
uint64_t proxy3_packed_bytes(uint32_t rows, uint32_t cols) noexcept;

/// Pack a `W8_XE` / `Q8_0_XE` (`src_group_size` in `{32, 128}`) matrix into asymmetric
/// MSE-optimal clipped 3-bit `g128` proxy planes.
bool pack_w8_to_proxy3(const uint8_t* w8_xe_data,
                       uint32_t rows,
                       uint32_t cols,
                       uint16_t src_group_size,
                       Proxy3PackedHost& out);

/// Compute contiguous 256B-aligned `USM_Device` arena bytes for uploading `packed` (0 on invalid).
size_t proxy3_packed_device_bytes(const Proxy3PackedHost& packed) noexcept;

/// Allocate and upload a `Proxy3` sidecar into `USM_Device` via `ZeArenaAllocator` (enforcing
/// ADR-0002 `<= 2 GiB` arena cap and ADR-0003 `>= 6 GiB` host RAM headroom guard).
Result<void> upload_proxy3_to_device(runtime::ZeArenaAllocator* alloc,
                                     const Proxy3PackedHost& packed,
                                     const QuantMatrixView& w8_full,
                                     Proxy3DeviceBuffer& out);

/// Free a `ZeArenaAllocator`-backed `Proxy3` sidecar (call ONLY after GPU sync / in shutdown).
void free_proxy3_device_buffer(runtime::ZeArenaAllocator* alloc, Proxy3DeviceBuffer& buf) noexcept;

/// Compute total `USM_Device` scratch bytes required for `Proxy3Scratch` (0 on invalid/overflow).
size_t proxy3_scratch_bytes(uint32_t V,
                            uint32_t K,
                            uint32_t max_m = kScreenedMaxM) noexcept;

/// Allocate `USM_Device` scratchpad once in `init()` via `ZeArenaAllocator` (ADR-0002/0003 guarded).
Result<void> alloc_proxy3_scratch(runtime::ZeArenaAllocator* alloc,
                                  uint32_t V,
                                  uint32_t K,
                                  uint32_t max_m,
                                  Proxy3Scratch& scratch);

/// Free `USM_Device` scratchpad (call ONLY after GPU sync / in shutdown).
void free_proxy3_scratch(runtime::ZeArenaAllocator* alloc, Proxy3Scratch& scratch) noexcept;

/// End-to-end 3-bit coarse proxy screen + GPU top-K (`1 <= top_k <= 64`) selector + exact 0-ULP
/// `W8_XE` rescore across `1 <= M <= 8` rows.
/// Writes `cand_ids_out_dev[m * top_k + c]` and exact `W8_XE` `cand_logits_out_dev[m * top_k + c]`.
/// When `forced_row_ids_dev != nullptr` (`[M]`, `kScreenedInvalidTokenId` = none), guarantees that
/// `forced_row_ids_dev[m]` is included in `cand_ids_out_dev[m, 0..top_k-1]` and rescored with
/// exact 0-ULP `W8_XE` (replacing slot `top_k - 1` if it fell outside coarse top-K).
/// When `scatter_logits_out_dev != nullptr` (`[M, V]`), additionally fills `-INFINITY` across
/// `[M, V]` and scatters the exact rescored candidate logits into `scatter_logits_out_dev[m, id]`.
Result<void> lm_head_proxy3_topk_rescore_f32(const XeExecContext& exec,
                                             const Proxy3MatrixView& view,
                                             const float* X_dev,
                                             uint32_t M,
                                             uint32_t top_k,
                                             const Proxy3Scratch& scratch,
                                             uint32_t* cand_ids_out_dev,
                                             float* cand_logits_out_dev,
                                             const uint32_t* forced_row_ids_dev = nullptr,
                                             float* scatter_logits_out_dev = nullptr);

// ----------------------------------------------------------------------------
// 3. High-Bandwidth Pruned W4_XE Draft Vocabulary Head + Dynamic <= 512 Bonus
//    Prompt-Row W8_XE Kernel
// ----------------------------------------------------------------------------

/// Launch geometry for the TLB-coalesced SLM+Split-K `W4_XE` draft vocabulary head kernel.
struct DraftHeadFastPlan {
  uint32_t k_par = 1u;
  uint32_t nb_per_wg = 8u;
  uint32_t groups_x = 1u;
  uint32_t local_x = 64u;
  bool use_slm_x = false;
};

/// Select optimal TLB-coalesced intra-WG Split-K + SLM launch plan for a pruned `W4_XE` draft head.
DraftHeadFastPlan choose_draft_head_w4_plan(uint32_t N, uint32_t K) noexcept;

/// High-bandwidth pruned `W4_XE` draft-head GEMV (`gemv_sg8_w4_xe_draft_fast`): caches `x` +
/// `x_sum` in SLM once per WG and runs TLB-coalesced `block_read8` intra-WG Split-K (`<= 4` 4KB
/// pages/WG, low GRF pressure; target: 0 GRF spills on arl-h, pending Wave-2 ocloc).
Result<void> draft_head_w4_fast_f32(const XeExecContext& exec,
                                    const QuantMatrixView& W_draft,
                                    const float* x_dev,
                                    float* y_dev,
                                    float alpha = 1.0f,
                                    float beta = 0.0f);

/// Score up to `512` dynamic conversation-specific token IDs (`bonus_token_ids_dev[0..num_bonus-1]`)
/// directly against the full `W8_XE` / `Q8_0_XE` LM head (`0-ULP` exact vs `gemv_sg8_w8_xe`).
/// Pre-recorded mutable command lists (`CODING_STANDARDS.md §2.1`) can pass a fixed `num_bonus`
/// capacity (`max_bonus <= 512`) and pad unused slots with `kScreenedInvalidTokenId` (`0xFFFFFFFFu`)
/// or any `id >= W_full_w8.rows`: padded slots skip all `W8_XE` loads and write `-INFINITY` so
/// stale logits from prior steps never leak into token selection and the command list never needs
/// re-recording. `num_bonus == 0` is a clean no-op (`Ok`).
Result<void> draft_head_bonus_w8_f32(const XeExecContext& exec,
                                     const QuantMatrixView& W_full_w8,
                                     const float* x_dev,
                                     const uint32_t* bonus_token_ids_dev,
                                     uint32_t num_bonus,
                                     float* y_bonus_dev,
                                     float alpha = 1.0f,
                                     float beta = 0.0f);

/// Chained pruned `W4_XE` draft head (`y_out_dev[0..W_draft.rows-1]`) + dynamic `<= 512` bonus
/// prompt-row `W8_XE` scoring (`y_out_dev[W_draft.rows .. W_draft.rows + num_bonus - 1]`).
/// Enforces `auto_barrier = true` between internal stages (`CODING_STANDARDS.md §2.3`) and honors
/// caller's `exec.auto_barrier` on the final launch.
Result<void> draft_head_with_bonus_f32(const XeExecContext& exec,
                                       const QuantMatrixView& W_draft,
                                       const QuantMatrixView& W_full_w8,
                                       const float* x_dev,
                                       const uint32_t* bonus_token_ids_dev,
                                       uint32_t num_bonus,
                                       float* y_out_dev,
                                       float alpha = 1.0f,
                                       float beta = 0.0f);

}  // namespace arcjet::xe::gemv
