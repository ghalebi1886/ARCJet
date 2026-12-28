#pragma once

#include <cstdint>
#include <string>

#include "arcjet/types.h"
#include "arcjet/xe_dispatch.h"
#include "arcjet/xt_tables.h"

namespace arcjet::xe::xt_ops {

inline constexpr uint32_t kMoeXt30Hidden = 2048u;
inline constexpr uint32_t kMoeXt30MaxInter = 512u;
inline constexpr uint32_t kMoeXt30MaxTopK = 64u;
inline constexpr uint32_t kMoeXt30SimtMaxM = 7u;
inline constexpr uint32_t kMoeXt30DpasDefaultMinM = 8u;

/// Lightweight view of a 64 B-aligned `XT`-encoded 2D dense or 3D expert-stacked weight tensor
/// in `USM_Device` (`[payload_plane | fp16_row_scale_plane]`).
struct XtMatrixView {
  const void* data = nullptr;
  uint32_t rows = 0;                 // Logical N (output rows)
  uint32_t cols = 0;                 // Logical K (input columns, multiple of ring_cols)
  xt::XtColumnPlan plan{};           // Single-rate or 2-rate split column plan
  uint64_t expert_stride_bytes = 0;  // 64 B-aligned byte stride between experts for 3D MoE

  const uint32_t* payload_ptr(uint32_t expert_idx = 0u) const noexcept {
    if (data == nullptr) return nullptr;
    const auto* base =
        static_cast<const uint8_t*>(data) + static_cast<uint64_t>(expert_idx) * expert_stride_bytes;
    return reinterpret_cast<const uint32_t*>(base);
  }

  const uint16_t* scales_ptr(uint32_t expert_idx = 0u) const noexcept {
    if (data == nullptr) return nullptr;
    const auto* base =
        static_cast<const uint8_t*>(data) + static_cast<uint64_t>(expert_idx) * expert_stride_bytes;
    return reinterpret_cast<const uint16_t*>(base + plan.scales_offset_bytes(rows));
  }
};

/// Pre-allocated `USM_Device` scratchpad for zero-allocation dense `XT` activation quantization.
struct XtActScratch {
  uint32_t* x_hi_i8_dev = nullptr;  // [max_M * (max_K / 4)] natural int8 dwords
  uint32_t* x_lo_i8_dev = nullptr;  // [max_M * (max_K / 4)] optional low byte plane (C6 i16 mode)
  float* sx_dev = nullptr;          // [max_M] per-row activation scale
};

uint64_t xt_act_scratch_bytes(uint32_t max_M, uint32_t max_K, bool enable_i16 = true) noexcept;
XtActScratch bind_xt_act_scratch(void* base_dev,
                                 uint32_t max_M,
                                 uint32_t max_K,
                                 bool enable_i16 = true) noexcept;

enum class DenseXtKernelKind : uint8_t {
  kNone = 0,
  kSimtDp4aM1 = 1,  // 2100 MHz pure SIMT dp4a (0 dpas -> avoids PL4 1500 MHz clamp, Bug C7)
  kDpasM1 = 2,      // SG=8 XMX dpas.8x1
  kDpasM4 = 3,      // SG=8 XMX dpas.8x4
  kDpasM8 = 4,      // SG=8 XMX dpas.8x8
  kDpasM16 = 5,     // SG=8 XMX 2x dpas.8x8 (M >= 9, including prefill M > 16 via groups_y)
};

struct DenseXtDispatchPlan {
  DenseXtKernelKind kind = DenseXtKernelKind::kNone;
  const char* kernel_name = nullptr;
  uint32_t groups_x = 0u;
  uint32_t groups_y = 0u;
  uint32_t local_x = 0u;
};

/// `ARCJET_XT_M1_SIMT` env switch (cached once at first read; default ON = true so `M = 1` runs
/// at 2100 MHz on pure SIMT `dp4a` without triggering the `PL4` 1500 MHz XMX clamp; set `0` to
/// select `dense_xt_dpas_m1` for live NAS `PL4` A/B benchmarking).
bool xt_m1_simt_default_enabled() noexcept;

bool dense_xt_supported(const XtMatrixView& W, uint32_t M) noexcept;

/// Pure zero-allocation host planner for dense `XT` GEMV/GEMM (`M = 1 .. prefill`).
DenseXtDispatchPlan plan_dense_xt_dispatch(const XtMatrixView& W,
                                           uint32_t M,
                                           bool prefer_m1_simt = true) noexcept;

/// Preload AOT `xe_xt_ops` module into `exec.modules`.
Result<void> init(const XeExecContext& exec);

/// Quantize `A_dev[M, K]` FP32 activations into natural `int8` (`X_i8_dev`, `Sx_dev`) or exact
/// 16-bit `(hi, lo)` split (`X_hi_i8_dev`, `X_lo_i8_dev`, `Sx_dev`, fixing Bug C6).
Result<void> xt_quantize_activations_i8(const XeExecContext& exec,
                                        const float* A_dev,
                                        uint32_t M,
                                        uint32_t K,
                                        uint32_t* X_i8_dev,
                                        float* Sx_dev);

Result<void> xt_quantize_activations_i16(const XeExecContext& exec,
                                         const float* A_dev,
                                         uint32_t M,
                                         uint32_t K,
                                         uint32_t* X_hi_i8_dev,
                                         uint32_t* X_lo_i8_dev,
                                         float* Sx_dev);

/// Dense `XT` matmul on pre-quantized activations (`X_i8_dev` + optional `X_lo_i8_dev` + `Sx_dev`):
///   `C[M, N] = (X_quant @ dequant(W[N, K])^T) + beta * C[M, N]`.
/// Zero `Xsum` arrays (`zp == 0` across all 4 rates & mixed-rate splits), cooperative double-buffered
/// SLM `X_i8` staging (`C1`), and guarded FP32 output bus (`C4`).
Result<void> dense_xt_matmul_prequant_f32(const XeExecContext& exec,
                                          const XtMatrixView& W,
                                          const uint32_t* X_i8_dev,
                                          const uint32_t* X_lo_i8_dev,
                                          const float* Sx_dev,
                                          float* C_dev,
                                          uint32_t M,
                                          float beta = 0.0f,
                                          bool prefer_m1_simt = true);

/// End-to-end FP32-input dense `XT` matmul (`quantize -> dense_xt_*`), honoring `CODING_STANDARDS`
/// §2.3 (`auto_barrier = true` on intermediate quantization launch, caller's `auto_barrier` on final).
Result<void> dense_xt_matmul_f32(const XeExecContext& exec,
                                 const XtMatrixView& W,
                                 const float* A_dev,
                                 const XtActScratch& scratch,
                                 float* C_dev,
                                 uint32_t M,
                                 float beta = 0.0f,
                                 bool use_i16_acts = true,
                                 bool prefer_m1_simt = true);

// ============================================================================
// Routed-Expert MoE `XT3.0` Seam (`M = 1..7` 2100 MHz Quarter-SIMT `dp4a` +
// `M = 8..16` & Prefill `M > 16` XMX `dpas :s4 :b`)
// ============================================================================

enum class MoeXt30Route : uint8_t {
  kUnsupported = 0,
  kQuarterSimtDp4a = 1,  // M = 1..7 (2100 MHz, 0 dpas, 0 atomics, STREAM_BYPASS_L2 ON)
  kXmxDpas = 2,          // M = 8..16 & prefill M > 16 (SG=8 dpas.8x8 :s4 :b, zp == 0)
};

/// Pre-allocated `USM_Device` scratchpad for zero-allocation MoE `XT3.0` dispatch across any `M`.
struct MoeXt30Scratch {
  uint32_t* unique_expert_ids_dev = nullptr;    // [max_experts]
  uint32_t* unique_pair_offsets_dev = nullptr;  // [max_experts]
  uint32_t* unique_pair_counts_dev = nullptr;   // [max_experts]
  uint32_t* sorted_token_ids_dev = nullptr;     // [max_pairs]
  uint32_t* inv_pair_pos_dev = nullptr;         // [max_pairs]
  float* budgeted_weights_dev = nullptr;        // [max_pairs] (optional)
  float* dummy_float_dev = nullptr;             // [1] disjoint dummy slot for unused restrict arg
  uint32_t* num_unique_dev = nullptr;           // [1]
  uint32_t* tasks_dev = nullptr;                // [4 * max_parts * max_pairs] (`uint4` tasks)
  uint32_t* num_tasks_dev = nullptr;            // [1]
  uint32_t* x_hi_i8_dev = nullptr;              // [max_M * 512]
  uint32_t* x_lo_i8_dev = nullptr;              // [max_M * 512]
  float* x_scale_dev = nullptr;                 // [max_M]
  float* h_mid_f32_dev = nullptr;               // [max_pairs * 512] (C5 FP32 SwiGLU -> H_512 seam)
  uint32_t* h_hi_i8_dev = nullptr;              // [max_pairs * (max_inter / 4)] (DPAS intermediate)
  uint32_t* h_lo_i8_dev = nullptr;              // [max_pairs * (max_inter / 4)]
  float* h_scale_dev = nullptr;                 // [max_pairs * (max_inter / 64)]
  float* exp_out_dev = nullptr;                 // [max_parts * max_pairs * 2048]
  uint64_t total_bytes = 0ULL;
};

uint64_t moe_xt30_scratch_bytes(uint32_t max_M,
                                uint32_t top_k,
                                uint32_t max_experts = 512u,
                                uint32_t max_inter = kMoeXt30MaxInter,
                                bool include_budgeted_weights = true) noexcept;

MoeXt30Scratch bind_moe_xt30_scratch(void* base_dev,
                                     uint32_t max_M,
                                     uint32_t top_k,
                                     uint32_t max_experts = 512u,
                                     uint32_t max_inter = kMoeXt30MaxInter,
                                     bool include_budgeted_weights = true) noexcept;

uint32_t moe_xt30_num_parts(uint32_t i_active) noexcept;

uint32_t moe_xt30_launch_tasks(uint32_t M,
                               uint32_t top_k,
                               uint32_t num_experts,
                               uint32_t budget,
                               bool has_budgeted_weights,
                               uint32_t i_active) noexcept;

/// `ARCJET_MOE_XT30_DPAS_MIN_M` env threshold (cached once; integer in [2, 8], default 8).
uint32_t moe_xt30_dpas_min_m() noexcept;

bool moe_xt30_supported(const XtMatrixView& W_gate_exps,
                        const XtMatrixView& W_up_exps,
                        const XtMatrixView& W_down_exps,
                        uint32_t M,
                        uint32_t top_k,
                        uint32_t i_active = 0u,
                        bool down_fwht512 = false) noexcept;

MoeXt30Route select_moe_xt30_route(const XtMatrixView& W_gate_exps,
                                   const XtMatrixView& W_up_exps,
                                   const XtMatrixView& W_down_exps,
                                   uint32_t M,
                                   uint32_t top_k,
                                   uint32_t i_active = 0u,
                                   bool down_fwht512 = false) noexcept;

/// Launches the C5 `1-WG x 512` FP32 `moe_xt30_fwht512_quant_i8` epilogue (`H_mid_f32[pairs, 512]`
/// -> in-SLM FP32 `H_512` -> `H_hi` + optional `H_lo` + `H_sc`).
Result<void> moe_xt30_fwht512_quant(const XeExecContext& exec,
                                    const float* h_mid_f32_dev,
                                    const uint32_t* poff_dev,
                                    const uint32_t* pcnt_dev,
                                    const uint32_t* nuniq_dev,
                                    uint32_t max_pairs,
                                    uint32_t eff_inter,
                                    bool use_i16_h,
                                    uint32_t* h_hi_i8_dev,
                                    uint32_t* h_lo_i8_dev,
                                    float* h_scale_dev);

/// Dispatches routed-expert SwiGLU MoE on `XT3.0` weights (`M = 1..7` -> `moe_xt30_quarter_simt_dp4a`
/// at 2100 MHz when `down_fwht512 == false`; `M >= 8` or `down_fwht512 == true` across any `M >= 1`
/// -> `moe_xt30_dpas_gate_up` [+ `moe_xt30_fwht512_quant_i8`] + `moe_xt30_dpas_down`), with optional
/// `beta` accumulation into `y_out_dev[M, 2048]`.
Result<void> moe_swiglu_xt30(const XeExecContext& exec,
                             const XtMatrixView& W_gate_exps,
                             const XtMatrixView& W_up_exps,
                             const XtMatrixView& W_down_exps,
                             const uint32_t* expert_ids_dev,
                             const float* expert_weights_dev,
                             uint32_t M,
                             uint32_t top_k,
                             uint32_t num_experts,
                             const float* x_dev,
                             const MoeXt30Scratch& scratch,
                             float* y_out_dev,
                             uint32_t max_unique_experts = 0u,
                             uint32_t i_active = 0u,
                             bool use_i16_acts = true,
                             float beta = 0.0f,
                             bool down_fwht512 = false);

}  // namespace arcjet::xe::xt_ops
