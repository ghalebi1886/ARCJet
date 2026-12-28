#pragma once

#include <cstdint>
#include <string>

#include "arcjet/types.h"
#include "arcjet/xe_dispatch.h"

namespace arcjet::xe::mtp {

// ----------------------------------------------------------------------------
// v2.0 S3: SG=8 INT8 `dpas.8x{4,8}x32` kernels for dense W8_XE(g32) / Q8_0_XE
// projections and fused Hyper-Connection (hc_down / hc_up) at M >= min_m.
//
// Zero-scratch, single-launch design:
//   - Activations are quantized on-the-fly per 32-element K-block into exact
//     16-bit signed fixed point x = q * (256 * hi + lo) (hi, lo in [-128, 127]),
//     eliminating global activation scratch and concurrent-launch races under
//     auto_barrier = false (PreRecordedCmdList / mutable graph replay safe).
//   - Native W8_XE(g32) Plane 1 VNNI4 signed int8 weights feed directly into
//     intel_sub_group_i8_i8_matrix_mad_k32 with zero bit-unpacking.
//   - M = 1 ALWAYS remains on legacy SIMT (kDenseW8DpasHardMinM = 2).
// ----------------------------------------------------------------------------
inline constexpr uint32_t kDenseW8DpasHardMinM = 2u;
inline constexpr uint32_t kDenseW8DpasDefaultMinM = 8u;
inline constexpr uint32_t kDenseW8DpasMaxMinM = 16u;
inline constexpr uint32_t kDenseW8DpasMaxPrefillInterceptM = 16u;

/// ARCJET_DENSE_W8_DPAS, read once on first use and fixed for the life of the process.
/// Unset/empty/1/true/on = on (default); 0/false/off = off; unrecognized warns once and is off.
bool dense_w8_dpas_enabled() noexcept;

/// ARCJET_DENSE_W8_DPAS_MIN_M, read once on first use and fixed for the life of the process.
/// Integer in [2, 16], default 8 (NAS silicon showed M=4 MTP stays faster on unthrottled SIMT;
/// M>=8 multi-agent batched decode uses XMX dpas); invalid or out-of-range warns once and defaults to 8.
/// M = 1 is never intercepted.
uint32_t dense_w8_dpas_min_m() noexcept;

/// True when `dense_w8_dpas_matmul_f32` supports `W` and `M` (independent of env switches).
/// Requires W8_XE or Q8_0_XE, effective group_size == 32, no zero point, non-null 4B-aligned
/// data, rows > 0, cols > 0, and M >= kDenseW8DpasHardMinM (2).
bool dense_w8_dpas_supported(const QuantMatrixView& W, uint32_t M) noexcept;

/// Dispatch decision for dense matmul: switch on, M >= dense_w8_dpas_min_m(), and supported.
bool dense_w8_dpas_selected(const QuantMatrixView& W, uint32_t M) noexcept;

/// True when `hc_down_silu_split_w8_dpas` supports this HC down weight/shape/M configuration.
bool dense_w8_dpas_hc_down_supported(const QuantMatrixView& W_down,
                                     const QuantMatrixView* W_inject_fp16_opt,
                                     uint32_t M,
                                     uint32_t hc_lowrank,
                                     uint32_t hc_count,
                                     bool has_inject_out = true) noexcept;

/// Dispatch decision for fused HC down: switch on, M >= dense_w8_dpas_min_m(), and supported.
bool dense_w8_dpas_hc_down_selected(const QuantMatrixView& W_down,
                                    const QuantMatrixView* W_inject_fp16_opt,
                                    uint32_t M,
                                    uint32_t hc_lowrank,
                                    uint32_t hc_count,
                                    bool has_inject_out = true) noexcept;

/// True when `hc_up_mix_collapse_w8_dpas` supports this HC up weight/shape/M configuration.
bool dense_w8_dpas_hc_up_supported(const QuantMatrixView& W_up,
                                   uint32_t M,
                                   uint32_t hc_count,
                                   uint32_t hidden_size) noexcept;

/// Dispatch decision for fused HC up: switch on, M >= dense_w8_dpas_min_m(), and supported.
bool dense_w8_dpas_hc_up_selected(const QuantMatrixView& W_up,
                                  uint32_t M,
                                  uint32_t hc_count,
                                  uint32_t hidden_size) noexcept;

enum class DenseW8DpasKernelKind : uint8_t {
  kNone = 0,
  kCoopM4 = 1,
  kCoopM8 = 2,
  kCoopM16 = 3,
  kKpar8M4 = 4,
  kKpar8M8 = 5,
  kKpar8M16 = 6,
};

struct DenseW8DpasPlan {
  DenseW8DpasKernelKind kind = DenseW8DpasKernelKind::kNone;
  const char* kernel_name = nullptr;
  uint32_t groups_x = 0u;
  uint32_t groups_y = 0u;
  uint32_t local_x = 0u;
};

/// Pure host planner for dense `W8_XE(g32)` DPAS kernel selection and launch geometry.
/// Returns `kind == kNone` when `dense_w8_dpas_supported(W, M)` is false.
DenseW8DpasPlan dense_w8_dpas_plan(const QuantMatrixView& W, uint32_t M) noexcept;

struct DenseW8DpasHcPlan {
  const char* kernel_name = nullptr;
  uint32_t groups_x = 0u;
  uint32_t groups_y = 0u;
  uint32_t local_x = 0u;
};

/// Pure host planners for fused HC down / HC up DPAS kernels.
DenseW8DpasHcPlan dense_w8_dpas_hc_down_plan(const QuantMatrixView& W_down,
                                             const QuantMatrixView* W_inject_fp16_opt,
                                             uint32_t M,
                                             uint32_t hc_lowrank,
                                             uint32_t hc_count,
                                             bool has_inject_out = true) noexcept;
DenseW8DpasHcPlan dense_w8_dpas_hc_up_plan(const QuantMatrixView& W_up,
                                           uint32_t M,
                                           uint32_t hc_count,
                                           uint32_t hidden_size) noexcept;

/// One-line startup summary describing cached switch state and eligibility of `W_sample`.
std::string dense_w8_dpas_load_summary(const QuantMatrixView& W_sample);

/// Single-launch, zero-scratch SG=8 INT8 `dpas` matmul:
///   C[M, N] = A[M, K] @ dequant(W[N, K])^T + beta * C[M, N]  (if beta != 0.0f)
/// Independent of the env switch so tests and benchmarks can call both routes in one process.
Result<void> dense_w8_dpas_matmul_f32(const XeExecContext& exec,
                                      const QuantMatrixView& W,
                                      const float* A_dev,
                                      float* C_dev,
                                      uint32_t M,
                                      float beta = 0.0f);

/// Single-launch, zero-scratch SG=8 INT8 `dpas` fused HC down (+ optional separate FP16_XE
/// inject) + `/hc_count` + SiLU + split. Independent of the env switch.
Result<void> hc_down_silu_split_w8_dpas(const XeExecContext& exec,
                                        const QuantMatrixView& W_down,
                                        const QuantMatrixView* W_inject_fp16_opt,
                                        const float* x_norm_dev,
                                        float* lo_out_dev,
                                        float* inject_out_dev,
                                        uint32_t M,
                                        uint32_t hc_lowrank,
                                        uint32_t hc_count);

/// Single-launch, zero-scratch SG=8 INT8 `dpas` fused HC up + FP32 sigmoid + multi-stream
/// collapse. Independent of the env switch.
Result<void> hc_up_mix_collapse_w8_dpas(const XeExecContext& exec,
                                        const QuantMatrixView& W_up,
                                        const float* lo_dev,
                                        const float* x_norm_dev,
                                        float* mixed_out_dev,
                                        uint32_t M,
                                        uint32_t hc_count,
                                        uint32_t hidden_size);

}  // namespace arcjet::xe::mtp
