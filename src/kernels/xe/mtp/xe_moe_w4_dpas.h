#pragma once

#include <cstdint>
#include <string>

#include "arcjet/xe_dispatch.h"
#include "xe_mtp_dispatch.h"

namespace arcjet::xe::mtp {

// ----------------------------------------------------------------------------
// v2.0 T06/T06b: `dpas` kernels for the routed-expert union on unchanged W4_XE(g32) weights
// (symmetric gate/up, asymmetric down), M = 2..16. On by default when ARCJET_MOE_W4_DPAS is
// empty or unset; set it to 0 to turn the path off. Replaces both the single-tier V4 and the
// dual-tier route when active; other pack formats, M = 1 and prefill keep today's path.
// ----------------------------------------------------------------------------
inline constexpr uint32_t kMoeW4DpasHardMinM = 2u;
inline constexpr uint32_t kMoeW4DpasMinM = 8u;
inline constexpr uint32_t kMoeW4DpasMaxM = 16u;
inline constexpr uint32_t kMoeW4DpasHidden = 2048u;
inline constexpr uint32_t kMoeW4DpasInter = 512u;

/// ARCJET_MOE_W4_DPAS, read once on first use and then fixed for the life of the process. Unset or
/// empty = on; 1/true/on = on; 0/false/off = off; any other value warns once and counts as off.
/// Recorded command lists are cached under keys that do not know about this switch, so it must
/// never change.
bool moe_w4_dpas_enabled() noexcept;

/// ARCJET_MOE_W4_DPAS_MIN_M, read once on first use and fixed for the life of the process.
/// Integer in [2, 16], default kMoeW4DpasMinM (8) so M = 1..7 stays at 2100 MHz on fused dp4a SIMT
/// without triggering the 1500 MHz XMX PL4 clamp; invalid or out-of-range warns once and uses 8.
uint32_t moe_w4_dpas_min_m() noexcept;

/// True when this call's shapes and formats are exactly what the kernels were built for.
bool moe_w4_dpas_supported(const QuantMatrixView& W_gate_exps,
                           const QuantMatrixView& W_up_exps,
                           const QuantMatrixView& W_down_exps,
                           uint32_t M,
                           uint32_t top_k,
                           uint32_t i_active) noexcept;

/// The dispatch decision: switch on and this call supported.
bool moe_w4_dpas_selected(const QuantMatrixView& W_gate_exps,
                          const QuantMatrixView& W_up_exps,
                          const QuantMatrixView& W_down_exps,
                          uint32_t M,
                          uint32_t top_k,
                          uint32_t i_active) noexcept;

/// One line for the model-load log: whether the W4 dpas path is active for batched decode
/// M = 2..16 and why (switch value, expert shapes/formats, top_k budget). Uses the cached switch.
std::string moe_w4_dpas_load_summary(const QuantMatrixView& W_gate_exps,
                                     const QuantMatrixView& W_up_exps,
                                     const QuantMatrixView& W_down_exps,
                                     uint32_t top_k);

/// 16-bit activation buffers, carved out of `ExpertUnionScratch::mid_buf_dev` (which the FP32 kernels
/// use for h and this route does not need), so no scratch size changes.
struct MoeW4DpasBuffers {
  uint8_t* h_a = nullptr;   // [pairs][8 groups][128 B]
  float* h_q = nullptr;     // [pairs][8]
  int32_t* h_sum = nullptr; // [pairs][16]
  uint8_t* x_a = nullptr;   // [M][32 groups][128 B]
  float* x_q = nullptr;     // [M]
  int32_t* x_sum = nullptr; // [M][64] per-32-block int16 activation sums for scale-word ZP gate/up
  uint64_t bytes = 0u;      // total used
};
MoeW4DpasBuffers moe_w4_dpas_buffers(float* mid_buf_dev, uint32_t M, uint32_t top_k) noexcept;

/// Same contract as `moe_swiglu_expert_union`; UNSUPPORTED when `moe_w4_dpas_supported` is false.
/// Independent of the switch, so tests and benchmarks can run both routes in one process.
Result<void> moe_swiglu_expert_union_w4_dpas(const XeExecContext& exec,
                                             const QuantMatrixView& W_gate_exps,
                                             const QuantMatrixView& W_up_exps,
                                             const QuantMatrixView& W_down_exps,
                                             const uint32_t* expert_ids_dev,
                                             const float* expert_weights_dev,
                                             uint32_t M,
                                             uint32_t top_k,
                                             uint32_t num_experts,
                                             const float* x_dev,
                                             const ExpertUnionScratch& scratch,
                                             float* y_out_dev,
                                             uint32_t max_unique_experts = 0u,
                                             const float* row_weights_dev = nullptr);

}  // namespace arcjet::xe::mtp
