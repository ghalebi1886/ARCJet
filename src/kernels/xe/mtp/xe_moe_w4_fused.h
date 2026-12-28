#pragma once

#include <cstdint>
#include <string>

#include "arcjet/xe_dispatch.h"
#include "xe_mtp_dispatch.h"

namespace arcjet::xe::mtp {

// ----------------------------------------------------------------------------
// v3.0 W1-2: 1-launch fused quarter-expert `dp4a` SIMT kernels for routed MoE
// on planar W4_XE(g32) weights (symmetric gate/up, asymmetric down), M = 1..7.
// Keeps GT unthrottled at 2100 MHz (zero XMX PL4 hysteresis tax), supports
// full inter=512 (4 quarters) and hetero partial i_active=320 (3 slices),
// writes deterministic partial sums per (pair, slice) with zero atomics, and
// allocates zero new USM_Device buffers.
// ----------------------------------------------------------------------------
inline constexpr uint32_t kMoeW4FusedSimtMinM = 1u;
inline constexpr uint32_t kMoeW4FusedSimtMaxM = 7u;
inline constexpr uint32_t kMoeW4FusedHidden = 2048u;
inline constexpr uint32_t kMoeW4FusedInter = 512u;
inline constexpr uint32_t kMoeW4FusedQuarter = 128u;
inline constexpr uint32_t kMoeW4FusedMaxParts = kMoeW4FusedInter / kMoeW4FusedQuarter;
inline constexpr uint32_t kMoeW4FusedMaxTopK = 512u;

enum class MoeW4RouteV30 : uint8_t {
  kFallbackSimtV4 = 0,
  kFusedQuarterSimt = 1,
  kXmxDpas = 2,
};

constexpr uint64_t moe_w4_fused_align64(uint64_t v) noexcept {
  return (v + 63ULL) & ~uint64_t{63ULL};
}

constexpr uint32_t moe_w4_fused_num_parts(uint32_t i_active) noexcept {
  const uint32_t eff = (i_active == 0u) ? kMoeW4FusedInter : i_active;
  return (eff + kMoeW4FusedQuarter - 1u) / kMoeW4FusedQuarter;
}

/// Exact 64B-aligned byte footprint carved from `ExpertUnionScratch::mid_buf_dev`.
constexpr uint64_t moe_w4_fused_mid_scratch_bytes(uint32_t M,
                                                  uint32_t top_k,
                                                  uint32_t i_active = 0u) noexcept {
  const uint64_t pairs = uint64_t{M} * uint64_t{top_k};
  const uint64_t parts = uint64_t{moe_w4_fused_num_parts(i_active)};
  const uint64_t max_tasks = parts * pairs;
  uint64_t off = 0ULL;
  off = moe_w4_fused_align64(off + max_tasks * 4ULL * sizeof(uint32_t));            // tasks (uint4)
  off = moe_w4_fused_align64(off + sizeof(uint32_t));                               // ntask[1]
  off = moe_w4_fused_align64(off + uint64_t{M} * (kMoeW4FusedHidden / 4u) * 4ULL);  // x_i8 [M, 2048 B]
  off = moe_w4_fused_align64(off + uint64_t{M} * (kMoeW4FusedHidden / 32u) * sizeof(float));  // x_scale
  off = moe_w4_fused_align64(off + uint64_t{M} * (kMoeW4FusedHidden / 32u) * sizeof(float));  // x_gsum
  return off;
}

static_assert(moe_w4_fused_mid_scratch_bytes(1u, 8u, 512u) <=
                  1ULL * 8u * kMoeW4FusedInter * sizeof(float),
              "M=1 fused MoE scratch must fit in mid_buf_dev");
static_assert(moe_w4_fused_mid_scratch_bytes(4u, 8u, 512u) <=
                  4ULL * 8u * kMoeW4FusedInter * sizeof(float),
              "M=4 fused MoE scratch must fit in mid_buf_dev");
static_assert(moe_w4_fused_mid_scratch_bytes(7u, 8u, 512u) <=
                  7ULL * 8u * kMoeW4FusedInter * sizeof(float),
              "M=7 fused MoE scratch must fit in mid_buf_dev");
static_assert(moe_w4_fused_mid_scratch_bytes(7u, 8u, 320u) <=
                  7ULL * 8u * 320ULL * sizeof(float),
              "M=7 hetero i_active=320 fused MoE scratch must fit in mid_buf_dev");

/// ARCJET_MOE_W4_FUSED_SIMT, read once on first use and fixed for the life of the process.
/// Unset/empty/1/true/on = on (default); 0/false/off = off; unrecognized warns once and stays off.
bool moe_w4_fused_simt_enabled() noexcept;

/// True when `xe_moe_w4_fused` AOT kernels are available (defaults true before GPU `init()`; set
/// false by `xe::mtp::init()` when `xe_moe_w4_fused_arl-h.bin` is absent or fails to load so
/// dispatch falls back cleanly instead of failing on first launch).
bool moe_w4_fused_simt_module_ready() noexcept;
void set_moe_w4_fused_simt_module_ready(bool ready) noexcept;

/// Safe upper bound on quarter-expert work-groups (`launch_tasks >= ntask[0]`) accounting for
/// actual `has_budgeted_weights`, root-row pinning (`max(budget, top_k)`), and duplicate expert IDs.
uint32_t moe_w4_fused_launch_tasks(uint32_t M,
                                   uint32_t top_k,
                                   uint32_t num_experts,
                                   uint32_t budget,
                                   bool has_budgeted_weights,
                                   uint32_t i_active = 0u) noexcept;

/// True when shapes (`inter_storage` in [64, 512] multiple of 64, e.g. full 512 or compact hetero
/// 320), planar W4_XE(g32) formats (symmetric gate/up, asymmetric down), alignment, i_active
/// (0 or multiple of 64 in [64, inter_storage]), M in [1, 7], top_k in [1, 512], and scratch
/// budget are supported by the fused quarter-expert dp4a SIMT kernels.
bool moe_w4_fused_simt_supported(const QuantMatrixView& W_gate_exps,
                                 const QuantMatrixView& W_up_exps,
                                 const QuantMatrixView& W_down_exps,
                                 uint32_t M,
                                 uint32_t top_k,
                                 uint32_t i_active = 0u) noexcept;

/// Dispatch decision for fused quarter-expert dp4a SIMT: switch on, supported, and not overridden
/// by `moe_w4_dpas_selected` (e.g. when `ARCJET_MOE_W4_DPAS_MIN_M` is lowered below 8).
bool moe_w4_fused_simt_selected(const QuantMatrixView& W_gate_exps,
                                const QuantMatrixView& W_up_exps,
                                const QuantMatrixView& W_down_exps,
                                uint32_t M,
                                uint32_t top_k,
                                uint32_t i_active = 0u) noexcept;

/// Pure v3.0 routed-expert W4_XE(g32) route resolver across M = 1..16+.
MoeW4RouteV30 select_moe_w4_route_v30(const QuantMatrixView& W_gate_exps,
                                      const QuantMatrixView& W_up_exps,
                                      const QuantMatrixView& W_down_exps,
                                      uint32_t M,
                                      uint32_t top_k,
                                      uint32_t i_active = 0u) noexcept;

/// One-line startup summary describing cached switch state and eligibility.
std::string moe_w4_fused_simt_load_summary(const QuantMatrixView& W_gate_exps,
                                           const QuantMatrixView& W_up_exps,
                                           const QuantMatrixView& W_down_exps,
                                           uint32_t top_k);

/// Zero-allocation buffers carved out of `ExpertUnionScratch::mid_buf_dev` (64-byte aligned).
struct MoeW4FusedSimtBuffers {
  uint32_t* tasks = nullptr;   // [max_tasks * 4] uint4 task descriptors
  uint32_t* ntask = nullptr;   // [1] active task count written on GPU
  uint32_t* x_i8 = nullptr;    // [M * 512] even/odd packed int8 activations (2048 B / token)
  float* x_scale = nullptr;    // [M * 64] per-32-group FP32 activation scales
  float* x_gsum = nullptr;     // [M * 64] per-32-group sx * sum(q_x) for 0-extra-byte scale-word ZP
  uint32_t num_parts = 0u;     // quarter slices per pair (4 for 512, 3 for 320)
  uint32_t max_tasks = 0u;     // num_parts * M * top_k upper bound
  uint64_t bytes = 0u;         // total bytes carved from mid_buf_dev
};

MoeW4FusedSimtBuffers moe_w4_fused_simt_buffers(float* mid_buf_dev,
                                                uint32_t M,
                                                uint32_t top_k,
                                                uint32_t i_active = 0u) noexcept;

/// Same contract as `moe_swiglu_expert_union`; UNSUPPORTED when `moe_w4_fused_simt_supported` is false.
/// Independent of the env switch so tests and benchmarks can call both routes in one process.
Result<void> moe_swiglu_expert_union_w4_fused_simt(const XeExecContext& exec,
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
                                                   const float* row_weights_dev = nullptr,
                                                   uint32_t i_active = 0u);

}  // namespace arcjet::xe::mtp
