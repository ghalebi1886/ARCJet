#pragma once

#include <cstdint>

#include "arcjet/types.h"
#include "arcjet/xe_dispatch.h"

namespace arcjet::xe::gemm {

/// v1.6 T06: Minimum average tokens-per-expert (`(T * top_k) / 256`) for grouped BM=32 XMX MoE
/// prefill. Default `24` (overrideable via `ARCJET_MOE_XMX_MIN_AVG_ME`) so BOTH `chunk = 896`
/// (`avg_m_e = 28`) AND `chunk = 1024` (`avg_m_e = 32`) hit BM=32 grouped XMX MoE instead of
/// falling back to legacy m16 grouped GEMM.
uint32_t moe_xmx_min_avg_m_e() noexcept;
/// Whether that value comes from the environment (a valid one) instead of the default.
bool moe_xmx_min_avg_explicit() noexcept;

/// v1.6 T06: Strict case-insensitive boolean env parser for `ARCJET_PREFILL_I8_GROUP`
/// (default ON = true: enables per-group INT8 activation quantization + exact FP32 group-sum
/// zero-point correction so asymmetric `W4_XE(has_zp=1)` executes on native INT8 `dpas.8x8x32`).
bool prefill_i8_group_enabled() noexcept;

/// v2.0 S1: Strict case-insensitive boolean env parser / kill switch for `ARCJET_PREFILL_MOE_OPT`
/// (default ON = true): enables symmetric-GU + asymmetric-DN kernel split, adaptive BM=16/BM=32
/// tiling for per-group MoE prefill, and wide BD=64 fused HC `w_up` + fused SiLU split.
/// Setting `ARCJET_PREFILL_MOE_OPT=0` restores the legacy unified BM=32 ZP MoE & BD=32 HC path.
bool prefill_moe_opt_enabled() noexcept;

/// v2.0 S1: Pure host routing plan for `moe_swiglu_prefill_i8_in` (tested directly by host unit
/// tests across (sym+sym), (sym+asym), (asym+asym), (asym+sym), adaptive BM=16/32, and kill switch).
struct MoePrefillI8Route {
  bool use_grp_mid = false;        // Mid uses per-group Mid_scale_grp + Mid_sum_grp
  bool gu_use_sym_kernel = false;  // Gate+Up uses fast symmetric K-loop (0 X_scale loads in K-loop)
  uint32_t tile_m = 16u;           // 16 (avg_m_e < min_avg_m_e) or 32 (avg_m_e >= min_avg_m_e)
  uint32_t gu_lsz = 256u;          // 256 (BM=16, 32 SGs) or 512 (BM=32, 64 SGs)
  const char* gu_kernel = nullptr;
  const char* dn_kernel = nullptr;
  bool slm_a = false;       // `xe_gemm_slm_a` pair: scale-word W4_XE(g32), always 32-row tiles
};

/// `ARCJET_PREFILL_MOE_SHARED_A` (default ON): while reading a prompt, use the expert kernel pair that
/// keeps the activations of a tile in SLM (`xe_gemm_slm_a.cl`) where the shapes allow it.
bool prefill_moe_slm_a_enabled() noexcept;

/// `ARCJET_PREFILL_DENSE_SHARED_A` (default ON): during prompt reading, enable dense shared-A
/// SLM kernels (`gemm_w6_i8_slm_a`, direct `gemm_fp16_xe_slm_a`, and per-row shared-A bundling).
bool prefill_dense_slm_a_enabled() noexcept;

/// `ARCJET_PREFILL_HC_XMX` (default ON): while reading a prompt, use the hyper-connection products of
/// `xe_hc_prefill.cl`. Same results as the kernels they replace.
bool prefill_hc_xmx_enabled() noexcept;

/// `ARCJET_PREFILL_PREP_A_128` (default ON): while reading a prompt, run 128-GRF per-row FP32->INT8
/// activation quantisation (`prep_a_f32_to_i8_row[_sum]_128`) with IEEE-exact division and
/// coalesced `A_sum_i32` stores.
bool prefill_prep_a_128_enabled() noexcept;

/// Whether a per-row activation quantisation call takes the 128-GRF prompt kernel.
bool prep_a_128_selected(bool prompt_read, uint32_t M, uint32_t K, uint32_t K_pad) noexcept;

/// Whether the shapes allow them: prompt reading, 32 rows or more, W8(g32) down (K -> N) and up (LR -> D).
bool hc_prefill_xmx_selected(bool prompt_read, uint32_t T, ArcjetDType down, uint32_t down_gs, uint32_t up_gs,
                             uint32_t K_pad, uint32_t N, uint32_t LR, uint32_t D, uint32_t k_segments) noexcept;

/// Shapes and formats the expert pair of `xe_gemm_slm_a.cl` handles.
bool moe_prefill_slm_a_supported(const QuantMatrixView& W_gate_exps,
                                 const QuantMatrixView& W_up_exps,
                                 const QuantMatrixView& W_down_exps,
                                 uint32_t x_group_size,
                                 bool w_down_fwht32) noexcept;

/// Whether a dense W5/W6 product takes `gemm_w6_i8_slm_a`: prompt reading, W6_XE(g32), 32 rows or more,
/// plain overwrite (beta 0), K a multiple of 512 up to 4,096, N a multiple of 16.
bool gemm_w6_slm_a_selected(bool prompt_read, const QuantMatrixView& W, uint32_t gs, uint32_t M,
                            uint32_t K_pad, float beta) noexcept;

/// Whether a dense FP16_XE product (e.g. MoE router) takes 128-GRF `gemm_fp16_xe_slm_a` directly
/// from FP32 activations (skipping `prep_a_f32_to_f16`): prompt reading, FP16_XE, M >= 32,
/// beta == 0, K == K_pad a multiple of 64, N a multiple of 16, and dense shared-A enabled.
bool gemm_fp16_slm_a_selected(bool prompt_read, const QuantMatrixView& W, uint32_t M,
                              uint32_t K_pad, float beta) noexcept;

/// What `moe_prefill_select_i8_route` needs to know to choose the pair of `xe_gemm_slm_a.cl`.
struct MoeSlmAChoice {
  bool prompt_read = false;       // `XeExecContext::prompt_read`
  bool enabled = false;           // `prefill_moe_slm_a_enabled()`
  bool supported = false;         // `moe_prefill_slm_a_supported(...)`
  bool min_avg_explicit = false;  // ARCJET_MOE_XMX_MIN_AVG_ME is set by hand
};

/// Resolve the INT8 grouped-MoE kernel pair and tile height for `moe_swiglu_prefill_i8_in`.
/// Precedence: ARCJET_PREFILL_MOE_OPT=0 always gives the legacy pair. Then the `slm_a` pair, if all of
/// `slm_a` allows it and a hand-set ARCJET_MOE_XMX_MIN_AVG_ME does not ask for 16-row tiles at this T
/// (its default does not count: the pair is faster than 16-row tiles at 512 rows too). Then the rest.
MoePrefillI8Route moe_prefill_select_i8_route(const QuantMatrixView& W_gate_exps,
                                              const QuantMatrixView& W_down_exps,
                                              uint32_t T,
                                              uint32_t top_k,
                                              uint32_t x_group_size,
                                              bool w_down_fwht32,
                                              bool prefill_moe_opt,
                                              uint32_t min_avg_m_e,
                                              uint32_t num_experts = 256u,
                                              MoeSlmAChoice slm_a = {}) noexcept;

/// v1.6 T06: Pure host routing plan for `moe_swiglu_prefill` (tested directly by host unit tests).
struct MoePrefillPlan {
  bool use_w4a16 = false;
  bool use_i8_m32 = false;
  bool use_i8_zp = false;
  uint32_t tile_m = 16u;
  uint32_t avg_m_e = 0u;
};

/// Resolve the grouped-MoE prefill execution plan for `(T, top_k)` and expert matrix views.
MoePrefillPlan moe_prefill_select_plan(const QuantMatrixView& W_gate_exps,
                                       const QuantMatrixView& W_down_exps,
                                       uint32_t T,
                                       uint32_t top_k,
                                       bool w4a16_enabled,
                                       bool i8_group_enabled,
                                       uint32_t min_avg_m_e,
                                       uint32_t num_experts = 256u) noexcept;

/// v1.6 T06: Prepare per-row INT8 activations `A_i8_dev[M, K_pad]` + `A_scale_dev[M]` once so
/// multiple projections sharing the same normalized input bus reuse `A_i8_dev` with zero
/// redundant `prep_a_*` re-quantization. When `use_fwht32 == true`, applies an in-register SG=8
/// orthonormal 32-point Walsh-Hadamard transform (matching `header_flags::kHadamardW4`) before
/// INT8 quantization.
Result<void> prep_a_i8_row(const XeExecContext& exec,
                           const float* A_dev,
                           int8_t* A_i8_dev,
                           float* A_scale_dev,
                           uint32_t M,
                           uint32_t K,
                           uint32_t K_pad,
                           bool use_fwht32 = false);

/// v1.6 T06: Prepare per-group (`group_size = 32` or `128`) INT8 activations
/// `A_i8_dev[M, K_pad]`, per-group scales `A_scale_grp_dev[M, K_pad / group_size]`, and exact
/// FP32 per-group sums `A_sum_grp_dev[M, K_pad / group_size]` (for asymmetric `has_zp = 1`
/// `W4_XE` zero-point correction). Optional block-32 orthonormal FWHT (`use_fwht32 = true`).
/// `A_sum_grp_dev` may be nullptr when zero-point correction is not needed.
Result<void> prep_a_i8_group(const XeExecContext& exec,
                             const float* A_dev,
                             int8_t* A_i8_dev,
                             float* A_scale_grp_dev,
                             float* A_sum_grp_dev,
                             uint32_t M,
                             uint32_t K,
                             uint32_t K_pad,
                             uint32_t group_size,
                             bool use_fwht32 = false);

/// True when `matmul_i8_in` supports `W` for the given `a_group_size` (`0` = per-row,
/// `32` or `128` = per-group; per-group supports symmetric & asymmetric W4_XE and W8_XE/Q8_0_XE).
bool matmul_i8_in_supported(const QuantMatrixView& W, uint32_t a_group_size = 0u) noexcept;

/// Quantized native INT8 XMX (`dpas.8x8x32`) GEMM consuming pre-quantized `A_i8_dev[M, K_pad]`:
///   - `a_group_size == 0`: per-row `A_scale_dev[M]` (W8_XE, Q8_0_XE, sym W4_XE, IQ4_XS_XE)
///   - `a_group_size == 32 | 128`: per-group `A_scale_dev[M, K_pad / a_group_size]` and optional
///     `A_sum_grp_dev[M, K_pad / a_group_size]` (supports BOTH sym & asymmetric `has_zp = 1`
///     `W4_XE` `g32`/`g128` AND `W8_XE`/`Q8_0_XE` `g32`/`g128`).
Result<void> matmul_i8_in(const XeExecContext& exec,
                          const QuantMatrixView& W,
                          const int8_t* A_i8_dev,
                          const float* A_scale_dev,
                          float* C_dev,
                          uint32_t M,
                          uint32_t K_pad,
                          float alpha = 1.0f,
                          float beta = 0.0f,
                          const float* A_sum_grp_dev = nullptr,
                          uint32_t a_group_size = 0u);

/// True when `matmul_shared_a_i8_f32` supports the entire group `Ws[0..count-1]` for the given
/// `(use_fwht32, a_group_size)`. Note: `use_fwht32 == true` requires all projections to be
/// `W4_XE` (only `W4_XE` weights are FWHT-rotated by `repack_xe.cpp`).
bool matmul_shared_a_i8_supported(const QuantMatrixView* Ws,
                                  uint32_t count,
                                  bool use_fwht32 = false,
                                  uint32_t a_group_size = 0u) noexcept;

/// Grouped multi-projection dense GEMM sharing one input activation bus `A_dev[M, K]`:
/// runs `prep_a_i8_*` ONCE into `GemmWorkspace` and launches all `count` (1..6) projections
/// reusing that quantized buffer (eliminating redundant `prep_a_*` across Q/K/V, QKVZ/ba, and
/// Shared Expert gate/up). Intermediate launches force `auto_barrier = true` (§2.3).
Result<void> matmul_shared_a_i8_f32(const XeExecContext& exec,
                                    const float* A_dev,
                                    const QuantMatrixView* Ws,
                                    float* const* C_devs,
                                    uint32_t count,
                                    uint32_t M,
                                    bool use_fwht32 = false,
                                    uint32_t a_group_size = 0u);

/// v1.6 T06: Grouped-MoE SwiGLU prefill consuming pre-quantized INT8 activations
/// `(X_i8_dev, X_scale_dev, optional X_sum_grp_dev)` so Shared Expert and Routed MoE
/// share a single `prep_a_i8_*` activation bus with zero redundant quantization.
/// Supports symmetric & asymmetric (`has_zp = 1`) `W4_XE(g32/g128)` at BM=32 (`chunk >= 896`).
/// Set `w_down_fwht32 = true` when `W_down_exps` was packed with `header_flags::kHadamardW4`
/// so `Mid` undergoes fused block-32 FWHT before `Mid_i8` quantization.
Result<void> moe_swiglu_prefill_i8_in(const XeExecContext& exec,
                                      const QuantMatrixView& W_gate_exps,
                                      const QuantMatrixView& W_up_exps,
                                      const QuantMatrixView& W_down_exps,
                                      const uint32_t* expert_ids_dev,
                                      const float* expert_weights_dev,
                                      uint32_t T,
                                      uint32_t top_k,
                                      const int8_t* X_i8_dev,
                                      const float* X_scale_dev,
                                      const float* X_sum_grp_dev,
                                      uint32_t x_group_size,
                                      float* y_out_dev,
                                      bool w_down_fwht32 = false);

/// v1.8 T04: Grouped-MoE SwiGLU prefill (`M >= 6` verify & prefill) supporting partial active
/// intermediate width `i_active` (`0` = full `W_gate_exps.rows`; `0 < i_active <= W_gate_exps.rows`,
/// e.g. `I_gpu = 320` paired with `CpuMoeWorker`'s `I_cpu = 192`). Works identically on both
/// pre-sliced `320`-wide device tensors and in-place sub-slices of full `512`-wide device tensors.
/// v1.8 T04: Pure host validator for `moe_swiglu_prefill_partial` (checks `i_active`, matching
/// dimensions, `effective_gs == 32` across gate/up/down for symmetric `W4_XE`, or `IQ4_XS_XE`).
bool moe_swiglu_prefill_partial_supported(const QuantMatrixView& W_gate_exps,
                                          const QuantMatrixView& W_up_exps,
                                          const QuantMatrixView& W_down_exps,
                                          uint32_t i_active) noexcept;

Result<void> moe_swiglu_prefill_partial(const XeExecContext& exec,
                                        const QuantMatrixView& W_gate_exps,
                                        const QuantMatrixView& W_up_exps,
                                        const QuantMatrixView& W_down_exps,
                                        const uint32_t* expert_ids_dev,
                                        const float* expert_weights_dev,
                                        uint32_t T,
                                        uint32_t top_k,
                                        const float* x_dev,
                                        float* y_out_dev,
                                        uint32_t i_active = 0u);

}  // namespace arcjet::xe::gemm
