#pragma once

#include <cstdint>
#include <vector>

#include "arcjet/types.h"
#include "arcjet/xe_dispatch.h"

namespace arcjet::xe::gemv {

// ============================================================================
// ARCJet v1.4 Ticket 48 — Decode/Verify GEMV & Progressive HI4/LO4 LM Head API
//
// Kept in a dedicated header (separate from `include/arcjet/xe_dispatch.h`) so
// Wave 1 parallel worktrees have zero merge conflicts.
// ============================================================================

/// Returns true when the v1.4 `W4_XE` `block_read8` + FP16 dot + `x_sum` dense GEMV path is
/// enabled (`ARCJET_W4_OPT_V2=1`, default ON).
bool w4_opt_v2_enabled() noexcept;

/// Returns true when the opt-in `dp4a` `Q8_1`-activation `W4_XE` GEMV path is enabled
/// (`ARCJET_W4_DP4A=0`, default OFF until NAS A/B + `--score` KLD verification).
bool w4_dp4a_enabled() noexcept;

/// Returns true when the opt-in progressive `HI4/LO4` `lm_head` path is enabled
/// (`ARCJET_LM_HEAD_HI4=0`, default OFF until NAS A/B verification).
bool lm_head_hi4_enabled() noexcept;

/// Host-side packed representation of a `W8_XE` matrix split losslessly into two `W4_XE`-layout
/// 4-bit planes (`hi4_p1` = upper signed nibble + 8, `lo4_p1` = lower 4-bit nibble) plus shared
/// FP16 scales (`p2_scales`) and certified per-row Cauchy-Schwarz residual L2 norms (`row_res_l2`).
struct Hi4Lo4PackedHost {
  uint32_t rows = 0u;
  uint32_t cols = 0u;
  uint16_t group_size = 32u;
  std::vector<uint32_t> hi4_p1;
  std::vector<uint32_t> lo4_p1;
  std::vector<uint16_t> p2_scales;
  std::vector<float> row_res_l2;
};

/// Device view for progressive two-stage `HI4/LO4` `lm_head` inference.
struct Hi4Lo4MatrixView {
  const uint32_t* hi4_p1_dev = nullptr;
  const uint32_t* lo4_p1_dev = nullptr;
  const uint16_t* p2_scales_dev = nullptr;
  const float* row_res_l2_dev = nullptr;
  uint32_t rows = 0u;
  uint32_t cols = 0u;
  uint16_t group_size = 32u;
};

/// Losslessly split a packed `W8_XE` (or `Q8_0_XE`) matrix into `HI4/LO4` planes + `row_res_l2`.
/// Reconstruction identity for every `int8_t` weight `q`:
///   `q == 16 * (u_hi - 7.5) + (u_lo - 8)` (100% exact across all `[-128, 127]`).
bool pack_w8_to_hi4_lo4(const uint8_t* w8_xe_data,
                        uint32_t rows,
                        uint32_t cols,
                        uint16_t group_size,
                        Hi4Lo4PackedHost& out);

/// Precompute per-32-element activation block sums `x_sum_g32[ceil(K/32)]` on GPU.
Result<void> precompute_x_sum_g32(const XeExecContext& exec,
                                  const float* x_dev,
                                  float* x_sum_g32_dev,
                                  uint32_t K);

/// Quantize `x[K]` into per-32-element `Q8_1` even/odd-packed int8 words (`[kb32 * 8]`) and
/// FP32 scales (`[kb32]`) for the opt-in `dp4a` `W4_XE` GEMV kernel.
Result<void> quantize_x_q8_1_g32(const XeExecContext& exec,
                                 const float* x_dev,
                                 uint32_t* x_q8_words_dev,
                                 float* x_q8_scale_dev,
                                 uint32_t K);

/// Launch v1.4 `W4_XE` `block_read8` + FP16 dot + precomputed `x_sum` dense GEMV.
Result<void> matvec_w4_v2_f32(const XeExecContext& exec,
                              const QuantMatrixView& W,
                              const float* x_dev,
                              const float* x_sum_g32_dev,
                              float* y_dev,
                              float alpha = 1.0f,
                              float beta = 0.0f);

/// Launch opt-in `dp4a` `Q8_1`-activation `W4_XE` dense GEMV (`!W.has_zero_point`).
Result<void> matvec_w4_dp4a_f32(const XeExecContext& exec,
                                const QuantMatrixView& W,
                                const uint32_t* x_q8_words_dev,
                                const float* x_q8_scale_dev,
                                float* y_dev,
                                float alpha = 1.0f,
                                float beta = 0.0f);

/// Pass 1 of progressive `HI4/LO4` `lm_head`: streams upper 4-bit plane + scales + `row_res_l2`,
/// writing approximate logit `z_hi`, exact lower bound `z_lb = z_hi - r_l2 * x_norm`, and exact
/// upper bound `z_ub = z_hi + r_l2 * x_norm`.
Result<void> lm_head_hi4_bound(const XeExecContext& exec,
                               const Hi4Lo4MatrixView& W,
                               const float* x_dev,
                               float x_norm,
                               float* z_hi_dev,
                               float* z_lb_dev,
                               float* z_ub_dev);

/// GPU 2-stage reduction computing `z_cutoff_out_dev[0] = max_v z_lb_dev[v]` for exact top-1
/// progressive `HI4/LO4` pruning (`part_max_dev` holds at least 128 floats).
Result<void> lm_head_hi4_max_lb(const XeExecContext& exec,
                                const float* z_lb_dev,
                                uint32_t V,
                                float* part_max_dev,
                                float* z_cutoff_out_dev);

/// Pass 2 of progressive `HI4/LO4` `lm_head`: streams lower 4-bit plane ONLY for surviving rows
/// where `z_ub[v] >= z_cutoff` (skipping pruned 8-row subgroups completely), writing 100% exact
/// `W8_XE` logits for survivors and `-INFINITY` for pruned rows.
Result<void> lm_head_lo4_refine(const XeExecContext& exec,
                                const Hi4Lo4MatrixView& W,
                                const float* x_dev,
                                const float* z_hi_dev,
                                const float* z_ub_dev,
                                float z_cutoff,
                                float* logits_out_dev);

}  // namespace arcjet::xe::gemv
