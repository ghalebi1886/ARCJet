#pragma once

#include <cstdint>

#include "arcjet/types.h"
#include "arcjet/xe_dispatch.h"

namespace arcjet::xe::dflash2 {

/// Storage dtype for selector predecessor/successor codebooks on device.
enum class CodebookDType : uint32_t {
  kFP32 = 0u,
  kFP16 = 1u,
  kBF16 = 2u,
  kW4G32 = 3u,  // Row-major: Plane 1 [V, ceil(R/32)*4] u32 nibbles; Plane 2 [V, ceil(R/32)] fp16
  kW8XE = 4u,   // T01 .arcjet-dflash2: W8_XE g32 XE_VNNI4 8-row tile (matches repack_xe.cpp)
  kW4XE = 5u,   // T01 .arcjet-dflash2: W4_XE g32 XE_SG8_NIBBLE 8-row tile (matches repack_xe.cpp)
};

inline constexpr uint32_t kMaxTopKGroups = 64u;
inline constexpr uint32_t kMaxSelectorTopK = 16u;
inline constexpr uint32_t kMaxHeadDim = 128u;
inline constexpr uint32_t kMaxHeadsPerKv = 8u;

/// Preload AOT `dflash2_ops` kernels into `exec.modules`.
Result<void> init(const XeExecContext& exec);

/// Pure launch-geometry helpers (shared by GPU dispatch and host tests).
uint32_t choose_rmsnorm_local_x(uint32_t dim) noexcept;
uint32_t choose_topk_groups(uint32_t vocab_size) noexcept;
uint32_t choose_gemm_split_k(ArcjetDType dtype,
                             uint32_t M,
                             uint32_t N,
                             uint32_t K_pad,
                             uint32_t max_splitk_floats) noexcept;
uint32_t gemm_k_pad(ArcjetDType dtype, uint32_t K, uint16_t group_size) noexcept;

/// 1. 5-tap concatenation: [rows, H] x 5 -> [rows, 5 * H] FP32.
Result<void> concat_taps_f32(const XeExecContext& exec,
                             const float* const taps[5],
                             float* out_dev,
                             uint32_t rows,
                             uint32_t hidden_size);

/// 1b. Async block embedding gather: [anchor_token, mask_token x (B-1)] -> out_hidden[B, H].
///     Eliminates serial host copy_device stalls when assembling block inputs.
Result<void> gather_block_embed_f32(const XeExecContext& exec,
                                    const float* embed_table_dev,
                                    float* out_hidden_dev,
                                    uint32_t anchor_token,
                                    uint32_t mask_token,
                                    uint32_t block_rows,
                                    uint32_t hidden_size);

/// 1c. Append an asynchronous memory copy (H2D / D2H / D2D) onto `exec.cmd_list` (or memcpy
///     in host-emulation mode), honoring `exec.auto_barrier` so a full block draft executes
///     in ONE single Level Zero command-list submission.
Result<void> append_copy(const XeExecContext& exec,
                         void* dst,
                         const void* src,
                         size_t bytes);

/// 2. Convert FP32 A[M, K] -> zero-padded packed FP16 A_f16[M, K_pad / 2] (uint32 pairs).
Result<void> prep_a_f32_to_f16(const XeExecContext& exec,
                               const float* A_dev,
                               uint32_t* A_f16_dev,
                               uint32_t M,
                               uint32_t K,
                               uint32_t K_pad);

/// 3a. Quantized/FP32 block GEMM accepting pre-converted FP16 activations `A_f16_dev`
///     (or FP32 `A_dev` when `W.dtype == FP32`). Supports W4_XE, W8_XE, Q8_0_XE, FP16_XE, FP32.
Result<void> gemm_f16_in(const XeExecContext& exec,
                         const QuantMatrixView& W,
                         const float* A_f32_dev,
                         const uint32_t* A_f16_dev,
                         uint32_t K_pad_ready,
                         float* C_dev,
                         uint32_t M,
                         float* splitk_partial_dev,
                         uint32_t max_splitk_floats);

/// 3b. Convenience block GEMM: prepares `A_f16_scratch_dev` when needed and runs `gemm_f16_in`.
Result<void> gemm_f32(const XeExecContext& exec,
                      const QuantMatrixView& W,
                      const float* A_dev,
                      float* C_dev,
                      uint32_t M,
                      uint32_t* a_f16_scratch_dev,
                      float* splitk_partial_dev,
                      uint32_t max_splitk_floats);

/// 3c. Fused SwiGLU MLP gate+up projection:
///     out[M, FF] = SiLU(A @ W_gate^T) * (A @ W_up^T).
///     Uses single-launch fused `dflash2_gemm_swiglu_w4_xe_xmx` when both weights are matching
///     `W4_XE`, otherwise dispatches `gemm_f16_in` + `swiglu_mul_f32`.
Result<void> gemm_swiglu_f32(const XeExecContext& exec,
                             const QuantMatrixView& W_gate,
                             const QuantMatrixView& W_up,
                             const float* A_f32_dev,
                             uint32_t* a_f16_scratch_dev,
                             bool a_f16_ready,
                             uint32_t K_pad_ready,
                             float* gate_scratch_dev,
                             float* up_scratch_dev,
                             float* splitk_partial_dev,
                             uint32_t max_splitk_floats,
                             float* out_dev,
                             uint32_t M);

/// 3d. Elementwise SwiGLU: out[i] = SiLU(gate[i]) * up[i].
Result<void> swiglu_mul_f32(const XeExecContext& exec,
                            const float* gate_dev,
                            const float* up_dev,
                            float* out_dev,
                            uint32_t count);

/// 4. SG=8 RMSNorm: out[r, d] = x[r, d] * rsqrt(mean(x[r,:]^2) + eps) * weight[d].
Result<void> rmsnorm_f32(const XeExecContext& exec,
                         const float* x_dev,
                         const float* weight_dev,
                         float* out_dev,
                         uint32_t rows,
                         uint32_t dim,
                         float eps);

/// 5a. Fused per-head RMSNorm + NeoX half-split RoPE (in_dev/out_dev: [rows, num_heads*head_dim]).
///     When `positions_dev == nullptr`, positions are contiguous `base_position + r`.
Result<void> qk_norm_rope_neox_f32(const XeExecContext& exec,
                                   const float* in_dev,
                                   const float* norm_w_dev,
                                   const float* inv_freq_dev,
                                   const uint32_t* positions_dev,
                                   float* out_dev,
                                   uint32_t rows,
                                   uint32_t num_heads,
                                   uint32_t head_dim,
                                   uint32_t base_position,
                                   float eps);

/// 5b. Fused context K (k_norm + NeoX RoPE -> FP16) + V (-> FP16) ring append + optional ring_pos.
Result<void> kv_ring_append_f16(const XeExecContext& exec,
                                const float* k_raw_dev,
                                const float* v_raw_dev,
                                const float* k_norm_w_dev,
                                const float* inv_freq_dev,
                                const uint32_t* positions_dev,
                                uint16_t* k_ring_dev,
                                uint16_t* v_ring_dev,
                                uint32_t* ring_pos_dev,
                                uint32_t rows,
                                uint32_t num_kv_heads,
                                uint32_t head_dim,
                                uint32_t ring_next,
                                uint32_t ring_capacity,
                                uint32_t base_position,
                                bool write_ring_pos,
                                float eps);

/// 6. Dynamic 2-tap grouped block-local causal conv (side 0 = prepare, side 1 = finish).
///    If `residual_dev != nullptr`, fuses `out = residual + conv(x)`.
Result<void> grouped_conv_f32(const XeExecContext& exec,
                              const float* x_dev,
                              const float* base_kernel_dev,
                              const float* deltas_dev,
                              const float* residual_dev,
                              float* out_dev,
                              uint32_t rows,
                              uint32_t hidden_size,
                              uint32_t conv_kernel,
                              uint32_t group_size,
                              uint32_t side);

/// 7. Fused non-causal block GQA over active sliding-window context KV ring + all B block rows.
Result<void> block_gqa_f32(const XeExecContext& exec,
                           const float* q_rope_dev,
                           const uint16_t* k_ring_dev,
                           const uint16_t* v_ring_dev,
                           const uint32_t* ring_pos_dev,
                           const float* k_blk_rope_dev,
                           const float* v_blk_dev,
                           float* attn_out_dev,
                           uint32_t block_rows,
                           uint32_t num_q_heads,
                           uint32_t num_kv_heads,
                           uint32_t head_dim,
                           uint32_t anchor_position,
                           uint32_t sliding_window,
                           uint32_t ring_start,
                           uint32_t ring_rows,
                           uint32_t ring_capacity);

/// 8. Two-stage exact multi-WG top-k candidate extraction (top_k <= 16, NaN-safe, lower-ID ties).
///    `vocab_id_map_dev` may be nullptr (identity token IDs) or [vocab_size] for pruned heads.
Result<void> topk_candidates_f32(const XeExecContext& exec,
                                 const float* logits_dev,
                                 const uint32_t* vocab_id_map_dev,
                                 uint32_t* part_ids_scratch_dev,
                                 float* part_vals_scratch_dev,
                                 uint32_t* out_ids_dev,
                                 float* out_vals_dev,
                                 uint32_t num_rows,
                                 uint32_t vocab_size,
                                 uint32_t top_k);

/// 9. Single-launch GPU rank-256 codebook selector greedy & unbiased sampled walk.
///    `out_probs_dev` is required when `compute_probs == true` (may be nullptr in greedy mode;
///    when non-null in greedy mode, writes degenerate 1.0 at the argmax candidate and 0.0 elsewhere).
Result<void> selector_walk_f32(const XeExecContext& exec,
                               const float* hidden_proj_dev,
                               const uint32_t* cand_ids_dev,
                               const float* cand_logits_dev,
                               const void* pred_codebook_dev,
                               const void* succ_codebook_dev,
                               uint32_t* out_tokens_dev,
                               float* out_probs_dev,
                               uint32_t anchor_token,
                               uint32_t num_proposals,
                               uint32_t top_k,
                               uint32_t vocab_size,
                               uint32_t rank,
                               CodebookDType cb_dtype,
                               bool compute_probs,
                               float temperature,
                               uint32_t sample_seed = 0u);

// ============================================================================
// Test-only host kernel-emulation hook (used ONLY when exec.ctx == nullptr).
// Allows C++ host tests to bind the verbatim compiled `dflash2_ops.cl` kernels.
// ============================================================================
struct HostExecutor {
  void (*concat_taps_f32)(const float* t0, const float* t1, const float* t2, const float* t3,
                          const float* t4, float* out, uint32_t rows, uint32_t hidden_size) = nullptr;
  void (*gather_block_embed_f32)(const float* embed_table, float* out_hidden, uint32_t anchor_token,
                                 uint32_t mask_token, uint32_t block_rows,
                                 uint32_t hidden_size) = nullptr;
  void (*prep_a_f32_to_f16)(const float* A, uint32_t* A_f16, uint32_t M, uint32_t K,
                            uint32_t K_pad) = nullptr;
  void (*gemm_w4_xe_xmx)(const uint8_t* W, const uint32_t* A_f16, float* Out, uint32_t M,
                         uint32_t N, uint32_t K_pad, uint32_t gs, uint32_t has_zp,
                         uint32_t split_k) = nullptr;
  void (*gemm_w8_xe_xmx)(const uint8_t* W, const uint32_t* A_f16, float* Out, uint32_t M,
                         uint32_t N, uint32_t K_pad, uint32_t gs, uint32_t split_k) = nullptr;
  void (*gemm_fp16_xe_xmx)(const uint32_t* B_vnni2, const uint32_t* A_f16, float* Out, uint32_t M,
                           uint32_t N, uint32_t K_pad, uint32_t split_k) = nullptr;
  void (*gemm_swiglu_w4_xe_xmx)(const uint8_t* W_gate, const uint8_t* W_up, const uint32_t* A_f16,
                                float* Out, uint32_t M, uint32_t N, uint32_t K_pad, uint32_t gs,
                                uint32_t has_zp) = nullptr;
  void (*gemm_fp32)(const float* W, const float* A, float* C, uint32_t M, uint32_t N,
                    uint32_t K) = nullptr;
  void (*splitk_reduce)(const float* Partial, float* C, uint32_t count,
                        uint32_t split_k) = nullptr;
  void (*swiglu_mul_f32)(const float* gate, const float* up, float* out, uint32_t count) = nullptr;
  void (*rmsnorm_f32)(const float* x, const float* weight, float* out, uint32_t rows, uint32_t dim,
                      float eps, uint32_t local_x) = nullptr;
  void (*qk_norm_rope_neox_f32)(const float* in_qk, const float* norm_w, const float* inv_freq,
                                const uint32_t* positions, float* out_qk, uint32_t rows,
                                uint32_t num_heads, uint32_t head_dim, uint32_t base_position,
                                uint32_t use_positions_buf, float eps) = nullptr;
  void (*kv_ring_append_f16)(const float* k_raw, const float* v_raw, const float* k_norm_w,
                             const float* inv_freq, const uint32_t* positions, uint16_t* k_ring,
                             uint16_t* v_ring, uint32_t* ring_pos, uint32_t rows,
                             uint32_t num_kv_heads, uint32_t head_dim, uint32_t ring_next,
                             uint32_t ring_capacity, uint32_t base_position,
                             uint32_t use_positions_buf, uint32_t write_ring_pos,
                             float eps) = nullptr;
  void (*grouped_conv_f32)(const float* x, const float* base_kernel, const float* deltas,
                           const float* residual, float* out, uint32_t rows, uint32_t hidden_size,
                           uint32_t conv_kernel, uint32_t group_size, uint32_t side,
                           uint32_t add_residual) = nullptr;
  void (*block_gqa_f32)(const float* q_rope, const uint16_t* k_ring, const uint16_t* v_ring,
                        const uint32_t* ring_pos, const float* k_blk_rope, const float* v_blk,
                        float* attn_out, uint32_t block_rows, uint32_t num_q_heads,
                        uint32_t num_kv_heads, uint32_t head_dim, uint32_t anchor_position,
                        uint32_t sliding_window, uint32_t ring_start, uint32_t ring_rows,
                        uint32_t ring_capacity) = nullptr;
  void (*topk_stage1_f32)(const float* logits, const uint32_t* vocab_id_map, uint32_t* part_ids,
                          float* part_vals, uint32_t num_rows, uint32_t vocab_size, uint32_t top_k,
                          uint32_t num_groups, uint32_t use_id_map) = nullptr;
  void (*topk_stage2_f32)(const uint32_t* part_ids, const float* part_vals, uint32_t* out_ids,
                          float* out_vals, uint32_t num_rows, uint32_t num_groups,
                          uint32_t top_k) = nullptr;
  void (*selector_walk_f32)(const float* hidden_proj, const uint32_t* cand_ids,
                            const float* cand_logits, const uint8_t* pred_cb,
                            const uint8_t* succ_cb, uint32_t* out_tokens, float* out_probs,
                            uint32_t anchor_token, uint32_t num_proposals, uint32_t top_k,
                            uint32_t vocab_size, uint32_t rank, uint32_t cb_dtype,
                            uint32_t compute_probs, float temperature,
                            uint32_t sample_seed) = nullptr;
};

void set_host_executor(const HostExecutor* executor) noexcept;
const HostExecutor* get_host_executor() noexcept;

}  // namespace arcjet::xe::dflash2
