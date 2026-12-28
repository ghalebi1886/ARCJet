#pragma once

#include <cstddef>
#include <cstdint>

#include "arcjet/rotation.h"
#include "arcjet/router_tail_policy.h"
#include "arcjet/types.h"

namespace arcjet::runtime {
class ZeContext;
class ZeModuleCache;
}  // namespace arcjet::runtime

namespace arcjet::xe {

/// Non-virtual execution handle passed to all static Xe kernel dispatchers.
/// `cmd_list` is an opaque Level Zero regular command list handle (`ze_command_list_handle_t`).
struct XeExecContext {
  runtime::ZeContext* ctx = nullptr;
  runtime::ZeModuleCache* modules = nullptr;
  void* cmd_list = nullptr;
  bool auto_barrier = true;
  /// The list reads a prompt. Off for everything that writes text (drafting, checking drafts, decoding),
  /// whatever its row count: kernels that round differently from the decode path are chosen only when set.
  bool prompt_read = false;
};

/// Optional mutable scalar argument patcher passed to Xe kernel dispatchers so pre-recorded
/// Level Zero mutable command lists can update per-step scalar arguments (e.g. `pos0`,
/// `conv_pos`, `first_pool`, `num_new_pools`) without re-recording the command list.
struct XeMutableU32Patcher {
  void* user = nullptr;
  Result<uint64_t> (*next_cmd_id)(void* user) = nullptr;
  Result<void> (*register_u32)(void* user,
                               uint64_t cmd_id,
                               uint32_t arg_index,
                               const uint32_t* value_ptr) = nullptr;
  const uint32_t* value_ptr = nullptr;

  bool active() const noexcept {
    return user != nullptr && next_cmd_id != nullptr && register_u32 != nullptr &&
           value_ptr != nullptr;
  }
};

/// Lightweight descriptor for a quantized 2D (or 3D expert-stacked) weight matrix in `USM_Device`.
struct QuantMatrixView {
  const void* data = nullptr;
  ArcjetDType dtype = ArcjetDType::FP32;
  uint32_t rows = 0;                // logical N (output dimension)
  uint32_t cols = 0;                // logical K (input dimension)
  uint16_t group_size = 32;         // 32 or 128 for W8_XE/W4_XE; 256 for K-quants
  bool has_zero_point = false;      // W4_XE optional Plane 3 zero-point (or W5_XE/W6_XE ZP)
  uint64_t expert_stride_bytes = 0; // byte stride between experts for 3D MoE tensors
  TensorRotationMeta rotation{};    // per-tensor FWHT metadata from ArcjetTensorDesc::reserved
  bool scale_word_zp = false;       // W4_XE 0-extra-byte Plane-2 16-bit scale-word ZP (`4.50 bpw`)
};

/// Unified zero-point mode passed to OpenCL kernels (`has_zp` uint arg):
///   0u = symmetric, 1u = Plane-3 FP16 bias (`W4_XE`) / native `W5_XE`/`W6_XE` ZP,
///   2u = 0-extra-byte Plane-2 16-bit scale-word ZP on `W4_XE` (`0` Plane-3 bytes!).
constexpr uint32_t quant_w4_zp_mode(const QuantMatrixView& v) noexcept {
  return (v.dtype == ArcjetDType::W4_XE && v.scale_word_zp) ? 2u : (v.has_zero_point ? 1u : 0u);
}

constexpr bool quant_w4_any_zp(const QuantMatrixView& v) noexcept {
  return v.has_zero_point || (v.dtype == ArcjetDType::W4_XE && v.scale_word_zp);
}

// ============================================================================
// 1. Decode GEMV & Embedding Lookup Seam (src/kernels/xe/gemv/ — owned by T07)
// ============================================================================
namespace gemv {

/// Preload AOT GEMV kernels into `exec.modules`.
Result<void> init(const XeExecContext& exec);

/// Quantized GEMV: y[N] = alpha * (dequant(W[N, K]) @ x[K]) + beta * y[N].
/// Supports FP32, FP16_XE, W8_XE, Q8_0_XE, W4_XE, IQ4_XS_XE, Q4_K_XE, Q5_K_XE, Q6_K_XE.
Result<void> matvec_f32(const XeExecContext& exec,
                        const QuantMatrixView& W,
                        const float* x_dev,
                        float* y_dev,
                        float alpha = 1.0f,
                        float beta = 0.0f);

/// Tall-matrix GEMV for W4_XE (each SG=8 thread computes 4 row-blocks sharing x loads; zero SLM).
/// Intended for very tall, bandwidth-bound matrices such as a draft-only lm_head. Falls back to
/// `matvec_f32` for other dtypes or when `K` is not a multiple of the group size.
Result<void> matvec_f32_tall(const XeExecContext& exec,
                             const QuantMatrixView& W,
                             const float* x_dev,
                             float* y_dev,
                             float alpha = 1.0f,
                             float beta = 0.0f);

/// Expert-indexed quantized GEMV reading expert `expert_ids_dev[slot_idx]` from `W_exps`.
Result<void> moe_expert_matvec_f32(const XeExecContext& exec,
                                   const QuantMatrixView& W_exps,
                                   const uint32_t* expert_ids_dev,
                                   uint32_t slot_idx,
                                   const float* x_dev,
                                   float* y_dev,
                                   float alpha = 1.0f,
                                   float beta = 0.0f);

/// Single-token MoE SwiGLU decode over `top_k` active experts:
/// y_out[D] = sum_{i=0..top_k-1} weight[i] * W_down[e_i] @ (silu(W_gate[e_i] @ x) * (W_up[e_i] @ x)).
Result<void> moe_swiglu_decode(const XeExecContext& exec,
                               const QuantMatrixView& W_gate_exps,
                               const QuantMatrixView& W_up_exps,
                               const QuantMatrixView& W_down_exps,
                               const uint32_t* expert_ids_dev,
                               const float* expert_weights_dev,
                               uint32_t top_k,
                               const float* x_dev,
                               float* gate_scratch_dev,
                               float* up_scratch_dev,
                               float* exp_out_scratch_dev,
                               float* y_out_dev);

/// Opt-in switch for decode MoE shared/router fusion (`ARCJET_DECODE_MOE_FUSION`,
/// default disabled after the NAS gate; `1/true/on` enables, `0/false/off` keeps legacy).
bool decode_moe_fusion_enabled() noexcept;

/// True when the fused dense shared-expert W4_XE gate+up+SwiGLU single-launch path is
/// eligible: fusion enabled, W4_XE v2 kernels enabled, both matrices dense W4_XE with
/// identical shape/format, and intra-WG k_par > 1 (same gate as `choose_sg8_intrawg_plan`).
bool dense_gate_up_swiglu_supported(const QuantMatrixView& W_gate,
                                    const QuantMatrixView& W_up) noexcept;

/// Fused dense W4_XE gate+up+SwiGLU GEMV: act_out[N] = silu(W_gate @ x) * (W_up @ x).
/// Single launch; bit-identical to `matvec_f32(W_gate)` + `matvec_f32(W_up)` followed by
/// `xe::seq::swiglu_mul` (silu_f(g)*u). Returns UNSUPPORTED when
/// `dense_gate_up_swiglu_supported(W_gate, W_up)` is false.
Result<void> dense_gate_up_swiglu_f32(const XeExecContext& exec,
                                      const QuantMatrixView& W_gate,
                                      const QuantMatrixView& W_up,
                                      const float* x_dev,
                                      float* act_out_dev);

/// Token embedding row gather & dequantization: out[t, :] = dequant(tok_embd[token_ids[t], :]).
Result<void> embed_lookup_f32(const XeExecContext& exec,
                              const QuantMatrixView& tok_embd,
                              const uint32_t* token_ids_dev,
                              uint32_t T,
                              float* out_dev);

}  // namespace gemv

// ============================================================================
// 2. Prefill GEMM Seam (src/kernels/xe/gemm/ — owned by T08)
// ============================================================================
namespace gemm {

/// Preload AOT GEMM kernels into `exec.modules`.
Result<void> init(const XeExecContext& exec);

/// Quantized GEMM: C[M, N] = alpha * (A[M, K] @ dequant(W[N, K])^T) + beta * C[M, N].
/// Supports all 9 matrix dtypes (FP32 through Q6_K_XE).
Result<void> matmul_f32(const XeExecContext& exec,
                        const QuantMatrixView& W,
                        const float* A_dev,
                        float* C_dev,
                        uint32_t M,
                        float alpha = 1.0f,
                        float beta = 0.0f);

/// Batched MoE SwiGLU prefill over `T` tokens and `top_k` active experts per token.
Result<void> moe_swiglu_prefill(const XeExecContext& exec,
                                const QuantMatrixView& W_gate_exps,
                                const QuantMatrixView& W_up_exps,
                                const QuantMatrixView& W_down_exps,
                                const uint32_t* expert_ids_dev,
                                const float* expert_weights_dev,
                                uint32_t T,
                                uint32_t top_k,
                                const float* x_dev,
                                float* gate_scratch_dev,
                                float* up_scratch_dev,
                                float* exp_out_scratch_dev,
                                float* y_out_dev);

/// T39: Strict case-insensitive boolean env parser for `ARCJET_T39_MOE_PERSIST` (default OFF = false;
/// NAS Gate 1 Arc 140T A/B proved flat-tile fused SwiGLU->i8 runs 1.60x faster at 4.43 vs 2.77 TOPS).
bool t39_moe_persist_enabled() noexcept;

/// Strict case-insensitive boolean env parser for `ARCJET_PREFILL_W4A16` (v1.5 default OFF = false = native INT8-XMX prefill; =1 opts into W4A16 swizzled XMX).
bool prefill_w4a16_enabled() noexcept;

/// v1.4 T49: Strict case-insensitive boolean env parser for `ARCJET_SMALL_M_SPLITK` (default ON = true).
bool small_m_splitk_enabled() noexcept;

/// v1.4 T49: Convert FP32 activations `A_dev[M, K]` to zero-padded FP16 `A_f16_dev[M, K_pad]`
/// once so callers can share `A_f16_dev` across multiple projections (QSA, DeltaNet, Shared Expert).
Result<void> prep_a_f16(const XeExecContext& exec,
                        const float* A_dev,
                        uint16_t* A_f16_dev,
                        uint32_t M,
                        uint32_t K,
                        uint32_t K_pad);

/// v1.4 T49: Quantized GEMM accepting pre-converted FP16 activations `A_f16_dev[M, K_pad]`:
/// `C[M, N] = alpha * (A_f16[M, K_pad] @ dequant(W[N, K])^T) + beta * C[M, N]`.
/// Supports W4_XE (g32/g128, sym & zp), W8_XE / Q8_0_XE (g32/g128), and FP16_XE.
Result<void> matmul_f16_in(const XeExecContext& exec,
                           const QuantMatrixView& W,
                           const uint16_t* A_f16_dev,
                           float* C_dev,
                           uint32_t M,
                           uint32_t K_pad,
                           float alpha = 1.0f,
                           float beta = 0.0f);

}  // namespace gemm

// ============================================================================
// 2b. Fused Hyper-Connection prefill chain (Ticket 20)
//     (src/kernels/xe/gemm/xe_gemm_dispatch.cpp — shares the GEMM workspace)
// ============================================================================
namespace hc {

/// One Hyper-Connection prefill transition:
///   [optional combine] + grouped RMSNorm + INT8 encode
///   -> down GEMM (fixed Split-K) -> SiLU / inject split
///   -> up GEMM -> sigmoid gate + stream mix.
///
/// DEFAULT path: bit-exact with the unfused chain (hc_combine + grouped_rms_norm +
/// prep_a_f32_to_i8_row + matmul_f32 + hc_down_silu_split + matmul_f32 +
/// hc_mix_collapse): the same kernels run in the same order with the same
/// fixed Split-K = 4. Only the combine and the norm share one launch, inside
/// one module (same AOT math flags). Gate: xe_gemm.gpu_correctness
/// `xe_gemm_hc_prefill_chain_default_path_is_bit_exact` (NAS).
/// The env flags ARCJET_T20_FUSE_ENCODE (default ON since deploy #5; =0 off) /
/// ARCJET_T20_FUSE_SILU (default off) merge arithmetic across the
/// -cl-fast-relaxed-math module boundary. ENCODE measured 0 mismatches on the NAS
/// (not provable on a CPU host); SILU changes bytes. The same test prints both counts.
/// Only supported when `plan_hc_prefill(...).fused` is true; callers must check.
struct HcPrefillArgs {
  const QuantMatrixView* w_down_inject = nullptr;  ///< [hc_lowrank + hc_count, hc_count * hidden]
  const QuantMatrixView* w_up = nullptr;           ///< [hc_count * hidden, hc_lowrank]
  const float* w_norm_dev = nullptr;               ///< [hc_count, hidden]
  float* res_hc_dev = nullptr;                     ///< [T, hc_count, hidden], in/out
  const float* y_sub_dev = nullptr;                ///< [T, hidden]; nullptr skips the combine
  const float* inject_in_dev = nullptr;            ///< [T, hc_count]; nullptr skips the combine
  float* x_norm_dev = nullptr;                     ///< [T, hc_count, hidden], out
  float* down_inject_scratch_dev = nullptr;         ///< [T, hc_lowrank + hc_count], scratch
  float* lo_dev = nullptr;                         ///< [T, hc_lowrank], out
  float* inject_out_dev = nullptr;                 ///< [T, hc_count], out; nullptr skips inject
  float* gate_dev = nullptr;                       ///< [T, hc_count, hidden], scratch; nullable when ARCJET_T39_HC_FUSE_UP=1
  float* mixed_dev = nullptr;                      ///< [T, hidden], out
  uint32_t T = 0;
  uint32_t hc_count = 0;
  uint32_t hidden_size = 0;
  uint32_t hc_lowrank = 0;
  float eps = 1e-6f;
  /// When true and `hc_prefill_xmx` runs, `x_norm_dev` writes may be skipped (recomputed from res + rms_inv).
  /// Leave false whenever a caller reads `x_norm_dev` afterwards (e.g. `--dump-acts` / parity dumps).
  bool elide_x_norm = false;
};

Result<void> prefill_mix(const XeExecContext& exec, const HcPrefillArgs& args);

/// T39: Strict case-insensitive boolean env parser for `ARCJET_T39_HC_FUSE_UP` (default ON = true).
bool t39_hc_fuse_up_enabled() noexcept;

}  // namespace hc

// ============================================================================
// 3. Sequence, Attention, DeltaNet, HC, Engram & Router Seam
//    (src/kernels/xe/seq/ — owned by T09)
// ============================================================================
namespace seq {

/// Preload AOT sequence/attention/elementwise kernels into `exec.modules`.
Result<void> init(const XeExecContext& exec);

/// Batched FP32 RMSNorm: `num_rows` vectors of length `dim`. `w_dev` may be nullptr.
Result<void> rms_norm(const XeExecContext& exec,
                      const float* x_dev,
                      const float* w_dev,
                      float* out_dev,
                      uint32_t num_rows,
                      uint32_t dim,
                      float eps = 1e-6f);

/// Batched grouped RMSNorm over `[T, num_groups, group_dim]` with `w_dev[num_groups, group_dim]`.
Result<void> grouped_rms_norm(const XeExecContext& exec,
                              const float* x_dev,
                              const float* w_dev,
                              float* out_dev,
                              uint32_t T,
                              uint32_t num_groups,
                              uint32_t group_dim,
                              float eps = 1e-6f);

/// Replicate `tok_embd_dev[T, hidden_size]` into `res_hc_dev[T, hc_count, hidden_size]`.
Result<void> hc_init(const XeExecContext& exec,
                     const float* tok_embd_dev,
                     float* res_hc_dev,
                     uint32_t T,
                     uint32_t hc_count,
                     uint32_t hidden_size);

/// Compute `lo[t, r] = silu(down_inject[t, r] / hc_count)` and optionally
/// `inject[t, s] = down_inject[t, hc_lowrank + s] / hc_count` when `inject_out_dev != nullptr`.
Result<void> hc_down_silu_split(const XeExecContext& exec,
                                const float* down_inject_dev,
                                float* lo_out_dev,
                                float* inject_out_dev,
                                uint32_t T,
                                uint32_t hc_lowrank,
                                uint32_t hc_count,
                                uint32_t src_stride);

/// Collapse 4 streams: `mixed[t, d] = (1/hc_count) * sum_s x_norm[t, s, d] * sigmoid(gate[t, s, d])`.
Result<void> hc_mix_collapse(const XeExecContext& exec,
                             const float* x_norm_dev,
                             const float* gate_dev,
                             float* mixed_out_dev,
                             uint32_t T,
                             uint32_t hc_count,
                             uint32_t hidden_size);

/// Post-combine: `res_hc[t, s, d] += y[t, d] * (2.0 * sigmoid(inject[t, s]))`.
Result<void> hc_combine(const XeExecContext& exec,
                        float* res_hc_dev,
                        const float* y_dev,
                        const float* inject_dev,
                        uint32_t T,
                        uint32_t hc_count,
                        uint32_t hidden_size);

/// Engram (PLE) gating + grouped RMSNorm + depthwise causal dilated conv1d (`dilation=3`)
/// + SiLU + residual add into `res_hc_dev[T, hc_count, hidden_size]`.
/// `scratch_dev` needs `4 * T * hc_count * hidden_size` floats (`key_n`, `query_n`, `gated`, `normed`).
/// Optional `debug_gate_dev[T, hc_count]`, `debug_gated_dev[T, flat]`, `debug_conv_out_dev[T, flat]`.
Result<void> engram_gate_and_dilated_conv1d(const XeExecContext& exec,
                                            float* res_hc_dev,
                                            const float* key_dev,
                                            const float* value_dev,
                                            const float* w_norm_key_dev,
                                            const float* w_norm_query_dev,
                                            const float* w_norm_conv_dev,
                                            const float* w_conv_dev,
                                            float* conv_state_dev,
                                            uint32_t conv_pos,
                                            float* scratch_dev,
                                            float* debug_gate_dev,
                                            float* debug_gated_dev,
                                            float* debug_conv_out_dev,
                                            uint32_t T,
                                            uint32_t hc_count,
                                            uint32_t hidden_size,
                                            uint32_t kernel_size = 4,
                                            uint32_t dilation = 3,
                                            float eps = 1e-6f,
                                            const XeMutableU32Patcher* mut_conv_pos = nullptr);

/// Compute Gated DeltaNet `g_d = softplus(alpha + dt_bias) * ssm_a` and `beta = sigmoid(beta_raw)`.
Result<void> deltanet_prep_gates(const XeExecContext& exec,
                                 const float* beta_alpha_dev,
                                 const float* dt_bias_dev,
                                 const float* ssm_a_dev,
                                 float* g_d_out_dev,
                                 float* beta_out_dev,
                                 float* debug_softplus_dev,
                                 uint32_t T,
                                 uint32_t num_v_heads,
                                 uint32_t beta_offset,
                                 uint32_t alpha_offset,
                                 uint32_t src_stride);

/// Depthwise causal conv1d (`dilation=1`, `[oldest..newest]` tap order) + SiLU.
/// `raw_out_dev` (optional) receives pre-SiLU output if non-null.
Result<void> causal_conv1d_silu(const XeExecContext& exec,
                                const float* x_dev,
                                uint32_t x_stride,
                                const float* w_conv_dev,
                                float* raw_out_dev,
                                float* silu_out_dev,
                                float* conv_state_dev,
                                uint32_t conv_pos,
                                uint32_t T,
                                uint32_t channels,
                                uint32_t kernel_size = 4);

/// Split `qkv_conv[T, 2*k_dim + v_dim]` into L2-normalized `q`, `k` and raw `v`.
Result<void> deltanet_split_l2_norm(const XeExecContext& exec,
                                    const float* qkv_conv_dev,
                                    float* q_out_dev,
                                    float* k_out_dev,
                                    float* v_out_dev,
                                    uint32_t T,
                                    uint32_t num_k_heads,
                                    uint32_t head_k_dim,
                                    uint32_t num_v_heads,
                                    uint32_t head_v_dim,
                                    float eps = 1e-6f);

/// Recurrent Gated DeltaNet FP32 state update with cyclic head broadcast `h_k = h_v % num_k_heads`.
/// With `allow_chunkwise` (default) a `T >= 32` call on 128x128 heads switches to the XMX
/// chunkwise (WY) kernel, which is the right choice for prefill but is a numerically different
/// reduction order. Callers that must stay bit-comparable with the token-by-token kernel (the
/// speculative wide-verify graph and its replay rollback, Ticket 25) pass `false`.
Result<void> deltanet_recurrent(const XeExecContext& exec,
                                const float* q_dev,
                                const float* k_dev,
                                const float* v_dev,
                                const float* g_d_dev,
                                const float* beta_dev,
                                float* state_dev,
                                float* out_dev,
                                uint32_t T,
                                uint32_t num_k_heads,
                                uint32_t head_k_dim,
                                uint32_t num_v_heads,
                                uint32_t head_v_dim,
                                bool allow_chunkwise = true);

/// T34: Single-launch batched recurrent Gated DeltaNet (`T = 1` per row across `M` independent
/// sequences with independent `state_devs[0..M-1]` pointers). For `M in 1..4` on float4-eligible
/// shapes (`head_k_dim <= 128`, `head_v_dim % 64 == 0`), launches `M * num_v_heads * (head_v_dim / 64)`
/// work-groups in parallel with 1 launch and bit-identical arithmetic to `M` sequential
/// `deltanet_recurrent(..., T=1)` calls.
Result<void> deltanet_recurrent_batched(const XeExecContext& exec,
                                        const float* q_dev,
                                        const float* k_dev,
                                        const float* v_dev,
                                        const float* g_d_dev,
                                        const float* beta_dev,
                                        float* const* state_devs,
                                        float* out_dev,
                                        uint32_t M,
                                        uint32_t num_k_heads,
                                        uint32_t head_k_dim,
                                        uint32_t num_v_heads,
                                        uint32_t head_v_dim);

/// Ticket 14 + Ticket 45a: maximum number of verify rows/nodes a delta tape holds (`B <= 16`).
inline constexpr uint32_t kDeltaNetTapeMaxRows = 16u;

/// Ticket 45a: Packed 4-byte `uint32_t` scalar topology descriptor for `B <= 16` candidate trees,
/// compatible with `PreRecordedCmdList::register_mutable_u32_arg` (`4 B` per scalar argument).
struct TreeTopologyPacked {
  uint32_t anc_packed[8] = {};  ///< `anc_packed[k] = mask[2*k] | (mask[2*k+1] << 16)`
  uint32_t parent_lo = 0u;      ///< 4-bit parent indices for nodes `0..7` (`0xF` = root / dummy)
  uint32_t parent_hi = 0u;      ///< 4-bit parent indices for nodes `8..15` (`0xF` = root / dummy)
};

/// Ticket 14: out-of-place (ping-pong) variant of `deltanet_recurrent`, optionally recording a
/// delta tape.
///
/// Row 0 reads the pre-verify buffer selected by `swap` and every row writes the OTHER buffer, so
/// the pre-verify state survives the update. `swap == 0` reads `state_a_dev` / writes
/// `state_b_dev`; `swap == 1` reads `state_b_dev` / writes `state_a_dev`. The arithmetic per row is
/// the same source expression as `deltanet_recurrent`; the written state is intended to be
/// bit-identical to the in-place result (device parity test: `xe_seq_deltanet_pingpong_tape_*`).
///
/// When `tape_delta_dev != nullptr` the kernel also stores, for each of the `T` rows, the `delta`
/// vector `[T][num_v_heads * head_v_dim]` and the `decay` scalar `[T][num_v_heads]` it used, so
/// `deltanet_tape_rewind` can rebuild the state after any prefix of the rows. `tape_rows` is the
/// capacity of those two buffers in rows and must be `>= T` when a tape is requested.
///
/// Returns `UNSUPPORTED` when the shape does not hit the float4 recurrent kernel (the caller then
/// falls back to the snapshot + replay path).
Result<void> deltanet_recurrent_pingpong(const XeExecContext& exec,
                                         const float* q_dev,
                                         const float* k_dev,
                                         const float* v_dev,
                                         const float* g_d_dev,
                                         const float* beta_dev,
                                         float* state_a_dev,
                                         float* state_b_dev,
                                         uint32_t swap,
                                         float* out_dev,
                                         uint32_t T,
                                         uint32_t num_k_heads,
                                         uint32_t head_k_dim,
                                         uint32_t num_v_heads,
                                         uint32_t head_v_dim,
                                         float* tape_delta_dev = nullptr,
                                         float* tape_decay_dev = nullptr,
                                         uint32_t tape_rows = 0u);

/// True when `deltanet_recurrent_pingpong` supports this shape (`T` included).
bool deltanet_recurrent_pingpong_supported(uint32_t T,
                                           uint32_t head_k_dim,
                                           uint32_t head_v_dim) noexcept;

/// Ticket 14: rebuild the DeltaNet state after the first `T` rows of a verify step from the
/// untouched pre-verify buffer and the delta tape (`1 <= T <= kDeltaNetTapeMaxRows`).
///
/// Reads the pre-verify buffer selected by `swap` (`0` -> `state_a_dev`, `1` -> `state_b_dev`),
/// writes the OTHER buffer, applies `S = fma(k_t, delta_t, S * decay_t)` for `t = 0..T-1` in one
/// pass (one read + one write of `S`, no `S^T k` pass, no `q`, no output rows). `k_dev` is the
/// verify step's per-layer saved key copy `[>=T][num_k_heads * head_k_dim]`. Independent layers
/// need no barrier between their launches (no shared scratch is written).
Result<void> deltanet_tape_rewind(const XeExecContext& exec,
                                  const float* k_dev,
                                  const float* tape_delta_dev,
                                  const float* tape_decay_dev,
                                  float* state_a_dev,
                                  float* state_b_dev,
                                  uint32_t swap,
                                  uint32_t T,
                                  uint32_t num_k_heads,
                                  uint32_t head_k_dim,
                                  uint32_t num_v_heads,
                                  uint32_t head_v_dim);

/// True when `deltanet_tape_rewind` (and a tape-recording `deltanet_recurrent_pingpong`) support
/// this shape with `T` rows.
bool deltanet_tape_supported(uint32_t T, uint32_t head_k_dim, uint32_t head_v_dim) noexcept;

/// Ticket 14: rebuild a circular conv1d ring (`[hist_len, channels]`, DeltaNet conv1d or Engram
/// conv1d) after the first `commit_n` rows of a verify step, in ONE dispatch and without
/// arithmetic: slot `(conv_pos + i) % hist_len` takes the last verify row `t < commit_n` with
/// `t == i (mod hist_len)` from `x_dev[t * x_stride + c]` when `i < commit_n`, and the value from
/// `snapshot_dev` (the ring as it was before the verify step) otherwise. This equals the replay
/// path's "restore the whole snapshot, then `conv1d_state_advance` for `commit_n` rows", minus
/// the copy. `conv_pos` is the ring cursor BEFORE the verify step.
Result<void> conv1d_ring_rewind(const XeExecContext& exec,
                                const float* x_dev,
                                uint32_t x_stride,
                                const float* snapshot_dev,
                                float* ring_dev,
                                uint32_t conv_pos,
                                uint32_t hist_len,
                                uint32_t commit_n,
                                uint32_t channels);

/// Ticket 45a: True when `deltanet_tree_wy` and `deltanet_tape_tree_commit` support `(B, head_k_dim, head_v_dim)`.
bool deltanet_tree_wy_supported(uint32_t B, uint32_t head_k_dim, uint32_t head_v_dim) noexcept;

/// Ticket 45a: `TreeWY` snapshot-free read-only Gated DeltaNet tree verification (`1 <= B <= 16`).
/// Streams `S_pre = (swap != 0 && state_b_dev != nullptr) ? state_b_dev : state_a_dev` ONCE
/// read-only, solves the `B x B` ancestor lower-triangular WY system in SLM/GRFs, writes
/// `tape_delta_dev` + `tape_decay_dev`, and emits exact `out_dev[0..B-1]`.
/// Mutable scalar args: `7 = swap`, `16..23 = anc_packed[0..7]`, `24 = parent_lo`, `25 = parent_hi`.
Result<void> deltanet_tree_wy(const XeExecContext& exec,
                              const float* q_dev,
                              const float* k_dev,
                              const float* v_dev,
                              const float* g_d_dev,
                              const float* beta_dev,
                              const float* state_a_dev,
                              const float* state_b_dev,
                              uint32_t swap,
                              float* out_dev,
                              uint32_t B,
                              uint32_t num_k_heads,
                              uint32_t head_k_dim,
                              uint32_t num_v_heads,
                              uint32_t head_v_dim,
                              float* tape_delta_dev,
                              float* tape_decay_dev,
                              const TreeTopologyPacked& topo);

/// Ticket 45a: In-place packed-path DeltaNet tape commit (`1 <= commit_n <= 16`), updating
/// `(swap != 0 && state_b_dev != nullptr) ? state_b_dev : state_a_dev` in-place (`1` read + `1` write).
/// Mutable scalar args: `5 = swap`, `6 = path_lo`, `7 = path_hi`, `8 = commit_n`.
Result<void> deltanet_tape_tree_commit(const XeExecContext& exec,
                                       const float* k_dev,
                                       const float* tape_delta_dev,
                                       const float* tape_decay_dev,
                                       float* state_a_dev,
                                       float* state_b_dev,
                                       uint32_t swap,
                                       uint32_t path_lo,
                                       uint32_t path_hi,
                                       uint32_t commit_n,
                                       uint32_t num_k_heads,
                                       uint32_t head_k_dim,
                                       uint32_t num_v_heads,
                                       uint32_t head_v_dim);

/// Ticket 45a: In-place packed-path circular conv1d ring commit (`DeltaNet hist_len=3`, `Engram hist_len=9`).
/// Mutable scalar args: `3 = conv_pos`, `5 = path_lo`, `6 = path_hi`, `7 = commit_n`.
Result<void> conv1d_ring_tree_commit(const XeExecContext& exec,
                                     const float* x_dev,
                                     uint32_t x_stride,
                                     float* ring_dev,
                                     uint32_t conv_pos,
                                     uint32_t hist_len,
                                     uint32_t path_lo,
                                     uint32_t path_hi,
                                     uint32_t commit_n,
                                     uint32_t channels);

/// Ticket 45a: Tree-parent-walk causal conv1d (`kernel_size == 4`, `dilation == 1`) + SiLU reading
/// `conv_state_dev` strictly read-only. Mutable args: `6 = conv_pos`, `9 = parent_lo`, `10 = parent_hi`.
Result<void> causal_conv1d_silu_tree(const XeExecContext& exec,
                                     const float* x_dev,
                                     uint32_t x_stride,
                                     const float* w_conv_dev,
                                     float* raw_out_dev,
                                     float* silu_out_dev,
                                     const float* conv_state_dev,
                                     uint32_t conv_pos,
                                     uint32_t B,
                                     uint32_t channels,
                                     uint32_t parent_lo,
                                     uint32_t parent_hi);

/// Ticket 45a: Tree-parent-walk dilated causal conv1d (`k=4, d=3`) + SiLU + residual add for Engram,
/// reading `conv_state_dev` strictly read-only. Mutable args: `7 = conv_pos`, `11 = parent_lo`, `12 = parent_hi`.
Result<void> engram_dilated_conv_add_tree(const XeExecContext& exec,
                                          float* res_hc_dev,
                                          const float* value_dev,
                                          const float* gate_scalars_dev,
                                          const float* normed_dev,
                                          const float* w_conv_dev,
                                          const float* conv_state_dev,
                                          float* debug_conv_out_dev,
                                          uint32_t conv_pos,
                                          uint32_t B,
                                          uint32_t hc_count,
                                          uint32_t hidden_size,
                                          uint32_t parent_lo,
                                          uint32_t parent_hi);

/// Per-v-head gated RMSNorm: `out = RMSNorm(o, ssm_norm, eps) * gate(z)`
/// (`sigmoid(z)` when `use_sigmoid_gate=true` matching real Qwen4 `qwen4exp`, else `silu(z)`).
/// When `ssm_norm_untied=true`, `ssm_norm_dev` has shape `[num_v_heads * head_v_dim]` and is
/// indexed as `hv * head_v_dim + d`; when `false`, `[head_v_dim]` shared across heads (bit-identical).
Result<void> deltanet_norm_gated(const XeExecContext& exec,
                                 const float* o_dev,
                                 const float* ssm_norm_dev,
                                 const float* z_dev,
                                 uint32_t z_offset,
                                 uint32_t z_stride,
                                 float* out_dev,
                                 uint32_t T,
                                 uint32_t num_v_heads,
                                 uint32_t head_v_dim,
                                 float eps = 1e-6f,
                                 bool use_sigmoid_gate = true,
                                 bool ssm_norm_untied = false);

/// T39: Arguments for `deltanet_prefill_fused` (caller-owned `USM_Device` buffers; zero steady-state
/// allocations). `conv_pos` is the circular `conv_state_dev` cursor BEFORE these `T` tokens; just
/// like `causal_conv1d_silu`, the caller advances its host cursor by
/// `(conv_pos + T) % (kernel_size - 1)`.
struct DeltaNetPrefillArgs {
  const float* qkv_dev = nullptr;            ///< [T, qkv_stride], Q|K|V prefix per row
  uint32_t qkv_stride = 0;                   ///< Row stride in floats (>= 2*k_dim + v_dim)
  const float* w_conv_dev = nullptr;         ///< [2*k_dim + v_dim, kernel_size], [oldest..newest]
  float* conv_state_dev = nullptr;           ///< [(kernel_size - 1), 2*k_dim + v_dim], in/out ring
  uint32_t conv_pos = 0;                     ///< Ring cursor before these T tokens

  const float* beta_alpha_dev = nullptr;     ///< [T, ba_stride]
  uint32_t beta_offset = 0;                  ///< Offset of beta[num_v_heads] within each row
  uint32_t alpha_offset = 0;                 ///< Offset of alpha[num_v_heads] within each row
  uint32_t ba_stride = 0;                    ///< Row stride of beta_alpha_dev in floats
  const float* dt_bias_dev = nullptr;        ///< [num_v_heads]
  const float* ssm_a_dev = nullptr;          ///< [num_v_heads]

  float* ssm_state_dev = nullptr;            ///< [num_v_heads, head_k_dim, head_v_dim], in/out FP32
  const float* ssm_norm_dev = nullptr;       ///< [head_v_dim], per-v-head RMSNorm weight
  const float* z_dev = nullptr;              ///< [T, z_stride] (may alias qkv_dev at z_offset)
  uint32_t z_offset = 0;                     ///< Offset of z[v_dim] within each z_dev row
  uint32_t z_stride = 0;                     ///< Row stride of z_dev in floats
  float* out_dev = nullptr;                  ///< [T, v_dim], final gated RMSNorm output

  // Required USM_Device scratch:
  float* g_d_scratch_dev = nullptr;          ///< [T, num_v_heads]
  float* beta_scratch_dev = nullptr;         ///< [T, num_v_heads]
  float* q_scratch_dev = nullptr;            ///< [T, k_dim]
  float* k_scratch_dev = nullptr;            ///< [T, k_dim]
  float* v_scratch_dev = nullptr;            ///< [T, v_dim]

  // Optional fallback / debug USM_Device buffers (unused on the fused C=16 128x128 k=4 fast path):
  float* conv_silu_scratch_dev = nullptr;    ///< [T, 2*k_dim + v_dim], required only on fallback
  float* o_scratch_dev = nullptr;            ///< Optional [T, v_dim]; if null, fallback norms in-place
  float* debug_softplus_dev = nullptr;       ///< Optional [T, num_v_heads]
  float* debug_conv_raw_dev = nullptr;       ///< Optional [T, 2*k_dim + v_dim]

  uint32_t T = 0;
  uint32_t num_k_heads = 0;
  uint32_t head_k_dim = 128;
  uint32_t num_v_heads = 0;
  uint32_t head_v_dim = 128;
  uint32_t kernel_size = 4;
  float eps = 1e-6f;
  bool use_sigmoid_gate = true;              ///< true: sigmoid(z), false: silu(z)
  bool ssm_norm_untied = false;              ///< true: ssm_norm_dev is [num_v_heads * head_v_dim]
};

/// T39: Fused Gated DeltaNet prefill pipeline (`ARCJET_T39_DN_FUSED=1` default ON):
///   1. `deltanet_prep_gates` + `deltanet_conv_split_l2_prefill_kernel` (concurrent, 1 barrier)
///   2. `deltanet_chunk_prep_c16_kernel` -> `deltanet_chunk_state_c16_kernel` with fused
///      `RMSNorm(o, ssm_norm, eps) * gate(z)` epilogue (eliminating `conv_silu` and `o` DRAM I/O).
/// Falls back to the 5-stage unfused chain when `ARCJET_T39_DN_FUSED=0`,
/// `ARCJET_T08_DN_PREFILL=0`, `ARCJET_DN_FORCE_RECURRENT=1`, or shape/alignment is ineligible.
Result<void> deltanet_prefill_fused(const XeExecContext& exec, const DeltaNetPrefillArgs& args);

/// Split interleaved `[Q_h | gate_h]`, apply per-head Q/K RMSNorm + partial NeoX half-split M-RoPE,
/// and append K/V into FP16 KV caches at `[pos0 .. pos0 + T - 1]`.
Result<void> qsa_prepare_qkv(const XeExecContext& exec,
                             const float* q_gate_raw_dev,
                             const float* k_raw_dev,
                             const float* v_raw_dev,
                             const float* q_norm_dev,
                             const float* k_norm_dev,
                             float* q_out_dev,
                             float* gate_out_dev,
                             uint16_t* k_cache_fp16_dev,
                             uint16_t* v_cache_fp16_dev,
                             float* debug_q_normed_dev,
                             float* debug_k_normed_dev,
                             uint32_t pos0,
                             uint32_t T,
                             uint32_t num_q_heads,
                             uint32_t num_kv_heads,
                             uint32_t head_dim,
                             uint32_t rotary_dim,
                             float rope_theta,
                             float eps = 1e-6f);

/// Indexer Q norm + partial M-RoPE, raw indexer K FP16 cache append, and complete `kpool`-block
/// mean + norm + partial M-RoPE at block position `b * kpool` into FP16 pooled cache.
Result<void> qsa_indexer_update(const XeExecContext& exec,
                                const float* idx_q_raw_dev,
                                const float* idx_k_raw_dev,
                                const float* idx_q_norm_dev,
                                const float* idx_k_norm_dev,
                                float* idx_q_out_dev,
                                uint16_t* idx_k_raw_cache_fp16_dev,
                                uint16_t* idx_k_pool_cache_fp16_dev,
                                uint32_t pos0,
                                uint32_t T,
                                uint32_t indexer_n_heads,
                                uint32_t indexer_head_dim,
                                uint32_t rotary_dim,
                                float rope_theta,
                                uint32_t kpool = 4,
                                float eps = 1e-6f,
                                const XeMutableU32Patcher* mut_pos0 = nullptr,
                                const XeMutableU32Patcher* mut_first_pool = nullptr,
                                const XeMutableU32Patcher* mut_num_new_pools = nullptr);

/// Sparse QSA attention with QSA Indexer top-block selection, GQA causal softmax over FP16 KV
/// cache (FP32 accumulation), and sigmoid output gate applied before `W_o`.
Result<void> qsa_sparse_attention(const XeExecContext& exec,
                                  const float* q_dev,
                                  const float* gate_dev,
                                  const uint16_t* k_cache_fp16_dev,
                                  const uint16_t* v_cache_fp16_dev,
                                  const float* idx_q_dev,
                                  const uint16_t* idx_k_pool_cache_fp16_dev,
                                  float* attn_pregate_out_dev,
                                  float* attn_gated_out_dev,
                                  float* idx_scores_scratch_dev,
                                  uint8_t* visible_mask_scratch_dev,
                                  uint32_t pos0,
                                  uint32_t T,
                                  uint32_t num_q_heads,
                                  uint32_t num_kv_heads,
                                  uint32_t head_dim,
                                  uint32_t indexer_n_heads,
                                  uint32_t indexer_head_dim,
                                  uint32_t kpool = 4,
                                  uint32_t indexer_budget = 2048);

/// Stage-level entry points of `qsa_sparse_attention` (which is exactly
/// `qsa_indexer_scores` -> `qsa_indexer_select` -> `qsa_attention`), exposed so profilers can
/// time the indexer score sweep, the top-block selection and the attention separately.
/// The two indexer stages are no-ops when every visible block fits `indexer_budget`.
/// `qsa_indexer_scores` writes `idx_scores_scratch_dev[t * (seq_stride / kpool + 1) + b]`.
///
/// **Barrier contract (CODING_STANDARDS §2.3).** `qsa_indexer_scores` and `qsa_indexer_select`
/// are intermediate stages of the QSA pipeline (scores feed the select kernel, the mask feeds the
/// attention kernels), so every kernel they launch is appended with a forced barrier
/// (`internal_exec.auto_barrier = true`) regardless of the caller's `exec.auto_barrier` — the
/// same thing `qsa_sparse_attention` does internally for these two stages. `qsa_attention`
/// forces barriers on its own intermediate launches (split -> reduce) and honors the caller's
/// `exec.auto_barrier` **only** on its final launch. A caller may therefore compose the three
/// stages directly with any `exec`; it does not have to set `auto_barrier = true` itself to be
/// correct.
Result<void> qsa_indexer_scores(const XeExecContext& exec,
                                const float* idx_q_dev,
                                const uint16_t* idx_k_pool_cache_fp16_dev,
                                float* idx_scores_scratch_dev,
                                uint32_t pos0,
                                uint32_t T,
                                uint32_t indexer_n_heads,
                                uint32_t indexer_head_dim,
                                uint32_t kpool = 4,
                                uint32_t indexer_budget = 2048,
                                const XeMutableU32Patcher* mut_pos0 = nullptr);

/// Top-`indexer_budget / kpool` block selection (ascending-index tie-break) into the per-token
/// byte mask `visible_mask_scratch_dev`, from the scores written by `qsa_indexer_scores`
/// (kernels that fuse scoring into selection read `idx_q_dev` / the pooled keys directly).
Result<void> qsa_indexer_select(const XeExecContext& exec,
                                const float* idx_q_dev,
                                const uint16_t* idx_k_pool_cache_fp16_dev,
                                float* idx_scores_scratch_dev,
                                uint8_t* visible_mask_scratch_dev,
                                uint32_t pos0,
                                uint32_t T,
                                uint32_t indexer_n_heads,
                                uint32_t indexer_head_dim,
                                uint32_t kpool = 4,
                                uint32_t indexer_budget = 2048);

/// GQA causal softmax attention over the blocks selected in `visible_mask_scratch_dev` (or all
/// visible tokens when the budget covers them) + sigmoid output gate.
Result<void> qsa_attention(const XeExecContext& exec,
                           const float* q_dev,
                           const float* gate_dev,
                           const uint16_t* k_cache_fp16_dev,
                           const uint16_t* v_cache_fp16_dev,
                           const uint8_t* visible_mask_scratch_dev,
                           float* attn_pregate_out_dev,
                           float* attn_gated_out_dev,
                           uint32_t pos0,
                           uint32_t T,
                           uint32_t num_q_heads,
                           uint32_t num_kv_heads,
                           uint32_t head_dim,
                           uint32_t kpool = 4,
                           uint32_t indexer_budget = 2048);

/// Track D (T36): Group-wise asymmetric Q8g32 QSA QKV prep (writes head-local planar Q8g32 K/V).
Result<void> qsa_prepare_qkv_q8g32(const XeExecContext& exec,
                                   const float* q_gate_raw_dev,
                                   const float* k_raw_dev,
                                   const float* v_raw_dev,
                                   const float* q_norm_dev,
                                   const float* k_norm_dev,
                                   float* q_out_dev,
                                   float* gate_out_dev,
                                   uint8_t* k_cache_q8g32_dev,
                                   uint8_t* v_cache_q8g32_dev,
                                   float* debug_q_normed_dev,
                                   float* debug_k_normed_dev,
                                   uint32_t pos0,
                                   uint32_t T,
                                   uint32_t num_q_heads,
                                   uint32_t num_kv_heads,
                                   uint32_t head_dim,
                                   uint32_t rotary_dim,
                                   float rope_theta,
                                   float eps = 1e-6f);

/// Track D (T36): GQA causal softmax attention over Q8g32 K/V caches + sigmoid output gate.
Result<void> qsa_attention_q8g32(const XeExecContext& exec,
                                 const float* q_dev,
                                 const float* gate_dev,
                                 const uint8_t* k_cache_q8g32_dev,
                                 const uint8_t* v_cache_q8g32_dev,
                                 const uint8_t* visible_mask_scratch_dev,
                                 float* attn_pregate_out_dev,
                                 float* attn_gated_out_dev,
                                 uint32_t pos0,
                                 uint32_t T,
                                 uint32_t num_q_heads,
                                 uint32_t num_kv_heads,
                                 uint32_t head_dim,
                                 uint32_t kpool = 4,
                                 uint32_t indexer_budget = 2048);

/// Track D (T36): Sparse QSA attention with exact FP16 indexer + Q8g32 K/V attention.
Result<void> qsa_sparse_attention_q8g32(const XeExecContext& exec,
                                        const float* q_dev,
                                        const float* gate_dev,
                                        const uint8_t* k_cache_q8g32_dev,
                                        const uint8_t* v_cache_q8g32_dev,
                                        const float* idx_q_dev,
                                        const uint16_t* idx_k_pool_cache_fp16_dev,
                                        float* attn_pregate_out_dev,
                                        float* attn_gated_out_dev,
                                        float* idx_scores_scratch_dev,
                                        uint8_t* visible_mask_scratch_dev,
                                        uint32_t pos0,
                                        uint32_t T,
                                        uint32_t num_q_heads,
                                        uint32_t num_kv_heads,
                                        uint32_t head_dim,
                                        uint32_t indexer_n_heads,
                                        uint32_t indexer_head_dim,
                                        uint32_t kpool = 4,
                                        uint32_t indexer_budget = 2048);

/// T39: Compact top-`indexer_budget / kpool` block selection (exact ascending-index tie-break,
/// identical selected block set to `qsa_indexer_select`) writing sorted ascending block IDs into
/// `selected_blocks_out_dev[T * (indexer_budget / kpool)]` and counts into
/// `selected_counts_out_dev[T]` (`2 KiB/tok` instead of a dense `[T, pos0 + T]` byte mask).
/// Always appends a trailing barrier (`internal_exec.auto_barrier = true`, CODING_STANDARDS §2.3).
Result<void> qsa_indexer_select_compact(const XeExecContext& exec,
                                        const float* idx_q_dev,
                                        const uint16_t* idx_k_pool_cache_fp16_dev,
                                        float* idx_scores_scratch_dev,
                                        uint32_t* selected_blocks_out_dev,
                                        uint32_t* selected_counts_out_dev,
                                        uint32_t pos0,
                                        uint32_t T,
                                        uint32_t indexer_n_heads,
                                        uint32_t indexer_head_dim,
                                        uint32_t kpool = 4,
                                        uint32_t indexer_budget = 2048,
                                        const XeMutableU32Patcher* mut_pos0 = nullptr);

/// T39: Direct `O(T * indexer_budget)` group-centric GQA causal softmax attention over the compact
/// sorted block list `selected_blocks_dev` / `selected_counts_dev` (plus incomplete causal tail
/// tokens `[n_pool * kpool .. pos0 + t]`, or all causal tokens when budget covers the batch) over
/// FP16 K/V caches + sigmoid output gate. Zero `O(seq_len)` mask scan.
Result<void> qsa_attention_compact(const XeExecContext& exec,
                                   const float* q_dev,
                                   const float* gate_dev,
                                   const uint16_t* k_cache_fp16_dev,
                                   const uint16_t* v_cache_fp16_dev,
                                   const uint32_t* selected_blocks_dev,
                                   const uint32_t* selected_counts_dev,
                                   float* attn_pregate_out_dev,
                                   float* attn_gated_out_dev,
                                   uint32_t pos0,
                                   uint32_t T,
                                   uint32_t num_q_heads,
                                   uint32_t num_kv_heads,
                                   uint32_t head_dim,
                                   uint32_t kpool = 4,
                                   uint32_t indexer_budget = 2048,
                                   const XeMutableU32Patcher* mut_pos0 = nullptr);

/// T39: Direct `O(T * indexer_budget)` group-centric GQA causal softmax attention over the compact
/// sorted block list `selected_blocks_dev` / `selected_counts_dev` over Q8g32 K/V caches +
/// sigmoid output gate. Zero `O(seq_len)` mask scan.
Result<void> qsa_attention_compact_q8g32(const XeExecContext& exec,
                                         const float* q_dev,
                                         const float* gate_dev,
                                         const uint8_t* k_cache_q8g32_dev,
                                         const uint8_t* v_cache_q8g32_dev,
                                         const uint32_t* selected_blocks_dev,
                                         const uint32_t* selected_counts_dev,
                                         float* attn_pregate_out_dev,
                                         float* attn_gated_out_dev,
                                         uint32_t pos0,
                                         uint32_t T,
                                         uint32_t num_q_heads,
                                         uint32_t num_kv_heads,
                                         uint32_t head_dim,
                                         uint32_t kpool = 4,
                                         uint32_t indexer_budget = 2048,
                                         const XeMutableU32Patcher* mut_pos0 = nullptr);

/// T39: End-to-end compact sparse QSA prefill (`qsa_indexer_scores` -> `qsa_indexer_select_compact`
/// -> `qsa_attention_compact`) over FP16 K/V caches.
Result<void> qsa_sparse_attention_compact(const XeExecContext& exec,
                                          const float* q_dev,
                                          const float* gate_dev,
                                          const uint16_t* k_cache_fp16_dev,
                                          const uint16_t* v_cache_fp16_dev,
                                          const float* idx_q_dev,
                                          const uint16_t* idx_k_pool_cache_fp16_dev,
                                          float* attn_pregate_out_dev,
                                          float* attn_gated_out_dev,
                                          float* idx_scores_scratch_dev,
                                          uint32_t* selected_blocks_scratch_dev,
                                          uint32_t* selected_counts_scratch_dev,
                                          uint32_t pos0,
                                          uint32_t T,
                                          uint32_t num_q_heads,
                                          uint32_t num_kv_heads,
                                          uint32_t head_dim,
                                          uint32_t indexer_n_heads,
                                          uint32_t indexer_head_dim,
                                          uint32_t kpool = 4,
                                          uint32_t indexer_budget = 2048,
                                          const XeMutableU32Patcher* mut_pos0 = nullptr);

/// T39: End-to-end compact sparse QSA prefill (`qsa_indexer_scores` -> `qsa_indexer_select_compact`
/// -> `qsa_attention_compact_q8g32`) over Q8g32 K/V caches.
Result<void> qsa_sparse_attention_compact_q8g32(const XeExecContext& exec,
                                                const float* q_dev,
                                                const float* gate_dev,
                                                const uint8_t* k_cache_q8g32_dev,
                                                const uint8_t* v_cache_q8g32_dev,
                                                const float* idx_q_dev,
                                                const uint16_t* idx_k_pool_cache_fp16_dev,
                                                float* attn_pregate_out_dev,
                                                float* attn_gated_out_dev,
                                                float* idx_scores_scratch_dev,
                                                uint32_t* selected_blocks_scratch_dev,
                                                uint32_t* selected_counts_scratch_dev,
                                                uint32_t pos0,
                                                uint32_t T,
                                                uint32_t num_q_heads,
                                                uint32_t num_kv_heads,
                                                uint32_t head_dim,
                                                uint32_t indexer_n_heads,
                                                uint32_t indexer_head_dim,
                                                uint32_t kpool = 4,
                                                uint32_t indexer_budget = 2048,
                                                const XeMutableU32Patcher* mut_pos0 = nullptr);

/// Full softmax over `num_experts` -> top-`top_k` selection -> renormalized weights per token
/// (+ optional token-local norm-weighted adaptive top-K tail pruning & `alpha*` shrinkage).
Result<void> moe_router_topk_softmax(const XeExecContext& exec,
                                     const float* router_logits_dev,
                                     uint32_t* expert_ids_out_dev,
                                     float* expert_weights_out_dev,
                                     uint32_t T,
                                     uint32_t num_experts,
                                     uint32_t top_k,
                                     const RouterTailConfig& tail_cfg);

Result<void> moe_router_topk_softmax(const XeExecContext& exec,
                                     const float* router_logits_dev,
                                     uint32_t* expert_ids_out_dev,
                                     float* expert_weights_out_dev,
                                     uint32_t T,
                                     uint32_t num_experts,
                                     uint32_t top_k);

/// Elementwise SwiGLU: `out[i] = silu(gate[i]) * up[i]`.
Result<void> swiglu_mul(const XeExecContext& exec,
                        const float* gate_dev,
                        const float* up_dev,
                        float* out_dev,
                        uint32_t count);

/// Accumulate weighted expert output: `y_inout[d] += expert_weights_dev[slot_idx] * exp_out[d]`.
Result<void> weighted_accum(const XeExecContext& exec,
                            const float* exp_out_dev,
                            const float* expert_weights_dev,
                            uint32_t slot_idx,
                            float* y_inout_dev,
                            uint32_t dim);

/// Scalar-sigmoid-gated shared expert residual add:
/// `y_inout[t, d] += sigmoid(dot(w_sh_gate_scalar, x[t])) * sh_out[t, d]`.
Result<void> shared_expert_gate_add(const XeExecContext& exec,
                                    const float* x_dev,
                                    const float* w_sh_gate_scalar_dev,
                                    const float* sh_out_dev,
                                    float* y_inout_dev,
                                    uint32_t T,
                                    uint32_t hidden_size);

/// Zero-fill a device buffer inside the active command list.
Result<void> zero_buffer(const XeExecContext& exec,
                         void* dst_dev,
                         uint64_t byte_size);

/// T39: Strict case-insensitive boolean env parsers (all default ON = true).
bool t39_qsa_xmx_indexer_enabled() noexcept;
bool t39_qsa_compact_enabled() noexcept;
bool t39_dn_fused_enabled() noexcept;

/// `ARCJET_QSA_PREFILL_XMX` (default ON): attention with 8 query heads per `dpas` while reading a prompt.
bool qsa_prefill_xmx_enabled() noexcept;
/// Whether `qsa_attention_compact_q8g32` (head_dim 256) takes that kernel: a prompt chunk of 16 rows or
/// more, 8 query heads per KV head, blocks of 4, and no `pos0` patched into a recorded list.
bool qsa_prefill_xmx_selected(bool prompt_read, uint32_t T, uint32_t gqa_group, uint32_t kpool,
                              bool patched_pos0) noexcept;

/// v1.4 T49: Strict case-insensitive boolean env parsers.
bool qsa_fsa_enabled() noexcept;               ///< `ARCJET_QSA_FSA` (default OFF = false until Gate 3 A/B)
bool qsa_hisa_enabled() noexcept;              ///< `ARCJET_QSA_HISA` (default OFF = false)
bool qsa_verify_shared_kv_enabled() noexcept;  ///< `ARCJET_QSA_VERIFY_SHARED_KV` (default ON = true)
bool paged_kv_enabled() noexcept;              ///< `ARCJET_PAGED_KV` (default OFF = false)
bool kv_smooth_fwht_enabled() noexcept;        ///< `ARCJET_KV_SMOOTH_FWHT` (default OFF = false until Gate 3 KLD)
bool kv_nvfp4_enabled() noexcept;              ///< `ARCJET_KV_NVFP4` (default OFF = false)
bool deltanet_xmx_enabled() noexcept;          ///< `ARCJET_DELTANET_XMX` (default OFF = false until Gate 3 A/B)

/// v1.4 T49: 64-token paged KV table descriptor (`phys_row = (pt[pos >> 6] << 6) | (pos & 63)`,
/// `phys_pool = (pt[pool >> 4] << 4) | (pool & 15)`). When `page_tables_dev == nullptr`, kernels
/// fall back to direct contiguous indexing with zero overhead.
struct PagedKvDesc {
  const uint32_t* page_tables_dev = nullptr;
  uint32_t slot_id = 0;
  uint32_t page_table_stride = 0;
};

/// v1.4 T49: Quantize pooled FP16 indexer keys `[pool_start .. pool_start + num_pools - 1]` to
/// symmetric INT8 + FP16 per-pool scale for `dpas.8x8x32` INT8 indexer scoring.
Result<void> qsa_indexer_k_pool_i8(const XeExecContext& exec,
                                   const uint16_t* idx_k_pool_fp16_dev,
                                   int8_t* idx_k_pool_i8_dev,
                                   uint16_t* idx_k_pool_scale_fp16_dev,
                                   uint32_t pool_start,
                                   uint32_t num_pools,
                                   uint32_t indexer_head_dim,
                                   const PagedKvDesc& paged = PagedKvDesc{});

/// v1.4 T49: Low-SLM (`6.2 KiB`) INT8 XMX (`dpas.8x8x32`) QSA indexer prefill score sweep.
Result<void> qsa_indexer_scores_i8(const XeExecContext& exec,
                                   const float* idx_q_dev,
                                   const int8_t* idx_k_pool_i8_dev,
                                   const uint16_t* idx_k_pool_scale_fp16_dev,
                                   float* idx_scores_scratch_dev,
                                   uint32_t pos0,
                                   uint32_t T,
                                   uint32_t indexer_n_heads,
                                   uint32_t indexer_head_dim,
                                   uint32_t kpool = 4,
                                   uint32_t indexer_budget = 2048,
                                   const PagedKvDesc& paged = PagedKvDesc{});

/// v1.4 T49: Build HISA 64-token (`16` x 4-tok pools) centroid + L2 radius super-blocks.
Result<void> qsa_hisa_build_superpool(const XeExecContext& exec,
                                      const uint16_t* idx_k_pool_fp16_dev,
                                      uint16_t* super_k_fp16_dev,
                                      float* super_rmax_dev,
                                      uint32_t super_start,
                                      uint32_t num_super,
                                      uint32_t indexer_head_dim,
                                      const PagedKvDesc& paged = PagedKvDesc{});

/// v1.4 T49: 2-stage HISA coarse-to-fine top-K compact block selection (`coarse_sel_scratch_dev`
/// holds `T * coarse_budget` uint32 super-block IDs, `coarse_cnt_scratch_dev` holds `T` counts).
/// Honors caller `exec.auto_barrier` on its final launch (CODING_STANDARDS §2.3).
Result<void> qsa_hisa_select_compact(const XeExecContext& exec,
                                     const float* idx_q_dev,
                                     const uint16_t* super_k_fp16_dev,
                                     const float* super_rmax_dev,
                                     const uint16_t* idx_k_pool_fp16_dev,
                                     uint32_t* coarse_sel_scratch_dev,
                                     uint32_t* coarse_cnt_scratch_dev,
                                     uint32_t* selected_blocks_out_dev,
                                     uint32_t* selected_counts_out_dev,
                                     uint32_t pos0,
                                     uint32_t T,
                                     uint32_t indexer_n_heads,
                                     uint32_t indexer_head_dim,
                                     uint32_t coarse_budget = 64,
                                     uint32_t kpool = 4,
                                     uint32_t indexer_budget = 2048,
                                     const PagedKvDesc& paged = PagedKvDesc{});

/// v1.4 T49: 64-token paged FP16 QKV prepare (fixed-base pool + mutable scalar `pt_offset`).
Result<void> qsa_prepare_qkv_paged(const XeExecContext& exec,
                                   const float* q_gate_raw_dev,
                                   const float* k_raw_dev,
                                   const float* v_raw_dev,
                                   const float* q_norm_dev,
                                   const float* k_norm_dev,
                                   float* q_out_dev,
                                   float* gate_out_dev,
                                   uint16_t* k_cache_fp16_dev,
                                   uint16_t* v_cache_fp16_dev,
                                   float* debug_q_normed_dev,
                                   float* debug_k_normed_dev,
                                   uint32_t pos0,
                                   uint32_t T,
                                   uint32_t num_q_heads,
                                   uint32_t num_kv_heads,
                                   uint32_t head_dim,
                                   uint32_t rotary_dim,
                                   float rope_theta,
                                   float eps,
                                   const PagedKvDesc& paged);

/// v1.4 T49: 64-token paged Q8g32 QKV prepare with optional in-register 32-pt FWHT rotation on Q/K.
Result<void> qsa_prepare_qkv_q8g32_paged(const XeExecContext& exec,
                                         const float* q_gate_raw_dev,
                                         const float* k_raw_dev,
                                         const float* v_raw_dev,
                                         const float* q_norm_dev,
                                         const float* k_norm_dev,
                                         float* q_out_dev,
                                         float* gate_out_dev,
                                         uint8_t* k_cache_q8g32_dev,
                                         uint8_t* v_cache_q8g32_dev,
                                         float* debug_q_normed_dev,
                                         float* debug_k_normed_dev,
                                         uint32_t pos0,
                                         uint32_t T,
                                         uint32_t num_q_heads,
                                         uint32_t num_kv_heads,
                                         uint32_t head_dim,
                                         uint32_t rotary_dim,
                                         float rope_theta,
                                         float eps,
                                         const PagedKvDesc& paged,
                                         bool use_fwht = true);

/// v1.4 T49: 64-token paged QSA indexer Q/Kraw + 16-pool-per-page Kpool update.
Result<void> qsa_indexer_update_paged(const XeExecContext& exec,
                                      const float* idx_q_raw_dev,
                                      const float* idx_k_raw_dev,
                                      const float* idx_q_norm_dev,
                                      const float* idx_k_norm_dev,
                                      float* idx_q_out_dev,
                                      uint16_t* idx_k_raw_cache_fp16_dev,
                                      uint16_t* idx_k_pool_cache_fp16_dev,
                                      uint32_t pos0,
                                      uint32_t T,
                                      uint32_t indexer_n_heads,
                                      uint32_t indexer_head_dim,
                                      uint32_t rotary_dim,
                                      float rope_theta,
                                      uint32_t kpool,
                                      float eps,
                                      const PagedKvDesc& paged);

/// v1.4 T49: 64-token paged FP16 QSA indexer score sweep (routes `T >= 16` on 4x128 through
/// low-SLM XMX `qsa_indexer_scores_xmx_lowslm_prefill_kernel`, and `T <= 15` decode/verify
/// or non-4x128 shapes through `qsa_indexer_scores_paged_kernel`). Honors caller `exec` (§2.3).
Result<void> qsa_indexer_scores_paged(const XeExecContext& exec,
                                      const float* idx_q_dev,
                                      const uint16_t* idx_k_pool_cache_fp16_dev,
                                      float* idx_scores_scratch_dev,
                                      uint32_t pos0,
                                      uint32_t T,
                                      uint32_t indexer_n_heads,
                                      uint32_t indexer_head_dim,
                                      uint32_t kpool = 4,
                                      uint32_t indexer_budget = 2048,
                                      const PagedKvDesc& paged = PagedKvDesc{});

/// v1.4 T49: 64-token paged FP16 QSA decode/verify split+reduce attention (`head_dim == 256`).
Result<void> qsa_attention_paged(const XeExecContext& exec,
                                 const float* q_dev,
                                 const float* gate_dev,
                                 const uint16_t* k_cache_fp16_dev,
                                 const uint16_t* v_cache_fp16_dev,
                                 const uint8_t* visible_mask_scratch_dev,
                                 float* attn_pregate_out_dev,
                                 float* attn_gated_out_dev,
                                 uint32_t pos0,
                                 uint32_t T,
                                 uint32_t num_q_heads,
                                 uint32_t num_kv_heads,
                                 uint32_t head_dim,
                                 uint32_t kpool,
                                 uint32_t indexer_budget,
                                 const PagedKvDesc& paged);

/// v1.4 T49: 64-token paged Q8g32 QSA decode/verify split+reduce attention (routes `M=2..5, GQA=8`
/// through `qsa_flash_verify_gqa8_split_q8g32_kernel` sharing KV loads across verify tokens).
Result<void> qsa_attention_q8g32_paged(const XeExecContext& exec,
                                       const float* q_dev,
                                       const float* gate_dev,
                                       const uint8_t* k_cache_q8g32_dev,
                                       const uint8_t* v_cache_q8g32_dev,
                                       const uint8_t* visible_mask_scratch_dev,
                                       float* attn_pregate_out_dev,
                                       float* attn_gated_out_dev,
                                       uint32_t pos0,
                                       uint32_t T,
                                       uint32_t num_q_heads,
                                       uint32_t num_kv_heads,
                                       uint32_t head_dim,
                                       uint32_t kpool,
                                       uint32_t indexer_budget,
                                       const PagedKvDesc& paged);

/// v1.4 T49: 64-token paged FSA XMX FP16 compact prefill attention (`head_dim == 256, GQA == 8`).
Result<void> qsa_attention_compact_paged(const XeExecContext& exec,
                                         const float* q_dev,
                                         const float* gate_dev,
                                         const uint16_t* k_cache_fp16_dev,
                                         const uint16_t* v_cache_fp16_dev,
                                         const uint32_t* selected_blocks_dev,
                                         const uint32_t* selected_counts_dev,
                                         float* attn_pregate_out_dev,
                                         float* attn_gated_out_dev,
                                         uint32_t pos0,
                                         uint32_t T,
                                         uint32_t num_q_heads,
                                         uint32_t num_kv_heads,
                                         uint32_t head_dim,
                                         uint32_t kpool,
                                         uint32_t indexer_budget,
                                         const PagedKvDesc& paged);

/// v1.4 T49: 64-token paged FSA XMX Q8g32 compact prefill attention (`head_dim == 256, GQA == 8`).
Result<void> qsa_attention_compact_q8g32_paged(const XeExecContext& exec,
                                               const float* q_dev,
                                               const float* gate_dev,
                                               const uint8_t* k_cache_q8g32_dev,
                                               const uint8_t* v_cache_q8g32_dev,
                                               const uint32_t* selected_blocks_dev,
                                               const uint32_t* selected_counts_dev,
                                               float* attn_pregate_out_dev,
                                               float* attn_gated_out_dev,
                                               uint32_t pos0,
                                               uint32_t T,
                                               uint32_t num_q_heads,
                                               uint32_t num_kv_heads,
                                               uint32_t head_dim,
                                               uint32_t kpool,
                                               uint32_t indexer_budget,
                                               const PagedKvDesc& paged);

/// v1.4 T49: Native QAT NVFP4 (IEEE E2M1 + OCP FP8 E4M3 g16, 144 B/head) QKV prepare.
Result<void> qsa_prepare_qkv_nvfp4(const XeExecContext& exec,
                                   const float* q_gate_raw_dev,
                                   const float* k_raw_dev,
                                   const float* v_raw_dev,
                                   const float* q_norm_dev,
                                   const float* k_norm_dev,
                                   float* q_out_dev,
                                   float* gate_out_dev,
                                   uint8_t* k_cache_nvfp4_dev,
                                   uint8_t* v_cache_nvfp4_dev,
                                   uint32_t pos0,
                                   uint32_t T,
                                   uint32_t num_q_heads,
                                   uint32_t num_kv_heads,
                                   uint32_t head_dim,
                                   uint32_t rotary_dim,
                                   float rope_theta,
                                   float eps = 1e-6f,
                                   const PagedKvDesc& paged = PagedKvDesc{});

/// v1.4 T49: Native QAT NVFP4 QSA decode/verify (`T <= 8`) or dense prefill attention.
Result<void> qsa_attention_nvfp4(const XeExecContext& exec,
                                 const float* q_dev,
                                 const float* gate_dev,
                                 const uint8_t* k_cache_nvfp4_dev,
                                 const uint8_t* v_cache_nvfp4_dev,
                                 const uint8_t* visible_mask_scratch_dev,
                                 float* attn_pregate_out_dev,
                                 float* attn_gated_out_dev,
                                 uint32_t pos0,
                                 uint32_t T,
                                 uint32_t num_q_heads,
                                 uint32_t num_kv_heads,
                                 uint32_t head_dim,
                                 uint32_t kpool = 4,
                                 uint32_t indexer_budget = 2048,
                                 const PagedKvDesc& paged = PagedKvDesc{});

/// v1.4 T49: Native QAT NVFP4 QSA compact prefill attention over sorted selected blocks.
Result<void> qsa_attention_compact_nvfp4(const XeExecContext& exec,
                                         const float* q_dev,
                                         const float* gate_dev,
                                         const uint8_t* k_cache_nvfp4_dev,
                                         const uint8_t* v_cache_nvfp4_dev,
                                         const uint32_t* selected_blocks_dev,
                                         const uint32_t* selected_counts_dev,
                                         float* attn_pregate_out_dev,
                                         float* attn_gated_out_dev,
                                         uint32_t pos0,
                                         uint32_t T,
                                         uint32_t num_q_heads,
                                         uint32_t num_kv_heads,
                                         uint32_t head_dim,
                                         uint32_t kpool = 4,
                                         uint32_t indexer_budget = 2048,
                                         const PagedKvDesc& paged = PagedKvDesc{});

// ============================================================================
// Ticket 45a: Ancestor-Bitmask & Logical-Depth RoPE QSA Tree Verify (`B <= 16`)
//             + Race-Free Post-Accept KV & `idx_k_raw` Compaction
// ============================================================================

/// Ticket 45a: FP16 QKV prep for `1 <= B <= 16` tree verification (`cache_pos = pos0 + t`,
/// `rope_pos = pos0 + max(popcount(anc_mask[t]), 1) - 1`). Single launch.
/// Mutable scalar args: `11 = pos0`, `19..26 = anc_packed[0..7]`.
Result<void> qsa_prepare_qkv_tree(const XeExecContext& exec,
                                  const float* q_gate_raw_dev,
                                  const float* k_raw_dev,
                                  const float* v_raw_dev,
                                  const float* q_norm_dev,
                                  const float* k_norm_dev,
                                  float* q_out_dev,
                                  float* gate_out_dev,
                                  uint16_t* k_cache_fp16_dev,
                                  uint16_t* v_cache_fp16_dev,
                                  float* debug_q_normed_dev,
                                  float* debug_k_normed_dev,
                                  uint32_t pos0,
                                  uint32_t B,
                                  uint32_t num_q_heads,
                                  uint32_t num_kv_heads,
                                  uint32_t head_dim,
                                  uint32_t rotary_dim,
                                  float rope_theta,
                                  float eps,
                                  const uint32_t anc_packed[8]);

/// Ticket 45a: Q8g32 QKV prep for `1 <= B <= 16` tree verification (`cache_pos = pos0 + t`,
/// `rope_pos = pos0 + max(popcount(anc_mask[t]), 1) - 1`). Single launch.
/// Mutable scalar args: `11 = pos0`, `19..26 = anc_packed[0..7]`.
Result<void> qsa_prepare_qkv_tree_q8g32(const XeExecContext& exec,
                                        const float* q_gate_raw_dev,
                                        const float* k_raw_dev,
                                        const float* v_raw_dev,
                                        const float* q_norm_dev,
                                        const float* k_norm_dev,
                                        float* q_out_dev,
                                        float* gate_out_dev,
                                        uint8_t* k_cache_q8g32_dev,
                                        uint8_t* v_cache_q8g32_dev,
                                        float* debug_q_normed_dev,
                                        float* debug_k_normed_dev,
                                        uint32_t pos0,
                                        uint32_t B,
                                        uint32_t num_q_heads,
                                        uint32_t num_kv_heads,
                                        uint32_t head_dim,
                                        uint32_t rotary_dim,
                                        float rope_theta,
                                        float eps,
                                        const uint32_t anc_packed[8]);

/// Ticket 45a: Indexer Q logical-depth RoPE + raw `idx_k_raw` physical-slot (`pos0 + t`) append
/// for `1 <= B <= 16` tree verification (`qsa_indexer_k_pool_kernel` is skipped until post-accept).
/// Single launch. Mutable scalar args: `5 = pos0`, `12..19 = anc_packed[0..7]`.
Result<void> qsa_indexer_q_kraw_tree(const XeExecContext& exec,
                                     const float* idx_q_raw_dev,
                                     const float* idx_k_raw_dev,
                                     const float* idx_q_norm_dev,
                                     float* idx_q_out_dev,
                                     uint16_t* idx_k_raw_cache_fp16_dev,
                                     uint32_t pos0,
                                     uint32_t B,
                                     uint32_t indexer_n_heads,
                                     uint32_t indexer_head_dim,
                                     uint32_t rotary_dim,
                                     float rope_theta,
                                     float eps,
                                     const uint32_t anc_packed[8]);

/// Ticket 45a: Ancestor-masked sparse QSA tree verification (`1 <= B <= 16`) over FP16 KV caches.
/// Routes `head_dim == 256` directly through `qsa_flash_decode_gqa8_split_tree_kernel` + `reduce`
/// (even for `B in 9..16`) and other `head_dim` shapes through `qsa_flash_decode_sg16_tree_kernel`.
Result<void> qsa_sparse_attention_tree(const XeExecContext& exec,
                                       const float* q_dev,
                                       const float* gate_dev,
                                       const uint16_t* k_cache_fp16_dev,
                                       const uint16_t* v_cache_fp16_dev,
                                       const float* idx_q_dev,
                                       const uint16_t* idx_k_pool_cache_fp16_dev,
                                       float* attn_pregate_out_dev,
                                       float* attn_gated_out_dev,
                                       float* idx_scores_scratch_dev,
                                       uint8_t* visible_mask_scratch_dev,
                                       uint32_t pos0,
                                       uint32_t B,
                                       uint32_t num_q_heads,
                                       uint32_t num_kv_heads,
                                       uint32_t head_dim,
                                       uint32_t indexer_n_heads,
                                       uint32_t indexer_head_dim,
                                       const uint32_t anc_packed[8],
                                       uint32_t kpool = 4,
                                       uint32_t indexer_budget = 2048);

/// Ticket 45a: Ancestor-masked sparse QSA tree verification (`1 <= B <= 16`) over Q8g32 KV caches.
Result<void> qsa_sparse_attention_tree_q8g32(const XeExecContext& exec,
                                             const float* q_dev,
                                             const float* gate_dev,
                                             const uint8_t* k_cache_q8g32_dev,
                                             const uint8_t* v_cache_q8g32_dev,
                                             const float* idx_q_dev,
                                             const uint16_t* idx_k_pool_cache_fp16_dev,
                                             float* attn_pregate_out_dev,
                                             float* attn_gated_out_dev,
                                             float* idx_scores_scratch_dev,
                                             uint8_t* visible_mask_scratch_dev,
                                             uint32_t pos0,
                                             uint32_t B,
                                             uint32_t num_q_heads,
                                             uint32_t num_kv_heads,
                                             uint32_t head_dim,
                                             uint32_t indexer_n_heads,
                                             uint32_t indexer_head_dim,
                                             const uint32_t anc_packed[8],
                                             uint32_t kpool = 4,
                                             uint32_t indexer_budget = 2048);

/// Ticket 45a: Race-free column-parallel post-accept KV (`FP16` or `Q8g32`, as 32-bit words) +
/// `idx_k_raw` ascending path compaction (`pos0 + path[s] -> pos0 + s` for `s = 0..commit_n-1`).
/// Single launch. Mutable scalar args: `3 = pos0`, `4 = path_lo`, `5 = path_hi`, `6 = commit_n`.
Result<void> qsa_tree_kv_compact(const XeExecContext& exec,
                                 void* k_cache_dev,
                                 void* v_cache_dev,
                                 uint16_t* idx_k_raw_cache_fp16_dev,
                                 uint32_t pos0,
                                 uint32_t path_lo,
                                 uint32_t path_hi,
                                 uint32_t commit_n,
                                 uint32_t kv_row_bytes,
                                 uint32_t indexer_head_dim);

}  // namespace seq

}  // namespace arcjet::xe
