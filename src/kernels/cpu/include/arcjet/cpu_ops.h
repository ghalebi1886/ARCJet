#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "arcjet/types.h"

namespace arcjet::cpu {

// ============================================================================
// 1. IEEE 754 FP16 Helpers & Quantization Dequantizers (ADR-0002)
// ============================================================================

/// Non-linear 4-bit lookup table shared by GGUF IQ4_NL and IQ4_XS.
inline constexpr int8_t kValuesIQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113,
};

/// Exact IEEE 754 binary16 -> binary32 conversion.
float fp16_to_fp32(uint16_t h) noexcept;

/// Exact IEEE 754 binary32 -> binary16 conversion (round-to-nearest-even).
uint16_t fp32_to_fp16(float f) noexcept;

// --- Row-major GGUF & Engram row dequantizers (zero heap allocation) ---

void dequant_row_fp16(const uint16_t* src, float* dst, size_t n) noexcept;
void dequant_row_q8_0(const uint8_t* src, float* dst, size_t n) noexcept;
void dequant_row_iq4_nl(const uint8_t* src, float* dst, size_t n) noexcept;
void dequant_row_iq4_xs(const uint8_t* src, float* dst, size_t n) noexcept;
void dequant_row_q5_1(const uint8_t* src, float* dst, size_t n) noexcept;
void dequant_row_q4_k(const uint8_t* src, float* dst, size_t n) noexcept;
void dequant_row_q5_k(const uint8_t* src, float* dst, size_t n) noexcept;
void dequant_row_q6_k(const uint8_t* src, float* dst, size_t n) noexcept;
void dequant_row_w4_row128(const uint8_t* src, float* dst, size_t n) noexcept;

/// Dispatch row dequantization for companion `.arcjet-engram` dtypes
/// (IQ4_NL, Q5_1, Q8_0, W4_ROW128, FP32, FP16_XE).
bool dequant_engram_row(ArcjetDType dtype, const uint8_t* src, float* dst,
                        size_t row_dim) noexcept;

/// Exact byte stride of one row for GGUF/Engram row formats.
size_t quant_row_bytes(ArcjetDType dtype, size_t row_dim) noexcept;

// --- Xe-Tile Layout (*_XE) reference packers & dequantizers (ADR-0002) ---
// All *_XE formats pad N to align_up(N, 8) and K to align_up(K, tile_k).

/// VNNI-2 FP16_XE: [N_pad/8, K_pad/16, 8, 8] of u32 (2 fp16 along K per u32).
size_t fp16_xe_bytes(size_t N, size_t K) noexcept;
void pack_fp16_xe(const float* src_nk, uint8_t* dst, size_t N, size_t K) noexcept;
void dequant_fp16_xe(const uint8_t* src, float* dst_nk, size_t N, size_t K) noexcept;

/// VNNI-4 W8_XE / Q8_0_XE: [N_pad/8, K_pad/32, 8, 8] of u32 (int8x4)
/// + SOA fp16 scales [N_pad/8, K_pad/G, 8].
size_t w8_xe_bytes(size_t N, size_t K, size_t group_size) noexcept;
void pack_w8_xe(const int8_t* q_nk, const uint16_t* scales_fp16_ng, uint8_t* dst,
                size_t N, size_t K, size_t group_size) noexcept;
void dequant_w8_xe(const uint8_t* src, float* dst_nk, size_t N, size_t K,
                   size_t group_size) noexcept;

/// Subgroup-8 W4_XE: SG8 coalesced u32 nibbles [N_pad/8, K_pad/32, 4, 8]
/// + SOA fp16 scales [N_pad/8, K_pad/G, 8] + optional SOA fp16 zero-points.
size_t w4_xe_bytes(size_t N, size_t K, size_t group_size, bool has_zero_point) noexcept;
void pack_w4_xe(const uint8_t* q4_nk, const uint16_t* scales_fp16_ng,
                const uint16_t* zp_fp16_ng, uint8_t* dst, size_t N, size_t K,
                size_t group_size) noexcept;
void dequant_w4_xe(const uint8_t* src, float* dst_nk, size_t N, size_t K,
                   size_t group_size, bool has_zero_point,
                   bool scale_word_zp = false) noexcept;

/// Per-row-block (8 rows) plane geometry of a W8_XE / W4_XE matrix. Every plane is
/// row-block-major, so the planes of row-blocks `[nb0, nb0 + n)` are contiguous byte ranges
/// starting at `nb0 * pX_per_nb` inside each plane.
struct XeRowBlockPlanes {
  size_t p1_per_nb = 0;  // weight bytes per row-block
  size_t p2_per_nb = 0;  // scale (and zero-point) bytes per row-block
  size_t p2_offset = 0;  // byte offset of the scale plane
  size_t p3_offset = 0;  // byte offset of the zero-point plane (W4_XE asymmetric only, else 0)
};
XeRowBlockPlanes w8_xe_row_block_planes(size_t N, size_t K, size_t group_size) noexcept;
XeRowBlockPlanes w4_xe_row_block_planes(size_t N, size_t K, size_t group_size,
                                        bool has_zero_point) noexcept;

/// Gather rows of a W8_XE / Q8_0_XE matrix into another W8_XE matrix with the same K / group
/// (row-block re-tiling). `src_p1`/`src_p2` point at source row-block `src_nb0` in the weight /
/// scale planes; `src_rows[i]` (absolute row id, inside the provided chunk) is written to
/// destination row `dst_row0 + i` of the full destination planes `dst_p1`/`dst_p2`.
void gather_w8_xe_rows(const uint8_t* src_p1, const uint8_t* src_p2, size_t src_nb0,
                       const uint32_t* src_rows, size_t count, size_t dst_row0,
                       uint8_t* dst_p1, uint8_t* dst_p2, size_t K, size_t group_size) noexcept;

/// Requantize `nb_count` row-blocks of a W8_XE / Q8_0_XE matrix (`w8_p1`/`w8_p2` point at the
/// chunk's first row-block in the weight/scale planes) into W4_XE planes at the same row-blocks.
/// `w4_p3 == nullptr` -> symmetric `(q - 8) * d` (Q4_0-style signed-max scale); otherwise
/// asymmetric `q * d - zp` (min/max). Used to build the draft vocabulary head at load time.
/// No-op on invalid arguments (null planes, groups not multiples of 32).
void requant_w8_xe_rows_to_w4_xe(const uint8_t* w8_p1, const uint8_t* w8_p2, size_t w8_group,
                                 uint8_t* w4_p1, uint8_t* w4_p2, uint8_t* w4_p3, size_t w4_group,
                                 size_t nb_count, size_t K) noexcept;

/// IQ4_XS_XE: SG8 coalesced u32 nibbles [N_pad/8, K_pad/32, 4, 8]
/// + SOA int8 (ls-32) [N_pad/8, K_pad/32, 8] + SOA fp16 d [N_pad/8, K_pad/256, 8].
size_t iq4_xs_xe_bytes(size_t N, size_t K) noexcept;
void pack_iq4_xs_xe_from_gguf(const uint8_t* gguf_nk, uint8_t* dst, size_t N,
                              size_t K) noexcept;
void dequant_iq4_xs_xe(const uint8_t* src, float* dst_nk, size_t N, size_t K) noexcept;

/// Q4_K_XE: SG8 coalesced u32 nibbles [N_pad/8, K_pad/32, 4, 8]
/// + SOA u16 (sc | m<<8) [N_pad/8, K_pad/32, 8] + SOA u32 (d | dmin<<16) [N_pad/8, K_pad/256, 8].
size_t q4_k_xe_bytes(size_t N, size_t K) noexcept;
void pack_q4_k_xe_from_gguf(const uint8_t* gguf_nk, uint8_t* dst, size_t N,
                            size_t K) noexcept;
void dequant_q4_k_xe(const uint8_t* src, float* dst_nk, size_t N, size_t K) noexcept;

/// Q5_K_XE: SG8 coalesced u32 low-4b [N_pad/8, K_pad/32, 4, 8]
/// + SOA u32 high-1b [N_pad/8, K_pad/32, 8] + SOA u16 (sc | m<<8) + SOA u32 (d | dmin<<16).
size_t q5_k_xe_bytes(size_t N, size_t K) noexcept;
void pack_q5_k_xe_from_gguf(const uint8_t* gguf_nk, uint8_t* dst, size_t N,
                            size_t K) noexcept;
void dequant_q5_k_xe(const uint8_t* src, float* dst_nk, size_t N, size_t K) noexcept;

/// Q6_K_XE: SG8 coalesced u32 low-4b [N_pad/8, K_pad/32, 4, 8]
/// + SG8 coalesced u32 high-2b crumbs [N_pad/8, K_pad/32, 2, 8]
/// + SOA int8 scales [N_pad/8, K_pad/16, 8] + SOA fp16 d [N_pad/8, K_pad/256, 8].
size_t q6_k_xe_bytes(size_t N, size_t K) noexcept;
void pack_q6_k_xe_from_gguf(const uint8_t* gguf_nk, uint8_t* dst, size_t N,
                            size_t K) noexcept;
void dequant_q6_k_xe(const uint8_t* src, float* dst_nk, size_t N, size_t K) noexcept;

/// Generic matrix dequantizer supporting FP32 and all *_XE formats.
bool dequant_matrix(ArcjetDType dtype, const uint8_t* src, float* dst_nk,
                    size_t N, size_t K, size_t group_size = 32,
                    bool has_zero_point = false,
                    bool scale_word_zp = false) noexcept;

// ============================================================================
// 2. Reference Matmul (FP32 & Quantized, Zero Heap Allocation)
// ============================================================================

/// C[M, N] = alpha * (A[M, K] @ B[N, K]^T) + beta * C[M, N]
void gemm_f32_nt(const float* A, const float* B_nk, float* C, size_t M,
                 size_t N, size_t K, float alpha = 1.0f,
                 float beta = 0.0f) noexcept;

/// y[N] = W[N, K] @ x[K]
void gemv_f32_nt(const float* x, const float* W_nk, float* y, size_t N,
                 size_t K) noexcept;

/// Zero-allocation quantized GEMV: y[N] = dequant(W[N, K]) @ x[K].
/// `scratch` must hold at least `N * K` floats for *_XE formats, or `K` floats
/// for row-major GGUF formats (IQ4_NL, Q5_1, Q8_0, W4_ROW128).
bool gemv_quant_nt(ArcjetDType dtype, const float* x, const uint8_t* W_quant,
                   float* y, size_t N, size_t K, float* scratch,
                   size_t group_size = 32, bool has_zero_point = false) noexcept;

// ============================================================================
// 3. Elementwise, RMSNorm, Grouped RMSNorm & 4-Stream Hyper-Connection
// ============================================================================

inline float sigmoid_f32(float x) noexcept {
  return 1.0f / (1.0f + std::exp(-x));
}

inline float silu_f32(float x) noexcept {
  return x * sigmoid_f32(x);
}

inline float softplus_f32(float x) noexcept {
  return (x > 20.0f) ? x : std::log1p(std::exp(x));
}

/// Single-vector RMSNorm in FP32: out[i] = x[i] / sqrt(mean(x^2) + eps) * w[i].
/// If `w == nullptr`, scales by 1.0f.
void rms_norm(const float* x, const float* w, float* out, size_t dim,
              float eps = 1e-6f) noexcept;

/// Grouped RMSNorm over `num_groups` contiguous vectors of length `group_dim`.
/// `w` has shape `[num_groups, group_dim]` (per-group weights).
void grouped_rms_norm(const float* x, const float* w, float* out,
                      size_t num_groups, size_t group_dim,
                      float eps = 1e-6f) noexcept;

/// Initialize `hc_count` residual streams by repeating `tok_embd[T, hidden_size]`
/// into `res_hc[T, hc_count, hidden_size]`.
void hc_init(const float* tok_embd, float* res_hc, size_t T, size_t hc_count,
             size_t hidden_size) noexcept;

/// Required float scratch elements for `hc_mix` (zero heap allocation).
inline constexpr size_t hc_mix_scratch_floats(size_t hc_count,
                                              size_t hidden_size,
                                              size_t hc_lowrank) noexcept {
  return 2 * hc_count * hidden_size + hc_lowrank;
}

/// 4-stream Hyper-Connection pre-mix (spec.md §5.3).
/// If `w_inject == nullptr`, skips injection weight computation (final head collapse).
void hc_mix(const float* res_hc, const float* w_norm, const float* w_down,
            const float* w_up, const float* w_inject, float* mixed_out,
            float* inject_out, float* scratch, size_t T, size_t hc_count,
            size_t hidden_size, size_t hc_lowrank, float eps = 1e-6f) noexcept;

/// 4-stream Hyper-Connection post-combine (spec.md §5.3):
/// res_hc[t, s, d] += y[t, d] * (2.0 * sigmoid(inject[t, s])).
void hc_combine(float* res_hc, const float* y, const float* inject, size_t T,
                size_t hc_count, size_t hidden_size) noexcept;

/// Ticket 20 — CPU mirror of the FUSED Hyper-Connection prefill chain
/// (xe::hc::prefill_mix): [optional combine] + grouped RMSNorm in a single
/// pass over each stream row, down projection with the SiLU/inject split fused
/// into its epilogue, up projection with the sigmoid gate + stream mix fused
/// into its epilogue.
///
/// Bit-exactness contract: this function must produce BIT-IDENTICAL output to
/// `hc_combine` followed by `hc_mix` for every input. It therefore keeps the
/// sum-of-squares accumulation order of `rms_norm`, the `dst += y * scale`
/// combine expression of `hc_combine`, and the `acc += x * sigmoid(gate)`
/// stream-mix order of `hc_mix`. The GPU kernels keep the same partitions.
void hc_mix_fused(float* res_hc, const float* y, const float* inject_in,
                  const float* w_norm, const float* w_down, const float* w_up,
                  const float* w_inject, float* mixed_out, float* inject_out,
                  float* scratch, size_t T, size_t hc_count, size_t hidden_size,
                  size_t hc_lowrank, float eps = 1e-6f) noexcept;

/// CPU mirror of the per-token INT8 activation encode used by the HC down GEMM
/// (`prep_a_f32_to_i8_row` / `hc_norm_encode_f4_kernel`):
/// `scale = rmax * (1/127)`, `q = sat_rte(x * (127 / rmax))`, `rmax` = max |x|.
///
/// The scale comes from a max-of-abs reduction, which is exact and
/// order-independent; that is why fusing the encode into the norm kernel
/// (which uses a different thread partition than `prep_a_f32_to_i8_row`) cannot
/// change a single bit of `out` or `*scale_out`.
void hc_encode_row_i8(const float* x, size_t n, int8_t* out, float* scale_out) noexcept;


// ============================================================================
// 4. Layer-2 Engram (PLE) (spec.md §5.4)
// ============================================================================

/// Build n-gram context window ctx[0..ngram_size-1] at position `pos`,
/// truncating backward at `eos_token_id` (248044).
void engram_build_context(const uint32_t* tokens, size_t pos,
                          uint32_t eos_token_id, uint32_t* ctx_out,
                          size_t ngram_size) noexcept;

/// Compute Engram table row indices for all `(ngram_size - 1) * heads_per_ngram`
/// heads using XOR-multiply hashing:
///   mixed_n = XOR_{j=0..n-1} (uint64(ctx[j]) * multipliers[j])
///   row[h]  = (mixed_n % head_vocab_sizes[h]) + head_offsets[h]
void engram_hash_heads(const uint32_t* ctx, const uint64_t* multipliers,
                       const uint64_t* head_vocab_sizes,
                       const uint64_t* head_offsets, uint64_t* row_ids_out,
                       size_t ngram_size, size_t heads_per_ngram) noexcept;

/// Gather and dequantize `total_heads` rows of width `row_dim` from a row-major
/// Engram table into `emb_out[total_heads * row_dim]`.
bool engram_gather_rows(ArcjetDType row_dtype, const uint8_t* table_data,
                        size_t row_byte_stride, size_t row_dim,
                        const uint64_t* row_ids, size_t total_heads,
                        float* emb_out) noexcept;

/// Required float scratch elements for `engram_apply` (zero heap allocation).
inline constexpr size_t engram_apply_scratch_floats(size_t hc_count,
                                                    size_t hidden_size) noexcept {
  // key, key_n, query_n, gated, normed (5 * flat) + value (hidden_size)
  return 5 * hc_count * hidden_size + hidden_size;
}

/// Apply Layer-2 Engram (PLE) gating and depthwise causal dilated conv1d
/// (`kernel_size=4, dilation=3`) in place on `res_hc[T, hc_count, hidden_size]`.
/// `conv_state` is a FP32 ring buffer of size `((kernel_size - 1) * dilation) * hc_count * hidden_size`.
/// `w_conv` has shape `[hc_count * hidden_size, kernel_size]` in GGUF/PyTorch
/// `[oldest..newest]` tap order (`wc[0]` = `t - (kernel_size - 1) * dilation`,
/// `wc[kernel_size - 1]` = current token `t`).
void engram_apply(float* res_hc, const float* emb, const float* w_ple_key,
                  const float* w_ple_value, const float* w_norm_key,
                  const float* w_norm_query, const float* w_norm_conv,
                  const float* w_conv, float* conv_state, size_t& conv_pos,
                  float* scratch, size_t T, size_t hc_count, size_t hidden_size,
                  size_t ple_embed_dim, size_t kernel_size = 4,
                  size_t dilation = 3, float eps = 1e-6f) noexcept;

// ============================================================================
// 5. Gated DeltaNet (spec.md §5.5)
// ============================================================================

/// Exact per-head L2 norm: x / sqrt(sum_i x_i^2 + eps) (NOT RMSNorm).
void gdn_l2_norm(const float* x, float* out, size_t num_heads, size_t head_dim,
                 float eps = 1e-6f) noexcept;

/// Depthwise causal conv1d (dilation=1) + SiLU over `T` tokens of `channels`.
/// `conv_state` is a FP32 ring buffer of size `(kernel_size - 1) * channels`.
/// `w_conv` has shape `[channels, kernel_size]` in GGUF/PyTorch `[oldest..newest]`
/// tap order (`wc[0]` = `t - (kernel_size - 1)`, `wc[kernel_size - 1]` = current token `t`).
void causal_conv1d_silu(const float* x, const float* w_conv, float* out,
                        float* conv_state, size_t& conv_pos, size_t T,
                        size_t channels, size_t kernel_size = 4) noexcept;

/// Sequential recurrent Gated DeltaNet with cyclic head broadcast `h_k = h_v % num_k_heads`.
/// `state`: `[num_v_heads, head_k_dim, head_v_dim]` FP32 (updated in-place).
/// `scratch`: at least `head_v_dim` floats (zero heap allocation).
void deltanet_recurrent(const float* q, const float* k, const float* v,
                        const float* g_d, const float* beta, float* state,
                        float* out, float* scratch, size_t T,
                        size_t num_k_heads, size_t head_k_dim,
                        size_t num_v_heads, size_t head_v_dim) noexcept;

/// Required float scratch elements for `deltanet_chunkwise`.
inline constexpr size_t deltanet_chunkwise_scratch_floats(size_t chunk_size,
                                                          size_t head_v_dim) noexcept {
  return chunk_size * chunk_size + chunk_size * head_v_dim + chunk_size;
}

/// Algebraically equivalent chunkwise Gated DeltaNet prefill (`chunk_size = 64` default).
/// Matches `deltanet_recurrent` within `<= 1e-5` max abs diff over arbitrary T.
void deltanet_chunkwise(const float* q, const float* k, const float* v,
                        const float* g_d, const float* beta, float* state,
                        float* out, float* scratch, size_t T,
                        size_t num_k_heads, size_t head_k_dim,
                        size_t num_v_heads, size_t head_v_dim,
                        size_t chunk_size = 64) noexcept;

/// Gated RMSNorm (`build_norm_gated`): per v-head RMSNorm(o, ssm_norm, eps) * silu(z).
void deltanet_norm_gated(const float* o, const float* ssm_norm, const float* z,
                         float* out, size_t T, size_t num_v_heads,
                         size_t head_v_dim, float eps = 1e-6f) noexcept;

/// Weights for one Gated DeltaNet layer (all FP32 row-major `[out, in]`).
struct DeltaNetWeights {
  const float* w_in_qkv = nullptr;  // [conv_channels, hidden_size]
  const float* w_in_z = nullptr;    // [num_v_heads * head_v_dim, hidden_size]
  const float* w_in_a = nullptr;    // [num_v_heads, hidden_size]
  const float* w_in_b = nullptr;    // [num_v_heads, hidden_size]
  const float* dt_bias = nullptr;   // [num_v_heads]
  const float* ssm_a = nullptr;     // [num_v_heads] (precomputed -exp(A_log))
  const float* w_conv = nullptr;    // [conv_channels, conv_kernel]
  const float* ssm_norm = nullptr;  // [head_v_dim]
  const float* w_out = nullptr;     // [hidden_size, num_v_heads * head_v_dim]
};

/// Required float scratch elements for `deltanet_forward` (per-token decode T=1 uses zero heap).
size_t deltanet_forward_scratch_floats(size_t T, size_t num_k_heads,
                                       size_t head_k_dim, size_t num_v_heads,
                                       size_t head_v_dim,
                                       bool use_chunkwise = false,
                                       size_t chunk_size = 64) noexcept;

/// Full Gated DeltaNet block forward pass (`T=1` decode or `T>1` prefill).
void deltanet_forward(const float* x, const DeltaNetWeights& w,
                      float* conv_state, size_t& conv_pos, float* ssm_state,
                      float* y_out, float* scratch, size_t T,
                      size_t hidden_size, size_t num_k_heads, size_t head_k_dim,
                      size_t num_v_heads, size_t head_v_dim,
                      size_t conv_kernel = 4, float eps = 1e-6f,
                      bool use_chunkwise = false,
                      size_t chunk_size = 64) noexcept;

// ============================================================================
// 6. Qwen Sparse Attention (QSA), QSA Indexer & Partial Interleaved M-RoPE
// ============================================================================

/// Partial interleaved M-RoPE in-place on `x[num_heads, head_dim]`.
/// Only dims `[0, rotary_dim)` are rotated; dims `[rotary_dim, head_dim)` are untouched.
void apply_partial_mrope_interleaved(
    float* x, size_t num_heads, size_t head_dim, size_t rotary_dim,
    uint32_t pos_t, uint32_t pos_h, uint32_t pos_w, float rope_theta,
    const std::array<uint32_t, 3>& mrope_section) noexcept;

/// Compute QSA Indexer pool scores and select top `min(n_pool, budget / kpool)`
/// blocks plus up to `kpool - 1` incomplete tail tokens.
/// Writes `1` (selected & causal) or `0` (masked) into `visible_mask[seq_len]`.
/// `scores_scratch`: `n_pool` floats; `idx_scratch`: `n_pool` uint32_t (zero heap alloc).
/// Returns number of selected token positions.
size_t qsa_indexer_select(const float* q_idx, const float* k_pool_cache,
                          size_t indexer_n_heads, size_t indexer_head_dim,
                          size_t seq_len, uint32_t query_pos,
                          size_t kpool, size_t indexer_budget,
                          float* scores_scratch, uint32_t* idx_scratch,
                          uint8_t* visible_mask) noexcept;

/// Weights for one QSA layer (all FP32 row-major `[out, in]`).
struct QsaWeights {
  const float* wq = nullptr;            // [num_q_heads * head_dim * 2, hidden_size] ([Q|gate] per head)
  const float* wk = nullptr;            // [num_kv_heads * head_dim, hidden_size]
  const float* wv = nullptr;            // [num_kv_heads * head_dim, hidden_size]
  const float* wo = nullptr;            // [hidden_size, num_q_heads * head_dim]
  const float* q_norm = nullptr;        // [head_dim]
  const float* k_norm = nullptr;        // [head_dim]
  const float* index_q_proj = nullptr;  // [indexer_n_heads * indexer_head_dim, hidden_size]
  const float* index_k_proj = nullptr;  // [indexer_head_dim, hidden_size]
  const float* index_q_norm = nullptr;  // [indexer_head_dim]
  const float* index_k_norm = nullptr;  // [indexer_head_dim]
};

/// Mutable KV + QSA Indexer cache for one QSA layer.
struct QsaCache {
  float* k_cache = nullptr;       // [max_seq_len, num_kv_heads * head_dim]
  float* v_cache = nullptr;       // [max_seq_len, num_kv_heads * head_dim]
  float* idx_k_raw = nullptr;     // [max_seq_len, indexer_head_dim]
  float* idx_k_pool = nullptr;    // [max_seq_len / kpool, indexer_head_dim]
  size_t seq_len = 0;             // current valid cached sequence length
};

/// Required float scratch elements for `qsa_forward`.
size_t qsa_forward_scratch_floats(size_t T, size_t max_seq_len,
                                  size_t num_q_heads, size_t num_kv_heads,
                                  size_t head_dim, size_t indexer_n_heads,
                                  size_t indexer_head_dim,
                                  size_t kpool = 4) noexcept;

/// Full QSA forward pass (`T=1` decode or `T>1` prefill) with QSA Indexer,
/// partial interleaved M-RoPE, GQA causal attention, and sigmoid output gate.
/// `idx_scratch`: at least `max_seq_len / kpool` uint32_t; `mask_scratch`: at least `max_seq_len` uint8_t.
void qsa_forward(const float* x, const QsaWeights& w, QsaCache& cache,
                 float* y_out, float* float_scratch, uint32_t* idx_scratch,
                 uint8_t* mask_scratch, size_t T, size_t hidden_size,
                 size_t num_q_heads, size_t num_kv_heads, size_t head_dim,
                 size_t rotary_dim, float rope_theta,
                 const std::array<uint32_t, 3>& mrope_section,
                 size_t indexer_n_heads, size_t indexer_head_dim,
                 size_t kpool = 4, size_t indexer_budget = 2048,
                 float eps = 1e-6f) noexcept;

// ============================================================================
// 7. MoE / Shared Expert (spec.md §5.7)
// ============================================================================

/// Full softmax over `num_experts` -> top-k selection -> weight renormalization
/// so `sum(expert_weights_out[0..top_k-1]) == 1.0`. Zero heap allocation.
void moe_router_topk_softmax(const float* router_logits, size_t num_experts,
                             size_t top_k, uint32_t* expert_ids_out,
                             float* expert_weights_out, float* probs_scratch,
                             uint32_t* idx_scratch) noexcept;

/// Weights for one MoE + Shared Expert layer (all FP32 row-major `[out, in]`).
struct MoeWeights {
  const float* w_router = nullptr;       // [num_experts, hidden_size]
  // Contiguous arrays across `num_experts`:
  // expert e starts at e * moe_intermediate * hidden_size
  const float* w_exp_gate = nullptr;     // [num_experts, moe_intermediate, hidden_size]
  const float* w_exp_up = nullptr;       // [num_experts, moe_intermediate, hidden_size]
  const float* w_exp_down = nullptr;     // [num_experts, hidden_size, moe_intermediate]
  // Shared expert:
  const float* w_sh_gate_scalar = nullptr;  // [hidden_size] (scalar sigmoid gate per token)
  const float* w_sh_gate = nullptr;         // [shared_intermediate, hidden_size]
  const float* w_sh_up = nullptr;           // [shared_intermediate, hidden_size]
  const float* w_sh_down = nullptr;         // [hidden_size, shared_intermediate]
};

/// Required float scratch elements for `moe_shared_expert_forward`.
size_t moe_forward_scratch_floats(size_t num_experts, size_t top_k,
                                  size_t hidden_size, size_t moe_intermediate,
                                  size_t shared_intermediate) noexcept;

/// Full MoE (softmax top-k renorm) + scalar-sigmoid-gated Shared Expert forward.
/// `idx_scratch`: at least `num_experts + top_k` uint32_t. Zero heap allocation.
void moe_shared_expert_forward(const float* x, const MoeWeights& w,
                               float* y_out, float* float_scratch,
                               uint32_t* idx_scratch, size_t T,
                               size_t hidden_size, size_t num_experts,
                               size_t top_k, size_t moe_intermediate,
                               size_t shared_intermediate) noexcept;

// ============================================================================
// 8. 1-Layer MTP Head & Configurable Mini-Qwen4 Reference Forward (spec.md §5.8)
// ============================================================================

/// Hyper-Connection weights for one sub-block (or final head when `w_inject == nullptr`).
struct HcWeights {
  const float* w_norm = nullptr;    // [hc_count, hidden_size]
  const float* w_down = nullptr;    // [hc_lowrank, hc_count * hidden_size]
  const float* w_up = nullptr;      // [hc_count * hidden_size, hc_lowrank]
  const float* w_inject = nullptr;  // [hc_count, hc_count * hidden_size] or nullptr
};

/// Weights for the 1-layer MTP Head (spec.md §5.8).
struct MtpWeights {
  const float* w_e_norm = nullptr;    // [hidden_size]
  const float* w_h_norm = nullptr;    // [hc_count, hidden_size]
  const float* w_eh_proj = nullptr;   // [hidden_size, 2 * hidden_size]
  HcWeights hc_attn;
  QsaWeights qsa;
  HcWeights hc_ffn;
  MoeWeights moe;
  HcWeights hc_head;                  // w_inject == nullptr
};

/// Runtime-configurable Qwen4 model hyperparameters (defaults to Qwen4Config).
struct Qwen4RefConfig {
  uint32_t num_hidden_layers = Qwen4Config::num_hidden_layers;
  uint32_t hidden_size = Qwen4Config::hidden_size;
  uint32_t vocab_size = Qwen4Config::vocab_size;
  float rms_norm_eps = Qwen4Config::rms_norm_eps;
  uint32_t full_attention_interval = Qwen4Config::full_attention_interval;

  uint32_t hc_count = Qwen4Config::hc_count;
  uint32_t hc_lowrank = Qwen4Config::hc_lowrank;

  uint32_t ple_layer_id = Qwen4Config::ple_layer_id;
  uint32_t ple_ngram_size = Qwen4Config::ple_ngram_size;
  uint32_t ple_heads_per_ngram = Qwen4Config::ple_heads_per_ngram;
  uint32_t ple_row_dim = Qwen4Config::ple_row_dim;
  uint32_t ple_conv_kernel = Qwen4Config::ple_conv_kernel_size;
  uint32_t ple_dilation = Qwen4Config::ple_dilation;
  uint32_t eos_token_id = Qwen4Config::eos_token_id;

  uint32_t deltanet_num_k_heads = Qwen4Config::deltanet_num_k_heads;
  uint32_t deltanet_head_k_dim = Qwen4Config::deltanet_head_k_dim;
  uint32_t deltanet_num_v_heads = Qwen4Config::deltanet_num_v_heads;
  uint32_t deltanet_head_v_dim = Qwen4Config::deltanet_head_v_dim;
  uint32_t deltanet_conv_kernel = Qwen4Config::deltanet_conv_kernel;

  uint32_t qsa_num_attention_heads = Qwen4Config::qsa_num_attention_heads;
  uint32_t qsa_num_kv_heads = Qwen4Config::qsa_num_kv_heads;
  uint32_t qsa_head_dim = Qwen4Config::qsa_head_dim;
  uint32_t qsa_rotary_dim = Qwen4Config::qsa_rotary_dim;
  float qsa_rope_theta = Qwen4Config::qsa_rope_theta;
  std::array<uint32_t, 3> qsa_mrope_section = Qwen4Config::qsa_mrope_section;

  uint32_t indexer_budget = Qwen4Config::indexer_budget;
  uint32_t indexer_compress_ratio = Qwen4Config::indexer_compress_ratio;
  uint32_t indexer_head_dim = Qwen4Config::indexer_head_dim;
  uint32_t indexer_n_heads = Qwen4Config::indexer_n_heads;

  uint32_t num_experts = Qwen4Config::num_experts;
  uint32_t num_experts_per_tok = Qwen4Config::num_experts_per_tok;
  uint32_t moe_intermediate_size = Qwen4Config::moe_intermediate_size;
  uint32_t shared_expert_intermediate_size = Qwen4Config::shared_expert_intermediate_size;

  bool is_qsa_layer(uint32_t l) const noexcept {
    return (l % full_attention_interval) == (full_attention_interval - 1);
  }
};

/// 1-layer MTP Head forward pass: takes `tok_embd[T, hidden_size]` and Backbone
/// `h_backbone[T, hc_count, hidden_size]`, writes updated `res_hc_mtp_out` and `logits_out`.
void mtp_forward(const Qwen4RefConfig& cfg, const MtpWeights& w,
                 const float* w_lm_head, const float* tok_embd,
                 const float* h_backbone, QsaCache& mtp_qsa_cache,
                 float* res_hc_mtp_out, float* logits_out,
                 float* float_scratch, uint32_t* idx_scratch,
                 uint8_t* mask_scratch, size_t T, size_t max_seq_len) noexcept;

/// Required float scratch elements for `mtp_forward`.
size_t mtp_forward_scratch_floats(const Qwen4RefConfig& cfg, size_t T,
                                  size_t max_seq_len) noexcept;

/// Layer-2 Engram (PLE) weights + table pointers.
struct EngramWeights {
  ArcjetDType row_dtype = ArcjetDType::FP32;
  const uint8_t* table_data = nullptr;
  size_t row_byte_stride = 0;
  const uint64_t* multipliers = nullptr;
  const uint64_t* head_vocab_sizes = nullptr;
  const uint64_t* head_offsets = nullptr;
  const float* w_ple_key = nullptr;
  const float* w_ple_value = nullptr;
  const float* w_norm_key = nullptr;
  const float* w_norm_query = nullptr;
  const float* w_norm_conv = nullptr;
  const float* w_conv = nullptr;
};

/// Per-layer weights for Backbone reference forward.
struct Qwen4RefLayerWeights {
  HcWeights hc_attn;
  DeltaNetWeights deltanet;  // used when !cfg.is_qsa_layer(l)
  QsaWeights qsa;            // used when cfg.is_qsa_layer(l)
  HcWeights hc_ffn;
  MoeWeights moe;
};

/// Full Backbone weights for `qwen4_ref_forward`.
struct Qwen4RefModelWeights {
  const float* tok_embd = nullptr;             // [vocab_size, hidden_size]
  const Qwen4RefLayerWeights* layers = nullptr; // [num_hidden_layers]
  const EngramWeights* engram = nullptr;       // optional (applied at cfg.ple_layer_id if non-null)
  HcWeights hc_head;                           // w_inject == nullptr
  const float* w_lm_head = nullptr;            // [vocab_size, hidden_size]
};

/// Per-layer mutable state for Backbone reference forward.
struct Qwen4RefLayerState {
  float* dn_conv_state = nullptr;
  size_t dn_conv_pos = 0;
  float* dn_ssm_state = nullptr;
  QsaCache qsa_cache;
};

/// Mutable sequence state for `qwen4_ref_forward` (caller-owned buffers, zero heap alloc in decode).
struct Qwen4RefState {
  Qwen4RefLayerState* layers = nullptr;  // [num_hidden_layers]
  float* engram_conv_state = nullptr;
  size_t engram_conv_pos = 0;
  uint32_t* token_history = nullptr;     // [max_seq_len]
  size_t seq_len = 0;
};

/// Required float scratch elements for `qwen4_ref_forward`.
size_t qwen4_ref_forward_scratch_floats(const Qwen4RefConfig& cfg, size_t T,
                                        size_t max_seq_len,
                                        bool use_chunkwise_deltanet = false) noexcept;

/// Full Backbone forward pass (`T=1` decode or `T>1` prefill).
/// Writes `logits_out[T, vocab_size]` and optionally `res_hc_out[T, hc_count, hidden_size]`.
void qwen4_ref_forward(const Qwen4RefConfig& cfg,
                       const Qwen4RefModelWeights& w, Qwen4RefState& state,
                       const uint32_t* tokens, size_t T, size_t max_seq_len,
                       float* logits_out, float* res_hc_out,
                       float* float_scratch, uint32_t* idx_scratch,
                       uint8_t* mask_scratch,
                       bool use_chunkwise_deltanet = false) noexcept;

}  // namespace arcjet::cpu
