#pragma once

#include <cstdint>

#include "arcjet/types.h"
#include "arcjet/xe_dispatch.h"
#include "xe_dense_w8_dpas.h"

namespace arcjet::xe::mtp {

/// Preload AOT MTP speculative decoding & expert-union kernels into `exec.modules`.
Result<void> init(const XeExecContext& exec);

/// Device scratchpad views for GPU-side expert-union MoE deduplication (including v1.9 dual-tier).
struct ExpertUnionScratch {
  uint32_t* unique_expert_ids_dev = nullptr;    // [max_pairs]
  uint32_t* unique_pair_offsets_dev = nullptr;  // [max_pairs]
  uint32_t* unique_pair_counts_dev = nullptr;   // [max_pairs]
  uint32_t* sorted_token_ids_dev = nullptr;     // [max_pairs]
  uint32_t* inv_pair_pos_dev = nullptr;         // [max_pairs]
  uint32_t* num_unique_dev = nullptr;           // [1]
  float* mid_buf_dev = nullptr;                 // [max_pairs * intermediate_size]
  float* exp_out_buf_dev = nullptr;             // [max(max_pairs, 4*min(max_M,7)*top_k) * hidden_size]
  float* budgeted_weights_dev = nullptr;        // [max_pairs] (MoE-Spec re-normalized weights)
  // v1.9 dual-tier MoE partition tables (populated on GPU with 0 host sync):
  uint32_t* sparse_expert_ids_dev = nullptr;    // [max_pairs] active experts with cnt <= threshold
  uint32_t* sparse_pair_offsets_dev = nullptr;  // [max_pairs]
  uint32_t* sparse_pair_counts_dev = nullptr;   // [max_pairs]
  uint32_t* num_sparse_dev = nullptr;           // [1]
  uint32_t* dense_expert_ids_dev = nullptr;     // [max_pairs] active experts with cnt > threshold
  uint32_t* dense_pair_offsets_dev = nullptr;   // [max_pairs]
  uint32_t* dense_pair_counts_dev = nullptr;    // [max_pairs]
  uint32_t* num_dense_dev = nullptr;            // [1]
};

/// Compute required `USM_Device` byte size for `ExpertUnionScratch`.
uint64_t expert_union_scratch_bytes(uint32_t max_M,
                                    uint32_t top_k,
                                    uint32_t num_experts,
                                    uint32_t hidden_size,
                                    uint32_t intermediate_size) noexcept;

/// Bind pointers inside a pre-allocated `USM_Device` scratch buffer.
void bind_expert_union_scratch(void* base_dev,
                               uint32_t max_M,
                               uint32_t top_k,
                               uint32_t num_experts,
                               uint32_t hidden_size,
                               uint32_t intermediate_size,
                               ExpertUnionScratch& out) noexcept;

/// Small-M (`M = 1..5`) SLM-cached coalesced SG=8 quantized matmul:
/// `C[M, N] = A[M, K] @ dequant(W[N, K])^T`.
/// Reads `W` ONCE from LPDDR5X across all `M` tokens (eliminates `M < 8` naive GEMM fallback).
Result<void> small_m_matmul_f32(const XeExecContext& exec,
                                const QuantMatrixView& W,
                                const float* A_dev,
                                float* C_dev,
                                uint32_t M);

/// Wide-M (`M > 5`) variant of `small_m_matmul_f32` for the speculative copy-block verify
/// (Ticket 25). Quantized weights: ONE launch, weights read from DRAM once, rows processed in
/// chunks of 5 inside each work-group; the result is bit-identical to `small_m_matmul_f32`'s
/// host-chunked path (same geometry, same chunk sizes). `M <= 5` and FP32 weights delegate to
/// `small_m_matmul_f32` (the FP32 router stays host-chunked). Honors `exec.auto_barrier` on the
/// final launch exactly like `small_m_matmul_f32`.
Result<void> small_m_matmul_wide_f32(const XeExecContext& exec,
                                     const QuantMatrixView& W,
                                     const float* A_dev,
                                     float* C_dev,
                                     uint32_t M);

/// v1.8 T04 Review 1: Explicit SIMT-only `small_m_matmul` entry points that NEVER re-read
/// `ARCJET_MTP_XMX_VERIFY` from process env to hijack into `xmx_verify_matmul_f32`.
Result<void> small_m_matmul_simt_f32(const XeExecContext& exec,
                                     const QuantMatrixView& W,
                                     const float* A_dev,
                                     float* C_dev,
                                     uint32_t M);
Result<void> small_m_matmul_wide_simt_f32(const XeExecContext& exec,
                                          const QuantMatrixView& W,
                                          const float* A_dev,
                                          float* C_dev,
                                          uint32_t M);
bool small_m_should_hijack_xmx(const QuantMatrixView& W,
                               uint32_t M,
                               bool allow_xmx_verify) noexcept;

/// Legacy env parser for `ARCJET_T34_MOE_EU_V2` (retained for host env-parser unit tests).
/// The V2 W4_XE SIMT kernels were removed in v2.0 spill cleanup; `moe_eu_select_w4_route` always
/// sets `use_v2 = false` and routes `ARCJET_MTP_EU_V4=0` fallback to V3 (or fails explicitly with
/// `ErrorCode::UNSUPPORTED` if V3 is also disabled).
bool moe_eu_v2_enabled() noexcept;

/// Returns true when the T38 single-pass 256B `W4_XE` expert-union V3 kernel path is enabled.
/// Enabled by default (`ARCJET_T38_MOE_EU_V3=1`); when `ARCJET_MTP_EU_V4=0` and V3 is also
/// disabled (`0`), `W4_XE` SIMT expert-union returns `ErrorCode::UNSUPPORTED` explicitly.
bool moe_eu_v3_enabled() noexcept;

/// Returns true when the T48 low-SLM (`<= 2 KiB`) compile-time BM-specialized `W4_XE`
/// expert-union V4 kernel path is enabled. V4 kernels are BM=1..4 (zero GRF spills).
/// Enabled by default (`ARCJET_MTP_EU_V4=1`); set `ARCJET_MTP_EU_V4=0` to fall back to V3.
bool moe_eu_v4_enabled() noexcept;

/// Ticket 04 (v15): request a single-pass weight read across all M=5 pairs of an expert
/// (default). This only has an effect on the LEGACY non-V4 fallback path, where `m_chunk` is a
/// real kernel argument of the V3 expert-union kernels (`ARCJET_MTP_EU_V4=0`). Since Ticket 02
/// (v17) the default route is the BM<=4 V4 kernel, whose expert loop always chunks token pairs
/// 4+1 internally and takes no `m_chunk` argument, so this flag is INERT while V4 is enabled: it
/// still changes the reported `MoeEuW4Route::m_chunk` (5 vs 4) but not the dispatched work. Set
/// `ARCJET_MTP_EU_M5_SINGLE=0` to restore the legacy 4+1 split for the V3 fallback.
bool moe_eu_m5_single_enabled() noexcept;

/// Ticket 11 (v15) + Ticket 02 (v17) + v2.0 spill cleanup: resolved W4_XE expert-union kernel
/// route for one `moe_swiglu_expert_union` call. V4 kernels are compiled BM<=4 to stay spill-free
/// and chunk any token list in groups of 4 inside the kernel, so any M routes to V4 while it is
/// enabled; V3 is the sole `ARCJET_MTP_EU_V4=0` fallback (`use_v2` is always `false`).
struct MoeEuW4Route {
  bool use_v4;
  bool use_v3;
  bool use_v2;
  uint32_t m_chunk;
};

/// Pure routing helper used by `moe_swiglu_expert_union` and host tests.
MoeEuW4Route moe_eu_select_w4_route(uint32_t M, bool v4_enabled, bool v2_enabled, bool v3_enabled,
                                    bool m5_single_enabled) noexcept;

/// Ticket 12 (v15): true when `W` is a W4_XE matrix with group_size >= 64 (gs_shift != 0) and
/// no zero point, so host dispatch must select the dedicated `_g128` kernel entry points
/// (expert-union V3/V4 and draft multi-matrix GEMV).
bool w4_g128_kernels_selected(const QuantMatrixView& W) noexcept;

/// Opt-in MoE-Spec / AcceptMoE unique-expert budget from `ARCJET_MOE_SPEC_BUDGET`
/// (`0` = disabled/exact default; root row 0 always retains 100% of its exact top-K experts).
uint32_t moe_spec_budget_from_env() noexcept;

/// v1.8 T04: Standalone GPU expert-union builder with `APEX_FLOW` ascending expert-ID /
/// physical memory-address (`e * expert_stride_bytes`) ordering across up to 512 experts.
/// Populates `scratch.{unique_expert_ids_dev,unique_pair_offsets_dev,unique_pair_counts_dev,
/// sorted_token_ids_dev,inv_pair_pos_dev,num_unique_dev}` (and `budgeted_weights_dev` when
/// `max_unique_experts > 0`). Zero numerical change vs. full union when `max_unique_experts == 0`.
Result<void> moe_build_expert_union(const XeExecContext& exec,
                                    const uint32_t* expert_ids_dev,
                                    const float* expert_weights_dev,
                                    uint32_t M,
                                    uint32_t top_k,
                                    uint32_t num_experts,
                                    const ExpertUnionScratch& scratch,
                                    uint32_t max_unique_experts = 0u,
                                    const float* row_weights_dev = nullptr);

/// Final expert-union stage: weighted sum of each row's `top_k` per-pair outputs into `y_out_dev[M, D]`.
Result<void> moe_expert_union_reduce(const XeExecContext& exec,
                                     const float* exp_out_buf_dev,
                                     const float* reduce_weights_dev,
                                     const uint32_t* inv_pair_pos_dev,
                                     float* y_out_dev,
                                     uint32_t M,
                                     uint32_t top_k,
                                     uint32_t hidden_size);

/// Deduplicated batched MoE SwiGLU for speculative verification (`M = K + 1` tokens).
/// Builds the unique active expert table on GPU (0 CPU sync) in ascending physical memory-address
/// order, reads each unique expert's `W_gate`, `W_up`, and `W_down` weights ONCE from LPDDR5X
/// across all tokens sharing that expert (chunked `4+r` in `V4` for `0` GRF spills), and performs
/// deterministic atomic-free weighted reduction into `y_out_dev[M, D]`.
/// When `i_active > 0` (`i_active <= W_gate_exps.rows`, e.g. `I_gpu = 320` paired with
/// `CpuMoeWorker`'s `I_cpu = 192`), evaluates only intermediate channels `[0, i_active)`.
Result<void> moe_swiglu_expert_union(const XeExecContext& exec,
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

// ----------------------------------------------------------------------------
// v1.9 T04: Exact Dual-Tier M = 1..16 MoE Routed Expert Union
//   - Active experts with `1 <= cnt <= 7` -> single-pass coalesced SG=8 SIMT
//   - Active experts with `cnt >= 8`      -> SG=8 XMX `dpas` (`8x8x16`)
//   - Exact conservation (`num_sparse + num_dense == num_unique`, 0 dropped experts)
//   - Zero host sync; gated by `ARCJET_MOE_DUAL_TIER` (default ON)
// ----------------------------------------------------------------------------
inline constexpr uint32_t kMoeDualTierDefaultSparseMaxCnt = 7u;
inline constexpr uint32_t kMoeDualTierMinM = 5u;
inline constexpr uint32_t kMoeDualTierMaxM = 16u;

/// Returns true when v1.9 dual-tier MoE dispatch (`ARCJET_MOE_DUAL_TIER`, default ON) is enabled.
/// Set `ARCJET_MOE_DUAL_TIER=0|false|off` to fall back to pure SIMT union for live A/B testing.
bool moe_dual_tier_enabled() noexcept;

/// Resolved host dispatch plan for `moe_swiglu_expert_union_dual_tier`.
struct MoeDualTierPlan {
  bool use_dual_tier = false;
  uint32_t split_threshold = kMoeDualTierDefaultSparseMaxCnt;
  uint32_t max_pairs = 0u;
  uint32_t max_sparse_launch = 0u;
  uint32_t max_dense_launch = 0u;
  bool dense_gu_is_w4 = false;
  bool dense_dn_is_w4 = false;
};

/// Pure host planner for exact dual-tier `M = 1..16` MoE dispatch.
/// Strictly exact (never drops experts): disables dual-tier cleanly when `dual_tier_enabled == false`,
/// `M < 5 || M > 16`, `M <= split_threshold` (distinct top-K routing guarantees `num_dense == 0`,
/// routing directly to single-tier SIMT to avoid guaranteed-no-op XMX launches),
/// `xmx_verify_all_enabled == true`, `max_unique_experts > 0`, partial `i_active`, or non-XMX weight
/// dtypes (e.g., `IQ4_XS_XE`, `Q4_K_XE`), so callers fall back to exact SIMT union.
MoeDualTierPlan plan_moe_dual_tier_dispatch(
    const QuantMatrixView& W_gate_exps,
    const QuantMatrixView& W_up_exps,
    const QuantMatrixView& W_down_exps,
    uint32_t M,
    uint32_t top_k,
    uint32_t num_experts,
    bool dual_tier_enabled,
    bool xmx_verify_all_enabled = false,
    uint32_t max_unique_experts = 0u,
    uint32_t i_active = 0u,
    uint32_t split_threshold = kMoeDualTierDefaultSparseMaxCnt) noexcept;

/// Single-launch GPU dual-tier expert-union builder (0 host sync).
/// Populates both the full ascending-ID union (`unique_*`, `num_unique_dev`) and two disjoint
/// ascending-ID tiers (`sparse_*` for `1 <= cnt <= split_threshold`, `dense_*` for
/// `cnt > split_threshold`) with exact conservation (`num_sparse + num_dense == num_unique`).
Result<void> moe_build_expert_union_dual_tier(const XeExecContext& exec,
                                              const uint32_t* expert_ids_dev,
                                              uint32_t M,
                                              uint32_t top_k,
                                              uint32_t num_experts,
                                              uint32_t split_threshold,
                                              const ExpertUnionScratch& scratch);

/// Exact dual-tier MoE SwiGLU for `M = 1..16` (`ARCJET_MOE_DUAL_TIER`, default ON).
/// Routes sparse active experts (`cnt <= split_threshold`) through coalesced SG=8 SIMT and dense
/// active experts (`cnt > split_threshold`) through SG=8 XMX `dpas` with zero host sync and
/// deterministic atomic-free reduction. Automatically falls back to exact `moe_swiglu_expert_union`
/// when disabled, out of `[5, 16]`, partial `i_active`, budgeted, or non-XMX dtypes.
Result<void> moe_swiglu_expert_union_dual_tier(
    const XeExecContext& exec,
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
    uint32_t i_active = 0u,
    uint32_t split_threshold = kMoeDualTierDefaultSparseMaxCnt);

/// MTP embedding + multi-stream hidden fusion pre-projection:
///   e_n = rms_norm(tok_emb[t], w_e_norm, eps)
///   h_n[s] = rms_norm(h_backbone[t, s], w_h_norm[s], eps)
///   eh_cat_out[t * hc_count + s, :] = concat(e_n, h_n[s])  ([T * hc_count, 2 * hidden_size])
Result<void> eh_fuse_concat(const XeExecContext& exec,
                            const float* tok_emb_dev,
                            const float* h_backbone_dev,
                            const float* w_e_norm_dev,
                            const float* w_h_norm_dev,
                            float* eh_cat_out_dev,
                            uint32_t T,
                            uint32_t hc_count,
                            uint32_t hidden_size,
                            float eps = 1e-6f);

/// Advance a circular depthwise conv1d ring buffer (`[hist_len, channels]`) by `commit_n`
/// tokens from `x_dev[t * x_stride + c]` starting at `conv_pos`. Used for exact rollback.
Result<void> conv1d_state_advance(const XeExecContext& exec,
                                  const float* x_dev,
                                  uint32_t x_stride,
                                  float* conv_state_dev,
                                  uint32_t conv_pos,
                                  uint32_t hist_len,
                                  uint32_t commit_n,
                                  uint32_t channels);

/// Batched GPU greedy argmax over `M` FP32 rows of width `vocab_size`.
/// Multi-WG across all Xe-cores with exact NaN guard & lowest-ID tie-breaking.
Result<void> argmax_f32(const XeExecContext& exec,
                        const float* logits_dev,
                        uint32_t* argmax_out_dev,
                        uint32_t M,
                        uint32_t vocab_size);

/// Fused single-launch small-M (`M = 1..5`) HC down (+ optional inject) + `/hc_count` +
/// SiLU + split with intra-WG `k_par` (zero Split-K global scratch, zero intermediate barrier).
Result<void> hc_down_silu_split_small_m(const XeExecContext& exec,
                                        const QuantMatrixView& W_down_or_di,
                                        const float* x_norm_dev,
                                        float* lo_out_dev,
                                        float* inject_out_dev,
                                        uint32_t M,
                                        uint32_t hc_lowrank,
                                        uint32_t hc_count);

/// Fused single-launch small-M (`M = 1..5`) HC up + FP32 sigmoid + multi-stream collapse
/// (eliminates `gate[M, hc_count * hidden_size]` DRAM traffic and separate collapse launch).
Result<void> hc_up_mix_collapse_small_m(const XeExecContext& exec,
                                        const QuantMatrixView& W_up,
                                        const float* lo_dev,
                                        const float* x_norm_dev,
                                        float* mixed_out_dev,
                                        uint32_t M,
                                        uint32_t hc_count,
                                        uint32_t hidden_size);

/// Single-dispatch full-acceptance commit: copies `res_hc[accepted_count, :]` -> `h_last_dev`
/// and optionally zero-fills the skipped MTP QSA KV + Indexer slot `skipped_pos` (plus pool
/// entry if `(skipped_pos % kpool) == (kpool - 1)`), eliminating 4 synchronous `zero_device` calls.
Result<void> full_accept_commit(const XeExecContext& exec,
                                const float* res_hc_dev,
                                float* h_last_dev,
                                uint32_t accepted_count,
                                uint32_t flat_dim,
                                uint16_t* mtp_k_cache_dev,
                                uint16_t* mtp_v_cache_dev,
                                uint16_t* mtp_idx_k_raw_dev,
                                uint16_t* mtp_idx_k_pool_dev,
                                uint32_t zero_skipped_slot,
                                uint32_t skipped_pos,
                                uint32_t qsa_kvdim,
                                uint32_t idx_hd,
                                uint32_t kpool);

/// High-bandwidth GPU `float4` device-to-device copy (`bytes` must be a multiple of 16).
Result<void> copy_f4(const XeExecContext& exec,
                     void* dst_dev,
                     const void* src_dev,
                     uint64_t bytes);

/// Batched shared-KV GQA-8 Split-S QSA verify kernel (`head_dim == 256`, `M * gqa_group <= 64`).
/// Loads each FP16 K/V cache row ONCE across all `M` tokens and all `gqa_group` Q heads, writing
/// the exact `split_acc` / `split_ml` layout consumed by `qsa_flash_decode_gqa8_reduce_kernel`.
/// Mutable arg 6 = `pos0`.
Result<void> qsa_flash_verify_gqa8_split(const XeExecContext& exec,
                                         const float* q_dev,
                                         const uint16_t* k_cache_fp16_dev,
                                         const uint16_t* v_cache_fp16_dev,
                                         const uint8_t* visible_mask_dev,
                                         float* split_acc_dev,
                                         float* split_ml_dev,
                                         uint32_t pos0,
                                         uint32_t M,
                                         uint32_t num_q_heads,
                                         uint32_t num_kv_heads,
                                         uint32_t num_splits,
                                         bool use_mask);

/// v15 T02: Returns true when `draft_head_w4_matvec_f32` / `draft_multi_w4_gemv_f32` can
/// run on `W` with bit-identical arithmetic to the default W4_XE decode GEMV path
/// (W4_XE, group_size 32, no zero-point, K % 64 == 0, non-expert, default ARCJET_W4_* env).
bool draft_w4_gemv_supported(const QuantMatrixView& W) noexcept;

/// v15 T02: Draft-only tall W4_XE GEMV `y[N] = dequant(W[N, K]) @ x[K]`.
/// Same geometry and bit-identical arithmetic as `matvec_f32_tall`'s `gemv_sg8_w4_xe_rb4_v2`
/// (only the activation/nibble loads change; no accumulation order change).
Result<void> draft_head_w4_matvec_f32(const XeExecContext& exec,
                                      const QuantMatrixView& W,
                                      const float* x_dev,
                                      float* y_dev);

/// v15 T16: true when `draft_multi_w4_gemv_f32` can fuse all `count` (1..5) matrices into
/// one launch: every matrix passes `draft_w4_gemv_supported`, all share `cols`, and all
/// select the same group-size family (all g32 or all the same g128/g64 group-size shift).
/// Callers use this to fall back to per-matrix `matvec_f32` for mixed-group models.
bool draft_multi_w4_gemv_compatible(const QuantMatrixView* Ws, uint32_t count) noexcept;

/// v15 T02: Fused launch of 1..5 draft projection GEMVs sharing activation `x_dev`:
/// `y_devs[i][0..Ws[i].rows] = dequant(Ws[i]) @ x_dev` (all `Ws[i].cols` must match).
/// Per-matrix work decomposition and arithmetic are bit-identical to `matvec_f32`'s default
/// W4_XE path (`gemv_sg8_w4_xe_v2` for the k_par=1 plan, `gemv_sg8_kpar_w4_xe_v2` for the
/// k_par=16 plan). Returns UNSUPPORTED for any matrix `draft_w4_gemv_supported` rejects or
/// for mixed g32/g128 matrices; callers should pre-check `draft_multi_w4_gemv_compatible`.
Result<void> draft_multi_w4_gemv_f32(const XeExecContext& exec,
                                     const float* x_dev,
                                     const QuantMatrixView* Ws,
                                     float* const* y_devs,
                                     uint32_t count);

/// v15 T16: draft lm_head row-blocks-per-SG geometry from `ARCJET_MTP_DRAFT_HEAD_RB`
/// (1 | 2 | 4; default 4 per NAS window-15 gate). Unknown/empty values resolve to 4.
uint32_t draft_head_rb_from_env() noexcept;

/// v15 T16: geometry of a draft lm_head launch for `rows` output rows and `rb` row-blocks per
/// SG (1, 2 or 4). Returns {0, 0} for an invalid `rb`. Local work-group size is 64 (8 SGs).
struct DraftHeadLaunchGeometry {
  uint32_t groups_x = 0u;
  uint32_t local_x = 0u;
};
DraftHeadLaunchGeometry draft_head_w4_geometry(uint32_t rows, uint32_t rb) noexcept;

/// v15 T16: resolved draft lm_head kernel entry name for `W` and row-block geometry `rb`
/// (nullptr when `draft_w4_gemv_supported(W)` is false or `rb` is invalid). g32 and g128
/// (group_size 64/128/...) each select their own dedicated entry points.
const char* draft_head_w4_kernel_name(const QuantMatrixView& W, uint32_t rb) noexcept;

/// v15 T16: true when the fused draft embedding lookup + EH norm/concat kernel supports
/// `tok_emb` (W8_XE, no zero-point, non-expert, power-of-two group_size >= 32; group_size 0
/// is treated as 32). Other weights fall back to embed_lookup_f32 + eh_fuse_concat.
bool draft_embed_eh_supported(const QuantMatrixView& tok_emb) noexcept;

/// v15 T16: resolved fused embed+EH kernel name for `tok_emb` (nullptr when unsupported).
const char* draft_embed_eh_kernel_name(const QuantMatrixView& tok_emb) noexcept;

/// v15 T16: single-launch draft token embedding lookup + EH RMSNorm + concat (T = 1).
/// Bit-identical to embed_lookup_f32(tok_emb) followed by eh_fuse_concat; writes
/// `eh_cat_out_dev[hc_count, 2 * hidden_size]` in one hc_count x 256-thread launch.
Result<void> draft_embed_eh_f32(const XeExecContext& exec,
                                const QuantMatrixView& tok_emb,
                                const uint32_t* token_ids_dev,
                                const float* h_backbone_dev,
                                const float* w_e_norm_dev,
                                const float* w_h_norm_dev,
                                float* eh_cat_out_dev,
                                uint32_t hc_count,
                                uint32_t hidden_size,
                                float eps = 1e-6f);

/// v15 T16: eligibility + launch geometry for running the draft M=1 HC mix through the
/// decode graph's fused `gemv_opt` kernels (hc_down_silu_split_* / hc_up_mix_collapse_*).
/// Mirrors decode_graph.cpp::record_hc_mix_fused geometry: contiguous kb chunks, deferred
/// inject tail when applicable, up k_par and nb_per_wg selection.
struct DraftHcMixGeometry {
  bool fuse_down = false;
  bool fuse_up = false;
  uint32_t down_groups = 0u;
  uint32_t down_local_x = 0u;
  uint32_t down_k_par = 0u;
  bool deferred_inject = false;
  uint32_t deferred_nb_offset = 0u;
  uint32_t deferred_nb_tail = 0u;
  uint32_t deferred_k_par = 0u;
  uint32_t up_groups = 0u;
  uint32_t up_local_x = 0u;
  uint32_t up_k_par = 0u;
};

/// Returns true (and fills `out`) only when BOTH the down and up fused kernels are usable for
/// this HC weight set; otherwise the draft runner falls back to record_hc_mix_small_m.
bool draft_hc_mix_geometry(const QuantMatrixView& w_down_inject,
                           const QuantMatrixView& w_down,
                           const QuantMatrixView& w_up,
                           uint32_t hc_lowrank,
                           uint32_t hc_count,
                           uint32_t hidden_size,
                           bool with_inject,
                           bool fused_down_inject,
                           DraftHcMixGeometry& out) noexcept;


/// v15 T18: opt-in env toggles for the verify-path router/shared fusions (default OFF after the
/// window-19 NAS gate showed no gain). 1/true/on enables the fused path; unset/0 restores legacy.
bool verify_router_fusion_enabled() noexcept;
bool verify_shared_fusion_enabled() noexcept;

/// v15 T18: launch geometry of mtp_verify_router_f32_kernel (2 rows/SG, SG=16,
/// 8 SGs/WG). k_par=2 when K/4 >= 32 else 1; depends only on (rows, cols).
struct VerifyRouterGeometry {
  uint32_t k_par = 1u;
  uint32_t local_x = 128u;
  uint32_t groups_x = 1u;
};
VerifyRouterGeometry verify_router_f32_geometry(uint32_t rows, uint32_t cols) noexcept;

/// v15 T18: eligibility for the fused verify router kernel (FP32 dense W,
/// K % 4 == 0, even rows, M=2..5), new topk kernel (num_experts <= 256,
/// top_k <= 32) and fused shared gate+up+SwiGLU kernel (two W4_XE g32 no-zp
/// dense matrices with matching shapes and K % 64 == 0, M=2..5). M=1 is
/// intentionally excluded: production verify M=1 runs linear_op -> matvec_f32.
bool verify_router_f32_supported(const QuantMatrixView& W, uint32_t M) noexcept;
bool verify_router_topk_supported(uint32_t num_experts, uint32_t top_k) noexcept;
bool verify_shared_gate_up_supported(const QuantMatrixView& W_gate,
                                     const QuantMatrixView& W_up,
                                     uint32_t M) noexcept;

/// v15 T18: launch geometry of mtp_verify_shared_gate_up_swiglu_w4_xe_g32_kernel
/// (matches pre-T17 W4_XE g32 no-zp dense small-M geometry; K % 64 == 0).
struct VerifySharedGeometry {
  uint32_t k_par = 1u;
  uint32_t local_x = 128u;
  uint32_t groups_x = 1u;
};
VerifySharedGeometry verify_shared_gate_up_geometry(uint32_t rows, uint32_t cols) noexcept;

/// v15 T18: verify router/shared kernels (single launch each; honor
/// exec.auto_barrier on the final launch).
Result<void> verify_router_f32(const XeExecContext& exec,
                               const QuantMatrixView& W,
                               const float* A_dev,
                               float* C_dev,
                               uint32_t M);
Result<void> verify_router_topk_softmax(const XeExecContext& exec,
                                        const float* router_logits_dev,
                                        uint32_t* expert_ids_out_dev,
                                        float* expert_weights_out_dev,
                                        uint32_t T,
                                        uint32_t num_experts,
                                        uint32_t top_k,
                                        const RouterTailConfig& tail_cfg);
Result<void> verify_router_topk_softmax(const XeExecContext& exec,
                                        const float* router_logits_dev,
                                        uint32_t* expert_ids_out_dev,
                                        float* expert_weights_out_dev,
                                        uint32_t T,
                                        uint32_t num_experts,
                                        uint32_t top_k);
Result<void> verify_shared_gate_up_swiglu(const XeExecContext& exec,
                                          const QuantMatrixView& W_gate,
                                          const QuantMatrixView& W_up,
                                          const float* x_dev,
                                          float* swiglu_out_dev,
                                          uint32_t M);

/// v1.6 T06: Strict case-insensitive boolean env parser for `ARCJET_MTP_XMX_VERIFY`
/// (default OFF = false so legacy bit-identical wide & 2e-5 V3/V1 tests remain invariant;
/// `1/true/on` opts `small_m_matmul_f32` (at `M == 5`), `small_m_matmul_wide_f32` (`M = 5..16`),
/// and `moe_swiglu_expert_union` into the SG=8 XMX `dpas` verify path — target: 0 GRF spills on
/// arl-h, pending Wave-2 ocloc verification).
bool xmx_verify_enabled() noexcept;

/// v1.6 T06: Launch geometry for SG=8 XMX `dpas.8x8x16` M=5..16 dense verify matmul
/// (target: 0 GRF spills on arl-h, pending Wave-2 ocloc verification).
struct XmxVerifyMatmulGeometry {
  uint32_t k_par = 1u;
  uint32_t nb_per_wg = 8u;
  uint32_t local_x = 64u;
  uint32_t groups_x = 1u;
  bool two_tile = false;  // true for M in [9, 16]
};

/// True when `xmx_verify_matmul_f32` supports `W` and `M` (`M in [5, 16]`,
/// `W.dtype in {W4_XE, W8_XE, Q8_0_XE}`, `group_size in {0, 32, 128}`).
bool xmx_verify_matmul_supported(const QuantMatrixView& W, uint32_t M) noexcept;

/// True when `small_m_matmul_wide_f32` (`M = 5..16`) and `small_m_matmul_f32` (`M == 5`)
/// should route dense verification to `xmx_verify_matmul_f32`.
bool xmx_verify_should_dispatch_dense(const QuantMatrixView& W, uint32_t M) noexcept;

/// Compute launch geometry for `xmx_verify_matmul_f32` (`local_x = 64`, 8 SGs/WG).
XmxVerifyMatmulGeometry xmx_verify_matmul_geometry(const QuantMatrixView& W, uint32_t M) noexcept;

/// Single-pass SG=8 XMX `dpas.8x8x16` dense matmul for `M = 5..16` verification
/// (target: 0 GRF spills on arl-h, pending Wave-2 ocloc verification;
/// `M = 5..8` fills one 8x8 XMX tile; `M = 9..16` fills two tiles reading `W` once from DRAM).
/// Supports `W4_XE` (`g32` & `g128`, `has_zp = 0/1`) and `W8_XE` / `Q8_0_XE` (`g32` & `g128`).
Result<void> xmx_verify_matmul_f32(const XeExecContext& exec,
                                   const QuantMatrixView& W,
                                   const float* A_dev,
                                   float* C_dev,
                                   uint32_t M);

/// v1.6 T06: True when `moe_swiglu_expert_union_xmx` supports this expert weight triplet and `M`
/// (`M in [5, 16]`, `W_gate`/`W_up` match, `W_gate` & `W_down` in `{W4_XE, W8_XE, Q8_0_XE}` with
/// `group_size in {0, 32, 128}`). Supports asymmetric zero-points (`has_zp = true`) on `W4_XE`.
bool xmx_verify_moe_supported(const QuantMatrixView& W_gate_exps,
                              const QuantMatrixView& W_up_exps,
                              const QuantMatrixView& W_down_exps,
                              uint32_t M) noexcept;

/// v1.6 T06: Single-pass SG=8 XMX `dpas.8x8x16` deduplicated MoE SwiGLU for `M = 5..8`
/// (and `M = 9..16`; target: 0 GRF spills on arl-h, pending Wave-2 ocloc verification),
/// reading each unique activated expert's weights ONCE from DRAM per 8-token tile (`1` pass for
/// all `M <= 8`). Internal stages force `auto_barrier = true` (§2.3).
Result<void> moe_swiglu_expert_union_xmx(const XeExecContext& exec,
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

// ============================================================================
// v1.8 T04: High-Bandwidth SIMT Verify Launch Geometry, W4(g32)+FP16inj HC,
//           and Clean M = 1..16 VerifyDispatchPlan Seam
// ============================================================================

/// Pure launch geometry for `mtp_small_m_matmul_*_v18` / `mtp_small_m_matmul_wide_*_v18`.
struct SmallMVerifyGeometry {
  uint32_t k_par = 1u;
  uint32_t local_x = 64u;
  uint32_t groups_x = 1u;
};
SmallMVerifyGeometry small_m_verify_geometry(const QuantMatrixView& W) noexcept;

/// True when `dt` has single-pass M<=8 (plus specialized M<=4) v1.8 SIMT verify kernels
/// (`FP16_XE`, `W8_XE`, `Q8_0_XE`, `W4_XE`, `IQ4_XS_XE`, `Q4_K_XE`, `Q5_K_XE`, `Q6_K_XE`).
bool is_v18_small_m_single_pass_dtype(ArcjetDType dt) noexcept;

/// Pure kernel name resolver for `small_m_matmul_f32` / `small_m_matmul_wide_f32`.
/// Selects `*_m4_v18` for `M <= 4`, `*_v18` for `M = 5..8`, and `wide_*_v18` when `wide=true`.
const char* small_m_v18_kernel_name(const QuantMatrixView& W,
                                    uint32_t M,
                                    bool wide) noexcept;

/// True when `dt` has zero-spill v1.8 V4 expert-union MoE kernels (`W4_XE`, `IQ4_XS_XE`, `Q4_K_XE`).
bool moe_eu_v4_v18_supported_dtype(ArcjetDType dt) noexcept;

/// Pure kernel name resolver for V4 expert-union MoE (`moe_swiglu_expert_union`).
/// Routes full-width symmetric `W4_XE` (`g32` and `g128`, `i_active == 0` or `inter_full`)
/// directly to the proven zero-spill v1.5 `*_v4` / `*_v4_g128` kernels, and routes asymmetric
/// `W4_XE`, partial `i_active`, `IQ4_XS_XE`, and `Q4_K_XE` to the single-buffered `*_v4_v18`
/// kernels. Returns `nullptr` for non-V4 dtypes.
const char* moe_eu_v4_kernel_name(const QuantMatrixView& W,
                                  bool is_gate_up,
                                  uint32_t i_active) noexcept;

/// Pure kernel name resolvers for fused HC down / up dispatch across `M = 1..16`.
/// Routes `M <= 5` fused (`!separate_fp16_inject`) `W8_XE`/`Q8_0_XE`, `Q5_K_XE`, and `Q6_K_XE`
/// directly to the proven zero-spill v1.5 `mtp_hc_*` kernels; routes `M <= 4` `W4_XE` and
/// separate-FP16-inject cases to dedicated 4-row `*_m4` kernels; and routes `M >= 5..16` to
/// single-buffered branchless v1.8 kernels (`W8_XE` single-pass up to `M = 12`).
const char* hc_down_v18_kernel_name(const QuantMatrixView& W_down,
                                    bool separate_fp16_inject,
                                    uint32_t M) noexcept;
const char* hc_up_v18_kernel_name(const QuantMatrixView& W_up, uint32_t M) noexcept;

/// Pure launch geometry for `hc_down_silu_split_w4_{sym,asym}_g32_fp16inj`.
struct HcDownW4Fp16InjGeometry {
  uint32_t k_par = 1u;
  uint32_t local_x = 64u;
  uint32_t groups_x = 1u;
};
HcDownW4Fp16InjGeometry hc_down_w4_g32_fp16inj_geometry(uint32_t down_rows,
                                                        uint32_t flat_cols,
                                                        uint32_t hc_lowrank,
                                                        uint32_t hc_count,
                                                        bool separate_fp16_inject) noexcept;

/// Pure launch geometry for `hc_up_mix_collapse_w4_{sym,asym}_g32`.
struct HcUpW4Geometry {
  uint32_t k_par = 1u;
  uint32_t local_x = 64u;
  uint32_t groups_x = 1u;
};
HcUpW4Geometry hc_up_w4_g32_geometry(uint32_t hidden_size,
                                     uint32_t hc_lowrank,
                                     uint32_t hc_count) noexcept;

/// v1.8 T04: Fused single-launch `M = 1..16` `W4_XE(g32)` (symmetric or asymmetric `has_zp`)
/// Hyper-Connection `hc_down` + optional separate `FP16_XE` `hc_inject` (`W_inject_fp16_opt`) +
/// `/hc_count` + `SiLU` + split. Preserves full `FP16_XE` `hc_inject` precision without a
/// separate low-occupancy 1-WG GEMM launch.
Result<void> hc_down_silu_split_w4_g32_fp16inj(const XeExecContext& exec,
                                               const QuantMatrixView& W_down,
                                               const QuantMatrixView* W_inject_fp16_opt,
                                               const float* x_norm_dev,
                                               float* lo_out_dev,
                                               float* inject_out_dev,
                                               uint32_t M,
                                               uint32_t hc_lowrank,
                                               uint32_t hc_count);

/// v1.8 T04: Fused single-launch `M = 1..16` `W4_XE(g32)` (symmetric or asymmetric `has_zp`)
/// Hyper-Connection `hc_up` + FP32 sigmoid + multi-stream collapse (`0` intermediate `gate_hc`
/// DRAM traffic).
Result<void> hc_up_mix_collapse_w4_g32(const XeExecContext& exec,
                                       const QuantMatrixView& W_up,
                                       const float* lo_dev,
                                       const float* x_norm_dev,
                                       float* mixed_out_dev,
                                       uint32_t M,
                                       uint32_t hc_count,
                                       uint32_t hidden_size);

/// Linear projection dispatch route selected by `VerifyDispatchPlan` for `M = 1..16`.
enum class VerifyLinearRoute : uint8_t {
  kGemv = 0,          // M == 1 decode GEMV (xe::gemv::matvec_f32)
  kSmallM = 1,        // Coalesced SIMT small_m_matmul_f32 (single-pass M = 1..8, chunked FP32)
  kSmallMWide = 2,    // Coalesced SIMT small_m_matmul_wide_f32 (single-launch quantized M > 8)
  kXmxVerify = 3,     // Opt-in only (ARCJET_MTP_XMX_VERIFY=1)
  kGemmPrefill = 4,   // Tiled XMX xe::gemm::matmul_f32 (NEVER for routers or M <= 8 dense!)
};

/// Routed MoE dispatch route selected by `VerifyDispatchPlan` for `M = 1..16`.
enum class VerifyMoeRoute : uint8_t {
  kDecodeGemv = 0,      // M == 1 decode MoE GEMV
  kExpertUnionV4 = 1,   // 2100 MHz SIMT expert-union moe_swiglu_expert_union (default M = 2..7)
  kExpertUnionXmx = 2,  // Opt-in ARCJET_MTP_XMX_VERIFY=1 moe_swiglu_expert_union_xmx
  kGemmPrefill = 3,     // Flat-tile XMX xe::gemm::moe_swiglu_prefill{_partial} (default M >= 8)
};

/// Configuration knobs for `plan_verify_dispatch` (populated cleanly from env or unit tests).
struct VerifyDispatchOptions {
  bool xmx_verify_enabled = false;     // ARCJET_MTP_XMX_VERIFY (locked OFF = false by default)
  bool force_simt = false;             // ARCJET_WIDE_VERIFY_SIMT=1 forces SIMT across all M
  bool force_dense_xmx_wide = false;   // ARCJET_WIDE_VERIFY_DENSE_XMX=1 opts dense M>=9 into GEMM
  uint32_t prefill_moe_min_m = 8u;     // ARCJET_VERIFY_PREFILL_MOE_MIN_M (default 8 -> M>=8 prefill)
};

/// Resolved `M = 1..16` verification dispatch plan across router, dense, HC, and routed MoE.
struct VerifyDispatchPlan {
  uint32_t M = 0u;
  VerifyLinearRoute router_route = VerifyLinearRoute::kSmallM;
  VerifyLinearRoute dense_route = VerifyLinearRoute::kSmallM;
  VerifyMoeRoute moe_route = VerifyMoeRoute::kExpertUnionV4;
  bool xmx_verify_active = false;
  bool fuse_hc_small_m = true;
};

/// Parse `ARCJET_VERIFY_PREFILL_MOE_MIN_M` (`2..64`, default `8`).
uint32_t verify_prefill_moe_min_m_from_env() noexcept;

/// Build `VerifyDispatchOptions` from process environment variables.
VerifyDispatchOptions verify_dispatch_options_from_env() noexcept;

/// Resolve the linear route for a single matrix `W` at batch `M` (`is_router = true` guarantees
/// `FP32` and `FP16_XE` routers NEVER route to `kGemmPrefill` or `kXmxVerify`).
VerifyLinearRoute plan_verify_linear_route(const QuantMatrixView& W,
                                           uint32_t M,
                                           bool is_router,
                                           const VerifyDispatchOptions& opts) noexcept;

/// Resolve the full `VerifyDispatchPlan` for batch `M` (`1..16+`).
VerifyDispatchPlan plan_verify_dispatch(uint32_t M,
                                        const QuantMatrixView& w_router,
                                        const QuantMatrixView& w_dense,
                                        const QuantMatrixView& w_moe_gate,
                                        const QuantMatrixView& w_moe_up,
                                        const QuantMatrixView& w_moe_down,
                                        const VerifyDispatchOptions& opts) noexcept;

VerifyDispatchPlan plan_verify_dispatch(uint32_t M,
                                        const QuantMatrixView& w_router,
                                        const QuantMatrixView& w_dense,
                                        const QuantMatrixView& w_moe_gate,
                                        const QuantMatrixView& w_moe_up,
                                        const QuantMatrixView& w_moe_down) noexcept;

/// Pure launch geometry for `hc_down_silu_split_w8_g32_fp16inj`.
HcDownW4Fp16InjGeometry hc_down_w8_g32_fp16inj_geometry(uint32_t down_rows,
                                                        uint32_t flat_cols,
                                                        uint32_t hc_lowrank,
                                                        uint32_t hc_count,
                                                        bool separate_fp16_inject) noexcept;

/// Pure launch geometry for `hc_up_mix_collapse_w8_g32`.
HcUpW4Geometry hc_up_w8_g32_geometry(uint32_t hidden_size,
                                     uint32_t hc_lowrank,
                                     uint32_t hc_count) noexcept;

/// v1.8 T04 Review 1: Single-pass `M = 1..8` (chunk-8 for `M = 9..16`) `W8_XE(g32)` / `Q8_0_XE`
/// Hyper-Connection `hc_down` + optional separate `FP16_XE` `hc_inject` and `hc_up` collapse.
Result<void> hc_down_silu_split_w8_g32_fp16inj(const XeExecContext& exec,
                                               const QuantMatrixView& W_down,
                                               const QuantMatrixView* W_inject_fp16_opt,
                                               const float* x_norm_dev,
                                               float* lo_out_dev,
                                               float* inject_out_dev,
                                               uint32_t M,
                                               uint32_t hc_lowrank,
                                               uint32_t hc_count);
Result<void> hc_up_mix_collapse_w8_g32(const XeExecContext& exec,
                                       const QuantMatrixView& W_up,
                                       const float* lo_dev,
                                       const float* x_norm_dev,
                                       float* mixed_out_dev,
                                       uint32_t M,
                                       uint32_t hc_count,
                                       uint32_t hidden_size);

/// Pure launch geometry for `hc_down_silu_split_q5_k_xe_v18`.
HcDownW4Fp16InjGeometry hc_down_q5_k_xe_geometry(uint32_t down_rows,
                                                 uint32_t flat_cols,
                                                 uint32_t hc_lowrank,
                                                 uint32_t hc_count,
                                                 bool separate_fp16_inject) noexcept;

/// Pure launch geometry for `hc_up_mix_collapse_q5_k_xe_v18` and `hc_up_mix_collapse_q6_k_xe_v18`.
HcUpW4Geometry hc_up_q5_k_xe_geometry(uint32_t hidden_size,
                                      uint32_t hc_lowrank,
                                      uint32_t hc_count) noexcept;
HcUpW4Geometry hc_up_q6_k_xe_geometry(uint32_t hidden_size,
                                      uint32_t hc_lowrank,
                                      uint32_t hc_count) noexcept;

/// Single-pass `M = 1..8` (chunk-8 for `M = 9..16`) `Q5_K_XE` / `Q6_K_XE` fused HC kernels.
Result<void> hc_down_silu_split_q5_k_xe(const XeExecContext& exec,
                                        const QuantMatrixView& W_down,
                                        const QuantMatrixView* W_inject_fp16_opt,
                                        const float* x_norm_dev,
                                        float* lo_out_dev,
                                        float* inject_out_dev,
                                        uint32_t M,
                                        uint32_t hc_lowrank,
                                        uint32_t hc_count);
Result<void> hc_up_mix_collapse_q5_k_xe(const XeExecContext& exec,
                                        const QuantMatrixView& W_up,
                                        const float* lo_dev,
                                        const float* x_norm_dev,
                                        float* mixed_out_dev,
                                        uint32_t M,
                                        uint32_t hc_count,
                                        uint32_t hidden_size);
Result<void> hc_up_mix_collapse_q6_k_xe(const XeExecContext& exec,
                                        const QuantMatrixView& W_up,
                                        const float* lo_dev,
                                        const float* x_norm_dev,
                                        float* mixed_out_dev,
                                        uint32_t M,
                                        uint32_t hc_count,
                                        uint32_t hidden_size);

/// Effective linear route executed by `dispatch_verify_linear` (verifying zero env hijack).
VerifyLinearRoute effective_verify_linear_dispatch_route(
    const QuantMatrixView& W,
    uint32_t M,
    bool is_router,
    const VerifyDispatchOptions& opts) noexcept;

/// Execute a linear projection `C[M, N] = A[M, K] @ W[N, K]^T` according to `plan_verify_linear_route`.
/// Header-inline so `arcjet_xe_mtp` keeps zero static-library link cycle with `arcjet_xe_gemm`.
inline Result<void> dispatch_verify_linear(const XeExecContext& exec,
                                           const QuantMatrixView& W,
                                           const float* A_dev,
                                           float* C_dev,
                                           uint32_t M,
                                           bool is_router,
                                           const VerifyDispatchOptions& opts) {
  const VerifyLinearRoute route = plan_verify_linear_route(W, M, is_router, opts);
  switch (route) {
    case VerifyLinearRoute::kGemv:
      return arcjet::xe::gemv::matvec_f32(exec, W, A_dev, C_dev);
    case VerifyLinearRoute::kSmallM:
      if (!opts.force_simt && dense_w8_dpas_selected(W, M)) {
        return dense_w8_dpas_matmul_f32(exec, W, A_dev, C_dev, M);
      }
      return small_m_matmul_simt_f32(exec, W, A_dev, C_dev, M);
    case VerifyLinearRoute::kSmallMWide:
      if (!opts.force_simt && dense_w8_dpas_selected(W, M)) {
        return dense_w8_dpas_matmul_f32(exec, W, A_dev, C_dev, M);
      }
      return small_m_matmul_wide_simt_f32(exec, W, A_dev, C_dev, M);
    case VerifyLinearRoute::kXmxVerify:
      return xmx_verify_matmul_f32(exec, W, A_dev, C_dev, M);
    case VerifyLinearRoute::kGemmPrefill:
      if (!opts.force_simt && M <= kDenseW8DpasMaxPrefillInterceptM &&
          dense_w8_dpas_selected(W, M)) {
        return dense_w8_dpas_matmul_f32(exec, W, A_dev, C_dev, M);
      }
      return arcjet::xe::gemm::matmul_f32(exec, W, A_dev, C_dev, M);
  }
  return small_m_matmul_f32(exec, W, A_dev, C_dev, M);
}

}  // namespace arcjet::xe::mtp
