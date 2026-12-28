#pragma once

#include <cstdint>

#include "arcjet/xe_dispatch.h"
#include "xe_seq_v16.h"

// ============================================================================
// V06 (branch vision/v06-mrope): 3-axis (T, H, W) interleaved M-RoPE dispatch.
//
// The legacy rotating kernels in `qsa_fused.cl` keep their names, arguments and
// bodies. These entry points select the new `*_mrope` twins, which take the
// angle from a device buffer instead of deriving `pos0 + row`:
//
//   * `pos3_dev`      : `[3 * T]` uint32, (t, h, w) per row of the launch.
//   * `pool_pos3_dev` : `[3 * num_pools]` uint32, (t, h, w) per pooled indexer
//                       block `b`, so the host decides which position a pooled
//                       key rotates with (ADR-0010 open question 1 stays a host
//                       switch, not a kernel constant).
//   * `mrope_sec_h` / `mrope_sec_w` : `mrope_section[1]` / `mrope_section[2]`,
//                       matching `arcjet::cpu::apply_partial_mrope_interleaved`.
//
// One uniform angle input serves all three plans (per-row axes, constant offset,
// decode): a single-token decode reads 3 uints per work group, which is noise
// next to the rest of the kernel, and a host-written buffer keeps a pre-recorded
// mutable graph free of an extra mutable scalar. No scalar twin is provided.
//
// The KV cache row stays the logical token index (`pos0 + row`) in every kernel,
// so slot addressing, causal masks and the indexer budget are untouched.
//
// Buffer lifetime (matters for pre-recorded graphs):
//   `pos3_dev` and `pool_pos3_dev` are read when the kernel RUNS, not when a mutable
//   command list is recorded, and the host rewrites their contents before every replay.
//   They must therefore live in persistent memory that stays alive and is not reused for
//   anything else for as long as the graph can replay: a staging allocation freed after
//   recording, or a scratch buffer shared with another step, feeds the wrong angles with
//   no error. Sizes are `3 * T` and `3 * num_pools` uint32.
//
// Production call sites that must switch to these entry points for a request that carries
// an image (every one of them runs the legacy kernel today):
//   prefill chunk       runner.cpp:3347 `qsa_prepare_qkv_q8g32`, runner.cpp:3368
//                      `qsa_indexer_update`
//   single decode       decode_graph.cpp:1612, decode_graph.cpp:1657 `qsa_indexer_update_i8`
//   MTP draft / verify  mtp_runner.cpp:8471, :8510, :10594, :10638, :12507, :12848
//   batched decode      runner_slots.cpp:2043, runner_slots.cpp:2060
//   MTP prompt-KV pass  mtp_runner.cpp:9685, mtp_runner.cpp:9702
// ============================================================================

namespace arcjet::xe::seq {

/// Fused Q+gate / K+V prep with Q8g32 KV append and a per-row 3-axis angle.
/// Production prefill, batched decode, MTP draft/verify and the MTP prompt-KV
/// pass (`ARCJET_KV_QUANT=q8g32`, `ARCJET_KV_SMOOTH_FWHT` unset, paged KV off).
Result<void> qsa_prepare_qkv_q8g32_mrope(const XeExecContext& exec,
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
                                         const uint32_t* pos3_dev,
                                         uint32_t mrope_sec_h,
                                         uint32_t mrope_sec_w);

/// Indexer Q (norm + 3-axis rope) + `idx_k_raw` FP16 append + FP16 pooled-key
/// update with a host-chosen per-pool 3-axis position. Production prefill,
/// batched decode and the MTP prompt-KV pass (FP16 `idx_k_pool` path).
Result<void> qsa_indexer_update_mrope(const XeExecContext& exec,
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
                                      const uint32_t* pos3_dev,
                                      const uint32_t* pool_pos3_dev,
                                      uint32_t mrope_sec_h,
                                      uint32_t mrope_sec_w,
                                      const XeMutableU32Patcher* mut_pos0 = nullptr,
                                      const XeMutableU32Patcher* mut_first_pool = nullptr,
                                      const XeMutableU32Patcher* mut_num_new_pools = nullptr);

/// INT8 indexer path (`ARCJET_QSA_INDEXER_I8=1`): fused single-token decode
/// (indexer Q + `idx_k_raw` + conditional INT8 pool) and the M = 1..5 verify /
/// prompt-KV two-stage path, both with 3-axis angles. Contiguous KV only.
Result<void> qsa_indexer_update_i8_mrope(const XeExecContext& exec,
                                         const float* idx_q_raw_dev,
                                         const float* idx_k_raw_dev,
                                         const float* idx_q_norm_dev,
                                         const float* idx_k_norm_dev,
                                         float* idx_q_out_dev,
                                         uint16_t* idx_k_raw_cache_fp16_dev,
                                         uint16_t* idx_k_pool_cache_fp16_dev,
                                         int8_t* idx_k_pool_i8_dev,
                                         uint16_t* idx_k_pool_scale_fp16_dev,
                                         uint32_t pos0,
                                         uint32_t T,
                                         uint32_t indexer_n_heads,
                                         uint32_t indexer_head_dim,
                                         uint32_t rotary_dim,
                                         float rope_theta,
                                         uint32_t kpool,
                                         float eps,
                                         const uint32_t* pos3_dev,
                                         const uint32_t* pool_pos3_dev,
                                         uint32_t mrope_sec_h,
                                         uint32_t mrope_sec_w,
                                         const PagedKvDesc& paged = PagedKvDesc{},
                                         const XeMutableU32Patcher* mut_pos0 = nullptr,
                                         const XeMutableU32Patcher* mut_first_pool = nullptr,
                                         const XeMutableU32Patcher* mut_num_new_pools = nullptr);

// ----------------------------------------------------------------------------
// Unreached variants: no kernel, a named error at the dispatch function.
//
// Under the production settings (`ARCJET_KV_QUANT=q8g32`, paged KV off,
// `ARCJET_QSA_INDEXER_I8=1`, tree / TreeWY off, HISA off) none of these rotating
// kernels can run, so building 3-axis twins for them would add compile time and
// image bytes for nothing. A caller that asks for one gets an error that names
// the variant instead of silently rotating with the row index.
//
// Why a picture request cannot reach them [read, deploy/docker-compose.yml]:
//   * paged / FWHT: `ARCJET_PAGED_KV` and `ARCJET_KV_SMOOTH_FWHT` are unset, so the
//     paged QKV prepare and the paged indexer update are never selected.
//   * tree / TreeWY: the tree prepare and the tree-overlap scoring only run from the tree
//     speculation path.
//   * FP16 KV and NVFP4: `ARCJET_KV_QUANT=q8g32` selects the Q8g32 prepare on every path.
// ----------------------------------------------------------------------------

/// FP16 KV QKV prep with 3-axis angles — unreached under `ARCJET_KV_QUANT=q8g32`.
Result<void> qsa_prepare_qkv_mrope(const XeExecContext& exec,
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
                                   const uint32_t* pos3_dev,
                                   uint32_t mrope_sec_h,
                                   uint32_t mrope_sec_w);

/// NVFP4 KV QKV prep with 3-axis angles — unreached under `ARCJET_KV_QUANT=q8g32`.
Result<void> qsa_prepare_qkv_nvfp4_mrope(const XeExecContext& exec,
                                         const float* q_gate_raw_dev,
                                         const float* k_raw_dev,
                                         const float* v_raw_dev,
                                         const float* q_norm_dev,
                                         const float* k_norm_dev,
                                         float* q_out_dev,
                                         float* gate_out_dev,
                                         uint8_t* k_cache_nvfp4_dev,
                                         uint8_t* v_cache_nvfp4_dev,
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
                                         const uint32_t* pos3_dev,
                                         uint32_t mrope_sec_h,
                                         uint32_t mrope_sec_w);

/// Paged / FWHT Q8g32 QKV prep with 3-axis angles — unreached (paged KV off,
/// `ARCJET_KV_SMOOTH_FWHT` unset).
Result<void> qsa_prepare_qkv_q8g32_paged_mrope(const XeExecContext& exec,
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
                                               const uint32_t* pos3_dev,
                                               uint32_t mrope_sec_h,
                                               uint32_t mrope_sec_w);

/// Tree Q8g32 QKV prep with 3-axis angles — unreached (tree / TreeWY off).
Result<void> qsa_prepare_qkv_tree_q8g32_mrope(const XeExecContext& exec,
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
                                              const uint32_t anc_packed[8],
                                              const uint32_t* pos3_dev,
                                              uint32_t mrope_sec_h,
                                              uint32_t mrope_sec_w);

/// Tree indexer Q + `idx_k_raw` with 3-axis angles — unreached (tree off).
Result<void> qsa_indexer_q_kraw_tree_mrope(const XeExecContext& exec,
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
                                           const uint32_t anc_packed[8],
                                           const uint32_t* pos3_dev,
                                           uint32_t mrope_sec_h,
                                           uint32_t mrope_sec_w);

/// Paged FP16 QKV prep with 3-axis angles — unreached (paged KV off).
Result<void> qsa_prepare_qkv_paged_mrope(const XeExecContext& exec,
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
                                         const PagedKvDesc& paged,
                                         const uint32_t* pos3_dev,
                                         uint32_t mrope_sec_h,
                                         uint32_t mrope_sec_w);

/// Paged FP16 indexer update (Q/Kraw + 16-pool-per-page pooled key) with 3-axis angles —
/// unreached (paged KV off). This is the only paged indexer entry point: the pooled-key
/// stage runs inside it, so there is no separate paged-pool 3-axis function.
Result<void> qsa_indexer_update_paged_mrope(const XeExecContext& exec,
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
                                            const PagedKvDesc& paged,
                                            const uint32_t* pos3_dev,
                                            const uint32_t* pool_pos3_dev,
                                            uint32_t mrope_sec_h,
                                            uint32_t mrope_sec_w);

/// FP16 tree QKV prep with 3-axis angles — unreached (tree / TreeWY off).
Result<void> qsa_prepare_qkv_tree_mrope(const XeExecContext& exec,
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
                                        const uint32_t anc_packed[8],
                                        const uint32_t* pos3_dev,
                                        uint32_t mrope_sec_h,
                                        uint32_t mrope_sec_w);

/// Tree-aware INT8 indexer scoring, including the tree-overlap scoring of not-yet-pooled
/// 4-token blocks, with 3-axis angles — unreached (tree / TreeWY off).
Result<void> qsa_indexer_scores_i8_tree_mrope(const XeExecContext& exec,
                                              const float* idx_q_dev,
                                              const int8_t* idx_k_pool_i8_dev,
                                              const uint16_t* idx_k_pool_scale_fp16_dev,
                                              const uint16_t* idx_k_raw_cache_fp16_dev,
                                              const float* idx_k_norm_dev,
                                              float* idx_scores_scratch_dev,
                                              uint32_t pos0,
                                              uint32_t B,
                                              uint32_t indexer_n_heads,
                                              uint32_t indexer_head_dim,
                                              uint32_t rotary_dim,
                                              float rope_theta,
                                              const uint32_t anc_packed[8],
                                              uint32_t kpool,
                                              uint32_t indexer_budget,
                                              float eps,
                                              bool include_tree_pools,
                                              const PagedKvDesc& paged,
                                              const QsaTreeMutArgs* mut_args,
                                              const uint32_t* pos3_dev,
                                              const uint32_t* pool_pos3_dev,
                                              uint32_t mrope_sec_h,
                                              uint32_t mrope_sec_w);

}  // namespace arcjet::xe::seq
