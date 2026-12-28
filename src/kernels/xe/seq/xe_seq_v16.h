#pragma once

#include <cstddef>
#include <cstdint>

#include "arcjet/xe_dispatch.h"

namespace arcjet::xe::seq {

// ============================================================================
// v1.6 Ticket 04: Non-MoE Verify & Long-Context Sequence Kernel Entrypoints
//   1. BF16 Gated DeltaNet Recurrent State (decode, verify tape-capture,
//      single-dispatch multi-layer batch tape-replay/commit)
//   2. Query-Shared INT8 QSA Indexer & Multi-WG Partitioned Radix Top-K
//   3. Fused M = 1..8 4-Stream Hyper-Connection Mix + RMSNorm (+ Q8 Quant)
// ============================================================================

/// Strict case-insensitive boolean env parsers (default OFF until Wave 2 NAS gate).
bool deltanet_state_bf16_enabled() noexcept;     ///< `ARCJET_DN_STATE_BF16`
bool qsa_indexer_i8_verify_enabled() noexcept;   ///< `ARCJET_QSA_INDEXER_I8_VERIFY`
bool hc_mix_norm_fused_enabled() noexcept;       ///< `ARCJET_HC_FUSE_MIX_NORM`

/// Shape / planning helpers.
bool deltanet_bf16_supported(uint32_t T, uint32_t head_k_dim, uint32_t head_v_dim) noexcept;
uint32_t qsa_radix_choose_partitions(uint32_t pos0,
                                     uint32_t T,
                                     uint32_t kpool = 4u,
                                     uint32_t indexer_budget = 2048u) noexcept;
uint32_t qsa_radix_effective_partitions(uint32_t pos0,
                                        uint32_t T,
                                        uint32_t kpool,
                                        uint32_t indexer_budget,
                                        uint32_t forced_partitions,
                                        bool reg_mut) noexcept;
bool hc_mix_collapse_rms_norm_f4_eligible(uint32_t hidden_size, uint32_t hc_count) noexcept;

/// v1.6 Ticket 07 cold-review fix: multi-WG partitioned radix top-K is only active at long
/// context (`pos >= 32768`) and only for small batches (`T <= 16`, within the pre-sized
/// `~2 MiB` radix scratch budget). Short context and prefill chunks keep the single-WG
/// `qsa_indexer_select_compact` path (zero multi-WG barrier overhead, zero scratch reallocation).
inline constexpr uint32_t kQsaRadixLongContextPos = 32768u;
inline constexpr uint32_t kQsaRadixMaxPartitionedT = 16u;
inline constexpr size_t kQsaRadixScratchInitBytes = (2ULL * 1024ULL * 1024ULL) + 8192ULL;
bool qsa_radix_long_context_active(bool radix_enabled, uint32_t pos) noexcept;
bool qsa_radix_prefill_partitioned_enabled(bool radix_enabled, uint32_t pos0, uint32_t T) noexcept;
size_t qsa_radix_scratch_bytes(uint32_t T, uint32_t P) noexcept;
size_t qsa_radix_preallocated_bytes() noexcept;

// ----------------------------------------------------------------------------
// 1. BF16 Gated DeltaNet Recurrent State (60 MiB -> 30 MiB per slot)
// ----------------------------------------------------------------------------

/// Convert FP32 state elements to IEEE BF16 (exact round-to-nearest-even).
Result<void> deltanet_bf16_convert_from_f32(const XeExecContext& exec,
                                            const float* src_f32_dev,
                                            uint16_t* dst_bf16_dev,
                                            uint32_t count);

/// Convert IEEE BF16 state elements to FP32.
Result<void> deltanet_bf16_convert_to_f32(const XeExecContext& exec,
                                          const uint16_t* src_bf16_dev,
                                          float* dst_f32_dev,
                                          uint32_t count);

/// M = 1 single-step BF16 decode recurrent update (FP32 in-register math,
/// 1 DRAM read + 1 DRAM write of BF16 state for head_k_dim == 128).
Result<void> deltanet_bf16_decode(const XeExecContext& exec,
                                  const float* q_dev,
                                  const float* k_dev,
                                  const float* v_dev,
                                  const float* g_d_dev,
                                  const float* beta_dev,
                                  uint16_t* state_bf16_dev,
                                  float* out_dev,
                                  uint32_t num_k_heads,
                                  uint32_t head_k_dim,
                                  uint32_t num_v_heads,
                                  uint32_t head_v_dim);

/// M = 1..16 non-destructive BF16 verify ping-pong forward + FP32 tape capture.
/// Reads S_pre = (swap ? state_b : state_a) read-only, writes S_dst = (swap ? state_a : state_b),
/// and rounds to BF16 at each token boundary so partial-accept replay is 100% bit-identical.
Result<void> deltanet_bf16_verify_pingpong(const XeExecContext& exec,
                                           const float* q_dev,
                                           const float* k_dev,
                                           const float* v_dev,
                                           const float* g_d_dev,
                                           const float* beta_dev,
                                           uint16_t* state_a_bf16_dev,
                                           uint16_t* state_b_bf16_dev,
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

/// Single-dispatch multi-layer (e.g., 30-layer) BF16 tape-replay / commit kernel,
/// eliminating per-layer host barriers on speculative rejection.
/// Pass `layer_offsets_elems_dev == nullptr` for uniform per-layer strides, or a
/// `[num_layers * 5]` device table of element offsets `(k, delta, decay, state_a, state_b)`.
/// `in_place == 0`: ping-pong (`swap ? B->A : A->B`); `in_place != 0`: commit in-place.
Result<void> deltanet_bf16_tape_replay_batch(const XeExecContext& exec,
                                             const float* k_base_dev,
                                             const float* tape_delta_base_dev,
                                             const float* tape_decay_base_dev,
                                             uint16_t* state_a_base_bf16_dev,
                                             uint16_t* state_b_base_bf16_dev,
                                             const uint64_t* layer_offsets_elems_dev,
                                             uint64_t k_layer_stride,
                                             uint64_t tape_delta_layer_stride,
                                             uint64_t tape_decay_layer_stride,
                                             uint64_t state_layer_stride,
                                             uint32_t swap,
                                             uint32_t in_place,
                                             uint32_t commit_n,
                                             uint32_t num_layers,
                                             uint32_t num_k_heads,
                                             uint32_t head_k_dim,
                                             uint32_t num_v_heads,
                                             uint32_t head_v_dim);

// ----------------------------------------------------------------------------
// 2. Query-Shared INT8 QSA Indexer & Multi-WG Partitioned Radix Top-K
// ----------------------------------------------------------------------------

/// Incremental single-token (fused 1-launch) or M = 1..8 INT8 indexer pool update.
/// Appends raw indexer K and incrementally updates newly completed 4-token INT8 + FP16-scale
/// pools (and optionally keeps `idx_k_pool_cache_fp16_dev` updated when non-null).
Result<void> qsa_indexer_update_i8(const XeExecContext& exec,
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
                                   uint32_t kpool = 4u,
                                   float eps = 1e-6f,
                                   const PagedKvDesc& paged = PagedKvDesc{},
                                   const XeMutableU32Patcher* mut_pos0 = nullptr,
                                   const XeMutableU32Patcher* mut_first_pool = nullptr,
                                   const XeMutableU32Patcher* mut_num_new_pools = nullptr);

/// Multi-query tiled INT8 (`SG=8` block-read + `dp4a`) indexer score kernel for `M = 1..8`.
/// Reads each compressed 128-byte INT8 pool block ONCE and scores all `T` verify queries.
Result<void> qsa_indexer_scores_i8_verify(const XeExecContext& exec,
                                          const float* idx_q_dev,
                                          const int8_t* idx_k_pool_i8_dev,
                                          const uint16_t* idx_k_pool_scale_fp16_dev,
                                          float* idx_scores_scratch_dev,
                                          uint32_t pos0,
                                          uint32_t T,
                                          uint32_t indexer_n_heads,
                                          uint32_t indexer_head_dim,
                                          uint32_t kpool = 4u,
                                          uint32_t indexer_budget = 2048u,
                                          const PagedKvDesc& paged = PagedKvDesc{},
                                          const XeMutableU32Patcher* mut_pos0 = nullptr);

/// Multi-workgroup partitioned histogram radix top-K selector (`P = 8..16` for long context,
/// `P = 16` automatically when recording mutable `mut_pos0` graphs so `pos0 = 0` never freezes
/// `P = 1`) producing exact ascending block IDs and/or per-token `visible_mask_out_dev`
/// bit-identical to single-WG selection (lower-index tie-break).
/// Either `(selected_blocks_out_dev, selected_counts_out_dev)` or `visible_mask_out_dev`
/// (or both) may be non-null; `visible_mask_stride == 0` uses dynamic `seq_stride = pos0 + T`.
/// Obeys CODING_STANDARDS §2.3 (`internal_exec.auto_barrier = true` on all intermediate stages;
/// honors caller `exec.auto_barrier` only on the final emit launch).
Result<void> qsa_indexer_select_compact_partitioned(const XeExecContext& exec,
                                                    const float* idx_scores_scratch_dev,
                                                    uint32_t* selected_blocks_out_dev,
                                                    uint32_t* selected_counts_out_dev,
                                                    uint32_t pos0,
                                                    uint32_t T,
                                                    uint32_t kpool = 4u,
                                                    uint32_t indexer_budget = 2048u,
                                                    uint32_t forced_partitions = 0u,
                                                    const XeMutableU32Patcher* mut_pos0 = nullptr,
                                                    uint8_t* visible_mask_out_dev = nullptr,
                                                    uint32_t visible_mask_stride = 0u);

// ----------------------------------------------------------------------------
// 3. Fused M = 1..8 4-Stream Hyper-Connection Mix/Combine + RMSNorm (+ Q8 Quant)
// ----------------------------------------------------------------------------

/// Fused 4-stream Hyper-Connection collapse/mix (+ optional post-collapse RMSNorm when
/// `apply_rms_norm == true`, optional raw `mixed_out_dev` tap, and optional per-token
/// symmetric `INT8`/`Q8` activation quant `a_i8_out_dev`/`a_scale_out_dev`).
/// Pass `apply_rms_norm = false` (or use `hc_mix_collapse_q8`) to bypass post-collapse RMSNorm
/// completely (no `inv_rms` division, no sum-of-squares reduction).
Result<void> hc_mix_collapse_rms_norm(const XeExecContext& exec,
                                      const float* x_norm_dev,
                                      const float* gate_dev,
                                      const float* w_norm_dev,
                                      float* mixed_out_dev,
                                      float* normed_out_dev,
                                      void* a_i8_out_dev,
                                      float* a_scale_out_dev,
                                      uint32_t T,
                                      uint32_t hc_count,
                                      uint32_t hidden_size,
                                      float eps = 1e-6f,
                                      bool apply_rms_norm = true);

/// Dedicated fused 4-stream Hyper-Connection collapse + per-token symmetric `INT8`/`Q8` quant
/// WITHOUT post-collapse RMSNorm (for mixers whose pre-down 4-stream `grouped_rms_norm` already
/// normalized the streams). Either `mixed_out_dev` or `(a_i8_out_dev, a_scale_out_dev)` (or both)
/// may be non-null.
Result<void> hc_mix_collapse_q8(const XeExecContext& exec,
                                const float* x_norm_dev,
                                const float* gate_dev,
                                float* mixed_out_dev,
                                void* a_i8_out_dev,
                                float* a_scale_out_dev,
                                uint32_t T,
                                uint32_t hc_count,
                                uint32_t hidden_size);

/// Public dispatcher for fused post-subblock HC combine + grouped RMSNorm (+ optional Q8 quant).
Result<void> hc_combine_rms_norm(const XeExecContext& exec,
                                 float* res_hc_dev,
                                 const float* y_dev,
                                 const float* inject_dev,
                                 const float* w_norm_dev,
                                 float* x_norm_dev,
                                 uint32_t* a_i8_out_dev,
                                 float* a_scale_out_dev,
                                 uint32_t T,
                                 uint32_t hc_count,
                                 uint32_t hidden_size,
                                 float eps = 1e-6f);

/// Public dispatcher for fused shared-expert gate-add + HC combine + grouped RMSNorm (`M = 1..8`).
Result<void> shared_gate_hc_combine_rms_norm(const XeExecContext& exec,
                                             const float* x_dev,
                                             const float* w_sh_gate_scalar_dev,
                                             const float* sh_out_dev,
                                             const float* y_old_dev,
                                             float* res_hc_dev,
                                             const float* inject_dev,
                                             const float* w_norm_dev,
                                             float* x_norm_dev,
                                             uint32_t T,
                                             uint32_t hc_count,
                                             uint32_t hidden_size,
                                             float eps = 1e-6f);

// ============================================================================
// v1.7 Ticket 01: Split-S Compact-Block Q8G32 Sparse Attention (M = 1..8)
// ============================================================================

/// Mutable `pos0` kernel argument index in `qsa_flash_compact_gqa8_split_q8g32_kernel`.
inline constexpr uint32_t kQsaCompactSplitPos0ArgIndex = 9u;

/// Launch plan for `qsa_flash_compact_gqa8_split_q8g32` (pure host-testable descriptor).
struct QsaCompactSplitPlan {
  uint32_t num_splits = 0u;
  uint32_t split_wgs = 0u;
  uint32_t split_wg_size = 128u;
  uint32_t reduce_wgs = 0u;
  uint32_t reduce_wg_size = 64u;
  uint32_t max_blocks = 0u;
  uint32_t use_compact = 0u;
  uint32_t pos0_arg_index = kQsaCompactSplitPos0ArgIndex;
  size_t scratch_bytes = 0u;
};

/// Pure Split-S planner targeting `>= 64` WGs across `M = 1..8` (clamped to `[1, 32]` so
/// `qsa_flash_decode_gqa8_reduce_kernel` stays on its zero-SLM parallel-lane fast path, and
/// capped by `max_blocks` when `max_blocks > 0`). Returns `0u` on invalid geometry.
uint32_t qsa_compact_split_choose_splits(uint32_t M,
                                         uint32_t num_q_heads,
                                         uint32_t num_kv_heads,
                                         uint32_t max_blocks) noexcept;

/// Validate shape/budget arguments and build the 2-stage launch plan & scratch size for
/// `qsa_flash_compact_gqa8_split_q8g32`. When `reg_mut == true`, forces `use_compact = 1u`
/// so pre-recorded mutable graphs recorded at `pos0 = 0` never freeze dense mode.
Result<QsaCompactSplitPlan> qsa_compact_split_make_plan(uint32_t pos0,
                                                        uint32_t T,
                                                        uint32_t num_q_heads,
                                                        uint32_t num_kv_heads,
                                                        uint32_t head_dim,
                                                        uint32_t kpool,
                                                        uint32_t indexer_budget,
                                                        bool reg_mut,
                                                        uint32_t forced_splits = 0u) noexcept;

/// Execute a Stage-1 launch callback bracketed by `XeMutableU32Patcher::next_cmd_id` (before)
/// and `register_u32(..., kQsaCompactSplitPos0ArgIndex, value_ptr)` (after). Shared between
/// GPU dispatch and host unit tests; zero heap allocations.
Result<void> qsa_compact_split_with_mut_pos0(const XeMutableU32Patcher* mut_pos0,
                                             Result<void> (*launch_fn)(void* ctx),
                                             void* launch_ctx);

/// Split-S Compact-Block Q8G32 Sparse Attention (`M = 1..8`, `head_dim = 256`, `kpool = 4`).
/// Stage 1 (`qsa_flash_compact_gqa8_split_q8g32_kernel`) iterates strictly over the `<= 512`
/// compact selected block IDs plus the `0..3` causal unpooled tail tokens with zero mask scan
/// and zero cross-row SLM barriers; Stage 2 (`qsa_flash_decode_gqa8_reduce_kernel`) combines
/// splits in FP32 and applies the sigmoid output gate.
/// Supports contiguous (`paged.page_tables_dev == nullptr`) or 64-token paged KV and mutable
/// `pos0` graphs (`mut_pos0`, arg index `9`).
/// Obeys CODING_STANDARDS §1.5 (zero steady-state allocations for `M = 1..8` within the
/// pre-sized 2 MiB split scratch) and §2.3 (`internal_exec.auto_barrier = true` on Stage 1,
/// honoring caller `exec.auto_barrier` only on Stage 2).
Result<void> qsa_flash_compact_gqa8_split_q8g32(const XeExecContext& exec,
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
                                                uint32_t head_dim = 256u,
                                                uint32_t kpool = 4u,
                                                uint32_t indexer_budget = 2048u,
                                                const PagedKvDesc& paged = PagedKvDesc{},
                                                const XeMutableU32Patcher* mut_pos0 = nullptr,
                                                uint32_t forced_splits = 0u);

// ============================================================================
// v1.8 Ticket 03: TreeWY Fused HCW_LAZY DeltaNet Replay & Flush
// ============================================================================

/// Mutable `uint32_t` scalar argument indices in `deltanet_tree_wy_lazy_f4_kernel`
/// (compatible with `PreRecordedCmdList::register_mutable_u32_arg`).
inline constexpr uint32_t kDeltaNetTreeWyLazySwapArgIndex = 7u;
inline constexpr uint32_t kDeltaNetTreeWyLazyBArgIndex = 9u;
inline constexpr uint32_t kDeltaNetTreeWyLazyAnc0ArgIndex = 16u;  ///< `16..23` (`anc_packed[0..7]`)
inline constexpr uint32_t kDeltaNetTreeWyLazyParentLoArgIndex = 24u;
inline constexpr uint32_t kDeltaNetTreeWyLazyParentHiArgIndex = 25u;
inline constexpr uint32_t kDeltaNetTreeWyLazyPrevPathLoArgIndex = 29u;
inline constexpr uint32_t kDeltaNetTreeWyLazyPrevPathHiArgIndex = 30u;
inline constexpr uint32_t kDeltaNetTreeWyLazyPrevCommitNArgIndex = 31u;

/// Mutable `uint32_t` scalar argument indices in `deltanet_tape_tree_commit_f4_kernel`.
inline constexpr uint32_t kDeltaNetTapeTreeCommitSwapArgIndex = 5u;
inline constexpr uint32_t kDeltaNetTapeTreeCommitPathLoArgIndex = 6u;
inline constexpr uint32_t kDeltaNetTapeTreeCommitPathHiArgIndex = 7u;
inline constexpr uint32_t kDeltaNetTapeTreeCommitNArgIndex = 8u;

/// Optional mutable `uint32_t` patcher descriptor for `deltanet_tree_wy_lazy` when recording a
/// mutable `PreRecordedCmdList`. Any null `*_ptr` leaves that scalar argument static.
struct DeltaNetTreeWyLazyMutArgs {
  void* user = nullptr;
  Result<uint64_t> (*next_cmd_id)(void* user) = nullptr;
  Result<void> (*register_u32)(void* user,
                               uint64_t cmd_id,
                               uint32_t arg_index,
                               const uint32_t* value_ptr) = nullptr;
  const uint32_t* swap_ptr = nullptr;
  const uint32_t* b_ptr = nullptr;
  const uint32_t* anc_packed_ptrs[8] = {};
  const uint32_t* parent_lo_ptr = nullptr;
  const uint32_t* parent_hi_ptr = nullptr;
  const uint32_t* prev_path_lo_ptr = nullptr;
  const uint32_t* prev_path_hi_ptr = nullptr;
  const uint32_t* prev_commit_n_ptr = nullptr;

  bool active() const noexcept {
    if (user == nullptr || next_cmd_id == nullptr || register_u32 == nullptr) return false;
    if (swap_ptr || b_ptr || parent_lo_ptr || parent_hi_ptr || prev_path_lo_ptr ||
        prev_path_hi_ptr || prev_commit_n_ptr) {
      return true;
    }
    for (const uint32_t* p : anc_packed_ptrs) {
      if (p != nullptr) return true;
    }
    return false;
  }
};

/// `TreeWY + HCW_LAZY` fused rank-1 DeltaNet replay + snapshot-free tree verification (`B <= 16`).
/// - When `prev_commit_n > 0`: applies `prev_commit_n` rank-1 updates along
///   `(prev_path_lo, prev_path_hi)` in registers on each loaded FP32 `S_pre` element, writes back
///   committed `S_pre` once in-place, and projects the updated state onto the current tree (`1`
///   DRAM read + `1` DRAM write, zero separate rollback/commit pass, 100% FP32 exact).
/// - When `prev_commit_n == 0`: reads `S_pre` strictly read-only with zero DRAM writes.
/// - `prev_tape_delta_dev` / `prev_tape_decay_dev` must not alias `tape_delta_dev` / `tape_decay_dev`.
Result<void> deltanet_tree_wy_lazy(const XeExecContext& exec,
                                   const float* q_dev,
                                   const float* k_dev,
                                   const float* v_dev,
                                   const float* g_d_dev,
                                   const float* beta_dev,
                                   float* state_a_dev,
                                   float* state_b_dev,
                                   uint32_t swap,
                                   float* out_dev,
                                   uint32_t B,
                                   uint32_t num_k_heads,
                                   uint32_t head_k_dim,
                                   uint32_t num_v_heads,
                                   uint32_t head_v_dim,
                                   float* tape_delta_dev,
                                   float* tape_decay_dev,
                                   const TreeTopologyPacked& topo,
                                   const float* prev_k_dev = nullptr,
                                   const float* prev_tape_delta_dev = nullptr,
                                   const float* prev_tape_decay_dev = nullptr,
                                   uint32_t prev_path_lo = 0u,
                                   uint32_t prev_path_hi = 0u,
                                   uint32_t prev_commit_n = 0u,
                                   const DeltaNetTreeWyLazyMutArgs* mut_args = nullptr);

/// Materialize any pending lazy DeltaNet commit (`prev_commit_n` steps along
/// `prev_path_lo`/`prev_path_hi`) into the authoritative state buffer via
/// `deltanet_tape_tree_commit_f4_kernel` before turn end, slot park, prefix checkpoint capture,
/// or context switch.
/// - When `prev_commit_n == 0`: immediate zero-launch no-op (`Result<void>::Ok()`).
/// - When `pending_commit_n_out != nullptr`: resets `*pending_commit_n_out = 0u` upon success so
///   repeated flushes are strictly idempotent.
Result<void> flush_lazy_deltanet_commit(const XeExecContext& exec,
                                        const float* prev_k_dev,
                                        const float* prev_tape_delta_dev,
                                        const float* prev_tape_decay_dev,
                                        float* state_a_dev,
                                        float* state_b_dev,
                                        uint32_t swap,
                                        uint32_t prev_path_lo,
                                        uint32_t prev_path_hi,
                                        uint32_t prev_commit_n,
                                        uint32_t num_k_heads,
                                        uint32_t head_k_dim,
                                        uint32_t num_v_heads,
                                        uint32_t head_v_dim,
                                        uint32_t* pending_commit_n_out = nullptr);

// ============================================================================
// v1.8 Ticket 03: Tree-Aware Compact Split-S 200K QSA & Dynamic `comp_k` Scoring
// ============================================================================

/// Lossless `QSA_SKIP` predicate: returns `true` iff all tokens in `[0 .. pos0 + B - 1]` fit
/// within the QSA token `budget` (`pos0 + B <= budget`), allowing callers to skip `idx_q`/`idx_k`
/// projections, indexer scoring, and top-K selection with zero numerical difference.
/// Uses 64-bit unsigned addition to prevent `uint32_t` wraparound on extreme inputs.
inline constexpr bool qsa_skip_indexer(uint32_t pos0,
                                       uint32_t B,
                                       uint32_t budget = 2048u) noexcept {
  return (static_cast<uint64_t>(pos0) + static_cast<uint64_t>(B)) <=
         static_cast<uint64_t>(budget);
}

/// Mutable `uint32_t` scalar argument indices in `qsa_flash_compact_gqa8_split_tree_q8g32_kernel`.
inline constexpr uint32_t kQsaCompactSplitTreePos0ArgIndex = 9u;
inline constexpr uint32_t kQsaCompactSplitTreeBArgIndex = 10u;
inline constexpr uint32_t kQsaCompactSplitTreeUseCompactArgIndex = 15u;
inline constexpr uint32_t kQsaCompactSplitTreeAnc0ArgIndex = 16u;  ///< `16..23` (`anc_packed[0..7]`)

/// Optional mutable `uint32_t` patcher descriptor for `qsa_flash_compact_gqa8_split_tree_q8g32`
/// and tree QSA indexer stages when recording a mutable `PreRecordedCmdList`.
/// - `use_compact_ptr` (optional): allows a single pre-recorded mutable graph to toggle
///   `use_compact = 0u` (`QSA_SKIP` when `qsa_skip_indexer(pos0, B, budget)` is true) vs
///   `2u`/`1u` (`pos0 + B > budget`) dynamically per step; alternatively, callers may record a
///   separate short-context `QSA_SKIP` graph (omitting `idx_q`/`idx_k` projections & indexer
///   stages altogether) below `budget` and switch to the full compact graph once `pos0 + B > budget`.
struct QsaTreeMutArgs {
  void* user = nullptr;
  Result<uint64_t> (*next_cmd_id)(void* user) = nullptr;
  Result<void> (*register_u32)(void* user,
                               uint64_t cmd_id,
                               uint32_t arg_index,
                               const uint32_t* value_ptr) = nullptr;
  const uint32_t* pos0_ptr = nullptr;
  const uint32_t* b_ptr = nullptr;
  const uint32_t* use_compact_ptr = nullptr;
  const uint32_t* anc_packed_ptrs[8] = {};

  bool active() const noexcept {
    if (user == nullptr || next_cmd_id == nullptr || register_u32 == nullptr) return false;
    if (pos0_ptr != nullptr || b_ptr != nullptr || use_compact_ptr != nullptr) return true;
    for (const uint32_t* p : anc_packed_ptrs) {
      if (p != nullptr) return true;
    }
    return false;
  }
};

/// Build the 2-stage Split-S launch plan & scratch size for `qsa_flash_compact_gqa8_split_tree_q8g32`
/// (`1 <= B <= 16`, `head_dim == 256`, `kpool == 4`).
/// - Targets `Split-S >= 64` WGs across `B = 1..16` and caps scratch strictly inside the pre-sized
///   `2 MiB` split scratch (`CODING_STANDARDS.md §1.5`: zero steady-state allocations).
/// - Sets `use_compact = 0u` when `!reg_mut && (eff_pools <= indexer_budget / kpool)`; when
///   `reg_mut == true`, defaults `use_compact` to `2u` (`include_tree_pools == true`) or `1u`
///   (`include_tree_pools == false`), which callers may either override dynamically via
///   `QsaTreeMutArgs::use_compact_ptr` or pair with a dedicated short-context `QSA_SKIP` graph
///   when `qsa_skip_indexer(pos0, B, indexer_budget)` is true.
Result<QsaCompactSplitPlan> qsa_compact_split_tree_make_plan(uint32_t pos0,
                                                             uint32_t B,
                                                             uint32_t num_q_heads,
                                                             uint32_t num_kv_heads,
                                                             uint32_t head_dim,
                                                             uint32_t kpool,
                                                             uint32_t indexer_budget,
                                                             bool reg_mut,
                                                             bool include_tree_pools = true,
                                                             uint32_t forced_splits = 0u) noexcept;

/// Tree-aware INT8 QSA indexer scoring (`B = 1..16`): scores committed INT8 compressed blocks
/// (`< pos0 / kpool`) in a single DRAM read pass (`qsa_indexer_scores_i8_tree_kernel`), and when
/// `include_tree_pools == true` (`idx_k_raw_cache_fp16_dev != nullptr && idx_k_norm_dev != nullptr`),
/// dynamically scores tree-overlapping 4-token blocks (`>= pos0 / kpool`) along each node's
/// ancestor path (`qsa_indexer_scores_tree_overlap_kernel`) without mutating `idx_k_pool_i8`.
/// Obeys CODING_STANDARDS §2.3 (`internal_exec.auto_barrier = true` on Stage 1).
Result<void> qsa_indexer_scores_i8_tree(const XeExecContext& exec,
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
                                        uint32_t kpool = 4u,
                                        uint32_t indexer_budget = 2048u,
                                        float eps = 1e-6f,
                                        bool include_tree_pools = true,
                                        const PagedKvDesc& paged = PagedKvDesc{},
                                        const QsaTreeMutArgs* mut_args = nullptr);

/// Tree-aware compact top-K block-list selector (`B = 1..16`): emits sorted ascending block IDs
/// into `selected_blocks_out_dev[t * (indexer_budget / kpool) + ...]` and counts into
/// `selected_counts_out_dev[t]` (`0` for dummy zero-mask tree slots).
Result<void> qsa_indexer_select_compact_tree(const XeExecContext& exec,
                                             const float* idx_scores_scratch_dev,
                                             uint32_t* selected_blocks_out_dev,
                                             uint32_t* selected_counts_out_dev,
                                             uint32_t pos0,
                                             uint32_t B,
                                             const uint32_t anc_packed[8],
                                             uint32_t kpool = 4u,
                                             uint32_t indexer_budget = 2048u,
                                             bool include_tree_pools = true,
                                             const QsaTreeMutArgs* mut_args = nullptr);

/// Tree-Aware Split-S Compact-Block Q8G32 Sparse Attention (`B = 1..16`, `head_dim = 256`, `kpool = 4`).
/// Attends over the `<= 512` compact selected 4-token blocks PLUS each node's ancestor-masked
/// tree tail (`anc_packed[0..7]`) across `Split-S >= 64` WGs (`<= 2 MiB` pre-sized split scratch =
/// zero steady-state allocations), then reduces in FP32 and applies the sigmoid output gate.
/// Obeys CODING_STANDARDS §2.3 (`internal_exec.auto_barrier = true` on Stage 1, honoring caller
/// `exec.auto_barrier` only on Stage 2).
Result<void> qsa_flash_compact_gqa8_split_tree_q8g32(const XeExecContext& exec,
                                                     const float* q_dev,
                                                     const float* gate_dev,
                                                     const uint8_t* k_cache_q8g32_dev,
                                                     const uint8_t* v_cache_q8g32_dev,
                                                     const uint32_t* selected_blocks_dev,
                                                     const uint32_t* selected_counts_dev,
                                                     float* attn_pregate_out_dev,
                                                     float* attn_gated_out_dev,
                                                     uint32_t pos0,
                                                     uint32_t B,
                                                     uint32_t num_q_heads,
                                                     uint32_t num_kv_heads,
                                                     const uint32_t anc_packed[8],
                                                     uint32_t head_dim = 256u,
                                                     uint32_t kpool = 4u,
                                                     uint32_t indexer_budget = 2048u,
                                                     bool include_tree_pools = true,
                                                     const PagedKvDesc& paged = PagedKvDesc{},
                                                     const QsaTreeMutArgs* mut_args = nullptr,
                                                     uint32_t forced_splits = 0u);

/// Newly completed compressed pool span after committing `commit_n` accepted tree tokens at `pos0`.
struct QsaTreePoolCommitSpan {
  uint32_t first_pool = 0u;
  uint32_t num_new_pools = 0u;
  uint32_t max_new_pools = 0u;  ///< Upper-bound grid size for mutable command lists (`B <= 16`)
};

/// Overflow-safe computation of `[first_pool, first_pool + num_new_pools)` completed `kpool`-token
/// compressed blocks after compacting `commit_n` winning-path tokens starting at `pos0`.
QsaTreePoolCommitSpan qsa_tree_commit_pool_span(uint32_t pos0,
                                                uint32_t commit_n,
                                                uint32_t kpool = 4u) noexcept;

/// Mutable `uint32_t` scalar argument indices in `qsa_tree_kv_compact_paged_kernel`.
inline constexpr uint32_t kQsaTreeKvCompactPagedPos0ArgIndex = 5u;
inline constexpr uint32_t kQsaTreeKvCompactPagedPathLoArgIndex = 6u;
inline constexpr uint32_t kQsaTreeKvCompactPagedPathHiArgIndex = 7u;
inline constexpr uint32_t kQsaTreeKvCompactPagedCommitNArgIndex = 8u;

/// Optional mutable `uint32_t` patcher descriptor for `qsa_tree_kv_and_pool_i8_commit`.
struct QsaTreeCommitMutArgs {
  void* user = nullptr;
  Result<uint64_t> (*next_cmd_id)(void* user) = nullptr;
  Result<void> (*register_u32)(void* user,
                               uint64_t cmd_id,
                               uint32_t arg_index,
                               const uint32_t* value_ptr) = nullptr;
  const uint32_t* pos0_ptr = nullptr;
  const uint32_t* path_lo_ptr = nullptr;
  const uint32_t* path_hi_ptr = nullptr;
  const uint32_t* commit_n_ptr = nullptr;
  const uint32_t* first_pool_ptr = nullptr;
  const uint32_t* num_new_pools_ptr = nullptr;

  bool active_compact() const noexcept {
    return user != nullptr && next_cmd_id != nullptr && register_u32 != nullptr &&
           (pos0_ptr != nullptr || path_lo_ptr != nullptr || path_hi_ptr != nullptr ||
            commit_n_ptr != nullptr);
  }
  bool active_pools() const noexcept {
    return user != nullptr && next_cmd_id != nullptr && register_u32 != nullptr &&
           (first_pool_ptr != nullptr || num_new_pools_ptr != nullptr);
  }
};

/// In-place forward KV + `idx_k_raw` winning-path compaction (`win_path[i] >= i`,
/// `qsa_tree_kv_compact_paged_kernel`, supporting both contiguous and 64-token paged KV caches)
/// followed by incremental `idx_k_pool_i8` (+ optional `idx_k_pool_cache_fp16`) update
/// (`qsa_indexer_k_pool_i8_append_kernel`) for any newly completed `kpool`-token blocks.
/// - Clean zero-launch no-op when `commit_n == 0` and no mutable patchers are active.
/// - Obeys CODING_STANDARDS §2.3 (`internal_exec.auto_barrier = true` on Stage 1 when Stage 2 runs).
Result<void> qsa_tree_kv_and_pool_i8_commit(const XeExecContext& exec,
                                            void* k_cache_dev,
                                            void* v_cache_dev,
                                            uint16_t* idx_k_raw_cache_fp16_dev,
                                            const float* idx_k_norm_dev,
                                            uint16_t* idx_k_pool_cache_fp16_dev,
                                            int8_t* idx_k_pool_i8_dev,
                                            uint16_t* idx_k_pool_scale_fp16_dev,
                                            uint32_t pos0,
                                            uint32_t path_lo,
                                            uint32_t path_hi,
                                            uint32_t commit_n,
                                            uint32_t kv_row_bytes,
                                            uint32_t indexer_head_dim,
                                            uint32_t rotary_dim,
                                            float rope_theta,
                                            uint32_t kpool = 4u,
                                            float eps = 1e-6f,
                                            const PagedKvDesc& paged = PagedKvDesc{},
                                            const QsaTreeCommitMutArgs* mut_args = nullptr);

}  // namespace arcjet::xe::seq
