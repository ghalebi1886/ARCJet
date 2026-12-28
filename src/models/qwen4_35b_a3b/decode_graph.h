#pragma once

#include <array>
#include <concepts>
#include <cstdint>
#include <type_traits>
#include <vector>

#include "arcjet/engram_prefetch.h"
#include "arcjet/types.h"
#include "arcjet/xe_decode_v14.h"
#include "arcjet/xe_dispatch.h"
#include "mtp_runner.h"
#include "prerecorded_cmdlist.h"
#include "state.h"
#include "weights.h"
#include "xe_screened_lm_head.h"
#include "xe_token_select.h"
#include "xe_two_level_head.h"
#include "ze_arena.h"
#include "ze_context.h"
#include "ze_module.h"

namespace arcjet::models::qwen4 {

/// Ticket 53 (v1.4): C++20 concept guarding sibling Ticket 51's optional progressive `HI4/LO4`
/// `lm_head` accessors on `Qwen4Weights`, so T53 compiles cleanly both standalone and after T51
/// merges (zero merge conflicts on `weights.{h,cpp}`).
template <typename W>
concept HasHi4Lo4LmHead = requires(const W& w) {
  { w.has_hi4_lo4_lm_head() } -> std::convertible_to<bool>;
  { w.hi4_lo4_lm_head() } -> std::convertible_to<xe::gemv::Hi4Lo4MatrixView>;
};

/// Output mode for the tail of a single-token decode graph after `lm_head`.
enum class DecodeSelectMode : uint8_t {
  FullLogits = 0,       // Copy full [vocab_size] FP32 logits to USM_Host
  Greedy = 1,           // On-device argmax -> 8-byte D2H copy
  TopK = 2,             // On-device radix top-K -> (16 + 8*K)-byte D2H copy
  DualPivotSample = 3,  // On-device Dual-Pivot rejection sampling (`top_k=0/top_p/min_p`) -> 4-byte D2H
  HeadHiddenOnly = 4,   // Stop after final hc_head -> copy mixed_dev [D] for opt-in HI4/LO4 lm_head
};

/// v1.6 Ticket 07: Strict case-insensitive boolean parser for `ARCJET_QSA_RADIX_TOPK`.
/// v1.6 T07: default ON (NAS A/B: KLD identical, long-context qsa_seq faster; set =0 to disable).
bool parse_qsa_radix_topk_env(const char* env_value, bool default_val = true) noexcept;

/// v1.6 Ticket 07: Pure host gate returning the effective `top_k` (`1..64`) when `Qwen4DecodeGraph`
/// may route `lm_head` through the Screened LM Head (`HI6` or `Proxy3`), or `0` when the full
/// exact `W8_XE` `lm_head` MUST run (`FullLogits` / `--score`, `DualPivotSample`, `top_k > 64`,
/// or `compute_z_all == true`).
uint32_t decode_graph_screened_top_k(DecodeSelectMode mode,
                                     uint32_t top_k,
                                     bool compute_z_all) noexcept;

/// v1.8 T08 Review 1 (#10): Effective `TwoLevelScreenedHead` Stage-3 `K2` for `Qwen4DecodeGraph`
/// (`64` greedy, `128` for `TopK (1..128)` and `DualPivotSample` when `min_p <= 0 && top_k <= 128`,
/// `0` when exact full `W8_XE` `lm_head` MUST run).
uint32_t decode_graph_two_level_k2(DecodeSelectMode mode,
                                   uint32_t top_k,
                                   bool compute_z_all,
                                   float min_p = 0.0f) noexcept;

/// v1.8 T08 Re-Review 2 (#3): True when cached DualPivotSample graph must be re-recorded because
/// either `wide_mode` OR Two-Level Screened Head eligibility (`tl_k2`, affected by `min_p`/`top_k`)
/// changed since the graph was recorded.
bool decode_graph_sample_cache_stale(bool cached_wide,
                                     uint32_t cached_tl_k2,
                                     bool req_wide,
                                     uint32_t req_tl_k2) noexcept;

/// Per-stage GPU timing breakdown captured via Level Zero global timestamps (~52 ns ticks).
struct DecodeStageProfile {
  double embed_and_hc_init_us = 0.0;
  double engram_wait_and_copy_us = 0.0;
  double engram_compute_us = 0.0;
  double hc_norm_and_proj_us = 0.0;
  double deltanet_proj_us = 0.0;
  double deltanet_seq_us = 0.0;
  double qsa_proj_us = 0.0;
  double qsa_seq_us = 0.0;  // == qsa_prep_us + qsa_idx_score_us + qsa_idx_select_us + qsa_attn_us
  double qsa_prep_us = 0.0;        // indexer Q/K update (+ QKV prep when unpruned)
  double qsa_idx_score_us = 0.0;   // indexer score sweep over pooled keys
  double qsa_idx_select_us = 0.0;  // top-block selection (pruned: overlapped with QKV prep)
  double qsa_attn_us = 0.0;        // GQA-8 split flash decode + reduce
  double moe_gemv_us = 0.0;
  double moe_seq_us = 0.0;
  double lm_head_us = 0.0;
  double logits_copy_us = 0.0;
  double gpu_total_us = 0.0;
  double host_wall_us = 0.0;
  double host_and_dispatch_overhead_us = 0.0;
  double mutable_update_us = 0.0;
  uint64_t host_bytes_copied = 0;
  uint32_t seq_pos = 0;
  bool used_mutable_graph = false;
};

/// Static Pre-Recorded Level Zero Command List 40-layer single-token decode executor
/// for `Qwen4-35B-A3B`.
///
/// Key properties:
/// - Zero command-list rebuild per token (`ZE_experimental_mutable_command_list` patches only
///   the ~71 dynamic `uint32_t` scalar arguments; token_id upload and logits download are embedded
///   inside the same single command list -> `1 x zeCommandQueueExecuteCommandLists` per token).
/// - Zero heap allocations (`malloc`/`new`) during `execute_step()`.
/// - Overlaps T11 `EngramPrefetcher::prefetch_async()` on CPU P-cores with Embedding + Layers
///   `0 .. ple_layer_id - 1` on Arc 140T using `GpuHostEvent` wait right before Layer `ple_layer_id`.
/// - Eliminates redundant barriers between independent projections (`auto_barrier = false`).
class Qwen4DecodeGraph {
 public:
  Qwen4DecodeGraph() = default;
  ~Qwen4DecodeGraph();

  Qwen4DecodeGraph(const Qwen4DecodeGraph&) = delete;
  Qwen4DecodeGraph& operator=(const Qwen4DecodeGraph&) = delete;

  Result<void> init(runtime::ZeContext* ctx,
                    runtime::ZeModuleCache* modules,
                    runtime::ZeArenaAllocator* allocator,
                    runtime::EngramPrefetcher* engram,
                    const Qwen4Weights* weights,
                    Qwen4State* state,
                    bool deltanet_sigmoid_gate);

  void shutdown() noexcept;

  bool is_ready() const noexcept { return ready_; }
  /// Ticket 32a + Ticket 42: on a conversation slot switch (`state_->slot_base()` changed with
  /// unchanged weight/arena bindings), selects or assigns the 4-way per-`slot_base` LRU cache entry
  /// (`0.00 ms` hit when resident). On an explicit full invalidation (`slot_base` unchanged, reset,
  /// or in-place model/arena swap), clears ALL 4 cached per-slot graph entries.
  void invalidate_recorded() noexcept;
  bool is_mutable_enabled() const noexcept { return mutable_enabled_; }

  uint64_t slot_cache_hits() const noexcept { return slot_cache_policy_.hits(); }
  uint64_t slot_cache_misses() const noexcept { return slot_cache_policy_.misses(); }
  uint64_t slot_cache_evictions() const noexcept { return slot_cache_policy_.evictions(); }
  uint64_t slot_cache_invalidations() const noexcept { return slot_cache_policy_.invalidations(); }

  /// Execute one single-token decode step (`T = 1`) with zero heap allocations.
  /// On success, writes the resulting `[vocab_size]` FP32 logits into `state_->logits_host()`
  /// and optionally sets `*logits_host_out = state_->logits_host()`.
  Result<void> execute_step(uint32_t token_id, const float** logits_host_out = nullptr);

  /// Execute one single-token decode step with on-device GPU greedy argmax (copies only 8 bytes
  /// D2H instead of the full `[vocab_size]` logit vector).
  Result<void> execute_step_greedy(uint32_t token_id,
                                   xe::gemv::TokenSelectGreedyResult* result_out,
                                   bool allow_hi4 = true);

  /// Execute one single-token decode step with on-device GPU top-K candidate selection
  /// (`1 <= top_k <= 256`), copying only `16 + 8 * top_k` bytes D2H.
  Result<void> execute_step_topk(uint32_t token_id,
                                 uint32_t top_k,
                                 bool compute_z_all,
                                 float inv_temperature,
                                 const xe::gemv::TokenSelectTopKOutput** out_ptr,
                                 size_t* bytes_copied_out = nullptr);

  /// Ticket 53 (v1.4): Execute one single-token decode step with on-device GPU Dual-Pivot
  /// rejection sampling supporting `top_k == 0`, `top_p`, and `min_p` (4-byte D2H, zero 993 KB
  /// full-logit download!).
  Result<void> execute_step_sample(uint32_t token_id,
                                   float temperature,
                                   uint32_t top_k,
                                   float top_p,
                                   float min_p,
                                   uint64_t seed64,
                                   uint32_t* token_out,
                                   size_t* bytes_copied_out = nullptr);

  /// Execute one instrumented single-token decode step capturing per-stage Level Zero global
  /// timestamps without inserting any host syncs mid-pass.
  Result<void> profile_step(uint32_t token_id,
                            DecodeStageProfile& profile_out,
                            const float** logits_host_out = nullptr);

  /// Instrumented single-token decode step supporting on-device Greedy / TopK selection modes.
  Result<void> profile_step_select(uint32_t token_id,
                                   DecodeSelectMode mode,
                                   uint32_t top_k,
                                   bool compute_z_all,
                                   float inv_temperature,
                                   DecodeStageProfile& profile_out,
                                   xe::gemv::TokenSelectGreedyResult* greedy_out = nullptr,
                                   const xe::gemv::TokenSelectTopKOutput** topk_out = nullptr,
                                   const float** logits_host_out = nullptr);

 private:
  struct GraphRecordConfig {
    bool use_qsa_mask = false;
    bool enable_timestamps = false;
    DecodeSelectMode select_mode = DecodeSelectMode::FullLogits;
    uint32_t top_k = 0;
    bool compute_z_all = false;
    float inv_temperature = 1.0f;
    float temperature = 1.0f;
    float top_p = 1.0f;
    float min_p = 0.0f;
  };

  Result<void> execute_recorded_graph(runtime::PreRecordedCmdList& active_cl,
                                      uint32_t token_id,
                                      uint32_t pos0,
                                      uint32_t max_visible_pools);

  Result<void> record_graph(runtime::PreRecordedCmdList& cl,
                            const GraphRecordConfig& rec_cfg,
                            runtime::GpuTimestampProfiler* profiler,
                            std::vector<uint32_t>* stage_ts_slots);

  /// v1.6 T07 cold-review fix: rebuild Backbone INT8 indexer pools [built, pool_begin) on the
  /// bound slot before a decode graph reads them (batched decode leaves a gap).
  Result<void> ensure_backbone_i8_pools(uint32_t pool_begin);
  /// Cache regime key: multi-WG partitioned radix top-K is active only at pos >= 32768.
  void arm_radix_regime(bool radix_active) noexcept;
  /// Cache regime key: 3-axis M-RoPE kernels are active only for picture conversations.
  void arm_mrope_regime(bool mrope_active) noexcept;

  Result<void> record_hc_mix(runtime::PreRecordedCmdList& cl,
                             const xe::XeExecContext& exec_nb,
                             const HcLayerWeights& hc,
                             const float* res_hc_dev,
                             bool with_inject);

  runtime::ZeContext* ctx_ = nullptr;
  runtime::ZeModuleCache* modules_ = nullptr;
  runtime::ZeArenaAllocator* allocator_ = nullptr;
  runtime::EngramPrefetcher* engram_ = nullptr;
  const Qwen4Weights* weights_ = nullptr;
  Qwen4State* state_ = nullptr;
  bool ready_ = false;

  runtime::DecodeStepUniform* uniform_host_ = nullptr;
  runtime::GpuHostEvent engram_ready_event_;

  // Pre-allocated on-device token-selection scratch + tiny USM_Host staging buffers (zero decode allocs).
  xe::gemv::TokenSelectScratch select_scratch_{};
  xe::gemv::Hi6ScreenScratch hi6_scratch_{};
  xe::gemv::Proxy3Scratch proxy3_scratch_{};
  void* proxy3_cand_arena_ = nullptr;
  uint32_t* proxy3_cand_ids_dev_ = nullptr;
  float* proxy3_cand_logits_dev_ = nullptr;
  xe::gemv::TwoLevelHeadGpuScratch two_level_scratch_{};
  void* two_level_cand_arena_ = nullptr;
  uint32_t* two_level_cand_ids_dev_ = nullptr;
  float* two_level_cand_logits_dev_ = nullptr;
  float* decode_mixed_host_ = nullptr;  // USM_Host [D] for ARCJET_LM_HEAD_2LVL=cpu (CpuTmac)
  xe::gemv::TokenSelectGreedyResult* greedy_host_ = nullptr;
  xe::gemv::TokenSelectTopKOutput* topk_host_ = nullptr;
  uint32_t* sampled_token_dev_ = nullptr;
  uint32_t* sampled_token_host_ = nullptr;

  // Opt-in progressive HI4/LO4 lm_head scratch (allocated lazily ONLY when ARCJET_LM_HEAD_HI4=1
  // and `HasHi4Lo4LmHead<Qwen4Weights>` is active; zero overhead when off).
  void cleanup_hi4_resources() noexcept;
  bool hi4_ready_ = false;
  bool hi4_bound_recorded_ = false;
  bool hi4_refine_recorded_ = false;
  void* hi4_scratch_dev_ = nullptr;
  float* hi4_z_hi_dev_ = nullptr;
  float* hi4_z_lb_dev_ = nullptr;
  float* hi4_z_ub_dev_ = nullptr;
  float* hi4_part_max_dev_ = nullptr;
  float* hi4_z_cutoff_dev_ = nullptr;
  float* hi4_mixed_host_ = nullptr;
  float* hi4_z_cutoff_host_ = nullptr;
  runtime::PreRecordedCmdList hi4_bound_cl_;
  runtime::PreRecordedCmdList hi4_refine_cl_;

  struct PerSlotDecodeGraphs {
    runtime::PreRecordedCmdList graph_unpruned;
    runtime::PreRecordedCmdList graph_pruned;
    bool unpruned_recorded = false;
    bool pruned_recorded = false;

    runtime::PreRecordedCmdList graph_unpruned_greedy;
    runtime::PreRecordedCmdList graph_pruned_greedy;
    bool unpruned_greedy_recorded = false;
    bool pruned_greedy_recorded = false;

    runtime::PreRecordedCmdList graph_unpruned_topk;
    runtime::PreRecordedCmdList graph_pruned_topk;
    bool unpruned_topk_recorded = false;
    bool pruned_topk_recorded = false;
    uint32_t cached_topk = 0;
    bool cached_topk_z_all = false;
    float cached_topk_inv_temp = 1.0f;

    runtime::PreRecordedCmdList graph_unpruned_sample;
    runtime::PreRecordedCmdList graph_pruned_sample;
    bool unpruned_sample_recorded = false;
    bool pruned_sample_recorded = false;
    bool cached_sample_wide = false;
    uint32_t cached_sample_tl_k2 = 0u;

    runtime::PreRecordedCmdList graph_unpruned_hi4_head;
    runtime::PreRecordedCmdList graph_pruned_hi4_head;
    bool unpruned_hi4_head_recorded = false;
    bool pruned_hi4_head_recorded = false;

    // v1.6 T07 cold-review fix: radix_active = qsa_radix_topk_ && (pos >= 32768) regime key.
    bool radix_regime = false;
    bool radix_regime_valid = false;
    // v2.0 vision drafting: M-RoPE regime key (false = untouched legacy kernels, true = *_mrope).
    bool mrope_regime = false;
    bool mrope_regime_valid = false;

    void clear_recorded() noexcept;
    void shutdown_all() noexcept;
  };

  PerSlotDecodeGraphs& cur_slot_graphs() noexcept { return slot_cache_[active_slot_idx_]; }
  const PerSlotDecodeGraphs& cur_slot_graphs() const noexcept {
    return slot_cache_[active_slot_idx_];
  }
  Result<void> ensure_mutable_cl(runtime::PreRecordedCmdList& cl);
  uint64_t compute_binding_fingerprint() const noexcept;
  void sync_active_slot() noexcept;

  SlotGraphLruPolicy slot_cache_policy_{kMaxSlotGraphCacheWays};
  std::array<PerSlotDecodeGraphs, kMaxSlotGraphCacheWays> slot_cache_{};
  uint32_t active_slot_idx_ = 0u;
  uint32_t bound_slot_base_ = 0u;
  uint64_t binding_fingerprint_ = 0ULL;
  RouterTailConfig router_tail_cfg_{};
  bool mutable_enabled_ = false;

#ifdef ARCJET_ENABLE_GPU
  bool coschedule_moe_enabled_ = true;
  bool deltanet_sigmoid_gate_ = true;
  bool use_ple_ = false;
  bool qsa_i8_verify_enabled_ = false;
  bool qsa_radix_topk_enabled_ = false;
  bool qsa_skip_enabled_ = true;

  // Persistent scalar storage pointed to by mutable argument patch descriptors (zero heap allocs).
  uint32_t patched_pos0_ = 0;
  uint32_t patched_ple_conv_pos_ = 0;
  uint32_t patched_first_pool_ = 0;
  uint32_t patched_num_new_pools_ = 0;
  // v15 ticket 15: adaptive decode split count (mutable arg 10 split / arg 7 reduce) and I8
  // indexer fixed-grid blocks-per-split bound (mutable arg 11).
  uint32_t patched_qsa_splits_ = 32u;
  uint32_t patched_qsa_score_blocks_ = 0u;
  uint32_t patched_sample_inv_temp_bits_ = 0u;
  uint32_t patched_sample_top_p_bits_ = 0u;
  uint32_t patched_sample_min_p_bits_ = 0u;
  uint32_t patched_sample_top_k_ = 0u;
  uint32_t patched_sample_seed_lo_ = 0u;
  uint32_t patched_sample_seed_hi_ = 0u;
  uint32_t patched_hi4_x_norm_bits_ = 0u;
  uint32_t patched_hi4_z_cutoff_bits_ = 0u;
#endif
  std::vector<uint32_t> patched_dn_conv_pos_;
};

}  // namespace arcjet::models::qwen4
