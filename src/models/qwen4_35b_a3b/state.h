#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "arcjet/format.h"
#include "arcjet/types.h"
#include "qwen4_kv_quant.h"
#include "vision_rows.h"
#include "ze_arena.h"

namespace arcjet::models::qwen4 {

struct DeltaNetLayerState {
  float* ssm_state = nullptr;          // [num_v_heads, head_k_dim, head_v_dim] FP32 (when !bf16)
  uint16_t* ssm_state_bf16 = nullptr;  // [num_v_heads, head_k_dim, head_v_dim] BF16 (when bf16)
  float* conv_state = nullptr;         // [3, conv_ch] FP32
  uint32_t conv_pos = 0;
};

struct QsaLayerState {
  uint16_t* k_cache = nullptr;     // [max_seq_len, num_kv_heads * head_dim] FP16 / Q8G32 / NvFp4
  uint16_t* v_cache = nullptr;     // [max_seq_len, num_kv_heads * head_dim] FP16 / Q8G32 / NvFp4
  uint16_t* idx_k_raw = nullptr;   // [max_seq_len, indexer_head_dim] FP16
  uint16_t* idx_k_pool = nullptr;  // [max_seq_len / kpool, indexer_head_dim] FP16
  // Ticket 52 (v1.4): Optional HISA & INT8 indexer caches (null unless opt-in env enabled)
  uint16_t* super_k_fp16 = nullptr;         // [max_super_pools, indexer_head_dim] FP16
  float* super_rmax = nullptr;              // [max_super_pools] FP32
  int8_t* idx_k_pool_i8 = nullptr;          // [max_pool_pools, indexer_head_dim] INT8
  uint16_t* idx_k_pool_scale_fp16 = nullptr;  // [max_pool_pools] FP16
};

struct Qwen4ScratchRange {
  uint64_t offset = 0;
  uint64_t bytes = 0;
};

struct Qwen4StateLayout {
  uint32_t max_seq_len = 0;
  uint32_t kv_pool_rows = 0;
  uint32_t max_chunk = 0;
  uint32_t kpool = 4u;
  uint32_t max_top_blocks = 512u;
  uint32_t qsa_idx_score_tile_rows = 0;
  uint32_t qsa_visible_mask_rows = 0;
  uint32_t engram_host_rows = 0;
  uint32_t gate_hc_rows = 0;
  bool compact_qsa = true;

  // Persistent Core + HC + Logits region (never aliased with sub-block scratch)
  Qwen4ScratchRange token_ids{};
  Qwen4ScratchRange tok_emb{};
  Qwen4ScratchRange res_hc{};
  Qwen4ScratchRange x_norm{};
  Qwen4ScratchRange down_inject{};
  Qwen4ScratchRange lo{};
  Qwen4ScratchRange inject{};
  Qwen4ScratchRange gate_hc{};
  Qwen4ScratchRange mixed{};
  Qwen4ScratchRange mixed_f16{};
  Qwen4ScratchRange y_sub{};
  Qwen4ScratchRange logits{};
  uint64_t persistent_core_hc_bytes = 0;

  // Mutually-exclusive sub-block union {PLE | DeltaNet | QSA | MoE}
  Qwen4ScratchRange ple_emb{};
  Qwen4ScratchRange ple_key{};
  Qwen4ScratchRange ple_val{};
  Qwen4ScratchRange ple_scratch{};
  Qwen4ScratchRange ple_debug_gate{};
  Qwen4ScratchRange ple_debug_gated{};
  Qwen4ScratchRange ple_debug_conv{};
  uint64_t ple_branch_bytes = 0;

  Qwen4ScratchRange dn_qkvz{};
  Qwen4ScratchRange dn_ba{};
  Qwen4ScratchRange dn_gd{};
  Qwen4ScratchRange dn_beta{};
  Qwen4ScratchRange dn_softplus{};
  Qwen4ScratchRange dn_conv_raw{};
  Qwen4ScratchRange dn_conv_silu{};
  Qwen4ScratchRange dn_q{};
  Qwen4ScratchRange dn_k{};
  Qwen4ScratchRange dn_v{};
  Qwen4ScratchRange dn_o{};
  Qwen4ScratchRange dn_onorm{};
  Qwen4ScratchRange dn_ssm_f32_scratch{};
  uint64_t dn_branch_bytes = 0;

  Qwen4ScratchRange qsa_qg_raw{};
  Qwen4ScratchRange qsa_k_raw{};
  Qwen4ScratchRange qsa_v_raw{};
  Qwen4ScratchRange qsa_q{};
  Qwen4ScratchRange qsa_gate{};
  Qwen4ScratchRange qsa_q_normed{};
  Qwen4ScratchRange qsa_k_normed{};
  Qwen4ScratchRange qsa_idx_q_raw{};
  Qwen4ScratchRange qsa_idx_k_raw{};
  Qwen4ScratchRange qsa_idx_q{};
  Qwen4ScratchRange qsa_selected_blocks{};
  Qwen4ScratchRange qsa_selected_counts{};
  Qwen4ScratchRange qsa_idx_scores{};
  Qwen4ScratchRange qsa_visible_mask{};
  Qwen4ScratchRange qsa_attn_pregate{};
  Qwen4ScratchRange qsa_attn_gated{};
  Qwen4ScratchRange qsa_hisa_coarse_sel{};
  Qwen4ScratchRange qsa_hisa_coarse_cnt{};
  uint64_t qsa_branch_bytes = 0;

  Qwen4ScratchRange moe_router_logits{};
  Qwen4ScratchRange moe_expert_ids{};
  Qwen4ScratchRange moe_expert_weights{};
  Qwen4ScratchRange moe_gate{};
  Qwen4ScratchRange moe_up{};
  Qwen4ScratchRange moe_out{};
  uint64_t moe_branch_bytes = 0;

  uint64_t scratch_arena_bytes = 0;

  uint64_t token_ids_host_bytes = 0;
  uint64_t engram_emb_host_bytes = 0;
  uint64_t logits_host_bytes = 0;
  uint64_t total_state_host_handoff_bytes() const noexcept {
    return token_ids_host_bytes + engram_emb_host_bytes + logits_host_bytes;
  }
};

/// Static GPU (`USM_Device`) sequence state + chunk scratchpads + tiny `< 16 MiB` `USM_Host` handoff.
/// Ticket 32a: copies `bytes` inside one device arena; overlapping ranges are moved in pieces no larger
/// than their distance, in the safe direction (slot moves and compaction).
Result<void> move_device_bytes(runtime::ZeArenaAllocator* alloc, uint8_t* dst, const uint8_t* src,
                               uint64_t bytes);

class Qwen4State {
 public:
  Qwen4State() = default;
  ~Qwen4State();

  Qwen4State(const Qwen4State&) = delete;
  Qwen4State& operator=(const Qwen4State&) = delete;

  static Qwen4StateLayout compute_layout(const ArcjetModelConfig& cfg,
                                         uint32_t indexer_n_heads,
                                         uint32_t indexer_head_dim,
                                         uint32_t ple_embed_dim,
                                         uint32_t max_seq_len,
                                         uint32_t max_chunk,
                                         uint32_t kv_pool_rows = 0u,
                                         KvQuantMode kv_quant = KvQuantMode::Fp16,
                                         bool compact_qsa = true,
                                         bool hc_fuse_up = true) noexcept;

  static uint64_t compute_recurrent_arena_bytes(const ArcjetModelConfig& cfg,
                                                bool dn_state_bf16 = false) noexcept;

  Result<void> allocate(const ArcjetModelConfig& cfg,
                        uint32_t indexer_n_heads,
                        uint32_t indexer_head_dim,
                        uint32_t ple_embed_dim,
                        uint32_t max_seq_len,
                        uint32_t max_chunk,
                        runtime::ZeArenaAllocator* allocator,
                        uint32_t kv_pool_rows = 0u,
                        KvQuantMode kv_quant = KvQuantMode::Fp16,
                        bool compact_qsa = true,
                        bool enable_hisa = false,
                        bool enable_indexer_i8 = false,
                        bool enable_dn_bf16 = false);

  void free_all() noexcept;

  /// Reset sequence position to 0 and zero all recurrent states (DeltaNet + Engram conv1d).
  Result<void> reset();

  /// Ticket 32a (ADR-0005): capacity of the BOUND conversation slot. Every write bound in the engine
  /// (decode graph, MTP draft room, prompt-KV plan, prefill checks) reads this, so nothing can address
  /// a row outside the slot. Equals `max_context_rows()` until a narrower slot is bound.
  uint32_t max_seq_len() const noexcept { return slot_rows_; }
  /// Per-conversation context limit (`ARCJET_CTX_LEN`), sizing QSA mask/indexer scratch buffers.
  uint32_t max_context_rows() const noexcept { return max_seq_len_; }
  /// Total rows every KV / Indexer arena was allocated for (`ARCJET_KV_POOL_ROWS`, default
  /// `ARCJET_CTX_LEN`): the slot pool.
  uint32_t arena_rows() const noexcept { return kv_pool_rows_; }
  /// Active KV cache quantization format (`Fp16` default, `Q8G32` opt-in).
  KvQuantMode kv_quant_mode() const noexcept { return kv_quant_mode_; }
  /// Bytes per token for K (or V) in one QSA layer (1024 B FP16, 576 B Q8G32 for 2x256).
  uint64_t kv_row_bytes() const noexcept { return kv_row_bytes_; }
  /// First arena row of the bound slot (0 until a slot is bound elsewhere).
  uint32_t slot_base() const noexcept { return slot_base_; }
  /// Re-point the QSA KV / Indexer views to rows `[base, base + rows)` of every arena (`base` and
  /// `rows` multiples of 64 and of the Indexer pool ratio; `base + rows <= arena_rows()`). Recorded
  /// graphs that baked the old pointers must be re-recorded by their owners.
  Result<void> bind_kv_rows(uint32_t base, uint32_t rows);
  /// v1.6 T07 cold-review fix: pure watermark clamp (preserve min(built, new_pos / kpool)).
  static uint32_t clamp_i8_watermark(uint32_t built_pools, uint32_t new_pos, uint32_t kpool = 4u) noexcept {
    return std::min(built_pools, new_pos / kpool);
  }
  /// Restore per-slot INT8/HISA watermarks (clamped to `max_pos` tokens) when a slot is rebound.
  void restore_qsa_indexer_aux_watermarks(const std::vector<uint32_t>& i8_pools,
                                          const std::vector<uint32_t>& hisa_super,
                                          uint32_t max_pos) noexcept;
  /// Clamp the live aux watermarks after a tail trim / rewind (preserve valid prefix pools).
  void clamp_qsa_indexer_aux_watermarks(uint32_t max_pos) noexcept;
  /// Device copy of KV / Indexer rows `[0, n)` of the slot at `src_base` to the slot at `dst_base`
  /// (all QSA layers; pooled rows `[0, ceil(n / kpool))`). Overlapping ranges are copied in
  /// non-overlapping pieces in the safe direction.
  Result<void> copy_kv_rows(uint32_t src_base, uint32_t dst_base, uint32_t n);
  /// Ticket 32c: the QSA KV / Indexer views of layer `l` for the slot starting at arena row `base`
  /// (what `bind_kv_rows(base, ...)` would make `qsa_states()[l]`), without binding it. All-null for a
  /// DeltaNet layer. Batched decode uses one view per row (each row is a different conversation).
  QsaLayerState qsa_view_at(size_t l, uint32_t base) const noexcept;
  /// Device bytes of KV / Indexer state per token across all QSA layers (for logs).
  uint64_t kv_bytes_per_token() const noexcept { return kv_bytes_per_row_; }
  uint32_t max_chunk() const noexcept { return max_chunk_; }
  uint32_t qsa_idx_score_tile_rows() const noexcept { return qsa_idx_score_tile_rows_; }
  uint32_t qsa_visible_mask_rows() const noexcept { return qsa_visible_mask_rows_; }
  uint32_t qsa_max_top_blocks() const noexcept { return qsa_max_top_blocks_; }
  uint32_t engram_host_rows() const noexcept { return engram_host_rows_; }
  uint32_t gate_hc_rows() const noexcept { return gate_hc_rows_; }
  bool qsa_compact_scratch() const noexcept { return qsa_compact_scratch_; }
  /// Ticket 52: true when the optional INT8 indexer pool caches were allocated (`ARCJET_QSA_INDEXER_I8`).
  bool qsa_indexer_i8_enabled() const noexcept { return indexer_i8_enabled_; }
  /// v1.6 Ticket 07: true when DeltaNet recurrent states are stored in BF16 (`ARCJET_DN_STATE_BF16`).
  bool deltanet_state_bf16() const noexcept { return dn_state_bf16_; }
  uint64_t scratch_arena_bytes() const noexcept { return scratch_arena_bytes_; }
  uint32_t seq_len() const noexcept { return seq_len_; }
  void set_seq_len(uint32_t s) noexcept { seq_len_ = s; }

  // ---- V05 (ADR-0010 sections 1 and 2): rope state and angle buffers of the bound conversation ----
  /// Rope offset and spans of the bound conversation. Inactive (delta 0, no span) for every
  /// text-only conversation, which is what keeps those rows on the legacy kernels.
  const vision::RopeState& rope() const noexcept { return rope_; }
  void set_rope(const vision::RopeState& r) { rope_ = r; }
  /// USM_Host angle buffers, allocated lazily on the first picture request and never on the
  /// text-only path. Sized once for the model's full `max_chunk` / `max_context_rows` so pointers
  /// stay stable for the entire lifetime of `Qwen4State` and can be safely baked into pre-recorded
  /// mutable decode / MTP / verify command lists.
  static constexpr uint32_t kMaxBatchVisionPoolSlots = 12u;
  Result<void> ensure_vision_rope_buffers(uint32_t rows, uint32_t pools);
  Result<void> ensure_vision_rope_buffers_for_context();
  Result<void> ensure_batch_vision_rope_buffers(uint32_t vis_rows,
                                                uint32_t pos3_rows,
                                                uint32_t pools);
  uint32_t* vision_pos3() noexcept { return vision_pos3_; }
  uint32_t* vision_pool_pos3() noexcept { return vision_pool_pos3_; }
  uint32_t* batch_vision_pos3() noexcept { return batch_vision_pos3_; }
  /// Pool angle buffer for the `vis_ord`-th picture row in a batch (`vis_ord == 0` reuses
  /// `vision_pool_pos3_` at zero extra cost; `vis_ord >= 1` uses lazily allocated per-row slots).
  uint32_t* batch_vision_pool_pos3(uint32_t vis_ord) noexcept {
    if (vis_ord == 0u) return vision_pool_pos3_;
    if (vis_ord < kMaxBatchVisionPoolSlots) return batch_vision_pool_pos3_[vis_ord - 1u];
    return nullptr;
  }
  uint32_t vision_pos3_rows() const noexcept { return vision_pos3_rows_; }
  uint32_t vision_pool_pos3_pools() const noexcept { return vision_pool_pos3_pools_; }

  std::vector<uint32_t>& token_history() noexcept { return token_history_; }
  const std::vector<uint32_t>& token_history() const noexcept { return token_history_; }

  std::vector<DeltaNetLayerState>& deltanet_states() noexcept { return dn_states_; }
  std::vector<QsaLayerState>& qsa_states() noexcept { return qsa_states_; }
  std::vector<uint32_t>& qsa_i8_built_pools() noexcept { return qsa_i8_built_pools_; }
  std::vector<uint32_t>& qsa_hisa_built_super() noexcept { return qsa_hisa_built_super_; }
  void reset_qsa_indexer_aux_watermarks(uint32_t pools = 0u, uint32_t super = 0u) noexcept {
    std::fill(qsa_i8_built_pools_.begin(), qsa_i8_built_pools_.end(), pools);
    std::fill(qsa_hisa_built_super_.begin(), qsa_hisa_built_super_.end(), super);
  }
  float* engram_conv_state() noexcept { return engram_conv_state_; }
  uint32_t& engram_conv_pos() noexcept { return engram_conv_pos_; }
  void* recurrent_arena_dev() noexcept { return recurrent_arena_; }
  uint64_t recurrent_arena_bytes() const noexcept { return recurrent_arena_bytes_; }

  // Tiny USM_Host handoff buffers (total strictly < 16 MiB per ADR-0003)
  uint32_t* token_ids_host() noexcept { return token_ids_host_; }
  float* engram_emb_host() noexcept { return engram_emb_host_; }
  float* logits_host() noexcept { return logits_host_; }

  // Device activation & scratchpad views (inside single <= 2 GiB scratch USM_Device arena)
  uint32_t* token_ids_dev = nullptr;
  float* tok_emb_dev = nullptr;
  float* res_hc_dev = nullptr;
  float* x_norm_dev = nullptr;
  float* down_inject_dev = nullptr;
  float* lo_dev = nullptr;
  float* inject_dev = nullptr;
  float* gate_hc_dev = nullptr;
  float* mixed_dev = nullptr;
  uint16_t* mixed_f16_dev = nullptr;
  float* y_sub_dev = nullptr;

  // PLE scratch
  float* ple_emb_dev = nullptr;
  float* ple_key_dev = nullptr;
  float* ple_val_dev = nullptr;
  float* ple_scratch_dev = nullptr;
  float* ple_debug_gate_dev = nullptr;
  float* ple_debug_gated_dev = nullptr;
  float* ple_debug_conv_dev = nullptr;

  // DeltaNet scratch
  float* dn_qkvz_dev = nullptr;
  float* dn_ba_dev = nullptr;
  float* dn_gd_dev = nullptr;
  float* dn_beta_dev = nullptr;
  float* dn_softplus_dev = nullptr;
  float* dn_conv_raw_dev = nullptr;
  float* dn_conv_silu_dev = nullptr;
  float* dn_q_dev = nullptr;
  float* dn_k_dev = nullptr;
  float* dn_v_dev = nullptr;
  float* dn_o_dev = nullptr;
  float* dn_onorm_dev = nullptr;
  float* dn_ssm_f32_scratch_dev = nullptr;

  // QSA scratch
  float* qsa_qg_raw_dev = nullptr;
  float* qsa_k_raw_dev = nullptr;
  float* qsa_v_raw_dev = nullptr;
  float* qsa_q_dev = nullptr;
  float* qsa_gate_dev = nullptr;
  float* qsa_q_normed_dev = nullptr;
  float* qsa_k_normed_dev = nullptr;
  float* qsa_idx_q_raw_dev = nullptr;
  float* qsa_idx_k_raw_dev = nullptr;
  float* qsa_idx_q_dev = nullptr;
  uint32_t* qsa_selected_blocks_dev = nullptr;
  uint32_t* qsa_selected_counts_dev = nullptr;
  float* qsa_idx_scores_dev = nullptr;
  uint8_t* qsa_visible_mask_dev = nullptr;
  float* qsa_attn_pregate_dev = nullptr;
  float* qsa_attn_gated_dev = nullptr;
  uint32_t* qsa_hisa_coarse_sel_dev = nullptr;
  uint32_t* qsa_hisa_coarse_cnt_dev = nullptr;

  // MoE scratch
  float* moe_router_logits_dev = nullptr;
  uint32_t* moe_expert_ids_dev = nullptr;
  float* moe_expert_weights_dev = nullptr;
  float* moe_gate_dev = nullptr;
  float* moe_up_dev = nullptr;
  float* moe_out_dev = nullptr;

  // Logits output (last token `[vocab_size]` FP32)
  float* logits_dev = nullptr;

 private:
  runtime::ZeArenaAllocator* allocator_ = nullptr;
  ArcjetModelConfig cfg_{};
  uint32_t max_seq_len_ = 0;
  uint32_t kv_pool_rows_ = 0;
  KvQuantMode kv_quant_mode_ = KvQuantMode::Fp16;
  uint32_t max_chunk_ = 0;
  uint32_t qsa_idx_score_tile_rows_ = 0;
  uint32_t qsa_visible_mask_rows_ = 0;
  uint32_t qsa_max_top_blocks_ = 512u;
  uint32_t engram_host_rows_ = 0;
  uint32_t gate_hc_rows_ = 0;
  bool qsa_compact_scratch_ = true;
  bool indexer_i8_enabled_ = false;
  bool dn_state_bf16_ = false;
  uint32_t indexer_head_dim_ = 0;
  uint32_t slot_base_ = 0;
  uint32_t slot_rows_ = 0;
  uint32_t kpool_ = 4;
  uint64_t kv_row_bytes_ = 0;      // K (or V) bytes per row per layer
  uint64_t idx_row_bytes_ = 0;     // Indexer raw-K (and pooled-K) bytes per row per layer
  uint64_t kv_bytes_per_row_ = 0;  // all QSA layers: K + V + raw-K + pooled-K share
  std::vector<QsaLayerState> qsa_arena_views_;  // views at base 0 (the arena starts)
  uint32_t seq_len_ = 0;
  uint32_t engram_conv_pos_ = 0;

  std::vector<void*> kv_arenas_;
  uint64_t kv_arena_bytes_ = 0;
  void* recurrent_arena_ = nullptr;
  uint64_t recurrent_arena_bytes_ = 0;
  void* scratch_arena_ = nullptr;
  uint64_t scratch_arena_bytes_ = 0;

  uint32_t* token_ids_host_ = nullptr;
  float* engram_emb_host_ = nullptr;
  float* logits_host_ = nullptr;

  float* engram_conv_state_ = nullptr;
  std::vector<DeltaNetLayerState> dn_states_;
  std::vector<QsaLayerState> qsa_states_;
  std::vector<uint32_t> qsa_i8_built_pools_;
  std::vector<uint32_t> qsa_hisa_built_super_;
  std::vector<uint32_t> token_history_;

  vision::RopeState rope_{};
  uint32_t* vision_pos3_ = nullptr;
  uint32_t* vision_pool_pos3_ = nullptr;
  uint32_t vision_pos3_rows_ = 0u;
  uint32_t vision_pool_pos3_pools_ = 0u;
  uint32_t* batch_vision_pos3_ = nullptr;
  uint32_t batch_vision_pos3_rows_ = 0u;
  uint32_t* batch_vision_pool_pos3_[kMaxBatchVisionPoolSlots - 1u] = {};
  uint32_t batch_vision_pool_pos3_pools_[kMaxBatchVisionPoolSlots - 1u] = {};
};

}  // namespace arcjet::models::qwen4
