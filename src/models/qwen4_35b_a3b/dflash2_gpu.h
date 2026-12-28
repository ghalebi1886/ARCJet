#pragma once

// Ticket 05 (v16): Standalone GPU Block Drafter (DFlash2) device runtime provider.
//
// Implements `DFlash2DraftProvider` (`wants_taps() == true`, `max_block_drafts() == 7`,
// `propose_block_v2`) backed by `arcjet::xe::dflash2` AOT OpenCL C (`arl-h` SG=8 XMX) kernels
// and Level Zero `USM_Device` arenas (`<= 2 GiB` per arena, `>= 6 GiB` host `MemAvailable`
// headroom guard, zero steady-state allocations during `propose_block_v2`).
//
// Supports loading:
//   1. Raw HuggingFace RadixArk/incoai BF16 `model.safetensors` (manifest-validated and quantized
//      on-the-fly at `init()` into `W4_XE`/`W8_XE`/`FP16_XE` Xe-Tile Layout), OR
//   2. Pre-packed `.arcjet-dflash2` (`ArcjetReader`, CRC32C-verified), OR
//   3. Synthetic `Dflash2RefWeights` (for deterministic host-emulation parity testing).

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "arcjet/types.h"
#include "arcjet/xe_dispatch.h"
#include "dflash2_config.h"
#include "dflash2_reference.h"
#include "dflash2_seam.h"
#include "mtp_runner.h"
#include "xe_dflash2_dispatch.h"

namespace arcjet::runtime {
class ZeArenaAllocator;
class ZeContext;
class ZeModuleCache;
}  // namespace arcjet::runtime

namespace arcjet::models::qwen4 {

#pragma pack(push, 1)

/// Wire-compatible 128-byte config block for Ticket 01's `.arcjet-dflash2` (`ARCD2\0\0\1`).
struct Dflash2ContainerConfig {
  uint32_t arch_id = 2u;
  uint32_t num_hidden_layers = 5u;
  uint32_t hidden_size = 2048u;
  uint32_t intermediate_size = 6144u;
  uint32_t vocab_size = 248320u;
  uint32_t num_attention_heads = 16u;
  uint32_t num_key_value_heads = 2u;
  uint32_t head_dim = 128u;
  uint32_t sliding_window = 2048u;
  uint32_t block_size = 8u;
  uint32_t mask_token_id = 248077u;
  uint32_t conv_kernel_size = 2u;
  uint32_t conv_group_size = 16u;
  uint32_t selector_rank = 256u;
  uint32_t selector_top_k = 16u;
  uint32_t fc_input_dim = 10240u;
  float rms_norm_eps = 1e-6f;
  double rope_theta = 10000000.0;
  uint32_t target_layer_ids[5] = {19u, 23u, 27u, 31u, 35u};
  uint8_t reserved[32] = {};
};

/// Wire-compatible 256-byte header for Ticket 01's `.arcjet-dflash2` (`ARCD2\0\0\1`).
struct Dflash2ContainerHeader {
  char magic[8] = {'A', 'R', 'C', 'D', '2', '\0', '\0', '\1'};
  uint32_t header_size = 256u;
  uint32_t format_version = 1u;
  uint32_t flags = 1u;
  uint32_t reserved0 = 0u;
  uint64_t config_offset = 0ULL;
  uint64_t config_size = 0ULL;
  uint64_t arena_table_offset = 0ULL;
  uint32_t arena_count = 0u;
  uint32_t tensor_count = 0u;
  uint64_t tensor_table_offset = 0ULL;
  uint64_t metadata_kv_offset = 0ULL;
  uint64_t metadata_kv_size = 0ULL;
  uint8_t reserved_pre_crc[32] = {};
  uint32_t header_crc32c = 0u;
  uint32_t directory_crc32c = 0u;
  uint8_t payload_sha256[32] = {};
  uint8_t source_sha256[32] = {};
  uint8_t reserved[72] = {};
};

#pragma pack(pop)

static_assert(sizeof(Dflash2ContainerConfig) == 128, "Dflash2ContainerConfig must be 128 bytes");
static_assert(sizeof(Dflash2ContainerHeader) == 256, "Dflash2ContainerHeader must be 256 bytes");
static_assert(offsetof(Dflash2ContainerHeader, header_crc32c) == 112,
              "Dflash2ContainerHeader::header_crc32c must be at offset 112");

/// Callback to gather `[count, hidden_size]` FP32 embeddings for `token_ids[0..count-1]`
/// (host token IDs) into `out_hidden_dev` (device or host-emu buffer).
using Dflash2EmbedLookupFn = Result<void> (*)(const xe::XeExecContext& exec,
                                              const uint32_t* token_ids_host,
                                              uint32_t count,
                                              float* out_hidden_dev,
                                              void* user);

/// Callback to score `[count, hidden_size]` FP32 final-normed draft hidden states with the target
/// model's full or pruned draft-vocabulary `lm_head`, writing `[count, *out_vocab_size]` FP32
/// logits into `logits_out_dev`. Sets `*out_vocab_id_map_dev` to nullptr for identity token IDs
/// or to a device `[out_vocab_size]` global-token-ID table for pruned heads.
using Dflash2LmHeadScoreFn = Result<void> (*)(const xe::XeExecContext& exec,
                                              const float* hidden_normed_dev,
                                              uint32_t count,
                                              float* logits_out_dev,
                                              uint32_t* out_vocab_size,
                                              const uint32_t** out_vocab_id_map_dev,
                                              void* user);

/// External target embedding & LM head bindings (the DFlash2 checkpoint ships neither).
struct Dflash2TargetHooks {
  // Option A: custom callbacks (e.g., Runner's W8/W4 embed & Screened/Draft-Vocab LM Head).
  Dflash2EmbedLookupFn embed_fn = nullptr;
  Dflash2LmHeadScoreFn lm_head_fn = nullptr;
  void* user = nullptr;

  // Option B: direct device/host buffers when callbacks are nullptr.
  const float* target_embed_f32_dev = nullptr;  // [vocab_size, hidden_size] FP32
  xe::QuantMatrixView target_lm_head_view{};    // [scorer_vocab, hidden_size]
  const uint32_t* vocab_id_map_dev = nullptr;   // optional [scorer_vocab] global token IDs

  // Upper bound on logits columns written per proposal row (used to pre-size scratch at init()).
  // 0 defaults to `cfg.vocab_size` (or `target_lm_head_view.rows` if set).
  uint32_t max_scorer_vocab = 0u;
};

/// Initialization options for `Dflash2GpuDrafter`.
struct Dflash2GpuInitConfig {
  /// Weight file path: either `.arcjet-dflash2` container or raw BF16 `model.safetensors`.
  std::string weights_path;
  /// Optional HF `config.json` path (when empty, uses verified Qwen4 DFlash2 defaults).
  std::string config_json_path;
  /// Quantization format used when packing raw BF16 safetensors on-the-fly at `init()`.
  ArcjetDType linear_dtype = ArcjetDType::W4_XE;
  uint16_t linear_group_size = 32u;
  /// Storage dtype for predecessor/successor codebooks when loading raw safetensors.
  /// `kW4G32` gives the compact ~222 MiB total footprint; `kBF16` is lossless vs checkpoint.
  xe::dflash2::CodebookDType codebook_dtype = xe::dflash2::CodebookDType::kW4G32;
  /// Verify CRC32C payload checksums when opening `.arcjet-dflash2`.
  bool verify_crc = true;
  /// Test-only escape hatch allowing synthetic tiny dimensions in file-backed `.safetensors`
  /// and `.arcjet-dflash2` round-trip tests (default false = enforce strict Qwen4-35B-A3B dims).
  bool allow_synthetic_dims_for_test = false;
  /// Deterministic RNG seed for unbiased categorical sampling when `req.greedy == false`.
  uint32_t sample_seed = 0x5A17D205u;
  /// Number of isolated conversation KV ring slots to pre-allocate (`1..8`).
  uint32_t max_slots = kDflash2MaxConversationSlots;
  /// Max context tap rows processed per chunk in `append_context_*` (pre-sized scratch).
  uint32_t max_context_chunk = 64u;
  /// v1.9 T03: Shared active-slot lazy tap staging ring capacity (default `kDflash2MaxTapRows`
  /// = 2048 rows = 80 MiB total across all slots, clamped to `ring_capacity_`; 0 -> 2048).
  /// Flushed cleanly on `select_slot()` switch so `<think>` up to 2048 tokens drops zero taps.
  uint32_t lazy_tap_ring_capacity = kDflash2MaxTapRows;
  /// Minimum host `MemAvailable` headroom floor (ADR-0003 default: 6 GiB).
  uint64_t min_host_headroom_bytes = 6ULL * 1024ULL * 1024ULL * 1024ULL;
  /// Test-only override for available host RAM (0 = query live `/proc/meminfo`).
  uint64_t mem_available_override_bytes = 0ULL;
  /// Level Zero handles (nullptr => host-emulation mode using `xe::dflash2::get_host_executor()`).
  runtime::ZeContext* ze_ctx = nullptr;
  runtime::ZeModuleCache* ze_modules = nullptr;
  runtime::ZeArenaAllocator* ze_arena = nullptr;
  /// Target model embedding and LM head hooks.
  Dflash2TargetHooks target_hooks{};
};

/// Verified memory footprint & runtime telemetry snapshot after `init()`.
struct Dflash2GpuMemoryStats {
  uint64_t weight_arena_bytes = 0ULL;
  uint64_t kv_ring_arena_bytes = 0ULL;
  uint64_t lazy_tap_ring_bytes = 0ULL;
  uint64_t scratch_arena_bytes = 0ULL;
  uint64_t host_staging_bytes = 0ULL;
  uint64_t total_device_bytes = 0ULL;
  uint32_t max_slots = 0u;
  uint32_t ring_capacity = 0u;
  bool loaded_from_arcjet_container = false;
};

/// Self-contained SG=8 Xe-Tile packing helpers (bit-identical to `repack_xe.cpp` &
/// `xe_quant_dequant.h`, no dependency on `arcjet_pack_lib`).
uint64_t dflash2_packed_matrix_bytes(ArcjetDType dtype,
                                     uint32_t rows,
                                     uint32_t cols,
                                     uint16_t group_size = 32u) noexcept;
Result<void> dflash2_pack_matrix_f32(ArcjetDType dtype,
                                     uint16_t group_size,
                                     uint32_t rows,
                                     uint32_t cols,
                                     const float* src,
                                     std::vector<uint8_t>& dst);
uint64_t dflash2_packed_codebook_bytes(xe::dflash2::CodebookDType dtype,
                                       uint32_t vocab_size,
                                       uint32_t rank) noexcept;
Result<void> dflash2_pack_codebook_f32(xe::dflash2::CodebookDType dtype,
                                       uint32_t vocab_size,
                                       uint32_t rank,
                                       const float* src,
                                       std::vector<uint8_t>& dst);

/// Standalone GPU Block Drafter (`DFlash2`) provider implementing `DFlash2DraftProvider` v2.
class Dflash2GpuDrafter final : public DFlash2DraftProvider {
 public:
  Dflash2GpuDrafter() = default;
  ~Dflash2GpuDrafter() override;

  Dflash2GpuDrafter(const Dflash2GpuDrafter&) = delete;
  Dflash2GpuDrafter& operator=(const Dflash2GpuDrafter&) = delete;

  /// Initialize from `.arcjet-dflash2` or raw BF16 `model.safetensors`.
  Result<void> init(const Dflash2GpuInitConfig& init_cfg);

  /// Initialize directly from in-memory synthetic `Dflash2RefWeights` (for host-emulation parity
  /// tests on arbitrary dimensions without touching disk).
  Result<void> init_from_ref_weights(const Dflash2RefDims& dims,
                                     const Dflash2RefWeights& weights,
                                     const Dflash2GpuInitConfig& opts);

  /// Release all arenas and reset state cleanly.
  void shutdown() noexcept;

  // ---- DFlash2DraftProvider interface ----
  bool ready() const noexcept override { return ready_; }
  uint32_t propose_block(const float* h_backbone,
                         uint32_t cur_tok,
                         uint32_t k,
                         uint32_t* out_drafts) override;
  uint32_t max_block_drafts() const noexcept override { return cfg_.max_block_drafts(); }
  bool wants_taps() const noexcept override { return true; }
  uint32_t propose_block_v2(const Dflash2BlockRequest& req, Dflash2BlockResult& out) override;

  // ---- Multi-slot sliding-window KV ring management (up to 8 slots, O(1) rollback/reset) ----
  Result<void> select_slot(uint32_t slot_id) noexcept override;
  uint32_t active_slot() const noexcept { return active_slot_; }
  uint32_t max_slots() const noexcept { return max_slots_; }
  Result<void> rollback_slot(uint32_t slot_id, uint32_t drop_rows) noexcept;
  Result<void> rollback_active(uint32_t drop_rows) noexcept override {
    return rollback_slot(active_slot_, drop_rows);
  }
  Result<void> reset_slot(uint32_t slot_id) noexcept override;
  void reset_all_slots() noexcept;
  uint32_t slot_context_len(uint32_t slot_id) const noexcept override;
  uint32_t slot_committed_context_len(uint32_t slot_id) const noexcept;
  uint32_t slot_ring_rows(uint32_t slot_id) const noexcept override;
  uint32_t slot_ring_next(uint32_t slot_id) const noexcept;

  // ---- Context tap ingestion (for prefill & verify tap capture) ----
  Result<void> append_context_taps(const float* const taps[kDflash2MaxTaps],
                                   uint32_t rows,
                                   const uint32_t* positions = nullptr) override;
  Result<void> append_context_concat(const float* taps_concat,
                                     uint32_t rows,
                                     const uint32_t* positions = nullptr);

  // ---- v1.9 T03: Lazy on-GPU tap ring buffering (zero projection stalls during <think>) ----
  /// Append verified tap rows into the active slot's pre-allocated circular lazy tap staging ring
  /// WITHOUT running `fc.weight` or 5-layer K/V projections. When `external_exec != nullptr`,
  /// records ONLY the lightweight `concat_taps_f32` copy onto the caller's open command list
  /// (zero extra submit / fence stall). Wraps cleanly as a ring if pending rows exceed capacity.
  Result<void> buffer_context_taps_lazy(const float* const taps[kDflash2MaxTaps],
                                        uint32_t rows,
                                        const uint32_t* positions = nullptr,
                                        const xe::XeExecContext* external_exec = nullptr);
  /// Project and append all pending lazily-buffered tap rows for the active slot into its KV ring
  /// in ONE batched command-list submission. Zero-cost no-op when `pending_tap_rows() == 0`.
  Result<void> flush_pending_taps();
  uint32_t pending_tap_rows() const noexcept { return pending_tap_rows(active_slot_); }
  uint32_t pending_tap_rows(uint32_t slot_id) const noexcept;
  uint32_t dropped_lazy_tap_rows(uint32_t slot_id) const noexcept;
  uint32_t lazy_tap_capacity() const noexcept { return lazy_tap_capacity_; }
  void discard_pending_taps() noexcept { discard_pending_taps(active_slot_); }
  void discard_pending_taps(uint32_t slot_id) noexcept;
  uint64_t total_lazy_flushes() const noexcept { return total_lazy_flushes_; }

  /// Update target hooks (e.g., switching between full head and dynamic pruned draft head).
  void set_target_hooks(const Dflash2TargetHooks& hooks) noexcept { target_hooks_ = hooks; }

  /// Configure deterministic seed for unbiased stochastic sampling (`req.greedy == false`).
  void set_sample_seed(uint32_t seed) noexcept { sample_seed_ = seed; }
  uint32_t sample_seed() const noexcept { return sample_seed_; }

  const Dflash2Config& config() const noexcept { return cfg_; }
  const Dflash2GpuMemoryStats& memory_stats() const noexcept { return mem_stats_; }

  /// Diagnostic read-only accessors for final-normed proposal hidden states (`[B-1, H]`) and
  /// selector projections (`[B-1, R]`) from the last `propose_block_v2` call.
  const float* last_final_normed_dev() const noexcept { return scratch_.final_norm; }
  const float* last_hidden_proj_dev() const noexcept { return scratch_.hidden_proj; }

 private:
  struct LayerViews {
    const float* input_layernorm = nullptr;
    const float* post_attention_layernorm = nullptr;
    const float* q_norm = nullptr;
    const float* k_norm = nullptr;
    const float* attention_conv_base = nullptr;
    const float* mlp_conv_base = nullptr;
    xe::QuantMatrixView q_proj{};
    xe::QuantMatrixView k_proj{};
    xe::QuantMatrixView v_proj{};
    xe::QuantMatrixView o_proj{};
    xe::QuantMatrixView gate_proj{};
    xe::QuantMatrixView up_proj{};
    xe::QuantMatrixView down_proj{};
    xe::QuantMatrixView attention_conv_proj{};
    xe::QuantMatrixView mlp_conv_proj{};
  };

  struct SlotState {
    uint32_t ring_next = 0u;
    uint32_t ring_rows = 0u;
    uint32_t context_len = 0u;
  };

  struct LazyTapSlotState {
    uint32_t write_pos = 0u;
    uint32_t pending_rows = 0u;
    uint32_t dropped_rows = 0u;
    uint32_t next_pos = 0u;
    bool has_next_pos = false;
  };

  struct SlotKvViews {
    // Per-layer K and V ring buffers ([ring_capacity, kv_dim] FP16) + shared ring_pos [ring_capacity].
    std::vector<uint16_t*> k_ring;
    std::vector<uint16_t*> v_ring;
    uint32_t* ring_pos = nullptr;
  };

  struct ScratchViews {
    float* taps_concat = nullptr;    // [max_ctx_chunk, 5 * H]
    float* ctx_hidden = nullptr;     // [max_ctx_chunk, H]
    float* ctx_norm = nullptr;       // [max_ctx_chunk, H]
    float* ctx_k = nullptr;          // [max_ctx_chunk, kv_dim]
    float* ctx_v = nullptr;          // [max_ctx_chunk, kv_dim]
    uint32_t* ctx_pos = nullptr;     // [max_ctx_chunk]
    float* hidden = nullptr;         // [B, H]
    float* x_norm = nullptr;         // [B, H]
    float* deltas = nullptr;         // [B, 2 * K_conv * G]
    float* prepared = nullptr;       // [B, H]
    float* tmp = nullptr;            // [B, H]
    float* q = nullptr;              // [B, q_dim]
    float* q_rope = nullptr;         // [B, q_dim]
    float* k_blk = nullptr;          // [B, kv_dim]
    float* k_blk_rope = nullptr;     // [B, kv_dim]
    float* v_blk = nullptr;          // [B, kv_dim]
    float* attn_out = nullptr;       // [B, q_dim]
    float* gate = nullptr;           // [B, FF]
    float* up = nullptr;             // [B, FF]
    float* mlp_mid = nullptr;        // [B, FF]
    float* final_norm = nullptr;     // [B - 1, H]
    float* hidden_proj = nullptr;    // [B - 1, R]
    uint32_t* a_f16 = nullptr;       // [max(B, max_ctx_chunk), max_k_pad / 2]
    float* splitk_partial = nullptr; // [max_splitk_floats]
    float* logits = nullptr;         // [B - 1, max_scorer_vocab]
    uint32_t* topk_part_ids = nullptr;
    float* topk_part_vals = nullptr;
    uint32_t* cand_ids = nullptr;    // [B - 1, top_k]
    float* cand_logits = nullptr;    // [B - 1, top_k]
    uint32_t* out_tokens = nullptr;  // [B - 1]
    float* out_probs = nullptr;      // [B - 1, top_k]
    float* inv_freq = nullptr;       // [head_dim / 2]
    uint32_t max_splitk_floats = 0u;
    uint32_t max_k_pad = 0u;
  };

  struct HostStaging {
    uint32_t* out_tokens = nullptr;
    uint32_t* cand_ids = nullptr;
    float* cand_logits = nullptr;
    float* out_probs = nullptr;
    uint32_t* ctx_pos = nullptr;
  };

  Result<void> allocate_kv_and_scratch(const Dflash2GpuInitConfig& init_cfg,
                                       uint64_t weight_bytes);
  Result<void> upload_inv_freq();
  Result<void> load_from_safetensors(const Dflash2GpuInitConfig& init_cfg);
  Result<void> load_from_dflash2_container(const Dflash2GpuInitConfig& init_cfg);
  Result<void> load_from_arcjet_container(const Dflash2GpuInitConfig& init_cfg);
  Result<void> alloc_device_or_host_buf(uint64_t bytes,
                                        void** out_ptr,
                                        std::vector<uint8_t>& host_backing);
  Result<void> upload_bytes(void* dst_dev, const void* src_host, size_t bytes);
  Result<void> download_bytes(void* dst_host, const void* src_dev, size_t bytes);
  Result<void> record_append_context_chunk_concat(const xe::XeExecContext& exec,
                                                  const float* taps_concat_chunk,
                                                  uint32_t chunk_rows,
                                                  const uint32_t* positions_chunk,
                                                  bool positions_already_staged = false);
  Result<void> record_append_context_taps(const xe::XeExecContext& exec,
                                          const float* const taps[kDflash2MaxTaps],
                                          uint32_t rows,
                                          const uint32_t* positions);
  Result<void> record_append_context_concat(const xe::XeExecContext& exec,
                                            const float* taps_concat,
                                            uint32_t rows,
                                            const uint32_t* positions);
  xe::XeExecContext make_exec(bool auto_barrier = true) const noexcept;

  bool ready_ = false;
  bool gpu_mode_ = false;
  Dflash2Config cfg_{};
  Dflash2TargetHooks target_hooks_{};
  Dflash2GpuMemoryStats mem_stats_{};
  xe::dflash2::CodebookDType codebook_dtype_ = xe::dflash2::CodebookDType::kBF16;
  uint32_t sample_seed_ = 0x5A17D205u;

  runtime::ZeContext* ze_ctx_ = nullptr;
  runtime::ZeModuleCache* ze_modules_ = nullptr;
  runtime::ZeArenaAllocator* ze_arena_ = nullptr;

  // Device arenas (when gpu_mode_ == true) or aligned host arenas (host-emu mode).
  void* weight_arena_ptr_ = nullptr;
  void* kv_arena_ptr_ = nullptr;
  void* scratch_arena_ptr_ = nullptr;
  void* host_staging_ptr_ = nullptr;
  std::vector<uint8_t> host_weight_buf_;
  std::vector<uint8_t> host_kv_buf_;
  std::vector<uint8_t> host_scratch_buf_;
  std::vector<uint8_t> host_staging_buf_;

  // Weight views pointing into `weight_arena_ptr_`.
  xe::QuantMatrixView fc_{};
  const float* hidden_norm_ = nullptr;
  const float* final_norm_ = nullptr;
  xe::QuantMatrixView selector_proj_{};
  const void* pred_codebook_ = nullptr;
  const void* succ_codebook_ = nullptr;
  std::vector<LayerViews> layers_;

  // Multi-slot KV rings (`<= 8` slots) & pre-sized scratch views.
  uint32_t max_slots_ = 1u;
  uint32_t active_slot_ = 0u;
  uint32_t ring_capacity_ = 0u;
  uint32_t lazy_tap_capacity_ = 0u;
  uint32_t max_context_chunk_ = 64u;
  uint32_t max_scorer_vocab_ = 0u;
  uint64_t total_lazy_flushes_ = 0ULL;
  std::vector<SlotState> slots_;
  LazyTapSlotState lazy_{};
  std::vector<uint32_t> lazy_pos_;
  float* lazy_taps_ring_dev_ = nullptr;
  std::vector<SlotKvViews> slot_kv_;
  ScratchViews scratch_{};
  HostStaging staging_{};
};

}  // namespace arcjet::models::qwen4
