#pragma once

// Ticket 07 (v15): DFlash2 drafter configuration, validation, and pure-host planning helpers.
//
// DFlash2 = RadixArk/Qwen4-35B-A3B-Dflash2 (Apache-2.0): a 5-layer BF16 Qwen3-style block-diffusion
// drafter conditioned on five target hidden-state taps [19, 23, 27, 31, 35], with two-tap grouped
// dynamic convolutions around every attention/MLP sublayer and a rank-256 / top-16 candidate
// selector.  One non-causal forward over a block of 8 tokens [anchor, MASK x 7] produces 7
// proposals for target-layer verification (M = 8 verify rows = anchor + 7 drafts).
//
// Nothing in this header touches the GPU or the default MTP path; it is opt-in scaffolding behind
// ARCJET_DRAFT_PROVIDER=dflash2 (not wired yet: provider loading/runtime are future work).

#include <cstdint>
#include <string>

#include "arcjet/types.h"

namespace arcjet::models::qwen4 {

/// Compile-time / parsed shape facts for the published Qwen4-35B-A3B DFlash2 checkpoint.
/// Default values are the verified config.json of RadixArk/Qwen4-35B-A3B-Dflash2
/// (fetched 2026-12-17; 81 BF16 tensors, 395,158,784 params, 790,317,568 data bytes).
struct Dflash2Config {
  uint32_t num_hidden_layers = 5u;
  uint32_t hidden_size = 2048u;
  uint32_t intermediate_size = 6144u;
  uint32_t vocab_size = 248320u;
  uint32_t max_position_embeddings = 1048576u;
  uint32_t num_attention_heads = 16u;
  uint32_t num_key_value_heads = 2u;
  uint32_t head_dim = 128u;
  uint32_t sliding_window = 2048u;
  uint32_t block_size = 8u;            // anchor + (block_size - 1) = 7 proposals
  uint32_t mask_token_id = 248077u;    // "<|MASK|>"
  uint32_t conv_kernel_size = 2u;
  uint32_t conv_group_size = 16u;
  uint32_t selector_rank = 256u;
  uint32_t selector_top_k = 16u;
  float rms_norm_eps = 1e-6f;
  double rope_theta = 10000000.0;
  bool rope_is_neox_style = true;
  bool is_causal = true;  // config flag; draft block attention is non-causal over the block
  bool tie_word_embeddings = false;
  bool has_embed_tokens = false;
  double output_multiplier = 1.0;
  bool final_logit_softcapping_set = false;
  bool attention_sink_bias = false;
  bool attention_value_scale_set = false;
  std::string attention_mode = "gqa";
  std::string rope_type = "default";

  static constexpr uint32_t kNumTargetLayers = 5u;
  uint32_t target_layer_ids[kNumTargetLayers] = {19u, 23u, 27u, 31u, 35u};

  /// Number of proposals one block produces (block_size - 1 = 7).
  uint32_t max_block_drafts() const noexcept {
    return (block_size > 1u) ? (block_size - 1u) : 0u;
  }
  /// Number of conv channel groups (hidden_size / group_size = 128).
  uint32_t conv_num_groups() const noexcept {
    return (conv_group_size > 0u) ? (hidden_size / conv_group_size) : 0u;
  }
  /// Rows of kernel_projection.weight: 2 sides (prepare/finish) * kernel * groups = 512.
  uint32_t conv_projection_rows() const noexcept {
    return 2u * conv_kernel_size * conv_num_groups();
  }
  uint64_t kv_dim() const noexcept {
    return static_cast<uint64_t>(num_key_value_heads) * head_dim;
  }
};

/// Parse a Hugging Face DFlash2 config.json text into Dflash2Config.
/// Missing required keys, wrong JSON types, or unsupported values return INVALID_ARGUMENT.
Result<Dflash2Config> parse_dflash2_config_json(const char* text, size_t len);

/// Validate the parsed config against the Qwen4-35B-A3B DFlash2 integration invariants
/// (fixed dims, taps [19,23,27,31,35], GQA, block 8, conv kernel 2 / group 16, selector 256/16,
/// no logit softcapping / multiplier / sink bias / value scale).
Result<void> validate_dflash2_config(const Dflash2Config& cfg);

/// Map a zero-based Qwen4 backbone attention layer index to the tap slot whose hidden state must be
/// captured. Per the DFlash2 training/reference contract (Radiance PR #808; SGLang Qwen4 taps), the
/// tap for target layer id i is the *block input of layer i+1*: the attention input after the
/// hyper-connection mix and its norm. That is layer 20, 24, 28, 32, 36 in ARCJet's 0-based backbone
/// (state_->mixed_dev right after the layer's hc_attn mix). Returns false for other layers.
bool dflash2_tap_slot_for_attention_layer(uint32_t zero_based_layer, uint32_t* slot) noexcept;

/// Storage formats considered for the drafter weights (bytes/param are approximate).
enum class Dflash2StorageDtype : uint8_t {
  kBF16 = 0,  // published checkpoint: 2.0 B/param
  kFP16 = 1,  // 2.0 B/param
  kW8XE = 2,  // ~8 bits + per-32 FP16 scale -> 1.0625 B/param
  kW4XE = 3,  // ~4 bits + per-32 FP16 scale -> 0.5625 B/param
};
double dflash2_bytes_per_param(Dflash2StorageDtype dtype) noexcept;

/// Exact parameter counts derived from cfg (must match the real checkpoint manifest when cfg is
/// the published config: 395,158,784 params total).
struct Dflash2ParamCounts {
  uint64_t layer_params = 0;
  uint64_t fc_params = 0;
  uint64_t norm_params = 0;
  uint64_t selector_proj_params = 0;
  uint64_t codebook_params = 0;
  uint64_t total_params() const noexcept {
    return layer_params + fc_params + norm_params + selector_proj_params + codebook_params;
  }
};
Dflash2ParamCounts dflash2_param_counts(const Dflash2Config& cfg) noexcept;

/// Pure-host memory budget for one resident draft slot (no GPU pointers).
struct Dflash2MemoryPlan {
  uint64_t total_bf16_bytes = 0;
  uint64_t backbone_fc_selector_bf16_bytes = 0;  // all weights except the two codebooks
  uint64_t layer_bf16_bytes = 0;
  uint64_t fc_bf16_bytes = 0;
  uint64_t codebook_bf16_bytes = 0;
  uint64_t storage_weight_bytes = 0;     // whole checkpoint at storage
  uint64_t draft_kv_row_bytes = 0;       // 5 layers * 2 (K,V) * kv_dim * 2 B (BF16 KV) = 5,120 B
  uint64_t draft_kv_ring_bytes = 0;      // (sliding_window + block_size) rows, ring cache
  uint64_t draft_kv_full_context_bytes_32k = 0;  // 32K rows BF16 (168 MB) - why the ring matters
  uint64_t tap_capture_bytes_prefill_chunk = 0;  // 5 taps * chunk * hidden * FP32
  uint64_t tap_capture_bytes_verify_m8 = 0;      // 5 taps * 8 rows * hidden * FP32
  uint64_t codebook_gather_bytes_per_step = 0;   // per-step sparse selector gather (BF16)
};

Dflash2MemoryPlan dflash2_memory_plan(const Dflash2Config& cfg,
                                      Dflash2StorageDtype storage,
                                      uint32_t prefill_chunk_tokens = 2048u) noexcept;

/// Draft ring-cache occupancy plan for one block step.
struct Dflash2WindowPlan {
  uint32_t ring_capacity = 0u;         // sliding_window + block_size
  uint32_t visible_context_keys = 0u;  // min(context_len, sliding_window)
  uint32_t append_rows = 0u;           // rows to append (clamped to ring capacity)
  bool wraps = false;                  // new rows overwrite older ring slots
};
Dflash2WindowPlan plan_dflash2_window(const Dflash2Config& cfg,
                                      uint32_t context_len,
                                      uint32_t append_rows) noexcept;

/// First-order latency model (memory-bound, single 8-row block pass) for feasibility planning.
/// Assumes weights are streamed once per block at bandwidth_gbps and the target's W4 draft shadow
/// head (Ticket 13) is reused; the full 248,320-row W8 head would cost ~5.6 ms alone.
struct Dflash2CostModel {
  double bandwidth_gbps = 93.51;        // measured LPDDR5X streaming ceiling (v15 spec)
  double subset_head_rows = 41312.0;    // Ticket 13/42 draft shadow head rows
  double head_bytes_per_param = 0.5625; // W4_XE shadow head
  double hidden_bytes_per_param = 2.0;  // draft hidden computed in FP32/FP16
  double kernel_efficiency = 1.0;       // 1.0 = pure bandwidth floor
};
/// Approximate bytes streamed per draft block: drafter backbone+fc+selector_proj weights at
/// storage, plus the W4 subset head (read once for all 7 proposal rows), plus context KV ring.
uint64_t dflash2_draft_bytes_per_block(const Dflash2Config& cfg,
                                       Dflash2StorageDtype storage,
                                       const Dflash2CostModel& model = {}) noexcept;
/// Approximate latency (ms) of one 7-proposal draft block.
double dflash2_draft_latency_ms(const Dflash2Config& cfg,
                                Dflash2StorageDtype storage,
                                const Dflash2CostModel& model = {}) noexcept;

}  // namespace arcjet::models::qwen4
