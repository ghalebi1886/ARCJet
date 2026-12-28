#pragma once

#include <array>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "arcjet/format.h"
#include "arcjet/types.h"

namespace arcjet::pack {

/// GGML tensor data type identifiers from GGUF v2/v3.
enum class GgmlType : uint32_t {
  F32 = 0,
  F16 = 1,
  Q4_0 = 2,
  Q4_1 = 3,
  Q5_0 = 6,
  Q5_1 = 7,
  Q8_0 = 8,
  Q8_1 = 9,
  Q2_K = 10,
  Q3_K = 11,
  Q4_K = 12,
  Q5_K = 13,
  Q6_K = 14,
  Q8_K = 15,
  IQ2_XXS = 16,
  IQ2_XS = 17,
  IQ3_XXS = 18,
  IQ1_S = 19,
  IQ4_NL = 20,
  IQ3_S = 21,
  IQ2_S = 22,
  IQ4_XS = 23,
  I8 = 24,
  I16 = 25,
  I32 = 26,
  I64 = 27,
  F64 = 28,
  IQ1_M = 29,
  BF16 = 30,
};

const char* ggml_type_name(GgmlType t) noexcept;
uint32_t ggml_block_size(GgmlType t) noexcept;
uint32_t ggml_type_size(GgmlType t) noexcept;
uint64_t ggml_tensor_byte_size(GgmlType t, const std::array<uint64_t, 4>& gguf_dims, uint8_t ndim) noexcept;

/// Metadata for a single tensor inside a (possibly multi-shard) GGUF checkpoint.
struct GgufTensorInfo {
  std::string name;
  uint32_t shard_idx = 0;
  uint8_t ndim = 1;
  std::array<uint64_t, 4> gguf_dims = {1, 1, 1, 1};       // GGUF [ne0, ne1, ne2, ne3]
  std::array<uint64_t, 4> row_major_shape = {1, 1, 1, 1}; // Reversed canonical [d0, d1, ...]
  GgmlType type = GgmlType::F32;
  uint64_t data_offset_in_shard = 0;  // Absolute byte offset inside shard file
  uint64_t byte_size = 0;
};

/// Extracted Engram (PLE) parameters preserved verbatim from source metadata.
struct PleMetadata {
  bool present = false;
  uint32_t layer_id = Qwen4Config::ple_layer_id;
  uint32_t ngram_size = Qwen4Config::ple_ngram_size;
  uint32_t heads_per_ngram = Qwen4Config::ple_heads_per_ngram;
  uint32_t eos_token_id = Qwen4Config::eos_token_id;
  uint32_t image_token_id = Qwen4Config::image_token_id;
  uint32_t row_dim = Qwen4Config::ple_row_dim;
  std::vector<uint64_t> layer_multipliers;
  std::vector<uint64_t> head_offsets;
  std::vector<uint64_t> head_vocab_sizes;
};

/// Parsed checkpoint-level summary from GGUF KV metadata.
struct GgufSummary {
  uint32_t version = 0;
  std::string architecture;
  std::string model_name;
  uint32_t block_count = Qwen4Config::num_hidden_layers;
  uint32_t embedding_length = Qwen4Config::hidden_size;
  uint32_t vocab_size = Qwen4Config::vocab_size;
  uint32_t context_length = Qwen4Config::max_position_embeddings;
  float rms_norm_eps = Qwen4Config::rms_norm_eps;
  float rope_theta = Qwen4Config::qsa_rope_theta;
  uint32_t full_attention_interval = Qwen4Config::full_attention_interval;
  uint32_t head_count = Qwen4Config::qsa_num_attention_heads;
  uint32_t head_count_kv = Qwen4Config::qsa_num_kv_heads;
  uint32_t head_dim = Qwen4Config::qsa_head_dim;
  uint32_t rotary_dim = Qwen4Config::qsa_rotary_dim;
  uint32_t hc_count = Qwen4Config::hc_count;
  uint32_t hc_lowrank = Qwen4Config::hc_lowrank;
  uint32_t ssm_group_count = Qwen4Config::deltanet_num_k_heads;
  uint32_t ssm_state_size = Qwen4Config::deltanet_head_k_dim;
  uint32_t ssm_time_step_rank = Qwen4Config::deltanet_num_v_heads;
  uint32_t expert_count = Qwen4Config::num_experts;
  uint32_t expert_used_count = Qwen4Config::num_experts_per_tok;
  uint32_t expert_ffn_length = Qwen4Config::moe_intermediate_size;
  uint32_t shared_expert_ffn_length = Qwen4Config::shared_expert_intermediate_size;
  uint32_t nextn_predict_layers = Qwen4Config::mtp_num_hidden_layers;
  uint32_t indexer_budget = Qwen4Config::indexer_budget;
  uint32_t alignment = 32;
  PleMetadata ple;
  bool has_tokenizer = false;
  uint32_t eos_token_id = Qwen4Config::im_end_token_id;
  uint32_t pad_token_id = Qwen4Config::eos_token_id;
  std::string chat_template;
  std::vector<std::string> tokens;
  std::vector<int32_t> token_types;
  std::vector<std::string> merges;
};

/// Streaming multi-shard GGUF v2/v3 reader.
class GgufReader {
 public:
  GgufReader() = default;
  ~GgufReader();

  GgufReader(const GgufReader&) = delete;
  GgufReader& operator=(const GgufReader&) = delete;

  /// Opens a single `.gguf`, split `-00001-of-0000N.gguf` (auto-discovering siblings),
  /// or directory containing `.gguf` shards.
  Result<void> open(const std::string& path);

  const GgufSummary& summary() const noexcept { return summary_; }
  const std::vector<std::string>& shard_paths() const noexcept { return shard_paths_; }
  const std::vector<GgufTensorInfo>& tensors() const noexcept { return tensors_; }
  const GgufTensorInfo* find_tensor(const std::string& name) const noexcept;

  Result<void> read_tensor_bytes(const GgufTensorInfo& info,
                                 uint64_t offset,
                                 void* dst,
                                 size_t bytes) const;

  ArcjetModelConfig to_model_config() const noexcept;
  std::array<uint8_t, 32> source_fingerprint() const;
  std::vector<uint8_t> build_metadata_kv_json() const;

 private:
  void close_all() noexcept;
  Result<void> parse_shard(uint32_t shard_idx, const std::string& path);

  std::vector<std::string> shard_paths_;
  std::vector<std::FILE*> shard_fps_;
  std::vector<uint64_t> shard_sizes_;
  GgufSummary summary_{};
  std::vector<GgufTensorInfo> tensors_;
};

}  // namespace arcjet::pack
