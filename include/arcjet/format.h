#pragma once

#include <cstddef>
#include <cstdint>

#include "arcjet/types.h"

namespace arcjet {

inline constexpr uint32_t kArcjetFormatVersion = 1;
inline constexpr uint64_t kArcjetArenaAlignment = 2ULL * 1024 * 1024;       // 2 MiB
inline constexpr uint64_t kArcjetMaxArenaBytes = 2ULL * 1024 * 1024 * 1024; // 2 GiB
inline constexpr uint64_t kArcjetTensorAlignment = 64ULL;
inline constexpr uint64_t kArcjetXmxTensorAlignment = 256ULL;

namespace header_flags {
inline constexpr uint32_t kHasMtp = 1u << 0;
inline constexpr uint32_t kMixedPrec = 1u << 1;
inline constexpr uint32_t kHasEmbeddedTokenizer = 1u << 2;
/// Arena layout separates always-active dense layer weights in execution order from
/// per-layer contiguous routed MoE expert arenas (v1.1 Ticket 04b).
inline constexpr uint32_t kLocalityOrdered = 1u << 3;
/// Routed MoE expert tensors (`ffn_{gate,up,down}_exps.weight`) are interleaved per expert
/// (`[gate_e, up_e, down_e]`) with the exact joint expert byte stride recorded in `shape[3]`.
inline constexpr uint32_t kMoeExpertInterleaved = 1u << 4;
/// `W4_XE` matrices were pre-rotated with an orthonormal 32-point Walsh-Hadamard transform
/// along K-blocks of 32 before quantization (ARCJet v1.4 Ticket 51).
inline constexpr uint32_t kHadamardW4 = 1u << 5;
}  // namespace header_flags

#pragma pack(push, 1)

/// Fixed 256-byte `.arcjet` v1 container header (ADR-0002).
struct ArcjetHeader {
  char magic[8] = {'A', 'R', 'C', 'J', '\0', '\0', '\0', '\1'};
  uint32_t header_size = 256;
  uint32_t format_version = kArcjetFormatVersion;
  uint32_t flags = 0;
  uint32_t arch_id = Qwen4Config::arch_id;
  uint64_t model_config_offset = 0;
  uint64_t model_config_size = 0;
  uint64_t arena_table_offset = 0;
  uint32_t arena_count = 0;
  uint32_t tensor_count = 0;
  uint64_t tensor_table_offset = 0;
  uint64_t metadata_kv_offset = 0;
  uint64_t metadata_kv_size = 0;
  uint8_t reserved_pre_crc[32] = {};
  uint32_t header_crc32c = 0;    // CRC32C over header[0..112]
  uint32_t directory_crc32c = 0; // CRC32C over config + arenas + tensors
  uint8_t payload_sha256[32] = {};
  uint8_t source_sha256[32] = {};
  uint8_t reserved[72] = {};
};

/// Fixed 128-byte model hyperparameter block stored in `.arcjet` v1.
struct ArcjetModelConfig {
  uint32_t arch_id = Qwen4Config::arch_id;
  uint32_t num_hidden_layers = Qwen4Config::num_hidden_layers;
  uint32_t hidden_size = Qwen4Config::hidden_size;
  uint32_t vocab_size = Qwen4Config::vocab_size;
  float rms_norm_eps = Qwen4Config::rms_norm_eps;
  uint32_t max_position_embeddings = Qwen4Config::max_position_embeddings;
  uint32_t full_attention_interval = Qwen4Config::full_attention_interval;
  uint32_t hc_count = Qwen4Config::hc_count;
  uint32_t hc_lowrank = Qwen4Config::hc_lowrank;
  uint32_t ple_layer_id = Qwen4Config::ple_layer_id;
  uint32_t deltanet_num_k_heads = Qwen4Config::deltanet_num_k_heads;
  uint32_t deltanet_head_k_dim = Qwen4Config::deltanet_head_k_dim;
  uint32_t deltanet_num_v_heads = Qwen4Config::deltanet_num_v_heads;
  uint32_t deltanet_head_v_dim = Qwen4Config::deltanet_head_v_dim;
  uint32_t qsa_num_attention_heads = Qwen4Config::qsa_num_attention_heads;
  uint32_t qsa_num_kv_heads = Qwen4Config::qsa_num_kv_heads;
  uint32_t qsa_head_dim = Qwen4Config::qsa_head_dim;
  uint32_t qsa_rotary_dim = Qwen4Config::qsa_rotary_dim;
  float qsa_rope_theta = Qwen4Config::qsa_rope_theta;
  uint32_t indexer_budget = Qwen4Config::indexer_budget;
  uint32_t indexer_compress_ratio = Qwen4Config::indexer_compress_ratio;
  uint32_t num_experts = Qwen4Config::num_experts;
  uint32_t num_experts_per_tok = Qwen4Config::num_experts_per_tok;
  uint32_t moe_intermediate_size = Qwen4Config::moe_intermediate_size;
  uint32_t shared_expert_intermediate_size = Qwen4Config::shared_expert_intermediate_size;
  uint32_t mtp_num_hidden_layers = Qwen4Config::mtp_num_hidden_layers;
  uint8_t reserved[24] = {};
};

/// Fixed 64-byte arena descriptor (`byte_size <= 2 GiB`, `2 MiB` aligned).
struct ArcjetArenaDesc {
  uint32_t arena_id = 0;
  uint32_t memory_domain = static_cast<uint32_t>(MemoryDomain::USM_DEVICE);
  uint64_t file_offset = 0;
  uint64_t byte_size = 0;
  uint32_t crc32c = 0;
  uint16_t layer_start = 0;
  uint16_t layer_end = 0;
  uint8_t reserved[32] = {};
};

/// Fixed 128-byte tensor descriptor inside an `.arcjet` arena.
struct ArcjetTensorDesc {
  char name[64] = {};
  uint32_t arena_id = 0;
  uint16_t dtype = static_cast<uint16_t>(ArcjetDType::FP32);
  uint16_t layout = static_cast<uint16_t>(ArcjetLayout::ROW_MAJOR);
  uint8_t ndim = 0;
  uint16_t quant_group_size = 0;
  uint8_t reserved = 0;
  uint64_t shape[4] = {};
  uint64_t arena_offset = 0;
  uint64_t byte_size = 0;
  uint32_t crc32c = 0;
};

/// Fixed 4096-byte page-aligned `.arcjet-engram` v1 container header (ADR-0002).
struct ArcjetEngramHeader {
  char magic[8] = {'A', 'R', 'C', 'E', '\0', '\0', '\0', '\1'};
  uint32_t format_version = kArcjetFormatVersion;
  uint32_t row_dtype = static_cast<uint32_t>(ArcjetDType::IQ4_NL);
  uint64_t num_rows = Qwen4Config::ple_num_rows;
  uint32_t row_dim = Qwen4Config::ple_row_dim;
  uint32_t row_byte_stride = 0;
  uint32_t ple_layer_id = Qwen4Config::ple_layer_id;
  uint32_t ple_ngram_size = Qwen4Config::ple_ngram_size;
  uint32_t ple_heads_per_ngram = Qwen4Config::ple_heads_per_ngram;
  uint32_t ple_eos_token_id = Qwen4Config::eos_token_id;
  uint32_t ple_image_token_id = Qwen4Config::image_token_id;
  uint32_t reserved0 = 0;
  uint64_t ple_layer_multipliers[8] = {};
  uint64_t ple_head_offsets[32] = {};
  uint64_t ple_head_vocab_sizes[32] = {};
  uint64_t data_offset = kArcjetArenaAlignment; // 2 MiB aligned
  uint32_t header_crc32c = 0;                   // CRC32C over header[0..640]
  uint32_t reserved1 = 0;
  uint8_t data_sha256[32] = {};
  uint8_t reserved[3416] = {};
};

#pragma pack(pop)

static_assert(sizeof(ArcjetHeader) == 256, "ArcjetHeader size must be 256 bytes");
static_assert(offsetof(ArcjetHeader, header_crc32c) == 112,
              "ArcjetHeader::header_crc32c must be at offset 112");
static_assert(sizeof(ArcjetModelConfig) == 128, "ArcjetModelConfig size must be 128 bytes");
static_assert(sizeof(ArcjetArenaDesc) == 64, "ArcjetArenaDesc size must be 64 bytes");
static_assert(sizeof(ArcjetTensorDesc) == 128, "ArcjetTensorDesc size must be 128 bytes");
static_assert(sizeof(ArcjetEngramHeader) == 4096, "ArcjetEngramHeader size must be 4096 bytes");
static_assert(offsetof(ArcjetEngramHeader, header_crc32c) == 640,
              "ArcjetEngramHeader::header_crc32c must be at offset 640");

}  // namespace arcjet
