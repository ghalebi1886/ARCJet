#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <utility>

namespace arcjet {

/// Canonical tensor and Engram row storage data types in `.arcjet` v1.
enum class ArcjetDType : uint16_t {
  FP32 = 0,
  FP16_XE = 1,
  W8_XE = 2,
  Q8_0_XE = 3,
  W4_XE = 4,
  IQ4_XS_XE = 5,
  Q4_K_XE = 6,
  Q5_K_XE = 7,
  Q6_K_XE = 8,
  W6_XE = 9,
  W5_XE = 10,

  // Companion `.arcjet-engram` row dtypes (128-element rows).
  IQ4_NL = 100,
  Q5_1 = 101,
  Q8_0 = 102,
  W4_ROW128 = 103,
};

/// Memory layout arrangement for a tensor inside an `.arcjet` arena.
enum class ArcjetLayout : uint16_t {
  ROW_MAJOR = 0,
  XE_TILE = 1,
  XE_VNNI2 = 2,
  XE_VNNI4 = 3,
  XE_SG8_NIBBLE = 4,
  ENGRAM_ROW = 5,
};

/// Memory domain for an `.arcjet` arena allocation.
enum class MemoryDomain : uint32_t {
  USM_DEVICE = 0,
  HOST_CPU = 1,
};

/// Structured error codes returned across ARCJet subsystems.
enum class ErrorCode : int32_t {
  OK = 0,
  INVALID_ARGUMENT = 1,
  IO_ERROR = 2,
  CORRUPT_FORMAT = 3,
  CHECKSUM_MISMATCH = 4,
  OUT_OF_MEMORY = 5,
  GPU_ERROR = 6,
  UNSUPPORTED = 7,
  INTERNAL_ERROR = 8,
  /// Ticket 32b: not possible right now, retry later (e.g. no KV rows free while other requests run).
  UNAVAILABLE = 9,
};

/// Zero-overhead result wrapper carrying either a value or an ErrorCode + message.
template <typename T>
class Result {
 public:
  static Result Ok(T val) { return Result(std::move(val)); }

  static Result Err(ErrorCode code, std::string msg = {}) {
    return Result(code, std::move(msg));
  }

  bool ok() const noexcept { return code_ == ErrorCode::OK; }
  ErrorCode error() const noexcept { return code_; }
  const std::string& message() const noexcept { return msg_; }

  const T& value() const& { return val_; }
  T& value() & { return val_; }
  T&& value() && { return std::move(val_); }

 private:
  explicit Result(T val) : code_(ErrorCode::OK), val_(std::move(val)) {}
  Result(ErrorCode code, std::string msg)
      : code_(code == ErrorCode::OK ? ErrorCode::INTERNAL_ERROR : code),
        msg_(std::move(msg)),
        val_{} {}

  ErrorCode code_;
  std::string msg_;
  T val_;
};

template <>
class Result<void> {
 public:
  static Result Ok() { return Result(); }

  static Result Err(ErrorCode code, std::string msg = {}) {
    return Result(code, std::move(msg));
  }

  bool ok() const noexcept { return code_ == ErrorCode::OK; }
  ErrorCode error() const noexcept { return code_; }
  const std::string& message() const noexcept { return msg_; }

 private:
  Result() : code_(ErrorCode::OK) {}
  Result(ErrorCode code, std::string msg)
      : code_(code == ErrorCode::OK ? ErrorCode::INTERNAL_ERROR : code),
        msg_(std::move(msg)) {}

  ErrorCode code_;
  std::string msg_;
};

/// Compile-time hyperparameters for `Qwen4-35B-A3B` (spec.md §5.1).
struct Qwen4Config {
  static constexpr uint32_t arch_id = 1;
  static constexpr uint32_t num_hidden_layers = 40;
  static constexpr uint32_t hidden_size = 2048;
  static constexpr uint32_t vocab_size = 248320;
  static constexpr float rms_norm_eps = 1e-6f;
  static constexpr uint32_t max_position_embeddings = 1048576;
  static constexpr uint32_t full_attention_interval = 4;

  // 4-stream Hyper-Connection
  static constexpr uint32_t hc_count = 4;
  static constexpr uint32_t hc_lowrank = 256;

  // Layer-2 Engram (PLE)
  static constexpr uint32_t ple_layer_id = 2;
  static constexpr uint32_t ple_embed_dim = 2048;
  static constexpr uint32_t ple_conv_kernel_size = 4;
  static constexpr uint32_t ple_dilation = 3;
  static constexpr uint32_t ple_ngram_size = 3;
  static constexpr uint32_t ple_heads_per_ngram = 8;
  static constexpr uint32_t ple_total_heads = 16;
  static constexpr uint64_t ple_num_rows = 160003584ULL;
  static constexpr uint32_t ple_row_dim = 128;

  // Gated DeltaNet (30 Backbone layers)
  static constexpr uint32_t deltanet_num_k_heads = 16;
  static constexpr uint32_t deltanet_head_k_dim = 128;
  static constexpr uint32_t deltanet_num_v_heads = 32;
  static constexpr uint32_t deltanet_head_v_dim = 128;
  static constexpr uint32_t deltanet_conv_channels = 8192;
  static constexpr uint32_t deltanet_conv_kernel = 4;

  // Qwen Sparse Attention (QSA, 10 Backbone layers + MTP)
  static constexpr uint32_t qsa_num_attention_heads = 16;
  static constexpr uint32_t qsa_num_kv_heads = 2;
  static constexpr uint32_t qsa_head_dim = 256;
  static constexpr uint32_t qsa_rotary_dim = 64;
  static constexpr float qsa_rope_theta = 1e7f;
  static constexpr std::array<uint32_t, 3> qsa_mrope_section = {11, 11, 10};

  // QSA Indexer
  static constexpr uint32_t indexer_budget = 2048;
  static constexpr uint32_t indexer_compress_ratio = 4;
  static constexpr uint32_t indexer_head_dim = 128;
  static constexpr uint32_t indexer_n_heads = 4;
  static constexpr uint32_t indexer_kv_heads = 1;

  // MoE / Shared Expert
  static constexpr uint32_t num_experts = 256;
  static constexpr uint32_t num_experts_per_tok = 8;
  static constexpr uint32_t moe_intermediate_size = 512;
  static constexpr uint32_t shared_expert_intermediate_size = 512;

  // MTP Head
  static constexpr uint32_t mtp_num_hidden_layers = 1;

  // Special & stop tokens
  static constexpr uint32_t eos_token_id = 248044;
  static constexpr uint32_t im_start_token_id = 248045;
  static constexpr uint32_t im_end_token_id = 248046;
  static constexpr uint32_t image_token_id = 248056;

  static constexpr bool is_qsa_layer(uint32_t layer_idx) noexcept {
    return layer_idx < num_hidden_layers &&
           (layer_idx % full_attention_interval) == (full_attention_interval - 1);
  }

  static constexpr bool is_deltanet_layer(uint32_t layer_idx) noexcept {
    return layer_idx < num_hidden_layers && !is_qsa_layer(layer_idx);
  }
};

}  // namespace arcjet
