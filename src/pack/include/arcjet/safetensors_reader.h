#pragma once

#include <array>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "arcjet/format.h"
#include "arcjet/gguf_reader.h"
#include "arcjet/types.h"

namespace arcjet::pack {

/// Tensor element storage types encountered in HuggingFace safetensors.
enum class SafetensorsDType {
  F32,
  F16,
  BF16,
  F8_E4M3,
  I64,
  U64,
  I32,
  U32,
  I16,
  U16,
  I8,
  U8,
  UNKNOWN,
};

const char* safetensors_dtype_name(SafetensorsDType dt) noexcept;
size_t safetensors_dtype_bytes(SafetensorsDType dt) noexcept;

/// Converts IEEE/OCP FP8 E4M3fn byte to IEEE 754 float32.
float fp8_e4m3fn_to_f32(uint8_t v) noexcept;

/// Converts IEEE 754 binary16 (FP16) to float32 and back.
float fp16_to_f32(uint16_t h) noexcept;
uint16_t f32_to_fp16(float f) noexcept;

/// Converts bfloat16 to float32.
float bf16_to_f32(uint16_t b) noexcept;

/// Metadata for a single tensor in a single or sharded safetensors checkpoint.
struct SafetensorsTensorInfo {
  std::string name;
  uint32_t shard_idx = 0;
  SafetensorsDType dtype = SafetensorsDType::UNKNOWN;
  std::vector<uint64_t> shape;
  uint64_t file_offset = 0;  // Absolute byte offset inside shard file
  uint64_t byte_size = 0;
};

/// Streaming reader for HuggingFace `model.safetensors` / `model.safetensors.index.json`.
class SafetensorsReader {
 public:
  SafetensorsReader() = default;
  ~SafetensorsReader();

  SafetensorsReader(const SafetensorsReader&) = delete;
  SafetensorsReader& operator=(const SafetensorsReader&) = delete;

  /// Opens a model directory, `model.safetensors.index.json`, or single `.safetensors` file.
  Result<void> open(const std::string& path);

  const std::vector<std::string>& shard_paths() const noexcept { return shard_paths_; }
  const std::vector<SafetensorsTensorInfo>& tensors() const noexcept { return tensors_; }
  const SafetensorsTensorInfo* find_tensor(const std::string& name) const noexcept;

  /// Reads raw bytes from a tensor at `[offset, offset + bytes)`.
  Result<void> read_tensor_bytes(const SafetensorsTensorInfo& info,
                                 uint64_t offset,
                                 void* dst,
                                 size_t bytes) const;

  /// Reads an entire tensor as FP32, automatically applying `[128, 128]` blockwise
  /// `weight_scale_inv` dequantization for `F8_E4M3` tensors when a matching scale exists.
  Result<std::vector<float>> read_tensor_as_f32(const std::string& name) const;

  /// Reads `[start_outer, start_outer + count_outer)` outer-dimension slices as FP32
  /// (applying `[128, 128]` blockwise `weight_scale_inv` if `scale_info != nullptr`).
  Result<std::vector<float>> read_tensor_outer_slice_as_f32(
      const SafetensorsTensorInfo& info,
      const SafetensorsTensorInfo* scale_info,
      uint64_t start_outer,
      uint64_t count_outer) const;

  Result<std::vector<uint64_t>> read_tensor_as_u64(const std::string& name) const;

  const PleMetadata& ple_metadata() const noexcept { return ple_; }
  const ArcjetModelConfig& model_config() const noexcept { return model_config_; }
  std::array<uint8_t, 32> source_fingerprint() const;
  std::vector<uint8_t> build_metadata_kv_json() const;

 private:
  void close_all() noexcept;
  Result<void> parse_shard(uint32_t shard_idx, const std::string& path);
  void parse_config_json(const std::string& config_path);
  void populate_ple_metadata();

  std::string base_dir_;
  std::vector<std::string> shard_paths_;
  std::vector<std::FILE*> shard_fps_;
  std::vector<uint64_t> shard_sizes_;
  std::vector<SafetensorsTensorInfo> tensors_;
  ArcjetModelConfig model_config_{};
  PleMetadata ple_{};
};

}  // namespace arcjet::pack
