#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "arcjet/checksum.h"
#include "arcjet/format.h"
#include "arcjet/types.h"

namespace arcjet::pack {

/// Rounds `val` up to the next multiple of `align` (must be power of two).
constexpr uint64_t align_up(uint64_t val, uint64_t align) noexcept {
  return (val + align - 1ULL) & ~(align - 1ULL);
}

/// Bit flags stored in `ArcjetTensorDesc::reserved` (byte offset 75, 0 for all legacy tensors).
inline constexpr uint8_t kTensorFlagHasZeroPoint = 1u << 0;
inline constexpr uint8_t kTensorFlagScaleWordZp = 1u << 1;

/// Specification for registering a tensor in `ArcjetWriter`.
struct PlannedTensorInput {
  std::string name;
  ArcjetDType dtype = ArcjetDType::FP32;
  ArcjetLayout layout = ArcjetLayout::ROW_MAJOR;
  uint8_t ndim = 1;
  uint16_t quant_group_size = 0;
  std::array<uint64_t, 4> shape = {};
  uint64_t byte_size = 0;
  uint16_t layer_idx = 0;
  uint8_t group_kind = 1;  // 0=arena0, 1=backbone dense/all, 2=backbone routed MoE (or legacy MTP), 3=MTP
  uint16_t exec_order = 0;        // Within-layer execution order for locality packing
  uint32_t interleave_group = 0;  // 0=standalone; >0=interleaved 3D expert group `[gate_e, up_e, down_e]`
  uint8_t tensor_flags = 0;       // Stored in `ArcjetTensorDesc::reserved` (bit 0 = scale-word ZP for W6_XE/W5_XE)
};

/// Streaming writer for checksummed `.arcjet` v1 containers (ADR-0002).
class ArcjetWriter {
 public:
  explicit ArcjetWriter(uint64_t max_arena_bytes = kArcjetMaxArenaBytes);
  ~ArcjetWriter();

  ArcjetWriter(const ArcjetWriter&) = delete;
  ArcjetWriter& operator=(const ArcjetWriter&) = delete;

  Result<void> open(const std::string& path,
                    const ArcjetModelConfig& config,
                    uint32_t flags,
                    const std::array<uint8_t, 32>& source_sha256,
                    const std::vector<uint8_t>& metadata_kv = {});

  Result<uint32_t> add_tensor_plan(const PlannedTensorInput& spec);
  Result<void> begin_arenas();

  Result<void> write_tensor_chunk(uint32_t tensor_idx, const void* data, size_t size);
  Result<void> finish_tensor(uint32_t tensor_idx);
  Result<void> write_tensor(uint32_t tensor_idx, const void* data, size_t size);

  Result<void> finalize();

  const std::vector<ArcjetArenaDesc>& arenas() const noexcept { return arenas_; }
  const std::vector<ArcjetTensorDesc>& tensors() const noexcept { return tensors_; }
  const ArcjetHeader& header() const noexcept { return header_; }

 private:
  void close_file() noexcept;
  bool seek_to(uint64_t offset) noexcept;
  Result<void> write_bytes(const void* data, size_t bytes);

  uint64_t max_arena_bytes_;
  std::vector<char> stdio_buf_;
  std::FILE* fp_ = nullptr;
  uint64_t cur_file_pos_ = 0;
  bool cur_file_pos_valid_ = false;
  std::string path_;
  ArcjetHeader header_{};
  ArcjetModelConfig config_{};
  std::vector<uint8_t> metadata_kv_;
  std::vector<PlannedTensorInput> plans_;
  std::vector<ArcjetArenaDesc> arenas_;
  std::vector<ArcjetTensorDesc> tensors_;
  std::vector<uint64_t> bytes_written_;
  std::vector<uint32_t> tensor_crcs_;
  std::vector<bool> tensor_finished_;
  bool opened_ = false;
  bool layout_frozen_ = false;
  bool finalized_ = false;
};

/// Streaming reader & verifier for `.arcjet` v1 containers (ADR-0002).
class ArcjetReader {
 public:
  ArcjetReader() = default;
  ~ArcjetReader();

  ArcjetReader(const ArcjetReader&) = delete;
  ArcjetReader& operator=(const ArcjetReader&) = delete;

  Result<void> open(const std::string& path);
  Result<void> verify_payloads(bool verify_tensor_crcs = true) const;

  const ArcjetTensorDesc* find_tensor(const std::string& name) const noexcept;
  Result<void> read_tensor(const std::string& name, void* dst, size_t dst_bytes) const;
  Result<void> read_tensor_slice(uint32_t tensor_idx,
                                 uint64_t offset,
                                 void* dst,
                                 size_t bytes) const;

  const ArcjetHeader& header() const noexcept { return header_; }
  const ArcjetModelConfig& config() const noexcept { return config_; }
  const std::vector<ArcjetArenaDesc>& arenas() const noexcept { return arenas_; }
  const std::vector<ArcjetTensorDesc>& tensors() const noexcept { return tensors_; }
  const std::vector<uint8_t>& metadata_kv() const noexcept { return metadata_kv_; }

 private:
  void close_file() noexcept;

  std::FILE* fp_ = nullptr;
  uint64_t file_size_ = 0;
  ArcjetHeader header_{};
  ArcjetModelConfig config_{};
  std::vector<ArcjetArenaDesc> arenas_;
  std::vector<ArcjetTensorDesc> tensors_;
  std::vector<uint8_t> metadata_kv_;
};

/// Streaming writer for companion `.arcjet-engram` v1 containers (ADR-0002).
class EngramWriter {
 public:
  EngramWriter() = default;
  ~EngramWriter();

  EngramWriter(const EngramWriter&) = delete;
  EngramWriter& operator=(const EngramWriter&) = delete;

  Result<void> open(const std::string& path, const ArcjetEngramHeader& hdr);
  Result<void> write_rows(const void* data, uint64_t num_rows_chunk);
  Result<void> finalize();

  const ArcjetEngramHeader& header() const noexcept { return header_; }

 private:
  void close_file() noexcept;

  std::FILE* fp_ = nullptr;
  ArcjetEngramHeader header_{};
  Sha256 sha_;
  uint64_t rows_written_ = 0;
  bool opened_ = false;
  bool finalized_ = false;
};

/// Streaming reader & verifier for `.arcjet-engram` v1 containers (ADR-0002).
class EngramReader {
 public:
  EngramReader() = default;
  ~EngramReader();

  EngramReader(const EngramReader&) = delete;
  EngramReader& operator=(const EngramReader&) = delete;

  Result<void> open(const std::string& path);
  Result<void> verify_data_sha256() const;
  Result<void> read_rows(uint64_t start_row,
                         uint64_t count,
                         void* dst,
                         size_t dst_bytes) const;

  const ArcjetEngramHeader& header() const noexcept { return header_; }

 private:
  void close_file() noexcept;

  std::FILE* fp_ = nullptr;
  uint64_t file_size_ = 0;
  ArcjetEngramHeader header_{};
};

}  // namespace arcjet::pack
