#pragma once

// Ticket 07 (v15): DFlash2 safetensors manifest reader and checkpoint validator (host only).
//
// Reads the Hugging Face safetensors header of RadixArk/Qwen4-35B-A3B-Dflash2 (no tensor payload
// is loaded), checks the exact 81-tensor BF16 manifest against Dflash2Config, and reports exact
// parameter / data-byte totals.  This is the load-time gate a future GPU provider will call before
// uploading weights; nothing here touches the GPU or the default MTP path.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "arcjet/types.h"
#include "dflash2_config.h"

namespace arcjet::models::qwen4 {

enum class Dflash2TensorDtype : uint8_t {
  kUnknown = 0,
  kBF16 = 1,
  kF16 = 2,
  kF32 = 3,
};

struct Dflash2TensorInfo {
  std::string name;
  Dflash2TensorDtype dtype = Dflash2TensorDtype::kUnknown;
  std::string dtype_name;
  std::vector<uint32_t> shape;
  uint64_t data_begin = 0;  // byte offset relative to start of tensor data section
  uint64_t data_end = 0;

  uint64_t numel() const noexcept {
    uint64_t n = 1;
    for (uint32_t d : shape) n *= static_cast<uint64_t>(d);
    return n;
  }
  uint64_t nbytes() const noexcept { return data_end - data_begin; }
};

struct Dflash2SafetensorsHeader {
  uint64_t header_size = 0;  // JSON header byte length (excludes the 8-byte length prefix)
  uint64_t data_base = 0;    // file offset where tensor data begins (8 + header_size)
  std::vector<Dflash2TensorInfo> tensors;

  const Dflash2TensorInfo* find(const char* name) const noexcept {
    if (name == nullptr) return nullptr;
    for (const auto& t : tensors) {
      if (t.name == name) return &t;
    }
    return nullptr;
  }
};

struct Dflash2ExpectedTensor {
  std::string name;
  Dflash2TensorDtype dtype = Dflash2TensorDtype::kBF16;
  std::vector<uint32_t> shape;
};

/// The exact 81 expected tensors (3 top-level + 5 layers * 15 + 3 selector) in checkpoint order.
std::vector<Dflash2ExpectedTensor> dflash2_expected_tensors(const Dflash2Config& cfg);

/// Parse a safetensors header prefix: 8-byte little-endian JSON length followed by that many JSON
/// bytes.  The byte range [0, size) must include the full header (data payload is not needed).
Result<Dflash2SafetensorsHeader> parse_dflash2_safetensors_header(const uint8_t* bytes,
                                                                  size_t size);

/// Read the safetensors header from a checkpoint file on disk.  Verifies the file is large enough
/// for the header plus the manifest's data region (reported via file_size_out when non-null).
Result<Dflash2SafetensorsHeader> read_dflash2_safetensors_header(const std::string& path,
                                                                 uint64_t* file_size_out = nullptr);

struct Dflash2ManifestStats {
  uint32_t tensor_count = 0;
  uint64_t total_params = 0;
  uint64_t total_data_bytes = 0;
  uint64_t layer_params = 0;
  uint64_t fc_params = 0;
  uint64_t norm_params = 0;
  uint64_t selector_proj_params = 0;
  uint64_t codebook_params = 0;
};

/// Validate a parsed header against cfg: exact tensor set, BF16 dtype, exact shapes, contiguous
/// non-overlapping offsets covering [0, total_data_bytes), and exact byte sizes.
Result<Dflash2ManifestStats> validate_dflash2_manifest(const Dflash2SafetensorsHeader& header,
                                                       const Dflash2Config& cfg);

const char* dflash2_tensor_dtype_name(Dflash2TensorDtype dtype) noexcept;

}  // namespace arcjet::models::qwen4
