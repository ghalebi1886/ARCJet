#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "arcjet/types.h"

namespace arcjet::pack {

/// One tensor described by a Talus 2.0 \`dense.txt\` manifest line
/// (\`name kind rows cols offset size\`). Kinds: \`f32\`, \`bf16\`, \`f16\`, \`q8_0\`.
struct TalusDenseTensorLayout {
  std::string name;
  std::string kind;
  uint64_t rows = 0;
  uint64_t cols = 0;
  uint64_t offset = 0;
  uint64_t size = 0;
};

/// Built-in exact layout of \`qwen4-35b-a3b-mtp-draft-head.bin\` (Talus 2.0 Qwen4-35B-A3B dense.bin,
/// 69,106,688 bytes, as written by talus-public tools/mtp_rt_gguf.py).
const std::vector<TalusDenseTensorLayout>& talus_qwen4_draft_head_layout();
uint64_t talus_qwen4_draft_head_bytes() noexcept;

/// Parses a Talus \`dense.txt\` manifest and validates every entry against \`bin_size\`.
Result<std::vector<TalusDenseTensorLayout>> parse_talus_dense_manifest(const std::string& text,
                                                                       uint64_t bin_size);

/// Reads and dequantizes one dense tensor entry from a Talus dense.bin as FP32 row-major.
Result<std::vector<float>> read_talus_dense_f32(const std::string& bin_path,
                                                const TalusDenseTensorLayout& entry);

}  // namespace arcjet::pack
