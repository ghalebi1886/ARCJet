#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "arcjet/format_io.h"
#include "arcjet/types.h"

namespace arcjet::pack {

/// Planned routed-expert geometry checked BEFORE opening/truncating the destination file.
struct PlannedExpertMeta {
  std::string name;
  ArcjetDType dtype = ArcjetDType::W4_XE;
  ArcjetLayout layout = ArcjetLayout::XE_SG8_NIBBLE;
  uint16_t quant_group_size = 32;
  std::array<uint64_t, 3> shape = {};  // [E, N, K]
  uint64_t byte_size = 0;
  uint8_t tensor_flags = 0;
};

/// Copies already packed routed experts out of an existing `.arcjet` (`--reuse-pack`).
///
/// The bytes are only reused when the pack has the same source fingerprint, model config,
/// expert-relevant flags, and tensor encoding, when sampled experts re-quantized from the
/// original checkpoint reproduce the stored bytes bit-for-bit, AND when streamed copies match
/// the recorded source CRC32C. Dense tensors are never taken from the source pack.
class ExpertReuse {
 public:
  /// Opens `path`. Refuses when `output_path` refers to the same file (via `equivalent` or
  /// `weakly_canonical`).
  Result<void> open(const std::string& path, const std::string& output_path);

  Result<void> check_header(const ArcjetModelConfig& cfg,
                            uint32_t flags,
                            const std::array<uint8_t, 32>& source,
                            bool want_ldlq = false,
                            bool want_qronos = false) const;

  /// Compares freshly quantized `expert` of `planned` against stored bytes in the source pack.
  /// Runs BEFORE `ArcjetWriter::open` so a refusal never truncates or deletes the output path.
  Result<void> check_planned_expert(const PlannedExpertMeta& planned,
                                    uint64_t expert,
                                    const std::vector<uint8_t>& fresh) const;

  /// Compares freshly quantized `expert` of a writer descriptor against stored bytes.
  Result<void> check_expert(const ArcjetTensorDesc& planned,
                            uint64_t expert,
                            const std::vector<uint8_t>& fresh) const;

  /// Streams all experts of `planned` into `writer` tensor `tid`, verifying the streaming CRC32C
  /// against the source pack's recorded tensor CRC32C immediately as each tensor completes.
  Result<void> copy(ArcjetWriter& writer, uint32_t tid);

  /// After `finalize()`: every copied tensor must carry the exact CRC32C recorded by source pack.
  Result<void> check_copies(const ArcjetWriter& writer) const;
  size_t copied() const noexcept { return copied_.size(); }

 private:
  Result<uint32_t> find_meta(const PlannedExpertMeta& planned) const;
  Result<uint32_t> find(const ArcjetTensorDesc& planned) const;

  ArcjetReader rd_;
  std::string path_;
  std::vector<std::pair<uint32_t, uint32_t>> copied_;  // (source index, writer index)
};

}  // namespace arcjet::pack
