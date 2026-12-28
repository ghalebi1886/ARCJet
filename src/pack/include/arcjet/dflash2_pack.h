#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <ostream>
#include <string>
#include <vector>

#include "arcjet/format.h"
#include "arcjet/types.h"

namespace arcjet {

#pragma pack(push, 1)

/// Fixed 128-byte DFlash2 block-drafter configuration stored in `.arcjet-dflash2`.
struct ArcjetDflash2Config {
  uint32_t arch_id = 2;
  uint32_t num_hidden_layers = 5;
  uint32_t hidden_size = 2048;
  uint32_t intermediate_size = 6144;
  uint32_t vocab_size = 248320;
  uint32_t num_attention_heads = 16;
  uint32_t num_key_value_heads = 2;
  uint32_t head_dim = 128;
  uint32_t sliding_window = 2048;
  uint32_t block_size = 8;
  uint32_t mask_token_id = 248077;
  uint32_t conv_kernel_size = 2;
  uint32_t conv_group_size = 16;
  uint32_t selector_rank = 256;
  uint32_t selector_top_k = 16;
  uint32_t fc_input_dim = 10240;
  float rms_norm_eps = 1e-6f;
  double rope_theta = 10000000.0;
  uint32_t target_layer_ids[5] = {19u, 23u, 27u, 31u, 35u};
  uint8_t reserved[32] = {};
};

/// Fixed 256-byte `.arcjet-dflash2` v1 container header. Layout mirrors `ArcjetHeader`
/// (header CRC32C at offset 112 over bytes [0..112), directory CRC32C, payload SHA-256).
struct ArcjetDflash2Header {
  char magic[8] = {'A', 'R', 'C', 'D', '2', '\0', '\0', '\1'};
  uint32_t header_size = 256;
  uint32_t format_version = 1;
  uint32_t flags = 1;  // bit0: Xe-Tile Layout quantized sidecar
  uint32_t reserved0 = 0;
  uint64_t config_offset = 0;
  uint64_t config_size = 0;
  uint64_t arena_table_offset = 0;
  uint32_t arena_count = 0;
  uint32_t tensor_count = 0;
  uint64_t tensor_table_offset = 0;
  uint64_t metadata_kv_offset = 0;
  uint64_t metadata_kv_size = 0;
  uint8_t reserved_pre_crc[32] = {};
  uint32_t header_crc32c = 0;
  uint32_t directory_crc32c = 0;
  uint8_t payload_sha256[32] = {};
  uint8_t source_sha256[32] = {};
  uint8_t reserved[72] = {};
};

#pragma pack(pop)

static_assert(sizeof(ArcjetDflash2Config) == 128, "ArcjetDflash2Config must be 128 bytes");
static_assert(sizeof(ArcjetDflash2Header) == 256, "ArcjetDflash2Header must be 256 bytes");
static_assert(offsetof(ArcjetDflash2Header, header_crc32c) == 112,
              "ArcjetDflash2Header::header_crc32c must be at offset 112");

namespace pack {

/// Storage width for the two candidate_selector codebooks in `.arcjet-dflash2`.
enum class Dflash2CodebookQuant : uint8_t {
  W8_XE = 0,  // default (~275 MiB container)
  W4_XE = 1,  // compact (~215 MiB container, <= 250 MiB target)
};

/// Options controlling `arcjet-pack --pack-dflash2`.
struct Dflash2PackOptions {
  std::string input_path;   // BF16 DFlash2 safetensors directory/index/file
  std::string output_path;  // Output `.arcjet-dflash2` path
  Dflash2CodebookQuant codebook_quant = Dflash2CodebookQuant::W8_XE;
  uint64_t max_arena_bytes = kArcjetMaxArenaBytes;
  bool verify_after_pack = true;
};

struct Dflash2PackReport {
  std::string container_path;
  uint32_t arena_count = 0;
  uint32_t tensor_count = 0;
  uint64_t container_bytes = 0;
  uint64_t peak_rss_bytes = 0;
};

/// Packs the 81-tensor 395M BF16 DFlash2 checkpoint into a checksummed `.arcjet-dflash2`
/// container: W4_XE(g32) linear projections, W8_XE(g32) codebooks/small projections, and
/// FP32 norms/conv bases, 2 MiB-aligned arenas with CRC32C + payload SHA-256 verification.
Result<Dflash2PackReport> pack_dflash2_checkpoint(const Dflash2PackOptions& opts,
                                                  std::ostream& log_out);

/// Streaming reader & verifier for `.arcjet-dflash2` containers.
class ArcjetDflash2Reader {
 public:
  ArcjetDflash2Reader() = default;
  ~ArcjetDflash2Reader();

  ArcjetDflash2Reader(const ArcjetDflash2Reader&) = delete;
  ArcjetDflash2Reader& operator=(const ArcjetDflash2Reader&) = delete;

  Result<void> open(const std::string& path);
  Result<void> verify_payloads(bool verify_tensor_crcs = true) const;

  const ArcjetTensorDesc* find_tensor(const std::string& name) const noexcept;
  Result<void> read_tensor(const std::string& name, void* dst, size_t dst_bytes) const;

  const ArcjetDflash2Header& header() const noexcept { return header_; }
  const ArcjetDflash2Config& config() const noexcept { return config_; }
  const std::vector<ArcjetArenaDesc>& arenas() const noexcept { return arenas_; }
  const std::vector<ArcjetTensorDesc>& tensors() const noexcept { return tensors_; }

 private:
  void close_file() noexcept;

  std::FILE* fp_ = nullptr;
  uint64_t file_size_ = 0;
  ArcjetDflash2Header header_{};
  ArcjetDflash2Config config_{};
  std::vector<ArcjetArenaDesc> arenas_;
  std::vector<ArcjetTensorDesc> tensors_;
};

}  // namespace pack
}  // namespace arcjet
