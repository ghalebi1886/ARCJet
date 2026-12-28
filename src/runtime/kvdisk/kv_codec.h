#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace arcjet::runtime {

/// Checkpoint snapshot & KV block payload codec tags stored in `.ajkv` v5 fixed header
/// (`kOffCodec = 96`).
inline constexpr uint32_t kPrefixDiskCodecRaw = 0u;
inline constexpr uint32_t kPrefixDiskCodecByteShuffleLz = 1u;
inline constexpr uint32_t kPrefixDiskCodecKvPlanarLz4 = 2u;

/// Per-section layout metadata for lossless planar FP16-byte-shuffle + LZ4 KV block compression.
struct KvBlockSectionMeta {
  uint64_t payload_offset = 0;
  uint64_t byte_len = 0;
  uint32_t row_bytes = 0;
  bool is_fp16_plane = false;
};

/// Strict boolean parser for `ARCJET_KV_CACHE_COMPRESS` (default ON = true).
/// Accepts case-insensitive `1/true/on` -> true, `0/false/off` -> false; logs a one-time warning
/// and returns `default_val` for unrecognized non-empty strings.
bool parse_kv_cache_compress_value(const char* val, bool default_val = true,
                                   bool* is_valid_out = nullptr) noexcept;
bool kv_cache_compress_enabled() noexcept;

/// Strict boolean parser for `ARCJET_KV_BLOCK_COMPRESS` (controls `kPrefixDiskCodecKvPlanarLz4`
/// compression on `kKindBlock` payloads; unset -> honors per-job FP16 plane metadata / config).
bool kv_block_compress_enabled(bool default_val = false);

/// Reversible 2-way byte-plane shuffle / unshuffle (`uint16`/FP16 byte transpose).
/// Handles arbitrary `len` (trailing odd byte copied verbatim).
void byte_shuffle_2(const uint8_t* src, uint8_t* dst, size_t len) noexcept;
void byte_unshuffle_2(const uint8_t* src, uint8_t* dst, size_t len) noexcept;

/// Reversible 4-way byte-plane shuffle / unshuffle (`uint32`/float byte transpose).
/// Handles arbitrary `len` (tail `len % 4` bytes copied verbatim).
void byte_shuffle_4(const uint8_t* src, uint8_t* dst, size_t len) noexcept;
void byte_unshuffle_4(const uint8_t* src, uint8_t* dst, size_t len) noexcept;

/// Compress a recurrent snapshot blob with `256 KiB`-chunked 4-way Byte-Plane Shuffle + fast LZ.
/// Returns `true` and fills `out_compressed` ONLY if compressed size `< 0.92 * raw_len`
/// (`out_compressed.size() * 100ULL < raw_len * 92ULL`); otherwise returns `false` so the caller
/// stores raw bytes with zero bloat.
bool try_compress_snapshot_blob(const uint8_t* raw, size_t raw_len,
                                std::vector<uint8_t>* out_compressed);

/// Decompress a `kPrefixDiskCodecByteShuffleLz` payload of `stored_len` bytes into `out_raw` of
/// exact size `expected_raw_len`. Bounds-checks every token, offset, and length; returns `false`
/// on any corruption or size mismatch.
bool decompress_snapshot_blob(const uint8_t* stored, size_t stored_len,
                              uint64_t expected_raw_len, std::vector<uint8_t>* out_raw);

/// Compress a `kKindBlock` KV payload with lossless planar FP16-byte-shuffle + LZ4
/// (`kPrefixDiskCodecKvPlanarLz4`). Applies 2-byte FP16 shuffle + LZ4 to FP16 planes and fast LZ4
/// to non-FP16 planes / alignment gaps. Returns `true` ONLY if compressed size `< 0.96 * raw_len`
/// (`out_compressed.size() * 100ULL < raw_len * 96ULL`); otherwise clears `out_compressed` and
/// returns `false` so the caller stores raw bytes with zero bloat.
bool try_compress_kv_block(const uint8_t* raw, size_t raw_len,
                           const std::vector<KvBlockSectionMeta>& sections,
                           std::vector<uint8_t>* out_compressed);

/// Decompress a `kPrefixDiskCodecKvPlanarLz4` payload of `stored_len` bytes into `out_raw` of
/// exact size `expected_raw_len`. 100% bit-exact (`max_abs == 0`). Returns `false` on any
/// corruption, truncation, or size mismatch.
bool decompress_kv_block(const uint8_t* stored, size_t stored_len,
                         uint64_t expected_raw_len, std::vector<uint8_t>* out_raw);

}  // namespace arcjet::runtime
