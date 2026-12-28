// Vocabulary and request types for ADR-0010 (docs/adr/0010-vision-input.md).
// V04 owns the implementation of positions and prompt expansion; this file fixes the
// vocabulary shared by V02/V03/V05/V07/V08.

#pragma once

#include <cstdint>
#include <vector>

namespace arcjet::vision {

// Token ids of the Qwen4 vocabulary (config.json: image_token_id, video_token_id,
// vision_start_token_id, vision_end_token_id). All four (and the unused vision_pad
// 248055) are present in the shipped qwen4_tokenizer.json added_tokens as special tokens.
inline constexpr uint32_t kImageTokenId = 248056u;
inline constexpr uint32_t kVideoTokenId = 248057u;
inline constexpr uint32_t kVisionStartTokenId = 248053u;
inline constexpr uint32_t kVisionEndTokenId = 248054u;
inline constexpr uint32_t kVisionPadTokenId = 248055u;
inline constexpr uint32_t kFirstVisionControlId = kVisionStartTokenId;
inline constexpr uint32_t kLastVisionControlId = kVideoTokenId;

/// True for the five vision control/placeholder ids 248053..248057.
constexpr bool is_vision_control_id(uint32_t id) noexcept {
  return id >= kFirstVisionControlId && id <= kLastVisionControlId;
}

/// True for the placeholder ids 248056 (image) and 248057 (video).
constexpr bool is_media_placeholder_id(uint32_t id) noexcept {
  return id == kImageTokenId || id == kVideoTokenId;
}

// Text-model width the encoder writes into (config.json vision_config.out_hidden_size).
inline constexpr uint32_t kHiddenSize = 2048u;
inline constexpr uint32_t kSpatialMerge = 2u;

/// Digest of one image (or video patch): 128 bits of SHA-256. Two of them exist:
///  - the cache key, over the encoder rows the engine copies in plus the grid
///    (`compute_span_digest` in vision_cache_key.h; `key_spans_of`, `VisionInput::span_keys`);
///  - the server's name for a picture before it is encoded, over the bytes the client sent plus the
///    pixel limits (`PreparedPicture::digest`, carried in `VisionSpan::digest`).
///
/// 128 bits, not 64: the SSD and RAM caches are shared by every user of a server and a client
/// picks its own images, so a collision would let one request inherit another request's image
/// rows. A 64-bit non-cryptographic digest is forgeable in far less than 2^32 work (birthday
/// bound) and algebraically for FNV-style mixes; truncated SHA-256 needs about 2^64 images.
/// The extra 8 bytes per span are free next to a 2040-row image.
struct Digest128 {
  uint64_t lo = 0u;
  uint64_t hi = 0u;

  /// `Digest128{lo}` keeps pre-V08 call sites that carried a 64-bit digest compiling; new code
  /// must set both halves (see `compute_span_digest`).
  constexpr Digest128(uint64_t low = 0u, uint64_t high = 0u) noexcept : lo(low), hi(high) {}

  constexpr bool operator==(const Digest128& o) const noexcept { return lo == o.lo && hi == o.hi; }
  constexpr bool operator!=(const Digest128& o) const noexcept { return !(*this == o); }
  constexpr bool is_zero() const noexcept { return lo == 0u && hi == 0u; }
};

/// One image, or one temporal patch of a video, as it appears in the prompt.
struct VisionSpan {
  uint32_t tok_begin = 0u;  ///< index of the first placeholder token in the prompt
  uint32_t tok_len = 0u;    ///< placeholder tokens == grid_t * (grid_h/2) * (grid_w/2)
  uint32_t grid_t = 1u;     ///< temporal patches; 1 for an image and for each video patch
  uint32_t grid_h = 0u;     ///< patch rows before the 2x2 merge
  uint32_t grid_w = 0u;     ///< patch columns before the 2x2 merge
  Digest128 digest{};       ///< the server's name for the picture; the engine's cache never uses it
};

/// The vision payload of one engine request. Empty for every text-only request, which is
/// what keeps the text-only path on the legacy kernels (ADR-0010 section 2.5).
struct VisionRequest {
  std::vector<VisionSpan> spans;  ///< ascending by tok_begin, non-overlapping

  bool empty() const noexcept { return spans.empty(); }
};

}  // namespace arcjet::vision
