#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace arcjet::vision {

// Defaults from the Qwen2VL/Qwen3VL preprocessor_config.json and
// video_preprocessor_config.json image/video processors.
inline constexpr uint32_t kDefaultMinPixels = 65536;  // "shortest_edge"
inline constexpr uint32_t kDefaultVideoMinPixels = 4096u;             // video_preprocessor_config.json
inline constexpr uint32_t kDefaultVideoMaxPixelsPerFrame = 262144u;   // ~672x384 on 16:9
inline constexpr uint32_t kDefaultVideoTotalMaxPixels = 12582912u;    // 12 MiB-px across t_bar*h*w

inline constexpr uint32_t kPatchSize = 16;
inline constexpr uint32_t kTemporalPatchSize = 2;
inline constexpr uint32_t kMergeSize = 2;
inline constexpr uint32_t kResizeFactor = kPatchSize * kMergeSize;  // 32
inline constexpr uint32_t kPatchFloats =
    3u * kTemporalPatchSize * kPatchSize * kPatchSize;  // 1536

// Untrusted-input limits enforced by decode_image before any pixel allocation.
inline constexpr size_t kMaxEncodedBytes = 64u * 1024u * 1024u;
inline constexpr uint32_t kMaxImageDimension = 16384;
inline constexpr uint64_t kMaxImagePixels = 64ull * 1024ull * 1024ull;
// Decode memory limit: the header-derived peak estimate (including the
// decoded source, conversion/compositing buffers, orientation copy and
// decoder workspace) must fit in 512 MiB.
inline constexpr uint64_t kMaxDecodeBytes = 512ull * 1024ull * 1024ull;
// Maximum output pixels (per pair of video frames summed over the video),
// whatever min/max_pixels say.
inline constexpr uint32_t kMaxOutputPixels = 16u * 1024u * 1024u;  // 16,777,216

struct Image {
  uint32_t width = 0;
  uint32_t height = 0;
  std::vector<uint8_t> rgb;  // width * height * 3 bytes, RGB order
};

// grid_t*grid_h*grid_w rows of 3*2*16*16 floats, reference (transformers) order:
// row order (grid_t, grid_h/2, grid_w/2, merge_h, merge_w), feature order
// (channel, temporal, patch_h, patch_w).
struct Patches {
  uint32_t grid_t = 0;
  uint32_t grid_h = 0;
  uint32_t grid_w = 0;
  std::vector<float> pixels;
};

// Decodes PNG, JPEG (baseline and progressive; a marked local patch in
// third_party/stb/stb_image.h fixes a v2.34 progressive scan bug), WebP
// (lossy, lossless, alpha, EXIF, and animated first-frame via libwebp), GIF
// and BMP into 8-bit RGB. Applies EXIF orientation like
// PIL.ImageOps.exif_transpose. Real alpha channels (RGBA, grey+alpha, 16-bit
// alpha, transparent WebP/GIF, BMP alpha) and palette tRNS are composited on
// white as in qwen_vl_utils.to_rgb (PIL paste mask):
// (rgb * a + 255 * (255 - a) + 127) / 255. Grey/RGB PNG colour-key tRNS
// follows PIL convert("RGB") with no compositing. Grey expands to RGB and
// 16-bit input uses the high byte (16-bit PNGs are read directly from stb's
// 16-bit loader with no intermediate 8-bit copy). Before decoding, the peak
// memory is estimated from the header and inputs over kMaxDecodeBytes are
// refused with a message asking for a smaller picture. No exception leaves
// this API (error-message construction is guarded too); returns false with a
// message on any malformed, truncated, oversized or unsupported input.
bool decode_image(std::span<const uint8_t> bytes, Image* out,
                  std::string* error) noexcept;

// Qwen2VLImageProcessor smart_resize + torchvision bicubic resize (antialias)
// + normalise with mean=std=0.5, then reference patch layout. Refuses
// min_pixels > max_pixels, min_pixels or max_pixels above kMaxOutputPixels
// (16,777,216), and any computed output above that cap; all products use
// 64-bit arithmetic. No exception leaves this API.
bool preprocess_image(const Image& image, uint32_t min_pixels, uint32_t max_pixels,
                      Patches* out, std::string* error) noexcept;

// Video path matching Qwen3VLVideoProcessor: equal-sized frames, temporal
// patches of 2 frames with the last frame repeated for odd counts. Refuses
// outputs where (frames / 2, rounded up) * height * width exceeds
// kMaxOutputPixels, the same number of patches as preprocess_image. No
// exception leaves this API.
bool preprocess_frames(std::span<const Image> frames, uint32_t min_pixels,
                       uint32_t max_pixels, Patches* out, std::string* error) noexcept;

struct VideoResizePlan {
  uint32_t grid_t = 0;   ///< ceil(num_frames / 2)
  uint32_t grid_h = 0;   ///< out_h / 16 (even)
  uint32_t grid_w = 0;   ///< out_w / 16 (even)
  uint32_t out_h = 0;    ///< multiple of 32
  uint32_t out_w = 0;    ///< multiple of 32
};

/// Computes Qwen3VL smart_resize dimensions for a video WITHOUT needing decoded pixels.
/// Enforces BOTH total_max_pixels and per-frame max_pixels_per_frame via
/// eff_max = min(total_max_pixels, uint64_t(num_frames) * max_pixels_per_frame) (clamped >= min_pixels),
/// and verifies (grid_t * out_h * out_w) <= kMaxOutputPixels (per-pair cap). Noexcept.
bool plan_video_resize(uint32_t num_frames, uint32_t height, uint32_t width,
                       uint32_t min_pixels, uint32_t max_pixels_per_frame,
                       uint32_t total_max_pixels, VideoResizePlan* out,
                       std::string* error) noexcept;

/// Preprocesses ONE temporal patch (2 frames: frame_a and frame_b, which may alias for an odd last
/// frame) to exact target dimensions (out_h, out_w) using the exact same torchvision antialias
/// bicubic resize, mean=std=0.5 normalization, and reference patch layout as `preprocess_frames`.
/// Writes a single temporal patch (`out->grid_t == 1`, `grid_h = out_h/16`, `grid_w = out_w/16`).
/// Bit-identical to the corresponding temporal slice of `preprocess_frames`. Noexcept.
bool preprocess_frame_pair(const Image& frame_a, const Image& frame_b,
                           uint32_t out_h, uint32_t out_w, Patches* out,
                           std::string* error) noexcept;

}  // namespace arcjet::vision
