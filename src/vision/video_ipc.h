#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <vector>

namespace arcjet::vision {

inline constexpr uint32_t kVideoIpcMagic = 0x414A5631u;  // "AJV1"
inline constexpr uint32_t kVideoMaxDimension = 4096u;
inline constexpr uint32_t kVideoMinDimension = 32u;
inline constexpr uint32_t kVideoHardMaxFrames = 256u;
inline constexpr uint32_t kVideoMaxDurationSec = 3600u;
inline constexpr double kVideoMaxFrameTimestampSec =
    static_cast<double>(kVideoMaxDurationSec) + 60.0;
inline constexpr uint32_t kVideoMaxDemuxPackets = 200000u;

// Wire layout sizes (all multi-byte fields fixed-width little-endian).
inline constexpr uint32_t kVideoIpcHeaderBytes = 12u;       // magic(4) + kind(4) + payload_bytes(4)
inline constexpr uint32_t kVideoIpcProbeHeaderBytes = 40u;  // w(4)+h(4)+total(8)+fps(8)+dur(8)+flags(4)+count(4)
inline constexpr uint32_t kVideoIpcFrameMetaBytes = 24u;    // ordinal(4)+w(4)+h(4)+ts(8)+byte_len(4)
inline constexpr uint32_t kVideoIpcMaxErrorBytes = 512u;
inline constexpr uint32_t kVideoProbeFlagFpsEstimated = 1u;

inline constexpr uint32_t kVideoIpcMaxProbePayloadBytes =
    kVideoIpcProbeHeaderBytes + kVideoHardMaxFrames * (4u + 8u);

enum class VideoIpcRecord : uint32_t {
  ProbeResult = 1u,  // width, height, total_frames, fps (double), duration_sec (double), flags, count, indices[], timestamps[]
  FrameRgb24 = 2u,   // frame_ordinal, width, height, timestamp_sec (double), byte_len, followed by width*height*3 bytes
  Done = 3u,         // total_frames_emitted
  Error = 4u,        // msg_len, followed by UTF-8 error message (max 512 bytes)
};

// Little-endian serialization helpers (alignment-safe, endianness-independent).
inline void encode_u32_le(uint8_t* dst, uint32_t v) noexcept {
  dst[0] = static_cast<uint8_t>(v & 0xFFu);
  dst[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
  dst[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
  dst[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

inline void encode_u64_le(uint8_t* dst, uint64_t v) noexcept {
  for (uint32_t i = 0; i < 8u; ++i) {
    dst[i] = static_cast<uint8_t>((v >> (i * 8u)) & 0xFFu);
  }
}

inline void encode_f64_le(uint8_t* dst, double v) noexcept {
  uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  encode_u64_le(dst, bits);
}

inline uint32_t decode_u32_le(const uint8_t* src) noexcept {
  return static_cast<uint32_t>(src[0]) | (static_cast<uint32_t>(src[1]) << 8u) |
         (static_cast<uint32_t>(src[2]) << 16u) | (static_cast<uint32_t>(src[3]) << 24u);
}

inline uint64_t decode_u64_le(const uint8_t* src) noexcept {
  uint64_t v = 0;
  for (uint32_t i = 0; i < 8u; ++i) {
    v |= (static_cast<uint64_t>(src[i]) << (i * 8u));
  }
  return v;
}

inline double decode_f64_le(const uint8_t* src) noexcept {
  const uint64_t bits = decode_u64_le(src);
  double v = 0.0;
  std::memcpy(&v, &bits, sizeof(v));
  return v;
}

inline bool video_dimensions_valid(uint32_t width, uint32_t height, uint32_t max_width,
                                   uint32_t max_height) noexcept {
  const uint32_t eff_max_w = std::min(max_width, kVideoMaxDimension);
  const uint32_t eff_max_h = std::min(max_height, kVideoMaxDimension);
  if (width < kVideoMinDimension || height < kVideoMinDimension) return false;
  if (width > eff_max_w || height > eff_max_h) return false;
  const uint64_t hi = std::max(width, height);
  const uint64_t lo = std::min(width, height);
  return hi < 200ull * lo;
}

namespace detail {

// IEEE-754 ties-to-even rounding for non-negative finite doubles (matches numpy.round()
// regardless of the thread's current floating-point rounding mode).
inline uint64_t round_ties_to_even_u64(double x) noexcept {
  if (!std::isfinite(x) || x <= 0.0) return 0u;
  const double fl = std::floor(x);
  const double frac = x - fl;
  const uint64_t base = static_cast<uint64_t>(fl);
  if (frac > 0.5) return base + 1u;
  if (frac < 0.5) return base;
  return (base & 1ull) == 0ull ? base : (base + 1u);
}

}  // namespace detail

/// Matches Qwen3VLVideoProcessor.sample_frames (video_processing_qwen3_vl.py:144-166):
/// missing/non-positive src_fps defaults to 24.0; num_frames = clamp(int(total / src_fps * target_fps),
/// min_frames, min(max_frames, total)); indices = round(linspace(0, total - 1, num_frames)) (ties-to-even).
inline std::vector<uint32_t> sample_video_indices(uint64_t total_frames, double src_fps,
                                                  double target_fps, uint32_t min_frames,
                                                  uint32_t max_frames) {
  if (total_frames == 0u || max_frames == 0u) return {};

  const double eff_src_fps = (std::isfinite(src_fps) && src_fps > 0.0) ? src_fps : 24.0;
  const uint64_t upper = std::min<uint64_t>(max_frames, total_frames);

  uint64_t num_frames = 0u;
  if (std::isfinite(target_fps) && target_fps > 0.0) {
    const double raw = (static_cast<double>(total_frames) / eff_src_fps) * target_fps;
    if (!std::isfinite(raw) || raw >= static_cast<double>(upper)) {
      num_frames = upper;
    } else if (raw > 0.0) {
      num_frames = static_cast<uint64_t>(raw);
    }
  }
  if (num_frames < min_frames) num_frames = min_frames;
  if (num_frames > upper) num_frames = upper;
  if (num_frames == 0u) return {};

  std::vector<uint32_t> indices;
  indices.reserve(static_cast<size_t>(num_frames));
  if (num_frames == 1u) {
    indices.push_back(0u);
    return indices;
  }

  const uint64_t max_index =
      std::min<uint64_t>(total_frames - 1u, std::numeric_limits<uint32_t>::max());
  const double delta = static_cast<double>(total_frames - 1u);
  const double step = delta / static_cast<double>(num_frames - 1u);

  for (uint64_t i = 0; i < num_frames; ++i) {
    if (i + 1u == num_frames) {
      indices.push_back(static_cast<uint32_t>(max_index));
    } else {
      const uint64_t rounded = detail::round_ties_to_even_u64(static_cast<double>(i) * step);
      indices.push_back(static_cast<uint32_t>(std::min<uint64_t>(rounded, max_index)));
    }
  }
  return indices;
}

/// Matches Qwen3VLProcessor._calculate_timestamps (processing_qwen3_vl.py:257-268):
/// repeats last timestamp when frame count is odd, then averages pairs (ts[2p] + ts[2p+1]) / 2.0.
inline std::vector<double> compute_patch_timestamps(std::span<const double> frame_timestamps) {
  if (frame_timestamps.empty()) return {};
  const size_t n = frame_timestamps.size();
  const size_t patches = (n + 1u) / 2u;
  std::vector<double> out;
  out.reserve(patches);
  for (size_t p = 0; p < patches; ++p) {
    const double t0 = frame_timestamps[2u * p];
    const double t1 = (2u * p + 1u < n) ? frame_timestamps[2u * p + 1u] : frame_timestamps[n - 1u];
    out.push_back((t0 + t1) / 2.0);
  }
  return out;
}

}  // namespace arcjet::vision
