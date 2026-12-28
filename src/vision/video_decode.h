#pragma once

#include "image_api.h"
#include "video_ipc.h"

#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>

namespace arcjet::vision {

struct VideoDecodeOptions {
  std::string decoder_bin;        ///< path to arcjet-video-decode (defaults via find_video_decoder_bin())
  double target_fps = 2.0;
  uint32_t min_frames = 4u;
  uint32_t max_frames = 64u;
  uint32_t max_width = kVideoMaxDimension;
  uint32_t max_height = kVideoMaxDimension;
  uint32_t timeout_s = 15u;       ///< wall-clock ceiling (RLIMIT_CPU scales for 2 decoder threads)
  uint64_t rlimit_as_bytes = 2560ull * 1024u * 1024u;  ///< 2.5 GiB virtual cap (4K 10-bit HEVC/AV1 safe)
};

struct VideoProbeInfo {
  uint32_t width = 0u;            ///< display width AFTER rotation metadata
  uint32_t height = 0u;           ///< display height AFTER rotation metadata
  uint64_t total_frames = 0u;
  double src_fps = 24.0;
  bool fps_estimated = false;     ///< true when container fps was missing and defaulted to 24.0
  double duration_sec = 0.0;
  std::vector<uint32_t> sampled_indices;
  std::vector<double> frame_timestamps;  ///< seconds, 1 per sampled frame
  std::vector<double> patch_timestamps;  ///< seconds, 1 per temporal patch (ceil(N/2))
};

enum class VideoDecodeStatus : uint8_t {
  Ok = 0,
  BadVideo,       ///< corrupt, unsupported container/codec, oversized dimensions, empty
  Timeout,        ///< exceeded timeout_s
  Cancelled,      ///< alive() returned false
  DecoderMissing, ///< decoder binary missing or not executable
  Failed,         ///< child crashed / IPC failure
};

struct VideoDecodeResult {
  VideoDecodeStatus status = VideoDecodeStatus::Ok;
  std::string error;
  bool ok() const noexcept { return status == VideoDecodeStatus::Ok; }
};

/// Resolve default decoder binary: ARCJET_VIDEO_DECODER_BIN env, else sibling of current exe
/// (`arcjet-video-decode`), else empty string.
std::string find_video_decoder_bin();

/// Compute the child `RLIMIT_CPU` budget (sum of CPU seconds across all decoder threads) for a
/// given wall-clock `timeout_s`.
uint32_t video_worker_cpu_rlimit_sec(uint32_t wall_timeout_s) noexcept;

/// Fast metadata-only probe in isolated child (no pixel decode).
VideoDecodeResult probe_video(std::span<const uint8_t> bytes, const VideoDecodeOptions& opts,
                              const std::function<bool()>& alive, VideoProbeInfo* out) noexcept;

/// Streaming frame decode in isolated child. Calls `on_frame(frame_ordinal, timestamp_sec, image)`
/// once per sampled frame (image.rgb is moved/reused; parent holds at most 1 decoded frame here).
/// Returning false from `on_frame` stops early and kills the child cleanly.
using VideoFrameCallback =
    std::function<bool(uint32_t ordinal, double timestamp_sec, Image&& frame)>;

VideoDecodeResult decode_video_frames(std::span<const uint8_t> bytes,
                                      const VideoDecodeOptions& opts,
                                      const std::function<bool()>& alive,
                                      VideoProbeInfo* probe_out,
                                      const VideoFrameCallback& on_frame) noexcept;

}  // namespace arcjet::vision
