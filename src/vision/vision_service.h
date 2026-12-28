#pragma once

// V07: everything between "a client sent the bytes of a picture" and "the engine gets its rows".
//
// One `VisionService` per server. It opens the encoder when the first picture needs it, closes it
// after a while without pictures, refuses when the machine is short of memory, runs one decode and
// one encode at a time, and remembers results so the next turn of a chat costs no encoder time.
// It knows nothing about HTTP or the scheduler: the caller hands in an `EncodeTurns`.

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

#include "encoder.h"
#include "image_api.h"
#include "video_decode.h"
#include "vision_prompt.h"
#include "vision_spans.h"

namespace arcjet::vision {

/// Largest picture given to the encoder by default: 1920x1080 after rounding, 2040 tokens.
inline constexpr uint32_t kDefaultMaxPixels = 2088960u;
/// `"detail": "low"`: at most 512x512 pixels.
inline constexpr uint32_t kLowDetailMaxPixels = 512u * 512u;

/// Video defaults and `"detail": "low"` caps (ADR-0011 §2.1 & §4.2).
inline constexpr double kDefaultVideoFps = 2.0;
inline constexpr double kMinVideoFps = 0.1;
inline constexpr double kMaxVideoFps = 4.0;
inline constexpr uint32_t kDefaultVideoMinFrames = 4u;
inline constexpr uint32_t kDefaultVideoMaxFrames = 64u;
inline constexpr uint32_t kLowDetailVideoMaxFrames = 16u;
inline constexpr uint32_t kLowDetailVideoTotalMaxPixels = 4u * 1024u * 1024u;  // 4,194,304
inline constexpr uint64_t kDefaultVideoMaxBytes = 32ull * 1024u * 1024u;
inline constexpr uint32_t kDefaultVideoTimeoutS = 15u;
inline constexpr uint32_t kDefaultVideoMaxPerRequest = 2u;

struct VisionServiceConfig {
  struct VideoConfig {
    bool enabled = true;  ///< ARCJET_VIDEO_ENABLED (effective when weights + decoder binary exist)
    double fps = kDefaultVideoFps;  ///< ARCJET_VIDEO_FPS (0.1..4.0)
    double max_fps = kMaxVideoFps;  ///< 4.0 ceiling for per-request fps
    uint32_t min_frames = kDefaultVideoMinFrames;                   ///< ARCJET_VIDEO_MIN_FRAMES (1..16)
    uint32_t max_frames = kDefaultVideoMaxFrames;                   ///< ARCJET_VIDEO_MAX_FRAMES (4..256)
    uint32_t min_pixels = kDefaultVideoMinPixels;                   ///< 4096
    uint32_t max_pixels_per_frame = kDefaultVideoMaxPixelsPerFrame; ///< ARCJET_VIDEO_MAX_PIXELS_PER_FRAME
    uint32_t total_max_pixels = kDefaultVideoTotalMaxPixels;        ///< ARCJET_VIDEO_TOTAL_MAX_PIXELS
    uint64_t max_bytes = kDefaultVideoMaxBytes;                     ///< ARCJET_VIDEO_MAX_BYTES (1..64 MiB)
    uint32_t timeout_s = kDefaultVideoTimeoutS;                     ///< ARCJET_VIDEO_TIMEOUT_S (3..60)
    uint32_t max_per_request = kDefaultVideoMaxPerRequest;          ///< ARCJET_VIDEO_MAX_PER_REQUEST (1..8)
    std::string decoder_bin;  ///< ARCJET_VIDEO_DECODER_BIN (populated by vision_config_from_env())

    /// Test seams (defaulting to `probe_video` and `decode_video_frames`).
    std::function<VideoDecodeResult(std::span<const uint8_t>, const VideoDecodeOptions&,
                                    const std::function<bool()>&, VideoProbeInfo*)>
        probe_video_fn;
    std::function<VideoDecodeResult(std::span<const uint8_t>, const VideoDecodeOptions&,
                                    const std::function<bool()>&, VideoProbeInfo*,
                                    const VideoFrameCallback&)>
        decode_video_fn;
  };

  std::string weights_path;  ///< visual.safetensors; empty or missing = pictures are off
  /// The CPU tower instead of the GPU (minutes per Full HD picture). Never chosen by itself: when
  /// the GPU cannot be opened the request fails and the next one tries again.
  bool cpu = false;
  uint32_t min_pixels = kDefaultMinPixels;
  uint32_t max_pixels = kDefaultMaxPixels;
  std::chrono::milliseconds idle_close{300000};
  uint64_t min_free_bytes = 6ull * 1024 * 1024 * 1024;  ///< must remain free (ADR-0003)
  /// Encoded rows kept for the next turns. Holds more than one request can carry (20 pictures of
  /// 2040 tokens = 320 MiB), so a chat never pushes out its own pictures.
  size_t cache_bytes = 384u * 1024u * 1024u;
  std::chrono::milliseconds cache_idle{1800000};  ///< the kept rows are freed after this long unused
  VideoConfig video;

  /// Seams. `open_encoder` defaults to `Encoder::open`, GPU only (or CPU only with `cpu`). `mem_available_bytes` is required: without
  /// it (or when it answers 0 = unknown) every picture that needs the encoder is refused.
  std::function<std::unique_ptr<Encoder>(const std::string& path, std::string* error)> open_encoder;
  std::function<uint64_t()> mem_available_bytes;
  /// Start-up check: why pictures cannot work here, or empty. Defaults to `Encoder::problem` when
  /// `open_encoder` is the default too.
  std::function<std::string()> problem;
  std::function<bool(std::span<const uint8_t>, Image*, std::string*)> decode;  ///< `decode_image`
};

/// Reads ARCJET_VISION_* and ARCJET_VIDEO_* environment variables. Invalid values are reported on
/// stderr and the default is used.
VisionServiceConfig vision_config_from_env();

struct VisionStatus {
  enum class Code : uint8_t {
    Ok = 0,
    BadPicture,  ///< the client's bytes are not a usable picture
    NoMemory,    ///< not now: the machine is short of memory
    Cancelled,   ///< the caller gave up
    Failed       ///< the encoder could not be opened or failed
  };
  Code code = Code::Ok;
  std::string message;
  bool ok() const noexcept { return code == Code::Ok; }
};

/// What is known about a picture before it is encoded.
struct PreparedPicture {
  std::array<uint8_t, 32> key{};  ///< SHA-256 of the size limits and the encoded bytes
  MediaGrid grid{};
  uint32_t max_pixels = 0u;
  uint64_t decode_bytes = 0u;  ///< most memory decoding and resizing it can take

  uint32_t patches() const noexcept { return grid.grid_t * grid.grid_h * grid.grid_w; }
  uint32_t tokens() const noexcept {
    return placeholder_count(grid.grid_t, grid.grid_h, grid.grid_w);
  }
  Digest128 digest() const noexcept;
};

/// What is known about a video before it is encoded (11e / ADR-0011).
struct PreparedVideo {
  std::array<uint8_t, 32> key{};         ///< SHA-256 over domain, sampling/resize params, and raw bytes
  MediaGrid grid{};                      ///< (grid_t, grid_h, grid_w)
  uint32_t out_h = 0u;
  uint32_t out_w = 0u;
  uint32_t sampled_frames = 0u;
  std::vector<double> timestamps;        ///< `grid_t` per-patch timestamps in seconds
  std::vector<Digest128> patch_digests;  ///< `grid_t` deterministic per-patch digests from key + idx
  uint64_t decode_bytes = 0u;            ///< child RSS + 2 raw RGB frames + 1 GPU batch patch buffer
  double effective_fps = 0.0;
  uint32_t effective_min_frames = 0u;
  uint32_t effective_max_frames = 0u;
  uint32_t effective_total_max_pixels = 0u;

  uint32_t patches() const noexcept { return grid.grid_t * grid.grid_h * grid.grid_w; }
  uint32_t patch_tokens() const noexcept { return video_patch_count(grid.grid_h, grid.grid_w); }
  uint32_t tokens() const noexcept {
    return placeholder_count(grid.grid_t, grid.grid_h, grid.grid_w);
  }
};

/// How an encode shares the device with running chats. Every callback may be empty.
struct EncodeTurns {
  std::function<bool()> alive;  ///< false = the caller gave up (polled while waiting)
  std::function<bool()> begin;  ///< wait for the device; false = gave up
  std::function<bool()> yield;  ///< between launches: may hand the device over; false = gave up
  std::function<void()> end;    ///< give the device back (called once after a successful begin)
};

/// Lets one caller (or `places` callers) in at a time, in arrival order; a waiting caller can give up.
class CancellableGate {
 public:
  bool enter(const std::function<bool()>& alive, uint32_t places = 1u);
  bool try_enter(uint32_t places = 1u);
  void leave();

 private:
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<uint64_t> queue_;
  uint64_t next_ = 0;
  uint32_t inside_ = 0;
};

class VisionService {
 public:
  using Rows = std::shared_ptr<const std::vector<float>>;

  explicit VisionService(VisionServiceConfig cfg);
  VisionService(const VisionService&) = delete;
  VisionService& operator=(const VisionService&) = delete;

  /// True when pictures can be taken at all (weights and kernel were there at start-up).
  bool enabled() const noexcept { return enabled_; }
  /// Why not, although a weights path was given; empty otherwise.
  const std::string& problem() const noexcept { return problem_; }
  /// True when videos can be taken (pictures on, video enabled, and decoder available).
  bool video_enabled() const noexcept { return video_enabled_; }
  /// Why videos are off; empty when `video_enabled()` is true.
  const std::string& video_problem() const noexcept { return video_problem_; }
  const VisionServiceConfig::VideoConfig& video_config() const noexcept { return cfg_.video; }

  /// Pixel cap of a picture: the configured one, or the smaller cap of `"detail": "low"`.
  uint32_t max_pixels(bool low_detail) const noexcept;

  /// Checks a picture completely (it is decoded once) and says how many tokens it needs. Never
  /// opens the encoder. A picture seen before is recognised by its bytes.
  VisionStatus prepare(std::span<const uint8_t> bytes, uint32_t max_pixels,
                       const std::function<bool()>& alive, PreparedPicture* out);

  /// Probes a container video in the isolated child decoder and plans its Qwen3VL grid &
  /// timestamps without decoding pixels or opening the encoder. Cached by key.
  VisionStatus prepare_video(std::span<const uint8_t> bytes, bool low_detail, double requested_fps,
                             const std::function<bool()>& alive, PreparedVideo* out);

  /// Prepares a pre-extracted vLLM/Qwen frame list (encoded image bytes per frame) by validating
  /// frame images and computing Qwen3VL timestamps and resize grid. Cached by key.
  VisionStatus prepare_video_frames(std::span<const std::vector<uint8_t>> encoded_frames,
                                    bool low_detail, double requested_fps,
                                    const std::function<bool()>& alive, PreparedVideo* out);

  /// The rows of a picture encoded earlier, or null. A caller that holds them needs no encoder and
  /// no memory check for this picture, whatever is freed meanwhile.
  /// `rows_key` gets the engine's cache key of the rows, computed once when they were encoded.
  Rows remembered(const PreparedPicture& picture, Digest128* rows_key = nullptr) {
    return find_rows(picture.key, /*count_hit=*/true, rows_key);
  }

  /// Remembered per-patch rows and keys of a video encoded earlier, or false if not cached.
  bool remembered_video(const PreparedVideo& video, std::vector<Rows>* out_patch_rows,
                        std::vector<Digest128>* out_patch_keys = nullptr) {
    return find_video_rows(video.key, /*count_hit=*/true, out_patch_rows, out_patch_keys);
  }

  /// A place among the requests that may be in flight while their pictures are encoded; without it
  /// pictures waiting for the one encoder would keep every text request out. False = gave up.
  bool enter_place(const std::function<bool()>& alive, uint32_t places);
  void leave_place() { places_.leave(); }

  /// Would encoding these pictures leave enough free memory (for the encoder and for their rows)?
  /// Lets a server refuse before it has sent the head of a streamed answer.
  VisionStatus check_memory(std::span<const PreparedPicture> pictures);

  /// Memory check for requests carrying videos (and optionally pictures too), using batched
  /// `GpuPipeline::device_bytes_for_grid` (`<= 4,096` patches/batch) rather than unbatched clip size.
  VisionStatus check_video_memory(std::span<const PreparedPicture> pictures,
                                  std::span<const PreparedVideo> videos);

  /// The encoder rows of a prepared picture (`tokens() x kHiddenSize`), from memory or by encoding.
  /// Must be called without holding the device: it is taken through `turns`.
  VisionStatus rows(std::span<const uint8_t> bytes, const PreparedPicture& picture,
                    const EncodeTurns& turns, Rows* out, Digest128* rows_key = nullptr);

  /// Streams a prepared container video through the isolated decoder, pair preprocessor, and
  /// batched GPU/CPU encoder (`<= 4,096` patches/batch), returning `grid_t` individual `Rows`
  /// blocks and `Digest128` span keys (or cached hits on repeat turns).
  VisionStatus encode_video(std::span<const uint8_t> bytes, const PreparedVideo& video,
                            const EncodeTurns& turns, std::vector<Rows>* out_patch_rows,
                            std::vector<Digest128>* out_patch_keys);

  /// Same as `encode_video`, for a vLLM/Qwen pre-extracted frame list.
  VisionStatus encode_video_frames(std::span<const std::vector<uint8_t>> encoded_frames,
                                   const PreparedVideo& video, const EncodeTurns& turns,
                                   std::vector<Rows>* out_patch_rows,
                                   std::vector<Digest128>* out_patch_keys);

  /// Called every now and then: frees the kept rows after `cache_idle` unused and the oldest ones
  /// early while less than `min_free_bytes` of memory is free; when `allow_close_encoder` is true,
  /// also closes the encoder after `idle_close` unused. Never blocks on a running encode.
  void tidy(bool allow_close_encoder = true);

  /// True when an encoder is currently open and has pending locked teardown (idle timeout,
  /// deferred close after failure, or deferred scratch buffer cleanup after yield cancel).
  bool encoder_close_due() const noexcept;

  struct Stats {
    bool enabled = false;
    bool open = false;
    std::string backend;  ///< of the open encoder, empty when closed
    uint64_t encodes = 0;
    uint64_t cache_hits = 0;
    uint64_t refusals = 0;  ///< pictures/videos refused for lack of memory
    uint64_t failures = 0;
    uint64_t kept_bytes = 0;  ///< encoded rows held for the next turns
    uint64_t waits = 0;       ///< times a request had to wait for another one's picture/video
    double last_open_ms = 0.0;    ///< the last opening of the encoder
    double last_encode_ms = 0.0;  ///< encoder time without the turns other requests took
    bool video_enabled = false;
    uint64_t video_encodes = 0;
    uint64_t video_decode_failures = 0;
    uint64_t video_timeouts = 0;
  };
  Stats stats() const;

 private:
  struct Known {
    std::array<uint8_t, 32> key{};
    bool is_video = false;
    MediaGrid grid{};
    std::string unusable;  ///< not empty: why it cannot be decoded (it never will be)
    // Picture fields (`!is_video`):
    Digest128 rows_key{};
    Rows rows;  ///< null once the memory cap pushed it out (the grid stays known)
    // Video fields (`is_video`):
    uint32_t out_h = 0u;
    uint32_t out_w = 0u;
    uint32_t sampled_frames = 0u;
    uint64_t decode_bytes = 0u;
    std::vector<double> timestamps;
    std::vector<Digest128> patch_digests;
    std::vector<Rows> video_rows;       ///< empty once evicted; else `grid.grid_t` blocks
    std::vector<Digest128> video_keys;  ///< parallel to `video_rows`

    size_t rows_bytes() const noexcept;
    bool has_rows() const noexcept;
    bool rows_idle() const noexcept;
    void clear_rows() noexcept;
  };
  VisionStatus decode(std::span<const uint8_t> bytes, const PreparedPicture& picture,
                      const std::function<bool()>& alive, Patches* out);
  VisionStatus encode_video_impl(std::span<const uint8_t> container_bytes,
                                 std::span<const std::vector<uint8_t>> encoded_frames,
                                 bool is_frame_list, const PreparedVideo& video,
                                 const EncodeTurns& turns, std::vector<Rows>* out_patch_rows,
                                 std::vector<Digest128>* out_patch_keys);
  VisionStatus encode_locked(std::span<const uint8_t> bytes, const PreparedPicture& picture,
                             const EncodeTurns& turns, Rows* out, Digest128* rows_key);
  VisionStatus encode_video_locked(std::span<const uint8_t> container_bytes,
                                   std::span<const std::vector<uint8_t>> encoded_frames,
                                   bool is_frame_list, const PreparedVideo& video,
                                   const EncodeTurns& turns, std::vector<Rows>* out_patch_rows,
                                   std::vector<Digest128>* out_patch_keys,
                                   bool* decode_error_recorded);
  void close_encoder_with_turns(const EncodeTurns& turns, bool already_holding_turn);
  VisionStatus need_memory(uint64_t bytes);
  /// Seen before? Then `*grid` is set, or `*unusable` says why it cannot be used.
  bool find_known(const std::array<uint8_t, 32>& key, MediaGrid* grid, std::string* unusable);
  bool find_known_video(const std::array<uint8_t, 32>& key, PreparedVideo* out,
                        std::string* unusable);
  Rows find_rows(const std::array<uint8_t, 32>& key, bool count_hit, Digest128* rows_key = nullptr);
  bool find_video_rows(const std::array<uint8_t, 32>& key, bool count_hit,
                       std::vector<Rows>* out_rows, std::vector<Digest128>* out_keys = nullptr);
  void remember(const PreparedPicture& picture, Rows rows, Digest128 rows_key = {},
                std::string unusable = {});
  void remember_video(const PreparedVideo& video, std::vector<Rows> patch_rows = {},
                      std::vector<Digest128> patch_keys = {}, std::string unusable = {});
  void trim_cache_locked();
  /// `mu_` held: frees the oldest rows nobody else holds until `bytes` are free. Returns the bytes.
  uint64_t drop_oldest_locked(uint64_t bytes);
  void close_encoder_locked();
  uint64_t open_bytes() const noexcept;
  uint64_t encode_bytes(uint32_t patches) const noexcept;
  uint64_t video_encode_work_bytes(const PreparedVideo& video) const noexcept;

  VisionServiceConfig cfg_;
  bool enabled_ = false;
  std::string problem_;
  bool video_enabled_ = false;
  std::string video_problem_;
  uint64_t weights_bytes_ = 0;

  CancellableGate decode_gate_;       ///< one decode (up to 512 MiB of pixels) at a time
  CancellableGate places_;
  CancellableGate encode_gate_;       ///< guards `encoder_` and `last_use_`
  std::unique_ptr<Encoder> encoder_;
  std::chrono::steady_clock::time_point last_use_{};
  std::atomic<int64_t> last_use_ms_{0};
  std::atomic<bool> open_{false};
  std::atomic<bool> encoder_close_requested_{false};
  std::atomic<bool> scratch_release_requested_{false};

  mutable std::mutex mu_;   ///< guards the four below
  std::list<Known> known_;  ///< most recently used first
  size_t known_rows_bytes_ = 0;
  std::chrono::steady_clock::time_point last_rows_use_{};
  Stats stats_;
};

}  // namespace arcjet::vision
