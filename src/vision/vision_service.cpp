#include "vision_service.h"

#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <new>
#include <string_view>
#include <system_error>
#include <utility>

#include "arcjet/checksum.h"
#include "encoder_gpu.h"
#include "image_memory.h"
#include "vision_cache_key.h"

namespace arcjet::vision {
namespace {

using Clock = std::chrono::steady_clock;
using Code = VisionStatus::Code;

constexpr std::chrono::milliseconds kPollEvery{100};
/// Sizes and refusals are tiny. A request looks at 60 pictures at most (picture_parts.h), so this is
/// enough for 17 chats that are full of them.
constexpr size_t kMaxKnownPictures = 1024;
/// The decoder catches a failed allocation itself and only says so in its error text (image_decode.cpp,
/// image_preprocess.cpp). That says nothing about the picture. No text at all: not even that
/// could be allocated.
bool ran_out_of_memory(std::string_view error) noexcept {
  return error.empty() || error.find("ut of memory") != std::string_view::npos;
}

/// Working memory of one encode on the CPU tower per 16x16 patch: about 60 KiB, rounded up.
constexpr uint64_t kCpuEncodeBytesPerPatch = 64u * 1024u;
/// The pixels handed to the encoder, per patch.
constexpr uint64_t kPatchBytes = Geometry::kPixelDim * sizeof(float);
/// Opening beside the weights themselves: one tensor on its way to the device (42 MB, twice when the
/// driver stages it), 2 MiB rounding of the device buffers, the driver's own context.
constexpr uint64_t kOpenMargin = 192u * 1024u * 1024u;
constexpr uint64_t kRowBytesPerToken = kHiddenSize * sizeof(float);
/// Conservative resident memory estimate for the isolated video decoder child process.
constexpr uint64_t kVideoChildRssBytes = 80ull * 1024u * 1024u;
constexpr char kKeyDomain[] = "arcjet-picture-v1";
constexpr char kVideoKeyDomain[] = "arcjet-video-v1";
constexpr char kVideoPatchDigestDomain[] = "arcjet-video-patch-v1";

VisionStatus status(Code code, std::string message = {}) { return {code, std::move(message)}; }

void put_u32_le(uint8_t* dst, uint32_t v) noexcept {
  for (uint32_t i = 0; i < 4u; ++i) dst[i] = static_cast<uint8_t>(v >> (8u * i));
}

void put_u64_le(uint8_t* dst, uint64_t v) noexcept {
  for (uint32_t i = 0; i < 8u; ++i) dst[i] = static_cast<uint8_t>(v >> (8u * i));
}

bool is_executable_file(const std::string& path) noexcept {
  if (path.empty()) return false;
  struct stat st {};
  if (::stat(path.c_str(), &st) != 0) return false;
  if (!S_ISREG(st.st_mode)) return false;
  return ::access(path.c_str(), X_OK) == 0;
}

bool ascii_iequals(std::string_view a, std::string_view b) noexcept {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    const unsigned char ca = static_cast<unsigned char>(a[i]);
    const unsigned char cb = static_cast<unsigned char>(b[i]);
    const char la =
        (ca >= 'A' && ca <= 'Z') ? static_cast<char>(ca + ('a' - 'A')) : static_cast<char>(ca);
    const char lb =
        (cb >= 'A' && cb <= 'Z') ? static_cast<char>(cb + ('a' - 'A')) : static_cast<char>(cb);
    if (la != lb) return false;
  }
  return true;
}

std::array<uint8_t, 32> picture_key(std::span<const uint8_t> bytes, uint32_t min_pixels,
                                    uint32_t max_pixels) {
  pack::Sha256 sha;
  sha.update(kKeyDomain, sizeof(kKeyDomain));
  uint8_t head[8];
  put_u32_le(head, min_pixels);
  put_u32_le(head + 4u, max_pixels);
  sha.update(head, sizeof(head));
  sha.update(bytes.data(), bytes.size());
  return sha.finish();
}

void update_video_key_header(pack::Sha256& sha, uint8_t kind_tag, uint32_t min_pixels,
                             uint32_t max_pixels_per_frame, uint32_t total_max_pixels,
                             uint32_t min_frames, uint32_t max_frames, double eff_fps) {
  sha.update(kVideoKeyDomain, sizeof(kVideoKeyDomain));
  uint8_t head[29];
  head[0] = kind_tag;
  put_u32_le(head + 1u, min_pixels);
  put_u32_le(head + 5u, max_pixels_per_frame);
  put_u32_le(head + 9u, total_max_pixels);
  put_u32_le(head + 13u, min_frames);
  put_u32_le(head + 17u, max_frames);
  uint64_t fps_bits = 0;
  std::memcpy(&fps_bits, &eff_fps, sizeof(fps_bits));
  put_u64_le(head + 21u, fps_bits);
  sha.update(head, sizeof(head));
}

std::array<uint8_t, 32> video_container_key(std::span<const uint8_t> bytes, uint32_t min_pixels,
                                            uint32_t max_pixels_per_frame,
                                            uint32_t total_max_pixels, uint32_t min_frames,
                                            uint32_t max_frames, double eff_fps) {
  pack::Sha256 sha;
  update_video_key_header(sha, /*kind_tag=*/0u, min_pixels, max_pixels_per_frame, total_max_pixels,
                          min_frames, max_frames, eff_fps);
  if (!bytes.empty()) sha.update(bytes.data(), bytes.size());
  return sha.finish();
}

std::array<uint8_t, 32> video_frames_key(std::span<const std::vector<uint8_t>> frames,
                                         uint32_t min_pixels, uint32_t max_pixels_per_frame,
                                         uint32_t total_max_pixels, uint32_t min_frames,
                                         uint32_t max_frames, double eff_fps) {
  pack::Sha256 sha;
  update_video_key_header(sha, /*kind_tag=*/1u, min_pixels, max_pixels_per_frame, total_max_pixels,
                          min_frames, max_frames, eff_fps);
  uint8_t count_le[8];
  put_u64_le(count_le, static_cast<uint64_t>(frames.size()));
  sha.update(count_le, sizeof(count_le));
  for (const auto& f : frames) {
    uint8_t len_le[8];
    put_u64_le(len_le, static_cast<uint64_t>(f.size()));
    sha.update(len_le, sizeof(len_le));
    if (!f.empty()) sha.update(f.data(), f.size());
  }
  return sha.finish();
}

std::vector<Digest128> make_patch_digests(const std::array<uint8_t, 32>& key, uint32_t grid_t) {
  std::vector<Digest128> out;
  out.reserve(grid_t);
  for (uint32_t p = 0; p < grid_t; ++p) {
    pack::Sha256 sha;
    sha.update(kVideoPatchDigestDomain, sizeof(kVideoPatchDigestDomain));
    sha.update(key.data(), key.size());
    uint8_t idx_le[4];
    put_u32_le(idx_le, p);
    sha.update(idx_le, sizeof(idx_le));
    const std::array<uint8_t, 32> d = sha.finish();
    Digest128 dig{};
    for (size_t i = 0; i < 8u; ++i) {
      dig.lo |= static_cast<uint64_t>(d[i]) << (8u * i);
      dig.hi |= static_cast<uint64_t>(d[8u + i]) << (8u * i);
    }
    out.push_back(dig);
  }
  return out;
}

/// Most memory `decode_image` and `preprocess_image` can take together; 0 for a header that will not
/// decode anyway.
uint64_t decode_peak(std::span<const uint8_t> bytes, uint32_t min_pixels, uint32_t max_pixels) {
  detail::DecodeHeaderInfo info;
  if (!detail::estimate_decode_memory(bytes, &info)) return 0u;
  const uint64_t pixels = static_cast<uint64_t>(info.width) * info.height;
  const uint64_t out = std::min<uint64_t>(max_pixels, std::max<uint64_t>(min_pixels, 2u * pixels));
  // The picture, a half resized copy, the resized picture, its patches as floats.
  const uint64_t resize = 6u * pixels + out * (3u + kPatchBytes / 256u);
  return std::max(info.estimated_peak_bytes, resize);
}

struct GateHold {
  CancellableGate& gate;
  bool held;
  ~GateHold() {
    if (held) gate.leave();
  }
};

struct TurnHold {
  const EncodeTurns& turns;
  bool held = false;
  void end() noexcept {
    if (!held) return;
    held = false;
    try {
      if (turns.end) turns.end();
    } catch (...) {
    }
  }
  ~TurnHold() { end(); }
};

uint64_t env_number(const char* name, uint64_t lo, uint64_t hi, uint64_t fallback) {
  const char* raw = std::getenv(name);
  if (raw == nullptr || raw[0] == '\0') return fallback;
  const std::string_view v(raw);
  uint64_t out = 0;
  const auto [ptr, ec] = std::from_chars(v.data(), v.data() + v.size(), out);
  if (ec == std::errc() && ptr == v.data() + v.size() && out >= lo && out <= hi) return out;
  std::fprintf(stderr, "[vision] WARNING: invalid %s='%s' (%llu..%llu); using %llu\n", name, raw,
               static_cast<unsigned long long>(lo), static_cast<unsigned long long>(hi),
               static_cast<unsigned long long>(fallback));
  return fallback;
}

bool env_bool(const char* name, bool fallback) {
  const char* raw = std::getenv(name);
  if (raw == nullptr || raw[0] == '\0') return fallback;
  const std::string_view v(raw);
  if (v == "1" || ascii_iequals(v, "true") || ascii_iequals(v, "on")) return true;
  if (v == "0" || ascii_iequals(v, "false") || ascii_iequals(v, "off")) return false;
  std::fprintf(stderr, "[vision] WARNING: invalid %s='%s' (expected 0/1/true/false); using %s\n",
               name, raw, fallback ? "true" : "false");
  return fallback;
}

double env_double(const char* name, double lo, double hi, double fallback) {
  const char* raw = std::getenv(name);
  if (raw == nullptr || raw[0] == '\0') return fallback;
  char* end = nullptr;
  const double out = std::strtod(raw, &end);
  if (end != raw && *end == '\0' && std::isfinite(out) && out >= lo && out <= hi) return out;
  std::fprintf(stderr, "[vision] WARNING: invalid %s='%s' (%.2g..%.2g); using %.2g\n", name, raw,
               lo, hi, fallback);
  return fallback;
}

struct VideoEffectiveParams {
  double fps = kDefaultVideoFps;
  uint32_t min_frames = kDefaultVideoMinFrames;
  uint32_t max_frames = kDefaultVideoMaxFrames;
  uint32_t min_pixels = kDefaultVideoMinPixels;
  uint32_t max_pixels_per_frame = kDefaultVideoMaxPixelsPerFrame;
  uint32_t total_max_pixels = kDefaultVideoTotalMaxPixels;
};

VideoEffectiveParams effective_video_params(const VisionServiceConfig::VideoConfig& vc,
                                            bool low_detail, double requested_fps,
                                            bool is_frame_list = false) noexcept {
  VideoEffectiveParams e;
  const double max_fps =
      (std::isfinite(vc.max_fps) && vc.max_fps >= kMinVideoFps) ? vc.max_fps : kMaxVideoFps;
  const double base_fps =
      (std::isfinite(vc.fps) && vc.fps > 0.0) ? vc.fps : kDefaultVideoFps;
  const double raw_fps =
      (std::isfinite(requested_fps) && requested_fps > 0.0) ? requested_fps : base_fps;
  // Pre-extracted frame lists (e.g. 24 frames from a 5-min / 300 s clip -> 0.08 fps) carry their
  // true spacing rate for accurate Qwen3VL timestamps; container decode keeps kMinVideoFps = 0.1.
  const double min_fps = is_frame_list ? 1e-4 : kMinVideoFps;
  e.fps = std::clamp(raw_fps, min_fps, max_fps);

  const uint32_t cfg_max_frames = std::clamp(vc.max_frames, 1u, kVideoHardMaxFrames);
  e.max_frames = low_detail ? std::min(cfg_max_frames, kLowDetailVideoMaxFrames) : cfg_max_frames;
  e.min_frames = std::clamp(vc.min_frames, 1u, e.max_frames);

  e.min_pixels = std::max(vc.min_pixels, kResizeFactor * kResizeFactor);
  e.max_pixels_per_frame = std::max(vc.max_pixels_per_frame, e.min_pixels);
  const uint32_t cfg_total = std::max(vc.total_max_pixels, e.min_pixels);
  e.total_max_pixels =
      low_detail ? std::max(e.min_pixels, std::min(cfg_total, kLowDetailVideoTotalMaxPixels))
                 : cfg_total;
  return e;
}

}  // namespace

VisionServiceConfig vision_config_from_env() {
  VisionServiceConfig cfg;
  if (const char* p = std::getenv("ARCJET_VISION_WEIGHTS"); p != nullptr) cfg.weights_path = p;
  if (const char* b = std::getenv("ARCJET_VISION_BACKEND"); b != nullptr && b[0] != '\0') {
    cfg.cpu = std::strcmp(b, "cpu") == 0;
    if (!cfg.cpu && std::strcmp(b, "gpu") != 0) {
      std::fprintf(stderr, "[vision] WARNING: invalid ARCJET_VISION_BACKEND='%s' (cpu or gpu); using gpu\n", b);
    }
  }
  cfg.max_pixels = static_cast<uint32_t>(env_number("ARCJET_VISION_MAX_PIXELS", cfg.min_pixels,
                                                    kMaxOutputPixels, cfg.max_pixels));
  cfg.idle_close = std::chrono::seconds(env_number(
      "ARCJET_VISION_IDLE_S", 0u, 7u * 24u * 3600u,
      static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::seconds>(cfg.idle_close).count())));
  cfg.cache_idle = std::chrono::seconds(env_number(
      "ARCJET_VISION_CACHE_IDLE_S", 0u, 7u * 24u * 3600u,
      static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::seconds>(cfg.cache_idle).count())));

  // 11e: video configuration from environment (ADR-0011 §4.2).
  cfg.video.enabled = env_bool("ARCJET_VIDEO_ENABLED", cfg.video.enabled);
  cfg.video.fps = env_double("ARCJET_VIDEO_FPS", kMinVideoFps, cfg.video.max_fps, cfg.video.fps);
  cfg.video.min_frames = static_cast<uint32_t>(
      env_number("ARCJET_VIDEO_MIN_FRAMES", 1u, 16u, cfg.video.min_frames));
  cfg.video.max_frames = static_cast<uint32_t>(
      env_number("ARCJET_VIDEO_MAX_FRAMES", 4u, 256u, cfg.video.max_frames));
  if (cfg.video.min_frames > cfg.video.max_frames) cfg.video.min_frames = cfg.video.max_frames;
  cfg.video.max_pixels_per_frame = static_cast<uint32_t>(
      env_number("ARCJET_VIDEO_MAX_PIXELS_PER_FRAME", 65536u, 1048576u,
                 cfg.video.max_pixels_per_frame));
  cfg.video.total_max_pixels = static_cast<uint32_t>(
      env_number("ARCJET_VIDEO_TOTAL_MAX_PIXELS", 1048576u, 25165824u,
                 cfg.video.total_max_pixels));
  cfg.video.max_bytes = env_number("ARCJET_VIDEO_MAX_BYTES", 1024ull * 1024u,
                                   64ull * 1024u * 1024u, cfg.video.max_bytes);
  cfg.video.timeout_s = static_cast<uint32_t>(
      env_number("ARCJET_VIDEO_TIMEOUT_S", 3u, 60u, cfg.video.timeout_s));
  cfg.video.max_per_request = static_cast<uint32_t>(
      env_number("ARCJET_VIDEO_MAX_PER_REQUEST", 1u, 8u, cfg.video.max_per_request));
  if (const char* db = std::getenv("ARCJET_VIDEO_DECODER_BIN"); db != nullptr && db[0] != '\0') {
    cfg.video.decoder_bin = db;
  } else {
    cfg.video.decoder_bin = find_video_decoder_bin();
  }
  return cfg;
}

Digest128 PreparedPicture::digest() const noexcept {
  uint64_t half[2] = {0u, 0u};
  for (size_t i = 0; i < 16u; ++i) half[i / 8u] |= static_cast<uint64_t>(key[i]) << (8u * (i % 8u));
  return Digest128{half[0], half[1]};
}

// ---- CancellableGate ----

bool CancellableGate::enter(const std::function<bool()>& alive, uint32_t places) {
  std::unique_lock<std::mutex> lk(mu_);
  const uint64_t me = next_++;
  queue_.push_back(me);
  while (inside_ >= places || queue_.front() != me) {
    if (cv_.wait_for(lk, kPollEvery) != std::cv_status::timeout) continue;
    lk.unlock();
    const bool keep = !alive || alive();
    lk.lock();
    if (!keep) {
      queue_.erase(std::find(queue_.begin(), queue_.end(), me));
      cv_.notify_all();
      return false;
    }
  }
  queue_.pop_front();
  ++inside_;
  cv_.notify_all();  // with several places the next one may fit too
  return true;
}

bool CancellableGate::try_enter(uint32_t places) {
  std::lock_guard<std::mutex> lk(mu_);
  if (inside_ >= places || !queue_.empty()) return false;
  ++inside_;
  return true;
}

void CancellableGate::leave() {
  {
    std::lock_guard<std::mutex> lk(mu_);
    --inside_;
  }
  cv_.notify_all();
}

// ---- VisionService ----

VisionService::VisionService(VisionServiceConfig cfg) : cfg_(std::move(cfg)) {
  if (!cfg_.open_encoder) {
    cfg_.open_encoder = [cpu = cfg_.cpu](const std::string& path, std::string* error) {
      return Encoder::open(path, cpu ? Encoder::Backend::kCpu : Encoder::Backend::kGpuOnly, error);
    };
    if (!cfg_.problem) {
      cfg_.problem = [path = cfg_.weights_path, cpu = cfg_.cpu] {
        return Encoder::problem(path, cpu ? Encoder::Backend::kCpu : Encoder::Backend::kGpuOnly);
      };
    }
  }
  if (!cfg_.decode) cfg_.decode = decode_image;
  const bool has_custom_video_decoder =
      static_cast<bool>(cfg_.video.probe_video_fn) && static_cast<bool>(cfg_.video.decode_video_fn);
  if (!cfg_.video.probe_video_fn) cfg_.video.probe_video_fn = probe_video;
  if (!cfg_.video.decode_video_fn) cfg_.video.decode_video_fn = decode_video_frames;

  if (!cfg_.weights_path.empty()) {
    std::error_code ec;
    if (std::filesystem::is_regular_file(cfg_.weights_path, ec) && !ec) {
      const auto size = std::filesystem::file_size(cfg_.weights_path, ec);
      if (!ec) {
        enabled_ = true;
        weights_bytes_ = static_cast<uint64_t>(size);
      }
    }
    if (!enabled_) {
      problem_ = "no such file: " + cfg_.weights_path;
    } else if (cfg_.problem) {
      problem_ = cfg_.problem();
      enabled_ = problem_.empty();
    }
  }

  if (!enabled_) {
    video_enabled_ = false;
    video_problem_ = problem_.empty() ? "ARCJET_VISION_WEIGHTS is not set" : problem_;
  } else if (!cfg_.video.enabled) {
    video_enabled_ = false;
    video_problem_ = "video disabled by configuration (ARCJET_VIDEO_ENABLED=0)";
  } else if (has_custom_video_decoder) {
    video_enabled_ = true;
  } else if (cfg_.video.decoder_bin.empty()) {
    video_enabled_ = false;
    video_problem_ = "video decoder binary (arcjet-video-decode) not found";
  } else if (!is_executable_file(cfg_.video.decoder_bin)) {
    video_enabled_ = false;
    video_problem_ = "video decoder binary missing or not executable: " + cfg_.video.decoder_bin;
  } else {
    video_enabled_ = true;
  }
}

uint32_t VisionService::max_pixels(bool low_detail) const noexcept {
  return low_detail ? std::min(cfg_.max_pixels, kLowDetailMaxPixels) : cfg_.max_pixels;
}

uint64_t VisionService::open_bytes() const noexcept {
  // FP16 on the device, as large as the file; the CPU tower holds them as FP32. The file itself is
  // read through a mapping, tensor by tensor.
  return (cfg_.cpu ? 2u : 1u) * weights_bytes_ + kOpenMargin;
}

uint64_t VisionService::encode_bytes(uint32_t patches) const noexcept {
  return cfg_.cpu ? patches * kCpuEncodeBytesPerPatch
                  : GpuPipeline::device_bytes(patches) - GpuPipeline::device_bytes(0u);
}

uint64_t VisionService::video_encode_work_bytes(const PreparedVideo& video) const noexcept {
  const uint32_t bt =
      GpuPipeline::video_batch_frames(video.grid.grid_h, video.grid.grid_w, video.grid.grid_t);
  const uint64_t batch_patches =
      static_cast<uint64_t>(bt) * video.grid.grid_h * video.grid.grid_w;
  const uint64_t gpu_batch_bytes =
      cfg_.cpu ? (batch_patches * kCpuEncodeBytesPerPatch)
               : (GpuPipeline::device_bytes_for_grid(video.grid.grid_t, video.grid.grid_h,
                                                     video.grid.grid_w) -
                  GpuPipeline::device_bytes(0u));
  // Streaming decode overlaps with batched GPU encode: include both decode_bytes and one batch.
  return video.decode_bytes + gpu_batch_bytes;
}

bool VisionService::enter_place(const std::function<bool()>& alive, uint32_t places) {
  if (places_.try_enter(places)) return true;
  {
    std::lock_guard<std::mutex> lk(mu_);
    ++stats_.waits;
  }
  return places_.enter(alive, places);
}

size_t VisionService::Known::rows_bytes() const noexcept {
  if (!is_video) return rows ? rows->size() * sizeof(float) : size_t{0};
  size_t total = 0u;
  for (const auto& r : video_rows) {
    if (r) total += r->size() * sizeof(float);
  }
  return total;
}

bool VisionService::Known::has_rows() const noexcept {
  return is_video ? !video_rows.empty() : static_cast<bool>(rows);
}

bool VisionService::Known::rows_idle() const noexcept {
  if (!is_video) return rows && rows.use_count() == 1;
  if (video_rows.empty()) return false;
  return std::all_of(video_rows.begin(), video_rows.end(),
                     [](const auto& r) { return !r || r.use_count() == 1; });
}

void VisionService::Known::clear_rows() noexcept {
  rows = nullptr;
  video_rows.clear();
  video_keys.clear();
}

VisionStatus VisionService::need_memory(uint64_t bytes) {
  const auto free_now = [this] { return cfg_.mem_available_bytes ? cfg_.mem_available_bytes() : 0u; };
  const uint64_t want = bytes + cfg_.min_free_bytes;
  uint64_t available = free_now();
  if (available >= want) return {};
  {
    // Rows of other chats make room, but only when that is enough.
    std::lock_guard<std::mutex> lk(mu_);
    uint64_t idle = 0;
    for (const Known& k : known_) {
      if (k.rows_idle()) idle += k.rows_bytes();
    }
    if (available != 0u && available + idle >= want) drop_oldest_locked(want - available);
  }
  available = free_now();
  if (available >= want) return {};
  {
    std::lock_guard<std::mutex> lk(mu_);
    ++stats_.refusals;
  }
  constexpr uint64_t kMiB = 1024u * 1024u;
  return status(Code::NoMemory,
                "not enough free memory to look at a picture right now (" +
                    std::to_string(available / kMiB) + " MiB free, " + std::to_string(bytes / kMiB) +
                    " MiB needed, " + std::to_string(cfg_.min_free_bytes / kMiB) +
                    " MiB must stay free); try again later");
}

bool VisionService::find_known(const std::array<uint8_t, 32>& key, MediaGrid* grid,
                               std::string* unusable) {
  std::lock_guard<std::mutex> lk(mu_);
  for (auto it = known_.begin(); it != known_.end(); ++it) {
    if (it->is_video || it->key != key) continue;
    *grid = it->grid;
    *unusable = it->unusable;
    known_.splice(known_.begin(), known_, it);
    return true;
  }
  return false;
}

bool VisionService::find_known_video(const std::array<uint8_t, 32>& key, PreparedVideo* out,
                                     std::string* unusable) {
  std::lock_guard<std::mutex> lk(mu_);
  for (auto it = known_.begin(); it != known_.end(); ++it) {
    if (!it->is_video || it->key != key) continue;
    *unusable = it->unusable;
    if (it->unusable.empty() && out != nullptr) {
      out->grid = it->grid;
      out->out_h = it->out_h;
      out->out_w = it->out_w;
      out->sampled_frames = it->sampled_frames;
      out->decode_bytes = it->decode_bytes;
      out->timestamps = it->timestamps;
      out->patch_digests = it->patch_digests;
    }
    known_.splice(known_.begin(), known_, it);
    return true;
  }
  return false;
}

VisionService::Rows VisionService::find_rows(const std::array<uint8_t, 32>& key, bool count_hit,
                                             Digest128* rows_key) {
  std::lock_guard<std::mutex> lk(mu_);
  for (auto it = known_.begin(); it != known_.end(); ++it) {
    if (it->is_video || it->key != key) continue;
    if (!it->rows) return nullptr;
    if (count_hit) {
      last_rows_use_ = Clock::now();
      ++stats_.cache_hits;
      known_.splice(known_.begin(), known_, it);
    }
    if (rows_key != nullptr) *rows_key = it->rows_key;
    return it->rows;
  }
  return nullptr;
}

bool VisionService::find_video_rows(const std::array<uint8_t, 32>& key, bool count_hit,
                                    std::vector<Rows>* out_rows,
                                    std::vector<Digest128>* out_keys) {
  std::lock_guard<std::mutex> lk(mu_);
  for (auto it = known_.begin(); it != known_.end(); ++it) {
    if (!it->is_video || it->key != key) continue;
    if (it->video_rows.empty() || it->video_rows.size() != it->grid.grid_t ||
        it->video_keys.size() != it->grid.grid_t) {
      return false;
    }
    if (count_hit) {
      last_rows_use_ = Clock::now();
      ++stats_.cache_hits;
      known_.splice(known_.begin(), known_, it);
    }
    if (out_rows != nullptr) *out_rows = it->video_rows;
    if (out_keys != nullptr) *out_keys = it->video_keys;
    return true;
  }
  return false;
}

void VisionService::trim_cache_locked() {
  for (auto it = known_.rbegin(); it != known_.rend() && known_rows_bytes_ > cfg_.cache_bytes;
       ++it) {
    if (!it->has_rows()) continue;
    known_rows_bytes_ -= it->rows_bytes();
    it->clear_rows();
  }
  while (known_.size() > kMaxKnownPictures) {
    // The oldest without rows goes first: checking it again is cheap, encoding is not.
    auto oldest = std::prev(known_.end());
    for (auto it = known_.end(); it != known_.begin();) {
      if (!(--it)->has_rows()) {
        oldest = it;
        break;
      }
    }
    known_rows_bytes_ -= oldest->rows_bytes();
    known_.erase(oldest);
  }
}

void VisionService::remember(const PreparedPicture& picture, Rows rows, Digest128 rows_key,
                             std::string unusable) {
  std::lock_guard<std::mutex> lk(mu_);
  if (rows) last_rows_use_ = Clock::now();
  for (auto it = known_.begin(); it != known_.end(); ++it) {
    if (it->is_video || it->key != picture.key) continue;
    if (!rows) {
      rows = it->rows;
      rows_key = it->rows_key;
    }
    known_rows_bytes_ -= it->rows_bytes();
    known_.erase(it);
    break;
  }
  Known k;
  k.key = picture.key;
  k.is_video = false;
  k.grid = picture.grid;
  k.unusable = std::move(unusable);
  k.rows_key = rows_key;
  k.rows = std::move(rows);
  if (k.rows_bytes() > cfg_.cache_bytes) k.clear_rows();
  known_rows_bytes_ += k.rows_bytes();
  known_.push_front(std::move(k));
  trim_cache_locked();
}

void VisionService::remember_video(const PreparedVideo& video, std::vector<Rows> patch_rows,
                                   std::vector<Digest128> patch_keys, std::string unusable) {
  std::lock_guard<std::mutex> lk(mu_);
  if (!patch_rows.empty()) last_rows_use_ = Clock::now();
  for (auto it = known_.begin(); it != known_.end(); ++it) {
    if (!it->is_video || it->key != video.key) continue;
    if (patch_rows.empty() && !it->video_rows.empty()) {
      patch_rows = std::move(it->video_rows);
      patch_keys = std::move(it->video_keys);
    }
    known_rows_bytes_ -= it->rows_bytes();
    known_.erase(it);
    break;
  }
  Known k;
  k.key = video.key;
  k.is_video = true;
  k.grid = video.grid;
  k.unusable = std::move(unusable);
  k.out_h = video.out_h;
  k.out_w = video.out_w;
  k.sampled_frames = video.sampled_frames;
  k.decode_bytes = video.decode_bytes;
  k.timestamps = video.timestamps;
  k.patch_digests = video.patch_digests;
  k.video_rows = std::move(patch_rows);
  k.video_keys = std::move(patch_keys);
  if (k.rows_bytes() > cfg_.cache_bytes) k.clear_rows();
  known_rows_bytes_ += k.rows_bytes();
  known_.push_front(std::move(k));
  trim_cache_locked();
}

uint64_t VisionService::drop_oldest_locked(uint64_t bytes) {
  uint64_t freed = 0;
  for (auto it = known_.rbegin(); it != known_.rend() && freed < bytes; ++it) {
    if (!it->rows_idle()) continue;  // held by a request: nothing to gain
    freed += it->rows_bytes();
    it->clear_rows();
  }
  known_rows_bytes_ -= static_cast<size_t>(freed);
  return freed;
}

VisionStatus VisionService::decode(std::span<const uint8_t> bytes, const PreparedPicture& picture,
                                   const std::function<bool()>& alive, Patches* out) {
  if (!decode_gate_.enter(alive)) return status(Code::Cancelled, "cancelled");
  GateHold hold{decode_gate_, true};
  if (picture.decode_bytes != 0u) {
    if (VisionStatus st = need_memory(picture.decode_bytes); !st.ok()) return st;
  }
  Image image;
  std::string error;
  try {
    if (cfg_.decode(bytes, &image, &error) &&
        preprocess_image(image, cfg_.min_pixels, picture.max_pixels, out, &error)) {
      return {};
    }
    if (!ran_out_of_memory(error)) return status(Code::BadPicture, std::move(error));
  } catch (const std::bad_alloc&) {
  }
  return status(Code::NoMemory, "not enough memory to decode the picture; try again later");
}

VisionStatus VisionService::prepare(std::span<const uint8_t> bytes, uint32_t max_pixels,
                                    const std::function<bool()>& alive, PreparedPicture* out) {
  if (!enabled_) return status(Code::BadPicture, "pictures are not enabled on this server");
  max_pixels = std::clamp(max_pixels, cfg_.min_pixels, std::max(cfg_.min_pixels, cfg_.max_pixels));
  PreparedPicture p;
  p.key = picture_key(bytes, cfg_.min_pixels, max_pixels);
  p.max_pixels = max_pixels;
  p.decode_bytes = decode_peak(bytes, cfg_.min_pixels, max_pixels);
  std::string unusable;
  if (find_known(p.key, &p.grid, &unusable)) {
    if (!unusable.empty()) return status(Code::BadPicture, std::move(unusable));
  } else {
    Patches patches;
    VisionStatus st = decode(bytes, p, alive, &patches);
    if (st.code == Code::BadPicture) remember(p, nullptr, {}, st.message);  // the same next time
    if (!st.ok()) return st;
    p.grid = MediaGrid{patches.grid_t, patches.grid_h, patches.grid_w};
    remember(p, nullptr);
  }
  *out = p;
  return {};
}

VisionStatus VisionService::prepare_video(std::span<const uint8_t> bytes, bool low_detail,
                                          double requested_fps, const std::function<bool()>& alive,
                                          PreparedVideo* out) {
  if (!video_enabled_) {
    return status(Code::BadPicture, video_problem_.empty() ? "video is not enabled on this server"
                                                           : video_problem_);
  }
  if (bytes.empty()) return status(Code::BadPicture, "the video is empty");
  if (bytes.size() > cfg_.video.max_bytes) {
    return status(Code::BadPicture, "the video is larger than the configured byte limit");
  }

  const VideoEffectiveParams ep = effective_video_params(cfg_.video, low_detail, requested_fps);
  PreparedVideo p;
  p.key = video_container_key(bytes, ep.min_pixels, ep.max_pixels_per_frame, ep.total_max_pixels,
                              ep.min_frames, ep.max_frames, ep.fps);
  p.effective_fps = ep.fps;
  p.effective_min_frames = ep.min_frames;
  p.effective_max_frames = ep.max_frames;
  p.effective_total_max_pixels = ep.total_max_pixels;

  std::string unusable;
  if (find_known_video(p.key, &p, &unusable)) {
    if (!unusable.empty()) return status(Code::BadPicture, std::move(unusable));
    *out = std::move(p);
    return {};
  }

  if (!decode_gate_.enter(alive)) return status(Code::Cancelled, "cancelled");
  GateHold hold{decode_gate_, true};
  if (find_known_video(p.key, &p, &unusable)) {
    if (!unusable.empty()) return status(Code::BadPicture, std::move(unusable));
    *out = std::move(p);
    return {};
  }

  VideoDecodeOptions opts;
  opts.decoder_bin = cfg_.video.decoder_bin;
  opts.target_fps = ep.fps;
  opts.min_frames = ep.min_frames;
  opts.max_frames = ep.max_frames;
  opts.timeout_s = cfg_.video.timeout_s;

  VideoProbeInfo probe;
  const VideoDecodeResult dr = cfg_.video.probe_video_fn(bytes, opts, alive, &probe);
  if (!dr.ok()) {
    if (dr.status == VideoDecodeStatus::Cancelled) return status(Code::Cancelled, "cancelled");
    if (dr.status == VideoDecodeStatus::Timeout) {
      {
        std::lock_guard<std::mutex> lk(mu_);
        ++stats_.video_timeouts;
      }
      std::string msg = dr.error.empty() ? "video decoding timed out" : dr.error;
      remember_video(p, {}, {}, msg);
      return status(Code::BadPicture, std::move(msg));
    }
    if (dr.status == VideoDecodeStatus::DecoderMissing) {
      std::string msg = dr.error.empty() ? "video decoder binary is missing" : dr.error;
      return status(Code::BadPicture, std::move(msg));
    }
    {
      std::lock_guard<std::mutex> lk(mu_);
      ++stats_.video_decode_failures;
    }
    std::string msg = dr.error.empty() ? "the video could not be decoded" : dr.error;
    remember_video(p, {}, {}, msg);
    return status(Code::BadPicture, std::move(msg));
  }

  const uint32_t sampled = static_cast<uint32_t>(probe.sampled_indices.size());
  if (sampled == 0u || sampled > ep.max_frames) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      ++stats_.video_decode_failures;
    }
    std::string msg = "video produced no usable frames";
    remember_video(p, {}, {}, msg);
    return status(Code::BadPicture, std::move(msg));
  }

  VideoResizePlan plan;
  std::string plan_err;
  if (!plan_video_resize(sampled, probe.height, probe.width, ep.min_pixels,
                         ep.max_pixels_per_frame, ep.total_max_pixels, &plan, &plan_err)) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      ++stats_.video_decode_failures;
    }
    remember_video(p, {}, {}, plan_err);
    return status(Code::BadPicture, std::move(plan_err));
  }

  std::vector<double> patch_ts = probe.patch_timestamps;
  if (patch_ts.empty() && !probe.frame_timestamps.empty()) {
    patch_ts = compute_patch_timestamps(probe.frame_timestamps);
  }
  if (patch_ts.size() != plan.grid_t) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      ++stats_.video_decode_failures;
    }
    std::string msg = "video timestamp count did not match temporal patches";
    remember_video(p, {}, {}, msg);
    return status(Code::BadPicture, std::move(msg));
  }

  p.grid = MediaGrid{plan.grid_t, plan.grid_h, plan.grid_w};
  p.out_h = plan.out_h;
  p.out_w = plan.out_w;
  p.sampled_frames = sampled;
  p.timestamps = std::move(patch_ts);
  p.patch_digests = make_patch_digests(p.key, plan.grid_t);
  const uint32_t bt = GpuPipeline::video_batch_frames(plan.grid_h, plan.grid_w, plan.grid_t);
  const uint64_t two_frames = 2ull * probe.width * probe.height * 3ull;
  const uint64_t batch_patch_buf =
      static_cast<uint64_t>(bt) * plan.grid_h * plan.grid_w * kPatchBytes;
  p.decode_bytes = kVideoChildRssBytes + two_frames + batch_patch_buf;

  remember_video(p);
  *out = std::move(p);
  return {};
}

VisionStatus VisionService::prepare_video_frames(
    std::span<const std::vector<uint8_t>> encoded_frames, bool low_detail, double requested_fps,
    const std::function<bool()>& alive, PreparedVideo* out) {
  if (!video_enabled_) {
    return status(Code::BadPicture, video_problem_.empty() ? "video is not enabled on this server"
                                                           : video_problem_);
  }
  if (encoded_frames.empty()) return status(Code::BadPicture, "the video is empty");

  const VideoEffectiveParams ep =
      effective_video_params(cfg_.video, low_detail, requested_fps, /*is_frame_list=*/true);
  PreparedVideo p;
  p.key = video_frames_key(encoded_frames, ep.min_pixels, ep.max_pixels_per_frame,
                           ep.total_max_pixels, ep.min_frames, ep.max_frames, ep.fps);
  p.effective_fps = ep.fps;
  p.effective_min_frames = ep.min_frames;
  p.effective_max_frames = ep.max_frames;
  p.effective_total_max_pixels = ep.total_max_pixels;

  std::string unusable;
  if (find_known_video(p.key, &p, &unusable)) {
    if (!unusable.empty()) return status(Code::BadPicture, std::move(unusable));
    *out = std::move(p);
    return {};
  }

  if (!decode_gate_.enter(alive)) return status(Code::Cancelled, "cancelled");
  GateHold hold{decode_gate_, true};
  if (find_known_video(p.key, &p, &unusable)) {
    if (!unusable.empty()) return status(Code::BadPicture, std::move(unusable));
    *out = std::move(p);
    return {};
  }

  const auto indices = sample_video_indices(encoded_frames.size(), ep.fps, ep.fps,
                                            /*min_frames=*/1u, ep.max_frames);
  if (indices.empty()) return status(Code::BadPicture, "the video is empty");

  uint32_t w0 = 0u;
  uint32_t h0 = 0u;
  uint64_t max_frame_peak = 0u;
  std::vector<double> frame_ts;
  frame_ts.reserve(indices.size());
  for (size_t i = 0; i < indices.size(); ++i) {
    if (alive && !alive()) return status(Code::Cancelled, "cancelled");
    const auto& fbytes = encoded_frames[indices[i]];
    const uint64_t peak = decode_peak(fbytes, ep.min_pixels, ep.max_pixels_per_frame);
    if (peak > kMaxDecodeBytes) {
      std::string msg = "video frame exceeds maximum decode memory limit";
      {
        std::lock_guard<std::mutex> lk(mu_);
        ++stats_.video_decode_failures;
      }
      remember_video(p, {}, {}, msg);
      return status(Code::BadPicture, std::move(msg));
    }
    if (peak != 0u) {
      if (VisionStatus st = need_memory(peak); !st.ok()) return st;
    }
    Image img;
    std::string err;
    try {
      if (!cfg_.decode(fbytes, &img, &err)) {
        if (ran_out_of_memory(err)) {
          return status(Code::NoMemory, "not enough memory to decode video frame; try again later");
        }
        {
          std::lock_guard<std::mutex> lk(mu_);
          ++stats_.video_decode_failures;
        }
        remember_video(p, {}, {}, err);
        return status(Code::BadPicture, std::move(err));
      }
    } catch (const std::bad_alloc&) {
      return status(Code::NoMemory, "not enough memory to decode video frame; try again later");
    }
    if (i == 0u) {
      w0 = img.width;
      h0 = img.height;
    }
    max_frame_peak = std::max(max_frame_peak,
                              std::max(peak, static_cast<uint64_t>(img.width) * img.height * uint64_t{3}));
    frame_ts.push_back(static_cast<double>(indices[i]) / ep.fps);
  }

  VideoResizePlan plan;
  std::string plan_err;
  if (!plan_video_resize(static_cast<uint32_t>(indices.size()), h0, w0, ep.min_pixels,
                         ep.max_pixels_per_frame, ep.total_max_pixels, &plan, &plan_err)) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      ++stats_.video_decode_failures;
    }
    remember_video(p, {}, {}, plan_err);
    return status(Code::BadPicture, std::move(plan_err));
  }

  p.grid = MediaGrid{plan.grid_t, plan.grid_h, plan.grid_w};
  p.out_h = plan.out_h;
  p.out_w = plan.out_w;
  p.sampled_frames = static_cast<uint32_t>(indices.size());
  p.timestamps = compute_patch_timestamps(frame_ts);
  p.patch_digests = make_patch_digests(p.key, plan.grid_t);
  const uint32_t bt = GpuPipeline::video_batch_frames(plan.grid_h, plan.grid_w, plan.grid_t);
  const uint64_t batch_patch_buf =
      static_cast<uint64_t>(bt) * plan.grid_h * plan.grid_w * kPatchBytes;
  p.decode_bytes = 2u * max_frame_peak + batch_patch_buf;

  remember_video(p);
  *out = std::move(p);
  return {};
}

VisionStatus VisionService::check_memory(std::span<const PreparedPicture> pictures) {
  uint32_t largest = 0;
  uint64_t rows = 0;
  uint64_t decoding = 0;
  for (size_t i = 0; i < pictures.size(); ++i) {
    const PreparedPicture& p = pictures[i];
    const auto same = [&p](const PreparedPicture& o) { return o.key == p.key; };
    if (std::any_of(pictures.begin(), pictures.begin() + static_cast<std::ptrdiff_t>(i), same) ||
        find_rows(p.key, /*count_hit=*/false)) {
      continue;
    }
    rows += p.tokens() * kRowBytesPerToken;
    largest = std::max(largest, p.patches());
    decoding = std::max(decoding, p.decode_bytes);
  }
  if (largest == 0u) return {};
  // Decoding is over before the encoder starts: the larger of the two counts.
  const uint64_t encoding = largest * kPatchBytes + encode_bytes(largest) +
                            (open_.load(std::memory_order_acquire) ? 0u : open_bytes());
  return need_memory(rows + std::max(decoding, encoding));
}

VisionStatus VisionService::check_video_memory(std::span<const PreparedPicture> pictures,
                                               std::span<const PreparedVideo> videos) {
  uint64_t rows = 0;
  uint64_t pic_peak = 0;
  bool any_work = false;
  for (size_t i = 0; i < pictures.size(); ++i) {
    const PreparedPicture& p = pictures[i];
    const auto same = [&p](const PreparedPicture& o) { return o.key == p.key; };
    if (std::any_of(pictures.begin(), pictures.begin() + static_cast<std::ptrdiff_t>(i), same) ||
        find_rows(p.key, /*count_hit=*/false)) {
      continue;
    }
    any_work = true;
    rows += p.tokens() * kRowBytesPerToken;
    pic_peak = std::max(pic_peak, std::max(p.decode_bytes, p.patches() * kPatchBytes + encode_bytes(p.patches())));
  }
  uint64_t vid_peak = 0;
  for (size_t i = 0; i < videos.size(); ++i) {
    const PreparedVideo& v = videos[i];
    const auto same = [&v](const PreparedVideo& o) { return o.key == v.key; };
    if (std::any_of(videos.begin(), videos.begin() + static_cast<std::ptrdiff_t>(i), same) ||
        find_video_rows(v.key, /*count_hit=*/false, nullptr, nullptr)) {
      continue;
    }
    any_work = true;
    rows += v.tokens() * kRowBytesPerToken;
    vid_peak = std::max(vid_peak, video_encode_work_bytes(v));
  }
  if (!any_work) return {};
  const uint64_t open_need = open_.load(std::memory_order_acquire) ? 0u : open_bytes();
  return need_memory(rows + std::max(pic_peak, vid_peak) + open_need);
}

VisionStatus VisionService::rows(std::span<const uint8_t> bytes, const PreparedPicture& picture,
                                 const EncodeTurns& turns, Rows* out, Digest128* rows_key) {
  if (!enabled_) return status(Code::BadPicture, "pictures are not enabled on this server");
  if (Rows known = find_rows(picture.key, /*count_hit=*/true, rows_key)) {
    *out = std::move(known);
    return {};
  }
  // The place in the encode queue comes before the device turn, never the other way round: whoever
  // waits here holds nothing another request could need.
  if (!encode_gate_.try_enter()) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      ++stats_.waits;
    }
    if (!encode_gate_.enter(turns.alive)) return status(Code::Cancelled, "cancelled");
  }
  GateHold hold{encode_gate_, true};
  if (Rows known = find_rows(picture.key, /*count_hit=*/true, rows_key)) {  // the same picture was ahead of us
    *out = std::move(known);
    return {};
  }
  VisionStatus st;
  try {
    st = encode_locked(bytes, picture, turns, out, rows_key);
  } catch (const std::bad_alloc&) {
    st = status(Code::NoMemory, "not enough memory to encode the picture; try again later");
    std::fprintf(stderr, "[vision] %s\n", st.message.c_str());
    close_encoder_with_turns(turns, /*already_holding_turn=*/false);
    std::lock_guard<std::mutex> lk(mu_);
    ++stats_.refusals;
  } catch (const std::exception& e) {
    st = status(Code::Failed, std::string("picture encoding failed: ") + e.what());
  } catch (...) {
    st = status(Code::Failed, "picture encoding failed");
  }
  if (st.code == Code::Failed) {
    // A failed device call leaves the encoder unusable: close under GPU turn (or defer).
    std::fprintf(stderr, "[vision] %s\n", st.message.c_str());
    close_encoder_with_turns(turns, /*already_holding_turn=*/false);
    std::lock_guard<std::mutex> lk(mu_);
    ++stats_.failures;
  }
  last_use_ = Clock::now();
  last_use_ms_.store(
      std::chrono::duration_cast<std::chrono::milliseconds>(last_use_.time_since_epoch()).count(),
      std::memory_order_release);
  return st;
}

VisionStatus VisionService::encode_video(std::span<const uint8_t> bytes, const PreparedVideo& video,
                                         const EncodeTurns& turns,
                                         std::vector<Rows>* out_patch_rows,
                                         std::vector<Digest128>* out_patch_keys) {
  return encode_video_impl(bytes, {}, /*is_frame_list=*/false, video, turns, out_patch_rows,
                           out_patch_keys);
}

VisionStatus VisionService::encode_video_frames(
    std::span<const std::vector<uint8_t>> encoded_frames, const PreparedVideo& video,
    const EncodeTurns& turns, std::vector<Rows>* out_patch_rows,
    std::vector<Digest128>* out_patch_keys) {
  return encode_video_impl({}, encoded_frames, /*is_frame_list=*/true, video, turns, out_patch_rows,
                           out_patch_keys);
}

VisionStatus VisionService::encode_video_impl(
    std::span<const uint8_t> container_bytes,
    std::span<const std::vector<uint8_t>> encoded_frames, bool is_frame_list,
    const PreparedVideo& video, const EncodeTurns& turns, std::vector<Rows>* out_patch_rows,
    std::vector<Digest128>* out_patch_keys) {
  if (!video_enabled_) {
    return status(Code::BadPicture, video_problem_.empty() ? "video is not enabled on this server"
                                                           : video_problem_);
  }
  if (find_video_rows(video.key, /*count_hit=*/true, out_patch_rows, out_patch_keys)) return {};
  if (!encode_gate_.try_enter()) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      ++stats_.waits;
    }
    if (!encode_gate_.enter(turns.alive)) return status(Code::Cancelled, "cancelled");
  }
  GateHold hold{encode_gate_, true};
  if (find_video_rows(video.key, /*count_hit=*/true, out_patch_rows, out_patch_keys)) return {};

  VisionStatus st;
  bool decode_error_recorded = false;
  try {
    st = encode_video_locked(container_bytes, encoded_frames, is_frame_list, video, turns,
                             out_patch_rows, out_patch_keys, &decode_error_recorded);
  } catch (const std::bad_alloc&) {
    st = status(Code::NoMemory, "not enough memory to encode the video; try again later");
    std::fprintf(stderr, "[vision] %s\n", st.message.c_str());
    close_encoder_with_turns(turns, /*already_holding_turn=*/false);
    std::lock_guard<std::mutex> lk(mu_);
    ++stats_.refusals;
  } catch (const std::exception& e) {
    st = status(Code::Failed, std::string("video encoding failed: ") + e.what());
  } catch (...) {
    st = status(Code::Failed, "video encoding failed");
  }
  if (st.code == Code::Failed && !decode_error_recorded) {
    std::fprintf(stderr, "[vision] %s\n", st.message.c_str());
    close_encoder_with_turns(turns, /*already_holding_turn=*/false);
    std::lock_guard<std::mutex> lk(mu_);
    ++stats_.failures;
  }
  last_use_ = Clock::now();
  last_use_ms_.store(
      std::chrono::duration_cast<std::chrono::milliseconds>(last_use_.time_since_epoch()).count(),
      std::memory_order_release);
  return st;
}

VisionStatus VisionService::encode_locked(std::span<const uint8_t> bytes,
                                          const PreparedPicture& picture, const EncodeTurns& turns,
                                          Rows* out, Digest128* rows_key) {
  const auto alive = [&turns] { return !turns.alive || turns.alive(); };
  Patches patches;
  VisionStatus st = decode(bytes, picture, turns.alive, &patches);
  if (!st.ok()) return st;
  if (patches.grid_t != picture.grid.grid_t || patches.grid_h != picture.grid.grid_h ||
      patches.grid_w != picture.grid.grid_w) {
    return status(Code::Failed, "picture encoding failed: the picture changed its size");
  }

  const uint64_t work_bytes = encode_bytes(picture.patches()) + picture.tokens() * kRowBytesPerToken;
  TurnHold turn{turns};
  // Drain any deferred close from a prior disconnected failure while holding the GPU turn.
  if (encoder_ != nullptr && encoder_close_requested_.load(std::memory_order_acquire)) {
    const bool on_dev = std::strcmp(encoder_->backend(), "cpu") != 0;
    if (on_dev && turns.begin) {
      if (!turns.begin()) return status(Code::Cancelled, "cancelled");
      turn.held = true;
    }
    close_encoder_locked();
  }
  if (encoder_ == nullptr) {
    st = need_memory(open_bytes() + work_bytes);
    if (!st.ok()) return st;
    // GPU encoder open shares the process-wide `ZeDeviceSession` and submits weight DMA;
    // synchronize it with `EncodeTurns` so it never races active LLM GPU work.
    if (!cfg_.cpu && !turn.held && turns.begin) {
      if (!turns.begin()) return status(Code::Cancelled, "cancelled");
      turn.held = true;
    }
    std::string error;
    const auto t_open = Clock::now();
    encoder_ = cfg_.open_encoder(cfg_.weights_path, &error);
    if (encoder_ == nullptr) return status(Code::Failed, "the picture encoder did not open: " + error);
    open_.store(true, std::memory_order_release);
    last_use_ = Clock::now();
    last_use_ms_.store(
        std::chrono::duration_cast<std::chrono::milliseconds>(last_use_.time_since_epoch()).count(),
        std::memory_order_release);
    {
      std::lock_guard<std::mutex> lk(mu_);
      stats_.backend = encoder_->backend();
      stats_.last_open_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_open).count();
    }
    if (std::strcmp(encoder_->backend(), "cpu") == 0) {
      turn.end();
    }
  }
  st = need_memory(work_bytes);
  if (!st.ok()) return st;
  if (!alive()) return status(Code::Cancelled, "cancelled");

  std::shared_ptr<std::vector<float>> rows;
  try {
    rows = std::make_shared<std::vector<float>>(static_cast<size_t>(picture.tokens()) * kHiddenSize);
  } catch (const std::bad_alloc&) {
    if (turn.held) close_encoder_with_turns(turns, /*already_holding_turn=*/true);
    turn.end();
    throw;
  }
  // The CPU tower does not use the device, and one of its stages can take seconds: holding the turn
  // for it would stop every chat. It runs beside them and only looks for a cancel.
  const bool on_device = std::strcmp(encoder_->backend(), "cpu") != 0;
  bool cancelled = false;
  bool yield_dropped_turn = false;
  Clock::duration waited{};
  if (on_device && !turn.held && turns.begin) {
    if (!turns.begin()) return status(Code::Cancelled, "cancelled");
    turn.held = true;
  }
  if (on_device && turn.held && turns.yield) {
    const auto ty = Clock::now();
    const bool keep = turns.yield();
    waited += Clock::now() - ty;
    if (!keep) {
      yield_dropped_turn = true;
      turn.end();
      return status(Code::Cancelled, "cancelled");
    }
  }
  const std::function<bool()> yield = [&] {
    const auto t = Clock::now();
    const bool keep = (on_device && turns.yield) ? turns.yield() : alive();
    waited += Clock::now() - t;
    if (!keep) {
      cancelled = true;
      if (on_device && turns.yield) yield_dropped_turn = true;
    }
    return keep;
  };
  const auto t0 = Clock::now();
  std::string error;
  bool encoded = false;
  try {
    encoded = encoder_->encode(patches.pixels.data(), patches.grid_t, patches.grid_h,
                               patches.grid_w, rows->data(), &error, yield);
  } catch (const std::bad_alloc&) {
    // Close GPU encoder BEFORE releasing `turn` so shared-session teardown never races LLM turns!
    close_encoder_with_turns(turns, turn.held && !yield_dropped_turn);
    turn.end();
    throw;
  } catch (...) {
    close_encoder_with_turns(turns, turn.held && !yield_dropped_turn);
    turn.end();
    throw;
  }
  const auto spent = Clock::now() - t0 - waited;
  if (cancelled) {
    if (encoder_ && encoder_->needs_scratch_release()) {
      if (turn.held && !yield_dropped_turn) {
        encoder_->release_scratch_buffers();
      } else {
        scratch_release_requested_.store(true, std::memory_order_release);
      }
    }
    turn.end();
    return status(Code::Cancelled, "cancelled");
  }
  if (!encoded) {
    close_encoder_with_turns(turns, turn.held && !yield_dropped_turn);
    turn.end();
    return status(Code::Failed, "picture encoding failed: " + error);
  }
  if (!std::all_of(rows->begin(), rows->end(), [](float v) { return std::isfinite(v); })) {
    close_encoder_with_turns(turns, turn.held && !yield_dropped_turn);
    turn.end();
    return status(Code::Failed, "picture encoding failed: the encoder returned invalid numbers");
  }
  turn.end();
  {
    std::lock_guard<std::mutex> lk(mu_);
    ++stats_.encodes;
    stats_.last_encode_ms = std::chrono::duration<double, std::milli>(spent).count();
  }
  // Once per picture, here, where nothing holds the device.
  const Digest128 key = compute_span_digest(rows->data(), rows->size() * sizeof(float), picture.grid.grid_t,
                                            picture.grid.grid_h, picture.grid.grid_w);
  remember(picture, rows, key);
  if (rows_key != nullptr) *rows_key = key;
  *out = std::move(rows);
  return {};
}

VisionStatus VisionService::encode_video_locked(
    std::span<const uint8_t> container_bytes,
    std::span<const std::vector<uint8_t>> encoded_frames, bool is_frame_list,
    const PreparedVideo& video, const EncodeTurns& turns, std::vector<Rows>* out_patch_rows,
    std::vector<Digest128>* out_patch_keys, bool* decode_error_recorded) {
  if (decode_error_recorded != nullptr) *decode_error_recorded = false;
  const auto alive = [&turns] { return !turns.alive || turns.alive(); };
  const uint32_t grid_t = video.grid.grid_t;
  const uint32_t grid_h = video.grid.grid_h;
  const uint32_t grid_w = video.grid.grid_w;
  if (grid_t == 0u || grid_h == 0u || grid_w == 0u || video.out_h == 0u || video.out_w == 0u ||
      video.sampled_frames == 0u) {
    return status(Code::Failed, "video encoding failed: invalid prepared video grid");
  }

  const uint32_t batch_cap_t = GpuPipeline::video_batch_frames(grid_h, grid_w, grid_t);
  const size_t patches_per_t = static_cast<size_t>(grid_h) * grid_w;
  const size_t patch_floats_per_t = patches_per_t * kPatchFloats;
  const uint32_t tokens_per_t = video.patch_tokens();
  const size_t out_floats_per_t = static_cast<size_t>(tokens_per_t) * kHiddenSize;

  const uint64_t work_bytes =
      video_encode_work_bytes(video) + static_cast<uint64_t>(video.tokens()) * kRowBytesPerToken;
  if (encoder_ != nullptr && encoder_close_requested_.load(std::memory_order_acquire)) {
    TurnHold close_turn{turns};
    const bool on_dev = std::strcmp(encoder_->backend(), "cpu") != 0;
    if (on_dev && turns.begin) {
      if (!turns.begin()) return status(Code::Cancelled, "cancelled");
      close_turn.held = true;
    }
    close_encoder_locked();
    close_turn.end();
  }
  if (encoder_ == nullptr) {
    VisionStatus st = need_memory(open_bytes() + work_bytes);
    if (!st.ok()) return st;
    TurnHold open_turn{turns};
    if (!cfg_.cpu && turns.begin) {
      if (!turns.begin()) return status(Code::Cancelled, "cancelled");
      open_turn.held = true;
    }
    std::string error;
    const auto t_open = Clock::now();
    encoder_ = cfg_.open_encoder(cfg_.weights_path, &error);
    open_turn.end();  // release turn before CPU child video decode runs
    if (encoder_ == nullptr) {
      return status(Code::Failed, "the picture encoder did not open: " + error);
    }
    open_.store(true, std::memory_order_release);
    last_use_ = Clock::now();
    last_use_ms_.store(
        std::chrono::duration_cast<std::chrono::milliseconds>(last_use_.time_since_epoch()).count(),
        std::memory_order_release);
    std::lock_guard<std::mutex> lk(mu_);
    stats_.backend = encoder_->backend();
    stats_.last_open_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_open).count();
  }
  if (VisionStatus st = need_memory(work_bytes); !st.ok()) return st;
  if (!alive()) return status(Code::Cancelled, "cancelled");

  const bool on_device = std::strcmp(encoder_->backend(), "cpu") != 0;
  std::vector<float> batch_pixels;
  batch_pixels.reserve(static_cast<size_t>(batch_cap_t) * patch_floats_per_t);
  uint32_t batch_t = 0u;
  std::vector<float> batch_out;
  std::vector<Rows> all_rows;
  std::vector<Digest128> all_keys;
  all_rows.reserve(grid_t);
  all_keys.reserve(grid_t);
  Clock::duration encode_spent{};

  auto fail_encoder = [&](std::string msg) -> VisionStatus {
    return status(Code::Failed, std::move(msg));
  };

  auto flush_batch = [&]() -> VisionStatus {
    if (batch_t == 0u) return {};
    if (!alive()) return status(Code::Cancelled, "cancelled");
    batch_out.resize(static_cast<size_t>(batch_t) * out_floats_per_t);
    bool cancelled = false;
    bool yield_dropped_turn = false;
    Clock::duration waited{};
    TurnHold turn{turns};
    if (on_device && turns.begin) {
      if (!turns.begin()) return status(Code::Cancelled, "cancelled");
      turn.held = true;
    }
    const std::function<bool()> yield = [&] {
      const auto t = Clock::now();
      const bool keep = (on_device && turns.yield) ? turns.yield() : alive();
      waited += Clock::now() - t;
      if (!keep) {
        cancelled = true;
        if (on_device && turns.yield) yield_dropped_turn = true;
      }
      return keep;
    };
    const auto t0 = Clock::now();
    std::string err;
    bool encoded = false;
    try {
      encoded = encoder_->encode(batch_pixels.data(), batch_t, grid_h, grid_w,
                                 batch_out.data(), &err, yield);
    } catch (const std::bad_alloc&) {
      // Close GPU encoder BEFORE releasing `turn` so shared-session teardown never races LLM turns!
      close_encoder_with_turns(turns, turn.held && !yield_dropped_turn);
      turn.end();
      throw;
    } catch (...) {
      close_encoder_with_turns(turns, turn.held && !yield_dropped_turn);
      turn.end();
      throw;
    }
    encode_spent += Clock::now() - t0 - waited;
    if (cancelled) {
      if (encoder_ && encoder_->needs_scratch_release()) {
        if (turn.held && !yield_dropped_turn) {
          encoder_->release_scratch_buffers();
        } else {
          scratch_release_requested_.store(true, std::memory_order_release);
        }
      }
      turn.end();
      return status(Code::Cancelled, "cancelled");
    }
    if (!encoded) {
      close_encoder_with_turns(turns, turn.held && !yield_dropped_turn);
      turn.end();
      return fail_encoder("video encoding failed: " + err);
    }
    if (!std::all_of(batch_out.begin(), batch_out.end(), [](float v) { return std::isfinite(v); })) {
      close_encoder_with_turns(turns, turn.held && !yield_dropped_turn);
      turn.end();
      return fail_encoder("video encoding failed: the encoder returned invalid numbers");
    }
    turn.end();
    for (uint32_t b = 0; b < batch_t; ++b) {
      const float* src = batch_out.data() + static_cast<size_t>(b) * out_floats_per_t;
      auto block = std::make_shared<std::vector<float>>(src, src + out_floats_per_t);
      const Digest128 key = compute_span_digest(block->data(), block->size() * sizeof(float),
                                                /*grid_t=*/1u, grid_h, grid_w);
      all_rows.push_back(std::move(block));
      all_keys.push_back(key);
    }
    batch_pixels.clear();
    batch_t = 0u;
    return {};
  };

  auto push_pair = [&](const Image& fa, const Image& fb, bool defer_final_flush) -> VisionStatus {
    Patches patch;
    std::string perr;
    if (!preprocess_frame_pair(fa, fb, video.out_h, video.out_w, &patch, &perr)) {
      if (ran_out_of_memory(perr)) {
        return status(Code::NoMemory, "not enough memory to preprocess video frames; try again later");
      }
      return status(Code::Failed, "video frame preprocessing failed: " + perr);
    }
    if (patch.pixels.size() != patch_floats_per_t) {
      return status(Code::Failed, "video frame preprocessing produced unexpected patch count");
    }
    batch_pixels.insert(batch_pixels.end(), patch.pixels.begin(), patch.pixels.end());
    ++batch_t;
    const bool is_final_patch = (all_rows.size() + batch_t >= grid_t);
    if (batch_t >= batch_cap_t && !(defer_final_flush && is_final_patch)) {
      return flush_batch();
    }
    return {};
  };

  bool has_pending = false;
  Image pending;
  VisionStatus stream_st;

  if (!is_frame_list) {
    VideoDecodeOptions opts;
    opts.decoder_bin = cfg_.video.decoder_bin;
    opts.target_fps = video.effective_fps;
    opts.min_frames = video.effective_min_frames;
    opts.max_frames = video.effective_max_frames;
    opts.timeout_s = cfg_.video.timeout_s;

    VideoProbeInfo probe_info;
    const VideoDecodeResult dr = cfg_.video.decode_video_fn(
        container_bytes, opts, alive, &probe_info,
        [&](uint32_t, double, Image&& frame) -> bool {
          if (!alive()) {
            stream_st = status(Code::Cancelled, "cancelled");
            return false;
          }
          if (!has_pending) {
            pending = std::move(frame);
            has_pending = true;
            return true;
          }
          // At most 2 raw RGB frames live here (`pending` and `frame`); both released immediately.
          stream_st = push_pair(pending, frame, /*defer_final_flush=*/true);
          pending = Image{};
          has_pending = false;
          return stream_st.ok();
        });
    if (!stream_st.ok()) return stream_st;
    if (!dr.ok()) {
      if (dr.status == VideoDecodeStatus::Cancelled) return status(Code::Cancelled, "cancelled");
      if (dr.status == VideoDecodeStatus::Timeout) {
        if (decode_error_recorded != nullptr) *decode_error_recorded = true;
        std::lock_guard<std::mutex> lk(mu_);
        ++stats_.video_timeouts;
        return status(Code::Failed,
                      dr.error.empty() ? "video decoding timed out" : dr.error);
      }
      if (decode_error_recorded != nullptr) *decode_error_recorded = true;
      {
        std::lock_guard<std::mutex> lk(mu_);
        ++stats_.video_decode_failures;
      }
      const std::string err_msg =
          "video decoding failed: " +
          (dr.error.empty() ? std::string("decode error") : dr.error);
      if (dr.status == VideoDecodeStatus::BadVideo) {
        remember_video(video, {}, {}, err_msg);
      }
      return status(Code::Failed, err_msg);
    }
  } else {
    const auto indices = sample_video_indices(encoded_frames.size(), video.effective_fps,
                                              video.effective_fps, /*min_frames=*/1u,
                                              video.effective_max_frames);
    for (uint32_t idx : indices) {
      if (!alive()) return status(Code::Cancelled, "cancelled");
      Image frame;
      std::string err;
      {
        if (!decode_gate_.enter(alive)) return status(Code::Cancelled, "cancelled");
        GateHold dhold{decode_gate_, true};
        if (!cfg_.decode(encoded_frames[idx], &frame, &err)) {
          if (ran_out_of_memory(err)) {
            return status(Code::NoMemory,
                          "not enough memory to decode video frame; try again later");
          }
          if (decode_error_recorded != nullptr) *decode_error_recorded = true;
          {
            std::lock_guard<std::mutex> lk(mu_);
            ++stats_.video_decode_failures;
          }
          return status(Code::Failed, "video frame decoding failed: " + err);
        }
      }
      if (!has_pending) {
        pending = std::move(frame);
        has_pending = true;
        continue;
      }
      VisionStatus pst = push_pair(pending, frame, /*defer_final_flush=*/false);
      pending = Image{};
      has_pending = false;
      if (!pst.ok()) return pst;
    }
  }

  // Odd frame count: repeat the last frame once (matching Qwen3VLVideoProcessor).
  if (has_pending) {
    VisionStatus pst = push_pair(pending, pending, /*defer_final_flush=*/false);
    pending = Image{};
    has_pending = false;
    if (!pst.ok()) return pst;
  }

  if (VisionStatus fst = flush_batch(); !fst.ok()) return fst;
  if (all_rows.size() != grid_t || all_keys.size() != grid_t) {
    return status(Code::Failed, "video encoding failed: decoded temporal patch count mismatch");
  }

  {
    std::lock_guard<std::mutex> lk(mu_);
    ++stats_.video_encodes;
    stats_.last_encode_ms = std::chrono::duration<double, std::milli>(encode_spent).count();
  }
  remember_video(video, all_rows, all_keys);
  if (out_patch_rows != nullptr) *out_patch_rows = std::move(all_rows);
  if (out_patch_keys != nullptr) *out_patch_keys = std::move(all_keys);
  return {};
}

void VisionService::close_encoder_locked() {
  encoder_.reset();
  open_.store(false, std::memory_order_release);
  encoder_close_requested_.store(false, std::memory_order_release);
  scratch_release_requested_.store(false, std::memory_order_release);
  std::lock_guard<std::mutex> lk(mu_);
  stats_.backend.clear();
}

void VisionService::close_encoder_with_turns(const EncodeTurns& turns, bool already_holding_turn) {
  if (encoder_ == nullptr) {
    encoder_close_requested_.store(false, std::memory_order_release);
    scratch_release_requested_.store(false, std::memory_order_release);
    return;
  }
  const bool on_device = std::strcmp(encoder_->backend(), "cpu") != 0;
  if (!on_device || already_holding_turn || !turns.begin) {
    close_encoder_locked();
    return;
  }
  TurnHold close_turn{turns};
  if (turns.begin()) {
    close_turn.held = true;
    close_encoder_locked();
    close_turn.end();
  } else {
    // Caller disconnected / cannot acquire the shared GPU turn right now: NEVER tear down
    // shared ZeDeviceSession resources unlocked. Defer to `idle_loop()` (`sched_.try_lock()` ->
    // `tidy(true)`) or the next request's locked turn.
    encoder_close_requested_.store(true, std::memory_order_release);
  }
}

bool VisionService::encoder_close_due() const noexcept {
  if (!open_.load(std::memory_order_acquire)) return false;
  if (encoder_close_requested_.load(std::memory_order_acquire) ||
      scratch_release_requested_.load(std::memory_order_acquire)) {
    return true;
  }
  const int64_t last_ms = last_use_ms_.load(std::memory_order_acquire);
  if (last_ms <= 0) return false;
  const int64_t now_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now().time_since_epoch())
          .count();
  return (now_ms - last_ms) >= cfg_.idle_close.count();
}

void VisionService::tidy(bool allow_close_encoder) {
  bool kept = false;
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (known_rows_bytes_ != 0u && Clock::now() - last_rows_use_ >= cfg_.cache_idle) {
      for (Known& k : known_) k.clear_rows();  // the sizes stay known, they are tiny
      std::fprintf(stderr, "[vision] freed %zu MiB of kept media: not used for a while\n",
                   known_rows_bytes_ >> 20u);
      known_rows_bytes_ = 0;
    }
    kept = known_rows_bytes_ != 0u;
  }
  if (kept && cfg_.mem_available_bytes) {
    const uint64_t available = cfg_.mem_available_bytes();
    if (available != 0u && available < cfg_.min_free_bytes) {
      std::lock_guard<std::mutex> lk(mu_);
      if (const uint64_t freed = drop_oldest_locked(cfg_.min_free_bytes - available)) {
        std::fprintf(stderr, "[vision] freed %llu MiB of kept media: memory is short\n",
                     static_cast<unsigned long long>(freed >> 20u));
      }
    }
  }
  if (!allow_close_encoder || !open_.load(std::memory_order_acquire) || !encode_gate_.try_enter()) {
    return;
  }
  GateHold hold{encode_gate_, true};
  if (encoder_ == nullptr) {
    encoder_close_requested_.store(false, std::memory_order_release);
    scratch_release_requested_.store(false, std::memory_order_release);
    return;
  }
  if (encoder_close_requested_.load(std::memory_order_acquire)) {
    close_encoder_locked();
    std::fprintf(stderr, "[vision] encoder closed: deferred teardown after failure\n");
    return;
  }
  if (Clock::now() - last_use_ >= cfg_.idle_close) {
    close_encoder_locked();
    std::fprintf(stderr, "[vision] encoder closed: no new picture for %lld s\n",
                 static_cast<long long>(
                     std::chrono::duration_cast<std::chrono::seconds>(cfg_.idle_close).count()));
    return;
  }
  if (scratch_release_requested_.load(std::memory_order_acquire)) {
    encoder_->release_scratch_buffers();
    scratch_release_requested_.store(false, std::memory_order_release);
  }
}

VisionService::Stats VisionService::stats() const {
  std::lock_guard<std::mutex> lk(mu_);
  Stats s = stats_;
  s.enabled = enabled_;
  s.video_enabled = video_enabled_;
  s.kept_bytes = known_rows_bytes_;
  s.open = open_.load(std::memory_order_acquire);
  return s;
}

}  // namespace arcjet::vision
