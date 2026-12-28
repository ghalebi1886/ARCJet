// Ticket 11e: VisionService video orchestration tests (mock decoder + mock encoder).
// Covers startup checks, env config, prepare_video / prepare_video_frames caching & detail:low,
// streaming frame-pair preprocessing, <= 4,096 patch batching, shared 384 MiB LRU cache,
// batched memory refusal, cancellation, and encoder/decoder failure handling.

#include "picture_test_util.h"
#include "test_harness.h"
#include "encoder_gpu.h"
#include "video_decode.h"
#include "vision_cache_key.h"
#include "vision_service.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using arcjet::vision::compute_patch_timestamps;
using arcjet::vision::compute_span_digest;
using arcjet::vision::Digest128;
using arcjet::vision::EncodeTurns;
using arcjet::vision::GpuPipeline;
using arcjet::vision::Image;
using arcjet::vision::kHiddenSize;
using arcjet::vision::kPatchFloats;
using arcjet::vision::PreparedPicture;
using arcjet::vision::PreparedVideo;
using arcjet::vision::sample_video_indices;
using arcjet::vision::VideoDecodeOptions;
using arcjet::vision::VideoDecodeResult;
using arcjet::vision::VideoDecodeStatus;
using arcjet::vision::VideoFrameCallback;
using arcjet::vision::VideoProbeInfo;
using arcjet::vision::VisionService;
using arcjet::vision::VisionServiceConfig;
using arcjet::vision::VisionStatus;
using arcjet_test::make_bmp;
using Code = VisionStatus::Code;
using namespace std::chrono_literals;

namespace {

constexpr uint64_t kGiB = 1024ull * 1024 * 1024;

struct VideoEncodeCall {
  uint32_t grid_t = 0;
  uint32_t grid_h = 0;
  uint32_t grid_w = 0;
};

struct VideoTestLog {
  std::atomic<int> opens{0};
  std::atomic<int> closes{0};
  std::atomic<int> encodes{0};
  std::atomic<int> probes{0};
  std::atomic<int> decodes{0};
  std::atomic<int> cancelled{0};
  std::atomic<int> running{0};
  std::atomic<bool> hold{false};
  std::atomic<bool> fail_encode{false};
  std::atomic<bool> bad_numbers{false};
  std::atomic<int> launches{2};

  std::mutex mu;
  std::vector<VideoEncodeCall> calls;
  VideoDecodeOptions last_probe_opts{};
  VideoDecodeOptions last_decode_opts{};

  // Decoder behavior overrides.
  VideoDecodeStatus forced_probe_status = VideoDecodeStatus::Ok;
  std::string forced_probe_error;
  VideoDecodeStatus forced_decode_status = VideoDecodeStatus::Ok;
  std::string forced_decode_error;
  uint32_t video_w = 640u;
  uint32_t video_h = 360u;
  uint64_t total_frames = 300u;  // 10s @ 30fps
  double src_fps = 30.0;
};

// Encoder that fills each temporal patch `t` independently from that patch's first pixel float,
// and records every `(grid_t, grid_h, grid_w)` batch call.
class BatchTrackingEncoder final : public arcjet::vision::Encoder {
 public:
  explicit BatchTrackingEncoder(std::shared_ptr<VideoTestLog> log) : log_(std::move(log)) {
    ++log_->opens;
  }
  ~BatchTrackingEncoder() override { ++log_->closes; }

  bool encode(const float* pixels, uint32_t grid_t, uint32_t grid_h, uint32_t grid_w, float* out,
              std::string* error, const std::function<bool()>& yield) override {
    ++log_->encodes;
    {
      std::lock_guard<std::mutex> lk(log_->mu);
      log_->calls.push_back({grid_t, grid_h, grid_w});
    }
    ++log_->running;
    struct Leave {
      std::atomic<int>& r;
      ~Leave() { --r; }
    } leave{log_->running};

    for (int i = 0; i < log_->launches || log_->hold; ++i) {
      if (yield && !yield()) {
        ++log_->cancelled;
        if (error) *error = "cancelled";
        return false;
      }
      if (log_->hold) std::this_thread::sleep_for(1ms);
    }
    if (log_->fail_encode) {
      if (error) *error = "gpu device lost";
      return false;
    }

    const size_t patches_per_t = static_cast<size_t>(grid_h) * grid_w;
    const size_t tokens_per_t = patches_per_t / 4u;
    const size_t out_floats_per_t = tokens_per_t * kHiddenSize;
    for (uint32_t t = 0; t < grid_t; ++t) {
      const float* p_src = pixels + static_cast<size_t>(t) * patches_per_t * kPatchFloats;
      // Combine t0 (offset 0) and t1 (offset 256) so distinct frame pairs produce distinct outputs.
      const float val = log_->bad_numbers
                            ? std::numeric_limits<float>::quiet_NaN()
                            : (p_src[0] * 0.75f + p_src[256] * 0.25f + 3.0f);
      float* dst = out + static_cast<size_t>(t) * out_floats_per_t;
      std::fill(dst, dst + out_floats_per_t, val);
    }
    return true;
  }

  const char* backend() const override { return "mock-gpu"; }

 private:
  std::shared_ptr<VideoTestLog> log_;
};

Image make_solid_frame(uint32_t w, uint32_t h, uint8_t r, uint8_t g, uint8_t b) {
  Image im;
  im.width = w;
  im.height = h;
  im.rgb.resize(static_cast<size_t>(w) * h * 3u);
  for (size_t i = 0; i < im.rgb.size(); i += 3u) {
    im.rgb[i + 0u] = r;
    im.rgb[i + 1u] = g;
    im.rgb[i + 2u] = b;
  }
  return im;
}

struct VideoFixture {
  arcjet_test::TempWeights weights;
  std::shared_ptr<VideoTestLog> log = std::make_shared<VideoTestLog>();
  std::shared_ptr<std::atomic<uint64_t>> free_bytes =
      std::make_shared<std::atomic<uint64_t>>(64 * kGiB);

  VisionServiceConfig make_config() const {
    VisionServiceConfig cfg;
    cfg.weights_path = weights.path();
    cfg.open_encoder = [l = log](const std::string&,
                                 std::string*) -> std::unique_ptr<arcjet::vision::Encoder> {
      return std::make_unique<BatchTrackingEncoder>(l);
    };
    cfg.mem_available_bytes = [fb = free_bytes] { return fb->load(); };
    cfg.video.enabled = true;
    cfg.video.probe_video_fn = [l = log](std::span<const uint8_t> bytes,
                                         const VideoDecodeOptions& opts,
                                         const std::function<bool()>& alive,
                                         VideoProbeInfo* out) -> VideoDecodeResult {
      ++l->probes;
      {
        std::lock_guard<std::mutex> lk(l->mu);
        l->last_probe_opts = opts;
      }
      if (alive && !alive()) return {VideoDecodeStatus::Cancelled, "cancelled"};
      if (l->forced_probe_status != VideoDecodeStatus::Ok) {
        return {l->forced_probe_status, l->forced_probe_error};
      }
      if (bytes.size() < 4u) return {VideoDecodeStatus::BadVideo, "truncated video"};
      const auto indices = sample_video_indices(l->total_frames, l->src_fps, opts.target_fps,
                                                opts.min_frames, opts.max_frames);
      out->width = l->video_w;
      out->height = l->video_h;
      out->total_frames = l->total_frames;
      out->src_fps = l->src_fps;
      out->duration_sec = static_cast<double>(l->total_frames) / l->src_fps;
      out->sampled_indices = indices;
      out->frame_timestamps.clear();
      for (uint32_t idx : indices) {
        out->frame_timestamps.push_back(static_cast<double>(idx) / l->src_fps);
      }
      out->patch_timestamps = compute_patch_timestamps(out->frame_timestamps);
      return {VideoDecodeStatus::Ok, {}};
    };
    cfg.video.decode_video_fn = [l = log](std::span<const uint8_t> bytes,
                                          const VideoDecodeOptions& opts,
                                          const std::function<bool()>& alive,
                                          VideoProbeInfo* probe_out,
                                          const VideoFrameCallback& on_frame) -> VideoDecodeResult {
      ++l->decodes;
      {
        std::lock_guard<std::mutex> lk(l->mu);
        l->last_decode_opts = opts;
      }
      if (alive && !alive()) return {VideoDecodeStatus::Cancelled, "cancelled"};
      if (l->forced_decode_status != VideoDecodeStatus::Ok) {
        return {l->forced_decode_status, l->forced_decode_error};
      }
      const uint8_t seed = bytes.empty() ? 0u : bytes[0];
      const auto indices = sample_video_indices(l->total_frames, l->src_fps, opts.target_fps,
                                                opts.min_frames, opts.max_frames);
      VideoProbeInfo info;
      info.width = l->video_w;
      info.height = l->video_h;
      info.total_frames = l->total_frames;
      info.src_fps = l->src_fps;
      info.duration_sec = static_cast<double>(l->total_frames) / l->src_fps;
      info.sampled_indices = indices;
      for (uint32_t idx : indices) {
        info.frame_timestamps.push_back(static_cast<double>(idx) / l->src_fps);
      }
      info.patch_timestamps = compute_patch_timestamps(info.frame_timestamps);
      if (probe_out) *probe_out = info;

      for (uint32_t i = 0; i < static_cast<uint32_t>(indices.size()); ++i) {
        if (alive && !alive()) return {VideoDecodeStatus::Cancelled, "cancelled"};
        const uint8_t v = static_cast<uint8_t>((seed * 17u + i * 11u) & 0xFFu);
        Image frame = make_solid_frame(l->video_w, l->video_h, v, v, v);
        if (on_frame && !on_frame(i, info.frame_timestamps[i], std::move(frame))) {
          if (alive && !alive()) return {VideoDecodeStatus::Cancelled, "cancelled"};
          return {VideoDecodeStatus::Ok, {}};
        }
      }
      return {VideoDecodeStatus::Ok, {}};
    };
    return cfg;
  }
};

std::vector<uint8_t> fake_mp4(uint8_t seed, size_t len = 128) {
  std::vector<uint8_t> b(len, seed);
  b[0] = seed;
  b[1] = 'M';
  b[2] = 'P';
  b[3] = '4';
  return b;
}

bool wait_for(const std::function<bool()>& f) {
  for (int i = 0; i < 5000 && !f(); ++i) std::this_thread::sleep_for(1ms);
  return f();
}

}  // namespace

ARCJET_TEST(video_service_startup_checks_and_problems) {
  VideoFixture f;

  // 1. Mock decoder + valid weights -> video enabled.
  {
    VisionService s(f.make_config());
    ASSERT_TRUE(s.enabled());
    ASSERT_TRUE(s.video_enabled());
    ASSERT_TRUE(s.video_problem().empty());
    ASSERT_TRUE(s.stats().video_enabled);
  }

  // 2. Disabled by config flag -> pictures stay on, video is off.
  {
    auto cfg = f.make_config();
    cfg.video.enabled = false;
    VisionService s(cfg);
    ASSERT_TRUE(s.enabled());
    ASSERT_TRUE(!s.video_enabled());
    ASSERT_TRUE(!s.video_problem().empty());
    PreparedVideo pv;
    ASSERT_TRUE(s.prepare_video(fake_mp4(1), false, 0.0, nullptr, &pv).code == Code::BadPicture);
  }

  // 3. Missing weights -> both pictures and video off.
  {
    auto cfg = f.make_config();
    cfg.weights_path = "/nonexistent/visual.safetensors";
    VisionService s(cfg);
    ASSERT_TRUE(!s.enabled());
    ASSERT_TRUE(!s.video_enabled());
    ASSERT_TRUE(!s.video_problem().empty());
  }

  // 4. Missing or non-executable decoder_bin without mock decoder seams -> video off.
  {
    auto cfg = f.make_config();
    cfg.video.probe_video_fn = nullptr;
    cfg.video.decode_video_fn = nullptr;
    cfg.video.decoder_bin = "/nonexistent/arcjet-video-decode";
    VisionService s(cfg);
    ASSERT_TRUE(s.enabled());
    ASSERT_TRUE(!s.video_enabled());
    ASSERT_TRUE(s.video_problem().find("arcjet-video-decode") != std::string::npos);
  }
}

ARCJET_TEST(video_service_env_config_parsing_and_validation) {
  auto unset_all = [] {
    for (const char* k : {"ARCJET_VIDEO_ENABLED", "ARCJET_VIDEO_FPS", "ARCJET_VIDEO_MIN_FRAMES",
                          "ARCJET_VIDEO_MAX_FRAMES", "ARCJET_VIDEO_MAX_PIXELS_PER_FRAME",
                          "ARCJET_VIDEO_TOTAL_MAX_PIXELS", "ARCJET_VIDEO_MAX_BYTES",
                          "ARCJET_VIDEO_TIMEOUT_S", "ARCJET_VIDEO_MAX_PER_REQUEST",
                          "ARCJET_VIDEO_DECODER_BIN"}) {
      ::unsetenv(k);
    }
  };
  unset_all();

  ::setenv("ARCJET_VIDEO_ENABLED", "0", 1);
  ::setenv("ARCJET_VIDEO_FPS", "1.5", 1);
  ::setenv("ARCJET_VIDEO_MIN_FRAMES", "2", 1);
  ::setenv("ARCJET_VIDEO_MAX_FRAMES", "32", 1);
  ::setenv("ARCJET_VIDEO_MAX_PIXELS_PER_FRAME", "131072", 1);
  ::setenv("ARCJET_VIDEO_TOTAL_MAX_PIXELS", "4194304", 1);
  ::setenv("ARCJET_VIDEO_MAX_BYTES", "16777216", 1);
  ::setenv("ARCJET_VIDEO_TIMEOUT_S", "25", 1);
  ::setenv("ARCJET_VIDEO_MAX_PER_REQUEST", "4", 1);
  ::setenv("ARCJET_VIDEO_DECODER_BIN", "/custom/arcjet-video-decode", 1);

  auto cfg = arcjet::vision::vision_config_from_env();
  ASSERT_TRUE(!cfg.video.enabled);
  ASSERT_NEAR(cfg.video.fps, 1.5, 1e-9);
  ASSERT_EQ(cfg.video.min_frames, 2u);
  ASSERT_EQ(cfg.video.max_frames, 32u);
  ASSERT_EQ(cfg.video.max_pixels_per_frame, 131072u);
  ASSERT_EQ(cfg.video.total_max_pixels, 4194304u);
  ASSERT_EQ(cfg.video.max_bytes, uint64_t(16777216));
  ASSERT_EQ(cfg.video.timeout_s, 25u);
  ASSERT_EQ(cfg.video.max_per_request, 4u);
  ASSERT_EQ(cfg.video.decoder_bin, std::string("/custom/arcjet-video-decode"));

  // Out-of-range values fall back to defaults.
  ::setenv("ARCJET_VIDEO_ENABLED", "maybe", 1);
  ::setenv("ARCJET_VIDEO_FPS", "99.0", 1);
  ::setenv("ARCJET_VIDEO_MAX_FRAMES", "999", 1);
  ::setenv("ARCJET_VIDEO_TIMEOUT_S", "1", 1);
  ::setenv("ARCJET_VIDEO_MAX_PER_REQUEST", "0", 1);
  cfg = arcjet::vision::vision_config_from_env();
  ASSERT_TRUE(cfg.video.enabled);
  ASSERT_NEAR(cfg.video.fps, 2.0, 1e-9);
  ASSERT_EQ(cfg.video.max_frames, 64u);
  ASSERT_EQ(cfg.video.timeout_s, 15u);
  ASSERT_EQ(cfg.video.max_per_request, 2u);

  unset_all();
}

ARCJET_TEST(video_service_prepare_caches_probes_errors_and_low_detail_caps) {
  VideoFixture f;
  f.log->total_frames = 1800u;  // 60s @ 30fps -> 64 frames normal, 16 frames low detail
  f.log->video_w = 1920u;
  f.log->video_h = 1080u;
  VisionService s(f.make_config());

  const auto clip = fake_mp4(11);
  PreparedVideo normal, normal_again, low;
  ASSERT_TRUE(s.prepare_video(clip, /*low_detail=*/false, /*requested_fps=*/0.0, nullptr, &normal).ok());
  ASSERT_EQ(f.log->probes.load(), 1);
  ASSERT_EQ(f.log->opens.load(), 0);
  ASSERT_EQ(normal.sampled_frames, 64u);
  ASSERT_EQ(normal.grid.grid_t, 32u);
  ASSERT_EQ(normal.timestamps.size(), size_t(32));
  ASSERT_EQ(normal.patch_digests.size(), size_t(32));
  ASSERT_TRUE(normal.patch_digests[0] != normal.patch_digests[1]);

  // Second call hits prepare cache (0 additional probes).
  ASSERT_TRUE(s.prepare_video(clip, false, 0.0, nullptr, &normal_again).ok());
  ASSERT_EQ(f.log->probes.load(), 1);
  ASSERT_EQ(normal_again.grid.grid_t, normal.grid.grid_t);
  ASSERT_EQ(normal_again.grid.grid_h, normal.grid.grid_h);
  ASSERT_EQ(normal_again.grid.grid_w, normal.grid.grid_w);

  // detail: "low" caps at <= 16 frames and <= 4,194,304 total pixels.
  ASSERT_TRUE(s.prepare_video(clip, /*low_detail=*/true, 0.0, nullptr, &low).ok());
  ASSERT_EQ(f.log->probes.load(), 2);
  ASSERT_TRUE(low.sampled_frames <= 16u);
  ASSERT_TRUE(low.grid.grid_t <= 8u);
  ASSERT_EQ(low.effective_max_frames, 16u);
  ASSERT_TRUE(low.effective_total_max_pixels <= 4194304u);
  ASSERT_TRUE(low.key != normal.key);

  // Bad video error is cached and increments video_decode_failures.
  f.log->forced_probe_status = VideoDecodeStatus::BadVideo;
  f.log->forced_probe_error = "unsupported codec";
  const auto bad = fake_mp4(99);
  PreparedVideo bad_pv;
  const auto st1 = s.prepare_video(bad, false, 0.0, nullptr, &bad_pv);
  ASSERT_TRUE(st1.code == Code::BadPicture);
  ASSERT_TRUE(st1.message.find("unsupported codec") != std::string::npos);
  ASSERT_EQ(f.log->probes.load(), 3);
  ASSERT_EQ(s.stats().video_decode_failures, uint64_t(1));
  const auto st2 = s.prepare_video(bad, false, 0.0, nullptr, &bad_pv);
  ASSERT_TRUE(st2.code == Code::BadPicture);
  ASSERT_EQ(f.log->probes.load(), 3);  // cached error!

  // Timeout increments video_timeouts and returns BadPicture (non-fatal note).
  f.log->forced_probe_status = VideoDecodeStatus::Timeout;
  f.log->forced_probe_error = "timed out after 15s";
  const auto slow = fake_mp4(77);
  const auto st_to = s.prepare_video(slow, false, 0.0, nullptr, &bad_pv);
  ASSERT_TRUE(st_to.code == Code::BadPicture);
  ASSERT_EQ(s.stats().video_timeouts, uint64_t(1));
}

ARCJET_TEST(video_service_encode_streams_batches_under_4096_and_hits_lru_cache) {
  VideoFixture f;
  // 10s @ 30fps at 2 fps -> 20 sampled frames -> grid_t = 10.
  // 1920x1080 with max_pixels_per_frame = 262144 -> 672x384 -> grid_h=24, grid_w=42 -> 1,008 patches/t.
  // video_batch_frames(24, 42, 10) = floor(4096 / 1008) = 4 -> batches of [4, 4, 2]!
  f.log->total_frames = 300u;
  f.log->video_w = 1920u;
  f.log->video_h = 1080u;
  VisionService s(f.make_config());

  const auto clip = fake_mp4(5);
  PreparedVideo pv;
  ASSERT_TRUE(s.prepare_video(clip, false, 0.0, nullptr, &pv).ok());
  ASSERT_EQ(pv.grid.grid_t, 10u);
  const uint32_t expected_bt = GpuPipeline::video_batch_frames(pv.grid.grid_h, pv.grid.grid_w, pv.grid.grid_t);
  ASSERT_TRUE(expected_bt < pv.grid.grid_t);  // guarantees multiple sub-batches!

  std::vector<VisionService::Rows> rows1, rows2;
  std::vector<Digest128> keys1, keys2;
  ASSERT_TRUE(s.encode_video(clip, pv, {}, &rows1, &keys1).ok());
  ASSERT_EQ(rows1.size(), size_t(pv.grid.grid_t));
  ASSERT_EQ(keys1.size(), size_t(pv.grid.grid_t));
  ASSERT_EQ(f.log->decodes.load(), 1);
  ASSERT_TRUE(f.log->encodes.load() >= 2);

  // Verify every single Encoder::encode call respected <= 4,096 patches and summed to grid_t.
  uint32_t total_t = 0;
  for (const auto& call : f.log->calls) {
    ASSERT_TRUE(static_cast<uint64_t>(call.grid_t) * call.grid_h * call.grid_w <=
                GpuPipeline::kMaxVideoBatchTokens);
    ASSERT_EQ(call.grid_h, pv.grid.grid_h);
    ASSERT_EQ(call.grid_w, pv.grid.grid_w);
    total_t += call.grid_t;
  }
  ASSERT_EQ(total_t, pv.grid.grid_t);

  // Verify each patch has exact size, distinct values across temporal patches, and exact span digest.
  for (uint32_t p = 0; p < pv.grid.grid_t; ++p) {
    ASSERT_TRUE(rows1[p] != nullptr);
    ASSERT_EQ(rows1[p]->size(), static_cast<size_t>(pv.patch_tokens()) * kHiddenSize);
    const Digest128 expected_key = compute_span_digest(
        rows1[p]->data(), rows1[p]->size() * sizeof(float), 1u, pv.grid.grid_h, pv.grid.grid_w);
    ASSERT_TRUE(keys1[p] == expected_key);
  }
  ASSERT_TRUE((*rows1[0])[0] != (*rows1[1])[0]);
  ASSERT_TRUE(keys1[0] != keys1[1]);

  // Second encode hits LRU cache: 0 additional decodes, 0 additional encodes, same shared_ptrs!
  const int enc_before = f.log->encodes.load();
  ASSERT_TRUE(s.encode_video(clip, pv, {}, &rows2, &keys2).ok());
  ASSERT_EQ(f.log->decodes.load(), 1);
  ASSERT_EQ(f.log->encodes.load(), enc_before);
  ASSERT_EQ(rows2.size(), rows1.size());
  for (size_t i = 0; i < rows1.size(); ++i) {
    ASSERT_TRUE(rows2[i] == rows1[i]);
    ASSERT_TRUE(keys2[i] == keys1[i]);
  }
  const auto st = s.stats();
  ASSERT_EQ(st.video_encodes, uint64_t(1));
  ASSERT_EQ(st.cache_hits, uint64_t(1));
  ASSERT_EQ(st.kept_bytes, static_cast<uint64_t>(pv.tokens()) * kHiddenSize * sizeof(float));
}

ARCJET_TEST(video_service_frame_list_odd_count_prepare_and_encode) {
  VideoFixture f;
  VisionService s(f.make_config());
  // 5 BMP frames (odd count -> grid_t = 3, last frame repeated).
  std::vector<std::vector<uint8_t>> frames;
  for (uint8_t i = 0; i < 5; ++i) frames.push_back(make_bmp(128, 96, static_cast<uint8_t>(20 + i * 40)));

  PreparedVideo pv;
  ASSERT_TRUE(s.prepare_video_frames(frames, false, 2.0, nullptr, &pv).ok());
  ASSERT_EQ(pv.sampled_frames, 5u);
  ASSERT_EQ(pv.grid.grid_t, 3u);
  ASSERT_EQ(pv.timestamps.size(), size_t(3));
  // Frame timestamps at 2.0 fps: 0.0, 0.5, 1.0, 1.5, 2.0 -> pairs: (0,0.5)=0.25, (1,1.5)=1.25, (2,2)=2.0.
  ASSERT_NEAR(pv.timestamps[0], 0.25, 1e-6);
  ASSERT_NEAR(pv.timestamps[1], 1.25, 1e-6);
  ASSERT_NEAR(pv.timestamps[2], 2.0, 1e-6);
  ASSERT_EQ(f.log->opens.load(), 0);

  std::vector<VisionService::Rows> rows;
  std::vector<Digest128> keys;
  ASSERT_TRUE(s.encode_video_frames(frames, pv, {}, &rows, &keys).ok());
  ASSERT_EQ(rows.size(), size_t(3));
  ASSERT_EQ(keys.size(), size_t(3));
  ASSERT_TRUE(keys[0] != keys[1]);
  ASSERT_TRUE(keys[1] != keys[2]);

  // Cache hit on second call.
  const int enc_before = f.log->encodes.load();
  std::vector<VisionService::Rows> rows2;
  std::vector<Digest128> keys2;
  ASSERT_TRUE(s.encode_video_frames(frames, pv, {}, &rows2, &keys2).ok());
  ASSERT_EQ(f.log->encodes.load(), enc_before);
  ASSERT_TRUE(rows2[0] == rows[0]);
}

ARCJET_TEST(video_service_memory_refusal_and_mid_encode_cancel) {
  VideoFixture f;
  f.log->total_frames = 300u;
  f.log->video_w = 1920u;
  f.log->video_h = 1080u;
  VisionService s(f.make_config());

  const auto clip = fake_mp4(33);
  PreparedVideo pv;
  ASSERT_TRUE(s.prepare_video(clip, false, 0.0, nullptr, &pv).ok());

  // Verify check_video_memory uses batched device_bytes_for_grid (<= 4,096 patches), NOT unbatched!
  // For a 60s 1080p clip (64 frames -> grid_t=32, 20x36=720 patches/t -> 23,040 unbatched patches),
  // unbatched device_bytes(23040) would demand > 1 GiB of activations alone, whereas batched
  // device_bytes_for_grid(32, 20, 36) caps activations at ~154 MiB.
  f.log->total_frames = 1800u;
  PreparedVideo pv60;
  *f.free_bytes = 64 * kGiB;
  ASSERT_TRUE(s.prepare_video(fake_mp4(44), false, 0.0, nullptr, &pv60).ok());
  ASSERT_EQ(pv60.grid.grid_t, 32u);
  const uint64_t batched_acts =
      GpuPipeline::device_bytes_for_grid(pv60.grid.grid_t, pv60.grid.grid_h, pv60.grid.grid_w) -
      GpuPipeline::device_bytes(0u);
  const uint64_t unbatched_acts =
      GpuPipeline::device_bytes(pv60.patches()) - GpuPipeline::device_bytes(0u);
  ASSERT_TRUE(batched_acts < (200ull << 20));
  ASSERT_TRUE(unbatched_acts > (900ull << 20));
  // Set free memory to 6 GiB floor + open margin (192 MiB) + decode + batched_acts + output rows + 16 MiB slack:
  // comfortably below unbatched_acts, yet check_video_memory MUST accept it!
  const uint64_t tight_ok = 6 * kGiB + (192ull << 20) + pv60.decode_bytes + batched_acts +
                            static_cast<uint64_t>(pv60.tokens()) * kHiddenSize * sizeof(float) +
                            (16ull << 20);
  ASSERT_TRUE(tight_ok < 6 * kGiB + unbatched_acts);
  *f.free_bytes = tight_ok;
  ASSERT_TRUE(s.check_video_memory({}, std::span<const PreparedVideo>(&pv60, 1)).ok());
  f.log->total_frames = 300u;  // restore mock clip length matching `pv`

  // Short of memory -> check_video_memory and encode_video refuse with NoMemory without opening encoder.
  *f.free_bytes = 6 * kGiB;
  ASSERT_TRUE(s.check_video_memory({}, std::span<const PreparedVideo>(&pv, 1)).code == Code::NoMemory);
  std::vector<VisionService::Rows> rows;
  std::vector<Digest128> keys;
  ASSERT_TRUE(s.encode_video(clip, pv, {}, &rows, &keys).code == Code::NoMemory);
  ASSERT_EQ(f.log->opens.load(), 0);
  ASSERT_TRUE(s.stats().refusals >= 2u);

  // Restore plenty of memory and cancel mid-encode -> turns.end() called, encoder stays open!
  *f.free_bytes = 64 * kGiB;
  f.log->hold = true;
  std::atomic<bool> alive{true};
  std::atomic<int> begins{0}, ends{0};
  EncodeTurns turns;
  turns.alive = [&] { return alive.load(); };
  turns.begin = [&] {
    ++begins;
    return true;
  };
  turns.yield = [&] { return alive.load(); };
  turns.end = [&] { ++ends; };

  VisionStatus st;
  std::thread t([&] { st = s.encode_video(clip, pv, turns, &rows, &keys); });
  ASSERT_TRUE(wait_for([&] { return f.log->running.load() == 1; }));
  alive = false;
  t.join();
  ASSERT_TRUE(st.code == Code::Cancelled);
  ASSERT_EQ(begins.load(), ends.load());
  ASSERT_TRUE(begins.load() >= 1);
  ASSERT_EQ(f.log->closes.load(), 0);  // cancel never discards the encoder

  // Subsequent normal encode succeeds and reuses the open encoder.
  f.log->hold = false;
  ASSERT_TRUE(s.encode_video(clip, pv, {}, &rows, &keys).ok());
  ASSERT_EQ(f.log->opens.load(), 1);
  ASSERT_EQ(rows.size(), size_t(pv.grid.grid_t));
}

ARCJET_TEST(v30_slice2_gpu_error_vs_oom_classification_and_video_failure_accounting) {
  // 1. Only ErrorCode::OUT_OF_MEMORY classifies as OOM; GPU_ERROR must NEVER be misclassified.
  ASSERT_TRUE(arcjet::vision::classify_vision_alloc_oom(arcjet::ErrorCode::OUT_OF_MEMORY));
  ASSERT_TRUE(!arcjet::vision::classify_vision_alloc_oom(arcjet::ErrorCode::GPU_ERROR));
  ASSERT_TRUE(!arcjet::vision::classify_vision_alloc_oom(arcjet::ErrorCode::INVALID_ARGUMENT));
  ASSERT_TRUE(!arcjet::vision::classify_vision_alloc_oom(arcjet::ErrorCode::UNSUPPORTED));

  // 2. GPU_ERROR during open_encoder -> Code::Failed + stats.failures==1, stats.refusals==0.
  {
    VideoFixture f;
    auto cfg = f.make_config();
    cfg.open_encoder = [](const std::string&, std::string* err)
        -> std::unique_ptr<arcjet::vision::Encoder> {
      if (err) {
        *err = "GPU unavailable: alloc_device_arena(3538944): "
               "zeFenceHostSynchronize(prefault) failed with ze_result_t=0x70000001";
      }
      return nullptr;
    };
    VisionService s(cfg);
    const auto clip = fake_mp4(101);
    PreparedVideo pv;
    ASSERT_TRUE(s.prepare_video(clip, false, 0.0, nullptr, &pv).ok());
    std::vector<VisionService::Rows> rows;
    std::vector<Digest128> keys;
    const auto st = s.encode_video(clip, pv, {}, &rows, &keys);
    ASSERT_TRUE(st.code == Code::Failed);
    ASSERT_TRUE(st.message.find("0x70000001") != std::string::npos);
    ASSERT_EQ(s.stats().failures, uint64_t(1));
    ASSERT_EQ(s.stats().refusals, uint64_t(0));
  }

  // 3. True OOM (std::bad_alloc from open_encoder) -> Code::NoMemory + stats.refusals==1, failures==0.
  {
    VideoFixture f;
    auto cfg = f.make_config();
    cfg.open_encoder = [](const std::string&, std::string*)
        -> std::unique_ptr<arcjet::vision::Encoder> {
      throw std::bad_alloc();
    };
    VisionService s(cfg);
    const auto clip = fake_mp4(102);
    PreparedVideo pv;
    ASSERT_TRUE(s.prepare_video(clip, false, 0.0, nullptr, &pv).ok());
    std::vector<VisionService::Rows> rows;
    std::vector<Digest128> keys;
    const auto st = s.encode_video(clip, pv, {}, &rows, &keys);
    ASSERT_TRUE(st.code == Code::NoMemory);
    ASSERT_EQ(s.stats().refusals, uint64_t(1));
    ASSERT_EQ(s.stats().failures, uint64_t(0));
  }

  // 4. Internal Code::Failed inside encode_video (patch count mismatch) MUST increment stats.failures.
  {
    VideoFixture f;
    auto cfg = f.make_config();
    cfg.video.decode_video_fn = [](std::span<const uint8_t>, const VideoDecodeOptions&,
                                   const std::function<bool()>&, VideoProbeInfo*,
                                   const VideoFrameCallback&) -> VideoDecodeResult {
      // Emit 0 frames while claiming Ok -> triggers temporal patch count mismatch Code::Failed.
      return {VideoDecodeStatus::Ok, {}};
    };
    VisionService s(cfg);
    const auto clip = fake_mp4(103);
    PreparedVideo pv;
    ASSERT_TRUE(s.prepare_video(clip, false, 0.0, nullptr, &pv).ok());
    std::vector<VisionService::Rows> rows;
    std::vector<Digest128> keys;
    const auto st = s.encode_video(clip, pv, {}, &rows, &keys);
    ASSERT_TRUE(st.code == Code::Failed);
    ASSERT_EQ(s.stats().failures, uint64_t(1));
    ASSERT_EQ(s.stats().refusals, uint64_t(0));
  }
}

ARCJET_TEST(v30_slice3a_video_open_holds_turn_and_releases_before_cpu_decode) {
  VideoFixture f;
  std::atomic<bool> turn_held{false};
  std::atomic<bool> held_during_open{false};
  std::atomic<bool> held_during_decode{false};
  auto cfg = f.make_config();
  auto base_open = cfg.open_encoder;
  auto base_decode = cfg.video.decode_video_fn;
  cfg.open_encoder = [&](const std::string& path, std::string* err) {
    held_during_open.store(turn_held.load());
    return base_open(path, err);
  };
  cfg.video.decode_video_fn = [&](std::span<const uint8_t> b, const VideoDecodeOptions& o,
                                  const std::function<bool()>& a, VideoProbeInfo* p,
                                  const VideoFrameCallback& cb) {
    held_during_decode.store(turn_held.load());
    return base_decode(b, o, a, p, cb);
  };
  VisionService s(cfg);
  const auto clip = fake_mp4(104);
  PreparedVideo pv;
  ASSERT_TRUE(s.prepare_video(clip, false, 0.0, nullptr, &pv).ok());

  EncodeTurns turns;
  turns.begin = [&] {
    turn_held.store(true);
    return true;
  };
  turns.end = [&] { turn_held.store(false); };

  std::vector<VisionService::Rows> rows;
  std::vector<Digest128> keys;
  ASSERT_TRUE(s.encode_video(clip, pv, turns, &rows, &keys).ok());
  ASSERT_TRUE(held_during_open.load());
  ASSERT_TRUE(!held_during_decode.load());
  ASSERT_TRUE(!turn_held.load());
}

ARCJET_TEST(v30_fix_video_close_encoder_never_runs_unlocked_and_long_clip_fps_no_skew) {
  // 1. CRIT #55/#59: GPU encoder teardown after video encode failure or std::bad_alloc MUST hold
  //    EncodeTurns (never run unlocked after turn.end()).
  struct TurnCheckingVideoEncoder final : arcjet::vision::Encoder {
    bool throw_oom = false;
    std::atomic<bool>* turn_held = nullptr;
    std::atomic<int>* dtor_calls = nullptr;
    std::atomic<int>* dtor_unlocked = nullptr;

    ~TurnCheckingVideoEncoder() override {
      ++(*dtor_calls);
      if (!turn_held->load()) ++(*dtor_unlocked);
    }
    bool encode(const float*, uint32_t, uint32_t, uint32_t, float*, std::string* err,
                const std::function<bool()>&) override {
      if (throw_oom) throw std::bad_alloc();
      if (err) *err = "simulated video GPU error";
      return false;
    }
    const char* backend() const override { return "gpu"; }
  };

  for (bool throw_oom : {false, true}) {
    VideoFixture f;
    std::atomic<bool> turn_held{false};
    std::atomic<int> dtor_calls{0}, dtor_unlocked{0}, begins{0}, ends{0};
    auto cfg = f.make_config();
    cfg.open_encoder = [&](const std::string&, std::string*)
        -> std::unique_ptr<arcjet::vision::Encoder> {
      auto e = std::make_unique<TurnCheckingVideoEncoder>();
      e->throw_oom = throw_oom;
      e->turn_held = &turn_held;
      e->dtor_calls = &dtor_calls;
      e->dtor_unlocked = &dtor_unlocked;
      return e;
    };
    VisionService s(cfg);
    const auto clip = fake_mp4(throw_oom ? 151 : 150);
    PreparedVideo pv;
    ASSERT_TRUE(s.prepare_video(clip, false, 0.0, nullptr, &pv).ok());
    EncodeTurns turns;
    turns.begin = [&] {
      ++begins;
      turn_held.store(true);
      return true;
    };
    turns.end = [&] {
      ++ends;
      turn_held.store(false);
    };
    std::vector<VisionService::Rows> rows;
    std::vector<Digest128> keys;
    const auto st = s.encode_video(clip, pv, turns, &rows, &keys);
    ASSERT_TRUE(throw_oom ? st.code == Code::NoMemory : st.code == Code::Failed);
    ASSERT_EQ(dtor_calls.load(), 1);
    ASSERT_EQ(dtor_unlocked.load(), 0);  // MUST NEVER destroy GPU encoder unlocked!
    ASSERT_TRUE(!turn_held.load());
    ASSERT_EQ(begins.load(), ends.load());
  }

  // 2. MIN #59: Pre-extracted frame list for a 5-min (300 s) clip with 24 frames (0.08 fps) MUST
  //    preserve exact 12.5 s frame spacing instead of clamping up to 0.1 fps.
  {
    VideoFixture f;
    VisionService s(f.make_config());
    std::vector<std::vector<uint8_t>> frames;
    frames.reserve(24u);
    for (uint32_t i = 0; i < 24u; ++i) frames.push_back(make_bmp(64, 64, static_cast<uint8_t>(i)));
    PreparedVideo pv;
    ASSERT_TRUE(s.prepare_video_frames(frames, /*low_detail=*/false, /*requested_fps=*/0.08,
                                       nullptr, &pv).ok());
    ASSERT_EQ(pv.sampled_frames, 24u);
    ASSERT_EQ(pv.timestamps.size(), size_t(12));
    // First pair (t=0.0, t=12.5) -> midpoint 6.25 s; last pair (t=275.0, t=287.5) -> midpoint 281.25 s.
    ASSERT_NEAR(pv.timestamps.front(), 6.25, 1e-4);
    ASSERT_NEAR(pv.timestamps.back(), 281.25, 1e-4);
  }

  // 3. Video failure outside GPU turn when turns.begin() returns false (client gone): MUST defer
  //    close to tidy(true) rather than destroying GPU encoder unlocked!
  {
    VideoFixture f;
    std::atomic<bool> turn_held{false};
    std::atomic<int> dtor_calls{0}, dtor_unlocked{0};
    bool allow_turn = true;
    int decode_call = 0;
    auto cfg = f.make_config();
    auto base_decode = cfg.video.decode_video_fn;
    cfg.open_encoder = [&](const std::string&, std::string*)
        -> std::unique_ptr<arcjet::vision::Encoder> {
      struct OkThenWatch final : arcjet::vision::Encoder {
        std::atomic<bool>* turn_held = nullptr;
        std::atomic<int>* dtor_calls = nullptr;
        std::atomic<int>* dtor_unlocked = nullptr;
        ~OkThenWatch() override {
          ++(*dtor_calls);
          if (!turn_held->load()) ++(*dtor_unlocked);
        }
        bool encode(const float*, uint32_t gt, uint32_t gh, uint32_t gw, float* out, std::string*,
                    const std::function<bool()>&) override {
          const size_t n = (size_t(gt) * gh * gw / 4u) * arcjet::vision::kHiddenSize;
          std::fill(out, out + n, 0.5f);
          return true;
        }
        const char* backend() const override { return "gpu"; }
      };
      auto e = std::make_unique<OkThenWatch>();
      e->turn_held = &turn_held;
      e->dtor_calls = &dtor_calls;
      e->dtor_unlocked = &dtor_unlocked;
      return e;
    };
    cfg.video.decode_video_fn = [&](std::span<const uint8_t> b, const VideoDecodeOptions& o,
                                    const std::function<bool()>& a, VideoProbeInfo* p,
                                    const VideoFrameCallback& cb) -> VideoDecodeResult {
      if (++decode_call == 2) {
        allow_turn = false;  // client gone before patch count mismatch returns Code::Failed
        return {VideoDecodeStatus::Ok, {}};  // emits 0 frames -> temporal patch count mismatch
      }
      return base_decode(b, o, a, p, cb);
    };
    VisionService s(cfg);
    EncodeTurns turns;
    turns.begin = [&] {
      if (!allow_turn) return false;
      turn_held.store(true);
      return true;
    };
    turns.end = [&] { turn_held.store(false); };

    const auto clip1 = fake_mp4(152);
    PreparedVideo pv1;
    ASSERT_TRUE(s.prepare_video(clip1, false, 0.0, nullptr, &pv1).ok());
    std::vector<VisionService::Rows> rows;
    std::vector<Digest128> keys;
    ASSERT_TRUE(s.encode_video(clip1, pv1, turns, &rows, &keys).ok());
    ASSERT_TRUE(s.stats().open);

    const auto clip2 = fake_mp4(153);
    PreparedVideo pv2;
    ASSERT_TRUE(s.prepare_video(clip2, false, 0.0, nullptr, &pv2).ok());
    const auto st = s.encode_video(clip2, pv2, turns, &rows, &keys);
    ASSERT_TRUE(st.code == Code::Failed);
    ASSERT_EQ(dtor_calls.load(), 0);       // MUST NOT destroy unlocked!
    ASSERT_EQ(dtor_unlocked.load(), 0);
    ASSERT_TRUE(s.encoder_close_due());
    turn_held.store(true);
    s.tidy(/*allow_close_encoder=*/true);
    turn_held.store(false);
    ASSERT_EQ(dtor_calls.load(), 1);
    ASSERT_EQ(dtor_unlocked.load(), 0);
    ASSERT_TRUE(!s.stats().open);
  }
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
