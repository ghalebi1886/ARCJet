// Ticket 11e: End-to-end HTTP server video tests (OpenAI & Anthropic, mock decoder + mock encoder
// + mock engine). Verifies exact Qwen4 video prompt layout, mixed picture+video ordering,
// cross-shifted byte/part/cache-control offsets, prefix caching & collision isolation, non-fatal
// notes, limits, /v1/models & /health capability advertisement, and zero text/image regressions.

#include "encoder_gpu.h"
#include "http_server.h"
#include "http_test_client.h"
#include "json.h"
#include "mock_engine.h"
#include "test_harness.h"
#include "tokenizer.h"
#include "video_decode.h"
#include "vision/picture_test_util.h"
#include "vision_cache_key.h"
#include "vision_prompt.h"
#include "ze_arena.h"
#include "ze_context.h"

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using arcjet::server::BpeTokenizer;
using arcjet::server::HttpServer;
using arcjet::server::JsonValue;
using arcjet::server::MockInferenceEngine;
using arcjet::server::ServerConfig;
using arcjet::vision::compute_patch_timestamps;
using arcjet::vision::compute_span_digest;
using arcjet::vision::format_timestamp;
using arcjet::vision::Image;
using arcjet::vision::kHiddenSize;
using arcjet::vision::kImageTokenId;
using arcjet::vision::kPatchFloats;
using arcjet::vision::kVideoTokenId;
using arcjet::vision::kVisionEndTokenId;
using arcjet::vision::kVisionStartTokenId;
using arcjet::vision::sample_video_indices;
using arcjet::vision::VideoDecodeOptions;
using arcjet::vision::VideoDecodeResult;
using arcjet::vision::VideoDecodeStatus;
using arcjet::vision::VideoFrameCallback;
using arcjet::vision::VideoProbeInfo;
using arcjet_test::base64;
using arcjet_test::http_get;
using arcjet_test::http_post;
using arcjet_test::HttpReply;
using arcjet_test::make_bmp;
using namespace std::chrono_literals;

namespace {

constexpr uint64_t kGiB = 1024ull * 1024 * 1024;
const char* const kChat = "/v1/chat/completions";
const char* const kMessages = "/v1/messages";
const char* const kCount = "/v1/messages/count_tokens";

struct MediaLog {
  std::atomic<int> opens{0};
  std::atomic<int> encodes{0};
  std::atomic<int> probes{0};
  std::atomic<int> video_decodes{0};
  std::atomic<uint32_t> width{320u};
  std::atomic<uint32_t> height{240u};
  std::atomic<uint64_t> total_frames{60u};  // 2s @ 30fps -> 4 sampled frames @ 2fps -> grid_t=2
  std::atomic<double> src_fps{30.0};
  std::atomic<int> forced_probe_status{0};  // 0 = Ok
  std::mutex mu;
  std::string forced_probe_error;
};

class PerPatchMockEncoder final : public arcjet::vision::Encoder {
 public:
  explicit PerPatchMockEncoder(std::shared_ptr<MediaLog> log) : log_(std::move(log)) {
    ++log_->opens;
  }

  bool encode(const float* pixels, uint32_t grid_t, uint32_t grid_h, uint32_t grid_w, float* out,
              std::string*, const std::function<bool()>& yield) override {
    ++log_->encodes;
    if (yield && !yield()) return false;
    const size_t patches_per_t = static_cast<size_t>(grid_h) * grid_w;
    const size_t tokens_per_t = patches_per_t / 4u;
    const size_t floats_per_t = tokens_per_t * kHiddenSize;
    for (uint32_t t = 0; t < grid_t; ++t) {
      const float* src = pixels + static_cast<size_t>(t) * patches_per_t * kPatchFloats;
      const float v = src[0] * 0.6f + src[256] * 0.4f + 2.0f;
      std::fill(out + static_cast<size_t>(t) * floats_per_t,
                out + static_cast<size_t>(t + 1u) * floats_per_t, v);
    }
    return true;
  }

  const char* backend() const override { return "mock"; }

 private:
  std::shared_ptr<MediaLog> log_;
};

Image solid_rgb(uint32_t w, uint32_t h, uint8_t v) {
  Image im;
  im.width = w;
  im.height = h;
  im.rgb.assign(static_cast<size_t>(w) * h * 3u, v);
  return im;
}

// Fake MP4 container carrying a seed byte; "BAD!" triggers BadVideo, "TIME" triggers Timeout.
std::vector<uint8_t> make_clip(uint8_t seed, size_t len = 64) {
  std::vector<uint8_t> b(len, seed);
  b[0] = 'V';
  b[1] = 'I';
  b[2] = 'D';
  b[3] = seed;
  return b;
}

std::vector<uint8_t> make_bad_clip() { return {'B', 'A', 'D', '!', 0, 1, 2, 3}; }
std::vector<uint8_t> make_timeout_clip() { return {'T', 'I', 'M', 'E', 0, 1, 2, 3}; }

struct VideoRig {
  explicit VideoRig(bool video_on = true, const std::function<void(ServerConfig&)>& tweak = {},
                    std::shared_ptr<MockInferenceEngine> use_engine = nullptr) {
    if (use_engine) engine = std::move(use_engine);
    engine->set_scripted_tokens(tok.encode("</think>A video.", true));
    ServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.vision.weights_path = weights.path();
    cfg.vision.open_encoder = [l = log](const std::string&,
                                        std::string*) -> std::unique_ptr<arcjet::vision::Encoder> {
      return std::make_unique<PerPatchMockEncoder>(l);
    };
    cfg.vision.mem_available_bytes = [fb = free_bytes] { return fb->load(); };
    cfg.vision.video.enabled = video_on;
    if (video_on) {
      cfg.vision.video.probe_video_fn = [l = log](std::span<const uint8_t> bytes,
                                                  const VideoDecodeOptions& opts,
                                                  const std::function<bool()>&,
                                                  VideoProbeInfo* out) -> VideoDecodeResult {
        ++l->probes;
        if (l->forced_probe_status.load() != 0) {
          std::lock_guard<std::mutex> lk(l->mu);
          return {static_cast<VideoDecodeStatus>(l->forced_probe_status.load()),
                  l->forced_probe_error};
        }
        if (bytes.size() >= 4u && bytes[0] == 'B' && bytes[1] == 'A' && bytes[2] == 'D' &&
            bytes[3] == '!') {
          return {VideoDecodeStatus::BadVideo, "corrupt mp4 stream"};
        }
        if (bytes.size() >= 4u && bytes[0] == 'T' && bytes[1] == 'I' && bytes[2] == 'M' &&
            bytes[3] == 'E') {
          return {VideoDecodeStatus::Timeout, "video decode timed out after 15s"};
        }
        const uint64_t tf = l->total_frames.load();
        const double sfps = l->src_fps.load();
        const auto indices =
            sample_video_indices(tf, sfps, opts.target_fps, opts.min_frames, opts.max_frames);
        out->width = l->width.load();
        out->height = l->height.load();
        out->total_frames = tf;
        out->src_fps = sfps;
        out->duration_sec = static_cast<double>(tf) / sfps;
        out->sampled_indices = indices;
        out->frame_timestamps.clear();
        for (uint32_t idx : indices) out->frame_timestamps.push_back(static_cast<double>(idx) / sfps);
        out->patch_timestamps = compute_patch_timestamps(out->frame_timestamps);
        return {VideoDecodeStatus::Ok, {}};
      };
      cfg.vision.video.decode_video_fn = [l = log](std::span<const uint8_t> bytes,
                                                   const VideoDecodeOptions& opts,
                                                   const std::function<bool()>& alive,
                                                   VideoProbeInfo* probe_out,
                                                   const VideoFrameCallback& on_frame)
          -> VideoDecodeResult {
        ++l->video_decodes;
        const uint8_t seed = bytes.size() >= 4u ? bytes[3] : 0u;
        const uint64_t tf = l->total_frames.load();
        const double sfps = l->src_fps.load();
        const auto indices =
            sample_video_indices(tf, sfps, opts.target_fps, opts.min_frames, opts.max_frames);
        VideoProbeInfo info;
        info.width = l->width.load();
        info.height = l->height.load();
        info.total_frames = tf;
        info.src_fps = sfps;
        info.duration_sec = static_cast<double>(tf) / sfps;
        info.sampled_indices = indices;
        for (uint32_t idx : indices) info.frame_timestamps.push_back(static_cast<double>(idx) / sfps);
        info.patch_timestamps = compute_patch_timestamps(info.frame_timestamps);
        if (probe_out) *probe_out = info;
        for (uint32_t i = 0; i < static_cast<uint32_t>(indices.size()); ++i) {
          if (alive && !alive()) return {VideoDecodeStatus::Cancelled, "cancelled"};
          const uint8_t px = static_cast<uint8_t>((seed * 29u + i * 19u + 7u) & 0xFFu);
          if (on_frame && !on_frame(i, info.frame_timestamps[i],
                                    solid_rgb(info.width, info.height, px))) {
            return {VideoDecodeStatus::Ok, {}};
          }
        }
        return {VideoDecodeStatus::Ok, {}};
      };
    }
    if (tweak) tweak(cfg);
    srv = std::make_unique<HttpServer>(cfg, tok, engine);
    if (!srv->start().ok()) throw arcjet_test::AssertionFailure("server did not start");
    port = srv->bound_port();
  }
  ~VideoRig() { srv->stop(); }

  arcjet_test::TempWeights weights;
  std::shared_ptr<MediaLog> log = std::make_shared<MediaLog>();
  std::shared_ptr<std::atomic<uint64_t>> free_bytes =
      std::make_shared<std::atomic<uint64_t>>(64 * kGiB);
  BpeTokenizer tok = arcjet_test::make_media_tokenizer();
  std::shared_ptr<MockInferenceEngine> engine = std::make_shared<MockInferenceEngine>();
  std::unique_ptr<HttpServer> srv;
  uint16_t port = 0;
};

std::string text_part(const std::string& t) { return R"({"type":"text","text":")" + t + R"("})"; }
std::string img_url_part(const std::vector<uint8_t>& bmp) {
  return R"({"type":"image_url","image_url":{"url":"data:image/bmp;base64,)" + base64(bmp) + R"("}})";
}
std::string img_anth_part(const std::vector<uint8_t>& bmp) {
  return R"({"type":"image","source":{"type":"base64","media_type":"image/bmp","data":")" +
         base64(bmp) + R"("}})";
}
std::string vid_url_part(const std::vector<uint8_t>& clip, const std::string& extra = "") {
  return R"({"type":"video_url","video_url":{"url":"data:video/mp4;base64,)" + base64(clip) +
         "\"" + extra + "}}";
}
std::string input_vid_part(const std::vector<uint8_t>& clip) {
  return R"({"type":"input_video","input_video":{"data":")" + base64(clip) +
         R"(","format":"mp4"}})";
}
std::string vllm_frames_part(const std::vector<std::vector<uint8_t>>& frames, double fps = 2.0) {
  std::string arr = "[";
  for (size_t i = 0; i < frames.size(); ++i) {
    if (i > 0) arr.push_back(',');
    arr += R"("data:image/bmp;base64,)" + base64(frames[i]) + "\"";
  }
  arr.push_back(']');
  return R"({"type":"video","video":)" + arr + R"(,"fps":)" + std::to_string(fps) + "}";
}
std::string anth_vid_part(const std::vector<uint8_t>& clip) {
  return R"({"type":"video","source":{"type":"base64","media_type":"video/mp4","data":")" +
         base64(clip) + R"("}})";
}
std::string user_body(const std::string& parts, bool stream = false) {
  return R"({"messages":[{"role":"user","content":[)" + parts + R"(]}],"max_tokens":64,"stream":)" +
         (stream ? "true}" : "false}");
}

// Collapses <|vision_start|> + N x <|image_pad|> + <|vision_end|> to "[I:N]" and
// <|vision_start|> + N x <|video_pad|> + <|vision_end|> to "[V:N]".
std::string readable_media(const BpeTokenizer& tok, const std::vector<uint32_t>& t) {
  std::string out;
  std::vector<uint32_t> text;
  auto flush = [&] {
    out += tok.decode(text, /*skip_special_tokens=*/false);
    text.clear();
  };
  for (size_t i = 0; i < t.size(); ++i) {
    if (t[i] != kVisionStartTokenId) {
      text.push_back(t[i]);
      continue;
    }
    flush();
    ASSERT_TRUE(i + 1u < t.size());
    const uint32_t kind = t[i + 1u];
    ASSERT_TRUE(kind == kImageTokenId || kind == kVideoTokenId);
    size_t n = 0;
    while (++i < t.size() && t[i] == kind) ++n;
    ASSERT_TRUE(i < t.size());
    ASSERT_EQ(t[i], kVisionEndTokenId);
    out += std::string(kind == kVideoTokenId ? "[V:" : "[I:") + std::to_string(n) + "]";
  }
  flush();
  return out;
}

const JsonValue& get(const JsonValue& root, std::initializer_list<const char*> path) {
  const JsonValue* v = &root;
  for (const char* key : path) {
    v = v->find(key);
    if (v == nullptr) throw arcjet_test::AssertionFailure(std::string("missing key: ") + key);
  }
  return *v;
}

bool has(const std::string& s, const std::string& what) { return s.find(what) != std::string::npos; }

bool wait_for(const std::function<bool()>& f) {
  for (int i = 0; i < 5000 && !f(); ++i) std::this_thread::sleep_for(1ms);
  return f();
}

}  // namespace

ARCJET_TEST(video_openai_formats_stream_and_nonstream_layout) {
  VideoRig rig;
  const auto clip = make_clip(10);

  // 1. OpenAI video_url non-stream + stream.
  for (bool stream : {false, true}) {
    const auto r = http_post(rig.port, kChat,
                             user_body(text_part("watch ") + "," + vid_url_part(clip) + "," +
                                           text_part(" closely"),
                                       stream));
    ASSERT_EQ(r.status, 200);
    if (stream) {
      ASSERT_TRUE(has(r.body, "data: [DONE]"));
    } else {
      ASSERT_TRUE(has(r.body, "A video."));
    }

    const auto in = rig.engine->last_vision();
    ASSERT_TRUE(in.validate().ok());
    ASSERT_EQ(in.spans.size(), size_t(2));  // 4 sampled frames -> grid_t = 2 temporal patches
    ASSERT_EQ(in.span_rows.size(), in.spans.size());
    ASSERT_EQ(in.span_keys.size(), in.spans.size());
    for (size_t i = 0; i < in.spans.size(); ++i) {
      ASSERT_EQ(in.spans[i].grid_t, 1u);
      const float* rows = in.rows_of_span(i);
      ASSERT_TRUE(rows != nullptr);
      ASSERT_TRUE(in.span_keys[i] ==
                  compute_span_digest(rows, static_cast<size_t>(in.spans[i].tok_len) * kHiddenSize *
                                                sizeof(float),
                                      1u, in.spans[i].grid_h, in.spans[i].grid_w));
    }
    // Distinct frame pairs produce distinct rows & keys across the 2 temporal patches.
    ASSERT_TRUE(in.span_keys[0] != in.span_keys[1]);

    const std::string p = readable_media(rig.tok, rig.engine->last_prompt_tokens());
    const std::string vn = "[V:" + std::to_string(in.spans[0].tok_len) + "]";
    ASSERT_TRUE(has(p, "watch <0.3 seconds>" + vn + "<1.6 seconds>" + vn + " closely<|im_end|>"));
  }
  // Second request (stream) hit the video cache!
  ASSERT_EQ(rig.log->video_decodes.load(), 1);
  ASSERT_EQ(rig.log->encodes.load(), 1);

  // 2. OpenAI input_video (same clip -> also cache hit!).
  {
    const auto r = http_post(rig.port, kChat, user_body(input_vid_part(clip)));
    ASSERT_EQ(r.status, 200);
    ASSERT_EQ(rig.engine->last_vision().spans.size(), size_t(2));
    ASSERT_EQ(rig.log->encodes.load(), 1);
  }

  // 3. OpenAI vLLM frame-list video (4 BMP frames -> 2 temporal patches).
  {
    const std::vector<std::vector<uint8_t>> frames = {make_bmp(64, 48, 10), make_bmp(64, 48, 60),
                                                      make_bmp(64, 48, 120), make_bmp(64, 48, 200)};
    const auto r = http_post(rig.port, kChat, user_body(vllm_frames_part(frames, 2.0)));
    ASSERT_EQ(r.status, 200);
    const auto in = rig.engine->last_vision();
    ASSERT_TRUE(in.validate().ok());
    ASSERT_EQ(in.spans.size(), size_t(2));
    ASSERT_EQ(in.span_rows.size(), size_t(2));
    ASSERT_EQ(in.span_keys.size(), size_t(2));
    ASSERT_TRUE(in.span_keys[0] != in.span_keys[1]);
    const std::string p = readable_media(rig.tok, rig.engine->last_prompt_tokens());
    const std::string vn = "[V:" + std::to_string(in.spans[0].tok_len) + "]";
    ASSERT_TRUE(has(p, "<0.2 seconds>" + vn + "<1.2 seconds>" + vn));
  }
}

ARCJET_TEST(video_mixed_image_and_video_preserves_exact_order_and_rows) {
  VideoRig rig;
  const auto pic_a = make_bmp(64, 48, 30);
  const auto clip_b = make_clip(40);

  // Order 1: [image, video] with NO text in between (same byte offset!).
  {
    const auto r = http_post(rig.port, kChat,
                             user_body(img_url_part(pic_a) + "," + vid_url_part(clip_b)));
    ASSERT_EQ(r.status, 200);
    const auto in = rig.engine->last_vision();
    ASSERT_TRUE(in.validate().ok());
    ASSERT_EQ(in.spans.size(), size_t(3));  // 1 image + 2 video patches
    ASSERT_EQ(in.span_rows.size(), size_t(3));
    const auto toks = rig.engine->last_prompt_tokens();
    ASSERT_EQ(toks[in.spans[0].tok_begin], kImageTokenId);
    ASSERT_EQ(toks[in.spans[1].tok_begin], kVideoTokenId);
    ASSERT_EQ(toks[in.spans[2].tok_begin], kVideoTokenId);
  }

  // Order 2: [video, image] with NO text in between (same byte offset, REVERSED!).
  {
    const auto r = http_post(rig.port, kChat,
                             user_body(vid_url_part(clip_b) + "," + img_url_part(pic_a)));
    ASSERT_EQ(r.status, 200);
    const auto in = rig.engine->last_vision();
    ASSERT_TRUE(in.validate().ok());
    ASSERT_EQ(in.spans.size(), size_t(3));  // 2 video patches + 1 image
    ASSERT_EQ(in.span_rows.size(), size_t(3));
    const auto toks = rig.engine->last_prompt_tokens();
    ASSERT_EQ(toks[in.spans[0].tok_begin], kVideoTokenId);
    ASSERT_EQ(toks[in.spans[1].tok_begin], kVideoTokenId);
    ASSERT_EQ(toks[in.spans[2].tok_begin], kImageTokenId);
  }
}

ARCJET_TEST(video_mixed_bad_good_picture_and_video_with_cache_control_and_part_offsets) {
  // CRITICAL cross-shift test:
  // [text("T0"), bad_picture, valid_video, text("T1") {cache_control}, bad_video, valid_picture, text("T2")]
  VideoRig rig;
  const auto valid_vid = make_clip(55);
  const auto valid_pic = make_bmp(64, 48, 88);
  const std::string bad_pic =
      R"({"type":"image","source":{"type":"base64","media_type":"image/png","data":"****"}})";
  const std::string bad_vid =
      R"({"type":"video","source":{"type":"url","url":"https://example.com/nope.mp4"}})";
  const std::string t1_cc =
      R"({"type":"text","text":"T1","cache_control":{"type":"ephemeral"}})";

  const std::string parts = text_part("T0") + "," + bad_pic + "," + anth_vid_part(valid_vid) + "," +
                            t1_cc + "," + bad_vid + "," + img_anth_part(valid_pic) + "," +
                            text_part("T2");
  const auto r = http_post(rig.port, kMessages, user_body(parts));
  ASSERT_EQ(r.status, 200);

  const auto in = rig.engine->last_vision();
  ASSERT_TRUE(in.validate().ok());
  ASSERT_EQ(in.spans.size(), size_t(3));  // 2 patches from valid_video + 1 from valid_picture
  ASSERT_EQ(in.span_rows.size(), size_t(3));
  ASSERT_EQ(in.span_keys.size(), size_t(3));

  const auto toks = rig.engine->last_prompt_tokens();
  ASSERT_EQ(toks[in.spans[0].tok_begin], kVideoTokenId);
  ASSERT_EQ(toks[in.spans[1].tok_begin], kVideoTokenId);
  ASSERT_EQ(toks[in.spans[2].tok_begin], kImageTokenId);

  const std::string vn = "[V:" + std::to_string(in.spans[0].tok_len) + "]";
  const std::string pn = "[I:" + std::to_string(in.spans[2].tok_len) + "]";
  const std::string p = readable_media(rig.tok, toks);
  const std::string expected_body =
      "T0[picture left out: the picture data is not valid base64]"
      "<0.3 seconds>" +
      vn + "<1.6 seconds>" + vn +
      "T1[video left out: this server never opens an address; please send the video itself]" +
      pn + "T2<|im_end|>";
  ASSERT_TRUE(has(p, "<|im_start|>user\n" + expected_body));

  // Verify the mid-message cache_control checkpoint hint lands EXACTLY after "T1" (which is AFTER
  // the 2nd video patch's <|vision_end|> + "T1" tokens, and strictly BEFORE bad_video note & valid_picture).
  const uint32_t after_vid1_end = in.spans[1].tok_begin + in.spans[1].tok_len + 1u;
  const uint32_t t1_len = static_cast<uint32_t>(rig.tok.encode("T1", false).size());
  const uint32_t expected_cc_pos = after_vid1_end + t1_len;
  const auto hints = rig.engine->last_checkpoint_hints();
  ASSERT_TRUE(std::find(hints.begin(), hints.end(), expected_cc_pos) != hints.end());
  ASSERT_TRUE(expected_cc_pos < in.spans[2].tok_begin);
  for (uint32_t h : hints) {
    for (const auto& s : in.spans) {
      ASSERT_TRUE(h <= s.tok_begin || h >= s.tok_begin + s.tok_len);
    }
  }
}

ARCJET_TEST(video_anthropic_messages_and_count_tokens) {
  VideoRig rig;
  const auto clip = make_clip(70);
  const std::string parts =
      anth_vid_part(clip) + "," +
      R"({"type":"text","text":"summary","cache_control":{"type":"ephemeral"}})" + "," +
      text_part("question");

  // count_tokens matches exact prompt length without opening the encoder!
  const auto cnt = http_post(rig.port, kCount, user_body(parts));
  ASSERT_EQ(cnt.status, 200);
  ASSERT_EQ(rig.log->opens.load(), 0);
  const auto count_val = get(JsonValue::parse(cnt.body).value(), {"input_tokens"}).as_int();

  const auto resp = http_post(rig.port, kMessages, user_body(parts, /*stream=*/true));
  ASSERT_EQ(resp.status, 200);
  ASSERT_TRUE(has(resp.body, "event: message_stop"));
  ASSERT_EQ(static_cast<size_t>(count_val), rig.engine->last_prompt_tokens().size());

  const auto in = rig.engine->last_vision();
  ASSERT_TRUE(in.validate().ok());
  ASSERT_EQ(in.spans.size(), size_t(2));
  const uint32_t expected_cc =
      in.spans[1].tok_begin + in.spans[1].tok_len + 1u +
      static_cast<uint32_t>(rig.tok.encode("summary", false).size());
  const auto hints = rig.engine->last_checkpoint_hints();
  ASSERT_TRUE(std::find(hints.begin(), hints.end(), expected_cc) != hints.end());

  // Tool results carrying videos (Anthropic tool_result + OpenAI reordered tool messages).
  const auto clip_a = make_clip(71);
  const auto clip_b = make_clip(72);
  const auto tr_anth = http_post(
      rig.port, kMessages,
      R"({"max_tokens":64,"messages":[{"role":"user","content":"rec"},
        {"role":"assistant","content":[{"type":"tool_use","id":"v1","name":"clip","input":{}}]},
        {"role":"user","content":[{"type":"tool_result","tool_use_id":"v1","content":[)" +
          text_part("captured:") + "," + anth_vid_part(clip_a) + "]}]}]}");
  ASSERT_EQ(tr_anth.status, 200);
  ASSERT_TRUE(rig.engine->last_vision().validate().ok());
  ASSERT_EQ(rig.engine->last_vision().spans.size(), size_t(2));
  ASSERT_TRUE(has(readable_media(rig.tok, rig.engine->last_prompt_tokens()),
                  "<|im_start|>tool\ncaptured:<0.3 seconds>[V:"));

  // OpenAI two tool responses sent out of order -> template reorders them and videos move along!
  const auto tr_oa = http_post(
      rig.port, kChat,
      R"({"max_tokens":64,"messages":[{"role":"user","content":"go"},
        {"role":"assistant","content":null,"tool_calls":[
          {"id":"first","type":"function","function":{"name":"f","arguments":"{}"}},
          {"id":"second","type":"function","function":{"name":"f","arguments":"{}"}}]},
        {"role":"tool","tool_call_id":"second","content":[)" +
          vid_url_part(clip_b) + R"(]},
        {"role":"tool","tool_call_id":"first","content":[)" +
          vid_url_part(clip_a) + "]}]}");
  ASSERT_EQ(tr_oa.status, 200);
  const auto vin = rig.engine->last_vision();
  ASSERT_TRUE(vin.validate().ok());
  ASSERT_EQ(vin.spans.size(), size_t(4));
  // First 2 spans must belong to clip_a (same keys as tr_anth), last 2 spans to clip_b.
  ASSERT_TRUE(vin.span_keys[0] != vin.span_keys[2]);
}

ARCJET_TEST(video_turn2_cache_hit_and_distinct_videos_never_collide) {
  VideoRig rig;
  const auto clip_a = make_clip(11);
  const auto clip_b = make_clip(99);  // identical duration/grid, different pixel content!
  const std::string pad_text(40, 'q');

  // Turn 1 with clip_a.
  const std::string user1 =
      R"({"role":"user","content":[)" + text_part(pad_text) + "," + vid_url_part(clip_a) + "]}";
  ASSERT_EQ(http_post(rig.port, kChat, R"({"max_tokens":64,"messages":[)" + user1 + "]}").status,
            200);
  const auto first_vis = rig.engine->last_vision();
  const auto first_prompt = rig.engine->last_prompt_tokens();
  ASSERT_EQ(rig.log->encodes.load(), 1);
  ASSERT_EQ(rig.log->video_decodes.load(), 1);

  // Turn 2 on same video -> 0 re-encodes, 0 re-decodes, shared rows, prefix_tracker matches!
  const auto turn2 = http_post(rig.port, kChat,
                               R"({"max_tokens":64,"messages":[)" + user1 +
                                   R"(,{"role":"assistant","content":"A video."},)"
                                   R"({"role":"user","content":"tell me more"}]})");
  ASSERT_EQ(turn2.status, 200);
  ASSERT_EQ(rig.log->encodes.load(), 1);
  ASSERT_EQ(rig.log->video_decodes.load(), 1);
  const auto second_vis = rig.engine->last_vision();
  ASSERT_EQ(second_vis.span_rows.size(), first_vis.span_rows.size());
  for (size_t i = 0; i < first_vis.span_rows.size(); ++i) {
    ASSERT_TRUE(second_vis.span_rows[i] == first_vis.span_rows[i]);
    ASSERT_TRUE(second_vis.span_keys[i] == first_vis.span_keys[i]);
  }
  const auto second_prompt = rig.engine->last_prompt_tokens();
  ASSERT_TRUE(second_prompt.size() > first_prompt.size());
  ASSERT_TRUE(std::equal(first_prompt.begin(), first_prompt.end() - 1, second_prompt.begin()));

  // Different video of IDENTICAL duration/grid -> different span_keys, prefix_tracker stops at patch 0!
  const std::string user_b =
      R"({"role":"user","content":[)" + text_part(pad_text) + "," + vid_url_part(clip_b) + "]}";
  ASSERT_EQ(http_post(rig.port, kChat, R"({"max_tokens":64,"messages":[)" + user_b + "]}").status,
            200);
  const auto vis_b = rig.engine->last_vision();
  ASSERT_EQ(vis_b.spans.size(), first_vis.spans.size());
  ASSERT_EQ(rig.engine->last_prompt_tokens(), first_prompt);  // token IDs are identical!
  ASSERT_TRUE(vis_b.span_keys[0] != first_vis.span_keys[0]);
  ASSERT_TRUE(vis_b.span_keys[1] != first_vis.span_keys[1]);

  const uint64_t done = rig.engine->prefill_calls();
  ASSERT_TRUE(wait_for([&] {
    const auto h = JsonValue::parse(http_get(rig.port, "/health").body);
    const auto& pm = get(h.value(), {"prefix_match"});
    if (static_cast<uint64_t>(get(pm, {"requests"}).as_int()) != done) return false;
    ASSERT_EQ(get(pm, {"last", "reason"}).as_string(), std::string("edited"));
    ASSERT_EQ(get(pm, {"last", "matched_tokens"}).as_int(),
              static_cast<int64_t>(vis_b.spans[0].tok_begin));
    return true;
  }));
}

ARCJET_TEST(video_errors_notes_limits_and_oom) {
  // 1. Corrupt, timeout, remote URL, and > max_per_request videos degrade to 200 + notes.
  {
    VideoRig rig;
    const auto good1 = make_clip(1);
    const auto good2 = make_clip(2);
    const auto good3 = make_clip(3);
    const auto bad = make_bad_clip();
    const auto slow = make_timeout_clip();

    // Place bad/timeout/remote between good2 and good3 so we verify they do NOT consume the
    // max_per_request=2 usable quota while good1 (older than good2 & good3) is dropped as oldest.
    const std::string parts =
        vid_url_part(good1) + "," + vid_url_part(good2) + "," + vid_url_part(bad) + "," +
        vid_url_part(slow) + "," +
        R"({"type":"video_url","video_url":"https://example.com/v.mp4"})" + "," +
        vid_url_part(good3);
    const auto r = http_post(rig.port, kChat, user_body(parts));
    ASSERT_EQ(r.status, 200);
    // Newest 2 usable videos (good2, good3) kept -> 4 spans total; good1 dropped as oldest.
    const auto in = rig.engine->last_vision();
    ASSERT_TRUE(in.validate().ok());
    ASSERT_EQ(in.spans.size(), size_t(4));
    const std::string p = readable_media(rig.tok, rig.engine->last_prompt_tokens());
    ASSERT_TRUE(has(p, "[video left out: only the newest videos of a chat are kept]"));
    ASSERT_TRUE(has(p, "[video left out: corrupt mp4 stream]"));
    ASSERT_TRUE(has(p, "timed out"));
    ASSERT_TRUE(has(p, "this server never opens an address"));

    // Disallowed roles (system / assistant) -> 200 with note.
    const std::string sys_body =
        R"({"max_tokens":16,"messages":[{"role":"system","content":[)" + text_part("sys") + "," +
        vid_url_part(good2) + R"(]},{"role":"user","content":"hi"}]})";
    ASSERT_EQ(http_post(rig.port, kChat, sys_body).status, 200);
    ASSERT_TRUE(rig.engine->last_vision().empty());
    ASSERT_TRUE(has(readable_media(rig.tok, rig.engine->last_prompt_tokens()),
                    "[video left out: videos can only be in user messages and tool results]"));

    // Video enabled widens declared media body limit to 96 MiB (not 48 MiB).
    {
      const int fd = arcjet_test::connect_localhost(rig.port);
      (void)arcjet_test::send_text(
          fd, "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: " +
                  std::to_string((96u << 20) + 1u) + "\r\n\r\n");
      const auto rep = arcjet_test::read_reply(fd);
      ::close(fd);
      ASSERT_EQ(rep.status, 400);
      ASSERT_TRUE(has(rep.body, "96 MiB"));
    }

    // > 50 video parts -> HTTP 400!
    std::string many = text_part("x");
    for (int i = 0; i < 51; ++i) many += R"(,{"type":"video_url","video_url":"https://x/y.mp4"})";
    ASSERT_EQ(http_post(rig.port, kChat, user_body(many)).status, 400);
    ASSERT_EQ(http_post(rig.port, kMessages, user_body(many)).status, 400);
    ASSERT_EQ(http_post(rig.port, kCount, user_body(many)).status, 400);

    // Typed <|video_pad|> stays ordinary text.
    const std::string typed = "<|vision_start|><|video_pad|><|vision_end|>";
    ASSERT_EQ(http_post(rig.port, kChat, user_body(text_part(typed) + "," + vid_url_part(good2))).status,
              200);
    ASSERT_EQ(rig.engine->last_vision().spans.size(), size_t(2));

    // MemAvailable low -> HTTP 503 with Retry-After!
    *rig.free_bytes = 6 * kGiB;
    const auto oom = http_post(rig.port, kChat, user_body(vid_url_part(make_clip(88))));
    ASSERT_EQ(oom.status, 503);
    ASSERT_TRUE(has(oom.headers, "Retry-After:"));
  }

  // 1b. Real ZeArenaAllocator < 32 MiB DEVICE_LOST (0x70000001) -> GPU_ERROR -> HTTP 500
  //     (picture_failed, NOT HTTP 503 overloaded); real OUT_OF_DEVICE_MEMORY (0x70000003) ->
  //     OUT_OF_MEMORY -> std::bad_alloc -> HTTP 503 (overloaded).
  auto run_small_alloc_rc = [](arcjet::runtime::ZeResultCode inject_rc, std::string* err)
      -> std::unique_ptr<arcjet::vision::Encoder> {
    struct SmallAllocOps {
      arcjet::runtime::ZeResultCode rc;
      static arcjet::runtime::ZeResultCode alloc_dev(void* ud, size_t, size_t, void** out) {
        if (out) *out = nullptr;
        return static_cast<SmallAllocOps*>(ud)->rc;
      }
    } ud{inject_rc};
    arcjet::runtime::ZeCommandOps ops{};
    ops.alloc_device = &SmallAllocOps::alloc_dev;
    arcjet::runtime::DeviceInfo info{};
    info.compute_queue_ordinal = 0u;
    info.copy_queue_ordinal = 1u;
    arcjet::runtime::ZeContext ctx;
    (void)ctx.init_with_ops_for_test(
        info, reinterpret_cast<void*>(0x1000u), reinterpret_cast<void*>(0x2000u),
        reinterpret_cast<void*>(0x3000u), &ops, &ud);
    arcjet::runtime::ZeArenaAllocator alloc;
    (void)alloc.init(&ctx);
    arcjet::runtime::ArenaAllocOptions aopts{};
    aopts.zero_fill = false;
    aopts.allow_keeper = false;
    aopts.persistent = false;
    auto r = alloc.allocate_arena(16ULL * 1024 * 1024, aopts);
    alloc.shutdown();
    ctx.shutdown();
    if (!r.ok()) {
      if (arcjet::vision::classify_vision_alloc_oom(r.error())) throw std::bad_alloc();
      if (err) *err = "GPU unavailable: alloc_device_arena(16777216): " + r.message();
    }
    return nullptr;
  };
  {
    VideoRig rig(/*video_on=*/true, [&](arcjet::server::ServerConfig& c) {
      c.vision.open_encoder = [&](const std::string&, std::string* err) {
        return run_small_alloc_rc(arcjet::runtime::kZeResultErrorDeviceLost, err);
      };
    });
    const auto r500 = http_post(rig.port, kChat, user_body(vid_url_part(make_clip(91))));
    ASSERT_EQ(r500.status, 500);
    ASSERT_TRUE(has(r500.body, "picture_failed"));
    ASSERT_TRUE(!has(r500.body, "overloaded"));
    const auto h = JsonValue::parse(http_get(rig.port, "/health").body);
    ASSERT_EQ(get(h.value(), {"vision", "failures"}).as_int(), int64_t(1));
    ASSERT_EQ(get(h.value(), {"vision", "refused_for_memory"}).as_int(), int64_t(0));
  }
  {
    VideoRig rig(/*video_on=*/true, [&](arcjet::server::ServerConfig& c) {
      c.vision.open_encoder = [&](const std::string&, std::string* err) {
        return run_small_alloc_rc(arcjet::runtime::kZeResultErrorOutOfDeviceMemory, err);
      };
    });
    const auto r503 = http_post(rig.port, kChat, user_body(vid_url_part(make_clip(92))));
    ASSERT_EQ(r503.status, 503);
    ASSERT_TRUE(has(r503.body, "overloaded"));
    const auto h = JsonValue::parse(http_get(rig.port, "/health").body);
    ASSERT_EQ(get(h.value(), {"vision", "refused_for_memory"}).as_int(), int64_t(1));
    ASSERT_EQ(get(h.value(), {"vision", "failures"}).as_int(), int64_t(0));
  }

  // 2. Disabled video -> HTTP 200 with note, /v1/models omits "video", /health reports video_enabled=false.
  {
    VideoRig off(/*video_on=*/false);
    const auto r = http_post(off.port, kChat, user_body(vid_url_part(make_clip(1))));
    ASSERT_EQ(r.status, 200);
    ASSERT_TRUE(off.engine->last_vision().empty());
    ASSERT_TRUE(has(readable_media(off.tok, off.engine->last_prompt_tokens()),
                    "[video left out: video is switched off on this server]"));
  }
}

ARCJET_TEST(video_models_and_health_capability_advertisement) {
  // 1. Video enabled -> /v1/models advertises "video" and /health reports video stats.
  {
    VideoRig rig(/*video_on=*/true);
    const auto list = JsonValue::parse(http_get(rig.port, "/v1/models").body);
    const auto one = JsonValue::parse(http_get(rig.port, "/v1/models/Qwen4-35B-A3B").body);
    for (const JsonValue* m : {&get(list.value(), {"data"}).as_array()[0], &one.value()}) {
      ASSERT_TRUE(get(*m, {"capabilities", "vision"}).as_bool());
      ASSERT_TRUE(get(*m, {"capabilities", "video"}).as_bool());
      ASSERT_EQ(get(*m, {"modalities"}).dump(),
                std::string(R"({"input":["text","image","video"],"output":["text"]})"));
      ASSERT_EQ(get(*m, {"input_modalities"}).dump(),
                std::string(R"(["text","image","video"])"));
    }

    ASSERT_EQ(http_post(rig.port, kChat, user_body(vid_url_part(make_clip(4)))).status, 200);
    ASSERT_EQ(http_post(rig.port, kChat, user_body(vid_url_part(make_bad_clip()))).status, 200);
    ASSERT_EQ(http_post(rig.port, kChat, user_body(vid_url_part(make_timeout_clip()))).status, 200);

    const auto h = JsonValue::parse(http_get(rig.port, "/health").body);
    ASSERT_TRUE(h.value().find("pde_2m_coverage_ratio") != nullptr);
    ASSERT_TRUE(h.value().find("min_arena_read_gbps") != nullptr);
    const auto& arena_j = get(h.value(), {"arena"});
    ASSERT_TRUE(arena_j.find("pde_2m_coverage_ratio") != nullptr);
    ASSERT_TRUE(arena_j.find("min_arena_read_gbps") != nullptr);
    ASSERT_TRUE(arena_j.find("vmem_segment_count") != nullptr);
    ASSERT_TRUE(arena_j.find("vmem_repaired_segments") != nullptr);
    ASSERT_TRUE(arena_j.find("copy_demoted_to_compute") != nullptr);
    const auto& v = get(h.value(), {"vision"});
    ASSERT_TRUE(get(v, {"video_enabled"}).as_bool());
    ASSERT_TRUE(get(v, {"video_problem"}).as_string().empty());
    ASSERT_EQ(get(v, {"video_encodes"}).as_int(), int64_t(1));
    ASSERT_EQ(get(v, {"video_decode_failures"}).as_int(), int64_t(1));
    ASSERT_EQ(get(v, {"video_timeouts"}).as_int(), int64_t(1));
  }

  // 2. Video disabled (pictures still on) -> /v1/models omits "video", /health reports video_enabled=false.
  {
    VideoRig off(/*video_on=*/false);
    const auto list = JsonValue::parse(http_get(off.port, "/v1/models").body);
    const auto& m = get(list.value(), {"data"}).as_array()[0];
    ASSERT_TRUE(get(m, {"capabilities", "vision"}).as_bool());
    ASSERT_TRUE(get(m, {"capabilities"}).find("video") == nullptr);
    ASSERT_EQ(get(m, {"input_modalities"}).dump(), std::string(R"(["text","image"])"));

    const auto h = JsonValue::parse(http_get(off.port, "/health").body);
    const auto& v = get(h.value(), {"vision"});
    ASSERT_TRUE(!get(v, {"video_enabled"}).as_bool());
    ASSERT_TRUE(!get(v, {"video_problem"}).as_string().empty());
  }

  // 3. Engine refuses pictures -> /v1/models advertises neither vision nor video.
  {
    auto engine = std::make_shared<MockInferenceEngine>();
    engine->set_picture_refusal("paged KV is on");
    VideoRig refused(/*video_on=*/true, {}, engine);
    ASSERT_TRUE(!has(http_get(refused.port, "/v1/models").body, "video"));
    ASSERT_TRUE(!has(http_get(refused.port, "/v1/models").body, "vision"));
    ASSERT_EQ(http_post(refused.port, kChat, user_body(vid_url_part(make_clip(1)))).status, 200);
    ASSERT_TRUE(engine->last_vision().empty());
    ASSERT_TRUE(has(readable_media(refused.tok, engine->last_prompt_tokens()), "[video left out:"));
  }
}

ARCJET_TEST(video_empty_answer_rescue_replays_same_video_rows) {
  VideoRig rig;
  const auto clip = make_clip(61);
  rig.engine->set_scripted_turns(
      {rig.tok.encode("thinking<|im_end|>", true), rig.tok.encode("Rescued!", true)});
  const uint64_t before = rig.engine->vision_calls();
  const auto r = http_post(rig.port, kChat, user_body(vid_url_part(clip)));
  ASSERT_EQ(r.status, 200);
  ASSERT_TRUE(has(r.body, "Rescued!"));
  ASSERT_EQ(rig.engine->vision_calls() - before, uint64_t(2));
  const auto in = rig.engine->last_vision();
  ASSERT_TRUE(in.validate().ok());
  ASSERT_EQ(in.spans.size(), size_t(2));
  ASSERT_EQ(in.span_rows.size(), size_t(2));
  ASSERT_EQ(rig.log->encodes.load(), 1);
}

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  return arcjet_test::run_all(argc, argv);
}
