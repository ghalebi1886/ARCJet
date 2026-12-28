// Ticket 11c: unit tests for video content-part parsing, security & note policy, byte accounting,
// and deterministic note splicing.
//
// `video_parts.h` is intentionally included first to verify standalone header hygiene.
#include "video_parts.h"

#include "test_harness.h"
#include "vision/stderr_capture.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

using arcjet::server::decode_video_address;
using arcjet::server::JsonValue;
using arcjet::server::kDefaultMaxVideoBytes;
using arcjet::server::kDefaultMaxVideosPerRequest;
using arcjet::server::kMaxVideoFrameListItems;
using arcjet::server::kMaxVideoParts;
using arcjet::server::RequestVideo;
using arcjet::server::VideoFormat;
using arcjet::server::VideoSink;
using arcjet::server::VideoSlot;

namespace {

std::string to_base64(const std::vector<uint8_t>& in) {
  static constexpr std::string_view kAbc =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve((in.size() + 2u) / 3u * 4u);
  for (size_t i = 0; i < in.size(); i += 3u) {
    const size_t n = std::min<size_t>(3u, in.size() - i);
    uint32_t v = static_cast<uint32_t>(in[i]) << 16u;
    if (n > 1u) v |= static_cast<uint32_t>(in[i + 1u]) << 8u;
    if (n > 2u) v |= in[i + 2u];
    out.push_back(kAbc[v >> 18u]);
    out.push_back(kAbc[(v >> 12u) & 63u]);
    out.push_back(n > 1u ? kAbc[(v >> 6u) & 63u] : '=');
    out.push_back(n > 2u ? kAbc[v & 63u] : '=');
  }
  return out;
}

std::vector<uint8_t> sample_video_bytes(size_t len, uint8_t seed) {
  std::vector<uint8_t> out(len);
  // Fake ISO-BMFF ftyp box header followed by deterministic payload bytes.
  const std::array<uint8_t, 12> hdr = {0x00, 0x00, 0x00, 0x18, 'f', 't',
                                       'y',  'p',  'i',  's',  'o', 'm'};
  for (size_t i = 0; i < len; ++i) {
    out[i] = i < hdr.size() ? hdr[i] : static_cast<uint8_t>((seed + i * 31u) & 0xFFu);
  }
  return out;
}

std::vector<uint8_t> sample_jpeg_bytes(uint8_t seed) {
  return {0xFFu, 0xD8u, 0xFFu, 0xE0u, seed, static_cast<uint8_t>(seed ^ 0x5Au), 0xFFu, 0xD9u};
}

std::vector<uint8_t> sample_png_bytes(uint8_t seed) {
  return {0x89u, 'P', 'N', 'G', 0x0Du, 0x0Au, 0x1Au, 0x0Au, seed};
}

JsonValue must_parse(std::string_view json) {
  auto res = JsonValue::parse(json);
  ASSERT_TRUE(res.ok());
  return res.value();
}

}  // namespace

ARCJET_TEST(video_parts_header_hygiene_and_constants) {
  ASSERT_EQ(kMaxVideoParts, size_t(50));
  ASSERT_EQ(kDefaultMaxVideosPerRequest, size_t(2));
  ASSERT_EQ(kMaxVideoFrameListItems, size_t(256));
  ASSERT_EQ(kDefaultMaxVideoBytes, size_t(32u * 1024u * 1024u));

  const std::string header_path = std::string(ARCJET_SOURCE_DIR) + "/src/server/video_parts.h";
  std::ifstream in(header_path);
  ASSERT_TRUE(in.good());
  std::string line;
  while (std::getline(in, line)) {
    // Strip comments before checking #include directives.
    const size_t comment = line.find("//");
    const std::string code = comment == std::string::npos ? line : line.substr(0, comment);
    if (code.find("#include") == std::string::npos) continue;
    if (code.find('"') != std::string::npos) {
      ASSERT_TRUE(code.find("\"json.h\"") != std::string::npos);
      ASSERT_TRUE(code.find("picture_parts.h") == std::string::npos);
      ASSERT_TRUE(code.find("chat_template.h") == std::string::npos);
    }
  }
}

ARCJET_TEST(video_parts_is_video_detection) {
  ASSERT_TRUE(VideoSink::is_video(must_parse(R"({"type":"video_url","video_url":"x"})")));
  ASSERT_TRUE(VideoSink::is_video(must_parse(R"({"type":"input_video","input_video":{}})")));
  ASSERT_TRUE(VideoSink::is_video(must_parse(R"({"type":"video","video":[]})")));
  ASSERT_TRUE(VideoSink::is_video(must_parse(R"({"type":"video","source":{}})")));

  ASSERT_TRUE(!VideoSink::is_video(must_parse(R"({"type":"text","text":"hi"})")));
  ASSERT_TRUE(!VideoSink::is_video(must_parse(R"({"type":"image_url","image_url":"x"})")));
  ASSERT_TRUE(!VideoSink::is_video(must_parse(R"({"type":"image","source":{}})")));
  ASSERT_TRUE(!VideoSink::is_video(must_parse(R"({"type":"input_image"})")));
  ASSERT_TRUE(!VideoSink::is_video(must_parse(R"({"type":42})")));
  ASSERT_TRUE(!VideoSink::is_video(must_parse(R"({})")));
  ASSERT_TRUE(!VideoSink::is_video(must_parse(R"("video")")));
}

ARCJET_TEST(video_parts_decode_video_address) {
  const auto raw = sample_video_bytes(47, 7);
  const std::string b64 = to_base64(raw);

  std::vector<uint8_t> out;
  std::string err;
  ASSERT_TRUE(decode_video_address("data:video/mp4;base64," + b64, &out, &err));
  ASSERT_EQ(out, raw);

  // Case-insensitive scheme/media/base64 parameter + extra MIME parameters + whitespace in base64.
  const std::string wrapped_b64 = b64.substr(0, 12) + "\r\n " + b64.substr(12);
  ASSERT_TRUE(
      decode_video_address("DATA:VIDEO/QUICKTIME;codecs=avc1;BASE64," + wrapped_b64, &out, &err));
  ASSERT_EQ(out, raw);

  // Refuses external URLs, file://, non-video data URIs, missing subtype, and non-base64 data URIs.
  for (const char* bad_url : {
           "https://example.com/a.mp4",
           "http://127.0.0.1:8089/clip.mp4",
           "HTTP://127.0.0.1/a.mp4",
           "HTTPS://cdn.example/clip.webm",
           "file:///etc/passwd",
           "FILE:///etc/passwd",
           "ftp://files.example/a.mkv",
           "/etc/passwd",
           "",
           " data:video/mp4;base64,AAAA",
           "data:video/mp4,not_base64_marked",
           "data:video/;base64,AAAA",
           "data:image/png;base64,AAAA",
           "data:text/html;base64,AAAA",
           "data:application/octet-stream;base64,AAAA",
       }) {
    out = {1u, 2u, 3u};
    err.clear();
    ASSERT_TRUE(!decode_video_address(bad_url, &out, &err));
    ASSERT_TRUE(out.empty());
    ASSERT_EQ(err, std::string("this server never opens an address; please send the video itself"));
  }

  // Refuses invalid RFC 4648 base64 (bad characters, missing padding, non-zero trailing bits)
  // and clears `out` so partial bytes never leak.
  for (const char* bad_b64 : {
           "data:video/mp4;base64,****",
           "data:video/mp4;base64,AAAA****",
           "data:video/mp4;base64,AAA",
           "data:video/mp4;base64,AB==",
       }) {
    out = {9u, 9u};
    err.clear();
    ASSERT_TRUE(!decode_video_address(bad_b64, &out, &err));
    ASSERT_TRUE(out.empty());
    ASSERT_EQ(err, std::string("the video data is not valid base64"));
  }

  // Null output pointer is rejected cleanly without crashing.
  err.clear();
  ASSERT_TRUE(!decode_video_address("data:video/mp4;base64," + b64, nullptr, &err));
  ASSERT_TRUE(!err.empty());
}

ARCJET_TEST(video_parts_openai_video_url_and_input_video) {
  const auto clip1 = sample_video_bytes(64, 1);
  const auto clip2 = sample_video_bytes(53, 2);
  const auto clip3 = sample_video_bytes(39, 3);
  const auto clip4 = sample_video_bytes(41, 4);

  const std::string url1 = "data:video/mp4;base64," + to_base64(clip1);
  const std::string url2 = "data:video/webm;base64," + to_base64(clip2);
  const std::string b64_3 = to_base64(clip3);
  const std::string url4 = "data:video/quicktime;base64," + to_base64(clip4);

  VideoSink sink(VideoFormat::OpenAi, /*enabled=*/true);
  std::vector<VideoSlot> slots;

  // 1a. OpenAI `video_url` object with `detail: "low"` and `fps`.
  sink.take(must_parse(R"({"type":"video_url","video_url":{"url":")" + url1 +
                       R"(","detail":"low","fps":1.5}})"),
            "messages[0].content[0]", 0, /*allowed=*/true, &slots);

  // 1b. OpenAI `video_url` plain string.
  sink.take(must_parse(R"({"type":"video_url","video_url":")" + url2 + R"("})"),
            "messages[0].content[1]", 5, /*allowed=*/true, &slots);

  // 2a. OpenAI `input_video` with raw base64 `data` + `format`.
  sink.take(must_parse(R"({"type":"input_video","input_video":{"data":")" + b64_3 +
                       R"(","format":"mp4"}})"),
            "messages[0].content[2]", 10, /*allowed=*/true, &slots);

  // 2b. OpenAI `input_video` with data-URI `url` + `detail: "auto"` + integer `fps`.
  sink.take(must_parse(R"({"type":"input_video","input_video":{"url":")" + url4 +
                       R"(","detail":"auto","fps":2}})"),
            "messages[0].content[3]", 15, /*allowed=*/true, &slots);

  ASSERT_TRUE(!sink.too_many);
  ASSERT_EQ(sink.videos.size(), size_t(4));
  ASSERT_EQ(slots.size(), size_t(4));
  ASSERT_EQ(sink.body_bytes, url1.size() + url2.size() + b64_3.size() + url4.size());

  ASSERT_TRUE(sink.videos[0].note.empty());
  ASSERT_EQ(static_cast<int>(sink.videos[0].kind),
            static_cast<int>(RequestVideo::Kind::ContainerBytes));
  ASSERT_EQ(sink.videos[0].bytes, clip1);
  ASSERT_EQ(sink.videos[0].raw_bytes(), clip1.size());
  ASSERT_TRUE(sink.videos[0].low_detail);
  ASSERT_NEAR(sink.videos[0].requested_fps, 1.5, 1e-12);

  ASSERT_TRUE(sink.videos[1].note.empty());
  ASSERT_EQ(sink.videos[1].bytes, clip2);
  ASSERT_TRUE(!sink.videos[1].low_detail);
  ASSERT_NEAR(sink.videos[1].requested_fps, 0.0, 1e-12);

  ASSERT_TRUE(sink.videos[2].note.empty());
  ASSERT_EQ(sink.videos[2].bytes, clip3);
  ASSERT_EQ(sink.videos[2].raw_bytes(), clip3.size());

  ASSERT_TRUE(sink.videos[3].note.empty());
  ASSERT_EQ(sink.videos[3].bytes, clip4);
  ASSERT_TRUE(!sink.videos[3].low_detail);
  ASSERT_NEAR(sink.videos[3].requested_fps, 2.0, 1e-12);
}

ARCJET_TEST(video_parts_openai_vllm_frame_list) {
  const auto f0 = sample_jpeg_bytes(10);
  const auto f1 = sample_png_bytes(20);
  const std::string u0 = "data:image/jpeg;base64," + to_base64(f0);
  const std::string u1 = "data:image/png;base64," + to_base64(f1);

  {
    VideoSink sink(VideoFormat::OpenAi, /*enabled=*/true);
    std::vector<VideoSlot> slots;
    sink.take(must_parse(R"({"type":"video","video":[")" + u0 + R"(",")" + u1 + R"("],"fps":2.5})"),
              "messages[0].content[0]", 3, /*allowed=*/true, &slots);

    ASSERT_EQ(sink.videos.size(), size_t(1));
    const RequestVideo& v = sink.videos[0];
    ASSERT_TRUE(v.note.empty());
    ASSERT_EQ(static_cast<int>(v.kind), static_cast<int>(RequestVideo::Kind::FrameList));
    ASSERT_TRUE(v.bytes.empty());
    ASSERT_EQ(v.frames.size(), size_t(2));
    ASSERT_EQ(v.frames[0], f0);
    ASSERT_EQ(v.frames[1], f1);
    ASSERT_EQ(v.raw_bytes(), f0.size() + f1.size());
    ASSERT_NEAR(v.requested_fps, 2.5, 1e-12);
    ASSERT_EQ(sink.body_bytes, u0.size() + u1.size());
  }

  // Empty frame list -> note.
  {
    VideoSink sink(VideoFormat::OpenAi, /*enabled=*/true);
    std::vector<VideoSlot> slots;
    sink.take(must_parse(R"({"type":"video","video":[]})"), "m[0]", 0, true, &slots);
    ASSERT_EQ(sink.videos.size(), size_t(1));
    ASSERT_EQ(sink.videos[0].note, std::string("[video left out: the video is empty]"));
    ASSERT_EQ(sink.videos[0].raw_bytes(), size_t(0));
  }

  // > kMaxVideoFrameListItems (257 frames) -> note + bytes freed + body_bytes accounted.
  {
    std::string arr = "[";
    for (size_t i = 0; i <= kMaxVideoFrameListItems; ++i) {
      if (i > 0) arr.push_back(',');
      arr += "\"" + u0 + "\"";
    }
    arr.push_back(']');
    VideoSink sink(VideoFormat::OpenAi, /*enabled=*/true);
    std::vector<VideoSlot> slots;
    sink.take(must_parse(R"({"type":"video","video":)" + arr + "}"), "m[0]", 0, true, &slots);
    ASSERT_EQ(sink.videos.size(), size_t(1));
    ASSERT_TRUE(sink.videos[0].note.starts_with("[video left out: "));
    ASSERT_TRUE(sink.videos[0].note.find("256") != std::string::npos);
    ASSERT_EQ(sink.videos[0].raw_bytes(), size_t(0));
    ASSERT_TRUE(sink.videos[0].frames.empty());
    ASSERT_EQ(sink.body_bytes, (kMaxVideoFrameListItems + 1u) * u0.size());
  }

  // Remote URL inside frame list -> never-open-address note + frames freed + body_bytes accounted.
  {
    const std::string remote = "https://example.com/frame2.jpg";
    VideoSink sink(VideoFormat::OpenAi, /*enabled=*/true);
    std::vector<VideoSlot> slots;
    sink.take(must_parse(R"({"type":"video","video":[")" + u0 + R"(",")" + remote + R"("]})"),
              "m[0]", 0, true, &slots);
    ASSERT_EQ(sink.videos.size(), size_t(1));
    ASSERT_EQ(
        sink.videos[0].note,
        std::string(
            "[video left out: this server never opens an address; please send the video itself]"));
    ASSERT_EQ(sink.videos[0].raw_bytes(), size_t(0));
    ASSERT_TRUE(sink.videos[0].frames.empty());
    ASSERT_EQ(sink.body_bytes, u0.size() + remote.size());
  }

  // Cumulative decoded bytes across frames exceeding max_video_bytes -> limit note.
  {
    VideoSink sink(VideoFormat::OpenAi, /*enabled=*/true, /*max_video_bytes=*/12u);
    std::vector<VideoSlot> slots;
    sink.take(must_parse(R"({"type":"video","video":[")" + u0 + R"(",")" + u1 + R"("]})"), "m[0]",
              0, true, &slots);
    ASSERT_EQ(sink.videos.size(), size_t(1));
    ASSERT_EQ(sink.videos[0].note,
              std::string("[video left out: the video is larger than the 12 byte limit]"));
    ASSERT_EQ(sink.videos[0].raw_bytes(), size_t(0));
    ASSERT_EQ(sink.body_bytes, u0.size() + u1.size());
  }

  // Cross-format or malformed shapes (Anthropic source on OpenAI, negative fps, non-string detail).
  for (const char* bad : {
           R"({"type":"video","source":{"type":"base64","media_type":"video/mp4","data":"AAAA"}})",
           R"({"type":"video_url"})",
           R"({"type":"video_url","video_url":{}})",
           R"({"type":"video_url","video_url":{"url":"data:video/mp4;base64,AAAA","fps":0}})",
           R"({"type":"video_url","video_url":{"url":"data:video/mp4;base64,AAAA","fps":-1.0}})",
           R"({"type":"video_url","video_url":{"url":"data:video/mp4;base64,AAAA","detail":7}})",
           R"({"type":"input_video","input_video":{}})",
       }) {
    VideoSink sink(VideoFormat::OpenAi, /*enabled=*/true);
    std::vector<VideoSlot> slots;
    sink.take(must_parse(bad), "m[0]", 0, true, &slots);
    ASSERT_EQ(sink.videos.size(), size_t(1));
    ASSERT_EQ(sink.videos[0].note,
              std::string("[video left out: it was not sent in a form this server reads]"));
  }
}

ARCJET_TEST(video_parts_anthropic_blocks) {
  const auto clip = sample_video_bytes(80, 9);
  const std::string b64 = to_base64(clip);

  // Valid Anthropic base64 video block.
  {
    VideoSink sink(VideoFormat::Anthropic, /*enabled=*/true);
    std::vector<VideoSlot> slots;
    sink.take(
        must_parse(R"({"type":"video","source":{"type":"base64","media_type":"video/mp4","data":")" +
                   b64 + R"("}})"),
        "messages[0].content[0]", 0, /*allowed=*/true, &slots);
    ASSERT_EQ(sink.videos.size(), size_t(1));
    ASSERT_TRUE(sink.videos[0].note.empty());
    ASSERT_EQ(sink.videos[0].bytes, clip);
    ASSERT_EQ(sink.body_bytes, b64.size());
  }

  // Remote `url` source -> never-open-address note + body_bytes accounted.
  {
    const std::string remote = "https://example.com/clip.mp4";
    VideoSink sink(VideoFormat::Anthropic, /*enabled=*/true);
    std::vector<VideoSlot> slots;
    sink.take(must_parse(R"({"type":"video","source":{"type":"url","url":")" + remote + R"("}})"),
              "messages[0].content[0]", 0, /*allowed=*/true, &slots);
    ASSERT_EQ(
        sink.videos[0].note,
        std::string(
            "[video left out: this server never opens an address; please send the video itself]"));
    ASSERT_EQ(sink.videos[0].raw_bytes(), size_t(0));
    ASSERT_EQ(sink.body_bytes, remote.size());
  }

  // Non-video `media_type` -> note + bytes freed + body_bytes accounted.
  for (const char* bad_mt : {"image/png", "audio/mp4", "application/octet-stream", "video/"}) {
    VideoSink sink(VideoFormat::Anthropic, /*enabled=*/true);
    std::vector<VideoSlot> slots;
    sink.take(must_parse(std::string(R"({"type":"video","source":{"type":"base64","media_type":")") +
                         bad_mt + R"(","data":")" + b64 + R"("}})"),
              "messages[0].content[0]", 0, /*allowed=*/true, &slots);
    ASSERT_EQ(sink.videos[0].note,
              std::string("[video left out: it was not sent in a form this server reads]"));
    ASSERT_EQ(sink.videos[0].raw_bytes(), size_t(0));
    ASSERT_EQ(sink.body_bytes, b64.size());
  }
}

ARCJET_TEST(video_parts_security_and_never_400_policies_preserve_body_bytes) {
  const auto clip = sample_video_bytes(128, 42);
  const std::string b64 = to_base64(clip);
  const std::string data_uri = "data:video/mp4;base64," + b64;

  // 1. External addresses (`https://`, `http://`, `file://`).
  for (const std::string addr :
       {"https://example.com/a.mp4", "http://10.0.0.1/a.mp4", "file:///etc/passwd"}) {
    VideoSink sink(VideoFormat::OpenAi, /*enabled=*/true);
    std::vector<VideoSlot> slots;
    sink.take(must_parse(R"({"type":"video_url","video_url":{"url":")" + addr + R"("}})"), "m[0]",
              0, true, &slots);
    ASSERT_EQ(
        sink.videos[0].note,
        std::string(
            "[video left out: this server never opens an address; please send the video itself]"));
    ASSERT_EQ(sink.body_bytes, addr.size());
  }

  // 2. Bad base64 (both OpenAI and Anthropic).
  {
    const std::string bad_uri = "data:video/mp4;base64,not!valid!base64";
    VideoSink oa(VideoFormat::OpenAi, /*enabled=*/true);
    std::vector<VideoSlot> slots;
    oa.take(must_parse(R"({"type":"video_url","video_url":")" + bad_uri + R"("})"), "m[0]", 0, true,
            &slots);
    ASSERT_EQ(oa.videos[0].note,
              std::string("[video left out: the video data is not valid base64]"));
    ASSERT_EQ(oa.body_bytes, bad_uri.size());

    const std::string bad_raw = "not!valid!base64";
    VideoSink an(VideoFormat::Anthropic, /*enabled=*/true);
    an.take(
        must_parse(R"({"type":"video","source":{"type":"base64","media_type":"video/mp4","data":")" +
                   bad_raw + R"("}})"),
        "m[0]", 0, true, &slots);
    ASSERT_EQ(an.videos[0].note,
              std::string("[video left out: the video data is not valid base64]"));
    ASSERT_EQ(an.body_bytes, bad_raw.size());
  }

  // 3. Empty decoded bytes.
  {
    const std::string empty_uri = "data:video/mp4;base64,";
    VideoSink sink(VideoFormat::OpenAi, /*enabled=*/true);
    std::vector<VideoSlot> slots;
    sink.take(must_parse(R"({"type":"video_url","video_url":")" + empty_uri + R"("})"), "m[0]", 0,
              true, &slots);
    ASSERT_EQ(sink.videos[0].note, std::string("[video left out: the video is empty]"));
    ASSERT_EQ(sink.body_bytes, empty_uri.size());
  }

  // 4. Oversized video (> 1 MiB exact MiB formatting, plus custom byte cap).
  {
    constexpr size_t kOneMiB = 1024u * 1024u;
    const std::vector<uint8_t> over_mib(kOneMiB + 1u, 0x5Au);
    const std::string over_uri = "data:video/mp4;base64," + to_base64(over_mib);
    VideoSink sink(VideoFormat::OpenAi, /*enabled=*/true, kOneMiB);
    std::vector<VideoSlot> slots;
    sink.take(must_parse(R"({"type":"video_url","video_url":")" + over_uri + R"("})"), "m[0]", 0,
              true, &slots);
    ASSERT_EQ(sink.videos[0].note,
              std::string("[video left out: the video is larger than the 1 MiB limit]"));
    ASSERT_EQ(sink.videos[0].raw_bytes(), size_t(0));
    ASSERT_TRUE(sink.videos[0].bytes.empty());
    ASSERT_EQ(sink.body_bytes, over_uri.size());
  }

  // 5. Video in system/developer/assistant message (`allowed = false`).
  {
    VideoSink sink(VideoFormat::OpenAi, /*enabled=*/true);
    std::vector<VideoSlot> slots;
    sink.take(must_parse(R"({"type":"video_url","video_url":")" + data_uri + R"("})"),
              "messages[0].content[0]", 0, /*allowed=*/false, &slots);
    ASSERT_EQ(
        sink.videos[0].note,
        std::string("[video left out: videos can only be in user messages and tool results]"));
    ASSERT_EQ(sink.videos[0].raw_bytes(), size_t(0));
    ASSERT_EQ(sink.body_bytes, data_uri.size());
  }

  // 6. Video switched off (`enabled = false`) across OpenAI and Anthropic formats MUST still count
  // `body_bytes` so old multi-turn chats carrying large base64 videos never fail the 16 MiB text cap.
  {
    VideoSink oa_off(VideoFormat::OpenAi, /*enabled=*/false);
    std::vector<VideoSlot> slots;
    oa_off.take(must_parse(R"({"type":"video_url","video_url":")" + data_uri + R"("})"), "m[0]", 0,
                true, &slots);
    oa_off.take(must_parse(R"({"type":"input_video","input_video":{"data":")" + b64 + R"("}})"),
                "m[1]", 0, true, &slots);
    ASSERT_EQ(oa_off.videos[0].note,
              std::string("[video left out: video is switched off on this server]"));
    ASSERT_EQ(oa_off.videos[1].note,
              std::string("[video left out: video is switched off on this server]"));
    ASSERT_EQ(oa_off.body_bytes, data_uri.size() + b64.size());

    VideoSink an_off(VideoFormat::Anthropic, /*enabled=*/false);
    std::vector<VideoSlot> an_slots;
    an_off.take(
        must_parse(R"({"type":"video","source":{"type":"base64","media_type":"video/mp4","data":")" +
                   b64 + R"("}})"),
        "m[0]", 0, true, &an_slots);
    ASSERT_EQ(an_off.videos[0].note,
              std::string("[video left out: video is switched off on this server]"));
    ASSERT_EQ(an_off.body_bytes, b64.size());
  }
}

ARCJET_TEST(video_parts_too_many_past_50_parts) {
  const std::string uri = "data:video/mp4;base64," + to_base64(sample_video_bytes(16, 1));
  const JsonValue part = must_parse(R"({"type":"video_url","video_url":")" + uri + R"("})");

  VideoSink sink(VideoFormat::OpenAi, /*enabled=*/true);
  std::vector<VideoSlot> slots;
  for (size_t i = 0; i < kMaxVideoParts; ++i) {
    sink.take(part, "m[" + std::to_string(i) + "]", i, true, &slots);
  }
  ASSERT_TRUE(!sink.too_many);
  ASSERT_EQ(sink.videos.size(), kMaxVideoParts);
  ASSERT_EQ(slots.size(), kMaxVideoParts);

  // 51st video part sets `too_many = true` and refuses to grow `videos` further.
  sink.take(part, "m[50]", 50, true, &slots);
  ASSERT_TRUE(sink.too_many);
  ASSERT_EQ(sink.videos.size(), kMaxVideoParts);
  ASSERT_EQ(slots.size(), kMaxVideoParts);
}

ARCJET_TEST(video_parts_write_notes_splicing_cache_offsets_and_stderr_summary) {
  const auto good0 = sample_video_bytes(24, 11);
  const auto good1 = sample_video_bytes(28, 22);
  const std::string good_uri0 = "data:video/mp4;base64," + to_base64(good0);
  const std::string good_uri1 = "data:video/mp4;base64," + to_base64(good1);

  VideoSink sink(VideoFormat::OpenAi, /*enabled=*/true);

  // Message 0: "Intro " + [bad0: remote] + " mid " + [good0] + [bad1: empty] + " end"
  // Offsets in "Intro  mid  end" (len 15):
  //   "Intro " = 6 bytes  -> bad0 at offset 6
  //   " mid "  = 5 bytes  -> good0 at offset 11, bad1 at offset 11
  //   " end"   = 4 bytes  -> total 15
  std::string msg0 = "Intro  mid  end";
  std::vector<VideoSlot> slots0;
  // Cache-control marks:
  //   0  -> start
  //   6  -> right before bad0 (must stay 6: mark precedes the note at the same offset!)
  //   11 -> right before good0 & bad1 (shifted by bad0.note.size() ONLY, staying before bad1's note!)
  //   15 -> end of msg0 (shifted by bad0.note.size() + bad1.note.size())
  std::vector<size_t> cc0 = {0u, 6u, 11u, 15u};

  sink.take(must_parse(R"({"type":"video_url","video_url":"https://secret.example/v0.mp4"})"),
            "messages[0].content[1]", 6u, true, &slots0);
  sink.take(must_parse(R"({"type":"video_url","video_url":")" + good_uri0 + R"("})"),
            "messages[0].content[3]", 11u, true, &slots0);
  sink.take(must_parse(R"({"type":"video_url","video_url":"data:video/mp4;base64,"})"),
            "messages[0].content[4]", 11u, true, &slots0);

  // Message 1: "Turn2: " + [bad2: bad base64] + [good1] + [bad3: system/disallowed] + [bad4: >limit]
  // So total left-out videos = 4 (tests the "3 newest + and 1 more" stderr log summary!).
  std::string msg1 = "Turn2: !";
  std::vector<VideoSlot> slots1;
  sink.take(must_parse(R"({"type":"video_url","video_url":"data:video/mp4;base64,***"})"),
            "messages[1].content[1]", 7u, true, &slots1);
  sink.take(must_parse(R"({"type":"video_url","video_url":")" + good_uri1 + R"("})"),
            "messages[1].content[2]", 7u, true, &slots1);
  sink.take(must_parse(R"({"type":"video_url","video_url":")" + good_uri0 + R"("})"),
            "messages[1].content[3]", 7u, /*allowed=*/false, &slots1);

  const std::string note0 =
      "[video left out: this server never opens an address; please send the video itself]";
  const std::string note1 = "[video left out: the video is empty]";
  const std::string note2 = "[video left out: the video data is not valid base64]";
  const std::string note3 = "[video left out: videos can only be in user messages and tool results]";

  std::string stderr_log;
  {
    arcjet_test::StderrCapture cap;
    const std::array<VideoSink::MessageRef, 2> refs = {{
        {&msg0, &slots0, &cc0},
        {&msg1, &slots1, nullptr},
    }};
    sink.write_notes(refs);
    stderr_log = cap.text();
  }

  // Exact spliced text in message 0 and message 1.
  const std::string expected_msg0 = "Intro " + note0 + " mid " + note1 + " end";
  ASSERT_EQ(msg0, expected_msg0);

  const std::string expected_msg1 = "Turn2: " + note2 + note3 + "!";
  ASSERT_EQ(msg1, expected_msg1);

  // Surviving videos compacted to {good0, good1} with remapped indices 0 and 1 at exact byte offsets.
  ASSERT_EQ(sink.videos.size(), size_t(2));
  ASSERT_EQ(sink.videos[0].bytes, good0);
  ASSERT_EQ(sink.videos[1].bytes, good1);

  ASSERT_EQ(slots0.size(), size_t(1));
  ASSERT_EQ(slots0[0].video, size_t(0));
  // good0 stood before bad1 at offset 11, so its new byte offset is after "Intro " + note0 + " mid ".
  ASSERT_EQ(slots0[0].offset, std::string("Intro ").size() + note0.size() + std::string(" mid ").size());

  ASSERT_EQ(slots1.size(), size_t(1));
  ASSERT_EQ(slots1[0].video, size_t(1));
  // good1 stood after bad2 and before bad3 at offset 7.
  ASSERT_EQ(slots1[0].offset, std::string("Turn2: ").size() + note2.size());

  // Cache-control byte offsets shifted identically to PictureSink::write_notes.
  ASSERT_EQ(cc0.size(), size_t(4));
  ASSERT_EQ(cc0[0], size_t(0));
  ASSERT_EQ(cc0[1], size_t(6));
  ASSERT_EQ(cc0[2], size_t(11) + note0.size());
  ASSERT_EQ(cc0[3], size_t(15) + note0.size() + note1.size());

  // Single summary log line naming the 3 newest left-out videos + "; and 1 more", zero user content.
  ASSERT_TRUE(stderr_log.find("[vision] videos left out: ") != std::string::npos);
  ASSERT_TRUE(stderr_log.find("messages[1].content[3]: videos can only be in user messages and tool results; "
                              "messages[1].content[1]: the video data is not valid base64; "
                              "messages[0].content[4]: the video is empty; and 1 more\n") !=
              std::string::npos);
  ASSERT_TRUE(stderr_log.find("secret.example") == std::string::npos);
  ASSERT_TRUE(stderr_log.find("Intro") == std::string::npos);

  // Defensive guard: out-of-range VideoSlot index is ignored without crashing or corrupting text.
  std::string msg_oob = "SafeText";
  std::vector<VideoSlot> slots_oob = {{4u, 999u}};
  const std::array<VideoSink::MessageRef, 1> oob_refs = {{{&msg_oob, &slots_oob, nullptr}}};
  sink.write_notes(oob_refs);
  ASSERT_EQ(msg_oob, std::string("SafeText"));
  ASSERT_TRUE(slots_oob.empty());
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
