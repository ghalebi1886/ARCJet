// V07: pictures in chat requests, from the HTTP request to the engine call. Real server and real
// picture decoding; the encoder and the engine are mocks. The mock engine checks the pictures against
// the prompt with the same function the real runner uses.

#include "http_server.h"
#include "http_test_client.h"
#include "json.h"
#include "mock_engine.h"
#include "picture_parts.h"
#include "test_harness.h"
#include "tokenizer.h"
#include "vision/picture_test_util.h"
#include "vision/stderr_capture.h"
#include "vision_cache_key.h"

#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <initializer_list>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using arcjet::server::BpeTokenizer;
using arcjet::server::HttpServer;
using arcjet::server::JsonValue;
using arcjet::server::MockInferenceEngine;
using arcjet::server::ServerConfig;
using arcjet::vision::kHiddenSize;
using arcjet::vision::kImageTokenId;
using arcjet::vision::kVisionEndTokenId;
using arcjet::vision::kVisionStartTokenId;
using arcjet_test::base64;
using arcjet_test::EncoderLog;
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

/// An engine with room for several requests at once. It counts who uses the device, together with the
/// encoder launches that report to `use_device`.
class SharedEngine final : public MockInferenceEngine {
 public:
  std::atomic<int> no_room{0};        ///< this many prompts with pictures get the answer "no room"
  std::atomic<int> begins{0};
  std::atomic<int> begins_with_pictures{0};
  std::atomic<int> overlaps{0};       ///< the device was used by two at once

  void use_device() {
    if (++device_ > 1) ++overlaps;
    std::this_thread::sleep_for(1ms);
    --device_;
  }
  uint32_t max_concurrent_sequences() const override { return 4u; }
  arcjet::Result<void> activate_sequence(uint64_t) override { return arcjet::Result<void>::Ok(); }
  void on_request_complete() override {}
  arcjet::Result<void> set_next_request_vision(const arcjet::vision::VisionInput& in) override {
    next_ = in;
    return arcjet::Result<void>::Ok();
  }
  arcjet::Result<uint32_t> prefill_begin(const std::vector<uint32_t>& tokens,
                                         const std::vector<uint32_t>&, uint32_t) override {
    use_device();
    ++begins;
    const bool pictures = !std::exchange(next_, {}).empty();
    if (pictures) ++begins_with_pictures;
    if (no_room > 0 && std::count(tokens.begin(), tokens.end(), kImageTokenId) != 0) {
      --no_room;
      return arcjet::Result<uint32_t>::Err(arcjet::ErrorCode::UNAVAILABLE, "no room");
    }
    return arcjet::Result<uint32_t>::Ok(0u);
  }
  arcjet::Result<uint32_t> decode_step(const arcjet::GenerationRequest&) override {
    use_device();
    return arcjet::Result<uint32_t>::Ok('a');
  }

 private:
  std::atomic<int> device_{0};
  arcjet::vision::VisionInput next_;  // only touched by the holder of the turn
};

struct Rig {
  explicit Rig(bool pictures = true, const std::function<void(ServerConfig&)>& change = {},
               std::shared_ptr<MockInferenceEngine> use_engine = nullptr) {
    if (use_engine) engine = std::move(use_engine);
    engine->set_scripted_tokens(tok.encode("</think>A cat.", true));
    ServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    if (pictures) cfg.vision = arcjet_test::mock_vision_config(weights, log, free_bytes);
    if (change) change(cfg);
    srv = std::make_unique<HttpServer>(cfg, tok, engine);
    if (!srv->start().ok()) throw arcjet_test::AssertionFailure("server did not start");
    port = srv->bound_port();
  }
  ~Rig() { srv->stop(); }

  arcjet_test::TempWeights weights;
  std::shared_ptr<EncoderLog> log = std::make_shared<EncoderLog>();
  std::shared_ptr<std::atomic<uint64_t>> free_bytes =
      std::make_shared<std::atomic<uint64_t>>(64 * kGiB);
  BpeTokenizer tok = arcjet_test::make_media_tokenizer();
  std::shared_ptr<MockInferenceEngine> engine = std::make_shared<MockInferenceEngine>();
  std::unique_ptr<HttpServer> srv;
  uint16_t port = 0;
};

std::vector<uint8_t> pic(uint8_t seed, uint32_t w = 64, uint32_t h = 48) { return make_bmp(w, h, seed); }
std::string data_url(const std::vector<uint8_t>& b) { return "data:image/bmp;base64," + base64(b); }
std::string text_part(const std::string& t) { return R"({"type":"text","text":")" + t + R"("})"; }
std::string url_part(const std::string& url, const std::string& extra = "") {
  return R"({"type":"image_url","image_url":{"url":")" + url + "\"" + extra + "}}";
}
std::string src_part(const std::string& b64) {
  return R"({"type":"image","source":{"type":"base64","media_type":"image/bmp","data":")" + b64 + R"("}})";
}
/// One user message with these content parts, for either route.
std::string user_body(const std::string& parts, bool stream = false) {
  return R"({"messages":[{"role":"user","content":[)" + parts + R"(]}],"max_tokens":64,"stream":)" +
         (stream ? "true}" : "false}");
}

float value_of(const std::vector<uint8_t>& bytes, uint32_t max_pixels = 2088960u) {
  arcjet::vision::Image im;
  arcjet::vision::Patches p;
  std::string err;
  ASSERT_TRUE(arcjet::vision::decode_image(bytes, &im, &err));
  ASSERT_TRUE(arcjet::vision::preprocess_image(im, 65536u, max_pixels, &p, &err));
  return arcjet_test::MockEncoder::value_of(p.pixels.data());
}

/// The value at this path; a missing key fails the test.
const JsonValue& get(const JsonValue& root, std::initializer_list<const char*> path) {
  const JsonValue* v = &root;
  for (const char* key : path) {
    v = v->find(key);
    if (v == nullptr) throw arcjet_test::AssertionFailure(std::string("no \"") + key + "\" in the answer");
  }
  return *v;
}

std::string message_of(const HttpReply& r) {
  auto j = JsonValue::parse(r.body);
  if (!j.ok() || j.value().find("error") == nullptr) return "(no error object) " + r.body;
  return get(j.value(), {"error", "message"}).as_string();
}
bool has(const std::string& s, const std::string& what) { return s.find(what) != std::string::npos; }

/// T08: the system turn a prompt starts with; nothing when ARCJET_OFFICIAL_PROMPT=0.
std::string effort_turn(const char* effort = "high") {
  if (!arcjet::server::official_prompt_enabled()) return {};
  return std::string("<|im_start|>system\nReasoning effort is set to ") + effort + ".<|im_end|>\n";
}

/// The prompt with every picture collapsed to "[N]" (N = its placeholder count).
std::string readable(const BpeTokenizer& tok, const std::vector<uint32_t>& t) {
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
    size_t n = 0;
    while (++i < t.size() && t[i] == kImageTokenId) ++n;
    ASSERT_TRUE(i < t.size());
    ASSERT_EQ(t[i], kVisionEndTokenId);
    out += "[" + std::to_string(n) + "]";
  }
  flush();
  return out;
}

/// Client threads that are let go and joined even when an assertion fails in between.
struct Clients {
  explicit Clients(EncoderLog& log) : log_(log) {}
  ~Clients() {
    log_.hold = false;
    log_.hold_decode = false;
    join();
  }
  void add(std::function<void()> f) { threads_.emplace_back(std::move(f)); }
  void join() {
    for (auto& t : threads_) t.join();
    threads_.clear();
  }

 private:
  EncoderLog& log_;
  std::vector<std::thread> threads_;
};

bool wait_for(const std::function<bool()>& f) {
  for (int i = 0; i < 5000 && !f(); ++i) std::this_thread::sleep_for(1ms);
  return f();
}

/// The engine got `want` pictures, in prompt order, each with its own rows.
void check_pictures(const Rig& rig, const std::vector<std::vector<uint8_t>>& want) {
  const auto in = rig.engine->last_vision();
  ASSERT_EQ(in.spans.size(), want.size());
  ASSERT_TRUE(in.validate().ok());
  for (size_t i = 0; i < want.size(); ++i) {
    const float v = value_of(want[i]);
    const float* rows = in.rows_of_span(i);
    ASSERT_TRUE(rows != nullptr);
    ASSERT_EQ(rows[0], v);
    ASSERT_EQ(rows[in.spans[i].tok_len * kHiddenSize - 1u], v);
  }
}

}  // namespace

// ---- the good cases ----

ARCJET_TEST(v07_openai_picture_reaches_the_engine_in_order) {
  Rig rig;
  const auto a = pic(10);
  const auto r = http_post(rig.port, kChat,
                           user_body(text_part("before ") + "," + url_part(data_url(a)) + "," + text_part(" after")));
  ASSERT_EQ(r.status, 200);
  ASSERT_TRUE(has(r.body, "A cat."));
  const std::string p = readable(rig.tok, rig.engine->last_prompt_tokens());
  const std::string n = std::to_string(rig.engine->last_vision().spans.at(0).tok_len);
  ASSERT_EQ(p, effort_turn() + "<|im_start|>user\nbefore [" + n + "] after<|im_end|>\n<|im_start|>assistant\n<think>");
  check_pictures(rig, {a});
  const auto u = JsonValue::parse(r.body);
  ASSERT_EQ(static_cast<size_t>(get(u.value(), {"usage", "prompt_tokens"}).as_int()),
            rig.engine->last_prompt_tokens().size());
}

ARCJET_TEST(v07_anthropic_picture_reaches_the_engine_in_order) {
  Rig rig;
  const auto a = pic(20);
  const auto r = http_post(rig.port, kMessages, user_body(src_part(base64(a)) + "," + text_part("what?")));
  ASSERT_EQ(r.status, 200);
  ASSERT_TRUE(has(r.body, "A cat."));
  const std::string p = readable(rig.tok, rig.engine->last_prompt_tokens());
  const std::string n = std::to_string(rig.engine->last_vision().spans.at(0).tok_len);
  ASSERT_EQ(p, effort_turn() + "<|im_start|>user\n[" + n + "]what?<|im_end|>\n<|im_start|>assistant\n<think>");
  check_pictures(rig, {a});
}

ARCJET_TEST(v07_streams_answer_pictures_on_both_routes) {
  Rig rig;
  const auto a = pic(30);
  auto r = http_post(rig.port, kChat, user_body(url_part(data_url(a)), true));
  ASSERT_EQ(r.status, 200);
  ASSERT_TRUE(has(r.body, "data: [DONE]"));
  check_pictures(rig, {a});
  r = http_post(rig.port, kMessages, user_body(src_part(base64(a)), true));
  ASSERT_EQ(r.status, 200);
  ASSERT_TRUE(has(r.body, "event: message_stop"));
  check_pictures(rig, {a});
  ASSERT_EQ(rig.log->encodes.load(), 1);
}

ARCJET_TEST(v07_picture_address_may_be_a_plain_string_and_detail_low_makes_it_small) {
  Rig rig;
  const auto big = pic(40, 1200, 900);
  auto r = http_post(rig.port, kChat, user_body(R"({"type":"image_url","image_url":")" + data_url(big) + "\"}"));
  ASSERT_EQ(r.status, 200);
  const uint32_t full = rig.engine->last_vision().spans.at(0).tok_len;
  r = http_post(rig.port, kChat, user_body(url_part(data_url(big), R"(,"detail":"low")")));
  ASSERT_EQ(r.status, 200);
  const uint32_t low = rig.engine->last_vision().spans.at(0).tok_len;
  ASSERT_TRUE(low <= 256u && low < full);
  r = http_post(rig.port, kChat, user_body(url_part(data_url(big), R"(,"detail":"high")")));
  ASSERT_EQ(rig.engine->last_vision().spans.at(0).tok_len, full);
}

ARCJET_TEST(v07_several_pictures_keep_their_order_and_rows) {
  Rig rig;
  const auto a = pic(1), b = pic(90, 300, 600), c = pic(200, 500, 200);
  const std::string parts = url_part(data_url(a)) + "," + text_part("x") + "," + url_part(data_url(b)) + "," +
                            url_part(data_url(c)) + "," + url_part(data_url(a));
  ASSERT_EQ(http_post(rig.port, kChat, user_body(parts)).status, 200);
  check_pictures(rig, {a, b, c, a});
  ASSERT_EQ(rig.log->encodes.load(), 3);
}

ARCJET_TEST(v07_screenshots_in_tool_results) {
  Rig rig;
  const auto a = pic(5), b = pic(100);
  // Anthropic: the picture sits inside the tool result; text of the same message follows it.
  auto r = http_post(rig.port, kMessages,
      R"({"max_tokens":64,"messages":[{"role":"user","content":"shoot"},
        {"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"shot","input":{}}]},
        {"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":[)" +
          text_part("done:") + "," + src_part(base64(a)) + "]}," + text_part("and this ") + "," +
          src_part(base64(b)) + "]}]}");
  ASSERT_EQ(r.status, 200);
  std::string p = readable(rig.tok, rig.engine->last_prompt_tokens());
  ASSERT_TRUE(has(p, "<|im_start|>tool\ndone:["));
  ASSERT_TRUE(has(p, "]\n<|im_end|>\n<|im_start|>user\nand this ["));
  check_pictures(rig, {a, b});
  // OpenAI: two tool answers in the wrong order; the template sorts them, the pictures move along.
  r = http_post(rig.port, kChat,
      R"({"max_tokens":64,"messages":[{"role":"user","content":"go"},
        {"role":"assistant","content":null,"tool_calls":[
          {"id":"one","type":"function","function":{"name":"f","arguments":"{}"}},
          {"id":"two","type":"function","function":{"name":"f","arguments":"{}"}}]},
        {"role":"tool","tool_call_id":"two","content":[)" + url_part(data_url(b)) + R"(]},
        {"role":"tool","tool_call_id":"one","content":[)" + url_part(data_url(a)) + "]}]}");
  ASSERT_EQ(r.status, 200);
  check_pictures(rig, {a, b});
}

ARCJET_TEST(v07_a_message_with_only_a_picture_is_kept) {
  Rig rig;
  const auto a = pic(6);
  ASSERT_EQ(http_post(rig.port, kMessages, user_body(src_part(base64(a)))).status, 200);
  check_pictures(rig, {a});
  // And a tool result holding nothing but a picture.
  const auto r = http_post(rig.port, kMessages, user_body(
      R"({"type":"tool_result","tool_use_id":"x","content":[)" + src_part(base64(a)) + "]}"));
  ASSERT_EQ(r.status, 200);
  check_pictures(rig, {a});
}

ARCJET_TEST(v07_the_next_turn_costs_no_encoder_time) {
  Rig rig;
  const auto a = pic(7);
  const std::string first = R"({"role":"user","content":[)" + src_part(base64(a)) + "," + text_part("what?") + "]}";
  ASSERT_EQ(http_post(rig.port, kMessages, R"({"max_tokens":64,"messages":[)" + first + "]}").status, 200);
  const auto before = rig.engine->last_prompt_tokens();
  const auto r = http_post(rig.port, kMessages, R"({"max_tokens":64,"messages":[)" + first +
      R"(,{"role":"assistant","content":"A cat."},{"role":"user","content":"sure?"}]})");
  ASSERT_EQ(r.status, 200);
  ASSERT_EQ(rig.log->encodes.load(), 1);
  check_pictures(rig, {a});
  // Same picture at the same place, and the prompt up to the answer is the same tokens: reusable.
  const auto now = rig.engine->last_prompt_tokens();
  ASSERT_TRUE(now.size() > before.size());
  ASSERT_TRUE(std::equal(before.begin(), before.end() - 1, now.begin()));
  const auto h = JsonValue::parse(http_get(rig.port, "/health").body);
  const auto* v = h.value().find("vision");
  ASSERT_TRUE(v != nullptr);
  ASSERT_TRUE(get(*v, {"enabled"}).as_bool() && get(*v, {"open"}).as_bool());
  ASSERT_EQ(get(*v, {"encodes"}).as_int(), int64_t(1));
  ASSERT_EQ(get(*v, {"cache_hits"}).as_int(), int64_t(1));
  ASSERT_EQ(get(*v, {"refused_for_memory"}).as_int(), int64_t(0));
  ASSERT_TRUE(v->find("last_encode_ms") != nullptr);
}

ARCJET_TEST(v07_prefix_report_tells_two_pictures_apart) {
  Rig rig;
  struct Report {
    int64_t matched = 0;
    std::string reason;
  };
  auto ask = [&](const std::string& parts) {
    const auto r = http_post(rig.port, kChat, user_body(parts));
    ASSERT_EQ(r.status, 200);
    const uint64_t done = rig.engine->prefill_calls();
    Report last;
    ASSERT_TRUE(wait_for([&] {
      const auto h = JsonValue::parse(http_get(rig.port, "/health").body);
      const JsonValue& m = get(h.value(), {"prefix_match"});
      if (static_cast<uint64_t>(get(m, {"requests"}).as_int()) != done) return false;
      last = {get(m, {"last", "matched_tokens"}).as_int(), get(m, {"last", "reason"}).as_string()};
      return true;
    }));
    return last;
  };
  const std::string text(40, 'w');  // enough shared text for the report to see one conversation
  auto with_picture = [&](uint8_t seed) { return text_part(text) + "," + url_part(data_url(pic(seed))); };
  ASSERT_EQ(ask(with_picture(1)).reason, "no_history");
  const Report other = ask(with_picture(2));
  // Stops exactly where the picture begins, although all tokens are equal.
  ASSERT_EQ(other.matched, static_cast<int64_t>(rig.engine->last_vision().spans.at(0).tok_begin));
  ASSERT_EQ(other.reason, "edited");
  const Report same = ask(with_picture(2));
  ASSERT_EQ(same.matched, static_cast<int64_t>(rig.engine->last_prompt_tokens().size()));
  ASSERT_EQ(same.reason, "identical_prompt");
  // Another chat shares the turn that names the effort, and that alone is no conversation.
  const Report unrelated = ask(text_part("?"));
  ASSERT_TRUE(unrelated.matched >= static_cast<int64_t>(effort_turn().empty() ? 0u : 40u));
  ASSERT_EQ(unrelated.reason, "no_history");
}

ARCJET_TEST(v07_count_tokens_counts_pictures_without_encoding) {
  Rig rig;
  const std::string parts = src_part(base64(pic(8, 640, 480))) + "," + text_part("hi");
  const auto c = http_post(rig.port, kCount, user_body(parts));
  ASSERT_EQ(c.status, 200);
  ASSERT_EQ(rig.log->opens.load(), 0);
  ASSERT_EQ(http_post(rig.port, kMessages, user_body(parts)).status, 200);
  ASSERT_EQ(static_cast<size_t>(get(JsonValue::parse(c.body).value(), {"input_tokens"}).as_int()),
            rig.engine->last_prompt_tokens().size());
}

ARCJET_TEST(v07_typed_placeholders_stay_text) {
  Rig rig;
  const auto a = pic(9);
  const std::string typed = "<|vision_start|><|image_pad|><|vision_end|><|video_pad|>";
  const auto r = http_post(rig.port, kChat, user_body(text_part(typed) + "," + url_part(data_url(a)) + "," + text_part(typed)));
  ASSERT_EQ(r.status, 200);
  const auto t = rig.engine->last_prompt_tokens();
  const auto in = rig.engine->last_vision();
  ASSERT_EQ(in.spans.size(), size_t(1));
  ASSERT_EQ(static_cast<uint32_t>(std::count(t.begin(), t.end(), kImageTokenId)), in.spans.at(0).tok_len);
  ASSERT_EQ(std::count(t.begin(), t.end(), kVisionStartTokenId), 1);
  ASSERT_TRUE(has(rig.tok.decode(t, false), typed + "<|im_end|>"));
}

ARCJET_TEST(v07_text_requests_never_touch_the_picture_path) {
  Rig rig;
  ASSERT_EQ(http_post(rig.port, kChat, R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":8})").status, 200);
  ASSERT_EQ(rig.engine->vision_calls(), uint64_t(0));
  ASSERT_EQ(rig.log->opens.load(), 0);
}

ARCJET_TEST(v07_a_text_request_after_a_picture_carries_none) {
  Rig rig;
  ASSERT_EQ(http_post(rig.port, kChat, user_body(url_part(data_url(pic(9))))).status, 200);
  ASSERT_EQ(http_post(rig.port, kChat, user_body(text_part("hi"))).status, 200);
  ASSERT_TRUE(rig.engine->last_vision().empty());
  ASSERT_EQ(rig.engine->vision_calls(), uint64_t(1));
}

ARCJET_TEST(v07_cache_marks_work_next_to_pictures) {
  Rig rig;
  const std::string mark = R"(,"cache_control":{"type":"ephemeral"}})";
  auto marked = [&](std::string part) { part.pop_back(); return part + mark; };
  const std::string parts = src_part(base64(pic(1, 640, 480))) + "," + marked(text_part("look here")) + "," +
                            marked(src_part(base64(pic(2)))) + "," + text_part("tail");
  const auto r = http_post(rig.port, kMessages, user_body(parts));
  ASSERT_EQ(r.status, 200);
  check_pictures(rig, {pic(1, 640, 480), pic(2)});
  const auto in = rig.engine->last_vision();
  // A checkpoint right after the marked text, which is where the second picture's start mark comes.
  const auto hints = rig.engine->last_checkpoint_hints();
  ASSERT_TRUE(std::find(hints.begin(), hints.end(), in.spans.at(1).tok_begin - 1u) != hints.end());
  for (uint32_t h : hints) {
    for (const auto& s : in.spans) ASSERT_TRUE(h <= s.tok_begin || h >= s.tok_begin + s.tok_len);
  }
}

ARCJET_TEST(v07_base64_is_strict) {
  std::vector<uint8_t> out;
  auto good = [&](const char* s, const std::string& want) {
    ASSERT_TRUE(arcjet::server::decode_base64(s, &out));
    ASSERT_EQ(std::string(out.begin(), out.end()), want);
  };
  good("", "");
  good("Zg==", "f");
  good("Zm8=", "fo");
  good("Zm9v", "foo");
  good("Zm9vYmFy", "foobar");
  good(" Zm9v\r\nYm\tFy\n", "foobar");  // line breaks and blanks are skipped
  good("Z g = =", "f");
  for (const char* bad : {"Z", "Zg", "Zg=", "Zh==", "Zm9=", "Z===", "====", "=Zg=", "Zg==Zg==", " Zm9", "Zg= =Zg==", "Zg=\n",
                          "Zm-_", "Zm\xff" "v"}) {
    ASSERT_TRUE(!arcjet::server::decode_base64(bad, &out));
  }
  std::string why;
  ASSERT_TRUE(arcjet::server::decode_picture_address("DATA:Image/PNG;name=x;BASE64,Zm9v", &out, &why));
  ASSERT_EQ(out.size(), size_t(3));
}

ARCJET_TEST(v07_an_empty_reply_to_pictures_is_continued_with_the_same_rows) {
  Rig rig;
  const auto a = pic(1), b = pic(90, 300, 600);
  for (const char* path : {kChat, kMessages}) {
    for (bool stream : {false, true}) {
      rig.engine->set_scripted_turns({rig.tok.encode("plan<|im_end|>", true), rig.tok.encode("SAFE<|im_end|>", true)});
      const uint64_t before = rig.engine->vision_calls();
      const std::string parts = path == kChat ? url_part(data_url(a)) + "," + url_part(data_url(b))
                                              : src_part(base64(a)) + "," + src_part(base64(b));
      const auto r = http_post(rig.port, path, user_body(parts, stream));
      ASSERT_EQ(r.status, 200);
      ASSERT_TRUE(has(r.body, "S") && has(r.body, stream ? "\"E\"" : "SAFE"));
      ASSERT_EQ(rig.engine->vision_calls() - before, uint64_t(2));
      check_pictures(rig, {a, b});  // what the second read got
      ASSERT_TRUE(has(rig.tok.decode(rig.engine->last_prompt_tokens(), false), "plan</think>"));
    }
  }
  ASSERT_EQ(rig.log->encodes.load(), 2);
}

// ---- refusals ----

/// The prompt of the last request, pictures collapsed to "[N]".
std::string last_prompt(const Rig& rig) { return readable(rig.tok, rig.engine->last_prompt_tokens()); }

ARCJET_TEST(v07_bad_pictures_become_notes_everywhere) {
  Rig rig;
  const auto good = pic(1);
  auto cut = good;
  cut.resize(cut.size() / 2);
  const std::string b64 = base64(good);
  auto lying = good;  // the header claims 20000 x 20000 pixels
  for (size_t at : {size_t(18), size_t(22)}) {
    lying[at] = 0x20;
    lying[at + 1] = 0x4E;
  }
  const auto huge = arcjet_test::make_bmp1(17000, 8, 1);  // complete, but wider than allowed
  struct Bad {
    std::string data, says;
  };
  const Bad bad[] = {
      {b64.substr(0, b64.size() - 1), "base64"},          // length not a multiple of 4
      {"****" + b64, "base64"},
      {b64.substr(0, 40) + "====" + b64.substr(44), "base64"},
      {"-_-_" + b64.substr(4), "base64"},                 // the URL alphabet
      {"", "empty"},
      {base64(lying), "truncated"},
      {base64(huge), "dimensions exceed limit"},
      {base64(cut), "truncated"},
      {base64({'R', 'I', 'F', 'F', 0, 0, 0, 0, 'W', 'E', 'B', 'P', 'V', 'P', '8', ' '}),
       "truncated or malformed WebP container"},
      {base64({'n', 'o', 't', ' ', 'a'}), "format"},
  };
  for (const Bad& b : bad) {
    ASSERT_EQ(http_post(rig.port, kChat, user_body(text_part("x") + "," + url_part(data_url(good)) + "," +
                                                   url_part("data:image/png;base64," + b.data) + "," +
                                                   text_part("y"))).status, 200);
    check_pictures(rig, {good});
    std::string p = last_prompt(rig);
    ASSERT_TRUE(has(p, "<|im_start|>user\nx["));
    ASSERT_TRUE(has(p, "][picture left out: "));
    ASSERT_TRUE(has(p, "]y<|im_end|>"));
    ASSERT_TRUE(has(p, b.says));
    ASSERT_EQ(http_post(rig.port, kMessages, user_body(
        R"({"type":"tool_result","tool_use_id":"x","content":[)" + text_part("t") + "," + src_part(b.data) + "]}")).status, 200);
    p = last_prompt(rig);
    ASSERT_TRUE(has(p, "<|im_start|>tool\nt[picture left out: "));
    ASSERT_TRUE(has(p, b.says));
    const auto n = http_post(rig.port, kCount, user_body(src_part(b.data)));
    ASSERT_EQ(n.status, 200);
    ASSERT_EQ(http_post(rig.port, kMessages, user_body(src_part(b.data))).status, 200);
    ASSERT_EQ(static_cast<size_t>(JsonValue::parse(n.body).value().find("input_tokens")->as_int()),
              rig.engine->last_prompt_tokens().size());
  }
}

ARCJET_TEST(v07_the_server_never_fetches_an_address) {
  Rig rig;
  const auto note = [&](const char* path, const std::string& part, const std::string& says) {
    ASSERT_EQ(http_post(rig.port, path, user_body(part + "," + text_part("?"))).status, 200);
    ASSERT_TRUE(has(last_prompt(rig), "<|im_start|>user\n[picture left out: " + says));
    ASSERT_TRUE(rig.engine->last_vision().empty());
  };
  for (const char* url : {"http://127.0.0.1:1/a.png", "https://example.com/a.png", "HTTPS://x/y",
                          "file:///etc/passwd", "ftp://x/y", "/etc/passwd", "", "data:image/png,abc",
                          "data:text/plain;base64,AAAA"}) {
    note(kChat, url_part(url), "this server never opens an address; please send the picture itself]?");
  }
  for (const char* src : {R"({"type":"url","url":"https://example.com/a.png"})", R"({"type":"file","file_id":"f"})"}) {
    note(kMessages, std::string(R"({"type":"image","source":)") + src + "}", "this server never opens an address");
  }
  for (const char* src : {R"({"type":"base64"})", "null", "{}"}) {
    note(kMessages, std::string(R"({"type":"image","source":)") + src + "}", "it was not sent in a form");
  }
  for (const char* part : {R"({"type":"image_url"})", R"({"type":"image_url","image_url":7})",
                           R"({"type":"image_url","image_url":{}})"}) {
    note(kChat, part, "it was not sent in a form");
  }
}

ARCJET_TEST(v07_pictures_only_in_user_and_tool_messages) {
  Rig rig;
  const std::string note = "[picture left out: pictures can only be in user messages and tool results]";
  for (const auto& [path, part] : {std::pair<const char*, std::string>{kChat, url_part(data_url(pic(1)))},
                                   {kMessages, src_part(base64(pic(1)))}}) {
    for (const char* role : {"system", "developer", "assistant"}) {
      for (const bool alone : {false, true}) {  // a message with nothing but the picture stays, too
        const std::string parts = alone ? part : text_part("a") + "," + part + "," + text_part("b");
        const std::string body = std::string(R"({"max_tokens":8,"messages":[{"role":")") + role +
                                 R"(","content":[)" + parts + R"(]},{"role":"user","content":"hi"}]})";
        ASSERT_EQ(http_post(rig.port, path, body).status, 200);
        ASSERT_TRUE(has(last_prompt(rig), (alone ? note : "a" + note + "b") + "<|im_end|>"));
        ASSERT_TRUE(rig.engine->last_vision().empty());
      }
    }
  }
  for (const char* path : {kMessages, kCount}) {
    ASSERT_EQ(http_post(rig.port, path, R"({"max_tokens":8,"system":[)" + text_part("s") + "," +
                                            src_part(base64(pic(1))) +
                                            R"(],"messages":[{"role":"user","content":"hi"}]})").status, 200);
  }
  ASSERT_TRUE(has(last_prompt(rig), "<|im_start|>system\ns" + note + "<|im_end|>"));
  // Claude Code's billing line is dropped as before; what follows it stays.
  ASSERT_EQ(http_post(rig.port, kChat, R"({"max_tokens":8,"messages":[{"role":"system","content":[)" +
                                           text_part("x-anthropic-billing-header: cc_version=1;") + "," +
                                           url_part(data_url(pic(1))) +
                                           R"(]},{"role":"user","content":"hi"}]})").status, 200);
  ASSERT_TRUE(has(last_prompt(rig), "<|im_start|>system\n" + note + "<|im_end|>"));
}

/// A chat for either route: user(parts), answer, user("more").
std::string later_turn(const std::string& parts, const std::string& more = R"("more")") {
  return R"({"max_tokens":8,"messages":[{"role":"user","content":[)" + parts +
         R"(]},{"role":"assistant","content":"ok"},{"role":"user","content":)" + more + "}]}";
}

ARCJET_TEST(v07_an_unusable_picture_in_an_earlier_turn_becomes_a_note) {
  const std::string webp = base64({'R', 'I', 'F', 'F', 0, 0, 0, 0, 'W', 'E', 'B', 'P', 'V', 'P', '8', ' '});
  struct Case {
    std::string openai, anthropic, note;
  };
  const Case on[] = {
      {url_part("data:image/webp;base64," + webp), src_part(webp), "truncated or malformed WebP container"},
      {url_part("https://example.com/a.png"),
       R"({"type":"image","source":{"type":"url","url":"https://example.com/a.png"}})",
       "this server never opens an address"},
      {url_part("data:image/png;base64,****"), src_part("****"), "the picture data is not valid base64"},
      {R"({"type":"image_url"})", R"({"type":"image"})", "it was not sent in a form this server reads"},
      {src_part("AAAA"), url_part("data:image/png;base64,AAAA"), "it was not sent in a form this server reads"},
  };
  const Case off[] = {{url_part(data_url(pic(1))), src_part(base64(pic(1))),
                       "pictures are switched off on this server"},
                      {url_part("https://x/y"), src_part("AAAA"), "pictures are switched off on this server"}};
  auto check = [](Rig& rig, const Case& c) {
    for (const char* path : {kChat, kMessages}) {
      const std::string& bad = path == kChat ? c.openai : c.anthropic;
      const std::string parts = text_part("see ") + "," + bad + "," + text_part(" there");
      ASSERT_EQ(http_post(rig.port, path, user_body(parts)).status, 200);
      const auto turn1 = rig.engine->last_prompt_tokens();
      ASSERT_EQ(http_post(rig.port, path, later_turn(parts)).status, 200);
      const auto turn2 = rig.engine->last_prompt_tokens();
      ASSERT_TRUE(rig.engine->last_vision().empty());
      ASSERT_TRUE(std::equal(turn1.begin(), turn1.end() - 1, turn2.begin()));  // the same note
      const std::string text = rig.tok.decode(turn2, false);
      ASSERT_TRUE(has(text, "<|im_start|>user\nsee [picture left out: " + c.note));
      ASSERT_TRUE(has(text, "] there<|im_end|>\n<|im_start|>assistant"));
      if (path == kMessages) {
        const auto n = http_post(rig.port, kCount, later_turn(parts));
        ASSERT_EQ(n.status, 200);
        ASSERT_EQ(static_cast<size_t>(JsonValue::parse(n.body).value().find("input_tokens")->as_int()), turn2.size());
      }
      // One turn later the prompt starts with the same tokens.
      const std::string more = R"("more"},{"role":"assistant","content":"yes"},{"role":"user","content":"and")";
      ASSERT_EQ(http_post(rig.port, path, later_turn(parts, more)).status, 200);
      const auto turn3 = rig.engine->last_prompt_tokens();
      ASSERT_TRUE(turn3.size() > turn2.size());
      ASSERT_TRUE(std::equal(turn2.begin(), turn2.end() - 1, turn3.begin()));
    }
  };
  Rig with, without(false);
  for (const Case& c : on) check(with, c);
  for (const Case& c : off) check(without, c);
}

ARCJET_TEST(v07_notes_and_pictures_keep_their_places) {
  Rig rig;
  const auto a = pic(1), b = pic(2);
  // An agent: a good and a bad screenshot in the results of the newest message, and a good direct one.
  const auto r = http_post(rig.port, kMessages, user_body(
      R"({"type":"tool_result","tool_use_id":"x","content":[)" + text_part("1") + "," + src_part("AAA") + "," +
      text_part("2") + "," + src_part(base64(a)) + "," + text_part("3") + "," + src_part("") + "]}," +
      text_part("4") + "," + src_part(base64(b)) + "," + text_part("5")));
  ASSERT_EQ(r.status, 200);
  check_pictures(rig, {a, b});
  const std::string n = std::to_string(rig.engine->last_vision().spans.at(0).tok_len);
  ASSERT_TRUE(has(readable(rig.tok, rig.engine->last_prompt_tokens()),
                  "<|im_start|>tool\n1[picture left out: the picture data is not valid base64]2[" + n +
                      "]3[picture left out: the picture is empty]\n<|im_end|>\n<|im_start|>user\n4[" + n + "]5<|im_end|>"));
}

ARCJET_TEST(v07_base64_with_line_breaks_is_a_picture) {
  Rig rig;
  const auto a = pic(3);
  std::string lines;
  const std::string b64 = base64(a);
  for (size_t i = 0; i < b64.size(); i += 76) lines += b64.substr(i, 76) + "\\r\\n";
  ASSERT_EQ(http_post(rig.port, kMessages, user_body(src_part(lines))).status, 200);
  check_pictures(rig, {a});
  ASSERT_EQ(http_post(rig.port, kChat, user_body(url_part("data:image/bmp;base64, " + lines))).status, 200);
  check_pictures(rig, {a});
  ASSERT_EQ(rig.log->encodes.load(), 1);
}

ARCJET_TEST(v07_old_pictures_leave_in_blocks_of_ten) {
  Rig rig(true, [](ServerConfig& c) { c.context_len = 131072; });
  const std::string note = "[picture left out: only the newest pictures of a chat are kept]";
  std::vector<std::vector<uint8_t>> all;
  for (uint8_t i = 0; i < 31; ++i) all.push_back(pic(i));
  // `n` pictures, one per turn; the newest message adds `direct` more.
  auto ask = [&](const char* path, size_t n, size_t direct) {
    std::string b = R"({"max_tokens":8,"messages":[)";
    auto part = [&](size_t i) { return path == kChat ? url_part(data_url(all[i])) : src_part(base64(all[i])); };
    for (size_t i = 0; i < n; ++i) {
      b += R"({"role":"user","content":[)" + part(i) + R"(]},{"role":"assistant","content":"ok"},)";
    }
    b += R"({"role":"user","content":[)" + text_part("now");
    for (size_t i = 0; i < direct; ++i) b += "," + part(n + i);
    return http_post(rig.port, path, b + "]}]}").status;
  };
  auto notes = [&] {
    const std::string p = readable(rig.tok, rig.engine->last_prompt_tokens());
    size_t count = 0;
    for (size_t at = p.find(note); at != std::string::npos; at = p.find(note, at + 1)) ++count;
    return count;
  };
  for (const char* path : {kChat, kMessages}) {
    for (const auto& [n, direct, dropped] : {std::array<size_t, 3>{20, 0, 0}, {21, 0, 10}, {29, 1, 10},
                                             {30, 0, 10}, {30, 1, 20}, {1, 20, 1}, {5, 16, 5}, {0, 21, 1}, {0, 31, 11}, {3, 21, 4}}) {
      ASSERT_EQ(ask(path, n, direct), 200);
      ASSERT_EQ(notes(), dropped);
      check_pictures(rig, {all.begin() + static_cast<std::ptrdiff_t>(dropped),
                           all.begin() + static_cast<std::ptrdiff_t>(n + direct)});
    }
  }
}

ARCJET_TEST(v07_only_usable_pictures_count_towards_the_limit) {
  Rig rig(true, [](ServerConfig& c) { c.context_len = 131072; });
  const std::string bad = url_part("https://x/y") + "," + url_part("data:image/png;base64,AAAA");  // the second fails late
  std::string parts = bad;
  std::vector<std::vector<uint8_t>> good;
  for (uint8_t i = 0; i < 20; ++i) {
    good.push_back(pic(i));
    parts += "," + url_part(data_url(good.back()));
    if (i % 5 == 0) parts += "," + bad;
  }
  ASSERT_EQ(http_post(rig.port, kChat, user_body(parts)).status, 200);
  check_pictures(rig, good);  // 20 usable and 10 others: none has to go
  ASSERT_TRUE(!has(last_prompt(rig), "only the newest"));
  ASSERT_EQ(http_post(rig.port, kChat, user_body(parts + "," + url_part(data_url(pic(99))))).status, 200);
  good.push_back(pic(99));
  good.erase(good.begin());  // one too many in the newest message: one goes
  check_pictures(rig, good);
}

/// A bitmap that can only be recognised as cut off by checking it.
std::vector<uint8_t> cut_off(uint8_t seed, uint32_t w = 64) {
  auto b = pic(seed, w);
  b.resize(b.size() / 2);
  return b;
}

ARCJET_TEST(v07_checking_pictures_has_a_fixed_limit) {
  for (const bool usable : {true, false}) {
    Rig rig(true, [](ServerConfig& c) { c.context_len = 131072; });
    std::string parts;
    for (uint32_t i = 0; i < 400; ++i) {
      const auto seed = static_cast<uint8_t>(i % 200);
      const uint32_t w = 64 + i / 200;
      parts += (i ? "," : "") + src_part(base64(usable ? pic(seed, w) : cut_off(seed, w)));
    }
    ASSERT_EQ(http_post(rig.port, kCount, user_body(parts)).status, 200);
    const int decodes = rig.log->decodes;
    ASSERT_EQ(decodes, usable ? 21 : 60);
    ASSERT_EQ(http_post(rig.port, kCount, user_body(parts)).status, 200);
    ASSERT_EQ(rig.log->decodes.load(), decodes);  // remembered, the unusable ones too
  }
}

ARCJET_TEST(v07_a_growing_chat_changes_its_start_only_at_block_steps) {
  const std::string old_note = "[picture left out: only the newest pictures of a chat are kept]";
  // Mostly usable pictures meet the limit of 20 first, mostly unusable ones that of 60 checked ones.
  for (const int every : {4, 7}) {
    Rig rig(true, [](ServerConfig& c) { c.context_len = 131072; });
    const auto usable = [&](size_t i) { return every == 4 ? i % 4 != 1 : i % 7 == 1; };
    std::string turns, before;
    size_t dropped = 0, steps = 0;
    for (size_t n = 1; n <= 95; ++n) {
      const auto seed = static_cast<uint8_t>(n);
      const std::string user = R"({"role":"user","content":[)" +
                               src_part(base64(usable(n) ? pic(seed) : cut_off(seed))) + "]}";
      ASSERT_EQ(http_post(rig.port, kMessages,
                          R"({"max_tokens":8,"messages":[)" + turns + user + "]}").status, 200);
      turns += user + R"(,{"role":"assistant","content":"ok"},)";
      std::string now = last_prompt(rig);
      now.resize(now.rfind("<|im_start|>assistant"));  // up to the newest user message
      size_t notes = 0;
      for (size_t at = 0; (at = now.find(old_note, at)) != std::string::npos; ++at) ++notes;
      ASSERT_EQ(notes % 10, size_t(0));
      ASSERT_TRUE(notes >= dropped);
      ASSERT_TRUE(rig.engine->last_vision().spans.size() <= 20);
      if (notes == dropped) {
        ASSERT_EQ(now.substr(0, before.size()), before);
      } else {
        ++steps;
        // Exactly the oldest ones, so none of them ever comes back.
        const std::string turn = "<|im_start|>user\n" + old_note + "<|im_end|>\n<|im_start|>assistant\n";
        size_t at = effort_turn().size();
        ASSERT_EQ(now.substr(0, at), effort_turn());
        for (size_t i = 0; i < notes; ++i) {
          ASSERT_EQ(now.substr(at, turn.size()), turn);
          at = now.find("<|im_start|>user", at + 1);
        }
      }
      dropped = notes;
      before = std::move(now);
    }
    ASSERT_TRUE(steps >= 3 && steps <= 9);
    ASSERT_EQ(rig.log->decodes.load() - rig.log->encodes.load(), 95);  // each checked once
  }
}

ARCJET_TEST(v07_a_chat_with_many_pictures_encodes_each_once) {
  for (size_t count : {size_t(5), size_t(20)}) {
    Rig rig(true, [](ServerConfig& c) { c.context_len = 131072; });
    std::string parts;
    std::vector<std::vector<uint8_t>> pics;
    for (size_t i = 0; i < count; ++i) {
      pics.push_back(arcjet_test::make_bmp1(1920, 1080, static_cast<uint8_t>(i * 7)));
      parts += (i ? "," : "") + src_part(base64(pics.back()));
    }
    ASSERT_EQ(http_post(rig.port, kMessages, user_body(parts)).status, 200);
    ASSERT_EQ(rig.log->encodes.load(), static_cast<int>(count));
    const auto first = rig.engine->last_vision();
    ASSERT_EQ(first.spans.at(0).tok_len, 2040u);
    *rig.free_bytes = 6 * kGiB;  // nothing to spare: remembered pictures need nothing
    for (int turn = 2; turn <= 4; ++turn) {
      ASSERT_EQ(http_post(rig.port, kMessages, later_turn(parts)).status, 200);
      ASSERT_EQ(rig.log->encodes.load(), static_cast<int>(count));
      const auto now = rig.engine->last_vision();
      ASSERT_EQ(now.span_rows.size(), count);
      for (size_t i = 0; i < count; ++i) ASSERT_TRUE(now.span_rows[i] == first.span_rows[i]);  // no copy
    }
    check_pictures(rig, pics);
  }
}

ARCJET_TEST(v07_at_most_twenty_pictures) {
  Rig rig;
  std::string parts = url_part(data_url(pic(1)));
  for (int i = 1; i < 20; ++i) parts += "," + url_part(data_url(pic(1)));
  ASSERT_EQ(http_post(rig.port, kChat, user_body(parts)).status, 200);
  ASSERT_EQ(rig.engine->last_vision().spans.size(), size_t(20));
  ASSERT_EQ(http_post(rig.port, kChat, user_body(parts + "," + url_part(data_url(pic(1))))).status, 200);
  ASSERT_EQ(rig.engine->last_vision().spans.size(), size_t(20));  // only the oldest is a note
}

ARCJET_TEST(v07_large_bodies_only_for_pictures) {
  Rig rig;
  // A 2400x2400 bitmap: 17 MiB, 23 MiB as base64.
  const auto big = pic(1, 2400, 2400);
  ASSERT_EQ(http_post(rig.port, kChat, user_body(url_part(data_url(big)))).status, 200);
  ASSERT_EQ(http_post(rig.port, kMessages, user_body(src_part(base64(big)))).status, 200);
  const std::string long_text(17u << 20, 'x');
  for (const std::string& parts : {text_part(long_text), text_part(long_text) + "," + url_part(data_url(pic(1)))}) {
    const auto r = http_post(rig.port, kChat, user_body(parts));
    ASSERT_EQ(r.status, 400);
    ASSERT_TRUE(has(message_of(r), "16 MiB"));
  }
  // Declared sizes are refused before anything is read, everywhere.
  auto declared = [&](const std::string& path, size_t n) {
    const int fd = arcjet_test::connect_localhost(rig.port);
    (void)arcjet_test::send_text(fd, "POST " + path + " HTTP/1.1\r\nContent-Length: " + std::to_string(n) + "\r\n\r\n");
    const auto r = arcjet_test::read_reply(fd);
    ::close(fd);
    return r;
  };
  ASSERT_TRUE(has(message_of(declared(kChat, (48u << 20) + 1u)), "48 MiB"));
  ASSERT_TRUE(has(message_of(declared("/admin/model", (16u << 20) + 1u)), "16 MiB"));
  Rig off(false);  // no pictures, but the ones in a chat become notes there: same limits
  ASSERT_TRUE(has(message_of(http_post(off.port, kMessages, user_body(text_part(long_text)))), "16 MiB"));
}

/// A client that has announced a large body and sent the first `bytes` of it.
struct HalfSent {
  HalfSent(uint16_t port, const std::string& path, const std::string& body, size_t bytes)
      : fd(arcjet_test::connect_localhost(port)) {
    (void)arcjet_test::send_text(fd, "POST " + path + " HTTP/1.1\r\nContent-Length: " + std::to_string(body.size()) +
                                         "\r\n\r\n" + body.substr(0, bytes));
  }
  ~HalfSent() { ::close(fd); }
  int fd;
};

ARCJET_TEST(v07_one_large_body_is_read_at_a_time) {
  Rig rig;
  const std::string body = user_body(src_part(base64(pic(1, 2400, 2400))));
  const size_t half = body.size() / 2;
  auto first = std::make_unique<HalfSent>(rig.port, kMessages, body, half);
  std::this_thread::sleep_for(100ms);
  std::atomic<bool> sent{false};
  std::atomic<int> status{0};
  Clients clients(*rig.log);
  clients.add([&] {
    const int fd = arcjet_test::connect_localhost(rig.port);
    sent = arcjet_test::send_text(fd, arcjet_test::post_text(kMessages, body));
    status = arcjet_test::read_reply(fd).status;
    ::close(fd);
  });
  std::this_thread::sleep_for(300ms);
  ASSERT_TRUE(!sent);  // still in the client's socket
  ASSERT_EQ(http_post(rig.port, kChat, user_body(text_part("hi"))).status, 200);
  ASSERT_TRUE(arcjet_test::send_text(first->fd, body.substr(half)));
  ASSERT_EQ(arcjet_test::read_reply(first->fd).status, 200);
  clients.join();
  ASSERT_EQ(status.load(), 200);
}

ARCJET_TEST(v07_a_large_body_gives_its_place_back_before_the_encode) {
  Rig rig;
  rig.log->hold = true;
  const std::string body = user_body(src_part(base64(pic(1, 2400, 2400))));
  Clients clients(*rig.log);
  std::atomic<int> ok{0};
  clients.add([&] { ok += http_post(rig.port, kMessages, body).status == 200; });
  ASSERT_TRUE(wait_for([&] { return rig.log->running == 1; }));
  ASSERT_EQ(http_post(rig.port, kCount, body).status, 200);  // read and answered meanwhile
  rig.log->hold = false;
  clients.join();
  ASSERT_EQ(ok.load(), 1);
}

ARCJET_TEST(v07_waiting_too_long_for_a_large_body_is_a_503) {
  Rig rig(true, [](ServerConfig& c) { c.large_body_wait_ms = 300; });
  const std::string body(17u << 20, 'x');
  HalfSent holder(rig.port, kMessages, body, 10);
  std::this_thread::sleep_for(100ms);
  auto r = http_post(rig.port, kMessages, body);
  ASSERT_EQ(r.status, 503);
  ASSERT_TRUE(has(r.headers, "Retry-After:"));
  ASSERT_TRUE(has(r.body, R"("type":"error")") && has(r.body, "overloaded_error"));
  r = http_post(rig.port, kChat, body);
  ASSERT_EQ(r.status, 503);
  ASSERT_TRUE(has(r.body, R"("code":"overloaded")"));
}

ARCJET_TEST(v07_large_bodies_wait_while_many_picture_bytes_are_held) {
  Rig rig(true, [](ServerConfig& c) {
    c.large_body_wait_ms = 300;
    c.max_held_picture_bytes = 20u << 20;
  });
  const std::string big = user_body(src_part(base64(pic(1, 2400, 2400))));  // 17 MiB of picture
  const auto medium = pic(2, 1200, 1200);                                   // 4 MiB
  Clients clients(*rig.log);
  std::atomic<int> ok{0};
  const auto encode_and_hold = [&](const std::string& parts) {
    rig.log->hold = true;
    clients.add([&, parts] { ok += http_post(rig.port, kMessages, user_body(parts)).status == 200; });
    ASSERT_TRUE(wait_for([&] { return rig.log->running == 1; }));
  };
  const auto finish = [&] {
    rig.log->hold = false;
    clients.join();
  };
  encode_and_hold(src_part(base64(medium)));
  for (const char* path : {kCount, kMessages}) {
    const auto r = http_post(rig.port, path, big);
    ASSERT_EQ(r.status, 503);
    ASSERT_TRUE(has(r.headers, "Retry-After:"));
    ASSERT_TRUE(has(r.body, "overloaded_error"));
  }
  ASSERT_EQ(http_post(rig.port, kCount, user_body(src_part(base64(pic(3))))).status, 200);  // small ones go on
  finish();
  ASSERT_EQ(ok.load(), 1);
  // The remembered picture is dropped before the wait for the encoder: only the new, small one is held.
  encode_and_hold(src_part(base64(medium)) + "," + src_part(base64(pic(4))));
  ASSERT_EQ(http_post(rig.port, kCount, big).status, 200);
  finish();
  ASSERT_EQ(ok.load(), 2);
  // It waits rather than fails when the bytes are gone in time.
  encode_and_hold(src_part(base64(pic(5, 1200, 1200))));
  std::atomic<int> status{0};
  std::thread waiting([&] { status = http_post(rig.port, kCount, big).status; });
  std::this_thread::sleep_for(100ms);
  finish();
  waiting.join();
  ASSERT_EQ(status.load(), 200);
}

ARCJET_TEST(v07_a_stalled_large_body_loses_its_place) {
  Rig rig(true, [](ServerConfig& c) { c.large_body_stall_ms = 400; });
  const std::string body = user_body(src_part(base64(pic(1, 2400, 2400))));
  HalfSent stalled(rig.port, kMessages, body, 100);
  std::this_thread::sleep_for(100ms);
  // A byte now and then is no progress.
  Clients clients(*rig.log);
  std::atomic<bool> stop{false};
  clients.add([&] {
    for (int i = 0; i < 100 && !stop; ++i) {
      if (!arcjet_test::send_text(stalled.fd, "A")) break;
      std::this_thread::sleep_for(50ms);
    }
  });
  const int status = http_post(rig.port, kMessages, body).status;
  stop = true;
  clients.join();
  ASSERT_EQ(status, 200);
  const auto r = arcjet_test::read_reply(stalled.fd);
  ASSERT_EQ(r.status, 503);
  ASSERT_TRUE(has(message_of(r), "too slowly"));
}

ARCJET_TEST(v07_large_body_refusals_speak_the_language_of_the_route) {
  Rig rig;
  const std::string text(49u << 20, 'x');
  const auto a = http_post(rig.port, kMessages, text);
  ASSERT_EQ(a.status, 400);
  ASSERT_TRUE(a.body.rfind(R"({"type":"error","error":{"type":"invalid_request_error")", 0) == 0);
  const auto o = http_post(rig.port, kChat, text);
  ASSERT_EQ(o.status, 400);
  ASSERT_TRUE(o.body.rfind(R"({"error":{"message")", 0) == 0);
}

ARCJET_TEST(v07_a_large_body_with_millions_of_json_values_is_refused) {
  Rig rig;
  const auto zeros = [](size_t mib) {
    std::string b;
    while (b.size() < mib << 20) b += "0,0,0,0,0,0,0,0,";
    return "[" + b + "0]";
  };
  const std::string hi = R"("messages":[{"role":"user","content":"hi"}],"max_tokens":8})";
  const std::string values = "{\"x\":" + zeros(4) + ",";  // two million of them
  for (const char* path : {kChat, kMessages, kCount}) {
    ASSERT_EQ(http_post(rig.port, path, values + hi).status, 200);  // a text body: no such limit
    auto r = http_post(rig.port, path, values + "\"y\":\"" + std::string(17u << 20, 'A') + "\"," + hi);
    ASSERT_EQ(r.status, 400);
    ASSERT_TRUE(has(message_of(r), "too many values"));
    r = http_post(rig.port, path, "{\"x\":" + zeros(40) + "," + hi);
    ASSERT_EQ(r.status, 400);
    ASSERT_TRUE(has(message_of(r), "16 MiB"));
  }
  // Long base64 is not text, wherever its line breaks are; everything else is.
  using arcjet::server::bytes_outside_base64;
  const std::string run(3000, 'A');
  ASSERT_EQ(bytes_outside_base64("\"" + run + "\""), size_t(2));
  ASSERT_EQ(bytes_outside_base64("\"" + run + "\\r\\n" + run + "==\","), size_t(3));
  ASSERT_EQ(bytes_outside_base64(run.substr(0, 1000) + "\"" + run.substr(0, 1000)), size_t(2001));
  ASSERT_EQ(bytes_outside_base64(""), size_t(0));
  // Some JSON writers escape + / = and line breaks; the stretch goes on.
  const std::string half(600, 'A');  // too short on its own
  for (const char* esc : {"\\u002B", "\\u002b", "\\/", "\\u002F", "\\u003d", "\\u000a", "\\n"}) {
    ASSERT_EQ(bytes_outside_base64("\"" + half + esc + half + "\""), size_t(2));
  }
  ASSERT_EQ(bytes_outside_base64("\"" + half + "\\u0022" + half + "\""), size_t(1208));  // a quote ends it
  ASSERT_EQ(bytes_outside_base64(half + "\\u00"), size_t(604));
}

ARCJET_TEST(v07_out_of_memory_while_encoding_is_a_503) {
  Rig rig;
  rig.log->encode_out_of_memory = true;
  ASSERT_EQ(http_post(rig.port, kChat, user_body(url_part(data_url(pic(1))))).status, 503);
  rig.log->encode_out_of_memory = false;
  ASSERT_EQ(http_post(rig.port, kChat, user_body(url_part(data_url(pic(1))))).status, 200);
}

ARCJET_TEST(v07_pictures_off) {
  Rig rig(false);
  const std::string note = "<|im_start|>user\n[picture left out: pictures are switched off on this server]x<|im_end|>";
  for (const auto& [path, part] : {std::pair<const char*, std::string>{kChat, url_part(data_url(pic(1)))},
                                   {kMessages, src_part(base64(pic(1)))},
                                   {kMessages, src_part("AAAA")},
                                   {kChat, url_part(data_url(pic(1, 2400, 2400)))},  // 23 MiB
                                   {kMessages, src_part(base64(pic(1, 2400, 2400)))}}) {
    ASSERT_EQ(http_post(rig.port, path, user_body(part + "," + text_part("x"))).status, 200);
    ASSERT_TRUE(has(last_prompt(rig), note));
  }
  ASSERT_EQ(http_post(rig.port, kCount, user_body(src_part(base64(pic(1))))).status, 200);
  ASSERT_TRUE(!has(http_get(rig.port, "/v1/models").body, "vision"));
  const auto h = JsonValue::parse(http_get(rig.port, "/health").body);
  ASSERT_TRUE(!get(h.value(), {"vision", "enabled"}).as_bool());
  Rig missing(true, [](ServerConfig& c) { c.vision.weights_path = "/nonexistent/visual.safetensors"; });
  ASSERT_EQ(http_post(missing.port, kChat, user_body(url_part(data_url(pic(1))))).status, 200);
  ASSERT_TRUE(!has(http_get(missing.port, "/v1/models").body, "vision"));
}

ARCJET_TEST(v07_models_say_that_pictures_work) {
  Rig rig;
  const auto list = JsonValue::parse(http_get(rig.port, "/v1/models").body);
  const auto one = JsonValue::parse(http_get(rig.port, "/v1/models/Qwen4-35B-A3B").body);
  for (const JsonValue* m : {&get(list.value(), {"data"}).as_array()[0], &one.value()}) {
    ASSERT_TRUE(get(*m, {"capabilities", "vision"}).as_bool());
    ASSERT_EQ(get(*m, {"modalities"}).dump(), std::string(R"({"input":["text","image"],"output":["text"]})"));
    ASSERT_EQ(get(*m, {"input_modalities"}).dump(), std::string(R"(["text","image"])"));
    ASSERT_EQ(get(*m, {"id"}).as_string(), std::string("Qwen4-35B-A3B"));
  }
}

ARCJET_TEST(v07_short_of_memory_answers_503_with_retry_after) {
  Rig rig;
  *rig.free_bytes = 6 * kGiB;
  for (bool stream : {false, true}) {
    auto r = http_post(rig.port, kChat, user_body(url_part(data_url(pic(1))), stream));
    ASSERT_EQ(r.status, 503);
    ASSERT_TRUE(has(r.headers, "Retry-After:"));
    ASSERT_TRUE(has(message_of(r), "memory"));
    r = http_post(rig.port, kMessages, user_body(src_part(base64(pic(1))), stream));
    ASSERT_EQ(r.status, 503);
    ASSERT_TRUE(has(r.headers, "Retry-After:"));
    ASSERT_TRUE(has(r.body, "overloaded_error"));
  }
  ASSERT_EQ(rig.log->opens.load(), 0);
  ASSERT_EQ(rig.engine->prefill_calls(), uint64_t(0));
  // Text goes on, and the picture works once there is room.
  ASSERT_EQ(http_post(rig.port, kChat, user_body(text_part("hi"))).status, 200);
  *rig.free_bytes = 10 * kGiB;
  ASSERT_EQ(http_post(rig.port, kChat, user_body(url_part(data_url(pic(1))))).status, 200);
}

ARCJET_TEST(v07_an_engine_that_cannot_take_pictures_gets_notes) {
  auto engine = std::make_shared<MockInferenceEngine>();
  engine->set_picture_refusal("paged KV is on");
  Rig rig(true, {}, engine);
  for (const auto& [path, part] : {std::pair<const char*, std::string>{kChat, url_part(data_url(pic(1)))},
                                   {kMessages, src_part(base64(pic(1)))}}) {
    ASSERT_EQ(http_post(rig.port, path, user_body(part + "," + text_part("x"))).status, 200);
    ASSERT_TRUE(has(last_prompt(rig), "[picture left out: the model cannot take pictures with this server's settings]x"));
    ASSERT_TRUE(engine->last_vision().empty());
  }
  ASSERT_EQ(rig.log->opens.load(), 0);
}

ARCJET_TEST(v07_a_model_changed_while_waiting_is_a_503_once) {
  Rig rig;
  const std::string body = user_body(url_part(data_url(pic(1))));
  rig.engine->set_picture_refusal("paged KV is on");  // after the prompt's pictures were settled
  ASSERT_EQ(http_post(rig.port, kChat, body).status, 503);
  ASSERT_EQ(rig.log->opens.load(), 0);
  ASSERT_EQ(http_post(rig.port, kChat, body).status, 200);
  ASSERT_TRUE(has(last_prompt(rig), "[picture left out: "));
}

ARCJET_TEST(v07_left_out_pictures_are_logged_without_their_content) {
  Rig rig;
  arcjet_test::StderrCapture capture;
  ASSERT_EQ(http_post(rig.port, kChat, user_body(text_part("secret") + "," + url_part("https://secret/a.png") + "," +
                                                 url_part(data_url(pic(1))) + "," + url_part("data:image/png;base64,*"))).status, 200);
  const std::string log = capture.text();
  ASSERT_TRUE(has(log, "[vision] pictures left out: messages[0].content[3]: the picture data is not valid base64; "
                       "messages[0].content[1]: this server never opens an address"));
  ASSERT_TRUE(!has(log, "content[2]"));
  ASSERT_TRUE(!has(log, "secret"));
}

ARCJET_TEST(v07_one_log_line_however_many_pictures_are_left_out) {
  Rig rig;
  std::string parts = text_part("x");
  for (int i = 0; i < 50; ++i) parts += "," + src_part("*");
  arcjet_test::StderrCapture capture;
  ASSERT_EQ(http_post(rig.port, kCount, user_body(parts)).status, 200);
  const std::string log = capture.text();
  size_t lines = 0;
  for (size_t at = 0; (at = log.find("left out", at)) != std::string::npos; ++at) ++lines;
  ASSERT_EQ(lines, size_t(1));
  ASSERT_TRUE(has(log, "messages[0].content[50]: "));  // the newest ones are named
  ASSERT_TRUE(has(log, "; and 47 more\n"));
}

ARCJET_TEST(v07_more_than_a_thousand_picture_parts_are_refused) {
  for (const bool on : {true, false}) {
    Rig rig(on, [](ServerConfig& c) { c.context_len = 131072; });
    std::string parts = text_part("x");
    for (int i = 0; i < 1000; ++i) parts += R"(,{"type":"image"})";
    for (const char* path : {kChat, kMessages, kCount}) {
      ASSERT_EQ(http_post(rig.port, path, user_body(parts)).status, 200);
      const auto r = http_post(rig.port, path, user_body(parts + R"(,{"type":"image"})"));
      ASSERT_EQ(r.status, 400);
      ASSERT_EQ(message_of(r), std::string("too many pictures in one request (at most 1000 picture parts)"));
    }
  }
}

ARCJET_TEST(v07_cache_marks_keep_their_place_between_notes) {
  using namespace arcjet::server;
  PictureSink sink(PictureFormat::Anthropic, true);
  ChatMessage m;
  m.content = "abcdef";
  const auto part = JsonValue::parse(R"({"type":"image"})");
  for (const size_t at : {0, 2, 2, 5, 6}) sink.take(part.value(), "x", at, true, &m.pictures);
  m.content_cache_control_offsets = {1, 2, 2, 3, 5, 6};
  const std::string note = sink.pictures.at(0).note;
  std::vector<ChatMessage> messages{m};
  sink.write_notes(messages);
  ASSERT_EQ(messages[0].content, note + "ab" + note + note + "cde" + note + "f" + note);
  const size_t n = note.size();
  // A mark ends the text before it: a note at the same place comes after the mark.
  ASSERT_TRUE(messages[0].content_cache_control_offsets ==
              (std::vector<size_t>{1 + n, 2 + n, 2 + n, 3 + 3 * n, 5 + 3 * n, 6 + 4 * n}));
}

ARCJET_TEST(v07_the_newest_message_loses_only_what_it_must) {
  Rig rig(true, [](ServerConfig& c) { c.context_len = 131072; });
  const std::string old_note = "[picture left out: only the newest pictures of a chat are kept]";
  std::vector<std::vector<uint8_t>> all;
  std::string turns;
  size_t dropped = 0;
  // Pictures in each turn, and how many of all are notes then.
  for (const auto& [count, expect] : {std::array<size_t, 2>{3, 0}, {21, 4}, {0, 10}, {2, 10}, {25, 31}, {1, 40}, {0, 40}}) {
    std::string parts = text_part("t");
    for (size_t i = 0; i < count; ++i) {
      all.push_back(pic(static_cast<uint8_t>(all.size())));
      parts += "," + src_part(base64(all.back()));
    }
    turns += std::string(turns.empty() ? "" : R"(,{"role":"assistant","content":"ok"},)") +
             R"({"role":"user","content":[)" + parts + "]}";
    // The same with the start of an answer already written by the client.
    for (const char* prefill : {"", R"(,{"role":"assistant","content":"{"})"}) {
      ASSERT_EQ(http_post(rig.port, kMessages,
                          R"({"max_tokens":8,"messages":[)" + turns + prefill + "]}").status, 200);
      const std::string p = last_prompt(rig);
      size_t notes = 0;
      for (size_t at = 0; (at = p.find(old_note, at)) != std::string::npos; ++at) ++notes;
      ASSERT_EQ(notes, expect);
      ASSERT_TRUE(notes >= dropped);
      dropped = notes;
      check_pictures(rig, {all.begin() + static_cast<std::ptrdiff_t>(notes), all.end()});
    }
  }
}

ARCJET_TEST(v07_too_long_with_pictures_is_refused_before_encoding) {
  Rig rig(true, [](ServerConfig& c) { c.context_len = 200; });
  const auto r = http_post(rig.port, kChat, user_body(url_part(data_url(pic(1, 1200, 900)))));
  ASSERT_EQ(r.status, 400);
  ASSERT_TRUE(has(message_of(r), "Prompt is too long"));
  ASSERT_EQ(rig.log->opens.load(), 0);
}

// ---- while the encoder runs ----

ARCJET_TEST(v07_a_client_that_leaves_cancels_the_encode) {
  Rig rig;
  rig.log->hold = true;
  const int fd = arcjet_test::connect_localhost(rig.port);
  ASSERT_TRUE(arcjet_test::send_text(fd, arcjet_test::post_text(kChat, user_body(url_part(data_url(pic(1)))))));
  ASSERT_TRUE(wait_for([&] { return rig.log->running == 1; }));
  ::close(fd);
  ASSERT_TRUE(wait_for([&] { return rig.log->cancelled == 1; }));
  ASSERT_EQ(rig.engine->prefill_calls(), uint64_t(0));
  rig.log->hold = false;
  ASSERT_EQ(http_post(rig.port, kChat, user_body(url_part(data_url(pic(1))))).status, 200);
  ASSERT_EQ(rig.log->opens.load(), 1);  // a cancel does not throw the encoder away
}

ARCJET_TEST(v07_stopping_the_server_cancels_the_encode) {
  Rig rig;
  rig.log->hold = true;
  Clients client(*rig.log);
  client.add([&] { (void)http_post(rig.port, kChat, user_body(url_part(data_url(pic(1))))); });
  ASSERT_TRUE(wait_for([&] { return rig.log->running == 1; }));
  rig.srv->stop();
  client.join();
  ASSERT_EQ(rig.log->cancelled.load(), 1);
}

ARCJET_TEST(v07_streams_stay_alive_while_a_picture_is_encoded) {
  Rig rig(true, [](ServerConfig& c) { c.keepalive_interval_ms = 50; });
  rig.log->launches = 30;
  rig.log->launch_ms = 10;
  auto r = http_post(rig.port, kChat, user_body(url_part(data_url(pic(1))), true));
  ASSERT_EQ(r.status, 200);
  ASSERT_TRUE(has(r.body, R"("content":"")") && has(r.body, "[DONE]"));
  r = http_post(rig.port, kMessages, user_body(src_part(base64(pic(2))), true));
  ASSERT_EQ(r.status, 200);
  ASSERT_TRUE(r.body.rfind("event: ping", 0) == 0);
  ASSERT_TRUE(has(r.body, "event: message_stop"));
}

ARCJET_TEST(v07_an_encoder_failure_is_an_error_and_the_next_picture_works) {
  Rig rig(true, [](ServerConfig& c) { c.keepalive_interval_ms = 50; });
  rig.log->fail_encode = true;
  auto r = http_post(rig.port, kChat, user_body(url_part(data_url(pic(1)))));
  ASSERT_EQ(r.status, 500);
  ASSERT_TRUE(has(message_of(r), "device lost"));
  // The head of this stream is out already: the error becomes the end of the stream.
  rig.log->launches = 20;
  rig.log->launch_ms = 10;
  r = http_post(rig.port, kChat, user_body(url_part(data_url(pic(1))), true));
  ASSERT_EQ(r.status, 200);
  ASSERT_TRUE(has(r.body, "device lost") && has(r.body, "[DONE]"));
  r = http_post(rig.port, kMessages, user_body(src_part(base64(pic(1))), true));
  ASSERT_EQ(r.status, 200);
  ASSERT_TRUE(has(r.body, "event: error") && has(r.body, "device lost"));
  rig.log->fail_encode = false;
  ASSERT_EQ(http_post(rig.port, kChat, user_body(url_part(data_url(pic(1))))).status, 200);
  ASSERT_EQ(rig.log->opens.load(), 4);
}

ARCJET_TEST(v07_one_decode_at_a_time_and_text_is_not_held_up) {
  auto engine = std::make_shared<SharedEngine>();
  Rig rig(true, {}, engine);
  rig.log->hold_decode = true;
  std::atomic<int> ok{0};
  Clients clients(*rig.log);
  for (uint8_t seed : {uint8_t(1), uint8_t(2)}) {
    clients.add([&, seed] {
      if (http_post(rig.port, kChat, user_body(url_part(data_url(pic(seed))))).status == 200) ++ok;
    });
  }
  ASSERT_TRUE(wait_for([&] { return rig.log->decoding >= 1; }));
  // A third client queues up as well and leaves again.
  const int fd = arcjet_test::connect_localhost(rig.port);
  ASSERT_TRUE(arcjet_test::send_text(fd, arcjet_test::post_text(kMessages, user_body(src_part(base64(pic(3)))))));
  std::this_thread::sleep_for(100ms);
  ::close(fd);
  // Text requests of other users come and go while the decode is stuck.
  for (const char* path : {kChat, kMessages, kCount}) {
    ASSERT_EQ(http_post(rig.port, path, user_body(text_part("hi"))).status, 200);
  }
  std::this_thread::sleep_for(300ms);  // longer than one look at whether a waiting client is there
  ASSERT_EQ(rig.log->decodes.load(), 1);
  rig.log->hold_decode = false;
  clients.join();
  ASSERT_EQ(ok.load(), 2);
  ASSERT_EQ(rig.log->most_decoding.load(), 1);
  // Each of the two was decoded for the check and for the encoder; the one who left never was.
  ASSERT_EQ(rig.log->decodes.load(), 4);
}

ARCJET_TEST(v07_the_decode_before_an_encode_does_not_hold_the_engine) {
  auto engine = std::make_shared<SharedEngine>();
  Rig rig(true, {}, engine);
  const std::string body = user_body(src_part(base64(pic(1))));
  ASSERT_EQ(http_post(rig.port, kCount, body).status, 200);  // checked: the next decode is the encoder's
  rig.log->hold_decode = true;
  Clients clients(*rig.log);
  std::atomic<int> status{0};
  clients.add([&] { status = http_post(rig.port, kMessages, body).status; });
  ASSERT_TRUE(wait_for([&] { return rig.log->decoding == 1; }));
  ASSERT_EQ(http_post(rig.port, kChat, user_body(text_part("hi"))).status, 200);
  ASSERT_EQ(status.load(), 0);
  rig.log->hold_decode = false;
  clients.join();
  ASSERT_EQ(status.load(), 200);
}

ARCJET_TEST(v07_out_of_memory_while_decoding_is_a_503) {
  Rig rig;
  rig.log->decode_out_of_memory = true;
  ASSERT_EQ(http_post(rig.port, kChat, user_body(url_part(data_url(pic(1))))).status, 503);
  rig.log->decode_out_of_memory = false;
  ASSERT_EQ(http_post(rig.port, kChat, user_body(url_part(data_url(pic(1))))).status, 200);
}

ARCJET_TEST(v07_a_chat_runs_on_while_a_picture_is_encoded) {
  auto engine = std::make_shared<SharedEngine>();
  Rig rig(true, {}, engine);
  rig.log->on_launch = [&] { engine->use_device(); };
  rig.log->hold = true;
  std::atomic<int> status{0};
  Clients clients(*rig.log);
  clients.add([&] { status = http_post(rig.port, kChat, user_body(url_part(data_url(pic(1))))).status; });
  ASSERT_TRUE(wait_for([&] { return rig.log->running == 1; }));
  for (bool stream : {false, true}) {
    ASSERT_EQ(http_post(rig.port, kChat, user_body(text_part("hi"), stream)).status, 200);
  }
  ASSERT_EQ(rig.log->running.load(), 1);  // still the same encode
  ASSERT_EQ(status.load(), 0);
  rig.log->hold = false;
  clients.join();
  ASSERT_EQ(status.load(), 200);
  ASSERT_EQ(rig.log->encodes.load(), 1);
  ASSERT_EQ(engine->overlaps.load(), 0);
}

ARCJET_TEST(v07_a_retry_for_room_brings_the_pictures_again) {
  auto engine = std::make_shared<SharedEngine>();
  Rig rig(true, {}, engine);
  engine->no_room = 2;
  Clients clients(*rig.log);
  std::atomic<int> status{0};
  clients.add([&] { status = http_post(rig.port, kChat, user_body(url_part(data_url(pic(1))))).status; });
  // Every request that ends lets the waiting one try again.
  for (int i = 0; i < 100 && status == 0; ++i) {
    (void)http_post(rig.port, kChat, user_body(text_part("hi")));
  }
  clients.join();
  ASSERT_EQ(status.load(), 200);
  ASSERT_EQ(engine->no_room.load(), 0);
  ASSERT_EQ(engine->begins_with_pictures.load(), 3);
  ASSERT_EQ(rig.log->encodes.load(), 1);
}

ARCJET_TEST(v07_a_refused_body_still_gets_its_answer) {
  Rig rig;
  const std::string huge(49u << 20, 'x');
  const auto r = http_post(rig.port, kChat, huge);
  ASSERT_EQ(r.status, 400);
  ASSERT_TRUE(has(message_of(r), "48 MiB"));
}

ARCJET_TEST(v07_the_server_closes_an_idle_encoder) {
  Rig rig(true, [](ServerConfig& c) { c.vision.idle_close = 100ms; });
  ASSERT_EQ(http_post(rig.port, kChat, user_body(url_part(data_url(pic(1))))).status, 200);
  // Text requests keep the server busy; they are no reason to keep the encoder.
  ASSERT_TRUE(wait_for([&] {
    (void)http_post(rig.port, kChat, user_body(text_part("hi")));
    return rig.log->closes == 1;
  }));
}

ARCJET_TEST(v07_pictures_leave_places_for_text_requests) {
  Rig rig(true, {}, std::make_shared<SharedEngine>());  // four requests at once
  rig.log->hold = true;
  Clients clients(*rig.log);
  std::atomic<int> ok{0};
  for (uint8_t i = 0; i < 8; ++i) {
    clients.add([&, i] { ok += http_post(rig.port, kMessages, user_body(src_part(base64(pic(i))))).status == 200; });
  }
  ASSERT_TRUE(wait_for([&] { return rig.log->running == 1 && rig.log->decodes >= 8; }));
  std::this_thread::sleep_for(100ms);
  std::atomic<int> text{0};
  std::thread t([&] { text = http_post(rig.port, kChat, user_body(text_part("hi"))).status; });
  const bool answered = wait_for([&] { return text != 0; });  // while every picture still waits
  rig.log->hold = false;
  t.join();
  clients.join();
  ASSERT_TRUE(answered);
  ASSERT_EQ(text.load(), 200);
  ASSERT_EQ(ok.load(), 8);
}

ARCJET_TEST(v07_an_encoder_that_does_not_open_is_an_error_and_is_tried_again) {
  Rig rig;
  const std::string body = user_body(url_part(data_url(pic(1))));
  rig.log->fail_open = true;
  for (int i = 0; i < 2; ++i) {
    const auto r = http_post(rig.port, kChat, body);
    ASSERT_EQ(r.status, 500);
    ASSERT_TRUE(has(message_of(r), "no device"));
  }
  rig.log->fail_open = false;
  ASSERT_EQ(http_post(rig.port, kChat, body).status, 200);
}

ARCJET_TEST(v07_the_engine_gets_the_keys_with_the_rows) {
  Rig rig;
  const std::string body = user_body(url_part(data_url(pic(1))) + "," + url_part(data_url(pic(2))));
  for (int turn = 0; turn < 2; ++turn) {
    ASSERT_EQ(http_post(rig.port, kChat, body).status, 200);
    const auto in = rig.engine->last_vision();
    ASSERT_EQ(in.span_keys.size(), size_t(2));
    for (size_t i = 0; i < 2; ++i) {
      const auto& s = in.spans[i];
      ASSERT_TRUE(in.span_keys[i] == arcjet::vision::compute_span_digest(
                                         in.rows_of_span(i), size_t(s.tok_len) * kHiddenSize * sizeof(float),
                                         s.grid_t, s.grid_h, s.grid_w));
    }
  }
}

ARCJET_TEST(v07_models_do_not_promise_pictures_the_engine_refuses) {
  auto engine = std::make_shared<MockInferenceEngine>();
  engine->set_picture_refusal("paged KV is on");
  Rig rig(true, {}, engine);
  ASSERT_TRUE(!has(http_get(rig.port, "/v1/models").body, "vision"));
  ASSERT_TRUE(!has(http_get(rig.port, "/v1/models/Qwen4-35B-A3B").body, "vision"));
}

ARCJET_TEST(v07_health_tells_how_the_encoder_does) {
  Rig rig;
  rig.log->launch_ms = 5;
  ASSERT_EQ(http_post(rig.port, kChat, user_body(url_part(data_url(pic(1))))).status, 200);
  *rig.free_bytes = 6 * kGiB;
  const auto refused = http_post(rig.port, kChat, user_body(url_part(data_url(pic(2)))));
  ASSERT_EQ(refused.status, 503);
  ASSERT_TRUE(has(refused.headers, "Retry-After:"));
  const auto h = JsonValue::parse(http_get(rig.port, "/health").body);
  ASSERT_TRUE(get(h.value(), {"vision", "last_open_ms"}).as_double() >= 0.0);
  ASSERT_TRUE(get(h.value(), {"vision", "last_encode_ms"}).as_double() >= 5.0);
  ASSERT_EQ(get(h.value(), {"vision", "waits"}).as_int(), 0);
  ASSERT_EQ(get(h.value(), {"vision", "refused_for_memory"}).as_int(), 1);
}

ARCJET_TEST(v07_what_is_missing_at_start_up_is_told) {
  Rig missing(true, [](ServerConfig& c) { c.vision.weights_path = "/nonexistent/visual.safetensors"; });
  Rig kernel(true, [](ServerConfig& c) { c.vision.problem = [] { return std::string("the kernel file is missing"); }; });
  Rig unasked(false);
  for (const auto& [rig, why] : {std::pair<Rig*, std::string>{&missing, "no such file: /nonexistent/visual.safetensors"},
                                 {&kernel, "the kernel file is missing"}}) {
    ASSERT_TRUE(!rig->srv->pictures_enabled());
    ASSERT_EQ(rig->srv->vision_problem(), why);
    const auto h = JsonValue::parse(http_get(rig->port, "/health").body);
    ASSERT_TRUE(!get(h.value(), {"vision", "enabled"}).as_bool());
    ASSERT_EQ(get(h.value(), {"vision", "problem"}).as_string(), why);
    ASSERT_TRUE(!has(http_get(rig->port, "/v1/models").body, "vision"));
    ASSERT_EQ(http_post(rig->port, kChat, user_body(url_part(data_url(pic(1))))).status, 200);
    ASSERT_EQ(http_post(rig->port, kChat, later_turn(url_part(data_url(pic(1))))).status, 200);
  }
  ASSERT_TRUE(!has(http_get(unasked.port, "/health").body, "problem\":\"no such"));
  ASSERT_TRUE(unasked.srv->vision_problem().empty());
}

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);  // a crash must not hide the results before it
  return arcjet_test::run_all(argc, argv);
}
