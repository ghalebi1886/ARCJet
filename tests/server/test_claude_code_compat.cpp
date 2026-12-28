// Ticket 24: Claude Code compatibility pack. Mock-engine HTTP tests for the wire behaviour that
// Claude Code (and similar agent clients) depend on: over-context errors, keepalive chunks,
// Anthropic stream conformance, model listing, id uniqueness, and prefix-match telemetry.
#include "arcjet/types.h"
#include "http_server.h"
#include "json.h"
#include "mock_engine.h"
#include "test_harness.h"
#include "tokenizer.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using arcjet::Qwen4Config;
using arcjet::server::BpeTokenizer;
using arcjet::server::HttpServer;
using arcjet::server::JsonValue;
using arcjet::server::MockInferenceEngine;
using arcjet::server::ServerConfig;

namespace {

int connect_localhost(uint16_t port) {
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return -1;
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
    ::close(fd);
    return -1;
  }
  return fd;
}

struct HttpResponse {
  int status_code = 0;
  std::string headers;
  std::string body;
};

void send_raw(int fd, const std::string& raw) {
  size_t sent = 0;
  while (sent < raw.size()) {
    ssize_t n = ::send(fd, raw.data() + sent, raw.size() - sent, 0);
    if (n <= 0) break;
    sent += static_cast<size_t>(n);
  }
}

std::string build_request(uint16_t port, const std::string& method, const std::string& path,
                          const std::string& body) {
  std::ostringstream req;
  req << method << " " << path << " HTTP/1.1\r\n"
      << "Host: 127.0.0.1:" << port << "\r\n"
      << "Connection: close\r\n";
  if (!body.empty() || method == "POST") {
    req << "Content-Type: application/json\r\n"
        << "anthropic-version: 2023-06-01\r\n"
        << "Content-Length: " << body.size() << "\r\n";
  }
  req << "\r\n" << body;
  return req.str();
}

HttpResponse http_request(uint16_t port, const std::string& method, const std::string& path,
                          const std::string& body = "") {
  int fd = connect_localhost(port);
  if (fd < 0) return {};
  send_raw(fd, build_request(port, method, path, body));
  std::string raw_resp;
  char buf[4096];
  while (true) {
    ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n <= 0) break;
    raw_resp.append(buf, static_cast<size_t>(n));
  }
  ::close(fd);

  HttpResponse resp;
  auto hdr_end = raw_resp.find("\r\n\r\n");
  if (hdr_end == std::string::npos) return resp;
  resp.headers = raw_resp.substr(0, hdr_end);
  resp.body = raw_resp.substr(hdr_end + 4);
  auto sp1 = resp.headers.find(' ');
  if (sp1 != std::string::npos) {
    resp.status_code = std::atoi(resp.headers.c_str() + sp1 + 1);
  }
  return resp;
}

BpeTokenizer make_test_tokenizer() { return BpeTokenizer::create_qwen4_byte_fallback(); }

ServerConfig base_config() {
  ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.model_id = "Qwen4-35B-A3B";
  return cfg;
}

// ---- SSE parsing + Anthropic stream conformance ------------------------------------------------

struct SseEvent {
  std::string event;  // "" for OpenAI-style data-only frames
  std::string data;
};

std::vector<SseEvent> parse_sse(const std::string& body) {
  std::vector<SseEvent> out;
  size_t pos = 0;
  while (pos < body.size()) {
    size_t end = body.find("\n\n", pos);
    if (end == std::string::npos) end = body.size();
    std::string frame = body.substr(pos, end - pos);
    pos = end + 2;
    if (frame.empty()) continue;
    SseEvent ev;
    size_t lp = 0;
    while (lp < frame.size()) {
      size_t le = frame.find('\n', lp);
      if (le == std::string::npos) le = frame.size();
      std::string line = frame.substr(lp, le - lp);
      lp = le + 1;
      if (line.rfind("event: ", 0) == 0) ev.event = line.substr(7);
      else if (line.rfind("data: ", 0) == 0) ev.data = line.substr(6);
    }
    out.push_back(std::move(ev));
  }
  return out;
}

// Returns "" when the stream follows the documented Anthropic Messages SSE grammar:
//   [ping]* message_start ( ping | (content_block_start content_block_delta* content_block_stop) )*
//   message_delta message_stop            (event name == data.type on every frame)
[[maybe_unused]] std::string check_anthropic_stream(const std::vector<SseEvent>& evs) {
  enum class St { BeforeStart, InMessage, AfterDelta, Done } st = St::BeforeStart;
  int open_index = -1;
  int next_index = 0;
  for (const auto& ev : evs) {
    auto j = JsonValue::parse(ev.data);
    if (!j.ok() || !j.value().is_object()) return "frame data is not a JSON object: " + ev.data;
    const auto* ty = j.value().find("type");
    if (!ty || !ty->is_string()) return "frame has no string `type`";
    if (ty->as_string() != ev.event) return "event name '" + ev.event + "' != data.type '" + ty->as_string() + "'";
    const std::string& t = ev.event;
    if (st == St::Done) return "frame after message_stop: " + t;
    if (t == "ping") continue;
    if (t == "error") return "error frame: " + ev.data;
    if (st == St::BeforeStart) {
      if (t != "message_start") return "first non-ping event is " + t;
      const auto* m = j.value().find("message");
      if (!m || !m->is_object() || !m->find("id") || !m->find("usage") || !m->find("role")) {
        return "message_start.message incomplete";
      }
      st = St::InMessage;
    } else if (t == "content_block_start") {
      if (st != St::InMessage) return "content_block_start after message_delta";
      if (open_index != -1) return "content_block_start while block open";
      const auto* idx = j.value().find("index");
      if (!idx || idx->as_int() != next_index) return "content_block_start index out of order";
      if (!j.value().find("content_block")) return "content_block_start without content_block";
      open_index = next_index++;
    } else if (t == "content_block_delta") {
      const auto* idx = j.value().find("index");
      if (open_index == -1 || !idx || idx->as_int() != open_index) return "delta outside its block";
      const auto* d = j.value().find("delta");
      if (!d || !d->find("type")) return "delta without type";
    } else if (t == "content_block_stop") {
      const auto* idx = j.value().find("index");
      if (open_index == -1 || !idx || idx->as_int() != open_index) return "stop outside its block";
      open_index = -1;
    } else if (t == "message_delta") {
      if (open_index != -1) return "message_delta while block open";
      const auto* d = j.value().find("delta");
      if (!d || !d->find("stop_reason") || !d->find("stop_sequence")) return "message_delta.delta incomplete";
      const auto* u = j.value().find("usage");
      if (!u || !u->find("output_tokens")) return "message_delta.usage.output_tokens missing";
      st = St::AfterDelta;
    } else if (t == "message_stop") {
      if (st != St::AfterDelta) return "message_stop before message_delta";
      st = St::Done;
    } else {
      return "unknown event " + t;
    }
  }
  if (st != St::Done) return "stream did not end with message_stop";
  return "";
}

// ---- prompt sizing helpers (byte-fallback tokenizer: one token per ASCII byte) -----------------

std::string user_only_body(size_t k, bool stream, uint32_t max_tokens) {
  std::ostringstream b;
  b << R"({"model":"claude-sonnet-4-5","max_tokens":)" << max_tokens << R"(,"stream":)"
    << (stream ? "true" : "false") << R"(,"messages":[{"role":"user","content":")"
    << std::string(k, 'x') << R"("}]})";
  return b.str();
}

std::string openai_user_only_body(size_t k, bool stream, uint32_t max_tokens) {
  std::ostringstream b;
  b << R"({"model":"Qwen4-35B-A3B","max_tokens":)" << max_tokens << R"(,"stream":)"
    << (stream ? "true" : "false") << R"(,"messages":[{"role":"user","content":")"
    << std::string(k, 'x') << R"("}]})";
  return b.str();
}

uint64_t count_tokens_for(uint16_t port, size_t k) {
  auto r = http_request(port, "POST", "/v1/messages/count_tokens", user_only_body(k, false, 16));
  ASSERT_EQ(r.status_code, 200);
  auto j = JsonValue::parse(r.body);
  ASSERT_TRUE(j.ok());
  return static_cast<uint64_t>(j.value().find("input_tokens")->as_int());
}

// Smallest k such that the rendered prompt has exactly `target` tokens.
size_t k_for_tokens(uint16_t port, uint64_t target) {
  const uint64_t base = count_tokens_for(port, 0);
  ASSERT_TRUE(target >= base);
  const size_t k = static_cast<size_t>(target - base);
  ASSERT_EQ(count_tokens_for(port, k), target);
  return k;
}

std::vector<uint32_t> bytes_of(const std::string& s) {
  std::vector<uint32_t> out;
  for (unsigned char c : s) out.push_back(c);
  return out;
}

// The same as a complete reply: thinking closed first. A script without `</think>` would end with
// nothing visible, and since v2.0 T07 the server continues such a reply with a second prefill.
std::vector<uint32_t> answer_of(const std::string& text) {
  std::vector<uint32_t> out = bytes_of(text);
  out.insert(out.begin(), 248069u);
  return out;
}

}  // namespace

// ================================ (a) over-context errors ======================================

ARCJET_TEST(overflow_prompt_returns_400_with_claude_code_recognised_message_on_both_routes) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<MockInferenceEngine>();
  engine->set_scripted_tokens(bytes_of("ok"));
  ServerConfig cfg = base_config();
  cfg.context_len = 256;
  HttpServer srv(cfg, tok, engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();

  // limit + 1 tokens: refused before the engine is touched, on every route and stream mode.
  const size_t k_over = k_for_tokens(port, 257);
  const std::string expect_msg = "Prompt is too long: 257 tokens > 256 maximum context length";

  for (bool stream : {false, true}) {
    auto r = http_request(port, "POST", "/v1/messages", user_only_body(k_over, stream, 16));
    ASSERT_EQ(r.status_code, 400);
    ASSERT_TRUE(r.headers.find("application/json") != std::string::npos);
    auto j = JsonValue::parse(r.body);
    ASSERT_TRUE(j.ok());
    ASSERT_EQ(j.value().find("type")->as_string(), std::string("error"));
    ASSERT_EQ(j.value().find("error")->find("type")->as_string(), std::string("invalid_request_error"));
    ASSERT_EQ(j.value().find("error")->find("message")->as_string(), expect_msg);
  }
  for (bool stream : {false, true}) {
    auto r = http_request(port, "POST", "/v1/chat/completions",
                          openai_user_only_body(k_over, stream, 16));
    ASSERT_EQ(r.status_code, 400);
    ASSERT_TRUE(r.headers.find("application/json") != std::string::npos);
    auto j = JsonValue::parse(r.body);
    ASSERT_TRUE(j.ok());
    const auto* err = j.value().find("error");
    ASSERT_TRUE(err != nullptr);
    ASSERT_EQ(err->find("code")->as_string(), std::string("context_length_exceeded"));
    ASSERT_EQ(err->find("type")->as_string(), std::string("invalid_request_error"));
    ASSERT_EQ(err->find("message")->as_string(), expect_msg);
  }
  ASSERT_EQ(engine->prefill_calls(), uint64_t(0));
  {
    auto hr = http_request(port, "GET", "/health");
    auto hj = JsonValue::parse(hr.body);
    ASSERT_TRUE(hj.ok());
    ASSERT_EQ(hj.value().find("context_overflow_rejections")->as_int(), int64_t(4));
  }

  // count_tokens must keep answering for an over-long prompt: clients use it to size a compaction.
  ASSERT_EQ(count_tokens_for(port, k_over), uint64_t(257));

  // Exactly at the limit is accepted (boundary: N == M passes, N == M + 1 fails).
  const size_t k_at = k_for_tokens(port, 256);
  auto ok = http_request(port, "POST", "/v1/messages", user_only_body(k_at, false, 16));
  ASSERT_EQ(ok.status_code, 200);
  ASSERT_EQ(engine->prefill_calls(), uint64_t(1));
  auto ok2 = http_request(port, "POST", "/v1/chat/completions", openai_user_only_body(k_at, false, 16));
  ASSERT_EQ(ok2.status_code, 200);
  srv.stop();
}

ARCJET_TEST(generation_is_clamped_to_the_room_left_in_the_context) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<MockInferenceEngine>();
  engine->set_scripted_tokens(std::vector<uint32_t>(400, 'a'));  // never emits a stop token
  ServerConfig cfg = base_config();
  cfg.context_len = 256;
  HttpServer srv(cfg, tok, engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();

  // 250-token prompt, max_tokens 100: only 6 tokens of room remain.
  const size_t k250 = k_for_tokens(port, 250);
  auto r = http_request(port, "POST", "/v1/messages", user_only_body(k250, false, 100));
  ASSERT_EQ(r.status_code, 200);
  auto j = JsonValue::parse(r.body);
  ASSERT_TRUE(j.ok());
  ASSERT_EQ(j.value().find("stop_reason")->as_string(), std::string("max_tokens"));
  ASSERT_EQ(j.value().find("usage")->find("output_tokens")->as_int(), int64_t(6));

  auto o = http_request(port, "POST", "/v1/chat/completions", openai_user_only_body(k250, false, 100));
  ASSERT_EQ(o.status_code, 200);
  auto oj = JsonValue::parse(o.body);
  ASSERT_TRUE(oj.ok());
  ASSERT_EQ(oj.value().find("choices")->as_array()[0].find("finish_reason")->as_string(),
            std::string("length"));
  ASSERT_EQ(oj.value().find("usage")->find("completion_tokens")->as_int(), int64_t(6));

  // Prompt that fills the window completely still gets one token, never a failed request.
  const size_t k256 = k_for_tokens(port, 256);
  auto full = http_request(port, "POST", "/v1/messages", user_only_body(k256, false, 100));
  ASSERT_EQ(full.status_code, 200);
  auto fj = JsonValue::parse(full.body);
  ASSERT_TRUE(fj.ok());
  ASSERT_EQ(fj.value().find("usage")->find("output_tokens")->as_int(), int64_t(1));
  srv.stop();
}

ARCJET_TEST(engine_failure_mid_stream_ends_the_stream_with_an_error_frame_not_a_dead_socket) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<MockInferenceEngine>();
  engine->set_scripted_tokens(std::vector<uint32_t>(50, 'a'));
  engine->set_fail_decode_after(3);
  HttpServer srv(base_config(), tok, engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();

  auto a = http_request(port, "POST", "/v1/messages", user_only_body(5, true, 100));
  ASSERT_EQ(a.status_code, 200);  // headers were already committed when decode failed
  auto aev = parse_sse(a.body);
  ASSERT_TRUE(!aev.empty());
  ASSERT_EQ(aev.back().event, std::string("error"));
  auto aj = JsonValue::parse(aev.back().data);
  ASSERT_TRUE(aj.ok());
  ASSERT_EQ(aj.value().find("type")->as_string(), std::string("error"));
  ASSERT_EQ(aj.value().find("error")->find("type")->as_string(), std::string("api_error"));
  ASSERT_TRUE(!aj.value().find("error")->find("message")->as_string().empty());

  auto o = http_request(port, "POST", "/v1/chat/completions", openai_user_only_body(5, true, 100));
  ASSERT_EQ(o.status_code, 200);
  auto oev = parse_sse(o.body);
  ASSERT_TRUE(oev.size() >= 2);
  ASSERT_EQ(oev.back().data, std::string("[DONE]"));
  auto oj = JsonValue::parse(oev[oev.size() - 2].data);
  ASSERT_TRUE(oj.ok());
  ASSERT_TRUE(oj.value().find("error") != nullptr);
  ASSERT_EQ(oj.value().find("error")->find("type")->as_string(), std::string("server_error"));
  srv.stop();
}

// ================================ (c) keepalive frames =========================================

// A 4-byte emoji arrives as 4 byte-tokens; the first three produce an empty text delta, which used
// to `continue` past the keepalive check.
static std::vector<uint32_t> emoji_script() {
  std::vector<uint32_t> t = {0xF0u, 0x9Fu, 0x98u, 0x80u, 'a'};
  t.push_back(Qwen4Config::im_end_token_id);
  return t;
}

ARCJET_TEST(openai_keepalive_chunks_carry_the_streams_own_id_model_and_role) {
  ASSERT_EQ(ServerConfig{}.keepalive_interval_ms, uint32_t(5000));
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<MockInferenceEngine>();
  engine->set_scripted_tokens(emoji_script());
  engine->set_step_delay_ms(15);
  ServerConfig cfg = base_config();
  cfg.keepalive_interval_ms = 10;
  HttpServer srv(cfg, tok, engine);
  ASSERT_TRUE(srv.start().ok());

  auto r = http_request(srv.bound_port(), "POST", "/v1/chat/completions",
                        R"({"model":"my-alias","stream":true,"messages":[{"role":"user","content":"hi"}]})");
  ASSERT_EQ(r.status_code, 200);
  auto frames = parse_sse(r.body);
  ASSERT_TRUE(frames.size() >= 4);
  ASSERT_EQ(frames.back().data, std::string("[DONE]"));

  std::string first_id;
  std::string first_model;
  size_t keepalives = 0;
  for (size_t i = 0; i + 1 < frames.size(); ++i) {
    auto j = JsonValue::parse(frames[i].data);
    ASSERT_TRUE(j.ok());
    const auto* id = j.value().find("id");
    const auto* model = j.value().find("model");
    ASSERT_TRUE(id && id->is_string() && model && model->is_string());
    if (i == 0) {
      first_id = id->as_string();
      first_model = model->as_string();
      ASSERT_EQ(first_model, std::string("my-alias"));
    }
    ASSERT_EQ(id->as_string(), first_id);        // strict SDKs drop chunks with a different id
    ASSERT_EQ(model->as_string(), first_model);
    const auto* choices = j.value().find("choices");
    ASSERT_TRUE(choices && choices->is_array() && choices->as_array().size() == 1);
    const auto* delta = choices->as_array()[0].find("delta");
    ASSERT_TRUE(delta && delta->is_object());
    const auto* role = delta->find("role");
    const auto* content = delta->find("content");
    if (i > 0 && role != nullptr && content != nullptr && content->is_string() &&
        content->as_string().empty()) {
      ASSERT_EQ(role->as_string(), std::string("assistant"));
      ASSERT_TRUE(choices->as_array()[0].find("finish_reason")->is_null());
      ++keepalives;
    }
  }
  ASSERT_TRUE(keepalives >= 1);  // the three incomplete-codepoint steps must not suppress them
  srv.stop();
}

ARCJET_TEST(anthropic_keepalive_pings_are_sent_even_while_text_is_incomplete) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<MockInferenceEngine>();
  engine->set_scripted_tokens(emoji_script());
  engine->set_step_delay_ms(15);
  ServerConfig cfg = base_config();
  cfg.keepalive_interval_ms = 10;
  HttpServer srv(cfg, tok, engine);
  ASSERT_TRUE(srv.start().ok());

  auto r = http_request(srv.bound_port(), "POST", "/v1/messages",
                        user_only_body(2, true, 64));
  ASSERT_EQ(r.status_code, 200);
  auto evs = parse_sse(r.body);
  ASSERT_EQ(check_anthropic_stream(evs), std::string(""));
  size_t pings = 0;
  for (const auto& e : evs) pings += (e.event == "ping") ? 1u : 0u;
  ASSERT_TRUE(pings >= 2);  // the opening ping + at least one keepalive
  srv.stop();
}

// ================================ Anthropic wire conformance ====================================

// Request modelled on what Claude Code 2.1.341 really sends (recorded against a local fake
// endpoint on 2026-12-10; the recording is not committed because it holds ids and paths):
// `?beta=true`, a leading attribution system block, adaptive thinking, context_management,
// output_config, metadata, cache_control everywhere, and role:"system" messages inside `messages`.
static const char* kClaudeCodeShapedBody = R"({
  "model": "Qwen4-35B-A3B",
  "max_tokens": 32000,
  "stream": true,
  "metadata": {"user_id": "{\"device_id\":\"d\",\"session_id\":\"s\"}"},
  "thinking": {"type": "adaptive", "display": "omitted"},
  "context_management": {"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]},
  "output_config": {"effort": "high"},
  "system": [
    {"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1.341.373; cc_entrypoint=sdk-cli;"},
    {"type": "text", "text": "You are a Claude agent, built on Anthropic's Claude Agent SDK.", "cache_control": {"type": "ephemeral"}},
    {"type": "text", "text": "You are an agent working with the user toward their goals.", "cache_control": {"type": "ephemeral"}}
  ],
  "tools": [
    {"name": "Read", "description": "Read a file", "input_schema": {"type": "object", "properties": {"file_path": {"type": "string"}}, "required": ["file_path"], "additionalProperties": false}, "cache_control": {"type": "ephemeral"}},
    {"name": "DeferredToolPlaceholder", "description": "placeholder", "input_schema": {"type": "object", "properties": {}}, "defer_loading": true, "eager_input_streaming": true}
  ],
  "messages": [
    {"role": "user", "content": [
      {"type": "text", "text": "<system-reminder>\nAttribution note\n</system-reminder>"},
      {"type": "text", "text": "Read CLAUDE.md"}
    ]},
    {"role": "system", "content": [{"type": "text", "text": "# Environment\nPlatform: darwin", "cache_control": {"type": "ephemeral"}}]}
  ]
})";

static std::vector<uint32_t> think_text_tool_script() {
  std::vector<uint32_t> t;
  for (unsigned char c : std::string("plan read")) t.push_back(c);
  t.push_back(248069u);  // </think>
  for (unsigned char c : std::string("Reading file.")) t.push_back(c);
  t.push_back(248058u);  // <tool_call>
  for (unsigned char c : std::string("\n<function=Read>\n<parameter=file_path>\nCLAUDE.md\n</parameter>\n</function>\n")) {
    t.push_back(c);
  }
  t.push_back(248059u);  // </tool_call>
  t.push_back(Qwen4Config::im_end_token_id);
  return t;
}

ARCJET_TEST(anthropic_stream_follows_the_messages_sse_grammar_for_a_claude_code_shaped_request) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<MockInferenceEngine>();
  engine->set_scripted_tokens(think_text_tool_script());
  HttpServer srv(base_config(), tok, engine);
  ASSERT_TRUE(srv.start().ok());

  auto r = http_request(srv.bound_port(), "POST", "/v1/messages?beta=true", kClaudeCodeShapedBody);
  ASSERT_EQ(r.status_code, 200);
  ASSERT_TRUE(r.headers.find("text/event-stream") != std::string::npos);
  auto evs = parse_sse(r.body);
  ASSERT_EQ(check_anthropic_stream(evs), std::string(""));

  std::vector<std::string> block_types;
  std::string tool_json;
  std::string tool_id;
  bool thinking_has_signature_field = false;
  for (const auto& e : evs) {
    auto j = JsonValue::parse(e.data);
    ASSERT_TRUE(j.ok());
    if (e.event == "message_start") {
      const auto* u = j.value().find("message")->find("usage");
      ASSERT_TRUE(u->find("input_tokens") && u->find("cache_creation_input_tokens") &&
                  u->find("cache_read_input_tokens") && u->find("output_tokens"));
      ASSERT_EQ(j.value().find("message")->find("model")->as_string(), std::string("Qwen4-35B-A3B"));
    } else if (e.event == "content_block_start") {
      const auto* cb = j.value().find("content_block");
      block_types.push_back(cb->find("type")->as_string());
      if (block_types.back() == "thinking") {
        const auto* sig = cb->find("signature");
        thinking_has_signature_field = sig != nullptr && sig->is_string();
      }
      if (block_types.back() == "tool_use") {
        tool_id = cb->find("id")->as_string();
        ASSERT_TRUE(cb->find("input") && cb->find("input")->is_object());
      }
    } else if (e.event == "content_block_delta") {
      const auto* d = j.value().find("delta");
      if (d->find("type")->as_string() == "input_json_delta") {
        tool_json += d->find("partial_json")->as_string();
      }
    } else if (e.event == "message_delta") {
      ASSERT_EQ(j.value().find("delta")->find("stop_reason")->as_string(), std::string("tool_use"));
      ASSERT_TRUE(j.value().find("usage")->find("output_tokens")->as_int() > 0);
    }
  }
  ASSERT_EQ(block_types.size(), size_t(3));
  ASSERT_EQ(block_types[0], std::string("thinking"));
  ASSERT_EQ(block_types[1], std::string("text"));
  ASSERT_EQ(block_types[2], std::string("tool_use"));
  ASSERT_TRUE(thinking_has_signature_field);  // real API starts thinking blocks with signature ""
  ASSERT_TRUE(tool_id.rfind("toolu_", 0) == 0);
  auto input = JsonValue::parse(tool_json);
  ASSERT_TRUE(input.ok());
  ASSERT_EQ(input.value().find("file_path")->as_string(), std::string("CLAUDE.md"));

  // Same request, non-streaming: identical block structure, thinking carries `signature`.
  std::string ns = kClaudeCodeShapedBody;
  const auto pos = ns.find("\"stream\": true");
  ASSERT_TRUE(pos != std::string::npos);
  ns.replace(pos, 14, "\"stream\": false");
  engine->set_scripted_tokens(think_text_tool_script());
  auto nr = http_request(srv.bound_port(), "POST", "/v1/messages", ns);
  ASSERT_EQ(nr.status_code, 200);
  auto nj = JsonValue::parse(nr.body);
  ASSERT_TRUE(nj.ok());
  const auto& content = nj.value().find("content")->as_array();
  ASSERT_EQ(content.size(), size_t(3));
  ASSERT_EQ(content[0].find("type")->as_string(), std::string("thinking"));
  ASSERT_TRUE(content[0].find("signature") != nullptr);
  ASSERT_EQ(nj.value().find("stop_reason")->as_string(), std::string("tool_use"));
  ASSERT_TRUE(nj.value().find("stop_sequence")->is_null());
  srv.stop();
}

ARCJET_TEST(anthropic_request_tolerates_unknown_fields_and_block_types) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<MockInferenceEngine>();
  engine->set_scripted_tokens(bytes_of("fine"));
  HttpServer srv(base_config(), tok, engine);
  ASSERT_TRUE(srv.start().ok());

  const std::string body = R"({
    "model": "claude-opus-4-5", "max_tokens": 64, "stream": false,
    "service_tier": "auto", "container": null, "mcp_servers": [], "betas": ["x"],
    "some_future_field": {"nested": [1, 2, 3]},
    "tools": [{"type": "web_search_20250305", "name": "web_search", "max_uses": 5}],
    "messages": [
      {"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}},
        {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "doc"}},
        {"type": "text", "text": "hello"}
      ]},
      {"role": "assistant", "content": [
        {"type": "redacted_thinking", "data": "opaque"},
        {"type": "thinking", "thinking": "hmm", "signature": "sig"},
        {"type": "text", "text": "hi"},
        {"type": "server_tool_use", "id": "srv_1", "name": "web_search", "input": {}}
      ]},
      {"role": "user", "content": "and now?"}
    ]
  })";
  auto r = http_request(srv.bound_port(), "POST", "/v1/messages", body);
  ASSERT_EQ(r.status_code, 200);
  auto j = JsonValue::parse(r.body);
  ASSERT_TRUE(j.ok());
  ASSERT_EQ(j.value().find("model")->as_string(), std::string("claude-opus-4-5"));  // echoed, as the real API does
  ASSERT_EQ(j.value().find("stop_reason")->as_string(), std::string("end_turn"));
  // A picture this server cannot look at is not dropped in silence: the model reads a note.
  const std::string prompt = tok.decode(engine->last_prompt_tokens(), false);
  ASSERT_TRUE(prompt.find("[picture left out: pictures are switched off on this server]hello") != std::string::npos);
  srv.stop();
}

// ================================ model listing and error shapes ================================

ARCJET_TEST(model_listing_serves_openai_and_anthropic_clients_and_unknown_routes_404_in_both_shapes) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<MockInferenceEngine>();
  HttpServer srv(base_config(), tok, engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();

  auto list = http_request(port, "GET", "/v1/models");
  ASSERT_EQ(list.status_code, 200);
  auto lj = JsonValue::parse(list.body);
  ASSERT_TRUE(lj.ok());
  ASSERT_EQ(lj.value().find("object")->as_string(), std::string("list"));  // OpenAI clients
  ASSERT_TRUE(lj.value().find("has_more") != nullptr);                     // Anthropic clients
  ASSERT_EQ(lj.value().find("has_more")->as_bool(), false);
  const auto& m = lj.value().find("data")->as_array();
  ASSERT_EQ(m.size(), size_t(1));
  ASSERT_EQ(m[0].find("id")->as_string(), std::string("Qwen4-35B-A3B"));
  ASSERT_EQ(m[0].find("object")->as_string(), std::string("model"));
  ASSERT_EQ(m[0].find("type")->as_string(), std::string("model"));
  ASSERT_TRUE(m[0].find("display_name") && m[0].find("display_name")->is_string());
  ASSERT_TRUE(m[0].find("created_at") && m[0].find("created_at")->is_string());
  ASSERT_TRUE(m[0].find("owned_by") != nullptr);
  ASSERT_EQ(lj.value().find("first_id")->as_string(), std::string("Qwen4-35B-A3B"));
  ASSERT_EQ(lj.value().find("last_id")->as_string(), std::string("Qwen4-35B-A3B"));

  auto one = http_request(port, "GET", "/v1/models/Qwen4-35B-A3B");
  ASSERT_EQ(one.status_code, 200);
  auto oj = JsonValue::parse(one.body);
  ASSERT_TRUE(oj.ok());
  ASSERT_EQ(oj.value().find("id")->as_string(), std::string("Qwen4-35B-A3B"));
  ASSERT_EQ(oj.value().find("type")->as_string(), std::string("model"));

  // Unknown model id and unknown routes: a body both SDK families can parse.
  for (const char* path : {"/v1/models/nope", "/v1/messages/batches", "/v1/unknown"}) {
    auto r = http_request(port, "GET", path);
    ASSERT_EQ(r.status_code, 404);
    auto j = JsonValue::parse(r.body);
    ASSERT_TRUE(j.ok());
    ASSERT_EQ(j.value().find("type")->as_string(), std::string("error"));            // Anthropic
    const auto* e = j.value().find("error");
    ASSERT_EQ(e->find("type")->as_string(), std::string("not_found_error"));         // Anthropic
    ASSERT_TRUE(e->find("message")->is_string());                                     // both
    ASSERT_EQ(e->find("code")->as_string(), std::string("not_found"));               // OpenAI
  }
  srv.stop();
}

// ================================ ids ===========================================================

ARCJET_TEST(response_and_tool_call_ids_do_not_repeat_across_requests_or_server_restarts) {
  std::set<std::string> msg_ids;
  std::set<std::string> tool_ids;
  for (int boot = 0; boot < 2; ++boot) {
    auto tok = make_test_tokenizer();
    auto engine = std::make_shared<MockInferenceEngine>();
    HttpServer srv(base_config(), tok, engine);
    ASSERT_TRUE(srv.start().ok());
    for (int i = 0; i < 2; ++i) {
      engine->set_scripted_tokens(think_text_tool_script());
      auto r = http_request(srv.bound_port(), "POST", "/v1/messages",
                            R"({"max_tokens":256,"messages":[{"role":"user","content":"go"}],"tools":[{"name":"Read","input_schema":{"type":"object","properties":{"file_path":{"type":"string"}}}}]})");
      ASSERT_EQ(r.status_code, 200);
      auto j = JsonValue::parse(r.body);
      ASSERT_TRUE(j.ok());
      ASSERT_TRUE(msg_ids.insert(j.value().find("id")->as_string()).second);
      for (const auto& blk : j.value().find("content")->as_array()) {
        if (blk.find("type")->as_string() == "tool_use") {
          ASSERT_TRUE(tool_ids.insert(blk.find("id")->as_string()).second);
        }
      }
    }
    srv.stop();
  }
  ASSERT_EQ(msg_ids.size(), size_t(4));
  ASSERT_EQ(tool_ids.size(), size_t(4));
}

// ================================ abandoned queued requests =====================================

ARCJET_TEST(a_queued_request_whose_client_already_left_never_prefills) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<MockInferenceEngine>();
  engine->set_scripted_tokens(answer_of("ok"));
  engine->set_prefill_delay_ms(300);
  HttpServer srv(base_config(), tok, engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();

  std::thread first([&]() {
    auto r = http_request(port, "POST", "/v1/messages", user_only_body(4, false, 8));
    ASSERT_EQ(r.status_code, 200);
  });
  // Wait until request A is inside its (slow) prefill, holding the engine lock.
  for (int i = 0; i < 200 && engine->prefill_calls() == 0; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  ASSERT_EQ(engine->prefill_calls(), uint64_t(1));

  // Request B queues behind A, then its client gives up (Claude Code's timeout / Esc).
  int fd = connect_localhost(port);
  ASSERT_TRUE(fd >= 0);
  send_raw(fd, build_request(port, "POST", "/v1/messages", user_only_body(6, true, 8)));
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  ::close(fd);

  first.join();
  std::this_thread::sleep_for(std::chrono::milliseconds(150));  // let B's handler wake up
  ASSERT_EQ(engine->prefill_calls(), uint64_t(1));              // B was skipped: no wasted prefill
  srv.stop();
}

// ================================ (d) prefix-match telemetry ====================================

namespace {

JsonValue get_health(uint16_t port) {
  auto r = http_request(port, "GET", "/health");
  auto j = JsonValue::parse(r.body);
  if (!j.ok()) throw std::runtime_error("health body is not JSON: " + r.body);
  return std::move(j.value());
}

const JsonValue& pm_last(const JsonValue& health) {
  const JsonValue* pm = health.find("prefix_match");
  ASSERT_TRUE(pm != nullptr);
  const JsonValue* last = pm->find("last");
  ASSERT_TRUE(last != nullptr);
  return *last;
}

std::string pm_reason(const JsonValue& health) {
  return pm_last(health).find("reason")->as_string();
}

const char* kReadTool =
    R"("tools":[{"name":"Read","description":"Read a file","input_schema":{"type":"object","properties":{"file_path":{"type":"string"}},"required":["file_path"]}}])";

std::string first_turn_body() {
  return std::string(R"({"max_tokens":512,"system":"You are Claude Code, a careful coding agent. Follow the user.",)") +
         kReadTool + R"(,"messages":[{"role":"user","content":"Read CLAUDE.md and summarise it."}]})";
}

// What Claude Code sends next: the assistant message echoed from the response (optionally without
// its thinking block) plus the tool_result and a follow-up question.
std::string second_turn_body(const JsonValue& first_response, bool echo_thinking) {
  std::string blocks;
  for (const auto& blk : first_response.find("content")->as_array()) {
    if (blk.find("type")->as_string() == "thinking" && !echo_thinking) continue;
    if (!blocks.empty()) blocks += ",";
    blocks += blk.dump();
  }
  std::string tool_id;
  for (const auto& blk : first_response.find("content")->as_array()) {
    if (blk.find("type")->as_string() == "tool_use") tool_id = blk.find("id")->as_string();
  }
  return std::string(R"({"max_tokens":512,"system":"You are Claude Code, a careful coding agent. Follow the user.",)") +
         kReadTool + R"(,"messages":[{"role":"user","content":"Read CLAUDE.md and summarise it."},)" +
         R"({"role":"assistant","content":[)" + blocks + R"(]},)" +
         R"({"role":"user","content":[{"type":"tool_result","tool_use_id":")" + tool_id +
         R"(","content":"# ARCJet inference engine"},{"type":"text","text":"Now summarise."}]}]})";
}

}  // namespace

// ================================ keepalive DURING prefill and queueing ===========================
//
// A cold 200K-token prompt takes ~12 minutes to read. Until the first generated token the server used
// to send nothing, so a client with a byte-idle limit gave up and retried. The server now commits the
// response after one keepalive interval and sends a keepalive frame every interval until the engine
// is done. `http_request` reads to the end of the response, so it cannot see this: these tests read
// the socket INCREMENTALLY while the mock engine is held inside prefill, and only release it once the
// keepalive frames have arrived (no timing assumptions beyond a generous 20 s ceiling).

namespace {

// A response read incrementally, so a test can inspect what has arrived so far.
struct LiveStream {
  int fd = -1;
  std::string raw;
  bool eof = false;

  LiveStream(uint16_t port, const std::string& path, const std::string& body) {
    fd = connect_localhost(port);
    if (fd >= 0) send_raw(fd, build_request(port, "POST", path, body));
  }
  LiveStream(const LiveStream&) = delete;
  LiveStream& operator=(const LiveStream&) = delete;
  ~LiveStream() { close_now(); }
  void close_now() {
    if (fd >= 0) ::close(fd);
    fd = -1;
  }

  // Reads until `done(raw)` is true, the server closes, or `limit` passes. Returns done(raw).
  bool read_until(const std::function<bool(const std::string&)>& done,
                  std::chrono::milliseconds limit = std::chrono::seconds(20)) {
    const auto deadline = std::chrono::steady_clock::now() + limit;
    while (!done(raw) && !eof && std::chrono::steady_clock::now() < deadline) {
      pollfd p{fd, POLLIN, 0};
      if (::poll(&p, 1, 50) > 0) {
        char buf[4096];
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n > 0) raw.append(buf, static_cast<size_t>(n));
        else eof = true;
      }
    }
    return done(raw);
  }
  bool read_to_end(std::chrono::milliseconds limit = std::chrono::seconds(30)) {
    read_until([](const std::string&) { return false; }, limit);
    return eof;
  }
  std::string body() const {
    const auto p = raw.find("\r\n\r\n");
    return p == std::string::npos ? std::string() : raw.substr(p + 4);
  }
};

size_t count_of(const std::string& hay, const std::string& needle) {
  size_t n = 0;
  for (size_t p = hay.find(needle); p != std::string::npos; p = hay.find(needle, p + needle.size())) ++n;
  return n;
}

ServerConfig fast_keepalive_config() {
  ServerConfig cfg = base_config();
  cfg.keepalive_interval_ms = 20;
  return cfg;
}

}  // namespace

ARCJET_TEST(anthropic_stream_gets_pings_while_the_engine_is_still_reading_the_prompt) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<MockInferenceEngine>();
  engine->set_scripted_tokens(bytes_of("done"));
  HttpServer srv(fast_keepalive_config(), tok, engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();
  const uint64_t prompt_tokens = count_tokens_for(port, 5);

  engine->hold_prefill();
  LiveStream s(port, "/v1/messages", user_only_body(5, true, 16));
  ASSERT_TRUE(s.fd >= 0);
  ASSERT_TRUE(s.read_until([](const std::string& r) { return count_of(r, "event: ping\n") >= 3; }));

  // WHILE the engine is still in prefill: the response is committed (HTTP 200, SSE) and alive, but
  // nothing that depends on the prefill result has been sent.
  ASSERT_EQ(engine->prefill_calls(), uint64_t(1));
  ASSERT_TRUE(s.raw.rfind("HTTP/1.1 200 OK\r\n", 0) == 0);
  ASSERT_TRUE(s.raw.find("Content-Type: text/event-stream") != std::string::npos);
  ASSERT_TRUE(s.raw.find("event: message_start") == std::string::npos);
  ASSERT_EQ(engine->decode_calls(), uint64_t(0));

  engine->release_prefill();
  ASSERT_TRUE(s.read_to_end());
  const auto evs = parse_sse(s.body());
  ASSERT_EQ(check_anthropic_stream(evs), std::string(""));
  // The pings come before message_start; message_start still carries the exact post-prefill usage
  // (the cache split is only known once prefill is done, and clients/harnesses read it from there).
  size_t pings_before_start = 0;
  for (const auto& e : evs) {
    if (e.event == "message_start") break;
    if (e.event == "ping") ++pings_before_start;
  }
  ASSERT_TRUE(pings_before_start >= 3);
  for (const auto& e : evs) {
    if (e.event != "message_start") continue;
    auto j = JsonValue::parse(e.data);
    ASSERT_TRUE(j.ok());
    const auto* u = j.value().find("message")->find("usage");
    ASSERT_EQ(static_cast<uint64_t>(u->find("input_tokens")->as_int() + u->find("cache_read_input_tokens")->as_int()),
              prompt_tokens);
  }

  const JsonValue h = get_health(port);
  const JsonValue* ka = h.find("prefill_keepalive");
  ASSERT_TRUE(ka != nullptr);
  ASSERT_EQ(ka->find("streams_opened_early")->as_int(), int64_t(1));
  ASSERT_TRUE(ka->find("frames_sent")->as_int() >= 3);
  srv.stop();
}

ARCJET_TEST(openai_stream_gets_role_chunk_then_keepalive_chunks_while_the_engine_is_still_reading) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<MockInferenceEngine>();
  engine->set_scripted_tokens(answer_of("done"));
  HttpServer srv(fast_keepalive_config(), tok, engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();

  engine->hold_prefill();
  LiveStream s(port, "/v1/chat/completions", openai_user_only_body(5, true, 16));
  ASSERT_TRUE(s.fd >= 0);
  ASSERT_TRUE(s.read_until([](const std::string& r) { return count_of(r, "data: {") >= 4; }));
  ASSERT_EQ(engine->prefill_calls(), uint64_t(1));
  ASSERT_TRUE(s.raw.rfind("HTTP/1.1 200 OK\r\n", 0) == 0);

  engine->release_prefill();
  ASSERT_TRUE(s.read_to_end());
  const auto frames = parse_sse(s.body());
  ASSERT_TRUE(frames.size() >= 6);
  ASSERT_EQ(frames.back().data, std::string("[DONE]"));

  std::string id0, model0;
  size_t role_only = 0, keepalives = 0;
  std::string text;
  for (size_t i = 0; i + 1 < frames.size(); ++i) {
    auto j = JsonValue::parse(frames[i].data);
    ASSERT_TRUE(j.ok());
    if (i == 0) {
      id0 = j.value().find("id")->as_string();
      model0 = j.value().find("model")->as_string();
    }
    ASSERT_EQ(j.value().find("id")->as_string(), id0);  // one stream, one id, from the first byte
    ASSERT_EQ(j.value().find("model")->as_string(), model0);
    const auto* delta = j.value().find("choices")->as_array()[0].find("delta");
    const auto* role = delta->find("role");
    const auto* content = delta->find("content");
    if (role != nullptr && content == nullptr) ++role_only;
    if (role != nullptr && content != nullptr && content->as_string().empty()) ++keepalives;
    if (role == nullptr && content != nullptr) text += content->as_string();
    if (role == nullptr) {
      if (const auto* rc = delta->find("reasoning_content")) text += rc->as_string();
    }
  }
  ASSERT_EQ(role_only, size_t(1));  // the role chunk opens the stream once, never again after prefill
  ASSERT_TRUE(keepalives >= 2);
  ASSERT_EQ(text, std::string("done"));
  srv.stop();
}

ARCJET_TEST(a_fast_prefill_sends_the_same_bytes_as_before_nothing_early_nothing_extra) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<MockInferenceEngine>();
  engine->set_scripted_tokens(bytes_of("ok"));
  ServerConfig cfg = base_config();  // default 5 s interval: the instant mock prefill finishes first
  HttpServer srv(cfg, tok, engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();

  auto a = http_request(port, "POST", "/v1/messages", user_only_body(5, true, 16));
  ASSERT_EQ(a.status_code, 200);
  const auto aev = parse_sse(a.body);
  ASSERT_TRUE(!aev.empty());
  ASSERT_EQ(aev.front().event, std::string("message_start"));  // no early ping

  auto o = http_request(port, "POST", "/v1/chat/completions", openai_user_only_body(5, true, 16));
  ASSERT_EQ(o.status_code, 200);
  const auto oev = parse_sse(o.body);
  ASSERT_TRUE(oev.size() >= 3);
  auto first = JsonValue::parse(oev.front().data);
  ASSERT_TRUE(first.ok());
  ASSERT_TRUE(first.value().find("choices")->as_array()[0].find("delta")->find("role") != nullptr);

  const JsonValue h = get_health(port);
  ASSERT_EQ(h.find("prefill_keepalive")->find("streams_opened_early")->as_int(), int64_t(0));
  ASSERT_EQ(h.find("prefill_keepalive")->find("frames_sent")->as_int(), int64_t(0));
  srv.stop();
}

ARCJET_TEST(a_stream_queued_behind_a_long_prefill_is_kept_alive_before_it_reaches_the_engine) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<MockInferenceEngine>();
  engine->set_scripted_tokens(answer_of("ok"));
  HttpServer srv(fast_keepalive_config(), tok, engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();

  engine->hold_prefill();
  LiveStream a(port, "/v1/messages", user_only_body(4, true, 8));  // takes the engine and sits in prefill
  ASSERT_TRUE(a.read_until([&](const std::string&) { return engine->prefill_calls() == 1; }));
  LiveStream b(port, "/v1/messages", user_only_body(6, true, 8));  // queues behind A
  ASSERT_TRUE(b.read_until([](const std::string& r) { return count_of(r, "event: ping\n") >= 2; }));
  ASSERT_EQ(engine->prefill_calls(), uint64_t(1));  // B has not been prefilled: the pings came from the queue
  ASSERT_TRUE(b.raw.find("event: message_start") == std::string::npos);

  engine->release_prefill();
  ASSERT_TRUE(a.read_to_end());
  ASSERT_TRUE(b.read_to_end());
  ASSERT_EQ(check_anthropic_stream(parse_sse(a.body())), std::string(""));
  ASSERT_EQ(check_anthropic_stream(parse_sse(b.body())), std::string(""));
  ASSERT_EQ(engine->prefill_calls(), uint64_t(2));
  srv.stop();
}

ARCJET_TEST(a_client_that_leaves_during_prefill_costs_no_decode_and_does_not_hang_the_server) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<MockInferenceEngine>();
  engine->set_scripted_tokens(answer_of("ok"));
  HttpServer srv(fast_keepalive_config(), tok, engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();

  engine->hold_prefill();
  {
    LiveStream gone(port, "/v1/messages", user_only_body(5, true, 16));
    ASSERT_TRUE(gone.read_until([](const std::string& r) { return count_of(r, "event: ping\n") >= 1; }));
    gone.close_now();  // the client gives up (timeout / Esc) while the engine is still reading
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(100));  // several intervals: the helper hits the dead socket
  engine->release_prefill();

  // The abandoned request ends without decoding; the server is still healthy and serves the next one.
  auto ok = http_request(port, "POST", "/v1/messages", user_only_body(5, false, 16));
  ASSERT_EQ(ok.status_code, 200);
  ASSERT_EQ(engine->decode_calls(), uint64_t(4));  // </think>, 'o', 'k', im_end of the second request only
  srv.stop();                                      // returns: no helper thread was left behind
}

ARCJET_TEST(a_prefill_failure_after_the_stream_was_committed_ends_with_an_error_frame) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<MockInferenceEngine>();
  engine->set_scripted_tokens(bytes_of("ok"));
  engine->set_fail_prefill(true);
  HttpServer srv(fast_keepalive_config(), tok, engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();

  engine->hold_prefill();
  LiveStream a(port, "/v1/messages", user_only_body(5, true, 16));
  ASSERT_TRUE(a.read_until([](const std::string& r) { return count_of(r, "event: ping\n") >= 1; }));
  LiveStream o(port, "/v1/chat/completions", openai_user_only_body(5, true, 16));
  ASSERT_TRUE(o.read_until([](const std::string& r) { return count_of(r, "data: {") >= 2; }));  // committed too
  engine->release_prefill();
  ASSERT_TRUE(a.read_to_end());
  ASSERT_TRUE(o.read_to_end());

  ASSERT_TRUE(a.raw.rfind("HTTP/1.1 200 OK\r\n", 0) == 0);  // already committed: an in-stream error is all that is left
  const auto aev = parse_sse(a.body());
  ASSERT_EQ(aev.back().event, std::string("error"));
  auto aj = JsonValue::parse(aev.back().data);
  ASSERT_TRUE(aj.ok());
  ASSERT_EQ(aj.value().find("error")->find("type")->as_string(), std::string("api_error"));
  for (const auto& e : aev) ASSERT_TRUE(e.event != "message_start");

  ASSERT_TRUE(o.raw.rfind("HTTP/1.1 200 OK\r\n", 0) == 0);
  const auto oev = parse_sse(o.body());
  ASSERT_EQ(oev.back().data, std::string("[DONE]"));
  auto oj = JsonValue::parse(oev[oev.size() - 2].data);
  ASSERT_TRUE(oj.ok());
  ASSERT_EQ(oj.value().find("error")->find("code")->as_string(), std::string("prefill_failed"));
  srv.stop();
}

ARCJET_TEST(a_prefill_failure_before_anything_was_sent_is_still_a_real_http_500) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<MockInferenceEngine>();
  engine->set_fail_prefill(true);
  HttpServer srv(base_config(), tok, engine);  // 5 s interval: the failure is instant, nothing was committed
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();
  for (bool stream : {false, true}) {
    auto a = http_request(port, "POST", "/v1/messages", user_only_body(5, stream, 16));
    ASSERT_EQ(a.status_code, 500);
    auto o = http_request(port, "POST", "/v1/chat/completions", openai_user_only_body(5, stream, 16));
    ASSERT_EQ(o.status_code, 500);
  }
  srv.stop();
}

ARCJET_TEST(a_non_streaming_request_is_never_given_early_bytes_and_still_gets_a_real_500) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<MockInferenceEngine>();
  engine->set_scripted_tokens(bytes_of("ok"));
  engine->set_fail_prefill(true);
  HttpServer srv(fast_keepalive_config(), tok, engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();

  engine->hold_prefill();
  LiveStream a(port, "/v1/messages", user_only_body(5, false, 16));
  LiveStream o(port, "/v1/chat/completions", openai_user_only_body(5, false, 16));
  // Many keepalive intervals pass while the engine is busy: a non-streaming client has no stream to
  // keep alive and must receive nothing at all until the real answer.
  ASSERT_TRUE(!a.read_until([](const std::string& r) { return !r.empty(); }, std::chrono::milliseconds(300)));
  ASSERT_TRUE(!o.read_until([](const std::string& r) { return !r.empty(); }, std::chrono::milliseconds(300)));
  engine->release_prefill();
  ASSERT_TRUE(a.read_to_end());
  ASSERT_TRUE(o.read_to_end());
  ASSERT_TRUE(a.raw.rfind("HTTP/1.1 500 ", 0) == 0);
  ASSERT_TRUE(o.raw.rfind("HTTP/1.1 500 ", 0) == 0);
  srv.stop();
}


ARCJET_TEST(prefix_match_round_trip_of_the_servers_own_answer_is_lossless) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<MockInferenceEngine>();
  engine->set_scripted_tokens(think_text_tool_script());
  HttpServer srv(base_config(), tok, engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();

  // Nothing recorded yet.
  auto h0 = get_health(port);
  ASSERT_TRUE(h0.find("prefix_match") != nullptr);
  ASSERT_EQ(h0.find("prefix_match")->find("requests")->as_int(), int64_t(0));
  ASSERT_EQ(pm_last(h0).find("valid")->as_bool(), false);

  auto r1 = http_request(port, "POST", "/v1/messages", first_turn_body());
  ASSERT_EQ(r1.status_code, 200);
  auto j1 = JsonValue::parse(r1.body);
  ASSERT_TRUE(j1.ok());
  ASSERT_TRUE(j1.value().find("timings")->find("prefix_match_reason") != nullptr);
  ASSERT_EQ(j1.value().find("timings")->find("prefix_match_reason")->as_string(), std::string("no_history"));
  ASSERT_EQ(pm_reason(get_health(port)), std::string("no_history"));

  // Turn 2: echo the assistant message back exactly as Claude Code does.
  engine->set_scripted_tokens(bytes_of("All done."));
  auto r2 = http_request(port, "POST", "/v1/messages", second_turn_body(j1.value(), true));
  ASSERT_EQ(r2.status_code, 200);
  auto j2 = JsonValue::parse(r2.body);
  ASSERT_TRUE(j2.ok());
  // If this fails, the server's own parse -> client echo -> re-render is NOT lossless and the
  // 30-turn log would blame the client for a server-side difference.
  ASSERT_EQ(j2.value().find("timings")->find("prefix_match_reason")->as_string(), std::string("reused_all"));
  auto h2 = get_health(port);
  ASSERT_EQ(pm_reason(h2), std::string("reused_all"));
  const auto& last = pm_last(h2);
  ASSERT_TRUE(last.find("matched_tokens")->as_int() > 100);
  ASSERT_EQ(last.find("matched_tokens")->as_int(),
            last.find("previous_prompt_tokens")->as_int() + last.find("previous_generated_tokens")->as_int());
  ASSERT_TRUE(last.find("cached_tokens") != nullptr);
  const auto* pm = h2.find("prefix_match");
  ASSERT_EQ(pm->find("requests")->as_int(), int64_t(2));
  ASSERT_EQ(pm->find("reasons")->find("no_history")->as_int(), int64_t(1));
  ASSERT_EQ(pm->find("reasons")->find("reused_all")->as_int(), int64_t(1));
  for (const char* key : {"system_changed", "edited", "identical_prompt", "thinking_stripped",
                          "retokenized", "render_drift"}) {
    ASSERT_TRUE(pm->find("reasons")->find(key) != nullptr);
  }
  ASSERT_TRUE(pm->find("prompt_tokens")->as_int() > 0);
  ASSERT_TRUE(pm->find("potential_hit_ratio")->as_double() > 0.0);
  ASSERT_TRUE(pm->find("cached_hit_ratio")->as_double() >= 0.0);
  srv.stop();
}

ARCJET_TEST(prefix_match_names_a_client_that_strips_the_thinking_block) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<MockInferenceEngine>();
  engine->set_scripted_tokens(think_text_tool_script());
  HttpServer srv(base_config(), tok, engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();

  auto r1 = http_request(port, "POST", "/v1/messages", first_turn_body());
  ASSERT_EQ(r1.status_code, 200);
  auto j1 = JsonValue::parse(r1.body);
  ASSERT_TRUE(j1.ok());

  engine->set_scripted_tokens(bytes_of("All done."));
  auto r2 = http_request(port, "POST", "/v1/messages", second_turn_body(j1.value(), /*echo_thinking=*/false));
  ASSERT_EQ(r2.status_code, 200);
  auto h = get_health(port);
  ASSERT_EQ(pm_reason(h), std::string("thinking_stripped"));
  // The match still covers the whole previous prompt; only the generated reasoning is lost.
  ASSERT_EQ(pm_last(h).find("matched_tokens")->as_int(), pm_last(h).find("previous_prompt_tokens")->as_int());
  srv.stop();
}

ARCJET_TEST(prefix_match_sees_through_an_interleaved_side_request_while_the_engine_cache_cannot) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<MockInferenceEngine>();
  engine->set_scripted_tokens(think_text_tool_script());
  HttpServer srv(base_config(), tok, engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();

  auto r1 = http_request(port, "POST", "/v1/messages", first_turn_body());
  auto j1 = JsonValue::parse(r1.body);
  ASSERT_TRUE(j1.ok());

  // A side request (title generation, subagent...) with an unrelated prompt arrives in between.
  engine->set_scripted_tokens(bytes_of("Title"));
  auto side = http_request(port, "POST", "/v1/messages",
                           R"({"max_tokens":16,"system":"Generate a short title.","messages":[{"role":"user","content":"fix the build"}]})");
  ASSERT_EQ(side.status_code, 200);
  ASSERT_EQ(pm_reason(get_health(port)), std::string("no_history"));

  engine->set_scripted_tokens(bytes_of("All done."));
  auto r2 = http_request(port, "POST", "/v1/messages", second_turn_body(j1.value(), true));
  ASSERT_EQ(r2.status_code, 200);
  auto h = get_health(port);
  ASSERT_EQ(pm_reason(h), std::string("reused_all"));       // the tracker still finds the conversation
  const auto& last = pm_last(h);
  ASSERT_TRUE(last.find("cached_tokens")->as_int() < last.find("matched_tokens")->as_int());
  srv.stop();
}

namespace {

std::vector<uint32_t> raw_script(const std::vector<std::pair<bool, std::string>>& parts) {
  // (is_special_id, text): special ids are given as decimal text.
  std::vector<uint32_t> out;
  for (const auto& [special, text] : parts) {
    if (special) out.push_back(static_cast<uint32_t>(std::stoul(text)));
    else for (unsigned char c : text) out.push_back(c);
  }
  return out;
}

// Runs turn 1 with `script`, echoes the response back like Claude Code and returns the reason the
// second request's prefix match gave.
std::string round_trip_reason(const std::vector<uint32_t>& script) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<MockInferenceEngine>();
  engine->set_scripted_tokens(script);
  HttpServer srv(base_config(), tok, engine);
  if (!srv.start().ok()) return "start_failed";
  const uint16_t port = srv.bound_port();
  auto r1 = http_request(port, "POST", "/v1/messages", first_turn_body());
  auto j1 = JsonValue::parse(r1.body);
  if (!j1.ok()) return "bad_first_response";

  std::string blocks;
  std::string results;
  for (const auto& blk : j1.value().find("content")->as_array()) {
    if (!blocks.empty()) blocks += ",";
    blocks += blk.dump();
    if (blk.find("type")->as_string() == "tool_use") {
      if (!results.empty()) results += ",";
      results += R"({"type":"tool_result","tool_use_id":")" + blk.find("id")->as_string() +
                 R"(","content":"ok"})";
    }
  }
  engine->set_scripted_tokens(bytes_of("done"));
  const std::string body =
      std::string(R"({"max_tokens":64,"system":"You are Claude Code, a careful coding agent. Follow the user.",)") +
      kReadTool + R"(,"messages":[{"role":"user","content":"Read CLAUDE.md and summarise it."},)" +
      R"({"role":"assistant","content":[)" + blocks + R"(]},{"role":"user","content":[)" + results +
      R"(]}]})";
  auto r2 = http_request(port, "POST", "/v1/messages", body);
  auto j2 = JsonValue::parse(r2.body);
  srv.stop();
  if (!j2.ok() || j2.value().find("timings") == nullptr) return "bad_second_response";
  return j2.value().find("timings")->find("prefix_match_reason")->as_string();
}

}  // namespace

ARCJET_TEST(prefix_match_round_trip_keeps_the_whitespace_a_real_qwen_answer_has) {
  // Qwen answers start their reasoning with a newline and pad `</think>` and `<tool_call>` with
  // blank lines. Losing any of that on the way through parse -> client -> re-render would make every
  // agent turn re-prefill its own previous answer.
  const auto script = raw_script({
      {false, "\nThe user wants CLAUDE.md read.\n"}, {true, "248069"},  // </think>
      {false, "\n\nI'll read CLAUDE.md.\n\n"},       {true, "248058"},  // <tool_call>
      {false, "\n<function=Read>\n<parameter=file_path>\nCLAUDE.md\n</parameter>\n</function>\n"},
      {true, "248059"},                                                  // </tool_call>
      {true, std::to_string(Qwen4Config::im_end_token_id)},
  });
  ASSERT_EQ(round_trip_reason(script), std::string("reused_all"));
}

ARCJET_TEST(prefix_match_eliminates_round_trip_drift_via_assistant_turn_cache) {
  // Ticket 50: With Assistant Turn Token-ID Cache + parallel </tool_call>\n<tool_call> fix,
  // both whitespace-only preamble before a tool call and consecutive parallel tool calls preserve
  // exact original assistant token IDs across round trips (`reused_all`, zero `render_drift`).
  const auto ws_only = raw_script({
      {false, "\nplan\n"}, {true, "248069"},                              // </think>
      {false, "\n\n"},     {true, "248058"},                              // <tool_call>
      {false, "\n<function=Read>\n<parameter=file_path>\nCLAUDE.md\n</parameter>\n</function>\n"},
      {true, "248059"},                                                   // </tool_call>
      {true, std::to_string(Qwen4Config::im_end_token_id)},
  });
  ASSERT_EQ(round_trip_reason(ws_only), std::string("reused_all"));

  const std::string call = "\n<function=Read>\n<parameter=file_path>\nCLAUDE.md\n</parameter>\n</function>\n";
  const auto two_calls = raw_script({
      {false, "\nplan\n"}, {true, "248069"}, {false, "\n\nReading both.\n\n"},
      {true, "248058"}, {false, call}, {true, "248059"},
      {false, "\n"},
      {true, "248058"}, {false, call}, {true, "248059"},
      {true, std::to_string(Qwen4Config::im_end_token_id)},
  });
  ASSERT_EQ(round_trip_reason(two_calls), std::string("reused_all"));
}

ARCJET_TEST(t40_anthropic_system_billing_header_and_tool_key_drift_preserve_100pct_prefix_cache) {
  unsetenv("ARCJET_STRIP_CC_BILLING_HEADER");
  unsetenv("ARCJET_CANONICAL_TOOLS");

  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<MockInferenceEngine>();
  engine->set_scripted_tokens(bytes_of("ok"));
  HttpServer srv(base_config(), tok, engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();

  // Request 1: Claude Code 3-block system array WITH random 3-char attribution hash `.373` + tool key order A.
  const std::string req1 = R"({
    "model": "Qwen4-35B-A3B",
    "max_tokens": 32,
    "thinking": {"type": "disabled"},
    "system": [
      {"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1.341.373; cc_entrypoint=sdk-cli;"},
      {"type": "text", "text": "You are a Claude agent, built on Anthropic's Claude Agent SDK. Long shared system context for prefix cache verification across sessions."},
      {"type": "text", "text": " Always follow repository coding standards."}
    ],
    "tools": [
      {"name": "Read", "description": "Read a file", "input_schema": {"type": "object", "properties": {"file_path": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["file_path"]}}
    ],
    "messages": [{"role": "user", "content": "First turn question"}]
  })";

  // Request 2: Different session attribution hash `.99f` (or omitted header) + reordered tool input_schema keys!
  const std::string req2 = R"({
    "model": "Qwen4-35B-A3B",
    "max_tokens": 32,
    "thinking": {"type": "disabled"},
    "system": [
      {"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1.341.99f; cc_entrypoint=cli;"},
      {"type": "text", "text": "You are a Claude agent, built on Anthropic's Claude Agent SDK. Long shared system context for prefix cache verification across sessions."},
      {"type": "text", "text": " Always follow repository coding standards."}
    ],
    "tools": [
      {"name": "Read", "description": "Read a file", "input_schema": {"required": ["file_path"], "properties": {"limit": {"type": "integer"}, "file_path": {"type": "string"}}, "type": "object"}}
    ],
    "messages": [{"role": "user", "content": "Second turn question"}]
  })";

  auto r1 = http_request(port, "POST", "/v1/messages", req1);
  ASSERT_EQ(r1.status_code, 200);
  auto r2 = http_request(port, "POST", "/v1/messages", req2);
  ASSERT_EQ(r2.status_code, 200);
  auto j2 = JsonValue::parse(r2.body);
  ASSERT_TRUE(j2.ok());
  // Must NOT fail with `system_changed`: full system + tools prefix is cached!
  const std::string reason = j2.value().find("timings")->find("prefix_match_reason")->as_string();
  ASSERT_TRUE(reason != "system_changed");
  ASSERT_TRUE(j2.value().find("usage")->find("cache_read_input_tokens")->as_int() > 50);
  srv.stop();
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
