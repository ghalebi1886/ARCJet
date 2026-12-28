#include "arcjet/types.h"
#include "http_server.h"
#include "json.h"
#include "mock_engine.h"
#include "test_harness.h"
#include "tokenizer.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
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

HttpResponse http_request(uint16_t port, const std::string& method,
                          const std::string& path, const std::string& body = "") {
  int fd = connect_localhost(port);
  if (fd < 0) return {};

  std::ostringstream req;
  req << method << " " << path << " HTTP/1.1\r\n"
      << "Host: 127.0.0.1:" << port << "\r\n"
      << "Connection: close\r\n";
  if (!body.empty() || method == "POST") {
    req << "Content-Type: application/json\r\n"
        << "Content-Length: " << body.size() << "\r\n";
  }
  req << "\r\n" << body;
  std::string raw_req = req.str();

  size_t sent = 0;
  while (sent < raw_req.size()) {
    ssize_t n = ::send(fd, raw_req.data() + sent, raw_req.size() - sent, 0);
    if (n <= 0) break;
    sent += static_cast<size_t>(n);
  }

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

BpeTokenizer make_test_tokenizer() {
  // Use built-in byte fallback (256 bytes + 248044, 248045, 248046, <think>, </think>)
  return BpeTokenizer::create_qwen4_byte_fallback();
}

}  // namespace

ARCJET_TEST(http_server_health_and_models_endpoints) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<MockInferenceEngine>();
  ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.model_id = "Qwen4-35B-A3B";
  cfg.dtype = "mock-q4";
  cfg.context_len = 32768;
  cfg.mtp_enabled = true;

  HttpServer srv(cfg, tok, engine);
  auto start_res = srv.start();
  ASSERT_TRUE(start_res.ok());
  uint16_t port = srv.bound_port();
  ASSERT_TRUE(port > 0);

  auto health = http_request(port, "GET", "/health");
  ASSERT_EQ(health.status_code, 200);
  auto hjson = JsonValue::parse(health.body);
  ASSERT_TRUE(hjson.ok());
  ASSERT_EQ(hjson.value().find("status")->as_string(), std::string("ready"));
  ASSERT_EQ(hjson.value().find("model")->as_string(), std::string("Qwen4-35B-A3B"));
  ASSERT_EQ(hjson.value().find("dtype")->as_string(), std::string("mock-q4"));
  // Ticket 01: /health reports the last-request block; empty before any request.
  const auto* last = hjson.value().find("last_request");
  ASSERT_TRUE(last != nullptr);
  ASSERT_EQ(last->find("valid")->as_bool(), false);
  ASSERT_EQ(hjson.value().find("context_len")->as_int(), int64_t(32768));
  ASSERT_TRUE(hjson.value().find("mtp_enabled")->as_bool());
  ASSERT_TRUE(hjson.value().find("mem_available_mib")->as_int() >= 0);
  const auto* ssd_obj = hjson.value().find("ssd_prefix_cache");
  ASSERT_TRUE(ssd_obj != nullptr);
  ASSERT_TRUE(ssd_obj->find("obsolete_purged") != nullptr);
  ASSERT_EQ(ssd_obj->find("obsolete_purged")->as_int(), int64_t(0));
  const auto* v14_obj = hjson.value().find("v14");
  ASSERT_TRUE(v14_obj != nullptr);
  ASSERT_EQ(v14_obj->find("kv_quant_mode")->as_string(), std::string("fp16"));
  ASSERT_EQ(v14_obj->find("kv_binding")->as_string(), std::string("contiguous"));
  ASSERT_EQ(v14_obj->find("hi4_lo4_lm_head")->as_bool(), false);
  ASSERT_EQ(v14_obj->find("hadamard_w4")->as_bool(), false);
  ASSERT_EQ(v14_obj->find("qk_smooth_fold")->as_bool(), false);
  ASSERT_EQ(v14_obj->find("io_uring_weights")->as_bool(), false);
  ASSERT_EQ(v14_obj->find("dual_pivot_sampling")->as_bool(), false);
  ASSERT_EQ(v14_obj->find("cb_events")->as_bool(), false);

  auto models = http_request(port, "GET", "/v1/models");
  ASSERT_EQ(models.status_code, 200);
  auto mjson = JsonValue::parse(models.body);
  ASSERT_TRUE(mjson.ok());
  ASSERT_EQ(mjson.value().find("object")->as_string(), std::string("list"));
  const auto* data = mjson.value().find("data");
  ASSERT_TRUE(data && data->is_array() && data->as_array().size() == 1);
  ASSERT_EQ(data->as_array()[0].find("id")->as_string(), std::string("Qwen4-35B-A3B"));

  auto not_found = http_request(port, "GET", "/unknown");
  ASSERT_EQ(not_found.status_code, 404);

  srv.stop();
}

// v2.0 T04 (#211): quoted `</think>` tags, on both protocols, streaming and not.
namespace {
struct Reply {
  int status = 0;
  std::string reasoning;
  std::string content;
  std::vector<std::string> calls;  // tool names, in order
};

std::string str_at(const JsonValue* v, const char* key) {
  const auto* f = v != nullptr ? v->find(key) : nullptr;
  return (f != nullptr && f->is_string()) ? f->as_string() : std::string();
}

void add_openai(const JsonValue& m, Reply& r) {
  r.reasoning += str_at(&m, "reasoning_content");
  r.content += str_at(&m, "content");
  const auto* tcs = m.find("tool_calls");
  if (tcs == nullptr || !tcs->is_array()) return;
  for (const auto& tc : tcs->as_array()) {
    const std::string name = str_at(tc.find("function"), "name");
    if (!name.empty()) r.calls.push_back(name);
  }
}

Reply ask(uint16_t port, bool anthropic, bool stream, bool tools, uint32_t think_budget = 0u) {
  std::string body = std::string(R"({"max_tokens":400,"messages":[{"role":"user","content":"q"}])") +
                     R"(,"stream":)" + (stream ? "true" : "false");
  if (think_budget != 0u) {
    body += R"(,"thinking":{"type":"enabled","budget_tokens":)" + std::to_string(think_budget) + "}";
  } else if (anthropic) {
    body += R"(,"thinking":{"type":"enabled","budget_tokens":1024})";
  }
  const std::string schema = R"({"type":"object","properties":{}})";
  if (tools && anthropic) {
    body += R"(,"tools":[{"name":"get_time","input_schema":)" + schema + "}]";
  } else if (tools) {
    body += R"(,"tools":[{"type":"function","function":{"name":"get_time","parameters":)" + schema + "}}]";
  }
  const auto resp = http_request(port, "POST",
                                 anthropic ? "/v1/messages" : "/v1/chat/completions", body + "}");
  Reply r;
  r.status = resp.status_code;
  std::vector<std::string> docs;
  if (stream) {
    std::istringstream in(resp.body);
    for (std::string line; std::getline(in, line);) {
      if (line.rfind("data: {", 0) == 0) docs.push_back(line.substr(6));
    }
  } else {
    docs.push_back(resp.body);
  }
  for (const auto& d : docs) {
    auto parsed = JsonValue::parse(d);
    ASSERT_TRUE(parsed.ok());
    const JsonValue& o = parsed.value();
    if (!anthropic) {
      const auto* ch = o.find("choices");
      if (ch == nullptr || ch->as_array().empty()) continue;
      const auto* m = ch->as_array()[0].find(stream ? "delta" : "message");
      if (m != nullptr) add_openai(*m, r);
      continue;
    }
    std::vector<const JsonValue*> blocks;
    if (const auto* c = o.find("content"); c != nullptr && c->is_array()) {
      for (const auto& b : c->as_array()) blocks.push_back(&b);
    }
    if (const auto* b = o.find("content_block")) blocks.push_back(b);
    if (const auto* b = o.find("delta")) blocks.push_back(b);
    for (const auto* b : blocks) {
      r.reasoning += str_at(b, "thinking");
      r.content += str_at(b, "text");
      if (str_at(b, "type") == "tool_use") r.calls.push_back(str_at(b, "name"));
    }
  }
  return r;
}

// "@T"/"@t" = <think> tags, "@O"/"@C" = <tool_call> tags, "@S" = <|im_start|>, "@H" = hidden <|endoftext|>; ends with <|im_end|>.
std::vector<uint32_t> think_script(std::string_view text) {
  std::vector<uint32_t> out;
  for (size_t i = 0; i < text.size(); ++i) {
    if (text[i] != '@') {
      out.push_back(static_cast<unsigned char>(text[i]));
      continue;
    }
    const char m = text[++i];
    out.push_back(m == 't'   ? 248069u
                  : m == 'T' ? 248068u
                  : m == 'O' ? 248058u
                  : m == 'C' ? 248059u
                  : m == 'H' ? 248044u
                             : Qwen4Config::im_start_token_id);
  }
  out.push_back(Qwen4Config::im_end_token_id);
  return out;
}

template <typename Fn>
void for_each_mode(Fn&& fn) {
  for (bool anthropic : {false, true}) {
    for (bool stream : {false, true}) fn(anthropic, stream);
  }
}
}  // namespace

ARCJET_TEST(http_server_quoted_think_close_token_stays_in_reasoning) {
  auto engine = std::make_shared<MockInferenceEngine>();
  ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  auto tok = make_test_tokenizer();
  tok.set_stop_tokens({Qwen4Config::im_end_token_id, Qwen4Config::im_start_token_id});
  HttpServer srv(cfg, tok, engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();
  const std::string call = "@O\n<function=get_time>\n</function>\n@C";

  for_each_mode([&](bool anthropic, bool stream) {
    for (bool tools : {false, true}) {
      engine->set_scripted_tokens(think_script("quoted `@t` inside reasoning@tANSWER"));
      auto r = ask(port, anthropic, stream, tools);
      ASSERT_EQ(r.status, 200);
      ASSERT_EQ(r.reasoning, std::string("quoted `</think>` inside reasoning"));
      ASSERT_EQ(r.content, std::string("ANSWER"));

      // The answer is never lost to a stray backtick.
      engine->set_scripted_tokens(think_script("say `foo@t`bar` is the answer"));
      r = ask(port, anthropic, stream, tools);
      ASSERT_EQ(r.content, std::string("`bar` is the answer"));

      // A special token the client never sees, between the backtick and the tag: thinking ends.
      engine->set_scripted_tokens(think_script("a `@H@t`b` is the answer"));
      r = ask(port, anthropic, stream, tools);
      ASSERT_EQ(r.content, std::string("`b` is the answer"));

      // <|im_start|> as a stop: text after a complete quotation. v2.0 T07: directly after a tag that
      // may still be quoted it is text as well (inside thinking it never ends the reply); the tag
      // then counts as a real close, so the rest is visible.
      engine->set_scripted_tokens(think_script("a `@t`@S b@tANSWER"));
      r = ask(port, anthropic, stream, tools);
      ASSERT_EQ(r.reasoning, std::string("a `</think>`<|im_start|> b"));
      ASSERT_EQ(r.content, std::string("ANSWER"));
      engine->set_scripted_tokens(think_script("a `@t@Snever shown"));
      r = ask(port, anthropic, stream, tools);
      ASSERT_EQ(r.reasoning, std::string("a `"));
      ASSERT_EQ(r.content, std::string("<|im_start|>never shown"));
    }

    engine->set_scripted_tokens(
        think_script("The tags `@t` and `@O` are special@tGo.\n" + call + "\n" + call));
    const auto r = ask(port, anthropic, stream, /*tools=*/true);
    ASSERT_EQ(r.reasoning, std::string("The tags `</think>` and `<tool_call>` are special"));
    ASSERT_EQ(r.content.substr(0, 3), std::string("Go."));
    ASSERT_TRUE(r.content.find("get_time") == std::string::npos);
    ASSERT_EQ(r.calls.size(), size_t{2});
    ASSERT_EQ(r.calls[1], std::string("get_time"));

    // Quoted tags must not turn into a call and swallow the answer, wherever thinking ended.
    for (const char* text : {"The `@T@t` pair and `@O` tag. Fine.@tANSWER",
                             "The `@t tag` and `@O` tag. Fine.@tANSWER"}) {
      engine->set_scripted_tokens(think_script(text));
      const auto q = ask(port, anthropic, stream, /*tools=*/true);
      ASSERT_EQ(q.calls.size(), size_t{0});
      ASSERT_TRUE(q.content.ends_with("ANSWER"));
    }
    engine->set_scripted_tokens(think_script("ok@tI run `ls` ` now" + std::string("\n") + call +
                                             "\nand `ls`" + call));
    ASSERT_EQ(ask(port, anthropic, stream, /*tools=*/true).calls.size(), size_t{2});
  });
  srv.stop();
}

// The thinking budget still ends reasoning that quoted a `</think>` before.
ARCJET_TEST(http_server_quoted_think_close_keeps_the_thinking_budget) {
  auto engine = std::make_shared<MockInferenceEngine>();
  ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  HttpServer srv(cfg, make_test_tokenizer(), engine);
  ASSERT_TRUE(srv.start().ok());
  for_each_mode([&](bool anthropic, bool stream) {
    for (bool tools : {false, true}) {
      engine->set_scripted_tokens(think_script("a `@t` b" + std::string(200, 'x')));
      const auto r = ask(srv.bound_port(), anthropic, stream, tools, /*think_budget=*/40u);
      ASSERT_EQ(r.reasoning.substr(0, 15), std::string("a `</think>` bx"));
      ASSERT_TRUE(r.reasoning.size() < 60u);
      ASSERT_TRUE(r.content.size() > 100u);
    }
  });
  srv.stop();
}

ARCJET_TEST(http_server_chat_completions_non_streaming_and_malformed_400) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<MockInferenceEngine>();

  // Script: "plan" + "</think>" + "hi 🚀" + <|im_end|>
  // Note: "🚀" is 4 UTF-8 bytes emitted one token at a time!
  std::vector<uint32_t> scripted;
  for (unsigned char c : std::string("plan")) scripted.push_back(c);
  scripted.push_back(248069u);  // </think>
  for (unsigned char c : std::string("hi \xF0\x9F\x9A\x80")) scripted.push_back(c);
  scripted.push_back(Qwen4Config::im_end_token_id);  // 248046
  scripted.push_back('X');  // must never be reached after stop token
  engine->set_scripted_tokens(scripted);

  ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  HttpServer srv(cfg, tok, engine);
  ASSERT_TRUE(srv.start().ok());
  uint16_t port = srv.bound_port();

  // Malformed JSON -> 400
  auto bad_json = http_request(port, "POST", "/v1/chat/completions", "{bad json");
  ASSERT_EQ(bad_json.status_code, 400);
  auto err_parsed = JsonValue::parse(bad_json.body);
  ASSERT_TRUE(err_parsed.ok());
  ASSERT_TRUE(err_parsed.value().find("error") != nullptr);

  // Missing messages -> 400
  auto no_msgs = http_request(port, "POST", "/v1/chat/completions", R"({"stream":false})");
  ASSERT_EQ(no_msgs.status_code, 400);

  // Valid non-streaming completion
  const std::string req_body = R"({
    "model": "Qwen4-35B-A3B",
    "messages": [
      {"role": "developer", "content": "Be brief."},
      {"role": "user", "content": "Say hi"}
    ],
    "temperature": 0.0,
    "top_k": 20,
    "top_p": 0.95,
    "seed": 42,
    "reasoning_effort": "high",
    "stream": false
  })";
  auto resp = http_request(port, "POST", "/v1/chat/completions", req_body);
  ASSERT_EQ(resp.status_code, 200);
  auto rjson = JsonValue::parse(resp.body);
  ASSERT_TRUE(rjson.ok());
  ASSERT_EQ(rjson.value().find("object")->as_string(), std::string("chat.completion"));

  const auto* choices = rjson.value().find("choices");
  ASSERT_TRUE(choices && choices->is_array() && choices->as_array().size() == 1);
  const auto& c0 = choices->as_array()[0];
  ASSERT_EQ(c0.find("finish_reason")->as_string(), std::string("stop"));
  const auto* msg = c0.find("message");
  ASSERT_TRUE(msg != nullptr);
  ASSERT_EQ(msg->find("role")->as_string(), std::string("assistant"));
  ASSERT_EQ(msg->find("reasoning_content")->as_string(), std::string("plan"));
  ASSERT_EQ(msg->find("content")->as_string(), std::string("hi \xF0\x9F\x9A\x80"));

  const auto* usage = rjson.value().find("usage");
  ASSERT_TRUE(usage != nullptr);
  ASSERT_TRUE(usage->find("prompt_tokens")->as_int() > 0);
  ASSERT_TRUE(usage->find("completion_tokens")->as_int() > 0);

  const auto* timings = rjson.value().find("timings");
  ASSERT_TRUE(timings != nullptr);
  ASSERT_TRUE(timings->find("pp_tok_s")->as_double() > 0.0);
  ASSERT_TRUE(timings->find("tg_tok_s")->as_double() > 0.0);

  srv.stop();
}

ARCJET_TEST(http_server_chat_completions_sse_streaming_and_stop_tokens) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<MockInferenceEngine>();

  // Split "</think>" across raw byte tokens AND split 4-byte emoji across tokens,
  // ending with <|endoftext|> (248044).
  std::vector<uint32_t> scripted;
  for (unsigned char c : std::string("think</think>ok \xF0\x9F\x9A\x80")) {
    scripted.push_back(c);
  }
  scripted.push_back(Qwen4Config::eos_token_id);  // 248044
  engine->set_scripted_tokens(scripted);

  ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  HttpServer srv(cfg, tok, engine);
  ASSERT_TRUE(srv.start().ok());
  uint16_t port = srv.bound_port();

  const std::string req_body = R"({
    "model": "Qwen4-35B-A3B",
    "messages": [{"role": "user", "content": "hi"}],
    "reasoning_effort": "low",
    "stream": true
  })";
  auto resp = http_request(port, "POST", "/v1/chat/completions", req_body);
  ASSERT_EQ(resp.status_code, 200);
  ASSERT_TRUE(resp.headers.find("text/event-stream") != std::string::npos);

  // Parse SSE events separated by \n\n
  std::vector<std::string> events;
  size_t pos = 0;
  while (pos < resp.body.size()) {
    auto next = resp.body.find("\n\n", pos);
    if (next == std::string::npos) break;
    std::string line = resp.body.substr(pos, next - pos);
    if (line.rfind("data: ", 0) == 0) {
      events.push_back(line.substr(6));
    }
    pos = next + 2;
  }

  ASSERT_TRUE(events.size() >= 3);
  ASSERT_EQ(events.back(), std::string("[DONE]"));

  std::string acc_reasoning;
  std::string acc_content;
  std::string finish_reason;
  bool saw_usage = false;
  bool saw_timings = false;

  for (size_t i = 0; i + 1 < events.size(); ++i) {
    auto chunk_res = JsonValue::parse(events[i]);
    ASSERT_TRUE(chunk_res.ok());
    const auto& chunk = chunk_res.value();
    ASSERT_EQ(chunk.find("object")->as_string(), std::string("chat.completion.chunk"));
    const auto* choices = chunk.find("choices");
    ASSERT_TRUE(choices && choices->is_array() && !choices->as_array().empty());
    const auto& c0 = choices->as_array()[0];
    if (const auto* delta = c0.find("delta")) {
      if (const auto* r = delta->find("reasoning_content"); r && r->is_string()) {
        acc_reasoning += r->as_string();
      }
      if (const auto* c = delta->find("content"); c && c->is_string()) {
        // Every individual SSE content chunk must be valid complete UTF-8 (no split bytes!)
        acc_content += c->as_string();
      }
    }
    if (const auto* fr = c0.find("finish_reason"); fr && fr->is_string()) {
      finish_reason = fr->as_string();
    }
    if (chunk.find("usage") != nullptr) saw_usage = true;
    if (chunk.find("timings") != nullptr) saw_timings = true;
  }

  ASSERT_EQ(acc_reasoning, std::string("think"));
  ASSERT_EQ(acc_content, std::string("ok \xF0\x9F\x9A\x80"));
  ASSERT_EQ(finish_reason, std::string("stop"));
  ASSERT_TRUE(saw_usage);
  ASSERT_TRUE(saw_timings);

  srv.stop();
}

ARCJET_TEST(http_server_cancellation_on_client_disconnect_and_clean_shutdown) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<MockInferenceEngine>();
  // Large response with 2ms delay per step so client disconnect cancels early
  std::vector<uint32_t> long_seq(200, 'a');
  long_seq.push_back(Qwen4Config::im_end_token_id);
  engine->set_scripted_tokens(long_seq);
  engine->set_step_delay_ms(2);

  ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  HttpServer srv(cfg, tok, engine);
  ASSERT_TRUE(srv.start().ok());
  uint16_t port = srv.bound_port();

  int fd = connect_localhost(port);
  ASSERT_TRUE(fd >= 0);
  const std::string body =
      R"({"messages":[{"role":"user","content":"go"}],"stream":true,"max_tokens":200})";
  std::ostringstream req;
  req << "POST /v1/chat/completions HTTP/1.1\r\n"
      << "Host: 127.0.0.1\r\n"
      << "Content-Type: application/json\r\n"
      << "Content-Length: " << body.size() << "\r\n\r\n"
      << body;
  std::string raw = req.str();
  ::send(fd, raw.data(), raw.size(), 0);

  // Read first chunk then disconnect abruptly
  char buf[512];
  ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
  ASSERT_TRUE(n > 0);
  ::close(fd);

  // Clean shutdown completes promptly without hanging or SIGPIPE crash
  srv.stop();
  ASSERT_TRUE(engine->decode_calls() < 200u);
}

ARCJET_TEST(http_server_effort_off_max_tokens_and_concurrent_requests) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<MockInferenceEngine>();

  std::vector<uint32_t> scripted;
  for (unsigned char c : std::string("direct output")) scripted.push_back(c);
  scripted.push_back(Qwen4Config::im_end_token_id);
  engine->set_scripted_tokens(scripted);
  engine->set_step_delay_ms(1);

  ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  HttpServer srv(cfg, tok, engine);
  ASSERT_TRUE(srv.start().ok());
  uint16_t port = srv.bound_port();

  // Effort "off" puts output directly into `content` and max_tokens=6 triggers length stop
  const std::string req_off = R"({
    "messages": [{"role": "user", "content": "hi"}],
    "reasoning_effort": "off",
    "max_tokens": 6,
    "stream": false
  })";
  auto resp = http_request(port, "POST", "/v1/chat/completions", req_off);
  ASSERT_EQ(resp.status_code, 200);
  auto j = JsonValue::parse(resp.body);
  ASSERT_TRUE(j.ok());
  const auto& c0 = j.value().find("choices")->as_array()[0];
  ASSERT_EQ(c0.find("finish_reason")->as_string(), std::string("length"));
  ASSERT_EQ(c0.find("message")->find("content")->as_string(), std::string("direct"));
  ASSERT_EQ(c0.find("message")->find("reasoning_content"), nullptr);

  // Two concurrent requests serialize cleanly without racing MockInferenceEngine
  HttpResponse r1, r2;
  std::thread t1([&]() {
    r1 = http_request(port, "POST", "/v1/chat/completions",
                      R"({"messages":[{"role":"user","content":"1"}],"reasoning_effort":"off"})");
  });
  std::thread t2([&]() {
    r2 = http_request(port, "POST", "/v1/chat/completions",
                      R"({"messages":[{"role":"user","content":"2"}],"reasoning_effort":"off"})");
  });
  t1.join();
  t2.join();
  ASSERT_EQ(r1.status_code, 200);
  ASSERT_EQ(r2.status_code, 200);
  ASSERT_EQ(JsonValue::parse(r1.body).value().find("choices")->as_array()[0]
                .find("message")->find("content")->as_string(),
            std::string("direct output"));
  ASSERT_EQ(JsonValue::parse(r2.body).value().find("choices")->as_array()[0]
                .find("message")->find("content")->as_string(),
            std::string("direct output"));

  srv.stop();
}

ARCJET_TEST(http_server_multi_token_stop_strings_and_null_fields) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<MockInferenceEngine>();

  // Emit "hello ST" + "OP world" with stop=["STOP"]; "ST" must NOT leak in either mode!
  std::vector<uint32_t> scripted;
  for (unsigned char c : std::string("hello STOP world")) scripted.push_back(c);
  scripted.push_back(Qwen4Config::im_end_token_id);
  engine->set_scripted_tokens(scripted);

  ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  HttpServer srv(cfg, tok, engine);
  ASSERT_TRUE(srv.start().ok());
  uint16_t port = srv.bound_port();

  // 1. Non-streaming with multi-token stop string + explicit null OpenAI fields
  const std::string req_non_stream = R"({
    "model": null,
    "messages": [{"role": "user", "content": "hi"}],
    "reasoning_effort": null,
    "max_tokens": null,
    "max_completion_tokens": 64,
    "temperature": null,
    "top_p": null,
    "top_k": null,
    "seed": null,
    "stream": null,
    "stop": ["STOP"]
  })";
  // Note: reasoning_effort defaults to High when null, so wait — set effort=off or include </think>
  // Actually let's test with reasoning_effort="off" and null fields separately too.
  auto r_null = http_request(port, "POST", "/v1/chat/completions", req_non_stream);
  ASSERT_EQ(r_null.status_code, 200);

  const std::string req_stop_ns = R"({
    "messages": [{"role": "user", "content": "hi"}],
    "reasoning_effort": "off",
    "max_tokens": null,
    "max_completion_tokens": 64,
    "stop": ["STOP"],
    "stream": false
  })";
  auto r_ns = http_request(port, "POST", "/v1/chat/completions", req_stop_ns);
  ASSERT_EQ(r_ns.status_code, 200);
  auto j_ns = JsonValue::parse(r_ns.body);
  ASSERT_TRUE(j_ns.ok());
  const auto& c_ns = j_ns.value().find("choices")->as_array()[0];
  ASSERT_EQ(c_ns.find("finish_reason")->as_string(), std::string("stop"));
  ASSERT_EQ(c_ns.find("message")->find("content")->as_string(), std::string("hello "));

  // 2. SSE streaming with multi-token stop string ("STOP" byte-by-byte)
  const std::string req_stop_sse = R"({
    "messages": [{"role": "user", "content": "hi"}],
    "reasoning_effort": "off",
    "stop": ["STOP"],
    "stream": true
  })";
  auto r_sse = http_request(port, "POST", "/v1/chat/completions", req_stop_sse);
  ASSERT_EQ(r_sse.status_code, 200);
  std::string sse_content;
  std::string sse_finish;
  size_t pos = 0;
  while (pos < r_sse.body.size()) {
    auto next = r_sse.body.find("\n\n", pos);
    if (next == std::string::npos) break;
    std::string line = r_sse.body.substr(pos, next - pos);
    if (line.rfind("data: ", 0) == 0 && line != "data: [DONE]") {
      auto cj = JsonValue::parse(line.substr(6));
      ASSERT_TRUE(cj.ok());
      const auto& c0 = cj.value().find("choices")->as_array()[0];
      if (const auto* delta = c0.find("delta")) {
        if (const auto* cnt = delta->find("content"); cnt && cnt->is_string()) {
          sse_content += cnt->as_string();
        }
      }
      if (const auto* fr = c0.find("finish_reason"); fr && fr->is_string()) {
        sse_finish = fr->as_string();
      }
    }
    pos = next + 2;
  }
  ASSERT_EQ(sse_finish, std::string("stop"));
  ASSERT_EQ(sse_content, std::string("hello "));

  // 3. Partial stop prefix ("ST" in "hello STAR") is flushed properly when not completed
  std::vector<uint32_t> star_seq;
  for (unsigned char c : std::string("hello STAR")) star_seq.push_back(c);
  star_seq.push_back(Qwen4Config::im_end_token_id);
  engine->set_scripted_tokens(star_seq);
  auto r_star = http_request(port, "POST", "/v1/chat/completions", req_stop_sse);
  ASSERT_EQ(r_star.status_code, 200);
  std::string star_content;
  pos = 0;
  while (pos < r_star.body.size()) {
    auto next = r_star.body.find("\n\n", pos);
    if (next == std::string::npos) break;
    std::string line = r_star.body.substr(pos, next - pos);
    if (line.rfind("data: ", 0) == 0 && line != "data: [DONE]") {
      auto cj = JsonValue::parse(line.substr(6));
      ASSERT_TRUE(cj.ok());
      const auto* delta = cj.value().find("choices")->as_array()[0].find("delta");
      if (delta) {
        if (const auto* cnt = delta->find("content"); cnt && cnt->is_string()) {
          star_content += cnt->as_string();
        }
      }
    }
    pos = next + 2;
  }
  ASSERT_EQ(star_content, std::string("hello STAR"));

  srv.stop();
}

ARCJET_TEST(http_server_openai_tool_calling_non_stream_stream_and_multiturn) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<MockInferenceEngine>();

  // Script a <think> + parallel XML <tool_call>s using special token IDs 248058/248059 & 248069
  std::vector<uint32_t> scripted;
  for (unsigned char c : std::string("check files")) scripted.push_back(c);
  scripted.push_back(248069u);  // </think>
  scripted.push_back(248058u);  // <tool_call>
  for (unsigned char c : std::string("\n<function=read_file>\n<parameter=path>\nREADME.md\n</parameter>\n</function>\n")) {
    scripted.push_back(c);
  }
  scripted.push_back(248059u);  // </tool_call>
  scripted.push_back(248058u);  // <tool_call>
  for (unsigned char c : std::string("\n<function=run_command>\n<parameter=cmd>\nls -la\n</parameter>\n</function>\n")) {
    scripted.push_back(c);
  }
  scripted.push_back(248059u);  // </tool_call>
  scripted.push_back(Qwen4Config::im_end_token_id);
  engine->set_scripted_tokens(scripted);

  ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  HttpServer srv(cfg, tok, engine);
  ASSERT_TRUE(srv.start().ok());
  uint16_t port = srv.bound_port();

  const std::string req_ns = R"({
    "model": "Qwen4-35B-A3B",
    "messages": [{"role": "user", "content": "Inspect repo"}],
    "tools": [
      {"type": "function", "function": {"name": "read_file", "description": "Read file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
      {"type": "function", "function": {"name": "run_command", "description": "Run shell", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}}}
    ],
    "tool_choice": "auto",
    "parallel_tool_calls": true,
    "stream": false
  })";
  auto resp_ns = http_request(port, "POST", "/v1/chat/completions", req_ns);
  ASSERT_EQ(resp_ns.status_code, 200);
  auto j_ns = JsonValue::parse(resp_ns.body);
  ASSERT_TRUE(j_ns.ok());
  const auto& c0 = j_ns.value().find("choices")->as_array()[0];
  ASSERT_EQ(c0.find("finish_reason")->as_string(), std::string("tool_calls"));
  const auto* msg = c0.find("message");
  ASSERT_EQ(msg->find("reasoning_content")->as_string(), std::string("check files"));
  const auto* tcs = msg->find("tool_calls");
  ASSERT_TRUE(tcs && tcs->is_array() && tcs->as_array().size() == 2);
  ASSERT_EQ(tcs->as_array()[0].find("type")->as_string(), std::string("function"));
  ASSERT_EQ(tcs->as_array()[0].find("function")->find("name")->as_string(),
            std::string("read_file"));
  auto a0 = JsonValue::parse(tcs->as_array()[0].find("function")->find("arguments")->as_string());
  ASSERT_TRUE(a0.ok());
  ASSERT_EQ(a0.value().find("path")->as_string(), std::string("README.md"));
  ASSERT_EQ(tcs->as_array()[1].find("function")->find("name")->as_string(),
            std::string("run_command"));

  // Streaming SSE tool_calls
  const std::string req_sse = R"({
    "model": "Qwen4-35B-A3B",
    "messages": [{"role": "user", "content": "Inspect repo"}],
    "tools": [
      {"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}},
      {"type": "function", "function": {"name": "run_command", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}}}
    ],
    "tool_choice": "required",
    "stream": true
  })";
  auto resp_sse = http_request(port, "POST", "/v1/chat/completions", req_sse);
  ASSERT_EQ(resp_sse.status_code, 200);
  size_t tc_chunks = 0;
  std::string sse_finish;
  std::string sse_content;
  size_t pos = 0;
  while (pos < resp_sse.body.size()) {
    auto next = resp_sse.body.find("\n\n", pos);
    if (next == std::string::npos) break;
    std::string line = resp_sse.body.substr(pos, next - pos);
    if (line.rfind("data: ", 0) == 0 && line != "data: [DONE]") {
      auto cj = JsonValue::parse(line.substr(6));
      ASSERT_TRUE(cj.ok());
      const auto& ch = cj.value().find("choices")->as_array()[0];
      if (const auto* d = ch.find("delta")) {
        if (const auto* cnt = d->find("content"); cnt && cnt->is_string()) {
          sse_content += cnt->as_string();
        }
        if (const auto* dtc = d->find("tool_calls"); dtc && dtc->is_array()) {
          tc_chunks += dtc->as_array().size();
        }
      }
      if (const auto* fr = ch.find("finish_reason"); fr && fr->is_string()) {
        sse_finish = fr->as_string();
      }
    }
    pos = next + 2;
  }
  ASSERT_EQ(sse_finish, std::string("tool_calls"));
  ASSERT_TRUE(tc_chunks >= 2);
  ASSERT_TRUE(sse_content.find("<tool_call>") == std::string::npos);

  // Multi-turn follow-up with assistant tool_calls + role:"tool" returns final answer
  std::vector<uint32_t> final_seq;
  for (unsigned char c : std::string("Done! README has ARCJet.")) final_seq.push_back(c);
  final_seq.push_back(Qwen4Config::im_end_token_id);
  engine->set_scripted_tokens(final_seq);

  const std::string req_followup = R"({
    "model": "Qwen4-35B-A3B",
    "reasoning_effort": "off",
    "messages": [
      {"role": "user", "content": "Read README.md"},
      {"role": "assistant", "content": null, "tool_calls": [
        {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"README.md\"}"}}
      ]},
      {"role": "tool", "tool_call_id": "call_1", "content": "# ARCJet"}
    ],
    "tools": [
      {"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}
    ],
    "stream": false
  })";
  auto resp_f = http_request(port, "POST", "/v1/chat/completions", req_followup);
  ASSERT_EQ(resp_f.status_code, 200);
  auto j_f = JsonValue::parse(resp_f.body);
  ASSERT_TRUE(j_f.ok());
  ASSERT_EQ(j_f.value().find("choices")->as_array()[0].find("finish_reason")->as_string(),
            std::string("stop"));
  ASSERT_EQ(j_f.value().find("choices")->as_array()[0].find("message")->find("content")->as_string(),
            std::string("Done! README has ARCJet."));

  srv.stop();
}

ARCJET_TEST(http_server_anthropic_messages_non_stream_stream_and_count_tokens) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<MockInferenceEngine>();

  // Script: thinking + text + XML tool_call (Claude Code Read tool)
  std::vector<uint32_t> scripted;
  for (unsigned char c : std::string("plan read")) scripted.push_back(c);
  scripted.push_back(248069u);  // </think>
  for (unsigned char c : std::string("Reading file.")) scripted.push_back(c);
  scripted.push_back(248058u);  // <tool_call>
  for (unsigned char c : std::string("\n<function=Read>\n<parameter=file_path>\nCLAUDE.md\n</parameter>\n</function>\n")) {
    scripted.push_back(c);
  }
  scripted.push_back(248059u);  // </tool_call>
  scripted.push_back(Qwen4Config::im_end_token_id);
  engine->set_scripted_tokens(scripted);

  ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  HttpServer srv(cfg, tok, engine);
  ASSERT_TRUE(srv.start().ok());
  uint16_t port = srv.bound_port();

  // 1. POST /v1/messages/count_tokens
  const std::string count_req = R"({
    "model": "Qwen4-35B-A3B",
    "system": [{"type": "text", "text": "You are Claude Code.", "cache_control": {"type": "ephemeral"}}],
    "messages": [{"role": "user", "content": "Read CLAUDE.md"}],
    "tools": [{"name": "Read", "description": "Read a file", "input_schema": {"type": "object", "properties": {"file_path": {"type": "string"}}, "required": ["file_path"]}}]
  })";
  auto resp_cnt = http_request(port, "POST", "/v1/messages/count_tokens", count_req);
  ASSERT_EQ(resp_cnt.status_code, 200);
  auto j_cnt = JsonValue::parse(resp_cnt.body);
  ASSERT_TRUE(j_cnt.ok());
  ASSERT_TRUE(j_cnt.value().find("input_tokens")->as_int() > 0);

  // 2. Non-streaming POST /v1/messages with tool_use
  const std::string msg_req_ns = R"({
    "model": "Qwen4-35B-A3B",
    "max_tokens": 512,
    "system": [{"type": "text", "text": "You are Claude Code.", "cache_control": {"type": "ephemeral"}}],
    "messages": [{"role": "user", "content": [{"type": "text", "text": "Read CLAUDE.md", "cache_control": {"type": "ephemeral"}}]}],
    "tools": [{"name": "Read", "description": "Read a file", "input_schema": {"type": "object", "properties": {"file_path": {"type": "string"}}, "required": ["file_path"]}}],
    "tool_choice": {"type": "auto"},
    "thinking": {"type": "enabled", "budget_tokens": 1024},
    "stream": false
  })";
  auto resp_ns = http_request(port, "POST", "/v1/messages", msg_req_ns);
  ASSERT_EQ(resp_ns.status_code, 200);
  auto j_ns = JsonValue::parse(resp_ns.body);
  ASSERT_TRUE(j_ns.ok());
  ASSERT_EQ(j_ns.value().find("type")->as_string(), std::string("message"));
  ASSERT_EQ(j_ns.value().find("role")->as_string(), std::string("assistant"));
  ASSERT_EQ(j_ns.value().find("stop_reason")->as_string(), std::string("tool_use"));
  const auto* content = j_ns.value().find("content");
  ASSERT_TRUE(content && content->is_array() && content->as_array().size() == 3);
  ASSERT_EQ(content->as_array()[0].find("type")->as_string(), std::string("thinking"));
  ASSERT_EQ(content->as_array()[0].find("thinking")->as_string(), std::string("plan read"));
  ASSERT_EQ(content->as_array()[1].find("type")->as_string(), std::string("text"));
  ASSERT_EQ(content->as_array()[1].find("text")->as_string(), std::string("Reading file."));
  ASSERT_EQ(content->as_array()[2].find("type")->as_string(), std::string("tool_use"));
  ASSERT_TRUE(content->as_array()[2].find("id")->as_string().rfind("toolu_", 0) == 0);
  ASSERT_EQ(content->as_array()[2].find("name")->as_string(), std::string("Read"));
  ASSERT_EQ(content->as_array()[2].find("input")->find("file_path")->as_string(),
            std::string("CLAUDE.md"));
  ASSERT_TRUE(j_ns.value().find("usage")->find("input_tokens")->as_int() > 0);
  ASSERT_TRUE(j_ns.value().find("usage")->find("output_tokens")->as_int() > 0);

  // 3. Streaming POST /v1/messages (exact Anthropic SSE events)
  const std::string msg_req_sse = R"({
    "model": "Qwen4-35B-A3B",
    "max_tokens": 512,
    "system": "You are Claude Code.",
    "messages": [{"role": "user", "content": "Read CLAUDE.md"}],
    "tools": [{"name": "Read", "description": "Read a file", "input_schema": {"type": "object", "properties": {"file_path": {"type": "string"}}}}],
    "tool_choice": {"type": "any"},
    "stream": true
  })";
  auto resp_sse = http_request(port, "POST", "/v1/messages", msg_req_sse);
  ASSERT_EQ(resp_sse.status_code, 200);
  ASSERT_TRUE(resp_sse.headers.find("text/event-stream") != std::string::npos);
  ASSERT_TRUE(resp_sse.body.find("event: message_start\n") != std::string::npos);
  ASSERT_TRUE(resp_sse.body.find("event: content_block_start\n") != std::string::npos);
  ASSERT_TRUE(resp_sse.body.find("\"thinking_delta\"") != std::string::npos);
  ASSERT_TRUE(resp_sse.body.find("\"text_delta\"") != std::string::npos);
  ASSERT_TRUE(resp_sse.body.find("\"input_json_delta\"") != std::string::npos);
  ASSERT_TRUE(resp_sse.body.find("event: content_block_stop\n") != std::string::npos);
  ASSERT_TRUE(resp_sse.body.find("event: message_delta\n") != std::string::npos);
  ASSERT_TRUE(resp_sse.body.find("\"stop_reason\":\"tool_use\"") != std::string::npos);
  ASSERT_TRUE(resp_sse.body.find("event: message_stop\n") != std::string::npos);

  // 4. Multi-turn Anthropic tool_result + thinking:disabled + stop_sequences
  std::vector<uint32_t> ans_seq;
  for (unsigned char c : std::string("ARCJet summary END_HERE trailing")) ans_seq.push_back(c);
  ans_seq.push_back(Qwen4Config::im_end_token_id);
  engine->set_scripted_tokens(ans_seq);

  const std::string followup_req = R"({
    "model": "Qwen4-35B-A3B",
    "max_tokens": 256,
    "thinking": {"type": "disabled"},
    "stop_sequences": ["END_HERE"],
    "messages": [
      {"role": "user", "content": "Read CLAUDE.md"},
      {"role": "assistant", "content": [
        {"type": "thinking", "thinking": "plan read"},
        {"type": "tool_use", "id": "toolu_1", "name": "Read", "input": {"file_path": "CLAUDE.md"}}
      ]},
      {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "toolu_1", "content": "# ARCJet", "cache_control": {"type": "ephemeral"}}
      ]}
    ],
    "stream": false
  })";
  auto resp_fu = http_request(port, "POST", "/v1/messages", followup_req);
  ASSERT_EQ(resp_fu.status_code, 200);
  auto j_fu = JsonValue::parse(resp_fu.body);
  ASSERT_TRUE(j_fu.ok());
  ASSERT_EQ(j_fu.value().find("stop_reason")->as_string(), std::string("stop_sequence"));
  ASSERT_EQ(j_fu.value().find("stop_sequence")->as_string(), std::string("END_HERE"));
  ASSERT_EQ(j_fu.value().find("content")->as_array()[0].find("text")->as_string(),
            std::string("ARCJet summary "));

  // 5. Claude Code v2.1+ inline `role: "system"` array block inside `messages[]`
  const std::string inline_sys_req = R"({
    "model": "Qwen4-35B-A3B",
    "max_tokens": 64,
    "messages": [
      {"role": "system", "content": [{"type": "text", "text": "Inline system note.", "cache_control": {"type": "ephemeral"}}]},
      {"role": "user", "content": [{"type": "text", "text": "Ping"}]}
    ],
    "stream": false
  })";
  auto resp_isys = http_request(port, "POST", "/v1/messages", inline_sys_req);
  ASSERT_EQ(resp_isys.status_code, 200);

  // 6. v1.1 Prefix Cache hit reporting across OpenAI + Anthropic turns
  engine->reset();
  const std::string oai_t1 = R"({
    "model": "Qwen4-35B-A3B",
    "max_tokens": 32,
    "messages": [
      {"role": "system", "content": "You are a deeply knowledgeable ARCJet coding assistant with extensive rules."},
      {"role": "user", "content": "First question"}
    ],
    "stream": false
  })";
  const std::string oai_t2 = R"({
    "model": "Qwen4-35B-A3B",
    "max_tokens": 32,
    "messages": [
      {"role": "system", "content": "You are a deeply knowledgeable ARCJet coding assistant with extensive rules."},
      {"role": "user", "content": "Second question"}
    ],
    "stream": false
  })";
  auto r_o1 = http_request(port, "POST", "/v1/chat/completions", oai_t1);
  ASSERT_EQ(r_o1.status_code, 200);
  auto j_o1 = JsonValue::parse(r_o1.body);
  ASSERT_TRUE(j_o1.ok());
  const auto* u_o1 = j_o1.value().find("usage");
  ASSERT_TRUE(u_o1 != nullptr);
  ASSERT_EQ(u_o1->find("prompt_cache_hit_tokens")->as_int(), int64_t(0));
  int64_t h_o1_cached = -1;
  {
    auto h_o1 = http_request(port, "GET", "/health");
    ASSERT_EQ(h_o1.status_code, 200);
    auto hj = JsonValue::parse(h_o1.body);
    ASSERT_TRUE(hj.ok());
    const auto* lr = hj.value().find("last_request");
    ASSERT_TRUE(lr != nullptr);
    ASSERT_EQ(lr->find("valid")->as_bool(), true);
    h_o1_cached = lr->find("cached_tokens")->as_int();
    ASSERT_EQ(h_o1_cached, int64_t(0));
    ASSERT_TRUE(lr->find("ttft_ms")->as_double() >= 0.0);
  }

  auto r_o2 = http_request(port, "POST", "/v1/chat/completions", oai_t2);
  ASSERT_EQ(r_o2.status_code, 200);
  auto j_o2 = JsonValue::parse(r_o2.body);
  ASSERT_TRUE(j_o2.ok());
  const auto* u_o2 = j_o2.value().find("usage");
  ASSERT_TRUE(u_o2 != nullptr);
  const int64_t oai_cached = u_o2->find("prompt_cache_hit_tokens")->as_int();
  ASSERT_TRUE(oai_cached > 40);
  ASSERT_EQ(u_o2->find("prompt_tokens_details")->find("cached_tokens")->as_int(), oai_cached);

  // Ticket 01: /health last_request reflects OpenAI cache-hit request & monotonic increase.
  {
    auto h_o2 = http_request(port, "GET", "/health");
    ASSERT_EQ(h_o2.status_code, 200);
    auto hj = JsonValue::parse(h_o2.body);
    ASSERT_TRUE(hj.ok());
    const auto* lr = hj.value().find("last_request");
    ASSERT_TRUE(lr != nullptr);
    ASSERT_EQ(lr->find("valid")->as_bool(), true);
    ASSERT_EQ(lr->find("cached_tokens")->as_int(), oai_cached);
    ASSERT_TRUE(lr->find("cached_tokens")->as_int() > h_o1_cached);
    ASSERT_TRUE(lr->find("prompt_tokens")->as_int() >= oai_cached);
    ASSERT_TRUE(lr->find("completion_tokens")->as_int() > 0);
    ASSERT_TRUE(lr->find("ttft_ms")->as_double() >= 0.0);
    ASSERT_TRUE(lr->find("pp_tok_s")->as_double() > 0.0);
    ASSERT_TRUE(lr->find("tg_tok_s")->as_double() > 0.0);
  }

  engine->reset();
  const std::string ant_t1 = R"({
    "model": "Qwen4-35B-A3B",
    "max_tokens": 32,
    "system": "You are Claude Code running on ARCJet NAS with a long static prompt.",
    "messages": [{"role": "user", "content": "Turn one"}],
    "stream": false
  })";
  const std::string ant_t2 = R"({
    "model": "Qwen4-35B-A3B",
    "max_tokens": 32,
    "system": "You are Claude Code running on ARCJet NAS with a long static prompt.",
    "messages": [{"role": "user", "content": "Turn two"}],
    "stream": false
  })";
  auto r_a1 = http_request(port, "POST", "/v1/messages", ant_t1);
  ASSERT_EQ(r_a1.status_code, 200);
  auto j_a1 = JsonValue::parse(r_a1.body);
  ASSERT_TRUE(j_a1.ok());
  ASSERT_EQ(j_a1.value().find("usage")->find("cache_read_input_tokens")->as_int(), int64_t(0));
  int64_t h_a1_cached = -1;
  {
    auto h_a1 = http_request(port, "GET", "/health");
    ASSERT_EQ(h_a1.status_code, 200);
    auto hj = JsonValue::parse(h_a1.body);
    ASSERT_TRUE(hj.ok());
    const auto* lr = hj.value().find("last_request");
    ASSERT_TRUE(lr != nullptr);
    ASSERT_EQ(lr->find("valid")->as_bool(), true);
    h_a1_cached = lr->find("cached_tokens")->as_int();
    ASSERT_EQ(h_a1_cached, int64_t(0));
  }

  auto r_a2 = http_request(port, "POST", "/v1/messages", ant_t2);
  ASSERT_EQ(r_a2.status_code, 200);
  auto j_a2 = JsonValue::parse(r_a2.body);
  ASSERT_TRUE(j_a2.ok());
  const auto* u_a2 = j_a2.value().find("usage");
  const int64_t ant_cached = u_a2->find("cache_read_input_tokens")->as_int();
  ASSERT_TRUE(ant_cached > 40);
  ASSERT_TRUE(u_a2->find("input_tokens")->as_int() > 0);

  // Ticket 01: /health last_request also reflects Anthropic /v1/messages & monotonic increase.
  {
    auto h_a2 = http_request(port, "GET", "/health");
    ASSERT_EQ(h_a2.status_code, 200);
    auto hj = JsonValue::parse(h_a2.body);
    ASSERT_TRUE(hj.ok());
    const auto* lr = hj.value().find("last_request");
    ASSERT_TRUE(lr != nullptr);
    ASSERT_EQ(lr->find("valid")->as_bool(), true);
    ASSERT_EQ(lr->find("cached_tokens")->as_int(), ant_cached);
    ASSERT_TRUE(lr->find("cached_tokens")->as_int() > h_a1_cached);
    ASSERT_EQ(lr->find("prompt_tokens")->as_int(),
              ant_cached + u_a2->find("input_tokens")->as_int());
    ASSERT_TRUE(lr->find("completion_tokens")->as_int() > 0);
    ASSERT_TRUE(lr->find("ttft_ms")->as_double() >= 0.0);
    ASSERT_TRUE(lr->find("pp_tok_s")->as_double() > 0.0);
    ASSERT_TRUE(lr->find("tg_tok_s")->as_double() > 0.0);
  }

  srv.stop();
}

namespace {

// Deterministic test double that models Qwen4Runner's bounded checkpoint cache
// (`PrefixCheckpointCache::kDefaultMaxEntries = 48`, pin first hint, checkpoint at hints +
// total_len, rewind to highest stored checkpoint <= lcp) so tests verify HttpServer's real checkpoint hint policy.
class PrefixCacheSimEngine final : public arcjet::InferenceEngine {
 public:
  struct Entry {
    uint32_t pos = 0;
    bool pinned = false;
    uint64_t last_used = 0;
    std::vector<uint32_t> tokens;
  };
  static constexpr size_t kMaxEntries = 48u;

  void set_reply(std::string_view text) {
    scripted_.clear();
    for (unsigned char c : text) scripted_.push_back(c);
    scripted_.push_back(Qwen4Config::im_end_token_id);
  }

  arcjet::Result<void> load(const arcjet::LoadOptions&) override { return arcjet::Result<void>::Ok(); }

  arcjet::Result<void> prefill(const std::vector<uint32_t>& tokens) override {
    reset();
    active_tokens_ = tokens;
    prompt_tokens_ = tokens.size();
    cached_tokens_ = 0;
    completion_tokens_ = 0;
    cursor_ = 0;
    return arcjet::Result<void>::Ok();
  }

  arcjet::Result<void> prefill_cached(const std::vector<uint32_t>& tokens,
                                      const std::vector<uint32_t>& checkpoint_hints) override {
    recorded_hints_.push_back(checkpoint_hints);
    recorded_prompts_.push_back(tokens);

    uint32_t restored = 0;
    if (tokens.size() > 1u && !active_tokens_.empty()) {
      const uint32_t max_reuse = static_cast<uint32_t>(tokens.size() - 1u);
      const uint32_t lim = std::min<uint32_t>(max_reuse, static_cast<uint32_t>(active_tokens_.size()));
      uint32_t lcp = 0;
      while (lcp < lim && active_tokens_[lcp] == tokens[lcp]) ++lcp;
      if (lcp == active_tokens_.size()) {
        restored = lcp;
      } else if (lcp > 0u) {
        Entry* best = nullptr;
        for (auto& e : entries_) {
          if (e.pos > 0u && e.pos <= lcp && e.tokens.size() == e.pos &&
              std::equal(e.tokens.begin(), e.tokens.end(), tokens.begin())) {
            if (!best || e.pos > best->pos) best = &e;
          }
        }
        if (best) {
          restored = best->pos;
          best->last_used = ++clock_;
          entries_.erase(
              std::remove_if(entries_.begin(), entries_.end(),
                             [restored](const Entry& e) { return e.pos > restored; }),
              entries_.end());
        } else {
          entries_.clear();
        }
      } else {
        entries_.clear();
      }
    } else {
      entries_.clear();
    }

    const uint32_t total_len = static_cast<uint32_t>(tokens.size());
    bool first = true;
    for (uint32_t h : checkpoint_hints) {
      if (h > restored && h <= total_len) {
        save_entry(tokens, h, first);
      }
      first = false;
    }
    if (total_len > restored) {
      save_entry(tokens, total_len, false);
    }

    active_tokens_ = tokens;
    prompt_tokens_ = tokens.size();
    cached_tokens_ = restored;
    completion_tokens_ = 0;
    cursor_ = 0;
    return arcjet::Result<void>::Ok();
  }

  arcjet::Result<uint32_t> decode_step(const arcjet::GenerationRequest&) override {
    uint32_t tok = (cursor_ < scripted_.size()) ? scripted_[cursor_++] : Qwen4Config::im_end_token_id;
    ++completion_tokens_;
    return arcjet::Result<uint32_t>::Ok(tok);
  }

  void reset() override {
    entries_.clear();
    active_tokens_.clear();
    clock_ = 0;
    cached_tokens_ = 0;
    completion_tokens_ = 0;
    cursor_ = 0;
  }

  arcjet::EngineStats stats() const override {
    arcjet::EngineStats st;
    st.prompt_tokens = prompt_tokens_;
    st.cached_prompt_tokens = cached_tokens_;
    st.completion_tokens = completion_tokens_;
    return st;
  }

  const std::vector<std::vector<uint32_t>>& recorded_hints() const { return recorded_hints_; }
  const std::vector<std::vector<uint32_t>>& recorded_prompts() const { return recorded_prompts_; }

 private:
  void save_entry(const std::vector<uint32_t>& tokens, uint32_t pos, bool pinned) {
    for (auto& e : entries_) {
      if (e.pos == pos && e.tokens.size() == pos &&
          std::equal(e.tokens.begin(), e.tokens.end(), tokens.begin())) {
        e.last_used = ++clock_;
        if (pinned) e.pinned = true;
        return;
      }
    }
    if (entries_.size() >= kMaxEntries) {
      auto victim = entries_.end();
      for (auto it = entries_.begin(); it != entries_.end(); ++it) {
        if (!it->pinned && (victim == entries_.end() || it->last_used < victim->last_used)) {
          victim = it;
        }
      }
      if (victim == entries_.end()) victim = entries_.begin();
      entries_.erase(victim);
    }
    Entry e;
    e.pos = pos;
    e.pinned = pinned;
    e.last_used = ++clock_;
    e.tokens.assign(tokens.begin(), tokens.begin() + static_cast<ptrdiff_t>(pos));
    entries_.push_back(std::move(e));
  }

  std::vector<Entry> entries_;
  std::vector<uint32_t> active_tokens_;
  std::vector<uint32_t> scripted_;
  std::vector<std::vector<uint32_t>> recorded_hints_;
  std::vector<std::vector<uint32_t>> recorded_prompts_;
  uint64_t clock_ = 0;
  uint64_t prompt_tokens_ = 0;
  uint64_t cached_tokens_ = 0;
  uint64_t completion_tokens_ = 0;
  size_t cursor_ = 0;
};

std::string repeat_str(const std::string& s, size_t n) {
  std::string out;
  out.reserve(s.size() * n);
  for (size_t i = 0; i < n; ++i) out += s;
  return out;
}

}  // namespace

ARCJET_TEST(http_server_prefix_cache_50pct_mid_edit_and_multiturn_hints) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<PrefixCacheSimEngine>();
  engine->set_reply("ok");

  ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  HttpServer srv(cfg, tok, engine);
  ASSERT_TRUE(srv.start().ok());
  uint16_t port = srv.bound_port();

  // Exact structure of Ticket 01 8K TTFT harness: system + u1(50%) + a1 + u2(40%) + a2 + u3(10%).
  const std::string part_a = repeat_str("prefixA block payload data. ", 20);
  const std::string part_b = repeat_str("prefixB block payload data. ", 16);
  const std::string part_c1 = repeat_str("suffixC1 tail. ", 6);
  const std::string part_c2 = repeat_str("suffixC2 tail. ", 6);
  const std::string part_b2 = repeat_str("suffixB2 replaced middle. ", 22);

  auto make_anthropic_req = [](const std::string& msgs_json) {
    return std::string(R"({"model":"Qwen4-35B-A3B","max_tokens":16,"system":"Be concise.","stream":false,"messages":)") +
           msgs_json + "}";
  };

  const std::string msgs_0 =
      R"([{"role":"user","content":")" + part_a +
      R"("},{"role":"assistant","content":"Ack A."},{"role":"user","content":")" + part_b +
      R"("},{"role":"assistant","content":"Ack B."},{"role":"user","content":")" + part_c1 + R"("}])";
  const std::string msgs_90 =
      R"([{"role":"user","content":")" + part_a +
      R"("},{"role":"assistant","content":"Ack A."},{"role":"user","content":")" + part_b +
      R"("},{"role":"assistant","content":"Ack B."},{"role":"user","content":")" + part_c2 + R"("}])";
  const std::string msgs_50 =
      R"([{"role":"user","content":")" + part_a +
      R"("},{"role":"assistant","content":"Ack A."},{"role":"user","content":")" + part_b2 + R"("}])";

  auto r0 = http_request(port, "POST", "/v1/messages", make_anthropic_req(msgs_0));
  ASSERT_EQ(r0.status_code, 200);
  auto j0 = JsonValue::parse(r0.body);
  ASSERT_TRUE(j0.ok());
  ASSERT_EQ(j0.value().find("usage")->find("cache_read_input_tokens")->as_int(), int64_t(0));

  auto r90 = http_request(port, "POST", "/v1/messages", make_anthropic_req(msgs_90));
  ASSERT_EQ(r90.status_code, 200);
  auto j90 = JsonValue::parse(r90.body);
  ASSERT_TRUE(j90.ok());
  const int64_t c90 = j90.value().find("usage")->find("cache_read_input_tokens")->as_int();
  const int64_t t90 = c90 + j90.value().find("usage")->find("input_tokens")->as_int();
  ASSERT_TRUE(c90 * 100 >= t90 * 75);  // >= 75% hit on 90% prefix match

  // Critical regression from Ticket 01: 50%_hit previously fell back to the tiny system boundary
  // because extract_prefix_checkpoint_hints dropped turn-1 assistant boundary (a1).
  auto r50 = http_request(port, "POST", "/v1/messages", make_anthropic_req(msgs_50));
  ASSERT_EQ(r50.status_code, 200);
  auto j50 = JsonValue::parse(r50.body);
  ASSERT_TRUE(j50.ok());
  const int64_t c50 = j50.value().find("usage")->find("cache_read_input_tokens")->as_int();
  const int64_t t50 = c50 + j50.value().find("usage")->find("input_tokens")->as_int();
  ASSERT_TRUE(c50 * 100 >= t50 * 40);  // Must hit turn-1 assistant boundary (~45-50%), NOT system (<10%)!

  // Deep 12-turn conversation: hints stay bounded (<= 24)
  // AND preserve mid-conversation coverage around 50% depth.
  engine->reset();
  std::string deep_msgs = "[";
  for (int t = 0; t < 12; ++t) {
    if (t > 0) deep_msgs += ",";
    deep_msgs += R"({"role":"user","content":"Turn )" + std::to_string(t) + " " +
                 repeat_str("user payload ", 8) + R"("},{"role":"assistant","content":"Reply )" +
                 std::to_string(t) + R"( ok."})";
  }
  deep_msgs += R"(,{"role":"user","content":"Final question"})";
  deep_msgs += "]";

  auto rdeep = http_request(port, "POST", "/v1/messages", make_anthropic_req(deep_msgs));
  ASSERT_EQ(rdeep.status_code, 200);
  const auto& last_hints = engine->recorded_hints().back();
  const auto& last_prompt = engine->recorded_prompts().back();
  ASSERT_TRUE(last_hints.size() <= 24u);
  ASSERT_TRUE(last_hints.size() >= 4u);
  bool has_mid_hint = false;
  for (uint32_t h : last_hints) {
    const double frac = static_cast<double>(h) / static_cast<double>(last_prompt.size());
    if (frac >= 0.35 && frac <= 0.65) has_mid_hint = true;
  }
  ASSERT_TRUE(has_mid_hint);

  // Edit at turn 6 (middle of 12-turn history) -> must hit >= 35% cached prefix!
  std::string mid_edit_msgs = "[";
  for (int t = 0; t < 6; ++t) {
    if (t > 0) mid_edit_msgs += ",";
    mid_edit_msgs += R"({"role":"user","content":"Turn )" + std::to_string(t) + " " +
                     repeat_str("user payload ", 8) + R"("},{"role":"assistant","content":"Reply )" +
                     std::to_string(t) + R"( ok."})";
  }
  mid_edit_msgs += R"(,{"role":"user","content":"EDITED TURN 6 QUESTION"})";
  mid_edit_msgs += "]";
  auto rmid = http_request(port, "POST", "/v1/messages", make_anthropic_req(mid_edit_msgs));
  ASSERT_EQ(rmid.status_code, 200);
  auto jmid = JsonValue::parse(rmid.body);
  ASSERT_TRUE(jmid.ok());
  const int64_t cmid = jmid.value().find("usage")->find("cache_read_input_tokens")->as_int();
  const int64_t tmid = cmid + jmid.value().find("usage")->find("input_tokens")->as_int();
  ASSERT_TRUE(cmid * 100 >= tmid * 50);

  srv.stop();
}

ARCJET_TEST(http_server_per_response_ttft_and_cache_telemetry_openai_and_anthropic) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<PrefixCacheSimEngine>();
  engine->set_reply("hello");

  ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  HttpServer srv(cfg, tok, engine);
  ASSERT_TRUE(srv.start().ok());
  uint16_t port = srv.bound_port();

  // 1. OpenAI non-streaming: usage cache hit + timings.ttft_ms
  const std::string oai_1 = R"({"model":"Qwen4-35B-A3B","max_tokens":16,"reasoning_effort":"off","stream":false,"messages":[{"role":"system","content":"Long shared OpenAI system prompt for prefix caching test."},{"role":"user","content":"First"}]})";
  const std::string oai_2 = R"({"model":"Qwen4-35B-A3B","max_tokens":16,"reasoning_effort":"off","stream":false,"messages":[{"role":"system","content":"Long shared OpenAI system prompt for prefix caching test."},{"role":"user","content":"Second"}]})";
  ASSERT_EQ(http_request(port, "POST", "/v1/chat/completions", oai_1).status_code, 200);
  auto ro_ns = http_request(port, "POST", "/v1/chat/completions", oai_2);
  ASSERT_EQ(ro_ns.status_code, 200);
  auto jo_ns = JsonValue::parse(ro_ns.body);
  ASSERT_TRUE(jo_ns.ok());
  ASSERT_TRUE(jo_ns.value().find("usage")->find("prompt_cache_hit_tokens")->as_int() > 30);
  const auto* oai_timings_ns = jo_ns.value().find("timings");
  ASSERT_TRUE(oai_timings_ns != nullptr);
  ASSERT_TRUE(oai_timings_ns->find("ttft_ms") != nullptr);
  ASSERT_TRUE(oai_timings_ns->find("ttft_ms")->as_double() >= 0.0);
  ASSERT_TRUE(oai_timings_ns->find("cached_prompt_tokens")->as_int() > 30);

  // 2. OpenAI streaming: final SSE chunk carries usage cache hit + timings.ttft_ms
  const std::string oai_3 = R"({"model":"Qwen4-35B-A3B","max_tokens":16,"reasoning_effort":"off","stream":true,"messages":[{"role":"system","content":"Long shared OpenAI system prompt for prefix caching test."},{"role":"user","content":"Third"}]})";
  auto ro_sse = http_request(port, "POST", "/v1/chat/completions", oai_3);
  ASSERT_EQ(ro_sse.status_code, 200);
  bool oai_sse_saw_ttft = false;
  int64_t oai_sse_cached = 0;
  size_t pos = 0;
  while (pos < ro_sse.body.size()) {
    auto next = ro_sse.body.find("\n\n", pos);
    if (next == std::string::npos) break;
    std::string line = ro_sse.body.substr(pos, next - pos);
    if (line.rfind("data: ", 0) == 0 && line != "data: [DONE]") {
      auto cj = JsonValue::parse(line.substr(6));
      ASSERT_TRUE(cj.ok());
      if (const auto* tm = cj.value().find("timings")) {
        if (const auto* ttft = tm->find("ttft_ms"); ttft && ttft->as_double() >= 0.0) {
          oai_sse_saw_ttft = true;
        }
        if (const auto* cp = tm->find("cached_prompt_tokens")) {
          oai_sse_cached = cp->as_int();
        }
      }
    }
    pos = next + 2;
  }
  ASSERT_TRUE(oai_sse_saw_ttft);
  ASSERT_TRUE(oai_sse_cached > 30);

  // 3. Anthropic non-streaming: usage.cache_read_input_tokens + timings.ttft_ms
  engine->reset();
  const std::string ant_1 = R"({"model":"Qwen4-35B-A3B","max_tokens":16,"thinking":{"type":"disabled"},"system":"Long shared Anthropic system prompt for prefix caching test.","stream":false,"messages":[{"role":"user","content":"First"}]})";
  const std::string ant_2 = R"({"model":"Qwen4-35B-A3B","max_tokens":16,"thinking":{"type":"disabled"},"system":"Long shared Anthropic system prompt for prefix caching test.","stream":false,"messages":[{"role":"user","content":"Second"}]})";
  ASSERT_EQ(http_request(port, "POST", "/v1/messages", ant_1).status_code, 200);
  auto ra_ns = http_request(port, "POST", "/v1/messages", ant_2);
  ASSERT_EQ(ra_ns.status_code, 200);
  auto ja_ns = JsonValue::parse(ra_ns.body);
  ASSERT_TRUE(ja_ns.ok());
  const int64_t ant_ns_cached = ja_ns.value().find("usage")->find("cache_read_input_tokens")->as_int();
  ASSERT_TRUE(ant_ns_cached > 30);
  const auto* ant_timings_ns = ja_ns.value().find("timings");
  ASSERT_TRUE(ant_timings_ns != nullptr);
  ASSERT_TRUE(ant_timings_ns->find("ttft_ms") != nullptr);
  ASSERT_TRUE(ant_timings_ns->find("ttft_ms")->as_double() >= 0.0);
  ASSERT_EQ(ant_timings_ns->find("cached_prompt_tokens")->as_int(), ant_ns_cached);

  // 4. Anthropic streaming: message_start cache_read_input_tokens + message_delta timings.ttft_ms
  const std::string ant_3 = R"({"model":"Qwen4-35B-A3B","max_tokens":16,"thinking":{"type":"disabled"},"system":"Long shared Anthropic system prompt for prefix caching test.","stream":true,"messages":[{"role":"user","content":"Third"}]})";
  auto ra_sse = http_request(port, "POST", "/v1/messages", ant_3);
  ASSERT_EQ(ra_sse.status_code, 200);
  int64_t ant_sse_cached = 0;
  bool ant_sse_saw_ttft = false;
  int64_t ant_sse_timings_cached = 0;
  pos = 0;
  while (pos < ra_sse.body.size()) {
    auto next = ra_sse.body.find("\n\n", pos);
    if (next == std::string::npos) break;
    std::string block = ra_sse.body.substr(pos, next - pos);
    auto dpos = block.find("data: ");
    if (dpos != std::string::npos) {
      auto ej = JsonValue::parse(block.substr(dpos + 6));
      ASSERT_TRUE(ej.ok());
      const std::string etype = ej.value().find("type")->as_string();
      if (etype == "message_start") {
        ant_sse_cached = ej.value().find("message")->find("usage")->find("cache_read_input_tokens")->as_int();
      } else if (etype == "message_delta") {
        if (const auto* tm = ej.value().find("timings")) {
          if (const auto* ttft = tm->find("ttft_ms"); ttft && ttft->as_double() >= 0.0) {
            ant_sse_saw_ttft = true;
          }
          if (const auto* cp = tm->find("cached_prompt_tokens")) {
            ant_sse_timings_cached = cp->as_int();
          }
        }
      }
    }
    pos = next + 2;
  }
  ASSERT_TRUE(ant_sse_cached > 30);
  ASSERT_TRUE(ant_sse_saw_ttft);
  ASSERT_EQ(ant_sse_timings_cached, ant_sse_cached);

  srv.stop();
}

ARCJET_TEST(http_server_health_readiness_gating_and_warmup) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<MockInferenceEngine>();

  std::vector<uint32_t> scripted;
  for (unsigned char c : std::string("warmed ok")) scripted.push_back(c);
  scripted.push_back(Qwen4Config::im_end_token_id);
  engine->set_scripted_tokens(scripted);

  ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.model_id = "Qwen4-35B-A3B";
  cfg.dtype = "mock-w4";
  cfg.context_len = 4096;
  cfg.start_ready = false;

  HttpServer srv(cfg, tok, engine);
  ASSERT_TRUE(srv.start().ok());
  uint16_t port = srv.bound_port();
  ASSERT_TRUE(port > 0);
  ASSERT_TRUE(!srv.is_ready());

  // While warming up: /health must return 503 with status="warming_up"
  auto h_warm = http_request(port, "GET", "/health");
  ASSERT_EQ(h_warm.status_code, 503);
  auto hw_json = JsonValue::parse(h_warm.body);
  ASSERT_TRUE(hw_json.ok());
  ASSERT_EQ(hw_json.value().find("status")->as_string(), std::string("warming_up"));
  ASSERT_EQ(hw_json.value().find("last_request")->find("valid")->as_bool(), false);

  // Inference endpoints must return 503 while warming up (never feed cold engine)
  const std::string oai_req = R"({
    "model": "Qwen4-35B-A3B",
    "messages": [{"role": "user", "content": "hi"}],
    "reasoning_effort": "off",
    "stream": false
  })";
  auto oai_503 = http_request(port, "POST", "/v1/chat/completions", oai_req);
  ASSERT_EQ(oai_503.status_code, 503);
  auto oai_503_json = JsonValue::parse(oai_503.body);
  ASSERT_TRUE(oai_503_json.ok());
  ASSERT_EQ(oai_503_json.value().find("error")->find("code")->as_string(),
            std::string("warming_up"));

  const std::string ant_req = R"({
    "model": "Qwen4-35B-A3B",
    "max_tokens": 16,
    "thinking": {"type": "disabled"},
    "messages": [{"role": "user", "content": "hi"}],
    "stream": false
  })";
  auto ant_503 = http_request(port, "POST", "/v1/messages", ant_req);
  ASSERT_EQ(ant_503.status_code, 503);
  auto ant_503_json = JsonValue::parse(ant_503.body);
  ASSERT_TRUE(ant_503_json.ok());
  ASSERT_EQ(ant_503_json.value().find("type")->as_string(), std::string("error"));
  ASSERT_EQ(ant_503_json.value().find("error")->find("type")->as_string(),
            std::string("overloaded_error"));

  // /v1/models stays readable
  auto models = http_request(port, "GET", "/v1/models");
  ASSERT_EQ(models.status_code, 200);

  // Execute startup warmup pass: prefills, decodes, resets engine, then flips ready
  auto wres = srv.warmup_engine(/*prefill_tokens=*/64, /*decode_steps=*/2);
  ASSERT_TRUE(wres.ok());
  ASSERT_TRUE(srv.is_ready());
  ASSERT_TRUE(srv.warmup_ms() >= 0.0);
  ASSERT_TRUE(engine->decode_calls() >= 2u);
  // Calling warmup_engine() once already ready must be rejected cleanly
  ASSERT_TRUE(!srv.warmup_engine(/*prefill_tokens=*/16, /*decode_steps=*/1).ok());
  // Warmup must reset engine state so no warmup tokens leak into prefix cache
  ASSERT_TRUE(engine->last_prompt_tokens().empty());

  // After warmup: /health flips atomically to 200 ready and last_request stays invalid
  auto h_ready = http_request(port, "GET", "/health");
  ASSERT_EQ(h_ready.status_code, 200);
  auto hr_json = JsonValue::parse(h_ready.body);
  ASSERT_TRUE(hr_json.ok());
  ASSERT_EQ(hr_json.value().find("status")->as_string(), std::string("ready"));
  ASSERT_TRUE(hr_json.value().find("warmup_ms") != nullptr);
  ASSERT_TRUE(hr_json.value().find("warmup_ms")->as_double() >= 0.0);
  ASSERT_EQ(hr_json.value().find("last_request")->find("valid")->as_bool(), false);

  // First real request after warmup returns full clean output from token 0
  auto oai_ok = http_request(port, "POST", "/v1/chat/completions", oai_req);
  ASSERT_EQ(oai_ok.status_code, 200);
  auto ok_json = JsonValue::parse(oai_ok.body);
  ASSERT_TRUE(ok_json.ok());
  const std::string content =
      ok_json.value().find("choices")->as_array()[0].find("message")->find("content")->as_string();
  ASSERT_EQ(content, std::string("warmed ok"));

  // Manual readiness toggle also works cleanly
  srv.set_ready(false);
  ASSERT_EQ(http_request(port, "GET", "/health").status_code, 503);
  srv.set_ready(true);
  ASSERT_EQ(http_request(port, "GET", "/health").status_code, 200);

  srv.stop();
}

ARCJET_TEST(http_server_tcp_nodelay_and_incremental_sse_flush) {
  // 1. Verify configure_client_socket enables TCP_NODELAY
  int probe_fd = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_TRUE(probe_fd >= 0);
  ASSERT_TRUE(arcjet::server::configure_client_socket(probe_fd));
  int nodelay_val = 0;
  socklen_t opt_len = sizeof(nodelay_val);
  ASSERT_EQ(::getsockopt(probe_fd, IPPROTO_TCP, TCP_NODELAY, &nodelay_val, &opt_len), 0);
  ASSERT_TRUE(nodelay_val != 0);
  ::close(probe_fd);

  // 2. Verify per-token incremental SSE delivery on the wire (OpenAI & Anthropic)
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<MockInferenceEngine>();
  std::vector<uint32_t> scripted = {'A', 'B', 'C', 'D', 'E', Qwen4Config::im_end_token_id};
  engine->set_scripted_tokens(scripted);
  engine->set_step_delay_ms(40);

  ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  HttpServer srv(cfg, tok, engine);
  ASSERT_TRUE(srv.start().ok());
  uint16_t port = srv.bound_port();

  auto measure_sse_arrivals = [&](const std::string& path, const std::string& body,
                                  bool is_anthropic, std::string& out_headers,
                                  std::string& out_text) -> std::vector<double> {
    int fd = connect_localhost(port);
    ASSERT_TRUE(fd >= 0);
    int yes = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &yes, sizeof(yes));

    std::ostringstream req;
    req << "POST " << path << " HTTP/1.1\r\n"
        << "Host: 127.0.0.1:" << port << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    std::string raw_req = req.str();
    size_t sent = 0;
    while (sent < raw_req.size()) {
      ssize_t n = ::send(fd, raw_req.data() + sent, raw_req.size() - sent, 0);
      ASSERT_TRUE(n > 0);
      sent += static_cast<size_t>(n);
    }

    const auto t_start = std::chrono::steady_clock::now();
    std::vector<double> arrival_ms;
    std::string buf;
    bool got_headers = false;
    char tmp[1024];
    while (true) {
      ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
      if (n <= 0) break;
      const auto now_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start)
              .count();
      buf.append(tmp, static_cast<size_t>(n));
      if (!got_headers) {
        auto hend = buf.find("\r\n\r\n");
        if (hend == std::string::npos) continue;
        out_headers = buf.substr(0, hend);
        buf.erase(0, hend + 4);
        got_headers = true;
      }
      while (true) {
        auto fsep = buf.find("\n\n");
        if (fsep == std::string::npos) break;
        std::string frame = buf.substr(0, fsep);
        buf.erase(0, fsep + 2);
        auto dpos = frame.find("data: ");
        if (dpos == std::string::npos) continue;
        std::string payload = frame.substr(dpos + 6);
        if (payload == "[DONE]") continue;
        auto jres = JsonValue::parse(payload);
        if (!jres.ok()) continue;
        if (!is_anthropic) {
          const auto* ch = jres.value().find("choices");
          if (ch && ch->is_array() && !ch->as_array().empty()) {
            const auto* dl = ch->as_array()[0].find("delta");
            if (dl && dl->is_object()) {
              if (const auto* ct = dl->find("content"); ct && ct->is_string() && !ct->as_string().empty()) {
                out_text += ct->as_string();
                arrival_ms.push_back(now_ms);
              }
            }
          }
        } else {
          const auto* tp = jres.value().find("type");
          if (tp && tp->is_string() && tp->as_string() == "content_block_delta") {
            const auto* dl = jres.value().find("delta");
            if (dl && dl->is_object()) {
              if (const auto* tx = dl->find("text"); tx && tx->is_string() && !tx->as_string().empty()) {
                out_text += tx->as_string();
                arrival_ms.push_back(now_ms);
              }
            }
          }
        }
      }
    }
    ::close(fd);
    return arrival_ms;
  };

  // OpenAI streaming
  std::string oai_hdrs, oai_txt;
  auto oai_times = measure_sse_arrivals(
      "/v1/chat/completions",
      R"({"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"go"}],"reasoning_effort":"off","stream":true})",
      false, oai_hdrs, oai_txt);
  ASSERT_TRUE(oai_hdrs.find("X-Accel-Buffering: no") != std::string::npos);
  ASSERT_EQ(oai_txt, std::string("ABCDE"));
  ASSERT_EQ(oai_times.size(), size_t(5));
  // 4 inter-token gaps * 40ms = ~160ms; if buffered until EOF span would be ~0ms
  ASSERT_TRUE((oai_times.back() - oai_times.front()) >= 100.0);

  // Anthropic streaming
  std::string ant_hdrs, ant_txt;
  auto ant_times = measure_sse_arrivals(
      "/v1/messages",
      R"({"model":"Qwen4-35B-A3B","max_tokens":16,"thinking":{"type":"disabled"},"messages":[{"role":"user","content":"go"}],"stream":true})",
      true, ant_hdrs, ant_txt);
  ASSERT_TRUE(ant_hdrs.find("X-Accel-Buffering: no") != std::string::npos);
  ASSERT_EQ(ant_txt, std::string("ABCDE"));
  ASSERT_EQ(ant_times.size(), size_t(5));
  ASSERT_TRUE((ant_times.back() - ant_times.front()) >= 100.0);

  srv.stop();
}

ARCJET_TEST(http_server_prompt_lookup_health_telemetry_and_anthropic_tools) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<MockInferenceEngine>();

  // Script a Qwen4 XML tool call + stop token to verify tool-calling & Anthropic /v1/messages
  // end-to-end with prompt-lookup enabled AND /health telemetry exposure!
  const std::string tool_xml =
      "<tool_call>\n<function=edit_file>\n<parameter=path>src/app.cpp</parameter>\n"
      "<parameter=line>42</parameter>\n</function>\n</tool_call>";
  std::vector<uint32_t> scripted = tok.encode(tool_xml, /*parse_special=*/true);
  scripted.push_back(Qwen4Config::im_end_token_id);
  engine->set_scripted_tokens(scripted);
  engine->set_mock_lookup_stats(/*enabled=*/true, /*proposals=*/32u, /*accepted=*/28u,
                                /*steps=*/8u, /*total_steps=*/10u, /*index_bytes=*/851968u,
                                /*work_ms=*/0.125);

  ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.mtp_enabled = true;
  cfg.prompt_lookup_enabled = true;
  cfg.prompt_lookup_index_bytes = 851968u;
  HttpServer srv(cfg, tok, engine);
  ASSERT_TRUE(srv.start().ok());
  uint16_t port = srv.bound_port();

  // 1. Pre-request /health reports prompt_lookup_enabled=true and bounded index size
  {
    auto h = http_request(port, "GET", "/health");
    ASSERT_EQ(h.status_code, 200);
    auto hj = JsonValue::parse(h.body);
    ASSERT_TRUE(hj.ok());
    ASSERT_TRUE(hj.value().find("prompt_lookup_enabled") != nullptr);
    ASSERT_EQ(hj.value().find("prompt_lookup_enabled")->as_bool(), true);
    ASSERT_EQ(hj.value().find("prompt_lookup_index_bytes")->as_int(), int64_t(851968));
  }

  // 2. Anthropic /v1/messages with tool_use + prompt lookup enabled
  const std::string ant_tool_req = R"({
    "model": "Qwen4-35B-A3B",
    "max_tokens": 128,
    "thinking": {"type": "disabled"},
    "tools": [{
      "name": "edit_file",
      "description": "Edit a source file",
      "input_schema": {
        "type": "object",
        "properties": {
          "path": {"type": "string"},
          "line": {"type": "integer"}
        },
        "required": ["path", "line"]
      }
    }],
    "messages": [{"role": "user", "content": "Edit src/app.cpp line 42"}],
    "stream": false
  })";
  auto ant_resp = http_request(port, "POST", "/v1/messages", ant_tool_req);
  ASSERT_EQ(ant_resp.status_code, 200);
  auto aj = JsonValue::parse(ant_resp.body);
  ASSERT_TRUE(aj.ok());
  ASSERT_EQ(aj.value().find("stop_reason")->as_string(), std::string("tool_use"));
  const auto* content = aj.value().find("content");
  ASSERT_TRUE(content && content->is_array() && !content->as_array().empty());
  bool found_tool_use = false;
  for (const auto& blk : content->as_array()) {
    if (blk.find("type")->as_string() == "tool_use") {
      found_tool_use = true;
      ASSERT_EQ(blk.find("name")->as_string(), std::string("edit_file"));
      ASSERT_EQ(blk.find("input")->find("path")->as_string(), std::string("src/app.cpp"));
      ASSERT_EQ(blk.find("input")->find("line")->as_int(), int64_t(42));
    }
  }
  ASSERT_TRUE(found_tool_use);

  // 3. Post-request /health exposes last_request lookup telemetry accurately
  {
    auto h = http_request(port, "GET", "/health");
    ASSERT_EQ(h.status_code, 200);
    auto hj = JsonValue::parse(h.body);
    ASSERT_TRUE(hj.ok());
    const auto* last = hj.value().find("last_request");
    ASSERT_TRUE(last != nullptr);
    ASSERT_EQ(last->find("valid")->as_bool(), true);
    ASSERT_EQ(last->find("lookup_proposals")->as_int(), int64_t(32));
    ASSERT_EQ(last->find("lookup_accepted")->as_int(), int64_t(28));
    ASSERT_EQ(last->find("lookup_steps")->as_int(), int64_t(8));
    ASSERT_NEAR(last->find("lookup_hit_rate")->as_double(), 0.8, 1e-6);
    ASSERT_NEAR(last->find("lookup_accept_rate")->as_double(), 0.875, 1e-6);
    ASSERT_EQ(last->find("lookup_index_bytes")->as_int(), int64_t(851968));
    ASSERT_NEAR(last->find("lookup_work_ms")->as_double(), 0.125, 1e-6);
  }

  // 4. OpenAI /v1/chat/completions tool-calling also works with prompt-lookup enabled
  const std::string oai_tool_req = R"({
    "model": "Qwen4-35B-A3B",
    "reasoning_effort": "off",
    "tools": [{
      "type": "function",
      "function": {
        "name": "edit_file",
        "description": "Edit a source file",
        "parameters": {
          "type": "object",
          "properties": {
            "path": {"type": "string"},
            "line": {"type": "integer"}
          }
        }
      }
    }],
    "messages": [{"role": "user", "content": "Edit src/app.cpp line 42"}],
    "stream": false
  })";
  auto oai_resp = http_request(port, "POST", "/v1/chat/completions", oai_tool_req);
  ASSERT_EQ(oai_resp.status_code, 200);
  auto oj = JsonValue::parse(oai_resp.body);
  ASSERT_TRUE(oj.ok());
  const auto& c0 = oj.value().find("choices")->as_array()[0];
  ASSERT_EQ(c0.find("finish_reason")->as_string(), std::string("tool_calls"));
  const auto* timings = oj.value().find("timings");
  ASSERT_TRUE(timings != nullptr);
  ASSERT_EQ(timings->find("lookup_proposals")->as_int(), int64_t(32));
  ASSERT_EQ(timings->find("lookup_accepted")->as_int(), int64_t(28));
  ASSERT_NEAR(timings->find("lookup_hit_rate")->as_double(), 0.8, 1e-6);

  srv.stop();

  // 5. Runtime toggle OFF: /health reports prompt_lookup_enabled=false and 0 proposals
  auto engine_off = std::make_shared<MockInferenceEngine>();
  engine_off->set_scripted_tokens(scripted);
  engine_off->set_mock_lookup_stats(/*enabled=*/false, 0u, 0u, 0u, 10u, 851968u, 0.0);
  ServerConfig cfg_off;
  cfg_off.host = "127.0.0.1";
  cfg_off.port = 0;
  cfg_off.mtp_enabled = true;
  cfg_off.prompt_lookup_enabled = false;
  cfg_off.prompt_lookup_index_bytes = 851968u;
  HttpServer srv_off(cfg_off, tok, engine_off);
  ASSERT_TRUE(srv_off.start().ok());
  auto h_off = http_request(srv_off.bound_port(), "GET", "/health");
  ASSERT_EQ(h_off.status_code, 200);
  auto h_off_j = JsonValue::parse(h_off.body);
  ASSERT_TRUE(h_off_j.ok());
  ASSERT_EQ(h_off_j.value().find("prompt_lookup_enabled")->as_bool(), false);
  // Ticket 21: /health reports the MTP prompt-KV pass (false until the engine says it is active).
  ASSERT_TRUE(h_off_j.value().find("mtp_prompt_kv_enabled") != nullptr);
  ASSERT_EQ(h_off_j.value().find("mtp_prompt_kv_enabled")->as_bool(), false);
  srv_off.set_mtp_prompt_kv_enabled(true);
  {
    auto h_on = http_request(srv_off.bound_port(), "GET", "/health");
    auto h_on_j = JsonValue::parse(h_on.body);
    ASSERT_TRUE(h_on_j.ok());
    ASSERT_EQ(h_on_j.value().find("mtp_prompt_kv_enabled")->as_bool(), true);
  }
  srv_off.stop();
}

namespace {

// Scripted engine exposing SSD cold-tier telemetry and counting request-complete hooks.
class SsdTelemetryEngine final : public arcjet::InferenceEngine {
 public:
  arcjet::Result<void> load(const arcjet::LoadOptions&) override { return arcjet::Result<void>::Ok(); }
  arcjet::Result<void> prefill(const std::vector<uint32_t>& tokens) override {
    prompt_tokens_ = tokens.size();
    cursor_ = 0;
    return arcjet::Result<void>::Ok();
  }
  arcjet::Result<void> prefill_cached(const std::vector<uint32_t>& tokens,
                                      const std::vector<uint32_t>&) override {
    prompt_tokens_ = tokens.size();
    cursor_ = 0;
    return arcjet::Result<void>::Ok();
  }
  arcjet::Result<uint32_t> decode_step(const arcjet::GenerationRequest&) override {
    static const char kReply[] = "ok";
    if (cursor_ < 2u) return arcjet::Result<uint32_t>::Ok(static_cast<uint8_t>(kReply[cursor_++]));
    return arcjet::Result<uint32_t>::Ok(Qwen4Config::im_end_token_id);
  }
  void reset() override {}
  void on_request_complete() override { completes_.fetch_add(1); }
  arcjet::EngineStats stats() const override {
    arcjet::EngineStats st;
    st.prompt_tokens = prompt_tokens_;
    st.cached_prompt_tokens = 20;  // 20 reused tokens, all restored from SSD
    st.ssd.enabled = true;
    st.ssd.cached_tokens = 20;
    st.ssd.entries = 3;
    st.ssd.bytes = 123456789;
    st.ssd.cap_bytes = 50000000000ULL;
    st.ssd.hits = 7;
    st.ssd.misses = 2;
    st.ssd.writes = 5;
    st.ssd.evictions = 6;
    st.ssd.orphan_blocks_removed = 4;
    st.ssd.restore_ms = 12.5;
    st.ssd.restore_gbps = 3.25;
    return st;
  }
  int completes() const { return completes_.load(); }

 private:
  uint64_t prompt_tokens_ = 0;
  uint32_t cursor_ = 0;
  std::atomic<int> completes_{0};
};

}  // namespace

ARCJET_TEST(http_server_ssd_cache_hook_health_and_timings) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<SsdTelemetryEngine>();
  ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.kv_cache_dir = "/kvcache";
  HttpServer srv(cfg, tok, engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();

  const std::string oai_ns = R"({"model":"m","max_tokens":8,"reasoning_effort":"off","stream":false,"messages":[{"role":"user","content":"Hi there, long enough prompt"}]})";
  const std::string oai_sse = R"({"model":"m","max_tokens":8,"reasoning_effort":"off","stream":true,"messages":[{"role":"user","content":"Hi there, long enough prompt"}]})";
  const std::string ant_ns = R"({"model":"m","max_tokens":8,"thinking":{"type":"disabled"},"stream":false,"messages":[{"role":"user","content":"Hi there, long enough prompt"}]})";
  const std::string ant_sse = R"({"model":"m","max_tokens":8,"thinking":{"type":"disabled"},"stream":true,"messages":[{"role":"user","content":"Hi there, long enough prompt"}]})";

  auto r1 = http_request(port, "POST", "/v1/chat/completions", oai_ns);
  ASSERT_EQ(r1.status_code, 200);
  auto j1 = JsonValue::parse(r1.body);
  ASSERT_TRUE(j1.ok());
  ASSERT_EQ(j1.value().find("usage")->find("prompt_tokens_details")->find("cached_tokens")->as_int(), 20);
  ASSERT_EQ(j1.value().find("timings")->find("ssd_cached_tokens")->as_int(), 20);
  ASSERT_EQ(http_request(port, "POST", "/v1/chat/completions", oai_sse).status_code, 200);
  auto r3 = http_request(port, "POST", "/v1/messages", ant_ns);
  ASSERT_EQ(r3.status_code, 200);
  auto j3 = JsonValue::parse(r3.body);
  ASSERT_TRUE(j3.ok());
  ASSERT_EQ(j3.value().find("usage")->find("cache_read_input_tokens")->as_int(), 20);
  ASSERT_EQ(j3.value().find("timings")->find("ssd_cached_tokens")->as_int(), 20);
  ASSERT_EQ(http_request(port, "POST", "/v1/messages", ant_sse).status_code, 200);

  // The hook runs after the final bytes are sent; allow it to land.
  for (int i = 0; i < 200 && engine->completes() < 4; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  ASSERT_EQ(engine->completes(), 4);

  auto h = http_request(port, "GET", "/health");
  ASSERT_EQ(h.status_code, 200);
  auto jh = JsonValue::parse(h.body);
  ASSERT_TRUE(jh.ok());
  const auto* ssd = jh.value().find("ssd_prefix_cache");
  ASSERT_TRUE(ssd != nullptr);
  ASSERT_TRUE(ssd->find("enabled")->as_bool());
  ASSERT_EQ(ssd->find("dir")->as_string(), std::string("/kvcache"));
  ASSERT_EQ(ssd->find("entries")->as_int(), 3);
  ASSERT_EQ(ssd->find("bytes")->as_int(), 123456789);
  ASSERT_EQ(ssd->find("hits")->as_int(), 7);
  ASSERT_EQ(ssd->find("misses")->as_int(), 2);
  ASSERT_EQ(ssd->find("writes")->as_int(), 5);
  // Orphan-block clean-up is reported on its own, never folded into the LRU `evictions` count.
  ASSERT_EQ(ssd->find("evictions")->as_int(), 6);
  ASSERT_EQ(ssd->find("orphan_blocks_removed")->as_int(), 4);
  ASSERT_EQ(ssd->find("last_restore_tokens")->as_int(), 20);
  ASSERT_NEAR(ssd->find("last_restore_gbps")->as_double(), 3.25, 1e-9);
  srv.stop();
}

// ---------------------------------------------------------------------------
// Ticket 19: grammar-constrained tool calls through the HTTP layer
// ---------------------------------------------------------------------------

namespace {

// `<tool_call>` + `body` (+ optional `</tool_call>`) + <|im_end|>. The structural tags are
// scripted by token id (248058 / 248059) so the script never depends on how the tag text is spelled.
std::vector<uint32_t> t19_tool_script(const BpeTokenizer& tok, const std::string& body,
                                      bool close_the_call) {
  std::vector<uint32_t> out;
  out.push_back(248058u);  // <tool_call>
  for (uint32_t t : tok.encode(body, /*parse_special=*/false)) out.push_back(t);
  if (close_the_call) out.push_back(248059u);  // </tool_call>
  out.push_back(Qwen4Config::im_end_token_id);
  return out;
}

std::string t19_tool_request(bool opt_out) {
  std::string body = R"({
    "model": "Qwen4-35B-A3B",
    "messages": [{"role": "user", "content": "Weather in Paris?"}],
    "reasoning_effort": "off",
    "tools": [{
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "Weather for a city",
        "parameters": {
          "type": "object",
          "properties": {"location": {"type": "string"}},
          "required": ["location"]
        }
      }
    }],
    "tool_choice": "auto",
    "stream": false)";
  if (opt_out) body += R"(, "arcjet_tool_grammar": false)";
  body += "\n}";
  return body;
}

}  // namespace

ARCJET_TEST(http_server_tool_grammar_repairs_forced_malformed_tool_call) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<MockInferenceEngine>();
  // The model opens a valid call and then tries to stop mid-string: no `</parameter>`,
  // no `</function>`, no `</tool_call>`.
  engine->set_scripted_tokens(t19_tool_script(
      tok, "\n<function=get_weather>\n<parameter=location>\nParis", /*close_the_call=*/false));

  ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  HttpServer srv(cfg, tok, engine);
  ASSERT_TRUE(srv.start().ok());
  uint16_t port = srv.bound_port();

  auto resp = http_request(port, "POST", "/v1/chat/completions", t19_tool_request(false));
  ASSERT_EQ(resp.status_code, 200);
  auto j = JsonValue::parse(resp.body);
  ASSERT_TRUE(j.ok());
  const auto& c0 = j.value().find("choices")->as_array()[0];
  ASSERT_EQ(c0.find("finish_reason")->as_string(), std::string("tool_calls"));
  const auto* msg = c0.find("message");
  ASSERT_TRUE(msg != nullptr);
  const auto* tcs = msg->find("tool_calls");
  ASSERT_TRUE(tcs != nullptr && tcs->is_array() && tcs->as_array().size() == 1);
  const auto* fn = tcs->as_array()[0].find("function");
  ASSERT_TRUE(fn != nullptr);
  ASSERT_EQ(fn->find("name")->as_string(), std::string("get_weather"));
  auto args = JsonValue::parse(fn->find("arguments")->as_string());
  ASSERT_TRUE(args.ok());
  ASSERT_TRUE(args.value().is_object());
  ASSERT_EQ(args.value().find("location")->as_string(), std::string("Paris"));
  // No raw tag text leaked into content.
  const auto* content = msg->find("content");
  ASSERT_TRUE(content != nullptr && content->is_null());

  // /health exposes the grammar switch and the engine's redraw counters.
  auto health = http_request(port, "GET", "/health");
  ASSERT_EQ(health.status_code, 200);
  auto hj = JsonValue::parse(health.body);
  ASSERT_TRUE(hj.ok());
  const auto* tg = hj.value().find("tool_grammar_enabled");
  ASSERT_TRUE(tg != nullptr);
  ASSERT_EQ(tg->as_bool(), true);
  const auto* last = hj.value().find("last_request");
  ASSERT_TRUE(last != nullptr);
  const auto* redraws = last->find("grammar_redraws");
  ASSERT_TRUE(redraws != nullptr);
  ASSERT_TRUE(redraws->as_int() >= 1);

  srv.stop();
}

ARCJET_TEST(http_server_tool_grammar_opt_out_matches_todays_behavior) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<MockInferenceEngine>();
  const std::string malformed = "\n<function=get_weather>\n<parameter=location>\nParis";
  const std::string valid =
      "\n<function=get_weather>\n<parameter=location>\nParis\n</parameter>\n</function>\n";
  engine->set_scripted_tokens(t19_tool_script(tok, malformed, /*close_the_call=*/false));

  ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  HttpServer srv(cfg, tok, engine);
  ASSERT_TRUE(srv.start().ok());
  uint16_t port = srv.bound_port();

  // 1. Opt-out: the malformed call is NOT repaired — exactly today's behaviour.
  auto off = http_request(port, "POST", "/v1/chat/completions", t19_tool_request(true));
  ASSERT_EQ(off.status_code, 200);
  auto oj = JsonValue::parse(off.body);
  ASSERT_TRUE(oj.ok());
  const auto& oc0 = oj.value().find("choices")->as_array()[0];
  ASSERT_EQ(oc0.find("finish_reason")->as_string(), std::string("stop"));
  ASSERT_TRUE(oc0.find("message")->find("tool_calls") == nullptr);

  // 2. A valid call is identical with grammar on and off.
  engine->set_scripted_tokens(t19_tool_script(tok, valid, /*close_the_call=*/true));
  auto on = http_request(port, "POST", "/v1/chat/completions", t19_tool_request(false));
  ASSERT_EQ(on.status_code, 200);
  auto on_j = JsonValue::parse(on.body);
  ASSERT_TRUE(on_j.ok());

  engine->set_scripted_tokens(t19_tool_script(tok, valid, /*close_the_call=*/true));
  auto off2 = http_request(port, "POST", "/v1/chat/completions", t19_tool_request(true));
  ASSERT_EQ(off2.status_code, 200);
  auto off2_j = JsonValue::parse(off2.body);
  ASSERT_TRUE(off2_j.ok());

  const auto* on_tcs =
      on_j.value().find("choices")->as_array()[0].find("message")->find("tool_calls");
  const auto* off_tcs =
      off2_j.value().find("choices")->as_array()[0].find("message")->find("tool_calls");
  ASSERT_TRUE(on_tcs != nullptr && on_tcs->is_array() && on_tcs->as_array().size() == 1);
  ASSERT_TRUE(off_tcs != nullptr && off_tcs->is_array() && off_tcs->as_array().size() == 1);
  ASSERT_EQ(on_tcs->as_array()[0].find("function")->find("name")->as_string(),
            std::string("get_weather"));
  ASSERT_EQ(off_tcs->as_array()[0].find("function")->find("name")->as_string(),
            std::string("get_weather"));
  ASSERT_EQ(on_tcs->as_array()[0].find("function")->find("arguments")->as_string(),
            off_tcs->as_array()[0].find("function")->find("arguments")->as_string());

  srv.stop();
}

ARCJET_TEST(http_server_quoted_tool_tag_text_is_plain_in_prompt_and_answer) {
  // Deploy #4.2 (2026-12-11). Live #4.1 failures: (1) a user message quoting `<tool_call>` with
  // tools declared got an answer cut at "the literal text `"; (2) a tool result holding a parser
  // test made the model's summary end in a spurious tool call. Message text must reach the model as
  // text (only the template's own tags are tag tokens), and a tag the model quotes inside code is
  // text in the answer — with the grammar guard on and off.
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<MockInferenceEngine>();
  std::vector<uint32_t> answer;
  for (uint32_t t : tok.encode("In the Qwen chat format, the literal text `", false)) {
    answer.push_back(t);
  }
  answer.push_back(248058u);  // the model echoes the real tag token while quoting it
  for (uint32_t t : tok.encode("` starts each call, and `", false)) answer.push_back(t);
  answer.push_back(248059u);
  for (uint32_t t : tok.encode("` ends it.", false)) answer.push_back(t);
  answer.push_back(Qwen4Config::im_end_token_id);
  const std::string want_text =
      "In the Qwen chat format, the literal text `<tool_call>` starts each call, and "
      "`</tool_call>` ends it.";

  ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  HttpServer srv(cfg, tok, engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();

  for (bool opt_out : {false, true}) {
    engine->set_scripted_tokens(answer);
    std::string body = R"({
      "model": "Qwen4-35B-A3B",
      "messages": [
        {"role": "user", "content": "Explain this file:\n```\nTEST(<tool_call>\\n<function=get_weather>\\n</function>\\n</tool_call>)\n```"}
      ],
      "reasoning_effort": "off",
      "tools": [{"type": "function", "function": {"name": "get_weather",
        "parameters": {"type": "object", "properties": {"location": {"type": "string"}}}}}],
      "stream": false)";
    if (opt_out) body += R"(, "arcjet_tool_grammar": false)";
    body += "\n}";
    auto resp = http_request(port, "POST", "/v1/chat/completions", body);
    ASSERT_EQ(resp.status_code, 200);
    auto j = JsonValue::parse(resp.body);
    ASSERT_TRUE(j.ok());
    const auto& c0 = j.value().find("choices")->as_array()[0];
    ASSERT_EQ(c0.find("finish_reason")->as_string(), std::string("stop"));
    const auto* msg = c0.find("message");
    ASSERT_TRUE(msg->find("tool_calls") == nullptr);
    ASSERT_EQ(msg->find("content")->as_string(), want_text);

    // Prompt: the tools-block format example is the only `<tool_call>` / `</tool_call>` tag token;
    // the user's pasted copies are plain text.
    const auto prompt = engine->last_prompt_tokens();
    size_t opens = 0, closes = 0;
    for (uint32_t t : prompt) {
      opens += (t == 248058u) ? 1u : 0u;
      closes += (t == 248059u) ? 1u : 0u;
    }
    ASSERT_EQ(opens, size_t{1});
    ASSERT_EQ(closes, size_t{1});
  }
  srv.stop();
}

ARCJET_TEST(http_server_health_reports_mtp_rollback_mode_t14) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<MockInferenceEngine>();
  ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.model_id = "Qwen4-35B-A3B";
  cfg.dtype = "mock-q4";
  cfg.context_len = 4096;
  cfg.mtp_enabled = true;

  HttpServer srv(cfg, tok, engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();

  const auto get_modes = [&](std::string& mode, std::string& requested) {
    auto health = http_request(port, "GET", "/health");
    ASSERT_EQ(health.status_code, 200);
    auto hjson = JsonValue::parse(health.body);
    ASSERT_TRUE(hjson.ok());
    const auto* m = hjson.value().find("mtp_rollback_mode");
    const auto* r = hjson.value().find("mtp_rollback_requested");
    ASSERT_TRUE(m != nullptr && r != nullptr);
    mode = m->as_string();
    requested = r->as_string();
  };

  std::string mode, requested;
  // Nothing reported yet (engine without MTP, or before the model is loaded).
  get_modes(mode, requested);
  ASSERT_EQ(mode, std::string("n/a"));
  ASSERT_EQ(requested, std::string("n/a"));

  srv.set_mtp_rollback(/*mode=*/0u, /*requested=*/0u);  // default: snapshot + replay
  get_modes(mode, requested);
  ASSERT_EQ(mode, std::string("replay"));
  ASSERT_EQ(requested, std::string("replay"));

  srv.set_mtp_rollback(/*mode=*/1u, /*requested=*/1u);  // opt-in tape, supported shape
  get_modes(mode, requested);
  ASSERT_EQ(mode, std::string("tape"));
  ASSERT_EQ(requested, std::string("tape"));

  srv.set_mtp_rollback(/*mode=*/0u, /*requested=*/1u);  // tape requested, shape unsupported
  get_modes(mode, requested);
  ASSERT_EQ(mode, std::string("replay"));
  ASSERT_EQ(requested, std::string("tape"));

  srv.stop();
}

ARCJET_TEST(t40_thinking_budget_visible_floor_prevents_empty_content_and_strict_restores_legacy) {
  unsetenv("ARCJET_THINKING_BUDGET_MODE");

  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<MockInferenceEngine>();
  ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.context_len = 4096;
  cfg.split_thinking = true;

  HttpServer srv(cfg, tok, engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();

  // Case 1: 60 tokens of <think> reasoning (> max_tokens=32!) + natural </think> + 50 visible 'A' tokens.
  std::vector<uint32_t> natural_close_script;
  for (int i = 0; i < 60; ++i) natural_close_script.push_back(static_cast<uint32_t>('r'));
  natural_close_script.push_back(248069u);  // </think>
  for (int i = 0; i < 50; ++i) natural_close_script.push_back(static_cast<uint32_t>('A'));
  natural_close_script.push_back(Qwen4Config::im_end_token_id);

  // (1a) OpenAI non-streaming with max_tokens=32 under default `visible_floor`:
  //      Survives 60-token <think> and emits exact 32 visible 'A' tokens!
  engine->set_scripted_tokens(natural_close_script);
  const std::string oai_body = R"({
    "model": "Qwen4-35B-A3B",
    "max_tokens": 32,
    "stream": false,
    "messages": [{"role": "user", "content": "Solve concisely."}]
  })";
  auto r_oai = http_request(port, "POST", "/v1/chat/completions", oai_body);
  ASSERT_EQ(r_oai.status_code, 200);
  auto j_oai = JsonValue::parse(r_oai.body);
  ASSERT_TRUE(j_oai.ok());
  const auto& ch0 = j_oai.value().find("choices")->as_array()[0];
  ASSERT_EQ(ch0.find("finish_reason")->as_string(), std::string("length"));
  ASSERT_EQ(ch0.find("message")->find("reasoning_content")->as_string(), std::string(60u, 'r'));
  ASSERT_EQ(ch0.find("message")->find("content")->as_string(), std::string(32u, 'A'));
  ASSERT_EQ(j_oai.value().find("usage")->find("completion_tokens")->as_int(), int64_t{60 + 1 + 32});

  // (1b) Anthropic non-streaming with max_tokens=32 under default `visible_floor`:
  engine->set_scripted_tokens(natural_close_script);
  const std::string ant_body = R"({
    "model": "Qwen4-35B-A3B",
    "max_tokens": 32,
    "stream": false,
    "messages": [{"role": "user", "content": "Solve concisely."}]
  })";
  auto r_ant = http_request(port, "POST", "/v1/messages", ant_body);
  ASSERT_EQ(r_ant.status_code, 200);
  auto j_ant = JsonValue::parse(r_ant.body);
  ASSERT_TRUE(j_ant.ok());
  ASSERT_EQ(j_ant.value().find("stop_reason")->as_string(), std::string("max_tokens"));
  const auto& ant_blocks = j_ant.value().find("content")->as_array();
  ASSERT_EQ(ant_blocks.size(), size_t{2});
  ASSERT_EQ(ant_blocks[0].find("type")->as_string(), std::string("thinking"));
  ASSERT_EQ(ant_blocks[0].find("thinking")->as_string(), std::string(60u, 'r'));
  ASSERT_EQ(ant_blocks[1].find("type")->as_string(), std::string("text"));
  ASSERT_EQ(ant_blocks[1].find("text")->as_string(), std::string(32u, 'A'));

  // Case 2: Runaway <think> (260 't' tokens without </think>, then visible "Visible answer!" + im_end):
  //         `ForceCloseThinkConstraint` force-closes `</think>` at the 256-token thinking allowance
  //         and emits non-empty visible answer content within `max_tokens = 32`!
  std::vector<uint32_t> runaway_think_script;
  for (int i = 0; i < 256; ++i) runaway_think_script.push_back(static_cast<uint32_t>('t'));
  for (unsigned char c : std::string("Visible answer!")) runaway_think_script.push_back(c);
  runaway_think_script.push_back(Qwen4Config::im_end_token_id);

  engine->set_scripted_tokens(runaway_think_script);
  auto r_force = http_request(port, "POST", "/v1/chat/completions", oai_body);
  ASSERT_EQ(r_force.status_code, 200);
  auto j_force = JsonValue::parse(r_force.body);
  ASSERT_TRUE(j_force.ok());
  const auto& ch_force = j_force.value().find("choices")->as_array()[0];
  ASSERT_EQ(ch_force.find("finish_reason")->as_string(), std::string("stop"));
  const std::string forced_content = ch_force.find("message")->find("content")->as_string();
  ASSERT_TRUE(forced_content.find("Visible answer!") != std::string::npos);
  ASSERT_TRUE(forced_content.size() <= 32u);

  // (2b) Streaming SSE (OpenAI & Anthropic) with runaway <think> + 50 visible 'B' tokens:
  //      Force-closes `</think>` and caps visible output to exact `max_tokens = 32` (`length` / `max_tokens`).
  std::vector<uint32_t> runaway_long_visible_script;
  for (int i = 0; i < 256; ++i) runaway_long_visible_script.push_back(static_cast<uint32_t>('t'));
  for (int i = 0; i < 50; ++i) runaway_long_visible_script.push_back(static_cast<uint32_t>('B'));
  runaway_long_visible_script.push_back(Qwen4Config::im_end_token_id);

  engine->set_scripted_tokens(runaway_long_visible_script);
  const std::string oai_stream_body = R"({
    "model": "Qwen4-35B-A3B",
    "max_tokens": 32,
    "stream": true,
    "messages": [{"role": "user", "content": "Solve concisely."}]
  })";
  auto r_oai_sse = http_request(port, "POST", "/v1/chat/completions", oai_stream_body);
  ASSERT_EQ(r_oai_sse.status_code, 200);
  ASSERT_TRUE(r_oai_sse.body.find("\"finish_reason\":\"length\"") != std::string::npos);
  ASSERT_TRUE(r_oai_sse.body.find("data: [DONE]") != std::string::npos);
  std::string sse_content;
  {
    std::istringstream iss(r_oai_sse.body);
    std::string line;
    while (std::getline(iss, line)) {
      if (line.rfind("data: {", 0) == 0) {
        auto cj = JsonValue::parse(line.substr(6));
        ASSERT_TRUE(cj.ok());
        const auto* chs = cj.value().find("choices");
        if (chs && chs->is_array() && !chs->as_array().empty()) {
          if (const auto* d = chs->as_array()[0].find("delta"); d && d->is_object()) {
            if (const auto* c = d->find("content"); c && c->is_string()) {
              sse_content += c->as_string();
            }
          }
        }
      }
    }
  }
  ASSERT_EQ(sse_content, std::string(32u, 'B'));  // T08: no newline after the forced close

  engine->set_scripted_tokens(runaway_long_visible_script);
  const std::string ant_stream_body = R"({
    "model": "Qwen4-35B-A3B",
    "max_tokens": 32,
    "stream": true,
    "messages": [{"role": "user", "content": "Solve concisely."}]
  })";
  auto r_ant_sse = http_request(port, "POST", "/v1/messages", ant_stream_body);
  ASSERT_EQ(r_ant_sse.status_code, 200);
  ASSERT_TRUE(r_ant_sse.body.find("\"stop_reason\":\"max_tokens\"") != std::string::npos);
  ASSERT_TRUE(r_ant_sse.body.find("\"type\":\"text_delta\"") != std::string::npos);
  ASSERT_TRUE(r_ant_sse.body.find("event: message_stop") != std::string::npos);

  // (2c) Composability with inner `ToolCallGuard`: runaway <think> force-closed -> unclosed XML
  //      `<tool_call>` is STILL grammar-repaired by `ToolCallGuard`!
  std::vector<uint32_t> runaway_then_malformed_tool;
  for (int i = 0; i < 256; ++i) runaway_then_malformed_tool.push_back(static_cast<uint32_t>('t'));
  const auto tool_tail = t19_tool_script(
      tok, "\n<function=get_weather>\n<parameter=location>\nParis", /*close_the_call=*/false);
  runaway_then_malformed_tool.insert(runaway_then_malformed_tool.end(),
                                     tool_tail.begin(), tool_tail.end());
  engine->set_scripted_tokens(runaway_then_malformed_tool);
  const std::string oai_tool_body = R"({
    "model": "Qwen4-35B-A3B",
    "max_tokens": 96,
    "stream": false,
    "messages": [{"role": "user", "content": "Weather in Paris?"}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "Weather for a city",
        "parameters": {
          "type": "object",
          "properties": {"location": {"type": "string"}},
          "required": ["location"]
        }
      }
    }],
    "tool_choice": "auto"
  })";
  auto r_tool = http_request(port, "POST", "/v1/chat/completions", oai_tool_body);
  ASSERT_EQ(r_tool.status_code, 200);
  auto j_tool = JsonValue::parse(r_tool.body);
  ASSERT_TRUE(j_tool.ok());
  const auto& ch_tool = j_tool.value().find("choices")->as_array()[0];
  ASSERT_EQ(ch_tool.find("finish_reason")->as_string(), std::string("tool_calls"));
  const auto* tcs = ch_tool.find("message")->find("tool_calls");
  ASSERT_TRUE(tcs != nullptr && tcs->is_array() && tcs->as_array().size() == 1);
  ASSERT_EQ(tcs->as_array()[0].find("function")->find("name")->as_string(),
            std::string("get_weather"));

  // Case 3: `ARCJET_THINKING_BUDGET_MODE=strict` restores legacy total-token counting (empty content).
  setenv("ARCJET_THINKING_BUDGET_MODE", "strict", 1);
  engine->set_scripted_tokens(natural_close_script);
  auto r_strict = http_request(port, "POST", "/v1/chat/completions", oai_body);
  ASSERT_EQ(r_strict.status_code, 200);
  auto j_strict = JsonValue::parse(r_strict.body);
  ASSERT_TRUE(j_strict.ok());
  const auto& ch_strict = j_strict.value().find("choices")->as_array()[0];
  ASSERT_EQ(ch_strict.find("finish_reason")->as_string(), std::string("length"));
  ASSERT_EQ(ch_strict.find("message")->find("content")->as_string(), std::string(""));
  ASSERT_EQ(ch_strict.find("message")->find("reasoning_content")->as_string(), std::string(32u, 'r'));
  ASSERT_EQ(j_strict.value().find("usage")->find("completion_tokens")->as_int(), int64_t{32});
  unsetenv("ARCJET_THINKING_BUDGET_MODE");

  srv.stop();
}

ARCJET_TEST(t40_tight_ctx_room_carves_visible_floor_and_zero_reasoning_budget_and_openai_billing_strip) {
  unsetenv("ARCJET_THINKING_BUDGET_MODE");
  unsetenv("ARCJET_STRIP_CC_BILLING_HEADER");

  auto tok = make_test_tokenizer();

  // 1. Tight `ctx_room` (`requested_max_tokens >= ctx_room` -> `extra_ctx_room == 0`):
  //    Server with `context_len = 128` (~36 prompt tokens -> `ctx_room ~ 92`, `max_tokens = 256`).
  //    Runaway `<think>` still force-closes `</think>\n` by carving a visible-answer floor inside
  //    `reserve_budget`, producing non-empty visible content!
  {
    auto engine = std::make_shared<MockInferenceEngine>();
    ServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.context_len = 128;
    cfg.split_thinking = true;
    cfg.warmup_tokens = 0;

    HttpServer srv(cfg, tok, engine);
    ASSERT_TRUE(srv.start().ok());
    const uint16_t port = srv.bound_port();

    // Prompt will have ~30 tokens -> ctx_room ~ 98 -> visible_floor ~ 49 -> force_close_budget ~ 49.
    // Script 49 't' tokens followed by "TightOK!" + im_end (plus extra 'Z's so even slightly larger
    // force_close_budget still lands inside visible tokens before im_end).
    std::vector<uint32_t> tight_runaway;
    for (int i = 0; i < 46; ++i) tight_runaway.push_back(static_cast<uint32_t>('t'));
    for (unsigned char c : std::string("TightOK!TightOK!TightOK!")) tight_runaway.push_back(c);
    tight_runaway.push_back(Qwen4Config::im_end_token_id);

    engine->set_scripted_tokens(tight_runaway);
    const std::string tight_oai = R"({
      "model": "Qwen4-35B-A3B",
      "max_tokens": 256,
      "stream": false,
      "messages": [{"role": "user", "content": "Short prompt"}]
    })";
    auto r1 = http_request(port, "POST", "/v1/chat/completions", tight_oai);
    ASSERT_EQ(r1.status_code, 200);
    auto j1 = JsonValue::parse(r1.body);
    ASSERT_TRUE(j1.ok());
    const auto& ch0 = j1.value().find("choices")->as_array()[0];
    const std::string c1 = ch0.find("message")->find("content")->as_string();
    ASSERT_TRUE(!c1.empty());
    ASSERT_TRUE(c1.find("TightOK!") != std::string::npos);

    engine->set_scripted_tokens(tight_runaway);
    const std::string tight_ant = R"({
      "model": "Qwen4-35B-A3B",
      "max_tokens": 256,
      "stream": false,
      "messages": [{"role": "user", "content": "Short prompt"}]
    })";
    auto r2 = http_request(port, "POST", "/v1/messages", tight_ant);
    ASSERT_EQ(r2.status_code, 200);
    auto j2 = JsonValue::parse(r2.body);
    ASSERT_TRUE(j2.ok());
    const auto& blocks = j2.value().find("content")->as_array();
    ASSERT_EQ(blocks.size(), size_t{2});
    ASSERT_EQ(blocks[1].find("type")->as_string(), std::string("text"));
    ASSERT_TRUE(blocks[1].find("text")->as_string().find("TightOK!") != std::string::npos);

    srv.stop();
  }

  // 2. Explicit `reasoning_budget: 0` (OpenAI) and `thinking.budget_tokens: 0` (Anthropic) disable
  //    `<think>`, AND standalone `x-anthropic-billing-header` system messages on `/v1/chat/completions`
  //    are dropped cleanly (matching `/v1/messages`, zero empty `<|im_start|>system\n<|im_end|>` block).
  {
    auto engine = std::make_shared<MockInferenceEngine>();
    ServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.context_len = 4096;
    cfg.split_thinking = true;
    cfg.warmup_tokens = 0;

    HttpServer srv(cfg, tok, engine);
    ASSERT_TRUE(srv.start().ok());
    const uint16_t port = srv.bound_port();

    std::vector<uint32_t> direct_script;
    for (unsigned char c : std::string("Direct answer")) direct_script.push_back(c);
    direct_script.push_back(Qwen4Config::im_end_token_id);

    engine->set_scripted_tokens(direct_script);
    const std::string oai_rb0 = R"({
      "model": "Qwen4-35B-A3B",
      "max_tokens": 32,
      "reasoning_budget": 0,
      "stream": false,
      "messages": [{"role": "user", "content": "No thinking please"}]
    })";
    auto r_rb0 = http_request(port, "POST", "/v1/chat/completions", oai_rb0);
    ASSERT_EQ(r_rb0.status_code, 200);
    auto j_rb0 = JsonValue::parse(r_rb0.body);
    ASSERT_TRUE(j_rb0.ok());
    const auto* msg_rb0 = j_rb0.value().find("choices")->as_array()[0].find("message");
    ASSERT_TRUE(msg_rb0->find("reasoning_content") == nullptr);
    ASSERT_EQ(msg_rb0->find("content")->as_string(), std::string("Direct answer"));

    engine->set_scripted_tokens(direct_script);
    const std::string ant_bt0 = R"({
      "model": "Qwen4-35B-A3B",
      "max_tokens": 32,
      "thinking": {"type": "enabled", "budget_tokens": 0},
      "stream": false,
      "messages": [{"role": "user", "content": "No thinking please"}]
    })";
    auto r_bt0 = http_request(port, "POST", "/v1/messages", ant_bt0);
    ASSERT_EQ(r_bt0.status_code, 200);
    auto j_bt0 = JsonValue::parse(r_bt0.body);
    ASSERT_TRUE(j_bt0.ok());
    const auto& bt0_blocks = j_bt0.value().find("content")->as_array();
    ASSERT_EQ(bt0_blocks.size(), size_t{1});
    ASSERT_EQ(bt0_blocks[0].find("type")->as_string(), std::string("text"));
    ASSERT_EQ(bt0_blocks[0].find("text")->as_string(), std::string("Direct answer"));

    // Standalone billing-header `system` message on `/v1/chat/completions`:
    engine->set_scripted_tokens(direct_script);
    const std::string oai_with_hdr = R"({
      "model": "Qwen4-35B-A3B",
      "max_tokens": 32,
      "reasoning_effort": "off",
      "stream": false,
      "messages": [
        {"role": "system", "content": "x-anthropic-billing-header: cc_version=2.1.341.77a; cc_entrypoint=cli;"},
        {"role": "system", "content": "Core system rules."},
        {"role": "user", "content": "Hello"}
      ]
    })";
    auto r_hdr = http_request(port, "POST", "/v1/chat/completions", oai_with_hdr);
    ASSERT_EQ(r_hdr.status_code, 200);
    const auto toks_with_hdr = engine->last_prompt_tokens();

    engine->set_scripted_tokens(direct_script);
    const std::string oai_clean = R"({
      "model": "Qwen4-35B-A3B",
      "max_tokens": 32,
      "reasoning_effort": "off",
      "stream": false,
      "messages": [
        {"role": "system", "content": "Core system rules."},
        {"role": "user", "content": "Hello"}
      ]
    })";
    auto r_cln = http_request(port, "POST", "/v1/chat/completions", oai_clean);
    ASSERT_EQ(r_cln.status_code, 200);
    const auto toks_clean = engine->last_prompt_tokens();
    ASSERT_EQ(toks_with_hdr.size(), toks_clean.size());
    ASSERT_TRUE(toks_with_hdr == toks_clean);

    srv.stop();
  }
}

ARCJET_TEST(t50_count_tokens_handoff_cache_control_24_hints_and_cache_creation_tokens) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<PrefixCacheSimEngine>();
  engine->set_reply("ok");

  ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  HttpServer srv(cfg, tok, engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();

  // Build Anthropic request with 12 explicit cache_control breakpoints (raises cap 7 -> 24)
  std::string msgs = "[";
  for (int i = 0; i < 12; ++i) {
    if (i > 0) msgs += ",";
    const std::string role = (i % 2 == 0) ? "user" : "assistant";
    msgs += R"({"role":")" + role + R"(","content":[{"type":"text","text":"Block )" +
            std::to_string(i) + R"( content","cache_control":{"type":"ephemeral"}}]})";
  }
  msgs += "]";
  const std::string req_body =
      R"({"model":"Qwen4-35B-A3B","max_tokens":16,"thinking":{"type":"disabled"},)"
      R"("system":[{"type":"text","text":"Sys","cache_control":{"type":"ephemeral"}}],)"
      R"("messages":)" + msgs + "}";

  // 1. Call /v1/messages/count_tokens first, then /v1/messages immediately after
  auto rc = http_request(port, "POST", "/v1/messages/count_tokens", req_body);
  ASSERT_EQ(rc.status_code, 200);
  ASSERT_TRUE(srv.handoff_cache_hits() == uint64_t(0));

  tok.clear_prefix_cache();
  auto rm = http_request(port, "POST", "/v1/messages", req_body);
  ASSERT_EQ(rm.status_code, 200);
  ASSERT_TRUE(srv.handoff_cache_hits() >= uint64_t(1));

  // 2. Real cache_creation_input_tokens reported (> 0) AND never double-counted against input_tokens
  auto jm = JsonValue::parse(rm.body);
  ASSERT_TRUE(jm.ok());
  const auto* u_m = jm.value().find("usage");
  const int64_t in_tok = u_m->find("input_tokens")->as_int();
  const int64_t cc_tok = u_m->find("cache_creation_input_tokens")->as_int();
  const int64_t cr_tok = u_m->find("cache_read_input_tokens")->as_int();
  ASSERT_TRUE(cc_tok > 0);
  ASSERT_EQ(static_cast<size_t>(in_tok + cc_tok + cr_tok), engine->recorded_prompts().back().size());

  // 3. Explicit cache_control breakpoints raised checkpoint_hints above old cap of 7 (up to 24)
  const auto& hints = engine->recorded_hints().back();
  ASSERT_TRUE(hints.size() >= size_t(10) && hints.size() <= size_t(24));

  // 4. Multi-block system cache_control records exact intermediate breakpoint before system <|im_end|>
  const std::string multiblock_req =
      R"({"model":"Qwen4-35B-A3B","max_tokens":16,"thinking":{"type":"disabled"},)"
      R"("system":[{"type":"text","text":"Static prefix A with multiple words ","cache_control":{"type":"ephemeral"}},)"
      R"({"type":"text","text":"Dynamic trailing part B"}],)"
      R"("messages":[{"role":"user","content":"Hello"}]})";
  auto r_mb = http_request(port, "POST", "/v1/messages", multiblock_req);
  ASSERT_EQ(r_mb.status_code, 200);
  const auto& mb_hints = engine->recorded_hints().back();
  ASSERT_TRUE(mb_hints.size() >= size_t(2));  // intermediate block0 boundary + system end boundary
  ASSERT_TRUE(mb_hints[0] < mb_hints[1]);

  srv.stop();
}

ARCJET_TEST(t50_incremental_input_json_delta_and_budget_effort_min_p_and_json_schema) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<MockInferenceEngine>();

  // Script: visible text "Ready." -> real Qwen4 <tool_call> tag token -> Edit params -> </tool_call>
  std::vector<uint32_t> tool_script;
  for (unsigned char c : std::string("Ready.")) tool_script.push_back(c);
  tool_script.push_back(248058u);  // <tool_call>
  for (unsigned char c : std::string(
           "\n<function=Edit>\n"
           "<parameter=file_path>\nsrc/a.cpp\n</parameter>\n"
           "<parameter=new_string>\nline1\n\"line2\"\n</parameter>\n"
           "</function>\n")) {
    tool_script.push_back(c);
  }
  tool_script.push_back(248059u);  // </tool_call>
  tool_script.push_back(Qwen4Config::im_end_token_id);

  ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  HttpServer srv(cfg, tok, engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();

  // 1. Anthropic incremental SSE input_json_delta
  engine->set_scripted_tokens(tool_script);
  const std::string ant_req = R"({
    "model": "Qwen4-35B-A3B",
    "max_tokens": 256,
    "thinking": {"type": "disabled"},
    "tools": [{"name":"Edit","description":"Edit file","input_schema":{"type":"object","properties":{"file_path":{"type":"string"},"new_string":{"type":"string"}}}}],
    "messages": [{"role": "user", "content": "Edit src/a.cpp"}],
    "stream": true
  })";
  auto r_sse = http_request(port, "POST", "/v1/messages", ant_req);
  ASSERT_EQ(r_sse.status_code, 200);
  size_t input_json_deltas = 0;
  std::string assembled_json;
  size_t pos = 0;
  while (pos < r_sse.body.size()) {
    auto next = r_sse.body.find("\n\n", pos);
    if (next == std::string::npos) break;
    std::string block = r_sse.body.substr(pos, next - pos);
    auto dpos = block.find("data: ");
    if (dpos != std::string::npos) {
      auto ej = JsonValue::parse(block.substr(dpos + 6));
      ASSERT_TRUE(ej.ok());
      if (ej.value().find("type")->as_string() == "content_block_delta") {
        const auto* d = ej.value().find("delta");
        if (d->find("type")->as_string() == "input_json_delta") {
          ++input_json_deltas;
          const std::string pj = d->find("partial_json")->as_string();
          ASSERT_TRUE(pj.find("</parameter") == std::string::npos);
          ASSERT_TRUE(pj.find("</function") == std::string::npos);
          assembled_json += pj;
        }
      }
    }
    pos = next + 2;
  }
  ASSERT_TRUE(input_json_deltas >= size_t(3));
  auto pj_obj = JsonValue::parse(assembled_json);
  ASSERT_TRUE(pj_obj.ok());
  ASSERT_EQ(pj_obj.value().find("file_path")->as_string(), std::string("src/a.cpp"));
  ASSERT_EQ(pj_obj.value().find("new_string")->as_string(), std::string("line1\n\"line2\""));

  // 2. thinking.budget_tokens + output_config.effort + min_p wired to ForceCloseThinkConstraint / GenerationRequest
  std::vector<uint32_t> long_think_script;
  for (int i = 0; i < 40; ++i) {
    for (unsigned char c : std::string("step ")) long_think_script.push_back(c);
  }
  for (unsigned char c : std::string("Visible answer!")) long_think_script.push_back(c);
  long_think_script.push_back(Qwen4Config::im_end_token_id);
  engine->set_scripted_tokens(long_think_script);

  const std::string budget_req = R"({
    "model": "Qwen4-35B-A3B",
    "max_tokens": 256,
    "min_p": 0.25,
    "thinking": {"type": "enabled", "budget_tokens": 12},
    "output_config": {"effort": "medium"},
    "stream": false,
    "messages": [{"role": "user", "content": "Think briefly and answer."}]
  })";
  auto r_bgt = http_request(port, "POST", "/v1/messages", budget_req);
  ASSERT_EQ(r_bgt.status_code, 200);
  auto j_bgt = JsonValue::parse(r_bgt.body);
  ASSERT_TRUE(j_bgt.ok());
  bool has_visible_text = false;
  for (const auto& blk : j_bgt.value().find("content")->as_array()) {
    if (blk.find("type")->as_string() == "text" && !blk.find("text")->as_string().empty()) {
      has_visible_text = true;
    }
  }
  ASSERT_TRUE(has_visible_text);  // ForceCloseThinkConstraint closed <think> so visible text succeeded!
  ASSERT_NEAR(engine->last_min_p(), 0.25f, 1e-5f);

  // 2b. Explicit output_config.effort="low" (WITHOUT budget_tokens!) arms ForceCloseThinkConstraint even in VisibleFloor mode
  {
    std::vector<uint32_t> long_raw;
    for (int i = 0; i < 650; ++i) {
      for (unsigned char c : std::string("t")) long_raw.push_back(c);
    }
    for (unsigned char c : std::string("Low effort visible answer")) long_raw.push_back(c);
    long_raw.push_back(Qwen4Config::im_end_token_id);
    engine->set_scripted_tokens(long_raw);

    const std::string low_effort_req = R"({
      "model": "Qwen4-35B-A3B",
      "max_tokens": 256,
      "output_config": {"effort": "low"},
      "stream": false,
      "messages": [{"role": "user", "content": "Respond concisely."}]
    })";
    auto r_le = http_request(port, "POST", "/v1/messages", low_effort_req);
    ASSERT_EQ(r_le.status_code, 200);
    auto j_le = JsonValue::parse(r_le.body);
    ASSERT_TRUE(j_le.ok());
    bool got_visible = false;
    for (const auto& blk : j_le.value().find("content")->as_array()) {
      if (blk.find("type")->as_string() == "text" &&
          blk.find("text")->as_string().find("Low effort visible answer") != std::string::npos) {
        got_visible = true;
      }
    }
    ASSERT_TRUE(got_visible);
  }

  // 3. OpenAI response_format: json_schema enforces valid schema JSON
  std::vector<uint32_t> schema_script;
  for (unsigned char c : std::string("{\"answer\":42}")) schema_script.push_back(c);
  schema_script.push_back(Qwen4Config::im_end_token_id);
  engine->set_scripted_tokens(schema_script);
  const std::string oai_schema_req = R"({
    "model": "Qwen4-35B-A3B",
    "reasoning_effort": "off",
    "min_p": 0.15,
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "reply",
        "schema": {"type": "object", "properties": {"answer": {"type": "integer"}}, "required": ["answer"]}
      }
    },
    "messages": [{"role": "user", "content": "Return JSON"}],
    "stream": false
  })";
  auto r_sch = http_request(port, "POST", "/v1/chat/completions", oai_schema_req);
  ASSERT_EQ(r_sch.status_code, 200);
  ASSERT_NEAR(engine->last_min_p(), 0.15f, 1e-5f);
  auto j_sch = JsonValue::parse(r_sch.body);
  ASSERT_TRUE(j_sch.ok());
  ASSERT_EQ(j_sch.value().find("choices")->as_array()[0].find("message")->find("content")->as_string(),
            std::string("{\"answer\":42}"));

  // 4. POST /admin/index-workspace enforces ARCJET_WORKSPACE_ROOT, NAS/symlink guards, & uncached encode
  const auto ws_dir = std::filesystem::temp_directory_path() /
                      ("arcjet_t50_ws_test_" + std::to_string(::getpid()));
  const auto outside_dir = std::filesystem::temp_directory_path() /
                           ("arcjet_t50_outside_test_" + std::to_string(::getpid()));
  std::error_code ec;
  std::filesystem::remove_all(ws_dir, ec);
  std::filesystem::remove_all(outside_dir, ec);
  std::filesystem::create_directories(ws_dir, ec);
  std::filesystem::create_directories(outside_dir, ec);
  ASSERT_TRUE(!ec);
  {
    std::ofstream f(ws_dir / "sample.cpp");
    f << "int answer() { return 42; }\n";
  }
  {
    std::ofstream f(outside_dir / "secret.txt");
    f << "secret outside file\n";
  }
  std::filesystem::create_directory_symlink(outside_dir, ws_dir / "escape_link", ec);

  setenv("ARCJET_WORKSPACE_ROOT", ws_dir.string().c_str(), 1);
  tok.clear_prefix_cache();
  const size_t pc_before = tok.prefix_cache_stats().entries;
  const std::string ws_req =
      std::string(R"({"path":")") + ws_dir.string() + R"(","max_files":4})";
  auto r_ws = http_request(port, "POST", "/admin/index-workspace", ws_req);
  ASSERT_EQ(r_ws.status_code, 200);
  ASSERT_EQ(tok.prefix_cache_stats().entries, pc_before);  // encode_uncached did not pollute prefix_cache_
  auto j_ws = JsonValue::parse(r_ws.body);
  ASSERT_TRUE(j_ws.ok());
  ASSERT_EQ(j_ws.value().find("indexed_files")->as_int(), int64_t(1));  // symlinked escape_link skipped

  auto r_ws_vol = http_request(port, "POST", "/admin/index-workspace",
                               R"({"path":"/mnt/outside/models"})");
  ASSERT_TRUE(r_ws_vol.status_code == 400 || r_ws_vol.status_code == 403);

  auto r_ws_etc = http_request(port, "POST", "/admin/index-workspace",
                               R"({"path":"/etc"})");
  ASSERT_EQ(r_ws_etc.status_code, 403);

  auto r_ws_out = http_request(port, "POST", "/admin/index-workspace",
                               std::string(R"({"path":")") + outside_dir.string() + R"("})");
  ASSERT_EQ(r_ws_out.status_code, 403);

  auto r_ws_link = http_request(port, "POST", "/admin/index-workspace",
                                std::string(R"({"path":")") + (ws_dir / "escape_link").string() + R"("})");
  ASSERT_EQ(r_ws_link.status_code, 403);

  auto r_ws_bad = http_request(port, "POST", "/admin/index-workspace",
                               std::string(R"({"path":")") + (ws_dir / "does_not_exist").string() + R"("})");
  ASSERT_EQ(r_ws_bad.status_code, 400);

  unsetenv("ARCJET_WORKSPACE_ROOT");
  std::filesystem::remove_all(ws_dir, ec);
  std::filesystem::remove_all(outside_dir, ec);

  srv.stop();
}

namespace {

class V14TelemetryMockEngine final : public MockInferenceEngine {
 public:
  arcjet::EngineStats stats() const override {
    auto s = MockInferenceEngine::stats();
    s.ssd.enabled = true;
    s.ssd.obsolete_purged = 7ULL;
    return s;
  }

  arcjet::V14RuntimeTelemetry v14_telemetry() const override {
    arcjet::V14RuntimeTelemetry t;
    t.kv_quant_mode = "q8_g32";
    t.kv_binding = "paged_mutable";
    t.hi4_lo4_lm_head = true;
    t.hadamard_w4 = true;
    t.qk_smooth_fold = true;
    t.io_uring_weights = true;
    t.dual_pivot_sampling = true;
    t.cb_events = true;
    return t;
  }
};

}  // namespace

ARCJET_TEST(http_server_v14_health_telemetry_and_obsolete_purged) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<V14TelemetryMockEngine>();
  ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.model_id = "Qwen4-35B-A3B";
  cfg.kv_cache_dir = "/data/arcjet/kvcache";

  HttpServer srv(cfg, tok, engine);
  ASSERT_TRUE(srv.start().ok());
  uint16_t port = srv.bound_port();
  ASSERT_TRUE(port > 0);

  auto health = http_request(port, "GET", "/health");
  ASSERT_EQ(health.status_code, 200);
  auto hjson = JsonValue::parse(health.body);
  ASSERT_TRUE(hjson.ok());

  const auto* ssd_obj = hjson.value().find("ssd_prefix_cache");
  ASSERT_TRUE(ssd_obj != nullptr);
  ASSERT_EQ(ssd_obj->find("enabled")->as_bool(), true);
  ASSERT_EQ(ssd_obj->find("obsolete_purged")->as_int(), int64_t(7));

  const auto* v14_obj = hjson.value().find("v14");
  ASSERT_TRUE(v14_obj != nullptr);
  ASSERT_EQ(v14_obj->find("kv_quant_mode")->as_string(), std::string("q8_g32"));
  ASSERT_EQ(v14_obj->find("kv_binding")->as_string(), std::string("paged_mutable"));
  ASSERT_EQ(v14_obj->find("hi4_lo4_lm_head")->as_bool(), true);
  ASSERT_EQ(v14_obj->find("hadamard_w4")->as_bool(), true);
  ASSERT_EQ(v14_obj->find("qk_smooth_fold")->as_bool(), true);
  ASSERT_EQ(v14_obj->find("io_uring_weights")->as_bool(), true);
  ASSERT_EQ(v14_obj->find("dual_pivot_sampling")->as_bool(), true);
  ASSERT_EQ(v14_obj->find("cb_events")->as_bool(), true);

  srv.stop();
}

ARCJET_TEST(v19_t01_416_http_forced_think_close_rejects_second_think_reopen) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<MockInferenceEngine>();

  ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.warmup_tokens = 0;
  HttpServer srv(cfg, tok, engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();

  // Build exact #416 repro script:
  // 10 't' tokens hit budget_tokens=10 -> ForceCloseThinkConstraint emits </think>,
  // then model attempts 2nd <think> (248068), followed by visible text + Edit tool call.
  std::vector<uint32_t> script_with_tool;
  for (int i = 0; i < 10; ++i) script_with_tool.push_back(static_cast<uint32_t>('t'));
  script_with_tool.push_back(248068u);  // 2nd <think> attempt — MUST be refused!
  for (unsigned char c : std::string("Applying patch.")) script_with_tool.push_back(c);
  script_with_tool.push_back(248058u);  // <tool_call>
  for (unsigned char c : std::string(
           "\n<function=Edit>\n<parameter=file_path>\nsrc/free_coalesce.h\n</parameter>\n</function>\n")) {
    script_with_tool.push_back(c);
  }
  script_with_tool.push_back(248059u);  // </tool_call>
  script_with_tool.push_back(Qwen4Config::im_end_token_id);

  // 1. Anthropic /v1/messages (exact protocol of #416)
  engine->set_scripted_tokens(script_with_tool);
  const std::string ant_req = R"({
    "model": "Qwen4-35B-A3B",
    "max_tokens": 256,
    "thinking": {"type": "enabled", "budget_tokens": 10},
    "tools": [{"name": "Edit", "input_schema": {"type": "object", "properties": {"file_path": {"type": "string"}}, "required": ["file_path"]}}],
    "messages": [{"role": "user", "content": "Fix can_coalesce"}],
    "stream": false
  })";
  auto r_ant = http_request(port, "POST", "/v1/messages", ant_req);
  ASSERT_EQ(r_ant.status_code, 200);
  auto j_ant = JsonValue::parse(r_ant.body);
  ASSERT_TRUE(j_ant.ok());
  ASSERT_EQ(j_ant.value().find("stop_reason")->as_string(), std::string("tool_use"));
  bool saw_visible_text = false;
  bool saw_edit_call = false;
  for (const auto& blk : j_ant.value().find("content")->as_array()) {
    const std::string btype = blk.find("type")->as_string();
    if (btype == "text") {
      const std::string txt = blk.find("text")->as_string();
      ASSERT_TRUE(txt.find("<think>") == std::string::npos);
      if (txt.find("Applying patch.") != std::string::npos) saw_visible_text = true;
    } else if (btype == "tool_use") {
      ASSERT_EQ(blk.find("name")->as_string(), std::string("Edit"));
      ASSERT_EQ(blk.find("input")->find("file_path")->as_string(),
                std::string("src/free_coalesce.h"));
      saw_edit_call = true;
    }
  }
  ASSERT_TRUE(saw_visible_text);
  ASSERT_TRUE(saw_edit_call);

  // 2. OpenAI /v1/chat/completions without tools (`token_tags == false`): 2nd <think> still banned!
  std::vector<uint32_t> script_no_tools;
  for (int i = 0; i < 10; ++i) script_no_tools.push_back(static_cast<uint32_t>('t'));
  script_no_tools.push_back(248068u);  // 2nd <think> attempt — MUST be refused!
  for (unsigned char c : std::string("Clean final answer.")) script_no_tools.push_back(c);
  script_no_tools.push_back(Qwen4Config::im_end_token_id);

  engine->set_scripted_tokens(script_no_tools);
  const std::string oai_req = R"({
    "model": "Qwen4-35B-A3B",
    "max_tokens": 256,
    "reasoning_budget": 10,
    "messages": [{"role": "user", "content": "Answer concisely"}],
    "stream": false
  })";
  auto r_oai = http_request(port, "POST", "/v1/chat/completions", oai_req);
  ASSERT_EQ(r_oai.status_code, 200);
  auto j_oai = JsonValue::parse(r_oai.body);
  ASSERT_TRUE(j_oai.ok());
  const auto* msg_oai = j_oai.value().find("choices")->as_array()[0].find("message");
  const std::string oai_content = msg_oai->find("content")->as_string();
  ASSERT_TRUE(oai_content.find("<think>") == std::string::npos);
  ASSERT_TRUE(oai_content.find("Clean final answer.") != std::string::npos);

  // 3. Live #416 BPE text-spelled "<" + "think" + ">" after forced close on Anthropic SSE (stream=true)
  //    AND OpenAI without tools: '>' completing "<think>" is refused & redrawn so no 2nd <think> opens!
  std::vector<uint32_t> bpe_reopen_script;
  for (int i = 0; i < 10; ++i) bpe_reopen_script.push_back(static_cast<uint32_t>('t'));
  for (unsigned char c : std::string("<think>")) bpe_reopen_script.push_back(c);
  for (unsigned char c : std::string("Clean streamed answer.")) bpe_reopen_script.push_back(c);
  bpe_reopen_script.push_back(Qwen4Config::im_end_token_id);

  engine->set_scripted_tokens(bpe_reopen_script);
  const std::string ant_sse_req = R"({
    "model": "Qwen4-35B-A3B",
    "max_tokens": 256,
    "thinking": {"type": "enabled", "budget_tokens": 10},
    "messages": [{"role": "user", "content": "Answer concisely"}],
    "stream": true
  })";
  auto r_ant_sse = http_request(port, "POST", "/v1/messages", ant_sse_req);
  ASSERT_EQ(r_ant_sse.status_code, 200);
  std::string sse_text;
  size_t thinking_starts = 0;
  {
    size_t pos = 0;
    while (pos < r_ant_sse.body.size()) {
      auto next = r_ant_sse.body.find("\n\n", pos);
      if (next == std::string::npos) break;
      std::string blk = r_ant_sse.body.substr(pos, next - pos);
      auto dpos = blk.find("data: ");
      if (dpos != std::string::npos) {
        auto ej = JsonValue::parse(blk.substr(dpos + 6));
        ASSERT_TRUE(ej.ok());
        const std::string et = ej.value().find("type")->as_string();
        if (et == "content_block_start") {
          if (ej.value().find("content_block")->find("type")->as_string() == "thinking") {
            ++thinking_starts;
          }
        } else if (et == "content_block_delta") {
          const auto* d = ej.value().find("delta");
          if (d->find("type")->as_string() == "text_delta") {
            sse_text += d->find("text")->as_string();
          }
        }
      }
      pos = next + 2;
    }
  }
  ASSERT_EQ(thinking_starts, size_t{1});
  ASSERT_TRUE(sse_text.find("<think>") == std::string::npos);
  ASSERT_TRUE(sse_text.find("Clean streamed answer.") != std::string::npos);
  ASSERT_TRUE(engine->stats().grammar_redraws >= 1u);

  srv.stop();
}

ARCJET_TEST(v19_t01_211_im_start_inside_think_does_not_stop_and_stops_outside_think) {
  auto tok = make_test_tokenizer();
  tok.set_stop_tokens({Qwen4Config::im_end_token_id, Qwen4Config::eos_token_id,
                       Qwen4Config::im_start_token_id});
  auto engine = std::make_shared<MockInferenceEngine>();

  ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.warmup_tokens = 0;
  HttpServer srv(cfg, tok, engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();

  // Exact #211 pattern: quoting `<|im_start|>tool\n` inside <think>, closing </think>,
  // emitting visible text, and stopping when <|im_start|> appears OUTSIDE <think>.
  std::vector<uint32_t> script;
  for (unsigned char c : std::string("framing of `")) script.push_back(c);
  script.push_back(Qwen4Config::im_start_token_id);
  for (unsigned char c : std::string("tool\\n` ok")) script.push_back(c);
  script.push_back(248069u);  // </think>
  for (unsigned char c : std::string("Visible edit done")) script.push_back(c);
  script.push_back(Qwen4Config::im_start_token_id);  // outside <think> -> MUST stop here!
  for (unsigned char c : std::string("EXTRA_LEAK")) script.push_back(c);

  const std::string expected_reasoning = "framing of `<|im_start|>tool\\n` ok";
  const std::string expected_visible = "Visible edit done";

  // 1. OpenAI non-streaming
  engine->set_scripted_tokens(script);
  auto r_oai_ns = http_request(port, "POST", "/v1/chat/completions", R"({
    "model": "Qwen4-35B-A3B",
    "max_tokens": 128,
    "messages": [{"role": "user", "content": "Inspect test_chat_render.cpp"}],
    "stream": false
  })");
  ASSERT_EQ(r_oai_ns.status_code, 200);
  auto j_oai_ns = JsonValue::parse(r_oai_ns.body);
  ASSERT_TRUE(j_oai_ns.ok());
  const auto& c_oai = j_oai_ns.value().find("choices")->as_array()[0];
  ASSERT_EQ(c_oai.find("finish_reason")->as_string(), std::string("stop"));
  ASSERT_EQ(c_oai.find("message")->find("reasoning_content")->as_string(), expected_reasoning);
  ASSERT_EQ(c_oai.find("message")->find("content")->as_string(), expected_visible);

  // 2. OpenAI streaming SSE
  engine->set_scripted_tokens(script);
  auto r_oai_sse = http_request(port, "POST", "/v1/chat/completions", R"({
    "model": "Qwen4-35B-A3B",
    "max_tokens": 128,
    "messages": [{"role": "user", "content": "Inspect test_chat_render.cpp"}],
    "stream": true
  })");
  ASSERT_EQ(r_oai_sse.status_code, 200);
  std::string oai_sse_reason, oai_sse_content, oai_sse_finish;
  {
    size_t pos = 0;
    while (pos < r_oai_sse.body.size()) {
      auto next = r_oai_sse.body.find("\n\n", pos);
      if (next == std::string::npos) break;
      std::string line = r_oai_sse.body.substr(pos, next - pos);
      if (line.rfind("data: ", 0) == 0 && line != "data: [DONE]") {
        auto cj = JsonValue::parse(line.substr(6));
        ASSERT_TRUE(cj.ok());
        const auto& ch0 = cj.value().find("choices")->as_array()[0];
        if (const auto* d = ch0.find("delta")) {
          if (const auto* rc = d->find("reasoning_content"); rc && rc->is_string()) {
            oai_sse_reason += rc->as_string();
          }
          if (const auto* ct = d->find("content"); ct && ct->is_string()) {
            oai_sse_content += ct->as_string();
          }
        }
        if (const auto* fr = ch0.find("finish_reason"); fr && fr->is_string()) {
          oai_sse_finish = fr->as_string();
        }
      }
      pos = next + 2;
    }
  }
  ASSERT_EQ(oai_sse_finish, std::string("stop"));
  ASSERT_EQ(oai_sse_reason, expected_reasoning);
  ASSERT_EQ(oai_sse_content, expected_visible);

  // 3. Anthropic non-streaming
  engine->set_scripted_tokens(script);
  auto r_ant_ns = http_request(port, "POST", "/v1/messages", R"({
    "model": "Qwen4-35B-A3B",
    "max_tokens": 128,
    "messages": [{"role": "user", "content": "Inspect test_chat_render.cpp"}],
    "stream": false
  })");
  ASSERT_EQ(r_ant_ns.status_code, 200);
  auto j_ant_ns = JsonValue::parse(r_ant_ns.body);
  ASSERT_TRUE(j_ant_ns.ok());
  ASSERT_EQ(j_ant_ns.value().find("stop_reason")->as_string(), std::string("end_turn"));
  const auto& ant_blocks = j_ant_ns.value().find("content")->as_array();
  ASSERT_EQ(ant_blocks.size(), size_t{2});
  ASSERT_EQ(ant_blocks[0].find("type")->as_string(), std::string("thinking"));
  ASSERT_EQ(ant_blocks[0].find("thinking")->as_string(), expected_reasoning);
  ASSERT_EQ(ant_blocks[1].find("type")->as_string(), std::string("text"));
  ASSERT_EQ(ant_blocks[1].find("text")->as_string(), expected_visible);

  // 4. Anthropic streaming SSE
  engine->set_scripted_tokens(script);
  auto r_ant_sse = http_request(port, "POST", "/v1/messages", R"({
    "model": "Qwen4-35B-A3B",
    "max_tokens": 128,
    "messages": [{"role": "user", "content": "Inspect test_chat_render.cpp"}],
    "stream": true
  })");
  ASSERT_EQ(r_ant_sse.status_code, 200);
  std::string ant_sse_think, ant_sse_text, ant_sse_stop;
  {
    size_t pos = 0;
    while (pos < r_ant_sse.body.size()) {
      auto next = r_ant_sse.body.find("\n\n", pos);
      if (next == std::string::npos) break;
      std::string blk = r_ant_sse.body.substr(pos, next - pos);
      auto dpos = blk.find("data: ");
      if (dpos != std::string::npos) {
        auto ej = JsonValue::parse(blk.substr(dpos + 6));
        ASSERT_TRUE(ej.ok());
        const std::string et = ej.value().find("type")->as_string();
        if (et == "content_block_delta") {
          const auto* d = ej.value().find("delta");
          if (d->find("type")->as_string() == "thinking_delta") {
            ant_sse_think += d->find("thinking")->as_string();
          } else if (d->find("type")->as_string() == "text_delta") {
            ant_sse_text += d->find("text")->as_string();
          }
        } else if (et == "message_delta") {
          if (const auto* sr = ej.value().find("delta")->find("stop_reason");
              sr && sr->is_string()) {
            ant_sse_stop = sr->as_string();
          }
        }
      }
      pos = next + 2;
    }
  }
  ASSERT_EQ(ant_sse_stop, std::string("end_turn"));
  ASSERT_EQ(ant_sse_think, expected_reasoning);
  ASSERT_EQ(ant_sse_text, expected_visible);

  // 5. <|im_end|> and <|endoftext|> inside <think> still stop there. Since v2.0 T07 the reply then goes
  //    on once outside thinking (the mock replays its script for the second prefill).
  for (uint32_t eos_tok : {Qwen4Config::im_end_token_id, Qwen4Config::eos_token_id}) {
    std::vector<uint32_t> eos_in_think = {'a', 'b', eos_tok, 'c', 'd'};
    engine->set_scripted_tokens(eos_in_think);
    auto r_eos = http_request(port, "POST", "/v1/chat/completions", R"({
      "model": "Qwen4-35B-A3B",
      "max_tokens": 32,
      "messages": [{"role": "user", "content": "hi"}],
      "stream": false
    })");
    ASSERT_EQ(r_eos.status_code, 200);
    auto j_eos = JsonValue::parse(r_eos.body);
    ASSERT_TRUE(j_eos.ok());
    const auto& ch_eos = j_eos.value().find("choices")->as_array()[0];
    ASSERT_EQ(ch_eos.find("finish_reason")->as_string(), std::string("stop"));
    ASSERT_EQ(ch_eos.find("message")->find("reasoning_content")->as_string(), std::string("ab"));
    ASSERT_EQ(ch_eos.find("message")->find("content")->as_string(), std::string("ab"));
  }

  srv.stop();
}

ARCJET_TEST(v19_t01_280_http_anthropic_and_openai_hybrid_invoke_tool_calls) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<MockInferenceEngine>();

  ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.warmup_tokens = 0;
  HttpServer srv(cfg, tok, engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();

  // Exact #280 + #297 repro: <think>plan</think> + 2 normal <tool_call>s + 3rd bare
  // `\n<invoke name="Read">...</function>` WITHOUT opening <tool_call> and attempting premature
  // <|im_end|> right after </function> (ToolCallGuard forces </tool_call>, parser emits 3rd tool_use!).
  std::vector<uint32_t> script;
  for (unsigned char c : std::string("plan 3 reads")) script.push_back(c);
  script.push_back(248069u);  // </think>
  script.push_back(248058u);  // <tool_call> #1
  for (unsigned char c : std::string(
           "\n<function=Read>\n<parameter=file_path>\nsrc/seg2.h\n</parameter>\n"
           "<parameter=offset>\n37\n</parameter>\n</function>\n")) {
    script.push_back(c);
  }
  script.push_back(248059u);  // </tool_call>
  script.push_back(248058u);  // <tool_call> #2
  for (unsigned char c : std::string(
           "\n<function=Read>\n<parameter=file_path>\nsrc/seg4.h\n</parameter>\n"
           "<parameter=offset>\n73\n</parameter>\n</function>\n")) {
    script.push_back(c);
  }
  script.push_back(248059u);  // </tool_call>
  // 3rd call skips <tool_call> and emits bare <invoke name="Read">...</function> + premature <|im_end|>!
  for (unsigned char c : std::string(
           "\n<invoke name=\"Read\">\n<parameter=file_path>\nsrc/seg3.h\n</parameter>\n"
           "<parameter=offset>\n55\n</parameter>\n</function>\n")) {
    script.push_back(c);
  }
  script.push_back(Qwen4Config::im_end_token_id);  // refused by ToolCallGuard -> redrawn as </tool_call>!
  script.push_back(Qwen4Config::im_end_token_id);  // now allowed to end the turn!

  const std::string ant_tools = R"([{
    "name": "Read",
    "input_schema": {
      "type": "object",
      "properties": {
        "file_path": {"type": "string"},
        "offset": {"type": "integer"}
      },
      "required": ["file_path"]
    }
  }])";

  // 1. Anthropic non-streaming
  engine->set_scripted_tokens(script);
  auto r_ant = http_request(
      port, "POST", "/v1/messages",
      R"({"model":"Qwen4-35B-A3B","max_tokens":512,"stream":false,"tools":)" + ant_tools +
          R"(,"messages":[{"role":"user","content":"Inspect segments"}]})");
  ASSERT_EQ(r_ant.status_code, 200);
  auto j_ant = JsonValue::parse(r_ant.body);
  ASSERT_TRUE(j_ant.ok());
  ASSERT_EQ(j_ant.value().find("stop_reason")->as_string(), std::string("tool_use"));
  size_t tool_use_cnt = 0;
  for (const auto& blk : j_ant.value().find("content")->as_array()) {
    const std::string bt = blk.find("type")->as_string();
    if (bt == "text") {
      const std::string txt = blk.find("text")->as_string();
      ASSERT_TRUE(txt.find("<invoke") == std::string::npos);
      ASSERT_TRUE(txt.find("</function>") == std::string::npos);
      ASSERT_TRUE(txt.find("</tool_call>") == std::string::npos);
    } else if (bt == "tool_use") {
      ++tool_use_cnt;
      if (tool_use_cnt == 3u) {
        ASSERT_EQ(blk.find("name")->as_string(), std::string("Read"));
        ASSERT_EQ(blk.find("input")->find("file_path")->as_string(), std::string("src/seg3.h"));
        ASSERT_EQ(blk.find("input")->find("offset")->as_int(), int64_t{55});
      }
    }
  }
  ASSERT_EQ(tool_use_cnt, size_t{3});

  // 2. Anthropic streaming SSE
  engine->set_scripted_tokens(script);
  auto r_sse = http_request(
      port, "POST", "/v1/messages",
      R"({"model":"Qwen4-35B-A3B","max_tokens":512,"stream":true,"tools":)" + ant_tools +
          R"(,"messages":[{"role":"user","content":"Inspect segments"}]})");
  ASSERT_EQ(r_sse.status_code, 200);
  ASSERT_TRUE(r_sse.body.find("<invoke") == std::string::npos);
  ASSERT_TRUE(r_sse.body.find("</function>") == std::string::npos);
  ASSERT_TRUE(r_sse.body.find("src/seg3.h") != std::string::npos);
  ASSERT_TRUE(r_sse.body.find("\"stop_reason\":\"tool_use\"") != std::string::npos);

  // 3. OpenAI /v1/chat/completions non-streaming
  const std::string oai_tools = R"([{
    "type": "function",
    "function": {
      "name": "Read",
      "parameters": {
        "type": "object",
        "properties": {
          "file_path": {"type": "string"},
          "offset": {"type": "integer"}
        },
        "required": ["file_path"]
      }
    }
  }])";
  engine->set_scripted_tokens(script);
  auto r_oai = http_request(
      port, "POST", "/v1/chat/completions",
      R"({"model":"Qwen4-35B-A3B","max_tokens":512,"stream":false,"tools":)" + oai_tools +
          R"(,"messages":[{"role":"user","content":"Inspect segments"}]})");
  ASSERT_EQ(r_oai.status_code, 200);
  auto j_oai = JsonValue::parse(r_oai.body);
  ASSERT_TRUE(j_oai.ok());
  const auto& c0 = j_oai.value().find("choices")->as_array()[0];
  ASSERT_EQ(c0.find("finish_reason")->as_string(), std::string("tool_calls"));
  const auto* oai_msg = c0.find("message");
  ASSERT_TRUE(oai_msg != nullptr);
  if (const auto* mc = oai_msg->find("content"); mc && mc->is_string()) {
    ASSERT_TRUE(mc->as_string().find("<invoke") == std::string::npos);
    ASSERT_TRUE(mc->as_string().find("</function>") == std::string::npos);
  }
  const auto* tcs = oai_msg->find("tool_calls");
  ASSERT_TRUE(tcs != nullptr && tcs->is_array() && tcs->as_array().size() == 3u);
  ASSERT_EQ(tcs->as_array()[2].find("function")->find("name")->as_string(), std::string("Read"));
  auto args2 = JsonValue::parse(tcs->as_array()[2].find("function")->find("arguments")->as_string());
  ASSERT_TRUE(args2.ok());
  ASSERT_EQ(args2.value().find("file_path")->as_string(), std::string("src/seg3.h"));
  ASSERT_EQ(args2.value().find("offset")->as_int(), int64_t{55});

  // 4. OpenAI /v1/chat/completions streaming SSE (#280)
  engine->set_scripted_tokens(script);
  auto r_oai_sse = http_request(
      port, "POST", "/v1/chat/completions",
      R"({"model":"Qwen4-35B-A3B","max_tokens":512,"stream":true,"tools":)" + oai_tools +
          R"(,"messages":[{"role":"user","content":"Inspect segments"}]})");
  ASSERT_EQ(r_oai_sse.status_code, 200);
  std::string oai_sse_content, oai_sse_finish;
  size_t max_tc_idx = 0;
  bool saw_tc2 = false;
  {
    size_t pos = 0;
    while (pos < r_oai_sse.body.size()) {
      auto next = r_oai_sse.body.find("\n\n", pos);
      if (next == std::string::npos) break;
      std::string line = r_oai_sse.body.substr(pos, next - pos);
      if (line.rfind("data: ", 0) == 0 && line != "data: [DONE]") {
        auto cj = JsonValue::parse(line.substr(6));
        ASSERT_TRUE(cj.ok());
        const auto& ch = cj.value().find("choices")->as_array()[0];
        if (const auto* d = ch.find("delta")) {
          if (const auto* ct = d->find("content"); ct && ct->is_string()) {
            oai_sse_content += ct->as_string();
          }
          if (const auto* dtc = d->find("tool_calls"); dtc && dtc->is_array()) {
            for (const auto& item : dtc->as_array()) {
              const size_t idx = static_cast<size_t>(item.find("index")->as_int());
              if (idx >= max_tc_idx) max_tc_idx = idx;
              if (idx == 2u) saw_tc2 = true;
            }
          }
        }
        if (const auto* fr = ch.find("finish_reason"); fr && fr->is_string()) {
          oai_sse_finish = fr->as_string();
        }
      }
      pos = next + 2;
    }
  }
  ASSERT_EQ(oai_sse_finish, std::string("tool_calls"));
  ASSERT_TRUE(saw_tc2 && max_tc_idx == 2u);
  ASSERT_TRUE(oai_sse_content.find("<invoke") == std::string::npos);
  ASSERT_TRUE(oai_sse_content.find("</function>") == std::string::npos);
  ASSERT_TRUE(r_oai_sse.body.find("src/seg3.h") != std::string::npos);

  srv.stop();
}

ARCJET_TEST(v19_t01_448_http_tool_choice_required_and_anthropic_any_suppress_premature_eos) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<MockInferenceEngine>();

  ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.warmup_tokens = 0;
  HttpServer srv(cfg, tok, engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();

  // Exact #448..#499 repro: model emits <think>plan</think> + text summary + premature <|im_end|>
  // WITHOUT calling any tool!
  std::vector<uint32_t> premature_eos_script;
  for (unsigned char c : std::string("plan")) premature_eos_script.push_back(c);
  premature_eos_script.push_back(248069u);  // </think>
  for (unsigned char c : std::string("Summary without tool.")) premature_eos_script.push_back(c);
  premature_eos_script.push_back(Qwen4Config::im_end_token_id);

  const std::string oai_tools = R"([
    {"type":"function","function":{"name":"Read","parameters":{"type":"object","properties":{"file_path":{"type":"string"}},"required":["file_path"]}}},
    {"type":"function","function":{"name":"Grep","parameters":{"type":"object","properties":{"pattern":{"type":"string"}},"required":["pattern"]}}}
  ])";

  // 1. Baseline tool_choice="auto": premature <|im_end|> stops normally with 0 tool_calls.
  engine->set_scripted_tokens(premature_eos_script);
  auto r_auto = http_request(
      port, "POST", "/v1/chat/completions",
      R"({"model":"Qwen4-35B-A3B","max_tokens":256,"stream":false,"tool_choice":"auto","tools":)" +
          oai_tools + R"(,"messages":[{"role":"user","content":"Check status"}]})");
  ASSERT_EQ(r_auto.status_code, 200);
  auto j_auto = JsonValue::parse(r_auto.body);
  ASSERT_TRUE(j_auto.ok());
  ASSERT_EQ(j_auto.value().find("choices")->as_array()[0].find("finish_reason")->as_string(),
            std::string("stop"));
  ASSERT_TRUE(j_auto.value().find("choices")->as_array()[0].find("message")->find("tool_calls") ==
              nullptr);

  // 2. OpenAI tool_choice="required" (non-streaming & streaming): premature <|im_end|> is refused
  //    by ToolCallGuard, redrawn into a valid tool call, and finishes with finish_reason="tool_calls"!
  engine->set_scripted_tokens(premature_eos_script);
  auto r_req = http_request(
      port, "POST", "/v1/chat/completions",
      R"({"model":"Qwen4-35B-A3B","max_tokens":256,"stream":false,"tool_choice":"required","tools":)" +
          oai_tools + R"(,"messages":[{"role":"user","content":"Check status"}]})");
  ASSERT_EQ(r_req.status_code, 200);
  auto j_req = JsonValue::parse(r_req.body);
  ASSERT_TRUE(j_req.ok());
  const auto& ch_req = j_req.value().find("choices")->as_array()[0];
  ASSERT_EQ(ch_req.find("finish_reason")->as_string(), std::string("tool_calls"));
  ASSERT_EQ(ch_req.find("message")->find("reasoning_content")->as_string(), std::string("plan"));
  ASSERT_EQ(ch_req.find("message")->find("content")->as_string(),
            std::string("Summary without tool."));
  const auto* tcs_req = ch_req.find("message")->find("tool_calls");
  ASSERT_TRUE(tcs_req != nullptr && tcs_req->is_array() && !tcs_req->as_array().empty());
  ASSERT_TRUE(engine->stats().grammar_redraws >= 1u);

  engine->set_scripted_tokens(premature_eos_script);
  auto r_req_sse = http_request(
      port, "POST", "/v1/chat/completions",
      R"({"model":"Qwen4-35B-A3B","max_tokens":256,"stream":true,"tool_choice":"required","tools":)" +
          oai_tools + R"(,"messages":[{"role":"user","content":"Check status"}]})");
  ASSERT_EQ(r_req_sse.status_code, 200);
  ASSERT_TRUE(r_req_sse.body.find("\"finish_reason\":\"tool_calls\"") != std::string::npos);

  // 3. Anthropic /v1/messages with tool_choice={"type":"any"} and {"type":"tool","name":"Read"}:
  const std::string ant_tools = R"([
    {"name":"Grep","input_schema":{"type":"object","properties":{"pattern":{"type":"string"}},"required":["pattern"]}},
    {"name":"Read","input_schema":{"type":"object","properties":{"file_path":{"type":"string"}},"required":["file_path"]}}
  ])";
  engine->set_scripted_tokens(premature_eos_script);
  auto r_ant_any = http_request(
      port, "POST", "/v1/messages",
      R"({"model":"Qwen4-35B-A3B","max_tokens":256,"stream":false,"tool_choice":{"type":"any"},"tools":)" +
          ant_tools + R"(,"messages":[{"role":"user","content":"Check status"}]})");
  ASSERT_EQ(r_ant_any.status_code, 200);
  auto j_ant_any = JsonValue::parse(r_ant_any.body);
  ASSERT_TRUE(j_ant_any.ok());
  ASSERT_EQ(j_ant_any.value().find("stop_reason")->as_string(), std::string("tool_use"));

  engine->set_scripted_tokens(premature_eos_script);
  auto r_ant_spec = http_request(
      port, "POST", "/v1/messages",
      R"({"model":"Qwen4-35B-A3B","max_tokens":256,"stream":false,"tool_choice":{"type":"tool","name":"Read"},"tools":)" +
          ant_tools + R"(,"messages":[{"role":"user","content":"Check status"}]})");
  ASSERT_EQ(r_ant_spec.status_code, 200);
  auto j_ant_spec = JsonValue::parse(r_ant_spec.body);
  ASSERT_TRUE(j_ant_spec.ok());
  ASSERT_EQ(j_ant_spec.value().find("stop_reason")->as_string(), std::string("tool_use"));
  bool found_read = false;
  for (const auto& blk : j_ant_spec.value().find("content")->as_array()) {
    if (blk.find("type")->as_string() == "tool_use") {
      ASSERT_EQ(blk.find("name")->as_string(), std::string("Read"));
      found_read = true;
    }
  }
  ASSERT_TRUE(found_read);

  // 4. Anthropic SSE streaming (#448) for tool_choice={"type":"any"} and {"type":"tool","name":"Read"}:
  engine->set_scripted_tokens(premature_eos_script);
  auto r_ant_any_sse = http_request(
      port, "POST", "/v1/messages",
      R"({"model":"Qwen4-35B-A3B","max_tokens":256,"stream":true,"tool_choice":{"type":"any"},"tools":)" +
          ant_tools + R"(,"messages":[{"role":"user","content":"Check status"}]})");
  ASSERT_EQ(r_ant_any_sse.status_code, 200);
  ASSERT_TRUE(r_ant_any_sse.body.find("\"stop_reason\":\"tool_use\"") != std::string::npos);
  ASSERT_TRUE(r_ant_any_sse.body.find("\"type\":\"tool_use\"") != std::string::npos);

  engine->set_scripted_tokens(premature_eos_script);
  auto r_ant_spec_sse = http_request(
      port, "POST", "/v1/messages",
      R"({"model":"Qwen4-35B-A3B","max_tokens":256,"stream":true,"tool_choice":{"type":"tool","name":"Read"},"tools":)" +
          ant_tools + R"(,"messages":[{"role":"user","content":"Check status"}]})");
  ASSERT_EQ(r_ant_spec_sse.status_code, 200);
  ASSERT_TRUE(r_ant_spec_sse.body.find("\"stop_reason\":\"tool_use\"") != std::string::npos);
  ASSERT_TRUE(r_ant_spec_sse.body.find("\"name\":\"Read\"") != std::string::npos);

  srv.stop();
}

namespace {

struct ScopedEnvVar {
  std::string name;
  bool had_old = false;
  std::string old_val;

  explicit ScopedEnvVar(const char* key) : name(key) {
    if (const char* v = std::getenv(key)) {
      had_old = true;
      old_val = v;
    }
  }
  ~ScopedEnvVar() {
    if (had_old) {
      ::setenv(name.c_str(), old_val.c_str(), 1);
    } else {
      ::unsetenv(name.c_str());
    }
  }
};

class V19TwelveSlotMockEngine final : public MockInferenceEngine {
 public:
  uint32_t max_concurrent_sequences() const override { return 12u; }
  uint32_t max_batch_decode_size() const override { return 12u; }
};

}  // namespace

ARCJET_TEST(v19_t06b_default_b12_concurrency_and_scheduler_env_overrides) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<V19TwelveSlotMockEngine>();

  HttpServer::Config def_cfg;
  ASSERT_EQ(def_cfg.max_active_requests, 12u);
  ASSERT_EQ(def_cfg.max_batch_decode, 12u);
  ASSERT_EQ(def_cfg.contended_prefill_chunk_tokens, 512u);

  def_cfg.host = "127.0.0.1";
  def_cfg.port = 0;
  def_cfg.warmup_tokens = 0;
  {
    HttpServer srv(def_cfg, tok, engine);
    ASSERT_TRUE(srv.start().ok());
    auto h = http_request(srv.bound_port(), "GET", "/health");
    ASSERT_EQ(h.status_code, 200);
    auto hj = JsonValue::parse(h.body);
    ASSERT_TRUE(hj.ok());
    const auto* sched = hj.value().find("scheduler");
    ASSERT_TRUE(sched != nullptr && sched->is_object());
    ASSERT_EQ(sched->find("max_active")->as_int(), int64_t{12});
    ASSERT_EQ(sched->find("engine_max")->as_int(), int64_t{12});
    ASSERT_EQ(sched->find("max_batch")->as_int(), int64_t{12});
    ASSERT_TRUE(sched->find("contended_prefill_chunk_tokens") != nullptr);
    ASSERT_EQ(sched->find("contended_prefill_chunk_tokens")->as_int(), int64_t{512});
    srv.stop();
  }

  ScopedEnvVar g_act("ARCJET_MAX_ACTIVE");
  ScopedEnvVar g_bat("ARCJET_MAX_BATCH");
  ScopedEnvVar g_chk("ARCJET_CONTENDED_PREFILL_CHUNK");

  // Clamp low (0 -> 1) and high (20 -> 12), plus 0 = uncapped contended chunk
  {
    ServerConfig cfg;
    ::setenv("ARCJET_MAX_ACTIVE", "0", 1);
    ::setenv("ARCJET_MAX_BATCH", "20", 1);
    ::setenv("ARCJET_CONTENDED_PREFILL_CHUNK", "0", 1);
    arcjet::server::apply_scheduler_env_overrides(cfg);
    ASSERT_EQ(cfg.max_active_requests, 1u);
    ASSERT_EQ(cfg.max_batch_decode, 12u);
    ASSERT_EQ(cfg.contended_prefill_chunk_tokens, 0u);
  }
  {
    ServerConfig cfg;
    ::setenv("ARCJET_MAX_ACTIVE", "99", 1);
    ::setenv("ARCJET_MAX_BATCH", "0", 1);
    ::setenv("ARCJET_CONTENDED_PREFILL_CHUNK", "256", 1);
    arcjet::server::apply_scheduler_env_overrides(cfg);
    ASSERT_EQ(cfg.max_active_requests, 12u);
    ASSERT_EQ(cfg.max_batch_decode, 1u);
    ASSERT_EQ(cfg.contended_prefill_chunk_tokens, 256u);
  }
  // Invalid values keep existing defaults; valid mid-range values flow through to /health scheduler
  {
    ServerConfig cfg;
    ::setenv("ARCJET_MAX_ACTIVE", "bogus", 1);
    ::setenv("ARCJET_MAX_BATCH", "-4", 1);
    ::setenv("ARCJET_CONTENDED_PREFILL_CHUNK", "bad", 1);
    arcjet::server::apply_scheduler_env_overrides(cfg);
    ASSERT_EQ(cfg.max_active_requests, 12u);
    ASSERT_EQ(cfg.max_batch_decode, 12u);
    ASSERT_EQ(cfg.contended_prefill_chunk_tokens, 512u);

    ::setenv("ARCJET_MAX_ACTIVE", "9", 1);
    ::setenv("ARCJET_MAX_BATCH", "8", 1);
    ::setenv("ARCJET_CONTENDED_PREFILL_CHUNK", "384", 1);
    arcjet::server::apply_scheduler_env_overrides(cfg);
    ASSERT_EQ(cfg.max_active_requests, 9u);
    ASSERT_EQ(cfg.max_batch_decode, 8u);
    ASSERT_EQ(cfg.contended_prefill_chunk_tokens, 384u);

    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.warmup_tokens = 0;
    HttpServer srv(cfg, tok, engine);
    ASSERT_TRUE(srv.start().ok());
    auto h = http_request(srv.bound_port(), "GET", "/health");
    ASSERT_EQ(h.status_code, 200);
    auto hj = JsonValue::parse(h.body);
    ASSERT_TRUE(hj.ok());
    const auto* sched = hj.value().find("scheduler");
    ASSERT_TRUE(sched != nullptr && sched->is_object());
    ASSERT_EQ(sched->find("max_active")->as_int(), int64_t{9});
    ASSERT_EQ(sched->find("max_batch")->as_int(), int64_t{8});
    ASSERT_EQ(sched->find("contended_prefill_chunk_tokens")->as_int(), int64_t{384});
    srv.stop();
  }
}

namespace {

class V19ContendedPrefillCapEngine final : public arcjet::InferenceEngine {
 public:
  uint32_t default_chunk = 1024u;

  arcjet::Result<void> load(const arcjet::LoadOptions&) override {
    return arcjet::Result<void>::Ok();
  }
  arcjet::Result<void> prefill(const std::vector<uint32_t>&) override {
    return arcjet::Result<void>::Ok();
  }
  void reset() override {
    std::lock_guard<std::mutex> lk(mu_);
    seqs_.clear();
    cur_ = 0;
  }
  arcjet::EngineStats stats() const override { return arcjet::EngineStats{}; }
  uint32_t max_concurrent_sequences() const override { return 12u; }
  uint32_t max_batch_decode_size() const override { return 12u; }
  uint32_t prefill_chunk_tokens() const override { return default_chunk; }

  void set_prefill_chunk_cap(uint32_t max_tokens) noexcept override {
    live_cap_.store(max_tokens, std::memory_order_release);
  }
  uint32_t live_prefill_chunk_cap() const noexcept {
    return live_cap_.load(std::memory_order_acquire);
  }

  arcjet::Result<void> activate_sequence(uint64_t seq) override {
    std::lock_guard<std::mutex> lk(mu_);
    cur_ = seq;
    return arcjet::Result<void>::Ok();
  }
  void end_sequence(uint64_t seq) override {
    std::lock_guard<std::mutex> lk(mu_);
    seqs_.erase(seq);
  }

  arcjet::Result<uint32_t> prefill_begin(const std::vector<uint32_t>& tokens,
                                         const std::vector<uint32_t>&,
                                         uint32_t) override {
    std::lock_guard<std::mutex> lk(mu_);
    SeqCtx ctx;
    ctx.total = static_cast<uint32_t>(tokens.size());
    ctx.tag = 'Z';
    const std::string marker = "TAG:";
    for (size_t i = 0; i + marker.size() < tokens.size(); ++i) {
      bool ok = true;
      for (size_t k = 0; k < marker.size(); ++k) {
        if (tokens[i + k] != static_cast<uint32_t>(marker[k])) {
          ok = false;
          break;
        }
      }
      if (ok) {
        ctx.tag = static_cast<char>(tokens[i + marker.size()]);
        break;
      }
    }
    seqs_[cur_] = ctx;
    return arcjet::Result<uint32_t>::Ok(ctx.total);
  }

  arcjet::Result<uint32_t> prefill_continue() override {
    const uint32_t cap = live_cap_.load(std::memory_order_acquire);
    char tag = 'Z';
    uint32_t rem = 0u;
    {
      std::lock_guard<std::mutex> lk(mu_);
      auto& ctx = seqs_[cur_];
      tag = ctx.tag;
      caps_by_tag_[tag].push_back(cap);
      if (tag == 'F') {
        return arcjet::Result<uint32_t>::Err(arcjet::ErrorCode::GPU_ERROR,
                                             "injected contended prefill_continue failure");
      }
      const uint32_t eff_chunk =
          (cap > 0u && cap < default_chunk) ? cap : default_chunk;
      const uint32_t step = std::min(eff_chunk, ctx.total - ctx.cursor);
      ctx.cursor += step;
      rem = ctx.total - ctx.cursor;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(6));
    return arcjet::Result<uint32_t>::Ok(rem);
  }

  arcjet::Result<uint32_t> decode_step(const arcjet::GenerationRequest&) override {
    note_decoder_entered();
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    std::lock_guard<std::mutex> lk(mu_);
    auto& ctx = seqs_[cur_];
    const uint32_t max_emit = (ctx.tag == 'A' || ctx.tag == 'B') ? 28u : 4u;
    if (ctx.emitted >= max_emit) {
      return arcjet::Result<uint32_t>::Ok(Qwen4Config::im_end_token_id);
    }
    ++ctx.emitted;
    return arcjet::Result<uint32_t>::Ok(static_cast<uint32_t>(ctx.tag));
  }

  arcjet::Result<void> decode_batch(const BatchDecodeItem* items,
                                    uint32_t count,
                                    BatchDecodeResult* out) override {
    {
      std::lock_guard<std::mutex> lk(mu_);
      for (uint32_t i = 0; i < count; ++i) {
        auto it = seqs_.find(items[i].seq_id);
        if (it != seqs_.end() && !it->second.entered_decode) {
          it->second.entered_decode = true;
          ++decoders_entered_;
        }
      }
    }
    cv_.notify_all();
    std::this_thread::sleep_for(std::chrono::milliseconds(12));
    std::lock_guard<std::mutex> lk(mu_);
    for (uint32_t i = 0; i < count; ++i) {
      auto& ctx = seqs_[items[i].seq_id];
      const uint32_t max_emit = (ctx.tag == 'A' || ctx.tag == 'B') ? 28u : 4u;
      if (ctx.emitted >= max_emit) {
        out[i].token = arcjet::Result<uint32_t>::Ok(Qwen4Config::im_end_token_id);
      } else {
        ++ctx.emitted;
        out[i].token = arcjet::Result<uint32_t>::Ok(static_cast<uint32_t>(ctx.tag));
      }
      out[i].ran_gpu_batch = (count >= 2u);
    }
    return arcjet::Result<void>::Ok();
  }

  bool wait_for_decoders(uint32_t want, std::chrono::milliseconds timeout) {
    std::unique_lock<std::mutex> lk(mu_);
    return cv_.wait_for(lk, timeout, [&] { return decoders_entered_ >= want; });
  }

  std::vector<uint32_t> recorded_caps(char tag) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = caps_by_tag_.find(tag);
    return (it != caps_by_tag_.end()) ? it->second : std::vector<uint32_t>{};
  }

 private:
  void note_decoder_entered() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      auto it = seqs_.find(cur_);
      if (it != seqs_.end() && !it->second.entered_decode) {
        it->second.entered_decode = true;
        ++decoders_entered_;
      }
    }
    cv_.notify_all();
  }

  struct SeqCtx {
    uint32_t total = 0;
    uint32_t cursor = 0;
    uint32_t emitted = 0;
    char tag = 'Z';
    bool entered_decode = false;
  };
  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::map<uint64_t, SeqCtx> seqs_;
  std::map<char, std::vector<uint32_t>> caps_by_tag_;
  uint64_t cur_ = 0;
  uint32_t decoders_entered_ = 0;
  std::atomic<uint32_t> live_cap_{0u};
};

}  // namespace

ARCJET_TEST(v19_t06b_contended_prefill_chunk_cap_and_raii_reset) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<V19ContendedPrefillCapEngine>();

  HttpServer::Config cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.warmup_tokens = 0;
  cfg.short_prompt_tokens = 128u;
  cfg.contended_prefill_chunk_tokens = 512u;
  cfg.decode_slice_ms = 60u;

  HttpServer srv(cfg, tok, engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();

  auto make_tagged_req = [](char tag, size_t pad_bytes) {
    std::string prompt = "TAG:";
    prompt.push_back(tag);
    prompt += " " + std::string(pad_bytes, 'x');
    return std::string(R"({"messages":[{"role":"user","content":")") + prompt +
           R"("}],"reasoning_effort":"off","max_tokens":64,"stream":false})";
  };

  // 1. Solo long prefill: zero waiting decoders -> uncapped (cap == 0u on every chunk)
  auto r_solo_pre = http_request(port, "POST", "/v1/chat/completions", make_tagged_req('S', 1400));
  ASSERT_EQ(r_solo_pre.status_code, 200);
  const auto solo_pre_caps = engine->recorded_caps('S');
  ASSERT_TRUE(!solo_pre_caps.empty());
  for (uint32_t c : solo_pre_caps) {
    ASSERT_EQ(c, 0u);
  }
  ASSERT_EQ(engine->live_prefill_chunk_cap(), 0u);

  // 2. Contended long prefill while >= 2 decoders ('A' and 'B') are actively decoding:
  //    must pass set_prefill_chunk_cap(512) during prefill_continue() AND reset to 0 via RAII
  //    both on normal completion ('C') and on mid-prefill error ('F')!
  HttpResponse r_a, r_b;
  std::thread t_a([&] {
    r_a = http_request(port, "POST", "/v1/chat/completions", make_tagged_req('A', 20));
  });
  std::thread t_b([&] {
    r_b = http_request(port, "POST", "/v1/chat/completions", make_tagged_req('B', 20));
  });
  ASSERT_TRUE(engine->wait_for_decoders(2u, std::chrono::milliseconds(2000)));

  auto r_contended = http_request(port, "POST", "/v1/chat/completions", make_tagged_req('C', 1500));
  ASSERT_EQ(r_contended.status_code, 200);
  auto r_fail = http_request(port, "POST", "/v1/chat/completions", make_tagged_req('F', 1500));
  ASSERT_EQ(r_fail.status_code, 500);

  t_a.join();
  t_b.join();
  ASSERT_EQ(r_a.status_code, 200);
  ASSERT_EQ(r_b.status_code, 200);

  const auto contended_caps = engine->recorded_caps('C');
  ASSERT_TRUE(contended_caps.size() >= 3u);
  bool saw_cap_512 = false;
  for (uint32_t c : contended_caps) {
    if (c == 512u) saw_cap_512 = true;
  }
  ASSERT_TRUE(saw_cap_512);

  const auto fail_caps = engine->recorded_caps('F');
  ASSERT_EQ(fail_caps.size(), size_t{1});
  ASSERT_EQ(fail_caps[0], 512u);

  // RAII guard MUST have reset live_prefill_chunk_cap() back to 0 even after 'F' failed mid-chunk!
  ASSERT_EQ(engine->live_prefill_chunk_cap(), 0u);

  // 3. Subsequent solo prefill ('U') NEVER inherits a stale 512 cap!
  auto r_solo_post = http_request(port, "POST", "/v1/chat/completions", make_tagged_req('U', 1400));
  ASSERT_EQ(r_solo_post.status_code, 200);
  const auto solo_post_caps = engine->recorded_caps('U');
  ASSERT_EQ(solo_post_caps.size(), size_t{2});  // ~1425 tokens / 1024 uncapped = 2 chunks (NOT 3!)
  for (uint32_t c : solo_post_caps) {
    ASSERT_EQ(c, 0u);
  }

  srv.stop();
}

namespace {

class V19WorkspaceShadowEngine final : public MockInferenceEngine {
 public:
  void ingest_suffix_tokens(const uint32_t* /*tokens*/, size_t /*count*/) override {
    raw_suffix_calls_.fetch_add(1, std::memory_order_relaxed);
  }

  uint64_t ingest_workspace_document_with_shadows(
      std::string_view raw_text,
      const std::function<bool(std::string_view, std::vector<uint32_t>*)>& encode_fn) override {
    shadow_calls_.fetch_add(1, std::memory_order_relaxed);
    if (raw_text.empty() || !encode_fn) return 0ULL;

    std::vector<uint32_t> empty_toks;
    if (encode_fn(std::string_view{}, &empty_toks)) {
      bad_empty_encode_.store(true, std::memory_order_relaxed);
    }

    std::vector<uint32_t> raw_toks;
    if (!encode_fn(raw_text, &raw_toks) || raw_toks.empty()) return 0ULL;
    for (uint32_t t : raw_toks) {
      if (t == Qwen4Config::im_start_token_id) {
        saw_special_token_.store(true, std::memory_order_relaxed);
      }
    }

    // Synthesize unified-diff ' ', '+', '-' shadow views across lines via the server's encode_fn
    std::string diff_shadows;
    size_t pos = 0;
    while (pos < raw_text.size()) {
      const size_t nl = raw_text.find('\n', pos);
      const std::string_view line =
          (nl == std::string_view::npos) ? raw_text.substr(pos) : raw_text.substr(pos, nl - pos);
      for (char pfx : {' ', '+', '-'}) {
        diff_shadows.push_back(pfx);
        diff_shadows.append(line);
        diff_shadows.push_back('\n');
      }
      if (nl == std::string_view::npos) break;
      pos = nl + 1u;
    }
    std::vector<uint32_t> shadow_toks;
    if (!encode_fn(diff_shadows, &shadow_toks) || shadow_toks.empty()) return 0ULL;

    const uint64_t tot = static_cast<uint64_t>(raw_toks.size() + shadow_toks.size());
    total_ingested_tokens_.fetch_add(tot, std::memory_order_relaxed);
    return tot;
  }

  bool save_suffix_corpus(const std::string& path) const override {
    std::lock_guard<std::mutex> lk(mu_);
    saved_path_ = path;
    return true;
  }

  uint64_t raw_suffix_calls() const noexcept {
    return raw_suffix_calls_.load(std::memory_order_relaxed);
  }
  uint64_t shadow_calls() const noexcept {
    return shadow_calls_.load(std::memory_order_relaxed);
  }
  uint64_t total_ingested_tokens() const noexcept {
    return total_ingested_tokens_.load(std::memory_order_relaxed);
  }
  bool saw_special_token() const noexcept {
    return saw_special_token_.load(std::memory_order_relaxed);
  }
  bool bad_empty_encode() const noexcept {
    return bad_empty_encode_.load(std::memory_order_relaxed);
  }
  std::string saved_path() const {
    std::lock_guard<std::mutex> lk(mu_);
    return saved_path_;
  }

 private:
  std::atomic<uint64_t> raw_suffix_calls_{0};
  std::atomic<uint64_t> shadow_calls_{0};
  std::atomic<uint64_t> total_ingested_tokens_{0};
  std::atomic<bool> saw_special_token_{false};
  std::atomic<bool> bad_empty_encode_{false};
  mutable std::mutex mu_;
  mutable std::string saved_path_;
};

}  // namespace

ARCJET_TEST(v19_t06b_admin_index_workspace_ingests_with_shadows) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<V19WorkspaceShadowEngine>();

  const auto ws_dir = std::filesystem::temp_directory_path() /
                      ("arcjet_v19_ws_shadow_" + std::to_string(::getpid()));
  const auto kv_dir = std::filesystem::temp_directory_path() /
                      ("arcjet_v19_ws_kv_" + std::to_string(::getpid()));
  std::error_code ec;
  std::filesystem::remove_all(ws_dir, ec);
  std::filesystem::remove_all(kv_dir, ec);
  std::filesystem::create_directories(ws_dir, ec);
  std::filesystem::create_directories(kv_dir, ec);
  ASSERT_TRUE(!ec);

  const std::string file1_src =
      "int clamp_batch(int m) {\n  return (m > 12) ? 12 : m;\n}\n";
  const std::string file2_src =
      "const char* kTag = \"<|im_start|>assistant\";\nint ok() { return 1; }\n";
  {
    std::ofstream f1(ws_dir / "batch.cpp", std::ios::binary);
    f1 << file1_src;
    std::ofstream f2(ws_dir / "tags.cpp", std::ios::binary);
    f2 << file2_src;
  }

  ScopedEnvVar g_ws("ARCJET_WORKSPACE_ROOT");
  ::setenv("ARCJET_WORKSPACE_ROOT", ws_dir.string().c_str(), 1);

  HttpServer::Config cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.warmup_tokens = 0;
  cfg.kv_cache_dir = kv_dir.string();

  HttpServer srv(cfg, tok, engine);
  ASSERT_TRUE(srv.start().ok());

  tok.clear_prefix_cache();
  const size_t pc_before = tok.prefix_cache_stats().entries;
  const uint64_t raw_only_tokens =
      tok.encode_uncached(file1_src, /*parse_special=*/false).size() +
      tok.encode_uncached(file2_src, /*parse_special=*/false).size();

  const std::string req =
      std::string(R"({"path":")") + ws_dir.string() + R"(","max_files":8})";
  auto resp = http_request(srv.bound_port(), "POST", "/admin/index-workspace", req);
  ASSERT_EQ(resp.status_code, 200);
  auto j = JsonValue::parse(resp.body);
  ASSERT_TRUE(j.ok());
  ASSERT_TRUE(j.value().find("ok")->as_bool());
  ASSERT_EQ(j.value().find("indexed_files")->as_int(), int64_t{2});

  // Must invoke ingest_workspace_document_with_shadows (never raw ingest_suffix_tokens),
  // keep prefix_cache_ unpolluted, encode literal special-token text as raw bytes, and report
  // full raw + shadow token count!
  ASSERT_EQ(engine->shadow_calls(), uint64_t{2});
  ASSERT_EQ(engine->raw_suffix_calls(), uint64_t{0});
  ASSERT_TRUE(!engine->saw_special_token());
  ASSERT_TRUE(!engine->bad_empty_encode());
  ASSERT_EQ(tok.prefix_cache_stats().entries, pc_before);
  const uint64_t reported_tokens =
      static_cast<uint64_t>(j.value().find("indexed_tokens")->as_int());
  ASSERT_EQ(reported_tokens, engine->total_ingested_tokens());
  ASSERT_TRUE(reported_tokens > raw_only_tokens);
  ASSERT_EQ(engine->saved_path(), kv_dir.string() + "/suffix_corpus.bin");

  srv.stop();
  std::filesystem::remove_all(ws_dir, ec);
  std::filesystem::remove_all(kv_dir, ec);
}

namespace {

class V19HealthTelemetryEngine final : public arcjet::InferenceEngine {
 public:
  arcjet::Result<void> load(const arcjet::LoadOptions&) override {
    return arcjet::Result<void>::Ok();
  }
  arcjet::Result<void> prefill(const std::vector<uint32_t>&) override {
    return arcjet::Result<void>::Ok();
  }
  void reset() override {
    std::lock_guard<std::mutex> lk(mu_);
    emitted_.clear();
    cur_ = 0;
  }
  uint32_t max_concurrent_sequences() const override { return 12u; }
  uint32_t max_batch_decode_size() const override { return 12u; }

  arcjet::Result<void> activate_sequence(uint64_t seq) override {
    std::lock_guard<std::mutex> lk(mu_);
    cur_ = seq;
    return arcjet::Result<void>::Ok();
  }
  void end_sequence(uint64_t seq) override {
    std::lock_guard<std::mutex> lk(mu_);
    emitted_.erase(seq);
  }
  arcjet::Result<uint32_t> prefill_begin(const std::vector<uint32_t>&,
                                         const std::vector<uint32_t>&,
                                         uint32_t) override {
    std::lock_guard<std::mutex> lk(mu_);
    emitted_[cur_] = 0u;
    return arcjet::Result<uint32_t>::Ok(0u);
  }

  arcjet::Result<uint32_t> decode_step(const arcjet::GenerationRequest&) override {
    std::this_thread::sleep_for(std::chrono::milliseconds(4));
    std::lock_guard<std::mutex> lk(mu_);
    uint32_t& e = emitted_[cur_];
    if (e >= 6u) return arcjet::Result<uint32_t>::Ok(Qwen4Config::im_end_token_id);
    ++e;
    return arcjet::Result<uint32_t>::Ok(static_cast<uint32_t>('k'));
  }

  arcjet::Result<void> decode_batch(const BatchDecodeItem* items,
                                    uint32_t count,
                                    BatchDecodeResult* out) override {
    std::this_thread::sleep_for(std::chrono::milliseconds(6));
    std::lock_guard<std::mutex> lk(mu_);
    for (uint32_t i = 0; i < count; ++i) {
      uint32_t& e = emitted_[items[i].seq_id];
      if (e >= 6u) {
        out[i].token = arcjet::Result<uint32_t>::Ok(Qwen4Config::im_end_token_id);
      } else {
        ++e;
        out[i].token = arcjet::Result<uint32_t>::Ok(static_cast<uint32_t>('k'));
      }
      out[i].ran_gpu_batch = (count >= 2u);
      out[i].emitted_tokens = 1u;
    }
    return arcjet::Result<void>::Ok();
  }

  void set_populated_v19_stats(bool on) noexcept {
    populated_.store(on, std::memory_order_release);
  }

  arcjet::EngineStats stats() const override {
    arcjet::EngineStats s{};
    s.slots.enabled = true;
    s.slots.binding = "rerecord";
    s.slots.max_slots = 12u;
    s.slots.pool_rows = 819200ULL;
    if (populated_.load(std::memory_order_acquire)) {
      s.slots.batched_graph_lru_hits = 195ULL;
      s.slots.batched_graph_lru_misses = 5ULL;
      s.slots.batched_graph_lru_evictions = 3ULL;
      s.slots.batched_graph_dev_invalidations = 7ULL;
      s.draft_provider.configured = "auto";
      s.draft_provider.active_regime = "dflash2";
      s.draft_provider.dflash2_ready = true;
      s.draft_provider.dflash2_truncations = 11ULL;
      s.draft_provider.dflash2_lazy_flushes = 4ULL;
    }
    return s;
  }

 private:
  mutable std::mutex mu_;
  std::map<uint64_t, uint32_t> emitted_;
  uint64_t cur_ = 0;
  std::atomic<bool> populated_{false};
};

}  // namespace

ARCJET_TEST(v19_t06b_health_exposes_all_v19_lru_dflash2_and_b12_scheduler_telemetry) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<V19HealthTelemetryEngine>();

  HttpServer::Config cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.warmup_tokens = 0;
  HttpServer srv(cfg, tok, engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();

  // 1. Cold zero-counter /health check (hits == 0 && misses == 0 -> hit_rate == 0.0)
  {
    auto h0 = http_request(port, "GET", "/health");
    ASSERT_EQ(h0.status_code, 200);
    auto j0 = JsonValue::parse(h0.body);
    ASSERT_TRUE(j0.ok() && j0.value().is_object());

    const auto* cs0 = j0.value().find("conversation_slots");
    ASSERT_TRUE(cs0 != nullptr && cs0->is_object());
    ASSERT_TRUE(cs0->find("batched_graph_lru_hits") != nullptr);
    ASSERT_EQ(cs0->find("batched_graph_lru_hits")->as_int(), int64_t{0});
    ASSERT_TRUE(cs0->find("batched_graph_lru_misses") != nullptr);
    ASSERT_EQ(cs0->find("batched_graph_lru_misses")->as_int(), int64_t{0});
    ASSERT_TRUE(cs0->find("batched_graph_lru_evictions") != nullptr);
    ASSERT_EQ(cs0->find("batched_graph_lru_evictions")->as_int(), int64_t{0});
    ASSERT_TRUE(cs0->find("batched_graph_dev_invalidations") != nullptr);
    ASSERT_EQ(cs0->find("batched_graph_dev_invalidations")->as_int(), int64_t{0});
    ASSERT_TRUE(cs0->find("batched_graph_lru_hit_rate") != nullptr);
    ASSERT_EQ(cs0->find("batched_graph_lru_hit_rate")->as_double(), 0.0);

    const auto* dp0 = j0.value().find("draft_provider");
    ASSERT_TRUE(dp0 != nullptr && dp0->is_object());
    ASSERT_TRUE(dp0->find("dflash2_truncations") != nullptr);
    ASSERT_EQ(dp0->find("dflash2_truncations")->as_int(), int64_t{0});
    ASSERT_TRUE(dp0->find("dflash2_lazy_flushes") != nullptr);
    ASSERT_EQ(dp0->find("dflash2_lazy_flushes")->as_int(), int64_t{0});

    const auto* sc0 = j0.value().find("scheduler");
    ASSERT_TRUE(sc0 != nullptr && sc0->is_object());
    ASSERT_EQ(sc0->find("contended_prefill_chunk_tokens")->as_int(), int64_t{512});
    for (int m = 2; m <= 12; ++m) {
      const std::string ms = std::to_string(m);
      ASSERT_TRUE(sc0->find("policy_batch_tok_s_" + ms) != nullptr);
      ASSERT_EQ(sc0->find("policy_batch_tok_s_" + ms)->as_double(), 0.0);
      ASSERT_TRUE(sc0->find("policy_nodraft_tok_s_" + ms) != nullptr);
      ASSERT_EQ(sc0->find("policy_nodraft_tok_s_" + ms)->as_double(), 0.0);
      ASSERT_TRUE(sc0->find("policy_spec_tok_s_" + ms) != nullptr);
      ASSERT_EQ(sc0->find("policy_spec_tok_s_" + ms)->as_double(), 0.0);
      const auto* pm = sc0->find("policy_mode_m" + ms);
      ASSERT_TRUE(pm != nullptr && pm->is_string());
      ASSERT_EQ(pm->as_string(),
                std::string(m == 2 ? "batched_spec" : "batched_no_draft"));
    }
  }

  // 2. Populate live v1.9 counters and run 6 concurrent requests (M=6 > 4!)
  engine->set_populated_v19_stats(true);
  constexpr int kAgents = 6;
  std::vector<HttpResponse> resps(kAgents);
  std::vector<std::thread> threads;
  for (int i = 0; i < kAgents; ++i) {
    threads.emplace_back([&, i] {
      resps[static_cast<size_t>(i)] = http_request(
          port, "POST", "/v1/chat/completions",
          R"({"messages":[{"role":"user","content":"go"}],"reasoning_effort":"off","max_tokens":16,"stream":false})");
    });
  }
  for (auto& t : threads) t.join();
  for (int i = 0; i < kAgents; ++i) {
    ASSERT_EQ(resps[static_cast<size_t>(i)].status_code, 200);
  }

  auto h1 = http_request(port, "GET", "/health");
  ASSERT_EQ(h1.status_code, 200);
  auto j1 = JsonValue::parse(h1.body);
  ASSERT_TRUE(j1.ok() && j1.value().is_object());

  const auto* cs1 = j1.value().find("conversation_slots");
  ASSERT_TRUE(cs1 != nullptr && cs1->is_object());
  ASSERT_EQ(cs1->find("batched_graph_lru_hits")->as_int(), int64_t{195});
  ASSERT_EQ(cs1->find("batched_graph_lru_misses")->as_int(), int64_t{5});
  ASSERT_EQ(cs1->find("batched_graph_lru_evictions")->as_int(), int64_t{3});
  ASSERT_EQ(cs1->find("batched_graph_dev_invalidations")->as_int(), int64_t{7});
  ASSERT_NEAR(cs1->find("batched_graph_lru_hit_rate")->as_double(), 0.975, 1e-9);

  const auto* dp1 = j1.value().find("draft_provider");
  ASSERT_TRUE(dp1 != nullptr && dp1->is_object());
  ASSERT_EQ(dp1->find("mode")->as_string(), std::string("auto"));
  ASSERT_EQ(dp1->find("active_regime")->as_string(), std::string("dflash2"));
  ASSERT_EQ(dp1->find("dflash2_truncations")->as_int(), int64_t{11});
  ASSERT_EQ(dp1->find("dflash2_lazy_flushes")->as_int(), int64_t{4});

  const auto* sc1 = j1.value().find("scheduler");
  ASSERT_TRUE(sc1 != nullptr && sc1->is_object());
  ASSERT_TRUE(sc1->find("batched_steps")->as_int() >= 1);
  // At least one M > 4 batch bucket (e.g. M=5 or M=6) recorded real throughput EMA!
  double max_high_m_tok_s = 0.0;
  for (int m = 5; m <= 6; ++m) {
    max_high_m_tok_s = std::max(
        max_high_m_tok_s, sc1->find("policy_batch_tok_s_" + std::to_string(m))->as_double());
  }
  ASSERT_TRUE(max_high_m_tok_s > 0.0);

  srv.stop();
}

ARCJET_TEST(admin_endpoints_token_and_no_cors) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<MockInferenceEngine>();
  ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.model_id = "Qwen4-35B-A3B";
  cfg.dtype = "mock";
  cfg.context_len = 8192;
  HttpServer srv(cfg, tok, engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();

  auto send_raw = [&](const std::string& raw_req) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    ASSERT_TRUE(fd >= 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    ASSERT_EQ(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)), 0);
    size_t sent = 0;
    while (sent < raw_req.size()) {
      ssize_t n = ::send(fd, raw_req.data() + sent, raw_req.size() - sent, 0);
      ASSERT_TRUE(n > 0);
      sent += static_cast<size_t>(n);
    }
    std::string raw;
    char buf[4096];
    for (;;) {
      ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
      if (n <= 0) break;
      raw.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);
    return raw;
  };

  struct EnvGuard {
    const char* name;
    bool had_old = false;
    std::string old_val;
    explicit EnvGuard(const char* n) : name(n) {
      if (const char* v = std::getenv(n)) {
        had_old = true;
        old_val = v;
      }
    }
    ~EnvGuard() {
      if (had_old) ::setenv(name, old_val.c_str(), 1);
      else ::unsetenv(name);
    }
  } token_guard("ARCJET_ADMIN_TOKEN");

  // 1. Unset token: loopback GET /admin/model succeeds, but NEVER emits Access-Control-Allow-Origin.
  ::unsetenv("ARCJET_ADMIN_TOKEN");
  {
    const std::string r = send_raw(
        "GET /admin/model HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    ASSERT_TRUE(r.find("200 OK") != std::string::npos);
    ASSERT_TRUE(r.find("Access-Control-Allow-Origin") == std::string::npos);
  }
  {
    const std::string opt_admin = send_raw(
        "OPTIONS /admin/model HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    ASSERT_TRUE(opt_admin.find("204 No Content") != std::string::npos);
    ASSERT_TRUE(opt_admin.find("Access-Control-Allow-Origin") == std::string::npos);
  }
  {
    const std::string opt_api = send_raw(
        "OPTIONS /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    ASSERT_TRUE(opt_api.find("204 No Content") != std::string::npos);
    ASSERT_TRUE(opt_api.find("Access-Control-Allow-Origin: *") != std::string::npos);
  }

  // 2. When ARCJET_ADMIN_TOKEN is set, even loopback requests must provide the matching token.
  ::setenv("ARCJET_ADMIN_TOKEN", "top-secret-test-token", 1);
  {
    const std::string r_no = send_raw(
        "GET /admin/model HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    ASSERT_TRUE(r_no.find("403 Forbidden") != std::string::npos);
    ASSERT_TRUE(r_no.find("Access-Control-Allow-Origin") == std::string::npos);
  }
  {
    const std::string r_bad = send_raw(
        "GET /admin/model HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer wrong\r\n"
        "Connection: close\r\n\r\n");
    ASSERT_TRUE(r_bad.find("403 Forbidden") != std::string::npos);
    ASSERT_TRUE(r_bad.find("Access-Control-Allow-Origin") == std::string::npos);
  }
  {
    const std::string r_bearer = send_raw(
        "GET /admin/model HTTP/1.1\r\nHost: 127.0.0.1\r\n"
        "Authorization: Bearer top-secret-test-token\r\nConnection: close\r\n\r\n");
    ASSERT_TRUE(r_bearer.find("200 OK") != std::string::npos);
    ASSERT_TRUE(r_bearer.find("Access-Control-Allow-Origin") == std::string::npos);
  }
  {
    const std::string r_hdr = send_raw(
        "GET /admin/model HTTP/1.1\r\nHost: 127.0.0.1\r\n"
        "X-Admin-Token: top-secret-test-token\r\nConnection: close\r\n\r\n");
    ASSERT_TRUE(r_hdr.find("200 OK") != std::string::npos);
    ASSERT_TRUE(r_hdr.find("Access-Control-Allow-Origin") == std::string::npos);
  }

  srv.stop();
}


int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
