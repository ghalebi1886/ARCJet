// Ticket 31: switching between registered models through the real HTTP server and the mock engine.
#include "arcjet/types.h"
#include "http_server.h"
#include "json.h"
#include "mock_engine.h"
#include "model_registry.h"
#include "test_harness.h"
#include "tokenizer.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifndef ASSERT_FALSE
#define ASSERT_FALSE(cond) ASSERT_TRUE(!(cond))
#endif

using arcjet::Qwen4Config;
using arcjet::server::BpeTokenizer;
using arcjet::server::HttpServer;
using arcjet::server::JsonValue;
using arcjet::server::MockInferenceEngine;
using arcjet::server::ModelRegistry;
using arcjet::server::ServerConfig;

namespace {

const char* kBase = "/models/base.arcjet";
const char* kAbl = "/models/abl.arcjet";
const char* kThird = "/models/third.arcjet";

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
  std::string raw;
};

bool send_request(int fd, uint16_t port, const std::string& method, const std::string& path,
                  const std::string& body) {
  std::ostringstream req;
  req << method << " " << path << " HTTP/1.1\r\n"
      << "Host: 127.0.0.1:" << port << "\r\n"
      << "Connection: close\r\n";
  if (!body.empty() || method == "POST") {
    req << "Content-Type: application/json\r\n"
        << "Content-Length: " << body.size() << "\r\n";
  }
  req << "\r\n" << body;
  const std::string raw_req = req.str();
  size_t sent = 0;
  while (sent < raw_req.size()) {
    ssize_t n = ::send(fd, raw_req.data() + sent, raw_req.size() - sent, 0);
    if (n <= 0) return false;
    sent += static_cast<size_t>(n);
  }
  return true;
}

HttpResponse parse_response(std::string raw) {
  HttpResponse resp;
  resp.raw = raw;
  auto hdr_end = raw.find("\r\n\r\n");
  if (hdr_end == std::string::npos) return resp;
  resp.headers = raw.substr(0, hdr_end);
  resp.body = raw.substr(hdr_end + 4);
  auto sp1 = resp.headers.find(' ');
  if (sp1 != std::string::npos) resp.status_code = std::atoi(resp.headers.c_str() + sp1 + 1);
  return resp;
}

HttpResponse http_request(uint16_t port, const std::string& method, const std::string& path,
                          const std::string& body = "") {
  int fd = connect_localhost(port);
  if (fd < 0) return {};
  if (!send_request(fd, port, method, path, body)) {
    ::close(fd);
    return {};
  }
  std::string raw_resp;
  char buf[4096];
  while (true) {
    ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n <= 0) break;
    raw_resp.append(buf, static_cast<size_t>(n));
  }
  ::close(fd);
  return parse_response(std::move(raw_resp));
}

std::vector<uint32_t> script_for(const std::string& text) {
  std::vector<uint32_t> t;
  for (unsigned char c : text) t.push_back(c);
  t.push_back(Qwen4Config::im_end_token_id);
  return t;
}

std::string chat_body(const std::string& model, const std::string& prompt = "Say hi",
                      bool stream = false) {
  std::ostringstream b;
  b << "{";
  if (!model.empty()) b << "\"model\":\"" << model << "\",";
  b << "\"messages\":[{\"role\":\"user\",\"content\":\"" << prompt << "\"}],"
    << "\"reasoning_effort\":\"none\",\"temperature\":0.0,\"stream\":" << (stream ? "true" : "false")
    << "}";
  return b.str();
}

std::string anthropic_body(const std::string& model, const std::string& prompt = "Say hi",
                           bool stream = false) {
  std::ostringstream b;
  b << "{";
  if (!model.empty()) b << "\"model\":\"" << model << "\",";
  b << "\"max_tokens\":64,\"messages\":[{\"role\":\"user\","
    << "\"content\":\"" << prompt << "\"}],\"thinking\":{\"type\":\"disabled\"},\"stream\":"
    << (stream ? "true" : "false") << "}";
  return b.str();
}

std::string content_of(const HttpResponse& r) {
  auto j = JsonValue::parse(r.body);
  if (!j.ok()) return "<unparseable: " + r.body.substr(0, 200) + ">";
  const auto* choices = j.value().find("choices");
  if (!choices || !choices->is_array() || choices->as_array().empty()) return "<no choices>";
  const auto* msg = choices->as_array()[0].find("message");
  if (!msg) return "<no message>";
  const auto* c = msg->find("content");
  return (c && c->is_string()) ? c->as_string() : std::string("<no content>");
}

std::string anthropic_text_of(const HttpResponse& r) {
  auto j = JsonValue::parse(r.body);
  if (!j.ok()) return "<unparseable>";
  const auto* content = j.value().find("content");
  if (!content || !content->is_array()) return "<no content>";
  std::string out;
  for (const auto& b : content->as_array()) {
    const auto* t = b.find("text");
    if (t && t->is_string()) out += t->as_string();
  }
  return out;
}

int64_t cached_tokens_of(const HttpResponse& r) {
  auto j = JsonValue::parse(r.body);
  if (!j.ok()) return -1;
  const auto* usage = j.value().find("usage");
  if (!usage) return -1;
  const auto* d = usage->find("prompt_tokens_details");
  if (!d) return -1;
  const auto* c = d->find("cached_tokens");
  return c ? c->as_int() : -1;
}

// Concatenated assistant text of a streamed response (OpenAI: delta.content; Anthropic: text_delta).
std::string streamed_text(const std::string& body) {
  std::string out;
  size_t pos = 0;
  while (true) {
    size_t d = body.find("data: ", pos);
    if (d == std::string::npos) break;
    size_t e = body.find('\n', d);
    if (e == std::string::npos) e = body.size();
    const std::string payload = body.substr(d + 6, e - (d + 6));
    pos = e;
    if (payload.empty() || payload[0] != '{') continue;
    auto j = JsonValue::parse(payload);
    if (!j.ok()) continue;
    if (const auto* ch = j.value().find("choices"); ch && ch->is_array() && !ch->as_array().empty()) {
      if (const auto* dl = ch->as_array()[0].find("delta")) {
        if (const auto* c = dl->find("content"); c && c->is_string()) out += c->as_string();
      }
    }
    if (const auto* dl = j.value().find("delta")) {
      if (const auto* tt = dl->find("type"); tt && tt->is_string() && tt->as_string() == "text_delta") {
        if (const auto* t = dl->find("text"); t && t->is_string()) out += t->as_string();
      }
    }
  }
  return out;
}

JsonValue health_models(uint16_t port, int* status = nullptr) {
  auto h = http_request(port, "GET", "/health");
  if (status) *status = h.status_code;
  auto j = JsonValue::parse(h.body);
  if (!j.ok()) return JsonValue(nullptr);
  const auto* m = j.value().find("models");
  return m ? *m : JsonValue(nullptr);
}

std::string health_status(uint16_t port, int* http = nullptr) {
  auto h = http_request(port, "GET", "/health");
  if (http) *http = h.status_code;
  auto j = JsonValue::parse(h.body);
  if (!j.ok()) return "<unparseable>";
  const auto* s = j.value().find("status");
  return (s && s->is_string()) ? s->as_string() : std::string("<none>");
}

struct Fixture {
  std::shared_ptr<MockInferenceEngine> engine = std::make_shared<MockInferenceEngine>();
  std::unique_ptr<HttpServer> srv;
  uint16_t port = 0;

  explicit Fixture(uint32_t keepalive_ms = 5000, bool three_models = true,
                   bool ssd_tier = false, uint32_t warmup_tokens = 16) {
    engine->set_scripted_tokens_for_model(kBase, script_for("BASE-ANSWER"));
    engine->set_scripted_tokens_for_model(kAbl, script_for("ABL-ANSWER"));
    engine->set_scripted_tokens_for_model(kThird, script_for("THIRD-ANSWER"));
    engine->set_mock_ssd_tier(ssd_tier);
    ServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.model_id = "base";
    cfg.load_options.model_path = kBase;
    cfg.warmup_tokens = warmup_tokens;
    cfg.keepalive_interval_ms = keepalive_ms;
    std::vector<std::string> aliases = {std::string("abl=") + kAbl};
    if (three_models) aliases.push_back(std::string("third=") + kThird);
    auto reg = ModelRegistry::build("base", kBase, aliases, "");
    if (!reg.ok()) std::abort();
    cfg.models = reg.value();
    // main() loads the default model before the server serves; do the same.
    if (!engine->load(cfg.load_options).ok()) std::abort();
    srv = std::make_unique<HttpServer>(cfg, BpeTokenizer::create_qwen4_byte_fallback(), engine);
    if (!srv->start().ok()) std::abort();
    port = srv->bound_port();
  }
  ~Fixture() { srv->stop(); }

  HttpResponse chat(const std::string& model, const std::string& prompt = "Say hi",
                    bool stream = false) {
    return http_request(port, "POST", "/v1/chat/completions", chat_body(model, prompt, stream));
  }
  HttpResponse admin_swap(const std::string& model) {
    return http_request(port, "POST", "/admin/model", "{\"model\":\"" + model + "\"}");
  }
};

size_t count_of(const std::string& hay, const std::string& needle) {
  size_t n = 0;
  for (size_t p = hay.find(needle); p != std::string::npos; p = hay.find(needle, p + needle.size())) {
    ++n;
  }
  return n;
}

// Value of response header `name` ("" when absent). Header names compare without regard to case.
std::string header_value(const HttpResponse& r, const std::string& name) {
  std::string lower_headers = r.headers;
  std::string lower_name = name;
  for (char& c : lower_headers) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  for (char& c : lower_name) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  const size_t p = lower_headers.find("\r\n" + lower_name + ":");
  if (p == std::string::npos) return {};
  const size_t b = p + 2 + lower_name.size() + 1;
  const size_t e = r.headers.find("\r\n", b);
  std::string v = r.headers.substr(b, e == std::string::npos ? std::string::npos : e - b);
  while (!v.empty() && v.front() == ' ') v.erase(v.begin());
  return v;
}

}  // namespace

ARCJET_TEST(switch_v1_models_lists_every_alias_in_both_api_shapes) {
  Fixture f;
  auto r = http_request(f.port, "GET", "/v1/models");
  ASSERT_EQ(r.status_code, 200);
  auto j = JsonValue::parse(r.body);
  ASSERT_TRUE(j.ok());
  ASSERT_EQ(j.value().find("object")->as_string(), std::string("list"));
  const auto& data = j.value().find("data")->as_array();
  ASSERT_EQ(data.size(), size_t(3));
  ASSERT_EQ(data[0].find("id")->as_string(), std::string("base"));
  ASSERT_EQ(data[1].find("id")->as_string(), std::string("abl"));
  ASSERT_EQ(data[2].find("id")->as_string(), std::string("third"));
  for (const auto& m : data) {
    ASSERT_EQ(m.find("object")->as_string(), std::string("model"));   // OpenAI
    ASSERT_EQ(m.find("type")->as_string(), std::string("model"));     // Anthropic
    ASSERT_TRUE(m.find("display_name") != nullptr);
    ASSERT_TRUE(m.find("created_at") != nullptr);
  }
  ASSERT_FALSE(j.value().find("has_more")->as_bool());
  ASSERT_EQ(j.value().find("first_id")->as_string(), std::string("base"));
  ASSERT_EQ(j.value().find("last_id")->as_string(), std::string("third"));
}

ARCJET_TEST(switch_request_naming_another_alias_swaps_and_is_served_by_that_model) {
  Fixture f;
  f.engine->clear_events();
  ASSERT_EQ(content_of(f.chat("base")), std::string("BASE-ANSWER"));
  ASSERT_EQ(f.engine->unload_calls(), uint64_t(0));  // the loaded model needs no swap

  auto r = f.chat("abl");
  ASSERT_EQ(r.status_code, 200);
  ASSERT_EQ(content_of(r), std::string("ABL-ANSWER"));
  ASSERT_EQ(f.engine->loaded_model_path(), std::string(kAbl));
  // validate -> unload -> load -> warm-up (prefill) -> the request's own prefill
  const auto ev = f.engine->events();
  size_t i_validate = ev.size(), i_unload = ev.size(), i_load = ev.size();
  for (size_t i = 0; i < ev.size(); ++i) {
    if (ev[i] == std::string("validate:") + kAbl) i_validate = i;
    if (ev[i] == "unload") i_unload = i;
    if (ev[i] == std::string("load:") + kAbl) i_load = i;
  }
  ASSERT_TRUE(i_validate < i_unload);
  ASSERT_TRUE(i_unload < i_load);
  ASSERT_EQ(f.engine->load_while_loaded_violations(), uint64_t(0));
  ASSERT_EQ(f.engine->served_while_unloaded(), uint64_t(0));

  // and back
  ASSERT_EQ(content_of(f.chat("base")), std::string("BASE-ANSWER"));
  ASSERT_EQ(f.engine->loaded_model_path(), std::string(kBase));
  ASSERT_EQ(f.engine->load_while_loaded_violations(), uint64_t(0));
  ASSERT_EQ(f.engine->overlap_violations(), uint64_t(0));
}

ARCJET_TEST(switch_works_on_the_anthropic_route_stream_and_non_stream) {
  Fixture f;
  auto r = http_request(f.port, "POST", "/v1/messages", anthropic_body("abl"));
  ASSERT_EQ(r.status_code, 200);
  ASSERT_EQ(anthropic_text_of(r), std::string("ABL-ANSWER"));
  auto j = JsonValue::parse(r.body);
  ASSERT_EQ(j.value().find("model")->as_string(), std::string("abl"));

  auto s = http_request(f.port, "POST", "/v1/messages", anthropic_body("third", "hi", true));
  ASSERT_EQ(s.status_code, 200);
  ASSERT_EQ(streamed_text(s.body), std::string("THIRD-ANSWER"));
  ASSERT_EQ(f.engine->loaded_model_path(), std::string(kThird));

  auto o = f.chat("base", "hi", /*stream=*/true);
  ASSERT_EQ(o.status_code, 200);
  ASSERT_EQ(streamed_text(o.body), std::string("BASE-ANSWER"));
  ASSERT_EQ(f.engine->loaded_model_path(), std::string(kBase));
}

ARCJET_TEST(switch_unknown_missing_and_empty_model_names_never_swap) {
  Fixture f;
  ASSERT_EQ(content_of(f.chat("abl")), std::string("ABL-ANSWER"));
  const uint64_t loads = f.engine->load_calls();
  const uint64_t unloads = f.engine->unload_calls();
  // Claude Code sends other names for side requests (a "haiku" model): served by what is loaded.
  for (const char* name : {"gpt-4", "claude-haiku-4-5", "ABL", "base ", ""}) {
    auto r = f.chat(name);
    ASSERT_EQ(r.status_code, 200);
    ASSERT_EQ(content_of(r), std::string("ABL-ANSWER"));
  }
  auto an = http_request(f.port, "POST", "/v1/messages", anthropic_body("claude-haiku-4-5"));
  ASSERT_EQ(anthropic_text_of(an), std::string("ABL-ANSWER"));
  ASSERT_EQ(f.engine->load_calls(), loads);
  ASSERT_EQ(f.engine->unload_calls(), unloads);

  // The unknown name is echoed back, like before; a request without a model reports the loaded one.
  auto j = JsonValue::parse(f.chat("gpt-4").body);
  ASSERT_EQ(j.value().find("model")->as_string(), std::string("gpt-4"));
  auto k = JsonValue::parse(f.chat("").body);
  ASSERT_EQ(k.value().find("model")->as_string(), std::string("abl"));
}

ARCJET_TEST(switch_count_tokens_and_invalid_requests_never_swap) {
  Fixture f;
  auto c = http_request(f.port, "POST", "/v1/messages/count_tokens", anthropic_body("abl"));
  ASSERT_EQ(c.status_code, 200);
  auto bad = http_request(f.port, "POST", "/v1/chat/completions",
                          "{\"model\":\"abl\",\"messages\":[]}");
  ASSERT_EQ(bad.status_code, 400);
  auto bad2 = http_request(f.port, "POST", "/v1/messages", "{\"model\":\"abl\"}");
  ASSERT_EQ(bad2.status_code, 400);
  ASSERT_EQ(f.engine->unload_calls(), uint64_t(0));
  ASSERT_EQ(f.engine->loaded_model_path(), std::string(kBase));
}

ARCJET_TEST(switch_health_reports_models_swaps_and_memory) {
  Fixture f;
  f.engine->set_mock_resident_bytes(3ULL * 1024 * 1024 * 1024);
  int http = 0;
  auto m0 = health_models(f.port, &http);
  ASSERT_EQ(http, 200);
  ASSERT_EQ(m0.find("active")->as_string(), std::string("base"));
  ASSERT_TRUE(m0.find("switchable")->as_bool());
  ASSERT_EQ(m0.find("available")->as_array().size(), size_t(3));
  ASSERT_EQ(m0.find("swap_count")->as_int(), int64_t(0));
  ASSERT_TRUE(m0.find("last_swap")->is_null());

  ASSERT_EQ(content_of(f.chat("abl")), std::string("ABL-ANSWER"));
  auto m1 = health_models(f.port);
  ASSERT_EQ(m1.find("active")->as_string(), std::string("abl"));
  ASSERT_EQ(m1.find("swap_count")->as_int(), int64_t(1));
  ASSERT_EQ(m1.find("swap_failures")->as_int(), int64_t(0));
  ASSERT_FALSE(m1.find("swapping")->as_bool());
  const auto* ls = m1.find("last_swap");
  ASSERT_TRUE(ls != nullptr && ls->is_object());
  ASSERT_TRUE(ls->find("ok")->as_bool());
  ASSERT_EQ(ls->find("from")->as_string(), std::string("base"));
  ASSERT_EQ(ls->find("to")->as_string(), std::string("abl"));
  ASSERT_TRUE(ls->find("total_ms")->as_double() >= 0.0);
  ASSERT_EQ(ls->find("after_unload")->find("device_resident_bytes")->as_int(), int64_t(0));
  ASSERT_EQ(ls->find("after_load")->find("device_resident_bytes")->as_int(),
            int64_t(3LL * 1024 * 1024 * 1024));
  ASSERT_TRUE(ls->find("before")->find("mem_available_mib") != nullptr);

  auto h = JsonValue::parse(http_request(f.port, "GET", "/health").body);
  ASSERT_EQ(h.value().find("model")->as_string(), std::string("abl"));
  ASSERT_TRUE(h.value().find("process_rss_mib") != nullptr);
}

ARCJET_TEST(switch_single_model_server_behaves_as_before) {
  auto engine = std::make_shared<MockInferenceEngine>();
  ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.model_id = "only-model";
  HttpServer srv(cfg, BpeTokenizer::create_qwen4_byte_fallback(), engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();
  auto models = JsonValue::parse(http_request(port, "GET", "/v1/models").body);
  ASSERT_EQ(models.value().find("data")->as_array().size(), size_t(1));
  auto r = http_request(port, "POST", "/v1/chat/completions", chat_body("anything"));
  ASSERT_EQ(r.status_code, 200);
  ASSERT_EQ(engine->unload_calls(), uint64_t(0));
  ASSERT_EQ(engine->load_calls(), uint64_t(0));
  auto m = health_models(port);
  ASSERT_FALSE(m.find("switchable")->as_bool());
  ASSERT_EQ(health_status(port), std::string("ready"));
  srv.stop();
}

ARCJET_TEST(switch_unreadable_target_is_a_503_and_the_running_model_keeps_serving) {
  Fixture f;
  f.engine->fail_validate_for_path(kAbl);
  auto r = f.chat("abl");
  ASSERT_EQ(r.status_code, 503);
  auto j = JsonValue::parse(r.body);
  ASSERT_EQ(j.value().find("error")->find("code")->as_string(), std::string("model_unavailable"));
  ASSERT_TRUE(r.body.find("abl") != std::string::npos);
  ASSERT_EQ(f.engine->unload_calls(), uint64_t(0));
  ASSERT_EQ(content_of(f.chat("base")), std::string("BASE-ANSWER"));
  auto m = health_models(f.port);
  ASSERT_EQ(m.find("active")->as_string(), std::string("base"));
  ASSERT_EQ(m.find("swap_failures")->as_int(), int64_t(1));
  ASSERT_TRUE(m.find("last_error")->as_string().find("abl") != std::string::npos);
  // Anthropic shape of the same error
  auto a = http_request(f.port, "POST", "/v1/messages", anthropic_body("abl"));
  ASSERT_EQ(a.status_code, 503);
  ASSERT_EQ(JsonValue::parse(a.body).value().find("type")->as_string(), std::string("error"));
}

ARCJET_TEST(switch_failed_load_restores_the_previous_model_and_the_next_request_works) {
  Fixture f;
  f.engine->fail_load_for_path(kAbl);
  auto r = f.chat("abl");
  ASSERT_EQ(r.status_code, 503);
  ASSERT_TRUE(r.body.find("loaded again") != std::string::npos);
  ASSERT_EQ(content_of(f.chat("base")), std::string("BASE-ANSWER"));
  ASSERT_EQ(f.engine->loaded_model_path(), std::string(kBase));
  ASSERT_EQ(health_status(f.port), std::string("ready"));
  ASSERT_EQ(f.engine->load_while_loaded_violations(), uint64_t(0));
  ASSERT_EQ(f.engine->served_while_unloaded(), uint64_t(0));
}

ARCJET_TEST(switch_when_nothing_could_be_loaded_health_says_so_and_the_next_request_recovers) {
  Fixture f;
  f.engine->fail_load_for_path(kAbl);
  f.engine->fail_load_for_path(kBase);
  auto r = f.chat("abl");
  ASSERT_EQ(r.status_code, 503);
  int http = 0;
  ASSERT_EQ(health_status(f.port, &http), std::string("model_unavailable"));
  ASSERT_EQ(http, 503);
  f.engine->clear_failures();
  // Any request (even an unknown model name) brings the default model back.
  auto ok = f.chat("whatever");
  ASSERT_EQ(ok.status_code, 200);
  ASSERT_EQ(content_of(ok), std::string("BASE-ANSWER"));
  ASSERT_EQ(health_status(f.port), std::string("ready"));
  ASSERT_EQ(f.engine->served_while_unloaded(), uint64_t(0));
}

ARCJET_TEST(switch_health_stays_200_and_says_swapping_while_a_model_loads) {
  Fixture f;
  f.engine->set_load_delay_ms(600);
  std::thread t([&] { (void)f.chat("abl"); });
  bool saw = false;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (std::chrono::steady_clock::now() < deadline) {
    int http = 0;
    const std::string st = health_status(f.port, &http);
    if (st == "swapping_model") {
      ASSERT_EQ(http, 200);  // the container healthcheck (curl -f) must not fail during a swap
      auto m = health_models(f.port);
      ASSERT_TRUE(m.find("swapping")->as_bool());
      ASSERT_EQ(m.find("swapping_to")->as_string(), std::string("abl"));
      saw = true;
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  t.join();
  ASSERT_TRUE(saw);
  ASSERT_EQ(health_status(f.port), std::string("ready"));
}

ARCJET_TEST(switch_in_flight_request_finishes_before_the_swap_starts) {
  Fixture f;
  f.engine->set_scripted_tokens_for_model(kBase, script_for(std::string(40, 'x')));
  f.engine->set_step_delay_ms(15);  // ~600 ms of decoding
  f.engine->clear_events();
  HttpResponse a;
  std::thread ta([&] { a = f.chat("base", "long one"); });
  std::this_thread::sleep_for(std::chrono::milliseconds(150));
  HttpResponse b;
  std::thread tb([&] { b = f.chat("abl", "other"); });
  ta.join();
  tb.join();
  ASSERT_EQ(a.status_code, 200);
  ASSERT_EQ(content_of(a), std::string(40, 'x'));  // complete, not cut off by the swap
  ASSERT_EQ(content_of(b), std::string("ABL-ANSWER"));
  const auto ev = f.engine->events();
  size_t first_complete = ev.size(), unload = ev.size();
  for (size_t i = 0; i < ev.size(); ++i) {
    if (ev[i] == "complete" && first_complete == ev.size()) first_complete = i;
    if (ev[i] == "unload" && unload == ev.size()) unload = i;
  }
  ASSERT_TRUE(first_complete < unload);
  ASSERT_EQ(f.engine->overlap_violations(), uint64_t(0));
}

ARCJET_TEST(switch_queued_requests_of_both_models_are_served_in_arrival_order_by_their_own_model) {
  Fixture f;
  f.engine->set_load_delay_ms(300);
  struct Job {
    std::string model;
    HttpResponse resp;
    std::thread th;
  };
  std::vector<std::unique_ptr<Job>> jobs;
  for (const char* m : {"abl", "base", "abl", "third", "base"}) {
    auto j = std::make_unique<Job>();
    j->model = m;
    Job* raw = j.get();
    raw->th = std::thread([&f, raw] { raw->resp = f.chat(raw->model, "q"); });
    jobs.push_back(std::move(j));
    std::this_thread::sleep_for(std::chrono::milliseconds(80));  // fixed arrival order
  }
  for (auto& j : jobs) j->th.join();
  const std::vector<std::string> want = {"ABL-ANSWER", "BASE-ANSWER", "ABL-ANSWER", "THIRD-ANSWER",
                                         "BASE-ANSWER"};
  for (size_t i = 0; i < jobs.size(); ++i) {
    ASSERT_EQ(jobs[i]->resp.status_code, 200);
    ASSERT_EQ(content_of(jobs[i]->resp), want[i]);
  }
  ASSERT_EQ(f.engine->load_while_loaded_violations(), uint64_t(0));
  ASSERT_EQ(f.engine->overlap_violations(), uint64_t(0));
  ASSERT_EQ(f.engine->served_while_unloaded(), uint64_t(0));
  ASSERT_EQ(health_models(f.port).find("swap_count")->as_int(), int64_t(5));
}

ARCJET_TEST(switch_many_concurrent_clients_never_overlap_on_the_engine) {
  Fixture f;
  f.engine->set_load_delay_ms(5);
  f.engine->set_unload_delay_ms(5);
  std::atomic<int> bad{0};
  std::vector<std::thread> ts;
  const char* names[] = {"base", "abl", "third"};
  const char* want[] = {"BASE-ANSWER", "ABL-ANSWER", "THIRD-ANSWER"};
  for (int i = 0; i < 18; ++i) {
    ts.emplace_back([&, i] {
      const int k = i % 3;
      auto r = (i % 2 == 0) ? f.chat(names[k], "p" + std::to_string(i))
                            : http_request(f.port, "POST", "/v1/messages",
                                           anthropic_body(names[k], "p" + std::to_string(i)));
      const std::string got = (i % 2 == 0) ? content_of(r) : anthropic_text_of(r);
      if (r.status_code != 200 || got != want[k]) bad.fetch_add(1);
    });
  }
  for (auto& t : ts) t.join();
  ASSERT_EQ(bad.load(), 0);
  ASSERT_EQ(f.engine->overlap_violations(), uint64_t(0));
  ASSERT_EQ(f.engine->load_while_loaded_violations(), uint64_t(0));
  ASSERT_EQ(f.engine->served_while_unloaded(), uint64_t(0));
}

ARCJET_TEST(switch_a_client_that_left_while_queued_costs_no_swap) {
  Fixture f;
  f.engine->set_scripted_tokens_for_model(kBase, script_for(std::string(30, 'x')));
  f.engine->set_step_delay_ms(15);
  HttpResponse a;
  std::thread ta([&] { a = f.chat("base", "long one"); });
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  // A second client asks for another model, then gives up while queued behind the first request.
  int fd = connect_localhost(f.port);
  ASSERT_TRUE(fd >= 0);
  ASSERT_TRUE(send_request(fd, f.port, "POST", "/v1/chat/completions", chat_body("abl", "x", true)));
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  ::close(fd);
  ta.join();
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  ASSERT_EQ(content_of(a), std::string(30, 'x'));
  ASSERT_EQ(f.engine->unload_calls(), uint64_t(0));
  ASSERT_EQ(f.engine->loaded_model_path(), std::string(kBase));
  ASSERT_EQ(health_models(f.port).find("swap_count")->as_int(), int64_t(0));
}

ARCJET_TEST(switch_slow_swap_keeps_an_openai_stream_alive_and_sends_one_head) {
  Fixture f(/*keepalive_ms=*/40);
  f.engine->set_load_delay_ms(400);
  auto r = f.chat("abl", "hi", /*stream=*/true);
  ASSERT_EQ(r.status_code, 200);
  ASSERT_EQ(count_of(r.raw, "HTTP/1.1 200 OK"), size_t(1));  // one head: one writer on the socket
  ASSERT_EQ(streamed_text(r.body), std::string("ABL-ANSWER"));
  const size_t content_pos = r.body.find("\"content\":\"A\"");  // first content token
  ASSERT_TRUE(content_pos != std::string::npos);
  // The request's own keepalive (ticket 24: role + empty content) kept the stream alive: the role
  // chunk first, then at least two empty-content frames before the first content chunk.
  const std::string before = r.body.substr(0, content_pos);
  ASSERT_TRUE(before.find("\"role\":\"assistant\"") != std::string::npos);
  ASSERT_TRUE(count_of(before, "\"content\":\"\"") >= 2);
  ASSERT_TRUE(r.body.find("[DONE]") != std::string::npos);
  ASSERT_EQ(f.engine->loaded_model_path(), std::string(kAbl));
}

ARCJET_TEST(switch_slow_swap_keeps_an_anthropic_stream_alive_with_pings_before_message_start) {
  Fixture f(/*keepalive_ms=*/40);
  f.engine->set_load_delay_ms(400);
  auto r = http_request(f.port, "POST", "/v1/messages", anthropic_body("abl", "hi", true));
  ASSERT_EQ(r.status_code, 200);
  ASSERT_EQ(count_of(r.raw, "HTTP/1.1 200 OK"), size_t(1));
  const size_t start = r.body.find("event: message_start");
  ASSERT_TRUE(start != std::string::npos);
  ASSERT_TRUE(count_of(r.body.substr(0, start), "event: ping") >= 2);
  ASSERT_EQ(streamed_text(r.body), std::string("ABL-ANSWER"));
  ASSERT_TRUE(r.body.find("event: message_stop") != std::string::npos);
}

ARCJET_TEST(switch_fast_swap_sends_exactly_the_bytes_a_request_without_swap_sends) {
  Fixture f(/*keepalive_ms=*/5000);
  auto swapped = f.chat("abl", "hi", true);   // swap, well inside one keepalive interval
  auto plain = f.chat("abl", "hi", true);     // no swap
  ASSERT_EQ(swapped.status_code, 200);
  ASSERT_EQ(count_of(swapped.raw, "\"delta\":{}"), count_of(plain.raw, "\"delta\":{}"));
  ASSERT_EQ(count_of(swapped.raw, "HTTP/1.1 200 OK"), size_t(1));
  ASSERT_EQ(count_of(swapped.raw, "\"role\":\"assistant\""), size_t(1));
  auto asw = http_request(f.port, "POST", "/v1/messages", anthropic_body("third", "hi", true));
  const size_t asw_start = asw.body.find("event: message_start");
  ASSERT_TRUE(asw_start != std::string::npos);
  ASSERT_EQ(count_of(asw.body.substr(0, asw_start), "event: ping"), size_t(0));
  ASSERT_EQ(streamed_text(asw.body), std::string("THIRD-ANSWER"));
}

ARCJET_TEST(switch_failed_swap_after_the_stream_was_committed_ends_with_an_error_event) {
  Fixture f(/*keepalive_ms=*/30);
  f.engine->set_load_delay_ms(300);
  f.engine->fail_load_for_path(kAbl);
  auto r = f.chat("abl", "hi", true);
  ASSERT_EQ(r.status_code, 200);  // the head was already committed by the keepalive
  ASSERT_TRUE(r.body.find("\"error\"") != std::string::npos);
  ASSERT_TRUE(r.body.find("model_unavailable") != std::string::npos);
  ASSERT_TRUE(r.body.find("[DONE]") != std::string::npos);
  auto a = http_request(f.port, "POST", "/v1/messages", anthropic_body("abl", "hi", true));
  ASSERT_TRUE(a.body.find("event: error") != std::string::npos);
  ASSERT_EQ(content_of(f.chat("base")), std::string("BASE-ANSWER"));
}

ARCJET_TEST(switch_admin_model_shows_swaps_and_validates) {
  Fixture f;
  auto g = http_request(f.port, "GET", "/admin/model");
  ASSERT_EQ(g.status_code, 200);
  ASSERT_EQ(JsonValue::parse(g.body).value().find("active")->as_string(), std::string("base"));

  auto p = f.admin_swap("abl");
  ASSERT_EQ(p.status_code, 200);
  auto pj = JsonValue::parse(p.body);
  ASSERT_TRUE(pj.value().find("ok")->as_bool());
  ASSERT_EQ(pj.value().find("model")->as_string(), std::string("abl"));
  ASSERT_TRUE(pj.value().find("swap")->find("swapped")->as_bool());
  ASSERT_EQ(f.engine->loaded_model_path(), std::string(kAbl));
  // a request that names the loaded model costs nothing now
  const uint64_t loads = f.engine->load_calls();
  ASSERT_EQ(content_of(f.chat("abl")), std::string("ABL-ANSWER"));
  ASSERT_EQ(f.engine->load_calls(), loads);

  auto same = f.admin_swap("abl");
  ASSERT_EQ(same.status_code, 200);
  ASSERT_FALSE(JsonValue::parse(same.body).value().find("swap")->find("swapped")->as_bool());

  auto unknown = f.admin_swap("nope");
  ASSERT_EQ(unknown.status_code, 404);
  ASSERT_TRUE(unknown.body.find("base, abl, third") != std::string::npos);
  ASSERT_EQ(http_request(f.port, "POST", "/admin/model", "{}").status_code, 400);
  ASSERT_EQ(http_request(f.port, "POST", "/admin/model", "not json").status_code, 400);
  ASSERT_EQ(http_request(f.port, "PUT", "/admin/model", "{}").status_code, 405);

  f.engine->fail_load_for_path(kThird);
  auto bad = f.admin_swap("third");
  ASSERT_EQ(bad.status_code, 503);
  ASSERT_FALSE(JsonValue::parse(bad.body).value().find("ok")->as_bool());
  ASSERT_EQ(f.engine->loaded_model_path(), std::string(kAbl));  // restored
}

ARCJET_TEST(switch_ram_prefix_state_is_dropped_by_a_swap) {
  // No SSD tier: only RAM state exists. No warm-up either, so a leftover would not be overwritten.
  Fixture f(/*keepalive_ms=*/5000, /*three_models=*/true, /*ssd_tier=*/false, /*warmup_tokens=*/0);
  const std::string prompt = "a fairly long shared prompt prefix for the prefix cache to match";
  (void)f.chat("base", prompt);
  auto warm = f.chat("base", prompt);
  ASSERT_TRUE(cached_tokens_of(warm) > 0);  // RAM hit without a swap
  ASSERT_EQ(f.admin_swap("abl").status_code, 200);
  ASSERT_EQ(f.admin_swap("base").status_code, 200);
  auto after = f.chat("base", prompt);
  ASSERT_EQ(cached_tokens_of(after), int64_t(0));  // the RAM checkpoint went with the unloaded model
}

ARCJET_TEST(switch_ssd_entries_never_cross_models_but_survive_for_their_own_model) {
  Fixture f(/*keepalive_ms=*/5000, /*three_models=*/true, /*ssd_tier=*/true);
  const std::string prompt = "a fairly long shared prompt prefix for the prefix cache to match";
  (void)f.chat("base", prompt);  // base's entry now exists
  ASSERT_TRUE(f.engine->ssd_prompt_tokens_for_model(kBase) > 0);
  ASSERT_EQ(f.engine->ssd_prompt_tokens_for_model(kAbl), uint64_t(0));

  auto on_abl = f.chat("abl", prompt);
  ASSERT_EQ(content_of(on_abl), std::string("ABL-ANSWER"));
  ASSERT_EQ(cached_tokens_of(on_abl), int64_t(0));  // base's entry must not serve abl
  ASSERT_TRUE(f.engine->ssd_prompt_tokens_for_model(kAbl) > 0);

  auto back = f.chat("base", prompt);
  ASSERT_EQ(content_of(back), std::string("BASE-ANSWER"));
  ASSERT_TRUE(cached_tokens_of(back) > 0);  // base's own entry survived the round trip
}

ARCJET_TEST(switch_last_request_numbers_are_not_carried_over_to_the_new_model) {
  Fixture f;
  (void)f.chat("base");
  auto h = JsonValue::parse(http_request(f.port, "GET", "/health").body);
  ASSERT_TRUE(h.value().find("last_request")->find("valid")->as_bool());
  ASSERT_EQ(f.admin_swap("abl").status_code, 200);
  auto h2 = JsonValue::parse(http_request(f.port, "GET", "/health").body);
  ASSERT_FALSE(h2.value().find("last_request")->find("valid")->as_bool());
}


// `main()` order: the server is built and started (warming up), THEN the first model is loaded, THEN the
// warm-up runs. State captured at construction must not go stale.
namespace {
struct MainOrderServer {
  std::shared_ptr<MockInferenceEngine> engine = std::make_shared<MockInferenceEngine>();
  std::unique_ptr<HttpServer> srv;
  ServerConfig cfg;
  uint16_t port = 0;
  MainOrderServer() {
    engine->set_scripted_tokens_for_model(kBase, script_for("BASE-ANSWER"));
    engine->set_scripted_tokens_for_model(kAbl, script_for("ABL-ANSWER"));
    engine->set_mock_resident_bytes(5ULL << 30);
    if (!engine->unload().ok()) std::abort();  // nothing loaded yet, like a fresh process
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.model_id = "base";
    cfg.load_options.model_path = kBase;
    cfg.warmup_tokens = 16;
    cfg.start_ready = false;
    auto reg = ModelRegistry::build("base", kBase, {std::string("abl=") + kAbl}, "");
    if (!reg.ok()) std::abort();
    cfg.models = reg.value();
    srv = std::make_unique<HttpServer>(cfg, BpeTokenizer::create_qwen4_byte_fallback(), engine);
    if (!srv->start().ok()) std::abort();
    port = srv->bound_port();
  }
  void load_default_model() {
    if (!engine->load(cfg.load_options).ok()) std::abort();
  }
  ~MainOrderServer() { srv->stop(); }
};
}  // namespace

ARCJET_TEST(switch_health_device_bytes_show_the_model_loaded_after_the_server_was_built_with_warmup) {
  MainOrderServer m;
  ASSERT_EQ(health_models(m.port).find("device_resident_bytes")->as_int(), int64_t(0));
  m.load_default_model();
  ASSERT_TRUE(m.srv->warmup_engine(16, 2).ok());
  ASSERT_EQ(health_status(m.port), std::string("ready"));
  ASSERT_EQ(health_models(m.port).find("device_resident_bytes")->as_int(), int64_t(5LL << 30));
}

ARCJET_TEST(switch_health_device_bytes_show_the_model_loaded_after_the_server_was_built_no_warmup) {
  MainOrderServer m;
  m.load_default_model();
  m.srv->refresh_snapshots();  // what main() does when the warm-up is skipped
  m.srv->set_ready(true);
  ASSERT_EQ(health_models(m.port).find("device_resident_bytes")->as_int(), int64_t(5LL << 30));
}

ARCJET_TEST(switch_is_refused_while_the_server_is_still_warming_up) {
  MainOrderServer m;
  m.load_default_model();  // loaded, but the warm-up has not run: not ready
  const uint64_t unloads = m.engine->unload_calls();
  const uint64_t loads = m.engine->load_calls();
  auto r = http_request(m.port, "POST", "/v1/chat/completions", chat_body("abl"));
  ASSERT_EQ(r.status_code, 503);
  ASSERT_TRUE(r.body.find("warming_up") != std::string::npos);
  auto a = http_request(m.port, "POST", "/v1/messages", anthropic_body("abl"));
  ASSERT_EQ(a.status_code, 503);
  auto p = http_request(m.port, "POST", "/admin/model", "{\"model\":\"abl\"}");
  ASSERT_EQ(p.status_code, 503);
  ASSERT_EQ(http_request(m.port, "GET", "/admin/model").status_code, 200);  // looking is allowed
  ASSERT_EQ(m.engine->unload_calls(), unloads);                              // nothing was swapped
  ASSERT_EQ(m.engine->load_calls(), loads);
  ASSERT_TRUE(m.srv->warmup_engine(16, 2).ok());
  ASSERT_EQ(content_of(http_request(m.port, "POST", "/v1/chat/completions", chat_body("abl"))),
            std::string("ABL-ANSWER"));
}

// ---------------------------------------------------------------------------------------------
// Standards review M1 (permanent regression): a request that names NO model must be answered by the
// model that is loaded when it RUNS. The name used to be filled in when the request was parsed, so a
// nameless request queued behind a swap carried the OLD model's name and swapped the server back.
// ---------------------------------------------------------------------------------------------

ARCJET_TEST(switch_nameless_request_queued_behind_a_swap_does_not_swap_back_openai) {
  Fixture f;
  f.engine->set_scripted_tokens_for_model(kBase, script_for(std::string(30, 'x')));
  f.engine->set_step_delay_ms(15);
  HttpResponse r1, r2, r3;
  std::thread t1([&] { r1 = f.chat("base", "long one"); });  // holds the engine
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  std::thread t2([&] { r2 = f.chat("abl", "switch please"); });  // queues: needs a swap
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  std::thread t3([&] { r3 = f.chat("", "no model named"); });  // parsed while `base` is still loaded
  t1.join();
  t2.join();
  t3.join();
  ASSERT_EQ(content_of(r1), std::string(30, 'x'));
  ASSERT_EQ(content_of(r2), std::string("ABL-ANSWER"));
  ASSERT_EQ(content_of(r3), std::string("ABL-ANSWER"));
  ASSERT_EQ(health_models(f.port).find("swap_count")->as_int(), int64_t(1));
  ASSERT_EQ(f.engine->unload_calls(), uint64_t(1));
  ASSERT_EQ(f.engine->loaded_model_path(), std::string(kAbl));
}

ARCJET_TEST(switch_nameless_request_queued_behind_a_swap_does_not_swap_back_anthropic) {
  Fixture f;
  f.engine->set_scripted_tokens_for_model(kBase, script_for(std::string(30, 'x')));
  f.engine->set_step_delay_ms(15);
  HttpResponse r1, r2, r3;
  std::thread t1([&] {
    r1 = http_request(f.port, "POST", "/v1/messages", anthropic_body("base", "long one"));
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  std::thread t2([&] {
    r2 = http_request(f.port, "POST", "/v1/messages", anthropic_body("abl", "switch please"));
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  std::thread t3([&] {
    r3 = http_request(f.port, "POST", "/v1/messages", anthropic_body("", "no model named"));
  });
  t1.join();
  t2.join();
  t3.join();
  ASSERT_EQ(anthropic_text_of(r1), std::string(30, 'x'));
  ASSERT_EQ(anthropic_text_of(r2), std::string("ABL-ANSWER"));
  ASSERT_EQ(anthropic_text_of(r3), std::string("ABL-ANSWER"));
  ASSERT_EQ(health_models(f.port).find("swap_count")->as_int(), int64_t(1));
  ASSERT_EQ(f.engine->unload_calls(), uint64_t(1));
  ASSERT_EQ(f.engine->loaded_model_path(), std::string(kAbl));
}

// ---------------------------------------------------------------------------------------------
// Spec review S1: names are matched without regard to case (apps and gateways that normalise ids).
// ---------------------------------------------------------------------------------------------

ARCJET_TEST(switch_model_names_match_without_regard_to_case) {
  Fixture f;
  auto r = f.chat("ABL");
  ASSERT_EQ(content_of(r), std::string("ABL-ANSWER"));
  ASSERT_EQ(f.engine->loaded_model_path(), std::string(kAbl));
  ASSERT_EQ(health_models(f.port).find("swap_count")->as_int(), int64_t(1));
  // The answer echoes what the client sent (clients may compare it); the header names the real model.
  ASSERT_EQ(JsonValue::parse(r.body).value().find("model")->as_string(), std::string("ABL"));
  ASSERT_EQ(header_value(r, "X-ARCJet-Model"), std::string("abl"));
  auto a = http_request(f.port, "POST", "/v1/messages", anthropic_body("BaSe"));
  ASSERT_EQ(anthropic_text_of(a), std::string("BASE-ANSWER"));
  ASSERT_EQ(f.engine->loaded_model_path(), std::string(kBase));
  // Case-insensitive is not "any prefix": a typo is still an unknown name.
  const uint64_t unloads = f.engine->unload_calls();
  ASSERT_EQ(content_of(f.chat("abll")), std::string("BASE-ANSWER"));
  ASSERT_EQ(f.engine->unload_calls(), unloads);
}

// ---------------------------------------------------------------------------------------------
// Spec review S2: "served by the other model" is visible.
// ---------------------------------------------------------------------------------------------

ARCJET_TEST(switch_answers_name_the_model_that_really_answered) {
  Fixture f;
  auto base = f.chat("base");
  ASSERT_EQ(header_value(base, "X-ARCJet-Model"), std::string("base"));
  ASSERT_EQ(content_of(f.chat("abl")), std::string("ABL-ANSWER"));
  // An unknown name is echoed (unchanged behaviour) but the header tells who answered.
  auto unk = f.chat("claude-haiku-4-5");
  ASSERT_EQ(JsonValue::parse(unk.body).value().find("model")->as_string(),
            std::string("claude-haiku-4-5"));
  ASSERT_EQ(header_value(unk, "X-ARCJet-Model"), std::string("abl"));
  // Nameless: header present on both routes, JSON and streamed.
  ASSERT_EQ(header_value(f.chat(""), "X-ARCJet-Model"), std::string("abl"));
  auto an = http_request(f.port, "POST", "/v1/messages", anthropic_body("claude-haiku-4-5"));
  ASSERT_EQ(header_value(an, "X-ARCJet-Model"), std::string("abl"));
  ASSERT_EQ(header_value(f.chat("claude-haiku-4-5", "hi", true), "X-ARCJet-Model"), std::string("abl"));
  ASSERT_EQ(header_value(http_request(f.port, "POST", "/v1/messages",
                                      anthropic_body("claude-haiku-4-5", "hi", true)),
                         "X-ARCJet-Model"),
            std::string("abl"));
}

ARCJET_TEST(switch_health_counts_requests_that_named_an_unknown_model) {
  Fixture f;
  const JsonValue h0 = health_models(f.port);
  const JsonValue* u0 = h0.find("unknown_name_requests");
  ASSERT_TRUE(u0 != nullptr);
  ASSERT_EQ(u0->find("count")->as_int(), int64_t(0));
  ASSERT_EQ(content_of(f.chat("abl")), std::string("ABL-ANSWER"));
  ASSERT_EQ(content_of(f.chat("")), std::string("ABL-ANSWER"));          // nameless: not an unknown name
  ASSERT_EQ(content_of(f.chat("ABL")), std::string("ABL-ANSWER"));       // a registered name
  ASSERT_EQ(content_of(f.chat("qwen4-abliterted")), std::string("ABL-ANSWER"));  // a typo
  auto an = http_request(f.port, "POST", "/v1/messages", anthropic_body("claude-haiku-4-5"));
  ASSERT_EQ(anthropic_text_of(an), std::string("ABL-ANSWER"));
  http_request(f.port, "POST", "/v1/messages/count_tokens", anthropic_body("another-unknown"));
  const JsonValue h1 = health_models(f.port);
  const JsonValue* u1 = h1.find("unknown_name_requests");
  ASSERT_TRUE(u1 != nullptr);
  ASSERT_EQ(u1->find("count")->as_int(), int64_t(2));  // count_tokens answers with no model: not counted
  ASSERT_EQ(u1->find("last_name")->as_string(), std::string("claude-haiku-4-5"));
  ASSERT_EQ(u1->find("served_by")->as_string(), std::string("abl"));
  ASSERT_EQ(health_models(f.port).find("swap_count")->as_int(), int64_t(1));  // none of them swapped
}

// A swap drops the engine's cached prefix, so the prefix-match telemetry must forget the earlier
// requests too (T24's tracker is merged with T31's swap here): the first request on the new model
// reports "no_history", never a match against the other model's conversation.
ARCJET_TEST(switch_prefix_match_telemetry_starts_over_after_a_swap) {
  Fixture f;
  auto reason_of = [](const HttpResponse& r) {
    auto j = JsonValue::parse(r.body);
    return j.value().find("timings")->find("prefix_match_reason")->as_string();
  };
  const std::string prompt = "Please summarise the following long enough prompt for the tracker";
  ASSERT_EQ(reason_of(f.chat("base", prompt)), std::string("no_history"));
  ASSERT_EQ(reason_of(f.chat("base", prompt)), std::string("identical_prompt"));  // same model: a retry
  ASSERT_EQ(reason_of(f.chat("abl", prompt)), std::string("no_history"));  // swapped: nothing to match
  ASSERT_EQ(reason_of(f.chat("abl", prompt)), std::string("identical_prompt"));
}

// ---------------------------------------------------------------------------------------------
// Spec review S6: an alias whose file is dead is reported at start-up, not when somebody picks it.
// ---------------------------------------------------------------------------------------------

ARCJET_TEST(switch_alias_check_reports_dead_files_in_health_and_touches_nothing) {
  Fixture f;
  JsonValue before = health_models(f.port);
  ASSERT_EQ(before.find("alias_problems")->as_array().size(), size_t(0));  // not checked yet: nothing known
  f.engine->fail_validate_for_path(kAbl);
  f.srv->check_model_aliases();
  const JsonValue h = health_models(f.port);
  const auto& problems = h.find("alias_problems")->as_array();
  ASSERT_EQ(problems.size(), size_t(1));
  ASSERT_EQ(problems[0].find("name")->as_string(), std::string("abl"));
  ASSERT_EQ(problems[0].find("path")->as_string(), std::string(kAbl));
  ASSERT_TRUE(!problems[0].find("error")->as_string().empty());
  // Nothing was unloaded or swapped by the check, and the model list still shows every alias.
  ASSERT_EQ(f.engine->unload_calls(), uint64_t(0));
  ASSERT_EQ(h.find("swap_count")->as_int(), int64_t(0));
  ASSERT_EQ(h.find("available")->as_array().size(), size_t(3));
  // The alias really does fail when chosen (503), and the loaded model keeps serving.
  ASSERT_EQ(f.chat("abl").status_code, 503);
  ASSERT_EQ(content_of(f.chat("base")), std::string("BASE-ANSWER"));
  // Fixed file + a new check: the problem list empties.
  f.engine->clear_failures();
  f.srv->check_model_aliases();
  ASSERT_EQ(health_models(f.port).find("alias_problems")->as_array().size(), size_t(0));
}

// ---------------------------------------------------------------------------------------------
// Spec review S7: GET /v1/models/{id}.
// ---------------------------------------------------------------------------------------------

ARCJET_TEST(switch_v1_models_by_id_returns_every_registered_model) {
  Fixture f;
  for (const char* id : {"base", "abl", "third", "ABL"}) {
    auto r = http_request(f.port, "GET", std::string("/v1/models/") + id);
    ASSERT_EQ(r.status_code, 200);
    auto j = JsonValue::parse(r.body);
    ASSERT_TRUE(j.ok());
    ASSERT_EQ(j.value().find("object")->as_string(), std::string("model"));  // OpenAI
    ASSERT_EQ(j.value().find("type")->as_string(), std::string("model"));    // Anthropic
    ASSERT_TRUE(j.value().find("display_name") != nullptr);
  }
  ASSERT_EQ(JsonValue::parse(http_request(f.port, "GET", "/v1/models/ABL").body).value()
                .find("id")->as_string(),
            std::string("abl"));  // the registered spelling
  auto missing = http_request(f.port, "GET", "/v1/models/gpt-4");
  ASSERT_EQ(missing.status_code, 404);
  // Looking a model up never loads it.
  ASSERT_EQ(f.engine->unload_calls(), uint64_t(0));
}

// ---------------------------------------------------------------------------------------------
// Spec S3 / one writer per socket: a streaming request that waits for the engine, then for a swap,
// then for a slow prefill is kept alive by ONE helper across all three phases. Byte level: exactly one
// response head, every block of the stream is a complete well-formed frame, and frames arrived in
// every phase (counted from the timing of the three delays, with margin for a loaded machine).
// ---------------------------------------------------------------------------------------------

namespace {

// Splits an SSE body into blocks (separated by a blank line) and checks each is one well-formed
// frame. OpenAI: `data: {json}` or `data: [DONE]`. Anthropic: `event: X\ndata: {json}`.
bool every_frame_is_well_formed(const std::string& body, bool anthropic, size_t* frames) {
  size_t pos = 0;
  *frames = 0;
  while (pos < body.size()) {
    const size_t end = body.find("\n\n", pos);
    if (end == std::string::npos) return false;  // an incomplete last frame
    const std::string block = body.substr(pos, end - pos);
    pos = end + 2;
    std::string data = block;
    if (anthropic) {
      if (block.rfind("event: ", 0) != 0) return false;
      const size_t d = block.find("\ndata: ");
      if (d == std::string::npos) return false;
      data = block.substr(d + 1);
    }
    if (data.rfind("data: ", 0) != 0) return false;
    const std::string payload = data.substr(6);
    if (payload != "[DONE]" && !JsonValue::parse(payload).ok()) return false;
    ++*frames;
  }
  return true;
}

}  // namespace

ARCJET_TEST(switch_one_keepalive_covers_queue_swap_and_prefill_openai) {
  Fixture f(/*keepalive_ms=*/40);
  f.engine->set_scripted_tokens_for_model(kBase, script_for(std::string(20, 'x')));
  f.engine->set_step_delay_ms(20);      // the first request holds the engine for about 400 ms
  f.engine->set_load_delay_ms(300);     // then the swap takes about 300 ms
  f.engine->set_prefill_delay_ms(200);  // and the prefill about 200 ms (the warm-up prefill included)
  HttpResponse first;
  std::thread t1([&] { first = f.chat("base", "holds the engine"); });
  std::this_thread::sleep_for(std::chrono::milliseconds(80));
  auto r = f.chat("abl", "hi", /*stream=*/true);
  t1.join();
  ASSERT_EQ(r.status_code, 200);
  ASSERT_EQ(count_of(r.raw, "HTTP/1.1 "), size_t(1));  // one response head: one writer on the socket
  ASSERT_EQ(header_value(r, "X-ARCJet-Model"), std::string("abl"));
  size_t frames = 0;
  ASSERT_TRUE(every_frame_is_well_formed(r.body, /*anthropic=*/false, &frames));
  ASSERT_EQ(streamed_text(r.body), std::string("ABL-ANSWER"));
  const size_t content_pos = r.body.find("\"content\":\"A\"");
  ASSERT_TRUE(content_pos != std::string::npos);
  // About 700 ms of waiting at 40 ms per frame is ~17 frames; require well under that.
  ASSERT_TRUE(count_of(r.body.substr(0, content_pos), "\"content\":\"\"") >= 8);
  ASSERT_EQ(health_models(f.port).find("swap_count")->as_int(), int64_t(1));
}

ARCJET_TEST(switch_one_keepalive_covers_queue_swap_and_prefill_anthropic) {
  Fixture f(/*keepalive_ms=*/40);
  f.engine->set_scripted_tokens_for_model(kBase, script_for(std::string(20, 'x')));
  f.engine->set_step_delay_ms(20);
  f.engine->set_load_delay_ms(300);
  f.engine->set_prefill_delay_ms(200);
  HttpResponse first;
  std::thread t1([&] { first = f.chat("base", "holds the engine"); });
  std::this_thread::sleep_for(std::chrono::milliseconds(80));
  auto r = http_request(f.port, "POST", "/v1/messages", anthropic_body("abl", "hi", true));
  t1.join();
  ASSERT_EQ(r.status_code, 200);
  ASSERT_EQ(count_of(r.raw, "HTTP/1.1 "), size_t(1));
  ASSERT_EQ(header_value(r, "X-ARCJet-Model"), std::string("abl"));
  size_t frames = 0;
  ASSERT_TRUE(every_frame_is_well_formed(r.body, /*anthropic=*/true, &frames));
  ASSERT_EQ(streamed_text(r.body), std::string("ABL-ANSWER"));
  const size_t start = r.body.find("event: message_start");
  ASSERT_TRUE(start != std::string::npos);
  ASSERT_TRUE(count_of(r.body.substr(0, start), "event: ping") >= 8);
  ASSERT_EQ(health_models(f.port).find("swap_count")->as_int(), int64_t(1));
}

// A streaming request whose swap FAILS after the keepalive already committed the response must end
// with a well-formed error frame (the 200 head is out), never a second head or a bare 503.
ARCJET_TEST(switch_failed_swap_behind_an_early_committed_stream_ends_with_one_error_frame) {
  Fixture f(/*keepalive_ms=*/40);
  f.engine->set_scripted_tokens_for_model(kBase, script_for(std::string(20, 'x')));
  f.engine->set_step_delay_ms(20);
  f.engine->fail_load_for_path(kAbl);
  f.engine->set_load_delay_ms(100);
  HttpResponse first;
  std::thread t1([&] { first = f.chat("base", "holds the engine"); });
  std::this_thread::sleep_for(std::chrono::milliseconds(80));
  auto r = f.chat("abl", "hi", /*stream=*/true);
  t1.join();
  ASSERT_EQ(r.status_code, 200);
  ASSERT_EQ(count_of(r.raw, "HTTP/1.1 "), size_t(1));
  size_t frames = 0;
  ASSERT_TRUE(every_frame_is_well_formed(r.body, /*anthropic=*/false, &frames));
  ASSERT_TRUE(r.body.find("model_unavailable") != std::string::npos);
  ASSERT_TRUE(r.body.find("[DONE]") != std::string::npos);
  // The previous model was restored and serves the next request.
  ASSERT_EQ(content_of(f.chat("base")), std::string(20, 'x'));
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
