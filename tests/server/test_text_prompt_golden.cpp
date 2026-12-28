// V07: a request without a picture must reach the engine exactly as it did before pictures existed:
// the same calls, prompt tokens, checkpoint hints and answer budget.
//
// fixtures/text_requests.golden           ARCJET_OFFICIAL_PROMPT=0. Written by the server of commit
//                                         a0dc993, the last one without picture requests: never rewritten.
// fixtures/text_requests_official.golden  the default prompt (T08; its text is compared with the model's
//                                         own encoder in test_official_prompt.cpp). Rewrite, only when the
//                                         template changes on purpose: ARCJET_WRITE_GOLDEN=1.

#include "http_server.h"
#include "http_test_client.h"
#include "json.h"
#include "mock_engine.h"
#include "test_harness.h"

#include <cstdlib>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

using arcjet::Result;
using arcjet::server::HttpServer;
using arcjet::server::MockInferenceEngine;
using arcjet::server::ServerConfig;

namespace {

/// Writes down every engine call a request makes, with its arguments.
class RecordingEngine final : public MockInferenceEngine {
 public:
  Result<void> activate_sequence(uint64_t) override {
    note("activate");
    return Result<void>::Ok();
  }
  void end_sequence(uint64_t) override { note("end"); }
  void set_next_request_context_cap(uint32_t cap) override { note("cap " + std::to_string(cap)); }
  Result<void> prefill_cached_with_budget(const std::vector<uint32_t>& tokens,
                                          const std::vector<uint32_t>& hints,
                                          uint32_t budget) override {
    std::ostringstream o;
    o << "prefill budget=" << budget << " hints=";
    for (uint32_t h : hints) o << h << ' ';
    o << "tokens=";
    for (uint32_t t : tokens) o << t << ' ';
    note(o.str());
    return MockInferenceEngine::prefill_cached_with_budget(tokens, hints, budget);
  }
  void on_request_complete() override {
    note("complete");
    MockInferenceEngine::on_request_complete();
  }
  std::string take() {
    std::lock_guard<std::mutex> lk(m_);
    std::string s;
    s.swap(log_);
    return s;
  }

 private:
  void note(const std::string& s) {
    std::lock_guard<std::mutex> lk(m_);
    log_ += "  " + s + "\n";
  }
  std::mutex m_;
  std::string log_;
};

struct Case {
  const char* name;
  const char* path;
  const char* body;
};

const Case kCases[] = {
    {"openai_plain", "/v1/chat/completions",
     R"({"messages":[{"role":"user","content":"hello"}],"max_tokens":16})"},
    {"openai_parts_system_multi_turn", "/v1/chat/completions",
     R"({"messages":[{"role":"system","content":"Be brief."},
        {"role":"user","content":[{"type":"text","text":"one "},{"type":"text","text":"two"}]},
        {"role":"assistant","content":"ok","reasoning_content":"think"},
        {"role":"user","content":"typed <|image_pad|> <|vision_start|> <|im_end|> <think>"}],
        "reasoning_effort":"off","max_tokens":64})"},
    {"openai_tools", "/v1/chat/completions",
     R"({"messages":[{"role":"user","content":"look"},
        {"role":"assistant","content":null,"tool_calls":[
          {"id":"b","type":"function","function":{"name":"shot","arguments":"{\"n\":1}"}},
          {"id":"a","type":"function","function":{"name":"read","arguments":"{\"p\":\"x\"}"}}]},
        {"role":"tool","tool_call_id":"a","content":"file text"},
        {"role":"tool","tool_call_id":"b","content":[{"type":"text","text":"shot text"}]}],
        "tools":[{"type":"function","function":{"name":"shot","description":"d","parameters":{"type":"object","properties":{"n":{"type":"integer"}}}}},
                 {"type":"function","function":{"name":"read","parameters":{"type":"object"}}}],
        "max_tokens":100})"},
    {"anthropic_plain", "/v1/messages",
     R"({"messages":[{"role":"user","content":"hello"}],"max_tokens":16})"},
    {"anthropic_cache_control_tool_result", "/v1/messages",
     R"({"system":[{"type":"text","text":"sys one"},{"type":"text","text":" two","cache_control":{"type":"ephemeral"}}],
        "tools":[{"name":"shot","description":"d","input_schema":{"type":"object","properties":{}},"cache_control":{"type":"ephemeral"}}],
        "messages":[
        {"role":"user","content":[{"type":"text","text":"part a","cache_control":{"type":"ephemeral"}},{"type":"text","text":" part b"}]},
        {"role":"assistant","content":[{"type":"thinking","thinking":"hm","signature":""},{"type":"text","text":"t"},{"type":"tool_use","id":"u1","name":"shot","input":{}}]},
        {"role":"user","content":[{"type":"tool_result","tool_use_id":"u1","content":[{"type":"text","text":"typed <|image_pad|>"}],"cache_control":{"type":"ephemeral"}},{"type":"text","text":"and?"}]}],
        "max_tokens":2048})"},
    {"anthropic_cap_suffix", "/v1/messages",
     R"({"model":"Qwen4-35B-A3B:200k","messages":[{"role":"user","content":"hi"}],"max_tokens":8,"thinking":{"type":"disabled"}})"},
};

std::string run_all_cases() {
  auto engine = std::make_shared<RecordingEngine>();
  ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  HttpServer srv(cfg, arcjet_test::make_media_tokenizer(), engine);
  ASSERT_TRUE(srv.start().ok());
  std::string out;
  for (const Case& c : kCases) {
    (void)engine->take();
    const auto r = arcjet_test::http_post(srv.bound_port(), c.path, c.body);
    ASSERT_EQ(r.status, 200);
    out += std::string("== ") + c.name + "\n";
    // The reply is on the wire before the end-of-request calls: wait for the last one.
    std::string calls;
    for (int i = 0; i < 2000 && calls.find("  end\n") == std::string::npos; ++i) {
      calls += engine->take();
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    out += calls;
    if (std::string(c.path) == "/v1/messages") {
      out += "  count " + arcjet_test::http_post(srv.bound_port(), "/v1/messages/count_tokens", c.body).body + "\n";
    }
  }
  out += "== models\n  " + arcjet_test::http_get(srv.bound_port(), "/v1/models").body + "\n  " +
         arcjet_test::http_get(srv.bound_port(), "/v1/models/Qwen4-35B-A3B").body + "\n";
  srv.stop();
  return out;
}

}  // namespace

std::string fixture(const char* name) {
  return std::string(ARCJET_SOURCE_DIR) + "/tests/server/fixtures/" + name;
}

void compare_with(const std::string& path, const std::string& got) {
  std::ifstream in(path, std::ios::binary);
  std::stringstream want;
  want << in.rdbuf();
  ASSERT_TRUE(!want.str().empty());
  ASSERT_TRUE(got == want.str());
}

ARCJET_TEST(v07_text_requests_reach_the_engine_unchanged) {
  setenv("ARCJET_OFFICIAL_PROMPT", "0", 1);
  const std::string got = run_all_cases();
  unsetenv("ARCJET_OFFICIAL_PROMPT");
  compare_with(fixture("text_requests.golden"), got);
}

ARCJET_TEST(v07_text_requests_with_the_official_prompt) {
  unsetenv("ARCJET_OFFICIAL_PROMPT");
  const std::string got = run_all_cases();
  const std::string path = fixture("text_requests_official.golden");
  if (std::getenv("ARCJET_WRITE_GOLDEN") != nullptr) {
    std::ofstream(path, std::ios::binary) << got;
    return;
  }
  compare_with(path, got);
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
