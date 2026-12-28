// Ticket 02 (v1.6): turn-boundary prefix continuity planning, burst-accurate solo EMA,
// non-blocking scheduler turns under a stalled streaming sink, /health TTFT phase breakdown,
// and the container-only io_uring seccomp profile.
#include "arcjet/engine_iface.h"
#include "arcjet/types.h"
#include "engine_scheduler.h"
#include "http_server.h"
#include "json.h"
#include "mock_engine.h"
#include "test_harness.h"
#include "tokenizer.h"
#ifdef ARCJET_HAS_QWEN4_ENGINE
#include "mtp_runner.h"
#include "prefix_disk_cache.h"
#include <filesystem>
#endif

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef ARCJET_HAS_QWEN4_ENGINE
#include "prefix_plan.h"
#include "slot_pool.h"
#endif

using arcjet::EngineStats;
using arcjet::InferenceEngine;
using arcjet::Qwen4Config;
using arcjet::Result;
using arcjet::server::BatchDecodePolicy;
using arcjet::server::BpeTokenizer;
using arcjet::server::EngineScheduler;
using arcjet::server::HttpServer;
using arcjet::server::JsonValue;
using arcjet::server::MockInferenceEngine;
using arcjet::server::ServerConfig;
using Clock = std::chrono::steady_clock;

namespace {

int connect_localhost(uint16_t port, int rcvbuf = 0) {
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return -1;
  if (rcvbuf > 0) {
    (void)::setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &rcvbuf, sizeof(rcvbuf));
  }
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

HttpResponse read_http_response(int fd) {
  HttpResponse resp;
  std::string raw;
  char buf[4096];
  while (true) {
    ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n <= 0) break;
    raw.append(buf, static_cast<size_t>(n));
  }
  auto hdr_end = raw.find("\r\n\r\n");
  if (hdr_end == std::string::npos) return resp;
  resp.headers = raw.substr(0, hdr_end);
  resp.body = raw.substr(hdr_end + 4);
  auto sp1 = resp.headers.find(' ');
  if (sp1 != std::string::npos) {
    resp.status_code = std::atoi(resp.headers.c_str() + sp1 + 1);
  }
  return resp;
}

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
  const std::string raw_req = req.str();
  size_t sent = 0;
  while (sent < raw_req.size()) {
    ssize_t n = ::send(fd, raw_req.data() + sent, raw_req.size() - sent, 0);
    if (n <= 0) break;
    sent += static_cast<size_t>(n);
  }
  HttpResponse r = read_http_response(fd);
  ::close(fd);
  return r;
}

BpeTokenizer make_test_tokenizer() { return BpeTokenizer::create_qwen4_byte_fallback(); }

/// Concurrent fake engine with instant decode: lets a long streaming request fill a stalled client's
/// socket while a second request must still get its own turns.
class SinkTestEngine final : public InferenceEngine {
 public:
  std::atomic<uint64_t> decode_calls{0};
  std::atomic<uint64_t> prefills{0};
  uint32_t prefill_continue_ms = 0u;
  uint32_t decode_ms = 0u;

  Result<void> load(const arcjet::LoadOptions&) override { return Result<void>::Ok(); }
  Result<void> prefill(const std::vector<uint32_t>&) override { return Result<void>::Ok(); }
  void reset() override {}
  EngineStats stats() const override { return EngineStats{}; }
  uint32_t max_concurrent_sequences() const override { return 4u; }
  uint32_t max_batch_decode_size() const override { return 1u; }
  Result<void> activate_sequence(uint64_t seq) override {
    std::lock_guard<std::mutex> lk(mu_);
    cur_ = seq;
    return Result<void>::Ok();
  }
  void end_sequence(uint64_t seq) override {
    std::lock_guard<std::mutex> lk(mu_);
    ctx_.erase(seq);
  }
  Result<uint32_t> prefill_begin(const std::vector<uint32_t>& tokens,
                                 const std::vector<uint32_t>&,
                                 uint32_t) override {
    prefills.fetch_add(1);
    std::lock_guard<std::mutex> lk(mu_);
    ctx_[cur_] = tokens.size();
    return Result<uint32_t>::Ok(static_cast<uint32_t>(tokens.size()));
  }
  Result<uint32_t> prefill_continue() override {
    if (prefill_continue_ms > 0u) {
      std::this_thread::sleep_for(std::chrono::milliseconds(prefill_continue_ms));
    }
    return Result<uint32_t>::Ok(0u);
  }
  uint32_t prefill_chunk_tokens() const override { return 1024u; }
  Result<uint32_t> decode_step(const arcjet::GenerationRequest&) override {
    decode_calls.fetch_add(1);
    if (decode_ms > 0u) std::this_thread::sleep_for(std::chrono::milliseconds(decode_ms));
    return Result<uint32_t>::Ok(static_cast<uint32_t>('a'));
  }
  void on_request_complete() override {}

 private:
  mutable std::mutex mu_;
  uint64_t cur_ = 0u;
  std::map<uint64_t, size_t> ctx_;
};

/// Models a solo MTP engine: after the first sampled token each decode_step is either a slow GPU
/// verify that queues 3 host-buffered verified tokens, or a fast host drain of one of them. If the
/// server releases its scheduler turn mid-burst, a concurrent request activates/decodes on another
/// sequence while \`pending_burst_tokens\` is still non-zero and the violation counter increments.
class BurstInterleaveTestEngine final : public InferenceEngine {
 public:
  std::atomic<uint64_t> violations{0};
  std::atomic<uint64_t> verify_steps{0};

  Result<void> load(const arcjet::LoadOptions&) override { return Result<void>::Ok(); }
  Result<void> prefill(const std::vector<uint32_t>&) override { return Result<void>::Ok(); }
  void reset() override {}
  EngineStats stats() const override { return EngineStats{}; }
  uint32_t max_concurrent_sequences() const override { return 4u; }
  uint32_t max_batch_decode_size() const override { return 1u; }

  Result<void> activate_sequence(uint64_t seq) override {
    std::lock_guard<std::mutex> lk(mu_);
    if (pending_owner_ != 0u && seq != pending_owner_) violations.fetch_add(1);
    cur_ = seq;
    if (seqs_.find(seq) == seqs_.end()) seqs_[seq] = Seq{};
    return Result<void>::Ok();
  }
  void end_sequence(uint64_t seq) override {
    std::lock_guard<std::mutex> lk(mu_);
    seqs_.erase(seq);
    if (cur_ == seq) cur_ = 0u;
  }
  Result<uint32_t> prefill_begin(const std::vector<uint32_t>& tokens,
                                 const std::vector<uint32_t>&, uint32_t) override {
    std::lock_guard<std::mutex> lk(mu_);
    seqs_[cur_] = Seq{};
    return Result<uint32_t>::Ok(static_cast<uint32_t>(tokens.size()));
  }
  Result<uint32_t> prefill_continue() override { return Result<uint32_t>::Ok(0u); }
  uint32_t prefill_chunk_tokens() const override { return 1024u; }
  uint32_t pending_burst_tokens(uint64_t seq_id) const override {
    std::lock_guard<std::mutex> lk(mu_);
    return (seq_id != 0u && seq_id == pending_owner_) ? pending_left_ : 0u;
  }
  Result<uint32_t> decode_step(const arcjet::GenerationRequest&) override {
    uint64_t seq = 0u;
    {
      std::lock_guard<std::mutex> lk(mu_);
      seq = cur_;
      if (pending_owner_ != 0u && seq != pending_owner_) violations.fetch_add(1);
      auto it = seqs_.find(seq);
      if (it == seqs_.end()) {
        return Result<uint32_t>::Err(arcjet::ErrorCode::INTERNAL_ERROR, "no sequence");
      }
      Seq& st = it->second;
      if (pending_owner_ == seq && pending_left_ > 0u) {
        --pending_left_;
        if (pending_left_ == 0u) pending_owner_ = 0u;
        return Result<uint32_t>::Ok(static_cast<uint32_t>('0' + st.emitted++));
      }
      if (st.phase == 0) {
        st.phase = 1;
        return Result<uint32_t>::Ok(static_cast<uint32_t>('a' + st.emitted++));
      }
    }
    // Slow GPU verify (~35 ms): returns token 0 and queues 3 verified host-drain tokens.
    std::this_thread::sleep_for(std::chrono::milliseconds(35));
    verify_steps.fetch_add(1);
    std::lock_guard<std::mutex> lk(mu_);
    if (pending_owner_ != 0u && seq != pending_owner_) violations.fetch_add(1);
    auto it = seqs_.find(seq);
    if (it == seqs_.end()) {
      return Result<uint32_t>::Err(arcjet::ErrorCode::INTERNAL_ERROR, "no sequence");
    }
    Seq& st = it->second;
    pending_owner_ = seq;
    pending_left_ = 3u;
    st.phase = 2;
    return Result<uint32_t>::Ok(static_cast<uint32_t>('A' + st.emitted++));
  }
  void on_request_complete() override {
    std::lock_guard<std::mutex> lk(mu_);
    if (pending_owner_ == cur_) {
      pending_owner_ = 0u;
      pending_left_ = 0u;
    }
  }

 private:
  struct Seq {
    int phase = 0;
    int emitted = 0;
  };
  mutable std::mutex mu_;
  uint64_t cur_ = 0u;
  uint64_t pending_owner_ = 0u;
  uint32_t pending_left_ = 0u;
  std::map<uint64_t, Seq> seqs_;
};

}  // namespace

ARCJET_TEST(v16_burst_aware_solo_ema_accuracy_and_swap_preservation) {
  BatchDecodePolicy::Config cfg;
  cfg.probe_interval = 48u;
  BatchDecodePolicy p(cfg);

  // Simulate two solo MTP bursts at 294K-context verify cost: each GPU step takes 200 ms and
  // returns 1 token, then 3 buffered tokens drain at <= 2 ms each. The old observe_solo flushed at
  // 120 ms on the first token (1/200 = 5 tok/s) and ignored the drains. Burst-accurate accounting
  // measures 4 tokens / 200.06 ms = ~20 tok/s.
  p.observe_solo(1u, 200.0, 1u);
  p.observe_solo(1u, 0.02, 1u);
  p.observe_solo(1u, 0.02, 1u);
  p.observe_solo(1u, 0.02, 1u);
  p.observe_solo(1u, 200.0, 1u);  // closes the first complete burst, opens the second
  const double one_burst_tok_s = p.stats().solo_tok_s;
  ASSERT_TRUE(one_burst_tok_s > 19.0 && one_burst_tok_s < 21.0);

  p.observe_solo(1u, 0.02, 1u);
  p.observe_solo(1u, 0.02, 1u);
  p.observe_solo(1u, 0.02, 1u);
  p.observe_solo(1u, 200.0, 1u);
  const double two_burst_tok_s = p.stats().solo_tok_s;
  ASSERT_TRUE(two_burst_tok_s > 19.0 && two_burst_tok_s < 21.0);

  // Non-MTP solo steps (one token per 40 ms wall) still measure ~25 tok/s.
  BatchDecodePolicy q(cfg);
  for (int i = 0; i < 6; ++i) q.observe_solo(1u, 40.0, 1u);
  ASSERT_TRUE(q.stats().solo_tok_s > 24.5 && q.stats().solo_tok_s < 25.5);

  // Model swap: solo EMA is re-seeded, batch EMAs are preserved instead of zeroed.
  EngineScheduler s(EngineScheduler::Config{});
  s.set_batch_enabled(true);
  for (int i = 0; i < 3; ++i) s.observe_solo_decode(4u, 80.0, false, 1u);
  ASSERT_TRUE(s.stats().policy_solo_tok_s > 0.0);
  s.reset_policy_preserving_batch();
  ASSERT_EQ(s.stats().policy_solo_tok_s, 0.0);
  BatchDecodePolicy pol(cfg);
  pol.observe_batch(2u, 85.0, 5u);
  pol.observe_solo(4u, 80.0, 1u);
  pol.observe_solo(4u, 80.0, 1u);
  ASSERT_TRUE(pol.stats().batch_tok_s[2] > 58.7 && pol.stats().batch_tok_s[2] < 59.0);
  pol.reset_solo_ema();
  ASSERT_EQ(pol.stats().solo_tok_s, 0.0);
  ASSERT_TRUE(pol.stats().batch_tok_s[2] > 58.7 && pol.stats().batch_tok_s[2] < 59.0);
}

ARCJET_TEST(v16_stalled_streaming_client_does_not_hold_scheduler_turn) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<SinkTestEngine>();
  ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.model_id = "Qwen4-35B-A3B";
  cfg.dtype = "mock-fast";
  cfg.context_len = 524288;
  cfg.max_active_requests = 4;
  cfg.batch_decode_enabled = false;
  cfg.decode_slice_ms = 50;
  HttpServer srv(cfg, tok, engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();

  // Client A: streaming request with a tiny receive buffer that never reads.
  const int fd_a = connect_localhost(port, /*rcvbuf=*/1024);
  ASSERT_TRUE(fd_a >= 0);
  std::string body_a =
      "{\"model\":\"Qwen4-35B-A3B\",\"stream\":true,\"max_tokens\":20000,"
      "\"messages\":[{\"role\":\"user\",\"content\":\"long answer please \"}]}";
  std::ostringstream req_a;
  req_a << "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
        << "Content-Type: application/json\r\nContent-Length: " << body_a.size()
        << "\r\nConnection: close\r\n\r\n" << body_a;
  const std::string raw_a = req_a.str();
  size_t sent = 0;
  while (sent < raw_a.size()) {
    ssize_t n = ::send(fd_a, raw_a.data() + sent, raw_a.size() - sent, 0);
    if (n <= 0) break;
    sent += static_cast<size_t>(n);
  }

  // Wait until A's handler is stuck in send (decode call count stops growing) or 2 s.
  uint64_t last_calls = 0;
  int stable_ticks = 0;
  bool stalled = false;
  for (int i = 0; i < 200; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    const uint64_t calls = engine->decode_calls.load();
    if (calls > 100 && calls == last_calls) {
      if (++stable_ticks >= 10) {
        stalled = true;
        break;
      }
    } else {
      stable_ticks = 0;
    }
    last_calls = calls;
  }
  ASSERT_TRUE(stalled);

  // Client B: short non-streaming request must complete promptly while A is still stalled.
  std::atomic<bool> b_done{false};
  std::atomic<bool> b_ok{false};
  std::thread b_thread([&] {
    const std::string body_b =
        "{\"model\":\"Qwen4-35B-A3B\",\"stream\":false,\"max_tokens\":3,"
        "\"messages\":[{\"role\":\"user\",\"content\":\"short\"}]}";
    const HttpResponse r = http_request(port, "POST", "/v1/chat/completions", body_b);
    b_ok.store(r.status_code == 200 && r.body.find("\"content\"") != std::string::npos);
    b_done.store(true);
  });
  const auto deadline = Clock::now() + std::chrono::milliseconds(1500);
  while (!b_done.load() && Clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  const bool completed_in_time = b_done.load();
  if (!completed_in_time) {
    ::close(fd_a);  // unblock A so the server can drain and the test can join
  }
  b_thread.join();
  if (completed_in_time) ::close(fd_a);
  ASSERT_TRUE(completed_in_time);
  ASSERT_TRUE(b_ok.load());
  srv.stop();
}

ARCJET_TEST(v16_health_reports_ttft_phase_breakdown) {
  auto tok = make_test_tokenizer();
  // This engine performs its prompt work in prefill_continue (like the real Qwen4 engine), so
  // prefill_ms is measured separately from bind_ms.
  auto engine = std::make_shared<SinkTestEngine>();
  engine->prefill_continue_ms = 15u;
  ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.model_id = "Qwen4-35B-A3B";
  cfg.dtype = "mock";
  cfg.context_len = 32768;
  HttpServer srv(cfg, tok, engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();

  const std::string body =
      "{\"model\":\"Qwen4-35B-A3B\",\"stream\":false,\"max_tokens\":4,"
      "\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}]}";
  const HttpResponse r = http_request(port, "POST", "/v1/chat/completions", body);
  ASSERT_EQ(r.status_code, 200);

  const HttpResponse h = http_request(port, "GET", "/health");
  ASSERT_EQ(h.status_code, 200);
  auto parsed = JsonValue::parse(h.body);
  ASSERT_TRUE(parsed.ok());
  const auto* last = parsed.value().find("last_request");
  ASSERT_TRUE(last != nullptr);
  ASSERT_TRUE(last->find("valid")->as_bool());
  const char* fields[] = {"parse_ms", "render_ms", "tokenize_ms", "queue_wait_ms",
                          "bind_ms",  "prefill_ms", "first_token_ms"};
  for (const char* f : fields) {
    const auto* v = last->find(f);
    ASSERT_TRUE(v != nullptr);
    ASSERT_TRUE(v->is_number());
    ASSERT_TRUE(v->as_double() >= 0.0 && std::isfinite(v->as_double()));
  }
  ASSERT_TRUE(last->find("prefill_ms")->as_double() >= 10.0);
  const auto* bd = last->find("ttft_breakdown");
  ASSERT_TRUE(bd != nullptr && bd->is_object());
  for (const char* f : fields) ASSERT_TRUE(bd->find(f) != nullptr);
  ASSERT_EQ(bd->find("prefill_ms")->as_double(), last->find("prefill_ms")->as_double());
  const double ttft = last->find("ttft_ms")->as_double();
  ASSERT_TRUE(ttft > 0.0);
  ASSERT_TRUE(last->find("parse_ms")->as_double() + last->find("render_ms")->as_double() +
                  last->find("tokenize_ms")->as_double() +
                  last->find("queue_wait_ms")->as_double() +
                  last->find("bind_ms")->as_double() +
                  last->find("prefill_ms")->as_double() +
                  last->find("first_token_ms")->as_double() <=
              ttft + 25.0);
  srv.stop();
}

ARCJET_TEST(v16_seccomp_iouring_profile_is_valid_container_profile) {
  const std::string path = std::string(ARCJET_SOURCE_DIR) + "/deploy/seccomp-iouring.json";
  std::ifstream in(path);
  ASSERT_TRUE(in.good());
  std::stringstream ss;
  ss << in.rdbuf();
  auto parsed = JsonValue::parse(ss.str());
  ASSERT_TRUE(parsed.ok());
  const auto& root = parsed.value();
  ASSERT_EQ(root.find("defaultAction")->as_string(), std::string("SCMP_ACT_ERRNO"));
  ASSERT_EQ(root.find("defaultErrnoRet")->as_int(), int64_t(1));
  const auto* arches = root.find("archMap");
  ASSERT_TRUE(arches && arches->is_array() && !arches->as_array().empty());
  bool x86_64 = false;
  for (const auto& a : arches->as_array()) {
    if (const auto* an = a.find("architecture"); an && an->is_string() &&
                                                    an->as_string() == "SCMP_ARCH_X86_64") {
      x86_64 = true;
    }
  }
  ASSERT_TRUE(x86_64);
  const auto* syscalls = root.find("syscalls");
  ASSERT_TRUE(syscalls && syscalls->is_array());
  bool setup = false, enter = false, reg = false, confined = true;
  for (const auto& sc : syscalls->as_array()) {
    const auto* action = sc.find("action");
    if (action && action->is_string() && action->as_string() == "SCMP_ACT_UNCONFINED") {
      confined = false;
    }
    const auto* names = sc.find("names");
    if (!names || !names->is_array()) continue;
    if (!action || !action->is_string() || action->as_string() != "SCMP_ACT_ALLOW") continue;
    for (const auto& n : names->as_array()) {
      if (n.as_string() == "io_uring_setup") setup = true;
      if (n.as_string() == "io_uring_enter") enter = true;
      if (n.as_string() == "io_uring_register") reg = true;
    }
  }
  ASSERT_TRUE(confined);
  ASSERT_TRUE(setup && enter && reg);

  // Compose wiring enables the container-local profile next to docker-compose.yml (deploy/), not
  // a host-specific absolute path.
  std::ifstream comp(std::string(ARCJET_SOURCE_DIR) + "/deploy/docker-compose.yml");
  ASSERT_TRUE(comp.good());
  std::stringstream cs;
  cs << comp.rdbuf();
  const std::string compose = cs.str();
  ASSERT_TRUE(compose.find("seccomp:./seccomp-iouring.json") != std::string::npos);
  ASSERT_TRUE(compose.find("seccomp:/") == std::string::npos);
  ASSERT_TRUE(compose.find("seccomp=unconfined") == std::string::npos);
}

ARCJET_TEST(v16_concurrent_peer_never_interleaves_mid_mtp_burst) {
  auto tok = make_test_tokenizer();
  auto engine = std::make_shared<BurstInterleaveTestEngine>();
  ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.model_id = "Qwen4-35B-A3B";
  cfg.dtype = "mock";
  cfg.context_len = 32768;
  cfg.max_active_requests = 4;
  cfg.batch_decode_enabled = false;
  cfg.decode_slice_ms = 400;
  HttpServer srv(cfg, tok, engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();

  std::atomic<int> status_a{0};
  std::atomic<int> status_b{0};
  std::thread ta([&] {
    const std::string body =
        "{\"model\":\"Qwen4-35B-A3B\",\"stream\":false,\"max_tokens\":12,"
        "\"messages\":[{\"role\":\"user\",\"content\":\"burst a\"}]}";
    status_a.store(http_request(port, "POST", "/v1/chat/completions", body).status_code);
  });
  // Let A reach its slow verify step and queue its 3-token burst, then start peer B.
  std::this_thread::sleep_for(std::chrono::milliseconds(15));
  std::thread tb([&] {
    const std::string body =
        "{\"model\":\"Qwen4-35B-A3B\",\"stream\":false,\"max_tokens\":4,"
        "\"messages\":[{\"role\":\"user\",\"content\":\"peer b\"}]}";
    status_b.store(http_request(port, "POST", "/v1/chat/completions", body).status_code);
  });
  ta.join();
  tb.join();
  ASSERT_EQ(status_a.load(), 200);
  ASSERT_EQ(status_b.load(), 200);
  ASSERT_TRUE(engine->verify_steps.load() >= 1u);
  ASSERT_EQ(engine->violations.load(), uint64_t(0));
  srv.stop();
}

ARCJET_TEST(v16_multiturn_chat_template_lcp_is_prev_prompt_plus_generated) {
  using arcjet::server::ChatMessage;
  using arcjet::server::ChatTemplate;
  using arcjet::server::ReasoningEffort;
  using arcjet::server::RenderOptions;
  auto tok = make_test_tokenizer();
  auto encode = [&](const std::vector<ChatMessage>& msgs, bool add_gen) {
    RenderOptions opts;
    opts.effort = ReasoningEffort::High;
    opts.add_generation_prompt = add_gen;
    auto rp = ChatTemplate::render_prompt(msgs, opts);
    ASSERT_TRUE(rp.ok());
    return tok.encode_prompt(rp.value().text, rp.value().literal_spans);
  };
  const ChatMessage u1{"user", "What is 2 plus 2?", ""};
  const ChatMessage a1{"assistant", "4", "Two plus two is four."};
  const ChatMessage u2{"user", "And times three?", ""};
  const auto p1 = encode({u1}, /*add_gen=*/true);
  const auto p2_full = encode({u1, a1, u2}, /*add_gen=*/true);
  ASSERT_TRUE(p2_full.size() > p1.size() + 2u);
  // Tokens generated in turn 1 (everything between prompt end and <|im_end|> inclusive).
  size_t im_end_pos = p1.size();
  while (im_end_pos < p2_full.size() && p2_full[im_end_pos] != Qwen4Config::im_end_token_id) {
    ++im_end_pos;
  }
  ASSERT_TRUE(im_end_pos < p2_full.size());
  ASSERT_TRUE(im_end_pos + 1u < p2_full.size());
  ASSERT_TRUE(p2_full[im_end_pos + 1u] != Qwen4Config::eos_token_id);
  std::vector<uint32_t> gen_imend(p2_full.begin() + static_cast<ptrdiff_t>(p1.size()),
                                  p2_full.begin() + static_cast<ptrdiff_t>(im_end_pos + 1u));
  ASSERT_EQ(gen_imend.back(), Qwen4Config::im_end_token_id);
  // Case 1: stop on <|im_end|> retains it in slot history -> Turn-2 LCP = prev_prompt + prev_gen.
  std::vector<uint32_t> hist_stop = p1;
  hist_stop.insert(hist_stop.end(), gen_imend.begin(), gen_imend.end());
  size_t lcp_stop = 0u;
  while (lcp_stop < hist_stop.size() && lcp_stop < p2_full.size() &&
         hist_stop[lcp_stop] == p2_full[lcp_stop]) {
    ++lcp_stop;
  }
  ASSERT_EQ(lcp_stop, static_cast<size_t>(p1.size() + gen_imend.size()));
  ASSERT_EQ(static_cast<uint64_t>(lcp_stop),
            static_cast<uint64_t>(p1.size()) + static_cast<uint64_t>(gen_imend.size()));
  // If the eos token were (wrongly) appended after <|im_end|>, LCP would stop one token short.
  std::vector<uint32_t> hist_bad_eos = hist_stop;
  hist_bad_eos.push_back(Qwen4Config::eos_token_id);
  size_t lcp_bad = 0u;
  while (lcp_bad < hist_bad_eos.size() && lcp_bad < p2_full.size() &&
         hist_bad_eos[lcp_bad] == p2_full[lcp_bad]) {
    ++lcp_bad;
  }
  ASSERT_EQ(lcp_bad, hist_stop.size());
  // Case 2: max_tokens mid-burst stops partway through the reply; planning rolls back the
  // unconsumed verified tail (non-stop tokens) so history ends at the emitted count and Turn-2
  // LCP still equals prev_prompt + prev_generated.
  const ChatMessage a1_partial{"assistant", "4", "Two plus"};
  const auto p2_partial = encode({u1, a1_partial, u2}, /*add_gen=*/true);
  size_t partial_im_end = p1.size();
  while (partial_im_end < p2_partial.size() &&
         p2_partial[partial_im_end] != Qwen4Config::im_end_token_id) {
    ++partial_im_end;
  }
  ASSERT_TRUE(partial_im_end < p2_partial.size());
  ASSERT_TRUE(partial_im_end > p1.size() + 2u);
  std::vector<uint32_t> gen_partial(p2_partial.begin() + static_cast<ptrdiff_t>(p1.size()),
                                    p2_partial.begin() + static_cast<ptrdiff_t>(partial_im_end));
  // A speculative verify committed gen_partial + two more (unconsumed) tokens; the server stopped
  // at max_tokens after emitting gen_partial, so the two trailing non-stop tokens must be dropped.
  std::vector<uint32_t> committed = p1;
  committed.insert(committed.end(), gen_partial.begin(), gen_partial.end());
  committed.push_back(777u);
  committed.push_back(778u);
  const auto trim_max = arcjet::models::qwen4::plan_unconsumed_tail_trim(
      committed, static_cast<uint32_t>(committed.size()), 2u,
      Qwen4Config::im_end_token_id, Qwen4Config::eos_token_id);
  ASSERT_EQ(trim_max.keep_len, static_cast<uint32_t>(p1.size() + gen_partial.size()));
  ASSERT_TRUE(!trim_max.kept_stop_token);
  std::vector<uint32_t> hist_max(committed.begin(),
                                 committed.begin() + static_cast<ptrdiff_t>(trim_max.keep_len));
  size_t lcp_max = 0u;
  while (lcp_max < hist_max.size() && lcp_max < p2_partial.size() &&
         hist_max[lcp_max] == p2_partial[lcp_max]) {
    ++lcp_max;
  }
  ASSERT_EQ(lcp_max, hist_max.size());
  ASSERT_EQ(lcp_max, static_cast<size_t>(p1.size() + gen_partial.size()));
}

#ifdef ARCJET_HAS_QWEN4_ENGINE
ARCJET_TEST(v16_rewind_committed_tail_never_runs_skipped_draft_upkeep) {
  using namespace arcjet::models::qwen4;
  // Ticket 02 cold-review fix: rewind_committed_tail re-commits an already-populated prefix
  // [0, pos0 + keep_n), so it must pass skipped_mtp_draft=false. With true, the planner schedules
  // prepend_prev_backbone_last over slot pos0 - 1 using the rejected tail's h_backbone_last.
  const bool skipped = rewind_committed_tail_skipped_mtp_draft();
  ASSERT_TRUE(!skipped);
  const auto p = plan_mtp_decode_kv_upkeep(/*prompt_kv_enabled=*/true, /*zero_hole_enabled=*/true,
                                           skipped, /*pos0=*/100u, /*M=*/4u,
                                           /*accepted_count=*/1u, /*old_mtp_seq=*/103u,
                                           /*max_seq_len=*/1024u);
  ASSERT_TRUE(!p.run);
  ASSERT_TRUE(!p.prepend_prev_backbone_last);
  ASSERT_TRUE(!p.zero_skipped_in_commit);
  const auto bad = plan_mtp_decode_kv_upkeep(true, true, /*skipped_mtp_draft=*/true, 100u, 4u, 1u,
                                             103u, 1024u);
  ASSERT_TRUE(bad.run);
  ASSERT_TRUE(bad.prepend_prev_backbone_last);
  ASSERT_EQ(bad.slot_lo, 99u);
}
ARCJET_TEST(v16_unaligned_ssd_pool_tail_is_excluded_from_block_hash) {
  namespace fs = std::filesystem;
  using arcjet::runtime::PrefixDiskCache;
  using arcjet::runtime::PrefixDiskCacheConfig;
  using arcjet::runtime::PrefixDiskSection;
  using arcjet::runtime::PrefixDiskSnapshot;
  using arcjet::runtime::PrefixDiskWriteJob;
  using namespace arcjet::models::qwen4;
  constexpr uint32_t kP = 301u;  // 75 complete pooled rows + 1 incomplete tail row
  {
    uint64_t off = 0u, len = 0u;
    ASSERT_TRUE(turn_boundary_incomplete_pool_row(kP, 16u, 76u, 4u, &off, &len));
    ASSERT_EQ(off, uint64_t(75u * 16u));
    ASSERT_EQ(len, uint64_t(16u));
    ASSERT_TRUE(!turn_boundary_incomplete_pool_row(300u, 16u, 75u, 4u, &off, &len));
    ASSERT_TRUE(!turn_boundary_incomplete_pool_row(kP, 16u, kP, 1u, &off, &len));
  }
  auto write_and_chain = [&](uint8_t stale_tail) {
    const fs::path dir =
        fs::temp_directory_path() /
        ("arcjet-v16-pool-hash-" + std::to_string(static_cast<long long>(::getpid())) + "-" +
         std::to_string(static_cast<int>(stale_tail)));
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    PrefixDiskCacheConfig cfg{};
    cfg.dir = dir.string();
    cfg.model_key = "qwen4-v16-pool-hash";
    cfg.cap_bytes = 1ULL << 30;
    cfg.min_free_bytes = 0;
    cfg.block_tokens = 64u;
    cfg.async_writer = false;
    cfg.enforce_mount_policy = false;
    cfg.direct_io = false;
    cfg.free_bytes_fn = [](const std::string&) { return uint64_t(1) << 50; };
    PrefixDiskCache cache;
    ASSERT_TRUE(cache.open(cfg).ok());
    PrefixDiskWriteJob job{};
    std::vector<uint32_t> tokens;
    for (uint32_t i = 0u; i < kP; ++i) tokens.push_back(100u + i);
    job.tokens = tokens;
    job.sections.push_back(PrefixDiskSection{8u, kP, 1u, false});
    job.sections.push_back(PrefixDiskSection{16u, 76u, 4u, false});
    const uint64_t kv_bytes = 8u * kP;
    const uint64_t pool_bytes = 16u * 76u;
    job.section_data.resize(static_cast<size_t>(kv_bytes + pool_bytes));
    for (uint64_t i = 0u; i < kv_bytes; ++i) {
      job.section_data[static_cast<size_t>(i)] = static_cast<uint8_t>((i * 7u) & 0xFFu);
    }
    for (uint64_t i = 0u; i < pool_bytes; ++i) {
      job.section_data[static_cast<size_t>(kv_bytes + i)] =
          static_cast<uint8_t>((i * 13u + 3u) & 0xFFu);
    }
    // The incomplete tail row differs between the two captures (stale VRAM bytes beyond P).
    std::fill(job.section_data.begin() + static_cast<ptrdiff_t>(kv_bytes + 75u * 16u),
              job.section_data.end(), stale_tail);
    uint64_t off = 0u;
    for (const auto& sct : job.sections) {
      const uint64_t n = sct.row_bytes * sct.rows;
      uint64_t zoff = 0u, zlen = 0u;
      if (turn_boundary_incomplete_pool_row(kP, sct.row_bytes, sct.rows, sct.tokens_per_row,
                                            &zoff, &zlen)) {
        ASSERT_TRUE(zoff + zlen <= n);
        std::memset(job.section_data.data() + static_cast<ptrdiff_t>(off + zoff), 0,
                    static_cast<size_t>(zlen));
      }
      off += n;
    }
    PrefixDiskSnapshot snap{};
    snap.pos = kP;
    snap.meta = {7u, 9u};
    snap.blob.assign(128u, 0x5Au);
    job.snapshots.push_back(std::move(snap));
    ASSERT_TRUE(cache.write(std::move(job)).ok());
    const auto m = cache.find_best(tokens, kP, 1u);
    ASSERT_TRUE(m.found);
    const auto chain = cache.chain_of(m);
    cache.close();
    fs::remove_all(dir, ec);
    return chain;
  };
  const auto chain_a = write_and_chain(0xAAu);
  const auto chain_b = write_and_chain(0x55u);
  ASSERT_TRUE(!chain_a.empty());
  ASSERT_EQ(chain_a.size(), chain_b.size());
  for (size_t i = 0u; i < chain_a.size(); ++i) ASSERT_EQ(chain_a[i], chain_b[i]);
}
ARCJET_TEST(v16_unaligned_eod_and_prethink_checkpoints_are_planned) {
  using namespace arcjet::models::qwen4;
  // 1. Exact unaligned turn-boundary checkpoint position (no 64-alignment floor).
  ASSERT_EQ(plan_turn_boundary_checkpoint_pos(1614u, 512u), 1614u);
  ASSERT_EQ(plan_turn_boundary_checkpoint_pos(1614u, 1614u), 0u);
  ASSERT_EQ(plan_turn_boundary_checkpoint_pos(500u, 512u), 0u);
  ASSERT_EQ(plan_turn_boundary_checkpoint_pos(48u, 0u), 48u);
  ASSERT_EQ(plan_turn_boundary_checkpoint_pos(0u, 0u), 0u);

  // 2. Unaligned end-of-decode checkpoint queryable by bind planner and preferred when exact.
  PrefixCheckpointCache cache;
  std::vector<uint32_t> hist;
  for (uint32_t i = 0u; i < 1614u; ++i) hist.push_back(1000u + i);
  PrefixCheckpoint cp{};
  cp.pos = 1614u;
  cp.tokens.assign(hist.begin(), hist.end());
  cp.dtype = CheckpointDType::Fp32;
  cp.recurrent_arena_host.assign(64u, 0u);
  cp.fp32_arena_bytes = 64u;
  cache.save(std::move(cp));
  ASSERT_EQ(cache.peek_best_pos(hist, 1614u, 64u), 0u);  // 64-aligned query ignores it
  ASSERT_EQ(cache.peek_best_pos(hist, 1614u, 1u), 1614u);

  std::vector<uint32_t> next = hist;
  for (uint32_t i = 0u; i < 128u; ++i) next.push_back(9000u + i);
  std::vector<SlotReuseView> views{
      {1, &hist, 1614u, 1500u, /*recurrent_live=*/false, 10u, /*busy=*/false}};
  auto d = plan_slot_reuse(views, next, static_cast<uint32_t>(next.size()) - 64u, 64u,
                           [](uint32_t) { return 512u; },
                           [&](uint32_t lcp) { return cache.peek_best_pos(next, lcp, 1u); });
  ASSERT_TRUE(d.action == SlotReuseAction::InPlace);
  ASSERT_EQ(d.reuse_pos, 1614u);
  ASSERT_TRUE(!d.live);

  // Exact shared prefix eod checkpoint wins even when the aligned checkpoint is only 32 away.
  auto d2 = plan_slot_reuse(views, next, static_cast<uint32_t>(next.size()) - 64u, 64u,
                            [](uint32_t) { return 1582u; },
                            [&](uint32_t lcp) { return cache.peek_best_pos(next, lcp, 1u); });
  ASSERT_EQ(d2.reuse_pos, 1614u);

  // 3. Pre-<think> boundary: prompt P unaligned, generated starts with <think>; client strips
  // reasoning and keeps </think>. Continuation shares exactly P tokens, so the pre-think
  // checkpoint at P (saved at prompt end) is the bind planner's reuse point.
  constexpr uint32_t kThinkOpen = 248068u;
  constexpr uint32_t kThinkClose = 248069u;
  constexpr uint32_t kImEnd = 248046u;
  std::vector<uint32_t> prompt;
  for (uint32_t i = 0u; i < 301u; ++i) prompt.push_back(3000u + i);
  std::vector<uint32_t> gen;
  gen.push_back(kThinkOpen);
  for (uint32_t i = 0u; i < 50u; ++i) gen.push_back(4000u + i);
  gen.push_back(kThinkClose);
  for (uint32_t i = 0u; i < 20u; ++i) gen.push_back(5000u + i);
  gen.push_back(kImEnd);
  std::vector<uint32_t> slot_hist = prompt;
  slot_hist.insert(slot_hist.end(), gen.begin(), gen.end());
  PrefixCheckpoint prethink{};
  prethink.pos = static_cast<uint32_t>(prompt.size());
  prethink.tokens = prompt;
  prethink.dtype = CheckpointDType::Fp32;
  prethink.recurrent_arena_host.assign(64u, 0u);
  prethink.fp32_arena_bytes = 64u;
  cache.save(std::move(prethink));
  std::vector<uint32_t> stripped = prompt;
  stripped.push_back(kThinkClose);
  for (uint32_t i = 0u; i < 20u; ++i) stripped.push_back(5000u + i);
  stripped.push_back(kImEnd);
  for (uint32_t i = 0u; i < 100u; ++i) stripped.push_back(6000u + i);  // next user turn (>64 suffix)
  std::vector<SlotReuseView> sviews{
      {2, &slot_hist, static_cast<uint32_t>(slot_hist.size()), 301u,
       /*recurrent_live=*/false, 11u, /*busy=*/false}};
  auto ds = plan_slot_reuse(sviews, stripped, static_cast<uint32_t>(stripped.size()) - 64u, 64u,
                            [](uint32_t) { return 256u; },
                            [&](uint32_t lcp) { return cache.peek_best_pos(stripped, lcp, 1u); });
  ASSERT_EQ(ds.reuse_pos, 301u);
  ASSERT_EQ(ds.lcp, 301u);

  // 4. Multi-turn continuation after a mid-burst stop: kept emitted boundary = prev_prompt +
  // prev_generated (unaligned 500) with the stop token retained at the boundary.
  constexpr uint32_t kImEndId = 248046u;
  constexpr uint32_t kEosId = 248044u;
  std::vector<uint32_t> h = {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 11u, kImEndId, 12u};
  // Calls occur with rollback=2 (as for emitted[0]==stop with 3 committed tokens): the token at
  // the requested boundary (index 10) is the stop token and must be retained.
  const auto trim = plan_unconsumed_tail_trim(h, static_cast<uint32_t>(h.size()), 2u, kImEndId,
                                              kEosId);
  ASSERT_EQ(trim.keep_len, 11u);
  ASSERT_EQ(trim.drop, 1u);  // drop only the token after the retained stop token
  ASSERT_TRUE(trim.kept_stop_token);
  ASSERT_TRUE(trim.needs_rewind);
  // Cancel/discard path with a non-stop tail trims exactly rollback tokens.
  std::vector<uint32_t> h2 = {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u};
  const auto trim2 =
      plan_unconsumed_tail_trim(h2, static_cast<uint32_t>(h2.size()), 1u, kImEndId, kEosId);
  ASSERT_EQ(trim2.keep_len, 9u);
  ASSERT_TRUE(!trim2.kept_stop_token);
  // Trimming exactly the retained final stop token is a no-op (never drop it).
  std::vector<uint32_t> h3 = {1u, 2u, 3u, kImEndId};
  const auto trim3 = plan_unconsumed_tail_trim(h3, static_cast<uint32_t>(h3.size()), 1u, kImEndId,
                                               kEosId);
  ASSERT_EQ(trim3.keep_len, 4u);
  ASSERT_EQ(trim3.drop, 0u);
  ASSERT_TRUE(!trim3.needs_rewind);

  // Only <|im_end|> is retained at a kept boundary; an emitted <|endoftext|> (eos_id) is trimmed
  // because ChatTemplate never renders it in the next turn's prompt.
  std::vector<uint32_t> h_eos = {1u, 2u, 3u, 4u, 5u, kEosId, 12u, 13u};
  const auto trim_eos =
      plan_unconsumed_tail_trim(h_eos, static_cast<uint32_t>(h_eos.size()), 3u, kImEndId, kEosId);
  ASSERT_EQ(trim_eos.keep_len, 5u);  // eos at index 5 and the two tail tokens are all dropped
  ASSERT_EQ(trim_eos.drop, 3u);
  ASSERT_TRUE(!trim_eos.kept_stop_token);
  ASSERT_TRUE(trim_eos.needs_rewind);

  // Continuation turn planner with recurrent_live=true reuses exact unaligned 500 zero-copy.
  std::vector<uint32_t> P;
  for (uint32_t i = 0u; i < 300u; ++i) P.push_back(2000u + i);
  std::vector<uint32_t> G;
  for (uint32_t i = 0u; i < 199u; ++i) G.push_back(2500u + i);
  G.push_back(kImEndId);  // stop token kept; len 200 => 500 total
  std::vector<uint32_t> slot_cont = P;
  slot_cont.insert(slot_cont.end(), G.begin(), G.end());
  std::vector<uint32_t> prompt_cont = slot_cont;
  for (uint32_t i = 0u; i < 100u; ++i) prompt_cont.push_back(7000u + i);
  std::vector<SlotReuseView> cviews{
      {3, &slot_cont, 500u, 300u, /*recurrent_live=*/true, 12u, /*busy=*/false}};
  auto dc = plan_slot_reuse(cviews, prompt_cont, static_cast<uint32_t>(prompt_cont.size()) - 64u,
                            64u, [](uint32_t) { return 448u; });
  ASSERT_TRUE(dc.live);
  ASSERT_EQ(dc.reuse_pos, 500u);
  ASSERT_EQ(dc.reuse_pos, static_cast<uint32_t>(300u + 200u));  // prev_prompt + prev_generated
}
ARCJET_TEST(v16_ssd_cold_tier_indexes_and_restores_unaligned_turn_end_snapshot) {
  namespace fs = std::filesystem;
  using arcjet::runtime::PrefixDiskCache;
  using arcjet::runtime::PrefixDiskCacheConfig;
  using arcjet::runtime::PrefixDiskCopySlice;
  using arcjet::runtime::PrefixDiskSection;
  using arcjet::runtime::PrefixDiskSnapshot;
  using arcjet::runtime::PrefixDiskWriteJob;
  const fs::path dir = fs::temp_directory_path() /
                       ("arcjet-v16-unaligned-ssd-" + std::to_string(static_cast<long long>(::getpid())));
  std::error_code ec;
  fs::remove_all(dir, ec);
  fs::create_directories(dir, ec);
  PrefixDiskCacheConfig cfg{};
  cfg.dir = dir.string();
  cfg.model_key = "qwen4-v16-unaligned";
  cfg.cap_bytes = 1ULL << 30;
  cfg.min_free_bytes = 0;
  cfg.block_tokens = 64u;
  cfg.async_writer = false;
  cfg.enforce_mount_policy = false;
  cfg.direct_io = false;
  cfg.free_bytes_fn = [](const std::string&) { return uint64_t(1) << 50; };
  PrefixDiskCache cache;
  ASSERT_TRUE(cache.open(cfg).ok());
  constexpr uint32_t kPos = 301u;  // unaligned turn-end boundary
  std::vector<uint32_t> tokens(kPos);
  for (uint32_t i = 0u; i < kPos; ++i) tokens[i] = 100u + i;
  PrefixDiskWriteJob job{};
  job.tokens = tokens;
  job.sections.push_back(PrefixDiskSection{16u, kPos, 1u, false});
  job.section_data.resize(16u * kPos);
  for (size_t i = 0u; i < job.section_data.size(); ++i) job.section_data[i] = static_cast<uint8_t>(i & 0xFFu);
  PrefixDiskSnapshot snap{};
  snap.pos = kPos;
  snap.meta = {7u, 9u};
  snap.blob.assign(128u, 0x5Au);
  job.snapshots.push_back(std::move(snap));
  ASSERT_TRUE(cache.write(std::move(job)).ok());
  ASSERT_TRUE(!cache.find_best(tokens, kPos, 64u).found);
  const auto m = cache.find_best(tokens, kPos, 1u);
  ASSERT_TRUE(m.found);
  ASSERT_EQ(m.pos, kPos);
  std::vector<uint8_t> got_data;
  std::vector<uint8_t> got_snap;
  std::vector<uint32_t> got_meta;
  auto sink = [&](uint32_t sec, uint64_t off, const uint8_t* data, size_t len) -> Result<void> {
    ASSERT_EQ(sec, 0u);
    if (off + len > got_data.size()) got_data.resize(static_cast<size_t>(off + len));
    std::copy(data, data + len, got_data.begin() + static_cast<ptrdiff_t>(off));
    return Result<void>::Ok();
  };
  arcjet::runtime::PrefixDiskSnapshot restored{};
  ASSERT_TRUE(cache.restore(m, {kPos}, sink, restored).ok());
  ASSERT_EQ(restored.pos, kPos);
  ASSERT_EQ(restored.meta.size(), size_t(2));
  ASSERT_EQ(restored.meta[0], 7u);
  ASSERT_EQ(restored.blob.size(), size_t(128));
  ASSERT_EQ(restored.blob[0], uint8_t(0x5A));
  ASSERT_TRUE(got_data.size() == size_t(16u * kPos));
  ASSERT_EQ(got_data[0], uint8_t(0));
  ASSERT_EQ(got_data[17], uint8_t(17));
  cache.close();
  fs::remove_all(dir, ec);
}
#endif

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
