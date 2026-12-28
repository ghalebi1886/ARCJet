// Ticket 32b: the HTTP server interleaves requests through the scheduler (end to end, fake engine that
// supports several requests in flight and records every engine call).
#include "arcjet/types.h"
#include "http_server.h"
#include "json.h"
#include "test_harness.h"
#include "tokenizer.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using arcjet::EngineStats;
using arcjet::ErrorCode;
using arcjet::GenerationRequest;
using arcjet::InferenceEngine;
using arcjet::LoadOptions;
using arcjet::Qwen4Config;
using arcjet::Result;
using arcjet::server::BpeTokenizer;
using arcjet::server::HttpServer;
using arcjet::server::ServerConfig;
using Clock = std::chrono::steady_clock;

namespace {

/// Answers each request with 'its letter' (the byte after "marker:" in the prompt) `answer_len` times.
/// Prefill reads `chunk_tokens` per call and takes `chunk_ms`; a decode step takes `step_ms`.
class SeqEngine final : public InferenceEngine {
 public:
  uint32_t max_seqs = 7u;
  uint32_t max_batch = 1u;  // default 1 so existing 32b tests keep exact round-robin behaviour
  uint32_t chunk_tokens = 64u;
  uint32_t chunk_ms = 20u;
  uint32_t step_ms = 2u;
  uint32_t batch_step_ms = 3u;
  uint32_t answer_len = 30u;

  struct Event {
    double t_ms;
    uint64_t seq;
    char kind;  // b = prefill_begin, c = chunk, d = decode, e = end, o = on_request_complete
  };

  Result<void> load(const LoadOptions&) override {
    Busy b(this);
    return Result<void>::Ok();
  }
  Result<void> unload() override {
    Busy b(this);
    std::lock_guard<std::mutex> lk(mu_);
    ctx_.clear();
    cur_ = 0;
    return Result<void>::Ok();
  }
  Result<void> prefill(const std::vector<uint32_t>&) override { return Result<void>::Ok(); }
  void reset() override {}
  EngineStats stats() const override { return EngineStats{}; }
  uint32_t max_concurrent_sequences() const override { return max_seqs; }
  uint32_t max_batch_decode_size() const override { return max_batch; }
  Result<void> decode_batch(const BatchDecodeItem* items, uint32_t count,
                            BatchDecodeResult* out) override {
    Busy b(this);
    std::this_thread::sleep_for(std::chrono::milliseconds(batch_step_ms));
    std::lock_guard<std::mutex> lk(mu_);
    for (uint32_t i = 0u; i < count; ++i) {
      auto it = ctx_.find(items[i].seq_id);
      if (it == ctx_.end() || it->second.cursor < it->second.total) {
        out[i].token = Result<uint32_t>::Err(ErrorCode::INTERNAL_ERROR, "decode_batch before prefill");
        out[i].ran_gpu_batch = false;
        continue;
      }
      if (it->second.emitted >= answer_len) {
        out[i].token = Result<uint32_t>::Ok(Qwen4Config::im_end_token_id);
      } else {
        ++it->second.emitted;
        out[i].token = Result<uint32_t>::Ok(it->second.letter);
      }
      out[i].ran_gpu_batch = (count >= 2u);
    }
    if (count >= 2u) {
      ++batched_calls;
      uint32_t prev_max = max_batch_seen.load(std::memory_order_relaxed);
      while (count > prev_max && !max_batch_seen.compare_exchange_weak(prev_max, count)) {}
    }
    return Result<void>::Ok();
  }

  /// Review test: switching to request `fail_seq` fails once it has written `fail_after_tokens` tokens
  /// (0 = never), i.e. a failed switch back in the middle of its answer.
  uint64_t fail_seq = 0u;
  uint32_t fail_after_tokens = 0u;

  Result<void> activate_sequence(uint64_t seq) override {
    Busy b(this);
    if (fail_after_tokens != 0u && seq == fail_seq && seq != cur_) {
      std::lock_guard<std::mutex> lk(mu_);
      auto it = ctx_.find(seq);
      if (it != ctx_.end() && it->second.emitted >= fail_after_tokens) {
        return Result<void>::Err(ErrorCode::GPU_ERROR, "injected activation failure");
      }
    }
    if (seq != cur_) ++switches;
    cur_ = seq;
    return Result<void>::Ok();
  }
  void end_sequence(uint64_t seq) override {
    Busy b(this);
    log(seq, 'e');
    std::lock_guard<std::mutex> lk(mu_);
    ctx_.erase(seq);
    ++ends;
  }
  Result<uint32_t> prefill_begin(const std::vector<uint32_t>& tokens, const std::vector<uint32_t>&,
                                 uint32_t) override {
    Busy b(this);
    log(cur_, 'b');
    Ctx c;
    c.total = static_cast<uint32_t>(tokens.size());
    c.letter = 'z';
    const std::string m = "marker:";
    for (size_t i = 0; i + m.size() < tokens.size(); ++i) {
      bool hit = true;
      for (size_t k = 0; k < m.size() && hit; ++k) hit = tokens[i + k] == static_cast<uint32_t>(m[k]);
      if (hit) {
        c.letter = tokens[i + m.size()];
        break;
      }
    }
    std::lock_guard<std::mutex> lk(mu_);
    const uint32_t cap = seq_cap_.count(cur_) ? seq_cap_[cur_] : 0u;
    if (unavailable_once_letter.load() == c.letter &&
        unavailable_once_letter.exchange(0u) == c.letter) {
      return Result<uint32_t>::Err(ErrorCode::UNAVAILABLE, "simulated KV room wait");
    }
    caps_by_letter_[c.letter] = cap;
    ctx_[cur_] = c;
    return Result<uint32_t>::Ok(c.total);
  }
  Result<uint32_t> prefill_continue() override {
    Busy b(this);
    std::this_thread::sleep_for(std::chrono::milliseconds(chunk_ms));
    log(cur_, 'c');
    std::lock_guard<std::mutex> lk(mu_);
    Ctx& c = ctx_[cur_];
    c.cursor = std::min(c.total, c.cursor + chunk_tokens);
    ++chunks;
    return Result<uint32_t>::Ok(c.total - c.cursor);
  }
  uint32_t prefill_chunk_tokens() const override { return chunk_tokens; }
  Result<uint32_t> decode_step(const GenerationRequest&) override {
    Busy b(this);
    std::this_thread::sleep_for(std::chrono::milliseconds(step_ms));
    log(cur_, 'd');
    std::lock_guard<std::mutex> lk(mu_);
    Ctx& c = ctx_[cur_];
    if (c.cursor < c.total) return Result<uint32_t>::Err(ErrorCode::INTERNAL_ERROR, "decode before prefill end");
    if (c.emitted >= answer_len) return Result<uint32_t>::Ok(Qwen4Config::im_end_token_id);
    ++c.emitted;
    return Result<uint32_t>::Ok(c.letter);
  }
  void on_request_complete() override {
    Busy b(this);
    log(cur_, 'o');
  }

  std::vector<Event> events() {
    std::lock_guard<std::mutex> lk(mu_);
    return ev_;
  }
  size_t active_ctx_count() {
    std::lock_guard<std::mutex> lk(mu_);
    return ctx_.size();
  }
  std::atomic<uint64_t> overlaps{0};
  std::atomic<uint64_t> switches{0};
  std::atomic<uint64_t> chunks{0};
  std::atomic<uint64_t> ends{0};
  std::atomic<uint64_t> batched_calls{0};
  std::atomic<uint32_t> max_batch_seen{0};
  std::atomic<uint32_t> unavailable_once_letter{0};
  uint32_t last_cap_seen_by_letter(char ch) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = caps_by_letter_.find(static_cast<uint32_t>(static_cast<unsigned char>(ch)));
    return (it == caps_by_letter_.end()) ? 0xFFFFFFFFu : it->second;
  }
  void set_next_request_context_cap(uint32_t max_context_tokens) override {
    std::lock_guard<std::mutex> lk(mu_);
    seq_cap_[cur_] = max_context_tokens;
  }

 private:
  struct Ctx {
    uint32_t total = 0, cursor = 0, emitted = 0;
    uint32_t letter = 'z';
  };
  struct Busy {
    explicit Busy(SeqEngine* e) : e_(e) {
      if (e_->inside_.fetch_add(1) != 0) e_->overlaps.fetch_add(1);
    }
    ~Busy() { e_->inside_.fetch_sub(1); }
    SeqEngine* e_;
  };
  void log(uint64_t seq, char k) {
    std::lock_guard<std::mutex> lk(mu_);
    ev_.push_back(Event{std::chrono::duration<double, std::milli>(Clock::now() - t0_).count(), seq, k});
  }
  std::atomic<int> inside_{0};
  std::mutex mu_;
  std::map<uint64_t, Ctx> ctx_;
  std::map<uint64_t, uint32_t> seq_cap_;
  std::map<uint32_t, uint32_t> caps_by_letter_;
  uint64_t cur_ = 0;
  std::vector<Event> ev_;
  Clock::time_point t0_ = Clock::now();
};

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

std::string chat_body(char letter, size_t filler, bool stream) {
  std::string content = "marker:";
  content.push_back(letter);
  content += " " + std::string(filler, 'x');
  return std::string(R"({"messages":[{"role":"user","content":")") + content +
         R"("}],"reasoning_effort":"off","max_tokens":64,"stream":)" + (stream ? "true" : "false") + "}";
}

struct StreamResult {
  std::string raw;
  double first_content_ms = -1.0;  // from the request send
  double done_ms = -1.0;
  size_t keepalives = 0;
};

/// Sends a streaming chat request and reads until the server closes. `close_after_ms` > 0: the client
/// hangs up that long after sending (cancellation).
StreamResult stream_chat(uint16_t port, const std::string& body, char letter, int close_after_ms = 0) {
  StreamResult r;
  int fd = connect_localhost(port);
  if (fd < 0) return r;
  std::ostringstream req;
  req << "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n"
      << "Content-Type: application/json\r\nContent-Length: " << body.size() << "\r\n\r\n"
      << body;
  const std::string raw = req.str();
  const auto t0 = Clock::now();
  ::send(fd, raw.data(), raw.size(), 0);
  if (close_after_ms > 0) {
    std::this_thread::sleep_for(std::chrono::milliseconds(close_after_ms));
    ::close(fd);
    return r;
  }
  const std::string want = std::string("\"content\":\"") + letter;
  char buf[4096];
  for (;;) {
    ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n <= 0) break;
    r.raw.append(buf, static_cast<size_t>(n));
    if (r.first_content_ms < 0.0 && r.raw.find(want) != std::string::npos) {
      r.first_content_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }
  }
  r.done_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  size_t pos = 0;
  while ((pos = r.raw.find("\"content\":\"\"", pos)) != std::string::npos) {
    ++r.keepalives;
    ++pos;
  }
  ::close(fd);
  return r;
}

std::string answer_text(const std::string& raw) {
  // Concatenate the content deltas of an SSE stream.
  std::string out;
  size_t pos = 0;
  const std::string key = "\"content\":\"";
  while ((pos = raw.find(key, pos)) != std::string::npos) {
    pos += key.size();
    const size_t end = raw.find('"', pos);
    if (end == std::string::npos) break;
    out += raw.substr(pos, end - pos);
    pos = end;
  }
  return out;
}

ServerConfig test_config(uint32_t slice_ms) {
  ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.decode_slice_ms = slice_ms;
  cfg.max_active_requests = 4u;
  cfg.short_prompt_tokens = 128u;
  cfg.keepalive_interval_ms = 5000u;
  return cfg;
}

}  // namespace

ARCJET_TEST(t32b_two_streams_interleave_and_engine_calls_never_overlap) {
  auto engine = std::make_shared<SeqEngine>();
  engine->answer_len = 60u;
  engine->step_ms = 3u;
  HttpServer srv(test_config(15u), BpeTokenizer::create_qwen4_byte_fallback(), engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();
  StreamResult a, b;
  std::thread ta([&] { a = stream_chat(port, chat_body('A', 100, true), 'A'); });
  std::thread tb([&] { b = stream_chat(port, chat_body('B', 100, true), 'B'); });
  ta.join();
  tb.join();
  srv.stop();
  ASSERT_EQ(answer_text(a.raw), std::string(60, 'A'));  // no cross-talk between the two requests
  ASSERT_EQ(answer_text(b.raw), std::string(60, 'B'));
  ASSERT_EQ(engine->overlaps.load(), uint64_t(0));
  ASSERT_EQ(engine->ends.load(), uint64_t(2));
  // Decoding interleaved: the decode events of the two requests alternate several times.
  uint64_t prev = 0;
  int runs = 0;
  for (const auto& e : engine->events()) {
    if (e.kind != 'd') continue;
    if (e.seq != prev) ++runs;
    prev = e.seq;
  }
  std::printf("t32b server: decode runs=%d switches=%llu a_done=%.0f b_done=%.0f ms\n", runs,
              static_cast<unsigned long long>(engine->switches.load()), a.done_ms, b.done_ms);
  ASSERT_TRUE(runs >= 4);
}

// Review fix: when the engine cannot switch to a request, its end-of-request work (SSD capture, slot
// trim) must not run on whatever context the engine holds (another request still in flight).
ARCJET_TEST(t32b_failed_switch_skips_end_of_request_work_and_other_request_finishes) {
  auto engine = std::make_shared<SeqEngine>();
  engine->answer_len = 60u;
  engine->step_ms = 3u;
  engine->fail_seq = 2u;           // the second request admitted
  engine->fail_after_tokens = 5u;  // a switch back to it in the middle of its answer fails
  HttpServer srv(test_config(15u), BpeTokenizer::create_qwen4_byte_fallback(), engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();
  StreamResult a, b;
  std::thread ta([&] { a = stream_chat(port, chat_body('A', 100, true), 'A'); });
  std::this_thread::sleep_for(std::chrono::milliseconds(30));
  std::thread tb([&] { b = stream_chat(port, chat_body('B', 100, true), 'B'); });
  ta.join();
  tb.join();
  srv.stop();
  ASSERT_EQ(answer_text(a.raw), std::string(60, 'A'));
  ASSERT_TRUE(answer_text(b.raw).size() < 60u);  // B stopped with an error
  size_t completes = 0;
  for (const auto& e : engine->events()) completes += e.kind == 'o' ? 1u : 0u;
  ASSERT_EQ(completes, size_t(1));  // only A's end-of-request work ran
  ASSERT_EQ(engine->overlaps.load(), uint64_t(0));
}

ARCJET_TEST(t32b_short_request_during_long_read_gets_its_first_word_fast) {
  auto engine = std::make_shared<SeqEngine>();
  engine->chunk_ms = 40u;  // long read: ~3000 tokens / 64 per chunk = 47 chunks = ~1.9 s
  HttpServer srv(test_config(20u), BpeTokenizer::create_qwen4_byte_fallback(), engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();
  // Baseline: the long read alone (a different filler length, so it is not a cache hit for the fake).
  const StreamResult solo = stream_chat(port, chat_body('M', 3000, true), 'M');
  StreamResult lng, shrt;
  const auto t0 = Clock::now();
  std::thread tl([&] { lng = stream_chat(port, chat_body('L', 3000, true), 'L'); });
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  shrt = stream_chat(port, chat_body('S', 20, true), 'S');
  tl.join();
  const double total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  srv.stop();
  std::printf("t32b server: short first word %.0f ms (done %.0f), long first word %.0f ms, long done %.0f ms "
              "(alone %.0f ms; total %.0f)\n",
              shrt.first_content_ms, shrt.done_ms, lng.first_content_ms, lng.done_ms, solo.done_ms, total_ms);
  // The long read is slowed by about the time the short request used (its prefill + answer), not more.
  ASSERT_TRUE(lng.done_ms <= solo.done_ms + shrt.done_ms + 150.0);
  ASSERT_EQ(answer_text(shrt.raw), std::string(30, 'S'));
  ASSERT_EQ(answer_text(lng.raw), std::string(30, 'L'));
  // Pre-32b the short request waited for the whole long read (~1.6 s left at 300 ms) and its answer.
  // Now: at most one chunk of the long read (40 ms) + its own two chunks + scheduling.
  ASSERT_TRUE(shrt.first_content_ms > 0.0 && shrt.first_content_ms < 400.0);
  ASSERT_TRUE(lng.first_content_ms > shrt.first_content_ms);
  ASSERT_EQ(engine->overlaps.load(), uint64_t(0));
}

ARCJET_TEST(t32b_cancelled_long_read_stops_within_a_chunk_and_next_request_is_served) {
  auto engine = std::make_shared<SeqEngine>();
  engine->chunk_ms = 30u;
  HttpServer srv(test_config(20u), BpeTokenizer::create_qwen4_byte_fallback(), engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();
  // 6000 tokens = 94 chunks = ~2.8 s; the client hangs up after 400 ms.
  (void)stream_chat(port, chat_body('C', 6000, true), 'C', /*close_after_ms=*/400);
  const auto t_close = Clock::now();
  for (int i = 0; i < 100 && engine->ends.load() == 0u; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
  const double stop_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_close).count();
  const uint64_t chunks_at_end = engine->chunks.load();
  StreamResult next = stream_chat(port, chat_body('N', 20, true), 'N');
  srv.stop();
  std::printf("t32b server: cancelled read ended %.0f ms after the hang-up, %llu chunks read (of 94)\n", stop_ms,
              static_cast<unsigned long long>(chunks_at_end));
  ASSERT_EQ(engine->ends.load(), uint64_t(2));
  ASSERT_TRUE(stop_ms < 300.0);       // within a few chunks (100 ms disconnect poll + one chunk)
  ASSERT_TRUE(chunks_at_end < 40u);   // nowhere near the whole prompt
  ASSERT_EQ(answer_text(next.raw), std::string(30, 'N'));
  ASSERT_EQ(engine->overlaps.load(), uint64_t(0));
}

ARCJET_TEST(t32b_waiting_stream_gets_keepalives_while_another_request_decodes) {
  auto engine = std::make_shared<SeqEngine>();
  // Two active decoders alternate step by step whatever the slice is, so one step of the other stream
  // is the whole wait: make it clearly longer than the keepalive interval and the wait's poll.
  engine->answer_len = 6u;
  engine->step_ms = 250u;
  ServerConfig cfg = test_config(/*slice_ms=*/250u);
  cfg.keepalive_interval_ms = 60u;
  HttpServer srv(cfg, BpeTokenizer::create_qwen4_byte_fallback(), engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();
  StreamResult a, b;
  std::thread ta([&] { a = stream_chat(port, chat_body('A', 50, true), 'A'); });
  std::thread tb([&] { b = stream_chat(port, chat_body('B', 50, true), 'B'); });
  ta.join();
  tb.join();
  srv.stop();
  std::printf("t32b server: keepalive frames while waiting A=%zu B=%zu\n", a.keepalives, b.keepalives);
  ASSERT_EQ(answer_text(a.raw), std::string(6, 'A'));
  ASSERT_EQ(answer_text(b.raw), std::string(6, 'B'));
  // 5+ waits of a full step each (13-15 frames measured); 1 frame comes even without any wait.
  ASSERT_TRUE(a.keepalives >= 4u && b.keepalives >= 4u);
  ASSERT_EQ(engine->overlaps.load(), uint64_t(0));
}

ARCJET_TEST(t32b_engine_without_sequences_serializes_whole_requests) {
  auto engine = std::make_shared<SeqEngine>();
  engine->max_seqs = 1u;  // e.g. ARCJET_KV_SLOTS=1: the pre-32b behaviour
  engine->answer_len = 30u;
  HttpServer srv(test_config(5u), BpeTokenizer::create_qwen4_byte_fallback(), engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();
  StreamResult a, b;
  std::thread ta([&] { a = stream_chat(port, chat_body('A', 100, true), 'A'); });
  std::thread tb([&] { b = stream_chat(port, chat_body('B', 100, true), 'B'); });
  ta.join();
  tb.join();
  srv.stop();
  ASSERT_EQ(answer_text(a.raw), std::string(30, 'A'));
  ASSERT_EQ(answer_text(b.raw), std::string(30, 'B'));
  // Each request's events form one block: begin, chunks, decodes, complete, end; then the other's.
  uint64_t prev = 0;
  int blocks = 0;
  for (const auto& e : engine->events()) {
    if (e.seq != prev) ++blocks;
    prev = e.seq;
  }
  ASSERT_EQ(blocks, 2);
  ASSERT_EQ(engine->overlaps.load(), uint64_t(0));
}

ARCJET_TEST(t32d_http_concurrent_batched_decode_and_single_request_zero_batch) {
  auto engine = std::make_shared<SeqEngine>();
  engine->max_seqs = 4u;
  engine->max_batch = 4u;
  engine->chunk_ms = 5u;
  engine->step_ms = 20u;        // solo = 50 tok/s
  engine->batch_step_ms = 25u;  // M=3 batch = 120 tok/s > solo
  engine->answer_len = 25u;
  auto cfg = test_config(40u);
  cfg.max_batch_decode = 4u;
  cfg.batch_decode_enabled = true;
  HttpServer srv(cfg, BpeTokenizer::create_qwen4_byte_fallback(), engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();

  // 1. Single request alone: batched_calls MUST stay 0.
  StreamResult solo = stream_chat(port, chat_body('S', 20, true), 'S');
  ASSERT_EQ(answer_text(solo.raw), std::string(25, 'S'));
  ASSERT_EQ(engine->batched_calls.load(), uint64_t(0));

  // 2. Three concurrent requests: must batch together and deliver exact per-client streams.
  StreamResult a, b, c;
  std::thread ta([&] { a = stream_chat(port, chat_body('A', 20, true), 'A'); });
  std::thread tb([&] { b = stream_chat(port, chat_body('B', 20, true), 'B'); });
  std::thread tc([&] { c = stream_chat(port, chat_body('C', 20, true), 'C'); });
  ta.join();
  tb.join();
  tc.join();

  // Check /health scheduler counters before stopping.
  int hfd = connect_localhost(port);
  ASSERT_TRUE(hfd >= 0);
  const std::string hreq = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
  ::send(hfd, hreq.data(), hreq.size(), 0);
  std::string hraw;
  char buf[4096];
  for (;;) {
    ssize_t n = ::recv(hfd, buf, sizeof(buf), 0);
    if (n <= 0) break;
    hraw.append(buf, static_cast<size_t>(n));
  }
  ::close(hfd);
  srv.stop();

  ASSERT_EQ(answer_text(a.raw), std::string(25, 'A'));
  ASSERT_EQ(answer_text(b.raw), std::string(25, 'B'));
  ASSERT_EQ(answer_text(c.raw), std::string(25, 'C'));
  ASSERT_EQ(engine->overlaps.load(), uint64_t(0));
  ASSERT_TRUE(engine->batched_calls.load() >= 10u);
  ASSERT_TRUE(hraw.find("\"batched_steps\":") != std::string::npos);
  ASSERT_TRUE(hraw.find("\"solo_steps\":") != std::string::npos);
  ASSERT_TRUE(hraw.find("\"avg_batch_size\":") != std::string::npos);
}

ARCJET_TEST(t32d_http_policy_falls_back_to_solo_when_batch_is_slower) {
  auto engine = std::make_shared<SeqEngine>();
  engine->max_seqs = 4u;
  engine->max_batch = 4u;
  engine->chunk_ms = 5u;
  engine->step_ms = 10u;        // solo = 100 tok/s
  engine->batch_step_ms = 40u;  // M=2 batch = 50 tok/s < solo
  engine->answer_len = 25u;
  auto cfg = test_config(30u);
  cfg.max_batch_decode = 4u;
  cfg.batch_decode_enabled = true;
  HttpServer srv(cfg, BpeTokenizer::create_qwen4_byte_fallback(), engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();

  // Warm solo EMA with 1 short solo request so policy knows solo = 100 tok/s.
  StreamResult s0 = stream_chat(port, chat_body('S', 20, true), 'S');
  ASSERT_EQ(answer_text(s0.raw), std::string(25, 'S'));

  StreamResult a, b;
  std::thread ta([&] { a = stream_chat(port, chat_body('A', 20, true), 'A'); });
  std::thread tb([&] { b = stream_chat(port, chat_body('B', 20, true), 'B'); });
  ta.join();
  tb.join();
  srv.stop();

  ASSERT_EQ(answer_text(a.raw), std::string(25, 'A'));
  ASSERT_EQ(answer_text(b.raw), std::string(25, 'B'));
  ASSERT_EQ(engine->overlaps.load(), uint64_t(0));
  // Policy probes batching once (or a few times), measures 50 < 100 tok/s, and switches to solo.
  ASSERT_TRUE(engine->batched_calls.load() >= 1u);
  ASSERT_TRUE(engine->batched_calls.load() <= 5u);
}

namespace {

std::string http_exchange(uint16_t port, const std::string& raw_req) {
  int fd = connect_localhost(port);
  if (fd < 0) return {};
  size_t sent = 0;
  while (sent < raw_req.size()) {
    ssize_t n = ::send(fd, raw_req.data() + sent, raw_req.size() - sent, 0);
    if (n <= 0) {
      ::close(fd);
      return {};
    }
    sent += static_cast<size_t>(n);
  }
  std::string out;
  char buf[4096];
  for (;;) {
    ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n <= 0) break;
    out.append(buf, static_cast<size_t>(n));
  }
  ::close(fd);
  return out;
}

std::string extract_http_body(const std::string& resp) {
  auto pos = resp.find("\r\n\r\n");
  if (pos == std::string::npos) return {};
  return resp.substr(pos + 4);
}

}  // namespace

ARCJET_TEST(t33_4client_rapid_cancel_batched_decode_health_stress) {
  auto engine = std::make_shared<SeqEngine>();
  engine->max_seqs = 4u;
  engine->max_batch = 4u;
  engine->chunk_tokens = 32u;
  engine->chunk_ms = 2u;
  engine->step_ms = 2u;
  engine->batch_step_ms = 3u;
  engine->answer_len = 12u;

  auto cfg = test_config(/*slice_ms=*/15u);
  cfg.max_active_requests = 4u;
  cfg.max_batch_decode = 4u;
  cfg.batch_decode_enabled = true;
  cfg.short_prompt_tokens = 32u;
  cfg.keepalive_interval_ms = 20u;

  HttpServer srv(cfg, BpeTokenizer::create_qwen4_byte_fallback(), engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();

  std::atomic<bool> stop_health{false};
  std::atomic<uint64_t> health_ok{0};
  std::atomic<uint64_t> health_bad{0};
  std::thread health_poller([&] {
    const std::string hreq = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
    while (!stop_health.load(std::memory_order_acquire)) {
      const std::string raw = http_exchange(port, hreq);
      if (raw.find("HTTP/1.1 200 OK") == 0) {
        auto parsed = arcjet::server::JsonValue::parse(extract_http_body(raw));
        if (parsed.ok() && parsed.value().is_object()) {
          ++health_ok;
        } else {
          ++health_bad;
        }
      } else {
        ++health_bad;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
  });

  std::atomic<uint64_t> completed{0};
  std::atomic<uint64_t> cancelled{0};
  std::atomic<uint64_t> mismatches{0};
  const char letters[4] = {'A', 'B', 'C', 'D'};
  const int close_ms_choices[5] = {2, 6, 12, 22, 35};

  std::vector<std::thread> clients;
  for (int c = 0; c < 4; ++c) {
    clients.emplace_back([&, c] {
      std::mt19937 rng(static_cast<uint32_t>(4400 + c));
      const char letter = letters[c];
      const std::string expected(engine->answer_len, letter);
      for (int i = 0; i < 30; ++i) {
        const size_t filler = (rng() % 3u == 0u) ? 160u : 24u;
        const bool do_cancel = (rng() % 5u) == 0u;  // 20% random mid-stream hang-ups
        if (do_cancel) {
          const int ms = close_ms_choices[rng() % 5u];
          (void)stream_chat(port, chat_body(letter, filler, true), letter, ms);
          ++cancelled;
        } else {
          StreamResult res = stream_chat(port, chat_body(letter, filler, true), letter);
          if (answer_text(res.raw) != expected || res.raw.find("[DONE]") == std::string::npos) {
            ++mismatches;
          } else {
            ++completed;
          }
        }
      }
    });
  }
  for (auto& t : clients) t.join();
  stop_health.store(true, std::memory_order_release);
  health_poller.join();

  // Wait for detached worker teardown of the final cancelled sockets (both engine context and
  // scheduler leave) before final assertions.
  std::string final_health_raw;
  bool sched_drained = false;
  for (int i = 0; i < 200; ++i) {
    if (engine->active_ctx_count() == 0u) {
      final_health_raw = http_exchange(
          port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
      auto hp = arcjet::server::JsonValue::parse(extract_http_body(final_health_raw));
      if (hp.ok() && hp.value().is_object()) {
        const auto* sc = hp.value().find("scheduler");
        if (sc != nullptr && sc->is_object()) {
          const auto* act = sc->find("active_sequences");
          const auto* wt = sc->find("waiting_turn");
          const auto* q = sc->find("queued");
          if (act != nullptr && act->as_int() == 0 && wt != nullptr && wt->as_int() == 0 &&
              q != nullptr && q->as_int() == 0) {
            sched_drained = true;
            break;
          }
        }
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  srv.stop();

  ASSERT_TRUE(sched_drained);
  ASSERT_EQ(mismatches.load(), uint64_t(0));
  ASSERT_EQ(completed.load() + cancelled.load(), uint64_t(120));
  ASSERT_TRUE(cancelled.load() >= 10u);
  ASSERT_EQ(health_bad.load(), uint64_t(0));
  ASSERT_TRUE(health_ok.load() >= 10u);
  ASSERT_EQ(engine->overlaps.load(), uint64_t(0));
  ASSERT_EQ(engine->active_ctx_count(), size_t(0));
  ASSERT_TRUE(engine->batched_calls.load() >= 1u);

  auto hparsed = arcjet::server::JsonValue::parse(extract_http_body(final_health_raw));
  ASSERT_TRUE(hparsed.ok() && hparsed.value().is_object());
  const auto* sched = hparsed.value().find("scheduler");
  ASSERT_TRUE(sched != nullptr && sched->is_object());
  const auto* act = sched->find("active_sequences");
  const auto* wt = sched->find("waiting_turn");
  const auto* q = sched->find("queued");
  ASSERT_TRUE(act != nullptr && act->as_int() == 0);
  ASSERT_TRUE(wt != nullptr && wt->as_int() == 0);
  ASSERT_TRUE(q != nullptr && q->as_int() == 0);
}

ARCJET_TEST(t33_policy_ema_reset_on_model_swap) {
  auto engine = std::make_shared<SeqEngine>();
  engine->max_seqs = 4u;
  engine->max_batch = 4u;
  engine->chunk_ms = 2u;
  engine->step_ms = 25u;        // > 20ms so single-request solo EMA window commits fast
  engine->batch_step_ms = 30u;  // M=2 batch = 66 tok/s > 40 tok/s solo
  engine->answer_len = 8u;

  auto reg = arcjet::server::ModelRegistry::build(
      "model-a", "/tmp/fake-model-a.arcjet", {"model-b=/tmp/fake-model-b.arcjet"}, "");
  ASSERT_TRUE(reg.ok());

  auto cfg = test_config(30u);
  cfg.max_active_requests = 4u;
  cfg.max_batch_decode = 4u;
  cfg.batch_decode_enabled = true;
  cfg.warmup_tokens = 0u;
  cfg.models = std::move(reg.value());

  HttpServer srv(cfg, BpeTokenizer::create_qwen4_byte_fallback(), engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();

  // Populate solo and batch EMAs on model-a.
  StreamResult s0 = stream_chat(port, chat_body('S', 20, true), 'S');
  ASSERT_EQ(answer_text(s0.raw), std::string(8, 'S'));
  StreamResult a, b;
  std::thread ta([&] { a = stream_chat(port, chat_body('A', 20, true), 'A'); });
  std::thread tb([&] { b = stream_chat(port, chat_body('B', 20, true), 'B'); });
  ta.join();
  tb.join();
  ASSERT_EQ(answer_text(a.raw), std::string(8, 'A'));
  ASSERT_EQ(answer_text(b.raw), std::string(8, 'B'));

  auto read_health_sched = [&]() {
    const std::string raw = http_exchange(
        port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    auto parsed = arcjet::server::JsonValue::parse(extract_http_body(raw));
    ASSERT_TRUE(parsed.ok() && parsed.value().is_object());
    return parsed.value();
  };

  const auto h_before = read_health_sched();
  const auto* sb = h_before.find("scheduler");
  ASSERT_TRUE(sb != nullptr);
  ASSERT_TRUE(sb->find("policy_solo_tok_s")->as_double() > 0.0);
  ASSERT_TRUE(sb->find("policy_batch_tok_s_2")->as_double() > 0.0);

  // Swap to model-b via /admin/model.
  const std::string swap_body = R"({"model":"model-b"})";
  std::ostringstream sreq;
  sreq << "POST /admin/model HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n"
       << "Content-Type: application/json\r\nContent-Length: " << swap_body.size() << "\r\n\r\n"
       << swap_body;
  const std::string swap_resp = http_exchange(port, sreq.str());
  ASSERT_TRUE(swap_resp.find("HTTP/1.1 200 OK") == 0);

  const auto h_after_swap = read_health_sched();
  ASSERT_EQ(h_after_swap.find("model")->as_string(), std::string("model-b"));
  const auto* sa = h_after_swap.find("scheduler");
  ASSERT_TRUE(sa != nullptr);
  // Ticket 02 (v1.6): swap resets only the solo EMA/probe state; measured batch EMAs stay valid
  // instead of being zeroed and forcing unnecessary re-probing after every model switch.
  ASSERT_EQ(sa->find("policy_solo_tok_s")->as_double(), 0.0);
  ASSERT_TRUE(sa->find("policy_batch_tok_s_2")->as_double() > 0.0);
  ASSERT_EQ(sa->find("policy_batch_tok_s_3")->as_double(), 0.0);
  ASSERT_EQ(sa->find("policy_batch_tok_s_4")->as_double(), 0.0);

  // Subsequent concurrent requests on model-b re-probe and succeed cleanly.
  StreamResult c, d;
  std::thread tc([&] { c = stream_chat(port, chat_body('C', 20, true), 'C'); });
  std::thread td([&] { d = stream_chat(port, chat_body('D', 20, true), 'D'); });
  tc.join();
  td.join();
  srv.stop();

  ASSERT_EQ(answer_text(c.raw), std::string(8, 'C'));
  ASSERT_EQ(answer_text(d.raw), std::string(8, 'D'));
  ASSERT_EQ(engine->overlaps.load(), uint64_t(0));
  ASSERT_EQ(engine->active_ctx_count(), size_t(0));
}

ARCJET_TEST(t36_model_context_suffix_zero_swap_and_cap) {
  auto engine = std::make_shared<SeqEngine>();
  engine->max_seqs = 4u;
  engine->max_batch = 4u;
  engine->chunk_ms = 2u;
  engine->step_ms = 2u;
  engine->answer_len = 6u;

  auto reg = arcjet::server::ModelRegistry::build(
      "model-a", "/tmp/fake-model-a.arcjet", {"model-b=/tmp/fake-model-b.arcjet"}, "");
  ASSERT_TRUE(reg.ok());

  auto cfg = test_config(30u);
  cfg.context_len = 524288u;
  cfg.max_active_requests = 4u;
  cfg.max_batch_decode = 4u;
  cfg.warmup_tokens = 0u;
  cfg.models = std::move(reg.value());

  HttpServer srv(cfg, BpeTokenizer::create_qwen4_byte_fallback(), engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();

  auto post_chat = [&](const std::string& model, char letter, const std::string& extra_hdr = "") {
    std::string body = std::string(R"({"model":")") + model +
                       R"(","stream":false,"max_tokens":8,"messages":[{"role":"user","content":"marker:)" +
                       letter + R"( hello"}]})";
    std::ostringstream req;
    req << "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n"
        << "Content-Type: application/json\r\n"
        << extra_hdr
        << "Content-Length: " << body.size() << "\r\n\r\n"
        << body;
    return http_exchange(port, req.str());
  };

  // 1. :200k and :500k route to active model with zero swap and exact context cap.
  const std::string r200 = post_chat("model-a:200k", 'A');
  ASSERT_TRUE(r200.find("HTTP/1.1 200 OK") == 0);
  ASSERT_EQ(engine->last_cap_seen_by_letter('A'), uint32_t(204800));

  const std::string r500 = post_chat("model-a:500k", 'B');
  ASSERT_TRUE(r500.find("HTTP/1.1 200 OK") == 0);
  ASSERT_EQ(engine->last_cap_seen_by_letter('B'), uint32_t(524288));

  // 2. X-ARCJet-Max-Context header sets cap on bare model, invalid value yields 400, and tiny cap
  // triggers HTTP 400 context_length_exceeded before touching the engine.
  const std::string rhdr = post_chat("model-a", 'C', "X-ARCJet-Max-Context: 200k\r\n");
  ASSERT_TRUE(rhdr.find("HTTP/1.1 200 OK") == 0);
  ASSERT_EQ(engine->last_cap_seen_by_letter('C'), uint32_t(204800));

  // Non-64-multiple numeric header cap (e.g. 100000) is accepted and forwarded verbatim.
  const std::string rnum = post_chat("model-a", 'G', "X-ARCJet-Max-Context: 100000\r\n");
  ASSERT_TRUE(rnum.find("HTTP/1.1 200 OK") == 0);
  ASSERT_EQ(engine->last_cap_seen_by_letter('G'), uint32_t(100000));

  const std::string rbad = post_chat("model-a", 'D', "X-ARCJet-Max-Context: bogus\r\n");
  ASSERT_TRUE(rbad.find("HTTP/1.1 400 Bad Request") == 0);

  const std::string rover = post_chat("model-a", 'X', "X-ARCJet-Max-Context: 4\r\n");
  ASSERT_TRUE(rover.find("HTTP/1.1 400 Bad Request") == 0);
  ASSERT_TRUE(rover.find("context_length_exceeded") != std::string::npos);

  // 3. GET /v1/models/model-a:500k resolves cleanly.
  const std::string rget = http_exchange(
      port, "GET /v1/models/model-a:500k HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
  ASSERT_TRUE(rget.find("HTTP/1.1 200 OK") == 0);

  // 4. Concurrent UNAVAILABLE retry preserves :200k cap even while a :500k request completes in between.
  engine->unavailable_once_letter.store(static_cast<uint32_t>('E'));
  std::string r_wait, r_other;
  std::thread t_wait([&] { r_wait = post_chat("model-a:200k", 'E'); });
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  std::thread t_other([&] { r_other = post_chat("model-a:500k", 'F'); });
  t_wait.join();
  t_other.join();
  ASSERT_TRUE(r_wait.find("HTTP/1.1 200 OK") == 0);
  ASSERT_TRUE(r_other.find("HTTP/1.1 200 OK") == 0);
  ASSERT_EQ(engine->last_cap_seen_by_letter('E'), uint32_t(204800));
  ASSERT_EQ(engine->last_cap_seen_by_letter('F'), uint32_t(524288));

  // Verify zero model swaps and zero unknown-model hits on /health.
  const std::string hraw = http_exchange(
      port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
  auto hp = arcjet::server::JsonValue::parse(extract_http_body(hraw));
  ASSERT_TRUE(hp.ok() && hp.value().is_object());
  const auto* models_obj = hp.value().find("models");
  ASSERT_TRUE(models_obj != nullptr && models_obj->is_object());
  const auto* swaps = models_obj->find("swap_count");
  ASSERT_TRUE(swaps != nullptr && swaps->as_int() == 0);
  const auto* unk = models_obj->find("unknown_name_requests");
  ASSERT_TRUE(unk != nullptr && unk->is_object());
  const auto* unk_cnt = unk->find("count");
  ASSERT_TRUE(unk_cnt != nullptr && unk_cnt->as_int() == 0);

  srv.stop();
}

namespace {

/// Prefix-cache-simulating multi-sequence engine for Ticket 40 singleflight coalescing tests.
/// A sequence's prompt prefix ONLY becomes reusable by later sequences once its `prefill_continue()`
/// reaches `cursor == total` (matching real `Qwen4Runner` slot checkpoints).
class PrefixCoalesceEngine final : public InferenceEngine {
 public:
  uint32_t max_seqs = 4u;
  uint32_t chunk_tokens = 512u;
  uint32_t chunk_ms = 25u;
  uint32_t step_ms = 2u;
  uint32_t answer_len = 4u;

  Result<void> load(const LoadOptions&) override { return Result<void>::Ok(); }
  Result<void> unload() override {
    std::lock_guard<std::mutex> lk(mu_);
    ctx_.clear();
    warm_prefixes_.clear();
    cur_ = 0;
    return Result<void>::Ok();
  }
  Result<void> prefill(const std::vector<uint32_t>&) override { return Result<void>::Ok(); }
  void reset() override {
    std::lock_guard<std::mutex> lk(mu_);
    ctx_.clear();
    warm_prefixes_.clear();
    cur_ = 0;
  }
  uint32_t max_concurrent_sequences() const override { return max_seqs; }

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
    std::lock_guard<std::mutex> lk(mu_);
    size_t best_lcp = 0;
    for (const auto& wp : warm_prefixes_) {
      const size_t lim =
          (tokens.size() > 1u) ? std::min(tokens.size() - 1u, wp.size()) : 0u;
      size_t k = 0;
      while (k < lim && tokens[k] == wp[k]) ++k;
      if (k > best_lcp) best_lcp = k;
    }

    SeqState st;
    st.tokens = tokens;
    st.total = static_cast<uint32_t>(tokens.size());
    st.cached = static_cast<uint32_t>(best_lcp);
    st.cursor = st.cached;
    st.letter = 'z';
    const std::string m = "marker:";
    for (size_t i = 0; i + m.size() < tokens.size(); ++i) {
      bool hit = true;
      for (size_t k = 0; k < m.size() && hit; ++k) {
        hit = (tokens[i + k] == static_cast<uint32_t>(m[k]));
      }
      if (hit) {
        st.letter = tokens[i + m.size()];
        break;
      }
    }
    const uint32_t rem = st.total - st.cursor;
    if (st.cached < 2048u && st.total >= 2048u) {
      ++cold_long_prefills_started;
    }
    if (rem == 0u) {
      warm_prefixes_.push_back(st.tokens);
    }
    ctx_[cur_] = std::move(st);
    return Result<uint32_t>::Ok(rem);
  }

  Result<uint32_t> prefill_continue() override {
    std::this_thread::sleep_for(std::chrono::milliseconds(chunk_ms));
    std::lock_guard<std::mutex> lk(mu_);
    auto& st = ctx_[cur_];
    const uint32_t step = std::min(chunk_tokens, st.total - st.cursor);
    st.cursor += step;
    uncached_tokens_computed += step;
    const uint32_t rem = st.total - st.cursor;
    if (rem == 0u) {
      warm_prefixes_.push_back(st.tokens);
    }
    return Result<uint32_t>::Ok(rem);
  }

  uint32_t prefill_chunk_tokens() const override { return chunk_tokens; }

  Result<uint32_t> decode_step(const GenerationRequest&) override {
    std::this_thread::sleep_for(std::chrono::milliseconds(step_ms));
    std::lock_guard<std::mutex> lk(mu_);
    auto& st = ctx_[cur_];
    if (st.emitted >= answer_len) {
      return Result<uint32_t>::Ok(Qwen4Config::im_end_token_id);
    }
    ++st.emitted;
    return Result<uint32_t>::Ok(st.letter);
  }

  EngineStats stats() const override {
    std::lock_guard<std::mutex> lk(mu_);
    EngineStats es{};
    auto it = ctx_.find(cur_);
    if (it != ctx_.end()) {
      es.prompt_tokens = it->second.total;
      es.cached_prompt_tokens = it->second.cached;
      es.completion_tokens = it->second.emitted;
    }
    return es;
  }

  std::atomic<uint64_t> cold_long_prefills_started{0};
  std::atomic<uint64_t> uncached_tokens_computed{0};

 private:
  struct SeqState {
    std::vector<uint32_t> tokens;
    uint32_t total = 0;
    uint32_t cached = 0;
    uint32_t cursor = 0;
    uint32_t emitted = 0;
    uint32_t letter = 'z';
  };
  mutable std::mutex mu_;
  std::map<uint64_t, SeqState> ctx_;
  std::vector<std::vector<uint32_t>> warm_prefixes_;
  uint64_t cur_ = 0;
};

std::string shared_repo_chat_body(const std::string& shared_repo, char agent_letter, bool stream) {
  std::string user_msg = "Task for subagent marker:";
  user_msg.push_back(agent_letter);
  return std::string(R"({"messages":[{"role":"system","content":")") + shared_repo +
         R"("},{"role":"user","content":")" + user_msg +
         R"("}],"reasoning_effort":"off","max_tokens":16,"stream":)" +
         (stream ? "true" : "false") + "}";
}

}  // namespace

ARCJET_TEST(t40_inflight_prefix_singleflight_coalesces_4_concurrent_subagents_and_survives_leader_cancel) {
  unsetenv("ARCJET_INFLIGHT_PREFIX_LOCK");

  // 2,600-byte (~2,600-token in byte fallback) shared cold repository context (>= 2,048 threshold).
  std::string shared_repo(2600u, 'R');
  for (size_t i = 0; i < shared_repo.size(); i += 17u) {
    shared_repo[i] = static_cast<char>('a' + (i % 26u));
  }

  // 1. Four simultaneous sub-agents sharing >= 2,048 cold tokens: only ONE cold long prefill runs;
  //    the 3 followers wait before scheduler admission, fork the warm prefix, and /health reports
  //    `inflight_prefix_waits == 3`.
  {
    auto engine = std::make_shared<PrefixCoalesceEngine>();
    ServerConfig cfg = test_config(4u);
    cfg.max_active_requests = 4u;
    cfg.keepalive_interval_ms = 80u;
    cfg.warmup_tokens = 0u;
    HttpServer srv(cfg, BpeTokenizer::create_qwen4_byte_fallback(), engine);
    ASSERT_TRUE(srv.start().ok());
    const uint16_t port = srv.bound_port();

    StreamResult res[4];
    std::thread threads[4];
    const char letters[4] = {'A', 'B', 'C', 'D'};
    for (int i = 0; i < 4; ++i) {
      threads[i] = std::thread([&, i] {
        res[i] = stream_chat(port, shared_repo_chat_body(shared_repo, letters[i], /*stream=*/true),
                             letters[i]);
      });
    }
    for (auto& t : threads) t.join();

    for (int i = 0; i < 4; ++i) {
      ASSERT_EQ(answer_text(res[i].raw), std::string(4u, letters[i]));
    }
    // Without coalescing, all 4 start cold long prefills (~10,600 uncached tokens).
    // With singleflight coalescing, only 1 starts a cold long prefill (~2,700 uncached tokens total)!
    ASSERT_EQ(engine->cold_long_prefills_started.load(), uint64_t{1});
    ASSERT_TRUE(engine->uncached_tokens_computed.load() < 3500u);

    const std::string hraw = http_exchange(
        port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    auto hp = arcjet::server::JsonValue::parse(extract_http_body(hraw));
    ASSERT_TRUE(hp.ok() && hp.value().is_object());
    const auto* sched_obj = hp.value().find("scheduler");
    ASSERT_TRUE(sched_obj != nullptr && sched_obj->is_object());
    const auto* waits = sched_obj->find("inflight_prefix_waits");
    ASSERT_TRUE(waits != nullptr && waits->is_int());
    ASSERT_EQ(waits->as_int(), int64_t{3});
    srv.stop();
  }

  // 2. Leader cancellation / disconnect mid-prefill with tight `max_active = 2`:
  //    Leader A hangs up after 40 ms (mid-prefill), while B, C, D are waiting. Zero deadlock:
  //    one follower promotes to leader, finishes prefill, and the remaining two reuse its warm prefix!
  {
    auto engine = std::make_shared<PrefixCoalesceEngine>();
    engine->chunk_tokens = 256u;
    engine->chunk_ms = 30u;  // ~300 ms full prefill so 40 ms disconnect aborts mid-prefill
    ServerConfig cfg = test_config(4u);
    cfg.max_active_requests = 2u;  // fewer active slots than followers -> proves pre-gate wait never deadlocks!
    cfg.keepalive_interval_ms = 60u;
    cfg.warmup_tokens = 0u;
    HttpServer srv(cfg, BpeTokenizer::create_qwen4_byte_fallback(), engine);
    ASSERT_TRUE(srv.start().ok());
    const uint16_t port = srv.bound_port();

    std::thread leader_cancel([&] {
      (void)stream_chat(port, shared_repo_chat_body(shared_repo, 'A', /*stream=*/true), 'A',
                        /*close_after_ms=*/40);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    StreamResult followers[3];
    std::thread fthreads[3];
    const char flet[3] = {'B', 'C', 'D'};
    for (int i = 0; i < 3; ++i) {
      fthreads[i] = std::thread([&, i] {
        followers[i] =
            stream_chat(port, shared_repo_chat_body(shared_repo, flet[i], /*stream=*/true), flet[i]);
      });
    }
    leader_cancel.join();
    for (auto& t : fthreads) t.join();

    for (int i = 0; i < 3; ++i) {
      ASSERT_EQ(answer_text(followers[i].raw), std::string(4u, flet[i]));
    }
    // Leader A started 1 aborted cold prefill, then promoted Leader B ran 1 completed cold prefill (2 total, not 4).
    ASSERT_TRUE(engine->cold_long_prefills_started.load() <= 2u);
    srv.stop();
  }
}

ARCJET_TEST(v19_http_10_concurrent_agents_admitted_and_batched_above_4) {
  auto engine = std::make_shared<SeqEngine>();
  engine->max_seqs = 12u;
  engine->max_batch = 12u;
  engine->chunk_ms = 2u;
  engine->step_ms = 25u;        // solo = 40 tok/s
  engine->batch_step_ms = 25u;  // M=10 batch = 400 tok/s >> solo
  engine->answer_len = 16u;

  auto cfg = test_config(40u);
  cfg.max_active_requests = 12u;
  cfg.max_batch_decode = 12u;
  cfg.batch_decode_enabled = true;
  cfg.warmup_tokens = 0u;
  HttpServer srv(cfg, BpeTokenizer::create_qwen4_byte_fallback(), engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();

  constexpr int kClients = 10;
  std::vector<StreamResult> res(kClients);
  std::vector<std::thread> ts;
  ts.reserve(kClients);
  for (int i = 0; i < kClients; ++i) {
    ts.emplace_back([&, i] {
      const char ch = static_cast<char>('A' + i);
      res[static_cast<size_t>(i)] = stream_chat(port, chat_body(ch, 20, true), ch);
    });
  }
  for (auto& t : ts) t.join();
  srv.stop();

  for (int i = 0; i < kClients; ++i) {
    const char ch = static_cast<char>('A' + i);
    ASSERT_EQ(answer_text(res[static_cast<size_t>(i)].raw), std::string(16, ch));
  }
  ASSERT_EQ(engine->overlaps.load(), uint64_t(0));
  ASSERT_TRUE(engine->batched_calls.load() >= 4u);
  ASSERT_TRUE(engine->max_batch_seen.load() >= 6u);
  ASSERT_TRUE(engine->max_batch_seen.load() <= 12u);
}

ARCJET_TEST(v19_http_contended_prefill_interleaves_with_8_active_decoders) {
  auto engine = std::make_shared<SeqEngine>();
  engine->max_seqs = 12u;
  engine->max_batch = 12u;
  engine->chunk_tokens = 64u;
  engine->chunk_ms = 12u;
  engine->step_ms = 20u;
  engine->batch_step_ms = 20u;
  engine->answer_len = 24u;

  auto cfg = test_config(/*slice_ms=*/400u);
  cfg.max_active_requests = 12u;
  cfg.max_batch_decode = 12u;
  cfg.batch_decode_enabled = true;
  cfg.short_prompt_tokens = 128u;
  cfg.warmup_tokens = 0u;
  HttpServer srv(cfg, BpeTokenizer::create_qwen4_byte_fallback(), engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();

  constexpr int kDecoders = 8;
  std::vector<StreamResult> dec_res(kDecoders);
  std::vector<std::thread> dec_ts;
  for (int i = 0; i < kDecoders; ++i) {
    dec_ts.emplace_back([&, i] {
      const char ch = static_cast<char>('A' + i);
      dec_res[static_cast<size_t>(i)] = stream_chat(port, chat_body(ch, 20, true), ch);
    });
  }
  // Once decoders are actively batching, launch a cold long prefill (~1,200 tokens) and confirm
  // it interleaves cleanly with all 8 decoders with zero overlap or starvation.
  std::this_thread::sleep_for(std::chrono::milliseconds(40));
  StreamResult long_res = stream_chat(port, chat_body('L', 1200, true), 'L');
  for (auto& t : dec_ts) t.join();
  srv.stop();

  for (int i = 0; i < kDecoders; ++i) {
    const char ch = static_cast<char>('A' + i);
    ASSERT_EQ(answer_text(dec_res[static_cast<size_t>(i)].raw), std::string(24, ch));
  }
  ASSERT_EQ(answer_text(long_res.raw), std::string(24, 'L'));
  ASSERT_EQ(engine->overlaps.load(), uint64_t(0));
  ASSERT_TRUE(engine->max_batch_seen.load() >= 5u);
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
