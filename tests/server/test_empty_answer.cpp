// v2.0 T07: a reply never ends empty. When it ends on a stop token with no visible text and no tool
// call, the server continues the same request once, outside thinking. End to end over HTTP with an
// engine double that keeps the real engine's rules for requests in flight.
#include "arcjet/token_constraint.h"
#include "arcjet/types.h"
#include "http_server.h"
#include "json.h"
#include "test_harness.h"
#include "tokenizer.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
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
using arcjet::server::JsonValue;
using arcjet::server::ServerConfig;

namespace {

using Tokens = std::vector<uint32_t>;
using Bursts = std::vector<Tokens>;

constexpr uint32_t kEnd = Qwen4Config::im_end_token_id;
constexpr uint32_t kStart = Qwen4Config::im_start_token_id;
constexpr uint32_t kThinkOpen = 248068u;
constexpr uint32_t kThinkClose = 248069u;

// "@T"/"@t" = <think> tags, "@O"/"@C" = <tool_call> tags, "@S" = <|im_start|>, "@E" = <|im_end|>.
Tokens toks(std::string_view text) {
  Tokens out;
  for (size_t i = 0; i < text.size(); ++i) {
    if (text[i] != '@') {
      out.push_back(static_cast<uint8_t>(text[i]));
      continue;
    }
    const char m = text[++i];
    out.push_back(m == 'T'   ? kThinkOpen
                  : m == 't' ? kThinkClose
                  : m == 'O' ? 248058u
                  : m == 'C' ? 248059u
                  : m == 'E' ? kEnd
                             : kStart);
  }
  return out;
}

Tokens operator+(Tokens a, const Tokens& b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

/// Replays a script per request: the conversation is picked by the letter after "marker:" in the
/// prompt, and its n-th prefill replays part n (later prefills: the last part). A part is a list of
/// verified bursts; each token is checked against the request's constraint like in the engine.
/// Like the real engine, a prompt may only be read into a context that has none in flight (there the
/// slot is busy: it could only be forked, and the first one would stay busy for good), and
/// `on_request_complete` belongs to a prompt that was read to its end.
class TurnEngine final : public InferenceEngine {
 public:
  uint32_t max_seqs = 4u;
  uint32_t step_ms = 0u;

  void script(char letter, std::vector<Bursts> parts) {
    std::lock_guard<std::mutex> lk(mu_);
    scripts_[letter] = std::move(parts);
    prefills_[letter] = 0u;
    prompts.clear();
    budgets.clear();
    log.clear();
    refused = constrained_steps = 0u;
  }
  /// The n-th prefill of `letter` blocks in its first chunk until `release()` (at most 20 s).
  void hold(char letter, uint32_t nth) {
    std::lock_guard<std::mutex> lk(mu_);
    hold_letter_ = letter;
    hold_nth_ = nth;
    held_ = false;
  }
  void release() {
    std::lock_guard<std::mutex> lk(mu_);
    hold_letter_ = 0;
    cv_.notify_all();
  }
  bool wait_held() {
    std::unique_lock<std::mutex> lk(mu_);
    return cv_.wait_for(lk, std::chrono::seconds(20), [this] { return held_; });
  }
  /// The n-th prefill of `letter` fails: in `prefill_begin` or in its first chunk.
  void fail(char letter, uint32_t nth, bool in_chunk) {
    std::lock_guard<std::mutex> lk(mu_);
    fail_letter_ = letter;
    fail_nth_ = nth;
    fail_in_chunk_ = in_chunk;
  }

  Result<void> load(const LoadOptions&) override { return Result<void>::Ok(); }
  Result<void> unload() override { return Result<void>::Ok(); }
  Result<void> prefill(const Tokens&) override { return Result<void>::Ok(); }
  void reset() override {}
  uint32_t max_concurrent_sequences() const override { return max_seqs; }

  EngineStats stats() const override {
    std::lock_guard<std::mutex> lk(mu_);
    EngineStats st;
    if (auto it = ctx_.find(cur_); it != ctx_.end()) {
      st.cached_prompt_tokens = it->second.cached;
      st.pp_tok_s = 100.0 * it->second.part;
    }
    return st;
  }
  Result<void> activate_sequence(uint64_t seq) override {
    Busy b(this);
    std::lock_guard<std::mutex> lk(mu_);
    cur_ = seq;
    ctx_[seq];
    return Result<void>::Ok();
  }
  void end_sequence(uint64_t seq) override {
    Busy b(this);
    std::lock_guard<std::mutex> lk(mu_);
    note('e', seq);
    if (auto it = ctx_.find(seq); it != ctx_.end()) {
      if (it->second.in_flight) finished_.push_back(it->second.history);
      ctx_.erase(it);
    }
  }
  Result<uint32_t> prefill_begin(const Tokens& tokens, const Tokens&, uint32_t max_new) override {
    Busy b(this);
    std::lock_guard<std::mutex> lk(mu_);
    note('b', cur_);
    Ctx& c = ctx_[cur_];
    if (c.in_flight) ++violations;
    c = Ctx{};
    c.letter = letter_of(tokens);
    c.part = ++prefills_[c.letter];
    prompts[c.letter].push_back(tokens);
    budgets[c.letter].push_back(max_new);
    if (fail_letter_ == c.letter && fail_nth_ == c.part && !fail_in_chunk_) {
      return Result<uint32_t>::Err(ErrorCode::OUT_OF_MEMORY, "injected prefill failure");
    }
    c.in_flight = true;
    c.history = tokens;
    for (const Tokens& h : finished_) {
      const size_t lim = std::min(h.size(), tokens.size() - 1u);
      size_t n = 0u;
      while (n < lim && h[n] == tokens[n]) ++n;
      c.cached = std::max<uint64_t>(c.cached, n);
    }
    const auto it = scripts_.find(c.letter);
    if (it != scripts_.end() && !it->second.empty()) {
      c.bursts = it->second[std::min<size_t>(c.part, it->second.size()) - 1u];
    }
    return Result<uint32_t>::Ok(1u);
  }
  Result<uint32_t> prefill_continue() override {
    Busy b(this);
    std::unique_lock<std::mutex> lk(mu_);
    note('c', cur_);
    Ctx& c = ctx_[cur_];
    if (hold_letter_ == c.letter && hold_nth_ == c.part) {
      held_ = true;
      cv_.notify_all();
      cv_.wait_for(lk, std::chrono::seconds(20), [this] { return hold_letter_ == 0; });
      if (hold_chunks) return Result<uint32_t>::Ok(1u);  // more to read: the caller looks up again
    }
    if (fail_letter_ == c.letter && fail_nth_ == c.part && fail_in_chunk_) {
      return Result<uint32_t>::Err(ErrorCode::GPU_ERROR, "injected chunk failure");
    }
    c.read = true;
    return Result<uint32_t>::Ok(0u);
  }
  Result<uint32_t> decode_step(const GenerationRequest& req) override {
    Busy b(this);
    if (step_ms != 0u) std::this_thread::sleep_for(std::chrono::milliseconds(step_ms));
    std::lock_guard<std::mutex> lk(mu_);
    note('d', cur_);
    Ctx& c = ctx_[cur_];
    if (!c.in_flight || !c.read) {
      ++violations;
      return Result<uint32_t>::Err(ErrorCode::INTERNAL_ERROR, "decode before the prompt was read");
    }
    if (req.constraint != nullptr) ++constrained_steps;
    if (c.pending.empty()) {
      const Tokens burst = c.burst < c.bursts.size() ? c.bursts[c.burst++] : Tokens{kEnd};
      for (uint32_t t : burst) {
        const uint32_t got = judge(req.constraint, t);
        c.pending.push_back(got);
        if (got != t) break;  // a refused draft cuts the burst
      }
    }
    const uint32_t t = c.pending.front();
    c.pending.pop_front();
    if (std::find(req.stop_tokens.begin(), req.stop_tokens.end(), t) != req.stop_tokens.end()) {
      c.pending.clear();
    } else {
      c.history.push_back(t);
    }
    return Result<uint32_t>::Ok(t);
  }
  uint32_t pending_burst_tokens(uint64_t seq) const override {
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = ctx_.find(seq);
    return it == ctx_.end() ? 0u : static_cast<uint32_t>(it->second.pending.size());
  }
  void on_request_complete() override {
    Busy b(this);
    std::lock_guard<std::mutex> lk(mu_);
    note('o', cur_);
    Ctx& c = ctx_[cur_];
    if (!c.in_flight || !c.read || c.completed) ++violations;
    c.completed = true;
    c.pending.clear();
  }

  size_t contexts() {
    std::lock_guard<std::mutex> lk(mu_);
    return ctx_.size() - ctx_.count(0u);
  }
  std::string calls() {
    std::lock_guard<std::mutex> lk(mu_);
    return log;
  }
  size_t prefills(char letter) {
    std::lock_guard<std::mutex> lk(mu_);
    return prefills_[letter];
  }

  // Observations. Read them while no request runs.
  std::map<char, std::vector<Tokens>> prompts;
  std::map<char, std::vector<uint32_t>> budgets;
  std::string log;  // b = prefill_begin, c = chunk, d = decode, o = on_request_complete, e = end
  uint32_t refused = 0u;
  uint32_t constrained_steps = 0u;
  std::atomic<uint32_t> violations{0};
  bool hold_chunks = false;

 private:
  struct Ctx {
    char letter = 0;
    size_t part = 0u;
    bool in_flight = false, read = false, completed = false;
    uint64_t cached = 0u;
    Tokens history;
    Bursts bursts;
    size_t burst = 0u;
    std::deque<uint32_t> pending;
  };
  struct Busy {  // two engine calls at once are a scheduler bug
    explicit Busy(TurnEngine* e) : e_(e) {
      if (e_->inside_.fetch_add(1) != 0) ++e_->violations;
    }
    ~Busy() { e_->inside_.fetch_sub(1); }
    TurnEngine* e_;
  };

  uint32_t judge(arcjet::TokenConstraint* c, uint32_t t) {
    if (c == nullptr) return t;
    if (!c->allows(t)) {
      ++refused;
      uint32_t forced = 0u;
      t = (c->propose_drafts(&forced, 1u) == 1u && c->allows(forced)) ? forced : c->fallback_token();
    }
    c->accept(t);
    return t;
  }
  static char letter_of(const Tokens& tokens) {
    const Tokens key = toks("marker:");
    const auto it = std::search(tokens.begin(), tokens.end(), key.begin(), key.end());
    if (it == tokens.end() || it + static_cast<std::ptrdiff_t>(key.size()) == tokens.end()) return '?';
    return static_cast<char>(*(it + static_cast<std::ptrdiff_t>(key.size())));
  }
  void note(char kind, uint64_t) { log.push_back(kind); }

  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::atomic<int> inside_{0};
  uint64_t cur_ = 0u;
  std::map<uint64_t, Ctx> ctx_;
  std::vector<Tokens> finished_;
  std::map<char, std::vector<Bursts>> scripts_;
  std::map<char, size_t> prefills_;
  char hold_letter_ = 0, fail_letter_ = 0;
  size_t hold_nth_ = 0u, fail_nth_ = 0u;
  bool held_ = false, fail_in_chunk_ = false;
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

int send_request(uint16_t port, const std::string& method, const std::string& path,
                 const std::string& body) {
  const int fd = connect_localhost(port);
  if (fd < 0) return -1;
  const std::string raw = method + " " + path +
                          " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n"
                          "Content-Type: application/json\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n\r\n" + body;
  size_t sent = 0u;
  while (sent < raw.size()) {
    const ssize_t n = ::send(fd, raw.data() + sent, raw.size() - sent, 0);
    if (n <= 0) break;
    sent += static_cast<size_t>(n);
  }
  return fd;
}

std::string read_all(int fd) {
  std::string raw;
  char buf[4096];
  for (ssize_t n = 0; (n = ::recv(fd, buf, sizeof(buf), 0)) > 0;) raw.append(buf, static_cast<size_t>(n));
  ::close(fd);
  return raw;
}

struct Ask {
  bool anthropic = false;
  bool stream = false;
  char letter = 'a';
  uint32_t max_tokens = 400u;
  uint32_t think_budget = 0u;  // 0 = the protocol's default with thinking on
  bool tools = false;
  std::string extra;           // more top-level JSON, starting with a comma
  std::string more_messages;   // appended after the first user message, starting with a comma
  std::string text;            // more text in the first user message (JSON-escaped)
};

struct Reply {
  int status = 0;
  std::string raw;
  std::string reasoning;
  std::string content;
  std::vector<std::string> calls;  // tool names, in order
  std::vector<std::string> finishes;
  int64_t out_tokens = -1;
  int64_t cached = -1;
  size_t heads = 0u;       // role chunk (empty delta) / message_start events
  size_t keepalives = 0u;  // keepalive chunks / pings
};

std::string str_at(const JsonValue* v, const char* key) {
  const auto* f = v != nullptr ? v->find(key) : nullptr;
  return (f != nullptr && f->is_string()) ? f->as_string() : std::string();
}

int64_t int_at(const JsonValue* v, const char* key) {
  const auto* f = v != nullptr ? v->find(key) : nullptr;
  return (f != nullptr && f->is_int()) ? f->as_int() : -1;
}

std::string body_of(const Ask& a) {
  std::string b = R"({"max_tokens":)" + std::to_string(a.max_tokens) +
                  R"(,"messages":[{"role":"user","content":"marker:)" + a.letter + a.text + "\"}" +
                  a.more_messages + R"(],"stream":)" + (a.stream ? "true" : "false") + a.extra;
  if (a.think_budget != 0u || a.anthropic) {
    b += R"(,"thinking":{"type":"enabled","budget_tokens":)" +
         std::to_string(a.think_budget != 0u ? a.think_budget : 1024u) + "}";
  }
  const std::string schema = R"({"type":"object","properties":{}})";
  if (a.tools && a.anthropic) {
    b += R"(,"tools":[{"name":"get_time","input_schema":)" + schema + "}]";
  } else if (a.tools) {
    b += R"(,"tools":[{"type":"function","function":{"name":"get_time","parameters":)" + schema + "}}]";
  }
  return b + "}";
}

void add_doc(const JsonValue& o, const Ask& a, Reply& r) {
  const auto* usage = o.find("usage");
  if (!a.anthropic) {
    if (usage != nullptr) {
      r.out_tokens = int_at(usage, "completion_tokens");
      r.cached = int_at(usage, "prompt_cache_hit_tokens");
    }
    const auto* ch = o.find("choices");
    if (ch == nullptr || ch->as_array().empty()) return;
    const JsonValue& c = ch->as_array()[0];
    if (const std::string f = str_at(&c, "finish_reason"); !f.empty()) r.finishes.push_back(f);
    const auto* m = c.find(a.stream ? "delta" : "message");
    if (m == nullptr) return;
    if (a.stream && !str_at(m, "role").empty()) {
      ++(m->find("content") == nullptr ? r.heads : r.keepalives);
    }
    r.reasoning += str_at(m, "reasoning_content");
    r.content += str_at(m, "content");
    if (const auto* tcs = m->find("tool_calls"); tcs != nullptr && tcs->is_array()) {
      for (const auto& tc : tcs->as_array()) {
        const std::string name = str_at(tc.find("function"), "name");
        if (!name.empty()) r.calls.push_back(name);
      }
    }
    return;
  }
  const std::string type = str_at(&o, "type");
  if (type == "ping") ++r.keepalives;
  if (type == "message_start") {
    ++r.heads;
    r.cached = int_at(o.find("message")->find("usage"), "cache_read_input_tokens");
  }
  if (usage != nullptr) {
    r.out_tokens = int_at(usage, "output_tokens");
    if (!a.stream) r.cached = int_at(usage, "cache_read_input_tokens");
  }
  const JsonValue* stop_at = a.stream ? o.find("delta") : &o;
  if (const std::string f = str_at(stop_at, "stop_reason"); !f.empty()) r.finishes.push_back(f);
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

Reply parse_reply(std::string raw, const Ask& a) {
  Reply r;
  r.raw = std::move(raw);
  if (r.raw.size() > 12u) r.status = std::atoi(r.raw.c_str() + 9);
  const size_t head_end = r.raw.find("\r\n\r\n");
  if (head_end == std::string::npos) return r;
  const std::string body = r.raw.substr(head_end + 4u);
  std::vector<std::string> docs;
  if (a.stream) {
    std::istringstream in(body);
    for (std::string line; std::getline(in, line);) {
      if (line.rfind("data: {", 0) == 0) docs.push_back(line.substr(6));
    }
  } else {
    docs.push_back(body);
  }
  for (const auto& d : docs) {
    auto parsed = JsonValue::parse(d);
    if (!parsed.ok()) throw arcjet_test::AssertionFailure("bad JSON: " + d);
    add_doc(parsed.value(), a, r);
  }
  return r;
}

const char* path_of(const Ask& a) { return a.anthropic ? "/v1/messages" : "/v1/chat/completions"; }

Reply ask(uint16_t port, const Ask& a) {
  return parse_reply(read_all(send_request(port, "POST", path_of(a), body_of(a))), a);
}

BpeTokenizer test_tokenizer() {
  auto tok = BpeTokenizer::create_qwen4_byte_fallback();
  tok.set_stop_tokens({kEnd, kStart});
  return tok;
}

struct Server {
  std::shared_ptr<TurnEngine> engine = std::make_shared<TurnEngine>();
  std::unique_ptr<HttpServer> srv;
  uint16_t port = 0;

  explicit Server(uint32_t keepalive_ms = 5000u, const BpeTokenizer& tok = test_tokenizer()) {
    ServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.max_active_requests = 4u;
    cfg.keepalive_interval_ms = keepalive_ms;
    srv = std::make_unique<HttpServer>(cfg, tok, engine);
    if (!srv->start().ok()) throw arcjet_test::AssertionFailure("server did not start");
    port = srv->bound_port();
  }
  ~Server() {
    engine->release();
    srv->stop();
  }
  int64_t rescues() const {
    const std::string raw = read_all(send_request(port, "GET", "/health", ""));
    const auto j = JsonValue::parse(raw.substr(raw.find("\r\n\r\n") + 4u));
    return j.ok() ? int_at(&j.value(), "empty_answer_rescues") : -1;
  }
  /// Waits until every request's engine context is gone (a client that left is noticed late).
  bool drained() const {
    for (int i = 0; i < 2000 && engine->contexts() != 0u; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return engine->contexts() == 0u;
  }
};

template <typename Fn>
void for_each_mode(Fn&& fn) {
  for (bool anthropic : {false, true}) {
    for (bool stream : {false, true}) fn(anthropic, stream);
  }
}

std::string stop_name(bool anthropic) { return anthropic ? "end_turn" : "stop"; }
std::string length_name(bool anthropic) { return anthropic ? "max_tokens" : "length"; }

}  // namespace

// The captured #211 shape: the model quotes `</think>`, writes its answer inside the reasoning and
// ends the turn there.
ARCJET_TEST(v20_t07_stop_inside_thinking_is_continued_after_a_close) {
  Server s;
  int64_t rescues = 0;
  for_each_mode([&](bool anthropic, bool stream) {
    for (bool tools : {false, true}) {
      const Tokens first = toks("quoted `@t` inside, the answer is SAFE");
      s.engine->script('a', {{first + toks("@E")}, {toks("SAFE@E")}});
      Ask a{.anthropic = anthropic, .stream = stream, .tools = tools};
      const Reply r = ask(s.port, a);
      ASSERT_EQ(r.status, 200);
      ASSERT_EQ(r.reasoning, std::string("quoted `</think>` inside, the answer is SAFE"));
      ASSERT_EQ(r.content, std::string("SAFE"));
      ASSERT_EQ(r.finishes.size(), size_t{1});
      ASSERT_EQ(r.finishes[0], stop_name(anthropic));
      ASSERT_EQ(r.heads, size_t{stream ? 1u : 0u});
      // Every token of both parts, the close included.
      ASSERT_EQ(r.out_tokens, static_cast<int64_t>(first.size() + 1u + 4u));

      const auto& prompts = s.engine->prompts['a'];
      ASSERT_EQ(prompts.size(), size_t{2});
      ASSERT_TRUE((prompts[1] == prompts[0] + first + Tokens{kThinkClose}));
      const auto& budgets = s.engine->budgets['a'];
      ASSERT_EQ(budgets[1], budgets[0] - static_cast<uint32_t>(first.size() + 1u));
      ASSERT_EQ(s.engine->violations.load(), 0u);
      ASSERT_EQ(s.engine->contexts(), size_t{0});
      ASSERT_EQ(s.rescues(), ++rescues);
    }
  });
}

// The reviewer's cases: a quoted close with its closing backtick, and a close still undecided.
ARCJET_TEST(v20_t07_the_parsers_final_verdict_decides_whether_a_close_is_added) {
  Server s;
  for_each_mode([&](bool anthropic, bool stream) {
    const Ask a{.anthropic = anthropic, .stream = stream};
    s.engine->script('a', {{toks("a `@t`@E")}, {toks("SAFE@E")}});
    Reply r = ask(s.port, a);
    ASSERT_EQ(r.reasoning, std::string("a `</think>`"));
    ASSERT_EQ(r.content, std::string("SAFE"));
    ASSERT_TRUE(s.engine->prompts['a'][1] == s.engine->prompts['a'][0] + toks("a `@t`@t"));

    // No closing backtick: the model's own tag was the real close, nothing is added.
    s.engine->script('a', {{toks("a `@t@E")}, {toks("SAFE@E")}});
    r = ask(s.port, a);
    ASSERT_EQ(r.reasoning, std::string("a `"));
    ASSERT_EQ(r.content, std::string("SAFE"));
    ASSERT_TRUE(s.engine->prompts['a'][1] == s.engine->prompts['a'][0] + toks("a `@t"));
  });
}

// Thinking closed, only blanks, then a stop, all in one burst. Nothing changed for the model, so it
// wants to stop again: only its first token may not be a stop.
ARCJET_TEST(v20_t07_blanks_then_stop_is_continued_without_a_second_close) {
  Server s;
  for_each_mode([&](bool anthropic, bool stream) {
    const Ask a{.anthropic = anthropic, .stream = stream};
    s.engine->script('a', {{toks("ok@t\n\n@E")}, {toks("@E"), toks("SAFE@E"), toks("more")}});
    const Reply r = ask(s.port, a);
    ASSERT_EQ(r.reasoning, std::string("ok"));
    ASSERT_EQ(r.content, std::string("\n\n\nSAFE"));  // the refused stop became a newline
    ASSERT_EQ(r.finishes.size(), size_t{1});
    ASSERT_EQ(s.engine->refused, 1u);  // the stop after SAFE was not refused
    ASSERT_EQ(s.engine->prefills('a'), size_t{2});
    ASSERT_TRUE(s.engine->prompts['a'][1] == s.engine->prompts['a'][0] + toks("ok@t\n\n"));
    ASSERT_EQ(s.engine->violations.load(), 0u);
  });
  // Thinking switched off and an immediate stop: the same rule.
  s.engine->script('a', {{toks("@E")}, {toks("SAFE@E")}});
  ASSERT_EQ(ask(s.port, Ask{.extra = R"(,"reasoning_effort":"off")"}).content, std::string("SAFE"));
}

// At most one continuation: when it shows nothing either, the reply ends as it is.
ARCJET_TEST(v20_t07_a_reply_is_continued_at_most_once) {
  Server s;
  for_each_mode([&](bool anthropic, bool stream) {
    s.engine->script('a', {{toks("x@E")}, {toks("\n@E")}, {toks("never@E")}});
    const Reply r = ask(s.port, Ask{.anthropic = anthropic, .stream = stream});
    ASSERT_EQ(r.status, 200);
    ASSERT_EQ(r.reasoning, std::string("x"));
    ASSERT_EQ(r.content, std::string("\n"));
    ASSERT_EQ(r.finishes.size(), size_t{1});
    ASSERT_EQ(r.finishes[0], stop_name(anthropic));
    ASSERT_EQ(s.engine->prefills('a'), size_t{2});
    ASSERT_EQ(s.engine->violations.load(), 0u);
  });
}

// `max_tokens` covers both parts, and a reply that ended for another reason is left alone.
ARCJET_TEST(v20_t07_budget_and_other_endings) {
  Server s;
  for_each_mode([&](bool anthropic, bool stream) {
    // 'aa' + close = 3 of 4: one more token fits, then the limit ends the reply.
    Ask a{.anthropic = anthropic, .stream = stream, .max_tokens = 4u};
    a.extra = R"(,"output_config":{"effort":"high"})";
    s.engine->script('a', {{toks("aa@E")}, {toks("SAFE@E")}});
    Reply r = ask(s.port, a);
    if (!anthropic) {  // Anthropic requests carry an explicit thinking budget on top of max_tokens
      ASSERT_EQ(r.content, std::string("S"));
      ASSERT_EQ(r.finishes[0], length_name(anthropic));
      ASSERT_EQ(r.out_tokens, int64_t{4});
      // No room for a visible token after the close: no continuation.
      s.engine->script('a', {{toks("abc@E")}, {toks("SAFE@E")}});
      r = ask(s.port, a);
      ASSERT_EQ(r.content, std::string());
      ASSERT_EQ(r.finishes[0], stop_name(anthropic));
      ASSERT_EQ(r.out_tokens, int64_t{3});
      ASSERT_EQ(s.engine->prefills('a'), size_t{1});
      // A length finish inside thinking.
      s.engine->script('a', {{toks("xxxxxxxx")}, {toks("SAFE@E")}});
      r = ask(s.port, a);
      ASSERT_EQ(r.content, std::string());
      ASSERT_EQ(r.finishes[0], length_name(anthropic));
      ASSERT_EQ(s.engine->prefills('a'), size_t{1});
    }
    // A stop string as the first visible text.
    Ask b{.anthropic = anthropic, .stream = stream};
    b.extra = anthropic ? R"(,"stop_sequences":["END"])" : R"(,"stop":["END"])";
    s.engine->script('a', {{toks("x@tEND more@E")}, {toks("SAFE@E")}});
    r = ask(s.port, b);
    ASSERT_EQ(r.content, std::string());
    ASSERT_EQ(s.engine->prefills('a'), size_t{1});
    // The stop string still works in the continuation.
    s.engine->script('a', {{toks("x@E")}, {toks("SAFE END more@E")}});
    r = ask(s.port, b);
    ASSERT_EQ(r.content, std::string("SAFE "));
    ASSERT_EQ(r.finishes[0], std::string(anthropic ? "stop_sequence" : "stop"));
    ASSERT_EQ(s.engine->violations.load(), 0u);
  });
}

// The tool grammar guards the continuation from a clean start, and the call reaches the client.
ARCJET_TEST(v20_t07_tool_call_in_the_continuation) {
  Server s;
  for_each_mode([&](bool anthropic, bool stream) {
    s.engine->script('a', {{toks("I will call it@E")},
                           {toks("@O\n<function=wrong"),  // refused after "<function=": no such tool
                            toks("@E")}});
    const Reply r = ask(s.port, Ask{.anthropic = anthropic, .stream = stream, .tools = true});
    ASSERT_EQ(r.status, 200);
    ASSERT_TRUE(s.engine->refused > 0u);
    ASSERT_EQ(r.calls.size(), size_t{1});
    ASSERT_EQ(r.calls[0], std::string("get_time"));
    ASSERT_EQ(r.finishes.size(), size_t{1});
    ASSERT_EQ(r.finishes[0], std::string(anthropic ? "tool_use" : "tool_calls"));
    ASSERT_EQ(s.engine->violations.load(), 0u);
  });
}

ARCJET_TEST(v20_t07_json_answer_in_the_continuation) {
  Server s;
  for (bool stream : {false, true}) {
    s.engine->script('a', {{toks("it is 1@E")}, {toks("nonsense"), toks("{\"a\":1}@E")}});
    const Reply r = ask(
        s.port, Ask{.stream = stream, .extra = R"(,"response_format":{"type":"json_object"})"});
    ASSERT_TRUE(s.engine->refused > 0u);
    const auto j = JsonValue::parse(r.content);
    ASSERT_TRUE(j.ok());
    ASSERT_TRUE(j.value().is_object());
  }
}

// The thinking budget covers both parts: thinking opened again gets only what the first part left.
ARCJET_TEST(v20_t07_thinking_budget_covers_both_parts) {
  Server s;
  for_each_mode([&](bool anthropic, bool stream) {
    const std::string first(20, 'x');
    s.engine->script('a', {{toks(first + "@E")},
                           {toks("@T"), toks(std::string(8, 'y')), toks(std::string(8, 'y')),
                            toks(std::string(8, 'y')), toks("SAFE@E")}});
    const Reply r = ask(s.port, Ask{.anthropic = anthropic, .stream = stream, .think_budget = 32u});
    ASSERT_TRUE(r.reasoning.size() <= 32u);
    ASSERT_TRUE(r.content.ends_with("SAFE"));
    ASSERT_EQ(r.finishes.size(), size_t{1});
  });
}

std::string json_text(std::string_view s) {
  std::string out;
  for (char c : s) out += c == '\n' ? std::string("\\n") : std::string(1, c);
  return out;
}

/// The reply as a client sends it back, followed by the next user message.
std::string next_turn(bool anthropic, const Reply& r) {
  const std::string think = json_text(r.reasoning), text = json_text(r.content);
  std::string out = R"(,{"role":"assistant",)";
  if (anthropic) {
    out += R"("content":[)";
    if (!think.empty()) out += R"({"type":"thinking","thinking":")" + think + R"(","signature":""},)";
    out += R"({"type":"text","text":")" + text + R"("}])";
  } else {
    if (!think.empty()) out += R"("reasoning_content":")" + think + R"(",)";
    out += R"("content":")" + text + "\"";
  }
  return out + R"(},{"role":"user","content":"next"})";
}

/// The prompt a server without any memory of the conversation makes from the same request.
Tokens cold_prompt(const Ask& a) {
  Server cold;
  cold.engine->script(a.letter, {{toks("x@ty@E")}});
  (void)ask(cold.port, a);
  return cold.engine->prompts[a.letter][0];
}

// The next turns must tokenise the same whether the server saw the reply (warm) or not (cold).
ARCJET_TEST(v20_t07_next_turns_after_a_rescue_are_the_same_warm_and_cold) {
  const std::pair<const char*, const char*> replies[] = {
      {"plan@E", "SAFE@E"}, {"plan@E", "\nSAFE@E"}, {"@E", "SAFE@E"}};
  for (const auto& [first, second] : replies) {
    for (bool anthropic : {false, true}) {
      Server warm;
      Ask a{.anthropic = anthropic};
      warm.engine->script('a', {{toks(first)}, {toks(second)}, {toks("hm@tfine@E")}});
      Reply r = ask(warm.port, a);
      ASSERT_EQ(warm.engine->prefills('a'), size_t{2});
      ASSERT_TRUE(r.content.ends_with("SAFE"));
      for (size_t turn = 2u; turn <= 3u; ++turn) {
        a.more_messages += next_turn(anthropic, r);
        r = ask(warm.port, a);
        if (turn == 2u) {  // T08: nothing of the rescued reply is read again, padded or not
          const Tokens whole = warm.engine->prompts['a'][1] + toks(second);
          const Tokens& next = warm.engine->prompts['a'][2];
          ASSERT_TRUE(next.size() > whole.size() && std::equal(whole.begin(), whole.end(), next.begin()));
        }
        ASSERT_EQ(r.content, std::string("fine"));
        ASSERT_EQ(warm.engine->prompts['a'].size(), turn + 1u);
        // A padded answer keeps the model's own blanks while the server remembers it; cold is trimmed.
        ASSERT_EQ(warm.engine->prompts['a'][turn] == cold_prompt(a), second[0] != '\n');
      }
    }
  }
}

// The client never saw the second close, so that reply is not repeated from its tokens.
ARCJET_TEST(t08_a_rescue_with_a_dropped_close_is_written_from_the_text) {
  for (bool anthropic : {false, true}) {
    Server warm;
    Ask a{.anthropic = anthropic};
    warm.engine->script('a', {{toks("plan@E")}, {toks("S@tAFE@E")}, {toks("x@ty@E")}});
    const Reply r = ask(warm.port, a);
    ASSERT_EQ(r.content, std::string("SAFE"));
    a.more_messages = next_turn(anthropic, r);
    (void)ask(warm.port, a);
    ASSERT_TRUE(warm.engine->prompts['a'][2] == cold_prompt(a));
  }
}

// Thinking cut by its budget: `</think>` alone, as the model writes it, and the next turn goes on from there.
ARCJET_TEST(t08_a_forced_close_has_no_newline) {
  for (bool official : {true, false}) {
    if (!official) setenv("ARCJET_OFFICIAL_PROMPT", "0", 1);
    for (bool anthropic : {false, true}) {
      Server s;
      Ask a{.anthropic = anthropic, .think_budget = 12u};
      s.engine->script('a', {{toks(std::string(20, 'x')), toks("SAFE@E"), toks("SAFE@E")}, {toks("x@ty@E")}});  // the newline costs a burst
      const Reply r = ask(s.port, a);
      ASSERT_EQ(r.content.starts_with("\n"), !official);
      a.more_messages = next_turn(anthropic, r);
      (void)ask(s.port, a);
      const Tokens text = toks(r.reasoning + "@t" + r.content + "@E");
      const Tokens whole = s.engine->prompts['a'][0] + text;
      const Tokens& next = s.engine->prompts['a'][1];
      ASSERT_TRUE(next.size() > whole.size() && std::equal(whole.begin(), whole.end(), next.begin()));
      if (official) ASSERT_TRUE(next == cold_prompt(a));
      // The rescue's close follows the same rule.
      s.engine->script('b', {{toks("p@E")}, {toks("SAFE@E")}});
      (void)ask(s.port, Ask{.anthropic = anthropic, .letter = 'b'});
      ASSERT_TRUE(s.engine->prompts['b'][1] ==
                  s.engine->prompts['b'][0] + toks(official ? "p@t" : "p@t\n"));
    }
    unsetenv("ARCJET_OFFICIAL_PROMPT");
  }
}

// `<|im_start|>` shown as text in thinking: the raw control token must not come back.
ARCJET_TEST(v20_t07_next_turn_after_literal_im_start_is_the_same_warm_and_cold) {
  Server warm;
  for (bool anthropic : {false, true}) {
    Ask a{.anthropic = anthropic};
    warm.engine->script('a', {{toks("say `@S` ok@tSAFE@E")}});
    const Reply r = ask(warm.port, a);
    ASSERT_EQ(r.reasoning, std::string("say `<|im_start|>` ok"));
    ASSERT_EQ(r.content, std::string("SAFE"));
    a.more_messages = next_turn(anthropic, r);
    (void)ask(warm.port, a);
    const Tokens& next = warm.engine->prompts['a'][1];
    ASSERT_TRUE(next == cold_prompt(a));
    ASSERT_EQ(std::count(next.begin(), next.end(), kStart), std::ptrdiff_t{5});  // T08: +1, the effort turn
  }
}

// The parser's flush can release text it held back; a stop string in there ends the reply.
ARCJET_TEST(v20_t07_stop_string_found_by_the_flush_ends_the_reply) {
  Server s;
  for_each_mode([&](bool anthropic, bool stream) {
    // One backtick where two would complete the quotation: a real close, and the answer is "`".
    s.engine->script('a', {{toks("x ``@t`@E")}, {toks("SAFE@E")}});
    Ask a{.anthropic = anthropic, .stream = stream};
    a.extra = anthropic ? R"(,"stop_sequences":["`"])" : R"(,"stop":["`"])";
    const Reply r = ask(s.port, a);
    ASSERT_EQ(r.reasoning, std::string("x ``"));
    ASSERT_EQ(r.content, std::string());
    ASSERT_EQ(r.finishes.size(), size_t{1});
    ASSERT_EQ(r.finishes[0], std::string(anthropic ? "stop_sequence" : "stop"));
    ASSERT_EQ(s.engine->prefills('a'), size_t{1});
  });
}

// Going on outside a call would show the rest of the call as text, so this reply is left alone.
ARCJET_TEST(v20_t07_stop_inside_an_unfinished_tool_call_is_not_continued) {
  Server s;
  for_each_mode([&](bool anthropic, bool stream) {
    s.engine->script('a', {{toks("x@t@O\n<func@E")}, {toks("tion=get_time>@E")}});
    const Reply r = ask(s.port, Ask{.anthropic = anthropic, .stream = stream, .tools = true,
                                    .extra = R"(,"arcjet_tool_grammar":false)"});
    ASSERT_EQ(r.status, 200);
    ASSERT_EQ(r.content, std::string());
    ASSERT_EQ(s.engine->prefills('a'), size_t{1});
  });
}

// Inside thinking `<|im_start|>` is no stop token; in the continuation it is one again, so it is
// refused as the first token and ends the reply after that.
ARCJET_TEST(v20_t07_im_start_is_a_stop_again_in_the_continuation) {
  Server s;
  for_each_mode([&](bool anthropic, bool stream) {
    s.engine->script('a', {{toks("plan@E")}, {toks("@S"), toks("SAFE@Smore@E")}});
    const Reply r = ask(s.port, Ask{.anthropic = anthropic, .stream = stream});
    ASSERT_EQ(r.reasoning, std::string("plan"));
    ASSERT_EQ(r.content, std::string("\nSAFE"));  // the refused token became a newline
    ASSERT_EQ(s.engine->refused, 1u);
    ASSERT_EQ(r.finishes[0], stop_name(anthropic));
  });
}

/// Every way to cut `seq` into bursts.
std::vector<Bursts> all_splits(const Tokens& seq) {
  std::vector<Bursts> out;
  for (uint32_t mask = 0u; mask < (1u << (seq.size() - 1u)); ++mask) {
    Bursts b(1);
    for (size_t i = 0; i < seq.size(); ++i) {
      if (i > 0u && ((mask >> (i - 1u)) & 1u) != 0u) b.emplace_back();
      b.back().push_back(seq[i]);
    }
    out.push_back(std::move(b));
  }
  return out;
}

// Real model, #211: after the forced close the model writes its own `</think>` once more. It is
// refused as the first token; the first later one outside code is not shown.
ARCJET_TEST(v20_t07_stray_close_in_the_continuation_is_not_shown) {
  Server s;
  struct Case {
    const char* second;
    std::string content;
    bool refused_first = false;  // the engine first wants `</think>`, which becomes a newline
  };
  const Case cases[] = {
      {"\nSAFE@E", "\n\nSAFE", true},
      {"@t\n\nS@E", "\nS", true},            // blanks after a tag at the very start go too
      {"\n@t\n S@E", "\nS"},
      {"Pl.@t\nSA@E", "Pl.\nSA"},
      {"P@tA@tB@E", "PA</think>B"},          // only the first one
      {"`@t`b@E", "`</think>`b"},
      {"```\n@t@E", "```\n</think>"},
      {"`@t`\n@tS@E", "`</think>`\nS"},      // a quoted one does not count
  };
  for (const Case& c : cases) {
    const Tokens second = toks(c.second);
    for (Bursts bursts : all_splits(second)) {
      if (c.refused_first) bursts.insert(bursts.begin(), toks("@t"));
      for (uint32_t mode = 0u; mode < 8u; ++mode) {
        s.engine->script('a', {{toks("plan@E")}, bursts});
        const Reply r = ask(s.port, Ask{.anthropic = (mode & 1u) != 0u, .stream = (mode & 2u) != 0u,
                                        .tools = (mode & 4u) != 0u});
        ASSERT_EQ(r.reasoning, std::string("plan"));
        ASSERT_EQ(r.content, c.content);
        ASSERT_EQ(s.engine->refused, c.refused_first ? 1u : 0u);
        ASSERT_EQ(r.out_tokens,
                  static_cast<int64_t>(4u + 1u + (c.refused_first ? 1u : 0u) + second.size() - 1u));
        ASSERT_EQ(r.finishes.size(), size_t{1});
      }
    }
  }
  // A tool call after the stray close.
  const std::string call = "@O\n<function=get_time>\n</function>\n@C@E";
  for_each_mode([&](bool anthropic, bool stream) {
    for (Bursts bursts : all_splits(toks("ab@t\n"))) {
      bursts.back() = bursts.back() + toks(call);
      s.engine->script('a', {{toks("plan@E")}, bursts});
      const Reply r = ask(s.port, Ask{.anthropic = anthropic, .stream = stream, .tools = true});
      ASSERT_EQ(r.content.substr(0, 2), std::string("ab"));
      ASSERT_TRUE(r.content.find("think") == std::string::npos);
      ASSERT_EQ(r.calls.size(), size_t{1});
      ASSERT_EQ(r.finishes[0], std::string(anthropic ? "tool_use" : "tool_calls"));
      ASSERT_EQ(s.engine->refused, 0u);
    }
    // A reply that is not continued shows what it always showed.
    s.engine->script('a', {{toks("ok@t\n@t\nA@E")}});
    const Reply r = ask(s.port, Ask{.anthropic = anthropic, .stream = stream});
    ASSERT_EQ(r.content, std::string("\n</think>\nA"));
    ASSERT_EQ(s.engine->prefills('a'), size_t{1});
  });
}

// What the client is told about the prompt is about its own prompt, not about the second read.
ARCJET_TEST(v20_t07_cached_tokens_are_those_of_the_first_read) {
  Server s;
  for_each_mode([&](bool anthropic, bool stream) {
    Ask a{.anthropic = anthropic, .stream = stream};
    a.letter = static_cast<char>('a' + (anthropic ? 2 : 0) + (stream ? 1 : 0));
    s.engine->script(a.letter, {{toks("x@ty@E")}});
    const Reply plain = ask(s.port, a);
    a.text = " and more";
    s.engine->script(a.letter, {{toks("plan@E")}, {toks("SAFE@E")}});
    const Reply r = ask(s.port, a);
    ASSERT_EQ(r.content, std::string("SAFE"));
    ASSERT_TRUE(r.cached > plain.cached);
    ASSERT_TRUE(r.cached < static_cast<int64_t>(s.engine->prompts[a.letter][0].size()) - 5);
    ASSERT_TRUE(r.raw.find("\"pp_tok_s\":100") != std::string::npos);
  });
}

// The rescue must never make things worse: when the second read fails, the reply ends as it was.
ARCJET_TEST(v20_t07_failed_second_read_ends_the_reply_as_it_is) {
  Server s;
  for (bool in_chunk : {false, true}) {
    for_each_mode([&](bool anthropic, bool stream) {
      s.engine->script('a', {{toks("plan@E")}, {toks("SAFE@E")}});
      s.engine->fail('a', 2u, in_chunk);
      Reply r = ask(s.port, Ask{.anthropic = anthropic, .stream = stream});
      ASSERT_EQ(r.status, 200);
      ASSERT_EQ(r.reasoning, std::string("plan"));
      ASSERT_EQ(r.content, std::string());
      ASSERT_EQ(r.finishes.size(), size_t{1});
      ASSERT_EQ(r.finishes[0], stop_name(anthropic));
      ASSERT_EQ(r.out_tokens, int64_t{4});
      ASSERT_EQ(s.engine->violations.load(), 0u);
      ASSERT_TRUE(s.drained());
      s.engine->fail(0, 0u, false);
      s.engine->script('a', {{toks("x@ty@E")}});
      r = ask(s.port, Ask{.anthropic = anthropic, .stream = stream});
      ASSERT_EQ(r.content, std::string("y"));
    });
  }
  ASSERT_EQ(s.rescues(), int64_t{0});
}

// A client that leaves while the second prompt is read, or while the second part is written.
ARCJET_TEST(v20_t07_cancel_during_the_continuation) {
  Server s;
  for_each_mode([&](bool anthropic, bool stream) {
    const Ask a{.anthropic = anthropic, .stream = stream};
    s.engine->script('a', {{toks("plan@E")}, {toks("SAFE@E")}});
    s.engine->hold('a', 2u);
    s.engine->hold_chunks = true;  // the engine reports more to read, so the server looks up
    int fd = send_request(s.port, "POST", path_of(a), body_of(a));
    ASSERT_TRUE(s.engine->wait_held());
    ::close(fd);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));  // let the hang-up arrive
    s.engine->release();
    ASSERT_TRUE(s.drained());
    ASSERT_TRUE(s.engine->calls().ends_with("oebce"));  // the first part's end, then no decode
    s.engine->hold_chunks = false;

    Bursts endless;
    for (int i = 0; i < 390; ++i) endless.push_back(toks("y"));
    s.engine->script('a', {{toks("plan@E")}, endless});
    s.engine->step_ms = 5u;
    fd = send_request(s.port, "POST", path_of(a), body_of(a));
    for (int i = 0; i < 2000 && s.engine->prefills('a') < 2u; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    ::close(fd);
    ASSERT_TRUE(s.drained());
    s.engine->step_ms = 0u;
    const std::string calls = s.engine->calls();
    ASSERT_TRUE(calls.ends_with("oe"));
    ASSERT_TRUE(std::count(calls.begin(), calls.end(), 'd') < 380);
    ASSERT_EQ(s.engine->violations.load(), 0u);

    s.engine->script('a', {{toks("x@ty@E")}});
    ASSERT_EQ(ask(s.port, a).content, std::string("y"));
  });
}

// Rescued and normal chats at the same time, more of them than the engine takes at once.
ARCJET_TEST(v20_t07_rescues_among_other_chats) {
  Server s;
  s.engine->max_seqs = 2u;
  s.engine->step_ms = 1u;
  for (int round = 0; round < 3; ++round) {
    s.engine->script('a', {{toks("plan a"), toks("nd more@E")}, {toks("SAFE"), toks(" A@E")}});
    s.engine->script('b', {{toks("think@t"), toks("a normal"), toks(" answer@E")}});
    s.engine->script('c', {{toks("ok@t\n@E")}, {toks("SAFE"), toks(" C@E")}});
    s.engine->script('d', {{toks("think@t"), toks("another"), toks(" answer@E")}});
    const std::map<char, std::string> want = {
        {'a', "SAFE A"}, {'b', "a normal answer"}, {'c', "\nSAFE C"}, {'d', "another answer"}};
    std::map<char, Reply> got;
    for (const auto& [letter, text] : want) got[letter];
    std::vector<std::thread> clients;
    for (auto& [letter, reply] : got) {
      clients.emplace_back([&s, round, l = letter, r = &reply] {
        *r = ask(s.port, Ask{.anthropic = (l + round) % 2 == 0, .stream = l < 'c', .letter = l});
      });
    }
    for (auto& t : clients) t.join();
    for (const auto& [letter, text] : want) {
      ASSERT_EQ(got[letter].status, 200);
      ASSERT_EQ(got[letter].content, text);
      ASSERT_EQ(got[letter].finishes.size(), size_t{1});
    }
  }
  ASSERT_EQ(s.engine->violations.load(), 0u);
  ASSERT_EQ(s.engine->contexts(), size_t{0});
  ASSERT_EQ(s.rescues(), int64_t{6});
}

// A long second read keeps a stream alive; nothing is opened twice.
ARCJET_TEST(v20_t07_second_read_keeps_the_stream_alive) {
  Server s(/*keepalive_ms=*/50u);
  for (bool anthropic : {false, true}) {
    const Ask a{.anthropic = anthropic, .stream = true};
    s.engine->script('a', {{toks("plan@E")}, {toks("SAFE@E")}});
    s.engine->hold('a', 2u);
    const int fd = send_request(s.port, "POST", path_of(a), body_of(a));
    ASSERT_TRUE(s.engine->wait_held());
    const std::string beat = anthropic ? "event: ping" : R"("delta":{"role":"assistant","content":""})";
    std::string raw;
    size_t beats = 0u;
    char buf[4096];
    while (beats < 4u) {  // the engine is still held: these bytes are written during the second read
      const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
      ASSERT_TRUE(n > 0);
      raw.append(buf, static_cast<size_t>(n));
      beats = 0u;
      size_t p = raw.find("\"n\"}");  // the last letter of "plan"
      while (p != std::string::npos && (p = raw.find(beat, p)) != std::string::npos) ++beats, ++p;
    }
    s.engine->release();
    const Reply r = parse_reply(raw + read_all(fd), a);
    ASSERT_EQ(r.reasoning, std::string("plan"));
    ASSERT_EQ(r.content, std::string("SAFE"));
    ASSERT_EQ(r.heads, size_t{1});
    ASSERT_EQ(r.finishes.size(), size_t{1});
  }
}

// A picture's rows are handed to the engine once per prompt: such a reply is not continued.
ARCJET_TEST(v20_t07_picture_prompts_are_not_continued) {
  // Bytes as tokens, plus the template's control tokens and the picture placeholder.
  std::string json = R"({"model":{"type":"BPE","vocab":{"\u0120":32,"\u010a":10)";
  for (int c = 33; c < 127; ++c) {
    const std::string ch = (c == '"' || c == '\\') ? std::string("\\") + char(c) : std::string(1, char(c));
    json += ",\"" + ch + "\":" + std::to_string(c);
  }
  json += R"(},"merges":[]},"added_tokens":[{"id":248045,"content":"<|im_start|>","special":true},)"
          R"({"id":248046,"content":"<|im_end|>","special":true},)"
          R"({"id":248056,"content":"<|image_pad|>","special":true},)"
          R"({"id":248068,"content":"<think>","special":false},)"
          R"({"id":248069,"content":"</think>","special":false}]})";
  auto tok = BpeTokenizer::load_from_json_string(json);
  ASSERT_TRUE(tok.ok());
  tok.value().set_stop_tokens({kEnd, kStart});
  ::setenv("ARCJET_LITERAL_CONTROL_TEXT", "0", 1);  // lets this test spell the placeholder
  Server s(5000u, tok.value());
  s.engine->script('a', {{toks("plan@E")}, {toks("SAFE@E")}});
  const Reply r = ask(s.port, Ask{.text = "<|image_pad|>"});
  ::unsetenv("ARCJET_LITERAL_CONTROL_TEXT");
  const Tokens p = s.engine->prompts['a'][0];
  ASSERT_TRUE(std::count(p.begin(), p.end(), Qwen4Config::image_token_id) == 1);
  ASSERT_EQ(s.engine->prefills('a'), size_t{1});
  ASSERT_EQ(r.content, std::string());
  s.engine->script('a', {{toks("plan@E")}, {toks("SAFE@E")}});
  ASSERT_EQ(ask(s.port, Ask{}).content, std::string("SAFE"));
}

// A normal reply: the engine sees one prompt, the tokens, one end, and no constraint it did not have.
ARCJET_TEST(v20_t07_normal_reply_makes_the_same_engine_calls) {
  Server s;
  for_each_mode([&](bool anthropic, bool stream) {
    s.engine->script('a', {{toks("ok"), toks("@t\n\n"), toks("4@E")}});
    const Reply r = ask(s.port, Ask{.anthropic = anthropic, .stream = stream});
    ASSERT_EQ(r.content, std::string("\n\n4"));
    ASSERT_EQ(s.engine->calls(), "bc" + std::string(7, 'd') + "oe");
    ASSERT_EQ(s.engine->refused, 0u);
    ASSERT_TRUE(s.engine->prompts['a'].size() == 1u);
  });
  s.engine->script('a', {{toks("@t4@E")}});
  ASSERT_EQ(ask(s.port, Ask{.max_tokens = 4u}).content, std::string("4"));
  ASSERT_EQ(s.engine->calls(), std::string("bcdddoe"));
  ASSERT_EQ(s.engine->constrained_steps, 0u);
}

// A short answer keeps its own stop however the engine cuts it into bursts, after plain reasoning and
// after reasoning that leaves a code quote open (the parser then decides late about `</think>`).
ARCJET_TEST(v20_t07_short_answer_keeps_its_stop_for_every_burst_split) {
  Server s;
  for (const std::string reasoning : {"ok", "say `x`", "say `x", "a\n"}) {
    for (const std::string blank : {"\n\n", "\n", "", " "}) {
      const Tokens seq = toks(reasoning + "@t" + blank + "4@E");
      const size_t first = reasoning.size();
      for (uint32_t mask = 0u; mask < (1u << (seq.size() - first)); ++mask) {
        Bursts bursts(1);
        for (size_t i = 0; i < seq.size(); ++i) {
          if (i >= first && ((mask >> (i - first)) & 1u) != 0u && !bursts.back().empty()) {
            bursts.emplace_back();
          }
          bursts.back().push_back(seq[i]);
        }
        s.engine->script('a', {bursts, {toks("again@E")}});
        const Reply r = ask(s.port, Ask{.anthropic = (mask & 2u) != 0u, .stream = (mask & 1u) != 0u});
        ASSERT_EQ(r.reasoning, reasoning);
        ASSERT_EQ(r.content, blank + "4");
        ASSERT_EQ(s.engine->prefills('a'), size_t{1});
        ASSERT_EQ(s.engine->refused, 0u);
      }
    }
  }
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
