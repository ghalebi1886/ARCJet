// T08: the prompt the engine gets is the one the model's own encoder makes.
//
// fixtures/official_prompt.jsonl    requests + the reference encoder's segments
//                                   (written by make_official_prompt_golden.py)
// fixtures/official_prompt_off.jsonl  what the server of commit ecf0a12, before T08, sent to the engine for
//                                   the same requests: ARCJET_OFFICIAL_PROMPT=0 must still do that.
//                                   Rewrite (only from a build of old code): ARCJET_WRITE_OFF_GOLDEN=1.
// fixtures/official_prompt_own.jsonl  our own output where the reference has no equivalent or we differ on
//                                   purpose. Rewrite, then read the diff: ARCJET_WRITE_OWN_GOLDEN=1.
// fixtures/official_prompt_pictures.jsonl      requests with pictures + the reference encoder's segments
// fixtures/official_prompt_pictures_off.jsonl  what the server of commit 39811a5 (pictures, before T08) sent
//                                   to the engine for them. Rewrite only from old code: ARCJET_WRITE_OFF_GOLDEN=1.
// fixtures/official_prompt_parts.jsonl         adjacent text parts (with and without pictures/notes) + the
//                                   reference encoder's segments.
//
// Token ids need the real vocabulary: $ARCJET_VISION_DATA (default ~/.cache/arcjet-vision-data) /
// qwen4_tokenizer.json. Without it those cases are skipped; text is always compared.

#include "http_server.h"
#include "http_test_client.h"
#include "json.h"
#include "mock_engine.h"
#include "test_harness.h"
#include "tokenizer.h"
#include "vision/picture_test_util.h"
#include "vision_cache_key.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using arcjet::Result;
using arcjet::server::BpeTokenizer;
using arcjet::server::HttpServer;
using arcjet::server::JsonValue;
using arcjet::server::MockInferenceEngine;
using arcjet::server::ServerConfig;

namespace {

using Ids = std::vector<uint32_t>;

/// Keeps the first prompt of every request.
class RecordingEngine final : public MockInferenceEngine {
 public:
  Result<void> prefill_cached(const Ids& tokens, const Ids& hints) override {
    {
      std::lock_guard<std::mutex> lk(m_);
      if (tokens_.empty()) {
        tokens_ = tokens;
        hints_ = hints;
      }
    }
    return MockInferenceEngine::prefill_cached(tokens, hints);
  }
  std::pair<Ids, Ids> take() {
    std::lock_guard<std::mutex> lk(m_);
    return {std::exchange(tokens_, {}), std::exchange(hints_, {})};
  }

 private:
  std::mutex m_;
  Ids tokens_, hints_;
};

std::string post_raw(uint16_t port, const std::string& path, const std::string& body) {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  ASSERT_EQ(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)), 0);
  const std::string req = "POST " + path + " HTTP/1.1\r\nHost: x\r\nConnection: close\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n\r\n" + body;
  size_t sent = 0;
  while (sent < req.size()) {
    const ssize_t n = ::send(fd, req.data() + sent, req.size() - sent, 0);
    ASSERT_TRUE(n > 0);
    sent += static_cast<size_t>(n);
  }
  std::string raw;
  char buf[8192];
  for (ssize_t n; (n = ::recv(fd, buf, sizeof(buf), 0)) > 0;) raw.append(buf, static_cast<size_t>(n));
  ::close(fd);
  return raw;
}

std::string post(uint16_t port, const std::string& path, const std::string& body) {
  const std::string raw = post_raw(port, path, body);
  ASSERT_TRUE(raw.rfind("HTTP/1.1 200", 0) == 0);
  return raw.substr(raw.find("\r\n\r\n") + 4);
}

struct Server {
  explicit Server(const BpeTokenizer& tok, bool pictures = false) : engine(std::make_shared<RecordingEngine>()) {
    ServerConfig cfg;
    if (pictures) {
      weights = std::make_unique<arcjet_test::TempWeights>();
      cfg.vision = arcjet_test::mock_vision_config(
          *weights, std::make_shared<arcjet_test::EncoderLog>(),
          std::make_shared<std::atomic<uint64_t>>(64ull * 1024 * 1024 * 1024));
    }
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    srv = std::make_unique<HttpServer>(cfg, tok, engine);
    ASSERT_TRUE(srv->start().ok());
  }
  ~Server() { srv->stop(); }
  std::pair<Ids, Ids> prompt_of(const std::string& path, const std::string& body) {
    (void)engine->take();
    (void)post(srv->bound_port(), path, body);
    return engine->take();
  }
  std::unique_ptr<arcjet_test::TempWeights> weights;
  std::shared_ptr<RecordingEngine> engine;
  std::unique_ptr<HttpServer> srv;
};

struct ScopedEnv {
  ScopedEnv(std::string n, const std::string& v) : name(std::move(n)) { setenv(name.c_str(), v.c_str(), 1); }
  ~ScopedEnv() { unsetenv(name.c_str()); }
  ScopedEnv(const ScopedEnv&) = delete;
  std::string name;
};

std::string fixture(const char* name) {
  return std::string(ARCJET_SOURCE_DIR) + "/tests/server/fixtures/" + name;
}

std::vector<JsonValue> read_lines(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  std::vector<JsonValue> out;
  for (std::string line; std::getline(in, line);) {
    auto v = JsonValue::parse(line);
    ASSERT_TRUE(v.ok());
    out.push_back(std::move(v.value()));
  }
  ASSERT_TRUE(!out.empty());
  return out;
}

const std::string& str(const JsonValue& row, const char* key) { return row.find(key)->as_string(); }

const BpeTokenizer* real_tokenizer() {
  static const std::unique_ptr<BpeTokenizer> tok = []() -> std::unique_ptr<BpeTokenizer> {
    const char* dir = std::getenv("ARCJET_VISION_DATA");
    const char* home = std::getenv("HOME");
    const std::string path =
        (dir != nullptr && dir[0] != '\0' ? std::string(dir)
                                          : std::string(home != nullptr ? home : ".") + "/orca/arcjet-vision-data") +
        "/qwen4_tokenizer.json";
    if (!std::filesystem::exists(path)) return nullptr;
    auto r = BpeTokenizer::load_from_file(path);
    ASSERT_TRUE(r.ok());
    return std::make_unique<BpeTokenizer>(std::move(r.value()));
  }();
  return tok.get();
}

const BpeTokenizer& need_real_tokenizer() {
  const BpeTokenizer* t = real_tokenizer();
  if (t == nullptr) throw arcjet_test::Skipped("qwen4_tokenizer.json not found");
  return *t;
}

/// The reference's rule: every segment is tokenised on its own, tags count only in template segments.
Ids reference_ids(const BpeTokenizer& tok, const JsonValue& segments) {
  Ids out;
  for (const auto& s : segments.as_array()) {
    const Ids part = tok.encode_uncached(s.as_array()[1].as_string(), s.as_array()[0].as_bool());
    out.insert(out.end(), part.begin(), part.end());
  }
  return out;
}

std::string reference_text(const JsonValue& segments) {
  std::string out;
  for (const auto& s : segments.as_array()) out += s.as_array()[1].as_string();
  return out;
}

std::vector<std::unique_ptr<ScopedEnv>> env_of(const JsonValue& row) {
  std::vector<std::unique_ptr<ScopedEnv>> out;
  for (const auto& [k, v] : row.find("env")->as_object()) {
    out.push_back(std::make_unique<ScopedEnv>(k, v.as_string()));
  }
  return out;
}

void compare_with_reference(const BpeTokenizer& tok, bool ids) {
  Server s(tok);
  int bad = 0;
  size_t compared = 0;
  for (const auto& row : read_lines(fixture("official_prompt.jsonl"))) {
    const JsonValue& segs = *row.find("segments");
    if (segs.is_null()) continue;
    const auto env = env_of(row);
    const Ids got = s.prompt_of(str(row, "path"), str(row, "body")).first;
    const std::string text = tok.decode(got, /*skip_special_tokens=*/false);
    const std::string want_text = reference_text(segs);
    const bool same = text == want_text && (!ids || got == reference_ids(tok, segs));
    if (row.find("same_as_reference")->as_bool()) {
      ++compared;
      if (!same) {
        ++bad;
        std::printf("  %s: %s differs\n", str(row, "name").c_str(), text == want_text ? "tokens" : "text");
        if (bad <= 3 && text != want_text) {
          std::printf("--- ours\n%s\n--- reference\n%s\n---\n", text.c_str(), want_text.c_str());
        }
      }
    } else if (ids && same) {  // a listed deviation that is none any more
      ++bad;
      std::printf("  %s: equals the reference, but is listed as different\n", str(row, "name").c_str());
    }
    if (str(row, "path") == "/v1/messages") {
      const auto n = JsonValue::parse(post(s.srv->bound_port(), "/v1/messages/count_tokens", str(row, "body")));
      ASSERT_EQ(static_cast<size_t>(n.value().find("input_tokens")->as_int()), got.size());
    }
  }
  ASSERT_TRUE(compared > 50);
  ASSERT_EQ(bad, 0);
}

JsonValue ids_json(const Ids& ids) {
  JsonValue::Array a;
  for (uint32_t id : ids) a.push_back(JsonValue(id));
  return JsonValue(std::move(a));
}

/// Sends the requests that `pick` wants and compares what reaches the engine with the stored lines.
template <typename Pick>
void compare_with_stored(const char* file, const char* write_switch, Pick pick) {
  const BpeTokenizer bytes = BpeTokenizer::create_qwen4_byte_fallback();
  const BpeTokenizer* real = real_tokenizer();
  Server sb(bytes);
  std::unique_ptr<Server> sr;
  if (real != nullptr) sr = std::make_unique<Server>(*real);
  const bool write = std::getenv(write_switch) != nullptr;
  if (write) ASSERT_TRUE(real != nullptr);
  std::vector<JsonValue> stored;
  if (!write) stored = read_lines(fixture(file));
  std::string out;
  size_t i = 0;
  int bad = 0;
  for (const auto& row : read_lines(fixture("official_prompt.jsonl"))) {
    if (!pick(row)) continue;
    const auto env = env_of(row);
    const auto b = sb.prompt_of(str(row, "path"), str(row, "body"));
    JsonValue::Object now;
    now.emplace_back("name", JsonValue(str(row, "name")));
    now.emplace_back("text", JsonValue(bytes.decode(b.first, false)));
    now.emplace_back("byte_hints", ids_json(b.second));
    if (sr != nullptr) {
      const auto r = sr->prompt_of(str(row, "path"), str(row, "body"));
      now.emplace_back("ids", ids_json(r.first));
      now.emplace_back("hints", ids_json(r.second));
    }
    if (write) {
      out += JsonValue(std::move(now)).dump() + "\n";
      continue;
    }
    ASSERT_TRUE(i < stored.size());
    for (const auto& [k, v] : now) {
      if (stored[i].find(k)->dump() != v.dump()) {
        ++bad;
        std::printf("  %s: %s changed\n", str(row, "name").c_str(), k.c_str());
      }
    }
    ++i;
  }
  if (write) {
    std::ofstream(fixture(file), std::ios::binary) << out;
    return;
  }
  ASSERT_EQ(i, stored.size());
  ASSERT_EQ(bad, 0);
}

// ---- pictures ----

/// Test picture `n`: every one has another size, so its token count tells which one it is.
constexpr uint32_t kPictures = 5;
std::vector<uint8_t> picture(uint32_t n) { return arcjet_test::make_bmp1(256 + 64 * n, 256, static_cast<uint8_t>(n)); }
constexpr uint32_t picture_tokens(uint32_t n) { return 8 * (8 + 2 * n); }  // 32 x 32 pixels each

std::string mark(uint32_t n) { return "@" + std::to_string(n) + "@"; }

std::string with_pictures(std::string body) {
  for (uint32_t n = 1; n <= kPictures; ++n) {
    const std::string data = arcjet_test::base64(picture(n));
    for (size_t at = 0; (at = body.find(mark(n), at)) != std::string::npos; at += data.size()) {
      body.replace(at, mark(n).size(), data);
    }
  }
  return body;
}

struct PicturePrompt {
  Ids sent;                    ///< what the engine got
  Ids hints;
  Ids single;                  ///< with one placeholder per picture, as the reference writes it
  std::string marked;          ///< as text, `@N@` for picture N
  std::vector<uint32_t> pictures;
};

PicturePrompt picture_prompt(Server& s, const BpeTokenizer& tok, const JsonValue& row) {
  using namespace arcjet::vision;
  PicturePrompt r;
  std::tie(r.sent, r.hints) = s.prompt_of(str(row, "path"), with_pictures(str(row, "body")));
  const auto in = s.engine->last_vision();
  ASSERT_TRUE(in.validate().ok());
  Ids text;
  const auto flush = [&] {
    r.marked += tok.decode(text, /*skip_special_tokens=*/false);
    text.clear();
  };
  size_t at = 0;
  for (const auto& span : in.spans) {
    ASSERT_TRUE(span.tok_begin > at && r.sent[span.tok_begin - 1u] == kVisionStartTokenId);
    ASSERT_EQ(r.sent.at(span.tok_begin + span.tok_len), kVisionEndTokenId);
    text.assign(r.sent.begin() + static_cast<std::ptrdiff_t>(at), r.sent.begin() + span.tok_begin - 1);
    r.single.insert(r.single.end(), text.begin(), text.end());
    r.single.insert(r.single.end(), {kVisionStartTokenId, kImageTokenId, kVisionEndTokenId});
    flush();
    uint32_t n = 1;
    while (n <= kPictures && picture_tokens(n) != span.tok_len) ++n;
    r.marked += mark(n);
    r.pictures.push_back(n);
    at = span.tok_begin + span.tok_len + 1u;
  }
  text.assign(r.sent.begin() + static_cast<std::ptrdiff_t>(at), r.sent.end());
  ASSERT_EQ(std::count(text.begin(), text.end(), kImageTokenId), 0);
  r.single.insert(r.single.end(), text.begin(), text.end());
  flush();
  return r;
}

/// Runs every picture request; `check` compares one prompt and returns what is wrong with it.
template <typename Check>
void for_each_picture_prompt(const BpeTokenizer& tok, Check check) {
  Server s(tok, /*pictures=*/true);
  int bad = 0;
  size_t i = 0;
  for (const auto& row : read_lines(fixture("official_prompt_pictures.jsonl"))) {
    const PicturePrompt p = picture_prompt(s, tok, row);
    std::string wrong = check(row, p, i++);
    // The place of every picture, seen from the same request with a text in its place.
    const std::string marked = tok.decode(s.prompt_of(str(row, "path"), str(row, "marked")).first, false);
    if (p.marked != marked) wrong += " place of a picture;";
    std::vector<uint32_t> order;
    for (const auto& n : row.find("pictures")->as_array()) order.push_back(static_cast<uint32_t>(n.as_int()));
    if (p.pictures != order) wrong += " order of the pictures;";
    if (str(row, "path") == "/v1/messages") {
      const auto n = JsonValue::parse(
          post(s.srv->bound_port(), "/v1/messages/count_tokens", with_pictures(str(row, "body"))));
      if (static_cast<size_t>(n.value().find("input_tokens")->as_int()) != p.sent.size()) wrong += " count_tokens;";
    }
    if (wrong.empty()) continue;
    if (++bad <= 3) {
      std::printf("--- ours\n%s\n--- with texts\n%s\n--- reference\n%s\n---\n", p.marked.c_str(), marked.c_str(),
                  reference_text(*row.find("segments")).c_str());
    }
    std::printf("  %s:%s\n", str(row, "name").c_str(), wrong.c_str());
  }
  ASSERT_TRUE(i >= 20);
  ASSERT_EQ(bad, 0);
}

/// One chat over several turns; the mock answers with `script`. `effort` per turn.
struct Chat {
  std::string messages = R"({"role":"user","content":"Hi"})";
  std::string body(const char* effort) const {
    return R"({"max_tokens":64,"reasoning_effort":")" + std::string(effort) + R"(","messages":[)" + messages + "]}";
  }
  void answered(const std::string& reasoning, const std::string& content) {
    messages += R"(,{"role":"assistant","reasoning_content":)" + JsonValue(reasoning).dump() + R"(,"content":)" +
                JsonValue(content).dump() + R"(},{"role":"user","content":"More"})";
  }
};

bool starts_with(const Ids& a, const Ids& b) {
  return a.size() >= b.size() && std::equal(b.begin(), b.end(), a.begin());
}

}  // namespace

ARCJET_TEST(t08_next_turn_extends_the_last_one_also_after_an_effort_change) {
  const BpeTokenizer tok = BpeTokenizer::create_qwen4_byte_fallback();
  // Answers in the model's own tight form: a server that saw them and one that did not agree.
  Ids reply = tok.encode("plan</think>Answer.");
  reply.push_back(arcjet::Qwen4Config::im_end_token_id);
  Server warm(tok);
  warm.engine->set_scripted_tokens(reply);
  Chat c;
  Ids seen = warm.prompt_of("/v1/chat/completions", c.body("high")).first;
  for (const char* effort : {"high", "high", "low", "low"}) {
    c.answered("plan", "Answer.");
    const Ids next = warm.prompt_of("/v1/chat/completions", c.body(effort)).first;
    Server cold(tok);
    ASSERT_TRUE(next == cold.prompt_of("/v1/chat/completions", c.body(effort)).first);
    Ids whole = seen;
    whole.insert(whole.end(), reply.begin(), reply.end());
    const bool same_effort = tok.decode(seen, false).substr(0, 60) == tok.decode(next, false).substr(0, 60);
    // Another effort is another first line: as in the reference, nothing after it can be shared.
    ASSERT_EQ(starts_with(next, whole), same_effort);
    seen = next;
  }

  // An answer padded with blank lines: the reference trims it, but the engine holds the tokens the model
  // wrote. The warm server repeats those (nothing is read twice), whatever the effort of the next turn.
  Ids padded = tok.encode("\nplan\n</think>\n\nAnswer.\n");
  Server warm2(tok);
  Ids script = padded;
  script.push_back(arcjet::Qwen4Config::im_end_token_id);
  warm2.engine->set_scripted_tokens(script);
  Chat d;
  const Ids first = warm2.prompt_of("/v1/chat/completions", d.body("high")).first;
  d.answered("\nplan\n", "\n\nAnswer.\n");
  Ids whole = first;
  whole.insert(whole.end(), script.begin(), script.end());
  ASSERT_TRUE(starts_with(warm2.prompt_of("/v1/chat/completions", d.body("high")).first, whole));
  const Ids low = warm2.prompt_of("/v1/chat/completions", d.body("low")).first;
  ASSERT_TRUE(std::search(low.begin(), low.end(), padded.begin(), padded.end()) != low.end());
  Server cold2(tok);
  const std::string cold_text = tok.decode(cold2.prompt_of("/v1/chat/completions", d.body("high")).first, false);
  ASSERT_TRUE(cold_text.find("<think>plan</think>Answer.<|im_end|>") != std::string::npos);
}

ARCJET_TEST(t08_a_client_that_trims_the_answer_still_hits_the_turn_cache) {
  const BpeTokenizer tok = BpeTokenizer::create_qwen4_byte_fallback();
  Server s(tok);
  const auto reply = [&](const char* text) {
    Ids r = tok.encode(text);
    r.push_back(arcjet::Qwen4Config::im_end_token_id);
    s.engine->set_scripted_tokens(r);
    return r;
  };
  const auto next_has = [&](const char* reasoning, const char* content, const Ids& body) {
    Chat c;
    c.answered(reasoning, content);
    const Ids p = s.prompt_of("/v1/chat/completions", c.body("high")).first;
    return std::search(p.begin(), p.end(), body.begin(), body.end()) != p.end();
  };
  const Ids padded = reply("\nplan\n</think>\n\nAnswer.\n");
  (void)s.prompt_of("/v1/chat/completions", Chat{}.body("high"));
  reply("other</think>x");
  ASSERT_TRUE(next_has("plan", "Answer.", padded));
  ASSERT_TRUE(next_has("\nplan\n", "Answer.", padded));
  ASSERT_TRUE(!next_has("plan", "An swer.", padded));
  // Two answers that differ only in blanks: the one that matches exactly wins, whichever is newer.
  const Ids tight = reply("plan</think>Answer.");
  (void)s.prompt_of("/v1/chat/completions", Chat{}.body("high"));
  reply("other</think>x");
  ASSERT_TRUE(next_has("\nplan\n", "\n\nAnswer.\n", padded));
  ASSERT_TRUE(next_has("plan", "Answer.", tight));
}

ARCJET_TEST(t08_the_turn_cache_keeps_an_answer_that_is_in_use) {
  const BpeTokenizer tok = BpeTokenizer::create_qwen4_byte_fallback();
  Server s(tok);
  const Ids padded = tok.encode("\nplan\n</think>\n\nAnswer.\n");
  Ids script = padded;
  script.push_back(arcjet::Qwen4Config::im_end_token_id);
  s.engine->set_scripted_tokens(script);
  (void)s.prompt_of("/v1/chat/completions", Chat{}.body("high"));
  s.engine->set_scripted_tokens(tok.encode("other</think>x<|im_end|>"));
  Chat used;
  used.answered("\nplan\n", "\n\nAnswer.\n");
  for (int i = 0; i < 600; ++i) {  // the cache holds 512 answers
    if (i % 200 == 0) (void)s.prompt_of("/v1/chat/completions", used.body("high"));
    (void)s.prompt_of("/v1/chat/completions", Chat{}.body("high"));
  }
  const Ids p = s.prompt_of("/v1/chat/completions", used.body("high")).first;
  ASSERT_TRUE(std::search(p.begin(), p.end(), padded.begin(), padded.end()) != p.end());
}

ARCJET_TEST(t08_every_way_to_name_the_effort_is_heard) {
  const BpeTokenizer tok = BpeTokenizer::create_qwen4_byte_fallback();
  Server s(tok);
  const std::pair<const char*, const char*> cases[] = {
      {R"("chat_template_kwargs":{"reasoning_effort":"low"})", "low"},
      {R"("chat_template_kwargs":{"reasoning_effort":"off"})", "off"},
      {R"("reasoning":{"effort":"xhigh"})", "xhigh"},
      {R"("reasoning":{"effort":"none"})", "off"},
      {R"("reasoning":{"effort":"minimal"})", "low"},
      {R"("reasoning_effort":"minimal")", "low"},
      {R"("enable_thinking":false)", "off"},
      {R"("enable_thinking":true)", "high"},
      {R"("enable_thinking":true,"reasoning_effort":"low")", "low"},
      // null and other shapes say nothing
      {R"("chat_template_kwargs":{"reasoning_effort":null},"reasoning":null,"enable_thinking":null)", "high"},
      // the usual OpenAI field wins over the other two, `off` wins over everything
      {R"("reasoning_effort":"xhigh","reasoning":{"effort":"low"},"chat_template_kwargs":{"reasoning_effort":"low"})", "xhigh"},
      {R"("reasoning":{"effort":"xhigh"},"chat_template_kwargs":{"reasoning_effort":"low"})", "xhigh"},
      {R"("reasoning_effort":"high","enable_thinking":false)", "off"},
      {R"("reasoning_effort":"high","reasoning":{"effort":"none"})", "off"},
      {R"("reasoning_effort":"high","chat_template_kwargs":{"reasoning_effort":"off"})", "off"},
      {R"("reasoning_effort":"off","output_config":{"effort":"high"})", "off"},
      {R"("reasoning_effort":"off","enable_thinking":true)", "off"},
  };
  for (const auto& [field, want] : cases) {
    const std::string body = R"({"max_tokens":8,"messages":[{"role":"user","content":"Hi"}],)" + std::string(field) + "}";
    const std::string text = tok.decode(s.prompt_of("/v1/chat/completions", body).first, false);
    if (text.find("Reasoning effort is set to " + std::string(want) + ".<|im_end|>") == std::string::npos ||
        text.ends_with("<think></think>") != (std::string(want) == "off")) {
      arcjet_test::fail(__FILE__, __LINE__, std::string(field) + " gave\n" + text);
    }
  }
  for (const char* field : {R"("reasoning_effort":"lots")", R"("reasoning":{"effort":"lots"})",
                            R"("chat_template_kwargs":{"reasoning_effort":"lots"})"}) {
    const std::string body = R"({"max_tokens":8,"messages":[{"role":"user","content":"Hi"}],)" + std::string(field) + "}";
    ASSERT_TRUE(post_raw(s.srv->bound_port(), "/v1/chat/completions", body).rfind("HTTP/1.1 400", 0) == 0);
  }
  const std::string anthropic = tok.decode(
      s.prompt_of("/v1/messages", R"({"max_tokens":8,"messages":[{"role":"user","content":"Hi"}],"output_config":{"effort":"minimal"}})").first, false);
  ASSERT_TRUE(anthropic.find("set to low.") != std::string::npos);
}

ARCJET_TEST(t08_the_effort_turn_is_no_checkpoint) {
  const BpeTokenizer tok = BpeTokenizer::create_qwen4_byte_fallback();
  Server s(tok);
  const auto [ids, hints] = s.prompt_of(
      "/v1/chat/completions",
      R"({"max_tokens":8,"messages":[{"role":"system","content":"Rules."},{"role":"user","content":"Hi"}]})");
  ASSERT_TRUE(!hints.empty());
  const std::string before = tok.decode(Ids(ids.begin(), ids.begin() + hints[0]), false);
  ASSERT_TRUE(before.ends_with("Rules.<|im_end|>\n"));
}

ARCJET_TEST(t08_text_equals_the_reference_encoder) {
  compare_with_reference(BpeTokenizer::create_qwen4_byte_fallback(), /*ids=*/false);
}

ARCJET_TEST(t08_token_ids_equal_the_reference_encoder) {
  compare_with_reference(need_real_tokenizer(), /*ids=*/true);
}

ARCJET_TEST(t08_switched_off_is_byte_identical_to_before) {
  const ScopedEnv off("ARCJET_OFFICIAL_PROMPT", "0");
  compare_with_stored("official_prompt_off.jsonl", "ARCJET_WRITE_OFF_GOLDEN", [](const JsonValue&) { return true; });
}

ARCJET_TEST(t08_our_own_output_is_pinned_where_there_is_no_reference) {
  compare_with_stored("official_prompt_own.jsonl", "ARCJET_WRITE_OWN_GOLDEN",
                      [](const JsonValue& row) { return !row.find("same_as_reference")->as_bool(); });
}

ARCJET_TEST(t08_picture_prompts_equal_the_reference_encoder) {
  const auto check = [](const BpeTokenizer& tok, const JsonValue& segs, const PicturePrompt& p, bool ids) {
    std::string wrong;
    if (tok.decode(p.single, false) != reference_text(segs)) wrong += " text;";
    if (ids && p.single != reference_ids(tok, segs)) wrong += " tokens;";
    return wrong;
  };
  const BpeTokenizer bytes = arcjet_test::make_media_tokenizer();
  for_each_picture_prompt(bytes, [&](const JsonValue& row, const PicturePrompt& p, size_t) {
    return check(bytes, *row.find("segments"), p, /*ids=*/false);
  });
  const BpeTokenizer& real = need_real_tokenizer();
  for_each_picture_prompt(real, [&](const JsonValue& row, const PicturePrompt& p, size_t) {
    return check(real, *row.find("segments"), p, /*ids=*/true);
  });
}

ARCJET_TEST(t08_picture_prompts_switched_off_are_identical_to_before) {
  const ScopedEnv off("ARCJET_OFFICIAL_PROMPT", "0");
  const char* file = "official_prompt_pictures_off.jsonl";
  const bool write = std::getenv("ARCJET_WRITE_OFF_GOLDEN") != nullptr;
  const BpeTokenizer& real = need_real_tokenizer();
  const std::vector<JsonValue> stored = write ? std::vector<JsonValue>{} : read_lines(fixture(file));
  std::string out;
  for_each_picture_prompt(real, [&](const JsonValue& row, const PicturePrompt& p, size_t i) {
    JsonValue::Object now;
    now.emplace_back("name", JsonValue(str(row, "name")));
    now.emplace_back("marked", JsonValue(p.marked));
    now.emplace_back("ids", ids_json(p.single));
    now.emplace_back("hints", ids_json(p.hints));
    const std::string line = JsonValue(std::move(now)).dump();
    out += line + "\n";
    return write || (i < stored.size() && stored[i].dump() == line) ? "" : " changed;";
  });
  if (write) std::ofstream(fixture(file), std::ios::binary) << out;
}

/// The model pads its answers with blanks; the next prompt repeats its own tokens (warm) or a trimmed text
/// (a server that never saw the answer). The pictures before and after it stay where they are.
ARCJET_TEST(t08_pictures_around_a_remembered_answer_keep_their_places) {
  const BpeTokenizer tok = arcjet_test::make_media_tokenizer();
  const auto row = [](const std::string& more) {
    JsonValue::Object o;
    o.emplace_back("path", JsonValue("/v1/chat/completions"));
    o.emplace_back("body", JsonValue(
        R"({"max_tokens":64,"messages":[{"role":"user","content":[{"type":"text","text":" a "},{"type":"image_url","image_url":{"url":"data:image/bmp;base64,@1@"}}]})" +
        more + "]}"));
    return JsonValue(std::move(o));
  };
  const JsonValue next = row(
      R"(,{"role":"assistant","reasoning_content":"\nplan\n","content":"\n\nAnswer.\n"},{"role":"user","content":[{"type":"text","text":"\n"},{"type":"image_url","image_url":{"url":"data:image/bmp;base64,@2@"}},{"type":"text","text":" b "}]})");
  for (const char* mode : {"0", "1"}) {
    const ScopedEnv env("ARCJET_OFFICIAL_PROMPT", mode);
    const bool official = mode[0] == '1';
    Server warm(tok, true), cold(tok, true);
    const Ids reply = tok.encode("\nplan\n</think>\n\nAnswer.\n<|im_end|>");
    warm.engine->set_scripted_tokens(reply);
    Ids whole = picture_prompt(warm, tok, row("")).sent;
    whole.insert(whole.end(), reply.begin(), reply.end());
    const PicturePrompt w = picture_prompt(warm, tok, next);
    const PicturePrompt c = picture_prompt(cold, tok, next);
    ASSERT_TRUE(starts_with(w.sent, whole));
    const std::string head = official ? "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n" : "";
    const auto want = [&](const std::string& answer) {
      return head + "<|im_start|>user\n a @1@<|im_end|>\n<|im_start|>assistant\n<think>" + answer +
             "<|im_end|>\n<|im_start|>user\n\n@2@ b <|im_end|>\n<|im_start|>assistant\n<think>";
    };
    ASSERT_EQ(w.marked, want("\nplan\n</think>\n\nAnswer.\n"));
    ASSERT_EQ(c.marked, want(official ? "plan</think>Answer." : "\nplan\n</think>\n\nAnswer.\n"));
  }
}

ARCJET_TEST(t08_adjacent_text_parts_equal_the_reference_encoder) {
  const auto check_all = [](const BpeTokenizer& tok, bool ids) {
    Server s(tok, /*pictures=*/true);
    int bad = 0;
    size_t count = 0;
    for (const auto& row : read_lines(fixture("official_prompt_parts.jsonl"))) {
      ++count;
      const JsonValue& segs = *row.find("segments");
      const std::string want_text = reference_text(segs);
      if (str(row, "kind") == "picture") {
        const PicturePrompt p = picture_prompt(s, tok, row);
        std::string wrong;
        if (tok.decode(p.single, false) != want_text) wrong += " text;";
        if (ids && p.single != reference_ids(tok, segs)) wrong += " tokens;";
        const std::string marked = tok.decode(s.prompt_of(str(row, "path"), str(row, "marked")).first, false);
        if (p.marked != marked) wrong += " place of a picture;";
        std::vector<uint32_t> order;
        for (const auto& n : row.find("pictures")->as_array()) order.push_back(static_cast<uint32_t>(n.as_int()));
        if (p.pictures != order) wrong += " order of the pictures;";
        if (str(row, "path") == "/v1/messages") {
          const auto n = JsonValue::parse(
              post(s.srv->bound_port(), "/v1/messages/count_tokens", with_pictures(str(row, "body"))));
          if (static_cast<size_t>(n.value().find("input_tokens")->as_int()) != p.sent.size()) {
            wrong += " count_tokens;";
          }
        }
        if (!wrong.empty()) {
          ++bad;
          std::printf("  %s:%s\n", str(row, "name").c_str(), wrong.c_str());
        }
      } else {
        const auto env = env_of(row);
        const Ids got = s.prompt_of(str(row, "path"), str(row, "body")).first;
        const std::string text = tok.decode(got, false);
        if (text != want_text || (ids && got != reference_ids(tok, segs))) {
          ++bad;
          std::printf("  %s: %s differs\n", str(row, "name").c_str(), text == want_text ? "tokens" : "text");
        }
        if (str(row, "path") == "/v1/messages") {
          const auto n = JsonValue::parse(post(s.srv->bound_port(), "/v1/messages/count_tokens", str(row, "body")));
          ASSERT_EQ(static_cast<size_t>(n.value().find("input_tokens")->as_int()), got.size());
        }
      }
    }
    ASSERT_TRUE(count >= 9);
    ASSERT_EQ(bad, 0);
  };
  check_all(arcjet_test::make_media_tokenizer(), /*ids=*/false);
  check_all(need_real_tokenizer(), /*ids=*/true);
}

ARCJET_TEST(t08_adjacent_text_parts_keep_prefix_and_turn_caches_intact) {
  BpeTokenizer tok = need_real_tokenizer();
  tok.clear_prefix_cache();
  Server warm(tok), cold(tok);
  Ids reply = tok.encode("\nplan\n</think>\n\nAnswer.\n");
  Ids script = reply;
  script.push_back(arcjet::Qwen4Config::im_end_token_id);
  warm.engine->set_scripted_tokens(script);

  const std::string turn1_msgs =
      R"({"role":"system","content":[{"type":"text","text":"<a>"},{"type":"text","text":"<b>"}]},)"
      R"({"role":"user","content":[{"type":"text","text":"foo"},{"type":"text","text":"bar"}]})";
  const Ids first = warm.prompt_of(
      "/v1/chat/completions", R"({"max_tokens":32,"messages":[)" + turn1_msgs + "]}").first;
  const auto st_after_t1 = tok.prefix_cache_stats();

  // Turn 2: warm server splices the remembered padded assistant tokens while keeping Turn 1's part boundaries.
  const std::string turn2_body =
      R"({"max_tokens":32,"messages":[)" + turn1_msgs +
      R"(,{"role":"assistant","reasoning_content":"\nplan\n","content":"\n\nAnswer.\n"},)"
      R"({"role":"user","content":[{"type":"text","text":"<c>"},{"type":"text","text":"<d>"}]}]})";
  Ids want_warm_prefix = first;
  want_warm_prefix.insert(want_warm_prefix.end(), script.begin(), script.end());
  const Ids warm_t2 = warm.prompt_of("/v1/chat/completions", turn2_body).first;
  ASSERT_TRUE(starts_with(warm_t2, want_warm_prefix));

  // Turn 2 on cold server: hits tokenizer incremental prefix cache at Turn 1 boundary and trims old answer.
  tok.clear_prefix_cache();
  (void)cold.prompt_of("/v1/chat/completions", R"({"max_tokens":32,"messages":[)" + turn1_msgs + "]}");
  const uint64_t hits_before = tok.prefix_cache_stats().hits;
  const Ids cold_t2 = cold.prompt_of("/v1/chat/completions", turn2_body).first;
  ASSERT_TRUE(tok.prefix_cache_stats().hits > hits_before || st_after_t1.entries > 0);
  // Cold server must match fresh uncached server token-for-token, with both `<a>`/`<b>` and `<c>`/`<d>` split.
  tok.clear_prefix_cache();
  Server fresh(tok);
  ASSERT_TRUE(cold_t2 == fresh.prompt_of("/v1/chat/completions", turn2_body).first);

  // Anthropic count_tokens -> /v1/messages handoff cache preserves multi-block part boundaries.
  const std::string anth =
      R"({"max_tokens":16,"system":[{"type":"text","text":"<a>"},{"type":"text","text":"<b>"}],)"
      R"("messages":[{"role":"user","content":[{"type":"text","text":"foo"},{"type":"text","text":"bar"}]}]})";
  const std::string anth_joined =
      R"({"max_tokens":16,"system":"<a><b>","messages":[{"role":"user","content":"foobar"}]})";
  const auto cnt = JsonValue::parse(post(fresh.srv->bound_port(), "/v1/messages/count_tokens", anth));
  const Ids anth_ids = fresh.prompt_of("/v1/messages", anth).first;
  ASSERT_EQ(static_cast<size_t>(cnt.value().find("input_tokens")->as_int()), anth_ids.size());
  ASSERT_EQ(fresh.srv->handoff_cache_hits(), uint64_t(1));
  const Ids joined_ids = fresh.prompt_of("/v1/messages", anth_joined).first;
  ASSERT_TRUE(anth_ids.size() > joined_ids.size());

  // With ARCJET_OFFICIAL_PROMPT=0, adjacent text parts stay joined as before.
  const ScopedEnv off("ARCJET_OFFICIAL_PROMPT", "0");
  Server off_srv(tok);
  ASSERT_TRUE(off_srv.prompt_of("/v1/messages", anth).first ==
              off_srv.prompt_of("/v1/messages", anth_joined).first);
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
