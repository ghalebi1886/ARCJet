#include "http_server.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#if defined(__linux__)
#include <sys/sysmacros.h>
#endif
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <sstream>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef __APPLE__
#include <mach/mach.h>
#endif

#include "chat_template.h"
#include "json.h"
#include "picture_parts.h"
#include "prefill_keepalive.h"
#include "tool_grammar.h"
#include "tool_parser.h"
#include "video_parts.h"
#include "vision_cache_key.h"
#include "vision_prompt.h"
#include "ze_arena.h"

namespace arcjet::server {
namespace {

constexpr size_t kMaxHeaderBytes = 64 * 1024;
constexpr size_t kMaxBodyBytes = 16 * 1024 * 1024;
constexpr size_t kMaxPictureBodyBytes = 48 * 1024 * 1024;  // V07: bodies that carry pictures
constexpr size_t kMaxMediaBodyBytes = 96 * 1024 * 1024;    // 11e: bodies that carry video/media
constexpr auto kReadDeadline = std::chrono::seconds(30);
constexpr auto kLargeBodyDeadline = std::chrono::seconds(120);
constexpr size_t kLargeBodyProgress = 256 * 1024;  // per `large_body_stall_ms`
constexpr size_t kMaxRequestJsonValues = 1000000;  // large bodies only; a chat of 200K tokens has a few thousand
constexpr size_t kMaxConcurrentConnections = 128;
const std::string kTooManyPictures = "too many pictures in one request (at most " +
                                     std::to_string(kMaxPictureParts) + " picture parts)";
const std::string kTooManyVideos = "too many videos in one request (at most " +
                                   std::to_string(kMaxVideoParts) + " video parts)";
constexpr const char* kTooMuchText = "Request body exceeds 16 MiB limit without its pictures";

class StopStringFilter {
 public:
  struct Result {
    std::string emit;
    bool stopped = false;
    std::string matched_stop;
  };

  explicit StopStringFilter(const std::vector<std::string>& stops) : stops_(stops) {
    for (const auto& s : stops_) {
      if (s.size() > max_len_) max_len_ = s.size();
    }
  }

  Result push(std::string_view chunk) {
    if (stops_.empty()) {
      return {std::string(chunk), false, {}};
    }
    buf_.append(chunk);

    size_t earliest = std::string::npos;
    std::string matched;
    for (const auto& s : stops_) {
      auto pos = buf_.find(s);
      if (pos != std::string::npos && pos < earliest) {
        earliest = pos;
        matched = s;
      }
    }
    if (earliest != std::string::npos) {
      std::string out = buf_.substr(0, earliest);
      buf_.clear();
      return {std::move(out), true, std::move(matched)};
    }

    size_t hold = max_prefix_suffix_len();
    size_t emit_len = buf_.size() - hold;
    std::string out;
    if (emit_len > 0) {
      out = buf_.substr(0, emit_len);
      buf_.erase(0, emit_len);
    }
    return {std::move(out), false, {}};
  }

  std::string flush() { return std::exchange(buf_, std::string{}); }

 private:
  size_t max_prefix_suffix_len() const noexcept {
    if (max_len_ <= 1 || buf_.empty()) return 0;
    size_t limit = std::min(buf_.size(), max_len_ - 1);
    for (size_t len = limit; len > 0; --len) {
      std::string_view suffix(buf_.data() + buf_.size() - len, len);
      for (const auto& s : stops_) {
        if (s.size() > len && std::string_view(s).substr(0, len) == suffix) {
          return len;
        }
      }
    }
    return 0;
  }

  const std::vector<std::string>& stops_;
  size_t max_len_ = 0;
  std::string buf_;
};

std::string to_lower_ascii(std::string_view s) {
  std::string out(s);
  for (char& c : out) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return out;
}

// Collect Qwen4 chat turn boundaries (`<|im_end|>` + trailing newline if present) as prefix
// checkpoint hints: pin the first boundary (system+tools), drop the redundant boundary right
// Extract up to 24 checkpoint hints across turn boundaries + explicit cache_control offsets.
std::vector<uint32_t> extract_prefix_checkpoint_hints(
    const std::vector<uint32_t>& tokens,
    const std::vector<uint32_t>& assistant_role_tokens,
    const std::vector<size_t>& pinned_im_end_ordinals = {},
    const std::vector<uint32_t>& extra_pinned_positions = {},
    uint32_t* max_pinned_pos_out = nullptr,
    bool effort_turn = false) {
  if (max_pinned_pos_out) *max_pinned_pos_out = 0u;
  constexpr size_t kMaxHints = 24u;
  constexpr size_t kMaxGenPromptTail = 24u;

  auto starts_with_assistant = [&](size_t im_start_idx) -> bool {
    if (assistant_role_tokens.empty()) return false;
    const size_t role_pos = im_start_idx + 1u;
    if (role_pos + assistant_role_tokens.size() > tokens.size()) return false;
    return std::equal(assistant_role_tokens.begin(), assistant_role_tokens.end(),
                      tokens.begin() + static_cast<std::ptrdiff_t>(role_pos));
  };

  struct Boundary {
    uint32_t pos = 0;
    size_t ordinal = 0;
    bool is_assistant = false;
    bool is_pinned = false;
  };
  std::vector<Boundary> boundaries;
  // T08: the turn that only names the reasoning effort is a dozen tokens that all chats share. A
  // checkpoint there would cost a prefill step and make unrelated chats look related.
  const size_t first_ordinal = effort_turn ? 1u : 0u;
  bool cur_is_assistant = false;
  size_t im_end_count = 0u;
  for (size_t i = 0; i < tokens.size(); ++i) {
    if (tokens[i] == Qwen4Config::im_start_token_id) {
      cur_is_assistant = starts_with_assistant(i);
    } else if (tokens[i] == Qwen4Config::im_end_token_id) {
      const size_t ord = im_end_count++;
      size_t end_pos = i + 1u;
      if (end_pos < tokens.size() && tokens[end_pos] != Qwen4Config::im_start_token_id) {
        ++end_pos;  // include the newline token immediately after <|im_end|>
      }
      if (end_pos < tokens.size() && ord >= first_ordinal) {
        const bool pinned =
            std::find(pinned_im_end_ordinals.begin(), pinned_im_end_ordinals.end(), ord) !=
            pinned_im_end_ordinals.end();
        boundaries.push_back({static_cast<uint32_t>(end_pos), ord, cur_is_assistant, pinned});
      }
      cur_is_assistant = false;
    }
  }
  for (uint32_t extra_pos : extra_pinned_positions) {
    if (extra_pos == 0u || extra_pos >= tokens.size()) continue;
    auto it = std::find_if(boundaries.begin(), boundaries.end(),
                           [extra_pos](const Boundary& b) { return b.pos == extra_pos; });
    if (it != boundaries.end()) {
      it->is_pinned = true;
    } else {
      boundaries.push_back({extra_pos, std::numeric_limits<size_t>::max(), false, true});
    }
  }
  std::sort(boundaries.begin(), boundaries.end(),
            [](const Boundary& a, const Boundary& b) { return a.pos < b.pos; });

  bool any_pinned = false;
  uint32_t max_pinned = 0u;
  for (const auto& b : boundaries) {
    if (b.is_pinned) {
      any_pinned = true;
      max_pinned = std::max(max_pinned, b.pos);
    }
  }
  if (max_pinned_pos_out) *max_pinned_pos_out = max_pinned;

  // Drop the final boundary if it is immediately followed only by the trailing generation prompt
  // (`<|im_start|>assistant...`), because `total_len` is always checkpointed and splitting those
  // few tail tokens wastes both a checkpoint slot and an extra prefill chunk.
  if (!boundaries.empty() && !boundaries.back().is_pinned) {
    const size_t tail_pos = boundaries.back().pos;
    if (tail_pos < tokens.size() && (tokens.size() - tail_pos) <= kMaxGenPromptTail &&
        tokens[tail_pos] == Qwen4Config::im_start_token_id && starts_with_assistant(tail_pos)) {
      boundaries.pop_back();
    }
  }

  if (boundaries.size() <= kMaxHints) {
    std::vector<uint32_t> out;
    out.reserve(boundaries.size());
    for (const auto& b : boundaries) out.push_back(b.pos);
    return out;
  }

  if (any_pinned) {
    std::vector<uint32_t> pinned_out;
    for (const auto& b : boundaries) {
      if (b.is_pinned && pinned_out.size() < kMaxHints) {
        pinned_out.push_back(b.pos);
      }
    }
    if (pinned_out.size() < kMaxHints) {
      for (const auto& b : boundaries) {
        if (!b.is_pinned && (b.is_assistant || b.ordinal == first_ordinal)) {
          if (std::find(pinned_out.begin(), pinned_out.end(), b.pos) == pinned_out.end()) {
            pinned_out.push_back(b.pos);
            if (pinned_out.size() >= kMaxHints) break;
          }
        }
      }
      std::sort(pinned_out.begin(), pinned_out.end());
    }
    return pinned_out;
  }

  // Prioritize the system boundary (index 0) + assistant-turn endings (plus the final boundary).
  std::vector<uint32_t> candidates;
  candidates.reserve(boundaries.size());
  candidates.push_back(boundaries.front().pos);
  for (size_t i = 1u; i < boundaries.size(); ++i) {
    if (boundaries[i].is_assistant || i + 1u == boundaries.size()) {
      if (candidates.back() != boundaries[i].pos) {
        candidates.push_back(boundaries[i].pos);
      }
    }
  }
  if (candidates.size() <= 2u) {
    // Degenerate prompt with no interior assistant turns: fall back to all message boundaries.
    candidates.clear();
    for (const auto& b : boundaries) candidates.push_back(b.pos);
  }
  if (candidates.size() <= kMaxHints) {
    return candidates;
  }

  // Select kMaxHints (7): first (system), last 2 (recent follow-ups), and 4 interior boundaries
  // evenly distributed by token depth so mid-conversation edits reliably hit a close checkpoint.
  const size_t n = candidates.size();
  std::vector<bool> picked(n, false);
  picked[0] = true;
  picked[n - 2u] = true;
  picked[n - 1u] = true;

  const size_t interior_slots = kMaxHints - 3u;
  const uint32_t lo_pos = candidates[0];
  const uint32_t hi_pos = candidates[n - 2u];
  for (size_t s = 1u; s <= interior_slots; ++s) {
    const uint64_t target =
        static_cast<uint64_t>(lo_pos) +
        (static_cast<uint64_t>(hi_pos - lo_pos) * s) / (interior_slots + 1u);
    size_t best_idx = n;
    uint64_t best_dist = std::numeric_limits<uint64_t>::max();
    for (size_t i = 1u; i < n - 2u; ++i) {
      if (picked[i]) continue;
      const uint64_t p = candidates[i];
      const uint64_t dist = (p >= target) ? (p - target) : (target - p);
      if (dist < best_dist || (dist == best_dist && best_idx != n && p > candidates[best_idx])) {
        best_dist = dist;
        best_idx = i;
      }
    }
    if (best_idx < n) {
      picked[best_idx] = true;
    }
  }

  std::vector<uint32_t> compact;
  compact.reserve(kMaxHints);
  for (size_t i = 0; i < n; ++i) {
    if (picked[i]) compact.push_back(candidates[i]);
  }
  return compact;
}

std::string trim_ws(std::string_view s) {
  size_t b = 0;
  while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) {
    ++b;
  }
  size_t e = s.size();
  while (e > b &&
         (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) {
    --e;
  }
  return std::string(s.substr(b, e - b));
}

// Ticket 19 diagnostics: print which tokens the guard refused in this request (stderr, one line
// each), so a redraw on a valid call is attributable instead of a bare counter.
void log_guard_refusals(const ToolCallGuard* g) {
  if (g == nullptr || g->refusals() == 0) return;
  const std::string report = g->refusal_report();
  std::fputs(report.c_str(), stderr);
}

// Ticket 19: per-request grammar switch (`"arcjet_tool_grammar": false` opts out).
enum class GrammarFlag : uint8_t { On, Off, Invalid };

GrammarFlag parse_tool_grammar_flag(const JsonValue& root) {
  const auto* v = root.find("arcjet_tool_grammar");
  if (v == nullptr || v->is_null()) return GrammarFlag::On;
  if (!v->is_bool()) return GrammarFlag::Invalid;
  return v->as_bool() ? GrammarFlag::On : GrammarFlag::Off;
}

// Ticket 19: structural tags are recognised by token id. Prose that spells a tag with ordinary
// tokens stays text, except a complete spelled call to a declared tool (see ToolCallStreamParser).
bool tag_for_token(const GuardVocab::Tags& tags, uint32_t tok_id, StreamTag* out) noexcept {
  if (out == nullptr) return false;
  if (tok_id == tags.tool_open) { *out = StreamTag::ToolOpen; return true; }
  if (tok_id == tags.tool_close) { *out = StreamTag::ToolClose; return true; }
  if (tok_id == tags.think_open) { *out = StreamTag::ThinkOpen; return true; }
  if (tok_id == tags.think_close) { *out = StreamTag::ThinkClose; return true; }
  return false;
}

bool send_all(int fd, std::string_view data) {
  size_t sent = 0;
  int flags = 0;
#ifdef MSG_NOSIGNAL
  flags = MSG_NOSIGNAL;
#endif
  while (sent < data.size()) {
    ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, flags);
    if (n > 0) {
      sent += static_cast<size_t>(n);
    } else if (n < 0 && errno == EINTR) {
      continue;
    } else {
      return false;
    }
  }
  return true;
}

bool client_disconnected(int fd) {
  char byte = 0;
  ssize_t n = ::recv(fd, &byte, 1, MSG_PEEK | MSG_DONTWAIT);
  if (n == 0) return true;
  if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
    return true;
  }
  return false;
}

// `%2F` and friends in a request path (model ids may contain `/`); invalid escapes stay as they are.
std::string percent_decode(const std::string& in) {
  auto hex = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
  };
  std::string out;
  out.reserve(in.size());
  for (size_t i = 0; i < in.size(); ++i) {
    if (in[i] == '%' && i + 2 < in.size() && hex(in[i + 1]) >= 0 && hex(in[i + 2]) >= 0) {
      out.push_back(static_cast<char>(hex(in[i + 1]) * 16 + hex(in[i + 2])));
      i += 2;
    } else {
      out.push_back(in[i]);
    }
  }
  return out;
}

// Ticket 31: the header that names the model that really produced an answer (clients echo the name
// they asked for, which is not proof: unknown names are answered by whatever is loaded). Empty = no
// header. Names are registry names (validated: letters, digits and . _ - : / @ +), so no escaping.
std::string answering_model_header(std::string_view model) {
  if (model.empty()) return {};
  return "X-ARCJet-Model: " + std::string(model) + "\r\n";
}

std::string cors_origin_line(bool allow_cors) {
  if (!allow_cors) return {};
  const char* env = std::getenv("ARCJET_CORS_ORIGIN");
  if (env == nullptr) return "Access-Control-Allow-Origin: *\r\n";
  const std::string val = trim_ws(env);
  if (val.empty() || to_lower_ascii(val) == "none" || to_lower_ascii(val) == "off" ||
      val.find('\r') != std::string::npos || val.find('\n') != std::string::npos) {
    return {};
  }
  return "Access-Control-Allow-Origin: " + val + "\r\n";
}

bool constant_time_eq(std::string_view a, std::string_view b) noexcept {
  if (a.size() != b.size()) return false;
  unsigned char diff = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    diff |= static_cast<unsigned char>(a[i] ^ b[i]);
  }
  return diff == 0;
}

bool is_loopback_peer(int fd) noexcept {
  sockaddr_storage ss{};
  socklen_t len = sizeof(ss);
  if (::getpeername(fd, reinterpret_cast<sockaddr*>(&ss), &len) != 0) return false;
  if (ss.ss_family == AF_INET) {
    const auto* sin = reinterpret_cast<const sockaddr_in*>(&ss);
    const uint32_t addr = ntohl(sin->sin_addr.s_addr);
    return (addr & 0xFF000000u) == 0x7F000000u;  // 127.0.0.0/8
  }
  if (ss.ss_family == AF_INET6) {
    const auto* sin6 = reinterpret_cast<const sockaddr_in6*>(&ss);
    static constexpr uint8_t kLoopback6[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1};
    static constexpr uint8_t kV4MappedLoopback[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff};
    if (std::memcmp(sin6->sin6_addr.s6_addr, kLoopback6, 16) == 0) return true;
    if (std::memcmp(sin6->sin6_addr.s6_addr, kV4MappedLoopback, 12) == 0 &&
        sin6->sin6_addr.s6_addr[12] == 127u) {
      return true;
    }
  }
  return false;
}

// The response head of every streaming (SSE) answer. One definition: the handler writes it when the
// request is fast, the keepalive helper writes it when the request had to wait (ticket 24).
// `answering_model` is empty when it is not known yet (see `HttpServer::early_head_model`).
std::string sse_response_head(std::string_view answering_model = {}) {
  return "HTTP/1.1 200 OK\r\n"
         "Content-Type: text/event-stream\r\n"
         "Cache-Control: no-cache\r\n"
         "X-Accel-Buffering: no\r\n" +
         cors_origin_line(/*allow_cors=*/true) +
         answering_model_header(answering_model) + "Connection: close\r\n\r\n";
}

/// `PrefillKeepalive` for one client socket, plus the `/health.prefill_keepalive` accounting. `finish()`
/// stops the helper and counts it exactly once; the destructor calls it, so every early return of a
/// handler (client left, server stopping) still joins the thread before the socket is closed.
class StreamKeepalive {
 public:
  StreamKeepalive(int fd, std::chrono::milliseconds interval, std::string head, std::string beat,
                  std::atomic<uint64_t>* streams_opened, std::atomic<uint64_t>* frames_sent)
      : ka_([fd](std::string_view bytes) { return send_all(fd, bytes); }, interval, std::move(head),
            std::move(beat)),
        streams_opened_(streams_opened),
        frames_sent_(frames_sent) {}
  ~StreamKeepalive() { finish(); }
  StreamKeepalive(const StreamKeepalive&) = delete;
  StreamKeepalive& operator=(const StreamKeepalive&) = delete;

  /// True when the helper already committed the response head (the caller must then not send it again).
  bool finish() noexcept {
    const bool head_sent = ka_.stop();
    if (!counted_) {
      counted_ = true;
      if (head_sent) {
        streams_opened_->fetch_add(1, std::memory_order_relaxed);
        frames_sent_->fetch_add(ka_.beats_sent(), std::memory_order_relaxed);
      }
    }
    return head_sent;
  }

 private:
  PrefillKeepalive ka_;
  std::atomic<uint64_t>* streams_opened_;
  std::atomic<uint64_t>* frames_sent_;
  bool counted_ = false;
};

void send_json_response(int fd, int status_code, std::string_view reason,
                        const std::string& json_body, std::string_view answering_model = {},
                        bool allow_cors = true) {
  std::ostringstream oss;
  oss << "HTTP/1.1 " << status_code << " " << reason << "\r\n"
      << "Content-Type: application/json\r\n"
      << "Content-Length: " << json_body.size() << "\r\n";
  if (status_code == 503) {
    oss << "Retry-After: 5\r\n";
  }
  oss << answering_model_header(answering_model);
  if (const std::string cors = cors_origin_line(allow_cors); !cors.empty()) {
    oss << cors
        << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        << "Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta\r\n";
  }
  oss << "Connection: close\r\n\r\n" << json_body;
  send_all(fd, oss.str());
}

void send_error_json(int fd, int status_code, std::string_view reason,
                     const std::string& message, const std::string& type,
                     const std::string& code, const std::string& param = {},
                     bool allow_cors = true) {
  JsonValue::Object err_inner;
  err_inner.emplace_back("message", JsonValue(message));
  err_inner.emplace_back("type", JsonValue(type));
  if (!param.empty()) err_inner.emplace_back("param", JsonValue(param));
  err_inner.emplace_back("code", JsonValue(code));
  JsonValue::Object root;
  root.emplace_back("error", JsonValue(std::move(err_inner)));
  send_json_response(fd, status_code, reason, JsonValue(std::move(root)).dump(), {}, allow_cors);
}

// Ticket 24: the message shape Claude Code recognises as "context too long" (it then compacts the
// conversation and retries). `max_tokens` is the prompt limit, so "N > M" is literally true.
std::string prompt_too_long_message(uint64_t prompt_tokens, uint64_t max_tokens) {
  return "Prompt is too long: " + std::to_string(prompt_tokens) + " tokens > " +
         std::to_string(max_tokens) + " maximum context length";
}

// Tokens the engine can still generate for a prompt of `prompt_tokens` in a `context_len`
// window. Never 0: a prompt that exactly fills the window still gets its first token (the first
// token is sampled from the prefill logits and needs no extra KV slot), so such a request ends
// with finish_reason `length` instead of a failed decode.
uint32_t generation_room(uint64_t prompt_tokens, uint64_t context_len) {
  const uint64_t room = (context_len > prompt_tokens) ? (context_len - prompt_tokens) : 0u;
  return static_cast<uint32_t>(std::clamp<uint64_t>(room, 1u, std::numeric_limits<uint32_t>::max()));
}

// Ticket 40: reasoning-safe `max_tokens` visible-answer floor (`ARCJET_THINKING_BUDGET_MODE`,
// default `visible_floor`; `strict` / `off` restores legacy raw total-token counting).
enum class ThinkingBudgetMode : uint8_t {
  VisibleFloor,
  Strict,
};

ThinkingBudgetMode parse_thinking_budget_mode() noexcept {
  const char* env = std::getenv("ARCJET_THINKING_BUDGET_MODE");
  if (!env || env[0] == '\0') return ThinkingBudgetMode::VisibleFloor;
  const std::string lower = to_lower_ascii(trim_ws(env));
  if (lower.empty() || lower == "visible_floor" || lower == "auto_extend" ||
      lower == "reserve_floor" || lower == "separate" || lower == "1" ||
      lower == "true" || lower == "on") {
    return ThinkingBudgetMode::VisibleFloor;
  }
  if (lower == "strict" || lower == "off" || lower == "0" || lower == "false") {
    return ThinkingBudgetMode::Strict;
  }
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr,
                 "[arcjet-server] unrecognized ARCJET_THINKING_BUDGET_MODE='%s', "
                 "defaulting to visible_floor\n",
                 env);
  }
  return ThinkingBudgetMode::VisibleFloor;
}

// Ticket 40 + v1.9 T01 (#416): ForceCloseThinkConstraint lives in `tool_grammar.h/.cpp`.

// v1.9 T01 (#211): withhold `im_start_token_id` from engine `stop_tokens` while inside `<think>`
// so quoting literal `<|im_start|>` mid-thought never halts generation or clears engine pending state,
// and restore it immediately once outside `<think>`. Shared by OpenAI & Anthropic decode loops.
struct ThinkImStartGuard {
  std::vector<uint32_t>* stops = nullptr;
  bool im_start_is_stop = false;

  ThinkImStartGuard(std::vector<uint32_t>& stop_tokens, bool starts_in_think)
      : stops(&stop_tokens),
        im_start_is_stop(std::find(stop_tokens.begin(), stop_tokens.end(),
                                   Qwen4Config::im_start_token_id) != stop_tokens.end()) {
    sync(starts_in_think);
  }

  void sync(bool in_think) const {
    if (!stops || !im_start_is_stop) return;
    auto it = std::find(stops->begin(), stops->end(), Qwen4Config::im_start_token_id);
    if (in_think) {
      if (it != stops->end()) stops->erase(it);
    } else {
      if (it == stops->end()) stops->push_back(Qwen4Config::im_start_token_id);
    }
  }

  bool is_suppressed(bool in_think, uint32_t tok_id) const noexcept {
    return in_think && tok_id == Qwen4Config::im_start_token_id;
  }

  bool is_stop(bool in_think, uint32_t tok_id) const noexcept {
    if (is_suppressed(in_think, tok_id)) return false;
    if (im_start_is_stop && !in_think && tok_id == Qwen4Config::im_start_token_id) return true;
    return stops && std::find(stops->begin(), stops->end(), tok_id) != stops->end();
  }

  template <typename ProcessFn>
  bool emit_suppressed(uint32_t tok_id,
                       const BpeTokenizer& tokenizer,
                       StreamingDetokenizer& detok,
                       ToolCallStreamParser& parser,
                       ProcessFn&& process_event) const {
    std::string pending = detok.flush();
    if (!pending.empty() && !process_event(parser.push(pending))) return false;
    std::string raw_im_start =
        tokenizer.decode_token_raw_bytes(tok_id, /*skip_special_tokens=*/false);
    if (raw_im_start.empty()) raw_im_start = "<|im_start|>";
    return process_event(parser.push(raw_im_start));
  }
};

// v2.0 T07: text a reader would call an answer: anything but blanks.
constexpr std::string_view kBlanks = " \t\r\n\f\v";
bool has_visible_text(std::string_view s) noexcept {
  return s.find_first_not_of(kBlanks) != std::string_view::npos;
}

// v2.0 T07: the first token of a continued reply may not be a stop token (the model just chose one
// there) nor a second `</think>`; from the second token on this is exactly the request's own
// constraint, or none.
class NoLeadingStopConstraint final : public TokenConstraint {
 public:
  NoLeadingStopConstraint(TokenConstraint* inner, const std::vector<uint32_t>* stops,
                          uint32_t think_close_id, uint32_t newline_id) noexcept
      : inner_(inner), stops_(stops), think_close_id_(think_close_id), newline_id_(newline_id) {}

  bool active() const noexcept override { return leading_ || (inner_ && inner_->active()); }
  bool blocks_speculative_block_drafter() const noexcept override {
    return leading_ || (inner_ && inner_->blocks_speculative_block_drafter());
  }
  bool allows(uint32_t token) const noexcept override {
    return !refused(token) && (!inner_ || inner_->allows(token));
  }
  void accept(uint32_t token) noexcept override {
    leading_ = false;
    if (inner_) inner_->accept(token);
  }
  uint32_t allowed_prefix(const uint32_t* tokens, uint32_t n) const noexcept override {
    if (n > 0u && refused(tokens[0])) return 0u;
    return inner_ ? inner_->allowed_prefix(tokens, n) : n;
  }
  uint32_t propose_drafts(uint32_t* out, uint32_t max_tokens) const override {
    return inner_ ? inner_->propose_drafts(out, max_tokens) : 0u;
  }
  bool drafts_are_forced() const noexcept override { return inner_ && inner_->drafts_are_forced(); }
  void note_refused(uint32_t token) const noexcept override {
    if (inner_ && !refused(token)) inner_->note_refused(token);
  }
  uint32_t fallback_token() const noexcept override {
    const uint32_t t = inner_ ? inner_->fallback_token() : newline_id_;
    return refused(t) ? newline_id_ : t;
  }

 private:
  bool refused(uint32_t token) const noexcept {
    return leading_ && (token == think_close_id_ ||
                        std::find(stops_->begin(), stops_->end(), token) != stops_->end());
  }

  TokenConstraint* inner_;
  const std::vector<uint32_t>* stops_;
  uint32_t think_close_id_;
  uint32_t newline_id_;
  bool leading_ = true;
};

struct ThinkingBudgetPlan {
  bool use_visible_floor = false;
  bool arm_force_close = false;
  uint32_t visible_cap = 0u;
  uint32_t reserve_budget = 0u;
  uint32_t force_close_budget = 0u;
  uint32_t think_open_id = UINT32_MAX;
  uint32_t think_close_id = UINT32_MAX;
  uint32_t newline_id = UINT32_MAX;
};

ThinkingBudgetPlan plan_thinking_budget(uint32_t requested_max_tokens,
                                        uint64_t prompt_tokens,
                                        uint32_t effective_ctx_len,
                                        bool split_thinking,
                                        bool starts_in_think,
                                        const GuardVocab* guard_vocab,
                                        const BpeTokenizer& tokenizer,
                                        uint32_t explicit_think_budget = 0u,
                                        ReasoningEffort effort = ReasoningEffort::High,
                                        bool has_explicit_effort = false) {
  ThinkingBudgetPlan plan;
  const uint32_t ctx_room = generation_room(prompt_tokens, effective_ctx_len);
  plan.visible_cap = std::min(requested_max_tokens, ctx_room);
  plan.reserve_budget = plan.visible_cap;
  if (!split_thinking || !starts_in_think || plan.visible_cap <= 4u) {
    return plan;
  }
  const bool explicit_effort_cap =
      has_explicit_effort && (effort == ReasoningEffort::Low || effort == ReasoningEffort::Medium);
  const bool visible_floor_env = (parse_thinking_budget_mode() == ThinkingBudgetMode::VisibleFloor);
  if (explicit_think_budget == 0u && !explicit_effort_cap && !visible_floor_env) {
    return plan;
  }
  plan.think_open_id = guard_vocab ? guard_vocab->tags().think_open : UINT32_MAX;
  plan.think_close_id = guard_vocab ? guard_vocab->tags().think_close : UINT32_MAX;
  if (plan.think_close_id == UINT32_MAX) {
    return plan;
  }
  // T08: the model's own form is `</think>` alone. With a newline the next prompt, which has none, would
  // read the answer again.
  if (!official_prompt_enabled()) plan.newline_id = guard_vocab ? guard_vocab->byte_token(static_cast<uint8_t>('\n')) : UINT32_MAX;
  if (!official_prompt_enabled() && plan.newline_id == UINT32_MAX) {
    const auto nl_toks = tokenizer.encode("\n", /*parse_special=*/false);
    if (!nl_toks.empty()) plan.newline_id = nl_toks[0];
  }
  if (explicit_think_budget > 0u) {
    const uint32_t clamped_budget = std::min(explicit_think_budget, ctx_room);
    plan.arm_force_close = (clamped_budget > 0u);
    plan.force_close_budget = clamped_budget;
    if (visible_floor_env || plan.visible_cap <= clamped_budget + 8u) {
      const uint32_t extra = ctx_room - plan.visible_cap;
      plan.reserve_budget = plan.visible_cap + std::min(extra, clamped_budget);
      plan.use_visible_floor = visible_floor_env && (plan.reserve_budget > plan.visible_cap);
    }
    return plan;
  }
  if (explicit_effort_cap) {
    const uint32_t effort_cap = (effort == ReasoningEffort::Low) ? 512u : 1536u;
    if (visible_floor_env && ctx_room > plan.visible_cap) {
      const uint32_t extra = ctx_room - plan.visible_cap;
      const uint32_t think_allowance = std::min(effort_cap, extra);
      plan.use_visible_floor = true;
      plan.reserve_budget = plan.visible_cap + think_allowance;
      if (plan.reserve_budget >= 16u) {
        const uint32_t reserve_visible =
            std::min(plan.visible_cap, std::min(plan.reserve_budget / 2u, 64u));
        const uint32_t capped = std::min(effort_cap, plan.reserve_budget - reserve_visible);
        if (capped >= 8u) {
          plan.arm_force_close = true;
          plan.force_close_budget = capped;
        }
      }
    } else {
      const uint32_t reserve_visible = std::min(plan.visible_cap / 2u, 64u);
      const uint32_t capped = std::min(effort_cap, plan.visible_cap - reserve_visible);
      if (capped >= 8u) {
        plan.arm_force_close = true;
        plan.force_close_budget = capped;
      }
    }
    return plan;
  }
  const uint32_t extra_ctx_room = ctx_room - plan.visible_cap;
  const uint64_t raw_allow =
      std::clamp<uint64_t>(static_cast<uint64_t>(plan.visible_cap) * 2ULL, 256ULL, 2048ULL);
  const uint32_t thinking_allowance =
      static_cast<uint32_t>(std::min<uint64_t>(raw_allow, extra_ctx_room));
  plan.use_visible_floor = true;
  plan.reserve_budget = plan.visible_cap + thinking_allowance;
  if (plan.reserve_budget >= 16u) {
    plan.arm_force_close = true;
    if (thinking_allowance >= raw_allow) {
      plan.force_close_budget =
          (plan.visible_cap <= 2048u) ? thinking_allowance : (plan.reserve_budget - 2048u);
    } else {
      const uint32_t visible_floor = std::min(
          plan.visible_cap, std::max(8u, std::min(256u, plan.reserve_budget / 2u)));
      plan.force_close_budget = plan.reserve_budget - visible_floor;
    }
  }
  return plan;
}

// Streaming responses commit `200 OK` before decoding. If the engine fails afterwards the client
// must still get a well-formed end of stream instead of a dead socket (Claude Code retries on a
// truncated stream, and a retry that fails the same way loops).
void send_openai_stream_error(int fd, const std::string& message, const std::string& code) {
  JsonValue::Object err_inner;
  err_inner.emplace_back("message", JsonValue(message));
  err_inner.emplace_back("type", JsonValue("server_error"));
  err_inner.emplace_back("code", JsonValue(code));
  JsonValue::Object root;
  root.emplace_back("error", JsonValue(std::move(err_inner)));
  send_all(fd, "data: " + JsonValue(std::move(root)).dump() + "\n\n");
  send_all(fd, "data: [DONE]\n\n");
}

void send_anthropic_error_json(int fd, int status_code, std::string_view reason,
                               const std::string& type, const std::string& message) {
  JsonValue::Object err_inner;
  err_inner.emplace_back("type", JsonValue(type));
  err_inner.emplace_back("message", JsonValue(message));
  JsonValue::Object root;
  root.emplace_back("type", JsonValue("error"));
  root.emplace_back("error", JsonValue(std::move(err_inner)));
  send_json_response(fd, status_code, reason, JsonValue(std::move(root)).dump());
}

std::string make_anthropic_sse_event(std::string_view event_name,
                                     const JsonValue& payload) {
  std::string out = "event: ";
  out.append(event_name);
  out += "\ndata: ";
  out += payload.dump();
  out += "\n\n";
  return out;
}

// 404 body that both SDK families can parse: Anthropic reads top-level `type: "error"` and
// error.type/message; OpenAI reads error.message/type/code.
void send_not_found(int fd, const std::string& message) {
  JsonValue::Object err_inner;
  err_inner.emplace_back("type", JsonValue("not_found_error"));
  err_inner.emplace_back("message", JsonValue(message));
  err_inner.emplace_back("code", JsonValue("not_found"));
  JsonValue::Object root;
  root.emplace_back("type", JsonValue("error"));
  root.emplace_back("error", JsonValue(std::move(err_inner)));
  send_json_response(fd, 404, "Not Found", JsonValue(std::move(root)).dump());
}

// One model object that is valid for the OpenAI and the Anthropic model schema at once.
JsonValue model_object(const std::string& id, bool pictures, bool videos = false) {
  JsonValue::Object o;
  o.emplace_back("id", JsonValue(id));
  o.emplace_back("object", JsonValue("model"));
  o.emplace_back("created", JsonValue(int64_t(1733600000)));
  o.emplace_back("owned_by", JsonValue("arcjet"));
  o.emplace_back("type", JsonValue("model"));
  o.emplace_back("display_name", JsonValue(id));
  o.emplace_back("created_at", JsonValue("2024-12-07T19:33:20Z"));
  if (pictures) {
    JsonValue::Array in{JsonValue("text"), JsonValue("image")};
    if (videos) in.emplace_back(JsonValue("video"));
    JsonValue::Object capabilities;
    capabilities.emplace_back("vision", JsonValue(true));
    if (videos) capabilities.emplace_back("video", JsonValue(true));
    JsonValue::Object modalities;
    modalities.emplace_back("input", JsonValue(in));
    modalities.emplace_back("output", JsonValue(JsonValue::Array{JsonValue("text")}));
    o.emplace_back("capabilities", JsonValue(std::move(capabilities)));
    o.emplace_back("modalities", JsonValue(std::move(modalities)));
    o.emplace_back("input_modalities", JsonValue(in));
  }
  return JsonValue(std::move(o));
}

void send_anthropic_stream_error(int fd, const std::string& message) {
  JsonValue::Object err_inner;
  err_inner.emplace_back("type", JsonValue("api_error"));
  err_inner.emplace_back("message", JsonValue(message));
  JsonValue::Object root;
  root.emplace_back("type", JsonValue("error"));
  root.emplace_back("error", JsonValue(std::move(err_inner)));
  send_all(fd, make_anthropic_sse_event("error", JsonValue(std::move(root))));
}

struct ParsedHttpRequest {
  std::string method;
  std::string target;
  std::string body;
  std::string authorization;
  std::string x_admin_token;
  uint32_t max_context_header = 0;  // T36: optional X-ARCJet-Max-Context header
};

bool is_admin_authorized(int client_fd, const ParsedHttpRequest& req) {
  const char* token_env = std::getenv("ARCJET_ADMIN_TOKEN");
  if (token_env != nullptr && token_env[0] != '\0') {
    const std::string_view expected(token_env);
    if (!req.x_admin_token.empty() && constant_time_eq(req.x_admin_token, expected)) {
      return true;
    }
    constexpr std::string_view kBearer = "bearer ";
    if (req.authorization.size() > kBearer.size() &&
        to_lower_ascii(std::string_view(req.authorization).substr(0, kBearer.size())) == kBearer) {
      const std::string_view supplied =
          std::string_view(req.authorization).substr(kBearer.size());
      if (constant_time_eq(supplied, expected)) return true;
    }
    return false;
  }
  const char* allow_remote = std::getenv("ARCJET_ALLOW_REMOTE_ADMIN");
  if (allow_remote != nullptr && std::string_view(allow_remote) == "1") {
    return true;
  }
  return is_loopback_peer(client_fd);
}

bool parse_max_context_header_value(std::string_view val, uint32_t* cap_out) {
  if (val.empty()) return false;
  std::string lower = to_lower_ascii(val);
  if (lower == "200k") {
    *cap_out = kContextCap200k;
    return true;
  }
  if (lower == "500k") {
    *cap_out = kContextCap500k;
    return true;
  }
  if (!std::all_of(val.begin(), val.end(), [](unsigned char c) { return std::isdigit(c) != 0; })) {
    return false;
  }
  errno = 0;
  char* end = nullptr;
  const unsigned long long parsed = std::strtoull(lower.c_str(), &end, 10);
  if (errno == ERANGE || end == nullptr || *end != '\0' || parsed == 0ULL ||
      parsed > static_cast<unsigned long long>(std::numeric_limits<uint32_t>::max())) {
    return false;
  }
  *cap_out = static_cast<uint32_t>(parsed);
  return true;
}

uint32_t combine_context_caps(uint32_t a, uint32_t b) noexcept {
  if (a == 0u) return b;
  if (b == 0u) return a;
  return std::min(a, b);
}

/// Decides from the request line and the declared length whether a body may be read (it can wait).
using BodyGate = std::function<Result<void>(const ParsedHttpRequest&, size_t content_length)>;

Result<ParsedHttpRequest> read_http_request(int fd, const std::atomic<bool>& stop_requested,
                                            const BodyGate& body_gate,
                                            std::chrono::milliseconds large_body_stall) {
  // Set 500ms recv timeout so shutdown never blocks indefinitely on idle clients.
  timeval tv{};
  tv.tv_sec = 0;
  tv.tv_usec = 500000;
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

  auto deadline = std::chrono::steady_clock::now() + kReadDeadline;
  std::string buf;
  size_t header_end = std::string::npos;
  char tmp[4096];

  while (header_end == std::string::npos) {
    if (stop_requested.load()) {
      return Result<ParsedHttpRequest>::Err(ErrorCode::IO_ERROR, "Server stopping");
    }
    if (std::chrono::steady_clock::now() >= deadline) {
      return Result<ParsedHttpRequest>::Err(ErrorCode::IO_ERROR, "HTTP read deadline exceeded");
    }
    ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
    if (n > 0) {
      buf.append(tmp, static_cast<size_t>(n));
      if (buf.size() > kMaxHeaderBytes) {
        return Result<ParsedHttpRequest>::Err(ErrorCode::INVALID_ARGUMENT,
                                              "HTTP headers too large");
      }
      header_end = buf.find("\r\n\r\n");
    } else if (n == 0) {
      return Result<ParsedHttpRequest>::Err(ErrorCode::IO_ERROR, "Client closed socket");
    } else if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) {
      continue;
    } else {
      return Result<ParsedHttpRequest>::Err(ErrorCode::IO_ERROR, "Socket recv failed");
    }
  }

  std::string header_block = buf.substr(0, header_end);
  std::string remainder = buf.substr(header_end + 4);

  auto line_end = header_block.find("\r\n");
  std::string req_line = (line_end == std::string::npos)
                             ? header_block
                             : header_block.substr(0, line_end);
  auto sp1 = req_line.find(' ');
  auto sp2 = (sp1 == std::string::npos) ? std::string::npos : req_line.find(' ', sp1 + 1);
  if (sp1 == std::string::npos || sp2 == std::string::npos) {
    return Result<ParsedHttpRequest>::Err(ErrorCode::INVALID_ARGUMENT,
                                          "Malformed HTTP request line");
  }

  ParsedHttpRequest req;
  req.method = req_line.substr(0, sp1);
  req.target = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
  auto qpos = req.target.find('?');
  if (qpos != std::string::npos) {
    req.target = req.target.substr(0, qpos);
  }

  size_t content_length = 0;
  bool has_content_length = false;
  size_t pos = (line_end == std::string::npos) ? header_block.size() : (line_end + 2);
  while (pos < header_block.size()) {
    auto next = header_block.find("\r\n", pos);
    std::string_view line = (next == std::string::npos)
                                ? std::string_view(header_block).substr(pos)
                                : std::string_view(header_block).substr(pos, next - pos);
    auto colon = line.find(':');
    if (colon != std::string_view::npos) {
      std::string key = to_lower_ascii(trim_ws(line.substr(0, colon)));
      std::string val = trim_ws(line.substr(colon + 1));
      if (key == "content-length") {
        if (val.empty() ||
            !std::all_of(val.begin(), val.end(),
                         [](unsigned char c) { return std::isdigit(c) != 0; })) {
          return Result<ParsedHttpRequest>::Err(ErrorCode::INVALID_ARGUMENT,
                                                "Invalid Content-Length header");
        }
        try {
          content_length = std::stoull(val);
        } catch (...) {
          return Result<ParsedHttpRequest>::Err(ErrorCode::INVALID_ARGUMENT,
                                                "Content-Length overflow");
        }
        has_content_length = true;
      } else if (key == "x-arcjet-max-context") {
        uint32_t cap = 0u;
        if (!parse_max_context_header_value(val, &cap)) {
          return Result<ParsedHttpRequest>::Err(ErrorCode::INVALID_ARGUMENT,
                                                "Invalid X-ARCJet-Max-Context header");
        }
        req.max_context_header = cap;
      } else if (key == "authorization") {
        req.authorization = val;
      } else if (key == "x-admin-token") {
        req.x_admin_token = val;
      }
    }
    if (next == std::string::npos) break;
    pos = next + 2;
  }

  if (has_content_length) {
    if (content_length > kMaxBodyBytes) {
      if (auto g = body_gate(req, content_length); !g.ok()) {
        return Result<ParsedHttpRequest>::Err(g.error(), g.message());
      }
      deadline = std::chrono::steady_clock::now() + kLargeBodyDeadline;
    }
    req.body = std::move(remainder);
    const bool large = content_length > kMaxBodyBytes;  // others wait for this one to finish
    auto progress_due = std::chrono::steady_clock::now() + large_body_stall;
    size_t progress_from = req.body.size();
    while (req.body.size() < content_length) {
      if (large && std::chrono::steady_clock::now() >= progress_due) {
        if (req.body.size() - progress_from < kLargeBodyProgress) {
          return Result<ParsedHttpRequest>::Err(ErrorCode::UNAVAILABLE,
                                                "the request body arrived too slowly; try again");
        }
        progress_from = req.body.size();
        progress_due += large_body_stall;
      }
      if (stop_requested.load()) {
        return Result<ParsedHttpRequest>::Err(ErrorCode::IO_ERROR, "Server stopping");
      }
      if (std::chrono::steady_clock::now() >= deadline) {
        return Result<ParsedHttpRequest>::Err(ErrorCode::IO_ERROR,
                                              "HTTP body read deadline exceeded");
      }
      ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
      if (n > 0) {
        req.body.append(tmp, static_cast<size_t>(n));
      } else if (n == 0) {
        return Result<ParsedHttpRequest>::Err(ErrorCode::INVALID_ARGUMENT,
                                              "Truncated HTTP request body");
      } else if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) {
        continue;
      } else {
        return Result<ParsedHttpRequest>::Err(ErrorCode::IO_ERROR, "Socket recv failed");
      }
    }
    if (req.body.size() > content_length) {
      req.body.resize(content_length);
    }
  }

  return Result<ParsedHttpRequest>::Ok(std::move(req));
}

/// After refusing a body the client is still sending: read it away for a moment, because closing a
/// socket with unread bytes resets the connection and the client may never see the answer.
void discard_unread_body(int fd, const std::atomic<bool>& stop_requested) {
  ::shutdown(fd, SHUT_WR);
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  std::vector<char> tmp(64 * 1024);
  while (!stop_requested.load() && std::chrono::steady_clock::now() < deadline) {
    const ssize_t n = ::recv(fd, tmp.data(), tmp.size(), 0);  // SO_RCVTIMEO is set
    if (n == 0) return;
    if (n < 0 && errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) return;
  }
}

/// V07 + 11e: where the pictures and videos of one message go while its content is read.
/// Null sinks leave media alone (the caller only looks at the text).
struct MediaTarget {
  PictureSink* pic_sink = nullptr;
  std::vector<PictureSlot>* pic_slots = nullptr;
  VideoSink* vid_sink = nullptr;
  std::vector<VideoSlot>* vid_slots = nullptr;
  std::vector<uint8_t>* media_order = nullptr;
  bool allowed = false;  ///< see `PictureSink::take` / `VideoSink::take`
  std::string where = {};  ///< the content array, e.g. `messages[2].content`

  void take(const JsonValue& part, size_t index, size_t offset) const {
    if (pic_sink != nullptr && PictureSink::is_picture(part)) {
      const size_t before = pic_slots != nullptr ? pic_slots->size() : 0u;
      pic_sink->take(part, where + "[" + std::to_string(index) + "]", offset, allowed, pic_slots);
      if (media_order != nullptr && pic_slots != nullptr && pic_slots->size() > before) {
        media_order->push_back(0u);
      }
      return;
    }
    if (vid_sink != nullptr && VideoSink::is_video(part)) {
      const size_t before = vid_slots != nullptr ? vid_slots->size() : 0u;
      vid_sink->take(part, where + "[" + std::to_string(index) + "]", offset, allowed, vid_slots);
      if (media_order != nullptr && vid_slots != nullptr && vid_slots->size() > before) {
        media_order->push_back(1u);
      }
    }
  }
};

Result<std::string> extract_message_content(const JsonValue& msg_obj, bool is_system = false,
                                            const MediaTarget& target = {},
                                            std::vector<size_t>* part_offsets_out = nullptr) {
  const auto* cval = msg_obj.find("content");
  if (!cval || cval->is_null()) {
    return Result<std::string>::Ok(std::string{});
  }
  if (cval->is_string()) {
    if (is_system) {
      return Result<std::string>::Ok(std::string(strip_cc_billing_header(cval->as_string())));
    }
    return Result<std::string>::Ok(cval->as_string());
  }
  if (cval->is_array()) {
    std::string combined;
    size_t index = 0;
    for (const auto& part : cval->as_array()) {
      if (!part.is_object()) {
        return Result<std::string>::Err(ErrorCode::INVALID_ARGUMENT,
                                        "Message content part must be an object");
      }
      target.take(part, index++, combined.size());
      const auto* ptype = part.find("type");
      const auto* ptext = part.find("text");
      if (ptype && ptype->is_string() && ptype->as_string() == "text" && ptext &&
          ptext->is_string()) {
        std::string_view piece = ptext->as_string();
        if (is_system && combined.empty()) {
          piece = strip_cc_billing_header(piece);
        }
        if (!piece.empty() && !combined.empty() && part_offsets_out != nullptr) {
          part_offsets_out->push_back(combined.size());
        }
        combined.append(piece);
      }
    }
    return Result<std::string>::Ok(std::move(combined));
  }
  return Result<std::string>::Err(ErrorCode::INVALID_ARGUMENT,
                                  "Message content must be a string or parts array");
}

/// Bodies of the usual size are parsed as always; only a large one has a limit on its values.
Result<JsonValue> parse_request_json(const std::string& body) {
  return body.size() > kMaxBodyBytes ? JsonValue::parse(body, kMaxRequestJsonValues)
                                     : JsonValue::parse(body);
}

uint64_t now_unix_seconds() {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::seconds>(
          std::chrono::system_clock::now().time_since_epoch())
          .count());
}

std::string make_sse_chunk(const std::string& id, uint64_t created,
                           const std::string& model, JsonValue::Object delta,
                           const char* finish_reason, const JsonValue* usage,
                           const JsonValue* timings) {
  JsonValue::Object choice;
  choice.emplace_back("index", JsonValue(0));
  choice.emplace_back("delta", JsonValue(std::move(delta)));
  choice.emplace_back("finish_reason",
                      finish_reason ? JsonValue(finish_reason) : JsonValue(nullptr));

  JsonValue::Array choices;
  choices.emplace_back(std::move(choice));

  JsonValue::Object root;
  root.emplace_back("id", JsonValue(id));
  root.emplace_back("object", JsonValue("chat.completion.chunk"));
  root.emplace_back("created", JsonValue(created));
  root.emplace_back("model", JsonValue(model));
  root.emplace_back("choices", JsonValue(std::move(choices)));
  if (usage) root.emplace_back("usage", *usage);
  if (timings) root.emplace_back("timings", *timings);

  return "data: " + JsonValue(std::move(root)).dump() + "\n\n";
}

}  // namespace

bool configure_client_socket(int client_fd) noexcept {
  if (client_fd < 0) return false;
  int yes = 1;
  const bool nodelay_ok =
      (::setsockopt(client_fd, IPPROTO_TCP, TCP_NODELAY, &yes, sizeof(yes)) == 0);
#ifdef SO_NOSIGPIPE
  (void)::setsockopt(client_fd, SOL_SOCKET, SO_NOSIGPIPE, &yes, sizeof(yes));
#endif
  // Ticket 02 (v1.6): a stalled client must not wedge a handler thread forever in send(). The
  // scheduler turn is released before every client write; this bounds the write itself too.
  timeval send_tv{};
  send_tv.tv_sec = 30;
  send_tv.tv_usec = 0;
  (void)::setsockopt(client_fd, SOL_SOCKET, SO_SNDTIMEO, &send_tv, sizeof(send_tv));
  return nodelay_ok;
}

uint64_t query_mem_available_mib() {
#ifdef __APPLE__
  mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
  vm_statistics64_data_t vmstat{};
  if (host_statistics64(mach_host_self(), HOST_VM_INFO64,
                        reinterpret_cast<host_info64_t>(&vmstat), &count) == KERN_SUCCESS) {
    uint64_t page_bytes = static_cast<uint64_t>(vm_page_size);
    uint64_t avail_bytes =
        (static_cast<uint64_t>(vmstat.free_count) + vmstat.inactive_count) * page_bytes;
    return avail_bytes / (1024ULL * 1024ULL);
  }
  return 0;
#else
  std::ifstream ifs("/proc/meminfo");
  std::string line;
  while (std::getline(ifs, line)) {
    if (line.rfind("MemAvailable:", 0) == 0) {
      std::istringstream iss(line.substr(13));
      uint64_t kib = 0;
      if (iss >> kib) return kib / 1024ULL;
    }
  }
  return 0;
#endif
}

std::string HttpServer::make_response_id(std::string_view prefix) {
  // boot nonce + per-process counter: ids stay unique across server restarts, which matters
  // because Claude Code stores them in the transcript and resumes sessions later.
  char buf[40];
  std::snprintf(buf, sizeof(buf), "%08x%08llx", static_cast<unsigned>(boot_nonce_),
                static_cast<unsigned long long>(req_counter_.fetch_add(1) + 1));
  return std::string(prefix) + buf;
}

namespace {
EngineScheduler::Config scheduler_config(const ServerConfig& c);  // ticket 32b (defined below)
}  // namespace

HttpServer::HttpServer(ServerConfig config, BpeTokenizer tokenizer,
                       std::shared_ptr<InferenceEngine> engine)
    : config_(std::move(config)),
      tokenizer_(std::move(tokenizer)),
      engine_(std::move(engine)),
      sched_(scheduler_config(config_)),
      ready_(config_.start_ready),
      prompt_lookup_index_bytes_(config_.prompt_lookup_index_bytes) {
  // Ticket 19: one full-vocab pass per server, shared by every request's guard.
  guard_vocab_ = GuardVocab::from_tokenizer(tokenizer_);

  if (!config_.vision.mem_available_bytes) {
    config_.vision.mem_available_bytes = [] { return query_mem_available_mib() * 1024u * 1024u; };
  }
  vision_ = std::make_unique<vision::VisionService>(config_.vision);
  video_problem_ = vision_->video_problem();
  if (!vision_->enabled()) {
    vision_problem_ = vision_->problem();
    vision_.reset();
  }

  // Ticket 31: no registry configured = exactly one model, named `model_id` (today's behaviour).
  if (config_.models.size() == 0) {
    config_.models = ModelRegistry::single(config_.model_id, config_.load_options.model_path);
  }
  config_.model_id = config_.models.default_entry().name;
  ModelManager::Config mc;
  mc.engine = engine_;
  mc.registry = config_.models;
  mc.base_options = config_.load_options;
  mc.initial_active = config_.model_id;
  mc.warmup = [this]() -> Result<void> {
    if (config_.warmup_tokens == 0) return Result<void>::Ok();
    return run_warmup_locked(config_.warmup_tokens, /*decode_steps=*/2);
  };
  models_ = std::make_unique<ModelManager>(std::move(mc));
  std::random_device rd;
  boot_nonce_ = rd();

  PrefixMatchVocab vocab;
  vocab.im_start = Qwen4Config::im_start_token_id;
  vocab.im_end = Qwen4Config::im_end_token_id;
  vocab.think_close = tokenizer_.token_to_id("</think>").value_or(UINT32_MAX);
  vocab.user_role = tokenizer_.encode("user", /*parse_special=*/false);
  vocab.token_bytes = [this](uint32_t id) {
    return tokenizer_.decode_token_raw_bytes(id, /*skip_special_tokens=*/false);
  };
  if (official_prompt_enabled()) {
    vocab.effort_line = tokenizer_.encode("<|im_start|>system\nReasoning effort is set to");
  }
  // Ticket 32a: one remembered lineage per resident conversation slot (8 by default).
  prefix_tracker_ = std::make_unique<PrefixMatchTracker>(std::move(vocab), /*max_lineages=*/8);
}

HttpServer::PrefixRecordGuard::~PrefixRecordGuard() {
  // Telemetry must never kill the server: `record()` copies two token vectors (up to ~0.8 MB at a 200K
  // window) and can throw std::bad_alloc, and a throwing destructor is std::terminate with the engine
  // lock held. Losing one telemetry record is the right trade.
  try {
    srv_->finish_prefix_record(match_, *prompt_, *generated_, cached_, pictures_);
  } catch (...) {
  }
}

void HttpServer::finish_prefix_record(const PrefixMatch& match,
                                      const std::vector<uint32_t>& prompt,
                                      const std::vector<uint32_t>& generated, uint64_t cached,
                                      const std::vector<vision::KeySpan>& pictures) {
  prefix_tracker_->record(prompt, generated, pictures);
  {
    std::lock_guard<std::mutex> lk(last_stats_mu_);
    prefix_totals_.add(match, cached);
  }
  if (config_.log_prefix_match) {
    std::fprintf(stderr,
                 "[arcjet-prefix] prompt=%u matched=%u cached=%llu ended=%s msg_idx=%u "
                 "system_prefix=%d prev_prompt=%u prev_generated=%u\n",
                 match.prompt_tokens, match.matched_tokens, static_cast<unsigned long long>(cached),
                 match_end_name(match.reason), match.message_index, match.in_system_prefix ? 1 : 0,
                 match.previous_prompt_tokens, match.previous_generated_tokens);
  }
}

namespace {

std::mutex& v14_snap_mu() {
  static std::mutex mu;
  return mu;
}

std::unordered_map<const HttpServer*, V14RuntimeTelemetry>& v14_snap_map() {
  static std::unordered_map<const HttpServer*, V14RuntimeTelemetry> m;
  return m;
}

void set_v14_snapshot(const HttpServer* srv, const V14RuntimeTelemetry& t) {
  std::lock_guard<std::mutex> lk(v14_snap_mu());
  v14_snap_map()[srv] = t;
}

V14RuntimeTelemetry get_v14_snapshot(const HttpServer* srv) {
  std::lock_guard<std::mutex> lk(v14_snap_mu());
  auto it = v14_snap_map().find(srv);
  return (it != v14_snap_map().end()) ? it->second : V14RuntimeTelemetry{};
}

void erase_v14_snapshot(const HttpServer* srv) {
  std::lock_guard<std::mutex> lk(v14_snap_mu());
  v14_snap_map().erase(srv);
}

}  // namespace

HttpServer::~HttpServer() {
  stop();
  erase_v14_snapshot(this);
}

namespace {

/// The one serializer for the `/health` `ssd_prefix_cache` object.
JsonValue ssd_cache_json(const SsdCacheStats& ss, const std::string& dir) {
  JsonValue::Object o;
  o.emplace_back("enabled", JsonValue(ss.enabled));
  o.emplace_back("dir", JsonValue(dir));
  o.emplace_back("entries", JsonValue(ss.entries));
  o.emplace_back("foreign_entries", JsonValue(ss.foreign_entries));
  o.emplace_back("bytes", JsonValue(ss.bytes));
  o.emplace_back("cap_bytes", JsonValue(ss.cap_bytes));
  o.emplace_back("hits", JsonValue(ss.hits));
  o.emplace_back("misses", JsonValue(ss.misses));
  o.emplace_back("writes", JsonValue(ss.writes));
  o.emplace_back("write_bytes", JsonValue(ss.write_bytes));
  o.emplace_back("writes_refused", JsonValue(ss.writes_refused));
  o.emplace_back("writes_dropped", JsonValue(ss.writes_dropped));
  o.emplace_back("write_errors", JsonValue(ss.write_errors));
  o.emplace_back("evictions", JsonValue(ss.evictions));
  o.emplace_back("orphan_blocks_removed", JsonValue(ss.orphan_blocks_removed));
  o.emplace_back("blocks", JsonValue(ss.blocks));
  o.emplace_back("blocks_written", JsonValue(ss.blocks_written));
  o.emplace_back("blocks_deduped", JsonValue(ss.blocks_deduped));
  o.emplace_back("corrupt_deleted", JsonValue(ss.corrupt_deleted));
  o.emplace_back("obsolete_purged", JsonValue(ss.obsolete_purged));
  o.emplace_back("pending_writes", JsonValue(ss.pending_writes));
  o.emplace_back("last_restore_tokens", JsonValue(ss.cached_tokens));
  o.emplace_back("last_restore_ms", JsonValue(ss.restore_ms));
  o.emplace_back("last_restore_gbps", JsonValue(ss.restore_gbps));
  o.emplace_back("last_capture_ms", JsonValue(ss.capture_ms));
  return JsonValue(std::move(o));
}

JsonValue v14_telemetry_json(const V14RuntimeTelemetry& v) {
  JsonValue::Object o;
  o.emplace_back("kv_quant_mode", JsonValue(v.kv_quant_mode));
  o.emplace_back("kv_binding", JsonValue(v.kv_binding));
  o.emplace_back("hi4_lo4_lm_head", JsonValue(v.hi4_lo4_lm_head));
  o.emplace_back("hadamard_w4", JsonValue(v.hadamard_w4));
  o.emplace_back("qk_smooth_fold", JsonValue(v.qk_smooth_fold));
  o.emplace_back("io_uring_weights", JsonValue(v.io_uring_weights));
  o.emplace_back("dual_pivot_sampling", JsonValue(v.dual_pivot_sampling));
  o.emplace_back("cb_events", JsonValue(v.cb_events));
  return JsonValue(std::move(o));
}

bool ascii_iequals(std::string_view a, std::string_view b) noexcept {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    const unsigned char ca = static_cast<unsigned char>(a[i]);
    const unsigned char cb = static_cast<unsigned char>(b[i]);
    const char la =
        (ca >= 'A' && ca <= 'Z') ? static_cast<char>(ca + ('a' - 'A')) : static_cast<char>(ca);
    const char lb =
        (cb >= 'A' && cb <= 'Z') ? static_cast<char>(cb + ('a' - 'A')) : static_cast<char>(cb);
    if (la != lb) return false;
  }
  return true;
}

bool parse_bool_env_strict(const char* name, bool default_val) {
  const char* env = std::getenv(name);
  if (env == nullptr || env[0] == '\0') return default_val;
  const std::string_view v(env);
  if (v == "1" || ascii_iequals(v, "true") || ascii_iequals(v, "on")) return true;
  if (v == "0" || ascii_iequals(v, "false") || ascii_iequals(v, "off")) return false;
  static std::mutex warn_mu;
  static const char* warned_names[8] = {};
  static size_t warned_count = 0;
  bool should_warn = false;
  {
    std::lock_guard<std::mutex> lk(warn_mu);
    bool seen = false;
    for (size_t i = 0; i < warned_count; ++i) {
      if (warned_names[i] == name || std::strcmp(warned_names[i], name) == 0) {
        seen = true;
        break;
      }
    }
    if (!seen) {
      if (warned_count < (sizeof(warned_names) / sizeof(warned_names[0]))) {
        warned_names[warned_count++] = name;
      }
      should_warn = true;
    }
  }
  if (should_warn) {
    std::fprintf(
        stderr,
        "[arcjet-server] WARNING: invalid %s='%s' (expected 1/true/on or 0/false/off); using %s\n",
        name, env, default_val ? "true" : "false");
  }
  return default_val;
}

/// Ticket 32b / v1.9: scheduler settings from the server configuration.
EngineScheduler::Config scheduler_config(const ServerConfig& c) {
  EngineScheduler::Config s;
  s.max_active = std::clamp<uint32_t>(c.max_active_requests, 1u, BatchDecodePolicy::kMaxM);
  s.max_batch = std::clamp<uint32_t>(c.max_batch_decode, 1u, BatchDecodePolicy::kMaxM);
  s.batch_enabled = parse_bool_env_strict("ARCJET_BATCH_DECODE", c.batch_decode_enabled);
  s.decode_slice_ms = c.decode_slice_ms;
  s.contended_prefill_chunk_tokens = c.contended_prefill_chunk_tokens;
  s.prefill_share = c.prefill_share;
  s.short_prompt_tokens = c.short_prompt_tokens;
  return s;
}

const char* multiagent_mode_name(BatchDecodePolicy::MultiAgentMode m) noexcept {
  switch (m) {
    case BatchDecodePolicy::MultiAgentMode::BatchedNoDraft:
      return "batched_no_draft";
    case BatchDecodePolicy::MultiAgentMode::BatchedSpec:
      return "batched_spec";
    case BatchDecodePolicy::MultiAgentMode::SoloCopy:
      return "solo_copy";
    case BatchDecodePolicy::MultiAgentMode::SoloMtp:
    default:
      return "solo_mtp";
  }
}

double rebuild_ratio_of(uint64_t replays, uint64_t rebuilds) noexcept {
  const uint64_t tot = replays + rebuilds;
  return (tot > 0u) ? (static_cast<double>(rebuilds) / static_cast<double>(tot)) : 0.0;
}

/// Ticket 32b / Ticket 04 (v1.7): the `/health` `scheduler` object.
JsonValue scheduler_json(const EngineScheduler::Stats& st, const EngineScheduler::Config& cfg,
                         uint32_t engine_max, uint64_t room_waits,
                         uint64_t inflight_prefix_waits, const SlotStats& slot_snap) {
  JsonValue::Object o;
  o.emplace_back("active_sequences", JsonValue(static_cast<uint64_t>(st.active)));
  o.emplace_back("queued", JsonValue(static_cast<uint64_t>(st.queued)));
  o.emplace_back("waiting_turn", JsonValue(static_cast<uint64_t>(st.waiting_turn)));
  o.emplace_back("max_active", JsonValue(static_cast<uint64_t>(std::min(cfg.max_active, engine_max))));
  o.emplace_back("engine_max", JsonValue(static_cast<uint64_t>(engine_max)));
  o.emplace_back("decode_slice_ms", JsonValue(static_cast<uint64_t>(cfg.decode_slice_ms)));
  o.emplace_back("contended_prefill_chunk_tokens",
                 JsonValue(static_cast<uint64_t>(cfg.contended_prefill_chunk_tokens)));
  o.emplace_back("prefill_share_target", JsonValue(cfg.prefill_share));
  o.emplace_back("prefill_share", JsonValue(st.prefill_share));
  o.emplace_back("prefill_ms", JsonValue(st.prefill_ms));  // contended long-prefill time (share accounting)
  o.emplace_back("decode_ms", JsonValue(st.decode_ms));    // contended decode time
  o.emplace_back("turns", JsonValue(st.turns));
  o.emplace_back("slot_switches", JsonValue(st.switches));
  o.emplace_back("yields", JsonValue(st.yields));
  o.emplace_back("room_waits", JsonValue(room_waits));
  o.emplace_back("inflight_prefix_waits", JsonValue(inflight_prefix_waits));
  o.emplace_back("exclusive", JsonValue(st.exclusive));
  o.emplace_back("batch_enabled", JsonValue(cfg.batch_enabled));
  o.emplace_back("max_batch", JsonValue(static_cast<uint64_t>(cfg.max_batch)));
  o.emplace_back("batched_steps", JsonValue(st.batched_steps));
  o.emplace_back("batched_tokens", JsonValue(st.batched_tokens));
  o.emplace_back("solo_steps", JsonValue(st.solo_steps));
  o.emplace_back("solo_copy_steps", JsonValue(st.solo_copy_steps));
  o.emplace_back("avg_batch_size", JsonValue(st.avg_batch_size));
  o.emplace_back("policy_solo_tok_s", JsonValue(st.policy_solo_tok_s));
  for (uint32_t m = 2u; m <= BatchDecodePolicy::kMaxM; ++m) {
    o.emplace_back("policy_batch_tok_s_" + std::to_string(m),
                   JsonValue(st.policy_batch_tok_s[m]));
  }
  // Ticket 04 (v1.7) / v1.9: 3-way mode, per-mode EMAs for M=2..12, rebuild ratio, and fairness telemetry.
  o.emplace_back("policy_mode", JsonValue(multiagent_mode_name(st.policy_mode)));
  for (uint32_t m = 2u; m <= BatchDecodePolicy::kMaxM; ++m) {
    o.emplace_back("policy_mode_m" + std::to_string(m),
                   JsonValue(multiagent_mode_name(st.mode_by_m[m])));
  }
  o.emplace_back("batched_nodraft_steps", JsonValue(st.batched_nodraft_steps));
  o.emplace_back("batched_spec_steps", JsonValue(st.batched_spec_steps));
  o.emplace_back("batched_nodraft_tokens", JsonValue(st.batched_nodraft_tokens));
  o.emplace_back("batched_spec_tokens", JsonValue(st.batched_spec_tokens));
  for (uint32_t m = 2u; m <= BatchDecodePolicy::kMaxM; ++m) {
    o.emplace_back("policy_nodraft_tok_s_" + std::to_string(m),
                   JsonValue(st.policy_nodraft_tok_s[m]));
  }
  for (uint32_t m = 2u; m <= BatchDecodePolicy::kMaxM; ++m) {
    o.emplace_back("policy_spec_tok_s_" + std::to_string(m),
                   JsonValue(st.policy_spec_tok_s[m]));
  }
  const bool use_slot_verify =
      (slot_snap.batched_verify_replays + slot_snap.batched_verify_rebuilds) > 0u;
  const double batch_rebuild_ratio =
      use_slot_verify
          ? rebuild_ratio_of(slot_snap.batched_verify_replays, slot_snap.batched_verify_rebuilds)
          : rebuild_ratio_of(st.batch_verify_replays, st.batch_verify_rebuilds);
  o.emplace_back("batch_rebuild_ratio", JsonValue(batch_rebuild_ratio));
  o.emplace_back("fairness_ratio", JsonValue(st.fairness_ratio));
  o.emplace_back("fairness_interventions", JsonValue(st.fairness_interventions));
  return JsonValue(std::move(o));
}

/// Ticket 32a: the `/health` `conversation_slots` object (ADR-0005).
JsonValue slots_json(const SlotStats& st) {
  JsonValue::Object o;
  o.emplace_back("enabled", JsonValue(st.enabled));
  o.emplace_back("binding", JsonValue(std::string(st.binding ? st.binding : "none")));
  o.emplace_back("max_slots", JsonValue(static_cast<uint64_t>(st.max_slots)));
  o.emplace_back("resident", JsonValue(static_cast<uint64_t>(st.resident)));
  o.emplace_back("pool_rows", JsonValue(st.pool_rows));
  o.emplace_back("rows_used", JsonValue(st.rows_used));
  o.emplace_back("switches", JsonValue(st.switches));
  o.emplace_back("new_slots", JsonValue(st.new_slots));
  o.emplace_back("in_place", JsonValue(st.in_place));
  o.emplace_back("forks", JsonValue(st.forks));
  o.emplace_back("moves", JsonValue(st.moves));
  o.emplace_back("sticky_relocations", JsonValue(st.sticky_relocations));
  o.emplace_back("compactions", JsonValue(st.compactions));
  o.emplace_back("early_captures", JsonValue(st.early_captures));
  o.emplace_back("evictions", JsonValue(st.evictions));
  o.emplace_back("copied_rows", JsonValue(st.copied_rows));
  o.emplace_back("parks", JsonValue(st.parks));
  o.emplace_back("unparks", JsonValue(st.unparks));
  o.emplace_back("park_ms", JsonValue(st.park_ms));
  o.emplace_back("unpark_ms", JsonValue(st.unpark_ms));
  o.emplace_back("batched_steps", JsonValue(st.batched_steps));
  o.emplace_back("batched_verify_replays", JsonValue(st.batched_verify_replays));
  o.emplace_back("batched_verify_rebuilds", JsonValue(st.batched_verify_rebuilds));
  o.emplace_back("batched_verify_rebuild_ratio",
                 JsonValue(rebuild_ratio_of(st.batched_verify_replays, st.batched_verify_rebuilds)));
  o.emplace_back("batched_draft_replays", JsonValue(st.batched_draft_replays));
  o.emplace_back("batched_draft_rebuilds", JsonValue(st.batched_draft_rebuilds));
  o.emplace_back("batched_draft_rebuild_ratio",
                 JsonValue(rebuild_ratio_of(st.batched_draft_replays, st.batched_draft_rebuilds)));
  o.emplace_back("batched_graph_lru_hits", JsonValue(st.batched_graph_lru_hits));
  o.emplace_back("batched_graph_lru_misses", JsonValue(st.batched_graph_lru_misses));
  o.emplace_back("batched_graph_lru_evictions", JsonValue(st.batched_graph_lru_evictions));
  o.emplace_back("batched_graph_dev_invalidations", JsonValue(st.batched_graph_dev_invalidations));
  const double lru_denom = static_cast<double>(st.batched_graph_lru_hits) +
                           static_cast<double>(st.batched_graph_lru_misses);
  o.emplace_back(
      "batched_graph_lru_hit_rate",
      JsonValue(lru_denom > 0.0 ? (static_cast<double>(st.batched_graph_lru_hits) / lru_denom)
                                : 0.0));
  o.emplace_back("last_slot", JsonValue(static_cast<int64_t>(st.last_slot)));
  o.emplace_back("last_action", JsonValue(std::string(st.last_action ? st.last_action : "none")));
  o.emplace_back("last_reuse_tokens", JsonValue(static_cast<uint64_t>(st.last_reuse_tokens)));
  o.emplace_back("last_bind_ms", JsonValue(st.last_bind_ms));
  return JsonValue(std::move(o));
}

JsonValue memory_sample_json(const MemorySample& m) {
  JsonValue::Object o;
  o.emplace_back("mem_available_mib", JsonValue(m.mem_available_mib));
  o.emplace_back("process_rss_mib", JsonValue(m.process_rss_mib));
  o.emplace_back("device_resident_bytes", JsonValue(m.device_resident_bytes));
  return JsonValue(std::move(o));
}

/// One swap (`/health` `models.last_swap`, `/admin/model` `swap`).
JsonValue swap_outcome_json(const SwapOutcome& so) {
  JsonValue::Object o;
  o.emplace_back("ok", JsonValue(so.ok));
  o.emplace_back("swapped", JsonValue(so.swapped));
  o.emplace_back("in_place", JsonValue(so.in_place));
  o.emplace_back("restored_previous", JsonValue(so.restored_previous));
  o.emplace_back("from", JsonValue(so.from));
  o.emplace_back("to", JsonValue(so.to));
  o.emplace_back("error", JsonValue(so.error));
  o.emplace_back("validate_ms", JsonValue(so.validate_ms));
  o.emplace_back("unload_ms", JsonValue(so.unload_ms));
  o.emplace_back("load_ms", JsonValue(so.load_ms));
  o.emplace_back("warmup_ms", JsonValue(so.warmup_ms));
  o.emplace_back("total_ms", JsonValue(so.total_ms));
  o.emplace_back("finished_unix", JsonValue(so.finished_unix));
  o.emplace_back("before", memory_sample_json(so.before));
  o.emplace_back("after_unload", memory_sample_json(so.after_unload));
  o.emplace_back("after_load", memory_sample_json(so.after_load));
  return JsonValue(std::move(o));
}

/// The `/health` `prefix_match` object: running totals plus the last request's match.
JsonValue prefix_match_json(const PrefixMatchTotals& t, uint64_t inflight_prefix_waits) {
  JsonValue::Object reasons;
  for (size_t i = 0; i < kMatchEndCount; ++i) {
    reasons.emplace_back(match_end_name(static_cast<MatchEnd>(i)), JsonValue(t.reasons[i]));
  }
  JsonValue::Object last;
  last.emplace_back("valid", JsonValue(t.has_last));
  if (t.has_last) {
    last.emplace_back("reason", JsonValue(match_end_name(t.last.reason)));
    last.emplace_back("prompt_tokens", JsonValue(static_cast<uint64_t>(t.last.prompt_tokens)));
    last.emplace_back("matched_tokens", JsonValue(static_cast<uint64_t>(t.last.matched_tokens)));
    last.emplace_back("cached_tokens", JsonValue(t.last_cached_tokens));
    last.emplace_back("previous_prompt_tokens",
                      JsonValue(static_cast<uint64_t>(t.last.previous_prompt_tokens)));
    last.emplace_back("previous_generated_tokens",
                      JsonValue(static_cast<uint64_t>(t.last.previous_generated_tokens)));
    last.emplace_back("message_index", JsonValue(static_cast<uint64_t>(t.last.message_index)));
    last.emplace_back("in_system_prefix", JsonValue(t.last.in_system_prefix));
  }
  const double denom = (t.prompt_tokens > 0) ? static_cast<double>(t.prompt_tokens) : 1.0;
  JsonValue::Object o;
  o.emplace_back("requests", JsonValue(t.requests));
  o.emplace_back("prompt_tokens", JsonValue(t.prompt_tokens));
  o.emplace_back("matched_tokens", JsonValue(t.matched_tokens));
  o.emplace_back("cached_tokens", JsonValue(t.cached_tokens));
  o.emplace_back("potential_hit_ratio", JsonValue(static_cast<double>(t.matched_tokens) / denom));
  o.emplace_back("cached_hit_ratio", JsonValue(static_cast<double>(t.cached_tokens) / denom));
  o.emplace_back("inflight_prefix_waits", JsonValue(inflight_prefix_waits));
  o.emplace_back("reasons", JsonValue(std::move(reasons)));
  o.emplace_back("last", JsonValue(std::move(last)));
  return JsonValue(std::move(o));
}

}  // namespace

void apply_scheduler_env_overrides(ServerConfig& cfg) {
  auto parse_clamped_u32 = [](const char* name, uint32_t lo, uint32_t hi, uint32_t* out) {
    const char* raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') return;
    const std::string trimmed = trim_ws(raw);
    if (trimmed.empty()) return;
    uint64_t parsed = 0;
    const char* begin = trimmed.data();
    const char* end = begin + trimmed.size();
    auto [ptr, ec] = std::from_chars(begin, end, parsed);
    if (ec == std::errc::result_out_of_range && ptr == end && trimmed.front() != '-') {
      std::fprintf(stderr,
                   "[arcjet-sched] WARNING: %s='%s' exceeds ceiling %u; clamping to %u\n",
                   name, raw, hi, hi);
      *out = hi;
      return;
    }
    if (ec != std::errc() || ptr != end) {
      std::fprintf(stderr,
                   "[arcjet-sched] WARNING: invalid %s='%s' (expected integer in %u..%u); using %u\n",
                   name, raw, lo, hi, *out);
      return;
    }
    if (parsed < lo || parsed > hi) {
      const uint32_t clamped = static_cast<uint32_t>(
          std::clamp<uint64_t>(parsed, static_cast<uint64_t>(lo), static_cast<uint64_t>(hi)));
      std::fprintf(stderr,
                   "[arcjet-sched] WARNING: %s='%s' outside %u..%u; clamping to %u\n",
                   name, raw, lo, hi, clamped);
      *out = clamped;
      return;
    }
    *out = static_cast<uint32_t>(parsed);
  };

  parse_clamped_u32("ARCJET_MAX_ACTIVE", 1u, BatchDecodePolicy::kMaxM, &cfg.max_active_requests);
  parse_clamped_u32("ARCJET_MAX_BATCH", 1u, BatchDecodePolicy::kMaxM, &cfg.max_batch_decode);
  parse_clamped_u32("ARCJET_CONTENDED_PREFILL_CHUNK", 0u, 1048576u,
                    &cfg.contended_prefill_chunk_tokens);
}

JsonValue HttpServer::models_status_json() const {
  const ModelStatus ms = models_->status();
  JsonValue::Object o;
  o.emplace_back("active", JsonValue(ms.active));
  o.emplace_back("loaded", JsonValue(ms.loaded));
  JsonValue::Array avail;
  for (const std::string& n : ms.available) avail.emplace_back(JsonValue(n));
  o.emplace_back("available", JsonValue(std::move(avail)));
  o.emplace_back("switchable", JsonValue(models_->registry().switchable()));
  o.emplace_back("swapping", JsonValue(ms.swapping));
  o.emplace_back("swapping_to", JsonValue(ms.swapping_to));
  o.emplace_back("swap_count", JsonValue(ms.swap_count));
  o.emplace_back("swap_failures", JsonValue(ms.swap_failures));
  o.emplace_back("device_resident_bytes", JsonValue(ms.device_resident_bytes));
  o.emplace_back("last_error", JsonValue(ms.last_error));
  o.emplace_back("last_swap", ms.has_last_swap ? swap_outcome_json(ms.last_swap) : JsonValue(nullptr));
  {
    JsonValue::Array problems;
    for (const AliasProblem& p : ms.alias_problems) {
      JsonValue::Object po;
      po.emplace_back("name", JsonValue(p.name));
      po.emplace_back("path", JsonValue(p.path));
      po.emplace_back("error", JsonValue(p.error));
      problems.emplace_back(JsonValue(std::move(po)));
    }
    o.emplace_back("alias_problems", JsonValue(std::move(problems)));
  }
  {
    // Requests that named a model this server does not know (a typo, or a client's own background
    // model name): answered by the loaded model, never switched. See docs/model-switching.md.
    std::lock_guard<std::mutex> lk(unknown_mu_);
    JsonValue::Object u;
    u.emplace_back("count", JsonValue(unknown_name_count_));
    u.emplace_back("last_name", JsonValue(unknown_last_name_));
    u.emplace_back("served_by", JsonValue(unknown_last_served_by_));
    o.emplace_back("unknown_name_requests", JsonValue(std::move(u)));
  }
  return JsonValue(std::move(o));
}

void HttpServer::check_model_aliases() {
  const auto problems = models_->check_aliases();
  for (const AliasProblem& p : problems) {
    std::fprintf(stderr,
                 "[arcjet-model] WARN alias '%s' (%s) cannot be loaded: %s. It still shows in model lists; "
                 "choosing it will fail with a 503 until the file is fixed.\n",
                 p.name.c_str(), p.path.c_str(), p.error.c_str());
  }
  if (problems.empty() && models_->registry().switchable()) {
    std::fprintf(stderr, "[arcjet-model] all %zu model aliases passed the start-up file check\n",
                 models_->registry().size() - 1);
  }
}

void HttpServer::refresh_after_swap() {
  engine_max_seqs_.store(std::max<uint32_t>(1u, engine_->max_concurrent_sequences()), std::memory_order_release);
  engine_max_batch_.store(std::max<uint32_t>(1u, engine_->max_batch_decode_size()), std::memory_order_release);
  refresh_picture_refusal();
  sched_.reset_policy_preserving_batch();  // Ticket 02: keep measured batch EMAs across swaps
  const EngineStats es = engine_->stats();
  prompt_lookup_index_bytes_.store(es.lookup_index_bytes, std::memory_order_release);
  // The engine's cached prefix went with the unloaded model: an earlier request's tokens can no
  // longer be reused, so the telemetry must not explain a cache miss by a match that cannot exist.
  prefix_tracker_->clear();
  {
    std::lock_guard<std::mutex> p_lk(inflight_prefix_mu_);
    warm_prefixes_.clear();
  }
  {
    std::lock_guard<std::mutex> lk(last_stats_mu_);
    ssd_snapshot_ = es.ssd;
    slot_snapshot_ = es.slots;
    draft_provider_snap_ = es.draft_provider;
    // The last request belonged to the model that is gone; never show its numbers as the new one's.
    last_stats_ = LastRequestStats{};
  }
  set_v14_snapshot(this, engine_->v14_telemetry());
}

std::string HttpServer::early_head_model(bool named, const std::string& name) const {
  if (!named) return {};
  std::string base_name;
  parse_model_context_suffix(name, &base_name, nullptr);
  const ModelEntry* e = models_->registry().find(base_name);
  return e != nullptr ? e->name : std::string();
}

void HttpServer::note_unknown_name(const std::string& named) {
  if (named.empty() || models_->registry().find(named) != nullptr) return;
  const std::string served_by = models_->active_name();
  // Client-controlled text goes into a log line and into /health: keep it short and printable.
  std::string shown;
  for (const char ch : named) {
    if (shown.size() >= 96) break;
    const auto c = static_cast<unsigned char>(ch);
    shown.push_back((c < 0x20 || c >= 0x7f) ? '?' : ch);
  }
  uint64_t count = 0;
  {
    std::lock_guard<std::mutex> lk(unknown_mu_);
    count = ++unknown_name_count_;
    unknown_last_name_ = shown;
    unknown_last_served_by_ = served_by;
  }
  // The first few are worth a line each (a typo shows up at once); after that every 100th, so a
  // client that always sends an odd name cannot flood the log.
  if (count <= 5 || count % 100 == 0) {
    std::fprintf(stderr,
                 "[arcjet-model] request named '%s', which is not a registered model: answered by "
                 "'%s' without switching (%llu such requests so far)\n",
                 shown.c_str(), served_by.c_str(), static_cast<unsigned long long>(count));
  }
}

bool HttpServer::ensure_model_locked(const std::string& named_model, int client_fd,
                                     ErrorStyle style,
                                     const std::function<bool()>& finish_stream) {
  note_unknown_name(named_model);
  const ModelEntry* target = models_->pending_target(named_model);
  if (target == nullptr) return true;
  // (The caller already dropped requests whose client left while queued: nobody pays a swap for them.)
  // A streaming client is kept alive during the swap by the request's own keepalive helper (the one
  // that already covers the queue wait and will cover the prefill): it is the only writer on the
  // socket here, so nothing is written from this thread until it has been stopped.
  const SwapOutcome outcome = models_->activate(*target);
  refresh_after_swap();
  if (outcome.ok) return true;

  const bool stream_committed = finish_stream ? finish_stream() : false;
  if (stream_committed) {
    if (style == ErrorStyle::OpenAi) {
      send_openai_stream_error(client_fd, outcome.error, "model_unavailable");
    } else {
      send_anthropic_stream_error(client_fd, outcome.error);
    }
  } else if (style == ErrorStyle::OpenAi) {
    send_error_json(client_fd, 503, "Service Unavailable", outcome.error, "server_error",
                    "model_unavailable");
  } else {
    send_anthropic_error_json(client_fd, 503, "Service Unavailable", "api_error", outcome.error);
  }
  return false;
}

void HttpServer::handle_admin_model(int client_fd, const std::string& method,
                                    const std::string& body) {
  if (method == "GET") {
    send_json_response(client_fd, 200, "OK", models_status_json().dump(), {},
                       /*allow_cors=*/false);
    return;
  }
  if (method != "POST") {
    send_error_json(client_fd, 405, "Method Not Allowed", "Use GET or POST on /admin/model",
                    "invalid_request_error", "method_not_allowed", {}, /*allow_cors=*/false);
    return;
  }
  if (!ready_.load(std::memory_order_acquire)) {
    send_error_json(client_fd, 503, "Service Unavailable",
                    "Server is warming up; retry once /health returns 200 ready", "server_error",
                    "warming_up", {}, /*allow_cors=*/false);
    return;
  }
  auto parsed = JsonValue::parse(body);
  const JsonValue* m = (parsed.ok() && parsed.value().is_object()) ? parsed.value().find("model")
                                                                    : nullptr;
  if (m == nullptr || !m->is_string() || m->as_string().empty()) {
    send_error_json(client_fd, 400, "Bad Request",
                    "Body must be a JSON object like {\"model\": \"NAME\"}",
                    "invalid_request_error", "invalid_request", {}, /*allow_cors=*/false);
    return;
  }
  std::string admin_base_model;
  parse_model_context_suffix(m->as_string(), &admin_base_model, nullptr);
  const ModelEntry* target = models_->registry().find(admin_base_model);
  if (target == nullptr) {
    std::string names;
    for (const ModelEntry& e : models_->registry().entries()) {
      if (!names.empty()) names += ", ";
      names += e.name;
    }
    send_error_json(client_fd, 404, "Not Found",
                    "Unknown model '" + m->as_string() + "'. Available: " + names,
                    "invalid_request_error", "model_not_found", {}, /*allow_cors=*/false);
    return;
  }
  std::lock_guard<EngineScheduler> engine_lk(sched_);  // ticket 32b: drains requests in flight first
  const SwapOutcome outcome = models_->activate(*target);
  refresh_after_swap();
  JsonValue::Object root;
  root.emplace_back("ok", JsonValue(outcome.ok));
  root.emplace_back("model", JsonValue(models_->active_name()));
  root.emplace_back("swap", swap_outcome_json(outcome));
  root.emplace_back("models", models_status_json());
  if (outcome.ok) {
    send_json_response(client_fd, 200, "OK", JsonValue(std::move(root)).dump(), {},
                       /*allow_cors=*/false);
  } else {
    send_json_response(client_fd, 503, "Service Unavailable", JsonValue(std::move(root)).dump(), {},
                       /*allow_cors=*/false);
  }
}

Result<void> HttpServer::warmup_engine(uint32_t prefill_tokens, uint32_t decode_steps) {
  if (!engine_) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "warmup_engine: InferenceEngine is null");
  }
  if (ready_.load(std::memory_order_acquire)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "warmup_engine: server is already ready");
  }
  std::lock_guard<EngineScheduler> engine_lk(sched_);
  if (ready_.load(std::memory_order_acquire)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "warmup_engine: server is already ready");
  }
  const auto t0 = std::chrono::steady_clock::now();
  auto r = run_warmup_locked(prefill_tokens, decode_steps);
  if (!r.ok()) return r;
  const auto t1 = std::chrono::steady_clock::now();
  warmup_ms_.store(std::chrono::duration<double, std::milli>(t1 - t0).count(),
                   std::memory_order_release);
  ready_.store(true, std::memory_order_release);
  return Result<void>::Ok();
}

Result<void> HttpServer::run_warmup_locked(uint32_t prefill_tokens, uint32_t decode_steps) {
  const uint32_t max_ctx =
      (config_.context_len > 8u)
          ? (config_.context_len - 8u)
          : std::max<uint32_t>(1u, config_.context_len);
  const uint32_t target_tokens = std::max<uint32_t>(1u, std::min<uint32_t>(prefill_tokens, max_ctx));

  // Build a deterministic, diverse token sequence (prose + code + JSON) without stop tokens
  // so warmup exercises prefill chunks, all MoE experts, Engram n-grams, and decode/MTP paths.
  static constexpr std::string_view kWarmupCorpus =
      "ARCJet inference runtime warmup sequence verifying matrix kernels, sparse attention, "
      "recurrent DeltaNet states, and low-latency streaming output. "
      "function compute(items) { return items.map((x, i) => ({ idx: i, val: x * 2 + 1 })); } "
      "{\"status\": \"warming_up\", \"metrics\": [1, 2, 3, 5, 8, 13, 21, 34], \"ok\": true}\n";

  const auto stop_toks = tokenizer_.stop_tokens();
  std::vector<uint32_t> seed_tokens;
  for (uint32_t tid : tokenizer_.encode(kWarmupCorpus, /*parse_special=*/false)) {
    if (std::find(stop_toks.begin(), stop_toks.end(), tid) == stop_toks.end()) {
      seed_tokens.push_back(tid);
    }
  }
  if (seed_tokens.empty()) {
    seed_tokens.push_back(1u);
  }

  std::vector<uint32_t> warmup_tokens;
  warmup_tokens.reserve(target_tokens);
  while (warmup_tokens.size() < target_tokens) {
    for (uint32_t tid : seed_tokens) {
      warmup_tokens.push_back(tid);
      if (warmup_tokens.size() >= target_tokens) break;
    }
  }

  auto pre_res = engine_->prefill(warmup_tokens);
  if (!pre_res.ok()) {
    engine_->reset();
    return pre_res;
  }

  GenerationRequest wreq;
  wreq.prompt_tokens = warmup_tokens;
  wreq.max_new_tokens = decode_steps;
  wreq.temperature = 0.0f;
  wreq.top_k = 1u;
  wreq.top_p = 1.0f;
  wreq.seed = 42ULL;
  wreq.stop_tokens.clear();

  for (uint32_t step = 0; step < decode_steps; ++step) {
    auto step_res = engine_->decode_step(wreq);
    if (!step_res.ok()) {
      engine_->reset();
      return Result<void>::Err(step_res.error(), step_res.message());
    }
  }

  engine_->reset();
  {
    std::lock_guard<std::mutex> p_lk(inflight_prefix_mu_);
    warm_prefixes_.clear();
  }
  refresh_ssd_snapshot(engine_->stats());
  engine_max_seqs_.store(std::max<uint32_t>(1u, engine_->max_concurrent_sequences()), std::memory_order_release);
  engine_max_batch_.store(std::max<uint32_t>(1u, engine_->max_batch_decode_size()), std::memory_order_release);
  refresh_picture_refusal();
  return Result<void>::Ok();
}

Result<void> HttpServer::start() {
  if (running_.load()) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "Server is already running");
  }
  if (!engine_) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "InferenceEngine cannot be null");
  }
  {
    // Expose the SSD prefix-cache index rebuilt at load (restart survival) before any request.
    std::lock_guard<EngineScheduler> engine_lk(sched_);
    refresh_ssd_snapshot(engine_->stats());
    engine_max_seqs_.store(std::max<uint32_t>(1u, engine_->max_concurrent_sequences()), std::memory_order_release);
  engine_max_batch_.store(std::max<uint32_t>(1u, engine_->max_batch_decode_size()), std::memory_order_release);
  refresh_picture_refusal();
  }

  std::signal(SIGPIPE, SIG_IGN);

  if (::pipe(wakeup_pipe_) != 0) {
    return Result<void>::Err(ErrorCode::IO_ERROR, "Failed to create wakeup pipe");
  }

  listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
  if (listen_fd_ < 0) {
    ::close(wakeup_pipe_[0]);
    ::close(wakeup_pipe_[1]);
    wakeup_pipe_[0] = wakeup_pipe_[1] = -1;
    return Result<void>::Err(ErrorCode::IO_ERROR, "Failed to create listening socket");
  }

  int reuse = 1;
  ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(config_.port);
  if (config_.host.empty() || config_.host == "0.0.0.0") {
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
  } else if (::inet_pton(AF_INET, config_.host.c_str(), &addr.sin_addr) != 1) {
    ::close(listen_fd_);
    ::close(wakeup_pipe_[0]);
    ::close(wakeup_pipe_[1]);
    listen_fd_ = wakeup_pipe_[0] = wakeup_pipe_[1] = -1;
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "Invalid bind host address: " + config_.host);
  }

  if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
    std::string msg = "Failed to bind socket on " + config_.host + ":" +
                      std::to_string(config_.port) + " (" + std::strerror(errno) + ")";
    ::close(listen_fd_);
    ::close(wakeup_pipe_[0]);
    ::close(wakeup_pipe_[1]);
    listen_fd_ = wakeup_pipe_[0] = wakeup_pipe_[1] = -1;
    return Result<void>::Err(ErrorCode::IO_ERROR, std::move(msg));
  }

  socklen_t len = sizeof(addr);
  if (::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&addr), &len) == 0) {
    bound_port_.store(ntohs(addr.sin_port));
  }

  if (::listen(listen_fd_, 64) < 0) {
    ::close(listen_fd_);
    ::close(wakeup_pipe_[0]);
    ::close(wakeup_pipe_[1]);
    listen_fd_ = wakeup_pipe_[0] = wakeup_pipe_[1] = -1;
    return Result<void>::Err(ErrorCode::IO_ERROR, "Failed to listen on socket");
  }

  stop_requested_.store(false);
  running_.store(true);
  if (engine_ && !config_.kv_cache_dir.empty()) {
    const std::string corpus_path = config_.kv_cache_dir + "/suffix_corpus.bin";
    std::lock_guard<EngineScheduler> engine_lk(sched_);
    (void)engine_->load_suffix_corpus(corpus_path);
  }
  accept_thread_ = std::thread(&HttpServer::accept_loop, this);
  note_activity();
  idle_thread_ = std::thread(&HttpServer::idle_loop, this);
  return Result<void>::Ok();
}

void HttpServer::note_activity() noexcept {
  last_activity_ms_.store(std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now().time_since_epoch())
                              .count(),
                          std::memory_order_release);
}

void HttpServer::idle_loop() {
  int64_t last_idle_touch_ms = 0;
  while (running_.load()) {
    {
      std::unique_lock<std::mutex> lk(idle_mu_);
      idle_cv_.wait_for(lk, std::chrono::milliseconds(250), [this] { return !running_.load(); });
    }
    if (!running_.load()) break;
    if (vision_) {
      // Trim host row cache / memory pressure without touching the GPU, and close an idle GPU
      // vision encoder ONLY while holding `sched_.try_lock()` so teardown never races LLM turns.
      vision_->tidy(/*allow_close_encoder=*/false);
      if (vision_->encoder_close_due() && sched_.try_lock()) {
        try {
          vision_->tidy(/*allow_close_encoder=*/true);
        } catch (...) {
        }
        sched_.unlock();
      }
    }
    const int64_t now = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now().time_since_epoch())
                            .count();
    const int64_t idle_ms = now - last_activity_ms_.load(std::memory_order_acquire);
    if (idle_ms < kIdleWorkAfterMs) continue;
    const bool want_engine_idle = engine_ && engine_->idle_work_pending();
    const bool want_arena_touch =
        ready_.load(std::memory_order_acquire) &&
        runtime::arena_idle_touch_enabled() &&
        (idle_ms >= runtime::kArenaIdleTouchIntervalMs) &&
        (now - last_idle_touch_ms >= runtime::kArenaIdleTouchIntervalMs);
    if (!want_engine_idle && !want_arena_touch) continue;
    if (!sched_.try_lock()) continue;  // a request is in flight or queued (ticket 32b: idle work is lowest priority)
    try {
      if (engine_ && engine_->idle_work_pending()) {
        engine_->run_idle_work();
        refresh_ssd_snapshot(engine_->stats());
      }
      if (want_arena_touch && ready_.load(std::memory_order_acquire)) {
        (void)runtime::run_active_arena_idle_touch();
        last_idle_touch_ms = now;
      }
    } catch (...) {
    }
    sched_.unlock();
  }
}

void HttpServer::stop() {
  if (!running_.exchange(false)) return;
  stop_requested_.store(true);
  idle_cv_.notify_all();
  inflight_prefix_cv_.notify_all();
  if (idle_thread_.joinable()) idle_thread_.join();
  if (wakeup_pipe_[1] >= 0) {
    char b = 1;
    ssize_t ignored = ::write(wakeup_pipe_[1], &b, 1);
    (void)ignored;
  }
  if (accept_thread_.joinable()) {
    accept_thread_.join();
  }
  {
    std::unique_lock<std::mutex> lk(workers_mu_);
    workers_cv_.wait(lk, [this]() { return active_workers_ == 0; });
  }
  // Ticket 32a: a large SSD capture deferred to idle is written before the process goes away.
  if (engine_) {
    sched_.lock();
    try {
      if (engine_->idle_work_pending()) engine_->run_idle_work();
      if (!config_.kv_cache_dir.empty()) {
        (void)engine_->save_suffix_corpus(config_.kv_cache_dir + "/suffix_corpus.bin");
      }
    } catch (...) {
    }
    sched_.unlock();
  }
  if (listen_fd_ >= 0) {
    ::close(listen_fd_);
    listen_fd_ = -1;
  }
  if (wakeup_pipe_[0] >= 0) {
    ::close(wakeup_pipe_[0]);
    wakeup_pipe_[0] = -1;
  }
  if (wakeup_pipe_[1] >= 0) {
    ::close(wakeup_pipe_[1]);
    wakeup_pipe_[1] = -1;
  }
  bound_port_.store(0);
}

void HttpServer::accept_loop() {
  while (!stop_requested_.load()) {
    pollfd pfds[2]{};
    pfds[0].fd = listen_fd_;
    pfds[0].events = POLLIN;
    pfds[1].fd = wakeup_pipe_[0];
    pfds[1].events = POLLIN;

    int rc = ::poll(pfds, 2, -1);
    if (rc < 0) {
      if (errno == EINTR) continue;
      break;
    }
    if (stop_requested_.load() || (pfds[1].revents & POLLIN)) {
      break;
    }
    if (pfds[0].revents & POLLIN) {
      sockaddr_in client_addr{};
      socklen_t client_len = sizeof(client_addr);
      int client_fd =
          ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&client_addr), &client_len);
      if (client_fd < 0) {
        if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
        break;
      }
      (void)configure_client_socket(client_fd);
      {
        std::lock_guard<std::mutex> lk(workers_mu_);
        if (active_workers_ >= kMaxConcurrentConnections) {
          send_error_json(client_fd, 503, "Service Unavailable",
                          "Too many concurrent connections", "server_error",
                          "overloaded");
          ::close(client_fd);
          continue;
        }
        ++active_workers_;
      }
      try {
        std::thread([this, client_fd]() {
          try {
            handle_client(client_fd);
          } catch (const std::exception& e) {  // e.g. out of memory: this request ends, not the server
            std::fprintf(stderr, "[arcjet-server] request dropped: %s\n", e.what());
          }
          ::close(client_fd);
          std::lock_guard<std::mutex> lk(workers_mu_);
          --active_workers_;
          workers_cv_.notify_all();
        }).detach();
      } catch (...) {
        ::close(client_fd);
        std::lock_guard<std::mutex> lk(workers_mu_);
        --active_workers_;
        workers_cv_.notify_all();
      }
    }
  }
}

void HttpServer::handle_client(int client_fd) {
  LargeBody large_body(this, client_fd);
  std::string large_target;  // set = a body over the text limit was announced for it
  auto req_res = read_http_request(
      client_fd, stop_requested_,
      [&](const ParsedHttpRequest& r, size_t content_length) {
        large_target = r.target;
        return large_body.admit(r.method, r.target, content_length);
      },
      std::chrono::milliseconds(config_.large_body_stall_ms));
  if (!req_res.ok()) {
    large_body.release();
    const bool unavailable = req_res.error() == ErrorCode::UNAVAILABLE;
    if (unavailable || req_res.error() == ErrorCode::INVALID_ARGUMENT) {
      send_body_refusal(client_fd, large_target, unavailable ? 503 : 400, req_res.message());
      if (!large_target.empty()) discard_unread_body(client_fd, stop_requested_);
    }
    return;
  }
  auto& req = req_res.value();

  if (req.method == "OPTIONS") {
    const bool is_admin = req.target.rfind("/admin/", 0) == 0;
    std::ostringstream oss;
    oss << "HTTP/1.1 204 No Content\r\n";
    if (const std::string cors = cors_origin_line(!is_admin); !cors.empty()) {
      oss << cors
          << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
          << "Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta, X-ARCJet-Max-Context\r\n";
    }
    oss << "Connection: close\r\n\r\n";
    send_all(client_fd, oss.str());
    return;
  }

  if (req.method == "GET" && req.target == "/health") {
    const bool warmed_up = ready_.load(std::memory_order_acquire);
    // Read immutable ServerConfig fields + lock-free host memory + mutex-guarded last_stats_
    // directly so /health never races with concurrent engine_->prefill/decode mutations.
    const uint64_t mem_mib = query_mem_available_mib();
    // Ticket 31: a swap is not "not ready": requests queue and are answered when it ends, and the
    // container healthcheck (curl -f, 3 x 10 s) must not call the server dead meanwhile. Only a
    // server with no model loaded (a swap and its restore both failed) answers 503.
    const ModelStatus model_status = models_->status();
    const bool is_ready = warmed_up && (model_status.loaded || model_status.swapping);
    const char* status_text = !warmed_up ? "warming_up"
                              : model_status.swapping ? "swapping_model"
                              : !model_status.loaded ? "model_unavailable"
                                                      : "ready";
    JsonValue::Object obj;
    obj.emplace_back("status", JsonValue(status_text));
    obj.emplace_back("model", JsonValue(model_status.active.empty() ? config_.model_id
                                                                    : model_status.active));
    obj.emplace_back("models", models_status_json());
    obj.emplace_back("process_rss_mib", JsonValue(query_process_rss_mib()));
    obj.emplace_back("dtype", JsonValue(config_.dtype));
    obj.emplace_back("context_len", JsonValue(config_.context_len));
    obj.emplace_back("mtp_enabled", JsonValue(config_.mtp_enabled));
    obj.emplace_back("prompt_lookup_enabled",
                     JsonValue(config_.mtp_enabled && config_.prompt_lookup_enabled));
    obj.emplace_back(
        "prompt_lookup_index_bytes",
        JsonValue(prompt_lookup_index_bytes_.load(std::memory_order_acquire)));
    // Ticket 14: which MTP rejection-recovery path is live ("replay" | "tape" | "n/a" when MTP is
    // off) and what ARCJET_MTP_ROLLBACK asked for (differs only after an unsupported-shape fallback).
    {
      const auto rollback_name = [](uint32_t m) -> const char* {
        return m == 0u ? "replay" : (m == 1u ? "tape" : "n/a");
      };
      obj.emplace_back("mtp_rollback_mode",
                       JsonValue(rollback_name(mtp_rollback_mode_.load(std::memory_order_acquire))));
      obj.emplace_back(
          "mtp_rollback_requested",
          JsonValue(rollback_name(mtp_rollback_requested_.load(std::memory_order_acquire))));
    }
    obj.emplace_back("mtp_prompt_kv_enabled",
                     JsonValue(config_.mtp_enabled &&
                               mtp_prompt_kv_enabled_.load(std::memory_order_acquire)));
    obj.emplace_back("mem_available_mib", JsonValue(mem_mib));
    {
      const runtime::ArenaHealthTelemetry atel = runtime::query_arena_health_telemetry();
      obj.emplace_back("drm_driver", JsonValue(atel.drm_driver));
      obj.emplace_back("arena_read_gbps", JsonValue(atel.arena_read_gbps));
      obj.emplace_back("min_arena_read_gbps", JsonValue(atel.min_arena_read_gbps));
      obj.emplace_back("shmem_huge_coverage_ratio", JsonValue(atel.shmem_huge_coverage_ratio));
      obj.emplace_back("pde_2m_coverage_ratio", JsonValue(atel.pde_2m_coverage_ratio));
      obj.emplace_back("buddy_order9_equiv_gib", JsonValue(atel.buddy_order9_equiv_gib));
      obj.emplace_back("keeper_hit", JsonValue(atel.keeper_hit));

      JsonValue::Object arena_obj;
      arena_obj.emplace_back("drm_driver", JsonValue(atel.drm_driver));
      arena_obj.emplace_back("arena_read_gbps", JsonValue(atel.arena_read_gbps));
      arena_obj.emplace_back("min_arena_read_gbps", JsonValue(atel.min_arena_read_gbps));
      arena_obj.emplace_back("shmem_huge_coverage_ratio",
                             JsonValue(atel.shmem_huge_coverage_ratio));
      arena_obj.emplace_back("pde_2m_coverage_ratio", JsonValue(atel.pde_2m_coverage_ratio));
      arena_obj.emplace_back("buddy_order9_equiv_gib", JsonValue(atel.buddy_order9_equiv_gib));
      arena_obj.emplace_back("keeper_enabled", JsonValue(atel.keeper_enabled));
      arena_obj.emplace_back("keeper_hit", JsonValue(atel.keeper_hit));
      arena_obj.emplace_back("keeper_hits", JsonValue(atel.keeper_hits));
      arena_obj.emplace_back("keeper_imports", JsonValue(atel.keeper_imports));
      arena_obj.emplace_back("vmem_segment_count", JsonValue(atel.vmem_segment_count));
      arena_obj.emplace_back("vmem_repaired_segments", JsonValue(atel.vmem_repaired_segments));
      arena_obj.emplace_back("copy_demoted_to_compute", JsonValue(atel.copy_demoted_to_compute));
      arena_obj.emplace_back(
          "total_device_mib",
          JsonValue(static_cast<double>(atel.total_device_bytes) / (1024.0 * 1024.0)));
      arena_obj.emplace_back(
          "shmem_huge_mib",
          JsonValue(static_cast<double>(atel.total_shmem_huge_bytes) / (1024.0 * 1024.0)));
      arena_obj.emplace_back("idle_touch_enabled", JsonValue(runtime::arena_idle_touch_enabled()));
      arena_obj.emplace_back("idle_touch_runs", JsonValue(atel.idle_touch_runs));
      obj.emplace_back("arena", JsonValue(std::move(arena_obj)));
    }
    obj.emplace_back("warmup_ms", JsonValue(warmup_ms_.load(std::memory_order_acquire)));
    obj.emplace_back("tool_grammar_enabled", JsonValue(config_.tool_grammar_enabled));
    obj.emplace_back("context_overflow_rejections",
                     JsonValue(overflow_rejections_.load(std::memory_order_relaxed)));
    obj.emplace_back("empty_answer_rescues",
                     JsonValue(empty_answer_rescues_.load(std::memory_order_relaxed)));
    {
      // Ticket 24: streams that had to wait longer than one interval and were kept alive by the server.
      JsonValue::Object ka;
      ka.emplace_back("interval_ms", JsonValue(static_cast<uint64_t>(config_.keepalive_interval_ms)));
      ka.emplace_back("streams_opened_early",
                      JsonValue(keepalive_streams_opened_.load(std::memory_order_relaxed)));
      ka.emplace_back("frames_sent", JsonValue(keepalive_frames_sent_.load(std::memory_order_relaxed)));
      obj.emplace_back("prefill_keepalive", JsonValue(std::move(ka)));
    }
    SlotStats slot_snap_copy{};
    {
      std::lock_guard<std::mutex> lk(last_stats_mu_);
      slot_snap_copy = slot_snapshot_;
      JsonValue::Object last;
      last.emplace_back("valid", JsonValue(last_stats_.valid));
      last.emplace_back("ttft_ms", JsonValue(last_stats_.ttft_ms));
      last.emplace_back("parse_ms", JsonValue(last_stats_.parse_ms));
      last.emplace_back("render_ms", JsonValue(last_stats_.render_ms));
      last.emplace_back("tokenize_ms", JsonValue(last_stats_.tokenize_ms));
      last.emplace_back("queue_wait_ms", JsonValue(last_stats_.queue_wait_ms));
      last.emplace_back("bind_ms", JsonValue(last_stats_.bind_ms));
      last.emplace_back("prefill_ms", JsonValue(last_stats_.prefill_ms));
      last.emplace_back("first_token_ms", JsonValue(last_stats_.first_token_ms));
      {
        JsonValue::Object ttft;
        ttft.emplace_back("parse_ms", JsonValue(last_stats_.parse_ms));
        ttft.emplace_back("render_ms", JsonValue(last_stats_.render_ms));
        ttft.emplace_back("tokenize_ms", JsonValue(last_stats_.tokenize_ms));
        ttft.emplace_back("queue_wait_ms", JsonValue(last_stats_.queue_wait_ms));
        ttft.emplace_back("bind_ms", JsonValue(last_stats_.bind_ms));
        ttft.emplace_back("prefill_ms", JsonValue(last_stats_.prefill_ms));
        ttft.emplace_back("first_token_ms", JsonValue(last_stats_.first_token_ms));
        last.emplace_back("ttft_breakdown", JsonValue(std::move(ttft)));
      }
      last.emplace_back("pp_tok_s", JsonValue(last_stats_.pp_tok_s));
      last.emplace_back("tg_tok_s", JsonValue(last_stats_.tg_tok_s));
      last.emplace_back("prompt_tokens", JsonValue(last_stats_.prompt_tokens));
      last.emplace_back("cached_tokens", JsonValue(last_stats_.cached_tokens));
      last.emplace_back("completion_tokens", JsonValue(last_stats_.completion_tokens));
      last.emplace_back("lookup_proposals", JsonValue(last_stats_.lookup_proposals));
      last.emplace_back("lookup_accepted", JsonValue(last_stats_.lookup_accepted));
      last.emplace_back("lookup_steps", JsonValue(last_stats_.lookup_steps));
      last.emplace_back("lookup_hit_rate", JsonValue(last_stats_.lookup_hit_rate));
      last.emplace_back("lookup_accept_rate", JsonValue(last_stats_.lookup_accept_rate));
      last.emplace_back("lookup_index_bytes", JsonValue(last_stats_.lookup_index_bytes));
      last.emplace_back("lookup_work_ms", JsonValue(last_stats_.lookup_work_ms));
      last.emplace_back("grammar_redraws", JsonValue(last_stats_.grammar_redraws));
      last.emplace_back("grammar_forced_steps", JsonValue(last_stats_.grammar_forced_steps));
      last.emplace_back("grammar_forced_proposals",
                        JsonValue(last_stats_.grammar_forced_proposals));
      last.emplace_back("grammar_forced_accepted",
                        JsonValue(last_stats_.grammar_forced_accepted));
      obj.emplace_back("last_request", JsonValue(std::move(last)));
      obj.emplace_back("prefix_match",
                       prefix_match_json(prefix_totals_,
                                         inflight_prefix_waits_.load(std::memory_order_relaxed)));
      obj.emplace_back("ssd_prefix_cache", ssd_cache_json(ssd_snapshot_, config_.kv_cache_dir));
      obj.emplace_back("conversation_slots", slots_json(slot_snapshot_));
      {
        const auto& dp = draft_provider_snap_;
        JsonValue::Object dp_obj;
        dp_obj.emplace_back("mode",
                            JsonValue(dp.configured.empty() ? std::string("mtp") : dp.configured));
        dp_obj.emplace_back(
            "active_regime",
            JsonValue(dp.active_regime.empty() ? std::string("mtp") : dp.active_regime));
        dp_obj.emplace_back("dflash2_loaded", JsonValue(dp.dflash2_ready));
        dp_obj.emplace_back("dflash2_draft_k",
                            JsonValue(static_cast<uint64_t>(dp.dflash2_draft_k)));
        dp_obj.emplace_back("dflash2_steps", JsonValue(dp.dflash2_steps));
        dp_obj.emplace_back("dflash2_drafted", JsonValue(dp.dflash2_drafted));
        dp_obj.emplace_back("dflash2_accepted", JsonValue(dp.dflash2_accepted));
        dp_obj.emplace_back("dflash2_emitted", JsonValue(dp.dflash2_emitted));
        dp_obj.emplace_back(
            "dflash2_accept_rate",
            JsonValue(dp.dflash2_drafted > 0u
                          ? static_cast<double>(dp.dflash2_accepted) /
                                static_cast<double>(dp.dflash2_drafted)
                          : 0.0));
        dp_obj.emplace_back(
            "dflash2_avg_tok_per_step",
            JsonValue(dp.dflash2_steps > 0u
                          ? static_cast<double>(dp.dflash2_emitted) /
                                static_cast<double>(dp.dflash2_steps)
                          : 0.0));
        dp_obj.emplace_back("dflash2_draft_ms", JsonValue(dp.dflash2_draft_ms));
        dp_obj.emplace_back("dflash2_verify_ms", JsonValue(dp.dflash2_verify_ms));
        dp_obj.emplace_back("dflash2_rollback_ms", JsonValue(dp.dflash2_rollback_ms));
        dp_obj.emplace_back("dflash2_tap_rows",
                            JsonValue(static_cast<uint64_t>(dp.dflash2_tap_rows)));
        dp_obj.emplace_back("auto_dflash2_steps",
                            JsonValue(static_cast<uint64_t>(dp.auto_dflash2_steps)));
        dp_obj.emplace_back("auto_mtp_steps",
                            JsonValue(static_cast<uint64_t>(dp.auto_mtp_steps)));
        dp_obj.emplace_back("dflash2_truncations", JsonValue(dp.dflash2_truncations));
        dp_obj.emplace_back("dflash2_lazy_flushes", JsonValue(dp.dflash2_lazy_flushes));
        const uint64_t df_dev_bytes =
            dp.dflash2_weight_bytes + dp.dflash2_kv_ring_bytes + dp.dflash2_scratch_bytes;
        dp_obj.emplace_back(
            "dflash2_device_mib",
            JsonValue(static_cast<double>(df_dev_bytes) / (1024.0 * 1024.0)));
        obj.emplace_back("draft_provider", JsonValue(std::move(dp_obj)));
      }
    }
    obj.emplace_back("vision", vision_json());
    obj.emplace_back("v14", v14_telemetry_json(get_v14_snapshot(this)));
    obj.emplace_back("scheduler",
                     scheduler_json(sched_.stats(), sched_.config(),
                                    engine_max_seqs_.load(std::memory_order_acquire),
                                    room_waits_.load(std::memory_order_relaxed),
                                    inflight_prefix_waits_.load(std::memory_order_relaxed),
                                    slot_snap_copy));
    if (is_ready) {
      send_json_response(client_fd, 200, "OK", JsonValue(std::move(obj)).dump());
    } else {
      send_json_response(client_fd, 503, "Service Unavailable", JsonValue(std::move(obj)).dump());
    }
    return;
  }

  if (req.method == "GET" && req.target == "/v1/models") {
    // One body for both SDK families: OpenAI reads object/data[].id, Anthropic reads
    // data[].type/display_name/created_at plus the pagination fields. Every registered model is
    // listed (ticket 31), loaded or not: naming one in `model` loads it.
    const bool pics_on = pictures_enabled() && !engine_refuses_pictures_.load();
    const bool vids_on = video_enabled() && !engine_refuses_pictures_.load();
    JsonValue::Array data;
    for (const ModelEntry& e : models_->registry().entries()) {
      data.emplace_back(model_object(e.name, pics_on, vids_on));
    }
    JsonValue::Object root;
    root.emplace_back("object", JsonValue("list"));
    root.emplace_back("data", JsonValue(std::move(data)));
    root.emplace_back("has_more", JsonValue(false));
    root.emplace_back("first_id", JsonValue(models_->registry().entries().front().name));
    root.emplace_back("last_id", JsonValue(models_->registry().entries().back().name));
    send_json_response(client_fd, 200, "OK", JsonValue(std::move(root)).dump());
    return;
  }

  if (req.target == "/admin/model") {
    if (!is_admin_authorized(client_fd, req)) {
      send_json_response(
          client_fd, 403, "Forbidden",
          R"({"error":{"message":"Admin endpoints require loopback access or a valid ARCJET_ADMIN_TOKEN","type":"permission_error","code":"admin_forbidden"}})",
          {}, /*allow_cors=*/false);
      return;
    }
    handle_admin_model(client_fd, req.method, req.body);
    return;
  }

  if (req.method == "POST" && req.target == "/admin/index-workspace") {
    if (!is_admin_authorized(client_fd, req)) {
      send_json_response(
          client_fd, 403, "Forbidden",
          R"({"error":{"message":"Admin endpoints require loopback access or a valid ARCJET_ADMIN_TOKEN","type":"permission_error","code":"admin_forbidden"}})",
          {}, /*allow_cors=*/false);
      return;
    }
    handle_admin_index_workspace(client_fd, req.body);
    return;
  }

  if (req.method == "GET" && req.target.rfind("/v1/models/", 0) == 0) {
    // Single-model lookup (OpenAI and Anthropic "retrieve"): some apps call it after the user picks a
    // model from the list. Any registered model answers, loaded or not; the name is matched the same
    // way as in `model` (without regard to case).
    const std::string wanted =
        percent_decode(req.target.substr(std::string_view("/v1/models/").size()));
    std::string wanted_base;
    parse_model_context_suffix(wanted, &wanted_base, nullptr);
    if (const ModelEntry* e = models_->registry().find(wanted_base)) {
      const bool pics_on = pictures_enabled() && !engine_refuses_pictures_.load();
      const bool vids_on = video_enabled() && !engine_refuses_pictures_.load();
      send_json_response(client_fd, 200, "OK", model_object(e->name, pics_on, vids_on).dump());
    } else {
      send_not_found(client_fd, "model: " + wanted);
    }
    return;
  }

  if (req.method == "POST" && req.target == "/v1/chat/completions") {
    handle_chat_completions(client_fd, req.body, req.max_context_header, large_body);
    return;
  }

  if (req.method == "POST" && req.target == "/v1/messages") {
    handle_anthropic_messages(client_fd, req.body, req.max_context_header, large_body);
    return;
  }

  if (req.method == "POST" && req.target == "/v1/messages/count_tokens") {
    handle_anthropic_count_tokens(client_fd, req.body, large_body);
    return;
  }

  send_not_found(client_fd, "Unknown endpoint: " + req.target);
}

void HttpServer::refresh_ssd_snapshot(const EngineStats& estats) {
  if (models_) models_->note_resident_bytes(estats.resident_device_bytes);
  if (engine_) set_v14_snapshot(this, engine_->v14_telemetry());
  std::lock_guard<std::mutex> lk(last_stats_mu_);
  ssd_snapshot_ = estats.ssd;
  slot_snapshot_ = estats.slots;
  draft_provider_snap_ = estats.draft_provider;
}

void HttpServer::refresh_snapshots() {
  std::lock_guard<EngineScheduler> engine_lk(sched_);
  engine_max_seqs_.store(std::max<uint32_t>(1u, engine_->max_concurrent_sequences()), std::memory_order_release);
  engine_max_batch_.store(std::max<uint32_t>(1u, engine_->max_batch_decode_size()), std::memory_order_release);
  refresh_picture_refusal();
  const EngineStats es = engine_->stats();
  prompt_lookup_index_bytes_.store(es.lookup_index_bytes, std::memory_order_release);
  refresh_ssd_snapshot(es);
}

namespace {

std::string build_assistant_turn_key(std::string_view thinking,
                                     std::string_view text,
                                     const std::vector<ToolCall>& calls) {
  std::string key;
  key.reserve(thinking.size() + text.size() + calls.size() * 64u + 16u);
  key.append(thinking);
  key.push_back('\x1E');
  key.append(text);
  key.push_back('\x1E');
  for (const auto& c : calls) {
    key.append(c.name);
    key.push_back('\x1F');
    auto parsed = JsonValue::parse(c.arguments_json);
    if (parsed.ok()) {
      key.append(canonicalize_json_keys(parsed.value()).dump());
    } else {
      key.append(c.arguments_json);
    }
    key.push_back('\x1F');
  }
  return key;
}

std::string build_assistant_turn_key_parsed(std::string_view thinking,
                                            std::string_view text,
                                            const std::vector<ParsedToolCall>& calls) {
  std::vector<ToolCall> tmp;
  tmp.reserve(calls.size());
  for (const auto& c : calls) {
    tmp.push_back(ToolCall{c.id, c.name, c.arguments_json});
  }
  return build_assistant_turn_key(thinking, text, tmp);
}

bool path_has_prefix(std::string_view p, std::string_view prefix) noexcept {
  if (p == prefix) return true;
  if (prefix == "/") return !p.empty() && p.front() == '/';
  return p.size() > prefix.size() && p.rfind(prefix, 0) == 0 && p[prefix.size()] == '/';
}

bool is_forbidden_workspace_path(const std::filesystem::path& p) noexcept {
  const std::string s = p.string();
  if (s.empty() || s == "/") return true;
  for (std::string_view bad : {"/etc", "/private/etc", "/proc", "/sys", "/dev",
                               "/root", "/boot", "/var/run", "/private/var/run", "/run"}) {
    if (path_has_prefix(s, bad)) return true;
  }
#if defined(__linux__)
  struct stat st{};
  if (::stat(s.c_str(), &st) == 0) {
    const unsigned int maj = major(st.st_dev);
    const unsigned int min = minor(st.st_dev);
    for (unsigned int cand_min : {min, 0u}) {
      char sys_path[128];
      std::snprintf(sys_path, sizeof(sys_path), "/sys/dev/block/%u:%u/queue/rotational", maj, cand_min);
      FILE* rf = std::fopen(sys_path, "rb");
      if (rf != nullptr) {
        const int ch = std::fgetc(rf);
        std::fclose(rf);
        if (ch == '1') return true;
        break;
      }
    }
  }
#endif
  return false;
}

bool is_path_within(const std::filesystem::path& child,
                    const std::filesystem::path& root) noexcept {
  auto ci = child.begin();
  auto ri = root.begin();
  for (; ri != root.end(); ++ri, ++ci) {
    if (ci == child.end() || *ci != *ri) return false;
  }
  return true;
}

/// `rp.text[b, e)` as tokens, with the literal spans that reach into it.
std::vector<uint32_t> encode_range(const BpeTokenizer& tokenizer, const RenderedPrompt& rp, size_t b,
                                   size_t e) {
  std::vector<std::pair<size_t, size_t>> lit;
  for (const auto& r : rp.literal_spans) {
    if (r.second <= b) continue;
    if (r.first >= e) break;
    lit.emplace_back(std::max(r.first, b) - b, std::min(r.second, e) - b);
  }
  return tokenizer.encode_prompt(std::string_view(rp.text.data() + b, e - b), lit);
}

std::vector<uint32_t> resolve_mid_message_cc_token_offsets(
    const BpeTokenizer& tokenizer, const RenderedPrompt& rp,
    const std::vector<RequestPicture>& pictures = {},
    const std::vector<size_t>& video_slot_tokens = {},
    const std::vector<vision::VisionSpan>& spans = {}) {
  std::vector<uint32_t> out;
  if (rp.cache_control_offsets.size() <= rp.cache_control_im_end_ordinals.size()) {
    return out;
  }
  constexpr std::string_view kImEndNl = "<|im_end|>\n";
  const bool use_order = rp.media_order.size() == rp.pictures.size() + rp.videos.size();
  for (size_t off : rp.cache_control_offsets) {
    if (off == 0 || off >= rp.text.size()) continue;
    if (off >= kImEndNl.size() &&
        std::string_view(rp.text.data() + off - kImEndNl.size(), kImEndNl.size()) == kImEndNl) {
      continue;  // already handled cleanly by ordinal scan
    }
    size_t count = 0;
    size_t cursor = 0;
    size_t pi = 0;
    size_t vi = 0;
    size_t oi = 0;
    while (pi < rp.pictures.size() || vi < rp.videos.size()) {
      bool take_video = false;
      if (use_order) {
        take_video = (rp.media_order[oi++] != 0u);
      } else if (pi >= rp.pictures.size()) {
        take_video = true;
      } else if (vi < rp.videos.size() && rp.videos[vi].offset < rp.pictures[pi].offset) {
        take_video = true;
      }
      const size_t slot_off = take_video ? rp.videos[vi].offset : rp.pictures[pi].offset;
      if (slot_off >= off) break;
      if (slot_off > cursor) {
        count += encode_range(tokenizer, rp, cursor, slot_off).size();
        cursor = slot_off;
      }
      if (take_video) {
        if (vi < video_slot_tokens.size()) count += video_slot_tokens[vi];
        ++vi;
      } else {
        count += pictures[rp.pictures[pi].picture].info.tokens() + 2u;  // start and end marks
        ++pi;
      }
    }
    if (off > cursor) {
      count += encode_range(tokenizer, rp, cursor, off).size();
    }
    // Spliced answers can shift the count a little: never point into a picture or video patch.
    const bool inside = std::any_of(spans.begin(), spans.end(), [count](const vision::VisionSpan& s) {
      return count > s.tok_begin && count < static_cast<size_t>(s.tok_begin) + s.tok_len;
    });
    if (count != 0 && !inside) out.push_back(static_cast<uint32_t>(count));
  }
  return out;
}

}  // namespace

void HttpServer::handle_admin_index_workspace(int client_fd, const std::string& body) {
  auto parsed = JsonValue::parse(body.empty() ? std::string_view("{}") : std::string_view(body));
  if (!parsed.ok() || !parsed.value().is_object()) {
    send_error_json(client_fd, 400, "Bad Request", "Body must be a JSON object",
                    "invalid_request_error", "invalid_json", {}, /*allow_cors=*/false);
    return;
  }
  const JsonValue& root = parsed.value();
  std::string rel_path = ".";
  if (const auto* pv = root.find("path"); pv && !pv->is_null()) {
    if (!pv->is_string() || pv->as_string().empty()) {
      send_error_json(client_fd, 400, "Bad Request", "`path` must be a non-empty string",
                      "invalid_request_error", "invalid_request", {}, /*allow_cors=*/false);
      return;
    }
    rel_path = pv->as_string();
  }
  if (rel_path.find("..") != std::string::npos) {
    send_error_json(client_fd, 400, "Bad Request", "Unsafe path or traversal is forbidden",
                    "invalid_request_error", "invalid_request", {}, /*allow_cors=*/false);
    return;
  }
  size_t max_files = 64u;
  if (const auto* mf = root.find("max_files"); mf && !mf->is_null()) {
    if (!mf->is_int() || mf->as_int() < 1 || mf->as_int() > 256) {
      send_error_json(client_fd, 400, "Bad Request", "`max_files` must be in [1, 256]",
                      "invalid_request_error", "invalid_request", {}, /*allow_cors=*/false);
      return;
    }
    max_files = static_cast<size_t>(mf->as_int());
  }

  std::error_code ec;
  const char* env_ws_root = std::getenv("ARCJET_WORKSPACE_ROOT");
  const std::filesystem::path raw_root =
      (env_ws_root != nullptr && env_ws_root[0] != '\0')
          ? std::filesystem::path(env_ws_root)
          : std::filesystem::current_path(ec);
  if (ec || is_forbidden_workspace_path(raw_root)) {
    send_error_json(client_fd, 403, "Forbidden", "Workspace root is invalid or forbidden",
                    "permission_error", "forbidden_workspace_root", {}, /*allow_cors=*/false);
    return;
  }
  const std::filesystem::path canon_root = std::filesystem::canonical(raw_root, ec);
  if (ec || !std::filesystem::is_directory(canon_root, ec) ||
      is_forbidden_workspace_path(canon_root)) {
    send_error_json(client_fd, 403, "Forbidden", "Workspace root could not be resolved safely",
                    "permission_error", "forbidden_workspace_root", {}, /*allow_cors=*/false);
    return;
  }

  std::filesystem::path dir_path(rel_path);
  if (!dir_path.is_absolute()) {
    dir_path = canon_root / dir_path;
  }
  const std::filesystem::path raw_lstat_check(rel_path.front() == '/' ? rel_path : dir_path.string());
  if (std::filesystem::is_symlink(raw_lstat_check, ec) || is_forbidden_workspace_path(dir_path)) {
    send_error_json(client_fd, 403, "Forbidden", "Symlinks and forbidden roots are rejected",
                    "permission_error", "forbidden_path", {}, /*allow_cors=*/false);
    return;
  }
  if (!std::filesystem::exists(dir_path, ec) || !std::filesystem::is_directory(dir_path, ec)) {
    send_error_json(client_fd, 400, "Bad Request", "Directory does not exist: " + rel_path,
                    "invalid_request_error", "invalid_request", {}, /*allow_cors=*/false);
    return;
  }
  const std::filesystem::path canon_dir = std::filesystem::canonical(dir_path, ec);
  if (ec || !std::filesystem::is_directory(canon_dir, ec) ||
      is_forbidden_workspace_path(canon_dir) || !is_path_within(canon_dir, canon_root)) {
    send_error_json(client_fd, 403, "Forbidden",
                    "Resolved path escapes allowlisted workspace root or hits forbidden path",
                    "permission_error", "forbidden_path", {}, /*allow_cors=*/false);
    return;
  }

  constexpr size_t kMaxVisitedFiles = 2000u;
  constexpr uint64_t kMaxTotalReadBytes = 16ULL * 1024ULL * 1024ULL;
  size_t visited_files = 0u;
  uint64_t total_read_bytes = 0u;
  uint64_t indexed_files = 0u;
  uint64_t indexed_tokens = 0u;
  std::vector<std::string> documents;

  for (auto it = std::filesystem::recursive_directory_iterator(
           canon_dir, std::filesystem::directory_options::skip_permission_denied, ec);
       !ec && it != std::filesystem::recursive_directory_iterator(); it.increment(ec)) {
    if (documents.size() >= max_files || visited_files >= kMaxVisitedFiles ||
        total_read_bytes >= kMaxTotalReadBytes) {
      break;
    }
    ++visited_files;
    const auto& entry = *it;
    if (entry.is_symlink(ec)) {
      if (entry.is_directory(ec)) it.disable_recursion_pending();
      continue;
    }
    const std::string fname = entry.path().filename().string();
    if (entry.is_directory(ec)) {
      if (fname == ".git" || fname.rfind("build", 0) == 0 || fname == "node_modules") {
        it.disable_recursion_pending();
      }
      continue;
    }
    if (!entry.is_regular_file(ec)) continue;
    const std::filesystem::path canon_file = std::filesystem::canonical(entry.path(), ec);
    if (ec || is_forbidden_workspace_path(canon_file) || !is_path_within(canon_file, canon_dir)) {
      continue;
    }
    const uint64_t fsize = entry.file_size(ec);
    if (ec || fsize == 0u || fsize > 262144u) continue;
    if (total_read_bytes + fsize > kMaxTotalReadBytes) continue;
    const std::string ext = entry.path().extension().string();
    if (fname == ".env" || fname.rfind(".env.", 0) == 0 || fname == "id_rsa" ||
        fname == "id_ed25519" || ext == ".o" || ext == ".a" || ext == ".bin" || ext == ".gguf" ||
        ext == ".arcjet" || ext == ".so" || ext == ".dylib" || ext == ".pem" || ext == ".key" ||
        ext == ".crt") {
      continue;
    }
    std::ifstream ifs(canon_file, std::ios::binary);
    if (!ifs.is_open()) continue;
    std::string content(static_cast<size_t>(fsize), '\0');
    if (!ifs.read(content.data(), static_cast<std::streamsize>(fsize))) continue;
    total_read_bytes += fsize;
    documents.push_back(std::move(content));
  }

  if (engine_ && !documents.empty()) {
    const auto encode_fn = [this](std::string_view sv, std::vector<uint32_t>* out) -> bool {
      if (out == nullptr || sv.empty()) return false;
      *out = tokenizer_.encode_uncached(sv, /*parse_special=*/false);
      return !out->empty();
    };
    std::lock_guard<EngineScheduler> engine_lk(sched_);
    for (const auto& doc : documents) {
      const uint64_t n = engine_->ingest_workspace_document_with_shadows(doc, encode_fn);
      if (n > 0ULL) {
        indexed_tokens += n;
        ++indexed_files;
      }
    }
    if (indexed_files > 0u && !config_.kv_cache_dir.empty()) {
      (void)engine_->save_suffix_corpus(config_.kv_cache_dir + "/suffix_corpus.bin");
    }
  }

  JsonValue::Object resp;
  resp.emplace_back("ok", JsonValue(true));
  resp.emplace_back("indexed_files", JsonValue(indexed_files));
  resp.emplace_back("indexed_tokens", JsonValue(indexed_tokens));
  send_json_response(client_fd, 200, "OK", JsonValue(std::move(resp)).dump(), {},
                     /*allow_cors=*/false);
}

void HttpServer::record_assistant_turn_tokens(std::string_view thinking,
                                              std::string_view text,
                                              const std::vector<ParsedToolCall>& calls,
                                              const std::vector<uint32_t>& generated_ids,
                                              bool started_with_think_open,
                                              bool started_with_think_closed) {
  if (generated_ids.empty()) return;
  // v2.0 T07: `<|im_start|>` in here was shown to the client as text (inside thinking), so the next
  // prompt must tokenise it as text too, with or without this cache.
  if (std::find(generated_ids.begin(), generated_ids.end(), Qwen4Config::im_start_token_id) !=
      generated_ids.end()) {
    return;
  }
  AssistantTurnCacheEntry entry;
  entry.reasoning.assign(thinking);
  entry.key = build_assistant_turn_key_parsed(thinking, text, calls);
  if (!calls.empty() && trim_ws(text).empty() && !text.empty()) {
    entry.ws_alt_key = build_assistant_turn_key_parsed(thinking, "", calls);
  }
  if (official_prompt_enabled()) {
    std::string trimmed = build_assistant_turn_key_parsed(trim_like_official_prompt(thinking),
                                                          trim_like_official_prompt(text), calls);
    if (trimmed != entry.key) entry.trimmed_key = std::move(trimmed);
  }
  if (!calls.empty()) entry.tool_use_id = calls[0].id;

  const uint32_t think_open_id =
      guard_vocab_ ? guard_vocab_->tags().think_open : UINT32_MAX;
  const uint32_t think_close_id =
      guard_vocab_ ? guard_vocab_->tags().think_close : UINT32_MAX;

  if ((started_with_think_open || started_with_think_closed) && think_open_id != UINT32_MAX) {
    entry.body_tokens.push_back(think_open_id);
  }
  if (started_with_think_closed && think_close_id != UINT32_MAX) {
    entry.body_tokens.push_back(think_close_id);
  }
  for (size_t i = 0; i < generated_ids.size(); ++i) {
    const uint32_t t = generated_ids[i];
    if (i + 1u == generated_ids.size() &&
        (t == Qwen4Config::im_end_token_id || t == Qwen4Config::eos_token_id)) {
      break;
    }
    entry.body_tokens.push_back(t);
  }
  if (entry.body_tokens.empty()) return;

  std::lock_guard<std::mutex> lk(asst_cache_mu_);
  asst_cache_lru_.push_front(std::move(entry));
  while (asst_cache_lru_.size() > kMaxAssistantCacheEntries) {
    asst_cache_lru_.pop_back();
  }
}

std::vector<uint32_t> HttpServer::encode_prompt_with_caches(const RenderedPrompt& rp,
                                                            bool store_handoff,
                                                            bool lookup_handoff) {
  const auto now = std::chrono::steady_clock::now();
  if (lookup_handoff) {
    std::lock_guard<std::mutex> lk(handoff_mu_);
    for (auto it = handoff_lru_.begin(); it != handoff_lru_.end(); ++it) {
      if (now - it->created_at <= std::chrono::seconds(60) &&
          it->rendered_text == rp.text &&
          it->literal_spans == rp.literal_spans) {
        handoff_cache_hits_.fetch_add(1, std::memory_order_relaxed);
        std::vector<uint32_t> cached = it->tokens;
        handoff_lru_.splice(handoff_lru_.begin(), handoff_lru_, it);
        return cached;
      }
    }
  }

  std::vector<uint32_t> final_tokens;
  bool any_splice = false;
  if (!rp.assistant_spans.empty()) {
    std::vector<std::vector<uint32_t>> matched_bodies(rp.assistant_spans.size());
    std::vector<bool> has_match(rp.assistant_spans.size(), false);
    {
      std::lock_guard<std::mutex> lk(asst_cache_mu_);
      if (!asst_cache_lru_.empty()) {
        for (size_t s = 0; s < rp.assistant_spans.size(); ++s) {
          const auto& sp = rp.assistant_spans[s];
          const std::string key =
              build_assistant_turn_key(sp.reasoning, sp.content, sp.tool_calls);
          const std::string first_tid = sp.tool_calls.empty() ? std::string() : sp.tool_calls[0].id;
          // T08: the official prompt trims old answers, so an answer that differs only in outer blanks is
          // the same turn (some clients trim). An exact match wins.
          const std::string_view trimmed_reasoning = trim_like_official_prompt(sp.reasoning);
          const std::string trimmed =
              official_prompt_enabled()
                  ? build_assistant_turn_key(trimmed_reasoning, trim_like_official_prompt(sp.content),
                                             sp.tool_calls)
                  : std::string();
          auto hit = asst_cache_lru_.end();
          for (auto it = asst_cache_lru_.begin(); it != asst_cache_lru_.end(); ++it) {
            const auto& ce = *it;
            const bool id_ok =
                first_tid.empty() || ce.tool_use_id.empty() || ce.tool_use_id == first_tid;
            if (!id_ok) continue;
            if (ce.reasoning == sp.reasoning &&
                (ce.key == key || (!ce.ws_alt_key.empty() && ce.ws_alt_key == key))) {
              hit = it;
              break;
            }
            if (hit == asst_cache_lru_.end() && !trimmed.empty() &&
                (ce.trimmed_key.empty() ? ce.key : ce.trimmed_key) == trimmed &&
                trim_like_official_prompt(ce.reasoning) == trimmed_reasoning) {
              hit = it;
            }
          }
          if (hit != asst_cache_lru_.end()) {
            matched_bodies[s] = hit->body_tokens;
            has_match[s] = true;
            any_splice = true;
            asst_cache_lru_.splice(asst_cache_lru_.begin(), asst_cache_lru_, hit);  // keep what is in use
          }
        }
      }
    }
    if (any_splice) {
      auto encode_slice = [&](size_t b, size_t e) {
        if (e <= b) return;
        auto part = encode_range(tokenizer_, rp, b, e);
        final_tokens.insert(final_tokens.end(), part.begin(), part.end());
      };

      size_t cursor = 0;
      for (size_t s = 0; s < rp.assistant_spans.size(); ++s) {
        if (!has_match[s]) continue;
        const auto& sp = rp.assistant_spans[s];
        encode_slice(cursor, sp.content_start);
        final_tokens.insert(final_tokens.end(),
                            matched_bodies[s].begin(), matched_bodies[s].end());
        cursor = sp.content_end;
      }
      encode_slice(cursor, rp.text.size());
    }
  }

  if (!any_splice) {
    final_tokens = tokenizer_.encode_prompt(rp.text, rp.literal_spans);
  }

  if (store_handoff) {
    std::lock_guard<std::mutex> lk(handoff_mu_);
    HandoffCacheEntry e;
    e.rendered_text = rp.text;
    e.literal_spans = rp.literal_spans;
    e.tokens = final_tokens;
    e.created_at = now;
    handoff_lru_.push_front(std::move(e));
    while (handoff_lru_.size() > kMaxHandoffEntries) {
      handoff_lru_.pop_back();
    }
  }
  return final_tokens;
}

// ---- V07 + 11e: pictures & videos ----

size_t HttpServer::video_max_bytes() const noexcept {
  const uint64_t cfg_max = config_.vision.video.max_bytes;
  return static_cast<size_t>(cfg_max > 0u ? cfg_max : kDefaultMaxVideoBytes);
}

std::vector<size_t> HttpServer::video_slot_token_counts(
    const RenderedPrompt& rp, const std::vector<VideoEncodeState>& video_states) const {
  std::vector<size_t> counts;
  if (rp.videos.empty()) return counts;
  counts.reserve(rp.videos.size());
  for (const VideoSlot& vs : rp.videos) {
    const vision::PreparedVideo& info = video_states[vs.video].info;
    const size_t patch_toks = info.patch_tokens();
    size_t total = 0u;
    for (double ts : info.timestamps) {
      total += tokenizer_.encode(vision::format_timestamp(ts), /*parse_special=*/false).size();
      total += 2u + patch_toks;
    }
    counts.push_back(total);
  }
  return counts;
}

size_t HttpServer::max_media_body_bytes() const noexcept {
  if (!video_enabled()) return kMaxPictureBodyBytes;
  constexpr uint64_t kMiB = 1024ull * 1024u;
  const uint64_t raw = static_cast<uint64_t>(video_max_bytes()) *
                       std::max<uint64_t>(1u, config_.vision.video.max_per_request);
  const uint64_t b64 = (raw * 4u + 2u) / 3u;
  const uint64_t derived = ((b64 + kMaxBodyBytes + kMiB - 1u) / kMiB) * kMiB;
  return static_cast<size_t>(
      std::clamp<uint64_t>(derived, kMaxPictureBodyBytes, kMaxMediaBodyBytes));
}

Result<void> HttpServer::LargeBody::admit(const std::string& method, const std::string& target,
                                          size_t bytes) {
  // Also when pictures/video are off: those of an old chat become notes, however large they are.
  const bool chat = method == "POST" &&
                    (target == "/v1/chat/completions" || target == "/v1/messages" ||
                     target == "/v1/messages/count_tokens");
  if (!chat) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "Request body exceeds 16 MiB limit");
  }
  const size_t media_cap = srv_->max_media_body_bytes();
  if (bytes > media_cap) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "Request body exceeds " + std::to_string(media_cap >> 20u) +
                                 " MiB limit");
  }
  const auto give_up = std::chrono::steady_clock::now() +
                       std::chrono::milliseconds(srv_->config_.large_body_wait_ms);
  bool gone = false;
  const auto keep_waiting = [&] {
    gone = srv_->stop_requested_.load() || client_disconnected(fd_);
    return !gone && std::chrono::steady_clock::now() < give_up;
  };
  held_ = srv_->large_body_gate_.enter(keep_waiting);
  // With the place taken, wait until this body's media (three bytes for four of base64) fit too.
  while (held_ && srv_->held_picture_bytes_.load() + bytes / 4u * 3u > srv_->config_.max_held_picture_bytes) {
    if (!keep_waiting()) {
      release();
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  if (held_) return Result<void>::Ok();
  if (gone) return Result<void>::Err(ErrorCode::IO_ERROR, "client gone");
  return Result<void>::Err(ErrorCode::UNAVAILABLE,
                           "too many pictures are being read or waiting; try again");
}

void HttpServer::LargeBody::release() noexcept {
  if (!held_) return;
  held_ = false;
  srv_->large_body_gate_.leave();
}

void HttpServer::HeldPictures::set(uint64_t bytes) noexcept {
  srv_.held_picture_bytes_ += bytes - bytes_;  // wraps around correctly when it gets less
  bytes_ = bytes;
}

void HttpServer::HeldPictures::count(const std::vector<RequestPicture>& pictures,
                                     const std::vector<RequestVideo>& videos) noexcept {
  uint64_t bytes = 0;
  for (const RequestPicture& p : pictures) bytes += p.bytes.size();
  for (const RequestVideo& v : videos) bytes += v.raw_bytes();
  set(bytes);
}

void HttpServer::send_body_refusal(int client_fd, const std::string& target, int status,
                                   const std::string& message) {
  const char* reason = status == 503 ? "Service Unavailable" : "Bad Request";
  if (target.rfind("/v1/messages", 0) == 0) {
    send_anthropic_error_json(client_fd, status, reason,
                              status == 503 ? "overloaded_error" : "invalid_request_error", message);
  } else if (status == 503) {
    send_error_json(client_fd, status, reason, message, "server_error", "overloaded");
  } else {
    send_error_json(client_fd, status, reason, message, "invalid_request_error", "invalid_request");
  }
}

void HttpServer::refresh_picture_refusal() {
  if (!pictures_enabled()) return;
  const std::string why = engine_->picture_refusal();
  if (engine_refuses_pictures_.exchange(!why.empty()) == why.empty()) {
    std::fprintf(stderr, "[vision] the loaded model %s pictures%s%s\n", why.empty() ? "takes" : "cannot take",
                 why.empty() ? "" : ": ", why.c_str());
  }
}

bool HttpServer::settle_media(int client_fd, ErrorStyle style, PictureSink& pics, VideoSink& vids,
                              std::vector<VideoEncodeState>* video_states,
                              std::vector<ChatMessage>& messages) {
  const auto alive = [&] { return !stop_requested_.load() && !client_disconnected(client_fd); };

  // 1. Settle pictures (exact V07 policy: newest 20 usable, checked <= 60, dropped in blocks of 10).
  std::vector<RequestPicture*> read_pics;
  for (RequestPicture& p : pics.pictures) {
    if (p.note.empty()) read_pics.push_back(&p);
  }
  if (pictures_enabled() && engine_refuses_pictures_.load()) {
    for (RequestPicture* p : read_pics) {
      p->leave_out("the model cannot take pictures with this server's settings");
    }
    read_pics.clear();
  }
  size_t sent = read_pics.size();
  for (size_t m = messages.size(); m-- > 0;) {
    if (messages[m].role == "assistant") {
      if (m + 1u == messages.size()) continue;
      break;
    }
    for (const PictureSlot& s : messages[m].pictures) {
      const auto at = std::lower_bound(read_pics.begin(), read_pics.end(), &pics.pictures[s.picture]);
      sent = std::min(sent, static_cast<size_t>(at - read_pics.begin()));
    }
  }
  const auto cut = [&](size_t needed) {
    const size_t block = (needed + kPictureBlock - 1u) / kPictureBlock * kPictureBlock;
    return std::min(block, std::max(needed, sent));
  };
  size_t first = read_pics.size() > kMaxCheckedPictures ? cut(read_pics.size() - kMaxCheckedPictures) : 0u;
  size_t usable_pics = 0;
  for (size_t i = read_pics.size(); i-- > first;) {
    RequestPicture& p = *read_pics[i];
    if (!alive()) return false;
    vision::VisionStatus st =
        vision_->prepare(p.bytes, vision_->max_pixels(p.low_detail), alive, &p.info);
    if (st.ok()) {
      if (++usable_pics > kMaxPicturesPerRequest) first = cut(i + 1u);
      continue;
    }
    if (st.code == vision::VisionStatus::Code::BadPicture) {
      p.leave_out(st.message);
      continue;
    }
    st.message = p.where + ": " + st.message;
    send_picture_error(client_fd, style, st, /*stream_committed=*/false);
    return false;
  }
  for (size_t i = 0; i < first; ++i) {
    read_pics[i]->leave_out("only the newest pictures of a chat are kept");
  }

  // 2. Settle videos (11e: newest up to ARCJET_VIDEO_MAX_PER_REQUEST usable, older -> notes).
  std::vector<VideoEncodeState> raw_vid_states(vids.videos.size());
  std::vector<size_t> read_vid_indices;
  for (size_t i = 0; i < vids.videos.size(); ++i) {
    if (vids.videos[i].note.empty()) read_vid_indices.push_back(i);
  }
  if (video_enabled() && engine_refuses_pictures_.load()) {
    for (size_t idx : read_vid_indices) {
      vids.videos[idx].leave_out("the model cannot take videos with this server's settings");
    }
    read_vid_indices.clear();
  }
  const size_t max_vids =
      video_enabled() ? std::max<size_t>(1u, vision_->video_config().max_per_request) : 0u;
  size_t usable_vids = 0;
  for (size_t i = read_vid_indices.size(); i-- > 0;) {
    const size_t idx = read_vid_indices[i];
    RequestVideo& v = vids.videos[idx];
    if (!alive()) return false;
    if (usable_vids >= max_vids) {
      v.leave_out("only the newest videos of a chat are kept");
      continue;
    }
    vision::VisionStatus st;
    if (v.kind == RequestVideo::Kind::ContainerBytes) {
      st = vision_->prepare_video(v.bytes, v.low_detail, v.requested_fps, alive,
                                  &raw_vid_states[idx].info);
    } else {
      st = vision_->prepare_video_frames(v.frames, v.low_detail, v.requested_fps, alive,
                                         &raw_vid_states[idx].info);
    }
    if (st.ok()) {
      ++usable_vids;
      continue;
    }
    if (st.code == vision::VisionStatus::Code::BadPicture) {
      v.leave_out(st.message);
      continue;
    }
    st.message = v.where + ": " + st.message;
    send_picture_error(client_fd, style, st, /*stream_committed=*/false);
    return false;
  }

  // 3. Atomic unified note splice & cross-shift across ALL four offset lists (m.pictures, m.videos,
  // m.content_cache_control_offsets, m.content_part_offsets) plus m.media_order!
  std::vector<size_t> pic_new_index(pics.pictures.size(), 0u);
  size_t kept_pics = 0;
  for (size_t i = 0; i < pics.pictures.size(); ++i) {
    if (pics.pictures[i].note.empty()) pic_new_index[i] = kept_pics++;
  }
  std::vector<size_t> vid_new_index(vids.videos.size(), 0u);
  size_t kept_vids = 0;
  for (size_t i = 0; i < vids.videos.size(); ++i) {
    if (vids.videos[i].note.empty()) vid_new_index[i] = kept_vids++;
  }

  for (ChatMessage& m : messages) {
    if (m.pictures.empty() && m.videos.empty()) continue;
    const bool use_order = m.media_order.size() == m.pictures.size() + m.videos.size();
    std::string text;
    std::vector<PictureSlot> new_pics;
    std::vector<VideoSlot> new_vids;
    std::vector<uint8_t> new_order;
    std::vector<size_t> shifted_parts;
    auto push_part_edge = [&](size_t off) {
      if (off > 0u && (shifted_parts.empty() || shifted_parts.back() < off)) {
        shifted_parts.push_back(off);
      }
    };
    const auto& old_parts = m.content_part_offsets;
    auto& marks = m.content_cache_control_offsets;
    size_t mark = 0;
    size_t part_idx = 0;
    size_t added = 0;
    size_t cursor = 0;
    size_t pi = 0;
    size_t vi = 0;
    size_t oi = 0;

    while (pi < m.pictures.size() || vi < m.videos.size()) {
      bool take_video = false;
      if (use_order) {
        take_video = (m.media_order[oi++] != 0u);
      } else if (pi >= m.pictures.size()) {
        take_video = true;
      } else if (vi < m.videos.size() && m.videos[vi].offset < m.pictures[pi].offset) {
        take_video = true;
      }
      const size_t raw_off = take_video ? m.videos[vi].offset : m.pictures[pi].offset;
      const size_t off = std::min(raw_off, m.content.size());
      if (off > cursor) {
        text.append(m.content, cursor, off - cursor);
        cursor = off;
      }
      for (; part_idx < old_parts.size() && old_parts[part_idx] <= off; ++part_idx) {
        push_part_edge(old_parts[part_idx] + added);
      }
      if (!take_video) {
        const PictureSlot s = m.pictures[pi++];
        if (s.picture >= pics.pictures.size()) continue;
        const std::string& note = pics.pictures[s.picture].note;
        if (note.empty()) {
          new_pics.push_back({text.size(), pic_new_index[s.picture]});
          new_order.push_back(0u);
          continue;
        }
        push_part_edge(text.size());
        text += note;
        // A cache_control mark at the same byte offset ends the text before the note.
        for (; mark < marks.size() && marks[mark] <= off; ++mark) marks[mark] += added;
        added += note.size();
        push_part_edge(text.size());
      } else {
        const VideoSlot s = m.videos[vi++];
        if (s.video >= vids.videos.size()) continue;
        const std::string& note = vids.videos[s.video].note;
        if (note.empty()) {
          new_vids.push_back({text.size(), vid_new_index[s.video]});
          new_order.push_back(1u);
          continue;
        }
        push_part_edge(text.size());
        text += note;
        for (; mark < marks.size() && marks[mark] <= off; ++mark) marks[mark] += added;
        added += note.size();
        push_part_edge(text.size());
      }
    }
    for (; mark < marks.size(); ++mark) marks[mark] += added;
    for (; part_idx < old_parts.size(); ++part_idx) push_part_edge(old_parts[part_idx] + added);
    text.append(m.content, cursor);
    while (!shifted_parts.empty() && shifted_parts.back() >= text.size()) shifted_parts.pop_back();
    m.content = std::move(text);
    m.pictures = std::move(new_pics);
    m.videos = std::move(new_vids);
    m.media_order = std::move(new_order);
    m.content_part_offsets = std::move(shifted_parts);
  }

  // 4. Compact video states in lockstep, then emit standard summary logs & compact sinks.
  if (video_states != nullptr) {
    video_states->clear();
    video_states->reserve(kept_vids);
    for (size_t i = 0; i < vids.videos.size(); ++i) {
      if (vids.videos[i].note.empty()) video_states->push_back(std::move(raw_vid_states[i]));
    }
  }
  if (!pics.pictures.empty()) {
    std::vector<ChatMessage> no_msgs;
    pics.write_notes(no_msgs);
  }
  if (!vids.videos.empty()) {
    vids.write_notes({});
  }
  return true;
}

Result<std::vector<uint32_t>> HttpServer::encode_media_prompt(
    const RenderedPrompt& rp, const std::vector<RequestPicture>& pictures,
    const std::vector<VideoEncodeState>& video_states, std::vector<vision::VisionSpan>* spans) {
  // The template's own text and the client's text stay told apart by the literal spans of each piece,
  // so a typed `<|image_pad|>` or `<|video_pad|>` is text. Placeholders only ever come from the
  // structured picture/video parts.
  std::vector<vision::MessagePart> parts;
  std::vector<RenderedPrompt> pieces;
  size_t cursor = 0;
  const auto add_text = [&](size_t end) {
    if (end <= cursor) return;
    RenderedPrompt piece;
    piece.text = rp.text.substr(cursor, end - cursor);
    for (const auto& r : rp.literal_spans) {
      if (r.second <= cursor || r.first >= end) continue;
      piece.literal_spans.emplace_back(std::max(r.first, cursor) - cursor,
                                       std::min(r.second, end) - cursor);
    }
    for (RenderedPrompt::AssistantSpan a : rp.assistant_spans) {  // never contains media
      if (a.content_start < cursor || a.content_end > end) continue;
      a.content_start -= cursor;
      a.content_end -= cursor;
      piece.assistant_spans.push_back(std::move(a));
    }
    vision::MessagePart part;
    part.kind = vision::MessagePart::Kind::ScaffoldText;
    part.text = piece.text;
    parts.push_back(std::move(part));
    pieces.push_back(std::move(piece));
    cursor = end;
  };

  const bool use_order = rp.media_order.size() == rp.pictures.size() + rp.videos.size();
  size_t pi = 0;
  size_t vi = 0;
  size_t oi = 0;
  while (pi < rp.pictures.size() || vi < rp.videos.size()) {
    bool take_video = false;
    if (use_order) {
      take_video = (rp.media_order[oi++] != 0u);
    } else if (pi >= rp.pictures.size()) {
      take_video = true;
    } else if (vi < rp.videos.size() && rp.videos[vi].offset < rp.pictures[pi].offset) {
      take_video = true;
    }
    if (!take_video) {
      const PictureSlot& slot = rp.pictures[pi++];
      add_text(slot.offset);
      const vision::PreparedPicture& info = pictures[slot.picture].info;
      vision::MessagePart part;
      part.kind = vision::MessagePart::Kind::Image;
      part.grid = info.grid;
      part.digest = info.digest();
      parts.push_back(std::move(part));
    } else {
      const VideoSlot& slot = rp.videos[vi++];
      add_text(slot.offset);
      const vision::PreparedVideo& info = video_states[slot.video].info;
      vision::MessagePart part;
      part.kind = vision::MessagePart::Kind::Video;
      part.grid = info.grid;
      part.timestamps = info.timestamps;
      part.patch_digests = info.patch_digests;
      parts.push_back(std::move(part));
    }
  }
  add_text(rp.text.size());

  size_t next = 0;
  auto expanded = vision::expand_message(parts, [&](std::string_view text, bool allow_special) {
    if (!allow_special) {
      // DataText (video temporal-patch timestamps like `<0.5 seconds>`): tokenize directly with
      // parse_special=false without touching `pieces`.
      return Result<std::vector<uint32_t>>::Ok(tokenizer_.encode(text, /*parse_special=*/false));
    }
    if (next >= pieces.size()) {
      return Result<std::vector<uint32_t>>::Err(ErrorCode::INTERNAL_ERROR,
                                                "media prompt text piece count mismatch");
    }
    const RenderedPrompt& piece = pieces[next++];
    std::vector<uint32_t> t =
        encode_prompt_with_caches(piece, /*store_handoff=*/false, /*lookup_handoff=*/false);
    // A remembered answer holds the tokens the model produced; should it ever have produced a media
    // mark, that answer is read as text instead.
    if (std::any_of(t.begin(), t.end(), vision::is_vision_control_id)) {
      t = tokenizer_.encode_prompt(piece.text, piece.literal_spans);
    }
    return Result<std::vector<uint32_t>>::Ok(std::move(t));
  });
  if (!expanded.ok()) {
    return Result<std::vector<uint32_t>>::Err(expanded.error(), expanded.message());
  }
  if (next != pieces.size()) {
    return Result<std::vector<uint32_t>>::Err(ErrorCode::INTERNAL_ERROR,
                                              "media prompt text piece count mismatch");
  }
  *spans = std::move(expanded.value().spans);
  return Result<std::vector<uint32_t>>::Ok(std::move(expanded.value().tokens));
}

vision::VisionStatus HttpServer::check_media_memory(std::vector<RequestPicture>& pictures,
                                                    std::vector<RequestVideo>& videos,
                                                    std::vector<VideoEncodeState>& video_states) {
  std::vector<vision::PreparedPicture> missing_pics;
  for (RequestPicture& p : pictures) {
    p.rows = vision_->remembered(p.info, &p.rows_key);
    if (p.rows) {
      std::vector<uint8_t>().swap(p.bytes);  // not needed: the rows are here
    } else {
      missing_pics.push_back(p.info);
    }
  }
  std::vector<vision::PreparedVideo> missing_vids;
  for (size_t i = 0; i < videos.size(); ++i) {
    VideoEncodeState& vs = video_states[i];
    if (vision_->remembered_video(vs.info, &vs.patch_rows, &vs.patch_keys)) {
      std::vector<uint8_t>().swap(videos[i].bytes);
      std::vector<std::vector<uint8_t>>().swap(videos[i].frames);
    } else {
      missing_vids.push_back(vs.info);
    }
  }
  if (missing_pics.empty() && missing_vids.empty()) return {};
  if (missing_vids.empty()) return vision_->check_memory(missing_pics);
  return vision_->check_video_memory(missing_pics, missing_vids);
}

bool HttpServer::PicturePlace::enter(const std::vector<RequestPicture>& pictures,
                                     const std::vector<VideoEncodeState>& video_states) {
  const bool encodes_pics = std::any_of(pictures.begin(), pictures.end(),
                                        [](const RequestPicture& p) { return !p.rows; });
  const bool encodes_vids = std::any_of(
      video_states.begin(), video_states.end(),
      [](const VideoEncodeState& vs) { return vs.patch_rows.size() != vs.info.grid.grid_t; });
  if (!encodes_pics && !encodes_vids) return true;
  const uint32_t active = std::min(std::max(1u, srv_.config_.max_active_requests),
                                   srv_.engine_max_seqs_.load(std::memory_order_acquire));
  held_ = srv_.vision_->enter_place(
      [this] { return !srv_.stop_requested_.load() && !client_disconnected(fd_); },
      std::clamp(active - 1u, 1u, kMaxPicturePlaces));
  return held_;
}

void HttpServer::PicturePlace::leave() noexcept {
  if (std::exchange(held_, false)) srv_.vision_->leave_place();
}

vision::VisionStatus HttpServer::encode_media(EngineSeq& seq, const RenderedPrompt& rp,
                                              std::vector<RequestPicture>& pictures,
                                              std::vector<RequestVideo>& videos,
                                              std::vector<VideoEncodeState>& video_states,
                                              vision::VisionInput* input) {
  using Code = vision::VisionStatus::Code;
  vision::EncodeTurns turns;
  turns.alive = [&seq] { return seq.client_alive(); };
  turns.begin = [&seq] { return seq.take_vision(); };
  turns.yield = [&seq] { return seq.vision_gate(); };
  turns.end = [&seq] { seq.release_turn(); };

  if (!seq.take_vision()) return {Code::Cancelled, "client gone"};
  refresh_picture_refusal();
  seq.release_turn();
  // Another model was loaded while this request waited. Its next try gets the notes.
  if (engine_refuses_pictures_.load()) {
    return {Code::NoMemory, "the model was changed and cannot take pictures; try again"};
  }

  try {
    const bool use_order = rp.media_order.size() == rp.pictures.size() + rp.videos.size();
    size_t pi = 0;
    size_t vi = 0;
    size_t oi = 0;
    while (pi < rp.pictures.size() || vi < rp.videos.size()) {
      bool take_video = false;
      if (use_order) {
        take_video = (rp.media_order[oi++] != 0u);
      } else if (pi >= rp.pictures.size()) {
        take_video = true;
      } else if (vi < rp.videos.size() && rp.videos[vi].offset < rp.pictures[pi].offset) {
        take_video = true;
      }
      if (!take_video) {
        const PictureSlot& slot = rp.pictures[pi++];
        RequestPicture& p = pictures[slot.picture];
        if (!p.rows) {
          vision::VisionStatus st = vision_->rows(p.bytes, p.info, turns, &p.rows, &p.rows_key);
          if (!st.ok()) {
            if (st.code != Code::Cancelled) st.message = p.where + ": " + st.message;
            return st;
          }
        }
        std::vector<uint8_t>().swap(p.bytes);
        input->span_rows.push_back(p.rows);  // shared with the store, not copied
        input->span_keys.push_back(p.rows_key);
      } else {
        const VideoSlot& slot = rp.videos[vi++];
        RequestVideo& v = videos[slot.video];
        VideoEncodeState& vs = video_states[slot.video];
        if (vs.patch_rows.size() != vs.info.grid.grid_t ||
            vs.patch_keys.size() != vs.info.grid.grid_t) {
          vision::VisionStatus st;
          if (v.kind == RequestVideo::Kind::ContainerBytes) {
            st = vision_->encode_video(v.bytes, vs.info, turns, &vs.patch_rows, &vs.patch_keys);
          } else {
            st = vision_->encode_video_frames(v.frames, vs.info, turns, &vs.patch_rows,
                                              &vs.patch_keys);
          }
          if (!st.ok()) {
            if (st.code != Code::Cancelled) st.message = v.where + ": " + st.message;
            return st;
          }
        }
        std::vector<uint8_t>().swap(v.bytes);
        std::vector<std::vector<uint8_t>>().swap(v.frames);
        if (vs.patch_rows.size() != vs.info.grid.grid_t ||
            vs.patch_keys.size() != vs.info.grid.grid_t) {
          return {Code::Failed, v.where + ": video encoding returned mismatched temporal patches"};
        }
        for (uint32_t p = 0; p < vs.info.grid.grid_t; ++p) {
          input->span_rows.push_back(vs.patch_rows[p]);
          input->span_keys.push_back(vs.patch_keys[p]);
        }
      }
    }
    if (input->span_rows.size() != input->spans.size() ||
        input->span_keys.size() != input->spans.size() || !input->validate().ok()) {
      return {Code::Failed, "media encoding failed: span row count mismatch"};
    }
  } catch (const std::bad_alloc&) {
    return {Code::NoMemory, "not enough memory for the pictures; try again later"};
  }
  return {};
}

void HttpServer::send_picture_error(int client_fd, ErrorStyle style, const vision::VisionStatus& st,
                                    bool stream_committed) {
  using Code = vision::VisionStatus::Code;
  if (st.code == Code::Cancelled) return;  // nobody is listening
  const bool openai = style == ErrorStyle::OpenAi;
  if (stream_committed) {
    if (openai) {
      send_openai_stream_error(client_fd, st.message, "picture_failed");
    } else {
      send_anthropic_stream_error(client_fd, st.message);
    }
  } else if (st.code == Code::BadPicture) {
    if (openai) {
      send_error_json(client_fd, 400, "Bad Request", st.message, "invalid_request_error",
                      "invalid_request", "messages");
    } else {
      send_anthropic_error_json(client_fd, 400, "Bad Request", "invalid_request_error", st.message);
    }
  } else if (st.code == Code::NoMemory) {
    if (openai) {
      send_error_json(client_fd, 503, "Service Unavailable", st.message, "server_error",
                      "overloaded");
    } else {
      send_anthropic_error_json(client_fd, 503, "Service Unavailable", "overloaded_error",
                                st.message);
    }
  } else if (openai) {
    send_error_json(client_fd, 500, "Internal Server Error", st.message, "server_error",
                    "picture_failed");
  } else {
    send_anthropic_error_json(client_fd, 500, "Internal Server Error", "api_error", st.message);
  }
}

JsonValue HttpServer::vision_json() const {
  JsonValue::Object o;
  o.emplace_back("enabled", JsonValue(pictures_enabled()));
  if (!vision_problem_.empty()) o.emplace_back("problem", JsonValue(vision_problem_));
  o.emplace_back("video_enabled", JsonValue(video_enabled()));
  o.emplace_back("video_problem", JsonValue(video_problem_));
  if (vision_) {
    const auto s = vision_->stats();
    o.emplace_back("open", JsonValue(s.open));
    o.emplace_back("backend", JsonValue(s.backend));
    o.emplace_back("encodes", JsonValue(s.encodes));
    o.emplace_back("cache_hits", JsonValue(s.cache_hits));
    o.emplace_back("kept_mib", JsonValue(static_cast<double>(s.kept_bytes) / (1024.0 * 1024.0)));
    o.emplace_back("last_open_ms", JsonValue(s.last_open_ms));
    o.emplace_back("last_encode_ms", JsonValue(s.last_encode_ms));
    o.emplace_back("waits", JsonValue(s.waits));
    o.emplace_back("refused_for_memory", JsonValue(s.refusals));
    o.emplace_back("failures", JsonValue(s.failures));
    o.emplace_back("video_encodes", JsonValue(s.video_encodes));
    o.emplace_back("video_decode_failures", JsonValue(s.video_decode_failures));
    o.emplace_back("video_timeouts", JsonValue(s.video_timeouts));
  } else {
    o.emplace_back("video_encodes", JsonValue(uint64_t(0)));
    o.emplace_back("video_decode_failures", JsonValue(uint64_t(0)));
    o.emplace_back("video_timeouts", JsonValue(uint64_t(0)));
  }
  return JsonValue(std::move(o));
}

void HttpServer::RequestCompleteGuard::run_now() {
  if (ran_) return;
  ran_ = true;
  try {
    if (seq_ != nullptr) seq_->finish_turn();
    // Review fix: when the engine could not switch to this request, its current context is someone
    // else's (or nobody's): the end-of-request work (capture, slot trim) must not run on it.
    if (seq_ != nullptr && seq_->failed()) {
      srv_->note_activity();
      return;
    }
    srv_->engine_->on_request_complete();
    srv_->refresh_ssd_snapshot(srv_->engine_->stats());
  } catch (...) {
  }
  srv_->note_activity();
}

HttpServer::RequestCompleteGuard::~RequestCompleteGuard() { run_now(); }

// ---- Ticket 32b: a request's place in the scheduler ----

namespace {
constexpr std::chrono::milliseconds kSeqTick{100};

size_t common_prefix_tokens(const std::vector<uint32_t>& a,
                            const std::vector<uint32_t>& b) noexcept {
  const size_t lim = std::min(a.size(), b.size());
  size_t i = 0;
  while (i < lim && a[i] == b[i]) ++i;
  return i;
}
}  // namespace

std::string HttpServer::resolve_target_model_name(bool model_named,
                                                  const std::string& raw_model) const {
  if (model_named && !raw_model.empty()) {
    std::string base_name;
    parse_model_context_suffix(raw_model, &base_name, nullptr);
    if (const ModelEntry* e = models_->registry().find(base_name)) {
      return e->name;
    }
  }
  std::string active = models_->active_name();
  return active.empty() ? config_.model_id : active;
}

bool HttpServer::InflightPrefixGuard::enter(bool model_named, const std::string& raw_model) {
  if (srv_ == nullptr || tokens_ == nullptr ||
      tokens_->size() < HttpServer::kInflightPrefixMinTokens ||
      !parse_bool_env_strict("ARCJET_INFLIGHT_PREFIX_LOCK", true)) {
    return true;
  }

  model_key_ = srv_->resolve_target_model_name(model_named, raw_model);
  std::unique_lock<std::mutex> lk(srv_->inflight_prefix_mu_);
  ticket_ = srv_->next_inflight_ticket_++;
  srv_->inflight_prefixes_.push_back(
      InflightPrefixEntry{ticket_, model_key_, tokens_, /*active_prefill=*/false});
  bool counted_wait = false;

  for (;;) {
    size_t warm_lcp = 0;
    for (const auto& wp : srv_->warm_prefixes_) {
      if (wp.model == model_key_) {
        warm_lcp = std::max(warm_lcp, common_prefix_tokens(*tokens_, wp.tokens));
      }
    }

    bool must_wait = false;
    for (const auto& e : srv_->inflight_prefixes_) {
      if (e.ticket == ticket_ || !e.active_prefill || e.model != model_key_ ||
          e.tokens == nullptr) {
        continue;
      }
      const size_t lcp = common_prefix_tokens(*tokens_, *e.tokens);
      if (lcp >= HttpServer::kInflightPrefixMinTokens && lcp > warm_lcp + 256u) {
        must_wait = true;
        break;
      }
    }

    if (!must_wait) {
      for (auto& e : srv_->inflight_prefixes_) {
        if (e.ticket == ticket_) {
          e.active_prefill = true;
          break;
        }
      }
      return true;
    }

    if (!counted_wait) {
      counted_wait = true;
      srv_->inflight_prefix_waits_.fetch_add(1, std::memory_order_relaxed);
    }

    srv_->inflight_prefix_cv_.wait_for(lk, kSeqTick);
    lk.unlock();
    const bool alive = !srv_->stop_requested_.load() && !client_disconnected(fd_);
    lk.lock();
    if (!alive) {
      auto& vec = srv_->inflight_prefixes_;
      vec.erase(std::remove_if(vec.begin(), vec.end(),
                               [t = ticket_](const InflightPrefixEntry& x) {
                                 return x.ticket == t;
                               }),
                vec.end());
      ticket_ = 0;
      srv_->inflight_prefix_cv_.notify_all();
      return false;
    }
  }
}

void HttpServer::InflightPrefixGuard::finish(bool succeeded) noexcept {
  if (ticket_ == 0 || srv_ == nullptr) return;
  try {
    std::lock_guard<std::mutex> lk(srv_->inflight_prefix_mu_);
    auto& vec = srv_->inflight_prefixes_;
    vec.erase(std::remove_if(vec.begin(), vec.end(),
                             [t = ticket_](const InflightPrefixEntry& x) {
                               return x.ticket == t;
                             }),
              vec.end());
    ticket_ = 0;
    if (succeeded && tokens_ != nullptr &&
        tokens_->size() >= HttpServer::kInflightPrefixMinTokens) {
      if (srv_->warm_prefixes_.size() >= HttpServer::kMaxWarmPrefixEntries) {
        srv_->warm_prefixes_.erase(srv_->warm_prefixes_.begin());
      }
      srv_->warm_prefixes_.push_back(WarmPrefixEntry{model_key_, *tokens_});
    }
    srv_->inflight_prefix_cv_.notify_all();
  } catch (...) {
    ticket_ = 0;
  }
}

bool HttpServer::EngineSeq::admit(const std::string& named_model, ErrorStyle style,
                                  const std::function<bool()>& finish_stream,
                                  uint32_t context_cap_rows) {
  std::string base_model;
  uint32_t suffix_cap = 0u;
  parse_model_context_suffix(named_model, &base_model, &suffix_cap);
  context_cap_rows_ = combine_context_caps(suffix_cap, context_cap_rows);
  EngineScheduler& s = srv_->sched_;
  auto alive = [this] { return !srv_->stop_requested_.load() && !client_disconnected(fd_); };
  s.enter_gate();
  struct GateGuard {
    EngineScheduler& sched;
    bool held = true;
    ~GateGuard() {
      if (held) sched.leave_gate();
    }
  } gate_guard{s, true};
  const auto clamp_sched_caps = [&]() {
    const uint32_t clamped_active =
        std::clamp<uint32_t>(srv_->config_.max_active_requests, 1u, BatchDecodePolicy::kMaxM);
    const uint32_t clamped_batch =
        std::clamp<uint32_t>(srv_->config_.max_batch_decode, 1u, BatchDecodePolicy::kMaxM);
    s.set_max_active(
        std::min(clamped_active, srv_->engine_max_seqs_.load(std::memory_order_acquire)));
    s.set_max_batch(
        std::min(clamped_batch, srv_->engine_max_batch_.load(std::memory_order_acquire)));
  };
  if (!alive()) return false;  // abandoned while queued: skip the wasted prefill
  clamp_sched_caps();
  if (!s.wait_for_capacity(alive, kSeqTick)) return false;
  // Ticket 31: a request naming another registered model swaps; nothing else may use the engine then,
  // and later requests queue behind this one at the gate.
  const bool swap = srv_->models_->pending_target(base_model) != nullptr;
  struct DrainGuard {
    EngineScheduler& sched;
    bool draining = false;
    void end() noexcept {
      if (draining) {
        draining = false;
        sched.end_drain();
      }
    }
    ~DrainGuard() { end(); }
  } drain_guard{s, false};
  if (swap) {
    s.drain_locked();
    drain_guard.draining = true;
  }
  const bool ok = srv_->ensure_model_locked(base_model, fd_, style, finish_stream);
  if (swap) {
    drain_guard.end();
    clamp_sched_caps();
  }
  if (!ok) return false;
  id_ = s.enter();
  gate_guard.held = false;  // s.enter() unlocked gate_
  return true;
}

bool HttpServer::EngineSeq::take(EngineScheduler::Work w, uint32_t remaining,
                                 const std::function<bool()>& tick) {
  if (!holding_) {
    if (!srv_->sched_.acquire(id_, w, remaining, tick, kSeqTick)) return false;
    holding_ = true;
  } else {
    srv_->sched_.note(id_, w, remaining);
  }
  if (failed_) return false;
  auto r = srv_->engine_->activate_sequence(id_);
  activated_ = true;
  if (!r.ok()) {
    failed_ = true;
    std::fprintf(stderr, "[arcjet-sched] request %llu: engine could not switch to it: %s\n",
                 static_cast<unsigned long long>(id_), r.message().c_str());
    return false;
  }
  return true;
}

bool HttpServer::EngineSeq::client_alive() const {
  return !srv_->stop_requested_.load() && !client_disconnected(fd_);
}

bool HttpServer::EngineSeq::take_vision() {
  if (!client_alive()) return false;
  holding_ = srv_->sched_.acquire(id_, EngineScheduler::Work::Vision, 0u,
                                  [this] { return client_alive(); }, kSeqTick);
  return holding_;
}

bool HttpServer::EngineSeq::vision_gate() {
  if (!client_alive()) return false;
  if (!srv_->sched_.should_yield(id_)) return true;
  release_turn();
  return take_vision();
}

void HttpServer::EngineSeq::release_turn() noexcept {
  if (holding_ && id_ != 0u) {
    srv_->sched_.release(id_);  // Ticket 02: never hold the turn across client I/O
    holding_ = false;
  }
}

Result<void> HttpServer::EngineSeq::prefill(const std::vector<uint32_t>& tokens,
                                            const std::vector<uint32_t>& hints, uint32_t max_new_tokens,
                                            bool* gone, const vision::VisionInput* pictures) {
  using W = EngineScheduler::Work;
  EngineScheduler& s = srv_->sched_;
  *gone = false;
  if (pictures != nullptr) s.mark_picture_prompt(id_);
  last_queue_wait_ms_ = 0.0;
  last_bind_ms_ = 0.0;
  last_prefill_ms_ = 0.0;
  auto ms_since = [](EngineScheduler::Clock::time_point a) {
    return std::chrono::duration<double, std::milli>(EngineScheduler::Clock::now() - a).count();
  };
  auto alive = [this] { return !srv_->stop_requested_.load() && !client_disconnected(fd_); };
  auto lost = [&]() {
    if (failed_) return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "engine could not switch to this request");
    *gone = true;
    return Result<void>::Err(ErrorCode::UNAVAILABLE, "client gone");
  };
  {
    const auto tw = EngineScheduler::Clock::now();
    if (!take(W::Admit, 0u, alive)) return lost();
    last_queue_wait_ms_ += ms_since(tw);
  }
  Result<uint32_t> b = Result<uint32_t>::Ok(0u);
  for (;;) {
    const auto tb = EngineScheduler::Clock::now();
    srv_->engine_->set_next_request_context_cap(context_cap_rows_);
    if (pictures != nullptr) {  // consumed by prefill_begin whatever it answers: again on every try
      auto v = srv_->engine_->set_next_request_vision(*pictures);
      if (!v.ok()) return v;
    }
    b = srv_->engine_->prefill_begin(tokens, hints, max_new_tokens);
    last_bind_ms_ += ms_since(tb);
    if (b.ok() || b.error() != ErrorCode::UNAVAILABLE) break;
    // No KV rows for this request while others are in flight: wait for one of them to end (the
    // client's keepalive helper keeps a stream alive meanwhile), then try again.
    srv_->room_waits_.fetch_add(1, std::memory_order_relaxed);
    const uint64_t since = s.leave_count();
    s.release(id_);
    holding_ = false;
    const auto tw = EngineScheduler::Clock::now();
    if (!s.wait_for_leave(since, alive, kSeqTick)) return lost();
    last_queue_wait_ms_ += ms_since(tw);
    const auto tw2 = EngineScheduler::Clock::now();
    if (!take(W::Admit, 0u, alive)) return lost();
    last_queue_wait_ms_ += ms_since(tw2);
  }
  if (!b.ok()) return Result<void>::Err(b.error(), b.message());
  uint32_t left = b.value();
  struct PrefillChunkCapGuard {
    InferenceEngine* engine = nullptr;
    ~PrefillChunkCapGuard() noexcept {
      if (engine != nullptr) engine->set_prefill_chunk_cap(0u);
    }
  };
  while (left > 0u) {
    s.note(id_, W::Prefill, left);
    if (s.should_yield(id_)) {
      s.release(id_);
      holding_ = false;
      const auto tw = EngineScheduler::Clock::now();
      if (!take(W::Prefill, left, alive)) return lost();
      last_queue_wait_ms_ += ms_since(tw);
    }
    if (!alive()) return lost();  // cancelled between chunks: the engine stops within one chunk
    const uint32_t default_chunk = srv_->engine_->prefill_chunk_tokens();
    const uint32_t rec = s.recommended_prefill_chunk(default_chunk);
    PrefillChunkCapGuard cap_guard{srv_->engine_.get()};
    srv_->engine_->set_prefill_chunk_cap(rec < default_chunk ? rec : 0u);
    const auto tc = EngineScheduler::Clock::now();
    auto c = srv_->engine_->prefill_continue();
    last_prefill_ms_ += ms_since(tc);
    if (!c.ok()) return Result<void>::Err(c.error(), c.message());
    left = c.value();
  }
  s.note(id_, W::Decode, 0u);
  return Result<void>::Ok();
}

Result<void> HttpServer::EngineSeq::prefill_again(RequestCompleteGuard& complete,
                                                  const std::vector<uint32_t>& tokens,
                                                  const std::vector<uint32_t>& hints,
                                                  uint32_t max_new_tokens, EngineStats* first_part,
                                                  bool* gone, const vision::VisionInput* pictures) {
  *gone = false;
  const auto alive = [this] { return !srv_->stop_requested_.load() && !client_disconnected(fd_); };
  if (!take(EngineScheduler::Work::Finish, 0u, alive)) {
    *gone = !failed_;
    return Result<void>::Err(ErrorCode::UNAVAILABLE, "the engine's turn was not granted");
  }
  *first_part = srv_->engine_->stats();
  complete.run_now();  // no-op when the end of a burst already ran it
  srv_->engine_->end_sequence(id_);
  activated_ = false;
  last_copy_hot_rate_ = 0.0;
  auto r = prefill(tokens, hints, max_new_tokens, gone, pictures);  // still holding the turn: nobody in between
  if (r.ok()) complete.rearm();
  return r;
}

bool HttpServer::EngineSeq::step_gate(const std::function<bool()>& tick) {
  if (id_ == 0u || failed_) return false;
  if (holding_) {
    if (!srv_->sched_.should_yield(id_)) return true;
    srv_->sched_.release(id_);
    holding_ = false;
  }
  return take(EngineScheduler::Work::Decode, 0u, tick);
}

Result<uint32_t> HttpServer::EngineSeq::decode_step(const GenerationRequest& req,
                                                    const std::function<bool()>& tick,
                                                    bool* gone) {
  *gone = false;
  if (id_ == 0u || failed_) {
    return Result<uint32_t>::Err(ErrorCode::INTERNAL_ERROR, "sequence not active");
  }
  // Refresh copy-block hot rate only while holding the turn and when another request is active
  // (single-request path pays zero overhead).
  if (holding_ && srv_->sched_.active_count() > 1u) {
    last_copy_hot_rate_ = srv_->engine_->sequence_copy_hot_rate(id_, req);
  }

  auto grant = srv_->sched_.decode_step_acquire(id_, &req, last_copy_hot_rate_, tick, kSeqTick);
  holding_ = grant.holding_turn;

  switch (grant.role) {
    case EngineScheduler::DecodeRole::Cancelled:
      *gone = true;
      return Result<uint32_t>::Err(ErrorCode::UNAVAILABLE, "client gone");

    case EngineScheduler::DecodeRole::BatchFollower:
      last_copy_hot_rate_ = grant.follower_next_copy_rate;
      return grant.follower_result;

    case EngineScheduler::DecodeRole::Solo:
    case EngineScheduler::DecodeRole::SoloCopy: {
      auto ar = srv_->engine_->activate_sequence(id_);
      activated_ = true;
      if (!ar.ok()) {
        failed_ = true;
        return Result<uint32_t>::Err(ar.error(), ar.message());
      }
      const auto t0 = std::chrono::steady_clock::now();
      auto r = srv_->engine_->decode_step(req);
      const double wall_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      srv_->sched_.observe_solo_decode(1u, wall_ms,
                                       grant.role == EngineScheduler::DecodeRole::SoloCopy,
                                       grant.contended_decoders);
      if (srv_->sched_.active_count() > 1u) {
        last_copy_hot_rate_ = srv_->engine_->sequence_copy_hot_rate(id_, req);
      } else {
        last_copy_hot_rate_ = 0.0;
      }
      return r;
    }

    case EngineScheduler::DecodeRole::BatchLeader: {
      static const bool trace = parse_bool_env_strict("ARCJET_SCHED_TRACE", false);
      const uint32_t count = static_cast<uint32_t>(grant.batch_items.size());
      // RAII guard: if an exception unwinds before normal finish_batch, wake all claimed followers
      // with INTERNAL_ERROR so no follower can ever deadlock with batch_claimed == true.
      struct BatchAbortGuard {
        EngineSeq* self = nullptr;
        const InferenceEngine::BatchDecodeItem* items = nullptr;
        uint32_t count = 0;
        bool committed = false;
        ~BatchAbortGuard() {
          if (!committed && self != nullptr && items != nullptr && count > 0u) {
            InferenceEngine::BatchDecodeResult errs[BatchDecodePolicy::kMaxM];
            const uint32_t n = std::min<uint32_t>(count, BatchDecodePolicy::kMaxM);
            for (uint32_t i = 0u; i < n; ++i) {
              errs[i].token = Result<uint32_t>::Err(ErrorCode::INTERNAL_ERROR, "batch leader aborted");
              errs[i].ran_gpu_batch = false;
            }
            self->srv_->sched_.finish_batch(self->id_, items, errs, nullptr, n, 0.0);
            self->holding_ = false;
          }
        }
      } abort_guard{this, grant.batch_items.data(), count, false};
      if (trace) {
        std::fprintf(stderr, "[arcjet-batch-trace] leader=%llu enter M=%u\n",
                     static_cast<unsigned long long>(id_), count);
      }
      std::vector<InferenceEngine::BatchDecodeResult> results(count);
      const auto t0 = std::chrono::steady_clock::now();
      auto br = srv_->engine_->decode_batch(grant.batch_items.data(), count, results.data());
      const double wall_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      if (trace) {
        std::fprintf(stderr, "[arcjet-batch-trace] leader=%llu exit ok=%d wall_ms=%.1f\n",
                     static_cast<unsigned long long>(id_), br.ok() ? 1 : 0, wall_ms);
      }
      if (!br.ok()) {
        for (uint32_t i = 0u; i < count; ++i) {
          if (results[i].token.ok()) continue;
          results[i].token = Result<uint32_t>::Err(br.error(), br.message());
        }
      }
      std::vector<double> next_copy_rates(count, 0.0);
      for (uint32_t i = 0u; i < count; ++i) {
        if (grant.batch_items[i].req != nullptr) {
          next_copy_rates[i] =
              srv_->engine_->sequence_copy_hot_rate(grant.batch_items[i].seq_id, *grant.batch_items[i].req);
        }
      }
      last_copy_hot_rate_ = next_copy_rates[0];
      const bool kept = srv_->sched_.finish_batch(
          id_, grant.batch_items.data(), results.data(), next_copy_rates.data(),
          count, wall_ms);
      abort_guard.committed = true;
      holding_ = kept;
      return results[0].token;
    }
  }
  return Result<uint32_t>::Err(ErrorCode::INTERNAL_ERROR, "unknown decode role");
}

Result<void> HttpServer::EngineSeq::decode_burst(const GenerationRequest& req,
                                                 const std::function<bool()>& tick,
                                                 bool* gone,
                                                 std::vector<uint32_t>* out_tokens) {
  out_tokens->clear();
  *gone = false;
  if (id_ == 0u || failed_) {
    return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "sequence not active");
  }
  // Ticket 02 (v1.6) cold-review fix: while this request already holds the turn and the engine
  // still has verified tokens buffered for it (pending_mtp_tokens non-empty), deliver the next token
  // directly WITHOUT re-entering the scheduler's prefill/admit yield rules. Yielding mid-burst to a
  // waiting peer would park this sequence (wiping last_verify_) and corrupt burst policy EMA.
  if (holding_ && srv_->engine_->pending_burst_tokens(id_) > 0u) {
    auto ar = srv_->engine_->activate_sequence(id_);
    activated_ = true;
    if (!ar.ok()) {
      failed_ = true;
      return Result<void>::Err(ar.error(), ar.message());
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto step_r = srv_->engine_->decode_step(req);
    const double wall_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    srv_->sched_.observe_solo_decode(1u, wall_ms, /*is_copy=*/false,
                                     std::max(1u, srv_->sched_.active_count()));
    if (!step_r.ok()) return Result<void>::Err(step_r.error(), step_r.message());
    out_tokens->push_back(step_r.value());
    return Result<void>::Ok();
  }
  if (holding_ && srv_->sched_.active_count() > 1u) {
    last_copy_hot_rate_ = srv_->engine_->sequence_copy_hot_rate(id_, req);
  }

  auto grant = srv_->sched_.decode_step_acquire(id_, &req, last_copy_hot_rate_, tick, kSeqTick);
  holding_ = grant.holding_turn;

  switch (grant.role) {
    case EngineScheduler::DecodeRole::Cancelled:
      *gone = true;
      return Result<void>::Err(ErrorCode::UNAVAILABLE, "client gone");

    case EngineScheduler::DecodeRole::BatchFollower:
      last_copy_hot_rate_ = grant.follower_next_copy_rate;
      if (!grant.follower_result.ok()) {
        return Result<void>::Err(grant.follower_result.error(), grant.follower_result.message());
      }
      if (!grant.follower_burst_tokens.empty()) {
        *out_tokens = std::move(grant.follower_burst_tokens);
      } else {
        out_tokens->push_back(grant.follower_result.value());
      }
      return Result<void>::Ok();

    case EngineScheduler::DecodeRole::Solo:
    case EngineScheduler::DecodeRole::SoloCopy: {
      auto ar = srv_->engine_->activate_sequence(id_);
      activated_ = true;
      if (!ar.ok()) {
        failed_ = true;
        return Result<void>::Err(ar.error(), ar.message());
      }
      const auto t0 = std::chrono::steady_clock::now();
      auto r = srv_->engine_->decode_step(req);
      const double wall_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      srv_->sched_.observe_solo_decode(1u, wall_ms,
                                       grant.role == EngineScheduler::DecodeRole::SoloCopy,
                                       grant.contended_decoders);
      if (srv_->sched_.active_count() > 1u) {
        last_copy_hot_rate_ = srv_->engine_->sequence_copy_hot_rate(id_, req);
      } else {
        last_copy_hot_rate_ = 0.0;
      }
      if (!r.ok()) return Result<void>::Err(r.error(), r.message());
      out_tokens->push_back(r.value());
      return Result<void>::Ok();
    }

    case EngineScheduler::DecodeRole::BatchLeader: {
      const uint32_t count = static_cast<uint32_t>(grant.batch_items.size());
      struct BatchAbortGuard {
        EngineSeq* self = nullptr;
        const InferenceEngine::BatchDecodeItem* items = nullptr;
        uint32_t count = 0;
        bool committed = false;
        ~BatchAbortGuard() {
          if (!committed && self != nullptr && items != nullptr && count > 0u) {
            InferenceEngine::BatchDecodeResult errs[BatchDecodePolicy::kMaxM];
            const uint32_t n = std::min<uint32_t>(count, BatchDecodePolicy::kMaxM);
            for (uint32_t i = 0u; i < n; ++i) {
              errs[i].token = Result<uint32_t>::Err(ErrorCode::INTERNAL_ERROR, "batch leader aborted");
              errs[i].ran_gpu_batch = false;
            }
            self->srv_->sched_.finish_batch(self->id_, items, errs, nullptr, n, 0.0);
            self->holding_ = false;
          }
        }
      } abort_guard{this, grant.batch_items.data(), count, false};

      std::vector<InferenceEngine::BatchDecodeBurstResult> bres(count);
      const auto t0 = std::chrono::steady_clock::now();
      auto br = srv_->engine_->decode_batch_burst(grant.batch_items.data(), count, bres.data());
      const double wall_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

      std::vector<InferenceEngine::BatchDecodeResult> results(count);
      for (uint32_t i = 0u; i < count; ++i) {
        results[i].ran_gpu_batch = bres[i].ran_gpu_batch;
        results[i].verify_replayed = bres[i].verify_replayed;
        results[i].verify_rebuilt = bres[i].verify_rebuilt;
        if (!br.ok()) {
          results[i].token = Result<uint32_t>::Err(br.error(), br.message());
        } else if (!bres[i].status.ok()) {
          results[i].token = Result<uint32_t>::Err(bres[i].status.error(), bres[i].status.message());
        } else if (bres[i].tokens.empty()) {
          results[i].token = Result<uint32_t>::Err(ErrorCode::INTERNAL_ERROR, "empty burst");
        } else {
          results[i].token = Result<uint32_t>::Ok(bres[i].tokens[0]);
          results[i].emitted_tokens = static_cast<uint32_t>(bres[i].tokens.size());
          results[i].burst_tokens = bres[i].tokens;
        }
      }
      std::vector<double> next_copy_rates(count, 0.0);
      for (uint32_t i = 0u; i < count; ++i) {
        if (grant.batch_items[i].req != nullptr) {
          next_copy_rates[i] =
              srv_->engine_->sequence_copy_hot_rate(grant.batch_items[i].seq_id, *grant.batch_items[i].req);
        }
      }
      last_copy_hot_rate_ = next_copy_rates[0];
      const bool kept = srv_->sched_.finish_batch(
          id_, grant.batch_items.data(), results.data(), next_copy_rates.data(),
          count, wall_ms);
      abort_guard.committed = true;
      holding_ = kept;
      if (!br.ok()) return br;
      if (!results[0].token.ok()) {
        return Result<void>::Err(results[0].token.error(), results[0].token.message());
      }
      *out_tokens = std::move(bres[0].tokens);
      return Result<void>::Ok();
    }
  }
  return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "unknown decode role");
}

void HttpServer::EngineSeq::finish_turn() {
  if (id_ == 0u) return;
  if (!holding_) {
    (void)srv_->sched_.acquire(id_, EngineScheduler::Work::Finish, 0u, nullptr, kSeqTick);  // never gives up
    holding_ = true;
  } else {
    srv_->sched_.note(id_, EngineScheduler::Work::Finish, 0u);
  }
  if (!failed_) {
    auto r = srv_->engine_->activate_sequence(id_);
    activated_ = true;
    if (!r.ok()) failed_ = true;
  }
}

HttpServer::EngineSeq::~EngineSeq() {
  if (id_ == 0u) return;
  if (!holding_) {
    (void)srv_->sched_.acquire(id_, EngineScheduler::Work::Finish, 0u, nullptr, kSeqTick);
    holding_ = true;
  }
  // Ends the request's engine context whether it is the current one or parked (no switch needed).
  if (activated_) {
    try {
      srv_->engine_->end_sequence(id_);
    } catch (...) {
    }
  }
  srv_->sched_.release(id_);
  srv_->sched_.leave(id_);
  holding_ = false;
}

// v2.0 T07: a reply never ends empty. When a reply ended on a stop token and the parser's final verdict
// is "no visible text, no tool call", the same request goes on once: its prompt plus what it wrote (and
// `</think>` when that is still inside thinking) is read as a new prompt, almost all of it from the
// cache, and the handler's decode loop continues with a parser that starts outside thinking.
class HttpServer::EmptyAnswerRescue {
 public:
  enum class Outcome : uint8_t { Ended, Continued, ClientGone };
  /// The request's constraints that carry state over tokens (each may be null).
  struct Constraints {
    ToolCallGuard* tools = nullptr;
    JsonSchemaConstraint* json = nullptr;
    const JsonValue* json_schema = nullptr;
    ForceCloseThinkConstraint* think = nullptr;
  };

  EmptyAnswerRescue(HttpServer* srv, int fd, EngineSeq& seq, RequestCompleteGuard& complete,
                    GenerationRequest& req, const RenderOptions& render_opts,
                    const std::vector<uint32_t>& hints, const ThinkingBudgetPlan& plan,
                    const vision::VisionInput& pictures) noexcept
      : srv_(srv), fd_(fd), seq_(seq), complete_(complete), req_(req), render_opts_(render_opts),
        hints_(hints), plan_(plan), pictures_(pictures) {}

  static bool is_empty(std::string_view text, const ToolCallStreamParser& parser) noexcept {
    return !has_visible_text(text) && parser.tool_call_count() == 0u && !parser.in_tool_call();
  }

  /// Call after flushing the parser. `beat` is the stream's keepalive frame (empty: not a stream).
  /// Continued: `generated` and `completion_tokens` include the tokens added here.
  Outcome run(bool in_thinking, const Constraints& c, std::string beat,
              std::vector<uint32_t>& generated, uint64_t& completion_tokens) {
    if (tried_) return Outcome::Ended;
    // The second read needs the pictures again: the prompt starts with the same tokens, so they are at
    // the same places. A placeholder without a picture (spelled by the client) cannot be read again.
    const auto& prompt = req_.prompt_tokens;
    if (pictures_.empty() &&
        std::any_of(prompt.begin(), prompt.end(), vision::is_media_placeholder_id)) {
      return Outcome::Ended;
    }
    std::vector<uint32_t> written = generated;
    if (!written.empty() && written.back() == Qwen4Config::im_end_token_id) written.pop_back();
    uint64_t used = completion_tokens;
    if (in_thinking) {  // as the template writes it, and counted like a close forced by the budget
      const auto close = srv_->tokenizer_.encode(
          official_prompt_enabled() ? "</think>" : "</think>\n", /*parse_special=*/true);
      written.insert(written.end(), close.begin(), close.end());
      used += close.size();
    }
    if (used >= req_.max_new_tokens) return Outcome::Ended;
    std::vector<uint32_t> tokens = prompt;
    tokens.insert(tokens.end(), written.begin(), written.end());

    bool gone = false;
    Result<void> r = Result<void>::Ok();
    {
      PrefillKeepalive keepalive([fd = fd_](std::string_view bytes) { return send_all(fd, bytes); },
                                 std::chrono::milliseconds(
                                     beat.empty() ? 0u : srv_->config_.keepalive_interval_ms),
                                 std::string(), std::move(beat));
      r = seq_.prefill_again(complete_, tokens, hints_,
                             req_.max_new_tokens - static_cast<uint32_t>(used), &first_part_, &gone,
                             pictures_.empty() ? nullptr : &pictures_);
      keepalive.stop();  // one writer on the socket
      srv_->keepalive_frames_sent_.fetch_add(keepalive.beats_sent(), std::memory_order_relaxed);
    }
    seq_.release_turn();
    tried_ = true;
    if (gone) return Outcome::ClientGone;
    if (!r.ok()) {
      std::fprintf(stderr, "[arcjet-server] empty reply not continued: %s\n", r.message().c_str());
      return Outcome::Ended;
    }
    continued_ = true;
    srv_->empty_answer_rescues_.fetch_add(1, std::memory_order_relaxed);
    restart_constraints(c, completion_tokens);
    generated = std::move(written);
    completion_tokens = used;
    return Outcome::Continued;
  }

  /// In a continued reply the model may close thinking once more by itself. True for the first
  /// `</think>` token outside thinking, tool calls and quoted code: the client must not see it.
  bool drop_stray_close(uint32_t token, const ToolCallStreamParser& parser) noexcept {
    if (!srv_->config_.split_thinking) return false;  // that client separates thinking by the raw tag
    if (!continued_ || dropped_ || token != think_close_id_ || parser.in_thinking() ||
        parser.in_tool_call() || parser.in_code()) {
      return false;
    }
    dropped_ = true;
    return true;
  }

  /// Blanks after a dropped tag at the very start of the visible text are not shown either.
  void trim_after_drop(std::string& content) {
    if (!continued_ || shown_) return;
    if (dropped_) content.erase(0, content.find_first_not_of(kBlanks));
    shown_ = has_visible_text(content);
  }

  /// May the next prompt repeat the raw tokens of this reply? Not when they hold something that neither
  /// the client saw nor the template writes: a dropped second `</think>`, the newline after the added
  /// close (T08: only with the official prompt switched off), a close the client's text lacks.
  bool tokens_match_the_text() const noexcept {
    return !continued_ || (official_prompt_enabled() && srv_->config_.split_thinking && !dropped_);
  }

  /// The numbers about the prompt are those of the client's prompt, not of the second read.
  void restore_prompt_stats(EngineStats& st) const {
    if (!tried_) return;
    st.cached_prompt_tokens = first_part_.cached_prompt_tokens;
    st.pp_tok_s = first_part_.pp_tok_s;
    st.ssd.cached_tokens = first_part_.ssd.cached_tokens;
  }

  void log_if_still_empty(std::string_view text, const ToolCallStreamParser& parser) const {
    if (continued_ && is_empty(text, parser)) {
      std::fprintf(stderr, "[arcjet-server] reply ended empty although it was continued once\n");
    }
  }

 private:
  // The engine advanced the constraints over the first part, possibly past its stop token. Nothing
  // visible was written, so the state after the close is a fresh one outside thinking.
  void restart_constraints(const Constraints& c, uint64_t first_tokens) {
    const bool split = srv_->config_.split_thinking;
    if (c.tools != nullptr) {
      log_guard_refusals(c.tools);
      *c.tools = ToolCallGuard(srv_->guard_vocab_,
                               std::make_shared<const ToolGrammarSpec>(ToolGrammarSpec::from_tools(
                                   render_opts_.tools, render_opts_.tool_choice)),
                               &srv_->tokenizer_, /*starts_in_think=*/false, split);
    }
    if (c.json != nullptr) {
      *c.json = JsonSchemaConstraint(srv_->guard_vocab_, *c.json_schema,
                                     Qwen4Config::im_end_token_id, /*starts_in_think=*/false, split);
    }
    TokenConstraint* inner = c.tools != nullptr ? static_cast<TokenConstraint*>(c.tools) : c.json;
    if (c.think != nullptr) {  // thinking opened again gets what the first part left of the budget
      const uint32_t left = plan_.force_close_budget -
                            static_cast<uint32_t>(std::min<uint64_t>(first_tokens, plan_.force_close_budget));
      *c.think = ForceCloseThinkConstraint(inner, plan_.think_open_id, plan_.think_close_id,
                                           plan_.newline_id, /*starts_in_think=*/false, split, left,
                                           srv_->guard_vocab_.get());
      inner = c.think;
    }
    const auto newline = srv_->tokenizer_.encode("\n", /*parse_special=*/false);
    think_close_id_ = srv_->tokenizer_.token_to_id("</think>").value_or(UINT32_MAX);
    no_leading_stop_.emplace(inner, &req_.stop_tokens, think_close_id_,
                             newline.empty() ? 0u : newline[0]);
    req_.constraint = &*no_leading_stop_;
  }

  HttpServer* srv_;
  int fd_;
  EngineSeq& seq_;
  RequestCompleteGuard& complete_;
  GenerationRequest& req_;
  const RenderOptions& render_opts_;
  const std::vector<uint32_t>& hints_;
  const ThinkingBudgetPlan& plan_;
  const vision::VisionInput& pictures_;
  bool tried_ = false;      // at most one attempt per request
  bool continued_ = false;  // that attempt succeeded
  uint32_t think_close_id_ = UINT32_MAX;
  bool dropped_ = false;    // the one stray `</think>` was dropped
  bool shown_ = false;      // the continuation produced visible text
  EngineStats first_part_{};
  std::optional<NoLeadingStopConstraint> no_leading_stop_;
};

void HttpServer::record_last_request_stats(double ttft_ms,
                                           double pp_secs,
                                           double tg_secs,
                                           uint64_t prompt_tokens,
                                           uint64_t cached_tokens,
                                           uint64_t completion_tokens,
                                           const EngineStats& estats,
                                           double* out_pp_tok_s,
                                           double* out_tg_tok_s,
                                           const TtftPhases* phases) {
  const uint64_t clamped_cached = std::min<uint64_t>(cached_tokens, prompt_tokens);
  const uint64_t uncached = prompt_tokens - clamped_cached;
  const double pp_tok_s =
      (estats.pp_tok_s > 0.0)
          ? estats.pp_tok_s
          : (static_cast<double>(uncached > 0 ? uncached : prompt_tokens) /
             std::max(pp_secs, 1e-6));
  const double tg_tok_s =
      (estats.tg_tok_s > 0.0)
          ? estats.tg_tok_s
          : (static_cast<double>(completion_tokens) / std::max(tg_secs, 1e-6));
  if (out_pp_tok_s) *out_pp_tok_s = pp_tok_s;
  if (out_tg_tok_s) *out_tg_tok_s = tg_tok_s;

  const double lookup_accept_rate =
      (estats.lookup_proposals > 0)
          ? (static_cast<double>(estats.lookup_accepted) /
             static_cast<double>(estats.lookup_proposals))
          : 0.0;
  // Ticket 21: the pass can switch itself off at runtime (a failing pass is never retried), so
  // /health follows the engine's live state rather than the value read at load.
  mtp_prompt_kv_enabled_.store(estats.mtp_prompt_kv_enabled, std::memory_order_release);
  if (estats.lookup_index_bytes > 0) {
    prompt_lookup_index_bytes_.store(estats.lookup_index_bytes, std::memory_order_release);
  }

  std::lock_guard<std::mutex> lk(last_stats_mu_);
  ssd_snapshot_ = estats.ssd;
  slot_snapshot_ = estats.slots;
  draft_provider_snap_ = estats.draft_provider;
  last_stats_.ttft_ms = ttft_ms;
  if (phases != nullptr) {
    last_stats_.parse_ms = phases->parse_ms;
    last_stats_.render_ms = phases->render_ms;
    last_stats_.tokenize_ms = phases->tokenize_ms;
    last_stats_.queue_wait_ms = phases->queue_wait_ms;
    last_stats_.bind_ms = phases->bind_ms;
    last_stats_.prefill_ms = phases->prefill_ms;
    last_stats_.first_token_ms = phases->first_token_ms;
  } else {
    last_stats_.parse_ms = 0.0;
    last_stats_.render_ms = 0.0;
    last_stats_.tokenize_ms = 0.0;
    last_stats_.queue_wait_ms = 0.0;
    last_stats_.bind_ms = 0.0;
    last_stats_.prefill_ms = 0.0;
    last_stats_.first_token_ms = 0.0;
  }
  last_stats_.pp_tok_s = pp_tok_s;
  last_stats_.tg_tok_s = tg_tok_s;
  last_stats_.prompt_tokens = prompt_tokens;
  last_stats_.cached_tokens = clamped_cached;
  last_stats_.completion_tokens = completion_tokens;
  last_stats_.lookup_proposals = estats.lookup_proposals;
  last_stats_.lookup_accepted = estats.lookup_accepted;
  last_stats_.lookup_steps = estats.lookup_steps;
  last_stats_.lookup_hit_rate = estats.lookup_hit_rate;
  last_stats_.lookup_accept_rate = lookup_accept_rate;
  last_stats_.lookup_index_bytes = estats.lookup_index_bytes;
  last_stats_.lookup_work_ms = estats.lookup_work_ms;
  last_stats_.grammar_redraws = estats.grammar_redraws;
  last_stats_.grammar_forced_steps = estats.grammar_forced_steps;
  last_stats_.grammar_forced_proposals = estats.grammar_forced_proposals;
  last_stats_.grammar_forced_accepted = estats.grammar_forced_accepted;
  last_stats_.valid = true;
}

void HttpServer::handle_chat_completions(int client_fd, std::string& body,
                                         uint32_t header_context_cap, LargeBody& large_body) {
  if (!ready_.load(std::memory_order_acquire)) {
    send_error_json(client_fd, 503, "Service Unavailable",
                    "Server is warming up; retry once /health returns 200 ready",
                    "server_error", "warming_up");
    return;
  }
  const auto t_req_start = std::chrono::steady_clock::now();
  TtftPhases ttft_phases{};
  if (body.size() > kMaxBodyBytes && bytes_outside_base64(body) > kMaxBodyBytes) {
    send_body_refusal(client_fd, {}, 400, kTooMuchText);
    return;
  }
  auto parsed = parse_request_json(body);
  if (!parsed.ok() || !parsed.value().is_object()) {
    send_error_json(client_fd, 400, "Bad Request",
                    parsed.ok() ? "Request body must be a JSON object" : parsed.message(),
                    "invalid_request_error", "invalid_json");
    return;
  }
  const JsonValue& root = parsed.value();
  const size_t body_size = body.size();
  std::string().swap(body);
  PictureSink pics(PictureFormat::OpenAi, pictures_enabled());
  VideoSink vids(VideoFormat::OpenAi, video_enabled(), video_max_bytes());
  std::vector<VideoEncodeState> video_states;
  HeldPictures held(*this);

  // `model` is only what is echoed back. `model_named` records whether the client really sent a
  // name: the default taken here is the model loaded NOW, which another request can swap while
  // this one queues, so it must never decide a swap later (the engine lock is taken further down).
  std::string model = models_->active_name();
  if (model.empty()) model = config_.model_id;
  bool model_named = false;
  if (const auto* m = root.find("model"); m && !m->is_null()) {
    if (!m->is_string()) {
      send_error_json(client_fd, 400, "Bad Request", "`model` must be a string",
                      "invalid_request_error", "invalid_request");
      return;
    }
    if (!m->as_string().empty()) {
      model = m->as_string();
      model_named = true;
    }
  }

  const auto* msgs_val = root.find("messages");
  if (!msgs_val || !msgs_val->is_array() || msgs_val->as_array().empty()) {
    send_error_json(client_fd, 400, "Bad Request",
                    "`messages` must be a non-empty array", "invalid_request_error",
                    "invalid_request");
    return;
  }

  std::vector<ChatMessage> messages;
  messages.reserve(msgs_val->as_array().size());
  size_t msg_index = 0;
  for (const auto& item : msgs_val->as_array()) {
    const size_t this_index = msg_index++;
    if (!item.is_object()) {
      send_error_json(client_fd, 400, "Bad Request",
                      "Each entry in `messages` must be an object",
                      "invalid_request_error", "invalid_request");
      return;
    }
    const auto* r = item.find("role");
    if (!r || !r->is_string()) {
      send_error_json(client_fd, 400, "Bad Request", "Message missing string `role`",
                      "invalid_request_error", "invalid_request");
      return;
    }
    const bool is_sys_role = (r->as_string() == "system" || r->as_string() == "developer");
    bool had_raw_sys_content = false;
    if (is_sys_role) {
      auto raw_res = extract_message_content(item, /*is_system=*/false);
      had_raw_sys_content = raw_res.ok() && !raw_res.value().empty();
    }
    const bool may_hold_pictures = !is_sys_role && r->as_string() != "assistant";
    std::vector<PictureSlot> picture_slots;
    std::vector<VideoSlot> video_slots;
    std::vector<uint8_t> media_order;
    std::vector<size_t> part_offsets;
    auto content_res = extract_message_content(
        item, is_sys_role,
        {&pics, &picture_slots, &vids, &video_slots, &media_order, may_hold_pictures,
         "messages[" + std::to_string(this_index) + "].content"},
        &part_offsets);
    if (!content_res.ok()) {
      send_error_json(client_fd, 400, "Bad Request", content_res.message(),
                      "invalid_request_error", "invalid_request");
      return;
    }
    if (is_sys_role && had_raw_sys_content && content_res.value().empty() &&
        picture_slots.empty() && video_slots.empty()) {
      continue;
    }
    ChatMessage msg;
    msg.role = r->as_string();
    msg.content = std::move(content_res.value());
    msg.pictures = std::move(picture_slots);
    msg.videos = std::move(video_slots);
    msg.media_order = std::move(media_order);
    msg.content_part_offsets = std::move(part_offsets);
    if (const auto* rc = item.find("reasoning_content"); rc && rc->is_string()) {
      msg.reasoning_content = rc->as_string();
    }
    if (const auto* tcid = item.find("tool_call_id"); tcid && tcid->is_string()) {
      msg.tool_call_id = tcid->as_string();
    }
    if (const auto* nm = item.find("name"); nm && nm->is_string()) {
      msg.name = nm->as_string();
    }
    if (msg.reasoning_content.empty()) msg.reasoning_content = message_reasoning(item);
    if (const auto* tcs = item.find("tool_calls"); tcs && !tcs->is_null()) {
      if (!tcs->is_array()) {
        send_error_json(client_fd, 400, "Bad Request", "`tool_calls` must be an array",
                        "invalid_request_error", "invalid_request");
        return;
      }
      for (const auto& tc_val : tcs->as_array()) {
        if (!tc_val.is_object()) {
          send_error_json(client_fd, 400, "Bad Request",
                          "Each entry in `tool_calls` must be an object",
                          "invalid_request_error", "invalid_request");
          return;
        }
        ToolCall tc;
        if (const auto* idv = tc_val.find("id"); idv && idv->is_string()) {
          tc.id = idv->as_string();
        }
        const JsonValue* fn_obj = tc_val.find("function");
        const JsonValue& src = (fn_obj && fn_obj->is_object()) ? *fn_obj : tc_val;
        if (const auto* fn_name = src.find("name"); fn_name && fn_name->is_string()) {
          tc.name = fn_name->as_string();
        }
        if (const auto* args = src.find("arguments")) {
          if (args->is_string()) {
            tc.arguments_json = args->as_string();
          } else if (args->is_object()) {
            tc.arguments_json = tool_arguments_json(*args);
          }
        }
        if (!tc.name.empty()) {
          msg.tool_calls.push_back(std::move(tc));
        }
      }
    }
    messages.push_back(std::move(msg));
  }

  RenderOptions render_opts;
  if (const auto* tools_val = root.find("tools"); tools_val && !tools_val->is_null()) {
    if (!tools_val->is_array()) {
      send_error_json(client_fd, 400, "Bad Request", "`tools` must be an array",
                      "invalid_request_error", "invalid_request");
      return;
    }
    for (const auto& t : tools_val->as_array()) {
      if (!t.is_object()) {
        send_error_json(client_fd, 400, "Bad Request",
                        "Each entry in `tools` must be an object",
                        "invalid_request_error", "invalid_request");
        return;
      }
      const JsonValue* fn = t.find("function");
      const JsonValue& src = (fn && fn->is_object()) ? *fn : t;
      const auto* tname = src.find("name");
      if (!tname || !tname->is_string() || tname->as_string().empty()) {
        send_error_json(client_fd, 400, "Bad Request", "Tool definition missing `name`",
                        "invalid_request_error", "invalid_request");
        return;
      }
      ToolDefinition def;
      def.name = tname->as_string();
      if (const auto* desc = src.find("description"); desc && desc->is_string()) {
        def.description = desc->as_string();
      }
      if (const auto* params = src.find("parameters"); params && params->is_object()) {
        def.parameters = *params;
      }
      def.wire = t;
      render_opts.tools.push_back(std::move(def));
    }
  }

  if (const auto* tc_val = root.find("tool_choice"); tc_val && !tc_val->is_null()) {
    if (tc_val->is_string()) {
      const auto& s = tc_val->as_string();
      if (s == "auto") {
        render_opts.tool_choice.mode = ToolChoiceMode::Auto;
      } else if (s == "none") {
        render_opts.tool_choice.mode = ToolChoiceMode::None;
      } else if (s == "required") {
        render_opts.tool_choice.mode = ToolChoiceMode::Required;
      } else {
        send_error_json(client_fd, 400, "Bad Request",
                        "Invalid `tool_choice` (expected auto, none, required, or object)",
                        "invalid_request_error", "invalid_request");
        return;
      }
    } else if (tc_val->is_object()) {
      const JsonValue* fn = tc_val->find("function");
      const auto* nm = (fn && fn->is_object()) ? fn->find("name") : tc_val->find("name");
      if (!nm || !nm->is_string() || nm->as_string().empty()) {
        send_error_json(client_fd, 400, "Bad Request",
                        "`tool_choice` object missing function `name`",
                        "invalid_request_error", "invalid_request");
        return;
      }
      render_opts.tool_choice.mode = ToolChoiceMode::Specific;
      render_opts.tool_choice.specific_name = nm->as_string();
    } else {
      send_error_json(client_fd, 400, "Bad Request",
                      "`tool_choice` must be a string or object",
                      "invalid_request_error", "invalid_request");
      return;
    }
  }

  if (const auto* ptc = root.find("parallel_tool_calls"); ptc && !ptc->is_null()) {
    if (!ptc->is_bool()) {
      send_error_json(client_fd, 400, "Bad Request",
                      "`parallel_tool_calls` must be a boolean",
                      "invalid_request_error", "invalid_request");
      return;
    }
    render_opts.parallel_tool_calls = ptc->as_bool();
  }

  const GrammarFlag grammar_flag = parse_tool_grammar_flag(root);
  if (grammar_flag == GrammarFlag::Invalid) {
    send_error_json(client_fd, 400, "Bad Request", "`arcjet_tool_grammar` must be a boolean",
                    "invalid_request_error", "invalid_request");
    return;
  }

  bool stream = false;
  if (const auto* sv = root.find("stream"); sv && !sv->is_null()) {
    if (!sv->is_bool()) {
      send_error_json(client_fd, 400, "Bad Request", "`stream` must be a boolean",
                      "invalid_request_error", "invalid_request");
      return;
    }
    stream = sv->as_bool();
  }

  ReasoningEffort effort = ReasoningEffort::High;
  bool has_explicit_effort = false;
  uint32_t explicit_think_budget = 0u;
  // T08: the places other servers read. `reasoning_effort` wins over them, "off" anywhere wins over all.
  bool thinking_off = false;
  for (const auto& [parent, name] : {std::pair{"chat_template_kwargs", "reasoning_effort"},
                                     std::pair{"reasoning", "effort"}}) {
    const auto* obj = root.find(parent);
    const auto* ef = obj != nullptr ? obj->find(name) : nullptr;
    if (ef == nullptr || !ef->is_string()) continue;
    auto er = parse_reasoning_effort(ef->as_string());
    if (!er.ok()) {
      send_error_json(client_fd, 400, "Bad Request", er.message(), "invalid_request_error",
                      "invalid_request");
      return;
    }
    effort = er.value();
    has_explicit_effort = true;
    thinking_off = thinking_off || effort == ReasoningEffort::Off;
  }
  if (const auto* et = root.find("enable_thinking"); et && et->is_bool() && !et->as_bool()) {
    thinking_off = true;
  }
  if (const auto* re = root.find("reasoning_effort"); re && !re->is_null()) {
    if (!re->is_string()) {
      send_error_json(client_fd, 400, "Bad Request",
                      "`reasoning_effort` must be a string", "invalid_request_error",
                      "invalid_request");
      return;
    }
    auto er = parse_reasoning_effort(re->as_string());
    if (!er.ok()) {
      send_error_json(client_fd, 400, "Bad Request", er.message(),
                      "invalid_request_error", "invalid_request");
      return;
    }
    effort = er.value();
    has_explicit_effort = true;
    thinking_off = thinking_off || effort == ReasoningEffort::Off;
  }
  if (const auto* oc = root.find("output_config"); oc && oc->is_object()) {
    if (const auto* ef = oc->find("effort"); ef && ef->is_string()) {
      auto er = parse_reasoning_effort(ef->as_string());
      if (!er.ok()) {
        send_error_json(client_fd, 400, "Bad Request", er.message(),
                        "invalid_request_error", "invalid_request");
        return;
      }
      effort = er.value();
      has_explicit_effort = true;
    }
  }
  if (const auto* rb = root.find("reasoning_budget"); rb && !rb->is_null()) {
    if (!rb->is_int() || rb->as_int() < 0) {
      send_error_json(client_fd, 400, "Bad Request",
                      "`reasoning_budget` must be a non-negative integer",
                      "invalid_request_error", "invalid_request");
      return;
    }
    if (rb->as_int() == 0) {
      effort = ReasoningEffort::Off;
    } else {
      explicit_think_budget = static_cast<uint32_t>(
          std::min<int64_t>(rb->as_int(), std::numeric_limits<uint32_t>::max()));
    }
  }
  if (const auto* th = root.find("thinking"); th && th->is_object()) {
    if (const auto* tt = th->find("type");
        tt && tt->is_string() && tt->as_string() == "disabled") {
      effort = ReasoningEffort::Off;
    }
    if (const auto* bt = th->find("budget_tokens"); bt && bt->is_int()) {
      if (bt->as_int() == 0) {
        effort = ReasoningEffort::Off;
      } else if (bt->as_int() > 0) {
        explicit_think_budget = static_cast<uint32_t>(
            std::min<int64_t>(bt->as_int(), std::numeric_limits<uint32_t>::max()));
      }
    }
  }
  if (const auto* kwargs = root.find("chat_template_kwargs");
      kwargs && kwargs->is_object()) {
    if (const auto* et = kwargs->find("enable_thinking");
        et && et->is_bool() && !et->as_bool()) {
      effort = ReasoningEffort::Off;
    }
    if (const auto* krb = kwargs->find("reasoning_budget");
        krb && krb->is_int() && krb->as_int() == 0) {
      effort = ReasoningEffort::Off;
    }
    if (const auto* ktb = kwargs->find("thinking_budget");
        ktb && ktb->is_int() && ktb->as_int() == 0) {
      effort = ReasoningEffort::Off;
    }
  }
  if (thinking_off) effort = ReasoningEffort::Off;
  render_opts.effort = effort;
  render_opts.add_generation_prompt = true;

  GenerationRequest gen_req;
  gen_req.stop_tokens = tokenizer_.stop_tokens();
  gen_req.max_new_tokens = 32768;
  const JsonValue* mt = root.find("max_tokens");
  if (!mt || mt->is_null()) {
    mt = root.find("max_completion_tokens");
  }
  if (mt && !mt->is_null()) {
    if (!mt->is_int() || mt->as_int() < 1 ||
        mt->as_int() > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
      send_error_json(client_fd, 400, "Bad Request",
                      "`max_tokens` must be a positive 32-bit integer",
                      "invalid_request_error", "invalid_request");
      return;
    }
    gen_req.max_new_tokens = static_cast<uint32_t>(mt->as_int());
  }
  if (const auto* tv = root.find("temperature"); tv && !tv->is_null()) {
    if (!tv->is_number() || tv->as_double() < 0.0) {
      send_error_json(client_fd, 400, "Bad Request",
                      "`temperature` must be a non-negative number",
                      "invalid_request_error", "invalid_request");
      return;
    }
    gen_req.temperature = static_cast<float>(tv->as_double());
  }
  if (const auto* pv = root.find("top_p"); pv && !pv->is_null()) {
    if (!pv->is_number() || pv->as_double() <= 0.0 || pv->as_double() > 1.0) {
      send_error_json(client_fd, 400, "Bad Request", "`top_p` must be in (0, 1]",
                      "invalid_request_error", "invalid_request");
      return;
    }
    gen_req.top_p = static_cast<float>(pv->as_double());
  }
  if (const auto* kv = root.find("top_k"); kv && !kv->is_null()) {
    if (!kv->is_int() || kv->as_int() < 0 ||
        kv->as_int() > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
      send_error_json(client_fd, 400, "Bad Request",
                      "`top_k` must be a non-negative 32-bit integer",
                      "invalid_request_error", "invalid_request");
      return;
    }
    gen_req.top_k = static_cast<uint32_t>(kv->as_int());
  }
  if (const auto* mp = root.find("min_p"); mp && !mp->is_null()) {
    if (!mp->is_number() || mp->as_double() < 0.0 || mp->as_double() > 1.0) {
      send_error_json(client_fd, 400, "Bad Request", "`min_p` must be in [0.0, 1.0]",
                      "invalid_request_error", "invalid_request");
      return;
    }
    gen_req.min_p = static_cast<float>(mp->as_double());
  }

  bool use_json_schema_constraint = false;
  JsonValue response_json_schema;
  if (const auto* rf = root.find("response_format"); rf && !rf->is_null()) {
    if (!rf->is_object()) {
      send_error_json(client_fd, 400, "Bad Request", "`response_format` must be an object",
                      "invalid_request_error", "invalid_request");
      return;
    }
    const auto* rft = rf->find("type");
    if (!rft || !rft->is_string()) {
      send_error_json(client_fd, 400, "Bad Request", "`response_format.type` must be a string",
                      "invalid_request_error", "invalid_request");
      return;
    }
    if (rft->as_string() == "json_object") {
      use_json_schema_constraint = true;
      JsonValue::Object empty_schema;
      empty_schema.emplace_back("type", JsonValue("object"));
      response_json_schema = JsonValue(std::move(empty_schema));
    } else if (rft->as_string() == "json_schema") {
      use_json_schema_constraint = true;
      if (const auto* js = rf->find("json_schema"); js && js->is_object()) {
        if (const auto* sc = js->find("schema"); sc && sc->is_object()) {
          response_json_schema = *sc;
        }
      }
      if (!response_json_schema.is_object()) {
        JsonValue::Object empty_schema;
        empty_schema.emplace_back("type", JsonValue("object"));
        response_json_schema = JsonValue(std::move(empty_schema));
      }
    } else if (rft->as_string() != "text") {
      send_error_json(client_fd, 400, "Bad Request",
                      "Unsupported `response_format.type`", "invalid_request_error",
                      "invalid_request");
      return;
    }
  }
  if (const auto* sd = root.find("seed"); sd && !sd->is_null()) {
    if (!sd->is_int()) {
      send_error_json(client_fd, 400, "Bad Request", "`seed` must be an integer",
                      "invalid_request_error", "invalid_request");
      return;
    }
    gen_req.seed = static_cast<uint64_t>(sd->as_int());
  } else {
    std::random_device rd;
    gen_req.seed = (static_cast<uint64_t>(rd()) << 32) | rd();
  }

  std::vector<std::string> custom_stops;
  if (const auto* stp = root.find("stop")) {
    if (stp->is_string()) {
      if (!stp->as_string().empty()) custom_stops.push_back(stp->as_string());
    } else if (stp->is_array()) {
      for (const auto& s : stp->as_array()) {
        if (!s.is_string()) {
          send_error_json(client_fd, 400, "Bad Request",
                          "`stop` array elements must be strings",
                          "invalid_request_error", "invalid_request");
          return;
        }
        if (!s.as_string().empty()) custom_stops.push_back(s.as_string());
      }
    } else if (!stp->is_null()) {
      send_error_json(client_fd, 400, "Bad Request",
                      "`stop` must be a string or array of strings",
                      "invalid_request_error", "invalid_request");
      return;
    }
  }

  if (pics.too_many) {
    send_body_refusal(client_fd, {}, 400, kTooManyPictures);
    return;
  }
  if (vids.too_many) {
    send_body_refusal(client_fd, {}, 400, kTooManyVideos);
    return;
  }
  const size_t media_body_bytes = pics.body_bytes + vids.body_bytes;
  if (body_size > kMaxBodyBytes && body_size > media_body_bytes &&
      body_size - media_body_bytes > kMaxBodyBytes) {
    send_error_json(client_fd, 400, "Bad Request",
                    kTooMuchText,
                    "invalid_request_error", "invalid_request");
    return;
  }
  if (!pics.pictures.empty() || !vids.videos.empty()) {
    parsed = Result<JsonValue>::Ok(JsonValue());  // the base64 text; `root` is not read below
    held.count(pics.pictures, vids.videos);
    large_body.release();
    if (!settle_media(client_fd, ErrorStyle::OpenAi, pics, vids, &video_states, messages)) return;
    held.count(pics.pictures, vids.videos);
  }
  const auto t_parse_end = std::chrono::steady_clock::now();
  ttft_phases.parse_ms =
      std::chrono::duration<double, std::milli>(t_parse_end - t_req_start).count();
  auto prompt_res = ChatTemplate::render_prompt(messages, render_opts);
  if (!prompt_res.ok()) {
    send_error_json(client_fd, 400, "Bad Request", prompt_res.message(),
                    "invalid_request_error", "invalid_request");
    return;
  }

  const auto t_render_end = std::chrono::steady_clock::now();
  ttft_phases.render_ms =
      std::chrono::duration<double, std::milli>(t_render_end - t_parse_end).count();
  // Deploy #4.2 + Ticket 50: tag text inside message content stays text; assistant spans splice cached tokens.
  vision::VisionInput vision_input;
  if (pics.pictures.empty() && vids.videos.empty()) {
    gen_req.prompt_tokens = encode_prompt_with_caches(prompt_res.value(), false, false);
  } else {
    auto enc =
        encode_media_prompt(prompt_res.value(), pics.pictures, video_states, &vision_input.spans);
    if (!enc.ok()) {
      send_error_json(client_fd, 400, "Bad Request", enc.message(), "invalid_request_error",
                      "invalid_request");
      return;
    }
    gen_req.prompt_tokens = std::move(enc.value());
  }
  const uint64_t prompt_tok_count = gen_req.prompt_tokens.size();
  const auto t_tokenize_end = std::chrono::steady_clock::now();
  ttft_phases.tokenize_ms =
      std::chrono::duration<double, std::milli>(t_tokenize_end - t_render_end).count();
  std::string base_model_for_cap;
  uint32_t suffix_context_cap = 0u;
  if (model_named) {
    parse_model_context_suffix(model, &base_model_for_cap, &suffix_context_cap);
  }
  const uint32_t req_context_cap = combine_context_caps(suffix_context_cap, header_context_cap);
  const uint32_t effective_ctx_len =
      effective_request_context_cap(req_context_cap, config_.context_len);
  // Ticket 24 + T36: refuse an over-long prompt before the engine is touched, in the shape clients
  // recognise (OpenAI `context_length_exceeded`; Claude Code's message match triggers compaction).
  if (prompt_tok_count > effective_ctx_len) {
    overflow_rejections_.fetch_add(1, std::memory_order_relaxed);
    send_error_json(client_fd, 400, "Bad Request",
                    prompt_too_long_message(prompt_tok_count, effective_ctx_len),
                    "invalid_request_error", "context_length_exceeded", "messages");
    return;
  }
  if (!pics.pictures.empty() || !vids.videos.empty()) {
    if (const auto st = check_media_memory(pics.pictures, vids.videos, video_states); !st.ok()) {
      send_picture_error(client_fd, ErrorStyle::OpenAi, st, /*stream_committed=*/false);
      return;
    }
    held.count(pics.pictures, vids.videos);
  }
  const ThinkingBudgetPlan think_plan =
      plan_thinking_budget(gen_req.max_new_tokens, prompt_tok_count, effective_ctx_len,
                           config_.split_thinking, effort != ReasoningEffort::Off,
                           guard_vocab_.get(), tokenizer_, explicit_think_budget, effort,
                           has_explicit_effort);
  gen_req.max_new_tokens = think_plan.reserve_budget;
  const std::string cmpl_id = make_response_id("chatcmpl-");
  const uint64_t created = now_unix_seconds();

  // Ticket 24: a streaming request that waits (queue or prefill) longer than one keepalive interval is
  // committed and kept alive by a helper thread: head + role chunk first, then the same empty keepalive
  // chunk the decode loop uses. A request that is done sooner sends exactly what it always sent.
  std::optional<StreamKeepalive> stream_ka;
  if (stream) {
    JsonValue::Object role_delta;
    role_delta.emplace_back("role", JsonValue("assistant"));
    std::string head = sse_response_head(early_head_model(model_named, model));
    head += make_sse_chunk(cmpl_id, created, model, std::move(role_delta), nullptr, nullptr, nullptr);
    JsonValue::Object ka_delta;
    ka_delta.emplace_back("role", JsonValue("assistant"));
    ka_delta.emplace_back("content", JsonValue(""));
    std::string beat =
        make_sse_chunk(cmpl_id, created, model, std::move(ka_delta), nullptr, nullptr, nullptr);
    stream_ka.emplace(client_fd, std::chrono::milliseconds(config_.keepalive_interval_ms),
                      std::move(head), std::move(beat), &keepalive_streams_opened_,
                      &keepalive_frames_sent_);
  }
  // The one way a model swap, a queue wait and a prefill talk to a waiting stream: this helper (see
  // `ensure_model_locked`). There is no second writer on the socket.
  const std::function<bool()> finish_stream = [&stream_ka]() {
    return stream_ka ? stream_ka->finish() : false;
  };

  const bool parse_tools =
      !render_opts.tools.empty() && render_opts.tool_choice.mode != ToolChoiceMode::None;

  // Ticket 19: grammar guard for this request (dormant outside tool calls). Owned by the handler
  // so it outlives the decode loop; `gen_req.constraint` is a non-owning pointer.
  std::unique_ptr<ToolCallGuard> guard;
  std::unique_ptr<JsonSchemaConstraint> json_constraint;
  if (config_.tool_grammar_enabled && grammar_flag == GrammarFlag::On && parse_tools) {
    auto spec = std::make_shared<const ToolGrammarSpec>(
        ToolGrammarSpec::from_tools(render_opts.tools, render_opts.tool_choice));
    guard = std::make_unique<ToolCallGuard>(guard_vocab_, std::move(spec), &tokenizer_,
                                            effort != ReasoningEffort::Off,
                                            config_.split_thinking);
    gen_req.constraint = guard.get();
  } else if (use_json_schema_constraint) {
    const uint32_t stop_tok = gen_req.stop_tokens.empty()
                                  ? Qwen4Config::im_end_token_id
                                  : gen_req.stop_tokens[0];
    json_constraint = std::make_unique<JsonSchemaConstraint>(
        guard_vocab_, response_json_schema, stop_tok,
        effort != ReasoningEffort::Off, config_.split_thinking);
    gen_req.constraint = json_constraint.get();
  }
  const bool token_tags = guard != nullptr;
  std::unique_ptr<ForceCloseThinkConstraint> think_constraint;
  if (think_plan.arm_force_close) {
    think_constraint = std::make_unique<ForceCloseThinkConstraint>(
        gen_req.constraint, think_plan.think_open_id, think_plan.think_close_id,
        think_plan.newline_id, effort != ReasoningEffort::Off, config_.split_thinking,
        think_plan.force_close_budget, guard_vocab_.get());
    gen_req.constraint = think_constraint.get();
  }

  const auto assistant_role_toks = tokenizer_.encode("assistant", /*parse_special=*/false);
  const auto video_slot_tokens = video_slot_token_counts(prompt_res.value(), video_states);
  const auto extra_cc_tokens =
      resolve_mid_message_cc_token_offsets(tokenizer_, prompt_res.value(), pics.pictures,
                                           video_slot_tokens, vision_input.spans);
  const auto checkpoint_hints = extract_prefix_checkpoint_hints(
      gen_req.prompt_tokens, assistant_role_toks,
      prompt_res.value().cache_control_im_end_ordinals, extra_cc_tokens, nullptr,
      prompt_res.value().effort_turn);

  note_activity();
  // Ticket 40: coalesce simultaneous cold long-prefix arrivals behind the earliest active prefiller
  // BEFORE scheduler gate/slot admission so followers fork the warm slot and max_active never deadlocks.
  // V07 + 11e: requests with pictures/videos stay out: it compares tokens only, and those are equal
  // for two different pictures/videos of one size.
  const bool has_pictures = !vision_input.empty();
  InflightPrefixGuard inflight_guard(this, client_fd,
                                     has_pictures ? nullptr : &gen_req.prompt_tokens);
  if (!inflight_guard.enter(model_named, model)) {
    return;
  }
  // Ticket 32b: admission (FIFO), the model check (a request naming another registered model drains
  // the engine and swaps, ticket 31), then the prompt read chunk by chunk, other requests' turns in
  // between. A request that queued and was abandoned (client timeout, Esc, retry) leaves without work.
  PicturePlace place(*this, client_fd);
  if (has_pictures && !place.enter(pics.pictures, video_states)) return;
  EngineSeq seq(this, client_fd);
  // Ticket 31: decided once admitted, so the answer is about the model that is loaded NOW (it may have
  // changed while this request queued). Only a name the client really sent is passed on: the parse-time
  // default is stale once an earlier request has swapped while this one queued.
  if (!seq.admit(model_named ? model : std::string(), ErrorStyle::OpenAi, finish_stream,
                 header_context_cap)) {
    return;
  }
  if (has_pictures) {
    // Encoded before the engine has anything to do with this request; other requests take turns.
    const auto st =
        encode_media(seq, prompt_res.value(), pics.pictures, vids.videos, video_states, &vision_input);
    held.count(pics.pictures, vids.videos);
    place.leave();
    if (!st.ok()) {
      const bool committed = stream_ka ? stream_ka->finish() : false;
      send_picture_error(client_fd, ErrorStyle::OpenAi, st, committed);
      return;
    }
  }
  const auto key_spans = vision::to_key_spans(vision_input.spans);
  // Classified after any swap so it sees every earlier request's recorded sequence.
  const PrefixMatch pmatch = prefix_tracker_->classify(gen_req.prompt_tokens, key_spans);
  auto t_pp_start = std::chrono::steady_clock::now();
  bool client_gone = false;
  auto prefill_res = seq.prefill(gen_req.prompt_tokens, checkpoint_hints, gen_req.max_new_tokens,
                                 &client_gone, has_pictures ? &vision_input : nullptr);
  auto t_pp_end = std::chrono::steady_clock::now();
  inflight_guard.finish(prefill_res.ok() && !client_gone);
  // The helper thread is joined before this handler writes another byte: one writer on the socket.
  const bool stream_committed = stream_ka ? stream_ka->finish() : false;
  if (client_gone) return;
  if (!prefill_res.ok()) {
    seq.release_turn();
    if (stream_committed) {
      send_openai_stream_error(client_fd, prefill_res.message(), "prefill_failed");
    } else {
      send_error_json(client_fd, 500, "Internal Server Error", prefill_res.message(),
                      "server_error", "prefill_failed");
    }
    return;
  }
  // Destroyed before `seq`: runs after the final response bytes on every exit path.
  RequestCompleteGuard complete_guard(this, &seq);
  std::vector<uint32_t> generated_ids;  // outlives `prefix_guard`
  PrefixRecordGuard prefix_guard(this, &gen_req.prompt_tokens, &generated_ids, pmatch, key_spans);
  prefix_guard.set_cached(
      (!seq.failed() && seq.holding())
          ? std::min<uint64_t>(engine_->stats().cached_prompt_tokens, prompt_tok_count)
          : 0u);
  ttft_phases.queue_wait_ms =
      std::chrono::duration<double, std::milli>(t_pp_start - t_tokenize_end).count() +
      seq.last_queue_wait_ms();
  ttft_phases.bind_ms = seq.last_bind_ms();
  ttft_phases.prefill_ms = seq.last_prefill_ms();
  // Ticket 02 (v1.6): release the scheduler turn before writing response bytes / detokenizing.
  seq.release_turn();

  if (stream && !stream_committed) {
    if (!send_all(client_fd, sse_response_head(models_->active_name()))) return;

    JsonValue::Object role_delta;
    role_delta.emplace_back("role", JsonValue("assistant"));
    if (!send_all(client_fd, make_sse_chunk(cmpl_id, created, model,
                                            std::move(role_delta), nullptr, nullptr,
                                            nullptr))) {
      return;
    }
  }

  StreamingDetokenizer detok(tokenizer_, /*skip_special_tokens=*/true);
  ToolCallStreamParser parser(effort != ReasoningEffort::Off, config_.split_thinking,
                              parse_tools, "call_",
                              build_tool_param_types(render_opts.tools), token_tags);
  StopStringFilter stop_filter(custom_stops);

  std::string total_reasoning;
  std::string total_content;
  std::vector<ParsedToolCall> total_tool_calls;
  uint64_t completion_tok_count = 0;
  std::string finish_reason = "length";
  bool stopped_by_string = false;
  bool send_failed = false;

  auto last_sse_send = std::chrono::steady_clock::now();
  const auto keepalive_interval = std::chrono::milliseconds(config_.keepalive_interval_ms);
  // Ticket 02 (v1.6): SSE payloads are formatted in-memory while the decode loop holds the
  // scheduler turn; the blocking socket writes happen after release_turn().
  std::string sse_buf;
  auto flush_sse = [&]() -> bool {
    if (sse_buf.empty()) return true;
    if (!send_all(client_fd, sse_buf)) {
      sse_buf.clear();
      send_failed = true;
      return false;
    }
    sse_buf.clear();
    last_sse_send = std::chrono::steady_clock::now();
    return true;
  };
  auto emit_strings = [&](std::string_view reasoning, std::string_view content) {
    if (reasoning.empty() && content.empty()) return true;
    total_reasoning.append(reasoning);
    total_content.append(content);
    if (stream) {
      JsonValue::Object delta;
      if (!reasoning.empty()) {
        delta.emplace_back("reasoning_content", JsonValue(reasoning));
      }
      if (!content.empty()) {
        delta.emplace_back("content", JsonValue(content));
      }
      sse_buf.append(make_sse_chunk(cmpl_id, created, model, std::move(delta), nullptr, nullptr,
                                    nullptr));
      last_sse_send = std::chrono::steady_clock::now();
    }
    return true;
  };

  bool streaming_tool_open = false;
  size_t streaming_tool_index = 0;
  auto emit_tool_calls = [&](const ToolStreamEvent& ev, std::vector<ParsedToolCall>& calls) {
    if (!ev.tool_events.empty()) {
      for (const auto& item : ev.tool_events) {
        if (item.kind == ToolDeltaItem::Kind::Start) {
          if (stream) {
            JsonValue::Object fn_obj;
            fn_obj.emplace_back("name", JsonValue(item.call_name));
            fn_obj.emplace_back("arguments", JsonValue(""));

            JsonValue::Object tc_obj;
            tc_obj.emplace_back("index", JsonValue(static_cast<uint64_t>(item.call_index)));
            tc_obj.emplace_back("id", JsonValue(item.call_id));
            tc_obj.emplace_back("type", JsonValue("function"));
            tc_obj.emplace_back("function", JsonValue(std::move(fn_obj)));

            JsonValue::Array arr;
            arr.emplace_back(std::move(tc_obj));
            JsonValue::Object delta;
            delta.emplace_back("tool_calls", JsonValue(std::move(arr)));
            sse_buf.append(make_sse_chunk(cmpl_id, created, model, std::move(delta), nullptr,
                                          nullptr, nullptr));
            streaming_tool_open = true;
            streaming_tool_index = item.call_index;
            last_sse_send = std::chrono::steady_clock::now();
          }
        } else if (item.kind == ToolDeltaItem::Kind::ArgsDelta) {
          if (stream && !item.args_delta.empty() && streaming_tool_open) {
            JsonValue::Object fn_obj;
            fn_obj.emplace_back("arguments", JsonValue(item.args_delta));
            JsonValue::Object tc_obj;
            tc_obj.emplace_back("index", JsonValue(static_cast<uint64_t>(item.call_index)));
            tc_obj.emplace_back("function", JsonValue(std::move(fn_obj)));
            JsonValue::Array arr;
            arr.emplace_back(std::move(tc_obj));
            JsonValue::Object delta;
            delta.emplace_back("tool_calls", JsonValue(std::move(arr)));
            sse_buf.append(make_sse_chunk(cmpl_id, created, model, std::move(delta), nullptr,
                                          nullptr, nullptr));
            last_sse_send = std::chrono::steady_clock::now();
          }
        } else if (item.kind == ToolDeltaItem::Kind::Finish) {
          if (item.has_call) {
            if (stream && (!streaming_tool_open || streaming_tool_index != item.call.index)) {
              JsonValue::Object fn_obj;
              fn_obj.emplace_back("name", JsonValue(item.call.name));
              fn_obj.emplace_back("arguments", JsonValue(item.call.arguments_json));

              JsonValue::Object tc_obj;
              tc_obj.emplace_back("index", JsonValue(static_cast<uint64_t>(item.call.index)));
              tc_obj.emplace_back("id", JsonValue(item.call.id));
              tc_obj.emplace_back("type", JsonValue("function"));
              tc_obj.emplace_back("function", JsonValue(std::move(fn_obj)));

              JsonValue::Array arr;
              arr.emplace_back(std::move(tc_obj));
              JsonValue::Object delta;
              delta.emplace_back("tool_calls", JsonValue(std::move(arr)));
              sse_buf.append(make_sse_chunk(cmpl_id, created, model, std::move(delta), nullptr,
                                            nullptr, nullptr));
              last_sse_send = std::chrono::steady_clock::now();
            }
            total_tool_calls.push_back(item.call);
          }
          streaming_tool_open = false;
        }
      }
      return true;
    }
    if (calls.empty()) return true;
    for (auto& tc : calls) {
      if (stream && !streaming_tool_open) {
        JsonValue::Object fn_obj;
        fn_obj.emplace_back("name", JsonValue(tc.name));
        fn_obj.emplace_back("arguments", JsonValue(tc.arguments_json));

        JsonValue::Object tc_obj;
        tc_obj.emplace_back("index", JsonValue(static_cast<uint64_t>(tc.index)));
        tc_obj.emplace_back("id", JsonValue(tc.id));
        tc_obj.emplace_back("type", JsonValue("function"));
        tc_obj.emplace_back("function", JsonValue(std::move(fn_obj)));

        JsonValue::Array arr;
        arr.emplace_back(std::move(tc_obj));

        JsonValue::Object delta;
        delta.emplace_back("tool_calls", JsonValue(std::move(arr)));
        sse_buf.append(make_sse_chunk(cmpl_id, created, model, std::move(delta), nullptr, nullptr,
                                      nullptr));
        last_sse_send = std::chrono::steady_clock::now();
      }
      streaming_tool_open = false;
      total_tool_calls.push_back(std::move(tc));
    }
    return true;
  };

  EmptyAnswerRescue rescue(this, client_fd, seq, complete_guard, gen_req, render_opts, checkpoint_hints,
                           think_plan, vision_input);
  auto process_event = [&](ToolStreamEvent&& ev) {
    rescue.trim_after_drop(ev.content);
    std::string content_to_emit;
    if (!ev.content.empty()) {
      auto sr = stop_filter.push(ev.content);
      content_to_emit = std::move(sr.emit);
      if (sr.stopped) {
        stopped_by_string = true;
        finish_reason = "stop";
      }
    }
    if (!emit_strings(ev.reasoning_content, content_to_emit)) return false;
    if (!stopped_by_string && !emit_tool_calls(ev, ev.tool_calls)) return false;
    return true;
  };

  // Ticket 32b: while this request waits for its turn between decode steps, the stream stays alive
  // (same keepalive chunk as below) and a client that left is noticed within ~0.1 s.
  auto decode_tick = [&]() -> bool {
    if (stop_requested_.load() || client_disconnected(client_fd)) return false;
    if (stream && config_.keepalive_interval_ms > 0u) {
      auto now = std::chrono::steady_clock::now();
      if (now - last_sse_send >= keepalive_interval) {
        JsonValue::Object ka_delta;
        ka_delta.emplace_back("role", JsonValue("assistant"));
        ka_delta.emplace_back("content", JsonValue(""));
        if (!send_all(client_fd, make_sse_chunk(cmpl_id, created, model, std::move(ka_delta), nullptr,
                                                nullptr, nullptr))) {
          send_failed = true;
          return false;
        }
        last_sse_send = now;
      }
    }
    return true;
  };

  auto t_tg_start = std::chrono::steady_clock::now();
  auto t_first_tok = t_pp_end;
  bool got_first_tok = false;
  uint32_t visible_tok_count = 0u;
  ThinkImStartGuard im_start_guard(gen_req.stop_tokens, parser.in_thinking());
  auto flush_tail = [&]() -> bool {
    if (!stopped_by_string) {
      std::string tail_utf8 = detok.flush();
      if (!tail_utf8.empty()) {
        if (!process_event(parser.push(tail_utf8))) return false;
      }
    }
    if (!stopped_by_string) {
      if (!process_event(parser.flush())) return false;
    }
    if (!stopped_by_string) {
      std::string rem = stop_filter.flush();
      if (!emit_strings({}, rem)) return false;
    }
    return flush_sse();
  };
  bool ended_on_stop_token = false;
  std::vector<uint32_t> burst_tokens;
  bool loop_done = false;
  for (uint32_t step = 0; step < gen_req.max_new_tokens && !loop_done;) {
    if (stop_requested_.load() || client_disconnected(client_fd)) {
      return;
    }
    // Ticket 02 (v1.6): drain the full verified MTP burst while holding the scheduler turn. Every
    // token is formatted into sse_buf (never a socket write under the turn); the turn is released
    // only at a clean burst boundary and flush_sse() writes outside the engine turn.
    for (;;) {
      if (stop_requested_.load() || client_disconnected(client_fd)) {
        return;
      }
      if (step >= gen_req.max_new_tokens) {
        loop_done = true;
        break;
      }
      bool decode_gone = false;
      auto burst_res = seq.decode_burst(gen_req, decode_tick, &decode_gone, &burst_tokens);
      if (decode_gone) return;
      if (!burst_res.ok()) {
        seq.release_turn();
        if (!stream) {
          send_error_json(client_fd, 500, "Internal Server Error", burst_res.message(),
                          "server_error", "decode_failed");
        } else {
          send_openai_stream_error(client_fd, burst_res.message(), "decode_failed");
        }
        return;
      }
      if (!got_first_tok) {
        t_first_tok = std::chrono::steady_clock::now();
        got_first_tok = true;
      }
      for (uint32_t tok_id : burst_tokens) {
        if (step >= gen_req.max_new_tokens) {
          loop_done = true;
          break;
        }
        ++step;
        const bool was_in_think = parser.in_thinking();
        const uint32_t quoted_closes = parser.quoted_think_closes();
        // v1.9 T01 + v2.0 T07: a literal `<|im_start|>` inside thinking is text, also while a
        // possibly quoted `</think>` is still undecided (that used to end the reply right there).
        const bool im_start_is_text = parser.in_thinking();
        if (im_start_guard.is_stop(im_start_is_text, tok_id)) {
          finish_reason = "stop";
          if (tok_id == Qwen4Config::im_end_token_id) generated_ids.push_back(tok_id);
          ended_on_stop_token = true;
          loop_done = true;
          break;
        }
        ++completion_tok_count;
        generated_ids.push_back(tok_id);

        StreamTag tag{};
        if (rescue.drop_stray_close(tok_id, parser)) {
          // For the parser it is a control token without text, as for the tool guard.
          if (!process_event(parser.push_control({}))) return;
        } else if (token_tags && tag_for_token(guard_vocab_->tags(), tok_id, &tag)) {
          if (!process_event(parser.push_tag(tag))) return;
        } else if (im_start_guard.is_suppressed(im_start_is_text, tok_id)) {
          if (!im_start_guard.emit_suppressed(tok_id, tokenizer_, detok, parser, process_event)) {
            return;
          }
        } else {
          std::string utf8_delta = detok.push_token(tok_id);
          if (guard_vocab_ && guard_vocab_->control(tok_id) &&
              !tag_for_token(guard_vocab_->tags(), tok_id, &tag)) {
            if (!process_event(parser.push_control(utf8_delta))) return;
          } else if (!utf8_delta.empty() && !process_event(parser.push(utf8_delta))) {
            return;
          }
        }
        const bool now_in_think = parser.in_thinking();
        if (now_in_think != was_in_think) {
          im_start_guard.sync(now_in_think);
        }
        if (think_constraint && was_in_think && !now_in_think) {
          think_constraint->notify_closed_by_text();
        } else if (think_constraint && parser.quoted_think_closes() != quoted_closes) {
          think_constraint->notify_close_was_quoted();
        }
        if (think_plan.use_visible_floor && !was_in_think && !now_in_think) {
          ++visible_tok_count;
        }
        if (stream) {
          auto now = std::chrono::steady_clock::now();
          if (now - last_sse_send >= keepalive_interval) {
            JsonValue::Object ka_delta;
            ka_delta.emplace_back("role", JsonValue("assistant"));
            ka_delta.emplace_back("content", JsonValue(""));
            sse_buf.append(make_sse_chunk(cmpl_id, created, model, std::move(ka_delta), nullptr,
                                          nullptr, nullptr));
            last_sse_send = now;
          }
        }
        if (stopped_by_string) {
          loop_done = true;
          break;
        }
        if (think_plan.use_visible_floor && visible_tok_count >= think_plan.visible_cap) {
          loop_done = true;
          break;
        }
        if (step >= gen_req.max_new_tokens) {
          loop_done = true;
          break;
        }
      }
      // More verified tokens are still buffered for this sequence: keep the burst atomic.
      if (!loop_done && seq.holding() && seq.has_pending_burst()) continue;
      break;
    }
    // Stopping mid-burst: discard + rewind the unconsumed verified tail via on_request_complete
    // BEFORE releasing the turn (last_verify_ must still describe this request's verify step).
    if (loop_done && seq.holding() && seq.has_pending_burst()) {
      complete_guard.run_now();
    }
    seq.release_turn();
    if (!flush_sse()) return;
    // v2.0 T07: the reply ended on a stop token with nothing to show. Judge it by the parser's final
    // verdict and go on once, outside thinking (see EmptyAnswerRescue).
    if (std::exchange(ended_on_stop_token, false) &&
        EmptyAnswerRescue::is_empty(total_content, parser)) {
      if (!flush_tail()) return;
      if (stopped_by_string || !EmptyAnswerRescue::is_empty(total_content, parser)) break;
      std::string beat;
      if (stream) {
        JsonValue::Object ka_delta;
        ka_delta.emplace_back("role", JsonValue("assistant"));
        ka_delta.emplace_back("content", JsonValue(""));
        beat = make_sse_chunk(cmpl_id, created, model, std::move(ka_delta), nullptr, nullptr, nullptr);
      }
      const auto outcome = rescue.run(
          parser.in_thinking(),
          {guard.get(), json_constraint.get(), &response_json_schema, think_constraint.get()},
          std::move(beat), generated_ids, completion_tok_count);
      if (outcome == EmptyAnswerRescue::Outcome::ClientGone) return;
      if (outcome == EmptyAnswerRescue::Outcome::Ended) break;
      parser = ToolCallStreamParser(/*starts_in_think=*/false, config_.split_thinking,
                                    parse_tools, "call_",
                                    build_tool_param_types(render_opts.tools), token_tags);
      im_start_guard.sync(/*in_think=*/false);
      finish_reason = "length";
      step = static_cast<uint32_t>(completion_tok_count);
      last_sse_send = std::chrono::steady_clock::now();
      loop_done = false;
    }
  }
  auto t_tg_end = std::chrono::steady_clock::now();

  if (!flush_tail()) return;
  rescue.log_if_still_empty(total_content, parser);
  if (send_failed) return;
  log_guard_refusals(guard.get());
  if (rescue.tokens_match_the_text()) {
    record_assistant_turn_tokens(total_reasoning, total_content, total_tool_calls, generated_ids,
                                 /*started_with_think_open=*/effort != ReasoningEffort::Off,
                                 /*started_with_think_closed=*/effort == ReasoningEffort::Off);
  }

  if (!total_tool_calls.empty()) {
    finish_reason = "tool_calls";
  }

  // Ticket 32d review fix: acquire the turn (and activate this request's engine context) before
  // reading `engine_->stats()` — after a batched decode step `seq.holding()` is false and `cur_`
  // may belong to another request or `&idle_ctx_`.
  seq.finish_turn();
  EngineStats estats = (!seq.failed() && seq.holding()) ? engine_->stats() : EngineStats{};
  rescue.restore_prompt_stats(estats);
  double pp_secs = std::chrono::duration<double>(t_pp_end - t_pp_start).count();
  double tg_secs = std::chrono::duration<double>(t_tg_end - t_tg_start).count();
  const uint64_t cached_tok_count =
      std::min<uint64_t>(estats.cached_prompt_tokens, prompt_tok_count);
  const double ttft_ms =
      std::chrono::duration<double, std::milli>(t_first_tok - t_req_start).count();
  ttft_phases.first_token_ms = got_first_tok
      ? std::chrono::duration<double, std::milli>(t_first_tok - t_pp_end).count()
      : 0.0;
  double pp_tok_s = 0.0;
  double tg_tok_s = 0.0;
  record_last_request_stats(ttft_ms, pp_secs, tg_secs, prompt_tok_count, cached_tok_count,
                            completion_tok_count, estats, &pp_tok_s, &tg_tok_s, &ttft_phases);
  seq.release_turn();  // never hold the turn across final response writes

  JsonValue::Object prompt_details;
  prompt_details.emplace_back("cached_tokens", JsonValue(cached_tok_count));

  JsonValue::Object usage_obj;
  usage_obj.emplace_back("prompt_tokens", JsonValue(prompt_tok_count));
  usage_obj.emplace_back("completion_tokens", JsonValue(completion_tok_count));
  usage_obj.emplace_back("total_tokens",
                         JsonValue(prompt_tok_count + completion_tok_count));
  usage_obj.emplace_back("prompt_cache_hit_tokens", JsonValue(cached_tok_count));
  usage_obj.emplace_back("prompt_cache_miss_tokens",
                         JsonValue(prompt_tok_count - cached_tok_count));
  usage_obj.emplace_back("prompt_tokens_details", JsonValue(std::move(prompt_details)));
  JsonValue usage_val(std::move(usage_obj));

  JsonValue::Object timings_obj;
  timings_obj.emplace_back("ttft_ms", JsonValue(ttft_ms));
  timings_obj.emplace_back("parse_ms", JsonValue(ttft_phases.parse_ms));
  timings_obj.emplace_back("render_ms", JsonValue(ttft_phases.render_ms));
  timings_obj.emplace_back("tokenize_ms", JsonValue(ttft_phases.tokenize_ms));
  timings_obj.emplace_back("queue_wait_ms", JsonValue(ttft_phases.queue_wait_ms));
  timings_obj.emplace_back("bind_ms", JsonValue(ttft_phases.bind_ms));
  timings_obj.emplace_back("prefill_ms", JsonValue(ttft_phases.prefill_ms));
  timings_obj.emplace_back("first_token_ms", JsonValue(ttft_phases.first_token_ms));
  timings_obj.emplace_back("pp_tok_s", JsonValue(pp_tok_s));
  timings_obj.emplace_back("tg_tok_s", JsonValue(tg_tok_s));
  timings_obj.emplace_back("mtp_accept_rate", JsonValue(estats.mtp_accept_rate));
  timings_obj.emplace_back("cached_prompt_tokens", JsonValue(cached_tok_count));
  timings_obj.emplace_back("ssd_cached_tokens",
                           JsonValue(std::min<uint64_t>(estats.ssd.cached_tokens, cached_tok_count)));
  timings_obj.emplace_back("lookup_proposals", JsonValue(estats.lookup_proposals));
  timings_obj.emplace_back("lookup_accepted", JsonValue(estats.lookup_accepted));
  timings_obj.emplace_back("lookup_hit_rate", JsonValue(estats.lookup_hit_rate));
  timings_obj.emplace_back("lookup_work_ms", JsonValue(estats.lookup_work_ms));
  timings_obj.emplace_back("prefix_match_reason", JsonValue(match_end_name(pmatch.reason)));
  timings_obj.emplace_back("prefix_match_tokens", JsonValue(static_cast<uint64_t>(pmatch.matched_tokens)));
  JsonValue timings_val(std::move(timings_obj));

  if (stream) {
    send_all(client_fd, make_sse_chunk(cmpl_id, created, model, JsonValue::Object{},
                                       finish_reason.c_str(), &usage_val, &timings_val));
    send_all(client_fd, "data: [DONE]\n\n");
    return;
  }

  JsonValue::Object msg_obj;
  msg_obj.emplace_back("role", JsonValue("assistant"));
  if (!total_tool_calls.empty() && trim_ws(total_content).empty()) {
    msg_obj.emplace_back("content", JsonValue(nullptr));
  } else {
    msg_obj.emplace_back("content", JsonValue(total_content));
  }
  if (!total_reasoning.empty()) {
    msg_obj.emplace_back("reasoning_content", JsonValue(total_reasoning));
  }
  if (!total_tool_calls.empty()) {
    JsonValue::Array tc_arr;
    for (const auto& tc : total_tool_calls) {
      JsonValue::Object fn_obj;
      fn_obj.emplace_back("name", JsonValue(tc.name));
      fn_obj.emplace_back("arguments", JsonValue(tc.arguments_json));
      JsonValue::Object tc_obj;
      tc_obj.emplace_back("id", JsonValue(tc.id));
      tc_obj.emplace_back("type", JsonValue("function"));
      tc_obj.emplace_back("function", JsonValue(std::move(fn_obj)));
      tc_arr.emplace_back(std::move(tc_obj));
    }
    msg_obj.emplace_back("tool_calls", JsonValue(std::move(tc_arr)));
  }

  JsonValue::Object choice0;
  choice0.emplace_back("index", JsonValue(0));
  choice0.emplace_back("message", JsonValue(std::move(msg_obj)));
  choice0.emplace_back("finish_reason", JsonValue(finish_reason));

  JsonValue::Array choices;
  choices.emplace_back(std::move(choice0));

  JsonValue::Object resp;
  resp.emplace_back("id", JsonValue(cmpl_id));
  resp.emplace_back("object", JsonValue("chat.completion"));
  resp.emplace_back("created", JsonValue(created));
  resp.emplace_back("model", JsonValue(model));
  resp.emplace_back("choices", JsonValue(std::move(choices)));
  resp.emplace_back("usage", std::move(usage_val));
  resp.emplace_back("timings", std::move(timings_val));

  // The engine lock is still held, so the loaded model is the one that produced this answer.
  send_json_response(client_fd, 200, "OK", JsonValue(std::move(resp)).dump(),
                     models_->active_name());
}

namespace {

struct ParsedAnthropicRequest {
  std::string model;
  bool model_named = false;  // the client sent a non-empty `model` (else `model` is the parse-time default)
  std::vector<ChatMessage> messages;
  RenderOptions render_opts;
  GenerationRequest gen_req;
  std::vector<std::string> stop_sequences;
  bool stream = false;
  bool tool_grammar = true;  // ticket 19: per-request grammar opt-out
  bool has_cache_control = false;
  bool has_explicit_effort = false;
  uint32_t explicit_think_budget = 0u;
};

bool has_block_cache_control(const JsonValue& val) noexcept {
  if (val.is_object()) {
    const auto* cc = val.find("cache_control");
    return cc != nullptr && !cc->is_null();
  }
  if (val.is_array()) {
    for (const auto& blk : val.as_array()) {
      if (blk.is_object()) {
        const auto* cc = blk.find("cache_control");
        if (cc != nullptr && !cc->is_null()) return true;
      }
    }
  }
  return false;
}

Result<std::string> extract_anthropic_text_blocks(
    const JsonValue& val, bool is_system = false,
    std::vector<size_t>* cc_offsets_out = nullptr, const MediaTarget& target = {},
    std::vector<size_t>* part_offsets_out = nullptr) {
  if (val.is_string()) {
    if (is_system) {
      return Result<std::string>::Ok(std::string(strip_cc_billing_header(val.as_string())));
    }
    return Result<std::string>::Ok(val.as_string());
  }
  if (val.is_array()) {
    std::string combined;
    size_t next_index = 0;
    for (const auto& blk : val.as_array()) {
      const size_t index = next_index++;
      if (blk.is_string()) {
        std::string_view piece = blk.as_string();
        if (is_system && combined.empty()) piece = strip_cc_billing_header(piece);
        if (!piece.empty() && !combined.empty() && part_offsets_out != nullptr) {
          part_offsets_out->push_back(combined.size());
        }
        combined.append(piece);
        continue;
      }
      if (!blk.is_object()) {
        return Result<std::string>::Err(ErrorCode::INVALID_ARGUMENT,
                                        "Content block must be an object");
      }
      target.take(blk, index, combined.size());
      const auto* btype = blk.find("type");
      if (btype && btype->is_string() && btype->as_string() == "text") {
        if (const auto* txt = blk.find("text"); txt && txt->is_string()) {
          std::string_view piece = txt->as_string();
          if (is_system && combined.empty()) piece = strip_cc_billing_header(piece);
          if (!piece.empty() && !combined.empty() && part_offsets_out != nullptr) {
            part_offsets_out->push_back(combined.size());
          }
          combined.append(piece);
        }
        if (cc_offsets_out && has_block_cache_control(blk) && !combined.empty()) {
          cc_offsets_out->push_back(combined.size());
        }
      }
    }
    return Result<std::string>::Ok(std::move(combined));
  }
  return Result<std::string>::Err(ErrorCode::INVALID_ARGUMENT,
                                  "Expected string or array of content blocks");
}

Result<ParsedAnthropicRequest> parse_anthropic_request(
    const JsonValue& root, const std::string& default_model,
    const std::vector<uint32_t>& stop_tokens, PictureSink& pics, VideoSink& vids) {
  ParsedAnthropicRequest out;
  out.model = default_model;
  out.gen_req.stop_tokens = stop_tokens;
  out.gen_req.max_new_tokens = 32768;

  if (const auto* m = root.find("model"); m && !m->is_null()) {
    if (!m->is_string()) {
      return Result<ParsedAnthropicRequest>::Err(ErrorCode::INVALID_ARGUMENT,
                                                 "`model` must be a string");
    }
    if (!m->as_string().empty()) {
      out.model = m->as_string();
      out.model_named = true;
    }
  }

  // `system`: string or array of `{type: "text", text: "...", cache_control?: ...}`
  if (const auto* sys = root.find("system"); sys && !sys->is_null()) {
    std::vector<size_t> sys_cc_offs;
    std::vector<PictureSlot> sys_pictures;
    std::vector<VideoSlot> sys_videos;
    std::vector<uint8_t> sys_order;
    std::vector<size_t> sys_part_offs;
    auto sres = extract_anthropic_text_blocks(
        *sys, /*is_system=*/true, &sys_cc_offs,
        {&pics, &sys_pictures, &vids, &sys_videos, &sys_order, /*allowed=*/false, "system"},
        &sys_part_offs);
    if (!sres.ok()) {
      return Result<ParsedAnthropicRequest>::Err(ErrorCode::INVALID_ARGUMENT,
                                                 "`system` must be a string or text block array");
    }
    if (!sres.value().empty() || !sys_pictures.empty() || !sys_videos.empty()) {
      ChatMessage sm;
      sm.pictures = std::move(sys_pictures);
      sm.videos = std::move(sys_videos);
      sm.media_order = std::move(sys_order);
      sm.role = "system";
      sm.content = std::move(sres.value());
      sm.content_cache_control_offsets = std::move(sys_cc_offs);
      sm.content_part_offsets = std::move(sys_part_offs);
      if (has_block_cache_control(*sys)) {
        sm.cache_control = true;
        out.has_cache_control = true;
      }
      out.messages.push_back(std::move(sm));
    }
  }

  // `messages`
  const auto* msgs_val = root.find("messages");
  if (!msgs_val || !msgs_val->is_array() || msgs_val->as_array().empty()) {
    return Result<ParsedAnthropicRequest>::Err(ErrorCode::INVALID_ARGUMENT,
                                               "`messages` must be a non-empty array");
  }
  size_t next_msg = 0;
  for (const auto& item : msgs_val->as_array()) {
    const size_t msg_index = next_msg++;
    if (!item.is_object()) {
      return Result<ParsedAnthropicRequest>::Err(ErrorCode::INVALID_ARGUMENT,
                                                 "Each entry in `messages` must be an object");
    }
    const auto* r = item.find("role");
    if (!r || !r->is_string()) {
      return Result<ParsedAnthropicRequest>::Err(ErrorCode::INVALID_ARGUMENT,
                                                 "Message missing string `role`");
    }
    const std::string& role = r->as_string();
    const auto* content_val = item.find("content");
    if (!content_val || content_val->is_null()) {
      ChatMessage cm;
      cm.role = role;
      out.messages.push_back(std::move(cm));
      continue;
    }
    if (content_val->is_string()) {
      const bool is_sys_msg = (role == "system" || role == "developer");
      std::string text = is_sys_msg
                             ? std::string(strip_cc_billing_header(content_val->as_string()))
                             : content_val->as_string();
      if (is_sys_msg && !content_val->as_string().empty() && text.empty()) {
        continue;
      }
      ChatMessage cm;
      cm.role = is_sys_msg ? std::string("system") : role;
      cm.content = std::move(text);
      if (has_block_cache_control(item)) {
        cm.cache_control = true;
        out.has_cache_control = true;
      }
      out.messages.push_back(std::move(cm));
      continue;
    }
    if (!content_val->is_array()) {
      return Result<ParsedAnthropicRequest>::Err(
          ErrorCode::INVALID_ARGUMENT,
          "Message `content` must be a string or array of blocks");
    }

    const std::string where = "messages[" + std::to_string(msg_index) + "].content";
    size_t next_blk = 0;
    if (role == "assistant") {
      ChatMessage am;
      const MediaTarget no_media{&pics, &am.pictures, &vids, &am.videos, &am.media_order,
                                 /*allowed=*/false, where};
      am.role = "assistant";
      am.cache_control = has_block_cache_control(item) || has_block_cache_control(*content_val);
      if (am.cache_control) out.has_cache_control = true;
      for (const auto& blk : content_val->as_array()) {
        const size_t blk_index = next_blk++;
        if (!blk.is_object()) continue;
        no_media.take(blk, blk_index, am.content.size());
        const auto* btype = blk.find("type");
        if (!btype || !btype->is_string()) continue;
        const std::string& bt = btype->as_string();
        if (bt == "text") {
          if (const auto* txt = blk.find("text"); txt && txt->is_string()) {
            const std::string& piece = txt->as_string();
            if (!piece.empty() && !am.content.empty()) {
              am.content_part_offsets.push_back(am.content.size());
            }
            am.content += piece;
          }
        } else if (bt == "thinking") {
          if (const auto* th = blk.find("thinking"); th && th->is_string()) {
            am.reasoning_content += th->as_string();
          }
        } else if (bt == "tool_use") {
          ToolCall tc;
          if (const auto* idv = blk.find("id"); idv && idv->is_string()) {
            tc.id = idv->as_string();
          }
          if (const auto* nm = blk.find("name"); nm && nm->is_string()) {
            tc.name = nm->as_string();
          }
          if (const auto* inp = blk.find("input")) {
            if (inp->is_object()) {
              tc.arguments_json = tool_arguments_json(*inp);
            } else if (inp->is_string()) {
              tc.arguments_json = inp->as_string();
            }
          }
          if (!tc.name.empty()) {
            am.tool_calls.push_back(std::move(tc));
          }
        }
      }
      out.messages.push_back(std::move(am));
    } else if (role == "user") {
      std::string user_text;
      std::vector<PictureSlot> user_pictures;
      std::vector<VideoSlot> user_videos;
      std::vector<uint8_t> user_order;
      const MediaTarget user_target{&pics, &user_pictures, &vids, &user_videos, &user_order,
                                    /*allowed=*/true, where};
      std::vector<size_t> user_cc_offs;
      std::vector<size_t> user_part_offs;
      bool user_cc = has_block_cache_control(item);
      for (const auto& blk : content_val->as_array()) {
        const size_t blk_index = next_blk++;
        if (!blk.is_object()) continue;
        user_target.take(blk, blk_index, user_text.size());
        const auto* btype = blk.find("type");
        if (!btype || !btype->is_string()) continue;
        const std::string& bt = btype->as_string();
        const bool blk_cc = has_block_cache_control(blk);
        if (bt == "tool_result") {
          ChatMessage tm;
          tm.role = "tool";
          tm.cache_control = blk_cc;
          if (blk_cc) out.has_cache_control = true;
          if (const auto* tuid = blk.find("tool_use_id"); tuid && tuid->is_string()) {
            tm.tool_call_id = tuid->as_string();
          }
          if (const auto* tc = blk.find("content"); tc && !tc->is_null()) {
            auto tres = extract_anthropic_text_blocks(
                *tc, /*is_system=*/false, nullptr,
                {&pics, &tm.pictures, &vids, &tm.videos, &tm.media_order, /*allowed=*/true,
                 where + "[" + std::to_string(blk_index) + "].content"},
                &tm.content_part_offsets);
            if (!tres.ok()) {
              return Result<ParsedAnthropicRequest>::Err(ErrorCode::INVALID_ARGUMENT,
                                                         "Invalid `tool_result.content`");
            }
            tm.content = std::move(tres.value());
          }
          out.messages.push_back(std::move(tm));
        } else if (bt == "text") {
          if (const auto* txt = blk.find("text"); txt && txt->is_string()) {
            const std::string& piece = txt->as_string();
            if (!piece.empty() && !user_text.empty()) {
              user_part_offs.push_back(user_text.size());
            }
            user_text += piece;
          }
          if (blk_cc) {
            user_cc = true;
            if (!user_text.empty()) user_cc_offs.push_back(user_text.size());
          }
        } else if (blk_cc && (PictureSink::is_picture(blk) || VideoSink::is_video(blk))) {
          user_cc = true;  // a cache mark on a picture or video counts for the whole message
        }
      }
      if (!user_text.empty() || !user_pictures.empty() || !user_videos.empty()) {
        ChatMessage um;
        um.role = "user";
        um.content = std::move(user_text);
        um.pictures = std::move(user_pictures);
        um.videos = std::move(user_videos);
        um.media_order = std::move(user_order);
        um.content_cache_control_offsets = std::move(user_cc_offs);
        um.content_part_offsets = std::move(user_part_offs);
        um.cache_control = user_cc;
        if (user_cc) out.has_cache_control = true;
        out.messages.push_back(std::move(um));
      }
    } else if (role == "system" || role == "developer") {
      std::vector<size_t> sys_cc_offs;
      std::vector<PictureSlot> sys_pictures;
      std::vector<VideoSlot> sys_videos;
      std::vector<uint8_t> sys_order;
      std::vector<size_t> sys_part_offs;
      auto sres = extract_anthropic_text_blocks(
          *content_val, /*is_system=*/true, &sys_cc_offs,
          {&pics, &sys_pictures, &vids, &sys_videos, &sys_order, /*allowed=*/false, where},
          &sys_part_offs);
      if (!sres.ok()) {
        return Result<ParsedAnthropicRequest>::Err(
            ErrorCode::INVALID_ARGUMENT, "Invalid `" + role + "` message content");
      }
      if (!sres.value().empty() || !sys_pictures.empty() || !sys_videos.empty()) {
        ChatMessage sm;
        sm.pictures = std::move(sys_pictures);
        sm.videos = std::move(sys_videos);
        sm.media_order = std::move(sys_order);
        sm.role = "system";
        sm.content = std::move(sres.value());
        sm.content_cache_control_offsets = std::move(sys_cc_offs);
        sm.content_part_offsets = std::move(sys_part_offs);
        sm.cache_control = has_block_cache_control(item) || has_block_cache_control(*content_val);
        if (sm.cache_control) out.has_cache_control = true;
        out.messages.push_back(std::move(sm));
      }
    } else {
      return Result<ParsedAnthropicRequest>::Err(
          ErrorCode::INVALID_ARGUMENT, "Unsupported Anthropic message role: " + role);
    }
  }

  // `tools`: [{name, description?, input_schema}]
  if (const auto* tools_val = root.find("tools"); tools_val && !tools_val->is_null()) {
    if (!tools_val->is_array()) {
      return Result<ParsedAnthropicRequest>::Err(ErrorCode::INVALID_ARGUMENT,
                                                 "`tools` must be an array");
    }
    for (const auto& t : tools_val->as_array()) {
      if (!t.is_object()) {
        return Result<ParsedAnthropicRequest>::Err(ErrorCode::INVALID_ARGUMENT,
                                                   "Each entry in `tools` must be an object");
      }
      const auto* tname = t.find("name");
      if (!tname || !tname->is_string() || tname->as_string().empty()) {
        return Result<ParsedAnthropicRequest>::Err(ErrorCode::INVALID_ARGUMENT,
                                                   "Tool missing string `name`");
      }
      ToolDefinition def;
      def.name = tname->as_string();
      if (const auto* desc = t.find("description"); desc && desc->is_string()) {
        def.description = desc->as_string();
      }
      if (const auto* schema = t.find("input_schema"); schema && schema->is_object()) {
        def.parameters = *schema;
      }
      if (has_block_cache_control(t)) {
        out.render_opts.system_cache_control = true;
        out.has_cache_control = true;
      }
      out.render_opts.tools.push_back(std::move(def));
    }
  }

  // `tool_choice`: {type: "auto"|"any"|"none"|"tool", name?, disable_parallel_tool_use?}
  if (const auto* tc_val = root.find("tool_choice"); tc_val && !tc_val->is_null()) {
    if (!tc_val->is_object()) {
      return Result<ParsedAnthropicRequest>::Err(ErrorCode::INVALID_ARGUMENT,
                                                 "`tool_choice` must be an object");
    }
    const auto* ttype = tc_val->find("type");
    if (!ttype || !ttype->is_string()) {
      return Result<ParsedAnthropicRequest>::Err(ErrorCode::INVALID_ARGUMENT,
                                                 "`tool_choice.type` must be a string");
    }
    const std::string& tt = ttype->as_string();
    if (tt == "auto") {
      out.render_opts.tool_choice.mode = ToolChoiceMode::Auto;
    } else if (tt == "any") {
      out.render_opts.tool_choice.mode = ToolChoiceMode::Required;
    } else if (tt == "none") {
      out.render_opts.tool_choice.mode = ToolChoiceMode::None;
    } else if (tt == "tool") {
      const auto* nm = tc_val->find("name");
      if (!nm || !nm->is_string() || nm->as_string().empty()) {
        return Result<ParsedAnthropicRequest>::Err(
            ErrorCode::INVALID_ARGUMENT,
            "`tool_choice` with type `tool` requires `name`");
      }
      out.render_opts.tool_choice.mode = ToolChoiceMode::Specific;
      out.render_opts.tool_choice.specific_name = nm->as_string();
    } else {
      return Result<ParsedAnthropicRequest>::Err(ErrorCode::INVALID_ARGUMENT,
                                                 "Unsupported `tool_choice.type`: " + tt);
    }
    if (const auto* dpt = tc_val->find("disable_parallel_tool_use");
        dpt && dpt->is_bool() && dpt->as_bool()) {
      out.render_opts.parallel_tool_calls = false;
    }
  }

  // `thinking`: {type: "enabled"|"disabled"|"adaptive", budget_tokens?} and `output_config.effort`
  out.render_opts.effort = ReasoningEffort::High;
  if (const auto* oc = root.find("output_config"); oc && oc->is_object()) {
    if (const auto* ef = oc->find("effort"); ef && !ef->is_null()) {
      if (!ef->is_string()) {
        return Result<ParsedAnthropicRequest>::Err(ErrorCode::INVALID_ARGUMENT,
                                                   "`output_config.effort` must be a string");
      }
      auto er = parse_reasoning_effort(ef->as_string());
      if (!er.ok()) {
        return Result<ParsedAnthropicRequest>::Err(ErrorCode::INVALID_ARGUMENT, er.message());
      }
      out.render_opts.effort = er.value();
      out.has_explicit_effort = true;
    }
  }
  if (const auto* th = root.find("thinking"); th && th->is_object()) {
    if (const auto* tt = th->find("type"); tt && tt->is_string()) {
      if (tt->as_string() == "disabled") {
        out.render_opts.effort = ReasoningEffort::Off;
      }
    }
    if (const auto* bt = th->find("budget_tokens"); bt && !bt->is_null()) {
      if (!bt->is_int() || bt->as_int() < 0) {
        return Result<ParsedAnthropicRequest>::Err(
            ErrorCode::INVALID_ARGUMENT,
            "`thinking.budget_tokens` must be a non-negative integer");
      }
      if (bt->as_int() == 0) {
        out.render_opts.effort = ReasoningEffort::Off;
      } else {
        out.explicit_think_budget = static_cast<uint32_t>(
            std::min<int64_t>(bt->as_int(), std::numeric_limits<uint32_t>::max()));
      }
    }
  }
  out.render_opts.add_generation_prompt = true;

  if (const auto* mt = root.find("max_tokens"); mt && !mt->is_null()) {
    if (!mt->is_int() || mt->as_int() < 1 ||
        mt->as_int() > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
      return Result<ParsedAnthropicRequest>::Err(
          ErrorCode::INVALID_ARGUMENT, "`max_tokens` must be a positive 32-bit integer");
    }
    out.gen_req.max_new_tokens = static_cast<uint32_t>(mt->as_int());
  }
  if (const auto* tv = root.find("temperature"); tv && !tv->is_null()) {
    if (!tv->is_number() || tv->as_double() < 0.0) {
      return Result<ParsedAnthropicRequest>::Err(
          ErrorCode::INVALID_ARGUMENT, "`temperature` must be a non-negative number");
    }
    out.gen_req.temperature = static_cast<float>(tv->as_double());
  }
  if (const auto* pv = root.find("top_p"); pv && !pv->is_null()) {
    if (!pv->is_number() || pv->as_double() <= 0.0 || pv->as_double() > 1.0) {
      return Result<ParsedAnthropicRequest>::Err(ErrorCode::INVALID_ARGUMENT,
                                                 "`top_p` must be in (0, 1]");
    }
    out.gen_req.top_p = static_cast<float>(pv->as_double());
  }
  if (const auto* kv = root.find("top_k"); kv && !kv->is_null()) {
    if (!kv->is_int() || kv->as_int() < 0 ||
        kv->as_int() > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
      return Result<ParsedAnthropicRequest>::Err(
          ErrorCode::INVALID_ARGUMENT, "`top_k` must be a non-negative 32-bit integer");
    }
    out.gen_req.top_k = static_cast<uint32_t>(kv->as_int());
  }
  if (const auto* mp = root.find("min_p"); mp && !mp->is_null()) {
    if (!mp->is_number() || mp->as_double() < 0.0 || mp->as_double() > 1.0) {
      return Result<ParsedAnthropicRequest>::Err(ErrorCode::INVALID_ARGUMENT,
                                                 "`min_p` must be in [0.0, 1.0]");
    }
    out.gen_req.min_p = static_cast<float>(mp->as_double());
  }
  if (const auto* ss = root.find("stop_sequences"); ss && !ss->is_null()) {
    if (!ss->is_array()) {
      return Result<ParsedAnthropicRequest>::Err(ErrorCode::INVALID_ARGUMENT,
                                                 "`stop_sequences` must be an array");
    }
    for (const auto& s : ss->as_array()) {
      if (!s.is_string()) {
        return Result<ParsedAnthropicRequest>::Err(
            ErrorCode::INVALID_ARGUMENT, "`stop_sequences` elements must be strings");
      }
      if (!s.as_string().empty()) out.stop_sequences.push_back(s.as_string());
    }
  }
  if (const auto* sv = root.find("stream"); sv && !sv->is_null()) {
    if (!sv->is_bool()) {
      return Result<ParsedAnthropicRequest>::Err(ErrorCode::INVALID_ARGUMENT,
                                                 "`stream` must be a boolean");
    }
    out.stream = sv->as_bool();
  }

  if (const auto* gv = root.find("arcjet_tool_grammar"); gv && !gv->is_null()) {
    if (!gv->is_bool()) {
      return Result<ParsedAnthropicRequest>::Err(
          ErrorCode::INVALID_ARGUMENT, "`arcjet_tool_grammar` must be a boolean");
    }
    out.tool_grammar = gv->as_bool();
  }

  std::random_device rd;
  out.gen_req.seed = (static_cast<uint64_t>(rd()) << 32) | rd();
  return Result<ParsedAnthropicRequest>::Ok(std::move(out));
}

}  // namespace

void HttpServer::handle_anthropic_count_tokens(int client_fd, std::string& body,
                                               LargeBody& large_body) {
  if (body.size() > kMaxBodyBytes && bytes_outside_base64(body) > kMaxBodyBytes) {
    send_body_refusal(client_fd, "/v1/messages", 400, kTooMuchText);
    return;
  }
  auto parsed = parse_request_json(body);
  if (!parsed.ok() || !parsed.value().is_object()) {
    send_anthropic_error_json(
        client_fd, 400, "Bad Request", "invalid_request_error",
        parsed.ok() ? "Request body must be a JSON object" : parsed.message());
    return;
  }

  const size_t body_size = body.size();
  std::string().swap(body);

  PictureSink pics(PictureFormat::Anthropic, pictures_enabled());
  VideoSink vids(VideoFormat::Anthropic, video_enabled(), video_max_bytes());
  std::vector<VideoEncodeState> video_states;
  HeldPictures held(*this);
  auto req_res = parse_anthropic_request(parsed.value(), config_.model_id, tokenizer_.stop_tokens(),
                                         pics, vids);
  if (!req_res.ok()) {
    send_anthropic_error_json(client_fd, 400, "Bad Request", "invalid_request_error",
                              req_res.message());
    return;
  }

  if (pics.too_many) {
    send_body_refusal(client_fd, "/v1/messages", 400, kTooManyPictures);
    return;
  }
  if (vids.too_many) {
    send_body_refusal(client_fd, "/v1/messages", 400, kTooManyVideos);
    return;
  }
  const size_t media_body_bytes = pics.body_bytes + vids.body_bytes;
  if (body_size > kMaxBodyBytes && body_size > media_body_bytes &&
      body_size - media_body_bytes > kMaxBodyBytes) {
    send_anthropic_error_json(client_fd, 400, "Bad Request", "invalid_request_error",
                              kTooMuchText);
    return;
  }
  if (!pics.pictures.empty() || !vids.videos.empty()) {
    parsed = Result<JsonValue>::Ok(JsonValue());  // the base64 text is not needed any more
    held.count(pics.pictures, vids.videos);
    large_body.release();
    if (!settle_media(client_fd, ErrorStyle::Anthropic, pics, vids, &video_states,
                      req_res.value().messages)) {
      return;
    }
    held.count(pics.pictures, vids.videos);
  }

  auto prompt_res =
      ChatTemplate::render_prompt(req_res.value().messages, req_res.value().render_opts);
  if (!prompt_res.ok()) {
    send_anthropic_error_json(client_fd, 400, "Bad Request", "invalid_request_error",
                              prompt_res.message());
    return;
  }

  std::vector<uint32_t> tokens;
  if (pics.pictures.empty() && vids.videos.empty()) {
    tokens = encode_prompt_with_caches(prompt_res.value(), /*store_handoff=*/true,
                                       /*lookup_handoff=*/false);
  } else {
    std::vector<vision::VisionSpan> spans;
    auto enc = encode_media_prompt(prompt_res.value(), pics.pictures, video_states, &spans);
    if (!enc.ok()) {
      send_anthropic_error_json(client_fd, 400, "Bad Request", "invalid_request_error",
                                enc.message());
      return;
    }
    tokens = std::move(enc.value());
  }
  JsonValue::Object resp;
  resp.emplace_back("input_tokens", JsonValue(static_cast<uint64_t>(tokens.size())));
  send_json_response(client_fd, 200, "OK", JsonValue(std::move(resp)).dump());
}

void HttpServer::handle_anthropic_messages(int client_fd, std::string& body,
                                           uint32_t header_context_cap, LargeBody& large_body) {
  if (!ready_.load(std::memory_order_acquire)) {
    send_anthropic_error_json(client_fd, 503, "Service Unavailable", "overloaded_error",
                              "Server is warming up; retry once /health returns 200 ready");
    return;
  }
  const auto t_req_start = std::chrono::steady_clock::now();
  TtftPhases ttft_phases{};
  if (body.size() > kMaxBodyBytes && bytes_outside_base64(body) > kMaxBodyBytes) {
    send_body_refusal(client_fd, "/v1/messages", 400, kTooMuchText);
    return;
  }
  auto parsed = parse_request_json(body);
  if (!parsed.ok() || !parsed.value().is_object()) {
    send_anthropic_error_json(
        client_fd, 400, "Bad Request", "invalid_request_error",
        parsed.ok() ? "Request body must be a JSON object" : parsed.message());
    return;
  }

  const size_t body_size = body.size();
  std::string().swap(body);

  const std::string default_model =
      models_->active_name().empty() ? config_.model_id : models_->active_name();
  PictureSink pics(PictureFormat::Anthropic, pictures_enabled());
  VideoSink vids(VideoFormat::Anthropic, video_enabled(), video_max_bytes());
  std::vector<VideoEncodeState> video_states;
  HeldPictures held(*this);
  auto req_res = parse_anthropic_request(parsed.value(), default_model, tokenizer_.stop_tokens(),
                                         pics, vids);
  if (!req_res.ok()) {
    send_anthropic_error_json(client_fd, 400, "Bad Request", "invalid_request_error",
                              req_res.message());
    return;
  }
  auto& areq = req_res.value();
  if (pics.too_many) {
    send_body_refusal(client_fd, "/v1/messages", 400, kTooManyPictures);
    return;
  }
  if (vids.too_many) {
    send_body_refusal(client_fd, "/v1/messages", 400, kTooManyVideos);
    return;
  }
  const size_t media_body_bytes = pics.body_bytes + vids.body_bytes;
  if (body_size > kMaxBodyBytes && body_size > media_body_bytes &&
      body_size - media_body_bytes > kMaxBodyBytes) {
    send_anthropic_error_json(client_fd, 400, "Bad Request", "invalid_request_error",
                              kTooMuchText);
    return;
  }
  if (!pics.pictures.empty() || !vids.videos.empty()) {
    parsed = Result<JsonValue>::Ok(JsonValue());  // the base64 text is not needed any more
    held.count(pics.pictures, vids.videos);
    large_body.release();
    if (!settle_media(client_fd, ErrorStyle::Anthropic, pics, vids, &video_states, areq.messages)) {
      return;
    }
    held.count(pics.pictures, vids.videos);
  }
  const auto t_parse_end = std::chrono::steady_clock::now();
  ttft_phases.parse_ms =
      std::chrono::duration<double, std::milli>(t_parse_end - t_req_start).count();

  auto prompt_res = ChatTemplate::render_prompt(areq.messages, areq.render_opts);
  if (!prompt_res.ok()) {
    send_anthropic_error_json(client_fd, 400, "Bad Request", "invalid_request_error",
                              prompt_res.message());
    return;
  }
  const auto t_render_end = std::chrono::steady_clock::now();
  ttft_phases.render_ms =
      std::chrono::duration<double, std::milli>(t_render_end - t_parse_end).count();

  vision::VisionInput vision_input;
  if (pics.pictures.empty() && vids.videos.empty()) {
    areq.gen_req.prompt_tokens =
        encode_prompt_with_caches(prompt_res.value(), /*store_handoff=*/false,
                                  /*lookup_handoff=*/true);
  } else {
    auto enc =
        encode_media_prompt(prompt_res.value(), pics.pictures, video_states, &vision_input.spans);
    if (!enc.ok()) {
      send_anthropic_error_json(client_fd, 400, "Bad Request", "invalid_request_error",
                                enc.message());
      return;
    }
    areq.gen_req.prompt_tokens = std::move(enc.value());
  }
  const uint64_t input_tokens = areq.gen_req.prompt_tokens.size();
  const auto t_tokenize_end = std::chrono::steady_clock::now();
  ttft_phases.tokenize_ms =
      std::chrono::duration<double, std::milli>(t_tokenize_end - t_render_end).count();
  uint32_t suffix_context_cap = 0u;
  if (areq.model_named) {
    parse_model_context_suffix(areq.model, nullptr, &suffix_context_cap);
  }
  const uint32_t req_context_cap = combine_context_caps(suffix_context_cap, header_context_cap);
  const uint32_t effective_ctx_len =
      effective_request_context_cap(req_context_cap, config_.context_len);
  // Ticket 24 + T36: Claude Code compacts and retries on exactly this error shape. Seen with a real Claude
  // Code 2.1.341 against `arcjet-server --mock` (compaction scenario, saved as
  // verification/v11-perf/24_local_live_mock_20261210T212153Z.log); not yet seen with the real
  // engine, that is the NAS run. `count_tokens` never errors.
  if (input_tokens > effective_ctx_len) {
    overflow_rejections_.fetch_add(1, std::memory_order_relaxed);
    send_anthropic_error_json(client_fd, 400, "Bad Request", "invalid_request_error",
                              prompt_too_long_message(input_tokens, effective_ctx_len));
    return;
  }
  if (!pics.pictures.empty() || !vids.videos.empty()) {
    if (const auto st = check_media_memory(pics.pictures, vids.videos, video_states); !st.ok()) {
      send_picture_error(client_fd, ErrorStyle::Anthropic, st, /*stream_committed=*/false);
      return;
    }
    held.count(pics.pictures, vids.videos);
  }
  const ThinkingBudgetPlan think_plan =
      plan_thinking_budget(areq.gen_req.max_new_tokens, input_tokens, effective_ctx_len,
                           config_.split_thinking,
                           areq.render_opts.effort != ReasoningEffort::Off,
                           guard_vocab_.get(), tokenizer_, areq.explicit_think_budget,
                           areq.render_opts.effort, areq.has_explicit_effort);
  areq.gen_req.max_new_tokens = think_plan.reserve_budget;
  const std::string msg_id = make_response_id("msg_");

  // Ticket 24: a streaming request that waits (queue or prefill) longer than one keepalive interval is
  // committed and kept alive by a helper thread: the response head, then `ping` events. The pings come
  // before `message_start` on purpose: its `usage` carries the cache split, which is only known after
  // prefill, and clients and harnesses read it from there. (Claude Code 2.1.341 and the Anthropic
  // Python SDK 0.96.0 both accepted pings ahead of `message_start`; saved as
  // verification/v11-perf/24_local_idle_probe_20261210T203500Z.log.) A request that is done within
  // one interval sends exactly what it always sent.
  std::optional<StreamKeepalive> stream_ka;
  if (areq.stream) {
    JsonValue::Object ping_obj;
    ping_obj.emplace_back("type", JsonValue("ping"));
    stream_ka.emplace(client_fd, std::chrono::milliseconds(config_.keepalive_interval_ms),
                      sse_response_head(early_head_model(areq.model_named, areq.model)),
                      make_anthropic_sse_event("ping", JsonValue(std::move(ping_obj))),
                      &keepalive_streams_opened_, &keepalive_frames_sent_);
  }
  const std::function<bool()> finish_stream = [&stream_ka]() {
    return stream_ka ? stream_ka->finish() : false;
  };

  const bool parse_tools = !areq.render_opts.tools.empty() &&
                           areq.render_opts.tool_choice.mode != ToolChoiceMode::None;

  // Ticket 19: grammar guard for this request (dormant outside tool calls). Owned by the handler
  // so it outlives the decode loop; `gen_req.constraint` is a non-owning pointer.
  std::unique_ptr<ToolCallGuard> guard;
  if (config_.tool_grammar_enabled && areq.tool_grammar && parse_tools) {
    auto spec = std::make_shared<const ToolGrammarSpec>(
        ToolGrammarSpec::from_tools(areq.render_opts.tools, areq.render_opts.tool_choice));
    guard = std::make_unique<ToolCallGuard>(guard_vocab_, std::move(spec), &tokenizer_,
                                            areq.render_opts.effort != ReasoningEffort::Off,
                                            config_.split_thinking);
    areq.gen_req.constraint = guard.get();
  }
  const bool token_tags = guard != nullptr;
  std::unique_ptr<ForceCloseThinkConstraint> think_constraint;
  if (think_plan.arm_force_close) {
    think_constraint = std::make_unique<ForceCloseThinkConstraint>(
        areq.gen_req.constraint, think_plan.think_open_id, think_plan.think_close_id,
        think_plan.newline_id, areq.render_opts.effort != ReasoningEffort::Off,
        config_.split_thinking, think_plan.force_close_budget, guard_vocab_.get());
    areq.gen_req.constraint = think_constraint.get();
  }

  const auto assistant_role_toks = tokenizer_.encode("assistant", /*parse_special=*/false);
  const auto video_slot_tokens = video_slot_token_counts(prompt_res.value(), video_states);
  const auto extra_cc_tokens =
      resolve_mid_message_cc_token_offsets(tokenizer_, prompt_res.value(), pics.pictures,
                                           video_slot_tokens, vision_input.spans);
  uint32_t max_pinned_cc_pos = 0u;
  const auto checkpoint_hints = extract_prefix_checkpoint_hints(
      areq.gen_req.prompt_tokens, assistant_role_toks,
      prompt_res.value().cache_control_im_end_ordinals, extra_cc_tokens, &max_pinned_cc_pos,
      prompt_res.value().effort_turn);

  note_activity();
  // Ticket 40: coalesce simultaneous cold long-prefix arrivals behind the earliest active prefiller
  // BEFORE scheduler gate/slot admission so followers fork the warm slot and max_active never deadlocks.
  // V07 + 11e: requests with pictures/videos stay out (see the OpenAI handler).
  const bool has_pictures = !vision_input.empty();
  InflightPrefixGuard inflight_guard(this, client_fd,
                                     has_pictures ? nullptr : &areq.gen_req.prompt_tokens);
  if (!inflight_guard.enter(areq.model_named, areq.model)) {
    return;
  }
  // Ticket 32b / 31 (see the OpenAI handler): admission, model check (swap drains the engine), with this
  // request's keepalive (the Anthropic `ping` event, started above) covering queue + swap + prefill.
  PicturePlace place(*this, client_fd);
  if (has_pictures && !place.enter(pics.pictures, video_states)) return;
  EngineSeq seq(this, client_fd);
  if (!seq.admit(areq.model_named ? areq.model : std::string(), ErrorStyle::Anthropic,
                 finish_stream, header_context_cap)) {
    return;
  }
  if (has_pictures) {
    const auto st =
        encode_media(seq, prompt_res.value(), pics.pictures, vids.videos, video_states, &vision_input);
    held.count(pics.pictures, vids.videos);
    place.leave();
    if (!st.ok()) {
      const bool committed = stream_ka ? stream_ka->finish() : false;
      send_picture_error(client_fd, ErrorStyle::Anthropic, st, committed);
      return;
    }
  }
  const auto key_spans = vision::to_key_spans(vision_input.spans);
  // Classified after any swap so it sees every earlier request's recorded sequence.
  const PrefixMatch pmatch = prefix_tracker_->classify(areq.gen_req.prompt_tokens, key_spans);
  auto t_pp_start = std::chrono::steady_clock::now();
  bool client_gone = false;
  auto prefill_res = seq.prefill(areq.gen_req.prompt_tokens, checkpoint_hints, areq.gen_req.max_new_tokens,
                                 &client_gone, has_pictures ? &vision_input : nullptr);
  auto t_pp_end = std::chrono::steady_clock::now();
  inflight_guard.finish(prefill_res.ok() && !client_gone);
  // The helper thread is joined before this handler writes another byte: one writer on the socket.
  const bool stream_committed = stream_ka ? stream_ka->finish() : false;
  if (client_gone) return;
  if (!prefill_res.ok()) {
    seq.release_turn();
    if (stream_committed) {
      send_anthropic_stream_error(client_fd, prefill_res.message());
    } else {
      send_anthropic_error_json(client_fd, 500, "Internal Server Error", "api_error",
                                prefill_res.message());
    }
    return;
  }
  // Destroyed before `seq`: runs after the final response bytes on every exit path.
  RequestCompleteGuard complete_guard(this, &seq);
  const uint64_t cached_input_tokens =
      (!seq.failed() && seq.holding())
          ? std::min<uint64_t>(engine_->stats().cached_prompt_tokens, input_tokens)
          : 0u;
  ttft_phases.queue_wait_ms =
      std::chrono::duration<double, std::milli>(t_pp_start - t_tokenize_end).count() +
      seq.last_queue_wait_ms();
  ttft_phases.bind_ms = seq.last_bind_ms();
  ttft_phases.prefill_ms = seq.last_prefill_ms();
  seq.release_turn();  // Ticket 02: response framing/writes happen outside the engine turn
  std::vector<uint32_t> generated_ids;  // outlives `prefix_guard`
  PrefixRecordGuard prefix_guard(this, &areq.gen_req.prompt_tokens, &generated_ids, pmatch, key_spans);
  prefix_guard.set_cached(cached_input_tokens);
  const uint64_t uncached_input_tokens = input_tokens - cached_input_tokens;
  uint64_t cache_creation_tokens = 0u;
  if (areq.has_cache_control && uncached_input_tokens > 0u) {
    if (max_pinned_cc_pos > cached_input_tokens) {
      cache_creation_tokens =
          std::min<uint64_t>(uncached_input_tokens, max_pinned_cc_pos - cached_input_tokens);
    } else if (max_pinned_cc_pos == 0u) {
      // Single-message/tools cache_control before any </im_end> boundary: attribute uncached tokens.
      cache_creation_tokens = uncached_input_tokens;
    }
  }
  const uint64_t reported_input_tokens = uncached_input_tokens - cache_creation_tokens;

  if (areq.stream) {
    if (!stream_committed && !send_all(client_fd, sse_response_head(models_->active_name()))) {
      return;
    }

    JsonValue::Object usage_start;
    usage_start.emplace_back("input_tokens", JsonValue(reported_input_tokens));
    usage_start.emplace_back("cache_creation_input_tokens", JsonValue(cache_creation_tokens));
    usage_start.emplace_back("cache_read_input_tokens", JsonValue(cached_input_tokens));
    usage_start.emplace_back("output_tokens", JsonValue(0));

    JsonValue::Object msg_start_inner;
    msg_start_inner.emplace_back("id", JsonValue(msg_id));
    msg_start_inner.emplace_back("type", JsonValue("message"));
    msg_start_inner.emplace_back("role", JsonValue("assistant"));
    msg_start_inner.emplace_back("content", JsonValue(JsonValue::Array{}));
    msg_start_inner.emplace_back("model", JsonValue(areq.model));
    msg_start_inner.emplace_back("stop_reason", JsonValue(nullptr));
    msg_start_inner.emplace_back("stop_sequence", JsonValue(nullptr));
    msg_start_inner.emplace_back("usage", JsonValue(std::move(usage_start)));

    JsonValue::Object ms_payload;
    ms_payload.emplace_back("type", JsonValue("message_start"));
    ms_payload.emplace_back("message", JsonValue(std::move(msg_start_inner)));
    if (!send_all(client_fd,
                  make_anthropic_sse_event("message_start",
                                           JsonValue(std::move(ms_payload))))) {
      return;
    }

    JsonValue::Object ping_payload;
    ping_payload.emplace_back("type", JsonValue("ping"));
    if (!send_all(client_fd,
                  make_anthropic_sse_event("ping", JsonValue(std::move(ping_payload))))) {
      return;
    }
  }

  StreamingDetokenizer detok(tokenizer_, /*skip_special_tokens=*/true);
  ToolCallStreamParser parser(areq.render_opts.effort != ReasoningEffort::Off,
                              config_.split_thinking, parse_tools, "toolu_",
                              build_tool_param_types(areq.render_opts.tools), token_tags);
  StopStringFilter stop_filter(areq.stop_sequences);

  std::string total_thinking;
  std::string total_text;
  std::vector<ParsedToolCall> total_tool_calls;
  uint64_t output_tokens = 0;
  std::string stop_reason = "max_tokens";
  std::string matched_stop_seq;
  bool stopped_by_string = false;
  bool send_failed = false;

  // Anthropic SSE block state machine
  enum class ActiveBlock { None, Thinking, Text, ToolUse };
  ActiveBlock active_block = ActiveBlock::None;
  size_t next_block_idx = 0;
  size_t active_block_idx = 0;
  bool streaming_tool_active = false;
  auto last_anthropic_sse = std::chrono::steady_clock::now();
  const auto keepalive_interval = std::chrono::milliseconds(config_.keepalive_interval_ms);
  // Ticket 02 (v1.6): Anthropic SSE payloads are formatted in-memory while the decode loop holds
  // the scheduler turn; the blocking socket writes happen after release_turn().
  std::string sse_buf;
  auto flush_sse = [&]() -> bool {
    if (sse_buf.empty()) return true;
    if (!send_all(client_fd, sse_buf)) {
      sse_buf.clear();
      send_failed = true;
      return false;
    }
    sse_buf.clear();
    last_anthropic_sse = std::chrono::steady_clock::now();
    return true;
  };

  auto close_active_block = [&]() -> bool {
    if (!areq.stream || active_block == ActiveBlock::None) return true;
    JsonValue::Object stop_ev;
    stop_ev.emplace_back("type", JsonValue("content_block_stop"));
    stop_ev.emplace_back("index", JsonValue(static_cast<uint64_t>(active_block_idx)));
    active_block = ActiveBlock::None;
    sse_buf.append(make_anthropic_sse_event("content_block_stop",
                                            JsonValue(std::move(stop_ev))));
    last_anthropic_sse = std::chrono::steady_clock::now();
    return true;
  };

  auto ensure_block = [&](ActiveBlock want) -> bool {
    if (active_block == want) return true;
    if (!close_active_block()) return false;
    active_block = want;
    active_block_idx = next_block_idx++;

    JsonValue::Object cb;
    if (want == ActiveBlock::Thinking) {
      cb.emplace_back("type", JsonValue("thinking"));
      cb.emplace_back("thinking", JsonValue(""));
      // The real API opens a thinking block with an empty signature and fills it later. ARCJet has
      // no signing key, so it stays empty; Claude Code 2.1.341 sent "" back unchanged (seen in
      // verification/v11-perf/24_local_request_capture_20261210T203500Z.log).
      cb.emplace_back("signature", JsonValue(""));
    } else {
      cb.emplace_back("type", JsonValue("text"));
      cb.emplace_back("text", JsonValue(""));
    }
    JsonValue::Object start_ev;
    start_ev.emplace_back("type", JsonValue("content_block_start"));
    start_ev.emplace_back("index", JsonValue(static_cast<uint64_t>(active_block_idx)));
    start_ev.emplace_back("content_block", JsonValue(std::move(cb)));
    sse_buf.append(make_anthropic_sse_event("content_block_start",
                                            JsonValue(std::move(start_ev))));
    return true;
  };

  auto emit_strings = [&](std::string_view thinking, std::string_view text) -> bool {
    total_thinking.append(thinking);
    total_text.append(text);
    if (areq.stream) {
      if (!thinking.empty()) {
        if (!ensure_block(ActiveBlock::Thinking)) return false;
        JsonValue::Object delta;
        delta.emplace_back("type", JsonValue("thinking_delta"));
        delta.emplace_back("thinking", JsonValue(thinking));
        JsonValue::Object ev;
        ev.emplace_back("type", JsonValue("content_block_delta"));
        ev.emplace_back("index", JsonValue(static_cast<uint64_t>(active_block_idx)));
        ev.emplace_back("delta", JsonValue(std::move(delta)));
        sse_buf.append(make_anthropic_sse_event("content_block_delta",
                                                JsonValue(std::move(ev))));
        last_anthropic_sse = std::chrono::steady_clock::now();
      }
      if (!text.empty()) {
        if (!ensure_block(ActiveBlock::Text)) return false;
        JsonValue::Object delta;
        delta.emplace_back("type", JsonValue("text_delta"));
        delta.emplace_back("text", JsonValue(text));
        JsonValue::Object ev;
        ev.emplace_back("type", JsonValue("content_block_delta"));
        ev.emplace_back("index", JsonValue(static_cast<uint64_t>(active_block_idx)));
        ev.emplace_back("delta", JsonValue(std::move(delta)));
        sse_buf.append(make_anthropic_sse_event("content_block_delta",
                                                JsonValue(std::move(ev))));
        last_anthropic_sse = std::chrono::steady_clock::now();
      }
    }
    return true;
  };

  size_t streaming_tool_index = 0;
  auto emit_tool_calls = [&](const ToolStreamEvent& ev, std::vector<ParsedToolCall>& calls) -> bool {
    if (!ev.tool_events.empty()) {
      for (const auto& item : ev.tool_events) {
        if (item.kind == ToolDeltaItem::Kind::Start) {
          if (areq.stream) {
            if (!close_active_block()) return false;
            active_block = ActiveBlock::ToolUse;
            active_block_idx = next_block_idx++;
            streaming_tool_active = true;
            streaming_tool_index = item.call_index;

            JsonValue::Object cb;
            cb.emplace_back("type", JsonValue("tool_use"));
            cb.emplace_back("id", JsonValue(item.call_id));
            cb.emplace_back("name", JsonValue(item.call_name));
            cb.emplace_back("input", JsonValue(JsonValue::Object{}));

            JsonValue::Object start_ev;
            start_ev.emplace_back("type", JsonValue("content_block_start"));
            start_ev.emplace_back("index", JsonValue(static_cast<uint64_t>(active_block_idx)));
            start_ev.emplace_back("content_block", JsonValue(std::move(cb)));
            sse_buf.append(make_anthropic_sse_event("content_block_start",
                                                    JsonValue(std::move(start_ev))));
            last_anthropic_sse = std::chrono::steady_clock::now();
          }
        } else if (item.kind == ToolDeltaItem::Kind::ArgsDelta) {
          if (areq.stream && !item.args_delta.empty() &&
              active_block == ActiveBlock::ToolUse && streaming_tool_active) {
            JsonValue::Object delta;
            delta.emplace_back("type", JsonValue("input_json_delta"));
            delta.emplace_back("partial_json", JsonValue(item.args_delta));
            JsonValue::Object delta_ev;
            delta_ev.emplace_back("type", JsonValue("content_block_delta"));
            delta_ev.emplace_back("index", JsonValue(static_cast<uint64_t>(active_block_idx)));
            delta_ev.emplace_back("delta", JsonValue(std::move(delta)));
            sse_buf.append(make_anthropic_sse_event("content_block_delta",
                                                    JsonValue(std::move(delta_ev))));
            last_anthropic_sse = std::chrono::steady_clock::now();
          }
        } else if (item.kind == ToolDeltaItem::Kind::Finish) {
          if (item.has_call) {
            if (areq.stream) {
              if (active_block == ActiveBlock::ToolUse && streaming_tool_active &&
                  streaming_tool_index == item.call.index) {
                if (!close_active_block()) return false;
              } else {
                if (!close_active_block()) return false;
                const size_t idx = next_block_idx++;

                JsonValue::Object cb;
                cb.emplace_back("type", JsonValue("tool_use"));
                cb.emplace_back("id", JsonValue(item.call.id));
                cb.emplace_back("name", JsonValue(item.call.name));
                cb.emplace_back("input", JsonValue(JsonValue::Object{}));

                JsonValue::Object start_ev;
                start_ev.emplace_back("type", JsonValue("content_block_start"));
                start_ev.emplace_back("index", JsonValue(static_cast<uint64_t>(idx)));
                start_ev.emplace_back("content_block", JsonValue(std::move(cb)));
                sse_buf.append(make_anthropic_sse_event("content_block_start",
                                                        JsonValue(std::move(start_ev))));

                JsonValue::Object delta;
                delta.emplace_back("type", JsonValue("input_json_delta"));
                delta.emplace_back("partial_json", JsonValue(item.call.arguments_json));
                JsonValue::Object delta_ev;
                delta_ev.emplace_back("type", JsonValue("content_block_delta"));
                delta_ev.emplace_back("index", JsonValue(static_cast<uint64_t>(idx)));
                delta_ev.emplace_back("delta", JsonValue(std::move(delta)));
                sse_buf.append(make_anthropic_sse_event("content_block_delta",
                                                        JsonValue(std::move(delta_ev))));

                JsonValue::Object stop_ev;
                stop_ev.emplace_back("type", JsonValue("content_block_stop"));
                stop_ev.emplace_back("index", JsonValue(static_cast<uint64_t>(idx)));
                sse_buf.append(make_anthropic_sse_event("content_block_stop",
                                                        JsonValue(std::move(stop_ev))));
                last_anthropic_sse = std::chrono::steady_clock::now();
              }
            }
            total_tool_calls.push_back(item.call);
          } else {
            if (areq.stream && active_block == ActiveBlock::ToolUse && streaming_tool_active) {
              if (!close_active_block()) return false;
            }
          }
          streaming_tool_active = false;
        }
      }
      return true;
    }
    if (calls.empty()) return true;
    for (auto& tc : calls) {
      if (areq.stream) {
        if (active_block == ActiveBlock::ToolUse && streaming_tool_active) {
          if (!close_active_block()) return false;
          streaming_tool_active = false;
        } else {
          if (!close_active_block()) return false;
          const size_t idx = next_block_idx++;

          JsonValue::Object cb;
          cb.emplace_back("type", JsonValue("tool_use"));
          cb.emplace_back("id", JsonValue(tc.id));
          cb.emplace_back("name", JsonValue(tc.name));
          cb.emplace_back("input", JsonValue(JsonValue::Object{}));

          JsonValue::Object start_ev;
          start_ev.emplace_back("type", JsonValue("content_block_start"));
          start_ev.emplace_back("index", JsonValue(static_cast<uint64_t>(idx)));
          start_ev.emplace_back("content_block", JsonValue(std::move(cb)));
          sse_buf.append(make_anthropic_sse_event("content_block_start",
                                                  JsonValue(std::move(start_ev))));

          JsonValue::Object delta;
          delta.emplace_back("type", JsonValue("input_json_delta"));
          delta.emplace_back("partial_json", JsonValue(tc.arguments_json));
          JsonValue::Object delta_ev;
          delta_ev.emplace_back("type", JsonValue("content_block_delta"));
          delta_ev.emplace_back("index", JsonValue(static_cast<uint64_t>(idx)));
          delta_ev.emplace_back("delta", JsonValue(std::move(delta)));
          sse_buf.append(make_anthropic_sse_event("content_block_delta",
                                                  JsonValue(std::move(delta_ev))));

          JsonValue::Object stop_ev;
          stop_ev.emplace_back("type", JsonValue("content_block_stop"));
          stop_ev.emplace_back("index", JsonValue(static_cast<uint64_t>(idx)));
          sse_buf.append(make_anthropic_sse_event("content_block_stop",
                                                  JsonValue(std::move(stop_ev))));
          last_anthropic_sse = std::chrono::steady_clock::now();
        }
      }
      total_tool_calls.push_back(std::move(tc));
    }
    return true;
  };

  EmptyAnswerRescue rescue(this, client_fd, seq, complete_guard, areq.gen_req, areq.render_opts,
                           checkpoint_hints, think_plan, vision_input);
  auto process_event = [&](ToolStreamEvent&& ev) -> bool {
    rescue.trim_after_drop(ev.content);
    std::string text_to_emit;
    if (!ev.content.empty()) {
      auto sr = stop_filter.push(ev.content);
      text_to_emit = std::move(sr.emit);
      if (sr.stopped) {
        stopped_by_string = true;
        stop_reason = "stop_sequence";
        matched_stop_seq = std::move(sr.matched_stop);
      }
    }
    if (!emit_strings(ev.reasoning_content, text_to_emit)) return false;
    if (!stopped_by_string && !emit_tool_calls(ev, ev.tool_calls)) return false;
    return true;
  };

  auto t_tg_start = std::chrono::steady_clock::now();
  auto t_first_tok = t_pp_end;
  bool got_first_tok = false;
  last_anthropic_sse = t_tg_start;
  // Ticket 32b: keepalive `ping` and disconnect check while this request waits for its turn.
  auto decode_tick = [&]() -> bool {
    if (stop_requested_.load() || client_disconnected(client_fd)) return false;
    if (areq.stream && config_.keepalive_interval_ms > 0u) {
      auto now = std::chrono::steady_clock::now();
      if (now - last_anthropic_sse >= keepalive_interval) {
        JsonValue::Object ping_obj;
        ping_obj.emplace_back("type", JsonValue("ping"));
        if (!send_all(client_fd, make_anthropic_sse_event("ping", JsonValue(std::move(ping_obj))))) {
          send_failed = true;
          return false;
        }
        last_anthropic_sse = now;
      }
    }
    return true;
  };
  uint32_t visible_tok_count = 0u;
  ThinkImStartGuard im_start_guard(areq.gen_req.stop_tokens, parser.in_thinking());
  auto flush_tail = [&]() -> bool {
    if (!stopped_by_string) {
      std::string tail_utf8 = detok.flush();
      if (!tail_utf8.empty()) {
        if (!process_event(parser.push(tail_utf8))) return false;
      }
    }
    if (!stopped_by_string) {
      if (!process_event(parser.flush())) return false;
    }
    if (!stopped_by_string) {
      std::string rem = stop_filter.flush();
      if (!emit_strings({}, rem)) return false;
    }
    return flush_sse();
  };
  bool ended_on_stop_token = false;
  std::vector<uint32_t> burst_tokens;
  bool loop_done = false;
  for (uint32_t step = 0; step < areq.gen_req.max_new_tokens && !loop_done;) {
    if (stop_requested_.load() || client_disconnected(client_fd)) {
      return;
    }
    // Ticket 02 (v1.6): drain the full verified MTP burst while holding the scheduler turn; SSE
    // payloads are appended to sse_buf and written only after release_turn().
    for (;;) {
      if (stop_requested_.load() || client_disconnected(client_fd)) {
        return;
      }
      if (step >= areq.gen_req.max_new_tokens) {
        loop_done = true;
        break;
      }
      bool decode_gone = false;
      auto burst_res = seq.decode_burst(areq.gen_req, decode_tick, &decode_gone, &burst_tokens);
      if (decode_gone) return;
      if (!burst_res.ok()) {
        seq.release_turn();
        if (!areq.stream) {
          send_anthropic_error_json(client_fd, 500, "Internal Server Error", "api_error",
                                    burst_res.message());
        } else {
          send_anthropic_stream_error(client_fd, burst_res.message());
        }
        return;
      }
      if (!got_first_tok) {
        t_first_tok = std::chrono::steady_clock::now();
        got_first_tok = true;
      }
      for (uint32_t tok_id : burst_tokens) {
        if (step >= areq.gen_req.max_new_tokens) {
          loop_done = true;
          break;
        }
        ++step;
        const bool was_in_think = parser.in_thinking();
        const uint32_t quoted_closes = parser.quoted_think_closes();
        // v1.9 T01 + v2.0 T07: a literal `<|im_start|>` inside thinking is text, also while a
        // possibly quoted `</think>` is still undecided (that used to end the reply right there).
        const bool im_start_is_text = parser.in_thinking();
        if (im_start_guard.is_stop(im_start_is_text, tok_id)) {
          stop_reason = "end_turn";
          if (tok_id == Qwen4Config::im_end_token_id) generated_ids.push_back(tok_id);
          ended_on_stop_token = true;
          loop_done = true;
          break;
        }
        ++output_tokens;
        generated_ids.push_back(tok_id);

        StreamTag tag{};
        if (rescue.drop_stray_close(tok_id, parser)) {
          // For the parser it is a control token without text, as for the tool guard.
          if (!process_event(parser.push_control({}))) return;
        } else if (token_tags && tag_for_token(guard_vocab_->tags(), tok_id, &tag)) {
          if (!process_event(parser.push_tag(tag))) return;
        } else if (im_start_guard.is_suppressed(im_start_is_text, tok_id)) {
          if (!im_start_guard.emit_suppressed(tok_id, tokenizer_, detok, parser, process_event)) {
            return;
          }
        } else {
          std::string utf8_delta = detok.push_token(tok_id);
          if (guard_vocab_ && guard_vocab_->control(tok_id) &&
              !tag_for_token(guard_vocab_->tags(), tok_id, &tag)) {
            if (!process_event(parser.push_control(utf8_delta))) return;
          } else if (!utf8_delta.empty() && !process_event(parser.push(utf8_delta))) {
            return;
          }
        }
        const bool now_in_think = parser.in_thinking();
        if (now_in_think != was_in_think) {
          im_start_guard.sync(now_in_think);
        }
        if (think_constraint && was_in_think && !now_in_think) {
          think_constraint->notify_closed_by_text();
        } else if (think_constraint && parser.quoted_think_closes() != quoted_closes) {
          think_constraint->notify_close_was_quoted();
        }
        if (think_plan.use_visible_floor && !was_in_think && !now_in_think) {
          ++visible_tok_count;
        }
        if (areq.stream) {
          auto now = std::chrono::steady_clock::now();
          if (now - last_anthropic_sse >= keepalive_interval) {
            JsonValue::Object ping_obj;
            ping_obj.emplace_back("type", JsonValue("ping"));
            sse_buf.append(make_anthropic_sse_event("ping", JsonValue(std::move(ping_obj))));
            last_anthropic_sse = now;
          }
        }
        if (stopped_by_string) {
          loop_done = true;
          break;
        }
        if (think_plan.use_visible_floor && visible_tok_count >= think_plan.visible_cap) {
          loop_done = true;
          break;
        }
        if (step >= areq.gen_req.max_new_tokens) {
          loop_done = true;
          break;
        }
      }
      if (!loop_done && seq.holding() && seq.has_pending_burst()) continue;
      break;
    }
    if (loop_done && seq.holding() && seq.has_pending_burst()) {
      complete_guard.run_now();
    }
    seq.release_turn();
    if (!flush_sse()) return;
    // v2.0 T07: the reply ended on a stop token with nothing to show. Judge it by the parser's final
    // verdict and go on once, outside thinking (see EmptyAnswerRescue).
    if (std::exchange(ended_on_stop_token, false) &&
        EmptyAnswerRescue::is_empty(total_text, parser)) {
      if (!flush_tail()) return;
      if (stopped_by_string || !EmptyAnswerRescue::is_empty(total_text, parser)) break;
      std::string beat;
      if (areq.stream) {
        JsonValue::Object ping_obj;
        ping_obj.emplace_back("type", JsonValue("ping"));
        beat = make_anthropic_sse_event("ping", JsonValue(std::move(ping_obj)));
      }
      const auto outcome =
          rescue.run(parser.in_thinking(), {guard.get(), nullptr, nullptr, think_constraint.get()},
                     std::move(beat), generated_ids, output_tokens);
      if (outcome == EmptyAnswerRescue::Outcome::ClientGone) return;
      if (outcome == EmptyAnswerRescue::Outcome::Ended) break;
      parser = ToolCallStreamParser(/*starts_in_think=*/false, config_.split_thinking,
                                    parse_tools, "toolu_",
                                    build_tool_param_types(areq.render_opts.tools), token_tags);
      im_start_guard.sync(/*in_think=*/false);
      stop_reason = "max_tokens";
      step = static_cast<uint32_t>(output_tokens);
      last_anthropic_sse = std::chrono::steady_clock::now();
      loop_done = false;
    }
  }
  auto t_tg_end = std::chrono::steady_clock::now();

  if (!flush_tail()) return;
  rescue.log_if_still_empty(total_text, parser);
  if (send_failed) return;
  log_guard_refusals(guard.get());
  if (rescue.tokens_match_the_text()) {
    record_assistant_turn_tokens(
        total_thinking, total_text, total_tool_calls, generated_ids,
        /*started_with_think_open=*/areq.render_opts.effort != ReasoningEffort::Off,
        /*started_with_think_closed=*/areq.render_opts.effort == ReasoningEffort::Off);
  }

  seq.finish_turn();
  EngineStats estats = (!seq.failed() && seq.holding()) ? engine_->stats() : EngineStats{};
  rescue.restore_prompt_stats(estats);
  const double pp_secs = std::chrono::duration<double>(t_pp_end - t_pp_start).count();
  const double tg_secs = std::chrono::duration<double>(t_tg_end - t_tg_start).count();
  const double ttft_ms =
      std::chrono::duration<double, std::milli>(t_first_tok - t_req_start).count();
  ttft_phases.first_token_ms = got_first_tok
      ? std::chrono::duration<double, std::milli>(t_first_tok - t_pp_end).count()
      : 0.0;
  double pp_tok_s = 0.0;
  double tg_tok_s = 0.0;
  record_last_request_stats(ttft_ms, pp_secs, tg_secs, input_tokens, cached_input_tokens,
                            output_tokens, estats, &pp_tok_s, &tg_tok_s, &ttft_phases);
  seq.release_turn();  // never hold the turn across final response writes

  JsonValue::Object timings_obj;
  timings_obj.emplace_back("ttft_ms", JsonValue(ttft_ms));
  timings_obj.emplace_back("parse_ms", JsonValue(ttft_phases.parse_ms));
  timings_obj.emplace_back("render_ms", JsonValue(ttft_phases.render_ms));
  timings_obj.emplace_back("tokenize_ms", JsonValue(ttft_phases.tokenize_ms));
  timings_obj.emplace_back("queue_wait_ms", JsonValue(ttft_phases.queue_wait_ms));
  timings_obj.emplace_back("bind_ms", JsonValue(ttft_phases.bind_ms));
  timings_obj.emplace_back("prefill_ms", JsonValue(ttft_phases.prefill_ms));
  timings_obj.emplace_back("first_token_ms", JsonValue(ttft_phases.first_token_ms));
  timings_obj.emplace_back("pp_tok_s", JsonValue(pp_tok_s));
  timings_obj.emplace_back("tg_tok_s", JsonValue(tg_tok_s));
  timings_obj.emplace_back("mtp_accept_rate", JsonValue(estats.mtp_accept_rate));
  timings_obj.emplace_back("cached_prompt_tokens", JsonValue(cached_input_tokens));
  timings_obj.emplace_back(
      "ssd_cached_tokens",
      JsonValue(std::min<uint64_t>(estats.ssd.cached_tokens, cached_input_tokens)));
  timings_obj.emplace_back("lookup_proposals", JsonValue(estats.lookup_proposals));
  timings_obj.emplace_back("lookup_accepted", JsonValue(estats.lookup_accepted));
  timings_obj.emplace_back("lookup_hit_rate", JsonValue(estats.lookup_hit_rate));
  timings_obj.emplace_back("lookup_work_ms", JsonValue(estats.lookup_work_ms));
  timings_obj.emplace_back("prefix_match_reason", JsonValue(match_end_name(pmatch.reason)));
  timings_obj.emplace_back("prefix_match_tokens", JsonValue(static_cast<uint64_t>(pmatch.matched_tokens)));
  JsonValue timings_val(std::move(timings_obj));

  if (!total_tool_calls.empty()) {
    stop_reason = "tool_use";
    matched_stop_seq.clear();
  }

  if (areq.stream) {
    if (!close_active_block()) return;
    if (!flush_sse()) return;

    JsonValue::Object delta;
    delta.emplace_back("stop_reason", JsonValue(stop_reason));
    delta.emplace_back("stop_sequence",
                       matched_stop_seq.empty() ? JsonValue(nullptr)
                                                : JsonValue(matched_stop_seq));
    JsonValue::Object usage;
    usage.emplace_back("output_tokens", JsonValue(output_tokens));

    JsonValue::Object md_ev;
    md_ev.emplace_back("type", JsonValue("message_delta"));
    md_ev.emplace_back("delta", JsonValue(std::move(delta)));
    md_ev.emplace_back("usage", JsonValue(std::move(usage)));
    md_ev.emplace_back("timings", std::move(timings_val));
    send_all(client_fd,
             make_anthropic_sse_event("message_delta", JsonValue(std::move(md_ev))));

    JsonValue::Object ms_ev;
    ms_ev.emplace_back("type", JsonValue("message_stop"));
    send_all(client_fd,
             make_anthropic_sse_event("message_stop", JsonValue(std::move(ms_ev))));
    return;
  }

  JsonValue::Array content_blocks;
  if (!total_thinking.empty()) {
    JsonValue::Object tb;
    tb.emplace_back("type", JsonValue("thinking"));
    tb.emplace_back("thinking", JsonValue(total_thinking));
    tb.emplace_back("signature", JsonValue(""));
    content_blocks.emplace_back(std::move(tb));
  }
  if (!total_text.empty() &&
      (total_tool_calls.empty() || !trim_ws(total_text).empty())) {
    JsonValue::Object tx;
    tx.emplace_back("type", JsonValue("text"));
    tx.emplace_back("text", JsonValue(total_text));
    content_blocks.emplace_back(std::move(tx));
  }
  for (const auto& tc : total_tool_calls) {
    JsonValue::Object tu;
    tu.emplace_back("type", JsonValue("tool_use"));
    tu.emplace_back("id", JsonValue(tc.id));
    tu.emplace_back("name", JsonValue(tc.name));
    tu.emplace_back("input", tc.arguments_object);
    content_blocks.emplace_back(std::move(tu));
  }

  JsonValue::Object usage;
  usage.emplace_back("input_tokens", JsonValue(reported_input_tokens));
  usage.emplace_back("cache_creation_input_tokens", JsonValue(cache_creation_tokens));
  usage.emplace_back("cache_read_input_tokens", JsonValue(cached_input_tokens));
  usage.emplace_back("output_tokens", JsonValue(output_tokens));

  JsonValue::Object resp;
  resp.emplace_back("id", JsonValue(msg_id));
  resp.emplace_back("type", JsonValue("message"));
  resp.emplace_back("role", JsonValue("assistant"));
  resp.emplace_back("model", JsonValue(areq.model));
  resp.emplace_back("content", JsonValue(std::move(content_blocks)));
  resp.emplace_back("stop_reason", JsonValue(stop_reason));
  resp.emplace_back("stop_sequence",
                    matched_stop_seq.empty() ? JsonValue(nullptr)
                                             : JsonValue(matched_stop_seq));
  resp.emplace_back("usage", JsonValue(std::move(usage)));
  resp.emplace_back("timings", std::move(timings_val));

  // The engine lock is still held, so the loaded model is the one that produced this answer.
  send_json_response(client_fd, 200, "OK", JsonValue(std::move(resp)).dump(),
                     models_->active_name());
}

}  // namespace arcjet::server
