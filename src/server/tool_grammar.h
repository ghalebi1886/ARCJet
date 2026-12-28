#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "arcjet/token_constraint.h"
#include "chat_template.h"
#include "code_quote.h"

namespace arcjet::server {

class BpeTokenizer;

/// JSON value kinds a tool parameter schema can require at its top level.
enum class JsonKind : uint8_t { Any, Object, Array, String, Integer, Number, Boolean, Null };

/// Incremental byte-level JSON validator (push-down automaton) for one JSON value.
///
/// `feed()` accepts a byte only if the bytes so far are still a prefix of a valid RFC 8259 value of
/// the requested top-level kind that `JsonValue::parse` accepts (escapes, `\uXXXX` with surrogate
/// pairs, well-formed raw UTF-8, numbers, literals, nesting up to `kMaxDepth`). Leading and trailing
/// whitespace is accepted. On refusal the state is unchanged. Small and trivially copyable so grammar
/// lookahead copies it per token.
class JsonPrefixValidator {
 public:
  static constexpr uint32_t kMaxDepth = 128;
  static constexpr uint32_t kMaxIntDigits = 200;  // keeps every accepted number finite as double
  static constexpr uint32_t kMaxExpDigits = 2;

  explicit JsonPrefixValidator(JsonKind top = JsonKind::Any) noexcept : top_(top) {}

  /// Returns false (state unchanged) if `c` cannot extend the value.
  bool feed(uint8_t c) noexcept;
  /// Feeds every byte; returns false at the first refused byte (earlier bytes stay consumed).
  bool feed(std::string_view bytes) noexcept;

  /// True when the bytes so far form one complete value (more digits / whitespace may follow).
  bool complete() const noexcept;

  /// A byte `feed()` accepts now that moves toward `complete()`; 0 if already complete at top level.
  uint8_t closing_byte() const noexcept;

 private:
  enum class Mode : uint8_t {
    Value,       // expecting a value (whitespace allowed)
    ValueOrEnd,  // after '[': a value or ']'
    KeyOrEnd,    // after '{': '"' or '}'
    Key,         // after ',' in an object: '"'
    Colon,       // after a key: ':'
    After,       // after a value: ',' / close (container) or only whitespace (top level)
    Str,
    Esc,
    Hex,
    LowBs,
    LowU,
    LowHex,
    Utf8,
    NumMinus,
    NumZero,
    NumInt,
    NumDot,
    NumFrac,
    NumE,
    NumESign,
    NumExp,
    Lit,
  };

  bool in_object() const noexcept;
  bool push(bool is_object) noexcept;
  void pop() noexcept;
  void end_value() noexcept;
  bool start_value(uint8_t c) noexcept;
  bool step_after(uint8_t c) noexcept;
  bool step_number(uint8_t c) noexcept;

  JsonKind top_;
  Mode mode_ = Mode::Value;
  Mode str_ret_ = Mode::After;  // where a closing quote returns (Colon for keys)
  uint8_t lit_id_ = 0;
  uint8_t lit_pos_ = 0;
  uint8_t hex_n_ = 0;
  uint8_t utf8_need_ = 0;
  uint8_t utf8_lo_ = 0x80;
  uint8_t utf8_hi_ = 0xBF;
  uint16_t num_digits_ = 0;
  uint32_t hex_val_ = 0;
  uint32_t depth_ = 0;
  std::array<uint64_t, kMaxDepth / 64> obj_bits_{};  // bit d = container at depth d is an object
};

/// Tool-call grammar compiled from the request's declared tools (Qwen4 XML tool form).
struct ToolGrammarSpec {
  struct Param {
    std::string name;
    bool raw = true;               // string / untyped value: raw text up to `</parameter>`
    JsonKind kind = JsonKind::Any; // JSON kind when !raw
    bool required = false;
  };
  struct Function {
    std::string name;
    std::vector<Param> params;  // sorted by name
    bool open_params = false;   // no usable `properties`: any parameter name, raw values
    uint32_t required_count = 0;
  };
  std::vector<Function> functions;  // sorted by name
  bool require_tool_call = false;   // v1.9 T01 (#448): suppress EOS until >= 1 tool call

  static constexpr size_t kMaxTrackedParams = 128;

  /// Builds the spec; `tool_choice` Specific restricts calls to that function.
  static ToolGrammarSpec from_tools(const std::vector<ToolDefinition>& tools,
                                    const ToolChoice& tool_choice = {});
};

/// Token id -> byte string table plus the structural tag ids, built once per tokenizer.
class GuardVocab {
 public:
  struct Tags {
    uint32_t tool_open = UINT32_MAX;
    uint32_t tool_close = UINT32_MAX;
    uint32_t think_open = UINT32_MAX;
    uint32_t think_close = UINT32_MAX;
    uint32_t im_end = UINT32_MAX;
    uint32_t eos = UINT32_MAX;
    uint32_t im_start = UINT32_MAX;
  };
  struct Entry {
    std::string bytes;
    bool control = false;  // special / added token (no grammar bytes)
  };

  static std::shared_ptr<const GuardVocab> from_tokenizer(const BpeTokenizer& tok);
  static std::shared_ptr<const GuardVocab> from_entries(std::vector<Entry> entries, Tags tags);

  uint32_t size() const noexcept { return static_cast<uint32_t>(offsets_.size()); }
  std::string_view bytes(uint32_t id) const noexcept;
  bool control(uint32_t id) const noexcept { return id >= size() || control_[id] != 0; }
  /// Single-byte token for `b`, or UINT32_MAX.
  uint32_t byte_token(uint8_t b) const noexcept { return byte_token_[b]; }
  const Tags& tags() const noexcept { return tags_; }

 private:
  void finalize();

  std::string arena_;
  std::vector<std::pair<uint32_t, uint32_t>> offsets_;  // (offset, length) into arena_
  std::vector<uint8_t> control_;
  std::array<uint32_t, 256> byte_token_{};
  Tags tags_{};
};

/// Grammar guard for one request: dormant until the `<tool_call>` token id, then constrains the
/// tool body to the Qwen4 form
///   `<function=NAME>` `<parameter=P>` VALUE `</parameter>` ... `</function>` then `</tool_call>`
/// with NAME in the declared tools, P in the function's schema (no duplicates, `required` present
/// before `</function>`), string/untyped VALUEs as raw text and typed VALUEs as JSON of that type.
/// Whitespace between tags is free; control tokens other than `</tool_call>` are refused inside.
class ToolCallGuard final : public TokenConstraint {
 public:
  ToolCallGuard(std::shared_ptr<const GuardVocab> vocab,
                std::shared_ptr<const ToolGrammarSpec> spec,
                const BpeTokenizer* draft_encoder,
                bool starts_in_think,
                bool split_thinking);

  bool active() const noexcept override;
  bool allows(uint32_t token) const noexcept override;
  void accept(uint32_t token) noexcept override;
  uint32_t allowed_prefix(const uint32_t* tokens, uint32_t n) const noexcept override;
  uint32_t propose_drafts(uint32_t* out, uint32_t max_tokens) const override;
  bool drafts_are_forced() const noexcept override;
  /// Ticket 50 (v1.4): returns the full deterministic multi-token forced continuation
  /// (XML literals, unique function/parameter trie suffixes, closing boilerplate, JSON literals)
  /// so Wave 2 (`T53`) can commit forced spans in 1 step.
  std::vector<uint32_t> forced_span_tokens(size_t max_tokens = 32) const;
  uint32_t fallback_token() const noexcept override;

  /// Same answer as `ToolCallStreamParser::in_thinking()` after the same tokens.
  bool in_thinking() const noexcept { return st_.thinking; }

  /// Tokens accepted that were not allowed (engine bug guard; the call is then left unconstrained).
  uint64_t violations() const noexcept { return violations_; }

  /// Diagnostics (ticket 19, NAS run 2: every valid call showed one redraw and nothing said which
  /// token the guard refused). The first few refusals are kept with the guard state they hit.
  void note_refused(uint32_t token) const noexcept override;
  uint64_t refusals() const noexcept { return refusal_count_; }
  /// One line per recorded refusal (token id, bytes, phase, position); empty when none.
  std::string refusal_report() const;

 private:
  enum class Phase : uint8_t {
    Text,
    BodyLead,
    Lit,
    TagOpen,
    FnName,
    FnNameTrail,
    AfterFnTag,
    PName,
    PNameTrail,
    ValueRaw,
    ValueJson,
    AfterParam,
    End,
    Broken,
    ForceToolCallOpen,
    InvokeFnName,
    InvokeParamSep,
    InvokeParamAttr,
    InvokePName,
    InvokeCloseTag,
  };

  struct State {
    Phase phase = Phase::Text;
    bool thinking = false;
    bool has_tool_call = false;
    bool is_invoke = false;
    uint8_t invoke_kmp = 0;
    uint8_t trailing_nl = 0;
    uint16_t req_prose_toks = 0;
    uint8_t lit = 0;
    uint8_t lit_pos = 0;
    uint8_t kmp = 0;
    uint8_t utf8_need = 0;
    uint8_t utf8_lo = 0x80;
    uint8_t utf8_hi = 0xBF;
    uint8_t last_byte = 0;
    uint16_t name_len = 0;
    int32_t fn = -1;
    int32_t param = -1;
    uint32_t lo = 0;
    uint32_t hi = 0;
    uint32_t required_seen = 0;
    std::array<uint64_t, ToolGrammarSpec::kMaxTrackedParams / 64> used{};
    JsonPrefixValidator json{};
    bool tool_tag_pending = false;  // `<tool_call>` right after a backtick, see `tool_tag_use`
    CodeQuoteTracker quote{};  // deploy #4.2: assistant text outside calls and thinking
    ThinkCloseTracker think_close{};  // v2.0 T04: thinking only, same bytes as the stream parser
  };

  bool must_call_tool(const State& s) const noexcept;
  bool is_premature_stop_token(const State& s, uint32_t token) const noexcept;
  bool step_token(State& s, uint32_t token) const noexcept;
  /// Text phase outside thinking: one byte of assistant text (may arm the grammar).
  bool step_text_byte(State& s, char ch) const noexcept;
  static void end_thinking(State& s) noexcept;
  static void open_call(State& s) noexcept;
  bool step_byte(State& s, uint8_t c) const noexcept;
  bool step_name(State& s, uint8_t c, bool params, bool quoted_attr = false) const noexcept;
  void enter_value(State& s) const noexcept;
  bool param_available(const State& s, uint32_t idx) const noexcept;
  bool any_param_left(const State& s) const noexcept;
  bool required_done(const State& s) const noexcept;
  int canonical_byte(const State& s) const noexcept;
  int forced_next_byte(const State& s) const noexcept;
  int closing_byte(const State& s) const noexcept;

  struct Refusal {
    uint32_t token = 0;
    uint64_t accepted_before = 0;  // tokens accepted by this guard before the refusal
    Phase phase = Phase::Text;
    uint8_t last_byte = 0;
    bool thinking = false;
    bool control = false;
    uint8_t text_len = 0;
    char text[24] = {};
  };
  static constexpr size_t kMaxRecordedRefusals = 4;

  std::shared_ptr<const GuardVocab> vocab_;
  std::shared_ptr<const ToolGrammarSpec> spec_;
  const BpeTokenizer* encoder_ = nullptr;
  bool split_thinking_ = true;
  State st_{};
  uint64_t violations_ = 0;
  uint64_t accepted_ = 0;
  mutable std::array<Refusal, kMaxRecordedRefusals> refusals_{};
  mutable uint64_t refusal_count_ = 0;
};

/// Ticket 50 (v1.4): `response_format` (`json_object` or `json_schema`) token constraint.
class JsonSchemaConstraint final : public TokenConstraint {
 public:
  JsonSchemaConstraint(std::shared_ptr<const GuardVocab> vocab,
                       JsonValue schema,
                       uint32_t stop_token,
                       bool starts_in_think = false,
                       bool split_thinking = false);

  bool active() const noexcept override;
  bool allows(uint32_t token) const noexcept override;
  void accept(uint32_t token) noexcept override;
  uint32_t allowed_prefix(const uint32_t* tokens, uint32_t n) const noexcept override;
  uint32_t propose_drafts(uint32_t* out, uint32_t max_tokens) const override;
  bool drafts_are_forced() const noexcept override { return false; }
  uint32_t fallback_token() const noexcept override;

 private:
  bool schema_satisfied() const;
  enum class ThinkStep : uint8_t { Thinking, Json, Refused };
  /// Advances the thinking state past `token`. Json: `token` belongs to the JSON answer.
  ThinkStep step_thinking(bool& in_think, ThinkCloseTracker& close, uint32_t token) const noexcept;

  std::shared_ptr<const GuardVocab> vocab_;
  JsonValue schema_;
  uint32_t stop_token_;
  bool in_think_ = false;
  ThinkCloseTracker think_close_;
  bool split_thinking_ = false;
  bool broken_ = false;
  JsonPrefixValidator validator_;
  std::string buffer_;
};

/// Ticket 40 + v1.9 T01 (#416): composable `TokenConstraint` wrapper that stays completely
/// dormant (`!active()`) during normal `<think>` reasoning and normal post-`</think>` generation,
/// activates for 1-2 tokens to force-close `</think>\n` if `<think>` reaches `force_close_budget`,
/// and permanently forbids a 2nd `<think>` re-open after a forced close.
class ForceCloseThinkConstraint final : public TokenConstraint {
 public:
  ForceCloseThinkConstraint(TokenConstraint* inner,
                            uint32_t think_open_id,
                            uint32_t think_close_id,
                            uint32_t newline_id,
                            bool starts_in_think,
                            bool split_thinking,
                            uint32_t force_close_budget,
                            const GuardVocab* vocab = nullptr) noexcept;

  void notify_closed_by_text() noexcept;
  /// The server kept an accepted `</think>` as quoted reasoning text: thinking goes on and its
  /// budget stays armed. No effect after a forced close.
  void notify_close_was_quoted() noexcept;

  bool active() const noexcept override;
  /// Narrower than `active()`: after a forced close only the `<think>` re-open ban is left, and
  /// `allows()` enforces that on every emitted token, so DFlash2 may draft.
  bool blocks_speculative_block_drafter() const noexcept override;
  bool allows(uint32_t token) const noexcept override;
  void accept(uint32_t token) noexcept override;
  uint32_t allowed_prefix(const uint32_t* tokens, uint32_t n) const noexcept override;
  uint32_t propose_drafts(uint32_t* out, uint32_t max_tokens) const override;
  bool drafts_are_forced() const noexcept override;
  void note_refused(uint32_t token) const noexcept override;
  uint32_t fallback_token() const noexcept override;

 private:
  enum class Phase : uint8_t {
    Monitoring,
    ForceCloseTag,
    ForceNewline,
    Done,
  };

  struct SimState {
    Phase phase;
    bool in_think;
    bool ban_reopen;
    uint8_t reopen_kmp;
    uint32_t think_toks;
  };

  bool step_reopen_kmp(uint8_t& kmp, uint32_t token) const noexcept;
  bool advance_sim(SimState& s, uint32_t token) const noexcept;

  TokenConstraint* inner_ = nullptr;
  const GuardVocab* vocab_ = nullptr;
  uint32_t think_open_id_ = UINT32_MAX;
  uint32_t think_close_id_ = UINT32_MAX;
  uint32_t newline_id_ = UINT32_MAX;
  bool split_thinking_ = true;
  uint32_t think_limit_ = 0u;
  bool in_think_ = false;
  bool ban_reopen_ = false;
  uint8_t reopen_kmp_ = 0u;
  uint32_t think_toks_ = 0u;
  Phase phase_ = Phase::Monitoring;
};

}  // namespace arcjet::server
