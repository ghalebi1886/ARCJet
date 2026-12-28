#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "chat_template.h"
#include "code_quote.h"
#include "json.h"

namespace arcjet::server {

/// Maps `tool_name -> param_name -> JSON Schema "type"` (e.g. `"string"`, `"integer"`).
using ToolParamTypes =
    std::unordered_map<std::string, std::unordered_map<std::string, std::string>>;

/// Extracts per-parameter JSON Schema types from tool definitions for schema-aware coercion.
ToolParamTypes build_tool_param_types(const std::vector<ToolDefinition>& tools);

struct ParsedToolCall {
  size_t index = 0;
  std::string id;
  std::string name;
  JsonValue arguments_object;  // Guaranteed Type::Object
  std::string arguments_json;  // Guaranteed valid RFC 8259 JSON object string
};

struct ToolDeltaItem {
  enum class Kind : uint8_t { Start = 0, ArgsDelta = 1, Finish = 2 };
  Kind kind = Kind::ArgsDelta;
  size_t call_index = 0;
  std::string call_id;
  std::string call_name;
  std::string args_delta;
  bool has_call = false;
  ParsedToolCall call;
};

struct ToolStreamEvent {
  std::string reasoning_content;
  std::string content;
  std::vector<ParsedToolCall> tool_calls;
  std::vector<ToolDeltaItem> tool_events;
  // Legacy single-call convenience fields (populated alongside `tool_events`).
  bool tool_call_started = false;
  size_t started_call_index = 0;
  std::string started_call_id;
  std::string started_call_name;
  std::string tool_args_delta;
  size_t args_delta_call_index = 0;
};

/// Structural tags recognised by token id (`<think>`, `</think>`, `<tool_call>`, `</tool_call>`).
enum class StreamTag : uint8_t { ThinkOpen, ThinkClose, ToolOpen, ToolClose };

/// Token-boundary-safe incremental streaming parser separating `<think>...</think>`,
/// plain assistant text, and one or more `<tool_call>...</tool_call>` blocks.
///
/// Supports Qwen4-35B-A3B's primary native XML syntax:
///   `<tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>\n</tool_call>`
/// as well as JSON fallback:
///   `<tool_call>{"name": "...", "arguments": {...}}</tool_call>`
///
/// Guarantees zero raw `<tool_call>` / `</tool_call>` tag leakage into `content` and
/// guarantees every emitted `ParsedToolCall` carries valid RFC 8259 JSON object arguments.
///
/// With `token_tags = true` (what `arcjet-server` uses) the tags are recognised by token id via
/// `push_tag()`; text inside a token-tagged call and inside thinking is never scanned for tags.
/// Second line of defence (deploy #4, 2026-12-11): a *complete* `<tool_call>...</tool_call>` block
/// spelled with ordinary text tokens in assistant text is returned as a tool call only when its
/// body parses and names a declared tool (a key of `param_types`); otherwise it stays text
/// verbatim. Only the XML form is recognised; text is held back only while it can still become
/// `<tool_call> <function=DECLARED>...`, and released as text as soon as it cannot.
/// Deploy #4.2: a `<tool_call>` (tag token or text, either mode) that arrives inside Markdown code
/// in assistant text (an inline `span` or a ``` fence, see `CodeQuoteTracker`) is a quotation and
/// stays text; the T19 guard applies the same rule so the two never disagree.
class ToolCallStreamParser {
 public:
  ToolCallStreamParser(bool starts_in_think, bool split_thinking, bool parse_tools,
                       std::string id_prefix = "call_",
                       ToolParamTypes param_types = {},
                       bool token_tags = false,
                       bool incremental_tool_deltas = true);

  ToolStreamEvent push(std::string_view text);
  /// Token-tag mode only: a structural tag token. A tag that has no meaning in the current state
  /// (e.g. `<tool_call>` inside thinking) is kept as its literal text.
  ToolStreamEvent push_tag(StreamTag tag);
  /// A control token that is not one of the four tags, with the text the detokenizer shows for it
  /// (often none). `ToolCallGuard` sees only "some control token": it separates what comes before from
  /// what comes after and never completes or opens anything, so the parser treats it the same way.
  ToolStreamEvent push_control(std::string_view shown);
  ToolStreamEvent flush();

  size_t tool_call_count() const noexcept { return next_index_; }
  bool in_thinking() const noexcept { return state_ == State::InThink; }
  /// Inside a `<tool_call>` block, or right after a tag that may still open one.
  bool in_tool_call() const noexcept { return state_ == State::InToolCall || tool_tag_pending_; }
  /// Outside thinking: a tag arriving now would be quoted inside Markdown code.
  bool in_code() const noexcept { return state_ == State::InText && quote_.quoted(); }
  /// Whether a control token (or the end of the stream) arriving now would sit inside thinking.
  /// Differs from `in_thinking()` only while a possibly quoted `</think>` is undecided.
  bool in_thinking_at_boundary() const noexcept {
    return in_thinking() && (!think_close_.pending() ||
                             think_close_.at_boundary() == ThinkCloseTracker::Verdict::Quoted);
  }
  /// How many `</think>` tags were kept as reasoning text because they were quoted.
  uint32_t quoted_think_closes() const noexcept { return quoted_think_closes_; }

 private:
  enum class State {
    InThink,
    InText,
    InToolCall,
  };

  bool parse_tool_call_body(std::string_view body, ParsedToolCall& out);
  /// Token-tag mode, text-spelled block: emits a call (declared tool) or the literal text.
  void finish_spelled_call(bool closed, ToolStreamEvent& ev);
  bool declared(const std::string& name) const { return param_types_.count(name) != 0; }
  /// False once the spelled body can no longer become `<function=DECLARED>` (stop holding text).
  bool spelled_viable() const;
  bool parse_xml_tool_call(std::string_view body, ParsedToolCall& out);
  bool parse_json_tool_call(std::string_view body, ParsedToolCall& out);
  std::string make_call_id(size_t index) const;
  /// Appends assistant text to `ev.content` and advances the code-quote tracker over it.
  void emit_text(ToolStreamEvent& ev, std::string_view text);

  void emit_reasoning(ToolStreamEvent& ev, std::string_view text);
  /// Applies the verdict on a pending `</think>`. Closed leaves the backticks seen after the tag at
  /// the front of `buffer_`: they belong to the answer.
  void settle_think_close(ToolStreamEvent& ev, ThinkCloseTracker::Verdict verdict);
  /// Feeds text to a pending `</think>`; returns how much of `text` the decision consumed.
  size_t resolve_think_close(ToolStreamEvent& ev, std::string_view text);
  /// Ends the wait on a `<tool_call>` that directly followed a backtick (see `tool_tag_use`).
  void settle_tool_tag(ToolStreamEvent& ev, bool is_call);

  void reset_incremental_state();
  void process_incremental_tool(ToolStreamEvent& ev, bool closing);

  enum class IncStage : uint8_t {
    WaitFnOpen = 0,
    WaitFnClose = 1,
    WaitParamOrFnClose = 2,
    WaitParamLeadNl = 3,
    InParamVal = 4,
    Done = 5,
  };

  struct IncToolState {
    IncStage stage = IncStage::WaitFnOpen;
    size_t scan_pos = 0;
    bool started_emitted = false;
    bool closed_emitted = false;
    bool any_param_emitted = false;
    bool current_param_string = true;
    size_t call_index = 0;
    std::string call_id;
    std::string fn_name;
    std::string current_param_name;
    std::string raw_param_accum;
    std::string val_tail;
  };

  State state_;
  bool split_thinking_;
  bool parse_tools_;
  bool token_tags_ = false;
  bool incremental_tool_deltas_ = true;
  std::string id_prefix_;
  ToolParamTypes param_types_;
  uint64_t id_nonce_ = 0;
  size_t next_index_ = 0;
  std::string buffer_;
  std::string tool_buf_;
  IncToolState inc_;
  bool spelled_ = false;  // token-tag mode: the open call began as text, not a tag token
  CodeQuoteTracker quote_;  // assistant text only (not thinking, not call bodies)
  ThinkCloseTracker think_close_;  // thinking only
  bool tool_tag_pending_ = false;
  std::string tool_tag_blanks_;  // blanks seen after the pending tag
  uint32_t quoted_think_closes_ = 0;
};

}  // namespace arcjet::server
