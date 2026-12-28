#pragma once

#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "arcjet/types.h"
#include "json.h"
#include "video_parts.h"

namespace arcjet::server {

enum class ReasoningEffort {
  Off = 0,
  Low = 1,
  Medium = 2,
  High = 3,
  XHigh = 4,
};

Result<ReasoningEffort> parse_reasoning_effort(std::string_view s);
std::string_view reasoning_effort_name(ReasoningEffort effort) noexcept;

struct ToolCall {
  std::string id;
  std::string name;
  std::string arguments_json;
};

struct ToolDefinition {
  std::string name;
  std::string description;
  JsonValue parameters;
  JsonValue wire = {};  // T08: the tool object as an OpenAI client sent it (null: build it from the above)
};

enum class ToolChoiceMode {
  Auto,
  None,
  Required,
  Specific,
};

struct ToolChoice {
  ToolChoiceMode mode = ToolChoiceMode::Auto;
  std::string specific_name;
};

/// V07: a picture between two bytes of a text: before `offset`, picture number `picture` of the request.
struct PictureSlot {
  size_t offset = 0;
  size_t picture = 0;
};

struct ChatMessage {
  std::string role;
  std::string content;
  std::string reasoning_content;
  std::vector<ToolCall> tool_calls = {};
  std::string tool_call_id = {};
  std::string name = {};
  bool cache_control = false;
  std::vector<size_t> content_cache_control_offsets = {};
  std::vector<PictureSlot> pictures = {};  // V07: places in `content` (user and tool messages)
  std::vector<VideoSlot> videos = {};      // 11e: places in `content` (user and tool messages)
  std::vector<uint8_t> media_order = {};   // 11e: 0 = picture, 1 = video in original part order
  std::vector<size_t> content_part_offsets = {};  // T08: interior byte offsets in `content` where a new part starts
};

struct RenderOptions {
  ReasoningEffort effort = ReasoningEffort::High;
  bool add_generation_prompt = true;
  std::vector<ToolDefinition> tools = {};
  ToolChoice tool_choice = {};
  bool parallel_tool_calls = true;
  bool system_cache_control = false;
  bool late_tool_choice = false;
};

/// A rendered prompt plus the byte ranges that hold message text (deploy #4.2). Tag text inside a
/// literal span is encoded as ordinary text (`BpeTokenizer::encode_prompt`); only the template's
/// own structure produces tag tokens.
struct RenderedPrompt {
  struct AssistantSpan {
    size_t content_start = 0;
    size_t content_end = 0;
    size_t msg_index = 0;
    std::string reasoning;
    std::string content;
    std::vector<ToolCall> tool_calls;
  };
  std::string text;
  /// T08: the prompt starts with a system turn that only names the reasoning effort.
  bool effort_turn = false;
  std::vector<std::pair<size_t, size_t>> literal_spans;  // sorted, disjoint `[begin, end)`
  std::vector<size_t> cache_control_offsets;
  std::vector<size_t> cache_control_im_end_ordinals;
  std::vector<AssistantSpan> assistant_spans;
  /// V07: where the pictures go in `text`, ascending. The text itself never mentions them.
  std::vector<PictureSlot> pictures;
  /// 11e: where the videos go in `text`, ascending. The text itself never mentions them.
  std::vector<VideoSlot> videos;
  /// 11e: 0 = picture, 1 = video in exact rendered media order (disambiguates identical byte offsets).
  std::vector<uint8_t> media_order;
};

/// Ticket 40: Recursively sorts JSON object keys lexicographically (preserving array element order).
JsonValue canonicalize_json_keys(const JsonValue& val);

/// Ticket 40: Strips leading standalone `x-anthropic-billing-header: cc_version=...` line(s)
/// from a system prompt string when `ARCJET_STRIP_CC_BILLING_HEADER` is enabled (default ON).
std::string_view strip_cc_billing_header(std::string_view text) noexcept;

/// T08: `s` without outer white space, as the official prompt writes an old answer (Python's `str.strip()`).
std::string_view trim_like_official_prompt(std::string_view s) noexcept;

/// T08: tool-call arguments given as a JSON object, as the text to keep in `ToolCall::arguments_json`
/// (numbers keep their form: 1.0 stays 1.0).
std::string tool_arguments_json(const JsonValue& arguments);

/// T08: the reasoning of an OpenAI assistant message: `reasoning_content`, or its alias `reasoning`; a
/// string or text parts, like the model's own encoder.
std::string message_reasoning(const JsonValue& message);

/// Renders OpenAI / Anthropic chat messages using the verified `Qwen/Qwen4-35B-A3B`
/// chat & tool-calling template (`tokenizer.chat_template` from `Qwen4-35B-A3B` GGUF).
class ChatTemplate {
 public:
  static Result<std::string> render(const std::vector<ChatMessage>& messages,
                                    ReasoningEffort effort = ReasoningEffort::High,
                                    bool add_generation_prompt = true);

  static Result<std::string> render(const std::vector<ChatMessage>& messages,
                                    const RenderOptions& options);

  /// Same text as `render()`, plus the literal spans: system/developer/user content, assistant
  /// content and reasoning, tool-call names and argument values, tool results, tool definitions.
  static Result<RenderedPrompt> render_prompt(const std::vector<ChatMessage>& messages,
                                              const RenderOptions& options);
};

struct ThinkChunk {
  std::string reasoning_content;
  std::string content;
};

/// Incremental streaming parser splitting `<think>...</think>` blocks into
/// `reasoning_content` vs `content` without splitting tag boundaries across chunks.
class ThinkStreamSplitter {
 public:
  explicit ThinkStreamSplitter(bool starts_in_think, bool split_enabled = true)
      : in_think_(starts_in_think), split_enabled_(split_enabled) {}

  ThinkChunk push(std::string_view text);
  ThinkChunk flush();

 private:
  bool in_think_;
  bool split_enabled_;
  std::string buffer_;
};

}  // namespace arcjet::server
