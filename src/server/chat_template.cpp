#include "chat_template.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <optional>
#include <string_view>
#include <unordered_map>
#include <utility>

#include "tokenizer.h"

namespace arcjet::server {
namespace {

constexpr std::string_view kOpenTag = "<think>";
constexpr std::string_view kCloseTag = "</think>";

bool ascii_iequals_ct(std::string_view a, std::string_view b) noexcept {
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

bool parse_bool_env_ct(const char* name, bool default_val) noexcept {
  const char* env = std::getenv(name);
  if (env == nullptr || env[0] == '\0') return default_val;
  const std::string_view v(env);
  if (v == "1" || ascii_iequals_ct(v, "true") || ascii_iequals_ct(v, "on")) return true;
  if (v == "0" || ascii_iequals_ct(v, "false") || ascii_iequals_ct(v, "off")) return false;
  static std::mutex warn_mu;
  static const char* warned[8] = {};
  static size_t warned_n = 0;
  bool should_warn = false;
  {
    std::lock_guard<std::mutex> lk(warn_mu);
    bool seen = false;
    for (size_t i = 0; i < warned_n; ++i) {
      if (warned[i] == name || std::strcmp(warned[i], name) == 0) {
        seen = true;
        break;
      }
    }
    if (!seen) {
      if (warned_n < (sizeof(warned) / sizeof(warned[0]))) warned[warned_n++] = name;
      should_warn = true;
    }
  }
  if (should_warn) {
    std::fprintf(stderr,
                 "[arcjet-server] WARNING: invalid %s='%s' (expected 1/true/on or 0/false/off); "
                 "using %s\n",
                 name, env, default_val ? "true" : "false");
  }
  return default_val;
}

bool canonical_tools_enabled() noexcept {
  return parse_bool_env_ct("ARCJET_CANONICAL_TOOLS", true);
}

bool strip_cc_billing_header_enabled() noexcept {
  return parse_bool_env_ct("ARCJET_STRIP_CC_BILLING_HEADER", true);
}

size_t matching_prefix_suffix_len(std::string_view buf, std::string_view tag) noexcept {
  size_t max_check = std::min(buf.size(), tag.size() - 1);
  for (size_t len = max_check; len > 0; --len) {
    if (buf.substr(buf.size() - len) == tag.substr(0, len)) {
      return len;
    }
  }
  return 0;
}

// ---- T08: the exact text of the model's own encoder (encoding_qwen4.py) ----

void append_literal(RenderedPrompt& p, std::string_view text);
void append_content_literals(RenderedPrompt& p, std::string_view content, size_t lead,
                             const std::vector<size_t>& part_offsets, bool official);

// `REASONING_INSTRUCTIONS`. The model knows no `medium`: it reads `high`, its default (our thinking
// budget for medium stays).
void append_effort_line(RenderedPrompt& p, ReasoningEffort effort) {
  if (effort == ReasoningEffort::Medium) effort = ReasoningEffort::High;
  append_literal(p, "Reasoning effort is set to " + std::string(reasoning_effort_name(effort)) + ".");
}

// Python's `str.strip()`: all Unicode white space.
std::string_view py_strip(std::string_view s) noexcept {
  static constexpr std::string_view kSpaces[] = {
      " ", "\n", "\t", "\r", "\v", "\f", "\x1c", "\x1d", "\x1e", "\x1f", "\xc2\x85", "\xc2\xa0",
      "\xe1\x9a\x80", "\xe2\x80\x80", "\xe2\x80\x81", "\xe2\x80\x82", "\xe2\x80\x83", "\xe2\x80\x84",
      "\xe2\x80\x85", "\xe2\x80\x86", "\xe2\x80\x87", "\xe2\x80\x88", "\xe2\x80\x89", "\xe2\x80\x8a",
      "\xe2\x80\xa8", "\xe2\x80\xa9", "\xe2\x80\xaf", "\xe2\x81\x9f", "\xe3\x80\x80"};
  for (bool again = true; again;) {
    again = false;
    for (std::string_view w : kSpaces) {
      if (s.starts_with(w)) {
        s.remove_prefix(w.size());
        again = true;
      }
      if (s.ends_with(w)) {
        s.remove_suffix(w.size());
        again = true;
      }
    }
  }
  return s;
}

// Python's `repr(float)`: the shortest digits that read back as the same number.
std::string py_float(double d) {
  char buf[40];
  int digits = 1;
  for (; digits <= 17; ++digits) {
    std::snprintf(buf, sizeof(buf), "%.*e", digits - 1, d);
    if (std::strtod(buf, nullptr) == d) break;
  }
  const std::string sci(buf);
  const int exp10 = std::atoi(sci.c_str() + sci.find('e') + 1);
  if (exp10 < -4 || exp10 >= 16) return sci;  // same form as Python: 1e-07, 1.5e+16
  std::snprintf(buf, sizeof(buf), "%.*f", std::max(digits - 1 - exp10, 1), d);
  return buf;
}

// A Python dict built from these pairs: a repeated key keeps its first place and its last value.
std::vector<const std::pair<std::string, JsonValue>*> py_items(const JsonValue::Object& obj) {
  std::vector<const std::pair<std::string, JsonValue>*> items;
  std::unordered_map<std::string_view, size_t> at;
  for (const auto& kv : obj) {
    const auto [it, fresh] = at.emplace(kv.first, items.size());
    if (fresh) {
      items.push_back(&kv);
    } else {
      items[it->second] = &kv;
    }
  }
  return items;
}

// Python's `json.dumps(v, ensure_ascii=False)`: ", " and ": " between items.
void py_dump(std::string& out, const JsonValue& v) {
  if (v.is_array()) {
    out.push_back('[');
    const char* sep = "";
    for (const auto& e : v.as_array()) {
      out += sep;
      py_dump(out, e);
      sep = ", ";
    }
    out.push_back(']');
  } else if (v.is_object()) {
    out.push_back('{');
    const char* sep = "";
    for (const auto* kv : py_items(v.as_object())) {
      out += sep;
      out += JsonValue(kv->first).dump();
      out += ": ";
      py_dump(out, kv->second);
      sep = ", ";
    }
    out.push_back('}');
  } else if (v.type() == JsonValue::Type::Double) {
    out += py_float(v.as_double());
  } else {
    out += v.dump();
  }
}

std::string py_dumps(const JsonValue& v) {
  std::string out;
  py_dump(out, v);
  return out;
}

// The tool as the client sent it (`_normalize_tools`). ARCJET_CANONICAL_TOOLS (T40, default on) fixes the
// key order, so that a client that shuffles keys still hits the prefix cache; that is ours.
JsonValue official_tool(const ToolDefinition& tool, bool canonical) {
  const JsonValue* wire_fn = tool.wire.find("function");
  const JsonValue* wire_type = tool.wire.find("type");
  JsonValue::Object fn;
  if (tool.wire.is_object()) {
    fn = (wire_fn != nullptr && wire_fn->is_object()) ? wire_fn->as_object() : tool.wire.as_object();
  } else {
    fn.emplace_back("name", JsonValue(tool.name));
    if (!tool.description.empty()) fn.emplace_back("description", JsonValue(tool.description));
    if (tool.parameters.is_object()) {
      fn.emplace_back("parameters", tool.parameters);
    } else {
      fn.emplace_back("parameters", JsonValue::parse(R"({"properties":{},"type":"object"})").value());
    }
  }
  JsonValue::Object outer;
  if (wire_fn != nullptr && wire_type != nullptr && wire_type->is_string() &&
      wire_type->as_string() == "function") {
    outer = tool.wire.as_object();
  } else {
    outer.emplace_back("type", JsonValue("function"));
    outer.emplace_back("function", JsonValue(nullptr));
  }
  if (canonical) {
    const auto order = [](JsonValue::Object& obj, std::initializer_list<std::string_view> first) {
      obj = canonicalize_json_keys(JsonValue(std::move(obj))).as_object();
      const auto rank = [&](const std::string& k) { return std::find(first.begin(), first.end(), k); };
      std::stable_sort(obj.begin(), obj.end(),
                       [&](const auto& a, const auto& b) { return rank(a.first) < rank(b.first); });
    };
    order(fn, {"name", "description", "parameters"});
    order(outer, {"type", "function"});
  }
  for (auto& [k, v] : outer) {
    if (k == "function") v = JsonValue(fn);
  }
  return JsonValue(std::move(outer));
}

// `_tool_call_segments`: everything between the two tags is one piece of client text.
void append_official_tool_calls(RenderedPrompt& p, const std::vector<ToolCall>& tool_calls) {
  for (const auto& tc : tool_calls) {
    std::string body = "<function=" + tc.name + ">\n";
    const auto add = [&body](const JsonValue& args) {
      for (const auto* kv : py_items(args.as_object())) {
        body += "<parameter=" + kv->first + ">\n";
        body += kv->second.is_string() ? kv->second.as_string() : py_dumps(kv->second);
        body += "\n</parameter>\n";
      }
    };
    // Arguments that are not JSON stop the reference with an error. A server cannot refuse the whole
    // chat for one cut-off call in its history: the call is shown without parameters, as before.
    const auto parsed = JsonValue::parse(tc.arguments_json);
    if (parsed.ok() && parsed.value().is_object()) {
      add(parsed.value());
    } else if (parsed.ok() && parsed.value().is_array()) {
      for (const auto& item : parsed.value().as_array()) {
        if (item.is_object()) add(item);
      }
    }
    p.text += "<tool_call>\n";
    append_literal(p, body + "</function>\n");
    p.text += "</tool_call>";
  }
}

// `_render_assistant`: one tight think block, then text and calls without anything between them.
void append_official_assistant_body(RenderedPrompt& p, const ChatMessage& msg) {
  std::string_view reasoning = msg.reasoning_content;
  std::string_view content = msg.content;
  if (reasoning.empty() && content.starts_with(kOpenTag)) {
    // Ours: a client that keeps the thinking inside the text (--no-split-thinking) sends it back so.
    const size_t close = content.find(kCloseTag);
    reasoning = content.substr(kOpenTag.size(),
                               close == std::string_view::npos ? close : close - kOpenTag.size());
    content = close == std::string_view::npos ? std::string_view{}
                                              : content.substr(close + kCloseTag.size());
  }
  p.text += kOpenTag;
  append_literal(p, py_strip(reasoning));
  p.text += kCloseTag;
  const size_t base = p.text.size();
  content = py_strip(content);
  const size_t lead = content.empty() ? 0u : static_cast<size_t>(content.data() - msg.content.data());
  append_content_literals(p, content, lead, msg.content_part_offsets, /*official=*/true);
  for (size_t off : msg.content_cache_control_offsets) {
    if (off > lead && off - lead < content.size()) p.cache_control_offsets.push_back(base + off - lead);
  }
  append_official_tool_calls(p, msg.tool_calls);
}

// Appends message text and records it as a literal span (adjacent spans are merged).
void append_literal(RenderedPrompt& p, std::string_view text) {
  if (text.empty()) return;
  const size_t b = p.text.size();
  p.text.append(text);
  if (!p.literal_spans.empty() && p.literal_spans.back().second == b) {
    p.literal_spans.back().second = p.text.size();
  } else {
    p.literal_spans.emplace_back(b, p.text.size());
  }
}

// Appends `content` (starting at byte `lead` of `msg.content`) as literal span(s). Under `official`,
// each part boundary in `part_offsets` starts a separate literal span so BPE never merges across parts.
void append_content_literals(RenderedPrompt& p, std::string_view content, size_t lead,
                             const std::vector<size_t>& part_offsets, bool official) {
  if (content.empty()) return;
  if (!official) {
    append_literal(p, content);
    return;
  }
  size_t cur = 0;
  for (size_t off : part_offsets) {
    if (off <= lead) continue;
    const size_t rel = off - lead;
    if (rel >= content.size()) break;
    if (rel > cur) {
      const size_t b = p.text.size();
      p.text.append(content.substr(cur, rel - cur));
      p.literal_spans.emplace_back(b, p.text.size());
      cur = rel;
    }
  }
  if (cur < content.size()) {
    const size_t b = p.text.size();
    p.text.append(content.substr(cur));
    p.literal_spans.emplace_back(b, p.text.size());
  }
}

void append_media_slots(RenderedPrompt& p, const ChatMessage& msg, size_t content_base) {
  if (msg.pictures.empty() && msg.videos.empty()) return;
  if (msg.media_order.size() == msg.pictures.size() + msg.videos.size()) {
    size_t pi = 0u;
    size_t vi = 0u;
    for (uint8_t kind : msg.media_order) {
      if (kind == 0u) {
        const PictureSlot& s = msg.pictures[pi++];
        p.pictures.push_back({content_base + s.offset, s.picture});
        p.media_order.push_back(0u);
      } else {
        const VideoSlot& s = msg.videos[vi++];
        p.videos.push_back({content_base + s.offset, s.video});
        p.media_order.push_back(1u);
      }
    }
    return;
  }
  size_t pi = 0u;
  size_t vi = 0u;
  while (pi < msg.pictures.size() || vi < msg.videos.size()) {
    const bool take_video =
        (pi >= msg.pictures.size()) ||
        (vi < msg.videos.size() && msg.videos[vi].offset < msg.pictures[pi].offset);
    if (take_video) {
      const VideoSlot& s = msg.videos[vi++];
      p.videos.push_back({content_base + s.offset, s.video});
      p.media_order.push_back(1u);
    } else {
      const PictureSlot& s = msg.pictures[pi++];
      p.pictures.push_back({content_base + s.offset, s.picture});
      p.media_order.push_back(0u);
    }
  }
}

void render_tools_block(RenderedPrompt& p,
                        const RenderOptions& options,
                        size_t& im_end_ord,
                        bool late_tool_choice) {
  std::string& out = p.text;
  const bool official = official_prompt_enabled();
  out += "<|im_start|>system\n";
  if (official) {
    append_effort_line(p, options.effort);
  } else {
    out += "Reasoning effort is set to ";
    out += reasoning_effort_name(options.effort);
    out.push_back('.');
  }
  out += "\n\n# Tools\n\n"
         "You may call one or more functions to assist with the user query.\n\n"
         "You are provided with function signatures within <tools></tools> XML tags:\n"
         "<tools>\n";

  const bool canonical = canonical_tools_enabled();
  std::vector<const ToolDefinition*> ordered_tools;
  ordered_tools.reserve(options.tools.size());
  for (const auto& t : options.tools) ordered_tools.push_back(&t);
  if (canonical && ordered_tools.size() > 1) {
    std::stable_sort(ordered_tools.begin(), ordered_tools.end(),
                     [](const ToolDefinition* a, const ToolDefinition* b) {
                       return a->name < b->name;
                     });
  }
  for (const ToolDefinition* tp : ordered_tools) {
    const auto& tool = *tp;
    if (official) {
      append_literal(p, py_dumps(official_tool(tool, canonical)));
      out.push_back('\n');
      continue;
    }
    JsonValue::Object fn;
    fn.emplace_back("name", JsonValue(tool.name));
    if (!tool.description.empty()) {
      fn.emplace_back("description", JsonValue(tool.description));
    }
    if (tool.parameters.is_object()) {
      fn.emplace_back("parameters",
                      canonical ? canonicalize_json_keys(tool.parameters) : tool.parameters);
    } else {
      JsonValue::Object empty_params;
      if (canonical) {
        empty_params.emplace_back("properties", JsonValue(JsonValue::Object{}));
        empty_params.emplace_back("type", JsonValue("object"));
      } else {
        empty_params.emplace_back("type", JsonValue("object"));
        empty_params.emplace_back("properties", JsonValue(JsonValue::Object{}));
      }
      fn.emplace_back("parameters", JsonValue(std::move(empty_params)));
    }
    JsonValue::Object wrapper;
    wrapper.emplace_back("type", JsonValue("function"));
    wrapper.emplace_back("function", JsonValue(std::move(fn)));
    append_literal(p, JsonValue(std::move(wrapper)).dump());
    out.push_back('\n');
  }

  out += "</tools>\n\n"
         "If you choose to call a function, use exactly this format:\n"
         "<tool_call>\n";
  constexpr std::string_view kExample =
      "<function={function-name}>\n"
      "<parameter={parameter-name}>\n"
      "{parameter-value}\n"
      "</parameter>\n"
      "</function>\n";
  if (official) {
    append_literal(p, kExample);
  } else {
    out += kExample;
  }
  out += "</tool_call>";

  if (!late_tool_choice) {
    if (options.tool_choice.mode == ToolChoiceMode::Required) {
      out += "\n\nYou must call at least one function to answer this request.";
    } else if (options.tool_choice.mode == ToolChoiceMode::Specific &&
               !options.tool_choice.specific_name.empty()) {
      out += "\n\nYou must call the function \"";
      append_literal(p, options.tool_choice.specific_name);
      out += "\".";
    }
    if (!options.parallel_tool_calls) {
      out += "\n\nCall at most one function in this turn.";
    }
  }

  out += "<|im_end|>\n";
  if (options.system_cache_control) {
    p.cache_control_offsets.push_back(out.size());
    p.cache_control_im_end_ordinals.push_back(im_end_ord);
  }
  ++im_end_ord;
}

void append_tool_choice_reminder(RenderedPrompt& p, const RenderOptions& options) {
  const bool has_choice =
      options.tool_choice.mode == ToolChoiceMode::Required ||
      (options.tool_choice.mode == ToolChoiceMode::Specific &&
       !options.tool_choice.specific_name.empty()) ||
      !options.parallel_tool_calls;
  if (!has_choice) return;
  std::string& out = p.text;
  out += "<|im_start|>system\n";
  bool need_sep = false;
  if (options.tool_choice.mode == ToolChoiceMode::Required) {
    out += "You must call at least one function to answer this request.";
    need_sep = true;
  } else if (options.tool_choice.mode == ToolChoiceMode::Specific &&
             !options.tool_choice.specific_name.empty()) {
    out += "You must call the function \"";
    append_literal(p, options.tool_choice.specific_name);
    out += "\".";
    need_sep = true;
  }
  if (!options.parallel_tool_calls) {
    if (need_sep) out += "\n\n";
    out += "Call at most one function in this turn.";
  }
  out += "<|im_end|>\n";
}

void append_tool_calls_xml(RenderedPrompt& p, const std::vector<ToolCall>& tool_calls) {
  std::string& out = p.text;
  for (size_t i = 0; i < tool_calls.size(); ++i) {
    const auto& tc = tool_calls[i];
    if (i > 0) out.push_back('\n');
    out += "<tool_call>\n<function=";
    append_literal(p, tc.name);
    out += ">\n";

    if (!tc.arguments_json.empty()) {
      auto parsed = JsonValue::parse(tc.arguments_json);
      if (parsed.ok() && parsed.value().is_object()) {
        for (const auto& [arg_name, arg_val] : parsed.value().as_object()) {
          out += "<parameter=";
          append_literal(p, arg_name);
          out += ">\n";
          if (arg_val.is_string()) {
            append_literal(p, arg_val.as_string());
          } else {
            append_literal(p, arg_val.dump());
          }
          out += "\n</parameter>\n";
        }
      }
    }

    out += "</function>\n</tool_call>";
  }
}

// Reorders consecutive `role: "tool"` messages to match the preceding assistant's
// `tool_calls[].id` order when every `tool_call_id` in the run resolves (matching
// Qwen4-35B-A3B's official Jinja template).
std::vector<const ChatMessage*> reorder_tool_results(
    const std::vector<ChatMessage>& messages) {
  std::vector<const ChatMessage*> ordered;
  ordered.reserve(messages.size());

  std::vector<std::string> call_ids;
  struct PendingTool {
    size_t position = 0;
    const ChatMessage* msg = nullptr;
  };
  std::vector<PendingTool> pending;
  bool unresolved = false;

  auto flush_pending = [&]() {
    if (pending.empty()) return;
    if (!unresolved) {
      std::stable_sort(pending.begin(), pending.end(),
                       [](const PendingTool& a, const PendingTool& b) {
                         return a.position < b.position;
                       });
    }
    for (const auto& item : pending) {
      ordered.push_back(item.msg);
    }
    pending.clear();
    unresolved = false;
  };

  for (const auto& msg : messages) {
    if (msg.role != "tool") {
      flush_pending();
      if (msg.role == "assistant") {
        call_ids.clear();
        for (const auto& tc : msg.tool_calls) {
          if (!tc.id.empty()) {
            call_ids.push_back(tc.id);
          }
        }
      }
      ordered.push_back(&msg);
    } else {
      std::optional<size_t> matched_pos;
      if (!msg.tool_call_id.empty()) {
        for (size_t i = 0; i < call_ids.size(); ++i) {
          if (call_ids[i] == msg.tool_call_id) {
            matched_pos = i;
            break;
          }
        }
      }
      if (!matched_pos.has_value()) {
        unresolved = true;
      }
      pending.push_back({matched_pos.value_or(0), &msg});
    }
  }
  flush_pending();
  return ordered;
}

}  // namespace

std::string_view trim_like_official_prompt(std::string_view s) noexcept { return py_strip(s); }

std::string tool_arguments_json(const JsonValue& arguments) {
  return official_prompt_enabled() ? py_dumps(arguments) : arguments.dump();
}

std::string message_reasoning(const JsonValue& message) {
  const JsonValue* r = message.find("reasoning_content");
  const bool official = official_prompt_enabled();
  if (r == nullptr && official) r = message.find("reasoning");
  if (r == nullptr) return {};
  if (r->is_string()) return r->as_string();
  std::string out;
  if (official && r->is_array()) {
    for (const auto& part : r->as_array()) {
      const JsonValue* text = part.find("text");
      if (part.is_string()) {
        out += part.as_string();
      } else if (text != nullptr && text->is_string()) {
        out += text->as_string();
      }
    }
  }
  return out;
}

JsonValue canonicalize_json_keys(const JsonValue& val) {
  if (val.is_object()) {
    const auto& src = val.as_object();
    JsonValue::Object sorted;
    sorted.reserve(src.size());
    for (const auto& [k, v] : src) {
      sorted.emplace_back(k, canonicalize_json_keys(v));
    }
    std::stable_sort(sorted.begin(), sorted.end(),
                     [](const auto& a, const auto& b) { return a.first < b.first; });
    return JsonValue(std::move(sorted));
  }
  if (val.is_array()) {
    const auto& src = val.as_array();
    JsonValue::Array arr;
    arr.reserve(src.size());
    for (const auto& elem : src) {
      arr.push_back(canonicalize_json_keys(elem));
    }
    return JsonValue(std::move(arr));
  }
  return val;
}

std::string_view strip_cc_billing_header(std::string_view text) noexcept {
  if (!strip_cc_billing_header_enabled()) return text;
  constexpr std::string_view kPrefix = "x-anthropic-billing-header:";
  while (text.size() >= kPrefix.size() &&
         ascii_iequals_ct(text.substr(0, kPrefix.size()), kPrefix)) {
    const size_t nl = text.find('\n');
    const std::string_view line = (nl == std::string_view::npos) ? text : text.substr(0, nl);
    if (line.find("cc_version=") == std::string_view::npos) break;
    if (nl == std::string_view::npos) {
      return std::string_view{};
    }
    text.remove_prefix(nl + 1u);
    if (text.size() >= 2u && text[0] == '\r' && text[1] == '\n') {
      text.remove_prefix(2u);
    } else if (!text.empty() && text[0] == '\n') {
      text.remove_prefix(1u);
    }
  }
  return text;
}

Result<ReasoningEffort> parse_reasoning_effort(std::string_view s) {
  if (s == "off" || s == "none") return Result<ReasoningEffort>::Ok(ReasoningEffort::Off);
  if (s == "low" || s == "minimal") return Result<ReasoningEffort>::Ok(ReasoningEffort::Low);
  if (s == "medium") return Result<ReasoningEffort>::Ok(ReasoningEffort::Medium);
  if (s == "high") return Result<ReasoningEffort>::Ok(ReasoningEffort::High);
  if (s == "xhigh" || s == "max") return Result<ReasoningEffort>::Ok(ReasoningEffort::XHigh);
  return Result<ReasoningEffort>::Err(
      ErrorCode::INVALID_ARGUMENT,
      "Invalid reasoning_effort (expected off, low, medium, high, or xhigh)");
}

std::string_view reasoning_effort_name(ReasoningEffort effort) noexcept {
  switch (effort) {
    case ReasoningEffort::Off:
      return "off";
    case ReasoningEffort::Low:
      return "low";
    case ReasoningEffort::Medium:
      return "medium";
    case ReasoningEffort::High:
      return "high";
    case ReasoningEffort::XHigh:
      return "xhigh";
  }
  return "high";
}

Result<std::string> ChatTemplate::render(const std::vector<ChatMessage>& messages,
                                         ReasoningEffort effort,
                                         bool add_generation_prompt) {
  RenderOptions opts;
  opts.effort = effort;
  opts.add_generation_prompt = add_generation_prompt;
  return render(messages, opts);
}

Result<std::string> ChatTemplate::render(const std::vector<ChatMessage>& messages,
                                         const RenderOptions& options) {
  auto r = render_prompt(messages, options);
  if (!r.ok()) return Result<std::string>::Err(r.error(), r.message());
  return Result<std::string>::Ok(std::move(r.value().text));
}

Result<RenderedPrompt> ChatTemplate::render_prompt(const std::vector<ChatMessage>& messages,
                                                   const RenderOptions& options) {
  const bool emit_tools =
      !options.tools.empty() && options.tool_choice.mode != ToolChoiceMode::None;

  RenderedPrompt p;
  const bool official = official_prompt_enabled();
  if (!official && messages.empty() && !options.add_generation_prompt && !emit_tools) {
    return Result<RenderedPrompt>::Ok(std::move(p));
  }

  std::string& out = p.text;
  const auto ordered = reorder_tool_results(messages);
  const bool prefix_opt_layout = parse_bool_env_ct("ARCJET_PREFIX_OPTIMIZED_LAYOUT", false);
  const bool late_tool_choice =
      options.late_tool_choice || parse_bool_env_ct("ARCJET_LATE_TOOL_CHOICE", false) ||
      prefix_opt_layout;
  size_t im_end_ord = 0;

  auto emit_sys_or_user = [&](const ChatMessage& msg) {
    const bool is_sys = (msg.role == "system" || msg.role == "developer");
    std::string_view content =
        is_sys ? strip_cc_billing_header(msg.content) : std::string_view(msg.content);
    if (is_sys && !msg.content.empty() && content.empty()) {
      return;
    }
    const size_t lead_trimmed =
        (!msg.content.empty() && content.data() >= msg.content.data())
            ? static_cast<size_t>(content.data() - msg.content.data())
            : 0u;
    std::string_view mapped_role =
        (msg.role == "developer") ? std::string_view("system") : std::string_view(msg.role);
    out += "<|im_start|>";
    out.append(mapped_role);
    out.push_back('\n');
    const size_t content_base = out.size();
    append_content_literals(p, content, lead_trimmed, msg.content_part_offsets, official);
    append_media_slots(p, msg, content_base);
    bool end_cc = msg.cache_control;
    for (size_t off : msg.content_cache_control_offsets) {
      const size_t rel = (off > lead_trimmed) ? (off - lead_trimmed) : 0u;
      if (rel > 0 && rel < content.size()) {
        p.cache_control_offsets.push_back(content_base + rel);
      } else if (rel >= content.size() && content.size() > 0) {
        end_cc = true;
      }
    }
    out += "<|im_end|>\n";
    if (end_cc) {
      p.cache_control_offsets.push_back(out.size());
      p.cache_control_im_end_ordinals.push_back(im_end_ord);
    }
    ++im_end_ord;
  };

  if (official && !emit_tools) {  // with tools the line opens their system turn
    out += "<|im_start|>system\n";
    append_effort_line(p, options.effort);
    out += "<|im_end|>\n";
    p.effort_turn = true;
    ++im_end_ord;
  }

  size_t leading_sys_end = 0;
  if (prefix_opt_layout && emit_tools) {
    while (leading_sys_end < ordered.size()) {
      const auto& role = ordered[leading_sys_end]->role;
      if (role != "system" && role != "developer") break;
      emit_sys_or_user(*ordered[leading_sys_end]);
      ++leading_sys_end;
    }
  }

  if (emit_tools) {
    render_tools_block(p, options, im_end_ord, late_tool_choice);
  }

  for (size_t idx = leading_sys_end; idx < ordered.size(); ++idx) {
    const auto& msg = *ordered[idx];
    if (msg.role == "system" || msg.role == "developer" || msg.role == "user") {
      emit_sys_or_user(msg);
    } else if (msg.role == "assistant") {
      out += "<|im_start|>assistant\n";
      const size_t body_start = out.size();
      if (official) {
        append_official_assistant_body(p, msg);
      } else if (!msg.reasoning_content.empty()) {
        out += "<think>";
        append_literal(p, msg.reasoning_content);
        out += "</think>";
        if (msg.content.empty() ? !msg.tool_calls.empty() : msg.content.front() != '\n') {
          out.push_back('\n');
        }
        const size_t content_base = out.size();
        append_literal(p, msg.content);
        for (size_t off : msg.content_cache_control_offsets) {
          if (off > 0 && off < msg.content.size()) {
            p.cache_control_offsets.push_back(content_base + off);
          }
        }
      } else if (msg.content.rfind("<think>", 0) == 0) {
        // Client sent the reasoning inline: its leading `<think>` and first `</think>` are the
        // template's structure; everything else is text.
        const std::string_view c = msg.content;
        const size_t close = c.find("</think>", 7);
        out += "<think>";
        if (close == std::string_view::npos) {
          append_literal(p, c.substr(7));
        } else {
          append_literal(p, c.substr(7, close - 7));
          const std::string_view rest = c.substr(close + 8);
          out += "</think>";
          if (rest.empty() ? !msg.tool_calls.empty() : rest.front() != '\n') {
            out.push_back('\n');
          }
          append_literal(p, rest);
        }
      } else {
        out += "<think></think>";
        const size_t content_base = out.size();
        append_literal(p, msg.content);
        for (size_t off : msg.content_cache_control_offsets) {
          if (off > 0 && off < msg.content.size()) {
            p.cache_control_offsets.push_back(content_base + off);
          }
        }
      }
      if (!official && !msg.tool_calls.empty()) {
        append_tool_calls_xml(p, msg.tool_calls);
      }
      const size_t body_end = out.size();
      p.assistant_spans.push_back(
          {body_start, body_end, idx, msg.reasoning_content, msg.content, msg.tool_calls});
      out += "<|im_end|>\n";
      if (msg.cache_control) {
        p.cache_control_offsets.push_back(out.size());
        p.cache_control_im_end_ordinals.push_back(im_end_ord);
      }
      ++im_end_ord;
    } else if (msg.role == "tool") {
      out += "<|im_start|>tool\n";
      append_media_slots(p, msg, out.size());
      append_content_literals(p, msg.content, 0u, msg.content_part_offsets, official);
      if (official && msg.content.empty()) {  // still two pieces of template text: no token across
        p.literal_spans.emplace_back(out.size(), out.size());
      }
      out += "\n<|im_end|>\n";
      if (msg.cache_control) {
        p.cache_control_offsets.push_back(out.size());
        p.cache_control_im_end_ordinals.push_back(im_end_ord);
      }
      ++im_end_ord;
    } else {
      return Result<RenderedPrompt>::Err(ErrorCode::INVALID_ARGUMENT,
                                         "Unsupported chat message role: " + msg.role);
    }
  }

  if (emit_tools && late_tool_choice) {
    append_tool_choice_reminder(p, options);
  }

  if (options.add_generation_prompt) {
    out += "<|im_start|>assistant\n<think>";
    if (options.effort == ReasoningEffort::Off) {
      out += "</think>";
    }
  }
  return Result<RenderedPrompt>::Ok(std::move(p));
}

ThinkChunk ThinkStreamSplitter::push(std::string_view text) {
  ThinkChunk out;
  if (text.empty()) return out;

  if (!split_enabled_) {
    out.content.assign(text);
    return out;
  }

  buffer_.append(text);
  while (!buffer_.empty()) {
    std::string_view tag = in_think_ ? kCloseTag : kOpenTag;
    auto pos = buffer_.find(tag);
    if (pos != std::string::npos) {
      if (in_think_) {
        out.reasoning_content.append(buffer_, 0, pos);
      } else {
        out.content.append(buffer_, 0, pos);
      }
      buffer_.erase(0, pos + tag.size());
      in_think_ = !in_think_;
      continue;
    }

    size_t hold = matching_prefix_suffix_len(buffer_, tag);
    size_t emit_len = buffer_.size() - hold;
    if (emit_len > 0) {
      if (in_think_) {
        out.reasoning_content.append(buffer_, 0, emit_len);
      } else {
        out.content.append(buffer_, 0, emit_len);
      }
      buffer_.erase(0, emit_len);
    }
    break;
  }
  return out;
}

ThinkChunk ThinkStreamSplitter::flush() {
  ThinkChunk out;
  if (buffer_.empty()) return out;
  if (!split_enabled_ || !in_think_) {
    out.content = std::move(buffer_);
  } else {
    out.reasoning_content = std::move(buffer_);
  }
  buffer_.clear();
  return out;
}

}  // namespace arcjet::server
