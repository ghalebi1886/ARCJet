#include "tool_parser.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <string_view>
#include <random>
#include <utility>

namespace arcjet::server {
namespace {

constexpr std::string_view kThinkOpen = "<think>";
constexpr std::string_view kThinkClose = "</think>";
constexpr std::string_view kToolOpen = "<tool_call>";
constexpr std::string_view kToolClose = "</tool_call>";
constexpr std::string_view kInvokeOpen = "<invoke";
constexpr std::string_view kInvokeClose = "</invoke>";
constexpr std::string_view kFnCloseTag = "</function>";
constexpr std::string_view kParamWord = "<parameter";
constexpr std::string_view kParamCloseTag = "</parameter>";

constexpr bool is_xml_ws(char c) noexcept {
  return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

bool is_bare_invoke_buf(std::string_view s) noexcept {
  return s.size() >= kInvokeOpen.size() && s.substr(0, kInvokeOpen.size()) == kInvokeOpen;
}

// Finds `<invoke` immediately followed by at least one whitespace character (`<invoke ...>`).
size_t find_bare_invoke(std::string_view buf, size_t from = 0) noexcept {
  size_t pos = from;
  while (pos < buf.size()) {
    const size_t hit = buf.find(kInvokeOpen, pos);
    if (hit == std::string_view::npos) return std::string_view::npos;
    const size_t after = hit + kInvokeOpen.size();
    if (after == buf.size()) return std::string_view::npos;  // held back until 8th byte arrives
    if (is_xml_ws(buf[after])) return hit;
    pos = after;
  }
  return std::string_view::npos;
}

// Trailing bytes of `buf` that could still become `<invoke` + whitespace.
size_t hold_bare_invoke_len(std::string_view buf) noexcept {
  if (buf.size() >= kInvokeOpen.size() &&
      buf.substr(buf.size() - kInvokeOpen.size()) == kInvokeOpen) {
    return kInvokeOpen.size();
  }
  if (kInvokeOpen.size() <= 1 || buf.empty()) return 0;
  const size_t max_check = std::min(buf.size(), kInvokeOpen.size() - 1);
  for (size_t len = max_check; len > 0; --len) {
    if (buf.substr(buf.size() - len) == kInvokeOpen.substr(0, len)) return len;
  }
  return 0;
}

// Parses either `<function=NAME>` or `<invoke name="NAME">` starting at or after `from`.
// Returns 1 on complete match, 0 if an opening tag was found at >= `from` but is not yet closed
// by `>`, or -1 if no opening tag exists (or a candidate `<invoke ...>` had invalid attribute syntax).
int parse_xml_fn_open(std::string_view s, size_t from, size_t* tag_pos_out,
                      size_t* after_gt_out, std::string_view* name_out) noexcept {
  constexpr std::string_view kFnPrefix = "<function=";
  const size_t fn_pos = s.find(kFnPrefix, from);
  const size_t inv_pos = find_bare_invoke(s, from);
  if (fn_pos == std::string_view::npos && inv_pos == std::string_view::npos) return -1;
  if (fn_pos < inv_pos) {
    if (tag_pos_out) *tag_pos_out = fn_pos;
    const size_t gt = s.find('>', fn_pos + kFnPrefix.size());
    if (gt == std::string_view::npos) return 0;
    if (after_gt_out) *after_gt_out = gt + 1;
    if (name_out) {
      size_t b = fn_pos + kFnPrefix.size();
      while (b < gt && is_xml_ws(s[b])) ++b;
      size_t e = gt;
      while (e > b && is_xml_ws(s[e - 1])) --e;
      *name_out = s.substr(b, e - b);
    }
    return 1;
  }
  if (tag_pos_out) *tag_pos_out = inv_pos;
  size_t i = inv_pos + kInvokeOpen.size();
  while (i < s.size() && is_xml_ws(s[i])) ++i;
  constexpr std::string_view kAttr = "name=";
  if (s.size() - i < kAttr.size()) {
    return (s.substr(i) == kAttr.substr(0, s.size() - i)) ? 0 : -1;
  }
  if (s.substr(i, kAttr.size()) != kAttr) return -1;
  i += kAttr.size();
  if (i >= s.size()) return 0;
  const char q = s[i];
  if (q != '"' && q != '\'') return -1;
  const size_t q_end = s.find(q, i + 1);
  if (q_end == std::string_view::npos) return 0;
  size_t j = q_end + 1;
  while (j < s.size() && is_xml_ws(s[j])) ++j;
  if (j >= s.size()) return 0;
  if (s[j] != '>') return -1;
  if (after_gt_out) *after_gt_out = j + 1;
  if (name_out) *name_out = s.substr(i + 1, q_end - (i + 1));
  return 1;
}

// Parses either `<parameter=PNAME>` or `<parameter name="PNAME">` at or after `from`.
// Returns 1 on complete match, 0 if an opening `<parameter` tag is still incomplete, -1 if none.
int parse_xml_param_open(std::string_view s, size_t from, size_t* tag_pos_out,
                         size_t* after_gt_out, std::string_view* pname_out) noexcept {
  size_t pos = from;
  while (pos < s.size()) {
    const size_t hit = s.find(kParamWord, pos);
    if (hit == std::string_view::npos) return -1;
    const size_t after = hit + kParamWord.size();
    if (after >= s.size()) {
      if (tag_pos_out) *tag_pos_out = hit;
      return 0;
    }
    if (s[after] == '=') {
      if (tag_pos_out) *tag_pos_out = hit;
      const size_t gt = s.find('>', after + 1);
      if (gt == std::string_view::npos) return 0;
      if (after_gt_out) *after_gt_out = gt + 1;
      if (pname_out) {
        size_t b = after + 1;
        while (b < gt && is_xml_ws(s[b])) ++b;
        size_t e = gt;
        while (e > b && is_xml_ws(s[e - 1])) --e;
        *pname_out = s.substr(b, e - b);
      }
      return 1;
    }
    if (is_xml_ws(s[after])) {
      if (tag_pos_out) *tag_pos_out = hit;
      size_t i = after;
      while (i < s.size() && is_xml_ws(s[i])) ++i;
      constexpr std::string_view kAttr = "name=";
      if (s.size() - i < kAttr.size()) {
        if (s.substr(i) == kAttr.substr(0, s.size() - i)) return 0;
        pos = after;
        continue;
      }
      if (s.substr(i, kAttr.size()) != kAttr) {
        pos = after;
        continue;
      }
      i += kAttr.size();
      if (i >= s.size()) return 0;
      const char q = s[i];
      if (q != '"' && q != '\'') {
        pos = after;
        continue;
      }
      const size_t q_end = s.find(q, i + 1);
      if (q_end == std::string_view::npos) return 0;
      size_t j = q_end + 1;
      while (j < s.size() && is_xml_ws(s[j])) ++j;
      if (j >= s.size()) return 0;
      if (s[j] != '>') {
        pos = after;
        continue;
      }
      if (after_gt_out) *after_gt_out = j + 1;
      if (pname_out) *pname_out = s.substr(i + 1, q_end - (i + 1));
      return 1;
    }
    pos = after;
  }
  return -1;
}

// Finds earliest `</function>` or `</invoke>` at or after `from`, setting `*close_len_out`.
size_t find_xml_fn_close(std::string_view s, size_t from, size_t* close_len_out = nullptr) noexcept {
  const size_t f = s.find(kFnCloseTag, from);
  const size_t inv = s.find(kInvokeClose, from);
  if (f == std::string_view::npos && inv == std::string_view::npos) return std::string_view::npos;
  if (f <= inv) {
    if (close_len_out) *close_len_out = kFnCloseTag.size();
    return f;
  }
  if (close_len_out) *close_len_out = kInvokeClose.size();
  return inv;
}

// Returns byte offset immediately after the closing `</function>` or `</invoke>` that lies
// OUTSIDE all `<parameter ...>...</parameter>` spans, or `npos` if not yet closed.
size_t find_closed_fn_end_outside_params(std::string_view body) noexcept {
  size_t tag_pos = 0;
  size_t pos = 0;
  std::string_view fn_name;
  if (parse_xml_fn_open(body, 0, &tag_pos, &pos, &fn_name) != 1 || fn_name.empty()) {
    return std::string_view::npos;
  }
  while (pos < body.size()) {
    size_t p_pos = std::string_view::npos;
    size_t p_after_gt = 0;
    std::string_view pname;
    const int p_rc = parse_xml_param_open(body, pos, &p_pos, &p_after_gt, &pname);
    size_t close_len = 0;
    const size_t fn_close = find_xml_fn_close(body, pos, &close_len);
    if (p_rc >= 0 && p_pos != std::string_view::npos &&
        (fn_close == std::string_view::npos || p_pos < fn_close)) {
      if (p_rc == 0) return std::string_view::npos;
      const size_t p_close = body.find(kParamCloseTag, p_after_gt);
      if (p_close == std::string_view::npos) return std::string_view::npos;
      pos = p_close + kParamCloseTag.size();
      continue;
    }
    if (fn_close != std::string_view::npos) {
      return fn_close + close_len;
    }
    return std::string_view::npos;
  }
  return std::string_view::npos;
}

// Seeded per process so tool-call ids never repeat across a server restart: a client that resumes a
// stored conversation would otherwise see the same `toolu_...` id twice in one transcript.
uint64_t initial_call_nonce() {
  std::random_device rd;
  return ((static_cast<uint64_t>(rd()) << 16) ^ static_cast<uint64_t>(rd())) & 0x0000FFFFFFFFFFFFULL;
}
std::atomic<uint64_t> g_call_nonce{initial_call_nonce()};

size_t matching_prefix_suffix_len(std::string_view buf, std::string_view tag) noexcept {
  if (tag.size() <= 1 || buf.empty()) return 0;
  size_t max_check = std::min(buf.size(), tag.size() - 1);
  for (size_t len = max_check; len > 0; --len) {
    if (buf.substr(buf.size() - len) == tag.substr(0, len)) {
      return len;
    }
  }
  return 0;
}

std::string_view trim_sv(std::string_view s) noexcept {
  size_t b = 0;
  while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) {
    ++b;
  }
  size_t e = s.size();
  while (e > b &&
         (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) {
    --e;
  }
  return s.substr(b, e - b);
}

// Strips at most ONE leading newline (`\r\n` or `\n`) and at most ONE trailing newline
// (`\r\n` or `\n`) added by Qwen4's `<parameter=k>\n{value}\n</parameter>` framing,
// leaving all internal newlines and indentation intact.
std::string_view strip_single_wrapper_newlines(std::string_view s) noexcept {
  if (s.size() >= 2 && s[0] == '\r' && s[1] == '\n') {
    s.remove_prefix(2);
  } else if (!s.empty() && s[0] == '\n') {
    s.remove_prefix(1);
  }
  if (s.size() >= 2 && s[s.size() - 2] == '\r' && s[s.size() - 1] == '\n') {
    s.remove_suffix(2);
  } else if (!s.empty() && s[s.size() - 1] == '\n') {
    s.remove_suffix(1);
  }
  return s;
}

JsonValue coerce_parameter_value(std::string_view raw_val,
                                 std::string_view expected_type) {
  if (expected_type == "string") {
    return JsonValue(raw_val);
  }
  std::string_view trimmed = trim_sv(raw_val);
  if (trimmed.empty()) {
    return JsonValue(raw_val);
  }
  auto parsed = JsonValue::parse(trimmed);
  if (parsed.ok()) {
    const auto t = parsed.value().type();
    if (expected_type == "integer" || expected_type == "number") {
      if (t == JsonValue::Type::Int || t == JsonValue::Type::Double) {
        return std::move(parsed.value());
      }
    } else if (expected_type == "boolean") {
      if (t == JsonValue::Type::Bool) {
        return std::move(parsed.value());
      }
    } else if (expected_type == "array") {
      if (t == JsonValue::Type::Array) {
        return std::move(parsed.value());
      }
    } else if (expected_type == "object") {
      if (t == JsonValue::Type::Object) {
        return std::move(parsed.value());
      }
    } else {
      // Unknown schema type: accept structured JSON primitives/containers, but keep
      // quoted JSON strings as their raw string value unless explicitly JSON-typed.
      if (t == JsonValue::Type::Int || t == JsonValue::Type::Double ||
          t == JsonValue::Type::Bool || t == JsonValue::Type::Null ||
          t == JsonValue::Type::Array || t == JsonValue::Type::Object) {
        return std::move(parsed.value());
      }
    }
  }
  return JsonValue(raw_val);
}

}  // namespace

ToolParamTypes build_tool_param_types(const std::vector<ToolDefinition>& tools) {
  ToolParamTypes out;
  for (const auto& tool : tools) {
    if (tool.name.empty()) continue;
    auto& pmap = out[tool.name];  // every declared tool has an entry (see `declared()`)
    if (!tool.parameters.is_object()) continue;
    const auto* props = tool.parameters.find("properties");
    if (!props || !props->is_object()) continue;
    for (const auto& [pname, pschema] : props->as_object()) {
      if (!pschema.is_object()) continue;
      if (const auto* t = pschema.find("type"); t && t->is_string()) {
        pmap[pname] = t->as_string();
      }
    }
  }
  return out;
}

ToolCallStreamParser::ToolCallStreamParser(bool starts_in_think, bool split_thinking,
                                           bool parse_tools, std::string id_prefix,
                                           ToolParamTypes param_types, bool token_tags,
                                           bool incremental_tool_deltas)
    : state_((starts_in_think && split_thinking) ? State::InThink : State::InText),
      split_thinking_(split_thinking),
      parse_tools_(parse_tools),
      token_tags_(token_tags),
      incremental_tool_deltas_(incremental_tool_deltas),
      id_prefix_(std::move(id_prefix)),
      param_types_(std::move(param_types)),
      id_nonce_(g_call_nonce.fetch_add(1, std::memory_order_relaxed)) {}

namespace {

void append_json_escaped_fragment(std::string& dst, std::string_view s) {
  static constexpr char kHex[] = "0123456789abcdef";
  for (unsigned char c : s) {
    switch (c) {
      case '"': dst += "\\\""; break;
      case '\\': dst += "\\\\"; break;
      case '\b': dst += "\\b"; break;
      case '\f': dst += "\\f"; break;
      case '\n': dst += "\\n"; break;
      case '\r': dst += "\\r"; break;
      case '\t': dst += "\\t"; break;
      default:
        if (c < 0x20u) {
          dst += "\\u00";
          dst.push_back(kHex[(c >> 4) & 0xF]);
          dst.push_back(kHex[c & 0xF]);
        } else {
          dst.push_back(static_cast<char>(c));
        }
        break;
    }
  }
}

void append_json_string_quoted(std::string& dst, std::string_view s) {
  dst.push_back('"');
  append_json_escaped_fragment(dst, s);
  dst.push_back('"');
}

}  // namespace

void ToolCallStreamParser::reset_incremental_state() {
  inc_ = IncToolState{};
}

void ToolCallStreamParser::process_incremental_tool(ToolStreamEvent& ev, bool closing) {
  if (!incremental_tool_deltas_ || spelled_) return;
  if (inc_.stage == IncStage::Done) return;

  constexpr std::string_view kNlParamClose = "\n</parameter>";
  constexpr std::string_view kParamClose = "</parameter>";

  auto emit_delta = [&](std::string_view frag) {
    if (frag.empty()) return;
    if (!ev.tool_events.empty() &&
        ev.tool_events.back().kind == ToolDeltaItem::Kind::ArgsDelta &&
        ev.tool_events.back().call_index == inc_.call_index) {
      ev.tool_events.back().args_delta.append(frag);
    } else {
      ToolDeltaItem item;
      item.kind = ToolDeltaItem::Kind::ArgsDelta;
      item.call_index = inc_.call_index;
      item.args_delta.assign(frag);
      ev.tool_events.push_back(std::move(item));
    }
    if (ev.tool_args_delta.empty() || ev.args_delta_call_index == inc_.call_index) {
      ev.tool_args_delta.append(frag);
      ev.args_delta_call_index = inc_.call_index;
    } else {
      ev.tool_args_delta.assign(frag);
      ev.args_delta_call_index = inc_.call_index;
    }
  };

  for (;;) {
    if (inc_.stage == IncStage::WaitFnOpen || inc_.stage == IncStage::WaitFnClose) {
      size_t tag_pos = 0;
      size_t after_gt = 0;
      std::string_view fn_name;
      const int rc = parse_xml_fn_open(tool_buf_, inc_.scan_pos, &tag_pos, &after_gt, &fn_name);
      if (rc <= 0) {
        if (closing && !tool_buf_.empty() && trim_sv(tool_buf_).starts_with("{")) {
          // JSON fallback handled cleanly at close.
          inc_.stage = IncStage::Done;
        }
        break;
      }
      inc_.scan_pos = after_gt;
      if (fn_name.empty()) {
        inc_.stage = IncStage::Done;
        break;
      }
      inc_.fn_name = std::string(fn_name);
      inc_.call_index = next_index_++;
      inc_.call_id = make_call_id(inc_.call_index);
      inc_.started_emitted = true;
      {
        ToolDeltaItem item;
        item.kind = ToolDeltaItem::Kind::Start;
        item.call_index = inc_.call_index;
        item.call_id = inc_.call_id;
        item.call_name = inc_.fn_name;
        ev.tool_events.push_back(std::move(item));
      }
      ev.tool_call_started = true;
      ev.started_call_index = inc_.call_index;
      ev.started_call_id = inc_.call_id;
      ev.started_call_name = inc_.fn_name;
      inc_.stage = IncStage::WaitParamOrFnClose;
    }

    if (inc_.stage == IncStage::WaitParamOrFnClose) {
      size_t p_pos = std::string_view::npos;
      size_t p_after_gt = 0;
      std::string_view pname;
      const int p_rc =
          parse_xml_param_open(tool_buf_, inc_.scan_pos, &p_pos, &p_after_gt, &pname);
      size_t fn_close_len = 0;
      const size_t fn_end = find_xml_fn_close(tool_buf_, inc_.scan_pos, &fn_close_len);
      if (p_rc >= 0 && p_pos != std::string_view::npos &&
          (fn_end == std::string_view::npos || p_pos < fn_end)) {
        if (p_rc == 0) break;
        inc_.scan_pos = p_after_gt;
        inc_.current_param_name = std::string(pname);
        inc_.current_param_string = true;
        if (auto fit = param_types_.find(inc_.fn_name); fit != param_types_.end()) {
          if (auto pit = fit->second.find(inc_.current_param_name); pit != fit->second.end()) {
            const std::string& ty = pit->second;
            if (ty == "integer" || ty == "number" || ty == "boolean" ||
                ty == "array" || ty == "object") {
              inc_.current_param_string = false;
            }
          }
        }
        inc_.raw_param_accum.clear();
        inc_.val_tail.clear();

        if (!inc_.current_param_name.empty()) {
          std::string hdr;
          hdr.push_back(inc_.any_param_emitted ? ',' : '{');
          append_json_string_quoted(hdr, inc_.current_param_name);
          hdr.push_back(':');
          if (inc_.current_param_string) hdr.push_back('"');
          emit_delta(hdr);
          inc_.any_param_emitted = true;
        }
        inc_.stage = IncStage::WaitParamLeadNl;
      } else if (fn_end != std::string_view::npos || closing) {
        if (fn_end != std::string_view::npos) inc_.scan_pos = fn_end + fn_close_len;
        if (inc_.started_emitted && !inc_.closed_emitted) {
          emit_delta(inc_.any_param_emitted ? "}" : "{}");
          inc_.closed_emitted = true;
        }
        inc_.stage = IncStage::Done;
        break;
      } else {
        break;
      }
    }

    if (inc_.stage == IncStage::WaitParamLeadNl) {
      if (inc_.scan_pos < tool_buf_.size()) {
        if (tool_buf_[inc_.scan_pos] == '\n') {
          ++inc_.scan_pos;
        } else if (tool_buf_[inc_.scan_pos] == '\r' &&
                   inc_.scan_pos + 1 < tool_buf_.size() &&
                   tool_buf_[inc_.scan_pos + 1] == '\n') {
          inc_.scan_pos += 2;
        } else if (tool_buf_[inc_.scan_pos] == '\r' && !closing) {
          break;
        }
        inc_.stage = IncStage::InParamVal;
      } else {
        if (closing) {
          if (!inc_.current_param_name.empty()) {
            if (inc_.current_param_string) {
              emit_delta("\"");
            } else {
              emit_delta(coerce_parameter_value("", "").dump());
            }
          }
          inc_.stage = IncStage::WaitParamOrFnClose;
          continue;
        }
        break;
      }
    }

    if (inc_.stage == IncStage::InParamVal) {
      if (inc_.scan_pos < tool_buf_.size()) {
        inc_.val_tail.append(tool_buf_, inc_.scan_pos, tool_buf_.size() - inc_.scan_pos);
        inc_.scan_pos = tool_buf_.size();
      }
      // Only close InParamVal on `\n</parameter>` or `</parameter>` (never literal `</function>` inside code).
      size_t d_nl_p = inc_.val_tail.find(kNlParamClose);
      size_t d_p = inc_.val_tail.find(kParamClose);
      size_t d_pos = std::min(d_nl_p, d_p);
      if (d_pos != std::string::npos) {
        size_t d_len = (d_pos == d_nl_p) ? kNlParamClose.size() : kParamClose.size();
        std::string_view fin_val(inc_.val_tail.data(), d_pos);
        if (!inc_.current_param_name.empty()) {
          if (inc_.current_param_string) {
            std::string esc;
            append_json_escaped_fragment(esc, fin_val);
            esc.push_back('"');
            emit_delta(esc);
          } else {
            inc_.raw_param_accum.append(fin_val);
            std::string_view expected_type;
            if (auto fit = param_types_.find(inc_.fn_name); fit != param_types_.end()) {
              if (auto pit = fit->second.find(inc_.current_param_name); pit != fit->second.end()) {
                expected_type = pit->second;
              }
            }
            emit_delta(coerce_parameter_value(inc_.raw_param_accum, expected_type).dump());
          }
        }
        // Rewind scan_pos so leftover bytes after delimiter are re-scanned cleanly in tool_buf_.
        const size_t unconsumed = inc_.val_tail.size() - (d_pos + d_len);
        inc_.scan_pos -= unconsumed;
        inc_.val_tail.clear();
        inc_.raw_param_accum.clear();
        inc_.stage = IncStage::WaitParamOrFnClose;
        continue;
      }

      if (closing) {
        std::string_view rem(inc_.val_tail);
        if (!inc_.current_param_name.empty()) {
          if (inc_.current_param_string) {
            if (!rem.empty() && rem.back() == '\n') rem.remove_suffix(1);
            std::string esc;
            append_json_escaped_fragment(esc, rem);
            esc.push_back('"');
            emit_delta(esc);
          } else {
            inc_.raw_param_accum.append(rem);
            std::string_view expected_type;
            if (auto fit = param_types_.find(inc_.fn_name); fit != param_types_.end()) {
              if (auto pit = fit->second.find(inc_.current_param_name); pit != fit->second.end()) {
                expected_type = pit->second;
              }
            }
            emit_delta(coerce_parameter_value(inc_.raw_param_accum, expected_type).dump());
          }
        }
        inc_.val_tail.clear();
        inc_.stage = IncStage::WaitParamOrFnClose;
        continue;
      }

      // Hold back <= 13 bytes that could start `\n</parameter>` or `</parameter>`.
      size_t hold = std::max(matching_prefix_suffix_len(inc_.val_tail, kNlParamClose),
                             matching_prefix_suffix_len(inc_.val_tail, kParamClose));
      if (hold > 13) hold = 13;
      if (inc_.val_tail.size() > hold) {
        const size_t safe_len = inc_.val_tail.size() - hold;
        std::string_view safe(inc_.val_tail.data(), safe_len);
        if (!inc_.current_param_name.empty()) {
          if (inc_.current_param_string) {
            std::string esc;
            append_json_escaped_fragment(esc, safe);
            emit_delta(esc);
          } else {
            inc_.raw_param_accum.append(safe);
          }
        }
        inc_.val_tail.erase(0, safe_len);
      }
      break;
    }
  }
}

void ToolCallStreamParser::emit_text(ToolStreamEvent& ev, std::string_view text) {
  ev.content.append(text);
  quote_.feed(text);
}

std::string ToolCallStreamParser::make_call_id(size_t index) const {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%08llx_%zu",
                static_cast<unsigned long long>(id_nonce_), index);
  return id_prefix_ + buf;
}

bool ToolCallStreamParser::parse_xml_tool_call(std::string_view body,
                                               ParsedToolCall& out) {
  constexpr std::string_view kParamClose = "</parameter>";

  size_t fn_start = 0;
  size_t fn_after_gt = 0;
  std::string_view fn_name;
  if (parse_xml_fn_open(body, 0, &fn_start, &fn_after_gt, &fn_name) != 1 || fn_name.empty()) {
    return false;
  }

  const size_t closed_end = find_closed_fn_end_outside_params(body);
  size_t params_end = body.size();
  if (closed_end != std::string_view::npos && closed_end >= fn_after_gt) {
    if (closed_end >= kFnCloseTag.size() &&
        body.substr(closed_end - kFnCloseTag.size(), kFnCloseTag.size()) == kFnCloseTag) {
      params_end = closed_end - kFnCloseTag.size();
    } else if (closed_end >= kInvokeClose.size() &&
               body.substr(closed_end - kInvokeClose.size(), kInvokeClose.size()) ==
                   kInvokeClose) {
      params_end = closed_end - kInvokeClose.size();
    }
  } else {
    const size_t r_fn = body.rfind(kFnCloseTag);
    const size_t r_inv = body.rfind(kInvokeClose);
    size_t best_end = std::string_view::npos;
    if (r_fn != std::string_view::npos && r_fn >= fn_after_gt) best_end = r_fn;
    if (r_inv != std::string_view::npos && r_inv >= fn_after_gt &&
        (best_end == std::string_view::npos || r_inv > best_end)) {
      best_end = r_inv;
    }
    if (best_end != std::string_view::npos) params_end = best_end;
  }
  std::string_view params_region = body.substr(fn_after_gt, params_end - fn_after_gt);

  const std::unordered_map<std::string, std::string>* schema_map = nullptr;
  if (auto it = param_types_.find(std::string(fn_name)); it != param_types_.end()) {
    schema_map = &it->second;
  }

  JsonValue::Object args_obj;
  size_t pos = 0;
  while (pos < params_region.size()) {
    size_t p_start = 0;
    size_t p_after_gt = 0;
    std::string_view pname;
    if (parse_xml_param_open(params_region, pos, &p_start, &p_after_gt, &pname) != 1) break;
    auto p_close = params_region.find(kParamClose, p_after_gt);
    if (p_close == std::string_view::npos) break;

    std::string_view raw_val =
        strip_single_wrapper_newlines(params_region.substr(p_after_gt, p_close - p_after_gt));

    std::string_view expected_type;
    if (schema_map) {
      auto sit = schema_map->find(std::string(pname));
      if (sit != schema_map->end()) {
        expected_type = sit->second;
      }
    }

    if (!pname.empty()) {
      args_obj.emplace_back(std::string(pname),
                            coerce_parameter_value(raw_val, expected_type));
    }
    pos = p_close + kParamClose.size();
  }

  if (inc_.started_emitted) {
    out.index = inc_.call_index;
    out.id = inc_.call_id;
  } else {
    out.index = next_index_++;
    out.id = make_call_id(out.index);
  }
  out.name = std::string(fn_name);
  out.arguments_object = JsonValue(std::move(args_obj));
  out.arguments_json = out.arguments_object.dump();
  return true;
}

bool ToolCallStreamParser::parse_json_tool_call(std::string_view body,
                                                ParsedToolCall& out) {
  std::string_view trimmed = trim_sv(body);
  if (trimmed.empty() || trimmed.front() != '{') return false;
  auto parsed = JsonValue::parse(trimmed);
  if (!parsed.ok() || !parsed.value().is_object()) return false;

  const auto& obj = parsed.value();
  const auto* name_val = obj.find("name");
  if (!name_val || !name_val->is_string() || name_val->as_string().empty()) {
    return false;
  }

  JsonValue args_obj(JsonValue::Object{});
  const auto* args_val = obj.find("arguments");
  if (!args_val) args_val = obj.find("parameters");
  if (args_val) {
    if (args_val->is_object()) {
      args_obj = *args_val;
    } else if (args_val->is_string()) {
      auto inner = JsonValue::parse(args_val->as_string());
      if (inner.ok() && inner.value().is_object()) {
        args_obj = std::move(inner.value());
      }
    }
  }

  if (inc_.started_emitted) {
    out.index = inc_.call_index;
    out.id = inc_.call_id;
  } else {
    out.index = next_index_++;
    out.id = make_call_id(out.index);
  }
  out.name = name_val->as_string();
  out.arguments_object = std::move(args_obj);
  out.arguments_json = out.arguments_object.dump();
  return true;
}

bool ToolCallStreamParser::parse_tool_call_body(std::string_view body,
                                                ParsedToolCall& out) {
  if (parse_xml_tool_call(body, out)) return true;
  if (parse_json_tool_call(body, out)) return true;
  return false;
}

bool ToolCallStreamParser::spelled_viable() const {
  if (is_bare_invoke_buf(tool_buf_)) {
    const std::string_view body(tool_buf_);
    if (body.size() == kInvokeOpen.size()) return true;
    if (!is_xml_ws(body[kInvokeOpen.size()])) return false;
    size_t i = kInvokeOpen.size();
    while (i < body.size() && is_xml_ws(body[i])) ++i;
    if (i == body.size()) return true;
    constexpr std::string_view kAttr = "name=";
    const size_t n = std::min(body.size() - i, kAttr.size());
    if (body.substr(i, n) != kAttr.substr(0, n)) return false;
    if (body.size() - i <= kAttr.size()) return true;
    const size_t q_pos = i + kAttr.size();
    const char q = body[q_pos];
    if (q != '"' && q != '\'') return false;
    const size_t q_end = body.find(q, q_pos + 1);
    const std::string_view name = body.substr(
        q_pos + 1, q_end == std::string_view::npos ? std::string_view::npos : q_end - (q_pos + 1));
    if (q_end == std::string_view::npos) {
      if (name.size() > 256) return false;
      if (param_types_.empty()) return true;
      for (const auto& [tool, unused] : param_types_) {
        (void)unused;
        if (std::string_view(tool).substr(0, name.size()) == name) return true;
      }
      return false;
    }
    if (!param_types_.empty() && !declared(std::string(name))) return false;
    size_t gt = q_end + 1;
    while (gt < body.size() && is_xml_ws(body[gt])) ++gt;
    if (gt < body.size() && body[gt] != '>') return false;
    const size_t closed_end = find_closed_fn_end_outside_params(body);
    if (closed_end == std::string_view::npos) return true;
    return body.find_first_not_of(" \t\r\n", closed_end) == std::string_view::npos;
  }

  constexpr std::string_view kFnPrefix = "<function=";
  const std::string_view body = std::string_view(tool_buf_).substr(
      std::min(tool_buf_.size(), tool_buf_.find_first_not_of(" \t\r\n")));
  const size_t n = std::min(body.size(), kFnPrefix.size());
  if (body.substr(0, n) != kFnPrefix.substr(0, n)) return false;
  if (body.size() <= kFnPrefix.size()) return true;
  const size_t gt = body.find('>', kFnPrefix.size());
  const std::string_view name = trim_sv(body.substr(
      kFnPrefix.size(), gt == std::string_view::npos ? std::string_view::npos : gt - kFnPrefix.size()));
  if (gt == std::string_view::npos) {
    // Name still open: some declared tool must start with it.
    if (name.size() > 256) return false;
    for (const auto& [tool, unused] : param_types_) {
      (void)unused;
      if (std::string_view(tool).substr(0, name.size()) == name) return true;
    }
    return false;
  }
  if (!declared(std::string(name))) return false;
  // After the last `</function>` only whitespace may follow (the close tag itself is held back in
  // `buffer_`). Prose there means this was not a call: release it rather than hold it to the end
  // of the stream and then drop it behind a recovered call.
  const size_t fn_close = body.rfind("</function>");
  if (fn_close == std::string_view::npos || fn_close < gt) return true;
  return body.find_first_not_of(" \t\r\n", fn_close + std::string_view("</function>").size()) ==
         std::string_view::npos;
}

void ToolCallStreamParser::finish_spelled_call(bool closed, ToolStreamEvent& ev) {
  const bool bare_invoke = is_bare_invoke_buf(tool_buf_);
  const size_t saved_index = next_index_;
  ParsedToolCall tc;
  const bool complete = closed || find_closed_fn_end_outside_params(tool_buf_) != std::string_view::npos;
  const bool tool_ok = param_types_.empty() ? !tc.name.empty() : true;
  if (complete && spelled_viable() && parse_xml_tool_call(tool_buf_, tc) &&
      (param_types_.empty() ? tool_ok : declared(tc.name))) {
    ToolDeltaItem fin;
    fin.kind = ToolDeltaItem::Kind::Finish;
    fin.call_index = tc.index;
    fin.call_id = tc.id;
    fin.call_name = tc.name;
    fin.has_call = true;
    fin.call = tc;
    ev.tool_events.push_back(std::move(fin));
    ev.tool_calls.push_back(std::move(tc));
    if (bare_invoke) {
      // ToolCallGuard left Phase::Text right after "<invoke" and did not feed parameter bytes to quote_.
      quote_.feed(kInvokeOpen);
    } else {
      // The guard saw these bytes as ordinary text; keep the two quote trackers in step.
      quote_.feed(kToolOpen);
      quote_.feed(tool_buf_);
      if (closed) quote_.feed(kToolClose);
    }
  } else {
    next_index_ = saved_index;  // a rejected parse must not consume a call index
    if (!bare_invoke) emit_text(ev, kToolOpen);
    emit_text(ev, tool_buf_);
    if (closed) emit_text(ev, kToolClose);
  }
  tool_buf_.clear();
  spelled_ = false;
  state_ = State::InText;
}

void ToolCallStreamParser::emit_reasoning(ToolStreamEvent& ev, std::string_view text) {
  ev.reasoning_content.append(text);
  think_close_.feed(text);
}

void ToolCallStreamParser::settle_think_close(ToolStreamEvent& ev,
                                              ThinkCloseTracker::Verdict verdict) {
  const size_t ticks = think_close_.backticks_after();
  if (verdict == ThinkCloseTracker::Verdict::Quoted) {
    ev.reasoning_content.append(kThinkClose).append(ticks, '`');
    ++quoted_think_closes_;
    return;
  }
  think_close_.reset();
  buffer_.insert(0, ticks, '`');
  state_ = State::InText;
  quote_.reset();  // the answer starts outside any code the reasoning opened
}

size_t ToolCallStreamParser::resolve_think_close(ToolStreamEvent& ev, std::string_view text) {
  for (size_t i = 0; i < text.size(); ++i) {
    const auto verdict = think_close_.step(text[i]);
    if (verdict == ThinkCloseTracker::Verdict::Pending) continue;
    settle_think_close(ev, verdict);
    return text[i] == '`' ? i + 1 : i;
  }
  return text.size();
}

void ToolCallStreamParser::settle_tool_tag(ToolStreamEvent& ev, bool is_call) {
  tool_tag_pending_ = false;
  if (is_call) {
    tool_buf_ = tool_tag_blanks_;
    reset_incremental_state();
    state_ = State::InToolCall;
  } else {
    emit_text(ev, kToolOpen);
    emit_text(ev, tool_tag_blanks_);
  }
  tool_tag_blanks_.clear();
}

ToolStreamEvent ToolCallStreamParser::push(std::string_view text) {
  ToolStreamEvent ev;
  if (text.empty()) return ev;

  if (!split_thinking_ && !parse_tools_) {
    ev.content.assign(text);
    return ev;
  }

  std::string after_close;
  if (think_close_.pending()) {
    const size_t used = resolve_think_close(ev, text);
    after_close = std::move(buffer_);
    buffer_.clear();
    after_close.append(text.substr(used));
    if (after_close.empty()) return ev;
    text = after_close;
  }

  if (tool_tag_pending_) {
    size_t used = 0;
    ToolTagUse use = ToolTagUse::Undecided;
    while (used < text.size() && (use = tool_tag_use(text[used])) == ToolTagUse::Undecided) ++used;
    tool_tag_blanks_.append(text.substr(0, used));
    if (use == ToolTagUse::Undecided) return ev;
    settle_tool_tag(ev, use == ToolTagUse::Call);
    text.remove_prefix(used);
  }

  if (token_tags_) {
    if (state_ == State::InThink) {
      emit_reasoning(ev, text);
      return ev;
    }
    if (state_ == State::InToolCall && !spelled_) {
      tool_buf_.append(text);
      process_incremental_tool(ev, /*closing=*/false);
      return ev;
    }
    if (!parse_tools_) {
      ev.content.append(text);
      return ev;
    }
    // Assistant text (or a text-spelled / bare-`<invoke` call): scan for tags, holding back partial ones.
    buffer_.append(text);
    while (!buffer_.empty()) {
      if (state_ == State::InToolCall) {
        if (is_bare_invoke_buf(tool_buf_)) {
          tool_buf_.append(buffer_);
          buffer_.clear();
          const size_t closed_end = find_closed_fn_end_outside_params(tool_buf_);
          if (closed_end != std::string_view::npos) {
            std::string_view tail = std::string_view(tool_buf_).substr(closed_end);
            size_t ws = 0;
            while (ws < tail.size() && is_xml_ws(tail[ws])) ++ws;
            std::string_view after_ws = tail.substr(ws);
            if (after_ws.empty()) break;  // wait for optional </tool_call> or flush()
            if (after_ws.size() < kToolClose.size() &&
                kToolClose.substr(0, after_ws.size()) == after_ws) {
              break;  // partial "</tool_call>" prefix
            }
            if (after_ws.size() >= kToolClose.size() &&
                after_ws.substr(0, kToolClose.size()) == kToolClose) {
              buffer_.assign(after_ws.substr(kToolClose.size()));
              tool_buf_.resize(closed_end);
              finish_spelled_call(/*closed=*/true, ev);
              continue;
            }
            // Closed `</function>` / `</invoke>` followed by another tag or prose without `</tool_call>`.
            buffer_.assign(tail);
            tool_buf_.resize(closed_end);
            finish_spelled_call(/*closed=*/false, ev);
            continue;
          }
          if (!spelled_viable()) {
            emit_text(ev, kInvokeOpen);
            buffer_.assign(std::string_view(tool_buf_).substr(kInvokeOpen.size()));
            tool_buf_.clear();
            spelled_ = false;
            state_ = State::InText;
            continue;
          }
          break;
        }
        const auto pos = buffer_.find(kToolClose);
        if (pos != std::string::npos) {
          tool_buf_.append(buffer_, 0, pos);
          buffer_.erase(0, pos + kToolClose.size());
          finish_spelled_call(/*closed=*/true, ev);
          continue;
        }
        const size_t move_len = buffer_.size() - matching_prefix_suffix_len(buffer_, kToolClose);
        tool_buf_.append(buffer_, 0, move_len);
        buffer_.erase(0, move_len);
        if (!spelled_viable()) {
          // Not a call to a declared tool: release everything as text and rescan the rest.
          emit_text(ev, kToolOpen);
          buffer_.insert(0, tool_buf_);
          tool_buf_.clear();
          spelled_ = false;
          state_ = State::InText;
          // The released prefix cannot re-open a spelled call at offset 0 (it is not "<tool_call>"
          // itself), but a later "<tool_call>" in it can.
          continue;
        }
        break;
      }
      const auto tool_pos = buffer_.find(kToolOpen);
      const auto inv_pos = find_bare_invoke(buffer_);
      if (tool_pos != std::string::npos || inv_pos != std::string_view::npos) {
        if (tool_pos <= inv_pos) {
          emit_text(ev, std::string_view(buffer_).substr(0, tool_pos));
          if (quote_.quoted()) {  // quoted inside Markdown code: text, not a spelled call
            emit_text(ev, kToolOpen);
            buffer_.erase(0, tool_pos + kToolOpen.size());
            continue;
          }
          buffer_.erase(0, tool_pos + kToolOpen.size());
          tool_buf_.clear();
          spelled_ = true;
          state_ = State::InToolCall;
          continue;
        }
        emit_text(ev, std::string_view(buffer_).substr(0, inv_pos));
        if (quote_.quoted()) {
          emit_text(ev, kInvokeOpen);
          buffer_.erase(0, inv_pos + kInvokeOpen.size());
          continue;
        }
        buffer_.erase(0, inv_pos + kInvokeOpen.size());
        tool_buf_.assign(kInvokeOpen);
        spelled_ = true;
        state_ = State::InToolCall;
        continue;
      }
      const size_t hold = std::max(matching_prefix_suffix_len(buffer_, kToolOpen),
                                   hold_bare_invoke_len(buffer_));
      const size_t emit_len = buffer_.size() - hold;
      emit_text(ev, std::string_view(buffer_).substr(0, emit_len));
      buffer_.erase(0, emit_len);
      break;
    }
    return ev;
  }

  buffer_.append(text);

  while (!buffer_.empty()) {
    if (state_ == State::InThink) {
      auto pos = buffer_.find(kThinkClose);
      if (pos != std::string::npos) {
        emit_reasoning(ev, std::string_view(buffer_).substr(0, pos));
        std::string rest = buffer_.substr(pos + kThinkClose.size());
        buffer_.clear();
        size_t used = 0;
        if (think_close_.on_close_tag()) {
          used = resolve_think_close(ev, rest);
        } else {
          settle_think_close(ev, ThinkCloseTracker::Verdict::Closed);
        }
        buffer_.append(rest, used, std::string::npos);
        continue;
      }
      size_t hold = matching_prefix_suffix_len(buffer_, kThinkClose);
      size_t emit_len = buffer_.size() - hold;
      if (emit_len > 0) {
        emit_reasoning(ev, std::string_view(buffer_).substr(0, emit_len));
        buffer_.erase(0, emit_len);
      }
      break;
    }

    if (state_ == State::InToolCall) {
      if (is_bare_invoke_buf(tool_buf_)) {
        tool_buf_.append(buffer_);
        buffer_.clear();
        if (!inc_.started_emitted) {
          size_t fn_pos = 0;
          size_t fn_after_gt = 0;
          std::string_view fn_name;
          const int fn_rc = parse_xml_fn_open(tool_buf_, 0, &fn_pos, &fn_after_gt, &fn_name);
          const bool undeclared_fn =
              (fn_rc == 1 && !param_types_.empty() && !declared(std::string(fn_name)));
          if (undeclared_fn || (find_closed_fn_end_outside_params(tool_buf_) == std::string_view::npos &&
                                !spelled_viable())) {
            emit_text(ev, kInvokeOpen);
            buffer_.assign(std::string_view(tool_buf_).substr(kInvokeOpen.size()));
            tool_buf_.clear();
            reset_incremental_state();
            state_ = State::InText;
            continue;
          }
        }
        const size_t closed_end = find_closed_fn_end_outside_params(tool_buf_);
        if (closed_end == std::string_view::npos) {
          process_incremental_tool(ev, /*closing=*/false);
          break;
        }
        std::string_view tail = std::string_view(tool_buf_).substr(closed_end);
        size_t ws = 0;
        while (ws < tail.size() && is_xml_ws(tail[ws])) ++ws;
        std::string_view after_ws = tail.substr(ws);
        if (after_ws.empty() ||
            (after_ws.size() < kToolClose.size() &&
             kToolClose.substr(0, after_ws.size()) == after_ws)) {
          process_incremental_tool(ev, /*closing=*/false);
          break;
        }
        if (after_ws.size() >= kToolClose.size() &&
            after_ws.substr(0, kToolClose.size()) == kToolClose) {
          buffer_.assign(after_ws.substr(kToolClose.size()));
        } else {
          buffer_.assign(tail);
        }
        tool_buf_.resize(closed_end);
        process_incremental_tool(ev, /*closing=*/true);
        ParsedToolCall tc;
        if (parse_tool_call_body(tool_buf_, tc)) {
          quote_.feed(kInvokeOpen);
          ToolDeltaItem fin;
          fin.kind = ToolDeltaItem::Kind::Finish;
          fin.call_index = tc.index;
          fin.call_id = tc.id;
          fin.call_name = tc.name;
          fin.has_call = true;
          fin.call = tc;
          ev.tool_events.push_back(std::move(fin));
          ev.tool_calls.push_back(std::move(tc));
        } else if (inc_.started_emitted) {
          ToolDeltaItem abort_fin;
          abort_fin.kind = ToolDeltaItem::Kind::Finish;
          abort_fin.call_index = inc_.call_index;
          abort_fin.call_id = inc_.call_id;
          abort_fin.call_name = inc_.fn_name;
          abort_fin.has_call = false;
          ev.tool_events.push_back(std::move(abort_fin));
        }
        tool_buf_.clear();
        reset_incremental_state();
        state_ = State::InText;
        continue;
      }
      auto pos = buffer_.find(kToolClose);
      if (pos != std::string::npos) {
        tool_buf_.append(buffer_, 0, pos);
        buffer_.erase(0, pos + kToolClose.size());
        process_incremental_tool(ev, /*closing=*/true);
        ParsedToolCall tc;
        if (parse_tool_call_body(tool_buf_, tc)) {
          ToolDeltaItem fin;
          fin.kind = ToolDeltaItem::Kind::Finish;
          fin.call_index = tc.index;
          fin.call_id = tc.id;
          fin.call_name = tc.name;
          fin.has_call = true;
          fin.call = tc;
          ev.tool_events.push_back(std::move(fin));
          ev.tool_calls.push_back(std::move(tc));
        } else if (inc_.started_emitted) {
          ToolDeltaItem abort_fin;
          abort_fin.kind = ToolDeltaItem::Kind::Finish;
          abort_fin.call_index = inc_.call_index;
          abort_fin.call_id = inc_.call_id;
          abort_fin.call_name = inc_.fn_name;
          abort_fin.has_call = false;
          ev.tool_events.push_back(std::move(abort_fin));
        }
        tool_buf_.clear();
        reset_incremental_state();
        state_ = State::InText;
        continue;
      }
      size_t hold = matching_prefix_suffix_len(buffer_, kToolClose);
      size_t move_len = buffer_.size() - hold;
      if (move_len > 0) {
        tool_buf_.append(buffer_, 0, move_len);
        buffer_.erase(0, move_len);
        process_incremental_tool(ev, /*closing=*/false);
      }
      break;
    }

    // State::InText — watch for `<think>`, `<tool_call>`, and bare `<invoke ...>`
    size_t think_pos = split_thinking_ ? buffer_.find(kThinkOpen) : std::string::npos;
    size_t tool_pos = parse_tools_ ? buffer_.find(kToolOpen) : std::string::npos;
    size_t inv_pos = parse_tools_ ? find_bare_invoke(buffer_) : std::string_view::npos;

    if (think_pos != std::string::npos || tool_pos != std::string::npos ||
        inv_pos != std::string_view::npos) {
      if (think_pos <= tool_pos && think_pos <= inv_pos) {
        emit_text(ev, std::string_view(buffer_).substr(0, think_pos));
        if (quote_.quoted()) {  // quoted inside Markdown code: text, not thinking
          emit_text(ev, kThinkOpen);
          buffer_.erase(0, think_pos + kThinkOpen.size());
          continue;
        }
        buffer_.erase(0, think_pos + kThinkOpen.size());
        state_ = State::InThink;
      } else if (tool_pos <= inv_pos) {
        emit_text(ev, std::string_view(buffer_).substr(0, tool_pos));
        if (quote_.quoted()) {  // quoted inside Markdown code: text, not a call
          emit_text(ev, kToolOpen);
          buffer_.erase(0, tool_pos + kToolOpen.size());
          continue;
        }
        buffer_.erase(0, tool_pos + kToolOpen.size());
        tool_buf_.clear();
        reset_incremental_state();
        state_ = State::InToolCall;
      } else {
        emit_text(ev, std::string_view(buffer_).substr(0, inv_pos));
        if (quote_.quoted()) {
          emit_text(ev, kInvokeOpen);
          buffer_.erase(0, inv_pos + kInvokeOpen.size());
          continue;
        }
        buffer_.erase(0, inv_pos + kInvokeOpen.size());
        tool_buf_.assign(kInvokeOpen);
        reset_incremental_state();
        state_ = State::InToolCall;
      }
      continue;
    }

    size_t hold = 0;
    if (split_thinking_) {
      hold = std::max(hold, matching_prefix_suffix_len(buffer_, kThinkOpen));
    }
    if (parse_tools_) {
      hold = std::max(hold, matching_prefix_suffix_len(buffer_, kToolOpen));
      hold = std::max(hold, hold_bare_invoke_len(buffer_));
    }
    size_t emit_len = buffer_.size() - hold;
    if (emit_len > 0) {
      emit_text(ev, std::string_view(buffer_).substr(0, emit_len));
      buffer_.erase(0, emit_len);
    }
    break;
  }

  return ev;
}

ToolStreamEvent ToolCallStreamParser::push_tag(StreamTag tag) {
  ToolStreamEvent ev;
  std::string_view literal;
  switch (tag) {
    case StreamTag::ThinkOpen: literal = kThinkOpen; break;
    case StreamTag::ThinkClose: literal = kThinkClose; break;
    case StreamTag::ToolOpen: literal = kToolOpen; break;
    case StreamTag::ToolClose: literal = kToolClose; break;
  }
  if (!token_tags_) return push(literal);

  if (think_close_.pending()) settle_think_close(ev, think_close_.at_boundary_and_settle());
  if (tool_tag_pending_) settle_tool_tag(ev, /*is_call=*/false);

  if (state_ == State::InToolCall && spelled_) {
    if (tag == StreamTag::ToolClose) {
      tool_buf_.append(buffer_);
      buffer_.clear();
      finish_spelled_call(/*closed=*/true, ev);
      return ev;
    }
    tool_buf_.append(buffer_);
    buffer_.clear();
    if (is_bare_invoke_buf(tool_buf_) &&
        find_closed_fn_end_outside_params(tool_buf_) != std::string_view::npos) {
      finish_spelled_call(/*closed=*/false, ev);
    } else {
      // Any other tag token ends an unclosed spelled block: it was prose after all.
      if (!is_bare_invoke_buf(tool_buf_)) emit_text(ev, kToolOpen);
      emit_text(ev, tool_buf_);
      tool_buf_.clear();
      spelled_ = false;
      state_ = State::InText;
    }
  } else if (!buffer_.empty() && state_ == State::InText) {
    emit_text(ev, buffer_);  // held-back partial "<tool_c..." before a tag token
    buffer_.clear();
  }

  if (state_ == State::InThink && tag == StreamTag::ThinkClose) {
    // Same rule as the guard, which feeds the same bytes to its own `ThinkCloseTracker`.
    if (!think_close_.on_close_tag()) {
      settle_think_close(ev, ThinkCloseTracker::Verdict::Closed);
    }
  } else if (state_ == State::InText && split_thinking_ && tag == StreamTag::ThinkOpen &&
             !quote_.quoted()) {
    state_ = State::InThink;
  } else if (state_ == State::InText && parse_tools_ && tag == StreamTag::ToolOpen &&
             !quote_.quoted()) {
    tool_tag_pending_ = quote_.after_backtick();
    if (!tool_tag_pending_) {
      tool_buf_.clear();
      reset_incremental_state();
      state_ = State::InToolCall;
    }
  } else if (state_ == State::InToolCall && tag == StreamTag::ToolClose) {
    process_incremental_tool(ev, /*closing=*/true);
    ParsedToolCall tc;
    if (parse_tool_call_body(tool_buf_, tc)) {
      ToolDeltaItem fin;
      fin.kind = ToolDeltaItem::Kind::Finish;
      fin.call_index = tc.index;
      fin.call_id = tc.id;
      fin.call_name = tc.name;
      fin.has_call = true;
      fin.call = tc;
      ev.tool_events.push_back(std::move(fin));
      ev.tool_calls.push_back(std::move(tc));
    } else if (inc_.started_emitted) {
      ToolDeltaItem abort_fin;
      abort_fin.kind = ToolDeltaItem::Kind::Finish;
      abort_fin.call_index = inc_.call_index;
      abort_fin.call_id = inc_.call_id;
      abort_fin.call_name = inc_.fn_name;
      abort_fin.has_call = false;
      ev.tool_events.push_back(std::move(abort_fin));
    }
    tool_buf_.clear();
    reset_incremental_state();
    state_ = State::InText;
  } else {
    ToolStreamEvent lit = push(literal);
    ev.reasoning_content += lit.reasoning_content;
    ev.content += lit.content;
    for (auto& te : lit.tool_events) ev.tool_events.push_back(std::move(te));
    if (lit.tool_call_started) {
      ev.tool_call_started = true;
      ev.started_call_index = lit.started_call_index;
      ev.started_call_id = std::move(lit.started_call_id);
      ev.started_call_name = std::move(lit.started_call_name);
    }
    if (!lit.tool_args_delta.empty()) {
      ev.tool_args_delta += lit.tool_args_delta;
      ev.args_delta_call_index = lit.args_delta_call_index;
    }
    for (auto& c : lit.tool_calls) ev.tool_calls.push_back(std::move(c));
  }
  return ev;
}

ToolStreamEvent ToolCallStreamParser::push_control(std::string_view shown) {
  ToolStreamEvent ev;
  if (think_close_.pending()) settle_think_close(ev, think_close_.at_boundary_and_settle());
  if (tool_tag_pending_) settle_tool_tag(ev, /*is_call=*/false);
  if (state_ == State::InThink) {
    think_close_.feed('>');
  } else if (state_ == State::InText) {
    if (token_tags_ && !buffer_.empty()) {
      emit_text(ev, buffer_);  // held-back partial "<tool_c...", as before a tag token
      buffer_.clear();
    }
    if (buffer_.empty()) quote_.separator();
  }
  if (!shown.empty()) {
    ToolStreamEvent lit = push(shown);
    lit.reasoning_content.insert(0, ev.reasoning_content);
    lit.content.insert(0, ev.content);
    return lit;
  }
  return ev;
}

ToolStreamEvent ToolCallStreamParser::flush() {
  ToolStreamEvent ev;
  if (think_close_.pending()) settle_think_close(ev, think_close_.at_boundary_and_settle());
  if (tool_tag_pending_) settle_tool_tag(ev, /*is_call=*/false);
  if (state_ == State::InThink) {
    ev.reasoning_content.append(buffer_);
    buffer_.clear();
  } else if (state_ == State::InText) {
    ev.content.append(buffer_);
    buffer_.clear();
  } else if (state_ == State::InToolCall && spelled_) {
    tool_buf_.append(buffer_);
    buffer_.clear();
    finish_spelled_call(/*closed=*/false, ev);
  } else if (state_ == State::InToolCall) {
    // Best-effort parse only if a complete `</function>` / `</invoke>` or valid JSON object was already closed.
    tool_buf_.append(buffer_);
    buffer_.clear();
    const bool bare_invoke = is_bare_invoke_buf(tool_buf_);
    bool finished_ok = false;
    if (bare_invoke
            ? (find_closed_fn_end_outside_params(tool_buf_) != std::string_view::npos &&
               spelled_viable())
            : (tool_buf_.find("</function>") != std::string::npos ||
               tool_buf_.find("</invoke>") != std::string::npos)) {
      process_incremental_tool(ev, /*closing=*/true);
      ParsedToolCall tc;
      if (parse_xml_tool_call(tool_buf_, tc)) {
        if (bare_invoke) quote_.feed(kInvokeOpen);
        ToolDeltaItem fin;
        fin.kind = ToolDeltaItem::Kind::Finish;
        fin.call_index = tc.index;
        fin.call_id = tc.id;
        fin.call_name = tc.name;
        fin.has_call = true;
        fin.call = tc;
        ev.tool_events.push_back(std::move(fin));
        ev.tool_calls.push_back(std::move(tc));
        finished_ok = true;
      }
    } else if (!bare_invoke && !tool_buf_.empty()) {
      ParsedToolCall tc;
      if (parse_json_tool_call(tool_buf_, tc)) {
        ToolDeltaItem fin;
        fin.kind = ToolDeltaItem::Kind::Finish;
        fin.call_index = tc.index;
        fin.call_id = tc.id;
        fin.call_name = tc.name;
        fin.has_call = true;
        fin.call = tc;
        ev.tool_events.push_back(std::move(fin));
        ev.tool_calls.push_back(std::move(tc));
        finished_ok = true;
      }
    }
    if (!finished_ok && inc_.started_emitted) {
      if (!inc_.closed_emitted) {
        ToolDeltaItem close_delta;
        close_delta.kind = ToolDeltaItem::Kind::ArgsDelta;
        close_delta.call_index = inc_.call_index;
        close_delta.args_delta = inc_.any_param_emitted ? "}" : "{}";
        ev.tool_events.push_back(std::move(close_delta));
      }
      ToolDeltaItem abort_fin;
      abort_fin.kind = ToolDeltaItem::Kind::Finish;
      abort_fin.call_index = inc_.call_index;
      abort_fin.call_id = inc_.call_id;
      abort_fin.call_name = inc_.fn_name;
      abort_fin.has_call = false;
      ev.tool_events.push_back(std::move(abort_fin));
    } else if (!finished_ok && bare_invoke) {
      emit_text(ev, tool_buf_);
    }
    tool_buf_.clear();
    reset_incremental_state();
    state_ = State::InText;
  }
  return ev;
}

}  // namespace arcjet::server
