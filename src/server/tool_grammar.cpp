#include "tool_grammar.h"

#include <algorithm>
#include <initializer_list>

#include "json.h"
#include "tokenizer.h"

namespace arcjet::server {
namespace {

constexpr bool is_ws(uint8_t c) noexcept { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }
constexpr bool is_digit(uint8_t c) noexcept { return c >= '0' && c <= '9'; }
constexpr int hex_value(uint8_t c) noexcept {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

constexpr std::string_view kLiterals[3] = {"true", "false", "null"};

// UTF-8 lead byte -> (continuation bytes needed, allowed range of the first continuation byte).
// Returns false for bytes that cannot start a well-formed sequence (RFC 3629, no surrogates).
bool utf8_lead(uint8_t c, uint8_t& need, uint8_t& lo, uint8_t& hi) noexcept {
  lo = 0x80;
  hi = 0xBF;
  if (c >= 0xC2 && c <= 0xDF) {
    need = 1;
  } else if (c == 0xE0) {
    need = 2;
    lo = 0xA0;
  } else if (c == 0xED) {
    need = 2;
    hi = 0x9F;
  } else if (c >= 0xE1 && c <= 0xEF) {
    need = 2;
  } else if (c == 0xF0) {
    need = 3;
    lo = 0x90;
  } else if (c >= 0xF1 && c <= 0xF3) {
    need = 3;
  } else if (c == 0xF4) {
    need = 3;
    hi = 0x8F;
  } else {
    return false;
  }
  return true;
}

}  // namespace

// ============================================================================
// JsonPrefixValidator
// ============================================================================

bool JsonPrefixValidator::in_object() const noexcept {
  if (depth_ == 0) return false;
  const uint32_t d = depth_ - 1;
  return ((obj_bits_[d / 64] >> (d % 64)) & 1ULL) != 0;
}

bool JsonPrefixValidator::push(bool is_object) noexcept {
  if (depth_ >= kMaxDepth) return false;
  const uint32_t d = depth_;
  const uint64_t bit = 1ULL << (d % 64);
  if (is_object) {
    obj_bits_[d / 64] |= bit;
  } else {
    obj_bits_[d / 64] &= ~bit;
  }
  ++depth_;
  return true;
}

void JsonPrefixValidator::pop() noexcept {
  if (depth_ > 0) --depth_;
}

void JsonPrefixValidator::end_value() noexcept { mode_ = Mode::After; }

bool JsonPrefixValidator::start_value(uint8_t c) noexcept {
  const bool top = (depth_ == 0);
  const JsonKind k = top ? top_ : JsonKind::Any;
  auto kind_ok = [&](JsonKind want) { return k == JsonKind::Any || k == want; };
  if (c == '{') {
    if (!kind_ok(JsonKind::Object) || !push(true)) return false;
    mode_ = Mode::KeyOrEnd;
    return true;
  }
  if (c == '[') {
    if (!kind_ok(JsonKind::Array) || !push(false)) return false;
    mode_ = Mode::ValueOrEnd;
    return true;
  }
  if (c == '"') {
    if (!kind_ok(JsonKind::String)) return false;
    mode_ = Mode::Str;
    str_ret_ = Mode::After;
    return true;
  }
  const bool numeric = (k == JsonKind::Any || k == JsonKind::Number || k == JsonKind::Integer);
  if (c == '-' && numeric) {
    mode_ = Mode::NumMinus;
    num_digits_ = 0;
    return true;
  }
  if (is_digit(c) && numeric) {
    mode_ = (c == '0') ? Mode::NumZero : Mode::NumInt;
    num_digits_ = 1;
    return true;
  }
  for (uint8_t i = 0; i < 3; ++i) {
    if (c != static_cast<uint8_t>(kLiterals[i][0])) continue;
    const JsonKind lk = (i == 2) ? JsonKind::Null : JsonKind::Boolean;
    if (!kind_ok(lk)) return false;
    mode_ = Mode::Lit;
    lit_id_ = i;
    lit_pos_ = 1;
    return true;
  }
  return false;
}

bool JsonPrefixValidator::step_after(uint8_t c) noexcept {
  if (is_ws(c)) return true;
  if (depth_ == 0) return false;
  if (c == ',') {
    mode_ = in_object() ? Mode::Key : Mode::Value;
    return true;
  }
  if ((c == '}' && in_object()) || (c == ']' && !in_object())) {
    pop();
    end_value();
    return true;
  }
  return false;
}

bool JsonPrefixValidator::step_number(uint8_t c) noexcept {
  const bool int_only = (depth_ == 0 && top_ == JsonKind::Integer);
  switch (mode_) {
    case Mode::NumMinus:
      if (!is_digit(c)) return false;
      mode_ = (c == '0') ? Mode::NumZero : Mode::NumInt;
      num_digits_ = 1;
      return true;
    case Mode::NumZero:
    case Mode::NumInt:
      if (is_digit(c) && mode_ == Mode::NumInt) {
        if (num_digits_ >= kMaxIntDigits) return false;
        ++num_digits_;
        return true;
      }
      if (is_digit(c)) return false;  // leading zero
      if (c == '.' && !int_only) {
        mode_ = Mode::NumDot;
        return true;
      }
      if ((c == 'e' || c == 'E') && !int_only) {
        mode_ = Mode::NumE;
        return true;
      }
      break;
    case Mode::NumDot:
      if (!is_digit(c)) return false;
      mode_ = Mode::NumFrac;
      return true;
    case Mode::NumFrac:
      if (is_digit(c)) return true;
      if (c == 'e' || c == 'E') {
        mode_ = Mode::NumE;
        return true;
      }
      break;
    case Mode::NumE:
      if (c == '+' || c == '-') {
        mode_ = Mode::NumESign;
        return true;
      }
      [[fallthrough]];
    case Mode::NumESign:
      if (!is_digit(c)) return false;
      mode_ = Mode::NumExp;
      num_digits_ = 1;
      return true;
    case Mode::NumExp:
      if (is_digit(c)) {
        if (num_digits_ >= kMaxExpDigits) return false;
        ++num_digits_;
        return true;
      }
      break;
    default:
      return false;
  }
  // A terminal number state followed by a non-number byte: the number ends here.
  const Mode saved = mode_;
  mode_ = Mode::After;
  if (step_after(c)) return true;
  mode_ = saved;
  return false;
}

bool JsonPrefixValidator::feed(uint8_t c) noexcept {
  const JsonPrefixValidator saved = *this;
  bool ok = false;
  switch (mode_) {
    case Mode::Value:
      ok = is_ws(c) || start_value(c);
      break;
    case Mode::ValueOrEnd:
      if (c == ']') {
        pop();
        end_value();
        ok = true;
      } else {
        ok = is_ws(c) || start_value(c);
      }
      break;
    case Mode::KeyOrEnd:
    case Mode::Key:
      if (is_ws(c)) {
        ok = true;
      } else if (c == '"') {
        mode_ = Mode::Str;
        str_ret_ = Mode::Colon;
        ok = true;
      } else if (c == '}' && mode_ == Mode::KeyOrEnd) {
        pop();
        end_value();
        ok = true;
      }
      break;
    case Mode::Colon:
      if (is_ws(c)) {
        ok = true;
      } else if (c == ':') {
        mode_ = Mode::Value;
        ok = true;
      }
      break;
    case Mode::After:
      ok = step_after(c);
      break;
    case Mode::Str:
      if (c == '"') {
        mode_ = str_ret_;
        ok = true;
      } else if (c == '\\') {
        mode_ = Mode::Esc;
        ok = true;
      } else if (c < 0x20) {
        ok = false;
      } else if (c < 0x80) {
        ok = true;
      } else if (utf8_lead(c, utf8_need_, utf8_lo_, utf8_hi_)) {
        mode_ = Mode::Utf8;
        ok = true;
      }
      break;
    case Mode::Utf8:
      if (c >= utf8_lo_ && c <= utf8_hi_) {
        utf8_lo_ = 0x80;
        utf8_hi_ = 0xBF;
        if (--utf8_need_ == 0) mode_ = Mode::Str;
        ok = true;
      }
      break;
    case Mode::Esc:
      if (c == 'u') {
        mode_ = Mode::Hex;
        hex_n_ = 0;
        hex_val_ = 0;
        ok = true;
      } else if (c == '"' || c == '\\' || c == '/' || c == 'b' || c == 'f' || c == 'n' ||
                 c == 'r' || c == 't') {
        mode_ = Mode::Str;
        ok = true;
      }
      break;
    case Mode::Hex: {
      const int h = hex_value(c);
      if (h < 0) break;
      hex_val_ = (hex_val_ << 4) | static_cast<uint32_t>(h);
      if (++hex_n_ < 4) {
        ok = true;
        break;
      }
      if (hex_val_ >= 0xDC00 && hex_val_ <= 0xDFFF) break;  // lone low surrogate
      mode_ = (hex_val_ >= 0xD800 && hex_val_ <= 0xDBFF) ? Mode::LowBs : Mode::Str;
      ok = true;
      break;
    }
    case Mode::LowBs:
      if (c == '\\') {
        mode_ = Mode::LowU;
        ok = true;
      }
      break;
    case Mode::LowU:
      if (c == 'u') {
        mode_ = Mode::LowHex;
        hex_n_ = 0;
        ok = true;
      }
      break;
    case Mode::LowHex: {
      const int h = hex_value(c);
      if (h < 0) break;
      if (hex_n_ == 0 && h != 0xD) break;
      if (hex_n_ == 1 && h < 0xC) break;
      if (++hex_n_ == 4) mode_ = Mode::Str;
      ok = true;
      break;
    }
    case Mode::Lit: {
      const std::string_view lit = kLiterals[lit_id_];
      if (c == static_cast<uint8_t>(lit[lit_pos_])) {
        if (++lit_pos_ == lit.size()) end_value();
        ok = true;
      }
      break;
    }
    default:
      ok = step_number(c);
      break;
  }
  if (!ok) *this = saved;
  return ok;
}

bool JsonPrefixValidator::feed(std::string_view bytes) noexcept {
  for (char ch : bytes) {
    if (!feed(static_cast<uint8_t>(ch))) return false;
  }
  return true;
}

bool JsonPrefixValidator::complete() const noexcept {
  if (depth_ != 0) return false;
  switch (mode_) {
    case Mode::After:
    case Mode::NumZero:
    case Mode::NumInt:
    case Mode::NumFrac:
    case Mode::NumExp:
      return true;
    default:
      return false;
  }
}

uint8_t JsonPrefixValidator::closing_byte() const noexcept {
  const uint8_t container_close = in_object() ? '}' : ']';
  switch (mode_) {
    case Mode::Value:
      if (depth_ == 0) {
        switch (top_) {
          case JsonKind::Object: return '{';
          case JsonKind::Array: return '[';
          case JsonKind::String: return '"';
          case JsonKind::Boolean: return 't';
          case JsonKind::Null: return 'n';
          default: return '0';
        }
      }
      return '0';
    case Mode::ValueOrEnd: return ']';
    case Mode::KeyOrEnd: return '}';
    case Mode::Key: return '"';
    case Mode::Colon: return ':';
    case Mode::After: return depth_ == 0 ? 0 : container_close;
    case Mode::Str: return '"';
    case Mode::Esc: return 'n';
    case Mode::Hex: return '0';
    case Mode::LowBs: return '\\';
    case Mode::LowU: return 'u';
    case Mode::LowHex: return hex_n_ == 0 ? 'D' : (hex_n_ == 1 ? 'C' : '0');
    case Mode::Utf8: return utf8_lo_;
    case Mode::NumMinus:
    case Mode::NumDot:
    case Mode::NumE:
    case Mode::NumESign:
      return '0';
    case Mode::NumZero:
    case Mode::NumInt:
    case Mode::NumFrac:
    case Mode::NumExp:
      return depth_ == 0 ? 0 : container_close;
    case Mode::Lit: return static_cast<uint8_t>(kLiterals[lit_id_][lit_pos_]);
  }
  return 0;
}

// ============================================================================
// ToolGrammarSpec
// ============================================================================

namespace {

constexpr std::string_view kTagLits[7] = {"<function=",   "<parameter=", "</parameter>",
                                          "</function>", "name=\"",     "<parameter",
                                          "</invoke>"};
constexpr uint8_t kLitFnOpen = 0;
constexpr uint8_t kLitParamOpen = 1;
constexpr uint8_t kLitParamClose = 2;
constexpr uint8_t kLitFnClose = 3;
constexpr uint8_t kLitAttrName = 4;
constexpr uint8_t kLitParamWord = 5;
constexpr uint8_t kLitInvokeClose = 6;
constexpr std::string_view kParamClose = kTagLits[kLitParamClose];
constexpr std::string_view kInvokeOpenWord = "<invoke";
constexpr int kCloseToken = 256;
constexpr int kOpenToken = 257;

uint8_t close_quote_byte(const CodeQuoteTracker& q) noexcept {
  CodeQuoteTracker probe_nl = q;
  probe_nl.feed('\n');
  if (!probe_nl.quoted()) return static_cast<uint8_t>('\n');
  CodeQuoteTracker probe_bt = q;
  for (int i = 0; i < 3; ++i) probe_bt.feed('`');
  return probe_bt.quoted() ? static_cast<uint8_t>('\n') : static_cast<uint8_t>('`');
}

bool schema_kind(const JsonValue& pschema, bool& raw, JsonKind& kind) {
  raw = true;
  kind = JsonKind::Any;
  if (!pschema.is_object()) return true;
  const JsonValue* t = pschema.find("type");
  if (!t || !t->is_string()) return true;
  const std::string& ty = t->as_string();
  if (ty == "integer") kind = JsonKind::Integer;
  else if (ty == "number") kind = JsonKind::Number;
  else if (ty == "boolean") kind = JsonKind::Boolean;
  else if (ty == "null") kind = JsonKind::Null;
  else if (ty == "array") kind = JsonKind::Array;
  else if (ty == "object") kind = JsonKind::Object;
  else return true;  // "string" and unknown types: raw text (the parser keeps it as a string)
  raw = false;
  return true;
}

}  // namespace

ToolGrammarSpec ToolGrammarSpec::from_tools(const std::vector<ToolDefinition>& tools,
                                            const ToolChoice& tool_choice) {
  bool restrict_specific = false;
  if (tool_choice.mode == ToolChoiceMode::Specific && !tool_choice.specific_name.empty()) {
    for (const auto& t : tools) restrict_specific |= (t.name == tool_choice.specific_name);
  }
  ToolGrammarSpec spec;
  for (const auto& tool : tools) {
    if (tool.name.empty()) continue;
    if (restrict_specific && tool.name != tool_choice.specific_name) continue;
    bool dup = false;
    for (const auto& f : spec.functions) dup |= (f.name == tool.name);
    if (dup) continue;
    Function fn;
    fn.name = tool.name;
    const JsonValue* props =
        tool.parameters.is_object() ? tool.parameters.find("properties") : nullptr;
    if (!props || !props->is_object() || props->as_object().size() > kMaxTrackedParams) {
      fn.open_params = true;
    } else {
      for (const auto& [pname, pschema] : props->as_object()) {
        if (pname.empty()) continue;
        Param p;
        p.name = pname;
        schema_kind(pschema, p.raw, p.kind);
        fn.params.push_back(std::move(p));
      }
      std::sort(fn.params.begin(), fn.params.end(),
                [](const Param& a, const Param& b) { return a.name < b.name; });
      fn.params.erase(std::unique(fn.params.begin(), fn.params.end(),
                                  [](const Param& a, const Param& b) { return a.name == b.name; }),
                      fn.params.end());
      if (const JsonValue* req = tool.parameters.find("required"); req && req->is_array()) {
        for (const auto& r : req->as_array()) {
          if (!r.is_string()) continue;
          for (auto& p : fn.params) {
            if (p.name == r.as_string() && !p.required) {
              p.required = true;
              ++fn.required_count;
            }
          }
        }
      }
    }
    spec.functions.push_back(std::move(fn));
  }
  std::sort(spec.functions.begin(), spec.functions.end(),
            [](const Function& a, const Function& b) { return a.name < b.name; });
  spec.require_tool_call =
      !spec.functions.empty() &&
      (tool_choice.mode == ToolChoiceMode::Required ||
       tool_choice.mode == ToolChoiceMode::Specific);
  return spec;
}

// ============================================================================
// GuardVocab
// ============================================================================

std::shared_ptr<const GuardVocab> GuardVocab::from_tokenizer(const BpeTokenizer& tok) {
  auto v = std::make_shared<GuardVocab>();
  const uint32_t n = static_cast<uint32_t>(tok.vocab_size());
  v->offsets_.reserve(n);
  v->control_.reserve(n);
  for (uint32_t id = 0; id < n; ++id) {
    const std::string raw = tok.decode_token_raw_bytes(id, /*skip_special_tokens=*/false);
    const bool control = raw.empty() || tok.is_added_token(id);
    v->offsets_.emplace_back(static_cast<uint32_t>(v->arena_.size()),
                             static_cast<uint32_t>(control ? 0 : raw.size()));
    if (!control) v->arena_ += raw;
    v->control_.push_back(control ? 1 : 0);
  }
  auto id_of = [&](std::string_view t) {
    const auto id = tok.token_to_id(t);
    return id ? *id : UINT32_MAX;
  };
  v->tags_.tool_open = id_of("<tool_call>");
  v->tags_.tool_close = id_of("</tool_call>");
  v->tags_.think_open = id_of("<think>");
  v->tags_.think_close = id_of("</think>");
  v->tags_.im_end = id_of("<|im_end|>");
  v->tags_.eos = id_of("<|endoftext|>");
  v->tags_.im_start = id_of("<|im_start|>");
  v->finalize();
  return v;
}

std::shared_ptr<const GuardVocab> GuardVocab::from_entries(std::vector<Entry> entries, Tags tags) {
  auto v = std::make_shared<GuardVocab>();
  for (uint32_t id = 0; id < static_cast<uint32_t>(entries.size()); ++id) {
    const auto& e = entries[id];
    if (e.control) {
      if (tags.im_end == UINT32_MAX && e.bytes == "<|im_end|>") tags.im_end = id;
      if (tags.eos == UINT32_MAX && e.bytes == "<|endoftext|>") tags.eos = id;
      if (tags.im_start == UINT32_MAX && e.bytes == "<|im_start|>") tags.im_start = id;
    }
    v->offsets_.emplace_back(static_cast<uint32_t>(v->arena_.size()),
                             static_cast<uint32_t>(e.control ? 0 : e.bytes.size()));
    if (!e.control) v->arena_ += e.bytes;
    v->control_.push_back(e.control || e.bytes.empty() ? 1 : 0);
  }
  v->tags_ = tags;
  v->finalize();
  return v;
}

void GuardVocab::finalize() {
  // The structural tags are matched by token id and never carry grammar bytes, whatever the
  // tokenizer file says about them (deploy #4: `</tool_call>` was an ordinary vocab entry, so
  // Phase::End refused it as the text "</tool_call>" and every call ended in a violation).
  for (uint32_t id : {tags_.tool_open, tags_.tool_close, tags_.think_open, tags_.think_close}) {
    if (id < size()) {
      control_[id] = 1;
      offsets_[id].second = 0;
    }
  }
  byte_token_.fill(UINT32_MAX);
  for (uint32_t id = 0; id < size(); ++id) {
    if (control_[id] == 0 && offsets_[id].second == 1) {
      const auto b = static_cast<uint8_t>(arena_[offsets_[id].first]);
      if (byte_token_[b] == UINT32_MAX) byte_token_[b] = id;
    }
  }
}

std::string_view GuardVocab::bytes(uint32_t id) const noexcept {
  if (id >= size()) return {};
  return std::string_view(arena_).substr(offsets_[id].first, offsets_[id].second);
}

// ============================================================================
// ToolCallGuard
// ============================================================================

ToolCallGuard::ToolCallGuard(std::shared_ptr<const GuardVocab> vocab,
                             std::shared_ptr<const ToolGrammarSpec> spec,
                             const BpeTokenizer* draft_encoder,
                             bool starts_in_think,
                             bool split_thinking)
    : vocab_(std::move(vocab)),
      spec_(std::move(spec)),
      encoder_(draft_encoder),
      split_thinking_(split_thinking) {
  st_.thinking = starts_in_think && split_thinking;
}

bool ToolCallGuard::must_call_tool(const State& s) const noexcept {
  return spec_->require_tool_call && !s.has_tool_call &&
         (vocab_->tags().tool_open != UINT32_MAX ||
          vocab_->byte_token(static_cast<uint8_t>('<')) != UINT32_MAX);
}

bool ToolCallGuard::is_premature_stop_token(const State& s, uint32_t token) const noexcept {
  const auto& tags = vocab_->tags();
  if (token == Qwen4Config::im_end_token_id || token == Qwen4Config::eos_token_id ||
      (tags.im_end != UINT32_MAX && token == tags.im_end) ||
      (tags.eos != UINT32_MAX && token == tags.eos)) {
    return true;
  }
  if (!s.thinking &&
      (token == Qwen4Config::im_start_token_id ||
       (tags.im_start != UINT32_MAX && token == tags.im_start))) {
    return true;
  }
  return false;
}

bool ToolCallGuard::active() const noexcept {
  if (st_.phase == Phase::Broken) return false;
  return st_.phase != Phase::Text || must_call_tool(st_) || st_.tool_tag_pending ||
         st_.invoke_kmp >= kInvokeOpenWord.size();
}

bool ToolCallGuard::param_available(const State& s, uint32_t idx) const noexcept {
  if (idx >= ToolGrammarSpec::kMaxTrackedParams) return true;
  return ((s.used[idx / 64] >> (idx % 64)) & 1ULL) == 0;
}

bool ToolCallGuard::any_param_left(const State& s) const noexcept {
  const auto& fn = spec_->functions[static_cast<size_t>(s.fn)];
  if (fn.open_params) return true;
  for (uint32_t i = 0; i < fn.params.size(); ++i) {
    if (param_available(s, i)) return true;
  }
  return false;
}

bool ToolCallGuard::required_done(const State& s) const noexcept {
  const auto& fn = spec_->functions[static_cast<size_t>(s.fn)];
  return fn.open_params || s.required_seen >= fn.required_count;
}

void ToolCallGuard::enter_value(State& s) const noexcept {
  const auto& fn = spec_->functions[static_cast<size_t>(s.fn)];
  s.name_len = 0;  // reused as "value bytes so far" (capped)
  s.kmp = 0;
  s.utf8_need = 0;
  if (s.param >= 0) {
    const auto idx = static_cast<uint32_t>(s.param);
    const auto& p = fn.params[idx];
    if (idx < ToolGrammarSpec::kMaxTrackedParams) s.used[idx / 64] |= 1ULL << (idx % 64);
    if (p.required) ++s.required_seen;
    if (!p.raw) {
      s.json = JsonPrefixValidator(p.kind);
      s.phase = Phase::ValueJson;
      return;
    }
  }
  s.phase = Phase::ValueRaw;
}

// Name matching over a sorted list (functions, or the current function's parameters).
bool ToolCallGuard::step_name(State& s, uint8_t c, bool params, bool quoted_attr) const noexcept {
  const auto& fn = params ? spec_->functions[static_cast<size_t>(s.fn)] : spec_->functions[0];
  if (params && fn.open_params) {
    if (quoted_attr ? (c == '"') : (c == '>')) {
      if (s.name_len == 0) return false;
      s.param = -1;
      if (quoted_attr) {
        s.phase = Phase::PNameTrail;
      } else {
        enter_value(s);
      }
      return true;
    }
    if (c == '<' || c == '\n' || c == '\r' || (quoted_attr && c == '"')) return false;
    if (!quoted_attr && s.name_len == 0 && (c == ' ' || c == '\t')) return true;
    if (s.name_len < UINT16_MAX) ++s.name_len;
    return true;
  }
  auto name_at = [&](uint32_t i) -> const std::string& {
    return params ? fn.params[i].name : spec_->functions[i].name;
  };
  auto available = [&](uint32_t i) { return !params || param_available(s, i); };
  if (!quoted_attr && s.name_len == 0 && (c == ' ' || c == '\t')) return true;
  const bool is_term = quoted_attr ? (c == '"') : (c == '>' || c == ' ' || c == '\t');
  if (is_term) {
    if (s.name_len == 0) return false;
    // Exact match: the shortest candidate (sorted first) of length name_len.
    uint32_t exact = UINT32_MAX;
    for (uint32_t i = s.lo; i < s.hi; ++i) {
      if (name_at(i).size() == s.name_len && available(i)) exact = i;
    }
    if (exact == UINT32_MAX) return false;
    if (params) {
      s.param = static_cast<int32_t>(exact);
    } else {
      s.fn = static_cast<int32_t>(exact);
    }
    if (!quoted_attr && c == '>') {
      if (params) {
        enter_value(s);
      } else {
        s.phase = Phase::AfterFnTag;
      }
    } else {
      s.phase = params ? Phase::PNameTrail : Phase::FnNameTrail;
    }
    return true;
  }
  uint32_t lo = UINT32_MAX;
  uint32_t hi = 0;
  bool any_available = false;
  for (uint32_t i = s.lo; i < s.hi; ++i) {
    const auto& nm = name_at(i);
    if (nm.size() > s.name_len && static_cast<uint8_t>(nm[s.name_len]) == c) {
      lo = std::min(lo, i);
      hi = i + 1;
      any_available |= available(i);
    }
  }
  if (!any_available) return false;
  s.lo = lo;
  s.hi = hi;
  ++s.name_len;
  return true;
}

bool ToolCallGuard::step_byte(State& s, uint8_t c) const noexcept {
  bool ok = false;
  switch (s.phase) {
    case Phase::BodyLead:
      if (is_ws(c)) {
        ok = true;
      } else if (c == '<') {
        s.phase = Phase::Lit;
        s.lit = kLitFnOpen;
        s.lit_pos = 1;
        ok = true;
      }
      break;
    case Phase::Lit: {
      const std::string_view lit = kTagLits[s.lit];
      if (c != static_cast<uint8_t>(lit[s.lit_pos])) break;
      ok = true;
      if (++s.lit_pos < lit.size()) break;
      switch (s.lit) {
        case kLitFnOpen:
          s.phase = Phase::FnName;
          s.lo = 0;
          s.hi = static_cast<uint32_t>(spec_->functions.size());
          s.name_len = 0;
          break;
        case kLitParamOpen:
          s.phase = Phase::PName;
          s.lo = 0;
          s.hi = static_cast<uint32_t>(spec_->functions[static_cast<size_t>(s.fn)].params.size());
          s.name_len = 0;
          break;
        case kLitParamWord:
          s.phase = Phase::InvokeParamSep;
          break;
        case kLitAttrName:
          s.phase = Phase::InvokePName;
          s.lo = 0;
          s.hi = static_cast<uint32_t>(spec_->functions[static_cast<size_t>(s.fn)].params.size());
          s.name_len = 0;
          break;
        case kLitParamClose:
          s.phase = Phase::AfterParam;
          break;
        case kLitInvokeClose:
        default:
          s.phase = Phase::End;
          break;
      }
      break;
    }
    case Phase::TagOpen:
      if (c == 'p' && any_param_left(s)) {
        s.phase = Phase::Lit;
        s.lit = s.is_invoke ? kLitParamWord : kLitParamOpen;
        s.lit_pos = 2;
        ok = true;
      } else if (c == '/' && required_done(s)) {
        if (s.is_invoke) {
          s.phase = Phase::InvokeCloseTag;
        } else {
          s.phase = Phase::Lit;
          s.lit = kLitFnClose;
          s.lit_pos = 2;
        }
        ok = true;
      }
      break;
    case Phase::InvokeFnName:
      ok = step_name(s, c, /*params=*/false, /*quoted_attr=*/true);
      break;
    case Phase::InvokeParamSep:
      if (c == '=') {
        s.phase = Phase::PName;
        s.lo = 0;
        s.hi = static_cast<uint32_t>(spec_->functions[static_cast<size_t>(s.fn)].params.size());
        s.name_len = 0;
        ok = true;
      } else if (is_ws(c)) {
        s.phase = Phase::InvokeParamAttr;
        ok = true;
      }
      break;
    case Phase::InvokeParamAttr:
      if (is_ws(c)) {
        ok = true;
      } else if (c == 'n') {
        s.phase = Phase::Lit;
        s.lit = kLitAttrName;
        s.lit_pos = 1;
        ok = true;
      }
      break;
    case Phase::InvokePName:
      ok = step_name(s, c, /*params=*/true, /*quoted_attr=*/true);
      break;
    case Phase::InvokeCloseTag:
      if (c == 'f') {
        s.phase = Phase::Lit;
        s.lit = kLitFnClose;
        s.lit_pos = 3;
        ok = true;
      } else if (c == 'i') {
        s.phase = Phase::Lit;
        s.lit = kLitInvokeClose;
        s.lit_pos = 3;
        ok = true;
      }
      break;
    case Phase::FnName:
      ok = step_name(s, c, /*params=*/false, /*quoted_attr=*/false);
      break;
    case Phase::PName:
      ok = step_name(s, c, /*params=*/true, /*quoted_attr=*/false);
      break;
    case Phase::FnNameTrail:
    case Phase::PNameTrail:
      if (c == ' ' || c == '\t') {
        ok = true;
      } else if (c == '>') {
        ok = true;
        if (s.phase == Phase::FnNameTrail) {
          s.phase = Phase::AfterFnTag;
        } else {
          enter_value(s);
        }
      }
      break;
    case Phase::AfterFnTag:
    case Phase::AfterParam:
      if (is_ws(c)) {
        ok = true;
      } else if (c == '<') {
        s.phase = Phase::TagOpen;
        ok = true;
      }
      break;
    case Phase::ValueRaw:
      if (s.utf8_need > 0) {
        if (c < s.utf8_lo || c > s.utf8_hi) break;
        --s.utf8_need;
        s.utf8_lo = 0x80;
        s.utf8_hi = 0xBF;
        s.kmp = 0;
        ok = true;
      } else if (c >= 0x80) {
        ok = utf8_lead(c, s.utf8_need, s.utf8_lo, s.utf8_hi);
        s.kmp = 0;
      } else {
        ok = true;
        if (c == static_cast<uint8_t>(kParamClose[s.kmp])) {
          if (++s.kmp == kParamClose.size()) s.phase = Phase::AfterParam;
        } else {
          s.kmp = (c == '<') ? 1 : 0;
        }
      }
      if (ok && s.name_len < UINT16_MAX) ++s.name_len;
      break;
    case Phase::ValueJson:
      if (s.json.feed(c)) {
        ok = true;
      } else if (c == '<' && s.json.complete()) {
        s.phase = Phase::Lit;
        s.lit = kLitParamClose;
        s.lit_pos = 1;
        ok = true;
      }
      if (ok && s.name_len < UINT16_MAX) ++s.name_len;
      break;
    case Phase::End:
      // Ticket 19 (NAS 2026-12-10, W4_XE): the close tag is the only way out of a call — every
      // other control token (im_end / endoftext included) is refused while the guard is active —
      // so admitting unbounded whitespace here left no progress guarantee: a whitespace token
      // could outscore </tool_call> in the masked greedy redraw forever and the request ran to
      // max_new_tokens (215 steps / 256 tokens instead of ~20 / ~61). Admit at most the template's
      // own separator newline, then only the close tag. A vocabulary without the close tag keeps
      // the old permissive rule so the mask is never empty.
      if (vocab_->tags().tool_close == UINT32_MAX) {
        ok = is_ws(c);
      } else {
        ok = (c == '\n' && s.last_byte != '\n');
      }
      break;
    case Phase::ForceToolCallOpen:
      if (s.quote.quoted() && c == close_quote_byte(s.quote)) {
        s.quote.feed(static_cast<char>(c));
        ok = true;
      }
      break;
    case Phase::Text:
    case Phase::Broken:
      ok = true;
      break;
  }
  if (ok) s.last_byte = c;
  return ok;
}

namespace {
constexpr std::string_view kThinkOpenLiteral = "<think>";  // what the parser shows inside thinking
}  // namespace

void ToolCallGuard::end_thinking(State& s) noexcept {
  s.thinking = false;
  s.invoke_kmp = 0;
  s.trailing_nl = 0;
  s.req_prose_toks = 0;
  s.quote.reset();  // the answer starts outside any code the reasoning opened
  s.think_close.reset();
}

void ToolCallGuard::open_call(State& s) noexcept {
  State call{};
  call.thinking = s.thinking;
  call.has_tool_call = s.has_tool_call;
  call.quote = s.quote;
  call.phase = Phase::BodyLead;
  s = call;
}

bool ToolCallGuard::step_text_byte(State& s, char ch) const noexcept {
  const auto& tags = vocab_->tags();
  const auto c = static_cast<uint8_t>(ch);
  if (s.phase != Phase::Text) return step_byte(s, c);
  s.quote.feed(ch);
  if (s.quote.quoted() || spec_->functions.empty()) {
    s.invoke_kmp = 0;
  } else if (s.invoke_kmp < kInvokeOpenWord.size()) {
    if (c == static_cast<uint8_t>(kInvokeOpenWord[s.invoke_kmp])) {
      ++s.invoke_kmp;
    } else {
      s.invoke_kmp = (c == '<') ? 1u : 0u;
    }
  } else if (s.invoke_kmp == kInvokeOpenWord.size()) {
    if (is_ws(c)) {
      s.invoke_kmp = 8u;
    } else {
      s.invoke_kmp = (c == '<') ? 1u : 0u;
    }
  } else if (s.invoke_kmp == 8u) {
    if (is_ws(c)) {
      // stay at 8u across arbitrary attribute whitespace
    } else if (c == static_cast<uint8_t>('n')) {
      s.invoke_kmp = 9u;
    } else {
      // Non-`name=` prose after `<invoke ` (e.g. `<invoke is...`, `<invoke id="1">`)
      s.invoke_kmp = (c == '<') ? 1u : 0u;
    }
  } else {
    const std::string_view attr = kTagLits[kLitAttrName];  // "name=\""
    const size_t attr_pos = static_cast<size_t>(s.invoke_kmp - 8u);
    if (attr_pos < attr.size() && c == static_cast<uint8_t>(attr[attr_pos])) {
      if (++s.invoke_kmp == static_cast<uint8_t>(8u + attr.size())) {
        const bool thinking = s.thinking;
        const bool has_tool_call = s.has_tool_call;
        const CodeQuoteTracker quote = s.quote;
        s = State{};
        s.thinking = thinking;
        s.has_tool_call = has_tool_call;
        s.quote = quote;
        s.is_invoke = true;
        s.phase = Phase::InvokeFnName;
        s.lo = 0;
        s.hi = static_cast<uint32_t>(spec_->functions.size());
        s.name_len = 0;
        s.last_byte = c;
      }
    } else {
      s.invoke_kmp = (c == '<') ? 1u : 0u;
    }
  }
  if (s.phase == Phase::Text && must_call_tool(s) && tags.tool_open != UINT32_MAX) {
    if (s.quote.quoted() || s.invoke_kmp != 0u) {
      s.trailing_nl = 0u;
    } else if (ch == '\n') {
      if (++s.trailing_nl >= 2u) {
        s.invoke_kmp = 0u;
        s.phase = Phase::ForceToolCallOpen;
        s.last_byte = c;
      }
    } else if (ch != '\r') {
      s.trailing_nl = 0u;
    }
  }
  return true;
}

bool ToolCallGuard::step_token(State& s, uint32_t token) const noexcept {
  const auto& tags = vocab_->tags();
  if (s.phase == Phase::Text) {
    std::string_view text = vocab_->control(token) ? std::string_view{} : vocab_->bytes(token);
    if (s.think_close.pending()) {
      // The parser takes the same decision from the same bytes (`resolve_think_close`).
      using Verdict = ThinkCloseTracker::Verdict;
      Verdict v = Verdict::Pending;
      size_t used = 0;
      while (used < text.size() && v == Verdict::Pending) {
        v = s.think_close.step(text[used]);
        if (v == Verdict::Pending || text[used] == '`') ++used;
      }
      if (vocab_->control(token)) v = s.think_close.at_boundary_and_settle();
      if (v == Verdict::Pending) return true;
      text.remove_prefix(used);
      if (v == Verdict::Closed) {
        const uint8_t ticks = s.think_close.backticks_after();
        end_thinking(s);
        for (uint8_t i = 0; i < ticks; ++i) {
          if (!step_text_byte(s, '`')) return false;
        }
      }
    }
    if (s.tool_tag_pending) {
      // The parser takes the same decision from the same bytes (`ToolCallStreamParser::push`).
      ToolTagUse use = vocab_->control(token) ? ToolTagUse::Text : ToolTagUse::Undecided;
      size_t used = 0;
      while (used < text.size() && use == ToolTagUse::Undecided) {
        use = tool_tag_use(text[used]);
        if (use == ToolTagUse::Undecided) ++used;
      }
      if (use == ToolTagUse::Undecided) return true;
      text.remove_prefix(used);
      if (use == ToolTagUse::Call) {
        open_call(s);
        for (char ch : text) {
          if (!step_byte(s, static_cast<uint8_t>(ch))) return false;
        }
        return true;
      }
      s.tool_tag_pending = false;
      s.quote.separator();
      for (size_t i = 0; i < used; ++i) {
        if (!step_text_byte(s, ' ')) return false;
      }
    }
    if (must_call_tool(s) && is_premature_stop_token(s, token)) {
      return false;
    }
    // Deploy #4.2: a tag token quoted inside Markdown code is text (the stream parser applies the
    // same `CodeQuoteTracker` rule to the same bytes), so it must not arm the grammar or start
    // thinking.
    const bool quoted = !s.thinking && s.quote.quoted();
    if (token == tags.tool_open && !s.thinking && !spec_->functions.empty() && !quoted) {
      if (s.quote.after_backtick()) {
        s.invoke_kmp = 0;
        s.trailing_nl = 0;
        s.tool_tag_pending = true;
      } else {
        open_call(s);
      }
    } else if (split_thinking_ && token == tags.think_open && !s.thinking && !quoted) {
      s.thinking = true;
      s.invoke_kmp = 0;
      s.trailing_nl = 0;
      s.req_prose_toks = 0;
    } else if (split_thinking_ && token == tags.think_close && s.thinking) {
      if (!s.think_close.on_close_tag()) end_thinking(s);
    } else if (s.thinking) {
      if (token == tags.think_open) {
        s.think_close.feed(kThinkOpenLiteral);
      } else if (vocab_->control(token)) {
        s.think_close.feed('>');  // any other literal tag: "not a backtick, not a newline"
      } else {
        s.think_close.feed(text);
      }
    } else {
      // What the parser shows as text: token bytes, or an added/tag token's literal spelling
      // (no backtick, no newline), which only ends the current backtick run.
      if (vocab_->control(token)) {
        s.quote.separator();
        s.invoke_kmp = 0;
        s.trailing_nl = 0;
      } else {
        for (char ch : text) {
          if (!step_text_byte(s, ch)) return false;
        }
      }
      static constexpr uint16_t kMaxRequiredProseTokens = 128u;
      if (s.phase == Phase::Text && must_call_tool(s) && tags.tool_open != UINT32_MAX) {
        if (++s.req_prose_toks >= kMaxRequiredProseTokens) {
          s.invoke_kmp = 0u;
          s.phase = Phase::ForceToolCallOpen;
        }
      }
    }
    return true;
  }
  if (s.phase == Phase::Broken) {
    if (token == tags.tool_close) s.phase = Phase::Text;
    return true;
  }
  if (vocab_->control(token)) {
    if (token == tags.tool_open && s.phase == Phase::ForceToolCallOpen && !s.quote.quoted()) {
      open_call(s);
      return true;
    }
    if (token == tags.tool_close && s.phase == Phase::End) {
      s.has_tool_call = true;
      s.phase = Phase::Text;
      return true;
    }
    return false;
  }
  const std::string_view b = vocab_->bytes(token);
  if (b.empty()) return false;
  for (char ch : b) {
    if (!step_byte(s, static_cast<uint8_t>(ch))) return false;
  }
  return true;
}

bool ToolCallGuard::allows(uint32_t token) const noexcept {
  if (st_.phase == Phase::Broken) return true;
  State tmp = st_;
  return step_token(tmp, token);
}

void ToolCallGuard::accept(uint32_t token) noexcept {
  ++accepted_;
  State tmp = st_;
  if (step_token(tmp, token)) {
    st_ = tmp;
    return;
  }
  ++violations_;
  st_.phase = Phase::Broken;  // never wedge a request: leave the rest of this call unconstrained
}

namespace {
const char* phase_name(uint8_t p) noexcept {
  static constexpr const char* kNames[] = {
      "Text",          "BodyLead",          "Lit",             "TagOpen",
      "FnName",        "FnNameTrail",       "AfterFnTag",      "PName",
      "PNameTrail",    "ValueRaw",          "ValueJson",       "AfterParam",
      "End",           "Broken",            "ForceToolCallOpen","InvokeFnName",
      "InvokeParamSep","InvokeParamAttr",   "InvokePName",     "InvokeCloseTag"};
  return p < sizeof(kNames) / sizeof(kNames[0]) ? kNames[p] : "?";
}
}  // namespace

void ToolCallGuard::note_refused(uint32_t token) const noexcept {
  const uint64_t n = refusal_count_++;
  if (n >= kMaxRecordedRefusals) return;
  Refusal& r = refusals_[static_cast<size_t>(n)];
  r.token = token;
  r.accepted_before = accepted_;
  r.phase = st_.phase;
  r.last_byte = st_.last_byte;
  r.thinking = st_.thinking;
  r.control = vocab_->control(token);
  const std::string_view b = vocab_->bytes(token);
  // Control tokens carry no grammar bytes; keep the structural tags readable in the report.
  const auto& tags = vocab_->tags();
  const char* tag = token == tags.tool_open     ? "<tool_call>"
                    : token == tags.tool_close  ? "</tool_call>"
                    : token == tags.think_open  ? "<think>"
                    : token == tags.think_close ? "</think>"
                                                : nullptr;
  if (b.empty() && tag != nullptr) {
    const std::string_view t(tag);
    r.text_len = static_cast<uint8_t>(std::min<size_t>(t.size(), sizeof(r.text)));
    for (size_t i = 0; i < r.text_len; ++i) r.text[i] = t[i];
    return;
  }
  r.text_len = static_cast<uint8_t>(std::min<size_t>(b.size(), sizeof(r.text)));
  for (size_t i = 0; i < r.text_len; ++i) r.text[i] = b[i];
}

std::string ToolCallGuard::refusal_report() const {
  std::string out;
  const size_t shown = static_cast<size_t>(std::min<uint64_t>(refusal_count_, kMaxRecordedRefusals));
  for (size_t i = 0; i < shown; ++i) {
    const Refusal& r = refusals_[i];
    std::string text;
    for (uint8_t k = 0; k < r.text_len; ++k) {
      const auto c = static_cast<uint8_t>(r.text[k]);
      if (c >= 0x20 && c < 0x7F && c != '"' && c != '\\') {
        text.push_back(static_cast<char>(c));
      } else {
        static constexpr char kHex[] = "0123456789abcdef";
        text += "\\x";
        text.push_back(kHex[c >> 4]);
        text.push_back(kHex[c & 15]);
      }
    }
    out += "[arcjet-grammar-refusal] #" + std::to_string(i + 1) + " of " +
           std::to_string(refusal_count_) + " accepted_before=" +
           std::to_string(r.accepted_before) + " token=" + std::to_string(r.token) +
           (r.control ? " control=1" : " control=0") + " bytes=\"" + text + "\"" +
           (r.text_len == sizeof(r.text) ? "..." : "") + " phase=" +
           phase_name(static_cast<uint8_t>(r.phase)) + " last_byte=0x" +
           std::string(1, "0123456789abcdef"[r.last_byte >> 4]) +
           std::string(1, "0123456789abcdef"[r.last_byte & 15]) +
           (r.thinking ? " thinking=1" : " thinking=0") + "\n";
  }
  return out;
}

uint32_t ToolCallGuard::allowed_prefix(const uint32_t* tokens, uint32_t n) const noexcept {
  State tmp = st_;
  for (uint32_t i = 0; i < n; ++i) {
    if (!step_token(tmp, tokens[i])) return i;
  }
  return n;
}

// The template's own continuation where it is unambiguous (drafts only), or -1.
int ToolCallGuard::canonical_byte(const State& s) const noexcept {
  switch (s.phase) {
    case Phase::BodyLead:
    case Phase::AfterFnTag:
    case Phase::AfterParam:
      return s.last_byte != '\n' ? '\n' : '<';
    case Phase::Lit:
      return static_cast<uint8_t>(kTagLits[s.lit][s.lit_pos]);
    case Phase::TagOpen:
      if (!required_done(s)) return 'p';
      if (!any_param_left(s)) return '/';
      return -1;
    case Phase::FnName:
    case Phase::PName:
    case Phase::InvokeFnName:
    case Phase::InvokePName: {
      const bool params = (s.phase == Phase::PName || s.phase == Phase::InvokePName);
      const bool quoted = (s.phase == Phase::InvokeFnName || s.phase == Phase::InvokePName);
      if (params && spec_->functions[static_cast<size_t>(s.fn)].open_params) return -1;
      const auto& fn = params ? spec_->functions[static_cast<size_t>(s.fn)] : spec_->functions[0];
      int next = -1;
      uint32_t candidates = 0;
      bool exact = false;
      for (uint32_t i = s.lo; i < s.hi; ++i) {
        if (params && !param_available(s, i)) continue;
        const std::string& nm = params ? fn.params[i].name : spec_->functions[i].name;
        ++candidates;
        if (nm.size() == s.name_len) {
          exact = true;
          continue;
        }
        const int c = static_cast<uint8_t>(nm[s.name_len]);
        if (next != -1 && next != c) return -1;
        next = c;
      }
      if (exact) return candidates == 1 ? (quoted ? '"' : '>') : -1;
      return next;
    }
    case Phase::InvokeParamAttr:
      return 'n';
    case Phase::InvokeParamSep:
      return '=';
    case Phase::InvokeCloseTag:
      return 'f';
    case Phase::FnNameTrail:
    case Phase::PNameTrail:
      return '>';
    case Phase::ValueRaw:
      if (s.name_len == 0) return '\n';
      if (s.kmp >= 2) return static_cast<uint8_t>(kParamClose[s.kmp]);
      return -1;
    case Phase::ValueJson:
      return s.name_len == 0 ? '\n' : -1;
    case Phase::End:
      return s.last_byte != '\n' ? '\n' : kCloseToken;
    case Phase::ForceToolCallOpen:
      if (s.quote.quoted()) return close_quote_byte(s.quote);
      return vocab_->tags().tool_open != UINT32_MAX ? kOpenToken : -1;
    case Phase::Text:
    case Phase::Broken:
      return -1;
  }
  return -1;
}

// Strictly deterministic byte continuation: returns c in [0..255] or kCloseToken iff ONLY ONE
// legal byte/control transition exists at state `s`; otherwise -1.
int ToolCallGuard::forced_next_byte(const State& s) const noexcept {
  switch (s.phase) {
    case Phase::Lit:
      return static_cast<uint8_t>(kTagLits[s.lit][s.lit_pos]);
    case Phase::TagOpen: {
      const bool can_p = any_param_left(s);
      const bool can_slash = required_done(s);
      if (can_p && !can_slash) return 'p';
      if (!can_p && can_slash) return '/';
      return -1;
    }
    case Phase::FnName:
    case Phase::PName:
    case Phase::InvokeFnName:
    case Phase::InvokePName: {
      const bool params = (s.phase == Phase::PName || s.phase == Phase::InvokePName);
      const bool quoted = (s.phase == Phase::InvokeFnName || s.phase == Phase::InvokePName);
      if (params && spec_->functions[static_cast<size_t>(s.fn)].open_params) return -1;
      const auto& fn = params ? spec_->functions[static_cast<size_t>(s.fn)] : spec_->functions[0];
      int next = -1;
      uint32_t candidates = 0;
      bool exact = false;
      for (uint32_t i = s.lo; i < s.hi; ++i) {
        if (params && !param_available(s, i)) continue;
        const std::string& nm = params ? fn.params[i].name : spec_->functions[i].name;
        ++candidates;
        if (nm.size() == s.name_len) {
          if (!quoted) return -1;  // '>' and space/tab may branch
          exact = true;
          continue;
        }
        const int c = static_cast<uint8_t>(nm[s.name_len]);
        if (next != -1 && next != c) return -1;
        next = c;
      }
      if (exact) return candidates == 1 ? '"' : -1;
      return next;
    }
    case Phase::ValueJson: {
      if (s.json.complete()) return -1;
      // Detect single-byte deterministic literal suffixes (true, false, null).
      int found = -1;
      int cnt = 0;
      for (uint8_t ch : {'r', 'u', 'e', 'a', 'l', 's'}) {
        JsonPrefixValidator probe = s.json;
        if (probe.feed(ch)) {
          found = ch;
          if (++cnt > 1) return -1;
        }
      }
      if (cnt == 1) {
        // Verify no other printable byte is accepted (e.g. inside strings or numbers).
        JsonPrefixValidator probe_q = s.json;
        if (!probe_q.feed('"') && !probe_q.feed('0') && !probe_q.feed('{') && !probe_q.feed(' ')) {
          return found;
        }
      }
      return -1;
    }
    case Phase::End:
      if (vocab_->tags().tool_close == UINT32_MAX) return -1;
      if (s.last_byte == '\n' || vocab_->byte_token(static_cast<uint8_t>('\n')) == UINT32_MAX) {
        return kCloseToken;
      }
      return -1;
    case Phase::ForceToolCallOpen:
      if (s.quote.quoted()) return close_quote_byte(s.quote);
      return vocab_->tags().tool_open != UINT32_MAX ? kOpenToken : -1;
    default:
      return -1;
  }
}

bool ToolCallGuard::drafts_are_forced() const noexcept {
  if (!active()) return false;
  State s = st_;
  size_t steps = 0;
  for (int i = 0; i < 256; ++i) {
    const int cb = canonical_byte(s);
    if (cb < 0) break;
    const int fb = forced_next_byte(s);
    if (cb != fb) return false;
    if (cb == kCloseToken || cb == kOpenToken) {
      ++steps;
      break;
    }
    if (!step_byte(s, static_cast<uint8_t>(cb))) return false;
    ++steps;
  }
  return steps > 0;
}

std::vector<uint32_t> ToolCallGuard::forced_span_tokens(size_t max_tokens) const {
  std::vector<uint32_t> out;
  if (!active() || max_tokens == 0) return out;
  State s = st_;
  std::string text;
  bool close = false;
  bool open = false;
  for (int i = 0; i < 256; ++i) {
    const int fb = forced_next_byte(s);
    if (fb < 0) break;
    if (fb == kCloseToken) {
      close = true;
      break;
    }
    if (fb == kOpenToken) {
      open = true;
      break;
    }
    if (!step_byte(s, static_cast<uint8_t>(fb))) break;
    text.push_back(static_cast<char>(fb));
  }
  if (!text.empty()) {
    if (encoder_ != nullptr) {
      for (uint32_t t : encoder_->encode(text, /*parse_special=*/false)) {
        if (out.size() == max_tokens) return out;
        out.push_back(t);
      }
    } else {
      for (unsigned char ch : text) {
        const uint32_t bt = vocab_->byte_token(ch);
        if (bt == UINT32_MAX || out.size() == max_tokens) break;
        out.push_back(bt);
      }
    }
  }
  if (open && out.size() < max_tokens && vocab_->tags().tool_open != UINT32_MAX) {
    out.push_back(vocab_->tags().tool_open);
  }
  if (close && out.size() < max_tokens && vocab_->tags().tool_close != UINT32_MAX) {
    out.push_back(vocab_->tags().tool_close);
  }
  return out;
}

uint32_t ToolCallGuard::propose_drafts(uint32_t* out, uint32_t max_tokens) const {
  if (!active() || out == nullptr || max_tokens == 0) return 0;
  State s = st_;
  std::string text;
  bool close = false;
  bool open = false;
  for (int i = 0; i < 256; ++i) {
    const int cb = canonical_byte(s);
    if (cb < 0) break;
    if (cb == kCloseToken) {
      close = true;
      break;
    }
    if (cb == kOpenToken) {
      open = true;
      break;
    }
    if (!step_byte(s, static_cast<uint8_t>(cb))) break;
    text.push_back(static_cast<char>(cb));
  }
  uint32_t n = 0;
  if (!text.empty()) {
    if (encoder_ == nullptr) {
      if (st_.phase != Phase::ForceToolCallOpen) return 0;
      for (unsigned char ch : text) {
        const uint32_t bt = vocab_->byte_token(ch);
        if (bt == UINT32_MAX || n == max_tokens) return n;
        out[n++] = bt;
      }
    } else {
      for (uint32_t t : encoder_->encode(text, /*parse_special=*/false)) {
        if (n == max_tokens) return n;
        out[n++] = t;
      }
    }
  } else if (encoder_ == nullptr && !open) {
    return 0;
  }
  if (open && n < max_tokens && vocab_->tags().tool_open != UINT32_MAX) {
    out[n++] = vocab_->tags().tool_open;
  }
  if (close && n < max_tokens && vocab_->tags().tool_close != UINT32_MAX) {
    out[n++] = vocab_->tags().tool_close;
  }
  return n;
}

// Next byte of the shortest path that closes the call (always allowed), or kCloseToken.
int ToolCallGuard::closing_byte(const State& s) const noexcept {
  switch (s.phase) {
    case Phase::BodyLead:
    case Phase::AfterFnTag:
    case Phase::AfterParam:
      return '<';
    case Phase::Lit:
      return static_cast<uint8_t>(kTagLits[s.lit][s.lit_pos]);
    case Phase::TagOpen:
      return required_done(s) ? '/' : 'p';
    case Phase::FnName:
    case Phase::InvokeFnName: {
      const uint8_t term = (s.phase == Phase::InvokeFnName) ? '"' : '>';
      for (uint32_t i = s.lo; i < s.hi; ++i) {
        const std::string& nm = spec_->functions[i].name;
        return nm.size() == s.name_len ? term : static_cast<uint8_t>(nm[s.name_len]);
      }
      return term;
    }
    case Phase::PName:
    case Phase::InvokePName: {
      const uint8_t term = (s.phase == Phase::InvokePName) ? '"' : '>';
      const auto& fn = spec_->functions[static_cast<size_t>(s.fn)];
      if (fn.open_params) return s.name_len == 0 ? 'x' : term;
      uint32_t target = UINT32_MAX;
      for (uint32_t i = s.lo; i < s.hi && target == UINT32_MAX; ++i) {
        if (param_available(s, i) && fn.params[i].required) target = i;
      }
      for (uint32_t i = s.lo; i < s.hi && target == UINT32_MAX; ++i) {
        if (param_available(s, i)) target = i;
      }
      if (target == UINT32_MAX) return term;
      const std::string& nm = fn.params[target].name;
      return nm.size() == s.name_len ? term : static_cast<uint8_t>(nm[s.name_len]);
    }
    case Phase::InvokeParamAttr:
      return 'n';
    case Phase::InvokeParamSep:
      return '=';
    case Phase::InvokeCloseTag:
      return 'f';
    case Phase::FnNameTrail:
    case Phase::PNameTrail:
      return '>';
    case Phase::ValueRaw:
      if (s.utf8_need > 0) return s.utf8_lo;
      return static_cast<uint8_t>(kParamClose[s.kmp]);
    case Phase::ValueJson:
      return s.json.complete() ? '<' : s.json.closing_byte();
    case Phase::End:
      return kCloseToken;
    case Phase::ForceToolCallOpen:
      return s.quote.quoted() ? close_quote_byte(s.quote) : kOpenToken;
    case Phase::Text:
    case Phase::Broken:
      return '\n';
  }
  return kCloseToken;
}

uint32_t ToolCallGuard::fallback_token() const noexcept {
  if (st_.tool_tag_pending) {
    const uint32_t nl = vocab_->byte_token(static_cast<uint8_t>('\n'));
    if (nl != UINT32_MAX) return nl;
  }
  if (st_.phase == Phase::Text && st_.invoke_kmp >= kInvokeOpenWord.size()) {
    const uint8_t next_b =
        (st_.invoke_kmp == kInvokeOpenWord.size())
            ? static_cast<uint8_t>(' ')
            : static_cast<uint8_t>(kTagLits[kLitAttrName][st_.invoke_kmp - 8u]);
    const uint32_t t = vocab_->byte_token(next_b);
    if (t != UINT32_MAX) return t;
  }
  if (st_.phase == Phase::Text && must_call_tool(st_)) {
    const auto& tags = vocab_->tags();
    if (st_.thinking && split_thinking_ && tags.think_close != UINT32_MAX) {
      return tags.think_close;
    }
    if (!st_.thinking && st_.quote.quoted()) {
      const uint32_t qt = vocab_->byte_token(close_quote_byte(st_.quote));
      if (qt != UINT32_MAX) return qt;
    }
    if (tags.tool_open != UINT32_MAX) return tags.tool_open;
    if (st_.invoke_kmp < kInvokeOpenWord.size()) {
      const uint8_t next_b = static_cast<uint8_t>(kInvokeOpenWord[st_.invoke_kmp]);
      const uint32_t t = vocab_->byte_token(next_b);
      if (t != UINT32_MAX) return t;
    }
  }
  const int cb = closing_byte(st_);
  if (cb == kOpenToken) return vocab_->tags().tool_open;
  if (cb != kCloseToken) {
    const uint32_t t = vocab_->byte_token(static_cast<uint8_t>(cb));
    if (t != UINT32_MAX) return t;
  }
  return vocab_->tags().tool_close;
}

namespace {

JsonKind schema_top_kind(const JsonValue& schema) {
  if (!schema.is_object()) return JsonKind::Object;
  const auto* t = schema.find("type");
  if (!t || !t->is_string()) return JsonKind::Object;
  const auto& s = t->as_string();
  if (s == "object") return JsonKind::Object;
  if (s == "array") return JsonKind::Array;
  if (s == "string") return JsonKind::String;
  if (s == "integer") return JsonKind::Integer;
  if (s == "number") return JsonKind::Number;
  if (s == "boolean") return JsonKind::Boolean;
  if (s == "null") return JsonKind::Null;
  return JsonKind::Object;
}

bool json_values_equal(const JsonValue& a, const JsonValue& b, int depth = 0) noexcept {
  if (depth > 32) return true;
  if (a.type() != b.type()) return false;
  if (a.is_null()) return true;
  if (a.is_bool()) return a.as_bool() == b.as_bool();
  if (a.is_int()) return a.as_int() == b.as_int();
  if (a.is_number()) return a.as_double() == b.as_double();
  if (a.is_string()) return a.as_string() == b.as_string();
  if (a.is_array()) {
    const auto& aa = a.as_array();
    const auto& ba = b.as_array();
    if (aa.size() != ba.size()) return false;
    for (size_t i = 0; i < aa.size(); ++i) {
      if (!json_values_equal(aa[i], ba[i], depth + 1)) return false;
    }
    return true;
  }
  const auto& ao = a.as_object();
  const auto& bo = b.as_object();
  if (ao.size() != bo.size()) return false;
  for (const auto& [k, av] : ao) {
    const JsonValue* bv = b.find(k);
    if (bv == nullptr || !json_values_equal(av, *bv, depth + 1)) return false;
  }
  return true;
}

bool validate_schema_node(const JsonValue& val, const JsonValue& schema, int depth = 0) noexcept {
  if (depth > 32) return true;
  if (!schema.is_object()) return true;
  if (const auto* en = schema.find("enum"); en && en->is_array()) {
    bool hit = false;
    for (const auto& opt : en->as_array()) {
      if (json_values_equal(val, opt)) {
        hit = true;
        break;
      }
    }
    if (!hit) return false;
  }
  if (const auto* t = schema.find("type"); t && t->is_string()) {
    const auto& ts = t->as_string();
    if (ts == "object" && !val.is_object()) return false;
    if (ts == "array" && !val.is_array()) return false;
    if (ts == "string" && !val.is_string()) return false;
    if (ts == "boolean" && !val.is_bool()) return false;
    if (ts == "null" && !val.is_null()) return false;
    if (ts == "integer" && !val.is_int()) return false;
    if (ts == "number" && !val.is_number()) return false;
  }
  if (val.is_object()) {
    if (const auto* req = schema.find("required"); req && req->is_array()) {
      for (const auto& r : req->as_array()) {
        if (r.is_string() && val.find(r.as_string()) == nullptr) return false;
      }
    }
    if (const auto* props = schema.find("properties"); props && props->is_object()) {
      for (const auto& [k, v] : val.as_object()) {
        if (const auto* ps = props->find(k)) {
          if (!validate_schema_node(v, *ps, depth + 1)) return false;
        }
      }
    }
  } else if (val.is_array()) {
    if (const auto* items = schema.find("items")) {
      for (const auto& elem : val.as_array()) {
        if (!validate_schema_node(elem, *items, depth + 1)) return false;
      }
    }
  }
  return true;
}

}  // namespace

JsonSchemaConstraint::JsonSchemaConstraint(std::shared_ptr<const GuardVocab> vocab,
                                           JsonValue schema,
                                           uint32_t stop_token,
                                           bool starts_in_think,
                                           bool split_thinking)
    : vocab_(std::move(vocab)),
      schema_(std::move(schema)),
      stop_token_(stop_token),
      in_think_(starts_in_think && split_thinking),
      split_thinking_(split_thinking),
      validator_(schema_top_kind(schema_)) {
  buffer_.reserve(4096u);
}

bool JsonSchemaConstraint::active() const noexcept {
  return vocab_ != nullptr && !broken_ && (!in_think_ || think_close_.pending());
}

JsonSchemaConstraint::ThinkStep JsonSchemaConstraint::step_thinking(
    bool& in_think, ThinkCloseTracker& close, uint32_t token) const noexcept {
  using Verdict = ThinkCloseTracker::Verdict;
  const bool control = vocab_->control(token);
  std::string_view text = control ? std::string_view{} : vocab_->bytes(token);
  if (close.pending()) {
    Verdict v = control ? close.at_boundary_and_settle() : Verdict::Pending;
    size_t used = 0;
    while (used < text.size() && v == Verdict::Pending) {
      v = close.step(text[used]);
      if (v == Verdict::Pending) ++used;
    }
    if (v == Verdict::Pending) return ThinkStep::Thinking;
    if (v == Verdict::Closed) {
      const bool json_starts_here = close.backticks_after() == 0;
      in_think = false;
      close.reset();
      return json_starts_here ? ThinkStep::Json : ThinkStep::Refused;
    }
    text.remove_prefix(used);
  }
  if (split_thinking_ && token == vocab_->tags().think_close) {
    if (!close.on_close_tag()) in_think = false;
  } else if (token == vocab_->tags().think_open) {
    close.feed(kThinkOpenLiteral);
  } else if (control) {
    close.feed('>');
  } else {
    close.feed(text);
  }
  return ThinkStep::Thinking;
}

bool JsonSchemaConstraint::schema_satisfied() const {
  if (!validator_.complete()) return false;
  if (!schema_.is_object() || schema_.as_object().empty()) return true;
  auto parsed = JsonValue::parse(buffer_);
  if (!parsed.ok()) return false;
  return validate_schema_node(parsed.value(), schema_);
}

bool JsonSchemaConstraint::allows(uint32_t token) const noexcept {
  if (broken_ || vocab_ == nullptr) return true;
  if (in_think_) {
    if (!think_close_.pending()) return true;
    bool thinking = true;
    ThinkCloseTracker close = think_close_;
    const ThinkStep st = step_thinking(thinking, close, token);
    if (st != ThinkStep::Json) return st == ThinkStep::Thinking;
  }
  if (token == stop_token_ || token == Qwen4Config::im_end_token_id ||
      token == Qwen4Config::eos_token_id) {
    try {
      return schema_satisfied();
    } catch (...) {
      return false;
    }
  }
  if (vocab_->control(token)) return false;
  const std::string_view bytes = vocab_->bytes(token);
  if (bytes.empty()) return false;
  JsonPrefixValidator probe = validator_;
  return probe.feed(bytes);
}

void JsonSchemaConstraint::accept(uint32_t token) noexcept {
  if (broken_ || vocab_ == nullptr) return;
  if (in_think_) {
    const ThinkStep st = step_thinking(in_think_, think_close_, token);
    if (st == ThinkStep::Refused) broken_ = true;
    if (st != ThinkStep::Json) return;
  }
  if (token == stop_token_ || token == Qwen4Config::im_end_token_id ||
      token == Qwen4Config::eos_token_id) {
    return;
  }
  const std::string_view bytes = vocab_->bytes(token);
  if (vocab_->control(token) || !validator_.feed(bytes)) {
    broken_ = true;
    return;
  }
  constexpr size_t kMaxSchemaBufferBytes = 1048576u;
  if (buffer_.size() + bytes.size() > kMaxSchemaBufferBytes) {
    broken_ = true;
    return;
  }
  try {
    buffer_.append(bytes);
  } catch (...) {
    broken_ = true;
  }
}

uint32_t JsonSchemaConstraint::allowed_prefix(const uint32_t* tokens, uint32_t n) const noexcept {
  if (tokens == nullptr) return 0;
  if (broken_ || vocab_ == nullptr) return n;
  JsonPrefixValidator probe = validator_;
  bool thinking = in_think_;
  ThinkCloseTracker close = think_close_;
  const bool need_schema = schema_.is_object() && !schema_.as_object().empty();
  bool has_stop_token = false;
  if (need_schema) {
    for (uint32_t i = 0; i < n; ++i) {
      const uint32_t tok = tokens[i];
      if (tok == stop_token_ || tok == Qwen4Config::im_end_token_id ||
          tok == Qwen4Config::eos_token_id) {
        has_stop_token = true;
        break;
      }
    }
  }
  try {
    std::string tmp;
    if (need_schema && has_stop_token) {
      tmp = buffer_;
    }
    for (uint32_t i = 0; i < n; ++i) {
      const uint32_t tok = tokens[i];
      if (thinking) {
        const ThinkStep st = step_thinking(thinking, close, tok);
        if (st == ThinkStep::Refused) return i;
        if (st == ThinkStep::Thinking) continue;
      }
      if (tok == stop_token_ || tok == Qwen4Config::im_end_token_id ||
          tok == Qwen4Config::eos_token_id) {
        if (!probe.complete()) return i;
        if (!need_schema) continue;
        auto p = JsonValue::parse(tmp);
        if (!p.ok() || !validate_schema_node(p.value(), schema_)) return i;
        continue;
      }
      if (vocab_->control(tok)) return i;
      const std::string_view b = vocab_->bytes(tok);
      if (b.empty() || !probe.feed(b)) return i;
      if (need_schema && has_stop_token) {
        if (tmp.size() + b.size() > 1048576u) return i;
        tmp.append(b);
      }
    }
    return n;
  } catch (...) {
    return 0;
  }
}

uint32_t JsonSchemaConstraint::propose_drafts(uint32_t* /*out*/, uint32_t /*max_tokens*/) const {
  return 0u;
}

uint32_t JsonSchemaConstraint::fallback_token() const noexcept {
  if (vocab_ == nullptr) return stop_token_;
  if (think_close_.needs_backtick()) {
    const uint32_t tick = vocab_->byte_token(static_cast<uint8_t>('`'));
    if (tick != UINT32_MAX) return tick;
  }
  try {
    if (schema_satisfied()) return stop_token_;
  } catch (...) {
    return stop_token_;
  }
  const uint8_t cb = validator_.closing_byte();
  if (cb != 0) {
    const uint32_t bt = vocab_->byte_token(cb);
    if (bt != UINT32_MAX) return bt;
  }
  return stop_token_;
}

// ============================================================================
// ForceCloseThinkConstraint
// ============================================================================

ForceCloseThinkConstraint::ForceCloseThinkConstraint(TokenConstraint* inner,
                                                     uint32_t think_open_id,
                                                     uint32_t think_close_id,
                                                     uint32_t newline_id,
                                                     bool starts_in_think,
                                                     bool split_thinking,
                                                     uint32_t force_close_budget,
                                                     const GuardVocab* vocab) noexcept
    : inner_(inner),
      vocab_(vocab),
      think_open_id_(think_open_id),
      think_close_id_(think_close_id),
      newline_id_(newline_id),
      split_thinking_(split_thinking),
      in_think_(starts_in_think && split_thinking) {
  const uint32_t close_len = (newline_id_ != UINT32_MAX) ? 2u : 1u;
  think_limit_ = (force_close_budget > close_len) ? (force_close_budget - close_len) : 1u;
}

void ForceCloseThinkConstraint::notify_closed_by_text() noexcept {
  if (in_think_) {
    in_think_ = false;
    phase_ = Phase::Done;
  }
}

void ForceCloseThinkConstraint::notify_close_was_quoted() noexcept {
  if (phase_ != Phase::Done || ban_reopen_ || in_think_) return;
  in_think_ = true;
  phase_ = Phase::Monitoring;
}

bool ForceCloseThinkConstraint::step_reopen_kmp(uint8_t& kmp, uint32_t token) const noexcept {
  static constexpr std::string_view kThinkLiteral = "<think>";
  if (kmp >= kThinkLiteral.size()) kmp = 0u;
  if (token == think_open_id_) {
    kmp = 0u;
    return false;
  }
  if (vocab_ == nullptr) return true;
  if (vocab_->control(token)) {
    kmp = 0u;
    return true;
  }
  for (char ch : vocab_->bytes(token)) {
    const auto c = static_cast<uint8_t>(ch);
    if (c == static_cast<uint8_t>(kThinkLiteral[kmp])) {
      if (++kmp == kThinkLiteral.size()) {
        kmp = 0u;
        return false;
      }
    } else {
      kmp = (c == static_cast<uint8_t>('<')) ? 1u : 0u;
    }
  }
  return true;
}

bool ForceCloseThinkConstraint::active() const noexcept {
  if (phase_ == Phase::ForceCloseTag || phase_ == Phase::ForceNewline) return true;
  if (ban_reopen_) return true;
  return inner_ ? inner_->active() : false;
}

bool ForceCloseThinkConstraint::blocks_speculative_block_drafter() const noexcept {
  if (phase_ == Phase::ForceCloseTag || phase_ == Phase::ForceNewline) return true;
  return inner_ != nullptr && inner_->blocks_speculative_block_drafter();
}

bool ForceCloseThinkConstraint::allows(uint32_t token) const noexcept {
  if (phase_ == Phase::ForceCloseTag) return token == think_close_id_;
  if (phase_ == Phase::ForceNewline) return token == newline_id_;
  if (ban_reopen_) {
    uint8_t kmp = reopen_kmp_;
    if (!step_reopen_kmp(kmp, token)) return false;
  }
  return inner_ ? inner_->allows(token) : true;
}

void ForceCloseThinkConstraint::accept(uint32_t token) noexcept {
  SimState s{phase_, in_think_, ban_reopen_, reopen_kmp_, think_toks_};
  (void)advance_sim(s, token);
  phase_ = s.phase;
  in_think_ = s.in_think;
  ban_reopen_ = s.ban_reopen;
  reopen_kmp_ = s.reopen_kmp;
  think_toks_ = s.think_toks;
  if (inner_) inner_->accept(token);
}

uint32_t ForceCloseThinkConstraint::allowed_prefix(const uint32_t* tokens,
                                                   uint32_t n) const noexcept {
  SimState s{phase_, in_think_, ban_reopen_, reopen_kmp_, think_toks_};
  uint32_t ok = 0u;
  for (; ok < n; ++ok) {
    if (!advance_sim(s, tokens[ok])) break;
  }
  if (inner_ && ok > 0u) {
    ok = std::min(ok, inner_->allowed_prefix(tokens, ok));
  }
  return ok;
}

uint32_t ForceCloseThinkConstraint::propose_drafts(uint32_t* out, uint32_t max_tokens) const {
  if (out == nullptr || max_tokens == 0u) return 0u;
  if (phase_ == Phase::ForceCloseTag) {
    out[0] = think_close_id_;
    if (newline_id_ != UINT32_MAX && max_tokens >= 2u) {
      out[1] = newline_id_;
      return 2u;
    }
    return 1u;
  }
  if (phase_ == Phase::ForceNewline) {
    out[0] = newline_id_;
    return 1u;
  }
  return inner_ ? inner_->propose_drafts(out, max_tokens) : 0u;
}

bool ForceCloseThinkConstraint::drafts_are_forced() const noexcept {
  if (phase_ == Phase::ForceCloseTag || phase_ == Phase::ForceNewline) return true;
  return inner_ ? inner_->drafts_are_forced() : false;
}

void ForceCloseThinkConstraint::note_refused(uint32_t token) const noexcept {
  if (phase_ == Phase::ForceCloseTag || phase_ == Phase::ForceNewline) return;
  if (ban_reopen_) {
    uint8_t kmp = reopen_kmp_;
    if (!step_reopen_kmp(kmp, token)) return;
  }
  if (inner_) inner_->note_refused(token);
}

uint32_t ForceCloseThinkConstraint::fallback_token() const noexcept {
  if (phase_ == Phase::ForceCloseTag) return think_close_id_;
  if (phase_ == Phase::ForceNewline) return newline_id_;
  if (inner_) {
    const uint32_t fb = inner_->fallback_token();
    if (allows(fb)) return fb;
  }
  if (newline_id_ != UINT32_MAX && allows(newline_id_)) return newline_id_;
  if (vocab_ != nullptr) {
    for (char blank : {'\n', ' '}) {  // the newline also when the close is written without one (T08)
      const uint32_t t = vocab_->byte_token(static_cast<uint8_t>(blank));
      if (t != UINT32_MAX && allows(t)) return t;
    }
  }
  return think_close_id_;
}

bool ForceCloseThinkConstraint::advance_sim(SimState& s, uint32_t token) const noexcept {
  if (s.phase == Phase::ForceCloseTag) {
    if (token != think_close_id_) return false;
    s.in_think = false;
    s.reopen_kmp = 0u;
    s.phase = (newline_id_ != UINT32_MAX) ? Phase::ForceNewline : Phase::Done;
    return true;
  }
  if (s.phase == Phase::ForceNewline) {
    if (token != newline_id_) return false;
    s.reopen_kmp = 0u;
    s.phase = Phase::Done;
    return true;
  }
  if (s.ban_reopen && !step_reopen_kmp(s.reopen_kmp, token)) {
    return false;
  }
  if (s.phase == Phase::Done) return true;

  if (s.in_think) {
    if (token == think_close_id_) {
      s.in_think = false;
      s.phase = Phase::Done;
    } else {
      ++s.think_toks;
      if (think_limit_ > 0u && s.think_toks >= think_limit_) {
        s.phase = Phase::ForceCloseTag;
        s.ban_reopen = (think_open_id_ != UINT32_MAX || vocab_ != nullptr);
      }
    }
  } else if (split_thinking_ && think_open_id_ != UINT32_MAX && token == think_open_id_) {
    s.in_think = true;
    ++s.think_toks;
    if (think_limit_ > 0u && s.think_toks >= think_limit_) {
      s.phase = Phase::ForceCloseTag;
      s.ban_reopen = true;
    }
  }
  return true;
}

}  // namespace arcjet::server
