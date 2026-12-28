#include "tool_grammar.h"

#include "chat_template.h"
#include "json.h"
#include "test_harness.h"
#include "tokenizer.h"
#include "tool_parser.h"

#include <map>
#include <memory>

#include <string>
#include <string_view>
#include <utility>
#include <vector>

using arcjet::server::JsonKind;
using arcjet::server::JsonPrefixValidator;
using arcjet::server::BpeTokenizer;
using arcjet::server::GuardVocab;
using arcjet::server::JsonValue;
using arcjet::server::ToolCallGuard;
using arcjet::server::ToolCallStreamParser;
using arcjet::server::ToolChoice;
using arcjet::server::ToolChoiceMode;
using arcjet::server::ToolDefinition;
using arcjet::server::ToolGrammarSpec;

namespace {

// Feeds `text` one byte at a time; returns the number of bytes accepted before the first refusal.
size_t accepted_prefix(JsonPrefixValidator& v, std::string_view text) {
  for (size_t i = 0; i < text.size(); ++i) {
    if (!v.feed(static_cast<uint8_t>(text[i]))) return i;
  }
  return text.size();
}

bool valid_complete(std::string_view text, JsonKind kind = JsonKind::Any) {
  JsonPrefixValidator v(kind);
  return accepted_prefix(v, text) == text.size() && v.complete();
}

// Index of the first refused byte (text.size() if all accepted).
size_t refused_at(std::string_view text, JsonKind kind = JsonKind::Any) {
  JsonPrefixValidator v(kind);
  return accepted_prefix(v, text);
}

// Drives the validator only through closing_byte() and checks it reaches a parseable value.
std::string close_with_policy(std::string_view prefix, JsonKind kind) {
  JsonPrefixValidator v(kind);
  std::string out(prefix);
  if (accepted_prefix(v, prefix) != prefix.size()) return "<prefix refused>";
  for (int guard = 0; guard < 4096 && !v.complete(); ++guard) {
    const uint8_t b = v.closing_byte();
    if (b == 0 || !v.feed(b)) return "<closing byte refused>";
    out.push_back(static_cast<char>(b));
  }
  return out;
}

}  // namespace

ARCJET_TEST(json_validator_accepts_valid_documents_byte_by_byte) {
  const std::vector<std::string> docs = {
      R"({"a": 1, "b": [true, false, null], "c": {"d": "e"}})",
      R"([])",
      R"({})",
      R"(  {"nested": [[[{"x": [1, 2.5e-3, -0, 0.0, 1E+10]}]]]}  )",
      R"("plain string")",
      R"("escapes \" \\ \/ \b \f \n \r \t")",
      R"("unicode \u00e9 \u20AC \ud83d\ude00")",
      "\"raw utf8 \xC3\xA9 \xE2\x82\xAC \xF0\x9F\x98\x80\"",
      R"(-12.75e+2)",
      R"(0)",
      R"(true)",
      R"(null)",
  };
  for (const auto& d : docs) {
    ASSERT_TRUE(valid_complete(d));
    ASSERT_TRUE(JsonValue::parse(d).ok());
  }
}

ARCJET_TEST(json_validator_refuses_at_the_first_invalid_byte) {
  ASSERT_EQ(refused_at(R"({"a" 1})"), size_t{5});      // missing colon
  ASSERT_EQ(refused_at(R"({"a": 01})"), size_t{7});    // leading zero
  ASSERT_EQ(refused_at(R"([1,])"), size_t{3});         // trailing comma
  ASSERT_EQ(refused_at(R"({,})"), size_t{1});
  ASSERT_EQ(refused_at(R"("bad \x")"), size_t{6});     // invalid escape
  ASSERT_EQ(refused_at(R"("\u12G4")"), size_t{5});     // bad hex digit
  ASSERT_EQ(refused_at(R"("\udc00")"), size_t{6});     // lone low surrogate (last hex digit)
  ASSERT_EQ(refused_at(R"("\ud800x")"), size_t{7});    // high surrogate without low
  ASSERT_EQ(refused_at(R"("\ud800\u0041")"), size_t{9});  // low half not DC00..DFFF
  ASSERT_EQ(refused_at("\"\xC3(\""), size_t{2});      // bad UTF-8 continuation
  ASSERT_EQ(refused_at("\"\xED\xA0\x80\""), size_t{2});  // UTF-8 encoded surrogate
  ASSERT_EQ(refused_at("\"a\nb\""), size_t{2});        // raw control char in string
  ASSERT_EQ(refused_at(R"(tru e)"), size_t{3});
  ASSERT_EQ(refused_at(R"(1.)") , size_t{2});           // accepted so far, not complete
  ASSERT_TRUE(!valid_complete("1."));
  ASSERT_EQ(refused_at(R"(1.e5)"), size_t{2});
  ASSERT_EQ(refused_at(R"({"a":1}})"), size_t{7});      // garbage after the value
  ASSERT_EQ(refused_at(R"([1 2])"), size_t{3});
}

ARCJET_TEST(json_validator_incomplete_prefixes_are_not_complete) {
  for (std::string_view p : {"{", "[1,", R"({"a":)", R"("abc)", R"("\u00)", "-", "1e", "1e+", "nul",
                             R"({"a":1)", "\"\xE2\x82"}) {
    JsonPrefixValidator v;
    ASSERT_EQ(accepted_prefix(v, p), p.size());
    ASSERT_TRUE(!v.complete());
  }
  // Numbers are complete but may still grow.
  JsonPrefixValidator n;
  ASSERT_EQ(accepted_prefix(n, "12"), size_t{2});
  ASSERT_TRUE(n.complete());
  ASSERT_TRUE(n.feed('3'));
  ASSERT_TRUE(n.feed(' '));
  ASSERT_TRUE(n.complete());
  ASSERT_TRUE(!n.feed('4'));
}

ARCJET_TEST(json_validator_top_level_kind_restriction) {
  ASSERT_TRUE(valid_complete("42", JsonKind::Integer));
  ASSERT_TRUE(valid_complete("-7", JsonKind::Integer));
  ASSERT_EQ(refused_at("4.2", JsonKind::Integer), size_t{1});
  ASSERT_EQ(refused_at("4e2", JsonKind::Integer), size_t{1});
  ASSERT_EQ(refused_at("\"42\"", JsonKind::Integer), size_t{0});
  ASSERT_TRUE(valid_complete("4.2e1", JsonKind::Number));
  ASSERT_EQ(refused_at("five", JsonKind::Number), size_t{0});
  ASSERT_TRUE(valid_complete("false", JsonKind::Boolean));
  ASSERT_EQ(refused_at("1", JsonKind::Boolean), size_t{0});
  ASSERT_TRUE(valid_complete("null", JsonKind::Null));
  ASSERT_TRUE(valid_complete(R"(["a", 1.5])", JsonKind::Array));
  ASSERT_EQ(refused_at(R"({"a":1})", JsonKind::Array), size_t{0});
  ASSERT_TRUE(valid_complete(R"({"a":[1]})", JsonKind::Object));
  ASSERT_EQ(refused_at("[1]", JsonKind::Object), size_t{0});
  // Inner values of a typed container are unrestricted.
  ASSERT_TRUE(valid_complete(R"([1.5, "x", {"y": null}])", JsonKind::Array));
  // Whitespace around the value is fine.
  ASSERT_TRUE(valid_complete("  17 \n", JsonKind::Integer));
}

ARCJET_TEST(json_validator_bounds_keep_numbers_finite_and_depth_limited) {
  ASSERT_EQ(refused_at("1e999"), size_t{4});  // third exponent digit refused
  std::string big(JsonPrefixValidator::kMaxIntDigits + 5, '9');
  ASSERT_EQ(refused_at(big), size_t{JsonPrefixValidator::kMaxIntDigits});
  std::string deep(JsonPrefixValidator::kMaxDepth + 1, '[');
  ASSERT_EQ(refused_at(deep), size_t{JsonPrefixValidator::kMaxDepth});
}

ARCJET_TEST(json_validator_closing_policy_always_reaches_a_parseable_value) {
  const std::vector<std::pair<std::string, JsonKind>> cases = {
      {"", JsonKind::Any},        {"", JsonKind::Object},     {"", JsonKind::Array},
      {"", JsonKind::Integer},    {"", JsonKind::Boolean},    {"", JsonKind::Null},
      {R"({"a": [1, {"b": "unterminated \u00)", JsonKind::Object},
      {R"([1, 2,)", JsonKind::Array},
      {R"({"k":)", JsonKind::Any},
      {R"({"k":1,)", JsonKind::Any},
      {R"("esc \)", JsonKind::String},
      {R"("hi \ud83d)", JsonKind::String},
      {"\"\xF0\x9F", JsonKind::String},
      {"-", JsonKind::Number},
      {"1.", JsonKind::Number},
      {"1e-", JsonKind::Number},
      {"fa", JsonKind::Boolean},
      {"[tr", JsonKind::Array},
  };
  for (const auto& [prefix, kind] : cases) {
    const std::string closed = close_with_policy(prefix, kind);
    if (!JsonValue::parse(closed).ok()) {
      arcjet_test::fail(__FILE__, __LINE__, "closing policy produced unparseable: " + closed);
    }
  }
}


// ---------------------------------------------------------------------------
// ToolCallGuard over token byte strings
// ---------------------------------------------------------------------------
namespace {

// Synthetic vocabulary: ids 0..255 are single bytes, then multi-byte tokens that straddle the tool
// form's tag boundaries (like real BPE merges do), then the control tokens.
constexpr uint32_t kTagOpen = 400, kTagClose = 401, kThinkOpen = 402, kThinkClose = 403,
                   kImEnd = 404, kHidden = 405, kShown = 406, kVocabSize = 407;
const std::vector<std::string>& merges() {
  static const std::vector<std::string> m = {
      "\n<function=", "get", "_weather", ">\n", "<parameter=", "location", "days", "unit",
      "\n</parameter>\n", "</function>\n", "Paris", " is", "=b", "ash", "</", "parameter", ">",
      "\n\n", "{\"", "\":", "\"}", "[\"", "\", \"", "\"]", "five", "12", " <tool_call> ",
      "</function>", "</tool_call>", "\xC3\xA9t\xC3\xA9", "command"};
  return m;
}

std::shared_ptr<const GuardVocab> synthetic_vocab() {
  std::vector<GuardVocab::Entry> e(kVocabSize);
  for (uint32_t b = 0; b < 256; ++b) e[b].bytes = std::string(1, static_cast<char>(b));
  for (size_t i = 0; i < merges().size(); ++i) e[256 + i].bytes = merges()[i];
  for (uint32_t id : {kTagOpen, kTagClose, kThinkOpen, kThinkClose, kImEnd}) e[id].control = true;
  e[kTagOpen].bytes = "<tool_call>";
  e[kTagClose].bytes = "</tool_call>";
  e[kThinkOpen].bytes = "<think>";
  e[kThinkClose].bytes = "</think>";
  e[kImEnd].bytes = "<|im_end|>";
  e[kHidden].control = true;  // a special token the detokenizer never shows
  e[kShown].control = true;   // an added token shown as its literal text, not a tag
  GuardVocab::Tags tags;
  tags.tool_open = kTagOpen;
  tags.tool_close = kTagClose;
  tags.think_open = kThinkOpen;
  tags.think_close = kThinkClose;
  return GuardVocab::from_entries(std::move(e), tags);
}

// Greedy longest-match tokenizer over the synthetic vocab. Markers: @O=<tool_call> @C=</tool_call>
// @T=<think> @t=</think> @E=<|im_end|>.
std::vector<uint32_t> tok(std::string_view text) {
  std::vector<uint32_t> out;
  size_t i = 0;
  while (i < text.size()) {
    if (text[i] == '@' && i + 1 < text.size()) {
      const char m = text[i + 1];
      const uint32_t id = m == 'O' ? kTagOpen : m == 'C' ? kTagClose : m == 'T' ? kThinkOpen
                        : m == 't' ? kThinkClose : m == 'E' ? kImEnd
                        : m == 'H' ? kHidden : m == 'R' ? kShown : 0u;
      if (id != 0u) {
        out.push_back(id);
        i += 2;
        continue;
      }
    }
    size_t best_len = 1;
    uint32_t best = static_cast<uint8_t>(text[i]);
    for (size_t k = 0; k < merges().size(); ++k) {
      const auto& mtok = merges()[k];
      if (mtok.size() > best_len && text.substr(i, mtok.size()) == mtok) {
        best_len = mtok.size();
        best = static_cast<uint32_t>(256 + k);
      }
    }
    out.push_back(best);
    i += best_len;
  }
  return out;
}

std::shared_ptr<const ToolGrammarSpec> weather_spec(ToolChoice choice = {}) {
  ToolDefinition w;
  w.name = "get_weather";
  w.parameters = JsonValue::parse(R"({"type":"object","properties":{
      "location":{"type":"string"},"days":{"type":"integer"},"unit":{"type":"string"},
      "tags":{"type":"array","items":{"type":"string"}},"verbose":{"type":"boolean"}},
      "required":["location"]})").value();
  ToolDefinition b;
  b.name = "bash";
  b.parameters = JsonValue::parse(
      R"({"type":"object","properties":{"command":{"type":"string"}},"required":["command"]})")
                     .value();
  ToolDefinition g;
  g.name = "get_time";  // shares the "get" prefix with get_weather
  g.parameters = JsonValue::parse(R"({"type":"object","properties":{}})").value();
  return std::make_shared<const ToolGrammarSpec>(ToolGrammarSpec::from_tools({w, b, g}, choice));
}

ToolCallGuard make_guard(std::shared_ptr<const ToolGrammarSpec> spec = weather_spec(),
                         bool starts_in_think = false) {
  return ToolCallGuard(synthetic_vocab(), std::move(spec), nullptr, starts_in_think,
                       /*split_thinking=*/true);
}

// Index of the first refused token (tokens.size() when every token is allowed and accepted).
size_t first_refused(ToolCallGuard& g, const std::vector<uint32_t>& tokens) {
  for (size_t i = 0; i < tokens.size(); ++i) {
    if (!g.allows(tokens[i])) return i;
    g.accept(tokens[i]);
  }
  return tokens.size();
}

size_t count_allowed(const ToolCallGuard& g) {
  size_t n = 0;
  for (uint32_t id = 0; id < kVocabSize; ++id) n += g.allows(id) ? 1u : 0u;
  return n;
}

std::string bytes_of(const std::vector<uint32_t>& toks) {
  static const auto v = synthetic_vocab();
  std::string s;
  for (uint32_t t : toks) {
    if (t == kTagOpen) s += "<tool_call>";
    else if (t == kTagClose) s += "</tool_call>";
    else s += std::string(v->bytes(t));
  }
  return s;
}

}  // namespace

ARCJET_TEST(guard_is_dormant_outside_tool_calls_and_prose_quoting_the_tag_stays_text) {
  auto g = make_guard();
  const auto prose = tok("Use <tool_call> blocks like <function=x> freely. </tool_call> text@E");
  ASSERT_EQ(first_refused(g, prose), prose.size());
  ASSERT_TRUE(!g.active());
  // Only the token id activates the grammar.
  g = make_guard();
  ASSERT_EQ(first_refused(g, tok(" <tool_call> ")), size_t{1});
  ASSERT_TRUE(!g.active());
  ASSERT_TRUE(g.allows(kTagOpen));
  g.accept(kTagOpen);
  ASSERT_TRUE(g.active());
}

ARCJET_TEST(guard_allows_every_token_of_valid_calls) {
  const std::vector<std::string> valid = {
      "@O\n<function=get_weather>\n<parameter=location>\nParis\n</parameter>\n</function>\n@C",
      // typed values, any parameter order, extra whitespace, raw text with '<', newlines, UTF-8
      "@O\n<function=get_weather>\n<parameter=days>\n12\n</parameter>\n"
      "<parameter=verbose>\ntrue\n</parameter>\n<parameter=tags>\n[\"a\", \"b\"]\n</parameter>\n"
      "<parameter=location>\nif a < b </p> \xC3\xA9t\xC3\xA9\n\nline3\n</parameter>\n</function>\n@C",
      "@O  \n<function= get_weather >\r\n<parameter=location>Paris</parameter></function>@C",
      "@O\n<function=get_time>\n</function>\n@C",
      // BPE token "=b" straddles the tag and the name
      "@O\n<function=bash>\n<parameter=command>\nls -la\n</parameter>\n</function>\n@C",
      // two calls, prose between
      "Sure.@O\n<function=get_time>\n</function>\n@C\n\n@O\n<function=bash>\n<parameter=command>\n"
      "echo \"</function>\"\n</parameter>\n</function>\n@C done@E",
  };
  for (const auto& text : valid) {
    auto g = make_guard();
    const auto toks = tok(text);
    if (first_refused(g, toks) != toks.size()) {
      arcjet_test::fail(__FILE__, __LINE__, "valid call refused: " + text);
    }
    ASSERT_TRUE(!g.active());
  }
}

ARCJET_TEST(guard_refuses_malformed_calls_at_the_offending_token) {
  struct Case {
    std::string prefix;  // accepted fully
    std::string bad;     // first token of this is refused
  };
  const std::vector<Case> cases = {
      {"@O\n<function=", "get_wether"},                 // unknown function (refused at 'w'... see below)
      {"@O\n<function=get_weather>\n<parameter=", "colour"},   // unknown parameter
      {"@O\n<function=get_weather>\n<parameter=days>\n", "five"},  // integer param
      {"@O\n<function=get_weather>\n<parameter=location>\nPar", "@E"},  // stop mid-string
      {"@O\n<function=get_weather>\n<parameter=location>\nParis", "@C"},  // close before </parameter>
      {"@O\n<function=get_weather>\n<parameter=days>\n12\n</parameter>\n", "</function>"},  // required
      {"@O\n<function=get_weather>\n<parameter=location>\nP\n</parameter>\n<parameter=", "location"},
      {"@O\n<function=get_time>\n</function>\n", "x"},    // text after </function>
      {"@O\n", "{\""},                                   // JSON body form is not the Qwen4 form
      {"@O\n<function=get_time>\n</function>\n", "@E"},  // must close with </tool_call>
  };
  for (const auto& c : cases) {
    auto g = make_guard();
    const auto pre = tok(c.prefix);
    if (first_refused(g, pre) != pre.size()) {
      arcjet_test::fail(__FILE__, __LINE__, "prefix refused: " + c.prefix);
    }
    const auto bad = tok(c.bad);
    // The offending token sequence is refused somewhere inside, never fully accepted.
    if (first_refused(g, bad) == bad.size()) {
      arcjet_test::fail(__FILE__, __LINE__, "malformed continuation accepted: " + c.prefix + c.bad);
    }
  }
  // Precise positions on the byte level.
  auto g = make_guard();
  // tokens: <tool_call> "\n<function=" "get" "_" "w" "x": "get_w" still prefixes get_weather.
  ASSERT_EQ(first_refused(g, tok("@O\n<function=get_wx")), size_t{5});
}

ARCJET_TEST(guard_mask_is_never_empty_and_fallback_closes_the_structure) {
  const std::vector<std::string> prefixes = {
      "@O", "@O\n<func", "@O\n<function=get", "@O\n<function=get_weather>\n<parameter=d",
      "@O\n<function=get_weather>\n<parameter=days>\n1",
      "@O\n<function=get_weather>\n<parameter=tags>\n[\"a\", {\"k\": [tr",
      "@O\n<function=get_weather>\n<parameter=location>\nPar\xC3",
      "@O\n<function=get_weather>\n<parameter=location>\nParis\n</param",
      "@O\n<function=get_weather>\n<parameter=days>\n12\n</parameter>\n",
      "@O\n<function=bash>\n<parameter=command>\nrm \"x",
  };
  for (const auto& p : prefixes) {
    auto g = make_guard();
    const auto pre = tok(p);
    ASSERT_EQ(first_refused(g, pre), pre.size());
    // Drive only with fallback tokens: every visited state has a non-empty mask containing the
    // fallback, and the walk ends with </tool_call> and a parseable call.
    std::vector<uint32_t> all = pre;
    for (int step = 0; step < 512 && g.active(); ++step) {
      ASSERT_TRUE(count_allowed(g) > 0u);
      const uint32_t f = g.fallback_token();
      ASSERT_TRUE(g.allows(f));
      g.accept(f);
      all.push_back(f);
    }
    ASSERT_TRUE(!g.active());
    ASSERT_EQ(all.back(), kTagClose);
    auto spec = weather_spec();
    ToolCallStreamParser parser(false, true, true, "call_",
                                arcjet::server::build_tool_param_types({}));
    auto ev = parser.push(bytes_of(all));
    auto ev2 = parser.flush();
    const size_t n = ev.tool_calls.size() + ev2.tool_calls.size();
    if (n != 1u) arcjet_test::fail(__FILE__, __LINE__, "fallback walk not parseable: " + bytes_of(all));
  }
}

ARCJET_TEST(guard_allowed_prefix_does_not_mutate_state) {
  auto g = make_guard();
  g.accept(kTagOpen);
  const auto good = tok("\n<function=get_weather>\n<parameter=colour");
  const uint32_t n = g.allowed_prefix(good.data(), static_cast<uint32_t>(good.size()));
  ASSERT_EQ(n, static_cast<uint32_t>(tok("\n<function=get_weather>\n<parameter=").size()));
  ASSERT_TRUE(g.allows(tok("\n<function=")[0]));  // state still right after <tool_call>
}

ARCJET_TEST(guard_tool_choice_specific_restricts_the_function) {
  ToolChoice choice;
  choice.mode = ToolChoiceMode::Specific;
  choice.specific_name = "bash";
  auto g = make_guard(weather_spec(choice));
  ASSERT_EQ(first_refused(g, tok("@O\n<function=")), size_t{2});
  ASSERT_TRUE(!g.allows(tok("get")[0]));
  ASSERT_TRUE(g.allows(tok("=b")[0]) == false);  // '=' already consumed
  ASSERT_TRUE(g.allows('b'));
}

ARCJET_TEST(guard_stays_dormant_for_a_tag_token_quoted_inside_markdown_code) {
  // Deploy #4.2 (2026-12-11): the stream parser keeps a tag quoted inside code as text; the guard
  // must agree, or it would force `<function=DECLARED>` onto a quotation.
  auto g = make_guard();
  const auto pre = tok("the literal text `");
  ASSERT_EQ(first_refused(g, pre), pre.size());
  g.accept(kTagOpen);
  ASSERT_TRUE(!g.active());
  const auto rest = tok("` opens one. ```\nx @O y @C\n```\n");
  ASSERT_EQ(first_refused(g, rest), rest.size());
  ASSERT_TRUE(!g.active());
  // Outside code the tag token opens a call as before.
  g.accept(kTagOpen);
  ASSERT_TRUE(g.active());
  // A quoted `<think>` token does not start thinking (the parser keeps it as text): a real call
  // after the span closes is still constrained.
  g = make_guard();
  const auto think_q = tok("put it in `@T` blocks. ");
  ASSERT_EQ(first_refused(g, think_q), think_q.size());
  g.accept(kTagOpen);
  ASSERT_TRUE(g.active());
  // A stray backtick on an earlier line does not disarm the guard.
  g = make_guard();
  const auto stray = tok("a `b\nc ");
  ASSERT_EQ(first_refused(g, stray), stray.size());
  g.accept(kTagOpen);
  ASSERT_TRUE(g.active());
}

ARCJET_TEST(guard_stays_dormant_inside_thinking) {
  auto g = make_guard(weather_spec(), /*starts_in_think=*/true);
  ASSERT_EQ(first_refused(g, tok("plan @O not a call @C")), tok("plan @O not a call @C").size());
  ASSERT_TRUE(!g.active());
  ASSERT_EQ(first_refused(g, tok("@t@O")), size_t{2});
  ASSERT_TRUE(g.active());
}

ARCJET_TEST(guard_proposes_grammar_forced_drafts) {
  const auto tk = BpeTokenizer::create_qwen4_byte_fallback();
  auto vocab = GuardVocab::from_tokenizer(tk);
  ToolDefinition w;
  w.name = "get_weather";
  w.parameters = JsonValue::parse(
      R"({"type":"object","properties":{"location":{"type":"string"}},"required":["location"]})")
                     .value();
  auto spec = std::make_shared<const ToolGrammarSpec>(ToolGrammarSpec::from_tools({w}));
  ToolCallGuard g(vocab, spec, &tk, false, true);
  uint32_t buf[64];
  ASSERT_EQ(g.propose_drafts(buf, 64), 0u);  // dormant: nothing forced
  const uint32_t open = *tk.token_to_id("<tool_call>");
  const uint32_t close = *tk.token_to_id("</tool_call>");
  g.accept(open);
  uint32_t n = g.propose_drafts(buf, 64);
  ASSERT_EQ(tk.decode(std::vector<uint32_t>(buf, buf + n), false),
            std::string("\n<function=get_weather>\n<parameter=location>\n"));
  ASSERT_EQ(g.allowed_prefix(buf, n), n);
  ASSERT_EQ(g.propose_drafts(buf, 3), 3u);
  for (uint32_t t : tk.encode("\n<function=get_weather>\n<parameter=location>\nParis\n</", false)) {
    g.accept(t);
  }
  n = g.propose_drafts(buf, 64);
  ASSERT_TRUE(n >= 2u);
  ASSERT_EQ(buf[n - 1], close);
  ASSERT_EQ(tk.decode(std::vector<uint32_t>(buf, buf + n - 1), false),
            std::string("parameter>\n</function>\n"));
  ASSERT_EQ(g.allowed_prefix(buf, n), n);
}

ARCJET_TEST(guard_records_refusals_for_diagnostics_without_changing_decisions) {
  auto g = make_guard();
  ASSERT_EQ(g.refusals(), uint64_t{0});
  ASSERT_TRUE(g.refusal_report().empty());
  const auto call = tok("@O\n<function=get_weather>\n<parameter=location>\nParis\n</parameter>\n</function>");
  ASSERT_EQ(first_refused(g, call), call.size());
  // After </function> only the separator newline and the close tag are admitted: im_end is refused.
  ASSERT_TRUE(!g.allows(kImEnd));
  const size_t allowed_before = count_allowed(g);
  g.note_refused(kImEnd);
  ASSERT_EQ(g.refusals(), uint64_t{1});
  ASSERT_EQ(count_allowed(g), allowed_before);  // pure diagnostics: the mask is unchanged
  const std::string report = g.refusal_report();
  ASSERT_TRUE(report.find("token=404") != std::string::npos);
  ASSERT_TRUE(report.find("control=1") != std::string::npos);
  ASSERT_TRUE(report.find("phase=End") != std::string::npos);
  // The structural tags stay readable even though control tokens carry no grammar bytes.
  g.note_refused(kThinkClose);
  ASSERT_TRUE(g.refusal_report().find("bytes=\"</think>\"") != std::string::npos);
  ASSERT_TRUE(report.find("accepted_before=" + std::to_string(call.size())) != std::string::npos);
  // A byte token is reported with escapes and its own control flag.
  g.note_refused(static_cast<uint32_t>('\n'));
  ASSERT_TRUE(g.refusal_report().find("bytes=\"\\x0a\"") != std::string::npos);
  // Only the first few refusals are stored, all of them are counted.
  for (int i = 0; i < 10; ++i) g.note_refused(kImEnd);
  ASSERT_EQ(g.refusals(), uint64_t{13});
  size_t lines = 0;
  for (char c : g.refusal_report()) lines += (c == '\n') ? 1u : 0u;
  ASSERT_EQ(lines, size_t{4});
}

ARCJET_TEST(guard_end_phase_forces_the_close_tag_and_cannot_stall) {
  // Ticket 19 regression (NAS 2026-12-10, W4_XE): in Phase::End the mask still admitted every
  // whitespace token and the redraw is a plain greedy max over allowed tokens, so a whitespace
  // token could outscore </tool_call> forever. The guard could not be exited (it refuses every
  // control token except the close tag) and the request ran to max_new_tokens: 215 steps /
  // 256 tokens instead of ~20 / ~61, 41.7% slower end to end.
  // 1. After `</function>\n` the only allowed token is the close tag.
  auto g = make_guard();
  const auto pre = tok("@O\n<function=get_time>\n</function>\n");
  ASSERT_EQ(first_refused(g, pre), pre.size());
  ASSERT_TRUE(g.active());
  ASSERT_EQ(count_allowed(g), size_t{1});
  ASSERT_TRUE(g.allows(kTagClose));
  const uint32_t ws[] = {'\n', ' ', '\t', '\r'};
  for (uint32_t b : ws) ASSERT_TRUE(!g.allows(b));
  ASSERT_TRUE(!g.allows(tok("\n\n")[0]));  // multi-byte whitespace token
  ASSERT_TRUE(!g.allows(kImEnd));
  // fallback_token() behaviour is unchanged: it still closes the call, and it is allowed.
  ASSERT_EQ(g.fallback_token(), kTagClose);
  ASSERT_TRUE(g.allows(g.fallback_token()));

  // 2. Without the template's separator newline the mask admits exactly that one newline and the
  //    close tag — never an unbounded whitespace run.
  auto g2 = make_guard();
  const auto pre2 = tok("@O\n<function=get_time>\n</function>");
  ASSERT_EQ(first_refused(g2, pre2), pre2.size());
  ASSERT_TRUE(g2.active());
  ASSERT_EQ(count_allowed(g2), size_t{2});
  ASSERT_TRUE(g2.allows(kTagClose));
  ASSERT_TRUE(g2.allows(static_cast<uint32_t>('\n')));
  ASSERT_TRUE(!g2.allows(static_cast<uint32_t>(' ')));
  ASSERT_TRUE(!g2.allows(tok("\n\n")[0]));

  // 3. A redraw that always prefers whitespace when it is allowed still terminates.
  for (int i = 0; i < 8 && g2.active(); ++i) {
    const uint32_t t =
        g2.allows(static_cast<uint32_t>('\n')) ? static_cast<uint32_t>('\n') : kTagClose;
    ASSERT_TRUE(g2.allows(t));
    g2.accept(t);
  }
  ASSERT_TRUE(!g2.active());
}

ARCJET_TEST(guard_handles_structural_tags_by_id_even_when_the_vocab_lists_them_as_text) {
  // Production regression (deploy #4, 2026-12-11): the deployed tokenizer.json lists
  // `<tool_call>` / `</tool_call>` only in `model.vocab`, so GuardVocab saw 248059 as an ordinary
  // token with bytes "</tool_call>" and Phase::End refused it on every call (NAS log:
  // `[arcjet-grammar-refusal] token=248059 control=0 bytes="</tool_call>" phase=End
  // last_byte=0x0a`). The close tag is the only exit from End, so the mask was empty, the
  // fallback was accepted as a violation and the guard went Broken for the rest of the request.
  std::vector<GuardVocab::Entry> e(kVocabSize);
  for (uint32_t b = 0; b < 256; ++b) e[b].bytes = std::string(1, static_cast<char>(b));
  for (size_t i = 0; i < merges().size(); ++i) e[256 + i].bytes = merges()[i];
  e[kTagOpen].bytes = "<tool_call>";    // NOT control: prod-shaped
  e[kTagClose].bytes = "</tool_call>";  // NOT control: prod-shaped
  e[kThinkOpen].bytes = "<think>";
  e[kThinkOpen].control = true;
  e[kThinkClose].bytes = "</think>";
  e[kThinkClose].control = true;
  e[kImEnd].bytes = "<|im_end|>";
  e[kImEnd].control = true;
  GuardVocab::Tags tags;
  tags.tool_open = kTagOpen;
  tags.tool_close = kTagClose;
  tags.think_open = kThinkOpen;
  tags.think_close = kThinkClose;
  const auto vocab = GuardVocab::from_entries(std::move(e), tags);
  ASSERT_TRUE(vocab->control(kTagOpen));
  ASSERT_TRUE(vocab->control(kTagClose));

  const std::vector<std::string> valid = {
      // zero-arg call (list_agents-like: `properties: {}`)
      "@O\n<function=get_time>\n</function>\n@C",
      // call after prose
      "The subagent finished \xE2\x80\x94 collecting its findings.@O\n<function=get_time>\n"
      "</function>\n@C",
      // two calls in a row
      "@O\n<function=get_time>\n</function>\n@C\n@O\n<function=bash>\n<parameter=command>\n"
      "ls\n</parameter>\n</function>\n@C",
      // close tag straight after `</function>` (no separator newline)
      "@O\n<function=get_time>\n</function>@C@E",
  };
  for (const auto& text : valid) {
    ToolCallGuard g(vocab, weather_spec(), nullptr, false, /*split_thinking=*/true);
    const auto toks = tok(text);
    if (const size_t at = first_refused(g, toks); at != toks.size()) {
      g.note_refused(toks[at]);
      arcjet_test::fail(__FILE__, __LINE__, "valid call refused: " + text + "\n" +
                                                g.refusal_report());
    }
    ASSERT_TRUE(!g.active());
    ASSERT_EQ(g.violations(), uint64_t{0});
    ASSERT_EQ(g.refusals(), uint64_t{0});
  }
  // After `</function>\n` the close tag is the single allowed token, and the second call of a
  // request is constrained again (the guard did not fall into Broken).
  ToolCallGuard g(vocab, weather_spec(), nullptr, false, true);
  const auto pre = tok("@O\n<function=get_time>\n</function>\n");
  ASSERT_EQ(first_refused(g, pre), pre.size());
  ASSERT_TRUE(g.allows(kTagClose));
  ASSERT_EQ(g.fallback_token(), kTagClose);
  g.accept(kTagClose);
  ASSERT_TRUE(!g.active());
  g.accept(kTagOpen);
  ASSERT_TRUE(g.active());
  const auto bad = tok("\n<function=nope>");
  ASSERT_TRUE(first_refused(g, bad) < bad.size());  // unknown name refused: still constrained
  // The close tag is refused inside a raw value (it is a tag, not value text).
  ToolCallGuard g3(vocab, weather_spec(), nullptr, false, true);
  const auto in_value = tok("@O\n<function=bash>\n<parameter=command>\nls ");
  ASSERT_EQ(first_refused(g3, in_value), in_value.size());
  ASSERT_TRUE(!g3.allows(kTagClose));
  // Prose spelling the tag with ordinary tokens never activates the guard.
  ToolCallGuard g4(vocab, weather_spec(), nullptr, false, true);
  const auto prose = tok("Use <tool_call> like <function=x> freely. </tool_call> ok");
  ASSERT_EQ(first_refused(g4, prose), prose.size());
  ASSERT_TRUE(!g4.active());
}

ARCJET_TEST(guard_reports_a_forced_continuation_only_when_the_mask_is_a_single_token) {
  // Ticket 19 (NAS 2026-12-10): pick_deterministic_drafts let ANY grammar-forced draft of two or
  // more tokens pre-empt prompt lookup and the neural MTP draft, replacing a drafter with 61.2%
  // accuracy by a byte-level canonical guess (accept 61.2% -> 8.9%, k_hist=[0,201,8,6]). A forced
  // draft is only safe to prefer when the mask admits exactly one continuation token, i.e. when
  // the draft is a point mass the verify cannot refuse.
  auto g = make_guard();
  ASSERT_TRUE(!g.drafts_are_forced());  // dormant: nothing is forced
  g.accept(kTagOpen);
  ASSERT_TRUE(!g.drafts_are_forced());  // BodyLead: newline or '<' — a canonical guess
  const auto body = tok("\n<function=get_time>\n");
  ASSERT_EQ(first_refused(g, body), body.size());
  ASSERT_TRUE(!g.drafts_are_forced());  // AfterFnTag: still a guess
  const auto fn = tok("</function>");
  ASSERT_EQ(first_refused(g, fn), fn.size());
  ASSERT_TRUE(g.active());
  ASSERT_TRUE(!g.drafts_are_forced());  // End without the separator newline: close OR newline
  ASSERT_EQ(count_allowed(g), size_t{2});
  g.accept(static_cast<uint32_t>('\n'));
  ASSERT_TRUE(g.drafts_are_forced());   // End: the close tag is the only allowed token
  ASSERT_EQ(count_allowed(g), size_t{1});
  ASSERT_TRUE(g.allows(kTagClose));
}

ARCJET_TEST(t50_forced_span_tokens_and_json_schema_constraint) {
  using arcjet::server::JsonSchemaConstraint;
  // 1. Deterministic XML literal & unique trie spans return forced_span_tokens and drafts_are_forced=true
  auto g = make_guard();
  const auto open_lt = tok("@O\n<");
  ASSERT_EQ(first_refused(g, open_lt), open_lt.size());
  ASSERT_TRUE(g.drafts_are_forced());  // Lit kLitFnOpen: "function=" is 100% forced!
  {
    const auto span = g.forced_span_tokens(32);
    ASSERT_TRUE(span.size() >= size_t{2});
    std::string decoded;
    for (uint32_t tid : span) {
      ASSERT_TRUE(g.allows(tid));
      g.accept(tid);
      if (tid < 128u) decoded.push_back(static_cast<char>(tid));
    }
    ASSERT_TRUE(decoded.find("function=") != std::string::npos);
  }

  // Unique function name trie prefix ("get_w" -> "eather" in weather_spec {bash, get_time, get_weather}):
  // forced_span_tokens() returns exact forced "eather", while propose_drafts() also proposes '>' (guess),
  // so drafts_are_forced() must return false because propose_drafts() is not 100% forced.
  const auto gw = tok("get_w");
  ASSERT_EQ(first_refused(g, gw), gw.size());
  ASSERT_TRUE(!g.drafts_are_forced());
  {
    const auto span = g.forced_span_tokens(32);
    ASSERT_TRUE(!span.empty());
    for (uint32_t tid : span) {
      ASSERT_TRUE(g.allows(tid));
      g.accept(tid);
    }
  }

  // </function>\n -> forced single close token via forced_span_tokens
  auto g_end = make_guard();
  const auto end_nl = tok("@O\n<function=get_time>\n</function>\n");
  ASSERT_EQ(first_refused(g_end, end_nl), end_nl.size());
  ASSERT_TRUE(g_end.drafts_are_forced());
  const auto close_span = g_end.forced_span_tokens(8);
  ASSERT_EQ(close_span.size(), size_t{1});
  ASSERT_EQ(close_span[0], kTagClose);

  // 2. JsonSchemaConstraint validates JSON objects and enforces required schema properties/types.
  BpeTokenizer schema_tok = BpeTokenizer::create_qwen4_byte_fallback();
  auto schema_vocab = GuardVocab::from_tokenizer(schema_tok);
  const uint32_t kImEnd = arcjet::Qwen4Config::im_end_token_id;

  auto schema = JsonValue::parse(
      R"({"type":"object","properties":{"ok":{"type":"boolean"},"n":{"type":"integer"}},"required":["ok","n"]})")
      .value();
  JsonSchemaConstraint jc(schema_vocab, schema, kImEnd);
  ASSERT_TRUE(jc.active());
  // Valid JSON object accepted and allowed to finish cleanly
  const std::string good = R"({"ok":true,"n":42})";
  for (unsigned char c : good) {
    ASSERT_TRUE(jc.allows(static_cast<uint32_t>(c)));
    jc.accept(static_cast<uint32_t>(c));
  }
  ASSERT_TRUE(jc.allows(kImEnd));
  // Missing required field `n` refuses stop token
  JsonSchemaConstraint jc2(schema_vocab, schema, kImEnd);
  const std::string missing_req = R"({"ok":true})";
  for (unsigned char c : missing_req) jc2.accept(static_cast<uint32_t>(c));
  ASSERT_TRUE(!jc2.allows(kImEnd));
  // Syntax corruption refused at first invalid byte
  JsonSchemaConstraint jc3(schema_vocab, schema, kImEnd);
  jc3.accept('{');
  ASSERT_TRUE(!jc3.allows(static_cast<uint32_t>(',')));
}

ARCJET_TEST(v19_t01_416_force_close_think_bans_second_think_reopen_with_zero_normal_overhead) {
  using arcjet::server::ForceCloseThinkConstraint;

  // 1. Normal turn (closes naturally before budget, tool_choice=auto): active() stays false 100% of the time.
  {
    auto inner = make_guard(weather_spec(), /*starts_in_think=*/true);
    ForceCloseThinkConstraint fc(&inner, kThinkOpen, kThinkClose, static_cast<uint32_t>('\n'),
                                 /*starts_in_think=*/true, /*split_thinking=*/true,
                                 /*force_close_budget=*/10u);
    ASSERT_TRUE(!fc.active());
    for (int i = 0; i < 3; ++i) {
      ASSERT_TRUE(fc.allows(static_cast<uint32_t>('a')));
      fc.accept(static_cast<uint32_t>('a'));
      ASSERT_TRUE(!fc.active());
    }
    ASSERT_TRUE(fc.allows(kThinkClose));
    fc.accept(kThinkClose);
    ASSERT_TRUE(!fc.active());
    for (uint32_t t : tok("Normal visible answer@E")) {
      ASSERT_TRUE(!fc.active());
      ASSERT_TRUE(fc.allows(t));
      fc.accept(t);
    }
    ASSERT_TRUE(!fc.active());
  }

  // 1b. Normal turn closed via text-spelled "</think>" (`notify_closed_by_text()`): active() stays false.
  {
    ForceCloseThinkConstraint fc(nullptr, kThinkOpen, kThinkClose, static_cast<uint32_t>('\n'),
                                 /*starts_in_think=*/true, /*split_thinking=*/true,
                                 /*force_close_budget=*/10u);
    fc.accept(static_cast<uint32_t>('x'));
    ASSERT_TRUE(!fc.active());
    fc.notify_closed_by_text();
    ASSERT_TRUE(!fc.active());
  }

  // 2. Forced-close turn (#416): budget=6 (close_len=2 -> think_limit=4). Once forced close triggers,
  //    kThinkOpen is permanently banned in allows() and allowed_prefix(), and active() stays true so
  //    GPU speculative verify paths consult allows().
  {
    const auto vocab = synthetic_vocab();
    auto inner = make_guard(weather_spec(), /*starts_in_think=*/true);
    ForceCloseThinkConstraint fc(&inner, kThinkOpen, kThinkClose, static_cast<uint32_t>('\n'),
                                 /*starts_in_think=*/true, /*split_thinking=*/true,
                                 /*force_close_budget=*/6u, vocab.get());
    for (int i = 0; i < 3; ++i) {
      ASSERT_TRUE(!fc.active());
      fc.accept(static_cast<uint32_t>('r'));
    }
    // 4th thinking token triggers ForceCloseTag.
    fc.accept(static_cast<uint32_t>('r'));
    ASSERT_TRUE(fc.active());
    ASSERT_TRUE(fc.drafts_are_forced());

    // Lookahead across ForceCloseTag -> ForceNewline -> Done must stop right before a 2nd <think>.
    const uint32_t lookahead[] = {kThinkClose, static_cast<uint32_t>('\n'),
                                  static_cast<uint32_t>('A'), kThinkOpen,
                                  static_cast<uint32_t>('B')};
    ASSERT_EQ(fc.allowed_prefix(lookahead, 5u), 3u);

    // Accept forced </think> and \n.
    ASSERT_TRUE(fc.allows(kThinkClose));
    fc.accept(kThinkClose);
    ASSERT_TRUE(fc.allows(static_cast<uint32_t>('\n')));
    fc.accept(static_cast<uint32_t>('\n'));

    // Now in Phase::Done after forced close:
    // - active() MUST be true so speculative decode enforces the ban;
    // - drafts_are_forced() MUST be false and propose_drafts() == 0 so normal drafting runs;
    // - kThinkOpen MUST be refused!
    ASSERT_TRUE(fc.active());
    ASSERT_TRUE(!fc.drafts_are_forced());
    uint32_t drafts[4] = {};
    ASSERT_EQ(fc.propose_drafts(drafts, 4u), 0u);
    ASSERT_TRUE(!fc.allows(kThinkOpen));
    ASSERT_TRUE(fc.allows(static_cast<uint32_t>('A')));
    ASSERT_TRUE(fc.allows(kTagOpen));
    ASSERT_TRUE(fc.allows(kImEnd));

    const uint32_t post_prefix[] = {static_cast<uint32_t>('o'), static_cast<uint32_t>('k'),
                                    kThinkOpen, static_cast<uint32_t>('!')};
    ASSERT_EQ(fc.allowed_prefix(post_prefix, 4u), 2u);

    // fallback_token() must be allowed and must not emit a stray <think> or </think>.
    const uint32_t fb = fc.fallback_token();
    ASSERT_TRUE(fc.allows(fb));
    ASSERT_TRUE(fb != kThinkOpen);
    ASSERT_TRUE(fb != kThinkClose);

    // Refusing kThinkOpen must not pollute inner ToolCallGuard refusal diagnostics.
    fc.note_refused(kThinkOpen);
    ASSERT_EQ(inner.refusals(), uint64_t{0});

    // Inner ToolCallGuard still constrains tool calls, and kThinkOpen remains banned afterwards!
    const auto call = tok("@O\n<function=get_time>\n</function>\n@C");
    for (uint32_t t : call) {
      ASSERT_TRUE(fc.allows(t));
      fc.accept(t);
    }
    ASSERT_TRUE(fc.active());
    ASSERT_TRUE(!fc.allows(kThinkOpen));

    // Live #416 edge case: BPE text-spelled "<" + "think" + ">" after forced close MUST also be
    // refused (both in allowed_prefix() and allows()), while benign "<" uses ("a < b", "<thinking>") work!
    const auto benign_lt = tok("if a < b and <thinking>ok</thinking> ");
    for (uint32_t t : benign_lt) {
      ASSERT_TRUE(fc.allows(t));
      fc.accept(t);
    }
    const auto bpe_reopen = tok("Answer <think>second thought");
    ASSERT_EQ(fc.allowed_prefix(bpe_reopen.data(), static_cast<uint32_t>(bpe_reopen.size())),
              static_cast<uint32_t>(tok("Answer <think").size()));
    for (uint32_t t : tok("Answer <think")) {
      ASSERT_TRUE(fc.allows(t));
      fc.accept(t);
    }
    // The closing '>' that would complete BPE-spelled "<think>" MUST be refused!
    ASSERT_TRUE(!fc.allows(static_cast<uint32_t>('>')));
    fc.note_refused(static_cast<uint32_t>('>'));
    ASSERT_EQ(inner.refusals(), uint64_t{0});
    const uint32_t fb2 = fc.fallback_token();
    ASSERT_TRUE(fc.allows(fb2));
    fc.accept(fb2);
  }
}

ARCJET_TEST(v19_t01_280_guard_catches_bare_invoke_and_enforces_schema_and_close) {
  // 1. Exact #280 parallel call sequence: normal @O...@C call followed by bare <invoke name="...">...</function>\n@C
  {
    auto g = make_guard();
    ASSERT_TRUE(!g.active());
    const auto c1 = tok("@O\n<function=get_time>\n</function>\n@C");
    ASSERT_EQ(first_refused(g, c1), c1.size());
    ASSERT_TRUE(!g.active());

    const auto inv_head = tok("\n<invoke ");
    ASSERT_EQ(first_refused(g, inv_head), inv_head.size());
    ASSERT_TRUE(g.active());  // armed immediately on unquoted "<invoke "!

    const auto inv_rest = tok(
        "name=\"get_weather\">\n<parameter=location>\nParis\n</parameter>\n"
        "<parameter=days>\n12\n</parameter>\n</function>\n@C");
    ASSERT_EQ(first_refused(g, inv_rest), inv_rest.size());
    ASSERT_TRUE(!g.active());
    ASSERT_EQ(g.violations(), uint64_t{0});
  }

  // 2. Claude-style <parameter name="..."> and </invoke> closing tag are also accepted and force @C
  {
    auto g = make_guard();
    const auto claude_inv = tok(
        "\n<invoke name=\"get_weather\">\n<parameter name=\"location\">\nParis\n</parameter>\n"
        "<parameter name=\"days\">\n12\n</parameter>\n</invoke>\n@C");
    ASSERT_EQ(first_refused(g, claude_inv), claude_inv.size());
    ASSERT_TRUE(!g.active());
  }

  // 3. Schema violations and premature EOS (#297/#303/#316) inside bare <invoke> are refused!
  struct BadCase {
    std::string prefix;
    std::string bad;
  };
  const std::vector<BadCase> bad_cases = {
      {"\n<invoke name=\"", "undeclared_fn"},
      {"\n<invoke name=\"get_weather\">\n<parameter=", "colour"},
      {"\n<invoke name=\"get_weather\">\n<parameter name=\"", "colour"},
      {"\n<invoke name=\"get_weather\">\n<parameter=days>\n", "five"},
      {"\n<invoke name=\"get_weather\">\n<parameter=days>\n12\n</parameter>\n", "</function>"},
      {"\n<invoke name=\"get_time\">\n</function>\n", "@E"},  // #297: EOS refused; must close @C!
  };
  for (const auto& c : bad_cases) {
    auto g = make_guard();
    const auto pre = tok(c.prefix);
    ASSERT_EQ(first_refused(g, pre), pre.size());
    ASSERT_TRUE(g.active());
    const auto bad = tok(c.bad);
    ASSERT_TRUE(first_refused(g, bad) < bad.size());
  }

  // 4. <invoke inside <think> or Markdown code quotes stays dormant text.
  {
    auto g_think = make_guard(weather_spec(), /*starts_in_think=*/true);
    const auto in_th = tok("thinking about <invoke name=\"nope\"> here");
    ASSERT_EQ(first_refused(g_think, in_th), in_th.size());
    ASSERT_TRUE(!g_think.active());

    auto g_quote = make_guard();
    const auto quoted = tok("Inline `<invoke name=\"nope\">` and ```xml\n<invoke name=\"nope\">\n```\n");
    ASSERT_EQ(first_refused(g_quote, quoted), quoted.size());
    ASSERT_TRUE(!g_quote.active());

    // Multi-token unquoted word `<invoker>` or `<invoke>` without attribute whitespace stays dormant prose
    // (100% isomorphic with ToolCallStreamParser::find_bare_invoke).
    auto g_word = make_guard();
    const auto word_toks = tok("The <invoker> actor and <invoke> tag are plain prose.@E");
    ASSERT_EQ(first_refused(g_word, word_toks), word_toks.size());
    ASSERT_TRUE(!g_word.active());

    // GPU speculative dormancy invariant (#280 review):
    // 1) Whenever !g.active(), EVERY token in [0, kVocabSize) MUST be allowed (count_allowed == kVocabSize)
    //    so GPU paths that skip allows() when !active() NEVER trigger a violation / Phase::Broken!
    // 2) Non-`name="` prose after `<invoke ` (e.g. `<invoke is...`, `<invoke id="1">...`) MUST reset
    //    cleanly to Phase::Text without refusal or Phase::Broken, leaving later calls constrained!
    auto g_dormant = make_guard();
    const auto prose_invoke =
        tok("Prose <invoke is a tag and <invoke id=\"1\"> stays text, not Broken.@E");
    for (uint32_t t : prose_invoke) {
      if (!g_dormant.active()) {
        ASSERT_EQ(count_allowed(g_dormant), size_t{kVocabSize});
      } else {
        ASSERT_TRUE(g_dormant.allows(t));
      }
      g_dormant.accept(t);
      ASSERT_EQ(g_dormant.violations(), uint64_t{0});
    }
    ASSERT_TRUE(!g_dormant.active());
    // Verify g_dormant did NOT fall into Phase::Broken: an invalid call is still refused!
    const auto check_still_guarded = tok("@O\n<function=nope>");
    ASSERT_TRUE(first_refused(g_dormant, check_still_guarded) < check_still_guarded.size());
  }

  // 5. Fallback walk from any <invoke prefix never hits an empty mask and closes cleanly with @C.
  const std::vector<std::string> inv_prefixes = {
      "<invoke ",
      "<invoke name=\"",
      "<invoke name=\"get",
      "<invoke name=\"get_weather\">\n<parameter=",
      "<invoke name=\"get_weather\">\n<parameter name=\"l",
      "<invoke name=\"get_weather\">\n<parameter=location>\nParis\n</parameter>\n</",
  };
  for (const auto& p : inv_prefixes) {
    auto g = make_guard();
    const auto pre = tok(p);
    ASSERT_EQ(first_refused(g, pre), pre.size());
    ASSERT_TRUE(g.active());
    for (int step = 0; step < 512 && g.active(); ++step) {
      ASSERT_TRUE(count_allowed(g) > 0u);
      const uint32_t f = g.fallback_token();
      ASSERT_TRUE(g.allows(f));
      g.accept(f);
    }
    ASSERT_TRUE(!g.active());
  }
}

ARCJET_TEST(v19_t01_448_tool_choice_required_and_specific_suppress_eos_until_first_tool_call) {
  // 1. Baseline auto mode: dormant in Phase::Text (0% overhead) and allows EOS immediately.
  {
    auto g_auto = make_guard(weather_spec(), /*starts_in_think=*/true);
    ASSERT_TRUE(!g_auto.active());
    ASSERT_TRUE(g_auto.allows(kImEnd));
    ASSERT_TRUE(g_auto.allows(arcjet::Qwen4Config::im_end_token_id));
  }

  // 2. Empty tools with ToolChoiceMode::Required never deadlocks.
  {
    ToolChoice req_choice;
    req_choice.mode = ToolChoiceMode::Required;
    auto empty_spec =
        std::make_shared<const ToolGrammarSpec>(ToolGrammarSpec::from_tools({}, req_choice));
    auto g_empty = make_guard(empty_spec, /*starts_in_think=*/true);
    ASSERT_TRUE(!g_empty.active());
    ASSERT_TRUE(g_empty.allows(kImEnd));
  }

  // 3. ToolChoiceMode::Required (#448..#499):
  //    - active() == true and drafts_are_forced() == false prior to first tool call;
  //    - EOS (<|im_end|>, <|endoftext|>) refused inside <think> and in pre-call prose;
  //    - <|im_start|> allowed inside <think> (#211) and refused in pre-call prose (since it is a stop token outside <think>);
  //    - <think> reasoning, </think>, pre-call prose, and quoted `<tool_call>` allowed;
  //    - quoted `<tool_call>` does NOT satisfy the required tool call;
  //    - once 1st complete tool call closes (@C), active() becomes false and EOS is allowed!
  {
    ToolChoice req_choice;
    req_choice.mode = ToolChoiceMode::Required;
    auto g = make_guard(weather_spec(req_choice), /*starts_in_think=*/true);
    ASSERT_TRUE(g.active());
    ASSERT_TRUE(!g.drafts_are_forced());

    // Inside <think>: EOS refused, im_start allowed, normal reasoning allowed.
    ASSERT_TRUE(!g.allows(kImEnd));
    ASSERT_TRUE(!g.allows(arcjet::Qwen4Config::im_end_token_id));
    ASSERT_TRUE(!g.allows(arcjet::Qwen4Config::eos_token_id));
    ASSERT_TRUE(g.allows(arcjet::Qwen4Config::im_start_token_id));

    const auto think_toks = tok("Planning which tool to call...");
    ASSERT_EQ(first_refused(g, think_toks), think_toks.size());
    const uint32_t lookahead_in_think[] = {'x', 'y', kImEnd, 'z'};
    ASSERT_EQ(g.allowed_prefix(lookahead_in_think, 4u), 2u);

    // Close </think> -> pre-call prose.
    ASSERT_TRUE(g.allows(kThinkClose));
    g.accept(kThinkClose);
    ASSERT_TRUE(g.active());
    ASSERT_TRUE(!g.drafts_are_forced());

    // Pre-call prose (including quoted `@O...@C`) is allowed,
    // and EOS + <|im_start|> remain refused because no real tool call has happened yet!
    const auto pre_prose = tok("Let me check `@O` first.\nCalling get_time:");
    ASSERT_EQ(first_refused(g, pre_prose), pre_prose.size());
    ASSERT_TRUE(g.active());
    ASSERT_TRUE(!g.allows(kImEnd));
    ASSERT_TRUE(!g.allows(arcjet::Qwen4Config::im_end_token_id));
    ASSERT_TRUE(!g.allows(arcjet::Qwen4Config::eos_token_id));
    ASSERT_TRUE(!g.allows(arcjet::Qwen4Config::im_start_token_id));

    // Emit 1st complete tool call -> requirement satisfied!
    const auto call1 = tok("@O\n<function=get_time>\n</function>\n@C");
    ASSERT_EQ(first_refused(g, call1), call1.size());
    ASSERT_TRUE(!g.active());
    ASSERT_TRUE(g.allows(kImEnd));
    ASSERT_TRUE(g.allows(arcjet::Qwen4Config::im_end_token_id));
    ASSERT_TRUE(g.allows(arcjet::Qwen4Config::eos_token_id));

    // Optional 2nd tool call + trailing EOS remain properly constrained and allowed.
    const auto call2_and_eos =
        tok("\n@O\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n@C@E");
    ASSERT_EQ(first_refused(g, call2_and_eos), call2_and_eos.size());
    ASSERT_TRUE(!g.active());
  }

  // 4. ToolChoiceMode::Specific (OpenAI function choice / Anthropic {"type":"tool","name":"get_time"}):
  //    refuses EOS before first call AND restricts the function to `get_time`.
  {
    ToolChoice spec_choice;
    spec_choice.mode = ToolChoiceMode::Specific;
    spec_choice.specific_name = "get_time";
    auto g = make_guard(weather_spec(spec_choice), /*starts_in_think=*/false);
    ASSERT_TRUE(g.active());
    ASSERT_TRUE(!g.allows(kImEnd));
    const auto call = tok("@O\n<function=get_time>\n</function>\n@C");
    ASSERT_EQ(first_refused(g, call), call.size());
    ASSERT_TRUE(!g.active());
    ASSERT_TRUE(g.allows(kImEnd));
  }

  // 5. Fallback walk from <think>, from open Markdown code quotes, and from plain prose always
  //    drives deterministically into a valid parseable tool call and leaves EOS allowed!
  ToolChoice req_choice;
  req_choice.mode = ToolChoiceMode::Required;
  struct StartCase {
    bool in_think;
    std::string prefix;
  };
  const std::vector<StartCase> starts = {
      {true, "stuck inside think"},
      {false, "prose with unclosed `inline quote"},
      {false, "prose with unclosed ```cpp\nfence"},
      {false, "plain summary without tool"},
  };
  for (const auto& sc : starts) {
    auto g = make_guard(weather_spec(req_choice), sc.in_think);
    const auto pre = tok(sc.prefix);
    ASSERT_EQ(first_refused(g, pre), pre.size());
    ASSERT_TRUE(g.active());
    ASSERT_TRUE(!g.allows(kImEnd));

    std::vector<uint32_t> emitted = pre;
    for (int step = 0; step < 256 && g.active(); ++step) {
      ASSERT_TRUE(count_allowed(g) > 0u);
      const uint32_t fb = g.fallback_token();
      ASSERT_TRUE(g.allows(fb));
      g.accept(fb);
      emitted.push_back(fb);
    }
    ASSERT_TRUE(!g.active());
    ASSERT_TRUE(g.allows(kImEnd));
  }

  // 6. Pure-diagnostic `note_refused()` + real GPU `masked_argmax` progress test (#448 R2 review):
  //    (a) `note_refused(kImEnd)` MUST NEVER mutate `allows()`, `active()`, or `drafts_are_forced()`
  //        (so `constrain_row_probs` scanning unsampled tail candidates never wipes prose mass!).
  //    (b) Hostile `masked_argmax` preferring `\n` / `\n\n` after `</think>` deterministically enters
  //        `ForceToolCallOpen` (`drafts_are_forced() == true`, `propose_drafts` == `{kTagOpen}`) and
  //        emits `kTagOpen` within <= 3 tokens!
  //    (c) Hostile `masked_argmax` preferring non-newline prose inside an unclosed ``` fence hits the
  //        bounded post-`</think>` prose cap, closes the fence, and emits `kTagOpen`!
  {
    std::vector<float> logits(kVocabSize, -10.0f);
    logits[kImEnd] = 200.0f;
    logits[tok("\n\n")[0]] = 160.0f;
    logits[static_cast<uint32_t>('\n')] = 150.0f;
    logits[static_cast<uint32_t>(' ')] = 140.0f;
    logits[static_cast<uint32_t>('A')] = 130.0f;
    logits[kTagOpen] = -50.0f;  // hostile low logit for <tool_call>

    auto host_masked_argmax = [&](const ToolCallGuard& guard) -> uint32_t {
      uint32_t best_id = UINT32_MAX;
      float best_v = -1e30f;
      for (uint32_t id = 0; id < kVocabSize; ++id) {
        if (guard.allows(id) && logits[id] > best_v) {
          best_v = logits[id];
          best_id = id;
        }
      }
      return best_id != UINT32_MAX ? best_id : guard.fallback_token();
    };

    auto g = make_guard(weather_spec(req_choice), /*starts_in_think=*/true);
    // Inside <think>: multi-newline paragraphs and long thoughts stay 100% unconstrained.
    const auto long_think = tok("Step 1\n\n\nStep 2\n\n\nStep 3");
    ASSERT_EQ(first_refused(g, long_think), long_think.size());
    ASSERT_TRUE(!g.allows(kImEnd));
    g.accept(kThinkClose);

    // (a) Outside <think>: `note_refused(kImEnd)` MUST be strictly diagnostic (zero mask mutation!).
    const auto summary = tok("Finished analyzing.");
    ASSERT_EQ(first_refused(g, summary), summary.size());
    const size_t allowed_before = count_allowed(g);
    const bool forced_before = g.drafts_are_forced();
    ASSERT_TRUE(!forced_before);
    g.note_refused(kImEnd);
    ASSERT_EQ(count_allowed(g), allowed_before);
    ASSERT_EQ(g.drafts_are_forced(), forced_before);
    ASSERT_TRUE(g.allows(static_cast<uint32_t>(' ')));

    // (b) Hostile masked_argmax preferring '\n' / "\n\n" over <tool_call> (-50.0f):
    //     accepting "\n\n" (or two '\n' tokens) deterministically enters ForceToolCallOpen!
    const uint32_t pick1 = host_masked_argmax(g);
    ASSERT_TRUE(g.allows(pick1));
    g.accept(pick1);
    if (pick1 != kTagOpen && !g.drafts_are_forced()) {
      const uint32_t pick2 = host_masked_argmax(g);
      ASSERT_TRUE(g.allows(pick2));
      g.accept(pick2);
    }
    ASSERT_TRUE(g.active());
    ASSERT_TRUE(g.drafts_are_forced());
    ASSERT_EQ(count_allowed(g), size_t{1});
    ASSERT_TRUE(g.allows(kTagOpen));
    uint32_t forced_drafts[4] = {};
    ASSERT_EQ(g.propose_drafts(forced_drafts, 4u), 1u);
    ASSERT_EQ(forced_drafts[0], kTagOpen);
    const auto span = g.forced_span_tokens(4u);
    ASSERT_EQ(span.size(), size_t{1});
    ASSERT_EQ(span[0], kTagOpen);

    const uint32_t redrawn = host_masked_argmax(g);
    ASSERT_EQ(redrawn, kTagOpen);
    g.accept(redrawn);
    // Still active inside BodyLead (`has_tool_call` is NOT true until `</tool_call>` closes!).
    ASSERT_TRUE(g.active());
    const auto rest_of_call = tok("\n<function=get_time>\n</function>\n@C");
    ASSERT_EQ(first_refused(g, rest_of_call), rest_of_call.size());
    ASSERT_TRUE(!g.active());
    ASSERT_TRUE(g.allows(kImEnd));

    // (c) Hostile masked_argmax preferring 'A' (+190.0f, no newlines!) inside an unclosed ``` fence:
    //     bounded post-`</think>` prose budget forces fence closure + `kTagOpen` deterministically!
    logits[static_cast<uint32_t>('A')] = 190.0f;
    auto g_fenced = make_guard(weather_spec(req_choice), /*starts_in_think=*/false);
    const auto unclosed_fence = tok("Code:\n```cpp\nint x = 1;");
    ASSERT_EQ(first_refused(g_fenced, unclosed_fence), unclosed_fence.size());
    bool reached_tag_open = false;
    for (int step = 0; step < 160; ++step) {
      const uint32_t pick = host_masked_argmax(g_fenced);
      ASSERT_TRUE(g_fenced.allows(pick));
      g_fenced.accept(pick);
      if (pick == kTagOpen) {
        reached_tag_open = true;
        break;
      }
    }
    ASSERT_TRUE(reached_tag_open);

    // (d) Token #128 ending right on an unended opening ``` run (`fence_ == false, run_ == 3`):
    //     MUST emit '\n' + "```" + kTagOpen in 5 steps instead of spinning on '`' forever!
    auto g_open_run = make_guard(weather_spec(req_choice), /*starts_in_think=*/false);
    for (int i = 0; i < 125; ++i) g_open_run.accept(static_cast<uint32_t>('A'));
    for (int i = 0; i < 3; ++i) g_open_run.accept(static_cast<uint32_t>('`'));
    std::vector<uint32_t> close_seq;
    for (int step = 0; step < 8; ++step) {
      const uint32_t pick = host_masked_argmax(g_open_run);
      ASSERT_TRUE(g_open_run.allows(pick));
      g_open_run.accept(pick);
      close_seq.push_back(pick);
      if (pick == kTagOpen) break;
    }
    const std::vector<uint32_t> want_close = {'\n', '`', '`', '`', kTagOpen};
    ASSERT_EQ(close_seq.size(), want_close.size());
    for (size_t i = 0; i < want_close.size(); ++i) ASSERT_EQ(close_seq[i], want_close[i]);
  }
}

// v2.0 T04: the server found that an accepted `</think>` was only quoted in the reasoning.
ARCJET_TEST(v20_t04_quoted_close_keeps_thinking_budget_armed) {
  using arcjet::server::ForceCloseThinkConstraint;
  ForceCloseThinkConstraint fc(nullptr, kThinkOpen, kThinkClose, static_cast<uint32_t>('\n'),
                               /*starts_in_think=*/true, /*split_thinking=*/true,
                               /*force_close_budget=*/6u);  // limit = 4 thinking tokens
  for (uint32_t t : {uint32_t('a'), uint32_t('`'), kThinkClose}) fc.accept(t);
  fc.notify_close_was_quoted();
  ASSERT_TRUE(!fc.active());
  fc.accept(static_cast<uint32_t>('`'));
  fc.accept(static_cast<uint32_t>('b'));
  ASSERT_TRUE(fc.drafts_are_forced());
  ASSERT_TRUE(fc.allows(kThinkClose));

  // After a forced close there is nothing to resume: the re-open ban stays.
  fc.accept(kThinkClose);
  fc.accept(static_cast<uint32_t>('\n'));
  fc.notify_close_was_quoted();
  for (int i = 0; i < 8; ++i) fc.accept(static_cast<uint32_t>('x'));
  ASSERT_TRUE(!fc.drafts_are_forced());
  ASSERT_TRUE(!fc.allows(kThinkOpen));
}

// v2.0 T04 review: the guard and the token-tag parser must agree, token by token, on where thinking
// ends and on which `<tool_call>` opens a call.
namespace {
struct Agreement {
  std::string reasoning, content;
  size_t calls = 0;
};
Agreement run_guard_and_parser(const std::vector<uint32_t>& toks, bool check_allowed = true) {
  const auto vocab = synthetic_vocab();
  auto guard = make_guard(weather_spec(), /*starts_in_think=*/true);
  arcjet::server::ToolCallStreamParser parser(true, true, /*parse_tools=*/true, "call_",
                                              {{"get_weather", {}}, {"get_time", {}}},
                                              /*token_tags=*/true);
  Agreement out;
  const auto add = [&out](const arcjet::server::ToolStreamEvent& ev) {
    out.reasoning += ev.reasoning_content;
    out.content += ev.content;
    out.calls += ev.tool_calls.size();
  };
  using arcjet::server::StreamTag;
  for (uint32_t t : toks) {
    if (check_allowed) ASSERT_TRUE(guard.allows(t));
    guard.accept(t);
    if (guard.violations() != 0u) return out;  // malformed call body: the guard gives up by design
    if (t == kTagOpen) add(parser.push_tag(StreamTag::ToolOpen));
    else if (t == kTagClose) add(parser.push_tag(StreamTag::ToolClose));
    else if (t == kThinkOpen) add(parser.push_tag(StreamTag::ThinkOpen));
    else if (t == kThinkClose) add(parser.push_tag(StreamTag::ThinkClose));
    else if (t == kHidden) add(parser.push_control(""));
    else if (t == kShown) add(parser.push_control("<tool_response>"));
    else add(parser.push(vocab->bytes(t)));
    ASSERT_EQ(guard.in_thinking(), parser.in_thinking());
    ASSERT_EQ(guard.active(), parser.in_tool_call());
  }
  add(parser.flush());
  return out;
}
}  // namespace

ARCJET_TEST(v20_t04_guard_and_parser_agree_on_quoted_think_close) {
  const std::string call = "@O\n<function=get_time>\n</function>\n@C";
  {
    const auto r = run_guard_and_parser(tok("The tags `@t` and `@O` are special@tANSWER"));
    ASSERT_EQ(r.reasoning, std::string("The tags `</think>` and `<tool_call>` are special"));
    ASSERT_EQ(r.content, std::string("ANSWER"));
    ASSERT_EQ(r.calls, size_t{0});
  }
  {  // Unquoted tag mention in reasoning after a quoted close: still not a call.
    const auto r = run_guard_and_parser(tok("a `@t`, then @O or ``@t`` too@t\n\n" + call + "\n" + call));
    ASSERT_EQ(r.reasoning, std::string("a `</think>`, then <tool_call> or ``</think>`` too"));
    ASSERT_EQ(r.calls, size_t{2});
  }
  {  // An opening backtick directly before a real close: the call right after it is real.
    const auto r = run_guard_and_parser(tok("stray `@t" + call));
    ASSERT_EQ(r.reasoning, std::string("stray `"));
    ASSERT_EQ(r.content, std::string(""));
    ASSERT_EQ(r.calls, size_t{1});
  }
  {  // The tag closes, and the answer's own backticks are kept.
    const auto r = run_guard_and_parser(tok("say `foo@t`bar` is the answer"));
    ASSERT_EQ(r.reasoning, std::string("say `foo"));
    ASSERT_EQ(r.content, std::string("`bar` is the answer"));
  }
  {
    const auto r = run_guard_and_parser(tok("so `@t```x\ny\n```\n" + call));
    ASSERT_EQ(r.content, std::string("```x\ny\n```\n"));
    ASSERT_EQ(r.calls, size_t{1});
  }
}

ARCJET_TEST(v20_t04_quoted_think_pair_stays_in_reasoning_with_tools) {
  const auto r = run_guard_and_parser(tok("The `@T@t` pair and `@O` tag. Fine.@tANSWER"));
  ASSERT_EQ(r.reasoning, std::string("The `<think></think>` pair and `<tool_call>` tag. Fine."));
  ASSERT_EQ(r.content, std::string("ANSWER"));
  ASSERT_EQ(r.calls, size_t{0});
  const auto b = run_guard_and_parser(tok(
      "write `` ` `` or `ls *`@t`ls -a` then\n@O\n<function=get_time>\n</function>\n@C\n@O\n<function=get_time>\n</function>\n@C"));
  ASSERT_EQ(b.content.substr(0, 12), std::string("`ls -a` then"));
  ASSERT_EQ(b.calls, size_t{2});
}

// `<tool_call>` directly after a backtick: what follows the tag says whether it is a call.
ARCJET_TEST(v20_t04_backticked_tool_tag_is_not_a_call_but_real_calls_are) {
  for (const char* text : {"The `@t tag` and `@O` tag. Fine.@tANSWER",
                           "The `@t tag` and `@O block` too.@tANSWER", "x@ta` and `@O@C`: ANSWER"}) {
    const auto r = run_guard_and_parser(tok(text));
    ASSERT_EQ(r.calls, size_t{0});
    ASSERT_TRUE(r.content.ends_with("ANSWER"));
    ASSERT_TRUE(r.content.find("<tool_call>") != std::string::npos);
  }
  for (const char* before : {"@tone ` stray\n", "@t`a` `b` ` odd\n", "@trun `ls -a`", "@t`ls`\n\n",
                             "@t``a ` b``", "stray `@t"}) {
    for (const char* call : {"@O\n<function=get_time>\n</function>\n@C",
                             "@O<function=get_time>\n</function>\n@C",
                             "@O  \n<function=get_time>\n</function>\n@C"}) {
      ASSERT_EQ(run_guard_and_parser(tok(std::string(before) + call)).calls, size_t{1});
    }
  }
  ASSERT_EQ(run_guard_and_parser(tok("x@tThe tag is `@O ")).content,
            std::string("The tag is `<tool_call> "));
  ASSERT_EQ(run_guard_and_parser(tok("x@ta` and `@O ")).content, std::string("a` and `<tool_call> "));

  // Undecided: nothing is forced, and a call that starts badly is still refused.
  auto g = make_guard();
  for (uint32_t t : tok("`a`@O")) g.accept(t);
  ASSERT_TRUE(g.active());
  ASSERT_TRUE(!g.drafts_are_forced());
  uint32_t d[4] = {};
  ASSERT_EQ(g.propose_drafts(d, 4u), 0u);
  ASSERT_TRUE(g.allows(g.fallback_token()));
  ASSERT_TRUE(g.allows('`'));
  ASSERT_TRUE(g.allows('<'));
  ASSERT_TRUE(!g.allows('{'));
  ASSERT_EQ(g.allowed_prefix(tok("\n<fx").data(), 4u), 3u);
}

// Control tokens that are not tags, hidden or shown literally, separate what surrounds them.
ARCJET_TEST(v20_t04_guard_and_parser_agree_on_other_control_tokens) {
  for (const char* sep : {"@H", "@R"}) {
    const std::string shown = sep[1] == 'R' ? "<tool_response>" : "";
    auto r = run_guard_and_parser(tok(std::string("a `") + sep + "@t`b` is the answer"));
    ASSERT_EQ(r.reasoning, "a `" + shown);
    ASSERT_EQ(r.content, std::string("`b` is the answer"));
    r = run_guard_and_parser(tok(std::string("x@ta` and `@O") + sep + " b"));
    ASSERT_EQ(r.content, "a` and `<tool_call>" + shown + " b");
    ASSERT_EQ(r.calls, size_t{0});
  }
}

ARCJET_TEST(v20_t04_guard_and_parser_agree_on_random_tag_soup) {
  const std::vector<std::string> pieces = {"`",  "``", "```", "@t", "@O", "@T", "@C", " ",
                                           "\n", "a",  "`@t`", ".", "<", "`@O`", "` ", "b`", "`@T@t`", "@T@t", "@H", "@R",
                                           "@O\n<function=get_time>\n</function>\n@C"};
  uint32_t x = 12345u;
  for (int run = 0; run < 20000; ++run) {
    std::string text;
    for (int i = 0; i < 12; ++i) {
      x = x * 1664525u + 1013904223u;
      text += pieces[(x >> 16) % pieces.size()];
    }
    (void)run_guard_and_parser(tok(text), /*check_allowed=*/false);
  }
}

// A quoted tag must not make a response_format request emit JSON in the middle of its reasoning.
ARCJET_TEST(v20_t04_json_constraint_waits_for_the_real_think_close) {
  using arcjet::server::JsonSchemaConstraint;
  using arcjet::server::JsonValue;
  const auto vocab = synthetic_vocab();
  const auto schema = JsonValue::parse(R"({"type":"object"})");
  ASSERT_TRUE(schema.ok());
  const auto make = [&] { return JsonSchemaConstraint(vocab, schema.value(), kImEnd, true, true); };
  auto c = make();
  const auto body = tok("the `@t` tag. Done@t{\"a\":1}@E");
  ASSERT_EQ(c.allowed_prefix(body.data(), static_cast<uint32_t>(body.size())), body.size());
  for (uint32_t t : body) {
    ASSERT_TRUE(!c.active() || c.allows(t));
    c.accept(t);
  }
  ASSERT_TRUE(c.active());
  ASSERT_TRUE(c.allows(kImEnd));

  // Undecided: the closing backtick or JSON may follow, prose may not.
  auto p = make();
  for (uint32_t t : tok("the `@t")) p.accept(t);
  ASSERT_TRUE(p.active());
  ASSERT_TRUE(p.allows('`'));
  ASSERT_TRUE(p.allows('{'));
  ASSERT_TRUE(!p.allows('x'));
  const auto fence = tok("```json");
  ASSERT_TRUE(p.allowed_prefix(fence.data(), static_cast<uint32_t>(fence.size())) < fence.size());
  p.accept('{');
  ASSERT_TRUE(p.active());
  ASSERT_TRUE(p.allows('}'));
  ASSERT_TRUE(!p.allows('`'));

  // The fallback is always a token the constraint allows, at every point of the lookahead.
  for (const char* text : {"a `@t", "a `@t`", "a ``@t", "a ``@t`", "a ``@t``"}) {
    auto f = make();
    for (uint32_t t : tok(text)) f.accept(t);
    ASSERT_TRUE(f.allows(f.fallback_token()));
  }
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
