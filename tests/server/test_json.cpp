#include "json.h"
#include "test_harness.h"

#include <cstdint>
#include <string>

using arcjet::ErrorCode;
using arcjet::server::JsonValue;

ARCJET_TEST(json_parse_primitives_and_numbers) {
  auto n = JsonValue::parse(" null ");
  ASSERT_TRUE(n.ok());
  ASSERT_TRUE(n.value().is_null());

  auto b = JsonValue::parse("true");
  ASSERT_TRUE(b.ok());
  ASSERT_TRUE(b.value().is_bool());
  ASSERT_TRUE(b.value().as_bool());

  auto i = JsonValue::parse("-248046");
  ASSERT_TRUE(i.ok());
  ASSERT_TRUE(i.value().is_int());
  ASSERT_EQ(i.value().as_int(), int64_t(-248046));
  ASSERT_NEAR(i.value().as_double(), -248046.0, 1e-12);

  auto d = JsonValue::parse("0.95e0");
  ASSERT_TRUE(d.ok());
  ASSERT_TRUE(d.value().is_number());
  ASSERT_NEAR(d.value().as_double(), 0.95, 1e-12);
}

ARCJET_TEST(json_parse_strings_escapes_and_surrogate_pairs) {
  auto s = JsonValue::parse(R"("hello\n\t\"world\"\\\/\u0041\uD83D\uDE80")");
  ASSERT_TRUE(s.ok());
  ASSERT_TRUE(s.value().is_string());
  ASSERT_EQ(s.value().as_string(), std::string("hello\n\t\"world\"\\/A\xF0\x9F\x9A\x80"));
}

ARCJET_TEST(json_parse_nested_object_and_array) {
  const std::string src = R"({
    "model": "Qwen4-35B-A3B",
    "temperature": 0.0,
    "top_k": 20,
    "stream": true,
    "stop": ["<|im_end|>", "<|endoftext|>"],
    "nested": {"a": [1, 2, null, false]}
  })";
  auto parsed = JsonValue::parse(src);
  ASSERT_TRUE(parsed.ok());
  const auto& obj = parsed.value();
  ASSERT_TRUE(obj.is_object());
  ASSERT_EQ(obj.find("model")->as_string(), std::string("Qwen4-35B-A3B"));
  ASSERT_NEAR(obj.find("temperature")->as_double(), 0.0, 1e-12);
  ASSERT_EQ(obj.find("top_k")->as_int(), int64_t(20));
  ASSERT_TRUE(obj.find("stream")->as_bool());
  const auto* stop = obj.find("stop");
  ASSERT_TRUE(stop != nullptr && stop->is_array());
  ASSERT_EQ(stop->as_array().size(), size_t(2));
  ASSERT_EQ(stop->as_array()[0].as_string(), std::string("<|im_end|>"));
  ASSERT_EQ(obj.find("missing"), nullptr);
}

ARCJET_TEST(json_rejects_malformed_inputs_and_excessive_depth) {
  const char* bad_inputs[] = {
      "",
      "{",
      R"({"a": 1,})",
      R"({"a": [1, 2]}) trailing",
      R"("unterminated)",
      R"("\u123")",
      R"("\uD83D")",        // lone high surrogate
      R"("\uDC00")",        // lone low surrogate
      "01",                 // leading zero
      "1.",                 // trailing dot
      "tru",
      "[1 2]",
  };
  for (const char* bad : bad_inputs) {
    auto res = JsonValue::parse(bad);
    ASSERT_TRUE(!res.ok());
    ASSERT_EQ(static_cast<int>(res.error()), static_cast<int>(ErrorCode::INVALID_ARGUMENT));
  }

  std::string deep(300, '[');
  deep += std::string(300, ']');
  auto deep_res = JsonValue::parse(deep);
  ASSERT_TRUE(!deep_res.ok());
}

ARCJET_TEST(json_dump_round_trip_and_escaping) {
  JsonValue::Object root;
  root.emplace_back("id", JsonValue("chatcmpl-1"));
  root.emplace_back("count", JsonValue(int64_t(42)));
  root.emplace_back("temp", JsonValue(0.95));
  root.emplace_back("ok", JsonValue(true));
  root.emplace_back("empty", JsonValue(nullptr));
  root.emplace_back("text", JsonValue("line1\nline2\t\"quoted\"\x01"));

  JsonValue val(std::move(root));
  const std::string dumped = val.dump();
  auto reparsed = JsonValue::parse(dumped);
  ASSERT_TRUE(reparsed.ok());
  ASSERT_EQ(reparsed.value().find("id")->as_string(), std::string("chatcmpl-1"));
  ASSERT_EQ(reparsed.value().find("count")->as_int(), int64_t(42));
  ASSERT_NEAR(reparsed.value().find("temp")->as_double(), 0.95, 1e-9);
  ASSERT_TRUE(reparsed.value().find("ok")->as_bool());
  ASSERT_TRUE(reparsed.value().find("empty")->is_null());
  ASSERT_EQ(reparsed.value().find("text")->as_string(),
            std::string("line1\nline2\t\"quoted\"\x01"));
}

ARCJET_TEST(json_unescaped_bulk_span_and_edge_cases) {
  // Large pure-ASCII unescaped string (> 64 KiB) + interleaved escapes & surrogate pairs.
  std::string long_ascii(70000, 'A');
  for (size_t i = 0; i < long_ascii.size(); i += 97) long_ascii[i] = 'z';
  const std::string doc = std::string(R"({"big":")") + long_ascii +
                          R"(","mix":"abc\"def\\ghi\njkl\u00e9\uD83D\uDE80xyz","empty":""})";
  auto p = JsonValue::parse(doc);
  ASSERT_TRUE(p.ok());
  ASSERT_EQ(p.value().find("big")->as_string(), long_ascii);
  ASSERT_EQ(p.value().find("mix")->as_string(),
            std::string("abc\"def\\ghi\njkl\xC3\xA9\xF0\x9F\x9A\x80xyz"));
  ASSERT_EQ(p.value().find("empty")->as_string(), std::string(""));

  // Raw control char (< 0x20) inside string must still fail cleanly even after an unescaped run.
  std::string bad = "{\"k\":\"safe_prefix_run";
  bad.push_back('\x07');
  bad += "\"}";
  ASSERT_TRUE(!JsonValue::parse(bad).ok());
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
