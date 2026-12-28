#include "arcjet/format.h"
#include "arcjet/types.h"
#include "test_harness.h"
#include "tokenizer.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

using arcjet::Qwen4Config;
using arcjet::server::BpeTokenizer;
using arcjet::server::StreamingDetokenizer;

namespace {

// Builds a minimal HuggingFace-compatible byte-level BPE tokenizer.json containing
// all 256 byte tokens plus merged subwords, Unicode/emoji merges, and Qwen4 special tokens.
std::string make_synthetic_hf_tokenizer_json(bool with_vision = false) {
  // Helper to get GPT-2 byte->unicode UTF-8 string
  auto byte_to_gpt2_utf8 = [](uint8_t b) -> std::string {
    uint32_t cp = 0;
    if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174)) {
      cp = b;
    } else {
      // Count offset among the 68 non-direct bytes
      uint32_t idx = 0;
      for (uint32_t x = 0; x < b; ++x) {
        if (!((x >= 33 && x <= 126) || (x >= 161 && x <= 172) || (x >= 174 && x <= 255))) {
          ++idx;
        }
      }
      cp = 256u + idx;
    }
    std::string s;
    if (cp <= 0x7Fu) {
      s.push_back(static_cast<char>(cp));
    } else {
      s.push_back(static_cast<char>(0xC0u | (cp >> 6)));
      s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
    return s;
  };

  auto json_escape = [](const std::string& in) -> std::string {
    std::string out = "\"";
    for (unsigned char c : in) {
      if (c == '"') {
        out += "\\\"";
      } else if (c == '\\') {
        out += "\\\\";
      } else if (c == '\n') {
        out += "\\n";
      } else if (c < 0x20) {
        char buf[8];
        std::snprintf(buf, sizeof(buf), "\\u%04x", c);
        out += buf;
      } else {
        out.push_back(static_cast<char>(c));
      }
    }
    out += "\"";
    return out;
  };

  std::string json = R"({"version":"1.0","pre_tokenizer":{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}},"model":{"type":"BPE","vocab":{)";
  for (uint32_t b = 0; b < 256; ++b) {
    if (b > 0) json += ",";
    json += json_escape(byte_to_gpt2_utf8(static_cast<uint8_t>(b))) + ":" + std::to_string(b);
  }
  // Merged tokens starting at 256
  // "he", "ll", "hello", "Ġw", "Ġwo", "Ġwor", "Ġworl", "Ġworld", "in", "int", "Ġ(", "🚀" split in half
  const std::string f0_9f = byte_to_gpt2_utf8(0xF0) + byte_to_gpt2_utf8(0x9F);
  const std::string x9a_80 = byte_to_gpt2_utf8(0x9A) + byte_to_gpt2_utf8(0x80);
  const std::string rocket = f0_9f + x9a_80;
  const std::string sp = byte_to_gpt2_utf8(0x20);
  struct ExtraTok {
    uint32_t id;
    std::string tok;
  };
  std::vector<ExtraTok> extras = {
      {256, "he"},
      {257, "ll"},
      {258, "hell"},
      {259, "hello"},
      {260, sp + "w"},
      {261, sp + "wo"},
      {262, sp + "wor"},
      {263, sp + "worl"},
      {264, sp + "world"},
      {265, "in"},
      {266, "int"},
      {267, f0_9f},
      {268, x9a_80},
      {269, rocket},
      {270, "<think>"},
      {271, "</think>"},
  };
  for (const auto& e : extras) {
    json += "," + json_escape(e.tok) + ":" + std::to_string(e.id);
  }
  json += R"(},"merges":[)";
  std::vector<std::string> merges = {
      "h e",
      "l l",
      "he ll",
      "hell o",
      sp + " w",
      sp + "w o",
      sp + "wo r",
      sp + "wor l",
      sp + "worl d",
      "i n",
      "in t",
      byte_to_gpt2_utf8(0xF0) + " " + byte_to_gpt2_utf8(0x9F),
      byte_to_gpt2_utf8(0x9A) + " " + byte_to_gpt2_utf8(0x80),
      f0_9f + " " + x9a_80,
  };
  for (size_t i = 0; i < merges.size(); ++i) {
    if (i > 0) json += ",";
    json += json_escape(merges[i]);
  }
  json += R"(]},"added_tokens":[)";
  json += R"({"id":248044,"content":"<|endoftext|>","special":true},)";
  json += R"({"id":248045,"content":"<|im_start|>","special":true},)";
  json += R"({"id":248046,"content":"<|im_end|>","special":true},)";
  if (with_vision) {
    json += R"({"id":248053,"content":"<|vision_start|>","special":true},)";
    json += R"({"id":248054,"content":"<|vision_end|>","special":true},)";
    json += R"({"id":248055,"content":"<|vision_pad|>","special":true},)";
    json += R"({"id":248056,"content":"<|image_pad|>","special":true},)";
    json += R"({"id":248057,"content":"<|video_pad|>","special":true},)";
  }
  json += R"({"id":270,"content":"<think>","special":false},)";
  json += R"({"id":271,"content":"</think>","special":false})";
  json += "]}";
  return json;
}

}  // namespace

ARCJET_TEST(tokenizer_bpe_roundtrip_ascii_unicode_code_whitespace) {
  auto tok_res = BpeTokenizer::load_from_json_string(make_synthetic_hf_tokenizer_json());
  ASSERT_TRUE(tok_res.ok());
  const auto& tok = tok_res.value();

  const std::vector<std::string> samples = {
      "hello world",
      "int main() {\n  return 0;\n}\n",
      "Hello 🚀 world! café 日本語 中文\t\n  12345",
      "   leading spaces\nand\ttabs\r\n",
      "It's a test — don't split 're 've 'll 'd!",
  };

  for (const auto& s : samples) {
    auto ids = tok.encode(s, /*parse_special=*/true);
    ASSERT_TRUE(!ids.empty());
    std::string decoded = tok.decode(ids, /*skip_special_tokens=*/true);
    ASSERT_EQ(decoded, s);
  }

  // Verify BPE actually merged "hello" into token 259 and " world" into token 264
  auto hw_ids = tok.encode("hello world", true);
  ASSERT_EQ(hw_ids.size(), size_t(2));
  ASSERT_EQ(hw_ids[0], uint32_t(259));
  ASSERT_EQ(hw_ids[1], uint32_t(264));
}

ARCJET_TEST(tokenizer_special_and_stop_tokens) {
  auto tok_res = BpeTokenizer::load_from_json_string(make_synthetic_hf_tokenizer_json());
  ASSERT_TRUE(tok_res.ok());
  const auto& tok = tok_res.value();

  const std::string prompt =
      "<|im_start|>user\nhello world<|im_end|>\n"
      "<|im_start|>assistant\n<think>int</think>hello<|endoftext|>";
  auto ids = tok.encode(prompt, /*parse_special=*/true);

  ASSERT_EQ(ids[0], Qwen4Config::im_start_token_id);  // 248045
  bool found_im_end = false;
  bool found_endoftext = false;
  bool found_think_open = false;
  bool found_think_close = false;
  for (uint32_t id : ids) {
    if (id == Qwen4Config::im_end_token_id) found_im_end = true;
    if (id == Qwen4Config::eos_token_id) found_endoftext = true;
    if (id == 270u) found_think_open = true;
    if (id == 271u) found_think_close = true;
  }
  ASSERT_TRUE(found_im_end);
  ASSERT_TRUE(found_endoftext);
  ASSERT_TRUE(found_think_open);
  ASSERT_TRUE(found_think_close);

  ASSERT_TRUE(tok.is_stop_token(Qwen4Config::im_end_token_id));
  ASSERT_TRUE(tok.is_stop_token(Qwen4Config::eos_token_id));
  ASSERT_TRUE(!tok.is_stop_token(Qwen4Config::im_start_token_id));

  // Decode preserving special tokens vs skipping special tokens
  ASSERT_EQ(tok.decode(ids, /*skip_special_tokens=*/false), prompt);
  ASSERT_EQ(tok.decode(ids, /*skip_special_tokens=*/true),
            std::string("user\nhello world\nassistant\n<think>int</think>hello"));

  // parse_special=false must NOT emit control ID 248046 from untrusted user text
  auto raw_ids = tok.encode("<|im_end|>", /*parse_special=*/false);
  for (uint32_t id : raw_ids) {
    ASSERT_TRUE(id != Qwen4Config::im_end_token_id);
  }
  ASSERT_EQ(tok.decode(raw_ids, true), std::string("<|im_end|>"));
}

ARCJET_TEST(tokenizer_streaming_utf8_no_split_multibyte) {
  auto tok_res = BpeTokenizer::load_from_json_string(make_synthetic_hf_tokenizer_json());
  ASSERT_TRUE(tok_res.ok());
  const auto& tok = tok_res.value();

  StreamingDetokenizer stream(tok, /*skip_special_tokens=*/true);

  // Split 4-byte emoji 🚀 (F0 9F 9A 80) across two tokens: 267 (F0 9F) and 268 (9A 80)
  std::string chunk1 = stream.push_token(267);
  ASSERT_EQ(chunk1, std::string(""));
  std::string chunk2 = stream.push_token(268);
  ASSERT_EQ(chunk2, std::string("\xF0\x9F\x9A\x80"));

  // Split 4-byte emoji byte-by-byte (0xF0, 0x9F, 0x9A, 0x80)
  ASSERT_EQ(stream.push_token(0xF0), std::string(""));
  ASSERT_EQ(stream.push_token(0x9F), std::string(""));
  ASSERT_EQ(stream.push_token(0x9A), std::string(""));
  ASSERT_EQ(stream.push_token(0x80), std::string("\xF0\x9F\x9A\x80"));

  // Split 3-byte CJK '中' (E4 B8 AD) followed by ASCII '!'
  ASSERT_EQ(stream.push_token(0xE4), std::string(""));
  ASSERT_EQ(stream.push_token(0xB8), std::string(""));
  ASSERT_EQ(stream.push_token(0xAD), std::string("\xE4\xB8\xAD"));
  ASSERT_EQ(stream.push_token('!'), std::string("!"));

  // Special stop token should emit nothing and not corrupt state
  ASSERT_EQ(stream.push_token(Qwen4Config::im_end_token_id), std::string(""));
  ASSERT_EQ(stream.flush(), std::string(""));

  // Truncated trailing bytes at true EOF emit U+FFFD replacement on flush()
  ASSERT_EQ(stream.push_token(0xF0), std::string(""));
  ASSERT_EQ(stream.flush(), std::string("\xEF\xBF\xBD"));
}

ARCJET_TEST(tokenizer_loads_from_arcjet_metadata_kv_blob) {
  const std::string kv_json = make_synthetic_hf_tokenizer_json();
  arcjet::ArcjetHeader hdr{};
  hdr.flags = arcjet::header_flags::kHasEmbeddedTokenizer;
  hdr.metadata_kv_offset = sizeof(arcjet::ArcjetHeader);
  hdr.metadata_kv_size = kv_json.size();

  const std::string tmp_path = "/tmp/arcjet_test_tok.arcjet";
  {
    std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(ofs.good());
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    ofs.write(kv_json.data(), static_cast<std::streamsize>(kv_json.size()));
    ASSERT_TRUE(ofs.good());
  }

  auto loaded = BpeTokenizer::load_from_file(tmp_path);
  std::remove(tmp_path.c_str());
  ASSERT_TRUE(loaded.ok());
  auto ids = loaded.value().encode("hello world<|im_end|>", true);
  ASSERT_EQ(ids.size(), size_t(3));
  ASSERT_EQ(ids[0], uint32_t(259));
  ASSERT_EQ(ids[1], uint32_t(264));
  ASSERT_EQ(ids[2], Qwen4Config::im_end_token_id);
}

ARCJET_TEST(tokenizer_structural_tags_listed_only_in_model_vocab_are_added_tokens) {
  // Production regression (deploy #4, 2026-12-11): the deployed qwen4_tokenizer.json lists only the
  // 25 `special: true` tokens in `added_tokens`; `<tool_call>` / `</tool_call>` / `<tool_response>` /
  // `</tool_response>` (248058/248059/248066/248067) exist only in `model.vocab`. They were then
  // ordinary vocab entries: prompt encoding spelled every prior tool call / tool result as 4 BPE
  // pieces (`<` `tool` `_call` `>`), and the T19 guard saw 248059 as text and refused it in End.
  const std::string hf = R"({
    "model": {
      "type": "BPE",
      "vocab": {"<": 0, ">": 1, "a": 2, "/": 3, "<tool_call>": 248058, "</tool_call>": 248059,
                "<tool_response>": 248066, "</tool_response>": 248067},
      "merges": []
    },
    "added_tokens": [{"id": 248046, "content": "<|im_end|>", "special": true},
                     {"id": 248068, "content": "<think>", "special": true}]
  })";
  auto r = BpeTokenizer::load_from_json_string(hf);
  ASSERT_TRUE(r.ok());
  const auto& tok = r.value();
  const std::pair<const char*, uint32_t> tags[] = {{"<tool_call>", 248058u},
                                                   {"</tool_call>", 248059u},
                                                   {"<tool_response>", 248066u},
                                                   {"</tool_response>", 248067u}};
  for (const auto& [text, id] : tags) {
    const auto ids = tok.encode(text, /*parse_special=*/true);
    ASSERT_EQ(ids.size(), size_t{1});
    ASSERT_EQ(ids[0], id);
    ASSERT_TRUE(tok.is_added_token(id));
    ASSERT_TRUE(!tok.is_special_token(id));  // still decoded as visible text
    ASSERT_EQ(tok.decode({id}, /*skip_special_tokens=*/true), std::string(text));
  }
  const auto mixed = tok.encode("a<tool_call>a</tool_call><|im_end|>", /*parse_special=*/true);
  const std::vector<uint32_t> want = {2u, 248058u, 2u, 248059u, Qwen4Config::im_end_token_id};
  ASSERT_TRUE(mixed == want);
}

ARCJET_TEST(tokenizer_prompt_literal_spans_encode_tag_text_as_plain_text) {
  // Deploy #4.2 (2026-12-11): after #4.1 made the six tags single tokens, a user message QUOTING
  // `<tool_call>` became a real tag token and the model then saw fake tool-call structure (cut
  // answers, a spurious read_file call). Inside a literal span (message content) the tag text is
  // ordinary text; outside (template structure) it is still the tag token.
  const auto tok = BpeTokenizer::create_qwen4_byte_fallback();
  const std::string content = "see <tool_call> and </tool_call>, <tool_response></tool_response>"
                              " <think>x</think>";
  const std::string text = "<|im_start|>user\n" + content + "<|im_end|>\n<tool_call>";
  const size_t b = std::string("<|im_start|>user\n").size();
  const std::vector<std::pair<size_t, size_t>> spans = {{b, b + content.size()}};
  const auto ids = tok.encode_prompt(text, spans);

  std::vector<uint32_t> want = {Qwen4Config::im_start_token_id};
  for (uint32_t t : tok.encode("user\n", /*parse_special=*/false)) want.push_back(t);
  for (uint32_t t : tok.encode(content, /*parse_special=*/false)) want.push_back(t);
  want.push_back(Qwen4Config::im_end_token_id);
  want.push_back('\n');
  want.push_back(248058u);  // the structural tag after the span is still a tag token
  ASSERT_TRUE(ids == want);
  ASSERT_EQ(tok.decode(ids, /*skip_special_tokens=*/false), text);

  // No spans: identical to plain encode(parse_special=true).
  ASSERT_TRUE(tok.encode_prompt(text, {}) == tok.encode(text, /*parse_special=*/true));
  // v2.0 T07 follow-up: a control token inside content is ordinary text too (the model's own
  // encoder tokenises data with allow_special=False). Before this ticket only the six tags were
  // literal and `a<|im_end|>b` in a user message produced a real turn ender.
  const std::string im = "a<|im_end|>b";
  const auto im_ids = tok.encode_prompt(im, {{0, im.size()}});
  ASSERT_TRUE(im_ids == tok.encode(im, /*parse_special=*/false));
}

ARCJET_TEST(t08_tokenizer_no_token_crosses_the_edge_of_client_text) {
  // The model's own encoder tokenises template text and client text one by one. Here "ab" is one
  // token, so a span edge between a and b shows.
  auto r = BpeTokenizer::load_from_json_string(
      R"({"version":"1.0","model":{"type":"BPE","vocab":{"a":0,"b":1,"ab":2},"merges":["a b"]},)"
      R"("added_tokens":[{"id":248046,"content":"<|im_end|>","special":true}]})");
  ASSERT_TRUE(r.ok());
  const auto& tok = r.value();
  using V = std::vector<uint32_t>;
  const std::string text = "abababababababab<|im_end|>ab";  // long enough for the prefix cache
  const V cut = {0, 1, 2, 2, 2, 2, 2, 2, 0, 1, 248046, 0, 1};
  const V whole = {2, 2, 2, 2, 2, 2, 2, 2, 248046, 2};
  const std::vector<std::pair<size_t, size_t>> spans = {{1, 15}, {27, 27}};  // an empty span is an edge too
  for (int warm = 0; warm < 2; ++warm) {
    unsetenv("ARCJET_OFFICIAL_PROMPT");
    ASSERT_TRUE(tok.encode_prompt(text, spans) == cut);
    setenv("ARCJET_OFFICIAL_PROMPT", "0", 1);
    ASSERT_TRUE(tok.encode_prompt(text, spans) == whole);
    unsetenv("ARCJET_OFFICIAL_PROMPT");
  }
}

ARCJET_TEST(tokenizer_prompt_control_tokens_in_client_text_are_ordinary_text) {
  // v2.0 T07 follow-up (root cause): client text that spells a turn or media control token is
  // ordinary text, as the model's own encoder does for data (encoding_qwen4.py `_dt`,
  // allow_special=False). Only the template's own tokens are special. A user message ending in
  // `<|im_end|>` used to close its own turn (and could inject a whole fake turn).
  auto tok_res = BpeTokenizer::load_from_json_string(make_synthetic_hf_tokenizer_json(true));
  ASSERT_TRUE(tok_res.ok());
  const auto& tok = tok_res.value();
  auto cold_res = BpeTokenizer::load_from_json_string(make_synthetic_hf_tokenizer_json(true));
  ASSERT_TRUE(cold_res.ok());
  const auto& cold = cold_res.value();

  struct EnvGuard {
    EnvGuard() : had_(std::getenv("ARCJET_LITERAL_CONTROL_TEXT") != nullptr) {
      if (had_) saved_ = std::getenv("ARCJET_LITERAL_CONTROL_TEXT");
    }
    ~EnvGuard() {
      if (had_) {
        setenv("ARCJET_LITERAL_CONTROL_TEXT", saved_.c_str(), 1);
      } else {
        unsetenv("ARCJET_LITERAL_CONTROL_TEXT");
      }
    }
    bool had_ = false;
    std::string saved_;
  } env_guard;

  const char* const controls[] = {
      "<|im_start|>",     "<|im_end|>",       "<|endoftext|>",  "<|vision_start|>",
      "<|vision_end|>",   "<|vision_pad|>",   "<|image_pad|>",  "<|video_pad|>"};
  const std::string header = "<|im_start|>user\n";
  const std::string trailer = "<|im_end|>\n";

  for (const char* c : controls) {
    const std::string content = std::string("a") + c + "b";
    const std::string text = header + content + trailer;
    const std::vector<std::pair<size_t, size_t>> spans = {
        {header.size(), header.size() + content.size()}};

    std::vector<uint32_t> want = {Qwen4Config::im_start_token_id};
    for (uint32_t t : tok.encode("user\n", /*parse_special=*/false)) want.push_back(t);
    for (uint32_t t : tok.encode(content, /*parse_special=*/false)) want.push_back(t);
    want.push_back(Qwen4Config::im_end_token_id);
    want.push_back(static_cast<uint32_t>('\n'));

    const auto ids = tok.encode_prompt(text, spans);
    ASSERT_TRUE(ids == want);
    ASSERT_EQ(tok.decode(ids, /*skip_special_tokens=*/false), text);
    // Only the two template-made tokens are special.
    for (uint32_t id : ids) {
      if (tok.is_special_token(id)) {
        ASSERT_TRUE(id == Qwen4Config::im_start_token_id || id == Qwen4Config::im_end_token_id);
      }
    }
    // Same text, same ids on the next turn (warm prefix cache).
    ASSERT_TRUE(tok.encode_prompt(text, spans) == want);

    // A longer prompt that starts with this turn reuses the prefix and does not drift from a
    // cold encode.
    const std::string longer = text + "<|im_start|>assistant\n";
    const auto longer_ids = tok.encode_prompt(longer, spans);
    ASSERT_TRUE(longer_ids.size() >= want.size() &&
                std::equal(want.begin(), want.end(), longer_ids.begin()));
    ASSERT_TRUE(longer_ids == cold.encode_prompt(longer, spans));
  }

  // Think and tool tags in client text stay ordinary text (deploy #4.2; unchanged by this ticket).
  {
    const std::string content = "x<think>y</think>z<tool_call>";
    const std::string text = header + content + trailer;
    const std::vector<std::pair<size_t, size_t>> spans = {
        {header.size(), header.size() + content.size()}};
    std::vector<uint32_t> want = {Qwen4Config::im_start_token_id};
    for (uint32_t t : tok.encode("user\n", /*parse_special=*/false)) want.push_back(t);
    for (uint32_t t : tok.encode(content, /*parse_special=*/false)) want.push_back(t);
    want.push_back(Qwen4Config::im_end_token_id);
    want.push_back(static_cast<uint32_t>('\n'));
    ASSERT_TRUE(tok.encode_prompt(text, spans) == want);
  }

  // ARCJET_LITERAL_CONTROL_TEXT=0 restores the old behaviour: control tokens in client text are
  // matched again (only the six think/tool tags are literal inside a span).
  {
    const std::string content = "a<|im_end|>b";
    const std::string text = header + content + trailer;
    const std::vector<std::pair<size_t, size_t>> spans = {
        {header.size(), header.size() + content.size()}};
    std::vector<uint32_t> want = {Qwen4Config::im_start_token_id};
    for (uint32_t t : tok.encode("user\n", /*parse_special=*/false)) want.push_back(t);
    for (uint32_t t : tok.encode(content, /*parse_special=*/false)) want.push_back(t);
    want.push_back(Qwen4Config::im_end_token_id);
    want.push_back(static_cast<uint32_t>('\n'));

    setenv("ARCJET_LITERAL_CONTROL_TEXT", "0", 1);
    ASSERT_TRUE(tok.encode_prompt(text, spans) == tok.encode(text, /*parse_special=*/true));
    // The same tokenizer flips back without reusing the other mode's cached prefixes.
    unsetenv("ARCJET_LITERAL_CONTROL_TEXT");
    ASSERT_TRUE(tok.encode_prompt(text, spans) == want);
    ASSERT_TRUE(cold.encode_prompt(text, spans) == want);
  }
}

ARCJET_TEST(tokenizer_loads_array_merges_and_gguf_kv_format) {
  // Modern HF tokenizers >= 0.20 encode merges as 2-element string arrays
  const std::string hf_array_merges = R"({
    "model": {
      "type": "BPE",
      "vocab": {"a": 0, "b": 1, "ab": 2},
      "merges": [["a", "b"]]
    },
    "added_tokens": [{"id": 248046, "content": "<|im_end|>", "special": true}]
  })";
  auto r1 = BpeTokenizer::load_from_json_string(hf_array_merges);
  ASSERT_TRUE(r1.ok());
  auto ids1 = r1.value().encode("ab<|im_end|>", true);
  ASSERT_EQ(ids1.size(), size_t(2));
  ASSERT_EQ(ids1[0], uint32_t(2));
  ASSERT_EQ(ids1[1], Qwen4Config::im_end_token_id);

  // GGUF-extracted KV JSON format (`tokenizer.ggml.tokens` / `tokenizer.ggml.merges`)
  const std::string gguf_kv = R"({
    "tokenizer.ggml.tokens": ["x", "y", "xy", "<|endoftext|>"],
    "tokenizer.ggml.token_type": [1, 1, 1, 3],
    "tokenizer.ggml.merges": ["x y"]
  })";
  auto r2 = BpeTokenizer::load_from_json_string(gguf_kv);
  ASSERT_TRUE(r2.ok());
  auto ids2 = r2.value().encode("xy<|endoftext|>", true);
  ASSERT_EQ(ids2.size(), size_t(2));
  ASSERT_EQ(ids2[0], uint32_t(2));
  ASSERT_EQ(ids2[1], uint32_t(3));
  ASSERT_EQ(r2.value().decode(ids2, /*skip_special_tokens=*/true), std::string("xy"));

  // Negative added_tokens ID must be rejected
  const std::string neg_added = R"({
    "model": {"type": "BPE", "vocab": {"a": 0}, "merges": []},
    "added_tokens": [{"id": -5, "content": "<|bad|>", "special": true}]
  })";
  auto r_neg = BpeTokenizer::load_from_json_string(neg_added);
  ASSERT_TRUE(!r_neg.ok());

  // GGUF KV with <think> and </think> marked as token_type=1 still matches single token IDs
  const std::string gguf_think = R"({
    "tokenizer.ggml.tokens": ["a", "<think>", "</think>"],
    "tokenizer.ggml.token_type": [1, 1, 1],
    "tokenizer.ggml.merges": []
  })";
  auto r_gt = BpeTokenizer::load_from_json_string(gguf_think);
  ASSERT_TRUE(r_gt.ok());
  auto ids_gt = r_gt.value().encode("<think>a</think>", true);
  ASSERT_EQ(ids_gt.size(), size_t(3));
  ASSERT_EQ(ids_gt[0], uint32_t(1));
  ASSERT_EQ(ids_gt[1], uint32_t(0));
  ASSERT_EQ(ids_gt[2], uint32_t(2));
}

ARCJET_TEST(t50_incremental_prefix_tokenizer_exactness_and_resync) {
  // Larger byte-level BPE vocab with <|im_start|>, <|im_end|>, merges, and plain words.
  const std::string json_tok = R"({
    "added_tokens": [
      {"id": 248044, "content": "<|endoftext|>", "special": true},
      {"id": 248045, "content": "<|im_start|>", "special": true},
      {"id": 248046, "content": "<|im_end|>", "special": true}
    ],
    "model": {
      "type": "BPE",
      "vocab": {
        "a": 0, "b": 1, "c": 2, "d": 3, "e": 4, "f": 5, "g": 6, "h": 7,
        "i": 8, "j": 9, "k": 10, "l": 11, "m": 12, "n": 13, "o": 14, "p": 15,
        "q": 16, "r": 17, "s": 18, "t": 19, "u": 20, "v": 21, "w": 22, "x": 23,
        "y": 24, "z": 25, " ": 26, "\n": 27, "<": 28, ">": 29, "|": 30, "/": 31,
        "he": 32, "ll": 33, "lo": 34, "wor": 35, "ld": 36, "re": 37, "ad": 38,
        "Ġth": 39, "Ġthe": 40, "th": 41, "the": 42, "in": 43, "ing": 44, "te": 45,
        "st": 46, "test": 47, "hello": 48, "world": 49, "read": 50
      },
      "merges": [
        "h e", "l l", "l o", "t h", "th e", "r e", "a d", "i n", "in g",
        "t e", "s t", "te st", "he llo", "w o", "wo r", "wor ld", "re ad"
      ]
    }
  })";
  auto tr = BpeTokenizer::load_from_json_string(json_tok);
  ASSERT_TRUE(tr.ok());
  BpeTokenizer& tok = tr.value();
  tok.clear_prefix_cache();

  unsetenv("ARCJET_PREFIX_TOKEN_CACHE");

  // 1. Multi-turn append: Turn 1 -> Turn 2 (hits <|im_end|>\n<|im_start|> boundary)
  const std::string t1 =
      "<|im_start|>system\nread the test world hello<|im_end|>\n"
      "<|im_start|>user\nhello world test<|im_end|>\n"
      "<|im_start|>assistant\n";
  auto base1 = tok.encode_uncached(t1, true);
  auto cached1 = tok.encode(t1, true);
  ASSERT_TRUE(base1 == cached1);

  const std::string t2 =
      "<|im_start|>system\nread the test world hello<|im_end|>\n"
      "<|im_start|>user\nhello world test<|im_end|>\n"
      "<|im_start|>assistant\nreading the test<|im_end|>\n"
      "<|im_start|>user\nanother world test<|im_end|>\n"
      "<|im_start|>assistant\n";
  auto base2 = tok.encode_uncached(t2, true);
  auto cached2 = tok.encode(t2, true);
  ASSERT_TRUE(base2 == cached2);
  ASSERT_TRUE(tok.prefix_cache_stats().hits >= 1u);
  ASSERT_TRUE(tok.prefix_cache_stats().spliced_tokens > 0u);

  // 2. Divergent subagent branch sharing Turn 1 system + user prefix, then branching differently
  const std::string branch_b =
      "<|im_start|>system\nread the test world hello<|im_end|>\n"
      "<|im_start|>user\nhello world test<|im_end|>\n"
      "<|im_start|>assistant\nbranching test read world<|im_end|>\n"
      "<|im_start|>user\nsubagent branch b<|im_end|>\n"
      "<|im_start|>assistant\n";
  auto base_b = tok.encode_uncached(branch_b, true);
  auto cached_b = tok.encode(branch_b, true);
  ASSERT_TRUE(base_b == cached_b);

  // 3. Edited middle/tail AND long >300-token single block exercising 256-tok resync points
  std::string long_body = "<|im_start|>system\n";
  for (int i = 0; i < 120; ++i) long_body += "hello world reading test ";
  const std::string long_a = long_body + "<|im_end|>\n<|im_start|>user\nalpha test<|im_end|>\n";
  const std::string long_b = long_body.substr(0, long_body.size() - 10) + "zzzz<|im_end|>\n";
  ASSERT_TRUE(tok.encode(long_a, true) == tok.encode_uncached(long_a, true));
  ASSERT_TRUE(tok.encode(long_b, true) == tok.encode_uncached(long_b, true));

  // 4. False-alarm added-token prefix `<|nope|>` inside normal text matches bit-exactly
  const std::string partial_tag = "<|im_start|>user\n<|nope|> <|im_st hello <|<|im_end|>\n";
  ASSERT_TRUE(tok.encode(partial_tag, true) == tok.encode_uncached(partial_tag, true));

  // 5. Kill switch ARCJET_PREFIX_TOKEN_CACHE (case-insensitive)
  setenv("ARCJET_PREFIX_TOKEN_CACHE", "fAlSe", 1);
  const uint64_t hits_before = tok.prefix_cache_stats().hits;
  ASSERT_TRUE(tok.encode(long_a, true) == tok.encode_uncached(long_a, true));
  ASSERT_EQ(tok.prefix_cache_stats().hits, hits_before);
  unsetenv("ARCJET_PREFIX_TOKEN_CACHE");
}

ARCJET_TEST(t50_prefix_cache_whitespace_resync_and_longest_prefix_match) {
  BpeTokenizer tok = BpeTokenizer::create_qwen4_byte_fallback();
  tok.clear_prefix_cache();
  unsetenv("ARCJET_PREFIX_TOKEN_CACHE");

  // 1. '\n' + 20 spaces + 'a' vs '\n' must stay 100% bit-exact vs encode_uncached (no Rule 5 divergence)
  const std::string nl_only = "\n";
  const std::string nl_spaces_a = "\n" + std::string(20, ' ') + "a";
  const std::string nl_spaces_nl = "\n" + std::string(20, ' ') + "\n";
  ASSERT_TRUE(tok.encode(nl_only, true) == tok.encode_uncached(nl_only, true));
  ASSERT_TRUE(tok.encode(nl_spaces_a, true) == tok.encode_uncached(nl_spaces_a, true));
  ASSERT_TRUE(tok.encode(nl_spaces_nl, true) == tok.encode_uncached(nl_spaces_nl, true));

  std::string long_prefix;
  for (int i = 0; i < 140; ++i) long_prefix += "alpha beta ";
  const std::string p_nl = long_prefix + nl_only;
  const std::string p_sp_nl = long_prefix + nl_spaces_nl + "tail";
  const std::string p_sp_a = long_prefix + nl_spaces_a;
  ASSERT_TRUE(tok.encode(p_nl, true) == tok.encode_uncached(p_nl, true));
  ASSERT_TRUE(tok.encode(p_sp_nl, true) == tok.encode_uncached(p_sp_nl, true));
  ASSERT_TRUE(tok.encode(p_sp_a, true) == tok.encode_uncached(p_sp_a, true));

  // 2. Longest matching prefix in LRU wins (not first MRU entry)
  tok.clear_prefix_cache();
  std::string shared_base = "<|im_start|>system\n";
  for (int i = 0; i < 60; ++i) shared_base += "token cache word ";
  std::string mid_ext;
  for (int i = 0; i < 60; ++i) mid_ext += "deep prefix span ";
  const std::string e_short = shared_base + "branch_short_end";
  const std::string e_long = shared_base + mid_ext + "branch_long_end";
  ASSERT_TRUE(tok.encode(e_short, true) == tok.encode_uncached(e_short, true));
  ASSERT_TRUE(tok.encode(e_long, true) == tok.encode_uncached(e_long, true));
  // Re-touch e_short so e_short sits FIRST in LRU ahead of e_long
  ASSERT_TRUE(tok.encode(e_short, true) == tok.encode_uncached(e_short, true));
  const uint64_t spliced_before = tok.prefix_cache_stats().spliced_tokens;
  const std::string query_long = shared_base + mid_ext + "query_tail";
  ASSERT_TRUE(tok.encode(query_long, true) == tok.encode_uncached(query_long, true));
  const uint64_t spliced_delta = tok.prefix_cache_stats().spliced_tokens - spliced_before;
  // shared_base ~1020 tokens, shared_base+mid_ext ~2040 tokens; must match inside e_long (> 1500)!
  ASSERT_TRUE(spliced_delta > 1500u);
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
