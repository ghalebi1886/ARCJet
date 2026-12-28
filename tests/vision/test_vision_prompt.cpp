#include "test_harness.h"
#include "tokenizer.h"
#include "vision_positions.h"
#include "vision_prompt.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

using arcjet::ErrorCode;
using arcjet::Result;
using arcjet::server::BpeTokenizer;
using namespace arcjet::vision;

namespace {

std::string json_escape(const std::string& in) {
  std::string out = "\"";
  for (unsigned char c : in) {
    if (c == '"') {
      out += "\\\"";
    } else if (c == '\\') {
      out += "\\\\";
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
}

std::string gpt2_byte(uint8_t b) {
  auto direct = [](uint32_t x) {
    return (x >= 33 && x <= 126) || (x >= 161 && x <= 172) || (x >= 174);
  };
  uint32_t cp = b;
  if (!direct(b)) {
    uint32_t idx = 0;
    for (uint32_t x = 0; x < b; ++x) {
      if (!direct(x)) ++idx;
    }
    cp = 256u + idx;
  }
  std::string s;
  if (cp < 0x80u) {
    s.push_back(static_cast<char>(cp));
  } else if (cp < 0x800u) {
    s.push_back(static_cast<char>(0xC0u | (cp >> 6)));
    s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else {
    s.push_back(static_cast<char>(0xE0u | (cp >> 12)));
    s.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  }
  return s;
}

// A minimal HF tokenizer.json with all 256 byte tokens and the Qwen4 vision control
// special tokens, loaded by the project's real BpeTokenizer.
std::string make_qwen4_vision_tokenizer_json() {
  std::string j = R"({"version":"1.0","model":{"type":"BPE","vocab":{)" + std::string();
  for (uint32_t b = 0; b < 256; ++b) {
    if (b > 0) j += ",";
    j += json_escape(gpt2_byte(static_cast<uint8_t>(b))) + ":" + std::to_string(b);
  }
  j += R"(},"merges":[]},"added_tokens":[)";
  struct At {
    uint32_t id;
    const char* content;
  };
  const At ats[] = {
      {248044, "<|endoftext|>"}, {248045, "<|im_start|>"}, {248046, "<|im_end|>"},
      {248053, "<|vision_start|>"}, {248054, "<|vision_end|>"}, {248055, "<|vision_pad|>"},
      {248056, "<|image_pad|>"}, {248057, "<|video_pad|>"},
  };
  bool first = true;
  for (const At& a : ats) {
    if (!first) j += ",";
    first = false;
    j += "{\"id\":" + std::to_string(a.id) + ",\"content\":" + json_escape(a.content) +
         ",\"special\":true}";
  }
  j += "]}";
  return j;
}

BpeTokenizer load_tok() {
  auto r = BpeTokenizer::load_from_json_string(make_qwen4_vision_tokenizer_json());
  if (!r.ok()) throw arcjet_test::AssertionFailure("tokenizer load: " + r.message());
  return std::move(r.value());
}

TokenizeFn tokenizer_fn(const BpeTokenizer& tok) {
  return [&tok](std::string_view text, bool allow_special) {
    return Result<std::vector<uint32_t>>::Ok(tok.encode(text, allow_special));
  };
}

size_t count_id(const std::vector<uint32_t>& toks, uint32_t id) {
  size_t n = 0;
  for (uint32_t t : toks) n += (t == id) ? 1u : 0u;
  return n;
}

bool contains_vision_control(const std::vector<uint32_t>& toks) {
  for (uint32_t t : toks) {
    if (is_vision_control_id(t)) return true;
  }
  return false;
}

bool has_subsequence(const std::vector<uint32_t>& hay, const std::vector<uint32_t>& needle) {
  if (needle.empty()) return true;
  if (needle.size() > hay.size()) return false;
  for (size_t i = 0; i + needle.size() <= hay.size(); ++i) {
    bool ok = true;
    for (size_t k = 0; k < needle.size(); ++k) {
      if (hay[i + k] != needle[k]) {
        ok = false;
        break;
      }
    }
    if (ok) return true;
  }
  return false;
}

MessagePart text_part(const std::string& s, MessagePart::Kind k = MessagePart::Kind::DataText) {
  MessagePart p;
  p.kind = k;
  p.text = s;
  return p;
}

MessagePart image_part(uint32_t gt, uint32_t gh, uint32_t gw, uint64_t digest) {
  MessagePart p;
  p.kind = MessagePart::Kind::Image;
  p.grid = {gt, gh, gw};
  p.digest = digest;
  return p;
}

void expect_invalid(const Result<ExpandedPrompt>& r, const char* what) {
  if (r.ok() || r.error() != ErrorCode::INVALID_ARGUMENT) {
    throw arcjet_test::AssertionFailure(std::string("expected INVALID_ARGUMENT: ") + what);
  }
}

Result<ExpandedPrompt> expand_single(const MessagePart& part, const TokenizeFn& tf) {
  const std::array<MessagePart, 1> one{part};
  return expand_message(one, tf);
}

}  // namespace

ARCJET_TEST(real_tokenizer_keeps_literal_placeholders_as_text) {
  const BpeTokenizer tok = load_tok();
  ASSERT_TRUE(tok.encode("<|image_pad|>", true) == std::vector<uint32_t>({kImageTokenId}));
  const auto as_data = tok.encode("<|image_pad|>", false);
  ASSERT_TRUE(!as_data.empty());
  ASSERT_TRUE(!contains_vision_control(as_data));
  ASSERT_EQ(tok.decode(as_data, false), std::string("<|image_pad|>"));

  const std::string user_text = "look <|image_pad|> and <|vision_start|> here";
  const auto user_toks = tok.encode(user_text, false);
  ASSERT_TRUE(!contains_vision_control(user_toks));
  ASSERT_EQ(tok.decode(user_toks, false), user_text);

  const TokenizeFn tf = tokenizer_fn(tok);
  const std::string scaffold = "<|im_start|>user\n";
  std::vector<MessagePart> parts;
  parts.push_back(text_part(scaffold, MessagePart::Kind::ScaffoldText));
  parts.push_back(text_part(user_text));
  parts.push_back(image_part(1, 4, 6, 0xABCDull));
  parts.push_back(text_part("<|im_end|>\n", MessagePart::Kind::ScaffoldText));

  auto res = expand_message(parts, tf);
  ASSERT_TRUE(res.ok());
  const ExpandedPrompt& out = res.value();
  // Only the Image part's six placeholders; none from the literal user text.
  ASSERT_EQ(count_id(out.tokens, kImageTokenId), 6u);
  ASSERT_EQ(count_id(out.tokens, kVisionStartTokenId), 1u);
  ASSERT_EQ(count_id(out.tokens, kVisionEndTokenId), 1u);
  ASSERT_EQ(out.spans.size(), 1u);
  ASSERT_EQ(out.spans[0].tok_len, 6u);
  ASSERT_EQ(out.spans[0].grid_t, 1u);
  ASSERT_EQ(out.spans[0].grid_h, 4u);
  ASSERT_EQ(out.spans[0].grid_w, 6u);
  ASSERT_EQ(out.spans[0].digest, 0xABCDull);
  const uint32_t begin = out.spans[0].tok_begin;
  ASSERT_TRUE(begin >= 1u);
  ASSERT_EQ(out.tokens[begin - 1u], kVisionStartTokenId);
  for (uint32_t i = 0; i < 6u; ++i) ASSERT_EQ(out.tokens[begin + i], kImageTokenId);
  ASSERT_EQ(out.tokens[begin + 6u], kVisionEndTokenId);
  // User data tokens are present verbatim as ordinary tokens.
  ASSERT_TRUE(has_subsequence(out.tokens, user_toks));
  // The scaffold tags match the special-token ids.
  const auto scaf_toks = tok.encode(scaffold, true);
  ASSERT_TRUE(has_subsequence(out.tokens, scaf_toks));
  ASSERT_EQ(count_id(scaf_toks, 248045u), 1u);

  // A data-only message with the literal characters stays entirely non-control.
  std::vector<MessagePart> data_only = {text_part("x <|image_pad|> y <|video_pad|>")};
  auto d = expand_message(data_only, tf);
  ASSERT_TRUE(d.ok());
  ASSERT_TRUE(!contains_vision_control(d.value().tokens));
  ASSERT_TRUE(d.value().spans.empty());
}

ARCJET_TEST(expand_message_images_and_video_exact_counts) {
  const BpeTokenizer tok = load_tok();
  const TokenizeFn tf = tokenizer_fn(tok);

  std::vector<MessagePart> parts;
  parts.push_back(text_part("a"));
  parts.push_back(image_part(1, 4, 6, 1));
  parts.push_back(text_part("b"));
  parts.push_back(image_part(1, 6, 8, 2));
  MessagePart vid;
  vid.kind = MessagePart::Kind::Video;
  vid.grid = {3, 4, 6};
  vid.timestamps = {0.0, 0.5, 2.5};
  vid.digest = 3;
  parts.push_back(vid);
  parts.push_back(text_part("c"));

  auto res = expand_message(parts, tf);
  ASSERT_TRUE(res.ok());
  const ExpandedPrompt& out = res.value();
  ASSERT_EQ(out.spans.size(), 5u);
  ASSERT_EQ(out.spans[0].tok_begin, tok.encode("a", false).size() + 1u);
  ASSERT_EQ(out.spans[0].tok_len, 6u);
  ASSERT_EQ(out.spans[1].tok_len, 12u);
  for (int p = 0; p < 3; ++p) {
    ASSERT_EQ(out.spans[2 + p].tok_begin, out.spans[2 + p].tok_begin);
    ASSERT_EQ(out.spans[2 + p].tok_len, 6u);
    ASSERT_EQ(out.spans[2 + p].grid_t, 1u);
    ASSERT_EQ(out.spans[2 + p].grid_h, 4u);
    ASSERT_EQ(out.spans[2 + p].grid_w, 6u);
    if (p == 0) {
      ASSERT_EQ(out.spans[2 + p].digest, Digest128{3u});
    } else {
      ASSERT_TRUE(!out.spans[2 + p].digest.is_zero());
      ASSERT_TRUE(out.spans[2 + p].digest != Digest128{3u});
    }
  }
  ASSERT_TRUE(out.spans[3].digest != out.spans[4].digest);

  // Build the expected token stream by hand from the reference layout.
  std::vector<uint32_t> expected;
  auto append = [&](const std::vector<uint32_t>& v) {
    expected.insert(expected.end(), v.begin(), v.end());
  };
  append(tok.encode("a", false));
  expected.push_back(kVisionStartTokenId);
  expected.insert(expected.end(), 6, kImageTokenId);
  expected.push_back(kVisionEndTokenId);
  append(tok.encode("b", false));
  expected.push_back(kVisionStartTokenId);
  expected.insert(expected.end(), 12, kImageTokenId);
  expected.push_back(kVisionEndTokenId);
  const double ts[3] = {0.0, 0.5, 2.5};
  for (int p = 0; p < 3; ++p) {
    append(tok.encode(format_timestamp(ts[p]), false));
    expected.push_back(kVisionStartTokenId);
    expected.insert(expected.end(), 6, kVideoTokenId);
    expected.push_back(kVisionEndTokenId);
  }
  append(tok.encode("c", false));
  ASSERT_TRUE(out.tokens == expected);

  // Spans point at the exact placeholder runs.
  for (size_t si = 0; si < out.spans.size(); ++si) {
    const VisionSpan& s = out.spans[si];
    ASSERT_TRUE(s.tok_begin >= 1u);
    ASSERT_EQ(out.tokens[s.tok_begin - 1u], kVisionStartTokenId);
    const uint32_t pid = si < 2u ? kImageTokenId : kVideoTokenId;
    for (uint32_t i = 0; i < s.tok_len; ++i) ASSERT_EQ(out.tokens[s.tok_begin + i], pid);
    ASSERT_EQ(out.tokens[s.tok_begin + s.tok_len], kVisionEndTokenId);
  }

  auto plan = plan_positions(out.tokens, out.spans, 0u,
                             static_cast<uint32_t>(out.tokens.size()));
  ASSERT_TRUE(plan.ok());
  ASSERT_EQ(plan.value().delta, -3 - 8 - 9);
  ASSERT_TRUE(plan.value().chunk.mode == ChunkMode::Axes);

  ASSERT_EQ(placeholder_count(1, 4, 6), 6u);
  ASSERT_EQ(placeholder_count(3, 4, 6), 18u);
  ASSERT_EQ(video_patch_count(4, 6), 6u);
  ASSERT_EQ(format_timestamp(0.0), std::string("<0.0 seconds>"));
  ASSERT_EQ(format_timestamp(0.5), std::string("<0.5 seconds>"));
  ASSERT_EQ(format_timestamp(2.5), std::string("<2.5 seconds>"));
}

ARCJET_TEST(expand_image_placeholders_counts_and_errors) {
  const BpeTokenizer tok = load_tok();
  const auto data = tok.encode("see <|image_pad|> here", false);
  std::vector<uint32_t> tmpl = data;
  tmpl.push_back(kVisionStartTokenId);
  const uint32_t slot = static_cast<uint32_t>(tmpl.size());
  tmpl.push_back(kImageTokenId);
  tmpl.push_back(kVisionEndTokenId);
  tmpl.push_back(77);

  const MediaGrid grids[1] = {{1, 4, 6}};
  const uint32_t indices[1] = {slot};
  auto res = expand_image_placeholders(tmpl, indices, grids);
  ASSERT_TRUE(res.ok());
  const ExpandedPrompt& out = res.value();
  ASSERT_EQ(count_id(out.tokens, kImageTokenId), 6u);
  ASSERT_EQ(out.spans.size(), 1u);
  ASSERT_EQ(out.spans[0].tok_begin, data.size() + 1u);
  ASSERT_EQ(out.spans[0].tok_len, 6u);
  ASSERT_EQ(out.tokens[out.spans[0].tok_begin - 1u], kVisionStartTokenId);
  ASSERT_EQ(out.tokens[out.spans[0].tok_begin + 6u], kVisionEndTokenId);
  ASSERT_EQ(out.tokens.back(), 77u);
  auto plan = plan_positions(out.tokens, out.spans, 0u,
                             static_cast<uint32_t>(out.tokens.size()));
  ASSERT_TRUE(plan.ok());
  ASSERT_EQ(plan.value().delta, -3);

  // Count mismatches.
  const MediaGrid two_grids[2] = {{1, 4, 6}, {1, 6, 8}};
  expect_invalid(expand_image_placeholders(tmpl, indices, two_grids), "1 placeholder vs 2 grids");
  const MediaGrid zero_grids[1] = {{1, 4, 6}};
  expect_invalid(expand_image_placeholders(tmpl, std::span<const uint32_t>(), zero_grids),
                 "0 placeholders vs 1 grid");
  const uint32_t two_indices[2] = {slot, slot};
  expect_invalid(expand_image_placeholders(tmpl, two_indices, grids), "2 slots vs 1 grid");

  // Bracket mismatches.
  std::vector<uint32_t> no_end = {kVisionStartTokenId, kImageTokenId};
  const uint32_t idx1[1] = {1};
  expect_invalid(expand_image_placeholders(no_end, idx1, grids), "missing vision_end");
  std::vector<uint32_t> no_start = {kImageTokenId, kVisionEndTokenId};
  const uint32_t idx0[1] = {0};
  expect_invalid(expand_image_placeholders(no_start, idx0, grids), "missing vision_start");

  // Index not a placeholder, duplicate, out of range.
  const uint32_t bad_idx[1] = {0};
  expect_invalid(expand_image_placeholders(tmpl, bad_idx, grids), "index not placeholder");
  const uint32_t dup_idx[2] = {slot, slot};
  expect_invalid(expand_image_placeholders(tmpl, dup_idx, zero_grids), "duplicate index");
  const uint32_t oob_idx[1] = {999};
  expect_invalid(expand_image_placeholders(tmpl, oob_idx, grids), "index out of range");

  // Literal user text tokenized with parse_special=true leaves an extra kImageTokenId.
  std::vector<uint32_t> injected = tok.encode("hi <|image_pad|>", true);
  ASSERT_TRUE(count_id(injected, kImageTokenId) == 1u);
  injected.push_back(kVisionStartTokenId);
  const uint32_t real_slot = static_cast<uint32_t>(injected.size());
  injected.push_back(kImageTokenId);
  injected.push_back(kVisionEndTokenId);
  const uint32_t real_idx[1] = {real_slot};
  expect_invalid(expand_image_placeholders(injected, real_idx, grids),
                 "stray placeholder from text never becomes a placeholder");

  // Stray video placeholder is also rejected.
  std::vector<uint32_t> stray_vid = tmpl;
  stray_vid.push_back(kVideoTokenId);
  expect_invalid(expand_image_placeholders(stray_vid, indices, grids), "stray video id");

  // Malformed grid.
  const MediaGrid bad_grid[1] = {{1, 3, 4}};
  expect_invalid(expand_image_placeholders(tmpl, indices, bad_grid), "odd grid");
}

ARCJET_TEST(expand_message_rejects_mismatch_and_injection) {
  std::vector<MessagePart> parts = {text_part("hi")};
  const BpeTokenizer tok = load_tok();
  const TokenizeFn tf = tokenizer_fn(tok);
  auto good = expand_message(parts, tf);
  ASSERT_TRUE(good.ok());

  // A tokenizer that turns data into a control id is rejected, never accepted as a placeholder.
  TokenizeFn hostile = [](std::string_view text, bool allow_special) {
    (void)allow_special;
    if (text.find("<|image_pad|>") != std::string_view::npos) {
      return Result<std::vector<uint32_t>>::Ok(std::vector<uint32_t>{kImageTokenId});
    }
    if (text.find("<|vision_start|>") != std::string_view::npos) {
      return Result<std::vector<uint32_t>>::Ok(std::vector<uint32_t>{kVisionStartTokenId});
    }
    return Result<std::vector<uint32_t>>::Ok(std::vector<uint32_t>{100});
  };
  {
    std::vector<MessagePart> p = {text_part("x <|image_pad|>")};
    expect_invalid(expand_message(p, hostile), "hostile data image_pad");
  }
  {
    std::vector<MessagePart> p = {text_part("x <|vision_start|>")};
    expect_invalid(expand_message(p, hostile), "hostile data vision_start");
  }
  {
    std::vector<MessagePart> p = {
        text_part("<|vision_start|>", MessagePart::Kind::ScaffoldText)};
    expect_invalid(expand_message(p, hostile), "hostile scaffold control");
  }
  {
    TokenizeFn failing = [](std::string_view, bool) {
      return Result<std::vector<uint32_t>>::Err(ErrorCode::INVALID_ARGUMENT, "bad text");
    };
    expect_invalid(expand_message(parts, failing), "tokenizer error");
  }

  // Video timestamp count mismatch.
  {
    MessagePart vid;
    vid.kind = MessagePart::Kind::Video;
    vid.grid = {3, 4, 6};
    vid.timestamps = {0.0, 1.0};
    expect_invalid(expand_single(vid, tf), "video timestamps short");
    vid.timestamps.clear();
    expect_invalid(expand_single(vid, tf), "video timestamps empty");
    vid.timestamps = {0.0, 1.0, std::numeric_limits<double>::quiet_NaN()};
    expect_invalid(expand_single(vid, tf), "video timestamp NaN");
  }
  // Image with timestamps.
  {
    auto im = image_part(1, 4, 6, 0);
    im.timestamps = {0.5};
    expect_invalid(expand_single(im, tf), "image timestamps");
  }
  // Malformed grids.
  {
    expect_invalid(expand_single(image_part(1, 3, 4, 0), tf), "odd grid_h");
    expect_invalid(expand_single(image_part(1, 4, 0, 0), tf), "zero grid_w");
    expect_invalid(expand_single(image_part(0, 4, 6, 0), tf), "zero grid_t");
    MessagePart vid;
    vid.kind = MessagePart::Kind::Video;
    vid.grid = {1, 3, 4};
    vid.timestamps = {0.0};
    expect_invalid(expand_single(vid, tf), "odd video grid");
  }
}

ARCJET_TEST(legacy_helpers) {
  std::vector<uint32_t> t = {1, kImageTokenId, 2};
  expand_image_placeholder(t, 1, 4);
  ASSERT_TRUE(t == std::vector<uint32_t>({1, kImageTokenId, kImageTokenId, kImageTokenId,
                                          kImageTokenId, 2}));
  std::vector<uint32_t> t2 = {1, 2, kImageTokenId};
  expand_image_placeholder(t2, 0, 3);  // not an image token: unchanged
  ASSERT_TRUE(t2 == std::vector<uint32_t>({1, 2, kImageTokenId}));

  std::vector<uint32_t> t3 = {9};
  append_video_patch(t3, {10, 11}, 3);
  ASSERT_TRUE(t3 ==
              std::vector<uint32_t>({9, 10, 11, kVisionStartTokenId, kVideoTokenId, kVideoTokenId,
                                    kVideoTokenId, kVisionEndTokenId}));
}

ARCJET_TEST(video_patch_digests_and_salting) {
  const BpeTokenizer tok = load_tok();
  const TokenizeFn tf = tokenizer_fn(tok);

  // 1. Explicit patch_digests populates each temporal patch's VisionSpan::digest verbatim.
  {
    MessagePart vid;
    vid.kind = MessagePart::Kind::Video;
    vid.grid = {3, 4, 6};
    vid.timestamps = {0.0, 1.0, 2.0};
    vid.digest = Digest128{0xDEADull, 0xBEEFull};  // overridden by patch_digests
    vid.patch_digests = {
        Digest128{0x1111111111111111ull, 0xaaaaaaaaaaaaaaaaull},
        Digest128{0x2222222222222222ull, 0xbbbbbbbbbbbbbbbbull},
        Digest128{0x3333333333333333ull, 0xccccccccccccccccull},
    };
    auto res = expand_single(vid, tf);
    ASSERT_TRUE(res.ok());
    ASSERT_EQ(res.value().spans.size(), size_t{3});
    for (size_t p = 0; p < 3; ++p) {
      ASSERT_EQ(res.value().spans[p].digest, vid.patch_digests[p]);
    }
  }

  // 2. patch_digests size mismatch or non-empty on Image returns INVALID_ARGUMENT.
  {
    MessagePart vid;
    vid.kind = MessagePart::Kind::Video;
    vid.grid = {3, 4, 6};
    vid.timestamps = {0.0, 1.0, 2.0};
    vid.patch_digests = {Digest128{1u, 2u}, Digest128{3u, 4u}};  // too short
    expect_invalid(expand_single(vid, tf), "patch_digests shorter than grid_t");

    vid.patch_digests = {Digest128{1u, 2u}, Digest128{3u, 4u}, Digest128{5u, 6u},
                         Digest128{7u, 8u}};  // too long
    expect_invalid(expand_single(vid, tf), "patch_digests longer than grid_t");

    MessagePart img = image_part(1, 4, 6, 0x99u);
    img.patch_digests = {Digest128{1u, 2u}};
    expect_invalid(expand_single(img, tf), "image part must not carry patch_digests");
  }

  // 3. When only part.digest is set (non-zero), p==0 keeps part.digest and p>0 gets distinct
  // deterministic salted digests.
  {
    MessagePart vid;
    vid.kind = MessagePart::Kind::Video;
    vid.grid = {4, 4, 6};
    vid.timestamps = {0.0, 0.5, 1.0, 1.5};
    vid.digest = Digest128{0x123456789abcdef0ull, 0xfedcba9876543210ull};
    auto res1 = expand_single(vid, tf);
    auto res2 = expand_single(vid, tf);
    ASSERT_TRUE(res1.ok());
    ASSERT_TRUE(res2.ok());
    const auto& spans = res1.value().spans;
    ASSERT_EQ(spans.size(), size_t{4});
    ASSERT_EQ(spans[0].digest, vid.digest);
    for (size_t i = 0; i < spans.size(); ++i) {
      ASSERT_EQ(spans[i].digest, res2.value().spans[i].digest);  // deterministic
      for (size_t j = i + 1; j < spans.size(); ++j) {
        ASSERT_TRUE(spans[i].digest != spans[j].digest);  // all pairwise distinct
      }
    }
  }

  // 4. grid_t == 1 with non-zero part.digest stays equal to part.digest.
  {
    MessagePart vid;
    vid.kind = MessagePart::Kind::Video;
    vid.grid = {1, 4, 6};
    vid.timestamps = {0.5};
    vid.digest = Digest128{0x5555ull, 0x6666ull};
    auto res = expand_single(vid, tf);
    ASSERT_TRUE(res.ok());
    ASSERT_EQ(res.value().spans.size(), size_t{1});
    ASSERT_EQ(res.value().spans[0].digest, vid.digest);
  }

  // 5. When part.digest is zero and patch_digests is empty, all spans keep Digest128{}.
  {
    MessagePart vid;
    vid.kind = MessagePart::Kind::Video;
    vid.grid = {3, 4, 6};
    vid.timestamps = {0.0, 1.0, 2.0};
    auto res = expand_single(vid, tf);
    ASSERT_TRUE(res.ok());
    ASSERT_EQ(res.value().spans.size(), size_t{3});
    for (size_t p = 0; p < 3; ++p) {
      ASSERT_TRUE(res.value().spans[p].digest.is_zero());
    }
  }
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
