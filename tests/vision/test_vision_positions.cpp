#include "test_harness.h"
#include "vision_positions.h"
#include "vision_prompt.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using arcjet::ErrorCode;
using namespace arcjet::vision;

namespace {

struct GoldenCase {
  std::string name;
  uint32_t prompt_len = 0;
  std::vector<VisionSpan> spans;
  std::vector<uint32_t> tokens;
  std::vector<Pos3> pos3;
  int32_t delta = 0;
};

std::vector<GoldenCase> load_golden() {
  const std::string path = std::string(ARCJET_VISION_FIXTURES) + "/positions_golden.txt";
  std::ifstream in(path);
  ASSERT_TRUE(in.is_open());
  std::vector<GoldenCase> cases;
  std::string line;
  GoldenCase* cur = nullptr;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream ss(line);
    std::string key;
    ss >> key;
    if (key == "CASE") {
      cases.push_back({});
      cur = &cases.back();
      ss >> cur->name;
    } else if (key == "PROMPT_LEN") {
      ASSERT_TRUE(cur != nullptr);
      ss >> cur->prompt_len;
    } else if (key == "SPANS") {
      ASSERT_TRUE(cur != nullptr);
      uint32_t n = 0;
      ss >> n;
      for (uint32_t i = 0; i < n; ++i) {
        VisionSpan s{};
        ASSERT_TRUE(static_cast<bool>(std::getline(in, line)));
        std::istringstream ls(line);
        ls >> s.tok_begin >> s.tok_len >> s.grid_t >> s.grid_h >> s.grid_w;
        cur->spans.push_back(s);
      }
    } else if (key == "TOKENS") {
      ASSERT_TRUE(cur != nullptr);
      uint32_t n = 0;
      ss >> n;
      ASSERT_TRUE(static_cast<bool>(std::getline(in, line)));
      std::istringstream ls(line);
      cur->tokens.resize(n);
      for (uint32_t i = 0; i < n; ++i) ls >> cur->tokens[i];
    } else if (key == "POS3") {
      ASSERT_TRUE(cur != nullptr);
      uint32_t n = 0;
      ss >> n;
      for (uint32_t i = 0; i < n; ++i) {
        ASSERT_TRUE(static_cast<bool>(std::getline(in, line)));
        std::istringstream ls(line);
        Pos3 p{};
        ls >> p.t >> p.h >> p.w;
        cur->pos3.push_back(p);
      }
    } else if (key == "DELTA") {
      ASSERT_TRUE(cur != nullptr);
      ss >> cur->delta;
    } else if (key == "END") {
      cur = nullptr;
    }
  }
  return cases;
}

bool window_overlaps(const std::vector<VisionSpan>& spans, uint32_t pos0, uint32_t len) {
  if (len == 0) return false;
  for (const auto& s : spans) {
    if (s.tok_begin < pos0 + len && pos0 < s.tok_begin + s.tok_len) return true;
  }
  return false;
}

int32_t prefix_offset(const std::vector<VisionSpan>& spans, uint32_t pos0) {
  int32_t off = 0;
  for (const auto& s : spans) {
    if (s.tok_begin + s.tok_len <= pos0) off += span_offset(s);
  }
  return off;
}

void expect_pos3(const Pos3& got, const Pos3& want, const char* what) {
  if (got.t != want.t || got.h != want.h || got.w != want.w) {
    std::ostringstream oss;
    oss << what << ": got (" << got.t << "," << got.h << "," << got.w << ") want ("
        << want.t << "," << want.h << "," << want.w << ")";
    throw arcjet_test::AssertionFailure(oss.str());
  }
}

struct Prompt200 {
  std::vector<uint32_t> tokens;
  std::vector<VisionSpan> spans;
};

Prompt200 make_prompt_200() {
  Prompt200 p;
  auto add_text = [&](uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) p.tokens.push_back(500u + static_cast<uint32_t>(p.tokens.size()));
  };
  auto add_media = [&](uint32_t grid_t, uint32_t grid_h, uint32_t grid_w, uint32_t placeholder,
                       uint32_t pre_text, uint64_t digest) {
    add_text(pre_text);
    p.tokens.push_back(kVisionStartTokenId);
    VisionSpan s{};
    s.tok_begin = static_cast<uint32_t>(p.tokens.size());
    s.tok_len = placeholder_count(grid_t, grid_h, grid_w);
    s.grid_t = grid_t;
    s.grid_h = grid_h;
    s.grid_w = grid_w;
    s.digest = digest;
    p.tokens.insert(p.tokens.end(), s.tok_len, placeholder);
    p.spans.push_back(s);
    p.tokens.push_back(kVisionEndTokenId);
  };
  add_text(20);
  add_media(1, 4, 6, kImageTokenId, 0, 11);  // 8 tokens bracket + 6 media
  add_text(20);
  add_media(1, 6, 8, kImageTokenId, 0, 12);
  add_text(18);
  // video, 3 temporal patches with two timestamp text tokens before each patch
  for (uint32_t patch = 0; patch < 3; ++patch) {
    add_text(2);
    p.tokens.push_back(kVisionStartTokenId);
    VisionSpan s{};
    s.tok_begin = static_cast<uint32_t>(p.tokens.size());
    s.tok_len = 6;
    s.grid_t = 1;
    s.grid_h = 4;
    s.grid_w = 6;
    s.digest = 20 + patch;
    p.tokens.insert(p.tokens.end(), 6, kVideoTokenId);
    p.spans.push_back(s);
    p.tokens.push_back(kVisionEndTokenId);
  }
  add_text(90);
  ASSERT_TRUE(p.tokens.size() == 200);
  return p;
}

}  // namespace

ARCJET_TEST(golden_cases_match_transformers) {
  const auto cases = load_golden();
  ASSERT_EQ(cases.size(), 5u);
  std::vector<std::string> names;
  for (const auto& c : cases) names.push_back(c.name);
  bool seen[5] = {false, false, false, false, false};
  const char* required[5] = {"one_image", "two_images_text_between", "image_first", "image_last",
                             "video_3_patches"};
  for (const auto& name : names) {
    for (int k = 0; k < 5; ++k) {
      if (name == required[k]) seen[k] = true;
    }
  }
  for (int k = 0; k < 5; ++k) ASSERT_TRUE(seen[k]);

  for (const auto& c : cases) {
    ASSERT_EQ(c.tokens.size(), c.prompt_len);
    ASSERT_EQ(c.pos3.size(), c.tokens.size());
    auto res = plan_positions(c.tokens, c.spans, 0u, c.prompt_len);
    ASSERT_TRUE(res.ok());
    const PositionPlan& plan = res.value();
    ASSERT_EQ(plan.pos3.size(), c.pos3.size());
    for (size_t i = 0; i < c.pos3.size(); ++i) expect_pos3(plan.pos3[i], c.pos3[i], c.name.c_str());
    ASSERT_EQ(plan.delta, c.delta);
    ASSERT_EQ(static_cast<int>(plan.chunk.mode), static_cast<int>(ChunkMode::Axes));
    ASSERT_EQ(plan.chunk.offset, 0);
    ASSERT_TRUE(plan.pooled_key_rule == PooledKeyRule::FirstTokenAxes);
    ASSERT_EQ(plan.tok_begin, 0u);
    ASSERT_EQ(plan.tok_count, c.prompt_len);

    // Default arguments: whole prompt with inferred prompt_len.
    auto whole = plan_positions(c.tokens, c.spans);
    ASSERT_TRUE(whole.ok());
    ASSERT_EQ(whole.value().delta, c.delta);
    ASSERT_EQ(whole.value().pos3.size(), c.pos3.size());
    for (size_t i = 0; i < c.pos3.size(); ++i) {
      expect_pos3(whole.value().pos3[i], c.pos3[i], c.name.c_str());
    }
  }
}

ARCJET_TEST(golden_cases_chunked_match_whole) {
  const auto cases = load_golden();
  for (const auto& c : cases) {
    auto whole = plan_positions(c.tokens, c.spans);
    ASSERT_TRUE(whole.ok());
    for (uint32_t cut = 1; cut < c.prompt_len; ++cut) {
      auto left = plan_positions(std::span<const uint32_t>(c.tokens).first(cut), c.spans, 0u,
                                 c.prompt_len);
      auto right = plan_positions(std::span<const uint32_t>(c.tokens).subspan(cut), c.spans, cut,
                                  c.prompt_len);
      ASSERT_TRUE(left.ok());
      ASSERT_TRUE(right.ok());
      ASSERT_EQ(left.value().delta, c.delta);
      ASSERT_EQ(right.value().delta, c.delta);
      ASSERT_EQ(left.value().pos3.size(), cut);
      ASSERT_EQ(right.value().pos3.size(), c.prompt_len - cut);
      for (uint32_t i = 0; i < cut; ++i) {
        expect_pos3(left.value().pos3[i], whole.value().pos3[i], "left");
      }
      for (uint32_t i = 0; i < c.prompt_len - cut; ++i) {
        expect_pos3(right.value().pos3[i], whole.value().pos3[cut + i], "right");
      }
      const ChunkMode left_mode = window_overlaps(c.spans, 0, cut)
                                      ? ChunkMode::Axes
                                      : (prefix_offset(c.spans, 0) == 0 ? ChunkMode::Legacy
                                                                        : ChunkMode::Offset);
      const ChunkMode right_mode =
          window_overlaps(c.spans, cut, c.prompt_len - cut)
              ? ChunkMode::Axes
              : (prefix_offset(c.spans, cut) == 0 ? ChunkMode::Legacy : ChunkMode::Offset);
      ASSERT_TRUE(left.value().chunk.mode == left_mode);
      ASSERT_TRUE(right.value().chunk.mode == right_mode);
    }
  }
}

ARCJET_TEST(every_chunk_split_of_200_token_prompt_matches_whole) {
  const Prompt200 p = make_prompt_200();
  auto whole = plan_positions(p.tokens, p.spans, 0u, 200u);
  ASSERT_TRUE(whole.ok());
  const PositionPlan& w = whole.value();
  ASSERT_EQ(w.pos3.size(), 200u);
  ASSERT_EQ(w.delta, -20);  // -3 (2x3) + -8 (3x4) + 3 * -3 (3 video patches)
  ASSERT_TRUE(w.chunk.mode == ChunkMode::Axes);

  // All two-way splits.
  for (uint32_t cut = 1; cut < 200; ++cut) {
    auto left = plan_positions(std::span<const uint32_t>(p.tokens).first(cut), p.spans, 0u, 200u);
    auto right = plan_positions(std::span<const uint32_t>(p.tokens).subspan(cut), p.spans, cut, 200u);
    ASSERT_TRUE(left.ok());
    ASSERT_TRUE(right.ok());
    ASSERT_EQ(left.value().delta, w.delta);
    ASSERT_EQ(right.value().delta, w.delta);
    ASSERT_EQ(left.value().pos3.size(), cut);
    ASSERT_EQ(right.value().pos3.size(), 200u - cut);
    for (uint32_t i = 0; i < cut; ++i) expect_pos3(left.value().pos3[i], w.pos3[i], "two-way L");
    for (uint32_t i = 0; i < 200u - cut; ++i) {
      expect_pos3(right.value().pos3[i], w.pos3[cut + i], "two-way R");
    }
    if (cut <= 20) {
      ASSERT_TRUE(left.value().chunk.mode == ChunkMode::Legacy);
    }
    if (cut >= 110) {
      ASSERT_TRUE(right.value().chunk.mode == ChunkMode::Offset);
      ASSERT_EQ(right.value().chunk.offset, -20);
    }
  }

  // Fixed chunk sizes from 1 to 200 (includes one-token chunks and the whole prompt).
  for (uint32_t step = 1; step <= 200; ++step) {
    std::vector<Pos3> joined;
    joined.reserve(200);
    for (uint32_t off = 0; off < 200; off += step) {
      const uint32_t len = std::min(step, 200u - off);
      auto chunk = plan_positions(std::span<const uint32_t>(p.tokens).subspan(off, len), p.spans,
                                  off, 200u);
      ASSERT_TRUE(chunk.ok());
      ASSERT_EQ(chunk.value().delta, w.delta);
      ASSERT_EQ(chunk.value().pos3.size(), len);
      ASSERT_EQ(chunk.value().tok_begin, off);
      const bool overlaps = window_overlaps(p.spans, off, len);
      const int32_t pref = prefix_offset(p.spans, off);
      if (overlaps) {
        ASSERT_TRUE(chunk.value().chunk.mode == ChunkMode::Axes);
        ASSERT_EQ(chunk.value().chunk.offset, pref);
      } else {
        const ChunkMode want = pref == 0 ? ChunkMode::Legacy : ChunkMode::Offset;
        ASSERT_TRUE(chunk.value().chunk.mode == want);
        ASSERT_EQ(chunk.value().chunk.offset, pref);
      }
      for (const Pos3& q : chunk.value().pos3) joined.push_back(q);
    }
    ASSERT_EQ(joined.size(), 200u);
    for (uint32_t i = 0; i < 200; ++i) expect_pos3(joined[i], w.pos3[i], "fixed-size join");
  }

  // Windows starting inside an image, and spanning image into text.
  auto inside = plan_positions(std::span<const uint32_t>(p.tokens).subspan(23, 12), p.spans, 23u,
                               200u);
  ASSERT_TRUE(inside.ok());
  ASSERT_TRUE(inside.value().chunk.mode == ChunkMode::Axes);
  ASSERT_EQ(inside.value().chunk.offset, 0);
  for (uint32_t i = 0; i < 12; ++i) expect_pos3(inside.value().pos3[i], w.pos3[23 + i], "inside");

  // Chunk plan boundaries on the 200-token prompt.
  auto before = plan_positions(std::span<const uint32_t>(p.tokens).first(20), p.spans, 0u, 200u);
  ASSERT_TRUE(before.ok());
  ASSERT_TRUE(before.value().chunk.mode == ChunkMode::Legacy);
  ASSERT_EQ(before.value().chunk.offset, 0);
  auto between = plan_positions(std::span<const uint32_t>(p.tokens).subspan(28, 20), p.spans, 28u,
                                200u);
  ASSERT_TRUE(between.ok());
  ASSERT_TRUE(between.value().chunk.mode == ChunkMode::Offset);
  ASSERT_EQ(between.value().chunk.offset, -3);
}

ARCJET_TEST(text_only_plans_are_legacy) {
  const std::vector<uint32_t> tokens = {100, 101, 102, kVisionStartTokenId, kVisionEndTokenId, 7};
  auto whole = plan_positions(tokens, {});
  ASSERT_TRUE(whole.ok());
  ASSERT_TRUE(whole.value().chunk.mode == ChunkMode::Legacy);
  ASSERT_EQ(whole.value().chunk.offset, 0);
  ASSERT_EQ(whole.value().delta, 0);
  ASSERT_EQ(whole.value().pos3.size(), tokens.size());
  for (size_t i = 0; i < tokens.size(); ++i) {
    expect_pos3(whole.value().pos3[i], Pos3{static_cast<int32_t>(i), static_cast<int32_t>(i),
                                            static_cast<int32_t>(i)},
                "text-only");
  }
  auto window = plan_positions(std::span<const uint32_t>(tokens).subspan(2, 3), {}, 2u,
                               static_cast<uint32_t>(tokens.size()));
  ASSERT_TRUE(window.ok());
  ASSERT_TRUE(window.value().chunk.mode == ChunkMode::Legacy);
  ASSERT_EQ(window.value().delta, 0);
  expect_pos3(window.value().pos3[0], Pos3{2, 2, 2}, "text window");
  expect_pos3(window.value().pos3[2], Pos3{4, 4, 4}, "text window");

  // Empty prompt.
  auto empty = plan_positions(std::span<const uint32_t>(), {});
  ASSERT_TRUE(empty.ok());
  ASSERT_TRUE(empty.value().chunk.mode == ChunkMode::Legacy);
  ASSERT_EQ(empty.value().pos3.size(), 0u);
  ASSERT_EQ(empty.value().delta, 0);
}

ARCJET_TEST(rejects_malformed_spans_and_token_mismatch) {
  auto expect_err = [](arcjet::Result<PositionPlan> r, const char* what) {
    if (r.ok() || r.error() != ErrorCode::INVALID_ARGUMENT) {
      throw arcjet_test::AssertionFailure(std::string("expected INVALID_ARGUMENT: ") + what);
    }
  };
  const uint32_t I = kImageTokenId;
  // grid_h odd
  {
    std::vector<uint32_t> t = {I, I, I, I, I, I};
    std::vector<VisionSpan> s = {{0, 6, 1, 3, 4, 0}};
    expect_err(plan_positions(t, s), "odd grid_h");
  }
  // zero grid
  {
    std::vector<uint32_t> t(6, I);
    std::vector<VisionSpan> s = {{0, 6, 1, 0, 4, 0}};
    expect_err(plan_positions(t, s), "zero grid_h");
  }
  // grid_t zero
  {
    std::vector<VisionSpan> s = {{0, 0, 0, 4, 6, 0}};
    expect_err(plan_positions(std::span<const uint32_t>(), s), "zero grid_t");
  }
  // tok_len mismatch
  {
    std::vector<uint32_t> t(5, I);
    std::vector<VisionSpan> s = {{0, 5, 1, 4, 6, 0}};
    expect_err(plan_positions(t, s), "tok_len mismatch");
  }
  // overlapping and unsorted spans
  {
    std::vector<uint32_t> t(12, I);
    std::vector<VisionSpan> s = {{0, 6, 1, 4, 6, 0}, {4, 6, 1, 4, 6, 0}};
    expect_err(plan_positions(t, s), "overlap");
    std::vector<VisionSpan> r = {{6, 6, 1, 4, 6, 0}, {0, 6, 1, 4, 6, 0}};
    expect_err(plan_positions(t, r), "unsorted");
  }
  // span outside prompt
  {
    std::vector<uint32_t> t(6, I);
    std::vector<VisionSpan> s = {{2, 6, 1, 4, 6, 0}};
    expect_err(plan_positions(t, s), "span past prompt");
  }
  // text token inside span
  {
    std::vector<uint32_t> t = {I, I, 42, I, I, I};
    std::vector<VisionSpan> s = {{0, 6, 1, 4, 6, 0}};
    expect_err(plan_positions(t, s), "text in span");
  }
  // placeholder token outside span
  {
    std::vector<uint32_t> t = {100, I, 101, 102, 103, 104};
    std::vector<VisionSpan> s = {{3, 6, 1, 4, 6, 0}};
    expect_err(plan_positions(t, s), "placeholder outside span");
  }
  // placeholder left in text after an image span
  {
    std::vector<uint32_t> t = {I, I, I, I, I, I, 100, kVideoTokenId};
    std::vector<VisionSpan> s = {{0, 6, 1, 4, 6, 0}};
    expect_err(plan_positions(t, s), "stray video placeholder");
  }
  // window past prompt_len
  {
    std::vector<uint32_t> t(4, 100);
    auto r = plan_positions(t, {}, 3u, 5u);
    expect_err(r, "window past prompt_len");
  }
}

ARCJET_TEST(pooled_key_rule_uses_first_token_axes) {
  const Prompt200 p = make_prompt_200();
  auto whole = plan_positions(p.tokens, p.spans, 0u, 200u);
  ASSERT_TRUE(whole.ok());
  const PositionPlan& plan = whole.value();

  // Image A: span tok_begin=21 (VS at 20), grid 1x4x6 -> merged 2x3.
  // Row 21 is (t=21,h=21,w=21); row 24 is (21,22,21); row 25 is (21,22,22).
  const uint32_t row0 = 21;
  expect_pos3(plan.pos3[row0], Pos3{21, 21, 21}, "row0");
  expect_pos3(plan.pos3[row0 + 3], Pos3{21, 22, 21}, "row3");
  expect_pos3(plan.pos3[row0 + 4], Pos3{21, 22, 22}, "row4");

  PooledKeyPosition k_in =
      pooled_key_position(plan, p.spans, row0 + 3, PooledKeyRule::FirstTokenAxes);
  ASSERT_TRUE(k_in.rotate);
  expect_pos3(k_in.pos, plan.pos3[row0 + 3], "pooled first token inside image");

  // Block whose first token is text right after the image.
  const uint32_t after = 28;  // first text token after VE at 27 (position 24)
  expect_pos3(plan.pos3[after], Pos3{25, 25, 25}, "text after image A");
  PooledKeyPosition k_after = plan.pooled_key(after, false);
  ASSERT_TRUE(k_after.rotate);
  expect_pos3(k_after.pos, plan.pos3[after], "pooled first token after image");

  // Second image B: begin 49, grid 1x6x8 -> merged 3x4. Row 52 is image index 3 -> (46,46,49).
  const uint32_t b = 49;
  expect_pos3(plan.pos3[b + 3], Pos3{46, 46, 49}, "image B row3");
  PooledKeyPosition k_b =
      pooled_key_position(plan, p.spans, b + 3, PooledKeyRule::FirstTokenAxes);
  ASSERT_TRUE(k_b.rotate);
  expect_pos3(k_b.pos, Pos3{46, 46, 49}, "pooled image B");

  // RowIndex rule: row index inside span, text position (with offset) outside.
  PooledKeyPosition r_in =
      pooled_key_position(plan, p.spans, row0 + 3, PooledKeyRule::RowIndex);
  ASSERT_TRUE(r_in.rotate);
  expect_pos3(r_in.pos, Pos3{24, 24, 24}, "row index inside image");
  PooledKeyPosition r_out = pooled_key_position(plan, p.spans, after, PooledKeyRule::RowIndex);
  ASSERT_TRUE(r_out.rotate);
  expect_pos3(r_out.pos, plan.pos3[after], "row index text after image");

  // UnrotatedInSpan: no rotation inside a span, normal outside.
  PooledKeyPosition u_in =
      pooled_key_position(plan, p.spans, row0 + 3, PooledKeyRule::UnrotatedInSpan);
  ASSERT_TRUE(!u_in.rotate);
  PooledKeyPosition u_out =
      pooled_key_position(plan, p.spans, after, PooledKeyRule::UnrotatedInSpan);
  ASSERT_TRUE(u_out.rotate);
  expect_pos3(u_out.pos, plan.pos3[after], "unrotated outside span");

  // Out of range is safely unrotated.
  PooledKeyPosition oob = pooled_key_position(plan, 9999u, false);
  ASSERT_TRUE(!oob.rotate);
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
