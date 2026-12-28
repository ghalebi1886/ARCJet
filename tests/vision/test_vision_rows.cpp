#include "test_harness.h"
#include "vision_prompt.h"
#include "vision_rows.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using arcjet::ErrorCode;
using namespace arcjet::vision;

namespace {

constexpr uint32_t kKpool = 4u;
constexpr uint32_t kText = 100u;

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

/// Rows whose first float identifies (span, row) and whose second float is the row index inside
/// the span, so a wrong source row or a wrong destination row is visible in the result.
std::shared_ptr<const std::vector<float>> make_rows(const std::vector<VisionSpan>& spans) {
  auto rows = std::make_shared<std::vector<float>>();
  for (size_t s = 0; s < spans.size(); ++s) {
    for (uint32_t r = 0; r < spans[s].tok_len; ++r) {
      rows->resize(rows->size() + kHiddenSize, 0.0f);
      (*rows)[rows->size() - kHiddenSize] = 1000.0f * static_cast<float>(s + 1) + 0.5f;
      (*rows)[rows->size() - kHiddenSize + 1] = static_cast<float>(r);
    }
  }
  return rows;
}

VisionSpan make_span(uint32_t tok_begin, uint32_t grid_h, uint32_t grid_w) {
  VisionSpan s{};
  s.tok_begin = tok_begin;
  s.grid_t = 1u;
  s.grid_h = grid_h;
  s.grid_w = grid_w;
  s.tok_len = placeholder_count(1u, grid_h, grid_w);
  return s;
}

/// What the engine's tok_emb buffer holds after a chunk: the embedding lookup is stood in for by
/// the token id in column 0, then the image rows are written over the placeholder rows exactly as
/// the engine writes them (same RowCopy list, same source pointer).
struct ChunkRun {
  std::vector<float> tok_emb;       // [rows * kHiddenSize]
  std::vector<uint32_t> pos3;       // concatenated, 3 per token
  std::vector<uint32_t> pool_pos3;  // per completed pool block, 3 per pool
  std::vector<uint32_t> pool_ids;   // absolute pool block ids
  bool any_non_legacy = false;
  uint32_t copies = 0;
};

ChunkRun apply_window(const VisionInput& in, const std::vector<uint32_t>& tokens, uint32_t pos0,
                      uint32_t prompt_len) {
  ChunkRun run;
  const uint32_t T = static_cast<uint32_t>(tokens.size());
  run.tok_emb.assign(static_cast<size_t>(T) * kHiddenSize, 0.0f);
  for (uint32_t i = 0; i < T; ++i) run.tok_emb[static_cast<size_t>(i) * kHiddenSize] = static_cast<float>(tokens[i]);
  auto pr = plan_chunk(in, tokens, pos0, prompt_len, kKpool);
  if (!pr.ok()) {
    ::arcjet_test::fail(__FILE__, __LINE__, "plan_chunk failed: " + pr.message());
  }
  const ChunkVision& cv = pr.value();
  if (cv.mode != ChunkMode::Legacy) run.any_non_legacy = true;
  for (const RowCopy& c : cv.copies) {
    const float* src = copy_source(in, c);
    ASSERT_TRUE(src != nullptr);
    std::memcpy(run.tok_emb.data() + static_cast<size_t>(c.dst_row) * kHiddenSize, src,
                static_cast<size_t>(c.rows) * kHiddenSize * sizeof(float));
    run.copies += c.rows;
  }
  run.pos3.insert(run.pos3.end(), cv.pos3.begin(), cv.pos3.end());
  for (uint32_t b = cv.pool_lo; b < cv.pool_hi; ++b) {
    const size_t j = b - cv.pool_lo;
    run.pool_ids.push_back(b);
    run.pool_pos3.push_back(cv.pool_pos3[3u * j + 0u]);
    run.pool_pos3.push_back(cv.pool_pos3[3u * j + 1u]);
    run.pool_pos3.push_back(cv.pool_pos3[3u * j + 2u]);
  }
  return run;
}

void append_run(ChunkRun& dst, const ChunkRun& src) {
  dst.tok_emb.insert(dst.tok_emb.end(), src.tok_emb.begin(), src.tok_emb.end());
  dst.pos3.insert(dst.pos3.end(), src.pos3.begin(), src.pos3.end());
  dst.pool_pos3.insert(dst.pool_pos3.end(), src.pool_pos3.begin(), src.pool_pos3.end());
  dst.pool_ids.insert(dst.pool_ids.end(), src.pool_ids.begin(), src.pool_ids.end());
  dst.any_non_legacy = dst.any_non_legacy || src.any_non_legacy;
  dst.copies += src.copies;
}

std::vector<uint32_t> build_tokens(const std::vector<VisionSpan>& spans, uint32_t prompt_len) {
  std::vector<uint32_t> tokens(prompt_len, kText);
  for (const VisionSpan& s : spans) {
    for (uint32_t i = 0; i < s.tok_len; ++i) tokens[s.tok_begin + i] = kImageTokenId;
  }
  return tokens;
}

VisionInput make_input(const std::vector<VisionSpan>& spans) {
  VisionInput in;
  in.spans = spans;
  in.rows = make_rows(spans);
  return in;
}

}  // namespace

// ---- text-only: nothing changes -------------------------------------------------------

ARCJET_TEST(text_only_chunk_is_legacy_and_empty) {
  VisionInput in;
  ASSERT_TRUE(in.empty());
  ASSERT_TRUE(in.validate().ok());
  const std::vector<uint32_t> tokens = {100u, 101u, 102u};
  auto pr = plan_chunk(in, tokens, 0u, 3u, kKpool);
  ASSERT_TRUE(pr.ok());
  ASSERT_TRUE(pr.value().mode == ChunkMode::Legacy);
  ASSERT_TRUE(pr.value().copies.empty());
  ASSERT_TRUE(pr.value().pos3.empty());
  ASSERT_TRUE(pr.value().pool_pos3.empty());
  ASSERT_EQ(pr.value().offset, 0);
}

ARCJET_TEST(text_only_with_rows_but_no_span_is_an_error) {
  VisionInput in;
  in.rows = std::make_shared<std::vector<float>>(kHiddenSize, 1.0f);
  ASSERT_TRUE(!in.validate().ok());
  auto pr = plan_chunk(in, std::vector<uint32_t>{100u}, 0u, 1u, kKpool);
  ASSERT_TRUE(!pr.ok());
}

// ---- count mismatch ---------------------------------------------------------------------

ARCJET_TEST(count_mismatch_is_an_error_before_any_row_is_used) {
  const std::vector<VisionSpan> spans = {make_span(2u, 4u, 6u)};
  VisionInput in = make_input(spans);
  ASSERT_TRUE(in.validate().ok());
  ASSERT_EQ(in.row_floats(), static_cast<uint64_t>(6u * kHiddenSize));

  VisionInput short_rows = in;
  short_rows.rows = std::make_shared<std::vector<float>>(in.rows->begin(),
                                                        in.rows->begin() + 5 * kHiddenSize);
  ASSERT_TRUE(!short_rows.validate().ok());
  auto pr = plan_chunk(short_rows, build_tokens(spans, 10u), 0u, 10u, kKpool);
  ASSERT_TRUE(!pr.ok());
  ASSERT_TRUE(pr.error() == ErrorCode::INVALID_ARGUMENT);

  VisionInput long_rows = in;
  auto longer = std::make_shared<std::vector<float>>(*in.rows);
  longer->push_back(0.0f);
  long_rows.rows = longer;
  ASSERT_TRUE(!long_rows.validate().ok());

  VisionInput no_rows = in;
  no_rows.rows.reset();
  ASSERT_TRUE(!no_rows.validate().ok());
  ASSERT_TRUE(!plan_chunk(no_rows, build_tokens(spans, 10u), 0u, 10u, kKpool).ok());
}

ARCJET_TEST(placeholder_outside_a_span_is_an_error) {
  const std::vector<VisionSpan> spans = {make_span(2u, 4u, 6u)};
  VisionInput in = make_input(spans);
  std::vector<uint32_t> tokens = build_tokens(spans, 10u);
  tokens[9] = kImageTokenId;  // a placeholder the span list does not cover
  ASSERT_TRUE(!plan_chunk(in, tokens, 0u, 10u, kKpool).ok());
}

// ---- golden: the reference's own numbers ------------------------------------------------

ARCJET_TEST(chunk_plan_matches_the_reference_golden) {
  const std::vector<GoldenCase> cases = load_golden();
  ASSERT_TRUE(cases.size() >= 5u);
  for (const GoldenCase& c : cases) {
    VisionInput in = make_input(c.spans);
    auto pr = plan_chunk(in, c.tokens, 0u, c.prompt_len, kKpool);
    ASSERT_TRUE(pr.ok());
    const ChunkVision& cv = pr.value();
    ASSERT_EQ(cv.pos3.size(), c.pos3.size() * 3u);
    for (size_t i = 0; i < c.pos3.size(); ++i) {
      ASSERT_EQ(cv.pos3[3u * i + 0u], static_cast<uint32_t>(c.pos3[i].t));
      ASSERT_EQ(cv.pos3[3u * i + 1u], static_cast<uint32_t>(c.pos3[i].h));
      ASSERT_EQ(cv.pos3[3u * i + 2u], static_cast<uint32_t>(c.pos3[i].w));
    }
    RopeState rope;
    rope.set(c.spans);
    ASSERT_EQ(rope.delta, c.delta);
    for (uint32_t idx = 0; idx < c.prompt_len; ++idx) {
      const Pos3 p = pos3_at(c.spans, idx);
      ASSERT_EQ(p.t, c.pos3[idx].t);
      ASSERT_EQ(p.h, c.pos3[idx].h);
      ASSERT_EQ(p.w, c.pos3[idx].w);
    }
  }
}

// ---- one chunk == every split ------------------------------------------------------------

ARCJET_TEST(one_chunk_equals_every_two_way_split) {
  const std::vector<VisionSpan> spans = {make_span(4u, 4u, 6u)};
  const VisionInput in = make_input(spans);
  const std::vector<uint32_t> tokens = build_tokens(spans, 13u);
  const uint32_t len = static_cast<uint32_t>(tokens.size());

  ChunkRun whole = apply_window(in, tokens, 0u, len);
  ASSERT_TRUE(whole.any_non_legacy);
  ASSERT_EQ(whole.copies, 6u);

  for (uint32_t cut = 1u; cut < len; ++cut) {
    ChunkRun joined;
    append_run(joined, apply_window(in, std::vector<uint32_t>(tokens.begin(), tokens.begin() + cut), 0u, len));
    append_run(joined, apply_window(in, std::vector<uint32_t>(tokens.begin() + cut, tokens.end()), cut, len));
    ASSERT_TRUE(joined.tok_emb == whole.tok_emb);
    ASSERT_TRUE(joined.pos3 == whole.pos3);
    ASSERT_TRUE(joined.pool_pos3 == whole.pool_pos3);
    ASSERT_TRUE(joined.pool_ids == whole.pool_ids);
    ASSERT_EQ(joined.copies, whole.copies);
  }
}

ARCJET_TEST(rows_kept_per_picture_equal_one_joined_block) {
  const std::vector<VisionSpan> spans = {make_span(4u, 4u, 6u), make_span(16u, 6u, 4u)};
  const VisionInput joined = make_input(spans);
  VisionInput split;
  split.spans = spans;
  size_t at = 0;
  for (const VisionSpan& s : spans) {
    const size_t n = static_cast<size_t>(s.tok_len) * arcjet::vision::kHiddenSize;
    split.span_rows.push_back(std::make_shared<const std::vector<float>>(
        joined.rows->begin() + static_cast<std::ptrdiff_t>(at), joined.rows->begin() + static_cast<std::ptrdiff_t>(at + n)));
    at += n;
  }
  ASSERT_TRUE(joined.validate().ok());
  ASSERT_TRUE(split.validate().ok());
  const std::vector<uint32_t> tokens = build_tokens(spans, 26u);
  const uint32_t len = static_cast<uint32_t>(tokens.size());
  for (uint32_t cut = 1u; cut < len; ++cut) {
    for (const auto& [from, to] : {std::pair<uint32_t, uint32_t>{0u, cut}, {cut, len}}) {
      const std::vector<uint32_t> part(tokens.begin() + from, tokens.begin() + to);
      const ChunkRun a = apply_window(joined, part, from, len), b = apply_window(split, part, from, len);
      ASSERT_TRUE(a.tok_emb == b.tok_emb);
      ASSERT_TRUE(a.pos3 == b.pos3);
      ASSERT_EQ(a.copies, b.copies);
    }
  }
  VisionInput bad = split;
  bad.span_rows.pop_back();
  ASSERT_TRUE(!bad.validate().ok());
  bad = split;
  bad.span_rows[1] = nullptr;
  ASSERT_TRUE(!bad.validate().ok());
  bad = split;
  bad.span_rows[0] = std::make_shared<const std::vector<float>>(5u);
  ASSERT_TRUE(!bad.validate().ok());
}

ARCJET_TEST(every_chunk_size_gives_the_same_rows_and_positions) {
  // Chunk sizes that cut inside the picture, on its first row, on its last row and after it.
  const std::vector<VisionSpan> spans = {make_span(4u, 4u, 6u)};
  const VisionInput in = make_input(spans);
  const std::vector<uint32_t> tokens = build_tokens(spans, 13u);
  const uint32_t len = static_cast<uint32_t>(tokens.size());
  const ChunkRun whole = apply_window(in, tokens, 0u, len);

  for (uint32_t chunk = 1u; chunk <= len; ++chunk) {
    ChunkRun joined;
    for (uint32_t pos0 = 0u; pos0 < len; pos0 += chunk) {
      const uint32_t n = std::min(chunk, len - pos0);
      append_run(joined, apply_window(in, std::vector<uint32_t>(tokens.begin() + pos0, tokens.begin() + pos0 + n), pos0, len));
    }
    ASSERT_TRUE(joined.tok_emb == whole.tok_emb);
    ASSERT_TRUE(joined.pos3 == whole.pos3);
    ASSERT_TRUE(joined.pool_pos3 == whole.pool_pos3);
    ASSERT_TRUE(joined.pool_ids == whole.pool_ids);
  }
}

ARCJET_TEST(image_rows_land_on_the_placeholder_rows_only) {
  const std::vector<VisionSpan> spans = {make_span(4u, 4u, 6u)};
  const VisionInput in = make_input(spans);
  const std::vector<uint32_t> tokens = build_tokens(spans, 13u);
  const ChunkRun run = apply_window(in, tokens, 0u, 13u);
  for (uint32_t i = 0; i < 13u; ++i) {
    const float v = run.tok_emb[static_cast<size_t>(i) * kHiddenSize];
    if (i >= 4u && i < 10u) {
      ASSERT_TRUE(v == 1000.5f);
      ASSERT_TRUE(run.tok_emb[static_cast<size_t>(i) * kHiddenSize + 1] == static_cast<float>(i - 4u));
    } else {
      ASSERT_TRUE(v == static_cast<float>(tokens[i]));
    }
  }
}

// ---- park / unpark -----------------------------------------------------------------------

ARCJET_TEST(parked_request_keeps_rows_and_positions) {
  const std::vector<VisionSpan> spans = {make_span(4u, 4u, 6u)};
  const VisionInput in = make_input(spans);
  const std::vector<uint32_t> tokens = build_tokens(spans, 13u);
  const ChunkRun whole = apply_window(in, tokens, 0u, 13u);

  // Chunk 0..5 of the picture request, then the cursor (its VisionInput and position) is parked.
  struct Cursor {
    VisionInput vision;
    uint32_t cursor = 0;
  };
  Cursor parked;
  parked.vision = in;
  parked.cursor = 5u;
  ChunkRun joined;
  append_run(joined, apply_window(in, std::vector<uint32_t>(tokens.begin(), tokens.begin() + 5), 0u, 13u));

  // Another request runs in between (a second picture, so its rows must not leak into the first).
  const std::vector<VisionSpan> other_spans = {make_span(1u, 6u, 4u)};
  const VisionInput other = make_input(other_spans);
  const std::vector<uint32_t> other_tokens = build_tokens(other_spans, 8u);
  const ChunkRun interleaved = apply_window(other, other_tokens, 0u, 8u);
  ASSERT_TRUE(interleaved.tok_emb != whole.tok_emb);

  // Unpark: the same shared rows, the same spans, the same position.
  ASSERT_TRUE(parked.vision.rows == in.rows);
  append_run(joined, apply_window(parked.vision, std::vector<uint32_t>(tokens.begin() + parked.cursor, tokens.end()), parked.cursor, 13u));
  ASSERT_TRUE(joined.tok_emb == whole.tok_emb);
  ASSERT_TRUE(joined.pos3 == whole.pos3);
  ASSERT_TRUE(joined.pool_pos3 == whole.pool_pos3);
}

// ---- two pictures in one conversation ------------------------------------------------------

ARCJET_TEST(two_pictures_in_one_conversation) {
  const std::vector<VisionSpan> spans = {make_span(2u, 4u, 6u), make_span(10u, 6u, 8u)};
  const VisionInput in = make_input(spans);
  const std::vector<uint32_t> tokens = build_tokens(spans, 25u);
  const uint32_t len = static_cast<uint32_t>(tokens.size());
  const ChunkRun whole = apply_window(in, tokens, 0u, len);
  ASSERT_EQ(whole.copies, 6u + 12u);

  // Hand-computed from the reference rule: image 1 starts at position 2 (2x3 cells, t=2, h=2+row,
  // w=2+col); text continues at 2+3=5; image 2 starts at 7 (3x4 cells); text continues at 7+4=11.
  const std::vector<Pos3> expect = {
      {0, 0, 0},   {1, 1, 1},   {2, 2, 2},   {2, 2, 3},   {2, 2, 4},   {2, 3, 2},   {2, 3, 3},
      {2, 3, 4},   {5, 5, 5},   {6, 6, 6},   {7, 7, 7},   {7, 7, 8},   {7, 7, 9},   {7, 7, 10},
      {7, 8, 7},   {7, 8, 8},   {7, 8, 9},   {7, 8, 10},  {7, 9, 7},   {7, 9, 8},   {7, 9, 9},
      {7, 9, 10},  {11, 11, 11}, {12, 12, 12}, {13, 13, 13}};
  ASSERT_EQ(whole.pos3.size(), expect.size() * 3u);
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(whole.pos3[3u * i + 0u], static_cast<uint32_t>(expect[i].t));
    ASSERT_EQ(whole.pos3[3u * i + 1u], static_cast<uint32_t>(expect[i].h));
    ASSERT_EQ(whole.pos3[3u * i + 2u], static_cast<uint32_t>(expect[i].w));
  }
  RopeState rope;
  rope.set(spans);
  ASSERT_EQ(rope.delta, -3 - 8);

  for (uint32_t cut = 1u; cut < len; ++cut) {
    ChunkRun joined;
    append_run(joined, apply_window(in, std::vector<uint32_t>(tokens.begin(), tokens.begin() + cut), 0u, len));
    append_run(joined, apply_window(in, std::vector<uint32_t>(tokens.begin() + cut, tokens.end()), cut, len));
    ASSERT_TRUE(joined.tok_emb == whole.tok_emb);
    ASSERT_TRUE(joined.pos3 == whole.pos3);
    ASSERT_TRUE(joined.pool_pos3 == whole.pool_pos3);
  }
}

// ---- pooled key rule ------------------------------------------------------------------------

ARCJET_TEST(pooled_key_uses_the_first_member_axes) {
  // Image tokens at 4..9 (2x3). Pools of 4: block 1 = rows 4..7 (all image, first row 4 = (4,4,4)),
  // block 2 = rows 8..11 (first row 8 is an image row = (4,5,4); it straddles into text),
  // block 3 = rows 12..15 are text after the image, never completed inside this prompt.
  const std::vector<VisionSpan> spans = {make_span(4u, 4u, 6u)};
  const VisionInput in = make_input(spans);
  const std::vector<uint32_t> tokens = build_tokens(spans, 13u);
  auto pr = plan_chunk(in, tokens, 0u, 13u, kKpool);
  ASSERT_TRUE(pr.ok());
  const ChunkVision& cv = pr.value();
  ASSERT_EQ(cv.pool_lo, 0u);
  ASSERT_EQ(cv.pool_hi, 3u);
  ASSERT_EQ(cv.pool_pos3.size(), 9u);
  // block 0: rows 0..3, first member row 0 -> (0,0,0)
  ASSERT_EQ(cv.pool_pos3[0], 0u);
  ASSERT_EQ(cv.pool_pos3[1], 0u);
  ASSERT_EQ(cv.pool_pos3[2], 0u);
  // block 1: first member row 4 -> (4,4,4)
  ASSERT_EQ(cv.pool_pos3[3], 4u);
  ASSERT_EQ(cv.pool_pos3[4], 4u);
  ASSERT_EQ(cv.pool_pos3[5], 4u);
  // block 2: first member row 8 -> image axes (4,5,5), not the text position of rows 10, 11
  ASSERT_EQ(cv.pool_pos3[6], 4u);
  ASSERT_EQ(cv.pool_pos3[7], 5u);
  ASSERT_EQ(cv.pool_pos3[8], 5u);

  // The absolute-indexed writer the engine uses gives the same numbers.
  RopeState rope;
  rope.set(spans);
  std::vector<uint32_t> abs(3u * 4u, 0xDEADBEEFu);
  write_pool_pos3(rope, 0u, 3u, kKpool, abs.data());
  for (uint32_t b = 0; b < 3u; ++b) {
    for (uint32_t a = 0; a < 3u; ++a) {
      ASSERT_EQ(abs[3u * b + a], cv.pool_pos3[3u * (b - cv.pool_lo) + a]);
    }
  }
  ASSERT_EQ(abs[9], 0xDEADBEEFu);
}

ARCJET_TEST(pool_first_member_before_the_window_keeps_its_axes) {
  // A chunk that starts at row 6: pool block 1 (rows 4..7) is completed by it, and its first
  // member row 4 is outside the window.
  const std::vector<VisionSpan> spans = {make_span(4u, 4u, 6u)};
  const VisionInput in = make_input(spans);
  const std::vector<uint32_t> tokens = build_tokens(spans, 13u);
  auto pr = plan_chunk(in, std::vector<uint32_t>(tokens.begin() + 6, tokens.begin() + 10), 6u, 13u, kKpool);
  ASSERT_TRUE(pr.ok());
  ASSERT_EQ(pr.value().pool_lo, 1u);
  ASSERT_EQ(pr.value().pool_hi, 2u);
  ASSERT_EQ(pr.value().pool_pos3[0], 4u);
  ASSERT_EQ(pr.value().pool_pos3[1], 4u);
  ASSERT_EQ(pr.value().pool_pos3[2], 4u);
}

// ---- decode rows, a batch of one picture and one text conversation ---------------------------

ARCJET_TEST(decode_rows_after_a_picture_use_row_plus_delta) {
  const std::vector<VisionSpan> spans = {make_span(4u, 4u, 6u)};
  RopeState rope;
  rope.set(spans);
  ASSERT_EQ(rope.delta, -3);
  ASSERT_TRUE(rope.active());
  std::vector<uint32_t> pos3(3u * 4u, 0u);
  fill_text_pos3(pos3.data(), 4u, 13u, rope.delta);
  for (uint32_t i = 0; i < 4u; ++i) {
    ASSERT_EQ(pos3[3u * i], 13u + i - 3u);
    ASSERT_EQ(pos3[3u * i + 1], 13u + i - 3u);
    ASSERT_EQ(pos3[3u * i + 2], 13u + i - 3u);
  }
  // The reference's decode rule: delta = max(all positions) + 1 - prompt_len.
  ASSERT_EQ(rope.delta, 10 - 13);
}

ARCJET_TEST(batch_of_one_picture_and_one_text_conversation) {
  // Row 0: the picture conversation (delta -3, 14 rows so far). Row 1: a text conversation.
  const std::vector<VisionSpan> spans = {make_span(4u, 4u, 6u)};
  RopeState picture;
  picture.set(spans);
  RopeState text;  // never set: a conversation without a picture

  ASSERT_TRUE(picture.active());
  ASSERT_TRUE(!text.active());

  std::vector<uint32_t> row0(3u, 0u);
  std::vector<uint32_t> row1(3u, 0u);
  fill_text_pos3(row0.data(), 1u, 14u, picture.delta);
  fill_text_pos3(row1.data(), 1u, 14u, text.delta);
  ASSERT_EQ(row0[0], 11u);
  ASSERT_EQ(row0[1], 11u);
  ASSERT_EQ(row0[2], 11u);
  // The text row keeps row == rope position, which is what the legacy kernels compute themselves.
  ASSERT_EQ(row1[0], 14u);
  ASSERT_EQ(row1[1], 14u);
  ASSERT_EQ(row1[2], 14u);

  // The text conversation's own chunks stay Legacy even while the picture one is in flight.
  VisionInput none;
  auto pr = plan_chunk(none, std::vector<uint32_t>{100u, 101u}, 0u, 2u, kKpool);
  ASSERT_TRUE(pr.ok());
  ASSERT_TRUE(pr.value().mode == ChunkMode::Legacy);
}

// ---- rollback, continuation, reset ----------------------------------------------------------

ARCJET_TEST(offset_survives_a_rejected_draft_a_second_turn_and_a_reset) {
  const std::vector<VisionSpan> spans = {make_span(4u, 4u, 6u)};
  RopeState rope;
  rope.set(spans);

  // Three draft rows at 13, 14, 15; two are rejected, so the next row is 14 again. The offset
  // depends only on the spans, never on how many rows were written.
  std::vector<uint32_t> drafted(3u * 3u, 0u);
  fill_text_pos3(drafted.data(), 3u, 13u, rope.delta);
  std::vector<uint32_t> after_rollback(3u, 0u);
  fill_text_pos3(after_rollback.data(), 1u, 14u, rope.delta);
  ASSERT_EQ(after_rollback[0], drafted[3]);
  ASSERT_EQ(after_rollback[1], drafted[4]);
  ASSERT_EQ(after_rollback[2], drafted[5]);
  ASSERT_EQ(rope.delta, -3);

  // Second turn: the conversation's spans are still there, so text rows after the first answer
  // continue at row + delta.
  std::vector<uint32_t> turn2(3u, 0u);
  fill_text_pos3(turn2.data(), 1u, 40u, rope.delta);
  ASSERT_EQ(turn2[0], 37u);

  // A reset drops the state: the next conversation starts at row 0 with no offset.
  rope.clear();
  ASSERT_TRUE(!rope.active());
  std::vector<uint32_t> fresh(3u, 0u);
  fill_text_pos3(fresh.data(), 1u, 0u, rope.delta);
  ASSERT_EQ(fresh[0], 0u);
}

ARCJET_TEST(second_turn_plan_is_window_independent) {
  // Turn 2 prompt = the whole conversation so far (same spans) plus new text. Planning it whole
  // or from the new suffix only gives the same angles for the suffix.
  const std::vector<VisionSpan> spans = {make_span(4u, 4u, 6u)};
  const VisionInput in = make_input(spans);
  std::vector<uint32_t> tokens = build_tokens(spans, 13u);
  for (uint32_t i = 0; i < 5u; ++i) tokens.push_back(kText + 1u);
  auto whole = plan_chunk(in, tokens, 0u, static_cast<uint32_t>(tokens.size()), kKpool);
  auto suffix = plan_chunk(in, std::vector<uint32_t>(tokens.begin() + 13, tokens.end()), 13u,
                           static_cast<uint32_t>(tokens.size()), kKpool);
  ASSERT_TRUE(whole.ok() && suffix.ok());
  ASSERT_TRUE(suffix.value().mode == ChunkMode::Offset);
  ASSERT_EQ(suffix.value().offset, -3);
  for (size_t i = 0; i < 5u; ++i) {
    for (size_t a = 0; a < 3u; ++a) {
      ASSERT_EQ(suffix.value().pos3[3u * i + a], whole.value().pos3[3u * (13u + i) + a]);
    }
  }
}

ARCJET_TEST(decode_step_after_the_prompt_keeps_the_picture_offset) {
  // Decode steps start at the end of the prompt while the engine still passes the prompt length.
  const std::vector<VisionSpan> spans = {make_span(4u, 4u, 6u)};
  const VisionInput in = make_input(spans);
  for (uint32_t pos0 = 13u; pos0 < 18u; ++pos0) {
    auto step = plan_chunk(in, std::vector<uint32_t>{kText + 1u}, pos0, 13u, kKpool);
    ASSERT_TRUE(step.ok());
    ASSERT_TRUE(step.value().mode == ChunkMode::Offset);
    ASSERT_EQ(step.value().copies.size(), 0u);
    for (size_t a = 0; a < 3u; ++a) ASSERT_EQ(step.value().pos3[a], pos0 - 3u);
  }
  // A prompt window that crosses the end of the prompt is still an error.
  ASSERT_TRUE(!plan_chunk(in, std::vector<uint32_t>{kText, kText}, 12u, 13u, kKpool).ok());
}

// ---- prompt lookup --------------------------------------------------------------------------

ARCJET_TEST(placeholder_ids_are_never_draftable) {
  ASSERT_TRUE(is_forbidden_draft_id(kImageTokenId));
  ASSERT_TRUE(is_forbidden_draft_id(kVideoTokenId));
  ASSERT_TRUE(!is_forbidden_draft_id(kVisionStartTokenId));
  ASSERT_TRUE(!is_forbidden_draft_id(kVisionEndTokenId));
  ASSERT_TRUE(!is_forbidden_draft_id(100u));
}


// ---- decode batch grouping -------------------------------------------------------------------

ARCJET_TEST(batch_grouping_text_bound_picture_parked) {
  // Row 0 is the bound text conversation, row 1 a parked picture conversation: the picture row
  // must not enter the batched graph just because the bound one is text.
  const bool picture[2] = {false, true};
  const BatchVisionPlan p = plan_batch_vision(picture);
  ASSERT_EQ(p.batched.size(), 1u);
  ASSERT_EQ(p.single.size(), 1u);
  ASSERT_EQ(p.batched[0], 0u);
  ASSERT_EQ(p.single[0], 1u);
}

ARCJET_TEST(batch_grouping_picture_bound_text_parked) {
  const bool picture[2] = {true, false};
  const BatchVisionPlan p = plan_batch_vision(picture);
  ASSERT_EQ(p.batched.size(), 1u);
  ASSERT_EQ(p.single.size(), 1u);
  ASSERT_EQ(p.batched[0], 1u);
  ASSERT_EQ(p.single[0], 0u);
}

ARCJET_TEST(batch_grouping_two_pictures) {
  const bool picture[3] = {true, false, true};
  const BatchVisionPlan p = plan_batch_vision(picture);
  ASSERT_EQ(p.single.size(), 2u);
  ASSERT_EQ(p.single[0], 0u);
  ASSERT_EQ(p.single[1], 2u);
  ASSERT_EQ(p.batched.size(), 1u);
  ASSERT_EQ(p.batched[0], 1u);
}

ARCJET_TEST(batch_grouping_text_only_and_picture_only) {
  const bool all_text[4] = {false, false, false, false};
  const BatchVisionPlan t = plan_batch_vision(all_text);
  ASSERT_EQ(t.batched.size(), 4u);
  ASSERT_TRUE(t.single.empty());
  for (uint32_t i = 0; i < 4u; ++i) ASSERT_EQ(t.batched[i], i);

  const bool all_picture[4] = {true, true, true, true};
  const BatchVisionPlan p = plan_batch_vision(all_picture);
  ASSERT_TRUE(p.batched.empty());
  ASSERT_EQ(p.single.size(), 4u);
  for (uint32_t i = 0; i < 4u; ++i) ASSERT_EQ(p.single[i], i);

  const BatchVisionPlan none = plan_batch_vision(std::span<const bool>());
  ASSERT_TRUE(none.batched.empty());
  ASSERT_TRUE(none.single.empty());
}

ARCJET_TEST(batch_grouping_keeps_order_and_partitions_every_row) {
  bool picture[12];
  for (uint32_t i = 0; i < 12u; ++i) picture[i] = (i % 3u) == 1u;
  const BatchVisionPlan p = plan_batch_vision(picture);
  ASSERT_EQ(p.batched.size() + p.single.size(), 12u);
  for (size_t i = 1; i < p.batched.size(); ++i) ASSERT_TRUE(p.batched[i - 1] < p.batched[i]);
  for (size_t i = 1; i < p.single.size(); ++i) ASSERT_TRUE(p.single[i - 1] < p.single[i]);
  for (uint32_t i = 0; i < 12u; ++i) {
    const bool in_batched = std::find(p.batched.begin(), p.batched.end(), i) != p.batched.end();
    const bool in_single = std::find(p.single.begin(), p.single.end(), i) != p.single.end();
    ASSERT_TRUE(in_batched != in_single);
    ASSERT_EQ(in_single, picture[i]);
  }
}

// ---- command-line pictures: arcjet-run --vision-rows / --vision-grid / --prompt ----

namespace {

/// Render parts the way encoding_qwen4.py does: an image part is the single scaffold segment
/// "<|vision_start|><|image_pad|><|vision_end|>".
std::string render_parts(const std::vector<MessagePart>& parts) {
  std::string out;
  for (const MessagePart& p : parts) {
    if (p.kind == MessagePart::Kind::Image) {
      out += "<|vision_start|><|image_pad|><|vision_end|>";
    } else {
      out += p.text;
    }
  }
  return out;
}

size_t count_kind(const std::vector<MessagePart>& parts, MessagePart::Kind kind) {
  size_t n = 0;
  for (const MessagePart& p : parts) {
    if (p.kind == kind) ++n;
  }
  return n;
}

}  // namespace

ARCJET_TEST(cli_grid_parses_patch_rows_and_columns) {
  const auto g = parse_grid("32x32");
  ASSERT_TRUE(g.ok());
  ASSERT_EQ(g.value().grid_t, 1u);
  ASSERT_EQ(g.value().grid_h, 32u);
  ASSERT_EQ(g.value().grid_w, 32u);
  ASSERT_EQ(expected_row_floats(g.value()), static_cast<uint64_t>(256u) * kHiddenSize);

  const auto g2 = parse_grid("18X26");
  ASSERT_TRUE(g2.ok());
  ASSERT_EQ(g2.value().grid_h, 18u);
  ASSERT_EQ(g2.value().grid_w, 26u);
  ASSERT_EQ(expected_row_floats(g2.value()), static_cast<uint64_t>(117u) * kHiddenSize);

  const auto g3 = parse_grid("2x2");
  ASSERT_TRUE(g3.ok());
  ASSERT_EQ(expected_row_floats(g3.value()), static_cast<uint64_t>(kHiddenSize));
}

ARCJET_TEST(cli_grid_rejects_everything_that_is_not_two_even_numbers) {
  const char* bad[] = {"",        "32",       "32x",     "x32",      "0x32",
                       "32x0",    "33x32",    "32x33",   "-4x4",     "4x-4",
                       "axb",     "4x4x4",    " 4x4",    "4 x4",     "4x4 ",
                       "65537x4", "4x65537",  "0x0",     "99999999999999999999x4"};
  for (const char* text : bad) {
    const auto g = parse_grid(text);
    ASSERT_TRUE(!g.ok());
    ASSERT_EQ(g.error(), ErrorCode::INVALID_ARGUMENT);
  }
}

ARCJET_TEST(cli_rows_bytes_must_equal_the_grid) {
  const MediaGrid g{1u, 32u, 32u};
  const uint64_t bytes = 256ull * kHiddenSize * 4ull;
  ASSERT_TRUE(check_rows_bytes(bytes, g).ok());
  ASSERT_TRUE(!check_rows_bytes(bytes - 4ull, g).ok());
  ASSERT_TRUE(!check_rows_bytes(bytes + 4ull, g).ok());
  ASSERT_TRUE(!check_rows_bytes(0ull, g).ok());
  ASSERT_TRUE(!check_rows_bytes(bytes, MediaGrid{1u, 0u, 32u}).ok());
}

ARCJET_TEST(cli_rows_file_round_trips_and_rejects_a_wrong_size) {
  const MediaGrid g{1u, 4u, 4u};  // 4 rows
  const size_t floats = 4u * kHiddenSize;
  std::vector<float> rows(floats);
  for (size_t i = 0; i < floats; ++i) rows[i] = static_cast<float>(i % 1000u) * 0.25f;

  const std::filesystem::path dir = std::filesystem::temp_directory_path();
  const std::string good = (dir / "arcjet_vision_rows_good.bin").string();
  const std::string short_file = (dir / "arcjet_vision_rows_short.bin").string();
  {
    std::ofstream out(good, std::ios::binary);
    out.write(reinterpret_cast<const char*>(rows.data()),
              static_cast<std::streamsize>(floats * sizeof(float)));
  }
  {
    std::ofstream out(short_file, std::ios::binary);
    out.write(reinterpret_cast<const char*>(rows.data()),
              static_cast<std::streamsize>((floats - 1u) * sizeof(float)));
  }

  const auto r = read_rows_file(good, g);
  ASSERT_TRUE(r.ok());
  ASSERT_EQ(r.value().size(), floats);
  ASSERT_EQ(r.value()[floats - 1u], rows[floats - 1u]);

  const auto bad = read_rows_file(short_file, g);
  ASSERT_TRUE(!bad.ok());
  ASSERT_EQ(bad.error(), ErrorCode::INVALID_ARGUMENT);

  const auto missing = read_rows_file((dir / "arcjet_vision_rows_missing.bin").string(), g);
  ASSERT_TRUE(!missing.ok());
  ASSERT_EQ(missing.error(), ErrorCode::IO_ERROR);

  std::filesystem::remove(good);
  std::filesystem::remove(short_file);
}

ARCJET_TEST(cli_rows_digest_is_stable_and_follows_the_rows) {
  ASSERT_EQ(rows_digest(std::span<const float>()), 0xcbf29ce484222325ull);
  std::vector<float> a(kHiddenSize, 1.0f);
  std::vector<float> b(kHiddenSize, 1.0f);
  ASSERT_EQ(rows_digest(a), rows_digest(b));
  b[kHiddenSize - 1u] = 2.0f;
  ASSERT_TRUE(rows_digest(a) != rows_digest(b));
}

ARCJET_TEST(cli_chat_layout_matches_the_prompt_encoder) {
  const MediaGrid grids[1] = {{1u, 8u, 8u}};
  const auto off = build_chat_parts("look at <image> and say what it is", grids, /*thinking=*/false);
  ASSERT_TRUE(off.ok());
  ASSERT_EQ(render_parts(off.value()),
            std::string("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
                        "<|im_start|>user\nlook at <|vision_start|><|image_pad|><|vision_end|> "
                        "and say what it is<|im_end|>\n"
                        "<|im_start|>assistant\n<think></think>"));
  ASSERT_EQ(count_kind(off.value(), MessagePart::Kind::Image), 1u);
  ASSERT_EQ(count_kind(off.value(), MessagePart::Kind::DataText), 3u);  // effort line + 2 text runs
  for (const MessagePart& p : off.value()) {
    if (p.kind == MessagePart::Kind::Image) {
      ASSERT_EQ(p.grid.grid_h, 8u);
      ASSERT_EQ(p.grid.grid_w, 8u);
      ASSERT_EQ(p.grid.grid_t, 1u);
    }
  }

  const auto on = build_chat_parts("x <image>", grids, /*thinking=*/true);
  ASSERT_TRUE(on.ok());
  ASSERT_EQ(render_parts(on.value()),
            std::string("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
                        "<|im_start|>user\nx <|vision_start|><|image_pad|><|vision_end|><|im_end|>\n"
                        "<|im_start|>assistant\n<think>"));
}

ARCJET_TEST(cli_chat_parts_take_one_grid_per_marker_in_order) {
  const MediaGrid grids[2] = {{1u, 4u, 4u}, {1u, 8u, 8u}};
  const auto parts = build_chat_parts("<image> then <image>", grids, /*thinking=*/false);
  ASSERT_TRUE(parts.ok());
  ASSERT_EQ(count_kind(parts.value(), MessagePart::Kind::Image), 2u);
  std::vector<MediaGrid> seen;
  for (const MessagePart& p : parts.value()) {
    if (p.kind == MessagePart::Kind::Image) seen.push_back(p.grid);
  }
  ASSERT_EQ(seen.size(), 2u);
  ASSERT_EQ(seen[0].grid_h, 4u);
  ASSERT_EQ(seen[1].grid_h, 8u);
  // a leading marker produces no empty text part
  ASSERT_EQ(render_parts(parts.value()),
            std::string("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
                        "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|> then "
                        "<|vision_start|><|image_pad|><|vision_end|><|im_end|>\n"
                        "<|im_start|>assistant\n<think></think>"));
}

ARCJET_TEST(cli_chat_parts_reject_marker_and_grid_mismatch) {
  const MediaGrid one[1] = {{1u, 8u, 8u}};
  const MediaGrid two[2] = {{1u, 8u, 8u}, {1u, 8u, 8u}};
  ASSERT_TRUE(!build_chat_parts("a <image> b <image>", one, false).ok());
  ASSERT_TRUE(!build_chat_parts("a <image>", two, false).ok());
  ASSERT_TRUE(!build_chat_parts("no marker here", one, false).ok());
  const auto text_only = build_chat_parts("no marker here", std::span<const MediaGrid>(), false);
  ASSERT_TRUE(text_only.ok());
  ASSERT_EQ(render_parts(text_only.value()),
            std::string("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
                        "<|im_start|>user\nno marker here<|im_end|>\n"
                        "<|im_start|>assistant\n<think></think>"));
  ASSERT_TRUE(!build_chat_parts("", one, false).ok());

  // A placeholder typed by the user is text, never a marker.
  const auto typed = build_chat_parts("literal <|image_pad|> and <image>", one, false);
  ASSERT_TRUE(typed.ok());
  ASSERT_EQ(count_kind(typed.value(), MessagePart::Kind::Image), 1u);
  ASSERT_EQ(render_parts(typed.value()),
            std::string("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
                        "<|im_start|>user\nliteral <|image_pad|> and "
                        "<|vision_start|><|image_pad|><|vision_end|><|im_end|>\n"
                        "<|im_start|>assistant\n<think></think>"));
}

ARCJET_TEST(cli_vision_input_concatenates_rows_in_span_order) {
  VisionSpan spans[2];
  spans[0] = {3u, 4u, 1u, 4u, 4u, 11u};
  spans[1] = {20u, 16u, 1u, 8u, 8u, 22u};
  std::vector<std::vector<float>> rows(2);
  rows[0].assign(4u * kHiddenSize, 1.0f);
  rows[1].assign(16u * kHiddenSize, 2.0f);

  const auto in = make_vision_input(spans, rows);
  ASSERT_TRUE(in.ok());
  ASSERT_EQ(in.value().spans.size(), 2u);
  ASSERT_EQ(in.value().rows->size(), 20u * kHiddenSize);
  ASSERT_EQ((*in.value().rows)[0], 1.0f);
  ASSERT_EQ((*in.value().rows)[4u * kHiddenSize - 1u], 1.0f);
  ASSERT_EQ((*in.value().rows)[4u * kHiddenSize], 2.0f);
  ASSERT_TRUE(in.value().validate().ok());

  std::vector<std::vector<float>> one_block(1, rows[0]);
  ASSERT_TRUE(!make_vision_input(spans, one_block).ok());
  std::vector<std::vector<float>> short_block = rows;
  short_block[1].pop_back();
  ASSERT_TRUE(!make_vision_input(spans, short_block).ok());
}

ARCJET_TEST(released_rows_leave_the_angles_and_never_a_copy) {
  const std::vector<VisionSpan> spans = {make_span(4u, 4u, 6u)};
  VisionInput in = make_input(spans);
  const std::vector<uint32_t> tokens = build_tokens(spans, 13u);
  const uint32_t len = static_cast<uint32_t>(tokens.size());
  const std::vector<uint32_t> next = {7u};
  const auto before = arcjet::vision::plan_chunk(in, next, len, len, 4u);
  in.release_rows();
  ASSERT_TRUE(!in.empty());
  ASSERT_TRUE(!in.rows && in.span_rows.empty());
  const auto after = arcjet::vision::plan_chunk(in, next, len, len, 4u);  // a decode step
  ASSERT_TRUE(before.ok() && after.ok());
  ASSERT_TRUE(before.value().pos3 == after.value().pos3);
  ASSERT_EQ(after.value().offset, before.value().offset);
  ASSERT_TRUE(after.value().copies.empty());
  const auto again = arcjet::vision::plan_chunk(in, tokens, 0u, len, 4u);
  ASSERT_TRUE(again.ok());
  ASSERT_TRUE(arcjet::vision::copy_source(in, again.value().copies.at(0)) == nullptr);
  VisionInput text;
  text.release_rows();
  ASSERT_TRUE(!text.rows_released);
}

int main(int argc, char** argv) { return ::arcjet_test::run_all(argc, argv); }
