#include "vision_rows.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <string>
#include <utility>

namespace arcjet::vision {

uint64_t VisionInput::row_floats() const noexcept {
  uint64_t n = 0;
  for (const VisionSpan& s : spans) n += static_cast<uint64_t>(s.tok_len) * kHiddenSize;
  return n;
}

const float* VisionInput::rows_of_span(size_t i) const noexcept {
  if (i >= spans.size()) return nullptr;
  const uint64_t need = static_cast<uint64_t>(spans[i].tok_len) * kHiddenSize;
  if (!span_rows.empty()) {
    return i < span_rows.size() && span_rows[i] && span_rows[i]->size() >= need ? span_rows[i]->data()
                                                                              : nullptr;
  }
  uint64_t base = 0;
  for (size_t k = 0; k < i; ++k) base += static_cast<uint64_t>(spans[k].tok_len) * kHiddenSize;
  return rows && base + need <= rows->size() ? rows->data() + base : nullptr;
}

Result<void> VisionInput::validate() const {
  if (!span_keys.empty() && span_keys.size() != spans.size()) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "vision keys do not match the spans");
  }
  if (rows_released) return Result<void>::Ok();  // a window that needs them fails in copy_source
  if (!span_rows.empty()) {
    bool same = !rows && span_rows.size() == spans.size();
    for (size_t i = 0; same && i < spans.size(); ++i) {
      same = span_rows[i] &&
             span_rows[i]->size() == static_cast<uint64_t>(spans[i].tok_len) * kHiddenSize;
    }
    return same ? Result<void>::Ok()
                : Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                                    "vision rows do not match the placeholder count");
  }
  if (spans.empty()) {
    if (rows && !rows->empty()) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "vision rows supplied without a span");
    }
    return Result<void>::Ok();
  }
  if (!rows) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "vision spans without rows (placeholder count mismatch)");
  }
  if (rows->size() != row_floats()) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "vision rows do not match the placeholder count");
  }
  return Result<void>::Ok();
}

uint32_t plan_row_copies(std::span<const VisionSpan> spans, uint32_t pos0, uint32_t T,
                         std::vector<RowCopy>* out) {
  uint32_t n = 0;
  if (spans.empty() || T == 0u) return 0u;
  const uint64_t lo = pos0;
  const uint64_t hi = static_cast<uint64_t>(pos0) + T;
  for (size_t i = 0; i < spans.size(); ++i) {
    const uint64_t begin = spans[i].tok_begin;
    const uint64_t end = begin + spans[i].tok_len;
    if (end <= lo) continue;
    if (begin >= hi) break;
    const uint64_t a = std::max(begin, lo);
    const uint64_t b = std::min(end, hi);
    if (b <= a) continue;
    RowCopy c{};
    c.dst_row = static_cast<uint32_t>(a - lo);
    c.span_index = static_cast<uint32_t>(i);
    c.src_row = static_cast<uint32_t>(a - begin);
    c.rows = static_cast<uint32_t>(b - a);
    if (out != nullptr) out->push_back(c);
    ++n;
  }
  return n;
}

const float* copy_source(const VisionInput& in, const RowCopy& c) noexcept {
  const float* first = in.rows_of_span(c.span_index);
  if (first == nullptr ||
      static_cast<uint64_t>(c.src_row) + c.rows > in.spans[c.span_index].tok_len) {
    return nullptr;
  }
  return first + static_cast<size_t>(c.src_row) * kHiddenSize;
}

Pos3 pos3_at(std::span<const VisionSpan> spans, uint32_t idx) noexcept {
  int64_t pos = 0;
  uint64_t cursor = 0;
  for (const VisionSpan& span : spans) {
    const uint64_t begin = span.tok_begin;
    const uint64_t end = begin + span.tok_len;
    if (idx < begin) break;
    if (idx < end) {
      const uint32_t gh = span.grid_h / kSpatialMerge;
      const uint32_t gw = span.grid_w / kSpatialMerge;
      const uint64_t hw = static_cast<uint64_t>(gh) * gw;
      const int64_t start = pos + static_cast<int64_t>(begin - cursor);
      const uint64_t local = idx - begin;
      const int64_t plane = static_cast<int64_t>(local / hw);
      const int64_t row = static_cast<int64_t>((local % hw) / gw);
      const int64_t col = static_cast<int64_t>(local % gw);
      return Pos3{static_cast<int32_t>(start + plane), static_cast<int32_t>(start + row),
                  static_cast<int32_t>(start + col)};
    }
    const uint32_t gh = span.grid_h / kSpatialMerge;
    const uint32_t gw = span.grid_w / kSpatialMerge;
    pos += static_cast<int64_t>(begin - cursor) + static_cast<int64_t>(std::max(gh, gw));
    cursor = end;
  }
  const int64_t p = pos + static_cast<int64_t>(static_cast<uint64_t>(idx) - cursor);
  return Pos3{static_cast<int32_t>(p), static_cast<int32_t>(p), static_cast<int32_t>(p)};
}

BatchVisionPlan plan_batch_vision(std::span<const bool> row_has_picture) {
  return plan_batch_vision_with_cap(row_has_picture, /*max_picture_rows=*/0u);
}

uint32_t compute_batched_vision_pool_cap(uint32_t max_context_rows,
                                         uint32_t kpool,
                                         uint32_t max_batch_rows,
                                         uint64_t soft_budget_bytes) noexcept {
  if (max_batch_rows == 0u || kpool == 0u) return 0u;
  const uint64_t pools = static_cast<uint64_t>(max_context_rows / kpool) + 2ULL;
  const uint64_t bytes_per_row = pools * 3ULL * sizeof(uint32_t);
  const uint64_t extra = (bytes_per_row > 0ULL) ? (soft_budget_bytes / bytes_per_row) : 0ULL;
  const uint64_t total = 1ULL + extra;
  return static_cast<uint32_t>(std::min<uint64_t>(total, max_batch_rows));
}

BatchVisionPlan plan_batch_vision_with_cap(std::span<const bool> row_has_picture,
                                           uint32_t max_picture_rows) {
  BatchVisionPlan plan;
  uint32_t admitted_pictures = 0u;
  for (size_t i = 0; i < row_has_picture.size(); ++i) {
    if (!row_has_picture[i]) {
      plan.batched.push_back(static_cast<uint32_t>(i));
    } else if (admitted_pictures < max_picture_rows) {
      plan.batched.push_back(static_cast<uint32_t>(i));
      ++admitted_pictures;
    } else {
      plan.single.push_back(static_cast<uint32_t>(i));
    }
  }
  return plan;
}

void fill_text_pos3(uint32_t* dst, uint32_t rows, uint32_t row0, int32_t delta) noexcept {
  if (dst == nullptr) return;
  for (uint32_t i = 0; i < rows; ++i) {
    const int64_t p = static_cast<int64_t>(row0 + i) + static_cast<int64_t>(delta);
    dst[3u * i + 0u] = static_cast<uint32_t>(p);
    dst[3u * i + 1u] = static_cast<uint32_t>(p);
    dst[3u * i + 2u] = static_cast<uint32_t>(p);
  }
}

void fill_rope_pos3(const RopeState& rope, uint32_t row0, uint32_t rows, uint32_t* dst) noexcept {
  if (dst == nullptr || rows == 0u) return;
  for (uint32_t i = 0u; i < rows; ++i) {
    const Pos3 p = pos3_at(rope.spans, row0 + i);
    dst[3u * i + 0u] = static_cast<uint32_t>(p.t);
    dst[3u * i + 1u] = static_cast<uint32_t>(p.h);
    dst[3u * i + 2u] = static_cast<uint32_t>(p.w);
  }
}

void write_pool_pos3(const RopeState& rope, uint32_t pool_lo, uint32_t pool_hi, uint32_t kpool,
                     uint32_t* dst) noexcept {
  if (dst == nullptr || kpool == 0u) return;
  for (uint32_t b = pool_lo; b < pool_hi; ++b) {
    const Pos3 p = pos3_at(rope.spans, b * kpool);
    dst[3u * b + 0u] = static_cast<uint32_t>(p.t);
    dst[3u * b + 1u] = static_cast<uint32_t>(p.h);
    dst[3u * b + 2u] = static_cast<uint32_t>(p.w);
  }
}

Result<ChunkVision> plan_chunk(const VisionInput& in, std::span<const uint32_t> window_tokens,
                               uint32_t pos0, uint32_t prompt_len, uint32_t kpool) {
  ChunkVision out;
  // Text-only: one empty-span check per chunk, then today's path. Rows without a span are still
  // a count mismatch, never silently dropped.
  if (in.spans.empty()) {
    if ((in.rows && !in.rows->empty()) || !in.span_rows.empty()) {
      return Result<ChunkVision>::Err(ErrorCode::INVALID_ARGUMENT,
                                     "vision rows supplied without a span");
    }
    return Result<ChunkVision>::Ok(std::move(out));
  }
  auto vr = in.validate();
  if (!vr.ok()) return Result<ChunkVision>::Err(vr.error(), vr.message());
  if (kpool == 0u) {
    return Result<ChunkVision>::Err(ErrorCode::INVALID_ARGUMENT, "kpool must be >= 1");
  }

  // A decode step starts at or after the end of the prompt: the request is then as long as the window.
  const uint64_t window_end = static_cast<uint64_t>(pos0) + window_tokens.size();
  const uint32_t request_len = (prompt_len != 0u && pos0 >= prompt_len) ? static_cast<uint32_t>(window_end)
                                                                        : prompt_len;
  auto pr = plan_positions(window_tokens, in.spans, pos0, request_len);
  if (!pr.ok()) return Result<ChunkVision>::Err(pr.error(), pr.message());
  const PositionPlan& plan = pr.value();

  out.mode = plan.chunk.mode;
  out.offset = plan.chunk.offset;
  plan_row_copies(in.spans, pos0, static_cast<uint32_t>(window_tokens.size()), &out.copies);

  const size_t T = window_tokens.size();
  out.pos3.resize(3u * T);
  for (size_t i = 0; i < T; ++i) {
    out.pos3[3u * i + 0u] = static_cast<uint32_t>(plan.pos3[i].t);
    out.pos3[3u * i + 1u] = static_cast<uint32_t>(plan.pos3[i].h);
    out.pos3[3u * i + 2u] = static_cast<uint32_t>(plan.pos3[i].w);
  }

  RopeState rope;
  rope.set(in.spans);
  out.pool_lo = pos0 / kpool;
  out.pool_hi = static_cast<uint32_t>((static_cast<uint64_t>(pos0) + T) / kpool);
  out.pool_pos3.resize(3u * static_cast<size_t>(out.pool_hi - out.pool_lo));
  for (uint32_t b = out.pool_lo; b < out.pool_hi; ++b) {
    const Pos3 p = pos3_at(rope.spans, b * kpool);
    const size_t j = b - out.pool_lo;
    out.pool_pos3[3u * j + 0u] = static_cast<uint32_t>(p.t);
    out.pool_pos3[3u * j + 1u] = static_cast<uint32_t>(p.h);
    out.pool_pos3[3u * j + 2u] = static_cast<uint32_t>(p.w);
  }
  return Result<ChunkVision>::Ok(std::move(out));
}

// ---- Command-line pictures ----

namespace {

constexpr uint32_t kMaxGridSide = 65536u;

bool parse_grid_side(std::string_view text, uint32_t* out) {
  if (text.empty() || text.size() > 9u) return false;
  uint64_t v = 0;
  for (char c : text) {
    if (c < '0' || c > '9') return false;
    v = v * 10u + static_cast<uint64_t>(c - '0');
  }
  if (v == 0u || v > kMaxGridSide) return false;
  *out = static_cast<uint32_t>(v);
  return true;
}

bool grid_is_usable(const MediaGrid& g) noexcept {
  return g.grid_t == 1u && g.grid_h != 0u && g.grid_w != 0u && g.grid_h <= kMaxGridSide &&
         g.grid_w <= kMaxGridSide && (g.grid_h % kSpatialMerge) == 0u &&
         (g.grid_w % kSpatialMerge) == 0u;
}

Result<MediaGrid> bad_grid(std::string_view text) {
  return Result<MediaGrid>::Err(ErrorCode::INVALID_ARGUMENT,
                                "vision grid must be two positive even numbers HxW (got '" +
                                    std::string(text) + "')");
}

}  // namespace

Result<MediaGrid> parse_grid(std::string_view text) {
  const size_t x = text.find_first_of("xX");
  if (x == std::string_view::npos) return bad_grid(text);
  MediaGrid g{};
  if (!parse_grid_side(text.substr(0, x), &g.grid_h) ||
      !parse_grid_side(text.substr(x + 1u), &g.grid_w)) {
    return bad_grid(text);
  }
  if (!grid_is_usable(g)) return bad_grid(text);
  return Result<MediaGrid>::Ok(g);
}

uint64_t expected_row_floats(const MediaGrid& grid) noexcept {
  if (!grid_is_usable(grid)) return 0ull;
  return static_cast<uint64_t>(placeholder_count(grid.grid_t, grid.grid_h, grid.grid_w)) *
         kHiddenSize;
}

Result<void> check_rows_bytes(uint64_t bytes, const MediaGrid& grid) {
  const uint64_t floats = expected_row_floats(grid);
  if (floats == 0ull) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "malformed vision grid");
  }
  if (bytes != floats * sizeof(float)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "rows file holds " + std::to_string(bytes / sizeof(float)) +
                                 " float32 values, the grid needs " + std::to_string(floats));
  }
  return Result<void>::Ok();
}

Result<std::vector<float>> read_rows_file(const std::string& path, const MediaGrid& grid) {
  std::ifstream in(path, std::ios::binary);
  if (!in.is_open()) {
    return Result<std::vector<float>>::Err(ErrorCode::IO_ERROR, "cannot open rows file: " + path);
  }
  in.seekg(0, std::ios::end);
  const std::streamoff size = in.tellg();
  if (size < 0) {
    return Result<std::vector<float>>::Err(ErrorCode::IO_ERROR, "cannot size rows file: " + path);
  }
  in.seekg(0, std::ios::beg);
  const auto chk = check_rows_bytes(static_cast<uint64_t>(size), grid);
  if (!chk.ok()) {
    return Result<std::vector<float>>::Err(chk.error(), path + ": " + chk.message());
  }
  std::vector<float> rows(static_cast<size_t>(size) / sizeof(float));
  in.read(reinterpret_cast<char*>(rows.data()), static_cast<std::streamsize>(size));
  if (!in) {
    return Result<std::vector<float>>::Err(ErrorCode::IO_ERROR, "short read on rows file: " + path);
  }
  return Result<std::vector<float>>::Ok(std::move(rows));
}

uint64_t rows_digest(std::span<const float> rows) noexcept {
  uint64_t h = 0xcbf29ce484222325ull;
  const auto* bytes = reinterpret_cast<const unsigned char*>(rows.data());
  const size_t n = rows.size() * sizeof(float);
  for (size_t i = 0; i < n; ++i) {
    h ^= bytes[i];
    h *= 0x100000001b3ull;
  }
  return h;
}

Result<std::vector<MessagePart>> build_chat_parts(std::string_view prompt,
                                                  std::span<const MediaGrid> grids,
                                                  bool thinking) {
  constexpr std::string_view kMarker = "<image>";
  if (prompt.empty()) {
    return Result<std::vector<MessagePart>>::Err(ErrorCode::INVALID_ARGUMENT, "empty prompt");
  }
  std::vector<std::string_view> runs;
  std::vector<size_t> marker_after;  // index of the text run each marker follows
  size_t pos = 0;
  for (;;) {
    const size_t at = prompt.find(kMarker, pos);
    runs.push_back(prompt.substr(pos, at == std::string_view::npos ? std::string_view::npos
                                                                   : at - pos));
    if (at == std::string_view::npos) break;
    marker_after.push_back(runs.size() - 1u);
    pos = at + kMarker.size();
  }
  if (marker_after.size() != grids.size()) {
    return Result<std::vector<MessagePart>>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "the prompt has " + std::to_string(marker_after.size()) + " <image> marker(s) but " +
            std::to_string(grids.size()) + " picture(s) were given");
  }

  std::vector<MessagePart> parts;
  auto scaffold = [&parts](std::string_view text) {
    MessagePart p{};
    p.kind = MessagePart::Kind::ScaffoldText;
    p.text = std::string(text);
    parts.push_back(std::move(p));
  };
  auto data = [&parts](std::string_view text) {
    if (text.empty()) return;  // the reference emits no segment for empty text
    MessagePart p{};
    p.kind = MessagePart::Kind::DataText;
    p.text = std::string(text);
    parts.push_back(std::move(p));
  };

  scaffold("<|im_start|>system\n");
  data(std::string("Reasoning effort is set to ") + (thinking ? "high" : "off") + ".");
  scaffold("<|im_end|>\n");
  scaffold("<|im_start|>user\n");
  size_t image = 0;
  for (size_t i = 0; i < runs.size(); ++i) {
    data(runs[i]);
    if (image < marker_after.size() && marker_after[image] == i) {
      MessagePart p{};
      p.kind = MessagePart::Kind::Image;
      p.grid = grids[image];
      parts.push_back(std::move(p));
      ++image;
    }
  }
  scaffold("<|im_end|>\n");
  scaffold("<|im_start|>assistant\n");
  scaffold("<think>");
  if (!thinking) scaffold("</think>");
  return Result<std::vector<MessagePart>>::Ok(std::move(parts));
}

Result<VisionInput> make_vision_input(std::span<const VisionSpan> spans,
                                      std::vector<std::vector<float>> rows_per_picture) {
  if (spans.size() != rows_per_picture.size()) {
    return Result<VisionInput>::Err(ErrorCode::INVALID_ARGUMENT,
                                    "one rows block per picture is required (" +
                                        std::to_string(spans.size()) + " span(s), " +
                                        std::to_string(rows_per_picture.size()) + " block(s))");
  }
  uint64_t total = 0;
  for (size_t i = 0; i < spans.size(); ++i) {
    const uint64_t need = static_cast<uint64_t>(spans[i].tok_len) * kHiddenSize;
    if (rows_per_picture[i].size() != need) {
      return Result<VisionInput>::Err(ErrorCode::INVALID_ARGUMENT,
                                      "picture " + std::to_string(i) + " holds " +
                                          std::to_string(rows_per_picture[i].size()) +
                                          " floats, its span needs " + std::to_string(need));
    }
    total += need;
  }
  auto rows = std::make_shared<std::vector<float>>();
  rows->reserve(static_cast<size_t>(total));
  for (const std::vector<float>& block : rows_per_picture) {
    rows->insert(rows->end(), block.begin(), block.end());
  }
  VisionInput in;
  in.spans.assign(spans.begin(), spans.end());
  in.rows = std::move(rows);
  const auto v = in.validate();
  if (!v.ok()) return Result<VisionInput>::Err(v.error(), v.message());
  return Result<VisionInput>::Ok(std::move(in));
}

}  // namespace arcjet::vision
