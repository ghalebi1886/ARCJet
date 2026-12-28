#include "vision_positions.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>

namespace arcjet::vision {
namespace {

struct GridShape {
  uint32_t h = 0;
  uint32_t w = 0;
  uint64_t tokens = 0;
};

bool parse_grid(const VisionSpan& span, GridShape& out) {
  if (span.grid_t == 0u || span.grid_h == 0u || span.grid_w == 0u) return false;
  if ((span.grid_h % kSpatialMerge) != 0u || (span.grid_w % kSpatialMerge) != 0u) return false;
  out.h = span.grid_h / kSpatialMerge;
  out.w = span.grid_w / kSpatialMerge;
  const uint64_t cells = static_cast<uint64_t>(span.grid_t) * out.h * out.w;
  if (cells != static_cast<uint64_t>(span.tok_len)) return false;
  out.tokens = cells;
  return true;
}

bool validate_spans(std::span<const VisionSpan> spans, uint64_t prompt_len) {
  uint64_t previous_end = 0;
  for (size_t i = 0; i < spans.size(); ++i) {
    const VisionSpan& span = spans[i];
    GridShape shape;
    if (!parse_grid(span, shape)) return false;
    if (i > 0u && span.tok_begin < previous_end) return false;
    const uint64_t end = static_cast<uint64_t>(span.tok_begin) + shape.tokens;
    if (end > prompt_len) return false;
    if (end > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) return false;
    previous_end = end;
  }
  return true;
}

bool validate_tokens(std::span<const uint32_t> tokens, uint64_t window_begin,
                     std::span<const VisionSpan> spans) {
  size_t s = 0;
  while (s < spans.size()) {
    const uint64_t end = static_cast<uint64_t>(spans[s].tok_begin) + spans[s].tok_len;
    if (end > window_begin) break;
    ++s;
  }
  for (size_t i = 0; i < tokens.size(); ++i) {
    const uint64_t idx = window_begin + i;
    while (s < spans.size()) {
      const uint64_t end = static_cast<uint64_t>(spans[s].tok_begin) + spans[s].tok_len;
      if (end > idx) break;
      ++s;
    }
    bool inside = false;
    if (s < spans.size()) {
      const uint64_t begin = spans[s].tok_begin;
      const uint64_t end = begin + spans[s].tok_len;
      inside = idx >= begin && idx < end;
    }
    if (inside ? !is_media_placeholder_id(tokens[i]) : is_media_placeholder_id(tokens[i])) {
      return false;
    }
  }
  return true;
}

}  // namespace

Result<PositionPlan> plan_positions(std::span<const uint32_t> tokens,
                                    std::span<const VisionSpan> spans,
                                    uint32_t tok_pos0, uint32_t prompt_len) {
  const uint64_t window_begin = tok_pos0;
  const uint64_t tokens_len = tokens.size();
  const uint64_t window_end = window_begin + tokens_len;
  const uint64_t full_len = prompt_len == 0u ? window_end : static_cast<uint64_t>(prompt_len);
  if (window_end > full_len) {
    return Result<PositionPlan>::Err(ErrorCode::INVALID_ARGUMENT,
                                     "token window extends past prompt_len");
  }
  if (!validate_spans(spans, full_len)) {
    return Result<PositionPlan>::Err(ErrorCode::INVALID_ARGUMENT, "malformed vision span list");
  }
  if (!validate_tokens(tokens, window_begin, spans)) {
    return Result<PositionPlan>::Err(ErrorCode::INVALID_ARGUMENT,
                                     "token ids disagree with vision spans");
  }

  PositionPlan plan;
  plan.pos3.assign(tokens.size(), Pos3{});
  plan.delta = total_offset(spans);
  plan.pooled_key_rule = kPooledKeyRule;
  plan.tok_begin = tok_pos0;
  plan.tok_count = static_cast<uint32_t>(tokens.size());

  int64_t prefix = 0;
  bool overlaps = false;
  for (const VisionSpan& span : spans) {
    const uint64_t begin = span.tok_begin;
    const uint64_t end = begin + span.tok_len;
    if (end <= window_begin) {
      prefix += span_offset(span);
    } else if (tokens_len > 0u && begin < window_end && window_begin < end) {
      overlaps = true;
    }
  }
  const int32_t prefix_offset = static_cast<int32_t>(prefix);
  if (overlaps) {
    plan.chunk.mode = ChunkMode::Axes;
    plan.chunk.offset = prefix_offset;
  } else if (prefix_offset == 0) {
    plan.chunk.mode = ChunkMode::Legacy;
    plan.chunk.offset = 0;
  } else {
    plan.chunk.mode = ChunkMode::Offset;
    plan.chunk.offset = prefix_offset;
  }

  int64_t pos = 0;
  uint64_t cursor = 0;
  for (const VisionSpan& span : spans) {
    if (span.tok_begin >= window_end) break;
    const uint64_t begin = span.tok_begin;
    const uint64_t end = begin + span.tok_len;
    if (cursor < begin) {
      const uint64_t lo = std::max(cursor, window_begin);
      const uint64_t hi = std::min(begin, window_end);
      for (uint64_t idx = lo; idx < hi; ++idx) {
        const int64_t p = pos + static_cast<int64_t>(idx - cursor);
        plan.pos3[static_cast<size_t>(idx - window_begin)] = Pos3{
            static_cast<int32_t>(p), static_cast<int32_t>(p), static_cast<int32_t>(p)};
      }
      pos += static_cast<int64_t>(begin - cursor);
      cursor = begin;
    }
    const uint32_t gh = span.grid_h / kSpatialMerge;
    const uint32_t gw = span.grid_w / kSpatialMerge;
    const uint64_t hw = static_cast<uint64_t>(gh) * gw;
    const int64_t start = pos;
    const uint64_t lo = std::max(begin, window_begin);
    const uint64_t hi = std::min(end, window_end);
    for (uint64_t idx = lo; idx < hi; ++idx) {
      const uint64_t local = idx - begin;
      const uint64_t plane = local / hw;
      const uint64_t rem = local % hw;
      const uint64_t row = rem / gw;
      const uint64_t col = rem % gw;
      const int64_t t = start + static_cast<int64_t>(plane);
      const int64_t h = start + static_cast<int64_t>(row);
      const int64_t w = start + static_cast<int64_t>(col);
      plan.pos3[static_cast<size_t>(idx - window_begin)] = Pos3{
          static_cast<int32_t>(t), static_cast<int32_t>(h), static_cast<int32_t>(w)};
    }
    pos = start + static_cast<int64_t>(std::max(gh, gw));
    cursor = end;
  }
  if (cursor < window_end) {
    const uint64_t lo = std::max(cursor, window_begin);
    for (uint64_t idx = lo; idx < window_end; ++idx) {
      const int64_t p = pos + static_cast<int64_t>(idx - cursor);
      plan.pos3[static_cast<size_t>(idx - window_begin)] = Pos3{
          static_cast<int32_t>(p), static_cast<int32_t>(p), static_cast<int32_t>(p)};
    }
  }

  return Result<PositionPlan>::Ok(std::move(plan));
}

PooledKeyPosition pooled_key_position(const PositionPlan& plan, uint32_t first_row_in_window,
                                      bool first_row_in_span, PooledKeyRule rule) noexcept {
  if (first_row_in_window >= plan.pos3.size()) {
    return PooledKeyPosition{Pos3{}, false};
  }
  PooledKeyPosition out{};
  out.pos = plan.pos3[first_row_in_window];
  out.rotate = true;
  switch (rule) {
    case PooledKeyRule::FirstTokenAxes:
      return out;
    case PooledKeyRule::RowIndex:
      if (first_row_in_span) {
        const int64_t row =
            static_cast<int64_t>(plan.tok_begin) + static_cast<int64_t>(first_row_in_window);
        out.pos = Pos3{static_cast<int32_t>(row), static_cast<int32_t>(row),
                       static_cast<int32_t>(row)};
      }
      return out;
    case PooledKeyRule::UnrotatedInSpan:
      out.rotate = !first_row_in_span;
      return out;
  }
  return out;
}

PooledKeyPosition pooled_key_position(const PositionPlan& plan, std::span<const VisionSpan> spans,
                                      uint32_t first_row_in_window,
                                      PooledKeyRule rule) noexcept {
  if (first_row_in_window >= plan.pos3.size()) {
    return PooledKeyPosition{Pos3{}, false};
  }
  const uint64_t idx = static_cast<uint64_t>(plan.tok_begin) + first_row_in_window;
  bool in_span = false;
  for (const VisionSpan& span : spans) {
    const uint64_t begin = span.tok_begin;
    const uint64_t end = begin + span.tok_len;
    if (idx >= begin && idx < end) {
      in_span = true;
      break;
    }
  }
  return pooled_key_position(plan, first_row_in_window, in_span, rule);
}

PooledKeyPosition PositionPlan::pooled_key(uint32_t first_row_in_window,
                                           bool first_row_in_span) const noexcept {
  return pooled_key_position(*this, first_row_in_window, first_row_in_span, pooled_key_rule);
}

}  // namespace arcjet::vision
