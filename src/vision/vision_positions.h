// Three-axis position planning for Qwen4 (ADR-0010 sections 2 and 8.1).
//
// Reference rule: transformers Qwen3_5MoeModel.get_rope_index and get_vision_position_ids
// (modeling_qwen3_5_moe.py:1455-1604). Text tokens advance all three axes by one; an image
// or video patch starts at current_pos and uses (start, start + row, start + col), flattened
// t major, h, w fastest; text after a span continues at start + max(H, W). The decode offset
// is delta = max(all positions) + 1 - prompt_len = sum over spans of max(H, W) - H * W.
//
// Pooled indexer key rule (settled in V04 from llama.cpp): the QSA pooled key of a block is
// rotated to the 3-axis M-RoPE position of the block's first token
// (llama.cpp/src/llama-memory-hybrid-idx.cpp:884-890, src/models/qwen4exp.cpp:823-866).

#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "arcjet/types.h"
#include "vision_spans.h"

namespace arcjet::vision {

/// Which kernel family serves one prefill chunk or one decode step.
enum class ChunkMode : uint8_t {
  Legacy = 0,  ///< no span and offset 0: today's kernels and arguments, unchanged
  Offset = 1,  ///< all rows are text but the rope position is row + offset
  Axes = 2,    ///< at least one row is a media row: full (t, h, w) from pos3
};

struct ChunkPlan {
  ChunkMode mode = ChunkMode::Legacy;
  /// For Offset: rope position minus global row index for every row in the chunk.
  /// For Axes: prefix offset of spans that end at or before the window start; the per-row
  /// angles are pos3 and are authoritative. 0 in Legacy.
  int32_t offset = 0;
};

/// One token's rope position on the temporal, height and width axes.
struct Pos3 {
  int32_t t = 0;
  int32_t h = 0;
  int32_t w = 0;
};

/// Pooled indexer key position rule (ADR-0010 section 8.1; V04 settled it).
enum class PooledKeyRule : uint8_t {
  /// Settled by llama.cpp: rotate the pooled key to the 3-axis M-RoPE position of the
  /// block's first member (llama-memory-hybrid-idx.cpp:884-890).
  FirstTokenAxes = 0,
  /// Today's behaviour: block row index, extended by the text offset for text blocks.
  RowIndex = 1,
  /// No rotation for blocks whose first token lies inside a media span.
  UnrotatedInSpan = 2,
};

/// The rule that matches the reference (llama.cpp qwen4exp).
inline constexpr PooledKeyRule kPooledKeyRule = PooledKeyRule::FirstTokenAxes;

struct PooledKeyPosition {
  Pos3 pos{};
  bool rotate = true;  ///< false only for PooledKeyRule::UnrotatedInSpan inside a span
};

/// Result of planning one window (whole prompt or one prefill chunk).
struct PositionPlan {
  ChunkPlan chunk{};             ///< Legacy / Offset / Axes decision for this window
  std::vector<Pos3> pos3;        ///< one (t, h, w) per token in the window
  int32_t delta = 0;             ///< decode offset: max position + 1 - prompt_len
  PooledKeyRule pooled_key_rule = kPooledKeyRule;
  uint32_t tok_begin = 0u;       ///< global index of the first token in the window
  uint32_t tok_count = 0u;       ///< tokens in the window

  /// Settled pooled-key position for a block whose first token is row
  /// `first_row_in_window` of this window.
  PooledKeyPosition pooled_key(uint32_t first_row_in_window,
                                bool first_row_in_span = false) const noexcept;
};

/// Contribution of one span to the rope offset: the reference advances the position by
/// max(H, W) while the span consumes H * W tokens (modeling_qwen3_5_moe.py:1596).
inline int32_t span_offset(const VisionSpan& s) noexcept {
  const int64_t h = static_cast<int64_t>(s.grid_h / kSpatialMerge);
  const int64_t w = static_cast<int64_t>(s.grid_w / kSpatialMerge);
  const int64_t d = (h > w ? h : w) - h * w;
  return static_cast<int32_t>(d);
}

/// Total rope offset of a request: additive over spans.
inline int32_t total_offset(std::span<const VisionSpan> spans) noexcept {
  int64_t d = 0;
  for (const VisionSpan& s : spans) d += span_offset(s);
  return static_cast<int32_t>(d);
}

inline int32_t total_offset(const std::vector<VisionSpan>& spans) noexcept {
  return total_offset(std::span<const VisionSpan>(spans.data(), spans.size()));
}

/// Plan rope positions for the token window [tok_pos0, tok_pos0 + tokens.size()) of a
/// prompt described by spans. Streaming-friendly: a window may start inside a span, and
/// every split of the prompt concatenates to the whole-prompt plan.
///
/// tokens holds only this window's token ids. spans holds all request spans with absolute
/// tok_begin. prompt_len is the full request length; 0 means the window ends the prompt
/// (prompt_len = tok_pos0 + tokens.size()). delta is computed from the spans and is the
/// same for every window of one request.
///
/// Returns INVALID_ARGUMENT when a span is malformed (grid not divisible by the merge size,
/// tok_len inconsistent with the grid, unsorted/overlapping, outside the prompt) or when
/// the token ids disagree with the spans (a span covers a non-placeholder token, or a
/// placeholder id appears outside a span).
Result<PositionPlan> plan_positions(std::span<const uint32_t> tokens,
                                    std::span<const VisionSpan> spans,
                                    uint32_t tok_pos0 = 0u, uint32_t prompt_len = 0u);

/// Pooled indexer key position of the block whose first token is row
/// `first_row_in_window` of `plan`. `first_row_in_span` says whether that token is a
/// media placeholder token (inside a span).
PooledKeyPosition pooled_key_position(const PositionPlan& plan, uint32_t first_row_in_window,
                                      bool first_row_in_span = false,
                                      PooledKeyRule rule = kPooledKeyRule) noexcept;

/// Same, looking `first_row_in_span` up in `spans` (request-level absolute tok_begin).
PooledKeyPosition pooled_key_position(const PositionPlan& plan, std::span<const VisionSpan> spans,
                                      uint32_t first_row_in_window,
                                      PooledKeyRule rule = kPooledKeyRule) noexcept;

}  // namespace arcjet::vision
