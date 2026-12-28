#pragma once

// V05 (ADR-0010 sections 1, 2 and 3): what the engine needs to run a chunk, a decode step or an
// MTP pass of a request that carries pictures.
//
// The engine owns no vision logic: it asks this header for the row copies that replace the
// placeholder embeddings, for the per-row (t, h, w) rope angles, and for the per-pool angles of
// the pooled indexer keys. Everything here is host-only and has no GPU types, so it is tested
// without a device.

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "arcjet/types.h"
#include "vision_positions.h"
#include "vision_prompt.h"
#include "vision_spans.h"

namespace arcjet::vision {

/// The vision payload of one request, as the server hands it to the engine. It travels with the
/// request through park, unpark, chunked prefill and slot switches. Empty (no spans) is exactly
/// today's text-only path.
struct VisionInput {
  std::vector<VisionSpan> spans;                 ///< ascending tok_begin, non-overlapping
  std::shared_ptr<const std::vector<float>> rows;  ///< sum(tok_len) x kHiddenSize, in span order
  /// V07: the same rows, one block per span, instead of `rows` (which is then null). The blocks are
  /// shared with the picture store: a request with many pictures needs no copy of its own.
  std::vector<std::shared_ptr<const std::vector<float>>> span_rows;

  /// The cache key of each span's rows (`compute_span_digest`), when the owner of the rows knows it
  /// already; empty = the engine computes them (75 ms per Full HD picture).
  std::vector<Digest128> span_keys;
  bool rows_released = false;  ///< see `release_rows`

  /// The whole prompt is read: nothing copies from the rows any more. The spans stay, every later
  /// row's angle depends on them.
  void release_rows() noexcept {
    rows = nullptr;
    span_rows.clear();
    rows_released = !spans.empty();
  }

  /// First float of span `i`, or nullptr when its rows are missing or too short.
  const float* rows_of_span(size_t i) const noexcept;

  bool empty() const noexcept { return spans.empty(); }

  /// Floats `rows` must hold: sum over spans of tok_len * kHiddenSize.
  uint64_t row_floats() const noexcept;

  /// Count check of ADR-0010 section 1.2: a mismatch is a request error, never a partial fill.
  /// A span list with a null `rows` is a mismatch too.
  Result<void> validate() const;
};

/// One device copy: `rows` rows of span `span_index` starting at row `src_row` go to chunk
/// row `dst_row` (chunk row = token index - pos0).
struct RowCopy {
  uint32_t dst_row = 0u;
  uint32_t span_index = 0u;
  uint32_t src_row = 0u;
  uint32_t rows = 0u;
};

/// Copies for the token window [pos0, pos0 + T), ascending by dst_row. Appends to `out` and
/// returns the number of copies. Zero for a text-only window.
uint32_t plan_row_copies(std::span<const VisionSpan> spans, uint32_t pos0, uint32_t T,
                         std::vector<RowCopy>* out);

/// Host pointer to the first float `c` copies from, or nullptr when the rows are missing.
const float* copy_source(const VisionInput& in, const RowCopy& c) noexcept;

/// The 3-axis rope position of absolute token index `idx` of a conversation described by
/// `spans` (same rule as plan_positions, for one token outside any planned window).
Pos3 pos3_at(std::span<const VisionSpan> spans, uint32_t idx) noexcept;

/// Conversation-level rope state. It must survive park / unpark, slot switches, rejected drafts
/// and a second turn, because every later row's angle depends on it.
struct RopeState {
  std::vector<VisionSpan> spans;  ///< conversation spans, absolute token indices
  int32_t delta = 0;              ///< total_offset(spans): decode rows use row + delta

  bool active() const noexcept { return delta != 0 || !spans.empty(); }
  void set(std::vector<VisionSpan> s) {
    spans = std::move(s);
    delta = total_offset(spans);
  }
  void clear() noexcept {
    spans.clear();
    delta = 0;
  }
};

/// Everything one prefill chunk or MTP prompt batch needs.
struct ChunkVision {
  ChunkMode mode = ChunkMode::Legacy;  ///< Legacy: today's kernels and arguments, unchanged
  int32_t offset = 0;
  std::vector<RowCopy> copies;         ///< image rows to write over the placeholder embeddings
  std::vector<uint32_t> pos3;          ///< [3 * T] (t, h, w) per row; empty in Legacy
  uint32_t pool_lo = 0u;               ///< first pooled indexer block completed by the window
  uint32_t pool_hi = 0u;               ///< one past the last
  std::vector<uint32_t> pool_pos3;     ///< [3 * (pool_hi - pool_lo)], entry pool - pool_lo
};

/// Plan the token window [pos0, pos0 + window_tokens.size()) of a request. `prompt_len` is the
/// whole prompt length (0 = the window ends the prompt); a window at or after its end is a decode step.
///
/// Errors (INVALID_ARGUMENT) on a count mismatch between rows and spans, a malformed span list,
/// or token ids that disagree with the spans. No state is changed by an error.
Result<ChunkVision> plan_chunk(const VisionInput& in, std::span<const uint32_t> window_tokens,
                               uint32_t pos0, uint32_t prompt_len, uint32_t kpool);

/// (t, h, w) for text rows [row0, row0 + rows) of a conversation with rope offset `delta`
/// (decode, MTP draft, MTP verify). Writes [3 * rows] uint32.
void fill_text_pos3(uint32_t* dst, uint32_t rows, uint32_t row0, int32_t delta) noexcept;

/// Exact (t, h, w) for logical rows [row0, row0 + rows) of a conversation described by `rope`:
/// uses `pos3_at(rope.spans, row0 + i)` so both prompt image spans and post-image decode/draft/
/// verify/upkeep rows get exact 3-axis positions with zero heap allocations.
void fill_rope_pos3(const RopeState& rope, uint32_t row0, uint32_t rows, uint32_t* dst) noexcept;

/// Pooled-key angles for the absolute pool blocks [pool_lo, pool_hi) of a conversation: block b
/// rotates with the 3-axis position of its first member (token b * kpool), the settled rule of
/// ADR-0010 section 8.1. Writes dst[3 * b ..] (indexed by absolute pool block).
void write_pool_pos3(const RopeState& rope, uint32_t pool_lo, uint32_t pool_hi, uint32_t kpool,
                     uint32_t* dst) noexcept;

/// How the rows of one decode batch may be grouped.
struct BatchVisionPlan {
  std::vector<uint32_t> batched;  ///< rows admitted to the shared batched GPU graph, ascending
  std::vector<uint32_t> single;   ///< overflow picture rows that run solo, ascending
};

/// Legacy V05 helper: every picture row goes to `single`, every text row to `batched`.
BatchVisionPlan plan_batch_vision(std::span<const bool> row_has_picture);

/// Maximum concurrent picture rows that fit in the batched M-RoPE `pool_pos3` USM_Host budget.
/// Picture row 0 reuses the solo `vision_pool_pos3_` buffer (0 extra bytes), so at least 1
/// picture row always fits when `max_batch_rows >= 1`; additional simultaneous picture rows
/// share `soft_budget_bytes` (default 4 MiB, keeping total USM_Host well under ADR-0003's 16 MiB).
uint32_t compute_batched_vision_pool_cap(uint32_t max_context_rows,
                                         uint32_t kpool,
                                         uint32_t max_batch_rows,
                                         uint64_t soft_budget_bytes = (4ULL << 20)) noexcept;

/// Group the rows of a decode batch allowing up to `max_picture_rows` simultaneous picture
/// conversations into `batched` alongside all text conversations (preserving ascending order).
/// Any excess picture rows beyond `max_picture_rows` spill into `single` (solo MTP).
BatchVisionPlan plan_batch_vision_with_cap(std::span<const bool> row_has_picture,
                                           uint32_t max_picture_rows);

/// True when `id` may never be proposed as a draft token (ADR-0010 section 3).
constexpr bool is_forbidden_draft_id(uint32_t id) noexcept {
  return is_media_placeholder_id(id);
}

// ---- Command-line pictures: `arcjet-run --vision-rows <file> --vision-grid HxW --prompt ...` ----
//
// The coordinator runs pictures through the engine before the server exists, so the command line
// builds the request the server will: the chat layout of the model's own prompt encoder
// (encoding_qwen4.py) plus one raw float32 rows file per picture. Host-only, no GPU types.

/// Parse `--vision-grid HxW`: patch rows x patch columns before the 2x2 spatial merge, so the
/// picture needs H*W/4 placeholder tokens and its rows file holds H*W/4 x 2048 float32 values.
/// Errors (INVALID_ARGUMENT) on anything that is not two positive even numbers <= 65536.
Result<MediaGrid> parse_grid(std::string_view text);

/// Floats one rows file must hold for `grid` (0 for a malformed grid).
uint64_t expected_row_floats(const MediaGrid& grid) noexcept;

/// A rows file is raw float32 with no header: its byte size must be exactly
/// `expected_row_floats(grid) * 4`. A short or long file is a count mismatch, never a partial fill.
Result<void> check_rows_bytes(uint64_t bytes, const MediaGrid& grid);

/// Read one raw float32 rows file. IO_ERROR when it cannot be opened or read, INVALID_ARGUMENT
/// when its size is not exactly the grid's.
Result<std::vector<float>> read_rows_file(const std::string& path, const MediaGrid& grid);

/// FNV-1a 64 over the raw bytes of one picture's rows: the per-picture digest of its span.
uint64_t rows_digest(std::span<const float> rows) noexcept;

/// The message parts of one chat turn with pictures, in the layout of encoding_qwen4.py: the
/// system turn carrying the reasoning effort, the user turn whose every `<image>` marker becomes
/// one Image part with the next grid of `grids` (the text between markers stays data, so a typed
/// `<|image_pad|>` is text and never a placeholder), and the generation prompt.
/// `thinking == false` is the reference's `enable_thinking=False`: effort "off" and a prefilled
/// empty think block; `true` is effort "high" and an open think block.
/// A prompt without a marker is text-only and needs no grid. Errors (INVALID_ARGUMENT) on an
/// empty prompt or a marker count that differs from the number of grids.
Result<std::vector<MessagePart>> build_chat_parts(std::string_view prompt,
                                                  std::span<const MediaGrid> grids,
                                                  bool thinking);

/// The engine payload for `spans` and one row block per picture, in span order. Errors when the
/// block count differs from the span count or a block is not `tok_len * 2048` floats.
Result<VisionInput> make_vision_input(std::span<const VisionSpan> spans,
                                      std::vector<std::vector<float>> rows_per_picture);

}  // namespace arcjet::vision
