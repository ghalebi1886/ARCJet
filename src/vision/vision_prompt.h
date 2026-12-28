// Placeholder expansion for images and video (ADR-0010 sections 1.2 and 6).
//
// The reference model's own prompt encoder (encoding_qwen4.py:67-72, 702-709) renders an
// image content part as one special segment "<|vision_start|><|image_pad|><|vision_end|>"
// and a video part as "<|vision_start|><|video_pad|><|vision_end|>". User data is tokenized
// with allow_special=False (encoding_qwen4.py:361-367, 687-717), so a literal
// "<|image_pad|>" typed by a user stays ordinary tokens and is never a placeholder.
// Qwen3VLProcessor expands each placeholder to grid.prod() // merge_size**2 tokens and
// replaces the video placeholder with one timestamp + bracketed patch per temporal patch
// (transformers processing_qwen3_vl.py:83-131).

#pragma once

#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string>
#include <string_view>
#include <vector>

#include "arcjet/types.h"
#include "vision_spans.h"

namespace arcjet::vision {

/// Patch grid of one image or video before the 2x2 spatial merge.
struct MediaGrid {
  uint32_t grid_t = 1u;  ///< temporal patches (image: 1; video: sampled frames / 2)
  uint32_t grid_h = 0u;  ///< patch rows before the merge
  uint32_t grid_w = 0u;  ///< patch columns before the merge
};

/// Placeholder tokens one grid needs in total: grid_t * (grid_h/2) * (grid_w/2).
inline uint32_t placeholder_count(uint32_t grid_t, uint32_t grid_h, uint32_t grid_w) noexcept {
  return grid_t * (grid_h / kSpatialMerge) * (grid_w / kSpatialMerge);
}

/// One temporal patch of a video needs this many placeholder tokens.
inline uint32_t video_patch_count(uint32_t grid_h, uint32_t grid_w) noexcept {
  return (grid_h / kSpatialMerge) * (grid_w / kSpatialMerge);
}

/// The reference prints one timestamp per temporal patch as "<{t:.1f} seconds>"
/// (transformers processing_qwen3_vl.py:118-120, 213-224).
std::string format_timestamp(double seconds);

/// Replace the single placeholder at `at` with `count` copies of its id (low-level helper
/// kept from the V01 sketch; requires tokens[at] == kImageTokenId).
void expand_image_placeholder(std::vector<uint32_t>& tokens, size_t at, uint32_t count);

/// Append one temporal patch of a video: timestamp text tokens, <|vision_start|>, count
/// copies of <|video_pad|>, <|vision_end|> (ADR-0010 section 6).
void append_video_patch(std::vector<uint32_t>& tokens,
                        const std::vector<uint32_t>& timestamp_tokens, uint32_t count);

/// Tokenize callback. `allow_special` follows encoding_qwen4.py: false for user data,
/// true only for protocol scaffolding.
using TokenizeFn =
    std::function<Result<std::vector<uint32_t>>(std::string_view text, bool allow_special)>;

/// One piece of a message in order. Media are structural parts, never recognised by
/// searching token ids or strings, so user text cannot inject a placeholder.
struct MessagePart {
  enum class Kind : uint8_t { DataText, ScaffoldText, Image, Video };
  Kind kind = Kind::DataText;
  std::string text;                      ///< owned (a view here dangled in optimised builds); DataText / ScaffoldText bytes
  MediaGrid grid{};                      ///< Image / Video grid (pre-merge patch counts)
  std::vector<double> timestamps;        ///< Video: exactly grid_t timestamps in seconds
  Digest128 digest{};                    ///< Image: copied into VisionSpan; Video fallback when patch_digests is empty (salted per patch p > 0 if non-zero)
  std::vector<Digest128> patch_digests;  ///< Video: optional per-patch digests (size must equal grid_t when non-empty)
};

/// Token ids plus the spans the engine needs for the same message.
struct ExpandedPrompt {
  std::vector<uint32_t> tokens;
  std::vector<VisionSpan> spans;
};

/// Turn an ordered message (text, scaffolding, images, videos) into token ids and spans.
///
/// DataText is tokenized with allow_special=false and ScaffoldText with allow_special=true.
/// Image emits <|vision_start|> + count x <|image_pad|> + <|vision_end|> and one span.
/// Video emits per temporal patch: <{t:.1f} seconds> + <|vision_start|> + patch_count x
/// <|video_pad|> + <|vision_end|>; one span with grid_t=1 per patch (get_rope_index splits
/// the video grid into one grid per temporal patch, modeling_qwen3_5_moe.py:1539-1541).
///
/// Errors (INVALID_ARGUMENT) on malformed grids, a timestamp count that does not equal
/// grid_t, a tokenizer error, a vision control id produced while tokenizing text, or an
/// image carrying timestamps.
Result<ExpandedPrompt> expand_message(std::span<const MessagePart> parts,
                                      const TokenizeFn& tokenize);

/// Expand N image placeholders in an already-tokenized template prompt.
/// `placeholder_indices` lists the template token index of each single <|image_pad|>
/// placeholder, ascending; `image_grids` holds one grid per image (sizes must match).
/// Each placeholder must be bracketed by <|vision_start|> (index - 1) and <|vision_end|>
/// (index + 1) and is replaced by placeholder_count(grid) copies of kImageTokenId.
/// Errors on any count mismatch, a missing/wrong bracket, an index that is not a
/// placeholder, a malformed grid, or any image/video placeholder token left outside the
/// listed slots (so text that tokenized to a placeholder id is an error, never expanded).
Result<ExpandedPrompt> expand_image_placeholders(std::span<const uint32_t> template_tokens,
                                                 std::span<const uint32_t> placeholder_indices,
                                                 std::span<const MediaGrid> image_grids);

}  // namespace arcjet::vision
