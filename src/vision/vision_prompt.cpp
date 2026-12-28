#include "vision_prompt.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace arcjet::vision {
namespace {

Result<ExpandedPrompt> invalid(const char* msg) {
  return Result<ExpandedPrompt>::Err(ErrorCode::INVALID_ARGUMENT, msg);
}

bool valid_media_grid(const MediaGrid& grid) {
  if (grid.grid_t == 0u || grid.grid_h == 0u || grid.grid_w == 0u) return false;
  if ((grid.grid_h % kSpatialMerge) != 0u || (grid.grid_w % kSpatialMerge) != 0u) return false;
  const uint64_t count = static_cast<uint64_t>(grid.grid_t) *
                         static_cast<uint64_t>(grid.grid_h / kSpatialMerge) *
                         static_cast<uint64_t>(grid.grid_w / kSpatialMerge);
  return count <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
}

}  // namespace

std::string format_timestamp(double seconds) {
  std::ostringstream oss;
  oss.imbue(std::locale::classic());
  oss << '<' << std::fixed << std::setprecision(1) << seconds << " seconds>";
  return oss.str();
}

void expand_image_placeholder(std::vector<uint32_t>& tokens, size_t at, uint32_t count) {
  if (count <= 1u || at >= tokens.size() || tokens[at] != kImageTokenId) return;
  tokens.insert(tokens.begin() + static_cast<std::ptrdiff_t>(at) + 1,
                static_cast<size_t>(count) - 1u, kImageTokenId);
}

void append_video_patch(std::vector<uint32_t>& tokens,
                        const std::vector<uint32_t>& timestamp_tokens, uint32_t count) {
  tokens.insert(tokens.end(), timestamp_tokens.begin(), timestamp_tokens.end());
  tokens.push_back(kVisionStartTokenId);
  tokens.insert(tokens.end(), static_cast<size_t>(count), kVideoTokenId);
  tokens.push_back(kVisionEndTokenId);
}

Result<ExpandedPrompt> expand_message(std::span<const MessagePart> parts,
                                      const TokenizeFn& tokenize) {
  if (!tokenize) return invalid("tokenize callback is empty");

  ExpandedPrompt out;
  auto tokenize_and_append = [&](std::string_view text,
                                 bool allow_special) -> Result<void> {
    Result<std::vector<uint32_t>> tr = tokenize(text, allow_special);
    if (!tr.ok()) return Result<void>::Err(tr.error(), tr.message());
    for (uint32_t id : tr.value()) {
      if (is_vision_control_id(id)) {
        return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                                 "text tokenization produced a vision control token");
      }
    }
    out.tokens.insert(out.tokens.end(), tr.value().begin(), tr.value().end());
    return Result<void>::Ok();
  };

  for (const MessagePart& part : parts) {
    switch (part.kind) {
      case MessagePart::Kind::DataText: {
        auto tr = tokenize_and_append(part.text, false);
        if (!tr.ok()) return Result<ExpandedPrompt>::Err(tr.error(), tr.message());
        break;
      }
      case MessagePart::Kind::ScaffoldText: {
        auto tr = tokenize_and_append(part.text, true);
        if (!tr.ok()) return Result<ExpandedPrompt>::Err(tr.error(), tr.message());
        break;
      }
      case MessagePart::Kind::Image: {
        if (!part.timestamps.empty()) {
          return invalid("image part must not carry timestamps");
        }
        if (!part.patch_digests.empty()) {
          return invalid("image part must not carry patch_digests");
        }
        if (!valid_media_grid(part.grid)) return invalid("malformed image grid");
        const uint32_t count =
            placeholder_count(part.grid.grid_t, part.grid.grid_h, part.grid.grid_w);
        out.tokens.push_back(kVisionStartTokenId);
        VisionSpan span{};
        span.tok_begin = static_cast<uint32_t>(out.tokens.size());
        span.tok_len = count;
        span.grid_t = part.grid.grid_t;
        span.grid_h = part.grid.grid_h;
        span.grid_w = part.grid.grid_w;
        span.digest = part.digest;
        out.tokens.insert(out.tokens.end(), static_cast<size_t>(count), kImageTokenId);
        out.spans.push_back(span);
        out.tokens.push_back(kVisionEndTokenId);
        break;
      }
      case MessagePart::Kind::Video: {
        if (!valid_media_grid(part.grid)) return invalid("malformed video grid");
        if (part.timestamps.size() != static_cast<size_t>(part.grid.grid_t)) {
          return invalid("video timestamp count must equal grid_t");
        }
        if (!part.patch_digests.empty() &&
            part.patch_digests.size() != static_cast<size_t>(part.grid.grid_t)) {
          return invalid("video patch_digests count must equal grid_t");
        }
        const uint32_t patch = video_patch_count(part.grid.grid_h, part.grid.grid_w);
        for (uint32_t p = 0; p < part.grid.grid_t; ++p) {
          const double seconds = part.timestamps[p];
          if (!std::isfinite(seconds)) return invalid("video timestamp must be finite");
          const std::string ts_text = format_timestamp(seconds);
          auto tr = tokenize_and_append(ts_text, false);
          if (!tr.ok()) return Result<ExpandedPrompt>::Err(tr.error(), tr.message());
          out.tokens.push_back(kVisionStartTokenId);
          VisionSpan span{};
          span.tok_begin = static_cast<uint32_t>(out.tokens.size());
          span.tok_len = patch;
          span.grid_t = 1u;
          span.grid_h = part.grid.grid_h;
          span.grid_w = part.grid.grid_w;
          if (!part.patch_digests.empty()) {
            span.digest = part.patch_digests[p];
          } else if (!part.digest.is_zero() && p > 0u) {
            const uint64_t idx = static_cast<uint64_t>(p);
            span.digest = Digest128{
                part.digest.lo ^ (idx * 0x9e3779b97f4a7c15ull),
                part.digest.hi ^ (idx * 0xbf58476d1ce4e5b9ull),
            };
          } else {
            span.digest = part.digest;
          }
          out.tokens.insert(out.tokens.end(), static_cast<size_t>(patch), kVideoTokenId);
          out.spans.push_back(span);
          out.tokens.push_back(kVisionEndTokenId);
        }
        break;
      }
    }
  }
  return Result<ExpandedPrompt>::Ok(std::move(out));
}

Result<ExpandedPrompt> expand_image_placeholders(std::span<const uint32_t> template_tokens,
                                                 std::span<const uint32_t> placeholder_indices,
                                                 std::span<const MediaGrid> image_grids) {
  if (placeholder_indices.size() != image_grids.size()) {
    return invalid("placeholder count does not match image grid count");
  }
  for (const MediaGrid& grid : image_grids) {
    if (!valid_media_grid(grid)) return invalid("malformed image grid");
  }
  for (size_t j = 0; j < placeholder_indices.size(); ++j) {
    const uint32_t idx = placeholder_indices[j];
    if (j > 0u && idx <= placeholder_indices[j - 1u]) {
      return invalid("placeholder indices must be strictly ascending");
    }
    const size_t at = static_cast<size_t>(idx);
    if (at >= template_tokens.size()) {
      return invalid("placeholder index out of range");
    }
    if (template_tokens[at] != kImageTokenId) {
      return invalid("index does not point at an image placeholder");
    }
    if (idx == 0u || template_tokens[at - 1u] != kVisionStartTokenId ||
        at + 1u >= template_tokens.size() ||
        template_tokens[at + 1u] != kVisionEndTokenId) {
      return invalid("image placeholder is not bracketed by vision_start/vision_end");
    }
  }
  size_t slot = 0;
  for (size_t i = 0; i < template_tokens.size(); ++i) {
    if (slot < placeholder_indices.size() && i == placeholder_indices[slot]) {
      ++slot;
      continue;
    }
    if (is_media_placeholder_id(template_tokens[i])) {
      return invalid("stray image or video placeholder token outside listed slots");
    }
  }

  ExpandedPrompt out;
  slot = 0;
  for (size_t i = 0; i < template_tokens.size(); ++i) {
    if (slot < placeholder_indices.size() && i == placeholder_indices[slot]) {
      const MediaGrid& grid = image_grids[slot];
      const uint32_t count = placeholder_count(grid.grid_t, grid.grid_h, grid.grid_w);
      VisionSpan span{};
      span.tok_begin = static_cast<uint32_t>(out.tokens.size());
      span.tok_len = count;
      span.grid_t = grid.grid_t;
      span.grid_h = grid.grid_h;
      span.grid_w = grid.grid_w;
      span.digest = 0u;
      out.tokens.insert(out.tokens.end(), static_cast<size_t>(count), kImageTokenId);
      out.spans.push_back(span);
      ++slot;
      continue;
    }
    out.tokens.push_back(template_tokens[i]);
  }
  return Result<ExpandedPrompt>::Ok(std::move(out));
}

}  // namespace arcjet::vision
