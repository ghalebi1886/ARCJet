#include "vision_cache_key.h"

#include <cstring>
#include <utility>

#include "arcjet/checksum.h"
#include "vision_rows.h"

namespace arcjet::vision {

namespace {

constexpr char kDigestDomain[] = "arcjet-vision-span-v1";

void put_le32(uint8_t* dst, uint32_t v) noexcept {
  dst[0] = static_cast<uint8_t>(v);
  dst[1] = static_cast<uint8_t>(v >> 8);
  dst[2] = static_cast<uint8_t>(v >> 16);
  dst[3] = static_cast<uint8_t>(v >> 24);
}

}  // namespace

SpanQuery make_span_query(const uint32_t* toks, size_t n, std::vector<KeySpan> spans,
                          const uint32_t* ids, size_t n_ids) {
  SpanQuery q;
  q.unknown_from = unknown_placeholder_pos(
      toks, n, spans.data(), spans.size(), ids != nullptr ? ids : kDefaultMediaIds,
      ids != nullptr ? n_ids : sizeof(kDefaultMediaIds) / sizeof(kDefaultMediaIds[0]));
  q.spans = std::move(spans);
  return q;
}

std::vector<KeySpan> to_key_spans(const std::vector<VisionSpan>& spans) {
  std::vector<KeySpan> out;
  out.reserve(spans.size());
  for (const VisionSpan& s : spans) {
    out.push_back(KeySpan{s.tok_begin, s.tok_len, s.grid_t, s.grid_h, s.grid_w, s.digest});
  }
  return out;
}

std::vector<KeySpan> key_spans_of(const VisionInput& in) {
  std::vector<KeySpan> out;
  out.reserve(in.spans.size());
  for (size_t i = 0u; i < in.spans.size(); ++i) {
    const VisionSpan& s = in.spans[i];
    KeySpan k{};
    k.tok_begin = s.tok_begin;
    k.tok_len = s.tok_len;
    k.grid_t = s.grid_t;
    k.grid_h = s.grid_h;
    k.grid_w = s.grid_w;
    if (i < in.span_keys.size() && !in.span_keys[i].is_zero()) {
      k.digest = in.span_keys[i];
    } else {
      const float* rows = in.rows_of_span(i);
      if (rows == nullptr) return {};
      k.digest = compute_span_digest(rows, static_cast<size_t>(s.tok_len) * kHiddenSize * sizeof(float),
                                     s.grid_t, s.grid_h, s.grid_w);
    }
    out.push_back(k);
  }
  return out;
}

Digest128 compute_span_digest(const void* pixels, size_t bytes, uint32_t grid_t, uint32_t grid_h,
                              uint32_t grid_w) {
  pack::Sha256 sha;
  sha.update(kDigestDomain, sizeof(kDigestDomain) - 1u);
  uint8_t head[12];
  put_le32(head, grid_t);
  put_le32(head + 4, grid_h);
  put_le32(head + 8, grid_w);
  sha.update(head, sizeof(head));
  uint8_t len_le[8];
  const uint64_t n = static_cast<uint64_t>(bytes);
  for (int i = 0; i < 8; ++i) len_le[i] = static_cast<uint8_t>(n >> (8 * i));
  sha.update(len_le, sizeof(len_le));
  if (pixels != nullptr && bytes > 0u) sha.update(pixels, bytes);
  const std::array<uint8_t, 32> d = sha.finish();
  Digest128 out{};
  for (int i = 0; i < 8; ++i) {
    out.lo |= static_cast<uint64_t>(d[static_cast<size_t>(i)]) << (8 * i);
    out.hi |= static_cast<uint64_t>(d[static_cast<size_t>(8 + i)]) << (8 * i);
  }
  return out;
}

}  // namespace arcjet::vision
