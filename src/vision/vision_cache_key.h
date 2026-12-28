// Vision-aware cache keys: the reuse rule of ADR-0010 section 4 (ticket V08).
//
// Every place that matches cached state on token ids (conversation slots, RAM checkpoints, the
// paged radix, SSD blocks and checkpoints, the server's lineage tracker) compares one
// `SpanQuery` per side with `clip_cut`. A cached prefix of length P is reusable only when every
// span that starts before P exists on both sides at the same tok_begin with the same tok_len,
// grid and digest, and P does not fall strictly inside a span.

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "vision_spans.h"

namespace arcjet::vision {

inline constexpr uint32_t kNoSpanLimit = std::numeric_limits<uint32_t>::max();

/// A span as the cache keys see it: where it starts, how long it is, its grid, and what it
/// contains.
struct KeySpan {
  uint32_t tok_begin = 0u;
  uint32_t tok_len = 0u;
  uint32_t grid_t = 1u;
  uint32_t grid_h = 0u;
  uint32_t grid_w = 0u;
  Digest128 digest{};
};

constexpr bool same_key_span(const KeySpan& a, const KeySpan& b) noexcept {
  return a.tok_begin == b.tok_begin && a.tok_len == b.tok_len && a.grid_t == b.grid_t &&
         a.grid_h == b.grid_h && a.grid_w == b.grid_w && a.digest == b.digest;
}

/// One side of a comparison: the spans it knows about, plus the position of the first media
/// placeholder token that no span covers (`kNoSpanLimit` when there is none).
///
/// `unknown_from` is what makes an unannotated side safe. An entry written without span
/// information (an older server, or a caller that does not pass spans) is not "an entry
/// without an image": it is an entry whose image, if any, is unknown, and nothing at or after
/// its first placeholder token may be reused. A text-only request never contains a placeholder
/// token (vision_prompt tokenizes user data with allow_special=false), so its decisions are
/// unchanged.
struct SpanQuery {
  std::vector<KeySpan> spans;                 ///< ascending tok_begin, non-overlapping
  uint32_t unknown_from = kNoSpanLimit;       ///< first uncovered media placeholder position

  constexpr bool trivial() const noexcept {
    return spans.empty() && unknown_from == kNoSpanLimit;
  }
};

/// The two Qwen4 media placeholder ids (248056 image, 248057 video).
inline constexpr uint32_t kDefaultMediaIds[2] = {kImageTokenId, kVideoTokenId};

/// Position of the first token in `toks[0, n)` that is one of `ids` and that no span covers;
/// `kNoSpanLimit` when there is none. Spans must be ascending and non-overlapping.
///
/// Inline (like everything the header-only planners call): slot_pool.h, paged_radix.h and
/// prefix_plan.h must stay linkable without a library.
inline uint32_t unknown_placeholder_pos(const uint32_t* toks, size_t n, const KeySpan* spans,
                                        size_t sn, const uint32_t* ids, size_t n_ids) noexcept {
  if (toks == nullptr || n == 0u || ids == nullptr || n_ids == 0u) return kNoSpanLimit;
  size_t si = 0u;
  for (size_t i = 0u; i < n; ++i) {
    const uint32_t t = toks[i];
    bool media = false;
    for (size_t k = 0u; k < n_ids; ++k) {
      if (ids[k] == t) {
        media = true;
        break;
      }
    }
    if (!media) continue;
    while (si < sn && static_cast<uint64_t>(spans[si].tok_begin) + spans[si].tok_len <= i) ++si;
    const bool covered = si < sn && spans[si].tok_begin <= i;
    if (!covered) return static_cast<uint32_t>(i);
  }
  return kNoSpanLimit;
}

/// `SpanQuery` for `toks[0, n)` with `spans` attached. `ids` defaults to the two Qwen4 media
/// placeholder ids (248056, 248057).
SpanQuery make_span_query(const uint32_t* toks, size_t n, std::vector<KeySpan> spans,
                          const uint32_t* ids = nullptr, size_t n_ids = 0u);

/// The part of a whole-prompt `SpanQuery` that touches `toks[0, n)`, a range that starts at
/// absolute position `begin` (one radix page, one SSD block): the spans intersecting it, with
/// absolute positions, and the first placeholder inside it that no span covers.
inline SpanQuery sub_span_query(const uint32_t* toks, size_t n, uint32_t begin,
                                const KeySpan* spans, size_t sn, const uint32_t* ids = nullptr,
                                size_t n_ids = 0u) {
  SpanQuery q;
  const uint64_t end = static_cast<uint64_t>(begin) + n;
  for (size_t i = 0u; i < sn; ++i) {
    const uint64_t sb = spans[i].tok_begin;
    const uint64_t se = sb + spans[i].tok_len;
    if (se <= begin) continue;
    if (sb >= end) break;
    q.spans.push_back(spans[i]);
  }
  const uint32_t* use_ids = ids != nullptr ? ids : kDefaultMediaIds;
  const size_t use_n = ids != nullptr ? n_ids : sizeof(kDefaultMediaIds) / sizeof(kDefaultMediaIds[0]);
  if (toks != nullptr) {
    for (size_t i = 0u; i < n; ++i) {
      bool media = false;
      for (size_t k = 0u; k < use_n; ++k) {
        if (use_ids[k] == toks[i]) {
          media = true;
          break;
        }
      }
      if (!media) continue;
      const uint64_t p = static_cast<uint64_t>(begin) + i;
      bool covered = false;
      for (const KeySpan& s : q.spans) {
        if (s.tok_begin <= p && p < static_cast<uint64_t>(s.tok_begin) + s.tok_len) {
          covered = true;
          break;
        }
      }
      if (!covered) {
        q.unknown_from = static_cast<uint32_t>(p);
        break;
      }
    }
  }
  return q;
}

/// Two sides describe the same images (used to key an entry: same spans, same unknowns).
inline bool same_span_query(const SpanQuery& a, const SpanQuery& b) noexcept {
  if (a.unknown_from != b.unknown_from || a.spans.size() != b.spans.size()) return false;
  for (size_t i = 0u; i < a.spans.size(); ++i) {
    if (!same_key_span(a.spans[i], b.spans[i])) return false;
  }
  return true;
}

/// `VisionSpan` list -> `KeySpan` list (same order).
std::vector<KeySpan> to_key_spans(const std::vector<VisionSpan>& spans);

struct VisionInput;  // vision_rows.h (V05): a request's spans plus the rows the engine copies in

/// `KeySpan`s for a request's pictures: position, length and grid from each `VisionSpan`, and a
/// 128-bit digest computed here from the rows the engine will copy into the KV (truncated SHA-256
/// over that span's `tok_len * kHiddenSize` float32 rows and its grid). The caller's own
/// `VisionSpan::digest` is not used: it may be a 64-bit non-cryptographic value, and the rows
/// are what the KV rows actually depend on.
///
/// Returns an empty list when the rows are missing or shorter than the spans need. Such an input
/// is a request error (`VisionInput::validate`, `plan_chunk`) and must never be keyed as if it
/// described known pictures.
std::vector<KeySpan> key_spans_of(const VisionInput& in);

/// Largest reusable prefix length <= `P` when side `a` (the cached entry) is compared with side
/// `b` (the request): `P` itself when nothing before it disagrees and no span straddles it,
/// otherwise the position where the disagreement or the straddled span starts.
///
/// Two sides that are both trivial (text-only request, text-only entry) return `P` without
/// looking at anything: the text-only path costs one branch.
inline uint32_t clip_cut(const SpanQuery& a, const SpanQuery& b, uint32_t P) noexcept {
  if (a.trivial() && b.trivial()) return P;
  uint32_t cut = P;
  if (a.unknown_from < cut) cut = a.unknown_from;
  if (b.unknown_from < cut) cut = b.unknown_from;
  const size_t an = a.spans.size();
  const size_t bn = b.spans.size();
  size_t i = 0u;
  size_t j = 0u;
  while (i < an || j < bn) {
    const uint32_t ba = (i < an) ? a.spans[i].tok_begin : kNoSpanLimit;
    const uint32_t bb = (j < bn) ? b.spans[j].tok_begin : kNoSpanLimit;
    const uint32_t begin = (ba < bb) ? ba : bb;
    if (begin >= cut) break;  // nothing at or after the cut can change it
    if (ba != bb) return begin;  // a span only one side has
    const KeySpan& sa = a.spans[i];
    if (!same_key_span(sa, b.spans[j])) return begin;  // length, grid or content differ
    // Reusing up to a cut point strictly inside an image is only sound when the engine can
    // continue inside one. It cannot be assumed here (V05 is not built), so cut back to before
    // the span.
    const uint64_t end = static_cast<uint64_t>(begin) + sa.tok_len;
    if (cut > begin && static_cast<uint64_t>(cut) < end) return begin;
    ++i;
    ++j;
  }
  return cut;
}

/// True when a cached prefix of `P` tokens may be reused by `b` (`clip_cut(a, b, P) == P`).
inline bool prefix_reusable(const SpanQuery& a, const SpanQuery& b, uint32_t P) noexcept {
  return clip_cut(a, b, P) == P;
}

/// True when both sides hold the same pictures in `[0, P)`. Unlike `prefix_reusable` this is also
/// true when `P` falls strictly inside a picture both sides share (a prefill cancelled in the
/// middle of an image): it answers "is this the same conversation", not "may rows be reused".
inline bool same_pictures_before(const SpanQuery& a, const SpanQuery& b, uint32_t P) noexcept {
  if (a.trivial() && b.trivial()) return true;
  if (a.unknown_from < P || b.unknown_from < P) return false;
  for (size_t i = 0u;; ++i) {
    const bool in_a = i < a.spans.size() && a.spans[i].tok_begin < P;
    const bool in_b = i < b.spans.size() && b.spans[i].tok_begin < P;
    if (!in_a && !in_b) return true;
    if (in_a != in_b || !same_key_span(a.spans[i], b.spans[i])) return false;
  }
}

/// FNV-1a (64-bit) fold of `len` bytes into `h`. Same constants as prefix_disk_cache.cpp.
inline uint64_t fnv1a64_mix(uint64_t h, const void* data, size_t len) noexcept {
  const auto* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0u; i < len; ++i) {
    h ^= p[i];
    h *= 1099511628211ULL;
  }
  return h;
}

/// Fold one span (position, length, grid, 128-bit digest) into a running id hash.
inline uint64_t mix_span(uint64_t h, const KeySpan& s) noexcept {
  const uint32_t head[5] = {s.tok_begin, s.tok_len, s.grid_t, s.grid_h, s.grid_w};
  h = fnv1a64_mix(h, head, sizeof(head));
  const uint64_t d[2] = {s.digest.lo, s.digest.hi};
  return fnv1a64_mix(h, d, sizeof(d));
}

/// Domain separator mixed into every SSD id whose token range touches a span. Ids of
/// text-only ranges never see it, so they stay bit-identical to the pre-V08 formula.
inline constexpr char kVisionIdTag[8] = {'A', 'J', 'V', '0', '8', 'S', 'P', 'N'};

inline uint64_t mix_vision_tag(uint64_t h) noexcept {
  return fnv1a64_mix(h, kVisionIdTag, sizeof(kVisionIdTag));
}

/// Content digest of one image (or video patch): the first 128 bits of SHA-256 over
/// "arcjet-vision-span-v1", grid_t, grid_h, grid_w, the pixel byte count and the preprocessed
/// patch bytes (V02 `Patches::pixels`). The grid is part of the digest because the same bytes
/// at another grid are another image.
Digest128 compute_span_digest(const void* pixels, size_t bytes, uint32_t grid_t, uint32_t grid_h,
                              uint32_t grid_w);

}  // namespace arcjet::vision
