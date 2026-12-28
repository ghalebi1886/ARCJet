#pragma once

// Pure (device-free) planning rules for the prefix cache and for the SSD verification phases of
// `arcjet-run --verify-ssd-cache`. Everything here is host arithmetic so it is unit-tested on any
// machine (tests/runtime_cmdlist/test_prefix_plan.cpp); the GPU run only supplies observations.

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../../vision/vision_cache_key.h"

namespace arcjet::models::qwen4 {

enum class CheckpointDType : uint8_t {
  Fp32 = 0,
  Bf16 = 1,
};

/// Subrange `[fp32_offset, fp32_offset + fp32_bytes)` (4-byte aligned) of the materialized FP32
/// recurrent arena stored as packed BF16 inside `PrefixCheckpoint::recurrent_arena_host`.
/// All bytes outside `bf16_spans` (the 30 interleaved `conv1d` rings + `engram_conv_state`) remain
/// exact bit-identical FP32.
struct CheckpointBf16Span {
  size_t fp32_offset = 0;
  size_t fp32_bytes = 0;
};

/// IEEE-754 float32 -> bfloat16 round-to-nearest-even, preserving signed zero, Inf, and quiet NaN
/// (including signaling NaNs whose payload resides solely in the low 16 bits).
inline uint16_t fp32_to_bf16_rne(float v) noexcept {
  const uint32_t bits = std::bit_cast<uint32_t>(v);
  if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u) {
    return static_cast<uint16_t>((bits >> 16u) | 0x0040u);
  }
  const uint32_t round_bias = 0x00007FFFu + ((bits >> 16u) & 1u);
  return static_cast<uint16_t>((bits + round_bias) >> 16u);
}

inline float bf16_to_fp32(uint16_t b) noexcept {
  return std::bit_cast<float>(static_cast<uint32_t>(b) << 16u);
}

inline bool prefix_ascii_iequals(std::string_view a, std::string_view b) noexcept {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    unsigned char ca = static_cast<unsigned char>(a[i]);
    unsigned char cb = static_cast<unsigned char>(b[i]);
    if (ca >= 'A' && ca <= 'Z') ca = static_cast<unsigned char>(ca - 'A' + 'a');
    if (cb >= 'A' && cb <= 'Z') cb = static_cast<unsigned char>(cb - 'A' + 'a');
    if (ca != cb) return false;
  }
  return true;
}

/// Parse `ARCJET_CHECKPOINT_DTYPE`: unset/empty/`bf16`/`bfloat16`/`1` -> `Bf16` (default);
/// `fp32`/`f32`/`float32`/`0` -> `Fp32`; unrecognized -> `Bf16` with `*valid_out = false`.
inline CheckpointDType parse_checkpoint_dtype_env(const char* env_value,
                                                  bool* valid_out = nullptr) noexcept {
  if (valid_out) *valid_out = true;
  if (env_value == nullptr || env_value[0] == '\0') return CheckpointDType::Bf16;
  const std::string_view v(env_value);
  if (prefix_ascii_iequals(v, "bf16") || prefix_ascii_iequals(v, "bfloat16") || v == "1") {
    return CheckpointDType::Bf16;
  }
  if (prefix_ascii_iequals(v, "fp32") || prefix_ascii_iequals(v, "f32") ||
      prefix_ascii_iequals(v, "float32") || v == "0") {
    return CheckpointDType::Fp32;
  }
  if (valid_out) *valid_out = false;
  return CheckpointDType::Bf16;
}

inline CheckpointDType configured_checkpoint_dtype() noexcept {
  const char* raw = std::getenv("ARCJET_CHECKPOINT_DTYPE");
  bool valid = true;
  const CheckpointDType dt = parse_checkpoint_dtype_env(raw, &valid);
  if (!valid) {
    static bool warned = false;
    if (!warned) {
      warned = true;
      std::fprintf(stderr,
                   "[arcjet-prefix] WARNING: invalid ARCJET_CHECKPOINT_DTYPE='%s' (expected bf16 "
                   "or fp32); using bf16\n",
                   raw ? raw : "");
    }
  }
  return dt;
}

/// Host-RAM snapshot of Qwen4 recurrent state (DeltaNet states + conv1d + Engram conv1d)
/// captured at a conversation prefix boundary `pos`.
struct PrefixCheckpoint {
  uint32_t pos = 0;
  bool pinned = false;
  bool interior = false;  // true for automatic 8K interior grid milestones (evicted before turn t/t-1)
  uint64_t last_used_seq = 0;
  std::vector<uint32_t> tokens;
  std::vector<uint8_t> recurrent_arena_host;
  std::vector<uint32_t> dn_conv_pos;
  uint32_t engram_conv_pos = 0;
  CheckpointDType dtype = CheckpointDType::Fp32;
  size_t fp32_arena_bytes = 0;
  std::vector<CheckpointBf16Span> bf16_spans;
  /// V08 (ADR-0010 section 4): the images inside `tokens`. A checkpoint is only restorable by a
  /// request whose spans agree up to `pos`; two checkpoints with equal tokens and different
  /// images are two entries.
  arcjet::vision::SpanQuery vision{};

  /// Encode `total_bytes` of materialized FP32 recurrent arena bytes, quantizing each 4-byte-aligned
  /// disjoint subrange in `spans` via round-to-nearest-even BF16 while keeping all remaining bytes
  /// (conv1d rings, Engram conv1d ring, alignment padding) in exact bit-identical FP32.
  void encode_fp32_spans(const uint8_t* src,
                         size_t total_bytes,
                         CheckpointDType target_dtype,
                         std::vector<CheckpointBf16Span> spans) {
    if (src == nullptr || total_bytes == 0u) {
      dtype = CheckpointDType::Fp32;
      fp32_arena_bytes = 0u;
      bf16_spans.clear();
      recurrent_arena_host.clear();
      return;
    }
    if (target_dtype == CheckpointDType::Fp32) {
      dtype = CheckpointDType::Fp32;
      fp32_arena_bytes = total_bytes;
      bf16_spans.clear();
      recurrent_arena_host.assign(src, src + total_bytes);
      return;
    }
    std::sort(spans.begin(), spans.end(), [](const CheckpointBf16Span& a, const CheckpointBf16Span& b) {
      if (a.fp32_offset != b.fp32_offset) return a.fp32_offset < b.fp32_offset;
      return a.fp32_bytes < b.fp32_bytes;
    });
    std::vector<CheckpointBf16Span> clean;
    clean.reserve(spans.size());
    size_t prev_end = 0u;
    size_t total_bf16_fp32_bytes = 0u;
    for (const auto& sp : spans) {
      if (sp.fp32_bytes < sizeof(float) || (sp.fp32_offset & 3u) != 0u) continue;
      if (sp.fp32_offset < prev_end || sp.fp32_offset >= total_bytes) continue;
      const size_t max_len = (total_bytes - sp.fp32_offset) & ~size_t(3u);
      const size_t len = std::min(sp.fp32_bytes & ~size_t(3u), max_len);
      if (len == 0u) continue;
      clean.push_back(CheckpointBf16Span{sp.fp32_offset, len});
      prev_end = sp.fp32_offset + len;
      total_bf16_fp32_bytes += len;
    }
    if (clean.empty()) {
      dtype = CheckpointDType::Fp32;
      fp32_arena_bytes = total_bytes;
      bf16_spans.clear();
      recurrent_arena_host.assign(src, src + total_bytes);
      return;
    }

    const size_t packed_bytes = total_bytes - (total_bf16_fp32_bytes / 2u);
    recurrent_arena_host.resize(packed_bytes);
    uint8_t* dst = recurrent_arena_host.data();
    size_t src_cur = 0u;
    size_t dst_cur = 0u;
    for (const auto& sp : clean) {
      if (sp.fp32_offset > src_cur) {
        const size_t gap = sp.fp32_offset - src_cur;
        std::memcpy(dst + dst_cur, src + src_cur, gap);
        src_cur += gap;
        dst_cur += gap;
      }
      const size_t n_floats = sp.fp32_bytes / sizeof(float);
      for (size_t i = 0u; i < n_floats; ++i) {
        float f = 0.0f;
        std::memcpy(&f, src + src_cur + i * sizeof(float), sizeof(float));
        const uint16_t b = fp32_to_bf16_rne(f);
        std::memcpy(dst + dst_cur + i * sizeof(uint16_t), &b, sizeof(uint16_t));
      }
      src_cur += sp.fp32_bytes;
      dst_cur += n_floats * sizeof(uint16_t);
    }
    if (src_cur < total_bytes) {
      const size_t tail = total_bytes - src_cur;
      std::memcpy(dst + dst_cur, src + src_cur, tail);
    }
    dtype = CheckpointDType::Bf16;
    fp32_arena_bytes = total_bytes;
    bf16_spans = std::move(clean);
  }

  /// Encode `total_bytes` of FP32 recurrent bytes with either a contiguous leading `ssm_prefix_bytes`
  /// BF16 region + trailing exact FP32 taps (`ssm_prefix_bytes > 0`) or full-buffer BF16
  /// (`ssm_prefix_bytes == 0`).
  void encode_fp32(const uint8_t* src,
                   size_t total_bytes,
                   CheckpointDType target_dtype = CheckpointDType::Bf16,
                   size_t ssm_prefix_bytes = 0u) {
    if (target_dtype == CheckpointDType::Fp32 || total_bytes < sizeof(float)) {
      encode_fp32_spans(src, total_bytes, CheckpointDType::Fp32, {});
      return;
    }
    const size_t span_b =
        ((ssm_prefix_bytes == 0u) ? total_bytes : std::min(ssm_prefix_bytes, total_bytes)) &
        ~size_t(3u);
    if (span_b == 0u) {
      encode_fp32_spans(src, total_bytes, CheckpointDType::Fp32, {});
      return;
    }
    encode_fp32_spans(src, total_bytes, CheckpointDType::Bf16,
                      {CheckpointBf16Span{0u, span_b}});
  }

  /// Byte size of the materialized FP32 recurrent arena represented by this checkpoint.
  size_t materialized_fp32_bytes() const noexcept {
    return (dtype == CheckpointDType::Bf16) ? fp32_arena_bytes : recurrent_arena_host.size();
  }

  /// Materialize exact FP32 recurrent arena bytes into `dst[0 .. materialized_fp32_bytes())`.
  bool materialize_fp32(uint8_t* dst, size_t dst_bytes) const noexcept {
    const size_t want = materialized_fp32_bytes();
    if (want == 0u) return true;
    if (dst == nullptr || dst_bytes < want) return false;
    if (dtype == CheckpointDType::Fp32) {
      if (recurrent_arena_host.size() != want) return false;
      std::memcpy(dst, recurrent_arena_host.data(), want);
      return true;
    }
    size_t src_cur = 0u;
    size_t dst_cur = 0u;
    const uint8_t* src = recurrent_arena_host.data();
    const size_t src_len = recurrent_arena_host.size();
    for (const auto& sp : bf16_spans) {
      if (sp.fp32_offset < dst_cur || sp.fp32_offset > want || (sp.fp32_bytes & 3u) != 0u ||
          sp.fp32_bytes > (want - sp.fp32_offset)) {
        return false;
      }
      const size_t gap = sp.fp32_offset - dst_cur;
      if (gap > 0u) {
        if (src_cur > src_len || gap > (src_len - src_cur)) return false;
        std::memcpy(dst + dst_cur, src + src_cur, gap);
        src_cur += gap;
        dst_cur += gap;
      }
      const size_t n_floats = sp.fp32_bytes / sizeof(float);
      const size_t packed_span = n_floats * sizeof(uint16_t);
      if (src_cur > src_len || packed_span > (src_len - src_cur)) return false;
      for (size_t i = 0u; i < n_floats; ++i) {
        uint16_t b = 0u;
        std::memcpy(&b, src + src_cur + i * sizeof(uint16_t), sizeof(uint16_t));
        const float f = bf16_to_fp32(b);
        std::memcpy(dst + dst_cur + i * sizeof(float), &f, sizeof(float));
      }
      src_cur += packed_span;
      dst_cur += sp.fp32_bytes;
    }
    const size_t tail = want - dst_cur;
    if (src_cur > src_len || tail != (src_len - src_cur)) return false;
    if (tail > 0u) {
      std::memcpy(dst + dst_cur, src + src_cur, tail);
    }
    return true;
  }

  /// Materialize exact FP32 recurrent arena bytes (used by GPU upload and SSD `.ajkv` capture).
  std::vector<uint8_t> materialize_fp32() const {
    if (dtype == CheckpointDType::Fp32) return recurrent_arena_host;
    std::vector<uint8_t> out(materialized_fp32_bytes());
    if (!materialize_fp32(out.data(), out.size())) return {};
    return out;
  }
};

/// One resident conversation: the rows `[0, seq_len)` were computed from `history` and `vision`.
/// V08: the constructor has no default for the pictures, so a call site cannot forget them.
struct PrefixLineage {
  PrefixLineage(const std::vector<uint32_t>* tokens, uint32_t rows,
                arcjet::vision::SpanQuery pictures)
      : history(tokens), seq_len(rows), vision(std::move(pictures)) {}

  const std::vector<uint32_t>* history;
  uint32_t seq_len;
  arcjet::vision::SpanQuery vision;
};

/// Bounded host checkpoint store (`48` BF16 entries by default, ~1.55 GiB cap, zero GPU VRAM)
/// protecting pinned roots and active-lineage `t` / `t-1` turn boundaries against multi-agent churn.
class PrefixCheckpointCache {
 public:
  /// Ticket 44: 48 BF16 entries (~33.1 MiB each = ~1.55 GiB max, up from 16 x 63.1 MiB FP32).
  static constexpr size_t kDefaultMaxEntries = 48u;

  explicit PrefixCheckpointCache(size_t max_entries = kDefaultMaxEntries) noexcept
      : max_entries_(max_entries > 0 ? max_entries : 1u) {}

  void clear() noexcept;
  void set_capacity(size_t max_entries);
  void save(PrefixCheckpoint cp);
  const PrefixCheckpoint* find_best(const std::vector<uint32_t>& new_tokens, uint32_t lcp,
                                    uint32_t align_mod = 1u,
                                    const arcjet::vision::SpanQuery& req_vision = {});
  bool touch_at(uint32_t pos,
                const std::vector<uint32_t>& tokens,
                bool pin_if_found = false,
                bool promote_turn_boundary = false,
                const arcjet::vision::SpanQuery& req_vision = {});
  void invalidate_after(uint32_t pos);
  /// Keep only entries still valid after live KV rows `[0, max_pos)` were overwritten with the
  /// state of `history` (e.g. an SSD restore): `pos <= max_pos` and tokens == history prefix.
  /// V08: `vision` is what those rows hold; an entry whose pictures disagree with it up to its
  /// position was computed from something else and is dropped as well.
  void retain_matching_prefix(const std::vector<uint32_t>& history, uint32_t max_pos,
                              const arcjet::vision::SpanQuery& vision);
  /// Ticket 32a: keep only checkpoints that some resident conversation can still pair with KV rows:
  /// an entry at `pos` survives iff some lineage has `seq_len >= pos`, `history[0, pos) == tokens`
  /// and -- V08 -- pictures that agree with the entry's up to `pos`. A checkpoint is a pure
  /// function of its token prefix and the images inside it, so this is the only reason to drop one
  /// besides capacity.
  void retain_pairable(const std::vector<PrefixLineage>& lineages);
  /// Deepest entry `pos <= lcp` (multiple of `align_mod`) matching `new_tokens`, without touching the
  /// LRU clock (planning only). 0 when none.
  uint32_t peek_best_pos(const std::vector<uint32_t>& new_tokens, uint32_t lcp,
                         uint32_t align_mod = 1u,
                         const arcjet::vision::SpanQuery& req_vision = {}) const;

  size_t size() const noexcept { return entries_.size(); }
  size_t capacity() const noexcept { return max_entries_; }
  uint64_t total_host_bytes() const noexcept;
  const std::vector<PrefixCheckpoint>& entries() const noexcept { return entries_; }

 private:
  void evict_one(const PrefixCheckpoint* incoming);

  size_t max_entries_ = kDefaultMaxEntries;
  uint64_t lru_clock_ = 0;
  std::vector<PrefixCheckpoint> entries_;
};

/// Parse `ARCJET_PREFIX_CHECKPOINTS`: unset/empty -> `kDefaultMaxEntries` (48); decimal integer in
/// `1..1024` -> that capacity; anything else -> `kDefaultMaxEntries` with `*valid_out = false`.
inline size_t parse_prefix_checkpoints_env(const char* env_value,
                                           bool* valid_out = nullptr) noexcept {
  if (valid_out) *valid_out = true;
  if (env_value == nullptr || env_value[0] == '\0') {
    return PrefixCheckpointCache::kDefaultMaxEntries;
  }
  for (const char* p = env_value; *p != '\0'; ++p) {
    if (*p < '0' || *p > '9') {
      if (valid_out) *valid_out = false;
      return PrefixCheckpointCache::kDefaultMaxEntries;
    }
  }
  char* end = nullptr;
  const unsigned long parsed = std::strtoul(env_value, &end, 10);
  if (end == env_value || *end != '\0' || parsed < 1ul || parsed > 1024ul) {
    if (valid_out) *valid_out = false;
    return PrefixCheckpointCache::kDefaultMaxEntries;
  }
  return static_cast<size_t>(parsed);
}

inline size_t configured_prefix_checkpoints() noexcept {
  const char* raw = std::getenv("ARCJET_PREFIX_CHECKPOINTS");
  bool valid = true;
  const size_t cap = parse_prefix_checkpoints_env(raw, &valid);
  if (!valid) {
    static bool warned = false;
    if (!warned) {
      warned = true;
      std::fprintf(stderr,
                   "[arcjet-prefix] WARNING: invalid ARCJET_PREFIX_CHECKPOINTS='%s' (1..1024); "
                   "using %zu\n",
                   raw ? raw : "", PrefixCheckpointCache::kDefaultMaxEntries);
    }
  }
  return cap;
}

/// The checkpoint position `Qwen4Runner::prefill_with_prefix_cache` saves at the end of a prompt
/// of `total_len` tokens, or 0 when none is saved. Shared by the runner and the SSD gen2 plan so
/// the verification predicts the engine's own rule instead of a copy of it.
///   - 64-aligned prefill (`align64`): the prompt end itself when `total_len % 64 == 0`; the start
///     of a `< 64`-token final sliver (`total_len % max_chunk` in 1..63); otherwise the deepest
///     64-aligned position that leaves at least one 64-token suffix.
///   - otherwise: the prompt end.
inline uint32_t prefix_end_checkpoint(uint32_t total_len,
                                      uint32_t max_chunk,
                                      bool align64,
                                      uint32_t chunk_align = 64u) noexcept {
  if (!align64) return total_len;
  if (chunk_align == 0u || max_chunk == 0u) return 0u;
  if ((total_len % chunk_align) == 0u) return total_len;
  const uint32_t rem_chunk = total_len % max_chunk;
  if (rem_chunk > 0u && rem_chunk < chunk_align) return total_len - rem_chunk;
  if (total_len >= 2u * chunk_align) return (total_len - chunk_align) & ~(chunk_align - 1u);
  return 0u;
}

/// Ticket 44: default automatic interior checkpoint grid stride (8,192 tokens, 64-aligned).
inline constexpr uint32_t kInteriorCheckpointStride = 8192u;

/// Parse `ARCJET_INTERIOR_CHECKPOINT_STRIDE`: unset/empty -> `8192`; `0`/`off`/`false` -> `0`
/// (disabled); decimal integer `>= 64` -> floor-aligned to 64; invalid -> `8192` (`*valid_out=false`).
inline uint32_t parse_interior_checkpoint_stride_env(const char* env_value,
                                                     bool* valid_out = nullptr) noexcept {
  if (valid_out) *valid_out = true;
  if (env_value == nullptr || env_value[0] == '\0') return kInteriorCheckpointStride;
  const std::string_view v(env_value);
  if (v == "0" || prefix_ascii_iequals(v, "off") || prefix_ascii_iequals(v, "false")) {
    return 0u;
  }
  for (const char* p = env_value; *p != '\0'; ++p) {
    if (*p < '0' || *p > '9') {
      if (valid_out) *valid_out = false;
      return kInteriorCheckpointStride;
    }
  }
  char* end = nullptr;
  const unsigned long parsed = std::strtoul(env_value, &end, 10);
  if (end == env_value || *end != '\0' || parsed < 64ul || parsed > (1ul << 24)) {
    if (valid_out) *valid_out = false;
    return kInteriorCheckpointStride;
  }
  return static_cast<uint32_t>((parsed / 64ul) * 64ul);
}

inline uint32_t configured_interior_checkpoint_stride() noexcept {
  const char* raw = std::getenv("ARCJET_INTERIOR_CHECKPOINT_STRIDE");
  bool valid = true;
  const uint32_t s = parse_interior_checkpoint_stride_env(raw, &valid);
  if (!valid) {
    static bool warned = false;
    if (!warned) {
      warned = true;
      std::fprintf(stderr,
                   "[arcjet-prefix] WARNING: invalid ARCJET_INTERIOR_CHECKPOINT_STRIDE='%s' (0 or "
                   ">=64); using %u\n",
                   raw ? raw : "", kInteriorCheckpointStride);
    }
  }
  return s;
}

/// Build sorted, unique `(pos, pinned)` checkpoint targets inside `(restored .. total_len]`.
/// When `align64` is active, hints are floor-aligned to `chunk_align` boundaries so chunkwise WY
/// DeltaNet and Xe GEMM Split-K stay bit-identical to full unsplit prefill.
/// Automatically inserts non-pinned `64`-aligned interior milestone targets every `interior_stride`
/// tokens across spans `> interior_stride` (`0` disables).
inline std::vector<std::pair<uint32_t, bool>> plan_prefill_checkpoint_targets(
    const std::vector<uint32_t>& checkpoint_hints,
    uint32_t restored,
    uint32_t total_len,
    uint32_t max_chunk,
    bool align64,
    uint32_t max_interior,
    uint32_t chunk_align = 64u,
    uint32_t interior_stride = configured_interior_checkpoint_stride()) {
  auto align_down = [](uint32_t v, uint32_t a) noexcept -> uint32_t {
    if (a <= 1u) return v;
    return ((a & (a - 1u)) == 0u) ? (v & ~(a - 1u)) : ((v / a) * a);
  };
  std::vector<std::pair<uint32_t, bool>> targets;
  bool first_hint = true;
  for (uint32_t h : checkpoint_hints) {
    const uint32_t ha = (align64 && chunk_align > 0u) ? align_down(h, chunk_align) : h;
    if (ha > restored && ha <= max_interior) {
      targets.emplace_back(ha, first_hint);  // Pin the earliest hint (system+tools boundary)
    }
    first_hint = false;
  }
  const uint32_t end_cp = prefix_end_checkpoint(total_len, max_chunk, align64, chunk_align);
  if (end_cp > restored) {
    targets.emplace_back(end_cp, false);
  }
  auto sort_and_dedup = [](std::vector<std::pair<uint32_t, bool>>& vec) {
    std::sort(vec.begin(), vec.end(), [](const auto& a, const auto& b) {
      if (a.first != b.first) return a.first < b.first;
      return a.second && !b.second;
    });
    std::vector<std::pair<uint32_t, bool>> out;
    out.reserve(vec.size());
    for (const auto& t : vec) {
      if (out.empty() || out.back().first != t.first) {
        out.push_back(t);
      } else if (t.second) {
        out.back().second = true;
      }
    }
    vec = std::move(out);
  };
  sort_and_dedup(targets);

  const uint32_t align_unit = (chunk_align > 0u) ? chunk_align : 64u;
  const uint32_t eff_stride =
      (interior_stride >= align_unit) ? align_down(interior_stride, align_unit) : 0u;
  if (eff_stride > 0u && max_interior > restored) {
    std::vector<uint32_t> bounds;
    bounds.reserve(targets.size() + 2u);
    bounds.push_back(restored);
    for (const auto& t : targets) bounds.push_back(t.first);
    const uint32_t tail_anchor = (end_cp > restored) ? end_cp : total_len;
    if (tail_anchor > bounds.back()) bounds.push_back(tail_anchor);

    const uint32_t min_gap =
        std::min<uint32_t>(eff_stride / 2u, std::max<uint32_t>(align_unit, eff_stride / 16u));
    for (size_t i = 0u; i + 1u < bounds.size(); ++i) {
      const uint32_t lo = bounds[i];
      const uint32_t hi = bounds[i + 1u];
      if (hi <= lo || (hi - lo) <= eff_stride) continue;
      uint64_t m = (static_cast<uint64_t>(lo) / eff_stride + 1ULL) * eff_stride;
      while (m < hi && m <= max_interior) {
        const uint32_t mp = static_cast<uint32_t>(m);
        if ((mp - lo) >= min_gap && (hi - mp) >= min_gap) {
          targets.emplace_back(mp, false);
        }
        m += eff_stride;
      }
    }
    sort_and_dedup(targets);
  }
  return targets;
}

/// One second-generation (cross-lineage) SSD case. Request B = A + `first_ext` tokens is served
/// by restoring A's checkpoint at `restore_pos` (a 64-aligned position that is NOT a prefill chunk
/// start), then written to SSD as a new checkpoint; request C = B + `second_ext` tokens must then
/// restore B's checkpoint and match a full recompute bit for bit.
struct SsdGen2Spec {
  const char* name = "";
  uint32_t restore_pos = 0;  // R: end of A, the position step 2 restores from
  uint32_t first_ext = 0;    // tokens appended to A to form B
  uint32_t second_ext = 0;   // tokens appended to B to form C
  uint32_t salt = 0;         // token-stream salt: distinct per case so cases never share rows
};

struct SsdGen2Plan {
  bool ok = false;
  std::string error;
  uint32_t restore_pos = 0;           // R
  uint32_t len_b = 0;                 // |B| = R + first_ext
  uint32_t len_c = 0;                 // |C| = |B| + second_ext
  uint32_t expect_gen2_pos = 0;       // checkpoint position step 3 must restore from (= |B|)
  uint32_t suffix_chunks = 0;         // prefill chunks the step-2 suffix needs (>= 2)
  uint32_t min_blocks_deduped = 0;    // full KV blocks wholly below R that step 2 must dedup
  bool block_boundary_in_suffix = false;  // a block boundary lies strictly inside (R, |B|)
  uint32_t ctx_needed = 0;            // |C| + greedy tokens
};

/// Validates a gen2 case against the engine geometry and derives what the run must observe.
/// `ok == false` is a harness setup error (reported as such), never a bit-exactness result.
inline SsdGen2Plan plan_ssd_gen2(const SsdGen2Spec& spec,
                                 uint32_t max_chunk,
                                 uint32_t block_tokens,
                                 uint32_t ctx_len,
                                 uint32_t gen_tokens,
                                 uint32_t chunk_align = 64u) {
  SsdGen2Plan p;
  auto fail = [&](const char* why) {
    p.ok = false;
    p.error = std::string(spec.name) + ": " + why;
    return p;
  };
  if (max_chunk == 0u || block_tokens == 0u || chunk_align == 0u) return fail("zero geometry");
  const uint32_t R = spec.restore_pos;
  if (R == 0u || (R % chunk_align) != 0u) return fail("restore_pos must be a positive 64-aligned position");
  // The point of the case: the post-restore chunk grid (R + k*max_chunk) differs from the grid a
  // full recompute uses (k*max_chunk) everywhere, so R must not be a multiple of max_chunk.
  if ((R % max_chunk) == 0u) return fail("restore_pos is a chunk start (the grids would coincide)");
  if ((R % block_tokens) == 0u) return fail("restore_pos is a block boundary (no straddling block)");
  if (spec.first_ext == 0u) return fail("first_ext is zero");
  p.restore_pos = R;
  p.len_b = R + spec.first_ext;
  p.len_c = p.len_b + spec.second_ext;
  if ((p.len_b % chunk_align) != 0u) return fail("|B| must be 64-aligned so its end checkpoint is |B| itself");
  // |B| must be off both chunk grids so step 3's restore is itself a non-chunk-start restore and
  // is not a lucky chunk boundary of either lineage.
  if ((p.len_b % max_chunk) == 0u) return fail("|B| lies on the full-recompute chunk grid");
  if ((spec.first_ext % max_chunk) == 0u) return fail("|B| lies on the post-restore chunk grid");
  p.suffix_chunks = (spec.first_ext + max_chunk - 1u) / max_chunk;
  if (p.suffix_chunks < 2u) return fail("the step-2 suffix fits in one chunk (cross-chunk case needed)");
  if (spec.second_ext <= chunk_align) return fail("second_ext must exceed one 64-token alignment step");
  p.expect_gen2_pos = prefix_end_checkpoint(p.len_b, max_chunk, /*align64=*/true, chunk_align);
  if (p.expect_gen2_pos != p.len_b) return fail("end checkpoint of B is not |B|");
  p.min_blocks_deduped = R / block_tokens;
  p.block_boundary_in_suffix = ((R / block_tokens) + 1u) * block_tokens < p.len_b;
  p.ctx_needed = p.len_c + gen_tokens;
  if (p.ctx_needed > ctx_len) return fail("context too small for |C| + greedy tokens");
  p.ok = true;
  return p;
}

/// Deterministic synthetic token streams used by the SSD verification phases. `ssd_stream_base`
/// is the conversation A; `ssd_stream_append` extends a conversation with a salted suffix. Distinct
/// salts give streams that share no KV rows, so cases cannot dedup against each other by accident.
inline std::vector<uint32_t> ssd_stream_base(uint32_t len, uint32_t salt) {
  std::vector<uint32_t> out(len);
  for (uint32_t i = 0; i < len; ++i) out[i] = 300u + ((i * 37u + 13u + salt) % 4096u);
  return out;
}

inline void ssd_stream_append(std::vector<uint32_t>& stream, uint32_t count, uint32_t salt) {
  for (uint32_t j = 0; j < count; ++j) stream.push_back(500u + ((salt + 77u + j * 53u) % 4096u));
}

/// The two default gen2 cases for a base length `base_len` (default 8192): one 64 tokens past the
/// base (the Phase N position, now followed by a 3-chunk suffix) and one at a real-conversation
/// style position 448 tokens before it (7744 for 8192). Both suffixes cross a KV block boundary.
inline std::vector<SsdGen2Spec> default_ssd_gen2_cases(uint32_t base_len) {
  std::vector<SsdGen2Spec> cases;
  SsdGen2Spec a;
  a.name = "ssd_gen2_restore_64_past_base";
  a.restore_pos = base_len + 64u;
  a.first_ext = 2944u;
  a.second_ext = 300u;
  a.salt = 2000u;
  cases.push_back(a);
  SsdGen2Spec b;
  b.name = "ssd_gen2_restore_real_position";
  b.restore_pos = base_len > 448u ? base_len - 448u : 0u;
  b.first_ext = 4032u;
  b.second_ext = 300u;
  b.salt = 3000u;
  cases.push_back(b);
  return cases;
}

/// What a gen2 run observed; `evaluate_ssd_gen2` turns it into a verdict.
struct SsdGen2Observed {
  uint32_t step2_from_ssd = 0;  // tokens restored from SSD when serving B
  uint32_t step2_cached = 0;    // tokens cached (all tiers) when serving B
  uint32_t step3_from_ssd = 0;  // tokens restored from SSD when serving C
  uint32_t step3_cached = 0;
  uint64_t blocks_deduped_delta = 0;      // job-2 write vs. before it
  uint64_t checkpoints_written_delta = 0; // job-2 write vs. before it
  double max_abs = 1e30;                  // step-0 logits vs full recompute of C
  uint32_t greedy_equal = 0;
  uint32_t greedy_total = 0;
};

struct SsdGen2Verdict {
  bool pass = false;
  const char* stage = "";   // which stage failed (empty when `pass`)
  std::string reason;
};

inline SsdGen2Verdict evaluate_ssd_gen2(const SsdGen2Plan& plan, const SsdGen2Observed& o) {
  SsdGen2Verdict v;
  auto fail = [&](const char* stage, std::string why) {
    v.pass = false;
    v.stage = stage;
    v.reason = std::move(why);
    return v;
  };
  if (!plan.ok) return fail("plan", plan.error);
  if (o.step2_from_ssd != plan.restore_pos || o.step2_cached != plan.restore_pos) {
    return fail("step2_restore",
                "B was not served by an SSD restore exactly at R=" + std::to_string(plan.restore_pos) +
                    " (from_ssd=" + std::to_string(o.step2_from_ssd) +
                    " cached=" + std::to_string(o.step2_cached) + ")");
  }
  if (o.blocks_deduped_delta < plan.min_blocks_deduped) {
    return fail("step2_write",
                "second-generation write deduped " + std::to_string(o.blocks_deduped_delta) +
                    " blocks, expected at least " + std::to_string(plan.min_blocks_deduped) +
                    " (full blocks below R are byte-identical restored rows)");
  }
  if (o.checkpoints_written_delta < 1u) {
    return fail("step2_write", "second-generation write added no new checkpoint");
  }
  if (o.step3_from_ssd != plan.expect_gen2_pos || o.step3_cached != plan.expect_gen2_pos) {
    return fail("step3_restore",
                "C was not served from the second-generation checkpoint at |B|=" +
                    std::to_string(plan.expect_gen2_pos) + " (from_ssd=" +
                    std::to_string(o.step3_from_ssd) + " cached=" + std::to_string(o.step3_cached) + ")");
  }
  if (o.max_abs != 0.0) {
    return fail("step3_logits", "step-0 logits differ from a full recompute (max_abs=" +
                                    std::to_string(o.max_abs) + ")");
  }
  if (o.greedy_total == 0u || o.greedy_equal != o.greedy_total) {
    return fail("step3_greedy", "greedy tokens differ from a full recompute (" +
                                    std::to_string(o.greedy_equal) + "/" +
                                    std::to_string(o.greedy_total) + ")");
  }
  v.pass = true;
  return v;
}


// ---------------------------------------------------------------------------------------------
// Phase M (`--ssd-phase mtp`, ticket 21 follow-up): does an SSD restore bring the MTP layer's prompt
// history back? One conversation A (R tokens, written to SSD) and one request R1 = A + `ext` tokens
// are served four ways, each followed by the same greedy MTP generation (K = 3, prompt lookup off):
//   cold      full recompute of R1 (the reference MTP history, written by the prompt pass)
//   ram       RAM live hit at R (the engine's existing T21 path)
//   ssd       SSD restore at R, MTP rows restored from the entry
//   ssd_nomtp SSD restore at R with the MTP rows withheld (the behaviour before this follow-up)
// plus a no-MTP greedy reference of R1, and a turn 2 on the RAM arm's conversation (the live state
// then holds R1 plus the MTP-decoded answer; the next request repeats all of it and adds
// `kSsdMtpTurn2Ext` tokens). All four streams must equal the reference token for token;
// the acceptance of ram and ssd must be close to the cold arm; the withheld-rows control must be
// clearly lower, otherwise the run says INCONCLUSIVE (it then cannot show that the rows matter).
// ---------------------------------------------------------------------------------------------

/// Allowed distance (percentage points) of the RAM / SSD arms' acceptance from the cold arm.
inline constexpr double kSsdMtpCloseTolerancePct = 8.0;
/// The control arm must sit at least this many percentage points below the cold arm.
inline constexpr double kSsdMtpControlGapPct = 15.0;
/// Below this cold-arm acceptance the stream cannot tell history from no history.
inline constexpr double kSsdMtpMinBaselinePct = 50.0;
/// Fewer drafted tokens than this make a percentage meaningless.
inline constexpr uint64_t kSsdMtpMinDrafted = 30u;
/// Tokens the turn-2 request adds after the live conversation (>= 64: the engine keeps a 64-token
/// suffix; the tail of the turn-2 prompt is then prefilled and decoded before the entry is built).
inline constexpr uint32_t kSsdMtpTurn2Ext = 192u;
/// Tokens a speculative step may emit beyond the requested count (K + 1 at most, K <= 4).
inline constexpr uint32_t kSsdMtpSpecSlack = 8u;

struct SsdMtpSpec {
  uint32_t restore_pos = 0;  // R = |A|: 64-aligned, NOT a chunk start and NOT a block boundary
  uint32_t ext = 0;          // tokens appended to A to form R1 (>= 64, multiple of 64)
};

struct SsdMtpPlan {
  bool ok = false;
  std::string error;
  uint32_t restore_pos = 0;
  uint32_t len_req = 0;          // |R1| = R + ext
  uint32_t expect_mtp_slots = 0; // MTP slots an SSD restore at R must put back: R - 1
  uint32_t ctx_needed = 0;       // |R1| + generated + turn-2 request + its generated tokens (+ slack)
};

/// Validates the case against the engine geometry. `ok == false` is a harness setup error.
inline SsdMtpPlan plan_ssd_mtp(const SsdMtpSpec& spec,
                               uint32_t max_chunk,
                               uint32_t block_tokens,
                               uint32_t ctx_len,
                               uint32_t gen_tokens,
                               uint32_t chunk_align = 64u) {
  SsdMtpPlan p;
  auto fail = [&](const char* why) {
    p.ok = false;
    p.error = std::string("ssd_mtp: ") + why;
    return p;
  };
  if (max_chunk == 0u || block_tokens == 0u || chunk_align == 0u) return fail("zero geometry");
  const uint32_t R = spec.restore_pos;
  if (R < 2u * chunk_align || (R % chunk_align) != 0u) {
    return fail("restore_pos must be a 64-aligned position of at least 128 tokens");
  }
  // Same reasoning as gen2: R off the chunk grid and off the block grid exercises the post-restore
  // chunking and a block that straddles the restore point.
  if ((R % max_chunk) == 0u) return fail("restore_pos is a chunk start (the grids would coincide)");
  if ((R % block_tokens) == 0u) return fail("restore_pos is a block boundary (no straddling block)");
  if (spec.ext < chunk_align || (spec.ext % chunk_align) != 0u) {
    return fail("ext must be a multiple of 64 and at least 64 (a reusable limit past R)");
  }
  p.restore_pos = R;
  p.len_req = R + spec.ext;
  p.expect_mtp_slots = R - 1u;
  p.ctx_needed = p.len_req + gen_tokens + kSsdMtpSpecSlack + kSsdMtpTurn2Ext + gen_tokens + kSsdMtpSpecSlack;
  if (p.ctx_needed > ctx_len) return fail("context too small for |R1|, the turn-2 request and both generations");
  // The request must be allowed to reuse R tokens: the engine always leaves a >= 64-token suffix.
  if (p.len_req - chunk_align < R) return fail("request leaves no room to reuse R tokens");
  p.ok = true;
  return p;
}

/// The deterministic token stream of the MTP-phase prompts: the convention of the T21 acceptance
/// runs (`760 + (i % 4096)`), on which the Backbone's own continuation repeats the cycle and a
/// draft head WITH history accepts almost everything while one without history accepts almost
/// nothing (T21 run 3: 8192 tokens, 1.4 % without vs 97.0 % with the prompt pass).
inline std::vector<uint32_t> ssd_mtp_stream(uint32_t len) {
  std::vector<uint32_t> out(len);
  for (uint32_t i = 0; i < len; ++i) out[i] = 760u + (i % 4096u);
  return out;
}

/// What one arm observed (generation of `greedy_total` tokens after serving R1).
struct SsdMtpArm {
  bool ran = false;
  uint32_t cached = 0;               // tokens reused (all tiers) when serving R1
  uint32_t from_ssd = 0;             // tokens restored from SSD
  uint32_t mtp_slots_restored = 0;   // MTP prompt slots put back by the SSD restore
  uint32_t capture_pos = 0;          // tokens in the SSD job built right after the generation (0 = none)
  uint32_t capture_mtp_slots = 0;    // MTP slots that job carried (what a later reopen would get back)
  uint64_t drafted = 0;              // MTP draft tokens proposed during the generation
  uint64_t accepted = 0;
  uint32_t greedy_equal = 0;         // generated tokens equal to the no-MTP reference
  uint32_t greedy_total = 0;
  double accept_pct() const { return drafted == 0u ? 0.0 : 100.0 * double(accepted) / double(drafted); }
};

struct SsdMtpObserved {
  SsdMtpArm cold, ram, ssd, ssd_nomtp;
  SsdMtpArm turn2;  // the RAM arm's conversation, next turn (greedy_* unused: no reference stream)
};

struct SsdMtpVerdict {
  bool pass = false;
  bool inconclusive = false;  // every hard gate held, but the run cannot show the rows matter
  const char* stage = "";     // which gate failed / was inconclusive (empty when `pass`)
  std::string reason;
};

inline SsdMtpVerdict evaluate_ssd_mtp(const SsdMtpPlan& plan, const SsdMtpObserved& o) {
  SsdMtpVerdict v;
  auto fail = [&](const char* stage, std::string why) {
    v.pass = false;
    v.inconclusive = false;
    v.stage = stage;
    v.reason = std::move(why);
    return v;
  };
  auto num = [](uint64_t x) { return std::to_string(x); };
  auto pct = [](double x) {
    char b[32];
    std::snprintf(b, sizeof(b), "%.1f%%", x);
    return std::string(b);
  };
  if (!plan.ok) return fail("plan", plan.error);
  if (!o.cold.ran || !o.ram.ran || !o.ssd.ran || !o.ssd_nomtp.ran || !o.turn2.ran) {
    return fail("setup", "an arm did not run");
  }
  const uint32_t R = plan.restore_pos;
  if (o.ram.cached != R || o.ram.from_ssd != 0u) {
    return fail("ram_restore", "the RAM arm was not a RAM hit at R=" + num(R) + " (cached=" +
                                   num(o.ram.cached) + " from_ssd=" + num(o.ram.from_ssd) + ")");
  }
  if (o.ssd.from_ssd != R || o.ssd.cached != R) {
    return fail("ssd_restore", "the SSD arm was not served by an SSD restore exactly at R=" +
                                   num(R) + " (from_ssd=" + num(o.ssd.from_ssd) + " cached=" +
                                   num(o.ssd.cached) + ")");
  }
  if (o.ssd.mtp_slots_restored != plan.expect_mtp_slots) {
    return fail("ssd_mtp_rows", "the SSD restore put back " + num(o.ssd.mtp_slots_restored) +
                                    " MTP slots, expected R-1=" + num(plan.expect_mtp_slots));
  }
  if (o.ssd_nomtp.from_ssd != R || o.ssd_nomtp.cached != R || o.ssd_nomtp.mtp_slots_restored != 0u) {
    return fail("control_restore",
                "the withheld-rows arm was not an SSD restore at R without MTP rows (from_ssd=" +
                    num(o.ssd_nomtp.from_ssd) + " mtp_slots=" + num(o.ssd_nomtp.mtp_slots_restored) + ")");
  }
  // The production order is restore -> prompt pass -> MTP decode -> capture for the NEXT reopen. A
  // history flag that misfires there would write every later turn without MTP rows and nothing
  // else would notice, so the entry a tiered arm would write after its generation is checked: a
  // complete history carries every slot below its position (pos - 1); the rows-withheld arm has an
  // incomplete history, so its entry must carry none (fallback zeros are never re-persisted).
  {
    const struct { const char* name; const SsdMtpArm* arm; bool rows; } tiered[] = {
        {"ram", &o.ram, true}, {"ssd", &o.ssd, true}, {"ssd_nomtp", &o.ssd_nomtp, false}};
    for (const auto& t : tiered) {
      if (t.arm->capture_pos <= R) {
        return fail("capture_after_decode",
                    std::string("arm '") + t.name + "' built no SSD entry deeper than the restore point R=" +
                        num(R) + " after its generation (capture_pos=" + num(t.arm->capture_pos) +
                        "): the post-restore prompt pass and decode were not covered");
      }
      const uint32_t want = t.rows ? t.arm->capture_pos - 1u : 0u;
      if (t.arm->capture_mtp_slots != want) {
        return fail("capture_after_decode",
                    std::string("arm '") + t.name + "' would write its next SSD entry (" +
                        num(t.arm->capture_pos) + " tokens) with " + num(t.arm->capture_mtp_slots) +
                        " MTP slots, expected " + num(want) +
                        (t.rows ? " (the history flag dropped between restore and capture)"
                                : " (fallback zeros must not be persisted as rows)"));
      }
    }
  }
  // Turn 2 is the real chat sequence: decode (turn 1) -> restore (turn 2, RAM) -> prompt pass -> decode
  // -> capture. It only counts when the RAM tier served the turn-2 request from at least |R1| tokens;
  // otherwise it is a cold recompute that trivially carries rows and proves nothing (INCONCLUSIVE below).
  const bool turn2_served = (o.turn2.from_ssd == 0u && o.turn2.cached >= plan.len_req);
  if (turn2_served) {
    if (o.turn2.capture_pos <= plan.len_req) {
      return fail("turn2_capture", "the entry built after turn 2 is " + num(o.turn2.capture_pos) +
                                       " tokens, not deeper than |R1|=" + num(plan.len_req));
    }
    if (o.turn2.capture_mtp_slots != o.turn2.capture_pos - 1u) {
      return fail("turn2_capture",
                  "after decode -> RAM restore (cached " + num(o.turn2.cached) + ") -> prompt pass -> decode the "
                  "next entry (" + num(o.turn2.capture_pos) + " tokens) carries " + num(o.turn2.capture_mtp_slots) +
                  " MTP slots, expected " + num(o.turn2.capture_pos - 1u) +
                  " (every later turn of a long chat would be written without MTP rows)");
    }
  }
  const struct { const char* name; const SsdMtpArm* arm; } arms[] = {
      {"cold", &o.cold}, {"ram", &o.ram}, {"ssd", &o.ssd}, {"ssd_nomtp", &o.ssd_nomtp}};
  for (const auto& a : arms) {
    if (a.arm->greedy_total == 0u || a.arm->greedy_equal != a.arm->greedy_total) {
      return fail("identity", std::string("arm '") + a.name +
                                  "' differs from the no-MTP greedy reference (" +
                                  num(a.arm->greedy_equal) + "/" + num(a.arm->greedy_total) + ")");
    }
  }
  const double cold = o.cold.accept_pct();
  const double ram_d = o.ram.accept_pct() - cold;
  const double ssd_d = o.ssd.accept_pct() - cold;
  if (o.ssd.drafted < kSsdMtpMinDrafted || o.ram.drafted < kSsdMtpMinDrafted ||
      o.cold.drafted < kSsdMtpMinDrafted) {
    return fail("drafts", "too few drafted tokens to compare acceptance (cold=" + num(o.cold.drafted) +
                              " ram=" + num(o.ram.drafted) + " ssd=" + num(o.ssd.drafted) + ")");
  }
  if (ssd_d < -kSsdMtpCloseTolerancePct) {
    return fail("ssd_acceptance", "SSD-restored acceptance " + pct(o.ssd.accept_pct()) + " is more than " +
                                      pct(kSsdMtpCloseTolerancePct) + " below cold " + pct(cold));
  }
  if (ram_d < -kSsdMtpCloseTolerancePct) {
    return fail("ram_acceptance", "RAM-restored acceptance " + pct(o.ram.accept_pct()) + " is more than " +
                                      pct(kSsdMtpCloseTolerancePct) + " below cold " + pct(cold));
  }
  auto inconclusive = [&](const char* stage, std::string why) {
    v.pass = false;
    v.inconclusive = true;
    v.stage = stage;
    v.reason = std::move(why);
    return v;
  };
  if (!turn2_served) {
    return inconclusive("turn2", "the turn-2 request was not served from RAM at >= |R1| (cached=" +
                                     num(o.turn2.cached) + " from_ssd=" + num(o.turn2.from_ssd) +
                                     "): the decode -> restore -> capture sequence was not exercised");
  }
  if (cold < kSsdMtpMinBaselinePct) {
    return inconclusive("baseline", "cold acceptance " + pct(cold) + " is below " +
                                        pct(kSsdMtpMinBaselinePct) + ": the stream cannot tell a "
                                        "restored history from an empty one");
  }
  const double ctl = o.ssd_nomtp.accept_pct();
  if (ctl > cold - kSsdMtpControlGapPct) {
    return inconclusive("control", "the withheld-rows control accepts " + pct(ctl) + " vs cold " +
                                       pct(cold) + " (needs a gap of " + pct(kSsdMtpControlGapPct) +
                                       "): this run cannot show that the restored rows matter");
  }
  v.pass = true;
  return v;
}

// ============================================================================
// Ticket 54 (v1.4 Roadmap #4): Rolling 64-Aligned End-of-Decode Checkpoints
// & Zero-Copy `live_hit` Rescue
// ============================================================================

/// Compute the 64-aligned end-of-decode checkpoint position for a finished request of `seq_len`
/// tokens whose deepest prior checkpoint is `last_checkpoint_pos`. Returns
/// `aligned = floor_align(seq_len, align)` whenever `aligned > 0` and
/// `aligned >= last_checkpoint_pos + min_delta`, else `0`.
inline uint32_t plan_end_of_decode_checkpoint_pos(uint32_t seq_len,
                                                  uint32_t last_checkpoint_pos,
                                                  uint32_t align = 64u,
                                                  uint32_t min_delta = 64u) noexcept {
  if (align == 0u || seq_len < align) return 0u;
  const uint32_t aligned =
      ((align & (align - 1u)) == 0u) ? (seq_len & ~(align - 1u)) : ((seq_len / align) * align);
  if (aligned == 0u || aligned < last_checkpoint_pos) return 0u;
  if ((aligned - last_checkpoint_pos) < min_delta) return 0u;
  return aligned;
}

/// Returns true when the live recurrent state matches `slot_seq_len == lcp` (`lcp > 0`,
/// `recurrent_live == true`) and either no checkpoint exists (`best_ckpt_pos == 0`) or `lcp`
/// exceeds the deepest checkpoint by at least `64` tokens, enabling zero-copy `live_hit` rescue
/// on multi-turn continuations even when decode ended at a non-64-aligned length.
inline bool plan_live_hit_rescue(uint32_t lcp,
                                 uint32_t slot_seq_len,
                                 uint32_t best_ckpt_pos,
                                 bool recurrent_live) noexcept {
  if (!recurrent_live || lcp == 0u || slot_seq_len != lcp) return false;
  if (best_ckpt_pos == 0u) return true;
  return lcp > best_ckpt_pos && (lcp - best_ckpt_pos) >= 64u;
}


// ============================================================================
// Ticket 02 (v1.6): Exact turn-boundary (end-of-decode / pre-<think>) checkpoints
// & unconsumed-tail trimming
// ============================================================================

/// Exact turn-boundary checkpoint position: unlike the 64-aligned rolling grid, the state at the
/// exact emitted-token boundary (`used`) is saved even when unaligned, so the next turn reuses
/// `prev_prompt + prev_generated` with zero re-prefill of the prior reply. Returns 0 when there is
/// nothing new to save (`used == 0`, unchanged, behind the deepest checkpoint, or closer than
/// `min_delta` tokens to it).
inline uint32_t plan_turn_boundary_checkpoint_pos(uint32_t used,
                                                  uint32_t last_checkpoint_pos,
                                                  uint32_t min_delta = 1u) noexcept {
  if (used == 0u) return 0u;
  if (used == last_checkpoint_pos) return 0u;
  if (last_checkpoint_pos > 0u) {
    if (used < last_checkpoint_pos) return 0u;
    const uint32_t delta = (min_delta > 0u) ? min_delta : 1u;
    if ((used - last_checkpoint_pos) < delta) return 0u;
  }
  return used;
}

struct TailTrimPlan {
  uint32_t drop = 0;            // tokens to remove from the committed tail
  uint32_t keep_len = 0;        // exact kept history length
  bool kept_stop_token = false; // a trailing stop token was retained at the boundary
  bool needs_rewind = false;    // drop > 0: recurrent state must rewind to keep_len
};

/// Plan the trim of `rollback_tokens` unconsumed speculative tokens from a committed history of
/// `seq_len` tokens. Only `<|im_end|>` (`im_end_id`) is retained at the kept boundary, because
/// Qwen4's ChatTemplate renders `<|im_end|>` at the end of assistant turns in the next prompt and
/// never renders `<|endoftext|>` (`eos_id`); an emitted `eos_id` must be trimmed like any other
/// token. Pure host arithmetic.
inline TailTrimPlan plan_unconsumed_tail_trim(const std::vector<uint32_t>& history,
                                              uint32_t seq_len,
                                              uint32_t rollback_tokens,
                                              uint32_t im_end_id,
                                              uint32_t eos_id) noexcept {
  (void)eos_id;
  TailTrimPlan out{};
  uint32_t drop = std::min<uint32_t>(rollback_tokens, seq_len);
  bool kept_stop = false;
  if (drop > 0u) {
    const uint32_t boundary = seq_len - drop;
    if (static_cast<size_t>(boundary) < history.size()) {
      const uint32_t tok = history[boundary];
      const bool stop = (im_end_id != 0u && tok == im_end_id);
      if (stop) {
        --drop;
        kept_stop = true;
      }
    }
  }
  out.drop = drop;
  out.keep_len = seq_len - drop;
  out.kept_stop_token = kept_stop;
  out.needs_rewind = (drop > 0u);
  return out;
}

/// Ticket 02 (v1.6) cold-review fix: unaligned turn-boundary SSD capture may end inside an
/// incomplete Indexer-K pool row (tokens_per_row > 1, `P % tokens_per_row != 0`). The trailing
/// partial row in `[0, rows)` covers tokens >= P (stale VRAM) and must not take part in the
/// content-addressed block hash; callers zero `[byte_offset, byte_offset + byte_len)` inside the
/// section's host payload before writing. Returns false when the section has no incomplete tail
/// row (non-pooled section, aligned P, or rows already bounded to complete pools).
inline bool turn_boundary_incomplete_pool_row(uint32_t P,
                                              uint64_t row_bytes,
                                              uint64_t rows,
                                              uint32_t tokens_per_row,
                                              uint64_t* byte_offset,
                                              uint64_t* byte_len) noexcept {
  if (byte_offset == nullptr || byte_len == nullptr) return false;
  *byte_offset = 0u;
  *byte_len = 0u;
  if (tokens_per_row <= 1u || row_bytes == 0u) return false;
  const uint64_t complete = static_cast<uint64_t>(P / tokens_per_row);
  if (rows <= complete) return false;
  const uint64_t tail_rows = rows - complete;
  if (complete > (UINT64_MAX / row_bytes) || tail_rows > (UINT64_MAX / row_bytes)) return false;
  *byte_offset = complete * row_bytes;
  *byte_len = tail_rows * row_bytes;
  return true;
}

}  // namespace arcjet::models::qwen4
