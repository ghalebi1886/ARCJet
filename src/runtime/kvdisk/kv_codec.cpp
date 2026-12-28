#include "kv_codec.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <string_view>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace arcjet::runtime {

namespace {

constexpr uint32_t kAjlzMagic = 0x5A4C4A41u;  // "AJLZ" little-endian
constexpr uint32_t kAjkbMagic = 0x424B4A41u;  // "AJKB" little-endian (KV planar LZ4)
constexpr uint32_t kDefaultChunkBytes = 256u * 1024u;  // 256 KiB -> 64 KiB per byte plane
constexpr uint32_t kChunkCompressedFlag = 0x80000000u;
constexpr uint32_t kKvChunkModeShift = 30u;
constexpr uint32_t kKvChunkLenMask = 0x3FFFFFFFu;
constexpr uint32_t kKvChunkModeRaw = 0u;
constexpr uint32_t kKvChunkModeLz4 = 1u;
constexpr uint32_t kKvChunkModeShuf2Lz4 = 2u;
constexpr size_t kAjlzHeaderFixedBytes = 20u;
constexpr size_t kAjkbHeaderFixedBytes = 20u;
constexpr uint64_t kMaxRawSnapshotBytes = 1ULL << 30;  // 1 GiB sanity cap

bool ascii_iequals(std::string_view a, std::string_view b) noexcept {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    const unsigned char ca = static_cast<unsigned char>(a[i]);
    const unsigned char cb = static_cast<unsigned char>(b[i]);
    const char la =
        (ca >= 'A' && ca <= 'Z') ? static_cast<char>(ca + ('a' - 'A')) : static_cast<char>(ca);
    const char lb =
        (cb >= 'A' && cb <= 'Z') ? static_cast<char>(cb + ('a' - 'A')) : static_cast<char>(cb);
    if (la != lb) return false;
  }
  return true;
}

inline uint32_t read_u32_le(const uint8_t* p) noexcept {
  uint32_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

inline uint64_t read_u64_le(const uint8_t* p) noexcept {
  uint64_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

inline void write_u32_le(uint8_t* p, uint32_t v) noexcept {
  std::memcpy(p, &v, sizeof(v));
}

inline void write_u64_le(uint8_t* p, uint64_t v) noexcept {
  std::memcpy(p, &v, sizeof(v));
}

void byte_shuffle_2_scalar(const uint8_t* src, uint8_t* dst, size_t n2,
                           size_t start_elem) noexcept {
  uint8_t* p0 = dst;
  uint8_t* p1 = dst + n2;
  for (size_t i = start_elem; i < n2; ++i) {
    p0[i] = src[2u * i + 0u];
    p1[i] = src[2u * i + 1u];
  }
}

void byte_unshuffle_2_scalar(const uint8_t* src, uint8_t* dst, size_t n2,
                             size_t start_elem) noexcept {
  const uint8_t* p0 = src;
  const uint8_t* p1 = src + n2;
  for (size_t i = start_elem; i < n2; ++i) {
    dst[2u * i + 0u] = p0[i];
    dst[2u * i + 1u] = p1[i];
  }
}

void byte_shuffle_4_scalar(const uint8_t* src, uint8_t* dst, size_t n4, size_t start_elem) noexcept {
  uint8_t* p0 = dst;
  uint8_t* p1 = dst + n4;
  uint8_t* p2 = dst + n4 * 2u;
  uint8_t* p3 = dst + n4 * 3u;
  for (size_t i = start_elem; i < n4; ++i) {
    p0[i] = src[4u * i + 0u];
    p1[i] = src[4u * i + 1u];
    p2[i] = src[4u * i + 2u];
    p3[i] = src[4u * i + 3u];
  }
}

void byte_unshuffle_4_scalar(const uint8_t* src, uint8_t* dst, size_t n4,
                             size_t start_elem) noexcept {
  const uint8_t* p0 = src;
  const uint8_t* p1 = src + n4;
  const uint8_t* p2 = src + n4 * 2u;
  const uint8_t* p3 = src + n4 * 3u;
  for (size_t i = start_elem; i < n4; ++i) {
    dst[4u * i + 0u] = p0[i];
    dst[4u * i + 1u] = p1[i];
    dst[4u * i + 2u] = p2[i];
    dst[4u * i + 3u] = p3[i];
  }
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
bool cpu_has_avx2() noexcept {
  static const bool kHas = __builtin_cpu_supports("avx2");
  return kHas;
}

__attribute__((target("avx2"))) size_t byte_shuffle_4_avx2(const uint8_t* src, uint8_t* dst,
                                                           size_t n4) noexcept {
  uint8_t* p0 = dst;
  uint8_t* p1 = dst + n4;
  uint8_t* p2 = dst + n4 * 2u;
  uint8_t* p3 = dst + n4 * 3u;
  const __m256i shuf = _mm256_setr_epi8(
      0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
      0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
  size_t i = 0;
  for (; i + 16u <= n4; i += 16u) {
    const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 4u * i));
    const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 4u * i + 32u));
    const __m256i s0 = _mm256_shuffle_epi8(v0, shuf);
    const __m256i s1 = _mm256_shuffle_epi8(v1, shuf);
    const __m128i a = _mm256_castsi256_si128(s0);
    const __m128i b = _mm256_extracti128_si256(s0, 1);
    const __m128i c = _mm256_castsi256_si128(s1);
    const __m128i d = _mm256_extracti128_si256(s1, 1);
    const __m128i ab01 = _mm_unpacklo_epi32(a, b);
    const __m128i cd01 = _mm_unpacklo_epi32(c, d);
    const __m128i ab23 = _mm_unpackhi_epi32(a, b);
    const __m128i cd23 = _mm_unpackhi_epi32(c, d);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(p0 + i), _mm_unpacklo_epi64(ab01, cd01));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(p1 + i), _mm_unpackhi_epi64(ab01, cd01));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(p2 + i), _mm_unpacklo_epi64(ab23, cd23));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(p3 + i), _mm_unpackhi_epi64(ab23, cd23));
  }
  return i;
}

__attribute__((target("avx2"))) size_t byte_unshuffle_4_avx2(const uint8_t* src, uint8_t* dst,
                                                             size_t n4) noexcept {
  const uint8_t* p0 = src;
  const uint8_t* p1 = src + n4;
  const uint8_t* p2 = src + n4 * 2u;
  const uint8_t* p3 = src + n4 * 3u;
  size_t i = 0;
  for (; i + 16u <= n4; i += 16u) {
    const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + i));
    const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + i));
    const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p2 + i));
    const __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p3 + i));
    const __m128i p01_lo = _mm_unpacklo_epi8(v0, v1);
    const __m128i p23_lo = _mm_unpacklo_epi8(v2, v3);
    const __m128i p01_hi = _mm_unpackhi_epi8(v0, v1);
    const __m128i p23_hi = _mm_unpackhi_epi8(v2, v3);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 4u * i + 0u), _mm_unpacklo_epi16(p01_lo, p23_lo));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 4u * i + 16u), _mm_unpackhi_epi16(p01_lo, p23_lo));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 4u * i + 32u), _mm_unpacklo_epi16(p01_hi, p23_hi));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 4u * i + 48u), _mm_unpackhi_epi16(p01_hi, p23_hi));
  }
  return i;
}
#endif

// Fast LZ4-format block compressor bounded strictly by `max_dst`.
// Returns compressed byte length (`1 .. max_dst`), or `0` if incompressible within `max_dst`.
size_t lz4_compress_block_bounded(const uint8_t* src, size_t src_len, uint8_t* dst,
                                  size_t max_dst) noexcept {
  if (src_len < 16u || max_dst == 0u) return 0u;

  constexpr size_t kHashBits = 13u;  // 8192 entries = 32 KiB (L1 resident)
  constexpr size_t kHashSize = size_t(1) << kHashBits;
  std::array<uint32_t, kHashSize> htab;
  htab.fill(0xFFFFFFFFu);

  auto hash4 = [](uint32_t v) noexcept -> size_t {
    return static_cast<size_t>((v * 2654435761u) >> (32u - kHashBits));
  };

  const uint8_t* const src_end = src + src_len;
  const uint8_t* const match_limit = src_end - 5u;
  const uint8_t* const mf_limit = src_end - 12u;
  uint8_t* op = dst;
  uint8_t* const op_end = dst + max_dst;

  const uint8_t* anchor = src;
  const uint8_t* ip = src + 1u;
  htab[hash4(read_u32_le(src))] = 0u;

  uint32_t miss_count = 1u << 5;
  while (ip <= mf_limit) {
    const uint32_t seq = read_u32_le(ip);
    const size_t h = hash4(seq);
    const uint32_t ref_idx = htab[h];
    const uint32_t cur_idx = static_cast<uint32_t>(ip - src);
    htab[h] = cur_idx;

    if (ref_idx == 0xFFFFFFFFu || (cur_idx - ref_idx) > 65535u ||
        read_u32_le(src + ref_idx) != seq) {
      const size_t step = 1u + (miss_count >> 5);
      ++miss_count;
      ip += step;
      continue;
    }

    miss_count = 1u << 5;
    const uint8_t* ref = src + ref_idx;
    while (ip > anchor && ref > src && ip[-1] == ref[-1]) {
      --ip;
      --ref;
    }

    const size_t lit_len = static_cast<size_t>(ip - anchor);
    size_t match_len = 4u;
    while (ip + match_len + 8u <= match_limit) {
      const uint64_t a = read_u64_le(ip + match_len);
      const uint64_t b = read_u64_le(ref + match_len);
      if (a == b) {
        match_len += 8u;
      } else {
        const uint64_t diff = a ^ b;
        match_len += static_cast<size_t>(__builtin_ctzll(diff) >> 3);
        goto match_done;
      }
    }
    while (ip + match_len < match_limit && ip[match_len] == ref[match_len]) {
      ++match_len;
    }
  match_done:

    const size_t ml_code = match_len - 4u;
    const size_t lit_ext = (lit_len >= 15u) ? ((lit_len - 15u) / 255u + 1u) : 0u;
    const size_t ml_ext = (ml_code >= 15u) ? ((ml_code - 15u) / 255u + 1u) : 0u;
    const size_t needed = 1u + lit_ext + lit_len + 2u + ml_ext;
    if (needed > static_cast<size_t>(op_end - op)) return 0u;

    const uint8_t tok_lit = static_cast<uint8_t>(std::min<size_t>(lit_len, 15u));
    const uint8_t tok_ml = static_cast<uint8_t>(std::min<size_t>(ml_code, 15u));
    *op++ = static_cast<uint8_t>((tok_lit << 4) | tok_ml);

    if (lit_len >= 15u) {
      size_t rem = lit_len - 15u;
      while (rem >= 255u) {
        *op++ = 255u;
        rem -= 255u;
      }
      *op++ = static_cast<uint8_t>(rem);
    }
    if (lit_len > 0u) {
      std::memcpy(op, anchor, lit_len);
      op += lit_len;
    }

    const uint16_t offset = static_cast<uint16_t>(ip - ref);
    op[0] = static_cast<uint8_t>(offset & 0xFFu);
    op[1] = static_cast<uint8_t>((offset >> 8) & 0xFFu);
    op += 2u;

    if (ml_code >= 15u) {
      size_t rem = ml_code - 15u;
      while (rem >= 255u) {
        *op++ = 255u;
        rem -= 255u;
      }
      *op++ = static_cast<uint8_t>(rem);
    }

    ip += match_len;
    anchor = ip;
    if (ip <= mf_limit) {
      htab[hash4(read_u32_le(ip - 2u))] = static_cast<uint32_t>((ip - 2u) - src);
    }
  }

  // Final literal-only sequence.
  const size_t last_lit = static_cast<size_t>(src_end - anchor);
  const size_t last_ext = (last_lit >= 15u) ? ((last_lit - 15u) / 255u + 1u) : 0u;
  if (1u + last_ext + last_lit > static_cast<size_t>(op_end - op)) return 0u;

  *op++ = static_cast<uint8_t>(std::min<size_t>(last_lit, 15u) << 4);
  if (last_lit >= 15u) {
    size_t rem = last_lit - 15u;
    while (rem >= 255u) {
      *op++ = 255u;
      rem -= 255u;
    }
    *op++ = static_cast<uint8_t>(rem);
  }
  if (last_lit > 0u) {
    std::memcpy(op, anchor, last_lit);
    op += last_lit;
  }
  return static_cast<size_t>(op - dst);
}

// Strictly hardened LZ4-format block decompressor.
bool lz4_decompress_block_safe(const uint8_t* src, size_t src_len, uint8_t* dst,
                               size_t dst_len) noexcept {
  if (dst_len == 0u) return src_len == 0u;
  if (src_len == 0u) return false;

  const uint8_t* ip = src;
  const uint8_t* const ip_end = src + src_len;
  uint8_t* op = dst;
  uint8_t* const op_end = dst + dst_len;

  while (ip < ip_end) {
    const uint8_t token = *ip++;
    size_t lit_len = static_cast<size_t>(token >> 4);
    const size_t ml_tok = static_cast<size_t>(token & 0x0Fu);

    if (lit_len == 15u) {
      uint8_t s = 0;
      do {
        if (ip >= ip_end) return false;
        s = *ip++;
        if (s > static_cast<size_t>(op_end - op) || lit_len > static_cast<size_t>(op_end - op) - s) {
          return false;
        }
        lit_len += s;
      } while (s == 255u);
    }

    if (lit_len > static_cast<size_t>(ip_end - ip) || lit_len > static_cast<size_t>(op_end - op)) {
      return false;
    }
    if (lit_len > 0u) {
      std::memcpy(op, ip, lit_len);
      ip += lit_len;
      op += lit_len;
    }

    if (ip == ip_end) {
      // Final sequence in an LZ4 block is always literal-only (match nibble == 0).
      return ml_tok == 0u && op == op_end;
    }

    if (static_cast<size_t>(ip_end - ip) < 2u) return false;
    const size_t offset = static_cast<size_t>(ip[0]) | (static_cast<size_t>(ip[1]) << 8);
    ip += 2u;
    if (offset == 0u || offset > static_cast<size_t>(op - dst)) return false;

    size_t match_len = 4u + ml_tok;
    if (ml_tok == 15u) {
      uint8_t s = 0;
      do {
        if (ip >= ip_end) return false;
        s = *ip++;
        if (s > static_cast<size_t>(op_end - op) ||
            match_len > static_cast<size_t>(op_end - op) - s) {
          return false;
        }
        match_len += s;
      } while (s == 255u);
    }

    if (match_len > static_cast<size_t>(op_end - op)) return false;

    if (offset >= match_len) {
      std::memcpy(op, op - offset, match_len);
      op += match_len;
    } else if (offset == 1u) {
      std::memset(op, op[-1], match_len);
      op += match_len;
    } else {
      const uint8_t* ref = op - offset;
      for (size_t i = 0; i < match_len; ++i) {
        op[i] = ref[i];
      }
      op += match_len;
    }
  }
  return ip == ip_end && op == op_end;
}

}  // namespace

bool parse_kv_cache_compress_value(const char* val, bool default_val, bool* is_valid_out) noexcept {
  if (is_valid_out) *is_valid_out = true;
  if (val == nullptr || val[0] == '\0') return default_val;
  const std::string_view sv(val);
  if (sv == "1" || ascii_iequals(sv, "true") || ascii_iequals(sv, "on")) return true;
  if (sv == "0" || ascii_iequals(sv, "false") || ascii_iequals(sv, "off")) return false;
  if (is_valid_out) *is_valid_out = false;
  return default_val;
}

bool kv_cache_compress_enabled() noexcept {
  const char* env = std::getenv("ARCJET_KV_CACHE_COMPRESS");
  bool valid = true;
  const bool enabled = parse_kv_cache_compress_value(env, /*default_val=*/true, &valid);
  if (!valid && env != nullptr) {
    static std::mutex warn_mu;
    static std::string last_warned;
    bool should_warn = false;
    {
      std::lock_guard<std::mutex> lk(warn_mu);
      if (last_warned != env) {
        last_warned = env;
        should_warn = true;
      }
    }
    if (should_warn) {
      std::fprintf(stderr,
                   "[arcjet-ssd-cache] WARNING: invalid ARCJET_KV_CACHE_COMPRESS='%s' "
                   "(expected 1/true/on or 0/false/off); using true\n",
                   env);
    }
  }
  return enabled;
}

bool kv_block_compress_enabled(bool default_val) {
  const char* env = std::getenv("ARCJET_KV_BLOCK_COMPRESS");
  bool valid = true;
  const bool enabled = parse_kv_cache_compress_value(env, default_val, &valid);
  if (!valid && env != nullptr) {
    static std::mutex warn_mu;
    static std::string last_warned;
    bool should_warn = false;
    {
      std::lock_guard<std::mutex> lk(warn_mu);
      if (last_warned != env) {
        last_warned = env;
        should_warn = true;
      }
    }
    if (should_warn) {
      std::fprintf(stderr,
                   "[arcjet-ssd-cache] WARNING: invalid ARCJET_KV_BLOCK_COMPRESS='%s' "
                   "(expected 1/true/on or 0/false/off); using %s\n",
                   env, default_val ? "true" : "false");
    }
  }
  return enabled;
}

void byte_shuffle_2(const uint8_t* src, uint8_t* dst, size_t len) noexcept {
  if (len == 0u || src == nullptr || dst == nullptr) return;
  const size_t n2 = len / 2u;
  size_t done = 0u;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
  uint8_t* p0 = dst;
  uint8_t* p1 = dst + n2;
  for (; done + 16u <= n2; done += 16u) {
    const uint8x16x2_t v = vld2q_u8(src + 2u * done);
    vst1q_u8(p0 + done, v.val[0]);
    vst1q_u8(p1 + done, v.val[1]);
  }
#endif
  if (done < n2) {
    byte_shuffle_2_scalar(src, dst, n2, done);
  }
  const size_t tail_off = n2 * 2u;
  if (tail_off < len) {
    dst[tail_off] = src[tail_off];
  }
}

void byte_unshuffle_2(const uint8_t* src, uint8_t* dst, size_t len) noexcept {
  if (len == 0u || src == nullptr || dst == nullptr) return;
  const size_t n2 = len / 2u;
  size_t done = 0u;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
  const uint8_t* p0 = src;
  const uint8_t* p1 = src + n2;
  for (; done + 16u <= n2; done += 16u) {
    uint8x16x2_t v;
    v.val[0] = vld1q_u8(p0 + done);
    v.val[1] = vld1q_u8(p1 + done);
    vst2q_u8(dst + 2u * done, v);
  }
#endif
  if (done < n2) {
    byte_unshuffle_2_scalar(src, dst, n2, done);
  }
  const size_t tail_off = n2 * 2u;
  if (tail_off < len) {
    dst[tail_off] = src[tail_off];
  }
}

void byte_shuffle_4(const uint8_t* src, uint8_t* dst, size_t len) noexcept {
  if (len == 0u || src == nullptr || dst == nullptr) return;
  const size_t n4 = len / 4u;
  size_t done = 0u;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
  uint8_t* p0 = dst;
  uint8_t* p1 = dst + n4;
  uint8_t* p2 = dst + n4 * 2u;
  uint8_t* p3 = dst + n4 * 3u;
  for (; done + 16u <= n4; done += 16u) {
    const uint8x16x4_t v = vld4q_u8(src + 4u * done);
    vst1q_u8(p0 + done, v.val[0]);
    vst1q_u8(p1 + done, v.val[1]);
    vst1q_u8(p2 + done, v.val[2]);
    vst1q_u8(p3 + done, v.val[3]);
  }
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  if (cpu_has_avx2()) {
    done = byte_shuffle_4_avx2(src, dst, n4);
  }
#endif
  if (done < n4) {
    byte_shuffle_4_scalar(src, dst, n4, done);
  }
  const size_t tail_off = n4 * 4u;
  if (tail_off < len) {
    std::memcpy(dst + tail_off, src + tail_off, len - tail_off);
  }
}

void byte_unshuffle_4(const uint8_t* src, uint8_t* dst, size_t len) noexcept {
  if (len == 0u || src == nullptr || dst == nullptr) return;
  const size_t n4 = len / 4u;
  size_t done = 0u;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
  const uint8_t* p0 = src;
  const uint8_t* p1 = src + n4;
  const uint8_t* p2 = src + n4 * 2u;
  const uint8_t* p3 = src + n4 * 3u;
  for (; done + 16u <= n4; done += 16u) {
    uint8x16x4_t v;
    v.val[0] = vld1q_u8(p0 + done);
    v.val[1] = vld1q_u8(p1 + done);
    v.val[2] = vld1q_u8(p2 + done);
    v.val[3] = vld1q_u8(p3 + done);
    vst4q_u8(dst + 4u * done, v);
  }
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  if (cpu_has_avx2()) {
    done = byte_unshuffle_4_avx2(src, dst, n4);
  }
#endif
  if (done < n4) {
    byte_unshuffle_4_scalar(src, dst, n4, done);
  }
  const size_t tail_off = n4 * 4u;
  if (tail_off < len) {
    std::memcpy(dst + tail_off, src + tail_off, len - tail_off);
  }
}

bool try_compress_snapshot_blob(const uint8_t* raw, size_t raw_len,
                                std::vector<uint8_t>* out_compressed) {
  if (out_compressed == nullptr) return false;
  out_compressed->clear();
  if (raw == nullptr || raw_len < 64u || raw_len > kMaxRawSnapshotBytes) return false;

  // Target strictly < 0.92 * raw_len: out_bytes * 100 < raw_len * 92.
  const size_t max_total_bytes = static_cast<size_t>((static_cast<uint64_t>(raw_len) * 92ULL - 1ULL) / 100ULL);
  const uint32_t chunk_bytes = kDefaultChunkBytes;
  const uint32_t num_chunks =
      static_cast<uint32_t>((static_cast<uint64_t>(raw_len) + chunk_bytes - 1u) / chunk_bytes);
  const size_t hdr_bytes = kAjlzHeaderFixedBytes + static_cast<size_t>(num_chunks) * sizeof(uint32_t);
  if (hdr_bytes >= max_total_bytes) return false;

  out_compressed->resize(hdr_bytes, 0u);
  out_compressed->reserve(std::min<size_t>(max_total_bytes, raw_len));

  write_u32_le(out_compressed->data() + 0u, kAjlzMagic);
  write_u32_le(out_compressed->data() + 4u, chunk_bytes);
  write_u64_le(out_compressed->data() + 8u, static_cast<uint64_t>(raw_len));
  write_u32_le(out_compressed->data() + 16u, num_chunks);

  std::vector<uint8_t> shuffled(std::min<size_t>(raw_len, chunk_bytes));
  std::vector<uint8_t> comp_chunk(std::min<size_t>(raw_len, chunk_bytes));

  for (uint32_t c = 0; c < num_chunks; ++c) {
    const size_t off = static_cast<size_t>(c) * chunk_bytes;
    const size_t clen = std::min<size_t>(chunk_bytes, raw_len - off);
    byte_shuffle_4(raw + off, shuffled.data(), clen);

    const size_t lz_len =
        lz4_compress_block_bounded(shuffled.data(), clen, comp_chunk.data(), clen - 1u);
    const bool use_lz = (lz_len > 0u && lz_len < clen);
    const size_t emit_len = use_lz ? lz_len : clen;

    if (out_compressed->size() + emit_len > max_total_bytes) {
      out_compressed->clear();
      return false;
    }

    const uint32_t entry = use_lz ? (kChunkCompressedFlag | static_cast<uint32_t>(lz_len))
                                  : static_cast<uint32_t>(clen);
    write_u32_le(out_compressed->data() + kAjlzHeaderFixedBytes + c * sizeof(uint32_t), entry);

    const uint8_t* src_ptr = use_lz ? comp_chunk.data() : (raw + off);
    out_compressed->insert(out_compressed->end(), src_ptr, src_ptr + emit_len);
  }

  if (static_cast<uint64_t>(out_compressed->size()) * 100ULL >=
      static_cast<uint64_t>(raw_len) * 92ULL) {
    out_compressed->clear();
    return false;
  }
  return true;
}

bool decompress_snapshot_blob(const uint8_t* stored, size_t stored_len,
                              uint64_t expected_raw_len, std::vector<uint8_t>* out_raw) {
  if (out_raw == nullptr) return false;
  out_raw->clear();
  if (stored == nullptr || stored_len < kAjlzHeaderFixedBytes ||
      expected_raw_len == 0u || expected_raw_len > kMaxRawSnapshotBytes) {
    return false;
  }

  const uint32_t magic = read_u32_le(stored + 0u);
  const uint32_t chunk_bytes = read_u32_le(stored + 4u);
  const uint64_t raw_len = read_u64_le(stored + 8u);
  const uint32_t num_chunks = read_u32_le(stored + 16u);

  if (magic != kAjlzMagic || raw_len != expected_raw_len ||
      chunk_bytes < 1024u || chunk_bytes > (16u << 20) || num_chunks == 0u) {
    return false;
  }
  const uint64_t expected_chunks = (raw_len + chunk_bytes - 1u) / chunk_bytes;
  if (num_chunks != expected_chunks) return false;

  const uint64_t dir_bytes = kAjlzHeaderFixedBytes + static_cast<uint64_t>(num_chunks) * 4ULL;
  if (dir_bytes > stored_len) return false;

  out_raw->resize(static_cast<size_t>(raw_len));
  std::vector<uint8_t> shuffled(std::min<size_t>(static_cast<size_t>(raw_len), chunk_bytes));

  size_t in_off = static_cast<size_t>(dir_bytes);
  for (uint32_t c = 0; c < num_chunks; ++c) {
    const uint32_t entry =
        read_u32_le(stored + kAjlzHeaderFixedBytes + static_cast<size_t>(c) * sizeof(uint32_t));
    const bool is_comp = (entry & kChunkCompressedFlag) != 0u;
    const size_t c_stored = static_cast<size_t>(entry & ~kChunkCompressedFlag);

    const size_t raw_off = static_cast<size_t>(c) * chunk_bytes;
    const size_t c_raw = std::min<size_t>(chunk_bytes, static_cast<size_t>(raw_len) - raw_off);

    if (c_stored == 0u || c_stored > stored_len - in_off) {
      out_raw->clear();
      return false;
    }

    if (is_comp) {
      if (c_stored >= c_raw) {
        out_raw->clear();
        return false;
      }
      if (!lz4_decompress_block_safe(stored + in_off, c_stored, shuffled.data(), c_raw)) {
        out_raw->clear();
        return false;
      }
      byte_unshuffle_4(shuffled.data(), out_raw->data() + raw_off, c_raw);
    } else {
      if (c_stored != c_raw) {
        out_raw->clear();
        return false;
      }
      std::memcpy(out_raw->data() + raw_off, stored + in_off, c_raw);
    }
    in_off += c_stored;
  }

  if (in_off != stored_len) {
    out_raw->clear();
    return false;
  }
  return true;
}

bool try_compress_kv_block(const uint8_t* raw, size_t raw_len,
                           const std::vector<KvBlockSectionMeta>& sections,
                           std::vector<uint8_t>* out_compressed) {
  if (out_compressed == nullptr) return false;
  out_compressed->clear();
  if (raw == nullptr || raw_len < 64u || raw_len > kMaxRawSnapshotBytes) return false;

  // Target strictly < 0.96 * raw_len: out_bytes * 100 < raw_len * 96.
  const size_t max_total_bytes =
      static_cast<size_t>((static_cast<uint64_t>(raw_len) * 96ULL - 1ULL) / 100ULL);

  // Build ordered non-overlapping [offset, len, is_fp16] spans covering [0, raw_len).
  struct Span {
    size_t off = 0;
    size_t len = 0;
    bool is_fp16 = false;
  };
  std::vector<Span> sorted_secs;
  sorted_secs.reserve(sections.size());
  for (const auto& s : sections) {
    if (s.byte_len == 0u || s.payload_offset >= raw_len) continue;
    const size_t clamped_len =
        static_cast<size_t>(std::min<uint64_t>(s.byte_len, raw_len - s.payload_offset));
    if (clamped_len > 0u) {
      sorted_secs.push_back(Span{static_cast<size_t>(s.payload_offset), clamped_len,
                                 s.is_fp16_plane});
    }
  }
  std::sort(sorted_secs.begin(), sorted_secs.end(),
            [](const Span& a, const Span& b) { return a.off < b.off; });

  std::vector<Span> chunks;
  auto push_split = [&](size_t off, size_t len, bool is_fp16) {
    size_t pos = 0;
    while (pos < len) {
      const size_t clen = std::min<size_t>(kDefaultChunkBytes, len - pos);
      chunks.push_back(Span{off + pos, clen, is_fp16});
      pos += clen;
    }
  };

  size_t cursor = 0u;
  for (const auto& s : sorted_secs) {
    if (s.off > cursor) {
      push_split(cursor, s.off - cursor, false);
    }
    const size_t s_begin = std::max(cursor, s.off);
    const size_t s_end = s.off + s.len;
    if (s_end > s_begin) {
      push_split(s_begin, s_end - s_begin, s.is_fp16);
      cursor = s_end;
    }
  }
  if (cursor < raw_len) {
    push_split(cursor, raw_len - cursor, false);
  }
  if (chunks.empty() || chunks.size() > (1u << 20)) return false;

  const uint32_t num_chunks = static_cast<uint32_t>(chunks.size());
  // Directory entry: [u32 raw_chunk_len, u32 (mode << 30) | stored_chunk_len]
  const size_t hdr_bytes = kAjkbHeaderFixedBytes + static_cast<size_t>(num_chunks) * 8u;
  if (hdr_bytes >= max_total_bytes) return false;

  out_compressed->resize(hdr_bytes, 0u);
  out_compressed->reserve(std::min<size_t>(max_total_bytes, raw_len));

  write_u32_le(out_compressed->data() + 0u, kAjkbMagic);
  write_u32_le(out_compressed->data() + 4u, kDefaultChunkBytes);
  write_u64_le(out_compressed->data() + 8u, static_cast<uint64_t>(raw_len));
  write_u32_le(out_compressed->data() + 16u, num_chunks);

  std::vector<uint8_t> shuffled(kDefaultChunkBytes);
  std::vector<uint8_t> comp_buf(kDefaultChunkBytes);

  for (uint32_t c = 0; c < num_chunks; ++c) {
    const Span& sp = chunks[c];
    const uint8_t* src_raw = raw + sp.off;
    uint32_t mode = kKvChunkModeRaw;
    size_t emit_len = sp.len;
    const uint8_t* emit_ptr = src_raw;

    if (sp.len >= 32u) {
      if (sp.is_fp16) {
        byte_shuffle_2(src_raw, shuffled.data(), sp.len);
        const size_t lz_len =
            lz4_compress_block_bounded(shuffled.data(), sp.len, comp_buf.data(), sp.len - 1u);
        if (lz_len > 0u && lz_len < sp.len) {
          mode = kKvChunkModeShuf2Lz4;
          emit_len = lz_len;
          emit_ptr = comp_buf.data();
        }
      } else {
        const size_t lz_len =
            lz4_compress_block_bounded(src_raw, sp.len, comp_buf.data(), sp.len - 1u);
        if (lz_len > 0u && lz_len < sp.len) {
          mode = kKvChunkModeLz4;
          emit_len = lz_len;
          emit_ptr = comp_buf.data();
        }
      }
    }

    if (out_compressed->size() + emit_len > max_total_bytes) {
      out_compressed->clear();
      return false;
    }

    const size_t dir_off = kAjkbHeaderFixedBytes + static_cast<size_t>(c) * 8u;
    write_u32_le(out_compressed->data() + dir_off, static_cast<uint32_t>(sp.len));
    write_u32_le(out_compressed->data() + dir_off + 4u,
                 (mode << kKvChunkModeShift) | static_cast<uint32_t>(emit_len));
    out_compressed->insert(out_compressed->end(), emit_ptr, emit_ptr + emit_len);
  }

  if (static_cast<uint64_t>(out_compressed->size()) * 100ULL >=
      static_cast<uint64_t>(raw_len) * 96ULL) {
    out_compressed->clear();
    return false;
  }
  return true;
}

bool decompress_kv_block(const uint8_t* stored, size_t stored_len,
                         uint64_t expected_raw_len, std::vector<uint8_t>* out_raw) {
  if (out_raw == nullptr) return false;
  out_raw->clear();
  if (stored == nullptr || stored_len < kAjkbHeaderFixedBytes ||
      expected_raw_len == 0u || expected_raw_len > kMaxRawSnapshotBytes) {
    return false;
  }

  const uint32_t magic = read_u32_le(stored + 0u);
  const uint32_t max_chunk = read_u32_le(stored + 4u);
  const uint64_t raw_len = read_u64_le(stored + 8u);
  const uint32_t num_chunks = read_u32_le(stored + 16u);
  if (magic != kAjkbMagic || raw_len != expected_raw_len || max_chunk < 1024u ||
      max_chunk > (16u << 20) || num_chunks == 0u || num_chunks > (1u << 20)) {
    return false;
  }

  const uint64_t dir_bytes = kAjkbHeaderFixedBytes + static_cast<uint64_t>(num_chunks) * 8ULL;
  if (dir_bytes > stored_len) return false;

  out_raw->resize(static_cast<size_t>(raw_len));
  std::vector<uint8_t> scratch;
  size_t in_off = static_cast<size_t>(dir_bytes);
  size_t out_off = 0u;

  for (uint32_t c = 0; c < num_chunks; ++c) {
    const size_t dir_off = kAjkbHeaderFixedBytes + static_cast<size_t>(c) * 8u;
    const size_t c_raw = static_cast<size_t>(read_u32_le(stored + dir_off));
    const uint32_t tag = read_u32_le(stored + dir_off + 4u);
    const uint32_t mode = tag >> kKvChunkModeShift;
    const size_t c_stored = static_cast<size_t>(tag & kKvChunkLenMask);

    if (c_raw == 0u || c_raw > max_chunk || c_raw > raw_len - out_off ||
        c_stored == 0u || c_stored > stored_len - in_off) {
      out_raw->clear();
      return false;
    }

    if (mode == kKvChunkModeRaw) {
      if (c_stored != c_raw) {
        out_raw->clear();
        return false;
      }
      std::memcpy(out_raw->data() + out_off, stored + in_off, c_raw);
    } else if (mode == kKvChunkModeLz4) {
      if (c_stored >= c_raw ||
          !lz4_decompress_block_safe(stored + in_off, c_stored, out_raw->data() + out_off, c_raw)) {
        out_raw->clear();
        return false;
      }
    } else if (mode == kKvChunkModeShuf2Lz4) {
      if (scratch.size() < c_raw) scratch.resize(c_raw);
      if (c_stored >= c_raw ||
          !lz4_decompress_block_safe(stored + in_off, c_stored, scratch.data(), c_raw)) {
        out_raw->clear();
        return false;
      }
      byte_unshuffle_2(scratch.data(), out_raw->data() + out_off, c_raw);
    } else {
      out_raw->clear();
      return false;
    }

    in_off += c_stored;
    out_off += c_raw;
  }

  if (in_off != stored_len || out_off != raw_len) {
    out_raw->clear();
    return false;
  }
  return true;
}

}  // namespace arcjet::runtime
