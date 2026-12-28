#include "arcjet/cpu_ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#if defined(__AVX2__) && defined(__F16C__)
#include <immintrin.h>
#endif

namespace arcjet::cpu {

namespace {

inline uint16_t read_u16_le(const uint8_t* p) noexcept {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t read_u32_le(const uint8_t* p) noexcept {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

inline void write_u16_le(uint8_t* p, uint16_t v) noexcept {
  p[0] = static_cast<uint8_t>(v & 0xFFu);
  p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

inline void write_u32_le(uint8_t* p, uint32_t v) noexcept {
  p[0] = static_cast<uint8_t>(v & 0xFFu);
  p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
  p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
  p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) noexcept {
  if (j < 4) {
    d = q[j] & 63u;
    m = q[j + 4] & 63u;
  } else {
    d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
    m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
  }
}

inline constexpr size_t align_up_sz(size_t v, size_t a) noexcept {
  return ((v + a - 1) / a) * a;
}

inline size_t soa_sg8_idx(size_t nb, size_t kg, size_t num_kg,
                          size_t lane) noexcept {
  return (nb * num_kg + kg) * 8 + lane;
}

inline size_t vnni4_word_idx(size_t nb, size_t kb, size_t k_blocks_32,
                             size_t u, size_t lane) noexcept {
  return (nb * k_blocks_32 + kb) * 64 + u * 8 + lane;
}

inline size_t vnni2_word_idx(size_t nb, size_t kb, size_t k_blocks_16,
                             size_t u, size_t lane) noexcept {
  return (nb * k_blocks_16 + kb) * 64 + u * 8 + lane;
}

inline void write_sg8_nibble(uint8_t* plane1, size_t k_blocks_32, size_t n,
                             size_t k, uint8_t val) noexcept {
  const size_t nb = n >> 3;
  const size_t lane = n & 7u;
  const size_t kb = k >> 5;
  const size_t rem = k & 31u;
  const size_t u = rem >> 3;
  const size_t nib = rem & 7u;
  const size_t byte_off = ((nb * k_blocks_32 + kb) * 32 + u * 8 + lane) * 4;
  uint32_t w = read_u32_le(plane1 + byte_off);
  w |= (static_cast<uint32_t>(val & 0x0Fu) << (nib * 4u));
  write_u32_le(plane1 + byte_off, w);
}

inline uint8_t read_sg8_nibble(const uint8_t* plane1, size_t k_blocks_32,
                               size_t n, size_t k) noexcept {
  const size_t nb = n >> 3;
  const size_t lane = n & 7u;
  const size_t kb = k >> 5;
  const size_t rem = k & 31u;
  const size_t u = rem >> 3;
  const size_t nib = rem & 7u;
  const size_t byte_off = ((nb * k_blocks_32 + kb) * 32 + u * 8 + lane) * 4;
  const uint32_t w = read_u32_le(plane1 + byte_off);
  return static_cast<uint8_t>((w >> (nib * 4u)) & 0x0Fu);
}

inline void write_sg8_crumb(uint8_t* plane2, size_t k_blocks_32, size_t n,
                            size_t k, uint8_t crumb) noexcept {
  const size_t nb = n >> 3;
  const size_t lane = n & 7u;
  const size_t kb = k >> 5;
  const size_t rem = k & 31u;
  const size_t u = rem >> 4;
  const size_t pos = rem & 15u;
  const size_t byte_off = ((nb * k_blocks_32 + kb) * 16 + u * 8 + lane) * 4;
  uint32_t w = read_u32_le(plane2 + byte_off);
  w |= (static_cast<uint32_t>(crumb & 3u) << (pos * 2u));
  write_u32_le(plane2 + byte_off, w);
}

inline uint8_t read_sg8_crumb(const uint8_t* plane2, size_t k_blocks_32,
                              size_t n, size_t k) noexcept {
  const size_t nb = n >> 3;
  const size_t lane = n & 7u;
  const size_t kb = k >> 5;
  const size_t rem = k & 31u;
  const size_t u = rem >> 4;
  const size_t pos = rem & 15u;
  const size_t byte_off = ((nb * k_blocks_32 + kb) * 16 + u * 8 + lane) * 4;
  const uint32_t w = read_u32_le(plane2 + byte_off);
  return static_cast<uint8_t>((w >> (pos * 2u)) & 3u);
}

}  // namespace

float fp16_to_fp32(uint16_t h) noexcept {
#if defined(__AVX2__) && defined(__F16C__)
  return _cvtsh_ss(h);
#else
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;

  uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      uint32_t m = mant;
      int32_t e = -14;
      while ((m & 0x0400u) == 0) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31) {
    if (mant == 0) {
      bits = sign | 0x7F800000u;
    } else {
      bits = sign | 0x7FC00000u | (mant << 13);
    }
  } else {
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }

  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
#endif
}

uint16_t fp32_to_fp16(float f) noexcept {
#if defined(__AVX2__) && defined(__F16C__)
  return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
#else
  uint32_t bits = 0;
  std::memcpy(&bits, &f, sizeof(bits));
  const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
  const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
  const uint32_t mant = bits & 0x007FFFFFu;

  if (exp == 128) {
    if (mant == 0) {
      return static_cast<uint16_t>(sign | 0x7C00u);
    }
    uint16_t nan_mant = static_cast<uint16_t>(mant >> 13);
    if (nan_mant == 0) nan_mant = 1;
    return static_cast<uint16_t>(sign | 0x7E00u | nan_mant);
  }

  if (exp > 15) {
    return static_cast<uint16_t>(sign | 0x7C00u);
  }

  if (exp >= -14) {
    const uint32_t h_exp = static_cast<uint32_t>(exp + 15);
    const uint32_t round_bit = mant & 0x1000u;
    const uint32_t sticky = mant & 0x0FFFu;
    uint32_t h_mant = mant >> 13;
    if (round_bit && (sticky != 0 || (h_mant & 1u) != 0)) {
      ++h_mant;
      if (h_mant == 0x0400u) {
        h_mant = 0;
        if (h_exp + 1u >= 31u) {
          return static_cast<uint16_t>(sign | 0x7C00u);
        }
        return static_cast<uint16_t>(sign | ((h_exp + 1u) << 10));
      }
    }
    return static_cast<uint16_t>(sign | (h_exp << 10) | h_mant);
  }

  if (exp < -25) {
    return sign;
  }

  // Subnormal fp16
  const uint32_t full_mant = mant | 0x00800000u;
  const uint32_t shift = static_cast<uint32_t>(-14 - exp) + 13u;
  uint32_t h_mant = full_mant >> shift;
  const uint32_t rem = full_mant & ((1u << shift) - 1u);
  const uint32_t half = 1u << (shift - 1u);
  if (rem > half || (rem == half && (h_mant & 1u) != 0)) {
    ++h_mant;
  }
  return static_cast<uint16_t>(sign | h_mant);
#endif
}

void dequant_row_fp16(const uint16_t* src, float* dst, size_t n) noexcept {
  for (size_t i = 0; i < n; ++i) {
    dst[i] = fp16_to_fp32(src[i]);
  }
}

void dequant_row_q8_0(const uint8_t* src, float* dst, size_t n) noexcept {
  const size_t nb = n / 32;
  for (size_t b = 0; b < nb; ++b) {
    const uint8_t* blk = src + b * 34;
    const float d = fp16_to_fp32(read_u16_le(blk));
    const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
    float* out = dst + b * 32;
    for (size_t i = 0; i < 32; ++i) {
      out[i] = d * static_cast<float>(qs[i]);
    }
  }
}

void dequant_row_iq4_nl(const uint8_t* src, float* dst, size_t n) noexcept {
  const size_t nb = n / 32;
  for (size_t b = 0; b < nb; ++b) {
    const uint8_t* blk = src + b * 18;
    const float d = fp16_to_fp32(read_u16_le(blk));
    const uint8_t* qs = blk + 2;
    float* out = dst + b * 32;
    for (size_t j = 0; j < 16; ++j) {
      out[j] = d * static_cast<float>(kValuesIQ4NL[qs[j] & 0x0Fu]);
      out[j + 16] = d * static_cast<float>(kValuesIQ4NL[qs[j] >> 4]);
    }
  }
}

void dequant_row_iq4_xs(const uint8_t* src, float* dst, size_t n) noexcept {
  const size_t nb = n / 256;
  for (size_t b = 0; b < nb; ++b) {
    const uint8_t* blk = src + b * 136;
    const float d = fp16_to_fp32(read_u16_le(blk));
    const uint16_t scales_h = read_u16_le(blk + 2);
    const uint8_t* scales_l = blk + 4;
    const uint8_t* qs = blk + 8;
    float* out = dst + b * 256;
    for (int ib = 0; ib < 8; ++ib) {
      const int ls =
          ((scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0F) |
          (((scales_h >> (2 * ib)) & 0x03) << 4);
      const float dl = d * static_cast<float>(ls - 32);
      const uint8_t* q = qs + ib * 16;
      float* y = out + ib * 32;
      for (int j = 0; j < 16; ++j) {
        y[j] = dl * static_cast<float>(kValuesIQ4NL[q[j] & 0x0Fu]);
        y[j + 16] = dl * static_cast<float>(kValuesIQ4NL[q[j] >> 4]);
      }
    }
  }
}

void dequant_row_q5_1(const uint8_t* src, float* dst, size_t n) noexcept {
  const size_t nb = n / 32;
  for (size_t b = 0; b < nb; ++b) {
    const uint8_t* blk = src + b * 24;
    const float d = fp16_to_fp32(read_u16_le(blk));
    const float m = fp16_to_fp32(read_u16_le(blk + 2));
    const uint32_t qh = read_u32_le(blk + 4);
    const uint8_t* qs = blk + 8;
    float* out = dst + b * 32;
    for (int j = 0; j < 16; ++j) {
      const int xh0 = static_cast<int>(((qh >> j) & 1u) << 4);
      const int xh1 = static_cast<int>(((qh >> (j + 16)) & 1u) << 4);
      const int x0 = static_cast<int>(qs[j] & 0x0Fu) | xh0;
      const int x1 = static_cast<int>(qs[j] >> 4) | xh1;
      out[j] = d * static_cast<float>(x0) + m;
      out[j + 16] = d * static_cast<float>(x1) + m;
    }
  }
}

void dequant_row_q4_k(const uint8_t* src, float* dst, size_t n) noexcept {
  const size_t nb = n / 256;
  for (size_t b = 0; b < nb; ++b) {
    const uint8_t* blk = src + b * 144;
    const float d = fp16_to_fp32(read_u16_le(blk));
    const float dmin = fp16_to_fp32(read_u16_le(blk + 2));
    const uint8_t* scales = blk + 4;
    const uint8_t* qs = blk + 16;
    float* y = dst + b * 256;

    int is = 0;
    for (int j = 0; j < 256; j += 64) {
      uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
      get_scale_min_k4(is + 0, scales, sc1, m1);
      get_scale_min_k4(is + 1, scales, sc2, m2);
      const float d1 = d * static_cast<float>(sc1);
      const float min1 = dmin * static_cast<float>(m1);
      const float d2 = d * static_cast<float>(sc2);
      const float min2 = dmin * static_cast<float>(m2);
      const uint8_t* q = qs + (j / 64) * 32;
      for (int l = 0; l < 32; ++l) {
        y[j + l] = d1 * static_cast<float>(q[l] & 0x0Fu) - min1;
      }
      for (int l = 0; l < 32; ++l) {
        y[j + 32 + l] = d2 * static_cast<float>(q[l] >> 4) - min2;
      }
      is += 2;
    }
  }
}

void dequant_row_q5_k(const uint8_t* src, float* dst, size_t n) noexcept {
  const size_t nb = n / 256;
  for (size_t b = 0; b < nb; ++b) {
    const uint8_t* blk = src + b * 176;
    const float d = fp16_to_fp32(read_u16_le(blk));
    const float dmin = fp16_to_fp32(read_u16_le(blk + 2));
    const uint8_t* scales = blk + 4;
    const uint8_t* qh = blk + 16;
    const uint8_t* qs = blk + 48;
    float* y = dst + b * 256;

    int is = 0;
    uint8_t u1 = 1;
    uint8_t u2 = 2;
    for (int j = 0; j < 256; j += 64) {
      uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
      get_scale_min_k4(is + 0, scales, sc1, m1);
      get_scale_min_k4(is + 1, scales, sc2, m2);
      const float d1 = d * static_cast<float>(sc1);
      const float min1 = dmin * static_cast<float>(m1);
      const float d2 = d * static_cast<float>(sc2);
      const float min2 = dmin * static_cast<float>(m2);
      const uint8_t* ql = qs + (j / 64) * 32;
      for (int l = 0; l < 32; ++l) {
        const int v = static_cast<int>(ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16 : 0);
        y[j + l] = d1 * static_cast<float>(v) - min1;
      }
      for (int l = 0; l < 32; ++l) {
        const int v = static_cast<int>(ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0);
        y[j + 32 + l] = d2 * static_cast<float>(v) - min2;
      }
      is += 2;
      u1 = static_cast<uint8_t>(u1 << 2);
      u2 = static_cast<uint8_t>(u2 << 2);
    }
  }
}

void dequant_row_q6_k(const uint8_t* src, float* dst, size_t n) noexcept {
  const size_t nb = n / 256;
  for (size_t b = 0; b < nb; ++b) {
    const uint8_t* blk = src + b * 210;
    const uint8_t* ql = blk;
    const uint8_t* qh = blk + 128;
    const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
    const float d = fp16_to_fp32(read_u16_le(blk + 208));
    float* y = dst + b * 256;

    for (int half = 0; half < 2; ++half) {
      const uint8_t* qlp = ql + half * 64;
      const uint8_t* qhp = qh + half * 32;
      const int8_t* scp = sc + half * 8;
      float* yp = y + half * 128;
      for (int l = 0; l < 32; ++l) {
        const int is = l / 16;
        const int q1 = static_cast<int>((qlp[l] & 0x0Fu) | (((qhp[l] >> 0) & 3u) << 4)) - 32;
        const int q2 = static_cast<int>((qlp[l + 32] & 0x0Fu) | (((qhp[l] >> 2) & 3u) << 4)) - 32;
        const int q3 = static_cast<int>((qlp[l] >> 4) | (((qhp[l] >> 4) & 3u) << 4)) - 32;
        const int q4 = static_cast<int>((qlp[l + 32] >> 4) | (((qhp[l] >> 6) & 3u) << 4)) - 32;
        yp[l + 0] = d * static_cast<float>(scp[is + 0]) * static_cast<float>(q1);
        yp[l + 32] = d * static_cast<float>(scp[is + 2]) * static_cast<float>(q2);
        yp[l + 64] = d * static_cast<float>(scp[is + 4]) * static_cast<float>(q3);
        yp[l + 96] = d * static_cast<float>(scp[is + 6]) * static_cast<float>(q4);
      }
    }
  }
}

void dequant_row_w4_row128(const uint8_t* src, float* dst, size_t n) noexcept {
  const size_t nb = n / 32;
  for (size_t b = 0; b < nb; ++b) {
    const uint8_t* blk = src + b * 18;
    const float s = fp16_to_fp32(read_u16_le(blk));
    const uint8_t* qs = blk + 2;
    float* out = dst + b * 32;
    for (int j = 0; j < 16; ++j) {
      const int lo = static_cast<int>(qs[j] & 0x0Fu) - 8;
      const int hi = static_cast<int>(qs[j] >> 4) - 8;
      out[j] = s * static_cast<float>(lo);
      out[j + 16] = s * static_cast<float>(hi);
    }
  }
}

size_t quant_row_bytes(ArcjetDType dtype, size_t row_dim) noexcept {
  switch (dtype) {
    case ArcjetDType::FP32:
      return row_dim * sizeof(float);
    case ArcjetDType::FP16_XE:
      return row_dim * sizeof(uint16_t);
    case ArcjetDType::Q8_0:
      return (row_dim / 32) * 34;
    case ArcjetDType::IQ4_NL:
      return (row_dim / 32) * 18;
    case ArcjetDType::Q5_1:
      return (row_dim / 32) * 24;
    case ArcjetDType::W4_ROW128:
      return (row_dim / 32) * 18;
    default:
      return 0;
  }
}

bool dequant_engram_row(ArcjetDType dtype, const uint8_t* src, float* dst,
                        size_t row_dim) noexcept {
  switch (dtype) {
    case ArcjetDType::FP32:
      std::memcpy(dst, src, row_dim * sizeof(float));
      return true;
    case ArcjetDType::FP16_XE:
      for (size_t i = 0; i < row_dim; ++i) {
        dst[i] = fp16_to_fp32(read_u16_le(src + i * 2));
      }
      return true;
    case ArcjetDType::Q8_0:
      dequant_row_q8_0(src, dst, row_dim);
      return true;
    case ArcjetDType::IQ4_NL:
      dequant_row_iq4_nl(src, dst, row_dim);
      return true;
    case ArcjetDType::Q5_1:
      dequant_row_q5_1(src, dst, row_dim);
      return true;
    case ArcjetDType::W4_ROW128:
      dequant_row_w4_row128(src, dst, row_dim);
      return true;
    default:
      return false;
  }
}

// ============================================================================
// Xe-Tile Layout (*_XE) Reference Packers & Dequantizers
// ============================================================================

size_t fp16_xe_bytes(size_t N, size_t K) noexcept {
  if (N == 0 || K == 0) return 0;
  const size_t nb_cnt = align_up_sz(N, 8) / 8;
  const size_t k_pad = align_up_sz(K, 16);
  return nb_cnt * (k_pad / 16) * 256;
}

void pack_fp16_xe(const float* src_nk, uint8_t* dst, size_t N, size_t K) noexcept {
  if (!src_nk || !dst || N == 0 || K == 0) return;
  const size_t nb_cnt = align_up_sz(N, 8) / 8;
  const size_t k_pad = align_up_sz(K, 16);
  const size_t k_blocks_16 = k_pad / 16;
  std::memset(dst, 0, nb_cnt * k_blocks_16 * 256);

  for (size_t r = 0; r < N; ++r) {
    const size_t nb = r >> 3;
    const size_t lane = r & 7u;
    for (size_t kb = 0; kb < k_blocks_16; ++kb) {
      for (size_t u = 0; u < 8; ++u) {
        const size_t k0 = kb * 16 + u * 2;
        const uint16_t h0 = (k0 < K) ? fp32_to_fp16(src_nk[r * K + k0]) : 0;
        const uint16_t h1 = ((k0 + 1) < K) ? fp32_to_fp16(src_nk[r * K + k0 + 1]) : 0;
        const uint32_t packed = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
        write_u32_le(dst + vnni2_word_idx(nb, kb, k_blocks_16, u, lane) * 4, packed);
      }
    }
  }
}

void dequant_fp16_xe(const uint8_t* src, float* dst_nk, size_t N, size_t K) noexcept {
  if (!src || !dst_nk || N == 0 || K == 0) return;
  const size_t k_pad = align_up_sz(K, 16);
  const size_t k_blocks_16 = k_pad / 16;

  for (size_t r = 0; r < N; ++r) {
    const size_t nb = r >> 3;
    const size_t lane = r & 7u;
    for (size_t c = 0; c < K; ++c) {
      const size_t kb = c >> 4;
      const size_t u = (c & 15u) >> 1;
      const uint32_t w = read_u32_le(src + vnni2_word_idx(nb, kb, k_blocks_16, u, lane) * 4);
      const uint16_t h = static_cast<uint16_t>((c & 1u) ? (w >> 16) : (w & 0xFFFFu));
      dst_nk[r * K + c] = fp16_to_fp32(h);
    }
  }
}

size_t w8_xe_bytes(size_t N, size_t K, size_t group_size) noexcept {
  if (N == 0 || K == 0 || group_size == 0 || (group_size % 32) != 0) return 0;
  const size_t nb_cnt = align_up_sz(N, 8) / 8;
  const size_t k_pad = align_up_sz(K, group_size);
  const size_t p1 = nb_cnt * (k_pad / 32) * 256;
  const size_t p2 = nb_cnt * (k_pad / group_size) * 16;
  return p1 + p2;
}

void pack_w8_xe(const int8_t* q_nk, const uint16_t* scales_fp16_ng, uint8_t* dst,
                size_t N, size_t K, size_t group_size) noexcept {
  if (!q_nk || !scales_fp16_ng || !dst || N == 0 || K == 0 || group_size == 0 ||
      (group_size % 32) != 0) {
    return;
  }
  const size_t nb_cnt = align_up_sz(N, 8) / 8;
  const size_t k_pad = align_up_sz(K, group_size);
  const size_t k_blocks_32 = k_pad / 32;
  const size_t num_kg = k_pad / group_size;
  const size_t p1_bytes = nb_cnt * k_blocks_32 * 256;
  const size_t p2_bytes = nb_cnt * num_kg * 16;
  std::memset(dst, 0, p1_bytes + p2_bytes);

  uint8_t* p1 = dst;
  uint8_t* p2 = dst + p1_bytes;

  for (size_t r = 0; r < N; ++r) {
    const size_t nb = r >> 3;
    const size_t lane = r & 7u;
    for (size_t kb = 0; kb < k_blocks_32; ++kb) {
      for (size_t u = 0; u < 8; ++u) {
        uint32_t packed = 0;
        for (size_t b = 0; b < 4; ++b) {
          const size_t kc = kb * 32 + u * 4 + b;
          const uint8_t q = (kc < K) ? static_cast<uint8_t>(q_nk[r * K + kc]) : 0;
          packed |= (static_cast<uint32_t>(q) << (b * 8u));
        }
        write_u32_le(p1 + vnni4_word_idx(nb, kb, k_blocks_32, u, lane) * 4, packed);
      }
    }
    for (size_t kg = 0; kg < num_kg; ++kg) {
      write_u16_le(p2 + soa_sg8_idx(nb, kg, num_kg, lane) * 2,
                   scales_fp16_ng[r * num_kg + kg]);
    }
  }
}

void dequant_w8_xe(const uint8_t* src, float* dst_nk, size_t N, size_t K,
                   size_t group_size) noexcept {
  if (!src || !dst_nk || N == 0 || K == 0 || group_size == 0 || (group_size % 32) != 0) {
    return;
  }
  const size_t nb_cnt = align_up_sz(N, 8) / 8;
  const size_t k_pad = align_up_sz(K, group_size);
  const size_t k_blocks_32 = k_pad / 32;
  const size_t num_kg = k_pad / group_size;
  const size_t p1_bytes = nb_cnt * k_blocks_32 * 256;
  const uint8_t* p1 = src;
  const uint8_t* p2 = src + p1_bytes;

  for (size_t r = 0; r < N; ++r) {
    const size_t nb = r >> 3;
    const size_t lane = r & 7u;
    for (size_t c = 0; c < K; ++c) {
      const size_t kb = c >> 5;
      const size_t u = (c & 31u) >> 2;
      const uint32_t w = read_u32_le(p1 + vnni4_word_idx(nb, kb, k_blocks_32, u, lane) * 4);
      const int8_t q = static_cast<int8_t>((w >> ((c & 3u) * 8u)) & 0xFFu);
      const float d = fp16_to_fp32(
          read_u16_le(p2 + soa_sg8_idx(nb, c / group_size, num_kg, lane) * 2));
      dst_nk[r * K + c] = d * static_cast<float>(q);
    }
  }
}

size_t w4_xe_bytes(size_t N, size_t K, size_t group_size, bool has_zero_point) noexcept {
  if (N == 0 || K == 0 || group_size == 0 || (group_size % 32) != 0) return 0;
  const size_t nb_cnt = align_up_sz(N, 8) / 8;
  const size_t k_pad = align_up_sz(K, group_size);
  const size_t p1 = nb_cnt * (k_pad / 32) * 128;
  const size_t p2 = nb_cnt * (k_pad / group_size) * 16;
  return p1 + p2 * (has_zero_point ? 2 : 1);
}

void pack_w4_xe(const uint8_t* q4_nk, const uint16_t* scales_fp16_ng,
                const uint16_t* zp_fp16_ng, uint8_t* dst, size_t N, size_t K,
                size_t group_size) noexcept {
  if (!q4_nk || !scales_fp16_ng || !dst || N == 0 || K == 0 || group_size == 0 ||
      (group_size % 32) != 0) {
    return;
  }
  const size_t nb_cnt = align_up_sz(N, 8) / 8;
  const size_t k_pad = align_up_sz(K, group_size);
  const size_t k_blocks_32 = k_pad / 32;
  const size_t num_kg = k_pad / group_size;
  const size_t p1_bytes = nb_cnt * k_blocks_32 * 128;
  const size_t p2_bytes = nb_cnt * num_kg * 16;
  const bool has_zp = (zp_fp16_ng != nullptr);
  std::memset(dst, 0, p1_bytes + p2_bytes * (has_zp ? 2 : 1));

  uint8_t* p1 = dst;
  uint8_t* p2 = dst + p1_bytes;
  uint8_t* p3 = p2 + p2_bytes;

  for (size_t r = 0; r < N; ++r) {
    const size_t nb = r >> 3;
    const size_t lane = r & 7u;
    for (size_t c = 0; c < K; ++c) {
      write_sg8_nibble(p1, k_blocks_32, r, c, q4_nk[r * K + c] & 0x0Fu);
    }
    for (size_t kg = 0; kg < num_kg; ++kg) {
      const size_t idx = soa_sg8_idx(nb, kg, num_kg, lane) * 2;
      write_u16_le(p2 + idx, scales_fp16_ng[r * num_kg + kg]);
      if (has_zp) {
        write_u16_le(p3 + idx, zp_fp16_ng[r * num_kg + kg]);
      }
    }
  }
}

void dequant_w4_xe(const uint8_t* src, float* dst_nk, size_t N, size_t K,
                   size_t group_size, bool has_zero_point,
                   bool scale_word_zp) noexcept {
  if (!src || !dst_nk || N == 0 || K == 0 || group_size == 0 || (group_size % 32) != 0 ||
      (has_zero_point && scale_word_zp)) {
    return;
  }
  const size_t nb_cnt = align_up_sz(N, 8) / 8;
  const size_t k_pad = align_up_sz(K, group_size);
  const size_t k_blocks_32 = k_pad / 32;
  const size_t num_kg = k_pad / group_size;
  const size_t p1_bytes = nb_cnt * k_blocks_32 * 128;
  const size_t p2_bytes = nb_cnt * num_kg * 16;
  const uint8_t* p1 = src;
  const uint8_t* p2 = src + p1_bytes;
  const uint8_t* p3 = p2 + p2_bytes;

  for (size_t r = 0; r < N; ++r) {
    const size_t nb = r >> 3;
    const size_t lane = r & 7u;
    for (size_t c = 0; c < K; ++c) {
      const uint8_t q = read_sg8_nibble(p1, k_blocks_32, r, c);
      const size_t s_idx = soa_sg8_idx(nb, c / group_size, num_kg, lane) * 2;
      if (scale_word_zp) {
        const uint16_t sw = read_u16_le(p2 + s_idx);
        const float scale = fp16_to_fp32(static_cast<uint16_t>((sw & 0x0FFFu) << 3));
        const int32_t z = static_cast<int32_t>(sw >> 12);
        dst_nk[r * K + c] = scale * static_cast<float>(static_cast<int32_t>(q) - z);
      } else {
        const float scale = fp16_to_fp32(read_u16_le(p2 + s_idx));
        if (has_zero_point) {
          const float zp = fp16_to_fp32(read_u16_le(p3 + s_idx));
          dst_nk[r * K + c] = static_cast<float>(q) * scale - zp;
        } else {
          dst_nk[r * K + c] = scale * static_cast<float>(static_cast<int32_t>(q) - 8);
        }
      }
    }
  }
}

XeRowBlockPlanes w8_xe_row_block_planes(size_t N, size_t K, size_t group_size) noexcept {
  XeRowBlockPlanes p{};
  if (N == 0 || K == 0 || group_size == 0 || (group_size % 32) != 0) return p;
  const size_t nb_cnt = align_up_sz(N, 8) / 8;
  const size_t k_pad = align_up_sz(K, group_size);
  p.p1_per_nb = (k_pad / 32) * 256;
  p.p2_per_nb = (k_pad / group_size) * 16;
  p.p2_offset = nb_cnt * p.p1_per_nb;
  return p;
}

XeRowBlockPlanes w4_xe_row_block_planes(size_t N, size_t K, size_t group_size,
                                        bool has_zero_point) noexcept {
  XeRowBlockPlanes p{};
  if (N == 0 || K == 0 || group_size == 0 || (group_size % 32) != 0) return p;
  const size_t nb_cnt = align_up_sz(N, 8) / 8;
  const size_t k_pad = align_up_sz(K, group_size);
  p.p1_per_nb = (k_pad / 32) * 128;
  p.p2_per_nb = (k_pad / group_size) * 16;
  p.p2_offset = nb_cnt * p.p1_per_nb;
  p.p3_offset = has_zero_point ? (p.p2_offset + nb_cnt * p.p2_per_nb) : 0;
  return p;
}

void gather_w8_xe_rows(const uint8_t* src_p1, const uint8_t* src_p2, size_t src_nb0,
                       const uint32_t* src_rows, size_t count, size_t dst_row0,
                       uint8_t* dst_p1, uint8_t* dst_p2, size_t K, size_t group_size) noexcept {
  if (!src_p1 || !src_p2 || !src_rows || !dst_p1 || !dst_p2 || K == 0 || group_size == 0 ||
      (group_size % 32) != 0) {
    return;
  }
  const size_t kb32 = align_up_sz(K, group_size) / 32;
  const size_t num_kg = align_up_sz(K, group_size) / group_size;
  for (size_t i = 0; i < count; ++i) {
    const size_t sr = src_rows[i];
    if (sr < src_nb0 * 8) continue;  // outside the provided chunk
    const size_t snb = (sr >> 3) - src_nb0;
    const size_t slane = sr & 7u;
    const size_t dr = dst_row0 + i;
    const size_t dnb = dr >> 3;
    const size_t dlane = dr & 7u;
    for (size_t kb = 0; kb < kb32; ++kb) {
      for (size_t u = 0; u < 8; ++u) {
        std::memcpy(dst_p1 + vnni4_word_idx(dnb, kb, kb32, u, dlane) * 4,
                    src_p1 + vnni4_word_idx(snb, kb, kb32, u, slane) * 4, 4);
      }
    }
    for (size_t kg = 0; kg < num_kg; ++kg) {
      std::memcpy(dst_p2 + soa_sg8_idx(dnb, kg, num_kg, dlane) * 2,
                  src_p2 + soa_sg8_idx(snb, kg, num_kg, slane) * 2, 2);
    }
  }
}

void requant_w8_xe_rows_to_w4_xe(const uint8_t* w8_p1, const uint8_t* w8_p2, size_t w8_group,
                                 uint8_t* w4_p1, uint8_t* w4_p2, uint8_t* w4_p3, size_t w4_group,
                                 size_t nb_count, size_t K) noexcept {
  if (!w8_p1 || !w8_p2 || !w4_p1 || !w4_p2 || nb_count == 0 || K == 0 || w8_group == 0 ||
      (w8_group % 32) != 0 || w4_group == 0 || (w4_group % 32) != 0) {
    return;
  }
  const bool asym = (w4_p3 != nullptr);
  const size_t kb8 = align_up_sz(K, w8_group) / 32;
  const size_t kg8 = align_up_sz(K, w8_group) / w8_group;
  const size_t kb4 = align_up_sz(K, w4_group) / 32;
  const size_t kg4 = align_up_sz(K, w4_group) / w4_group;

  // Chunk-local planes: row-block indices below are relative to the chunk start.
  std::memset(w4_p1, 0, nb_count * kb4 * 128);
  std::vector<float> row(K);
  for (size_t nb = 0; nb < nb_count; ++nb) {
    for (size_t lane = 0; lane < 8; ++lane) {
      // Dequantize one W8 row (exact int8 * fp16 scale).
      for (size_t c = 0; c < K; ++c) {
        const size_t kb = c >> 5;
        const size_t u = (c & 31u) >> 2;
        const uint32_t w = read_u32_le(w8_p1 + vnni4_word_idx(nb, kb, kb8, u, lane) * 4);
        const int8_t q = static_cast<int8_t>((w >> ((c & 3u) * 8u)) & 0xFFu);
        const float d = fp16_to_fp32(read_u16_le(w8_p2 + soa_sg8_idx(nb, c / w8_group, kg8, lane) * 2));
        row[c] = d * static_cast<float>(q);
      }
      const size_t r = nb * 8 + lane;  // chunk-local row
      for (size_t g = 0; g < kg4; ++g) {
        const size_t c0 = g * w4_group;
        const size_t c1 = std::min(K, c0 + w4_group);
        uint16_t d16 = 0;
        uint16_t zp16 = 0;
        float d = 0.0f;
        float zp = 0.0f;
        if (asym) {
          float mn = 0.0f, mx = 0.0f;
          if (c0 < c1) {
            mn = mx = row[c0];
            for (size_t c = c0; c < c1; ++c) {
              mn = std::min(mn, row[c]);
              mx = std::max(mx, row[c]);
            }
          }
          d16 = fp32_to_fp16((mx - mn) / 15.0f);
          zp16 = fp32_to_fp16(-mn);
          d = fp16_to_fp32(d16);
          zp = fp16_to_fp32(zp16);
        } else {
          float smax = 0.0f;  // signed value with the largest magnitude
          for (size_t c = c0; c < c1; ++c) {
            if (std::fabs(row[c]) > std::fabs(smax)) smax = row[c];
          }
          d16 = fp32_to_fp16(smax / -8.0f);
          d = fp16_to_fp32(d16);
        }
        const float id = (d != 0.0f) ? 1.0f / d : 0.0f;
        for (size_t c = c0; c < c0 + w4_group && c < kb4 * 32; ++c) {
          int qi = asym ? 0 : 8;
          if (c < K) {
            qi = asym ? static_cast<int>(std::lround((row[c] + zp) * id))
                      : static_cast<int>(std::lround(row[c] * id)) + 8;
            qi = std::clamp(qi, 0, 15);
          }
          write_sg8_nibble(w4_p1, kb4, r, c, static_cast<uint8_t>(qi));
        }
        const size_t s_idx = soa_sg8_idx(nb, g, kg4, lane) * 2;
        write_u16_le(w4_p2 + s_idx, d16);
        if (asym) write_u16_le(w4_p3 + s_idx, zp16);
      }
    }
  }
}

size_t iq4_xs_xe_bytes(size_t N, size_t K) noexcept {
  if (N == 0 || K == 0) return 0;
  const size_t nb_cnt = align_up_sz(N, 8) / 8;
  const size_t k_pad = align_up_sz(K, 256);
  const size_t p1 = nb_cnt * (k_pad / 32) * 128;
  const size_t p2 = nb_cnt * (k_pad / 32) * 8;
  const size_t p3 = nb_cnt * (k_pad / 256) * 16;
  return p1 + p2 + p3;
}

void pack_iq4_xs_xe_from_gguf(const uint8_t* gguf_nk, uint8_t* dst, size_t N,
                              size_t K) noexcept {
  if (!gguf_nk || !dst || N == 0 || K == 0) return;
  const size_t nb_cnt = align_up_sz(N, 8) / 8;
  const size_t k_pad = align_up_sz(K, 256);
  const size_t k_blocks_32 = k_pad / 32;
  const size_t k_blocks_256 = k_pad / 256;
  const size_t p1_bytes = nb_cnt * k_blocks_32 * 128;
  const size_t p2_bytes = nb_cnt * k_blocks_32 * 8;
  const size_t p3_bytes = nb_cnt * k_blocks_256 * 16;
  std::memset(dst, 0, p1_bytes + p2_bytes + p3_bytes);

  uint8_t* p1 = dst;
  int8_t* p2 = reinterpret_cast<int8_t*>(dst + p1_bytes);
  uint8_t* p3 = dst + p1_bytes + p2_bytes;

  for (size_t r = 0; r < N; ++r) {
    const size_t nb = r >> 3;
    const size_t lane = r & 7u;
    const uint8_t* row_ptr = gguf_nk + r * k_blocks_256 * 136;
    for (size_t sb = 0; sb < k_blocks_256; ++sb) {
      const uint8_t* blk = row_ptr + sb * 136;
      write_u16_le(p3 + soa_sg8_idx(nb, sb, k_blocks_256, lane) * 2, read_u16_le(blk));
      const uint16_t sh = read_u16_le(blk + 2);
      const uint8_t* sl = blk + 4;
      const uint8_t* qs = blk + 8;
      for (size_t ib = 0; ib < 8; ++ib) {
        const int ls = ((sl[ib / 2] >> (4 * (ib & 1u))) & 0x0Fu) |
                       (((sh >> (2 * ib)) & 0x03u) << 4);
        const size_t kb = sb * 8 + ib;
        p2[soa_sg8_idx(nb, kb, k_blocks_32, lane)] = static_cast<int8_t>(ls - 32);
        for (size_t j = 0; j < 16; ++j) {
          const uint8_t q = qs[ib * 16 + j];
          const size_t k0 = kb * 32 + j;
          const size_t k1 = k0 + 16;
          if (k0 < K) write_sg8_nibble(p1, k_blocks_32, r, k0, q & 0x0Fu);
          if (k1 < K) write_sg8_nibble(p1, k_blocks_32, r, k1, q >> 4);
        }
      }
    }
  }
}

void dequant_iq4_xs_xe(const uint8_t* src, float* dst_nk, size_t N, size_t K) noexcept {
  if (!src || !dst_nk || N == 0 || K == 0) return;
  const size_t nb_cnt = align_up_sz(N, 8) / 8;
  const size_t k_pad = align_up_sz(K, 256);
  const size_t k_blocks_32 = k_pad / 32;
  const size_t k_blocks_256 = k_pad / 256;
  const size_t p1_bytes = nb_cnt * k_blocks_32 * 128;
  const size_t p2_bytes = nb_cnt * k_blocks_32 * 8;
  const uint8_t* p1 = src;
  const int8_t* p2 = reinterpret_cast<const int8_t*>(src + p1_bytes);
  const uint8_t* p3 = src + p1_bytes + p2_bytes;

  for (size_t r = 0; r < N; ++r) {
    const size_t nb = r >> 3;
    const size_t lane = r & 7u;
    for (size_t c = 0; c < K; ++c) {
      const uint8_t idx = read_sg8_nibble(p1, k_blocks_32, r, c);
      const int8_t ls_off = p2[soa_sg8_idx(nb, c / 32, k_blocks_32, lane)];
      const float d = fp16_to_fp32(
          read_u16_le(p3 + soa_sg8_idx(nb, c / 256, k_blocks_256, lane) * 2));
      dst_nk[r * K + c] =
          d * static_cast<float>(ls_off) * static_cast<float>(kValuesIQ4NL[idx]);
    }
  }
}

size_t q4_k_xe_bytes(size_t N, size_t K) noexcept {
  if (N == 0 || K == 0) return 0;
  const size_t nb_cnt = align_up_sz(N, 8) / 8;
  const size_t k_pad = align_up_sz(K, 256);
  const size_t p1 = nb_cnt * (k_pad / 32) * 128;
  const size_t p2 = nb_cnt * (k_pad / 32) * 16;
  const size_t p3 = nb_cnt * (k_pad / 256) * 32;
  return p1 + p2 + p3;
}

void pack_q4_k_xe_from_gguf(const uint8_t* gguf_nk, uint8_t* dst, size_t N,
                            size_t K) noexcept {
  if (!gguf_nk || !dst || N == 0 || K == 0) return;
  const size_t nb_cnt = align_up_sz(N, 8) / 8;
  const size_t k_pad = align_up_sz(K, 256);
  const size_t k_blocks_32 = k_pad / 32;
  const size_t k_blocks_256 = k_pad / 256;
  const size_t p1_bytes = nb_cnt * k_blocks_32 * 128;
  const size_t p2_bytes = nb_cnt * k_blocks_32 * 16;
  const size_t p3_bytes = nb_cnt * k_blocks_256 * 32;
  std::memset(dst, 0, p1_bytes + p2_bytes + p3_bytes);

  uint8_t* p1 = dst;
  uint8_t* p2 = dst + p1_bytes;
  uint8_t* p3 = dst + p1_bytes + p2_bytes;

  for (size_t r = 0; r < N; ++r) {
    const size_t nb = r >> 3;
    const size_t lane = r & 7u;
    const uint8_t* row_ptr = gguf_nk + r * k_blocks_256 * 144;
    for (size_t sb = 0; sb < k_blocks_256; ++sb) {
      const uint8_t* blk = row_ptr + sb * 144;
      const uint16_t d = read_u16_le(blk);
      const uint16_t dmin = read_u16_le(blk + 2);
      write_u32_le(p3 + soa_sg8_idx(nb, sb, k_blocks_256, lane) * 4,
                   static_cast<uint32_t>(d) | (static_cast<uint32_t>(dmin) << 16));
      const uint8_t* scales = blk + 4;
      for (size_t ib = 0; ib < 8; ++ib) {
        uint8_t sc = 0, m = 0;
        get_scale_min_k4(static_cast<int>(ib), scales, sc, m);
        const uint16_t scm = static_cast<uint16_t>(sc) | (static_cast<uint16_t>(m) << 8);
        write_u16_le(p2 + soa_sg8_idx(nb, sb * 8 + ib, k_blocks_32, lane) * 2, scm);
      }
      const uint8_t* qs = blk + 16;
      for (size_t c = 0; c < 4; ++c) {
        for (size_t l = 0; l < 32; ++l) {
          const uint8_t q = qs[c * 32 + l];
          const size_t k0 = sb * 256 + c * 64 + l;
          const size_t k1 = k0 + 32;
          if (k0 < K) write_sg8_nibble(p1, k_blocks_32, r, k0, q & 0x0Fu);
          if (k1 < K) write_sg8_nibble(p1, k_blocks_32, r, k1, q >> 4);
        }
      }
    }
  }
}

void dequant_q4_k_xe(const uint8_t* src, float* dst_nk, size_t N, size_t K) noexcept {
  if (!src || !dst_nk || N == 0 || K == 0) return;
  const size_t nb_cnt = align_up_sz(N, 8) / 8;
  const size_t k_pad = align_up_sz(K, 256);
  const size_t k_blocks_32 = k_pad / 32;
  const size_t k_blocks_256 = k_pad / 256;
  const size_t p1_bytes = nb_cnt * k_blocks_32 * 128;
  const size_t p2_bytes = nb_cnt * k_blocks_32 * 16;
  const uint8_t* p1 = src;
  const uint8_t* p2 = src + p1_bytes;
  const uint8_t* p3 = src + p1_bytes + p2_bytes;

  for (size_t r = 0; r < N; ++r) {
    const size_t nb = r >> 3;
    const size_t lane = r & 7u;
    for (size_t c = 0; c < K; ++c) {
      const uint8_t q = read_sg8_nibble(p1, k_blocks_32, r, c);
      const uint16_t scm = read_u16_le(p2 + soa_sg8_idx(nb, c / 32, k_blocks_32, lane) * 2);
      const uint8_t sc = static_cast<uint8_t>(scm & 0xFFu);
      const uint8_t m = static_cast<uint8_t>(scm >> 8);
      const uint32_t dd = read_u32_le(p3 + soa_sg8_idx(nb, c / 256, k_blocks_256, lane) * 4);
      const float d = fp16_to_fp32(static_cast<uint16_t>(dd & 0xFFFFu));
      const float dmin = fp16_to_fp32(static_cast<uint16_t>(dd >> 16));
      dst_nk[r * K + c] =
          d * static_cast<float>(sc) * static_cast<float>(q) - dmin * static_cast<float>(m);
    }
  }
}

size_t q5_k_xe_bytes(size_t N, size_t K) noexcept {
  if (N == 0 || K == 0) return 0;
  const size_t nb_cnt = align_up_sz(N, 8) / 8;
  const size_t k_pad = align_up_sz(K, 256);
  const size_t p1 = nb_cnt * (k_pad / 32) * 128;
  const size_t p2 = nb_cnt * (k_pad / 32) * 32;
  const size_t p3 = nb_cnt * (k_pad / 32) * 16;
  const size_t p4 = nb_cnt * (k_pad / 256) * 32;
  return p1 + p2 + p3 + p4;
}

void pack_q5_k_xe_from_gguf(const uint8_t* gguf_nk, uint8_t* dst, size_t N,
                            size_t K) noexcept {
  if (!gguf_nk || !dst || N == 0 || K == 0) return;
  const size_t nb_cnt = align_up_sz(N, 8) / 8;
  const size_t k_pad = align_up_sz(K, 256);
  const size_t k_blocks_32 = k_pad / 32;
  const size_t k_blocks_256 = k_pad / 256;
  const size_t p1_bytes = nb_cnt * k_blocks_32 * 128;
  const size_t p2_bytes = nb_cnt * k_blocks_32 * 32;
  const size_t p3_bytes = nb_cnt * k_blocks_32 * 16;
  const size_t p4_bytes = nb_cnt * k_blocks_256 * 32;
  std::memset(dst, 0, p1_bytes + p2_bytes + p3_bytes + p4_bytes);

  uint8_t* p1 = dst;
  uint8_t* p2 = dst + p1_bytes;
  uint8_t* p3 = p2 + p2_bytes;
  uint8_t* p4 = p3 + p3_bytes;

  for (size_t r = 0; r < N; ++r) {
    const size_t nb = r >> 3;
    const size_t lane = r & 7u;
    const uint8_t* row_ptr = gguf_nk + r * k_blocks_256 * 176;
    for (size_t sb = 0; sb < k_blocks_256; ++sb) {
      const uint8_t* blk = row_ptr + sb * 176;
      const uint16_t d = read_u16_le(blk);
      const uint16_t dmin = read_u16_le(blk + 2);
      write_u32_le(p4 + soa_sg8_idx(nb, sb, k_blocks_256, lane) * 4,
                   static_cast<uint32_t>(d) | (static_cast<uint32_t>(dmin) << 16));
      const uint8_t* scales = blk + 4;
      for (size_t ib = 0; ib < 8; ++ib) {
        uint8_t sc = 0, m = 0;
        get_scale_min_k4(static_cast<int>(ib), scales, sc, m);
        const uint16_t scm = static_cast<uint16_t>(sc) | (static_cast<uint16_t>(m) << 8);
        write_u16_le(p3 + soa_sg8_idx(nb, sb * 8 + ib, k_blocks_32, lane) * 2, scm);
      }
      const uint8_t* qh = blk + 16;
      const uint8_t* qs = blk + 48;
      for (size_t c = 0; c < 4; ++c) {
        const uint8_t u1 = static_cast<uint8_t>(1u << (2 * c));
        const uint8_t u2 = static_cast<uint8_t>(2u << (2 * c));
        uint32_t hi_word1 = 0;
        uint32_t hi_word2 = 0;
        for (size_t l = 0; l < 32; ++l) {
          const uint8_t q = qs[c * 32 + l];
          const size_t k0 = sb * 256 + c * 64 + l;
          const size_t k1 = k0 + 32;
          if (k0 < K) {
            write_sg8_nibble(p1, k_blocks_32, r, k0, q & 0x0Fu);
            if (qh[l] & u1) hi_word1 |= (1u << l);
          }
          if (k1 < K) {
            write_sg8_nibble(p1, k_blocks_32, r, k1, q >> 4);
            if (qh[l] & u2) hi_word2 |= (1u << l);
          }
        }
        write_u32_le(p2 + soa_sg8_idx(nb, sb * 8 + c * 2, k_blocks_32, lane) * 4, hi_word1);
        write_u32_le(p2 + soa_sg8_idx(nb, sb * 8 + c * 2 + 1, k_blocks_32, lane) * 4,
                     hi_word2);
      }
    }
  }
}

void dequant_q5_k_xe(const uint8_t* src, float* dst_nk, size_t N, size_t K) noexcept {
  if (!src || !dst_nk || N == 0 || K == 0) return;
  const size_t nb_cnt = align_up_sz(N, 8) / 8;
  const size_t k_pad = align_up_sz(K, 256);
  const size_t k_blocks_32 = k_pad / 32;
  const size_t k_blocks_256 = k_pad / 256;
  const size_t p1_bytes = nb_cnt * k_blocks_32 * 128;
  const size_t p2_bytes = nb_cnt * k_blocks_32 * 32;
  const size_t p3_bytes = nb_cnt * k_blocks_32 * 16;
  const uint8_t* p1 = src;
  const uint8_t* p2 = src + p1_bytes;
  const uint8_t* p3 = p2 + p2_bytes;
  const uint8_t* p4 = p3 + p3_bytes;

  for (size_t r = 0; r < N; ++r) {
    const size_t nb = r >> 3;
    const size_t lane = r & 7u;
    for (size_t c = 0; c < K; ++c) {
      const uint8_t lo = read_sg8_nibble(p1, k_blocks_32, r, c);
      const uint32_t hi_w = read_u32_le(p2 + soa_sg8_idx(nb, c / 32, k_blocks_32, lane) * 4);
      const uint8_t hi = static_cast<uint8_t>(((hi_w >> (c & 31u)) & 1u) << 4);
      const uint16_t scm = read_u16_le(p3 + soa_sg8_idx(nb, c / 32, k_blocks_32, lane) * 2);
      const uint8_t sc = static_cast<uint8_t>(scm & 0xFFu);
      const uint8_t m = static_cast<uint8_t>(scm >> 8);
      const uint32_t dd = read_u32_le(p4 + soa_sg8_idx(nb, c / 256, k_blocks_256, lane) * 4);
      const float d = fp16_to_fp32(static_cast<uint16_t>(dd & 0xFFFFu));
      const float dmin = fp16_to_fp32(static_cast<uint16_t>(dd >> 16));
      dst_nk[r * K + c] = d * static_cast<float>(sc) * static_cast<float>(lo | hi) -
                          dmin * static_cast<float>(m);
    }
  }
}

size_t q6_k_xe_bytes(size_t N, size_t K) noexcept {
  if (N == 0 || K == 0) return 0;
  const size_t nb_cnt = align_up_sz(N, 8) / 8;
  const size_t k_pad = align_up_sz(K, 256);
  const size_t p1 = nb_cnt * (k_pad / 32) * 128;
  const size_t p2 = nb_cnt * (k_pad / 32) * 64;
  const size_t p3 = nb_cnt * (k_pad / 16) * 8;
  const size_t p4 = nb_cnt * (k_pad / 256) * 16;
  return p1 + p2 + p3 + p4;
}

void pack_q6_k_xe_from_gguf(const uint8_t* gguf_nk, uint8_t* dst, size_t N,
                            size_t K) noexcept {
  if (!gguf_nk || !dst || N == 0 || K == 0) return;
  const size_t nb_cnt = align_up_sz(N, 8) / 8;
  const size_t k_pad = align_up_sz(K, 256);
  const size_t k_blocks_32 = k_pad / 32;
  const size_t k_blocks_16 = k_pad / 16;
  const size_t k_blocks_256 = k_pad / 256;
  const size_t p1_bytes = nb_cnt * k_blocks_32 * 128;
  const size_t p2_bytes = nb_cnt * k_blocks_32 * 64;
  const size_t p3_bytes = nb_cnt * k_blocks_16 * 8;
  const size_t p4_bytes = nb_cnt * k_blocks_256 * 16;
  std::memset(dst, 0, p1_bytes + p2_bytes + p3_bytes + p4_bytes);

  uint8_t* p1 = dst;
  uint8_t* p2 = dst + p1_bytes;
  int8_t* p3 = reinterpret_cast<int8_t*>(p2 + p2_bytes);
  uint8_t* p4 = reinterpret_cast<uint8_t*>(p3) + p3_bytes;

  for (size_t r = 0; r < N; ++r) {
    const size_t nb = r >> 3;
    const size_t lane = r & 7u;
    const uint8_t* row_ptr = gguf_nk + r * k_blocks_256 * 210;
    for (size_t sb = 0; sb < k_blocks_256; ++sb) {
      const uint8_t* blk = row_ptr + sb * 210;
      const uint8_t* ql = blk;
      const uint8_t* qh = blk + 128;
      const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
      write_u16_le(p4 + soa_sg8_idx(nb, sb, k_blocks_256, lane) * 2, read_u16_le(blk + 208));
      for (size_t is16 = 0; is16 < 16; ++is16) {
        p3[soa_sg8_idx(nb, sb * 16 + is16, k_blocks_16, lane)] = sc[is16];
      }
      for (size_t half = 0; half < 2; ++half) {
        const uint8_t* qlp = ql + half * 64;
        const uint8_t* qhp = qh + half * 32;
        const size_t base_k = sb * 256 + half * 128;
        for (size_t l = 0; l < 32; ++l) {
          if (base_k + l + 0 < K) {
            write_sg8_nibble(p1, k_blocks_32, r, base_k + l + 0, qlp[l + 0] & 0x0Fu);
            write_sg8_crumb(p2, k_blocks_32, r, base_k + l + 0, (qhp[l] >> 0) & 3u);
          }
          if (base_k + l + 32 < K) {
            write_sg8_nibble(p1, k_blocks_32, r, base_k + l + 32, qlp[l + 32] & 0x0Fu);
            write_sg8_crumb(p2, k_blocks_32, r, base_k + l + 32, (qhp[l] >> 2) & 3u);
          }
          if (base_k + l + 64 < K) {
            write_sg8_nibble(p1, k_blocks_32, r, base_k + l + 64, qlp[l + 0] >> 4);
            write_sg8_crumb(p2, k_blocks_32, r, base_k + l + 64, (qhp[l] >> 4) & 3u);
          }
          if (base_k + l + 96 < K) {
            write_sg8_nibble(p1, k_blocks_32, r, base_k + l + 96, qlp[l + 32] >> 4);
            write_sg8_crumb(p2, k_blocks_32, r, base_k + l + 96, (qhp[l] >> 6) & 3u);
          }
        }
      }
    }
  }
}

void dequant_q6_k_xe(const uint8_t* src, float* dst_nk, size_t N, size_t K) noexcept {
  if (!src || !dst_nk || N == 0 || K == 0) return;
  const size_t nb_cnt = align_up_sz(N, 8) / 8;
  const size_t k_pad = align_up_sz(K, 256);
  const size_t k_blocks_32 = k_pad / 32;
  const size_t k_blocks_16 = k_pad / 16;
  const size_t k_blocks_256 = k_pad / 256;
  const size_t p1_bytes = nb_cnt * k_blocks_32 * 128;
  const size_t p2_bytes = nb_cnt * k_blocks_32 * 64;
  const size_t p3_bytes = nb_cnt * k_blocks_16 * 8;
  const uint8_t* p1 = src;
  const uint8_t* p2 = src + p1_bytes;
  const int8_t* p3 = reinterpret_cast<const int8_t*>(p2 + p2_bytes);
  const uint8_t* p4 = reinterpret_cast<const uint8_t*>(p3) + p3_bytes;

  for (size_t r = 0; r < N; ++r) {
    const size_t nb = r >> 3;
    const size_t lane = r & 7u;
    for (size_t c = 0; c < K; ++c) {
      const uint8_t lo = read_sg8_nibble(p1, k_blocks_32, r, c);
      const uint8_t hi = read_sg8_crumb(p2, k_blocks_32, r, c);
      const int q = static_cast<int>(lo | (hi << 4)) - 32;
      const int8_t sc = p3[soa_sg8_idx(nb, c / 16, k_blocks_16, lane)];
      const float d = fp16_to_fp32(
          read_u16_le(p4 + soa_sg8_idx(nb, c / 256, k_blocks_256, lane) * 2));
      dst_nk[r * K + c] = d * static_cast<float>(sc) * static_cast<float>(q);
    }
  }
}

namespace {

size_t w6_xe_bytes(size_t N, size_t K, size_t group_size) noexcept {
  const size_t gs = (group_size == 0) ? 64 : group_size;
  if (N == 0 || K == 0 || (gs != 32 && gs != 64)) return 0;
  const size_t nb_cnt = align_up_sz(N, 8) / 8;
  const size_t k_pad = align_up_sz(K, gs);
  const size_t p1 = nb_cnt * (k_pad / 32) * 192;
  const size_t p2 = nb_cnt * (k_pad / gs) * 16;
  return p1 + p2;
}

void dequant_w6_xe(const uint8_t* src, float* dst_nk, size_t N, size_t K,
                   size_t group_size, bool has_zero_point) noexcept {
  const size_t gs = (group_size == 0) ? 64 : group_size;
  if (!src || !dst_nk || N == 0 || K == 0 || (gs != 32 && gs != 64)) return;
  const size_t nb_cnt = align_up_sz(N, 8) / 8;
  const size_t k_pad = align_up_sz(K, gs);
  const size_t k_blocks_32 = k_pad / 32;
  const size_t num_kg = k_pad / gs;
  const size_t p1_bytes = nb_cnt * k_blocks_32 * 192;
  const uint8_t* p1 = src;
  const uint8_t* p2 = src + p1_bytes;

  for (size_t r = 0; r < N; ++r) {
    const size_t nb = r >> 3;
    const size_t lane = r & 7u;
    for (size_t kb = 0; kb < k_blocks_32; ++kb) {
      const size_t kg = (kb * 32) / gs;
      const uint16_t sw = read_u16_le(p2 + soa_sg8_idx(nb, kg, num_kg, lane) * 2);
      const float sc =
          fp16_to_fp32(has_zero_point ? static_cast<uint16_t>((sw & 0x03FFu) << 5) : sw);
      const int32_t zs = has_zero_point ? (static_cast<int32_t>(sw >> 10) - 32) : 0;

      const size_t base = (nb * k_blocks_32 + kb) * 48 + lane;
      const uint32_t d0 = read_u32_le(p1 + (base + 0) * 4);
      const uint32_t d1 = read_u32_le(p1 + (base + 8) * 4);
      const uint32_t d2 = read_u32_le(p1 + (base + 16) * 4);
      const uint32_t d3 = read_u32_le(p1 + (base + 24) * 4);
      const uint32_t d4 = read_u32_le(p1 + (base + 32) * 4);
      const uint32_t d5 = read_u32_le(p1 + (base + 40) * 4);

      const uint32_t b[8] = {
          d0 & 0xFCFCFCFCu,
          d1 & 0xFCFCFCFCu,
          d2 & 0xFCFCFCFCu,
          ((d2 << 6) & 0xC0C0C0C0u) | ((d0 << 2) & 0x0C0C0C0Cu) | ((d1 << 4) & 0x30303030u),
          d3 & 0xFCFCFCFCu,
          d4 & 0xFCFCFCFCu,
          d5 & 0xFCFCFCFCu,
          ((d5 << 6) & 0xC0C0C0C0u) | ((d3 << 2) & 0x0C0C0C0Cu) | ((d4 << 4) & 0x30303030u),
      };
      for (size_t u = 0; u < 8; ++u) {
        for (size_t v = 0; v < 4; ++v) {
          const size_t c = kb * 32 + u * 4 + v;
          if (c < K) {
            const int8_t q4 = static_cast<int8_t>((b[u] >> (v * 8)) & 0xFFu);
            const int32_t q_s = static_cast<int32_t>(q4) / 4;
            dst_nk[r * K + c] = sc * static_cast<float>(q_s - zs);
          }
        }
      }
    }
  }
}

size_t w5_xe_bytes(size_t N, size_t K, size_t group_size) noexcept {
  const size_t gs = (group_size == 0) ? 64 : group_size;
  if (N == 0 || K == 0 || (gs != 32 && gs != 64)) return 0;
  const size_t nb_cnt = align_up_sz(N, 8) / 8;
  const size_t k_pad = align_up_sz(K, 64);
  const size_t p1 = nb_cnt * (k_pad / 64) * 320;
  const size_t p2 = nb_cnt * (k_pad / gs) * 16;
  return p1 + p2;
}

void dequant_w5_xe(const uint8_t* src, float* dst_nk, size_t N, size_t K,
                   size_t group_size, bool has_zero_point) noexcept {
  const size_t gs = (group_size == 0) ? 64 : group_size;
  if (!src || !dst_nk || N == 0 || K == 0 || (gs != 32 && gs != 64)) return;
  const size_t nb_cnt = align_up_sz(N, 8) / 8;
  const size_t k_pad = align_up_sz(K, 64);
  const size_t k_blocks_64 = k_pad / 64;
  const size_t num_kg = k_pad / gs;
  const size_t p1_bytes = nb_cnt * k_blocks_64 * 320;
  const uint8_t* p1 = src;
  const uint8_t* p2 = src + p1_bytes;

  for (size_t r = 0; r < N; ++r) {
    const size_t nb = r >> 3;
    const size_t lane = r & 7u;
    for (size_t k64 = 0; k64 < k_blocks_64; ++k64) {
      const size_t base = (nb * k_blocks_64 + k64) * 80 + lane;
      for (size_t sub = 0; sub < 2; ++sub) {
        const size_t kb = k64 * 2 + sub;
        const size_t kg = (kb * 32) / gs;
        const uint16_t sw = read_u16_le(p2 + soa_sg8_idx(nb, kg, num_kg, lane) * 2);
        const float sc =
            fp16_to_fp32(has_zero_point ? static_cast<uint16_t>((sw & 0x07FFu) << 4) : sw);
        const int32_t zs = has_zero_point ? (static_cast<int32_t>(sw >> 11) - 16) : 0;

        const size_t sb = base + sub * 40;
        const uint32_t p0 = read_u32_le(p1 + (sb + 0) * 4);
        const uint32_t pw1 = read_u32_le(p1 + (sb + 8) * 4);
        const uint32_t pw2 = read_u32_le(p1 + (sb + 16) * 4);
        const uint32_t pw3 = read_u32_le(p1 + (sb + 24) * 4);
        const uint32_t qv = read_u32_le(p1 + (sb + 32) * 4);

        const uint32_t b[8] = {
            p0 & 0xF8F8F8F8u,
            pw1 & 0xF8F8F8F8u,
            pw2 & 0xF8F8F8F8u,
            pw3 & 0xF8F8F8F8u,
            ((p0 << 5) & 0xE0E0E0E0u) | ((qv << 3) & 0x18181818u),
            ((pw1 << 5) & 0xE0E0E0E0u) | ((qv << 1) & 0x18181818u),
            ((pw2 << 5) & 0xE0E0E0E0u) | ((qv >> 1) & 0x18181818u),
            ((pw3 << 5) & 0xE0E0E0E0u) | ((qv >> 3) & 0x18181818u),
        };
        for (size_t u = 0; u < 8; ++u) {
          for (size_t v = 0; v < 4; ++v) {
            const size_t c = kb * 32 + u * 4 + v;
            if (c < K) {
              const int8_t q8 = static_cast<int8_t>((b[u] >> (v * 8)) & 0xFFu);
              const int32_t q_s = static_cast<int32_t>(q8) / 8;
              dst_nk[r * K + c] = sc * static_cast<float>(q_s - zs);
            }
          }
        }
      }
    }
  }
}

}  // namespace

bool dequant_matrix(ArcjetDType dtype, const uint8_t* src, float* dst_nk,
                    size_t N, size_t K, size_t group_size,
                    bool has_zero_point, bool scale_word_zp) noexcept {
  if (!src || !dst_nk || N == 0 || K == 0) return false;
  switch (dtype) {
    case ArcjetDType::FP32:
      std::memcpy(dst_nk, src, N * K * sizeof(float));
      return true;
    case ArcjetDType::FP16_XE:
      if (fp16_xe_bytes(N, K) == 0) return false;
      dequant_fp16_xe(src, dst_nk, N, K);
      return true;
    case ArcjetDType::W8_XE:
      if (w8_xe_bytes(N, K, group_size) == 0) return false;
      dequant_w8_xe(src, dst_nk, N, K, group_size);
      return true;
    case ArcjetDType::Q8_0_XE:
      if (w8_xe_bytes(N, K, 32) == 0) return false;
      dequant_w8_xe(src, dst_nk, N, K, 32);
      return true;
    case ArcjetDType::W4_XE:
      if (has_zero_point && scale_word_zp) return false;
      if (w4_xe_bytes(N, K, group_size, has_zero_point) == 0) return false;
      dequant_w4_xe(src, dst_nk, N, K, group_size, has_zero_point, scale_word_zp);
      return true;
    case ArcjetDType::IQ4_XS_XE:
      if (iq4_xs_xe_bytes(N, K) == 0) return false;
      dequant_iq4_xs_xe(src, dst_nk, N, K);
      return true;
    case ArcjetDType::Q4_K_XE:
      if (q4_k_xe_bytes(N, K) == 0) return false;
      dequant_q4_k_xe(src, dst_nk, N, K);
      return true;
    case ArcjetDType::Q5_K_XE:
      if (q5_k_xe_bytes(N, K) == 0) return false;
      dequant_q5_k_xe(src, dst_nk, N, K);
      return true;
    case ArcjetDType::Q6_K_XE:
      if (q6_k_xe_bytes(N, K) == 0) return false;
      dequant_q6_k_xe(src, dst_nk, N, K);
      return true;
    case ArcjetDType::W6_XE:
      if (w6_xe_bytes(N, K, group_size) == 0) return false;
      dequant_w6_xe(src, dst_nk, N, K, group_size, has_zero_point);
      return true;
    case ArcjetDType::W5_XE:
      if (w5_xe_bytes(N, K, group_size) == 0) return false;
      dequant_w5_xe(src, dst_nk, N, K, group_size, has_zero_point);
      return true;
    default:
      return false;
  }
}

inline constexpr size_t align_up_sz(size_t v, size_t a) noexcept {
  return ((v + a - 1) / a) * a;
}

inline size_t soa_sg8_idx(size_t nb, size_t kg, size_t num_kg,
                          size_t lane) noexcept {
  return (nb * num_kg + kg) * 8 + lane;
}

inline size_t vnni4_word_idx(size_t nb, size_t kb, size_t k_blocks_32,
                             size_t u, size_t lane) noexcept {
  return (nb * k_blocks_32 + kb) * 64 + u * 8 + lane;
}

inline size_t vnni2_word_idx(size_t nb, size_t kb, size_t k_blocks_16,
                             size_t u, size_t lane) noexcept {
  return (nb * k_blocks_16 + kb) * 64 + u * 8 + lane;
}

inline void write_sg8_nibble(uint8_t* plane1, size_t k_blocks_32, size_t n,
                             size_t k, uint8_t val) noexcept {
  const size_t nb = n >> 3;
  const size_t lane = n & 7u;
  const size_t kb = k >> 5;
  const size_t rem = k & 31u;
  const size_t u = rem >> 3;
  const size_t nib = rem & 7u;
  const size_t byte_off = ((nb * k_blocks_32 + kb) * 32 + u * 8 + lane) * 4;
  uint32_t w = read_u32_le(plane1 + byte_off);
  w |= (static_cast<uint32_t>(val & 0x0Fu) << (nib * 4u));
  write_u32_le(plane1 + byte_off, w);
}

inline uint8_t read_sg8_nibble(const uint8_t* plane1, size_t k_blocks_32,
                               size_t n, size_t k) noexcept {
  const size_t nb = n >> 3;
  const size_t lane = n & 7u;
  const size_t kb = k >> 5;
  const size_t rem = k & 31u;
  const size_t u = rem >> 3;
  const size_t nib = rem & 7u;
  const size_t byte_off = ((nb * k_blocks_32 + kb) * 32 + u * 8 + lane) * 4;
  const uint32_t w = read_u32_le(plane1 + byte_off);
  return static_cast<uint8_t>((w >> (nib * 4u)) & 0x0Fu);
}

inline void write_sg8_crumb(uint8_t* plane2, size_t k_blocks_32, size_t n,
                            size_t k, uint8_t crumb) noexcept {
  const size_t nb = n >> 3;
  const size_t lane = n & 7u;
  const size_t kb = k >> 5;
  const size_t rem = k & 31u;
  const size_t u = rem >> 4;
  const size_t pos = rem & 15u;
  const size_t byte_off = ((nb * k_blocks_32 + kb) * 16 + u * 8 + lane) * 4;
  uint32_t w = read_u32_le(plane2 + byte_off);
  w |= (static_cast<uint32_t>(crumb & 3u) << (pos * 2u));
  write_u32_le(plane2 + byte_off, w);
}

inline uint8_t read_sg8_crumb(const uint8_t* plane2, size_t k_blocks_32,
                              size_t n, size_t k) noexcept {
  const size_t nb = n >> 3;
  const size_t lane = n & 7u;
  const size_t kb = k >> 5;
  const size_t rem = k & 31u;
  const size_t u = rem >> 4;
  const size_t pos = rem & 15u;
  const size_t byte_off = ((nb * k_blocks_32 + kb) * 16 + u * 8 + lane) * 4;
  const uint32_t w = read_u32_le(plane2 + byte_off);
  return static_cast<uint8_t>((w >> (pos * 2u)) & 3u);
}

}  // namespace arcjet::cpu
