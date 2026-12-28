#include "engram_dequant.h"

#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace arcjet::runtime {

namespace {

inline constexpr int8_t kIq4NlTable[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113,
};

inline uint16_t rd_u16(const uint8_t* p) noexcept {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t rd_u32(const uint8_t* p) noexcept {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

inline float half_to_f32_scalar(uint16_t h) noexcept {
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
    bits = (mant == 0) ? (sign | 0x7F800000u) : (sign | 0x7FC00000u | (mant << 13));
  } else {
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

bool dequant_row_scalar(ArcjetDType dtype, const uint8_t* src, float* dst, size_t n) noexcept {
  switch (dtype) {
    case ArcjetDType::FP32:
      std::memcpy(dst, src, n * sizeof(float));
      return true;
    case ArcjetDType::FP16_XE:
      for (size_t i = 0; i < n; ++i) dst[i] = half_to_f32_scalar(rd_u16(src + i * 2));
      return true;
    case ArcjetDType::Q8_0: {
      const size_t nb = n / 32;
      for (size_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + b * 34;
        const float d = half_to_f32_scalar(rd_u16(blk));
        const auto* qs = reinterpret_cast<const int8_t*>(blk + 2);
        for (size_t i = 0; i < 32; ++i) dst[b * 32 + i] = d * static_cast<float>(qs[i]);
      }
      return true;
    }
    case ArcjetDType::IQ4_NL: {
      const size_t nb = n / 32;
      for (size_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + b * 18;
        const float d = half_to_f32_scalar(rd_u16(blk));
        const uint8_t* qs = blk + 2;
        float* out = dst + b * 32;
        for (size_t j = 0; j < 16; ++j) {
          out[j] = d * static_cast<float>(kIq4NlTable[qs[j] & 0x0Fu]);
          out[j + 16] = d * static_cast<float>(kIq4NlTable[qs[j] >> 4]);
        }
      }
      return true;
    }
    case ArcjetDType::Q5_1: {
      const size_t nb = n / 32;
      for (size_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + b * 24;
        const float d = half_to_f32_scalar(rd_u16(blk));
        const float m = half_to_f32_scalar(rd_u16(blk + 2));
        const uint32_t qh = rd_u32(blk + 4);
        const uint8_t* qs = blk + 8;
        float* out = dst + b * 32;
        for (int j = 0; j < 16; ++j) {
          const int xh0 = static_cast<int>(((qh >> j) & 1u) << 4);
          const int xh1 = static_cast<int>(((qh >> (j + 16)) & 1u) << 4);
          out[j] = d * static_cast<float>((qs[j] & 0x0Fu) | xh0) + m;
          out[j + 16] = d * static_cast<float>((qs[j] >> 4) | xh1) + m;
        }
      }
      return true;
    }
    case ArcjetDType::W4_ROW128: {
      const size_t nb = n / 32;
      for (size_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + b * 18;
        const float s = half_to_f32_scalar(rd_u16(blk));
        const uint8_t* qs = blk + 2;
        float* out = dst + b * 32;
        for (int j = 0; j < 16; ++j) {
          out[j] = s * static_cast<float>(static_cast<int>(qs[j] & 0x0Fu) - 8);
          out[j + 16] = s * static_cast<float>(static_cast<int>(qs[j] >> 4) - 8);
        }
      }
      return true;
    }
    default:
      return false;
  }
}

#if defined(__x86_64__) || defined(_M_X64)

__attribute__((target("avx2,f16c")))
inline float half_to_f32_f16c(uint16_t h) noexcept {
  return _cvtsh_ss(h);
}

__attribute__((target("avx2,f16c")))
bool dequant_row_avx2_f16c(ArcjetDType dtype, const uint8_t* src, float* dst, size_t n) noexcept {
  switch (dtype) {
    case ArcjetDType::FP32:
      std::memcpy(dst, src, n * sizeof(float));
      return true;

    case ArcjetDType::FP16_XE: {
      size_t i = 0;
      for (; i + 8 <= n; i += 8) {
        const __m128i h8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i * 2));
        const __m256 f8 = _mm256_cvtph_ps(h8);
        _mm256_storeu_ps(dst + i, f8);
      }
      for (; i < n; ++i) dst[i] = half_to_f32_f16c(rd_u16(src + i * 2));
      return true;
    }

    case ArcjetDType::Q8_0: {
      const size_t nb = n / 32;
      for (size_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + b * 34;
        const __m256 vd = _mm256_set1_ps(half_to_f32_f16c(rd_u16(blk)));
        const uint8_t* qs = blk + 2;
        float* out = dst + b * 32;
        for (size_t k = 0; k < 32; k += 8) {
          const __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + k));
          const __m256i q32 = _mm256_cvtepi8_epi32(q8);
          const __m256 qf = _mm256_cvtepi32_ps(q32);
          _mm256_storeu_ps(out + k, _mm256_mul_ps(vd, qf));
        }
      }
      return true;
    }

    case ArcjetDType::IQ4_NL: {
      const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kIq4NlTable));
      const __m128i mask_lo = _mm_set1_epi8(0x0F);
      const size_t nb = n / 32;
      for (size_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + b * 18;
        const __m256 vd = _mm256_set1_ps(half_to_f32_f16c(rd_u16(blk)));
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
        const __m128i lo_nib = _mm_and_si128(raw, mask_lo);
        const __m128i hi_nib = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo);
        const __m128i lo_vals = _mm_shuffle_epi8(lut, lo_nib);
        const __m128i hi_vals = _mm_shuffle_epi8(lut, hi_nib);

        float* out = dst + b * 32;
        const __m256i q0 = _mm256_cvtepi8_epi32(lo_vals);
        const __m256i q1 = _mm256_cvtepi8_epi32(_mm_srli_si128(lo_vals, 8));
        const __m256i q2 = _mm256_cvtepi8_epi32(hi_vals);
        const __m256i q3 = _mm256_cvtepi8_epi32(_mm_srli_si128(hi_vals, 8));
        _mm256_storeu_ps(out + 0, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(q0)));
        _mm256_storeu_ps(out + 8, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(q1)));
        _mm256_storeu_ps(out + 16, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(q2)));
        _mm256_storeu_ps(out + 24, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(q3)));
      }
      return true;
    }

    case ArcjetDType::W4_ROW128: {
      const __m128i mask_lo = _mm_set1_epi8(0x0F);
      const __m128i bias8 = _mm_set1_epi8(8);
      const size_t nb = n / 32;
      for (size_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + b * 18;
        const __m256 vs = _mm256_set1_ps(half_to_f32_f16c(rd_u16(blk)));
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
        const __m128i lo_vals = _mm_sub_epi8(_mm_and_si128(raw, mask_lo), bias8);
        const __m128i hi_vals = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo), bias8);

        float* out = dst + b * 32;
        const __m256i q0 = _mm256_cvtepi8_epi32(lo_vals);
        const __m256i q1 = _mm256_cvtepi8_epi32(_mm_srli_si128(lo_vals, 8));
        const __m256i q2 = _mm256_cvtepi8_epi32(hi_vals);
        const __m256i q3 = _mm256_cvtepi8_epi32(_mm_srli_si128(hi_vals, 8));
        _mm256_storeu_ps(out + 0, _mm256_mul_ps(vs, _mm256_cvtepi32_ps(q0)));
        _mm256_storeu_ps(out + 8, _mm256_mul_ps(vs, _mm256_cvtepi32_ps(q1)));
        _mm256_storeu_ps(out + 16, _mm256_mul_ps(vs, _mm256_cvtepi32_ps(q2)));
        _mm256_storeu_ps(out + 24, _mm256_mul_ps(vs, _mm256_cvtepi32_ps(q3)));
      }
      return true;
    }

    case ArcjetDType::Q5_1: {
      const __m128i mask_lo = _mm_set1_epi8(0x0F);
      const __m256i bit_masks = _mm256_setr_epi32(
          1 << 0, 1 << 1, 1 << 2, 1 << 3, 1 << 4, 1 << 5, 1 << 6, 1 << 7);
      const __m256i bit_16 = _mm256_set1_epi32(16);
      const __m256i zero = _mm256_setzero_si256();
      const size_t nb = n / 32;
      for (size_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + b * 24;
        const __m256 vd = _mm256_set1_ps(half_to_f32_f16c(rd_u16(blk)));
        const __m256 vm = _mm256_set1_ps(half_to_f32_f16c(rd_u16(blk + 2)));
        const uint32_t qh = rd_u32(blk + 4);
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 8));
        const __m128i lo_nib = _mm_and_si128(raw, mask_lo);
        const __m128i hi_nib = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo);

        auto store_q5_1_8 = [&](float* dst8, const __m128i nib, uint32_t qh_byte) __attribute__((target("avx2,f16c"))) {
          const __m256i base = _mm256_cvtepu8_epi32(nib);
          const __m256i qhb = _mm256_set1_epi32(static_cast<int>(qh_byte));
          const __m256i has_bit = _mm256_cmpgt_epi32(_mm256_and_si256(qhb, bit_masks), zero);
          const __m256i xh = _mm256_and_si256(has_bit, bit_16);
          const __m256 qf = _mm256_cvtepi32_ps(_mm256_or_si256(base, xh));
          _mm256_storeu_ps(dst8, _mm256_add_ps(_mm256_mul_ps(vd, qf), vm));
        };

        float* out = dst + b * 32;
        store_q5_1_8(out + 0, lo_nib, qh & 0xFFu);
        store_q5_1_8(out + 8, _mm_srli_si128(lo_nib, 8), (qh >> 8) & 0xFFu);
        store_q5_1_8(out + 16, hi_nib, (qh >> 16) & 0xFFu);
        store_q5_1_8(out + 24, _mm_srli_si128(hi_nib, 8), (qh >> 24) & 0xFFu);
      }
      return true;
    }

    default:
      return false;
  }
}

bool cpu_supports_avx2_f16c() noexcept {
  static const bool kSupported =
      __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c");
  return kSupported;
}

#endif  // __x86_64__

}  // namespace

bool engram_dequant_row(ArcjetDType dtype, const uint8_t* src, float* dst, size_t n) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
  if (cpu_supports_avx2_f16c()) {
    return dequant_row_avx2_f16c(dtype, src, dst, n);
  }
#endif
  return dequant_row_scalar(dtype, src, dst, n);
}

}  // namespace arcjet::runtime
