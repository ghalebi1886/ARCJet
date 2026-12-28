#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "cpu_moe_worker.h"

#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <new>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>
#include <immintrin.h>
#endif

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#elif defined(__APPLE__)
#include <pthread.h>
#include <pthread/qos.h>
#endif

namespace arcjet::runtime {

namespace {

inline constexpr int8_t kIq4NlLut[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113,
};

inline uint16_t rd_u16_le(const uint8_t* p) noexcept {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t rd_u32_le(const uint8_t* p) noexcept {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

inline float fp16_to_f32_scalar(uint16_t h) noexcept {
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
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

inline uint16_t f32_to_fp16_scalar(float f) noexcept {
  uint32_t bits = 0;
  std::memcpy(&bits, &f, sizeof(bits));
  const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
  const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
  const uint32_t mant = bits & 0x007FFFFFu;

  if (exp == 128) {
    if (mant == 0) return static_cast<uint16_t>(sign | 0x7C00u);
    uint16_t nan_m = static_cast<uint16_t>(mant >> 13);
    if (nan_m == 0) nan_m = 1;
    return static_cast<uint16_t>(sign | 0x7E00u | nan_m);
  }
  if (exp > 15) return static_cast<uint16_t>(sign | 0x7C00u);
  if (exp >= -14) {
    const uint32_t h_exp = static_cast<uint32_t>(exp + 15);
    const uint32_t round_bit = mant & 0x1000u;
    const uint32_t sticky = mant & 0x0FFFu;
    uint32_t h_mant = mant >> 13;
    if (round_bit && (sticky != 0 || (h_mant & 1u) != 0)) {
      ++h_mant;
      if (h_mant == 0x0400u) {
        h_mant = 0;
        if (h_exp + 1u >= 31u) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | ((h_exp + 1u) << 10));
      }
    }
    return static_cast<uint16_t>(sign | (h_exp << 10) | h_mant);
  }
  if (exp < -25) return sign;
  const uint32_t full_mant = mant | 0x00800000u;
  const uint32_t shift = static_cast<uint32_t>(-14 - exp) + 13u;
  uint32_t h_mant = full_mant >> shift;
  const uint32_t rem = full_mant & ((1u << shift) - 1u);
  const uint32_t half = 1u << (shift - 1u);
  if (rem > half || (rem == half && (h_mant & 1u) != 0)) ++h_mant;
  return static_cast<uint16_t>(sign | h_mant);
}

inline float silu_scalar(float x) noexcept {
  return x / (1.0f + std::exp(-x));
}

inline uint64_t align_up_u64(uint64_t v, uint64_t a) noexcept {
  return ((v + a - 1ULL) / a) * a;
}

inline bool align_up_u64_checked(uint64_t v, uint64_t a, uint64_t* out) noexcept {
  if (a == 0ULL || out == nullptr) return false;
  if (v > std::numeric_limits<uint64_t>::max() - (a - 1ULL)) return false;
  *out = ((v + a - 1ULL) / a) * a;
  return true;
}

/// 14-bit dual-plane (`q = 128 * hi7 + lo7`, `hi7 in [-63, 63]`, `lo7 in [-64, 63]`) quantized
/// 32-element activation block. Worst-case `vpmaddubsw` pair sum against `IQ4_XS_XE` (`u8 <= 241`)
/// is `241 * 64 * 2 = 30,848 <= 32,767` (zero int16 saturation, bit-exact AVX2 == AVX-VNNI).
struct alignas(32) QuantActBlock32 {
  int32_t hi_evn[4] = {};
  int32_t hi_odd[4] = {};
  int32_t lo_evn[4] = {};
  int32_t lo_odd[4] = {};
  float s_x = 0.0f;
  int32_t sum_q = 0;
  float sum_x = 0.0f;
  float pad = 0.0f;
};

#if defined(__x86_64__) || defined(_M_X64)

inline int32_t pack4_s8(int8_t b0, int8_t b1, int8_t b2, int8_t b3) noexcept {
  const uint32_t u = static_cast<uint32_t>(static_cast<uint8_t>(b0)) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(b1)) << 8) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(b2)) << 16) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(b3)) << 24);
  return static_cast<int32_t>(u);
}

void quantize_act_row_q14(const float* x,
                          uint32_t K,
                          uint32_t kb32_pad,
                          QuantActBlock32* dst_blocks) noexcept {
  const uint32_t kb32_active = std::min(kb32_pad, (K + 31u) >> 5);
  for (uint32_t kb = 0; kb < kb32_active; ++kb) {
    QuantActBlock32& blk = dst_blocks[kb];
    const uint32_t k0 = kb * 32u;
    const uint32_t k_lim = std::min(32u, K - k0);
    float vals[32] = {};
    float amax = 0.0f;
    float sx_f = 0.0f;
    for (uint32_t j = 0; j < k_lim; ++j) {
      const float v = x[k0 + j];
      vals[j] = v;
      sx_f += v;
      amax = std::max(amax, std::fabs(v));
    }
    // Guard zero and subnormal amax (< 1e-30f) so 8127.0f / amax never overflows to +Inf.
    if (!(amax >= 1e-30f)) {
      blk = QuantActBlock32{};
      continue;
    }

    const float s_x = amax / 8127.0f;
    const float inv_sx = 8127.0f / amax;
    int8_t hi[32] = {};
    int8_t lo[32] = {};
    int32_t sum_q = 0;
    for (uint32_t j = 0; j < k_lim; ++j) {
      int32_t q = static_cast<int32_t>(std::lrintf(vals[j] * inv_sx));
      q = std::clamp(q, -8128, 8127);
      const int32_t h = (q + 64) >> 7;  // [-63, 63]
      const int32_t l = q - (h << 7);   // [-64, 63]
      hi[j] = static_cast<int8_t>(h);
      lo[j] = static_cast<int8_t>(l);
      sum_q += q;
    }

    for (uint32_t u = 0; u < 4; ++u) {
      const uint32_t b = u * 8u;
      blk.hi_evn[u] = pack4_s8(hi[b + 0], hi[b + 2], hi[b + 4], hi[b + 6]);
      blk.hi_odd[u] = pack4_s8(hi[b + 1], hi[b + 3], hi[b + 5], hi[b + 7]);
      blk.lo_evn[u] = pack4_s8(lo[b + 0], lo[b + 2], lo[b + 4], lo[b + 6]);
      blk.lo_odd[u] = pack4_s8(lo[b + 1], lo[b + 3], lo[b + 5], lo[b + 7]);
    }
    blk.s_x = s_x;
    blk.sum_q = sum_q;
    blk.sum_x = sx_f;
    blk.pad = 0.0f;
  }
}

inline uint64_t read_xcr0_x86() noexcept {
  uint32_t eax = 0;
  uint32_t edx = 0;
  __asm__ __volatile__(".byte 0x0f, 0x01, 0xd0" : "=a"(eax), "=d"(edx) : "c"(0));
  return (static_cast<uint64_t>(edx) << 32) | eax;
}

struct X86IsaCaps {
  bool avx2_fma_f16c = false;
  bool avx_vnni = false;
};

X86IsaCaps query_x86_isa_caps() noexcept {
  X86IsaCaps caps{};
  const unsigned int max_leaf = __get_cpuid_max(0, nullptr);
  if (max_leaf < 7u) return caps;

  unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
  if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return caps;
  const bool osxsave = (ecx & (1u << 27)) != 0u;
  const bool avx = (ecx & (1u << 28)) != 0u;
  const bool fma = (ecx & (1u << 12)) != 0u;
  const bool f16c = (ecx & (1u << 29)) != 0u;
  if (!osxsave || !avx || !fma || !f16c) return caps;
  if ((read_xcr0_x86() & 0x6ULL) != 0x6ULL) return caps;

  unsigned int l7_eax = 0, l7_ebx = 0, l7_ecx = 0, l7_edx = 0;
  __cpuid_count(7, 0, l7_eax, l7_ebx, l7_ecx, l7_edx);
  if ((l7_ebx & (1u << 5)) == 0u) return caps;
  caps.avx2_fma_f16c = true;

  if (l7_eax >= 1u) {
    unsigned int s1_eax = 0, s1_ebx = 0, s1_ecx = 0, s1_edx = 0;
    __cpuid_count(7, 1, s1_eax, s1_ebx, s1_ecx, s1_edx);
    if ((s1_eax & (1u << 4)) != 0u) {
      caps.avx_vnni = true;
    }
  }
  return caps;
}

const X86IsaCaps& cached_x86_caps() noexcept {
  static const X86IsaCaps kCaps = query_x86_isa_caps();
  return kCaps;
}

inline constexpr uint8_t kIq4NlLutU8[16] = {
    1, 24, 45, 63, 79, 93, 106, 118, 129, 141, 153, 166, 181, 197, 217, 241,
};

__attribute__((target("avx2,fma,f16c")))
static void gemm_sg8_avx2_block8(ArcjetDType dtype,
                                 uint16_t group_size,
                                 bool has_zp,
                                 const uint8_t* w_base,
                                 uint32_t N,
                                 uint32_t K,
                                 uint32_t nb,
                                 const QuantActBlock32* const* q_ptrs,
                                 uint32_t m_cnt,
                                 float* out_8xm,
                                 uint32_t out_row_stride) noexcept {
  const uint32_t nb_cnt = (N + 7u) >> 3;
  const __m256i mask_0f = _mm256_set1_epi8(0x0F);
  const __m256i ones16 = _mm256_set1_epi16(1);

  if (dtype == ArcjetDType::W4_XE) {
    const uint32_t gs = (group_size == 0) ? 32u : group_size;
    const uint32_t k_pad = static_cast<uint32_t>(align_up_u64(K, gs));
    const uint32_t kb32 = k_pad >> 5;
    const uint32_t kb32_active = (K + 31u) >> 5;
    const uint32_t num_kg = k_pad / gs;
    const uint64_t p1_bytes = static_cast<uint64_t>(nb_cnt) * kb32 * 128ULL;
    const uint64_t p2_bytes = static_cast<uint64_t>(nb_cnt) * num_kg * 16ULL;
    const uint8_t* p1 = w_base;
    const uint8_t* p2 = w_base + p1_bytes;
    const uint8_t* p3 = w_base + p1_bytes + p2_bytes;

    for (uint32_t m0 = 0; m0 < m_cnt; m0 += 4u) {
      const uint32_t bm = std::min(4u, m_cnt - m0);
      __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(),
                       _mm256_setzero_ps()};

      for (uint32_t kb = 0; kb < kb32_active; ++kb) {
        __m256i d_hi[4] = {_mm256_setzero_si256(), _mm256_setzero_si256(),
                           _mm256_setzero_si256(), _mm256_setzero_si256()};
        __m256i d_lo[4] = {_mm256_setzero_si256(), _mm256_setzero_si256(),
                           _mm256_setzero_si256(), _mm256_setzero_si256()};

        const uint8_t* w_tile = p1 + (static_cast<uint64_t>(nb) * kb32 + kb) * 128ULL;
        for (uint32_t u = 0; u < 4; ++u) {
          const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_tile + u * 32u));
          const __m256i w_evn = _mm256_and_si256(raw, mask_0f);
          const __m256i w_odd = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0f);
          for (uint32_t r = 0; r < bm; ++r) {
            const QuantActBlock32& blk = q_ptrs[m0 + r][kb];
            const __m256i he = _mm256_madd_epi16(
                _mm256_maddubs_epi16(w_evn, _mm256_set1_epi32(blk.hi_evn[u])), ones16);
            const __m256i ho = _mm256_madd_epi16(
                _mm256_maddubs_epi16(w_odd, _mm256_set1_epi32(blk.hi_odd[u])), ones16);
            d_hi[r] = _mm256_add_epi32(d_hi[r], _mm256_add_epi32(he, ho));

            const __m256i le = _mm256_madd_epi16(
                _mm256_maddubs_epi16(w_evn, _mm256_set1_epi32(blk.lo_evn[u])), ones16);
            const __m256i lo_v = _mm256_madd_epi16(
                _mm256_maddubs_epi16(w_odd, _mm256_set1_epi32(blk.lo_odd[u])), ones16);
            d_lo[r] = _mm256_add_epi32(d_lo[r], _mm256_add_epi32(le, lo_v));
          }
        }

        const uint32_t kg = (kb * 32u) / gs;
        const uint64_t s_off = (static_cast<uint64_t>(nb) * num_kg + kg) * 16ULL;
        const __m256 v_sc = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p2 + s_off)));
        const __m256 v_zp = has_zp
                                ? _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p3 + s_off)))
                                : _mm256_setzero_ps();

        for (uint32_t r = 0; r < bm; ++r) {
          const QuantActBlock32& blk = q_ptrs[m0 + r][kb];
          const __m256i dot_q = _mm256_add_epi32(_mm256_slli_epi32(d_hi[r], 7), d_lo[r]);
          const __m256 v_eff_sc = _mm256_mul_ps(v_sc, _mm256_set1_ps(blk.s_x));
          if (has_zp) {
            acc[r] = _mm256_fmadd_ps(v_eff_sc, _mm256_cvtepi32_ps(dot_q), acc[r]);
            acc[r] = _mm256_fnmadd_ps(v_zp, _mm256_set1_ps(blk.sum_x), acc[r]);
          } else {
            const __m256i centered = _mm256_sub_epi32(dot_q, _mm256_set1_epi32(8 * blk.sum_q));
            acc[r] = _mm256_fmadd_ps(v_eff_sc, _mm256_cvtepi32_ps(centered), acc[r]);
          }
        }
      }

      const uint32_t r0 = nb * 8u;
      for (uint32_t r = 0; r < bm; ++r) {
        float* dst = out_8xm + static_cast<size_t>(m0 + r) * out_row_stride + r0;
        if (r0 + 8u <= N) {
          _mm256_storeu_ps(dst, acc[r]);
        } else {
          alignas(32) float tmp[8];
          _mm256_store_ps(tmp, acc[r]);
          for (uint32_t l = 0; l < N - r0; ++l) dst[l] = tmp[l];
        }
      }
    }
    return;
  }

  // IQ4_XS_XE
  const uint32_t k_pad = static_cast<uint32_t>(align_up_u64(K, 256ULL));
  const uint32_t kb32 = k_pad >> 5;
  const uint32_t kb32_active = (K + 31u) >> 5;
  const uint32_t kb256 = k_pad >> 8;
  const uint64_t p1_bytes = static_cast<uint64_t>(nb_cnt) * kb32 * 128ULL;
  const uint64_t p2_bytes = static_cast<uint64_t>(nb_cnt) * kb32 * 8ULL;
  const uint8_t* p1 = w_base;
  const uint8_t* p2 = w_base + p1_bytes;
  const uint8_t* p3 = w_base + p1_bytes + p2_bytes;
  const __m256i lut256 =
      _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kIq4NlLutU8)));

  for (uint32_t m0 = 0; m0 < m_cnt; m0 += 4u) {
    const uint32_t bm = std::min(4u, m_cnt - m0);
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(),
                     _mm256_setzero_ps()};

    for (uint32_t kb = 0; kb < kb32_active; ++kb) {
      __m256i d_hi[4] = {_mm256_setzero_si256(), _mm256_setzero_si256(),
                         _mm256_setzero_si256(), _mm256_setzero_si256()};
      __m256i d_lo[4] = {_mm256_setzero_si256(), _mm256_setzero_si256(),
                         _mm256_setzero_si256(), _mm256_setzero_si256()};

      const uint8_t* w_tile = p1 + (static_cast<uint64_t>(nb) * kb32 + kb) * 128ULL;
      for (uint32_t u = 0; u < 4; ++u) {
        const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_tile + u * 32u));
        const __m256i w_evn = _mm256_shuffle_epi8(lut256, _mm256_and_si256(raw, mask_0f));
        const __m256i w_odd =
            _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0f));
        for (uint32_t r = 0; r < bm; ++r) {
          const QuantActBlock32& blk = q_ptrs[m0 + r][kb];
          const __m256i he = _mm256_madd_epi16(
              _mm256_maddubs_epi16(w_evn, _mm256_set1_epi32(blk.hi_evn[u])), ones16);
          const __m256i ho = _mm256_madd_epi16(
              _mm256_maddubs_epi16(w_odd, _mm256_set1_epi32(blk.hi_odd[u])), ones16);
          d_hi[r] = _mm256_add_epi32(d_hi[r], _mm256_add_epi32(he, ho));

          const __m256i le = _mm256_madd_epi16(
              _mm256_maddubs_epi16(w_evn, _mm256_set1_epi32(blk.lo_evn[u])), ones16);
          const __m256i lo_v = _mm256_madd_epi16(
              _mm256_maddubs_epi16(w_odd, _mm256_set1_epi32(blk.lo_odd[u])), ones16);
          d_lo[r] = _mm256_add_epi32(d_lo[r], _mm256_add_epi32(le, lo_v));
        }
      }

      const uint64_t sb_off = (static_cast<uint64_t>(nb) * kb256 + (kb >> 3)) * 16ULL;
      const uint64_t ls_off = (static_cast<uint64_t>(nb) * kb32 + kb) * 8ULL;
      const __m256 v_d = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p3 + sb_off)));
      const __m256 v_ls = _mm256_cvtepi32_ps(
          _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p2 + ls_off))));
      const __m256 v_dl = _mm256_mul_ps(v_d, v_ls);

      for (uint32_t r = 0; r < bm; ++r) {
        const QuantActBlock32& blk = q_ptrs[m0 + r][kb];
        const __m256i dot_q = _mm256_add_epi32(_mm256_slli_epi32(d_hi[r], 7), d_lo[r]);
        const __m256i signed_dot = _mm256_sub_epi32(dot_q, _mm256_set1_epi32(blk.sum_q << 7));
        const __m256 v_eff_dl = _mm256_mul_ps(v_dl, _mm256_set1_ps(blk.s_x));
        acc[r] = _mm256_fmadd_ps(v_eff_dl, _mm256_cvtepi32_ps(signed_dot), acc[r]);
      }
    }

    const uint32_t r0 = nb * 8u;
    for (uint32_t r = 0; r < bm; ++r) {
      float* dst = out_8xm + static_cast<size_t>(m0 + r) * out_row_stride + r0;
      if (r0 + 8u <= N) {
        _mm256_storeu_ps(dst, acc[r]);
      } else {
        alignas(32) float tmp[8];
        _mm256_store_ps(tmp, acc[r]);
        for (uint32_t l = 0; l < N - r0; ++l) dst[l] = tmp[l];
      }
    }
  }
}

__attribute__((target("avx2,avxvnni,fma,f16c")))
static void gemm_sg8_avxvnni_block8(ArcjetDType dtype,
                                    uint16_t group_size,
                                    bool has_zp,
                                    const uint8_t* w_base,
                                    uint32_t N,
                                    uint32_t K,
                                    uint32_t nb,
                                    const QuantActBlock32* const* q_ptrs,
                                    uint32_t m_cnt,
                                    float* out_8xm,
                                    uint32_t out_row_stride) noexcept {
  const uint32_t nb_cnt = (N + 7u) >> 3;
  const __m256i mask_0f = _mm256_set1_epi8(0x0F);

  if (dtype == ArcjetDType::W4_XE) {
    const uint32_t gs = (group_size == 0) ? 32u : group_size;
    const uint32_t k_pad = static_cast<uint32_t>(align_up_u64(K, gs));
    const uint32_t kb32 = k_pad >> 5;
    const uint32_t kb32_active = (K + 31u) >> 5;
    const uint32_t num_kg = k_pad / gs;
    const uint64_t p1_bytes = static_cast<uint64_t>(nb_cnt) * kb32 * 128ULL;
    const uint64_t p2_bytes = static_cast<uint64_t>(nb_cnt) * num_kg * 16ULL;
    const uint8_t* p1 = w_base;
    const uint8_t* p2 = w_base + p1_bytes;
    const uint8_t* p3 = w_base + p1_bytes + p2_bytes;

    for (uint32_t m0 = 0; m0 < m_cnt; m0 += 4u) {
      const uint32_t bm = std::min(4u, m_cnt - m0);
      __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(),
                       _mm256_setzero_ps()};

      for (uint32_t kb = 0; kb < kb32_active; ++kb) {
        __m256i d_hi[4] = {_mm256_setzero_si256(), _mm256_setzero_si256(),
                           _mm256_setzero_si256(), _mm256_setzero_si256()};
        __m256i d_lo[4] = {_mm256_setzero_si256(), _mm256_setzero_si256(),
                           _mm256_setzero_si256(), _mm256_setzero_si256()};

        const uint8_t* w_tile = p1 + (static_cast<uint64_t>(nb) * kb32 + kb) * 128ULL;
        for (uint32_t u = 0; u < 4; ++u) {
          const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_tile + u * 32u));
          const __m256i w_evn = _mm256_and_si256(raw, mask_0f);
          const __m256i w_odd = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0f);
          for (uint32_t r = 0; r < bm; ++r) {
            const QuantActBlock32& blk = q_ptrs[m0 + r][kb];
            d_hi[r] = _mm256_dpbusd_avx_epi32(d_hi[r], w_evn, _mm256_set1_epi32(blk.hi_evn[u]));
            d_hi[r] = _mm256_dpbusd_avx_epi32(d_hi[r], w_odd, _mm256_set1_epi32(blk.hi_odd[u]));
            d_lo[r] = _mm256_dpbusd_avx_epi32(d_lo[r], w_evn, _mm256_set1_epi32(blk.lo_evn[u]));
            d_lo[r] = _mm256_dpbusd_avx_epi32(d_lo[r], w_odd, _mm256_set1_epi32(blk.lo_odd[u]));
          }
        }

        const uint32_t kg = (kb * 32u) / gs;
        const uint64_t s_off = (static_cast<uint64_t>(nb) * num_kg + kg) * 16ULL;
        const __m256 v_sc = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p2 + s_off)));
        const __m256 v_zp = has_zp
                                ? _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p3 + s_off)))
                                : _mm256_setzero_ps();

        for (uint32_t r = 0; r < bm; ++r) {
          const QuantActBlock32& blk = q_ptrs[m0 + r][kb];
          const __m256i dot_q = _mm256_add_epi32(_mm256_slli_epi32(d_hi[r], 7), d_lo[r]);
          const __m256 v_eff_sc = _mm256_mul_ps(v_sc, _mm256_set1_ps(blk.s_x));
          if (has_zp) {
            acc[r] = _mm256_fmadd_ps(v_eff_sc, _mm256_cvtepi32_ps(dot_q), acc[r]);
            acc[r] = _mm256_fnmadd_ps(v_zp, _mm256_set1_ps(blk.sum_x), acc[r]);
          } else {
            const __m256i centered = _mm256_sub_epi32(dot_q, _mm256_set1_epi32(8 * blk.sum_q));
            acc[r] = _mm256_fmadd_ps(v_eff_sc, _mm256_cvtepi32_ps(centered), acc[r]);
          }
        }
      }

      const uint32_t r0 = nb * 8u;
      for (uint32_t r = 0; r < bm; ++r) {
        float* dst = out_8xm + static_cast<size_t>(m0 + r) * out_row_stride + r0;
        if (r0 + 8u <= N) {
          _mm256_storeu_ps(dst, acc[r]);
        } else {
          alignas(32) float tmp[8];
          _mm256_store_ps(tmp, acc[r]);
          for (uint32_t l = 0; l < N - r0; ++l) dst[l] = tmp[l];
        }
      }
    }
    return;
  }

  // IQ4_XS_XE
  const uint32_t k_pad = static_cast<uint32_t>(align_up_u64(K, 256ULL));
  const uint32_t kb32 = k_pad >> 5;
  const uint32_t kb32_active = (K + 31u) >> 5;
  const uint32_t kb256 = k_pad >> 8;
  const uint64_t p1_bytes = static_cast<uint64_t>(nb_cnt) * kb32 * 128ULL;
  const uint64_t p2_bytes = static_cast<uint64_t>(nb_cnt) * kb32 * 8ULL;
  const uint8_t* p1 = w_base;
  const uint8_t* p2 = w_base + p1_bytes;
  const uint8_t* p3 = w_base + p1_bytes + p2_bytes;
  const __m256i lut256 =
      _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kIq4NlLutU8)));

  for (uint32_t m0 = 0; m0 < m_cnt; m0 += 4u) {
    const uint32_t bm = std::min(4u, m_cnt - m0);
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(),
                     _mm256_setzero_ps()};

    for (uint32_t kb = 0; kb < kb32_active; ++kb) {
      __m256i d_hi[4] = {_mm256_setzero_si256(), _mm256_setzero_si256(),
                         _mm256_setzero_si256(), _mm256_setzero_si256()};
      __m256i d_lo[4] = {_mm256_setzero_si256(), _mm256_setzero_si256(),
                         _mm256_setzero_si256(), _mm256_setzero_si256()};

      const uint8_t* w_tile = p1 + (static_cast<uint64_t>(nb) * kb32 + kb) * 128ULL;
      for (uint32_t u = 0; u < 4; ++u) {
        const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_tile + u * 32u));
        const __m256i w_evn = _mm256_shuffle_epi8(lut256, _mm256_and_si256(raw, mask_0f));
        const __m256i w_odd =
            _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0f));
        for (uint32_t r = 0; r < bm; ++r) {
          const QuantActBlock32& blk = q_ptrs[m0 + r][kb];
          d_hi[r] = _mm256_dpbusd_avx_epi32(d_hi[r], w_evn, _mm256_set1_epi32(blk.hi_evn[u]));
          d_hi[r] = _mm256_dpbusd_avx_epi32(d_hi[r], w_odd, _mm256_set1_epi32(blk.hi_odd[u]));
          d_lo[r] = _mm256_dpbusd_avx_epi32(d_lo[r], w_evn, _mm256_set1_epi32(blk.lo_evn[u]));
          d_lo[r] = _mm256_dpbusd_avx_epi32(d_lo[r], w_odd, _mm256_set1_epi32(blk.lo_odd[u]));
        }
      }

      const uint64_t sb_off = (static_cast<uint64_t>(nb) * kb256 + (kb >> 3)) * 16ULL;
      const uint64_t ls_off = (static_cast<uint64_t>(nb) * kb32 + kb) * 8ULL;
      const __m256 v_d = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p3 + sb_off)));
      const __m256 v_ls = _mm256_cvtepi32_ps(
          _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p2 + ls_off))));
      const __m256 v_dl = _mm256_mul_ps(v_d, v_ls);

      for (uint32_t r = 0; r < bm; ++r) {
        const QuantActBlock32& blk = q_ptrs[m0 + r][kb];
        const __m256i dot_q = _mm256_add_epi32(_mm256_slli_epi32(d_hi[r], 7), d_lo[r]);
        const __m256i signed_dot = _mm256_sub_epi32(dot_q, _mm256_set1_epi32(blk.sum_q << 7));
        const __m256 v_eff_dl = _mm256_mul_ps(v_dl, _mm256_set1_ps(blk.s_x));
        acc[r] = _mm256_fmadd_ps(v_eff_dl, _mm256_cvtepi32_ps(signed_dot), acc[r]);
      }
    }

    const uint32_t r0 = nb * 8u;
    for (uint32_t r = 0; r < bm; ++r) {
      float* dst = out_8xm + static_cast<size_t>(m0 + r) * out_row_stride + r0;
      if (r0 + 8u <= N) {
        _mm256_storeu_ps(dst, acc[r]);
      } else {
        alignas(32) float tmp[8];
        _mm256_store_ps(tmp, acc[r]);
        for (uint32_t l = 0; l < N - r0; ++l) dst[l] = tmp[l];
      }
    }
  }
}

__attribute__((target("avx2,f16c")))
static void convert_fp16_to_f32_avx2(const uint16_t* src, float* dst, size_t n) noexcept {
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
    _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(h));
  }
  for (; i < n; ++i) dst[i] = fp16_to_f32_scalar(src[i]);
}

__attribute__((target("avx2,f16c")))
static void convert_f32_to_fp16_avx2(const float* src, uint16_t* dst, size_t n) noexcept {
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m256 f = _mm256_loadu_ps(src + i);
    const __m128i h = _mm256_cvtps_ph(f, _MM_FROUND_TO_NEAREST_INT);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), h);
  }
  for (; i < n; ++i) dst[i] = f32_to_fp16_scalar(src[i]);
}

#endif  // __x86_64__

inline bool mul_u64_overflow(uint64_t a, uint64_t b, uint64_t* out) noexcept {
  if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return true;
  *out = a * b;
  return false;
}

inline bool add_u64_overflow(uint64_t a, uint64_t b, uint64_t* out) noexcept {
  if (b > std::numeric_limits<uint64_t>::max() - a) return true;
  *out = a + b;
  return false;
}

bool compute_xe_mat_bytes(ArcjetDType dtype,
                          uint32_t rows,
                          uint32_t cols,
                          uint16_t group_size,
                          bool has_zp,
                          uint64_t* out_bytes) noexcept {
  if (rows == 0 || cols == 0 || !out_bytes) return false;
  uint64_t rows_pad = 0;
  if (!align_up_u64_checked(rows, 8ULL, &rows_pad)) return false;
  const uint64_t nb_cnt = rows_pad / 8ULL;
  if (dtype == ArcjetDType::W4_XE) {
    if (group_size == 0u || (group_size % 32u) != 0u) return false;
    uint64_t k_pad = 0;
    if (!align_up_u64_checked(cols, group_size, &k_pad)) return false;
    uint64_t p1 = 0, p2 = 0, p2_tot = 0;
    if (mul_u64_overflow(nb_cnt, (k_pad / 32ULL) * 128ULL, &p1)) return false;
    if (mul_u64_overflow(nb_cnt, (k_pad / group_size) * 16ULL, &p2)) return false;
    if (mul_u64_overflow(p2, has_zp ? 2ULL : 1ULL, &p2_tot)) return false;
    if (add_u64_overflow(p1, p2_tot, out_bytes)) return false;
    return true;
  }
  if (dtype == ArcjetDType::IQ4_XS_XE) {
    uint64_t k_pad = 0;
    if (!align_up_u64_checked(cols, 256ULL, &k_pad)) return false;
    uint64_t p1 = 0, p2 = 0, p3 = 0, tmp = 0;
    if (mul_u64_overflow(nb_cnt, (k_pad / 32ULL) * 128ULL, &p1)) return false;
    if (mul_u64_overflow(nb_cnt, (k_pad / 32ULL) * 8ULL, &p2)) return false;
    if (mul_u64_overflow(nb_cnt, (k_pad / 256ULL) * 16ULL, &p3)) return false;
    if (add_u64_overflow(p1, p2, &tmp) || add_u64_overflow(tmp, p3, out_bytes)) return false;
    return true;
  }
  return false;
}

bool validate_expert_stride_span(uint32_t num_experts,
                                 uint64_t mat_bytes,
                                 uint64_t raw_stride,
                                 uint64_t* out_stride) noexcept {
  if (num_experts == 0u || mat_bytes == 0ULL || out_stride == nullptr) return false;
  const uint64_t stride = (raw_stride > 0ULL) ? raw_stride : mat_bytes;
  if (stride < mat_bytes) return false;
  uint64_t last_off = 0ULL;
  uint64_t total_span = 0ULL;
  if (mul_u64_overflow(static_cast<uint64_t>(num_experts - 1u), stride, &last_off)) {
    return false;
  }
  if (add_u64_overflow(last_off, mat_bytes, &total_span)) {
    return false;
  }
  if (total_span > static_cast<uint64_t>(std::numeric_limits<ptrdiff_t>::max())) {
    return false;
  }
  *out_stride = stride;
  return true;
}

uint32_t compute_padded_kb32(ArcjetDType dtype, uint32_t cols, uint16_t group_size) noexcept {
  if (dtype == ArcjetDType::IQ4_XS_XE) {
    return static_cast<uint32_t>(align_up_u64(cols, 256ULL) / 32ULL);
  }
  const uint16_t gs = (group_size == 0) ? 32u : group_size;
  return static_cast<uint32_t>(align_up_u64(cols, gs) / 32ULL);
}

void split_row_major_nb_matrix(ArcjetDType dtype,
                               uint16_t group_size,
                               bool has_zp,
                               uint32_t total_rows,
                               uint32_t gpu_rows,
                               uint32_t cols,
                               const uint8_t* src,
                               uint8_t* dst_gpu,
                               uint8_t* dst_cpu) noexcept {
  const uint64_t nb_total = align_up_u64(total_rows, 8ULL) / 8ULL;
  const uint64_t nb_gpu = gpu_rows / 8ULL;
  const uint64_t nb_cpu = nb_total - nb_gpu;

  if (dtype == ArcjetDType::W4_XE) {
    const uint16_t gs = (group_size == 0) ? 32u : group_size;
    const uint64_t k_pad = align_up_u64(cols, gs);
    const uint64_t p1_nb = (k_pad / 32ULL) * 128ULL;
    const uint64_t p2_nb = (k_pad / gs) * 16ULL;
    const uint8_t* s_p1 = src;
    const uint8_t* s_p2 = s_p1 + nb_total * p1_nb;
    const uint8_t* s_p3 = s_p2 + nb_total * p2_nb;

    if (dst_gpu != nullptr) {
      uint8_t* g_p1 = dst_gpu;
      uint8_t* g_p2 = g_p1 + nb_gpu * p1_nb;
      std::memcpy(g_p1, s_p1, static_cast<size_t>(nb_gpu * p1_nb));
      std::memcpy(g_p2, s_p2, static_cast<size_t>(nb_gpu * p2_nb));
      if (has_zp) {
        std::memcpy(g_p2 + nb_gpu * p2_nb, s_p3, static_cast<size_t>(nb_gpu * p2_nb));
      }
    }
    if (dst_cpu != nullptr) {
      uint8_t* c_p1 = dst_cpu;
      uint8_t* c_p2 = c_p1 + nb_cpu * p1_nb;
      std::memcpy(c_p1, s_p1 + nb_gpu * p1_nb, static_cast<size_t>(nb_cpu * p1_nb));
      std::memcpy(c_p2, s_p2 + nb_gpu * p2_nb, static_cast<size_t>(nb_cpu * p2_nb));
      if (has_zp) {
        std::memcpy(c_p2 + nb_cpu * p2_nb, s_p3 + nb_gpu * p2_nb,
                    static_cast<size_t>(nb_cpu * p2_nb));
      }
    }
    return;
  }

  const uint64_t k_pad = align_up_u64(cols, 256ULL);
  const uint64_t p1_nb = (k_pad / 32ULL) * 128ULL;
  const uint64_t p2_nb = (k_pad / 32ULL) * 8ULL;
  const uint64_t p3_nb = (k_pad / 256ULL) * 16ULL;
  const uint8_t* s_p1 = src;
  const uint8_t* s_p2 = s_p1 + nb_total * p1_nb;
  const uint8_t* s_p3 = s_p2 + nb_total * p2_nb;

  if (dst_gpu != nullptr) {
    uint8_t* g_p1 = dst_gpu;
    uint8_t* g_p2 = g_p1 + nb_gpu * p1_nb;
    uint8_t* g_p3 = g_p2 + nb_gpu * p2_nb;
    std::memcpy(g_p1, s_p1, static_cast<size_t>(nb_gpu * p1_nb));
    std::memcpy(g_p2, s_p2, static_cast<size_t>(nb_gpu * p2_nb));
    std::memcpy(g_p3, s_p3, static_cast<size_t>(nb_gpu * p3_nb));
  }
  if (dst_cpu != nullptr) {
    uint8_t* c_p1 = dst_cpu;
    uint8_t* c_p2 = c_p1 + nb_cpu * p1_nb;
    uint8_t* c_p3 = c_p2 + nb_cpu * p2_nb;
    std::memcpy(c_p1, s_p1 + nb_gpu * p1_nb, static_cast<size_t>(nb_cpu * p1_nb));
    std::memcpy(c_p2, s_p2 + nb_gpu * p2_nb, static_cast<size_t>(nb_cpu * p2_nb));
    std::memcpy(c_p3, s_p3 + nb_gpu * p3_nb, static_cast<size_t>(nb_cpu * p3_nb));
  }
}

void split_col_major_k_matrix(ArcjetDType dtype,
                              uint16_t group_size,
                              bool has_zp,
                              uint32_t rows,
                              uint32_t total_cols,
                              uint32_t gpu_cols,
                              const uint8_t* src,
                              uint8_t* dst_gpu,
                              uint64_t gpu_bytes,
                              uint8_t* dst_cpu,
                              uint64_t cpu_bytes) noexcept {
  const uint64_t nb_cnt = align_up_u64(rows, 8ULL) / 8ULL;
  const uint32_t cpu_cols = total_cols - gpu_cols;

  if (dtype == ArcjetDType::W4_XE) {
    const uint16_t gs = (group_size == 0) ? 32u : group_size;
    const uint64_t k_pad_src = align_up_u64(total_cols, gs);
    const uint64_t kb32_src = k_pad_src / 32ULL;
    const uint64_t kg_src = k_pad_src / gs;

    const uint64_t kb32_gpu = gpu_cols / 32ULL;
    const uint64_t kg_gpu = gpu_cols / gs;

    const uint64_t k_pad_cpu = align_up_u64(cpu_cols, gs);
    const uint64_t kb32_cpu = k_pad_cpu / 32ULL;
    const uint64_t kg_cpu = k_pad_cpu / gs;
    const uint64_t kb32_copy = std::min(kb32_cpu, kb32_src - kb32_gpu);
    const uint64_t kg_copy = std::min(kg_cpu, kg_src - kg_gpu);

    const uint8_t* s_p1 = src;
    const uint8_t* s_p2 = s_p1 + nb_cnt * kb32_src * 128ULL;
    const uint8_t* s_p3 = s_p2 + nb_cnt * kg_src * 16ULL;

    if (dst_gpu != nullptr) {
      std::memset(dst_gpu, 0, static_cast<size_t>(gpu_bytes));
      uint8_t* g_p1 = dst_gpu;
      uint8_t* g_p2 = g_p1 + nb_cnt * kb32_gpu * 128ULL;
      uint8_t* g_p3 = g_p2 + nb_cnt * kg_gpu * 16ULL;
      for (uint64_t nb = 0; nb < nb_cnt; ++nb) {
        std::memcpy(g_p1 + nb * kb32_gpu * 128ULL, s_p1 + nb * kb32_src * 128ULL,
                    static_cast<size_t>(kb32_gpu * 128ULL));
        std::memcpy(g_p2 + nb * kg_gpu * 16ULL, s_p2 + nb * kg_src * 16ULL,
                    static_cast<size_t>(kg_gpu * 16ULL));
        if (has_zp) {
          std::memcpy(g_p3 + nb * kg_gpu * 16ULL, s_p3 + nb * kg_src * 16ULL,
                      static_cast<size_t>(kg_gpu * 16ULL));
        }
      }
    }
    if (dst_cpu != nullptr) {
      std::memset(dst_cpu, 0, static_cast<size_t>(cpu_bytes));
      uint8_t* c_p1 = dst_cpu;
      uint8_t* c_p2 = c_p1 + nb_cnt * kb32_cpu * 128ULL;
      uint8_t* c_p3 = c_p2 + nb_cnt * kg_cpu * 16ULL;
      for (uint64_t nb = 0; nb < nb_cnt; ++nb) {
        std::memcpy(c_p1 + nb * kb32_cpu * 128ULL,
                    s_p1 + (nb * kb32_src + kb32_gpu) * 128ULL,
                    static_cast<size_t>(kb32_copy * 128ULL));
        std::memcpy(c_p2 + nb * kg_cpu * 16ULL, s_p2 + (nb * kg_src + kg_gpu) * 16ULL,
                    static_cast<size_t>(kg_copy * 16ULL));
        if (has_zp) {
          std::memcpy(c_p3 + nb * kg_cpu * 16ULL, s_p3 + (nb * kg_src + kg_gpu) * 16ULL,
                      static_cast<size_t>(kg_copy * 16ULL));
        }
      }
    }
    return;
  }

  const uint64_t k_pad_src = align_up_u64(total_cols, 256ULL);
  const uint64_t kb32_src = k_pad_src / 32ULL;
  const uint64_t kb256_src = k_pad_src / 256ULL;

  const uint8_t* s_p1 = src;
  const uint8_t* s_p2 = s_p1 + nb_cnt * kb32_src * 128ULL;
  const uint8_t* s_p3 = s_p2 + nb_cnt * kb32_src * 8ULL;

  if (dst_gpu != nullptr) {
    std::memset(dst_gpu, 0, static_cast<size_t>(gpu_bytes));
    const uint64_t k_pad_gpu = align_up_u64(gpu_cols, 256ULL);
    const uint64_t kb32_gpu = k_pad_gpu / 32ULL;
    const uint64_t kb256_gpu = k_pad_gpu / 256ULL;
    const uint64_t kb32_valid = gpu_cols / 32ULL;

    uint8_t* g_p1 = dst_gpu;
    uint8_t* g_p2 = g_p1 + nb_cnt * kb32_gpu * 128ULL;
    uint8_t* g_p3 = g_p2 + nb_cnt * kb32_gpu * 8ULL;
    for (uint64_t nb = 0; nb < nb_cnt; ++nb) {
      std::memcpy(g_p1 + nb * kb32_gpu * 128ULL, s_p1 + nb * kb32_src * 128ULL,
                  static_cast<size_t>(kb32_valid * 128ULL));
      std::memcpy(g_p2 + nb * kb32_gpu * 8ULL, s_p2 + nb * kb32_src * 8ULL,
                  static_cast<size_t>(kb32_valid * 8ULL));
      std::memcpy(g_p3 + nb * kb256_gpu * 16ULL, s_p3 + nb * kb256_src * 16ULL,
                  static_cast<size_t>(kb256_gpu * 16ULL));
    }
  }

  if (dst_cpu != nullptr) {
    std::memset(dst_cpu, 0, static_cast<size_t>(cpu_bytes));
    const uint64_t k_pad_cpu = align_up_u64(cpu_cols, 256ULL);
    const uint64_t kb32_cpu = k_pad_cpu / 32ULL;
    const uint64_t kb256_cpu = k_pad_cpu / 256ULL;
    const uint64_t kb32_off = gpu_cols / 32ULL;
    const uint64_t kb32_valid = align_up_u64(cpu_cols, 32ULL) / 32ULL;

    uint8_t* c_p1 = dst_cpu;
    uint8_t* c_p2 = c_p1 + nb_cnt * kb32_cpu * 128ULL;
    uint8_t* c_p3 = c_p2 + nb_cnt * kb32_cpu * 8ULL;
    for (uint64_t nb = 0; nb < nb_cnt; ++nb) {
      std::memcpy(c_p1 + nb * kb32_cpu * 128ULL,
                  s_p1 + (nb * kb32_src + kb32_off) * 128ULL,
                  static_cast<size_t>(kb32_valid * 128ULL));
      std::memcpy(c_p2 + nb * kb32_cpu * 8ULL,
                  s_p2 + (nb * kb32_src + kb32_off) * 8ULL,
                  static_cast<size_t>(kb32_valid * 8ULL));
      for (uint64_t sb = 0; sb < kb256_cpu; ++sb) {
        const uint64_t sb_src = (static_cast<uint64_t>(gpu_cols) + sb * 256ULL) / 256ULL;
        std::memcpy(c_p3 + (nb * kb256_cpu + sb) * 16ULL,
                    s_p3 + (nb * kb256_src + sb_src) * 16ULL, 16u);
      }
    }
  }
}

Result<void> validate_split_geometry(ArcjetDType gate_up_dtype,
                                     uint16_t gate_up_gs,
                                     ArcjetDType down_dtype,
                                     uint16_t down_gs,
                                     uint32_t hidden_size,
                                     uint32_t total_inter,
                                     uint32_t gpu_inter) {
  if (hidden_size == 0 || total_inter == 0 || gpu_inter == 0 || gpu_inter >= total_inter) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "Invalid (hidden_size, total_inter, gpu_inter) split dimensions");
  }
  if ((gpu_inter % 8u) != 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "gpu_intermediate_size must be a multiple of 8 (SG=8 row-block)");
  }
  const uint32_t cpu_inter = total_inter - gpu_inter;
  if ((cpu_inter % 32u) != 0u || (gpu_inter % 32u) != 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "gpu_intermediate_size and cpu_intermediate_size must align to 32");
  }
  if (gate_up_dtype != ArcjetDType::W4_XE && gate_up_dtype != ArcjetDType::IQ4_XS_XE) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED, "Unsupported gate/up dtype for CPU MoE split");
  }
  if (down_dtype != ArcjetDType::W4_XE && down_dtype != ArcjetDType::IQ4_XS_XE) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED, "Unsupported down dtype for CPU MoE split");
  }
  if (gate_up_dtype == ArcjetDType::W4_XE &&
      (gate_up_gs == 0u || (gate_up_gs % 32u) != 0u)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "W4_XE gate/up group_size invalid");
  }
  if (down_dtype == ArcjetDType::W4_XE) {
    if (down_gs == 0u || (down_gs % 32u) != 0u || (gpu_inter % down_gs) != 0u) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "gpu_intermediate_size must align to down W4_XE group_size");
    }
  }
  if (down_dtype == ArcjetDType::IQ4_XS_XE) {
    const uint32_t kb256_cpu = static_cast<uint32_t>(align_up_u64(cpu_inter, 256ULL) / 256ULL);
    for (uint32_t sb = 0; sb < kb256_cpu; ++sb) {
      const uint32_t c_lo = gpu_inter + sb * 256u;
      const uint32_t c_hi = std::min(total_inter, gpu_inter + (sb + 1u) * 256u) - 1u;
      if ((c_lo / 256u) != (c_hi / 256u)) {
        return Result<void>::Err(
            ErrorCode::INVALID_ARGUMENT,
            "IQ4_XS_XE down split crosses a 256-column super-block scale boundary");
      }
    }
  }
  return Result<void>::Ok();
}

void gemm_sg8_scalar_block8(ArcjetDType dtype,
                            uint16_t group_size,
                            bool has_zp,
                            const uint8_t* w_base,
                            uint32_t N,
                            uint32_t K,
                            uint32_t nb,
                            const float* const* x_ptrs,
                            uint32_t m_cnt,
                            float* out_8xm,
                            uint32_t out_row_stride) noexcept {
  const uint32_t nb_cnt = (N + 7u) >> 3;
  float acc[kHeteroMaxTokens][8];
  for (uint32_t m = 0; m < m_cnt; ++m) {
    for (uint32_t l = 0; l < 8; ++l) acc[m][l] = 0.0f;
  }

  if (dtype == ArcjetDType::W4_XE) {
    const uint32_t gs = (group_size == 0) ? 32u : group_size;
    const uint32_t k_pad = static_cast<uint32_t>(align_up_u64(K, gs));
    const uint32_t kb32 = k_pad >> 5;
    const uint32_t kb32_active = (K + 31u) >> 5;
    const uint32_t num_kg = k_pad / gs;
    const uint64_t p1_bytes = static_cast<uint64_t>(nb_cnt) * kb32 * 128ULL;
    const uint64_t p2_bytes = static_cast<uint64_t>(nb_cnt) * num_kg * 16ULL;
    const uint8_t* p1 = w_base;
    const uint8_t* p2 = w_base + p1_bytes;
    const uint8_t* p3 = w_base + p1_bytes + p2_bytes;

    for (uint32_t kb = 0; kb < kb32_active; ++kb) {
      const uint32_t kg = (kb * 32u) / gs;
      float sc[8];
      float zp[8];
      const uint64_t s_base = (static_cast<uint64_t>(nb) * num_kg + kg) * 8ULL;
      for (uint32_t l = 0; l < 8; ++l) {
        sc[l] = fp16_to_f32_scalar(rd_u16_le(p2 + (s_base + l) * 2ULL));
        zp[l] = has_zp ? fp16_to_f32_scalar(rd_u16_le(p3 + (s_base + l) * 2ULL)) : 0.0f;
      }

      float sx[kHeteroMaxTokens] = {};
      const uint32_t k_base = kb * 32u;
      const uint32_t k_lim = std::min(32u, (K > k_base) ? (K - k_base) : 0u);
      for (uint32_t m = 0; m < m_cnt; ++m) {
        float s = 0.0f;
        const float* xm = x_ptrs[m] + k_base;
        for (uint32_t j = 0; j < k_lim; ++j) s += xm[j];
        sx[m] = s;
      }

      const uint64_t w_tile = (static_cast<uint64_t>(nb) * kb32 + kb) * 128ULL;
      for (uint32_t l = 0; l < 8; ++l) {
        float qx[kHeteroMaxTokens] = {};
        const uint8_t* wl_ptr = p1 + w_tile + l * 4u;
        for (uint32_t u = 0; u < 4; ++u) {
          const uint32_t w = rd_u32_le(wl_ptr + u * 32u);
          const uint32_t k0 = k_base + u * 8u;
          if (k0 + 8u <= K) {
            const float q0 = static_cast<float>((w >> 0u) & 0x0Fu);
            const float q1 = static_cast<float>((w >> 4u) & 0x0Fu);
            const float q2 = static_cast<float>((w >> 8u) & 0x0Fu);
            const float q3 = static_cast<float>((w >> 12u) & 0x0Fu);
            const float q4 = static_cast<float>((w >> 16u) & 0x0Fu);
            const float q5 = static_cast<float>((w >> 20u) & 0x0Fu);
            const float q6 = static_cast<float>((w >> 24u) & 0x0Fu);
            const float q7 = static_cast<float>((w >> 28u) & 0x0Fu);
            for (uint32_t m = 0; m < m_cnt; ++m) {
              const float* xm = x_ptrs[m] + k0;
              qx[m] += q0 * xm[0] + q1 * xm[1] + q2 * xm[2] + q3 * xm[3] +
                       q4 * xm[4] + q5 * xm[5] + q6 * xm[6] + q7 * xm[7];
            }
          } else {
            for (uint32_t nib = 0; nib < 8; ++nib) {
              const uint32_t kc = k0 + nib;
              if (kc < K) {
                const float qf = static_cast<float>((w >> (nib * 4u)) & 0x0Fu);
                for (uint32_t m = 0; m < m_cnt; ++m) {
                  qx[m] += qf * x_ptrs[m][kc];
                }
              }
            }
          }
        }
        for (uint32_t m = 0; m < m_cnt; ++m) {
          if (has_zp) {
            acc[m][l] += sc[l] * qx[m] - zp[l] * sx[m];
          } else {
            acc[m][l] += sc[l] * (qx[m] - 8.0f * sx[m]);
          }
        }
      }
    }
  } else {
    const uint32_t k_pad = static_cast<uint32_t>(align_up_u64(K, 256ULL));
    const uint32_t kb32 = k_pad >> 5;
    const uint32_t kb32_active = (K + 31u) >> 5;
    const uint32_t kb256 = k_pad >> 8;
    const uint64_t p1_bytes = static_cast<uint64_t>(nb_cnt) * kb32 * 128ULL;
    const uint64_t p2_bytes = static_cast<uint64_t>(nb_cnt) * kb32 * 8ULL;
    const uint8_t* p1 = w_base;
    const int8_t* p2 = reinterpret_cast<const int8_t*>(w_base + p1_bytes);
    const uint8_t* p3 = w_base + p1_bytes + p2_bytes;

    for (uint32_t kb = 0; kb < kb32_active; ++kb) {
      float dl[8];
      const uint64_t sb_base = (static_cast<uint64_t>(nb) * kb256 + (kb >> 3)) * 8ULL;
      const uint64_t ls_base = (static_cast<uint64_t>(nb) * kb32 + kb) * 8ULL;
      for (uint32_t l = 0; l < 8; ++l) {
        const float d = fp16_to_f32_scalar(rd_u16_le(p3 + (sb_base + l) * 2ULL));
        dl[l] = d * static_cast<float>(p2[ls_base + l]);
      }

      const uint32_t k_base = kb * 32u;
      const uint64_t w_tile = (static_cast<uint64_t>(nb) * kb32 + kb) * 128ULL;
      for (uint32_t l = 0; l < 8; ++l) {
        float bacc[kHeteroMaxTokens] = {};
        const uint8_t* wl_ptr = p1 + w_tile + l * 4u;
        for (uint32_t u = 0; u < 4; ++u) {
          const uint32_t w = rd_u32_le(wl_ptr + u * 32u);
          const uint32_t k0 = k_base + u * 8u;
          if (k0 + 8u <= K) {
            const float v0 = static_cast<float>(kIq4NlLut[(w >> 0u) & 0x0Fu]);
            const float v1 = static_cast<float>(kIq4NlLut[(w >> 4u) & 0x0Fu]);
            const float v2 = static_cast<float>(kIq4NlLut[(w >> 8u) & 0x0Fu]);
            const float v3 = static_cast<float>(kIq4NlLut[(w >> 12u) & 0x0Fu]);
            const float v4 = static_cast<float>(kIq4NlLut[(w >> 16u) & 0x0Fu]);
            const float v5 = static_cast<float>(kIq4NlLut[(w >> 20u) & 0x0Fu]);
            const float v6 = static_cast<float>(kIq4NlLut[(w >> 24u) & 0x0Fu]);
            const float v7 = static_cast<float>(kIq4NlLut[(w >> 28u) & 0x0Fu]);
            for (uint32_t m = 0; m < m_cnt; ++m) {
              const float* xm = x_ptrs[m] + k0;
              bacc[m] += v0 * xm[0] + v1 * xm[1] + v2 * xm[2] + v3 * xm[3] +
                         v4 * xm[4] + v5 * xm[5] + v6 * xm[6] + v7 * xm[7];
            }
          } else {
            for (uint32_t nib = 0; nib < 8; ++nib) {
              const uint32_t kc = k0 + nib;
              if (kc < K) {
                const float v = static_cast<float>(kIq4NlLut[(w >> (nib * 4u)) & 0x0Fu]);
                for (uint32_t m = 0; m < m_cnt; ++m) {
                  bacc[m] += v * x_ptrs[m][kc];
                }
              }
            }
          }
        }
        for (uint32_t m = 0; m < m_cnt; ++m) {
          acc[m][l] += dl[l] * bacc[m];
        }
      }
    }
  }

  const uint32_t r0 = nb * 8u;
  const uint32_t l_max = std::min(8u, N - r0);
  for (uint32_t m = 0; m < m_cnt; ++m) {
    float* dst = out_8xm + static_cast<size_t>(m) * out_row_stride + r0;
    for (uint32_t l = 0; l < l_max; ++l) {
      dst[l] = acc[m][l];
    }
  }
}

inline void dispatch_gemm_sg8_block8(CpuMoeIsa isa,
                                     ArcjetDType dtype,
                                     uint16_t group_size,
                                     bool has_zp,
                                     const uint8_t* w_base,
                                     uint32_t N,
                                     uint32_t K,
                                     uint32_t nb,
                                     const float* const* x_f32_ptrs,
                                     const QuantActBlock32* const* x_q14_ptrs,
                                     uint32_t m_cnt,
                                     float* out_8xm,
                                     uint32_t out_row_stride) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
  if (isa == CpuMoeIsa::kAvxVnni) {
    gemm_sg8_avxvnni_block8(dtype, group_size, has_zp, w_base, N, K, nb, x_q14_ptrs, m_cnt,
                            out_8xm, out_row_stride);
    return;
  }
  if (isa == CpuMoeIsa::kAvx2) {
    gemm_sg8_avx2_block8(dtype, group_size, has_zp, w_base, N, K, nb, x_q14_ptrs, m_cnt, out_8xm,
                         out_row_stride);
    return;
  }
#else
  (void)isa;
  (void)x_q14_ptrs;
#endif
  gemm_sg8_scalar_block8(dtype, group_size, has_zp, w_base, N, K, nb, x_f32_ptrs, m_cnt, out_8xm,
                         out_row_stride);
}

void pin_current_worker_thread(uint32_t cpu_id, bool do_pin) noexcept {
#if defined(__linux__)
  if (do_pin && cpu_id < CPU_SETSIZE) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_id, &set);
    (void)::pthread_setaffinity_np(::pthread_self(), sizeof(set), &set);
  }
#elif defined(__APPLE__)
  (void)cpu_id;
  (void)do_pin;
  (void)::pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#else
  (void)cpu_id;
  (void)do_pin;
#endif
}

}  // namespace

// ============================================================================
// 1. HeteroSyncMailbox & HeteroMailboxOwner
// ============================================================================

void HeteroSyncMailbox::reset() noexcept {
  next_submit_epoch_.store(1ULL, std::memory_order_relaxed);
  published_epoch_.store(0ULL, std::memory_order_relaxed);
  claim_state_.store(0ULL, std::memory_order_relaxed);
  completed_epoch_.store(0ULL, std::memory_order_relaxed);
  shutdown_requested_.store(false, std::memory_order_relaxed);
  abort_requested_.store(false, std::memory_order_relaxed);
  abort_error_code_.store(static_cast<int32_t>(ErrorCode::OK), std::memory_order_relaxed);
  for (uint32_t i = 0; i < kHeteroRingSlots; ++i) {
    slots_[i].ready_epoch.store(0ULL, std::memory_order_relaxed);
    slots_[i].done_epoch.store(0ULL, std::memory_order_relaxed);
    slots_[i].status_code.store(static_cast<int32_t>(ErrorCode::OK), std::memory_order_relaxed);
    slots_[i].request = HeteroLayerRequest{};
  }
  std::atomic_thread_fence(std::memory_order_seq_cst);
}

Result<uint64_t> HeteroSyncMailbox::publish_layer(HeteroLayerRequest& req,
                                                  uint32_t spin_iters,
                                                  uint32_t timeout_ms) noexcept {
  if (req.M == 0 || req.M > kHeteroMaxTokens) {
    return Result<uint64_t>::Err(ErrorCode::INVALID_ARGUMENT,
                                 "HeteroSyncMailbox::publish_layer: M out of [1, 16]");
  }
  if (req.hidden_size == 0) {
    return Result<uint64_t>::Err(ErrorCode::INVALID_ARGUMENT,
                                 "HeteroSyncMailbox::publish_layer: hidden_size == 0");
  }
  if (req.top_k > kHeteroMaxTopK) {
    return Result<uint64_t>::Err(ErrorCode::INVALID_ARGUMENT,
                                 "HeteroSyncMailbox::publish_layer: top_k > 16");
  }
  if (req.input_act_ptr == nullptr ||
      (req.cpu_out_fp16_ptr == nullptr && req.cpu_out_f32_ptr == nullptr)) {
    return Result<uint64_t>::Err(ErrorCode::INVALID_ARGUMENT,
                                 "HeteroSyncMailbox::publish_layer: null activation/output pointer");
  }
  if (is_shutdown_requested() || is_aborted()) {
    const ErrorCode ec = is_aborted() ? abort_error() : ErrorCode::UNAVAILABLE;
    return Result<uint64_t>::Err(ec, "HeteroSyncMailbox stopped before publish");
  }

  if (req.epoch == 0) {
    req.epoch = allocate_epoch();
  }
  const uint64_t epoch = req.epoch;
  if (epoch == 0ULL || (epoch & kStoppedClaimBit) != 0ULL) {
    return Result<uint64_t>::Err(ErrorCode::INVALID_ARGUMENT,
                                 "HeteroSyncMailbox::publish_layer: epoch out of [1, 2^63 - 1]");
  }
  auto& slot = slot_for_epoch(epoch);

  if (epoch > kHeteroRingSlots) {
    const uint64_t prev_epoch = epoch - kHeteroRingSlots;
    bool slot_free = (slot.done_epoch.load(std::memory_order_acquire) >= prev_epoch);
    for (uint32_t i = 0; !slot_free && i < spin_iters; ++i) {
      if (is_shutdown_requested() || is_aborted()) {
        const ErrorCode ec = is_aborted() ? abort_error() : ErrorCode::UNAVAILABLE;
        return Result<uint64_t>::Err(ec, "HeteroSyncMailbox stopped waiting for ring slot");
      }
      hetero_cpu_pause();
      slot_free = (slot.done_epoch.load(std::memory_order_acquire) >= prev_epoch);
    }
    if (!slot_free) {
      const auto deadline =
          std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
      std::unique_lock<std::mutex> lk(park_mu_);
      parked_producers_.fetch_add(1u, std::memory_order_seq_cst);
      while (!shutdown_requested_.load(std::memory_order_seq_cst) &&
             !abort_requested_.load(std::memory_order_seq_cst) &&
             slot.done_epoch.load(std::memory_order_seq_cst) < prev_epoch) {
        if (producer_cv_.wait_until(lk, deadline) == std::cv_status::timeout) break;
      }
      parked_producers_.fetch_sub(1u, std::memory_order_seq_cst);
      if (shutdown_requested_.load(std::memory_order_seq_cst) ||
          abort_requested_.load(std::memory_order_seq_cst)) {
        const ErrorCode ec = is_aborted() ? abort_error() : ErrorCode::UNAVAILABLE;
        return Result<uint64_t>::Err(ec, "HeteroSyncMailbox stopped during backpressure wait");
      }
      if (slot.done_epoch.load(std::memory_order_seq_cst) < prev_epoch) {
        const ErrorCode ec = is_aborted() ? abort_error() : ErrorCode::UNAVAILABLE;
        return Result<uint64_t>::Err(ec, "HeteroSyncMailbox ring slot backpressure timeout");
      }
    }
  }

  if (is_shutdown_requested() || is_aborted()) {
    const ErrorCode ec = is_aborted() ? abort_error() : ErrorCode::UNAVAILABLE;
    return Result<uint64_t>::Err(ec, "HeteroSyncMailbox stopped before slot publish");
  }

  slot.request = req;
  slot.status_code.store(static_cast<int32_t>(ErrorCode::OK), std::memory_order_relaxed);
  slot.ready_epoch.store(epoch, std::memory_order_seq_cst);

  uint64_t cur_pub = published_epoch_.load(std::memory_order_relaxed);
  while (cur_pub < epoch &&
         !published_epoch_.compare_exchange_weak(cur_pub, epoch, std::memory_order_release,
                                                 std::memory_order_relaxed)) {
  }

  if (parked_consumers_.load(std::memory_order_seq_cst) > 0u) {
    std::lock_guard<std::mutex> lk(park_mu_);
    consumer_cv_.notify_all();
  }
  return Result<uint64_t>::Ok(epoch);
}

Result<void> HeteroSyncMailbox::wait_layer_done(uint64_t epoch,
                                                uint32_t spin_iters,
                                                uint32_t timeout_ms) noexcept {
  if (epoch == 0ULL || (epoch & kStoppedClaimBit) != 0ULL) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "HeteroSyncMailbox::wait_layer_done: invalid epoch");
  }
  auto& slot = slot_for_epoch(epoch);

  auto check_terminal = [&](Result<void>& out_res) noexcept -> bool {
    if (slot.done_epoch.load(std::memory_order_seq_cst) >= epoch) {
      const auto sc = static_cast<ErrorCode>(slot.status_code.load(std::memory_order_seq_cst));
      if (sc != ErrorCode::OK) {
        out_res = Result<void>::Err(sc, "CpuMoeWorker reported layer execution error");
      } else if (abort_requested_.load(std::memory_order_seq_cst)) {
        out_res = Result<void>::Err(abort_error(), "HeteroSyncMailbox aborted");
      } else {
        out_res = Result<void>::Ok();
      }
      return true;
    }
    const uint64_t cs = claim_state_.load(std::memory_order_seq_cst);
    if ((cs & kStoppedClaimBit) != 0ULL) {
      const uint64_t highest_claimed = (cs & ~kStoppedClaimBit);
      if (epoch > highest_claimed) {
        const ErrorCode ec =
            abort_requested_.load(std::memory_order_seq_cst) ? abort_error() : ErrorCode::UNAVAILABLE;
        out_res = Result<void>::Err(ec, "HeteroSyncMailbox stopped before epoch was claimed");
        return true;
      }
    }
    return false;
  };

  Result<void> res = Result<void>::Ok();
  if (check_terminal(res)) return res;

  for (uint32_t i = 0; i < spin_iters; ++i) {
    hetero_cpu_pause();
    if (check_terminal(res)) return res;
  }

  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  std::unique_lock<std::mutex> lk(park_mu_);
  parked_producers_.fetch_add(1u, std::memory_order_seq_cst);
  while (!check_terminal(res)) {
    if (producer_cv_.wait_until(lk, deadline) == std::cv_status::timeout) {
      if (!check_terminal(res)) {
        res = Result<void>::Err(ErrorCode::UNAVAILABLE,
                                "HeteroSyncMailbox::wait_layer_done timed out");
      }
      break;
    }
  }
  parked_producers_.fetch_sub(1u, std::memory_order_relaxed);
  return res;
}

bool HeteroSyncMailbox::consumer_wait_ready(uint64_t target_epoch, uint32_t spin_iters) noexcept {
  if (target_epoch == 0ULL || (target_epoch & kStoppedClaimBit) != 0ULL) return false;
  auto& slot = slot_for_epoch(target_epoch);

  auto try_claim = [&]() noexcept -> bool {
    uint64_t cur = claim_state_.load(std::memory_order_seq_cst);
    while ((cur & kStoppedClaimBit) == 0ULL && cur < target_epoch) {
      if (claim_state_.compare_exchange_weak(cur, target_epoch, std::memory_order_seq_cst,
                                             std::memory_order_seq_cst)) {
        return true;
      }
    }
    return (cur & kStoppedClaimBit) == 0ULL;
  };

  for (uint32_t i = 0; i < spin_iters; ++i) {
    if ((claim_state_.load(std::memory_order_acquire) & kStoppedClaimBit) != 0ULL) return false;
    if (slot.ready_epoch.load(std::memory_order_acquire) >= target_epoch) {
      return try_claim();
    }
    hetero_cpu_pause();
  }

  std::unique_lock<std::mutex> lk(park_mu_);
  parked_consumers_.fetch_add(1u, std::memory_order_seq_cst);
  while ((claim_state_.load(std::memory_order_seq_cst) & kStoppedClaimBit) == 0ULL &&
         slot.ready_epoch.load(std::memory_order_seq_cst) < target_epoch) {
    consumer_cv_.wait(lk);
  }
  parked_consumers_.fetch_sub(1u, std::memory_order_seq_cst);

  if ((claim_state_.load(std::memory_order_seq_cst) & kStoppedClaimBit) != 0ULL) return false;
  if (slot.ready_epoch.load(std::memory_order_seq_cst) < target_epoch) return false;
  return try_claim();
}

void HeteroSyncMailbox::consumer_complete_epoch(uint64_t epoch, ErrorCode status) noexcept {
  if (epoch == 0) return;
  auto& slot = slot_for_epoch(epoch);
  slot.status_code.store(static_cast<int32_t>(status), std::memory_order_seq_cst);
  slot.done_epoch.store(epoch, std::memory_order_seq_cst);

  uint64_t cur_done = completed_epoch_.load(std::memory_order_relaxed);
  while (cur_done < epoch &&
         !completed_epoch_.compare_exchange_weak(cur_done, epoch, std::memory_order_release,
                                                 std::memory_order_relaxed)) {
  }

  if (parked_producers_.load(std::memory_order_seq_cst) > 0u) {
    std::lock_guard<std::mutex> lk(park_mu_);
    producer_cv_.notify_all();
  }
}

void HeteroSyncMailbox::request_abort(ErrorCode err) noexcept {
  const ErrorCode code = (err == ErrorCode::OK) ? ErrorCode::INTERNAL_ERROR : err;
  int32_t expected = static_cast<int32_t>(ErrorCode::OK);
  (void)abort_error_code_.compare_exchange_strong(expected, static_cast<int32_t>(code),
                                                  std::memory_order_seq_cst);
  abort_requested_.store(true, std::memory_order_seq_cst);
  (void)claim_state_.fetch_or(kStoppedClaimBit, std::memory_order_seq_cst);
  std::lock_guard<std::mutex> lk(park_mu_);
  consumer_cv_.notify_all();
  producer_cv_.notify_all();
}

void HeteroSyncMailbox::request_shutdown() noexcept {
  shutdown_requested_.store(true, std::memory_order_seq_cst);
  (void)claim_state_.fetch_or(kStoppedClaimBit, std::memory_order_seq_cst);
  std::lock_guard<std::mutex> lk(park_mu_);
  consumer_cv_.notify_all();
  producer_cv_.notify_all();
}

HeteroMailboxOwner::HeteroMailboxOwner(HeteroMailboxOwner&& other) noexcept
    : arena_(other.arena_), raw_mem_(other.raw_mem_), mailbox_(other.mailbox_) {
  other.arena_ = nullptr;
  other.raw_mem_ = nullptr;
  other.mailbox_ = nullptr;
}

HeteroMailboxOwner& HeteroMailboxOwner::operator=(HeteroMailboxOwner&& other) noexcept {
  if (this != &other) {
    reset();
    arena_ = other.arena_;
    raw_mem_ = other.raw_mem_;
    mailbox_ = other.mailbox_;
    other.arena_ = nullptr;
    other.raw_mem_ = nullptr;
    other.mailbox_ = nullptr;
  }
  return *this;
}

Result<void> HeteroMailboxOwner::init(ZeArenaAllocator* arena) {
  reset();
  static_assert(sizeof(HeteroSyncMailbox) <= kHeteroMaxMailboxBytes,
                "HeteroSyncMailbox exceeds 2 MiB USM_Host limit");
  auto vr = validate_host_handoff_bytes(arena ? arena->total_host_handoff_bytes() : 0ULL,
                                        sizeof(HeteroSyncMailbox));
  if (!vr.ok()) return vr;

  void* mem = nullptr;
  if (arena != nullptr) {
    auto ar = arena->alloc_host_handoff(sizeof(HeteroSyncMailbox));
    if (!ar.ok()) return Result<void>::Err(ar.error(), ar.message());
    mem = ar.value();
  } else {
    if (::posix_memalign(&mem, kHeteroCacheLineBytes, sizeof(HeteroSyncMailbox)) != 0 ||
        mem == nullptr) {
      return Result<void>::Err(ErrorCode::OUT_OF_MEMORY,
                               "HeteroMailboxOwner::init: posix_memalign failed");
    }
  }
  std::memset(mem, 0, sizeof(HeteroSyncMailbox));
  arena_ = arena;
  raw_mem_ = mem;
  mailbox_ = new (mem) HeteroSyncMailbox();
  return Result<void>::Ok();
}

void HeteroMailboxOwner::reset() noexcept {
  if (mailbox_ != nullptr) {
    mailbox_->request_shutdown();
    mailbox_->~HeteroSyncMailbox();
    mailbox_ = nullptr;
  }
  if (raw_mem_ != nullptr) {
    if (arena_ != nullptr) {
      arena_->free_host_handoff(raw_mem_);
    } else {
      std::free(raw_mem_);
    }
    raw_mem_ = nullptr;
  }
  arena_ = nullptr;
}

// ============================================================================
// 2. P-Core Topology Discovery & Runtime ISA Detection
// ============================================================================

CpuMoeIsa detect_best_cpu_moe_isa() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
  const auto& caps = cached_x86_caps();
  if (caps.avx_vnni) return CpuMoeIsa::kAvxVnni;
  if (caps.avx2_fma_f16c) return CpuMoeIsa::kAvx2;
#endif
  return CpuMoeIsa::kScalar;
}

bool cpu_supports_moe_isa(CpuMoeIsa isa) noexcept {
  switch (isa) {
    case CpuMoeIsa::kAuto:
    case CpuMoeIsa::kScalar:
      return true;
    case CpuMoeIsa::kAvx2:
#if defined(__x86_64__) || defined(_M_X64)
      return cached_x86_caps().avx2_fma_f16c;
#else
      return false;
#endif
    case CpuMoeIsa::kAvxVnni:
#if defined(__x86_64__) || defined(_M_X64)
      return cached_x86_caps().avx_vnni;
#else
      return false;
#endif
  }
  return false;
}

const char* cpu_moe_isa_name(CpuMoeIsa isa) noexcept {
  switch (isa) {
    case CpuMoeIsa::kAuto:
      return "auto";
    case CpuMoeIsa::kScalar:
      return "scalar";
    case CpuMoeIsa::kAvx2:
      return "avx2";
    case CpuMoeIsa::kAvxVnni:
      return "avx-vnni";
  }
  return "unknown";
}

std::vector<uint32_t> parse_linux_cpulist(std::string_view text) {
  std::vector<uint32_t> out;
  size_t pos = 0;
  while (pos < text.size()) {
    while (pos < text.size() &&
           (std::isspace(static_cast<unsigned char>(text[pos])) || text[pos] == ',')) {
      ++pos;
    }
    if (pos >= text.size()) break;

    size_t tok_end = pos;
    while (tok_end < text.size() && text[tok_end] != ',' &&
           !std::isspace(static_cast<unsigned char>(text[tok_end]))) {
      ++tok_end;
    }
    const std::string_view tok = text.substr(pos, tok_end - pos);
    pos = tok_end;

    const size_t dash = tok.find('-');
    uint32_t lo = 0;
    uint32_t hi = 0;
    if (dash == std::string_view::npos) {
      auto r = std::from_chars(tok.data(), tok.data() + tok.size(), lo);
      if (r.ec != std::errc{} || r.ptr != tok.data() + tok.size()) continue;
      hi = lo;
    } else {
      const std::string_view a = tok.substr(0, dash);
      const std::string_view b = tok.substr(dash + 1);
      if (a.empty() || b.empty()) continue;
      auto ra = std::from_chars(a.data(), a.data() + a.size(), lo);
      auto rb = std::from_chars(b.data(), b.data() + b.size(), hi);
      if (ra.ec != std::errc{} || ra.ptr != a.data() + a.size() || rb.ec != std::errc{} ||
          rb.ptr != b.data() + b.size() || hi < lo || (hi - lo) > 1024u) {
        continue;
      }
    }
    for (uint32_t c = lo; c <= hi; ++c) {
      out.push_back(c);
    }
  }
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
}

std::vector<uint32_t> filter_pcore_cpus(const std::vector<uint32_t>& candidate_cpus,
                                        uint32_t total_logical_cpus,
                                        uint32_t max_pcores) {
  if (max_pcores == 0) return {};
  std::vector<uint32_t> sorted = candidate_cpus;
  std::sort(sorted.begin(), sorted.end());
  sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());

  std::vector<uint32_t> out;
  out.reserve(std::min<size_t>(sorted.size(), max_pcores));
  for (uint32_t c : sorted) {
    if (total_logical_cpus >= 16u && (c == 14u || c == 15u)) {
      continue;
    }
    out.push_back(c);
    if (out.size() >= max_pcores) break;
  }
  return out;
}

std::vector<uint32_t> discover_host_pcore_cpus(uint32_t max_pcores) {
  uint32_t total_logical_cpus = std::max(1u, std::thread::hardware_concurrency());
#if defined(__linux__)
  {
    std::ifstream p_ifs("/sys/devices/system/cpu/present");
    if (p_ifs.is_open()) {
      std::string pline;
      if (std::getline(p_ifs, pline)) {
        auto pres = parse_linux_cpulist(pline);
        if (!pres.empty()) {
          total_logical_cpus = std::max(total_logical_cpus, pres.back() + 1u);
        }
      }
    }
  }
  std::vector<uint32_t> allowed;
  cpu_set_t mask;
  CPU_ZERO(&mask);
  if (::sched_getaffinity(0, sizeof(mask), &mask) == 0) {
    for (uint32_t c = 0; c < CPU_SETSIZE; ++c) {
      if (CPU_ISSET(c, &mask)) allowed.push_back(c);
    }
    if (!allowed.empty()) {
      total_logical_cpus = std::max(total_logical_cpus, allowed.back() + 1u);
    }
  }

  std::vector<uint32_t> sysfs_pcores;
  {
    std::ifstream ifs("/sys/devices/cpu_core/cpus");
    if (ifs.is_open()) {
      std::string line;
      if (std::getline(ifs, line)) {
        sysfs_pcores = parse_linux_cpulist(line);
      }
    }
  }

  std::vector<uint32_t> candidates;
  if (!sysfs_pcores.empty()) {
    if (!allowed.empty()) {
      for (uint32_t c : sysfs_pcores) {
        if (std::binary_search(allowed.begin(), allowed.end(), c)) {
          candidates.push_back(c);
        }
      }
    } else {
      candidates = sysfs_pcores;
    }
  }

  if (candidates.empty()) {
    const std::vector<uint32_t>& pool = !allowed.empty() ? allowed : [&]() {
      std::vector<uint32_t> all(total_logical_cpus);
      for (uint32_t i = 0; i < total_logical_cpus; ++i) all[i] = i;
      return all;
    }();
    std::vector<uint32_t> with_l3;
    for (uint32_t c : pool) {
      const std::string l3_path =
          "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/cache/index3/size";
      std::ifstream l3_ifs(l3_path);
      if (l3_ifs.is_open()) with_l3.push_back(c);
    }
    candidates = !with_l3.empty() ? with_l3 : pool;
  }

  return filter_pcore_cpus(candidates, total_logical_cpus, max_pcores);
#else
  std::vector<uint32_t> all(total_logical_cpus);
  for (uint32_t i = 0; i < total_logical_cpus; ++i) all[i] = i;
  return filter_pcore_cpus(all, total_logical_cpus, max_pcores);
#endif
}

// ============================================================================
// 3. ThpWeightSlab (2 MiB THP Host RAM + ADR-0003 >= 6 GiB Headroom Guard)
// ============================================================================

ThpWeightSlab::ThpWeightSlab(ThpWeightSlab&& other) noexcept
    : ptr_(other.ptr_),
      requested_bytes_(other.requested_bytes_),
      mapped_bytes_(other.mapped_bytes_),
      thp_advised_(other.thp_advised_) {
  other.ptr_ = nullptr;
  other.requested_bytes_ = 0;
  other.mapped_bytes_ = 0;
  other.thp_advised_ = false;
}

ThpWeightSlab& ThpWeightSlab::operator=(ThpWeightSlab&& other) noexcept {
  if (this != &other) {
    release();
    ptr_ = other.ptr_;
    requested_bytes_ = other.requested_bytes_;
    mapped_bytes_ = other.mapped_bytes_;
    thp_advised_ = other.thp_advised_;
    other.ptr_ = nullptr;
    other.requested_bytes_ = 0;
    other.mapped_bytes_ = 0;
    other.thp_advised_ = false;
  }
  return *this;
}

Result<void> ThpWeightSlab::allocate(size_t bytes,
                                     uint64_t min_host_headroom_bytes,
                                     uint64_t simulated_mem_available_bytes) {
  release();
  if (bytes == 0) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "ThpWeightSlab::allocate: zero-byte request");
  }
  if (bytes > std::numeric_limits<size_t>::max() - (2ULL * kCpuMoeThpAlignBytes)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "ThpWeightSlab::allocate: size overflow");
  }
  const size_t aligned_bytes =
      (bytes + kCpuMoeThpAlignBytes - 1ULL) & ~(kCpuMoeThpAlignBytes - 1ULL);

  const uint64_t avail = (simulated_mem_available_bytes > 0) ? simulated_mem_available_bytes
                                                             : query_host_mem_available_bytes();
  if (avail > 0 && min_host_headroom_bytes > 0) {
    auto hr = validate_mem_headroom(avail, static_cast<uint64_t>(aligned_bytes),
                                    min_host_headroom_bytes);
    if (!hr.ok()) return hr;
  }

  const size_t reserve_bytes = aligned_bytes + kCpuMoeThpAlignBytes;
  void* raw = ::mmap(nullptr, reserve_bytes, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (raw == MAP_FAILED) {
    std::ostringstream oss;
    oss << "ThpWeightSlab::allocate: mmap(" << reserve_bytes
        << ") failed: " << std::strerror(errno);
    return Result<void>::Err(ErrorCode::OUT_OF_MEMORY, oss.str());
  }

  const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(raw);
  const uintptr_t aligned_addr =
      (raw_addr + kCpuMoeThpAlignBytes - 1ULL) & ~(kCpuMoeThpAlignBytes - 1ULL);
  const size_t prefix = static_cast<size_t>(aligned_addr - raw_addr);
  const size_t suffix = reserve_bytes - prefix - aligned_bytes;

  if (prefix > 0) (void)::munmap(raw, prefix);
  if (suffix > 0) (void)::munmap(reinterpret_cast<void*>(aligned_addr + aligned_bytes), suffix);

  ptr_ = reinterpret_cast<void*>(aligned_addr);
  requested_bytes_ = bytes;
  mapped_bytes_ = aligned_bytes;

#ifdef MADV_HUGEPAGE
  if (::madvise(ptr_, mapped_bytes_, MADV_HUGEPAGE) == 0) {
    thp_advised_ = true;
  }
#endif

  std::memset(ptr_, 0, mapped_bytes_);
  return Result<void>::Ok();
}

void ThpWeightSlab::release() noexcept {
  if (ptr_ != nullptr) {
    (void)::munmap(ptr_, mapped_bytes_);
  }
  ptr_ = nullptr;
  requested_bytes_ = 0;
  mapped_bytes_ = 0;
  thp_advised_ = false;
}

// ============================================================================
// 4. Zero-Duplication Weight Split Helper
// ============================================================================

uint32_t recommended_gpu_intermediate_size(ArcjetDType down_dtype,
                                           uint32_t total_intermediate_size,
                                           uint16_t down_group_size) noexcept {
  if (total_intermediate_size < 64u) return 0u;
  if (down_dtype == ArcjetDType::IQ4_XS_XE) {
    if (total_intermediate_size >= 512u && (total_intermediate_size % 256u) == 0u) {
      const uint32_t num_sb = total_intermediate_size / 256u;
      const uint32_t gpu_sb = std::clamp<uint32_t>((num_sb * 5u + 3u) / 8u, 1u, num_sb - 1u);
      return gpu_sb * 256u;
    }
    return ((total_intermediate_size / 2u) / 32u) * 32u;
  }
  const uint32_t gran =
      (down_group_size >= 32u && (down_group_size % 32u) == 0u) ? down_group_size : 32u;
  if (total_intermediate_size < 2u * gran || (total_intermediate_size % gran) != 0u) {
    return 0u;
  }
  const uint32_t num_blk = total_intermediate_size / gran;
  const uint32_t gpu_blk = std::clamp<uint32_t>((num_blk * 5u + 4u) / 8u, 1u, num_blk - 1u);
  return gpu_blk * gran;
}

Result<SplitExpertWeightsResult> split_expert_weights_for_cpu(
    const PackedExpertTripletView& src,
    uint32_t gpu_intermediate_size,
    bool extract_gpu_slice) {
  if (!src.gate_data || !src.up_data || !src.down_data || src.num_experts == 0) {
    return Result<SplitExpertWeightsResult>::Err(
        ErrorCode::INVALID_ARGUMENT, "split_expert_weights_for_cpu: null data or zero experts");
  }
  const uint32_t resolved_gpu_inter =
      (gpu_intermediate_size == 0u)
          ? recommended_gpu_intermediate_size(src.down_dtype, src.total_intermediate_size,
                                              src.down_group_size)
          : gpu_intermediate_size;
  auto vr = validate_split_geometry(src.gate_up_dtype, src.gate_up_group_size, src.down_dtype,
                                    src.down_group_size, src.hidden_size,
                                    src.total_intermediate_size, resolved_gpu_inter);
  if (!vr.ok()) {
    return Result<SplitExpertWeightsResult>::Err(vr.error(), vr.message());
  }

  const uint32_t E = src.num_experts;
  const uint32_t H = src.hidden_size;
  const uint32_t I_tot = src.total_intermediate_size;
  const uint32_t I_gpu = resolved_gpu_inter;
  const uint32_t I_cpu = I_tot - I_gpu;

  uint64_t src_gu_bytes = 0;
  uint64_t src_dn_bytes = 0;
  if (!compute_xe_mat_bytes(src.gate_up_dtype, I_tot, H, src.gate_up_group_size,
                            src.gate_up_has_zero_point, &src_gu_bytes) ||
      !compute_xe_mat_bytes(src.down_dtype, H, I_tot, src.down_group_size,
                            src.down_has_zero_point, &src_dn_bytes)) {
    return Result<SplitExpertWeightsResult>::Err(ErrorCode::INVALID_ARGUMENT,
                                                 "Invalid packed expert matrix dimensions");
  }

  uint64_t gate_stride = 0;
  uint64_t up_stride = 0;
  uint64_t down_stride = 0;
  if (!validate_expert_stride_span(E, src_gu_bytes, src.gate_expert_stride_bytes, &gate_stride) ||
      !validate_expert_stride_span(E, src_gu_bytes, src.up_expert_stride_bytes, &up_stride) ||
      !validate_expert_stride_span(E, src_dn_bytes, src.down_expert_stride_bytes, &down_stride)) {
    return Result<SplitExpertWeightsResult>::Err(
        ErrorCode::INVALID_ARGUMENT, "Invalid or overflowing expert_stride_bytes");
  }

  SplitExpertWeightsResult res{};
  res.gpu_intermediate_size = I_gpu;
  res.cpu_intermediate_size = I_cpu;

  if (!compute_xe_mat_bytes(src.gate_up_dtype, I_gpu, H, src.gate_up_group_size,
                            src.gate_up_has_zero_point, &res.gpu_gate_per_expert_bytes) ||
      !compute_xe_mat_bytes(src.down_dtype, H, I_gpu, src.down_group_size,
                            src.down_has_zero_point, &res.gpu_down_per_expert_bytes) ||
      !compute_xe_mat_bytes(src.gate_up_dtype, I_cpu, H, src.gate_up_group_size,
                            src.gate_up_has_zero_point, &res.cpu_gate_per_expert_bytes) ||
      !compute_xe_mat_bytes(src.down_dtype, H, I_cpu, src.down_group_size,
                            src.down_has_zero_point, &res.cpu_down_per_expert_bytes)) {
    return Result<SplitExpertWeightsResult>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "split_expert_weights_for_cpu: failed computing split matrix bytes");
  }
  res.gpu_up_per_expert_bytes = res.gpu_gate_per_expert_bytes;
  res.cpu_up_per_expert_bytes = res.cpu_gate_per_expert_bytes;

  // Enforce sanity bound (<= 4 GiB per single-layer expert tensor, 2x ADR-0002's 2 GiB arena cap)
  // and ADR-0003 host MemAvailable headroom before any host vector allocation.
  constexpr uint64_t kMaxSingleLayerSplitBytes = 4ULL * 1024 * 1024 * 1024;
  uint64_t total_gpu_g = 0, total_gpu_d = 0, total_cpu_g = 0, total_cpu_d = 0;
  if (mul_u64_overflow(E, res.gpu_gate_per_expert_bytes, &total_gpu_g) ||
      mul_u64_overflow(E, res.gpu_down_per_expert_bytes, &total_gpu_d) ||
      mul_u64_overflow(E, res.cpu_gate_per_expert_bytes, &total_cpu_g) ||
      mul_u64_overflow(E, res.cpu_down_per_expert_bytes, &total_cpu_d) ||
      total_gpu_g > kMaxSingleLayerSplitBytes ||
      total_gpu_d > kMaxSingleLayerSplitBytes ||
      total_cpu_g > kMaxSingleLayerSplitBytes ||
      total_cpu_d > kMaxSingleLayerSplitBytes) {
    return Result<SplitExpertWeightsResult>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "split_expert_weights_for_cpu: single-layer expert slice exceeds 4 GiB safety cap");
  }

  uint64_t gpu_alloc = 0, cpu_alloc = 0, peak_alloc = 0;
  if (extract_gpu_slice) {
    if (add_u64_overflow(total_gpu_g, total_gpu_g, &gpu_alloc) ||
        add_u64_overflow(gpu_alloc, total_gpu_d, &gpu_alloc)) {
      return Result<SplitExpertWeightsResult>::Err(ErrorCode::INVALID_ARGUMENT,
                                                   "split_expert_weights_for_cpu: gpu_alloc overflow");
    }
  }
  if (add_u64_overflow(total_cpu_g, total_cpu_g, &cpu_alloc) ||
      add_u64_overflow(cpu_alloc, total_cpu_d, &cpu_alloc) ||
      add_u64_overflow(gpu_alloc, cpu_alloc, &peak_alloc)) {
    return Result<SplitExpertWeightsResult>::Err(ErrorCode::INVALID_ARGUMENT,
                                                 "split_expert_weights_for_cpu: peak_alloc overflow");
  }
  const uint64_t avail = query_host_mem_available_bytes();
  if (avail > 0) {
    auto hr = validate_mem_headroom(avail, peak_alloc, kDefaultMinHostHeadroomBytes);
    if (!hr.ok()) {
      return Result<SplitExpertWeightsResult>::Err(hr.error(), hr.message());
    }
  }

  try {
    if (extract_gpu_slice) {
      res.gpu_gate.resize(static_cast<size_t>(total_gpu_g));
      res.gpu_up.resize(static_cast<size_t>(total_gpu_g));
      res.gpu_down.resize(static_cast<size_t>(total_gpu_d));
    }
    res.cpu_gate.resize(static_cast<size_t>(total_cpu_g));
    res.cpu_up.resize(static_cast<size_t>(total_cpu_g));
    res.cpu_down.resize(static_cast<size_t>(total_cpu_d));
  } catch (const std::bad_alloc&) {
    return Result<SplitExpertWeightsResult>::Err(ErrorCode::OUT_OF_MEMORY,
                                                 "split_expert_weights_for_cpu: host allocation failed");
  }

  const auto* g_src = static_cast<const uint8_t*>(src.gate_data);
  const auto* u_src = static_cast<const uint8_t*>(src.up_data);
  const auto* d_src = static_cast<const uint8_t*>(src.down_data);

  for (uint32_t e = 0; e < E; ++e) {
    const size_t e_g_src = static_cast<size_t>(static_cast<uint64_t>(e) * gate_stride);
    const size_t e_u_src = static_cast<size_t>(static_cast<uint64_t>(e) * up_stride);
    const size_t e_d_src = static_cast<size_t>(static_cast<uint64_t>(e) * down_stride);
    const size_t e_g_gpu =
        static_cast<size_t>(static_cast<uint64_t>(e) * res.gpu_gate_per_expert_bytes);
    const size_t e_u_gpu =
        static_cast<size_t>(static_cast<uint64_t>(e) * res.gpu_up_per_expert_bytes);
    const size_t e_d_gpu =
        static_cast<size_t>(static_cast<uint64_t>(e) * res.gpu_down_per_expert_bytes);
    const size_t e_g_cpu =
        static_cast<size_t>(static_cast<uint64_t>(e) * res.cpu_gate_per_expert_bytes);
    const size_t e_u_cpu =
        static_cast<size_t>(static_cast<uint64_t>(e) * res.cpu_up_per_expert_bytes);
    const size_t e_d_cpu =
        static_cast<size_t>(static_cast<uint64_t>(e) * res.cpu_down_per_expert_bytes);

    split_row_major_nb_matrix(
        src.gate_up_dtype, src.gate_up_group_size, src.gate_up_has_zero_point, I_tot, I_gpu, H,
        g_src + e_g_src,
        extract_gpu_slice ? (res.gpu_gate.data() + e_g_gpu) : nullptr,
        res.cpu_gate.data() + e_g_cpu);

    split_row_major_nb_matrix(
        src.gate_up_dtype, src.gate_up_group_size, src.gate_up_has_zero_point, I_tot, I_gpu, H,
        u_src + e_u_src,
        extract_gpu_slice ? (res.gpu_up.data() + e_u_gpu) : nullptr,
        res.cpu_up.data() + e_u_cpu);

    split_col_major_k_matrix(
        src.down_dtype, src.down_group_size, src.down_has_zero_point, H, I_tot, I_gpu,
        d_src + e_d_src,
        extract_gpu_slice ? (res.gpu_down.data() + e_d_gpu) : nullptr,
        res.gpu_down_per_expert_bytes,
        res.cpu_down.data() + e_d_cpu, res.cpu_down_per_expert_bytes);
  }

  return Result<SplitExpertWeightsResult>::Ok(std::move(res));
}

// ============================================================================
// 5. CpuMoeWorker Pool & Lock-Free Team Execution
// ============================================================================

struct CpuMoeWorker::Impl {
  struct LayerSliceOffsets {
    size_t routed_gate_off = 0;
    size_t routed_up_off = 0;
    size_t routed_down_off = 0;
    size_t shared_scalar_off = 0;
    size_t shared_gate_off = 0;
    size_t shared_up_off = 0;
    size_t shared_down_off = 0;
    bool has_shared = false;
    bool has_shared_scalar = false;
    bool loaded = false;
  };

  struct UniqueExpertTask {
    uint32_t expert_id = 0;
    uint32_t count = 0;
    uint32_t tokens[kHeteroMaxTokens] = {};
    float weights[kHeteroMaxTokens] = {};
  };

  struct alignas(kHeteroCacheLineBytes) WorkerScratch {
    std::vector<float> gate_buf;
    std::vector<float> up_buf;
    std::vector<float> down_buf;
    std::vector<float> tls_out;
    std::vector<QuantActBlock32> mid_q14;
  };

  HeteroSyncMailbox* mailbox = nullptr;
  CpuMoeIsa isa = CpuMoeIsa::kScalar;
  uint32_t cpu_inter = 0;
  uint32_t shared_inter = 0;
  uint32_t x_q14_stride_blocks = 0;
  uint32_t mid_q14_stride_blocks = 0;
  uint32_t sh_mid_q14_stride_blocks = 0;
  uint64_t cpu_gate_exp_bytes = 0;
  uint64_t cpu_up_exp_bytes = 0;
  uint64_t cpu_down_exp_bytes = 0;
  uint64_t sh_gate_bytes = 0;
  uint64_t sh_up_bytes = 0;
  uint64_t sh_down_bytes = 0;
  std::vector<LayerSliceOffsets> layers;

  // Pre-allocated steady-state execution buffers (ZERO steady-state allocations!)
  std::vector<float> x_f32_stage;              // [max_tokens * hidden_size]
  std::vector<QuantActBlock32> x_q14_stage;    // [max_tokens * x_q14_stride_blocks]
  std::vector<float> shared_mid_f32;           // [max_tokens * shared_inter]
  std::vector<float> shared_up_stage;          // [max_tokens * shared_inter]
  std::vector<QuantActBlock32> shared_mid_q14; // [max_tokens * sh_mid_q14_stride_blocks]
  float shared_gate_scale[kHeteroMaxTokens] = {};
  uint32_t num_shared_mid_chunks = 0;
  bool run_shared_this_req = false;
  std::array<UniqueExpertTask, kHeteroMaxTokens * kHeteroMaxTopK> unique_tasks{};
  uint32_t num_unique_tasks = 0;
  const HeteroLayerRequest* active_req = nullptr;
  const uint8_t* slab_base = nullptr;

  std::vector<WorkerScratch> scratch;
  std::vector<std::thread> helper_threads;
  std::thread leader_thread;
  std::unique_ptr<std::atomic<uint8_t>[]> layer_loaded_flags;

  alignas(kHeteroCacheLineBytes) std::atomic<uint64_t> team_phase_gen{0};
  alignas(kHeteroCacheLineBytes) std::atomic<uint32_t> work_cursor{0};
  alignas(kHeteroCacheLineBytes) std::atomic<uint32_t> team_done_count{0};
  alignas(kHeteroCacheLineBytes) std::atomic<bool> stop_leader{false};
  alignas(kHeteroCacheLineBytes) std::atomic<bool> stop_helpers{false};
  std::atomic<bool> pool_ready{false};
  std::atomic<uint32_t> parked_team_workers{0};
  std::mutex team_mu;
  std::condition_variable team_cv;

  // Dedicated sync-dispatch handoff to pinned P-core leader thread 0 (when mailbox == nullptr)
  // so caller threads are NEVER pinned and NEVER enter P-core team barriers from an LPE core!
  std::mutex sync_exec_mu;
  alignas(kHeteroCacheLineBytes) std::atomic<uint64_t> sync_submit_gen{0};
  alignas(kHeteroCacheLineBytes) std::atomic<uint64_t> sync_done_gen{0};
  const HeteroLayerRequest* sync_req_ptr = nullptr;
  ErrorCode sync_result_code = ErrorCode::OK;
  std::atomic<uint32_t> parked_sync_leader{0};
  std::mutex sync_leader_mu;
  std::condition_variable sync_leader_cv;
  std::condition_variable sync_done_cv;

  void reset_for_init() noexcept {
    mailbox = nullptr;
    team_phase_gen.store(0ULL, std::memory_order_relaxed);
    work_cursor.store(0u, std::memory_order_relaxed);
    team_done_count.store(0u, std::memory_order_relaxed);
    stop_leader.store(false, std::memory_order_relaxed);
    stop_helpers.store(false, std::memory_order_relaxed);
    pool_ready.store(false, std::memory_order_relaxed);
    parked_team_workers.store(0u, std::memory_order_relaxed);
    sync_submit_gen.store(0ULL, std::memory_order_relaxed);
    sync_done_gen.store(0ULL, std::memory_order_relaxed);
    sync_req_ptr = nullptr;
    sync_result_code = ErrorCode::OK;
    parked_sync_leader.store(0u, std::memory_order_relaxed);
  }

  void run_phase_on_team(uint32_t num_threads, uint32_t phase_kind) noexcept {
    work_cursor.store(0u, std::memory_order_relaxed);
    team_done_count.store(0u, std::memory_order_relaxed);

    if (num_threads > 1u) {
      const uint64_t prev = team_phase_gen.load(std::memory_order_relaxed);
      const uint64_t next = ((prev >> 2) + 1ULL) << 2 | (phase_kind & 3u);
      team_phase_gen.store(next, std::memory_order_seq_cst);
      if (parked_team_workers.load(std::memory_order_seq_cst) > 0u) {
        std::lock_guard<std::mutex> lk(team_mu);
        team_cv.notify_all();
      }
    }

    execute_team_phase(0u, phase_kind);

    if (num_threads > 1u) {
      const uint32_t needed = num_threads - 1u;
      while (team_done_count.load(std::memory_order_acquire) < needed) {
        hetero_cpu_pause();
      }
    }
  }

  void execute_team_phase(uint32_t tid, uint32_t phase_kind) noexcept {
    const auto& req = *active_req;
    const uint32_t M = req.M;
    const uint32_t H = req.hidden_size;
    auto& ws = scratch[tid];
    const auto& loff = layers[req.layer_idx];

    if (phase_kind == 1u) {
      std::memset(ws.tls_out.data(), 0, static_cast<size_t>(M) * H * sizeof(float));
      const uint8_t* g_layer = slab_base + loff.routed_gate_off;
      const uint8_t* u_layer = slab_base + loff.routed_up_off;
      const uint8_t* d_layer = slab_base + loff.routed_down_off;
      const uint32_t I_cpu = cpu_inter;
      const uint32_t nb_icpu = (I_cpu + 7u) >> 3;
      const uint32_t nb_h = (H + 7u) >> 3;
      const uint32_t total_tasks = num_unique_tasks + num_shared_mid_chunks;

      const float* all_x_ptrs[kHeteroMaxTokens];
      const QuantActBlock32* all_xq_ptrs[kHeteroMaxTokens];
      for (uint32_t m = 0; m < M; ++m) {
        all_x_ptrs[m] = x_f32_stage.data() + static_cast<size_t>(m) * H;
        all_xq_ptrs[m] = x_q14_stage.data() + static_cast<size_t>(m) * x_q14_stride_blocks;
      }

      while (true) {
        const uint32_t task_idx = work_cursor.fetch_add(1u, std::memory_order_relaxed);
        if (task_idx >= total_tasks) break;

        if (task_idx < num_unique_tasks) {
          const auto& task = unique_tasks[task_idx];
          const uint32_t e = task.expert_id;
          const uint32_t m_cnt = task.count;

          const float* x_ptrs[kHeteroMaxTokens];
          const QuantActBlock32* xq_ptrs[kHeteroMaxTokens];
          const float* mid_ptrs[kHeteroMaxTokens];
          const QuantActBlock32* midq_ptrs[kHeteroMaxTokens];
          for (uint32_t p = 0; p < m_cnt; ++p) {
            const uint32_t tok = task.tokens[p];
            x_ptrs[p] = x_f32_stage.data() + static_cast<size_t>(tok) * H;
            xq_ptrs[p] = x_q14_stage.data() + static_cast<size_t>(tok) * x_q14_stride_blocks;
            mid_ptrs[p] = ws.gate_buf.data() + static_cast<size_t>(p) * I_cpu;
            midq_ptrs[p] = ws.mid_q14.data() + static_cast<size_t>(p) * mid_q14_stride_blocks;
          }

          const uint8_t* g_exp = g_layer + static_cast<size_t>(e) * cpu_gate_exp_bytes;
          const uint8_t* u_exp = u_layer + static_cast<size_t>(e) * cpu_up_exp_bytes;
          const uint8_t* d_exp = d_layer + static_cast<size_t>(e) * cpu_down_exp_bytes;

          for (uint32_t nb = 0; nb < nb_icpu; ++nb) {
            dispatch_gemm_sg8_block8(isa, gate_up_dtype, gate_up_gs, gate_up_zp, g_exp, I_cpu, H,
                                     nb, x_ptrs, xq_ptrs, m_cnt, ws.gate_buf.data(), I_cpu);
            dispatch_gemm_sg8_block8(isa, gate_up_dtype, gate_up_gs, gate_up_zp, u_exp, I_cpu, H,
                                     nb, x_ptrs, xq_ptrs, m_cnt, ws.up_buf.data(), I_cpu);
          }

          for (uint32_t p = 0; p < m_cnt; ++p) {
            float* gp = ws.gate_buf.data() + static_cast<size_t>(p) * I_cpu;
            const float* up = ws.up_buf.data() + static_cast<size_t>(p) * I_cpu;
            for (uint32_t i = 0; i < I_cpu; ++i) {
              gp[i] = silu_scalar(gp[i]) * up[i];
            }
#if defined(__x86_64__) || defined(_M_X64)
            if (isa != CpuMoeIsa::kScalar) {
              quantize_act_row_q14(gp, I_cpu, mid_q14_stride_blocks,
                                   ws.mid_q14.data() +
                                       static_cast<size_t>(p) * mid_q14_stride_blocks);
            }
#endif
          }

          for (uint32_t nb = 0; nb < nb_h; ++nb) {
            dispatch_gemm_sg8_block8(isa, down_dtype, down_gs, down_zp, d_exp, H, I_cpu, nb,
                                     mid_ptrs, midq_ptrs, m_cnt, ws.down_buf.data(), H);
          }

          for (uint32_t p = 0; p < m_cnt; ++p) {
            const uint32_t m = task.tokens[p];
            const float wt = task.weights[p];
            float* dst = ws.tls_out.data() + static_cast<size_t>(m) * H;
            const float* src_d = ws.down_buf.data() + static_cast<size_t>(p) * H;
            for (uint32_t h = 0; h < H; ++h) {
              dst[h] += wt * src_d[h];
            }
          }
        } else {
          const uint32_t sh_chunk = task_idx - num_unique_tasks;
          const uint32_t nb_ish = (shared_inter + 7u) >> 3;
          const uint32_t nb0 = sh_chunk * 4u;
          const uint32_t nb1 = std::min(nb_ish, nb0 + 4u);
          const uint8_t* sh_g = slab_base + loff.shared_gate_off;
          const uint8_t* sh_u = slab_base + loff.shared_up_off;

          for (uint32_t nb = nb0; nb < nb1; ++nb) {
            dispatch_gemm_sg8_block8(isa, sh_gate_up_dtype, sh_gate_up_gs, sh_gate_up_zp, sh_g,
                                     shared_inter, H, nb, all_x_ptrs, all_xq_ptrs, M,
                                     shared_mid_f32.data(), shared_inter);
            dispatch_gemm_sg8_block8(isa, sh_gate_up_dtype, sh_gate_up_gs, sh_gate_up_zp, sh_u,
                                     shared_inter, H, nb, all_x_ptrs, all_xq_ptrs, M,
                                     shared_up_stage.data(), shared_inter);
            const uint32_t r0 = nb * 8u;
            const uint32_t r1 = std::min(shared_inter, r0 + 8u);
            for (uint32_t m = 0; m < M; ++m) {
              float* gm = shared_mid_f32.data() + static_cast<size_t>(m) * shared_inter;
              const float* um = shared_up_stage.data() + static_cast<size_t>(m) * shared_inter;
              for (uint32_t r = r0; r < r1; ++r) {
                gm[r] = silu_scalar(gm[r]) * um[r];
              }
            }
          }
        }
      }
      return;
    }

    // Phase 2: Parallel reduction across H row-blocks + Shared Expert down_proj + FP16 output
    const uint32_t nb_h = (H + 7u) >> 3;
    const uint32_t T = static_cast<uint32_t>(scratch.size());
    const float* sh_mid_ptrs[kHeteroMaxTokens];
    const QuantActBlock32* sh_midq_ptrs[kHeteroMaxTokens];
    const uint8_t* sh_d = run_shared_this_req ? (slab_base + loff.shared_down_off) : nullptr;
    if (run_shared_this_req) {
      for (uint32_t m = 0; m < M; ++m) {
        sh_mid_ptrs[m] = shared_mid_f32.data() + static_cast<size_t>(m) * shared_inter;
        sh_midq_ptrs[m] =
            shared_mid_q14.data() + static_cast<size_t>(m) * sh_mid_q14_stride_blocks;
      }
    }

    while (true) {
      const uint32_t nb = work_cursor.fetch_add(4u, std::memory_order_relaxed);
      if (nb >= nb_h) break;
      const uint32_t nb_end = std::min(nb_h, nb + 4u);

      if (run_shared_this_req) {
        for (uint32_t nb_cur = nb; nb_cur < nb_end; ++nb_cur) {
          dispatch_gemm_sg8_block8(isa, sh_down_dtype, sh_down_gs, sh_down_zp, sh_d, H,
                                   shared_inter, nb_cur, sh_mid_ptrs, sh_midq_ptrs, M,
                                   ws.down_buf.data(), H);
        }
      }

      const uint32_t h0 = nb * 8u;
      const uint32_t h1 = std::min(H, nb_end * 8u);
      for (uint32_t m = 0; m < M; ++m) {
        const size_t row_off = static_cast<size_t>(m) * H;
        const float sh_scale = run_shared_this_req ? shared_gate_scale[m] : 0.0f;
        float* accum_row = ws.tls_out.data();  // reuse scratch[tid] untouched post-sum or local buf
        (void)accum_row;
        float sum_chunk[32];
        const uint32_t span = h1 - h0;
        for (uint32_t j = 0; j < span; ++j) {
          const uint32_t h = h0 + j;
          float sum = scratch[0].tls_out[row_off + h];
          for (uint32_t t = 1; t < T; ++t) {
            sum += scratch[t].tls_out[row_off + h];
          }
          if (run_shared_this_req) {
            sum += sh_scale * ws.down_buf[row_off + h];
          }
          sum_chunk[j] = sum;
        }
        if (req.cpu_out_f32_ptr != nullptr) {
          std::memcpy(req.cpu_out_f32_ptr + row_off + h0, sum_chunk, span * sizeof(float));
        }
        if (req.cpu_out_fp16_ptr != nullptr) {
#if defined(__x86_64__) || defined(_M_X64)
          if (isa != CpuMoeIsa::kScalar) {
            convert_f32_to_fp16_avx2(sum_chunk, req.cpu_out_fp16_ptr + row_off + h0, span);
            continue;
          }
#endif
          for (uint32_t j = 0; j < span; ++j) {
            req.cpu_out_fp16_ptr[row_off + h0 + j] = f32_to_fp16_scalar(sum_chunk[j]);
          }
        }
      }
    }
  }

  ErrorCode execute_request_leader(const HeteroLayerRequest& req,
                                   const CpuMoeConfig& cfg) noexcept {
    if (req.layer_idx >= layers.size() || !layer_loaded_flags ||
        layer_loaded_flags[req.layer_idx].load(std::memory_order_acquire) == 0u) {
      return ErrorCode::INVALID_ARGUMENT;
    }
    if (req.M == 0 || req.M > cfg.max_tokens || req.hidden_size != cfg.hidden_size ||
        req.top_k > cfg.max_top_k) {
      return ErrorCode::INVALID_ARGUMENT;
    }
    if (req.input_act_ptr == nullptr ||
        (req.cpu_out_fp16_ptr == nullptr && req.cpu_out_f32_ptr == nullptr)) {
      return ErrorCode::INVALID_ARGUMENT;
    }
    const auto& loff = layers[req.layer_idx];
    if (req.include_shared_expert && !loff.has_shared) {
      return ErrorCode::INVALID_ARGUMENT;
    }

    const uint32_t M = req.M;
    const uint32_t H = req.hidden_size;
    if (req.input_dtype == HeteroActDType::FP32) {
      std::memcpy(x_f32_stage.data(), req.input_act_ptr,
                  static_cast<size_t>(M) * H * sizeof(float));
    } else {
      const auto* x16 = static_cast<const uint16_t*>(req.input_act_ptr);
      const size_t total_elems = static_cast<size_t>(M) * H;
#if defined(__x86_64__) || defined(_M_X64)
      if (isa != CpuMoeIsa::kScalar) {
        convert_fp16_to_f32_avx2(x16, x_f32_stage.data(), total_elems);
      } else
#endif
      {
        for (size_t i = 0; i < total_elems; ++i) {
          x_f32_stage[i] = fp16_to_f32_scalar(x16[i]);
        }
      }
    }

#if defined(__x86_64__) || defined(_M_X64)
    if (isa != CpuMoeIsa::kScalar) {
      for (uint32_t m = 0; m < M; ++m) {
        quantize_act_row_q14(x_f32_stage.data() + static_cast<size_t>(m) * H, H,
                             x_q14_stride_blocks,
                             x_q14_stage.data() + static_cast<size_t>(m) * x_q14_stride_blocks);
      }
    }
#endif

    run_shared_this_req = req.include_shared_expert && loff.has_shared;
    if (run_shared_this_req) {
      const uint32_t nb_ish = (shared_inter + 7u) >> 3;
      num_shared_mid_chunks = (nb_ish + 3u) / 4u;
      if (loff.has_shared_scalar) {
        const auto* sh_sc = reinterpret_cast<const float*>(slab_base + loff.shared_scalar_off);
        for (uint32_t m = 0; m < M; ++m) {
          const float* xm = x_f32_stage.data() + static_cast<size_t>(m) * H;
          double dot = 0.0;
          for (uint32_t h = 0; h < H; ++h) {
            dot += static_cast<double>(sh_sc[h]) * static_cast<double>(xm[h]);
          }
          shared_gate_scale[m] = 1.0f / (1.0f + std::exp(-static_cast<float>(dot)));
        }
      } else {
        for (uint32_t m = 0; m < M; ++m) shared_gate_scale[m] = 1.0f;
      }
    } else {
      num_shared_mid_chunks = 0;
    }

    struct Pair {
      uint32_t exp_id;
      uint32_t tok;
      float weight;
    };
    std::array<Pair, kHeteroMaxTokens * kHeteroMaxTopK> pairs{};
    uint32_t n_pairs = 0;
    for (uint32_t m = 0; m < M; ++m) {
      for (uint32_t k = 0; k < req.top_k; ++k) {
        const uint32_t eid = req.active_expert_ids[m * req.top_k + k];
        if (eid >= cfg.num_experts) return ErrorCode::INVALID_ARGUMENT;
        pairs[n_pairs++] = {eid, m, req.expert_weights[m * req.top_k + k]};
      }
    }
    std::sort(pairs.begin(), pairs.begin() + n_pairs, [](const Pair& a, const Pair& b) {
      if (a.exp_id != b.exp_id) return a.exp_id < b.exp_id;
      return a.tok < b.tok;
    });

    uint32_t u_cnt = 0;
    for (uint32_t i = 0; i < n_pairs;) {
      const uint32_t eid = pairs[i].exp_id;
      auto& ut = unique_tasks[u_cnt];
      ut.expert_id = eid;
      ut.count = 0;
      while (i < n_pairs && pairs[i].exp_id == eid) {
        const uint32_t tok = pairs[i].tok;
        float w_sum = 0.0f;
        while (i < n_pairs && pairs[i].exp_id == eid && pairs[i].tok == tok) {
          w_sum += pairs[i].weight;
          ++i;
        }
        ut.tokens[ut.count] = tok;
        ut.weights[ut.count] = w_sum;
        ++ut.count;
      }
      ++u_cnt;
    }
    num_unique_tasks = u_cnt;
    active_req = &req;

    const uint32_t T = static_cast<uint32_t>(scratch.size());
    run_phase_on_team(T, 1u);

#if defined(__x86_64__) || defined(_M_X64)
    if (run_shared_this_req && isa != CpuMoeIsa::kScalar) {
      for (uint32_t m = 0; m < M; ++m) {
        quantize_act_row_q14(
            shared_mid_f32.data() + static_cast<size_t>(m) * shared_inter, shared_inter,
            sh_mid_q14_stride_blocks,
            shared_mid_q14.data() + static_cast<size_t>(m) * sh_mid_q14_stride_blocks);
      }
    }
#endif

    run_phase_on_team(T, 2u);
    active_req = nullptr;
    return ErrorCode::OK;
  }

  void helper_worker_loop(uint32_t tid, uint32_t cpu_id, bool do_pin) noexcept {
    pin_current_worker_thread(cpu_id, do_pin);
    uint64_t last_seen_step = 0;

    while (!stop_helpers.load(std::memory_order_acquire)) {
      uint64_t cur = team_phase_gen.load(std::memory_order_acquire);
      for (uint32_t sp = 0; (cur >> 2) == last_seen_step && sp < kHeteroDefaultSpinIters; ++sp) {
        if (stop_helpers.load(std::memory_order_acquire)) return;
        hetero_cpu_pause();
        cur = team_phase_gen.load(std::memory_order_acquire);
      }

      if ((cur >> 2) == last_seen_step) {
        std::unique_lock<std::mutex> lk(team_mu);
        parked_team_workers.fetch_add(1u, std::memory_order_seq_cst);
        while (!stop_helpers.load(std::memory_order_seq_cst) &&
               (team_phase_gen.load(std::memory_order_seq_cst) >> 2) == last_seen_step) {
          team_cv.wait(lk);
        }
        parked_team_workers.fetch_sub(1u, std::memory_order_seq_cst);
        if (stop_helpers.load(std::memory_order_acquire)) return;
        cur = team_phase_gen.load(std::memory_order_acquire);
      }

      last_seen_step = (cur >> 2);
      const uint32_t phase_kind = static_cast<uint32_t>(cur & 3ULL);
      execute_team_phase(tid, phase_kind);
      team_done_count.fetch_add(1u, std::memory_order_release);
    }
  }

  void sync_leader_loop(const CpuMoeConfig& cfg, uint32_t cpu_id, bool do_pin) noexcept {
    pin_current_worker_thread(cpu_id, do_pin);
    uint64_t next_gen = 1ULL;
    while (true) {
      uint64_t cur = sync_submit_gen.load(std::memory_order_acquire);
      for (uint32_t sp = 0; cur < next_gen && sp < kHeteroDefaultSpinIters; ++sp) {
        if (stop_leader.load(std::memory_order_acquire)) break;
        hetero_cpu_pause();
        cur = sync_submit_gen.load(std::memory_order_acquire);
      }
      if (cur < next_gen) {
        std::unique_lock<std::mutex> lk(sync_leader_mu);
        parked_sync_leader.fetch_add(1u, std::memory_order_seq_cst);
        while (!stop_leader.load(std::memory_order_seq_cst) &&
               sync_submit_gen.load(std::memory_order_seq_cst) < next_gen) {
          sync_leader_cv.wait(lk);
        }
        parked_sync_leader.fetch_sub(1u, std::memory_order_seq_cst);
        // Exit ONLY if no request `next_gen` was submitted before `stop_leader` became true!
        if (sync_submit_gen.load(std::memory_order_seq_cst) < next_gen) {
          return;
        }
      }
      sync_result_code = execute_request_leader(*sync_req_ptr, cfg);
      {
        std::lock_guard<std::mutex> lk(sync_leader_mu);
        sync_done_gen.store(next_gen, std::memory_order_seq_cst);
      }
      sync_done_cv.notify_all();
      ++next_gen;
    }
  }

  void mailbox_leader_loop(const CpuMoeConfig& cfg, uint32_t cpu_id, bool do_pin) noexcept {
    pin_current_worker_thread(cpu_id, do_pin);
    uint64_t next_epoch = 1ULL;
    while (!stop_leader.load(std::memory_order_acquire)) {
      if (!mailbox->consumer_wait_ready(next_epoch)) {
        break;
      }
      auto& slot = mailbox->slot_for_epoch(next_epoch);
      const ErrorCode ec = execute_request_leader(slot.request, cfg);
      mailbox->consumer_complete_epoch(next_epoch, ec);
      if (ec != ErrorCode::OK) {
        mailbox->request_abort(ec);
        break;
      }
      ++next_epoch;
    }
  }

  ArcjetDType gate_up_dtype = ArcjetDType::W4_XE;
  ArcjetDType down_dtype = ArcjetDType::W4_XE;
  uint16_t gate_up_gs = 32;
  uint16_t down_gs = 32;
  bool gate_up_zp = false;
  bool down_zp = false;

  ArcjetDType sh_gate_up_dtype = ArcjetDType::W4_XE;
  ArcjetDType sh_down_dtype = ArcjetDType::W4_XE;
  uint16_t sh_gate_up_gs = 32;
  uint16_t sh_down_gs = 32;
  bool sh_gate_up_zp = false;
  bool sh_down_zp = false;
};

CpuMoeWorker::CpuMoeWorker() noexcept = default;
CpuMoeWorker::~CpuMoeWorker() noexcept { shutdown(); }

Result<void> CpuMoeWorker::init(const CpuMoeConfig& cfg, HeteroSyncMailbox* mailbox) {
  shutdown();
  if (cfg.num_layers == 0 || cfg.num_experts == 0 || cfg.max_tokens == 0 ||
      cfg.max_tokens > kHeteroMaxTokens || cfg.max_top_k == 0 ||
      cfg.max_top_k > kHeteroMaxTopK) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "CpuMoeWorker::init: invalid layer/expert/token limits");
  }
  if (!cpu_supports_moe_isa(cfg.isa)) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             std::string("CpuMoeWorker::init: requested ISA not supported: ") +
                                 cpu_moe_isa_name(cfg.isa));
  }
  const CpuMoeIsa resolved_isa =
      (cfg.isa == CpuMoeIsa::kAuto) ? detect_best_cpu_moe_isa() : cfg.isa;

  const uint32_t resolved_gpu_inter =
      (cfg.gpu_intermediate_size == 0u)
          ? recommended_gpu_intermediate_size(cfg.down_dtype, cfg.total_intermediate_size,
                                              cfg.down_group_size)
          : cfg.gpu_intermediate_size;

  auto vr = validate_split_geometry(cfg.gate_up_dtype, cfg.gate_up_group_size, cfg.down_dtype,
                                    cfg.down_group_size, cfg.hidden_size,
                                    cfg.total_intermediate_size, resolved_gpu_inter);
  if (!vr.ok()) return vr;

  const uint32_t I_cpu = cfg.total_intermediate_size - resolved_gpu_inter;
  uint64_t g_exp_b = 0;
  uint64_t d_exp_b = 0;
  if (!compute_xe_mat_bytes(cfg.gate_up_dtype, I_cpu, cfg.hidden_size, cfg.gate_up_group_size,
                            cfg.gate_up_has_zero_point, &g_exp_b) ||
      !compute_xe_mat_bytes(cfg.down_dtype, cfg.hidden_size, I_cpu, cfg.down_group_size,
                            cfg.down_has_zero_point, &d_exp_b)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "CpuMoeWorker::init: failed computing CPU slice matrix bytes");
  }

  uint64_t sh_gu_b = 0;
  uint64_t sh_dn_b = 0;
  uint64_t sh_scalar_b = 0;
  uint64_t per_layer_shared = 0;
  if (cfg.has_shared_expert) {
    if (cfg.shared_intermediate_size == 0 || (cfg.shared_intermediate_size % 32u) != 0u) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "CpuMoeWorker::init: invalid shared_intermediate_size");
    }
    if (!compute_xe_mat_bytes(cfg.shared_gate_up_dtype, cfg.shared_intermediate_size,
                              cfg.hidden_size, cfg.shared_gate_up_group_size,
                              cfg.shared_gate_up_has_zero_point, &sh_gu_b) ||
        !compute_xe_mat_bytes(cfg.shared_down_dtype, cfg.hidden_size, cfg.shared_intermediate_size,
                              cfg.shared_down_group_size, cfg.shared_down_has_zero_point,
                              &sh_dn_b)) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "CpuMoeWorker::init: unsupported shared expert dtype/geometry");
    }
    uint64_t raw_sh_scalar = 0;
    uint64_t two_sh_gu = 0;
    if (mul_u64_overflow(static_cast<uint64_t>(cfg.hidden_size), sizeof(float), &raw_sh_scalar) ||
        !align_up_u64_checked(raw_sh_scalar, 64ULL, &sh_scalar_b) ||
        !align_up_u64_checked(sh_gu_b, 64ULL, &sh_gu_b) ||
        !align_up_u64_checked(sh_dn_b, 64ULL, &sh_dn_b) ||
        mul_u64_overflow(2ULL, sh_gu_b, &two_sh_gu) ||
        add_u64_overflow(sh_scalar_b, two_sh_gu, &per_layer_shared) ||
        add_u64_overflow(per_layer_shared, sh_dn_b, &per_layer_shared)) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "CpuMoeWorker::init: shared expert byte size overflow");
    }
  }

  uint64_t per_exp_routed = 0;
  uint64_t raw_layer_routed = 0;
  uint64_t per_layer_routed = 0;
  if (add_u64_overflow(g_exp_b, g_exp_b, &per_exp_routed) ||
      add_u64_overflow(per_exp_routed, d_exp_b, &per_exp_routed) ||
      mul_u64_overflow(cfg.num_experts, per_exp_routed, &raw_layer_routed) ||
      !align_up_u64_checked(raw_layer_routed, 64ULL, &per_layer_routed)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "CpuMoeWorker::init: routed expert byte size overflow");
  }
  uint64_t raw_layer_tot = 0;
  uint64_t per_layer_aligned = 0;
  uint64_t total_slab_u64 = 0;
  if (add_u64_overflow(per_layer_routed, per_layer_shared, &raw_layer_tot) ||
      !align_up_u64_checked(raw_layer_tot, 64ULL, &per_layer_aligned) ||
      mul_u64_overflow(per_layer_aligned, cfg.num_layers, &total_slab_u64) ||
      total_slab_u64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "CpuMoeWorker::init: THP slab byte size overflow");
  }
  const size_t total_slab_bytes = static_cast<size_t>(total_slab_u64);

  auto sr = weight_slab_.allocate(total_slab_bytes, cfg.min_host_headroom_bytes,
                                  cfg.simulated_mem_available_bytes);
  if (!sr.ok()) return sr;

  auto pcores = discover_host_pcore_cpus(kCpuMoeDefaultMaxPCores);
  if (pcores.empty()) pcores.push_back(0u);
  const uint32_t req_threads =
      (cfg.num_threads > 0) ? std::min<uint32_t>(cfg.num_threads, kCpuMoeDefaultMaxPCores)
                            : static_cast<uint32_t>(pcores.size());
  const uint32_t n_threads = std::max(1u, std::min<uint32_t>(req_threads,
                                                             static_cast<uint32_t>(pcores.size())));

  CpuMoeConfig resolved_cfg = cfg;
  resolved_cfg.gpu_intermediate_size = resolved_gpu_inter;
  pinned_cpus_.assign(pcores.begin(), pcores.begin() + n_threads);
  cfg_ = resolved_cfg;
  gpu_inter_ = resolved_gpu_inter;
  cpu_inter_ = I_cpu;
  num_threads_ = n_threads;
  active_isa_ = resolved_isa;

  try {
    if (!impl_) {
      impl_ = std::make_unique<Impl>();
    }
    impl_->reset_for_init();
    impl_->mailbox = mailbox;
    impl_->isa = resolved_isa;
    impl_->cpu_inter = I_cpu;
    impl_->shared_inter = cfg.has_shared_expert ? cfg.shared_intermediate_size : 0u;
    impl_->x_q14_stride_blocks = std::max(
        compute_padded_kb32(cfg.gate_up_dtype, cfg.hidden_size, cfg.gate_up_group_size),
        cfg.has_shared_expert
            ? compute_padded_kb32(cfg.shared_gate_up_dtype, cfg.hidden_size,
                                  cfg.shared_gate_up_group_size)
            : 0u);
    impl_->mid_q14_stride_blocks =
        compute_padded_kb32(cfg.down_dtype, I_cpu, cfg.down_group_size);
    impl_->sh_mid_q14_stride_blocks =
        cfg.has_shared_expert
            ? compute_padded_kb32(cfg.shared_down_dtype, cfg.shared_intermediate_size,
                                  cfg.shared_down_group_size)
            : 0u;
    impl_->cpu_gate_exp_bytes = g_exp_b;
    impl_->cpu_up_exp_bytes = g_exp_b;
    impl_->cpu_down_exp_bytes = d_exp_b;
    impl_->sh_gate_bytes = sh_gu_b;
    impl_->sh_up_bytes = sh_gu_b;
    impl_->sh_down_bytes = sh_dn_b;
    impl_->gate_up_dtype = cfg.gate_up_dtype;
    impl_->down_dtype = cfg.down_dtype;
    impl_->gate_up_gs = (cfg.gate_up_group_size == 0) ? 32u : cfg.gate_up_group_size;
    impl_->down_gs = (cfg.down_group_size == 0) ? 32u : cfg.down_group_size;
    impl_->gate_up_zp = cfg.gate_up_has_zero_point;
    impl_->down_zp = cfg.down_has_zero_point;
    impl_->sh_gate_up_dtype = cfg.shared_gate_up_dtype;
    impl_->sh_down_dtype = cfg.shared_down_dtype;
    impl_->sh_gate_up_gs =
        (cfg.shared_gate_up_group_size == 0) ? 32u : cfg.shared_gate_up_group_size;
    impl_->sh_down_gs = (cfg.shared_down_group_size == 0) ? 32u : cfg.shared_down_group_size;
    impl_->sh_gate_up_zp = cfg.shared_gate_up_has_zero_point;
    impl_->sh_down_zp = cfg.shared_down_has_zero_point;
    impl_->slab_base = weight_slab_.data();
    impl_->layers.assign(cfg.num_layers, Impl::LayerSliceOffsets{});
    impl_->layer_loaded_flags = std::make_unique<std::atomic<uint8_t>[]>(cfg.num_layers);

    for (uint32_t l = 0; l < cfg.num_layers; ++l) {
      const size_t base = static_cast<size_t>(static_cast<uint64_t>(l) * per_layer_aligned);
      impl_->layers[l].routed_gate_off = base;
      impl_->layers[l].routed_up_off =
          base + static_cast<size_t>(static_cast<uint64_t>(cfg.num_experts) * g_exp_b);
      impl_->layers[l].routed_down_off =
          base + static_cast<size_t>(static_cast<uint64_t>(cfg.num_experts) * 2ULL * g_exp_b);
      if (cfg.has_shared_expert) {
        const size_t sh_base = base + static_cast<size_t>(per_layer_routed);
        impl_->layers[l].shared_scalar_off = sh_base;
        impl_->layers[l].shared_gate_off = sh_base + static_cast<size_t>(sh_scalar_b);
        impl_->layers[l].shared_up_off =
            impl_->layers[l].shared_gate_off + static_cast<size_t>(sh_gu_b);
        impl_->layers[l].shared_down_off =
            impl_->layers[l].shared_up_off + static_cast<size_t>(sh_gu_b);
      }
      impl_->layers[l].loaded = false;
      impl_->layer_loaded_flags[l].store(0u, std::memory_order_relaxed);
    }

    impl_->x_f32_stage.assign(static_cast<size_t>(kHeteroMaxTokens) * cfg.hidden_size, 0.0f);
    impl_->x_q14_stage.assign(
        static_cast<size_t>(kHeteroMaxTokens) * impl_->x_q14_stride_blocks, QuantActBlock32{});
    if (cfg.has_shared_expert) {
      impl_->shared_mid_f32.assign(
          static_cast<size_t>(kHeteroMaxTokens) * cfg.shared_intermediate_size, 0.0f);
      impl_->shared_up_stage.assign(
          static_cast<size_t>(kHeteroMaxTokens) * cfg.shared_intermediate_size, 0.0f);
      impl_->shared_mid_q14.assign(
          static_cast<size_t>(kHeteroMaxTokens) * impl_->sh_mid_q14_stride_blocks,
          QuantActBlock32{});
    }

    impl_->scratch.resize(n_threads);
    for (uint32_t t = 0; t < n_threads; ++t) {
      impl_->scratch[t].gate_buf.assign(static_cast<size_t>(kHeteroMaxTokens) * I_cpu, 0.0f);
      impl_->scratch[t].up_buf.assign(static_cast<size_t>(kHeteroMaxTokens) * I_cpu, 0.0f);
      impl_->scratch[t].down_buf.assign(static_cast<size_t>(kHeteroMaxTokens) * cfg.hidden_size,
                                        0.0f);
      impl_->scratch[t].tls_out.assign(static_cast<size_t>(kHeteroMaxTokens) * cfg.hidden_size,
                                       0.0f);
      impl_->scratch[t].mid_q14.assign(
          static_cast<size_t>(kHeteroMaxTokens) * impl_->mid_q14_stride_blocks, QuantActBlock32{});
    }
  } catch (const std::bad_alloc&) {
    weight_slab_.release();
    return Result<void>::Err(ErrorCode::OUT_OF_MEMORY,
                             "CpuMoeWorker::init: scratch allocation failed");
  }

  impl_->helper_threads.reserve(n_threads > 1u ? (n_threads - 1u) : 0u);
  for (uint32_t t = 1; t < n_threads; ++t) {
    const uint32_t cid = pinned_cpus_[t];
    impl_->helper_threads.emplace_back([impl = impl_.get(), t, cid]() {
      impl->helper_worker_loop(t, cid, true);
    });
  }
  const uint32_t cid0 = pinned_cpus_[0];
  if (mailbox != nullptr) {
    impl_->leader_thread = std::thread([impl = impl_.get(), cfg_copy = cfg_, cid0]() {
      impl->mailbox_leader_loop(cfg_copy, cid0, true);
    });
  } else {
    impl_->leader_thread = std::thread([impl = impl_.get(), cfg_copy = cfg_, cid0]() {
      impl->sync_leader_loop(cfg_copy, cid0, true);
    });
  }

  impl_->pool_ready.store(true, std::memory_order_release);
  initialized_.store(true, std::memory_order_release);
  return Result<void>::Ok();
}

Result<void> CpuMoeWorker::load_layer_from_packed(uint32_t layer_idx,
                                                  const PackedExpertTripletView& routed,
                                                  const PackedSharedExpertView* shared) {
  if (!is_initialized() || !impl_) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "CpuMoeWorker not initialized");
  }
  if (layer_idx >= cfg_.num_layers) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "layer_idx out of range");
  }
  if (routed.num_experts != cfg_.num_experts || routed.hidden_size != cfg_.hidden_size ||
      routed.total_intermediate_size != cfg_.total_intermediate_size ||
      routed.gate_up_dtype != cfg_.gate_up_dtype || routed.down_dtype != cfg_.down_dtype ||
      routed.gate_up_has_zero_point != cfg_.gate_up_has_zero_point ||
      routed.down_has_zero_point != cfg_.down_has_zero_point) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "PackedExpertTripletView does not match CpuMoeConfig");
  }
  if ((cfg_.gate_up_dtype == ArcjetDType::W4_XE &&
       routed.gate_up_group_size != cfg_.gate_up_group_size) ||
      (cfg_.down_dtype == ArcjetDType::W4_XE &&
       routed.down_group_size != cfg_.down_group_size)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "PackedExpertTripletView W4_XE group_size mismatch");
  }
  if (!routed.gate_data || !routed.up_data || !routed.down_data) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "Null expert tensor pointer");
  }

  uint64_t src_gu_bytes = 0;
  uint64_t src_dn_bytes = 0;
  if (!compute_xe_mat_bytes(routed.gate_up_dtype, cfg_.total_intermediate_size, cfg_.hidden_size,
                            routed.gate_up_group_size, routed.gate_up_has_zero_point,
                            &src_gu_bytes) ||
      !compute_xe_mat_bytes(routed.down_dtype, cfg_.hidden_size, cfg_.total_intermediate_size,
                            routed.down_group_size, routed.down_has_zero_point, &src_dn_bytes)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "CpuMoeWorker::load_layer_from_packed: invalid routed matrix bytes");
  }

  uint64_t gate_stride = 0;
  uint64_t up_stride = 0;
  uint64_t down_stride = 0;
  if (!validate_expert_stride_span(cfg_.num_experts, src_gu_bytes, routed.gate_expert_stride_bytes,
                                   &gate_stride) ||
      !validate_expert_stride_span(cfg_.num_experts, src_gu_bytes, routed.up_expert_stride_bytes,
                                   &up_stride) ||
      !validate_expert_stride_span(cfg_.num_experts, src_dn_bytes, routed.down_expert_stride_bytes,
                                   &down_stride)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "CpuMoeWorker::load_layer_from_packed: invalid expert_stride_bytes");
  }

  auto& loff = impl_->layers[layer_idx];
  const uint64_t routed_dn_span =
      static_cast<uint64_t>(cfg_.num_experts) * impl_->cpu_down_exp_bytes;
  if (loff.routed_down_off + routed_dn_span > weight_slab_.size()) {
    return Result<void>::Err(ErrorCode::INTERNAL_ERROR,
                             "CpuMoeWorker::load_layer_from_packed: routed THP slab bounds error");
  }

  loff.loaded = false;
  impl_->layer_loaded_flags[layer_idx].store(0u, std::memory_order_release);

  uint8_t* dst_g = weight_slab_.data() + loff.routed_gate_off;
  uint8_t* dst_u = weight_slab_.data() + loff.routed_up_off;
  uint8_t* dst_d = weight_slab_.data() + loff.routed_down_off;

  const auto* src_g = static_cast<const uint8_t*>(routed.gate_data);
  const auto* src_u = static_cast<const uint8_t*>(routed.up_data);
  const auto* src_d = static_cast<const uint8_t*>(routed.down_data);

  for (uint32_t e = 0; e < cfg_.num_experts; ++e) {
    const size_t e_g_src = static_cast<size_t>(static_cast<uint64_t>(e) * gate_stride);
    const size_t e_u_src = static_cast<size_t>(static_cast<uint64_t>(e) * up_stride);
    const size_t e_d_src = static_cast<size_t>(static_cast<uint64_t>(e) * down_stride);
    const size_t e_g_dst = static_cast<size_t>(static_cast<uint64_t>(e) * impl_->cpu_gate_exp_bytes);
    const size_t e_u_dst = static_cast<size_t>(static_cast<uint64_t>(e) * impl_->cpu_up_exp_bytes);
    const size_t e_d_dst = static_cast<size_t>(static_cast<uint64_t>(e) * impl_->cpu_down_exp_bytes);

    split_row_major_nb_matrix(routed.gate_up_dtype, routed.gate_up_group_size,
                              routed.gate_up_has_zero_point, cfg_.total_intermediate_size,
                              cfg_.gpu_intermediate_size, cfg_.hidden_size,
                              src_g + e_g_src, nullptr, dst_g + e_g_dst);
    split_row_major_nb_matrix(routed.gate_up_dtype, routed.gate_up_group_size,
                              routed.gate_up_has_zero_point, cfg_.total_intermediate_size,
                              cfg_.gpu_intermediate_size, cfg_.hidden_size,
                              src_u + e_u_src, nullptr, dst_u + e_u_dst);
    split_col_major_k_matrix(routed.down_dtype, routed.down_group_size,
                             routed.down_has_zero_point, cfg_.hidden_size,
                             cfg_.total_intermediate_size, cfg_.gpu_intermediate_size,
                             src_d + e_d_src, nullptr, 0,
                             dst_d + e_d_dst, impl_->cpu_down_exp_bytes);
  }

  loff.has_shared = false;
  loff.has_shared_scalar = false;
  if (shared != nullptr) {
    if (!cfg_.has_shared_expert) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "Shared expert weights passed when cfg.has_shared_expert == false");
    }
    if (!shared->gate_data || !shared->up_data || !shared->down_data ||
        shared->hidden_size != cfg_.hidden_size ||
        shared->shared_intermediate_size != cfg_.shared_intermediate_size ||
        shared->gate_up_dtype != cfg_.shared_gate_up_dtype ||
        shared->down_dtype != cfg_.shared_down_dtype ||
        shared->gate_up_has_zero_point != cfg_.shared_gate_up_has_zero_point ||
        shared->down_has_zero_point != cfg_.shared_down_has_zero_point) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "PackedSharedExpertView does not match CpuMoeConfig");
    }
    if ((cfg_.shared_gate_up_dtype == ArcjetDType::W4_XE &&
         shared->gate_up_group_size != cfg_.shared_gate_up_group_size) ||
        (cfg_.shared_down_dtype == ArcjetDType::W4_XE &&
         shared->down_group_size != cfg_.shared_down_group_size)) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "PackedSharedExpertView W4_XE group_size mismatch");
    }
    uint64_t raw_sh_gu = 0;
    uint64_t raw_sh_dn = 0;
    if (!compute_xe_mat_bytes(shared->gate_up_dtype, shared->shared_intermediate_size,
                              shared->hidden_size, shared->gate_up_group_size,
                              shared->gate_up_has_zero_point, &raw_sh_gu) ||
        !compute_xe_mat_bytes(shared->down_dtype, shared->hidden_size,
                              shared->shared_intermediate_size, shared->down_group_size,
                              shared->down_has_zero_point, &raw_sh_dn)) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "CpuMoeWorker::load_layer_from_packed: invalid shared matrix bytes");
    }
    if (raw_sh_gu > impl_->sh_gate_bytes || raw_sh_dn > impl_->sh_down_bytes ||
        loff.shared_down_off + raw_sh_dn > weight_slab_.size()) {
      return Result<void>::Err(ErrorCode::INTERNAL_ERROR,
                               "CpuMoeWorker::load_layer_from_packed: shared THP slab bounds error");
    }
    std::memcpy(weight_slab_.data() + loff.shared_gate_off, shared->gate_data,
                static_cast<size_t>(raw_sh_gu));
    std::memcpy(weight_slab_.data() + loff.shared_up_off, shared->up_data,
                static_cast<size_t>(raw_sh_gu));
    std::memcpy(weight_slab_.data() + loff.shared_down_off, shared->down_data,
                static_cast<size_t>(raw_sh_dn));
    if (shared->gate_scalar_f32 != nullptr) {
      std::memcpy(weight_slab_.data() + loff.shared_scalar_off, shared->gate_scalar_f32,
                  static_cast<size_t>(cfg_.hidden_size) * sizeof(float));
      loff.has_shared_scalar = true;
    }
    loff.has_shared = true;
  }

  loff.loaded = true;
  impl_->layer_loaded_flags[layer_idx].store(1u, std::memory_order_release);
  return Result<void>::Ok();
}

Result<void> CpuMoeWorker::execute_layer_sync(const HeteroLayerRequest& req) noexcept {
  if (!is_initialized() || !impl_) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "CpuMoeWorker not initialized");
  }
  std::lock_guard<std::mutex> lk(impl_->sync_exec_mu);
  if (!impl_->pool_ready.load(std::memory_order_acquire)) {
    return Result<void>::Err(ErrorCode::UNAVAILABLE, "CpuMoeWorker stopped");
  }
  if (impl_->mailbox != nullptr) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "Use HeteroSyncMailbox::publish_layer when mailbox is attached");
  }

  uint64_t gen = 0ULL;
  {
    std::lock_guard<std::mutex> slk(impl_->sync_leader_mu);
    if (!impl_->pool_ready.load(std::memory_order_relaxed) ||
        impl_->stop_leader.load(std::memory_order_relaxed)) {
      return Result<void>::Err(ErrorCode::UNAVAILABLE, "CpuMoeWorker stopped");
    }
    impl_->sync_req_ptr = &req;
    gen = impl_->sync_submit_gen.load(std::memory_order_relaxed) + 1ULL;
    impl_->sync_submit_gen.store(gen, std::memory_order_seq_cst);
  }
  if (impl_->parked_sync_leader.load(std::memory_order_seq_cst) > 0u) {
    impl_->sync_leader_cv.notify_one();
  }

  // Once `gen` was accepted under `sync_leader_mu` before `stop_leader`, `sync_leader_loop` is
  // guaranteed to run `gen` to completion before exiting — we NEVER return early while `&req`
  // or caller stack output buffers are still in use!
  uint32_t spins = 0;
  while (impl_->sync_done_gen.load(std::memory_order_acquire) < gen) {
    if (spins < kHeteroDefaultSpinIters) {
      ++spins;
      hetero_cpu_pause();
    } else {
      std::unique_lock<std::mutex> slk(impl_->sync_leader_mu);
      while (impl_->sync_done_gen.load(std::memory_order_seq_cst) < gen) {
        impl_->sync_done_cv.wait(slk);
      }
      break;
    }
  }
  const ErrorCode ec = impl_->sync_result_code;
  impl_->sync_req_ptr = nullptr;
  if (ec != ErrorCode::OK) {
    return Result<void>::Err(ec, "CpuMoeWorker::execute_layer_sync failed");
  }
  return Result<void>::Ok();
}

void CpuMoeWorker::shutdown() noexcept {
  initialized_.store(false, std::memory_order_release);
  if (impl_) {
    // Stage 1: Signal and join leader thread 0 FIRST while helper threads 1..T-1 remain alive
    // so any in-flight `run_phase_on_team` completes cleanly without spinning forever.
    if (impl_->mailbox != nullptr) {
      impl_->mailbox->request_shutdown();
    }
    {
      std::lock_guard<std::mutex> slk(impl_->sync_leader_mu);
      impl_->pool_ready.store(false, std::memory_order_release);
      impl_->stop_leader.store(true, std::memory_order_seq_cst);
    }
    impl_->sync_leader_cv.notify_all();
    if (impl_->leader_thread.joinable()) {
      impl_->leader_thread.join();
    }

    // Stage 2: Now that leader thread 0 has exited and cannot start new team phases, stop and
    // join all helper threads 1..T-1.
    {
      std::lock_guard<std::mutex> lk(impl_->team_mu);
      impl_->stop_helpers.store(true, std::memory_order_seq_cst);
    }
    impl_->team_cv.notify_all();
    for (auto& th : impl_->helper_threads) {
      if (th.joinable()) th.join();
    }
    impl_->helper_threads.clear();

    // Stage 3: Serialize against any finishing `execute_layer_sync` epilogue before releasing
    // slab memory (keeping `impl_` alive until `~CpuMoeWorker()` so `sync_exec_mu` is never
    // destroyed while another thread touches it).
    std::lock_guard<std::mutex> elk(impl_->sync_exec_mu);
    impl_->layers.clear();
    impl_->layer_loaded_flags.reset();
    impl_->scratch.clear();
    impl_->slab_base = nullptr;
  }
  weight_slab_.release();
  pinned_cpus_.clear();
  num_threads_ = 0;
  gpu_inter_ = 0;
  cpu_inter_ = 0;
}

}  // namespace arcjet::runtime
