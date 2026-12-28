#pragma once

// Extended OpenCL-C-as-C++ multi-subgroup + XMX dpas shim for host unit tests (tests only).
// Executes production `.cl` kernel functions on the host CPU with one std::thread per work-item,
// real work-group `barrier(CLK_LOCAL_MEM_FENCE)` synchronization, and per-subgroup barriers for
// subgroup collectives (`sub_group_reduce_*`, `sub_group_scan_exclusive_add`, `sub_group_broadcast`,
// `sub_group_any`, `intel_sub_group_block_read*`, and Intel Xe XMX `dpas` matrix intrinsics).

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

using uchar = uint8_t;
using ushort = uint16_t;
using uint = uint32_t;
using ulong = uint64_t;

namespace cl_xmx_detail {

inline uint16_t f32_to_f16_rne(float f) noexcept {
  uint32_t x;
  std::memcpy(&x, &f, sizeof(x));
  const uint32_t sign = (x >> 16) & 0x8000u;
  const uint32_t abs_x = x & 0x7FFFFFFFu;
  if (abs_x >= 0x7F800000u) {
    return static_cast<uint16_t>(sign | ((abs_x > 0x7F800000u) ? 0x7E00u : 0x7C00u));
  }
  if (abs_x >= 0x477FE000u) {
    // Check exact rounding boundary near 65504 -> Inf
    const int exp = static_cast<int>((abs_x >> 23) & 0xFFu) - 127 + 15;
    if (exp > 30) return static_cast<uint16_t>(sign | 0x7C00u);
  }
  if (abs_x < 0x33000000u) return static_cast<uint16_t>(sign);
  int exp = static_cast<int>((abs_x >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = (abs_x & 0x007FFFFFu) | 0x00800000u;
  if (exp <= 0) {
    const int shift = 14 - exp;
    if (shift > 24) return static_cast<uint16_t>(sign);
    const uint32_t half_bit = 1u << (shift - 1);
    const uint32_t rem_mask = half_bit - 1u;
    const uint32_t q = mant >> shift;
    const uint32_t rem = mant & ((1u << shift) - 1u);
    const uint32_t round_up = (rem > half_bit || (rem == half_bit && (q & 1u) != 0u)) ? 1u : 0u;
    (void)rem_mask;
    return static_cast<uint16_t>(sign | (q + round_up));
  }
  const uint32_t q = (mant >> 13) & 0x3FFu;
  const uint32_t rem = mant & 0x1FFFu;
  const uint32_t round_up = (rem > 0x1000u || (rem == 0x1000u && (q & 1u) != 0u)) ? 1u : 0u;
  uint32_t h = (static_cast<uint32_t>(exp) << 10) + q + round_up;
  if (h >= 0x7C00u) h = 0x7C00u;
  return static_cast<uint16_t>(sign | h);
}

inline float f16_to_f32_exact(uint16_t h) noexcept {
  const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  uint32_t out = 0;
  if (exp == 0) {
    if (mant == 0) {
      out = sign;
    } else {
      int e = -14;
      uint32_t m = mant;
      while ((m & 0x0400u) == 0u) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31) {
    out = sign | 0x7F800000u | (mant << 13);
  } else {
    out = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &out, sizeof(f));
  return f;
}

}  // namespace cl_xmx_detail

struct half {
  uint16_t bits;
  half() = default;
  half(float f) : bits(cl_xmx_detail::f32_to_f16_rne(f)) {}
  half(double d) : bits(cl_xmx_detail::f32_to_f16_rne(static_cast<float>(d))) {}
  half(int i) : bits(cl_xmx_detail::f32_to_f16_rne(static_cast<float>(i))) {}
  half(uint u) : bits(cl_xmx_detail::f32_to_f16_rne(static_cast<float>(u))) {}
  half(int8_t c) : bits(cl_xmx_detail::f32_to_f16_rne(static_cast<float>(c))) {}
  operator float() const noexcept { return cl_xmx_detail::f16_to_f32_exact(bits); }
};
static_assert(sizeof(half) == 2, "half must be 2 bytes");

struct half2 {
  half x, y;
  half2() = default;
  explicit half2(half s) : x(s), y(s) {}
  half2(half a, half b) : x(a), y(b) {}
};
static_assert(sizeof(half2) == 4, "half2 must be 4 bytes");
inline half2 operator+(half2 a, half2 b) { return {half(float(a.x) + float(b.x)), half(float(a.y) + float(b.y))}; }
inline half2 operator-(half2 a, half2 b) { return {half(float(a.x) - float(b.x)), half(float(a.y) - float(b.y))}; }
inline half2 operator*(half2 a, half2 b) { return {half(float(a.x) * float(b.x)), half(float(a.y) * float(b.y))}; }
inline half2 fma(half2 a, half2 b, half2 c) {
  return {half(std::fma(float(a.x), float(b.x), float(c.x))),
          half(std::fma(float(a.y), float(b.y), float(c.y)))};
}

struct half4 {
  half x, y, z, w;
  half4() = default;
  half4(half a, half b, half c, half d) : x(a), y(b), z(c), w(d) {}
};

struct half8 {
  half s0, s1, s2, s3, s4, s5, s6, s7;
};

struct uchar4 {
  uchar x, y, z, w;
  uchar4() = default;
  uchar4(uchar a, uchar b, uchar c, uchar d) : x(a), y(b), z(c), w(d) {}
};

struct char4 {
  int8_t x, y, z, w;
  char4() = default;
  char4(int8_t a, int8_t b, int8_t c, int8_t d) : x(a), y(b), z(c), w(d) {}
};

struct ushort2 {
  union {
    ushort x;
    ushort s0;
  };
  union {
    ushort y;
    ushort s1;
  };
  ushort2() : x(0), y(0) {}
  explicit ushort2(ushort s) : x(s), y(s) {}
  ushort2(ushort a, ushort b) : x(a), y(b) {}
};

struct uint2 {
  union {
    uint x;
    uint s0;
  };
  union {
    uint y;
    uint s1;
  };
  uint2() : x(0), y(0) {}
  uint2(uint a, uint b) : x(a), y(b) {}
};

struct uint4 {
  union {
    uint x;
    uint s0;
  };
  union {
    uint y;
    uint s1;
  };
  union {
    uint z;
    uint s2;
  };
  union {
    uint w;
    uint s3;
  };
  uint4() : x(0), y(0), z(0), w(0) {}
  explicit uint4(uint s) : x(s), y(s), z(s), w(s) {}
  uint4(uint a, uint b, uint c, uint d) : x(a), y(b), z(c), w(d) {}
};
inline uint4 operator^(uint4 a, uint4 b) { return {a.x ^ b.x, a.y ^ b.y, a.z ^ b.z, a.w ^ b.w}; }

struct int4 {
  int32_t s0, s1, s2, s3;
  int4() = default;
  explicit int4(int32_t s) : s0(s), s1(s), s2(s), s3(s) {}
  int4(int32_t a, int32_t b, int32_t c, int32_t d) : s0(a), s1(b), s2(c), s3(d) {}
};

struct uint8 {
  uint s0, s1, s2, s3, s4, s5, s6, s7;
  uint8() = default;
  explicit uint8(uint s) : s0(s), s1(s), s2(s), s3(s), s4(s), s5(s), s6(s), s7(s) {}
  uint8(uint a0, uint a1, uint a2, uint a3, uint a4, uint a5, uint a6, uint a7)
      : s0(a0), s1(a1), s2(a2), s3(a3), s4(a4), s5(a5), s6(a6), s7(a7) {}
  uint4 lo_vec() const { return {s0, s1, s2, s3}; }
  uint4 hi_vec() const { return {s4, s5, s6, s7}; }
};

struct int8 {
  int32_t s0, s1, s2, s3, s4, s5, s6, s7;
  int8() = default;
  explicit int8(int32_t s) : s0(s), s1(s), s2(s), s3(s), s4(s), s5(s), s6(s), s7(s) {}
  int8(int4 lo, int4 hi)
      : s0(lo.s0), s1(lo.s1), s2(lo.s2), s3(lo.s3), s4(hi.s0), s5(hi.s1), s6(hi.s2), s7(hi.s3) {}
  int8(int32_t a0, int32_t a1, int32_t a2, int32_t a3, int32_t a4, int32_t a5, int32_t a6,
       int32_t a7)
      : s0(a0), s1(a1), s2(a2), s3(a3), s4(a4), s5(a5), s6(a6), s7(a7) {}
};

struct float2 {
  float x, y;
  float2() = default;
  explicit float2(float s) : x(s), y(s) {}
  float2(float a, float b) : x(a), y(b) {}
};
inline float2 operator+(float2 a, float2 b) { return {a.x + b.x, a.y + b.y}; }
inline float2 operator-(float2 a, float2 b) { return {a.x - b.x, a.y - b.y}; }
inline float2 operator*(float2 a, float2 b) { return {a.x * b.x, a.y * b.y}; }
inline float2 operator*(float2 a, float s) { return {a.x * s, a.y * s}; }
inline float2 operator*(float s, float2 a) { return {s * a.x, s * a.y}; }
inline float2& operator*=(float2& a, float2 b) {
  a.x *= b.x;
  a.y *= b.y;
  return a;
}
inline float2 fma(float2 a, float2 b, float2 c) {
  return {std::fma(a.x, b.x, c.x), std::fma(a.y, b.y, c.y)};
}

struct float4 {
  union {
    float x;
    float s0;
  };
  union {
    float y;
    float s1;
  };
  union {
    float z;
    float s2;
  };
  union {
    float w;
    float s3;
  };
  float4() : x(0.0f), y(0.0f), z(0.0f), w(0.0f) {}
  explicit float4(float s) : x(s), y(s), z(s), w(s) {}
  float4(float a, float b, float c, float d) : x(a), y(b), z(c), w(d) {}
};
inline float4 operator+(float4 a, float4 b) { return {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w}; }
inline float4& operator+=(float4& a, float4 b) {
  a.x += b.x;
  a.y += b.y;
  a.z += b.z;
  a.w += b.w;
  return a;
}
inline float4 operator-(float4 a, float4 b) { return {a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w}; }
inline float4 operator*(float4 a, float4 b) { return {a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w}; }
inline float4 operator*(float4 a, float b) { return a * float4(b); }
inline float4 operator*(float a, float4 b) { return float4(a) * b; }
inline float4 operator/(float4 a, float4 b) { return {a.x / b.x, a.y / b.y, a.z / b.z, a.w / b.w}; }
inline float4 fma(float4 a, float4 b, float4 c) {
  return {std::fma(a.x, b.x, c.x), std::fma(a.y, b.y, c.y), std::fma(a.z, b.z, c.z),
          std::fma(a.w, b.w, c.w)};
}
inline float4 fma(float4 a, float b, float4 c) { return fma(a, float4(b), c); }
inline float4 fabs(float4 a) {
  return {std::fabs(a.x), std::fabs(a.y), std::fabs(a.z), std::fabs(a.w)};
}
inline float4 fmax(float4 a, float4 b) {
  return {std::fmax(a.x, b.x), std::fmax(a.y, b.y), std::fmax(a.z, b.z), std::fmax(a.w, b.w)};
}

struct float8 {
  float s0, s1, s2, s3, s4, s5, s6, s7;
  float8() = default;
  explicit float8(float s) : s0(s), s1(s), s2(s), s3(s), s4(s), s5(s), s6(s), s7(s) {}
  float8(float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7)
      : s0(a0), s1(a1), s2(a2), s3(a3), s4(a4), s5(a5), s6(a6), s7(a7) {}
};
inline float8 operator-(float8 a) {
  return {-a.s0, -a.s1, -a.s2, -a.s3, -a.s4, -a.s5, -a.s6, -a.s7};
}
inline float8 operator+(float8 a, float8 b) {
  return {a.s0 + b.s0, a.s1 + b.s1, a.s2 + b.s2, a.s3 + b.s3,
          a.s4 + b.s4, a.s5 + b.s5, a.s6 + b.s6, a.s7 + b.s7};
}
inline float8 operator*(float8 a, float8 b) {
  return {a.s0 * b.s0, a.s1 * b.s1, a.s2 * b.s2, a.s3 * b.s3,
          a.s4 * b.s4, a.s5 * b.s5, a.s6 * b.s6, a.s7 * b.s7};
}
inline float8 operator*(float8 a, float s) { return a * float8(s); }
inline float8 operator/(float8 a, float8 b) {
  return {a.s0 / b.s0, a.s1 / b.s1, a.s2 / b.s2, a.s3 / b.s3,
          a.s4 / b.s4, a.s5 / b.s5, a.s6 / b.s6, a.s7 / b.s7};
}
inline float8 exp(float8 a) {
  return {std::exp(a.s0), std::exp(a.s1), std::exp(a.s2), std::exp(a.s3),
          std::exp(a.s4), std::exp(a.s5), std::exp(a.s6), std::exp(a.s7)};
}
inline float8 fma(float8 a, float8 b, float8 c) {
  return {std::fma(a.s0, b.s0, c.s0), std::fma(a.s1, b.s1, c.s1), std::fma(a.s2, b.s2, c.s2),
          std::fma(a.s3, b.s3, c.s3), std::fma(a.s4, b.s4, c.s4), std::fma(a.s5, b.s5, c.s5),
          std::fma(a.s6, b.s6, c.s6), std::fma(a.s7, b.s7, c.s7)};
}
inline float8 fma(float8 a, float b, float8 c) { return fma(a, float8(b), c); }

using std::exp;
using std::fabs;
using std::fma;
using std::fmax;
using std::fmin;
using std::isnan;
inline float clamp(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline float native_exp2(float x) { return std::exp2(x); }
inline uint popcount(uint x) { return static_cast<uint>(__builtin_popcount(x)); }
inline uint ctz(uint x) { return (x == 0u) ? 32u : static_cast<uint>(__builtin_ctz(x)); }
inline uint min(uint a, uint b) { return a < b ? a : b; }
inline uint max(uint a, uint b) { return a > b ? a : b; }
inline float rsqrt(float x) { return 1.0f / std::sqrt(x); }
inline float powr(float x, float y) { return std::pow(x, y); }
inline float sincos(float x, float* c) {
  *c = std::cos(x);
  return std::sin(x);
}
inline float decode_w4_sw_scale(ushort sw) noexcept {
  return cl_xmx_detail::f16_to_f32_exact(static_cast<uint16_t>((sw & 0x0FFFu) << 3));
}
inline float decode_w4_sw_zero(ushort sw) noexcept {
  return static_cast<float>(sw >> 12);
}
inline void decode_w4_scale_and_zp(ushort sw,
                                   const ushort* p3_ptr,
                                   ulong p3_idx,
                                   uint has_zp,
                                   float* sc_out,
                                   float* zp_out) noexcept {
  if (has_zp == 2u) {
    const float sc = decode_w4_sw_scale(sw);
    *sc_out = sc;
    *zp_out = sc * decode_w4_sw_zero(sw);
  } else {
    const float sc = cl_xmx_detail::f16_to_f32_exact(sw);
    *sc_out = sc;
    *zp_out = (has_zp != 0u) ? cl_xmx_detail::f16_to_f32_exact(p3_ptr[p3_idx]) : 0.0f;
  }
}

// OpenCL bit-casts & conversions
template <typename Dst, typename Src>
inline Dst bit_cast_cl(const Src& s) {
  static_assert(sizeof(Dst) == sizeof(Src), "bit_cast size mismatch");
  Dst d;
  std::memcpy(static_cast<void*>(&d), static_cast<const void*>(&s), sizeof(Dst));
  return d;
}
inline half as_half(ushort u) { return bit_cast_cl<half>(u); }
inline ushort as_ushort(half h) { return bit_cast_cl<ushort>(h); }
inline half2 as_half2(uint u) { return bit_cast_cl<half2>(u); }
inline uint as_uint(float f) { return bit_cast_cl<uint>(f); }
inline uint as_uint(half2 h) { return bit_cast_cl<uint>(h); }
inline uint as_uint(uchar4 v) { return bit_cast_cl<uint>(v); }
inline uint as_uint(char4 v) { return bit_cast_cl<uint>(v); }
inline int32_t as_int(char4 v) { return bit_cast_cl<int32_t>(v); }
inline int32_t as_int(half2 v) { return bit_cast_cl<int32_t>(v); }
inline int32_t as_int(uint v) { return bit_cast_cl<int32_t>(v); }
inline float as_float(uint u) { return bit_cast_cl<float>(u); }
inline float2 as_float2(uint2 u) { return bit_cast_cl<float2>(u); }
inline uchar4 as_uchar4(uint u) { return bit_cast_cl<uchar4>(u); }
inline char4 as_char4(uint u) { return bit_cast_cl<char4>(u); }
inline int4 as_int4(uint4 u) { return bit_cast_cl<int4>(u); }
inline int8 as_int8(uint8 u) { return bit_cast_cl<int8>(u); }
inline uint4 as_uint4(float4 f) { return bit_cast_cl<uint4>(f); }
inline float4 as_float4(uint4 u) { return bit_cast_cl<float4>(u); }
inline uint as_uint(int32_t i) { return bit_cast_cl<uint>(i); }

inline float2 convert_float2(half2 h) { return {static_cast<float>(h.x), static_cast<float>(h.y)}; }
inline float2 convert_float2(uchar4) = delete;
inline float4 convert_float4(half4 h) {
  return {static_cast<float>(h.x), static_cast<float>(h.y), static_cast<float>(h.z),
          static_cast<float>(h.w)};
}
inline float4 convert_float4(uchar4 u) {
  return {static_cast<float>(u.x), static_cast<float>(u.y), static_cast<float>(u.z),
          static_cast<float>(u.w)};
}
inline float8 convert_float8(half8 h) {
  return {static_cast<float>(h.s0), static_cast<float>(h.s1), static_cast<float>(h.s2),
          static_cast<float>(h.s3), static_cast<float>(h.s4), static_cast<float>(h.s5),
          static_cast<float>(h.s6), static_cast<float>(h.s7)};
}
inline float8 convert_float8(int8 v) {
  return {static_cast<float>(v.s0), static_cast<float>(v.s1), static_cast<float>(v.s2),
          static_cast<float>(v.s3), static_cast<float>(v.s4), static_cast<float>(v.s5),
          static_cast<float>(v.s6), static_cast<float>(v.s7)};
}
inline int8_t sat_rte_i8(float x) {
  const float r = std::rint(x);
  if (r <= -128.0f) return -128;
  if (r >= 127.0f) return 127;
  return static_cast<int8_t>(r);
}
inline char4 convert_char4_sat_rte(float4 v) {
  return {sat_rte_i8(v.x), sat_rte_i8(v.y), sat_rte_i8(v.z), sat_rte_i8(v.w)};
}

// Vector load/store helpers
inline float2 vload2(size_t off, const float* p) { return {p[off * 2], p[off * 2 + 1]}; }
inline uchar4 vload2_u8_dummy() { return {}; }
struct uchar2 {
  uchar x, y;
};
inline uchar2 vload2(size_t off, const uchar* p) { return {p[off * 2], p[off * 2 + 1]}; }
inline void vstore2(uchar2 v, size_t off, uchar* p) {
  p[off * 2] = v.x;
  p[off * 2 + 1] = v.y;
}
inline uchar sat_rte_u8(float x) {
  const float r = std::rint(x);
  if (r <= 0.0f) return 0u;
  if (r >= 255.0f) return 255u;
  return static_cast<uchar>(r);
}
inline uchar2 convert_uchar2_sat_rte(float2 v) { return {sat_rte_u8(v.x), sat_rte_u8(v.y)}; }
inline float2 convert_float2(uchar2 u) { return {static_cast<float>(u.x), static_cast<float>(u.y)}; }
inline void vstore2(float2 v, size_t off, float* p) {
  p[off * 2] = v.x;
  p[off * 2 + 1] = v.y;
}
inline float4 vload4(size_t off, const float* p) {
  return {p[off * 4], p[off * 4 + 1], p[off * 4 + 2], p[off * 4 + 3]};
}
inline half4 vload4(size_t off, const half* p) {
  return {p[off * 4], p[off * 4 + 1], p[off * 4 + 2], p[off * 4 + 3]};
}
inline uchar4 vload4(size_t off, const uchar* p) {
  return {p[off * 4], p[off * 4 + 1], p[off * 4 + 2], p[off * 4 + 3]};
}
inline void vstore4(float4 v, size_t off, float* p) {
  p[off * 4] = v.x;
  p[off * 4 + 1] = v.y;
  p[off * 4 + 2] = v.z;
  p[off * 4 + 3] = v.w;
}
inline void vstore4(half4 v, size_t off, half* p) {
  p[off * 4] = v.x;
  p[off * 4 + 1] = v.y;
  p[off * 4 + 2] = v.z;
  p[off * 4 + 3] = v.w;
}
inline void vstore4(uchar4 v, size_t off, uchar* p) {
  p[off * 4] = v.x;
  p[off * 4 + 1] = v.y;
  p[off * 4 + 2] = v.z;
  p[off * 4 + 3] = v.w;
}
inline half2 vload2(size_t off, const half* p) { return {p[off * 2], p[off * 2 + 1]}; }
inline void vstore2(half2 v, size_t off, half* p) {
  p[off * 2] = v.x;
  p[off * 2 + 1] = v.y;
}
inline float8 vload8(size_t off, const float* p) {
  const float* q = p + off * 8;
  return {q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7]};
}
inline half8 vload8(size_t off, const half* p) {
  const half* q = p + off * 8;
  return {q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7]};
}
inline uint8 vload8(size_t off, const uint* p) {
  const uint* q = p + off * 8;
  return {q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7]};
}

// Atomics (used by radix histogram & MoE sort)
inline uint atomic_inc(volatile uint* p) {
  std::atomic_ref<uint> ref(*const_cast<uint*>(p));
  return ref.fetch_add(1u, std::memory_order_relaxed);
}

#define __kernel
#define __global
#define __local static
#define __constant static const
#define __restrict__
#define intel_reqd_sub_group_size(x)
#define CLK_LOCAL_MEM_FENCE 1
#define CLK_GLOBAL_MEM_FENCE 2

namespace cl_xmx {

constexpr uint kMaxSubgroups = 64;
constexpr uint kMaxSgSize = 16;

class Barrier {
 public:
  explicit Barrier(uint n = 1) : n_(n), count_(0), gen_(0) {}
  void reset(uint n) {
    n_ = n;
    count_.store(0u, std::memory_order_relaxed);
    gen_.store(0u, std::memory_order_relaxed);
  }
  void wait() {
    const uint gen = gen_.load(std::memory_order_acquire);
    const uint c = count_.fetch_add(1u, std::memory_order_acq_rel) + 1u;
    if (c == n_) {
      count_.store(0u, std::memory_order_relaxed);
      gen_.fetch_add(1u, std::memory_order_release);
      gen_.notify_all();
    } else {
      while (gen_.load(std::memory_order_acquire) == gen) {
        gen_.wait(gen, std::memory_order_acquire);
      }
    }
  }

 private:
  uint n_ = 1;
  std::atomic<uint> count_{0};
  std::atomic<uint> gen_{0};
};

struct SgSlot {
  double f64 = 0.0;
  uint64_t u64 = 0;
  int32_t vec_i32[8]{};
};

struct WgState {
  uint gx = 1, gy = 1, gz = 1;
  uint lsz = 1, sg_sz = 16;
  Barrier wg_barrier;
  Barrier sg_barriers[kMaxSubgroups];
  SgSlot slots[kMaxSubgroups][kMaxSgSize];
};

inline WgState* g_wg = nullptr;
inline thread_local uint tl_wg_x = 0;
inline thread_local uint tl_wg_y = 0;
inline thread_local uint tl_wg_z = 0;
inline thread_local uint tl_lid = 0;

template <typename F>
void launch_nd3(uint gx, uint gy, uint gz, uint lsz, uint sg_sz, F&& body) {
  if (gx == 0u || gy == 0u || gz == 0u || lsz == 0u) return;
  WgState state;
  state.gx = gx;
  state.gy = gy;
  state.gz = gz;
  state.lsz = lsz;
  state.sg_sz = sg_sz;
  const uint num_sgs = lsz / sg_sz;
  state.wg_barrier.reset(lsz);
  for (uint s = 0; s < num_sgs; ++s) state.sg_barriers[s].reset(sg_sz);
  g_wg = &state;

  Barrier step_sync(lsz);
  std::vector<std::thread> threads;
  threads.reserve(lsz);
  for (uint lid = 0; lid < lsz; ++lid) {
    threads.emplace_back([&, lid] {
      tl_lid = lid;
      for (uint wz = 0; wz < gz; ++wz) {
        for (uint wy = 0; wy < gy; ++wy) {
          for (uint wx = 0; wx < gx; ++wx) {
            tl_wg_x = wx;
            tl_wg_y = wy;
            tl_wg_z = wz;
            step_sync.wait();
            body();
            step_sync.wait();
          }
        }
      }
    });
  }
  for (auto& t : threads) t.join();
  g_wg = nullptr;
}

template <typename F>
void launch_nd(uint gx, uint gy, uint lsz, uint sg_sz, F&& body) {
  launch_nd3(gx, gy, 1u, lsz, sg_sz, std::forward<F>(body));
}

}  // namespace cl_xmx

inline uint get_group_id(int dim) {
  if (dim == 0) return cl_xmx::tl_wg_x;
  if (dim == 1) return cl_xmx::tl_wg_y;
  return cl_xmx::tl_wg_z;
}
inline uint get_num_groups(int dim) {
  if (dim == 0) return cl_xmx::g_wg->gx;
  if (dim == 1) return cl_xmx::g_wg->gy;
  return cl_xmx::g_wg->gz;
}
inline uint get_local_id(int) { return cl_xmx::tl_lid; }
inline uint get_local_size(int) { return cl_xmx::g_wg->lsz; }
inline uint get_global_id(int dim) {
  return (dim == 0) ? (cl_xmx::tl_wg_x * cl_xmx::g_wg->lsz + cl_xmx::tl_lid) : cl_xmx::tl_wg_y;
}
inline uint get_sub_group_id() { return cl_xmx::tl_lid / cl_xmx::g_wg->sg_sz; }
inline uint get_sub_group_local_id() { return cl_xmx::tl_lid % cl_xmx::g_wg->sg_sz; }
inline uint get_num_sub_groups() { return cl_xmx::g_wg->lsz / cl_xmx::g_wg->sg_sz; }

inline void barrier(int) { cl_xmx::g_wg->wg_barrier.wait(); }
inline void sub_group_barrier(int) { cl_xmx::g_wg->sg_barriers[get_sub_group_id()].wait(); }

inline float sub_group_reduce_add(float v) {
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint n = cl_xmx::g_wg->sg_sz;
  cl_xmx::g_wg->slots[sg][lane].f64 = v;
  cl_xmx::g_wg->sg_barriers[sg].wait();
  float acc = 0.0f;
  for (uint i = 0; i < n; ++i) acc += static_cast<float>(cl_xmx::g_wg->slots[sg][i].f64);
  cl_xmx::g_wg->sg_barriers[sg].wait();
  return acc;
}

inline uint sub_group_reduce_add(uint v) {
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint n = cl_xmx::g_wg->sg_sz;
  cl_xmx::g_wg->slots[sg][lane].u64 = v;
  cl_xmx::g_wg->sg_barriers[sg].wait();
  uint acc = 0u;
  for (uint i = 0; i < n; ++i) acc += static_cast<uint>(cl_xmx::g_wg->slots[sg][i].u64);
  cl_xmx::g_wg->sg_barriers[sg].wait();
  return acc;
}

inline float sub_group_reduce_max(float v) {
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint n = cl_xmx::g_wg->sg_sz;
  cl_xmx::g_wg->slots[sg][lane].f64 = v;
  cl_xmx::g_wg->sg_barriers[sg].wait();
  float mx = static_cast<float>(cl_xmx::g_wg->slots[sg][0].f64);
  for (uint i = 1; i < n; ++i) mx = std::fmax(mx, static_cast<float>(cl_xmx::g_wg->slots[sg][i].f64));
  cl_xmx::g_wg->sg_barriers[sg].wait();
  return mx;
}

inline uint sub_group_reduce_max(uint v) {
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint n = cl_xmx::g_wg->sg_sz;
  cl_xmx::g_wg->slots[sg][lane].u64 = v;
  cl_xmx::g_wg->sg_barriers[sg].wait();
  uint mx = 0u;
  for (uint i = 0; i < n; ++i) mx = std::max(mx, static_cast<uint>(cl_xmx::g_wg->slots[sg][i].u64));
  cl_xmx::g_wg->sg_barriers[sg].wait();
  return mx;
}

inline uint sub_group_reduce_min(uint v) {
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint n = cl_xmx::g_wg->sg_sz;
  cl_xmx::g_wg->slots[sg][lane].u64 = v;
  cl_xmx::g_wg->sg_barriers[sg].wait();
  uint mn = 0xFFFFFFFFu;
  for (uint i = 0; i < n; ++i) mn = std::min(mn, static_cast<uint>(cl_xmx::g_wg->slots[sg][i].u64));
  cl_xmx::g_wg->sg_barriers[sg].wait();
  return mn;
}

inline float sub_group_reduce_min(float v) {
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint n = cl_xmx::g_wg->sg_sz;
  cl_xmx::g_wg->slots[sg][lane].f64 = v;
  cl_xmx::g_wg->sg_barriers[sg].wait();
  float mn = static_cast<float>(cl_xmx::g_wg->slots[sg][0].f64);
  for (uint i = 1; i < n; ++i) mn = std::fmin(mn, static_cast<float>(cl_xmx::g_wg->slots[sg][i].f64));
  cl_xmx::g_wg->sg_barriers[sg].wait();
  return mn;
}

inline uint sub_group_scan_exclusive_add(uint v) {
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  cl_xmx::g_wg->slots[sg][lane].u64 = v;
  cl_xmx::g_wg->sg_barriers[sg].wait();
  uint acc = 0u;
  for (uint i = 0; i < lane; ++i) acc += static_cast<uint>(cl_xmx::g_wg->slots[sg][i].u64);
  cl_xmx::g_wg->sg_barriers[sg].wait();
  return acc;
}

inline float sub_group_scan_inclusive_add(float v) {
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  cl_xmx::g_wg->slots[sg][lane].f64 = v;
  cl_xmx::g_wg->sg_barriers[sg].wait();
  float acc = 0.0f;
  for (uint i = 0; i <= lane; ++i) acc += static_cast<float>(cl_xmx::g_wg->slots[sg][i].f64);
  cl_xmx::g_wg->sg_barriers[sg].wait();
  return acc;
}

inline uint sub_group_broadcast(uint v, uint src_lane) {
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  cl_xmx::g_wg->slots[sg][lane].u64 = v;
  cl_xmx::g_wg->sg_barriers[sg].wait();
  const uint out = static_cast<uint>(cl_xmx::g_wg->slots[sg][src_lane].u64);
  cl_xmx::g_wg->sg_barriers[sg].wait();
  return out;
}

inline float sub_group_broadcast(float v, uint src_lane) {
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  cl_xmx::g_wg->slots[sg][lane].f64 = v;
  cl_xmx::g_wg->sg_barriers[sg].wait();
  const float out = static_cast<float>(cl_xmx::g_wg->slots[sg][src_lane].f64);
  cl_xmx::g_wg->sg_barriers[sg].wait();
  return out;
}

inline float intel_sub_group_shuffle_xor(float v, uint mask) {
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint n = cl_xmx::g_wg->sg_sz;
  cl_xmx::g_wg->slots[sg][lane].f64 = v;
  cl_xmx::g_wg->sg_barriers[sg].wait();
  const float out = static_cast<float>(cl_xmx::g_wg->slots[sg][(lane ^ mask) % n].f64);
  cl_xmx::g_wg->sg_barriers[sg].wait();
  return out;
}

inline uint intel_sub_group_shuffle_xor(uint v, uint mask) {
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint n = cl_xmx::g_wg->sg_sz;
  cl_xmx::g_wg->slots[sg][lane].u64 = v;
  cl_xmx::g_wg->sg_barriers[sg].wait();
  const uint out = static_cast<uint>(cl_xmx::g_wg->slots[sg][(lane ^ mask) % n].u64);
  cl_xmx::g_wg->sg_barriers[sg].wait();
  return out;
}

inline int sub_group_any(int pred) {
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint n = cl_xmx::g_wg->sg_sz;
  cl_xmx::g_wg->slots[sg][lane].u64 = (pred != 0) ? 1u : 0u;
  cl_xmx::g_wg->sg_barriers[sg].wait();
  int any = 0;
  for (uint i = 0; i < n; ++i) {
    if (cl_xmx::g_wg->slots[sg][i].u64 != 0u) any = 1;
  }
  cl_xmx::g_wg->sg_barriers[sg].wait();
  return any;
}

// Intel subgroup block read / write (strided by sub_group_size across lanes)
inline uint intel_sub_group_block_read(const uint* p) {
  return p[get_sub_group_local_id()];
}
inline void intel_sub_group_block_write(uint* p, uint v) {
  p[get_sub_group_local_id()] = v;
}
inline uint2 intel_sub_group_block_read2(const uint* p) {
  const uint sg_sz = cl_xmx::g_wg->sg_sz;
  const uint lane = get_sub_group_local_id();
  return {p[0 * sg_sz + lane], p[1 * sg_sz + lane]};
}
inline uint4 intel_sub_group_block_read4(const uint* p) {
  const uint sg_sz = cl_xmx::g_wg->sg_sz;
  const uint lane = get_sub_group_local_id();
  return {p[0 * sg_sz + lane], p[1 * sg_sz + lane], p[2 * sg_sz + lane], p[3 * sg_sz + lane]};
}
inline void intel_sub_group_block_write4(uint* p, uint4 v) {
  const uint sg_sz = cl_xmx::g_wg->sg_sz;
  const uint lane = get_sub_group_local_id();
  p[0 * sg_sz + lane] = v.x;
  p[1 * sg_sz + lane] = v.y;
  p[2 * sg_sz + lane] = v.z;
  p[3 * sg_sz + lane] = v.w;
}
inline uint8 intel_sub_group_block_read8(const uint* p) {
  const uint sg_sz = cl_xmx::g_wg->sg_sz;
  const uint lane = get_sub_group_local_id();
  return {p[0 * sg_sz + lane], p[1 * sg_sz + lane], p[2 * sg_sz + lane], p[3 * sg_sz + lane],
          p[4 * sg_sz + lane], p[5 * sg_sz + lane], p[6 * sg_sz + lane], p[7 * sg_sz + lane]};
}
inline ushort2 intel_sub_group_block_read_us2(const ushort* p) {
  const uint sg_sz = cl_xmx::g_wg->sg_sz;
  const uint lane = get_sub_group_local_id();
  return {p[0 * sg_sz + lane], p[1 * sg_sz + lane]};
}

// Intel Xe SIMD8 XMX dpas.8x8x16 (FP16 x FP16 -> FP32)
inline float8 intel_sub_group_f16_f16_matrix_mad_k16(int8 a, int8 b, float8 acc) {
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();  // 0..7
  int32_t(&avec)[8] = cl_xmx::g_wg->slots[sg][lane].vec_i32;
  avec[0] = a.s0; avec[1] = a.s1; avec[2] = a.s2; avec[3] = a.s3;
  avec[4] = a.s4; avec[5] = a.s5; avec[6] = a.s6; avec[7] = a.s7;
  cl_xmx::g_wg->sg_barriers[sg].wait();

  const int32_t bvec[8] = {b.s0, b.s1, b.s2, b.s3, b.s4, b.s5, b.s6, b.s7};
  float c[8] = {acc.s0, acc.s1, acc.s2, acc.s3, acc.s4, acc.s5, acc.s6, acc.s7};
  for (uint m = 0; m < 8; ++m) {
    for (uint u = 0; u < 8; ++u) {
      const uint32_t aw = static_cast<uint32_t>(cl_xmx::g_wg->slots[sg][u].vec_i32[m]);
      const uint32_t bw = static_cast<uint32_t>(bvec[u]);
      const float a0 = cl_xmx_detail::f16_to_f32_exact(static_cast<uint16_t>(aw & 0xFFFFu));
      const float a1 = cl_xmx_detail::f16_to_f32_exact(static_cast<uint16_t>(aw >> 16));
      const float b0 = cl_xmx_detail::f16_to_f32_exact(static_cast<uint16_t>(bw & 0xFFFFu));
      const float b1 = cl_xmx_detail::f16_to_f32_exact(static_cast<uint16_t>(bw >> 16));
      c[m] += a0 * b0 + a1 * b1;
    }
  }
  cl_xmx::g_wg->sg_barriers[sg].wait();
  return {c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]};
}

// Intel Xe SIMD8 XMX dpas.8x8x32 (INT8 x INT8 -> INT32)
inline int8 intel_sub_group_i8_i8_matrix_mad_k32(int8 a, int8 b, int8 acc) {
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();  // 0..7
  int32_t(&avec)[8] = cl_xmx::g_wg->slots[sg][lane].vec_i32;
  avec[0] = a.s0; avec[1] = a.s1; avec[2] = a.s2; avec[3] = a.s3;
  avec[4] = a.s4; avec[5] = a.s5; avec[6] = a.s6; avec[7] = a.s7;
  cl_xmx::g_wg->sg_barriers[sg].wait();

  const int32_t bvec[8] = {b.s0, b.s1, b.s2, b.s3, b.s4, b.s5, b.s6, b.s7};
  int32_t c[8] = {acc.s0, acc.s1, acc.s2, acc.s3, acc.s4, acc.s5, acc.s6, acc.s7};
  for (uint m = 0; m < 8; ++m) {
    for (uint u = 0; u < 8; ++u) {
      const uint32_t aw = static_cast<uint32_t>(cl_xmx::g_wg->slots[sg][u].vec_i32[m]);
      const uint32_t bw = static_cast<uint32_t>(bvec[u]);
      for (uint byte_i = 0; byte_i < 4; ++byte_i) {
        const int32_t av = static_cast<int8_t>((aw >> (byte_i * 8u)) & 0xFFu);
        const int32_t bv = static_cast<int8_t>((bw >> (byte_i * 8u)) & 0xFFu);
        c[m] += av * bv;
      }
    }
  }
  cl_xmx::g_wg->sg_barriers[sg].wait();
  return {c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]};
}

// Intel Xe SIMD8 XMX dpas.8x8x32 (INT8 x INT4 -> INT32)
inline int8 intel_sub_group_i8_i4_matrix_mad_k32(int8 a, int4 b, int8 acc) {
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();  // 0..7
  int32_t(&avec)[8] = cl_xmx::g_wg->slots[sg][lane].vec_i32;
  avec[0] = a.s0; avec[1] = a.s1; avec[2] = a.s2; avec[3] = a.s3;
  avec[4] = a.s4; avec[5] = a.s5; avec[6] = a.s6; avec[7] = a.s7;
  cl_xmx::g_wg->sg_barriers[sg].wait();

  const uint32_t bw4[4] = {static_cast<uint32_t>(b.s0), static_cast<uint32_t>(b.s1),
                           static_cast<uint32_t>(b.s2), static_cast<uint32_t>(b.s3)};
  int32_t c[8] = {acc.s0, acc.s1, acc.s2, acc.s3, acc.s4, acc.s5, acc.s6, acc.s7};
  for (uint m = 0; m < 8; ++m) {
    for (uint u = 0; u < 8; ++u) {
      const uint32_t aw = static_cast<uint32_t>(cl_xmx::g_wg->slots[sg][u].vec_i32[m]);
      const uint32_t bw = bw4[u >> 1];
      const uint nib_base = (u & 1u) * 4u;
      for (uint byte_i = 0; byte_i < 4; ++byte_i) {
        const int32_t av = static_cast<int8_t>((aw >> (byte_i * 8u)) & 0xFFu);
        const uint32_t raw_nib = (bw >> ((nib_base + byte_i) * 4u)) & 0xFu;
        const int32_t bv = (raw_nib >= 8u) ? (static_cast<int32_t>(raw_nib) - 16)
                                           : static_cast<int32_t>(raw_nib);
        c[m] += av * bv;
      }
    }
  }
  cl_xmx::g_wg->sg_barriers[sg].wait();
  return {c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]};
}
