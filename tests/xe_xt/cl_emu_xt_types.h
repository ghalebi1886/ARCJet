#pragma once

// OpenCL C 3.0 vector types, SWAR bit operations, `dp4a`, and SG=8 XMX `:s4 :b` / `:b :b` `dpas`
// host emulation helpers for `xe_xt_ops.cl`, layered on `tests/xe_seq/cl_xmx_cpu_shim.h`.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "cl_xmx_cpu_shim.h"

#define restrict
#define reqd_work_group_size(x, y, z)

namespace xt_cl_emu {

// Enforce Intel Xe hardware 16-byte alignment requirement on 1-dword global block writes!
inline void intel_sub_group_block_write(uint* p, uint v) {
  if ((reinterpret_cast<uintptr_t>(p) & 15u) != 0u) {
    std::fprintf(stderr, "FATAL: misaligned intel_sub_group_block_write(%p)\n",
                 static_cast<const void*>(p));
    std::abort();
  }
  ::intel_sub_group_block_write(p, v);
}

using std::exp;
using std::fma;
using std::fmax;
using std::fmin;
using std::isnan;
using std::sqrt;
using ::max;
using ::min;

inline uint rotate(uint x, uint r) {
  const uint s = r & 31u;
  return (s == 0u) ? x : ((x << s) | (x >> (32u - s)));
}

inline int min(int a, int b) { return (a < b) ? a : b; }
inline int max(int a, int b) { return (a > b) ? a : b; }

inline uint4 operator+(uint4 a, uint4 b) { return {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w}; }
inline uint4 operator-(uint4 a, uint4 b) { return {a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w}; }
inline uint4 operator|(uint4 a, uint4 b) { return {a.x | b.x, a.y | b.y, a.z | b.z, a.w | b.w}; }
inline uint4 operator&(uint4 a, uint4 b) { return {a.x & b.x, a.y & b.y, a.z & b.z, a.w & b.w}; }
inline uint4 operator^(uint4 a, uint s) { return {a.x ^ s, a.y ^ s, a.z ^ s, a.w ^ s}; }
inline uint4 operator&(uint4 a, uint s) { return {a.x & s, a.y & s, a.z & s, a.w & s}; }
inline uint4 operator<<(uint4 a, int s) { return {a.x << s, a.y << s, a.z << s, a.w << s}; }

inline uint8 operator+(uint8 a, uint8 b) {
  return {a.s0 + b.s0, a.s1 + b.s1, a.s2 + b.s2, a.s3 + b.s3,
          a.s4 + b.s4, a.s5 + b.s5, a.s6 + b.s6, a.s7 + b.s7};
}
inline uint8 operator-(uint8 a, uint8 b) {
  return {a.s0 - b.s0, a.s1 - b.s1, a.s2 - b.s2, a.s3 - b.s3,
          a.s4 - b.s4, a.s5 - b.s5, a.s6 - b.s6, a.s7 - b.s7};
}
inline uint8 operator|(uint8 a, uint8 b) {
  return {a.s0 | b.s0, a.s1 | b.s1, a.s2 | b.s2, a.s3 | b.s3,
          a.s4 | b.s4, a.s5 | b.s5, a.s6 | b.s6, a.s7 | b.s7};
}
inline uint8 operator&(uint8 a, uint8 b) {
  return {a.s0 & b.s0, a.s1 & b.s1, a.s2 & b.s2, a.s3 & b.s3,
          a.s4 & b.s4, a.s5 & b.s5, a.s6 & b.s6, a.s7 & b.s7};
}
inline uint8 operator^(uint8 a, uint s) {
  return {a.s0 ^ s, a.s1 ^ s, a.s2 ^ s, a.s3 ^ s, a.s4 ^ s, a.s5 ^ s, a.s6 ^ s, a.s7 ^ s};
}
inline uint8 operator&(uint8 a, uint s) {
  return {a.s0 & s, a.s1 & s, a.s2 & s, a.s3 & s, a.s4 & s, a.s5 & s, a.s6 & s, a.s7 & s};
}
inline uint8 operator<<(uint8 a, int s) {
  return {a.s0 << s, a.s1 << s, a.s2 << s, a.s3 << s, a.s4 << s, a.s5 << s, a.s6 << s, a.s7 << s};
}
inline int8 operator*(int8 a, int s) {
  return {a.s0 * s, a.s1 * s, a.s2 * s, a.s3 * s, a.s4 * s, a.s5 * s, a.s6 * s, a.s7 * s};
}
inline int8 operator+(int8 a, int8 b) {
  return {a.s0 + b.s0, a.s1 + b.s1, a.s2 + b.s2, a.s3 + b.s3,
          a.s4 + b.s4, a.s5 + b.s5, a.s6 + b.s6, a.s7 + b.s7};
}

struct uint16 {
  uint s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, sa, sb, sc, sd, se, sf;
  uint16() = default;
  uint16(uint a0, uint a1, uint a2, uint a3, uint a4, uint a5, uint a6, uint a7, uint a8, uint a9,
         uint aa, uint ab, uint ac, uint ad, uint ae, uint af)
      : s0(a0), s1(a1), s2(a2), s3(a3), s4(a4), s5(a5), s6(a6), s7(a7),
        s8(a8), s9(a9), sa(aa), sb(ab), sc(ac), sd(ad), se(ae), sf(af) {}
};

struct int16 {
  int32_t s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, sa, sb, sc, sd, se, sf;
  int8 lo_vec() const { return {s0, s1, s2, s3, s4, s5, s6, s7}; }
  int8 hi_vec() const { return {s8, s9, sa, sb, sc, sd, se, sf}; }
};

inline int16 as_int16(uint16 v) { return bit_cast_cl<int16>(v); }
inline int4 int8_lo(int8 v) { return {v.s0, v.s1, v.s2, v.s3}; }
inline int4 int8_hi(int8 v) { return {v.s4, v.s5, v.s6, v.s7}; }

inline float convert_float(int32_t v) { return static_cast<float>(v); }
inline float convert_float(uint32_t v) { return static_cast<float>(v); }
inline float convert_float(half h) { return static_cast<float>(h); }
inline float4 convert_float4(int4 v) {
  return {static_cast<float>(v.s0), static_cast<float>(v.s1), static_cast<float>(v.s2),
          static_cast<float>(v.s3)};
}
inline int32_t convert_int_rte(float v) {
  return std::isnan(v) ? 0 : static_cast<int32_t>(std::nearbyint(v));
}
inline int4 convert_int4_rte(float4 v) {
  return {convert_int_rte(v.x), convert_int_rte(v.y), convert_int_rte(v.z), convert_int_rte(v.w)};
}

inline int32_t dot_4x8packed_ss_int(uint32_t a, uint32_t b) {
  int32_t sum = 0;
  for (uint i = 0u; i < 4u; ++i) {
    const int32_t ai = static_cast<int8_t>((a >> (i * 8u)) & 0xFFu);
    const int32_t bi = static_cast<int8_t>((b >> (i * 8u)) & 0xFFu);
    sum += ai * bi;
  }
  return sum;
}

// XMX dpas.8x{1,4}x32 overloads on top of cl_xmx_cpu_shim.h's dpas.8x8x32 (`:s4 :b` and `:b :b`).
inline int32_t intel_sub_group_i8_i4_matrix_mad_k32(int32_t a, int4 b, int32_t c) {
  const int8 r = ::intel_sub_group_i8_i4_matrix_mad_k32(int8(a, 0, 0, 0, 0, 0, 0, 0), b,
                                                        int8(c, 0, 0, 0, 0, 0, 0, 0));
  return r.s0;
}
inline int4 intel_sub_group_i8_i4_matrix_mad_k32(int4 a, int4 b, int4 c) {
  const int8 r = ::intel_sub_group_i8_i4_matrix_mad_k32(int8(a.s0, a.s1, a.s2, a.s3, 0, 0, 0, 0),
                                                        b, int8(c.s0, c.s1, c.s2, c.s3, 0, 0, 0, 0));
  return {r.s0, r.s1, r.s2, r.s3};
}
using ::intel_sub_group_i8_i4_matrix_mad_k32;

inline int32_t intel_sub_group_i8_i8_matrix_mad_k32(int32_t a, int8 b, int32_t c) {
  const int8 r = ::intel_sub_group_i8_i8_matrix_mad_k32(int8(a, 0, 0, 0, 0, 0, 0, 0), b,
                                                        int8(c, 0, 0, 0, 0, 0, 0, 0));
  return r.s0;
}
inline int4 intel_sub_group_i8_i8_matrix_mad_k32(int4 a, int8 b, int4 c) {
  const int8 r = ::intel_sub_group_i8_i8_matrix_mad_k32(int8(a.s0, a.s1, a.s2, a.s3, 0, 0, 0, 0),
                                                        b, int8(c.s0, c.s1, c.s2, c.s3, 0, 0, 0, 0));
  return {r.s0, r.s1, r.s2, r.s3};
}
using ::intel_sub_group_i8_i8_matrix_mad_k32;

#include "xe_xt_ops.inc"

}  // namespace xt_cl_emu
