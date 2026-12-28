#pragma once
// OpenCL vector types and builtins that xe_dense_w8_dpas.cl uses, on top of the thread/barrier
// model of tests/xe_seq/cl_xmx_cpu_shim.h. Everything lives in namespace dense_w8_emu so the
// extracted production kernel text compiles cleanly under C++17 (-Werror) and ASan/UBSan.
#include <cmath>
#include <cstdint>
#include <cstring>

#include "cl_xmx_cpu_shim.h"

#define restrict
#define reqd_work_group_size(x, y, z)

namespace dense_w8_emu {
using std::exp;
using std::fma;
using std::fmax;
using ::max;
using ::min;

struct uchar4 {
  uchar x, y, z, w;
  uchar4() = default;
  uchar4(uchar a, uchar b, uchar c, uchar d) : x(a), y(b), z(c), w(d) {}
};
struct int4 {
  int s0, s1, s2, s3;
  int4() = default;
  explicit int4(int v) : s0(v), s1(v), s2(v), s3(v) {}
  int4(int a, int b, int c, int d) : s0(a), s1(b), s2(c), s3(d) {}
};
inline int4 operator*(int4 a, int s) { return {a.s0 * s, a.s1 * s, a.s2 * s, a.s3 * s}; }

struct int8 {
  int s0, s1, s2, s3, s4, s5, s6, s7;
  int8() = default;
  explicit int8(int v) : s0(v), s1(v), s2(v), s3(v), s4(v), s5(v), s6(v), s7(v) {}
  int8(int a, int b, int c, int d, int e, int f, int g, int h)
      : s0(a), s1(b), s2(c), s3(d), s4(e), s5(f), s6(g), s7(h) {}
};
inline int8 operator*(int8 a, int s) {
  return {a.s0 * s, a.s1 * s, a.s2 * s, a.s3 * s, a.s4 * s, a.s5 * s, a.s6 * s, a.s7 * s};
}

struct uint4 {
  uint x, y, z, w;
  uint4() = default;
  explicit uint4(uint v) : x(v), y(v), z(v), w(v) {}
  uint4(uint a, uint b, uint c, uint d) : x(a), y(b), z(c), w(d) {}
};
inline uint4 operator&(uint4 a, uint4 b) { return {a.x & b.x, a.y & b.y, a.z & b.z, a.w & b.w}; }

struct uint8 {
  uint s0, s1, s2, s3, s4, s5, s6, s7;
  uint8() = default;
  explicit uint8(uint v) : s0(v), s1(v), s2(v), s3(v), s4(v), s5(v), s6(v), s7(v) {}
};
struct ushort2 {
  ushort x, y;
};
struct float2 {
  float x, y;
  float2() = default;
  explicit float2(float v) : x(v), y(v) {}
  float2(float a, float b) : x(a), y(b) {}
};
struct float4 {
  float x, y, z, w;
  float4() = default;
  explicit float4(float v) : x(v), y(v), z(v), w(v) {}
  float4(float a, float b, float c, float d) : x(a), y(b), z(c), w(d) {}
};
inline float4 operator*(float4 a, float s) { return {a.x * s, a.y * s, a.z * s, a.w * s}; }
inline float dot(float4 a, float4 b) {
  return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}
struct float8 {
  float s0, s1, s2, s3, s4, s5, s6, s7;
  float8() = default;
  explicit float8(float v) : s0(v), s1(v), s2(v), s3(v), s4(v), s5(v), s6(v), s7(v) {}
  float8(float a, float b, float c, float d, float e, float f, float g, float h)
      : s0(a), s1(b), s2(c), s3(d), s4(e), s5(f), s6(g), s7(h) {}
};

template <class D, class T>
D bits(const T& v) {
  static_assert(sizeof(D) == sizeof(T));
  D d;
  std::memcpy(&d, &v, sizeof d);
  return d;
}

using ::as_float;
using ::as_int;
using ::as_uint;
inline int as_int(uchar4 v) { return bits<int>(v); }
inline int4 as_int4(uint4 v) { return bits<int4>(v); }
inline int8 as_int8(uint8 v) { return bits<int8>(v); }
inline uint4 as_uint4(float4 v) { return bits<uint4>(v); }

struct Half1 {
  ushort x;
  explicit operator float() const { return cl_xmx_detail::f16_to_f32_exact(x); }
};
struct Half2 {
  ushort x, y;
};
inline Half1 as_half(ushort v) { return {v}; }
inline Half2 as_half2(ushort2 v) { return {v.x, v.y}; }
inline Half2 as_half2(uint v) { return {static_cast<ushort>(v & 0xFFFFu), static_cast<ushort>(v >> 16)}; }
inline float convert_float(Half1 h) { return cl_xmx_detail::f16_to_f32_exact(h.x); }
inline float2 convert_float2(Half2 h) {
  return {cl_xmx_detail::f16_to_f32_exact(h.x), cl_xmx_detail::f16_to_f32_exact(h.y)};
}

inline int convert_int_rte(float v) { return std::isnan(v) ? 0 : static_cast<int>(std::nearbyint(v)); }
inline int4 convert_int4_rte(float4 v) {
  return {convert_int_rte(v.x), convert_int_rte(v.y), convert_int_rte(v.z), convert_int_rte(v.w)};
}

inline float4 vload4(size_t off, const float* p) {
  return {p[off * 4u + 0u], p[off * 4u + 1u], p[off * 4u + 2u], p[off * 4u + 3u]};
}

inline uint4 intel_sub_group_block_read4(const uint* p) {
  return bits<uint4>(::intel_sub_group_block_read4(p));
}
inline uint8 intel_sub_group_block_read8(const uint* p) {
  return bits<uint8>(::intel_sub_group_block_read8(p));
}
inline ushort2 intel_sub_group_block_read_us2(const ushort* p) {
  return bits<ushort2>(::intel_sub_group_block_read_us2(p));
}

using ::sub_group_broadcast;
using ::sub_group_reduce_max;

inline ::int8 mad(::int8 a, int8 b, ::int8 c) {
  return ::intel_sub_group_i8_i8_matrix_mad_k32(a, bits<::int8>(b), c);
}
inline int8 intel_sub_group_i8_i8_matrix_mad_k32(int8 a, int8 b, int8 c) {
  return bits<int8>(mad(bits<::int8>(a), b, bits<::int8>(c)));
}
inline int4 intel_sub_group_i8_i8_matrix_mad_k32(int4 a, int8 b, int4 c) {
  const ::int8 r = mad(::int8(a.s0, a.s1, a.s2, a.s3, 0, 0, 0, 0), b,
                       ::int8(c.s0, c.s1, c.s2, c.s3, 0, 0, 0, 0));
  return {r.s0, r.s1, r.s2, r.s3};
}

#include "xe_dense_w8_dpas.inc"
}  // namespace dense_w8_emu
