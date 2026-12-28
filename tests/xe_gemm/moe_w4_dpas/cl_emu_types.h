#pragma once
// OpenCL vector types and builtins that xe_moe_w4_dpas.cl uses, on top of the thread/barrier model of
// tests/xe_seq/cl_xmx_cpu_shim.h. Everything lives in a namespace, so the kernel text (included inside
// it) picks these types over the shim's.
#include <cmath>
#include <cstdint>
#include <cstring>

#include "cl_xmx_cpu_shim.h"

#define restrict
#define reqd_work_group_size(x, y, z)

namespace moe_emu {
using std::exp;
using std::fma;
using std::fmax;
using ::max;
using ::min;

struct int2 { int s0, s1; int2() = default; explicit int2(int v) : s0(v), s1(v) {} int2(int a, int b) : s0(a), s1(b) {} };
struct int4 {
  int s0, s1, s2, s3;
  int4() = default;
  explicit int4(int v) : s0(v), s1(v), s2(v), s3(v) {}
  int4(int2 a, int2 b) : s0(a.s0), s1(a.s1), s2(b.s0), s3(b.s1) {}
  int2 lo_vec() const { return {s0, s1}; }
  int2 hi_vec() const { return {s2, s3}; }
};
struct int8 {
  int s0, s1, s2, s3, s4, s5, s6, s7;
  int8() = default;
  explicit int8(int v) : s0(v), s1(v), s2(v), s3(v), s4(v), s5(v), s6(v), s7(v) {}
  int8(int2 a, int2 b, int2 c, int2 d) : s0(a.s0), s1(a.s1), s2(b.s0), s3(b.s1), s4(c.s0), s5(c.s1), s6(d.s0), s7(d.s1) {}
  int8(int a, int b, int c, int d, int e, int f, int g, int h) : s0(a), s1(b), s2(c), s3(d), s4(e), s5(f), s6(g), s7(h) {}
};
struct uint2 { uint x, y; };
struct uint4 { uint x, y, z, w; };
inline uint4 max(uint4 a, uint4 b) { return {max(a.x, b.x), max(a.y, b.y), max(a.z, b.z), max(a.w, b.w)}; }
struct uint8 {
  uint s0, s1, s2, s3, s4, s5, s6, s7;
  uint8() = default;
  explicit uint8(uint v) : s0(v), s1(v), s2(v), s3(v), s4(v), s5(v), s6(v), s7(v) {}
  uint4 lo_vec() const { return {s0, s1, s2, s3}; }
  uint4 hi_vec() const { return {s4, s5, s6, s7}; }
};
inline uint8 operator&(uint8 a, uint8 b) {
  uint8 r;
  r.s0 = a.s0 & b.s0; r.s1 = a.s1 & b.s1; r.s2 = a.s2 & b.s2; r.s3 = a.s3 & b.s3;
  r.s4 = a.s4 & b.s4; r.s5 = a.s5 & b.s5; r.s6 = a.s6 & b.s6; r.s7 = a.s7 & b.s7;
  return r;
}
struct ushort2 { ushort x, y; };
struct float2 { float x, y; explicit float2(float v) : x(v), y(v) {} float2(float a, float b) : x(a), y(b) {} };
inline float2 operator*(float a, float2 b) { return {a * b.x, a * b.y}; }
inline float2 operator-(float2 a, float2 b) { return {a.x - b.x, a.y - b.y}; }
struct float4 {
  float s0, s1, s2, s3;
  float4() = default;
  explicit float4(float v) : s0(v), s1(v), s2(v), s3(v) {}
  float4(float a, float b, float c, float d) : s0(a), s1(b), s2(c), s3(d) {}
};
inline float4 operator*(float4 a, float4 b) { return {a.s0 * b.s0, a.s1 * b.s1, a.s2 * b.s2, a.s3 * b.s3}; }
inline float4 operator+(float4 a, float4 b) { return {a.s0 + b.s0, a.s1 + b.s1, a.s2 + b.s2, a.s3 + b.s3}; }
inline float4 operator+(float a, float4 b) { return float4(a) + b; }
inline float4 operator/(float a, float4 b) { return {a / b.s0, a / b.s1, a / b.s2, a / b.s3}; }
inline float4 operator-(float4 a) { return {-a.s0, -a.s1, -a.s2, -a.s3}; }
inline float4 exp(float4 a) { return {exp(a.s0), exp(a.s1), exp(a.s2), exp(a.s3)}; }
struct float8 {
  float s0, s1, s2, s3, s4, s5, s6, s7;
  float8() = default;
  float8(float4 a, float4 b) : s0(a.s0), s1(a.s1), s2(a.s2), s3(a.s3), s4(b.s0), s5(b.s1), s6(b.s2), s7(b.s3) {}
  float4 lo_vec() const { return {s0, s1, s2, s3}; }
  float4 hi_vec() const { return {s4, s5, s6, s7}; }
};
inline float8 operator*(float8 a, float b) { return {float4(b) * a.lo_vec(), float4(b) * a.hi_vec()}; }

template <class D, class T> D bits(const T& v) { static_assert(sizeof(D) == sizeof(T)); D d; std::memcpy(&d, &v, sizeof d); return d; }
using ::as_float;
using ::as_int;
using ::as_uint;
inline int2 as_int2(uint2 v) { return bits<int2>(v); }
inline int4 as_int4(uint4 v) { return bits<int4>(v); }
inline float8 as_float8(uint8 v) { return bits<float8>(v); }
inline uint8 as_uint8(float8 v) { return bits<uint8>(v); }
struct Half2 { ushort x, y; };
inline Half2 as_half2(ushort2 v) { return {v.x, v.y}; }
inline float2 convert_float2(Half2 h) { return {cl_xmx_detail::f16_to_f32_exact(h.x), cl_xmx_detail::f16_to_f32_exact(h.y)}; }
inline int convert_int_rte(float v) { return std::isnan(v) ? 0 : static_cast<int>(std::nearbyint(v)); }
inline int8 convert_int8_rte(float8 v) {
  return {convert_int_rte(v.s0), convert_int_rte(v.s1), convert_int_rte(v.s2), convert_int_rte(v.s3),
          convert_int_rte(v.s4), convert_int_rte(v.s5), convert_int_rte(v.s6), convert_int_rte(v.s7)};
}

inline uint2 intel_sub_group_block_read2(const uint* p) { return bits<uint2>(::intel_sub_group_block_read2(p)); }
inline uint4 intel_sub_group_block_read4(const uint* p) { return bits<uint4>(::intel_sub_group_block_read4(p)); }
inline uint8 intel_sub_group_block_read8(const uint* p) { return bits<uint8>(::intel_sub_group_block_read8(p)); }
inline ushort2 intel_sub_group_block_read_us2(const ushort* p) { return bits<ushort2>(::intel_sub_group_block_read_us2(p)); }
inline void intel_sub_group_block_write8(uint* p, uint8 v) {
  const uint a[8] = {v.s0, v.s1, v.s2, v.s3, v.s4, v.s5, v.s6, v.s7};
  for (uint i = 0; i < 8u; ++i) p[i * 8u + get_sub_group_local_id()] = a[i];
}

using ::sub_group_broadcast;
using ::sub_group_reduce_add;
using ::sub_group_reduce_max;
inline int sub_group_broadcast(int v, uint lane) { return static_cast<int>(::sub_group_broadcast(static_cast<uint>(v), lane)); }
inline int sub_group_reduce_add(int v) { return static_cast<int>(::sub_group_reduce_add(static_cast<uint>(v))); }
inline uint work_group_reduce_max(uint v) {
  static uint slot[1024];
  slot[get_local_id(0)] = v;
  barrier(CLK_LOCAL_MEM_FENCE);
  uint m = 0u;
  for (uint i = 0; i < get_local_size(0); ++i) m = max(m, slot[i]);
  barrier(CLK_LOCAL_MEM_FENCE);
  return m;
}

// dpas.8xR x int8 with R = 2, 4 or 8 activation rows; a row is 32 bytes spread over the 8 lanes.
inline ::int8 mad(::int8 a, int8 b, ::int8 c) { return ::intel_sub_group_i8_i8_matrix_mad_k32(a, bits<::int8>(b), c); }
inline int8 intel_sub_group_i8_i8_matrix_mad_k32(int8 a, int8 b, int8 c) {
  return bits<int8>(mad(bits<::int8>(a), b, bits<::int8>(c)));
}
inline int4 intel_sub_group_i8_i8_matrix_mad_k32(int4 a, int8 b, int4 c) {
  const ::int8 r = mad(::int8(a.s0, a.s1, a.s2, a.s3, 0, 0, 0, 0), b, ::int8(c.s0, c.s1, c.s2, c.s3, 0, 0, 0, 0));
  return {int2(r.s0, r.s1), int2(r.s2, r.s3)};
}
inline int2 intel_sub_group_i8_i8_matrix_mad_k32(int2 a, int8 b, int2 c) {
  const ::int8 r = mad(::int8(a.s0, a.s1, 0, 0, 0, 0, 0, 0), b, ::int8(c.s0, c.s1, 0, 0, 0, 0, 0, 0));
  return {r.s0, r.s1};
}

#include "xe_moe_w4_dpas.inc"
}  // namespace moe_emu
