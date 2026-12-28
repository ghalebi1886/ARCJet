#pragma once
// Host emulation of `xe_gemm_slm_a.cl`: the OpenCL built-ins it needs on top of cl_xmx_cpu_shim.h.

namespace slm_a_emu {
#ifdef SA_EMU_DEFINE_W6_HELPERS  // for tests that do not bring their own copies
inline uint bitselect(uint a, uint b, uint c) { return (a & ~c) | (b & c); }
inline int8 unpack_w6_xe_k32(uint4 lo4, uint2 hi2) {
  const uint b0  = lo4.x & 0xFCFCFCFCu;
  const uint b1  = lo4.y & 0xFCFCFCFCu;
  const uint b2  = lo4.z & 0xFCFCFCFCu;
  const uint t01 = ((lo4.x << 2) & 0x0C0C0C0Cu) | ((lo4.y << 4) & 0x30303030u);
  const uint b3  = bitselect(lo4.z << 6, t01, 0x3F3F3F3Fu);

  const uint b4  = lo4.w & 0xFCFCFCFCu;
  const uint b5  = hi2.x & 0xFCFCFCFCu;
  const uint b6  = hi2.y & 0xFCFCFCFCu;
  const uint t45 = ((lo4.w << 2) & 0x0C0C0C0Cu) | ((hi2.x << 4) & 0x30303030u);
  const uint b7  = bitselect(hi2.y << 6, t45, 0x3F3F3F3Fu);
  return as_int8(uint8(b0, b1, b2, b3, b4, b5, b6, b7));
}

inline float decode_w6_scale(ushort sw, uint has_zp) {
  return u16_to_f32(has_zp ? static_cast<ushort>((sw & 0x03FFu) << 5) : sw);
}

inline int decode_w6_zs(ushort sw, uint has_zp) {
  return has_zp ? (static_cast<int>(sw >> 10) - 32) : 0;
}

#endif
struct ushort8 {
  ushort s0, s1, s2, s3, s4, s5, s6, s7;
};
#define restrict
#define SA_CPU_EMULATION
#define SA_ROW_STEP(V, P, J) ((void)(V), (P)[(J)])
inline ushort8 intel_sub_group_block_read_us8(const ushort* p) {
  p += get_sub_group_local_id();
  return {p[0], p[8], p[16], p[24], p[32], p[40], p[48], p[56]};
}
inline ushort intel_sub_group_block_read_us(const ushort* p) { return p[get_sub_group_local_id()]; }
inline void intel_sub_group_block_write_us(ushort* p, ushort v) { p[get_sub_group_local_id()] = v; }
inline void intel_sub_group_block_write2(uint* p, uint2 v) {
  p[get_sub_group_local_id()] = v.x;
  p[8u + get_sub_group_local_id()] = v.y;
}
inline void intel_sub_group_block_write_uc4(uchar* p, uchar4 v) {
  const uint w = as_uint(v);
  for (uint i = 0u; i < 4u; ++i) p[i * 8u + get_sub_group_local_id()] = uchar(w >> (8u * i));
}
inline uint2 as_uint2(float2 v) { return {as_uint(v.x), as_uint(v.y)}; }
inline uchar4 as_uchar4(char4 v) { return ::as_uchar4(as_uint(v)); }
inline float convert_float(half h) { return static_cast<float>(h); }
#include "w2_prefill_slm_a.inc"
#undef restrict
}  // namespace slm_a_emu
