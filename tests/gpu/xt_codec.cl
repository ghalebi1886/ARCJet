// xt_codec.cl - XT weight codes & on-device dpas.{u4,s4,ub,b} self-test for SG=8 XMX devices (Arc Pro 140T, arl-h).
// Note: cl_intel_required_subgroup_size and cl_intel_subgroup_matrix_multiply_accumulate are built-in on ocloc 26.40+
// and omit `#pragma OPENCL EXTENSION` so AOT compilation passes with 0 warnings.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

// XT2.5  2.50 bit/weight  ring 8 x 64 = 160 bytes  38 SIMD8 ALU ops per ring  scale for unit variance 0.354898
inline uint8 xt25_unpack_u4(uint X0, uint X1, uint X2, uint X3, uint X4) {
  const uint r0_1 = rotate(X0, 1u);
  const uint r0_27 = rotate(X0, 27u);
  const uint r0_29 = rotate(X0, 29u);
  const uint r0_31 = rotate(X0, 31u);
  const uint r1_30 = rotate(X1, 30u);
  const uint r1_31 = rotate(X1, 31u);
  const uint r2_30 = rotate(X2, 30u);
  const uint r2_31 = rotate(X2, 31u);
  const uint r3_30 = rotate(X3, 30u);
  const uint r3_31 = rotate(X3, 31u);
  const uint r4_2 = rotate(X4, 2u);
  uint8 N;
  N.s0 = ((r0_31 ^ X1) & 0x77777777u) + ((X0 ^ r0_1) & 0x77777777u);
  N.s1 = ((X1 ^ r4_2) & 0x77777777u) + ((r0_1 ^ r1_31) & 0x77777777u);
  N.s2 = ((X1 ^ X3) & 0x77777777u) + ((r1_31 ^ X1 ^ r4_2) & 0x77777777u);
  N.s3 = ((r1_30 ^ r2_31) & 0x77777777u) + ((r2_31 ^ r4_2) & 0x77777777u);
  N.s4 = (r2_31 & 0x77777777u) + ((r2_30 ^ X3) & 0x77777777u);
  N.s5 = ((X3 ^ X4) & 0x77777777u) + ((r2_31 ^ r3_31) & 0x77777777u);
  N.s6 = ((r3_31 ^ X3 ^ X4) & 0x77777777u) + ((r3_30 ^ X3) & 0x77777777u);
  N.s7 = ((r0_27 ^ r3_31 ^ X4) & 0x77777777u) + ((r0_29 ^ X4) & 0x77777777u);
  return N;
}
inline int8 xt25_unpack_i4(uint X0, uint X1, uint X2, uint X3, uint X4) {
  const uint r0_1 = rotate(X0, 1u);
  const uint r0_27 = rotate(X0, 27u);
  const uint r0_29 = rotate(X0, 29u);
  const uint r0_31 = rotate(X0, 31u);
  const uint r1_30 = rotate(X1, 30u);
  const uint r1_31 = rotate(X1, 31u);
  const uint r2_30 = rotate(X2, 30u);
  const uint r2_31 = rotate(X2, 31u);
  const uint r3_30 = rotate(X3, 30u);
  const uint r3_31 = rotate(X3, 31u);
  const uint r4_2 = rotate(X4, 2u);
  uint8 d;
  d.s0 = ((r0_31 ^ X1) | ~0x77777777u) - (~(X0 ^ r0_1) & 0x77777777u);
  d.s1 = ((X1 ^ r4_2) | ~0x77777777u) - (~(r0_1 ^ r1_31) & 0x77777777u);
  d.s2 = ((X1 ^ X3) | ~0x77777777u) - (~(r1_31 ^ X1 ^ r4_2) & 0x77777777u);
  d.s3 = ((r1_30 ^ r2_31) | ~0x77777777u) - (~(r2_31 ^ r4_2) & 0x77777777u);
  d.s4 = ((r2_31) | ~0x77777777u) - (~(r2_30 ^ X3) & 0x77777777u);
  d.s5 = ((X3 ^ X4) | ~0x77777777u) - (~(r2_31 ^ r3_31) & 0x77777777u);
  d.s6 = ((r3_31 ^ X3 ^ X4) | ~0x77777777u) - (~(r3_30 ^ X3) & 0x77777777u);
  d.s7 = ((r0_27 ^ r3_31 ^ X4) | ~0x77777777u) - (~(r0_29 ^ X4) & 0x77777777u);
  return as_int8(d ^ 0x88888888u);
}
inline int16 xt25_unpack_i8_vnni(uint X0, uint X1, uint X2, uint X3, uint X4) {
  const uint r0_1 = rotate(X0, 1u);
  const uint r0_27 = rotate(X0, 27u);
  const uint r0_29 = rotate(X0, 29u);
  const uint r0_31 = rotate(X0, 31u);
  const uint r1_30 = rotate(X1, 30u);
  const uint r1_31 = rotate(X1, 31u);
  const uint r2_30 = rotate(X2, 30u);
  const uint r2_31 = rotate(X2, 31u);
  const uint r3_30 = rotate(X3, 30u);
  const uint r3_31 = rotate(X3, 31u);
  const uint r4_2 = rotate(X4, 2u);
  uint8 d;
  d.s0 = ((r0_31 ^ X1) | ~0x77777777u) - (~(X0 ^ r0_1) & 0x77777777u);
  d.s1 = ((X1 ^ r4_2) | ~0x77777777u) - (~(r0_1 ^ r1_31) & 0x77777777u);
  d.s2 = ((X1 ^ X3) | ~0x77777777u) - (~(r1_31 ^ X1 ^ r4_2) & 0x77777777u);
  d.s3 = ((r1_30 ^ r2_31) | ~0x77777777u) - (~(r2_31 ^ r4_2) & 0x77777777u);
  d.s4 = ((r2_31) | ~0x77777777u) - (~(r2_30 ^ X3) & 0x77777777u);
  d.s5 = ((X3 ^ X4) | ~0x77777777u) - (~(r2_31 ^ r3_31) & 0x77777777u);
  d.s6 = ((r3_31 ^ X3 ^ X4) | ~0x77777777u) - (~(r3_30 ^ X3) & 0x77777777u);
  d.s7 = ((r0_27 ^ r3_31 ^ X4) | ~0x77777777u) - (~(r0_29 ^ X4) & 0x77777777u);
  const uint8 lo = ((d << 4) ^ 0x80808080u) & 0xF0F0F0F0u, hi = (d ^ 0x80808080u) & 0xF0F0F0F0u;
  return as_int16((uint16)(lo.s0, hi.s0, lo.s1, hi.s1, lo.s2, hi.s2, lo.s3, hi.s3, lo.s4, hi.s4, lo.s5, hi.s5, lo.s6, hi.s6, lo.s7, hi.s7));
}
// XT3.0  3.00 bit/weight  ring 8 x 32 = 96 bytes  22 SIMD8 ALU ops per ring  scale for unit variance 0.364156
inline uint4 xt30_unpack_u4(uint X0, uint X1, uint X2) {
  const uint r0_1 = rotate(X0, 1u);
  const uint r0_3 = rotate(X0, 3u);
  const uint r0_4 = rotate(X0, 4u);
  const uint r0_29 = rotate(X0, 29u);
  const uint r1_1 = rotate(X1, 1u);
  const uint r1_2 = rotate(X1, 2u);
  const uint r1_3 = rotate(X1, 3u);
  const uint r2_1 = rotate(X2, 1u);
  const uint r2_31 = rotate(X2, 31u);
  uint4 N;
  N.s0 = ((r0_4 ^ r1_1) & 0x77777777u) + ((r0_3 ^ r1_2) & 0x77777777u);
  N.s1 = ((r0_1 ^ X1 ^ r1_3 ^ r2_1) & 0x77777777u) + (r1_2 & 0x77777777u);
  N.s2 = (r2_31 & 0x77777777u) + ((X1 ^ r1_3) & 0x77777777u);
  N.s3 = ((r0_29 ^ r1_3) & 0x77777777u) + ((X0 ^ r1_2) & 0x77777777u);
  return N;
}
inline int4 xt30_unpack_i4(uint X0, uint X1, uint X2) {
  const uint r0_1 = rotate(X0, 1u);
  const uint r0_3 = rotate(X0, 3u);
  const uint r0_4 = rotate(X0, 4u);
  const uint r0_29 = rotate(X0, 29u);
  const uint r1_1 = rotate(X1, 1u);
  const uint r1_2 = rotate(X1, 2u);
  const uint r1_3 = rotate(X1, 3u);
  const uint r2_1 = rotate(X2, 1u);
  const uint r2_31 = rotate(X2, 31u);
  uint4 d;
  d.s0 = ((r0_4 ^ r1_1) | ~0x77777777u) - (~(r0_3 ^ r1_2) & 0x77777777u);
  d.s1 = ((r0_1 ^ X1 ^ r1_3 ^ r2_1) | ~0x77777777u) - (~(r1_2) & 0x77777777u);
  d.s2 = ((r2_31) | ~0x77777777u) - (~(X1 ^ r1_3) & 0x77777777u);
  d.s3 = ((r0_29 ^ r1_3) | ~0x77777777u) - (~(X0 ^ r1_2) & 0x77777777u);
  return as_int4(d ^ 0x88888888u);
}
inline int8 xt30_unpack_i8_vnni(uint X0, uint X1, uint X2) {
  const uint r0_1 = rotate(X0, 1u);
  const uint r0_3 = rotate(X0, 3u);
  const uint r0_4 = rotate(X0, 4u);
  const uint r0_29 = rotate(X0, 29u);
  const uint r1_1 = rotate(X1, 1u);
  const uint r1_2 = rotate(X1, 2u);
  const uint r1_3 = rotate(X1, 3u);
  const uint r2_1 = rotate(X2, 1u);
  const uint r2_31 = rotate(X2, 31u);
  uint4 d;
  d.s0 = ((r0_4 ^ r1_1) | ~0x77777777u) - (~(r0_3 ^ r1_2) & 0x77777777u);
  d.s1 = ((r0_1 ^ X1 ^ r1_3 ^ r2_1) | ~0x77777777u) - (~(r1_2) & 0x77777777u);
  d.s2 = ((r2_31) | ~0x77777777u) - (~(X1 ^ r1_3) & 0x77777777u);
  d.s3 = ((r0_29 ^ r1_3) | ~0x77777777u) - (~(X0 ^ r1_2) & 0x77777777u);
  const uint4 lo = ((d << 4) ^ 0x80808080u) & 0xF0F0F0F0u, hi = (d ^ 0x80808080u) & 0xF0F0F0F0u;
  return as_int8((uint8)(lo.s0, hi.s0, lo.s1, hi.s1, lo.s2, hi.s2, lo.s3, hi.s3));
}
// XT4.0  4.00 bit/weight  ring 8 x 32 = 128 bytes  38 SIMD8 ALU ops per ring  scale for unit variance 0.204013
inline uint8 xt40_unpack_u8(uint X0, uint X1, uint X2, uint X3) {
  const uint r0_28 = rotate(X0, 28u);
  const uint r0_29 = rotate(X0, 29u);
  const uint r1_28 = rotate(X1, 28u);
  const uint r1_29 = rotate(X1, 29u);
  const uint r1_31 = rotate(X1, 31u);
  const uint r2_27 = rotate(X2, 27u);
  const uint r2_28 = rotate(X2, 28u);
  const uint r2_30 = rotate(X2, 30u);
  const uint r2_31 = rotate(X2, 31u);
  const uint r3_4 = rotate(X3, 4u);
  const uint r3_8 = rotate(X3, 8u);
  const uint r3_27 = rotate(X3, 27u);
  const uint r3_30 = rotate(X3, 30u);
  uint8 N;
  N.s0 = (r0_29 & 0x0F0F0F0Fu) + ((r3_4 ^ r3_8) & 0x0F0F0F0Fu);
  N.s1 = ((X0 ^ r3_4) & 0x0F0F0F0Fu) + ((r0_28 ^ r0_29) & 0x0F0F0F0Fu);
  N.s2 = (X0 & 0x0F0F0F0Fu) + ((r0_28 ^ X1) & 0x0F0F0F0Fu);
  N.s3 = ((r0_28 ^ r1_31 ^ X1) & 0x0F0F0F0Fu) + ((r1_28 ^ X1) & 0x0F0F0F0Fu);
  N.s4 = (X1 & 0x0F0F0F0Fu) + ((r1_29 ^ r2_28) & 0x0F0F0F0Fu);
  N.s5 = ((r2_30 ^ r2_31) & 0x0F0F0F0Fu) + (r2_27 & 0x0F0F0F0Fu);
  N.s6 = (r2_31 & 0x0F0F0F0Fu) + ((r1_31 ^ X3) & 0x0F0F0F0Fu);
  N.s7 = ((r2_31 ^ r3_27) & 0x0F0F0F0Fu) + (r3_30 & 0x0F0F0F0Fu);
  return N;
}
inline int8 xt40_unpack_i8_vnni(uint X0, uint X1, uint X2, uint X3) {
  const uint r0_28 = rotate(X0, 28u);
  const uint r0_29 = rotate(X0, 29u);
  const uint r1_28 = rotate(X1, 28u);
  const uint r1_29 = rotate(X1, 29u);
  const uint r1_31 = rotate(X1, 31u);
  const uint r2_27 = rotate(X2, 27u);
  const uint r2_28 = rotate(X2, 28u);
  const uint r2_30 = rotate(X2, 30u);
  const uint r2_31 = rotate(X2, 31u);
  const uint r3_4 = rotate(X3, 4u);
  const uint r3_8 = rotate(X3, 8u);
  const uint r3_27 = rotate(X3, 27u);
  const uint r3_30 = rotate(X3, 30u);
  uint8 N;
  N.s0 = (r0_29 & 0x0F0F0F0Fu) + ((r3_4 ^ r3_8) & 0x0F0F0F0Fu) + 0x71717171u;
  N.s1 = ((X0 ^ r3_4) & 0x0F0F0F0Fu) + ((r0_28 ^ r0_29) & 0x0F0F0F0Fu) + 0x71717171u;
  N.s2 = (X0 & 0x0F0F0F0Fu) + ((r0_28 ^ X1) & 0x0F0F0F0Fu) + 0x71717171u;
  N.s3 = ((r0_28 ^ r1_31 ^ X1) & 0x0F0F0F0Fu) + ((r1_28 ^ X1) & 0x0F0F0F0Fu) + 0x71717171u;
  N.s4 = (X1 & 0x0F0F0F0Fu) + ((r1_29 ^ r2_28) & 0x0F0F0F0Fu) + 0x71717171u;
  N.s5 = ((r2_30 ^ r2_31) & 0x0F0F0F0Fu) + (r2_27 & 0x0F0F0F0Fu) + 0x71717171u;
  N.s6 = (r2_31 & 0x0F0F0F0Fu) + ((r1_31 ^ X3) & 0x0F0F0F0Fu) + 0x71717171u;
  N.s7 = ((r2_31 ^ r3_27) & 0x0F0F0F0Fu) + (r3_30 & 0x0F0F0F0Fu) + 0x71717171u;
  return as_int8(N ^ 0x80808080u);
}
// XT5.0  5.00 bit/weight  ring 8 x 32 = 160 bytes  39 SIMD8 ALU ops per ring  scale for unit variance 0.114541
inline uint8 xt50_unpack_u8(uint X0, uint X1, uint X2, uint X3, uint X4) {
  const uint r0_1 = rotate(X0, 1u);
  const uint r0_30 = rotate(X0, 30u);
  const uint r0_31 = rotate(X0, 31u);
  const uint r1_1 = rotate(X1, 1u);
  const uint r1_29 = rotate(X1, 29u);
  const uint r2_28 = rotate(X2, 28u);
  const uint r2_29 = rotate(X2, 29u);
  const uint r2_31 = rotate(X2, 31u);
  const uint r3_25 = rotate(X3, 25u);
  const uint r3_27 = rotate(X3, 27u);
  const uint r3_29 = rotate(X3, 29u);
  const uint r4_4 = rotate(X4, 4u);
  const uint r4_5 = rotate(X4, 5u);
  const uint r4_7 = rotate(X4, 7u);
  const uint r4_31 = rotate(X4, 31u);
  uint8 N;
  N.s0 = ((r0_31 ^ r4_7) & 0x1F1F1F1Fu) + (r0_30 & 0x1F1F1F1Fu);
  N.s1 = ((r4_4 ^ r4_5) & 0x1F1F1F1Fu) + ((r0_1 ^ r4_5) & 0x1F1F1F1Fu);
  N.s2 = (r1_1 & 0x1F1F1F1Fu) + (r0_1 & 0x1F1F1F1Fu);
  N.s3 = (r2_29 & 0x1F1F1F1Fu) + ((X1 ^ r1_1) & 0x1F1F1F1Fu);
  N.s4 = ((r1_29 ^ r2_29) & 0x1F1F1F1Fu) + ((r2_28 ^ r2_29) & 0x1F1F1F1Fu);
  N.s5 = (r3_27 & 0x1F1F1F1Fu) + (r2_31 & 0x1F1F1F1Fu);
  N.s6 = (r3_25 & 0x1F1F1F1Fu) + (r3_29 & 0x1F1F1F1Fu);
  N.s7 = ((r3_27 ^ r4_31) & 0x1F1F1F1Fu) + (X4 & 0x1F1F1F1Fu);
  return N;
}
inline int8 xt50_unpack_i8_vnni(uint X0, uint X1, uint X2, uint X3, uint X4) {
  const uint r0_1 = rotate(X0, 1u);
  const uint r0_30 = rotate(X0, 30u);
  const uint r0_31 = rotate(X0, 31u);
  const uint r1_1 = rotate(X1, 1u);
  const uint r1_29 = rotate(X1, 29u);
  const uint r2_28 = rotate(X2, 28u);
  const uint r2_29 = rotate(X2, 29u);
  const uint r2_31 = rotate(X2, 31u);
  const uint r3_25 = rotate(X3, 25u);
  const uint r3_27 = rotate(X3, 27u);
  const uint r3_29 = rotate(X3, 29u);
  const uint r4_4 = rotate(X4, 4u);
  const uint r4_5 = rotate(X4, 5u);
  const uint r4_7 = rotate(X4, 7u);
  const uint r4_31 = rotate(X4, 31u);
  uint8 N;
  N.s0 = ((r0_31 ^ r4_7) & 0x1F1F1F1Fu) + (r0_30 & 0x1F1F1F1Fu) + 0x61616161u;
  N.s1 = ((r4_4 ^ r4_5) & 0x1F1F1F1Fu) + ((r0_1 ^ r4_5) & 0x1F1F1F1Fu) + 0x61616161u;
  N.s2 = (r1_1 & 0x1F1F1F1Fu) + (r0_1 & 0x1F1F1F1Fu) + 0x61616161u;
  N.s3 = (r2_29 & 0x1F1F1F1Fu) + ((X1 ^ r1_1) & 0x1F1F1F1Fu) + 0x61616161u;
  N.s4 = ((r1_29 ^ r2_29) & 0x1F1F1F1Fu) + ((r2_28 ^ r2_29) & 0x1F1F1F1Fu) + 0x61616161u;
  N.s5 = (r3_27 & 0x1F1F1F1Fu) + (r2_31 & 0x1F1F1F1Fu) + 0x61616161u;
  N.s6 = (r3_25 & 0x1F1F1F1Fu) + (r3_29 & 0x1F1F1F1Fu) + 0x61616161u;
  N.s7 = ((r3_27 ^ r4_31) & 0x1F1F1F1Fu) + (X4 & 0x1F1F1F1Fu) + 0x61616161u;
  return as_int8(N ^ 0x80808080u);
}

// On-device self-test: all decode paths and all dpas.{u4,s4,ub,b} flavours against scalar arithmetic
#define NEXT h = (h ^ (h >> 15)) * 0x2C1B3C6Du + 0x9E3779B9u
__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(8, 1, 1)))
kernel void xt_selftest(global uint* restrict bad_out) {
  uint h = ((uint)get_global_id(0) + 1u) * 0x9E3779B1u; int bad = 0;
  NEXT; const int a = as_int(h ^ (h >> 13)); const char4 ac = as_char4(a); const int xs = sub_group_reduce_add((int)ac.s0 + ac.s1 + ac.s2 + ac.s3);
  NEXT; const uint xt25_p0 = h ^ (h >> 13); NEXT; const uint xt25_p1 = h ^ (h >> 13); NEXT; const uint xt25_p2 = h ^ (h >> 13); NEXT; const uint xt25_p3 = h ^ (h >> 13); NEXT; const uint xt25_p4 = h ^ (h >> 13);
  const uint8 xt25_n = xt25_unpack_u4(xt25_p0, xt25_p1, xt25_p2, xt25_p3, xt25_p4);
  const int8 xt25_s = xt25_unpack_i4(xt25_p0, xt25_p1, xt25_p2, xt25_p3, xt25_p4);
  const int16 xt25_b = xt25_unpack_i8_vnni(xt25_p0, xt25_p1, xt25_p2, xt25_p3, xt25_p4);
  __local int a_slm[8];
  const uint sg_base = get_sub_group_id() * 8u;
  a_slm[sg_base + get_sub_group_local_id()] = a;
  sub_group_barrier(CLK_LOCAL_MEM_FENCE);
  __local const char* ab = (__local const char*)(a_slm + sg_base);
  #define U4_AT(v, i) (((i) < 2u) ? (((i) == 0u) ? (v).s0 : (v).s1) : (((i) == 2u) ? (v).s2 : (v).s3))
  #define U8_AT(v, i) (((i) < 4u) ? U4_AT((v).lo, (i)) : U4_AT((v).hi, (i) - 4u))
  { const uint4 n = xt25_n.lo; int r = 0;
    __attribute__((opencl_unroll_hint(1)))
    for (uint k = 0; k < 32; k++) r += (2 * (int)((U4_AT(n, k >> 3) >> (4u*(k & 7u))) & 15u) - 14) * (int)ab[k];
    bad += r != 2 * intel_sub_group_i8_u4_matrix_mad_k32(a, n, 0) - 14 * xs;
    bad += r != 2 * intel_sub_group_i8_i4_matrix_mad_k32(a, xt25_s.lo, 0);
    r = 0;
    __attribute__((opencl_unroll_hint(1)))
    for (uint k = 0; k < 32; k++) r += ((int)((U4_AT(n, k >> 3) >> (4u*(2u*(k & 3u) + ((k >> 2) & 1u)))) & 15u) - 7) * (int)ab[k];
    bad += 16 * r != intel_sub_group_i8_i8_matrix_mad_k32(a, xt25_b.lo, 0); }
  { const uint4 n = xt25_n.hi; int r = 0;
    __attribute__((opencl_unroll_hint(1)))
    for (uint k = 0; k < 32; k++) r += (2 * (int)((U4_AT(n, k >> 3) >> (4u*(k & 7u))) & 15u) - 14) * (int)ab[k];
    bad += r != 2 * intel_sub_group_i8_u4_matrix_mad_k32(a, n, 0) - 14 * xs;
    bad += r != 2 * intel_sub_group_i8_i4_matrix_mad_k32(a, xt25_s.hi, 0);
    r = 0;
    __attribute__((opencl_unroll_hint(1)))
    for (uint k = 0; k < 32; k++) r += ((int)((U4_AT(n, k >> 3) >> (4u*(2u*(k & 3u) + ((k >> 2) & 1u)))) & 15u) - 7) * (int)ab[k];
    bad += 16 * r != intel_sub_group_i8_i8_matrix_mad_k32(a, xt25_b.hi, 0); }
  NEXT; const uint xt30_p0 = h ^ (h >> 13); NEXT; const uint xt30_p1 = h ^ (h >> 13); NEXT; const uint xt30_p2 = h ^ (h >> 13);
  const uint4 xt30_n = xt30_unpack_u4(xt30_p0, xt30_p1, xt30_p2);
  const int4 xt30_s = xt30_unpack_i4(xt30_p0, xt30_p1, xt30_p2);
  const int8 xt30_b = xt30_unpack_i8_vnni(xt30_p0, xt30_p1, xt30_p2);
  { const uint4 n = xt30_n; int r = 0;
    __attribute__((opencl_unroll_hint(1)))
    for (uint k = 0; k < 32; k++) r += (2 * (int)((U4_AT(n, k >> 3) >> (4u*(k & 7u))) & 15u) - 14) * (int)ab[k];
    bad += r != 2 * intel_sub_group_i8_u4_matrix_mad_k32(a, n, 0) - 14 * xs;
    bad += r != 2 * intel_sub_group_i8_i4_matrix_mad_k32(a, xt30_s, 0);
    r = 0;
    __attribute__((opencl_unroll_hint(1)))
    for (uint k = 0; k < 32; k++) r += ((int)((U4_AT(n, k >> 3) >> (4u*(2u*(k & 3u) + ((k >> 2) & 1u)))) & 15u) - 7) * (int)ab[k];
    bad += 16 * r != intel_sub_group_i8_i8_matrix_mad_k32(a, xt30_b, 0); }
  NEXT; const uint xt40_p0 = h ^ (h >> 13); NEXT; const uint xt40_p1 = h ^ (h >> 13); NEXT; const uint xt40_p2 = h ^ (h >> 13); NEXT; const uint xt40_p3 = h ^ (h >> 13);
  const uint8 xt40_n = xt40_unpack_u8(xt40_p0, xt40_p1, xt40_p2, xt40_p3);
  const int8 xt40_b = xt40_unpack_i8_vnni(xt40_p0, xt40_p1, xt40_p2, xt40_p3);
  { const uint8 n = xt40_n; int r = 0;
    __attribute__((opencl_unroll_hint(1)))
    for (uint k = 0; k < 32; k++) r += (2 * (int)((U8_AT(n, k >> 2) >> (8u*(k & 3u))) & 255u) - 30) * (int)ab[k];
    bad += r != 2 * intel_sub_group_i8_u8_matrix_mad_k32(a, n, 0) - 30 * xs;
    bad += r != 2 * intel_sub_group_i8_i8_matrix_mad_k32(a, xt40_b, 0); }
  NEXT; const uint xt50_p0 = h ^ (h >> 13); NEXT; const uint xt50_p1 = h ^ (h >> 13); NEXT; const uint xt50_p2 = h ^ (h >> 13); NEXT; const uint xt50_p3 = h ^ (h >> 13); NEXT; const uint xt50_p4 = h ^ (h >> 13);
  const uint8 xt50_n = xt50_unpack_u8(xt50_p0, xt50_p1, xt50_p2, xt50_p3, xt50_p4);
  const int8 xt50_b = xt50_unpack_i8_vnni(xt50_p0, xt50_p1, xt50_p2, xt50_p3, xt50_p4);
  { const uint8 n = xt50_n; int r = 0;
    __attribute__((opencl_unroll_hint(1)))
    for (uint k = 0; k < 32; k++) r += (2 * (int)((U8_AT(n, k >> 2) >> (8u*(k & 3u))) & 255u) - 62) * (int)ab[k];
    bad += r != 2 * intel_sub_group_i8_u8_matrix_mad_k32(a, n, 0) - 62 * xs;
    bad += r != 2 * intel_sub_group_i8_i8_matrix_mad_k32(a, xt50_b, 0); }
  #undef U8_AT
  #undef U4_AT
  bad_out[get_global_id(0)] = (uint)bad;
}
