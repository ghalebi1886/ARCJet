#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#include "xe_quant_dequant.h"

// ============================================================================
// ARCJet v1.4 T49 — SLM-Free Weight-Dequant W4A16 BM=32/64 Grouped-MoE Prefill
//   Compiled at 128-GRF with -cl-load-cache-default=5 (L1S_L3UC for streaming weights):
//     - Supports T <= 4096 (P <= 32,768 expert-token pairs)
//     - Dequantizes W4_XE(32) / W4_XE(128) (sym & zp) directly into FP16 DPAS registers
//       (ZERO SLM round-trip for weights!)
//     - Fused Gate + Up + SwiGLU -> Mid_f16 (eliminating Mid_i8 quantize & per-K=32 FPU stalls)
//     - Down projection -> compact Out_f16 (2x lower DRAM traffic into moe_weighted_reduce_f16_vec4)
//     - Peak ~84 GRFs/SG << 128 GRFs -> ZERO spills, 8 HW threads/EU!
// ============================================================================

inline int4 unpack_u32_nibbles_affine(uint w, half sc, half bias) {
  const half2 s2 = (half2)(sc);
  const half2 b2 = (half2)(bias);
  const half2 h0 = fma(s2, (half2)((half)((w >>  0u) & 0xFu), (half)((w >>  4u) & 0xFu)), b2);
  const half2 h1 = fma(s2, (half2)((half)((w >>  8u) & 0xFu), (half)((w >> 12u) & 0xFu)), b2);
  const half2 h2 = fma(s2, (half2)((half)((w >> 16u) & 0xFu), (half)((w >> 20u) & 0xFu)), b2);
  const half2 h3 = fma(s2, (half2)((half)((w >> 24u) & 0xFu), (half)((w >> 28u) & 0xFu)), b2);
  return (int4)(as_int(h0), as_int(h1), as_int(h2), as_int(h3));
}

// --- 1a. Gate+Up+SwiGLU -> Mid_f16, BM=32, BN=64 (16 SGs: 2 M x 8 N, 16x8 Gate+Up / SG) ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void moe_gu_w4a16_m32(__global const uchar* __restrict__ W_gate_exps,
                               __global const uchar* __restrict__ W_up_exps,
                               ulong gate_stride_bytes,
                               ulong up_stride_bytes,
                               __global const uint* __restrict__ X_f16,
                               __global const uint* __restrict__ sorted_token_ids,
                               __global uint* __restrict__ Mid_f16,
                               __global const uint4* __restrict__ tile_desc,
                               __global const uint* __restrict__ tile_count_in,
                               uint N, uint N_pad, uint K_pad,
                               uint gs, uint has_zp) {
  const uint tidx = get_group_id(1);
  if (tidx >= tile_count_in[0]) return;
  const uint4 td = tile_desc[tidx];
  const uint e = td.x;
  const uint m0 = td.y;
  const uint m_cnt = td.z;

  __local uint As[2][4][64];  // 2 KiB SLM for 32 x 32 halfs (ZERO weight SLM!)

  const uint bx = get_group_id(0);
  const uint sg = get_sub_group_id();        // 0..15
  const uint lane = get_sub_group_local_id();
  const uint sg_m = sg >> 3;                 // 0..1 -> 16 rows each
  const uint sg_n = sg & 7u;                 // 0..7 -> 8 cols each = BN=64

  const uint n0 = bx * 64u + sg_n * 8u;
  const uint K2 = K_pad >> 1;
  const uint K32 = K_pad >> 5;
  const uint num_kg = K_pad / gs;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb = min(n0 >> 3, nb_cnt - 1u);

  __global const uchar* Wg = W_gate_exps + (ulong)e * gate_stride_bytes;
  __global const uchar* Wu = W_up_exps + (ulong)e * up_stride_bytes;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)num_kg * 16ul;
  __global const uint* wg_p1 = (__global const uint*)Wg;
  __global const ushort* wg_p2 = (__global const ushort*)(Wg + p1_bytes);
  __global const ushort* wg_p3 = (__global const ushort*)(Wg + p1_bytes + p2_bytes);
  __global const uint* wu_p1 = (__global const uint*)Wu;
  __global const ushort* wu_p2 = (__global const ushort*)(Wu + p1_bytes);
  __global const ushort* wu_p3 = (__global const ushort*)(Wu + p1_bytes + p2_bytes);

  float8 g0 = (float8)(0.0f), g1 = (float8)(0.0f);
  float8 u0 = (float8)(0.0f), u1 = (float8)(0.0f);

  // 16 SGs collaboratively load 32 rows (2 rows per SG)
  const uint r_ld0 = sg * 2u;
  const uint r_ld1 = r_ld0 + 1u;
  const uint tok0 = (r_ld0 < m_cnt) ? sorted_token_ids[m0 + r_ld0] : 0u;
  const uint tok1 = (r_ld1 < m_cnt) ? sorted_token_ids[m0 + r_ld1] : 0u;
  const uint mb0 = r_ld0 >> 3, r80 = r_ld0 & 7u;
  const uint mb1 = r_ld1 >> 3, r81 = r_ld1 & 7u;
  const uint as_m_base = sg_m * 2u;

  for (uint kb = 0u; kb < K32; ++kb) {
    const uint k2_base = kb * 16u;
    if (r_ld0 < m_cnt) {
      __global const uint* ar = X_f16 + (ulong)tok0 * (ulong)K2 + k2_base;
      As[0][mb0][r80 * 8u + lane] = ar[lane];
      As[1][mb0][r80 * 8u + lane] = ar[8u + lane];
    } else {
      As[0][mb0][r80 * 8u + lane] = 0u;
      As[1][mb0][r80 * 8u + lane] = 0u;
    }
    if (r_ld1 < m_cnt) {
      __global const uint* ar = X_f16 + (ulong)tok1 * (ulong)K2 + k2_base;
      As[0][mb1][r81 * 8u + lane] = ar[lane];
      As[1][mb1][r81 * 8u + lane] = ar[8u + lane];
    } else {
      As[0][mb1][r81 * 8u + lane] = 0u;
      As[1][mb1][r81 * 8u + lane] = 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint kg = (kb * 32u) / gs;
    const ulong sidx = soa_sg8_idx(nb, kg, num_kg, lane);
    const ulong woff = ((ulong)nb * (ulong)K32 + (ulong)kb) * 32ul;

    const int8 a0_lo = as_int8(intel_sub_group_block_read8(&As[0][as_m_base + 0u][0]));
    const int8 a1_lo = as_int8(intel_sub_group_block_read8(&As[0][as_m_base + 1u][0]));
    const int8 a0_hi = as_int8(intel_sub_group_block_read8(&As[1][as_m_base + 0u][0]));
    const int8 a1_hi = as_int8(intel_sub_group_block_read8(&As[1][as_m_base + 1u][0]));

    {
      const ushort sw = wg_p2[sidx];
      const half sc = (has_zp == 2u) ? (half)decode_w4_sw_scale(sw) : as_half(sw);
      const half bias = (has_zp == 2u) ? (half)(-decode_w4_sw_zero(sw) * (float)sc)
                                       : (has_zp ? (half)(-(float)as_half(wg_p3[sidx]))
                                                 : (half)(-8.0f * (float)sc));
      const uint4 w4 = intel_sub_group_block_read4(wg_p1 + woff);
      const int8 blo = (int8)(unpack_u32_nibbles_affine(w4.x, sc, bias),
                              unpack_u32_nibbles_affine(w4.y, sc, bias));
      const int8 bhi = (int8)(unpack_u32_nibbles_affine(w4.z, sc, bias),
                              unpack_u32_nibbles_affine(w4.w, sc, bias));
      g0 = intel_sub_group_f16_f16_matrix_mad_k16(a0_lo, blo, g0);
      g1 = intel_sub_group_f16_f16_matrix_mad_k16(a1_lo, blo, g1);
      g0 = intel_sub_group_f16_f16_matrix_mad_k16(a0_hi, bhi, g0);
      g1 = intel_sub_group_f16_f16_matrix_mad_k16(a1_hi, bhi, g1);
    }
    {
      const ushort sw = wu_p2[sidx];
      const half sc = (has_zp == 2u) ? (half)decode_w4_sw_scale(sw) : as_half(sw);
      const half bias = (has_zp == 2u) ? (half)(-decode_w4_sw_zero(sw) * (float)sc)
                                       : (has_zp ? (half)(-(float)as_half(wu_p3[sidx]))
                                                 : (half)(-8.0f * (float)sc));
      const uint4 w4 = intel_sub_group_block_read4(wu_p1 + woff);
      const int8 blo = (int8)(unpack_u32_nibbles_affine(w4.x, sc, bias),
                              unpack_u32_nibbles_affine(w4.y, sc, bias));
      const int8 bhi = (int8)(unpack_u32_nibbles_affine(w4.z, sc, bias),
                              unpack_u32_nibbles_affine(w4.w, sc, bias));
      u0 = intel_sub_group_f16_f16_matrix_mad_k16(a0_lo, blo, u0);
      u1 = intel_sub_group_f16_f16_matrix_mad_k16(a1_lo, blo, u1);
      u0 = intel_sub_group_f16_f16_matrix_mad_k16(a0_hi, bhi, u0);
      u1 = intel_sub_group_f16_f16_matrix_mad_k16(a1_hi, bhi, u1);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  const uint cn = n0 + lane;
  if (cn < N_pad) {
    const float8 s0 = (cn < N) ? ((g0 / ((float8)(1.0f) + exp(-g0))) * u0) : (float8)(0.0f);
    const float8 s1 = (cn < N) ? ((g1 / ((float8)(1.0f) + exp(-g1))) * u1) : (float8)(0.0f);
    const uint ro0 = sg_m * 16u;
    __global half* mp0 = (__global half*)Mid_f16 + (ulong)(m0 + ro0) * (ulong)N_pad + (ulong)cn;
    if (ro0 + 0u < m_cnt) mp0[0u * N_pad] = (half)s0.s0;
    if (ro0 + 1u < m_cnt) mp0[1u * N_pad] = (half)s0.s1;
    if (ro0 + 2u < m_cnt) mp0[2u * N_pad] = (half)s0.s2;
    if (ro0 + 3u < m_cnt) mp0[3u * N_pad] = (half)s0.s3;
    if (ro0 + 4u < m_cnt) mp0[4u * N_pad] = (half)s0.s4;
    if (ro0 + 5u < m_cnt) mp0[5u * N_pad] = (half)s0.s5;
    if (ro0 + 6u < m_cnt) mp0[6u * N_pad] = (half)s0.s6;
    if (ro0 + 7u < m_cnt) mp0[7u * N_pad] = (half)s0.s7;
    const uint ro1 = ro0 + 8u;
    __global half* mp1 = (__global half*)Mid_f16 + (ulong)(m0 + ro1) * (ulong)N_pad + (ulong)cn;
    if (ro1 + 0u < m_cnt) mp1[0u * N_pad] = (half)s1.s0;
    if (ro1 + 1u < m_cnt) mp1[1u * N_pad] = (half)s1.s1;
    if (ro1 + 2u < m_cnt) mp1[2u * N_pad] = (half)s1.s2;
    if (ro1 + 3u < m_cnt) mp1[3u * N_pad] = (half)s1.s3;
    if (ro1 + 4u < m_cnt) mp1[4u * N_pad] = (half)s1.s4;
    if (ro1 + 5u < m_cnt) mp1[5u * N_pad] = (half)s1.s5;
    if (ro1 + 6u < m_cnt) mp1[6u * N_pad] = (half)s1.s6;
    if (ro1 + 7u < m_cnt) mp1[7u * N_pad] = (half)s1.s7;
  }
}

// --- 1b. Gate+Up+SwiGLU -> Mid_f16, BM=64, BN=64 (32 SGs: 4 M x 8 N, 16x8 Gate+Up / SG) ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void moe_gu_w4a16_m64(__global const uchar* __restrict__ W_gate_exps,
                               __global const uchar* __restrict__ W_up_exps,
                               ulong gate_stride_bytes,
                               ulong up_stride_bytes,
                               __global const uint* __restrict__ X_f16,
                               __global const uint* __restrict__ sorted_token_ids,
                               __global uint* __restrict__ Mid_f16,
                               __global const uint4* __restrict__ tile_desc,
                               __global const uint* __restrict__ tile_count_in,
                               uint N, uint N_pad, uint K_pad,
                               uint gs, uint has_zp) {
  const uint tidx = get_group_id(1);
  if (tidx >= tile_count_in[0]) return;
  const uint4 td = tile_desc[tidx];
  const uint e = td.x;
  const uint m0 = td.y;
  const uint m_cnt = td.z;

  __local uint As[2][8][64];  // 4 KiB SLM for 64 x 32 halfs (ZERO weight SLM!)

  const uint bx = get_group_id(0);
  const uint sg = get_sub_group_id();        // 0..31
  const uint lane = get_sub_group_local_id();
  const uint sg_m = sg >> 3;                 // 0..3 -> 16 rows each = BM=64
  const uint sg_n = sg & 7u;                 // 0..7 -> 8 cols each = BN=64

  const uint n0 = bx * 64u + sg_n * 8u;
  const uint K2 = K_pad >> 1;
  const uint K32 = K_pad >> 5;
  const uint num_kg = K_pad / gs;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb = min(n0 >> 3, nb_cnt - 1u);

  __global const uchar* Wg = W_gate_exps + (ulong)e * gate_stride_bytes;
  __global const uchar* Wu = W_up_exps + (ulong)e * up_stride_bytes;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)num_kg * 16ul;
  __global const uint* wg_p1 = (__global const uint*)Wg;
  __global const ushort* wg_p2 = (__global const ushort*)(Wg + p1_bytes);
  __global const ushort* wg_p3 = (__global const ushort*)(Wg + p1_bytes + p2_bytes);
  __global const uint* wu_p1 = (__global const uint*)Wu;
  __global const ushort* wu_p2 = (__global const ushort*)(Wu + p1_bytes);
  __global const ushort* wu_p3 = (__global const ushort*)(Wu + p1_bytes + p2_bytes);

  float8 g0 = (float8)(0.0f), g1 = (float8)(0.0f);
  float8 u0 = (float8)(0.0f), u1 = (float8)(0.0f);

  // 32 SGs collaboratively load 64 rows (2 rows per SG)
  const uint r_ld0 = sg * 2u;
  const uint r_ld1 = r_ld0 + 1u;
  const uint tok0 = (r_ld0 < m_cnt) ? sorted_token_ids[m0 + r_ld0] : 0u;
  const uint tok1 = (r_ld1 < m_cnt) ? sorted_token_ids[m0 + r_ld1] : 0u;
  const uint mb0 = r_ld0 >> 3, r80 = r_ld0 & 7u;
  const uint mb1 = r_ld1 >> 3, r81 = r_ld1 & 7u;
  const uint as_m_base = sg_m * 2u;

  for (uint kb = 0u; kb < K32; ++kb) {
    const uint k2_base = kb * 16u;
    if (r_ld0 < m_cnt) {
      __global const uint* ar = X_f16 + (ulong)tok0 * (ulong)K2 + k2_base;
      As[0][mb0][r80 * 8u + lane] = ar[lane];
      As[1][mb0][r80 * 8u + lane] = ar[8u + lane];
    } else {
      As[0][mb0][r80 * 8u + lane] = 0u;
      As[1][mb0][r80 * 8u + lane] = 0u;
    }
    if (r_ld1 < m_cnt) {
      __global const uint* ar = X_f16 + (ulong)tok1 * (ulong)K2 + k2_base;
      As[0][mb1][r81 * 8u + lane] = ar[lane];
      As[1][mb1][r81 * 8u + lane] = ar[8u + lane];
    } else {
      As[0][mb1][r81 * 8u + lane] = 0u;
      As[1][mb1][r81 * 8u + lane] = 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint kg = (kb * 32u) / gs;
    const ulong sidx = soa_sg8_idx(nb, kg, num_kg, lane);
    const ulong woff = ((ulong)nb * (ulong)K32 + (ulong)kb) * 32ul;

    const int8 a0_lo = as_int8(intel_sub_group_block_read8(&As[0][as_m_base + 0u][0]));
    const int8 a1_lo = as_int8(intel_sub_group_block_read8(&As[0][as_m_base + 1u][0]));
    const int8 a0_hi = as_int8(intel_sub_group_block_read8(&As[1][as_m_base + 0u][0]));
    const int8 a1_hi = as_int8(intel_sub_group_block_read8(&As[1][as_m_base + 1u][0]));

    {
      const ushort sw = wg_p2[sidx];
      const half sc = (has_zp == 2u) ? (half)decode_w4_sw_scale(sw) : as_half(sw);
      const half bias = (has_zp == 2u) ? (half)(-decode_w4_sw_zero(sw) * (float)sc)
                                       : (has_zp ? (half)(-(float)as_half(wg_p3[sidx]))
                                                 : (half)(-8.0f * (float)sc));
      const uint4 w4 = intel_sub_group_block_read4(wg_p1 + woff);
      const int8 blo = (int8)(unpack_u32_nibbles_affine(w4.x, sc, bias),
                              unpack_u32_nibbles_affine(w4.y, sc, bias));
      const int8 bhi = (int8)(unpack_u32_nibbles_affine(w4.z, sc, bias),
                              unpack_u32_nibbles_affine(w4.w, sc, bias));
      g0 = intel_sub_group_f16_f16_matrix_mad_k16(a0_lo, blo, g0);
      g1 = intel_sub_group_f16_f16_matrix_mad_k16(a1_lo, blo, g1);
      g0 = intel_sub_group_f16_f16_matrix_mad_k16(a0_hi, bhi, g0);
      g1 = intel_sub_group_f16_f16_matrix_mad_k16(a1_hi, bhi, g1);
    }
    {
      const ushort sw = wu_p2[sidx];
      const half sc = (has_zp == 2u) ? (half)decode_w4_sw_scale(sw) : as_half(sw);
      const half bias = (has_zp == 2u) ? (half)(-decode_w4_sw_zero(sw) * (float)sc)
                                       : (has_zp ? (half)(-(float)as_half(wu_p3[sidx]))
                                                 : (half)(-8.0f * (float)sc));
      const uint4 w4 = intel_sub_group_block_read4(wu_p1 + woff);
      const int8 blo = (int8)(unpack_u32_nibbles_affine(w4.x, sc, bias),
                              unpack_u32_nibbles_affine(w4.y, sc, bias));
      const int8 bhi = (int8)(unpack_u32_nibbles_affine(w4.z, sc, bias),
                              unpack_u32_nibbles_affine(w4.w, sc, bias));
      u0 = intel_sub_group_f16_f16_matrix_mad_k16(a0_lo, blo, u0);
      u1 = intel_sub_group_f16_f16_matrix_mad_k16(a1_lo, blo, u1);
      u0 = intel_sub_group_f16_f16_matrix_mad_k16(a0_hi, bhi, u0);
      u1 = intel_sub_group_f16_f16_matrix_mad_k16(a1_hi, bhi, u1);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  const uint cn = n0 + lane;
  if (cn < N_pad) {
    const float8 s0 = (cn < N) ? ((g0 / ((float8)(1.0f) + exp(-g0))) * u0) : (float8)(0.0f);
    const float8 s1 = (cn < N) ? ((g1 / ((float8)(1.0f) + exp(-g1))) * u1) : (float8)(0.0f);
    const uint ro0 = sg_m * 16u;
    __global half* mp0 = (__global half*)Mid_f16 + (ulong)(m0 + ro0) * (ulong)N_pad + (ulong)cn;
    if (ro0 + 0u < m_cnt) mp0[0u * N_pad] = (half)s0.s0;
    if (ro0 + 1u < m_cnt) mp0[1u * N_pad] = (half)s0.s1;
    if (ro0 + 2u < m_cnt) mp0[2u * N_pad] = (half)s0.s2;
    if (ro0 + 3u < m_cnt) mp0[3u * N_pad] = (half)s0.s3;
    if (ro0 + 4u < m_cnt) mp0[4u * N_pad] = (half)s0.s4;
    if (ro0 + 5u < m_cnt) mp0[5u * N_pad] = (half)s0.s5;
    if (ro0 + 6u < m_cnt) mp0[6u * N_pad] = (half)s0.s6;
    if (ro0 + 7u < m_cnt) mp0[7u * N_pad] = (half)s0.s7;
    const uint ro1 = ro0 + 8u;
    __global half* mp1 = (__global half*)Mid_f16 + (ulong)(m0 + ro1) * (ulong)N_pad + (ulong)cn;
    if (ro1 + 0u < m_cnt) mp1[0u * N_pad] = (half)s1.s0;
    if (ro1 + 1u < m_cnt) mp1[1u * N_pad] = (half)s1.s1;
    if (ro1 + 2u < m_cnt) mp1[2u * N_pad] = (half)s1.s2;
    if (ro1 + 3u < m_cnt) mp1[3u * N_pad] = (half)s1.s3;
    if (ro1 + 4u < m_cnt) mp1[4u * N_pad] = (half)s1.s4;
    if (ro1 + 5u < m_cnt) mp1[5u * N_pad] = (half)s1.s5;
    if (ro1 + 6u < m_cnt) mp1[6u * N_pad] = (half)s1.s6;
    if (ro1 + 7u < m_cnt) mp1[7u * N_pad] = (half)s1.s7;
  }
}

// --- 2a. Down -> Out_f16, BM=32, BN=128 (16 SGs: 2 M x 8 N, 16x16 / SG, 0 spills!) ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void moe_dn_w4a16_m32(__global const uchar* __restrict__ W_down_exps,
                               ulong down_stride_bytes,
                               __global const uint* __restrict__ Mid_f16,
                               __global half* __restrict__ Out_f16,
                               __global const uint4* __restrict__ tile_desc,
                               __global const uint* __restrict__ tile_count_in,
                               uint N, uint K_pad, uint gs, uint has_zp) {
  const uint tidx = get_group_id(1);
  if (tidx >= tile_count_in[0]) return;
  const uint4 td = tile_desc[tidx];
  const uint e = td.x;
  const uint m0 = td.y;
  const uint m_cnt = td.z;

  __local uint As[2][4][64];  // 2 KiB SLM

  const uint bx = get_group_id(0);
  const uint sg = get_sub_group_id();        // 0..15
  const uint lane = get_sub_group_local_id();
  const uint sg_m = sg >> 3;                 // 0..1
  const uint sg_n = sg & 7u;                 // 0..7 -> 16 cols each = BN=128

  const uint n0 = bx * 128u + sg_n * 16u;
  const uint K2 = K_pad >> 1;
  const uint K32 = K_pad >> 5;
  const uint num_kg = K_pad / gs;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u);
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u);

  __global const uchar* Wd = W_down_exps + (ulong)e * down_stride_bytes;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)num_kg * 16ul;
  __global const uint* p1 = (__global const uint*)Wd;
  __global const ushort* p2 = (__global const ushort*)(Wd + p1_bytes);
  __global const ushort* p3 = (__global const ushort*)(Wd + p1_bytes + p2_bytes);

  float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f);
  float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f);

  const uint r_ld0 = sg * 2u;
  const uint r_ld1 = r_ld0 + 1u;
  const uint mb0 = r_ld0 >> 3, r80 = r_ld0 & 7u;
  const uint mb1 = r_ld1 >> 3, r81 = r_ld1 & 7u;
  const uint as_m_base = sg_m * 2u;

  for (uint kb = 0u; kb < K32; ++kb) {
    const uint k2_base = kb * 16u;
    if (r_ld0 < m_cnt) {
      __global const uint* ar = Mid_f16 + (ulong)(m0 + r_ld0) * (ulong)K2 + k2_base;
      As[0][mb0][r80 * 8u + lane] = ar[lane];
      As[1][mb0][r80 * 8u + lane] = ar[8u + lane];
    } else {
      As[0][mb0][r80 * 8u + lane] = 0u;
      As[1][mb0][r80 * 8u + lane] = 0u;
    }
    if (r_ld1 < m_cnt) {
      __global const uint* ar = Mid_f16 + (ulong)(m0 + r_ld1) * (ulong)K2 + k2_base;
      As[0][mb1][r81 * 8u + lane] = ar[lane];
      As[1][mb1][r81 * 8u + lane] = ar[8u + lane];
    } else {
      As[0][mb1][r81 * 8u + lane] = 0u;
      As[1][mb1][r81 * 8u + lane] = 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint kg = (kb * 32u) / gs;
    const int8 a0_lo = as_int8(intel_sub_group_block_read8(&As[0][as_m_base + 0u][0]));
    const int8 a1_lo = as_int8(intel_sub_group_block_read8(&As[0][as_m_base + 1u][0]));
    const int8 a0_hi = as_int8(intel_sub_group_block_read8(&As[1][as_m_base + 0u][0]));
    const int8 a1_hi = as_int8(intel_sub_group_block_read8(&As[1][as_m_base + 1u][0]));

    {
      const ulong sidx = soa_sg8_idx(nb0, kg, num_kg, lane);
      const ushort sw = p2[sidx];
      const half sc = (has_zp == 2u) ? (half)decode_w4_sw_scale(sw) : as_half(sw);
      const half bias = (has_zp == 2u) ? (half)(-decode_w4_sw_zero(sw) * (float)sc)
                                       : (has_zp ? (half)(-(float)as_half(p3[sidx]))
                                                 : (half)(-8.0f * (float)sc));
      const uint4 w4 = intel_sub_group_block_read4(p1 + ((ulong)nb0 * (ulong)K32 + (ulong)kb) * 32ul);
      const int8 blo = (int8)(unpack_u32_nibbles_affine(w4.x, sc, bias),
                              unpack_u32_nibbles_affine(w4.y, sc, bias));
      const int8 bhi = (int8)(unpack_u32_nibbles_affine(w4.z, sc, bias),
                              unpack_u32_nibbles_affine(w4.w, sc, bias));
      c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0_lo, blo, c00);
      c10 = intel_sub_group_f16_f16_matrix_mad_k16(a1_lo, blo, c10);
      c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0_hi, bhi, c00);
      c10 = intel_sub_group_f16_f16_matrix_mad_k16(a1_hi, bhi, c10);
    }
    {
      const ulong sidx = soa_sg8_idx(nb1, kg, num_kg, lane);
      const ushort sw = p2[sidx];
      const half sc = (has_zp == 2u) ? (half)decode_w4_sw_scale(sw) : as_half(sw);
      const half bias = (has_zp == 2u) ? (half)(-decode_w4_sw_zero(sw) * (float)sc)
                                       : (has_zp ? (half)(-(float)as_half(p3[sidx]))
                                                 : (half)(-8.0f * (float)sc));
      const uint4 w4 = intel_sub_group_block_read4(p1 + ((ulong)nb1 * (ulong)K32 + (ulong)kb) * 32ul);
      const int8 blo = (int8)(unpack_u32_nibbles_affine(w4.x, sc, bias),
                              unpack_u32_nibbles_affine(w4.y, sc, bias));
      const int8 bhi = (int8)(unpack_u32_nibbles_affine(w4.z, sc, bias),
                              unpack_u32_nibbles_affine(w4.w, sc, bias));
      c01 = intel_sub_group_f16_f16_matrix_mad_k16(a0_lo, blo, c01);
      c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1_lo, blo, c11);
      c01 = intel_sub_group_f16_f16_matrix_mad_k16(a0_hi, bhi, c01);
      c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1_hi, bhi, c11);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  const uint ro0 = sg_m * 16u;
  const uint ro1 = ro0 + 8u;
  const uint cn0 = n0 + lane;
  const uint cn1 = cn0 + 8u;
  if (cn0 < N) {
    __global half* p = Out_f16 + (ulong)(m0 + ro0) * (ulong)N + (ulong)cn0;
    if (ro0 + 0u < m_cnt) p[0u * N] = (half)c00.s0;
    if (ro0 + 1u < m_cnt) p[1u * N] = (half)c00.s1;
    if (ro0 + 2u < m_cnt) p[2u * N] = (half)c00.s2;
    if (ro0 + 3u < m_cnt) p[3u * N] = (half)c00.s3;
    if (ro0 + 4u < m_cnt) p[4u * N] = (half)c00.s4;
    if (ro0 + 5u < m_cnt) p[5u * N] = (half)c00.s5;
    if (ro0 + 6u < m_cnt) p[6u * N] = (half)c00.s6;
    if (ro0 + 7u < m_cnt) p[7u * N] = (half)c00.s7;
    __global half* q = Out_f16 + (ulong)(m0 + ro1) * (ulong)N + (ulong)cn0;
    if (ro1 + 0u < m_cnt) q[0u * N] = (half)c10.s0;
    if (ro1 + 1u < m_cnt) q[1u * N] = (half)c10.s1;
    if (ro1 + 2u < m_cnt) q[2u * N] = (half)c10.s2;
    if (ro1 + 3u < m_cnt) q[3u * N] = (half)c10.s3;
    if (ro1 + 4u < m_cnt) q[4u * N] = (half)c10.s4;
    if (ro1 + 5u < m_cnt) q[5u * N] = (half)c10.s5;
    if (ro1 + 6u < m_cnt) q[6u * N] = (half)c10.s6;
    if (ro1 + 7u < m_cnt) q[7u * N] = (half)c10.s7;
  }
  if (cn1 < N) {
    __global half* p = Out_f16 + (ulong)(m0 + ro0) * (ulong)N + (ulong)cn1;
    if (ro0 + 0u < m_cnt) p[0u * N] = (half)c01.s0;
    if (ro0 + 1u < m_cnt) p[1u * N] = (half)c01.s1;
    if (ro0 + 2u < m_cnt) p[2u * N] = (half)c01.s2;
    if (ro0 + 3u < m_cnt) p[3u * N] = (half)c01.s3;
    if (ro0 + 4u < m_cnt) p[4u * N] = (half)c01.s4;
    if (ro0 + 5u < m_cnt) p[5u * N] = (half)c01.s5;
    if (ro0 + 6u < m_cnt) p[6u * N] = (half)c01.s6;
    if (ro0 + 7u < m_cnt) p[7u * N] = (half)c01.s7;
    __global half* q = Out_f16 + (ulong)(m0 + ro1) * (ulong)N + (ulong)cn1;
    if (ro1 + 0u < m_cnt) q[0u * N] = (half)c11.s0;
    if (ro1 + 1u < m_cnt) q[1u * N] = (half)c11.s1;
    if (ro1 + 2u < m_cnt) q[2u * N] = (half)c11.s2;
    if (ro1 + 3u < m_cnt) q[3u * N] = (half)c11.s3;
    if (ro1 + 4u < m_cnt) q[4u * N] = (half)c11.s4;
    if (ro1 + 5u < m_cnt) q[5u * N] = (half)c11.s5;
    if (ro1 + 6u < m_cnt) q[6u * N] = (half)c11.s6;
    if (ro1 + 7u < m_cnt) q[7u * N] = (half)c11.s7;
  }
}

// --- 2b. Down -> Out_f16, BM=64, BN=128 (32 SGs: 4 M x 8 N, 16x16 / SG, 0 spills!) ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void moe_dn_w4a16_m64(__global const uchar* __restrict__ W_down_exps,
                               ulong down_stride_bytes,
                               __global const uint* __restrict__ Mid_f16,
                               __global half* __restrict__ Out_f16,
                               __global const uint4* __restrict__ tile_desc,
                               __global const uint* __restrict__ tile_count_in,
                               uint N, uint K_pad, uint gs, uint has_zp) {
  const uint tidx = get_group_id(1);
  if (tidx >= tile_count_in[0]) return;
  const uint4 td = tile_desc[tidx];
  const uint e = td.x;
  const uint m0 = td.y;
  const uint m_cnt = td.z;

  __local uint As[2][8][64];  // 4 KiB SLM

  const uint bx = get_group_id(0);
  const uint sg = get_sub_group_id();        // 0..31
  const uint lane = get_sub_group_local_id();
  const uint sg_m = sg >> 3;                 // 0..3
  const uint sg_n = sg & 7u;                 // 0..7 -> 16 cols each = BN=128

  const uint n0 = bx * 128u + sg_n * 16u;
  const uint K2 = K_pad >> 1;
  const uint K32 = K_pad >> 5;
  const uint num_kg = K_pad / gs;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u);
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u);

  __global const uchar* Wd = W_down_exps + (ulong)e * down_stride_bytes;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)num_kg * 16ul;
  __global const uint* p1 = (__global const uint*)Wd;
  __global const ushort* p2 = (__global const ushort*)(Wd + p1_bytes);
  __global const ushort* p3 = (__global const ushort*)(Wd + p1_bytes + p2_bytes);

  float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f);
  float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f);

  const uint r_ld0 = sg * 2u;
  const uint r_ld1 = r_ld0 + 1u;
  const uint mb0 = r_ld0 >> 3, r80 = r_ld0 & 7u;
  const uint mb1 = r_ld1 >> 3, r81 = r_ld1 & 7u;
  const uint as_m_base = sg_m * 2u;

  for (uint kb = 0u; kb < K32; ++kb) {
    const uint k2_base = kb * 16u;
    if (r_ld0 < m_cnt) {
      __global const uint* ar = Mid_f16 + (ulong)(m0 + r_ld0) * (ulong)K2 + k2_base;
      As[0][mb0][r80 * 8u + lane] = ar[lane];
      As[1][mb0][r80 * 8u + lane] = ar[8u + lane];
    } else {
      As[0][mb0][r80 * 8u + lane] = 0u;
      As[1][mb0][r80 * 8u + lane] = 0u;
    }
    if (r_ld1 < m_cnt) {
      __global const uint* ar = Mid_f16 + (ulong)(m0 + r_ld1) * (ulong)K2 + k2_base;
      As[0][mb1][r81 * 8u + lane] = ar[lane];
      As[1][mb1][r81 * 8u + lane] = ar[8u + lane];
    } else {
      As[0][mb1][r81 * 8u + lane] = 0u;
      As[1][mb1][r81 * 8u + lane] = 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint kg = (kb * 32u) / gs;
    const int8 a0_lo = as_int8(intel_sub_group_block_read8(&As[0][as_m_base + 0u][0]));
    const int8 a1_lo = as_int8(intel_sub_group_block_read8(&As[0][as_m_base + 1u][0]));
    const int8 a0_hi = as_int8(intel_sub_group_block_read8(&As[1][as_m_base + 0u][0]));
    const int8 a1_hi = as_int8(intel_sub_group_block_read8(&As[1][as_m_base + 1u][0]));

    {
      const ulong sidx = soa_sg8_idx(nb0, kg, num_kg, lane);
      const ushort sw = p2[sidx];
      const half sc = (has_zp == 2u) ? (half)decode_w4_sw_scale(sw) : as_half(sw);
      const half bias = (has_zp == 2u) ? (half)(-decode_w4_sw_zero(sw) * (float)sc)
                                       : (has_zp ? (half)(-(float)as_half(p3[sidx]))
                                                 : (half)(-8.0f * (float)sc));
      const uint4 w4 = intel_sub_group_block_read4(p1 + ((ulong)nb0 * (ulong)K32 + (ulong)kb) * 32ul);
      const int8 blo = (int8)(unpack_u32_nibbles_affine(w4.x, sc, bias),
                              unpack_u32_nibbles_affine(w4.y, sc, bias));
      const int8 bhi = (int8)(unpack_u32_nibbles_affine(w4.z, sc, bias),
                              unpack_u32_nibbles_affine(w4.w, sc, bias));
      c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0_lo, blo, c00);
      c10 = intel_sub_group_f16_f16_matrix_mad_k16(a1_lo, blo, c10);
      c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0_hi, bhi, c00);
      c10 = intel_sub_group_f16_f16_matrix_mad_k16(a1_hi, bhi, c10);
    }
    {
      const ulong sidx = soa_sg8_idx(nb1, kg, num_kg, lane);
      const ushort sw = p2[sidx];
      const half sc = (has_zp == 2u) ? (half)decode_w4_sw_scale(sw) : as_half(sw);
      const half bias = (has_zp == 2u) ? (half)(-decode_w4_sw_zero(sw) * (float)sc)
                                       : (has_zp ? (half)(-(float)as_half(p3[sidx]))
                                                 : (half)(-8.0f * (float)sc));
      const uint4 w4 = intel_sub_group_block_read4(p1 + ((ulong)nb1 * (ulong)K32 + (ulong)kb) * 32ul);
      const int8 blo = (int8)(unpack_u32_nibbles_affine(w4.x, sc, bias),
                              unpack_u32_nibbles_affine(w4.y, sc, bias));
      const int8 bhi = (int8)(unpack_u32_nibbles_affine(w4.z, sc, bias),
                              unpack_u32_nibbles_affine(w4.w, sc, bias));
      c01 = intel_sub_group_f16_f16_matrix_mad_k16(a0_lo, blo, c01);
      c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1_lo, blo, c11);
      c01 = intel_sub_group_f16_f16_matrix_mad_k16(a0_hi, bhi, c01);
      c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1_hi, bhi, c11);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  const uint ro0 = sg_m * 16u;
  const uint ro1 = ro0 + 8u;
  const uint cn0 = n0 + lane;
  const uint cn1 = cn0 + 8u;
  if (cn0 < N) {
    __global half* p = Out_f16 + (ulong)(m0 + ro0) * (ulong)N + (ulong)cn0;
    if (ro0 + 0u < m_cnt) p[0u * N] = (half)c00.s0;
    if (ro0 + 1u < m_cnt) p[1u * N] = (half)c00.s1;
    if (ro0 + 2u < m_cnt) p[2u * N] = (half)c00.s2;
    if (ro0 + 3u < m_cnt) p[3u * N] = (half)c00.s3;
    if (ro0 + 4u < m_cnt) p[4u * N] = (half)c00.s4;
    if (ro0 + 5u < m_cnt) p[5u * N] = (half)c00.s5;
    if (ro0 + 6u < m_cnt) p[6u * N] = (half)c00.s6;
    if (ro0 + 7u < m_cnt) p[7u * N] = (half)c00.s7;
    __global half* q = Out_f16 + (ulong)(m0 + ro1) * (ulong)N + (ulong)cn0;
    if (ro1 + 0u < m_cnt) q[0u * N] = (half)c10.s0;
    if (ro1 + 1u < m_cnt) q[1u * N] = (half)c10.s1;
    if (ro1 + 2u < m_cnt) q[2u * N] = (half)c10.s2;
    if (ro1 + 3u < m_cnt) q[3u * N] = (half)c10.s3;
    if (ro1 + 4u < m_cnt) q[4u * N] = (half)c10.s4;
    if (ro1 + 5u < m_cnt) q[5u * N] = (half)c10.s5;
    if (ro1 + 6u < m_cnt) q[6u * N] = (half)c10.s6;
    if (ro1 + 7u < m_cnt) q[7u * N] = (half)c10.s7;
  }
  if (cn1 < N) {
    __global half* p = Out_f16 + (ulong)(m0 + ro0) * (ulong)N + (ulong)cn1;
    if (ro0 + 0u < m_cnt) p[0u * N] = (half)c01.s0;
    if (ro0 + 1u < m_cnt) p[1u * N] = (half)c01.s1;
    if (ro0 + 2u < m_cnt) p[2u * N] = (half)c01.s2;
    if (ro0 + 3u < m_cnt) p[3u * N] = (half)c01.s3;
    if (ro0 + 4u < m_cnt) p[4u * N] = (half)c01.s4;
    if (ro0 + 5u < m_cnt) p[5u * N] = (half)c01.s5;
    if (ro0 + 6u < m_cnt) p[6u * N] = (half)c01.s6;
    if (ro0 + 7u < m_cnt) p[7u * N] = (half)c01.s7;
    __global half* q = Out_f16 + (ulong)(m0 + ro1) * (ulong)N + (ulong)cn1;
    if (ro1 + 0u < m_cnt) q[0u * N] = (half)c11.s0;
    if (ro1 + 1u < m_cnt) q[1u * N] = (half)c11.s1;
    if (ro1 + 2u < m_cnt) q[2u * N] = (half)c11.s2;
    if (ro1 + 3u < m_cnt) q[3u * N] = (half)c11.s3;
    if (ro1 + 4u < m_cnt) q[4u * N] = (half)c11.s4;
    if (ro1 + 5u < m_cnt) q[5u * N] = (half)c11.s5;
    if (ro1 + 6u < m_cnt) q[6u * N] = (half)c11.s6;
    if (ro1 + 7u < m_cnt) q[7u * N] = (half)c11.s7;
  }
}
