#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#include "xe_quant_dequant.h"

// ============================================================================
// ARCJet v1.4 T49 — 128-GRF High-Occupancy Small-M Split-K Dense XMX Kernels
//   Compiled WITHOUT -ze-opt-large-register-file and WITH -cl-load-cache-default=5
//   so batched multi-agent decode (M=8..32) saturates all 8 Xe-cores at 8 threads/EU
//   with ZERO GRF spills (~68 GRFs/SG: BM=16, BN=32, 4 SGs -> 16x8 = 2 float8/SG!).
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

inline int4 unpack_u32_i8_scale_f16(uint w0, uint w1, half sc) {
  const half2 s2 = (half2)(sc);
  const char4 c0 = as_char4(w0);
  const char4 c1 = as_char4(w1);
  const half2 h0 = s2 * (half2)((half)c0.x, (half)c0.y);
  const half2 h1 = s2 * (half2)((half)c0.z, (half)c0.w);
  const half2 h2 = s2 * (half2)((half)c1.x, (half)c1.y);
  const half2 h3 = s2 * (half2)((half)c1.z, (half)c1.w);
  return (int4)(as_int(h0), as_int(h1), as_int(h2), as_int(h3));
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_small_m_w4a16_splitk_bn32(__global const uchar* __restrict__ W,
                                             __global const uint* __restrict__ A_f16,
                                             __global float* __restrict__ Partial,
                                             uint M, uint N, uint K_pad,
                                             uint gs, uint has_zp, uint split_k) {
  __local uint As[2][2][64];  // 1 KiB SLM: [lo/hi][m_blk=0..1][8 rows x 8 uints]
  const uint by = get_group_id(0);
  const uint bx = get_group_id(1);
  const uint ks = get_group_id(2);
  const uint sg = get_sub_group_id();        // 0..3 -> 4 N-blocks of 8 = BN=32
  const uint lane = get_sub_group_local_id();

  const uint m0 = by * 16u;
  const uint n0 = bx * 32u + sg * 8u;
  const uint K2 = K_pad >> 1;
  const uint K32 = K_pad >> 5;
  const uint num_kg = K_pad / gs;
  const uint kb_start = (ks * K32) / split_k;
  const uint kb_end = ((ks + 1u) * K32) / split_k;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb = min(n0 >> 3, nb_cnt - 1u);

  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)num_kg * 16ul;
  __global const uint* p1 = (__global const uint*)W;
  __global const ushort* p2 = (__global const ushort*)(W + p1_bytes);
  __global const ushort* p3 = (__global const ushort*)(W + p1_bytes + p2_bytes);

  float8 c0 = (float8)(0.0f);
  float8 c1 = (float8)(0.0f);

  for (uint kb = kb_start; kb < kb_end; ++kb) {
    const uint k2_base = kb * 16u;
    // 4 SGs collaboratively load 16 rows (4 rows per SG)
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      const uint lr = sg * 4u + r;
      const uint mr = m0 + lr;
      const uint mb = lr >> 3;
      const uint r8 = lr & 7u;
      if (mr < M) {
        __global const uint* ar = A_f16 + (ulong)mr * (ulong)K2 + k2_base;
        As[0][mb][r8 * 8u + lane] = ar[lane];
        As[1][mb][r8 * 8u + lane] = ar[8u + lane];
      } else {
        As[0][mb][r8 * 8u + lane] = 0u;
        As[1][mb][r8 * 8u + lane] = 0u;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint kg = (kb * 32u) / gs;
    const ulong sidx = soa_sg8_idx(nb, kg, num_kg, lane);
    const half sc = as_half(p2[sidx]);
    const half bias = has_zp ? (half)(-(float)as_half(p3[sidx])) : (half)(-8.0f * (float)sc);
    const uint4 w4 = intel_sub_group_block_read4(p1 + ((ulong)nb * (ulong)K32 + (ulong)kb) * 32ul);

    const int8 blo = (int8)(unpack_u32_nibbles_affine(w4.x, sc, bias),
                            unpack_u32_nibbles_affine(w4.y, sc, bias));
    const int8 a0_lo = as_int8(intel_sub_group_block_read8(&As[0][0][0]));
    const int8 a1_lo = as_int8(intel_sub_group_block_read8(&As[0][1][0]));
    c0 = intel_sub_group_f16_f16_matrix_mad_k16(a0_lo, blo, c0);
    c1 = intel_sub_group_f16_f16_matrix_mad_k16(a1_lo, blo, c1);

    const int8 bhi = (int8)(unpack_u32_nibbles_affine(w4.z, sc, bias),
                            unpack_u32_nibbles_affine(w4.w, sc, bias));
    const int8 a0_hi = as_int8(intel_sub_group_block_read8(&As[1][0][0]));
    const int8 a1_hi = as_int8(intel_sub_group_block_read8(&As[1][1][0]));
    c0 = intel_sub_group_f16_f16_matrix_mad_k16(a0_hi, bhi, c0);
    c1 = intel_sub_group_f16_f16_matrix_mad_k16(a1_hi, bhi, c1);
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  __global float* Pout = Partial + (ulong)ks * (ulong)M * (ulong)N;
  const uint cn = n0 + lane;
  if (cn < N) {
    if (m0 + 0u < M) Pout[(ulong)(m0 + 0u) * (ulong)N + cn] = c0.s0;
    if (m0 + 1u < M) Pout[(ulong)(m0 + 1u) * (ulong)N + cn] = c0.s1;
    if (m0 + 2u < M) Pout[(ulong)(m0 + 2u) * (ulong)N + cn] = c0.s2;
    if (m0 + 3u < M) Pout[(ulong)(m0 + 3u) * (ulong)N + cn] = c0.s3;
    if (m0 + 4u < M) Pout[(ulong)(m0 + 4u) * (ulong)N + cn] = c0.s4;
    if (m0 + 5u < M) Pout[(ulong)(m0 + 5u) * (ulong)N + cn] = c0.s5;
    if (m0 + 6u < M) Pout[(ulong)(m0 + 6u) * (ulong)N + cn] = c0.s6;
    if (m0 + 7u < M) Pout[(ulong)(m0 + 7u) * (ulong)N + cn] = c0.s7;
    if (m0 + 8u < M) Pout[(ulong)(m0 + 8u) * (ulong)N + cn] = c1.s0;
    if (m0 + 9u < M) Pout[(ulong)(m0 + 9u) * (ulong)N + cn] = c1.s1;
    if (m0 + 10u < M) Pout[(ulong)(m0 + 10u) * (ulong)N + cn] = c1.s2;
    if (m0 + 11u < M) Pout[(ulong)(m0 + 11u) * (ulong)N + cn] = c1.s3;
    if (m0 + 12u < M) Pout[(ulong)(m0 + 12u) * (ulong)N + cn] = c1.s4;
    if (m0 + 13u < M) Pout[(ulong)(m0 + 13u) * (ulong)N + cn] = c1.s5;
    if (m0 + 14u < M) Pout[(ulong)(m0 + 14u) * (ulong)N + cn] = c1.s6;
    if (m0 + 15u < M) Pout[(ulong)(m0 + 15u) * (ulong)N + cn] = c1.s7;
  }
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_small_m_w8a16_splitk_bn32(__global const uchar* __restrict__ W,
                                             __global const uint* __restrict__ A_f16,
                                             __global float* __restrict__ Partial,
                                             uint M, uint N, uint K_pad,
                                             uint gs, uint split_k) {
  __local uint As[2][2][64];
  const uint by = get_group_id(0);
  const uint bx = get_group_id(1);
  const uint ks = get_group_id(2);
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();

  const uint m0 = by * 16u;
  const uint n0 = bx * 32u + sg * 8u;
  const uint K2 = K_pad >> 1;
  const uint K32 = K_pad >> 5;
  const uint num_kg = K_pad / gs;
  const uint kb_start = (ks * K32) / split_k;
  const uint kb_end = ((ks + 1u) * K32) / split_k;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb = min(n0 >> 3, nb_cnt - 1u);

  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 256ul;
  __global const uint* p1 = (__global const uint*)W;
  __global const ushort* p2 = (__global const ushort*)(W + p1_bytes);

  float8 c0 = (float8)(0.0f);
  float8 c1 = (float8)(0.0f);

  for (uint kb = kb_start; kb < kb_end; ++kb) {
    const uint k2_base = kb * 16u;
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      const uint lr = sg * 4u + r;
      const uint mr = m0 + lr;
      const uint mb = lr >> 3;
      const uint r8 = lr & 7u;
      if (mr < M) {
        __global const uint* ar = A_f16 + (ulong)mr * (ulong)K2 + k2_base;
        As[0][mb][r8 * 8u + lane] = ar[lane];
        As[1][mb][r8 * 8u + lane] = ar[8u + lane];
      } else {
        As[0][mb][r8 * 8u + lane] = 0u;
        As[1][mb][r8 * 8u + lane] = 0u;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint kg = (kb * 32u) / gs;
    const half sc = as_half(p2[soa_sg8_idx(nb, kg, num_kg, lane)]);
    const uint8 w8 = intel_sub_group_block_read8(p1 + ((ulong)nb * (ulong)K32 + (ulong)kb) * 64ul);

    const int8 blo = (int8)(unpack_u32_i8_scale_f16(w8.s0, w8.s1, sc),
                            unpack_u32_i8_scale_f16(w8.s2, w8.s3, sc));
    const int8 a0_lo = as_int8(intel_sub_group_block_read8(&As[0][0][0]));
    const int8 a1_lo = as_int8(intel_sub_group_block_read8(&As[0][1][0]));
    c0 = intel_sub_group_f16_f16_matrix_mad_k16(a0_lo, blo, c0);
    c1 = intel_sub_group_f16_f16_matrix_mad_k16(a1_lo, blo, c1);

    const int8 bhi = (int8)(unpack_u32_i8_scale_f16(w8.s4, w8.s5, sc),
                            unpack_u32_i8_scale_f16(w8.s6, w8.s7, sc));
    const int8 a0_hi = as_int8(intel_sub_group_block_read8(&As[1][0][0]));
    const int8 a1_hi = as_int8(intel_sub_group_block_read8(&As[1][1][0]));
    c0 = intel_sub_group_f16_f16_matrix_mad_k16(a0_hi, bhi, c0);
    c1 = intel_sub_group_f16_f16_matrix_mad_k16(a1_hi, bhi, c1);
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  __global float* Pout = Partial + (ulong)ks * (ulong)M * (ulong)N;
  const uint cn = n0 + lane;
  if (cn < N) {
    if (m0 + 0u < M) Pout[(ulong)(m0 + 0u) * (ulong)N + cn] = c0.s0;
    if (m0 + 1u < M) Pout[(ulong)(m0 + 1u) * (ulong)N + cn] = c0.s1;
    if (m0 + 2u < M) Pout[(ulong)(m0 + 2u) * (ulong)N + cn] = c0.s2;
    if (m0 + 3u < M) Pout[(ulong)(m0 + 3u) * (ulong)N + cn] = c0.s3;
    if (m0 + 4u < M) Pout[(ulong)(m0 + 4u) * (ulong)N + cn] = c0.s4;
    if (m0 + 5u < M) Pout[(ulong)(m0 + 5u) * (ulong)N + cn] = c0.s5;
    if (m0 + 6u < M) Pout[(ulong)(m0 + 6u) * (ulong)N + cn] = c0.s6;
    if (m0 + 7u < M) Pout[(ulong)(m0 + 7u) * (ulong)N + cn] = c0.s7;
    if (m0 + 8u < M) Pout[(ulong)(m0 + 8u) * (ulong)N + cn] = c1.s0;
    if (m0 + 9u < M) Pout[(ulong)(m0 + 9u) * (ulong)N + cn] = c1.s1;
    if (m0 + 10u < M) Pout[(ulong)(m0 + 10u) * (ulong)N + cn] = c1.s2;
    if (m0 + 11u < M) Pout[(ulong)(m0 + 11u) * (ulong)N + cn] = c1.s3;
    if (m0 + 12u < M) Pout[(ulong)(m0 + 12u) * (ulong)N + cn] = c1.s4;
    if (m0 + 13u < M) Pout[(ulong)(m0 + 13u) * (ulong)N + cn] = c1.s5;
    if (m0 + 14u < M) Pout[(ulong)(m0 + 14u) * (ulong)N + cn] = c1.s6;
    if (m0 + 15u < M) Pout[(ulong)(m0 + 15u) * (ulong)N + cn] = c1.s7;
  }
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_small_m_fp16_splitk_bn32(__global const uint* __restrict__ B_vnni2,
                                            __global const uint* __restrict__ A_f16,
                                            __global float* __restrict__ Partial,
                                            uint M, uint N, uint K_pad, uint split_k) {
  __local uint As[2][64];
  const uint by = get_group_id(0);
  const uint bx = get_group_id(1);
  const uint ks = get_group_id(2);
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();

  const uint m0 = by * 16u;
  const uint n0 = bx * 32u + sg * 8u;
  const uint K2 = K_pad >> 1;
  const uint K16 = K_pad >> 4;
  const uint kb_start = (ks * K16) / split_k;
  const uint kb_end = ((ks + 1u) * K16) / split_k;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb = min(n0 >> 3, nb_cnt - 1u);
  __global const uint* Bp = B_vnni2 + (ulong)nb * (ulong)K16 * 64ul;

  float8 c0 = (float8)(0.0f);
  float8 c1 = (float8)(0.0f);

  for (uint kb = kb_start; kb < kb_end; ++kb) {
    const uint k2_base = kb * 8u;
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      const uint lr = sg * 4u + r;
      const uint mr = m0 + lr;
      const uint mb = lr >> 3;
      const uint r8 = lr & 7u;
      As[mb][r8 * 8u + lane] = (mr < M) ? A_f16[(ulong)mr * (ulong)K2 + k2_base + lane] : 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int8 a0 = as_int8(intel_sub_group_block_read8(&As[0][0]));
    const int8 a1 = as_int8(intel_sub_group_block_read8(&As[1][0]));
    const int8 b0 = as_int8(intel_sub_group_block_read8(Bp + (ulong)kb * 64ul));
    c0 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b0, c0);
    c1 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b0, c1);
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  __global float* Pout = Partial + (ulong)ks * (ulong)M * (ulong)N;
  const uint cn = n0 + lane;
  if (cn < N) {
    if (m0 + 0u < M) Pout[(ulong)(m0 + 0u) * (ulong)N + cn] = c0.s0;
    if (m0 + 1u < M) Pout[(ulong)(m0 + 1u) * (ulong)N + cn] = c0.s1;
    if (m0 + 2u < M) Pout[(ulong)(m0 + 2u) * (ulong)N + cn] = c0.s2;
    if (m0 + 3u < M) Pout[(ulong)(m0 + 3u) * (ulong)N + cn] = c0.s3;
    if (m0 + 4u < M) Pout[(ulong)(m0 + 4u) * (ulong)N + cn] = c0.s4;
    if (m0 + 5u < M) Pout[(ulong)(m0 + 5u) * (ulong)N + cn] = c0.s5;
    if (m0 + 6u < M) Pout[(ulong)(m0 + 6u) * (ulong)N + cn] = c0.s6;
    if (m0 + 7u < M) Pout[(ulong)(m0 + 7u) * (ulong)N + cn] = c0.s7;
    if (m0 + 8u < M) Pout[(ulong)(m0 + 8u) * (ulong)N + cn] = c1.s0;
    if (m0 + 9u < M) Pout[(ulong)(m0 + 9u) * (ulong)N + cn] = c1.s1;
    if (m0 + 10u < M) Pout[(ulong)(m0 + 10u) * (ulong)N + cn] = c1.s2;
    if (m0 + 11u < M) Pout[(ulong)(m0 + 11u) * (ulong)N + cn] = c1.s3;
    if (m0 + 12u < M) Pout[(ulong)(m0 + 12u) * (ulong)N + cn] = c1.s4;
    if (m0 + 13u < M) Pout[(ulong)(m0 + 13u) * (ulong)N + cn] = c1.s5;
    if (m0 + 14u < M) Pout[(ulong)(m0 + 14u) * (ulong)N + cn] = c1.s6;
    if (m0 + 15u < M) Pout[(ulong)(m0 + 15u) * (ulong)N + cn] = c1.s7;
  }
}

__kernel void gemm_small_m_splitk_reduce(__global const float* __restrict__ Partial,
                                         __global float* __restrict__ C,
                                         uint count, uint split_k,
                                         float alpha, float beta) {
  const uint idx = get_global_id(0);
  if (idx >= count) return;
  float sum = 0.0f;
  for (uint s = 0u; s < split_k; ++s) {
    sum += Partial[(ulong)s * (ulong)count + (ulong)idx];
  }
  if (beta == 0.0f) {
    C[idx] = alpha * sum;
  } else {
    C[idx] = fma(alpha, sum, beta * C[idx]);
  }
}
