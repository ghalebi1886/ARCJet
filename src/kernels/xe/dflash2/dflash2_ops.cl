#ifndef ARCJET_CL_HOST_EMU
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#include "xe_quant_dequant.h"

inline half2 df2_make_half2(half a, half b) { return (half2)(a, b); }
inline half2 df2_splat_half2(half s) { return (half2)(s); }
inline int4 df2_make_int4(int a, int b, int c, int d) { return (int4)(a, b, c, d); }
inline int8 df2_make_int8(int4 lo, int4 hi) { return (int8)(lo, hi); }
inline float8 df2_zero_float8(void) { return (float8)(0.0f); }
inline float df2_bf16_to_f32(ushort b) { return as_float(((uint)b) << 16); }
#endif

// ============================================================================
// ARCJet v1.6 Ticket 05 — Model-Agnostic Block Drafter (DFlash2) Xe Kernels
//   Target: Intel Arrow Lake-P Arc Pro 130T/140T (-device arl-h), SG=8
//   Design: 128-GRF budget (no -ze-opt-large-register-file), target: 0 GRF
//           spills on arl-h (pending Wave-2 ocloc), trailing
//           barrier(CLK_LOCAL_MEM_FENCE) after every SLM helper.
// ============================================================================

inline int4 df2_unpack_u32_nibbles_affine(uint w, half sc, half bias) {
  const half2 s2 = df2_splat_half2(sc);
  const half2 b2 = df2_splat_half2(bias);
  const half2 h0 = fma(s2, df2_make_half2((half)((w >>  0u) & 0xFu), (half)((w >>  4u) & 0xFu)), b2);
  const half2 h1 = fma(s2, df2_make_half2((half)((w >>  8u) & 0xFu), (half)((w >> 12u) & 0xFu)), b2);
  const half2 h2 = fma(s2, df2_make_half2((half)((w >> 16u) & 0xFu), (half)((w >> 20u) & 0xFu)), b2);
  const half2 h3 = fma(s2, df2_make_half2((half)((w >> 24u) & 0xFu), (half)((w >> 28u) & 0xFu)), b2);
  return df2_make_int4(as_int(h0), as_int(h1), as_int(h2), as_int(h3));
}

inline int4 df2_unpack_u32_i8_scale_f16(uint w0, uint w1, half sc) {
  const half2 s2 = df2_splat_half2(sc);
  const char4 c0 = as_char4(w0);
  const char4 c1 = as_char4(w1);
  const half2 h0 = s2 * df2_make_half2((half)c0.x, (half)c0.y);
  const half2 h1 = s2 * df2_make_half2((half)c0.z, (half)c0.w);
  const half2 h2 = s2 * df2_make_half2((half)c1.x, (half)c1.y);
  const half2 h3 = s2 * df2_make_half2((half)c1.z, (half)c1.w);
  return df2_make_int4(as_int(h0), as_int(h1), as_int(h2), as_int(h3));
}

inline float df2_silu(float x) {
  return x / (1.0f + exp(-x));
}

// ============================================================================
// 1. 5-Tap Concatenation: [rows, H] x 5 -> [rows, 5 * H]
// ============================================================================

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void dflash2_concat_taps_f32(__global const float* __restrict__ tap0,
                                      __global const float* __restrict__ tap1,
                                      __global const float* __restrict__ tap2,
                                      __global const float* __restrict__ tap3,
                                      __global const float* __restrict__ tap4,
                                      __global float* __restrict__ out,
                                      uint rows,
                                      uint hidden_size) {
  const uint d = get_global_id(0);
  const uint r = get_global_id(1);
  if (r >= rows || d >= hidden_size) return;
  const ulong src_idx = (ulong)r * (ulong)hidden_size + (ulong)d;
  const ulong dst_row = (ulong)r * (ulong)(5u * hidden_size) + (ulong)d;
  out[dst_row + (ulong)(0u * hidden_size)] = tap0[src_idx];
  out[dst_row + (ulong)(1u * hidden_size)] = tap1[src_idx];
  out[dst_row + (ulong)(2u * hidden_size)] = tap2[src_idx];
  out[dst_row + (ulong)(3u * hidden_size)] = tap3[src_idx];
  out[dst_row + (ulong)(4u * hidden_size)] = tap4[src_idx];
}

// ============================================================================
// 1b. Async Block Embedding Gather: [anchor_token, mask_token x (B-1)] -> [B, H]
//     Eliminates serial host copy_device stalls when assembling block inputs.
// ============================================================================

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void dflash2_gather_block_embed_f32(__global const float* __restrict__ embed_table,
                                             __global float* __restrict__ out_hidden,
                                             uint anchor_token,
                                             uint mask_token,
                                             uint block_rows,
                                             uint hidden_size) {
  const uint d = get_global_id(0);
  const uint p = get_global_id(1);
  if (p >= block_rows || d >= hidden_size) return;
  const uint tok = (p == 0u) ? anchor_token : mask_token;
  out_hidden[(ulong)p * (ulong)hidden_size + (ulong)d] =
      embed_table[(ulong)tok * (ulong)hidden_size + (ulong)d];
}

// ============================================================================
// 2. FP32 -> Zero-Padded Packed FP16 Activation Prep for XMX dpas.8x8x16
// ============================================================================

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void dflash2_prep_a_f32_to_f16(__global const float* __restrict__ A,
                                        __global uint* __restrict__ A_f16,
                                        uint M,
                                        uint K,
                                        uint K_pad) {
  const uint k2 = get_global_id(0);
  const uint m = get_global_id(1);
  const uint k_pad2 = K_pad >> 1;
  if (m >= M || k2 >= k_pad2) return;
  const uint k0 = k2 << 1;
  const ulong row_base = (ulong)m * (ulong)K;
  const float v0 = (k0 < K) ? A[row_base + (ulong)k0] : 0.0f;
  const float v1 = (k0 + 1u < K) ? A[row_base + (ulong)(k0 + 1u)] : 0.0f;
  A_f16[(ulong)m * (ulong)k_pad2 + (ulong)k2] = as_uint(df2_make_half2((half)v0, (half)v1));
}

// ============================================================================
// 3. SG=8 XMX (dpas.8x8x16) Block GEMM (BM=8, BN=32, 4 SGs, 512 B SLM;
//    target: 0 GRF spills on arl-h, pending Wave-2 ocloc)
//    Supports W4_XE (g32/g128, sym/zp), W8_XE/Q8_0_XE, FP16_XE, and FP32.
//    When split_k == 1 writes directly to C; when split_k > 1 writes Partial.
// ============================================================================

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void dflash2_gemm_w4_xe_xmx(__global const uchar* __restrict__ W,
                                     __global const uint* __restrict__ A_f16,
                                     __global float* __restrict__ Out,
                                     uint M,
                                     uint N,
                                     uint K_pad,
                                     uint gs,
                                     uint has_zp,
                                     uint split_k) {
  __local uint As[2][64];  // 512 B SLM: [lo/hi][8 rows x 8 uints]
  const uint by = get_group_id(0);
  const uint bx = get_group_id(1);
  const uint ks = get_group_id(2);
  const uint sg = get_sub_group_id();        // 0..3 -> 4 N-blocks of 8 = BN=32
  const uint lane = get_sub_group_local_id();

  const uint m0 = by * 8u;
  const uint n0 = bx * 32u + sg * 8u;
  const uint K2 = K_pad >> 1;
  const uint K32 = K_pad >> 5;
  const uint num_kg = K_pad / gs;
  const uint kb_start = (ks * K32) / split_k;
  const uint kb_end = ((ks + 1u) * K32) / split_k;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb = (n0 >> 3 < nb_cnt) ? (n0 >> 3) : (nb_cnt - 1u);

  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)num_kg * 16ul;
  __global const uint* p1 = (__global const uint*)W;
  __global const ushort* p2 = (__global const ushort*)(W + p1_bytes);
  __global const ushort* p3 = (__global const ushort*)(W + p1_bytes + p2_bytes);

  float8 c0 = df2_zero_float8();

  for (uint kb = kb_start; kb < kb_end; ++kb) {
    const uint k2_base = kb * 16u;
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
      const uint lr = sg * 2u + r;
      const uint mr = m0 + lr;
      if (mr < M) {
        __global const uint* ar = A_f16 + (ulong)mr * (ulong)K2 + (ulong)k2_base;
        As[0][lr * 8u + lane] = ar[lane];
        As[1][lr * 8u + lane] = ar[8u + lane];
      } else {
        As[0][lr * 8u + lane] = 0u;
        As[1][lr * 8u + lane] = 0u;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint kg = (kb * 32u) / gs;
    const ulong sidx = soa_sg8_idx(nb, kg, num_kg, lane);
    const half sc = as_half(p2[sidx]);
    const half bias = has_zp ? (half)(-(float)as_half(p3[sidx])) : (half)(-8.0f * (float)sc);
    const uint4 w4 = intel_sub_group_block_read4(p1 + ((ulong)nb * (ulong)K32 + (ulong)kb) * 32ul);

    const int8 blo = df2_make_int8(df2_unpack_u32_nibbles_affine(w4.x, sc, bias),
                                   df2_unpack_u32_nibbles_affine(w4.y, sc, bias));
    const int8 a_lo = as_int8(intel_sub_group_block_read8(&As[0][0]));
    c0 = intel_sub_group_f16_f16_matrix_mad_k16(a_lo, blo, c0);

    const int8 bhi = df2_make_int8(df2_unpack_u32_nibbles_affine(w4.z, sc, bias),
                                   df2_unpack_u32_nibbles_affine(w4.w, sc, bias));
    const int8 a_hi = as_int8(intel_sub_group_block_read8(&As[1][0]));
    c0 = intel_sub_group_f16_f16_matrix_mad_k16(a_hi, bhi, c0);
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  __global float* Pout = Out + (ulong)ks * (ulong)M * (ulong)N;
  const uint cn = n0 + lane;
  if (cn < N) {
    if (m0 + 0u < M) Pout[(ulong)(m0 + 0u) * (ulong)N + (ulong)cn] = c0.s0;
    if (m0 + 1u < M) Pout[(ulong)(m0 + 1u) * (ulong)N + (ulong)cn] = c0.s1;
    if (m0 + 2u < M) Pout[(ulong)(m0 + 2u) * (ulong)N + (ulong)cn] = c0.s2;
    if (m0 + 3u < M) Pout[(ulong)(m0 + 3u) * (ulong)N + (ulong)cn] = c0.s3;
    if (m0 + 4u < M) Pout[(ulong)(m0 + 4u) * (ulong)N + (ulong)cn] = c0.s4;
    if (m0 + 5u < M) Pout[(ulong)(m0 + 5u) * (ulong)N + (ulong)cn] = c0.s5;
    if (m0 + 6u < M) Pout[(ulong)(m0 + 6u) * (ulong)N + (ulong)cn] = c0.s6;
    if (m0 + 7u < M) Pout[(ulong)(m0 + 7u) * (ulong)N + (ulong)cn] = c0.s7;
  }
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void dflash2_gemm_w8_xe_xmx(__global const uchar* __restrict__ W,
                                     __global const uint* __restrict__ A_f16,
                                     __global float* __restrict__ Out,
                                     uint M,
                                     uint N,
                                     uint K_pad,
                                     uint gs,
                                     uint split_k) {
  __local uint As[2][64];
  const uint by = get_group_id(0);
  const uint bx = get_group_id(1);
  const uint ks = get_group_id(2);
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();

  const uint m0 = by * 8u;
  const uint n0 = bx * 32u + sg * 8u;
  const uint K2 = K_pad >> 1;
  const uint K32 = K_pad >> 5;
  const uint num_kg = K_pad / gs;
  const uint kb_start = (ks * K32) / split_k;
  const uint kb_end = ((ks + 1u) * K32) / split_k;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb = (n0 >> 3 < nb_cnt) ? (n0 >> 3) : (nb_cnt - 1u);

  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 256ul;
  __global const uint* p1 = (__global const uint*)W;
  __global const ushort* p2 = (__global const ushort*)(W + p1_bytes);

  float8 c0 = df2_zero_float8();

  for (uint kb = kb_start; kb < kb_end; ++kb) {
    const uint k2_base = kb * 16u;
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
      const uint lr = sg * 2u + r;
      const uint mr = m0 + lr;
      if (mr < M) {
        __global const uint* ar = A_f16 + (ulong)mr * (ulong)K2 + (ulong)k2_base;
        As[0][lr * 8u + lane] = ar[lane];
        As[1][lr * 8u + lane] = ar[8u + lane];
      } else {
        As[0][lr * 8u + lane] = 0u;
        As[1][lr * 8u + lane] = 0u;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint kg = (kb * 32u) / gs;
    const half sc = as_half(p2[soa_sg8_idx(nb, kg, num_kg, lane)]);
    const uint8 w8 = intel_sub_group_block_read8(p1 + ((ulong)nb * (ulong)K32 + (ulong)kb) * 64ul);

    const int8 blo = df2_make_int8(df2_unpack_u32_i8_scale_f16(w8.s0, w8.s1, sc),
                                   df2_unpack_u32_i8_scale_f16(w8.s2, w8.s3, sc));
    const int8 a_lo = as_int8(intel_sub_group_block_read8(&As[0][0]));
    c0 = intel_sub_group_f16_f16_matrix_mad_k16(a_lo, blo, c0);

    const int8 bhi = df2_make_int8(df2_unpack_u32_i8_scale_f16(w8.s4, w8.s5, sc),
                                   df2_unpack_u32_i8_scale_f16(w8.s6, w8.s7, sc));
    const int8 a_hi = as_int8(intel_sub_group_block_read8(&As[1][0]));
    c0 = intel_sub_group_f16_f16_matrix_mad_k16(a_hi, bhi, c0);
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  __global float* Pout = Out + (ulong)ks * (ulong)M * (ulong)N;
  const uint cn = n0 + lane;
  if (cn < N) {
    if (m0 + 0u < M) Pout[(ulong)(m0 + 0u) * (ulong)N + (ulong)cn] = c0.s0;
    if (m0 + 1u < M) Pout[(ulong)(m0 + 1u) * (ulong)N + (ulong)cn] = c0.s1;
    if (m0 + 2u < M) Pout[(ulong)(m0 + 2u) * (ulong)N + (ulong)cn] = c0.s2;
    if (m0 + 3u < M) Pout[(ulong)(m0 + 3u) * (ulong)N + (ulong)cn] = c0.s3;
    if (m0 + 4u < M) Pout[(ulong)(m0 + 4u) * (ulong)N + (ulong)cn] = c0.s4;
    if (m0 + 5u < M) Pout[(ulong)(m0 + 5u) * (ulong)N + (ulong)cn] = c0.s5;
    if (m0 + 6u < M) Pout[(ulong)(m0 + 6u) * (ulong)N + (ulong)cn] = c0.s6;
    if (m0 + 7u < M) Pout[(ulong)(m0 + 7u) * (ulong)N + (ulong)cn] = c0.s7;
  }
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void dflash2_gemm_fp16_xe_xmx(__global const uint* __restrict__ B_vnni2,
                                       __global const uint* __restrict__ A_f16,
                                       __global float* __restrict__ Out,
                                       uint M,
                                       uint N,
                                       uint K_pad,
                                       uint split_k) {
  __local uint As[64];
  const uint by = get_group_id(0);
  const uint bx = get_group_id(1);
  const uint ks = get_group_id(2);
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();

  const uint m0 = by * 8u;
  const uint n0 = bx * 32u + sg * 8u;
  const uint K2 = K_pad >> 1;
  const uint K16 = K_pad >> 4;
  const uint kb_start = (ks * K16) / split_k;
  const uint kb_end = ((ks + 1u) * K16) / split_k;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb = (n0 >> 3 < nb_cnt) ? (n0 >> 3) : (nb_cnt - 1u);
  __global const uint* Bp = B_vnni2 + (ulong)nb * (ulong)K16 * 64ul;

  float8 c0 = df2_zero_float8();

  for (uint kb = kb_start; kb < kb_end; ++kb) {
    const uint k2_base = kb * 8u;
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
      const uint lr = sg * 2u + r;
      const uint mr = m0 + lr;
      As[lr * 8u + lane] = (mr < M) ? A_f16[(ulong)mr * (ulong)K2 + (ulong)(k2_base + lane)] : 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int8 a0 = as_int8(intel_sub_group_block_read8(&As[0]));
    const int8 b0 = as_int8(intel_sub_group_block_read8(Bp + (ulong)kb * 64ul));
    c0 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b0, c0);
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  __global float* Pout = Out + (ulong)ks * (ulong)M * (ulong)N;
  const uint cn = n0 + lane;
  if (cn < N) {
    if (m0 + 0u < M) Pout[(ulong)(m0 + 0u) * (ulong)N + (ulong)cn] = c0.s0;
    if (m0 + 1u < M) Pout[(ulong)(m0 + 1u) * (ulong)N + (ulong)cn] = c0.s1;
    if (m0 + 2u < M) Pout[(ulong)(m0 + 2u) * (ulong)N + (ulong)cn] = c0.s2;
    if (m0 + 3u < M) Pout[(ulong)(m0 + 3u) * (ulong)N + (ulong)cn] = c0.s3;
    if (m0 + 4u < M) Pout[(ulong)(m0 + 4u) * (ulong)N + (ulong)cn] = c0.s4;
    if (m0 + 5u < M) Pout[(ulong)(m0 + 5u) * (ulong)N + (ulong)cn] = c0.s5;
    if (m0 + 6u < M) Pout[(ulong)(m0 + 6u) * (ulong)N + (ulong)cn] = c0.s6;
    if (m0 + 7u < M) Pout[(ulong)(m0 + 7u) * (ulong)N + (ulong)cn] = c0.s7;
  }
}

// Fused W4_XE XMX SwiGLU MLP gate+up projection:
// Out[M, N] = SiLU(A_f16 @ dequant(W_gate)^T) * (A_f16 @ dequant(W_up)^T)
// Single activation pass into SLM, ~54 GRFs/SG (target: 0 GRF spills on arl-h, pending Wave-2 ocloc).
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void dflash2_gemm_swiglu_w4_xe_xmx(__global const uchar* __restrict__ W_gate,
                                            __global const uchar* __restrict__ W_up,
                                            __global const uint* __restrict__ A_f16,
                                            __global float* __restrict__ Out,
                                            uint M,
                                            uint N,
                                            uint K_pad,
                                            uint gs,
                                            uint has_zp) {
  __local uint As[2][64];
  const uint by = get_group_id(0);
  const uint bx = get_group_id(1);
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();

  const uint m0 = by * 8u;
  const uint n0 = bx * 32u + sg * 8u;
  const uint K2 = K_pad >> 1;
  const uint K32 = K_pad >> 5;
  const uint num_kg = K_pad / gs;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb = (n0 >> 3 < nb_cnt) ? (n0 >> 3) : (nb_cnt - 1u);

  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)num_kg * 16ul;

  __global const uint* gp1 = (__global const uint*)W_gate;
  __global const ushort* gp2 = (__global const ushort*)(W_gate + p1_bytes);
  __global const ushort* gp3 = (__global const ushort*)(W_gate + p1_bytes + p2_bytes);

  __global const uint* up1 = (__global const uint*)W_up;
  __global const ushort* up2 = (__global const ushort*)(W_up + p1_bytes);
  __global const ushort* up3 = (__global const ushort*)(W_up + p1_bytes + p2_bytes);

  float8 g0 = df2_zero_float8();
  float8 u0 = df2_zero_float8();

  for (uint kb = 0u; kb < K32; ++kb) {
    const uint k2_base = kb * 16u;
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
      const uint lr = sg * 2u + r;
      const uint mr = m0 + lr;
      if (mr < M) {
        __global const uint* ar = A_f16 + (ulong)mr * (ulong)K2 + (ulong)k2_base;
        As[0][lr * 8u + lane] = ar[lane];
        As[1][lr * 8u + lane] = ar[8u + lane];
      } else {
        As[0][lr * 8u + lane] = 0u;
        As[1][lr * 8u + lane] = 0u;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint kg = (kb * 32u) / gs;
    const ulong sidx = soa_sg8_idx(nb, kg, num_kg, lane);
    const ulong w_off = ((ulong)nb * (ulong)K32 + (ulong)kb) * 32ul;

    const half g_sc = as_half(gp2[sidx]);
    const half g_bias = has_zp ? (half)(-(float)as_half(gp3[sidx])) : (half)(-8.0f * (float)g_sc);
    const uint4 gw4 = intel_sub_group_block_read4(gp1 + w_off);

    const half u_sc = as_half(up2[sidx]);
    const half u_bias = has_zp ? (half)(-(float)as_half(up3[sidx])) : (half)(-8.0f * (float)u_sc);
    const uint4 uw4 = intel_sub_group_block_read4(up1 + w_off);

    const int8 a_lo = as_int8(intel_sub_group_block_read8(&As[0][0]));
    const int8 g_blo = df2_make_int8(df2_unpack_u32_nibbles_affine(gw4.x, g_sc, g_bias),
                                     df2_unpack_u32_nibbles_affine(gw4.y, g_sc, g_bias));
    g0 = intel_sub_group_f16_f16_matrix_mad_k16(a_lo, g_blo, g0);
    const int8 u_blo = df2_make_int8(df2_unpack_u32_nibbles_affine(uw4.x, u_sc, u_bias),
                                     df2_unpack_u32_nibbles_affine(uw4.y, u_sc, u_bias));
    u0 = intel_sub_group_f16_f16_matrix_mad_k16(a_lo, u_blo, u0);

    const int8 a_hi = as_int8(intel_sub_group_block_read8(&As[1][0]));
    const int8 g_bhi = df2_make_int8(df2_unpack_u32_nibbles_affine(gw4.z, g_sc, g_bias),
                                     df2_unpack_u32_nibbles_affine(gw4.w, g_sc, g_bias));
    g0 = intel_sub_group_f16_f16_matrix_mad_k16(a_hi, g_bhi, g0);
    const int8 u_bhi = df2_make_int8(df2_unpack_u32_nibbles_affine(uw4.z, u_sc, u_bias),
                                     df2_unpack_u32_nibbles_affine(uw4.w, u_sc, u_bias));
    u0 = intel_sub_group_f16_f16_matrix_mad_k16(a_hi, u_bhi, u0);
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  const uint cn = n0 + lane;
  if (cn < N) {
    if (m0 + 0u < M) Out[(ulong)(m0 + 0u) * (ulong)N + (ulong)cn] = df2_silu(g0.s0) * u0.s0;
    if (m0 + 1u < M) Out[(ulong)(m0 + 1u) * (ulong)N + (ulong)cn] = df2_silu(g0.s1) * u0.s1;
    if (m0 + 2u < M) Out[(ulong)(m0 + 2u) * (ulong)N + (ulong)cn] = df2_silu(g0.s2) * u0.s2;
    if (m0 + 3u < M) Out[(ulong)(m0 + 3u) * (ulong)N + (ulong)cn] = df2_silu(g0.s3) * u0.s3;
    if (m0 + 4u < M) Out[(ulong)(m0 + 4u) * (ulong)N + (ulong)cn] = df2_silu(g0.s4) * u0.s4;
    if (m0 + 5u < M) Out[(ulong)(m0 + 5u) * (ulong)N + (ulong)cn] = df2_silu(g0.s5) * u0.s5;
    if (m0 + 6u < M) Out[(ulong)(m0 + 6u) * (ulong)N + (ulong)cn] = df2_silu(g0.s6) * u0.s6;
    if (m0 + 7u < M) Out[(ulong)(m0 + 7u) * (ulong)N + (ulong)cn] = df2_silu(g0.s7) * u0.s7;
  }
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void dflash2_gemm_fp32(__global const float* __restrict__ W,
                                __global const float* __restrict__ A,
                                __global float* __restrict__ C,
                                uint M,
                                uint N,
                                uint K) {
  const uint n = get_global_id(0);
  const uint m = get_global_id(1);
  if (m >= M || n >= N) return;
  __global const float* ar = A + (ulong)m * (ulong)K;
  __global const float* wr = W + (ulong)n * (ulong)K;
  float acc = 0.0f;
  for (uint k = 0u; k < K; ++k) {
    acc = fma(wr[k], ar[k], acc);
  }
  C[(ulong)m * (ulong)N + (ulong)n] = acc;
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void dflash2_splitk_reduce(__global const float* __restrict__ Partial,
                                    __global float* __restrict__ C,
                                    uint count,
                                    uint split_k) {
  const uint idx = get_global_id(0);
  if (idx >= count) return;
  float sum = 0.0f;
  for (uint s = 0u; s < split_k; ++s) {
    sum += Partial[(ulong)s * (ulong)count + (ulong)idx];
  }
  C[idx] = sum;
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void dflash2_swiglu_mul_f32(__global const float* __restrict__ gate,
                                     __global const float* __restrict__ up,
                                     __global float* __restrict__ out,
                                     uint count) {
  const uint idx = get_global_id(0);
  if (idx >= count) return;
  out[idx] = df2_silu(gate[idx]) * up[idx];
}

// ============================================================================
// 4. SG=8 RMSNorm (hidden_norm, input_layernorm, post_attention_layernorm, norm)
//    1 WG per row, local_x <= 64 (8 SGs), mandatory trailing SLM barrier.
// ============================================================================

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void dflash2_rmsnorm_f32(__global const float* __restrict__ x,
                                  __global const float* __restrict__ weight,
                                  __global float* __restrict__ out,
                                  uint rows,
                                  uint dim,
                                  float eps) {
  __local float sg_ss[8];
  const uint r = get_group_id(0);
  if (r >= rows) return;
  const uint lid = get_local_id(0);
  const uint lsz = get_local_size(0);
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint nsg = lsz >> 3;

  __global const float* xr = x + (ulong)r * (ulong)dim;
  __global float* yr = out + (ulong)r * (ulong)dim;

  float ss = 0.0f;
  for (uint d = lid; d < dim; d += lsz) {
    const float v = xr[d];
    ss = fma(v, v, ss);
  }
  const float sg_sum = sub_group_reduce_add(ss);
  if (lane == 0u) sg_ss[sg] = sg_sum;
  barrier(CLK_LOCAL_MEM_FENCE);

  if (sg == 0u) {
    const float v = (lane < nsg) ? sg_ss[lane] : 0.0f;
    const float total = sub_group_reduce_add(v);
    if (lane == 0u) {
      sg_ss[0] = rsqrt(total / (float)dim + eps);
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  const float inv = sg_ss[0];
  for (uint d = lid; d < dim; d += lsz) {
    yr[d] = xr[d] * inv * weight[d];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}

// ============================================================================
// 5. Fused Per-Head RMSNorm + NeoX Half-Split RoPE (Q/K block & context KV ring)
//    1 WG = 1 SG (8 lanes) per (row, head). Uses host-precomputed double inv_freq.
// ============================================================================

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void dflash2_qk_norm_rope_neox_f32(__global const float* __restrict__ in_qk,
                                            __global const float* __restrict__ norm_w,
                                            __global const float* __restrict__ inv_freq,
                                            __global const uint* __restrict__ positions,
                                            __global float* __restrict__ out_qk,
                                            uint rows,
                                            uint num_heads,
                                            uint head_dim,
                                            uint base_position,
                                            uint use_positions_buf,
                                            float eps) {
  __local float s_norm[128];
  const uint h = get_group_id(0);
  const uint r = get_group_id(1);
  if (r >= rows || h >= num_heads) return;
  const uint lane = get_sub_group_local_id();
  const uint stride = num_heads * head_dim;
  const uint half_dim = head_dim >> 1;
  const uint pos = use_positions_buf ? positions[r] : (base_position + r);

  __global const float* src = in_qk + (ulong)r * (ulong)stride + (ulong)h * (ulong)head_dim;
  __global float* dst = out_qk + (ulong)r * (ulong)stride + (ulong)h * (ulong)head_dim;

  float ss = 0.0f;
  for (uint d = lane; d < head_dim; d += 8u) {
    const float v = src[d];
    ss = fma(v, v, ss);
  }
  const float inv = rsqrt(sub_group_reduce_add(ss) / (float)head_dim + eps);
  for (uint d = lane; d < head_dim; d += 8u) {
    s_norm[d] = src[d] * inv * norm_w[d];
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  for (uint i = lane; i < half_dim; i += 8u) {
    const float angle = (float)pos * inv_freq[i];
    const float c = cos(angle);
    const float s = sin(angle);
    const float a = s_norm[i];
    const float b = s_norm[i + half_dim];
    dst[i] = fma(a, c, -b * s);
    dst[i + half_dim] = fma(b, c, a * s);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}

// Fused context K (k_norm + NeoX RoPE -> FP16) + V (-> FP16) + ring_pos write.
// 1 WG = 1 SG (8 lanes) per (row, kv_head).
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void dflash2_kv_ring_append_f16(__global const float* __restrict__ k_raw,
                                         __global const float* __restrict__ v_raw,
                                         __global const float* __restrict__ k_norm_w,
                                         __global const float* __restrict__ inv_freq,
                                         __global const uint* __restrict__ positions,
                                         __global ushort* __restrict__ k_ring,
                                         __global ushort* __restrict__ v_ring,
                                         __global uint* __restrict__ ring_pos,
                                         uint rows,
                                         uint num_kv_heads,
                                         uint head_dim,
                                         uint ring_next,
                                         uint ring_capacity,
                                         uint base_position,
                                         uint use_positions_buf,
                                         uint write_ring_pos,
                                         float eps) {
  __local float s_k[128];
  const uint h = get_group_id(0);
  const uint r = get_group_id(1);
  if (r >= rows || h >= num_kv_heads) return;
  const uint lane = get_sub_group_local_id();
  const uint kv_dim = num_kv_heads * head_dim;
  const uint half_dim = head_dim >> 1;
  const uint pos = use_positions_buf ? positions[r] : (base_position + r);
  const uint slot = (ring_next + r) % ring_capacity;

  __global const float* ksrc = k_raw + (ulong)r * (ulong)kv_dim + (ulong)h * (ulong)head_dim;
  __global const float* vsrc = v_raw + (ulong)r * (ulong)kv_dim + (ulong)h * (ulong)head_dim;
  __global ushort* kdst = k_ring + (ulong)slot * (ulong)kv_dim + (ulong)h * (ulong)head_dim;
  __global ushort* vdst = v_ring + (ulong)slot * (ulong)kv_dim + (ulong)h * (ulong)head_dim;

  float ss = 0.0f;
  for (uint d = lane; d < head_dim; d += 8u) {
    const float kv = ksrc[d];
    ss = fma(kv, kv, ss);
    vdst[d] = f32_to_u16(vsrc[d]);
  }
  const float inv = rsqrt(sub_group_reduce_add(ss) / (float)head_dim + eps);
  for (uint d = lane; d < head_dim; d += 8u) {
    s_k[d] = ksrc[d] * inv * k_norm_w[d];
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  for (uint i = lane; i < half_dim; i += 8u) {
    const float angle = (float)pos * inv_freq[i];
    const float c = cos(angle);
    const float s = sin(angle);
    const float a = s_k[i];
    const float b = s_k[i + half_dim];
    kdst[i] = f32_to_u16(fma(a, c, -b * s));
    kdst[i + half_dim] = f32_to_u16(fma(b, c, a * s));
  }
  if (write_ring_pos != 0u && h == 0u && lane == 0u) {
    ring_pos[slot] = pos;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}

// ============================================================================
// 6. Dynamic 2-Tap Grouped Block-Local Causal Convolution (Prepare & Finish)
//    out[p, h] = sum_{t=0..K-1, t<=p} (base[side,t,h] + delta[p,side,t,g]) * x[p-t, h]
//    When add_residual != 0: out[p, h] = residual[p, h] + conv_val (fused finish+add).
// ============================================================================

// Note: residual and out intentionally omit __restrict__ because finish+residual
// passes the same hidden buffer for both (each work-item reads and writes its own index once).
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void dflash2_grouped_conv_f32(__global const float* __restrict__ x,
                                       __global const float* __restrict__ base_kernel,
                                       __global const float* __restrict__ deltas,
                                       __global const float* residual,
                                       __global float* out,
                                       uint rows,
                                       uint hidden_size,
                                       uint conv_kernel,
                                       uint group_size,
                                       uint side,
                                       uint add_residual) {
  const uint h = get_global_id(0);
  const uint p = get_global_id(1);
  if (p >= rows || h >= hidden_size) return;

  const uint groups = hidden_size / group_size;
  const uint g = h / group_size;
  const uint delta_stride = 2u * conv_kernel * groups;
  const ulong row_delta_base = (ulong)p * (ulong)delta_stride;

  float acc = 0.0f;
  for (uint t = 0u; t < conv_kernel && t <= p; ++t) {
    const uint st = side * conv_kernel + t;
    const float bw = base_kernel[(ulong)st * (ulong)hidden_size + (ulong)h];
    const float dw = deltas[row_delta_base + (ulong)st * (ulong)groups + (ulong)g];
    const float xv = x[(ulong)(p - t) * (ulong)hidden_size + (ulong)h];
    acc = fma(bw + dw, xv, acc);
  }
  const ulong out_idx = (ulong)p * (ulong)hidden_size + (ulong)h;
  if (add_residual != 0u) {
    out[out_idx] = residual[out_idx] + acc;
  } else {
    out[out_idx] = acc;
  }
}

// ============================================================================
// 7. Fused Non-Causal Block GQA over Sliding-Window Context KV Ring + B Block Rows
//    1 WG per (block_row p, kv_head kvh), local_x = heads_per_kv * 8 (8 SGs = 64 threads).
//    Each SG owns 1 Q head (head_dim <= 128 -> <= 16 floats/lane, ~42 GRFs/SG;
//    target: 0 GRF spills on arl-h, pending Wave-2 ocloc).
//    All Q heads sharing kvh cooperatively load each KV row once into 1 KiB SLM.
// ============================================================================

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void dflash2_block_gqa_f32(__global const float* __restrict__ q_rope,
                                    __global const ushort* __restrict__ k_ring,
                                    __global const ushort* __restrict__ v_ring,
                                    __global const uint* __restrict__ ring_pos,
                                    __global const float* __restrict__ k_blk_rope,
                                    __global const float* __restrict__ v_blk,
                                    __global float* __restrict__ attn_out,
                                    uint block_rows,
                                    uint num_q_heads,
                                    uint num_kv_heads,
                                    uint head_dim,
                                    uint anchor_position,
                                    uint sliding_window,
                                    uint ring_start,
                                    uint ring_rows,
                                    uint ring_capacity) {
  __local float sk[128];
  __local float sv[128];

  const uint p = get_group_id(0);
  const uint kvh = get_group_id(1);
  const uint heads_per_kv = num_q_heads / num_kv_heads;
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint lid = get_local_id(0);
  const uint lsz = get_local_size(0);

  if (p >= block_rows || kvh >= num_kv_heads) return;

  const uint qh = kvh * heads_per_kv + sg;
  const uint q_dim = num_q_heads * head_dim;
  const uint kv_dim = num_kv_heads * head_dim;
  const uint qp = anchor_position + p;
  const float scale = rsqrt((float)head_dim);

  // Load Q head into registers (up to 16 elems per lane for head_dim <= 128).
  // Kept as scalar registers in 2x8 unrolled slices (target: 0 GRF spills on arl-h, pending Wave-2 ocloc).
  float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
  float q4 = 0.0f, q5 = 0.0f, q6 = 0.0f, q7 = 0.0f;
  float q8 = 0.0f, q9 = 0.0f, q10 = 0.0f, q11 = 0.0f;
  float q12 = 0.0f, q13 = 0.0f, q14 = 0.0f, q15 = 0.0f;
  if (sg < heads_per_kv) {
    __global const float* qptr = q_rope + (ulong)p * (ulong)q_dim + (ulong)qh * (ulong)head_dim;
    if (lane +   0u < head_dim) q0  = qptr[lane +   0u];
    if (lane +   8u < head_dim) q1  = qptr[lane +   8u];
    if (lane +  16u < head_dim) q2  = qptr[lane +  16u];
    if (lane +  24u < head_dim) q3  = qptr[lane +  24u];
    if (lane +  32u < head_dim) q4  = qptr[lane +  32u];
    if (lane +  40u < head_dim) q5  = qptr[lane +  40u];
    if (lane +  48u < head_dim) q6  = qptr[lane +  48u];
    if (lane +  56u < head_dim) q7  = qptr[lane +  56u];
    if (lane +  64u < head_dim) q8  = qptr[lane +  64u];
    if (lane +  72u < head_dim) q9  = qptr[lane +  72u];
    if (lane +  80u < head_dim) q10 = qptr[lane +  80u];
    if (lane +  88u < head_dim) q11 = qptr[lane +  88u];
    if (lane +  96u < head_dim) q12 = qptr[lane +  96u];
    if (lane + 104u < head_dim) q13 = qptr[lane + 104u];
    if (lane + 112u < head_dim) q14 = qptr[lane + 112u];
    if (lane + 120u < head_dim) q15 = qptr[lane + 120u];
  }

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  float a8 = 0.0f, a9 = 0.0f, a10 = 0.0f, a11 = 0.0f;
  float a12 = 0.0f, a13 = 0.0f, a14 = 0.0f, a15 = 0.0f;
  float m_max = -INFINITY;
  float l_sum = 0.0f;

  // Phase 1: Active sliding-window context KV ring (WG-uniform filtering on qp).
  if (sliding_window > 0u && ring_capacity > 0u) {
    for (uint idx = 0u; idx < ring_rows; ++idx) {
      const uint slot = (ring_start + idx) % ring_capacity;
      const uint kp = ring_pos[slot];
      if (kp >= qp || (qp - kp) >= sliding_window) continue;

      __global const ushort* kr = k_ring + (ulong)slot * (ulong)kv_dim + (ulong)kvh * (ulong)head_dim;
      __global const ushort* vr = v_ring + (ulong)slot * (ulong)kv_dim + (ulong)kvh * (ulong)head_dim;
      for (uint d = lid; d < head_dim; d += lsz) {
        sk[d] = u16_to_f32(kr[d]);
        sv[d] = u16_to_f32(vr[d]);
      }
      barrier(CLK_LOCAL_MEM_FENCE);

      if (sg < heads_per_kv) {
        float dot = 0.0f;
        if (lane +   0u < head_dim) dot = fma(q0,  sk[lane +   0u], dot);
        if (lane +   8u < head_dim) dot = fma(q1,  sk[lane +   8u], dot);
        if (lane +  16u < head_dim) dot = fma(q2,  sk[lane +  16u], dot);
        if (lane +  24u < head_dim) dot = fma(q3,  sk[lane +  24u], dot);
        if (lane +  32u < head_dim) dot = fma(q4,  sk[lane +  32u], dot);
        if (lane +  40u < head_dim) dot = fma(q5,  sk[lane +  40u], dot);
        if (lane +  48u < head_dim) dot = fma(q6,  sk[lane +  48u], dot);
        if (lane +  56u < head_dim) dot = fma(q7,  sk[lane +  56u], dot);
        if (lane +  64u < head_dim) dot = fma(q8,  sk[lane +  64u], dot);
        if (lane +  72u < head_dim) dot = fma(q9,  sk[lane +  72u], dot);
        if (lane +  80u < head_dim) dot = fma(q10, sk[lane +  80u], dot);
        if (lane +  88u < head_dim) dot = fma(q11, sk[lane +  88u], dot);
        if (lane +  96u < head_dim) dot = fma(q12, sk[lane +  96u], dot);
        if (lane + 104u < head_dim) dot = fma(q13, sk[lane + 104u], dot);
        if (lane + 112u < head_dim) dot = fma(q14, sk[lane + 112u], dot);
        if (lane + 120u < head_dim) dot = fma(q15, sk[lane + 120u], dot);
        const float score = sub_group_reduce_add(dot) * scale;

        const float m_new = fmax(m_max, score);
        const float alpha = (m_max == -INFINITY) ? 0.0f : exp(m_max - m_new);
        const float w_cur = exp(score - m_new);
        l_sum = fma(l_sum, alpha, w_cur);
        m_max = m_new;

        if (lane +   0u < head_dim) a0  = fma(a0,  alpha, w_cur * sv[lane +   0u]);
        if (lane +   8u < head_dim) a1  = fma(a1,  alpha, w_cur * sv[lane +   8u]);
        if (lane +  16u < head_dim) a2  = fma(a2,  alpha, w_cur * sv[lane +  16u]);
        if (lane +  24u < head_dim) a3  = fma(a3,  alpha, w_cur * sv[lane +  24u]);
        if (lane +  32u < head_dim) a4  = fma(a4,  alpha, w_cur * sv[lane +  32u]);
        if (lane +  40u < head_dim) a5  = fma(a5,  alpha, w_cur * sv[lane +  40u]);
        if (lane +  48u < head_dim) a6  = fma(a6,  alpha, w_cur * sv[lane +  48u]);
        if (lane +  56u < head_dim) a7  = fma(a7,  alpha, w_cur * sv[lane +  56u]);
        if (lane +  64u < head_dim) a8  = fma(a8,  alpha, w_cur * sv[lane +  64u]);
        if (lane +  72u < head_dim) a9  = fma(a9,  alpha, w_cur * sv[lane +  72u]);
        if (lane +  80u < head_dim) a10 = fma(a10, alpha, w_cur * sv[lane +  80u]);
        if (lane +  88u < head_dim) a11 = fma(a11, alpha, w_cur * sv[lane +  88u]);
        if (lane +  96u < head_dim) a12 = fma(a12, alpha, w_cur * sv[lane +  96u]);
        if (lane + 104u < head_dim) a13 = fma(a13, alpha, w_cur * sv[lane + 104u]);
        if (lane + 112u < head_dim) a14 = fma(a14, alpha, w_cur * sv[lane + 112u]);
        if (lane + 120u < head_dim) a15 = fma(a15, alpha, w_cur * sv[lane + 120u]);
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }

  // Phase 2: All B current block rows (NON-CAUSAL over the whole block).
  for (uint j = 0u; j < block_rows; ++j) {
    __global const float* kb = k_blk_rope + (ulong)j * (ulong)kv_dim + (ulong)kvh * (ulong)head_dim;
    __global const float* vb = v_blk + (ulong)j * (ulong)kv_dim + (ulong)kvh * (ulong)head_dim;
    for (uint d = lid; d < head_dim; d += lsz) {
      sk[d] = kb[d];
      sv[d] = vb[d];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg < heads_per_kv) {
      float dot = 0.0f;
      if (lane +   0u < head_dim) dot = fma(q0,  sk[lane +   0u], dot);
      if (lane +   8u < head_dim) dot = fma(q1,  sk[lane +   8u], dot);
      if (lane +  16u < head_dim) dot = fma(q2,  sk[lane +  16u], dot);
      if (lane +  24u < head_dim) dot = fma(q3,  sk[lane +  24u], dot);
      if (lane +  32u < head_dim) dot = fma(q4,  sk[lane +  32u], dot);
      if (lane +  40u < head_dim) dot = fma(q5,  sk[lane +  40u], dot);
      if (lane +  48u < head_dim) dot = fma(q6,  sk[lane +  48u], dot);
      if (lane +  56u < head_dim) dot = fma(q7,  sk[lane +  56u], dot);
      if (lane +  64u < head_dim) dot = fma(q8,  sk[lane +  64u], dot);
      if (lane +  72u < head_dim) dot = fma(q9,  sk[lane +  72u], dot);
      if (lane +  80u < head_dim) dot = fma(q10, sk[lane +  80u], dot);
      if (lane +  88u < head_dim) dot = fma(q11, sk[lane +  88u], dot);
      if (lane +  96u < head_dim) dot = fma(q12, sk[lane +  96u], dot);
      if (lane + 104u < head_dim) dot = fma(q13, sk[lane + 104u], dot);
      if (lane + 112u < head_dim) dot = fma(q14, sk[lane + 112u], dot);
      if (lane + 120u < head_dim) dot = fma(q15, sk[lane + 120u], dot);
      const float score = sub_group_reduce_add(dot) * scale;

      const float m_new = fmax(m_max, score);
      const float alpha = (m_max == -INFINITY) ? 0.0f : exp(m_max - m_new);
      const float w_cur = exp(score - m_new);
      l_sum = fma(l_sum, alpha, w_cur);
      m_max = m_new;

      if (lane +   0u < head_dim) a0  = fma(a0,  alpha, w_cur * sv[lane +   0u]);
      if (lane +   8u < head_dim) a1  = fma(a1,  alpha, w_cur * sv[lane +   8u]);
      if (lane +  16u < head_dim) a2  = fma(a2,  alpha, w_cur * sv[lane +  16u]);
      if (lane +  24u < head_dim) a3  = fma(a3,  alpha, w_cur * sv[lane +  24u]);
      if (lane +  32u < head_dim) a4  = fma(a4,  alpha, w_cur * sv[lane +  32u]);
      if (lane +  40u < head_dim) a5  = fma(a5,  alpha, w_cur * sv[lane +  40u]);
      if (lane +  48u < head_dim) a6  = fma(a6,  alpha, w_cur * sv[lane +  48u]);
      if (lane +  56u < head_dim) a7  = fma(a7,  alpha, w_cur * sv[lane +  56u]);
      if (lane +  64u < head_dim) a8  = fma(a8,  alpha, w_cur * sv[lane +  64u]);
      if (lane +  72u < head_dim) a9  = fma(a9,  alpha, w_cur * sv[lane +  72u]);
      if (lane +  80u < head_dim) a10 = fma(a10, alpha, w_cur * sv[lane +  80u]);
      if (lane +  88u < head_dim) a11 = fma(a11, alpha, w_cur * sv[lane +  88u]);
      if (lane +  96u < head_dim) a12 = fma(a12, alpha, w_cur * sv[lane +  96u]);
      if (lane + 104u < head_dim) a13 = fma(a13, alpha, w_cur * sv[lane + 104u]);
      if (lane + 112u < head_dim) a14 = fma(a14, alpha, w_cur * sv[lane + 112u]);
      if (lane + 120u < head_dim) a15 = fma(a15, alpha, w_cur * sv[lane + 120u]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  if (sg < heads_per_kv) {
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    __global float* dst = attn_out + (ulong)p * (ulong)q_dim + (ulong)qh * (ulong)head_dim;
    if (lane +   0u < head_dim) dst[lane +   0u] = a0  * inv_l;
    if (lane +   8u < head_dim) dst[lane +   8u] = a1  * inv_l;
    if (lane +  16u < head_dim) dst[lane +  16u] = a2  * inv_l;
    if (lane +  24u < head_dim) dst[lane +  24u] = a3  * inv_l;
    if (lane +  32u < head_dim) dst[lane +  32u] = a4  * inv_l;
    if (lane +  40u < head_dim) dst[lane +  40u] = a5  * inv_l;
    if (lane +  48u < head_dim) dst[lane +  48u] = a6  * inv_l;
    if (lane +  56u < head_dim) dst[lane +  56u] = a7  * inv_l;
    if (lane +  64u < head_dim) dst[lane +  64u] = a8  * inv_l;
    if (lane +  72u < head_dim) dst[lane +  72u] = a9  * inv_l;
    if (lane +  80u < head_dim) dst[lane +  80u] = a10 * inv_l;
    if (lane +  88u < head_dim) dst[lane +  88u] = a11 * inv_l;
    if (lane +  96u < head_dim) dst[lane +  96u] = a12 * inv_l;
    if (lane + 104u < head_dim) dst[lane + 104u] = a13 * inv_l;
    if (lane + 112u < head_dim) dst[lane + 112u] = a14 * inv_l;
    if (lane + 120u < head_dim) dst[lane + 120u] = a15 * inv_l;
  }
}

// ============================================================================
// 8. Two-Stage Exact Multi-WG Top-K Candidate Extraction (top_k <= 16)
//    - NaN values are rejected (never enter top-k).
//    - Exact tie-break toward lower global token id:
//      better(va, ia, vb, ib) := (va > vb) || (va == vb && ia < ib).
//    - Supports optional vocab_id_map for pruned/subset draft vocabulary heads.
//    - Zero private array indexing (target: 0 GRF spills on arl-h, pending Wave-2 ocloc).
// ============================================================================

inline int df2_cand_better(float va, uint ia, float vb, uint ib) {
  if (ia == 0xFFFFFFFFu) return 0;
  if (ib == 0xFFFFFFFFu) return 1;
  if (va > vb) return 1;
  if (va == vb && ia < ib) return 1;
  return 0;
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void dflash2_topk_stage1_f32(__global const float* __restrict__ logits,
                                      __global const uint* __restrict__ vocab_id_map,
                                      __global uint* __restrict__ part_ids,
                                      __global float* __restrict__ part_vals,
                                      uint num_rows,
                                      uint vocab_size,
                                      uint top_k,
                                      uint num_groups,
                                      uint use_id_map) {
  __local float s_top_v[16];
  __local uint s_top_id[16];
  __local float s_chunk_v[64];
  __local uint s_chunk_id[64];
  __local uint s_sg_hits[8];

  const uint g = get_group_id(0);
  const uint row = get_group_id(1);
  if (row >= num_rows || g >= num_groups) return;

  const uint lid = get_local_id(0);
  const uint lsz = get_local_size(0);  // 64 (8 SGs)
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint nsg = lsz >> 3;

  if (lid < 16u) {
    s_top_v[lid] = -INFINITY;
    s_top_id[lid] = 0xFFFFFFFFu;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  const uint start = (uint)(((ulong)g * (ulong)vocab_size) / (ulong)num_groups);
  const uint end = (uint)(((ulong)(g + 1u) * (ulong)vocab_size) / (ulong)num_groups);
  __global const float* lrow = logits + (ulong)row * (ulong)vocab_size;

  for (uint base = start; base < end; base += lsz) {
    const uint j = base + lid;
    float v = -INFINITY;
    uint gid = 0xFFFFFFFFu;
    if (j < end) {
      const float raw = lrow[j];
      if (!isnan(raw)) {
        v = raw;
        gid = (use_id_map != 0u) ? vocab_id_map[j] : j;
      }
    }
    const float thr_v = s_top_v[top_k - 1u];
    const uint thr_id = s_top_id[top_k - 1u];
    const uint beats = (uint)df2_cand_better(v, gid, thr_v, thr_id);
    const uint sg_any = sub_group_reduce_add(beats);
    if (lane == 0u) s_sg_hits[sg] = sg_any;
    barrier(CLK_LOCAL_MEM_FENCE);

    uint any_hit = 0u;
    for (uint s = 0u; s < nsg; ++s) any_hit |= s_sg_hits[s];
    if (any_hit != 0u) {
      s_chunk_v[lid] = beats ? v : -INFINITY;
      s_chunk_id[lid] = beats ? gid : 0xFFFFFFFFu;
      barrier(CLK_LOCAL_MEM_FENCE);

      if (lid == 0u) {
        for (uint i = 0u; i < lsz; ++i) {
          const uint cid = s_chunk_id[i];
          if (cid == 0xFFFFFFFFu) continue;
          const float cv = s_chunk_v[i];
          if (!df2_cand_better(cv, cid, s_top_v[top_k - 1u], s_top_id[top_k - 1u])) continue;
          uint pos = top_k - 1u;
          while (pos > 0u && df2_cand_better(cv, cid, s_top_v[pos - 1u], s_top_id[pos - 1u])) {
            s_top_v[pos] = s_top_v[pos - 1u];
            s_top_id[pos] = s_top_id[pos - 1u];
            --pos;
          }
          s_top_v[pos] = cv;
          s_top_id[pos] = cid;
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    } else {
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }

  if (lid < top_k) {
    const ulong dst = ((ulong)row * (ulong)num_groups + (ulong)g) * (ulong)top_k + (ulong)lid;
    part_ids[dst] = s_top_id[lid];
    part_vals[dst] = s_top_v[lid];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void dflash2_topk_stage2_f32(__global const uint* __restrict__ part_ids,
                                      __global const float* __restrict__ part_vals,
                                      __global uint* __restrict__ out_ids,
                                      __global float* __restrict__ out_vals,
                                      uint num_rows,
                                      uint num_groups,
                                      uint top_k) {
  __local float s_top_v[16];
  __local uint s_top_id[16];
  const uint row = get_group_id(0);
  if (row >= num_rows) return;
  const uint lid = get_local_id(0);

  if (lid == 0u) {
    for (uint i = 0u; i < top_k; ++i) {
      s_top_v[i] = -INFINITY;
      s_top_id[i] = 0xFFFFFFFFu;
    }
    const uint total = num_groups * top_k;
    const ulong base = (ulong)row * (ulong)total;
    for (uint idx = 0u; idx < total; ++idx) {
      const uint cid = part_ids[base + (ulong)idx];
      if (cid == 0xFFFFFFFFu) continue;
      const float cv = part_vals[base + (ulong)idx];
      if (isnan(cv)) continue;
      if (!df2_cand_better(cv, cid, s_top_v[top_k - 1u], s_top_id[top_k - 1u])) continue;
      uint pos = top_k - 1u;
      while (pos > 0u && df2_cand_better(cv, cid, s_top_v[pos - 1u], s_top_id[pos - 1u])) {
        s_top_v[pos] = s_top_v[pos - 1u];
        s_top_id[pos] = s_top_id[pos - 1u];
        --pos;
      }
      s_top_v[pos] = cv;
      s_top_id[pos] = cid;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  if (lid < top_k) {
    const ulong dst = (ulong)row * (ulong)top_k + (ulong)lid;
    out_ids[dst] = s_top_id[lid];
    out_vals[dst] = s_top_v[lid];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}

// ============================================================================
// 9. Rank-256 Codebook Selector Greedy & Unbiased Sampled Walk on GPU
//    1 WG, local_x = 128 (16 SGs of SG=8: 1 SG per candidate i in 0..top_k-1).
//    Supports codebook dtypes:
//      0 = FP32 row-major
//      1 = FP16 row-major
//      2 = BF16 row-major
//      3 = W4_G32 row-major (Plane 1: [V, ceil(R/32), 4] u32; Plane 2: fp16 scale)
//      4 = W8_XE g32 XE_VNNI4 8-row tile (matches T01 .arcjet-dflash2 & repack_xe.cpp)
//      5 = W4_XE g32 XE_SG8_NIBBLE 8-row tile (matches T01 .arcjet-dflash2 & repack_xe.cpp)
//    Exact lower-ID tie-breaking in greedy mode; unbiased PCG categorical draw in
//    sampled mode (compute_probs != 0) conditioning next step on sampled predecessor.
// ============================================================================

inline float df2_pcg_u01(uint seed, uint step, uint pred) {
  uint x = seed ^ (step * 0x9E3779B9u + 0x7F4A7C15u) ^ (pred * 0x85EBCA6Bu);
  x = (x ^ (x >> 16)) * 0x7FEB352Du;
  x = (x ^ (x >> 15)) * 0x846CA68Bu;
  x = x ^ (x >> 16);
  return (float)(x >> 8) * (1.0f / 16777216.0f);
}

inline float df2_load_codebook_elem(__global const uchar* cb,
                                    uint tok,
                                    uint r,
                                    uint vocab_size,
                                    uint rank,
                                    uint cb_dtype) {
  if (cb_dtype == 0u) {
    __global const float* p = (__global const float*)cb;
    return p[(ulong)tok * (ulong)rank + (ulong)r];
  }
  if (cb_dtype == 1u) {
    __global const ushort* p = (__global const ushort*)cb;
    return u16_to_f32(p[(ulong)tok * (ulong)rank + (ulong)r]);
  }
  if (cb_dtype == 2u) {
    __global const ushort* p = (__global const ushort*)cb;
    return df2_bf16_to_f32(p[(ulong)tok * (ulong)rank + (ulong)r]);
  }
  if (cb_dtype == 3u) {
    // W4_G32 row-major: Plane 1 = [V, num_groups, 4] u32 nibbles; Plane 2 = [V, num_groups] fp16
    const uint num_groups = (rank + 31u) >> 5;
    const uint grp = r >> 5;
    const uint rem = r & 31u;
    const uint u = rem >> 3;
    const uint nib = rem & 7u;
    const ulong p1_bytes = (ulong)vocab_size * (ulong)num_groups * 16ul;
    __global const uint* p1 = (__global const uint*)cb;
    __global const ushort* p2 = (__global const ushort*)(cb + p1_bytes);
    const uint w = p1[((ulong)tok * (ulong)num_groups + (ulong)grp) * 4ul + (ulong)u];
    const int q = (int)((w >> (nib * 4u)) & 0xFu) - 8;
    const float sc = u16_to_f32(p2[(ulong)tok * (ulong)num_groups + (ulong)grp]);
    return (float)q * sc;
  }
  if (cb_dtype == 4u) {
    // W8_XE g32 XE_VNNI4 8-row tile (matching dot_row_w8_xe & T01 .arcjet-dflash2)
    const uint nb_cnt = (vocab_size + 7u) >> 3;
    const uint nb = tok >> 3;
    const uint lane = tok & 7u;
    const uint k_pad = (rank + 31u) & ~31u;
    const uint kb32 = k_pad >> 5;
    const uint kb = r >> 5;
    const uint rem = r & 31u;
    const uint u = rem >> 2;
    const uint b = rem & 3u;
    const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 256ul;
    __global const uint* p1 = (__global const uint*)cb;
    __global const ushort* p2 = (__global const ushort*)(cb + p1_bytes);
    const uint w = p1[((ulong)nb * (ulong)kb32 + (ulong)kb) * 64ul + (ulong)u * 8ul + (ulong)lane];
    const int q = (int)(char)((w >> (b * 8u)) & 0xFFu);
    const float sc = u16_to_f32(p2[soa_sg8_idx(nb, kb, kb32, lane)]);
    return (float)q * sc;
  }
  // cb_dtype == 5u: W4_XE g32 XE_SG8_NIBBLE 8-row tile (matching dot_row_w4_xe)
  const uint nb_cnt = (vocab_size + 7u) >> 3;
  const uint nb = tok >> 3;
  const uint lane = tok & 7u;
  const uint k_pad = (rank + 31u) & ~31u;
  const uint kb32 = k_pad >> 5;
  const uint kb = r >> 5;
  const uint rem = r & 31u;
  const uint u = rem >> 3;
  const uint nib = rem & 7u;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;
  __global const uint* p1 = (__global const uint*)cb;
  __global const ushort* p2 = (__global const ushort*)(cb + p1_bytes);
  const uint w = p1[((ulong)nb * (ulong)kb32 + (ulong)kb) * 32ul + (ulong)u * 8ul + (ulong)lane];
  const int q = (int)((w >> (nib * 4u)) & 0xFu) - 8;
  const float sc = u16_to_f32(p2[soa_sg8_idx(nb, kb, kb32, lane)]);
  return (float)q * sc;
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void dflash2_selector_walk_f32(__global const float* __restrict__ hidden_proj,
                                        __global const uint* __restrict__ cand_ids,
                                        __global const float* __restrict__ cand_logits,
                                        __global const uchar* __restrict__ pred_codebook,
                                        __global const uchar* __restrict__ succ_codebook,
                                        __global uint* __restrict__ out_tokens,
                                        __global float* __restrict__ out_probs,
                                        uint anchor_token,
                                        uint num_proposals,
                                        uint top_k,
                                        uint vocab_size,
                                        uint rank,
                                        uint cb_dtype,
                                        uint compute_probs,
                                        float temperature,
                                        uint sample_seed) {
  __local float s_score[16];
  __local uint s_id[16];
  __local uint s_valid[16];
  __local uint s_pred;
  __local uint s_ok;

  const uint lid = get_local_id(0);
  const uint sg = get_sub_group_id();        // 0..15 -> candidate index
  const uint lane = get_sub_group_local_id();

  if (lid == 0u) {
    s_pred = anchor_token;
    s_ok = (anchor_token < vocab_size) ? 1u : 0u;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  for (uint step = 0u; step < num_proposals; ++step) {
    const uint pred = s_pred;
    const uint ok = s_ok;
    if (sg < top_k) {
      const ulong cidx = (ulong)step * (ulong)top_k + (ulong)sg;
      const uint b = cand_ids[cidx];
      if (ok != 0u && b < vocab_size) {
        __global const float* hp = hidden_proj + (ulong)step * (ulong)rank;
        float partial = 0.0f;
        for (uint r = lane; r < rank; r += 8u) {
          const float pv = df2_load_codebook_elem(pred_codebook, pred, r, vocab_size, rank, cb_dtype);
          const float sv = df2_load_codebook_elem(succ_codebook, b, r, vocab_size, rank, cb_dtype);
          partial = fma(pv * hp[r], sv, partial);
        }
        const float interaction = sub_group_reduce_add(partial);
        if (lane == 0u) {
          const float sc = cand_logits[cidx] + interaction;
          s_score[sg] = sc;
          s_id[sg] = b;
          s_valid[sg] = isnan(sc) ? 0u : 1u;
        }
      } else if (lane == 0u) {
        s_score[sg] = -INFINITY;
        s_id[sg] = 0xFFFFFFFFu;
        s_valid[sg] = 0u;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid == 0u) {
      uint best_idx = 0u;
      uint best_id = 0xFFFFFFFFu;
      float best_score = -INFINITY;
      uint have = 0u;
      for (uint i = 0u; i < top_k; ++i) {
        if (s_valid[i] == 0u) continue;
        const float sc = s_score[i];
        const uint id = s_id[i];
        if (have == 0u || sc > best_score || (sc == best_score && id < best_id)) {
          have = 1u;
          best_score = sc;
          best_id = id;
          best_idx = i;
        }
      }

      uint chosen_id = have ? best_id : 0xFFFFFFFFu;
      if (compute_probs != 0u) {
        const ulong pbase = (ulong)step * (ulong)top_k;
        const float inv_t = (temperature > 0.0f) ? (1.0f / temperature) : 1.0f;
        if (have != 0u) {
          float max_scaled = -INFINITY;
          for (uint i = 0u; i < top_k; ++i) {
            if (s_valid[i] != 0u) {
              max_scaled = fmax(max_scaled, s_score[i] * inv_t);
            }
          }
          float denom = 0.0f;
          for (uint i = 0u; i < top_k; ++i) {
            if (s_valid[i] != 0u) {
              const float w = exp(s_score[i] * inv_t - max_scaled);
              out_probs[pbase + (ulong)i] = w;
              denom += w;
            } else {
              out_probs[pbase + (ulong)i] = 0.0f;
            }
          }
          const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
          for (uint i = 0u; i < top_k; ++i) {
            out_probs[pbase + (ulong)i] *= inv_d;
          }
          // Unbiased categorical draw ~ q = softmax(score / temperature).
          const float u = df2_pcg_u01(sample_seed, step, pred);
          float cdf = 0.0f;
          uint picked_idx = best_idx;
          for (uint i = 0u; i < top_k; ++i) {
            if (s_valid[i] == 0u) continue;
            picked_idx = i;
            cdf += out_probs[pbase + (ulong)i];
            if (u < cdf) break;
          }
          chosen_id = s_id[picked_idx];
        } else {
          for (uint i = 0u; i < top_k; ++i) {
            out_probs[pbase + (ulong)i] = 0.0f;
          }
        }
      } else if (out_probs != 0) {
        const ulong pbase = (ulong)step * (ulong)top_k;
        for (uint i = 0u; i < top_k; ++i) {
          out_probs[pbase + (ulong)i] = (have != 0u && i == best_idx) ? 1.0f : 0.0f;
        }
      }

      out_tokens[step] = chosen_id;
      s_pred = chosen_id;
      s_ok = have;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
}
