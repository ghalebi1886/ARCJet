#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#include "xe_quant_dequant.h"

// ============================================================================
// ARCJet T08 — Peak-Tuned Arrow Lake Arc 140T XMX (dpas) Dense Prefill GEMM
//   - Native INT8 dpas.8x8x32:
//       * W8_XE (gs=128): 4x K=32 accumulated in INT32 before 1 fp32 scale!
//         - M <= 128: BM=32, BN=64  (4 SGs, 32x16/SG, ZERO spills)
//         - M >= 256: BM=32, BN=128 (8 SGs 2x4, 16x32/SG, ZERO spills, 4x fewer fp32 converts!)
//       * Q8_0_XE / W8_XE (gs=32): BM=32, BN=64 (M<=128) & BM=32, BN=128 (M>=256)
//       * W4_XE (symmetric): 4-op SWAR nibble -> int8x4 unpack directly into INT8 dpas.8x8x32!
//   - FP16 dpas.8x8x16:
//       * FP16_XE: BM=32, BN=64 (M<=128) & BM=64, BN=128 (8 SGs 2x4, 2x B L1 reuse for M>=256)
//       * W4_XE (zp) / IQ4_XS_XE / Q4_K_XE / Q5_K_XE / Q6_K_XE: fused register dequant -> FP16 dpas
// ============================================================================

inline void write_c_elem(__global float* C, ulong idx, float val, float alpha, float beta) {
  if (beta == 0.0f) {
    C[idx] = alpha * val;
  } else {
    C[idx] = fma(alpha, val, beta * C[idx]);
  }
}

// ============================================================================
// 1. Vectorized Activation Prep Kernels (FP32 -> zero-padded FP16 or INT8)
// ============================================================================

__kernel void prep_a_f32_to_f16(__global const float* __restrict__ A,
                                __global uint* __restrict__ A_f16,
                                uint M,
                                uint K,
                                uint K_pad) {
  const uint k4 = get_global_id(0);
  const uint m = get_global_id(1);
  const uint k_pad4 = K_pad >> 2;
  if (m >= M || k4 >= k_pad4) return;

  const uint k0 = k4 << 2;
  const ulong row_base = (ulong)m * (ulong)K;
  float4 v;
  if (k0 + 3u < K) {
    v = vload4(0, A + row_base + k0);
  } else {
    v = (float4)(
        (k0 + 0u < K) ? A[row_base + k0 + 0u] : 0.0f,
        (k0 + 1u < K) ? A[row_base + k0 + 1u] : 0.0f,
        (k0 + 2u < K) ? A[row_base + k0 + 2u] : 0.0f,
        (k0 + 3u < K) ? A[row_base + k0 + 3u] : 0.0f);
  }
  const uint u0 = as_uint((half2)((half)v.x, (half)v.y));
  const uint u1 = as_uint((half2)((half)v.z, (half)v.w));
  const ulong dst_idx = (ulong)m * (ulong)(K_pad >> 1) + (ulong)(k4 << 1);
  A_f16[dst_idx + 0ul] = u0;
  A_f16[dst_idx + 1ul] = u1;
}

// Single-pass register-cached FP32 -> per-row INT8 quantization (ZERO second DRAM read for K<=8192!)
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void prep_a_f32_to_i8_row(__global const float* __restrict__ A,
                                   __global uint* __restrict__ A_i8,
                                   __global float* __restrict__ A_scale,
                                   uint M,
                                   uint K,
                                   uint K_pad) {
  const uint m = get_group_id(0);
  if (m >= M) return;
  const uint lid = get_local_id(0);
  const uint lsz = get_local_size(0);
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();

  __local float sg_max[32];
  __global const float* row = A + (ulong)m * (ulong)K;
  const uint k_pad4 = K_pad >> 2;
  __global uint* dst = A_i8 + (ulong)m * (ulong)k_pad4;

  // Fast 1-pass path when K == K_pad and K_pad <= lsz * 16 (e.g., lsz=128 -> K<=2048)
  if (K == K_pad && k_pad4 <= lsz * 4u) {
    float4 r0 = (lid + 0u * lsz < k_pad4) ? vload4(lid + 0u * lsz, row) : (float4)(0.0f);
    float4 r1 = (lid + 1u * lsz < k_pad4) ? vload4(lid + 1u * lsz, row) : (float4)(0.0f);
    float4 r2 = (lid + 2u * lsz < k_pad4) ? vload4(lid + 2u * lsz, row) : (float4)(0.0f);
    float4 r3 = (lid + 3u * lsz < k_pad4) ? vload4(lid + 3u * lsz, row) : (float4)(0.0f);

    float4 vmax4 = fmax(fmax(fabs(r0), fabs(r1)), fmax(fabs(r2), fabs(r3)));
    float local_max = fmax(fmax(vmax4.x, vmax4.y), fmax(vmax4.z, vmax4.w));
    float smax = sub_group_reduce_max(local_max);
    if (lane == 0u) sg_max[sg] = smax;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg == 0u) {
      const uint nsg = lsz >> 3;
      float v = 0.0f;
      for (uint i = lane; i < nsg; i += 8u) v = fmax(v, sg_max[i]);
      float rmax = sub_group_reduce_max(v);
      if (lane == 0u) {
        sg_max[0] = rmax;
        A_scale[m] = (rmax > 0.0f) ? (rmax * (1.0f / 127.0f)) : 0.0f;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float rmax = sg_max[0];
    const float inv_scale = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
    if (lid + 0u * lsz < k_pad4) dst[lid + 0u * lsz] = as_uint(convert_char4_sat_rte(r0 * inv_scale));
    if (lid + 1u * lsz < k_pad4) dst[lid + 1u * lsz] = as_uint(convert_char4_sat_rte(r1 * inv_scale));
    if (lid + 2u * lsz < k_pad4) dst[lid + 2u * lsz] = as_uint(convert_char4_sat_rte(r2 * inv_scale));
    if (lid + 3u * lsz < k_pad4) dst[lid + 3u * lsz] = as_uint(convert_char4_sat_rte(r3 * inv_scale));
    return;
  }

  // Fast 1-pass path for K <= 8192 (lsz=256, 8 float4s/thread = 8192 floats, zero second DRAM read!)
  if (K == K_pad && k_pad4 <= lsz * 8u) {
    float4 r0 = (lid + 0u * lsz < k_pad4) ? vload4(lid + 0u * lsz, row) : (float4)(0.0f);
    float4 r1 = (lid + 1u * lsz < k_pad4) ? vload4(lid + 1u * lsz, row) : (float4)(0.0f);
    float4 r2 = (lid + 2u * lsz < k_pad4) ? vload4(lid + 2u * lsz, row) : (float4)(0.0f);
    float4 r3 = (lid + 3u * lsz < k_pad4) ? vload4(lid + 3u * lsz, row) : (float4)(0.0f);
    float4 r4 = (lid + 4u * lsz < k_pad4) ? vload4(lid + 4u * lsz, row) : (float4)(0.0f);
    float4 r5 = (lid + 5u * lsz < k_pad4) ? vload4(lid + 5u * lsz, row) : (float4)(0.0f);
    float4 r6 = (lid + 6u * lsz < k_pad4) ? vload4(lid + 6u * lsz, row) : (float4)(0.0f);
    float4 r7 = (lid + 7u * lsz < k_pad4) ? vload4(lid + 7u * lsz, row) : (float4)(0.0f);

    float4 vmax4 = fmax(fmax(fmax(fabs(r0), fabs(r1)), fmax(fabs(r2), fabs(r3))),
                        fmax(fmax(fabs(r4), fabs(r5)), fmax(fabs(r6), fabs(r7))));
    float local_max = fmax(fmax(vmax4.x, vmax4.y), fmax(vmax4.z, vmax4.w));
    float smax = sub_group_reduce_max(local_max);
    if (lane == 0u) sg_max[sg] = smax;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg == 0u) {
      const uint nsg = lsz >> 3;
      float v = 0.0f;
      for (uint i = lane; i < nsg; i += 8u) v = fmax(v, sg_max[i]);
      float rmax = sub_group_reduce_max(v);
      if (lane == 0u) {
        sg_max[0] = rmax;
        A_scale[m] = (rmax > 0.0f) ? (rmax * (1.0f / 127.0f)) : 0.0f;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float rmax = sg_max[0];
    const float inv_scale = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
    if (lid + 0u * lsz < k_pad4) dst[lid + 0u * lsz] = as_uint(convert_char4_sat_rte(r0 * inv_scale));
    if (lid + 1u * lsz < k_pad4) dst[lid + 1u * lsz] = as_uint(convert_char4_sat_rte(r1 * inv_scale));
    if (lid + 2u * lsz < k_pad4) dst[lid + 2u * lsz] = as_uint(convert_char4_sat_rte(r2 * inv_scale));
    if (lid + 3u * lsz < k_pad4) dst[lid + 3u * lsz] = as_uint(convert_char4_sat_rte(r3 * inv_scale));
    if (lid + 4u * lsz < k_pad4) dst[lid + 4u * lsz] = as_uint(convert_char4_sat_rte(r4 * inv_scale));
    if (lid + 5u * lsz < k_pad4) dst[lid + 5u * lsz] = as_uint(convert_char4_sat_rte(r5 * inv_scale));
    if (lid + 6u * lsz < k_pad4) dst[lid + 6u * lsz] = as_uint(convert_char4_sat_rte(r6 * inv_scale));
    if (lid + 7u * lsz < k_pad4) dst[lid + 7u * lsz] = as_uint(convert_char4_sat_rte(r7 * inv_scale));
    return;
  }

  const uint K4_full = K >> 2;
  float4 vmax4 = (float4)(0.0f);
  for (uint k4 = lid; k4 < K4_full; k4 += lsz) {
    vmax4 = fmax(vmax4, fabs(vload4(k4, row)));
  }
  float local_max = fmax(fmax(vmax4.x, vmax4.y), fmax(vmax4.z, vmax4.w));
  if (lid == 0u) {
    for (uint k = K4_full << 2; k < K; ++k) {
      local_max = fmax(local_max, fabs(row[k]));
    }
  }
  float smax = sub_group_reduce_max(local_max);
  if (lane == 0u) sg_max[sg] = smax;
  barrier(CLK_LOCAL_MEM_FENCE);

  if (sg == 0u) {
    const uint nsg = lsz >> 3;
    float v = 0.0f;
    for (uint i = lane; i < nsg; i += 8u) v = fmax(v, sg_max[i]);
    float rmax = sub_group_reduce_max(v);
    if (lane == 0u) {
      sg_max[0] = rmax;
      A_scale[m] = (rmax > 0.0f) ? (rmax * (1.0f / 127.0f)) : 0.0f;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  const float rmax = sg_max[0];
  const float inv_scale = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
  for (uint k4 = lid; k4 < k_pad4; k4 += lsz) {
    const uint k0 = k4 << 2;
    float4 fv;
    if (k0 + 3u < K) {
      fv = vload4(k4, row);
    } else {
      fv = (float4)(
          (k0 + 0u < K) ? row[k0 + 0u] : 0.0f,
          (k0 + 1u < K) ? row[k0 + 1u] : 0.0f,
          (k0 + 2u < K) ? row[k0 + 2u] : 0.0f,
          (k0 + 3u < K) ? row[k0 + 3u] : 0.0f);
    }
    dst[k4] = as_uint(convert_char4_sat_rte(fv * inv_scale));
  }
}

inline void store_i8x4_and_sg_sum(float4 fv, float inv_scale, uint kb, uint lane,
                                  __global uint* dst, __global int* dst_sum) {
  const char4 q = convert_char4_sat_rte(fv * inv_scale);
  dst[kb * 8u + lane] = as_uint(q);
  const int lsum = (int)q.x + (int)q.y + (int)q.z + (int)q.w;
  const int bsum = sub_group_reduce_add(lsum);
  if (lane == 0u) {
    dst_sum[kb] = bsum;
  }
}

// Single-pass register-cached FP32 -> per-row INT8 quantization + exact per-32-element int32 sums
// `A_sum_i32[m * K32 + kb] = sum_{i=0..31} (int)A_i8[m, kb*32 + i]` for W6_XE / W5_XE scale-word ZP.
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void prep_a_f32_to_i8_row_sum(__global const float* __restrict__ A,
                                       __global uint* __restrict__ A_i8,
                                       __global float* __restrict__ A_scale,
                                       __global int* __restrict__ A_sum_i32,
                                       uint M,
                                       uint K,
                                       uint K_pad) {
  __local float sg_max[32];
  const uint m = get_group_id(0);
  if (m >= M) return;
  const uint lid = get_local_id(0);
  const uint lsz = get_local_size(0);
  const uint sg = get_sub_group_id();
  const uint nsg = lsz >> 3;
  const uint lane = get_sub_group_local_id();

  __global const float* row = A + (ulong)m * (ulong)K;
  const uint k_pad4 = K_pad >> 2;
  const uint K32 = K_pad >> 5;
  __global uint* dst = A_i8 + (ulong)m * (ulong)k_pad4;
  __global int* dst_sum = A_sum_i32 + (ulong)m * (ulong)K32;

  // Fast 1-pass path when K == K_pad and K32 <= nsg * 4 (e.g., lsz=128 -> K<=2048)
  if (K == K_pad && K32 <= nsg * 4u) {
    const uint kb0 = sg + 0u * nsg;
    const uint kb1 = sg + 1u * nsg;
    const uint kb2 = sg + 2u * nsg;
    const uint kb3 = sg + 3u * nsg;
    const float4 r0 = (kb0 < K32) ? vload4(kb0 * 8u + lane, row) : (float4)(0.0f);
    const float4 r1 = (kb1 < K32) ? vload4(kb1 * 8u + lane, row) : (float4)(0.0f);
    const float4 r2 = (kb2 < K32) ? vload4(kb2 * 8u + lane, row) : (float4)(0.0f);
    const float4 r3 = (kb3 < K32) ? vload4(kb3 * 8u + lane, row) : (float4)(0.0f);

    const float4 vmax4 = fmax(fmax(fabs(r0), fabs(r1)), fmax(fabs(r2), fabs(r3)));
    const float local_max = fmax(fmax(vmax4.x, vmax4.y), fmax(vmax4.z, vmax4.w));
    const float smax = sub_group_reduce_max(local_max);
    if (lane == 0u) sg_max[sg] = smax;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg == 0u) {
      float v = 0.0f;
      for (uint i = lane; i < nsg; i += 8u) v = fmax(v, sg_max[i]);
      const float rmax = sub_group_reduce_max(v);
      if (lane == 0u) {
        sg_max[0] = rmax;
        A_scale[m] = (rmax > 0.0f) ? (rmax * (1.0f / 127.0f)) : 0.0f;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float rmax = sg_max[0];
    const float inv_scale = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
    if (kb0 < K32) store_i8x4_and_sg_sum(r0, inv_scale, kb0, lane, dst, dst_sum);
    if (kb1 < K32) store_i8x4_and_sg_sum(r1, inv_scale, kb1, lane, dst, dst_sum);
    if (kb2 < K32) store_i8x4_and_sg_sum(r2, inv_scale, kb2, lane, dst, dst_sum);
    if (kb3 < K32) store_i8x4_and_sg_sum(r3, inv_scale, kb3, lane, dst, dst_sum);
    return;
  }

  // Fast 1-pass path for K <= 8192 (lsz=256, 8 float4s/thread = 8192 floats, zero second DRAM read!)
  if (K == K_pad && K32 <= nsg * 8u) {
    const uint kb0 = sg + 0u * nsg;
    const uint kb1 = sg + 1u * nsg;
    const uint kb2 = sg + 2u * nsg;
    const uint kb3 = sg + 3u * nsg;
    const uint kb4 = sg + 4u * nsg;
    const uint kb5 = sg + 5u * nsg;
    const uint kb6 = sg + 6u * nsg;
    const uint kb7 = sg + 7u * nsg;
    const float4 r0 = (kb0 < K32) ? vload4(kb0 * 8u + lane, row) : (float4)(0.0f);
    const float4 r1 = (kb1 < K32) ? vload4(kb1 * 8u + lane, row) : (float4)(0.0f);
    const float4 r2 = (kb2 < K32) ? vload4(kb2 * 8u + lane, row) : (float4)(0.0f);
    const float4 r3 = (kb3 < K32) ? vload4(kb3 * 8u + lane, row) : (float4)(0.0f);
    const float4 r4 = (kb4 < K32) ? vload4(kb4 * 8u + lane, row) : (float4)(0.0f);
    const float4 r5 = (kb5 < K32) ? vload4(kb5 * 8u + lane, row) : (float4)(0.0f);
    const float4 r6 = (kb6 < K32) ? vload4(kb6 * 8u + lane, row) : (float4)(0.0f);
    const float4 r7 = (kb7 < K32) ? vload4(kb7 * 8u + lane, row) : (float4)(0.0f);

    const float4 vmax4 = fmax(fmax(fmax(fabs(r0), fabs(r1)), fmax(fabs(r2), fabs(r3))),
                              fmax(fmax(fabs(r4), fabs(r5)), fmax(fabs(r6), fabs(r7))));
    const float local_max = fmax(fmax(vmax4.x, vmax4.y), fmax(vmax4.z, vmax4.w));
    const float smax = sub_group_reduce_max(local_max);
    if (lane == 0u) sg_max[sg] = smax;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg == 0u) {
      float v = 0.0f;
      for (uint i = lane; i < nsg; i += 8u) v = fmax(v, sg_max[i]);
      const float rmax = sub_group_reduce_max(v);
      if (lane == 0u) {
        sg_max[0] = rmax;
        A_scale[m] = (rmax > 0.0f) ? (rmax * (1.0f / 127.0f)) : 0.0f;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float rmax = sg_max[0];
    const float inv_scale = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
    if (kb0 < K32) store_i8x4_and_sg_sum(r0, inv_scale, kb0, lane, dst, dst_sum);
    if (kb1 < K32) store_i8x4_and_sg_sum(r1, inv_scale, kb1, lane, dst, dst_sum);
    if (kb2 < K32) store_i8x4_and_sg_sum(r2, inv_scale, kb2, lane, dst, dst_sum);
    if (kb3 < K32) store_i8x4_and_sg_sum(r3, inv_scale, kb3, lane, dst, dst_sum);
    if (kb4 < K32) store_i8x4_and_sg_sum(r4, inv_scale, kb4, lane, dst, dst_sum);
    if (kb5 < K32) store_i8x4_and_sg_sum(r5, inv_scale, kb5, lane, dst, dst_sum);
    if (kb6 < K32) store_i8x4_and_sg_sum(r6, inv_scale, kb6, lane, dst, dst_sum);
    if (kb7 < K32) store_i8x4_and_sg_sum(r7, inv_scale, kb7, lane, dst, dst_sum);
    return;
  }

  const uint K4_full = K >> 2;
  float4 vmax4 = (float4)(0.0f);
  for (uint k4 = lid; k4 < K4_full; k4 += lsz) {
    vmax4 = fmax(vmax4, fabs(vload4(k4, row)));
  }
  float local_max = fmax(fmax(vmax4.x, vmax4.y), fmax(vmax4.z, vmax4.w));
  if (lid == 0u) {
    for (uint k = K4_full << 2; k < K; ++k) {
      local_max = fmax(local_max, fabs(row[k]));
    }
  }
  const float smax = sub_group_reduce_max(local_max);
  if (lane == 0u) sg_max[sg] = smax;
  barrier(CLK_LOCAL_MEM_FENCE);

  if (sg == 0u) {
    float v = 0.0f;
    for (uint i = lane; i < nsg; i += 8u) v = fmax(v, sg_max[i]);
    const float rmax = sub_group_reduce_max(v);
    if (lane == 0u) {
      sg_max[0] = rmax;
      A_scale[m] = (rmax > 0.0f) ? (rmax * (1.0f / 127.0f)) : 0.0f;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  const float rmax = sg_max[0];
  const float inv_scale = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
  for (uint kb = sg; kb < K32; kb += nsg) {
    const uint k4 = kb * 8u + lane;
    const uint k0 = k4 << 2;
    float4 fv;
    if (k0 + 3u < K) {
      fv = vload4(k4, row);
    } else {
      fv = (float4)(
          (k0 + 0u < K) ? row[k0 + 0u] : 0.0f,
          (k0 + 1u < K) ? row[k0 + 1u] : 0.0f,
          (k0 + 2u < K) ? row[k0 + 2u] : 0.0f,
          (k0 + 3u < K) ? row[k0 + 3u] : 0.0f);
    }
    store_i8x4_and_sg_sum(fv, inv_scale, kb, lane, dst, dst_sum);
  }
}

// ============================================================================
// 2. Shared Epilogue Macros
// ============================================================================

#define STORE_TILE_8X8(C_ptr, m0_val, row_off, cn_val, M_val, N_val, v_f8, alpha_v, beta_v) \
  do { \
    if ((cn_val) < (N_val)) { \
      const uint _r0 = (m0_val) + (row_off); \
      if (_r0 + 7u < (M_val)) { \
        __global float* _cp = (C_ptr) + (ulong)_r0 * (ulong)(N_val) + (cn_val); \
        const uint _ns = (N_val); \
        if ((beta_v) == 0.0f) { \
          _cp[0u * _ns] = (alpha_v) * (v_f8).s0; \
          _cp[1u * _ns] = (alpha_v) * (v_f8).s1; \
          _cp[2u * _ns] = (alpha_v) * (v_f8).s2; \
          _cp[3u * _ns] = (alpha_v) * (v_f8).s3; \
          _cp[4u * _ns] = (alpha_v) * (v_f8).s4; \
          _cp[5u * _ns] = (alpha_v) * (v_f8).s5; \
          _cp[6u * _ns] = (alpha_v) * (v_f8).s6; \
          _cp[7u * _ns] = (alpha_v) * (v_f8).s7; \
        } else { \
          _cp[0u * _ns] = fma((alpha_v), (v_f8).s0, (beta_v) * _cp[0u * _ns]); \
          _cp[1u * _ns] = fma((alpha_v), (v_f8).s1, (beta_v) * _cp[1u * _ns]); \
          _cp[2u * _ns] = fma((alpha_v), (v_f8).s2, (beta_v) * _cp[2u * _ns]); \
          _cp[3u * _ns] = fma((alpha_v), (v_f8).s3, (beta_v) * _cp[3u * _ns]); \
          _cp[4u * _ns] = fma((alpha_v), (v_f8).s4, (beta_v) * _cp[4u * _ns]); \
          _cp[5u * _ns] = fma((alpha_v), (v_f8).s5, (beta_v) * _cp[5u * _ns]); \
          _cp[6u * _ns] = fma((alpha_v), (v_f8).s6, (beta_v) * _cp[6u * _ns]); \
          _cp[7u * _ns] = fma((alpha_v), (v_f8).s7, (beta_v) * _cp[7u * _ns]); \
        } \
      } else { \
        if (_r0 + 0u < (M_val)) write_c_elem((C_ptr), (ulong)(_r0 + 0u) * (ulong)(N_val) + (cn_val), (v_f8).s0, (alpha_v), (beta_v)); \
        if (_r0 + 1u < (M_val)) write_c_elem((C_ptr), (ulong)(_r0 + 1u) * (ulong)(N_val) + (cn_val), (v_f8).s1, (alpha_v), (beta_v)); \
        if (_r0 + 2u < (M_val)) write_c_elem((C_ptr), (ulong)(_r0 + 2u) * (ulong)(N_val) + (cn_val), (v_f8).s2, (alpha_v), (beta_v)); \
        if (_r0 + 3u < (M_val)) write_c_elem((C_ptr), (ulong)(_r0 + 3u) * (ulong)(N_val) + (cn_val), (v_f8).s3, (alpha_v), (beta_v)); \
        if (_r0 + 4u < (M_val)) write_c_elem((C_ptr), (ulong)(_r0 + 4u) * (ulong)(N_val) + (cn_val), (v_f8).s4, (alpha_v), (beta_v)); \
        if (_r0 + 5u < (M_val)) write_c_elem((C_ptr), (ulong)(_r0 + 5u) * (ulong)(N_val) + (cn_val), (v_f8).s5, (alpha_v), (beta_v)); \
        if (_r0 + 6u < (M_val)) write_c_elem((C_ptr), (ulong)(_r0 + 6u) * (ulong)(N_val) + (cn_val), (v_f8).s6, (alpha_v), (beta_v)); \
        if (_r0 + 7u < (M_val)) write_c_elem((C_ptr), (ulong)(_r0 + 7u) * (ulong)(N_val) + (cn_val), (v_f8).s7, (alpha_v), (beta_v)); \
      } \
    } \
  } while (0)

#define STORE_TILE_8X8_SCALED(C_ptr, m0_val, row_off, cn_val, M_val, N_val, v_f8, asc_f8, alpha_v, beta_v) \
  do { \
    const float8 _sv = (v_f8) * (asc_f8); \
    STORE_TILE_8X8((C_ptr), (m0_val), (row_off), (cn_val), (M_val), (N_val), _sv, (alpha_v), (beta_v)); \
  } while (0)

inline float8 load_a_scale8(__global const float* A_scale, uint m0, uint row_off, uint M) {
  const uint r = m0 + row_off;
  return (float8)(
      (r + 0u < M) ? A_scale[r + 0u] : 0.0f,
      (r + 1u < M) ? A_scale[r + 1u] : 0.0f,
      (r + 2u < M) ? A_scale[r + 2u] : 0.0f,
      (r + 3u < M) ? A_scale[r + 3u] : 0.0f,
      (r + 4u < M) ? A_scale[r + 4u] : 0.0f,
      (r + 5u < M) ? A_scale[r + 5u] : 0.0f,
      (r + 6u < M) ? A_scale[r + 6u] : 0.0f,
      (r + 7u < M) ? A_scale[r + 7u] : 0.0f);
}

// ============================================================================
// 3. FP16_XE XMX (dpas.8x8x16)
//    - M <= 128 : BM=32, BN=64  (4 SGs, 32x16/SG, BK=32)
//    - M >= 256 : BM=64, BN=128 (8 SGs 2x4, 32x32/SG, BK=32 -> 2x B L1 reuse!)
// ============================================================================

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_fp16_xe_xmx_bn64(__global const uint* __restrict__ B_vnni2,
                                    __global const uint* __restrict__ A_f16,
                                    __global float* __restrict__ C,
                                    uint M,
                                    uint N,
                                    uint K_pad,
                                    float alpha,
                                    float beta) {
  __local uint As[2][4][64];

  const uint by = get_group_id(0);
  const uint bx = get_group_id(1);
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();

  const uint m0 = by * 32u;
  const uint n0 = bx * 64u + sg * 16u;
  const uint K2 = K_pad >> 1;
  const uint K16 = K_pad >> 4;
  const uint nb_cnt = (N + 7u) >> 3;

  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u);
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u);
  __global const uint* Bp0 = B_vnni2 + (ulong)nb0 * (ulong)K16 * 64ul;
  __global const uint* Bp1 = B_vnni2 + (ulong)nb1 * (ulong)K16 * 64ul;

  float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f);
  float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f);
  float8 c20 = (float8)(0.0f), c21 = (float8)(0.0f);
  float8 c30 = (float8)(0.0f), c31 = (float8)(0.0f);

  const uint r_base = m0 + sg * 8u;
  for (uint kb = 0u; kb < K16; kb += 2u) {
    const uint k2_base = kb * 8u;
    const uint has_second = (kb + 1u < K16) ? 1u : 0u;

    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
      const uint mr = r_base + r;
      if (mr < M) {
        __global const uint* ar = A_f16 + (ulong)mr * (ulong)K2 + k2_base;
        As[0][sg][r * 8u + lane] = ar[lane];
        As[1][sg][r * 8u + lane] = has_second ? ar[8u + lane] : 0u;
      } else {
        As[0][sg][r * 8u + lane] = 0u;
        As[1][sg][r * 8u + lane] = 0u;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    {
      const int8 a0 = as_int8(intel_sub_group_block_read8(&As[0][0][0]));
      const int8 a1 = as_int8(intel_sub_group_block_read8(&As[0][1][0]));
      const int8 a2 = as_int8(intel_sub_group_block_read8(&As[0][2][0]));
      const int8 a3 = as_int8(intel_sub_group_block_read8(&As[0][3][0]));
      const ulong boff = (ulong)kb * 64ul;
      const int8 b0 = as_int8(intel_sub_group_block_read8(Bp0 + boff));
      const int8 b1 = as_int8(intel_sub_group_block_read8(Bp1 + boff));
      c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b0, c00);
      c01 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b1, c01);
      c10 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b0, c10);
      c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b1, c11);
      c20 = intel_sub_group_f16_f16_matrix_mad_k16(a2, b0, c20);
      c21 = intel_sub_group_f16_f16_matrix_mad_k16(a2, b1, c21);
      c30 = intel_sub_group_f16_f16_matrix_mad_k16(a3, b0, c30);
      c31 = intel_sub_group_f16_f16_matrix_mad_k16(a3, b1, c31);
    }
    if (has_second) {
      const int8 a0 = as_int8(intel_sub_group_block_read8(&As[1][0][0]));
      const int8 a1 = as_int8(intel_sub_group_block_read8(&As[1][1][0]));
      const int8 a2 = as_int8(intel_sub_group_block_read8(&As[1][2][0]));
      const int8 a3 = as_int8(intel_sub_group_block_read8(&As[1][3][0]));
      const ulong boff = (ulong)(kb + 1u) * 64ul;
      const int8 b0 = as_int8(intel_sub_group_block_read8(Bp0 + boff));
      const int8 b1 = as_int8(intel_sub_group_block_read8(Bp1 + boff));
      c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b0, c00);
      c01 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b1, c01);
      c10 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b0, c10);
      c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b1, c11);
      c20 = intel_sub_group_f16_f16_matrix_mad_k16(a2, b0, c20);
      c21 = intel_sub_group_f16_f16_matrix_mad_k16(a2, b1, c21);
      c30 = intel_sub_group_f16_f16_matrix_mad_k16(a3, b0, c30);
      c31 = intel_sub_group_f16_f16_matrix_mad_k16(a3, b1, c31);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  const uint cn = n0 + lane;
  STORE_TILE_8X8(C, m0,  0u, cn + 0u, M, N, c00, alpha, beta);
  STORE_TILE_8X8(C, m0,  0u, cn + 8u, M, N, c01, alpha, beta);
  STORE_TILE_8X8(C, m0,  8u, cn + 0u, M, N, c10, alpha, beta);
  STORE_TILE_8X8(C, m0,  8u, cn + 8u, M, N, c11, alpha, beta);
  STORE_TILE_8X8(C, m0, 16u, cn + 0u, M, N, c20, alpha, beta);
  STORE_TILE_8X8(C, m0, 16u, cn + 8u, M, N, c21, alpha, beta);
  STORE_TILE_8X8(C, m0, 24u, cn + 0u, M, N, c30, alpha, beta);
  STORE_TILE_8X8(C, m0, 24u, cn + 8u, M, N, c31, alpha, beta);
}

// BM=32, BN=128, 4 subgroups (32 threads/WG, 32x32/SG = 16 float8s, 2 WGs/Xe-core!)
// Coalesced uint A_f16 loads (matching Probe 2B's 8.18 TFLOPS kernel structure)
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_fp16_xe_xmx_bn128(__global const uint* __restrict__ B_vnni2,
                                     __global const uint* __restrict__ A_f16,
                                     __global float* __restrict__ C,
                                     uint M,
                                     uint N,
                                     uint K_pad,
                                     float alpha,
                                     float beta) {
  __local uint As[2][4][64];

  const uint by = get_group_id(0);  // M / 32
  const uint bx = get_group_id(1);  // N / 128
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();

  const uint m0 = by * 32u;
  const uint n0 = bx * 128u + sg * 32u;
  const uint K2 = K_pad >> 1;
  const uint K16 = K_pad >> 4;
  const uint nb_cnt = (N + 7u) >> 3;

  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u);
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u);
  const uint nb2 = min((n0 >> 3) + 2u, nb_cnt - 1u);
  const uint nb3 = min((n0 >> 3) + 3u, nb_cnt - 1u);
  __global const uint* Bp0 = B_vnni2 + (ulong)nb0 * (ulong)K16 * 64ul;
  __global const uint* Bp1 = B_vnni2 + (ulong)nb1 * (ulong)K16 * 64ul;
  __global const uint* Bp2 = B_vnni2 + (ulong)nb2 * (ulong)K16 * 64ul;
  __global const uint* Bp3 = B_vnni2 + (ulong)nb3 * (ulong)K16 * 64ul;

  float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f), c02 = (float8)(0.0f), c03 = (float8)(0.0f);
  float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f), c12 = (float8)(0.0f), c13 = (float8)(0.0f);
  float8 c20 = (float8)(0.0f), c21 = (float8)(0.0f), c22 = (float8)(0.0f), c23 = (float8)(0.0f);
  float8 c30 = (float8)(0.0f), c31 = (float8)(0.0f), c32 = (float8)(0.0f), c33 = (float8)(0.0f);

  const uint r_base = m0 + sg * 8u;
  const uint full_m = (r_base + 7u < M) ? 1u : 0u;
  const uint K16_even = K16 & ~1u;

  for (uint kb = 0u; kb < K16_even; kb += 2u) {
    const uint k2_base = kb * 8u;
    if (full_m) {
      #pragma unroll
      for (uint r = 0u; r < 8u; ++r) {
        __global const uint* ar = A_f16 + (r_base + r) * K2 + k2_base;
        As[0][sg][r * 8u + lane] = ar[lane];
        As[1][sg][r * 8u + lane] = ar[8u + lane];
      }
    } else {
      #pragma unroll
      for (uint r = 0u; r < 8u; ++r) {
        const uint mr = r_base + r;
        if (mr < M) {
          __global const uint* ar = A_f16 + mr * K2 + k2_base;
          As[0][sg][r * 8u + lane] = ar[lane];
          As[1][sg][r * 8u + lane] = ar[8u + lane];
        } else {
          As[0][sg][r * 8u + lane] = 0u;
          As[1][sg][r * 8u + lane] = 0u;
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    #pragma unroll
    for (uint ks = 0u; ks < 2u; ++ks) {
      const int8 a0 = as_int8(intel_sub_group_block_read8(&As[ks][0][0]));
      const int8 a1 = as_int8(intel_sub_group_block_read8(&As[ks][1][0]));
      const int8 a2 = as_int8(intel_sub_group_block_read8(&As[ks][2][0]));
      const int8 a3 = as_int8(intel_sub_group_block_read8(&As[ks][3][0]));

      const uint boff = (kb + ks) * 64u;
      const int8 b0 = as_int8(intel_sub_group_block_read8(Bp0 + boff));
      const int8 b1 = as_int8(intel_sub_group_block_read8(Bp1 + boff));
      const int8 b2 = as_int8(intel_sub_group_block_read8(Bp2 + boff));
      const int8 b3 = as_int8(intel_sub_group_block_read8(Bp3 + boff));

      c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b0, c00);
      c01 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b1, c01);
      c02 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b2, c02);
      c03 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b3, c03);

      c10 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b0, c10);
      c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b1, c11);
      c12 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b2, c12);
      c13 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b3, c13);

      c20 = intel_sub_group_f16_f16_matrix_mad_k16(a2, b0, c20);
      c21 = intel_sub_group_f16_f16_matrix_mad_k16(a2, b1, c21);
      c22 = intel_sub_group_f16_f16_matrix_mad_k16(a2, b2, c22);
      c23 = intel_sub_group_f16_f16_matrix_mad_k16(a2, b3, c23);

      c30 = intel_sub_group_f16_f16_matrix_mad_k16(a3, b0, c30);
      c31 = intel_sub_group_f16_f16_matrix_mad_k16(a3, b1, c31);
      c32 = intel_sub_group_f16_f16_matrix_mad_k16(a3, b2, c32);
      c33 = intel_sub_group_f16_f16_matrix_mad_k16(a3, b3, c33);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  if (K16 > K16_even) {
    const uint kb = K16_even;
    const uint k2_base = kb * 8u;
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
      const uint mr = r_base + r;
      As[0][sg][r * 8u + lane] = (mr < M) ? A_f16[mr * K2 + k2_base + lane] : 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const int8 a0 = as_int8(intel_sub_group_block_read8(&As[0][0][0]));
    const int8 a1 = as_int8(intel_sub_group_block_read8(&As[0][1][0]));
    const int8 a2 = as_int8(intel_sub_group_block_read8(&As[0][2][0]));
    const int8 a3 = as_int8(intel_sub_group_block_read8(&As[0][3][0]));
    const uint boff = kb * 64u;
    const int8 b0 = as_int8(intel_sub_group_block_read8(Bp0 + boff));
    const int8 b1 = as_int8(intel_sub_group_block_read8(Bp1 + boff));
    const int8 b2 = as_int8(intel_sub_group_block_read8(Bp2 + boff));
    const int8 b3 = as_int8(intel_sub_group_block_read8(Bp3 + boff));
    c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b0, c00);
    c01 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b1, c01);
    c02 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b2, c02);
    c03 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b3, c03);
    c10 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b0, c10);
    c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b1, c11);
    c12 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b2, c12);
    c13 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b3, c13);
    c20 = intel_sub_group_f16_f16_matrix_mad_k16(a2, b0, c20);
    c21 = intel_sub_group_f16_f16_matrix_mad_k16(a2, b1, c21);
    c22 = intel_sub_group_f16_f16_matrix_mad_k16(a2, b2, c22);
    c23 = intel_sub_group_f16_f16_matrix_mad_k16(a2, b3, c23);
    c30 = intel_sub_group_f16_f16_matrix_mad_k16(a3, b0, c30);
    c31 = intel_sub_group_f16_f16_matrix_mad_k16(a3, b1, c31);
    c32 = intel_sub_group_f16_f16_matrix_mad_k16(a3, b2, c32);
    c33 = intel_sub_group_f16_f16_matrix_mad_k16(a3, b3, c33);
  }

  const uint cn = n0 + lane;
  STORE_TILE_8X8(C, m0,  0u, cn +  0u, M, N, c00, alpha, beta);
  STORE_TILE_8X8(C, m0,  0u, cn +  8u, M, N, c01, alpha, beta);
  STORE_TILE_8X8(C, m0,  0u, cn + 16u, M, N, c02, alpha, beta);
  STORE_TILE_8X8(C, m0,  0u, cn + 24u, M, N, c03, alpha, beta);
  STORE_TILE_8X8(C, m0,  8u, cn +  0u, M, N, c10, alpha, beta);
  STORE_TILE_8X8(C, m0,  8u, cn +  8u, M, N, c11, alpha, beta);
  STORE_TILE_8X8(C, m0,  8u, cn + 16u, M, N, c12, alpha, beta);
  STORE_TILE_8X8(C, m0,  8u, cn + 24u, M, N, c13, alpha, beta);
  STORE_TILE_8X8(C, m0, 16u, cn +  0u, M, N, c20, alpha, beta);
  STORE_TILE_8X8(C, m0, 16u, cn +  8u, M, N, c21, alpha, beta);
  STORE_TILE_8X8(C, m0, 16u, cn + 16u, M, N, c22, alpha, beta);
  STORE_TILE_8X8(C, m0, 16u, cn + 24u, M, N, c23, alpha, beta);
  STORE_TILE_8X8(C, m0, 24u, cn +  0u, M, N, c30, alpha, beta);
  STORE_TILE_8X8(C, m0, 24u, cn +  8u, M, N, c31, alpha, beta);
  STORE_TILE_8X8(C, m0, 24u, cn + 16u, M, N, c32, alpha, beta);
  STORE_TILE_8X8(C, m0, 24u, cn + 24u, M, N, c33, alpha, beta);
}

// ============================================================================
// 4. Native INT8 XMX (dpas.8x8x32) for W8_XE (gs=128 & gs=32) & Q8_0_XE
// ============================================================================

// --- W8_XE group_size=128, M <= 128: BM=32, BN=64 (4 SGs, 32x16/SG, 4x K=32 in INT32) ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_w8_g128_xmx_bn64(__global const uchar* __restrict__ W,
                                    __global const uint* __restrict__ A_i8,
                                    __global const float* __restrict__ A_scale,
                                    __global float* __restrict__ C,
                                    uint M,
                                    uint N,
                                    uint K_pad,
                                    float alpha,
                                    float beta) {
  __local uint As[2][4][4][64];

  const uint by = get_group_id(0);
  const uint bx = get_group_id(1);
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();

  const uint m0 = by * 32u;
  const uint n0 = bx * 64u + sg * 16u;
  const uint K4 = K_pad >> 2;
  const uint K32 = K_pad >> 5;
  const uint num_kg = K_pad >> 7;
  const uint nb_cnt = (N + 7u) >> 3;

  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 256ul;
  __global const uint* B_vnni4 = (__global const uint*)W;
  __global const ushort* B_sc = (__global const ushort*)(W + p1_bytes);

  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u);
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u);
  __global const uint* Bp0 = B_vnni4 + (ulong)nb0 * (ulong)K32 * 64ul;
  __global const uint* Bp1 = B_vnni4 + (ulong)nb1 * (ulong)K32 * 64ul;

  float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f);
  float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f);
  float8 c20 = (float8)(0.0f), c21 = (float8)(0.0f);
  float8 c30 = (float8)(0.0f), c31 = (float8)(0.0f);

  const uint r_base = m0 + sg * 8u;
  for (uint kg = 0u; kg < num_kg; ++kg) {
    const uint cbuf = kg & 1u;
    const uint k4_base = kg * 32u;
    const uint kb_base = kg * 4u;

    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
      const uint mr = r_base + r;
      if (mr < M) {
        __global const uint* ar = A_i8 + (ulong)mr * (ulong)K4 + k4_base;
        As[cbuf][0][sg][r * 8u + lane] = ar[0u + lane];
        As[cbuf][1][sg][r * 8u + lane] = ar[8u + lane];
        As[cbuf][2][sg][r * 8u + lane] = ar[16u + lane];
        As[cbuf][3][sg][r * 8u + lane] = ar[24u + lane];
      } else {
        As[cbuf][0][sg][r * 8u + lane] = 0u;
        As[cbuf][1][sg][r * 8u + lane] = 0u;
        As[cbuf][2][sg][r * 8u + lane] = 0u;
        As[cbuf][3][sg][r * 8u + lane] = 0u;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int8 i00 = (int8)(0), i01 = (int8)(0);
    int8 i10 = (int8)(0), i11 = (int8)(0);
    int8 i20 = (int8)(0), i21 = (int8)(0);
    int8 i30 = (int8)(0), i31 = (int8)(0);

    #pragma unroll
    for (uint ks = 0u; ks < 4u; ++ks) {
      const int8 a0 = as_int8(intel_sub_group_block_read8(&As[cbuf][ks][0][0]));
      const int8 a1 = as_int8(intel_sub_group_block_read8(&As[cbuf][ks][1][0]));
      const int8 a2 = as_int8(intel_sub_group_block_read8(&As[cbuf][ks][2][0]));
      const int8 a3 = as_int8(intel_sub_group_block_read8(&As[cbuf][ks][3][0]));

      const ulong boff = (ulong)(kb_base + ks) * 64ul;
      const int8 b0 = as_int8(intel_sub_group_block_read8(Bp0 + boff));
      const int8 b1 = as_int8(intel_sub_group_block_read8(Bp1 + boff));

      i00 = intel_sub_group_i8_i8_matrix_mad_k32(a0, b0, i00);
      i01 = intel_sub_group_i8_i8_matrix_mad_k32(a0, b1, i01);
      i10 = intel_sub_group_i8_i8_matrix_mad_k32(a1, b0, i10);
      i11 = intel_sub_group_i8_i8_matrix_mad_k32(a1, b1, i11);
      i20 = intel_sub_group_i8_i8_matrix_mad_k32(a2, b0, i20);
      i21 = intel_sub_group_i8_i8_matrix_mad_k32(a2, b1, i21);
      i30 = intel_sub_group_i8_i8_matrix_mad_k32(a3, b0, i30);
      i31 = intel_sub_group_i8_i8_matrix_mad_k32(a3, b1, i31);
    }

    const float sc0 = u16_to_f32(B_sc[soa_sg8_idx(nb0, kg, num_kg, lane)]);
    const float sc1 = u16_to_f32(B_sc[soa_sg8_idx(nb1, kg, num_kg, lane)]);
    c00 = fma(convert_float8(i00), sc0, c00);
    c01 = fma(convert_float8(i01), sc1, c01);
    c10 = fma(convert_float8(i10), sc0, c10);
    c11 = fma(convert_float8(i11), sc1, c11);
    c20 = fma(convert_float8(i20), sc0, c20);
    c21 = fma(convert_float8(i21), sc1, c21);
    c30 = fma(convert_float8(i30), sc0, c30);
    c31 = fma(convert_float8(i31), sc1, c31);
  }

  const float8 as0 = load_a_scale8(A_scale, m0,  0u, M);
  const float8 as1 = load_a_scale8(A_scale, m0,  8u, M);
  const float8 as2 = load_a_scale8(A_scale, m0, 16u, M);
  const float8 as3 = load_a_scale8(A_scale, m0, 24u, M);
  const uint cn = n0 + lane;
  STORE_TILE_8X8_SCALED(C, m0,  0u, cn + 0u, M, N, c00, as0, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0,  0u, cn + 8u, M, N, c01, as0, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0,  8u, cn + 0u, M, N, c10, as1, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0,  8u, cn + 8u, M, N, c11, as1, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 16u, cn + 0u, M, N, c20, as2, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 16u, cn + 8u, M, N, c21, as2, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 24u, cn + 0u, M, N, c30, as3, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 24u, cn + 8u, M, N, c31, as3, alpha, beta);
}

// --- W8_XE / Q8_0_XE group_size=32 ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_w8_g32_xmx_bn64(__global const uchar* __restrict__ W,
                                   __global const uint* __restrict__ A_i8,
                                   __global const float* __restrict__ A_scale,
                                   __global float* __restrict__ C,
                                   uint M,
                                   uint N,
                                   uint K_pad,
                                   float alpha,
                                   float beta) {
  __local uint As[2][4][64];

  const uint by = get_group_id(0);
  const uint bx = get_group_id(1);
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();

  const uint m0 = by * 32u;
  const uint n0 = bx * 64u + sg * 16u;
  const uint K4 = K_pad >> 2;
  const uint K32 = K_pad >> 5;
  const uint nb_cnt = (N + 7u) >> 3;

  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 256ul;
  __global const uint* B_vnni4 = (__global const uint*)W;
  __global const ushort* B_sc = (__global const ushort*)(W + p1_bytes);

  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u);
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u);
  __global const uint* Bp0 = B_vnni4 + (ulong)nb0 * (ulong)K32 * 64ul;
  __global const uint* Bp1 = B_vnni4 + (ulong)nb1 * (ulong)K32 * 64ul;

  float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f);
  float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f);
  float8 c20 = (float8)(0.0f), c21 = (float8)(0.0f);
  float8 c30 = (float8)(0.0f), c31 = (float8)(0.0f);

  const uint r_base = m0 + sg * 8u;
  for (uint kb = 0u; kb < K32; kb += 2u) {
    const uint k4_base = kb * 8u;
    const uint steps = min(2u, K32 - kb);

    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
      const uint mr = r_base + r;
      if (mr < M) {
        __global const uint* ar = A_i8 + (ulong)mr * (ulong)K4 + k4_base;
        As[0][sg][r * 8u + lane] = ar[lane];
        As[1][sg][r * 8u + lane] = (steps > 1u) ? ar[8u + lane] : 0u;
      } else {
        As[0][sg][r * 8u + lane] = 0u;
        As[1][sg][r * 8u + lane] = 0u;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    #pragma unroll
    for (uint ks = 0u; ks < 2u; ++ks) {
      if (ks < steps) {
        const uint kbi = kb + ks;
        const int8 a0 = as_int8(intel_sub_group_block_read8(&As[ks][0][0]));
        const int8 a1 = as_int8(intel_sub_group_block_read8(&As[ks][1][0]));
        const int8 a2 = as_int8(intel_sub_group_block_read8(&As[ks][2][0]));
        const int8 a3 = as_int8(intel_sub_group_block_read8(&As[ks][3][0]));

        const ulong boff = (ulong)kbi * 64ul;
        const int8 b0 = as_int8(intel_sub_group_block_read8(Bp0 + boff));
        const int8 b1 = as_int8(intel_sub_group_block_read8(Bp1 + boff));
        const float sc0 = u16_to_f32(B_sc[soa_sg8_idx(nb0, kbi, K32, lane)]);
        const float sc1 = u16_to_f32(B_sc[soa_sg8_idx(nb1, kbi, K32, lane)]);

        c00 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, b0, (int8)(0))), sc0, c00);
        c01 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, b1, (int8)(0))), sc1, c01);
        c10 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, b0, (int8)(0))), sc0, c10);
        c11 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, b1, (int8)(0))), sc1, c11);
        c20 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a2, b0, (int8)(0))), sc0, c20);
        c21 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a2, b1, (int8)(0))), sc1, c21);
        c30 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a3, b0, (int8)(0))), sc0, c30);
        c31 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a3, b1, (int8)(0))), sc1, c31);
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  const float8 as0 = load_a_scale8(A_scale, m0,  0u, M);
  const float8 as1 = load_a_scale8(A_scale, m0,  8u, M);
  const float8 as2 = load_a_scale8(A_scale, m0, 16u, M);
  const float8 as3 = load_a_scale8(A_scale, m0, 24u, M);
  const uint cn = n0 + lane;
  STORE_TILE_8X8_SCALED(C, m0,  0u, cn + 0u, M, N, c00, as0, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0,  0u, cn + 8u, M, N, c01, as0, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0,  8u, cn + 0u, M, N, c10, as1, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0,  8u, cn + 8u, M, N, c11, as1, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 16u, cn + 0u, M, N, c20, as2, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 16u, cn + 8u, M, N, c21, as2, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 24u, cn + 0u, M, N, c30, as3, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 24u, cn + 8u, M, N, c31, as3, alpha, beta);
}

// 4-SG (32 threads/WG) BM=32, BN=128 with ping-pong SLM (1 barrier per K=64!) & coalesced scale block_read_us2
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_w8_g32_xmx_bn128(__global const uchar* __restrict__ W,
                                    __global const uint* __restrict__ A_i8,
                                    __global const float* __restrict__ A_scale,
                                    __global float* __restrict__ C,
                                    uint M,
                                    uint N,
                                    uint K_pad,
                                    float alpha,
                                    float beta) {
  __local uint As[2][2][4][64];

  const uint by = get_group_id(0);
  const uint bx = get_group_id(1);
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();

  const uint m0 = by * 32u;
  const uint n0 = bx * 128u + sg * 32u;
  const uint K4 = K_pad >> 2;
  const uint K32 = K_pad >> 5;
  const uint K32_even = K32 & ~1u;
  const uint nb_cnt = (N + 7u) >> 3;

  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 256ul;
  __global const uint* B_vnni4 = (__global const uint*)W;
  __global const ushort* B_sc = (__global const ushort*)(W + p1_bytes);

  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u);
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u);
  const uint nb2 = min((n0 >> 3) + 2u, nb_cnt - 1u);
  const uint nb3 = min((n0 >> 3) + 3u, nb_cnt - 1u);
  __global const uint* Bp0 = B_vnni4 + (ulong)nb0 * (ulong)K32 * 64ul;
  __global const uint* Bp1 = B_vnni4 + (ulong)nb1 * (ulong)K32 * 64ul;
  __global const uint* Bp2 = B_vnni4 + (ulong)nb2 * (ulong)K32 * 64ul;
  __global const uint* Bp3 = B_vnni4 + (ulong)nb3 * (ulong)K32 * 64ul;

  float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f), c02 = (float8)(0.0f), c03 = (float8)(0.0f);
  float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f), c12 = (float8)(0.0f), c13 = (float8)(0.0f);
  float8 c20 = (float8)(0.0f), c21 = (float8)(0.0f), c22 = (float8)(0.0f), c23 = (float8)(0.0f);
  float8 c30 = (float8)(0.0f), c31 = (float8)(0.0f), c32 = (float8)(0.0f), c33 = (float8)(0.0f);

  const uint r_base = m0 + sg * 8u;
  for (uint kb = 0u; kb < K32_even; kb += 2u) {
    const uint cbuf = (kb >> 1) & 1u;
    const uint k4_base = kb * 8u;

    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
      const uint mr = r_base + r;
      if (mr < M) {
        __global const uint* ar = A_i8 + (ulong)mr * (ulong)K4 + k4_base;
        As[cbuf][0][sg][r * 8u + lane] = ar[lane];
        As[cbuf][1][sg][r * 8u + lane] = ar[8u + lane];
      } else {
        As[cbuf][0][sg][r * 8u + lane] = 0u;
        As[cbuf][1][sg][r * 8u + lane] = 0u;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const ushort2 s0 = intel_sub_group_block_read_us2(B_sc + ((ulong)nb0 * (ulong)K32 + (ulong)kb) * 8ul);
    const ushort2 s1 = intel_sub_group_block_read_us2(B_sc + ((ulong)nb1 * (ulong)K32 + (ulong)kb) * 8ul);
    const ushort2 s2 = intel_sub_group_block_read_us2(B_sc + ((ulong)nb2 * (ulong)K32 + (ulong)kb) * 8ul);
    const ushort2 s3 = intel_sub_group_block_read_us2(B_sc + ((ulong)nb3 * (ulong)K32 + (ulong)kb) * 8ul);

    #pragma unroll
    for (uint ks = 0u; ks < 2u; ++ks) {
      const uint kbi = kb + ks;
      const int8 a0 = as_int8(intel_sub_group_block_read8(&As[cbuf][ks][0][0]));
      const int8 a1 = as_int8(intel_sub_group_block_read8(&As[cbuf][ks][1][0]));
      const int8 a2 = as_int8(intel_sub_group_block_read8(&As[cbuf][ks][2][0]));
      const int8 a3 = as_int8(intel_sub_group_block_read8(&As[cbuf][ks][3][0]));

      const ulong boff = (ulong)kbi * 64ul;
      const int8 b0 = as_int8(intel_sub_group_block_read8(Bp0 + boff));
      const int8 b1 = as_int8(intel_sub_group_block_read8(Bp1 + boff));
      const int8 b2 = as_int8(intel_sub_group_block_read8(Bp2 + boff));
      const int8 b3 = as_int8(intel_sub_group_block_read8(Bp3 + boff));

      const float sc0 = u16_to_f32((ks == 0u) ? s0.x : s0.y);
      const float sc1 = u16_to_f32((ks == 0u) ? s1.x : s1.y);
      const float sc2 = u16_to_f32((ks == 0u) ? s2.x : s2.y);
      const float sc3 = u16_to_f32((ks == 0u) ? s3.x : s3.y);

      c00 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, b0, (int8)(0))), sc0, c00);
      c01 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, b1, (int8)(0))), sc1, c01);
      c02 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, b2, (int8)(0))), sc2, c02);
      c03 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, b3, (int8)(0))), sc3, c03);

      c10 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, b0, (int8)(0))), sc0, c10);
      c11 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, b1, (int8)(0))), sc1, c11);
      c12 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, b2, (int8)(0))), sc2, c12);
      c13 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, b3, (int8)(0))), sc3, c13);

      c20 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a2, b0, (int8)(0))), sc0, c20);
      c21 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a2, b1, (int8)(0))), sc1, c21);
      c22 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a2, b2, (int8)(0))), sc2, c22);
      c23 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a2, b3, (int8)(0))), sc3, c23);

      c30 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a3, b0, (int8)(0))), sc0, c30);
      c31 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a3, b1, (int8)(0))), sc1, c31);
      c32 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a3, b2, (int8)(0))), sc2, c32);
      c33 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a3, b3, (int8)(0))), sc3, c33);
    }
  }
  if (K32 > K32_even) {
    const uint kb = K32_even;
    const uint cbuf = (kb >> 1) & 1u;
    const uint k4_base = kb * 8u;
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
      const uint mr = r_base + r;
      As[cbuf][0][sg][r * 8u + lane] = (mr < M) ? A_i8[(ulong)mr * (ulong)K4 + k4_base + lane] : 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const int8 a0 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][0][0]));
    const int8 a1 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][1][0]));
    const int8 a2 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][2][0]));
    const int8 a3 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][3][0]));
    const ulong boff = (ulong)kb * 64ul;
    const int8 b0 = as_int8(intel_sub_group_block_read8(Bp0 + boff));
    const int8 b1 = as_int8(intel_sub_group_block_read8(Bp1 + boff));
    const int8 b2 = as_int8(intel_sub_group_block_read8(Bp2 + boff));
    const int8 b3 = as_int8(intel_sub_group_block_read8(Bp3 + boff));
    const float sc0 = u16_to_f32(B_sc[soa_sg8_idx(nb0, kb, K32, lane)]);
    const float sc1 = u16_to_f32(B_sc[soa_sg8_idx(nb1, kb, K32, lane)]);
    const float sc2 = u16_to_f32(B_sc[soa_sg8_idx(nb2, kb, K32, lane)]);
    const float sc3 = u16_to_f32(B_sc[soa_sg8_idx(nb3, kb, K32, lane)]);
    c00 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, b0, (int8)(0))), sc0, c00);
    c01 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, b1, (int8)(0))), sc1, c01);
    c02 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, b2, (int8)(0))), sc2, c02);
    c03 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, b3, (int8)(0))), sc3, c03);
    c10 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, b0, (int8)(0))), sc0, c10);
    c11 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, b1, (int8)(0))), sc1, c11);
    c12 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, b2, (int8)(0))), sc2, c12);
    c13 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, b3, (int8)(0))), sc3, c13);
    c20 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a2, b0, (int8)(0))), sc0, c20);
    c21 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a2, b1, (int8)(0))), sc1, c21);
    c22 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a2, b2, (int8)(0))), sc2, c22);
    c23 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a2, b3, (int8)(0))), sc3, c23);
    c30 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a3, b0, (int8)(0))), sc0, c30);
    c31 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a3, b1, (int8)(0))), sc1, c31);
    c32 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a3, b2, (int8)(0))), sc2, c32);
    c33 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a3, b3, (int8)(0))), sc3, c33);
  }

  const float8 as0 = load_a_scale8(A_scale, m0,  0u, M);
  const float8 as1 = load_a_scale8(A_scale, m0,  8u, M);
  const float8 as2 = load_a_scale8(A_scale, m0, 16u, M);
  const float8 as3 = load_a_scale8(A_scale, m0, 24u, M);
  const uint cn = n0 + lane;
  STORE_TILE_8X8_SCALED(C, m0,  0u, cn +  0u, M, N, c00, as0, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0,  0u, cn +  8u, M, N, c01, as0, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0,  0u, cn + 16u, M, N, c02, as0, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0,  0u, cn + 24u, M, N, c03, as0, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0,  8u, cn +  0u, M, N, c10, as1, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0,  8u, cn +  8u, M, N, c11, as1, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0,  8u, cn + 16u, M, N, c12, as1, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0,  8u, cn + 24u, M, N, c13, as1, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 16u, cn +  0u, M, N, c20, as2, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 16u, cn +  8u, M, N, c21, as2, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 16u, cn + 16u, M, N, c22, as2, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 16u, cn + 24u, M, N, c23, as2, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 24u, cn +  0u, M, N, c30, as3, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 24u, cn +  8u, M, N, c31, as3, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 24u, cn + 16u, M, N, c32, as3, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 24u, cn + 24u, M, N, c33, as3, alpha, beta);
}

// ============================================================================
// 5. Native INT8 x S4 XMX (dpas.8x8 s8 x s4) for Symmetric W4_XE!
//    Single XOR (w4 ^ 0x88888888u) + 256B block_read8 + ping-pong SLM!
// ============================================================================

inline int4 load_w4_s4_k32(__global const uint* p1, uint nb, uint kb, uint K32) {
  return as_int4(intel_sub_group_block_read4(p1 + ((ulong)nb * (ulong)K32 + (ulong)kb) * 32ul) ^
                 (uint4)(0x88888888u));
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_w4_sym_i8_xmx_bn64(__global const uchar* __restrict__ W,
                                      __global const uint* __restrict__ A_i8,
                                      __global const float* __restrict__ A_scale,
                                      __global float* __restrict__ C,
                                      uint M, uint N, uint K_pad, uint gs_shift,
                                      float alpha, float beta) {
  __local uint As[2][2][4][64];
  const uint by = get_group_id(0);
  const uint bx = get_group_id(1);
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();

  const uint m0 = by * 32u;
  const uint n0 = bx * 64u + sg * 16u;
  const uint K4 = K_pad >> 2;
  const uint K32 = K_pad >> 5;
  const uint K32_even = K32 & ~1u;
  const uint num_kg = K32 >> gs_shift;
  const uint nb_cnt = (N + 7u) >> 3;

  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;
  __global const uint* p1 = (__global const uint*)W;
  __global const ushort* p2 = (__global const ushort*)(W + p1_bytes);

  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u);
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u);

  float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f);
  float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f);
  float8 c20 = (float8)(0.0f), c21 = (float8)(0.0f);
  float8 c30 = (float8)(0.0f), c31 = (float8)(0.0f);

  const uint r_base = m0 + sg * 8u;
  for (uint kb = 0u; kb < K32_even; kb += 2u) {
    const uint cbuf = (kb >> 1) & 1u;
    const uint k4_base = kb * 8u;
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
      const uint mr = r_base + r;
      if (mr < M) {
        __global const uint* ar = A_i8 + (ulong)mr * (ulong)K4 + k4_base;
        As[cbuf][0][sg][r * 8u + lane] = ar[lane];
        As[cbuf][1][sg][r * 8u + lane] = ar[8u + lane];
      } else {
        As[cbuf][0][sg][r * 8u + lane] = 0u;
        As[cbuf][1][sg][r * 8u + lane] = 0u;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint8 w0 = intel_sub_group_block_read8(p1 + ((ulong)nb0 * (ulong)K32 + (ulong)kb) * 32ul);
    const uint8 w1 = intel_sub_group_block_read8(p1 + ((ulong)nb1 * (ulong)K32 + (ulong)kb) * 32ul);

    {
      const uint kg = kb >> gs_shift;
      const int8 a0 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][0][0]));
      const int8 a1 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][1][0]));
      const int8 a2 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][2][0]));
      const int8 a3 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][3][0]));
      const int4 b0 = as_int4(w0.lo ^ (uint4)(0x88888888u));
      const int4 b1 = as_int4(w1.lo ^ (uint4)(0x88888888u));
      const float sc0 = u16_to_f32(p2[soa_sg8_idx(nb0, kg, num_kg, lane)]);
      const float sc1 = u16_to_f32(p2[soa_sg8_idx(nb1, kg, num_kg, lane)]);
      c00 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a0, b0, (int8)(0))), sc0, c00);
      c01 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a0, b1, (int8)(0))), sc1, c01);
      c10 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a1, b0, (int8)(0))), sc0, c10);
      c11 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a1, b1, (int8)(0))), sc1, c11);
      c20 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a2, b0, (int8)(0))), sc0, c20);
      c21 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a2, b1, (int8)(0))), sc1, c21);
      c30 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a3, b0, (int8)(0))), sc0, c30);
      c31 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a3, b1, (int8)(0))), sc1, c31);
    }
    {
      const uint kg = (kb + 1u) >> gs_shift;
      const int8 a0 = as_int8(intel_sub_group_block_read8(&As[cbuf][1][0][0]));
      const int8 a1 = as_int8(intel_sub_group_block_read8(&As[cbuf][1][1][0]));
      const int8 a2 = as_int8(intel_sub_group_block_read8(&As[cbuf][1][2][0]));
      const int8 a3 = as_int8(intel_sub_group_block_read8(&As[cbuf][1][3][0]));
      const int4 b0 = as_int4(w0.hi ^ (uint4)(0x88888888u));
      const int4 b1 = as_int4(w1.hi ^ (uint4)(0x88888888u));
      const float sc0 = u16_to_f32(p2[soa_sg8_idx(nb0, kg, num_kg, lane)]);
      const float sc1 = u16_to_f32(p2[soa_sg8_idx(nb1, kg, num_kg, lane)]);
      c00 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a0, b0, (int8)(0))), sc0, c00);
      c01 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a0, b1, (int8)(0))), sc1, c01);
      c10 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a1, b0, (int8)(0))), sc0, c10);
      c11 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a1, b1, (int8)(0))), sc1, c11);
      c20 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a2, b0, (int8)(0))), sc0, c20);
      c21 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a2, b1, (int8)(0))), sc1, c21);
      c30 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a3, b0, (int8)(0))), sc0, c30);
      c31 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a3, b1, (int8)(0))), sc1, c31);
    }
  }
  if (K32 > K32_even) {
    const uint kb = K32_even;
    const uint cbuf = (kb >> 1) & 1u;
    const uint k4_base = kb * 8u;
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
      const uint mr = r_base + r;
      As[cbuf][0][sg][r * 8u + lane] = (mr < M) ? A_i8[(ulong)mr * (ulong)K4 + k4_base + lane] : 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint kg = kb >> gs_shift;
    const int8 a0 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][0][0]));
    const int8 a1 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][1][0]));
    const int8 a2 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][2][0]));
    const int8 a3 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][3][0]));
    const int4 b0 = load_w4_s4_k32(p1, nb0, kb, K32);
    const int4 b1 = load_w4_s4_k32(p1, nb1, kb, K32);
    const float sc0 = u16_to_f32(p2[soa_sg8_idx(nb0, kg, num_kg, lane)]);
    const float sc1 = u16_to_f32(p2[soa_sg8_idx(nb1, kg, num_kg, lane)]);
    c00 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a0, b0, (int8)(0))), sc0, c00);
    c01 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a0, b1, (int8)(0))), sc1, c01);
    c10 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a1, b0, (int8)(0))), sc0, c10);
    c11 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a1, b1, (int8)(0))), sc1, c11);
    c20 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a2, b0, (int8)(0))), sc0, c20);
    c21 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a2, b1, (int8)(0))), sc1, c21);
    c30 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a3, b0, (int8)(0))), sc0, c30);
    c31 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a3, b1, (int8)(0))), sc1, c31);
  }

  const float8 as0 = load_a_scale8(A_scale, m0,  0u, M);
  const float8 as1 = load_a_scale8(A_scale, m0,  8u, M);
  const float8 as2 = load_a_scale8(A_scale, m0, 16u, M);
  const float8 as3 = load_a_scale8(A_scale, m0, 24u, M);
  const uint cn = n0 + lane;
  STORE_TILE_8X8_SCALED(C, m0,  0u, cn + 0u, M, N, c00, as0, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0,  0u, cn + 8u, M, N, c01, as0, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0,  8u, cn + 0u, M, N, c10, as1, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0,  8u, cn + 8u, M, N, c11, as1, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 16u, cn + 0u, M, N, c20, as2, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 16u, cn + 8u, M, N, c21, as2, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 24u, cn + 0u, M, N, c30, as3, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 24u, cn + 8u, M, N, c31, as3, alpha, beta);
}

// 4-SG (32 threads/WG) BM=32, BN=128 native dpas.s8.s4 for symmetric W4_XE (g32)
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_w4_sym_i8_xmx_bn128(__global const uchar* __restrict__ W,
                                       __global const uint* __restrict__ A_i8,
                                       __global const float* __restrict__ A_scale,
                                       __global float* __restrict__ C,
                                       uint M, uint N, uint K_pad, uint gs_shift,
                                       float alpha, float beta) {
  __local uint As[2][2][4][64];
  const uint by = get_group_id(0);
  const uint bx = get_group_id(1);
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();

  const uint m0 = by * 32u;
  const uint n0 = bx * 128u + sg * 32u;
  const uint K4 = K_pad >> 2;
  const uint K32 = K_pad >> 5;
  const uint K32_even = K32 & ~1u;
  const uint num_kg = K32 >> gs_shift;
  const uint nb_cnt = (N + 7u) >> 3;

  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;
  __global const uint* p1 = (__global const uint*)W;
  __global const ushort* p2 = (__global const ushort*)(W + p1_bytes);

  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u);
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u);
  const uint nb2 = min((n0 >> 3) + 2u, nb_cnt - 1u);
  const uint nb3 = min((n0 >> 3) + 3u, nb_cnt - 1u);

  float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f), c02 = (float8)(0.0f), c03 = (float8)(0.0f);
  float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f), c12 = (float8)(0.0f), c13 = (float8)(0.0f);
  float8 c20 = (float8)(0.0f), c21 = (float8)(0.0f), c22 = (float8)(0.0f), c23 = (float8)(0.0f);
  float8 c30 = (float8)(0.0f), c31 = (float8)(0.0f), c32 = (float8)(0.0f), c33 = (float8)(0.0f);

  const uint r_base = m0 + sg * 8u;
  for (uint kb = 0u; kb < K32_even; kb += 2u) {
    const uint cbuf = (kb >> 1) & 1u;
    const uint k4_base = kb * 8u;
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
      const uint mr = r_base + r;
      if (mr < M) {
        __global const uint* ar = A_i8 + (ulong)mr * (ulong)K4 + k4_base;
        As[cbuf][0][sg][r * 8u + lane] = ar[lane];
        As[cbuf][1][sg][r * 8u + lane] = ar[8u + lane];
      } else {
        As[cbuf][0][sg][r * 8u + lane] = 0u;
        As[cbuf][1][sg][r * 8u + lane] = 0u;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint8 w0 = intel_sub_group_block_read8(p1 + ((ulong)nb0 * (ulong)K32 + (ulong)kb) * 32ul);
    const uint8 w1 = intel_sub_group_block_read8(p1 + ((ulong)nb1 * (ulong)K32 + (ulong)kb) * 32ul);
    const uint8 w2 = intel_sub_group_block_read8(p1 + ((ulong)nb2 * (ulong)K32 + (ulong)kb) * 32ul);
    const uint8 w3 = intel_sub_group_block_read8(p1 + ((ulong)nb3 * (ulong)K32 + (ulong)kb) * 32ul);
    ushort2 sv0, sv1, sv2, sv3;
    if (gs_shift == 0u) {
      sv0 = intel_sub_group_block_read_us2(p2 + ((ulong)nb0 * (ulong)K32 + (ulong)kb) * 8ul);
      sv1 = intel_sub_group_block_read_us2(p2 + ((ulong)nb1 * (ulong)K32 + (ulong)kb) * 8ul);
      sv2 = intel_sub_group_block_read_us2(p2 + ((ulong)nb2 * (ulong)K32 + (ulong)kb) * 8ul);
      sv3 = intel_sub_group_block_read_us2(p2 + ((ulong)nb3 * (ulong)K32 + (ulong)kb) * 8ul);
    } else {
      const uint kg = kb >> gs_shift;
      const ushort s0 = p2[soa_sg8_idx(nb0, kg, num_kg, lane)];
      const ushort s1 = p2[soa_sg8_idx(nb1, kg, num_kg, lane)];
      const ushort s2 = p2[soa_sg8_idx(nb2, kg, num_kg, lane)];
      const ushort s3 = p2[soa_sg8_idx(nb3, kg, num_kg, lane)];
      sv0 = (ushort2)(s0, s0); sv1 = (ushort2)(s1, s1);
      sv2 = (ushort2)(s2, s2); sv3 = (ushort2)(s3, s3);
    }

    {
      const int8 a0 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][0][0]));
      const int8 a1 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][1][0]));
      const int8 a2 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][2][0]));
      const int8 a3 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][3][0]));
      const int4 b0 = as_int4(w0.lo ^ (uint4)(0x88888888u));
      const int4 b1 = as_int4(w1.lo ^ (uint4)(0x88888888u));
      const int4 b2 = as_int4(w2.lo ^ (uint4)(0x88888888u));
      const int4 b3 = as_int4(w3.lo ^ (uint4)(0x88888888u));
      const float sc0 = u16_to_f32(sv0.x);
      const float sc1 = u16_to_f32(sv1.x);
      const float sc2 = u16_to_f32(sv2.x);
      const float sc3 = u16_to_f32(sv3.x);
      c00 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a0, b0, (int8)(0))), sc0, c00);
      c01 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a0, b1, (int8)(0))), sc1, c01);
      c02 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a0, b2, (int8)(0))), sc2, c02);
      c03 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a0, b3, (int8)(0))), sc3, c03);
      c10 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a1, b0, (int8)(0))), sc0, c10);
      c11 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a1, b1, (int8)(0))), sc1, c11);
      c12 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a1, b2, (int8)(0))), sc2, c12);
      c13 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a1, b3, (int8)(0))), sc3, c13);
      c20 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a2, b0, (int8)(0))), sc0, c20);
      c21 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a2, b1, (int8)(0))), sc1, c21);
      c22 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a2, b2, (int8)(0))), sc2, c22);
      c23 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a2, b3, (int8)(0))), sc3, c23);
      c30 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a3, b0, (int8)(0))), sc0, c30);
      c31 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a3, b1, (int8)(0))), sc1, c31);
      c32 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a3, b2, (int8)(0))), sc2, c32);
      c33 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a3, b3, (int8)(0))), sc3, c33);
    }
    {
      const int8 a0 = as_int8(intel_sub_group_block_read8(&As[cbuf][1][0][0]));
      const int8 a1 = as_int8(intel_sub_group_block_read8(&As[cbuf][1][1][0]));
      const int8 a2 = as_int8(intel_sub_group_block_read8(&As[cbuf][1][2][0]));
      const int8 a3 = as_int8(intel_sub_group_block_read8(&As[cbuf][1][3][0]));
      const int4 b0 = as_int4(w0.hi ^ (uint4)(0x88888888u));
      const int4 b1 = as_int4(w1.hi ^ (uint4)(0x88888888u));
      const int4 b2 = as_int4(w2.hi ^ (uint4)(0x88888888u));
      const int4 b3 = as_int4(w3.hi ^ (uint4)(0x88888888u));
      const float sc0 = u16_to_f32(sv0.y);
      const float sc1 = u16_to_f32(sv1.y);
      const float sc2 = u16_to_f32(sv2.y);
      const float sc3 = u16_to_f32(sv3.y);
      c00 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a0, b0, (int8)(0))), sc0, c00);
      c01 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a0, b1, (int8)(0))), sc1, c01);
      c02 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a0, b2, (int8)(0))), sc2, c02);
      c03 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a0, b3, (int8)(0))), sc3, c03);
      c10 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a1, b0, (int8)(0))), sc0, c10);
      c11 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a1, b1, (int8)(0))), sc1, c11);
      c12 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a1, b2, (int8)(0))), sc2, c12);
      c13 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a1, b3, (int8)(0))), sc3, c13);
      c20 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a2, b0, (int8)(0))), sc0, c20);
      c21 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a2, b1, (int8)(0))), sc1, c21);
      c22 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a2, b2, (int8)(0))), sc2, c22);
      c23 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a2, b3, (int8)(0))), sc3, c23);
      c30 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a3, b0, (int8)(0))), sc0, c30);
      c31 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a3, b1, (int8)(0))), sc1, c31);
      c32 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a3, b2, (int8)(0))), sc2, c32);
      c33 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a3, b3, (int8)(0))), sc3, c33);
    }
  }
  if (K32 > K32_even) {
    const uint kb = K32_even;
    const uint cbuf = (kb >> 1) & 1u;
    const uint k4_base = kb * 8u;
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
      const uint mr = r_base + r;
      As[cbuf][0][sg][r * 8u + lane] = (mr < M) ? A_i8[(ulong)mr * (ulong)K4 + k4_base + lane] : 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint kg = kb >> gs_shift;
    const int8 a0 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][0][0]));
    const int8 a1 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][1][0]));
    const int8 a2 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][2][0]));
    const int8 a3 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][3][0]));
    const int4 b0 = load_w4_s4_k32(p1, nb0, kb, K32);
    const int4 b1 = load_w4_s4_k32(p1, nb1, kb, K32);
    const int4 b2 = load_w4_s4_k32(p1, nb2, kb, K32);
    const int4 b3 = load_w4_s4_k32(p1, nb3, kb, K32);
    const float sc0 = u16_to_f32(p2[soa_sg8_idx(nb0, kg, num_kg, lane)]);
    const float sc1 = u16_to_f32(p2[soa_sg8_idx(nb1, kg, num_kg, lane)]);
    const float sc2 = u16_to_f32(p2[soa_sg8_idx(nb2, kg, num_kg, lane)]);
    const float sc3 = u16_to_f32(p2[soa_sg8_idx(nb3, kg, num_kg, lane)]);
    c00 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a0, b0, (int8)(0))), sc0, c00);
    c01 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a0, b1, (int8)(0))), sc1, c01);
    c02 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a0, b2, (int8)(0))), sc2, c02);
    c03 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a0, b3, (int8)(0))), sc3, c03);
    c10 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a1, b0, (int8)(0))), sc0, c10);
    c11 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a1, b1, (int8)(0))), sc1, c11);
    c12 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a1, b2, (int8)(0))), sc2, c12);
    c13 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a1, b3, (int8)(0))), sc3, c13);
    c20 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a2, b0, (int8)(0))), sc0, c20);
    c21 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a2, b1, (int8)(0))), sc1, c21);
    c22 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a2, b2, (int8)(0))), sc2, c22);
    c23 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a2, b3, (int8)(0))), sc3, c23);
    c30 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a3, b0, (int8)(0))), sc0, c30);
    c31 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a3, b1, (int8)(0))), sc1, c31);
    c32 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a3, b2, (int8)(0))), sc2, c32);
    c33 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a3, b3, (int8)(0))), sc3, c33);
  }

  const float8 as0 = load_a_scale8(A_scale, m0,  0u, M);
  const float8 as1 = load_a_scale8(A_scale, m0,  8u, M);
  const float8 as2 = load_a_scale8(A_scale, m0, 16u, M);
  const float8 as3 = load_a_scale8(A_scale, m0, 24u, M);
  const uint cn = n0 + lane;
  STORE_TILE_8X8_SCALED(C, m0,  0u, cn +  0u, M, N, c00, as0, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0,  0u, cn +  8u, M, N, c01, as0, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0,  0u, cn + 16u, M, N, c02, as0, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0,  0u, cn + 24u, M, N, c03, as0, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0,  8u, cn +  0u, M, N, c10, as1, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0,  8u, cn +  8u, M, N, c11, as1, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0,  8u, cn + 16u, M, N, c12, as1, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0,  8u, cn + 24u, M, N, c13, as1, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 16u, cn +  0u, M, N, c20, as2, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 16u, cn +  8u, M, N, c21, as2, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 16u, cn + 16u, M, N, c22, as2, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 16u, cn + 24u, M, N, c23, as2, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 24u, cn +  0u, M, N, c30, as3, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 24u, cn +  8u, M, N, c31, as3, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 24u, cn + 16u, M, N, c32, as3, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 24u, cn + 24u, M, N, c33, as3, alpha, beta);
}

// 8-SG (2x4) BM=32, BN=128 native dpas.s8.s4 for symmetric W4_XE (g128: 4x INT32 accum, ZERO spills!)
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_w4_sym_g128_i8_xmx_bn128(__global const uchar* __restrict__ W,
                                            __global const uint* __restrict__ A_i8,
                                            __global const float* __restrict__ A_scale,
                                            __global float* __restrict__ C,
                                            uint M, uint N, uint K_pad,
                                            float alpha, float beta) {
  __local uint As[2][2][4][64]; // ping-pong 2x K=64 (4 KiB)
  const uint by = get_group_id(0);
  const uint bx = get_group_id(1);
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint sg_m = sg >> 2;
  const uint sg_n = sg & 3u;

  const uint m0 = by * 32u + sg_m * 16u;
  const uint n0 = bx * 128u + sg_n * 32u;
  const uint K4 = K_pad >> 2;
  const uint K32 = K_pad >> 5;
  const uint num_kg = K_pad >> 7;
  const uint nb_cnt = (N + 7u) >> 3;

  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;
  __global const uint* p1 = (__global const uint*)W;
  __global const ushort* p2 = (__global const ushort*)(W + p1_bytes);

  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u);
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u);
  const uint nb2 = min((n0 >> 3) + 2u, nb_cnt - 1u);
  const uint nb3 = min((n0 >> 3) + 3u, nb_cnt - 1u);

  float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f), c02 = (float8)(0.0f), c03 = (float8)(0.0f);
  float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f), c12 = (float8)(0.0f), c13 = (float8)(0.0f);

  const uint r_load_base = by * 32u + sg * 4u;
  const uint m_blk = sg_m * 2u;
  for (uint kg = 0u; kg < num_kg; ++kg) {
    int8 i00 = (int8)(0), i01 = (int8)(0), i02 = (int8)(0), i03 = (int8)(0);
    int8 i10 = (int8)(0), i11 = (int8)(0), i12 = (int8)(0), i13 = (int8)(0);
    const uint kb_base = kg * 4u;

    #pragma unroll
    for (uint kp = 0u; kp < 2u; ++kp) {
      const uint kb = kb_base + kp * 2u;
      const uint cbuf = kp;
      const uint k4 = kb * 8u;
      #pragma unroll
      for (uint r = 0u; r < 4u; ++r) {
        const uint mr = r_load_base + r;
        const uint local_r = sg * 4u + r;
        if (mr < M) {
          __global const uint* ar = A_i8 + (ulong)mr * (ulong)K4 + k4;
          As[cbuf][0][local_r >> 3][(local_r & 7u) * 8u + lane] = ar[0u + lane];
          As[cbuf][1][local_r >> 3][(local_r & 7u) * 8u + lane] = ar[8u + lane];
        } else {
          As[cbuf][0][local_r >> 3][(local_r & 7u) * 8u + lane] = 0u;
          As[cbuf][1][local_r >> 3][(local_r & 7u) * 8u + lane] = 0u;
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);

      const uint8 w0 = intel_sub_group_block_read8(p1 + ((ulong)nb0 * (ulong)K32 + (ulong)kb) * 32ul);
      const uint8 w1 = intel_sub_group_block_read8(p1 + ((ulong)nb1 * (ulong)K32 + (ulong)kb) * 32ul);
      const uint8 w2 = intel_sub_group_block_read8(p1 + ((ulong)nb2 * (ulong)K32 + (ulong)kb) * 32ul);
      const uint8 w3 = intel_sub_group_block_read8(p1 + ((ulong)nb3 * (ulong)K32 + (ulong)kb) * 32ul);

      {
        const int8 a0 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][m_blk + 0u][0]));
        const int8 a1 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][m_blk + 1u][0]));
        const int4 b0 = as_int4(w0.lo ^ (uint4)(0x88888888u));
        const int4 b1 = as_int4(w1.lo ^ (uint4)(0x88888888u));
        const int4 b2 = as_int4(w2.lo ^ (uint4)(0x88888888u));
        const int4 b3 = as_int4(w3.lo ^ (uint4)(0x88888888u));
        i00 = intel_sub_group_i8_i4_matrix_mad_k32(a0, b0, i00);
        i01 = intel_sub_group_i8_i4_matrix_mad_k32(a0, b1, i01);
        i02 = intel_sub_group_i8_i4_matrix_mad_k32(a0, b2, i02);
        i03 = intel_sub_group_i8_i4_matrix_mad_k32(a0, b3, i03);
        i10 = intel_sub_group_i8_i4_matrix_mad_k32(a1, b0, i10);
        i11 = intel_sub_group_i8_i4_matrix_mad_k32(a1, b1, i11);
        i12 = intel_sub_group_i8_i4_matrix_mad_k32(a1, b2, i12);
        i13 = intel_sub_group_i8_i4_matrix_mad_k32(a1, b3, i13);
      }
      {
        const int8 a0 = as_int8(intel_sub_group_block_read8(&As[cbuf][1][m_blk + 0u][0]));
        const int8 a1 = as_int8(intel_sub_group_block_read8(&As[cbuf][1][m_blk + 1u][0]));
        const int4 b0 = as_int4(w0.hi ^ (uint4)(0x88888888u));
        const int4 b1 = as_int4(w1.hi ^ (uint4)(0x88888888u));
        const int4 b2 = as_int4(w2.hi ^ (uint4)(0x88888888u));
        const int4 b3 = as_int4(w3.hi ^ (uint4)(0x88888888u));
        i00 = intel_sub_group_i8_i4_matrix_mad_k32(a0, b0, i00);
        i01 = intel_sub_group_i8_i4_matrix_mad_k32(a0, b1, i01);
        i02 = intel_sub_group_i8_i4_matrix_mad_k32(a0, b2, i02);
        i03 = intel_sub_group_i8_i4_matrix_mad_k32(a0, b3, i03);
        i10 = intel_sub_group_i8_i4_matrix_mad_k32(a1, b0, i10);
        i11 = intel_sub_group_i8_i4_matrix_mad_k32(a1, b1, i11);
        i12 = intel_sub_group_i8_i4_matrix_mad_k32(a1, b2, i12);
        i13 = intel_sub_group_i8_i4_matrix_mad_k32(a1, b3, i13);
      }
    }

    const float s0 = u16_to_f32(p2[soa_sg8_idx(nb0, kg, num_kg, lane)]);
    const float s1 = u16_to_f32(p2[soa_sg8_idx(nb1, kg, num_kg, lane)]);
    const float s2 = u16_to_f32(p2[soa_sg8_idx(nb2, kg, num_kg, lane)]);
    const float s3 = u16_to_f32(p2[soa_sg8_idx(nb3, kg, num_kg, lane)]);
    c00 = fma(convert_float8(i00), s0, c00); c01 = fma(convert_float8(i01), s1, c01);
    c02 = fma(convert_float8(i02), s2, c02); c03 = fma(convert_float8(i03), s3, c03);
    c10 = fma(convert_float8(i10), s0, c10); c11 = fma(convert_float8(i11), s1, c11);
    c12 = fma(convert_float8(i12), s2, c12); c13 = fma(convert_float8(i13), s3, c13);
  }

  const float8 as0 = load_a_scale8(A_scale, m0, 0u, M);
  const float8 as1 = load_a_scale8(A_scale, m0, 8u, M);
  const uint cn = n0 + lane;
  STORE_TILE_8X8_SCALED(C, m0, 0u, cn +  0u, M, N, c00, as0, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 0u, cn +  8u, M, N, c01, as0, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 0u, cn + 16u, M, N, c02, as0, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 0u, cn + 24u, M, N, c03, as0, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 8u, cn +  0u, M, N, c10, as1, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 8u, cn +  8u, M, N, c11, as1, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 8u, cn + 16u, M, N, c12, as1, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 8u, cn + 24u, M, N, c13, as1, alpha, beta);
}

// ============================================================================
// 5B. Native INT8 XMX (dpas.8x8x32) for IQ4_XS_XE (kValuesIQ4NL signed int8 LUT!)
// ============================================================================

inline int unpack_4nib_iq4_to_i8x4(uint nib16) {
  return as_int((char4)(
      kValuesIQ4NL[(nib16 >>  0u) & 0xFu],
      kValuesIQ4NL[(nib16 >>  4u) & 0xFu],
      kValuesIQ4NL[(nib16 >>  8u) & 0xFu],
      kValuesIQ4NL[(nib16 >> 12u) & 0xFu]));
}

inline int8 unpack_iq4_xs_xe_to_i8_k32(__global const uint* p1, uint nb, uint kb, uint K32) {
  const uint4 w4 = intel_sub_group_block_read4(p1 + ((ulong)nb * (ulong)K32 + (ulong)kb) * 32ul);
  return (int8)(
      unpack_4nib_iq4_to_i8x4(w4.s0 & 0xFFFFu), unpack_4nib_iq4_to_i8x4(w4.s0 >> 16),
      unpack_4nib_iq4_to_i8x4(w4.s1 & 0xFFFFu), unpack_4nib_iq4_to_i8x4(w4.s1 >> 16),
      unpack_4nib_iq4_to_i8x4(w4.s2 & 0xFFFFu), unpack_4nib_iq4_to_i8x4(w4.s2 >> 16),
      unpack_4nib_iq4_to_i8x4(w4.s3 & 0xFFFFu), unpack_4nib_iq4_to_i8x4(w4.s3 >> 16));
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_iq4_xs_i8_xmx_bn64(__global const uchar* __restrict__ W,
                                      __global const uint* __restrict__ A_i8,
                                      __global const float* __restrict__ A_scale,
                                      __global float* __restrict__ C,
                                      uint M, uint N, uint K_pad,
                                      float alpha, float beta) {
  __local uint As[2][4][64];
  const uint by = get_group_id(0);
  const uint bx = get_group_id(1);
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();

  const uint m0 = by * 32u;
  const uint n0 = bx * 64u + sg * 16u;
  const uint K4 = K_pad >> 2;
  const uint K32 = K_pad >> 5;
  const uint kb256 = K32 >> 3;
  const uint nb_cnt = (N + 7u) >> 3;

  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)K32 * 8ul;
  __global const uint* p1 = (__global const uint*)W;
  __global const char* p2 = (__global const char*)(W + p1_bytes);
  __global const ushort* p3 = (__global const ushort*)(W + p1_bytes + p2_bytes);

  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u);
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u);

  float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f);
  float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f);
  float8 c20 = (float8)(0.0f), c21 = (float8)(0.0f);
  float8 c30 = (float8)(0.0f), c31 = (float8)(0.0f);

  const uint r_base = m0 + sg * 8u;
  for (uint kb = 0u; kb < K32; kb += 2u) {
    const uint k4_base = kb * 8u;
    const uint steps = min(2u, K32 - kb);
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
      const uint mr = r_base + r;
      if (mr < M) {
        __global const uint* ar = A_i8 + (ulong)mr * (ulong)K4 + k4_base;
        As[0][sg][r * 8u + lane] = ar[lane];
        As[1][sg][r * 8u + lane] = (steps > 1u) ? ar[8u + lane] : 0u;
      } else {
        As[0][sg][r * 8u + lane] = 0u;
        As[1][sg][r * 8u + lane] = 0u;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    #pragma unroll
    for (uint ks = 0u; ks < 2u; ++ks) {
      if (ks < steps) {
        const uint kbi = kb + ks;
        const int8 a0 = as_int8(intel_sub_group_block_read8(&As[ks][0][0]));
        const int8 a1 = as_int8(intel_sub_group_block_read8(&As[ks][1][0]));
        const int8 a2 = as_int8(intel_sub_group_block_read8(&As[ks][2][0]));
        const int8 a3 = as_int8(intel_sub_group_block_read8(&As[ks][3][0]));
        const int8 b0 = unpack_iq4_xs_xe_to_i8_k32(p1, nb0, kbi, K32);
        const int8 b1 = unpack_iq4_xs_xe_to_i8_k32(p1, nb1, kbi, K32);
        const float sc0 = u16_to_f32(p3[soa_sg8_idx(nb0, kbi >> 3, kb256, lane)]) *
                          (float)p2[soa_sg8_idx(nb0, kbi, K32, lane)];
        const float sc1 = u16_to_f32(p3[soa_sg8_idx(nb1, kbi >> 3, kb256, lane)]) *
                          (float)p2[soa_sg8_idx(nb1, kbi, K32, lane)];

        c00 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, b0, (int8)(0))), sc0, c00);
        c01 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, b1, (int8)(0))), sc1, c01);
        c10 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, b0, (int8)(0))), sc0, c10);
        c11 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, b1, (int8)(0))), sc1, c11);
        c20 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a2, b0, (int8)(0))), sc0, c20);
        c21 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a2, b1, (int8)(0))), sc1, c21);
        c30 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a3, b0, (int8)(0))), sc0, c30);
        c31 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a3, b1, (int8)(0))), sc1, c31);
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  const float8 as0 = load_a_scale8(A_scale, m0,  0u, M);
  const float8 as1 = load_a_scale8(A_scale, m0,  8u, M);
  const float8 as2 = load_a_scale8(A_scale, m0, 16u, M);
  const float8 as3 = load_a_scale8(A_scale, m0, 24u, M);
  const uint cn = n0 + lane;
  STORE_TILE_8X8_SCALED(C, m0,  0u, cn + 0u, M, N, c00, as0, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0,  0u, cn + 8u, M, N, c01, as0, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0,  8u, cn + 0u, M, N, c10, as1, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0,  8u, cn + 8u, M, N, c11, as1, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 16u, cn + 0u, M, N, c20, as2, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 16u, cn + 8u, M, N, c21, as2, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 24u, cn + 0u, M, N, c30, as3, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 24u, cn + 8u, M, N, c31, as3, alpha, beta);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_iq4_xs_i8_xmx_bn128(__global const uchar* __restrict__ W,
                                       __global const uint* __restrict__ A_i8,
                                       __global const float* __restrict__ A_scale,
                                       __global float* __restrict__ C,
                                       uint M, uint N, uint K_pad,
                                       float alpha, float beta) {
  __local uint As[2][4][64];
  const uint by = get_group_id(0);
  const uint bx = get_group_id(1);
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();

  const uint m0 = by * 32u;
  const uint n0 = bx * 128u + sg * 16u;
  const uint K4 = K_pad >> 2;
  const uint K32 = K_pad >> 5;
  const uint kb256 = K32 >> 3;
  const uint nb_cnt = (N + 7u) >> 3;

  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)K32 * 8ul;
  __global const uint* p1 = (__global const uint*)W;
  __global const char* p2 = (__global const char*)(W + p1_bytes);
  __global const ushort* p3 = (__global const ushort*)(W + p1_bytes + p2_bytes);

  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u);
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u);

  float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f);
  float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f);
  float8 c20 = (float8)(0.0f), c21 = (float8)(0.0f);
  float8 c30 = (float8)(0.0f), c31 = (float8)(0.0f);

  const uint load_rg = sg >> 1;
  const uint load_half = (sg & 1u) * 4u;
  const uint r_base = m0 + sg * 4u;
  for (uint kb = 0u; kb < K32; kb += 2u) {
    const uint k4_base = kb * 8u;
    const uint steps = min(2u, K32 - kb);
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      const uint mr = r_base + r;
      const uint dst_off = (load_half + r) * 8u + lane;
      if (mr < M) {
        __global const uint* ar = A_i8 + (ulong)mr * (ulong)K4 + k4_base;
        As[0][load_rg][dst_off] = ar[lane];
        As[1][load_rg][dst_off] = (steps > 1u) ? ar[8u + lane] : 0u;
      } else {
        As[0][load_rg][dst_off] = 0u;
        As[1][load_rg][dst_off] = 0u;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    #pragma unroll
    for (uint ks = 0u; ks < 2u; ++ks) {
      if (ks < steps) {
        const uint kbi = kb + ks;
        const int8 a0 = as_int8(intel_sub_group_block_read8(&As[ks][0][0]));
        const int8 a1 = as_int8(intel_sub_group_block_read8(&As[ks][1][0]));
        const int8 a2 = as_int8(intel_sub_group_block_read8(&As[ks][2][0]));
        const int8 a3 = as_int8(intel_sub_group_block_read8(&As[ks][3][0]));
        const int8 b0 = unpack_iq4_xs_xe_to_i8_k32(p1, nb0, kbi, K32);
        const int8 b1 = unpack_iq4_xs_xe_to_i8_k32(p1, nb1, kbi, K32);
        const float sc0 = u16_to_f32(p3[soa_sg8_idx(nb0, kbi >> 3, kb256, lane)]) *
                          (float)p2[soa_sg8_idx(nb0, kbi, K32, lane)];
        const float sc1 = u16_to_f32(p3[soa_sg8_idx(nb1, kbi >> 3, kb256, lane)]) *
                          (float)p2[soa_sg8_idx(nb1, kbi, K32, lane)];

        c00 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, b0, (int8)(0))), sc0, c00);
        c01 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, b1, (int8)(0))), sc1, c01);
        c10 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, b0, (int8)(0))), sc0, c10);
        c11 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, b1, (int8)(0))), sc1, c11);
        c20 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a2, b0, (int8)(0))), sc0, c20);
        c21 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a2, b1, (int8)(0))), sc1, c21);
        c30 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a3, b0, (int8)(0))), sc0, c30);
        c31 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a3, b1, (int8)(0))), sc1, c31);
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  const float8 as0 = load_a_scale8(A_scale, m0,  0u, M);
  const float8 as1 = load_a_scale8(A_scale, m0,  8u, M);
  const float8 as2 = load_a_scale8(A_scale, m0, 16u, M);
  const float8 as3 = load_a_scale8(A_scale, m0, 24u, M);
  const uint cn = n0 + lane;
  STORE_TILE_8X8_SCALED(C, m0,  0u, cn + 0u, M, N, c00, as0, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0,  0u, cn + 8u, M, N, c01, as0, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0,  8u, cn + 0u, M, N, c10, as1, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0,  8u, cn + 8u, M, N, c11, as1, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 16u, cn + 0u, M, N, c20, as2, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 16u, cn + 8u, M, N, c21, as2, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 24u, cn + 0u, M, N, c30, as3, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 24u, cn + 8u, M, N, c31, as3, alpha, beta);
}

// ============================================================================
// 5C. Split-K Dense XMX Kernels for Tall-K / Narrow-N (HC down_inject & DN_ba)
// ============================================================================

#define STORE_SPLITK_8X8(P_ptr, m0_val, row_off, cn_val, M_val, N_val, v_f8) \
  do { \
    if ((cn_val) < (N_val)) { \
      const uint _r0 = (m0_val) + (row_off); \
      if (_r0 + 7u < (M_val)) { \
        __global float* _cp = (P_ptr) + (ulong)_r0 * (ulong)(N_val) + (cn_val); \
        const uint _ns = (N_val); \
        _cp[0u * _ns] = (v_f8).s0; _cp[1u * _ns] = (v_f8).s1; \
        _cp[2u * _ns] = (v_f8).s2; _cp[3u * _ns] = (v_f8).s3; \
        _cp[4u * _ns] = (v_f8).s4; _cp[5u * _ns] = (v_f8).s5; \
        _cp[6u * _ns] = (v_f8).s6; _cp[7u * _ns] = (v_f8).s7; \
      } else { \
        if (_r0 + 0u < (M_val)) (P_ptr)[(ulong)(_r0 + 0u) * (ulong)(N_val) + (cn_val)] = (v_f8).s0; \
        if (_r0 + 1u < (M_val)) (P_ptr)[(ulong)(_r0 + 1u) * (ulong)(N_val) + (cn_val)] = (v_f8).s1; \
        if (_r0 + 2u < (M_val)) (P_ptr)[(ulong)(_r0 + 2u) * (ulong)(N_val) + (cn_val)] = (v_f8).s2; \
        if (_r0 + 3u < (M_val)) (P_ptr)[(ulong)(_r0 + 3u) * (ulong)(N_val) + (cn_val)] = (v_f8).s3; \
        if (_r0 + 4u < (M_val)) (P_ptr)[(ulong)(_r0 + 4u) * (ulong)(N_val) + (cn_val)] = (v_f8).s4; \
        if (_r0 + 5u < (M_val)) (P_ptr)[(ulong)(_r0 + 5u) * (ulong)(N_val) + (cn_val)] = (v_f8).s5; \
        if (_r0 + 6u < (M_val)) (P_ptr)[(ulong)(_r0 + 6u) * (ulong)(N_val) + (cn_val)] = (v_f8).s6; \
        if (_r0 + 7u < (M_val)) (P_ptr)[(ulong)(_r0 + 7u) * (ulong)(N_val) + (cn_val)] = (v_f8).s7; \
      } \
    } \
  } while (0)

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_w8_g32_splitk_bn64(__global const uchar* __restrict__ W,
                                      __global const uint* __restrict__ A_i8,
                                      __global const float* __restrict__ A_scale,
                                      __global float* __restrict__ Partial,
                                      uint M, uint N, uint K_pad, uint split_k) {
  __local uint As[2][2][4][64];
  const uint by = get_group_id(0);
  const uint bx = get_group_id(1);
  const uint kz = get_group_id(2);
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();

  const uint m0 = by * 32u;
  const uint n0 = bx * 64u + sg * 16u;
  const uint K4 = K_pad >> 2;
  const uint K32 = K_pad >> 5;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint kb_begin = (kz * K32) / split_k;
  const uint kb_end = ((kz + 1u) * K32) / split_k;

  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 256ul;
  __global const uint* B_vnni4 = (__global const uint*)W;
  __global const ushort* B_sc = (__global const ushort*)(W + p1_bytes);

  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u);
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u);
  __global const uint* Bp0 = B_vnni4 + (ulong)nb0 * (ulong)K32 * 64ul;
  __global const uint* Bp1 = B_vnni4 + (ulong)nb1 * (ulong)K32 * 64ul;

  float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f);
  float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f);
  float8 c20 = (float8)(0.0f), c21 = (float8)(0.0f);
  float8 c30 = (float8)(0.0f), c31 = (float8)(0.0f);

  const uint r_base = m0 + sg * 8u;
  uint iter = 0u;
  for (uint kb = kb_begin; kb < kb_end; kb += 2u, ++iter) {
    const uint cbuf = iter & 1u;
    const uint k4_base = kb * 8u;
    const uint steps = min(2u, kb_end - kb);
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
      const uint mr = r_base + r;
      if (mr < M) {
        __global const uint* ar = A_i8 + (ulong)mr * (ulong)K4 + k4_base;
        As[cbuf][0][sg][r * 8u + lane] = ar[lane];
        As[cbuf][1][sg][r * 8u + lane] = (steps > 1u) ? ar[8u + lane] : 0u;
      } else {
        As[cbuf][0][sg][r * 8u + lane] = 0u;
        As[cbuf][1][sg][r * 8u + lane] = 0u;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    #pragma unroll
    for (uint ks = 0u; ks < 2u; ++ks) {
      if (ks < steps) {
        const uint kbi = kb + ks;
        const int8 a0 = as_int8(intel_sub_group_block_read8(&As[cbuf][ks][0][0]));
        const int8 a1 = as_int8(intel_sub_group_block_read8(&As[cbuf][ks][1][0]));
        const int8 a2 = as_int8(intel_sub_group_block_read8(&As[cbuf][ks][2][0]));
        const int8 a3 = as_int8(intel_sub_group_block_read8(&As[cbuf][ks][3][0]));
        const ulong boff = (ulong)kbi * 64ul;
        const int8 b0 = as_int8(intel_sub_group_block_read8(Bp0 + boff));
        const int8 b1 = as_int8(intel_sub_group_block_read8(Bp1 + boff));
        const float sc0 = u16_to_f32(B_sc[soa_sg8_idx(nb0, kbi, K32, lane)]);
        const float sc1 = u16_to_f32(B_sc[soa_sg8_idx(nb1, kbi, K32, lane)]);
        c00 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, b0, (int8)(0))), sc0, c00);
        c01 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, b1, (int8)(0))), sc1, c01);
        c10 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, b0, (int8)(0))), sc0, c10);
        c11 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, b1, (int8)(0))), sc1, c11);
        c20 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a2, b0, (int8)(0))), sc0, c20);
        c21 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a2, b1, (int8)(0))), sc1, c21);
        c30 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a3, b0, (int8)(0))), sc0, c30);
        c31 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a3, b1, (int8)(0))), sc1, c31);
      }
    }
  }

  __global float* Pz = Partial + (ulong)kz * (ulong)M * (ulong)N;
  const float8 as0 = load_a_scale8(A_scale, m0,  0u, M);
  const float8 as1 = load_a_scale8(A_scale, m0,  8u, M);
  const float8 as2 = load_a_scale8(A_scale, m0, 16u, M);
  const float8 as3 = load_a_scale8(A_scale, m0, 24u, M);
  const uint cn = n0 + lane;
  STORE_SPLITK_8X8(Pz, m0,  0u, cn + 0u, M, N, c00 * as0);
  STORE_SPLITK_8X8(Pz, m0,  0u, cn + 8u, M, N, c01 * as0);
  STORE_SPLITK_8X8(Pz, m0,  8u, cn + 0u, M, N, c10 * as1);
  STORE_SPLITK_8X8(Pz, m0,  8u, cn + 8u, M, N, c11 * as1);
  STORE_SPLITK_8X8(Pz, m0, 16u, cn + 0u, M, N, c20 * as2);
  STORE_SPLITK_8X8(Pz, m0, 16u, cn + 8u, M, N, c21 * as2);
  STORE_SPLITK_8X8(Pz, m0, 24u, cn + 0u, M, N, c30 * as3);
  STORE_SPLITK_8X8(Pz, m0, 24u, cn + 8u, M, N, c31 * as3);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_w8_g128_splitk_bn64(__global const uchar* __restrict__ W,
                                       __global const uint* __restrict__ A_i8,
                                       __global const float* __restrict__ A_scale,
                                       __global float* __restrict__ Partial,
                                       uint M, uint N, uint K_pad, uint split_k) {
  __local uint As[2][4][4][64];
  const uint by = get_group_id(0);
  const uint bx = get_group_id(1);
  const uint kz = get_group_id(2);
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();

  const uint m0 = by * 32u;
  const uint n0 = bx * 64u + sg * 16u;
  const uint K4 = K_pad >> 2;
  const uint K32 = K_pad >> 5;
  const uint num_kg = K_pad >> 7;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint kg_begin = (kz * num_kg) / split_k;
  const uint kg_end = ((kz + 1u) * num_kg) / split_k;

  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 256ul;
  __global const uint* B_vnni4 = (__global const uint*)W;
  __global const ushort* B_sc = (__global const ushort*)(W + p1_bytes);

  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u);
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u);
  __global const uint* Bp0 = B_vnni4 + (ulong)nb0 * (ulong)K32 * 64ul;
  __global const uint* Bp1 = B_vnni4 + (ulong)nb1 * (ulong)K32 * 64ul;

  float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f);
  float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f);
  float8 c20 = (float8)(0.0f), c21 = (float8)(0.0f);
  float8 c30 = (float8)(0.0f), c31 = (float8)(0.0f);

  const uint r_base = m0 + sg * 8u;
  uint iter = 0u;
  for (uint kg = kg_begin; kg < kg_end; ++kg, ++iter) {
    const uint cbuf = iter & 1u;
    const uint k4_base = kg * 32u;
    const uint kb_base = kg * 4u;
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
      const uint mr = r_base + r;
      if (mr < M) {
        __global const uint* ar = A_i8 + (ulong)mr * (ulong)K4 + k4_base;
        As[cbuf][0][sg][r * 8u + lane] = ar[0u + lane];
        As[cbuf][1][sg][r * 8u + lane] = ar[8u + lane];
        As[cbuf][2][sg][r * 8u + lane] = ar[16u + lane];
        As[cbuf][3][sg][r * 8u + lane] = ar[24u + lane];
      } else {
        As[cbuf][0][sg][r * 8u + lane] = 0u; As[cbuf][1][sg][r * 8u + lane] = 0u;
        As[cbuf][2][sg][r * 8u + lane] = 0u; As[cbuf][3][sg][r * 8u + lane] = 0u;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int8 i00 = (int8)(0), i01 = (int8)(0), i10 = (int8)(0), i11 = (int8)(0);
    int8 i20 = (int8)(0), i21 = (int8)(0), i30 = (int8)(0), i31 = (int8)(0);
    #pragma unroll
    for (uint ks = 0u; ks < 4u; ++ks) {
      const int8 a0 = as_int8(intel_sub_group_block_read8(&As[cbuf][ks][0][0]));
      const int8 a1 = as_int8(intel_sub_group_block_read8(&As[cbuf][ks][1][0]));
      const int8 a2 = as_int8(intel_sub_group_block_read8(&As[cbuf][ks][2][0]));
      const int8 a3 = as_int8(intel_sub_group_block_read8(&As[cbuf][ks][3][0]));
      const ulong boff = (ulong)(kb_base + ks) * 64ul;
      const int8 b0 = as_int8(intel_sub_group_block_read8(Bp0 + boff));
      const int8 b1 = as_int8(intel_sub_group_block_read8(Bp1 + boff));
      i00 = intel_sub_group_i8_i8_matrix_mad_k32(a0, b0, i00);
      i01 = intel_sub_group_i8_i8_matrix_mad_k32(a0, b1, i01);
      i10 = intel_sub_group_i8_i8_matrix_mad_k32(a1, b0, i10);
      i11 = intel_sub_group_i8_i8_matrix_mad_k32(a1, b1, i11);
      i20 = intel_sub_group_i8_i8_matrix_mad_k32(a2, b0, i20);
      i21 = intel_sub_group_i8_i8_matrix_mad_k32(a2, b1, i21);
      i30 = intel_sub_group_i8_i8_matrix_mad_k32(a3, b0, i30);
      i31 = intel_sub_group_i8_i8_matrix_mad_k32(a3, b1, i31);
    }
    const float sc0 = u16_to_f32(B_sc[soa_sg8_idx(nb0, kg, num_kg, lane)]);
    const float sc1 = u16_to_f32(B_sc[soa_sg8_idx(nb1, kg, num_kg, lane)]);
    c00 = fma(convert_float8(i00), sc0, c00); c01 = fma(convert_float8(i01), sc1, c01);
    c10 = fma(convert_float8(i10), sc0, c10); c11 = fma(convert_float8(i11), sc1, c11);
    c20 = fma(convert_float8(i20), sc0, c20); c21 = fma(convert_float8(i21), sc1, c21);
    c30 = fma(convert_float8(i30), sc0, c30); c31 = fma(convert_float8(i31), sc1, c31);
  }

  __global float* Pz = Partial + (ulong)kz * (ulong)M * (ulong)N;
  const float8 as0 = load_a_scale8(A_scale, m0,  0u, M);
  const float8 as1 = load_a_scale8(A_scale, m0,  8u, M);
  const float8 as2 = load_a_scale8(A_scale, m0, 16u, M);
  const float8 as3 = load_a_scale8(A_scale, m0, 24u, M);
  const uint cn = n0 + lane;
  STORE_SPLITK_8X8(Pz, m0,  0u, cn + 0u, M, N, c00 * as0);
  STORE_SPLITK_8X8(Pz, m0,  0u, cn + 8u, M, N, c01 * as0);
  STORE_SPLITK_8X8(Pz, m0,  8u, cn + 0u, M, N, c10 * as1);
  STORE_SPLITK_8X8(Pz, m0,  8u, cn + 8u, M, N, c11 * as1);
  STORE_SPLITK_8X8(Pz, m0, 16u, cn + 0u, M, N, c20 * as2);
  STORE_SPLITK_8X8(Pz, m0, 16u, cn + 8u, M, N, c21 * as2);
  STORE_SPLITK_8X8(Pz, m0, 24u, cn + 0u, M, N, c30 * as3);
  STORE_SPLITK_8X8(Pz, m0, 24u, cn + 8u, M, N, c31 * as3);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_w4_sym_splitk_bn64(__global const uchar* __restrict__ W,
                                      __global const uint* __restrict__ A_i8,
                                      __global const float* __restrict__ A_scale,
                                      __global float* __restrict__ Partial,
                                      uint M, uint N, uint K_pad, uint gs_shift, uint split_k) {
  __local uint As[2][2][4][64];
  const uint by = get_group_id(0);
  const uint bx = get_group_id(1);
  const uint kz = get_group_id(2);
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();

  const uint m0 = by * 32u;
  const uint n0 = bx * 64u + sg * 16u;
  const uint K4 = K_pad >> 2;
  const uint K32 = K_pad >> 5;
  const uint num_kg = K32 >> gs_shift;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint kb_begin = (kz * K32) / split_k;
  const uint kb_end = ((kz + 1u) * K32) / split_k;

  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;
  __global const uint* p1 = (__global const uint*)W;
  __global const ushort* p2 = (__global const ushort*)(W + p1_bytes);

  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u);
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u);

  float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f);
  float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f);
  float8 c20 = (float8)(0.0f), c21 = (float8)(0.0f);
  float8 c30 = (float8)(0.0f), c31 = (float8)(0.0f);

  const uint r_base = m0 + sg * 8u;
  uint iter = 0u;
  for (uint kb = kb_begin; kb < kb_end; kb += 2u, ++iter) {
    const uint cbuf = iter & 1u;
    const uint k4_base = kb * 8u;
    const uint steps = min(2u, kb_end - kb);
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
      const uint mr = r_base + r;
      if (mr < M) {
        __global const uint* ar = A_i8 + (ulong)mr * (ulong)K4 + k4_base;
        As[cbuf][0][sg][r * 8u + lane] = ar[lane];
        As[cbuf][1][sg][r * 8u + lane] = (steps > 1u) ? ar[8u + lane] : 0u;
      } else {
        As[cbuf][0][sg][r * 8u + lane] = 0u;
        As[cbuf][1][sg][r * 8u + lane] = 0u;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (steps == 2u) {
      const uint8 w0 = intel_sub_group_block_read8(p1 + ((ulong)nb0 * (ulong)K32 + (ulong)kb) * 32ul);
      const uint8 w1 = intel_sub_group_block_read8(p1 + ((ulong)nb1 * (ulong)K32 + (ulong)kb) * 32ul);
      {
        const uint kg = kb >> gs_shift;
        const int8 a0 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][0][0]));
        const int8 a1 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][1][0]));
        const int8 a2 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][2][0]));
        const int8 a3 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][3][0]));
        const int4 b0 = as_int4(w0.lo ^ (uint4)(0x88888888u));
        const int4 b1 = as_int4(w1.lo ^ (uint4)(0x88888888u));
        const float sc0 = u16_to_f32(p2[soa_sg8_idx(nb0, kg, num_kg, lane)]);
        const float sc1 = u16_to_f32(p2[soa_sg8_idx(nb1, kg, num_kg, lane)]);
        c00 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a0, b0, (int8)(0))), sc0, c00);
        c01 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a0, b1, (int8)(0))), sc1, c01);
        c10 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a1, b0, (int8)(0))), sc0, c10);
        c11 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a1, b1, (int8)(0))), sc1, c11);
        c20 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a2, b0, (int8)(0))), sc0, c20);
        c21 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a2, b1, (int8)(0))), sc1, c21);
        c30 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a3, b0, (int8)(0))), sc0, c30);
        c31 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a3, b1, (int8)(0))), sc1, c31);
      }
      {
        const uint kg = (kb + 1u) >> gs_shift;
        const int8 a0 = as_int8(intel_sub_group_block_read8(&As[cbuf][1][0][0]));
        const int8 a1 = as_int8(intel_sub_group_block_read8(&As[cbuf][1][1][0]));
        const int8 a2 = as_int8(intel_sub_group_block_read8(&As[cbuf][1][2][0]));
        const int8 a3 = as_int8(intel_sub_group_block_read8(&As[cbuf][1][3][0]));
        const int4 b0 = as_int4(w0.hi ^ (uint4)(0x88888888u));
        const int4 b1 = as_int4(w1.hi ^ (uint4)(0x88888888u));
        const float sc0 = u16_to_f32(p2[soa_sg8_idx(nb0, kg, num_kg, lane)]);
        const float sc1 = u16_to_f32(p2[soa_sg8_idx(nb1, kg, num_kg, lane)]);
        c00 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a0, b0, (int8)(0))), sc0, c00);
        c01 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a0, b1, (int8)(0))), sc1, c01);
        c10 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a1, b0, (int8)(0))), sc0, c10);
        c11 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a1, b1, (int8)(0))), sc1, c11);
        c20 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a2, b0, (int8)(0))), sc0, c20);
        c21 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a2, b1, (int8)(0))), sc1, c21);
        c30 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a3, b0, (int8)(0))), sc0, c30);
        c31 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a3, b1, (int8)(0))), sc1, c31);
      }
    } else {
      const uint kg = kb >> gs_shift;
      const int8 a0 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][0][0]));
      const int8 a1 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][1][0]));
      const int8 a2 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][2][0]));
      const int8 a3 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][3][0]));
      const int4 b0 = load_w4_s4_k32(p1, nb0, kb, K32);
      const int4 b1 = load_w4_s4_k32(p1, nb1, kb, K32);
      const float sc0 = u16_to_f32(p2[soa_sg8_idx(nb0, kg, num_kg, lane)]);
      const float sc1 = u16_to_f32(p2[soa_sg8_idx(nb1, kg, num_kg, lane)]);
      c00 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a0, b0, (int8)(0))), sc0, c00);
      c01 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a0, b1, (int8)(0))), sc1, c01);
      c10 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a1, b0, (int8)(0))), sc0, c10);
      c11 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a1, b1, (int8)(0))), sc1, c11);
      c20 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a2, b0, (int8)(0))), sc0, c20);
      c21 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a2, b1, (int8)(0))), sc1, c21);
      c30 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a3, b0, (int8)(0))), sc0, c30);
      c31 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a3, b1, (int8)(0))), sc1, c31);
    }
  }

  __global float* Pz = Partial + (ulong)kz * (ulong)M * (ulong)N;
  const float8 as0 = load_a_scale8(A_scale, m0,  0u, M);
  const float8 as1 = load_a_scale8(A_scale, m0,  8u, M);
  const float8 as2 = load_a_scale8(A_scale, m0, 16u, M);
  const float8 as3 = load_a_scale8(A_scale, m0, 24u, M);
  const uint cn = n0 + lane;
  STORE_SPLITK_8X8(Pz, m0,  0u, cn + 0u, M, N, c00 * as0);
  STORE_SPLITK_8X8(Pz, m0,  0u, cn + 8u, M, N, c01 * as0);
  STORE_SPLITK_8X8(Pz, m0,  8u, cn + 0u, M, N, c10 * as1);
  STORE_SPLITK_8X8(Pz, m0,  8u, cn + 8u, M, N, c11 * as1);
  STORE_SPLITK_8X8(Pz, m0, 16u, cn + 0u, M, N, c20 * as2);
  STORE_SPLITK_8X8(Pz, m0, 16u, cn + 8u, M, N, c21 * as2);
  STORE_SPLITK_8X8(Pz, m0, 24u, cn + 0u, M, N, c30 * as3);
  STORE_SPLITK_8X8(Pz, m0, 24u, cn + 8u, M, N, c31 * as3);
}

__kernel void gemm_splitk_reduce(__global const float* __restrict__ Partial,
                                 __global float* __restrict__ C,
                                 uint count,
                                 uint split_k,
                                 float alpha,
                                 float beta) {
  const uint idx = get_global_id(0);
  if (idx >= count) return;
  float sum = 0.0f;
  for (uint kz = 0u; kz < split_k; ++kz) {
    sum += Partial[(ulong)kz * (ulong)count + (ulong)idx];
  }
  write_c_elem(C, (ulong)idx, sum, alpha, beta);
}

// ============================================================================
// 5D. Coalesced SLM-Tiled FP32 GEMM (BM=32, BN=32, BK=16, 4x4/thread, exact FP32!)
//     Eliminates 6.4 ms uncoalesced scalar gemm_fp32 on MoE Router [512, 256, 2048]!
// ============================================================================

// Vectorized SLM-transposed 8x8 register-blocked FP32 GEMM (BM=64, BN=64, BK=16, 64 threads/WG)
__kernel void gemm_fp32_tiled(__global const float* __restrict__ W,
                              __global const float* __restrict__ A,
                              __global float* __restrict__ C,
                              uint M, uint N, uint K,
                              float alpha, float beta) {
  __local float As[16][64];
  __local float Bs[16][64];

  const uint by = get_group_id(0);  // M / 64
  const uint bx = get_group_id(1);  // N / 64
  const uint lid = get_local_id(0); // 0..63
  const uint tx = lid & 7u;         // 0..7 (8 cols -> 64 cols)
  const uint ty = lid >> 3;         // 0..7 (8 rows -> 64 rows)

  const uint m0 = by * 64u;
  const uint n0 = bx * 64u;

  float4 c00 = (float4)(0.0f), c01 = (float4)(0.0f);
  float4 c10 = (float4)(0.0f), c11 = (float4)(0.0f);
  float4 c20 = (float4)(0.0f), c21 = (float4)(0.0f);
  float4 c30 = (float4)(0.0f), c31 = (float4)(0.0f);
  float4 c40 = (float4)(0.0f), c41 = (float4)(0.0f);
  float4 c50 = (float4)(0.0f), c51 = (float4)(0.0f);
  float4 c60 = (float4)(0.0f), c61 = (float4)(0.0f);
  float4 c70 = (float4)(0.0f), c71 = (float4)(0.0f);

  // 64 threads load 64x16 = 1024 floats (4x float4 per thread, 100% coalesced along K)
  const uint lrow = lid >> 2;        // 0..15
  const uint lcol = (lid & 3u) << 2; // 0, 4, 8, 12

  for (uint k = 0u; k < K; k += 16u) {
    const uint kc = k + lcol;
    const uint full_k4 = (kc + 3u < K) ? 1u : 0u;

    #pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
      const uint r = lrow + s * 16u;
      const uint mr = m0 + r;
      const uint nr = n0 + r;
      float4 av = (float4)(0.0f);
      float4 bv = (float4)(0.0f);
      if (mr < M) {
        if (full_k4) {
          av = vload4(0, A + (ulong)mr * (ulong)K + kc);
        } else {
          av = (float4)(
              (kc + 0u < K) ? A[(ulong)mr * (ulong)K + kc + 0u] : 0.0f,
              (kc + 1u < K) ? A[(ulong)mr * (ulong)K + kc + 1u] : 0.0f,
              (kc + 2u < K) ? A[(ulong)mr * (ulong)K + kc + 2u] : 0.0f,
              (kc + 3u < K) ? A[(ulong)mr * (ulong)K + kc + 3u] : 0.0f);
        }
      }
      if (nr < N) {
        if (full_k4) {
          bv = vload4(0, W + (ulong)nr * (ulong)K + kc);
        } else {
          bv = (float4)(
              (kc + 0u < K) ? W[(ulong)nr * (ulong)K + kc + 0u] : 0.0f,
              (kc + 1u < K) ? W[(ulong)nr * (ulong)K + kc + 1u] : 0.0f,
              (kc + 2u < K) ? W[(ulong)nr * (ulong)K + kc + 2u] : 0.0f,
              (kc + 3u < K) ? W[(ulong)nr * (ulong)K + kc + 3u] : 0.0f);
        }
      }
      As[lcol + 0u][r] = av.x; As[lcol + 1u][r] = av.y;
      As[lcol + 2u][r] = av.z; As[lcol + 3u][r] = av.w;
      Bs[lcol + 0u][r] = bv.x; Bs[lcol + 1u][r] = bv.y;
      Bs[lcol + 2u][r] = bv.z; Bs[lcol + 3u][r] = bv.w;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint rm = ty * 8u;
    const uint rn = tx * 8u;
    #pragma unroll
    for (uint kk = 0u; kk < 16u; ++kk) {
      const float4 a0 = vload4(0, &As[kk][rm + 0u]);
      const float4 a1 = vload4(0, &As[kk][rm + 4u]);
      const float4 b0 = vload4(0, &Bs[kk][rn + 0u]);
      const float4 b1 = vload4(0, &Bs[kk][rn + 4u]);
      c00 = fma((float4)(a0.x), b0, c00); c01 = fma((float4)(a0.x), b1, c01);
      c10 = fma((float4)(a0.y), b0, c10); c11 = fma((float4)(a0.y), b1, c11);
      c20 = fma((float4)(a0.z), b0, c20); c21 = fma((float4)(a0.z), b1, c21);
      c30 = fma((float4)(a0.w), b0, c30); c31 = fma((float4)(a0.w), b1, c31);
      c40 = fma((float4)(a1.x), b0, c40); c41 = fma((float4)(a1.x), b1, c41);
      c50 = fma((float4)(a1.y), b0, c50); c51 = fma((float4)(a1.y), b1, c51);
      c60 = fma((float4)(a1.z), b0, c60); c61 = fma((float4)(a1.z), b1, c61);
      c70 = fma((float4)(a1.w), b0, c70); c71 = fma((float4)(a1.w), b1, c71);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  const uint rm0 = m0 + ty * 8u;
  const uint rn0 = n0 + tx * 8u;
  const float4 c_lo[8] = {c00, c10, c20, c30, c40, c50, c60, c70};
  const float4 c_hi[8] = {c01, c11, c21, c31, c41, c51, c61, c71};
  #pragma unroll
  for (uint r = 0u; r < 8u; ++r) {
    const uint mr = rm0 + r;
    if (mr < M) {
      const ulong base = (ulong)mr * (ulong)N + rn0;
      if (rn0 + 0u < N) write_c_elem(C, base + 0ul, c_lo[r].x, alpha, beta);
      if (rn0 + 1u < N) write_c_elem(C, base + 1ul, c_lo[r].y, alpha, beta);
      if (rn0 + 2u < N) write_c_elem(C, base + 2ul, c_lo[r].z, alpha, beta);
      if (rn0 + 3u < N) write_c_elem(C, base + 3ul, c_lo[r].w, alpha, beta);
      if (rn0 + 4u < N) write_c_elem(C, base + 4ul, c_hi[r].x, alpha, beta);
      if (rn0 + 5u < N) write_c_elem(C, base + 5ul, c_hi[r].y, alpha, beta);
      if (rn0 + 6u < N) write_c_elem(C, base + 6ul, c_hi[r].z, alpha, beta);
      if (rn0 + 7u < N) write_c_elem(C, base + 7ul, c_hi[r].w, alpha, beta);
    }
  }
}

// ============================================================================
// 6. Fused Register-Dequant -> FP16 XMX (dpas.8x8x16) for W4(zp) & K-Quants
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

inline void dequant_w4_xe_k32(__global const uchar* W, uint nb, uint kb, uint nb_cnt, uint K32,
                              uint num_kg, uint gs, uint has_zp, uint lane,
                              int8* b_lo, int8* b_hi) {
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)num_kg * 16ul;
  __global const uint* p1 = (__global const uint*)W;
  __global const ushort* p2 = (__global const ushort*)(W + p1_bytes);
  __global const ushort* p3 = (__global const ushort*)(W + p1_bytes + p2_bytes);

  const uint kg = (kb * 32u) / gs;
  const ulong sidx = soa_sg8_idx(nb, kg, num_kg, lane);
  const half sc = as_half(p2[sidx]);
  const half bias = has_zp ? -as_half(p3[sidx]) : ((half)(-8.0f) * sc);

  const ulong base = ((ulong)nb * (ulong)K32 + (ulong)kb) * 32ul;
  const uint4 w4 = intel_sub_group_block_read4(p1 + base);
  *b_lo = (int8)(unpack_u32_nibbles_affine(w4.s0, sc, bias),
                 unpack_u32_nibbles_affine(w4.s1, sc, bias));
  *b_hi = (int8)(unpack_u32_nibbles_affine(w4.s2, sc, bias),
                 unpack_u32_nibbles_affine(w4.s3, sc, bias));
}

inline int4 unpack_u32_iq4_xs(uint w, half dl) {
  const half2 s2 = (half2)(dl);
  const half2 h0 = s2 * (half2)((half)kValuesIQ4NL[(w >>  0u) & 0xFu], (half)kValuesIQ4NL[(w >>  4u) & 0xFu]);
  const half2 h1 = s2 * (half2)((half)kValuesIQ4NL[(w >>  8u) & 0xFu], (half)kValuesIQ4NL[(w >> 12u) & 0xFu]);
  const half2 h2 = s2 * (half2)((half)kValuesIQ4NL[(w >> 16u) & 0xFu], (half)kValuesIQ4NL[(w >> 20u) & 0xFu]);
  const half2 h3 = s2 * (half2)((half)kValuesIQ4NL[(w >> 24u) & 0xFu], (half)kValuesIQ4NL[(w >> 28u) & 0xFu]);
  return (int4)(as_int(h0), as_int(h1), as_int(h2), as_int(h3));
}

inline void dequant_iq4_xs_xe_k32(__global const uchar* W, uint nb, uint kb, uint nb_cnt, uint K32,
                                  uint lane, int8* b_lo, int8* b_hi) {
  const uint kb256 = K32 >> 3;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)K32 * 8ul;
  __global const uint* p1 = (__global const uint*)W;
  __global const char* p2 = (__global const char*)(W + p1_bytes);
  __global const ushort* p3 = (__global const ushort*)(W + p1_bytes + p2_bytes);

  const half dl = (half)(u16_to_f32(p3[soa_sg8_idx(nb, kb >> 3, kb256, lane)]) *
                         (float)p2[soa_sg8_idx(nb, kb, K32, lane)]);
  const ulong base = ((ulong)nb * (ulong)K32 + (ulong)kb) * 32ul;
  const uint4 w4 = intel_sub_group_block_read4(p1 + base);
  *b_lo = (int8)(unpack_u32_iq4_xs(w4.s0, dl), unpack_u32_iq4_xs(w4.s1, dl));
  *b_hi = (int8)(unpack_u32_iq4_xs(w4.s2, dl), unpack_u32_iq4_xs(w4.s3, dl));
}

inline void dequant_q4_k_xe_k32(__global const uchar* W, uint nb, uint kb, uint nb_cnt, uint K32,
                                uint lane, int8* b_lo, int8* b_hi) {
  const uint kb256 = K32 >> 3;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)K32 * 16ul;
  __global const uint* p1 = (__global const uint*)W;
  __global const ushort* p2 = (__global const ushort*)(W + p1_bytes);
  __global const uint* p3 = (__global const uint*)(W + p1_bytes + p2_bytes);

  const uint dd = p3[soa_sg8_idx(nb, kb >> 3, kb256, lane)];
  const ushort scm = p2[soa_sg8_idx(nb, kb, K32, lane)];
  const half d_sc = (half)(u16_to_f32((ushort)(dd & 0xFFFFu)) * (float)(scm & 0xFFu));
  const half neg_dm = (half)(-u16_to_f32((ushort)(dd >> 16)) * (float)(scm >> 8));

  const ulong base = ((ulong)nb * (ulong)K32 + (ulong)kb) * 32ul;
  const uint4 w4 = intel_sub_group_block_read4(p1 + base);
  *b_lo = (int8)(unpack_u32_nibbles_affine(w4.s0, d_sc, neg_dm),
                 unpack_u32_nibbles_affine(w4.s1, d_sc, neg_dm));
  *b_hi = (int8)(unpack_u32_nibbles_affine(w4.s2, d_sc, neg_dm),
                 unpack_u32_nibbles_affine(w4.s3, d_sc, neg_dm));
}

inline int4 unpack_u32_q5_k(uint w, uint hi8, half sc, half bias) {
  const half2 s2 = (half2)(sc);
  const half2 b2 = (half2)(bias);
  const uint q0 = ((w >>  0u) & 0xFu) | (((hi8 >> 0u) & 1u) << 4);
  const uint q1 = ((w >>  4u) & 0xFu) | (((hi8 >> 1u) & 1u) << 4);
  const uint q2 = ((w >>  8u) & 0xFu) | (((hi8 >> 2u) & 1u) << 4);
  const uint q3 = ((w >> 12u) & 0xFu) | (((hi8 >> 3u) & 1u) << 4);
  const uint q4 = ((w >> 16u) & 0xFu) | (((hi8 >> 4u) & 1u) << 4);
  const uint q5 = ((w >> 20u) & 0xFu) | (((hi8 >> 5u) & 1u) << 4);
  const uint q6 = ((w >> 24u) & 0xFu) | (((hi8 >> 6u) & 1u) << 4);
  const uint q7 = ((w >> 28u) & 0xFu) | (((hi8 >> 7u) & 1u) << 4);
  return (int4)(
      as_int(fma(s2, (half2)((half)q0, (half)q1), b2)),
      as_int(fma(s2, (half2)((half)q2, (half)q3), b2)),
      as_int(fma(s2, (half2)((half)q4, (half)q5), b2)),
      as_int(fma(s2, (half2)((half)q6, (half)q7), b2)));
}

inline void dequant_q5_k_xe_k32(__global const uchar* W, uint nb, uint kb, uint nb_cnt, uint K32,
                                uint lane, int8* b_lo, int8* b_hi) {
  const uint kb256 = K32 >> 3;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)K32 * 32ul;
  const ulong p3_bytes = (ulong)nb_cnt * (ulong)K32 * 16ul;
  __global const uint* p1 = (__global const uint*)W;
  __global const uint* p2 = (__global const uint*)(W + p1_bytes);
  __global const ushort* p3 = (__global const ushort*)(W + p1_bytes + p2_bytes);
  __global const uint* p4 = (__global const uint*)(W + p1_bytes + p2_bytes + p3_bytes);

  const uint dd = p4[soa_sg8_idx(nb, kb >> 3, kb256, lane)];
  const ushort scm = p3[soa_sg8_idx(nb, kb, K32, lane)];
  const half d_sc = (half)(u16_to_f32((ushort)(dd & 0xFFFFu)) * (float)(scm & 0xFFu));
  const half neg_dm = (half)(-u16_to_f32((ushort)(dd >> 16)) * (float)(scm >> 8));
  const uint hi_w = p2[soa_sg8_idx(nb, kb, K32, lane)];

  const ulong base = ((ulong)nb * (ulong)K32 + (ulong)kb) * 32ul;
  const uint4 w4 = intel_sub_group_block_read4(p1 + base);
  *b_lo = (int8)(unpack_u32_q5_k(w4.s0, (hi_w >>  0u) & 0xFFu, d_sc, neg_dm),
                 unpack_u32_q5_k(w4.s1, (hi_w >>  8u) & 0xFFu, d_sc, neg_dm));
  *b_hi = (int8)(unpack_u32_q5_k(w4.s2, (hi_w >> 16u) & 0xFFu, d_sc, neg_dm),
                 unpack_u32_q5_k(w4.s3, (hi_w >> 24u) & 0xFFu, d_sc, neg_dm));
}

inline int4 unpack_u32_q6_k(uint w, uint c16, half sc) {
  const half2 s2 = (half2)(sc);
  const half2 b2 = (half2)((half)(-32.0f) * sc);
  const uint q0 = ((w >>  0u) & 0xFu) | (((c16 >>  0u) & 3u) << 4);
  const uint q1 = ((w >>  4u) & 0xFu) | (((c16 >>  2u) & 3u) << 4);
  const uint q2 = ((w >>  8u) & 0xFu) | (((c16 >>  4u) & 3u) << 4);
  const uint q3 = ((w >> 12u) & 0xFu) | (((c16 >>  6u) & 3u) << 4);
  const uint q4 = ((w >> 16u) & 0xFu) | (((c16 >>  8u) & 3u) << 4);
  const uint q5 = ((w >> 20u) & 0xFu) | (((c16 >> 10u) & 3u) << 4);
  const uint q6 = ((w >> 24u) & 0xFu) | (((c16 >> 12u) & 3u) << 4);
  const uint q7 = ((w >> 28u) & 0xFu) | (((c16 >> 14u) & 3u) << 4);
  return (int4)(
      as_int(fma(s2, (half2)((half)q0, (half)q1), b2)),
      as_int(fma(s2, (half2)((half)q2, (half)q3), b2)),
      as_int(fma(s2, (half2)((half)q4, (half)q5), b2)),
      as_int(fma(s2, (half2)((half)q6, (half)q7), b2)));
}

inline void dequant_q6_k_xe_k32(__global const uchar* W, uint nb, uint kb, uint nb_cnt, uint K32,
                                uint lane, int8* b_lo, int8* b_hi) {
  const uint K16 = K32 << 1;
  const uint kb256 = K32 >> 3;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)K32 * 64ul;
  const ulong p3_bytes = (ulong)nb_cnt * (ulong)K16 * 8ul;
  __global const uint* p1 = (__global const uint*)W;
  __global const uint* p2 = (__global const uint*)(W + p1_bytes);
  __global const char* p3 = (__global const char*)(W + p1_bytes + p2_bytes);
  __global const ushort* p4 = (__global const ushort*)(W + p1_bytes + p2_bytes + p3_bytes);

  const float d = u16_to_f32(p4[soa_sg8_idx(nb, kb >> 3, kb256, lane)]);
  const half dsc0 = (half)(d * (float)p3[soa_sg8_idx(nb, kb * 2u + 0u, K16, lane)]);
  const half dsc1 = (half)(d * (float)p3[soa_sg8_idx(nb, kb * 2u + 1u, K16, lane)]);

  const ulong base_p2 = ((ulong)nb * (ulong)K32 + (ulong)kb) * 16ul;
  const uint2 c2 = intel_sub_group_block_read2(p2 + base_p2);
  const ulong base_p1 = ((ulong)nb * (ulong)K32 + (ulong)kb) * 32ul;
  const uint4 w4 = intel_sub_group_block_read4(p1 + base_p1);

  *b_lo = (int8)(unpack_u32_q6_k(w4.s0, c2.s0 & 0xFFFFu, dsc0),
                 unpack_u32_q6_k(w4.s1, c2.s0 >> 16, dsc0));
  *b_hi = (int8)(unpack_u32_q6_k(w4.s2, c2.s1 & 0xFFFFu, dsc1),
                 unpack_u32_q6_k(w4.s3, c2.s1 >> 16, dsc1));
}

#define DEFINE_QUANT_XMX_KERNELS(SUFFIX, DEQUANT_CALL) \
__attribute__((intel_reqd_sub_group_size(8))) \
__kernel void gemm_##SUFFIX##_xmx_bn64(__global const uchar* __restrict__ W, \
                                       __global const uint* __restrict__ A_f16, \
                                       __global float* __restrict__ C, \
                                       uint M, uint N, uint K_pad, \
                                       uint gs, uint has_zp, \
                                       float alpha, float beta) { \
  __local uint As[2][4][64]; \
  const uint by = get_group_id(0); \
  const uint bx = get_group_id(1); \
  const uint sg = get_sub_group_id(); \
  const uint lane = get_sub_group_local_id(); \
  const uint m0 = by * 32u; \
  const uint n0 = bx * 64u + sg * 16u; \
  const uint K2 = K_pad >> 1; \
  const uint K32 = K_pad >> 5; \
  const uint num_kg = K_pad / gs; \
  const uint nb_cnt = (N + 7u) >> 3; \
  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u); \
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u); \
  float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f); \
  float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f); \
  float8 c20 = (float8)(0.0f), c21 = (float8)(0.0f); \
  float8 c30 = (float8)(0.0f), c31 = (float8)(0.0f); \
  const uint r_base = m0 + sg * 8u; \
  for (uint kb = 0u; kb < K32; ++kb) { \
    const uint k2_base = kb * 16u; \
    _Pragma("unroll") \
    for (uint r = 0u; r < 8u; ++r) { \
      const uint mr = r_base + r; \
      if (mr < M) { \
        __global const uint* ar = A_f16 + (ulong)mr * (ulong)K2 + k2_base; \
        As[0][sg][r * 8u + lane] = ar[0u + lane]; \
        As[1][sg][r * 8u + lane] = ar[8u + lane]; \
      } else { \
        As[0][sg][r * 8u + lane] = 0u; \
        As[1][sg][r * 8u + lane] = 0u; \
      } \
    } \
    barrier(CLK_LOCAL_MEM_FENCE); \
    int8 b0_lo, b0_hi, b1_lo, b1_hi; \
    DEQUANT_CALL(W, nb0, kb, nb_cnt, K32, num_kg, gs, has_zp, lane, &b0_lo, &b0_hi); \
    DEQUANT_CALL(W, nb1, kb, nb_cnt, K32, num_kg, gs, has_zp, lane, &b1_lo, &b1_hi); \
    const int8 a0_lo = as_int8(intel_sub_group_block_read8(&As[0][0][0])); \
    const int8 a1_lo = as_int8(intel_sub_group_block_read8(&As[0][1][0])); \
    const int8 a2_lo = as_int8(intel_sub_group_block_read8(&As[0][2][0])); \
    const int8 a3_lo = as_int8(intel_sub_group_block_read8(&As[0][3][0])); \
    c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0_lo, b0_lo, c00); \
    c01 = intel_sub_group_f16_f16_matrix_mad_k16(a0_lo, b1_lo, c01); \
    c10 = intel_sub_group_f16_f16_matrix_mad_k16(a1_lo, b0_lo, c10); \
    c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1_lo, b1_lo, c11); \
    c20 = intel_sub_group_f16_f16_matrix_mad_k16(a2_lo, b0_lo, c20); \
    c21 = intel_sub_group_f16_f16_matrix_mad_k16(a2_lo, b1_lo, c21); \
    c30 = intel_sub_group_f16_f16_matrix_mad_k16(a3_lo, b0_lo, c30); \
    c31 = intel_sub_group_f16_f16_matrix_mad_k16(a3_lo, b1_lo, c31); \
    const int8 a0_hi = as_int8(intel_sub_group_block_read8(&As[1][0][0])); \
    const int8 a1_hi = as_int8(intel_sub_group_block_read8(&As[1][1][0])); \
    const int8 a2_hi = as_int8(intel_sub_group_block_read8(&As[1][2][0])); \
    const int8 a3_hi = as_int8(intel_sub_group_block_read8(&As[1][3][0])); \
    c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0_hi, b0_hi, c00); \
    c01 = intel_sub_group_f16_f16_matrix_mad_k16(a0_hi, b1_hi, c01); \
    c10 = intel_sub_group_f16_f16_matrix_mad_k16(a1_hi, b0_hi, c10); \
    c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1_hi, b1_hi, c11); \
    c20 = intel_sub_group_f16_f16_matrix_mad_k16(a2_hi, b0_hi, c20); \
    c21 = intel_sub_group_f16_f16_matrix_mad_k16(a2_hi, b1_hi, c21); \
    c30 = intel_sub_group_f16_f16_matrix_mad_k16(a3_hi, b0_hi, c30); \
    c31 = intel_sub_group_f16_f16_matrix_mad_k16(a3_hi, b1_hi, c31); \
    barrier(CLK_LOCAL_MEM_FENCE); \
  } \
  const uint cn = n0 + lane; \
  STORE_TILE_8X8(C, m0,  0u, cn + 0u, M, N, c00, alpha, beta); \
  STORE_TILE_8X8(C, m0,  0u, cn + 8u, M, N, c01, alpha, beta); \
  STORE_TILE_8X8(C, m0,  8u, cn + 0u, M, N, c10, alpha, beta); \
  STORE_TILE_8X8(C, m0,  8u, cn + 8u, M, N, c11, alpha, beta); \
  STORE_TILE_8X8(C, m0, 16u, cn + 0u, M, N, c20, alpha, beta); \
  STORE_TILE_8X8(C, m0, 16u, cn + 8u, M, N, c21, alpha, beta); \
  STORE_TILE_8X8(C, m0, 24u, cn + 0u, M, N, c30, alpha, beta); \
  STORE_TILE_8X8(C, m0, 24u, cn + 8u, M, N, c31, alpha, beta); \
} \
\
__attribute__((intel_reqd_sub_group_size(8))) \
__kernel void gemm_##SUFFIX##_xmx_bn128(__global const uchar* __restrict__ W, \
                                        __global const uint* __restrict__ A_f16, \
                                        __global float* __restrict__ C, \
                                        uint M, uint N, uint K_pad, \
                                        uint gs, uint has_zp, \
                                        float alpha, float beta) { \
  __local uint As[2][8][64]; \
  const uint by = get_group_id(0); \
  const uint bx = get_group_id(1); \
  const uint sg = get_sub_group_id(); \
  const uint lane = get_sub_group_local_id(); \
  const uint sg_m = sg >> 2; \
  const uint sg_n = sg & 3u; \
  const uint m0_wg = by * 64u; \
  const uint m0 = m0_wg + sg_m * 32u; \
  const uint n0 = bx * 128u + sg_n * 32u; \
  const uint K2 = K_pad >> 1; \
  const uint K32 = K_pad >> 5; \
  const uint num_kg = K_pad / gs; \
  const uint nb_cnt = (N + 7u) >> 3; \
  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u); \
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u); \
  const uint nb2 = min((n0 >> 3) + 2u, nb_cnt - 1u); \
  const uint nb3 = min((n0 >> 3) + 3u, nb_cnt - 1u); \
  float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f), c02 = (float8)(0.0f), c03 = (float8)(0.0f); \
  float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f), c12 = (float8)(0.0f), c13 = (float8)(0.0f); \
  float8 c20 = (float8)(0.0f), c21 = (float8)(0.0f), c22 = (float8)(0.0f), c23 = (float8)(0.0f); \
  float8 c30 = (float8)(0.0f), c31 = (float8)(0.0f), c32 = (float8)(0.0f), c33 = (float8)(0.0f); \
  const uint r_base = m0_wg + sg * 8u; \
  const uint as_m_base = sg_m * 4u; \
  for (uint kb = 0u; kb < K32; ++kb) { \
    const uint k2_base = kb * 16u; \
    _Pragma("unroll") \
    for (uint r = 0u; r < 8u; ++r) { \
      const uint mr = r_base + r; \
      if (mr < M) { \
        __global const uint* ar = A_f16 + (ulong)mr * (ulong)K2 + k2_base; \
        As[0][sg][r * 8u + lane] = ar[0u + lane]; \
        As[1][sg][r * 8u + lane] = ar[8u + lane]; \
      } else { \
        As[0][sg][r * 8u + lane] = 0u; \
        As[1][sg][r * 8u + lane] = 0u; \
      } \
    } \
    barrier(CLK_LOCAL_MEM_FENCE); \
    const int8 a0_lo = as_int8(intel_sub_group_block_read8(&As[0][as_m_base + 0u][0])); \
    const int8 a1_lo = as_int8(intel_sub_group_block_read8(&As[0][as_m_base + 1u][0])); \
    const int8 a2_lo = as_int8(intel_sub_group_block_read8(&As[0][as_m_base + 2u][0])); \
    const int8 a3_lo = as_int8(intel_sub_group_block_read8(&As[0][as_m_base + 3u][0])); \
    const int8 a0_hi = as_int8(intel_sub_group_block_read8(&As[1][as_m_base + 0u][0])); \
    const int8 a1_hi = as_int8(intel_sub_group_block_read8(&As[1][as_m_base + 1u][0])); \
    const int8 a2_hi = as_int8(intel_sub_group_block_read8(&As[1][as_m_base + 2u][0])); \
    const int8 a3_hi = as_int8(intel_sub_group_block_read8(&As[1][as_m_base + 3u][0])); \
    int8 blo, bhi; \
    DEQUANT_CALL(W, nb0, kb, nb_cnt, K32, num_kg, gs, has_zp, lane, &blo, &bhi); \
    c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0_lo, blo, c00); \
    c10 = intel_sub_group_f16_f16_matrix_mad_k16(a1_lo, blo, c10); \
    c20 = intel_sub_group_f16_f16_matrix_mad_k16(a2_lo, blo, c20); \
    c30 = intel_sub_group_f16_f16_matrix_mad_k16(a3_lo, blo, c30); \
    c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0_hi, bhi, c00); \
    c10 = intel_sub_group_f16_f16_matrix_mad_k16(a1_hi, bhi, c10); \
    c20 = intel_sub_group_f16_f16_matrix_mad_k16(a2_hi, bhi, c20); \
    c30 = intel_sub_group_f16_f16_matrix_mad_k16(a3_hi, bhi, c30); \
    DEQUANT_CALL(W, nb1, kb, nb_cnt, K32, num_kg, gs, has_zp, lane, &blo, &bhi); \
    c01 = intel_sub_group_f16_f16_matrix_mad_k16(a0_lo, blo, c01); \
    c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1_lo, blo, c11); \
    c21 = intel_sub_group_f16_f16_matrix_mad_k16(a2_lo, blo, c21); \
    c31 = intel_sub_group_f16_f16_matrix_mad_k16(a3_lo, blo, c31); \
    c01 = intel_sub_group_f16_f16_matrix_mad_k16(a0_hi, bhi, c01); \
    c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1_hi, bhi, c11); \
    c21 = intel_sub_group_f16_f16_matrix_mad_k16(a2_hi, bhi, c21); \
    c31 = intel_sub_group_f16_f16_matrix_mad_k16(a3_hi, bhi, c31); \
    DEQUANT_CALL(W, nb2, kb, nb_cnt, K32, num_kg, gs, has_zp, lane, &blo, &bhi); \
    c02 = intel_sub_group_f16_f16_matrix_mad_k16(a0_lo, blo, c02); \
    c12 = intel_sub_group_f16_f16_matrix_mad_k16(a1_lo, blo, c12); \
    c22 = intel_sub_group_f16_f16_matrix_mad_k16(a2_lo, blo, c22); \
    c32 = intel_sub_group_f16_f16_matrix_mad_k16(a3_lo, blo, c32); \
    c02 = intel_sub_group_f16_f16_matrix_mad_k16(a0_hi, bhi, c02); \
    c12 = intel_sub_group_f16_f16_matrix_mad_k16(a1_hi, bhi, c12); \
    c22 = intel_sub_group_f16_f16_matrix_mad_k16(a2_hi, bhi, c22); \
    c32 = intel_sub_group_f16_f16_matrix_mad_k16(a3_hi, bhi, c32); \
    DEQUANT_CALL(W, nb3, kb, nb_cnt, K32, num_kg, gs, has_zp, lane, &blo, &bhi); \
    c03 = intel_sub_group_f16_f16_matrix_mad_k16(a0_lo, blo, c03); \
    c13 = intel_sub_group_f16_f16_matrix_mad_k16(a1_lo, blo, c13); \
    c23 = intel_sub_group_f16_f16_matrix_mad_k16(a2_lo, blo, c23); \
    c33 = intel_sub_group_f16_f16_matrix_mad_k16(a3_lo, blo, c33); \
    c03 = intel_sub_group_f16_f16_matrix_mad_k16(a0_hi, bhi, c03); \
    c13 = intel_sub_group_f16_f16_matrix_mad_k16(a1_hi, bhi, c13); \
    c23 = intel_sub_group_f16_f16_matrix_mad_k16(a2_hi, bhi, c23); \
    c33 = intel_sub_group_f16_f16_matrix_mad_k16(a3_hi, bhi, c33); \
    barrier(CLK_LOCAL_MEM_FENCE); \
  } \
  const uint cn = n0 + lane; \
  STORE_TILE_8X8(C, m0,  0u, cn +  0u, M, N, c00, alpha, beta); \
  STORE_TILE_8X8(C, m0,  0u, cn +  8u, M, N, c01, alpha, beta); \
  STORE_TILE_8X8(C, m0,  0u, cn + 16u, M, N, c02, alpha, beta); \
  STORE_TILE_8X8(C, m0,  0u, cn + 24u, M, N, c03, alpha, beta); \
  STORE_TILE_8X8(C, m0,  8u, cn +  0u, M, N, c10, alpha, beta); \
  STORE_TILE_8X8(C, m0,  8u, cn +  8u, M, N, c11, alpha, beta); \
  STORE_TILE_8X8(C, m0,  8u, cn + 16u, M, N, c12, alpha, beta); \
  STORE_TILE_8X8(C, m0,  8u, cn + 24u, M, N, c13, alpha, beta); \
  STORE_TILE_8X8(C, m0, 16u, cn +  0u, M, N, c20, alpha, beta); \
  STORE_TILE_8X8(C, m0, 16u, cn +  8u, M, N, c21, alpha, beta); \
  STORE_TILE_8X8(C, m0, 16u, cn + 16u, M, N, c22, alpha, beta); \
  STORE_TILE_8X8(C, m0, 16u, cn + 24u, M, N, c23, alpha, beta); \
  STORE_TILE_8X8(C, m0, 24u, cn +  0u, M, N, c30, alpha, beta); \
  STORE_TILE_8X8(C, m0, 24u, cn +  8u, M, N, c31, alpha, beta); \
  STORE_TILE_8X8(C, m0, 24u, cn + 16u, M, N, c32, alpha, beta); \
  STORE_TILE_8X8(C, m0, 24u, cn + 24u, M, N, c33, alpha, beta); \
}

#define CALL_W4(W, nb, kb, nb_cnt, K32, num_kg, gs, hz, lane, blo, bhi) \
  dequant_w4_xe_k32(W, nb, kb, nb_cnt, K32, num_kg, gs, hz, lane, blo, bhi)
#define CALL_IQ4_XS(W, nb, kb, nb_cnt, K32, num_kg, gs, hz, lane, blo, bhi) \
  dequant_iq4_xs_xe_k32(W, nb, kb, nb_cnt, K32, lane, blo, bhi)
#define CALL_Q4_K(W, nb, kb, nb_cnt, K32, num_kg, gs, hz, lane, blo, bhi) \
  dequant_q4_k_xe_k32(W, nb, kb, nb_cnt, K32, lane, blo, bhi)
#define CALL_Q5_K(W, nb, kb, nb_cnt, K32, num_kg, gs, hz, lane, blo, bhi) \
  dequant_q5_k_xe_k32(W, nb, kb, nb_cnt, K32, lane, blo, bhi)
#define CALL_Q6_K(W, nb, kb, nb_cnt, K32, num_kg, gs, hz, lane, blo, bhi) \
  dequant_q6_k_xe_k32(W, nb, kb, nb_cnt, K32, lane, blo, bhi)

DEFINE_QUANT_XMX_KERNELS(w4_xe, CALL_W4)
DEFINE_QUANT_XMX_KERNELS(iq4_xs_xe, CALL_IQ4_XS)
DEFINE_QUANT_XMX_KERNELS(q4_k_xe, CALL_Q4_K)
DEFINE_QUANT_XMX_KERNELS(q5_k_xe, CALL_Q5_K)
DEFINE_QUANT_XMX_KERNELS(q6_k_xe, CALL_Q6_K)
// ============================================================================
// 5E. T20 — Split-K reduce with the Hyper-Connection SiLU/split epilogue fused.
//
// Replaces gemm_splitk_reduce + hc_down_silu_split for the HC down_inject
// projection ([T, LR+HC] from [T, HC*D] x [LR+HC, HC*D]^T).
//
// Bit-exactness: gemm_splitk_reduce writes C[idx] = alpha * sum with
// alpha = 1.0f (a single IEEE multiply by 1.0f is exact), and
// hc_down_silu_split then reads that value back and applies
//   lo[t, r]     = silu(v),  v = down_inject[t, N + r] * inv_hc   (r < LR)
//   inject[t, s] = v,         v = down_inject[t, LR + s] * inv_hc
// The epilogue below evaluates the identical expressions on the identical
// value, so no reduction order and no rounding changes.
// ============================================================================

inline float hc_sigmoid_f(float x) {
  return 1.0f / (1.0f + exp(-x));
}

inline float hc_silu_f(float x) {
  return x * hc_sigmoid_f(x);
}

__kernel void gemm_splitk_reduce_hc_silu(__global const float* __restrict__ Partial,
                                         __global float* __restrict__ lo,
                                         __global float* __restrict__ inject,
                                         uint count,
                                         uint N,
                                         uint LR,
                                         uint HC,
                                         uint split_k,
                                         float inv_hc) {
  const uint idx = get_global_id(0);
  if (idx >= count) return;
  float sum = 0.0f;
  for (uint kz = 0u; kz < split_k; ++kz) {
    sum += Partial[(ulong)kz * (ulong)count + (ulong)idx];
  }
  const uint t = idx / N;
  const uint r = idx - t * N;
  if (r < LR) {
    lo[(ulong)t * (ulong)LR + (ulong)r] = hc_silu_f(sum * inv_hc);
  } else if (inject != 0) {
    inject[(ulong)t * (ulong)HC + (ulong)(r - LR)] = sum * inv_hc;
  }
}

// ============================================================================
// T35 Prefill V2 — Dense W4_XE Symmetric BM=64 XMX Kernels (2x Weight Reuse)
// ============================================================================

// 8-SG (2x4, 64 threads/WG) BM=64, BN=128 native dpas.s8.s4 for symmetric W4_XE (g32/g128).
// Doubles M-tile weight reuse in L1/L2 (both sg_m=0 and sg_m=1 share W[nb0..nb3]) with the
// exact same 128-GRF accumulator footprint as gemm_w4_sym_i8_xmx_bn128 (0 GRF spills!).
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_w4_sym_i8_xmx_bm64_bn128(__global const uchar* __restrict__ W,
                                            __global const uint* __restrict__ A_i8,
                                            __global const float* __restrict__ A_scale,
                                            __global float* __restrict__ C,
                                            uint M, uint N, uint K_pad, uint gs_shift,
                                            float alpha, float beta) {
  __local uint As[2][2][8][64];  // 8 KiB ping-pong SLM (64 rows x K=64)
  const uint by = get_group_id(0);
  const uint bx = get_group_id(1);
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint sg_m = sg >> 2;
  const uint sg_n = sg & 3u;

  const uint m0 = by * 64u + sg_m * 32u;
  const uint n0 = bx * 128u + sg_n * 32u;
  const uint K4 = K_pad >> 2;
  const uint K32 = K_pad >> 5;
  const uint K32_even = K32 & ~1u;
  const uint num_kg = K32 >> gs_shift;
  const uint nb_cnt = (N + 7u) >> 3;

  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;
  __global const uint* p1 = (__global const uint*)W;
  __global const ushort* p2 = (__global const ushort*)(W + p1_bytes);

  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u);
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u);
  const uint nb2 = min((n0 >> 3) + 2u, nb_cnt - 1u);
  const uint nb3 = min((n0 >> 3) + 3u, nb_cnt - 1u);

  float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f), c02 = (float8)(0.0f), c03 = (float8)(0.0f);
  float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f), c12 = (float8)(0.0f), c13 = (float8)(0.0f);
  float8 c20 = (float8)(0.0f), c21 = (float8)(0.0f), c22 = (float8)(0.0f), c23 = (float8)(0.0f);
  float8 c30 = (float8)(0.0f), c31 = (float8)(0.0f), c32 = (float8)(0.0f), c33 = (float8)(0.0f);

  const uint r_base = by * 64u + sg * 8u;
  const uint m_blk = sg_m * 4u;
  for (uint kb = 0u; kb < K32_even; kb += 2u) {
    const uint cbuf = (kb >> 1) & 1u;
    const uint k4_base = kb * 8u;
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
      const uint mr = r_base + r;
      if (mr < M) {
        __global const uint* ar = A_i8 + (ulong)mr * (ulong)K4 + k4_base;
        As[cbuf][0][sg][r * 8u + lane] = ar[lane];
        As[cbuf][1][sg][r * 8u + lane] = ar[8u + lane];
      } else {
        As[cbuf][0][sg][r * 8u + lane] = 0u;
        As[cbuf][1][sg][r * 8u + lane] = 0u;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint8 w0 = intel_sub_group_block_read8(p1 + ((ulong)nb0 * (ulong)K32 + (ulong)kb) * 32ul);
    const uint8 w1 = intel_sub_group_block_read8(p1 + ((ulong)nb1 * (ulong)K32 + (ulong)kb) * 32ul);
    const uint8 w2 = intel_sub_group_block_read8(p1 + ((ulong)nb2 * (ulong)K32 + (ulong)kb) * 32ul);
    const uint8 w3 = intel_sub_group_block_read8(p1 + ((ulong)nb3 * (ulong)K32 + (ulong)kb) * 32ul);
    ushort2 sv0, sv1, sv2, sv3;
    if (gs_shift == 0u) {
      sv0 = intel_sub_group_block_read_us2(p2 + ((ulong)nb0 * (ulong)K32 + (ulong)kb) * 8ul);
      sv1 = intel_sub_group_block_read_us2(p2 + ((ulong)nb1 * (ulong)K32 + (ulong)kb) * 8ul);
      sv2 = intel_sub_group_block_read_us2(p2 + ((ulong)nb2 * (ulong)K32 + (ulong)kb) * 8ul);
      sv3 = intel_sub_group_block_read_us2(p2 + ((ulong)nb3 * (ulong)K32 + (ulong)kb) * 8ul);
    } else {
      const uint kg = kb >> gs_shift;
      const ushort s0 = p2[soa_sg8_idx(nb0, kg, num_kg, lane)];
      const ushort s1 = p2[soa_sg8_idx(nb1, kg, num_kg, lane)];
      const ushort s2 = p2[soa_sg8_idx(nb2, kg, num_kg, lane)];
      const ushort s3 = p2[soa_sg8_idx(nb3, kg, num_kg, lane)];
      sv0 = (ushort2)(s0, s0); sv1 = (ushort2)(s1, s1);
      sv2 = (ushort2)(s2, s2); sv3 = (ushort2)(s3, s3);
    }

    {
      const int4 b0 = as_int4(w0.lo ^ (uint4)(0x88888888u));
      const int4 b1 = as_int4(w1.lo ^ (uint4)(0x88888888u));
      const int4 b2 = as_int4(w2.lo ^ (uint4)(0x88888888u));
      const int4 b3 = as_int4(w3.lo ^ (uint4)(0x88888888u));
      const float sc0 = u16_to_f32(sv0.x);
      const float sc1 = u16_to_f32(sv1.x);
      const float sc2 = u16_to_f32(sv2.x);
      const float sc3 = u16_to_f32(sv3.x);
      {
        const int8 a0 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][m_blk + 0u][0]));
        c00 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a0, b0, (int8)(0))), sc0, c00);
        c01 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a0, b1, (int8)(0))), sc1, c01);
        c02 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a0, b2, (int8)(0))), sc2, c02);
        c03 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a0, b3, (int8)(0))), sc3, c03);
      }
      {
        const int8 a1 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][m_blk + 1u][0]));
        c10 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a1, b0, (int8)(0))), sc0, c10);
        c11 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a1, b1, (int8)(0))), sc1, c11);
        c12 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a1, b2, (int8)(0))), sc2, c12);
        c13 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a1, b3, (int8)(0))), sc3, c13);
      }
      {
        const int8 a2 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][m_blk + 2u][0]));
        c20 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a2, b0, (int8)(0))), sc0, c20);
        c21 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a2, b1, (int8)(0))), sc1, c21);
        c22 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a2, b2, (int8)(0))), sc2, c22);
        c23 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a2, b3, (int8)(0))), sc3, c23);
      }
      {
        const int8 a3 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][m_blk + 3u][0]));
        c30 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a3, b0, (int8)(0))), sc0, c30);
        c31 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a3, b1, (int8)(0))), sc1, c31);
        c32 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a3, b2, (int8)(0))), sc2, c32);
        c33 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a3, b3, (int8)(0))), sc3, c33);
      }
    }
    {
      const int4 b0 = as_int4(w0.hi ^ (uint4)(0x88888888u));
      const int4 b1 = as_int4(w1.hi ^ (uint4)(0x88888888u));
      const int4 b2 = as_int4(w2.hi ^ (uint4)(0x88888888u));
      const int4 b3 = as_int4(w3.hi ^ (uint4)(0x88888888u));
      const float sc0 = u16_to_f32(sv0.y);
      const float sc1 = u16_to_f32(sv1.y);
      const float sc2 = u16_to_f32(sv2.y);
      const float sc3 = u16_to_f32(sv3.y);
      {
        const int8 a0 = as_int8(intel_sub_group_block_read8(&As[cbuf][1][m_blk + 0u][0]));
        c00 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a0, b0, (int8)(0))), sc0, c00);
        c01 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a0, b1, (int8)(0))), sc1, c01);
        c02 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a0, b2, (int8)(0))), sc2, c02);
        c03 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a0, b3, (int8)(0))), sc3, c03);
      }
      {
        const int8 a1 = as_int8(intel_sub_group_block_read8(&As[cbuf][1][m_blk + 1u][0]));
        c10 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a1, b0, (int8)(0))), sc0, c10);
        c11 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a1, b1, (int8)(0))), sc1, c11);
        c12 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a1, b2, (int8)(0))), sc2, c12);
        c13 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a1, b3, (int8)(0))), sc3, c13);
      }
      {
        const int8 a2 = as_int8(intel_sub_group_block_read8(&As[cbuf][1][m_blk + 2u][0]));
        c20 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a2, b0, (int8)(0))), sc0, c20);
        c21 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a2, b1, (int8)(0))), sc1, c21);
        c22 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a2, b2, (int8)(0))), sc2, c22);
        c23 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a2, b3, (int8)(0))), sc3, c23);
      }
      {
        const int8 a3 = as_int8(intel_sub_group_block_read8(&As[cbuf][1][m_blk + 3u][0]));
        c30 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a3, b0, (int8)(0))), sc0, c30);
        c31 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a3, b1, (int8)(0))), sc1, c31);
        c32 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a3, b2, (int8)(0))), sc2, c32);
        c33 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a3, b3, (int8)(0))), sc3, c33);
      }
    }
  }
  if (K32 > K32_even) {
    const uint kb = K32_even;
    const uint cbuf = (kb >> 1) & 1u;
    const uint k4_base = kb * 8u;
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
      const uint mr = r_base + r;
      As[cbuf][0][sg][r * 8u + lane] = (mr < M) ? A_i8[(ulong)mr * (ulong)K4 + k4_base + lane] : 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint kg = kb >> gs_shift;
    const int8 a0 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][m_blk + 0u][0]));
    const int8 a1 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][m_blk + 1u][0]));
    const int8 a2 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][m_blk + 2u][0]));
    const int8 a3 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][m_blk + 3u][0]));
    const int4 b0 = load_w4_s4_k32(p1, nb0, kb, K32);
    const int4 b1 = load_w4_s4_k32(p1, nb1, kb, K32);
    const int4 b2 = load_w4_s4_k32(p1, nb2, kb, K32);
    const int4 b3 = load_w4_s4_k32(p1, nb3, kb, K32);
    const float sc0 = u16_to_f32(p2[soa_sg8_idx(nb0, kg, num_kg, lane)]);
    const float sc1 = u16_to_f32(p2[soa_sg8_idx(nb1, kg, num_kg, lane)]);
    const float sc2 = u16_to_f32(p2[soa_sg8_idx(nb2, kg, num_kg, lane)]);
    const float sc3 = u16_to_f32(p2[soa_sg8_idx(nb3, kg, num_kg, lane)]);
    c00 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a0, b0, (int8)(0))), sc0, c00);
    c01 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a0, b1, (int8)(0))), sc1, c01);
    c02 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a0, b2, (int8)(0))), sc2, c02);
    c03 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a0, b3, (int8)(0))), sc3, c03);
    c10 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a1, b0, (int8)(0))), sc0, c10);
    c11 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a1, b1, (int8)(0))), sc1, c11);
    c12 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a1, b2, (int8)(0))), sc2, c12);
    c13 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a1, b3, (int8)(0))), sc3, c13);
    c20 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a2, b0, (int8)(0))), sc0, c20);
    c21 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a2, b1, (int8)(0))), sc1, c21);
    c22 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a2, b2, (int8)(0))), sc2, c22);
    c23 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a2, b3, (int8)(0))), sc3, c23);
    c30 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a3, b0, (int8)(0))), sc0, c30);
    c31 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a3, b1, (int8)(0))), sc1, c31);
    c32 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a3, b2, (int8)(0))), sc2, c32);
    c33 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a3, b3, (int8)(0))), sc3, c33);
  }

  const float8 as0 = load_a_scale8(A_scale, m0,  0u, M);
  const float8 as1 = load_a_scale8(A_scale, m0,  8u, M);
  const float8 as2 = load_a_scale8(A_scale, m0, 16u, M);
  const float8 as3 = load_a_scale8(A_scale, m0, 24u, M);
  const uint cn = n0 + lane;
  STORE_TILE_8X8_SCALED(C, m0,  0u, cn +  0u, M, N, c00, as0, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0,  0u, cn +  8u, M, N, c01, as0, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0,  0u, cn + 16u, M, N, c02, as0, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0,  0u, cn + 24u, M, N, c03, as0, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0,  8u, cn +  0u, M, N, c10, as1, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0,  8u, cn +  8u, M, N, c11, as1, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0,  8u, cn + 16u, M, N, c12, as1, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0,  8u, cn + 24u, M, N, c13, as1, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 16u, cn +  0u, M, N, c20, as2, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 16u, cn +  8u, M, N, c21, as2, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 16u, cn + 16u, M, N, c22, as2, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 16u, cn + 24u, M, N, c23, as2, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 24u, cn +  0u, M, N, c30, as3, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 24u, cn +  8u, M, N, c31, as3, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 24u, cn + 16u, M, N, c32, as3, alpha, beta);
  STORE_TILE_8X8_SCALED(C, m0, 24u, cn + 24u, M, N, c33, as3, alpha, beta);
}

// 8-SG (2x4, 64 threads/WG) BM=64, BN=64 Split-K native dpas.s8.s4 for symmetric W4_XE.
// Software-pipelined W + coalesced block_read_us2 scales + skips dead n0 >= N subgroups
// (17.5% of hc_down_inject N=260!). Bit-exact with gemm_w4_sym_splitk_bn64 (same K order).
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_w4_sym_splitk_bm64_bn64(__global const uchar* __restrict__ W,
                                           __global const uint* __restrict__ A_i8,
                                           __global const float* __restrict__ A_scale,
                                           __global float* __restrict__ Partial,
                                           uint M, uint N, uint K_pad, uint gs_shift,
                                           uint split_k) {
  __local uint As[2][2][8][64];  // 8 KiB ping-pong SLM (64 rows x K=64)
  const uint by = get_group_id(0);
  const uint bx = get_group_id(1);
  const uint kz = get_group_id(2);
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint sg_m = sg >> 2;
  const uint sg_n = sg & 3u;

  const uint m0 = by * 64u + sg_m * 32u;
  const uint n0 = bx * 64u + sg_n * 16u;
  const uint K4 = K_pad >> 2;
  const uint K32 = K_pad >> 5;
  const uint num_kg = K32 >> gs_shift;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint kb_begin = (kz * K32) / split_k;
  const uint kb_end = ((kz + 1u) * K32) / split_k;

  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;
  __global const uint* p1 = (__global const uint*)W;
  __global const ushort* p2 = (__global const ushort*)(W + p1_bytes);

  const bool col_active = (n0 < N);
  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u);
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u);

  float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f);
  float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f);
  float8 c20 = (float8)(0.0f), c21 = (float8)(0.0f);
  float8 c30 = (float8)(0.0f), c31 = (float8)(0.0f);

  const uint r_base = by * 64u + sg * 8u;
  const uint m_blk = sg_m * 4u;

  // Software-pipeline prologue: pre-issue first W pair if active
  uint8 w0_c = (uint8)(0u), w1_c = (uint8)(0u);
  ushort2 sv0_c = (ushort2)(0), sv1_c = (ushort2)(0);
  if (col_active && (kb_begin + 2u <= kb_end)) {
    w0_c = intel_sub_group_block_read8(p1 + ((ulong)nb0 * (ulong)K32 + (ulong)kb_begin) * 32ul);
    w1_c = intel_sub_group_block_read8(p1 + ((ulong)nb1 * (ulong)K32 + (ulong)kb_begin) * 32ul);
    if (gs_shift == 0u) {
      sv0_c = intel_sub_group_block_read_us2(p2 + ((ulong)nb0 * (ulong)K32 + (ulong)kb_begin) * 8ul);
      sv1_c = intel_sub_group_block_read_us2(p2 + ((ulong)nb1 * (ulong)K32 + (ulong)kb_begin) * 8ul);
    } else {
      const uint kg0 = kb_begin >> gs_shift;
      const uint kg1 = (kb_begin + 1u) >> gs_shift;
      sv0_c = (ushort2)(p2[soa_sg8_idx(nb0, kg0, num_kg, lane)],
                        p2[soa_sg8_idx(nb0, kg1, num_kg, lane)]);
      sv1_c = (ushort2)(p2[soa_sg8_idx(nb1, kg0, num_kg, lane)],
                        p2[soa_sg8_idx(nb1, kg1, num_kg, lane)]);
    }
  }

  uint iter = 0u;
  for (uint kb = kb_begin; kb < kb_end; kb += 2u, ++iter) {
    const uint cbuf = iter & 1u;
    const uint k4_base = kb * 8u;
    const uint steps = min(2u, kb_end - kb);
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
      const uint mr = r_base + r;
      if (mr < M) {
        __global const uint* ar = A_i8 + (ulong)mr * (ulong)K4 + k4_base;
        As[cbuf][0][sg][r * 8u + lane] = ar[lane];
        As[cbuf][1][sg][r * 8u + lane] = (steps > 1u) ? ar[8u + lane] : 0u;
      } else {
        As[cbuf][0][sg][r * 8u + lane] = 0u;
        As[cbuf][1][sg][r * 8u + lane] = 0u;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (!col_active) continue;

    if (steps == 2u) {
      uint8 w0_n = (uint8)(0u), w1_n = (uint8)(0u);
      ushort2 sv0_n = (ushort2)(0), sv1_n = (ushort2)(0);
      if (kb + 4u <= kb_end) {
        const uint kbn = kb + 2u;
        w0_n = intel_sub_group_block_read8(p1 + ((ulong)nb0 * (ulong)K32 + (ulong)kbn) * 32ul);
        w1_n = intel_sub_group_block_read8(p1 + ((ulong)nb1 * (ulong)K32 + (ulong)kbn) * 32ul);
        if (gs_shift == 0u) {
          sv0_n = intel_sub_group_block_read_us2(p2 + ((ulong)nb0 * (ulong)K32 + (ulong)kbn) * 8ul);
          sv1_n = intel_sub_group_block_read_us2(p2 + ((ulong)nb1 * (ulong)K32 + (ulong)kbn) * 8ul);
        } else {
          const uint kg0 = kbn >> gs_shift;
          const uint kg1 = (kbn + 1u) >> gs_shift;
          sv0_n = (ushort2)(p2[soa_sg8_idx(nb0, kg0, num_kg, lane)],
                            p2[soa_sg8_idx(nb0, kg1, num_kg, lane)]);
          sv1_n = (ushort2)(p2[soa_sg8_idx(nb1, kg0, num_kg, lane)],
                            p2[soa_sg8_idx(nb1, kg1, num_kg, lane)]);
        }
      }
      {
        const int8 a0 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][m_blk + 0u][0]));
        const int8 a1 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][m_blk + 1u][0]));
        const int8 a2 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][m_blk + 2u][0]));
        const int8 a3 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][m_blk + 3u][0]));
        const int4 b0 = as_int4(w0_c.lo ^ (uint4)(0x88888888u));
        const int4 b1 = as_int4(w1_c.lo ^ (uint4)(0x88888888u));
        const float sc0 = u16_to_f32(sv0_c.x);
        const float sc1 = u16_to_f32(sv1_c.x);
        c00 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a0, b0, (int8)(0))), sc0, c00);
        c01 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a0, b1, (int8)(0))), sc1, c01);
        c10 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a1, b0, (int8)(0))), sc0, c10);
        c11 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a1, b1, (int8)(0))), sc1, c11);
        c20 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a2, b0, (int8)(0))), sc0, c20);
        c21 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a2, b1, (int8)(0))), sc1, c21);
        c30 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a3, b0, (int8)(0))), sc0, c30);
        c31 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a3, b1, (int8)(0))), sc1, c31);
      }
      {
        const int8 a0 = as_int8(intel_sub_group_block_read8(&As[cbuf][1][m_blk + 0u][0]));
        const int8 a1 = as_int8(intel_sub_group_block_read8(&As[cbuf][1][m_blk + 1u][0]));
        const int8 a2 = as_int8(intel_sub_group_block_read8(&As[cbuf][1][m_blk + 2u][0]));
        const int8 a3 = as_int8(intel_sub_group_block_read8(&As[cbuf][1][m_blk + 3u][0]));
        const int4 b0 = as_int4(w0_c.hi ^ (uint4)(0x88888888u));
        const int4 b1 = as_int4(w1_c.hi ^ (uint4)(0x88888888u));
        const float sc0 = u16_to_f32(sv0_c.y);
        const float sc1 = u16_to_f32(sv1_c.y);
        c00 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a0, b0, (int8)(0))), sc0, c00);
        c01 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a0, b1, (int8)(0))), sc1, c01);
        c10 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a1, b0, (int8)(0))), sc0, c10);
        c11 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a1, b1, (int8)(0))), sc1, c11);
        c20 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a2, b0, (int8)(0))), sc0, c20);
        c21 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a2, b1, (int8)(0))), sc1, c21);
        c30 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a3, b0, (int8)(0))), sc0, c30);
        c31 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a3, b1, (int8)(0))), sc1, c31);
      }
      w0_c = w0_n; w1_c = w1_n;
      sv0_c = sv0_n; sv1_c = sv1_n;
    } else {
      const uint kg = kb >> gs_shift;
      const int8 a0 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][m_blk + 0u][0]));
      const int8 a1 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][m_blk + 1u][0]));
      const int8 a2 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][m_blk + 2u][0]));
      const int8 a3 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][m_blk + 3u][0]));
      const int4 b0 = load_w4_s4_k32(p1, nb0, kb, K32);
      const int4 b1 = load_w4_s4_k32(p1, nb1, kb, K32);
      const float sc0 = u16_to_f32(p2[soa_sg8_idx(nb0, kg, num_kg, lane)]);
      const float sc1 = u16_to_f32(p2[soa_sg8_idx(nb1, kg, num_kg, lane)]);
      c00 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a0, b0, (int8)(0))), sc0, c00);
      c01 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a0, b1, (int8)(0))), sc1, c01);
      c10 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a1, b0, (int8)(0))), sc0, c10);
      c11 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a1, b1, (int8)(0))), sc1, c11);
      c20 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a2, b0, (int8)(0))), sc0, c20);
      c21 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a2, b1, (int8)(0))), sc1, c21);
      c30 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a3, b0, (int8)(0))), sc0, c30);
      c31 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(a3, b1, (int8)(0))), sc1, c31);
    }
  }

  if (!col_active) return;

  __global float* Pz = Partial + (ulong)kz * (ulong)M * (ulong)N;
  const float8 as0 = load_a_scale8(A_scale, m0,  0u, M);
  const float8 as1 = load_a_scale8(A_scale, m0,  8u, M);
  const float8 as2 = load_a_scale8(A_scale, m0, 16u, M);
  const float8 as3 = load_a_scale8(A_scale, m0, 24u, M);
  const uint cn = n0 + lane;
  STORE_SPLITK_8X8(Pz, m0,  0u, cn + 0u, M, N, c00 * as0);
  STORE_SPLITK_8X8(Pz, m0,  0u, cn + 8u, M, N, c01 * as0);
  STORE_SPLITK_8X8(Pz, m0,  8u, cn + 0u, M, N, c10 * as1);
  STORE_SPLITK_8X8(Pz, m0,  8u, cn + 8u, M, N, c11 * as1);
  STORE_SPLITK_8X8(Pz, m0, 16u, cn + 0u, M, N, c20 * as2);
  STORE_SPLITK_8X8(Pz, m0, 16u, cn + 8u, M, N, c21 * as2);
  STORE_SPLITK_8X8(Pz, m0, 24u, cn + 0u, M, N, c30 * as3);
  STORE_SPLITK_8X8(Pz, m0, 24u, cn + 8u, M, N, c31 * as3);
}

// ============================================================================
// T39: Fused Hyper-Connection `w_up` (W8_XE / Q8_0_XE, gs=32 or gs=128) +
//      FP32 Sigmoid + Multi-Stream Collapse (`ARCJET_T39_HC_FUSE_UP=1`).
//      BM=32, BD=32 (4 SIMD8 subgroups, 8 hidden cols/SG): stages A_i8[32, LR<=256]
//      into 8 KiB SLM ONCE (1 barrier total), loops s = 0..hc_count-1 over W_up
//      and x_norm[t, s, d], accumulates sum_s x_norm * sigmoid(gate_s), and writes
//      mixed_out[t, d] = (1 / hc_count) * sum_s (...) with ZERO gate_dev DRAM I/O.
// ============================================================================
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_hc_up_mix_collapse_w8_i8_xmx(__global const uchar* __restrict__ W_up,
                                                __global const uint* __restrict__ A_i8,
                                                __global const float* __restrict__ A_scale,
                                                __global const float* __restrict__ x_norm,
                                                __global float* __restrict__ mixed_out,
                                                uint M,
                                                uint hc_count,
                                                uint D,
                                                uint K_pad,
                                                uint gs_shift) {
  __local uint As[8][4][64];

  const uint by = get_group_id(0);
  const uint bx = get_group_id(1);
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();

  const uint m0 = by * 32u;
  const uint d_col0 = bx * 32u + sg * 8u;
  const uint K4 = K_pad >> 2;
  const uint K32 = K_pad >> 5;

  // Cooperatively stage the entire [BM=32, K_pad<=256] INT8 low-rank activation tile once for all streams.
  const uint r_base = m0 + sg * 8u;
  for (uint kb = 0u; kb < K32; ++kb) {
    const uint k4_base = kb * 8u;
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
      const uint mr = r_base + r;
      As[kb][sg][r * 8u + lane] = (mr < M) ? A_i8[(ulong)mr * (ulong)K4 + k4_base + lane] : 0u;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // All WG barriers are complete; out-of-range D subgroups (when D % 32 != 0, D % 8 == 0) exit safely.
  if (d_col0 >= D) return;

  const uint N_tot = hc_count * D;
  const uint nb_cnt = (N_tot + 7u) >> 3;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 256ul;
  __global const uint* B_vnni4 = (__global const uint*)W_up;
  __global const ushort* B_sc = (__global const ushort*)(W_up + p1_bytes);

  const float8 as0 = load_a_scale8(A_scale, m0,  0u, M);
  const float8 as1 = load_a_scale8(A_scale, m0,  8u, M);
  const float8 as2 = load_a_scale8(A_scale, m0, 16u, M);
  const float8 as3 = load_a_scale8(A_scale, m0, 24u, M);

  float8 mix0 = (float8)(0.0f);
  float8 mix1 = (float8)(0.0f);
  float8 mix2 = (float8)(0.0f);
  float8 mix3 = (float8)(0.0f);

  const uint col = d_col0 + lane;
  const uint num_kg = K32 >> gs_shift;
  const ulong xn_stride = (ulong)hc_count * (ulong)D;

#define HC_LOAD_XN8(roff_v, boff_v)                                            \
  (float8)(((m0 + (roff_v) + 0u) < M) ? x_norm[(ulong)(m0 + (roff_v) + 0u) * xn_stride + (boff_v)] : 0.0f, \
           ((m0 + (roff_v) + 1u) < M) ? x_norm[(ulong)(m0 + (roff_v) + 1u) * xn_stride + (boff_v)] : 0.0f, \
           ((m0 + (roff_v) + 2u) < M) ? x_norm[(ulong)(m0 + (roff_v) + 2u) * xn_stride + (boff_v)] : 0.0f, \
           ((m0 + (roff_v) + 3u) < M) ? x_norm[(ulong)(m0 + (roff_v) + 3u) * xn_stride + (boff_v)] : 0.0f, \
           ((m0 + (roff_v) + 4u) < M) ? x_norm[(ulong)(m0 + (roff_v) + 4u) * xn_stride + (boff_v)] : 0.0f, \
           ((m0 + (roff_v) + 5u) < M) ? x_norm[(ulong)(m0 + (roff_v) + 5u) * xn_stride + (boff_v)] : 0.0f, \
           ((m0 + (roff_v) + 6u) < M) ? x_norm[(ulong)(m0 + (roff_v) + 6u) * xn_stride + (boff_v)] : 0.0f, \
           ((m0 + (roff_v) + 7u) < M) ? x_norm[(ulong)(m0 + (roff_v) + 7u) * xn_stride + (boff_v)] : 0.0f)

  for (uint s = 0u; s < hc_count; ++s) {
    const uint nb = (s * D + d_col0) >> 3;
    __global const uint* Bp = B_vnni4 + (ulong)nb * (ulong)K32 * 64ul;

    float8 c0 = (float8)(0.0f);
    float8 c1 = (float8)(0.0f);
    float8 c2 = (float8)(0.0f);
    float8 c3 = (float8)(0.0f);

    if (gs_shift == 0u) {
      for (uint kb = 0u; kb < K32; ++kb) {
        const int8 a0 = as_int8(intel_sub_group_block_read8(&As[kb][0][0]));
        const int8 a1 = as_int8(intel_sub_group_block_read8(&As[kb][1][0]));
        const int8 a2 = as_int8(intel_sub_group_block_read8(&As[kb][2][0]));
        const int8 a3 = as_int8(intel_sub_group_block_read8(&As[kb][3][0]));
        const int8 b0 = as_int8(intel_sub_group_block_read8(Bp + (ulong)kb * 64ul));
        const float sc = u16_to_f32(B_sc[soa_sg8_idx(nb, kb, K32, lane)]);

        c0 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, b0, (int8)(0))), sc, c0);
        c1 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, b0, (int8)(0))), sc, c1);
        c2 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a2, b0, (int8)(0))), sc, c2);
        c3 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a3, b0, (int8)(0))), sc, c3);
      }
    } else {
      for (uint kg = 0u; kg < num_kg; ++kg) {
        int8 i0 = (int8)(0), i1 = (int8)(0), i2 = (int8)(0), i3 = (int8)(0);
        #pragma unroll
        for (uint ks = 0u; ks < 4u; ++ks) {
          const uint kb = kg * 4u + ks;
          const int8 a0 = as_int8(intel_sub_group_block_read8(&As[kb][0][0]));
          const int8 a1 = as_int8(intel_sub_group_block_read8(&As[kb][1][0]));
          const int8 a2 = as_int8(intel_sub_group_block_read8(&As[kb][2][0]));
          const int8 a3 = as_int8(intel_sub_group_block_read8(&As[kb][3][0]));
          const int8 b0 = as_int8(intel_sub_group_block_read8(Bp + (ulong)kb * 64ul));
          i0 = intel_sub_group_i8_i8_matrix_mad_k32(a0, b0, i0);
          i1 = intel_sub_group_i8_i8_matrix_mad_k32(a1, b0, i1);
          i2 = intel_sub_group_i8_i8_matrix_mad_k32(a2, b0, i2);
          i3 = intel_sub_group_i8_i8_matrix_mad_k32(a3, b0, i3);
        }
        const float sc = u16_to_f32(B_sc[soa_sg8_idx(nb, kg, num_kg, lane)]);
        c0 = fma(convert_float8(i0), sc, c0);
        c1 = fma(convert_float8(i1), sc, c1);
        c2 = fma(convert_float8(i2), sc, c2);
        c3 = fma(convert_float8(i3), sc, c3);
      }
    }

    const float8 sig0 = (float8)(1.0f) / ((float8)(1.0f) + exp(-(c0 * as0)));
    const float8 sig1 = (float8)(1.0f) / ((float8)(1.0f) + exp(-(c1 * as1)));
    const float8 sig2 = (float8)(1.0f) / ((float8)(1.0f) + exp(-(c2 * as2)));
    const float8 sig3 = (float8)(1.0f) / ((float8)(1.0f) + exp(-(c3 * as3)));

    const ulong boff = (ulong)s * (ulong)D + (ulong)col;
    const float8 xn0 = HC_LOAD_XN8( 0u, boff);
    const float8 xn1 = HC_LOAD_XN8( 8u, boff);
    const float8 xn2 = HC_LOAD_XN8(16u, boff);
    const float8 xn3 = HC_LOAD_XN8(24u, boff);

    mix0 = fma(xn0, sig0, mix0);
    mix1 = fma(xn1, sig1, mix1);
    mix2 = fma(xn2, sig2, mix2);
    mix3 = fma(xn3, sig3, mix3);
  }
#undef HC_LOAD_XN8

  const float inv_hc = 1.0f / (float)hc_count;
  STORE_TILE_8X8(mixed_out, m0,  0u, col, M, D, mix0, inv_hc, 0.0f);
  STORE_TILE_8X8(mixed_out, m0,  8u, col, M, D, mix1, inv_hc, 0.0f);
  STORE_TILE_8X8(mixed_out, m0, 16u, col, M, D, mix2, inv_hc, 0.0f);
  STORE_TILE_8X8(mixed_out, m0, 24u, col, M, D, mix3, inv_hc, 0.0f);
}

// ============================================================================
// v2.0 S1: Wide BD=64 Fused Hyper-Connection `w_up` (W8_XE / Q8_0_XE, gs=32/128)
//      + FP32 Sigmoid + Multi-Stream Collapse (4 SGs, 16 hidden cols/SG = 64B cacheline).
//      Halves WG count & A_i8 global loads, halves As SLM block_read8 traffic, and reads
//      both halves of each 64-byte x_norm/mixed_out cacheline back-to-back per subgroup.
//      Bit-exact with gemm_hc_up_mix_collapse_w8_i8_xmx; 0 GRF spills at 256-GRF.
// ============================================================================
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_hc_up_mix_collapse_w8_i8_xmx_bd64(__global const uchar* __restrict__ W_up,
                                                     __global const uint* __restrict__ A_i8,
                                                     __global const float* __restrict__ A_scale,
                                                     __global const float* __restrict__ x_norm,
                                                     __global float* __restrict__ mixed_out,
                                                     uint M,
                                                     uint hc_count,
                                                     uint D,
                                                     uint K_pad,
                                                     uint gs_shift) {
  __local uint As[8][4][64];

  const uint by = get_group_id(0);
  const uint bx = get_group_id(1);
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();

  const uint m0 = by * 32u;
  const uint d_col0 = bx * 64u + sg * 16u;
  const uint K4 = K_pad >> 2;
  const uint K32 = K_pad >> 5;

  // Cooperatively stage the entire [BM=32, K_pad<=256] INT8 low-rank activation tile once.
  const uint r_base = m0 + sg * 8u;
  for (uint kb = 0u; kb < K32; ++kb) {
    const uint k4_base = kb * 8u;
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
      const uint mr = r_base + r;
      As[kb][sg][r * 8u + lane] = (mr < M) ? A_i8[(ulong)mr * (ulong)K4 + k4_base + lane] : 0u;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  if (d_col0 >= D) return;
  const uint has_col1 = (d_col0 + 8u < D) ? 1u : 0u;

  const uint N_tot = hc_count * D;
  const uint nb_cnt = (N_tot + 7u) >> 3;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 256ul;
  __global const uint* B_vnni4 = (__global const uint*)W_up;
  __global const ushort* B_sc = (__global const ushort*)(W_up + p1_bytes);

  float8 mix00 = (float8)(0.0f), mix01 = (float8)(0.0f);
  float8 mix10 = (float8)(0.0f), mix11 = (float8)(0.0f);
  float8 mix20 = (float8)(0.0f), mix21 = (float8)(0.0f);
  float8 mix30 = (float8)(0.0f), mix31 = (float8)(0.0f);

  const uint col0 = d_col0 + lane;
  const uint col1 = d_col0 + 8u + lane;
  const uint num_kg = K32 >> gs_shift;
  const ulong xn_stride = (ulong)hc_count * (ulong)D;

  #define _HC64_LOAD_XN8(roff_v, boff_v)                                            \
    (float8)(((m0 + (roff_v) + 0u) < M) ? x_norm[(ulong)(m0 + (roff_v) + 0u) * xn_stride + (boff_v)] : 0.0f, \
             ((m0 + (roff_v) + 1u) < M) ? x_norm[(ulong)(m0 + (roff_v) + 1u) * xn_stride + (boff_v)] : 0.0f, \
             ((m0 + (roff_v) + 2u) < M) ? x_norm[(ulong)(m0 + (roff_v) + 2u) * xn_stride + (boff_v)] : 0.0f, \
             ((m0 + (roff_v) + 3u) < M) ? x_norm[(ulong)(m0 + (roff_v) + 3u) * xn_stride + (boff_v)] : 0.0f, \
             ((m0 + (roff_v) + 4u) < M) ? x_norm[(ulong)(m0 + (roff_v) + 4u) * xn_stride + (boff_v)] : 0.0f, \
             ((m0 + (roff_v) + 5u) < M) ? x_norm[(ulong)(m0 + (roff_v) + 5u) * xn_stride + (boff_v)] : 0.0f, \
             ((m0 + (roff_v) + 6u) < M) ? x_norm[(ulong)(m0 + (roff_v) + 6u) * xn_stride + (boff_v)] : 0.0f, \
             ((m0 + (roff_v) + 7u) < M) ? x_norm[(ulong)(m0 + (roff_v) + 7u) * xn_stride + (boff_v)] : 0.0f)

  #define _HC64_ACCUM_ROWBLK(roff_v, C_LO, C_HI, M_LO, M_HI)                        \
    do {                                                                            \
      const float8 _as = load_a_scale8(A_scale, m0, (roff_v), M);                   \
      const float8 _sig0 = (float8)(1.0f) / ((float8)(1.0f) + exp(-((C_LO) * _as))); \
      const float8 _xn0 = _HC64_LOAD_XN8((roff_v), boff0);                          \
      (M_LO) = fma(_xn0, _sig0, (M_LO));                                            \
      if (has_col1 != 0u) {                                                         \
        const float8 _sig1 = (float8)(1.0f) / ((float8)(1.0f) + exp(-((C_HI) * _as))); \
        const float8 _xn1 = _HC64_LOAD_XN8((roff_v), boff1);                        \
        (M_HI) = fma(_xn1, _sig1, (M_HI));                                          \
      }                                                                             \
    } while (0)

  for (uint s = 0u; s < hc_count; ++s) {
    const uint nb0 = (s * D + d_col0) >> 3;
    const uint nb1 = (has_col1 != 0u) ? ((s * D + d_col0 + 8u) >> 3) : nb0;
    __global const uint* Bp0 = B_vnni4 + (ulong)nb0 * (ulong)K32 * 64ul;
    __global const uint* Bp1 = B_vnni4 + (ulong)nb1 * (ulong)K32 * 64ul;

    float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f);
    float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f);
    float8 c20 = (float8)(0.0f), c21 = (float8)(0.0f);
    float8 c30 = (float8)(0.0f), c31 = (float8)(0.0f);

    if (gs_shift == 0u) {
      for (uint kb = 0u; kb < K32; ++kb) {
        const ulong boff = (ulong)kb * 64ul;
        const int8 b0 = as_int8(intel_sub_group_block_read8(Bp0 + boff));
        const float sc0 = u16_to_f32(B_sc[soa_sg8_idx(nb0, kb, K32, lane)]);
        const int8 b1 = (has_col1 != 0u) ? as_int8(intel_sub_group_block_read8(Bp1 + boff)) : (int8)(0);
        const float sc1 = (has_col1 != 0u) ? u16_to_f32(B_sc[soa_sg8_idx(nb1, kb, K32, lane)]) : 0.0f;
        {
          const int8 a0 = as_int8(intel_sub_group_block_read8(&As[kb][0][0]));
          c00 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, b0, (int8)(0))), sc0, c00);
          if (has_col1 != 0u) c01 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, b1, (int8)(0))), sc1, c01);
        }
        {
          const int8 a1 = as_int8(intel_sub_group_block_read8(&As[kb][1][0]));
          c10 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, b0, (int8)(0))), sc0, c10);
          if (has_col1 != 0u) c11 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, b1, (int8)(0))), sc1, c11);
        }
        {
          const int8 a2 = as_int8(intel_sub_group_block_read8(&As[kb][2][0]));
          c20 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a2, b0, (int8)(0))), sc0, c20);
          if (has_col1 != 0u) c21 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a2, b1, (int8)(0))), sc1, c21);
        }
        {
          const int8 a3 = as_int8(intel_sub_group_block_read8(&As[kb][3][0]));
          c30 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a3, b0, (int8)(0))), sc0, c30);
          if (has_col1 != 0u) c31 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a3, b1, (int8)(0))), sc1, c31);
        }
      }
    } else {
      for (uint kg = 0u; kg < num_kg; ++kg) {
        {
          int8 i0 = (int8)(0), i1 = (int8)(0), i2 = (int8)(0), i3 = (int8)(0);
          #pragma unroll
          for (uint ks = 0u; ks < 4u; ++ks) {
            const uint kb = kg * 4u + ks;
            const int8 b0 = as_int8(intel_sub_group_block_read8(Bp0 + (ulong)kb * 64ul));
            i0 = intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[kb][0][0])), b0, i0);
            i1 = intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[kb][1][0])), b0, i1);
            i2 = intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[kb][2][0])), b0, i2);
            i3 = intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[kb][3][0])), b0, i3);
          }
          const float sc0 = u16_to_f32(B_sc[soa_sg8_idx(nb0, kg, num_kg, lane)]);
          c00 = fma(convert_float8(i0), sc0, c00);
          c10 = fma(convert_float8(i1), sc0, c10);
          c20 = fma(convert_float8(i2), sc0, c20);
          c30 = fma(convert_float8(i3), sc0, c30);
        }
        if (has_col1 != 0u) {
          int8 i0 = (int8)(0), i1 = (int8)(0), i2 = (int8)(0), i3 = (int8)(0);
          #pragma unroll
          for (uint ks = 0u; ks < 4u; ++ks) {
            const uint kb = kg * 4u + ks;
            const int8 b1 = as_int8(intel_sub_group_block_read8(Bp1 + (ulong)kb * 64ul));
            i0 = intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[kb][0][0])), b1, i0);
            i1 = intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[kb][1][0])), b1, i1);
            i2 = intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[kb][2][0])), b1, i2);
            i3 = intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[kb][3][0])), b1, i3);
          }
          const float sc1 = u16_to_f32(B_sc[soa_sg8_idx(nb1, kg, num_kg, lane)]);
          c01 = fma(convert_float8(i0), sc1, c01);
          c11 = fma(convert_float8(i1), sc1, c11);
          c21 = fma(convert_float8(i2), sc1, c21);
          c31 = fma(convert_float8(i3), sc1, c31);
        }
      }
    }

    const ulong boff0 = (ulong)s * (ulong)D + (ulong)col0;
    const ulong boff1 = (ulong)s * (ulong)D + (ulong)col1;
    _HC64_ACCUM_ROWBLK( 0u, c00, c01, mix00, mix01);
    _HC64_ACCUM_ROWBLK( 8u, c10, c11, mix10, mix11);
    _HC64_ACCUM_ROWBLK(16u, c20, c21, mix20, mix21);
    _HC64_ACCUM_ROWBLK(24u, c30, c31, mix30, mix31);
  }
  #undef _HC64_ACCUM_ROWBLK
  #undef _HC64_LOAD_XN8

  const float inv_hc = 1.0f / (float)hc_count;
  STORE_TILE_8X8(mixed_out, m0,  0u, col0, M, D, mix00, inv_hc, 0.0f);
  STORE_TILE_8X8(mixed_out, m0,  8u, col0, M, D, mix10, inv_hc, 0.0f);
  STORE_TILE_8X8(mixed_out, m0, 16u, col0, M, D, mix20, inv_hc, 0.0f);
  STORE_TILE_8X8(mixed_out, m0, 24u, col0, M, D, mix30, inv_hc, 0.0f);
  if (has_col1 != 0u) {
    STORE_TILE_8X8(mixed_out, m0,  0u, col1, M, D, mix01, inv_hc, 0.0f);
    STORE_TILE_8X8(mixed_out, m0,  8u, col1, M, D, mix11, inv_hc, 0.0f);
    STORE_TILE_8X8(mixed_out, m0, 16u, col1, M, D, mix21, inv_hc, 0.0f);
    STORE_TILE_8X8(mixed_out, m0, 24u, col1, M, D, mix31, inv_hc, 0.0f);
  }
}


// ============================================================================
// 9. ARCJet v1.4 T49 — Swizzled W4A16 / W8A16 XMX Dense/HC GEMM + FP16 Router Split-K
//    - Pre-multiplies gs=32/128 FP16 weight scales into B_f16 registers ONCE per K=32 tile
//      and accumulates directly in FP32 via dpas.8x8x16 (zero per-K=32 convert_float8+fma!).
//    - 2D Workgroup Swizzling (GROUP_M=8) maximizes L3 reuse of B across consecutive M-tiles.
//    - 100% 1D coalesced / intel_sub_group_block_read{4,8} loads (arl-h has no lsc_load_2d).
// ============================================================================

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

inline void dequant_w8_xe_k32(__global const uchar* W, uint nb, uint kb, uint nb_cnt, uint K32,
                              uint num_kg, uint gs, uint lane,
                              int8* b_lo, int8* b_hi) {
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 256ul;
  __global const uint* p1 = (__global const uint*)W;
  __global const ushort* p2 = (__global const ushort*)(W + p1_bytes);
  const uint kg = (kb * 32u) / gs;
  const half sc = as_half(p2[soa_sg8_idx(nb, kg, num_kg, lane)]);
  const ulong base = ((ulong)nb * (ulong)K32 + (ulong)kb) * 64ul;
  const uint8 w8 = intel_sub_group_block_read8(p1 + base);
  *b_lo = (int8)(unpack_u32_i8_scale_f16(w8.s0, w8.s1, sc),
                 unpack_u32_i8_scale_f16(w8.s2, w8.s3, sc));
  *b_hi = (int8)(unpack_u32_i8_scale_f16(w8.s4, w8.s5, sc),
                 unpack_u32_i8_scale_f16(w8.s6, w8.s7, sc));
}

// --- 9a. W4A16 Swizzled BM=32, BN=64 (4 SGs, 32x16/SG) ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_w4a16_xmx_bm32_bn64(__global const uchar* __restrict__ W,
                                       __global const uint* __restrict__ A_f16,
                                       __global float* __restrict__ C,
                                       uint M, uint N, uint K_pad,
                                       uint gs, uint has_zp,
                                       float alpha, float beta) {
  __local uint As[2][4][64];
  const uint num_m = (M + 31u) >> 5;
  const uint num_n = (N + 63u) >> 6;
  const uint wg_lin = get_group_id(1) * get_num_groups(0) + get_group_id(0);
  if (wg_lin >= num_m * num_n) return;
  const uint group_id = wg_lin / (8u * num_n);
  const uint first_m = group_id * 8u;
  const uint grp_m = min(8u, num_m - first_m);
  const uint rem = wg_lin - group_id * (8u * num_n);
  const uint by = first_m + (rem % grp_m);
  const uint bx = rem / grp_m;

  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint m0 = by * 32u;
  const uint n0 = bx * 64u + sg * 16u;
  const uint K2 = K_pad >> 1;
  const uint K32 = K_pad >> 5;
  const uint num_kg = K_pad / gs;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u);
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u);

  float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f);
  float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f);
  float8 c20 = (float8)(0.0f), c21 = (float8)(0.0f);
  float8 c30 = (float8)(0.0f), c31 = (float8)(0.0f);

  const uint r_base = m0 + sg * 8u;
  for (uint kb = 0u; kb < K32; ++kb) {
    const uint k2_base = kb * 16u;
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
      const uint mr = r_base + r;
      if (mr < M) {
        __global const uint* ar = A_f16 + (ulong)mr * (ulong)K2 + k2_base;
        As[0][sg][r * 8u + lane] = ar[lane];
        As[1][sg][r * 8u + lane] = ar[8u + lane];
      } else {
        As[0][sg][r * 8u + lane] = 0u;
        As[1][sg][r * 8u + lane] = 0u;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int8 a0_lo = as_int8(intel_sub_group_block_read8(&As[0][0][0]));
    const int8 a1_lo = as_int8(intel_sub_group_block_read8(&As[0][1][0]));
    const int8 a2_lo = as_int8(intel_sub_group_block_read8(&As[0][2][0]));
    const int8 a3_lo = as_int8(intel_sub_group_block_read8(&As[0][3][0]));
    int8 b0_lo, b0_hi, b1_lo, b1_hi;
    dequant_w4_xe_k32(W, nb0, kb, nb_cnt, K32, num_kg, gs, has_zp, lane, &b0_lo, &b0_hi);
    dequant_w4_xe_k32(W, nb1, kb, nb_cnt, K32, num_kg, gs, has_zp, lane, &b1_lo, &b1_hi);

    c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0_lo, b0_lo, c00);
    c01 = intel_sub_group_f16_f16_matrix_mad_k16(a0_lo, b1_lo, c01);
    c10 = intel_sub_group_f16_f16_matrix_mad_k16(a1_lo, b0_lo, c10);
    c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1_lo, b1_lo, c11);
    c20 = intel_sub_group_f16_f16_matrix_mad_k16(a2_lo, b0_lo, c20);
    c21 = intel_sub_group_f16_f16_matrix_mad_k16(a2_lo, b1_lo, c21);
    c30 = intel_sub_group_f16_f16_matrix_mad_k16(a3_lo, b0_lo, c30);
    c31 = intel_sub_group_f16_f16_matrix_mad_k16(a3_lo, b1_lo, c31);

    const int8 a0_hi = as_int8(intel_sub_group_block_read8(&As[1][0][0]));
    const int8 a1_hi = as_int8(intel_sub_group_block_read8(&As[1][1][0]));
    const int8 a2_hi = as_int8(intel_sub_group_block_read8(&As[1][2][0]));
    const int8 a3_hi = as_int8(intel_sub_group_block_read8(&As[1][3][0]));
    c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0_hi, b0_hi, c00);
    c01 = intel_sub_group_f16_f16_matrix_mad_k16(a0_hi, b1_hi, c01);
    c10 = intel_sub_group_f16_f16_matrix_mad_k16(a1_hi, b0_hi, c10);
    c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1_hi, b1_hi, c11);
    c20 = intel_sub_group_f16_f16_matrix_mad_k16(a2_hi, b0_hi, c20);
    c21 = intel_sub_group_f16_f16_matrix_mad_k16(a2_hi, b1_hi, c21);
    c30 = intel_sub_group_f16_f16_matrix_mad_k16(a3_hi, b0_hi, c30);
    c31 = intel_sub_group_f16_f16_matrix_mad_k16(a3_hi, b1_hi, c31);
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  const uint cn = n0 + lane;
  STORE_TILE_8X8(C, m0,  0u, cn + 0u, M, N, c00, alpha, beta);
  STORE_TILE_8X8(C, m0,  0u, cn + 8u, M, N, c01, alpha, beta);
  STORE_TILE_8X8(C, m0,  8u, cn + 0u, M, N, c10, alpha, beta);
  STORE_TILE_8X8(C, m0,  8u, cn + 8u, M, N, c11, alpha, beta);
  STORE_TILE_8X8(C, m0, 16u, cn + 0u, M, N, c20, alpha, beta);
  STORE_TILE_8X8(C, m0, 16u, cn + 8u, M, N, c21, alpha, beta);
  STORE_TILE_8X8(C, m0, 24u, cn + 0u, M, N, c30, alpha, beta);
  STORE_TILE_8X8(C, m0, 24u, cn + 8u, M, N, c31, alpha, beta);
}

// --- 9b. W4A16 Swizzled BM=64, BN=128 (8 SGs: 2 M x 4 N, 32x32/SG, 0 spills in 256-GRF) ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_w4a16_xmx_bm64_bn128(__global const uchar* __restrict__ W,
                                        __global const uint* __restrict__ A_f16,
                                        __global float* __restrict__ C,
                                        uint M, uint N, uint K_pad,
                                        uint gs, uint has_zp,
                                        float alpha, float beta) {
  __local uint As[2][8][64];
  const uint num_m = (M + 63u) >> 6;
  const uint num_n = (N + 127u) >> 7;
  const uint wg_lin = get_group_id(1) * get_num_groups(0) + get_group_id(0);
  if (wg_lin >= num_m * num_n) return;
  const uint group_id = wg_lin / (8u * num_n);
  const uint first_m = group_id * 8u;
  const uint grp_m = min(8u, num_m - first_m);
  const uint rem = wg_lin - group_id * (8u * num_n);
  const uint by = first_m + (rem % grp_m);
  const uint bx = rem / grp_m;

  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint sg_m = sg >> 2;
  const uint sg_n = sg & 3u;
  const uint m0_wg = by * 64u;
  const uint m0 = m0_wg + sg_m * 32u;
  const uint n0 = bx * 128u + sg_n * 32u;
  const uint K2 = K_pad >> 1;
  const uint K32 = K_pad >> 5;
  const uint num_kg = K_pad / gs;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u);
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u);
  const uint nb2 = min((n0 >> 3) + 2u, nb_cnt - 1u);
  const uint nb3 = min((n0 >> 3) + 3u, nb_cnt - 1u);

  float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f), c02 = (float8)(0.0f), c03 = (float8)(0.0f);
  float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f), c12 = (float8)(0.0f), c13 = (float8)(0.0f);
  float8 c20 = (float8)(0.0f), c21 = (float8)(0.0f), c22 = (float8)(0.0f), c23 = (float8)(0.0f);
  float8 c30 = (float8)(0.0f), c31 = (float8)(0.0f), c32 = (float8)(0.0f), c33 = (float8)(0.0f);

  const uint r_base = m0_wg + sg * 8u;
  const uint as_m_base = sg_m * 4u;
  for (uint kb = 0u; kb < K32; ++kb) {
    const uint k2_base = kb * 16u;
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
      const uint mr = r_base + r;
      if (mr < M) {
        __global const uint* ar = A_f16 + (ulong)mr * (ulong)K2 + k2_base;
        As[0][sg][r * 8u + lane] = ar[lane];
        As[1][sg][r * 8u + lane] = ar[8u + lane];
      } else {
        As[0][sg][r * 8u + lane] = 0u;
        As[1][sg][r * 8u + lane] = 0u;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int8 a0_lo = as_int8(intel_sub_group_block_read8(&As[0][as_m_base + 0u][0]));
    const int8 a1_lo = as_int8(intel_sub_group_block_read8(&As[0][as_m_base + 1u][0]));
    const int8 a2_lo = as_int8(intel_sub_group_block_read8(&As[0][as_m_base + 2u][0]));
    const int8 a3_lo = as_int8(intel_sub_group_block_read8(&As[0][as_m_base + 3u][0]));
    const int8 a0_hi = as_int8(intel_sub_group_block_read8(&As[1][as_m_base + 0u][0]));
    const int8 a1_hi = as_int8(intel_sub_group_block_read8(&As[1][as_m_base + 1u][0]));
    const int8 a2_hi = as_int8(intel_sub_group_block_read8(&As[1][as_m_base + 2u][0]));
    const int8 a3_hi = as_int8(intel_sub_group_block_read8(&As[1][as_m_base + 3u][0]));

    int8 blo, bhi;
    dequant_w4_xe_k32(W, nb0, kb, nb_cnt, K32, num_kg, gs, has_zp, lane, &blo, &bhi);
    c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0_lo, blo, c00);
    c10 = intel_sub_group_f16_f16_matrix_mad_k16(a1_lo, blo, c10);
    c20 = intel_sub_group_f16_f16_matrix_mad_k16(a2_lo, blo, c20);
    c30 = intel_sub_group_f16_f16_matrix_mad_k16(a3_lo, blo, c30);
    c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0_hi, bhi, c00);
    c10 = intel_sub_group_f16_f16_matrix_mad_k16(a1_hi, bhi, c10);
    c20 = intel_sub_group_f16_f16_matrix_mad_k16(a2_hi, bhi, c20);
    c30 = intel_sub_group_f16_f16_matrix_mad_k16(a3_hi, bhi, c30);

    dequant_w4_xe_k32(W, nb1, kb, nb_cnt, K32, num_kg, gs, has_zp, lane, &blo, &bhi);
    c01 = intel_sub_group_f16_f16_matrix_mad_k16(a0_lo, blo, c01);
    c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1_lo, blo, c11);
    c21 = intel_sub_group_f16_f16_matrix_mad_k16(a2_lo, blo, c21);
    c31 = intel_sub_group_f16_f16_matrix_mad_k16(a3_lo, blo, c31);
    c01 = intel_sub_group_f16_f16_matrix_mad_k16(a0_hi, bhi, c01);
    c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1_hi, bhi, c11);
    c21 = intel_sub_group_f16_f16_matrix_mad_k16(a2_hi, bhi, c21);
    c31 = intel_sub_group_f16_f16_matrix_mad_k16(a3_hi, bhi, c31);

    dequant_w4_xe_k32(W, nb2, kb, nb_cnt, K32, num_kg, gs, has_zp, lane, &blo, &bhi);
    c02 = intel_sub_group_f16_f16_matrix_mad_k16(a0_lo, blo, c02);
    c12 = intel_sub_group_f16_f16_matrix_mad_k16(a1_lo, blo, c12);
    c22 = intel_sub_group_f16_f16_matrix_mad_k16(a2_lo, blo, c22);
    c32 = intel_sub_group_f16_f16_matrix_mad_k16(a3_lo, blo, c32);
    c02 = intel_sub_group_f16_f16_matrix_mad_k16(a0_hi, bhi, c02);
    c12 = intel_sub_group_f16_f16_matrix_mad_k16(a1_hi, bhi, c12);
    c22 = intel_sub_group_f16_f16_matrix_mad_k16(a2_hi, bhi, c22);
    c32 = intel_sub_group_f16_f16_matrix_mad_k16(a3_hi, bhi, c32);

    dequant_w4_xe_k32(W, nb3, kb, nb_cnt, K32, num_kg, gs, has_zp, lane, &blo, &bhi);
    c03 = intel_sub_group_f16_f16_matrix_mad_k16(a0_lo, blo, c03);
    c13 = intel_sub_group_f16_f16_matrix_mad_k16(a1_lo, blo, c13);
    c23 = intel_sub_group_f16_f16_matrix_mad_k16(a2_lo, blo, c23);
    c33 = intel_sub_group_f16_f16_matrix_mad_k16(a3_lo, blo, c33);
    c03 = intel_sub_group_f16_f16_matrix_mad_k16(a0_hi, bhi, c03);
    c13 = intel_sub_group_f16_f16_matrix_mad_k16(a1_hi, bhi, c13);
    c23 = intel_sub_group_f16_f16_matrix_mad_k16(a2_hi, bhi, c23);
    c33 = intel_sub_group_f16_f16_matrix_mad_k16(a3_hi, bhi, c33);
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  const uint cn = n0 + lane;
  STORE_TILE_8X8(C, m0,  0u, cn +  0u, M, N, c00, alpha, beta);
  STORE_TILE_8X8(C, m0,  0u, cn +  8u, M, N, c01, alpha, beta);
  STORE_TILE_8X8(C, m0,  0u, cn + 16u, M, N, c02, alpha, beta);
  STORE_TILE_8X8(C, m0,  0u, cn + 24u, M, N, c03, alpha, beta);
  STORE_TILE_8X8(C, m0,  8u, cn +  0u, M, N, c10, alpha, beta);
  STORE_TILE_8X8(C, m0,  8u, cn +  8u, M, N, c11, alpha, beta);
  STORE_TILE_8X8(C, m0,  8u, cn + 16u, M, N, c12, alpha, beta);
  STORE_TILE_8X8(C, m0,  8u, cn + 24u, M, N, c13, alpha, beta);
  STORE_TILE_8X8(C, m0, 16u, cn +  0u, M, N, c20, alpha, beta);
  STORE_TILE_8X8(C, m0, 16u, cn +  8u, M, N, c21, alpha, beta);
  STORE_TILE_8X8(C, m0, 16u, cn + 16u, M, N, c22, alpha, beta);
  STORE_TILE_8X8(C, m0, 16u, cn + 24u, M, N, c23, alpha, beta);
  STORE_TILE_8X8(C, m0, 24u, cn +  0u, M, N, c30, alpha, beta);
  STORE_TILE_8X8(C, m0, 24u, cn +  8u, M, N, c31, alpha, beta);
  STORE_TILE_8X8(C, m0, 24u, cn + 16u, M, N, c32, alpha, beta);
  STORE_TILE_8X8(C, m0, 24u, cn + 24u, M, N, c33, alpha, beta);
}

// --- 9c. W4A16 Swizzled BM=128, BN=128 (16 SGs: 4 M x 4 N, 32x32/SG, 8 KiB SLM, 0 spills!) ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_w4a16_xmx_bm128_bn128(__global const uchar* __restrict__ W,
                                         __global const uint* __restrict__ A_f16,
                                         __global float* __restrict__ C,
                                         uint M, uint N, uint K_pad,
                                         uint gs, uint has_zp,
                                         float alpha, float beta) {
  __local uint As[2][16][64];
  const uint num_m = (M + 127u) >> 7;
  const uint num_n = (N + 127u) >> 7;
  const uint wg_lin = get_group_id(1) * get_num_groups(0) + get_group_id(0);
  if (wg_lin >= num_m * num_n) return;
  const uint group_id = wg_lin / (8u * num_n);
  const uint first_m = group_id * 8u;
  const uint grp_m = min(8u, num_m - first_m);
  const uint rem = wg_lin - group_id * (8u * num_n);
  const uint by = first_m + (rem % grp_m);
  const uint bx = rem / grp_m;

  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint sg_m = sg >> 2;  // 0..3
  const uint sg_n = sg & 3u;  // 0..3
  const uint m0_wg = by * 128u;
  const uint m0 = m0_wg + sg_m * 32u;
  const uint n0 = bx * 128u + sg_n * 32u;
  const uint K2 = K_pad >> 1;
  const uint K32 = K_pad >> 5;
  const uint num_kg = K_pad / gs;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u);
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u);
  const uint nb2 = min((n0 >> 3) + 2u, nb_cnt - 1u);
  const uint nb3 = min((n0 >> 3) + 3u, nb_cnt - 1u);

  float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f), c02 = (float8)(0.0f), c03 = (float8)(0.0f);
  float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f), c12 = (float8)(0.0f), c13 = (float8)(0.0f);
  float8 c20 = (float8)(0.0f), c21 = (float8)(0.0f), c22 = (float8)(0.0f), c23 = (float8)(0.0f);
  float8 c30 = (float8)(0.0f), c31 = (float8)(0.0f), c32 = (float8)(0.0f), c33 = (float8)(0.0f);

  const uint r_base = m0_wg + sg * 8u;
  const uint as_m_base = sg_m * 4u;
  for (uint kb = 0u; kb < K32; ++kb) {
    const uint k2_base = kb * 16u;
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
      const uint mr = r_base + r;
      if (mr < M) {
        __global const uint* ar = A_f16 + (ulong)mr * (ulong)K2 + k2_base;
        As[0][sg][r * 8u + lane] = ar[lane];
        As[1][sg][r * 8u + lane] = ar[8u + lane];
      } else {
        As[0][sg][r * 8u + lane] = 0u;
        As[1][sg][r * 8u + lane] = 0u;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int8 a0_lo = as_int8(intel_sub_group_block_read8(&As[0][as_m_base + 0u][0]));
    const int8 a1_lo = as_int8(intel_sub_group_block_read8(&As[0][as_m_base + 1u][0]));
    const int8 a2_lo = as_int8(intel_sub_group_block_read8(&As[0][as_m_base + 2u][0]));
    const int8 a3_lo = as_int8(intel_sub_group_block_read8(&As[0][as_m_base + 3u][0]));
    int8 blo, bhi;
    // Dequantize one nb at a time (lo+hi), loading a*_hi right before hi dpas to keep peak GRFs ~200
    dequant_w4_xe_k32(W, nb0, kb, nb_cnt, K32, num_kg, gs, has_zp, lane, &blo, &bhi);
    c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0_lo, blo, c00);
    c10 = intel_sub_group_f16_f16_matrix_mad_k16(a1_lo, blo, c10);
    c20 = intel_sub_group_f16_f16_matrix_mad_k16(a2_lo, blo, c20);
    c30 = intel_sub_group_f16_f16_matrix_mad_k16(a3_lo, blo, c30);
    const int8 a0_hi = as_int8(intel_sub_group_block_read8(&As[1][as_m_base + 0u][0]));
    const int8 a1_hi = as_int8(intel_sub_group_block_read8(&As[1][as_m_base + 1u][0]));
    const int8 a2_hi = as_int8(intel_sub_group_block_read8(&As[1][as_m_base + 2u][0]));
    const int8 a3_hi = as_int8(intel_sub_group_block_read8(&As[1][as_m_base + 3u][0]));
    c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0_hi, bhi, c00);
    c10 = intel_sub_group_f16_f16_matrix_mad_k16(a1_hi, bhi, c10);
    c20 = intel_sub_group_f16_f16_matrix_mad_k16(a2_hi, bhi, c20);
    c30 = intel_sub_group_f16_f16_matrix_mad_k16(a3_hi, bhi, c30);

    dequant_w4_xe_k32(W, nb1, kb, nb_cnt, K32, num_kg, gs, has_zp, lane, &blo, &bhi);
    c01 = intel_sub_group_f16_f16_matrix_mad_k16(a0_lo, blo, c01);
    c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1_lo, blo, c11);
    c21 = intel_sub_group_f16_f16_matrix_mad_k16(a2_lo, blo, c21);
    c31 = intel_sub_group_f16_f16_matrix_mad_k16(a3_lo, blo, c31);
    c01 = intel_sub_group_f16_f16_matrix_mad_k16(a0_hi, bhi, c01);
    c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1_hi, bhi, c11);
    c21 = intel_sub_group_f16_f16_matrix_mad_k16(a2_hi, bhi, c21);
    c31 = intel_sub_group_f16_f16_matrix_mad_k16(a3_hi, bhi, c31);

    dequant_w4_xe_k32(W, nb2, kb, nb_cnt, K32, num_kg, gs, has_zp, lane, &blo, &bhi);
    c02 = intel_sub_group_f16_f16_matrix_mad_k16(a0_lo, blo, c02);
    c12 = intel_sub_group_f16_f16_matrix_mad_k16(a1_lo, blo, c12);
    c22 = intel_sub_group_f16_f16_matrix_mad_k16(a2_lo, blo, c22);
    c32 = intel_sub_group_f16_f16_matrix_mad_k16(a3_lo, blo, c32);
    c02 = intel_sub_group_f16_f16_matrix_mad_k16(a0_hi, bhi, c02);
    c12 = intel_sub_group_f16_f16_matrix_mad_k16(a1_hi, bhi, c12);
    c22 = intel_sub_group_f16_f16_matrix_mad_k16(a2_hi, bhi, c22);
    c32 = intel_sub_group_f16_f16_matrix_mad_k16(a3_hi, bhi, c32);

    dequant_w4_xe_k32(W, nb3, kb, nb_cnt, K32, num_kg, gs, has_zp, lane, &blo, &bhi);
    c03 = intel_sub_group_f16_f16_matrix_mad_k16(a0_lo, blo, c03);
    c13 = intel_sub_group_f16_f16_matrix_mad_k16(a1_lo, blo, c13);
    c23 = intel_sub_group_f16_f16_matrix_mad_k16(a2_lo, blo, c23);
    c33 = intel_sub_group_f16_f16_matrix_mad_k16(a3_lo, blo, c33);
    c03 = intel_sub_group_f16_f16_matrix_mad_k16(a0_hi, bhi, c03);
    c13 = intel_sub_group_f16_f16_matrix_mad_k16(a1_hi, bhi, c13);
    c23 = intel_sub_group_f16_f16_matrix_mad_k16(a2_hi, bhi, c23);
    c33 = intel_sub_group_f16_f16_matrix_mad_k16(a3_hi, bhi, c33);
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  const uint cn = n0 + lane;
  STORE_TILE_8X8(C, m0,  0u, cn +  0u, M, N, c00, alpha, beta);
  STORE_TILE_8X8(C, m0,  0u, cn +  8u, M, N, c01, alpha, beta);
  STORE_TILE_8X8(C, m0,  0u, cn + 16u, M, N, c02, alpha, beta);
  STORE_TILE_8X8(C, m0,  0u, cn + 24u, M, N, c03, alpha, beta);
  STORE_TILE_8X8(C, m0,  8u, cn +  0u, M, N, c10, alpha, beta);
  STORE_TILE_8X8(C, m0,  8u, cn +  8u, M, N, c11, alpha, beta);
  STORE_TILE_8X8(C, m0,  8u, cn + 16u, M, N, c12, alpha, beta);
  STORE_TILE_8X8(C, m0,  8u, cn + 24u, M, N, c13, alpha, beta);
  STORE_TILE_8X8(C, m0, 16u, cn +  0u, M, N, c20, alpha, beta);
  STORE_TILE_8X8(C, m0, 16u, cn +  8u, M, N, c21, alpha, beta);
  STORE_TILE_8X8(C, m0, 16u, cn + 16u, M, N, c22, alpha, beta);
  STORE_TILE_8X8(C, m0, 16u, cn + 24u, M, N, c23, alpha, beta);
  STORE_TILE_8X8(C, m0, 24u, cn +  0u, M, N, c30, alpha, beta);
  STORE_TILE_8X8(C, m0, 24u, cn +  8u, M, N, c31, alpha, beta);
  STORE_TILE_8X8(C, m0, 24u, cn + 16u, M, N, c32, alpha, beta);
  STORE_TILE_8X8(C, m0, 24u, cn + 24u, M, N, c33, alpha, beta);
}

// --- 9d. W8A16 Swizzled BM=32/64/128 XMX ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_w8a16_xmx_bm32_bn64(__global const uchar* __restrict__ W,
                                       __global const uint* __restrict__ A_f16,
                                       __global float* __restrict__ C,
                                       uint M, uint N, uint K_pad,
                                       uint gs, float alpha, float beta) {
  __local uint As[2][4][64];
  const uint num_m = (M + 31u) >> 5;
  const uint num_n = (N + 63u) >> 6;
  const uint wg_lin = get_group_id(1) * get_num_groups(0) + get_group_id(0);
  if (wg_lin >= num_m * num_n) return;
  const uint group_id = wg_lin / (8u * num_n);
  const uint first_m = group_id * 8u;
  const uint grp_m = min(8u, num_m - first_m);
  const uint rem = wg_lin - group_id * (8u * num_n);
  const uint by = first_m + (rem % grp_m);
  const uint bx = rem / grp_m;

  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint m0 = by * 32u;
  const uint n0 = bx * 64u + sg * 16u;
  const uint K2 = K_pad >> 1;
  const uint K32 = K_pad >> 5;
  const uint num_kg = K_pad / gs;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u);
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u);

  float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f);
  float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f);
  float8 c20 = (float8)(0.0f), c21 = (float8)(0.0f);
  float8 c30 = (float8)(0.0f), c31 = (float8)(0.0f);

  const uint r_base = m0 + sg * 8u;
  for (uint kb = 0u; kb < K32; ++kb) {
    const uint k2_base = kb * 16u;
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
      const uint mr = r_base + r;
      if (mr < M) {
        __global const uint* ar = A_f16 + (ulong)mr * (ulong)K2 + k2_base;
        As[0][sg][r * 8u + lane] = ar[lane];
        As[1][sg][r * 8u + lane] = ar[8u + lane];
      } else {
        As[0][sg][r * 8u + lane] = 0u;
        As[1][sg][r * 8u + lane] = 0u;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int8 a0_lo = as_int8(intel_sub_group_block_read8(&As[0][0][0]));
    const int8 a1_lo = as_int8(intel_sub_group_block_read8(&As[0][1][0]));
    const int8 a2_lo = as_int8(intel_sub_group_block_read8(&As[0][2][0]));
    const int8 a3_lo = as_int8(intel_sub_group_block_read8(&As[0][3][0]));
    int8 b0_lo, b0_hi, b1_lo, b1_hi;
    dequant_w8_xe_k32(W, nb0, kb, nb_cnt, K32, num_kg, gs, lane, &b0_lo, &b0_hi);
    dequant_w8_xe_k32(W, nb1, kb, nb_cnt, K32, num_kg, gs, lane, &b1_lo, &b1_hi);
    c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0_lo, b0_lo, c00);
    c01 = intel_sub_group_f16_f16_matrix_mad_k16(a0_lo, b1_lo, c01);
    c10 = intel_sub_group_f16_f16_matrix_mad_k16(a1_lo, b0_lo, c10);
    c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1_lo, b1_lo, c11);
    c20 = intel_sub_group_f16_f16_matrix_mad_k16(a2_lo, b0_lo, c20);
    c21 = intel_sub_group_f16_f16_matrix_mad_k16(a2_lo, b1_lo, c21);
    c30 = intel_sub_group_f16_f16_matrix_mad_k16(a3_lo, b0_lo, c30);
    c31 = intel_sub_group_f16_f16_matrix_mad_k16(a3_lo, b1_lo, c31);

    const int8 a0_hi = as_int8(intel_sub_group_block_read8(&As[1][0][0]));
    const int8 a1_hi = as_int8(intel_sub_group_block_read8(&As[1][1][0]));
    const int8 a2_hi = as_int8(intel_sub_group_block_read8(&As[1][2][0]));
    const int8 a3_hi = as_int8(intel_sub_group_block_read8(&As[1][3][0]));
    c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0_hi, b0_hi, c00);
    c01 = intel_sub_group_f16_f16_matrix_mad_k16(a0_hi, b1_hi, c01);
    c10 = intel_sub_group_f16_f16_matrix_mad_k16(a1_hi, b0_hi, c10);
    c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1_hi, b1_hi, c11);
    c20 = intel_sub_group_f16_f16_matrix_mad_k16(a2_hi, b0_hi, c20);
    c21 = intel_sub_group_f16_f16_matrix_mad_k16(a2_hi, b1_hi, c21);
    c30 = intel_sub_group_f16_f16_matrix_mad_k16(a3_hi, b0_hi, c30);
    c31 = intel_sub_group_f16_f16_matrix_mad_k16(a3_hi, b1_hi, c31);
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  const uint cn = n0 + lane;
  STORE_TILE_8X8(C, m0,  0u, cn + 0u, M, N, c00, alpha, beta);
  STORE_TILE_8X8(C, m0,  0u, cn + 8u, M, N, c01, alpha, beta);
  STORE_TILE_8X8(C, m0,  8u, cn + 0u, M, N, c10, alpha, beta);
  STORE_TILE_8X8(C, m0,  8u, cn + 8u, M, N, c11, alpha, beta);
  STORE_TILE_8X8(C, m0, 16u, cn + 0u, M, N, c20, alpha, beta);
  STORE_TILE_8X8(C, m0, 16u, cn + 8u, M, N, c21, alpha, beta);
  STORE_TILE_8X8(C, m0, 24u, cn + 0u, M, N, c30, alpha, beta);
  STORE_TILE_8X8(C, m0, 24u, cn + 8u, M, N, c31, alpha, beta);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_w8a16_xmx_bm64_bn128(__global const uchar* __restrict__ W,
                                        __global const uint* __restrict__ A_f16,
                                        __global float* __restrict__ C,
                                        uint M, uint N, uint K_pad,
                                        uint gs, float alpha, float beta) {
  __local uint As[2][8][64];
  const uint num_m = (M + 63u) >> 6;
  const uint num_n = (N + 127u) >> 7;
  const uint wg_lin = get_group_id(1) * get_num_groups(0) + get_group_id(0);
  if (wg_lin >= num_m * num_n) return;
  const uint group_id = wg_lin / (8u * num_n);
  const uint first_m = group_id * 8u;
  const uint grp_m = min(8u, num_m - first_m);
  const uint rem = wg_lin - group_id * (8u * num_n);
  const uint by = first_m + (rem % grp_m);
  const uint bx = rem / grp_m;

  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint sg_m = sg >> 2;
  const uint sg_n = sg & 3u;
  const uint m0_wg = by * 64u;
  const uint m0 = m0_wg + sg_m * 32u;
  const uint n0 = bx * 128u + sg_n * 32u;
  const uint K2 = K_pad >> 1;
  const uint K32 = K_pad >> 5;
  const uint num_kg = K_pad / gs;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u);
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u);
  const uint nb2 = min((n0 >> 3) + 2u, nb_cnt - 1u);
  const uint nb3 = min((n0 >> 3) + 3u, nb_cnt - 1u);

  float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f), c02 = (float8)(0.0f), c03 = (float8)(0.0f);
  float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f), c12 = (float8)(0.0f), c13 = (float8)(0.0f);
  float8 c20 = (float8)(0.0f), c21 = (float8)(0.0f), c22 = (float8)(0.0f), c23 = (float8)(0.0f);
  float8 c30 = (float8)(0.0f), c31 = (float8)(0.0f), c32 = (float8)(0.0f), c33 = (float8)(0.0f);

  const uint r_base = m0_wg + sg * 8u;
  const uint as_m_base = sg_m * 4u;
  for (uint kb = 0u; kb < K32; ++kb) {
    const uint k2_base = kb * 16u;
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
      const uint mr = r_base + r;
      if (mr < M) {
        __global const uint* ar = A_f16 + (ulong)mr * (ulong)K2 + k2_base;
        As[0][sg][r * 8u + lane] = ar[lane];
        As[1][sg][r * 8u + lane] = ar[8u + lane];
      } else {
        As[0][sg][r * 8u + lane] = 0u;
        As[1][sg][r * 8u + lane] = 0u;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int8 a0_lo = as_int8(intel_sub_group_block_read8(&As[0][as_m_base + 0u][0]));
    const int8 a1_lo = as_int8(intel_sub_group_block_read8(&As[0][as_m_base + 1u][0]));
    const int8 a2_lo = as_int8(intel_sub_group_block_read8(&As[0][as_m_base + 2u][0]));
    const int8 a3_lo = as_int8(intel_sub_group_block_read8(&As[0][as_m_base + 3u][0]));
    const int8 a0_hi = as_int8(intel_sub_group_block_read8(&As[1][as_m_base + 0u][0]));
    const int8 a1_hi = as_int8(intel_sub_group_block_read8(&As[1][as_m_base + 1u][0]));
    const int8 a2_hi = as_int8(intel_sub_group_block_read8(&As[1][as_m_base + 2u][0]));
    const int8 a3_hi = as_int8(intel_sub_group_block_read8(&As[1][as_m_base + 3u][0]));

    int8 blo, bhi;
    dequant_w8_xe_k32(W, nb0, kb, nb_cnt, K32, num_kg, gs, lane, &blo, &bhi);
    c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0_lo, blo, c00);
    c10 = intel_sub_group_f16_f16_matrix_mad_k16(a1_lo, blo, c10);
    c20 = intel_sub_group_f16_f16_matrix_mad_k16(a2_lo, blo, c20);
    c30 = intel_sub_group_f16_f16_matrix_mad_k16(a3_lo, blo, c30);
    c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0_hi, bhi, c00);
    c10 = intel_sub_group_f16_f16_matrix_mad_k16(a1_hi, bhi, c10);
    c20 = intel_sub_group_f16_f16_matrix_mad_k16(a2_hi, bhi, c20);
    c30 = intel_sub_group_f16_f16_matrix_mad_k16(a3_hi, bhi, c30);

    dequant_w8_xe_k32(W, nb1, kb, nb_cnt, K32, num_kg, gs, lane, &blo, &bhi);
    c01 = intel_sub_group_f16_f16_matrix_mad_k16(a0_lo, blo, c01);
    c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1_lo, blo, c11);
    c21 = intel_sub_group_f16_f16_matrix_mad_k16(a2_lo, blo, c21);
    c31 = intel_sub_group_f16_f16_matrix_mad_k16(a3_lo, blo, c31);
    c01 = intel_sub_group_f16_f16_matrix_mad_k16(a0_hi, bhi, c01);
    c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1_hi, bhi, c11);
    c21 = intel_sub_group_f16_f16_matrix_mad_k16(a2_hi, bhi, c21);
    c31 = intel_sub_group_f16_f16_matrix_mad_k16(a3_hi, bhi, c31);

    dequant_w8_xe_k32(W, nb2, kb, nb_cnt, K32, num_kg, gs, lane, &blo, &bhi);
    c02 = intel_sub_group_f16_f16_matrix_mad_k16(a0_lo, blo, c02);
    c12 = intel_sub_group_f16_f16_matrix_mad_k16(a1_lo, blo, c12);
    c22 = intel_sub_group_f16_f16_matrix_mad_k16(a2_lo, blo, c22);
    c32 = intel_sub_group_f16_f16_matrix_mad_k16(a3_lo, blo, c32);
    c02 = intel_sub_group_f16_f16_matrix_mad_k16(a0_hi, bhi, c02);
    c12 = intel_sub_group_f16_f16_matrix_mad_k16(a1_hi, bhi, c12);
    c22 = intel_sub_group_f16_f16_matrix_mad_k16(a2_hi, bhi, c22);
    c32 = intel_sub_group_f16_f16_matrix_mad_k16(a3_hi, bhi, c32);

    dequant_w8_xe_k32(W, nb3, kb, nb_cnt, K32, num_kg, gs, lane, &blo, &bhi);
    c03 = intel_sub_group_f16_f16_matrix_mad_k16(a0_lo, blo, c03);
    c13 = intel_sub_group_f16_f16_matrix_mad_k16(a1_lo, blo, c13);
    c23 = intel_sub_group_f16_f16_matrix_mad_k16(a2_lo, blo, c23);
    c33 = intel_sub_group_f16_f16_matrix_mad_k16(a3_lo, blo, c33);
    c03 = intel_sub_group_f16_f16_matrix_mad_k16(a0_hi, bhi, c03);
    c13 = intel_sub_group_f16_f16_matrix_mad_k16(a1_hi, bhi, c13);
    c23 = intel_sub_group_f16_f16_matrix_mad_k16(a2_hi, bhi, c23);
    c33 = intel_sub_group_f16_f16_matrix_mad_k16(a3_hi, bhi, c33);
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  const uint cn = n0 + lane;
  STORE_TILE_8X8(C, m0,  0u, cn +  0u, M, N, c00, alpha, beta);
  STORE_TILE_8X8(C, m0,  0u, cn +  8u, M, N, c01, alpha, beta);
  STORE_TILE_8X8(C, m0,  0u, cn + 16u, M, N, c02, alpha, beta);
  STORE_TILE_8X8(C, m0,  0u, cn + 24u, M, N, c03, alpha, beta);
  STORE_TILE_8X8(C, m0,  8u, cn +  0u, M, N, c10, alpha, beta);
  STORE_TILE_8X8(C, m0,  8u, cn +  8u, M, N, c11, alpha, beta);
  STORE_TILE_8X8(C, m0,  8u, cn + 16u, M, N, c12, alpha, beta);
  STORE_TILE_8X8(C, m0,  8u, cn + 24u, M, N, c13, alpha, beta);
  STORE_TILE_8X8(C, m0, 16u, cn +  0u, M, N, c20, alpha, beta);
  STORE_TILE_8X8(C, m0, 16u, cn +  8u, M, N, c21, alpha, beta);
  STORE_TILE_8X8(C, m0, 16u, cn + 16u, M, N, c22, alpha, beta);
  STORE_TILE_8X8(C, m0, 16u, cn + 24u, M, N, c23, alpha, beta);
  STORE_TILE_8X8(C, m0, 24u, cn +  0u, M, N, c30, alpha, beta);
  STORE_TILE_8X8(C, m0, 24u, cn +  8u, M, N, c31, alpha, beta);
  STORE_TILE_8X8(C, m0, 24u, cn + 16u, M, N, c32, alpha, beta);
  STORE_TILE_8X8(C, m0, 24u, cn + 24u, M, N, c33, alpha, beta);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_w8a16_xmx_bm128_bn128(__global const uchar* __restrict__ W,
                                         __global const uint* __restrict__ A_f16,
                                         __global float* __restrict__ C,
                                         uint M, uint N, uint K_pad,
                                         uint gs, float alpha, float beta) {
  __local uint As[2][16][64];
  const uint num_m = (M + 127u) >> 7;
  const uint num_n = (N + 127u) >> 7;
  const uint wg_lin = get_group_id(1) * get_num_groups(0) + get_group_id(0);
  if (wg_lin >= num_m * num_n) return;
  const uint group_id = wg_lin / (8u * num_n);
  const uint first_m = group_id * 8u;
  const uint grp_m = min(8u, num_m - first_m);
  const uint rem = wg_lin - group_id * (8u * num_n);
  const uint by = first_m + (rem % grp_m);
  const uint bx = rem / grp_m;

  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint sg_m = sg >> 2;
  const uint sg_n = sg & 3u;
  const uint m0_wg = by * 128u;
  const uint m0 = m0_wg + sg_m * 32u;
  const uint n0 = bx * 128u + sg_n * 32u;
  const uint K2 = K_pad >> 1;
  const uint K32 = K_pad >> 5;
  const uint num_kg = K_pad / gs;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u);
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u);
  const uint nb2 = min((n0 >> 3) + 2u, nb_cnt - 1u);
  const uint nb3 = min((n0 >> 3) + 3u, nb_cnt - 1u);

  float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f), c02 = (float8)(0.0f), c03 = (float8)(0.0f);
  float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f), c12 = (float8)(0.0f), c13 = (float8)(0.0f);
  float8 c20 = (float8)(0.0f), c21 = (float8)(0.0f), c22 = (float8)(0.0f), c23 = (float8)(0.0f);
  float8 c30 = (float8)(0.0f), c31 = (float8)(0.0f), c32 = (float8)(0.0f), c33 = (float8)(0.0f);

  const uint r_base = m0_wg + sg * 8u;
  const uint as_m_base = sg_m * 4u;
  for (uint kb = 0u; kb < K32; ++kb) {
    const uint k2_base = kb * 16u;
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
      const uint mr = r_base + r;
      if (mr < M) {
        __global const uint* ar = A_f16 + (ulong)mr * (ulong)K2 + k2_base;
        As[0][sg][r * 8u + lane] = ar[lane];
        As[1][sg][r * 8u + lane] = ar[8u + lane];
      } else {
        As[0][sg][r * 8u + lane] = 0u;
        As[1][sg][r * 8u + lane] = 0u;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int8 a0_lo = as_int8(intel_sub_group_block_read8(&As[0][as_m_base + 0u][0]));
    const int8 a1_lo = as_int8(intel_sub_group_block_read8(&As[0][as_m_base + 1u][0]));
    const int8 a2_lo = as_int8(intel_sub_group_block_read8(&As[0][as_m_base + 2u][0]));
    const int8 a3_lo = as_int8(intel_sub_group_block_read8(&As[0][as_m_base + 3u][0]));
    const int8 a0_hi = as_int8(intel_sub_group_block_read8(&As[1][as_m_base + 0u][0]));
    const int8 a1_hi = as_int8(intel_sub_group_block_read8(&As[1][as_m_base + 1u][0]));
    const int8 a2_hi = as_int8(intel_sub_group_block_read8(&As[1][as_m_base + 2u][0]));
    const int8 a3_hi = as_int8(intel_sub_group_block_read8(&As[1][as_m_base + 3u][0]));

    int8 blo, bhi;
    dequant_w8_xe_k32(W, nb0, kb, nb_cnt, K32, num_kg, gs, lane, &blo, &bhi);
    c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0_lo, blo, c00);
    c10 = intel_sub_group_f16_f16_matrix_mad_k16(a1_lo, blo, c10);
    c20 = intel_sub_group_f16_f16_matrix_mad_k16(a2_lo, blo, c20);
    c30 = intel_sub_group_f16_f16_matrix_mad_k16(a3_lo, blo, c30);
    c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0_hi, bhi, c00);
    c10 = intel_sub_group_f16_f16_matrix_mad_k16(a1_hi, bhi, c10);
    c20 = intel_sub_group_f16_f16_matrix_mad_k16(a2_hi, bhi, c20);
    c30 = intel_sub_group_f16_f16_matrix_mad_k16(a3_hi, bhi, c30);

    dequant_w8_xe_k32(W, nb1, kb, nb_cnt, K32, num_kg, gs, lane, &blo, &bhi);
    c01 = intel_sub_group_f16_f16_matrix_mad_k16(a0_lo, blo, c01);
    c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1_lo, blo, c11);
    c21 = intel_sub_group_f16_f16_matrix_mad_k16(a2_lo, blo, c21);
    c31 = intel_sub_group_f16_f16_matrix_mad_k16(a3_lo, blo, c31);
    c01 = intel_sub_group_f16_f16_matrix_mad_k16(a0_hi, bhi, c01);
    c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1_hi, bhi, c11);
    c21 = intel_sub_group_f16_f16_matrix_mad_k16(a2_hi, bhi, c21);
    c31 = intel_sub_group_f16_f16_matrix_mad_k16(a3_hi, bhi, c31);

    dequant_w8_xe_k32(W, nb2, kb, nb_cnt, K32, num_kg, gs, lane, &blo, &bhi);
    c02 = intel_sub_group_f16_f16_matrix_mad_k16(a0_lo, blo, c02);
    c12 = intel_sub_group_f16_f16_matrix_mad_k16(a1_lo, blo, c12);
    c22 = intel_sub_group_f16_f16_matrix_mad_k16(a2_lo, blo, c22);
    c32 = intel_sub_group_f16_f16_matrix_mad_k16(a3_lo, blo, c32);
    c02 = intel_sub_group_f16_f16_matrix_mad_k16(a0_hi, bhi, c02);
    c12 = intel_sub_group_f16_f16_matrix_mad_k16(a1_hi, bhi, c12);
    c22 = intel_sub_group_f16_f16_matrix_mad_k16(a2_hi, bhi, c22);
    c32 = intel_sub_group_f16_f16_matrix_mad_k16(a3_hi, bhi, c32);

    dequant_w8_xe_k32(W, nb3, kb, nb_cnt, K32, num_kg, gs, lane, &blo, &bhi);
    c03 = intel_sub_group_f16_f16_matrix_mad_k16(a0_lo, blo, c03);
    c13 = intel_sub_group_f16_f16_matrix_mad_k16(a1_lo, blo, c13);
    c23 = intel_sub_group_f16_f16_matrix_mad_k16(a2_lo, blo, c23);
    c33 = intel_sub_group_f16_f16_matrix_mad_k16(a3_lo, blo, c33);
    c03 = intel_sub_group_f16_f16_matrix_mad_k16(a0_hi, bhi, c03);
    c13 = intel_sub_group_f16_f16_matrix_mad_k16(a1_hi, bhi, c13);
    c23 = intel_sub_group_f16_f16_matrix_mad_k16(a2_hi, bhi, c23);
    c33 = intel_sub_group_f16_f16_matrix_mad_k16(a3_hi, bhi, c33);
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  const uint cn = n0 + lane;
  STORE_TILE_8X8(C, m0,  0u, cn +  0u, M, N, c00, alpha, beta);
  STORE_TILE_8X8(C, m0,  0u, cn +  8u, M, N, c01, alpha, beta);
  STORE_TILE_8X8(C, m0,  0u, cn + 16u, M, N, c02, alpha, beta);
  STORE_TILE_8X8(C, m0,  0u, cn + 24u, M, N, c03, alpha, beta);
  STORE_TILE_8X8(C, m0,  8u, cn +  0u, M, N, c10, alpha, beta);
  STORE_TILE_8X8(C, m0,  8u, cn +  8u, M, N, c11, alpha, beta);
  STORE_TILE_8X8(C, m0,  8u, cn + 16u, M, N, c12, alpha, beta);
  STORE_TILE_8X8(C, m0,  8u, cn + 24u, M, N, c13, alpha, beta);
  STORE_TILE_8X8(C, m0, 16u, cn +  0u, M, N, c20, alpha, beta);
  STORE_TILE_8X8(C, m0, 16u, cn +  8u, M, N, c21, alpha, beta);
  STORE_TILE_8X8(C, m0, 16u, cn + 16u, M, N, c22, alpha, beta);
  STORE_TILE_8X8(C, m0, 16u, cn + 24u, M, N, c23, alpha, beta);
  STORE_TILE_8X8(C, m0, 24u, cn +  0u, M, N, c30, alpha, beta);
  STORE_TILE_8X8(C, m0, 24u, cn +  8u, M, N, c31, alpha, beta);
  STORE_TILE_8X8(C, m0, 24u, cn + 16u, M, N, c32, alpha, beta);
  STORE_TILE_8X8(C, m0, 24u, cn + 24u, M, N, c33, alpha, beta);
}

// --- 9e. Fused W8A16 Hyper-Connection w_up + sigmoid + stream collapse (no prep_a_i8!) ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_hc_up_mix_collapse_w8a16_xmx(__global const uchar* __restrict__ W_up,
                                                __global const uint* __restrict__ A_f16,
                                                __global const float* __restrict__ x_norm,
                                                __global float* __restrict__ mixed_out,
                                                uint M, uint hc_count, uint D,
                                                uint K_pad, uint gs) {
  __local uint As[2][4][64];
  const uint by = get_group_id(0);
  const uint bx = get_group_id(1);
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint m0 = by * 32u;
  const uint d0 = bx * 32u + sg * 8u;
  const uint col = d0 + lane;
  const uint N = hc_count * D;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint K2 = K_pad >> 1;
  const uint K32 = K_pad >> 5;
  const uint num_kg = K_pad / gs;

  float8 mix0 = (float8)(0.0f), mix1 = (float8)(0.0f);
  float8 mix2 = (float8)(0.0f), mix3 = (float8)(0.0f);

#define HC_W8A16_XN8(ROFF, BOFF)                                                                \
  (float8)(                                                                                      \
      ((m0 + (ROFF) + 0u) < M && col < D) ? x_norm[(ulong)(m0 + (ROFF) + 0u) * (ulong)N + (BOFF)] : 0.0f, \
      ((m0 + (ROFF) + 1u) < M && col < D) ? x_norm[(ulong)(m0 + (ROFF) + 1u) * (ulong)N + (BOFF)] : 0.0f, \
      ((m0 + (ROFF) + 2u) < M && col < D) ? x_norm[(ulong)(m0 + (ROFF) + 2u) * (ulong)N + (BOFF)] : 0.0f, \
      ((m0 + (ROFF) + 3u) < M && col < D) ? x_norm[(ulong)(m0 + (ROFF) + 3u) * (ulong)N + (BOFF)] : 0.0f, \
      ((m0 + (ROFF) + 4u) < M && col < D) ? x_norm[(ulong)(m0 + (ROFF) + 4u) * (ulong)N + (BOFF)] : 0.0f, \
      ((m0 + (ROFF) + 5u) < M && col < D) ? x_norm[(ulong)(m0 + (ROFF) + 5u) * (ulong)N + (BOFF)] : 0.0f, \
      ((m0 + (ROFF) + 6u) < M && col < D) ? x_norm[(ulong)(m0 + (ROFF) + 6u) * (ulong)N + (BOFF)] : 0.0f, \
      ((m0 + (ROFF) + 7u) < M && col < D) ? x_norm[(ulong)(m0 + (ROFF) + 7u) * (ulong)N + (BOFF)] : 0.0f)

  const uint r_base = m0 + sg * 8u;
  for (uint s = 0u; s < hc_count; ++s) {
    const uint n_row0 = s * D + d0;
    const uint nb = min(n_row0 >> 3, nb_cnt - 1u);
    float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f), c2 = (float8)(0.0f), c3 = (float8)(0.0f);
    for (uint kb = 0u; kb < K32; ++kb) {
      const uint k2_base = kb * 16u;
      #pragma unroll
      for (uint r = 0u; r < 8u; ++r) {
        const uint mr = r_base + r;
        if (mr < M) {
          __global const uint* ar = A_f16 + (ulong)mr * (ulong)K2 + k2_base;
          As[0][sg][r * 8u + lane] = ar[lane];
          As[1][sg][r * 8u + lane] = ar[8u + lane];
        } else {
          As[0][sg][r * 8u + lane] = 0u;
          As[1][sg][r * 8u + lane] = 0u;
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      int8 blo, bhi;
      dequant_w8_xe_k32(W_up, nb, kb, nb_cnt, K32, num_kg, gs, lane, &blo, &bhi);
      c0 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[0][0][0])), blo, c0);
      c1 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[0][1][0])), blo, c1);
      c2 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[0][2][0])), blo, c2);
      c3 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[0][3][0])), blo, c3);
      c0 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[1][0][0])), bhi, c0);
      c1 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[1][1][0])), bhi, c1);
      c2 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[1][2][0])), bhi, c2);
      c3 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[1][3][0])), bhi, c3);
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float8 sig0 = (float8)(1.0f) / ((float8)(1.0f) + exp(-c0));
    const float8 sig1 = (float8)(1.0f) / ((float8)(1.0f) + exp(-c1));
    const float8 sig2 = (float8)(1.0f) / ((float8)(1.0f) + exp(-c2));
    const float8 sig3 = (float8)(1.0f) / ((float8)(1.0f) + exp(-c3));
    const ulong boff = (ulong)s * (ulong)D + (ulong)col;
    mix0 = fma(HC_W8A16_XN8( 0u, boff), sig0, mix0);
    mix1 = fma(HC_W8A16_XN8( 8u, boff), sig1, mix1);
    mix2 = fma(HC_W8A16_XN8(16u, boff), sig2, mix2);
    mix3 = fma(HC_W8A16_XN8(24u, boff), sig3, mix3);
  }
#undef HC_W8A16_XN8

  const float inv_hc = 1.0f / (float)hc_count;
  STORE_TILE_8X8(mixed_out, m0,  0u, col, M, D, mix0, inv_hc, 0.0f);
  STORE_TILE_8X8(mixed_out, m0,  8u, col, M, D, mix1, inv_hc, 0.0f);
  STORE_TILE_8X8(mixed_out, m0, 16u, col, M, D, mix2, inv_hc, 0.0f);
  STORE_TILE_8X8(mixed_out, m0, 24u, col, M, D, mix3, inv_hc, 0.0f);
}

// --- 9f. FP16_XE Split-K XMX (for FP16 Router N=256, K=2048 & narrow-N projections) ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_fp16_xe_splitk_bn64(__global const uint* __restrict__ B_vnni2,
                                       __global const uint* __restrict__ A_f16,
                                       __global float* __restrict__ Partial,
                                       uint M, uint N, uint K_pad, uint split_k) {
  __local uint As[4][64];
  const uint by = get_group_id(0);
  const uint bx = get_group_id(1);
  const uint ks = get_group_id(2);
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();

  const uint m0 = by * 32u;
  const uint n0 = bx * 64u + sg * 16u;
  const uint K2 = K_pad >> 1;
  const uint K16 = K_pad >> 4;
  const uint kb_start = (ks * K16) / split_k;
  const uint kb_end = ((ks + 1u) * K16) / split_k;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u);
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u);
  __global const uint* Bp0 = B_vnni2 + (ulong)nb0 * (ulong)K16 * 64ul;
  __global const uint* Bp1 = B_vnni2 + (ulong)nb1 * (ulong)K16 * 64ul;

  float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f);
  float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f);
  float8 c20 = (float8)(0.0f), c21 = (float8)(0.0f);
  float8 c30 = (float8)(0.0f), c31 = (float8)(0.0f);

  const uint r_base = m0 + sg * 8u;
  for (uint kb = kb_start; kb < kb_end; ++kb) {
    const uint k2_base = kb * 8u;
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
      const uint mr = r_base + r;
      As[sg][r * 8u + lane] = (mr < M) ? A_f16[(ulong)mr * (ulong)K2 + k2_base + lane] : 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const int8 a0 = as_int8(intel_sub_group_block_read8(&As[0][0]));
    const int8 a1 = as_int8(intel_sub_group_block_read8(&As[1][0]));
    const int8 a2 = as_int8(intel_sub_group_block_read8(&As[2][0]));
    const int8 a3 = as_int8(intel_sub_group_block_read8(&As[3][0]));
    const ulong boff = (ulong)kb * 64ul;
    const int8 b0 = as_int8(intel_sub_group_block_read8(Bp0 + boff));
    const int8 b1 = as_int8(intel_sub_group_block_read8(Bp1 + boff));
    c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b0, c00);
    c01 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b1, c01);
    c10 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b0, c10);
    c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b1, c11);
    c20 = intel_sub_group_f16_f16_matrix_mad_k16(a2, b0, c20);
    c21 = intel_sub_group_f16_f16_matrix_mad_k16(a2, b1, c21);
    c30 = intel_sub_group_f16_f16_matrix_mad_k16(a3, b0, c30);
    c31 = intel_sub_group_f16_f16_matrix_mad_k16(a3, b1, c31);
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  __global float* Pout = Partial + (ulong)ks * (ulong)M * (ulong)N;
  const uint cn = n0 + lane;
  STORE_TILE_8X8(Pout, m0,  0u, cn + 0u, M, N, c00, 1.0f, 0.0f);
  STORE_TILE_8X8(Pout, m0,  0u, cn + 8u, M, N, c01, 1.0f, 0.0f);
  STORE_TILE_8X8(Pout, m0,  8u, cn + 0u, M, N, c10, 1.0f, 0.0f);
  STORE_TILE_8X8(Pout, m0,  8u, cn + 8u, M, N, c11, 1.0f, 0.0f);
  STORE_TILE_8X8(Pout, m0, 16u, cn + 0u, M, N, c20, 1.0f, 0.0f);
  STORE_TILE_8X8(Pout, m0, 16u, cn + 8u, M, N, c21, 1.0f, 0.0f);
  STORE_TILE_8X8(Pout, m0, 24u, cn + 0u, M, N, c30, 1.0f, 0.0f);
  STORE_TILE_8X8(Pout, m0, 24u, cn + 8u, M, N, c31, 1.0f, 0.0f);
}

// --- 9g. W4A16 & W8A16 Split-K BN=64 (tall-K / narrow-N projections) ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_w4a16_splitk_bn64(__global const uchar* __restrict__ W,
                                     __global const uint* __restrict__ A_f16,
                                     __global float* __restrict__ Partial,
                                     uint M, uint N, uint K_pad,
                                     uint gs, uint has_zp, uint split_k) {
  __local uint As[2][4][64];
  const uint by = get_group_id(0);
  const uint bx = get_group_id(1);
  const uint ks = get_group_id(2);
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();

  const uint m0 = by * 32u;
  const uint n0 = bx * 64u + sg * 16u;
  const uint K2 = K_pad >> 1;
  const uint K32 = K_pad >> 5;
  const uint num_kg = K_pad / gs;
  const uint kb_start = (ks * K32) / split_k;
  const uint kb_end = ((ks + 1u) * K32) / split_k;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u);
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u);

  float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f);
  float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f);
  float8 c20 = (float8)(0.0f), c21 = (float8)(0.0f);
  float8 c30 = (float8)(0.0f), c31 = (float8)(0.0f);

  const uint r_base = m0 + sg * 8u;
  for (uint kb = kb_start; kb < kb_end; ++kb) {
    const uint k2_base = kb * 16u;
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
      const uint mr = r_base + r;
      if (mr < M) {
        __global const uint* ar = A_f16 + (ulong)mr * (ulong)K2 + k2_base;
        As[0][sg][r * 8u + lane] = ar[lane];
        As[1][sg][r * 8u + lane] = ar[8u + lane];
      } else {
        As[0][sg][r * 8u + lane] = 0u;
        As[1][sg][r * 8u + lane] = 0u;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    int8 b0_lo, b0_hi, b1_lo, b1_hi;
    dequant_w4_xe_k32(W, nb0, kb, nb_cnt, K32, num_kg, gs, has_zp, lane, &b0_lo, &b0_hi);
    dequant_w4_xe_k32(W, nb1, kb, nb_cnt, K32, num_kg, gs, has_zp, lane, &b1_lo, &b1_hi);
    const int8 a0_lo = as_int8(intel_sub_group_block_read8(&As[0][0][0]));
    const int8 a1_lo = as_int8(intel_sub_group_block_read8(&As[0][1][0]));
    const int8 a2_lo = as_int8(intel_sub_group_block_read8(&As[0][2][0]));
    const int8 a3_lo = as_int8(intel_sub_group_block_read8(&As[0][3][0]));
    c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0_lo, b0_lo, c00);
    c01 = intel_sub_group_f16_f16_matrix_mad_k16(a0_lo, b1_lo, c01);
    c10 = intel_sub_group_f16_f16_matrix_mad_k16(a1_lo, b0_lo, c10);
    c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1_lo, b1_lo, c11);
    c20 = intel_sub_group_f16_f16_matrix_mad_k16(a2_lo, b0_lo, c20);
    c21 = intel_sub_group_f16_f16_matrix_mad_k16(a2_lo, b1_lo, c21);
    c30 = intel_sub_group_f16_f16_matrix_mad_k16(a3_lo, b0_lo, c30);
    c31 = intel_sub_group_f16_f16_matrix_mad_k16(a3_lo, b1_lo, c31);
    const int8 a0_hi = as_int8(intel_sub_group_block_read8(&As[1][0][0]));
    const int8 a1_hi = as_int8(intel_sub_group_block_read8(&As[1][1][0]));
    const int8 a2_hi = as_int8(intel_sub_group_block_read8(&As[1][2][0]));
    const int8 a3_hi = as_int8(intel_sub_group_block_read8(&As[1][3][0]));
    c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0_hi, b0_hi, c00);
    c01 = intel_sub_group_f16_f16_matrix_mad_k16(a0_hi, b1_hi, c01);
    c10 = intel_sub_group_f16_f16_matrix_mad_k16(a1_hi, b0_hi, c10);
    c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1_hi, b1_hi, c11);
    c20 = intel_sub_group_f16_f16_matrix_mad_k16(a2_hi, b0_hi, c20);
    c21 = intel_sub_group_f16_f16_matrix_mad_k16(a2_hi, b1_hi, c21);
    c30 = intel_sub_group_f16_f16_matrix_mad_k16(a3_hi, b0_hi, c30);
    c31 = intel_sub_group_f16_f16_matrix_mad_k16(a3_hi, b1_hi, c31);
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  __global float* Pout = Partial + (ulong)ks * (ulong)M * (ulong)N;
  const uint cn = n0 + lane;
  STORE_TILE_8X8(Pout, m0,  0u, cn + 0u, M, N, c00, 1.0f, 0.0f);
  STORE_TILE_8X8(Pout, m0,  0u, cn + 8u, M, N, c01, 1.0f, 0.0f);
  STORE_TILE_8X8(Pout, m0,  8u, cn + 0u, M, N, c10, 1.0f, 0.0f);
  STORE_TILE_8X8(Pout, m0,  8u, cn + 8u, M, N, c11, 1.0f, 0.0f);
  STORE_TILE_8X8(Pout, m0, 16u, cn + 0u, M, N, c20, 1.0f, 0.0f);
  STORE_TILE_8X8(Pout, m0, 16u, cn + 8u, M, N, c21, 1.0f, 0.0f);
  STORE_TILE_8X8(Pout, m0, 24u, cn + 0u, M, N, c30, 1.0f, 0.0f);
  STORE_TILE_8X8(Pout, m0, 24u, cn + 8u, M, N, c31, 1.0f, 0.0f);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_w8a16_splitk_bn64(__global const uchar* __restrict__ W,
                                     __global const uint* __restrict__ A_f16,
                                     __global float* __restrict__ Partial,
                                     uint M, uint N, uint K_pad,
                                     uint gs, uint split_k) {
  __local uint As[2][4][64];
  const uint by = get_group_id(0);
  const uint bx = get_group_id(1);
  const uint ks = get_group_id(2);
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();

  const uint m0 = by * 32u;
  const uint n0 = bx * 64u + sg * 16u;
  const uint K2 = K_pad >> 1;
  const uint K32 = K_pad >> 5;
  const uint num_kg = K_pad / gs;
  const uint kb_start = (ks * K32) / split_k;
  const uint kb_end = ((ks + 1u) * K32) / split_k;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u);
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u);

  float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f);
  float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f);
  float8 c20 = (float8)(0.0f), c21 = (float8)(0.0f);
  float8 c30 = (float8)(0.0f), c31 = (float8)(0.0f);

  const uint r_base = m0 + sg * 8u;
  for (uint kb = kb_start; kb < kb_end; ++kb) {
    const uint k2_base = kb * 16u;
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
      const uint mr = r_base + r;
      if (mr < M) {
        __global const uint* ar = A_f16 + (ulong)mr * (ulong)K2 + k2_base;
        As[0][sg][r * 8u + lane] = ar[lane];
        As[1][sg][r * 8u + lane] = ar[8u + lane];
      } else {
        As[0][sg][r * 8u + lane] = 0u;
        As[1][sg][r * 8u + lane] = 0u;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    int8 b0_lo, b0_hi, b1_lo, b1_hi;
    dequant_w8_xe_k32(W, nb0, kb, nb_cnt, K32, num_kg, gs, lane, &b0_lo, &b0_hi);
    dequant_w8_xe_k32(W, nb1, kb, nb_cnt, K32, num_kg, gs, lane, &b1_lo, &b1_hi);
    const int8 a0_lo = as_int8(intel_sub_group_block_read8(&As[0][0][0]));
    const int8 a1_lo = as_int8(intel_sub_group_block_read8(&As[0][1][0]));
    const int8 a2_lo = as_int8(intel_sub_group_block_read8(&As[0][2][0]));
    const int8 a3_lo = as_int8(intel_sub_group_block_read8(&As[0][3][0]));
    c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0_lo, b0_lo, c00);
    c01 = intel_sub_group_f16_f16_matrix_mad_k16(a0_lo, b1_lo, c01);
    c10 = intel_sub_group_f16_f16_matrix_mad_k16(a1_lo, b0_lo, c10);
    c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1_lo, b1_lo, c11);
    c20 = intel_sub_group_f16_f16_matrix_mad_k16(a2_lo, b0_lo, c20);
    c21 = intel_sub_group_f16_f16_matrix_mad_k16(a2_lo, b1_lo, c21);
    c30 = intel_sub_group_f16_f16_matrix_mad_k16(a3_lo, b0_lo, c30);
    c31 = intel_sub_group_f16_f16_matrix_mad_k16(a3_lo, b1_lo, c31);
    const int8 a0_hi = as_int8(intel_sub_group_block_read8(&As[1][0][0]));
    const int8 a1_hi = as_int8(intel_sub_group_block_read8(&As[1][1][0]));
    const int8 a2_hi = as_int8(intel_sub_group_block_read8(&As[1][2][0]));
    const int8 a3_hi = as_int8(intel_sub_group_block_read8(&As[1][3][0]));
    c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0_hi, b0_hi, c00);
    c01 = intel_sub_group_f16_f16_matrix_mad_k16(a0_hi, b1_hi, c01);
    c10 = intel_sub_group_f16_f16_matrix_mad_k16(a1_hi, b0_hi, c10);
    c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1_hi, b1_hi, c11);
    c20 = intel_sub_group_f16_f16_matrix_mad_k16(a2_hi, b0_hi, c20);
    c21 = intel_sub_group_f16_f16_matrix_mad_k16(a2_hi, b1_hi, c21);
    c30 = intel_sub_group_f16_f16_matrix_mad_k16(a3_hi, b0_hi, c30);
    c31 = intel_sub_group_f16_f16_matrix_mad_k16(a3_hi, b1_hi, c31);
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  __global float* Pout = Partial + (ulong)ks * (ulong)M * (ulong)N;
  const uint cn = n0 + lane;
  STORE_TILE_8X8(Pout, m0,  0u, cn + 0u, M, N, c00, 1.0f, 0.0f);
  STORE_TILE_8X8(Pout, m0,  0u, cn + 8u, M, N, c01, 1.0f, 0.0f);
  STORE_TILE_8X8(Pout, m0,  8u, cn + 0u, M, N, c10, 1.0f, 0.0f);
  STORE_TILE_8X8(Pout, m0,  8u, cn + 8u, M, N, c11, 1.0f, 0.0f);
  STORE_TILE_8X8(Pout, m0, 16u, cn + 0u, M, N, c20, 1.0f, 0.0f);
  STORE_TILE_8X8(Pout, m0, 16u, cn + 8u, M, N, c21, 1.0f, 0.0f);
  STORE_TILE_8X8(Pout, m0, 24u, cn + 0u, M, N, c30, 1.0f, 0.0f);
  STORE_TILE_8X8(Pout, m0, 24u, cn + 8u, M, N, c31, 1.0f, 0.0f);
}


// ============================================================================
// ARCJet v1.6 Ticket 06 — Block-32 Walsh-Hadamard (FWHT-32) & Per-Group INT8
//   XMX (dpas.8x8x32) Dense Prefill Kernels (Sym & Asymmetric W4_XE g32/g128 +
//   W8_XE g32/g128)
// ============================================================================

inline float4 fwht32_sg8(float4 v, uint lane) {
  v = (float4)(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
  v = (float4)(v.x + v.z, v.y + v.w, v.x - v.z, v.y - v.w);
  {
    const float4 p = (float4)(intel_sub_group_shuffle_xor(v.x, 1u),
                              intel_sub_group_shuffle_xor(v.y, 1u),
                              intel_sub_group_shuffle_xor(v.z, 1u),
                              intel_sub_group_shuffle_xor(v.w, 1u));
    v = ((lane & 1u) == 0u) ? (v + p) : (p - v);
  }
  {
    const float4 p = (float4)(intel_sub_group_shuffle_xor(v.x, 2u),
                              intel_sub_group_shuffle_xor(v.y, 2u),
                              intel_sub_group_shuffle_xor(v.z, 2u),
                              intel_sub_group_shuffle_xor(v.w, 2u));
    v = ((lane & 2u) == 0u) ? (v + p) : (p - v);
  }
  {
    const float4 p = (float4)(intel_sub_group_shuffle_xor(v.x, 4u),
                              intel_sub_group_shuffle_xor(v.y, 4u),
                              intel_sub_group_shuffle_xor(v.z, 4u),
                              intel_sub_group_shuffle_xor(v.w, 4u));
    v = ((lane & 4u) == 0u) ? (v + p) : (p - v);
  }
  return v * 0.17677669529663688f;
}

inline float8 load_a_grp8(__global const float* A_grp, uint m0, uint row_off, uint M,
                          uint kg, uint num_kg) {
  const uint r = m0 + row_off;
  return (float8)((r + 0u < M) ? A_grp[(ulong)(r + 0u) * (ulong)num_kg + kg] : 0.0f,
                  (r + 1u < M) ? A_grp[(ulong)(r + 1u) * (ulong)num_kg + kg] : 0.0f,
                  (r + 2u < M) ? A_grp[(ulong)(r + 2u) * (ulong)num_kg + kg] : 0.0f,
                  (r + 3u < M) ? A_grp[(ulong)(r + 3u) * (ulong)num_kg + kg] : 0.0f,
                  (r + 4u < M) ? A_grp[(ulong)(r + 4u) * (ulong)num_kg + kg] : 0.0f,
                  (r + 5u < M) ? A_grp[(ulong)(r + 5u) * (ulong)num_kg + kg] : 0.0f,
                  (r + 6u < M) ? A_grp[(ulong)(r + 6u) * (ulong)num_kg + kg] : 0.0f,
                  (r + 7u < M) ? A_grp[(ulong)(r + 7u) * (ulong)num_kg + kg] : 0.0f);
}

// Fused block-32 orthonormal FWHT (exact match to repack_xe.cpp::fwht32_inplace) +
// per-row INT8 quantization. Register-cached 1-pass for K <= 4096 (0 second DRAM read!).
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void prep_a_f32_fwht32_to_i8_row(__global const float* __restrict__ A,
                                          __global uint* __restrict__ A_i8,
                                          __global float* __restrict__ A_scale,
                                          uint M,
                                          uint K,
                                          uint K_pad) {
  const uint m = get_group_id(0);
  if (m >= M) return;
  const uint lsz = get_local_size(0);
  const uint sg = get_sub_group_id();
  const uint nsg = lsz >> 3;
  const uint lane = get_sub_group_local_id();

  __local float sg_max[32];
  __global const float* row = A + (ulong)m * (ulong)K;
  const uint K32 = K_pad >> 5;
  const uint K4 = K_pad >> 2;
  __global uint* dst = A_i8 + (ulong)m * (ulong)K4;

  // Fast 1-pass path when K == K_pad and K32 <= nsg * 4 (lsz=128 -> K<=2048; lsz=256 -> K<=4096)
  if (K == K_pad && K32 <= nsg * 4u) {
    float4 r0 = (float4)(0.0f), r1 = (float4)(0.0f), r2 = (float4)(0.0f), r3 = (float4)(0.0f);
    if (sg + 0u * nsg < K32) r0 = fwht32_sg8(vload4((sg + 0u * nsg) * 8u + lane, row), lane);
    if (sg + 1u * nsg < K32) r1 = fwht32_sg8(vload4((sg + 1u * nsg) * 8u + lane, row), lane);
    if (sg + 2u * nsg < K32) r2 = fwht32_sg8(vload4((sg + 2u * nsg) * 8u + lane, row), lane);
    if (sg + 3u * nsg < K32) r3 = fwht32_sg8(vload4((sg + 3u * nsg) * 8u + lane, row), lane);

    const float4 vmax4 = fmax(fmax(fabs(r0), fabs(r1)), fmax(fabs(r2), fabs(r3)));
    const float smax = sub_group_reduce_max(fmax(fmax(vmax4.x, vmax4.y), fmax(vmax4.z, vmax4.w)));
    if (lane == 0u) sg_max[sg] = smax;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg == 0u) {
      float v = 0.0f;
      for (uint i = lane; i < nsg; i += 8u) v = fmax(v, sg_max[i]);
      const float rmax = sub_group_reduce_max(v);
      if (lane == 0u) {
        sg_max[0] = rmax;
        A_scale[m] = (rmax > 0.0f) ? (rmax * (1.0f / 127.0f)) : 0.0f;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float rmax = sg_max[0];
    const float inv = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
    if (sg + 0u * nsg < K32) dst[(sg + 0u * nsg) * 8u + lane] = as_uint(convert_char4_sat_rte(r0 * inv));
    if (sg + 1u * nsg < K32) dst[(sg + 1u * nsg) * 8u + lane] = as_uint(convert_char4_sat_rte(r1 * inv));
    if (sg + 2u * nsg < K32) dst[(sg + 2u * nsg) * 8u + lane] = as_uint(convert_char4_sat_rte(r2 * inv));
    if (sg + 3u * nsg < K32) dst[(sg + 3u * nsg) * 8u + lane] = as_uint(convert_char4_sat_rte(r3 * inv));
    return;
  }

  // Generic 2-pass path for arbitrary K (incl. K != K_pad or K > 4096)
  float local_max = 0.0f;
  for (uint kb = sg; kb < K32; kb += nsg) {
    const uint k0 = (kb << 5) + (lane << 2);
    float4 fv;
    if (k0 + 3u < K) {
      fv = vload4(0, row + k0);
    } else {
      fv = (float4)((k0 + 0u < K) ? row[k0 + 0u] : 0.0f,
                    (k0 + 1u < K) ? row[k0 + 1u] : 0.0f,
                    (k0 + 2u < K) ? row[k0 + 2u] : 0.0f,
                    (k0 + 3u < K) ? row[k0 + 3u] : 0.0f);
    }
    fv = fwht32_sg8(fv, lane);
    const float4 av = fabs(fv);
    local_max = fmax(local_max, fmax(fmax(av.x, av.y), fmax(av.z, av.w)));
  }
  const float smax = sub_group_reduce_max(local_max);
  if (lane == 0u) sg_max[sg] = smax;
  barrier(CLK_LOCAL_MEM_FENCE);

  if (sg == 0u) {
    float v = 0.0f;
    for (uint i = lane; i < nsg; i += 8u) v = fmax(v, sg_max[i]);
    const float rmax = sub_group_reduce_max(v);
    if (lane == 0u) {
      sg_max[0] = rmax;
      A_scale[m] = (rmax > 0.0f) ? (rmax * (1.0f / 127.0f)) : 0.0f;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  const float rmax = sg_max[0];
  const float inv = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
  for (uint kb = sg; kb < K32; kb += nsg) {
    const uint k0 = (kb << 5) + (lane << 2);
    float4 fv;
    if (k0 + 3u < K) {
      fv = vload4(0, row + k0);
    } else {
      fv = (float4)((k0 + 0u < K) ? row[k0 + 0u] : 0.0f,
                    (k0 + 1u < K) ? row[k0 + 1u] : 0.0f,
                    (k0 + 2u < K) ? row[k0 + 2u] : 0.0f,
                    (k0 + 3u < K) ? row[k0 + 3u] : 0.0f);
    }
    fv = fwht32_sg8(fv, lane);
    dst[kb * 8u + lane] = as_uint(convert_char4_sat_rte(fv * inv));
  }
}

// Zero-SLM, zero-barrier per-group INT8 activation quantizer (gs = 32 or 128) with optional
// in-register block-32 FWHT (`use_fwht32`) and exact FP32 per-group sum `A_sum_grp` for
// asymmetric `W4_XE(has_zp=1)` zero-point correction.
// Launch: groups_x = (num_kg + 7) / 8, local_x = 64 (8 SGs), groups_y = M.
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void prep_a_f32_to_i8_group(__global const float* __restrict__ A,
                                     __global uint* __restrict__ A_i8,
                                     __global float* __restrict__ A_scale_grp,
                                     __global float* __restrict__ A_sum_grp,
                                     uint M,
                                     uint K,
                                     uint K_pad,
                                     uint gs,
                                     uint use_fwht32) {
  const uint m = get_group_id(1);
  if (m >= M) return;
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint num_kg = K_pad / gs;
  const uint kg = get_group_id(0) * 8u + sg;
  if (kg >= num_kg) return;

  __global const float* row = A + (ulong)m * (ulong)K;
  const uint K4 = K_pad >> 2;
  __global uint* dst = A_i8 + (ulong)m * (ulong)K4;

  if (gs == 32u) {
    const uint kb = kg;
    const uint k0 = (kb << 5) + (lane << 2);
    float4 r0;
    if (k0 + 3u < K) {
      r0 = vload4(0, row + k0);
    } else {
      r0 = (float4)((k0 + 0u < K) ? row[k0 + 0u] : 0.0f,
                    (k0 + 1u < K) ? row[k0 + 1u] : 0.0f,
                    (k0 + 2u < K) ? row[k0 + 2u] : 0.0f,
                    (k0 + 3u < K) ? row[k0 + 3u] : 0.0f);
    }
    if (use_fwht32 != 0u) {
      r0 = fwht32_sg8(r0, lane);
    }
    const float4 a0 = fabs(r0);
    const float gmax = sub_group_reduce_max(fmax(fmax(a0.x, a0.y), fmax(a0.z, a0.w)));
    const float gsum = sub_group_reduce_add(r0.x + r0.y + r0.z + r0.w);
    if (lane == 0u) {
      const ulong gidx = (ulong)m * (ulong)num_kg + kg;
      A_scale_grp[gidx] = (gmax > 0.0f) ? (gmax * (1.0f / 127.0f)) : 0.0f;
      if (A_sum_grp != 0) A_sum_grp[gidx] = gsum;
    }
    const float inv = (gmax > 0.0f) ? (127.0f / gmax) : 0.0f;
    dst[kb * 8u + lane] = as_uint(convert_char4_sat_rte(r0 * inv));
  } else {
    const uint kb0 = kg << 2;
    float4 r[4];
    float lmax = 0.0f;
    float lsum = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
      const uint kb = kb0 + s;
      const uint k0 = (kb << 5) + (lane << 2);
      float4 fv;
      if (k0 + 3u < K) {
        fv = vload4(0, row + k0);
      } else {
        fv = (float4)((k0 + 0u < K) ? row[k0 + 0u] : 0.0f,
                      (k0 + 1u < K) ? row[k0 + 1u] : 0.0f,
                      (k0 + 2u < K) ? row[k0 + 2u] : 0.0f,
                      (k0 + 3u < K) ? row[k0 + 3u] : 0.0f);
      }
      if (use_fwht32 != 0u) {
        fv = fwht32_sg8(fv, lane);
      }
      r[s] = fv;
      const float4 av = fabs(fv);
      lmax = fmax(lmax, fmax(fmax(av.x, av.y), fmax(av.z, av.w)));
      lsum += fv.x + fv.y + fv.z + fv.w;
    }
    const float gmax = sub_group_reduce_max(lmax);
    const float gsum = sub_group_reduce_add(lsum);
    if (lane == 0u) {
      const ulong gidx = (ulong)m * (ulong)num_kg + kg;
      A_scale_grp[gidx] = (gmax > 0.0f) ? (gmax * (1.0f / 127.0f)) : 0.0f;
      if (A_sum_grp != 0) A_sum_grp[gidx] = gsum;
    }
    const float inv = (gmax > 0.0f) ? (127.0f / gmax) : 0.0f;
    #pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
      dst[(kb0 + s) * 8u + lane] = as_uint(convert_char4_sat_rte(r[s] * inv));
    }
  }
}

// Per-group INT8 x S4 XMX (dpas.8x8x32) for BOTH symmetric (has_zp=0) and asymmetric
// (has_zp=1, e.g. AutoRound W4_XE g128) W4_XE (g32 & g128).
// BM=32, BN=64, 4 SGs (local_x = 32), double-buffered SLM `As[2][4][64]` (2 KiB).
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_w4_grp_i8_xmx_bn64(__global const uchar* __restrict__ W,
                                      __global const uint* __restrict__ A_i8,
                                      __global const float* __restrict__ A_scale_grp,
                                      __global const float* __restrict__ A_sum_grp,
                                      __global float* __restrict__ C,
                                      uint M, uint N, uint K_pad,
                                      uint gs_shift, uint has_zp,
                                      float alpha, float beta) {
  __local uint As[2][4][64];
  __local float As_sc[2][32];
  __local float As_sm[2][32];
  const uint by = get_group_id(0);
  const uint bx = get_group_id(1);
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint lid = get_local_id(0);

  const uint m0 = by * 32u;
  const uint n0 = bx * 64u + sg * 16u;
  const uint K4 = K_pad >> 2;
  const uint K32 = K_pad >> 5;
  const uint kb_per_grp = 1u << gs_shift;
  const uint num_kg = K32 >> gs_shift;
  const uint nb_cnt = (N + 7u) >> 3;

  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)num_kg * 16ul;
  __global const uint* p1 = (__global const uint*)W;
  __global const ushort* p2 = (__global const ushort*)(W + p1_bytes);
  __global const ushort* p3 = (__global const ushort*)(W + p1_bytes + p2_bytes);

  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u);
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u);

  float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f);
  float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f);
  float8 c20 = (float8)(0.0f), c21 = (float8)(0.0f);
  float8 c30 = (float8)(0.0f), c31 = (float8)(0.0f);

  const uint r_base = m0 + sg * 8u;
  for (uint kg = 0u; kg < num_kg; ++kg) {
    const uint gbuf = kg & 1u;
    int8 i00 = (int8)(0), i01 = (int8)(0);
    int8 i10 = (int8)(0), i11 = (int8)(0);
    int8 i20 = (int8)(0), i21 = (int8)(0);
    int8 i30 = (int8)(0), i31 = (int8)(0);

    for (uint s = 0u; s < kb_per_grp; ++s) {
      const uint kb = (kg << gs_shift) + s;
      const uint cbuf = kb & 1u;
      const uint k4_base = kb * 8u;
      if (s == 0u && lid < 32u) {
        const uint mr_g = m0 + lid;
        const ulong g_off = (ulong)mr_g * (ulong)num_kg + kg;
        As_sc[gbuf][lid] = (mr_g < M) ? A_scale_grp[g_off] : 0.0f;
        if (has_zp != 0u) {
          As_sm[gbuf][lid] = (mr_g < M) ? A_sum_grp[g_off] : 0.0f;
        }
      }
      #pragma unroll
      for (uint r = 0u; r < 8u; ++r) {
        const uint mr = r_base + r;
        As[cbuf][sg][r * 8u + lane] =
            (mr < M) ? A_i8[(ulong)mr * (ulong)K4 + k4_base + lane] : 0u;
      }
      barrier(CLK_LOCAL_MEM_FENCE);

      const int4 b0 = load_w4_s4_k32(p1, nb0, kb, K32);
      const int4 b1 = load_w4_s4_k32(p1, nb1, kb, K32);
      const int8 a0 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][0]));
      const int8 a1 = as_int8(intel_sub_group_block_read8(&As[cbuf][1][0]));
      const int8 a2 = as_int8(intel_sub_group_block_read8(&As[cbuf][2][0]));
      const int8 a3 = as_int8(intel_sub_group_block_read8(&As[cbuf][3][0]));
      i00 = intel_sub_group_i8_i4_matrix_mad_k32(a0, b0, i00);
      i01 = intel_sub_group_i8_i4_matrix_mad_k32(a0, b1, i01);
      i10 = intel_sub_group_i8_i4_matrix_mad_k32(a1, b0, i10);
      i11 = intel_sub_group_i8_i4_matrix_mad_k32(a1, b1, i11);
      i20 = intel_sub_group_i8_i4_matrix_mad_k32(a2, b0, i20);
      i21 = intel_sub_group_i8_i4_matrix_mad_k32(a2, b1, i21);
      i30 = intel_sub_group_i8_i4_matrix_mad_k32(a3, b0, i30);
      i31 = intel_sub_group_i8_i4_matrix_mad_k32(a3, b1, i31);
    }

    const ulong sidx0 = soa_sg8_idx(nb0, kg, num_kg, lane);
    const ulong sidx1 = soa_sg8_idx(nb1, kg, num_kg, lane);
    const float sc0 = u16_to_f32(p2[sidx0]);
    const float sc1 = u16_to_f32(p2[sidx1]);
    const float8 as0 = vload8(0, &As_sc[gbuf][0]);
    const float8 as1 = vload8(0, &As_sc[gbuf][8]);
    const float8 as2 = vload8(0, &As_sc[gbuf][16]);
    const float8 as3 = vload8(0, &As_sc[gbuf][24]);

    c00 = fma(convert_float8(i00), as0 * sc0, c00);
    c01 = fma(convert_float8(i01), as0 * sc1, c01);
    c10 = fma(convert_float8(i10), as1 * sc0, c10);
    c11 = fma(convert_float8(i11), as1 * sc1, c11);
    c20 = fma(convert_float8(i20), as2 * sc0, c20);
    c21 = fma(convert_float8(i21), as2 * sc1, c21);
    c30 = fma(convert_float8(i30), as3 * sc0, c30);
    c31 = fma(convert_float8(i31), as3 * sc1, c31);

    if (has_zp != 0u) {
      const float bz0 = fma(8.0f, sc0, -u16_to_f32(p3[sidx0]));
      const float bz1 = fma(8.0f, sc1, -u16_to_f32(p3[sidx1]));
      const float8 sm0 = vload8(0, &As_sm[gbuf][0]);
      const float8 sm1 = vload8(0, &As_sm[gbuf][8]);
      const float8 sm2 = vload8(0, &As_sm[gbuf][16]);
      const float8 sm3 = vload8(0, &As_sm[gbuf][24]);
      c00 = fma(sm0, bz0, c00); c01 = fma(sm0, bz1, c01);
      c10 = fma(sm1, bz0, c10); c11 = fma(sm1, bz1, c11);
      c20 = fma(sm2, bz0, c20); c21 = fma(sm2, bz1, c21);
      c30 = fma(sm3, bz0, c30); c31 = fma(sm3, bz1, c31);
    }
  }

  const uint cn = n0 + lane;
  STORE_TILE_8X8(C, m0,  0u, cn + 0u, M, N, c00, alpha, beta);
  STORE_TILE_8X8(C, m0,  0u, cn + 8u, M, N, c01, alpha, beta);
  STORE_TILE_8X8(C, m0,  8u, cn + 0u, M, N, c10, alpha, beta);
  STORE_TILE_8X8(C, m0,  8u, cn + 8u, M, N, c11, alpha, beta);
  STORE_TILE_8X8(C, m0, 16u, cn + 0u, M, N, c20, alpha, beta);
  STORE_TILE_8X8(C, m0, 16u, cn + 8u, M, N, c21, alpha, beta);
  STORE_TILE_8X8(C, m0, 24u, cn + 0u, M, N, c30, alpha, beta);
  STORE_TILE_8X8(C, m0, 24u, cn + 8u, M, N, c31, alpha, beta);
}

// 8-SG (local_x = 64: 2 M-halves x 4 N-quarters) BM=32, BN=128 per-group INT8 x S4 XMX
// for W4_XE (g32 & g128, has_zp=0 & has_zp=1). Each SG owns 16x32 = 8 float8 accumulators.
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_w4_grp_i8_xmx_bn128(__global const uchar* __restrict__ W,
                                       __global const uint* __restrict__ A_i8,
                                       __global const float* __restrict__ A_scale_grp,
                                       __global const float* __restrict__ A_sum_grp,
                                       __global float* __restrict__ C,
                                       uint M, uint N, uint K_pad,
                                       uint gs_shift, uint has_zp,
                                       float alpha, float beta) {
  __local uint As[2][4][64];
  __local float As_sc[2][32];
  __local float As_sm[2][32];
  const uint by = get_group_id(0);
  const uint bx = get_group_id(1);
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint lid = get_local_id(0);
  const uint sg_m = sg >> 2;
  const uint sg_n = sg & 3u;

  const uint m0 = by * 32u;
  const uint n0 = bx * 128u + sg_n * 32u;
  const uint K4 = K_pad >> 2;
  const uint K32 = K_pad >> 5;
  const uint kb_per_grp = 1u << gs_shift;
  const uint num_kg = K32 >> gs_shift;
  const uint nb_cnt = (N + 7u) >> 3;

  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)num_kg * 16ul;
  __global const uint* p1 = (__global const uint*)W;
  __global const ushort* p2 = (__global const ushort*)(W + p1_bytes);
  __global const ushort* p3 = (__global const ushort*)(W + p1_bytes + p2_bytes);

  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u);
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u);
  const uint nb2 = min((n0 >> 3) + 2u, nb_cnt - 1u);
  const uint nb3 = min((n0 >> 3) + 3u, nb_cnt - 1u);

  float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f), c02 = (float8)(0.0f), c03 = (float8)(0.0f);
  float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f), c12 = (float8)(0.0f), c13 = (float8)(0.0f);

  const uint ld_r0 = sg * 4u;
  const uint ld_mb = ld_r0 >> 3;
  const uint ld_sub = (ld_r0 & 7u) * 8u + lane;
  const uint a_mb0 = sg_m * 2u;
  const uint a_mb1 = a_mb0 + 1u;
  const uint m_row_off0 = sg_m * 16u;
  const uint m_row_off1 = m_row_off0 + 8u;

  for (uint kg = 0u; kg < num_kg; ++kg) {
    const uint gbuf = kg & 1u;
    int8 i00 = (int8)(0), i01 = (int8)(0), i02 = (int8)(0), i03 = (int8)(0);
    int8 i10 = (int8)(0), i11 = (int8)(0), i12 = (int8)(0), i13 = (int8)(0);

    for (uint s = 0u; s < kb_per_grp; ++s) {
      const uint kb = (kg << gs_shift) + s;
      const uint cbuf = kb & 1u;
      const uint k4_base = kb * 8u;
      if (s == 0u && lid < 32u) {
        const uint mr_g = m0 + lid;
        const ulong g_off = (ulong)mr_g * (ulong)num_kg + kg;
        As_sc[gbuf][lid] = (mr_g < M) ? A_scale_grp[g_off] : 0.0f;
        if (has_zp != 0u) {
          As_sm[gbuf][lid] = (mr_g < M) ? A_sum_grp[g_off] : 0.0f;
        }
      }
      #pragma unroll
      for (uint r = 0u; r < 4u; ++r) {
        const uint mr = m0 + ld_r0 + r;
        As[cbuf][ld_mb][ld_sub + r * 8u] =
            (mr < M) ? A_i8[(ulong)mr * (ulong)K4 + k4_base + lane] : 0u;
      }
      barrier(CLK_LOCAL_MEM_FENCE);

      const int8 a0 = as_int8(intel_sub_group_block_read8(&As[cbuf][a_mb0][0]));
      const int8 a1 = as_int8(intel_sub_group_block_read8(&As[cbuf][a_mb1][0]));
      const int4 b0 = load_w4_s4_k32(p1, nb0, kb, K32);
      const int4 b1 = load_w4_s4_k32(p1, nb1, kb, K32);
      const int4 b2 = load_w4_s4_k32(p1, nb2, kb, K32);
      const int4 b3 = load_w4_s4_k32(p1, nb3, kb, K32);
      i00 = intel_sub_group_i8_i4_matrix_mad_k32(a0, b0, i00);
      i01 = intel_sub_group_i8_i4_matrix_mad_k32(a0, b1, i01);
      i02 = intel_sub_group_i8_i4_matrix_mad_k32(a0, b2, i02);
      i03 = intel_sub_group_i8_i4_matrix_mad_k32(a0, b3, i03);
      i10 = intel_sub_group_i8_i4_matrix_mad_k32(a1, b0, i10);
      i11 = intel_sub_group_i8_i4_matrix_mad_k32(a1, b1, i11);
      i12 = intel_sub_group_i8_i4_matrix_mad_k32(a1, b2, i12);
      i13 = intel_sub_group_i8_i4_matrix_mad_k32(a1, b3, i13);
    }

    const ulong sidx0 = soa_sg8_idx(nb0, kg, num_kg, lane);
    const ulong sidx1 = soa_sg8_idx(nb1, kg, num_kg, lane);
    const ulong sidx2 = soa_sg8_idx(nb2, kg, num_kg, lane);
    const ulong sidx3 = soa_sg8_idx(nb3, kg, num_kg, lane);
    const float sc0 = u16_to_f32(p2[sidx0]);
    const float sc1 = u16_to_f32(p2[sidx1]);
    const float sc2 = u16_to_f32(p2[sidx2]);
    const float sc3 = u16_to_f32(p2[sidx3]);
    const float8 as0 = vload8(0, &As_sc[gbuf][m_row_off0]);
    const float8 as1 = vload8(0, &As_sc[gbuf][m_row_off1]);

    c00 = fma(convert_float8(i00), as0 * sc0, c00);
    c01 = fma(convert_float8(i01), as0 * sc1, c01);
    c02 = fma(convert_float8(i02), as0 * sc2, c02);
    c03 = fma(convert_float8(i03), as0 * sc3, c03);
    c10 = fma(convert_float8(i10), as1 * sc0, c10);
    c11 = fma(convert_float8(i11), as1 * sc1, c11);
    c12 = fma(convert_float8(i12), as1 * sc2, c12);
    c13 = fma(convert_float8(i13), as1 * sc3, c13);

    if (has_zp != 0u) {
      const float bz0 = fma(8.0f, sc0, -u16_to_f32(p3[sidx0]));
      const float bz1 = fma(8.0f, sc1, -u16_to_f32(p3[sidx1]));
      const float bz2 = fma(8.0f, sc2, -u16_to_f32(p3[sidx2]));
      const float bz3 = fma(8.0f, sc3, -u16_to_f32(p3[sidx3]));
      const float8 sm0 = vload8(0, &As_sm[gbuf][m_row_off0]);
      const float8 sm1 = vload8(0, &As_sm[gbuf][m_row_off1]);
      c00 = fma(sm0, bz0, c00); c01 = fma(sm0, bz1, c01);
      c02 = fma(sm0, bz2, c02); c03 = fma(sm0, bz3, c03);
      c10 = fma(sm1, bz0, c10); c11 = fma(sm1, bz1, c11);
      c12 = fma(sm1, bz2, c12); c13 = fma(sm1, bz3, c13);
    }
  }

  const uint cn = n0 + lane;
  STORE_TILE_8X8(C, m0, m_row_off0, cn +  0u, M, N, c00, alpha, beta);
  STORE_TILE_8X8(C, m0, m_row_off0, cn +  8u, M, N, c01, alpha, beta);
  STORE_TILE_8X8(C, m0, m_row_off0, cn + 16u, M, N, c02, alpha, beta);
  STORE_TILE_8X8(C, m0, m_row_off0, cn + 24u, M, N, c03, alpha, beta);
  STORE_TILE_8X8(C, m0, m_row_off1, cn +  0u, M, N, c10, alpha, beta);
  STORE_TILE_8X8(C, m0, m_row_off1, cn +  8u, M, N, c11, alpha, beta);
  STORE_TILE_8X8(C, m0, m_row_off1, cn + 16u, M, N, c12, alpha, beta);
  STORE_TILE_8X8(C, m0, m_row_off1, cn + 24u, M, N, c13, alpha, beta);
}

// Per-group INT8 x INT8 XMX (dpas.8x8x32) for W8_XE / Q8_0_XE (g32 & g128).
// BM=32, BN=64, 4 SGs (local_x = 32), double-buffered SLM `As[2][4][64]`.
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_w8_grp_i8_xmx_bn64(__global const uchar* __restrict__ W,
                                      __global const uint* __restrict__ A_i8,
                                      __global const float* __restrict__ A_scale_grp,
                                      __global float* __restrict__ C,
                                      uint M, uint N, uint K_pad,
                                      uint gs_shift,
                                      float alpha, float beta) {
  __local uint As[2][4][64];
  __local float As_sc[2][32];
  const uint by = get_group_id(0);
  const uint bx = get_group_id(1);
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint lid = get_local_id(0);

  const uint m0 = by * 32u;
  const uint n0 = bx * 64u + sg * 16u;
  const uint K4 = K_pad >> 2;
  const uint K32 = K_pad >> 5;
  const uint kb_per_grp = 1u << gs_shift;
  const uint num_kg = K32 >> gs_shift;
  const uint nb_cnt = (N + 7u) >> 3;

  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 256ul;
  __global const uint* p1 = (__global const uint*)W;
  __global const ushort* p2 = (__global const ushort*)(W + p1_bytes);

  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u);
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u);

  float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f);
  float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f);
  float8 c20 = (float8)(0.0f), c21 = (float8)(0.0f);
  float8 c30 = (float8)(0.0f), c31 = (float8)(0.0f);

  const uint r_base = m0 + sg * 8u;
  for (uint kg = 0u; kg < num_kg; ++kg) {
    const uint gbuf = kg & 1u;
    int8 i00 = (int8)(0), i01 = (int8)(0);
    int8 i10 = (int8)(0), i11 = (int8)(0);
    int8 i20 = (int8)(0), i21 = (int8)(0);
    int8 i30 = (int8)(0), i31 = (int8)(0);

    for (uint s = 0u; s < kb_per_grp; ++s) {
      const uint kb = (kg << gs_shift) + s;
      const uint cbuf = kb & 1u;
      const uint k4_base = kb * 8u;
      if (s == 0u && lid < 32u) {
        const uint mr_g = m0 + lid;
        As_sc[gbuf][lid] = (mr_g < M) ? A_scale_grp[(ulong)mr_g * (ulong)num_kg + kg] : 0.0f;
      }
      #pragma unroll
      for (uint r = 0u; r < 8u; ++r) {
        const uint mr = r_base + r;
        As[cbuf][sg][r * 8u + lane] =
            (mr < M) ? A_i8[(ulong)mr * (ulong)K4 + k4_base + lane] : 0u;
      }
      barrier(CLK_LOCAL_MEM_FENCE);

      const int8 b0 = as_int8(intel_sub_group_block_read8(p1 + ((ulong)nb0 * (ulong)K32 + kb) * 64ul));
      const int8 b1 = as_int8(intel_sub_group_block_read8(p1 + ((ulong)nb1 * (ulong)K32 + kb) * 64ul));
      const int8 a0 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][0]));
      const int8 a1 = as_int8(intel_sub_group_block_read8(&As[cbuf][1][0]));
      const int8 a2 = as_int8(intel_sub_group_block_read8(&As[cbuf][2][0]));
      const int8 a3 = as_int8(intel_sub_group_block_read8(&As[cbuf][3][0]));
      i00 = intel_sub_group_i8_i8_matrix_mad_k32(a0, b0, i00);
      i01 = intel_sub_group_i8_i8_matrix_mad_k32(a0, b1, i01);
      i10 = intel_sub_group_i8_i8_matrix_mad_k32(a1, b0, i10);
      i11 = intel_sub_group_i8_i8_matrix_mad_k32(a1, b1, i11);
      i20 = intel_sub_group_i8_i8_matrix_mad_k32(a2, b0, i20);
      i21 = intel_sub_group_i8_i8_matrix_mad_k32(a2, b1, i21);
      i30 = intel_sub_group_i8_i8_matrix_mad_k32(a3, b0, i30);
      i31 = intel_sub_group_i8_i8_matrix_mad_k32(a3, b1, i31);
    }

    const float sc0 = u16_to_f32(p2[soa_sg8_idx(nb0, kg, num_kg, lane)]);
    const float sc1 = u16_to_f32(p2[soa_sg8_idx(nb1, kg, num_kg, lane)]);
    const float8 as0 = vload8(0, &As_sc[gbuf][0]);
    const float8 as1 = vload8(0, &As_sc[gbuf][8]);
    const float8 as2 = vload8(0, &As_sc[gbuf][16]);
    const float8 as3 = vload8(0, &As_sc[gbuf][24]);

    c00 = fma(convert_float8(i00), as0 * sc0, c00);
    c01 = fma(convert_float8(i01), as0 * sc1, c01);
    c10 = fma(convert_float8(i10), as1 * sc0, c10);
    c11 = fma(convert_float8(i11), as1 * sc1, c11);
    c20 = fma(convert_float8(i20), as2 * sc0, c20);
    c21 = fma(convert_float8(i21), as2 * sc1, c21);
    c30 = fma(convert_float8(i30), as3 * sc0, c30);
    c31 = fma(convert_float8(i31), as3 * sc1, c31);
  }

  const uint cn = n0 + lane;
  STORE_TILE_8X8(C, m0,  0u, cn + 0u, M, N, c00, alpha, beta);
  STORE_TILE_8X8(C, m0,  0u, cn + 8u, M, N, c01, alpha, beta);
  STORE_TILE_8X8(C, m0,  8u, cn + 0u, M, N, c10, alpha, beta);
  STORE_TILE_8X8(C, m0,  8u, cn + 8u, M, N, c11, alpha, beta);
  STORE_TILE_8X8(C, m0, 16u, cn + 0u, M, N, c20, alpha, beta);
  STORE_TILE_8X8(C, m0, 16u, cn + 8u, M, N, c21, alpha, beta);
  STORE_TILE_8X8(C, m0, 24u, cn + 0u, M, N, c30, alpha, beta);
  STORE_TILE_8X8(C, m0, 24u, cn + 8u, M, N, c31, alpha, beta);
}

// ============================================================================
// ARCJet v2.1 Track W2-K2 — Native INT8 XMX (dpas.8x8x32) Prefill GEMM for
//   W6_XE (9) & W5_XE (10) (gs in {32, 64}, has_zp in {0, 1})
//   - Chained int32 accumulators across g64 + exact int32 zero-point subtract
//   - Sequential nb streaming (<= 184 GRFs live, 0 GRF spills, 0 private_size)
//   - Host passes alpha_eff = alpha * 0.25f (W6_XE) or alpha * 0.125f (W5_XE)
// ============================================================================

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_w6_xe_xmx_bn64(__global const uchar* __restrict__ W,
                                  __global const uint* __restrict__ A_i8,
                                  __global const float* __restrict__ A_scale,
                                  __global const int* __restrict__ A_sum_i32,
                                  __global float* __restrict__ C,
                                  uint M,
                                  uint N,
                                  uint K_pad,
                                  uint gs,
                                  uint has_zp,
                                  float alpha_eff,
                                  float beta) {
  __local uint As[2][2][4][64];
  __local int As_sum[2][32];

  const uint by = get_group_id(0);
  const uint bx = get_group_id(1);
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint row_t = sg * 8u + lane;

  const uint m0 = by * 32u;
  const uint n0 = bx * 64u + sg * 16u;
  const uint K4 = K_pad >> 2;
  const uint K32 = K_pad >> 5;
  const uint eff_gs = (gs == 32u) ? 32u : 64u;
  const uint num_kg = K_pad / eff_gs;
  const uint nb_cnt = (N + 7u) >> 3;

  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 192ul;
  __global const uint* B_p1 = (__global const uint*)W;
  __global const ushort* B_sc = (__global const ushort*)(W + p1_bytes);

  float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f);
  float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f);
  float8 c20 = (float8)(0.0f), c21 = (float8)(0.0f);
  float8 c30 = (float8)(0.0f), c31 = (float8)(0.0f);

  const uint r_base = m0 + sg * 8u;
  if (eff_gs == 64u) {
    const uint K32_even = K32 & ~1u;
    __attribute__((opencl_unroll_hint(1)))
    for (uint kb = 0u; kb < K32_even; kb += 2u) {
      const uint cbuf = (kb >> 1) & 1u;
      const uint k4_base = kb * 8u;

      #pragma unroll
      for (uint r = 0u; r < 8u; ++r) {
        const uint mr = r_base + r;
        if (mr < M) {
          __global const uint* ar = A_i8 + (ulong)mr * (ulong)K4 + k4_base;
          As[cbuf][0][sg][r * 8u + lane] = ar[lane];
          As[cbuf][1][sg][r * 8u + lane] = ar[8u + lane];
        } else {
          As[cbuf][0][sg][r * 8u + lane] = 0u;
          As[cbuf][1][sg][r * 8u + lane] = 0u;
        }
      }
      if (has_zp != 0u) {
        const uint mr_s = m0 + row_t;
        if (mr_s < M) {
          const ulong s_off = (ulong)mr_s * (ulong)K32 + (ulong)kb;
          As_sum[cbuf][row_t] = A_sum_i32[s_off] + A_sum_i32[s_off + 1ul];
        } else {
          As_sum[cbuf][row_t] = 0;
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);

      const uint kg = kb >> 1;
      __attribute__((opencl_unroll_hint(1)))
      for (uint j = 0u; j < 2u; ++j) {
        const uint nb = min((n0 >> 3) + j, nb_cnt - 1u);
        __global const uint* Bp = B_p1 + (ulong)nb * (ulong)K32 * 48ul;
        const ulong boff0 = (ulong)kb * 48ul;
        const int8 b_k0 = unpack_w6_xe_k32(intel_sub_group_block_read4(Bp + boff0),
                                           intel_sub_group_block_read2(Bp + boff0 + 32ul));
        const ulong boff1 = boff0 + 48ul;
        const int8 b_k1 = unpack_w6_xe_k32(intel_sub_group_block_read4(Bp + boff1),
                                           intel_sub_group_block_read2(Bp + boff1 + 32ul));
        const ushort sw = B_sc[soa_sg8_idx(nb, kg, num_kg, lane)];
        const float sc = decode_w6_scale(sw, has_zp);
        const int z4 = decode_w6_zs(sw, has_zp) * 4;

        float8 f0, f1;
        {
          const int8 a0_0 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][0][0]));
          const int8 a1_0 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][1][0]));
          int8 s0 = intel_sub_group_i8_i8_matrix_mad_k32(a0_0, b_k0, (int8)(0));
          int8 s1 = intel_sub_group_i8_i8_matrix_mad_k32(a1_0, b_k0, (int8)(0));
          const int8 a0_1 = as_int8(intel_sub_group_block_read8(&As[cbuf][1][0][0]));
          const int8 a1_1 = as_int8(intel_sub_group_block_read8(&As[cbuf][1][1][0]));
          s0 = intel_sub_group_i8_i8_matrix_mad_k32(a0_1, b_k1, s0);
          s1 = intel_sub_group_i8_i8_matrix_mad_k32(a1_1, b_k1, s1);
          if (has_zp != 0u) {
            s0 -= vload8(0, &As_sum[cbuf][0]) * z4;
            s1 -= vload8(0, &As_sum[cbuf][8]) * z4;
          }
          f0 = convert_float8(s0);
          f1 = convert_float8(s1);
        }
        if (j == 0u) {
          c00 = fma(f0, sc, c00);
          c10 = fma(f1, sc, c10);
        } else {
          c01 = fma(f0, sc, c01);
          c11 = fma(f1, sc, c11);
        }

        float8 f2, f3;
        {
          const int8 a2_0 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][2][0]));
          const int8 a3_0 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][3][0]));
          int8 s2 = intel_sub_group_i8_i8_matrix_mad_k32(a2_0, b_k0, (int8)(0));
          int8 s3 = intel_sub_group_i8_i8_matrix_mad_k32(a3_0, b_k0, (int8)(0));
          const int8 a2_1 = as_int8(intel_sub_group_block_read8(&As[cbuf][1][2][0]));
          const int8 a3_1 = as_int8(intel_sub_group_block_read8(&As[cbuf][1][3][0]));
          s2 = intel_sub_group_i8_i8_matrix_mad_k32(a2_1, b_k1, s2);
          s3 = intel_sub_group_i8_i8_matrix_mad_k32(a3_1, b_k1, s3);
          if (has_zp != 0u) {
            s2 -= vload8(0, &As_sum[cbuf][16]) * z4;
            s3 -= vload8(0, &As_sum[cbuf][24]) * z4;
          }
          f2 = convert_float8(s2);
          f3 = convert_float8(s3);
        }
        if (j == 0u) {
          c20 = fma(f2, sc, c20);
          c30 = fma(f3, sc, c30);
        } else {
          c21 = fma(f2, sc, c21);
          c31 = fma(f3, sc, c31);
        }
      }
    }
  } else {
    __attribute__((opencl_unroll_hint(1)))
    for (uint kb = 0u; kb < K32; ++kb) {
      const uint cbuf = kb & 1u;
      const uint k4_base = kb * 8u;

      #pragma unroll
      for (uint r = 0u; r < 8u; ++r) {
        const uint mr = r_base + r;
        As[cbuf][0][sg][r * 8u + lane] =
            (mr < M) ? A_i8[(ulong)mr * (ulong)K4 + k4_base + lane] : 0u;
      }
      if (has_zp != 0u) {
        const uint mr_s = m0 + row_t;
        As_sum[cbuf][row_t] = (mr_s < M) ? A_sum_i32[(ulong)mr_s * (ulong)K32 + (ulong)kb] : 0;
      }
      barrier(CLK_LOCAL_MEM_FENCE);

      __attribute__((opencl_unroll_hint(1)))
      for (uint j = 0u; j < 2u; ++j) {
        const uint nb = min((n0 >> 3) + j, nb_cnt - 1u);
        __global const uint* Bp = B_p1 + (ulong)nb * (ulong)K32 * 48ul;
        const ulong boff = (ulong)kb * 48ul;
        const int8 b_k0 = unpack_w6_xe_k32(intel_sub_group_block_read4(Bp + boff),
                                           intel_sub_group_block_read2(Bp + boff + 32ul));
        const ushort sw = B_sc[soa_sg8_idx(nb, kb, num_kg, lane)];
        const float sc = decode_w6_scale(sw, has_zp);
        const int z4 = decode_w6_zs(sw, has_zp) * 4;

        float8 f0, f1;
        {
          const int8 a0 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][0][0]));
          const int8 a1 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][1][0]));
          int8 s0 = intel_sub_group_i8_i8_matrix_mad_k32(a0, b_k0, (int8)(0));
          int8 s1 = intel_sub_group_i8_i8_matrix_mad_k32(a1, b_k0, (int8)(0));
          if (has_zp != 0u) {
            s0 -= vload8(0, &As_sum[cbuf][0]) * z4;
            s1 -= vload8(0, &As_sum[cbuf][8]) * z4;
          }
          f0 = convert_float8(s0);
          f1 = convert_float8(s1);
        }
        if (j == 0u) {
          c00 = fma(f0, sc, c00);
          c10 = fma(f1, sc, c10);
        } else {
          c01 = fma(f0, sc, c01);
          c11 = fma(f1, sc, c11);
        }

        float8 f2, f3;
        {
          const int8 a2 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][2][0]));
          const int8 a3 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][3][0]));
          int8 s2 = intel_sub_group_i8_i8_matrix_mad_k32(a2, b_k0, (int8)(0));
          int8 s3 = intel_sub_group_i8_i8_matrix_mad_k32(a3, b_k0, (int8)(0));
          if (has_zp != 0u) {
            s2 -= vload8(0, &As_sum[cbuf][16]) * z4;
            s3 -= vload8(0, &As_sum[cbuf][24]) * z4;
          }
          f2 = convert_float8(s2);
          f3 = convert_float8(s3);
        }
        if (j == 0u) {
          c20 = fma(f2, sc, c20);
          c30 = fma(f3, sc, c30);
        } else {
          c21 = fma(f2, sc, c21);
          c31 = fma(f3, sc, c31);
        }
      }
    }
  }

  const float8 as0 = load_a_scale8(A_scale, m0,  0u, M);
  const float8 as1 = load_a_scale8(A_scale, m0,  8u, M);
  const float8 as2 = load_a_scale8(A_scale, m0, 16u, M);
  const float8 as3 = load_a_scale8(A_scale, m0, 24u, M);
  const uint cn = n0 + lane;
  STORE_TILE_8X8_SCALED(C, m0,  0u, cn + 0u, M, N, c00, as0, alpha_eff, beta);
  STORE_TILE_8X8_SCALED(C, m0,  0u, cn + 8u, M, N, c01, as0, alpha_eff, beta);
  STORE_TILE_8X8_SCALED(C, m0,  8u, cn + 0u, M, N, c10, as1, alpha_eff, beta);
  STORE_TILE_8X8_SCALED(C, m0,  8u, cn + 8u, M, N, c11, as1, alpha_eff, beta);
  STORE_TILE_8X8_SCALED(C, m0, 16u, cn + 0u, M, N, c20, as2, alpha_eff, beta);
  STORE_TILE_8X8_SCALED(C, m0, 16u, cn + 8u, M, N, c21, as2, alpha_eff, beta);
  STORE_TILE_8X8_SCALED(C, m0, 24u, cn + 0u, M, N, c30, as3, alpha_eff, beta);
  STORE_TILE_8X8_SCALED(C, m0, 24u, cn + 8u, M, N, c31, as3, alpha_eff, beta);
}

// 4-SG (32 threads/WG) BM=32, BN=128 native INT8 XMX (dpas.8x8x32) for W6_XE (gs in {32, 64})
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_w6_xe_xmx_bn128(__global const uchar* __restrict__ W,
                                   __global const uint* __restrict__ A_i8,
                                   __global const float* __restrict__ A_scale,
                                   __global const int* __restrict__ A_sum_i32,
                                   __global float* __restrict__ C,
                                   uint M,
                                   uint N,
                                   uint K_pad,
                                   uint gs,
                                   uint has_zp,
                                   float alpha_eff,
                                   float beta) {
  __local uint As[2][2][4][64];
  __local int As_sum[2][32];

  const uint by = get_group_id(0);
  const uint bx = get_group_id(1);
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint row_t = sg * 8u + lane;

  const uint m0 = by * 32u;
  const uint n0 = bx * 128u + sg * 32u;
  const uint K4 = K_pad >> 2;
  const uint K32 = K_pad >> 5;
  const uint eff_gs = (gs == 32u) ? 32u : 64u;
  const uint num_kg = K_pad / eff_gs;
  const uint nb_cnt = (N + 7u) >> 3;

  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 192ul;
  __global const uint* B_p1 = (__global const uint*)W;
  __global const ushort* B_sc = (__global const ushort*)(W + p1_bytes);

  float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f), c02 = (float8)(0.0f), c03 = (float8)(0.0f);
  float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f), c12 = (float8)(0.0f), c13 = (float8)(0.0f);
  float8 c20 = (float8)(0.0f), c21 = (float8)(0.0f), c22 = (float8)(0.0f), c23 = (float8)(0.0f);
  float8 c30 = (float8)(0.0f), c31 = (float8)(0.0f), c32 = (float8)(0.0f), c33 = (float8)(0.0f);

  const uint r_base = m0 + sg * 8u;
  if (eff_gs == 64u) {
    const uint K32_even = K32 & ~1u;
    __attribute__((opencl_unroll_hint(1)))
    for (uint kb = 0u; kb < K32_even; kb += 2u) {
      const uint cbuf = (kb >> 1) & 1u;
      const uint k4_base = kb * 8u;

      #pragma unroll
      for (uint r = 0u; r < 8u; ++r) {
        const uint mr = r_base + r;
        if (mr < M) {
          __global const uint* ar = A_i8 + (ulong)mr * (ulong)K4 + k4_base;
          As[cbuf][0][sg][r * 8u + lane] = ar[lane];
          As[cbuf][1][sg][r * 8u + lane] = ar[8u + lane];
        } else {
          As[cbuf][0][sg][r * 8u + lane] = 0u;
          As[cbuf][1][sg][r * 8u + lane] = 0u;
        }
      }
      if (has_zp != 0u) {
        const uint mr_s = m0 + row_t;
        if (mr_s < M) {
          const ulong s_off = (ulong)mr_s * (ulong)K32 + (ulong)kb;
          As_sum[cbuf][row_t] = A_sum_i32[s_off] + A_sum_i32[s_off + 1ul];
        } else {
          As_sum[cbuf][row_t] = 0;
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);

      const uint kg = kb >> 1;
      __attribute__((opencl_unroll_hint(1)))
      for (uint j = 0u; j < 4u; ++j) {
        const uint nb = min((n0 >> 3) + j, nb_cnt - 1u);
        __global const uint* Bp = B_p1 + (ulong)nb * (ulong)K32 * 48ul;
        const ulong boff0 = (ulong)kb * 48ul;
        const int8 b_k0 = unpack_w6_xe_k32(intel_sub_group_block_read4(Bp + boff0),
                                           intel_sub_group_block_read2(Bp + boff0 + 32ul));
        const ulong boff1 = boff0 + 48ul;
        const int8 b_k1 = unpack_w6_xe_k32(intel_sub_group_block_read4(Bp + boff1),
                                           intel_sub_group_block_read2(Bp + boff1 + 32ul));
        const ushort sw = B_sc[soa_sg8_idx(nb, kg, num_kg, lane)];
        const float sc = decode_w6_scale(sw, has_zp);
        const int z4 = decode_w6_zs(sw, has_zp) * 4;

        float8 f0, f1;
        {
          const int8 a0_0 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][0][0]));
          const int8 a1_0 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][1][0]));
          int8 s0 = intel_sub_group_i8_i8_matrix_mad_k32(a0_0, b_k0, (int8)(0));
          int8 s1 = intel_sub_group_i8_i8_matrix_mad_k32(a1_0, b_k0, (int8)(0));
          const int8 a0_1 = as_int8(intel_sub_group_block_read8(&As[cbuf][1][0][0]));
          const int8 a1_1 = as_int8(intel_sub_group_block_read8(&As[cbuf][1][1][0]));
          s0 = intel_sub_group_i8_i8_matrix_mad_k32(a0_1, b_k1, s0);
          s1 = intel_sub_group_i8_i8_matrix_mad_k32(a1_1, b_k1, s1);
          if (has_zp != 0u) {
            s0 -= vload8(0, &As_sum[cbuf][0]) * z4;
            s1 -= vload8(0, &As_sum[cbuf][8]) * z4;
          }
          f0 = convert_float8(s0);
          f1 = convert_float8(s1);
        }
        if (j == 0u) {
          c00 = fma(f0, sc, c00);
          c10 = fma(f1, sc, c10);
        } else if (j == 1u) {
          c01 = fma(f0, sc, c01);
          c11 = fma(f1, sc, c11);
        } else if (j == 2u) {
          c02 = fma(f0, sc, c02);
          c12 = fma(f1, sc, c12);
        } else {
          c03 = fma(f0, sc, c03);
          c13 = fma(f1, sc, c13);
        }

        float8 f2, f3;
        {
          const int8 a2_0 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][2][0]));
          const int8 a3_0 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][3][0]));
          int8 s2 = intel_sub_group_i8_i8_matrix_mad_k32(a2_0, b_k0, (int8)(0));
          int8 s3 = intel_sub_group_i8_i8_matrix_mad_k32(a3_0, b_k0, (int8)(0));
          const int8 a2_1 = as_int8(intel_sub_group_block_read8(&As[cbuf][1][2][0]));
          const int8 a3_1 = as_int8(intel_sub_group_block_read8(&As[cbuf][1][3][0]));
          s2 = intel_sub_group_i8_i8_matrix_mad_k32(a2_1, b_k1, s2);
          s3 = intel_sub_group_i8_i8_matrix_mad_k32(a3_1, b_k1, s3);
          if (has_zp != 0u) {
            s2 -= vload8(0, &As_sum[cbuf][16]) * z4;
            s3 -= vload8(0, &As_sum[cbuf][24]) * z4;
          }
          f2 = convert_float8(s2);
          f3 = convert_float8(s3);
        }
        if (j == 0u) {
          c20 = fma(f2, sc, c20);
          c30 = fma(f3, sc, c30);
        } else if (j == 1u) {
          c21 = fma(f2, sc, c21);
          c31 = fma(f3, sc, c31);
        } else if (j == 2u) {
          c22 = fma(f2, sc, c22);
          c32 = fma(f3, sc, c32);
        } else {
          c23 = fma(f2, sc, c23);
          c33 = fma(f3, sc, c33);
        }
      }
    }
  } else {
    __attribute__((opencl_unroll_hint(1)))
    for (uint kb = 0u; kb < K32; ++kb) {
      const uint cbuf = kb & 1u;
      const uint k4_base = kb * 8u;

      #pragma unroll
      for (uint r = 0u; r < 8u; ++r) {
        const uint mr = r_base + r;
        As[cbuf][0][sg][r * 8u + lane] =
            (mr < M) ? A_i8[(ulong)mr * (ulong)K4 + k4_base + lane] : 0u;
      }
      if (has_zp != 0u) {
        const uint mr_s = m0 + row_t;
        As_sum[cbuf][row_t] = (mr_s < M) ? A_sum_i32[(ulong)mr_s * (ulong)K32 + (ulong)kb] : 0;
      }
      barrier(CLK_LOCAL_MEM_FENCE);

      __attribute__((opencl_unroll_hint(1)))
      for (uint j = 0u; j < 4u; ++j) {
        const uint nb = min((n0 >> 3) + j, nb_cnt - 1u);
        __global const uint* Bp = B_p1 + (ulong)nb * (ulong)K32 * 48ul;
        const ulong boff = (ulong)kb * 48ul;
        const int8 b_k0 = unpack_w6_xe_k32(intel_sub_group_block_read4(Bp + boff),
                                           intel_sub_group_block_read2(Bp + boff + 32ul));
        const ushort sw = B_sc[soa_sg8_idx(nb, kb, num_kg, lane)];
        const float sc = decode_w6_scale(sw, has_zp);
        const int z4 = decode_w6_zs(sw, has_zp) * 4;

        float8 f0, f1;
        {
          const int8 a0 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][0][0]));
          const int8 a1 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][1][0]));
          int8 s0 = intel_sub_group_i8_i8_matrix_mad_k32(a0, b_k0, (int8)(0));
          int8 s1 = intel_sub_group_i8_i8_matrix_mad_k32(a1, b_k0, (int8)(0));
          if (has_zp != 0u) {
            s0 -= vload8(0, &As_sum[cbuf][0]) * z4;
            s1 -= vload8(0, &As_sum[cbuf][8]) * z4;
          }
          f0 = convert_float8(s0);
          f1 = convert_float8(s1);
        }
        if (j == 0u) {
          c00 = fma(f0, sc, c00);
          c10 = fma(f1, sc, c10);
        } else if (j == 1u) {
          c01 = fma(f0, sc, c01);
          c11 = fma(f1, sc, c11);
        } else if (j == 2u) {
          c02 = fma(f0, sc, c02);
          c12 = fma(f1, sc, c12);
        } else {
          c03 = fma(f0, sc, c03);
          c13 = fma(f1, sc, c13);
        }

        float8 f2, f3;
        {
          const int8 a2 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][2][0]));
          const int8 a3 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][3][0]));
          int8 s2 = intel_sub_group_i8_i8_matrix_mad_k32(a2, b_k0, (int8)(0));
          int8 s3 = intel_sub_group_i8_i8_matrix_mad_k32(a3, b_k0, (int8)(0));
          if (has_zp != 0u) {
            s2 -= vload8(0, &As_sum[cbuf][16]) * z4;
            s3 -= vload8(0, &As_sum[cbuf][24]) * z4;
          }
          f2 = convert_float8(s2);
          f3 = convert_float8(s3);
        }
        if (j == 0u) {
          c20 = fma(f2, sc, c20);
          c30 = fma(f3, sc, c30);
        } else if (j == 1u) {
          c21 = fma(f2, sc, c21);
          c31 = fma(f3, sc, c31);
        } else if (j == 2u) {
          c22 = fma(f2, sc, c22);
          c32 = fma(f3, sc, c32);
        } else {
          c23 = fma(f2, sc, c23);
          c33 = fma(f3, sc, c33);
        }
      }
    }
  }

  const float8 as0 = load_a_scale8(A_scale, m0,  0u, M);
  const float8 as1 = load_a_scale8(A_scale, m0,  8u, M);
  const float8 as2 = load_a_scale8(A_scale, m0, 16u, M);
  const float8 as3 = load_a_scale8(A_scale, m0, 24u, M);
  const uint cn = n0 + lane;
  STORE_TILE_8X8_SCALED(C, m0,  0u, cn +  0u, M, N, c00, as0, alpha_eff, beta);
  STORE_TILE_8X8_SCALED(C, m0,  0u, cn +  8u, M, N, c01, as0, alpha_eff, beta);
  STORE_TILE_8X8_SCALED(C, m0,  0u, cn + 16u, M, N, c02, as0, alpha_eff, beta);
  STORE_TILE_8X8_SCALED(C, m0,  0u, cn + 24u, M, N, c03, as0, alpha_eff, beta);
  STORE_TILE_8X8_SCALED(C, m0,  8u, cn +  0u, M, N, c10, as1, alpha_eff, beta);
  STORE_TILE_8X8_SCALED(C, m0,  8u, cn +  8u, M, N, c11, as1, alpha_eff, beta);
  STORE_TILE_8X8_SCALED(C, m0,  8u, cn + 16u, M, N, c12, as1, alpha_eff, beta);
  STORE_TILE_8X8_SCALED(C, m0,  8u, cn + 24u, M, N, c13, as1, alpha_eff, beta);
  STORE_TILE_8X8_SCALED(C, m0, 16u, cn +  0u, M, N, c20, as2, alpha_eff, beta);
  STORE_TILE_8X8_SCALED(C, m0, 16u, cn +  8u, M, N, c21, as2, alpha_eff, beta);
  STORE_TILE_8X8_SCALED(C, m0, 16u, cn + 16u, M, N, c22, as2, alpha_eff, beta);
  STORE_TILE_8X8_SCALED(C, m0, 16u, cn + 24u, M, N, c23, as2, alpha_eff, beta);
  STORE_TILE_8X8_SCALED(C, m0, 24u, cn +  0u, M, N, c30, as3, alpha_eff, beta);
  STORE_TILE_8X8_SCALED(C, m0, 24u, cn +  8u, M, N, c31, as3, alpha_eff, beta);
  STORE_TILE_8X8_SCALED(C, m0, 24u, cn + 16u, M, N, c32, as3, alpha_eff, beta);
  STORE_TILE_8X8_SCALED(C, m0, 24u, cn + 24u, M, N, c33, as3, alpha_eff, beta);
}

// 4-SG (32 threads/WG) BM=32, BN=64 native INT8 XMX (dpas.8x8x32) for W5_XE (gs in {32, 64})
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_w5_xe_xmx_bn64(__global const uchar* __restrict__ W,
                                  __global const uint* __restrict__ A_i8,
                                  __global const float* __restrict__ A_scale,
                                  __global const int* __restrict__ A_sum_i32,
                                  __global float* __restrict__ C,
                                  uint M,
                                  uint N,
                                  uint K_pad,
                                  uint gs,
                                  uint has_zp,
                                  float alpha_eff,
                                  float beta) {
  __local uint As[2][2][4][64];
  __local int As_sum[2][2][32];

  const uint by = get_group_id(0);
  const uint bx = get_group_id(1);
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint row_t = sg * 8u + lane;

  const uint m0 = by * 32u;
  const uint n0 = bx * 64u + sg * 16u;
  const uint K4 = K_pad >> 2;
  const uint K32 = K_pad >> 5;
  const uint K64 = K_pad >> 6;
  const uint eff_gs = (gs == 32u) ? 32u : 64u;
  const uint num_kg = K_pad / eff_gs;
  const uint nb_cnt = (N + 7u) >> 3;

  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K64 * 320ul;
  __global const uint* B_p1 = (__global const uint*)W;
  __global const ushort* B_sc = (__global const ushort*)(W + p1_bytes);

  float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f);
  float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f);
  float8 c20 = (float8)(0.0f), c21 = (float8)(0.0f);
  float8 c30 = (float8)(0.0f), c31 = (float8)(0.0f);

  const uint r_base = m0 + sg * 8u;
  __attribute__((opencl_unroll_hint(1)))
  for (uint k64 = 0u; k64 < K64; ++k64) {
    const uint cbuf = k64 & 1u;
    const uint kb = k64 * 2u;
    const uint k4_base = kb * 8u;

    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
      const uint mr = r_base + r;
      if (mr < M) {
        __global const uint* ar = A_i8 + (ulong)mr * (ulong)K4 + k4_base;
        As[cbuf][0][sg][r * 8u + lane] = ar[lane];
        As[cbuf][1][sg][r * 8u + lane] = ar[8u + lane];
      } else {
        As[cbuf][0][sg][r * 8u + lane] = 0u;
        As[cbuf][1][sg][r * 8u + lane] = 0u;
      }
    }
    if (has_zp != 0u) {
      const uint mr_s = m0 + row_t;
      if (mr_s < M) {
        const ulong s_off = (ulong)mr_s * (ulong)K32 + (ulong)kb;
        const int sm0 = A_sum_i32[s_off];
        const int sm1 = A_sum_i32[s_off + 1ul];
        if (eff_gs == 64u) {
          As_sum[cbuf][0][row_t] = sm0 + sm1;
        } else {
          As_sum[cbuf][0][row_t] = sm0;
          As_sum[cbuf][1][row_t] = sm1;
        }
      } else {
        As_sum[cbuf][0][row_t] = 0;
        As_sum[cbuf][1][row_t] = 0;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    __attribute__((opencl_unroll_hint(1)))
    for (uint j = 0u; j < 2u; ++j) {
      const uint nb = min((n0 >> 3) + j, nb_cnt - 1u);
      __global const uint* Bp = B_p1 + (ulong)nb * (ulong)K64 * 80ul;
      const ulong boff = (ulong)k64 * 80ul;
      const uint8 r8 = intel_sub_group_block_read8(Bp + boff);
      const uint2 r2 = intel_sub_group_block_read2(Bp + boff + 64ul);
      const int8 b_k0 = unpack_w5_xe_k32((uint4)(r8.s0, r8.s1, r8.s2, r8.s3), r8.s4);
      const int8 b_k1 = unpack_w5_xe_k32((uint4)(r8.s5, r8.s6, r8.s7, r2.x), r2.y);

      if (eff_gs == 64u) {
        const ushort sw = B_sc[soa_sg8_idx(nb, k64, num_kg, lane)];
        const float sc = decode_w5_scale(sw, has_zp);
        const int z8 = decode_w5_zs(sw, has_zp) * 8;

        float8 f0, f1;
        {
          const int8 a0_0 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][0][0]));
          const int8 a1_0 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][1][0]));
          int8 s0 = intel_sub_group_i8_i8_matrix_mad_k32(a0_0, b_k0, (int8)(0));
          int8 s1 = intel_sub_group_i8_i8_matrix_mad_k32(a1_0, b_k0, (int8)(0));
          const int8 a0_1 = as_int8(intel_sub_group_block_read8(&As[cbuf][1][0][0]));
          const int8 a1_1 = as_int8(intel_sub_group_block_read8(&As[cbuf][1][1][0]));
          s0 = intel_sub_group_i8_i8_matrix_mad_k32(a0_1, b_k1, s0);
          s1 = intel_sub_group_i8_i8_matrix_mad_k32(a1_1, b_k1, s1);
          if (has_zp != 0u) {
            s0 -= vload8(0, &As_sum[cbuf][0][0]) * z8;
            s1 -= vload8(0, &As_sum[cbuf][0][8]) * z8;
          }
          f0 = convert_float8(s0);
          f1 = convert_float8(s1);
        }
        if (j == 0u) {
          c00 = fma(f0, sc, c00);
          c10 = fma(f1, sc, c10);
        } else {
          c01 = fma(f0, sc, c01);
          c11 = fma(f1, sc, c11);
        }

        float8 f2, f3;
        {
          const int8 a2_0 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][2][0]));
          const int8 a3_0 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][3][0]));
          int8 s2 = intel_sub_group_i8_i8_matrix_mad_k32(a2_0, b_k0, (int8)(0));
          int8 s3 = intel_sub_group_i8_i8_matrix_mad_k32(a3_0, b_k0, (int8)(0));
          const int8 a2_1 = as_int8(intel_sub_group_block_read8(&As[cbuf][1][2][0]));
          const int8 a3_1 = as_int8(intel_sub_group_block_read8(&As[cbuf][1][3][0]));
          s2 = intel_sub_group_i8_i8_matrix_mad_k32(a2_1, b_k1, s2);
          s3 = intel_sub_group_i8_i8_matrix_mad_k32(a3_1, b_k1, s3);
          if (has_zp != 0u) {
            s2 -= vload8(0, &As_sum[cbuf][0][16]) * z8;
            s3 -= vload8(0, &As_sum[cbuf][0][24]) * z8;
          }
          f2 = convert_float8(s2);
          f3 = convert_float8(s3);
        }
        if (j == 0u) {
          c20 = fma(f2, sc, c20);
          c30 = fma(f3, sc, c30);
        } else {
          c21 = fma(f2, sc, c21);
          c31 = fma(f3, sc, c31);
        }
      } else {
        const ushort sw0 = B_sc[soa_sg8_idx(nb, kb, num_kg, lane)];
        const float sc0 = decode_w5_scale(sw0, has_zp);
        const int z8_0 = decode_w5_zs(sw0, has_zp) * 8;
        {
          const int8 a0 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][0][0]));
          const int8 a1 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][1][0]));
          int8 s0 = intel_sub_group_i8_i8_matrix_mad_k32(a0, b_k0, (int8)(0));
          int8 s1 = intel_sub_group_i8_i8_matrix_mad_k32(a1, b_k0, (int8)(0));
          if (has_zp != 0u) {
            s0 -= vload8(0, &As_sum[cbuf][0][0]) * z8_0;
            s1 -= vload8(0, &As_sum[cbuf][0][8]) * z8_0;
          }
          const float8 f0 = convert_float8(s0);
          const float8 f1 = convert_float8(s1);
          if (j == 0u) {
            c00 = fma(f0, sc0, c00);
            c10 = fma(f1, sc0, c10);
          } else {
            c01 = fma(f0, sc0, c01);
            c11 = fma(f1, sc0, c11);
          }
        }
        {
          const int8 a2 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][2][0]));
          const int8 a3 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][3][0]));
          int8 s2 = intel_sub_group_i8_i8_matrix_mad_k32(a2, b_k0, (int8)(0));
          int8 s3 = intel_sub_group_i8_i8_matrix_mad_k32(a3, b_k0, (int8)(0));
          if (has_zp != 0u) {
            s2 -= vload8(0, &As_sum[cbuf][0][16]) * z8_0;
            s3 -= vload8(0, &As_sum[cbuf][0][24]) * z8_0;
          }
          const float8 f2 = convert_float8(s2);
          const float8 f3 = convert_float8(s3);
          if (j == 0u) {
            c20 = fma(f2, sc0, c20);
            c30 = fma(f3, sc0, c30);
          } else {
            c21 = fma(f2, sc0, c21);
            c31 = fma(f3, sc0, c31);
          }
        }

        const ushort sw1 = B_sc[soa_sg8_idx(nb, kb + 1u, num_kg, lane)];
        const float sc1 = decode_w5_scale(sw1, has_zp);
        const int z8_1 = decode_w5_zs(sw1, has_zp) * 8;
        {
          const int8 a0 = as_int8(intel_sub_group_block_read8(&As[cbuf][1][0][0]));
          const int8 a1 = as_int8(intel_sub_group_block_read8(&As[cbuf][1][1][0]));
          int8 s0 = intel_sub_group_i8_i8_matrix_mad_k32(a0, b_k1, (int8)(0));
          int8 s1 = intel_sub_group_i8_i8_matrix_mad_k32(a1, b_k1, (int8)(0));
          if (has_zp != 0u) {
            s0 -= vload8(0, &As_sum[cbuf][1][0]) * z8_1;
            s1 -= vload8(0, &As_sum[cbuf][1][8]) * z8_1;
          }
          const float8 f0 = convert_float8(s0);
          const float8 f1 = convert_float8(s1);
          if (j == 0u) {
            c00 = fma(f0, sc1, c00);
            c10 = fma(f1, sc1, c10);
          } else {
            c01 = fma(f0, sc1, c01);
            c11 = fma(f1, sc1, c11);
          }
        }
        {
          const int8 a2 = as_int8(intel_sub_group_block_read8(&As[cbuf][1][2][0]));
          const int8 a3 = as_int8(intel_sub_group_block_read8(&As[cbuf][1][3][0]));
          int8 s2 = intel_sub_group_i8_i8_matrix_mad_k32(a2, b_k1, (int8)(0));
          int8 s3 = intel_sub_group_i8_i8_matrix_mad_k32(a3, b_k1, (int8)(0));
          if (has_zp != 0u) {
            s2 -= vload8(0, &As_sum[cbuf][1][16]) * z8_1;
            s3 -= vload8(0, &As_sum[cbuf][1][24]) * z8_1;
          }
          const float8 f2 = convert_float8(s2);
          const float8 f3 = convert_float8(s3);
          if (j == 0u) {
            c20 = fma(f2, sc1, c20);
            c30 = fma(f3, sc1, c30);
          } else {
            c21 = fma(f2, sc1, c21);
            c31 = fma(f3, sc1, c31);
          }
        }
      }
    }
  }

  const float8 as0 = load_a_scale8(A_scale, m0,  0u, M);
  const float8 as1 = load_a_scale8(A_scale, m0,  8u, M);
  const float8 as2 = load_a_scale8(A_scale, m0, 16u, M);
  const float8 as3 = load_a_scale8(A_scale, m0, 24u, M);
  const uint cn = n0 + lane;
  STORE_TILE_8X8_SCALED(C, m0,  0u, cn + 0u, M, N, c00, as0, alpha_eff, beta);
  STORE_TILE_8X8_SCALED(C, m0,  0u, cn + 8u, M, N, c01, as0, alpha_eff, beta);
  STORE_TILE_8X8_SCALED(C, m0,  8u, cn + 0u, M, N, c10, as1, alpha_eff, beta);
  STORE_TILE_8X8_SCALED(C, m0,  8u, cn + 8u, M, N, c11, as1, alpha_eff, beta);
  STORE_TILE_8X8_SCALED(C, m0, 16u, cn + 0u, M, N, c20, as2, alpha_eff, beta);
  STORE_TILE_8X8_SCALED(C, m0, 16u, cn + 8u, M, N, c21, as2, alpha_eff, beta);
  STORE_TILE_8X8_SCALED(C, m0, 24u, cn + 0u, M, N, c30, as3, alpha_eff, beta);
  STORE_TILE_8X8_SCALED(C, m0, 24u, cn + 8u, M, N, c31, as3, alpha_eff, beta);
}

// 4-SG (32 threads/WG) BM=32, BN=128 native INT8 XMX (dpas.8x8x32) for W5_XE (gs in {32, 64})
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_w5_xe_xmx_bn128(__global const uchar* __restrict__ W,
                                   __global const uint* __restrict__ A_i8,
                                   __global const float* __restrict__ A_scale,
                                   __global const int* __restrict__ A_sum_i32,
                                   __global float* __restrict__ C,
                                   uint M,
                                   uint N,
                                   uint K_pad,
                                   uint gs,
                                   uint has_zp,
                                   float alpha_eff,
                                   float beta) {
  __local uint As[2][2][4][64];
  __local int As_sum[2][2][32];

  const uint by = get_group_id(0);
  const uint bx = get_group_id(1);
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint row_t = sg * 8u + lane;

  const uint m0 = by * 32u;
  const uint n0 = bx * 128u + sg * 32u;
  const uint K4 = K_pad >> 2;
  const uint K32 = K_pad >> 5;
  const uint K64 = K_pad >> 6;
  const uint eff_gs = (gs == 32u) ? 32u : 64u;
  const uint num_kg = K_pad / eff_gs;
  const uint nb_cnt = (N + 7u) >> 3;

  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K64 * 320ul;
  __global const uint* B_p1 = (__global const uint*)W;
  __global const ushort* B_sc = (__global const ushort*)(W + p1_bytes);

  float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f), c02 = (float8)(0.0f), c03 = (float8)(0.0f);
  float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f), c12 = (float8)(0.0f), c13 = (float8)(0.0f);
  float8 c20 = (float8)(0.0f), c21 = (float8)(0.0f), c22 = (float8)(0.0f), c23 = (float8)(0.0f);
  float8 c30 = (float8)(0.0f), c31 = (float8)(0.0f), c32 = (float8)(0.0f), c33 = (float8)(0.0f);

  const uint r_base = m0 + sg * 8u;
  __attribute__((opencl_unroll_hint(1)))
  for (uint k64 = 0u; k64 < K64; ++k64) {
    const uint cbuf = k64 & 1u;
    const uint kb = k64 * 2u;
    const uint k4_base = kb * 8u;

    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
      const uint mr = r_base + r;
      if (mr < M) {
        __global const uint* ar = A_i8 + (ulong)mr * (ulong)K4 + k4_base;
        As[cbuf][0][sg][r * 8u + lane] = ar[lane];
        As[cbuf][1][sg][r * 8u + lane] = ar[8u + lane];
      } else {
        As[cbuf][0][sg][r * 8u + lane] = 0u;
        As[cbuf][1][sg][r * 8u + lane] = 0u;
      }
    }
    if (has_zp != 0u) {
      const uint mr_s = m0 + row_t;
      if (mr_s < M) {
        const ulong s_off = (ulong)mr_s * (ulong)K32 + (ulong)kb;
        const int sm0 = A_sum_i32[s_off];
        const int sm1 = A_sum_i32[s_off + 1ul];
        if (eff_gs == 64u) {
          As_sum[cbuf][0][row_t] = sm0 + sm1;
        } else {
          As_sum[cbuf][0][row_t] = sm0;
          As_sum[cbuf][1][row_t] = sm1;
        }
      } else {
        As_sum[cbuf][0][row_t] = 0;
        As_sum[cbuf][1][row_t] = 0;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    __attribute__((opencl_unroll_hint(1)))
    for (uint j = 0u; j < 4u; ++j) {
      const uint nb = min((n0 >> 3) + j, nb_cnt - 1u);
      __global const uint* Bp = B_p1 + (ulong)nb * (ulong)K64 * 80ul;
      const ulong boff = (ulong)k64 * 80ul;
      const uint8 r8 = intel_sub_group_block_read8(Bp + boff);
      const uint2 r2 = intel_sub_group_block_read2(Bp + boff + 64ul);
      const int8 b_k0 = unpack_w5_xe_k32((uint4)(r8.s0, r8.s1, r8.s2, r8.s3), r8.s4);
      const int8 b_k1 = unpack_w5_xe_k32((uint4)(r8.s5, r8.s6, r8.s7, r2.x), r2.y);

      if (eff_gs == 64u) {
        const ushort sw = B_sc[soa_sg8_idx(nb, k64, num_kg, lane)];
        const float sc = decode_w5_scale(sw, has_zp);
        const int z8 = decode_w5_zs(sw, has_zp) * 8;

        float8 f0, f1;
        {
          const int8 a0_0 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][0][0]));
          const int8 a1_0 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][1][0]));
          int8 s0 = intel_sub_group_i8_i8_matrix_mad_k32(a0_0, b_k0, (int8)(0));
          int8 s1 = intel_sub_group_i8_i8_matrix_mad_k32(a1_0, b_k0, (int8)(0));
          const int8 a0_1 = as_int8(intel_sub_group_block_read8(&As[cbuf][1][0][0]));
          const int8 a1_1 = as_int8(intel_sub_group_block_read8(&As[cbuf][1][1][0]));
          s0 = intel_sub_group_i8_i8_matrix_mad_k32(a0_1, b_k1, s0);
          s1 = intel_sub_group_i8_i8_matrix_mad_k32(a1_1, b_k1, s1);
          if (has_zp != 0u) {
            s0 -= vload8(0, &As_sum[cbuf][0][0]) * z8;
            s1 -= vload8(0, &As_sum[cbuf][0][8]) * z8;
          }
          f0 = convert_float8(s0);
          f1 = convert_float8(s1);
        }
        if (j == 0u) {
          c00 = fma(f0, sc, c00);
          c10 = fma(f1, sc, c10);
        } else if (j == 1u) {
          c01 = fma(f0, sc, c01);
          c11 = fma(f1, sc, c11);
        } else if (j == 2u) {
          c02 = fma(f0, sc, c02);
          c12 = fma(f1, sc, c12);
        } else {
          c03 = fma(f0, sc, c03);
          c13 = fma(f1, sc, c13);
        }

        float8 f2, f3;
        {
          const int8 a2_0 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][2][0]));
          const int8 a3_0 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][3][0]));
          int8 s2 = intel_sub_group_i8_i8_matrix_mad_k32(a2_0, b_k0, (int8)(0));
          int8 s3 = intel_sub_group_i8_i8_matrix_mad_k32(a3_0, b_k0, (int8)(0));
          const int8 a2_1 = as_int8(intel_sub_group_block_read8(&As[cbuf][1][2][0]));
          const int8 a3_1 = as_int8(intel_sub_group_block_read8(&As[cbuf][1][3][0]));
          s2 = intel_sub_group_i8_i8_matrix_mad_k32(a2_1, b_k1, s2);
          s3 = intel_sub_group_i8_i8_matrix_mad_k32(a3_1, b_k1, s3);
          if (has_zp != 0u) {
            s2 -= vload8(0, &As_sum[cbuf][0][16]) * z8;
            s3 -= vload8(0, &As_sum[cbuf][0][24]) * z8;
          }
          f2 = convert_float8(s2);
          f3 = convert_float8(s3);
        }
        if (j == 0u) {
          c20 = fma(f2, sc, c20);
          c30 = fma(f3, sc, c30);
        } else if (j == 1u) {
          c21 = fma(f2, sc, c21);
          c31 = fma(f3, sc, c31);
        } else if (j == 2u) {
          c22 = fma(f2, sc, c22);
          c32 = fma(f3, sc, c32);
        } else {
          c23 = fma(f2, sc, c23);
          c33 = fma(f3, sc, c33);
        }
      } else {
        const ushort sw0 = B_sc[soa_sg8_idx(nb, kb, num_kg, lane)];
        const float sc0 = decode_w5_scale(sw0, has_zp);
        const int z8_0 = decode_w5_zs(sw0, has_zp) * 8;
        {
          const int8 a0 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][0][0]));
          const int8 a1 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][1][0]));
          int8 s0 = intel_sub_group_i8_i8_matrix_mad_k32(a0, b_k0, (int8)(0));
          int8 s1 = intel_sub_group_i8_i8_matrix_mad_k32(a1, b_k0, (int8)(0));
          if (has_zp != 0u) {
            s0 -= vload8(0, &As_sum[cbuf][0][0]) * z8_0;
            s1 -= vload8(0, &As_sum[cbuf][0][8]) * z8_0;
          }
          const float8 f0 = convert_float8(s0);
          const float8 f1 = convert_float8(s1);
          if (j == 0u) {
            c00 = fma(f0, sc0, c00);
            c10 = fma(f1, sc0, c10);
          } else if (j == 1u) {
            c01 = fma(f0, sc0, c01);
            c11 = fma(f1, sc0, c11);
          } else if (j == 2u) {
            c02 = fma(f0, sc0, c02);
            c12 = fma(f1, sc0, c12);
          } else {
            c03 = fma(f0, sc0, c03);
            c13 = fma(f1, sc0, c13);
          }
        }
        {
          const int8 a2 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][2][0]));
          const int8 a3 = as_int8(intel_sub_group_block_read8(&As[cbuf][0][3][0]));
          int8 s2 = intel_sub_group_i8_i8_matrix_mad_k32(a2, b_k0, (int8)(0));
          int8 s3 = intel_sub_group_i8_i8_matrix_mad_k32(a3, b_k0, (int8)(0));
          if (has_zp != 0u) {
            s2 -= vload8(0, &As_sum[cbuf][0][16]) * z8_0;
            s3 -= vload8(0, &As_sum[cbuf][0][24]) * z8_0;
          }
          const float8 f2 = convert_float8(s2);
          const float8 f3 = convert_float8(s3);
          if (j == 0u) {
            c20 = fma(f2, sc0, c20);
            c30 = fma(f3, sc0, c30);
          } else if (j == 1u) {
            c21 = fma(f2, sc0, c21);
            c31 = fma(f3, sc0, c31);
          } else if (j == 2u) {
            c22 = fma(f2, sc0, c22);
            c32 = fma(f3, sc0, c32);
          } else {
            c23 = fma(f2, sc0, c23);
            c33 = fma(f3, sc0, c33);
          }
        }

        const ushort sw1 = B_sc[soa_sg8_idx(nb, kb + 1u, num_kg, lane)];
        const float sc1 = decode_w5_scale(sw1, has_zp);
        const int z8_1 = decode_w5_zs(sw1, has_zp) * 8;
        {
          const int8 a0 = as_int8(intel_sub_group_block_read8(&As[cbuf][1][0][0]));
          const int8 a1 = as_int8(intel_sub_group_block_read8(&As[cbuf][1][1][0]));
          int8 s0 = intel_sub_group_i8_i8_matrix_mad_k32(a0, b_k1, (int8)(0));
          int8 s1 = intel_sub_group_i8_i8_matrix_mad_k32(a1, b_k1, (int8)(0));
          if (has_zp != 0u) {
            s0 -= vload8(0, &As_sum[cbuf][1][0]) * z8_1;
            s1 -= vload8(0, &As_sum[cbuf][1][8]) * z8_1;
          }
          const float8 f0 = convert_float8(s0);
          const float8 f1 = convert_float8(s1);
          if (j == 0u) {
            c00 = fma(f0, sc1, c00);
            c10 = fma(f1, sc1, c10);
          } else if (j == 1u) {
            c01 = fma(f0, sc1, c01);
            c11 = fma(f1, sc1, c11);
          } else if (j == 2u) {
            c02 = fma(f0, sc1, c02);
            c12 = fma(f1, sc1, c12);
          } else {
            c03 = fma(f0, sc1, c03);
            c13 = fma(f1, sc1, c13);
          }
        }
        {
          const int8 a2 = as_int8(intel_sub_group_block_read8(&As[cbuf][1][2][0]));
          const int8 a3 = as_int8(intel_sub_group_block_read8(&As[cbuf][1][3][0]));
          int8 s2 = intel_sub_group_i8_i8_matrix_mad_k32(a2, b_k1, (int8)(0));
          int8 s3 = intel_sub_group_i8_i8_matrix_mad_k32(a3, b_k1, (int8)(0));
          if (has_zp != 0u) {
            s2 -= vload8(0, &As_sum[cbuf][1][16]) * z8_1;
            s3 -= vload8(0, &As_sum[cbuf][1][24]) * z8_1;
          }
          const float8 f2 = convert_float8(s2);
          const float8 f3 = convert_float8(s3);
          if (j == 0u) {
            c20 = fma(f2, sc1, c20);
            c30 = fma(f3, sc1, c30);
          } else if (j == 1u) {
            c21 = fma(f2, sc1, c21);
            c31 = fma(f3, sc1, c31);
          } else if (j == 2u) {
            c22 = fma(f2, sc1, c22);
            c32 = fma(f3, sc1, c32);
          } else {
            c23 = fma(f2, sc1, c23);
            c33 = fma(f3, sc1, c33);
          }
        }
      }
    }
  }

  const float8 as0 = load_a_scale8(A_scale, m0,  0u, M);
  const float8 as1 = load_a_scale8(A_scale, m0,  8u, M);
  const float8 as2 = load_a_scale8(A_scale, m0, 16u, M);
  const float8 as3 = load_a_scale8(A_scale, m0, 24u, M);
  const uint cn = n0 + lane;
  STORE_TILE_8X8_SCALED(C, m0,  0u, cn +  0u, M, N, c00, as0, alpha_eff, beta);
  STORE_TILE_8X8_SCALED(C, m0,  0u, cn +  8u, M, N, c01, as0, alpha_eff, beta);
  STORE_TILE_8X8_SCALED(C, m0,  0u, cn + 16u, M, N, c02, as0, alpha_eff, beta);
  STORE_TILE_8X8_SCALED(C, m0,  0u, cn + 24u, M, N, c03, as0, alpha_eff, beta);
  STORE_TILE_8X8_SCALED(C, m0,  8u, cn +  0u, M, N, c10, as1, alpha_eff, beta);
  STORE_TILE_8X8_SCALED(C, m0,  8u, cn +  8u, M, N, c11, as1, alpha_eff, beta);
  STORE_TILE_8X8_SCALED(C, m0,  8u, cn + 16u, M, N, c12, as1, alpha_eff, beta);
  STORE_TILE_8X8_SCALED(C, m0,  8u, cn + 24u, M, N, c13, as1, alpha_eff, beta);
  STORE_TILE_8X8_SCALED(C, m0, 16u, cn +  0u, M, N, c20, as2, alpha_eff, beta);
  STORE_TILE_8X8_SCALED(C, m0, 16u, cn +  8u, M, N, c21, as2, alpha_eff, beta);
  STORE_TILE_8X8_SCALED(C, m0, 16u, cn + 16u, M, N, c22, as2, alpha_eff, beta);
  STORE_TILE_8X8_SCALED(C, m0, 16u, cn + 24u, M, N, c23, as2, alpha_eff, beta);
  STORE_TILE_8X8_SCALED(C, m0, 24u, cn +  0u, M, N, c30, as3, alpha_eff, beta);
  STORE_TILE_8X8_SCALED(C, m0, 24u, cn +  8u, M, N, c31, as3, alpha_eff, beta);
  STORE_TILE_8X8_SCALED(C, m0, 24u, cn + 16u, M, N, c32, as3, alpha_eff, beta);
  STORE_TILE_8X8_SCALED(C, m0, 24u, cn + 24u, M, N, c33, as3, alpha_eff, beta);
}
