#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#include "xe_quant_dequant.h"

// ============================================================================
// ARCJet v1.1 T07 — Flat Adjacent m16 Tile-Parallel Grouped-MoE (256-GRF Module)
//   Contains:
//     - moe_sort_histogram_and_tiles: LPT-ordered flat adjacent m<=16 tile_desc[]
//     - moe_sort_scatter: token-expert scatter into sorted expert order
//     - moe_prep_mid_f16_to_i8: L2-resident fallback when inter_pad > 512 or non-fused
//     - FP16-dequant Quantized m16 kernels (w4_zp, q4_k, q5_k, q6_k) + q6_k fused_i8
//     - moe_weighted_reduce_f16{,_vec4}: half4 vectorized read -> FP32 weighted reduce
//   All INT8/FP16 Gate+Up (both fused 32-SG Mid_i8 and 16-SG Mid_f16) & Down kernels
//   live in xe_gemm_moe_m16.cl (compiled at 128-GRF = 2x EU occupancy, ZERO spills!).
// ============================================================================

// --- 1. Histogram + Exclusive Prefix Sum + LPT Flat Adjacent m<=tile_m Tile Partition ---
// Hot experts emit ceil(c/tile_m) adjacent tiles so all tiles of an expert launch in
// lockstep across Xe-cores -> 1x DRAM weight read shared in L2 + zero stragglers!
// tile_m=16 for bandwidth-bound native DPAS (W4_XE/W8_XE); tile_m=32 for dequant-ALU-bound
// dtypes (IQ4_XS/Q4_K/Q5_K/Q6_K) to halve per-weight unpack ALU!
__kernel void moe_sort_histogram_and_tiles(__global const uint* __restrict__ expert_ids,
                                           uint total_pairs,
                                           uint tile_m,
                                           __global uint* __restrict__ expert_cursors,
                                           __global uint4* __restrict__ tile_desc,
                                           __global uint* __restrict__ tile_count_out) {
  __local uint counts[256];
  __local uint scan_arr[5][256];   // 0: offsets, 1..4: bucket 0..3 tile counts -> exclusive scan
  __local uint blk_sum[5][16];
  __local uint tot[5];

  const uint lid = get_local_id(0);
  counts[lid] = 0u;
  barrier(CLK_LOCAL_MEM_FENCE);

  for (uint p = lid; p < total_pairs; p += 256u) {
    const uint e = expert_ids[p];
    if (e < 256u) {
      atomic_inc(&counts[e]);
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  const bool persistent = (tile_m == 0xFFFFFFFFu);
  const uint tm = persistent ? 0x7FFFFFFFu : ((tile_m >= 64u) ? 64u : ((tile_m >= 32u) ? 32u : 16u));
  const uint c = counts[lid];
  const uint nt_e = (c == 0u) ? 0u : (persistent ? 1u : ((c + tm - 1u) / tm));
  scan_arr[0][lid] = c;
  scan_arr[1][lid] = (c > 64u) ? nt_e : 0u;
  scan_arr[2][lid] = (c > 32u && c <= 64u) ? nt_e : 0u;
  scan_arr[3][lid] = (c > 16u && c <= 32u) ? nt_e : 0u;
  scan_arr[4][lid] = (c > 0u && c <= 16u) ? 1u : 0u;
  barrier(CLK_LOCAL_MEM_FENCE);

  // Parallel 16-block exclusive scan across all 5 arrays (80 threads active in parallel).
  if (lid < 80u) {
    const uint arr = lid >> 4;
    const uint blk = lid & 15u;
    const uint base = blk * 16u;
    uint acc = 0u;
    for (uint i = 0u; i < 16u; ++i) {
      const uint v = scan_arr[arr][base + i];
      scan_arr[arr][base + i] = acc;
      acc += v;
    }
    blk_sum[arr][blk] = acc;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  if (lid < 5u) {
    uint acc = 0u;
    for (uint b = 0u; b < 16u; ++b) {
      const uint v = blk_sum[lid][b];
      blk_sum[lid][b] = acc;
      acc += v;
    }
    tot[lid] = acc;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  const uint blk = lid >> 4;
  const uint off_e = scan_arr[0][lid] + blk_sum[0][blk];
  expert_cursors[lid] = off_e;

  if (c > 0u) {
    const uint bk = (c > 64u) ? 0u : ((c > 32u) ? 1u : ((c > 16u) ? 2u : 3u));
    uint base_nt = 0u;
    if (bk >= 1u) base_nt += tot[1];
    if (bk >= 2u) base_nt += tot[2];
    if (bk >= 3u) base_nt += tot[3];
    const uint tpos = base_nt + scan_arr[bk + 1u][lid] + blk_sum[bk + 1u][blk];
    if (persistent) {
      tile_desc[tpos] = (uint4)(lid, off_e, c, 0u);
    } else {
      for (uint k = 0u; k < nt_e; ++k) {
        const uint m = k * tm;
        tile_desc[tpos + k] = (uint4)(lid, off_e + m, min(tm, c - m), 0u);
      }
    }
  }
  if (lid == 0u) {
    tile_count_out[0] = tot[1] + tot[2] + tot[3] + tot[4];
  }
}

// --- 2. Scatter token indices into sorted expert order ---
__kernel void moe_sort_scatter(__global const uint* __restrict__ expert_ids,
                               uint total_pairs,
                               uint top_k,
                               __global uint* __restrict__ expert_cursors,
                               __global uint* __restrict__ sorted_token_ids,
                               __global uint* __restrict__ inv_pos) {
  const uint p = get_global_id(0);
  if (p >= total_pairs) return;
  const uint e = expert_ids[p];
  if (e >= 256u) {
    inv_pos[p] = 0xFFFFFFFFu;
    return;
  }
  const uint pos = atomic_inc(&expert_cursors[e]);
  sorted_token_ids[pos] = p / top_k;
  inv_pos[p] = pos;
}

// --- 3. 1-pass L2-resident Mid_f16 -> Mid_i8 + per-row Mid_scale (fallback when non-fused) ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void moe_prep_mid_f16_to_i8(__global const uint* __restrict__ Mid_f16,
                                     __global uint* __restrict__ Mid_i8,
                                     __global float* __restrict__ Mid_scale,
                                     uint P,
                                     uint K_pad) {
  const uint row_idx = get_group_id(0);
  if (row_idx >= P) return;
  const uint lid = get_local_id(0);
  const uint lsz = get_local_size(0);
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();

  __local float sg_max[8];
  const uint k_pad4 = K_pad >> 2;
  __global const uint2* src2 = (__global const uint2*)(Mid_f16 + (ulong)row_idx * (ulong)(K_pad >> 1));
  __global uint* dst = Mid_i8 + (ulong)row_idx * (ulong)k_pad4;

  if (k_pad4 <= lsz * 4u) {
    float4 r0 = (float4)(0.0f), r1 = (float4)(0.0f), r2 = (float4)(0.0f), r3 = (float4)(0.0f);
    if (lid + 0u * lsz < k_pad4) {
      const uint2 u = src2[lid + 0u * lsz];
      const half2 h0 = as_half2(u.x), h1 = as_half2(u.y);
      r0 = (float4)((float)h0.x, (float)h0.y, (float)h1.x, (float)h1.y);
    }
    if (lid + 1u * lsz < k_pad4) {
      const uint2 u = src2[lid + 1u * lsz];
      const half2 h0 = as_half2(u.x), h1 = as_half2(u.y);
      r1 = (float4)((float)h0.x, (float)h0.y, (float)h1.x, (float)h1.y);
    }
    if (lid + 2u * lsz < k_pad4) {
      const uint2 u = src2[lid + 2u * lsz];
      const half2 h0 = as_half2(u.x), h1 = as_half2(u.y);
      r2 = (float4)((float)h0.x, (float)h0.y, (float)h1.x, (float)h1.y);
    }
    if (lid + 3u * lsz < k_pad4) {
      const uint2 u = src2[lid + 3u * lsz];
      const half2 h0 = as_half2(u.x), h1 = as_half2(u.y);
      r3 = (float4)((float)h0.x, (float)h0.y, (float)h1.x, (float)h1.y);
    }
    const float4 vmax4 = fmax(fmax(fabs(r0), fabs(r1)), fmax(fabs(r2), fabs(r3)));
    const float smax = sub_group_reduce_max(fmax(fmax(vmax4.x, vmax4.y), fmax(vmax4.z, vmax4.w)));
    if (lane == 0u) sg_max[sg] = smax;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg == 0u) {
      const uint nsg = lsz >> 3;
      const float rmax = sub_group_reduce_max((lane < nsg) ? sg_max[lane] : 0.0f);
      if (lane == 0u) {
        sg_max[0] = rmax;
        Mid_scale[row_idx] = (rmax > 0.0f) ? (rmax * (1.0f / 127.0f)) : 0.0f;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float rmax = sg_max[0];
    const float inv_sc = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
    if (lid + 0u * lsz < k_pad4) dst[lid + 0u * lsz] = as_uint(convert_char4_sat_rte(r0 * inv_sc));
    if (lid + 1u * lsz < k_pad4) dst[lid + 1u * lsz] = as_uint(convert_char4_sat_rte(r1 * inv_sc));
    if (lid + 2u * lsz < k_pad4) dst[lid + 2u * lsz] = as_uint(convert_char4_sat_rte(r2 * inv_sc));
    if (lid + 3u * lsz < k_pad4) dst[lid + 3u * lsz] = as_uint(convert_char4_sat_rte(r3 * inv_sc));
    return;
  }

  float4 vmax4 = (float4)(0.0f);
  for (uint k4 = lid; k4 < k_pad4; k4 += lsz) {
    const uint2 u = src2[k4];
    const half2 h0 = as_half2(u.x), h1 = as_half2(u.y);
    vmax4 = fmax(vmax4, fabs((float4)((float)h0.x, (float)h0.y, (float)h1.x, (float)h1.y)));
  }
  const float smax = sub_group_reduce_max(fmax(fmax(vmax4.x, vmax4.y), fmax(vmax4.z, vmax4.w)));
  if (lane == 0u) sg_max[sg] = smax;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (sg == 0u) {
    const uint nsg = lsz >> 3;
    const float rmax = sub_group_reduce_max((lane < nsg) ? sg_max[lane] : 0.0f);
    if (lane == 0u) {
      sg_max[0] = rmax;
      Mid_scale[row_idx] = (rmax > 0.0f) ? (rmax * (1.0f / 127.0f)) : 0.0f;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const float rmax = sg_max[0];
  const float inv_sc = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
  for (uint k4 = lid; k4 < k_pad4; k4 += lsz) {
    const uint2 u = src2[k4];
    const half2 h0 = as_half2(u.x), h1 = as_half2(u.y);
    const float4 fv = (float4)((float)h0.x, (float)h0.y, (float)h1.x, (float)h1.y);
    dst[k4] = as_uint(convert_char4_sat_rte(fv * inv_sc));
  }
}

// ============================================================================
// Shared Epilogue Macros & FP16-Dequant Helpers
// ============================================================================

#define MOE_STORE_MID_8X8_F16_UNSCALED(Mid_u, m0, row_off, m_cnt, cn, N, N_pad, gv, uv) \
  do { \
    if ((cn) < (N_pad)) { \
      float8 _s = (float8)(0.0f); \
      if ((cn) < (N)) { \
        const float8 _g = (gv); \
        _s = (_g / ((float8)(1.0f) + exp(-_g))) * (uv); \
      } \
      const uint _r0 = (row_off); \
      __global half* _p = (__global half*)(Mid_u) + (ulong)((m0) + _r0) * (ulong)(N_pad) + (ulong)(cn); \
      if (_r0 + 7u < (m_cnt)) { \
        _p[0u * (N_pad)] = (half)_s.s0; _p[1u * (N_pad)] = (half)_s.s1; \
        _p[2u * (N_pad)] = (half)_s.s2; _p[3u * (N_pad)] = (half)_s.s3; \
        _p[4u * (N_pad)] = (half)_s.s4; _p[5u * (N_pad)] = (half)_s.s5; \
        _p[6u * (N_pad)] = (half)_s.s6; _p[7u * (N_pad)] = (half)_s.s7; \
      } else { \
        if (_r0 + 0u < (m_cnt)) _p[0u * (N_pad)] = (half)_s.s0; \
        if (_r0 + 1u < (m_cnt)) _p[1u * (N_pad)] = (half)_s.s1; \
        if (_r0 + 2u < (m_cnt)) _p[2u * (N_pad)] = (half)_s.s2; \
        if (_r0 + 3u < (m_cnt)) _p[3u * (N_pad)] = (half)_s.s3; \
        if (_r0 + 4u < (m_cnt)) _p[4u * (N_pad)] = (half)_s.s4; \
        if (_r0 + 5u < (m_cnt)) _p[5u * (N_pad)] = (half)_s.s5; \
        if (_r0 + 6u < (m_cnt)) _p[6u * (N_pad)] = (half)_s.s6; \
        if (_r0 + 7u < (m_cnt)) _p[7u * (N_pad)] = (half)_s.s7; \
      } \
    } \
  } while (0)

inline float8 moe_load_sc8_idx(__global const float* sc,
                               __global const uint* stoks,
                               uint m0, uint ro, uint m_cnt) {
  return (float8)(
      (ro + 0u < m_cnt) ? sc[stoks[m0 + ro + 0u]] : 0.0f,
      (ro + 1u < m_cnt) ? sc[stoks[m0 + ro + 1u]] : 0.0f,
      (ro + 2u < m_cnt) ? sc[stoks[m0 + ro + 2u]] : 0.0f,
      (ro + 3u < m_cnt) ? sc[stoks[m0 + ro + 3u]] : 0.0f,
      (ro + 4u < m_cnt) ? sc[stoks[m0 + ro + 4u]] : 0.0f,
      (ro + 5u < m_cnt) ? sc[stoks[m0 + ro + 5u]] : 0.0f,
      (ro + 6u < m_cnt) ? sc[stoks[m0 + ro + 6u]] : 0.0f,
      (ro + 7u < m_cnt) ? sc[stoks[m0 + ro + 7u]] : 0.0f);
}

inline float8 moe_load_sc8_lin(__global const float* sc,
                               uint m0, uint ro, uint m_cnt) {
  return (float8)(
      (ro + 0u < m_cnt) ? sc[m0 + ro + 0u] : 0.0f,
      (ro + 1u < m_cnt) ? sc[m0 + ro + 1u] : 0.0f,
      (ro + 2u < m_cnt) ? sc[m0 + ro + 2u] : 0.0f,
      (ro + 3u < m_cnt) ? sc[m0 + ro + 3u] : 0.0f,
      (ro + 4u < m_cnt) ? sc[m0 + ro + 4u] : 0.0f,
      (ro + 5u < m_cnt) ? sc[m0 + ro + 5u] : 0.0f,
      (ro + 6u < m_cnt) ? sc[m0 + ro + 6u] : 0.0f,
      (ro + 7u < m_cnt) ? sc[m0 + ro + 7u] : 0.0f);
}

#define MOE_STORE_MID_8X8_F16(Mid_u, m0, row_off, m_cnt, cn, N, N_pad, gv, uv, asc) \
  do { \
    if ((cn) < (N_pad)) { \
      float8 _s = (float8)(0.0f); \
      if ((cn) < (N)) { \
        const float8 _g = (gv) * (asc); \
        const float8 _u = (uv) * (asc); \
        _s = (_g / ((float8)(1.0f) + exp(-_g))) * _u; \
      } \
      const uint _r0 = (row_off); \
      __global half* _p = (__global half*)(Mid_u) + (ulong)((m0) + _r0) * (ulong)(N_pad) + (ulong)(cn); \
      if (_r0 + 7u < (m_cnt)) { \
        _p[0u * (N_pad)] = (half)_s.s0; _p[1u * (N_pad)] = (half)_s.s1; \
        _p[2u * (N_pad)] = (half)_s.s2; _p[3u * (N_pad)] = (half)_s.s3; \
        _p[4u * (N_pad)] = (half)_s.s4; _p[5u * (N_pad)] = (half)_s.s5; \
        _p[6u * (N_pad)] = (half)_s.s6; _p[7u * (N_pad)] = (half)_s.s7; \
      } else { \
        if (_r0 + 0u < (m_cnt)) _p[0u * (N_pad)] = (half)_s.s0; \
        if (_r0 + 1u < (m_cnt)) _p[1u * (N_pad)] = (half)_s.s1; \
        if (_r0 + 2u < (m_cnt)) _p[2u * (N_pad)] = (half)_s.s2; \
        if (_r0 + 3u < (m_cnt)) _p[3u * (N_pad)] = (half)_s.s3; \
        if (_r0 + 4u < (m_cnt)) _p[4u * (N_pad)] = (half)_s.s4; \
        if (_r0 + 5u < (m_cnt)) _p[5u * (N_pad)] = (half)_s.s5; \
        if (_r0 + 6u < (m_cnt)) _p[6u * (N_pad)] = (half)_s.s6; \
        if (_r0 + 7u < (m_cnt)) _p[7u * (N_pad)] = (half)_s.s7; \
      } \
    } \
  } while (0)

#define MOE_STORE_OUT_8X8_F32(Out_f, m0, row_off, m_cnt, cn, N, cv, asc) \
  do { \
    if ((cn) < (N)) { \
      const float8 _v = (cv) * (asc); \
      const uint _r0 = (row_off); \
      __global float* _p = (Out_f) + (ulong)((m0) + _r0) * (ulong)(N) + (ulong)(cn); \
      if (_r0 + 7u < (m_cnt)) { \
        _p[0u * (N)] = _v.s0; _p[1u * (N)] = _v.s1; \
        _p[2u * (N)] = _v.s2; _p[3u * (N)] = _v.s3; \
        _p[4u * (N)] = _v.s4; _p[5u * (N)] = _v.s5; \
        _p[6u * (N)] = _v.s6; _p[7u * (N)] = _v.s7; \
      } else { \
        if (_r0 + 0u < (m_cnt)) _p[0u * (N)] = _v.s0; \
        if (_r0 + 1u < (m_cnt)) _p[1u * (N)] = _v.s1; \
        if (_r0 + 2u < (m_cnt)) _p[2u * (N)] = _v.s2; \
        if (_r0 + 3u < (m_cnt)) _p[3u * (N)] = _v.s3; \
        if (_r0 + 4u < (m_cnt)) _p[4u * (N)] = _v.s4; \
        if (_r0 + 5u < (m_cnt)) _p[5u * (N)] = _v.s5; \
        if (_r0 + 6u < (m_cnt)) _p[6u * (N)] = _v.s6; \
        if (_r0 + 7u < (m_cnt)) _p[7u * (N)] = _v.s7; \
      } \
    } \
  } while (0)

#define MOE_STORE_OUT_8X8_F32_UNSCALED(Out_f, m0, row_off, m_cnt, cn, N, cv) \
  do { \
    if ((cn) < (N)) { \
      const float8 _v = (cv); \
      const uint _r0 = (row_off); \
      __global float* _p = (Out_f) + (ulong)((m0) + _r0) * (ulong)(N) + (ulong)(cn); \
      if (_r0 + 7u < (m_cnt)) { \
        _p[0u * (N)] = _v.s0; _p[1u * (N)] = _v.s1; \
        _p[2u * (N)] = _v.s2; _p[3u * (N)] = _v.s3; \
        _p[4u * (N)] = _v.s4; _p[5u * (N)] = _v.s5; \
        _p[6u * (N)] = _v.s6; _p[7u * (N)] = _v.s7; \
      } else { \
        if (_r0 + 0u < (m_cnt)) _p[0u * (N)] = _v.s0; \
        if (_r0 + 1u < (m_cnt)) _p[1u * (N)] = _v.s1; \
        if (_r0 + 2u < (m_cnt)) _p[2u * (N)] = _v.s2; \
        if (_r0 + 3u < (m_cnt)) _p[3u * (N)] = _v.s3; \
        if (_r0 + 4u < (m_cnt)) _p[4u * (N)] = _v.s4; \
        if (_r0 + 5u < (m_cnt)) _p[5u * (N)] = _v.s5; \
        if (_r0 + 6u < (m_cnt)) _p[6u * (N)] = _v.s6; \
        if (_r0 + 7u < (m_cnt)) _p[7u * (N)] = _v.s7; \
      } \
    } \
  } while (0)

inline int moe_unpack_4nib_iq4_i8x4(uint nib16) {
  return as_int((char4)(
      kValuesIQ4NL[(nib16 >>  0u) & 0xFu],
      kValuesIQ4NL[(nib16 >>  4u) & 0xFu],
      kValuesIQ4NL[(nib16 >>  8u) & 0xFu],
      kValuesIQ4NL[(nib16 >> 12u) & 0xFu]));
}

inline int8 moe_unpack_iq4_raw_to_i8(uint4 w4) {
  return (int8)(
      moe_unpack_4nib_iq4_i8x4(w4.s0 & 0xFFFFu), moe_unpack_4nib_iq4_i8x4(w4.s0 >> 16),
      moe_unpack_4nib_iq4_i8x4(w4.s1 & 0xFFFFu), moe_unpack_4nib_iq4_i8x4(w4.s1 >> 16),
      moe_unpack_4nib_iq4_i8x4(w4.s2 & 0xFFFFu), moe_unpack_4nib_iq4_i8x4(w4.s2 >> 16),
      moe_unpack_4nib_iq4_i8x4(w4.s3 & 0xFFFFu), moe_unpack_4nib_iq4_i8x4(w4.s3 >> 16));
}

inline int4 moe_unpack_u32_nibbles_affine(uint w, half sc, half bias) {
  const half2 s2 = (half2)(sc);
  const half2 b2 = (half2)(bias);
  return (int4)(
      as_int(fma(s2, (half2)((half)((w >>  0u) & 0xFu), (half)((w >>  4u) & 0xFu)), b2)),
      as_int(fma(s2, (half2)((half)((w >>  8u) & 0xFu), (half)((w >> 12u) & 0xFu)), b2)),
      as_int(fma(s2, (half2)((half)((w >> 16u) & 0xFu), (half)((w >> 20u) & 0xFu)), b2)),
      as_int(fma(s2, (half2)((half)((w >> 24u) & 0xFu), (half)((w >> 28u) & 0xFu)), b2)));
}

inline int4 moe_unpack_u32_q5_k(uint w, uint hi8, half sc, half bias) {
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

inline int4 moe_unpack_u32_q6_k(uint w, uint c16, half sc) {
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

inline void moe_dequant_w4_zp_k32(__global const uchar* W, uint nb, uint kb,
                                  uint nb_cnt, uint K32, uint num_kg, uint gs_shift,
                                  uint lane, int8* b_lo, int8* b_hi) {
  const uint gsh = gs_shift & 0xFFu;
  const uint zp_tag = gs_shift >> 8;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)num_kg * 16ul;
  __global const uint* p1 = (__global const uint*)W;
  __global const ushort* p2 = (__global const ushort*)(W + p1_bytes);
  __global const ushort* p3 = (__global const ushort*)(W + p1_bytes + p2_bytes);
  const uint4 w4 = intel_sub_group_block_read4(p1 + ((ulong)nb * (ulong)K32 + (ulong)kb) * 32ul);
  const ulong sc_idx = soa_sg8_idx(nb, kb >> gsh, num_kg, lane);
  const ushort sw = p2[sc_idx];
  half sc;
  half bias;
  if (zp_tag == 2u) {
    const ushort sc_u16 = (ushort)((sw & 0x0FFFu) << 3);
    sc = as_half(sc_u16);
    bias = (half)(-((float)sc) * (float)(sw >> 12));
  } else if (zp_tag == 3u) {
    sc = as_half(sw);
    bias = (half)(-8.0f * (float)sc);
  } else {
    sc = as_half(sw);
    bias = -as_half(p3[sc_idx]);
  }
  const int4 d0 = moe_unpack_u32_nibbles_affine(w4.s0, sc, bias);
  const int4 d1 = moe_unpack_u32_nibbles_affine(w4.s1, sc, bias);
  const int4 d2 = moe_unpack_u32_nibbles_affine(w4.s2, sc, bias);
  const int4 d3 = moe_unpack_u32_nibbles_affine(w4.s3, sc, bias);
  *b_lo = (int8)(d0.s0, d0.s1, d0.s2, d0.s3, d1.s0, d1.s1, d1.s2, d1.s3);
  *b_hi = (int8)(d2.s0, d2.s1, d2.s2, d2.s3, d3.s0, d3.s1, d3.s2, d3.s3);
}

inline void moe_dequant_q4_k_k32(__global const uchar* W, uint nb, uint kb,
                                 uint nb_cnt, uint K32, uint num_kg, uint gs_shift,
                                 uint lane, int8* b_lo, int8* b_hi) {
  (void)num_kg; (void)gs_shift;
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
  const uint4 w4 = intel_sub_group_block_read4(p1 + ((ulong)nb * (ulong)K32 + (ulong)kb) * 32ul);
  const int4 d0 = moe_unpack_u32_nibbles_affine(w4.s0, d_sc, neg_dm);
  const int4 d1 = moe_unpack_u32_nibbles_affine(w4.s1, d_sc, neg_dm);
  const int4 d2 = moe_unpack_u32_nibbles_affine(w4.s2, d_sc, neg_dm);
  const int4 d3 = moe_unpack_u32_nibbles_affine(w4.s3, d_sc, neg_dm);
  *b_lo = (int8)(d0.s0, d0.s1, d0.s2, d0.s3, d1.s0, d1.s1, d1.s2, d1.s3);
  *b_hi = (int8)(d2.s0, d2.s1, d2.s2, d2.s3, d3.s0, d3.s1, d3.s2, d3.s3);
}

inline void moe_dequant_q5_k_k32(__global const uchar* W, uint nb, uint kb,
                                 uint nb_cnt, uint K32, uint num_kg, uint gs_shift,
                                 uint lane, int8* b_lo, int8* b_hi) {
  (void)num_kg; (void)gs_shift;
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
  const uint4 w4 = intel_sub_group_block_read4(p1 + ((ulong)nb * (ulong)K32 + (ulong)kb) * 32ul);
  const int4 d0 = moe_unpack_u32_q5_k(w4.s0, (hi_w >>  0u) & 0xFFu, d_sc, neg_dm);
  const int4 d1 = moe_unpack_u32_q5_k(w4.s1, (hi_w >>  8u) & 0xFFu, d_sc, neg_dm);
  const int4 d2 = moe_unpack_u32_q5_k(w4.s2, (hi_w >> 16u) & 0xFFu, d_sc, neg_dm);
  const int4 d3 = moe_unpack_u32_q5_k(w4.s3, (hi_w >> 24u) & 0xFFu, d_sc, neg_dm);
  *b_lo = (int8)(d0.s0, d0.s1, d0.s2, d0.s3, d1.s0, d1.s1, d1.s2, d1.s3);
  *b_hi = (int8)(d2.s0, d2.s1, d2.s2, d2.s3, d3.s0, d3.s1, d3.s2, d3.s3);
}

inline void moe_dequant_q6_k_k32(__global const uchar* W, uint nb, uint kb,
                                 uint nb_cnt, uint K32, uint num_kg, uint gs_shift,
                                 uint lane, int8* b_lo, int8* b_hi) {
  (void)num_kg; (void)gs_shift;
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
  const uint2 c2 = intel_sub_group_block_read2(p2 + ((ulong)nb * (ulong)K32 + (ulong)kb) * 16ul);
  const uint4 w4 = intel_sub_group_block_read4(p1 + ((ulong)nb * (ulong)K32 + (ulong)kb) * 32ul);
  const int4 d0 = moe_unpack_u32_q6_k(w4.s0, c2.x & 0xFFFFu, dsc0);
  const int4 d1 = moe_unpack_u32_q6_k(w4.s1, c2.x >> 16,     dsc0);
  const int4 d2 = moe_unpack_u32_q6_k(w4.s2, c2.y & 0xFFFFu, dsc1);
  const int4 d3 = moe_unpack_u32_q6_k(w4.s3, c2.y >> 16,     dsc1);
  *b_lo = (int8)(d0.s0, d0.s1, d0.s2, d0.s3, d1.s0, d1.s1, d1.s2, d1.s3);
  *b_hi = (int8)(d2.s0, d2.s1, d2.s2, d2.s3, d3.s0, d3.s1, d3.s2, d3.s3);
}

// ============================================================================
// 4. FP16-Dequant Quantized Gate+Up & Down (Flat Adjacent m16 Tiles, 256-GRF)
//    Covers W4_XE(zp), Q4_K_XE, Q5_K_XE, Q6_K_XE (plus Q6_K fused Mid_i8!).
// ============================================================================

#define DEFINE_MOE_F16Q_KERNELS(NAME, DEQUANT_FN) \
__attribute__((intel_reqd_sub_group_size(8))) \
__kernel void moe_gu_##NAME##_m16(__global const uchar* __restrict__ W_gate_exps, \
                                  __global const uchar* __restrict__ W_up_exps, \
                                  ulong gate_stride, ulong up_stride, \
                                  __global const uint* __restrict__ X_f16, \
                                  __global const uint* __restrict__ sorted_token_ids, \
                                  __global uint* __restrict__ Mid_f16, \
                                  __global const uint4* __restrict__ tile_desc, \
                                  __global const uint* __restrict__ tile_count_dev, \
                                  uint N, uint N_pad, uint K_pad, uint gs_shift) { \
  const uint bx = get_group_id(0); \
  const uint slot = get_group_id(1); \
  if (slot >= tile_count_dev[0]) return; \
  __local uint As[16][2][64]; \
  const uint4 td = tile_desc[slot]; \
  const uint eid = td.x, m0 = td.y, m_cnt = td.z; \
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id(); \
  const uint n0 = bx * 256u + sg * 16u; \
  const uint K2 = K_pad >> 1, K32 = K_pad >> 5, num_kg = K32 >> (gs_shift & 0xFFu); \
  const uint nb_cnt = (N + 7u) >> 3; \
  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u); \
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u); \
  __global const uchar* Wgb = W_gate_exps + (ulong)eid * gate_stride; \
  __global const uchar* Wub = W_up_exps + (ulong)eid * up_stride; \
  const uint tok = (sg < m_cnt) ? sorted_token_ids[m0 + sg] : 0u; \
  const uint sg_hi = sg >> 3, sg_lo = (sg & 7u) * 8u + lane; \
  float8 g00 = (float8)(0.0f), g01 = (float8)(0.0f), g10 = (float8)(0.0f), g11 = (float8)(0.0f); \
  float8 u00 = (float8)(0.0f), u01 = (float8)(0.0f), u10 = (float8)(0.0f), u11 = (float8)(0.0f); \
  for (uint kb0 = 0u; kb0 < K32; kb0 += 8u) { \
    const uint k_cnt = min(8u, K32 - kb0); \
    for (uint s = 0u; s < k_cnt * 2u; ++s) { \
      As[s][sg_hi][sg_lo] = (sg < m_cnt) ? X_f16[(ulong)tok * (ulong)K2 + (kb0 * 2u + s) * 8u + lane] : 0u; \
    } \
    barrier(CLK_LOCAL_MEM_FENCE); \
    for (uint s = 0u; s < k_cnt; ++s) { \
      const uint kb = kb0 + s; \
      const int8 a0_lo = as_int8(intel_sub_group_block_read8(&As[s * 2u + 0u][0][0])); \
      const int8 a0_hi = as_int8(intel_sub_group_block_read8(&As[s * 2u + 1u][0][0])); \
      const int8 a1_lo = (m_cnt > 8u) ? as_int8(intel_sub_group_block_read8(&As[s * 2u + 0u][1][0])) : (int8)(0); \
      const int8 a1_hi = (m_cnt > 8u) ? as_int8(intel_sub_group_block_read8(&As[s * 2u + 1u][1][0])) : (int8)(0); \
      int8 blo, bhi; \
      DEQUANT_FN(Wgb, nb0, kb, nb_cnt, K32, num_kg, gs_shift, lane, &blo, &bhi); \
      g00 = intel_sub_group_f16_f16_matrix_mad_k16(a0_lo, blo, g00); \
      if (m_cnt > 8u) g10 = intel_sub_group_f16_f16_matrix_mad_k16(a1_lo, blo, g10); \
      g00 = intel_sub_group_f16_f16_matrix_mad_k16(a0_hi, bhi, g00); \
      if (m_cnt > 8u) g10 = intel_sub_group_f16_f16_matrix_mad_k16(a1_hi, bhi, g10); \
      DEQUANT_FN(Wgb, nb1, kb, nb_cnt, K32, num_kg, gs_shift, lane, &blo, &bhi); \
      g01 = intel_sub_group_f16_f16_matrix_mad_k16(a0_lo, blo, g01); \
      if (m_cnt > 8u) g11 = intel_sub_group_f16_f16_matrix_mad_k16(a1_lo, blo, g11); \
      g01 = intel_sub_group_f16_f16_matrix_mad_k16(a0_hi, bhi, g01); \
      if (m_cnt > 8u) g11 = intel_sub_group_f16_f16_matrix_mad_k16(a1_hi, bhi, g11); \
      DEQUANT_FN(Wub, nb0, kb, nb_cnt, K32, num_kg, gs_shift, lane, &blo, &bhi); \
      u00 = intel_sub_group_f16_f16_matrix_mad_k16(a0_lo, blo, u00); \
      if (m_cnt > 8u) u10 = intel_sub_group_f16_f16_matrix_mad_k16(a1_lo, blo, u10); \
      u00 = intel_sub_group_f16_f16_matrix_mad_k16(a0_hi, bhi, u00); \
      if (m_cnt > 8u) u10 = intel_sub_group_f16_f16_matrix_mad_k16(a1_hi, bhi, u10); \
      DEQUANT_FN(Wub, nb1, kb, nb_cnt, K32, num_kg, gs_shift, lane, &blo, &bhi); \
      u01 = intel_sub_group_f16_f16_matrix_mad_k16(a0_lo, blo, u01); \
      if (m_cnt > 8u) u11 = intel_sub_group_f16_f16_matrix_mad_k16(a1_lo, blo, u11); \
      u01 = intel_sub_group_f16_f16_matrix_mad_k16(a0_hi, bhi, u01); \
      if (m_cnt > 8u) u11 = intel_sub_group_f16_f16_matrix_mad_k16(a1_hi, bhi, u11); \
    } \
    barrier(CLK_LOCAL_MEM_FENCE); \
  } \
  MOE_STORE_MID_8X8_F16_UNSCALED(Mid_f16, m0, 0u, m_cnt, n0 + 0u + lane, N, N_pad, g00, u00); \
  MOE_STORE_MID_8X8_F16_UNSCALED(Mid_f16, m0, 0u, m_cnt, n0 + 8u + lane, N, N_pad, g01, u01); \
  if (m_cnt > 8u) { \
    MOE_STORE_MID_8X8_F16_UNSCALED(Mid_f16, m0, 8u, m_cnt, n0 + 0u + lane, N, N_pad, g10, u10); \
    MOE_STORE_MID_8X8_F16_UNSCALED(Mid_f16, m0, 8u, m_cnt, n0 + 8u + lane, N, N_pad, g11, u11); \
  } \
} \
__attribute__((intel_reqd_sub_group_size(8))) \
__kernel void moe_dn_##NAME##_m16(__global const uchar* __restrict__ W_down_exps, \
                                  ulong down_stride, \
                                  __global const uint* __restrict__ Mid_f16, \
                                  __global float* __restrict__ Out_f32, \
                                  __global const uint4* __restrict__ tile_desc, \
                                  __global const uint* __restrict__ tile_count_dev, \
                                  uint N, uint K_pad, uint gs_shift) { \
  const uint bx = get_group_id(0); \
  const uint slot = get_group_id(1); \
  if (slot >= tile_count_dev[0]) return; \
  __local uint As[16][2][64]; \
  const uint4 td = tile_desc[slot]; \
  const uint eid = td.x, m0 = td.y, m_cnt = td.z; \
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id(); \
  const uint n0 = bx * 512u + sg * 32u; \
  const uint K2 = K_pad >> 1, K32 = K_pad >> 5, num_kg = K32 >> (gs_shift & 0xFFu); \
  const uint nb_cnt = (N + 7u) >> 3; \
  __global const uchar* Wdb = W_down_exps + (ulong)eid * down_stride; \
  const uint sg_hi = sg >> 3, sg_lo = (sg & 7u) * 8u + lane; \
  for (uint bi = 0u; bi < 4u; ++bi) { \
    const uint nb = min((n0 >> 3) + bi, nb_cnt - 1u); \
    float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f); \
    for (uint kb0 = 0u; kb0 < K32; kb0 += 8u) { \
      const uint k_cnt = min(8u, K32 - kb0); \
      for (uint s = 0u; s < k_cnt * 2u; ++s) { \
        As[s][sg_hi][sg_lo] = (sg < m_cnt) ? Mid_f16[(ulong)(m0 + sg) * (ulong)K2 + (kb0 * 2u + s) * 8u + lane] : 0u; \
      } \
      barrier(CLK_LOCAL_MEM_FENCE); \
      for (uint s = 0u; s < k_cnt; ++s) { \
        int8 blo, bhi; \
        DEQUANT_FN(Wdb, nb, kb0 + s, nb_cnt, K32, num_kg, gs_shift, lane, &blo, &bhi); \
        c0 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[s * 2u + 0u][0][0])), blo, c0); \
        if (m_cnt > 8u) c1 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[s * 2u + 0u][1][0])), blo, c1); \
        c0 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[s * 2u + 1u][0][0])), bhi, c0); \
        if (m_cnt > 8u) c1 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[s * 2u + 1u][1][0])), bhi, c1); \
      } \
      barrier(CLK_LOCAL_MEM_FENCE); \
    } \
    MOE_STORE_OUT_8X8_F32_UNSCALED(Out_f32, m0, 0u, m_cnt, n0 + bi * 8u + lane, N, c0); \
    if (m_cnt > 8u) MOE_STORE_OUT_8X8_F32_UNSCALED(Out_f32, m0, 8u, m_cnt, n0 + bi * 8u + lane, N, c1); \
  } \
}

DEFINE_MOE_F16Q_KERNELS(w4_zp, moe_dequant_w4_zp_k32)
DEFINE_MOE_F16Q_KERNELS(q4_k,  moe_dequant_q4_k_k32)
DEFINE_MOE_F16Q_KERNELS(q5_k,  moe_dequant_q5_k_k32)
DEFINE_MOE_F16Q_KERNELS(q6_k,  moe_dequant_q6_k_k32)

// ============================================================================
// 4B. Flat Adjacent m32 Tile-Parallel Kernels (256-GRF, 2x Dequant ALU Reuse!)
//     Used for dequant-ALU-bound dtypes (IQ4_XS, Q4_K, Q5_K, Q6_K, + mixed W8_g32).
//     Each tile has m_cnt <= 32 (ZERO serial m_off loop!).
// ============================================================================

#define DEFINE_MOE_F16Q_M32_KERNELS(NAME, DEQUANT_FN) \
__attribute__((intel_reqd_sub_group_size(8))) \
__kernel void moe_gu_##NAME##_m32(__global const uchar* __restrict__ W_gate_exps, \
                                  __global const uchar* __restrict__ W_up_exps, \
                                  ulong gate_stride, ulong up_stride, \
                                  __global const uint* __restrict__ X_f16, \
                                  __global const uint* __restrict__ sorted_token_ids, \
                                  __global uint* __restrict__ Mid_f16, \
                                  __global const uint4* __restrict__ tile_desc, \
                                  __global const uint* __restrict__ tile_count_dev, \
                                  uint N, uint N_pad, uint K_pad, uint gs_shift) { \
  const uint bx = get_group_id(0); \
  const uint slot = get_group_id(1); \
  if (slot >= tile_count_dev[0]) return; \
  __local uint As[8][4][64]; \
  const uint4 td = tile_desc[slot]; \
  const uint eid = td.x, m0 = td.y, m_cnt = td.z; \
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id(); \
  const uint n0 = bx * 256u + sg * 16u; \
  const uint K2 = K_pad >> 1, K32 = K_pad >> 5, num_kg = K32 >> (gs_shift & 0xFFu); \
  const uint nb_cnt = (N + 7u) >> 3; \
  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u); \
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u); \
  __global const uchar* Wgb = W_gate_exps + (ulong)eid * gate_stride; \
  __global const uchar* Wub = W_up_exps + (ulong)eid * up_stride; \
  const uint tok0 = (sg < m_cnt) ? sorted_token_ids[m0 + sg] : 0u; \
  const uint tok1 = (sg + 16u < m_cnt) ? sorted_token_ids[m0 + sg + 16u] : 0u; \
  const uint sg_hi = sg >> 3, sg_lo = (sg & 7u) * 8u + lane; \
  float8 g00 = (float8)(0.0f), g10 = (float8)(0.0f), g20 = (float8)(0.0f), g30 = (float8)(0.0f); \
  float8 g01 = (float8)(0.0f), g11 = (float8)(0.0f), g21 = (float8)(0.0f), g31 = (float8)(0.0f); \
  float8 u00 = (float8)(0.0f), u10 = (float8)(0.0f), u20 = (float8)(0.0f), u30 = (float8)(0.0f); \
  float8 u01 = (float8)(0.0f), u11 = (float8)(0.0f), u21 = (float8)(0.0f), u31 = (float8)(0.0f); \
  for (uint kb0 = 0u; kb0 < K32; kb0 += 4u) { \
    const uint k_cnt = min(4u, K32 - kb0); \
    for (uint s = 0u; s < k_cnt * 2u; ++s) { \
      const ulong col = (ulong)(kb0 * 2u + s) * 8ul + (ulong)lane; \
      As[s][sg_hi][sg_lo]      = (sg < m_cnt)       ? X_f16[(ulong)tok0 * (ulong)K2 + col] : 0u; \
      As[s][2u + sg_hi][sg_lo] = (sg + 16u < m_cnt) ? X_f16[(ulong)tok1 * (ulong)K2 + col] : 0u; \
    } \
    barrier(CLK_LOCAL_MEM_FENCE); \
    for (uint s = 0u; s < k_cnt; ++s) { \
      const uint kb = kb0 + s; \
      const uint s0 = s * 2u, s1 = s * 2u + 1u; \
      int8 blo, bhi; \
      DEQUANT_FN(Wgb, nb0, kb, nb_cnt, K32, num_kg, gs_shift, lane, &blo, &bhi); \
      g00 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[s0][0][0])), blo, g00); \
      if (m_cnt >  8u) g10 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[s0][1][0])), blo, g10); \
      if (m_cnt > 16u) g20 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[s0][2][0])), blo, g20); \
      if (m_cnt > 24u) g30 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[s0][3][0])), blo, g30); \
      g00 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[s1][0][0])), bhi, g00); \
      if (m_cnt >  8u) g10 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[s1][1][0])), bhi, g10); \
      if (m_cnt > 16u) g20 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[s1][2][0])), bhi, g20); \
      if (m_cnt > 24u) g30 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[s1][3][0])), bhi, g30); \
      DEQUANT_FN(Wgb, nb1, kb, nb_cnt, K32, num_kg, gs_shift, lane, &blo, &bhi); \
      g01 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[s0][0][0])), blo, g01); \
      if (m_cnt >  8u) g11 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[s0][1][0])), blo, g11); \
      if (m_cnt > 16u) g21 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[s0][2][0])), blo, g21); \
      if (m_cnt > 24u) g31 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[s0][3][0])), blo, g31); \
      g01 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[s1][0][0])), bhi, g01); \
      if (m_cnt >  8u) g11 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[s1][1][0])), bhi, g11); \
      if (m_cnt > 16u) g21 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[s1][2][0])), bhi, g21); \
      if (m_cnt > 24u) g31 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[s1][3][0])), bhi, g31); \
      DEQUANT_FN(Wub, nb0, kb, nb_cnt, K32, num_kg, gs_shift, lane, &blo, &bhi); \
      u00 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[s0][0][0])), blo, u00); \
      if (m_cnt >  8u) u10 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[s0][1][0])), blo, u10); \
      if (m_cnt > 16u) u20 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[s0][2][0])), blo, u20); \
      if (m_cnt > 24u) u30 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[s0][3][0])), blo, u30); \
      u00 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[s1][0][0])), bhi, u00); \
      if (m_cnt >  8u) u10 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[s1][1][0])), bhi, u10); \
      if (m_cnt > 16u) u20 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[s1][2][0])), bhi, u20); \
      if (m_cnt > 24u) u30 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[s1][3][0])), bhi, u30); \
      DEQUANT_FN(Wub, nb1, kb, nb_cnt, K32, num_kg, gs_shift, lane, &blo, &bhi); \
      u01 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[s0][0][0])), blo, u01); \
      if (m_cnt >  8u) u11 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[s0][1][0])), blo, u11); \
      if (m_cnt > 16u) u21 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[s0][2][0])), blo, u21); \
      if (m_cnt > 24u) u31 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[s0][3][0])), blo, u31); \
      u01 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[s1][0][0])), bhi, u01); \
      if (m_cnt >  8u) u11 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[s1][1][0])), bhi, u11); \
      if (m_cnt > 16u) u21 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[s1][2][0])), bhi, u21); \
      if (m_cnt > 24u) u31 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[s1][3][0])), bhi, u31); \
    } \
    barrier(CLK_LOCAL_MEM_FENCE); \
  } \
  MOE_STORE_MID_8X8_F16_UNSCALED(Mid_f16, m0,  0u, m_cnt, n0 + 0u + lane, N, N_pad, g00, u00); \
  MOE_STORE_MID_8X8_F16_UNSCALED(Mid_f16, m0,  0u, m_cnt, n0 + 8u + lane, N, N_pad, g01, u01); \
  if (m_cnt >  8u) { \
    MOE_STORE_MID_8X8_F16_UNSCALED(Mid_f16, m0,  8u, m_cnt, n0 + 0u + lane, N, N_pad, g10, u10); \
    MOE_STORE_MID_8X8_F16_UNSCALED(Mid_f16, m0,  8u, m_cnt, n0 + 8u + lane, N, N_pad, g11, u11); \
  } \
  if (m_cnt > 16u) { \
    MOE_STORE_MID_8X8_F16_UNSCALED(Mid_f16, m0, 16u, m_cnt, n0 + 0u + lane, N, N_pad, g20, u20); \
    MOE_STORE_MID_8X8_F16_UNSCALED(Mid_f16, m0, 16u, m_cnt, n0 + 8u + lane, N, N_pad, g21, u21); \
  } \
  if (m_cnt > 24u) { \
    MOE_STORE_MID_8X8_F16_UNSCALED(Mid_f16, m0, 24u, m_cnt, n0 + 0u + lane, N, N_pad, g30, u30); \
    MOE_STORE_MID_8X8_F16_UNSCALED(Mid_f16, m0, 24u, m_cnt, n0 + 8u + lane, N, N_pad, g31, u31); \
  } \
} \
__attribute__((intel_reqd_sub_group_size(8))) \
__kernel void moe_dn_##NAME##_m32(__global const uchar* __restrict__ W_down_exps, \
                                  ulong down_stride, \
                                  __global const uint* __restrict__ Mid_f16, \
                                  __global float* __restrict__ Out_f32, \
                                  __global const uint4* __restrict__ tile_desc, \
                                  __global const uint* __restrict__ tile_count_dev, \
                                  uint N, uint K_pad, uint gs_shift) { \
  const uint bx = get_group_id(0); \
  const uint slot = get_group_id(1); \
  if (slot >= tile_count_dev[0]) return; \
  __local uint As[16][4][64]; \
  const uint4 td = tile_desc[slot]; \
  const uint eid = td.x, m0 = td.y, m_cnt = td.z; \
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id(); \
  const uint n0 = bx * 512u + sg * 32u; \
  const uint K2 = K_pad >> 1, K32 = K_pad >> 5, num_kg = K32 >> (gs_shift & 0xFFu); \
  const uint nb_cnt = (N + 7u) >> 3; \
  __global const uchar* Wdb = W_down_exps + (ulong)eid * down_stride; \
  const uint sg_hi = sg >> 3, sg_lo = (sg & 7u) * 8u + lane; \
  for (uint bi = 0u; bi < 4u; ++bi) { \
    const uint nb = min((n0 >> 3) + bi, nb_cnt - 1u); \
    float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f), c2 = (float8)(0.0f), c3 = (float8)(0.0f); \
    for (uint kb0 = 0u; kb0 < K32; kb0 += 8u) { \
      const uint k_cnt = min(8u, K32 - kb0); \
      for (uint s = 0u; s < k_cnt * 2u; ++s) { \
        const ulong col = (ulong)(kb0 * 2u + s) * 8ul + (ulong)lane; \
        As[s][sg_hi][sg_lo]      = (sg < m_cnt)       ? Mid_f16[(ulong)(m0 + sg) * (ulong)K2 + col] : 0u; \
        As[s][2u + sg_hi][sg_lo] = (sg + 16u < m_cnt) ? Mid_f16[(ulong)(m0 + sg + 16u) * (ulong)K2 + col] : 0u; \
      } \
      barrier(CLK_LOCAL_MEM_FENCE); \
      for (uint s = 0u; s < k_cnt; ++s) { \
        int8 blo, bhi; \
        DEQUANT_FN(Wdb, nb, kb0 + s, nb_cnt, K32, num_kg, gs_shift, lane, &blo, &bhi); \
        const uint s0 = s * 2u, s1 = s * 2u + 1u; \
        c0 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[s0][0][0])), blo, c0); \
        if (m_cnt >  8u) c1 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[s0][1][0])), blo, c1); \
        if (m_cnt > 16u) c2 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[s0][2][0])), blo, c2); \
        if (m_cnt > 24u) c3 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[s0][3][0])), blo, c3); \
        c0 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[s1][0][0])), bhi, c0); \
        if (m_cnt >  8u) c1 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[s1][1][0])), bhi, c1); \
        if (m_cnt > 16u) c2 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[s1][2][0])), bhi, c2); \
        if (m_cnt > 24u) c3 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[s1][3][0])), bhi, c3); \
      } \
      barrier(CLK_LOCAL_MEM_FENCE); \
    } \
    MOE_STORE_OUT_8X8_F32_UNSCALED(Out_f32, m0,  0u, m_cnt, n0 + bi * 8u + lane, N, c0); \
    if (m_cnt >  8u) MOE_STORE_OUT_8X8_F32_UNSCALED(Out_f32, m0,  8u, m_cnt, n0 + bi * 8u + lane, N, c1); \
    if (m_cnt > 16u) MOE_STORE_OUT_8X8_F32_UNSCALED(Out_f32, m0, 16u, m_cnt, n0 + bi * 8u + lane, N, c2); \
    if (m_cnt > 24u) MOE_STORE_OUT_8X8_F32_UNSCALED(Out_f32, m0, 24u, m_cnt, n0 + bi * 8u + lane, N, c3); \
  } \
}

DEFINE_MOE_F16Q_M32_KERNELS(q4_k, moe_dequant_q4_k_k32)
DEFINE_MOE_F16Q_M32_KERNELS(q5_k, moe_dequant_q5_k_k32)
DEFINE_MOE_F16Q_M32_KERNELS(q6_k, moe_dequant_q6_k_k32)

#define _M32_ST_SLM_ROW(R, A0, A1) \
  do { \
    const half _h0 = (half)(_v0_ok ? (A0) : 0.0f); \
    const half _h1 = (half)(_v1_ok ? (A1) : 0.0f); \
    if (_p0_ok) Mid_slm[(R)][_c0] = _h0; \
    if (_p1_ok) Mid_slm[(R)][_c1] = _h1; \
    const float _mx = sub_group_reduce_max(fmax(fabs((float)_h0), fabs((float)_h1))); \
    if (lane == 0u) Row_max[(R)][sg] = _mx; \
  } while (0)

#define _M32_FLUSH_16ROWS(RBASE, GA0, GA1, UA0, UA1, GB0, GB1, UB0, UB1) \
  do { \
    { \
      const float8 _as0 = moe_load_sc8_idx(X_scale, sorted_token_ids, m0, (RBASE) + 0u, m_cnt); \
      const float8 _g0 = (GA0) * _as0, _g1 = (GA1) * _as0; \
      const float8 _s0 = (_g0 / ((float8)(1.0f) + exp(-_g0))) * ((UA0) * _as0); \
      const float8 _s1 = (_g1 / ((float8)(1.0f) + exp(-_g1))) * ((UA1) * _as0); \
      _M32_ST_SLM_ROW(0u, _s0.s0, _s1.s0); _M32_ST_SLM_ROW(1u, _s0.s1, _s1.s1); \
      _M32_ST_SLM_ROW(2u, _s0.s2, _s1.s2); _M32_ST_SLM_ROW(3u, _s0.s3, _s1.s3); \
      _M32_ST_SLM_ROW(4u, _s0.s4, _s1.s4); _M32_ST_SLM_ROW(5u, _s0.s5, _s1.s5); \
      _M32_ST_SLM_ROW(6u, _s0.s6, _s1.s6); _M32_ST_SLM_ROW(7u, _s0.s7, _s1.s7); \
    } \
    if (m_cnt > (RBASE) + 8u) { \
      const float8 _as1 = moe_load_sc8_idx(X_scale, sorted_token_ids, m0, (RBASE) + 8u, m_cnt); \
      const float8 _g0 = (GB0) * _as1, _g1 = (GB1) * _as1; \
      const float8 _s0 = (_g0 / ((float8)(1.0f) + exp(-_g0))) * ((UB0) * _as1); \
      const float8 _s1 = (_g1 / ((float8)(1.0f) + exp(-_g1))) * ((UB1) * _as1); \
      _M32_ST_SLM_ROW( 8u, _s0.s0, _s1.s0); _M32_ST_SLM_ROW( 9u, _s0.s1, _s1.s1); \
      _M32_ST_SLM_ROW(10u, _s0.s2, _s1.s2); _M32_ST_SLM_ROW(11u, _s0.s3, _s1.s3); \
      _M32_ST_SLM_ROW(12u, _s0.s4, _s1.s4); _M32_ST_SLM_ROW(13u, _s0.s5, _s1.s5); \
      _M32_ST_SLM_ROW(14u, _s0.s6, _s1.s6); _M32_ST_SLM_ROW(15u, _s0.s7, _s1.s7); \
    } \
    barrier(CLK_LOCAL_MEM_FENCE); \
    const uint _lrow = sg & 15u, _lhalf = sg >> 4; \
    if ((RBASE) + _lrow < m_cnt) { \
      float _rmax = 0.0f; \
      for (uint _i = 0u; _i < 4u; ++_i) _rmax = fmax(_rmax, Row_max[_lrow][_i * 8u + lane]); \
      _rmax = sub_group_reduce_max(_rmax); \
      if (_lhalf == 0u && lane == 0u) { \
        Mid_scale[m0 + (RBASE) + _lrow] = (_rmax > 0.0f) ? (_rmax * (1.0f / 127.0f)) : 0.0f; \
      } \
      const float _inv = (_rmax > 0.0f) ? (127.0f / _rmax) : 0.0f; \
      const uint _n_pad4 = N_pad >> 2; \
      __global uint* _dst = Mid_i8 + (ulong)(m0 + (RBASE) + _lrow) * (ulong)_n_pad4; \
      for (uint _k4 = _lhalf * 8u + lane; _k4 < _n_pad4; _k4 += 16u) { \
        const uint _b = _k4 << 2; \
        const float4 _fv = (float4)((float)Mid_slm[_lrow][_b + 0u], (float)Mid_slm[_lrow][_b + 1u], \
                                    (float)Mid_slm[_lrow][_b + 2u], (float)Mid_slm[_lrow][_b + 3u]); \
        _dst[_k4] = as_uint(convert_char4_sat_rte(_fv * _inv)); \
      } \
    } \
    barrier(CLK_LOCAL_MEM_FENCE); \
  } while (0)

// --- 4B-1. IQ4_XS_XE m32 Fused 32-SG (BN=512, gx=1) -> direct Mid_i8! ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void moe_gu_iq4_xs_fused_m32(__global const uchar* __restrict__ W_gate_exps,
                                      __global const uchar* __restrict__ W_up_exps,
                                      ulong gate_stride, ulong up_stride,
                                      __global const uint* __restrict__ X_i8,
                                      __global const float* __restrict__ X_scale,
                                      __global const uint* __restrict__ sorted_token_ids,
                                      __global uint* __restrict__ Mid_i8,
                                      __global float* __restrict__ Mid_scale,
                                      __global const uint4* __restrict__ tile_desc,
                                      __global const uint* __restrict__ tile_count_dev,
                                      uint N, uint N_pad, uint K_pad) {
  const uint slot = get_group_id(0);
  if (slot >= tile_count_dev[0]) return;
  __local uint As[8][4][64];
  __local half Mid_slm[16][512];
  __local float Row_max[16][32];
  const uint4 td = tile_desc[slot];
  const uint eid = td.x, m0 = td.y, m_cnt = td.z;
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint n0 = sg * 16u;
  const uint K4 = K_pad >> 2, K32 = K_pad >> 5, kb256 = K32 >> 3;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u);
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u);
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)K32 * 8ul;
  __global const uchar* Wgb = W_gate_exps + (ulong)eid * gate_stride;
  __global const uchar* Wub = W_up_exps + (ulong)eid * up_stride;
  __global const uint* Wgp1 = (__global const uint*)Wgb;
  __global const char* Wgp2 = (__global const char*)(Wgb + p1_bytes);
  __global const ushort* Wgp3 = (__global const ushort*)(Wgb + p1_bytes + p2_bytes);
  __global const uint* Wup1 = (__global const uint*)Wub;
  __global const char* Wup2 = (__global const char*)(Wub + p1_bytes);
  __global const ushort* Wup3 = (__global const ushort*)(Wub + p1_bytes + p2_bytes);

  const uint tok = (sg < m_cnt) ? sorted_token_ids[m0 + sg] : 0u;
  const uint r_hi = sg >> 3, r_lo = (sg & 7u) * 8u + lane;
  float8 g00 = (float8)(0.0f), g10 = (float8)(0.0f), g20 = (float8)(0.0f), g30 = (float8)(0.0f);
  float8 g01 = (float8)(0.0f), g11 = (float8)(0.0f), g21 = (float8)(0.0f), g31 = (float8)(0.0f);
  float8 u00 = (float8)(0.0f), u10 = (float8)(0.0f), u20 = (float8)(0.0f), u30 = (float8)(0.0f);
  float8 u01 = (float8)(0.0f), u11 = (float8)(0.0f), u21 = (float8)(0.0f), u31 = (float8)(0.0f);

  for (uint kb0 = 0u; kb0 < K32; kb0 += 8u) {
    const uint k_cnt = min(8u, K32 - kb0);
    for (uint s = 0u; s < k_cnt; ++s) {
      As[s][r_hi][r_lo] = (sg < m_cnt) ? X_i8[(ulong)tok * (ulong)K4 + (kb0 + s) * 8u + lane] : 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    #define IQ4_M32_1NB(P1, P2, P3, NB, C0, C1, C2, C3) \
      for (uint _s = 0u; _s < k_cnt; ++_s) { \
        const uint _kb = kb0 + _s; \
        const int8 _b = moe_unpack_iq4_raw_to_i8(intel_sub_group_block_read4((P1) + ((ulong)(NB) * (ulong)K32 + _kb) * 32ul)); \
        const float _f = u16_to_f32((P3)[soa_sg8_idx((NB), _kb >> 3, kb256, lane)]) * (float)(P2)[soa_sg8_idx((NB), _kb, K32, lane)]; \
        (C0) = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][0][0])), _b, (int8)(0))), _f, (C0)); \
        if (m_cnt >  8u) (C1) = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][1][0])), _b, (int8)(0))), _f, (C1)); \
        if (m_cnt > 16u) (C2) = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][2][0])), _b, (int8)(0))), _f, (C2)); \
        if (m_cnt > 24u) (C3) = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][3][0])), _b, (int8)(0))), _f, (C3)); \
      }

    IQ4_M32_1NB(Wgp1, Wgp2, Wgp3, nb0, g00, g10, g20, g30);
    IQ4_M32_1NB(Wgp1, Wgp2, Wgp3, nb1, g01, g11, g21, g31);
    IQ4_M32_1NB(Wup1, Wup2, Wup3, nb0, u00, u10, u20, u30);
    IQ4_M32_1NB(Wup1, Wup2, Wup3, nb1, u01, u11, u21, u31);
    #undef IQ4_M32_1NB
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  const uint _c0 = n0 + lane, _c1 = n0 + 8u + lane;
  const uint _v0_ok = (_c0 < N) ? 1u : 0u;
  const uint _v1_ok = (_c1 < N) ? 1u : 0u;
  const uint _p0_ok = (_c0 < N_pad) ? 1u : 0u;
  const uint _p1_ok = (_c1 < N_pad) ? 1u : 0u;
  _M32_FLUSH_16ROWS(0u, g00, g01, u00, u01, g10, g11, u10, u11);
  if (m_cnt > 16u) {
    _M32_FLUSH_16ROWS(16u, g20, g21, u20, u21, g30, g31, u30, u31);
  }
}

// --- 4B-2. IQ4_XS_XE m32 Generic 16-SG (BN=256) -> Mid_f16 (mixed IQ4_XS + Q4_K!) ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void moe_gu_iq4_xs_m32(__global const uchar* __restrict__ W_gate_exps,
                                __global const uchar* __restrict__ W_up_exps,
                                ulong gate_stride, ulong up_stride,
                                __global const uint* __restrict__ X_i8,
                                __global const float* __restrict__ X_scale,
                                __global const uint* __restrict__ sorted_token_ids,
                                __global uint* __restrict__ Mid_f16,
                                __global const uint4* __restrict__ tile_desc,
                                __global const uint* __restrict__ tile_count_dev,
                                uint N, uint N_pad, uint K_pad) {
  const uint bx = get_group_id(0);
  const uint slot = get_group_id(1);
  if (slot >= tile_count_dev[0]) return;
  __local uint As[8][4][64];
  const uint4 td = tile_desc[slot];
  const uint eid = td.x, m0 = td.y, m_cnt = td.z;
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint n0 = bx * 256u + sg * 16u;
  const uint K4 = K_pad >> 2, K32 = K_pad >> 5, kb256 = K32 >> 3;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u);
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u);
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)K32 * 8ul;
  __global const uchar* Wgb = W_gate_exps + (ulong)eid * gate_stride;
  __global const uchar* Wub = W_up_exps + (ulong)eid * up_stride;
  __global const uint* Wgp1 = (__global const uint*)Wgb;
  __global const char* Wgp2 = (__global const char*)(Wgb + p1_bytes);
  __global const ushort* Wgp3 = (__global const ushort*)(Wgb + p1_bytes + p2_bytes);
  __global const uint* Wup1 = (__global const uint*)Wub;
  __global const char* Wup2 = (__global const char*)(Wub + p1_bytes);
  __global const ushort* Wup3 = (__global const ushort*)(Wub + p1_bytes + p2_bytes);

  const uint tok0 = (sg < m_cnt) ? sorted_token_ids[m0 + sg] : 0u;
  const uint tok1 = (sg + 16u < m_cnt) ? sorted_token_ids[m0 + sg + 16u] : 0u;
  const uint sg_hi = sg >> 3, sg_lo = (sg & 7u) * 8u + lane;
  float8 g00 = (float8)(0.0f), g10 = (float8)(0.0f), g20 = (float8)(0.0f), g30 = (float8)(0.0f);
  float8 g01 = (float8)(0.0f), g11 = (float8)(0.0f), g21 = (float8)(0.0f), g31 = (float8)(0.0f);
  float8 u00 = (float8)(0.0f), u10 = (float8)(0.0f), u20 = (float8)(0.0f), u30 = (float8)(0.0f);
  float8 u01 = (float8)(0.0f), u11 = (float8)(0.0f), u21 = (float8)(0.0f), u31 = (float8)(0.0f);

  for (uint kb0 = 0u; kb0 < K32; kb0 += 8u) {
    const uint k_cnt = min(8u, K32 - kb0);
    for (uint s = 0u; s < k_cnt; ++s) {
      const ulong col = (ulong)(kb0 + s) * 8ul + (ulong)lane;
      As[s][sg_hi][sg_lo]      = (sg < m_cnt)       ? X_i8[(ulong)tok0 * (ulong)K4 + col] : 0u;
      As[s][2u + sg_hi][sg_lo] = (sg + 16u < m_cnt) ? X_i8[(ulong)tok1 * (ulong)K4 + col] : 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    #define IQ4_G_M32_1NB(P1, P2, P3, NB, C0, C1, C2, C3) \
      for (uint _s = 0u; _s < k_cnt; ++_s) { \
        const uint _kb = kb0 + _s; \
        const int8 _b = moe_unpack_iq4_raw_to_i8(intel_sub_group_block_read4((P1) + ((ulong)(NB) * (ulong)K32 + _kb) * 32ul)); \
        const float _f = u16_to_f32((P3)[soa_sg8_idx((NB), _kb >> 3, kb256, lane)]) * (float)(P2)[soa_sg8_idx((NB), _kb, K32, lane)]; \
        (C0) = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][0][0])), _b, (int8)(0))), _f, (C0)); \
        if (m_cnt >  8u) (C1) = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][1][0])), _b, (int8)(0))), _f, (C1)); \
        if (m_cnt > 16u) (C2) = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][2][0])), _b, (int8)(0))), _f, (C2)); \
        if (m_cnt > 24u) (C3) = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][3][0])), _b, (int8)(0))), _f, (C3)); \
      }

    IQ4_G_M32_1NB(Wgp1, Wgp2, Wgp3, nb0, g00, g10, g20, g30);
    IQ4_G_M32_1NB(Wgp1, Wgp2, Wgp3, nb1, g01, g11, g21, g31);
    IQ4_G_M32_1NB(Wup1, Wup2, Wup3, nb0, u00, u10, u20, u30);
    IQ4_G_M32_1NB(Wup1, Wup2, Wup3, nb1, u01, u11, u21, u31);
    #undef IQ4_G_M32_1NB
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  const float8 as0 = moe_load_sc8_idx(X_scale, sorted_token_ids, m0,  0u, m_cnt);
  MOE_STORE_MID_8X8_F16(Mid_f16, m0,  0u, m_cnt, n0 + 0u + lane, N, N_pad, g00, u00, as0);
  MOE_STORE_MID_8X8_F16(Mid_f16, m0,  0u, m_cnt, n0 + 8u + lane, N, N_pad, g01, u01, as0);
  if (m_cnt > 8u) {
    const float8 as1 = moe_load_sc8_idx(X_scale, sorted_token_ids, m0,  8u, m_cnt);
    MOE_STORE_MID_8X8_F16(Mid_f16, m0,  8u, m_cnt, n0 + 0u + lane, N, N_pad, g10, u10, as1);
    MOE_STORE_MID_8X8_F16(Mid_f16, m0,  8u, m_cnt, n0 + 8u + lane, N, N_pad, g11, u11, as1);
  }
  if (m_cnt > 16u) {
    const float8 as2 = moe_load_sc8_idx(X_scale, sorted_token_ids, m0, 16u, m_cnt);
    MOE_STORE_MID_8X8_F16(Mid_f16, m0, 16u, m_cnt, n0 + 0u + lane, N, N_pad, g20, u20, as2);
    MOE_STORE_MID_8X8_F16(Mid_f16, m0, 16u, m_cnt, n0 + 8u + lane, N, N_pad, g21, u21, as2);
  }
  if (m_cnt > 24u) {
    const float8 as3 = moe_load_sc8_idx(X_scale, sorted_token_ids, m0, 24u, m_cnt);
    MOE_STORE_MID_8X8_F16(Mid_f16, m0, 24u, m_cnt, n0 + 0u + lane, N, N_pad, g30, u30, as3);
    MOE_STORE_MID_8X8_F16(Mid_f16, m0, 24u, m_cnt, n0 + 8u + lane, N, N_pad, g31, u31, as3);
  }
}

// --- 4B-3. IQ4_XS_XE m32 Down (16 SGs, BN=512, 1-barrier K32<=16 fast path!) ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void moe_dn_iq4_xs_m32(__global const uchar* __restrict__ W_down_exps,
                                ulong down_stride,
                                __global const uint* __restrict__ Mid_i8,
                                __global const float* __restrict__ Mid_scale,
                                __global float* __restrict__ Out_f32,
                                __global const uint4* __restrict__ tile_desc,
                                __global const uint* __restrict__ tile_count_dev,
                                uint N, uint K_pad) {
  const uint bx = get_group_id(0);
  const uint slot = get_group_id(1);
  if (slot >= tile_count_dev[0]) return;
  __local uint As[16][4][64];
  const uint4 td = tile_desc[slot];
  const uint eid = td.x, m0 = td.y, m_cnt = td.z;
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint n0 = bx * 512u + sg * 32u;
  const uint K4 = K_pad >> 2, K32 = K_pad >> 5, kb256 = K32 >> 3;
  const uint nb_cnt = (N + 7u) >> 3;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)K32 * 8ul;
  __global const uchar* Wdb = W_down_exps + (ulong)eid * down_stride;
  __global const uint* Wdp1 = (__global const uint*)Wdb;
  __global const char* Wdp2 = (__global const char*)(Wdb + p1_bytes);
  __global const ushort* Wdp3 = (__global const ushort*)(Wdb + p1_bytes + p2_bytes);
  const uint sg_hi = sg >> 3, sg_lo = (sg & 7u) * 8u + lane;
  const float8 as0 = moe_load_sc8_lin(Mid_scale, m0,  0u, m_cnt);
  const float8 as1 = moe_load_sc8_lin(Mid_scale, m0,  8u, m_cnt);
  const float8 as2 = moe_load_sc8_lin(Mid_scale, m0, 16u, m_cnt);
  const float8 as3 = moe_load_sc8_lin(Mid_scale, m0, 24u, m_cnt);

  if (K32 <= 16u) {
    for (uint s = 0u; s < K32; ++s) {
      const ulong col = (ulong)s * 8ul + (ulong)lane;
      As[s][sg_hi][sg_lo]      = (sg < m_cnt)       ? Mid_i8[(ulong)(m0 + sg) * (ulong)K4 + col] : 0u;
      As[s][2u + sg_hi][sg_lo] = (sg + 16u < m_cnt) ? Mid_i8[(ulong)(m0 + sg + 16u) * (ulong)K4 + col] : 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint bi = 0u; bi < 4u; ++bi) {
      const uint nb = min((n0 >> 3) + bi, nb_cnt - 1u);
      float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f), c2 = (float8)(0.0f), c3 = (float8)(0.0f);
      for (uint s = 0u; s < K32; ++s) {
        const int8 b = moe_unpack_iq4_raw_to_i8(intel_sub_group_block_read4(Wdp1 + ((ulong)nb * (ulong)K32 + s) * 32ul));
        const float f = u16_to_f32(Wdp3[soa_sg8_idx(nb, s >> 3, kb256, lane)]) * (float)Wdp2[soa_sg8_idx(nb, s, K32, lane)];
        c0 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[s][0][0])), b, (int8)(0))), f, c0);
        if (m_cnt >  8u) c1 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[s][1][0])), b, (int8)(0))), f, c1);
        if (m_cnt > 16u) c2 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[s][2][0])), b, (int8)(0))), f, c2);
        if (m_cnt > 24u) c3 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[s][3][0])), b, (int8)(0))), f, c3);
      }
      MOE_STORE_OUT_8X8_F32(Out_f32, m0,  0u, m_cnt, n0 + bi * 8u + lane, N, c0, as0);
      if (m_cnt >  8u) MOE_STORE_OUT_8X8_F32(Out_f32, m0,  8u, m_cnt, n0 + bi * 8u + lane, N, c1, as1);
      if (m_cnt > 16u) MOE_STORE_OUT_8X8_F32(Out_f32, m0, 16u, m_cnt, n0 + bi * 8u + lane, N, c2, as2);
      if (m_cnt > 24u) MOE_STORE_OUT_8X8_F32(Out_f32, m0, 24u, m_cnt, n0 + bi * 8u + lane, N, c3, as3);
    }
  } else {
    for (uint bi = 0u; bi < 4u; ++bi) {
      const uint nb = min((n0 >> 3) + bi, nb_cnt - 1u);
      float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f), c2 = (float8)(0.0f), c3 = (float8)(0.0f);
      for (uint kb0 = 0u; kb0 < K32; kb0 += 16u) {
        const uint k_cnt = min(16u, K32 - kb0);
        for (uint s = 0u; s < k_cnt; ++s) {
          const ulong col = (ulong)(kb0 + s) * 8ul + (ulong)lane;
          As[s][sg_hi][sg_lo]      = (sg < m_cnt)       ? Mid_i8[(ulong)(m0 + sg) * (ulong)K4 + col] : 0u;
          As[s][2u + sg_hi][sg_lo] = (sg + 16u < m_cnt) ? Mid_i8[(ulong)(m0 + sg + 16u) * (ulong)K4 + col] : 0u;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint s = 0u; s < k_cnt; ++s) {
          const uint kb = kb0 + s;
          const int8 b = moe_unpack_iq4_raw_to_i8(intel_sub_group_block_read4(Wdp1 + ((ulong)nb * (ulong)K32 + kb) * 32ul));
          const float f = u16_to_f32(Wdp3[soa_sg8_idx(nb, kb >> 3, kb256, lane)]) * (float)Wdp2[soa_sg8_idx(nb, kb, K32, lane)];
          c0 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[s][0][0])), b, (int8)(0))), f, c0);
          if (m_cnt >  8u) c1 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[s][1][0])), b, (int8)(0))), f, c1);
          if (m_cnt > 16u) c2 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[s][2][0])), b, (int8)(0))), f, c2);
          if (m_cnt > 24u) c3 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[s][3][0])), b, (int8)(0))), f, c3);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
      }
      MOE_STORE_OUT_8X8_F32(Out_f32, m0,  0u, m_cnt, n0 + bi * 8u + lane, N, c0, as0);
      if (m_cnt >  8u) MOE_STORE_OUT_8X8_F32(Out_f32, m0,  8u, m_cnt, n0 + bi * 8u + lane, N, c1, as1);
      if (m_cnt > 16u) MOE_STORE_OUT_8X8_F32(Out_f32, m0, 16u, m_cnt, n0 + bi * 8u + lane, N, c2, as2);
      if (m_cnt > 24u) MOE_STORE_OUT_8X8_F32(Out_f32, m0, 24u, m_cnt, n0 + bi * 8u + lane, N, c3, as3);
    }
  }
}

// --- 4B-4. W8_XE / Q8_0_XE g32 m32 Down (supports mixed Q6_K/Q5_K + Q8_0!) ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void moe_dn_w8_g32_m32(__global const uchar* __restrict__ W_down_exps,
                                ulong down_stride,
                                __global const uint* __restrict__ Mid_i8,
                                __global const float* __restrict__ Mid_scale,
                                __global float* __restrict__ Out_f32,
                                __global const uint4* __restrict__ tile_desc,
                                __global const uint* __restrict__ tile_count_dev,
                                uint N, uint K_pad) {
  const uint bx = get_group_id(0);
  const uint slot = get_group_id(1);
  if (slot >= tile_count_dev[0]) return;
  __local uint As[16][4][64];
  const uint4 td = tile_desc[slot];
  const uint eid = td.x, m0 = td.y, m_cnt = td.z;
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint n0 = bx * 512u + sg * 32u;
  const uint K4 = K_pad >> 2, K32 = K_pad >> 5;
  const uint nb_cnt = (N + 7u) >> 3;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 256ul;
  __global const uchar* Wdb = W_down_exps + (ulong)eid * down_stride;
  __global const uint* Wdp = (__global const uint*)Wdb;
  __global const ushort* Wds = (__global const ushort*)(Wdb + p1_bytes);
  const uint sg_hi = sg >> 3, sg_lo = (sg & 7u) * 8u + lane;
  const float8 as0 = moe_load_sc8_lin(Mid_scale, m0,  0u, m_cnt);
  const float8 as1 = moe_load_sc8_lin(Mid_scale, m0,  8u, m_cnt);
  const float8 as2 = moe_load_sc8_lin(Mid_scale, m0, 16u, m_cnt);
  const float8 as3 = moe_load_sc8_lin(Mid_scale, m0, 24u, m_cnt);

  if (K32 <= 16u) {
    for (uint s = 0u; s < K32; ++s) {
      const ulong col = (ulong)s * 8ul + (ulong)lane;
      As[s][sg_hi][sg_lo]      = (sg < m_cnt)       ? Mid_i8[(ulong)(m0 + sg) * (ulong)K4 + col] : 0u;
      As[s][2u + sg_hi][sg_lo] = (sg + 16u < m_cnt) ? Mid_i8[(ulong)(m0 + sg + 16u) * (ulong)K4 + col] : 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint bi = 0u; bi < 4u; ++bi) {
      const uint nb = min((n0 >> 3) + bi, nb_cnt - 1u);
      float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f), c2 = (float8)(0.0f), c3 = (float8)(0.0f);
      for (uint s = 0u; s < K32; ++s) {
        const int8 b = as_int8(intel_sub_group_block_read8(Wdp + ((ulong)nb * (ulong)K32 + s) * 64ul));
        const float f = u16_to_f32(Wds[soa_sg8_idx(nb, s, K32, lane)]);
        c0 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[s][0][0])), b, (int8)(0))), f, c0);
        if (m_cnt >  8u) c1 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[s][1][0])), b, (int8)(0))), f, c1);
        if (m_cnt > 16u) c2 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[s][2][0])), b, (int8)(0))), f, c2);
        if (m_cnt > 24u) c3 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[s][3][0])), b, (int8)(0))), f, c3);
      }
      MOE_STORE_OUT_8X8_F32(Out_f32, m0,  0u, m_cnt, n0 + bi * 8u + lane, N, c0, as0);
      if (m_cnt >  8u) MOE_STORE_OUT_8X8_F32(Out_f32, m0,  8u, m_cnt, n0 + bi * 8u + lane, N, c1, as1);
      if (m_cnt > 16u) MOE_STORE_OUT_8X8_F32(Out_f32, m0, 16u, m_cnt, n0 + bi * 8u + lane, N, c2, as2);
      if (m_cnt > 24u) MOE_STORE_OUT_8X8_F32(Out_f32, m0, 24u, m_cnt, n0 + bi * 8u + lane, N, c3, as3);
    }
  } else {
    for (uint bi = 0u; bi < 4u; ++bi) {
      const uint nb = min((n0 >> 3) + bi, nb_cnt - 1u);
      float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f), c2 = (float8)(0.0f), c3 = (float8)(0.0f);
      for (uint kb0 = 0u; kb0 < K32; kb0 += 16u) {
        const uint k_cnt = min(16u, K32 - kb0);
        for (uint s = 0u; s < k_cnt; ++s) {
          const ulong col = (ulong)(kb0 + s) * 8ul + (ulong)lane;
          As[s][sg_hi][sg_lo]      = (sg < m_cnt)       ? Mid_i8[(ulong)(m0 + sg) * (ulong)K4 + col] : 0u;
          As[s][2u + sg_hi][sg_lo] = (sg + 16u < m_cnt) ? Mid_i8[(ulong)(m0 + sg + 16u) * (ulong)K4 + col] : 0u;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint s = 0u; s < k_cnt; ++s) {
          const int8 b = as_int8(intel_sub_group_block_read8(Wdp + ((ulong)nb * (ulong)K32 + kb0 + s) * 64ul));
          const float f = u16_to_f32(Wds[soa_sg8_idx(nb, kb0 + s, K32, lane)]);
          c0 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[s][0][0])), b, (int8)(0))), f, c0);
          if (m_cnt >  8u) c1 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[s][1][0])), b, (int8)(0))), f, c1);
          if (m_cnt > 16u) c2 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[s][2][0])), b, (int8)(0))), f, c2);
          if (m_cnt > 24u) c3 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[s][3][0])), b, (int8)(0))), f, c3);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
      }
      MOE_STORE_OUT_8X8_F32(Out_f32, m0,  0u, m_cnt, n0 + bi * 8u + lane, N, c0, as0);
      if (m_cnt >  8u) MOE_STORE_OUT_8X8_F32(Out_f32, m0,  8u, m_cnt, n0 + bi * 8u + lane, N, c1, as1);
      if (m_cnt > 16u) MOE_STORE_OUT_8X8_F32(Out_f32, m0, 16u, m_cnt, n0 + bi * 8u + lane, N, c2, as2);
      if (m_cnt > 24u) MOE_STORE_OUT_8X8_F32(Out_f32, m0, 24u, m_cnt, n0 + bi * 8u + lane, N, c3, as3);
    }
  }
}

// --- 5. Deterministic Weighted Reduce from Out_f32 -> Y_f32 (Exact IEEE FP32!) ---
__kernel void moe_weighted_reduce_f32(__global const float* __restrict__ Out_f32,
                                      __global const uint* __restrict__ inv_pos,
                                      __global const float* __restrict__ expert_weights,
                                      __global float* __restrict__ Y_out,
                                      uint T,
                                      uint top_k,
                                      uint D) {
  const uint d = get_global_id(0);
  const uint t = get_group_id(1);
  if (t >= T) return;

  __local uint s_pos[16];
  __local float s_wt[16];
  const uint lid = get_local_id(0);
  if (lid < top_k && lid < 16u) {
    s_pos[lid] = inv_pos[t * top_k + lid];
    s_wt[lid] = expert_weights[t * top_k + lid];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (d >= D) return;

  float acc = 0.0f;
  for (uint k = 0u; k < top_k; ++k) {
    const uint pos = (k < 16u) ? s_pos[k] : inv_pos[t * top_k + k];
    if (pos == 0xFFFFFFFFu) continue;
    const float w = (k < 16u) ? s_wt[k] : expert_weights[t * top_k + k];
    const float v = Out_f32[(ulong)pos * (ulong)D + (ulong)d];
    acc = fma(v, w, acc);
  }
  Y_out[(ulong)t * (ulong)D + (ulong)d] = acc;
}

__kernel void moe_weighted_reduce_f32_vec4(__global const float4* __restrict__ Out_f32,
                                           __global const uint* __restrict__ inv_pos,
                                           __global const float* __restrict__ expert_weights,
                                           __global float4* __restrict__ Y_out,
                                           uint T,
                                           uint top_k,
                                           uint D4) {
  const uint d4 = get_global_id(0);
  const uint t = get_group_id(1);
  if (t >= T) return;

  __local uint s_pos[16];
  __local float s_wt[16];
  const uint lid = get_local_id(0);
  if (lid < top_k && lid < 16u) {
    s_pos[lid] = inv_pos[t * top_k + lid];
    s_wt[lid] = expert_weights[t * top_k + lid];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (d4 >= D4) return;

  float4 acc = (float4)(0.0f);
  for (uint k = 0u; k < top_k; ++k) {
    const uint pos = (k < 16u) ? s_pos[k] : inv_pos[t * top_k + k];
    if (pos == 0xFFFFFFFFu) continue;
    const float w = (k < 16u) ? s_wt[k] : expert_weights[t * top_k + k];
    const float4 v = Out_f32[(ulong)pos * (ulong)D4 + (ulong)d4];
    acc = fma(v, w, acc);
  }
  Y_out[(ulong)t * (ulong)D4 + (ulong)d4] = acc;
}

__kernel void moe_weighted_reduce_f16(__global const half* __restrict__ Out_f16,
                                      __global const uint* __restrict__ inv_pos,
                                      __global const float* __restrict__ expert_weights,
                                      __global float* __restrict__ Y_out,
                                      uint T,
                                      uint top_k,
                                      uint D) {
  const uint d = get_global_id(0);
  const uint t = get_group_id(1);
  if (t >= T) return;

  __local uint s_pos[16];
  __local float s_wt[16];
  const uint lid = get_local_id(0);
  if (lid < top_k && lid < 16u) {
    s_pos[lid] = inv_pos[t * top_k + lid];
    s_wt[lid] = expert_weights[t * top_k + lid];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (d >= D) return;

  float acc = 0.0f;
  for (uint k = 0u; k < top_k; ++k) {
    const uint pos = (k < 16u) ? s_pos[k] : inv_pos[t * top_k + k];
    if (pos == 0xFFFFFFFFu) continue;
    const float w = (k < 16u) ? s_wt[k] : expert_weights[t * top_k + k];
    const float v = (float)Out_f16[(ulong)pos * (ulong)D + (ulong)d];
    acc = fma(v, w, acc);
  }
  Y_out[(ulong)t * (ulong)D + (ulong)d] = acc;
}

__kernel void moe_weighted_reduce_f16_vec4(__global const half4* __restrict__ Out_f16,
                                           __global const uint* __restrict__ inv_pos,
                                           __global const float* __restrict__ expert_weights,
                                           __global float4* __restrict__ Y_out,
                                           uint T,
                                           uint top_k,
                                           uint D4) {
  const uint d4 = get_global_id(0);
  const uint t = get_group_id(1);
  if (t >= T) return;

  __local uint s_pos[16];
  __local float s_wt[16];
  const uint lid = get_local_id(0);
  if (lid < top_k && lid < 16u) {
    s_pos[lid] = inv_pos[t * top_k + lid];
    s_wt[lid] = expert_weights[t * top_k + lid];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (d4 >= D4) return;

  float4 acc = (float4)(0.0f);
  for (uint k = 0u; k < top_k; ++k) {
    const uint pos = (k < 16u) ? s_pos[k] : inv_pos[t * top_k + k];
    if (pos == 0xFFFFFFFFu) continue;
    const float w = (k < 16u) ? s_wt[k] : expert_weights[t * top_k + k];
    const float4 v = convert_float4(Out_f16[(ulong)pos * (ulong)D4 + (ulong)d4]);
    acc = fma(v, w, acc);
  }
  Y_out[(ulong)t * (ulong)D4 + (ulong)d4] = acc;
}
