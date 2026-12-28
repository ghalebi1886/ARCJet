#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

#include "xe_quant_dequant.h"

// `xe_screened_lm_head_aot` compiles with `-internal_options "-cl-store-cache-default=2
// -cl-load-cache-default=5"` (`LSC_L1S_L3UC`) so giant 200-400 MiB weight planes stream past L3
// while hot activation vectors (`X`, `x_sum`, `x_chunk_norm`, `cutoff`, `cand_ids`) stay pinned
// in L1+L3 via `LSC_LDCC_L1C_L3C` (`4`).
#ifndef cl_intel_pvc_lsc_validation
enum LSC_LDCC {
  LSC_LDCC_L1C_L3C = 4
};
__attribute__((pure)) uint __builtin_IB_lsc_load_global_uint(const __global uint* base,
                                                             int immElemOff,
                                                             enum LSC_LDCC cacheOpt);
__attribute__((pure)) uint4 __builtin_IB_lsc_load_global_uint4(const __global uint4* base,
                                                               int immElemOff,
                                                               enum LSC_LDCC cacheOpt);
#endif

#define LOAD_X4(X4_BASE, IMM_OFF) \
  as_float4(__builtin_IB_lsc_load_global_uint4( \
      (const __global uint4*)(X4_BASE), (int)(IMM_OFF), LSC_LDCC_L1C_L3C))

#define LOAD_F32(F_PTR) \
  as_float(__builtin_IB_lsc_load_global_uint( \
      (const __global uint*)(F_PTR), 0, LSC_LDCC_L1C_L3C))

#define LOAD_U32(U_PTR) \
  __builtin_IB_lsc_load_global_uint((const __global uint*)(U_PTR), 0, LSC_LDCC_L1C_L3C)

inline float sg8_ordered_sum8(float d) {
  return ((((((intel_sub_group_shuffle(d, 0u) + intel_sub_group_shuffle(d, 1u)) +
              intel_sub_group_shuffle(d, 2u)) +
             intel_sub_group_shuffle(d, 3u)) +
            intel_sub_group_shuffle(d, 4u)) +
           intel_sub_group_shuffle(d, 5u)) +
          intel_sub_group_shuffle(d, 6u)) +
         intel_sub_group_shuffle(d, 7u);
}

// BEGIN_V16_T03_SCREENED_LM_HEAD
// ============================================================================
// ARCJet v1.6 — Exact 6-Bit Upper-Bound Screened LM Head (HI6, M = 1..8)
// & Shared Batched Top-K (1 <= K <= 64) + 0-ULP W8_XE Row-Gather Kernels
// ============================================================================

inline int topk_pair_greater(float va, uint ia, float vb, uint ib) {
  return (va > vb) || (va == vb && ia < ib);
}

// Parallel 128-element bitonic sort in SLM using 64 work-items (descending by (val, -id)).
// Caller ensures `b_v[0..127]` and `b_i[0..127]` are populated and visible before entry.
inline void slm_bitonic_sort_128_desc(__local float* b_v, __local uint* b_i, uint lid) {
  for (uint k = 2u; k <= 128u; k <<= 1) {
    for (uint j = k >> 1; j > 0u; j >>= 1) {
      const uint p = ((lid & ~(j - 1u)) << 1) | (lid & (j - 1u));
      const uint q = p | j;
      const float vp = b_v[p];
      const uint ip = b_i[p];
      const float vq = b_v[q];
      const uint iq = b_i[q];
      const int want_desc = ((p & k) == 0u) ? 1 : 0;
      const int q_gt_p = topk_pair_greater(vq, iq, vp, ip);
      const int do_swap = want_desc ? q_gt_p : (!q_gt_p && (vp != vq || ip != iq));
      if (do_swap) {
        b_v[p] = vq;
        b_i[p] = iq;
        b_v[q] = vp;
        b_i[q] = ip;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }
}

// ----------------------------------------------------------------------------
// Stage 0 (HI6): Precompute per-32-col activation sums `x_sum_g32[m, kb]` and
// per-256-col L2 norms `x_chunk_norm[m, c]` across `M = 1..8` rows (1 WG/row).
// Also zeroes `surv_count[m]` and `surv_overflow[m]` when non-null.
// ----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void lm_head_hi6_prep_x_kernel(__global const float* __restrict__ X,
                                        __global float* __restrict__ x_sum_g32,
                                        __global float* __restrict__ x_chunk_norm,
                                        __global uint* __restrict__ surv_count,
                                        __global uint* __restrict__ surv_overflow,
                                        uint M,
                                        uint K,
                                        uint kb32_stride) {
  const uint m = get_group_id(1);
  if (m >= M) return;
  const uint lid = get_local_id(0);
  const uint lsize = get_local_size(0);

  if (lid == 0u) {
    if (surv_count != 0) surv_count[m] = 0u;
    if (surv_overflow != 0) surv_overflow[m] = 0u;
  }

  __global const float* xm = X + (ulong)m * (ulong)K;
  __global float* sum_m = x_sum_g32 + (ulong)m * (ulong)kb32_stride;
  const uint num_chunks = (K + 255u) >> 8;
  __global float* norm_m = x_chunk_norm + (ulong)m * (ulong)num_chunks;

  const uint active_kb = (K + 31u) >> 5;
  for (uint kb = lid; kb < kb32_stride; kb += lsize) {
    if (kb >= active_kb) {
      sum_m[kb] = 0.0f;
      continue;
    }
    const uint k0 = kb << 5;
    float s = 0.0f;
    if (k0 + 32u <= K) {
      __global const float4* x4 = (__global const float4*)(xm + k0);
      float4 acc = LOAD_X4(x4, 0) + LOAD_X4(x4, 1);
      acc = acc + LOAD_X4(x4, 2) + LOAD_X4(x4, 3);
      acc = acc + LOAD_X4(x4, 4) + LOAD_X4(x4, 5);
      acc = acc + LOAD_X4(x4, 6) + LOAD_X4(x4, 7);
      s = (acc.x + acc.y) + (acc.z + acc.w);
    } else {
      for (uint k = k0; k < K; ++k) {
        s += LOAD_F32(xm + k);
      }
    }
    sum_m[kb] = s;
  }

  for (uint c = lid; c < num_chunks; c += lsize) {
    const uint k0 = c << 8;
    const uint k1 = min(k0 + 256u, K);
    float sq = 0.0f;
    uint k = k0;
    for (; k + 4u <= k1; k += 4u) {
      const float4 xv = LOAD_X4((__global const float4*)(xm + k), 0);
      sq = fma(xv.x, xv.x, sq);
      sq = fma(xv.y, xv.y, sq);
      sq = fma(xv.z, xv.z, sq);
      sq = fma(xv.w, xv.w, sq);
    }
    for (; k < k1; ++k) {
      const float xv = LOAD_F32(xm + k);
      sq = fma(xv, xv, sq);
    }
    norm_m[c] = sqrt(sq);
  }
}

// ----------------------------------------------------------------------------
// Stage 1 (HI6): Exact 6-bit upper/lower bound screen across `M = 1..8` rows,
// specialized for compile-time constant `BM in {1, 4, 8}` so IGC SROA promotes
// 100% of accumulators to GRFs (target: 0 GRF spills on arl-h, pending Wave-2 ocloc).
// Exact identity: q_int8 = (4 * u_hi - 126.5) + (u_lo - 1.5), u_hi in [0, 63].
// Layout of `hi6_p1`: `[nb_cnt, kb32, 6, 8]` SG=8 coalesced uint32 words
//   words 0..3: `ql` (4-bit nibbles, identical to W4_XE)
//   words 4..5: `qh` (byte-aligned 2-bit high crumbs for zero-shuffle uchar4 unpack)
// ----------------------------------------------------------------------------
#define DEFINE_HI6_SCREEN_BM(BM)                                                                   \
__attribute__((intel_reqd_sub_group_size(8)))                                                      \
__kernel void lm_head_hi6_screen_bm##BM##_kernel(__global const uint* __restrict__ hi6_p1,         \
                                                 __global const ushort* __restrict__ p2_scales,    \
                                                 __global const float* __restrict__ chunk_bound_f32,\
                                                 __global const float* __restrict__ X,             \
                                                 __global const float* __restrict__ x_sum_g32,     \
                                                 __global const float* __restrict__ x_chunk_norm,  \
                                                 __global float* __restrict__ z_lb_out,            \
                                                 __global float* __restrict__ z_ub_out,            \
                                                 uint M,                                           \
                                                 uint V,                                           \
                                                 uint K,                                           \
                                                 uint gs_shift) {                                  \
  const uint nb = get_global_id(0) >> 3;                                                           \
  const uint lane = get_sub_group_local_id();                                                      \
  const uint nb_cnt = (V + 7u) >> 3;                                                               \
  if (nb >= nb_cnt || M == 0u) return;                                                             \
  const uint v = nb * 8u + lane;                                                                   \
                                                                                                   \
  const uint gs = 32u << gs_shift;                                                                 \
  const uint k_pad = (K + gs - 1u) & ~(gs - 1u);                                                   \
  const uint kb32 = k_pad >> 5;                                                                    \
  const uint num_kg = kb32 >> gs_shift;                                                            \
  const uint num_chunks = (K + 255u) >> 8;                                                         \
                                                                                                   \
  __global const uint* p1_nb = hi6_p1 + ((ulong)nb * (ulong)kb32) * 48ul;                          \
  __global const ushort* p2_nb = p2_scales + ((ulong)nb * (ulong)num_kg) * 8ul;                    \
  __global const float* cb_nb = chunk_bound_f32 + ((ulong)nb * (ulong)num_chunks) * 8ul;           \
                                                                                                   \
  float z_hi[BM];                                                                                  \
  float bound[BM];                                                                                 \
  __attribute__((opencl_unroll_hint(BM)))                                                          \
  for (uint m = 0u; m < (BM); ++m) {                                                               \
    z_hi[m] = 0.0f;                                                                                \
    bound[m] = 0.0f;                                                                               \
  }                                                                                                \
                                                                                                   \
  const uint full_kb32 = K >> 5;                                                                   \
  for (uint kb = 0u; kb < full_kb32; ++kb) {                                                       \
    if ((kb & 7u) == 0u) {                                                                         \
      const uint c = kb >> 3;                                                                      \
      const float cb =                                                                             \
          as_float(intel_sub_group_block_read((__global const uint*)(cb_nb + c * 8u)));            \
      __attribute__((opencl_unroll_hint(BM)))                                                      \
      for (uint m = 0u; m < (BM); ++m) {                                                           \
        const uint mr = (m < M) ? m : 0u;                                                          \
        bound[m] = fma(cb, LOAD_F32(x_chunk_norm + (ulong)mr * (ulong)num_chunks + c), bound[m]);  \
      }                                                                                            \
    }                                                                                              \
                                                                                                   \
    const float sc = u16_to_f32(p2_nb[(kb >> gs_shift) * 8u + lane]);                              \
    const uint4 ql = intel_sub_group_block_read4(p1_nb + (ulong)kb * 48ul);                        \
    const uint2 qh = intel_sub_group_block_read2(p1_nb + (ulong)kb * 48ul + 32ul);                 \
                                                                                                   \
    float qx[BM];                                                                                  \
    __attribute__((opencl_unroll_hint(BM)))                                                        \
    for (uint m = 0u; m < (BM); ++m) qx[m] = 0.0f;                                                 \
                                                                                                   \
    const uint k0 = kb << 5;                                                                       \
    {                                                                                              \
      const float4 we =                                                                            \
          convert_float4(as_uchar4((ql.s0 & 0x0F0F0F0Fu) | ((qh.s0 & 0x03030303u) << 4)));         \
      const float4 wo =                                                                            \
          convert_float4(as_uchar4(((ql.s0 >> 4) & 0x0F0F0F0Fu) | ((qh.s0 & 0x0C0C0C0Cu) << 2)));  \
      __attribute__((opencl_unroll_hint(BM)))                                                      \
      for (uint m = 0u; m < (BM); ++m) {                                                           \
        const uint mr = (m < M) ? m : 0u;                                                          \
        __global const float4* xm4 = (__global const float4*)(X + (ulong)mr * (ulong)K + k0);      \
        const float4 xa = LOAD_X4(xm4, 0);                                                         \
        const float4 xb = LOAD_X4(xm4, 1);                                                         \
        qx[m] += dot(we, (float4)(xa.x, xa.z, xb.x, xb.z)) +                                       \
                 dot(wo, (float4)(xa.y, xa.w, xb.y, xb.w));                                        \
      }                                                                                            \
    }                                                                                              \
    {                                                                                              \
      const float4 we =                                                                            \
          convert_float4(as_uchar4((ql.s1 & 0x0F0F0F0Fu) | (qh.s0 & 0x30303030u)));                \
      const float4 wo =                                                                            \
          convert_float4(as_uchar4(((ql.s1 >> 4) & 0x0F0F0F0Fu) | ((qh.s0 >> 2) & 0x30303030u)));  \
      __attribute__((opencl_unroll_hint(BM)))                                                      \
      for (uint m = 0u; m < (BM); ++m) {                                                           \
        const uint mr = (m < M) ? m : 0u;                                                          \
        __global const float4* xm4 = (__global const float4*)(X + (ulong)mr * (ulong)K + k0);      \
        const float4 xa = LOAD_X4(xm4, 2);                                                         \
        const float4 xb = LOAD_X4(xm4, 3);                                                         \
        qx[m] += dot(we, (float4)(xa.x, xa.z, xb.x, xb.z)) +                                       \
                 dot(wo, (float4)(xa.y, xa.w, xb.y, xb.w));                                        \
      }                                                                                            \
    }                                                                                              \
    {                                                                                              \
      const float4 we =                                                                            \
          convert_float4(as_uchar4((ql.s2 & 0x0F0F0F0Fu) | ((qh.s1 & 0x03030303u) << 4)));         \
      const float4 wo =                                                                            \
          convert_float4(as_uchar4(((ql.s2 >> 4) & 0x0F0F0F0Fu) | ((qh.s1 & 0x0C0C0C0Cu) << 2)));  \
      __attribute__((opencl_unroll_hint(BM)))                                                      \
      for (uint m = 0u; m < (BM); ++m) {                                                           \
        const uint mr = (m < M) ? m : 0u;                                                          \
        __global const float4* xm4 = (__global const float4*)(X + (ulong)mr * (ulong)K + k0);      \
        const float4 xa = LOAD_X4(xm4, 4);                                                         \
        const float4 xb = LOAD_X4(xm4, 5);                                                         \
        qx[m] += dot(we, (float4)(xa.x, xa.z, xb.x, xb.z)) +                                       \
                 dot(wo, (float4)(xa.y, xa.w, xb.y, xb.w));                                        \
      }                                                                                            \
    }                                                                                              \
    {                                                                                              \
      const float4 we =                                                                            \
          convert_float4(as_uchar4((ql.s3 & 0x0F0F0F0Fu) | (qh.s1 & 0x30303030u)));                \
      const float4 wo =                                                                            \
          convert_float4(as_uchar4(((ql.s3 >> 4) & 0x0F0F0F0Fu) | ((qh.s1 >> 2) & 0x30303030u)));  \
      __attribute__((opencl_unroll_hint(BM)))                                                      \
      for (uint m = 0u; m < (BM); ++m) {                                                           \
        const uint mr = (m < M) ? m : 0u;                                                          \
        __global const float4* xm4 = (__global const float4*)(X + (ulong)mr * (ulong)K + k0);      \
        const float4 xa = LOAD_X4(xm4, 6);                                                         \
        const float4 xb = LOAD_X4(xm4, 7);                                                         \
        qx[m] += dot(we, (float4)(xa.x, xa.z, xb.x, xb.z)) +                                       \
                 dot(wo, (float4)(xa.y, xa.w, xb.y, xb.w));                                        \
      }                                                                                            \
    }                                                                                              \
                                                                                                   \
    __attribute__((opencl_unroll_hint(BM)))                                                        \
    for (uint m = 0u; m < (BM); ++m) {                                                             \
      const uint mr = (m < M) ? m : 0u;                                                            \
      const float xs = LOAD_F32(x_sum_g32 + (ulong)mr * (ulong)kb32 + kb);                         \
      z_hi[m] = fma(sc, fma(4.0f, qx[m], -126.5f * xs), z_hi[m]);                                  \
    }                                                                                              \
  }                                                                                                \
                                                                                                   \
  if ((K & 31u) != 0u) {                                                                           \
    const uint kb = full_kb32;                                                                     \
    if ((kb & 7u) == 0u) {                                                                         \
      const uint c = kb >> 3;                                                                      \
      const float cb =                                                                             \
          as_float(intel_sub_group_block_read((__global const uint*)(cb_nb + c * 8u)));            \
      __attribute__((opencl_unroll_hint(BM)))                                                      \
      for (uint m = 0u; m < (BM); ++m) {                                                           \
        const uint mr = (m < M) ? m : 0u;                                                          \
        bound[m] = fma(cb, LOAD_F32(x_chunk_norm + (ulong)mr * (ulong)num_chunks + c), bound[m]);  \
      }                                                                                            \
    }                                                                                              \
    const float sc = u16_to_f32(p2_nb[(kb >> gs_shift) * 8u + lane]);                              \
    const uint4 ql = intel_sub_group_block_read4(p1_nb + (ulong)kb * 48ul);                        \
    const uint2 qh = intel_sub_group_block_read2(p1_nb + (ulong)kb * 48ul + 32ul);                 \
    float qx[BM];                                                                                  \
    __attribute__((opencl_unroll_hint(BM)))                                                        \
    for (uint m = 0u; m < (BM); ++m) qx[m] = 0.0f;                                                 \
    __attribute__((opencl_unroll_hint(4)))                                                         \
    for (uint u = 0u; u < 4u; ++u) {                                                               \
      const uint qhw = (u < 2u) ? qh.s0 : qh.s1;                                                   \
      const uint qlw = (u == 0u) ? ql.s0 : ((u == 1u) ? ql.s1 : ((u == 2u) ? ql.s2 : ql.s3));      \
      const uint u_even = ((u & 1u) == 0u) ? ((qlw & 0x0F0F0F0Fu) | ((qhw & 0x03030303u) << 4))    \
                                           : ((qlw & 0x0F0F0F0Fu) | (qhw & 0x30303030u));          \
      const uint u_odd = ((u & 1u) == 0u)                                                          \
                             ? (((qlw >> 4) & 0x0F0F0F0Fu) | ((qhw & 0x0C0C0C0Cu) << 2))           \
                             : (((qlw >> 4) & 0x0F0F0F0Fu) | ((qhw >> 2) & 0x30303030u));          \
      const uint k0 = kb * 32u + u * 8u;                                                           \
      for (uint j = 0u; j < 8u; ++j) {                                                             \
        const uint k = k0 + j;                                                                     \
        if (k < K) {                                                                               \
          const uint bidx = j >> 1;                                                                \
          const uint u_hi = ((((j & 1u) == 0u) ? u_even : u_odd) >> (bidx * 8u)) & 0xFFu;          \
          const float wf = (float)u_hi;                                                            \
          __attribute__((opencl_unroll_hint(BM)))                                                  \
          for (uint m = 0u; m < (BM); ++m) {                                                       \
            const uint mr = (m < M) ? m : 0u;                                                      \
            qx[m] = fma(wf, LOAD_F32(X + (ulong)mr * (ulong)K + k), qx[m]);                        \
          }                                                                                        \
        }                                                                                          \
      }                                                                                            \
    }                                                                                              \
    __attribute__((opencl_unroll_hint(BM)))                                                        \
    for (uint m = 0u; m < (BM); ++m) {                                                             \
      const uint mr = (m < M) ? m : 0u;                                                            \
      const float xs = LOAD_F32(x_sum_g32 + (ulong)mr * (ulong)kb32 + kb);                         \
      z_hi[m] = fma(sc, fma(4.0f, qx[m], -126.5f * xs), z_hi[m]);                                  \
    }                                                                                              \
  }                                                                                                \
                                                                                                   \
  if (v < V) {                                                                                     \
    __attribute__((opencl_unroll_hint(BM)))                                                        \
    for (uint m = 0u; m < (BM); ++m) {                                                             \
      if (m < M) {                                                                                 \
        const float b = bound[m] + 1e-5f * (fabs(z_hi[m]) + 1.0f);                                 \
        const ulong out_idx = (ulong)m * (ulong)V + (ulong)v;                                      \
        z_lb_out[out_idx] = z_hi[m] - b;                                                           \
        z_ub_out[out_idx] = z_hi[m] + b;                                                           \
      }                                                                                            \
    }                                                                                              \
  }                                                                                                \
}

DEFINE_HI6_SCREEN_BM(1)
DEFINE_HI6_SCREEN_BM(2)
DEFINE_HI6_SCREEN_BM(3)
DEFINE_HI6_SCREEN_BM(4)
DEFINE_HI6_SCREEN_BM(5)
DEFINE_HI6_SCREEN_BM(6)
DEFINE_HI6_SCREEN_BM(7)
DEFINE_HI6_SCREEN_BM(8)

// ----------------------------------------------------------------------------
// Stage 2 (Shared HI6 Cutoff & Proxy3 Top-K): Exact Batched GPU Top-K (1..64)
// across `M = 1..8` rows (`grid Y = M`, `local_x = 64`, `SG = 16`).
// Deterministic tie-breaking: larger score wins, then smaller token ID.
// ----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void lm_head_topk_stage1_kernel(__global const float* __restrict__ scores,
                                         uint V,
                                         uint top_k,
                                         __global float* __restrict__ part_val,
                                         __global uint* __restrict__ part_id) {
  const uint m = get_group_id(1);
  const uint wg = get_group_id(0);
  const uint ng = get_num_groups(0);
  const uint lid = get_local_id(0);
  const uint sgid = get_sub_group_id();
  const uint sglid = get_sub_group_local_id();

  __global const float* scores_m = scores + (ulong)m * (ulong)V;
  const uint k_eff = (top_k == 0u) ? 1u : ((top_k > 64u) ? 64u : top_k);

  __local float b_v[128];
  __local uint b_i[128];
  __local uint s_sg_any[2][4];

  if (k_eff == 1u) {
    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;
    for (uint i = wg * 64u + lid; i < V; i += ng * 64u) {
      const float v = LOAD_F32(scores_m + i);
      if (!isnan(v) && topk_pair_greater(v, i, best_v, best_i)) {
        best_v = v;
        best_i = i;
      }
    }
    b_v[lid] = best_v;
    b_i[lid] = best_i;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint step = 32u; step > 0u; step >>= 1) {
      if (lid < step) {
        if (topk_pair_greater(b_v[lid + step], b_i[lid + step], b_v[lid], b_i[lid])) {
          b_v[lid] = b_v[lid + step];
          b_i[lid] = b_i[lid + step];
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0u) {
      const ulong dst = (ulong)m * (ulong)ng + (ulong)wg;
      part_val[dst] = b_v[0];
      part_id[dst] = b_i[0];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    return;
  }

  b_v[lid] = -INFINITY;
  b_i[lid] = 0xFFFFFFFFu;
  barrier(CLK_LOCAL_MEM_FENCE);

  uint iter = 0u;
  for (uint base = wg * 64u; base < V; base += ng * 64u, ++iter) {
    const uint idx = base + lid;
    const float thresh_v = b_v[k_eff - 1u];
    const uint thresh_i = b_i[k_eff - 1u];
    const float val = (idx < V) ? LOAD_F32(scores_m + idx) : -INFINITY;
    const int valid = (idx < V && !isnan(val)) ? 1 : 0;
    const int beats = (valid && topk_pair_greater(val, idx, thresh_v, thresh_i)) ? 1 : 0;
    const int sg_hit = sub_group_any(beats);
    const uint cbuf = iter & 1u;
    if (sglid == 0u) s_sg_any[cbuf][sgid] = (uint)sg_hit;
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint any_hit = s_sg_any[cbuf][0] | s_sg_any[cbuf][1] |
                         s_sg_any[cbuf][2] | s_sg_any[cbuf][3];
    if (any_hit != 0u) {
      b_v[64u + lid] = beats ? val : -INFINITY;
      b_i[64u + lid] = beats ? idx : 0xFFFFFFFFu;
      barrier(CLK_LOCAL_MEM_FENCE);
      slm_bitonic_sort_128_desc(b_v, b_i, lid);
      if (lid >= k_eff) {
        b_v[lid] = -INFINITY;
        b_i[lid] = 0xFFFFFFFFu;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }

  if (lid < k_eff) {
    const ulong dst = ((ulong)m * (ulong)ng + (ulong)wg) * (ulong)k_eff + (ulong)lid;
    part_val[dst] = b_v[lid];
    part_id[dst] = b_i[lid];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void lm_head_topk_stage2_kernel(__global const float* __restrict__ part_val,
                                         __global const uint* __restrict__ part_id,
                                         uint num_groups,
                                         uint top_k,
                                         uint V,
                                         __global const uint* __restrict__ forced_row_ids,
                                         __global float* __restrict__ out_val,
                                         __global uint* __restrict__ out_id,
                                         __global float* __restrict__ out_cutoff) {
  const uint m = get_group_id(1);
  const uint lid = get_local_id(0);
  const uint sgid = get_sub_group_id();
  const uint sglid = get_sub_group_local_id();
  const uint k_eff = (top_k == 0u) ? 1u : ((top_k > 64u) ? 64u : top_k);
  const uint total = num_groups * k_eff;

  __global const float* pv_m = part_val + (ulong)m * (ulong)total;
  __global const uint* pi_m = part_id + (ulong)m * (ulong)total;

  __local float b_v[128];
  __local uint b_i[128];
  __local uint s_sg_any[2][4];

  if (k_eff == 1u) {
    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;
    for (uint i = lid; i < total; i += 64u) {
      const float v = LOAD_F32(pv_m + i);
      const uint id = LOAD_U32(pi_m + i);
      if (id != 0xFFFFFFFFu && !isnan(v) && topk_pair_greater(v, id, best_v, best_i)) {
        best_v = v;
        best_i = id;
      }
    }
    b_v[lid] = best_v;
    b_i[lid] = best_i;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint step = 32u; step > 0u; step >>= 1) {
      if (lid < step) {
        if (topk_pair_greater(b_v[lid + step], b_i[lid + step], b_v[lid], b_i[lid])) {
          b_v[lid] = b_v[lid + step];
          b_i[lid] = b_i[lid + step];
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0u) {
      uint chosen_id = b_i[0];
      if (forced_row_ids != 0 && chosen_id == 0xFFFFFFFFu) {
        const uint fid = LOAD_U32(forced_row_ids + m);
        if (fid < V) chosen_id = fid;
      }
      if (out_val != 0) out_val[m] = b_v[0];
      if (out_id != 0) out_id[m] = chosen_id;
      if (out_cutoff != 0) out_cutoff[m] = b_v[0];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    return;
  }

  b_v[lid] = -INFINITY;
  b_i[lid] = 0xFFFFFFFFu;
  barrier(CLK_LOCAL_MEM_FENCE);

  uint iter = 0u;
  for (uint base = 0u; base < total; base += 64u, ++iter) {
    const uint idx = base + lid;
    const float thresh_v = b_v[k_eff - 1u];
    const uint thresh_i = b_i[k_eff - 1u];
    const float val = (idx < total) ? LOAD_F32(pv_m + idx) : -INFINITY;
    const uint id = (idx < total) ? LOAD_U32(pi_m + idx) : 0xFFFFFFFFu;
    const int valid = (idx < total && id != 0xFFFFFFFFu && !isnan(val)) ? 1 : 0;
    const int beats = (valid && topk_pair_greater(val, id, thresh_v, thresh_i)) ? 1 : 0;
    const int sg_hit = sub_group_any(beats);
    const uint cbuf = iter & 1u;
    if (sglid == 0u) s_sg_any[cbuf][sgid] = (uint)sg_hit;
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint any_hit = s_sg_any[cbuf][0] | s_sg_any[cbuf][1] |
                         s_sg_any[cbuf][2] | s_sg_any[cbuf][3];
    if (any_hit != 0u) {
      b_v[64u + lid] = beats ? val : -INFINITY;
      b_i[64u + lid] = beats ? id : 0xFFFFFFFFu;
      barrier(CLK_LOCAL_MEM_FENCE);
      slm_bitonic_sort_128_desc(b_v, b_i, lid);
      if (lid >= k_eff) {
        b_v[lid] = -INFINITY;
        b_i[lid] = 0xFFFFFFFFu;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }

  // Optional forced token injection (sampled MTP verification): if `forced_row_ids[m] < V`
  // fell outside coarse top-K, place it into slot `k_eff - 1` so Stage 3 always scores it
  // with exact 0-ULP `W8_XE` without affecting `out_cutoff`.
  if (lid == 0u && out_cutoff != 0) {
    out_cutoff[m] = b_v[k_eff - 1u];
  }
  if (forced_row_ids != 0 && out_id != 0) {
    if (lid == 0u) {
      const uint fid = LOAD_U32(forced_row_ids + m);
      if (fid < V) {
        uint found = 0u;
        for (uint c = 0u; c < k_eff; ++c) {
          if (b_i[c] == fid) {
            found = 1u;
            break;
          }
        }
        if (found == 0u) {
          b_i[k_eff - 1u] = fid;
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  if (lid < k_eff) {
    const ulong dst = (ulong)m * (ulong)k_eff + (ulong)lid;
    if (out_val != 0) out_val[dst] = b_v[lid];
    if (out_id != 0) out_id[dst] = b_i[lid];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}

// ----------------------------------------------------------------------------
// Stage 3 (HI6): Compact surviving row IDs (`isnan(z_ub) || z_ub >= cutoff ||
// v == forced_id`) and initialize pruned outputs to `-INFINITY`. Sets
// `surv_overflow[m] = 1` if survivor count exceeds `max_survivors` so Stage 5
// guarantees exactness.
// ----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void lm_head_hi6_collect_survivors_kernel(__global const float* __restrict__ z_ub,
                                                   __global const float* __restrict__ cutoff,
                                                   __global const uint* __restrict__ forced_row_ids,
                                                   __global float* __restrict__ logits_out,
                                                   __global uint* __restrict__ surv_ids,
                                                   __global uint* __restrict__ surv_count,
                                                   __global uint* __restrict__ surv_overflow,
                                                   uint V,
                                                   uint max_survivors) {
  const uint m = get_group_id(1);
  const uint wg = get_group_id(0);
  const uint ng = get_num_groups(0);
  const uint lid = get_local_id(0);
  const uint lsize = get_local_size(0);

  const float tau = LOAD_F32(cutoff + m);
  const uint forced_id = (forced_row_ids != 0) ? LOAD_U32(forced_row_ids + m) : 0xFFFFFFFFu;
  __global const float* ub_m = z_ub + (ulong)m * (ulong)V;
  __global float* out_m = logits_out + (ulong)m * (ulong)V;
  __global uint* ids_m = surv_ids + (ulong)m * (ulong)max_survivors;

  const uint stride = ng * lsize;
  for (uint v = wg * lsize + lid; v < V; v += stride) {
    out_m[v] = -INFINITY;
    const float u = ub_m[v];
    if (isnan(u) || u >= tau || v == forced_id) {
      const uint pos = atomic_inc(surv_count + m);
      if (pos < max_survivors) {
        ids_m[pos] = v;
      } else {
        atomic_xchg(surv_overflow + m, 1u);
      }
    }
  }
}

// ----------------------------------------------------------------------------
// Stage 4 (Shared HI6 Survivors & Proxy3 Top-64): Exact 0-ULP W8_XE row-gather
// dot kernel. One SG=8 cooperatively evaluates 1 candidate row (lane `u` = 0..7
// handles word `u` of each `kb32` block and sums `d_0..d_7` in exact left-to-right
// `sg8_range_w8` order -> 0-ULP bit-identical to `gemv_sg8_w8_xe`!).
// ----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void lm_head_w8_gather_dot_kernel(__global const uchar* __restrict__ W8,
                                           __global const float* __restrict__ X,
                                           __global const uint* __restrict__ cand_ids,
                                           __global const uint* __restrict__ cand_counts,
                                           __global const uint* __restrict__ skip_row_flags,
                                           __global float* __restrict__ out_buf,
                                           uint V,
                                           uint K,
                                           uint gs_shift,
                                           uint cand_stride,
                                           uint scatter_to_vocab) {
  const uint m = get_group_id(1);
  if (skip_row_flags != 0 && LOAD_U32(skip_row_flags + m) != 0u) return;

  const uint lane = get_sub_group_local_id();
  const uint sg_per_wg = get_local_size(0) >> 3;
  const uint sg_global = get_group_id(0) * sg_per_wg + get_sub_group_id();
  const uint total_sgs = get_num_groups(0) * sg_per_wg;

  const uint raw_cnt = (cand_counts != 0) ? LOAD_U32(cand_counts + m) : cand_stride;
  const uint count_m = min(raw_cnt, cand_stride);
  if (sg_global >= count_m) return;

  const uint gs = 32u << gs_shift;
  const uint nb_cnt = (V + 7u) >> 3;
  const uint k_pad = (K + gs - 1u) & ~(gs - 1u);
  const uint kb32 = k_pad >> 5;
  const uint num_kg = kb32 >> gs_shift;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 256ul;

  __global const uint* p1_base = (__global const uint*)W8;
  __global const ushort* p2_base = (__global const ushort*)(W8 + p1_bytes);
  __global const float* xm = X + (ulong)m * (ulong)K;
  __global const float4* x4 = (__global const float4*)xm;
  __global const uint* ids_m = cand_ids + (ulong)m * (ulong)cand_stride;
  const uint full_kb32 = K >> 5;

  for (uint idx = sg_global; idx < count_m; idx += total_sgs) {
    const uint v = LOAD_U32(ids_m + idx);
    if (v >= V) {
      if (scatter_to_vocab == 0u && lane == 0u) {
        out_buf[(ulong)m * (ulong)cand_stride + (ulong)idx] = -INFINITY;
      }
      continue;
    }

    const uint nb = v >> 3;
    const uint row_lane = v & 7u;
    __global const uint* p1_nb = p1_base + ((ulong)nb * (ulong)kb32) * 64ul;
    __global const ushort* p2_row = p2_base + ((ulong)nb * (ulong)num_kg) * 8ul + row_lane;

    float acc = 0.0f;
    for (uint kb = 0u; kb < full_kb32; ++kb) {
      const float sc = u16_to_f32(p2_row[(kb >> gs_shift) * 8u]);
      const uint wu = p1_nb[(ulong)kb * 64ul + (ulong)lane * 8ul + row_lane];
      const float4 xv = LOAD_X4(x4 + (kb << 3) + lane, 0);
      const float d = dot(convert_float4(as_char4(wu)), xv);
      const float s = sg8_ordered_sum8(d);
      if (lane == 0u) {
        acc = fma(sc, s, acc);
      }
    }

    if ((K & 31u) != 0u && lane == 0u) {
      const uint kb = full_kb32;
      const float sc = u16_to_f32(p2_row[(kb >> gs_shift) * 8u]);
      float s = 0.0f;
      for (uint u = 0u; u < 8u; ++u) {
        const uint wu = p1_nb[(ulong)kb * 64ul + (ulong)u * 8ul + row_lane];
        const uint k0 = kb * 32u + u * 4u;
        for (uint b = 0u; b < 4u; ++b) {
          if (k0 + b < K) {
            s = fma((float)(char)((wu >> (b * 8u)) & 0xFFu), LOAD_F32(xm + k0 + b), s);
          }
        }
      }
      acc = fma(sc, s, acc);
    }

    if (lane == 0u) {
      if (scatter_to_vocab != 0u) {
        out_buf[(ulong)m * (ulong)V + (ulong)v] = acc;
      } else {
        out_buf[(ulong)m * (ulong)cand_stride + (ulong)idx] = acc;
      }
    }
  }
}

// ----------------------------------------------------------------------------
// Stage 5 (HI6 Overflow Fallback): Only active for rows `m` where survivor count
// exceeded `max_survivors` (e.g., adversarial all-tie inputs). Evaluates exact
// 0-ULP `W8_XE` via `intel_sub_group_block_read8`, skipping dead subgroups.
// ----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void lm_head_hi6_overflow_refine_kernel(__global const uchar* __restrict__ W8,
                                                 __global const float* __restrict__ X,
                                                 __global const float* __restrict__ z_ub,
                                                 __global const float* __restrict__ cutoff,
                                                 __global const uint* __restrict__ forced_row_ids,
                                                 __global const uint* __restrict__ surv_overflow,
                                                 __global float* __restrict__ logits_out,
                                                 uint V,
                                                 uint K,
                                                 uint gs_shift) {
  const uint m = get_group_id(1);
  if (LOAD_U32(surv_overflow + m) == 0u) return;

  const uint nb = get_global_id(0) >> 3;
  const uint lane = get_sub_group_local_id();
  const uint nb_cnt = (V + 7u) >> 3;
  if (nb >= nb_cnt) return;
  const uint v = nb * 8u + lane;

  const float tau = LOAD_F32(cutoff + m);
  const uint forced_id = (forced_row_ids != 0) ? LOAD_U32(forced_row_ids + m) : 0xFFFFFFFFu;
  __global const float* ub_m = z_ub + (ulong)m * (ulong)V;
  const int alive =
      (v < V && (isnan(ub_m[v]) || ub_m[v] >= tau || v == forced_id)) ? 1 : 0;
  if (!sub_group_any(alive)) return;

  const uint gs = 32u << gs_shift;
  const uint k_pad = (K + gs - 1u) & ~(gs - 1u);
  const uint kb32 = k_pad >> 5;
  const uint num_kg = kb32 >> gs_shift;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 256ul;

  __global const uint* p1_nb = (__global const uint*)W8 + ((ulong)nb * (ulong)kb32) * 64ul;
  __global const ushort* p2_nb =
      (__global const ushort*)(W8 + p1_bytes) + ((ulong)nb * (ulong)num_kg) * 8ul + lane;
  __global const float* xm = X + (ulong)m * (ulong)K;
  __global const float4* x4 = (__global const float4*)xm;

  const uint full_kb32 = K >> 5;
  float acc = 0.0f;
  for (uint kb = 0u; kb < full_kb32; ++kb) {
    const float sc = u16_to_f32(p2_nb[(kb >> gs_shift) * 8u]);
    const uint8 w = intel_sub_group_block_read8(p1_nb + (ulong)kb * 64ul);
    const uint k4 = kb << 3;
    const float s = dot(convert_float4(as_char4(w.s0)), LOAD_X4(x4 + k4, 0)) +
                    dot(convert_float4(as_char4(w.s1)), LOAD_X4(x4 + k4, 1)) +
                    dot(convert_float4(as_char4(w.s2)), LOAD_X4(x4 + k4, 2)) +
                    dot(convert_float4(as_char4(w.s3)), LOAD_X4(x4 + k4, 3)) +
                    dot(convert_float4(as_char4(w.s4)), LOAD_X4(x4 + k4, 4)) +
                    dot(convert_float4(as_char4(w.s5)), LOAD_X4(x4 + k4, 5)) +
                    dot(convert_float4(as_char4(w.s6)), LOAD_X4(x4 + k4, 6)) +
                    dot(convert_float4(as_char4(w.s7)), LOAD_X4(x4 + k4, 7));
    acc = fma(sc, s, acc);
  }
  if ((K & 31u) != 0u) {
    const uint kb = full_kb32;
    const float sc = u16_to_f32(p2_nb[(kb >> gs_shift) * 8u]);
    const uint8 w = intel_sub_group_block_read8(p1_nb + (ulong)kb * 64ul);
    const uint wa[8] = {w.s0, w.s1, w.s2, w.s3, w.s4, w.s5, w.s6, w.s7};
    float s = 0.0f;
    for (uint u = 0u; u < 8u; ++u) {
      const uint k0 = kb * 32u + u * 4u;
      const uint wu = wa[u];
      for (uint b = 0u; b < 4u; ++b) {
        if (k0 + b < K) {
          s = fma((float)(char)((wu >> (b * 8u)) & 0xFFu), LOAD_F32(xm + k0 + b), s);
        }
      }
    }
    acc = fma(sc, s, acc);
  }

  if (v < V && alive) {
    logits_out[(ulong)m * (ulong)V + (ulong)v] = acc;
  }
}

// ----------------------------------------------------------------------------
// Stage 0 (Proxy3): Precompute per-128-col activation sums `x_sum_g128[m, kg]`
// across `M = 1..8` rows (1 WG per row, `SG = 16`, `local_x = 64`).
// ----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void lm_head_proxy3_prep_x_kernel(__global const float* __restrict__ X,
                                           __global float* __restrict__ x_sum_g128,
                                           uint M,
                                           uint K,
                                           uint num_kg128) {
  const uint m = get_group_id(1);
  if (m >= M) return;
  const uint lid = get_local_id(0);
  const uint lsize = get_local_size(0);

  __global const float* xm = X + (ulong)m * (ulong)K;
  __global float* dst_m = x_sum_g128 + (ulong)m * (ulong)num_kg128;

  for (uint kg = lid; kg < num_kg128; kg += lsize) {
    const uint k0 = kg << 7;
    const uint k1 = min(k0 + 128u, K);
    float s = 0.0f;
    uint k = k0;
    for (; k + 4u <= k1; k += 4u) {
      const float4 xv = LOAD_X4((__global const float4*)(xm + k), 0);
      s += (xv.x + xv.y) + (xv.z + xv.w);
    }
    for (; k < k1; ++k) {
      s += LOAD_F32(xm + k);
    }
    dst_m[kg] = s;
  }
}

#define DEFINE_PROXY3_SCORE_BM(BM)                                                                 \
inline void proxy3_accum_kb32_full_bm##BM(uint w0,                                                 \
                                          uint w1,                                                 \
                                          uint w2,                                                 \
                                          __global const float* __restrict__ X,                    \
                                          uint k0,                                                 \
                                          uint M,                                                  \
                                          uint K,                                                  \
                                          float* qx) {                                             \
  {                                                                                                \
    const float4 wf =                                                                              \
        convert_float4(as_uchar4((w0 & 0x03030303u) | ((w2 & 0x01010101u) << 2)));                 \
    __attribute__((opencl_unroll_hint(BM)))                                                        \
    for (uint m = 0u; m < (BM); ++m) {                                                             \
      const uint mr = (m < M) ? m : 0u;                                                            \
      qx[m] += dot(wf, LOAD_X4((__global const float4*)(X + (ulong)mr * (ulong)K + k0), 0));       \
    }                                                                                              \
  }                                                                                                \
  {                                                                                                \
    const float4 wf =                                                                              \
        convert_float4(as_uchar4(((w0 >> 2) & 0x03030303u) | ((w2 & 0x02020202u) << 1)));          \
    __attribute__((opencl_unroll_hint(BM)))                                                        \
    for (uint m = 0u; m < (BM); ++m) {                                                             \
      const uint mr = (m < M) ? m : 0u;                                                            \
      qx[m] += dot(wf, LOAD_X4((__global const float4*)(X + (ulong)mr * (ulong)K + k0), 1));       \
    }                                                                                              \
  }                                                                                                \
  {                                                                                                \
    const float4 wf =                                                                              \
        convert_float4(as_uchar4(((w0 >> 4) & 0x03030303u) | (w2 & 0x04040404u)));                 \
    __attribute__((opencl_unroll_hint(BM)))                                                        \
    for (uint m = 0u; m < (BM); ++m) {                                                             \
      const uint mr = (m < M) ? m : 0u;                                                            \
      qx[m] += dot(wf, LOAD_X4((__global const float4*)(X + (ulong)mr * (ulong)K + k0), 2));       \
    }                                                                                              \
  }                                                                                                \
  {                                                                                                \
    const float4 wf =                                                                              \
        convert_float4(as_uchar4(((w0 >> 6) & 0x03030303u) | ((w2 >> 1) & 0x04040404u)));          \
    __attribute__((opencl_unroll_hint(BM)))                                                        \
    for (uint m = 0u; m < (BM); ++m) {                                                             \
      const uint mr = (m < M) ? m : 0u;                                                            \
      qx[m] += dot(wf, LOAD_X4((__global const float4*)(X + (ulong)mr * (ulong)K + k0), 3));       \
    }                                                                                              \
  }                                                                                                \
  {                                                                                                \
    const float4 wf =                                                                              \
        convert_float4(as_uchar4((w1 & 0x03030303u) | ((w2 >> 2) & 0x04040404u)));                 \
    __attribute__((opencl_unroll_hint(BM)))                                                        \
    for (uint m = 0u; m < (BM); ++m) {                                                             \
      const uint mr = (m < M) ? m : 0u;                                                            \
      qx[m] += dot(wf, LOAD_X4((__global const float4*)(X + (ulong)mr * (ulong)K + k0), 4));       \
    }                                                                                              \
  }                                                                                                \
  {                                                                                                \
    const float4 wf =                                                                              \
        convert_float4(as_uchar4(((w1 >> 2) & 0x03030303u) | ((w2 >> 3) & 0x04040404u)));          \
    __attribute__((opencl_unroll_hint(BM)))                                                        \
    for (uint m = 0u; m < (BM); ++m) {                                                             \
      const uint mr = (m < M) ? m : 0u;                                                            \
      qx[m] += dot(wf, LOAD_X4((__global const float4*)(X + (ulong)mr * (ulong)K + k0), 5));       \
    }                                                                                              \
  }                                                                                                \
  {                                                                                                \
    const float4 wf =                                                                              \
        convert_float4(as_uchar4(((w1 >> 4) & 0x03030303u) | ((w2 >> 4) & 0x04040404u)));          \
    __attribute__((opencl_unroll_hint(BM)))                                                        \
    for (uint m = 0u; m < (BM); ++m) {                                                             \
      const uint mr = (m < M) ? m : 0u;                                                            \
      qx[m] += dot(wf, LOAD_X4((__global const float4*)(X + (ulong)mr * (ulong)K + k0), 6));       \
    }                                                                                              \
  }                                                                                                \
  {                                                                                                \
    const float4 wf =                                                                              \
        convert_float4(as_uchar4(((w1 >> 6) & 0x03030303u) | ((w2 >> 5) & 0x04040404u)));          \
    __attribute__((opencl_unroll_hint(BM)))                                                        \
    for (uint m = 0u; m < (BM); ++m) {                                                             \
      const uint mr = (m < M) ? m : 0u;                                                            \
      qx[m] += dot(wf, LOAD_X4((__global const float4*)(X + (ulong)mr * (ulong)K + k0), 7));       \
    }                                                                                              \
  }                                                                                                \
}                                                                                                  \
                                                                                                   \
inline void proxy3_accum_kb32_tail_bm##BM(uint w0,                                                 \
                                          uint w1,                                                 \
                                          uint w2,                                                 \
                                          __global const float* __restrict__ X,                    \
                                          uint k0,                                                 \
                                          uint M,                                                  \
                                          uint K,                                                  \
                                          float* qx) {                                             \
  if (k0 >= K) return;                                                                             \
  if (k0 + 32u <= K) {                                                                             \
    proxy3_accum_kb32_full_bm##BM(w0, w1, w2, X, k0, M, K, qx);                                    \
    return;                                                                                        \
  }                                                                                                \
  for (uint g = 0u; g < 8u; ++g) {                                                                 \
    const uint lo_w = (g < 4u) ? w0 : w1;                                                          \
    const uint q4 = ((lo_w >> ((g & 3u) * 2u)) & 0x03030303u) | (((w2 >> g) & 0x01010101u) << 2);  \
    for (uint b = 0u; b < 4u; ++b) {                                                               \
      const uint k = k0 + g * 4u + b;                                                              \
      if (k < K) {                                                                                 \
        const float wf = (float)((q4 >> (b * 8u)) & 0xFFu);                                        \
        __attribute__((opencl_unroll_hint(BM)))                                                    \
        for (uint m = 0u; m < (BM); ++m) {                                                         \
          const uint mr = (m < M) ? m : 0u;                                                        \
          qx[m] = fma(wf, LOAD_F32(X + (ulong)mr * (ulong)K + k), qx[m]);                          \
        }                                                                                          \
      }                                                                                            \
    }                                                                                              \
  }                                                                                                \
}                                                                                                  \
                                                                                                   \
__attribute__((intel_reqd_sub_group_size(8)))                                                      \
__kernel void lm_head_proxy3_score_bm##BM##_kernel(__global const uint* __restrict__ q3_p1,        \
                                                   __global const ushort* __restrict__ p2_scale_zp,\
                                                   __global const float* __restrict__ X,           \
                                                   __global const float* __restrict__ x_sum_g128,  \
                                                   __global float* __restrict__ proxy_scores,      \
                                                   uint M,                                         \
                                                   uint V,                                         \
                                                   uint K) {                                       \
  const uint nb = get_global_id(0) >> 3;                                                           \
  const uint lane = get_sub_group_local_id();                                                      \
  const uint nb_cnt = (V + 7u) >> 3;                                                               \
  if (nb >= nb_cnt || M == 0u) return;                                                             \
  const uint v = nb * 8u + lane;                                                                   \
                                                                                                   \
  const uint k_pad = (K + 127u) & ~127u;                                                           \
  const uint num_kg128 = k_pad >> 7;                                                               \
  const uint full_kg128 = K >> 7;                                                                  \
                                                                                                   \
  __global const uint* p1_nb = q3_p1 + ((ulong)nb * (ulong)num_kg128) * 96ul;                      \
  __global const ushort* p2_nb = p2_scale_zp + ((ulong)nb * (ulong)num_kg128) * 16ul;              \
                                                                                                   \
  float acc[BM];                                                                                   \
  __attribute__((opencl_unroll_hint(BM)))                                                          \
  for (uint m = 0u; m < (BM); ++m) acc[m] = 0.0f;                                                  \
                                                                                                   \
  for (uint kg = 0u; kg < full_kg128; ++kg) {                                                      \
    const ushort2 sz = intel_sub_group_block_read_us2(p2_nb + (ulong)kg * 16ul);                   \
    const float sc = u16_to_f32(sz.s0);                                                            \
    const float zp = u16_to_f32(sz.s1);                                                            \
    const uint8 wa = intel_sub_group_block_read8(p1_nb + (ulong)kg * 96ul);                        \
    const uint4 wb = intel_sub_group_block_read4(p1_nb + (ulong)kg * 96ul + 64ul);                 \
                                                                                                   \
    float qx[BM];                                                                                  \
    __attribute__((opencl_unroll_hint(BM)))                                                        \
    for (uint m = 0u; m < (BM); ++m) qx[m] = 0.0f;                                                 \
                                                                                                   \
    const uint base_k = kg << 7;                                                                   \
    proxy3_accum_kb32_full_bm##BM(wa.s0, wa.s1, wa.s2, X, base_k + 0u, M, K, qx);                  \
    proxy3_accum_kb32_full_bm##BM(wa.s3, wa.s4, wa.s5, X, base_k + 32u, M, K, qx);                 \
    proxy3_accum_kb32_full_bm##BM(wa.s6, wa.s7, wb.s0, X, base_k + 64u, M, K, qx);                 \
    proxy3_accum_kb32_full_bm##BM(wb.s1, wb.s2, wb.s3, X, base_k + 96u, M, K, qx);                 \
                                                                                                   \
    __attribute__((opencl_unroll_hint(BM)))                                                        \
    for (uint m = 0u; m < (BM); ++m) {                                                             \
      const uint mr = (m < M) ? m : 0u;                                                            \
      const float xs = LOAD_F32(x_sum_g128 + (ulong)mr * (ulong)num_kg128 + kg);                   \
      acc[m] = fma(sc, qx[m], fma(zp, xs, acc[m]));                                                \
    }                                                                                              \
  }                                                                                                \
                                                                                                   \
  if ((K & 127u) != 0u) {                                                                          \
    const uint kg = full_kg128;                                                                    \
    const ushort2 sz = intel_sub_group_block_read_us2(p2_nb + (ulong)kg * 16ul);                   \
    const float sc = u16_to_f32(sz.s0);                                                            \
    const float zp = u16_to_f32(sz.s1);                                                            \
    const uint8 wa = intel_sub_group_block_read8(p1_nb + (ulong)kg * 96ul);                        \
    const uint4 wb = intel_sub_group_block_read4(p1_nb + (ulong)kg * 96ul + 64ul);                 \
                                                                                                   \
    float qx[BM];                                                                                  \
    __attribute__((opencl_unroll_hint(BM)))                                                        \
    for (uint m = 0u; m < (BM); ++m) qx[m] = 0.0f;                                                 \
                                                                                                   \
    const uint base_k = kg << 7;                                                                   \
    proxy3_accum_kb32_tail_bm##BM(wa.s0, wa.s1, wa.s2, X, base_k + 0u, M, K, qx);                  \
    proxy3_accum_kb32_tail_bm##BM(wa.s3, wa.s4, wa.s5, X, base_k + 32u, M, K, qx);                 \
    proxy3_accum_kb32_tail_bm##BM(wa.s6, wa.s7, wb.s0, X, base_k + 64u, M, K, qx);                 \
    proxy3_accum_kb32_tail_bm##BM(wb.s1, wb.s2, wb.s3, X, base_k + 96u, M, K, qx);                 \
                                                                                                   \
    __attribute__((opencl_unroll_hint(BM)))                                                        \
    for (uint m = 0u; m < (BM); ++m) {                                                             \
      const uint mr = (m < M) ? m : 0u;                                                            \
      const float xs = LOAD_F32(x_sum_g128 + (ulong)mr * (ulong)num_kg128 + kg);                   \
      acc[m] = fma(sc, qx[m], fma(zp, xs, acc[m]));                                                \
    }                                                                                              \
  }                                                                                                \
                                                                                                   \
  if (v < V) {                                                                                     \
    __attribute__((opencl_unroll_hint(BM)))                                                        \
    for (uint m = 0u; m < (BM); ++m) {                                                             \
      if (m < M) {                                                                                 \
        proxy_scores[(ulong)m * (ulong)V + (ulong)v] = acc[m];                                     \
      }                                                                                            \
    }                                                                                              \
  }                                                                                                \
}

DEFINE_PROXY3_SCORE_BM(1)
DEFINE_PROXY3_SCORE_BM(4)
DEFINE_PROXY3_SCORE_BM(8)

// Optional Proxy3 full-vocab scatter helpers (initialize `[M, V]` to `-INFINITY`, then write
// rescored top-K + forced exact logits into `scatter_logits_out[m, id]`).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void lm_head_proxy3_scatter_init_kernel(__global float* __restrict__ scatter_logits_out,
                                                 uint V) {
  const uint m = get_group_id(1);
  const uint wg = get_group_id(0);
  const uint ng = get_num_groups(0);
  const uint lid = get_local_id(0);
  const uint lsize = get_local_size(0);
  __global float* dst = scatter_logits_out + (ulong)m * (ulong)V;
  const uint stride = ng * lsize;
  for (uint v = wg * lsize + lid; v < V; v += stride) {
    dst[v] = -INFINITY;
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void lm_head_proxy3_scatter_write_kernel(__global const uint* __restrict__ cand_ids,
                                                  __global const float* __restrict__ cand_logits,
                                                  __global float* __restrict__ scatter_logits_out,
                                                  uint V,
                                                  uint top_k) {
  const uint m = get_group_id(1);
  const uint lid = get_local_id(0);
  if (lid < top_k) {
    const uint id = LOAD_U32(cand_ids + (ulong)m * (ulong)top_k + lid);
    if (id < V) {
      scatter_logits_out[(ulong)m * (ulong)V + (ulong)id] =
          LOAD_F32(cand_logits + (ulong)m * (ulong)top_k + lid);
    }
  }
}
// END_V16_T03_SCREENED_LM_HEAD

// BEGIN_V18_T02_TWO_LEVEL_HEAD
// ============================================================================
// ARCJet v1.8 — Two-Level Screened LM Head (1b+top32 LUT8 -> 2b g128+I8 ->
// Exact W8_XE / W4_XE Stage 3, M = 1..8, 1 <= K2 <= 128, 0 GRF spills design)
// Every SLM helper ends with a trailing `barrier(CLK_LOCAL_MEM_FENCE);`.
// ============================================================================

inline uint two_lvl_float_to_ordered_uint(float f) {
  const uint u = as_uint(f);
  return ((u & 0x80000000u) != 0u) ? ~u : (u | 0x80000000u);
}

inline float two_lvl_ordered_uint_to_float(uint u) {
  const uint raw = ((u & 0x80000000u) != 0u) ? (u & 0x7FFFFFFFu) : ~u;
  return as_float(raw);
}

inline uint two_lvl_pack4_s8(int b0, int b1, int b2, int b3) {
  return ((uint)b0 & 0xFFu) | (((uint)b1 & 0xFFu) << 8) | (((uint)b2 & 0xFFu) << 16) |
         (((uint)b3 & 0xFFu) << 24);
}

inline int two_lvl_dp4a_u8s8(uint u8x4, uint s8x4, int acc) {
#if defined(__opencl_c_integer_dot_product_input_4x8bit_packed)
  return dot_acc_sat_4x8packed_us_int(u8x4, s8x4, acc);
#else
  const uchar4 u = as_uchar4(u8x4);
  const char4 s = as_char4(s8x4);
  return acc + (int)u.x * (int)s.x + (int)u.y * (int)s.y + (int)u.z * (int)s.z +
         (int)u.w * (int)s.w;
#endif
}

// Reusable 64-lane SLM max reduction helper (trailing barrier prevents SLM WAR races).
inline float two_lvl_slm_reduce_max_64(__local float* s_buf, uint lid, float val) {
  s_buf[lid] = val;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint step = 32u; step > 0u; step >>= 1) {
    if (lid < step) {
      s_buf[lid] = fmax(s_buf[lid], s_buf[lid + step]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  const float res = s_buf[0];
  barrier(CLK_LOCAL_MEM_FENCE);
  return res;
}

// Reusable 64-lane SLM min reduction helper (trailing barrier prevents SLM WAR races).
inline float two_lvl_slm_reduce_min_64(__local float* s_buf, uint lid, float val) {
  s_buf[lid] = val;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint step = 32u; step > 0u; step >>= 1) {
    if (lid < step) {
      s_buf[lid] = fmin(s_buf[lid], s_buf[lid + step]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  const float res = s_buf[0];
  barrier(CLK_LOCAL_MEM_FENCE);
  return res;
}

// Parallel 256-element bitonic sort in SLM using 128 work-items (descending by (val, -id)).
// Ends with trailing `barrier(CLK_LOCAL_MEM_FENCE);` so callers can immediately reuse SLM.
inline void two_lvl_slm_bitonic_sort_256_desc(__local float* b_v, __local uint* b_i, uint lid) {
  for (uint k = 2u; k <= 256u; k <<= 1) {
    for (uint j = k >> 1; j > 0u; j >>= 1) {
      const uint p = ((lid & ~(j - 1u)) << 1) | (lid & (j - 1u));
      const uint q = p | j;
      const float vp = b_v[p];
      const uint ip = b_i[p];
      const float vq = b_v[q];
      const uint iq = b_i[q];
      const int want_desc = ((p & k) == 0u) ? 1 : 0;
      const int q_gt_p = topk_pair_greater(vq, iq, vp, ip);
      const int do_swap = want_desc ? q_gt_p : (!q_gt_p && (vp != vq || ip != iq));
      if (do_swap) {
        b_v[p] = vq;
        b_i[p] = iq;
        b_v[q] = vp;
        b_i[q] = ip;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}

// ----------------------------------------------------------------------------
// Stage 0: Quantize X[m, 0..H-1] into non-outlier INT8 `x_q`, per-128-col sums
// `x_g`, outlier INT16 `x_o`, 4-bit T-MAC `lut_i16`, and 4-bit FP32 `out_lut`.
// Also initializes Stage-1 histogram, minmax bounds, and candidate counters.
// Grid: (1, M), local_x = 64, SG = 16.
// ----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void lm_head_2lvl_prep_x_kernel(__global const float* __restrict__ X,
                                         __global const uint* __restrict__ outlier_cols,
                                         __global char* __restrict__ x_q,
                                         __global float* __restrict__ x_s,
                                         __global float* __restrict__ x_g,
                                         __global short* __restrict__ x_o,
                                         __global float* __restrict__ x_os,
                                         __global short* __restrict__ lut_i16,
                                         __global float* __restrict__ out_lut,
                                         __global uint* __restrict__ s1_minmax,
                                         __global uint* __restrict__ s1_hist,
                                         __global uint* __restrict__ s1_eq_used,
                                         __global uint* __restrict__ s1_count,
                                         uint M,
                                         uint H,
                                         uint H_pad,
                                         uint top_outl) {
  const uint m = get_group_id(1);
  if (m >= M) return;
  const uint lid = get_local_id(0);
  const uint lsize = get_local_size(0);

  __local uint s_ocols[32];
  __local float s_xof[32];
  __local float s_red[64];

  if (lid == 0u) {
    s1_minmax[m * 2u + 0u] = 0xFFFFFFFFu;
    s1_minmax[m * 2u + 1u] = 0u;
    s1_eq_used[m] = 0u;
    s1_count[m] = 0u;
  }
  __global uint* hist_m = s1_hist + (ulong)m * 2048ul;
  for (uint b = lid; b < 2048u; b += lsize) {
    hist_m[b] = 0u;
  }

  __global const float* xm = X + (ulong)m * (ulong)H;
  if (lid < 32u) {
    if (lid < top_outl && outlier_cols != 0) {
      const uint col = LOAD_U32(outlier_cols + lid);
      s_ocols[lid] = col;
      s_xof[lid] = (col < H) ? LOAD_F32(xm + col) : 0.0f;
    } else {
      s_ocols[lid] = 0xFFFFFFFFu;
      s_xof[lid] = 0.0f;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Outlier INT16 quantization + FP32 4-bit outlier sign LUTs.
  const float my_mo = (lid < top_outl) ? fabs(s_xof[lid]) : 0.0f;
  const float mo = two_lvl_slm_reduce_max_64(s_red, lid, my_mo);
  const float xos_val = (mo > 0.0f) ? (mo / 32767.0f) : 1.0f;
  const float inv_xos = (mo > 0.0f) ? (32767.0f / mo) : 0.0f;
  if (lid == 0u) {
    x_os[m] = xos_val;
  }
  if (lid < 32u) {
    short qv = 0;
    if (lid < top_outl && mo > 0.0f) {
      const float qf = clamp(rint(s_xof[lid] * inv_xos), -32767.0f, 32767.0f);
      qv = (short)(int)qf;
    }
    x_o[(ulong)m * 32ul + lid] = qv;
  }

  __global float* olut_m = out_lut + (ulong)m * 128ul;
  for (uint idx = lid; idx < 128u; idx += lsize) {
    const uint g = idx >> 4;
    const uint mask = idx & 15u;
    float s = 0.0f;
    for (uint j = 0u; j < 4u; ++j) {
      const uint k = g * 4u + j;
      if (k < top_outl) {
        const float xv = s_xof[k];
        s += (((mask >> j) & 1u) != 0u) ? xv : -xv;
      }
    }
    olut_m[idx] = s;
  }

  // Non-outlier absmax across 0..H-1.
  float my_mx = 0.0f;
  for (uint k = lid; k < H; k += lsize) {
    int is_o = 0;
    for (uint j = 0u; j < top_outl; ++j) {
      if (s_ocols[j] == k) {
        is_o = 1;
        break;
      }
    }
    if (is_o == 0) {
      my_mx = fmax(my_mx, fabs(LOAD_F32(xm + k)));
    }
  }
  const float mx = two_lvl_slm_reduce_max_64(s_red, lid, my_mx);
  const float xs_val = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;
  const float inv_xs = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
  if (lid == 0u) {
    x_s[m] = xs_val;
  }

  // Quantize non-outlier channels to INT8 (zero at outliers and padded cols >= H).
  __global char* xq_m = x_q + (ulong)m * (ulong)H_pad;
  for (uint k = lid; k < H_pad; k += lsize) {
    char q = 0;
    if (k < H && mx > 0.0f) {
      int is_o = 0;
      for (uint j = 0u; j < top_outl; ++j) {
        if (s_ocols[j] == k) {
          is_o = 1;
          break;
        }
      }
      if (is_o == 0) {
        const float qf = clamp(rint(LOAD_F32(xm + k) * inv_xs), -127.0f, 127.0f);
        q = (char)(int)qf;
      }
    }
    xq_m[k] = q;
  }
  barrier(CLK_GLOBAL_MEM_FENCE);

  // Per-128-col sums of x_q for Stage 2.
  const uint ng = H_pad >> 7;
  __global float* xg_m = x_g + (ulong)m * (ulong)ng;
  for (uint g = lid; g < ng; g += lsize) {
    int sum = 0;
    const uint base = g << 7;
    for (uint i = 0u; i < 128u; ++i) {
      sum += (int)xq_m[base + i];
    }
    xg_m[g] = (float)sum;
  }

  // Build exact 4-bit signed T-MAC LUT (`H_pad / 4` groups x 16 int16 entries).
  const uint ngrp4 = H_pad >> 2;
  __global short* lut_m = lut_i16 + (ulong)m * (ulong)ngrp4 * 16ul;
  for (uint g4 = lid; g4 < ngrp4; g4 += lsize) {
    const int a0 = (int)xq_m[g4 * 4u + 0u];
    const int a1 = (int)xq_m[g4 * 4u + 1u];
    const int a2 = (int)xq_m[g4 * 4u + 2u];
    const int a3 = (int)xq_m[g4 * 4u + 3u];
    int sub[16];
    sub[0] = 0;
    sub[1] = a0;
    sub[2] = a1;
    sub[3] = a0 + a1;
    sub[4] = a2;
    sub[5] = a2 + a0;
    sub[6] = a2 + a1;
    sub[7] = a2 + sub[3];
    __attribute__((opencl_unroll_hint(8)))
    for (uint p = 8u; p < 16u; ++p) sub[p] = sub[p - 8u] + a3;
    const int total = sub[15];
    __global short* dst = lut_m + (ulong)g4 * 16ul;
    __attribute__((opencl_unroll_hint(16)))
    for (uint p = 0u; p < 16u; ++p) {
      dst[p] = (short)(sub[p] + sub[p] - total);
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}

// ----------------------------------------------------------------------------
// Stage 1: 1-bit + top-32 outlier T-MAC / hardware dp4a scan across M = 1..8
// rows and up to 4 vocabulary stripes (256 rows/WG) in ONE single coalesced
// `intel_sub_group_block_read4` pass over `h1_gpu_bits`.
// Replaces 32xBM bank-conflicted 16-bit SLM gathers (and 16 KiB/WG LUT reloads)
// with register-shuffled `dp4a` (`2 KiB` conflict-free SLM, 4x fewer WGs,
// 0-ULP integer exact vs LUT16, <= ~63 GRFs at BM=8 -> 0 GRF spills design).
// ALL 64 work-items execute every barrier uniformly.
// ----------------------------------------------------------------------------
#define TWO_LVL_STAGE1_ACCUM_WORD(U_IDX, XP_REG, W0_WORD, W1_WORD, W2_WORD, W3_WORD)               \
  do {                                                                                             \
    const uint xu = intel_sub_group_shuffle((XP_REG), (U_IDX));                                    \
    if (nb0 < nb_cnt) {                                                                            \
      pos0 = two_lvl_dp4a_u8s8(((W0_WORD) >> (U_IDX)) & 0x01010101u, xu, pos0);                    \
    }                                                                                              \
    if (nb1 < nb_cnt) {                                                                            \
      pos1 = two_lvl_dp4a_u8s8(((W1_WORD) >> (U_IDX)) & 0x01010101u, xu, pos1);                    \
    }                                                                                              \
    if (nb2 < nb_cnt) {                                                                            \
      pos2 = two_lvl_dp4a_u8s8(((W2_WORD) >> (U_IDX)) & 0x01010101u, xu, pos2);                    \
    }                                                                                              \
    if (nb3 < nb_cnt) {                                                                            \
      pos3 = two_lvl_dp4a_u8s8(((W3_WORD) >> (U_IDX)) & 0x01010101u, xu, pos3);                    \
    }                                                                                              \
  } while (0)

#define TWO_LVL_STAGE1_WRITE_STRIPE(BM, STRIPE_IDX, DT_ARR)                                        \
  do {                                                                                             \
    const uint wg_blk_s = wg_id + (STRIPE_IDX) * num_gx;                                           \
    if (wg_blk_s < total_wg64) {                                                                   \
      const uint v_s = (wg_blk_s * 8u + sg_id) * 8u + lane;                                        \
      const uint ob_s = (v_s < V) ? h1_out_masks[v_s] : 0u;                                        \
      const float alpha_s = (v_s < V) ? h1_alpha[v_s] : 0.0f;                                      \
      __attribute__((opencl_unroll_hint(BM)))                                                      \
      for (uint m = 0u; m < (BM); ++m) {                                                           \
        float my_mn = INFINITY;                                                                    \
        float my_mx = -INFINITY;                                                                   \
        if (m < M && v_s < V) {                                                                    \
          const uint obase = m * 128u;                                                             \
          const float od =                                                                         \
              ((s_out_lut[obase + 0u + (ob_s & 15u)] +                                             \
                s_out_lut[obase + 16u + ((ob_s >> 4) & 15u)]) +                                    \
               (s_out_lut[obase + 32u + ((ob_s >> 8) & 15u)] +                                     \
                s_out_lut[obase + 48u + ((ob_s >> 12) & 15u)])) +                                  \
              ((s_out_lut[obase + 64u + ((ob_s >> 16) & 15u)] +                                    \
                s_out_lut[obase + 80u + ((ob_s >> 20) & 15u)]) +                                   \
               (s_out_lut[obase + 96u + ((ob_s >> 24) & 15u)] +                                    \
                s_out_lut[obase + 112u + ((ob_s >> 28) & 15u)]));                                  \
          const float sc = fma((float)(DT_ARR)[m], s_xs[m], od) * alpha_s;                         \
          s1_scores[(ulong)m * (ulong)V + (ulong)v_s] = sc;                                        \
          if (isfinite(sc)) {                                                                      \
            my_mn = sc;                                                                            \
            my_mx = sc;                                                                            \
          }                                                                                        \
        }                                                                                          \
        const float wg_mn = two_lvl_slm_reduce_min_64(s_red, lid, my_mn);                          \
        const float wg_mx = two_lvl_slm_reduce_max_64(s_red, lid, my_mx);                          \
        if (m < M && lid == 0u && isfinite(wg_mn) && isfinite(wg_mx)) {                            \
          atomic_min(s1_minmax + m * 2u + 0u, two_lvl_float_to_ordered_uint(wg_mn));               \
          atomic_max(s1_minmax + m * 2u + 1u, two_lvl_float_to_ordered_uint(wg_mx));               \
        }                                                                                          \
      }                                                                                            \
    }                                                                                              \
  } while (0)

#define DEFINE_TWO_LVL_STAGE1_BM(BM)                                                               \
__attribute__((intel_reqd_sub_group_size(8)))                                                      \
__kernel void lm_head_2lvl_stage1_bm##BM##_kernel(__global const uint* __restrict__ h1_gpu_bits,   \
                                                  __global const uint* __restrict__ h1_out_masks,  \
                                                  __global const float* __restrict__ h1_alpha,     \
                                                  __global const short* __restrict__ lut_i16,      \
                                                  __global const float* __restrict__ out_lut,      \
                                                  __global const float* __restrict__ x_s,          \
                                                  __global float* __restrict__ s1_scores,          \
                                                  __global uint* __restrict__ s1_minmax,           \
                                                  uint M,                                          \
                                                  uint V,                                          \
                                                  uint H_pad) {                                    \
  const uint lid = get_local_id(0);                                                                \
  const uint wg_id = get_group_id(0);                                                              \
  const uint num_gx = get_num_groups(0);                                                           \
  const uint sg_id = get_sub_group_id();                                                           \
  const uint lane = get_sub_group_local_id();                                                      \
  const uint nb_cnt = (V + 7u) >> 3;                                                               \
  const uint total_wg64 = (nb_cnt + 7u) >> 3;                                                      \
  const uint nb0 = (wg_id + 0u * num_gx) * 8u + sg_id;                                             \
  const uint nb1 = (wg_id + 1u * num_gx) * 8u + sg_id;                                             \
  const uint nb2 = (wg_id + 2u * num_gx) * 8u + sg_id;                                             \
  const uint nb3 = (wg_id + 3u * num_gx) * 8u + sg_id;                                             \
  const uint kb32 = H_pad >> 5;                                                                    \
  const uint ntile = H_pad >> 7;                                                                   \
  const uint ngrp4 = H_pad >> 2;                                                                   \
                                                                                                   \
  __local uint s_xq_tile[(BM) * 32];                                                               \
  __local int s_lut0_tile[(BM) * 32];                                                              \
  __local float s_out_lut[(BM) * 128];                                                             \
  __local float s_xs[(BM)];                                                                        \
  __local float s_red[64];                                                                         \
                                                                                                   \
  if (lid < (BM)) {                                                                                \
    const uint mr = (lid < M) ? lid : 0u;                                                          \
    s_xs[lid] = LOAD_F32(x_s + mr);                                                                \
  }                                                                                                \
  for (uint idx = lid; idx < (BM) * 128u; idx += 64u) {                                            \
    const uint m = idx >> 7;                                                                       \
    const uint off = idx & 127u;                                                                   \
    const uint mr = (m < M) ? m : 0u;                                                              \
    s_out_lut[idx] = LOAD_F32(out_lut + (ulong)mr * 128ul + off);                                  \
  }                                                                                                \
  barrier(CLK_LOCAL_MEM_FENCE);                                                                    \
                                                                                                   \
  int dt0[(BM)];                                                                                   \
  int dt1[(BM)];                                                                                   \
  int dt2[(BM)];                                                                                   \
  int dt3[(BM)];                                                                                   \
  __attribute__((opencl_unroll_hint(BM)))                                                          \
  for (uint m = 0u; m < (BM); ++m) {                                                               \
    dt0[m] = 0;                                                                                    \
    dt1[m] = 0;                                                                                    \
    dt2[m] = 0;                                                                                    \
    dt3[m] = 0;                                                                                    \
  }                                                                                                \
                                                                                                   \
  for (uint tile = 0u; tile < ntile; ++tile) {                                                     \
    const uint g_base = tile << 5;                                                                 \
    for (uint idx = lid; idx < (BM) * 32u; idx += 64u) {                                           \
      const uint m = idx >> 5;                                                                     \
      const uint qu = idx & 31u;                                                                   \
      const uint mr = (m < M) ? m : 0u;                                                            \
      __global const short* lut_mr = lut_i16 + (ulong)mr * (ulong)ngrp4 * 16ul;                    \
      s_lut0_tile[idx] = (int)lut_mr[(ulong)(g_base + qu) * 16ul + 0ul];                           \
      const uint kb_g = g_base + ((qu >> 3) << 3);                                                 \
      const uint u = qu & 7u;                                                                      \
      const uint g_hi = u >> 2;                                                                    \
      const uint bit_mask = 1u << (u & 3u);                                                        \
      __global const short* lg0 = lut_mr + (ulong)(kb_g + 0u + g_hi) * 16ul;                       \
      __global const short* lg1 = lut_mr + (ulong)(kb_g + 2u + g_hi) * 16ul;                       \
      __global const short* lg2 = lut_mr + (ulong)(kb_g + 4u + g_hi) * 16ul;                       \
      __global const short* lg3 = lut_mr + (ulong)(kb_g + 6u + g_hi) * 16ul;                       \
      const int a0 = ((int)lg0[bit_mask] - (int)lg0[0]) / 2;                                       \
      const int a1 = ((int)lg1[bit_mask] - (int)lg1[0]) / 2;                                       \
      const int a2 = ((int)lg2[bit_mask] - (int)lg2[0]) / 2;                                       \
      const int a3 = ((int)lg3[bit_mask] - (int)lg3[0]) / 2;                                       \
      s_xq_tile[idx] = two_lvl_pack4_s8(a0, a1, a2, a3);                                           \
    }                                                                                              \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                  \
                                                                                                   \
    uint4 w0;                                                                                      \
    w0.s0 = 0u; w0.s1 = 0u; w0.s2 = 0u; w0.s3 = 0u;                                                \
    uint4 w1;                                                                                      \
    w1.s0 = 0u; w1.s1 = 0u; w1.s2 = 0u; w1.s3 = 0u;                                                \
    uint4 w2;                                                                                      \
    w2.s0 = 0u; w2.s1 = 0u; w2.s2 = 0u; w2.s3 = 0u;                                                \
    uint4 w3;                                                                                      \
    w3.s0 = 0u; w3.s1 = 0u; w3.s2 = 0u; w3.s3 = 0u;                                                \
    if (nb0 < nb_cnt) {                                                                            \
      w0 = intel_sub_group_block_read4(                                                            \
          h1_gpu_bits + ((ulong)nb0 * (ulong)kb32 + (ulong)(tile << 2)) * 8ul);                    \
    }                                                                                              \
    if (nb1 < nb_cnt) {                                                                            \
      w1 = intel_sub_group_block_read4(                                                            \
          h1_gpu_bits + ((ulong)nb1 * (ulong)kb32 + (ulong)(tile << 2)) * 8ul);                    \
    }                                                                                              \
    if (nb2 < nb_cnt) {                                                                            \
      w2 = intel_sub_group_block_read4(                                                            \
          h1_gpu_bits + ((ulong)nb2 * (ulong)kb32 + (ulong)(tile << 2)) * 8ul);                    \
    }                                                                                              \
    if (nb3 < nb_cnt) {                                                                            \
      w3 = intel_sub_group_block_read4(                                                            \
          h1_gpu_bits + ((ulong)nb3 * (ulong)kb32 + (ulong)(tile << 2)) * 8ul);                    \
    }                                                                                              \
                                                                                                   \
    __attribute__((opencl_unroll_hint(BM)))                                                        \
    for (uint m = 0u; m < (BM); ++m) {                                                             \
      const uint tbase = m * 32u + lane;                                                           \
      const int lut0_part = s_lut0_tile[tbase + 0u] + s_lut0_tile[tbase + 8u] +                    \
                            s_lut0_tile[tbase + 16u] + s_lut0_tile[tbase + 24u];                   \
      const int tile_lut0_sum = sub_group_reduce_add(lut0_part);                                   \
      const uint xp0 = s_xq_tile[tbase + 0u];                                                      \
      const uint xp1 = s_xq_tile[tbase + 8u];                                                      \
      const uint xp2 = s_xq_tile[tbase + 16u];                                                     \
      const uint xp3 = s_xq_tile[tbase + 24u];                                                     \
      int pos0 = 0;                                                                                \
      int pos1 = 0;                                                                                \
      int pos2 = 0;                                                                                \
      int pos3 = 0;                                                                                \
      TWO_LVL_STAGE1_ACCUM_WORD(0u, xp0, w0.s0, w1.s0, w2.s0, w3.s0);                              \
      TWO_LVL_STAGE1_ACCUM_WORD(1u, xp0, w0.s0, w1.s0, w2.s0, w3.s0);                              \
      TWO_LVL_STAGE1_ACCUM_WORD(2u, xp0, w0.s0, w1.s0, w2.s0, w3.s0);                              \
      TWO_LVL_STAGE1_ACCUM_WORD(3u, xp0, w0.s0, w1.s0, w2.s0, w3.s0);                              \
      TWO_LVL_STAGE1_ACCUM_WORD(4u, xp0, w0.s0, w1.s0, w2.s0, w3.s0);                              \
      TWO_LVL_STAGE1_ACCUM_WORD(5u, xp0, w0.s0, w1.s0, w2.s0, w3.s0);                              \
      TWO_LVL_STAGE1_ACCUM_WORD(6u, xp0, w0.s0, w1.s0, w2.s0, w3.s0);                              \
      TWO_LVL_STAGE1_ACCUM_WORD(7u, xp0, w0.s0, w1.s0, w2.s0, w3.s0);                              \
      TWO_LVL_STAGE1_ACCUM_WORD(0u, xp1, w0.s1, w1.s1, w2.s1, w3.s1);                              \
      TWO_LVL_STAGE1_ACCUM_WORD(1u, xp1, w0.s1, w1.s1, w2.s1, w3.s1);                              \
      TWO_LVL_STAGE1_ACCUM_WORD(2u, xp1, w0.s1, w1.s1, w2.s1, w3.s1);                              \
      TWO_LVL_STAGE1_ACCUM_WORD(3u, xp1, w0.s1, w1.s1, w2.s1, w3.s1);                              \
      TWO_LVL_STAGE1_ACCUM_WORD(4u, xp1, w0.s1, w1.s1, w2.s1, w3.s1);                              \
      TWO_LVL_STAGE1_ACCUM_WORD(5u, xp1, w0.s1, w1.s1, w2.s1, w3.s1);                              \
      TWO_LVL_STAGE1_ACCUM_WORD(6u, xp1, w0.s1, w1.s1, w2.s1, w3.s1);                              \
      TWO_LVL_STAGE1_ACCUM_WORD(7u, xp1, w0.s1, w1.s1, w2.s1, w3.s1);                              \
      TWO_LVL_STAGE1_ACCUM_WORD(0u, xp2, w0.s2, w1.s2, w2.s2, w3.s2);                              \
      TWO_LVL_STAGE1_ACCUM_WORD(1u, xp2, w0.s2, w1.s2, w2.s2, w3.s2);                              \
      TWO_LVL_STAGE1_ACCUM_WORD(2u, xp2, w0.s2, w1.s2, w2.s2, w3.s2);                              \
      TWO_LVL_STAGE1_ACCUM_WORD(3u, xp2, w0.s2, w1.s2, w2.s2, w3.s2);                              \
      TWO_LVL_STAGE1_ACCUM_WORD(4u, xp2, w0.s2, w1.s2, w2.s2, w3.s2);                              \
      TWO_LVL_STAGE1_ACCUM_WORD(5u, xp2, w0.s2, w1.s2, w2.s2, w3.s2);                              \
      TWO_LVL_STAGE1_ACCUM_WORD(6u, xp2, w0.s2, w1.s2, w2.s2, w3.s2);                              \
      TWO_LVL_STAGE1_ACCUM_WORD(7u, xp2, w0.s2, w1.s2, w2.s2, w3.s2);                              \
      TWO_LVL_STAGE1_ACCUM_WORD(0u, xp3, w0.s3, w1.s3, w2.s3, w3.s3);                              \
      TWO_LVL_STAGE1_ACCUM_WORD(1u, xp3, w0.s3, w1.s3, w2.s3, w3.s3);                              \
      TWO_LVL_STAGE1_ACCUM_WORD(2u, xp3, w0.s3, w1.s3, w2.s3, w3.s3);                              \
      TWO_LVL_STAGE1_ACCUM_WORD(3u, xp3, w0.s3, w1.s3, w2.s3, w3.s3);                              \
      TWO_LVL_STAGE1_ACCUM_WORD(4u, xp3, w0.s3, w1.s3, w2.s3, w3.s3);                              \
      TWO_LVL_STAGE1_ACCUM_WORD(5u, xp3, w0.s3, w1.s3, w2.s3, w3.s3);                              \
      TWO_LVL_STAGE1_ACCUM_WORD(6u, xp3, w0.s3, w1.s3, w2.s3, w3.s3);                              \
      TWO_LVL_STAGE1_ACCUM_WORD(7u, xp3, w0.s3, w1.s3, w2.s3, w3.s3);                              \
      if (nb0 < nb_cnt) dt0[m] += (pos0 << 1) + tile_lut0_sum;                                     \
      if (nb1 < nb_cnt) dt1[m] += (pos1 << 1) + tile_lut0_sum;                                     \
      if (nb2 < nb_cnt) dt2[m] += (pos2 << 1) + tile_lut0_sum;                                     \
      if (nb3 < nb_cnt) dt3[m] += (pos3 << 1) + tile_lut0_sum;                                     \
    }                                                                                              \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                  \
  }                                                                                                \
                                                                                                   \
  TWO_LVL_STAGE1_WRITE_STRIPE(BM, 0u, dt0);                                                        \
  TWO_LVL_STAGE1_WRITE_STRIPE(BM, 1u, dt1);                                                        \
  TWO_LVL_STAGE1_WRITE_STRIPE(BM, 2u, dt2);                                                        \
  TWO_LVL_STAGE1_WRITE_STRIPE(BM, 3u, dt3);                                                        \
}

DEFINE_TWO_LVL_STAGE1_BM(1)

#undef TWO_LVL_STAGE1_WRITE_STRIPE
#undef TWO_LVL_STAGE1_ACCUM_WORD

// BM = 2..8 zero-spill Stage-1 kernels:
//   - Explicit scalar accumulators `p{0..3}_{0..7}` (ZERO private C arrays `int acc[BM]`).
//   - Bounded loop unrolling (`opencl_unroll_hint(1)`) on `tile`, `q`, `u`, and epilogue `s`
//     with bit-plane extraction `(wq >> u) & 0x01010101u` outside token dimension `m`,
//     preventing 128-register GVN CSE across tokens (`<= ~68` live GRFs at `BM = 8` on `arl-h`).
//   - Uniform SLM broadcast `s_xq_tile[m * 32u + qu]` (`6.31 KiB` outermost SLM -> 8 WGs/Xe-core).
#define TWO_LVL_S1_DECL_TOK(M_IDX) \
  int p0_##M_IDX = 0;              \
  int p1_##M_IDX = 0;              \
  int p2_##M_IDX = 0;              \
  int p3_##M_IDX = 0

#define TWO_LVL_S1_DECL_BM2 TWO_LVL_S1_DECL_TOK(0); TWO_LVL_S1_DECL_TOK(1)
#define TWO_LVL_S1_DECL_BM3 TWO_LVL_S1_DECL_BM2; TWO_LVL_S1_DECL_TOK(2)
#define TWO_LVL_S1_DECL_BM4 TWO_LVL_S1_DECL_BM3; TWO_LVL_S1_DECL_TOK(3)
#define TWO_LVL_S1_DECL_BM5 TWO_LVL_S1_DECL_BM4; TWO_LVL_S1_DECL_TOK(4)
#define TWO_LVL_S1_DECL_BM6 TWO_LVL_S1_DECL_BM5; TWO_LVL_S1_DECL_TOK(5)
#define TWO_LVL_S1_DECL_BM7 TWO_LVL_S1_DECL_BM6; TWO_LVL_S1_DECL_TOK(6)
#define TWO_LVL_S1_DECL_BM8 TWO_LVL_S1_DECL_BM7; TWO_LVL_S1_DECL_TOK(7)

#define TWO_LVL_S1_DP4A_TOK(M_IDX, QU_VAR, B0, B1, B2, B3)               \
  do {                                                                   \
    const uint _xu = s_xq_tile[(uint)(M_IDX) * 32u + (QU_VAR)];          \
    p0_##M_IDX = two_lvl_dp4a_u8s8((B0), _xu, p0_##M_IDX);               \
    p1_##M_IDX = two_lvl_dp4a_u8s8((B1), _xu, p1_##M_IDX);               \
    p2_##M_IDX = two_lvl_dp4a_u8s8((B2), _xu, p2_##M_IDX);               \
    p3_##M_IDX = two_lvl_dp4a_u8s8((B3), _xu, p3_##M_IDX);               \
  } while (0)

#define TWO_LVL_S1_DP4A_BM2(QU, B0, B1, B2, B3) \
  TWO_LVL_S1_DP4A_TOK(0, QU, B0, B1, B2, B3);   \
  TWO_LVL_S1_DP4A_TOK(1, QU, B0, B1, B2, B3)
#define TWO_LVL_S1_DP4A_BM3(QU, B0, B1, B2, B3) \
  TWO_LVL_S1_DP4A_BM2(QU, B0, B1, B2, B3);      \
  TWO_LVL_S1_DP4A_TOK(2, QU, B0, B1, B2, B3)
#define TWO_LVL_S1_DP4A_BM4(QU, B0, B1, B2, B3) \
  TWO_LVL_S1_DP4A_BM3(QU, B0, B1, B2, B3);      \
  TWO_LVL_S1_DP4A_TOK(3, QU, B0, B1, B2, B3)
#define TWO_LVL_S1_DP4A_BM5(QU, B0, B1, B2, B3) \
  TWO_LVL_S1_DP4A_BM4(QU, B0, B1, B2, B3);      \
  TWO_LVL_S1_DP4A_TOK(4, QU, B0, B1, B2, B3)
#define TWO_LVL_S1_DP4A_BM6(QU, B0, B1, B2, B3) \
  TWO_LVL_S1_DP4A_BM5(QU, B0, B1, B2, B3);      \
  TWO_LVL_S1_DP4A_TOK(5, QU, B0, B1, B2, B3)
#define TWO_LVL_S1_DP4A_BM7(QU, B0, B1, B2, B3) \
  TWO_LVL_S1_DP4A_BM6(QU, B0, B1, B2, B3);      \
  TWO_LVL_S1_DP4A_TOK(6, QU, B0, B1, B2, B3)
#define TWO_LVL_S1_DP4A_BM8(QU, B0, B1, B2, B3) \
  TWO_LVL_S1_DP4A_BM7(QU, B0, B1, B2, B3);      \
  TWO_LVL_S1_DP4A_TOK(7, QU, B0, B1, B2, B3)

#define TWO_LVL_S1_WRITE_TOK(M_IDX, S_VAR, V_S, OB_S, ALPHA_S)                                     \
  do {                                                                                             \
    float my_mn = INFINITY;                                                                        \
    float my_mx = -INFINITY;                                                                       \
    const uint _m = (uint)(M_IDX);                                                                 \
    if (_m < M && (V_S) < V) {                                                                     \
      const int _ps =                                                                              \
          ((S_VAR) == 0u)                                                                          \
              ? p0_##M_IDX                                                                         \
              : (((S_VAR) == 1u) ? p1_##M_IDX : (((S_VAR) == 2u) ? p2_##M_IDX : p3_##M_IDX));      \
      const int _dt = (_ps << 1) + s_lut0_acc[_m];                                                 \
      const uint _obase = _m * 128u;                                                               \
      const float _od =                                                                            \
          ((s_out_lut[_obase + 0u + ((OB_S) & 15u)] +                                              \
            s_out_lut[_obase + 16u + (((OB_S) >> 4) & 15u)]) +                                     \
           (s_out_lut[_obase + 32u + (((OB_S) >> 8) & 15u)] +                                      \
            s_out_lut[_obase + 48u + (((OB_S) >> 12) & 15u)])) +                                   \
          ((s_out_lut[_obase + 64u + (((OB_S) >> 16) & 15u)] +                                     \
            s_out_lut[_obase + 80u + (((OB_S) >> 20) & 15u)]) +                                    \
           (s_out_lut[_obase + 96u + (((OB_S) >> 24) & 15u)] +                                     \
            s_out_lut[_obase + 112u + (((OB_S) >> 28) & 15u)]));                                   \
      const float _sc = fma((float)_dt, s_xs[_m], _od) * (ALPHA_S);                                \
      s1_scores[(ulong)_m * (ulong)V + (ulong)(V_S)] = _sc;                                        \
      if (isfinite(_sc)) {                                                                         \
        my_mn = _sc;                                                                               \
        my_mx = _sc;                                                                               \
      }                                                                                            \
    }                                                                                              \
    const float wg_mn = two_lvl_slm_reduce_min_64(s_red, lid, my_mn);                              \
    const float wg_mx = two_lvl_slm_reduce_max_64(s_red, lid, my_mx);                              \
    if (_m < M && lid == 0u && isfinite(wg_mn) && isfinite(wg_mx)) {                               \
      atomic_min(s1_minmax + _m * 2u + 0u, two_lvl_float_to_ordered_uint(wg_mn));                  \
      atomic_max(s1_minmax + _m * 2u + 1u, two_lvl_float_to_ordered_uint(wg_mx));                  \
    }                                                                                              \
  } while (0)

#define TWO_LVL_S1_WRITE_BM2(S, V_S, OB_S, ALPHA_S) \
  TWO_LVL_S1_WRITE_TOK(0, S, V_S, OB_S, ALPHA_S);   \
  TWO_LVL_S1_WRITE_TOK(1, S, V_S, OB_S, ALPHA_S)
#define TWO_LVL_S1_WRITE_BM3(S, V_S, OB_S, ALPHA_S) \
  TWO_LVL_S1_WRITE_BM2(S, V_S, OB_S, ALPHA_S);      \
  TWO_LVL_S1_WRITE_TOK(2, S, V_S, OB_S, ALPHA_S)
#define TWO_LVL_S1_WRITE_BM4(S, V_S, OB_S, ALPHA_S) \
  TWO_LVL_S1_WRITE_BM3(S, V_S, OB_S, ALPHA_S);      \
  TWO_LVL_S1_WRITE_TOK(3, S, V_S, OB_S, ALPHA_S)
#define TWO_LVL_S1_WRITE_BM5(S, V_S, OB_S, ALPHA_S) \
  TWO_LVL_S1_WRITE_BM4(S, V_S, OB_S, ALPHA_S);      \
  TWO_LVL_S1_WRITE_TOK(4, S, V_S, OB_S, ALPHA_S)
#define TWO_LVL_S1_WRITE_BM6(S, V_S, OB_S, ALPHA_S) \
  TWO_LVL_S1_WRITE_BM5(S, V_S, OB_S, ALPHA_S);      \
  TWO_LVL_S1_WRITE_TOK(5, S, V_S, OB_S, ALPHA_S)
#define TWO_LVL_S1_WRITE_BM7(S, V_S, OB_S, ALPHA_S) \
  TWO_LVL_S1_WRITE_BM6(S, V_S, OB_S, ALPHA_S);      \
  TWO_LVL_S1_WRITE_TOK(6, S, V_S, OB_S, ALPHA_S)
#define TWO_LVL_S1_WRITE_BM8(S, V_S, OB_S, ALPHA_S) \
  TWO_LVL_S1_WRITE_BM7(S, V_S, OB_S, ALPHA_S);      \
  TWO_LVL_S1_WRITE_TOK(7, S, V_S, OB_S, ALPHA_S)

#define DEFINE_TWO_LVL_STAGE1_SCALAR_BM(BM)                                                        \
__attribute__((intel_reqd_sub_group_size(8)))                                                      \
__kernel void lm_head_2lvl_stage1_bm##BM##_kernel(__global const uint* __restrict__ h1_gpu_bits,   \
                                                  __global const uint* __restrict__ h1_out_masks,  \
                                                  __global const float* __restrict__ h1_alpha,     \
                                                  __global const short* __restrict__ lut_i16,      \
                                                  __global const float* __restrict__ out_lut,      \
                                                  __global const float* __restrict__ x_s,          \
                                                  __global float* __restrict__ s1_scores,          \
                                                  __global uint* __restrict__ s1_minmax,           \
                                                  uint M,                                          \
                                                  uint V,                                          \
                                                  uint H_pad) {                                    \
  const uint lid = get_local_id(0);                                                                \
  const uint wg_id = get_group_id(0);                                                              \
  const uint num_gx = get_num_groups(0);                                                           \
  const uint sg_id = get_sub_group_id();                                                           \
  const uint lane = get_sub_group_local_id();                                                      \
  const uint nb_cnt = (V + 7u) >> 3;                                                               \
  const uint total_wg64 = (nb_cnt + 7u) >> 3;                                                      \
  const uint nb0 = (wg_id + 0u * num_gx) * 8u + sg_id;                                             \
  const uint nb1 = (wg_id + 1u * num_gx) * 8u + sg_id;                                             \
  const uint nb2 = (wg_id + 2u * num_gx) * 8u + sg_id;                                             \
  const uint nb3 = (wg_id + 3u * num_gx) * 8u + sg_id;                                             \
  const uint kb32 = H_pad >> 5;                                                                    \
  const uint ntile = H_pad >> 7;                                                                   \
  const uint ngrp4 = H_pad >> 2;                                                                   \
                                                                                                   \
  __local uint s_xq_tile[(BM) * 32];                                                               \
  __local int s_lut0_tile[(BM) * 32];                                                              \
  __local int s_lut0_acc[(BM)];                                                                    \
  __local float s_out_lut[(BM) * 128];                                                             \
  __local float s_xs[(BM)];                                                                        \
  __local float s_red[64];                                                                         \
                                                                                                   \
  if (lid < (BM)) {                                                                                \
    const uint mr = (lid < M) ? lid : 0u;                                                          \
    s_xs[lid] = LOAD_F32(x_s + mr);                                                                \
    s_lut0_acc[lid] = 0;                                                                           \
  }                                                                                                \
  __attribute__((opencl_unroll_hint(1)))                                                           \
  for (uint idx = lid; idx < (BM) * 128u; idx += 64u) {                                            \
    const uint m = idx >> 7;                                                                       \
    const uint off = idx & 127u;                                                                   \
    const uint mr = (m < M) ? m : 0u;                                                              \
    s_out_lut[idx] = LOAD_F32(out_lut + (ulong)mr * 128ul + off);                                  \
  }                                                                                                \
  barrier(CLK_LOCAL_MEM_FENCE);                                                                    \
                                                                                                   \
  TWO_LVL_S1_DECL_BM##BM;                                                                          \
                                                                                                   \
  __attribute__((opencl_unroll_hint(1)))                                                           \
  for (uint tile = 0u; tile < ntile; ++tile) {                                                     \
    const uint g_base = tile << 5;                                                                 \
    __attribute__((opencl_unroll_hint(1)))                                                         \
    for (uint idx = lid; idx < (BM) * 32u; idx += 64u) {                                           \
      const uint m = idx >> 5;                                                                     \
      const uint qu = idx & 31u;                                                                   \
      const uint mr = (m < M) ? m : 0u;                                                            \
      __global const short* lut_mr = lut_i16 + (ulong)mr * (ulong)ngrp4 * 16ul;                    \
      s_lut0_tile[idx] = (int)lut_mr[(ulong)(g_base + qu) * 16ul + 0ul];                           \
      const uint kb_g = g_base + ((qu >> 3) << 3);                                                 \
      const uint u = qu & 7u;                                                                      \
      const uint g_hi = u >> 2;                                                                    \
      const uint bit_mask = 1u << (u & 3u);                                                        \
      __global const short* lg0 = lut_mr + (ulong)(kb_g + 0u + g_hi) * 16ul;                       \
      __global const short* lg1 = lut_mr + (ulong)(kb_g + 2u + g_hi) * 16ul;                       \
      __global const short* lg2 = lut_mr + (ulong)(kb_g + 4u + g_hi) * 16ul;                       \
      __global const short* lg3 = lut_mr + (ulong)(kb_g + 6u + g_hi) * 16ul;                       \
      const int a0 = ((int)lg0[bit_mask] - (int)lg0[0]) / 2;                                       \
      const int a1 = ((int)lg1[bit_mask] - (int)lg1[0]) / 2;                                       \
      const int a2 = ((int)lg2[bit_mask] - (int)lg2[0]) / 2;                                       \
      const int a3 = ((int)lg3[bit_mask] - (int)lg3[0]) / 2;                                       \
      s_xq_tile[idx] = two_lvl_pack4_s8(a0, a1, a2, a3);                                           \
    }                                                                                              \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                  \
                                                                                                   \
    if (sg_id < (BM)) {                                                                            \
      const uint lbase = sg_id * 32u + lane;                                                       \
      const int lpart = (s_lut0_tile[lbase + 0u] + s_lut0_tile[lbase + 8u]) +                      \
                        (s_lut0_tile[lbase + 16u] + s_lut0_tile[lbase + 24u]);                     \
      const int lsum = sub_group_reduce_add(lpart);                                                \
      if (lane == 0u) {                                                                            \
        s_lut0_acc[sg_id] += lsum;                                                                 \
      }                                                                                            \
    }                                                                                              \
                                                                                                   \
    uint4 w0;                                                                                      \
    w0.s0 = 0u; w0.s1 = 0u; w0.s2 = 0u; w0.s3 = 0u;                                                \
    uint4 w1;                                                                                      \
    w1.s0 = 0u; w1.s1 = 0u; w1.s2 = 0u; w1.s3 = 0u;                                                \
    uint4 w2;                                                                                      \
    w2.s0 = 0u; w2.s1 = 0u; w2.s2 = 0u; w2.s3 = 0u;                                                \
    uint4 w3;                                                                                      \
    w3.s0 = 0u; w3.s1 = 0u; w3.s2 = 0u; w3.s3 = 0u;                                                \
    if (nb0 < nb_cnt) {                                                                            \
      w0 = intel_sub_group_block_read4(                                                            \
          h1_gpu_bits + ((ulong)nb0 * (ulong)kb32 + (ulong)(tile << 2)) * 8ul);                    \
    }                                                                                              \
    if (nb1 < nb_cnt) {                                                                            \
      w1 = intel_sub_group_block_read4(                                                            \
          h1_gpu_bits + ((ulong)nb1 * (ulong)kb32 + (ulong)(tile << 2)) * 8ul);                    \
    }                                                                                              \
    if (nb2 < nb_cnt) {                                                                            \
      w2 = intel_sub_group_block_read4(                                                            \
          h1_gpu_bits + ((ulong)nb2 * (ulong)kb32 + (ulong)(tile << 2)) * 8ul);                    \
    }                                                                                              \
    if (nb3 < nb_cnt) {                                                                            \
      w3 = intel_sub_group_block_read4(                                                            \
          h1_gpu_bits + ((ulong)nb3 * (ulong)kb32 + (ulong)(tile << 2)) * 8ul);                    \
    }                                                                                              \
                                                                                                   \
    __attribute__((opencl_unroll_hint(1)))                                                         \
    for (uint q = 0u; q < 4u; ++q) {                                                               \
      const uint wq0 = (q == 0u) ? w0.s0 : ((q == 1u) ? w0.s1 : ((q == 2u) ? w0.s2 : w0.s3));      \
      const uint wq1 = (q == 0u) ? w1.s0 : ((q == 1u) ? w1.s1 : ((q == 2u) ? w1.s2 : w1.s3));      \
      const uint wq2 = (q == 0u) ? w2.s0 : ((q == 1u) ? w2.s1 : ((q == 2u) ? w2.s2 : w2.s3));      \
      const uint wq3 = (q == 0u) ? w3.s0 : ((q == 1u) ? w3.s1 : ((q == 2u) ? w3.s2 : w3.s3));      \
      const uint q_off = q << 3;                                                                   \
      __attribute__((opencl_unroll_hint(1)))                                                       \
      for (uint u = 0u; u < 8u; ++u) {                                                             \
        const uint b0 = (wq0 >> u) & 0x01010101u;                                                  \
        const uint b1 = (wq1 >> u) & 0x01010101u;                                                  \
        const uint b2 = (wq2 >> u) & 0x01010101u;                                                  \
        const uint b3 = (wq3 >> u) & 0x01010101u;                                                  \
        const uint qu = q_off + u;                                                                 \
        TWO_LVL_S1_DP4A_BM##BM(qu, b0, b1, b2, b3);                                                \
      }                                                                                            \
    }                                                                                              \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                  \
  }                                                                                                \
                                                                                                   \
  __attribute__((opencl_unroll_hint(1)))                                                           \
  for (uint s = 0u; s < 4u; ++s) {                                                                 \
    const uint wg_blk_s = wg_id + s * num_gx;                                                      \
    if (wg_blk_s < total_wg64) {                                                                   \
      const uint v_s = (wg_blk_s * 8u + sg_id) * 8u + lane;                                        \
      const uint ob_s = (v_s < V) ? h1_out_masks[v_s] : 0u;                                        \
      const float alpha_s = (v_s < V) ? h1_alpha[v_s] : 0.0f;                                      \
      TWO_LVL_S1_WRITE_BM##BM(s, v_s, ob_s, alpha_s);                                              \
    }                                                                                              \
  }                                                                                                \
}

DEFINE_TWO_LVL_STAGE1_SCALAR_BM(2)
DEFINE_TWO_LVL_STAGE1_SCALAR_BM(3)
DEFINE_TWO_LVL_STAGE1_SCALAR_BM(4)
DEFINE_TWO_LVL_STAGE1_SCALAR_BM(5)
DEFINE_TWO_LVL_STAGE1_SCALAR_BM(6)
DEFINE_TWO_LVL_STAGE1_SCALAR_BM(7)
DEFINE_TWO_LVL_STAGE1_SCALAR_BM(8)

#undef DEFINE_TWO_LVL_STAGE1_SCALAR_BM
#undef TWO_LVL_S1_WRITE_BM8
#undef TWO_LVL_S1_WRITE_BM7
#undef TWO_LVL_S1_WRITE_BM6
#undef TWO_LVL_S1_WRITE_BM5
#undef TWO_LVL_S1_WRITE_BM4
#undef TWO_LVL_S1_WRITE_BM3
#undef TWO_LVL_S1_WRITE_BM2
#undef TWO_LVL_S1_WRITE_TOK
#undef TWO_LVL_S1_DP4A_BM8
#undef TWO_LVL_S1_DP4A_BM7
#undef TWO_LVL_S1_DP4A_BM6
#undef TWO_LVL_S1_DP4A_BM5
#undef TWO_LVL_S1_DP4A_BM4
#undef TWO_LVL_S1_DP4A_BM3
#undef TWO_LVL_S1_DP4A_BM2
#undef TWO_LVL_S1_DP4A_TOK
#undef TWO_LVL_S1_DECL_BM8
#undef TWO_LVL_S1_DECL_BM7
#undef TWO_LVL_S1_DECL_BM6
#undef TWO_LVL_S1_DECL_BM5
#undef TWO_LVL_S1_DECL_BM4
#undef TWO_LVL_S1_DECL_BM3
#undef TWO_LVL_S1_DECL_BM2
#undef TWO_LVL_S1_DECL_TOK

// ----------------------------------------------------------------------------
// Stage 1b: Exact-range 2,048-bin SLM histogram over `s1_scores[m, 0..V-1]`.
// ----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void lm_head_2lvl_hist_kernel(__global const float* __restrict__ s1_scores,
                                       __global const uint* __restrict__ s1_minmax,
                                       __global uint* __restrict__ s1_hist,
                                       uint V) {
  const uint m = get_group_id(1);
  const uint wg = get_group_id(0);
  const uint ng = get_num_groups(0);
  const uint lid = get_local_id(0);
  const uint lsize = get_local_size(0);

  __local uint s_hist[2048];
  for (uint b = lid; b < 2048u; b += lsize) {
    s_hist[b] = 0u;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  const uint u_mn = LOAD_U32(s1_minmax + m * 2u + 0u);
  const uint u_mx = LOAD_U32(s1_minmax + m * 2u + 1u);
  const float mn = (u_mn <= u_mx) ? two_lvl_ordered_uint_to_float(u_mn) : 0.0f;
  const float mx = (u_mn <= u_mx) ? two_lvl_ordered_uint_to_float(u_mx) : 0.0f;
  const float inv = (mx > mn) ? (2047.0f / (mx - mn)) : 0.0f;

  __global const float* sc_m = s1_scores + (ulong)m * (ulong)V;
  const uint stride = ng * lsize;
  for (uint v = wg * lsize + lid; v < V; v += stride) {
    const float sc = sc_m[v];
    int b = isnan(sc) ? 2047 : (int)((mx - sc) * inv);
    b = clamp(b, 0, 2047);
    atomic_inc(s_hist + (uint)b);
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  __global uint* g_hist = s1_hist + (ulong)m * 2048ul;
  for (uint b = lid; b < 2048u; b += lsize) {
    const uint c = s_hist[b];
    if (c != 0u) {
      atomic_add(g_hist + b, c);
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}

// ----------------------------------------------------------------------------
// Stage 1c: Scan 2,048 histogram bins to select boundary bin `cut_bin` and
// exact tie-safe budget `eq_budget` (guaranteeing <= max_k1_cap candidates).
// Also pre-seeds `s1_cand_ids[m, 0] = forced_row_ids[m]` (when valid) with
// `s1_count[m] = 1` so `forced_id` is NEVER dropped even when Stage-1 hits cap!
// ----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void lm_head_2lvl_hist_cutoff_kernel(__global const uint* __restrict__ s1_hist,
                                              __global uint* __restrict__ s1_cut_bin,
                                              __global uint* __restrict__ s1_eq_budget,
                                              __global const uint* __restrict__ forced_row_ids,
                                              __global uint* __restrict__ s1_cand_ids,
                                              __global uint* __restrict__ s1_count,
                                              uint V,
                                              uint K1,
                                              uint max_k1_cap) {
  const uint m = get_group_id(1);
  const uint lid = get_local_id(0);
  const uint lsize = get_local_size(0);

  __local uint s_chunk_sum[64];

  __global const uint* h = s1_hist + (ulong)m * 2048ul;
  for (uint c = lid; c < 64u; c += lsize) {
    uint s = 0u;
    const uint base = c << 5;
    __attribute__((opencl_unroll_hint(8)))
    for (uint i = 0u; i < 32u; ++i) {
      s += h[base + i];
    }
    s_chunk_sum[c] = s;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  if (lid == 0u) {
    uint init_cnt = 0u;
    if (forced_row_ids != 0 && max_k1_cap > 0u) {
      const uint fid = LOAD_U32(forced_row_ids + m);
      if (fid < V) {
        s1_cand_ids[(ulong)m * (ulong)max_k1_cap + 0ul] = fid;
        init_cnt = 1u;
      }
    }
    s1_count[m] = init_cnt;

    const uint k_target = min(K1, max_k1_cap);
    uint tot_before = 0u;
    uint cut_bin = 2047u;
    uint eq_budget = 0u;
    for (uint c = 0u; c < 64u; ++c) {
      const uint cs = s_chunk_sum[c];
      if (tot_before + cs >= k_target) {
        const uint base = c << 5;
        for (uint i = 0u; i < 32u; ++i) {
          const uint cnt = h[base + i];
          if (tot_before + cnt >= k_target) {
            cut_bin = base + i;
            if (tot_before + cnt <= max_k1_cap) {
              eq_budget = cnt;
            } else {
              eq_budget = (k_target > tot_before) ? (k_target - tot_before) : 0u;
            }
            break;
          }
          tot_before += cnt;
        }
        break;
      }
      tot_before += cs;
    }
    s1_cut_bin[m] = cut_bin;
    s1_eq_budget[m] = eq_budget;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}

// ----------------------------------------------------------------------------
// Stage 1d: Compact surviving Stage-1 row IDs (forced_row_ids[m] is already
// pre-seeded at slot 0 by Stage 1c, so skip it here for zero duplicates/races).
// ----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void lm_head_2lvl_collect_s1_kernel(__global const float* __restrict__ s1_scores,
                                             __global const uint* __restrict__ s1_minmax,
                                             __global const uint* __restrict__ s1_cut_bin,
                                             __global const uint* __restrict__ s1_eq_budget,
                                             __global uint* __restrict__ s1_eq_used,
                                             __global const uint* __restrict__ forced_row_ids,
                                             __global uint* __restrict__ s1_cand_ids,
                                             __global uint* __restrict__ s1_count,
                                             uint V,
                                             uint max_k1_cap) {
  const uint m = get_group_id(1);
  const uint wg = get_group_id(0);
  const uint ng = get_num_groups(0);
  const uint lid = get_local_id(0);
  const uint lsize = get_local_size(0);

  const uint u_mn = LOAD_U32(s1_minmax + m * 2u + 0u);
  const uint u_mx = LOAD_U32(s1_minmax + m * 2u + 1u);
  const float mn = (u_mn <= u_mx) ? two_lvl_ordered_uint_to_float(u_mn) : 0.0f;
  const float mx = (u_mn <= u_mx) ? two_lvl_ordered_uint_to_float(u_mx) : 0.0f;
  const float inv = (mx > mn) ? (2047.0f / (mx - mn)) : 0.0f;
  const uint cut_bin = LOAD_U32(s1_cut_bin + m);
  const uint eq_budget = LOAD_U32(s1_eq_budget + m);
  const uint forced_id = (forced_row_ids != 0) ? LOAD_U32(forced_row_ids + m) : 0xFFFFFFFFu;

  __global const float* sc_m = s1_scores + (ulong)m * (ulong)V;
  __global uint* dst_ids = s1_cand_ids + (ulong)m * (ulong)max_k1_cap;
  const uint stride = ng * lsize;
  for (uint v = wg * lsize + lid; v < V; v += stride) {
    if (v == forced_id) continue;
    const float sc = sc_m[v];
    int b = isnan(sc) ? 2047 : (int)((mx - sc) * inv);
    b = clamp(b, 0, 2047);
    int take = 0;
    if ((uint)b < cut_bin) {
      take = 1;
    } else if ((uint)b == cut_bin) {
      const uint slot = atomic_inc(s1_eq_used + m);
      if (slot < eq_budget) take = 1;
    }
    if (take != 0) {
      const uint pos = atomic_inc(s1_count + m);
      if (pos < max_k1_cap) {
        dst_ids[pos] = v;
      }
    }
  }
}

// ----------------------------------------------------------------------------
// Stage 2: Sparse 2-bit asymmetric g128 + exact INT8 top-32 outlier rescore.
// One SG=8 cooperatively evaluates 1 Stage-1 candidate row with 100% coalesced
// 32-byte loads across lanes 0..7 (~18 GRFs -> 0 GRF spills design).
// ----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void lm_head_2lvl_stage2_kernel(__global const uint* __restrict__ h2_q_u32,
                                         __global const ushort* __restrict__ h2_sm,
                                         __global const char* __restrict__ h2_out_w,
                                         __global const float* __restrict__ h2_out_scale,
                                         __global const char* __restrict__ x_q,
                                         __global const float* __restrict__ x_g,
                                         __global const float* __restrict__ x_s,
                                         __global const short* __restrict__ x_o,
                                         __global const float* __restrict__ x_os,
                                         __global const uint* __restrict__ s1_cand_ids,
                                         __global const uint* __restrict__ s1_count,
                                         __global float* __restrict__ s2_scores,
                                         uint H_pad,
                                         uint num_groups_128,
                                         uint top_outl,
                                         uint max_k1_cap) {
  const uint m = get_group_id(1);
  const uint lane = get_sub_group_local_id();
  const uint sg_per_wg = get_local_size(0) >> 3;
  const uint sg_global = get_group_id(0) * sg_per_wg + get_sub_group_id();
  const uint total_sgs = get_num_groups(0) * sg_per_wg;

  const uint count_m = min(LOAD_U32(s1_count + m), max_k1_cap);
  if (sg_global >= count_m) return;

  __global const char* xq_m = x_q + (ulong)m * (ulong)H_pad;
  __global const float* xg_m = x_g + (ulong)m * (ulong)num_groups_128;
  __global const short* xo_m = x_o + (ulong)m * 32ul;
  const float xs_m = LOAD_F32(x_s + m);
  const float xos_m = LOAD_F32(x_os + m);
  __global const uint* ids_m = s1_cand_ids + (ulong)m * (ulong)max_k1_cap;
  __global float* out_m = s2_scores + (ulong)m * (ulong)max_k1_cap;

  for (uint idx = sg_global; idx < count_m; idx += total_sgs) {
    const uint v = LOAD_U32(ids_m + idx);
    __global const uint* row_q = h2_q_u32 + (ulong)v * (ulong)num_groups_128 * 8ul;
    __global const ushort* row_sm = h2_sm + (ulong)v * (ulong)num_groups_128 * 2ul;

    float acc = 0.0f;
    for (uint g = 0u; g < num_groups_128; ++g) {
      const uint w = row_q[(ulong)g * 8ul + (ulong)lane];
      __global const uint* xx_u32 =
          (__global const uint*)(xq_m + (ulong)g * 128ul + (ulong)lane * 4ul);
      int lane_dot = two_lvl_dp4a_u8s8(w & 0x03030303u, LOAD_U32(xx_u32 + 0), 0);
      lane_dot = two_lvl_dp4a_u8s8((w >> 2) & 0x03030303u, LOAD_U32(xx_u32 + 8), lane_dot);
      lane_dot = two_lvl_dp4a_u8s8((w >> 4) & 0x03030303u, LOAD_U32(xx_u32 + 16), lane_dot);
      lane_dot = two_lvl_dp4a_u8s8((w >> 6) & 0x03030303u, LOAD_U32(xx_u32 + 24), lane_dot);
      const int dot_g = sub_group_reduce_add(lane_dot);
      if (lane == 0u) {
        const float sc = u16_to_f32(row_sm[g]);
        const float mn = u16_to_f32(row_sm[num_groups_128 + g]);
        acc = fma(sc, (float)dot_g, fma(mn, LOAD_F32(xg_m + g), acc));
      }
    }

    int outl_lane = 0;
    if (top_outl > 0u) {
      __global const char* row_ow = h2_out_w + (ulong)v * (ulong)top_outl;
      for (uint k = lane; k < top_outl; k += 8u) {
        outl_lane += (int)row_ow[k] * (int)xo_m[k];
      }
    }
    const int outl_dot = sub_group_reduce_add(outl_lane);
    if (lane == 0u) {
      const float os = (top_outl > 0u) ? h2_out_scale[v] : 0.0f;
      out_m[idx] = fma(xos_m * os, (float)outl_dot, acc * xs_m);
    }
  }
}

// ----------------------------------------------------------------------------
// Stage 2b: Exact Batched GPU Top-K2 (1 <= K2 <= 128) over Stage-2 scores
// (`local_x = 128`, `SG = 16`, double-buffered `s_sg_any[2][8]`).
// ----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void lm_head_2lvl_topk_s2_stage1_kernel(__global const float* __restrict__ s2_scores,
                                                 __global const uint* __restrict__ s1_cand_ids,
                                                 __global const uint* __restrict__ s1_count,
                                                 uint max_k1_cap,
                                                 uint K2,
                                                 __global float* __restrict__ part_val,
                                                 __global uint* __restrict__ part_id) {
  const uint m = get_group_id(1);
  const uint wg = get_group_id(0);
  const uint ng = get_num_groups(0);
  const uint lid = get_local_id(0);
  const uint sgid = get_sub_group_id();
  const uint sglid = get_sub_group_local_id();

  const uint k_eff = (K2 == 0u) ? 1u : ((K2 > 128u) ? 128u : K2);
  const uint count_m = min(LOAD_U32(s1_count + m), max_k1_cap);
  __global const float* sc_m = s2_scores + (ulong)m * (ulong)max_k1_cap;
  __global const uint* ids_m = s1_cand_ids + (ulong)m * (ulong)max_k1_cap;

  __local float b_v[256];
  __local uint b_i[256];
  __local uint s_sg_any[2][8];

  b_v[lid] = -INFINITY;
  b_i[lid] = 0xFFFFFFFFu;
  b_v[128u + lid] = -INFINITY;
  b_i[128u + lid] = 0xFFFFFFFFu;
  barrier(CLK_LOCAL_MEM_FENCE);

  uint iter = 0u;
  for (uint base = wg * 128u; base < count_m; base += ng * 128u, ++iter) {
    const uint idx = base + lid;
    const float thresh_v = b_v[k_eff - 1u];
    const uint thresh_i = b_i[k_eff - 1u];
    const float val = (idx < count_m) ? LOAD_F32(sc_m + idx) : -INFINITY;
    const uint row_id = (idx < count_m) ? LOAD_U32(ids_m + idx) : 0xFFFFFFFFu;
    const int valid = (idx < count_m && row_id != 0xFFFFFFFFu && !isnan(val)) ? 1 : 0;
    const int beats = (valid && topk_pair_greater(val, row_id, thresh_v, thresh_i)) ? 1 : 0;
    const int sg_hit = sub_group_any(beats);
    const uint cbuf = iter & 1u;
    if (sglid == 0u) s_sg_any[cbuf][sgid] = (uint)sg_hit;
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint any_hit = s_sg_any[cbuf][0] | s_sg_any[cbuf][1] | s_sg_any[cbuf][2] |
                         s_sg_any[cbuf][3] | s_sg_any[cbuf][4] | s_sg_any[cbuf][5] |
                         s_sg_any[cbuf][6] | s_sg_any[cbuf][7];
    if (any_hit != 0u) {
      b_v[128u + lid] = beats ? val : -INFINITY;
      b_i[128u + lid] = beats ? row_id : 0xFFFFFFFFu;
      barrier(CLK_LOCAL_MEM_FENCE);
      two_lvl_slm_bitonic_sort_256_desc(b_v, b_i, lid);
      if (lid >= k_eff) {
        b_v[lid] = -INFINITY;
        b_i[lid] = 0xFFFFFFFFu;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }

  if (lid < k_eff) {
    const ulong dst = ((ulong)m * (ulong)ng + (ulong)wg) * (ulong)k_eff + (ulong)lid;
    part_val[dst] = b_v[lid];
    part_id[dst] = b_i[lid];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void lm_head_2lvl_topk_s2_stage2_kernel(__global const float* __restrict__ part_val,
                                                 __global const uint* __restrict__ part_id,
                                                 uint num_groups,
                                                 uint K2,
                                                 uint V,
                                                 __global const uint* __restrict__ forced_row_ids,
                                                 __global uint* __restrict__ out_id) {
  const uint m = get_group_id(1);
  const uint lid = get_local_id(0);
  const uint sgid = get_sub_group_id();
  const uint sglid = get_sub_group_local_id();
  const uint k_eff = (K2 == 0u) ? 1u : ((K2 > 128u) ? 128u : K2);
  const uint total = num_groups * k_eff;

  __global const float* pv_m = part_val + (ulong)m * (ulong)total;
  __global const uint* pi_m = part_id + (ulong)m * (ulong)total;

  __local float b_v[256];
  __local uint b_i[256];
  __local uint s_sg_any[2][8];

  b_v[lid] = -INFINITY;
  b_i[lid] = 0xFFFFFFFFu;
  b_v[128u + lid] = -INFINITY;
  b_i[128u + lid] = 0xFFFFFFFFu;
  barrier(CLK_LOCAL_MEM_FENCE);

  uint iter = 0u;
  for (uint base = 0u; base < total; base += 128u, ++iter) {
    const uint idx = base + lid;
    const float thresh_v = b_v[k_eff - 1u];
    const uint thresh_i = b_i[k_eff - 1u];
    const float val = (idx < total) ? LOAD_F32(pv_m + idx) : -INFINITY;
    const uint id = (idx < total) ? LOAD_U32(pi_m + idx) : 0xFFFFFFFFu;
    const int valid = (idx < total && id != 0xFFFFFFFFu && !isnan(val)) ? 1 : 0;
    const int beats = (valid && topk_pair_greater(val, id, thresh_v, thresh_i)) ? 1 : 0;
    const int sg_hit = sub_group_any(beats);
    const uint cbuf = iter & 1u;
    if (sglid == 0u) s_sg_any[cbuf][sgid] = (uint)sg_hit;
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint any_hit = s_sg_any[cbuf][0] | s_sg_any[cbuf][1] | s_sg_any[cbuf][2] |
                         s_sg_any[cbuf][3] | s_sg_any[cbuf][4] | s_sg_any[cbuf][5] |
                         s_sg_any[cbuf][6] | s_sg_any[cbuf][7];
    if (any_hit != 0u) {
      b_v[128u + lid] = beats ? val : -INFINITY;
      b_i[128u + lid] = beats ? id : 0xFFFFFFFFu;
      barrier(CLK_LOCAL_MEM_FENCE);
      two_lvl_slm_bitonic_sort_256_desc(b_v, b_i, lid);
      if (lid >= k_eff) {
        b_v[lid] = -INFINITY;
        b_i[lid] = 0xFFFFFFFFu;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }

  // Guarantee optional forced_row_ids[m] is present for Stage-3 exact rescoring.
  if (forced_row_ids != 0) {
    if (lid == 0u) {
      const uint fid = LOAD_U32(forced_row_ids + m);
      if (fid < V) {
        uint found = 0u;
        for (uint c = 0u; c < k_eff; ++c) {
          if (b_i[c] == fid) {
            found = 1u;
            break;
          }
        }
        if (found == 0u) {
          b_i[k_eff - 1u] = fid;
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  if (lid < k_eff) {
    out_id[(ulong)m * (ulong)k_eff + (ulong)lid] = b_i[lid];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}

// ----------------------------------------------------------------------------
// Stage 3 (W4_XE draft subset head): Exact W4_XE row-gather dot kernel
// (supports g32/g128 and has_zp = 0/1). One SG=8 cooperatively evaluates 1 row.
// ----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void lm_head_w4_gather_dot_kernel(__global const uchar* __restrict__ W4,
                                           __global const float* __restrict__ X,
                                           __global const uint* __restrict__ cand_ids,
                                           __global float* __restrict__ out_buf,
                                           uint V,
                                           uint K,
                                           uint gs_shift,
                                           uint has_zp,
                                           uint cand_stride) {
  const uint m = get_group_id(1);
  const uint lane = get_sub_group_local_id();
  const uint sg_per_wg = get_local_size(0) >> 3;
  const uint sg_global = get_group_id(0) * sg_per_wg + get_sub_group_id();
  const uint total_sgs = get_num_groups(0) * sg_per_wg;
  if (sg_global >= cand_stride) return;

  const uint gs = 32u << gs_shift;
  const uint nb_cnt = (V + 7u) >> 3;
  const uint k_pad = (K + gs - 1u) & ~(gs - 1u);
  const uint kb32 = k_pad >> 5;
  const uint num_kg = kb32 >> gs_shift;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)num_kg * 16ul;

  __global const uint* p1_base = (__global const uint*)W4;
  __global const ushort* p2_base = (__global const ushort*)(W4 + p1_bytes);
  __global const ushort* p3_base = (__global const ushort*)(W4 + p1_bytes + p2_bytes);
  __global const float* xm = X + (ulong)m * (ulong)K;
  __global const float4* x4 = (__global const float4*)xm;
  __global const uint* ids_m = cand_ids + (ulong)m * (ulong)cand_stride;
  const uint full_kb32 = K >> 5;

  const uint u = lane >> 1;
  const uint half_shift = (lane & 1u) << 4;

  for (uint idx = sg_global; idx < cand_stride; idx += total_sgs) {
    const uint v = LOAD_U32(ids_m + idx);
    if (v >= V) {
      if (lane == 0u) {
        out_buf[(ulong)m * (ulong)cand_stride + (ulong)idx] = -INFINITY;
      }
      continue;
    }

    const uint nb = v >> 3;
    const uint row_lane = v & 7u;
    __global const uint* p1_nb = p1_base + ((ulong)nb * (ulong)kb32) * 32ul;
    __global const ushort* p2_row = p2_base + ((ulong)nb * (ulong)num_kg) * 8ul + row_lane;
    __global const ushort* p3_row = p3_base + ((ulong)nb * (ulong)num_kg) * 8ul + row_lane;

    float acc = 0.0f;
    for (uint kb = 0u; kb < full_kb32; ++kb) {
      const uint kg = kb >> gs_shift;
      const uint wu = p1_nb[(ulong)kb * 32ul + (ulong)u * 8ul + (ulong)row_lane];
      const uint nib4 = wu >> half_shift;
      const float q0 = (float)(nib4 & 0xFu);
      const float q1 = (float)((nib4 >> 4) & 0xFu);
      const float q2 = (float)((nib4 >> 8) & 0xFu);
      const float q3 = (float)((nib4 >> 12) & 0xFu);
      const float4 qf = (float4)(q0, q1, q2, q3);
      const float4 xv = LOAD_X4(x4 + (kb << 3) + lane, 0);
      const float dq = dot(qf, xv);
      const float ds = (xv.x + xv.y) + (xv.z + xv.w);
      const float qx = sg8_ordered_sum8(dq);
      const float sx = sg8_ordered_sum8(ds);
      if (lane == 0u) {
        const float sc = u16_to_f32(p2_row[kg * 8u]);
        if (has_zp != 0u) {
          const float zp = u16_to_f32(p3_row[kg * 8u]);
          acc = fma(sc, qx, fma(-zp, sx, acc));
        } else {
          acc = fma(sc, fma(-8.0f, sx, qx), acc);
        }
      }
    }

    if ((K & 31u) != 0u && lane == 0u) {
      const uint kb = full_kb32;
      const uint kg = kb >> gs_shift;
      const float sc = u16_to_f32(p2_row[kg * 8u]);
      const float zp = (has_zp != 0u) ? u16_to_f32(p3_row[kg * 8u]) : 0.0f;
      float qx = 0.0f;
      float sx = 0.0f;
      for (uint uw = 0u; uw < 4u; ++uw) {
        const uint wu = p1_nb[(ulong)kb * 32ul + (ulong)uw * 8ul + (ulong)row_lane];
        const uint k0 = kb * 32u + uw * 8u;
        for (uint nib = 0u; nib < 8u; ++nib) {
          const uint k = k0 + nib;
          if (k < K) {
            const float xv = LOAD_F32(xm + k);
            qx = fma((float)((wu >> (nib * 4u)) & 0xFu), xv, qx);
            sx += xv;
          }
        }
      }
      if (has_zp != 0u) {
        acc = fma(sc, qx, fma(-zp, sx, acc));
      } else {
        acc = fma(sc, fma(-8.0f, sx, qx), acc);
      }
    }

    if (lane == 0u) {
      out_buf[(ulong)m * (ulong)cand_stride + (ulong)idx] = acc;
    }
  }
}

// ----------------------------------------------------------------------------
// Stage 3b: Sort exact K2 Stage-3 candidates descending by (logit, -id), remap
// optional `subset_ids`, emit `argmax_out`, and optionally scatter exact logits.
// Grid: (1, M), local_x = 128, SG = 16.
// ----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void lm_head_2lvl_finalize_kernel(__global uint* __restrict__ cand_ids,
                                           __global float* __restrict__ cand_logits,
                                           __global const uint* __restrict__ subset_ids,
                                           __global uint* __restrict__ argmax_out,
                                           __global float* __restrict__ scatter_logits_out,
                                           uint K2,
                                           uint V,
                                           uint scatter_vocab_stride) {
  const uint m = get_group_id(1);
  const uint lid = get_local_id(0);
  const uint k_eff = (K2 == 0u) ? 1u : ((K2 > 128u) ? 128u : K2);

  __local float b_v[256];
  __local uint b_i[256];

  float val = -INFINITY;
  uint tok = 0xFFFFFFFFu;
  if (lid < k_eff) {
    const uint raw_id = LOAD_U32(cand_ids + (ulong)m * (ulong)k_eff + lid);
    const float raw_val = LOAD_F32(cand_logits + (ulong)m * (ulong)k_eff + lid);
    if (raw_id < V && !isnan(raw_val)) {
      tok = (subset_ids != 0) ? LOAD_U32(subset_ids + raw_id) : raw_id;
      val = raw_val;
    }
  }
  b_v[lid] = val;
  b_i[lid] = tok;
  b_v[128u + lid] = -INFINITY;
  b_i[128u + lid] = 0xFFFFFFFFu;
  barrier(CLK_LOCAL_MEM_FENCE);

  two_lvl_slm_bitonic_sort_256_desc(b_v, b_i, lid);

  if (lid < k_eff) {
    const ulong dst = (ulong)m * (ulong)k_eff + (ulong)lid;
    cand_ids[dst] = b_i[lid];
    cand_logits[dst] = b_v[lid];
    if (scatter_logits_out != 0 && b_i[lid] < scatter_vocab_stride) {
      scatter_logits_out[(ulong)m * (ulong)scatter_vocab_stride + (ulong)b_i[lid]] = b_v[lid];
    }
  }
  if (lid == 0u && argmax_out != 0) {
    argmax_out[m] = b_i[0];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}
// END_V18_T02_TWO_LEVEL_HEAD
