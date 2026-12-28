#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

#include "xe_quant_dequant.h"
#include "xe_router_tail_policy.h"

// T48 (#1/#7): `xe_mtp_aot` compiles with `-internal_options "-cl-store-cache-default=2
// -cl-load-cache-default=5"` (`LSC_L1S_L3UC`) so single-use speculative/MoE weight streams
// bypass Arc 140T's 8 MiB L3 cache while output stores keep `L1UC_L3WB`.
// v15 Ticket 01: small-M/dense activation vector (`X`) loads MUST stay plain `vload4` (v1.1
// behavior). Routing them through the LSC builtin helper regressed dense verify stages
// 2.5-3.6x; the macros below are retained only for v4 MoE / expert-union kernels that pass
// compile-time immediate offsets (0/1) and were not regressed.
#ifdef __OPENCL_C_VERSION__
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
#define OPT_LOAD_X4(X_BASE_F, IMM_OFF) \
  as_float4(__builtin_IB_lsc_load_global_uint4( \
      (const __global uint4*)(X_BASE_F), (IMM_OFF), LSC_LDCC_L1C_L3C))
#define OPT_LOAD_F32(F_PTR) \
  as_float(__builtin_IB_lsc_load_global_uint( \
      (const __global uint*)(F_PTR), 0, LSC_LDCC_L1C_L3C))
#define OPT_LOAD_U32(U_PTR) \
  __builtin_IB_lsc_load_global_uint((const __global uint*)(U_PTR), 0, LSC_LDCC_L1C_L3C)
inline float4 mtp_load_x4_cached(__global const float* base_f, uint k4) {
  // v15 Ticket 01: keep this a plain vload4. Callers pass 16-byte-aligned rows (X is
  // 256B-aligned and o_j = tok_j * K with K % 4 == 0). The previous LSC builtin helper with
  // runtime offset + alignment branch regressed every dense verify stage 2.5-3.6x
  // (108.7 ms -> 65.0 ms verify; tg64 22.5 -> 35.7 tok/s once reverted; see
  // verification/v15/02_cache_ab.log).
  return vload4(k4, base_f);
}
#endif

// ============================================================================
// ARCJet v1.1 T09: 256B Block-Read + Intra-WG k_par Multi-Token MTP Verify,
// Fused Small-M HC, Sequential Expert-Union MoE, and Multi-WG Argmax Kernels
//
// Model-agnostic kernels (0 model-specific symbols):
//   - Small-M Dense MatMul (M=1..5): SG=8 (SG=16 for FP32) with 256B
//     block_read8 + intra-WG k_par (zero global Split-K partials/barriers!).
//   - Fused Small-M HC Down+SiLU+Split & HC Up+Mix+Collapse (M=1..5).
//   - Sequential Expert-Union MoE Gate+Up+SwiGLU & Down: 256B block_read8 +
//     intra-WG k_par striding across consecutive 256B blocks (halved TLB/GRF).
//   - Multi-WG NaN-safe Batched Argmax & Single-Dispatch Full-Accept Commit.
// ============================================================================

inline float mtp_sigmoid(float x) {
  return 1.0f / (1.0f + exp(-x));
}

inline float mtp_silu(float x) {
  return x * mtp_sigmoid(x);
}

inline float mtp_sum_f4(float4 v) {
  return (v.x + v.y) + (v.z + v.w);
}

inline float mtp_iq4_lookup_reg(uint q) {
  const uint b4 = q & 4u;
  const uint word = (q & 8u) ? (b4 ? 0x71594535u : 0x26190D01u)
                             : (b4 ? 0xF6EADDCFu : 0xBFAD9881u);
  return (float)(char)(word >> ((q & 3u) << 3));
}

inline void unpack_nib8_u4(uint wu, float4* qe, float4* qo) {
  *qe = convert_float4(as_uchar4(wu & 0x0F0F0F0Fu));
  *qo = convert_float4(as_uchar4((wu >> 4) & 0x0F0F0F0Fu));
}

inline void unpack_q5_8(uint wu, uint hb, float4* qe, float4* qo) {
  const uint lo_u = wu & 0x0F0F0F0Fu;
  const uint hi_u = (wu >> 4) & 0x0F0F0F0Fu;
  const uint he = ((hb & 0x01u) << 4) | ((hb & 0x04u) << 10) |
                  ((hb & 0x10u) << 16) | ((hb & 0x40u) << 22);
  const uint hb1 = hb >> 1;
  const uint ho = ((hb1 & 0x01u) << 4) | ((hb1 & 0x04u) << 10) |
                  ((hb1 & 0x10u) << 16) | ((hb1 & 0x40u) << 22);
  *qe = convert_float4(as_uchar4(lo_u | he));
  *qo = convert_float4(as_uchar4(hi_u | ho));
}

inline void unpack_q6_8(uint wu, uint c16, float4* qe, float4* qo) {
  const uint lo_u = wu & 0x0F0F0F0Fu;
  const uint hi_u = (wu >> 4) & 0x0F0F0F0Fu;
  const uint ce = ((c16 & 0x0003u) << 4) | ((c16 & 0x0030u) << 8) |
                  ((c16 & 0x0300u) << 12) | ((c16 & 0x3000u) << 16);
  const uint c_odd = c16 >> 2;
  const uint co = ((c_odd & 0x0003u) << 4) | ((c_odd & 0x0030u) << 8) |
                  ((c_odd & 0x0300u) << 12) | ((c_odd & 0x3000u) << 16);
  *qe = convert_float4(as_uchar4(lo_u | ce));
  *qo = convert_float4(as_uchar4(hi_u | co));
}

inline void unpack_iq4_8(uint wu, float4* q0, float4* q1) {
  *q0 = (float4)(
      mtp_iq4_lookup_reg(wu & 15u), mtp_iq4_lookup_reg((wu >> 4) & 15u),
      mtp_iq4_lookup_reg((wu >> 8) & 15u), mtp_iq4_lookup_reg((wu >> 12) & 15u));
  *q1 = (float4)(
      mtp_iq4_lookup_reg((wu >> 16) & 15u), mtp_iq4_lookup_reg((wu >> 20) & 15u),
      mtp_iq4_lookup_reg((wu >> 24) & 15u), mtp_iq4_lookup_reg(wu >> 28));
}

inline float dot_eo_pair(float4 qe, float4 qo, float4 xa, float4 xb) {
  const float4 xe = (float4)(xa.x, xa.z, xb.x, xb.z);
  const float4 xo = (float4)(xa.y, xa.w, xb.y, xb.w);
  return dot(qe, xe) + dot(qo, xo);
}

// ============================================================================
// 1. MTP Embedding + Multi-Stream Hidden RMSNorm + Concat ([T*HC, 2*D])
// ============================================================================
// BEGIN_T16_EH_FUSE_REF
__kernel void mtp_eh_fuse_concat_kernel(__global const float* __restrict__ tok_emb,
                                        __global const float* __restrict__ h_backbone,
                                        __global const float* __restrict__ w_e_norm,
                                        __global const float* __restrict__ w_h_norm,
                                        __global float* __restrict__ eh_cat_out,
                                        uint hc_count,
                                        uint hidden_size,
                                        float eps) {
  const uint row_idx = get_group_id(0);
  const uint t = row_idx / hc_count;
  const uint s = row_idx % hc_count;
  const uint lid = get_local_id(0);
  const uint lsz = get_local_size(0);

  __global const float* e_ptr = tok_emb + (ulong)t * (ulong)hidden_size;
  __global const float* h_ptr = h_backbone + (ulong)row_idx * (ulong)hidden_size;
  __global const float* wh_ptr = w_h_norm + (ulong)s * (ulong)hidden_size;
  __global float* out_ptr = eh_cat_out + (ulong)row_idx * (ulong)(2u * hidden_size);

  __local float red_e[256];
  __local float red_h[256];

  float sum_e = 0.0f;
  float sum_h = 0.0f;
  for (uint d = lid; d < hidden_size; d += lsz) {
    const float ev = e_ptr[d];
    const float hv = h_ptr[d];
    sum_e = fma(ev, ev, sum_e);
    sum_h = fma(hv, hv, sum_h);
  }
  red_e[lid] = sum_e;
  red_h[lid] = sum_h;
  barrier(CLK_LOCAL_MEM_FENCE);

  for (uint stride = lsz >> 1; stride > 0u; stride >>= 1) {
    if (lid < stride) {
      red_e[lid] += red_e[lid + stride];
      red_h[lid] += red_h[lid + stride];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  const float inv_e = rsqrt(red_e[0] / (float)hidden_size + eps);
  const float inv_h = rsqrt(red_h[0] / (float)hidden_size + eps);

  for (uint d = lid; d < hidden_size; d += lsz) {
    out_ptr[d] = e_ptr[d] * inv_e * w_e_norm[d];
    out_ptr[hidden_size + d] = h_ptr[d] * inv_h * wh_ptr[d];
  }
}
// END_T16_EH_FUSE_REF

// ============================================================================
// 1b. v15 T16: Fused draft embedding lookup + EH RMSNorm/concat (T = 1)
//     One work-group (256 threads) per hidden stream s; each group recomputes
//     the W8_XE token-embedding elements it needs (bit-identical to
//     embed_lookup_any W8_XE output followed by mtp_eh_fuse_concat_kernel).
// ============================================================================
// BEGIN_T16_DRAFT_EMBED_EH_KERNELS

inline float mtp_t16_embed_w8_elem(__global const uint* __restrict__ p1_row,
                                   __global const ushort* __restrict__ p2_row,
                                   uint d,
                                   uint gs_shift) {
  const uint kb = d >> 5;
  const uint u = (d & 31u) >> 2;
  const uint w = p1_row[(ulong)kb * 64ul + (ulong)u * 8ul];
  const char q = (char)((w >> ((d & 3u) * 8u)) & 0xFFu);
  const float sc = u16_to_f32(p2_row[(ulong)(d >> (5u + gs_shift)) * 8ul]);
  return sc * (float)q;
}

__kernel void mtp_draft_embed_eh_w8_kernel(__global const uchar* __restrict__ W,
                                           __global const uint* __restrict__ token_ids,
                                           __global const float* __restrict__ h_backbone,
                                           __global const float* __restrict__ w_e_norm,
                                           __global const float* __restrict__ w_h_norm,
                                           __global float* __restrict__ eh_cat_out,
                                           uint N,
                                           uint K,
                                           float eps) {
  const uint s = get_group_id(0);
  const uint lid = get_local_id(0);
  const uint lsz = get_local_size(0);
  const uint k_pad = (K + 31u) & ~31u;
  const uint kb32 = k_pad >> 5;
  const uint num_kg = kb32;
  const uint nb_cnt = (N + 7u) >> 3;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 256ul;
  const uint r = token_ids[0];
  const bool valid = (r < N);
  const uint nb = valid ? (r >> 3) : 0u;
  const uint lane = r & 7u;
  __global const uint* p1_row =
      (__global const uint*)W + ((ulong)nb * (ulong)kb32) * 64ul + (ulong)lane;
  __global const ushort* p2_row = (__global const ushort*)(W + p1_bytes) +
                                  ((ulong)nb * (ulong)num_kg) * 8ul + (ulong)lane;
  __global const float* h_ptr = h_backbone + (ulong)s * (ulong)K;
  __global const float* wh_ptr = w_h_norm + (ulong)s * (ulong)K;
  __global float* out_ptr = eh_cat_out + (ulong)s * (ulong)(2u * K);

  __local float red_e[256];
  __local float red_h[256];
  float sum_e = 0.0f;
  float sum_h = 0.0f;
  for (uint d = lid; d < K; d += lsz) {
    float ev = 0.0f;
    if (valid) ev = mtp_t16_embed_w8_elem(p1_row, p2_row, d, 0u);
    const float hv = h_ptr[d];
    sum_e = fma(ev, ev, sum_e);
    sum_h = fma(hv, hv, sum_h);
  }
  red_e[lid] = sum_e;
  red_h[lid] = sum_h;
  barrier(CLK_LOCAL_MEM_FENCE);

  for (uint stride = lsz >> 1; stride > 0u; stride >>= 1) {
    if (lid < stride) {
      red_e[lid] += red_e[lid + stride];
      red_h[lid] += red_h[lid + stride];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  const float inv_e = rsqrt(red_e[0] / (float)K + eps);
  const float inv_h = rsqrt(red_h[0] / (float)K + eps);
  for (uint d = lid; d < K; d += lsz) {
    float ev = 0.0f;
    if (valid) ev = mtp_t16_embed_w8_elem(p1_row, p2_row, d, 0u);
    out_ptr[d] = ev * inv_e * w_e_norm[d];
    out_ptr[K + d] = h_ptr[d] * inv_h * wh_ptr[d];
  }
}

__kernel void mtp_draft_embed_eh_w8_g128_kernel(__global const uchar* __restrict__ W,
                                                __global const uint* __restrict__ token_ids,
                                                __global const float* __restrict__ h_backbone,
                                                __global const float* __restrict__ w_e_norm,
                                                __global const float* __restrict__ w_h_norm,
                                                __global float* __restrict__ eh_cat_out,
                                                uint N,
                                                uint K,
                                                uint gs_shift,
                                                float eps) {
  const uint s = get_group_id(0);
  const uint lid = get_local_id(0);
  const uint lsz = get_local_size(0);
  const uint eff_gs = 32u << gs_shift;
  const uint k_pad = (K + eff_gs - 1u) & ~(eff_gs - 1u);
  const uint kb32 = k_pad >> 5;
  const uint num_kg = kb32 >> gs_shift;
  const uint nb_cnt = (N + 7u) >> 3;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 256ul;
  const uint r = token_ids[0];
  const bool valid = (r < N);
  const uint nb = valid ? (r >> 3) : 0u;
  const uint lane = r & 7u;
  __global const uint* p1_row =
      (__global const uint*)W + ((ulong)nb * (ulong)kb32) * 64ul + (ulong)lane;
  __global const ushort* p2_row = (__global const ushort*)(W + p1_bytes) +
                                  ((ulong)nb * (ulong)num_kg) * 8ul + (ulong)lane;
  __global const float* h_ptr = h_backbone + (ulong)s * (ulong)K;
  __global const float* wh_ptr = w_h_norm + (ulong)s * (ulong)K;
  __global float* out_ptr = eh_cat_out + (ulong)s * (ulong)(2u * K);

  __local float red_e[256];
  __local float red_h[256];
  float sum_e = 0.0f;
  float sum_h = 0.0f;
  for (uint d = lid; d < K; d += lsz) {
    float ev = 0.0f;
    if (valid) ev = mtp_t16_embed_w8_elem(p1_row, p2_row, d, gs_shift);
    const float hv = h_ptr[d];
    sum_e = fma(ev, ev, sum_e);
    sum_h = fma(hv, hv, sum_h);
  }
  red_e[lid] = sum_e;
  red_h[lid] = sum_h;
  barrier(CLK_LOCAL_MEM_FENCE);

  for (uint stride = lsz >> 1; stride > 0u; stride >>= 1) {
    if (lid < stride) {
      red_e[lid] += red_e[lid + stride];
      red_h[lid] += red_h[lid + stride];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  const float inv_e = rsqrt(red_e[0] / (float)K + eps);
  const float inv_h = rsqrt(red_h[0] / (float)K + eps);
  for (uint d = lid; d < K; d += lsz) {
    float ev = 0.0f;
    if (valid) ev = mtp_t16_embed_w8_elem(p1_row, p2_row, d, gs_shift);
    out_ptr[d] = ev * inv_e * w_e_norm[d];
    out_ptr[K + d] = h_ptr[d] * inv_h * wh_ptr[d];
  }
}

// END_T16_DRAFT_EMBED_EH_KERNELS

// ============================================================================
// 2. Circular Conv1D State Advance (Exact Rollback Replay)
// ============================================================================
__kernel void mtp_conv1d_state_advance_kernel(__global const float* __restrict__ x,
                                              uint x_stride,
                                              __global float* __restrict__ conv_state,
                                              uint conv_pos,
                                              uint hist_len,
                                              uint commit_n,
                                              uint channels) {
  const uint c = get_global_id(0);
  if (c >= channels) return;
  uint pos = conv_pos % hist_len;
  for (uint t = 0u; t < commit_n; ++t) {
    conv_state[(ulong)pos * (ulong)channels + (ulong)c] =
        x[(ulong)t * (ulong)x_stride + (ulong)c];
    pos = (pos + 1u == hist_len) ? 0u : (pos + 1u);
  }
}

// ============================================================================
// 3. Multi-WG Batched GPU Argmax (NaN-safe, deterministic lowest-ID tiebreak)
//    Stage 1: Grid (num_groups=32, M), local=256 (SG=16), float4 coalesced
//    Stage 2: Grid (M), local=32 -> argmax_out[M]
// ============================================================================
__kernel void mtp_argmax_f32_kernel(__global const float* __restrict__ logits,
                                    __global uint* __restrict__ argmax_out,
                                    uint vocab_size) {
  const uint row = get_group_id(0);
  const uint lid = get_local_id(0);
  const uint lsz = get_local_size(0);
  __global const float* rptr = logits + (ulong)row * (ulong)vocab_size;

  __local float best_v[256];
  __local uint best_i[256];
  __local uint best_ok[256];

  float lv = 0.0f;
  uint li = 0u;
  uint ok = 0u;
  for (uint i = lid; i < vocab_size; i += lsz) {
    const float v = rptr[i];
    if (v == v) {
      if (!ok || v > lv || (v == lv && i < li)) {
        lv = v;
        li = i;
        ok = 1u;
      }
    }
  }
  best_v[lid] = lv;
  best_i[lid] = li;
  best_ok[lid] = ok;
  barrier(CLK_LOCAL_MEM_FENCE);

  for (uint stride = lsz >> 1; stride > 0u; stride >>= 1) {
    if (lid < stride) {
      const uint ook = best_ok[lid + stride];
      if (ook) {
        const float ov = best_v[lid + stride];
        const uint oi = best_i[lid + stride];
        if (!best_ok[lid] || ov > best_v[lid] || (ov == best_v[lid] && oi < best_i[lid])) {
          best_v[lid] = ov;
          best_i[lid] = oi;
          best_ok[lid] = 1u;
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  if (lid == 0u) {
    argmax_out[row] = best_ok[0] ? best_i[0] : 0u;
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void mtp_argmax_stage1_kernel(__global const float* __restrict__ logits,
                                       __global float* __restrict__ part_val,
                                       __global uint* __restrict__ part_id,
                                       __global uint* __restrict__ part_ok,
                                       uint vocab_size) {
  const uint g = get_group_id(0);
  const uint num_g = get_num_groups(0);
  const uint row = get_group_id(1);
  const uint lid = get_local_id(0);
  const uint lsz = get_local_size(0);
  __global const float* rptr = logits + (ulong)row * (ulong)vocab_size;

  const uint chunk = ((vocab_size + num_g - 1u) / num_g + 3u) & ~3u;
  const uint start = min(g * chunk, vocab_size);
  const uint end = min(start + chunk, vocab_size);

  float bv = 0.0f;
  uint bi = 0u;
  uint bok = 0u;

  const uint v_end4 = end & ~3u;
  const uint s4 = start >> 2;
  const uint e4 = v_end4 >> 2;
  for (uint i4 = s4 + lid; i4 < e4; i4 += lsz) {
    const float4 vv = vload4(i4, rptr);
    const uint b = i4 << 2;
    if (vv.x == vv.x && (!bok || vv.x > bv || (vv.x == bv && (b + 0u) < bi))) { bv = vv.x; bi = b + 0u; bok = 1u; }
    if (vv.y == vv.y && (!bok || vv.y > bv || (vv.y == bv && (b + 1u) < bi))) { bv = vv.y; bi = b + 1u; bok = 1u; }
    if (vv.z == vv.z && (!bok || vv.z > bv || (vv.z == bv && (b + 2u) < bi))) { bv = vv.z; bi = b + 2u; bok = 1u; }
    if (vv.w == vv.w && (!bok || vv.w > bv || (vv.w == bv && (b + 3u) < bi))) { bv = vv.w; bi = b + 3u; bok = 1u; }
  }
  if (lid == 0u) {
    for (uint i = max(start, v_end4); i < end; ++i) {
      const float v = rptr[i];
      if (v == v && (!bok || v > bv || (v == bv && i < bi))) {
        bv = v;
        bi = i;
        bok = 1u;
      }
    }
  }

  __local float l_val[256];
  __local uint l_id[256];
  __local uint l_ok[256];
  l_val[lid] = bv;
  l_id[lid] = bi;
  l_ok[lid] = bok;
  barrier(CLK_LOCAL_MEM_FENCE);

  for (uint stride = lsz >> 1; stride > 0u; stride >>= 1) {
    if (lid < stride) {
      const uint ook = l_ok[lid + stride];
      if (ook) {
        const float ov = l_val[lid + stride];
        const uint oi = l_id[lid + stride];
        if (!l_ok[lid] || ov > l_val[lid] || (ov == l_val[lid] && oi < l_id[lid])) {
          l_val[lid] = ov;
          l_id[lid] = oi;
          l_ok[lid] = 1u;
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  if (lid == 0u) {
    const uint slot = row * num_g + g;
    part_val[slot] = l_val[0];
    part_id[slot] = l_id[0];
    part_ok[slot] = l_ok[0];
  }
}

__kernel void mtp_argmax_stage2_kernel(__global const float* __restrict__ part_val,
                                       __global const uint* __restrict__ part_id,
                                       __global const uint* __restrict__ part_ok,
                                       __global uint* __restrict__ argmax_out,
                                       uint num_g) {
  const uint row = get_group_id(0);
  const uint lid = get_local_id(0);
  const uint base = row * num_g;

  __local float l_val[32];
  __local uint l_id[32];
  __local uint l_ok[32];

  float bv = 0.0f;
  uint bi = 0u;
  uint bok = 0u;
  for (uint i = lid; i < num_g; i += 32u) {
    if (part_ok[base + i]) {
      const float v = part_val[base + i];
      const uint idx = part_id[base + i];
      if (!bok || v > bv || (v == bv && idx < bi)) {
        bv = v;
        bi = idx;
        bok = 1u;
      }
    }
  }
  l_val[lid] = bv;
  l_id[lid] = bi;
  l_ok[lid] = bok;
  barrier(CLK_LOCAL_MEM_FENCE);

  for (uint stride = 16u; stride > 0u; stride >>= 1) {
    if (lid < stride) {
      if (l_ok[lid + stride]) {
        const float ov = l_val[lid + stride];
        const uint oi = l_id[lid + stride];
        if (!l_ok[lid] || ov > l_val[lid] || (ov == l_val[lid] && oi < l_id[lid])) {
          l_val[lid] = ov;
          l_id[lid] = oi;
          l_ok[lid] = 1u;
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  if (lid == 0u) {
    argmax_out[row] = l_ok[0] ? l_id[0] : 0u;
  }
}

// ============================================================================
// 3b. Single-Dispatch Full-Accept Commit: copies res_hc[accepted_count] -> h_last
//     and zeros skipped MTP QSA KV + Indexer slot (zero extra host syncs!).
// ============================================================================
__kernel void mtp_full_accept_commit_kernel(__global const float* __restrict__ res_hc,
                                            __global float* __restrict__ h_last,
                                            uint accepted_count,
                                            uint flat_dim,
                                            __global ushort* __restrict__ mtp_k_cache,
                                            __global ushort* __restrict__ mtp_v_cache,
                                            __global ushort* __restrict__ mtp_idx_k_raw,
                                            __global ushort* __restrict__ mtp_idx_k_pool,
                                            uint zero_skipped_slot,
                                            uint skipped_pos,
                                            uint qsa_kvdim,
                                            uint idx_hd,
                                            uint kpool) {
  const uint gid = get_global_id(0);
  const uint stride = get_global_size(0);
  const ulong src_base = (ulong)accepted_count * (ulong)flat_dim;

  if ((flat_dim & 3u) == 0u) {
    const uint f4 = flat_dim >> 2;
    __global const float4* s4 = (__global const float4*)(res_hc + src_base);
    __global float4* d4 = (__global float4*)h_last;
    for (uint i = gid; i < f4; i += stride) {
      d4[i] = s4[i];
    }
  } else {
    for (uint i = gid; i < flat_dim; i += stride) {
      h_last[i] = res_hc[src_base + (ulong)i];
    }
  }

  if (zero_skipped_slot != 0u) {
    const ulong kv_off = (ulong)skipped_pos * (ulong)qsa_kvdim;
    for (uint i = gid; i < qsa_kvdim; i += stride) {
      mtp_k_cache[kv_off + (ulong)i] = (ushort)0;
      mtp_v_cache[kv_off + (ulong)i] = (ushort)0;
    }
    const ulong idx_off = (ulong)skipped_pos * (ulong)idx_hd;
    for (uint i = gid; i < idx_hd; i += stride) {
      mtp_idx_k_raw[idx_off + (ulong)i] = (ushort)0;
    }
    if (kpool > 0u && (skipped_pos % kpool) == (kpool - 1u)) {
      const ulong pool_off = (ulong)(skipped_pos / kpool) * (ulong)idx_hd;
      for (uint i = gid; i < idx_hd; i += stride) {
        mtp_idx_k_pool[pool_off + (ulong)i] = (ushort)0;
      }
    }
  }
}

// ============================================================================
// 4. GPU-Side Parallel SLM Expert-Union Table Builder (0 CPU sync, <= 512 experts)
//    T38 (#5C): Parallel 256-thread clear + atomic histogram + ping-pong prefix
//    sum + deterministic chunked-256 rank-scatter (ascending expert ID & pair p).
// ============================================================================
__kernel void mtp_expert_union_build_kernel(__global const uint* __restrict__ expert_ids,
                                            uint M,
                                            uint top_k,
                                            uint num_experts,
                                            __global uint* __restrict__ unique_expert_ids,
                                            __global uint* __restrict__ unique_pair_offsets,
                                            __global uint* __restrict__ unique_pair_counts,
                                            __global uint* __restrict__ sorted_token_ids,
                                            __global uint* __restrict__ inv_pair_pos,
                                            __global uint* __restrict__ num_unique_out) {
  const uint lid = get_local_id(0);
  const uint total_pairs = M * top_k;

  __local uint counts[512];
  __local uint pair_off[1024];
  __local uint uniq_idx[1024];
  __local uint cursors[512];
  __local uint chunk_e[256];

  for (uint e = lid; e < 512u; e += 256u) {
    counts[e] = 0u;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  for (uint p = lid; p < total_pairs; p += 256u) {
    const uint e = expert_ids[p];
    if (e < num_experts) {
      atomic_inc(&counts[e]);
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  for (uint e = lid; e < 512u; e += 256u) {
    const uint c = (e < num_experts) ? counts[e] : 0u;
    pair_off[e] = c;
    uniq_idx[e] = (c > 0u) ? 1u : 0u;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  uint cur = 0u;
  for (uint stride = 1u; stride < 512u; stride <<= 1) {
    const uint nxt = cur ^ 1u;
    const uint src_base = cur * 512u;
    const uint dst_base = nxt * 512u;
    for (uint e = lid; e < 512u; e += 256u) {
      uint po = pair_off[src_base + e];
      uint ui = uniq_idx[src_base + e];
      if (e >= stride) {
        po += pair_off[src_base + e - stride];
        ui += uniq_idx[src_base + e - stride];
      }
      pair_off[dst_base + e] = po;
      uniq_idx[dst_base + e] = ui;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    cur = nxt;
  }

  const uint scan_base = cur * 512u;
  for (uint e = lid; e < num_experts; e += 256u) {
    const uint c = counts[e];
    const uint off = pair_off[scan_base + e] - c;
    cursors[e] = off;
    if (c > 0u) {
      const uint u = uniq_idx[scan_base + e] - 1u;
      unique_expert_ids[u] = e;
      unique_pair_offsets[u] = off;
      unique_pair_counts[u] = c;
    }
  }
  if (lid == 0u) {
    num_unique_out[0] = (num_experts > 0u) ? uniq_idx[scan_base + num_experts - 1u] : 0u;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  for (uint p_base = 0u; p_base < total_pairs; p_base += 256u) {
    const uint p = p_base + lid;
    uint e = 0xFFFFFFFFu;
    if (p < total_pairs) {
      const uint raw_e = expert_ids[p];
      if (raw_e < num_experts) {
        e = raw_e;
      }
    }
    chunk_e[lid] = e;
    barrier(CLK_LOCAL_MEM_FENCE);

    uint rank = 0u;
    if (p < total_pairs) {
      if (e != 0xFFFFFFFFu) {
        for (uint k = 0u; k < lid; ++k) {
          rank += (chunk_e[k] == e) ? 1u : 0u;
        }
        const uint pos = cursors[e] + rank;
        sorted_token_ids[pos] = p / top_k;
        inv_pair_pos[p] = pos;
      } else {
        inv_pair_pos[p] = 0xFFFFFFFFu;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (p_base + 256u < total_pairs) {
      if (e != 0xFFFFFFFFu && rank == 0u) {
        const uint k_lim = min(256u, total_pairs - p_base);
        uint chunk_cnt = 1u;
        for (uint k = lid + 1u; k < k_lim; ++k) {
          chunk_cnt += (chunk_e[k] == e) ? 1u : 0u;
        }
        cursors[e] += chunk_cnt;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }
}

// ============================================================================
// 5. Split-K Reduction Kernel for Small-M MatMul (reads L2-resident partials)
//    partials layout: [split_k, M, N] -> C[M, N]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void mtp_splitk_reduce_f32(__global const float* __restrict__ partials,
                                    __global float* __restrict__ C,
                                    uint M,
                                    uint N,
                                    uint split_k) {
  const uint n = get_global_id(0);
  if (n >= N) return;
  const ulong mn = (ulong)M * (ulong)N;
  const uint j = get_group_id(1);
  if (j >= M) return;
  const ulong row_off = (ulong)j * (ulong)N + (ulong)n;
  float acc = 0.0f;
  #pragma unroll 4
  for (uint s = 0u; s < split_k; ++s) {
    acc += partials[(ulong)s * mn + row_off];
  }
  C[row_off] = acc;
}

// ============================================================================
// 5b. High-Bandwidth GPU Float4 Device-to-Device Copy (~90 GB/s vs ~36 GB/s blitter)
// ============================================================================
__kernel void mtp_copy_f4_kernel(__global float4* __restrict__ dst4,
                                 __global const float4* __restrict__ src4,
                                 ulong count4) {
  const ulong idx = (ulong)get_global_id(0);
  const ulong stride = (ulong)get_global_size(0);
  for (ulong i = idx; i < count4; i += stride) {
    dst4[i] = src4[i];
  }
}

// ============================================================================
// 6. Zero-SLM SG=8 Multi-Token Range Accumulators (cnt in 1..5, ZERO spills!)
//    Each helper takes base `X` + 5 uint offsets `o0..o4` (in floats) so the
//    same helpers power BOTH dense `small_m_matmul` (o_j = j*K) AND
//    `mtp_eu_gate_up_swiglu` / `mtp_eu_down` (o_j = tok_j*K or (p0+j)*K)!
// ============================================================================

// --- Helper macros to apply a dequantized weight across BM in {1..5} tokens ---
#define APPLY_EO_SX_1(QE, QO, K4, Q0, Q1, Q2, Q3, Q4, S0, S1, S2, S3, S4) \
  { (void)(Q1); (void)(Q2); (void)(Q3); (void)(Q4); \
    (void)(S1); (void)(S2); (void)(S3); (void)(S4); \
    const float4 _xa = mtp_load_x4_cached(X + o0, (K4)), _xb = mtp_load_x4_cached(X + o0, (K4) + 1u); \
    (S0) += mtp_sum_f4(_xa + _xb); (Q0) += dot_eo_pair((QE), (QO), _xa, _xb); }

#define APPLY_EO_SX_2(QE, QO, K4, Q0, Q1, Q2, Q3, Q4, S0, S1, S2, S3, S4) \
  APPLY_EO_SX_1(QE, QO, K4, Q0, Q1, Q2, Q3, Q4, S0, S1, S2, S3, S4)       \
  { const float4 _xa = mtp_load_x4_cached(X + o1, (K4)), _xb = mtp_load_x4_cached(X + o1, (K4) + 1u); \
    (S1) += mtp_sum_f4(_xa + _xb); (Q1) += dot_eo_pair((QE), (QO), _xa, _xb); }

#define APPLY_EO_SX_3(QE, QO, K4, Q0, Q1, Q2, Q3, Q4, S0, S1, S2, S3, S4) \
  APPLY_EO_SX_2(QE, QO, K4, Q0, Q1, Q2, Q3, Q4, S0, S1, S2, S3, S4)       \
  { const float4 _xa = mtp_load_x4_cached(X + o2, (K4)), _xb = mtp_load_x4_cached(X + o2, (K4) + 1u); \
    (S2) += mtp_sum_f4(_xa + _xb); (Q2) += dot_eo_pair((QE), (QO), _xa, _xb); }

#define APPLY_EO_SX_4(QE, QO, K4, Q0, Q1, Q2, Q3, Q4, S0, S1, S2, S3, S4) \
  APPLY_EO_SX_3(QE, QO, K4, Q0, Q1, Q2, Q3, Q4, S0, S1, S2, S3, S4)       \
  { const float4 _xa = mtp_load_x4_cached(X + o3, (K4)), _xb = mtp_load_x4_cached(X + o3, (K4) + 1u); \
    (S3) += mtp_sum_f4(_xa + _xb); (Q3) += dot_eo_pair((QE), (QO), _xa, _xb); }

#define APPLY_EO_SX_5(QE, QO, K4, Q0, Q1, Q2, Q3, Q4, S0, S1, S2, S3, S4) \
  APPLY_EO_SX_4(QE, QO, K4, Q0, Q1, Q2, Q3, Q4, S0, S1, S2, S3, S4)       \
  { const float4 _xa = mtp_load_x4_cached(X + o4, (K4)), _xb = mtp_load_x4_cached(X + o4, (K4) + 1u); \
    (S4) += mtp_sum_f4(_xa + _xb); (Q4) += dot_eo_pair((QE), (QO), _xa, _xb); }

#define APPLY_PAIR_1(W0, W1, K4, A0, A1, A2, A3, A4) \
  { const float4 _xa = mtp_load_x4_cached(X + o0, (K4)), _xb = mtp_load_x4_cached(X + o0, (K4) + 1u); \
    (A0) += dot((W0), _xa) + dot((W1), _xb); }

#define APPLY_PAIR_2(W0, W1, K4, A0, A1, A2, A3, A4) \
  APPLY_PAIR_1(W0, W1, K4, A0, A1, A2, A3, A4)       \
  { const float4 _xa = mtp_load_x4_cached(X + o1, (K4)), _xb = mtp_load_x4_cached(X + o1, (K4) + 1u); \
    (A1) += dot((W0), _xa) + dot((W1), _xb); }

#define APPLY_PAIR_3(W0, W1, K4, A0, A1, A2, A3, A4) \
  APPLY_PAIR_2(W0, W1, K4, A0, A1, A2, A3, A4)       \
  { const float4 _xa = mtp_load_x4_cached(X + o2, (K4)), _xb = mtp_load_x4_cached(X + o2, (K4) + 1u); \
    (A2) += dot((W0), _xa) + dot((W1), _xb); }

#define APPLY_PAIR_4(W0, W1, K4, A0, A1, A2, A3, A4) \
  APPLY_PAIR_3(W0, W1, K4, A0, A1, A2, A3, A4)       \
  { const float4 _xa = mtp_load_x4_cached(X + o3, (K4)), _xb = mtp_load_x4_cached(X + o3, (K4) + 1u); \
    (A3) += dot((W0), _xa) + dot((W1), _xb); }

#define APPLY_PAIR_5(W0, W1, K4, A0, A1, A2, A3, A4) \
  APPLY_PAIR_4(W0, W1, K4, A0, A1, A2, A3, A4)       \
  { const float4 _xa = mtp_load_x4_cached(X + o4, (K4)), _xb = mtp_load_x4_cached(X + o4, (K4) + 1u); \
    (A4) += dot((W0), _xa) + dot((W1), _xb); }

#define APPLY_F4_1(WV, K4, A0, A1, A2, A3, A4) \
  (A0) += dot((WV), mtp_load_x4_cached(X + o0, (K4)));

#define APPLY_F4_2(WV, K4, A0, A1, A2, A3, A4) \
  APPLY_F4_1(WV, K4, A0, A1, A2, A3, A4)       \
  (A1) += dot((WV), mtp_load_x4_cached(X + o1, (K4)));

#define APPLY_F4_3(WV, K4, A0, A1, A2, A3, A4) \
  APPLY_F4_2(WV, K4, A0, A1, A2, A3, A4)       \
  (A2) += dot((WV), mtp_load_x4_cached(X + o2, (K4)));

#define APPLY_F4_4(WV, K4, A0, A1, A2, A3, A4) \
  APPLY_F4_3(WV, K4, A0, A1, A2, A3, A4)       \
  (A3) += dot((WV), mtp_load_x4_cached(X + o3, (K4)));

#define APPLY_F4_5(WV, K4, A0, A1, A2, A3, A4) \
  APPLY_F4_4(WV, K4, A0, A1, A2, A3, A4)       \
  (A4) += dot((WV), mtp_load_x4_cached(X + o4, (K4)));

// --- Dual (Gate + Up) macros: load X ONCE per token, dot with BOTH Gate & Up! ---
#define DUAL_EO_SX_1(GQE, GQO, UQE, UQO, K4, GQ0, GQ1, GQ2, GQ3, GQ4, UQ0, UQ1, UQ2, UQ3, UQ4, S0, S1, S2, S3, S4) \
  { const float4 _xa = mtp_load_x4_cached(X + o0, (K4)), _xb = mtp_load_x4_cached(X + o0, (K4) + 1u); \
    const float4 _xe = (float4)(_xa.x, _xa.z, _xb.x, _xb.z); \
    const float4 _xo = (float4)(_xa.y, _xa.w, _xb.y, _xb.w); \
    (S0) += mtp_sum_f4(_xa + _xb); \
    (GQ0) += dot((GQE), _xe) + dot((GQO), _xo); \
    (UQ0) += dot((UQE), _xe) + dot((UQO), _xo); }

#define DUAL_EO_SX_2(GQE, GQO, UQE, UQO, K4, GQ0, GQ1, GQ2, GQ3, GQ4, UQ0, UQ1, UQ2, UQ3, UQ4, S0, S1, S2, S3, S4) \
  DUAL_EO_SX_1(GQE, GQO, UQE, UQO, K4, GQ0, GQ1, GQ2, GQ3, GQ4, UQ0, UQ1, UQ2, UQ3, UQ4, S0, S1, S2, S3, S4) \
  { const float4 _xa = mtp_load_x4_cached(X + o1, (K4)), _xb = mtp_load_x4_cached(X + o1, (K4) + 1u); \
    const float4 _xe = (float4)(_xa.x, _xa.z, _xb.x, _xb.z); \
    const float4 _xo = (float4)(_xa.y, _xa.w, _xb.y, _xb.w); \
    (S1) += mtp_sum_f4(_xa + _xb); \
    (GQ1) += dot((GQE), _xe) + dot((GQO), _xo); \
    (UQ1) += dot((UQE), _xe) + dot((UQO), _xo); }

#define DUAL_EO_SX_3(GQE, GQO, UQE, UQO, K4, GQ0, GQ1, GQ2, GQ3, GQ4, UQ0, UQ1, UQ2, UQ3, UQ4, S0, S1, S2, S3, S4) \
  DUAL_EO_SX_2(GQE, GQO, UQE, UQO, K4, GQ0, GQ1, GQ2, GQ3, GQ4, UQ0, UQ1, UQ2, UQ3, UQ4, S0, S1, S2, S3, S4) \
  { const float4 _xa = mtp_load_x4_cached(X + o2, (K4)), _xb = mtp_load_x4_cached(X + o2, (K4) + 1u); \
    const float4 _xe = (float4)(_xa.x, _xa.z, _xb.x, _xb.z); \
    const float4 _xo = (float4)(_xa.y, _xa.w, _xb.y, _xb.w); \
    (S2) += mtp_sum_f4(_xa + _xb); \
    (GQ2) += dot((GQE), _xe) + dot((GQO), _xo); \
    (UQ2) += dot((UQE), _xe) + dot((UQO), _xo); }

#define DUAL_EO_SX_4(GQE, GQO, UQE, UQO, K4, GQ0, GQ1, GQ2, GQ3, GQ4, UQ0, UQ1, UQ2, UQ3, UQ4, S0, S1, S2, S3, S4) \
  DUAL_EO_SX_3(GQE, GQO, UQE, UQO, K4, GQ0, GQ1, GQ2, GQ3, GQ4, UQ0, UQ1, UQ2, UQ3, UQ4, S0, S1, S2, S3, S4) \
  { const float4 _xa = mtp_load_x4_cached(X + o3, (K4)), _xb = mtp_load_x4_cached(X + o3, (K4) + 1u); \
    const float4 _xe = (float4)(_xa.x, _xa.z, _xb.x, _xb.z); \
    const float4 _xo = (float4)(_xa.y, _xa.w, _xb.y, _xb.w); \
    (S3) += mtp_sum_f4(_xa + _xb); \
    (GQ3) += dot((GQE), _xe) + dot((GQO), _xo); \
    (UQ3) += dot((UQE), _xe) + dot((UQO), _xo); }

#define DUAL_EO_SX_5(GQE, GQO, UQE, UQO, K4, GQ0, GQ1, GQ2, GQ3, GQ4, UQ0, UQ1, UQ2, UQ3, UQ4, S0, S1, S2, S3, S4) \
  DUAL_EO_SX_4(GQE, GQO, UQE, UQO, K4, GQ0, GQ1, GQ2, GQ3, GQ4, UQ0, UQ1, UQ2, UQ3, UQ4, S0, S1, S2, S3, S4) \
  { const float4 _xa = mtp_load_x4_cached(X + o4, (K4)), _xb = mtp_load_x4_cached(X + o4, (K4) + 1u); \
    const float4 _xe = (float4)(_xa.x, _xa.z, _xb.x, _xb.z); \
    const float4 _xo = (float4)(_xa.y, _xa.w, _xb.y, _xb.w); \
    (S4) += mtp_sum_f4(_xa + _xb); \
    (GQ4) += dot((GQE), _xe) + dot((GQO), _xo); \
    (UQ4) += dot((UQE), _xe) + dot((UQO), _xo); }

#define DUAL_PAIR_1(GW0, GW1, UW0, UW1, K4, G0, G1, G2, G3, G4, U0, U1, U2, U3, U4) \
  { const float4 _xa = mtp_load_x4_cached(X + o0, (K4)), _xb = mtp_load_x4_cached(X + o0, (K4) + 1u); \
    (G0) += dot((GW0), _xa) + dot((GW1), _xb); \
    (U0) += dot((UW0), _xa) + dot((UW1), _xb); }

#define DUAL_PAIR_2(GW0, GW1, UW0, UW1, K4, G0, G1, G2, G3, G4, U0, U1, U2, U3, U4) \
  DUAL_PAIR_1(GW0, GW1, UW0, UW1, K4, G0, G1, G2, G3, G4, U0, U1, U2, U3, U4) \
  { const float4 _xa = mtp_load_x4_cached(X + o1, (K4)), _xb = mtp_load_x4_cached(X + o1, (K4) + 1u); \
    (G1) += dot((GW0), _xa) + dot((GW1), _xb); \
    (U1) += dot((UW0), _xa) + dot((UW1), _xb); }

#define DUAL_PAIR_3(GW0, GW1, UW0, UW1, K4, G0, G1, G2, G3, G4, U0, U1, U2, U3, U4) \
  DUAL_PAIR_2(GW0, GW1, UW0, UW1, K4, G0, G1, G2, G3, G4, U0, U1, U2, U3, U4) \
  { const float4 _xa = mtp_load_x4_cached(X + o2, (K4)), _xb = mtp_load_x4_cached(X + o2, (K4) + 1u); \
    (G2) += dot((GW0), _xa) + dot((GW1), _xb); \
    (U2) += dot((UW0), _xa) + dot((UW1), _xb); }

#define DUAL_PAIR_4(GW0, GW1, UW0, UW1, K4, G0, G1, G2, G3, G4, U0, U1, U2, U3, U4) \
  DUAL_PAIR_3(GW0, GW1, UW0, UW1, K4, G0, G1, G2, G3, G4, U0, U1, U2, U3, U4) \
  { const float4 _xa = mtp_load_x4_cached(X + o3, (K4)), _xb = mtp_load_x4_cached(X + o3, (K4) + 1u); \
    (G3) += dot((GW0), _xa) + dot((GW1), _xb); \
    (U3) += dot((UW0), _xa) + dot((UW1), _xb); }

#define DUAL_PAIR_5(GW0, GW1, UW0, UW1, K4, G0, G1, G2, G3, G4, U0, U1, U2, U3, U4) \
  DUAL_PAIR_4(GW0, GW1, UW0, UW1, K4, G0, G1, G2, G3, G4, U0, U1, U2, U3, U4) \
  { const float4 _xa = mtp_load_x4_cached(X + o4, (K4)), _xb = mtp_load_x4_cached(X + o4, (K4) + 1u); \
    (G4) += dot((GW0), _xa) + dot((GW1), _xb); \
    (U4) += dot((UW0), _xa) + dot((UW1), _xb); }

#define DUAL_F4_1(GW, UW, K4, G0, G1, G2, G3, G4, U0, U1, U2, U3, U4) \
  { const float4 _xv = mtp_load_x4_cached(X + o0, (K4)); (G0) += dot((GW), _xv); (U0) += dot((UW), _xv); }

#define DUAL_F4_2(GW, UW, K4, G0, G1, G2, G3, G4, U0, U1, U2, U3, U4) \
  DUAL_F4_1(GW, UW, K4, G0, G1, G2, G3, G4, U0, U1, U2, U3, U4) \
  { const float4 _xv = mtp_load_x4_cached(X + o1, (K4)); (G1) += dot((GW), _xv); (U1) += dot((UW), _xv); }

#define DUAL_F4_3(GW, UW, K4, G0, G1, G2, G3, G4, U0, U1, U2, U3, U4) \
  DUAL_F4_2(GW, UW, K4, G0, G1, G2, G3, G4, U0, U1, U2, U3, U4) \
  { const float4 _xv = mtp_load_x4_cached(X + o2, (K4)); (G2) += dot((GW), _xv); (U2) += dot((UW), _xv); }

#define DUAL_F4_4(GW, UW, K4, G0, G1, G2, G3, G4, U0, U1, U2, U3, U4) \
  DUAL_F4_3(GW, UW, K4, G0, G1, G2, G3, G4, U0, U1, U2, U3, U4) \
  { const float4 _xv = mtp_load_x4_cached(X + o3, (K4)); (G3) += dot((GW), _xv); (U3) += dot((UW), _xv); }

#define DUAL_F4_5(GW, UW, K4, G0, G1, G2, G3, G4, U0, U1, U2, U3, U4) \
  DUAL_F4_4(GW, UW, K4, G0, G1, G2, G3, G4, U0, U1, U2, U3, U4) \
  { const float4 _xv = mtp_load_x4_cached(X + o4, (K4)); (G4) += dot((GW), _xv); (U4) += dot((UW), _xv); }

// --- Scalar tail helper for non-multiple-of-32 K ---
#define TAIL_SCALAR_STEP(WVAL, K_IDX, Q0, Q1, Q2, Q3, Q4, S0, S1, S2, S3, S4, CNT) \
  do { \
    const float _w = (WVAL); \
    const uint _k = (K_IDX); \
    { const float _x = X[o0 + _k]; (Q0) = fma(_w, _x, (Q0)); (S0) += _x; } \
    if ((CNT) > 1u) { const float _x = X[o1 + _k]; (Q1) = fma(_w, _x, (Q1)); (S1) += _x; } \
    if ((CNT) > 2u) { const float _x = X[o2 + _k]; (Q2) = fma(_w, _x, (Q2)); (S2) += _x; } \
    if ((CNT) > 3u) { const float _x = X[o3 + _k]; (Q3) = fma(_w, _x, (Q3)); (S3) += _x; } \
    if ((CNT) > 4u) { const float _x = X[o4 + _k]; (Q4) = fma(_w, _x, (Q4)); (S4) += _x; } \
  } while (0)

#define TAIL_SCALAR_NOSX(WVAL, K_IDX, A0, A1, A2, A3, A4, CNT) \
  do { \
    const float _w = (WVAL); \
    const uint _k = (K_IDX); \
    (A0) = fma(_w, X[o0 + _k], (A0)); \
    if ((CNT) > 1u) (A1) = fma(_w, X[o1 + _k], (A1)); \
    if ((CNT) > 2u) (A2) = fma(_w, X[o2 + _k], (A2)); \
    if ((CNT) > 3u) (A3) = fma(_w, X[o3 + _k], (A3)); \
    if ((CNT) > 4u) (A4) = fma(_w, X[o4 + _k], (A4)); \
  } while (0)

// ============================================================================
// 6a. W4_XE Multi-Token SG=8 Range (block_read4, 2-op SWAR dequant ONCE!)
// ============================================================================
#define MTP_UNROLL_1 _Pragma("unroll 2")
#define MTP_UNROLL_2 _Pragma("unroll 2")
#define MTP_UNROLL_3 _Pragma("unroll 1")
#define MTP_UNROLL_4 _Pragma("unroll 1")
#define MTP_UNROLL_5 _Pragma("unroll 1")

#define DEFINE_MTP_W4_BM(BM) \
inline void mtp_w4_m##BM(__global const uchar* __restrict__ W, \
                         __global const float* __restrict__ X, \
                         uint o0, uint o1, uint o2, uint o3, uint o4, \
                         uint nb_cnt, uint nb, uint lane, \
                         uint K, uint gs_shift, uint has_zp, \
                         uint kb_lo, uint kb_hi, \
                         float* a0, float* a1, float* a2, float* a3, float* a4) { \
  (void)o1; (void)o2; (void)o3; (void)o4; \
  const uint gs = 32u << gs_shift; \
  const uint k_pad = (K + gs - 1u) & ~(gs - 1u); \
  const uint kb32 = k_pad >> 5; \
  const uint num_kg = kb32 >> gs_shift; \
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul; \
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)num_kg * 16ul; \
  __global const uint* p1_nb = (__global const uint*)W + ((ulong)nb * (ulong)kb32) * 32ul; \
  __global const ushort* p2_nb = (__global const ushort*)(W + p1_bytes) + ((ulong)nb * (ulong)num_kg) * 8ul + lane; \
  __global const ushort* p3_nb = (__global const ushort*)(W + p1_bytes + p2_bytes) + ((ulong)nb * (ulong)num_kg) * 8ul + lane; \
  const uint full_kb32 = K >> 5; \
  const uint kb_fast_end = min(kb_hi, full_kb32); \
  float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f, r4 = 0.0f; \
  if (!has_zp) { \
    MTP_UNROLL_##BM \
    for (uint kb = kb_lo; kb < kb_fast_end; ++kb) { \
      const float sc = u16_to_f32(p2_nb[(kb >> gs_shift) * 8u]); \
      const uint4 w = intel_sub_group_block_read4(p1_nb + kb * 32u); \
      const uint k4 = kb << 3; \
      float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f, q4 = 0.0f; \
      float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f; \
      float4 qe, qo; \
      unpack_nib8_u4(w.s0, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4 + 0u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
      unpack_nib8_u4(w.s1, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4 + 2u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
      unpack_nib8_u4(w.s2, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4 + 4u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
      unpack_nib8_u4(w.s3, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4 + 6u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
      r0 = fma(sc, fma(-8.0f, s0, q0), r0); \
      if ((BM) > 1) r1 = fma(sc, fma(-8.0f, s1, q1), r1); \
      if ((BM) > 2) r2 = fma(sc, fma(-8.0f, s2, q2), r2); \
      if ((BM) > 3) r3 = fma(sc, fma(-8.0f, s3, q3), r3); \
      if ((BM) > 4) r4 = fma(sc, fma(-8.0f, s4, q4), r4); \
    } \
  } else { \
    for (uint kb = kb_lo; kb < kb_fast_end; ++kb) { \
      const uint kg8 = (kb >> gs_shift) * 8u; \
      const float sc = u16_to_f32(p2_nb[kg8]); \
      const float zp = u16_to_f32(p3_nb[kg8]); \
      const uint4 w = intel_sub_group_block_read4(p1_nb + kb * 32u); \
      const uint k4 = kb << 3; \
      float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f, q4 = 0.0f; \
      float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f; \
      float4 qe, qo; \
      unpack_nib8_u4(w.s0, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4 + 0u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
      unpack_nib8_u4(w.s1, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4 + 2u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
      unpack_nib8_u4(w.s2, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4 + 4u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
      unpack_nib8_u4(w.s3, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4 + 6u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
      r0 = fma(sc, q0, fma(-zp, s0, r0)); \
      if ((BM) > 1) r1 = fma(sc, q1, fma(-zp, s1, r1)); \
      if ((BM) > 2) r2 = fma(sc, q2, fma(-zp, s2, r2)); \
      if ((BM) > 3) r3 = fma(sc, q3, fma(-zp, s3, r3)); \
      if ((BM) > 4) r4 = fma(sc, q4, fma(-zp, s4, r4)); \
    } \
  } \
  if (kb_hi > full_kb32 && full_kb32 >= kb_lo) { \
    const uint kb = full_kb32; \
    const uint kg8 = (kb >> gs_shift) * 8u; \
    const float sc = u16_to_f32(p2_nb[kg8]); \
    const float zp = has_zp ? u16_to_f32(p3_nb[kg8]) : 0.0f; \
    const uint4 w = intel_sub_group_block_read4(p1_nb + kb * 32u); \
    const uint wa[4] = {w.s0, w.s1, w.s2, w.s3}; \
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f, q4 = 0.0f; \
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f; \
    for (uint u = 0u; u < 4u; ++u) { \
      const uint k0 = kb * 32u + u * 8u; \
      const uint wu = wa[u]; \
      for (uint nib = 0u; nib < 8u; ++nib) { \
        if (k0 + nib < K) { \
          TAIL_SCALAR_STEP((float)((wu >> (nib * 4u)) & 0xFu), k0 + nib, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4, (uint)(BM)); \
        } \
      } \
    } \
    if (has_zp) { \
      r0 = fma(sc, q0, fma(-zp, s0, r0)); \
      if ((BM) > 1) r1 = fma(sc, q1, fma(-zp, s1, r1)); \
      if ((BM) > 2) r2 = fma(sc, q2, fma(-zp, s2, r2)); \
      if ((BM) > 3) r3 = fma(sc, q3, fma(-zp, s3, r3)); \
      if ((BM) > 4) r4 = fma(sc, q4, fma(-zp, s4, r4)); \
    } else { \
      r0 = fma(sc, fma(-8.0f, s0, q0), r0); \
      if ((BM) > 1) r1 = fma(sc, fma(-8.0f, s1, q1), r1); \
      if ((BM) > 2) r2 = fma(sc, fma(-8.0f, s2, q2), r2); \
      if ((BM) > 3) r3 = fma(sc, fma(-8.0f, s3, q3), r3); \
      if ((BM) > 4) r4 = fma(sc, fma(-8.0f, s4, q4), r4); \
    } \
  } \
  *a0 = r0; *a1 = r1; *a2 = r2; *a3 = r3; *a4 = r4; \
}

DEFINE_MTP_W4_BM(1)
DEFINE_MTP_W4_BM(2)
DEFINE_MTP_W4_BM(3)
DEFINE_MTP_W4_BM(4)
DEFINE_MTP_W4_BM(5)

// ============================================================================
// 6b. W8_XE / Q8_0_XE Multi-Token SG=8 Range (256B block_read8!)
// ============================================================================
#define DEFINE_MTP_W8_BM(BM) \
inline void mtp_w8_m##BM(__global const uchar* __restrict__ W, \
                         __global const float* __restrict__ X, \
                         uint o0, uint o1, uint o2, uint o3, uint o4, \
                         uint nb_cnt, uint nb, uint lane, \
                         uint K, uint gs_shift, \
                         uint kb_lo, uint kb_hi, \
                         float* a0, float* a1, float* a2, float* a3, float* a4) { \
  (void)o1; (void)o2; (void)o3; (void)o4; \
  const uint gs = 32u << gs_shift; \
  const uint k_pad = (K + gs - 1u) & ~(gs - 1u); \
  const uint kb32 = k_pad >> 5; \
  const uint num_kg = kb32 >> gs_shift; \
  __global const uint* p1_nb = (__global const uint*)W + ((ulong)nb * (ulong)kb32) * 64ul; \
  __global const ushort* p2_nb = (__global const ushort*)(W + (ulong)nb_cnt * (ulong)kb32 * 256ul) + ((ulong)nb * (ulong)num_kg) * 8ul + lane; \
  const uint full_kb32 = K >> 5; \
  const uint kb_fast_end = min(kb_hi, full_kb32); \
  float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f, r4 = 0.0f; \
  for (uint kb = kb_lo; kb < kb_fast_end; ++kb) { \
    const float sc = u16_to_f32(p2_nb[(kb >> gs_shift) * 8u]); \
    const uint8 w = intel_sub_group_block_read8(p1_nb + kb * 64u); \
    const uint k4 = kb << 3; \
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4 = 0.0f; \
    { const float4 q = convert_float4(as_char4(w.s0)); APPLY_F4_##BM(q, k4 + 0u, b0, b1, b2, b3, b4); } \
    { const float4 q = convert_float4(as_char4(w.s1)); APPLY_F4_##BM(q, k4 + 1u, b0, b1, b2, b3, b4); } \
    { const float4 q = convert_float4(as_char4(w.s2)); APPLY_F4_##BM(q, k4 + 2u, b0, b1, b2, b3, b4); } \
    { const float4 q = convert_float4(as_char4(w.s3)); APPLY_F4_##BM(q, k4 + 3u, b0, b1, b2, b3, b4); } \
    { const float4 q = convert_float4(as_char4(w.s4)); APPLY_F4_##BM(q, k4 + 4u, b0, b1, b2, b3, b4); } \
    { const float4 q = convert_float4(as_char4(w.s5)); APPLY_F4_##BM(q, k4 + 5u, b0, b1, b2, b3, b4); } \
    { const float4 q = convert_float4(as_char4(w.s6)); APPLY_F4_##BM(q, k4 + 6u, b0, b1, b2, b3, b4); } \
    { const float4 q = convert_float4(as_char4(w.s7)); APPLY_F4_##BM(q, k4 + 7u, b0, b1, b2, b3, b4); } \
    r0 = fma(sc, b0, r0); \
    if ((BM) > 1) r1 = fma(sc, b1, r1); \
    if ((BM) > 2) r2 = fma(sc, b2, r2); \
    if ((BM) > 3) r3 = fma(sc, b3, r3); \
    if ((BM) > 4) r4 = fma(sc, b4, r4); \
  } \
  if (kb_hi > full_kb32 && full_kb32 >= kb_lo) { \
    const uint kb = full_kb32; \
    const float sc = u16_to_f32(p2_nb[(kb >> gs_shift) * 8u]); \
    const uint8 w = intel_sub_group_block_read8(p1_nb + kb * 64u); \
    const uint wa[8] = {w.s0, w.s1, w.s2, w.s3, w.s4, w.s5, w.s6, w.s7}; \
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4 = 0.0f; \
    for (uint u = 0u; u < 8u; ++u) { \
      const uint k0 = kb * 32u + u * 4u; \
      const uint wu = wa[u]; \
      for (uint b = 0u; b < 4u; ++b) { \
        if (k0 + b < K) { \
          TAIL_SCALAR_NOSX((float)(char)((wu >> (b * 8u)) & 0xFFu), k0 + b, b0, b1, b2, b3, b4, (uint)(BM)); \
        } \
      } \
    } \
    r0 = fma(sc, b0, r0); \
    if ((BM) > 1) r1 = fma(sc, b1, r1); \
    if ((BM) > 2) r2 = fma(sc, b2, r2); \
    if ((BM) > 3) r3 = fma(sc, b3, r3); \
    if ((BM) > 4) r4 = fma(sc, b4, r4); \
  } \
  *a0 = r0; *a1 = r1; *a2 = r2; *a3 = r3; *a4 = r4; \
}

DEFINE_MTP_W8_BM(1)
DEFINE_MTP_W8_BM(2)
DEFINE_MTP_W8_BM(3)
DEFINE_MTP_W8_BM(4)
DEFINE_MTP_W8_BM(5)

// ============================================================================
// 6c. IQ4_XS_XE Multi-Token SG=8 Range (block_read4 + reg LUT ONCE!)
// ============================================================================
#define DEFINE_MTP_IQ4_BM(BM) \
inline void mtp_iq4_m##BM(__global const uchar* __restrict__ W, \
                          __global const float* __restrict__ X, \
                          uint o0, uint o1, uint o2, uint o3, uint o4, \
                          uint nb_cnt, uint nb, uint lane, \
                          uint K, uint kb_lo, uint kb_hi, \
                          float* a0, float* a1, float* a2, float* a3, float* a4) { \
  (void)o1; (void)o2; (void)o3; (void)o4; \
  const uint k_pad = (K + 255u) & ~255u; \
  const uint kb32 = k_pad >> 5; \
  const uint kb256 = k_pad >> 8; \
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul; \
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)kb32 * 8ul; \
  __global const uint* p1_nb = (__global const uint*)W + ((ulong)nb * (ulong)kb32) * 32ul; \
  __global const char* p2_nb = (__global const char*)(W + p1_bytes) + ((ulong)nb * (ulong)kb32) * 8ul + lane; \
  __global const ushort* p3_nb = (__global const ushort*)(W + p1_bytes + p2_bytes) + ((ulong)nb * (ulong)kb256) * 8ul + lane; \
  const uint full_kb32 = K >> 5; \
  const uint kb_fast_end = min(kb_hi, full_kb32); \
  float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f, r4 = 0.0f; \
  uint cur_sb = 0xFFFFFFFFu; \
  float d = 0.0f; \
  for (uint kb = kb_lo; kb < kb_fast_end; ++kb) { \
    const uint sb = kb >> 3; \
    if (sb != cur_sb) { cur_sb = sb; d = u16_to_f32(p3_nb[sb * 8u]); } \
    const float dl = d * (float)p2_nb[kb * 8u]; \
    const uint4 w = intel_sub_group_block_read4(p1_nb + kb * 32u); \
    const uint k4 = kb << 3; \
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4 = 0.0f; \
    float4 q0, q1; \
    unpack_iq4_8(w.s0, &q0, &q1); APPLY_PAIR_##BM(q0, q1, k4 + 0u, b0, b1, b2, b3, b4); \
    unpack_iq4_8(w.s1, &q0, &q1); APPLY_PAIR_##BM(q0, q1, k4 + 2u, b0, b1, b2, b3, b4); \
    unpack_iq4_8(w.s2, &q0, &q1); APPLY_PAIR_##BM(q0, q1, k4 + 4u, b0, b1, b2, b3, b4); \
    unpack_iq4_8(w.s3, &q0, &q1); APPLY_PAIR_##BM(q0, q1, k4 + 6u, b0, b1, b2, b3, b4); \
    r0 = fma(dl, b0, r0); \
    if ((BM) > 1) r1 = fma(dl, b1, r1); \
    if ((BM) > 2) r2 = fma(dl, b2, r2); \
    if ((BM) > 3) r3 = fma(dl, b3, r3); \
    if ((BM) > 4) r4 = fma(dl, b4, r4); \
  } \
  if (kb_hi > full_kb32 && full_kb32 >= kb_lo) { \
    const uint kbt = full_kb32; \
    const float dl = u16_to_f32(p3_nb[(kbt >> 3) * 8u]) * (float)p2_nb[kbt * 8u]; \
    const uint4 w = intel_sub_group_block_read4(p1_nb + kbt * 32u); \
    const uint wa[4] = {w.s0, w.s1, w.s2, w.s3}; \
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4 = 0.0f; \
    for (uint u = 0u; u < 4u; ++u) { \
      const uint k0 = kbt * 32u + u * 8u; \
      const uint wu = wa[u]; \
      for (uint nib = 0u; nib < 8u; ++nib) { \
        if (k0 + nib < K) { \
          TAIL_SCALAR_NOSX(mtp_iq4_lookup_reg((wu >> (nib * 4u)) & 0xFu), k0 + nib, b0, b1, b2, b3, b4, (uint)(BM)); \
        } \
      } \
    } \
    r0 = fma(dl, b0, r0); \
    if ((BM) > 1) r1 = fma(dl, b1, r1); \
    if ((BM) > 2) r2 = fma(dl, b2, r2); \
    if ((BM) > 3) r3 = fma(dl, b3, r3); \
    if ((BM) > 4) r4 = fma(dl, b4, r4); \
  } \
  *a0 = r0; *a1 = r1; *a2 = r2; *a3 = r3; *a4 = r4; \
}

DEFINE_MTP_IQ4_BM(1)
DEFINE_MTP_IQ4_BM(2)
DEFINE_MTP_IQ4_BM(3)
DEFINE_MTP_IQ4_BM(4)
DEFINE_MTP_IQ4_BM(5)

// ============================================================================
// 6d. Q4_K_XE Multi-Token SG=8 Range (block_read4, dequant ONCE!)
// ============================================================================
#define DEFINE_MTP_Q4K_BM(BM) \
inline void mtp_q4k_m##BM(__global const uchar* __restrict__ W, \
                          __global const float* __restrict__ X, \
                          uint o0, uint o1, uint o2, uint o3, uint o4, \
                          uint nb_cnt, uint nb, uint lane, \
                          uint K, uint kb_lo, uint kb_hi, \
                          float* a0, float* a1, float* a2, float* a3, float* a4) { \
  (void)o1; (void)o2; (void)o3; (void)o4; \
  const uint k_pad = (K + 255u) & ~255u; \
  const uint kb32 = k_pad >> 5; \
  const uint kb256 = k_pad >> 8; \
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul; \
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)kb32 * 16ul; \
  __global const uint* p1_nb = (__global const uint*)W + ((ulong)nb * (ulong)kb32) * 32ul; \
  __global const ushort* p2_nb = (__global const ushort*)(W + p1_bytes) + ((ulong)nb * (ulong)kb32) * 8ul + lane; \
  __global const uint* p3_nb = (__global const uint*)(W + p1_bytes + p2_bytes) + ((ulong)nb * (ulong)kb256) * 8ul + lane; \
  const uint full_kb32 = K >> 5; \
  const uint kb_fast_end = min(kb_hi, full_kb32); \
  float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f, r4 = 0.0f; \
  uint cur_sb = 0xFFFFFFFFu; \
  float d = 0.0f, dmin = 0.0f; \
  for (uint kb = kb_lo; kb < kb_fast_end; ++kb) { \
    const uint sb = kb >> 3; \
    if (sb != cur_sb) { \
      cur_sb = sb; \
      const uint dd = p3_nb[sb * 8u]; \
      d = u16_to_f32((ushort)(dd & 0xFFFFu)); \
      dmin = u16_to_f32((ushort)(dd >> 16)); \
    } \
    const ushort scm = p2_nb[kb * 8u]; \
    const float ds = d * (float)(scm & 0xFFu); \
    const float dm = dmin * (float)(scm >> 8); \
    const uint4 w = intel_sub_group_block_read4(p1_nb + kb * 32u); \
    const uint k4 = kb << 3; \
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f, q4 = 0.0f; \
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f; \
    float4 qe, qo; \
    unpack_nib8_u4(w.s0, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4 + 0u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
    unpack_nib8_u4(w.s1, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4 + 2u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
    unpack_nib8_u4(w.s2, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4 + 4u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
    unpack_nib8_u4(w.s3, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4 + 6u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
    r0 = fma(ds, q0, fma(-dm, s0, r0)); \
    if ((BM) > 1) r1 = fma(ds, q1, fma(-dm, s1, r1)); \
    if ((BM) > 2) r2 = fma(ds, q2, fma(-dm, s2, r2)); \
    if ((BM) > 3) r3 = fma(ds, q3, fma(-dm, s3, r3)); \
    if ((BM) > 4) r4 = fma(ds, q4, fma(-dm, s4, r4)); \
  } \
  if (kb_hi > full_kb32 && full_kb32 >= kb_lo) { \
    const uint kbt = full_kb32; \
    const uint dd = p3_nb[(kbt >> 3) * 8u]; \
    const float d_t = u16_to_f32((ushort)(dd & 0xFFFFu)); \
    const float dmin_t = u16_to_f32((ushort)(dd >> 16)); \
    const ushort scm = p2_nb[kbt * 8u]; \
    const float ds = d_t * (float)(scm & 0xFFu); \
    const float dm = dmin_t * (float)(scm >> 8); \
    const uint4 w = intel_sub_group_block_read4(p1_nb + kbt * 32u); \
    const uint wa[4] = {w.s0, w.s1, w.s2, w.s3}; \
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f, q4 = 0.0f; \
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f; \
    for (uint u = 0u; u < 4u; ++u) { \
      const uint k0 = kbt * 32u + u * 8u; \
      const uint wu = wa[u]; \
      for (uint nib = 0u; nib < 8u; ++nib) { \
        if (k0 + nib < K) { \
          TAIL_SCALAR_STEP((float)((wu >> (nib * 4u)) & 0xFu), k0 + nib, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4, (uint)(BM)); \
        } \
      } \
    } \
    r0 = fma(ds, q0, fma(-dm, s0, r0)); \
    if ((BM) > 1) r1 = fma(ds, q1, fma(-dm, s1, r1)); \
    if ((BM) > 2) r2 = fma(ds, q2, fma(-dm, s2, r2)); \
    if ((BM) > 3) r3 = fma(ds, q3, fma(-dm, s3, r3)); \
    if ((BM) > 4) r4 = fma(ds, q4, fma(-dm, s4, r4)); \
  } \
  *a0 = r0; *a1 = r1; *a2 = r2; *a3 = r3; *a4 = r4; \
}

DEFINE_MTP_Q4K_BM(1)
DEFINE_MTP_Q4K_BM(2)
DEFINE_MTP_Q4K_BM(3)
DEFINE_MTP_Q4K_BM(4)
DEFINE_MTP_Q4K_BM(5)

// ============================================================================
// 6e. Q5_K_XE Multi-Token SG=8 Range (block_read4 + block_read, dequant ONCE!)
// ============================================================================
#define DEFINE_MTP_Q5K_BM(BM) \
inline void mtp_q5k_m##BM(__global const uchar* __restrict__ W, \
                          __global const float* __restrict__ X, \
                          uint o0, uint o1, uint o2, uint o3, uint o4, \
                          uint nb_cnt, uint nb, uint lane, \
                          uint K, uint kb_lo, uint kb_hi, \
                          float* a0, float* a1, float* a2, float* a3, float* a4) { \
  (void)o1; (void)o2; (void)o3; (void)o4; \
  const uint k_pad = (K + 255u) & ~255u; \
  const uint kb32 = k_pad >> 5; \
  const uint kb256 = k_pad >> 8; \
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul; \
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)kb32 * 32ul; \
  const ulong p3_bytes = (ulong)nb_cnt * (ulong)kb32 * 16ul; \
  __global const uint* p1_nb = (__global const uint*)W + ((ulong)nb * (ulong)kb32) * 32ul; \
  __global const uint* p2_nb = (__global const uint*)(W + p1_bytes) + ((ulong)nb * (ulong)kb32) * 8ul; \
  __global const ushort* p3_nb = (__global const ushort*)(W + p1_bytes + p2_bytes) + ((ulong)nb * (ulong)kb32) * 8ul + lane; \
  __global const uint* p4_nb = (__global const uint*)(W + p1_bytes + p2_bytes + p3_bytes) + ((ulong)nb * (ulong)kb256) * 8ul + lane; \
  const uint full_kb32 = K >> 5; \
  const uint kb_fast_end = min(kb_hi, full_kb32); \
  float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f, r4 = 0.0f; \
  uint cur_sb = 0xFFFFFFFFu; \
  float d = 0.0f, dmin = 0.0f; \
  for (uint kb = kb_lo; kb < kb_fast_end; ++kb) { \
    const uint sb = kb >> 3; \
    if (sb != cur_sb) { \
      cur_sb = sb; \
      const uint dd = p4_nb[sb * 8u]; \
      d = u16_to_f32((ushort)(dd & 0xFFFFu)); \
      dmin = u16_to_f32((ushort)(dd >> 16)); \
    } \
    const ushort scm = p3_nb[kb * 8u]; \
    const float ds = d * (float)(scm & 0xFFu); \
    const float dm = dmin * (float)(scm >> 8); \
    const uint4 w = intel_sub_group_block_read4(p1_nb + kb * 32u); \
    const uint hi_w = intel_sub_group_block_read(p2_nb + kb * 8u); \
    const uint k4 = kb << 3; \
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f, q4 = 0.0f; \
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f; \
    float4 qe, qo; \
    unpack_q5_8(w.s0, hi_w & 0xFFu, &qe, &qo);         APPLY_EO_SX_##BM(qe, qo, k4 + 0u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
    unpack_q5_8(w.s1, (hi_w >> 8) & 0xFFu, &qe, &qo);  APPLY_EO_SX_##BM(qe, qo, k4 + 2u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
    unpack_q5_8(w.s2, (hi_w >> 16) & 0xFFu, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4 + 4u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
    unpack_q5_8(w.s3, hi_w >> 24, &qe, &qo);           APPLY_EO_SX_##BM(qe, qo, k4 + 6u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
    r0 = fma(ds, q0, fma(-dm, s0, r0)); \
    if ((BM) > 1) r1 = fma(ds, q1, fma(-dm, s1, r1)); \
    if ((BM) > 2) r2 = fma(ds, q2, fma(-dm, s2, r2)); \
    if ((BM) > 3) r3 = fma(ds, q3, fma(-dm, s3, r3)); \
    if ((BM) > 4) r4 = fma(ds, q4, fma(-dm, s4, r4)); \
  } \
  if (kb_hi > full_kb32 && full_kb32 >= kb_lo) { \
    const uint kbt = full_kb32; \
    const uint dd = p4_nb[(kbt >> 3) * 8u]; \
    const float d_t = u16_to_f32((ushort)(dd & 0xFFFFu)); \
    const float dmin_t = u16_to_f32((ushort)(dd >> 16)); \
    const ushort scm = p3_nb[kbt * 8u]; \
    const float ds = d_t * (float)(scm & 0xFFu); \
    const float dm = dmin_t * (float)(scm >> 8); \
    const uint4 w = intel_sub_group_block_read4(p1_nb + kbt * 32u); \
    const uint hi_w = intel_sub_group_block_read(p2_nb + kbt * 8u); \
    const uint wa[4] = {w.s0, w.s1, w.s2, w.s3}; \
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f, q4 = 0.0f; \
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f; \
    for (uint u = 0u; u < 4u; ++u) { \
      const uint k0 = kbt * 32u + u * 8u; \
      const uint wu = wa[u]; \
      const uint hb = (hi_w >> (u * 8u)) & 0xFFu; \
      for (uint nib = 0u; nib < 8u; ++nib) { \
        if (k0 + nib < K) { \
          const uint q = ((wu >> (nib * 4u)) & 0xFu) | (((hb >> nib) & 1u) << 4); \
          TAIL_SCALAR_STEP((float)q, k0 + nib, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4, (uint)(BM)); \
        } \
      } \
    } \
    r0 = fma(ds, q0, fma(-dm, s0, r0)); \
    if ((BM) > 1) r1 = fma(ds, q1, fma(-dm, s1, r1)); \
    if ((BM) > 2) r2 = fma(ds, q2, fma(-dm, s2, r2)); \
    if ((BM) > 3) r3 = fma(ds, q3, fma(-dm, s3, r3)); \
    if ((BM) > 4) r4 = fma(ds, q4, fma(-dm, s4, r4)); \
  } \
  *a0 = r0; *a1 = r1; *a2 = r2; *a3 = r3; *a4 = r4; \
}

DEFINE_MTP_Q5K_BM(1)
DEFINE_MTP_Q5K_BM(2)
DEFINE_MTP_Q5K_BM(3)
DEFINE_MTP_Q5K_BM(4)
DEFINE_MTP_Q5K_BM(5)

// ============================================================================
// 6f. Q6_K_XE Multi-Token SG=8 Range (block_read4 + block_read2, low GRF!)
// ============================================================================
#define DEFINE_MTP_Q6K_BM(BM) \
inline void mtp_q6k_m##BM(__global const uchar* __restrict__ W, \
                          __global const float* __restrict__ X, \
                          uint o0, uint o1, uint o2, uint o3, uint o4, \
                          uint nb_cnt, uint nb, uint lane, \
                          uint K, uint kb_lo, uint kb_hi, \
                          float* a0, float* a1, float* a2, float* a3, float* a4) { \
  (void)o1; (void)o2; (void)o3; (void)o4; \
  const uint k_pad = (K + 255u) & ~255u; \
  const uint kb32 = k_pad >> 5; \
  const uint kb16 = k_pad >> 4; \
  const uint kb256 = k_pad >> 8; \
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul; \
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)kb32 * 64ul; \
  const ulong p3_bytes = (ulong)nb_cnt * (ulong)kb16 * 8ul; \
  __global const uint* p1_nb = (__global const uint*)W + ((ulong)nb * (ulong)kb32) * 32ul; \
  __global const uint* p2_nb = (__global const uint*)(W + p1_bytes) + ((ulong)nb * (ulong)kb32) * 16ul; \
  __global const char* p3_nb = (__global const char*)(W + p1_bytes + p2_bytes) + ((ulong)nb * (ulong)kb16) * 8ul + lane; \
  __global const ushort* p4_nb = (__global const ushort*)(W + p1_bytes + p2_bytes + p3_bytes) + ((ulong)nb * (ulong)kb256) * 8ul + lane; \
  const uint full_kb32 = K >> 5; \
  const uint kb_fast_end = min(kb_hi, full_kb32); \
  float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f, r4 = 0.0f; \
  uint cur_sb = 0xFFFFFFFFu; \
  float d = 0.0f; \
  for (uint kb = kb_lo; kb < kb_fast_end; ++kb) { \
    const uint sb = kb >> 3; \
    if (sb != cur_sb) { cur_sb = sb; d = u16_to_f32(p4_nb[sb * 8u]); } \
    const float dsc0 = d * (float)p3_nb[(kb * 2u) * 8u]; \
    const float dsc1 = d * (float)p3_nb[(kb * 2u + 1u) * 8u]; \
    const uint4 w = intel_sub_group_block_read4(p1_nb + kb * 32u); \
    const uint2 c = intel_sub_group_block_read2(p2_nb + kb * 16u); \
    const uint k4 = kb << 3; \
    float4 qe, qo; \
    { \
      float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f, q4 = 0.0f; \
      float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f; \
      unpack_q6_8(w.s0, c.s0 & 0xFFFFu, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4 + 0u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
      unpack_q6_8(w.s1, c.s0 >> 16,     &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4 + 2u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
      r0 = fma(dsc0, fma(-32.0f, s0, q0), r0); \
      if ((BM) > 1) r1 = fma(dsc0, fma(-32.0f, s1, q1), r1); \
      if ((BM) > 2) r2 = fma(dsc0, fma(-32.0f, s2, q2), r2); \
      if ((BM) > 3) r3 = fma(dsc0, fma(-32.0f, s3, q3), r3); \
      if ((BM) > 4) r4 = fma(dsc0, fma(-32.0f, s4, q4), r4); \
    } \
    { \
      float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f, q4 = 0.0f; \
      float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f; \
      unpack_q6_8(w.s2, c.s1 & 0xFFFFu, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4 + 4u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
      unpack_q6_8(w.s3, c.s1 >> 16,     &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4 + 6u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
      r0 = fma(dsc1, fma(-32.0f, s0, q0), r0); \
      if ((BM) > 1) r1 = fma(dsc1, fma(-32.0f, s1, q1), r1); \
      if ((BM) > 2) r2 = fma(dsc1, fma(-32.0f, s2, q2), r2); \
      if ((BM) > 3) r3 = fma(dsc1, fma(-32.0f, s3, q3), r3); \
      if ((BM) > 4) r4 = fma(dsc1, fma(-32.0f, s4, q4), r4); \
    } \
  } \
  if (kb_hi > full_kb32 && full_kb32 >= kb_lo) { \
    const uint kbt = full_kb32; \
    const float d_t = u16_to_f32(p4_nb[(kbt >> 3) * 8u]); \
    const float dsc0 = d_t * (float)p3_nb[(kbt * 2u) * 8u]; \
    const float dsc1 = d_t * (float)p3_nb[(kbt * 2u + 1u) * 8u]; \
    const uint4 w = intel_sub_group_block_read4(p1_nb + kbt * 32u); \
    const uint2 c = intel_sub_group_block_read2(p2_nb + kbt * 16u); \
    const uint wa[4] = {w.s0, w.s1, w.s2, w.s3}; \
    float p0_0 = 0.0f, p0_1 = 0.0f, p0_2 = 0.0f, p0_3 = 0.0f, p0_4 = 0.0f; \
    float p1_0 = 0.0f, p1_1 = 0.0f, p1_2 = 0.0f, p1_3 = 0.0f, p1_4 = 0.0f; \
    for (uint u = 0u; u < 4u; ++u) { \
      const uint cw = (u < 2u) ? c.s0 : c.s1; \
      const uint c_base = (u & 1u) * 8u; \
      const uint k0 = kbt * 32u + u * 8u; \
      const uint wu = wa[u]; \
      for (uint nib = 0u; nib < 8u; ++nib) { \
        if (k0 + nib < K) { \
          const uint lo = (wu >> (nib * 4u)) & 0xFu; \
          const uint hi = (cw >> ((c_base + nib) * 2u)) & 3u; \
          const float q = (float)((int)(lo | (hi << 4)) - 32); \
          if (u < 2u) { TAIL_SCALAR_NOSX(q, k0 + nib, p0_0, p0_1, p0_2, p0_3, p0_4, (uint)(BM)); } \
          else        { TAIL_SCALAR_NOSX(q, k0 + nib, p1_0, p1_1, p1_2, p1_3, p1_4, (uint)(BM)); } \
        } \
      } \
    } \
    r0 = fma(dsc0, p0_0, fma(dsc1, p1_0, r0)); \
    if ((BM) > 1) r1 = fma(dsc0, p0_1, fma(dsc1, p1_1, r1)); \
    if ((BM) > 2) r2 = fma(dsc0, p0_2, fma(dsc1, p1_2, r2)); \
    if ((BM) > 3) r3 = fma(dsc0, p0_3, fma(dsc1, p1_3, r3)); \
    if ((BM) > 4) r4 = fma(dsc0, p0_4, fma(dsc1, p1_4, r4)); \
  } \
  *a0 = r0; *a1 = r1; *a2 = r2; *a3 = r3; *a4 = r4; \
}

DEFINE_MTP_Q6K_BM(1)
DEFINE_MTP_Q6K_BM(2)
DEFINE_MTP_Q6K_BM(3)
DEFINE_MTP_Q6K_BM(4)
DEFINE_MTP_Q6K_BM(5)

// ============================================================================
// 6g. FP16_XE Multi-Token SG=8 Range (256B block_read8!)
// ============================================================================
#define DEFINE_MTP_FP16_BM(BM) \
inline void mtp_fp16_m##BM(__global const uchar* __restrict__ W, \
                           __global const float* __restrict__ X, \
                           uint o0, uint o1, uint o2, uint o3, uint o4, \
                           uint nb, uint K, uint kb16_lo, uint kb16_hi, \
                           float* a0, float* a1, float* a2, float* a3, float* a4) { \
  (void)o1; (void)o2; (void)o3; (void)o4; \
  const uint kb16 = ((K + 15u) & ~15u) >> 4; \
  __global const uint* p1_nb = (__global const uint*)W + ((ulong)nb * (ulong)kb16) * 64ul; \
  const uint full_kb16 = K >> 4; \
  const uint kb_fast_end = min(kb16_hi, full_kb16); \
  float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f, r4 = 0.0f; \
  for (uint kb = kb16_lo; kb < kb_fast_end; ++kb) { \
    const uint8 w = intel_sub_group_block_read8(p1_nb + kb * 64u); \
    const uint k4 = kb << 2; \
    { const float4 f = (float4)(convert_float2(as_half2(w.s0)), convert_float2(as_half2(w.s1))); APPLY_F4_##BM(f, k4 + 0u, r0, r1, r2, r3, r4); } \
    { const float4 f = (float4)(convert_float2(as_half2(w.s2)), convert_float2(as_half2(w.s3))); APPLY_F4_##BM(f, k4 + 1u, r0, r1, r2, r3, r4); } \
    { const float4 f = (float4)(convert_float2(as_half2(w.s4)), convert_float2(as_half2(w.s5))); APPLY_F4_##BM(f, k4 + 2u, r0, r1, r2, r3, r4); } \
    { const float4 f = (float4)(convert_float2(as_half2(w.s6)), convert_float2(as_half2(w.s7))); APPLY_F4_##BM(f, k4 + 3u, r0, r1, r2, r3, r4); } \
  } \
  if (kb16_hi > full_kb16 && full_kb16 >= kb16_lo) { \
    const uint kb = full_kb16; \
    const uint8 w = intel_sub_group_block_read8(p1_nb + kb * 64u); \
    const uint wa[8] = {w.s0, w.s1, w.s2, w.s3, w.s4, w.s5, w.s6, w.s7}; \
    for (uint u = 0u; u < 8u; ++u) { \
      const uint k0 = kb * 16u + u * 2u; \
      const uint wu = wa[u]; \
      if (k0 < K) { TAIL_SCALAR_NOSX(u16_to_f32((ushort)(wu & 0xFFFFu)), k0, r0, r1, r2, r3, r4, (uint)(BM)); } \
      if (k0 + 1u < K) { TAIL_SCALAR_NOSX(u16_to_f32((ushort)(wu >> 16)), k0 + 1u, r0, r1, r2, r3, r4, (uint)(BM)); } \
    } \
  } \
  *a0 = r0; *a1 = r1; *a2 = r2; *a3 = r3; *a4 = r4; \
}

DEFINE_MTP_FP16_BM(1)
DEFINE_MTP_FP16_BM(2)
DEFINE_MTP_FP16_BM(3)
DEFINE_MTP_FP16_BM(4)
DEFINE_MTP_FP16_BM(5)

// ============================================================================
// 6h. Unified Multi-Token Dispatch Helper (`dtype` compile-time constant)
// ============================================================================
inline void mtp_sg8_range_dispatch(__global const uchar* __restrict__ W,
                                   __global const float* __restrict__ X,
                                   uint o0, uint o1, uint o2, uint o3, uint o4,
                                   uint cnt, uint dtype, uint nb_cnt, uint nb, uint lane,
                                   uint K, uint gs_shift, uint has_zp,
                                   uint kb_lo, uint kb_hi,
                                   float* a0, float* a1, float* a2, float* a3, float* a4) {
  if (dtype == 4u) {
    if      (cnt == 1u) mtp_w4_m1(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, gs_shift, has_zp, kb_lo, kb_hi, a0, a1, a2, a3, a4);
    else if (cnt == 2u) mtp_w4_m2(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, gs_shift, has_zp, kb_lo, kb_hi, a0, a1, a2, a3, a4);
    else if (cnt == 3u) mtp_w4_m3(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, gs_shift, has_zp, kb_lo, kb_hi, a0, a1, a2, a3, a4);
    else if (cnt == 4u) mtp_w4_m4(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, gs_shift, has_zp, kb_lo, kb_hi, a0, a1, a2, a3, a4);
    else                mtp_w4_m5(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, gs_shift, has_zp, kb_lo, kb_hi, a0, a1, a2, a3, a4);
  } else if (dtype == 2u) {
    if      (cnt == 1u) mtp_w8_m1(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, gs_shift, kb_lo, kb_hi, a0, a1, a2, a3, a4);
    else if (cnt == 2u) mtp_w8_m2(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, gs_shift, kb_lo, kb_hi, a0, a1, a2, a3, a4);
    else if (cnt == 3u) mtp_w8_m3(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, gs_shift, kb_lo, kb_hi, a0, a1, a2, a3, a4);
    else if (cnt == 4u) mtp_w8_m4(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, gs_shift, kb_lo, kb_hi, a0, a1, a2, a3, a4);
    else                mtp_w8_m5(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, gs_shift, kb_lo, kb_hi, a0, a1, a2, a3, a4);
  } else if (dtype == 5u) {
    if      (cnt == 1u) mtp_iq4_m1(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, kb_lo, kb_hi, a0, a1, a2, a3, a4);
    else if (cnt == 2u) mtp_iq4_m2(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, kb_lo, kb_hi, a0, a1, a2, a3, a4);
    else if (cnt == 3u) mtp_iq4_m3(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, kb_lo, kb_hi, a0, a1, a2, a3, a4);
    else if (cnt == 4u) mtp_iq4_m4(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, kb_lo, kb_hi, a0, a1, a2, a3, a4);
    else                mtp_iq4_m5(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, kb_lo, kb_hi, a0, a1, a2, a3, a4);
  } else if (dtype == 6u) {
    if      (cnt == 1u) mtp_q4k_m1(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, kb_lo, kb_hi, a0, a1, a2, a3, a4);
    else if (cnt == 2u) mtp_q4k_m2(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, kb_lo, kb_hi, a0, a1, a2, a3, a4);
    else if (cnt == 3u) mtp_q4k_m3(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, kb_lo, kb_hi, a0, a1, a2, a3, a4);
    else if (cnt == 4u) mtp_q4k_m4(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, kb_lo, kb_hi, a0, a1, a2, a3, a4);
    else                mtp_q4k_m5(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, kb_lo, kb_hi, a0, a1, a2, a3, a4);
  } else if (dtype == 7u) {
    if      (cnt == 1u) mtp_q5k_m1(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, kb_lo, kb_hi, a0, a1, a2, a3, a4);
    else if (cnt == 2u) mtp_q5k_m2(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, kb_lo, kb_hi, a0, a1, a2, a3, a4);
    else if (cnt == 3u) mtp_q5k_m3(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, kb_lo, kb_hi, a0, a1, a2, a3, a4);
    else if (cnt == 4u) mtp_q5k_m4(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, kb_lo, kb_hi, a0, a1, a2, a3, a4);
    else                mtp_q5k_m5(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, kb_lo, kb_hi, a0, a1, a2, a3, a4);
  } else if (dtype == 8u) {
    if      (cnt == 1u) mtp_q6k_m1(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, kb_lo, kb_hi, a0, a1, a2, a3, a4);
    else if (cnt == 2u) mtp_q6k_m2(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, kb_lo, kb_hi, a0, a1, a2, a3, a4);
    else if (cnt == 3u) mtp_q6k_m3(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, kb_lo, kb_hi, a0, a1, a2, a3, a4);
    else if (cnt == 4u) mtp_q6k_m4(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, kb_lo, kb_hi, a0, a1, a2, a3, a4);
    else                mtp_q6k_m5(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, kb_lo, kb_hi, a0, a1, a2, a3, a4);
  } else if (dtype == 1u) {
    if      (cnt == 1u) mtp_fp16_m1(W, X, o0, o1, o2, o3, o4, nb, K, kb_lo, kb_hi, a0, a1, a2, a3, a4);
    else if (cnt == 2u) mtp_fp16_m2(W, X, o0, o1, o2, o3, o4, nb, K, kb_lo, kb_hi, a0, a1, a2, a3, a4);
    else if (cnt == 3u) mtp_fp16_m3(W, X, o0, o1, o2, o3, o4, nb, K, kb_lo, kb_hi, a0, a1, a2, a3, a4);
    else if (cnt == 4u) mtp_fp16_m4(W, X, o0, o1, o2, o3, o4, nb, K, kb_lo, kb_hi, a0, a1, a2, a3, a4);
    else                mtp_fp16_m5(W, X, o0, o1, o2, o3, o4, nb, K, kb_lo, kb_hi, a0, a1, a2, a3, a4);
  }
}

// ============================================================================
// 7. 256B block_read8 Strided Multi-Token SG=8 Helpers (k_slice, k_par)
//    Pairs consecutive kb blocks into 256B reads (4 cachelines/load) with
//    adjacent k_par SGs sharing the same 4 KiB page & Plane-2 cacheline.
// ============================================================================

#define DEFINE_MTP_STRIDED_W4_BM(BM) \
inline void mtp_strided_w4_m##BM(__global const uchar* __restrict__ W, \
                                 __global const float* __restrict__ X, \
                                 uint o0, uint o1, uint o2, uint o3, uint o4, \
                                 uint nb_cnt, uint nb, uint lane, \
                                 uint K, uint gs_shift, uint has_zp, \
                                 uint k_slice, uint k_par, \
                                 float* a0, float* a1, float* a2, float* a3, float* a4) { \
  (void)o1; (void)o2; (void)o3; (void)o4; \
  const uint gs = 32u << gs_shift; \
  const uint k_pad = (K + gs - 1u) & ~(gs - 1u); \
  const uint kb32 = k_pad >> 5; \
  const uint num_kg = kb32 >> gs_shift; \
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul; \
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)num_kg * 16ul; \
  __global const uint* p1_nb = (__global const uint*)W + ((ulong)nb * (ulong)kb32) * 32ul; \
  __global const ushort* p2_row = (__global const ushort*)(W + p1_bytes) + ((ulong)nb * (ulong)num_kg) * 8ul; \
  __global const ushort* p3_row = (__global const ushort*)(W + p1_bytes + p2_bytes) + ((ulong)nb * (ulong)num_kg) * 8ul; \
  const uint full_kb32 = K >> 5; \
  const uint active_kb = (K + 31u) >> 5; \
  const uint pair_end = full_kb32 & ~1u; \
  const uint kb_step = k_par << 1; \
  float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f, r4 = 0.0f; \
  uint tail_lo = pair_end; \
  if (!has_zp && gs_shift == 0u) { \
    if ((BM) == 1) { \
      uint kb = k_slice << 1; \
      if (kb < pair_end) { \
        ushort2 sc_cur = intel_sub_group_block_read_us2(p2_row + kb * 8u); \
        uint8 w_cur = intel_sub_group_block_read8(p1_nb + kb * 32u); \
        for (; kb + kb_step < pair_end; kb += kb_step) { \
          const uint kb_next = kb + kb_step; \
          const ushort2 sc_next = intel_sub_group_block_read_us2(p2_row + kb_next * 8u); \
          const uint8 w_next = intel_sub_group_block_read8(p1_nb + kb_next * 32u); \
          const float sc0 = u16_to_f32(sc_cur.s0); \
          const float sc1 = u16_to_f32(sc_cur.s1); \
          const uint k4a = kb << 3; \
          float4 qe, qo; \
          { \
            float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f, q4 = 0.0f; \
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f; \
            unpack_nib8_u4(w_cur.s0, &qe, &qo); APPLY_EO_SX_1(qe, qo, k4a + 0u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
            unpack_nib8_u4(w_cur.s1, &qe, &qo); APPLY_EO_SX_1(qe, qo, k4a + 2u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
            unpack_nib8_u4(w_cur.s2, &qe, &qo); APPLY_EO_SX_1(qe, qo, k4a + 4u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
            unpack_nib8_u4(w_cur.s3, &qe, &qo); APPLY_EO_SX_1(qe, qo, k4a + 6u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
            r0 = fma(sc0, fma(-8.0f, s0, q0), r0); \
          } \
          const uint k4b = k4a + 8u; \
          { \
            float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f, q4 = 0.0f; \
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f; \
            unpack_nib8_u4(w_cur.s4, &qe, &qo); APPLY_EO_SX_1(qe, qo, k4b + 0u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
            unpack_nib8_u4(w_cur.s5, &qe, &qo); APPLY_EO_SX_1(qe, qo, k4b + 2u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
            unpack_nib8_u4(w_cur.s6, &qe, &qo); APPLY_EO_SX_1(qe, qo, k4b + 4u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
            unpack_nib8_u4(w_cur.s7, &qe, &qo); APPLY_EO_SX_1(qe, qo, k4b + 6u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
            r0 = fma(sc1, fma(-8.0f, s0, q0), r0); \
          } \
          sc_cur = sc_next; \
          w_cur = w_next; \
        } \
        { \
          const float sc0 = u16_to_f32(sc_cur.s0); \
          const float sc1 = u16_to_f32(sc_cur.s1); \
          const uint k4a = kb << 3; \
          float4 qe, qo; \
          { \
            float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f, q4 = 0.0f; \
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f; \
            unpack_nib8_u4(w_cur.s0, &qe, &qo); APPLY_EO_SX_1(qe, qo, k4a + 0u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
            unpack_nib8_u4(w_cur.s1, &qe, &qo); APPLY_EO_SX_1(qe, qo, k4a + 2u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
            unpack_nib8_u4(w_cur.s2, &qe, &qo); APPLY_EO_SX_1(qe, qo, k4a + 4u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
            unpack_nib8_u4(w_cur.s3, &qe, &qo); APPLY_EO_SX_1(qe, qo, k4a + 6u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
            r0 = fma(sc0, fma(-8.0f, s0, q0), r0); \
          } \
          const uint k4b = k4a + 8u; \
          { \
            float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f, q4 = 0.0f; \
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f; \
            unpack_nib8_u4(w_cur.s4, &qe, &qo); APPLY_EO_SX_1(qe, qo, k4b + 0u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
            unpack_nib8_u4(w_cur.s5, &qe, &qo); APPLY_EO_SX_1(qe, qo, k4b + 2u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
            unpack_nib8_u4(w_cur.s6, &qe, &qo); APPLY_EO_SX_1(qe, qo, k4b + 4u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
            unpack_nib8_u4(w_cur.s7, &qe, &qo); APPLY_EO_SX_1(qe, qo, k4b + 6u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
            r0 = fma(sc1, fma(-8.0f, s0, q0), r0); \
          } \
        } \
      } \
    } else { \
      uint kb = k_slice << 1; \
      if (kb < pair_end) { \
        ushort2 sc_cur = intel_sub_group_block_read_us2(p2_row + kb * 8u); \
        uint8 w_cur = intel_sub_group_block_read8(p1_nb + kb * 32u); \
        for (; kb + kb_step < pair_end; kb += kb_step) { \
          const uint kb_next = kb + kb_step; \
          const ushort2 sc_next = intel_sub_group_block_read_us2(p2_row + kb_next * 8u); \
          const uint8 w_next = intel_sub_group_block_read8(p1_nb + kb_next * 32u); \
          const float sc0 = u16_to_f32(sc_cur.s0); \
          const float sc1 = u16_to_f32(sc_cur.s1); \
          const uint k4a = kb << 3; \
          float4 qe, qo; \
          { \
            float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f, q4 = 0.0f; \
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f; \
            unpack_nib8_u4(w_cur.s0, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4a + 0u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
            unpack_nib8_u4(w_cur.s1, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4a + 2u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
            unpack_nib8_u4(w_cur.s2, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4a + 4u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
            unpack_nib8_u4(w_cur.s3, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4a + 6u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
            r0 = fma(sc0, fma(-8.0f, s0, q0), r0); \
            if ((BM) > 1) r1 = fma(sc0, fma(-8.0f, s1, q1), r1); \
            if ((BM) > 2) r2 = fma(sc0, fma(-8.0f, s2, q2), r2); \
            if ((BM) > 3) r3 = fma(sc0, fma(-8.0f, s3, q3), r3); \
            if ((BM) > 4) r4 = fma(sc0, fma(-8.0f, s4, q4), r4); \
          } \
          const uint k4b = k4a + 8u; \
          { \
            float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f, q4 = 0.0f; \
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f; \
            unpack_nib8_u4(w_cur.s4, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4b + 0u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
            unpack_nib8_u4(w_cur.s5, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4b + 2u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
            unpack_nib8_u4(w_cur.s6, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4b + 4u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
            unpack_nib8_u4(w_cur.s7, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4b + 6u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
            r0 = fma(sc1, fma(-8.0f, s0, q0), r0); \
            if ((BM) > 1) r1 = fma(sc1, fma(-8.0f, s1, q1), r1); \
            if ((BM) > 2) r2 = fma(sc1, fma(-8.0f, s2, q2), r2); \
            if ((BM) > 3) r3 = fma(sc1, fma(-8.0f, s3, q3), r3); \
            if ((BM) > 4) r4 = fma(sc1, fma(-8.0f, s4, q4), r4); \
          } \
          sc_cur = sc_next; \
          w_cur = w_next; \
        } \
        { \
          const float sc0 = u16_to_f32(sc_cur.s0); \
          const float sc1 = u16_to_f32(sc_cur.s1); \
          const uint k4a = kb << 3; \
          float4 qe, qo; \
          { \
            float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f, q4 = 0.0f; \
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f; \
            unpack_nib8_u4(w_cur.s0, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4a + 0u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
            unpack_nib8_u4(w_cur.s1, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4a + 2u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
            unpack_nib8_u4(w_cur.s2, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4a + 4u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
            unpack_nib8_u4(w_cur.s3, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4a + 6u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
            r0 = fma(sc0, fma(-8.0f, s0, q0), r0); \
            if ((BM) > 1) r1 = fma(sc0, fma(-8.0f, s1, q1), r1); \
            if ((BM) > 2) r2 = fma(sc0, fma(-8.0f, s2, q2), r2); \
            if ((BM) > 3) r3 = fma(sc0, fma(-8.0f, s3, q3), r3); \
            if ((BM) > 4) r4 = fma(sc0, fma(-8.0f, s4, q4), r4); \
          } \
          const uint k4b = k4a + 8u; \
          { \
            float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f, q4 = 0.0f; \
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f; \
            unpack_nib8_u4(w_cur.s4, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4b + 0u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
            unpack_nib8_u4(w_cur.s5, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4b + 2u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
            unpack_nib8_u4(w_cur.s6, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4b + 4u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
            unpack_nib8_u4(w_cur.s7, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4b + 6u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
            r0 = fma(sc1, fma(-8.0f, s0, q0), r0); \
            if ((BM) > 1) r1 = fma(sc1, fma(-8.0f, s1, q1), r1); \
            if ((BM) > 2) r2 = fma(sc1, fma(-8.0f, s2, q2), r2); \
            if ((BM) > 3) r3 = fma(sc1, fma(-8.0f, s3, q3), r3); \
            if ((BM) > 4) r4 = fma(sc1, fma(-8.0f, s4, q4), r4); \
          } \
        } \
      } \
    } \
  } else { \
    tail_lo = full_kb32; \
    for (uint kb = k_slice; kb < full_kb32; kb += k_par) { \
      const uint kg8 = (kb >> gs_shift) * 8u + lane; \
      const float sc = u16_to_f32(p2_row[kg8]); \
      const float zp = has_zp ? u16_to_f32(p3_row[kg8]) : 0.0f; \
      const uint4 w = intel_sub_group_block_read4(p1_nb + kb * 32u); \
      const uint k4 = kb << 3; \
      float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f, q4 = 0.0f; \
      float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f; \
      float4 qe, qo; \
      unpack_nib8_u4(w.s0, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4 + 0u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
      unpack_nib8_u4(w.s1, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4 + 2u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
      unpack_nib8_u4(w.s2, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4 + 4u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
      unpack_nib8_u4(w.s3, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4 + 6u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
      if (has_zp) { \
        r0 = fma(sc, q0, fma(-zp, s0, r0)); \
        if ((BM) > 1) r1 = fma(sc, q1, fma(-zp, s1, r1)); \
        if ((BM) > 2) r2 = fma(sc, q2, fma(-zp, s2, r2)); \
        if ((BM) > 3) r3 = fma(sc, q3, fma(-zp, s3, r3)); \
        if ((BM) > 4) r4 = fma(sc, q4, fma(-zp, s4, r4)); \
      } else { \
        r0 = fma(sc, fma(-8.0f, s0, q0), r0); \
        if ((BM) > 1) r1 = fma(sc, fma(-8.0f, s1, q1), r1); \
        if ((BM) > 2) r2 = fma(sc, fma(-8.0f, s2, q2), r2); \
        if ((BM) > 3) r3 = fma(sc, fma(-8.0f, s3, q3), r3); \
        if ((BM) > 4) r4 = fma(sc, fma(-8.0f, s4, q4), r4); \
      } \
    } \
  } \
  if (k_slice == 0u && active_kb > tail_lo) { \
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f, t4 = 0.0f; \
    mtp_w4_m##BM(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, gs_shift, has_zp, tail_lo, active_kb, &t0, &t1, &t2, &t3, &t4); \
    r0 += t0; \
    if ((BM) > 1) r1 += t1; \
    if ((BM) > 2) r2 += t2; \
    if ((BM) > 3) r3 += t3; \
    if ((BM) > 4) r4 += t4; \
  } \
  *a0 = r0; *a1 = r1; *a2 = r2; *a3 = r3; *a4 = r4; \
}

DEFINE_MTP_STRIDED_W4_BM(1)
DEFINE_MTP_STRIDED_W4_BM(2)
DEFINE_MTP_STRIDED_W4_BM(3)
DEFINE_MTP_STRIDED_W4_BM(4)
DEFINE_MTP_STRIDED_W4_BM(5)

#define DEFINE_MTP_STRIDED_W8_BM(BM) \
inline void mtp_strided_w8_m##BM(__global const uchar* __restrict__ W, \
                                 __global const float* __restrict__ X, \
                                 uint o0, uint o1, uint o2, uint o3, uint o4, \
                                 uint nb_cnt, uint nb, uint lane, \
                                 uint K, uint gs_shift, \
                                 uint k_slice, uint k_par, \
                                 float* a0, float* a1, float* a2, float* a3, float* a4) { \
  (void)o1; (void)o2; (void)o3; (void)o4; \
  const uint gs = 32u << gs_shift; \
  const uint k_pad = (K + gs - 1u) & ~(gs - 1u); \
  const uint kb32 = k_pad >> 5; \
  const uint num_kg = kb32 >> gs_shift; \
  __global const uint* p1_nb = (__global const uint*)W + ((ulong)nb * (ulong)kb32) * 64ul; \
  __global const ushort* p2_nb = (__global const ushort*)(W + (ulong)nb_cnt * (ulong)kb32 * 256ul) + ((ulong)nb * (ulong)num_kg) * 8ul + lane; \
  const uint full_kb32 = K >> 5; \
  const uint active_kb = (K + 31u) >> 5; \
  float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f, r4 = 0.0f; \
  uint kb = k_slice; \
  if (kb < full_kb32) { \
    float sc_cur = u16_to_f32(p2_nb[(kb >> gs_shift) * 8u]); \
    uint8 w_cur = intel_sub_group_block_read8(p1_nb + kb * 64u); \
    for (; kb + k_par < full_kb32; kb += k_par) { \
      const uint kb_next = kb + k_par; \
      const float sc_next = u16_to_f32(p2_nb[(kb_next >> gs_shift) * 8u]); \
      const uint8 w_next = intel_sub_group_block_read8(p1_nb + kb_next * 64u); \
      const float sc = sc_cur; \
      const uint k4 = kb << 3; \
      float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4 = 0.0f; \
      { const float4 q = convert_float4(as_char4(w_cur.s0)); APPLY_F4_##BM(q, k4 + 0u, b0, b1, b2, b3, b4); } \
      { const float4 q = convert_float4(as_char4(w_cur.s1)); APPLY_F4_##BM(q, k4 + 1u, b0, b1, b2, b3, b4); } \
      { const float4 q = convert_float4(as_char4(w_cur.s2)); APPLY_F4_##BM(q, k4 + 2u, b0, b1, b2, b3, b4); } \
      { const float4 q = convert_float4(as_char4(w_cur.s3)); APPLY_F4_##BM(q, k4 + 3u, b0, b1, b2, b3, b4); } \
      { const float4 q = convert_float4(as_char4(w_cur.s4)); APPLY_F4_##BM(q, k4 + 4u, b0, b1, b2, b3, b4); } \
      { const float4 q = convert_float4(as_char4(w_cur.s5)); APPLY_F4_##BM(q, k4 + 5u, b0, b1, b2, b3, b4); } \
      { const float4 q = convert_float4(as_char4(w_cur.s6)); APPLY_F4_##BM(q, k4 + 6u, b0, b1, b2, b3, b4); } \
      { const float4 q = convert_float4(as_char4(w_cur.s7)); APPLY_F4_##BM(q, k4 + 7u, b0, b1, b2, b3, b4); } \
      r0 = fma(sc, b0, r0); \
      if ((BM) > 1) r1 = fma(sc, b1, r1); \
      if ((BM) > 2) r2 = fma(sc, b2, r2); \
      if ((BM) > 3) r3 = fma(sc, b3, r3); \
      if ((BM) > 4) r4 = fma(sc, b4, r4); \
      sc_cur = sc_next; \
      w_cur = w_next; \
    } \
    { \
      const float sc = sc_cur; \
      const uint k4 = kb << 3; \
      float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4 = 0.0f; \
      { const float4 q = convert_float4(as_char4(w_cur.s0)); APPLY_F4_##BM(q, k4 + 0u, b0, b1, b2, b3, b4); } \
      { const float4 q = convert_float4(as_char4(w_cur.s1)); APPLY_F4_##BM(q, k4 + 1u, b0, b1, b2, b3, b4); } \
      { const float4 q = convert_float4(as_char4(w_cur.s2)); APPLY_F4_##BM(q, k4 + 2u, b0, b1, b2, b3, b4); } \
      { const float4 q = convert_float4(as_char4(w_cur.s3)); APPLY_F4_##BM(q, k4 + 3u, b0, b1, b2, b3, b4); } \
      { const float4 q = convert_float4(as_char4(w_cur.s4)); APPLY_F4_##BM(q, k4 + 4u, b0, b1, b2, b3, b4); } \
      { const float4 q = convert_float4(as_char4(w_cur.s5)); APPLY_F4_##BM(q, k4 + 5u, b0, b1, b2, b3, b4); } \
      { const float4 q = convert_float4(as_char4(w_cur.s6)); APPLY_F4_##BM(q, k4 + 6u, b0, b1, b2, b3, b4); } \
      { const float4 q = convert_float4(as_char4(w_cur.s7)); APPLY_F4_##BM(q, k4 + 7u, b0, b1, b2, b3, b4); } \
      r0 = fma(sc, b0, r0); \
      if ((BM) > 1) r1 = fma(sc, b1, r1); \
      if ((BM) > 2) r2 = fma(sc, b2, r2); \
      if ((BM) > 3) r3 = fma(sc, b3, r3); \
      if ((BM) > 4) r4 = fma(sc, b4, r4); \
    } \
  } \
  if (k_slice == 0u && active_kb > full_kb32) { \
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f, t4 = 0.0f; \
    mtp_w8_m##BM(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, gs_shift, full_kb32, active_kb, &t0, &t1, &t2, &t3, &t4); \
    r0 += t0; \
    if ((BM) > 1) r1 += t1; \
    if ((BM) > 2) r2 += t2; \
    if ((BM) > 3) r3 += t3; \
    if ((BM) > 4) r4 += t4; \
  } \
  *a0 = r0; *a1 = r1; *a2 = r2; *a3 = r3; *a4 = r4; \
}

DEFINE_MTP_STRIDED_W8_BM(1)
DEFINE_MTP_STRIDED_W8_BM(2)
DEFINE_MTP_STRIDED_W8_BM(3)
DEFINE_MTP_STRIDED_W8_BM(4)
DEFINE_MTP_STRIDED_W8_BM(5)

#define DEFINE_MTP_STRIDED_IQ4_BM(BM) \
inline void mtp_strided_iq4_m##BM(__global const uchar* __restrict__ W, \
                                  __global const float* __restrict__ X, \
                                  uint o0, uint o1, uint o2, uint o3, uint o4, \
                                  uint nb_cnt, uint nb, uint lane, \
                                  uint K, uint k_slice, uint k_par, \
                                  float* a0, float* a1, float* a2, float* a3, float* a4) { \
  (void)o1; (void)o2; (void)o3; (void)o4; \
  const uint k_pad = (K + 255u) & ~255u; \
  const uint kb32 = k_pad >> 5; \
  const uint kb256 = k_pad >> 8; \
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul; \
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)kb32 * 8ul; \
  __global const uint* p1_nb = (__global const uint*)W + ((ulong)nb * (ulong)kb32) * 32ul; \
  __global const char* p2_nb = (__global const char*)(W + p1_bytes) + ((ulong)nb * (ulong)kb32) * 8ul + lane; \
  __global const ushort* p3_nb = (__global const ushort*)(W + p1_bytes + p2_bytes) + ((ulong)nb * (ulong)kb256) * 8ul + lane; \
  const uint full_kb32 = K >> 5; \
  const uint active_kb = (K + 31u) >> 5; \
  const uint pair_end = full_kb32 & ~1u; \
  const uint kb_step = k_par << 1; \
  float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f, r4 = 0.0f; \
  uint cur_sb = 0xFFFFFFFFu; \
  float d = 0.0f; \
  for (uint kb = k_slice << 1; kb < pair_end; kb += kb_step) { \
    const uint sb = kb >> 3; \
    if (sb != cur_sb) { cur_sb = sb; d = u16_to_f32(p3_nb[sb * 8u]); } \
    const float dl0 = d * (float)p2_nb[kb * 8u]; \
    const float dl1 = d * (float)p2_nb[(kb + 1u) * 8u]; \
    const uint8 w = intel_sub_group_block_read8(p1_nb + kb * 32u); \
    const uint k4a = kb << 3; \
    float4 q0, q1; \
    { \
      float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4 = 0.0f; \
      unpack_iq4_8(w.s0, &q0, &q1); APPLY_PAIR_##BM(q0, q1, k4a + 0u, b0, b1, b2, b3, b4); \
      unpack_iq4_8(w.s1, &q0, &q1); APPLY_PAIR_##BM(q0, q1, k4a + 2u, b0, b1, b2, b3, b4); \
      unpack_iq4_8(w.s2, &q0, &q1); APPLY_PAIR_##BM(q0, q1, k4a + 4u, b0, b1, b2, b3, b4); \
      unpack_iq4_8(w.s3, &q0, &q1); APPLY_PAIR_##BM(q0, q1, k4a + 6u, b0, b1, b2, b3, b4); \
      r0 = fma(dl0, b0, r0); \
      if ((BM) > 1) r1 = fma(dl0, b1, r1); \
      if ((BM) > 2) r2 = fma(dl0, b2, r2); \
      if ((BM) > 3) r3 = fma(dl0, b3, r3); \
      if ((BM) > 4) r4 = fma(dl0, b4, r4); \
    } \
    const uint k4b = k4a + 8u; \
    { \
      float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4 = 0.0f; \
      unpack_iq4_8(w.s4, &q0, &q1); APPLY_PAIR_##BM(q0, q1, k4b + 0u, b0, b1, b2, b3, b4); \
      unpack_iq4_8(w.s5, &q0, &q1); APPLY_PAIR_##BM(q0, q1, k4b + 2u, b0, b1, b2, b3, b4); \
      unpack_iq4_8(w.s6, &q0, &q1); APPLY_PAIR_##BM(q0, q1, k4b + 4u, b0, b1, b2, b3, b4); \
      unpack_iq4_8(w.s7, &q0, &q1); APPLY_PAIR_##BM(q0, q1, k4b + 6u, b0, b1, b2, b3, b4); \
      r0 = fma(dl1, b0, r0); \
      if ((BM) > 1) r1 = fma(dl1, b1, r1); \
      if ((BM) > 2) r2 = fma(dl1, b2, r2); \
      if ((BM) > 3) r3 = fma(dl1, b3, r3); \
      if ((BM) > 4) r4 = fma(dl1, b4, r4); \
    } \
  } \
  if (k_slice == 0u && active_kb > pair_end) { \
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f, t4 = 0.0f; \
    mtp_iq4_m##BM(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, pair_end, active_kb, &t0, &t1, &t2, &t3, &t4); \
    r0 += t0; \
    if ((BM) > 1) r1 += t1; \
    if ((BM) > 2) r2 += t2; \
    if ((BM) > 3) r3 += t3; \
    if ((BM) > 4) r4 += t4; \
  } \
  *a0 = r0; *a1 = r1; *a2 = r2; *a3 = r3; *a4 = r4; \
}

DEFINE_MTP_STRIDED_IQ4_BM(1)
DEFINE_MTP_STRIDED_IQ4_BM(2)
DEFINE_MTP_STRIDED_IQ4_BM(3)
DEFINE_MTP_STRIDED_IQ4_BM(4)
DEFINE_MTP_STRIDED_IQ4_BM(5)

#define DEFINE_MTP_STRIDED_Q4K_BM(BM) \
inline void mtp_strided_q4k_m##BM(__global const uchar* __restrict__ W, \
                                  __global const float* __restrict__ X, \
                                  uint o0, uint o1, uint o2, uint o3, uint o4, \
                                  uint nb_cnt, uint nb, uint lane, \
                                  uint K, uint k_slice, uint k_par, \
                                  float* a0, float* a1, float* a2, float* a3, float* a4) { \
  (void)o1; (void)o2; (void)o3; (void)o4; \
  const uint k_pad = (K + 255u) & ~255u; \
  const uint kb32 = k_pad >> 5; \
  const uint kb256 = k_pad >> 8; \
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul; \
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)kb32 * 16ul; \
  __global const uint* p1_nb = (__global const uint*)W + ((ulong)nb * (ulong)kb32) * 32ul; \
  __global const ushort* p2_row = (__global const ushort*)(W + p1_bytes) + ((ulong)nb * (ulong)kb32) * 8ul; \
  __global const uint* p3_nb = (__global const uint*)(W + p1_bytes + p2_bytes) + ((ulong)nb * (ulong)kb256) * 8ul + lane; \
  const uint full_kb32 = K >> 5; \
  const uint active_kb = (K + 31u) >> 5; \
  const uint pair_end = full_kb32 & ~1u; \
  const uint kb_step = k_par << 1; \
  float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f, r4 = 0.0f; \
  uint cur_sb = 0xFFFFFFFFu; \
  float d = 0.0f, dmin = 0.0f; \
  for (uint kb = k_slice << 1; kb < pair_end; kb += kb_step) { \
    const uint sb = kb >> 3; \
    if (sb != cur_sb) { \
      cur_sb = sb; \
      const uint dd = p3_nb[sb * 8u]; \
      d = u16_to_f32((ushort)(dd & 0xFFFFu)); \
      dmin = u16_to_f32((ushort)(dd >> 16)); \
    } \
    const ushort2 scm2 = intel_sub_group_block_read_us2(p2_row + kb * 8u); \
    const float ds0 = d * (float)(scm2.s0 & 0xFFu), dm0 = dmin * (float)(scm2.s0 >> 8); \
    const float ds1 = d * (float)(scm2.s1 & 0xFFu), dm1 = dmin * (float)(scm2.s1 >> 8); \
    const uint8 w = intel_sub_group_block_read8(p1_nb + kb * 32u); \
    const uint k4a = kb << 3; \
    float4 qe, qo; \
    { \
      float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f, q4 = 0.0f; \
      float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f; \
      unpack_nib8_u4(w.s0, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4a + 0u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
      unpack_nib8_u4(w.s1, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4a + 2u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
      unpack_nib8_u4(w.s2, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4a + 4u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
      unpack_nib8_u4(w.s3, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4a + 6u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
      r0 = fma(ds0, q0, fma(-dm0, s0, r0)); \
      if ((BM) > 1) r1 = fma(ds0, q1, fma(-dm0, s1, r1)); \
      if ((BM) > 2) r2 = fma(ds0, q2, fma(-dm0, s2, r2)); \
      if ((BM) > 3) r3 = fma(ds0, q3, fma(-dm0, s3, r3)); \
      if ((BM) > 4) r4 = fma(ds0, q4, fma(-dm0, s4, r4)); \
    } \
    const uint k4b = k4a + 8u; \
    { \
      float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f, q4 = 0.0f; \
      float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f; \
      unpack_nib8_u4(w.s4, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4b + 0u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
      unpack_nib8_u4(w.s5, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4b + 2u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
      unpack_nib8_u4(w.s6, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4b + 4u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
      unpack_nib8_u4(w.s7, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4b + 6u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
      r0 = fma(ds1, q0, fma(-dm1, s0, r0)); \
      if ((BM) > 1) r1 = fma(ds1, q1, fma(-dm1, s1, r1)); \
      if ((BM) > 2) r2 = fma(ds1, q2, fma(-dm1, s2, r2)); \
      if ((BM) > 3) r3 = fma(ds1, q3, fma(-dm1, s3, r3)); \
      if ((BM) > 4) r4 = fma(ds1, q4, fma(-dm1, s4, r4)); \
    } \
  } \
  if (k_slice == 0u && active_kb > pair_end) { \
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f, t4 = 0.0f; \
    mtp_q4k_m##BM(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, pair_end, active_kb, &t0, &t1, &t2, &t3, &t4); \
    r0 += t0; \
    if ((BM) > 1) r1 += t1; \
    if ((BM) > 2) r2 += t2; \
    if ((BM) > 3) r3 += t3; \
    if ((BM) > 4) r4 += t4; \
  } \
  *a0 = r0; *a1 = r1; *a2 = r2; *a3 = r3; *a4 = r4; \
}

DEFINE_MTP_STRIDED_Q4K_BM(1)
DEFINE_MTP_STRIDED_Q4K_BM(2)
DEFINE_MTP_STRIDED_Q4K_BM(3)
DEFINE_MTP_STRIDED_Q4K_BM(4)
DEFINE_MTP_STRIDED_Q4K_BM(5)

#define DEFINE_MTP_STRIDED_Q5K_BM(BM) \
inline void mtp_strided_q5k_m##BM(__global const uchar* __restrict__ W, \
                                  __global const float* __restrict__ X, \
                                  uint o0, uint o1, uint o2, uint o3, uint o4, \
                                  uint nb_cnt, uint nb, uint lane, \
                                  uint K, uint k_slice, uint k_par, \
                                  float* a0, float* a1, float* a2, float* a3, float* a4) { \
  (void)o1; (void)o2; (void)o3; (void)o4; \
  const uint k_pad = (K + 255u) & ~255u; \
  const uint kb32 = k_pad >> 5; \
  const uint kb256 = k_pad >> 8; \
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul; \
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)kb32 * 32ul; \
  const ulong p3_bytes = (ulong)nb_cnt * (ulong)kb32 * 16ul; \
  __global const uint* p1_nb = (__global const uint*)W + ((ulong)nb * (ulong)kb32) * 32ul; \
  __global const uint* p2_nb = (__global const uint*)(W + p1_bytes) + ((ulong)nb * (ulong)kb32) * 8ul; \
  __global const ushort* p3_row = (__global const ushort*)(W + p1_bytes + p2_bytes) + ((ulong)nb * (ulong)kb32) * 8ul; \
  __global const uint* p4_nb = (__global const uint*)(W + p1_bytes + p2_bytes + p3_bytes) + ((ulong)nb * (ulong)kb256) * 8ul + lane; \
  const uint full_kb32 = K >> 5; \
  const uint active_kb = (K + 31u) >> 5; \
  const uint pair_end = full_kb32 & ~1u; \
  const uint kb_step = k_par << 1; \
  float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f, r4 = 0.0f; \
  uint cur_sb = 0xFFFFFFFFu; \
  float d = 0.0f, dmin = 0.0f; \
  for (uint kb = k_slice << 1; kb < pair_end; kb += kb_step) { \
    const uint sb = kb >> 3; \
    if (sb != cur_sb) { \
      cur_sb = sb; \
      const uint dd = p4_nb[sb * 8u]; \
      d = u16_to_f32((ushort)(dd & 0xFFFFu)); \
      dmin = u16_to_f32((ushort)(dd >> 16)); \
    } \
    const ushort2 scm2 = intel_sub_group_block_read_us2(p3_row + kb * 8u); \
    const float ds0 = d * (float)(scm2.s0 & 0xFFu), dm0 = dmin * (float)(scm2.s0 >> 8); \
    const float ds1 = d * (float)(scm2.s1 & 0xFFu), dm1 = dmin * (float)(scm2.s1 >> 8); \
    const uint8 w = intel_sub_group_block_read8(p1_nb + kb * 32u); \
    const uint2 hi2 = intel_sub_group_block_read2(p2_nb + kb * 8u); \
    const uint k4a = kb << 3; \
    float4 qe, qo; \
    { \
      float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f, q4 = 0.0f; \
      float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f; \
      unpack_q5_8(w.s0, hi2.s0 & 0xFFu, &qe, &qo);         APPLY_EO_SX_##BM(qe, qo, k4a + 0u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
      unpack_q5_8(w.s1, (hi2.s0 >> 8) & 0xFFu, &qe, &qo);  APPLY_EO_SX_##BM(qe, qo, k4a + 2u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
      unpack_q5_8(w.s2, (hi2.s0 >> 16) & 0xFFu, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4a + 4u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
      unpack_q5_8(w.s3, hi2.s0 >> 24, &qe, &qo);           APPLY_EO_SX_##BM(qe, qo, k4a + 6u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
      r0 = fma(ds0, q0, fma(-dm0, s0, r0)); \
      if ((BM) > 1) r1 = fma(ds0, q1, fma(-dm0, s1, r1)); \
      if ((BM) > 2) r2 = fma(ds0, q2, fma(-dm0, s2, r2)); \
      if ((BM) > 3) r3 = fma(ds0, q3, fma(-dm0, s3, r3)); \
      if ((BM) > 4) r4 = fma(ds0, q4, fma(-dm0, s4, r4)); \
    } \
    const uint k4b = k4a + 8u; \
    { \
      float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f, q4 = 0.0f; \
      float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f; \
      unpack_q5_8(w.s4, hi2.s1 & 0xFFu, &qe, &qo);         APPLY_EO_SX_##BM(qe, qo, k4b + 0u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
      unpack_q5_8(w.s5, (hi2.s1 >> 8) & 0xFFu, &qe, &qo);  APPLY_EO_SX_##BM(qe, qo, k4b + 2u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
      unpack_q5_8(w.s6, (hi2.s1 >> 16) & 0xFFu, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4b + 4u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
      unpack_q5_8(w.s7, hi2.s1 >> 24, &qe, &qo);           APPLY_EO_SX_##BM(qe, qo, k4b + 6u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
      r0 = fma(ds1, q0, fma(-dm1, s0, r0)); \
      if ((BM) > 1) r1 = fma(ds1, q1, fma(-dm1, s1, r1)); \
      if ((BM) > 2) r2 = fma(ds1, q2, fma(-dm1, s2, r2)); \
      if ((BM) > 3) r3 = fma(ds1, q3, fma(-dm1, s3, r3)); \
      if ((BM) > 4) r4 = fma(ds1, q4, fma(-dm1, s4, r4)); \
    } \
  } \
  if (k_slice == 0u && active_kb > pair_end) { \
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f, t4 = 0.0f; \
    mtp_q5k_m##BM(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, pair_end, active_kb, &t0, &t1, &t2, &t3, &t4); \
    r0 += t0; \
    if ((BM) > 1) r1 += t1; \
    if ((BM) > 2) r2 += t2; \
    if ((BM) > 3) r3 += t3; \
    if ((BM) > 4) r4 += t4; \
  } \
  *a0 = r0; *a1 = r1; *a2 = r2; *a3 = r3; *a4 = r4; \
}

DEFINE_MTP_STRIDED_Q5K_BM(1)
DEFINE_MTP_STRIDED_Q5K_BM(2)
DEFINE_MTP_STRIDED_Q5K_BM(3)
DEFINE_MTP_STRIDED_Q5K_BM(4)
DEFINE_MTP_STRIDED_Q5K_BM(5)

#define DEFINE_MTP_STRIDED_Q6K_BM(BM) \
inline void mtp_strided_q6k_m##BM(__global const uchar* __restrict__ W, \
                                  __global const float* __restrict__ X, \
                                  uint o0, uint o1, uint o2, uint o3, uint o4, \
                                  uint nb_cnt, uint nb, uint lane, \
                                  uint K, uint k_slice, uint k_par, \
                                  float* a0, float* a1, float* a2, float* a3, float* a4) { \
  (void)o1; (void)o2; (void)o3; (void)o4; \
  const uint k_pad = (K + 255u) & ~255u; \
  const uint kb32 = k_pad >> 5; \
  const uint kb16 = k_pad >> 4; \
  const uint kb256 = k_pad >> 8; \
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul; \
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)kb32 * 64ul; \
  const ulong p3_bytes = (ulong)nb_cnt * (ulong)kb16 * 8ul; \
  __global const uint* p1_nb = (__global const uint*)W + ((ulong)nb * (ulong)kb32) * 32ul; \
  __global const uint* p2_nb = (__global const uint*)(W + p1_bytes) + ((ulong)nb * (ulong)kb32) * 16ul; \
  __global const char* p3_nb = (__global const char*)(W + p1_bytes + p2_bytes) + ((ulong)nb * (ulong)kb16) * 8ul + lane; \
  __global const ushort* p4_nb = (__global const ushort*)(W + p1_bytes + p2_bytes + p3_bytes) + ((ulong)nb * (ulong)kb256) * 8ul + lane; \
  const uint full_kb32 = K >> 5; \
  const uint active_kb = (K + 31u) >> 5; \
  const uint pair_end = full_kb32 & ~1u; \
  const uint kb_step = k_par << 1; \
  float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f, r4 = 0.0f; \
  uint cur_sb = 0xFFFFFFFFu; \
  float d = 0.0f; \
  for (uint kb = k_slice << 1; kb < pair_end; kb += kb_step) { \
    const uint sb = kb >> 3; \
    if (sb != cur_sb) { cur_sb = sb; d = u16_to_f32(p4_nb[sb * 8u]); } \
    const float da0 = d * (float)p3_nb[(kb * 2u) * 8u]; \
    const float da1 = d * (float)p3_nb[(kb * 2u + 1u) * 8u]; \
    const float db0 = d * (float)p3_nb[(kb * 2u + 2u) * 8u]; \
    const float db1 = d * (float)p3_nb[(kb * 2u + 3u) * 8u]; \
    const uint8 w = intel_sub_group_block_read8(p1_nb + kb * 32u); \
    const uint4 c = intel_sub_group_block_read4(p2_nb + kb * 16u); \
    const uint k4a = kb << 3; \
    float4 qe, qo; \
    { \
      float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f, q4 = 0.0f; \
      float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f; \
      unpack_q6_8(w.s0, c.s0 & 0xFFFFu, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4a + 0u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
      unpack_q6_8(w.s1, c.s0 >> 16,     &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4a + 2u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
      r0 = fma(da0, fma(-32.0f, s0, q0), r0); \
      if ((BM) > 1) r1 = fma(da0, fma(-32.0f, s1, q1), r1); \
      if ((BM) > 2) r2 = fma(da0, fma(-32.0f, s2, q2), r2); \
      if ((BM) > 3) r3 = fma(da0, fma(-32.0f, s3, q3), r3); \
      if ((BM) > 4) r4 = fma(da0, fma(-32.0f, s4, q4), r4); \
    } \
    { \
      float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f, q4 = 0.0f; \
      float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f; \
      unpack_q6_8(w.s2, c.s1 & 0xFFFFu, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4a + 4u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
      unpack_q6_8(w.s3, c.s1 >> 16,     &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4a + 6u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
      r0 = fma(da1, fma(-32.0f, s0, q0), r0); \
      if ((BM) > 1) r1 = fma(da1, fma(-32.0f, s1, q1), r1); \
      if ((BM) > 2) r2 = fma(da1, fma(-32.0f, s2, q2), r2); \
      if ((BM) > 3) r3 = fma(da1, fma(-32.0f, s3, q3), r3); \
      if ((BM) > 4) r4 = fma(da1, fma(-32.0f, s4, q4), r4); \
    } \
    const uint k4b = k4a + 8u; \
    { \
      float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f, q4 = 0.0f; \
      float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f; \
      unpack_q6_8(w.s4, c.s2 & 0xFFFFu, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4b + 0u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
      unpack_q6_8(w.s5, c.s2 >> 16,     &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4b + 2u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
      r0 = fma(db0, fma(-32.0f, s0, q0), r0); \
      if ((BM) > 1) r1 = fma(db0, fma(-32.0f, s1, q1), r1); \
      if ((BM) > 2) r2 = fma(db0, fma(-32.0f, s2, q2), r2); \
      if ((BM) > 3) r3 = fma(db0, fma(-32.0f, s3, q3), r3); \
      if ((BM) > 4) r4 = fma(db0, fma(-32.0f, s4, q4), r4); \
    } \
    { \
      float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f, q4 = 0.0f; \
      float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f; \
      unpack_q6_8(w.s6, c.s3 & 0xFFFFu, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4b + 4u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
      unpack_q6_8(w.s7, c.s3 >> 16,     &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4b + 6u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
      r0 = fma(db1, fma(-32.0f, s0, q0), r0); \
      if ((BM) > 1) r1 = fma(db1, fma(-32.0f, s1, q1), r1); \
      if ((BM) > 2) r2 = fma(db1, fma(-32.0f, s2, q2), r2); \
      if ((BM) > 3) r3 = fma(db1, fma(-32.0f, s3, q3), r3); \
      if ((BM) > 4) r4 = fma(db1, fma(-32.0f, s4, q4), r4); \
    } \
  } \
  if (k_slice == 0u && active_kb > pair_end) { \
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f, t4 = 0.0f; \
    mtp_q6k_m##BM(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, pair_end, active_kb, &t0, &t1, &t2, &t3, &t4); \
    r0 += t0; \
    if ((BM) > 1) r1 += t1; \
    if ((BM) > 2) r2 += t2; \
    if ((BM) > 3) r3 += t3; \
    if ((BM) > 4) r4 += t4; \
  } \
  *a0 = r0; *a1 = r1; *a2 = r2; *a3 = r3; *a4 = r4; \
}

DEFINE_MTP_STRIDED_Q6K_BM(1)
DEFINE_MTP_STRIDED_Q6K_BM(2)
DEFINE_MTP_STRIDED_Q6K_BM(3)
DEFINE_MTP_STRIDED_Q6K_BM(4)
DEFINE_MTP_STRIDED_Q6K_BM(5)

#define DEFINE_MTP_STRIDED_FP16_BM(BM) \
inline void mtp_strided_fp16_m##BM(__global const uchar* __restrict__ W, \
                                   __global const float* __restrict__ X, \
                                   uint o0, uint o1, uint o2, uint o3, uint o4, \
                                   uint nb, uint K, uint k_slice, uint k_par, \
                                   float* a0, float* a1, float* a2, float* a3, float* a4) { \
  (void)o1; (void)o2; (void)o3; (void)o4; \
  const uint kb16 = ((K + 15u) & ~15u) >> 4; \
  __global const uint* p1_nb = (__global const uint*)W + ((ulong)nb * (ulong)kb16) * 64ul; \
  const uint full_kb16 = K >> 4; \
  const uint active_kb16 = (K + 15u) >> 4; \
  float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f, r4 = 0.0f; \
  for (uint kb = k_slice; kb < full_kb16; kb += k_par) { \
    const uint8 w = intel_sub_group_block_read8(p1_nb + kb * 64u); \
    const uint k4 = kb << 2; \
    { const float4 f = (float4)(convert_float2(as_half2(w.s0)), convert_float2(as_half2(w.s1))); APPLY_F4_##BM(f, k4 + 0u, r0, r1, r2, r3, r4); } \
    { const float4 f = (float4)(convert_float2(as_half2(w.s2)), convert_float2(as_half2(w.s3))); APPLY_F4_##BM(f, k4 + 1u, r0, r1, r2, r3, r4); } \
    { const float4 f = (float4)(convert_float2(as_half2(w.s4)), convert_float2(as_half2(w.s5))); APPLY_F4_##BM(f, k4 + 2u, r0, r1, r2, r3, r4); } \
    { const float4 f = (float4)(convert_float2(as_half2(w.s6)), convert_float2(as_half2(w.s7))); APPLY_F4_##BM(f, k4 + 3u, r0, r1, r2, r3, r4); } \
  } \
  if (k_slice == 0u && active_kb16 > full_kb16) { \
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f, t4 = 0.0f; \
    mtp_fp16_m##BM(W, X, o0, o1, o2, o3, o4, nb, K, full_kb16, active_kb16, &t0, &t1, &t2, &t3, &t4); \
    r0 += t0; \
    if ((BM) > 1) r1 += t1; \
    if ((BM) > 2) r2 += t2; \
    if ((BM) > 3) r3 += t3; \
    if ((BM) > 4) r4 += t4; \
  } \
  *a0 = r0; *a1 = r1; *a2 = r2; *a3 = r3; *a4 = r4; \
}

DEFINE_MTP_STRIDED_FP16_BM(1)
DEFINE_MTP_STRIDED_FP16_BM(2)
DEFINE_MTP_STRIDED_FP16_BM(3)
DEFINE_MTP_STRIDED_FP16_BM(4)
DEFINE_MTP_STRIDED_FP16_BM(5)

inline void mtp_sg8_strided_dispatch(__global const uchar* __restrict__ W,
                                     __global const float* __restrict__ X,
                                     uint o0, uint o1, uint o2, uint o3, uint o4,
                                     uint cnt, uint dtype, uint nb_cnt, uint nb, uint lane,
                                     uint K, uint gs_shift, uint has_zp,
                                     uint k_slice, uint k_par,
                                     float* a0, float* a1, float* a2, float* a3, float* a4) {
  if (dtype == 4u) {
    if      (cnt == 1u) mtp_strided_w4_m1(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, gs_shift, has_zp, k_slice, k_par, a0, a1, a2, a3, a4);
    else if (cnt == 2u) mtp_strided_w4_m2(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, gs_shift, has_zp, k_slice, k_par, a0, a1, a2, a3, a4);
    else if (cnt == 3u) mtp_strided_w4_m3(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, gs_shift, has_zp, k_slice, k_par, a0, a1, a2, a3, a4);
    else if (cnt == 4u) mtp_strided_w4_m4(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, gs_shift, has_zp, k_slice, k_par, a0, a1, a2, a3, a4);
    else                mtp_strided_w4_m5(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, gs_shift, has_zp, k_slice, k_par, a0, a1, a2, a3, a4);
  } else if (dtype == 2u) {
    if      (cnt == 1u) mtp_strided_w8_m1(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, gs_shift, k_slice, k_par, a0, a1, a2, a3, a4);
    else if (cnt == 2u) mtp_strided_w8_m2(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, gs_shift, k_slice, k_par, a0, a1, a2, a3, a4);
    else if (cnt == 3u) mtp_strided_w8_m3(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, gs_shift, k_slice, k_par, a0, a1, a2, a3, a4);
    else if (cnt == 4u) mtp_strided_w8_m4(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, gs_shift, k_slice, k_par, a0, a1, a2, a3, a4);
    else                mtp_strided_w8_m5(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, gs_shift, k_slice, k_par, a0, a1, a2, a3, a4);
  } else if (dtype == 5u) {
    if      (cnt == 1u) mtp_strided_iq4_m1(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, k_slice, k_par, a0, a1, a2, a3, a4);
    else if (cnt == 2u) mtp_strided_iq4_m2(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, k_slice, k_par, a0, a1, a2, a3, a4);
    else if (cnt == 3u) mtp_strided_iq4_m3(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, k_slice, k_par, a0, a1, a2, a3, a4);
    else if (cnt == 4u) mtp_strided_iq4_m4(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, k_slice, k_par, a0, a1, a2, a3, a4);
    else                mtp_strided_iq4_m5(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, k_slice, k_par, a0, a1, a2, a3, a4);
  } else if (dtype == 6u) {
    if      (cnt == 1u) mtp_strided_q4k_m1(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, k_slice, k_par, a0, a1, a2, a3, a4);
    else if (cnt == 2u) mtp_strided_q4k_m2(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, k_slice, k_par, a0, a1, a2, a3, a4);
    else if (cnt == 3u) mtp_strided_q4k_m3(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, k_slice, k_par, a0, a1, a2, a3, a4);
    else if (cnt == 4u) mtp_strided_q4k_m4(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, k_slice, k_par, a0, a1, a2, a3, a4);
    else                mtp_strided_q4k_m5(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, k_slice, k_par, a0, a1, a2, a3, a4);
  } else if (dtype == 7u) {
    if      (cnt == 1u) mtp_strided_q5k_m1(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, k_slice, k_par, a0, a1, a2, a3, a4);
    else if (cnt == 2u) mtp_strided_q5k_m2(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, k_slice, k_par, a0, a1, a2, a3, a4);
    else if (cnt == 3u) mtp_strided_q5k_m3(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, k_slice, k_par, a0, a1, a2, a3, a4);
    else if (cnt == 4u) mtp_strided_q5k_m4(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, k_slice, k_par, a0, a1, a2, a3, a4);
    else                mtp_strided_q5k_m5(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, k_slice, k_par, a0, a1, a2, a3, a4);
  } else if (dtype == 8u) {
    if      (cnt == 1u) mtp_strided_q6k_m1(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, k_slice, k_par, a0, a1, a2, a3, a4);
    else if (cnt == 2u) mtp_strided_q6k_m2(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, k_slice, k_par, a0, a1, a2, a3, a4);
    else if (cnt == 3u) mtp_strided_q6k_m3(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, k_slice, k_par, a0, a1, a2, a3, a4);
    else if (cnt == 4u) mtp_strided_q6k_m4(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, k_slice, k_par, a0, a1, a2, a3, a4);
    else                mtp_strided_q6k_m5(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, k_slice, k_par, a0, a1, a2, a3, a4);
  } else if (dtype == 1u) {
    if      (cnt == 1u) mtp_strided_fp16_m1(W, X, o0, o1, o2, o3, o4, nb, K, k_slice, k_par, a0, a1, a2, a3, a4);
    else if (cnt == 2u) mtp_strided_fp16_m2(W, X, o0, o1, o2, o3, o4, nb, K, k_slice, k_par, a0, a1, a2, a3, a4);
    else if (cnt == 3u) mtp_strided_fp16_m3(W, X, o0, o1, o2, o3, o4, nb, K, k_slice, k_par, a0, a1, a2, a3, a4);
    else if (cnt == 4u) mtp_strided_fp16_m4(W, X, o0, o1, o2, o3, o4, nb, K, k_slice, k_par, a0, a1, a2, a3, a4);
    else                mtp_strided_fp16_m5(W, X, o0, o1, o2, o3, o4, nb, K, k_slice, k_par, a0, a1, a2, a3, a4);
  }
}

inline float mtp_pick5(uint j, float v0, float v1, float v2, float v3, float v4) {
  if (j == 0u) return v0;
  if (j == 1u) return v1;
  if (j == 2u) return v2;
  if (j == 3u) return v3;
  return v4;
}

// ============================================================================
// 8. Intra-WG k_par SG=16 FP32 Small-M MatMul (Router & HC — ZERO Split-K!)
//    Grid: (X = row_groups), local_x = rows_per_wg * k_par * 16, M in 1..5
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void mtp_small_m_matmul_fp32(__global const uchar* __restrict__ W_raw,
                                      __global const float* __restrict__ A,
                                      __global float* __restrict__ C,
                                      uint M,
                                      uint N,
                                      uint K,
                                      uint gs_shift,
                                      uint has_zp,
                                      uint k_par) {
  (void)gs_shift; (void)has_zp;
  __local float red[16];
  const uint sg_id = get_sub_group_id();
  const uint sg_lane = get_sub_group_local_id();
  const uint total_sgs = get_local_size(0) >> 4;
  const uint rows_per_wg = total_sgs / k_par;
  const uint local_row = sg_id / k_par;
  const uint k_slice = sg_id - local_row * k_par;
  const uint row = get_group_id(0) * rows_per_wg + local_row;

  const uint total_k4 = K >> 2;
  const uint k4_step = k_par << 4;
  const uint o0 = 0u;
  const uint o1 = (M > 1u) ? K : 0u;
  const uint o2 = (M > 2u) ? (2u * K) : 0u;
  const uint o3 = (M > 3u) ? (3u * K) : 0u;
  const uint o4 = (M > 4u) ? (4u * K) : 0u;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
  if (row < N) {
    __global const float* rptr = ((__global const float*)W_raw) + (ulong)row * (ulong)K;
    const uint k4_init = (k_slice << 4) + sg_lane;
    if (M == 4u) {
      #pragma unroll 2
      for (uint k4 = k4_init; k4 < total_k4; k4 += k4_step) {
        const float4 wv = vload4(k4, rptr);
        a0 += dot(wv, vload4(k4, A + o0));
        a1 += dot(wv, vload4(k4, A + o1));
        a2 += dot(wv, vload4(k4, A + o2));
        a3 += dot(wv, vload4(k4, A + o3));
      }
    } else if (M == 3u) {
      #pragma unroll 2
      for (uint k4 = k4_init; k4 < total_k4; k4 += k4_step) {
        const float4 wv = vload4(k4, rptr);
        a0 += dot(wv, vload4(k4, A + o0));
        a1 += dot(wv, vload4(k4, A + o1));
        a2 += dot(wv, vload4(k4, A + o2));
      }
    } else if (M == 2u) {
      #pragma unroll 2
      for (uint k4 = k4_init; k4 < total_k4; k4 += k4_step) {
        const float4 wv = vload4(k4, rptr);
        a0 += dot(wv, vload4(k4, A + o0));
        a1 += dot(wv, vload4(k4, A + o1));
      }
    } else if (M == 5u) {
      for (uint k4 = k4_init; k4 < total_k4; k4 += k4_step) {
        const float4 wv = vload4(k4, rptr);
        a0 += dot(wv, vload4(k4, A + o0));
        a1 += dot(wv, vload4(k4, A + o1));
        a2 += dot(wv, vload4(k4, A + o2));
        a3 += dot(wv, vload4(k4, A + o3));
        a4 += dot(wv, vload4(k4, A + o4));
      }
    } else {
      #pragma unroll 4
      for (uint k4 = k4_init; k4 < total_k4; k4 += k4_step) {
        const float4 wv = vload4(k4, rptr);
        a0 += dot(wv, vload4(k4, A));
      }
    }

    if (k_slice == 0u && sg_lane == 0u) {
      for (uint k = total_k4 << 2; k < K; ++k) {
        const float wv = rptr[k];
        a0 = fma(wv, A[o0 + k], a0);
        if (M > 1u) a1 = fma(wv, A[o1 + k], a1);
        if (M > 2u) a2 = fma(wv, A[o2 + k], a2);
        if (M > 3u) a3 = fma(wv, A[o3 + k], a3);
        if (M > 4u) a4 = fma(wv, A[o4 + k], a4);
      }
    }
  }

  a0 = sub_group_reduce_add(a0);
  if (M > 1u) a1 = sub_group_reduce_add(a1);
  if (M > 2u) a2 = sub_group_reduce_add(a2);
  if (M > 3u) a3 = sub_group_reduce_add(a3);
  if (M > 4u) a4 = sub_group_reduce_add(a4);

  if (k_par == 1u) {
    if (row < N && sg_lane == 0u) {
      C[(ulong)row] = a0;
      if (M > 1u) C[(ulong)N + (ulong)row] = a1;
      if (M > 2u) C[2ul * (ulong)N + (ulong)row] = a2;
      if (M > 3u) C[3ul * (ulong)N + (ulong)row] = a3;
      if (M > 4u) C[4ul * (ulong)N + (ulong)row] = a4;
    }
  } else {
    for (uint j = 0u; j < M; ++j) {
      if (sg_lane == 0u) red[sg_id] = mtp_pick5(j, a0, a1, a2, a3, a4);
      barrier(CLK_LOCAL_MEM_FENCE);
      if (row < N && k_slice == 0u && sg_lane == 0u) {
        const uint base = local_row * k_par;
        float s = red[base];
        for (uint k = 1u; k < k_par; ++k) s += red[base + k];
        C[(ulong)j * (ulong)N + (ulong)row] = s;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }
}

// FP32 Expert-Union kernels (ZERO-SLM SG=16 vload4)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void mtp_eu_gate_up_swiglu_fp32(__global const uchar* __restrict__ W_gate_exps,
                                         __global const uchar* __restrict__ W_up_exps,
                                         uint gs_shift,
                                         uint has_zp,
                                         ulong gate_stride,
                                         ulong up_stride,
                                         __global const uint* __restrict__ unique_expert_ids,
                                         __global const uint* __restrict__ unique_pair_offsets,
                                         __global const uint* __restrict__ unique_pair_counts,
                                         __global const uint* __restrict__ sorted_token_ids,
                                         __global const uint* __restrict__ num_unique_dev,
                                         __global const float* __restrict__ X,
                                         __global float* __restrict__ mid_out,
                                         uint inter_dim,
                                         uint hidden_size) {
  (void)gs_shift; (void)has_zp;
  const uint u_idx = get_group_id(1);
  if (u_idx >= num_unique_dev[0]) return;
  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint n = get_group_id(0) * (get_local_size(0) >> 4) + sg_id;
  if (n >= inter_dim) return;

  const uint e = unique_expert_ids[u_idx];
  const uint p0 = unique_pair_offsets[u_idx];
  const uint total_cnt = unique_pair_counts[u_idx];
  __global const float* wg_row = ((__global const float*)(W_gate_exps + (ulong)e * gate_stride)) + (ulong)n * (ulong)hidden_size;
  __global const float* wu_row = ((__global const float*)(W_up_exps + (ulong)e * up_stride)) + (ulong)n * (ulong)hidden_size;
  const uint total_k4 = hidden_size >> 2;

  for (uint j_base = 0u; j_base < total_cnt; j_base += 5u) {
    const uint cnt = min(5u, total_cnt - j_base);
    const uint o0 = sorted_token_ids[p0 + j_base + 0u] * hidden_size;
    const uint o1 = (cnt > 1u) ? (sorted_token_ids[p0 + j_base + 1u] * hidden_size) : o0;
    const uint o2 = (cnt > 2u) ? (sorted_token_ids[p0 + j_base + 2u] * hidden_size) : o0;
    const uint o3 = (cnt > 3u) ? (sorted_token_ids[p0 + j_base + 3u] * hidden_size) : o0;
    const uint o4 = (cnt > 4u) ? (sorted_token_ids[p0 + j_base + 4u] * hidden_size) : o0;

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f, u4 = 0.0f;
    for (uint k4 = lane; k4 < total_k4; k4 += 16u) {
      const float4 gw = vload4(k4, wg_row);
      const float4 uw = vload4(k4, wu_row);
      { const float4 xv = vload4(k4, X + o0); g0 += dot(gw, xv); u0 += dot(uw, xv); }
      if (cnt > 1u) { const float4 xv = vload4(k4, X + o1); g1 += dot(gw, xv); u1 += dot(uw, xv); }
      if (cnt > 2u) { const float4 xv = vload4(k4, X + o2); g2 += dot(gw, xv); u2 += dot(uw, xv); }
      if (cnt > 3u) { const float4 xv = vload4(k4, X + o3); g3 += dot(gw, xv); u3 += dot(uw, xv); }
      if (cnt > 4u) { const float4 xv = vload4(k4, X + o4); g4 += dot(gw, xv); u4 += dot(uw, xv); }
    }
    if (lane == 0u) {
      for (uint k = total_k4 << 2; k < hidden_size; ++k) {
        const float gw = wg_row[k], uw = wu_row[k];
        { const float xv = X[o0 + k]; g0 = fma(gw, xv, g0); u0 = fma(uw, xv, u0); }
        if (cnt > 1u) { const float xv = X[o1 + k]; g1 = fma(gw, xv, g1); u1 = fma(uw, xv, u1); }
        if (cnt > 2u) { const float xv = X[o2 + k]; g2 = fma(gw, xv, g2); u2 = fma(uw, xv, u2); }
        if (cnt > 3u) { const float xv = X[o3 + k]; g3 = fma(gw, xv, g3); u3 = fma(uw, xv, u3); }
        if (cnt > 4u) { const float xv = X[o4 + k]; g4 = fma(gw, xv, g4); u4 = fma(uw, xv, u4); }
      }
    }
    g0 = sub_group_reduce_add(g0); u0 = sub_group_reduce_add(u0);
    if (cnt > 1u) { g1 = sub_group_reduce_add(g1); u1 = sub_group_reduce_add(u1); }
    if (cnt > 2u) { g2 = sub_group_reduce_add(g2); u2 = sub_group_reduce_add(u2); }
    if (cnt > 3u) { g3 = sub_group_reduce_add(g3); u3 = sub_group_reduce_add(u3); }
    if (cnt > 4u) { g4 = sub_group_reduce_add(g4); u4 = sub_group_reduce_add(u4); }
    if (lane == 0u) {
      mid_out[(ulong)(p0 + j_base + 0u) * (ulong)inter_dim + (ulong)n] = mtp_silu(g0) * u0;
      if (cnt > 1u) mid_out[(ulong)(p0 + j_base + 1u) * (ulong)inter_dim + (ulong)n] = mtp_silu(g1) * u1;
      if (cnt > 2u) mid_out[(ulong)(p0 + j_base + 2u) * (ulong)inter_dim + (ulong)n] = mtp_silu(g2) * u2;
      if (cnt > 3u) mid_out[(ulong)(p0 + j_base + 3u) * (ulong)inter_dim + (ulong)n] = mtp_silu(g3) * u3;
      if (cnt > 4u) mid_out[(ulong)(p0 + j_base + 4u) * (ulong)inter_dim + (ulong)n] = mtp_silu(g4) * u4;
    }
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void mtp_eu_down_fp32(__global const uchar* __restrict__ W_down_exps,
                               uint gs_shift,
                               uint has_zp,
                               ulong down_stride,
                               __global const uint* __restrict__ unique_expert_ids,
                               __global const uint* __restrict__ unique_pair_offsets,
                               __global const uint* __restrict__ unique_pair_counts,
                               __global const uint* __restrict__ num_unique_dev,
                               __global const float* __restrict__ mid_in,
                               __global float* __restrict__ exp_out,
                               uint hidden_size,
                               uint inter_dim) {
  (void)gs_shift; (void)has_zp;
  const uint u_idx = get_group_id(1);
  if (u_idx >= num_unique_dev[0]) return;
  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint n = get_group_id(0) * (get_local_size(0) >> 4) + sg_id;
  if (n >= hidden_size) return;

  const uint e = unique_expert_ids[u_idx];
  const uint p0 = unique_pair_offsets[u_idx];
  const uint total_cnt = unique_pair_counts[u_idx];
  __global const float* wd_row = ((__global const float*)(W_down_exps + (ulong)e * down_stride)) + (ulong)n * (ulong)inter_dim;
  const uint total_k4 = inter_dim >> 2;

  for (uint j_base = 0u; j_base < total_cnt; j_base += 5u) {
    const uint cnt = min(5u, total_cnt - j_base);
    const uint o0 = (p0 + j_base + 0u) * inter_dim;
    const uint o1 = (cnt > 1u) ? ((p0 + j_base + 1u) * inter_dim) : o0;
    const uint o2 = (cnt > 2u) ? ((p0 + j_base + 2u) * inter_dim) : o0;
    const uint o3 = (cnt > 3u) ? ((p0 + j_base + 3u) * inter_dim) : o0;
    const uint o4 = (cnt > 4u) ? ((p0 + j_base + 4u) * inter_dim) : o0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
    for (uint k4 = lane; k4 < total_k4; k4 += 16u) {
      const float4 wv = vload4(k4, wd_row);
      a0 += dot(wv, vload4(k4, mid_in + o0));
      if (cnt > 1u) a1 += dot(wv, vload4(k4, mid_in + o1));
      if (cnt > 2u) a2 += dot(wv, vload4(k4, mid_in + o2));
      if (cnt > 3u) a3 += dot(wv, vload4(k4, mid_in + o3));
      if (cnt > 4u) a4 += dot(wv, vload4(k4, mid_in + o4));
    }
    if (lane == 0u) {
      for (uint k = total_k4 << 2; k < inter_dim; ++k) {
        const float wv = wd_row[k];
        a0 = fma(wv, mid_in[o0 + k], a0);
        if (cnt > 1u) a1 = fma(wv, mid_in[o1 + k], a1);
        if (cnt > 2u) a2 = fma(wv, mid_in[o2 + k], a2);
        if (cnt > 3u) a3 = fma(wv, mid_in[o3 + k], a3);
        if (cnt > 4u) a4 = fma(wv, mid_in[o4 + k], a4);
      }
    }
    a0 = sub_group_reduce_add(a0);
    if (cnt > 1u) a1 = sub_group_reduce_add(a1);
    if (cnt > 2u) a2 = sub_group_reduce_add(a2);
    if (cnt > 3u) a3 = sub_group_reduce_add(a3);
    if (cnt > 4u) a4 = sub_group_reduce_add(a4);
    if (lane == 0u) {
      exp_out[(ulong)(p0 + j_base + 0u) * (ulong)hidden_size + (ulong)n] = a0;
      if (cnt > 1u) exp_out[(ulong)(p0 + j_base + 1u) * (ulong)hidden_size + (ulong)n] = a1;
      if (cnt > 2u) exp_out[(ulong)(p0 + j_base + 2u) * (ulong)hidden_size + (ulong)n] = a2;
      if (cnt > 3u) exp_out[(ulong)(p0 + j_base + 3u) * (ulong)hidden_size + (ulong)n] = a3;
      if (cnt > 4u) exp_out[(ulong)(p0 + j_base + 4u) * (ulong)hidden_size + (ulong)n] = a4;
    }
  }
}

// ============================================================================
// 9. Per-DType 256B SG=8 Small-M MatMul, Sequential Expert-Union MoE,
//    and Fused Small-M HC Down+SiLU+Split / HC Up+Mix+Collapse Kernels
// ============================================================================

// Ticket 25: `mtp_small_m_matmul_wide_<dtype>` (inside the macro below) is the wide-M (M > 5)
// variant of `mtp_small_m_matmul_<dtype>`. ONE launch walks the rows in chunks of 5 inside each
// work-group, so a work-group reads its weight slice from DRAM once and serves the later chunks
// from cache, instead of the host re-launching (and re-reading all of W) per 5-row chunk.
// Per-row arithmetic is the SAME mtp_sg8_strided_dispatch call with the SAME chunk sizes
// (5,5,..,rem) and the same k_par/geometry as the host-chunked path, so the result is
// bit-identical to ceil(M/5) chunked launches (tests/mtp/test_gpu_mtp_wide.cpp).
// NOTE: never put a `//` comment inside the macro body: every line ends in a continuation
// backslash, so the comment would swallow the following line (it already ate an attribute once).
#define DEFINE_MTP_SG8_KERNELS_IMPL(TAG, DTYPE_CONST, DISPATCH)                                       \
  __attribute__((intel_reqd_sub_group_size(8)))                                                 \
  __kernel void mtp_small_m_matmul_##TAG(__global const uchar* __restrict__ W,                  \
                                         __global const float* __restrict__ A,                  \
                                         __global float* __restrict__ C,                        \
                                         uint M,                                                \
                                         uint N,                                                \
                                         uint K,                                                \
                                         uint gs_shift,                                         \
                                         uint has_zp,                                           \
                                         uint k_par) {                                          \
    __local float red[32 * 8];                                                                  \
    const uint sg_id = get_sub_group_id();                                                      \
    const uint lane = get_sub_group_local_id();                                                 \
    const uint total_sgs = get_local_size(0) >> 3;                                              \
    const uint nb_per_wg = total_sgs / k_par;                                                   \
    const uint local_nb = sg_id / k_par;                                                        \
    const uint k_slice = sg_id - local_nb * k_par;                                              \
    const uint nb = get_group_id(0) * nb_per_wg + local_nb;                                     \
    const uint nb_cnt = (N + 7u) >> 3;                                                          \
    const uint o0 = 0u;                                                                         \
    const uint o1 = (M > 1u) ? K : 0u;                                                          \
    const uint o2 = (M > 2u) ? (2u * K) : 0u;                                                   \
    const uint o3 = (M > 3u) ? (3u * K) : 0u;                                                   \
    const uint o4 = (M > 4u) ? (4u * K) : 0u;                                                   \
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;                                \
    if (nb < nb_cnt) {                                                                          \
      DISPATCH(W, A, o0, o1, o2, o3, o4, M, DTYPE_CONST, nb_cnt, nb, lane,                       \
                               K, gs_shift, has_zp, k_slice, k_par,                             \
                               &a0, &a1, &a2, &a3, &a4);                                        \
    }                                                                                           \
    const uint n = nb * 8u + lane;                                                              \
    if (k_par == 1u) {                                                                          \
      if (n < N) {                                                                              \
        C[(ulong)n] = a0;                                                                       \
        if (M > 1u) C[(ulong)N + (ulong)n] = a1;                                                \
        if (M > 2u) C[2ul * (ulong)N + (ulong)n] = a2;                                          \
        if (M > 3u) C[3ul * (ulong)N + (ulong)n] = a3;                                          \
        if (M > 4u) C[4ul * (ulong)N + (ulong)n] = a4;                                          \
      }                                                                                         \
    } else {                                                                                    \
      for (uint j = 0u; j < M; ++j) {                                                           \
        red[sg_id * 8u + lane] = mtp_pick5(j, a0, a1, a2, a3, a4);                              \
        barrier(CLK_LOCAL_MEM_FENCE);                                                           \
        if (nb < nb_cnt && k_slice == 0u && n < N) {                                            \
          const uint base = local_nb * k_par;                                                   \
          float s = red[base * 8u + lane];                                                      \
          for (uint k = 1u; k < k_par; ++k) s += red[(base + k) * 8u + lane];                   \
          C[(ulong)j * (ulong)N + (ulong)n] = s;                                                \
        }                                                                                       \
        barrier(CLK_LOCAL_MEM_FENCE);                                                           \
      }                                                                                         \
    }                                                                                           \
  }                                                                                             \
                                                                                                \
  __attribute__((intel_reqd_sub_group_size(8)))                                                 \
  __kernel void mtp_small_m_matmul_wide_##TAG(__global const uchar* __restrict__ W,             \
                                              __global const float* __restrict__ A,             \
                                              __global float* __restrict__ C,                   \
                                              uint M,                                           \
                                              uint N,                                           \
                                              uint K,                                           \
                                              uint gs_shift,                                    \
                                              uint has_zp,                                      \
                                              uint k_par) {                                     \
    __local float red[32 * 8];                                                                  \
    const uint sg_id = get_sub_group_id();                                                      \
    const uint lane = get_sub_group_local_id();                                                 \
    const uint total_sgs = get_local_size(0) >> 3;                                              \
    const uint nb_per_wg = total_sgs / k_par;                                                   \
    const uint local_nb = sg_id / k_par;                                                        \
    const uint k_slice = sg_id - local_nb * k_par;                                              \
    const uint nb = get_group_id(0) * nb_per_wg + local_nb;                                     \
    const uint nb_cnt = (N + 7u) >> 3;                                                          \
    const uint n = nb * 8u + lane;                                                              \
    for (uint j0 = 0u; j0 < M; j0 += 5u) {                                                      \
      const uint cnt = min(5u, M - j0);                                                         \
      __global const float* Ac = A + (ulong)j0 * (ulong)K;                                      \
      __global float* Cc = C + (ulong)j0 * (ulong)N;                                            \
      const uint o0 = 0u;                                                                       \
      const uint o1 = (cnt > 1u) ? K : 0u;                                                      \
      const uint o2 = (cnt > 2u) ? (2u * K) : 0u;                                               \
      const uint o3 = (cnt > 3u) ? (3u * K) : 0u;                                               \
      const uint o4 = (cnt > 4u) ? (4u * K) : 0u;                                               \
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;                              \
      if (nb < nb_cnt) {                                                                        \
        DISPATCH(W, Ac, o0, o1, o2, o3, o4, cnt, DTYPE_CONST, nb_cnt, nb, lane,                   \
                                 K, gs_shift, has_zp, k_slice, k_par,                           \
                                 &a0, &a1, &a2, &a3, &a4);                                      \
      }                                                                                         \
      if (k_par == 1u) {                                                                        \
        if (n < N) {                                                                            \
          Cc[(ulong)n] = a0;                                                                    \
          if (cnt > 1u) Cc[(ulong)N + (ulong)n] = a1;                                           \
          if (cnt > 2u) Cc[2ul * (ulong)N + (ulong)n] = a2;                                     \
          if (cnt > 3u) Cc[3ul * (ulong)N + (ulong)n] = a3;                                     \
          if (cnt > 4u) Cc[4ul * (ulong)N + (ulong)n] = a4;                                     \
        }                                                                                       \
      } else {                                                                                  \
        for (uint j = 0u; j < cnt; ++j) {                                                       \
          red[sg_id * 8u + lane] = mtp_pick5(j, a0, a1, a2, a3, a4);                            \
          barrier(CLK_LOCAL_MEM_FENCE);                                                         \
          if (nb < nb_cnt && k_slice == 0u && n < N) {                                          \
            const uint base = local_nb * k_par;                                                 \
            float s = red[base * 8u + lane];                                                    \
            for (uint k = 1u; k < k_par; ++k) s += red[(base + k) * 8u + lane];                 \
            Cc[(ulong)j * (ulong)N + (ulong)n] = s;                                             \
          }                                                                                     \
          barrier(CLK_LOCAL_MEM_FENCE);                                                         \
        }                                                                                       \
      }                                                                                         \
    }                                                                                           \
  }                                                                                             \
                                                                                                \
  __attribute__((intel_reqd_sub_group_size(8)))                                                 \
  __kernel void mtp_eu_gate_up_swiglu_##TAG(                                                    \
      __global const uchar* __restrict__ W_gate_exps,                                           \
      __global const uchar* __restrict__ W_up_exps,                                             \
      uint gs_shift,                                                                            \
      uint has_zp,                                                                              \
      ulong gate_stride,                                                                        \
      ulong up_stride,                                                                          \
      __global const uint* __restrict__ unique_expert_ids,                                      \
      __global const uint* __restrict__ unique_pair_offsets,                                    \
      __global const uint* __restrict__ unique_pair_counts,                                     \
      __global const uint* __restrict__ sorted_token_ids,                                       \
      __global const uint* __restrict__ num_unique_dev,                                         \
      __global const float* __restrict__ X,                                                     \
      __global float* __restrict__ mid_out,                                                     \
      uint inter_dim,                                                                           \
      uint hidden_size,                                                                         \
      uint k_par) {                                                                             \
    (void)k_par;                                                                                \
    const uint u_idx = get_group_id(1);                                                         \
    if (u_idx >= num_unique_dev[0]) return;                                                     \
    const uint sg_id = get_sub_group_id();                                                      \
    const uint lane = get_sub_group_local_id();                                                 \
    const uint nb_per_wg = get_local_size(0) >> 3;                                              \
    const uint nb = get_group_id(0) * nb_per_wg + sg_id;                                        \
    const uint nb_cnt = (inter_dim + 7u) >> 3;                                                  \
    if (nb >= nb_cnt) return;                                                                   \
    const uint n = nb * 8u + lane;                                                              \
    const uint e = unique_expert_ids[u_idx];                                                    \
    const uint p0 = unique_pair_offsets[u_idx];                                                 \
    const uint total_cnt = unique_pair_counts[u_idx];                                           \
    __global const uchar* wg_ptr = W_gate_exps + (ulong)e * gate_stride;                        \
    __global const uchar* wu_ptr = W_up_exps + (ulong)e * up_stride;                            \
    for (uint j_base = 0u; j_base < total_cnt; j_base += 5u) {                                  \
      const uint cnt = min(5u, total_cnt - j_base);                                             \
      const uint o0 = sorted_token_ids[p0 + j_base + 0u] * hidden_size;                         \
      const uint o1 = (cnt > 1u) ? (sorted_token_ids[p0 + j_base + 1u] * hidden_size) : o0;     \
      const uint o2 = (cnt > 2u) ? (sorted_token_ids[p0 + j_base + 2u] * hidden_size) : o0;     \
      const uint o3 = (cnt > 3u) ? (sorted_token_ids[p0 + j_base + 3u] * hidden_size) : o0;     \
      const uint o4 = (cnt > 4u) ? (sorted_token_ids[p0 + j_base + 4u] * hidden_size) : o0;     \
      __attribute__((opencl_unroll_hint(1)))                                                    \
      for (uint pass = 0u; pass < 2u; ++pass) {                                                 \
        __global const uchar* w_ptr = (pass == 0u) ? wg_ptr : wu_ptr;                           \
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;                            \
        DISPATCH(w_ptr, X, o0, o1, o2, o3, o4, cnt, DTYPE_CONST,                                 \
                                 nb_cnt, nb, lane, hidden_size, gs_shift, has_zp,               \
                                 0u, 1u, &a0, &a1, &a2, &a3, &a4);                              \
        if (n < inter_dim) {                                                                    \
          if (pass == 0u) {                                                                     \
            mid_out[(ulong)(p0 + j_base + 0u) * (ulong)inter_dim + (ulong)n] = mtp_silu(a0);    \
            if (cnt > 1u) mid_out[(ulong)(p0 + j_base + 1u) * (ulong)inter_dim + (ulong)n] = mtp_silu(a1); \
            if (cnt > 2u) mid_out[(ulong)(p0 + j_base + 2u) * (ulong)inter_dim + (ulong)n] = mtp_silu(a2); \
            if (cnt > 3u) mid_out[(ulong)(p0 + j_base + 3u) * (ulong)inter_dim + (ulong)n] = mtp_silu(a3); \
            if (cnt > 4u) mid_out[(ulong)(p0 + j_base + 4u) * (ulong)inter_dim + (ulong)n] = mtp_silu(a4); \
          } else {                                                                              \
            mid_out[(ulong)(p0 + j_base + 0u) * (ulong)inter_dim + (ulong)n] *= a0;             \
            if (cnt > 1u) mid_out[(ulong)(p0 + j_base + 1u) * (ulong)inter_dim + (ulong)n] *= a1; \
            if (cnt > 2u) mid_out[(ulong)(p0 + j_base + 2u) * (ulong)inter_dim + (ulong)n] *= a2; \
            if (cnt > 3u) mid_out[(ulong)(p0 + j_base + 3u) * (ulong)inter_dim + (ulong)n] *= a3; \
            if (cnt > 4u) mid_out[(ulong)(p0 + j_base + 4u) * (ulong)inter_dim + (ulong)n] *= a4; \
          }                                                                                     \
        }                                                                                       \
      }                                                                                         \
    }                                                                                           \
  }                                                                                             \
                                                                                                \
  __attribute__((intel_reqd_sub_group_size(8)))                                                 \
  __kernel void mtp_eu_down_##TAG(                                                              \
      __global const uchar* __restrict__ W_down_exps,                                           \
      uint gs_shift,                                                                            \
      uint has_zp,                                                                              \
      ulong down_stride,                                                                        \
      __global const uint* __restrict__ unique_expert_ids,                                      \
      __global const uint* __restrict__ unique_pair_offsets,                                    \
      __global const uint* __restrict__ unique_pair_counts,                                     \
      __global const uint* __restrict__ num_unique_dev,                                         \
      __global const float* __restrict__ mid_in,                                                \
      __global float* __restrict__ exp_out,                                                     \
      uint hidden_size,                                                                         \
      uint inter_dim,                                                                           \
      uint k_par) {                                                                             \
    (void)k_par;                                                                                \
    const uint u_idx = get_group_id(1);                                                         \
    if (u_idx >= num_unique_dev[0]) return;                                                     \
    const uint sg_id = get_sub_group_id();                                                      \
    const uint lane = get_sub_group_local_id();                                                 \
    const uint nb_per_wg = get_local_size(0) >> 3;                                              \
    const uint nb = get_group_id(0) * nb_per_wg + sg_id;                                        \
    const uint nb_cnt = (hidden_size + 7u) >> 3;                                                \
    if (nb >= nb_cnt) return;                                                                   \
    const uint n = nb * 8u + lane;                                                              \
    const uint e = unique_expert_ids[u_idx];                                                    \
    const uint p0 = unique_pair_offsets[u_idx];                                                 \
    const uint total_cnt = unique_pair_counts[u_idx];                                           \
    __global const uchar* wd_ptr = W_down_exps + (ulong)e * down_stride;                        \
    for (uint j_base = 0u; j_base < total_cnt; j_base += 5u) {                                  \
      const uint cnt = min(5u, total_cnt - j_base);                                             \
      const uint o0 = (p0 + j_base + 0u) * inter_dim;                                           \
      const uint o1 = (cnt > 1u) ? ((p0 + j_base + 1u) * inter_dim) : o0;                       \
      const uint o2 = (cnt > 2u) ? ((p0 + j_base + 2u) * inter_dim) : o0;                       \
      const uint o3 = (cnt > 3u) ? ((p0 + j_base + 3u) * inter_dim) : o0;                       \
      const uint o4 = (cnt > 4u) ? ((p0 + j_base + 4u) * inter_dim) : o0;                       \
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;                              \
      DISPATCH(wd_ptr, mid_in, o0, o1, o2, o3, o4, cnt, DTYPE_CONST,                         \
                               nb_cnt, nb, lane, inter_dim, gs_shift, has_zp,                   \
                               0u, 1u, &a0, &a1, &a2, &a3, &a4);                                \
      if (n < hidden_size) {                                                                    \
        exp_out[(ulong)(p0 + j_base + 0u) * (ulong)hidden_size + (ulong)n] = a0;                \
        if (cnt > 1u) exp_out[(ulong)(p0 + j_base + 1u) * (ulong)hidden_size + (ulong)n] = a1;  \
        if (cnt > 2u) exp_out[(ulong)(p0 + j_base + 2u) * (ulong)hidden_size + (ulong)n] = a2;  \
        if (cnt > 3u) exp_out[(ulong)(p0 + j_base + 3u) * (ulong)hidden_size + (ulong)n] = a3;  \
        if (cnt > 4u) exp_out[(ulong)(p0 + j_base + 4u) * (ulong)hidden_size + (ulong)n] = a4;  \
      }                                                                                         \
    }                                                                                           \
  }                                                                                             \
                                                                                                \
  __attribute__((intel_reqd_sub_group_size(8)))                                                 \
  __kernel void mtp_hc_down_silu_split_##TAG(__global const uchar* __restrict__ W,              \
                                             __global const float* __restrict__ X,              \
                                             __global float* __restrict__ lo_out,               \
                                             __global float* __restrict__ inject_out,           \
                                             uint M,                                            \
                                             uint N,                                            \
                                             uint K,                                            \
                                             uint gs_shift,                                     \
                                             uint has_zp,                                       \
                                             uint hc_lowrank,                                   \
                                             uint hc_count) {                                   \
    __local float red[32 * 8];                                                                  \
    const uint k_par = get_local_size(0) >> 3;                                                  \
    const uint k_slice = get_sub_group_id();                                                    \
    const uint lane = get_sub_group_local_id();                                                 \
    const uint nb = get_group_id(0);                                                            \
    const uint nb_cnt = (N + 7u) >> 3;                                                          \
    const uint n = nb * 8u + lane;                                                              \
    const uint o0 = 0u;                                                                         \
    const uint o1 = (M > 1u) ? K : 0u;                                                          \
    const uint o2 = (M > 2u) ? (2u * K) : 0u;                                                   \
    const uint o3 = (M > 3u) ? (3u * K) : 0u;                                                   \
    const uint o4 = (M > 4u) ? (4u * K) : 0u;                                                   \
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;                                \
    if (nb < nb_cnt) {                                                                          \
      DISPATCH(W, X, o0, o1, o2, o3, o4, M, DTYPE_CONST, nb_cnt, nb, lane,                       \
                               K, gs_shift, has_zp, k_slice, k_par,                             \
                               &a0, &a1, &a2, &a3, &a4);                                        \
    }                                                                                           \
    const float inv_hc = 1.0f / (float)hc_count;                                                \
    for (uint j = 0u; j < M; ++j) {                                                             \
      float sum = mtp_pick5(j, a0, a1, a2, a3, a4);                                             \
      if (k_par > 1u) {                                                                         \
        red[k_slice * 8u + lane] = sum;                                                         \
        barrier(CLK_LOCAL_MEM_FENCE);                                                           \
        if (k_slice == 0u) {                                                                    \
          sum = red[lane];                                                                      \
          for (uint k = 1u; k < k_par; ++k) sum += red[k * 8u + lane];                          \
        }                                                                                       \
        barrier(CLK_LOCAL_MEM_FENCE);                                                           \
      }                                                                                         \
      if (nb < nb_cnt && k_slice == 0u && n < N) {                                              \
        const float v = sum * inv_hc;                                                           \
        if (n < hc_lowrank) {                                                                   \
          lo_out[(ulong)j * (ulong)hc_lowrank + (ulong)n] = mtp_silu(v);                        \
        } else if (inject_out != 0 && (n - hc_lowrank) < hc_count) {                            \
          inject_out[(ulong)j * (ulong)hc_count + (ulong)(n - hc_lowrank)] = v;                 \
        }                                                                                       \
      }                                                                                         \
    }                                                                                           \
  }                                                                                             \
                                                                                                \
  __attribute__((intel_reqd_sub_group_size(8)))                                                 \
  __kernel void mtp_hc_up_mix_collapse_##TAG(__global const uchar* __restrict__ W_up,           \
                                             __global const float* __restrict__ lo,             \
                                             __global const float* __restrict__ x_norm,         \
                                             __global float* __restrict__ mixed_out,            \
                                             uint M,                                            \
                                             uint D,                                            \
                                             uint K,                                            \
                                             uint gs_shift,                                     \
                                             uint has_zp,                                       \
                                             uint hc_count,                                     \
                                             uint k_par) {                                      \
    __local float red[32 * 8];                                                                  \
    const uint sg_id = get_sub_group_id();                                                      \
    const uint lane = get_sub_group_local_id();                                                 \
    const uint total_sgs = get_local_size(0) >> 3;                                              \
    const uint sgs_per_nbd = hc_count * k_par;                                                  \
    const uint nb_per_wg = total_sgs / sgs_per_nbd;                                             \
    const uint local_nb = sg_id / sgs_per_nbd;                                                  \
    const uint rem = sg_id - local_nb * sgs_per_nbd;                                            \
    const uint s = rem / k_par;                                                                 \
    const uint k_slice = rem - s * k_par;                                                       \
    const uint nb_d_cnt = D >> 3;                                                               \
    const uint nb_d = get_group_id(0) * nb_per_wg + local_nb;                                   \
    const uint nb_cnt = hc_count * nb_d_cnt;                                                    \
    const uint nb = s * nb_d_cnt + nb_d;                                                        \
    const uint d = nb_d * 8u + lane;                                                            \
    const uint o0 = 0u;                                                                         \
    const uint o1 = (M > 1u) ? K : 0u;                                                          \
    const uint o2 = (M > 2u) ? (2u * K) : 0u;                                                   \
    const uint o3 = (M > 3u) ? (3u * K) : 0u;                                                   \
    const uint o4 = (M > 4u) ? (4u * K) : 0u;                                                   \
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;                                \
    if (nb_d < nb_d_cnt) {                                                                      \
      DISPATCH(W_up, lo, o0, o1, o2, o3, o4, M, DTYPE_CONST, nb_cnt, nb, lane,                   \
                               K, gs_shift, has_zp, k_slice, k_par,                             \
                               &a0, &a1, &a2, &a3, &a4);                                        \
    }                                                                                           \
    const float inv_hc = 1.0f / (float)hc_count;                                                \
    const ulong flat = (ulong)hc_count * (ulong)D;                                              \
    for (uint j = 0u; j < M; ++j) {                                                             \
      float gv = mtp_pick5(j, a0, a1, a2, a3, a4);                                              \
      if (k_par > 1u) {                                                                         \
        red[sg_id * 8u + lane] = gv;                                                            \
        barrier(CLK_LOCAL_MEM_FENCE);                                                           \
        if (k_slice == 0u) {                                                                    \
          const uint base = (local_nb * sgs_per_nbd) + s * k_par;                               \
          gv = red[base * 8u + lane];                                                           \
          for (uint k = 1u; k < k_par; ++k) gv += red[(base + k) * 8u + lane];                  \
        }                                                                                       \
        barrier(CLK_LOCAL_MEM_FENCE);                                                           \
      }                                                                                         \
      if (k_slice == 0u) {                                                                      \
        const float term = (nb_d < nb_d_cnt)                                                    \
                               ? (x_norm[(ulong)j * flat + (ulong)s * (ulong)D + (ulong)d] *    \
                                  mtp_sigmoid(gv))                                              \
                               : 0.0f;                                                          \
        red[(local_nb * hc_count + s) * 8u + lane] = term;                                      \
      }                                                                                         \
      barrier(CLK_LOCAL_MEM_FENCE);                                                             \
      if (nb_d < nb_d_cnt && rem == 0u) {                                                       \
        const uint base = local_nb * hc_count;                                                  \
        float sum = red[base * 8u + lane];                                                      \
        for (uint h = 1u; h < hc_count; ++h) sum += red[(base + h) * 8u + lane];                \
        mixed_out[(ulong)j * (ulong)D + (ulong)d] = sum * inv_hc;                               \
      }                                                                                         \
      barrier(CLK_LOCAL_MEM_FENCE);                                                             \
    }                                                                                           \
  }

#define DEFINE_MTP_SG8_KERNELS(TAG, DTYPE_CONST, IS_FP16) \
  DEFINE_MTP_SG8_KERNELS_IMPL(TAG, DTYPE_CONST, mtp_sg8_strided_dispatch)

DEFINE_MTP_SG8_KERNELS(fp16_xe,   1u, 1)
DEFINE_MTP_SG8_KERNELS(w8_xe,     2u, 0)
DEFINE_MTP_SG8_KERNELS(iq4_xs_xe, 5u, 0)
DEFINE_MTP_SG8_KERNELS(q4_k_xe,   6u, 0)
DEFINE_MTP_SG8_KERNELS(q5_k_xe,   7u, 0)
DEFINE_MTP_SG8_KERNELS(q6_k_xe,   8u, 0)

// ============================================================================
// 10. Vectorized Atomic-Free Weighted Reduction across top_k slots per token
// ============================================================================
__kernel void mtp_expert_union_reduce_kernel(__global const float* __restrict__ exp_out,
                                             __global const float* __restrict__ expert_weights,
                                             __global const uint* __restrict__ inv_pair_pos,
                                             __global float* __restrict__ y_out,
                                             uint M,
                                             uint top_k,
                                             uint hidden_size) {
  const uint t = get_global_id(1);
  if (t >= M) return;
  const uint base = t * top_k;
  if ((hidden_size & 3u) == 0u) {
    const uint d4 = get_global_id(0);
    const uint h4 = hidden_size >> 2;
    if (d4 >= h4) return;
    float4 acc = (float4)(0.0f);
    for (uint s = 0u; s < top_k; ++s) {
      const uint pos = OPT_LOAD_U32(inv_pair_pos + base + s);
      if (pos == 0xFFFFFFFFu) continue;
      const float w = OPT_LOAD_F32(expert_weights + base + s);
      acc = fma((float4)(w), vload4(d4, exp_out + (ulong)pos * (ulong)hidden_size), acc);
    }
    vstore4(acc, d4, y_out + (ulong)t * (ulong)hidden_size);
  } else {
    const uint d = get_global_id(0);
    if (d >= hidden_size) return;
    float acc = 0.0f;
    for (uint s = 0u; s < top_k; ++s) {
      const uint pos = OPT_LOAD_U32(inv_pair_pos + base + s);
      if (pos == 0xFFFFFFFFu) continue;
      acc = fma(OPT_LOAD_F32(expert_weights + base + s),
                exp_out[(ulong)pos * (ulong)hidden_size + (ulong)d], acc);
    }
    y_out[(ulong)t * (ulong)hidden_size + (ulong)d] = acc;
  }
}

// ============================================================================
// 11. Batched Shared-KV GQA-8 Split-S QSA Verify Kernel (head_dim == 256)
//     Uses exact 256B intel_sub_group_block_read4 + 8 KiB double-buffered SLM +
//     log2-space native_exp2 4-token blocked softmax + block_write4 lane layout
//     consumed directly by `qsa_flash_decode_gqa8_reduce_kernel`.
//     Each WG owns 1 (h_kv, split) across ALL M tokens and ALL gqa_group Q heads
//     (local_x = M * gqa_group * 16 <= 1024; 32x KV reuse at M=4!).
//     Mutable arg 6 = pos0 (identical to qsa_flash_decode_gqa8_split_kernel).
// ============================================================================
inline float mtp_qk_dot_slm_u32(__local const uint* kr,
                                float2 q0, float2 q1, float2 q2, float2 q3,
                                float2 q4, float2 q5, float2 q6, float2 q7) {
  const uint4 kb0 = intel_sub_group_block_read4(kr);
  const uint4 kb1 = intel_sub_group_block_read4(kr + 64u);
  const float2 k0 = convert_float2(as_half2(kb0.x));
  const float2 k1 = convert_float2(as_half2(kb0.y));
  const float2 k2 = convert_float2(as_half2(kb0.z));
  const float2 k3 = convert_float2(as_half2(kb0.w));
  const float2 k4 = convert_float2(as_half2(kb1.x));
  const float2 k5 = convert_float2(as_half2(kb1.y));
  const float2 k6 = convert_float2(as_half2(kb1.z));
  const float2 k7 = convert_float2(as_half2(kb1.w));
  float p = 0.0f;
  p = fma(q0.x, k0.x, fma(q0.y, k0.y, p));
  p = fma(q1.x, k1.x, fma(q1.y, k1.y, p));
  p = fma(q2.x, k2.x, fma(q2.y, k2.y, p));
  p = fma(q3.x, k3.x, fma(q3.y, k3.y, p));
  p = fma(q4.x, k4.x, fma(q4.y, k4.y, p));
  p = fma(q5.x, k5.x, fma(q5.y, k5.y, p));
  p = fma(q6.x, k6.x, fma(q6.y, k6.y, p));
  p = fma(q7.x, k7.x, fma(q7.y, k7.y, p));
  return sub_group_reduce_add(p);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void mtp_qsa_flash_verify_gqa8_split_kernel(__global const float* __restrict__ q,
                                                     __global const half* __restrict__ k_cache_fp16,
                                                     __global const half* __restrict__ v_cache_fp16,
                                                     __global const uchar* __restrict__ visible_mask,
                                                     __global float* __restrict__ split_acc,
                                                     __global float2* __restrict__ split_ml,
                                                     uint pos0,
                                                     uint M,
                                                     uint num_q_heads,
                                                     uint num_kv_heads,
                                                     uint num_splits,
                                                     uint use_mask) {
  const uint wg = get_group_id(0);
  const uint split_id = wg % num_splits;
  const uint h_kv = wg / num_splits;
  if (h_kv >= num_kv_heads) return;

  const uint gqa_group = num_q_heads / num_kv_heads;
  const uint sg_id = get_sub_group_id();        // 0 .. M * gqa_group - 1
  const uint lane = get_sub_group_local_id();   // 0..15
  const uint t = sg_id / gqa_group;
  const uint h_local = sg_id - t * gqa_group;
  const bool q_active = (t < M) && (h_local < gqa_group);
  const uint h = h_kv * gqa_group + h_local;

  const uint seq_stride = pos0 + M;
  const uint total_blocks = (seq_stride + 3u) >> 2;
  const ulong ml_idx = ((ulong)(t * num_q_heads + h) * (ulong)num_splits) + (ulong)split_id;

  uint blk_start = 0u;
  uint stripe_end = 0u;
  uint stride_skip = 0u;
  if (total_blocks <= 1024u) {
    blk_start = (split_id * total_blocks) / num_splits;
    stripe_end = ((split_id + 1u) * total_blocks) / num_splits;
    stride_skip = total_blocks;
    if (blk_start >= stripe_end) {
      if (q_active && lane == 0u) {
        split_ml[ml_idx] = (float2)(-3.402823466e+38f, 0.0f);
      }
      return;
    }
  } else {
    blk_start = split_id * 8u;
    if (blk_start >= total_blocks) {
      if (q_active && lane == 0u) {
        split_ml[ml_idx] = (float2)(-3.402823466e+38f, 0.0f);
      }
      return;
    }
    stripe_end = min(blk_start + 8u, total_blocks);
    stride_skip = (num_splits - 1u) * 8u;
  }

  // Exact FP32 Q pre-scaled by (1/sqrt(256)) * log2(e) matching qsa_flash_decode_gqa8_split_kernel
  const float q_scale = 0.0625f * 1.4426950408889634f;
  const ulong q_dim = (ulong)num_q_heads * 256ul;
  const ulong kv_dim_u32 = (ulong)num_kv_heads * 128ul;

  float2 q0 = (float2)(0.0f), q1 = (float2)(0.0f), q2 = (float2)(0.0f), q3 = (float2)(0.0f);
  float2 q4 = (float2)(0.0f), q5 = (float2)(0.0f), q6 = (float2)(0.0f), q7 = (float2)(0.0f);
  if (q_active) {
    __global const float* qh = q + (ulong)t * q_dim + (ulong)h * 256ul;
    q0 = vload2(lane + 0u,   qh) * q_scale;
    q1 = vload2(lane + 16u,  qh) * q_scale;
    q2 = vload2(lane + 32u,  qh) * q_scale;
    q3 = vload2(lane + 48u,  qh) * q_scale;
    q4 = vload2(lane + 64u,  qh) * q_scale;
    q5 = vload2(lane + 80u,  qh) * q_scale;
    q6 = vload2(lane + 96u,  qh) * q_scale;
    q7 = vload2(lane + 112u, qh) * q_scale;
  }

  float2 a0 = (float2)(0.0f), a1 = (float2)(0.0f), a2 = (float2)(0.0f), a3 = (float2)(0.0f);
  float2 a4 = (float2)(0.0f), a5 = (float2)(0.0f), a6 = (float2)(0.0f), a7 = (float2)(0.0f);
  float m_val = -3.402823466e+38f;
  float l_val = 0.0f;

  // 8 KiB double-buffered SLM: 4 rows K + 4 rows V per ping-pong bank (shared across all M*8 SGs!)
  __local uint lK[2][4][128];
  __local uint lV[2][4][128];

  __global const uint* k_base_u = (__global const uint*)k_cache_fp16 + (ulong)h_kv * 128ul;
  __global const uint* v_base_u = (__global const uint*)v_cache_fp16 + (ulong)h_kv * 128ul;

  const uint load_row = sg_id & 3u;
  const bool is_loader = (sg_id < 8u);
  const bool load_v = (sg_id >= 4u);
  __global const uint* my_kv_base = load_v ? v_base_u : k_base_u;
  const uchar my_bit = (uchar)(1u << t);

  uint iter = 0u;
  uint blk = blk_start;
  while (blk < total_blocks) {
    const uint cur_blk = blk;
    ++blk;
    if (blk == stripe_end) {
      blk += stride_skip;
      stripe_end = min(blk + 8u, total_blocks);
    }

    const uint p_base = cur_blk << 2;
    const uint blk_len = min(4u, seq_stride - p_base);

    // Compute per-row token bitmasks in registers (uniform across WG, zero extra barrier!)
    uchar tm0 = 0, tm1 = 0, tm2 = 0, tm3 = 0;
    if (!use_mask) {
      if (p_base + 3u <= pos0) {
        const uchar all_m = (uchar)((1u << M) - 1u);
        tm0 = all_m; tm1 = all_m; tm2 = all_m; tm3 = all_m;
      } else {
        for (uint tt = 0u; tt < M; ++tt) {
          const uchar b = (uchar)(1u << tt);
          const uint lim = pos0 + tt;
          if (0u < blk_len && p_base + 0u <= lim) tm0 |= b;
          if (1u < blk_len && p_base + 1u <= lim) tm1 |= b;
          if (2u < blk_len && p_base + 2u <= lim) tm2 |= b;
          if (3u < blk_len && p_base + 3u <= lim) tm3 |= b;
        }
      }
    } else {
      for (uint tt = 0u; tt < M; ++tt) {
        const uchar b = (uchar)(1u << tt);
        const uint lim = pos0 + tt;
        __global const uchar* mk = visible_mask + (ulong)tt * (ulong)seq_stride + (ulong)p_base;
        if (0u < blk_len && p_base + 0u <= lim && mk[0] != 0) tm0 |= b;
        if (1u < blk_len && p_base + 1u <= lim && mk[1] != 0) tm1 |= b;
        if (2u < blk_len && p_base + 2u <= lim && mk[2] != 0) tm2 |= b;
        if (3u < blk_len && p_base + 3u <= lim && mk[3] != 0) tm3 |= b;
      }
    }
    if ((tm0 | tm1 | tm2 | tm3) == 0) continue;

    const uint cbuf = iter & 1u;
    if (is_loader) {
      const uchar row_tm = (load_row == 0u) ? tm0 : ((load_row == 1u) ? tm1 : ((load_row == 2u) ? tm2 : tm3));
      if (row_tm != 0) {
        const ulong row_off = (ulong)(p_base + load_row) * kv_dim_u32;
        const uint4 b0 = intel_sub_group_block_read4(my_kv_base + row_off);
        const uint4 b1 = intel_sub_group_block_read4(my_kv_base + row_off + 64u);
        __local uint* dst = load_v ? lV[cbuf][load_row] : lK[cbuf][load_row];
        intel_sub_group_block_write4(dst, b0);
        intel_sub_group_block_write4(dst + 64u, b1);
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (q_active) {
      const uchar all4 = tm0 & tm1 & tm2 & tm3;
      if ((all4 & my_bit) != 0) {
        // Fast 4-token blocked FP32 FlashAttention-2 online softmax (1 rescale per 4 tokens!)
        const float sc0 = mtp_qk_dot_slm_u32(lK[cbuf][0], q0, q1, q2, q3, q4, q5, q6, q7);
        const float sc1 = mtp_qk_dot_slm_u32(lK[cbuf][1], q0, q1, q2, q3, q4, q5, q6, q7);
        const float sc2 = mtp_qk_dot_slm_u32(lK[cbuf][2], q0, q1, q2, q3, q4, q5, q6, q7);
        const float sc3 = mtp_qk_dot_slm_u32(lK[cbuf][3], q0, q1, q2, q3, q4, q5, q6, q7);

        const float tmax = fmax(fmax(sc0, sc1), fmax(sc2, sc3));
        const float m_new = fmax(m_val, tmax);
        const float p0 = native_exp2(sc0 - m_new);
        const float p1 = native_exp2(sc1 - m_new);
        const float p2 = native_exp2(sc2 - m_new);
        const float p3 = native_exp2(sc3 - m_new);
        const float psum = (p0 + p1) + (p2 + p3);
        if (m_new > m_val || l_val == 0.0f) {
          const float alpha = (l_val > 0.0f) ? native_exp2(m_val - m_new) : 0.0f;
          l_val = fma(l_val, alpha, psum);
          m_val = m_new;
          const float2 al2 = (float2)(alpha);
          a0 *= al2; a1 *= al2; a2 *= al2; a3 *= al2;
          a4 *= al2; a5 *= al2; a6 *= al2; a7 *= al2;
        } else {
          l_val += psum;
        }

        #define MTP_ACC_V_ROW(ROW, PVAL) \
          do { \
            const float2 pw = (float2)(PVAL); \
            __local const uint* vr = lV[cbuf][(ROW)]; \
            const uint4 vb0 = intel_sub_group_block_read4(vr); \
            a0 = fma(pw, convert_float2(as_half2(vb0.x)), a0); \
            a1 = fma(pw, convert_float2(as_half2(vb0.y)), a1); \
            a2 = fma(pw, convert_float2(as_half2(vb0.z)), a2); \
            a3 = fma(pw, convert_float2(as_half2(vb0.w)), a3); \
            const uint4 vb1 = intel_sub_group_block_read4(vr + 64u); \
            a4 = fma(pw, convert_float2(as_half2(vb1.x)), a4); \
            a5 = fma(pw, convert_float2(as_half2(vb1.y)), a5); \
            a6 = fma(pw, convert_float2(as_half2(vb1.z)), a6); \
            a7 = fma(pw, convert_float2(as_half2(vb1.w)), a7); \
          } while (0)
        MTP_ACC_V_ROW(0, p0);
        MTP_ACC_V_ROW(1, p1);
        MTP_ACC_V_ROW(2, p2);
        MTP_ACC_V_ROW(3, p3);
        #undef MTP_ACC_V_ROW
      } else {
        const uchar tms[4] = {tm0, tm1, tm2, tm3};
        for (uint r = 0u; r < 4u; ++r) {
          if ((tms[r] & my_bit) == 0) continue;
          const float sc = mtp_qk_dot_slm_u32(lK[cbuf][r], q0, q1, q2, q3, q4, q5, q6, q7);
          const float m_new = fmax(m_val, sc);
          const float alpha = (l_val > 0.0f) ? native_exp2(m_val - m_new) : 0.0f;
          const float pw = native_exp2(sc - m_new);
          l_val = fma(l_val, alpha, pw);
          m_val = m_new;

          const float2 al2 = (float2)(alpha);
          const float2 pw2 = (float2)(pw);
          __local const uint* vr = lV[cbuf][r];
          const uint4 vb0 = intel_sub_group_block_read4(vr);
          a0 = fma(pw2, convert_float2(as_half2(vb0.x)), a0 * al2);
          a1 = fma(pw2, convert_float2(as_half2(vb0.y)), a1 * al2);
          a2 = fma(pw2, convert_float2(as_half2(vb0.z)), a2 * al2);
          a3 = fma(pw2, convert_float2(as_half2(vb0.w)), a3 * al2);
          const uint4 vb1 = intel_sub_group_block_read4(vr + 64u);
          a4 = fma(pw2, convert_float2(as_half2(vb1.x)), a4 * al2);
          a5 = fma(pw2, convert_float2(as_half2(vb1.y)), a5 * al2);
          a6 = fma(pw2, convert_float2(as_half2(vb1.z)), a6 * al2);
          a7 = fma(pw2, convert_float2(as_half2(vb1.w)), a7 * al2);
        }
      }
    }
    ++iter;
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  if (q_active) {
    if (lane == 0u) {
      split_ml[ml_idx] = (float2)(m_val, l_val);
    }
    if (l_val > 0.0f) {
      // Exact 4 x 256B hardware block writes matching qsa_flash_decode_gqa8_reduce_kernel!
      __global uint* dst_u = (__global uint*)(split_acc + ml_idx * 256ul);
      intel_sub_group_block_write4(dst_u + 0u,
                                   (uint4)(as_uint(a0.x), as_uint(a0.y), as_uint(a1.x), as_uint(a1.y)));
      intel_sub_group_block_write4(dst_u + 64u,
                                   (uint4)(as_uint(a2.x), as_uint(a2.y), as_uint(a3.x), as_uint(a3.y)));
      intel_sub_group_block_write4(dst_u + 128u,
                                   (uint4)(as_uint(a4.x), as_uint(a4.y), as_uint(a5.x), as_uint(a5.y)));
      intel_sub_group_block_write4(dst_u + 192u,
                                   (uint4)(as_uint(a6.x), as_uint(a6.y), as_uint(a7.x), as_uint(a7.y)));
    }
  }
}

// ============================================================================
// 13. T34: Optimized W4_XE Expert-Union V2 Kernels (k_par=2 TLB/Plane-2
//     sharing + double-buffered 256B block_read8 across BM=1..4 + aligned
//     float4* loads + zero mid_out global RMW + 0 GRF spills)
// ============================================================================

inline void mtp_v2_w4_eval_pair_m1(uint8 w, ushort2 sc2,
                                   __global const float4* x0,
                                   uint kb, float* r0) {
  const float sc0 = u16_to_f32(sc2.s0);
  const float sc1 = u16_to_f32(sc2.s1);
  const uint k4a = kb << 3;
  float4 qe, qo;
  {
    float4 xsum = (float4)(0.0f);
    float q0 = 0.0f;
    { const float4 xa = x0[k4a + 0u], xb = x0[k4a + 1u]; xsum += xa + xb; unpack_nib8_u4(w.s0, &qe, &qo); q0 += dot_eo_pair(qe, qo, xa, xb); }
    { const float4 xa = x0[k4a + 2u], xb = x0[k4a + 3u]; xsum += xa + xb; unpack_nib8_u4(w.s1, &qe, &qo); q0 += dot_eo_pair(qe, qo, xa, xb); }
    { const float4 xa = x0[k4a + 4u], xb = x0[k4a + 5u]; xsum += xa + xb; unpack_nib8_u4(w.s2, &qe, &qo); q0 += dot_eo_pair(qe, qo, xa, xb); }
    { const float4 xa = x0[k4a + 6u], xb = x0[k4a + 7u]; xsum += xa + xb; unpack_nib8_u4(w.s3, &qe, &qo); q0 += dot_eo_pair(qe, qo, xa, xb); }
    *r0 = fma(sc0, fma(-8.0f, mtp_sum_f4(xsum), q0), *r0);
  }
  const uint k4b = k4a + 8u;
  {
    float4 xsum = (float4)(0.0f);
    float q0 = 0.0f;
    { const float4 xa = x0[k4b + 0u], xb = x0[k4b + 1u]; xsum += xa + xb; unpack_nib8_u4(w.s4, &qe, &qo); q0 += dot_eo_pair(qe, qo, xa, xb); }
    { const float4 xa = x0[k4b + 2u], xb = x0[k4b + 3u]; xsum += xa + xb; unpack_nib8_u4(w.s5, &qe, &qo); q0 += dot_eo_pair(qe, qo, xa, xb); }
    { const float4 xa = x0[k4b + 4u], xb = x0[k4b + 5u]; xsum += xa + xb; unpack_nib8_u4(w.s6, &qe, &qo); q0 += dot_eo_pair(qe, qo, xa, xb); }
    { const float4 xa = x0[k4b + 6u], xb = x0[k4b + 7u]; xsum += xa + xb; unpack_nib8_u4(w.s7, &qe, &qo); q0 += dot_eo_pair(qe, qo, xa, xb); }
    *r0 = fma(sc1, fma(-8.0f, mtp_sum_f4(xsum), q0), *r0);
  }
}

inline void mtp_v2_w4_eval_pair_m2(uint8 w, ushort2 sc2,
                                   __global const float4* x0,
                                   __global const float4* x1,
                                   uint kb, float* r0, float* r1) {
  const float sc0 = u16_to_f32(sc2.s0);
  const float sc1 = u16_to_f32(sc2.s1);
  const uint k4a = kb << 3;
  float4 qe, qo;
  {
    float4 xs0 = (float4)(0.0f), xs1 = (float4)(0.0f);
    float q0 = 0.0f, q1 = 0.0f;
    #define MTP_V2_STEP2(WWORD, KOFF) \
      { unpack_nib8_u4((WWORD), &qe, &qo); \
        { const float4 xa = x0[(KOFF)], xb = x0[(KOFF) + 1u]; xs0 += xa + xb; q0 += dot_eo_pair(qe, qo, xa, xb); } \
        { const float4 xa = x1[(KOFF)], xb = x1[(KOFF) + 1u]; xs1 += xa + xb; q1 += dot_eo_pair(qe, qo, xa, xb); } }
    MTP_V2_STEP2(w.s0, k4a + 0u)
    MTP_V2_STEP2(w.s1, k4a + 2u)
    MTP_V2_STEP2(w.s2, k4a + 4u)
    MTP_V2_STEP2(w.s3, k4a + 6u)
    *r0 = fma(sc0, fma(-8.0f, mtp_sum_f4(xs0), q0), *r0);
    *r1 = fma(sc0, fma(-8.0f, mtp_sum_f4(xs1), q1), *r1);
  }
  const uint k4b = k4a + 8u;
  {
    float4 xs0 = (float4)(0.0f), xs1 = (float4)(0.0f);
    float q0 = 0.0f, q1 = 0.0f;
    MTP_V2_STEP2(w.s4, k4b + 0u)
    MTP_V2_STEP2(w.s5, k4b + 2u)
    MTP_V2_STEP2(w.s6, k4b + 4u)
    MTP_V2_STEP2(w.s7, k4b + 6u)
    #undef MTP_V2_STEP2
    *r0 = fma(sc1, fma(-8.0f, mtp_sum_f4(xs0), q0), *r0);
    *r1 = fma(sc1, fma(-8.0f, mtp_sum_f4(xs1), q1), *r1);
  }
}

inline void mtp_v2_w4_eval_pair_m3(uint8 w, ushort2 sc2,
                                   __global const float4* x0,
                                   __global const float4* x1,
                                   __global const float4* x2,
                                   uint kb, float* r0, float* r1, float* r2) {
  const float sc0 = u16_to_f32(sc2.s0);
  const float sc1 = u16_to_f32(sc2.s1);
  const uint k4a = kb << 3;
  float4 qe, qo;
  {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f;
    #define MTP_V2_STEP3(WWORD, KOFF) \
      { unpack_nib8_u4((WWORD), &qe, &qo); \
        { const float4 xa = x0[(KOFF)], xb = x0[(KOFF) + 1u]; s0 += mtp_sum_f4(xa + xb); q0 += dot_eo_pair(qe, qo, xa, xb); } \
        { const float4 xa = x1[(KOFF)], xb = x1[(KOFF) + 1u]; s1 += mtp_sum_f4(xa + xb); q1 += dot_eo_pair(qe, qo, xa, xb); } \
        { const float4 xa = x2[(KOFF)], xb = x2[(KOFF) + 1u]; s2 += mtp_sum_f4(xa + xb); q2 += dot_eo_pair(qe, qo, xa, xb); } }
    MTP_V2_STEP3(w.s0, k4a + 0u)
    MTP_V2_STEP3(w.s1, k4a + 2u)
    MTP_V2_STEP3(w.s2, k4a + 4u)
    MTP_V2_STEP3(w.s3, k4a + 6u)
    *r0 = fma(sc0, fma(-8.0f, s0, q0), *r0);
    *r1 = fma(sc0, fma(-8.0f, s1, q1), *r1);
    *r2 = fma(sc0, fma(-8.0f, s2, q2), *r2);
  }
  const uint k4b = k4a + 8u;
  {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f;
    MTP_V2_STEP3(w.s4, k4b + 0u)
    MTP_V2_STEP3(w.s5, k4b + 2u)
    MTP_V2_STEP3(w.s6, k4b + 4u)
    MTP_V2_STEP3(w.s7, k4b + 6u)
    #undef MTP_V2_STEP3
    *r0 = fma(sc1, fma(-8.0f, s0, q0), *r0);
    *r1 = fma(sc1, fma(-8.0f, s1, q1), *r1);
    *r2 = fma(sc1, fma(-8.0f, s2, q2), *r2);
  }
}

inline void mtp_v2_w4_eval_pair_m4(uint8 w, ushort2 sc2,
                                   __global const float4* x0,
                                   __global const float4* x1,
                                   __global const float4* x2,
                                   __global const float4* x3,
                                   uint kb, float* r0, float* r1, float* r2, float* r3) {
  const float sc0 = u16_to_f32(sc2.s0);
  const float sc1 = u16_to_f32(sc2.s1);
  const uint k4a = kb << 3;
  float4 qe, qo;
  {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    #define MTP_V2_STEP4(WWORD, KOFF) \
      { unpack_nib8_u4((WWORD), &qe, &qo); \
        { const float4 xa = x0[(KOFF)], xb = x0[(KOFF) + 1u]; s0 += mtp_sum_f4(xa + xb); q0 += dot_eo_pair(qe, qo, xa, xb); } \
        { const float4 xa = x1[(KOFF)], xb = x1[(KOFF) + 1u]; s1 += mtp_sum_f4(xa + xb); q1 += dot_eo_pair(qe, qo, xa, xb); } \
        { const float4 xa = x2[(KOFF)], xb = x2[(KOFF) + 1u]; s2 += mtp_sum_f4(xa + xb); q2 += dot_eo_pair(qe, qo, xa, xb); } \
        { const float4 xa = x3[(KOFF)], xb = x3[(KOFF) + 1u]; s3 += mtp_sum_f4(xa + xb); q3 += dot_eo_pair(qe, qo, xa, xb); } }
    MTP_V2_STEP4(w.s0, k4a + 0u)
    MTP_V2_STEP4(w.s1, k4a + 2u)
    MTP_V2_STEP4(w.s2, k4a + 4u)
    MTP_V2_STEP4(w.s3, k4a + 6u)
    *r0 = fma(sc0, fma(-8.0f, s0, q0), *r0);
    *r1 = fma(sc0, fma(-8.0f, s1, q1), *r1);
    *r2 = fma(sc0, fma(-8.0f, s2, q2), *r2);
    *r3 = fma(sc0, fma(-8.0f, s3, q3), *r3);
  }
  const uint k4b = k4a + 8u;
  {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    MTP_V2_STEP4(w.s4, k4b + 0u)
    MTP_V2_STEP4(w.s5, k4b + 2u)
    MTP_V2_STEP4(w.s6, k4b + 4u)
    MTP_V2_STEP4(w.s7, k4b + 6u)
    #undef MTP_V2_STEP4
    *r0 = fma(sc1, fma(-8.0f, s0, q0), *r0);
    *r1 = fma(sc1, fma(-8.0f, s1, q1), *r1);
    *r2 = fma(sc1, fma(-8.0f, s2, q2), *r2);
    *r3 = fma(sc1, fma(-8.0f, s3, q3), *r3);
  }
}

inline void mtp_v2_w4_strided(__global const uchar* __restrict__ W,
                              __global const float* __restrict__ X,
                              uint o0, uint o1, uint o2, uint o3, uint cnt,
                              uint nb_cnt, uint nb, uint lane,
                              uint K, uint gs_shift, uint has_zp,
                              uint k_slice, uint k_par,
                              float* a0, float* a1, float* a2, float* a3) {
  if (!has_zp && gs_shift == 0u && ((K & 3u) == 0u) &&
      ((((ulong)(X + o0) | (ulong)(X + o1) | (ulong)(X + o2) | (ulong)(X + o3)) & 15ul) == 0ul)) {
    const uint k_pad = (K + 31u) & ~31u;
    const uint kb32 = k_pad >> 5;
    const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;
    __global const uint* p1_nb = (__global const uint*)W + ((ulong)nb * (ulong)kb32) * 32ul;
    __global const ushort* p2_row =
        (__global const ushort*)(W + p1_bytes) + ((ulong)nb * (ulong)kb32) * 8ul;
    const uint full_kb32 = K >> 5;
    const uint active_kb = (K + 31u) >> 5;
    const uint pair_end = full_kb32 & ~1u;
    const uint kb_step = k_par << 1;
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;

    uint kb = k_slice << 1;
    if (kb < pair_end) {
      ushort2 sc_cur = intel_sub_group_block_read_us2(p2_row + kb * 8u);
      uint8 w_cur = intel_sub_group_block_read8(p1_nb + kb * 32u);
      if (cnt == 1u) {
        __global const float4* x0 = (__global const float4*)(X + o0);
        __attribute__((opencl_unroll_hint(1)))
        for (; kb + kb_step < pair_end; kb += kb_step) {
          const uint kb_next = kb + kb_step;
          const ushort2 sc_next = intel_sub_group_block_read_us2(p2_row + kb_next * 8u);
          const uint8 w_next = intel_sub_group_block_read8(p1_nb + kb_next * 32u);
          mtp_v2_w4_eval_pair_m1(w_cur, sc_cur, x0, kb, &r0);
          sc_cur = sc_next;
          w_cur = w_next;
        }
        mtp_v2_w4_eval_pair_m1(w_cur, sc_cur, x0, kb, &r0);
      } else if (cnt == 2u) {
        __global const float4* x0 = (__global const float4*)(X + o0);
        __global const float4* x1 = (__global const float4*)(X + o1);
        __attribute__((opencl_unroll_hint(1)))
        for (; kb + kb_step < pair_end; kb += kb_step) {
          const uint kb_next = kb + kb_step;
          const ushort2 sc_next = intel_sub_group_block_read_us2(p2_row + kb_next * 8u);
          const uint8 w_next = intel_sub_group_block_read8(p1_nb + kb_next * 32u);
          mtp_v2_w4_eval_pair_m2(w_cur, sc_cur, x0, x1, kb, &r0, &r1);
          sc_cur = sc_next;
          w_cur = w_next;
        }
        mtp_v2_w4_eval_pair_m2(w_cur, sc_cur, x0, x1, kb, &r0, &r1);
      } else if (cnt == 3u) {
        __global const float4* x0 = (__global const float4*)(X + o0);
        __global const float4* x1 = (__global const float4*)(X + o1);
        __global const float4* x2 = (__global const float4*)(X + o2);
        __attribute__((opencl_unroll_hint(1)))
        for (; kb + kb_step < pair_end; kb += kb_step) {
          const uint kb_next = kb + kb_step;
          const ushort2 sc_next = intel_sub_group_block_read_us2(p2_row + kb_next * 8u);
          const uint8 w_next = intel_sub_group_block_read8(p1_nb + kb_next * 32u);
          mtp_v2_w4_eval_pair_m3(w_cur, sc_cur, x0, x1, x2, kb, &r0, &r1, &r2);
          sc_cur = sc_next;
          w_cur = w_next;
        }
        mtp_v2_w4_eval_pair_m3(w_cur, sc_cur, x0, x1, x2, kb, &r0, &r1, &r2);
      } else {
        __global const float4* x0 = (__global const float4*)(X + o0);
        __global const float4* x1 = (__global const float4*)(X + o1);
        __global const float4* x2 = (__global const float4*)(X + o2);
        __global const float4* x3 = (__global const float4*)(X + o3);
        __attribute__((opencl_unroll_hint(1)))
        for (; kb + kb_step < pair_end; kb += kb_step) {
          const uint kb_next = kb + kb_step;
          const ushort2 sc_next = intel_sub_group_block_read_us2(p2_row + kb_next * 8u);
          const uint8 w_next = intel_sub_group_block_read8(p1_nb + kb_next * 32u);
          mtp_v2_w4_eval_pair_m4(w_cur, sc_cur, x0, x1, x2, x3, kb, &r0, &r1, &r2, &r3);
          sc_cur = sc_next;
          w_cur = w_next;
        }
        mtp_v2_w4_eval_pair_m4(w_cur, sc_cur, x0, x1, x2, x3, kb, &r0, &r1, &r2, &r3);
      }
    }

    if (k_slice == 0u && active_kb > pair_end) {
      float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f, t4 = 0.0f;
      if      (cnt == 1u) mtp_w4_m1(W, X, o0, o1, o2, o3, o0, nb_cnt, nb, lane, K, 0u, 0u, pair_end, active_kb, &t0, &t1, &t2, &t3, &t4);
      else if (cnt == 2u) mtp_w4_m2(W, X, o0, o1, o2, o3, o0, nb_cnt, nb, lane, K, 0u, 0u, pair_end, active_kb, &t0, &t1, &t2, &t3, &t4);
      else if (cnt == 3u) mtp_w4_m3(W, X, o0, o1, o2, o3, o0, nb_cnt, nb, lane, K, 0u, 0u, pair_end, active_kb, &t0, &t1, &t2, &t3, &t4);
      else                mtp_w4_m4(W, X, o0, o1, o2, o3, o0, nb_cnt, nb, lane, K, 0u, 0u, pair_end, active_kb, &t0, &t1, &t2, &t3, &t4);
      r0 += t0;
      if (cnt > 1u) r1 += t1;
      if (cnt > 2u) r2 += t2;
      if (cnt > 3u) r3 += t3;
    }
    *a0 = r0; *a1 = r1; *a2 = r2; *a3 = r3;
    return;
  }

  float a4 = 0.0f;
  if      (cnt == 1u) mtp_strided_w4_m1(W, X, o0, o1, o2, o3, o0, nb_cnt, nb, lane, K, gs_shift, has_zp, k_slice, k_par, a0, a1, a2, a3, &a4);
  else if (cnt == 2u) mtp_strided_w4_m2(W, X, o0, o1, o2, o3, o0, nb_cnt, nb, lane, K, gs_shift, has_zp, k_slice, k_par, a0, a1, a2, a3, &a4);
  else if (cnt == 3u) mtp_strided_w4_m3(W, X, o0, o1, o2, o3, o0, nb_cnt, nb, lane, K, gs_shift, has_zp, k_slice, k_par, a0, a1, a2, a3, &a4);
  else                mtp_strided_w4_m4(W, X, o0, o1, o2, o3, o0, nb_cnt, nb, lane, K, gs_shift, has_zp, k_slice, k_par, a0, a1, a2, a3, &a4);
}

// ============================================================================
// Ticket 12 (v15): Dedicated W4_XE g64/g128 (gs_shift != 0) kernel variants.
//   - The default g32 kernels above stay structurally identical to the
//     pre-T05 spill-free reference (adding a third g128 fast branch to shared
//     inline helpers spilled GRFs/private memory on Arc 140T, regressing even
//     the g32 production path by ~13%).
//   - These separate entry points (suffix _g128) contain ONLY the
//     gs_shift != 0 shared-scale paired loop plus the original generic
//     fallback, so IGC register pressure matches the pre-T05 zero-spill
//     kernels. Host dispatch selects them by weight group size
//     (w4_g128_kernels_selected(W) in xe_mtp_dispatch.cpp).
// ============================================================================
// BEGIN_T12_MTP_G128

#define DEFINE_MTP_G128_STRIDED_W4_BM(BM) \
inline void mtp_g128_strided_w4_m##BM(__global const uchar* __restrict__ W, \
                                      __global const float* __restrict__ X, \
                                      uint o0, uint o1, uint o2, uint o3, uint o4, \
                                      uint nb_cnt, uint nb, uint lane, \
                                      uint K, uint gs_shift, uint has_zp, \
                                      uint k_slice, uint k_par, \
                                      float* a0, float* a1, float* a2, float* a3, float* a4) { \
  (void)o1; (void)o2; (void)o3; (void)o4; \
  const uint gs = 32u << gs_shift; \
  const uint k_pad = (K + gs - 1u) & ~(gs - 1u); \
  const uint kb32 = k_pad >> 5; \
  const uint num_kg = kb32 >> gs_shift; \
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul; \
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)num_kg * 16ul; \
  __global const uint* p1_nb = (__global const uint*)W + ((ulong)nb * (ulong)kb32) * 32ul; \
  __global const ushort* p2_row = (__global const ushort*)(W + p1_bytes) + ((ulong)nb * (ulong)num_kg) * 8ul; \
  __global const ushort* p3_row = (__global const ushort*)(W + p1_bytes + p2_bytes) + ((ulong)nb * (ulong)num_kg) * 8ul; \
  const uint full_kb32 = K >> 5; \
  const uint active_kb = (K + 31u) >> 5; \
  const uint pair_end = full_kb32 & ~1u; \
  const uint kb_step = k_par << 1; \
  float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f, r4 = 0.0f; \
  uint tail_lo = pair_end; \
  if (!has_zp && gs_shift != 0u) { \
    uint kb = k_slice << 1; \
    if (kb < pair_end) { \
      float sc_cur = u16_to_f32(p2_row[(kb >> gs_shift) * 8u + lane]); \
      uint8 w_cur = intel_sub_group_block_read8(p1_nb + kb * 32u); \
      for (; kb + kb_step < pair_end; kb += kb_step) { \
        const uint kb_next = kb + kb_step; \
        const float sc_next = u16_to_f32(p2_row[(kb_next >> gs_shift) * 8u + lane]); \
        const uint8 w_next = intel_sub_group_block_read8(p1_nb + kb_next * 32u); \
      const uint k4a = kb << 3; \
      float4 qe, qo; \
      { \
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f, q4 = 0.0f; \
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f; \
        unpack_nib8_u4(w_cur.s0, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4a + 0u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
        unpack_nib8_u4(w_cur.s1, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4a + 2u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
        unpack_nib8_u4(w_cur.s2, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4a + 4u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
        unpack_nib8_u4(w_cur.s3, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4a + 6u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
        r0 = fma(sc_cur, fma(-8.0f, s0, q0), r0); \
        if ((BM) > 1) r1 = fma(sc_cur, fma(-8.0f, s1, q1), r1); \
        if ((BM) > 2) r2 = fma(sc_cur, fma(-8.0f, s2, q2), r2); \
        if ((BM) > 3) r3 = fma(sc_cur, fma(-8.0f, s3, q3), r3); \
        if ((BM) > 4) r4 = fma(sc_cur, fma(-8.0f, s4, q4), r4); \
      } \
      { \
        const uint k4b = k4a + 8u; \
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f, q4 = 0.0f; \
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f; \
        unpack_nib8_u4(w_cur.s4, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4b + 0u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
        unpack_nib8_u4(w_cur.s5, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4b + 2u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
        unpack_nib8_u4(w_cur.s6, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4b + 4u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
        unpack_nib8_u4(w_cur.s7, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4b + 6u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
        r0 = fma(sc_cur, fma(-8.0f, s0, q0), r0); \
        if ((BM) > 1) r1 = fma(sc_cur, fma(-8.0f, s1, q1), r1); \
        if ((BM) > 2) r2 = fma(sc_cur, fma(-8.0f, s2, q2), r2); \
        if ((BM) > 3) r3 = fma(sc_cur, fma(-8.0f, s3, q3), r3); \
        if ((BM) > 4) r4 = fma(sc_cur, fma(-8.0f, s4, q4), r4); \
      } \
        sc_cur = sc_next; \
        w_cur = w_next; \
      } \
      const uint k4a = kb << 3; \
      float4 qe, qo; \
      { \
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f, q4 = 0.0f; \
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f; \
        unpack_nib8_u4(w_cur.s0, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4a + 0u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
        unpack_nib8_u4(w_cur.s1, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4a + 2u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
        unpack_nib8_u4(w_cur.s2, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4a + 4u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
        unpack_nib8_u4(w_cur.s3, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4a + 6u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
        r0 = fma(sc_cur, fma(-8.0f, s0, q0), r0); \
        if ((BM) > 1) r1 = fma(sc_cur, fma(-8.0f, s1, q1), r1); \
        if ((BM) > 2) r2 = fma(sc_cur, fma(-8.0f, s2, q2), r2); \
        if ((BM) > 3) r3 = fma(sc_cur, fma(-8.0f, s3, q3), r3); \
        if ((BM) > 4) r4 = fma(sc_cur, fma(-8.0f, s4, q4), r4); \
      } \
      { \
        const uint k4b = k4a + 8u; \
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f, q4 = 0.0f; \
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f; \
        unpack_nib8_u4(w_cur.s4, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4b + 0u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
        unpack_nib8_u4(w_cur.s5, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4b + 2u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
        unpack_nib8_u4(w_cur.s6, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4b + 4u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
        unpack_nib8_u4(w_cur.s7, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4b + 6u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
        r0 = fma(sc_cur, fma(-8.0f, s0, q0), r0); \
        if ((BM) > 1) r1 = fma(sc_cur, fma(-8.0f, s1, q1), r1); \
        if ((BM) > 2) r2 = fma(sc_cur, fma(-8.0f, s2, q2), r2); \
        if ((BM) > 3) r3 = fma(sc_cur, fma(-8.0f, s3, q3), r3); \
        if ((BM) > 4) r4 = fma(sc_cur, fma(-8.0f, s4, q4), r4); \
      } \
    } \
  } else { \
    tail_lo = full_kb32; \
    for (uint kb = k_slice; kb < full_kb32; kb += k_par) { \
      const uint kg8 = (kb >> gs_shift) * 8u + lane; \
      const float sc = u16_to_f32(p2_row[kg8]); \
      const float zp = has_zp ? u16_to_f32(p3_row[kg8]) : 0.0f; \
      const uint4 w = intel_sub_group_block_read4(p1_nb + kb * 32u); \
      const uint k4 = kb << 3; \
      float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f, q4 = 0.0f; \
      float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f; \
      float4 qe, qo; \
      unpack_nib8_u4(w.s0, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4 + 0u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
      unpack_nib8_u4(w.s1, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4 + 2u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
      unpack_nib8_u4(w.s2, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4 + 4u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
      unpack_nib8_u4(w.s3, &qe, &qo); APPLY_EO_SX_##BM(qe, qo, k4 + 6u, q0, q1, q2, q3, q4, s0, s1, s2, s3, s4); \
      if (has_zp) { \
        r0 = fma(sc, q0, fma(-zp, s0, r0)); \
        if ((BM) > 1) r1 = fma(sc, q1, fma(-zp, s1, r1)); \
        if ((BM) > 2) r2 = fma(sc, q2, fma(-zp, s2, r2)); \
        if ((BM) > 3) r3 = fma(sc, q3, fma(-zp, s3, r3)); \
        if ((BM) > 4) r4 = fma(sc, q4, fma(-zp, s4, r4)); \
      } else { \
        r0 = fma(sc, fma(-8.0f, s0, q0), r0); \
        if ((BM) > 1) r1 = fma(sc, fma(-8.0f, s1, q1), r1); \
        if ((BM) > 2) r2 = fma(sc, fma(-8.0f, s2, q2), r2); \
        if ((BM) > 3) r3 = fma(sc, fma(-8.0f, s3, q3), r3); \
        if ((BM) > 4) r4 = fma(sc, fma(-8.0f, s4, q4), r4); \
      } \
    } \
  } \
  if (k_slice == 0u && active_kb > tail_lo) { \
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f, t4 = 0.0f; \
    mtp_w4_m##BM(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, gs_shift, has_zp, tail_lo, active_kb, &t0, &t1, &t2, &t3, &t4); \
    r0 += t0; \
    if ((BM) > 1) r1 += t1; \
    if ((BM) > 2) r2 += t2; \
    if ((BM) > 3) r3 += t3; \
    if ((BM) > 4) r4 += t4; \
  } \
  *a0 = r0; *a1 = r1; *a2 = r2; *a3 = r3; *a4 = r4; \
}

DEFINE_MTP_G128_STRIDED_W4_BM(1)
DEFINE_MTP_G128_STRIDED_W4_BM(2)
DEFINE_MTP_G128_STRIDED_W4_BM(3)
DEFINE_MTP_G128_STRIDED_W4_BM(4)
DEFINE_MTP_G128_STRIDED_W4_BM(5)

inline void mtp_g128_sg8_strided_dispatch_dt(__global const uchar* __restrict__ W,
                                             __global const float* __restrict__ X,
                                             uint o0, uint o1, uint o2, uint o3, uint o4,
                                             uint cnt, uint dtype, uint nb_cnt, uint nb, uint lane,
                                             uint K, uint gs_shift, uint has_zp,
                                             uint k_slice, uint k_par,
                                             float* a0, float* a1, float* a2, float* a3, float* a4) {
  (void)dtype;
  if      (cnt == 1u) mtp_g128_strided_w4_m1(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, gs_shift, has_zp, k_slice, k_par, a0, a1, a2, a3, a4);
  else if (cnt == 2u) mtp_g128_strided_w4_m2(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, gs_shift, has_zp, k_slice, k_par, a0, a1, a2, a3, a4);
  else if (cnt == 3u) mtp_g128_strided_w4_m3(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, gs_shift, has_zp, k_slice, k_par, a0, a1, a2, a3, a4);
  else if (cnt == 4u) mtp_g128_strided_w4_m4(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, gs_shift, has_zp, k_slice, k_par, a0, a1, a2, a3, a4);
  else                mtp_g128_strided_w4_m5(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, gs_shift, has_zp, k_slice, k_par, a0, a1, a2, a3, a4);
}

// Compact generic block helper for the V2 g128 fallback (odd K / unaligned X / has_zp).
inline void mtp_g128_v2_generic_blk32(__global const float* __restrict__ X,
                                      uint o0, uint o1, uint o2, uint o3,
                                      uint cnt, uint K_dim, uint kb,
                                      uint w0, uint w1, uint w2, uint w3,
                                      float sc, float zp, uint has_zp,
                                      float* a0, float* a1, float* a2, float* a3) {
  const uint wa[4] = {w0, w1, w2, w3};
  float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  const uint k_base = kb << 5;
  if (((K_dim & 3u) == 0u) && (k_base + 32u <= K_dim)) {
    for (uint u = 0u; u < 4u; ++u) {
      float4 qe, qo;
      unpack_nib8_u4(wa[u], &qe, &qo);
      const uint k4 = (kb << 3) + (u << 1);
      {
        const float4 xa = mtp_load_x4_cached(X + o0, k4);
        const float4 xb = mtp_load_x4_cached(X + o0, k4 + 1u);
        s0 += mtp_sum_f4(xa + xb);
        q0 += dot_eo_pair(qe, qo, xa, xb);
      }
      if (cnt > 1u) {
        const float4 xa = mtp_load_x4_cached(X + o1, k4);
        const float4 xb = mtp_load_x4_cached(X + o1, k4 + 1u);
        s1 += mtp_sum_f4(xa + xb);
        q1 += dot_eo_pair(qe, qo, xa, xb);
      }
      if (cnt > 2u) {
        const float4 xa = mtp_load_x4_cached(X + o2, k4);
        const float4 xb = mtp_load_x4_cached(X + o2, k4 + 1u);
        s2 += mtp_sum_f4(xa + xb);
        q2 += dot_eo_pair(qe, qo, xa, xb);
      }
      if (cnt > 3u) {
        const float4 xa = mtp_load_x4_cached(X + o3, k4);
        const float4 xb = mtp_load_x4_cached(X + o3, k4 + 1u);
        s3 += mtp_sum_f4(xa + xb);
        q3 += dot_eo_pair(qe, qo, xa, xb);
      }
    }
  } else {
    for (uint u = 0u; u < 4u; ++u) {
      const uint wu = wa[u];
      for (uint nib = 0u; nib < 8u; ++nib) {
        const uint k = k_base + u * 8u + nib;
        if (k < K_dim) {
          const float wv = (float)((wu >> (nib * 4u)) & 0xFu);
          const float x0 = X[o0 + k];
          s0 += x0; q0 = fma(wv, x0, q0);
          if (cnt > 1u) { const float x1 = X[o1 + k]; s1 += x1; q1 = fma(wv, x1, q1); }
          if (cnt > 2u) { const float x2 = X[o2 + k]; s2 += x2; q2 = fma(wv, x2, q2); }
          if (cnt > 3u) { const float x3 = X[o3 + k]; s3 += x3; q3 = fma(wv, x3, q3); }
        }
      }
    }
  }
  if (has_zp) {
    *a0 = fma(sc, q0, fma(-zp, s0, *a0));
    if (cnt > 1u) *a1 = fma(sc, q1, fma(-zp, s1, *a1));
    if (cnt > 2u) *a2 = fma(sc, q2, fma(-zp, s2, *a2));
    if (cnt > 3u) *a3 = fma(sc, q3, fma(-zp, s3, *a3));
  } else {
    *a0 = fma(sc, fma(-8.0f, s0, q0), *a0);
    if (cnt > 1u) *a1 = fma(sc, fma(-8.0f, s1, q1), *a1);
    if (cnt > 2u) *a2 = fma(sc, fma(-8.0f, s2, q2), *a2);
    if (cnt > 3u) *a3 = fma(sc, fma(-8.0f, s3, q3), *a3);
  }
}

// Ticket 05 g128 shared-scale paired block_read8 loop (moved out of mtp_v2_w4_strided)
// + original generic fallback; separate entry point keeps V2 g32 kernels spill-free.
inline void mtp_v2_g128_w4_strided(__global const uchar* __restrict__ W,
                                   __global const float* __restrict__ X,
                                   uint o0, uint o1, uint o2, uint o3, uint cnt,
                                   uint nb_cnt, uint nb, uint lane,
                                   uint K, uint gs_shift, uint has_zp,
                                   uint k_slice, uint k_par,
                                   float* a0, float* a1, float* a2, float* a3) {
  if (!has_zp && gs_shift != 0u && ((K & 3u) == 0u) &&
      ((((ulong)(X + o0) | (ulong)(X + o1) | (ulong)(X + o2) | (ulong)(X + o3)) & 15ul) == 0ul)) {
    const uint gs = 32u << gs_shift;
    const uint k_pad = (K + gs - 1u) & ~(gs - 1u);
    const uint kb32 = k_pad >> 5;
    const uint num_kg = kb32 >> gs_shift;
    const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;
    __global const uint* p1_nb = (__global const uint*)W + ((ulong)nb * (ulong)kb32) * 32ul;
    __global const ushort* p2_row =
        (__global const ushort*)(W + p1_bytes) + ((ulong)nb * (ulong)num_kg) * 8ul;
    const uint full_kb32 = K >> 5;
    const uint active_kb = (K + 31u) >> 5;
    const uint pair_end = full_kb32 & ~1u;
    const uint kb_step = k_par << 1;
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;

    uint kb = k_slice << 1;
    if (kb < pair_end) {
      ushort sc_h_cur = p2_row[(kb >> gs_shift) * 8u + lane];
      uint8 w_cur = intel_sub_group_block_read8(p1_nb + kb * 32u);
      if (cnt == 1u) {
        __global const float4* x0 = (__global const float4*)(X + o0);
        __attribute__((opencl_unroll_hint(1)))
        for (; kb + kb_step < pair_end; kb += kb_step) {
          const uint kb_next = kb + kb_step;
          const ushort sc_h_next = p2_row[(kb_next >> gs_shift) * 8u + lane];
          const uint8 w_next = intel_sub_group_block_read8(p1_nb + kb_next * 32u);
          ushort2 sc_cur; sc_cur.s0 = sc_h_cur; sc_cur.s1 = sc_h_cur;
          mtp_v2_w4_eval_pair_m1(w_cur, sc_cur, x0, kb, &r0);
          sc_h_cur = sc_h_next;
          w_cur = w_next;
        }
        ushort2 sc_cur; sc_cur.s0 = sc_h_cur; sc_cur.s1 = sc_h_cur;
        mtp_v2_w4_eval_pair_m1(w_cur, sc_cur, x0, kb, &r0);
      } else if (cnt == 2u) {
        __global const float4* x0 = (__global const float4*)(X + o0);
        __global const float4* x1 = (__global const float4*)(X + o1);
        __attribute__((opencl_unroll_hint(1)))
        for (; kb + kb_step < pair_end; kb += kb_step) {
          const uint kb_next = kb + kb_step;
          const ushort sc_h_next = p2_row[(kb_next >> gs_shift) * 8u + lane];
          const uint8 w_next = intel_sub_group_block_read8(p1_nb + kb_next * 32u);
          ushort2 sc_cur; sc_cur.s0 = sc_h_cur; sc_cur.s1 = sc_h_cur;
          mtp_v2_w4_eval_pair_m2(w_cur, sc_cur, x0, x1, kb, &r0, &r1);
          sc_h_cur = sc_h_next;
          w_cur = w_next;
        }
        ushort2 sc_cur; sc_cur.s0 = sc_h_cur; sc_cur.s1 = sc_h_cur;
        mtp_v2_w4_eval_pair_m2(w_cur, sc_cur, x0, x1, kb, &r0, &r1);
      } else if (cnt == 3u) {
        __global const float4* x0 = (__global const float4*)(X + o0);
        __global const float4* x1 = (__global const float4*)(X + o1);
        __global const float4* x2 = (__global const float4*)(X + o2);
        __attribute__((opencl_unroll_hint(1)))
        for (; kb + kb_step < pair_end; kb += kb_step) {
          const uint kb_next = kb + kb_step;
          const ushort sc_h_next = p2_row[(kb_next >> gs_shift) * 8u + lane];
          const uint8 w_next = intel_sub_group_block_read8(p1_nb + kb_next * 32u);
          ushort2 sc_cur; sc_cur.s0 = sc_h_cur; sc_cur.s1 = sc_h_cur;
          mtp_v2_w4_eval_pair_m3(w_cur, sc_cur, x0, x1, x2, kb, &r0, &r1, &r2);
          sc_h_cur = sc_h_next;
          w_cur = w_next;
        }
        ushort2 sc_cur; sc_cur.s0 = sc_h_cur; sc_cur.s1 = sc_h_cur;
        mtp_v2_w4_eval_pair_m3(w_cur, sc_cur, x0, x1, x2, kb, &r0, &r1, &r2);
      } else {
        __global const float4* x0 = (__global const float4*)(X + o0);
        __global const float4* x1 = (__global const float4*)(X + o1);
        __global const float4* x2 = (__global const float4*)(X + o2);
        __global const float4* x3 = (__global const float4*)(X + o3);
        __attribute__((opencl_unroll_hint(1)))
        for (; kb + kb_step < pair_end; kb += kb_step) {
          const uint kb_next = kb + kb_step;
          const ushort sc_h_next = p2_row[(kb_next >> gs_shift) * 8u + lane];
          const uint8 w_next = intel_sub_group_block_read8(p1_nb + kb_next * 32u);
          ushort2 sc_cur; sc_cur.s0 = sc_h_cur; sc_cur.s1 = sc_h_cur;
          mtp_v2_w4_eval_pair_m4(w_cur, sc_cur, x0, x1, x2, x3, kb, &r0, &r1, &r2, &r3);
          sc_h_cur = sc_h_next;
          w_cur = w_next;
        }
        ushort2 sc_cur; sc_cur.s0 = sc_h_cur; sc_cur.s1 = sc_h_cur;
        mtp_v2_w4_eval_pair_m4(w_cur, sc_cur, x0, x1, x2, x3, kb, &r0, &r1, &r2, &r3);
      }
    }

    if (k_slice == 0u && active_kb > pair_end) {
      float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f, t4 = 0.0f;
      if      (cnt == 1u) mtp_w4_m1(W, X, o0, o1, o2, o3, o0, nb_cnt, nb, lane, K, gs_shift, 0u, pair_end, active_kb, &t0, &t1, &t2, &t3, &t4);
      else if (cnt == 2u) mtp_w4_m2(W, X, o0, o1, o2, o3, o0, nb_cnt, nb, lane, K, gs_shift, 0u, pair_end, active_kb, &t0, &t1, &t2, &t3, &t4);
      else if (cnt == 3u) mtp_w4_m3(W, X, o0, o1, o2, o3, o0, nb_cnt, nb, lane, K, gs_shift, 0u, pair_end, active_kb, &t0, &t1, &t2, &t3, &t4);
      else                mtp_w4_m4(W, X, o0, o1, o2, o3, o0, nb_cnt, nb, lane, K, gs_shift, 0u, pair_end, active_kb, &t0, &t1, &t2, &t3, &t4);
      r0 += t0;
      if (cnt > 1u) r1 += t1;
      if (cnt > 2u) r2 += t2;
      if (cnt > 3u) r3 += t3;
    }
    *a0 = r0; *a1 = r1; *a2 = r2; *a3 = r3;
    return;
  }

  const uint gs = 32u << gs_shift;
  const uint k_pad = (K + gs - 1u) & ~(gs - 1u);
  const uint kb32 = k_pad >> 5;
  const uint num_kg = kb32 >> gs_shift;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)num_kg * 16ul;
  __global const uint* p1_nb = (__global const uint*)W + ((ulong)nb * (ulong)kb32) * 32ul;
  __global const ushort* p2_row =
      (__global const ushort*)(W + p1_bytes) + ((ulong)nb * (ulong)num_kg) * 8ul;
  __global const ushort* p3_row =
      (__global const ushort*)(W + p1_bytes + p2_bytes) + ((ulong)nb * (ulong)num_kg) * 8ul;
  const uint active_kb = (K + 31u) >> 5;
  float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
  for (uint kb = k_slice; kb < active_kb; kb += k_par) {
    const uint kg8 = (kb >> gs_shift) * 8u + lane;
    const float sc = u16_to_f32(p2_row[kg8]);
    const float zp = has_zp ? u16_to_f32(p3_row[kg8]) : 0.0f;
    const uint4 w = intel_sub_group_block_read4(p1_nb + kb * 32u);
    mtp_g128_v2_generic_blk32(X, o0, o1, o2, o3, cnt, K, kb, w.s0, w.s1, w.s2, w.s3,
                              sc, zp, has_zp, &r0, &r1, &r2, &r3);
  }
  *a0 = r0; *a1 = r1; *a2 = r2; *a3 = r3;
}

// END_T12_MTP_G128

// ============================================================================
// 14. T38 (#5C): High-Occupancy Single-Pass 256B W4_XE Expert-Union V3 Kernels
//     - Geometry: SG=8, local_x=64 (8 SGs/WG: nb_per_wg=4, k_par=2 when active_kb>=4)
//     - Cooperative SLM activation staging (<= 18.5 KiB on Gate+Up -> 3 WGs/Xe-core;
//       <= 9.25 KiB on Down -> 6 WGs/Xe-core), zero-padded for arbitrary tail K
//     - Single-pass fused 256B block_read8 over W_gate + W_up simultaneously with
//       in-register silu(gate) * up (eliminating V1's global DRAM mid_out RMW)
//     - <= 128 GRFs (zero register spills)
// ============================================================================
// BEGIN_T38_MTP_EU_V3

__attribute__((always_inline)) inline void mtp_v3_stage_eo_tile(__global const float* __restrict__ X,
                                 uint o0,
                                 uint o1,
                                 uint o2,
                                 uint o3,
                                 uint o4,
                                 uint cnt,
                                 uint K,
                                 uint k_base,
                                 uint tile_kb,
                                 uint lid,
                                 __local float4* lX,
                                 uint lx_stride,
                                 __local float* lX_sum,
                                 uint lsum_stride) {
  const uint num_pairs8 = tile_kb << 2;
  for (uint p8 = lid; p8 < num_pairs8; p8 += 64u) {
    const uint k0 = k_base + (p8 << 3);
    for (uint j = 0u; j < cnt; ++j) {
      const uint row_off = (j == 0u) ? o0 : ((j == 1u) ? o1 : ((j == 2u) ? o2 : ((j == 3u) ? o3 : o4)));
      float4 xa;
      float4 xb;
      if (k0 + 8u <= K) {
        xa = vload4(0u, X + (ulong)row_off + (ulong)k0);
        xb = vload4(0u, X + (ulong)row_off + (ulong)(k0 + 4u));
      } else {
        xa = (float4)(0.0f);
        xb = (float4)(0.0f);
        if (k0 + 0u < K) xa.x = X[(ulong)row_off + (ulong)(k0 + 0u)];
        if (k0 + 1u < K) xa.y = X[(ulong)row_off + (ulong)(k0 + 1u)];
        if (k0 + 2u < K) xa.z = X[(ulong)row_off + (ulong)(k0 + 2u)];
        if (k0 + 3u < K) xa.w = X[(ulong)row_off + (ulong)(k0 + 3u)];
        if (k0 + 4u < K) xb.x = X[(ulong)row_off + (ulong)(k0 + 4u)];
        if (k0 + 5u < K) xb.y = X[(ulong)row_off + (ulong)(k0 + 5u)];
        if (k0 + 6u < K) xb.z = X[(ulong)row_off + (ulong)(k0 + 6u)];
        if (k0 + 7u < K) xb.w = X[(ulong)row_off + (ulong)(k0 + 7u)];
      }
      float4 xe;
      xe.x = xa.x;
      xe.y = xa.z;
      xe.z = xb.x;
      xe.w = xb.z;
      float4 xo;
      xo.x = xa.y;
      xo.y = xa.w;
      xo.z = xb.y;
      xo.w = xb.w;
      const uint dst = j * lx_stride + (p8 << 1);
      lX[dst + 0u] = xe;
      lX[dst + 1u] = xo;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  if (lid < tile_kb) {
    for (uint j = 0u; j < cnt; ++j) {
      const uint base_f4 = j * lx_stride + (lid << 3);
      float s = 0.0f;
      #pragma unroll
      for (uint u = 0u; u < 4u; ++u) {
        s += mtp_sum_f4(lX[base_f4 + (u << 1) + 0u] + lX[base_f4 + (u << 1) + 1u]);
      }
      lX_sum[j * lsum_stride + lid] = s;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}

__attribute__((always_inline)) inline void mtp_v3_one_blk32_nozp(uint w0,
                                  uint w1,
                                  uint w2,
                                  uint w3,
                                  float sc,
                                  __local const float4* lA,
                                  uint lstride,
                                  __local const float* lA_sum,
                                  uint lsum_stride,
                                  uint kb_local,
                                  uint bm,
                                  float* a0,
                                  float* a1,
                                  float* a2,
                                  float* a3,
                                  float* a4) {
  const uint b = kb_local << 3;
  float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f, q4 = 0.0f;
  const uint wa[4] = {w0, w1, w2, w3};
  #pragma unroll
  for (uint u = 0u; u < 4u; ++u) {
    float4 qe, qo;
    unpack_nib8_u4(wa[u], &qe, &qo);
    const uint off = b + (u << 1);
    q0 += dot(qe, lA[off + 0u]) + dot(qo, lA[off + 1u]);
    if (bm > 1u) q1 += dot(qe, lA[lstride + off + 0u]) + dot(qo, lA[lstride + off + 1u]);
    if (bm > 2u) q2 += dot(qe, lA[2u * lstride + off + 0u]) + dot(qo, lA[2u * lstride + off + 1u]);
    if (bm > 3u) q3 += dot(qe, lA[3u * lstride + off + 0u]) + dot(qo, lA[3u * lstride + off + 1u]);
    if (bm > 4u) q4 += dot(qe, lA[4u * lstride + off + 0u]) + dot(qo, lA[4u * lstride + off + 1u]);
  }
  *a0 = fma(sc, fma(-8.0f, lA_sum[kb_local], q0), *a0);
  if (bm > 1u) *a1 = fma(sc, fma(-8.0f, lA_sum[lsum_stride + kb_local], q1), *a1);
  if (bm > 2u) *a2 = fma(sc, fma(-8.0f, lA_sum[2u * lsum_stride + kb_local], q2), *a2);
  if (bm > 3u) *a3 = fma(sc, fma(-8.0f, lA_sum[3u * lsum_stride + kb_local], q3), *a3);
  if (bm > 4u) *a4 = fma(sc, fma(-8.0f, lA_sum[4u * lsum_stride + kb_local], q4), *a4);
}
__attribute__((always_inline)) inline void mtp_v3_one_blk32_zp(uint w0,
                                uint w1,
                                uint w2,
                                uint w3,
                                float sc,
                                float zp,
                                uint has_zp,
                                __local const float4* lA,
                                uint lstride,
                                __local const float* lA_sum,
                                uint lsum_stride,
                                uint kb_local,
                                uint cnt,
                                float* a0,
                                float* a1,
                                float* a2,
                                float* a3,
                                float* a4) {
  const uint b = kb_local << 3;
  float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f, q4 = 0.0f;
  const uint wa[4] = {w0, w1, w2, w3};
  #pragma unroll
  for (uint u = 0u; u < 4u; ++u) {
    float4 qe, qo;
    unpack_nib8_u4(wa[u], &qe, &qo);
    const uint off = b + (u << 1);
    q0 += dot(qe, lA[off + 0u]) + dot(qo, lA[off + 1u]);
    if (cnt > 1u) q1 += dot(qe, lA[lstride + off + 0u]) + dot(qo, lA[lstride + off + 1u]);
    if (cnt > 2u) q2 += dot(qe, lA[2u * lstride + off + 0u]) + dot(qo, lA[2u * lstride + off + 1u]);
    if (cnt > 3u) q3 += dot(qe, lA[3u * lstride + off + 0u]) + dot(qo, lA[3u * lstride + off + 1u]);
    if (cnt > 4u) q4 += dot(qe, lA[4u * lstride + off + 0u]) + dot(qo, lA[4u * lstride + off + 1u]);
  }
  if (has_zp) {
    *a0 = fma(sc, q0, fma(-zp, lA_sum[kb_local], *a0));
    if (cnt > 1u) *a1 = fma(sc, q1, fma(-zp, lA_sum[lsum_stride + kb_local], *a1));
    if (cnt > 2u) *a2 = fma(sc, q2, fma(-zp, lA_sum[2u * lsum_stride + kb_local], *a2));
    if (cnt > 3u) *a3 = fma(sc, q3, fma(-zp, lA_sum[3u * lsum_stride + kb_local], *a3));
    if (cnt > 4u) *a4 = fma(sc, q4, fma(-zp, lA_sum[4u * lsum_stride + kb_local], *a4));
  } else {
    *a0 = fma(sc, fma(-8.0f, lA_sum[kb_local], q0), *a0);
    if (cnt > 1u) *a1 = fma(sc, fma(-8.0f, lA_sum[lsum_stride + kb_local], q1), *a1);
    if (cnt > 2u) *a2 = fma(sc, fma(-8.0f, lA_sum[2u * lsum_stride + kb_local], q2), *a2);
    if (cnt > 3u) *a3 = fma(sc, fma(-8.0f, lA_sum[3u * lsum_stride + kb_local], q3), *a3);
    if (cnt > 4u) *a4 = fma(sc, fma(-8.0f, lA_sum[4u * lsum_stride + kb_local], q4), *a4);
  }
}
__attribute__((always_inline)) inline void mtp_v3_dn_blk32_nozp(uint dw0,
                                 uint dw1,
                                 uint dw2,
                                 uint dw3,
                                 float d_sc,
                                 __local const float4* lMid,
                                 __local const float* lMid_sum,
                                 uint kb_local,
                                 uint bm,
                                 float* a0,
                                 float* a1,
                                 float* a2,
                                 float* a3,
                                 float* a4) {
  const uint b = kb_local << 3;
  float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f, q4 = 0.0f;
  const uint dwa[4] = {dw0, dw1, dw2, dw3};
  #pragma unroll
  for (uint u = 0u; u < 4u; ++u) {
    float4 qe, qo;
    unpack_nib8_u4(dwa[u], &qe, &qo);
    const uint off = b + (u << 1);
    q0 += dot(qe, lMid[off + 0u]) + dot(qo, lMid[off + 1u]);
    if (bm > 1u) q1 += dot(qe, lMid[128u + off + 0u]) + dot(qo, lMid[128u + off + 1u]);
    if (bm > 2u) q2 += dot(qe, lMid[256u + off + 0u]) + dot(qo, lMid[256u + off + 1u]);
    if (bm > 3u) q3 += dot(qe, lMid[384u + off + 0u]) + dot(qo, lMid[384u + off + 1u]);
    if (bm > 4u) q4 += dot(qe, lMid[512u + off + 0u]) + dot(qo, lMid[512u + off + 1u]);
  }
  *a0 = fma(d_sc, fma(-8.0f, lMid_sum[kb_local], q0), *a0);
  if (bm > 1u) *a1 = fma(d_sc, fma(-8.0f, lMid_sum[16u + kb_local], q1), *a1);
  if (bm > 2u) *a2 = fma(d_sc, fma(-8.0f, lMid_sum[32u + kb_local], q2), *a2);
  if (bm > 3u) *a3 = fma(d_sc, fma(-8.0f, lMid_sum[48u + kb_local], q3), *a3);
  if (bm > 4u) *a4 = fma(d_sc, fma(-8.0f, lMid_sum[64u + kb_local], q4), *a4);
}
__attribute__((always_inline)) inline void mtp_v3_dn_blk32_zp(uint dw0,
                               uint dw1,
                               uint dw2,
                               uint dw3,
                               float d_sc,
                               float d_zp,
                               uint has_zp,
                               __local const float4* lMid,
                               __local const float* lMid_sum,
                               uint kb_local,
                               uint cnt,
                               float* a0,
                               float* a1,
                               float* a2,
                               float* a3,
                               float* a4) {
  const uint b = kb_local << 3;
  float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f, q4 = 0.0f;
  const uint dwa[4] = {dw0, dw1, dw2, dw3};
  #pragma unroll
  for (uint u = 0u; u < 4u; ++u) {
    float4 qe, qo;
    unpack_nib8_u4(dwa[u], &qe, &qo);
    const uint off = b + (u << 1);
    q0 += dot(qe, lMid[off + 0u]) + dot(qo, lMid[off + 1u]);
    if (cnt > 1u) q1 += dot(qe, lMid[128u + off + 0u]) + dot(qo, lMid[128u + off + 1u]);
    if (cnt > 2u) q2 += dot(qe, lMid[256u + off + 0u]) + dot(qo, lMid[256u + off + 1u]);
    if (cnt > 3u) q3 += dot(qe, lMid[384u + off + 0u]) + dot(qo, lMid[384u + off + 1u]);
    if (cnt > 4u) q4 += dot(qe, lMid[512u + off + 0u]) + dot(qo, lMid[512u + off + 1u]);
  }
  if (has_zp) {
    *a0 = fma(d_sc, q0, fma(-d_zp, lMid_sum[kb_local], *a0));
    if (cnt > 1u) *a1 = fma(d_sc, q1, fma(-d_zp, lMid_sum[16u + kb_local], *a1));
    if (cnt > 2u) *a2 = fma(d_sc, q2, fma(-d_zp, lMid_sum[32u + kb_local], *a2));
    if (cnt > 3u) *a3 = fma(d_sc, q3, fma(-d_zp, lMid_sum[48u + kb_local], *a3));
    if (cnt > 4u) *a4 = fma(d_sc, q4, fma(-d_zp, lMid_sum[64u + kb_local], *a4));
  } else {
    *a0 = fma(d_sc, fma(-8.0f, lMid_sum[kb_local], q0), *a0);
    if (cnt > 1u) *a1 = fma(d_sc, fma(-8.0f, lMid_sum[16u + kb_local], q1), *a1);
    if (cnt > 2u) *a2 = fma(d_sc, fma(-8.0f, lMid_sum[32u + kb_local], q2), *a2);
    if (cnt > 3u) *a3 = fma(d_sc, fma(-8.0f, lMid_sum[48u + kb_local], q3), *a3);
    if (cnt > 4u) *a4 = fma(d_sc, fma(-8.0f, lMid_sum[64u + kb_local], q4), *a4);
  }
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_eu_gate_up_swiglu_w4_xe_v3(
    __global const uchar* __restrict__ W_gate_exps,
    __global const uchar* __restrict__ W_up_exps,
    uint gs_shift,
    uint has_zp,
    ulong gate_stride,
    ulong up_stride,
    __global const uint* __restrict__ unique_expert_ids,
    __global const uint* __restrict__ unique_pair_offsets,
    __global const uint* __restrict__ unique_pair_counts,
    __global const uint* __restrict__ sorted_token_ids,
    __global const uint* __restrict__ num_unique_dev,
    __global const float* __restrict__ X,
    __global float* __restrict__ mid_out,
    uint inter_dim,
    uint hidden_size,
    uint k_par,
    uint m_chunk) {
  __local float4 lX[5 * 256];     // 20.0 KiB: 5 tokens x 1024 floats (pre-shuffled xe/xo)
  __local float lX_sum[5 * 32];   // 0.625 KiB: 5 tokens x 32 block sums
  __local float red_g[40 * 8];    // 1.25 KiB: intra-WG k_par Gate reduction (5 slots/SG)
  __local float red_u[40 * 8];    // 1.25 KiB: intra-WG k_par Up reduction (5 slots/SG)

  const uint u_idx = get_group_id(1);
  if (u_idx >= num_unique_dev[0]) return;

  const uint lid = get_local_id(0);
  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint total_sgs = get_local_size(0) >> 3;
  const uint nb_per_wg = total_sgs / k_par;
  const uint local_nb = sg_id / k_par;
  const uint k_slice = sg_id - local_nb * k_par;
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;
  const uint nb_cnt = (inter_dim + 7u) >> 3;
  const uint n = nb * 8u + lane;

  const uint e = unique_expert_ids[u_idx];
  const uint p0 = unique_pair_offsets[u_idx];
  const uint total_cnt = unique_pair_counts[u_idx];
  __global const uchar* wg_ptr = W_gate_exps + (ulong)e * gate_stride;
  __global const uchar* wu_ptr = W_up_exps + (ulong)e * up_stride;

  const uint gs = 32u << gs_shift;
  const uint k_pad = (hidden_size + gs - 1u) & ~(gs - 1u);
  const uint kb32 = k_pad >> 5;
  const uint num_kg = kb32 >> gs_shift;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)num_kg * 16ul;
  const uint active_kb = (hidden_size + 31u) >> 5;
  const uint nb_safe = (nb < nb_cnt) ? nb : 0u;

  __global const uint* gp1 = (__global const uint*)wg_ptr + ((ulong)nb_safe * (ulong)kb32) * 32ul;
  __global const ushort* gp2 =
      (__global const ushort*)(wg_ptr + p1_bytes) + ((ulong)nb_safe * (ulong)num_kg) * 8ul;
  __global const ushort* gp3 = (__global const ushort*)(wg_ptr + p1_bytes + p2_bytes) +
                               ((ulong)nb_safe * (ulong)num_kg) * 8ul;

  __global const uint* up1 = (__global const uint*)wu_ptr + ((ulong)nb_safe * (ulong)kb32) * 32ul;
  __global const ushort* up2 =
      (__global const ushort*)(wu_ptr + p1_bytes) + ((ulong)nb_safe * (ulong)num_kg) * 8ul;
  __global const ushort* up3 = (__global const ushort*)(wu_ptr + p1_bytes + p2_bytes) +
                               ((ulong)nb_safe * (ulong)num_kg) * 8ul;

  const uint slot_base = sg_id * 5u;

  for (uint j_base = 0u; j_base < total_cnt; j_base += m_chunk) {
    const uint cnt = min(m_chunk, total_cnt - j_base);
    const uint o0 = sorted_token_ids[p0 + j_base + 0u] * hidden_size;
    const uint o1 = (cnt > 1u) ? (sorted_token_ids[p0 + j_base + 1u] * hidden_size) : o0;
    const uint o2 = (cnt > 2u) ? (sorted_token_ids[p0 + j_base + 2u] * hidden_size) : o0;
    const uint o3 = (cnt > 3u) ? (sorted_token_ids[p0 + j_base + 3u] * hidden_size) : o0;
    const uint o4 = (cnt > 4u) ? (sorted_token_ids[p0 + j_base + 4u] * hidden_size) : o0;

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f, u4 = 0.0f;

    for (uint kb_tile = 0u; kb_tile < active_kb; kb_tile += 32u) {
      const uint tile_kb = min(32u, active_kb - kb_tile);
      mtp_v3_stage_eo_tile(X, o0, o1, o2, o3, o4, cnt, hidden_size, kb_tile << 5, tile_kb, lid,
                           lX, 256u, lX_sum, 32u);

      if (nb < nb_cnt) {
        if (!has_zp && gs_shift == 0u) {
          const uint pair_end_local = tile_kb & ~1u;
          const uint kb_step = k_par << 1;
#ifdef __OPENCL_C_VERSION__
          __attribute__((opencl_unroll_hint(1)))
#endif
          for (uint kb_local = k_slice << 1; kb_local < pair_end_local; kb_local += kb_step) {
            const uint kb = kb_tile + kb_local;
            {
              const ushort2 gsc2 = intel_sub_group_block_read_us2(gp2 + kb * 8u);
              const uint8 gw = intel_sub_group_block_read8(gp1 + kb * 32u);
              mtp_v3_one_blk32_nozp(gw.s0, gw.s1, gw.s2, gw.s3, u16_to_f32(gsc2.s0),
                                    lX, 256u, lX_sum, 32u, kb_local, cnt, &g0, &g1, &g2, &g3, &g4);
              mtp_v3_one_blk32_nozp(gw.s4, gw.s5, gw.s6, gw.s7, u16_to_f32(gsc2.s1),
                                    lX, 256u, lX_sum, 32u, kb_local + 1u, cnt, &g0, &g1, &g2, &g3, &g4);
            }
            {
              const ushort2 usc2 = intel_sub_group_block_read_us2(up2 + kb * 8u);
              const uint8 uw = intel_sub_group_block_read8(up1 + kb * 32u);
              mtp_v3_one_blk32_nozp(uw.s0, uw.s1, uw.s2, uw.s3, u16_to_f32(usc2.s0),
                                    lX, 256u, lX_sum, 32u, kb_local, cnt, &u0, &u1, &u2, &u3, &u4);
              mtp_v3_one_blk32_nozp(uw.s4, uw.s5, uw.s6, uw.s7, u16_to_f32(usc2.s1),
                                    lX, 256u, lX_sum, 32u, kb_local + 1u, cnt, &u0, &u1, &u2, &u3, &u4);
            }
          }
          if (k_slice == 0u && tile_kb > pair_end_local) {
            const uint kb_local = pair_end_local;
            const uint kb = kb_tile + kb_local;
            {
              const float g_sc = u16_to_f32(gp2[kb * 8u + lane]);
              const uint4 gw = intel_sub_group_block_read4(gp1 + kb * 32u);
              mtp_v3_one_blk32_nozp(gw.s0, gw.s1, gw.s2, gw.s3, g_sc,
                                    lX, 256u, lX_sum, 32u, kb_local, cnt, &g0, &g1, &g2, &g3, &g4);
            }
            {
              const float u_sc = u16_to_f32(up2[kb * 8u + lane]);
              const uint4 uw = intel_sub_group_block_read4(up1 + kb * 32u);
              mtp_v3_one_blk32_nozp(uw.s0, uw.s1, uw.s2, uw.s3, u_sc,
                                    lX, 256u, lX_sum, 32u, kb_local, cnt, &u0, &u1, &u2, &u3, &u4);
            }
          }
        } else {
#ifdef __OPENCL_C_VERSION__
          __attribute__((opencl_unroll_hint(1)))
#endif
          for (uint kb_local = k_slice; kb_local < tile_kb; kb_local += k_par) {
            const uint kb = kb_tile + kb_local;
            const uint kg8 = (kb >> gs_shift) * 8u + lane;
            {
              const ushort g_sw = gp2[kg8];
              const float g_sc = (has_zp == 2u) ? decode_w4_sw_scale(g_sw) : u16_to_f32(g_sw);
              const float g_zp = (has_zp == 2u) ? (g_sc * decode_w4_sw_zero(g_sw))
                                                : (has_zp ? u16_to_f32(gp3[kg8]) : 0.0f);
              const uint4 gw = intel_sub_group_block_read4(gp1 + kb * 32u);
              mtp_v3_one_blk32_zp(gw.s0, gw.s1, gw.s2, gw.s3, g_sc, g_zp, has_zp,
                                  lX, 256u, lX_sum, 32u, kb_local, cnt, &g0, &g1, &g2, &g3, &g4);
            }
            {
              const ushort u_sw = up2[kg8];
              const float u_sc = (has_zp == 2u) ? decode_w4_sw_scale(u_sw) : u16_to_f32(u_sw);
              const float u_zp = (has_zp == 2u) ? (u_sc * decode_w4_sw_zero(u_sw))
                                                : (has_zp ? u16_to_f32(up3[kg8]) : 0.0f);
              const uint4 uw = intel_sub_group_block_read4(up1 + kb * 32u);
              mtp_v3_one_blk32_zp(uw.s0, uw.s1, uw.s2, uw.s3, u_sc, u_zp, has_zp,
                                  lX, 256u, lX_sum, 32u, kb_local, cnt, &u0, &u1, &u2, &u3, &u4);
            }
          }
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (k_par == 1u) {
      if (nb < nb_cnt && n < inter_dim) {
        mid_out[(ulong)(p0 + j_base + 0u) * (ulong)inter_dim + (ulong)n] = mtp_silu(g0) * u0;
        if (cnt > 1u) {
          mid_out[(ulong)(p0 + j_base + 1u) * (ulong)inter_dim + (ulong)n] = mtp_silu(g1) * u1;
        }
        if (cnt > 2u) {
          mid_out[(ulong)(p0 + j_base + 2u) * (ulong)inter_dim + (ulong)n] = mtp_silu(g2) * u2;
        }
        if (cnt > 3u) {
          mid_out[(ulong)(p0 + j_base + 3u) * (ulong)inter_dim + (ulong)n] = mtp_silu(g3) * u3;
        }
        if (cnt > 4u) {
          mid_out[(ulong)(p0 + j_base + 4u) * (ulong)inter_dim + (ulong)n] = mtp_silu(g4) * u4;
        }
      }
    } else {
      red_g[(slot_base + 0u) * 8u + lane] = g0;
      red_u[(slot_base + 0u) * 8u + lane] = u0;
      if (cnt > 1u) {
        red_g[(slot_base + 1u) * 8u + lane] = g1;
        red_u[(slot_base + 1u) * 8u + lane] = u1;
      }
      if (cnt > 2u) {
        red_g[(slot_base + 2u) * 8u + lane] = g2;
        red_u[(slot_base + 2u) * 8u + lane] = u2;
      }
      if (cnt > 3u) {
        red_g[(slot_base + 3u) * 8u + lane] = g3;
        red_u[(slot_base + 3u) * 8u + lane] = u3;
      }
      if (cnt > 4u) {
        red_g[(slot_base + 4u) * 8u + lane] = g4;
        red_u[(slot_base + 4u) * 8u + lane] = u4;
      }
      barrier(CLK_LOCAL_MEM_FENCE);

      if (nb < nb_cnt && k_slice == 0u && n < inter_dim) {
        const uint nb_base = local_nb * k_par * 5u;
        for (uint j = 0u; j < cnt; ++j) {
          float gv = red_g[(nb_base + j) * 8u + lane];
          float uv = red_u[(nb_base + j) * 8u + lane];
          for (uint k = 1u; k < k_par; ++k) {
            gv += red_g[(nb_base + k * 5u + j) * 8u + lane];
            uv += red_u[(nb_base + k * 5u + j) * 8u + lane];
          }
          mid_out[(ulong)(p0 + j_base + j) * (ulong)inter_dim + (ulong)n] = mtp_silu(gv) * uv;
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }
}
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_eu_down_w4_xe_v3(
    __global const uchar* __restrict__ W_down_exps,
    uint gs_shift,
    uint has_zp,
    ulong down_stride,
    __global const uint* __restrict__ unique_expert_ids,
    __global const uint* __restrict__ unique_pair_offsets,
    __global const uint* __restrict__ unique_pair_counts,
    __global const uint* __restrict__ num_unique_dev,
    __global const float* __restrict__ mid_in,
    __global float* __restrict__ exp_out,
    uint hidden_size,
    uint inter_dim,
    uint k_par,
    uint m_chunk) {
  __local float4 lMid[5 * 128];     // 10.0 KiB: 5 tokens x 512 floats (1 single tile for inter_dim=512)
  __local float lMid_sum[5 * 16];   // 0.3125 KiB: 5 tokens x 16 block sums
  __local float red[40 * 8];        // 1.25 KiB: intra-WG k_par reduction (5 slots/SG)

  const uint u_idx = get_group_id(1);
  if (u_idx >= num_unique_dev[0]) return;

  const uint lid = get_local_id(0);
  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint total_sgs = get_local_size(0) >> 3;
  const uint nb_per_wg = total_sgs / k_par;
  const uint local_nb = sg_id / k_par;
  const uint k_slice = sg_id - local_nb * k_par;
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;
  const uint nb_cnt = (hidden_size + 7u) >> 3;
  const uint n = nb * 8u + lane;

  const uint e = unique_expert_ids[u_idx];
  const uint p0 = unique_pair_offsets[u_idx];
  const uint total_cnt = unique_pair_counts[u_idx];
  __global const uchar* wd_ptr = W_down_exps + (ulong)e * down_stride;

  const uint gs = 32u << gs_shift;
  const uint k_pad = (inter_dim + gs - 1u) & ~(gs - 1u);
  const uint kb32 = k_pad >> 5;
  const uint num_kg = kb32 >> gs_shift;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)num_kg * 16ul;
  const uint active_kb = (inter_dim + 31u) >> 5;
  const uint nb_safe = (nb < nb_cnt) ? nb : 0u;

  __global const uint* dp1 = (__global const uint*)wd_ptr + ((ulong)nb_safe * (ulong)kb32) * 32ul;
  __global const ushort* dp2 =
      (__global const ushort*)(wd_ptr + p1_bytes) + ((ulong)nb_safe * (ulong)num_kg) * 8ul;
  __global const ushort* dp3 = (__global const ushort*)(wd_ptr + p1_bytes + p2_bytes) +
                               ((ulong)nb_safe * (ulong)num_kg) * 8ul;

  const uint slot_base = sg_id * 5u;

  for (uint j_base = 0u; j_base < total_cnt; j_base += m_chunk) {
    const uint cnt = min(m_chunk, total_cnt - j_base);
    const uint o0 = (p0 + j_base + 0u) * inter_dim;
    const uint o1 = (cnt > 1u) ? ((p0 + j_base + 1u) * inter_dim) : o0;
    const uint o2 = (cnt > 2u) ? ((p0 + j_base + 2u) * inter_dim) : o0;
    const uint o3 = (cnt > 3u) ? ((p0 + j_base + 3u) * inter_dim) : o0;
    const uint o4 = (cnt > 4u) ? ((p0 + j_base + 4u) * inter_dim) : o0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;

    for (uint kb_tile = 0u; kb_tile < active_kb; kb_tile += 16u) {
      const uint tile_kb = min(16u, active_kb - kb_tile);
      mtp_v3_stage_eo_tile(mid_in, o0, o1, o2, o3, o4, cnt, inter_dim, kb_tile << 5, tile_kb, lid,
                           lMid, 128u, lMid_sum, 16u);

      if (nb < nb_cnt) {
        if (!has_zp && gs_shift == 0u) {
          const uint pair_end_local = tile_kb & ~1u;
          const uint kb_step = k_par << 1;
          if (cnt == 1u) {
            for (uint kb_local = k_slice << 1; kb_local < pair_end_local; kb_local += kb_step) {
              const uint kb = kb_tile + kb_local;
              const ushort2 dsc2 = intel_sub_group_block_read_us2(dp2 + kb * 8u);
              const uint8 dw = intel_sub_group_block_read8(dp1 + kb * 32u);
              mtp_v3_dn_blk32_nozp(dw.s0, dw.s1, dw.s2, dw.s3, u16_to_f32(dsc2.s0),
                                   lMid, lMid_sum, kb_local, 1u, &a0, &a1, &a2, &a3, &a4);
              mtp_v3_dn_blk32_nozp(dw.s4, dw.s5, dw.s6, dw.s7, u16_to_f32(dsc2.s1),
                                   lMid, lMid_sum, kb_local + 1u, 1u, &a0, &a1, &a2, &a3, &a4);
            }
          } else if (cnt == 2u) {
            for (uint kb_local = k_slice << 1; kb_local < pair_end_local; kb_local += kb_step) {
              const uint kb = kb_tile + kb_local;
              const ushort2 dsc2 = intel_sub_group_block_read_us2(dp2 + kb * 8u);
              const uint8 dw = intel_sub_group_block_read8(dp1 + kb * 32u);
              mtp_v3_dn_blk32_nozp(dw.s0, dw.s1, dw.s2, dw.s3, u16_to_f32(dsc2.s0),
                                   lMid, lMid_sum, kb_local, 2u, &a0, &a1, &a2, &a3, &a4);
              mtp_v3_dn_blk32_nozp(dw.s4, dw.s5, dw.s6, dw.s7, u16_to_f32(dsc2.s1),
                                   lMid, lMid_sum, kb_local + 1u, 2u, &a0, &a1, &a2, &a3, &a4);
            }
          } else if (cnt == 3u) {
            for (uint kb_local = k_slice << 1; kb_local < pair_end_local; kb_local += kb_step) {
              const uint kb = kb_tile + kb_local;
              const ushort2 dsc2 = intel_sub_group_block_read_us2(dp2 + kb * 8u);
              const uint8 dw = intel_sub_group_block_read8(dp1 + kb * 32u);
              mtp_v3_dn_blk32_nozp(dw.s0, dw.s1, dw.s2, dw.s3, u16_to_f32(dsc2.s0),
                                   lMid, lMid_sum, kb_local, 3u, &a0, &a1, &a2, &a3, &a4);
              mtp_v3_dn_blk32_nozp(dw.s4, dw.s5, dw.s6, dw.s7, u16_to_f32(dsc2.s1),
                                   lMid, lMid_sum, kb_local + 1u, 3u, &a0, &a1, &a2, &a3, &a4);
            }
          } else if (cnt == 4u) {
            for (uint kb_local = k_slice << 1; kb_local < pair_end_local; kb_local += kb_step) {
              const uint kb = kb_tile + kb_local;
              const ushort2 dsc2 = intel_sub_group_block_read_us2(dp2 + kb * 8u);
              const uint8 dw = intel_sub_group_block_read8(dp1 + kb * 32u);
              mtp_v3_dn_blk32_nozp(dw.s0, dw.s1, dw.s2, dw.s3, u16_to_f32(dsc2.s0),
                                   lMid, lMid_sum, kb_local, 4u, &a0, &a1, &a2, &a3, &a4);
              mtp_v3_dn_blk32_nozp(dw.s4, dw.s5, dw.s6, dw.s7, u16_to_f32(dsc2.s1),
                                   lMid, lMid_sum, kb_local + 1u, 4u, &a0, &a1, &a2, &a3, &a4);
            }
          } else {
            for (uint kb_local = k_slice << 1; kb_local < pair_end_local; kb_local += kb_step) {
              const uint kb = kb_tile + kb_local;
              const ushort2 dsc2 = intel_sub_group_block_read_us2(dp2 + kb * 8u);
              const uint8 dw = intel_sub_group_block_read8(dp1 + kb * 32u);
              mtp_v3_dn_blk32_nozp(dw.s0, dw.s1, dw.s2, dw.s3, u16_to_f32(dsc2.s0),
                                   lMid, lMid_sum, kb_local, 5u, &a0, &a1, &a2, &a3, &a4);
              mtp_v3_dn_blk32_nozp(dw.s4, dw.s5, dw.s6, dw.s7, u16_to_f32(dsc2.s1),
                                   lMid, lMid_sum, kb_local + 1u, 5u, &a0, &a1, &a2, &a3, &a4);
            }
          }
          if (k_slice == 0u && tile_kb > pair_end_local) {
            const uint kb_local = pair_end_local;
            const uint kb = kb_tile + kb_local;
            const float d_sc = u16_to_f32(dp2[kb * 8u + lane]);
            const uint4 dw = intel_sub_group_block_read4(dp1 + kb * 32u);
            mtp_v3_dn_blk32_nozp(dw.s0, dw.s1, dw.s2, dw.s3, d_sc,
                                 lMid, lMid_sum, kb_local, cnt, &a0, &a1, &a2, &a3, &a4);
          }
        } else {
          for (uint kb_local = k_slice; kb_local < tile_kb; kb_local += k_par) {
            const uint kb = kb_tile + kb_local;
            const uint kg8 = (kb >> gs_shift) * 8u + lane;
            const ushort d_sw = dp2[kg8];
            const float d_sc = (has_zp == 2u) ? decode_w4_sw_scale(d_sw) : u16_to_f32(d_sw);
            const float d_zp = (has_zp == 2u) ? (d_sc * decode_w4_sw_zero(d_sw))
                                              : (has_zp ? u16_to_f32(dp3[kg8]) : 0.0f);
            const uint4 dw = intel_sub_group_block_read4(dp1 + kb * 32u);
            mtp_v3_dn_blk32_zp(dw.s0, dw.s1, dw.s2, dw.s3, d_sc, d_zp, has_zp,
                               lMid, lMid_sum, kb_local, cnt, &a0, &a1, &a2, &a3, &a4);
          }
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (k_par == 1u) {
      if (nb < nb_cnt && n < hidden_size) {
        exp_out[(ulong)(p0 + j_base + 0u) * (ulong)hidden_size + (ulong)n] = a0;
        if (cnt > 1u) exp_out[(ulong)(p0 + j_base + 1u) * (ulong)hidden_size + (ulong)n] = a1;
        if (cnt > 2u) exp_out[(ulong)(p0 + j_base + 2u) * (ulong)hidden_size + (ulong)n] = a2;
        if (cnt > 3u) exp_out[(ulong)(p0 + j_base + 3u) * (ulong)hidden_size + (ulong)n] = a3;
        if (cnt > 4u) exp_out[(ulong)(p0 + j_base + 4u) * (ulong)hidden_size + (ulong)n] = a4;
      }
    } else {
      red[(slot_base + 0u) * 8u + lane] = a0;
      if (cnt > 1u) red[(slot_base + 1u) * 8u + lane] = a1;
      if (cnt > 2u) red[(slot_base + 2u) * 8u + lane] = a2;
      if (cnt > 3u) red[(slot_base + 3u) * 8u + lane] = a3;
      if (cnt > 4u) red[(slot_base + 4u) * 8u + lane] = a4;
      barrier(CLK_LOCAL_MEM_FENCE);

      if (nb < nb_cnt && k_slice == 0u && n < hidden_size) {
        const uint nb_base = local_nb * k_par * 5u;
        for (uint j = 0u; j < cnt; ++j) {
          float sum = red[(nb_base + j) * 8u + lane];
          for (uint k = 1u; k < k_par; ++k) {
            sum += red[(nb_base + k * 5u + j) * 8u + lane];
          }
          exp_out[(ulong)(p0 + j_base + j) * (ulong)hidden_size + (ulong)n] = sum;
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }
}


// Ticket 12 (v15): g128/g64 (gs_shift != 0) V3 expert-union variants. Same runtime-cnt
// V3 body with only the shared-scale paired fast branch (separate entry points keep
// the default g32 V3 kernels spill-free; T11 routes M=5 single-pass to V3).
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_eu_gate_up_swiglu_w4_xe_v3_g128(
    __global const uchar* __restrict__ W_gate_exps,
    __global const uchar* __restrict__ W_up_exps,
    uint gs_shift,
    uint has_zp,
    ulong gate_stride,
    ulong up_stride,
    __global const uint* __restrict__ unique_expert_ids,
    __global const uint* __restrict__ unique_pair_offsets,
    __global const uint* __restrict__ unique_pair_counts,
    __global const uint* __restrict__ sorted_token_ids,
    __global const uint* __restrict__ num_unique_dev,
    __global const float* __restrict__ X,
    __global float* __restrict__ mid_out,
    uint inter_dim,
    uint hidden_size,
    uint k_par,
    uint m_chunk) {
  __local float4 lX[5 * 256];     // 20.0 KiB: 5 tokens x 1024 floats (pre-shuffled xe/xo)
  __local float lX_sum[5 * 32];   // 0.625 KiB: 5 tokens x 32 block sums
  __local float red_g[40 * 8];    // 1.25 KiB: intra-WG k_par Gate reduction (5 slots/SG)
  __local float red_u[40 * 8];    // 1.25 KiB: intra-WG k_par Up reduction (5 slots/SG)

  const uint u_idx = get_group_id(1);
  if (u_idx >= num_unique_dev[0]) return;

  const uint lid = get_local_id(0);
  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint total_sgs = get_local_size(0) >> 3;
  const uint nb_per_wg = total_sgs / k_par;
  const uint local_nb = sg_id / k_par;
  const uint k_slice = sg_id - local_nb * k_par;
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;
  const uint nb_cnt = (inter_dim + 7u) >> 3;
  const uint n = nb * 8u + lane;

  const uint e = unique_expert_ids[u_idx];
  const uint p0 = unique_pair_offsets[u_idx];
  const uint total_cnt = unique_pair_counts[u_idx];
  __global const uchar* wg_ptr = W_gate_exps + (ulong)e * gate_stride;
  __global const uchar* wu_ptr = W_up_exps + (ulong)e * up_stride;

  const uint gs = 32u << gs_shift;
  const uint k_pad = (hidden_size + gs - 1u) & ~(gs - 1u);
  const uint kb32 = k_pad >> 5;
  const uint num_kg = kb32 >> gs_shift;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)num_kg * 16ul;
  const uint active_kb = (hidden_size + 31u) >> 5;
  const uint nb_safe = (nb < nb_cnt) ? nb : 0u;

  __global const uint* gp1 = (__global const uint*)wg_ptr + ((ulong)nb_safe * (ulong)kb32) * 32ul;
  __global const ushort* gp2 =
      (__global const ushort*)(wg_ptr + p1_bytes) + ((ulong)nb_safe * (ulong)num_kg) * 8ul;
  __global const ushort* gp3 = (__global const ushort*)(wg_ptr + p1_bytes + p2_bytes) +
                               ((ulong)nb_safe * (ulong)num_kg) * 8ul;

  __global const uint* up1 = (__global const uint*)wu_ptr + ((ulong)nb_safe * (ulong)kb32) * 32ul;
  __global const ushort* up2 =
      (__global const ushort*)(wu_ptr + p1_bytes) + ((ulong)nb_safe * (ulong)num_kg) * 8ul;
  __global const ushort* up3 = (__global const ushort*)(wu_ptr + p1_bytes + p2_bytes) +
                               ((ulong)nb_safe * (ulong)num_kg) * 8ul;

  const uint slot_base = sg_id * 5u;

  for (uint j_base = 0u; j_base < total_cnt; j_base += m_chunk) {
    const uint cnt = min(m_chunk, total_cnt - j_base);
    const uint o0 = sorted_token_ids[p0 + j_base + 0u] * hidden_size;
    const uint o1 = (cnt > 1u) ? (sorted_token_ids[p0 + j_base + 1u] * hidden_size) : o0;
    const uint o2 = (cnt > 2u) ? (sorted_token_ids[p0 + j_base + 2u] * hidden_size) : o0;
    const uint o3 = (cnt > 3u) ? (sorted_token_ids[p0 + j_base + 3u] * hidden_size) : o0;
    const uint o4 = (cnt > 4u) ? (sorted_token_ids[p0 + j_base + 4u] * hidden_size) : o0;

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f, u4 = 0.0f;

    for (uint kb_tile = 0u; kb_tile < active_kb; kb_tile += 32u) {
      const uint tile_kb = min(32u, active_kb - kb_tile);
      mtp_v3_stage_eo_tile(X, o0, o1, o2, o3, o4, cnt, hidden_size, kb_tile << 5, tile_kb, lid,
                           lX, 256u, lX_sum, 32u);

      if (nb < nb_cnt) {
        if (!has_zp && gs_shift != 0u) {
          const uint pair_end_local = tile_kb & ~1u;
          const uint kb_step = k_par << 1;
#ifdef __OPENCL_C_VERSION__
          __attribute__((opencl_unroll_hint(1)))
#endif
          for (uint kb_local = k_slice << 1; kb_local < pair_end_local; kb_local += kb_step) {
            const uint kb = kb_tile + kb_local;
            {
              const float g_sc = u16_to_f32(gp2[(kb >> gs_shift) * 8u + lane]);
              const uint8 gw = intel_sub_group_block_read8(gp1 + kb * 32u);
              mtp_v3_one_blk32_nozp(gw.s0, gw.s1, gw.s2, gw.s3, g_sc,
                                    lX, 256u, lX_sum, 32u, kb_local, cnt, &g0, &g1, &g2, &g3, &g4);
              mtp_v3_one_blk32_nozp(gw.s4, gw.s5, gw.s6, gw.s7, g_sc,
                                    lX, 256u, lX_sum, 32u, kb_local + 1u, cnt, &g0, &g1, &g2, &g3, &g4);
            }
            {
              const float u_sc = u16_to_f32(up2[(kb >> gs_shift) * 8u + lane]);
              const uint8 uw = intel_sub_group_block_read8(up1 + kb * 32u);
              mtp_v3_one_blk32_nozp(uw.s0, uw.s1, uw.s2, uw.s3, u_sc,
                                    lX, 256u, lX_sum, 32u, kb_local, cnt, &u0, &u1, &u2, &u3, &u4);
              mtp_v3_one_blk32_nozp(uw.s4, uw.s5, uw.s6, uw.s7, u_sc,
                                    lX, 256u, lX_sum, 32u, kb_local + 1u, cnt, &u0, &u1, &u2, &u3, &u4);
            }
          }
          if (k_slice == 0u && tile_kb > pair_end_local) {
            const uint kb_local = pair_end_local;
            const uint kb = kb_tile + kb_local;
            const uint kg8 = (kb >> gs_shift) * 8u + lane;
            {
              const float g_sc = u16_to_f32(gp2[kg8]);
              const uint4 gw = intel_sub_group_block_read4(gp1 + kb * 32u);
              mtp_v3_one_blk32_nozp(gw.s0, gw.s1, gw.s2, gw.s3, g_sc,
                                    lX, 256u, lX_sum, 32u, kb_local, cnt, &g0, &g1, &g2, &g3, &g4);
            }
            {
              const float u_sc = u16_to_f32(up2[kg8]);
              const uint4 uw = intel_sub_group_block_read4(up1 + kb * 32u);
              mtp_v3_one_blk32_nozp(uw.s0, uw.s1, uw.s2, uw.s3, u_sc,
                                    lX, 256u, lX_sum, 32u, kb_local, cnt, &u0, &u1, &u2, &u3, &u4);
            }
          }
        } else {
#ifdef __OPENCL_C_VERSION__
          __attribute__((opencl_unroll_hint(1)))
#endif
          for (uint kb_local = k_slice; kb_local < tile_kb; kb_local += k_par) {
            const uint kb = kb_tile + kb_local;
            const uint kg8 = (kb >> gs_shift) * 8u + lane;
            {
              const ushort g_sw = gp2[kg8];
              const float g_sc = (has_zp == 2u) ? decode_w4_sw_scale(g_sw) : u16_to_f32(g_sw);
              const float g_zp = (has_zp == 2u) ? (g_sc * decode_w4_sw_zero(g_sw))
                                                : (has_zp ? u16_to_f32(gp3[kg8]) : 0.0f);
              const uint4 gw = intel_sub_group_block_read4(gp1 + kb * 32u);
              mtp_v3_one_blk32_zp(gw.s0, gw.s1, gw.s2, gw.s3, g_sc, g_zp, has_zp,
                                  lX, 256u, lX_sum, 32u, kb_local, cnt, &g0, &g1, &g2, &g3, &g4);
            }
            {
              const ushort u_sw = up2[kg8];
              const float u_sc = (has_zp == 2u) ? decode_w4_sw_scale(u_sw) : u16_to_f32(u_sw);
              const float u_zp = (has_zp == 2u) ? (u_sc * decode_w4_sw_zero(u_sw))
                                                : (has_zp ? u16_to_f32(up3[kg8]) : 0.0f);
              const uint4 uw = intel_sub_group_block_read4(up1 + kb * 32u);
              mtp_v3_one_blk32_zp(uw.s0, uw.s1, uw.s2, uw.s3, u_sc, u_zp, has_zp,
                                  lX, 256u, lX_sum, 32u, kb_local, cnt, &u0, &u1, &u2, &u3, &u4);
            }
          }
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (k_par == 1u) {
      if (nb < nb_cnt && n < inter_dim) {
        mid_out[(ulong)(p0 + j_base + 0u) * (ulong)inter_dim + (ulong)n] = mtp_silu(g0) * u0;
        if (cnt > 1u) {
          mid_out[(ulong)(p0 + j_base + 1u) * (ulong)inter_dim + (ulong)n] = mtp_silu(g1) * u1;
        }
        if (cnt > 2u) {
          mid_out[(ulong)(p0 + j_base + 2u) * (ulong)inter_dim + (ulong)n] = mtp_silu(g2) * u2;
        }
        if (cnt > 3u) {
          mid_out[(ulong)(p0 + j_base + 3u) * (ulong)inter_dim + (ulong)n] = mtp_silu(g3) * u3;
        }
        if (cnt > 4u) {
          mid_out[(ulong)(p0 + j_base + 4u) * (ulong)inter_dim + (ulong)n] = mtp_silu(g4) * u4;
        }
      }
    } else {
      red_g[(slot_base + 0u) * 8u + lane] = g0;
      red_u[(slot_base + 0u) * 8u + lane] = u0;
      if (cnt > 1u) {
        red_g[(slot_base + 1u) * 8u + lane] = g1;
        red_u[(slot_base + 1u) * 8u + lane] = u1;
      }
      if (cnt > 2u) {
        red_g[(slot_base + 2u) * 8u + lane] = g2;
        red_u[(slot_base + 2u) * 8u + lane] = u2;
      }
      if (cnt > 3u) {
        red_g[(slot_base + 3u) * 8u + lane] = g3;
        red_u[(slot_base + 3u) * 8u + lane] = u3;
      }
      if (cnt > 4u) {
        red_g[(slot_base + 4u) * 8u + lane] = g4;
        red_u[(slot_base + 4u) * 8u + lane] = u4;
      }
      barrier(CLK_LOCAL_MEM_FENCE);

      if (nb < nb_cnt && k_slice == 0u && n < inter_dim) {
        const uint nb_base = local_nb * k_par * 5u;
        for (uint j = 0u; j < cnt; ++j) {
          float gv = red_g[(nb_base + j) * 8u + lane];
          float uv = red_u[(nb_base + j) * 8u + lane];
          for (uint k = 1u; k < k_par; ++k) {
            gv += red_g[(nb_base + k * 5u + j) * 8u + lane];
            uv += red_u[(nb_base + k * 5u + j) * 8u + lane];
          }
          mid_out[(ulong)(p0 + j_base + j) * (ulong)inter_dim + (ulong)n] = mtp_silu(gv) * uv;
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_eu_down_w4_xe_v3_g128(
    __global const uchar* __restrict__ W_down_exps,
    uint gs_shift,
    uint has_zp,
    ulong down_stride,
    __global const uint* __restrict__ unique_expert_ids,
    __global const uint* __restrict__ unique_pair_offsets,
    __global const uint* __restrict__ unique_pair_counts,
    __global const uint* __restrict__ num_unique_dev,
    __global const float* __restrict__ mid_in,
    __global float* __restrict__ exp_out,
    uint hidden_size,
    uint inter_dim,
    uint k_par,
    uint m_chunk) {
  __local float4 lMid[5 * 128];     // 10.0 KiB: 5 tokens x 512 floats (1 single tile for inter_dim=512)
  __local float lMid_sum[5 * 16];   // 0.3125 KiB: 5 tokens x 16 block sums
  __local float red[40 * 8];        // 1.25 KiB: intra-WG k_par reduction (5 slots/SG)

  const uint u_idx = get_group_id(1);
  if (u_idx >= num_unique_dev[0]) return;

  const uint lid = get_local_id(0);
  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint total_sgs = get_local_size(0) >> 3;
  const uint nb_per_wg = total_sgs / k_par;
  const uint local_nb = sg_id / k_par;
  const uint k_slice = sg_id - local_nb * k_par;
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;
  const uint nb_cnt = (hidden_size + 7u) >> 3;
  const uint n = nb * 8u + lane;

  const uint e = unique_expert_ids[u_idx];
  const uint p0 = unique_pair_offsets[u_idx];
  const uint total_cnt = unique_pair_counts[u_idx];
  __global const uchar* wd_ptr = W_down_exps + (ulong)e * down_stride;

  const uint gs = 32u << gs_shift;
  const uint k_pad = (inter_dim + gs - 1u) & ~(gs - 1u);
  const uint kb32 = k_pad >> 5;
  const uint num_kg = kb32 >> gs_shift;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)num_kg * 16ul;
  const uint active_kb = (inter_dim + 31u) >> 5;
  const uint nb_safe = (nb < nb_cnt) ? nb : 0u;

  __global const uint* dp1 = (__global const uint*)wd_ptr + ((ulong)nb_safe * (ulong)kb32) * 32ul;
  __global const ushort* dp2 =
      (__global const ushort*)(wd_ptr + p1_bytes) + ((ulong)nb_safe * (ulong)num_kg) * 8ul;
  __global const ushort* dp3 = (__global const ushort*)(wd_ptr + p1_bytes + p2_bytes) +
                               ((ulong)nb_safe * (ulong)num_kg) * 8ul;

  const uint slot_base = sg_id * 5u;

  for (uint j_base = 0u; j_base < total_cnt; j_base += m_chunk) {
    const uint cnt = min(m_chunk, total_cnt - j_base);
    const uint o0 = (p0 + j_base + 0u) * inter_dim;
    const uint o1 = (cnt > 1u) ? ((p0 + j_base + 1u) * inter_dim) : o0;
    const uint o2 = (cnt > 2u) ? ((p0 + j_base + 2u) * inter_dim) : o0;
    const uint o3 = (cnt > 3u) ? ((p0 + j_base + 3u) * inter_dim) : o0;
    const uint o4 = (cnt > 4u) ? ((p0 + j_base + 4u) * inter_dim) : o0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;

    for (uint kb_tile = 0u; kb_tile < active_kb; kb_tile += 16u) {
      const uint tile_kb = min(16u, active_kb - kb_tile);
      mtp_v3_stage_eo_tile(mid_in, o0, o1, o2, o3, o4, cnt, inter_dim, kb_tile << 5, tile_kb, lid,
                           lMid, 128u, lMid_sum, 16u);

      if (nb < nb_cnt) {
        if (!has_zp && gs_shift != 0u) {
          const uint pair_end_local = tile_kb & ~1u;
          const uint kb_step = k_par << 1;
          for (uint kb_local = k_slice << 1; kb_local < pair_end_local; kb_local += kb_step) {
            const uint kb = kb_tile + kb_local;
            const float d_sc = u16_to_f32(dp2[(kb >> gs_shift) * 8u + lane]);
            const uint8 dw = intel_sub_group_block_read8(dp1 + kb * 32u);
            mtp_v3_dn_blk32_nozp(dw.s0, dw.s1, dw.s2, dw.s3, d_sc,
                                 lMid, lMid_sum, kb_local, cnt, &a0, &a1, &a2, &a3, &a4);
            mtp_v3_dn_blk32_nozp(dw.s4, dw.s5, dw.s6, dw.s7, d_sc,
                                 lMid, lMid_sum, kb_local + 1u, cnt, &a0, &a1, &a2, &a3, &a4);
          }
          if (k_slice == 0u && tile_kb > pair_end_local) {
            const uint kb_local = pair_end_local;
            const uint kb = kb_tile + kb_local;
            const float d_sc = u16_to_f32(dp2[(kb >> gs_shift) * 8u + lane]);
            const uint4 dw = intel_sub_group_block_read4(dp1 + kb * 32u);
            mtp_v3_dn_blk32_nozp(dw.s0, dw.s1, dw.s2, dw.s3, d_sc,
                                 lMid, lMid_sum, kb_local, cnt, &a0, &a1, &a2, &a3, &a4);
          }
        } else {
          for (uint kb_local = k_slice; kb_local < tile_kb; kb_local += k_par) {
            const uint kb = kb_tile + kb_local;
            const uint kg8 = (kb >> gs_shift) * 8u + lane;
            const ushort d_sw = dp2[kg8];
            const float d_sc = (has_zp == 2u) ? decode_w4_sw_scale(d_sw) : u16_to_f32(d_sw);
            const float d_zp = (has_zp == 2u) ? (d_sc * decode_w4_sw_zero(d_sw))
                                              : (has_zp ? u16_to_f32(dp3[kg8]) : 0.0f);
            const uint4 dw = intel_sub_group_block_read4(dp1 + kb * 32u);
            mtp_v3_dn_blk32_zp(dw.s0, dw.s1, dw.s2, dw.s3, d_sc, d_zp, has_zp,
                               lMid, lMid_sum, kb_local, cnt, &a0, &a1, &a2, &a3, &a4);
          }
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (k_par == 1u) {
      if (nb < nb_cnt && n < hidden_size) {
        exp_out[(ulong)(p0 + j_base + 0u) * (ulong)hidden_size + (ulong)n] = a0;
        if (cnt > 1u) exp_out[(ulong)(p0 + j_base + 1u) * (ulong)hidden_size + (ulong)n] = a1;
        if (cnt > 2u) exp_out[(ulong)(p0 + j_base + 2u) * (ulong)hidden_size + (ulong)n] = a2;
        if (cnt > 3u) exp_out[(ulong)(p0 + j_base + 3u) * (ulong)hidden_size + (ulong)n] = a3;
        if (cnt > 4u) exp_out[(ulong)(p0 + j_base + 4u) * (ulong)hidden_size + (ulong)n] = a4;
      }
    } else {
      red[(slot_base + 0u) * 8u + lane] = a0;
      if (cnt > 1u) red[(slot_base + 1u) * 8u + lane] = a1;
      if (cnt > 2u) red[(slot_base + 2u) * 8u + lane] = a2;
      if (cnt > 3u) red[(slot_base + 3u) * 8u + lane] = a3;
      if (cnt > 4u) red[(slot_base + 4u) * 8u + lane] = a4;
      barrier(CLK_LOCAL_MEM_FENCE);

      if (nb < nb_cnt && k_slice == 0u && n < hidden_size) {
        const uint nb_base = local_nb * k_par * 5u;
        for (uint j = 0u; j < cnt; ++j) {
          float sum = red[(nb_base + j) * 8u + lane];
          for (uint k = 1u; k < k_par; ++k) {
            sum += red[(nb_base + k * 5u + j) * 8u + lane];
          }
          exp_out[(ulong)(p0 + j_base + j) * (ulong)hidden_size + (ulong)n] = sum;
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }
}
// END_T38_MTP_EU_V3


// BEGIN_T48_MTP_EU_V4
// ============================================================================
// Ticket 48: Low-SLM (<= 2 KiB!) High-Occupancy W4_XE Expert-Union V4 Kernels
//   - Cuts SLM from 18.9 KiB (V3) -> 2.0 KiB (Gate+Up) / 1.0 KiB (Down),
//     restoring 75-100% HW thread occupancy on 64 KiB/Xe-core!
//   - Streams hot activations via L1/L3-cached OPT_LOAD_X4 (LSC_LDCC_L1C_L3C)
//     while weights bypass L3 (-cl-load-cache-default=5) via 256B block_read8
//     + block_read_us2.
//   - Compile-time specialized BM in {1, 2, 3, 4}: ZERO inner-loop `if (cnt > ...)`
//     branches and ZERO GRF register spills at 128-GRF!
//   - Ticket 05 (v15): gs_shift != 0 shared-scale paired block_read8 fast paths
//     (MTP_V4_*_NOZP_SHARED_LOOP) for W4_XE g64/g128.
//   - Ticket 11 (v15): V4 stays BM<=4 (the BM=5 path pushed this kernel to
//     private_size=128 spills). M=5 single-pass requests are routed to the
//     spill-free V3 runtime-cnt kernel in xe_mtp_dispatch.cpp.
// ============================================================================

inline float mtp_v4_dot_eo_pair(float4 qe, float4 qo, float4 xa, float4 xb) {
  const float4 xe = (float4)(xa.x, xa.z, xb.x, xb.z);
  const float4 xo = (float4)(xa.y, xa.w, xb.y, xb.w);
  return dot(qe, xe) + dot(qo, xo);
}

#ifdef __OPENCL_C_VERSION__
#define MTP_V4_UNROLL_1 __attribute__((opencl_unroll_hint(1)))
#else
#define MTP_V4_UNROLL_1
#endif

// Fold dynamic K4 into base pointer so __builtin_IB_lsc_load_global_uint4 receives ONLY
// compile-time integer literals (0 and 1)!
#define MTP_V4_ACC_1(QE, QO, K4, X_BASE, Q0, Q1, Q2, Q3, S0, S1, S2, S3) \
  { __global const float* _p0 = (X_BASE) + o0 + ((K4) << 2); \
    const float4 _xa = OPT_LOAD_X4(_p0, 0); \
    const float4 _xb = OPT_LOAD_X4(_p0, 1); \
    (S0) += mtp_sum_f4(_xa + _xb); \
    (Q0) += mtp_v4_dot_eo_pair((QE), (QO), _xa, _xb); }

#define MTP_V4_ACC_2(QE, QO, K4, X_BASE, Q0, Q1, Q2, Q3, S0, S1, S2, S3) \
  MTP_V4_ACC_1(QE, QO, K4, X_BASE, Q0, Q1, Q2, Q3, S0, S1, S2, S3) \
  { __global const float* _p1 = (X_BASE) + o1 + ((K4) << 2); \
    const float4 _xa = OPT_LOAD_X4(_p1, 0); \
    const float4 _xb = OPT_LOAD_X4(_p1, 1); \
    (S1) += mtp_sum_f4(_xa + _xb); \
    (Q1) += mtp_v4_dot_eo_pair((QE), (QO), _xa, _xb); }

#define MTP_V4_ACC_3(QE, QO, K4, X_BASE, Q0, Q1, Q2, Q3, S0, S1, S2, S3) \
  MTP_V4_ACC_2(QE, QO, K4, X_BASE, Q0, Q1, Q2, Q3, S0, S1, S2, S3) \
  { __global const float* _p2 = (X_BASE) + o2 + ((K4) << 2); \
    const float4 _xa = OPT_LOAD_X4(_p2, 0); \
    const float4 _xb = OPT_LOAD_X4(_p2, 1); \
    (S2) += mtp_sum_f4(_xa + _xb); \
    (Q2) += mtp_v4_dot_eo_pair((QE), (QO), _xa, _xb); }

#define MTP_V4_ACC_4(QE, QO, K4, X_BASE, Q0, Q1, Q2, Q3, S0, S1, S2, S3) \
  MTP_V4_ACC_3(QE, QO, K4, X_BASE, Q0, Q1, Q2, Q3, S0, S1, S2, S3) \
  { __global const float* _p3 = (X_BASE) + o3 + ((K4) << 2); \
    const float4 _xa = OPT_LOAD_X4(_p3, 0); \
    const float4 _xb = OPT_LOAD_X4(_p3, 1); \
    (S3) += mtp_sum_f4(_xa + _xb); \
    (Q3) += mtp_v4_dot_eo_pair((QE), (QO), _xa, _xb); }

#define MTP_V4_FINAL_NOZP_1(SC, Q0, Q1, Q2, Q3, S0, S1, S2, S3, A0, A1, A2, A3) \
  (A0) = fma((SC), fma(-8.0f, (S0), (Q0)), (A0));

#define MTP_V4_FINAL_NOZP_2(SC, Q0, Q1, Q2, Q3, S0, S1, S2, S3, A0, A1, A2, A3) \
  MTP_V4_FINAL_NOZP_1(SC, Q0, Q1, Q2, Q3, S0, S1, S2, S3, A0, A1, A2, A3) \
  (A1) = fma((SC), fma(-8.0f, (S1), (Q1)), (A1));

#define MTP_V4_FINAL_NOZP_3(SC, Q0, Q1, Q2, Q3, S0, S1, S2, S3, A0, A1, A2, A3) \
  MTP_V4_FINAL_NOZP_2(SC, Q0, Q1, Q2, Q3, S0, S1, S2, S3, A0, A1, A2, A3) \
  (A2) = fma((SC), fma(-8.0f, (S2), (Q2)), (A2));

#define MTP_V4_FINAL_NOZP_4(SC, Q0, Q1, Q2, Q3, S0, S1, S2, S3, A0, A1, A2, A3) \
  MTP_V4_FINAL_NOZP_3(SC, Q0, Q1, Q2, Q3, S0, S1, S2, S3, A0, A1, A2, A3) \
  (A3) = fma((SC), fma(-8.0f, (S3), (Q3)), (A3));

#define MTP_V4_BLK32_NOZP(BM, W0, W1, W2, W3, SC, KB, X_BASE, A0, A1, A2, A3) \
  do { \
    const uint _k4 = (KB) << 3; \
    float _q0 = 0.0f, _q1 = 0.0f, _q2 = 0.0f, _q3 = 0.0f; \
    float _s0 = 0.0f, _s1 = 0.0f, _s2 = 0.0f, _s3 = 0.0f; \
    (void)_q1; (void)_q2; (void)_q3; (void)_s1; (void)_s2; (void)_s3; \
    float4 _qe, _qo; \
    unpack_nib8_u4((W0), &_qe, &_qo); \
    MTP_V4_ACC_##BM(_qe, _qo, _k4 + 0u, (X_BASE), _q0, _q1, _q2, _q3, _s0, _s1, _s2, _s3) \
    unpack_nib8_u4((W1), &_qe, &_qo); \
    MTP_V4_ACC_##BM(_qe, _qo, _k4 + 2u, (X_BASE), _q0, _q1, _q2, _q3, _s0, _s1, _s2, _s3) \
    unpack_nib8_u4((W2), &_qe, &_qo); \
    MTP_V4_ACC_##BM(_qe, _qo, _k4 + 4u, (X_BASE), _q0, _q1, _q2, _q3, _s0, _s1, _s2, _s3) \
    unpack_nib8_u4((W3), &_qe, &_qo); \
    MTP_V4_ACC_##BM(_qe, _qo, _k4 + 6u, (X_BASE), _q0, _q1, _q2, _q3, _s0, _s1, _s2, _s3) \
    MTP_V4_FINAL_NOZP_##BM((SC), _q0, _q1, _q2, _q3, _s0, _s1, _s2, _s3, (A0), (A1), (A2), (A3)) \
  } while (0)

#define MTP_V4_GU_NOZP_LOOP(BM) \
  do { \
    uint kb = k_slice << 1; \
    if (kb < pair_end) { \
      ushort2 gsc2_cur = intel_sub_group_block_read_us2(gp2 + kb * 8u); \
      uint8 gw_cur = intel_sub_group_block_read8(gp1 + kb * 32u); \
      MTP_V4_UNROLL_1 \
      for (; kb + kb_step < pair_end; kb += kb_step) { \
        const uint kb_next = kb + kb_step; \
        const ushort2 gsc2_next = intel_sub_group_block_read_us2(gp2 + kb_next * 8u); \
        const uint8 gw_next = intel_sub_group_block_read8(gp1 + kb_next * 32u); \
        MTP_V4_BLK32_NOZP(BM, gw_cur.s0, gw_cur.s1, gw_cur.s2, gw_cur.s3, u16_to_f32(gsc2_cur.s0), kb, X, g0, g1, g2, g3); \
        MTP_V4_BLK32_NOZP(BM, gw_cur.s4, gw_cur.s5, gw_cur.s6, gw_cur.s7, u16_to_f32(gsc2_cur.s1), kb + 1u, X, g0, g1, g2, g3); \
        gsc2_cur = gsc2_next; \
        gw_cur = gw_next; \
      } \
      MTP_V4_BLK32_NOZP(BM, gw_cur.s0, gw_cur.s1, gw_cur.s2, gw_cur.s3, u16_to_f32(gsc2_cur.s0), kb, X, g0, g1, g2, g3); \
      MTP_V4_BLK32_NOZP(BM, gw_cur.s4, gw_cur.s5, gw_cur.s6, gw_cur.s7, u16_to_f32(gsc2_cur.s1), kb + 1u, X, g0, g1, g2, g3); \
    } \
    kb = k_slice << 1; \
    if (kb < pair_end) { \
      ushort2 usc2_cur = intel_sub_group_block_read_us2(up2 + kb * 8u); \
      uint8 uw_cur = intel_sub_group_block_read8(up1 + kb * 32u); \
      MTP_V4_UNROLL_1 \
      for (; kb + kb_step < pair_end; kb += kb_step) { \
        const uint kb_next = kb + kb_step; \
        const ushort2 usc2_next = intel_sub_group_block_read_us2(up2 + kb_next * 8u); \
        const uint8 uw_next = intel_sub_group_block_read8(up1 + kb_next * 32u); \
        MTP_V4_BLK32_NOZP(BM, uw_cur.s0, uw_cur.s1, uw_cur.s2, uw_cur.s3, u16_to_f32(usc2_cur.s0), kb, X, u0, u1, u2, u3); \
        MTP_V4_BLK32_NOZP(BM, uw_cur.s4, uw_cur.s5, uw_cur.s6, uw_cur.s7, u16_to_f32(usc2_cur.s1), kb + 1u, X, u0, u1, u2, u3); \
        usc2_cur = usc2_next; \
        uw_cur = uw_next; \
      } \
      MTP_V4_BLK32_NOZP(BM, uw_cur.s0, uw_cur.s1, uw_cur.s2, uw_cur.s3, u16_to_f32(usc2_cur.s0), kb, X, u0, u1, u2, u3); \
      MTP_V4_BLK32_NOZP(BM, uw_cur.s4, uw_cur.s5, uw_cur.s6, uw_cur.s7, u16_to_f32(usc2_cur.s1), kb + 1u, X, u0, u1, u2, u3); \
    } \
  } while (0)

#define MTP_V4_DN_NOZP_LOOP(BM) \
  do { \
    uint kb = k_slice << 1; \
    if (kb < pair_end) { \
      ushort2 dsc2_cur = intel_sub_group_block_read_us2(dp2 + kb * 8u); \
      uint8 dw_cur = intel_sub_group_block_read8(dp1 + kb * 32u); \
      MTP_V4_UNROLL_1 \
      for (; kb + kb_step < pair_end; kb += kb_step) { \
        const uint kb_next = kb + kb_step; \
        const ushort2 dsc2_next = intel_sub_group_block_read_us2(dp2 + kb_next * 8u); \
        const uint8 dw_next = intel_sub_group_block_read8(dp1 + kb_next * 32u); \
        MTP_V4_BLK32_NOZP(BM, dw_cur.s0, dw_cur.s1, dw_cur.s2, dw_cur.s3, u16_to_f32(dsc2_cur.s0), kb, mid_in, a0, a1, a2, a3); \
        MTP_V4_BLK32_NOZP(BM, dw_cur.s4, dw_cur.s5, dw_cur.s6, dw_cur.s7, u16_to_f32(dsc2_cur.s1), kb + 1u, mid_in, a0, a1, a2, a3); \
        dsc2_cur = dsc2_next; \
        dw_cur = dw_next; \
      } \
      MTP_V4_BLK32_NOZP(BM, dw_cur.s0, dw_cur.s1, dw_cur.s2, dw_cur.s3, u16_to_f32(dsc2_cur.s0), kb, mid_in, a0, a1, a2, a3); \
      MTP_V4_BLK32_NOZP(BM, dw_cur.s4, dw_cur.s5, dw_cur.s6, dw_cur.s7, u16_to_f32(dsc2_cur.s1), kb + 1u, mid_in, a0, a1, a2, a3); \
    } \
  } while (0)

// GEMM_T05: shared-scale pair loops for gs_shift != 0 (g64/g128 W4_XE): both 32-element halves
// of a 256B block_read8 pair use the same FP16 group scale.
#define MTP_V4_GU_NOZP_SHARED_LOOP(BM) \
  do { \
    uint kb = k_slice << 1; \
    if (kb < pair_end) { \
      float gsc_cur = u16_to_f32(gp2[(kb >> gs_shift) * 8u + lane]); \
      uint8 gw_cur = intel_sub_group_block_read8(gp1 + kb * 32u); \
      MTP_V4_UNROLL_1 \
      for (; kb + kb_step < pair_end; kb += kb_step) { \
        const uint kb_next = kb + kb_step; \
        const float gsc_next = u16_to_f32(gp2[(kb_next >> gs_shift) * 8u + lane]); \
        const uint8 gw_next = intel_sub_group_block_read8(gp1 + kb_next * 32u); \
        MTP_V4_BLK32_NOZP(BM, gw_cur.s0, gw_cur.s1, gw_cur.s2, gw_cur.s3, gsc_cur, kb, X, g0, g1, g2, g3); \
        MTP_V4_BLK32_NOZP(BM, gw_cur.s4, gw_cur.s5, gw_cur.s6, gw_cur.s7, gsc_cur, kb + 1u, X, g0, g1, g2, g3); \
        gsc_cur = gsc_next; \
        gw_cur = gw_next; \
      } \
      MTP_V4_BLK32_NOZP(BM, gw_cur.s0, gw_cur.s1, gw_cur.s2, gw_cur.s3, gsc_cur, kb, X, g0, g1, g2, g3); \
      MTP_V4_BLK32_NOZP(BM, gw_cur.s4, gw_cur.s5, gw_cur.s6, gw_cur.s7, gsc_cur, kb + 1u, X, g0, g1, g2, g3); \
    } \
    kb = k_slice << 1; \
    if (kb < pair_end) { \
      float usc_cur = u16_to_f32(up2[(kb >> gs_shift) * 8u + lane]); \
      uint8 uw_cur = intel_sub_group_block_read8(up1 + kb * 32u); \
      MTP_V4_UNROLL_1 \
      for (; kb + kb_step < pair_end; kb += kb_step) { \
        const uint kb_next = kb + kb_step; \
        const float usc_next = u16_to_f32(up2[(kb_next >> gs_shift) * 8u + lane]); \
        const uint8 uw_next = intel_sub_group_block_read8(up1 + kb_next * 32u); \
        MTP_V4_BLK32_NOZP(BM, uw_cur.s0, uw_cur.s1, uw_cur.s2, uw_cur.s3, usc_cur, kb, X, u0, u1, u2, u3); \
        MTP_V4_BLK32_NOZP(BM, uw_cur.s4, uw_cur.s5, uw_cur.s6, uw_cur.s7, usc_cur, kb + 1u, X, u0, u1, u2, u3); \
        usc_cur = usc_next; \
        uw_cur = uw_next; \
      } \
      MTP_V4_BLK32_NOZP(BM, uw_cur.s0, uw_cur.s1, uw_cur.s2, uw_cur.s3, usc_cur, kb, X, u0, u1, u2, u3); \
      MTP_V4_BLK32_NOZP(BM, uw_cur.s4, uw_cur.s5, uw_cur.s6, uw_cur.s7, usc_cur, kb + 1u, X, u0, u1, u2, u3); \
    } \
  } while (0)

#define MTP_V4_DN_NOZP_SHARED_LOOP(BM) \
  do { \
    uint kb = k_slice << 1; \
    if (kb < pair_end) { \
      float dsc_cur = u16_to_f32(dp2[(kb >> gs_shift) * 8u + lane]); \
      uint8 dw_cur = intel_sub_group_block_read8(dp1 + kb * 32u); \
      MTP_V4_UNROLL_1 \
      for (; kb + kb_step < pair_end; kb += kb_step) { \
        const uint kb_next = kb + kb_step; \
        const float dsc_next = u16_to_f32(dp2[(kb_next >> gs_shift) * 8u + lane]); \
        const uint8 dw_next = intel_sub_group_block_read8(dp1 + kb_next * 32u); \
        MTP_V4_BLK32_NOZP(BM, dw_cur.s0, dw_cur.s1, dw_cur.s2, dw_cur.s3, dsc_cur, kb, mid_in, a0, a1, a2, a3); \
        MTP_V4_BLK32_NOZP(BM, dw_cur.s4, dw_cur.s5, dw_cur.s6, dw_cur.s7, dsc_cur, kb + 1u, mid_in, a0, a1, a2, a3); \
        dsc_cur = dsc_next; \
        dw_cur = dw_next; \
      } \
      MTP_V4_BLK32_NOZP(BM, dw_cur.s0, dw_cur.s1, dw_cur.s2, dw_cur.s3, dsc_cur, kb, mid_in, a0, a1, a2, a3); \
      MTP_V4_BLK32_NOZP(BM, dw_cur.s4, dw_cur.s5, dw_cur.s6, dw_cur.s7, dsc_cur, kb + 1u, mid_in, a0, a1, a2, a3); \
    } \
  } while (0)

inline void mtp_v4_blk32_generic(__global const float* __restrict__ X,
                                 uint o0, uint o1, uint o2, uint o3,
                                 uint cnt, uint K_dim, uint kb,
                                 uint w0, uint w1, uint w2, uint w3,
                                 float sc, float zp, uint has_zp,
                                 float* a0, float* a1, float* a2, float* a3) {
  const uint wa[4] = {w0, w1, w2, w3};
  float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  const uint k_base = kb << 5;
  if (((K_dim & 3u) == 0u) && (k_base + 32u <= K_dim)) {
    for (uint u = 0u; u < 4u; ++u) {
      float4 qe, qo;
      unpack_nib8_u4(wa[u], &qe, &qo);
      const uint k_off = k_base + (u << 3);
      {
        __global const float* p0 = X + o0 + k_off;
        const float4 xa = OPT_LOAD_X4(p0, 0);
        const float4 xb = OPT_LOAD_X4(p0, 1);
        s0 += mtp_sum_f4(xa + xb);
        q0 += mtp_v4_dot_eo_pair(qe, qo, xa, xb);
      }
      if (cnt > 1u) {
        __global const float* p1 = X + o1 + k_off;
        const float4 xa = OPT_LOAD_X4(p1, 0);
        const float4 xb = OPT_LOAD_X4(p1, 1);
        s1 += mtp_sum_f4(xa + xb);
        q1 += mtp_v4_dot_eo_pair(qe, qo, xa, xb);
      }
      if (cnt > 2u) {
        __global const float* p2 = X + o2 + k_off;
        const float4 xa = OPT_LOAD_X4(p2, 0);
        const float4 xb = OPT_LOAD_X4(p2, 1);
        s2 += mtp_sum_f4(xa + xb);
        q2 += mtp_v4_dot_eo_pair(qe, qo, xa, xb);
      }
      if (cnt > 3u) {
        __global const float* p3 = X + o3 + k_off;
        const float4 xa = OPT_LOAD_X4(p3, 0);
        const float4 xb = OPT_LOAD_X4(p3, 1);
        s3 += mtp_sum_f4(xa + xb);
        q3 += mtp_v4_dot_eo_pair(qe, qo, xa, xb);
      }
    }
  } else {
    for (uint u = 0u; u < 4u; ++u) {
      const uint wu = wa[u];
      for (uint nib = 0u; nib < 8u; ++nib) {
        const uint k = k_base + u * 8u + nib;
        if (k < K_dim) {
          const float wv = (float)((wu >> (nib * 4u)) & 0xFu);
          const float x0 = OPT_LOAD_F32(X + o0 + k);
          s0 += x0; q0 = fma(wv, x0, q0);
          if (cnt > 1u) { const float x1 = OPT_LOAD_F32(X + o1 + k); s1 += x1; q1 = fma(wv, x1, q1); }
          if (cnt > 2u) { const float x2 = OPT_LOAD_F32(X + o2 + k); s2 += x2; q2 = fma(wv, x2, q2); }
          if (cnt > 3u) { const float x3 = OPT_LOAD_F32(X + o3 + k); s3 += x3; q3 = fma(wv, x3, q3); }
        }
      }
    }
  }
  if (has_zp) {
    *a0 = fma(sc, q0, fma(-zp, s0, *a0));
    if (cnt > 1u) *a1 = fma(sc, q1, fma(-zp, s1, *a1));
    if (cnt > 2u) *a2 = fma(sc, q2, fma(-zp, s2, *a2));
    if (cnt > 3u) *a3 = fma(sc, q3, fma(-zp, s3, *a3));
  } else {
    *a0 = fma(sc, fma(-8.0f, s0, q0), *a0);
    if (cnt > 1u) *a1 = fma(sc, fma(-8.0f, s1, q1), *a1);
    if (cnt > 2u) *a2 = fma(sc, fma(-8.0f, s2, q2), *a2);
    if (cnt > 3u) *a3 = fma(sc, fma(-8.0f, s3, q3), *a3);
  }
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_eu_gate_up_swiglu_w4_xe_v4(
    __global const uchar* __restrict__ W_gate_exps,
    __global const uchar* __restrict__ W_up_exps,
    uint gs_shift,
    uint has_zp,
    ulong gate_stride,
    ulong up_stride,
    __global const uint* __restrict__ unique_expert_ids,
    __global const uint* __restrict__ unique_pair_offsets,
    __global const uint* __restrict__ unique_pair_counts,
    __global const uint* __restrict__ sorted_token_ids,
    __global const uint* __restrict__ num_unique_dev,
    __global const float* __restrict__ X,
    __global float* __restrict__ mid_out,
    uint inter_dim,
    uint hidden_size,
    uint k_par) {
  __local float red_g[32 * 8];    // 1.0 KiB
  __local float red_u[32 * 8];    // 1.0 KiB (Total SLM = 2.0 KiB <= 4 KiB!)

  const uint u_idx = get_group_id(1);
  if (u_idx >= OPT_LOAD_U32(num_unique_dev)) return;

  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint total_sgs = get_local_size(0) >> 3;
  const uint nb_per_wg = total_sgs / k_par;
  const uint local_nb = sg_id / k_par;
  const uint k_slice = sg_id - local_nb * k_par;
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;
  const uint nb_cnt = (inter_dim + 7u) >> 3;
  const uint n = nb * 8u + lane;

  const uint e = OPT_LOAD_U32(unique_expert_ids + u_idx);
  const uint p0 = OPT_LOAD_U32(unique_pair_offsets + u_idx);
  const uint total_cnt = OPT_LOAD_U32(unique_pair_counts + u_idx);
  __global const uchar* wg_ptr = W_gate_exps + (ulong)e * gate_stride;
  __global const uchar* wu_ptr = W_up_exps + (ulong)e * up_stride;

  const uint gs = 32u << gs_shift;
  const uint k_pad = (hidden_size + gs - 1u) & ~(gs - 1u);
  const uint kb32 = k_pad >> 5;
  const uint num_kg = kb32 >> gs_shift;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)num_kg * 16ul;
  const uint full_kb32 = hidden_size >> 5;
  const uint active_kb = (hidden_size + 31u) >> 5;
  const uint nb_safe = (nb < nb_cnt) ? nb : 0u;

  __global const uint* gp1 = (__global const uint*)wg_ptr + ((ulong)nb_safe * (ulong)kb32) * 32ul;
  __global const ushort* gp2 =
      (__global const ushort*)(wg_ptr + p1_bytes) + ((ulong)nb_safe * (ulong)num_kg) * 8ul;
  __global const ushort* gp3 = (__global const ushort*)(wg_ptr + p1_bytes + p2_bytes) +
                               ((ulong)nb_safe * (ulong)num_kg) * 8ul;

  __global const uint* up1 = (__global const uint*)wu_ptr + ((ulong)nb_safe * (ulong)kb32) * 32ul;
  __global const ushort* up2 =
      (__global const ushort*)(wu_ptr + p1_bytes) + ((ulong)nb_safe * (ulong)num_kg) * 8ul;
  __global const ushort* up3 = (__global const ushort*)(wu_ptr + p1_bytes + p2_bytes) +
                               ((ulong)nb_safe * (ulong)num_kg) * 8ul;

  const uint slot_base = sg_id * 4u;

  for (uint j_base = 0u; j_base < total_cnt; j_base += 4u) {
    const uint cnt = min(4u, total_cnt - j_base);
    const uint o0 = OPT_LOAD_U32(sorted_token_ids + p0 + j_base + 0u) * hidden_size;
    const uint o1 = (cnt > 1u) ? (OPT_LOAD_U32(sorted_token_ids + p0 + j_base + 1u) * hidden_size) : o0;
    const uint o2 = (cnt > 2u) ? (OPT_LOAD_U32(sorted_token_ids + p0 + j_base + 2u) * hidden_size) : o0;
    const uint o3 = (cnt > 3u) ? (OPT_LOAD_U32(sorted_token_ids + p0 + j_base + 3u) * hidden_size) : o0;

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

    if (nb < nb_cnt) {
      if (!has_zp && gs_shift == 0u && ((hidden_size & 3u) == 0u)) {
        const uint pair_end = full_kb32 & ~1u;
        const uint kb_step = k_par << 1;
        if (cnt == 1u) {
          MTP_V4_GU_NOZP_LOOP(1);
        } else if (cnt == 2u) {
          MTP_V4_GU_NOZP_LOOP(2);
        } else if (cnt == 3u) {
          MTP_V4_GU_NOZP_LOOP(3);
        } else {
          MTP_V4_GU_NOZP_LOOP(4);
        }
        if (k_slice == 0u) {
          for (uint kb = pair_end; kb < active_kb; ++kb) {
            {
              const float g_sc = u16_to_f32(gp2[kb * 8u + lane]);
              const uint4 gw = intel_sub_group_block_read4(gp1 + kb * 32u);
              mtp_v4_blk32_generic(X, o0, o1, o2, o3, cnt, hidden_size, kb,
                                   gw.s0, gw.s1, gw.s2, gw.s3, g_sc, 0.0f, 0u,
                                   &g0, &g1, &g2, &g3);
            }
            {
              const float u_sc = u16_to_f32(up2[kb * 8u + lane]);
              const uint4 uw = intel_sub_group_block_read4(up1 + kb * 32u);
              mtp_v4_blk32_generic(X, o0, o1, o2, o3, cnt, hidden_size, kb,
                                   uw.s0, uw.s1, uw.s2, uw.s3, u_sc, 0.0f, 0u,
                                   &u0, &u1, &u2, &u3);
            }
          }
        }
      } else {
        MTP_V4_UNROLL_1
        for (uint kb = k_slice; kb < active_kb; kb += k_par) {
          const uint kg8 = (kb >> gs_shift) * 8u + lane;
          {
            const ushort g_sw = gp2[kg8];
            const float g_sc = (has_zp == 2u) ? decode_w4_sw_scale(g_sw) : u16_to_f32(g_sw);
            const float g_zp = (has_zp == 2u) ? (g_sc * decode_w4_sw_zero(g_sw))
                                              : (has_zp ? u16_to_f32(gp3[kg8]) : 0.0f);
            const uint4 gw = intel_sub_group_block_read4(gp1 + kb * 32u);
            mtp_v4_blk32_generic(X, o0, o1, o2, o3, cnt, hidden_size, kb,
                                 gw.s0, gw.s1, gw.s2, gw.s3, g_sc, g_zp, has_zp,
                                 &g0, &g1, &g2, &g3);
          }
          {
            const ushort u_sw = up2[kg8];
            const float u_sc = (has_zp == 2u) ? decode_w4_sw_scale(u_sw) : u16_to_f32(u_sw);
            const float u_zp = (has_zp == 2u) ? (u_sc * decode_w4_sw_zero(u_sw))
                                              : (has_zp ? u16_to_f32(up3[kg8]) : 0.0f);
            const uint4 uw = intel_sub_group_block_read4(up1 + kb * 32u);
            mtp_v4_blk32_generic(X, o0, o1, o2, o3, cnt, hidden_size, kb,
                                 uw.s0, uw.s1, uw.s2, uw.s3, u_sc, u_zp, has_zp,
                                 &u0, &u1, &u2, &u3);
          }
        }
      }
    }

    if (k_par == 1u) {
      if (nb < nb_cnt && n < inter_dim) {
        mid_out[(ulong)(p0 + j_base + 0u) * (ulong)inter_dim + (ulong)n] = mtp_silu(g0) * u0;
        if (cnt > 1u) mid_out[(ulong)(p0 + j_base + 1u) * (ulong)inter_dim + (ulong)n] = mtp_silu(g1) * u1;
        if (cnt > 2u) mid_out[(ulong)(p0 + j_base + 2u) * (ulong)inter_dim + (ulong)n] = mtp_silu(g2) * u2;
        if (cnt > 3u) mid_out[(ulong)(p0 + j_base + 3u) * (ulong)inter_dim + (ulong)n] = mtp_silu(g3) * u3;
      }
    } else {
      red_g[(slot_base + 0u) * 8u + lane] = g0;
      red_u[(slot_base + 0u) * 8u + lane] = u0;
      if (cnt > 1u) {
        red_g[(slot_base + 1u) * 8u + lane] = g1;
        red_u[(slot_base + 1u) * 8u + lane] = u1;
      }
      if (cnt > 2u) {
        red_g[(slot_base + 2u) * 8u + lane] = g2;
        red_u[(slot_base + 2u) * 8u + lane] = u2;
      }
      if (cnt > 3u) {
        red_g[(slot_base + 3u) * 8u + lane] = g3;
        red_u[(slot_base + 3u) * 8u + lane] = u3;
      }
      barrier(CLK_LOCAL_MEM_FENCE);

      if (nb < nb_cnt && k_slice == 0u && n < inter_dim) {
        const uint nb_base = local_nb * k_par * 4u;
        for (uint j = 0u; j < cnt; ++j) {
          float gv = red_g[(nb_base + j) * 8u + lane];
          float uv = red_u[(nb_base + j) * 8u + lane];
          for (uint k = 1u; k < k_par; ++k) {
            gv += red_g[(nb_base + k * 4u + j) * 8u + lane];
            uv += red_u[(nb_base + k * 4u + j) * 8u + lane];
          }
          mid_out[(ulong)(p0 + j_base + j) * (ulong)inter_dim + (ulong)n] = mtp_silu(gv) * uv;
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_eu_down_w4_xe_v4(
    __global const uchar* __restrict__ W_down_exps,
    uint gs_shift,
    uint has_zp,
    ulong down_stride,
    __global const uint* __restrict__ unique_expert_ids,
    __global const uint* __restrict__ unique_pair_offsets,
    __global const uint* __restrict__ unique_pair_counts,
    __global const uint* __restrict__ num_unique_dev,
    __global const float* __restrict__ mid_in,
    __global float* __restrict__ exp_out,
    uint hidden_size,
    uint inter_dim,
    uint k_par) {
  __local float red[32 * 8];      // 1.0 KiB (Total SLM = 1.0 KiB <= 4 KiB!)

  const uint u_idx = get_group_id(1);
  if (u_idx >= OPT_LOAD_U32(num_unique_dev)) return;

  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint total_sgs = get_local_size(0) >> 3;
  const uint nb_per_wg = total_sgs / k_par;
  const uint local_nb = sg_id / k_par;
  const uint k_slice = sg_id - local_nb * k_par;
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;
  const uint nb_cnt = (hidden_size + 7u) >> 3;
  const uint n = nb * 8u + lane;

  const uint e = OPT_LOAD_U32(unique_expert_ids + u_idx);
  const uint p0 = OPT_LOAD_U32(unique_pair_offsets + u_idx);
  const uint total_cnt = OPT_LOAD_U32(unique_pair_counts + u_idx);
  __global const uchar* wd_ptr = W_down_exps + (ulong)e * down_stride;

  const uint gs = 32u << gs_shift;
  const uint k_pad = (inter_dim + gs - 1u) & ~(gs - 1u);
  const uint kb32 = k_pad >> 5;
  const uint num_kg = kb32 >> gs_shift;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)num_kg * 16ul;
  const uint full_kb32 = inter_dim >> 5;
  const uint active_kb = (inter_dim + 31u) >> 5;
  const uint nb_safe = (nb < nb_cnt) ? nb : 0u;

  __global const uint* dp1 = (__global const uint*)wd_ptr + ((ulong)nb_safe * (ulong)kb32) * 32ul;
  __global const ushort* dp2 =
      (__global const ushort*)(wd_ptr + p1_bytes) + ((ulong)nb_safe * (ulong)num_kg) * 8ul;
  __global const ushort* dp3 = (__global const ushort*)(wd_ptr + p1_bytes + p2_bytes) +
                               ((ulong)nb_safe * (ulong)num_kg) * 8ul;

  const uint slot_base = sg_id * 4u;

  for (uint j_base = 0u; j_base < total_cnt; j_base += 4u) {
    const uint cnt = min(4u, total_cnt - j_base);
    const uint o0 = (p0 + j_base + 0u) * inter_dim;
    const uint o1 = (cnt > 1u) ? ((p0 + j_base + 1u) * inter_dim) : o0;
    const uint o2 = (cnt > 2u) ? ((p0 + j_base + 2u) * inter_dim) : o0;
    const uint o3 = (cnt > 3u) ? ((p0 + j_base + 3u) * inter_dim) : o0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    if (nb < nb_cnt) {
      if (!has_zp && gs_shift == 0u && ((inter_dim & 3u) == 0u)) {
        const uint pair_end = full_kb32 & ~1u;
        const uint kb_step = k_par << 1;
        if (cnt == 1u) {
          MTP_V4_DN_NOZP_LOOP(1);
        } else if (cnt == 2u) {
          MTP_V4_DN_NOZP_LOOP(2);
        } else if (cnt == 3u) {
          MTP_V4_DN_NOZP_LOOP(3);
        } else {
          MTP_V4_DN_NOZP_LOOP(4);
        }
        if (k_slice == 0u) {
          for (uint kb = pair_end; kb < active_kb; ++kb) {
            const float d_sc = u16_to_f32(dp2[kb * 8u + lane]);
            const uint4 dw = intel_sub_group_block_read4(dp1 + kb * 32u);
            mtp_v4_blk32_generic(mid_in, o0, o1, o2, o3, cnt, inter_dim, kb,
                                 dw.s0, dw.s1, dw.s2, dw.s3, d_sc, 0.0f, 0u,
                                 &a0, &a1, &a2, &a3);
          }
        }
      } else {
        MTP_V4_UNROLL_1
        for (uint kb = k_slice; kb < active_kb; kb += k_par) {
          const uint kg8 = (kb >> gs_shift) * 8u + lane;
          const ushort d_sw = dp2[kg8];
          const float d_sc = (has_zp == 2u) ? decode_w4_sw_scale(d_sw) : u16_to_f32(d_sw);
          const float d_zp = (has_zp == 2u) ? (d_sc * decode_w4_sw_zero(d_sw))
                                            : (has_zp ? u16_to_f32(dp3[kg8]) : 0.0f);
          const uint4 dw = intel_sub_group_block_read4(dp1 + kb * 32u);
          mtp_v4_blk32_generic(mid_in, o0, o1, o2, o3, cnt, inter_dim, kb,
                               dw.s0, dw.s1, dw.s2, dw.s3, d_sc, d_zp, has_zp,
                               &a0, &a1, &a2, &a3);
        }
      }
    }

    if (k_par == 1u) {
      if (nb < nb_cnt && n < hidden_size) {
        exp_out[(ulong)(p0 + j_base + 0u) * (ulong)hidden_size + (ulong)n] = a0;
        if (cnt > 1u) exp_out[(ulong)(p0 + j_base + 1u) * (ulong)hidden_size + (ulong)n] = a1;
        if (cnt > 2u) exp_out[(ulong)(p0 + j_base + 2u) * (ulong)hidden_size + (ulong)n] = a2;
        if (cnt > 3u) exp_out[(ulong)(p0 + j_base + 3u) * (ulong)hidden_size + (ulong)n] = a3;
      }
    } else {
      red[(slot_base + 0u) * 8u + lane] = a0;
      if (cnt > 1u) red[(slot_base + 1u) * 8u + lane] = a1;
      if (cnt > 2u) red[(slot_base + 2u) * 8u + lane] = a2;
      if (cnt > 3u) red[(slot_base + 3u) * 8u + lane] = a3;
      barrier(CLK_LOCAL_MEM_FENCE);

      if (nb < nb_cnt && k_slice == 0u && n < hidden_size) {
        const uint nb_base = local_nb * k_par * 4u;
        for (uint j = 0u; j < cnt; ++j) {
          float sum = red[(nb_base + j) * 8u + lane];
          for (uint k = 1u; k < k_par; ++k) {
            sum += red[(nb_base + k * 4u + j) * 8u + lane];
          }
          exp_out[(ulong)(p0 + j_base + j) * (ulong)hidden_size + (ulong)n] = sum;
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }
}


// Ticket 12 (v15): g128/g64 (gs_shift != 0) V4 expert-union variants (BM<=4). Only the
// shared-scale paired fast branch differs; the generic else branch is unchanged.
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_eu_gate_up_swiglu_w4_xe_v4_g128(
    __global const uchar* __restrict__ W_gate_exps,
    __global const uchar* __restrict__ W_up_exps,
    uint gs_shift,
    uint has_zp,
    ulong gate_stride,
    ulong up_stride,
    __global const uint* __restrict__ unique_expert_ids,
    __global const uint* __restrict__ unique_pair_offsets,
    __global const uint* __restrict__ unique_pair_counts,
    __global const uint* __restrict__ sorted_token_ids,
    __global const uint* __restrict__ num_unique_dev,
    __global const float* __restrict__ X,
    __global float* __restrict__ mid_out,
    uint inter_dim,
    uint hidden_size,
    uint k_par) {
  __local float red_g[32 * 8];    // 1.0 KiB
  __local float red_u[32 * 8];    // 1.0 KiB (Total SLM = 2.0 KiB <= 4 KiB!)

  const uint u_idx = get_group_id(1);
  if (u_idx >= OPT_LOAD_U32(num_unique_dev)) return;

  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint total_sgs = get_local_size(0) >> 3;
  const uint nb_per_wg = total_sgs / k_par;
  const uint local_nb = sg_id / k_par;
  const uint k_slice = sg_id - local_nb * k_par;
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;
  const uint nb_cnt = (inter_dim + 7u) >> 3;
  const uint n = nb * 8u + lane;

  const uint e = OPT_LOAD_U32(unique_expert_ids + u_idx);
  const uint p0 = OPT_LOAD_U32(unique_pair_offsets + u_idx);
  const uint total_cnt = OPT_LOAD_U32(unique_pair_counts + u_idx);
  __global const uchar* wg_ptr = W_gate_exps + (ulong)e * gate_stride;
  __global const uchar* wu_ptr = W_up_exps + (ulong)e * up_stride;

  const uint gs = 32u << gs_shift;
  const uint k_pad = (hidden_size + gs - 1u) & ~(gs - 1u);
  const uint kb32 = k_pad >> 5;
  const uint num_kg = kb32 >> gs_shift;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)num_kg * 16ul;
  const uint full_kb32 = hidden_size >> 5;
  const uint active_kb = (hidden_size + 31u) >> 5;
  const uint nb_safe = (nb < nb_cnt) ? nb : 0u;

  __global const uint* gp1 = (__global const uint*)wg_ptr + ((ulong)nb_safe * (ulong)kb32) * 32ul;
  __global const ushort* gp2 =
      (__global const ushort*)(wg_ptr + p1_bytes) + ((ulong)nb_safe * (ulong)num_kg) * 8ul;
  __global const ushort* gp3 = (__global const ushort*)(wg_ptr + p1_bytes + p2_bytes) +
                               ((ulong)nb_safe * (ulong)num_kg) * 8ul;

  __global const uint* up1 = (__global const uint*)wu_ptr + ((ulong)nb_safe * (ulong)kb32) * 32ul;
  __global const ushort* up2 =
      (__global const ushort*)(wu_ptr + p1_bytes) + ((ulong)nb_safe * (ulong)num_kg) * 8ul;
  __global const ushort* up3 = (__global const ushort*)(wu_ptr + p1_bytes + p2_bytes) +
                               ((ulong)nb_safe * (ulong)num_kg) * 8ul;

  const uint slot_base = sg_id * 4u;

  for (uint j_base = 0u; j_base < total_cnt; j_base += 4u) {
    const uint cnt = min(4u, total_cnt - j_base);
    const uint o0 = OPT_LOAD_U32(sorted_token_ids + p0 + j_base + 0u) * hidden_size;
    const uint o1 = (cnt > 1u) ? (OPT_LOAD_U32(sorted_token_ids + p0 + j_base + 1u) * hidden_size) : o0;
    const uint o2 = (cnt > 2u) ? (OPT_LOAD_U32(sorted_token_ids + p0 + j_base + 2u) * hidden_size) : o0;
    const uint o3 = (cnt > 3u) ? (OPT_LOAD_U32(sorted_token_ids + p0 + j_base + 3u) * hidden_size) : o0;

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

    if (nb < nb_cnt) {
      if (!has_zp && gs_shift != 0u && ((hidden_size & 3u) == 0u)) {
        const uint pair_end = full_kb32 & ~1u;
        const uint kb_step = k_par << 1;
        if (cnt == 1u) {
          MTP_V4_GU_NOZP_SHARED_LOOP(1);
        } else if (cnt == 2u) {
          MTP_V4_GU_NOZP_SHARED_LOOP(2);
        } else if (cnt == 3u) {
          MTP_V4_GU_NOZP_SHARED_LOOP(3);
        } else {
          MTP_V4_GU_NOZP_SHARED_LOOP(4);
        }
        if (k_slice == 0u) {
          for (uint kb = pair_end; kb < active_kb; ++kb) {
            const uint kg8 = (kb >> gs_shift) * 8u + lane;
            {
              const float g_sc = u16_to_f32(gp2[kg8]);
              const uint4 gw = intel_sub_group_block_read4(gp1 + kb * 32u);
              mtp_v4_blk32_generic(X, o0, o1, o2, o3, cnt, hidden_size, kb,
                                   gw.s0, gw.s1, gw.s2, gw.s3, g_sc, 0.0f, 0u,
                                   &g0, &g1, &g2, &g3);
            }
            {
              const float u_sc = u16_to_f32(up2[kg8]);
              const uint4 uw = intel_sub_group_block_read4(up1 + kb * 32u);
              mtp_v4_blk32_generic(X, o0, o1, o2, o3, cnt, hidden_size, kb,
                                   uw.s0, uw.s1, uw.s2, uw.s3, u_sc, 0.0f, 0u,
                                   &u0, &u1, &u2, &u3);
            }
          }
        }
      } else {
        MTP_V4_UNROLL_1
        for (uint kb = k_slice; kb < active_kb; kb += k_par) {
          const uint kg8 = (kb >> gs_shift) * 8u + lane;
          {
            const ushort g_sw = gp2[kg8];
            const float g_sc = (has_zp == 2u) ? decode_w4_sw_scale(g_sw) : u16_to_f32(g_sw);
            const float g_zp = (has_zp == 2u) ? (g_sc * decode_w4_sw_zero(g_sw))
                                              : (has_zp ? u16_to_f32(gp3[kg8]) : 0.0f);
            const uint4 gw = intel_sub_group_block_read4(gp1 + kb * 32u);
            mtp_v4_blk32_generic(X, o0, o1, o2, o3, cnt, hidden_size, kb,
                                 gw.s0, gw.s1, gw.s2, gw.s3, g_sc, g_zp, has_zp,
                                 &g0, &g1, &g2, &g3);
          }
          {
            const ushort u_sw = up2[kg8];
            const float u_sc = (has_zp == 2u) ? decode_w4_sw_scale(u_sw) : u16_to_f32(u_sw);
            const float u_zp = (has_zp == 2u) ? (u_sc * decode_w4_sw_zero(u_sw))
                                              : (has_zp ? u16_to_f32(up3[kg8]) : 0.0f);
            const uint4 uw = intel_sub_group_block_read4(up1 + kb * 32u);
            mtp_v4_blk32_generic(X, o0, o1, o2, o3, cnt, hidden_size, kb,
                                 uw.s0, uw.s1, uw.s2, uw.s3, u_sc, u_zp, has_zp,
                                 &u0, &u1, &u2, &u3);
          }
        }
      }
    }

    if (k_par == 1u) {
      if (nb < nb_cnt && n < inter_dim) {
        mid_out[(ulong)(p0 + j_base + 0u) * (ulong)inter_dim + (ulong)n] = mtp_silu(g0) * u0;
        if (cnt > 1u) mid_out[(ulong)(p0 + j_base + 1u) * (ulong)inter_dim + (ulong)n] = mtp_silu(g1) * u1;
        if (cnt > 2u) mid_out[(ulong)(p0 + j_base + 2u) * (ulong)inter_dim + (ulong)n] = mtp_silu(g2) * u2;
        if (cnt > 3u) mid_out[(ulong)(p0 + j_base + 3u) * (ulong)inter_dim + (ulong)n] = mtp_silu(g3) * u3;
      }
    } else {
      red_g[(slot_base + 0u) * 8u + lane] = g0;
      red_u[(slot_base + 0u) * 8u + lane] = u0;
      if (cnt > 1u) {
        red_g[(slot_base + 1u) * 8u + lane] = g1;
        red_u[(slot_base + 1u) * 8u + lane] = u1;
      }
      if (cnt > 2u) {
        red_g[(slot_base + 2u) * 8u + lane] = g2;
        red_u[(slot_base + 2u) * 8u + lane] = u2;
      }
      if (cnt > 3u) {
        red_g[(slot_base + 3u) * 8u + lane] = g3;
        red_u[(slot_base + 3u) * 8u + lane] = u3;
      }
      barrier(CLK_LOCAL_MEM_FENCE);

      if (nb < nb_cnt && k_slice == 0u && n < inter_dim) {
        const uint nb_base = local_nb * k_par * 4u;
        for (uint j = 0u; j < cnt; ++j) {
          float gv = red_g[(nb_base + j) * 8u + lane];
          float uv = red_u[(nb_base + j) * 8u + lane];
          for (uint k = 1u; k < k_par; ++k) {
            gv += red_g[(nb_base + k * 4u + j) * 8u + lane];
            uv += red_u[(nb_base + k * 4u + j) * 8u + lane];
          }
          mid_out[(ulong)(p0 + j_base + j) * (ulong)inter_dim + (ulong)n] = mtp_silu(gv) * uv;
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_eu_down_w4_xe_v4_g128(
    __global const uchar* __restrict__ W_down_exps,
    uint gs_shift,
    uint has_zp,
    ulong down_stride,
    __global const uint* __restrict__ unique_expert_ids,
    __global const uint* __restrict__ unique_pair_offsets,
    __global const uint* __restrict__ unique_pair_counts,
    __global const uint* __restrict__ num_unique_dev,
    __global const float* __restrict__ mid_in,
    __global float* __restrict__ exp_out,
    uint hidden_size,
    uint inter_dim,
    uint k_par) {
  __local float red[32 * 8];      // 1.0 KiB (Total SLM = 1.0 KiB <= 4 KiB!)

  const uint u_idx = get_group_id(1);
  if (u_idx >= OPT_LOAD_U32(num_unique_dev)) return;

  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint total_sgs = get_local_size(0) >> 3;
  const uint nb_per_wg = total_sgs / k_par;
  const uint local_nb = sg_id / k_par;
  const uint k_slice = sg_id - local_nb * k_par;
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;
  const uint nb_cnt = (hidden_size + 7u) >> 3;
  const uint n = nb * 8u + lane;

  const uint e = OPT_LOAD_U32(unique_expert_ids + u_idx);
  const uint p0 = OPT_LOAD_U32(unique_pair_offsets + u_idx);
  const uint total_cnt = OPT_LOAD_U32(unique_pair_counts + u_idx);
  __global const uchar* wd_ptr = W_down_exps + (ulong)e * down_stride;

  const uint gs = 32u << gs_shift;
  const uint k_pad = (inter_dim + gs - 1u) & ~(gs - 1u);
  const uint kb32 = k_pad >> 5;
  const uint num_kg = kb32 >> gs_shift;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)num_kg * 16ul;
  const uint full_kb32 = inter_dim >> 5;
  const uint active_kb = (inter_dim + 31u) >> 5;
  const uint nb_safe = (nb < nb_cnt) ? nb : 0u;

  __global const uint* dp1 = (__global const uint*)wd_ptr + ((ulong)nb_safe * (ulong)kb32) * 32ul;
  __global const ushort* dp2 =
      (__global const ushort*)(wd_ptr + p1_bytes) + ((ulong)nb_safe * (ulong)num_kg) * 8ul;
  __global const ushort* dp3 = (__global const ushort*)(wd_ptr + p1_bytes + p2_bytes) +
                               ((ulong)nb_safe * (ulong)num_kg) * 8ul;

  const uint slot_base = sg_id * 4u;

  for (uint j_base = 0u; j_base < total_cnt; j_base += 4u) {
    const uint cnt = min(4u, total_cnt - j_base);
    const uint o0 = (p0 + j_base + 0u) * inter_dim;
    const uint o1 = (cnt > 1u) ? ((p0 + j_base + 1u) * inter_dim) : o0;
    const uint o2 = (cnt > 2u) ? ((p0 + j_base + 2u) * inter_dim) : o0;
    const uint o3 = (cnt > 3u) ? ((p0 + j_base + 3u) * inter_dim) : o0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    if (nb < nb_cnt) {
      if (!has_zp && gs_shift != 0u && ((inter_dim & 3u) == 0u)) {
        const uint pair_end = full_kb32 & ~1u;
        const uint kb_step = k_par << 1;
        if (cnt == 1u) {
          MTP_V4_DN_NOZP_SHARED_LOOP(1);
        } else if (cnt == 2u) {
          MTP_V4_DN_NOZP_SHARED_LOOP(2);
        } else if (cnt == 3u) {
          MTP_V4_DN_NOZP_SHARED_LOOP(3);
        } else {
          MTP_V4_DN_NOZP_SHARED_LOOP(4);
        }
        if (k_slice == 0u) {
          for (uint kb = pair_end; kb < active_kb; ++kb) {
            const uint kg8 = (kb >> gs_shift) * 8u + lane;
            const float d_sc = u16_to_f32(dp2[kg8]);
            const uint4 dw = intel_sub_group_block_read4(dp1 + kb * 32u);
            mtp_v4_blk32_generic(mid_in, o0, o1, o2, o3, cnt, inter_dim, kb,
                                 dw.s0, dw.s1, dw.s2, dw.s3, d_sc, 0.0f, 0u,
                                 &a0, &a1, &a2, &a3);
          }
        }
      } else {
        MTP_V4_UNROLL_1
        for (uint kb = k_slice; kb < active_kb; kb += k_par) {
          const uint kg8 = (kb >> gs_shift) * 8u + lane;
          const ushort d_sw = dp2[kg8];
          const float d_sc = (has_zp == 2u) ? decode_w4_sw_scale(d_sw) : u16_to_f32(d_sw);
          const float d_zp = (has_zp == 2u) ? (d_sc * decode_w4_sw_zero(d_sw))
                                            : (has_zp ? u16_to_f32(dp3[kg8]) : 0.0f);
          const uint4 dw = intel_sub_group_block_read4(dp1 + kb * 32u);
          mtp_v4_blk32_generic(mid_in, o0, o1, o2, o3, cnt, inter_dim, kb,
                               dw.s0, dw.s1, dw.s2, dw.s3, d_sc, d_zp, has_zp,
                               &a0, &a1, &a2, &a3);
        }
      }
    }

    if (k_par == 1u) {
      if (nb < nb_cnt && n < hidden_size) {
        exp_out[(ulong)(p0 + j_base + 0u) * (ulong)hidden_size + (ulong)n] = a0;
        if (cnt > 1u) exp_out[(ulong)(p0 + j_base + 1u) * (ulong)hidden_size + (ulong)n] = a1;
        if (cnt > 2u) exp_out[(ulong)(p0 + j_base + 2u) * (ulong)hidden_size + (ulong)n] = a2;
        if (cnt > 3u) exp_out[(ulong)(p0 + j_base + 3u) * (ulong)hidden_size + (ulong)n] = a3;
      }
    } else {
      red[(slot_base + 0u) * 8u + lane] = a0;
      if (cnt > 1u) red[(slot_base + 1u) * 8u + lane] = a1;
      if (cnt > 2u) red[(slot_base + 2u) * 8u + lane] = a2;
      if (cnt > 3u) red[(slot_base + 3u) * 8u + lane] = a3;
      barrier(CLK_LOCAL_MEM_FENCE);

      if (nb < nb_cnt && k_slice == 0u && n < hidden_size) {
        const uint nb_base = local_nb * k_par * 4u;
        for (uint j = 0u; j < cnt; ++j) {
          float sum = red[(nb_base + j) * 8u + lane];
          for (uint k = 1u; k < k_par; ++k) {
            sum += red[(nb_base + k * 4u + j) * 8u + lane];
          }
          exp_out[(ulong)(p0 + j_base + j) * (ulong)hidden_size + (ulong)n] = sum;
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }
}
// END_T48_MTP_EU_V4

// ============================================================================
// Ticket 48: Opt-In MoE-Spec / AcceptMoE Commitment-Weighted Expert-Union Builder
//   - max_unique_experts == 0: disabled / 100% exact default.
//   - max_unique_experts > 0: pins 100% of root row 0's experts (exact 0.0 error),
//     ranks remaining speculative-only experts by sum_t w_t * g_{t,e}, masks out
//     dropped tail pairs (inv_pair_pos[p] = 0xFFFFFFFFu, w_out[p] = 0.0f), and
//     re-normalizes surviving speculative row weights to their original row sum.
// ============================================================================
__kernel void mtp_expert_union_build_budgeted_kernel(
    __global const uint* __restrict__ expert_ids,
    __global const float* __restrict__ expert_weights_in,
    __global const float* __restrict__ row_weights,
    uint M,
    uint top_k,
    uint num_experts,
    uint max_unique_experts,
    __global uint* __restrict__ unique_expert_ids,
    __global uint* __restrict__ unique_pair_offsets,
    __global uint* __restrict__ unique_pair_counts,
    __global uint* __restrict__ sorted_token_ids,
    __global uint* __restrict__ inv_pair_pos,
    __global float* __restrict__ expert_weights_out,
    __global uint* __restrict__ num_unique_out) {
  const uint lid = get_local_id(0);
  const uint total_pairs = M * top_k;

  __local uint counts[512];
  __local uint pair_off[1024];
  __local uint uniq_idx[1024];
  __local uint cursors[512];
  __local uint chunk_e[256];
  __local uint root_pin[512];
  __local uint keep_mask[512];
  __local float exp_mass[512];
  __local uint meta[2];  // meta[0] = total_unique, meta[1] = root_unique

  for (uint e = lid; e < 512u; e += 256u) {
    counts[e] = 0u;
    root_pin[e] = 0u;
    keep_mask[e] = 0u;
    exp_mass[e] = 0.0f;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  for (uint p = lid; p < total_pairs; p += 256u) {
    const uint e = OPT_LOAD_U32(expert_ids + p);
    if (e < num_experts) {
      atomic_inc(&counts[e]);
      if (p < top_k) {
        atomic_xchg(&root_pin[e], 1u);
      }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Compute deterministic commitment-weighted mass per active expert (0 float atomics).
  for (uint e = lid; e < num_experts; e += 256u) {
    if (counts[e] > 0u) {
      float m = 0.0f;
      for (uint p = 0u; p < total_pairs; ++p) {
        if (OPT_LOAD_U32(expert_ids + p) == e) {
          const uint t = p / top_k;
          const float rw = (row_weights != 0) ? OPT_LOAD_F32(row_weights + t) : 1.0f;
          const float ew = OPT_LOAD_F32(expert_weights_in + p);
          if (isfinite(rw) && isfinite(ew)) {
            m = fma(rw, ew, m);
          }
        }
      }
      exp_mass[e] = isfinite(m) ? m : -INFINITY;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  if (lid == 0u) {
    uint tu = 0u;
    uint ru = 0u;
    for (uint e = 0u; e < num_experts; ++e) {
      if (counts[e] > 0u) ++tu;
      if (root_pin[e] != 0u) ++ru;
    }
    meta[0] = tu;
    meta[1] = ru;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  const uint total_unique = meta[0];
  const uint root_unique = meta[1];
  const uint do_prune = (max_unique_experts > 0u && total_unique > max_unique_experts) ? 1u : 0u;
  const uint rem_budget =
      (max_unique_experts > root_unique) ? (max_unique_experts - root_unique) : 0u;

  for (uint e = lid; e < num_experts; e += 256u) {
    if (counts[e] == 0u) {
      keep_mask[e] = 0u;
    } else if (do_prune == 0u || root_pin[e] != 0u) {
      keep_mask[e] = 1u;
    } else {
      const float my_m = exp_mass[e];
      uint better = 0u;
      for (uint o = 0u; o < num_experts; ++o) {
        if (counts[o] > 0u && root_pin[o] == 0u) {
          const float om = exp_mass[o];
          if (om > my_m || (om == my_m && o < e)) {
            ++better;
          }
        }
      }
      keep_mask[e] = (better < rem_budget) ? 1u : 0u;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  for (uint e = lid; e < 512u; e += 256u) {
    const uint c = (e < num_experts && keep_mask[e] != 0u) ? counts[e] : 0u;
    counts[e] = c;
    pair_off[e] = c;
    uniq_idx[e] = (c > 0u) ? 1u : 0u;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  uint cur = 0u;
  for (uint stride = 1u; stride < 512u; stride <<= 1) {
    const uint nxt = cur ^ 1u;
    const uint src_base = cur * 512u;
    const uint dst_base = nxt * 512u;
    for (uint e = lid; e < 512u; e += 256u) {
      uint po = pair_off[src_base + e];
      uint ui = uniq_idx[src_base + e];
      if (e >= stride) {
        po += pair_off[src_base + e - stride];
        ui += uniq_idx[src_base + e - stride];
      }
      pair_off[dst_base + e] = po;
      uniq_idx[dst_base + e] = ui;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    cur = nxt;
  }

  const uint scan_base = cur * 512u;
  for (uint e = lid; e < num_experts; e += 256u) {
    const uint c = counts[e];
    const uint off = pair_off[scan_base + e] - c;
    cursors[e] = off;
    if (c > 0u) {
      const uint u = uniq_idx[scan_base + e] - 1u;
      unique_expert_ids[u] = e;
      unique_pair_offsets[u] = off;
      unique_pair_counts[u] = c;
    }
  }
  if (lid == 0u) {
    num_unique_out[0] = (num_experts > 0u) ? uniq_idx[scan_base + num_experts - 1u] : 0u;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  for (uint p_base = 0u; p_base < total_pairs; p_base += 256u) {
    const uint p = p_base + lid;
    uint e = 0xFFFFFFFFu;
    if (p < total_pairs) {
      const uint raw_e = OPT_LOAD_U32(expert_ids + p);
      if (raw_e < num_experts && keep_mask[raw_e] != 0u) {
        e = raw_e;
      }
    }
    chunk_e[lid] = e;
    barrier(CLK_LOCAL_MEM_FENCE);

    uint rank = 0u;
    if (p < total_pairs) {
      if (e != 0xFFFFFFFFu) {
        for (uint k = 0u; k < lid; ++k) {
          rank += (chunk_e[k] == e) ? 1u : 0u;
        }
        const uint pos = cursors[e] + rank;
        sorted_token_ids[pos] = p / top_k;
        inv_pair_pos[p] = pos;
      } else {
        inv_pair_pos[p] = 0xFFFFFFFFu;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (p_base + 256u < total_pairs) {
      if (e != 0xFFFFFFFFu && rank == 0u) {
        const uint k_lim = min(256u, total_pairs - p_base);
        uint chunk_cnt = 1u;
        for (uint k = lid + 1u; k < k_lim; ++k) {
          chunk_cnt += (chunk_e[k] == e) ? 1u : 0u;
        }
        cursors[e] += chunk_cnt;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }

  // Re-normalize surviving speculative row weights (row 0 stays bit-identical!).
  for (uint t = lid; t < M; t += 256u) {
    const uint base = t * top_k;
    if (t == 0u || do_prune == 0u) {
      for (uint k = 0u; k < top_k; ++k) {
        expert_weights_out[base + k] = OPT_LOAD_F32(expert_weights_in + base + k);
      }
    } else {
      float orig_sum = 0.0f;
      float kept_sum = 0.0f;
      for (uint k = 0u; k < top_k; ++k) {
        const uint raw_e = OPT_LOAD_U32(expert_ids + base + k);
        const float w = OPT_LOAD_F32(expert_weights_in + base + k);
        orig_sum += w;
        if (raw_e < num_experts && keep_mask[raw_e] != 0u) {
          kept_sum += w;
        }
      }
      const float scale = (kept_sum > 0.0f) ? (orig_sum / kept_sum) : 0.0f;
      for (uint k = 0u; k < top_k; ++k) {
        const uint raw_e = OPT_LOAD_U32(expert_ids + base + k);
        const float w = OPT_LOAD_F32(expert_weights_in + base + k);
        expert_weights_out[base + k] =
            (raw_e < num_experts && keep_mask[raw_e] != 0u) ? (w * scale) : 0.0f;
      }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}


// ============================================================================
// v15 Ticket 02: Draft-only tall W4_XE GEMV + fused multi-matrix W4_XE projections
//
// Bit-identical to the default decode GEMV arithmetic (gemv_sg8_w4_xe_v2,
// gemv_sg8_kpar_w4_xe_v2, gemv_sg8_w4_xe_rb4_v2): same W4_XE g32 no-zp layout, same
// per-32-element group `fma(scale, fma(-8, x_sum, q_dot), acc)` formula, same
// `dot(q_even, x_even) + dot(q_odd, x_odd)` float4 expression, and the same sequential
// kb-pair accumulation order per row (kept exactly, no cross-row/split re-association).
// The changes are load-only:
//   - activation `x` loads are plain `vload4` (not the LSC builtin helper that Ticket 01
//     showed is 1.67x slower inside xe_mtp);
//   - nibbles unpack directly to float4 (0..15 are exact in FP16, so the former
//     convert_half4 -> convert_float4 round trip was an identity);
//   - the draft head processes 4 row-blocks per SG and computes x_even/x_odd once per 8-float
//     slice, reusing them across all 4 row-blocks.
//
// Preconditions (checked by the host dispatch): W4_XE, group_size == 32 (gs_shift == 0),
// has_zero_point == false, cols % 64 == 0, expert_stride_bytes == 0. Host dispatch also
// requires the default ARCJET_W4_OPT_V2 / ARCJET_W4_DP4A environment so the arithmetic matches.
// ============================================================================
// BEGIN_T02_DRAFT_W4_KERNELS

inline float mtp_t02_dot_nib8(uint wu, float4 xe, float4 xo) {
  float4 qe, qo;
  unpack_nib8_u4(wu, &qe, &qo);
  return dot(qe, xe) + dot(qo, xo);
}

// One W4_XE g32 kb-pair (kb even, kb+1) into *acc; exact copy of gemv_sg8_w4_xe_v2's
// !has_zp && gs_shift == 0 paired loop body (K % 64 == 0 -> full_kb32 even, no tail).
inline void mtp_t02_w4_pair(__global const uint* __restrict__ p1_nb,
                            __global const ushort* __restrict__ p2_nb,
                            __global const float* __restrict__ x,
                            uint kb,
                            float* acc) {
  const ushort2 sc2 = intel_sub_group_block_read_us2(p2_nb + kb * 8u);
  const uint8 w = intel_sub_group_block_read8(p1_nb + kb * 32u);
  {
    const uint k4 = kb << 3;
    float4 xs = (float4)(0.0f);
    float qx = 0.0f;
    {
      const float4 xa = vload4(k4, x), xb = vload4(k4 + 1u, x);
      xs = xs + xa + xb;
      const float4 xe = (float4)(xa.x, xa.z, xb.x, xb.z);
      const float4 xo = (float4)(xa.y, xa.w, xb.y, xb.w);
      qx += mtp_t02_dot_nib8(w.s0, xe, xo);
    }
    {
      const float4 xa = vload4(k4 + 2u, x), xb = vload4(k4 + 3u, x);
      xs = xs + xa + xb;
      const float4 xe = (float4)(xa.x, xa.z, xb.x, xb.z);
      const float4 xo = (float4)(xa.y, xa.w, xb.y, xb.w);
      qx += mtp_t02_dot_nib8(w.s1, xe, xo);
    }
    {
      const float4 xa = vload4(k4 + 4u, x), xb = vload4(k4 + 5u, x);
      xs = xs + xa + xb;
      const float4 xe = (float4)(xa.x, xa.z, xb.x, xb.z);
      const float4 xo = (float4)(xa.y, xa.w, xb.y, xb.w);
      qx += mtp_t02_dot_nib8(w.s2, xe, xo);
    }
    {
      const float4 xa = vload4(k4 + 6u, x), xb = vload4(k4 + 7u, x);
      xs = xs + xa + xb;
      const float4 xe = (float4)(xa.x, xa.z, xb.x, xb.z);
      const float4 xo = (float4)(xa.y, xa.w, xb.y, xb.w);
      qx += mtp_t02_dot_nib8(w.s3, xe, xo);
    }
    *acc = fma(u16_to_f32(sc2.s0), fma(-8.0f, mtp_sum_f4(xs), qx), *acc);
  }
  {
    const uint k4 = (kb + 1u) << 3;
    float4 xs = (float4)(0.0f);
    float qx = 0.0f;
    {
      const float4 xa = vload4(k4, x), xb = vload4(k4 + 1u, x);
      xs = xs + xa + xb;
      const float4 xe = (float4)(xa.x, xa.z, xb.x, xb.z);
      const float4 xo = (float4)(xa.y, xa.w, xb.y, xb.w);
      qx += mtp_t02_dot_nib8(w.s4, xe, xo);
    }
    {
      const float4 xa = vload4(k4 + 2u, x), xb = vload4(k4 + 3u, x);
      xs = xs + xa + xb;
      const float4 xe = (float4)(xa.x, xa.z, xb.x, xb.z);
      const float4 xo = (float4)(xa.y, xa.w, xb.y, xb.w);
      qx += mtp_t02_dot_nib8(w.s5, xe, xo);
    }
    {
      const float4 xa = vload4(k4 + 4u, x), xb = vload4(k4 + 5u, x);
      xs = xs + xa + xb;
      const float4 xe = (float4)(xa.x, xa.z, xb.x, xb.z);
      const float4 xo = (float4)(xa.y, xa.w, xb.y, xb.w);
      qx += mtp_t02_dot_nib8(w.s6, xe, xo);
    }
    {
      const float4 xa = vload4(k4 + 6u, x), xb = vload4(k4 + 7u, x);
      xs = xs + xa + xb;
      const float4 xe = (float4)(xa.x, xa.z, xb.x, xb.z);
      const float4 xo = (float4)(xa.y, xa.w, xb.y, xb.w);
      qx += mtp_t02_dot_nib8(w.s7, xe, xo);
    }
    *acc = fma(u16_to_f32(sc2.s1), fma(-8.0f, mtp_sum_f4(xs), qx), *acc);
  }
}

#define MTP_T02_RB4_XSLICE(OFF, WM)                                                       \
  {                                                                                       \
    const float4 xa = vload4(k4 + (OFF), x), xb = vload4(k4 + (OFF) + 1u, x);             \
    xs = xs + xa + xb;                                                                    \
    const float4 xe = (float4)(xa.x, xa.z, xb.x, xb.z);                                  \
    const float4 xo = (float4)(xa.y, xa.w, xb.y, xb.w);                                  \
    q0 += mtp_t02_dot_nib8(w0.WM, xe, xo);                                                \
    q1 += mtp_t02_dot_nib8(w1.WM, xe, xo);                                                \
    q2 += mtp_t02_dot_nib8(w2.WM, xe, xo);                                                \
    q3 += mtp_t02_dot_nib8(w3.WM, xe, xo);                                                \
  }

// Tall draft-head GEMV: one SG=8 handles 4 row-blocks (identical geometry to
// gemv_sg8_w4_xe_rb4_v2: 8 SGs per WG, grid = ceil(ceil(nb_cnt / 4) / 8)).
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_draft_head_w4_gemv_kernel(__global const uchar* __restrict__ W,
                                            __global const float* __restrict__ x,
                                            __global float* __restrict__ y,
                                            uint N,
                                            uint K) {
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb0 = (get_global_id(0) >> 3) * 4u;
  const uint lane = get_sub_group_local_id();
  if (nb0 >= nb_cnt) return;

  const uint kb32 = K >> 5;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;
  const uint nb1 = (nb0 + 1u < nb_cnt) ? (nb0 + 1u) : nb0;
  const uint nb2 = (nb0 + 2u < nb_cnt) ? (nb0 + 2u) : nb0;
  const uint nb3 = (nb0 + 3u < nb_cnt) ? (nb0 + 3u) : nb0;
  __global const uint* p1_0 = (__global const uint*)W + ((ulong)nb0 * (ulong)kb32) * 32ul;
  __global const uint* p1_1 = (__global const uint*)W + ((ulong)nb1 * (ulong)kb32) * 32ul;
  __global const uint* p1_2 = (__global const uint*)W + ((ulong)nb2 * (ulong)kb32) * 32ul;
  __global const uint* p1_3 = (__global const uint*)W + ((ulong)nb3 * (ulong)kb32) * 32ul;
  __global const ushort* p2_0 =
      (__global const ushort*)(W + p1_bytes) + ((ulong)nb0 * (ulong)kb32) * 8ul;
  __global const ushort* p2_1 =
      (__global const ushort*)(W + p1_bytes) + ((ulong)nb1 * (ulong)kb32) * 8ul;
  __global const ushort* p2_2 =
      (__global const ushort*)(W + p1_bytes) + ((ulong)nb2 * (ulong)kb32) * 8ul;
  __global const ushort* p2_3 =
      (__global const ushort*)(W + p1_bytes) + ((ulong)nb3 * (ulong)kb32) * 8ul;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (uint kb = 0u; kb < kb32; kb += 2u) {
    const ushort2 sc0 = intel_sub_group_block_read_us2(p2_0 + kb * 8u);
    const ushort2 sc1 = intel_sub_group_block_read_us2(p2_1 + kb * 8u);
    const ushort2 sc2 = intel_sub_group_block_read_us2(p2_2 + kb * 8u);
    const ushort2 sc3 = intel_sub_group_block_read_us2(p2_3 + kb * 8u);
    const uint8 w0 = intel_sub_group_block_read8(p1_0 + kb * 32u);
    const uint8 w1 = intel_sub_group_block_read8(p1_1 + kb * 32u);
    const uint8 w2 = intel_sub_group_block_read8(p1_2 + kb * 32u);
    const uint8 w3 = intel_sub_group_block_read8(p1_3 + kb * 32u);
    {
      const uint k4 = kb << 3;
      float4 xs = (float4)(0.0f);
      float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
      MTP_T02_RB4_XSLICE(0u, s0)
      MTP_T02_RB4_XSLICE(2u, s1)
      MTP_T02_RB4_XSLICE(4u, s2)
      MTP_T02_RB4_XSLICE(6u, s3)
      const float xsum = mtp_sum_f4(xs);
      a0 = fma(u16_to_f32(sc0.s0), fma(-8.0f, xsum, q0), a0);
      a1 = fma(u16_to_f32(sc1.s0), fma(-8.0f, xsum, q1), a1);
      a2 = fma(u16_to_f32(sc2.s0), fma(-8.0f, xsum, q2), a2);
      a3 = fma(u16_to_f32(sc3.s0), fma(-8.0f, xsum, q3), a3);
    }
    {
      const uint k4 = (kb + 1u) << 3;
      float4 xs = (float4)(0.0f);
      float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
      MTP_T02_RB4_XSLICE(0u, s4)
      MTP_T02_RB4_XSLICE(2u, s5)
      MTP_T02_RB4_XSLICE(4u, s6)
      MTP_T02_RB4_XSLICE(6u, s7)
      const float xsum = mtp_sum_f4(xs);
      a0 = fma(u16_to_f32(sc0.s1), fma(-8.0f, xsum, q0), a0);
      a1 = fma(u16_to_f32(sc1.s1), fma(-8.0f, xsum, q1), a1);
      a2 = fma(u16_to_f32(sc2.s1), fma(-8.0f, xsum, q2), a2);
      a3 = fma(u16_to_f32(sc3.s1), fma(-8.0f, xsum, q3), a3);
    }
  }
  if (nb0 * 8u + lane < N) y[nb0 * 8u + lane] = a0;
  if (nb0 + 1u < nb_cnt && (nb0 + 1u) * 8u + lane < N) y[(nb0 + 1u) * 8u + lane] = a1;
  if (nb0 + 2u < nb_cnt && (nb0 + 2u) * 8u + lane < N) y[(nb0 + 2u) * 8u + lane] = a2;
  if (nb0 + 3u < nb_cnt && (nb0 + 3u) * 8u + lane < N) y[(nb0 + 3u) * 8u + lane] = a3;
}
#undef MTP_T02_RB4_XSLICE

// v15 T16: draft-head occupancy variants. Per-row arithmetic is identical to the rb4 kernel
// above (and gemv_sg8_w4_xe_rb4_v2): same kb-pair order, same 4-slice dot order, same fma.
//   rb2: 2 row-blocks per SG  -> 2x SGs / WGs (315 WGs for the 40282-row draft head)
//   rb1: 1 row-block  per SG  -> 4x SGs / WGs (630 WGs for the 40282-row draft head)
#define MTP_T02_RB2_XSLICE(OFF, WM)                                                       \
  {                                                                                       \
    const float4 xa = vload4(k4 + (OFF), x), xb = vload4(k4 + (OFF) + 1u, x);             \
    xs = xs + xa + xb;                                                                    \
    const float4 xe = (float4)(xa.x, xa.z, xb.x, xb.z);                                  \
    const float4 xo = (float4)(xa.y, xa.w, xb.y, xb.w);                                  \
    q0 += mtp_t02_dot_nib8(w0.WM, xe, xo);                                                \
    q1 += mtp_t02_dot_nib8(w1.WM, xe, xo);                                                \
  }

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_draft_head_w4_gemv_rb2_kernel(__global const uchar* __restrict__ W,
                                                __global const float* __restrict__ x,
                                                __global float* __restrict__ y,
                                                uint N,
                                                uint K) {
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb0 = (get_global_id(0) >> 3) * 2u;
  const uint lane = get_sub_group_local_id();
  if (nb0 >= nb_cnt) return;

  const uint kb32 = K >> 5;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;
  const uint nb1 = (nb0 + 1u < nb_cnt) ? (nb0 + 1u) : nb0;
  __global const uint* p1_0 = (__global const uint*)W + ((ulong)nb0 * (ulong)kb32) * 32ul;
  __global const uint* p1_1 = (__global const uint*)W + ((ulong)nb1 * (ulong)kb32) * 32ul;
  __global const ushort* p2_0 =
      (__global const ushort*)(W + p1_bytes) + ((ulong)nb0 * (ulong)kb32) * 8ul;
  __global const ushort* p2_1 =
      (__global const ushort*)(W + p1_bytes) + ((ulong)nb1 * (ulong)kb32) * 8ul;

  float a0 = 0.0f, a1 = 0.0f;
  for (uint kb = 0u; kb < kb32; kb += 2u) {
    const ushort2 sc0 = intel_sub_group_block_read_us2(p2_0 + kb * 8u);
    const ushort2 sc1 = intel_sub_group_block_read_us2(p2_1 + kb * 8u);
    const uint8 w0 = intel_sub_group_block_read8(p1_0 + kb * 32u);
    const uint8 w1 = intel_sub_group_block_read8(p1_1 + kb * 32u);
    {
      const uint k4 = kb << 3;
      float4 xs = (float4)(0.0f);
      float q0 = 0.0f, q1 = 0.0f;
      MTP_T02_RB2_XSLICE(0u, s0)
      MTP_T02_RB2_XSLICE(2u, s1)
      MTP_T02_RB2_XSLICE(4u, s2)
      MTP_T02_RB2_XSLICE(6u, s3)
      const float xsum = mtp_sum_f4(xs);
      a0 = fma(u16_to_f32(sc0.s0), fma(-8.0f, xsum, q0), a0);
      a1 = fma(u16_to_f32(sc1.s0), fma(-8.0f, xsum, q1), a1);
    }
    {
      const uint k4 = (kb + 1u) << 3;
      float4 xs = (float4)(0.0f);
      float q0 = 0.0f, q1 = 0.0f;
      MTP_T02_RB2_XSLICE(0u, s4)
      MTP_T02_RB2_XSLICE(2u, s5)
      MTP_T02_RB2_XSLICE(4u, s6)
      MTP_T02_RB2_XSLICE(6u, s7)
      const float xsum = mtp_sum_f4(xs);
      a0 = fma(u16_to_f32(sc0.s1), fma(-8.0f, xsum, q0), a0);
      a1 = fma(u16_to_f32(sc1.s1), fma(-8.0f, xsum, q1), a1);
    }
  }
  if (nb0 * 8u + lane < N) y[nb0 * 8u + lane] = a0;
  if (nb0 + 1u < nb_cnt && (nb0 + 1u) * 8u + lane < N) y[(nb0 + 1u) * 8u + lane] = a1;
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_draft_head_w4_gemv_rb1_kernel(__global const uchar* __restrict__ W,
                                                __global const float* __restrict__ x,
                                                __global float* __restrict__ y,
                                                uint N,
                                                uint K) {
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb = get_global_id(0) >> 3;
  const uint lane = get_sub_group_local_id();
  if (nb >= nb_cnt) return;

  const uint kb32 = K >> 5;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;
  __global const uint* p1_nb = (__global const uint*)W + ((ulong)nb * (ulong)kb32) * 32ul;
  __global const ushort* p2_nb =
      (__global const ushort*)(W + p1_bytes) + ((ulong)nb * (ulong)kb32) * 8ul;

  float acc = 0.0f;
  for (uint kb = 0u; kb < kb32; kb += 2u) {
    mtp_t02_w4_pair(p1_nb, p2_nb, x, kb, &acc);
  }
  const uint n = nb * 8u + lane;
  if (n < N) y[n] = acc;
}

// v15 T16: dedicated W4_XE g64/g128 draft-head variants (gs_shift != 0). Same per-row
// accumulation order as gemv_sg8_w4_xe_rb4_v2's gs_shift != 0 branch: paired kb loop with one
// shared scale per scale-group (applied to both kb halves with the same fma order).
inline void mtp_t02_w4_pair_g128(__global const uint* __restrict__ p1_nb,
                                 __global const ushort* __restrict__ p2_nb,
                                 __global const float* __restrict__ x,
                                 uint kb,
                                 uint gs_shift,
                                 uint lane,
                                 float* acc) {
  const float sc = u16_to_f32(p2_nb[(kb >> gs_shift) * 8u + lane]);
  const uint8 w = intel_sub_group_block_read8(p1_nb + kb * 32u);
  {
    const uint k4 = kb << 3;
    float4 xs = (float4)(0.0f);
    float qx = 0.0f;
    {
      const float4 xa = vload4(k4, x), xb = vload4(k4 + 1u, x);
      xs = xs + xa + xb;
      const float4 xe = (float4)(xa.x, xa.z, xb.x, xb.z);
      const float4 xo = (float4)(xa.y, xa.w, xb.y, xb.w);
      qx += mtp_t02_dot_nib8(w.s0, xe, xo);
    }
    {
      const float4 xa = vload4(k4 + 2u, x), xb = vload4(k4 + 3u, x);
      xs = xs + xa + xb;
      const float4 xe = (float4)(xa.x, xa.z, xb.x, xb.z);
      const float4 xo = (float4)(xa.y, xa.w, xb.y, xb.w);
      qx += mtp_t02_dot_nib8(w.s1, xe, xo);
    }
    {
      const float4 xa = vload4(k4 + 4u, x), xb = vload4(k4 + 5u, x);
      xs = xs + xa + xb;
      const float4 xe = (float4)(xa.x, xa.z, xb.x, xb.z);
      const float4 xo = (float4)(xa.y, xa.w, xb.y, xb.w);
      qx += mtp_t02_dot_nib8(w.s2, xe, xo);
    }
    {
      const float4 xa = vload4(k4 + 6u, x), xb = vload4(k4 + 7u, x);
      xs = xs + xa + xb;
      const float4 xe = (float4)(xa.x, xa.z, xb.x, xb.z);
      const float4 xo = (float4)(xa.y, xa.w, xb.y, xb.w);
      qx += mtp_t02_dot_nib8(w.s3, xe, xo);
    }
    *acc = fma(sc, fma(-8.0f, mtp_sum_f4(xs), qx), *acc);
  }
  {
    const uint k4 = (kb + 1u) << 3;
    float4 xs = (float4)(0.0f);
    float qx = 0.0f;
    {
      const float4 xa = vload4(k4, x), xb = vload4(k4 + 1u, x);
      xs = xs + xa + xb;
      const float4 xe = (float4)(xa.x, xa.z, xb.x, xb.z);
      const float4 xo = (float4)(xa.y, xa.w, xb.y, xb.w);
      qx += mtp_t02_dot_nib8(w.s4, xe, xo);
    }
    {
      const float4 xa = vload4(k4 + 2u, x), xb = vload4(k4 + 3u, x);
      xs = xs + xa + xb;
      const float4 xe = (float4)(xa.x, xa.z, xb.x, xb.z);
      const float4 xo = (float4)(xa.y, xa.w, xb.y, xb.w);
      qx += mtp_t02_dot_nib8(w.s5, xe, xo);
    }
    {
      const float4 xa = vload4(k4 + 4u, x), xb = vload4(k4 + 5u, x);
      xs = xs + xa + xb;
      const float4 xe = (float4)(xa.x, xa.z, xb.x, xb.z);
      const float4 xo = (float4)(xa.y, xa.w, xb.y, xb.w);
      qx += mtp_t02_dot_nib8(w.s6, xe, xo);
    }
    {
      const float4 xa = vload4(k4 + 6u, x), xb = vload4(k4 + 7u, x);
      xs = xs + xa + xb;
      const float4 xe = (float4)(xa.x, xa.z, xb.x, xb.z);
      const float4 xo = (float4)(xa.y, xa.w, xb.y, xb.w);
      qx += mtp_t02_dot_nib8(w.s7, xe, xo);
    }
    *acc = fma(sc, fma(-8.0f, mtp_sum_f4(xs), qx), *acc);
  }
}

#define MTP_T02_RB4_G128_XSLICE(OFF, WM)                                                  \
  {                                                                                       \
    const float4 xa = vload4(k4 + (OFF), x), xb = vload4(k4 + (OFF) + 1u, x);             \
    xs = xs + xa + xb;                                                                    \
    const float4 xe = (float4)(xa.x, xa.z, xb.x, xb.z);                                  \
    const float4 xo = (float4)(xa.y, xa.w, xb.y, xb.w);                                  \
    q0 += mtp_t02_dot_nib8(w0.WM, xe, xo);                                                \
    q1 += mtp_t02_dot_nib8(w1.WM, xe, xo);                                                \
    q2 += mtp_t02_dot_nib8(w2.WM, xe, xo);                                                \
    q3 += mtp_t02_dot_nib8(w3.WM, xe, xo);                                                \
  }

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_draft_head_w4_gemv_rb4_g128_kernel(__global const uchar* __restrict__ W,
                                                     __global const float* __restrict__ x,
                                                     __global float* __restrict__ y,
                                                     uint N,
                                                     uint K,
                                                     uint gs_shift) {
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb0 = (get_global_id(0) >> 3) * 4u;
  const uint lane = get_sub_group_local_id();
  if (nb0 >= nb_cnt) return;

  const uint gs = 32u << gs_shift;
  const uint k_pad = (K + gs - 1u) & ~(gs - 1u);
  const uint kb32 = k_pad >> 5;
  const uint num_kg = kb32 >> gs_shift;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;
  const uint nb1 = (nb0 + 1u < nb_cnt) ? (nb0 + 1u) : nb0;
  const uint nb2 = (nb0 + 2u < nb_cnt) ? (nb0 + 2u) : nb0;
  const uint nb3 = (nb0 + 3u < nb_cnt) ? (nb0 + 3u) : nb0;
  __global const uint* p1_0 = (__global const uint*)W + ((ulong)nb0 * (ulong)kb32) * 32ul;
  __global const uint* p1_1 = (__global const uint*)W + ((ulong)nb1 * (ulong)kb32) * 32ul;
  __global const uint* p1_2 = (__global const uint*)W + ((ulong)nb2 * (ulong)kb32) * 32ul;
  __global const uint* p1_3 = (__global const uint*)W + ((ulong)nb3 * (ulong)kb32) * 32ul;
  __global const ushort* p2_0 =
      (__global const ushort*)(W + p1_bytes) + ((ulong)nb0 * (ulong)num_kg) * 8ul;
  __global const ushort* p2_1 =
      (__global const ushort*)(W + p1_bytes) + ((ulong)nb1 * (ulong)num_kg) * 8ul;
  __global const ushort* p2_2 =
      (__global const ushort*)(W + p1_bytes) + ((ulong)nb2 * (ulong)num_kg) * 8ul;
  __global const ushort* p2_3 =
      (__global const ushort*)(W + p1_bytes) + ((ulong)nb3 * (ulong)num_kg) * 8ul;

  const uint full_kb32 = K >> 5;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (uint kb = 0u; kb < full_kb32; kb += 2u) {
    const uint kg8 = (kb >> gs_shift) * 8u + lane;
    const float s0 = u16_to_f32(p2_0[kg8]);
    const float s1 = u16_to_f32(p2_1[kg8]);
    const float s2 = u16_to_f32(p2_2[kg8]);
    const float s3 = u16_to_f32(p2_3[kg8]);
    const uint8 w0 = intel_sub_group_block_read8(p1_0 + kb * 32u);
    const uint8 w1 = intel_sub_group_block_read8(p1_1 + kb * 32u);
    const uint8 w2 = intel_sub_group_block_read8(p1_2 + kb * 32u);
    const uint8 w3 = intel_sub_group_block_read8(p1_3 + kb * 32u);
    {
      const uint k4 = kb << 3;
      float4 xs = (float4)(0.0f);
      float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
      MTP_T02_RB4_G128_XSLICE(0u, s0)
      MTP_T02_RB4_G128_XSLICE(2u, s1)
      MTP_T02_RB4_G128_XSLICE(4u, s2)
      MTP_T02_RB4_G128_XSLICE(6u, s3)
      const float xsum = mtp_sum_f4(xs);
      a0 = fma(s0, fma(-8.0f, xsum, q0), a0);
      a1 = fma(s1, fma(-8.0f, xsum, q1), a1);
      a2 = fma(s2, fma(-8.0f, xsum, q2), a2);
      a3 = fma(s3, fma(-8.0f, xsum, q3), a3);
    }
    {
      const uint k4 = (kb + 1u) << 3;
      float4 xs = (float4)(0.0f);
      float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
      MTP_T02_RB4_G128_XSLICE(0u, s4)
      MTP_T02_RB4_G128_XSLICE(2u, s5)
      MTP_T02_RB4_G128_XSLICE(4u, s6)
      MTP_T02_RB4_G128_XSLICE(6u, s7)
      const float xsum = mtp_sum_f4(xs);
      a0 = fma(s0, fma(-8.0f, xsum, q0), a0);
      a1 = fma(s1, fma(-8.0f, xsum, q1), a1);
      a2 = fma(s2, fma(-8.0f, xsum, q2), a2);
      a3 = fma(s3, fma(-8.0f, xsum, q3), a3);
    }
  }
  if (nb0 * 8u + lane < N) y[nb0 * 8u + lane] = a0;
  if (nb0 + 1u < nb_cnt && (nb0 + 1u) * 8u + lane < N) y[(nb0 + 1u) * 8u + lane] = a1;
  if (nb0 + 2u < nb_cnt && (nb0 + 2u) * 8u + lane < N) y[(nb0 + 2u) * 8u + lane] = a2;
  if (nb0 + 3u < nb_cnt && (nb0 + 3u) * 8u + lane < N) y[(nb0 + 3u) * 8u + lane] = a3;
}
#undef MTP_T02_RB4_G128_XSLICE

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_draft_head_w4_gemv_rb2_g128_kernel(__global const uchar* __restrict__ W,
                                                     __global const float* __restrict__ x,
                                                     __global float* __restrict__ y,
                                                     uint N,
                                                     uint K,
                                                     uint gs_shift) {
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb0 = (get_global_id(0) >> 3) * 2u;
  const uint lane = get_sub_group_local_id();
  if (nb0 >= nb_cnt) return;

  const uint gs = 32u << gs_shift;
  const uint k_pad = (K + gs - 1u) & ~(gs - 1u);
  const uint kb32 = k_pad >> 5;
  const uint num_kg = kb32 >> gs_shift;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;
  const uint nb1 = (nb0 + 1u < nb_cnt) ? (nb0 + 1u) : nb0;
  __global const uint* p1_0 = (__global const uint*)W + ((ulong)nb0 * (ulong)kb32) * 32ul;
  __global const uint* p1_1 = (__global const uint*)W + ((ulong)nb1 * (ulong)kb32) * 32ul;
  __global const ushort* p2_0 =
      (__global const ushort*)(W + p1_bytes) + ((ulong)nb0 * (ulong)num_kg) * 8ul;
  __global const ushort* p2_1 =
      (__global const ushort*)(W + p1_bytes) + ((ulong)nb1 * (ulong)num_kg) * 8ul;

  const uint full_kb32 = K >> 5;
  float a0 = 0.0f, a1 = 0.0f;
  for (uint kb = 0u; kb < full_kb32; kb += 2u) {
    const uint kg8 = (kb >> gs_shift) * 8u + lane;
    const float s0 = u16_to_f32(p2_0[kg8]);
    const float s1 = u16_to_f32(p2_1[kg8]);
    const uint8 w0 = intel_sub_group_block_read8(p1_0 + kb * 32u);
    const uint8 w1 = intel_sub_group_block_read8(p1_1 + kb * 32u);
    {
      const uint k4 = kb << 3;
      float4 xs = (float4)(0.0f);
      float q0 = 0.0f, q1 = 0.0f;
      MTP_T02_RB2_XSLICE(0u, s0)
      MTP_T02_RB2_XSLICE(2u, s1)
      MTP_T02_RB2_XSLICE(4u, s2)
      MTP_T02_RB2_XSLICE(6u, s3)
      const float xsum = mtp_sum_f4(xs);
      a0 = fma(s0, fma(-8.0f, xsum, q0), a0);
      a1 = fma(s1, fma(-8.0f, xsum, q1), a1);
    }
    {
      const uint k4 = (kb + 1u) << 3;
      float4 xs = (float4)(0.0f);
      float q0 = 0.0f, q1 = 0.0f;
      MTP_T02_RB2_XSLICE(0u, s4)
      MTP_T02_RB2_XSLICE(2u, s5)
      MTP_T02_RB2_XSLICE(4u, s6)
      MTP_T02_RB2_XSLICE(6u, s7)
      const float xsum = mtp_sum_f4(xs);
      a0 = fma(s0, fma(-8.0f, xsum, q0), a0);
      a1 = fma(s1, fma(-8.0f, xsum, q1), a1);
    }
  }
  if (nb0 * 8u + lane < N) y[nb0 * 8u + lane] = a0;
  if (nb0 + 1u < nb_cnt && (nb0 + 1u) * 8u + lane < N) y[(nb0 + 1u) * 8u + lane] = a1;
}
#undef MTP_T02_RB2_XSLICE

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_draft_head_w4_gemv_rb1_g128_kernel(__global const uchar* __restrict__ W,
                                                     __global const float* __restrict__ x,
                                                     __global float* __restrict__ y,
                                                     uint N,
                                                     uint K,
                                                     uint gs_shift) {
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb = get_global_id(0) >> 3;
  const uint lane = get_sub_group_local_id();
  if (nb >= nb_cnt) return;

  const uint gs = 32u << gs_shift;
  const uint k_pad = (K + gs - 1u) & ~(gs - 1u);
  const uint kb32 = k_pad >> 5;
  const uint num_kg = kb32 >> gs_shift;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;
  __global const uint* p1_nb = (__global const uint*)W + ((ulong)nb * (ulong)kb32) * 32ul;
  __global const ushort* p2_nb =
      (__global const ushort*)(W + p1_bytes) + ((ulong)nb * (ulong)num_kg) * 8ul;

  const uint full_kb32 = K >> 5;
  float acc = 0.0f;
  for (uint kb = 0u; kb < full_kb32; kb += 2u) {
    mtp_t02_w4_pair_g128(p1_nb, p2_nb, x, kb, gs_shift, lane, &acc);
  }
  const uint n = nb * 8u + lane;
  if (n < N) y[n] = acc;
}

// Per-matrix body of the fused projection kernel (WG = 128 threads = 16 SG=8):
//   mode 0 (gemv_sg8_w4_xe_v2 plan, k_par=1): each SG owns one row-block, full K sequentially.
//   mode 1 (gemv_sg8_kpar_w4_xe_v2 plan, k_par=16): the 16 SGs of one WG split the kb pairs of
//          one row-block (k_slice = sg_id), then reduce via SLM in slice order 0..15.
inline void mtp_t02_multi_body(__global const uchar* __restrict__ W,
                               __global const float* __restrict__ x,
                               __global float* __restrict__ y,
                               uint N,
                               uint K,
                               uint local_wg,
                               uint mode,
                               uint sg_id,
                               uint lane,
                               __local float* red) {
  const uint nb_cnt = (N + 7u) >> 3;
  const uint kb32 = K >> 5;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;
  __global const uint* p1_base = (__global const uint*)W;
  __global const ushort* p2_base = (__global const ushort*)(W + p1_bytes);

  if (mode == 0u) {
    const uint nb = local_wg * 16u + sg_id;
    if (nb >= nb_cnt) return;
    __global const uint* p1_nb = p1_base + ((ulong)nb * (ulong)kb32) * 32ul;
    __global const ushort* p2_nb = p2_base + ((ulong)nb * (ulong)kb32) * 8ul;
    float acc = 0.0f;
    for (uint kb = 0u; kb < kb32; kb += 2u) {
      mtp_t02_w4_pair(p1_nb, p2_nb, x, kb, &acc);
    }
    const uint n = nb * 8u + lane;
    if (n < N) y[n] = acc;
  } else {
    const uint k_par = 16u;
    const uint nb = local_wg;
    const uint k_slice = sg_id;
    float acc = 0.0f;
    if (nb < nb_cnt) {
      __global const uint* p1_nb = p1_base + ((ulong)nb * (ulong)kb32) * 32ul;
      __global const ushort* p2_nb = p2_base + ((ulong)nb * (ulong)kb32) * 8ul;
      for (uint kb = k_slice * 2u; kb < kb32; kb += k_par * 2u) {
        mtp_t02_w4_pair(p1_nb, p2_nb, x, kb, &acc);
      }
    }
    red[sg_id * 8u + lane] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (nb < nb_cnt && k_slice == 0u) {
      const uint n = nb * 8u + lane;
      if (n < N) {
        float tot = red[lane];
        for (uint k = 1u; k < k_par; ++k) tot += red[k * 8u + lane];
        y[n] = tot;
      }
    }
  }
}

// Fused multi-matrix W4_XE g32 GEMV over one shared activation vector `x` (1..5 matrices).
// Grid (1D) = total work-groups across the matrices; local_x = 128 (16 SGs of 8).
// `mode_mask` bit i = 1 selects mode 1 (k_par=16) for matrix i, 0 selects mode 0 (k_par=1).
// Slot 4 is the tail range (wg >= g3); unused slots must be passed with N = 0.
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_draft_multi_w4_gemv_kernel(
    __global const uchar* __restrict__ W0,
    __global const uchar* __restrict__ W1,
    __global const uchar* __restrict__ W2,
    __global const uchar* __restrict__ W3,
    __global const uchar* __restrict__ W4,
    __global const float* __restrict__ x,
    __global float* __restrict__ Y0,
    __global float* __restrict__ Y1,
    __global float* __restrict__ Y2,
    __global float* __restrict__ Y3,
    __global float* __restrict__ Y4,
    uint N0,
    uint N1,
    uint N2,
    uint N3,
    uint N4,
    uint K,
    uint mode_mask) {
  __local float red[32 * 8];
  const uint wg = get_group_id(0);
  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint nb0 = (N0 + 7u) >> 3;
  const uint nb1 = (N1 + 7u) >> 3;
  const uint nb2 = (N2 + 7u) >> 3;
  const uint nb3 = (N3 + 7u) >> 3;
  const uint g0 = ((mode_mask & 1u) != 0u) ? nb0 : ((nb0 + 15u) >> 4);
  const uint g1 = g0 + (((mode_mask & 2u) != 0u) ? nb1 : ((nb1 + 15u) >> 4));
  const uint g2 = g1 + (((mode_mask & 4u) != 0u) ? nb2 : ((nb2 + 15u) >> 4));
  const uint g3 = g2 + (((mode_mask & 8u) != 0u) ? nb3 : ((nb3 + 15u) >> 4));
  if (wg < g0) {
    mtp_t02_multi_body(W0, x, Y0, N0, K, wg, mode_mask & 1u, sg_id, lane, red);
  } else if (wg < g1) {
    mtp_t02_multi_body(W1, x, Y1, N1, K, wg - g0, (mode_mask >> 1) & 1u, sg_id, lane, red);
  } else if (wg < g2) {
    mtp_t02_multi_body(W2, x, Y2, N2, K, wg - g1, (mode_mask >> 2) & 1u, sg_id, lane, red);
  } else if (wg < g3) {
    mtp_t02_multi_body(W3, x, Y3, N3, K, wg - g2, (mode_mask >> 3) & 1u, sg_id, lane, red);
  } else {
    mtp_t02_multi_body(W4, x, Y4, N4, K, wg - g3, (mode_mask >> 4) & 1u, sg_id, lane, red);
  }
}

// v15 T16: dedicated W4_XE g64/g128 fused multi-matrix body (gs_shift != 0).
// Per-matrix arithmetic matches gemv_sg8_w4_xe_v2 (mode 0) / gemv_sg8_kpar_w4_xe_v2 (mode 1)
// gs_shift != 0 branches: paired kb loop with one shared scale per pair, same reduction order.
inline void mtp_t02_multi_body_g128(__global const uchar* __restrict__ W,
                                    __global const float* __restrict__ x,
                                    __global float* __restrict__ y,
                                    uint N,
                                    uint K,
                                    uint local_wg,
                                    uint mode,
                                    uint sg_id,
                                    uint lane,
                                    uint gs_shift,
                                    __local float* red) {
  const uint nb_cnt = (N + 7u) >> 3;
  const uint gs = 32u << gs_shift;
  const uint k_pad = (K + gs - 1u) & ~(gs - 1u);
  const uint kb32 = k_pad >> 5;
  const uint num_kg = kb32 >> gs_shift;
  const uint full_kb32 = K >> 5;
  const uint pair_end = full_kb32 & ~1u;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;
  __global const uint* p1_base = (__global const uint*)W;
  __global const ushort* p2_base = (__global const ushort*)(W + p1_bytes);

  if (mode == 0u) {
    const uint nb = local_wg * 16u + sg_id;
    if (nb >= nb_cnt) return;
    __global const uint* p1_nb = p1_base + ((ulong)nb * (ulong)kb32) * 32ul;
    __global const ushort* p2_nb = p2_base + ((ulong)nb * (ulong)num_kg) * 8ul;
    float acc = 0.0f;
    for (uint kb = 0u; kb < pair_end; kb += 2u) {
      mtp_t02_w4_pair_g128(p1_nb, p2_nb, x, kb, gs_shift, lane, &acc);
    }
    const uint n = nb * 8u + lane;
    if (n < N) y[n] = acc;
  } else {
    const uint k_par = 16u;
    const uint nb = local_wg;
    const uint k_slice = sg_id;
    float acc = 0.0f;
    if (nb < nb_cnt) {
      __global const uint* p1_nb = p1_base + ((ulong)nb * (ulong)kb32) * 32ul;
      __global const ushort* p2_nb = p2_base + ((ulong)nb * (ulong)num_kg) * 8ul;
      for (uint kb = k_slice * 2u; kb < pair_end; kb += k_par * 2u) {
        mtp_t02_w4_pair_g128(p1_nb, p2_nb, x, kb, gs_shift, lane, &acc);
      }
    }
    red[sg_id * 8u + lane] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (nb < nb_cnt && k_slice == 0u) {
      const uint n = nb * 8u + lane;
      if (n < N) {
        float tot = red[lane];
        for (uint k = 1u; k < k_par; ++k) tot += red[k * 8u + lane];
        y[n] = tot;
      }
    }
  }
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_draft_multi_w4_gemv_g128_kernel(
    __global const uchar* __restrict__ W0,
    __global const uchar* __restrict__ W1,
    __global const uchar* __restrict__ W2,
    __global const uchar* __restrict__ W3,
    __global const uchar* __restrict__ W4,
    __global const float* __restrict__ x,
    __global float* __restrict__ Y0,
    __global float* __restrict__ Y1,
    __global float* __restrict__ Y2,
    __global float* __restrict__ Y3,
    __global float* __restrict__ Y4,
    uint N0,
    uint N1,
    uint N2,
    uint N3,
    uint N4,
    uint K,
    uint gs_shift,
    uint mode_mask) {
  __local float red[32 * 8];
  const uint wg = get_group_id(0);
  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint nb0 = (N0 + 7u) >> 3;
  const uint nb1 = (N1 + 7u) >> 3;
  const uint nb2 = (N2 + 7u) >> 3;
  const uint nb3 = (N3 + 7u) >> 3;
  const uint g0 = ((mode_mask & 1u) != 0u) ? nb0 : ((nb0 + 15u) >> 4);
  const uint g1 = g0 + (((mode_mask & 2u) != 0u) ? nb1 : ((nb1 + 15u) >> 4));
  const uint g2 = g1 + (((mode_mask & 4u) != 0u) ? nb2 : ((nb2 + 15u) >> 4));
  const uint g3 = g2 + (((mode_mask & 8u) != 0u) ? nb3 : ((nb3 + 15u) >> 4));
  if (wg < g0) {
    mtp_t02_multi_body_g128(W0, x, Y0, N0, K, wg, mode_mask & 1u, sg_id, lane, gs_shift, red);
  } else if (wg < g1) {
    mtp_t02_multi_body_g128(W1, x, Y1, N1, K, wg - g0, (mode_mask >> 1) & 1u, sg_id, lane, gs_shift, red);
  } else if (wg < g2) {
    mtp_t02_multi_body_g128(W2, x, Y2, N2, K, wg - g1, (mode_mask >> 2) & 1u, sg_id, lane, gs_shift, red);
  } else if (wg < g3) {
    mtp_t02_multi_body_g128(W3, x, Y3, N3, K, wg - g2, (mode_mask >> 3) & 1u, sg_id, lane, gs_shift, red);
  } else {
    mtp_t02_multi_body_g128(W4, x, Y4, N4, K, wg - g3, (mode_mask >> 4) & 1u, sg_id, lane, gs_shift, red);
  }
}

// END_T02_DRAFT_W4_KERNELS

// ============================================================================
// v15 Ticket 18: verify-path router + shared-expert fusions
// ============================================================================
// BEGIN_T18_VERIFY_ROUTER_SHARED

// --- Router top-k/softmax helpers (bit-identical reduction tree to
//     hc_and_norm.cl's wg_reduce_*_64_sg16) ---
inline float mtp_t18_wg_reduce_sum_64_sg16(float val, __local float* sg_sums) {
  val = sub_group_reduce_add(val);
  const uint sg_id = get_sub_group_id();
  const uint sg_lid = get_sub_group_local_id();
  if (sg_lid == 0u) sg_sums[sg_id] = val;
  barrier(CLK_LOCAL_MEM_FENCE);
  const float partial = (sg_lid < 4u) ? sg_sums[sg_lid] : 0.0f;
  const float total = sub_group_reduce_add(partial);
  barrier(CLK_LOCAL_MEM_FENCE);
  return total;
}

inline float mtp_t18_wg_reduce_max_64_sg16(float val, __local float* sg_max) {
  val = sub_group_reduce_max(val);
  const uint sg_id = get_sub_group_id();
  const uint sg_lid = get_sub_group_local_id();
  if (sg_lid == 0u) sg_max[sg_id] = val;
  barrier(CLK_LOCAL_MEM_FENCE);
  const float partial = (sg_lid < 4u) ? sg_max[sg_lid] : -3.402823466e+38f;
  const float total = sub_group_reduce_max(partial);
  barrier(CLK_LOCAL_MEM_FENCE);
  return total;
}

// BEGIN_T18_ROUTER_KERNELS

// Router FP32 GEMV with 2 output rows per SG and intra-WG k_par slices.
// Kernel accepts M=1..5; the verify dispatch path gates fusion to M=2..5 (M=1 keep
// linear_op -> matvec_f32 / gemv_sg16_fp32 exactly).
// C[M, N] = A[M, K] @ W[N, K]^T (FP32 dense W, K % 4 == 0, N even).
// Each SG loads one activation float4 per token and reuses it for two weight
// rows: halves the redundant A traffic vs the 1-row/SG kernel. Per-row lane
// dot order matches mtp_small_m_matmul_fp32; k_par > 1 splits K across
// k_par adjacent SGs (slice 0..k_par-1 partial sums combined in order in SLM).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void mtp_verify_router_f32_kernel(__global const uchar* __restrict__ W_raw,
                                           __global const float* __restrict__ A,
                                           __global float* __restrict__ C,
                                           uint M,
                                           uint N,
                                           uint K,
                                           uint k_par) {
  __local float red[16 * 2 * 5];
  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint total_sgs = get_local_size(0) >> 4;
  const uint row_groups_per_wg = total_sgs / k_par;
  const uint local_rg = sg_id / k_par;
  const uint k_slice = sg_id - local_rg * k_par;
  const uint row0 = (get_group_id(0) * row_groups_per_wg + local_rg) * 2u;
  const uint row1 = row0 + 1u;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
  float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4 = 0.0f;

  if (row0 < N) {
    __global const float* r0 = ((__global const float*)W_raw) + (ulong)row0 * (ulong)K;
    __global const float* r1 = r0 + K;
    const uint total_k4 = K >> 2;
    const uint k4_init = (k_slice << 4) + lane;
    const uint k4_step = k_par << 4;

    if (M == 4u) {
      for (uint k4 = k4_init; k4 < total_k4; k4 += k4_step) {
        const float4 w0 = vload4(k4, r0);
        const float4 w1 = vload4(k4, r1);
        const float4 x0 = vload4(k4, A);
        a0 += dot(w0, x0); b0 += dot(w1, x0);
        const float4 x1 = vload4(k4, A + K);
        a1 += dot(w0, x1); b1 += dot(w1, x1);
        const float4 x2 = vload4(k4, A + 2u * K);
        a2 += dot(w0, x2); b2 += dot(w1, x2);
        const float4 x3 = vload4(k4, A + 3u * K);
        a3 += dot(w0, x3); b3 += dot(w1, x3);
      }
    } else if (M == 5u) {
      for (uint k4 = k4_init; k4 < total_k4; k4 += k4_step) {
        const float4 w0 = vload4(k4, r0);
        const float4 w1 = vload4(k4, r1);
        const float4 x0 = vload4(k4, A);
        a0 += dot(w0, x0); b0 += dot(w1, x0);
        const float4 x1 = vload4(k4, A + K);
        a1 += dot(w0, x1); b1 += dot(w1, x1);
        const float4 x2 = vload4(k4, A + 2u * K);
        a2 += dot(w0, x2); b2 += dot(w1, x2);
        const float4 x3 = vload4(k4, A + 3u * K);
        a3 += dot(w0, x3); b3 += dot(w1, x3);
        const float4 x4 = vload4(k4, A + 4u * K);
        a4 += dot(w0, x4); b4 += dot(w1, x4);
      }
    } else if (M == 3u) {
      for (uint k4 = k4_init; k4 < total_k4; k4 += k4_step) {
        const float4 w0 = vload4(k4, r0);
        const float4 w1 = vload4(k4, r1);
        const float4 x0 = vload4(k4, A);
        a0 += dot(w0, x0); b0 += dot(w1, x0);
        const float4 x1 = vload4(k4, A + K);
        a1 += dot(w0, x1); b1 += dot(w1, x1);
        const float4 x2 = vload4(k4, A + 2u * K);
        a2 += dot(w0, x2); b2 += dot(w1, x2);
      }
    } else if (M == 2u) {
      for (uint k4 = k4_init; k4 < total_k4; k4 += k4_step) {
        const float4 w0 = vload4(k4, r0);
        const float4 w1 = vload4(k4, r1);
        const float4 x0 = vload4(k4, A);
        a0 += dot(w0, x0); b0 += dot(w1, x0);
        const float4 x1 = vload4(k4, A + K);
        a1 += dot(w0, x1); b1 += dot(w1, x1);
      }
    } else {
      for (uint k4 = k4_init; k4 < total_k4; k4 += k4_step) {
        const float4 w0 = vload4(k4, r0);
        const float4 w1 = vload4(k4, r1);
        const float4 x0 = vload4(k4, A);
        a0 += dot(w0, x0); b0 += dot(w1, x0);
      }
    }
  }

  a0 = sub_group_reduce_add(a0);
  if (M > 1u) a1 = sub_group_reduce_add(a1);
  if (M > 2u) a2 = sub_group_reduce_add(a2);
  if (M > 3u) a3 = sub_group_reduce_add(a3);
  if (M > 4u) a4 = sub_group_reduce_add(a4);
  b0 = sub_group_reduce_add(b0);
  if (M > 1u) b1 = sub_group_reduce_add(b1);
  if (M > 2u) b2 = sub_group_reduce_add(b2);
  if (M > 3u) b3 = sub_group_reduce_add(b3);
  if (M > 4u) b4 = sub_group_reduce_add(b4);

  if (k_par == 1u) {
    if (row0 < N && lane == 0u) {
      C[(ulong)row0] = a0;
      if (M > 1u) C[(ulong)N + row0] = a1;
      if (M > 2u) C[2ul * (ulong)N + row0] = a2;
      if (M > 3u) C[3ul * (ulong)N + row0] = a3;
      if (M > 4u) C[4ul * (ulong)N + row0] = a4;
      C[(ulong)row1] = b0;
      if (M > 1u) C[(ulong)N + row1] = b1;
      if (M > 2u) C[2ul * (ulong)N + row1] = b2;
      if (M > 3u) C[3ul * (ulong)N + row1] = b3;
      if (M > 4u) C[4ul * (ulong)N + row1] = b4;
    }
  } else {
    if (lane == 0u) {
      const uint base = (sg_id * 2u) * 5u;
      red[base + 0u] = a0;
      red[base + 1u] = a1;
      red[base + 2u] = a2;
      red[base + 3u] = a3;
      red[base + 4u] = a4;
      red[base + 5u] = b0;
      red[base + 6u] = b1;
      red[base + 7u] = b2;
      red[base + 8u] = b3;
      red[base + 9u] = b4;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0u && k_slice == 0u) {
      const uint first_sg = local_rg * k_par;
      for (uint rr = 0u; rr < 2u; ++rr) {
        const uint row = row0 + rr;
        if (row < N) {
          for (uint j = 0u; j < M; ++j) {
            float s = red[((first_sg * 2u + rr) * 5u) + j];
            for (uint ks = 1u; ks < k_par; ++ks) {
              s += red[(((first_sg + ks) * 2u + rr) * 5u) + j];
            }
            C[(ulong)j * (ulong)N + (ulong)row] = s;
          }
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
}

// Router top-k + softmax (num_experts <= 256, top_k <= 32). One 64-thread
// work-group per token, same 4x64 expert partition and exact tie/softmax
// semantics as moe_router_topk_softmax_kernel, with a double-buffered SLM
// winner table (1 barrier per top-k step instead of 2).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void mtp_verify_router_topk_softmax_kernel(__global const float* router_logits,
                                                    __global uint* expert_ids_out,
                                                    __global float* expert_weights_out,
                                                    uint T,
                                                    uint num_experts,
                                                    uint top_k,
                                                    __global const float* expert_nu RT_TAIL_DEF(0),
                                                    float rho_out RT_TAIL_DEF(0.0f),
                                                    float eps2_tail RT_TAIL_DEF(0.0f)) {
  const uint t = get_group_id(0);
  const uint lid = get_local_id(0);
  if (t >= T) return;
  if (num_experts > 256u || top_k > 32u) return;

  __local float sg_buf[4];
  __local float top_buf[2][4];
  __local uint top_idx[2][4];
  __local float top_wts[32];
  __local float tail_a[32];
  __local uint tail_ord[32];
  __global const float* row = router_logits + (ulong)t * (ulong)num_experts;

  float vals[4];
  float local_max = -3.402823466e+38f;
  #pragma unroll
  for (uint i = 0; i < 4u; ++i) {
    const uint e = lid + i * 64u;
    const float v = (e < num_experts) ? row[e] : -3.402823466e+38f;
    vals[i] = v;
    local_max = fmax(local_max, v);
  }
  const float max_val = mtp_t18_wg_reduce_max_64_sg16(local_max, sg_buf);

  float local_sum = 0.0f;
  #pragma unroll
  for (uint i = 0; i < 4u; ++i) {
    const uint e = lid + i * 64u;
    if (e < num_experts) {
      const float p = exp(vals[i] - max_val);
      vals[i] = p;
      local_sum += p;
    } else {
      vals[i] = -2.0f;
    }
  }
  const float sum_exp = mtp_t18_wg_reduce_sum_64_sg16(local_sum, sg_buf);
  const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
  #pragma unroll
  for (uint i = 0; i < 4u; ++i) {
    const uint e = lid + i * 64u;
    if (e < num_experts) vals[i] *= inv_sum;
  }

  const uint sg_id = get_sub_group_id();
  const uint sg_lid = get_sub_group_local_id();
  __global uint* ids = expert_ids_out + (ulong)t * (ulong)top_k;
  __global float* wts = expert_weights_out + (ulong)t * (ulong)top_k;

  float top_sum = 0.0f;
  for (uint k = 0; k < top_k; ++k) {
    float best_p = -1.0f;
    uint best_e = 0xFFFFFFFFu;
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) {
      const uint e = lid + i * 64u;
      const float p = vals[i];
      if (p > best_p || (p == best_p && e < best_e)) {
        best_p = p;
        best_e = e;
      }
    }
    const float sg_max_p = sub_group_reduce_max(best_p);
    const uint cand_e = (best_p == sg_max_p) ? best_e : 0xFFFFFFFFu;
    const uint sg_best_e = sub_group_reduce_min(cand_e);
    const uint buf = k & 1u;
    if (sg_lid == 0u) {
      top_buf[buf][sg_id] = sg_max_p;
      top_idx[buf][sg_id] = sg_best_e;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float g_p = top_buf[buf][0];
    uint g_e = top_idx[buf][0];
    #pragma unroll
    for (uint s = 1u; s < 4u; ++s) {
      const float sp = top_buf[buf][s];
      const uint se = top_idx[buf][s];
      if (sp > g_p || (sp == g_p && se < g_e)) {
        g_p = sp;
        g_e = se;
      }
    }
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) {
      if (lid + i * 64u == g_e) vals[i] = -2.0f;
    }
    if (lid == 0u) {
      ids[k] = g_e;
      top_wts[k] = g_p;
      top_sum += g_p;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lid == 0u) {
    const float inv_top = (top_sum > 0.0f) ? (1.0f / top_sum) : 0.0f;
    for (uint k = 0; k < top_k; ++k) {
      wts[k] = top_wts[k] * inv_top;
    }
    if (eps2_tail > 0.0f) {
      apply_router_tail_policy_inplace(ids, wts, top_k, num_experts, expert_nu, rho_out,
                                       eps2_tail, tail_a, tail_ord);
    }
  }
}

// END_T18_ROUTER_KERNELS

// BEGIN_T18_SHARED_DUAL_MACROS
#define DEFINE_T18_DUAL_BLOCK(BM) \
__attribute__((always_inline)) inline void t18_dual_kb_apply_m##BM( \
    uint wg0, uint wg1, uint wg2, uint wg3, \
    uint wu0, uint wu1, uint wu2, uint wu3, \
    float scg, float scu, \
    __global const float* X, \
    uint o0, uint o1, uint o2, uint o3, uint o4, uint k4, \
    float* g0, float* g1, float* g2, float* g3, float* g4, \
    float* u0, float* u1, float* u2, float* u3, float* u4) { \
  (void)o1; (void)o2; (void)o3; (void)o4; \
  (void)g1; (void)g2; (void)g3; (void)g4; \
  (void)u1; (void)u2; (void)u3; (void)u4; \
  float qg0 = 0.0f, qg1 = 0.0f, qg2 = 0.0f, qg3 = 0.0f, qg4 = 0.0f; \
  float qu0 = 0.0f, qu1 = 0.0f, qu2 = 0.0f, qu3 = 0.0f, qu4 = 0.0f; \
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f; \
  float4 gqe, gqo, uqe, uqo; \
  unpack_nib8_u4(wg0, &gqe, &gqo); unpack_nib8_u4(wu0, &uqe, &uqo); \
  DUAL_EO_SX_##BM(gqe, gqo, uqe, uqo, k4 + 0u, \
                  qg0, qg1, qg2, qg3, qg4, qu0, qu1, qu2, qu3, qu4, \
                  s0, s1, s2, s3, s4); \
  unpack_nib8_u4(wg1, &gqe, &gqo); unpack_nib8_u4(wu1, &uqe, &uqo); \
  DUAL_EO_SX_##BM(gqe, gqo, uqe, uqo, k4 + 2u, \
                  qg0, qg1, qg2, qg3, qg4, qu0, qu1, qu2, qu3, qu4, \
                  s0, s1, s2, s3, s4); \
  unpack_nib8_u4(wg2, &gqe, &gqo); unpack_nib8_u4(wu2, &uqe, &uqo); \
  DUAL_EO_SX_##BM(gqe, gqo, uqe, uqo, k4 + 4u, \
                  qg0, qg1, qg2, qg3, qg4, qu0, qu1, qu2, qu3, qu4, \
                  s0, s1, s2, s3, s4); \
  unpack_nib8_u4(wg3, &gqe, &gqo); unpack_nib8_u4(wu3, &uqe, &uqo); \
  DUAL_EO_SX_##BM(gqe, gqo, uqe, uqo, k4 + 6u, \
                  qg0, qg1, qg2, qg3, qg4, qu0, qu1, qu2, qu3, qu4, \
                  s0, s1, s2, s3, s4); \
  *g0 = fma(scg, fma(-8.0f, s0, qg0), *g0); \
  if ((BM) > 1) *g1 = fma(scg, fma(-8.0f, s1, qg1), *g1); \
  if ((BM) > 2) *g2 = fma(scg, fma(-8.0f, s2, qg2), *g2); \
  if ((BM) > 3) *g3 = fma(scg, fma(-8.0f, s3, qg3), *g3); \
  if ((BM) > 4) *g4 = fma(scg, fma(-8.0f, s4, qg4), *g4); \
  *u0 = fma(scu, fma(-8.0f, s0, qu0), *u0); \
  if ((BM) > 1) *u1 = fma(scu, fma(-8.0f, s1, qu1), *u1); \
  if ((BM) > 2) *u2 = fma(scu, fma(-8.0f, s2, qu2), *u2); \
  if ((BM) > 3) *u3 = fma(scu, fma(-8.0f, s3, qu3), *u3); \
  if ((BM) > 4) *u4 = fma(scu, fma(-8.0f, s4, qu4), *u4); \
}

#define DEFINE_T18_DUAL_STRIDED(BM) \
__attribute__((always_inline)) inline void t18_dual_strided_m##BM( \
    __global const uchar* __restrict__ W_gate, \
    __global const uchar* __restrict__ W_up, \
    __global const float* __restrict__ X, \
    uint o0, uint o1, uint o2, uint o3, uint o4, \
    uint nb_cnt, uint nb, uint lane, uint K, uint k_slice, uint k_par, \
    float* rg0, float* rg1, float* rg2, float* rg3, float* rg4, \
    float* ru0, float* ru1, float* ru2, float* ru3, float* ru4) { \
  const uint kb32 = K >> 5; \
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul; \
  const ulong p1_off = ((ulong)nb * (ulong)kb32) * 32ul; \
  const ulong p2_off = ((ulong)nb * (ulong)kb32) * 8ul; \
  __global const uint* p1g = (__global const uint*)W_gate + p1_off; \
  __global const uint* p1u = (__global const uint*)W_up + p1_off; \
  __global const ushort* p2g = \
      (__global const ushort*)(W_gate + p1_bytes) + p2_off; \
  __global const ushort* p2u = \
      (__global const ushort*)(W_up + p1_bytes) + p2_off; \
  const uint pair_end = kb32 & ~1u; \
  const uint kb_step = k_par << 1; \
  float tg0 = 0.0f, tg1 = 0.0f, tg2 = 0.0f, tg3 = 0.0f, tg4 = 0.0f; \
  float tu0 = 0.0f, tu1 = 0.0f, tu2 = 0.0f, tu3 = 0.0f, tu4 = 0.0f; \
  for (uint kb = k_slice << 1; kb < pair_end; kb += kb_step) { \
    const ushort2 scg = intel_sub_group_block_read_us2(p2g + (ulong)kb * 8ul); \
    const ushort2 scu = intel_sub_group_block_read_us2(p2u + (ulong)kb * 8ul); \
    const uint8 wg = intel_sub_group_block_read8(p1g + (ulong)kb * 32ul); \
    const uint8 wu = intel_sub_group_block_read8(p1u + (ulong)kb * 32ul); \
    const uint k4a = kb << 3; \
    t18_dual_kb_apply_m##BM(wg.s0, wg.s1, wg.s2, wg.s3, \
                            wu.s0, wu.s1, wu.s2, wu.s3, \
                            u16_to_f32(scg.s0), u16_to_f32(scu.s0), \
                            X, o0, o1, o2, o3, o4, k4a, \
                            &tg0, &tg1, &tg2, &tg3, &tg4, \
                            &tu0, &tu1, &tu2, &tu3, &tu4); \
    const uint k4b = k4a + 8u; \
    t18_dual_kb_apply_m##BM(wg.s4, wg.s5, wg.s6, wg.s7, \
                            wu.s4, wu.s5, wu.s6, wu.s7, \
                            u16_to_f32(scg.s1), u16_to_f32(scu.s1), \
                            X, o0, o1, o2, o3, o4, k4b, \
                            &tg0, &tg1, &tg2, &tg3, &tg4, \
                            &tu0, &tu1, &tu2, &tu3, &tu4); \
  } \
  *rg0 = tg0; *rg1 = tg1; *rg2 = tg2; *rg3 = tg3; *rg4 = tg4; \
  *ru0 = tu0; *ru1 = tu1; *ru2 = tu2; *ru3 = tu3; *ru4 = tu4; \
}

DEFINE_T18_DUAL_BLOCK(1)
DEFINE_T18_DUAL_BLOCK(2)
DEFINE_T18_DUAL_BLOCK(3)
DEFINE_T18_DUAL_BLOCK(4)
DEFINE_T18_DUAL_BLOCK(5)
DEFINE_T18_DUAL_STRIDED(1)
DEFINE_T18_DUAL_STRIDED(2)
DEFINE_T18_DUAL_STRIDED(3)
DEFINE_T18_DUAL_STRIDED(4)
DEFINE_T18_DUAL_STRIDED(5)
// END_T18_SHARED_DUAL_MACROS

// BEGIN_T18_SHARED_KERNEL
// Fused verify shared-expert gate + up W4_XE g32 GEMV + SwiGLU.
// Kernel accepts M=1..5; the verify dispatch path gates fusion to M=2..5 (M=1 keeps
// linear_op -> matvec_f32 W4 v2/kpar exactly).
// Reads the activation vector once for both matrices (same per-matrix
// arithmetic and k_par reduction order as the SG=8 W4_XE small-M matmul +
// swiglu_mul_f4_kernel), writing swiglu(gate, up) directly.
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_verify_shared_gate_up_swiglu_w4_xe_g32_kernel(
    __global const uchar* __restrict__ W_gate,
    __global const uchar* __restrict__ W_up,
    __global const float* __restrict__ X,
    __global float* __restrict__ Y,
    uint M,
    uint N,
    uint K,
    uint k_par) {
  __local float red[2 * 16 * 8 * 5];
  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint total_sgs = get_local_size(0) >> 3;
  const uint nb_per_wg = total_sgs / k_par;
  const uint local_nb = sg_id / k_par;
  const uint k_slice = sg_id - local_nb * k_par;
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint o0 = 0u;
  const uint o1 = (M > 1u) ? K : 0u;
  const uint o2 = (M > 2u) ? (2u * K) : 0u;
  const uint o3 = (M > 3u) ? (3u * K) : 0u;
  const uint o4 = (M > 4u) ? (4u * K) : 0u;
  float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f;
  float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f, u4 = 0.0f;

  if (nb < nb_cnt) {
    if (M == 1u) {
      t18_dual_strided_m1(W_gate, W_up, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane,
                          K, k_slice, k_par,
                          &g0, &g1, &g2, &g3, &g4, &u0, &u1, &u2, &u3, &u4);
    } else if (M == 2u) {
      t18_dual_strided_m2(W_gate, W_up, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane,
                          K, k_slice, k_par,
                          &g0, &g1, &g2, &g3, &g4, &u0, &u1, &u2, &u3, &u4);
    } else if (M == 3u) {
      t18_dual_strided_m3(W_gate, W_up, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane,
                          K, k_slice, k_par,
                          &g0, &g1, &g2, &g3, &g4, &u0, &u1, &u2, &u3, &u4);
    } else if (M == 4u) {
      t18_dual_strided_m4(W_gate, W_up, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane,
                          K, k_slice, k_par,
                          &g0, &g1, &g2, &g3, &g4, &u0, &u1, &u2, &u3, &u4);
    } else {
      t18_dual_strided_m5(W_gate, W_up, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane,
                          K, k_slice, k_par,
                          &g0, &g1, &g2, &g3, &g4, &u0, &u1, &u2, &u3, &u4);
    }
  }

  if (k_par == 1u) {
    const uint n = nb * 8u + lane;
    if (nb < nb_cnt && n < N) {
      Y[(ulong)n] = mtp_silu(g0) * u0;
      if (M > 1u) Y[(ulong)N + n] = mtp_silu(g1) * u1;
      if (M > 2u) Y[2ul * (ulong)N + n] = mtp_silu(g2) * u2;
      if (M > 3u) Y[3ul * (ulong)N + n] = mtp_silu(g3) * u3;
      if (M > 4u) Y[4ul * (ulong)N + n] = mtp_silu(g4) * u4;
    }
  } else {
    const uint roff = (sg_id * 8u + lane) * 5u;
    red[roff + 0u] = g0;
    red[roff + 1u] = g1;
    red[roff + 2u] = g2;
    red[roff + 3u] = g3;
    red[roff + 4u] = g4;
    red[640u + roff + 0u] = u0;
    red[640u + roff + 1u] = u1;
    red[640u + roff + 2u] = u2;
    red[640u + roff + 3u] = u3;
    red[640u + roff + 4u] = u4;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (nb < nb_cnt && k_slice == 0u) {
      const uint n = nb * 8u + lane;
      if (n < N) {
        for (uint j = 0u; j < M; ++j) {
          const uint b0 = (((local_nb * k_par) * 8u + lane) * 5u) + j;
          float gs = red[b0];
          float us = red[640u + b0];
          for (uint ks = 1u; ks < k_par; ++ks) {
            const uint bi = ((((local_nb * k_par + ks) * 8u) + lane) * 5u) + j;
            gs += red[bi];
            us += red[640u + bi];
          }
          Y[(ulong)j * (ulong)N + (ulong)n] = mtp_silu(gs) * us;
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
}
// END_T18_SHARED_KERNEL

// END_T18_VERIFY_ROUTER_SHARED

// ============================================================================
// ARCJet v1.6 Ticket 06 — SG=8 XMX (dpas.8x8x16) M=5..16 Verify Kernels
//   - Dense single-pass M=5..8 (1 XMX tile, est. ~44 GRFs) & M=9..16 (2 XMX
//     tiles, est. ~54 GRFs): W4_XE (g32 & g128, sym & zp) and W8_XE / Q8_0_XE.
//   - Single-pass expert-union routed MoE (gate+up+SwiGLU & down) across M=5..8
//     tokens: reads each unique activated expert ONCE from DRAM (est. ~60 GRFs).
//   - Target: 0 GRF spills on arl-h (pending Wave-2 ocloc verification), with
//     double-buffered SLM activation staging (`cbuf = iter & 1u`) and trailing
//     reduction barriers.
// ============================================================================

inline int4 mtp_xmx_unpack_w4_affine(uint w, half sc, half bias) {
  const half2 s2 = (half2)(sc);
  const half2 b2 = (half2)(bias);
  const half2 h0 = fma(s2, (half2)((half)((w >>  0u) & 0xFu), (half)((w >>  4u) & 0xFu)), b2);
  const half2 h1 = fma(s2, (half2)((half)((w >>  8u) & 0xFu), (half)((w >> 12u) & 0xFu)), b2);
  const half2 h2 = fma(s2, (half2)((half)((w >> 16u) & 0xFu), (half)((w >> 20u) & 0xFu)), b2);
  const half2 h3 = fma(s2, (half2)((half)((w >> 24u) & 0xFu), (half)((w >> 28u) & 0xFu)), b2);
  return (int4)(as_int(h0), as_int(h1), as_int(h2), as_int(h3));
}

inline int4 mtp_xmx_unpack_w8_scale(uint w0, uint w1, half sc) {
  const half2 s2 = (half2)(sc);
  const char4 c0 = as_char4(w0);
  const char4 c1 = as_char4(w1);
  const half2 h0 = s2 * (half2)((half)c0.x, (half)c0.y);
  const half2 h1 = s2 * (half2)((half)c0.z, (half)c0.w);
  const half2 h2 = s2 * (half2)((half)c1.x, (half)c1.y);
  const half2 h3 = s2 * (half2)((half)c1.z, (half)c1.w);
  return (int4)(as_int(h0), as_int(h1), as_int(h2), as_int(h3));
}

inline void mtp_xmx_stage_f32_row_to_f16(__global const float* A,
                                         ulong row_off,
                                         uint K,
                                         uint kb,
                                         uint lane,
                                         __local uint* dst_lo,
                                         __local uint* dst_hi) {
  const uint k0 = (kb << 5) + (lane << 2);
  float4 v;
  if (k0 + 3u < K) {
    v = vload4(0, A + row_off + k0);
  } else {
    v = (float4)((k0 + 0u < K) ? A[row_off + k0 + 0u] : 0.0f,
                 (k0 + 1u < K) ? A[row_off + k0 + 1u] : 0.0f,
                 (k0 + 2u < K) ? A[row_off + k0 + 2u] : 0.0f,
                 (k0 + 3u < K) ? A[row_off + k0 + 3u] : 0.0f);
  }
  const uint u0 = as_uint((half2)((half)v.x, (half)v.y));
  const uint u1 = as_uint((half2)((half)v.z, (half)v.w));
  const uint col2 = (lane & 3u) << 1;
  if (lane < 4u) {
    dst_lo[col2 + 0u] = u0;
    dst_lo[col2 + 1u] = u1;
  } else {
    dst_hi[col2 + 0u] = u0;
    dst_hi[col2 + 1u] = u1;
  }
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_xmx_verify_matmul_w4_xe_m8(__global const uchar* __restrict__ W,
                                             __global const float* __restrict__ A,
                                             __global float* __restrict__ C,
                                             uint M,
                                             uint N,
                                             uint K,
                                             uint gs_shift,
                                             uint has_zp,
                                             uint k_par) {
  __local uint As[2][4][2][64];   // 4 KiB: [cbuf][k_slice][lo/hi][8 rows x 8 uints]
  __local float red[8 * 8 * 8];   // 2 KiB: [sg][row 0..7][lane 0..7]

  const uint sg = get_sub_group_id();        // 0..7 (local_x = 64)
  const uint lane = get_sub_group_local_id();
  const uint nb_per_wg = 8u / k_par;
  const uint local_nb = sg / k_par;
  const uint k_slice = sg - local_nb * k_par;
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb_safe = (nb < nb_cnt) ? nb : (nb_cnt - 1u);

  const uint gs = 32u << gs_shift;
  const uint k_pad = (K + gs - 1u) & ~(gs - 1u);
  const uint kb32 = k_pad >> 5;
  const uint num_kg = kb32 >> gs_shift;

  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)num_kg * 16ul;
  __global const uint* p1 = (__global const uint*)W;
  __global const ushort* p2 = (__global const ushort*)(W + p1_bytes);
  __global const ushort* p3 = (__global const ushort*)(W + p1_bytes + p2_bytes);

  float8 c0 = (float8)(0.0f);
  uint iter = 0u;
  for (uint kb0 = 0u; kb0 < kb32; kb0 += k_par) {
    const uint cbuf = iter & 1u;
    const uint kb = kb0 + k_slice;
    for (uint r = local_nb; r < 8u; r += nb_per_wg) {
      if (r < M && kb < kb32) {
        mtp_xmx_stage_f32_row_to_f16(A, (ulong)r * (ulong)K, K, kb, lane,
                                     &As[cbuf][k_slice][0][r * 8u],
                                     &As[cbuf][k_slice][1][r * 8u]);
      } else {
        const uint col2 = (lane & 3u) << 1;
        if (lane < 4u) {
          As[cbuf][k_slice][0][r * 8u + col2 + 0u] = 0u;
          As[cbuf][k_slice][0][r * 8u + col2 + 1u] = 0u;
        } else {
          As[cbuf][k_slice][1][r * 8u + col2 + 0u] = 0u;
          As[cbuf][k_slice][1][r * 8u + col2 + 1u] = 0u;
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (nb < nb_cnt && kb < kb32) {
      const uint kg = kb >> gs_shift;
      const ulong sidx = soa_sg8_idx(nb_safe, kg, num_kg, lane);
      const ushort sw = p2[sidx];
      const half sc = (has_zp == 2u) ? (half)decode_w4_sw_scale(sw) : as_half(sw);
      const half bias = (has_zp == 2u) ? (half)(-decode_w4_sw_zero(sw) * (float)sc)
                                       : (has_zp ? (half)(-(float)as_half(p3[sidx]))
                                                 : (half)(-8.0f * (float)sc));
      const uint4 w4 = intel_sub_group_block_read4(p1 + ((ulong)nb_safe * (ulong)kb32 + (ulong)kb) * 32ul);

      const int8 blo = (int8)(mtp_xmx_unpack_w4_affine(w4.x, sc, bias),
                              mtp_xmx_unpack_w4_affine(w4.y, sc, bias));
      const int8 a_lo = as_int8(intel_sub_group_block_read8(&As[cbuf][k_slice][0][0]));
      c0 = intel_sub_group_f16_f16_matrix_mad_k16(a_lo, blo, c0);

      const int8 bhi = (int8)(mtp_xmx_unpack_w4_affine(w4.z, sc, bias),
                              mtp_xmx_unpack_w4_affine(w4.w, sc, bias));
      const int8 a_hi = as_int8(intel_sub_group_block_read8(&As[cbuf][k_slice][1][0]));
      c0 = intel_sub_group_f16_f16_matrix_mad_k16(a_hi, bhi, c0);
    }
    ++iter;
  }

  const uint n = nb * 8u + lane;
  if (k_par == 1u) {
    if (nb < nb_cnt && n < N) {
      if (0u < M) C[0ul * (ulong)N + n] = c0.s0;
      if (1u < M) C[1ul * (ulong)N + n] = c0.s1;
      if (2u < M) C[2ul * (ulong)N + n] = c0.s2;
      if (3u < M) C[3ul * (ulong)N + n] = c0.s3;
      if (4u < M) C[4ul * (ulong)N + n] = c0.s4;
      if (5u < M) C[5ul * (ulong)N + n] = c0.s5;
      if (6u < M) C[6ul * (ulong)N + n] = c0.s6;
      if (7u < M) C[7ul * (ulong)N + n] = c0.s7;
    }
  } else {
    const uint rbase = sg * 64u + lane;
    red[rbase + 0u * 8u] = c0.s0;
    red[rbase + 1u * 8u] = c0.s1;
    red[rbase + 2u * 8u] = c0.s2;
    red[rbase + 3u * 8u] = c0.s3;
    red[rbase + 4u * 8u] = c0.s4;
    red[rbase + 5u * 8u] = c0.s5;
    red[rbase + 6u * 8u] = c0.s6;
    red[rbase + 7u * 8u] = c0.s7;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (nb < nb_cnt && k_slice == 0u && n < N) {
      const uint sg0 = local_nb * k_par;
      for (uint r = 0u; r < M; ++r) {
        float s = red[sg0 * 64u + r * 8u + lane];
        for (uint ks = 1u; ks < k_par; ++ks) {
          s += red[(sg0 + ks) * 64u + r * 8u + lane];
        }
        C[(ulong)r * (ulong)N + n] = s;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_xmx_verify_matmul_w4_xe_m16(__global const uchar* __restrict__ W,
                                              __global const float* __restrict__ A,
                                              __global float* __restrict__ C,
                                              uint M,
                                              uint N,
                                              uint K,
                                              uint gs_shift,
                                              uint has_zp,
                                              uint k_par) {
  __local uint As[2][2][2][2][64];  // 4 KiB: [cbuf][k_slice=0..1][m_tile=0..1][lo/hi][64]
  __local float red[8 * 8 * 8];     // 2 KiB: reused across m_tile=0 and m_tile=1

  const uint sg = get_sub_group_id();        // 0..7
  const uint lane = get_sub_group_local_id();
  const uint nb_per_wg = 8u / k_par;
  const uint local_nb = sg / k_par;
  const uint k_slice = sg - local_nb * k_par;
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb_safe = (nb < nb_cnt) ? nb : (nb_cnt - 1u);

  const uint gs = 32u << gs_shift;
  const uint k_pad = (K + gs - 1u) & ~(gs - 1u);
  const uint kb32 = k_pad >> 5;
  const uint num_kg = kb32 >> gs_shift;

  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)num_kg * 16ul;
  __global const uint* p1 = (__global const uint*)W;
  __global const ushort* p2 = (__global const ushort*)(W + p1_bytes);
  __global const ushort* p3 = (__global const ushort*)(W + p1_bytes + p2_bytes);

  float8 c0 = (float8)(0.0f);
  float8 c1 = (float8)(0.0f);
  uint iter = 0u;
  for (uint kb0 = 0u; kb0 < kb32; kb0 += k_par) {
    const uint cbuf = iter & 1u;
    const uint kb = kb0 + k_slice;
    for (uint r = local_nb; r < 16u; r += nb_per_wg) {
      const uint mt = r >> 3;
      const uint r8 = r & 7u;
      if (r < M && kb < kb32) {
        mtp_xmx_stage_f32_row_to_f16(A, (ulong)r * (ulong)K, K, kb, lane,
                                     &As[cbuf][k_slice][mt][0][r8 * 8u],
                                     &As[cbuf][k_slice][mt][1][r8 * 8u]);
      } else {
        const uint col2 = (lane & 3u) << 1;
        if (lane < 4u) {
          As[cbuf][k_slice][mt][0][r8 * 8u + col2 + 0u] = 0u;
          As[cbuf][k_slice][mt][0][r8 * 8u + col2 + 1u] = 0u;
        } else {
          As[cbuf][k_slice][mt][1][r8 * 8u + col2 + 0u] = 0u;
          As[cbuf][k_slice][mt][1][r8 * 8u + col2 + 1u] = 0u;
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (nb < nb_cnt && kb < kb32) {
      const uint kg = kb >> gs_shift;
      const ulong sidx = soa_sg8_idx(nb_safe, kg, num_kg, lane);
      const ushort sw = p2[sidx];
      const half sc = (has_zp == 2u) ? (half)decode_w4_sw_scale(sw) : as_half(sw);
      const half bias = (has_zp == 2u) ? (half)(-decode_w4_sw_zero(sw) * (float)sc)
                                       : (has_zp ? (half)(-(float)as_half(p3[sidx]))
                                                 : (half)(-8.0f * (float)sc));
      const uint4 w4 = intel_sub_group_block_read4(p1 + ((ulong)nb_safe * (ulong)kb32 + (ulong)kb) * 32ul);

      {
        const int8 b = (int8)(mtp_xmx_unpack_w4_affine(w4.x, sc, bias),
                              mtp_xmx_unpack_w4_affine(w4.y, sc, bias));
        int8 a = as_int8(intel_sub_group_block_read8(&As[cbuf][k_slice][0][0][0]));
        c0 = intel_sub_group_f16_f16_matrix_mad_k16(a, b, c0);
        a = as_int8(intel_sub_group_block_read8(&As[cbuf][k_slice][1][0][0]));
        c1 = intel_sub_group_f16_f16_matrix_mad_k16(a, b, c1);
      }
      {
        const int8 b = (int8)(mtp_xmx_unpack_w4_affine(w4.z, sc, bias),
                              mtp_xmx_unpack_w4_affine(w4.w, sc, bias));
        int8 a = as_int8(intel_sub_group_block_read8(&As[cbuf][k_slice][0][1][0]));
        c0 = intel_sub_group_f16_f16_matrix_mad_k16(a, b, c0);
        a = as_int8(intel_sub_group_block_read8(&As[cbuf][k_slice][1][1][0]));
        c1 = intel_sub_group_f16_f16_matrix_mad_k16(a, b, c1);
      }
    }
    ++iter;
  }

  const uint n = nb * 8u + lane;
  if (k_par == 1u) {
    if (nb < nb_cnt && n < N) {
      if (0u < M) C[0ul * (ulong)N + n] = c0.s0;
      if (1u < M) C[1ul * (ulong)N + n] = c0.s1;
      if (2u < M) C[2ul * (ulong)N + n] = c0.s2;
      if (3u < M) C[3ul * (ulong)N + n] = c0.s3;
      if (4u < M) C[4ul * (ulong)N + n] = c0.s4;
      if (5u < M) C[5ul * (ulong)N + n] = c0.s5;
      if (6u < M) C[6ul * (ulong)N + n] = c0.s6;
      if (7u < M) C[7ul * (ulong)N + n] = c0.s7;
      if (8u < M) C[8ul * (ulong)N + n] = c1.s0;
      if (9u < M) C[9ul * (ulong)N + n] = c1.s1;
      if (10u < M) C[10ul * (ulong)N + n] = c1.s2;
      if (11u < M) C[11ul * (ulong)N + n] = c1.s3;
      if (12u < M) C[12ul * (ulong)N + n] = c1.s4;
      if (13u < M) C[13ul * (ulong)N + n] = c1.s5;
      if (14u < M) C[14ul * (ulong)N + n] = c1.s6;
      if (15u < M) C[15ul * (ulong)N + n] = c1.s7;
    }
  } else {
    const uint rbase = sg * 64u + lane;
    const uint sg0 = local_nb * k_par;
    red[rbase + 0u * 8u] = c0.s0; red[rbase + 1u * 8u] = c0.s1;
    red[rbase + 2u * 8u] = c0.s2; red[rbase + 3u * 8u] = c0.s3;
    red[rbase + 4u * 8u] = c0.s4; red[rbase + 5u * 8u] = c0.s5;
    red[rbase + 6u * 8u] = c0.s6; red[rbase + 7u * 8u] = c0.s7;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (nb < nb_cnt && k_slice == 0u && n < N) {
      const uint r_lim = min(M, 8u);
      for (uint r = 0u; r < r_lim; ++r) {
        float s = red[sg0 * 64u + r * 8u + lane];
        for (uint ks = 1u; ks < k_par; ++ks) s += red[(sg0 + ks) * 64u + r * 8u + lane];
        C[(ulong)r * (ulong)N + n] = s;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (M > 8u) {
      red[rbase + 0u * 8u] = c1.s0; red[rbase + 1u * 8u] = c1.s1;
      red[rbase + 2u * 8u] = c1.s2; red[rbase + 3u * 8u] = c1.s3;
      red[rbase + 4u * 8u] = c1.s4; red[rbase + 5u * 8u] = c1.s5;
      red[rbase + 6u * 8u] = c1.s6; red[rbase + 7u * 8u] = c1.s7;
      barrier(CLK_LOCAL_MEM_FENCE);
      if (nb < nb_cnt && k_slice == 0u && n < N) {
        const uint r_lim = min(M - 8u, 8u);
        for (uint r = 0u; r < r_lim; ++r) {
          float s = red[sg0 * 64u + r * 8u + lane];
          for (uint ks = 1u; ks < k_par; ++ks) s += red[(sg0 + ks) * 64u + r * 8u + lane];
          C[(ulong)(8u + r) * (ulong)N + n] = s;
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }
}
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_xmx_verify_matmul_w8_xe_m8(__global const uchar* __restrict__ W,
                                             __global const float* __restrict__ A,
                                             __global float* __restrict__ C,
                                             uint M,
                                             uint N,
                                             uint K,
                                             uint gs_shift,
                                             uint k_par) {
  __local uint As[2][4][2][64];
  __local float red[8 * 8 * 8];

  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint nb_per_wg = 8u / k_par;
  const uint local_nb = sg / k_par;
  const uint k_slice = sg - local_nb * k_par;
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb_safe = (nb < nb_cnt) ? nb : (nb_cnt - 1u);

  const uint gs = 32u << gs_shift;
  const uint k_pad = (K + gs - 1u) & ~(gs - 1u);
  const uint kb32 = k_pad >> 5;
  const uint num_kg = kb32 >> gs_shift;

  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 256ul;
  __global const uint* p1 = (__global const uint*)W;
  __global const ushort* p2 = (__global const ushort*)(W + p1_bytes);

  float8 c0 = (float8)(0.0f);
  uint iter = 0u;
  for (uint kb0 = 0u; kb0 < kb32; kb0 += k_par) {
    const uint cbuf = iter & 1u;
    const uint kb = kb0 + k_slice;
    for (uint r = local_nb; r < 8u; r += nb_per_wg) {
      if (r < M && kb < kb32) {
        mtp_xmx_stage_f32_row_to_f16(A, (ulong)r * (ulong)K, K, kb, lane,
                                     &As[cbuf][k_slice][0][r * 8u],
                                     &As[cbuf][k_slice][1][r * 8u]);
      } else {
        const uint col2 = (lane & 3u) << 1;
        if (lane < 4u) {
          As[cbuf][k_slice][0][r * 8u + col2 + 0u] = 0u;
          As[cbuf][k_slice][0][r * 8u + col2 + 1u] = 0u;
        } else {
          As[cbuf][k_slice][1][r * 8u + col2 + 0u] = 0u;
          As[cbuf][k_slice][1][r * 8u + col2 + 1u] = 0u;
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (nb < nb_cnt && kb < kb32) {
      const uint kg = kb >> gs_shift;
      const half sc = as_half(p2[soa_sg8_idx(nb_safe, kg, num_kg, lane)]);
      const uint8 w8 = intel_sub_group_block_read8(p1 + ((ulong)nb_safe * (ulong)kb32 + (ulong)kb) * 64ul);

      const int8 blo = (int8)(mtp_xmx_unpack_w8_scale(w8.s0, w8.s1, sc),
                              mtp_xmx_unpack_w8_scale(w8.s2, w8.s3, sc));
      const int8 a_lo = as_int8(intel_sub_group_block_read8(&As[cbuf][k_slice][0][0]));
      c0 = intel_sub_group_f16_f16_matrix_mad_k16(a_lo, blo, c0);

      const int8 bhi = (int8)(mtp_xmx_unpack_w8_scale(w8.s4, w8.s5, sc),
                              mtp_xmx_unpack_w8_scale(w8.s6, w8.s7, sc));
      const int8 a_hi = as_int8(intel_sub_group_block_read8(&As[cbuf][k_slice][1][0]));
      c0 = intel_sub_group_f16_f16_matrix_mad_k16(a_hi, bhi, c0);
    }
    ++iter;
  }

  const uint n = nb * 8u + lane;
  if (k_par == 1u) {
    if (nb < nb_cnt && n < N) {
      if (0u < M) C[0ul * (ulong)N + n] = c0.s0;
      if (1u < M) C[1ul * (ulong)N + n] = c0.s1;
      if (2u < M) C[2ul * (ulong)N + n] = c0.s2;
      if (3u < M) C[3ul * (ulong)N + n] = c0.s3;
      if (4u < M) C[4ul * (ulong)N + n] = c0.s4;
      if (5u < M) C[5ul * (ulong)N + n] = c0.s5;
      if (6u < M) C[6ul * (ulong)N + n] = c0.s6;
      if (7u < M) C[7ul * (ulong)N + n] = c0.s7;
    }
  } else {
    const uint rbase = sg * 64u + lane;
    red[rbase + 0u * 8u] = c0.s0; red[rbase + 1u * 8u] = c0.s1;
    red[rbase + 2u * 8u] = c0.s2; red[rbase + 3u * 8u] = c0.s3;
    red[rbase + 4u * 8u] = c0.s4; red[rbase + 5u * 8u] = c0.s5;
    red[rbase + 6u * 8u] = c0.s6; red[rbase + 7u * 8u] = c0.s7;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (nb < nb_cnt && k_slice == 0u && n < N) {
      const uint sg0 = local_nb * k_par;
      for (uint r = 0u; r < M; ++r) {
        float s = red[sg0 * 64u + r * 8u + lane];
        for (uint ks = 1u; ks < k_par; ++ks) s += red[(sg0 + ks) * 64u + r * 8u + lane];
        C[(ulong)r * (ulong)N + n] = s;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_xmx_verify_matmul_w8_xe_m16(__global const uchar* __restrict__ W,
                                              __global const float* __restrict__ A,
                                              __global float* __restrict__ C,
                                              uint M,
                                              uint N,
                                              uint K,
                                              uint gs_shift,
                                              uint k_par) {
  __local uint As[2][2][2][2][64];
  __local float red[8 * 8 * 8];

  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint nb_per_wg = 8u / k_par;
  const uint local_nb = sg / k_par;
  const uint k_slice = sg - local_nb * k_par;
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb_safe = (nb < nb_cnt) ? nb : (nb_cnt - 1u);

  const uint gs = 32u << gs_shift;
  const uint k_pad = (K + gs - 1u) & ~(gs - 1u);
  const uint kb32 = k_pad >> 5;
  const uint num_kg = kb32 >> gs_shift;

  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 256ul;
  __global const uint* p1 = (__global const uint*)W;
  __global const ushort* p2 = (__global const ushort*)(W + p1_bytes);

  float8 c0 = (float8)(0.0f);
  float8 c1 = (float8)(0.0f);
  uint iter = 0u;
  for (uint kb0 = 0u; kb0 < kb32; kb0 += k_par) {
    const uint cbuf = iter & 1u;
    const uint kb = kb0 + k_slice;
    for (uint r = local_nb; r < 16u; r += nb_per_wg) {
      const uint mt = r >> 3;
      const uint r8 = r & 7u;
      if (r < M && kb < kb32) {
        mtp_xmx_stage_f32_row_to_f16(A, (ulong)r * (ulong)K, K, kb, lane,
                                     &As[cbuf][k_slice][mt][0][r8 * 8u],
                                     &As[cbuf][k_slice][mt][1][r8 * 8u]);
      } else {
        const uint col2 = (lane & 3u) << 1;
        if (lane < 4u) {
          As[cbuf][k_slice][mt][0][r8 * 8u + col2 + 0u] = 0u;
          As[cbuf][k_slice][mt][0][r8 * 8u + col2 + 1u] = 0u;
        } else {
          As[cbuf][k_slice][mt][1][r8 * 8u + col2 + 0u] = 0u;
          As[cbuf][k_slice][mt][1][r8 * 8u + col2 + 1u] = 0u;
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (nb < nb_cnt && kb < kb32) {
      const uint kg = kb >> gs_shift;
      const half sc = as_half(p2[soa_sg8_idx(nb_safe, kg, num_kg, lane)]);
      const uint8 w8 = intel_sub_group_block_read8(p1 + ((ulong)nb_safe * (ulong)kb32 + (ulong)kb) * 64ul);

      {
        const int8 b = (int8)(mtp_xmx_unpack_w8_scale(w8.s0, w8.s1, sc),
                              mtp_xmx_unpack_w8_scale(w8.s2, w8.s3, sc));
        int8 a = as_int8(intel_sub_group_block_read8(&As[cbuf][k_slice][0][0][0]));
        c0 = intel_sub_group_f16_f16_matrix_mad_k16(a, b, c0);
        a = as_int8(intel_sub_group_block_read8(&As[cbuf][k_slice][1][0][0]));
        c1 = intel_sub_group_f16_f16_matrix_mad_k16(a, b, c1);
      }
      {
        const int8 b = (int8)(mtp_xmx_unpack_w8_scale(w8.s4, w8.s5, sc),
                              mtp_xmx_unpack_w8_scale(w8.s6, w8.s7, sc));
        int8 a = as_int8(intel_sub_group_block_read8(&As[cbuf][k_slice][0][1][0]));
        c0 = intel_sub_group_f16_f16_matrix_mad_k16(a, b, c0);
        a = as_int8(intel_sub_group_block_read8(&As[cbuf][k_slice][1][1][0]));
        c1 = intel_sub_group_f16_f16_matrix_mad_k16(a, b, c1);
      }
    }
    ++iter;
  }

  const uint n = nb * 8u + lane;
  if (k_par == 1u) {
    if (nb < nb_cnt && n < N) {
      if (0u < M) C[0ul * (ulong)N + n] = c0.s0;
      if (1u < M) C[1ul * (ulong)N + n] = c0.s1;
      if (2u < M) C[2ul * (ulong)N + n] = c0.s2;
      if (3u < M) C[3ul * (ulong)N + n] = c0.s3;
      if (4u < M) C[4ul * (ulong)N + n] = c0.s4;
      if (5u < M) C[5ul * (ulong)N + n] = c0.s5;
      if (6u < M) C[6ul * (ulong)N + n] = c0.s6;
      if (7u < M) C[7ul * (ulong)N + n] = c0.s7;
      if (8u < M) C[8ul * (ulong)N + n] = c1.s0;
      if (9u < M) C[9ul * (ulong)N + n] = c1.s1;
      if (10u < M) C[10ul * (ulong)N + n] = c1.s2;
      if (11u < M) C[11ul * (ulong)N + n] = c1.s3;
      if (12u < M) C[12ul * (ulong)N + n] = c1.s4;
      if (13u < M) C[13ul * (ulong)N + n] = c1.s5;
      if (14u < M) C[14ul * (ulong)N + n] = c1.s6;
      if (15u < M) C[15ul * (ulong)N + n] = c1.s7;
    }
  } else {
    const uint rbase = sg * 64u + lane;
    const uint sg0 = local_nb * k_par;
    red[rbase + 0u * 8u] = c0.s0; red[rbase + 1u * 8u] = c0.s1;
    red[rbase + 2u * 8u] = c0.s2; red[rbase + 3u * 8u] = c0.s3;
    red[rbase + 4u * 8u] = c0.s4; red[rbase + 5u * 8u] = c0.s5;
    red[rbase + 6u * 8u] = c0.s6; red[rbase + 7u * 8u] = c0.s7;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (nb < nb_cnt && k_slice == 0u && n < N) {
      const uint r_lim = min(M, 8u);
      for (uint r = 0u; r < r_lim; ++r) {
        float s = red[sg0 * 64u + r * 8u + lane];
        for (uint ks = 1u; ks < k_par; ++ks) s += red[(sg0 + ks) * 64u + r * 8u + lane];
        C[(ulong)r * (ulong)N + n] = s;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (M > 8u) {
      red[rbase + 0u * 8u] = c1.s0; red[rbase + 1u * 8u] = c1.s1;
      red[rbase + 2u * 8u] = c1.s2; red[rbase + 3u * 8u] = c1.s3;
      red[rbase + 4u * 8u] = c1.s4; red[rbase + 5u * 8u] = c1.s5;
      red[rbase + 6u * 8u] = c1.s6; red[rbase + 7u * 8u] = c1.s7;
      barrier(CLK_LOCAL_MEM_FENCE);
      if (nb < nb_cnt && k_slice == 0u && n < N) {
        const uint r_lim = min(M - 8u, 8u);
        for (uint r = 0u; r < r_lim; ++r) {
          float s = red[sg0 * 64u + r * 8u + lane];
          for (uint ks = 1u; ks < k_par; ++ks) s += red[(sg0 + ks) * 64u + r * 8u + lane];
          C[(ulong)(8u + r) * (ulong)N + n] = s;
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_eu_gate_up_swiglu_w4_xe_xmx(
    __global const uchar* __restrict__ W_gate_exps,
    __global const uchar* __restrict__ W_up_exps,
    uint gs_shift,
    uint has_zp,
    ulong gate_stride,
    ulong up_stride,
    __global const uint* __restrict__ unique_expert_ids,
    __global const uint* __restrict__ unique_pair_offsets,
    __global const uint* __restrict__ unique_pair_counts,
    __global const uint* __restrict__ sorted_token_ids,
    __global const uint* __restrict__ num_unique_dev,
    __global const float* __restrict__ X,
    __global float* __restrict__ mid_out,
    uint inter_dim,
    uint hidden_size,
    uint k_par) {
  __local uint As[2][2][2][64];   // 2 KiB: [cbuf][k_slice=0..1][lo/hi][8x8]
  __local float red_g[8 * 8 * 8]; // 2 KiB
  __local float red_u[8 * 8 * 8]; // 2 KiB

  const uint u_idx = get_group_id(1);
  if (u_idx >= num_unique_dev[0]) return;

  const uint sg = get_sub_group_id();        // 0..7 (local_x = 64)
  const uint lane = get_sub_group_local_id();
  const uint nb_per_wg = 8u / k_par;
  const uint local_nb = sg / k_par;
  const uint k_slice = sg - local_nb * k_par;
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;
  const uint nb_cnt = (inter_dim + 7u) >> 3;
  const uint nb_safe = (nb < nb_cnt) ? nb : (nb_cnt - 1u);
  const uint n = nb * 8u + lane;

  const uint e = unique_expert_ids[u_idx];
  const uint p0 = unique_pair_offsets[u_idx];
  const uint total_cnt = unique_pair_counts[u_idx];
  __global const uchar* wg_ptr = W_gate_exps + (ulong)e * gate_stride;
  __global const uchar* wu_ptr = W_up_exps + (ulong)e * up_stride;

  const uint gs = 32u << gs_shift;
  const uint k_pad = (hidden_size + gs - 1u) & ~(gs - 1u);
  const uint kb32 = k_pad >> 5;
  const uint num_kg = kb32 >> gs_shift;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)num_kg * 16ul;

  __global const uint* gp1 = (__global const uint*)wg_ptr;
  __global const ushort* gp2 = (__global const ushort*)(wg_ptr + p1_bytes);
  __global const ushort* gp3 = (__global const ushort*)(wg_ptr + p1_bytes + p2_bytes);
  __global const uint* up1 = (__global const uint*)wu_ptr;
  __global const ushort* up2 = (__global const ushort*)(wu_ptr + p1_bytes);
  __global const ushort* up3 = (__global const ushort*)(wu_ptr + p1_bytes + p2_bytes);

  for (uint j_base = 0u; j_base < total_cnt; j_base += 8u) {
    const uint cnt = min(8u, total_cnt - j_base);
    float8 g0 = (float8)(0.0f);
    float8 u0 = (float8)(0.0f);

    uint iter = 0u;
    for (uint kb0 = 0u; kb0 < kb32; kb0 += k_par) {
      const uint cbuf = iter & 1u;
      const uint kb = kb0 + k_slice;
      for (uint r = local_nb; r < 8u; r += nb_per_wg) {
        if (r < cnt && kb < kb32) {
          const uint tok = sorted_token_ids[p0 + j_base + r];
          mtp_xmx_stage_f32_row_to_f16(X, (ulong)tok * (ulong)hidden_size, hidden_size, kb, lane,
                                       &As[cbuf][k_slice][0][r * 8u],
                                       &As[cbuf][k_slice][1][r * 8u]);
        } else {
          const uint col2 = (lane & 3u) << 1;
          if (lane < 4u) {
            As[cbuf][k_slice][0][r * 8u + col2 + 0u] = 0u;
            As[cbuf][k_slice][0][r * 8u + col2 + 1u] = 0u;
          } else {
            As[cbuf][k_slice][1][r * 8u + col2 + 0u] = 0u;
            As[cbuf][k_slice][1][r * 8u + col2 + 1u] = 0u;
          }
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);

      if (nb < nb_cnt && kb < kb32) {
        const uint kg = kb >> gs_shift;
        const ulong sidx = soa_sg8_idx(nb_safe, kg, num_kg, lane);
        const ulong woff = ((ulong)nb_safe * (ulong)kb32 + (ulong)kb) * 32ul;

        const ushort g_sw = gp2[sidx];
        const half g_sc = (has_zp == 2u) ? (half)decode_w4_sw_scale(g_sw) : as_half(g_sw);
        const half g_bias = (has_zp == 2u) ? (half)(-decode_w4_sw_zero(g_sw) * (float)g_sc)
                                           : (has_zp ? (half)(-(float)as_half(gp3[sidx]))
                                                     : (half)(-8.0f * (float)g_sc));
        const uint4 gw = intel_sub_group_block_read4(gp1 + woff);

        const ushort u_sw = up2[sidx];
        const half u_sc = (has_zp == 2u) ? (half)decode_w4_sw_scale(u_sw) : as_half(u_sw);
        const half u_bias = (has_zp == 2u) ? (half)(-decode_w4_sw_zero(u_sw) * (float)u_sc)
                                           : (has_zp ? (half)(-(float)as_half(up3[sidx]))
                                                     : (half)(-8.0f * (float)u_sc));
        const uint4 uw = intel_sub_group_block_read4(up1 + woff);

        {
          const int8 a = as_int8(intel_sub_group_block_read8(&As[cbuf][k_slice][0][0]));
          const int8 gb = (int8)(mtp_xmx_unpack_w4_affine(gw.x, g_sc, g_bias),
                                 mtp_xmx_unpack_w4_affine(gw.y, g_sc, g_bias));
          g0 = intel_sub_group_f16_f16_matrix_mad_k16(a, gb, g0);
          const int8 ub = (int8)(mtp_xmx_unpack_w4_affine(uw.x, u_sc, u_bias),
                                 mtp_xmx_unpack_w4_affine(uw.y, u_sc, u_bias));
          u0 = intel_sub_group_f16_f16_matrix_mad_k16(a, ub, u0);
        }
        {
          const int8 a = as_int8(intel_sub_group_block_read8(&As[cbuf][k_slice][1][0]));
          const int8 gb = (int8)(mtp_xmx_unpack_w4_affine(gw.z, g_sc, g_bias),
                                 mtp_xmx_unpack_w4_affine(gw.w, g_sc, g_bias));
          g0 = intel_sub_group_f16_f16_matrix_mad_k16(a, gb, g0);
          const int8 ub = (int8)(mtp_xmx_unpack_w4_affine(uw.z, u_sc, u_bias),
                                 mtp_xmx_unpack_w4_affine(uw.w, u_sc, u_bias));
          u0 = intel_sub_group_f16_f16_matrix_mad_k16(a, ub, u0);
        }
      }
      ++iter;
    }

    if (k_par == 1u) {
      if (nb < nb_cnt && n < inter_dim) {
        if (0u < cnt) mid_out[(ulong)(p0 + j_base + 0u) * (ulong)inter_dim + n] = mtp_silu(g0.s0) * u0.s0;
        if (1u < cnt) mid_out[(ulong)(p0 + j_base + 1u) * (ulong)inter_dim + n] = mtp_silu(g0.s1) * u0.s1;
        if (2u < cnt) mid_out[(ulong)(p0 + j_base + 2u) * (ulong)inter_dim + n] = mtp_silu(g0.s2) * u0.s2;
        if (3u < cnt) mid_out[(ulong)(p0 + j_base + 3u) * (ulong)inter_dim + n] = mtp_silu(g0.s3) * u0.s3;
        if (4u < cnt) mid_out[(ulong)(p0 + j_base + 4u) * (ulong)inter_dim + n] = mtp_silu(g0.s4) * u0.s4;
        if (5u < cnt) mid_out[(ulong)(p0 + j_base + 5u) * (ulong)inter_dim + n] = mtp_silu(g0.s5) * u0.s5;
        if (6u < cnt) mid_out[(ulong)(p0 + j_base + 6u) * (ulong)inter_dim + n] = mtp_silu(g0.s6) * u0.s6;
        if (7u < cnt) mid_out[(ulong)(p0 + j_base + 7u) * (ulong)inter_dim + n] = mtp_silu(g0.s7) * u0.s7;
      }
    } else {
      const uint rbase = sg * 64u + lane;
      red_g[rbase + 0u * 8u] = g0.s0; red_u[rbase + 0u * 8u] = u0.s0;
      red_g[rbase + 1u * 8u] = g0.s1; red_u[rbase + 1u * 8u] = u0.s1;
      red_g[rbase + 2u * 8u] = g0.s2; red_u[rbase + 2u * 8u] = u0.s2;
      red_g[rbase + 3u * 8u] = g0.s3; red_u[rbase + 3u * 8u] = u0.s3;
      red_g[rbase + 4u * 8u] = g0.s4; red_u[rbase + 4u * 8u] = u0.s4;
      red_g[rbase + 5u * 8u] = g0.s5; red_u[rbase + 5u * 8u] = u0.s5;
      red_g[rbase + 6u * 8u] = g0.s6; red_u[rbase + 6u * 8u] = u0.s6;
      red_g[rbase + 7u * 8u] = g0.s7; red_u[rbase + 7u * 8u] = u0.s7;
      barrier(CLK_LOCAL_MEM_FENCE);
      if (nb < nb_cnt && k_slice == 0u && n < inter_dim) {
        const uint sg0 = local_nb * k_par;
        for (uint j = 0u; j < cnt; ++j) {
          float gv = red_g[sg0 * 64u + j * 8u + lane];
          float uv = red_u[sg0 * 64u + j * 8u + lane];
          for (uint ks = 1u; ks < k_par; ++ks) {
            gv += red_g[(sg0 + ks) * 64u + j * 8u + lane];
            uv += red_u[(sg0 + ks) * 64u + j * 8u + lane];
          }
          mid_out[(ulong)(p0 + j_base + j) * (ulong)inter_dim + n] = mtp_silu(gv) * uv;
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (j_base + 8u < total_cnt) {
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_eu_down_w4_xe_xmx(
    __global const uchar* __restrict__ W_down_exps,
    uint gs_shift,
    uint has_zp,
    ulong down_stride,
    __global const uint* __restrict__ unique_expert_ids,
    __global const uint* __restrict__ unique_pair_offsets,
    __global const uint* __restrict__ unique_pair_counts,
    __global const uint* __restrict__ num_unique_dev,
    __global const float* __restrict__ mid_in,
    __global float* __restrict__ exp_out,
    uint hidden_size,
    uint inter_dim,
    uint k_par) {
  __local uint As[2][2][2][64];   // 2 KiB
  __local float red[8 * 8 * 8];   // 2 KiB

  const uint u_idx = get_group_id(1);
  if (u_idx >= num_unique_dev[0]) return;

  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint nb_per_wg = 8u / k_par;
  const uint local_nb = sg / k_par;
  const uint k_slice = sg - local_nb * k_par;
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;
  const uint nb_cnt = (hidden_size + 7u) >> 3;
  const uint nb_safe = (nb < nb_cnt) ? nb : (nb_cnt - 1u);
  const uint n = nb * 8u + lane;

  const uint e = unique_expert_ids[u_idx];
  const uint p0 = unique_pair_offsets[u_idx];
  const uint total_cnt = unique_pair_counts[u_idx];
  __global const uchar* wd_ptr = W_down_exps + (ulong)e * down_stride;

  const uint gs = 32u << gs_shift;
  const uint k_pad = (inter_dim + gs - 1u) & ~(gs - 1u);
  const uint kb32 = k_pad >> 5;
  const uint num_kg = kb32 >> gs_shift;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)num_kg * 16ul;

  __global const uint* dp1 = (__global const uint*)wd_ptr;
  __global const ushort* dp2 = (__global const ushort*)(wd_ptr + p1_bytes);
  __global const ushort* dp3 = (__global const ushort*)(wd_ptr + p1_bytes + p2_bytes);

  for (uint j_base = 0u; j_base < total_cnt; j_base += 8u) {
    const uint cnt = min(8u, total_cnt - j_base);
    float8 c0 = (float8)(0.0f);

    uint iter = 0u;
    for (uint kb0 = 0u; kb0 < kb32; kb0 += k_par) {
      const uint cbuf = iter & 1u;
      const uint kb = kb0 + k_slice;
      for (uint r = local_nb; r < 8u; r += nb_per_wg) {
        if (r < cnt && kb < kb32) {
          mtp_xmx_stage_f32_row_to_f16(mid_in, (ulong)(p0 + j_base + r) * (ulong)inter_dim,
                                       inter_dim, kb, lane,
                                       &As[cbuf][k_slice][0][r * 8u],
                                       &As[cbuf][k_slice][1][r * 8u]);
        } else {
          const uint col2 = (lane & 3u) << 1;
          if (lane < 4u) {
            As[cbuf][k_slice][0][r * 8u + col2 + 0u] = 0u;
            As[cbuf][k_slice][0][r * 8u + col2 + 1u] = 0u;
          } else {
            As[cbuf][k_slice][1][r * 8u + col2 + 0u] = 0u;
            As[cbuf][k_slice][1][r * 8u + col2 + 1u] = 0u;
          }
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);

      if (nb < nb_cnt && kb < kb32) {
        const uint kg = kb >> gs_shift;
        const ulong sidx = soa_sg8_idx(nb_safe, kg, num_kg, lane);
        const ushort d_sw = dp2[sidx];
        const half sc = (has_zp == 2u) ? (half)decode_w4_sw_scale(d_sw) : as_half(d_sw);
        const half bias = (has_zp == 2u) ? (half)(-decode_w4_sw_zero(d_sw) * (float)sc)
                                         : (has_zp ? (half)(-(float)as_half(dp3[sidx]))
                                                   : (half)(-8.0f * (float)sc));
        const uint4 w4 = intel_sub_group_block_read4(dp1 + ((ulong)nb_safe * (ulong)kb32 + (ulong)kb) * 32ul);

        const int8 blo = (int8)(mtp_xmx_unpack_w4_affine(w4.x, sc, bias),
                                mtp_xmx_unpack_w4_affine(w4.y, sc, bias));
        const int8 a_lo = as_int8(intel_sub_group_block_read8(&As[cbuf][k_slice][0][0]));
        c0 = intel_sub_group_f16_f16_matrix_mad_k16(a_lo, blo, c0);

        const int8 bhi = (int8)(mtp_xmx_unpack_w4_affine(w4.z, sc, bias),
                                mtp_xmx_unpack_w4_affine(w4.w, sc, bias));
        const int8 a_hi = as_int8(intel_sub_group_block_read8(&As[cbuf][k_slice][1][0]));
        c0 = intel_sub_group_f16_f16_matrix_mad_k16(a_hi, bhi, c0);
      }
      ++iter;
    }

    if (k_par == 1u) {
      if (nb < nb_cnt && n < hidden_size) {
        if (0u < cnt) exp_out[(ulong)(p0 + j_base + 0u) * (ulong)hidden_size + n] = c0.s0;
        if (1u < cnt) exp_out[(ulong)(p0 + j_base + 1u) * (ulong)hidden_size + n] = c0.s1;
        if (2u < cnt) exp_out[(ulong)(p0 + j_base + 2u) * (ulong)hidden_size + n] = c0.s2;
        if (3u < cnt) exp_out[(ulong)(p0 + j_base + 3u) * (ulong)hidden_size + n] = c0.s3;
        if (4u < cnt) exp_out[(ulong)(p0 + j_base + 4u) * (ulong)hidden_size + n] = c0.s4;
        if (5u < cnt) exp_out[(ulong)(p0 + j_base + 5u) * (ulong)hidden_size + n] = c0.s5;
        if (6u < cnt) exp_out[(ulong)(p0 + j_base + 6u) * (ulong)hidden_size + n] = c0.s6;
        if (7u < cnt) exp_out[(ulong)(p0 + j_base + 7u) * (ulong)hidden_size + n] = c0.s7;
      }
    } else {
      const uint rbase = sg * 64u + lane;
      red[rbase + 0u * 8u] = c0.s0; red[rbase + 1u * 8u] = c0.s1;
      red[rbase + 2u * 8u] = c0.s2; red[rbase + 3u * 8u] = c0.s3;
      red[rbase + 4u * 8u] = c0.s4; red[rbase + 5u * 8u] = c0.s5;
      red[rbase + 6u * 8u] = c0.s6; red[rbase + 7u * 8u] = c0.s7;
      barrier(CLK_LOCAL_MEM_FENCE);
      if (nb < nb_cnt && k_slice == 0u && n < hidden_size) {
        const uint sg0 = local_nb * k_par;
        for (uint j = 0u; j < cnt; ++j) {
          float s = red[sg0 * 64u + j * 8u + lane];
          for (uint ks = 1u; ks < k_par; ++ks) s += red[(sg0 + ks) * 64u + j * 8u + lane];
          exp_out[(ulong)(p0 + j_base + j) * (ulong)hidden_size + n] = s;
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (j_base + 8u < total_cnt) {
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_eu_gate_up_swiglu_w8_xe_xmx(
    __global const uchar* __restrict__ W_gate_exps,
    __global const uchar* __restrict__ W_up_exps,
    uint gs_shift,
    ulong gate_stride,
    ulong up_stride,
    __global const uint* __restrict__ unique_expert_ids,
    __global const uint* __restrict__ unique_pair_offsets,
    __global const uint* __restrict__ unique_pair_counts,
    __global const uint* __restrict__ sorted_token_ids,
    __global const uint* __restrict__ num_unique_dev,
    __global const float* __restrict__ X,
    __global float* __restrict__ mid_out,
    uint inter_dim,
    uint hidden_size,
    uint k_par) {
  __local uint As[2][2][2][64];
  __local float red_g[8 * 8 * 8];
  __local float red_u[8 * 8 * 8];

  const uint u_idx = get_group_id(1);
  if (u_idx >= num_unique_dev[0]) return;

  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint nb_per_wg = 8u / k_par;
  const uint local_nb = sg / k_par;
  const uint k_slice = sg - local_nb * k_par;
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;
  const uint nb_cnt = (inter_dim + 7u) >> 3;
  const uint nb_safe = (nb < nb_cnt) ? nb : (nb_cnt - 1u);
  const uint n = nb * 8u + lane;

  const uint e = unique_expert_ids[u_idx];
  const uint p0 = unique_pair_offsets[u_idx];
  const uint total_cnt = unique_pair_counts[u_idx];
  __global const uchar* wg_ptr = W_gate_exps + (ulong)e * gate_stride;
  __global const uchar* wu_ptr = W_up_exps + (ulong)e * up_stride;

  const uint gs = 32u << gs_shift;
  const uint k_pad = (hidden_size + gs - 1u) & ~(gs - 1u);
  const uint kb32 = k_pad >> 5;
  const uint num_kg = kb32 >> gs_shift;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 256ul;

  __global const uint* gp1 = (__global const uint*)wg_ptr;
  __global const ushort* gp2 = (__global const ushort*)(wg_ptr + p1_bytes);
  __global const uint* up1 = (__global const uint*)wu_ptr;
  __global const ushort* up2 = (__global const ushort*)(wu_ptr + p1_bytes);

  for (uint j_base = 0u; j_base < total_cnt; j_base += 8u) {
    const uint cnt = min(8u, total_cnt - j_base);
    float8 g0 = (float8)(0.0f);
    float8 u0 = (float8)(0.0f);

    uint iter = 0u;
    for (uint kb0 = 0u; kb0 < kb32; kb0 += k_par) {
      const uint cbuf = iter & 1u;
      const uint kb = kb0 + k_slice;
      for (uint r = local_nb; r < 8u; r += nb_per_wg) {
        if (r < cnt && kb < kb32) {
          const uint tok = sorted_token_ids[p0 + j_base + r];
          mtp_xmx_stage_f32_row_to_f16(X, (ulong)tok * (ulong)hidden_size, hidden_size, kb, lane,
                                       &As[cbuf][k_slice][0][r * 8u],
                                       &As[cbuf][k_slice][1][r * 8u]);
        } else {
          const uint col2 = (lane & 3u) << 1;
          if (lane < 4u) {
            As[cbuf][k_slice][0][r * 8u + col2 + 0u] = 0u;
            As[cbuf][k_slice][0][r * 8u + col2 + 1u] = 0u;
          } else {
            As[cbuf][k_slice][1][r * 8u + col2 + 0u] = 0u;
            As[cbuf][k_slice][1][r * 8u + col2 + 1u] = 0u;
          }
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);

      if (nb < nb_cnt && kb < kb32) {
        const uint kg = kb >> gs_shift;
        const ulong sidx = soa_sg8_idx(nb_safe, kg, num_kg, lane);
        const ulong woff = ((ulong)nb_safe * (ulong)kb32 + (ulong)kb) * 64ul;
        const int8 a_lo = as_int8(intel_sub_group_block_read8(&As[cbuf][k_slice][0][0]));
        const int8 a_hi = as_int8(intel_sub_group_block_read8(&As[cbuf][k_slice][1][0]));
        {
          const half sc = as_half(gp2[sidx]);
          const uint8 w8 = intel_sub_group_block_read8(gp1 + woff);
          const int8 blo = (int8)(mtp_xmx_unpack_w8_scale(w8.s0, w8.s1, sc),
                                  mtp_xmx_unpack_w8_scale(w8.s2, w8.s3, sc));
          g0 = intel_sub_group_f16_f16_matrix_mad_k16(a_lo, blo, g0);
          const int8 bhi = (int8)(mtp_xmx_unpack_w8_scale(w8.s4, w8.s5, sc),
                                  mtp_xmx_unpack_w8_scale(w8.s6, w8.s7, sc));
          g0 = intel_sub_group_f16_f16_matrix_mad_k16(a_hi, bhi, g0);
        }
        {
          const half sc = as_half(up2[sidx]);
          const uint8 w8 = intel_sub_group_block_read8(up1 + woff);
          const int8 blo = (int8)(mtp_xmx_unpack_w8_scale(w8.s0, w8.s1, sc),
                                  mtp_xmx_unpack_w8_scale(w8.s2, w8.s3, sc));
          u0 = intel_sub_group_f16_f16_matrix_mad_k16(a_lo, blo, u0);
          const int8 bhi = (int8)(mtp_xmx_unpack_w8_scale(w8.s4, w8.s5, sc),
                                  mtp_xmx_unpack_w8_scale(w8.s6, w8.s7, sc));
          u0 = intel_sub_group_f16_f16_matrix_mad_k16(a_hi, bhi, u0);
        }
      }
      ++iter;
    }

    if (k_par == 1u) {
      if (nb < nb_cnt && n < inter_dim) {
        if (0u < cnt) mid_out[(ulong)(p0 + j_base + 0u) * (ulong)inter_dim + n] = mtp_silu(g0.s0) * u0.s0;
        if (1u < cnt) mid_out[(ulong)(p0 + j_base + 1u) * (ulong)inter_dim + n] = mtp_silu(g0.s1) * u0.s1;
        if (2u < cnt) mid_out[(ulong)(p0 + j_base + 2u) * (ulong)inter_dim + n] = mtp_silu(g0.s2) * u0.s2;
        if (3u < cnt) mid_out[(ulong)(p0 + j_base + 3u) * (ulong)inter_dim + n] = mtp_silu(g0.s3) * u0.s3;
        if (4u < cnt) mid_out[(ulong)(p0 + j_base + 4u) * (ulong)inter_dim + n] = mtp_silu(g0.s4) * u0.s4;
        if (5u < cnt) mid_out[(ulong)(p0 + j_base + 5u) * (ulong)inter_dim + n] = mtp_silu(g0.s5) * u0.s5;
        if (6u < cnt) mid_out[(ulong)(p0 + j_base + 6u) * (ulong)inter_dim + n] = mtp_silu(g0.s6) * u0.s6;
        if (7u < cnt) mid_out[(ulong)(p0 + j_base + 7u) * (ulong)inter_dim + n] = mtp_silu(g0.s7) * u0.s7;
      }
    } else {
      const uint rbase = sg * 64u + lane;
      red_g[rbase + 0u * 8u] = g0.s0; red_u[rbase + 0u * 8u] = u0.s0;
      red_g[rbase + 1u * 8u] = g0.s1; red_u[rbase + 1u * 8u] = u0.s1;
      red_g[rbase + 2u * 8u] = g0.s2; red_u[rbase + 2u * 8u] = u0.s2;
      red_g[rbase + 3u * 8u] = g0.s3; red_u[rbase + 3u * 8u] = u0.s3;
      red_g[rbase + 4u * 8u] = g0.s4; red_u[rbase + 4u * 8u] = u0.s4;
      red_g[rbase + 5u * 8u] = g0.s5; red_u[rbase + 5u * 8u] = u0.s5;
      red_g[rbase + 6u * 8u] = g0.s6; red_u[rbase + 6u * 8u] = u0.s6;
      red_g[rbase + 7u * 8u] = g0.s7; red_u[rbase + 7u * 8u] = u0.s7;
      barrier(CLK_LOCAL_MEM_FENCE);
      if (nb < nb_cnt && k_slice == 0u && n < inter_dim) {
        const uint sg0 = local_nb * k_par;
        for (uint j = 0u; j < cnt; ++j) {
          float gv = red_g[sg0 * 64u + j * 8u + lane];
          float uv = red_u[sg0 * 64u + j * 8u + lane];
          for (uint ks = 1u; ks < k_par; ++ks) {
            gv += red_g[(sg0 + ks) * 64u + j * 8u + lane];
            uv += red_u[(sg0 + ks) * 64u + j * 8u + lane];
          }
          mid_out[(ulong)(p0 + j_base + j) * (ulong)inter_dim + n] = mtp_silu(gv) * uv;
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (j_base + 8u < total_cnt) {
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_eu_down_w8_xe_xmx(
    __global const uchar* __restrict__ W_down_exps,
    uint gs_shift,
    ulong down_stride,
    __global const uint* __restrict__ unique_expert_ids,
    __global const uint* __restrict__ unique_pair_offsets,
    __global const uint* __restrict__ unique_pair_counts,
    __global const uint* __restrict__ num_unique_dev,
    __global const float* __restrict__ mid_in,
    __global float* __restrict__ exp_out,
    uint hidden_size,
    uint inter_dim,
    uint k_par) {
  __local uint As[2][2][2][64];
  __local float red[8 * 8 * 8];

  const uint u_idx = get_group_id(1);
  if (u_idx >= num_unique_dev[0]) return;

  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint nb_per_wg = 8u / k_par;
  const uint local_nb = sg / k_par;
  const uint k_slice = sg - local_nb * k_par;
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;
  const uint nb_cnt = (hidden_size + 7u) >> 3;
  const uint nb_safe = (nb < nb_cnt) ? nb : (nb_cnt - 1u);
  const uint n = nb * 8u + lane;

  const uint e = unique_expert_ids[u_idx];
  const uint p0 = unique_pair_offsets[u_idx];
  const uint total_cnt = unique_pair_counts[u_idx];
  __global const uchar* wd_ptr = W_down_exps + (ulong)e * down_stride;

  const uint gs = 32u << gs_shift;
  const uint k_pad = (inter_dim + gs - 1u) & ~(gs - 1u);
  const uint kb32 = k_pad >> 5;
  const uint num_kg = kb32 >> gs_shift;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 256ul;

  __global const uint* dp1 = (__global const uint*)wd_ptr;
  __global const ushort* dp2 = (__global const ushort*)(wd_ptr + p1_bytes);

  for (uint j_base = 0u; j_base < total_cnt; j_base += 8u) {
    const uint cnt = min(8u, total_cnt - j_base);
    float8 c0 = (float8)(0.0f);

    uint iter = 0u;
    for (uint kb0 = 0u; kb0 < kb32; kb0 += k_par) {
      const uint cbuf = iter & 1u;
      const uint kb = kb0 + k_slice;
      for (uint r = local_nb; r < 8u; r += nb_per_wg) {
        if (r < cnt && kb < kb32) {
          mtp_xmx_stage_f32_row_to_f16(mid_in, (ulong)(p0 + j_base + r) * (ulong)inter_dim,
                                       inter_dim, kb, lane,
                                       &As[cbuf][k_slice][0][r * 8u],
                                       &As[cbuf][k_slice][1][r * 8u]);
        } else {
          const uint col2 = (lane & 3u) << 1;
          if (lane < 4u) {
            As[cbuf][k_slice][0][r * 8u + col2 + 0u] = 0u;
            As[cbuf][k_slice][0][r * 8u + col2 + 1u] = 0u;
          } else {
            As[cbuf][k_slice][1][r * 8u + col2 + 0u] = 0u;
            As[cbuf][k_slice][1][r * 8u + col2 + 1u] = 0u;
          }
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);

      if (nb < nb_cnt && kb < kb32) {
        const uint kg = kb >> gs_shift;
        const half sc = as_half(dp2[soa_sg8_idx(nb_safe, kg, num_kg, lane)]);
        const uint8 w8 = intel_sub_group_block_read8(dp1 + ((ulong)nb_safe * (ulong)kb32 + (ulong)kb) * 64ul);

        const int8 blo = (int8)(mtp_xmx_unpack_w8_scale(w8.s0, w8.s1, sc),
                                mtp_xmx_unpack_w8_scale(w8.s2, w8.s3, sc));
        const int8 a_lo = as_int8(intel_sub_group_block_read8(&As[cbuf][k_slice][0][0]));
        c0 = intel_sub_group_f16_f16_matrix_mad_k16(a_lo, blo, c0);

        const int8 bhi = (int8)(mtp_xmx_unpack_w8_scale(w8.s4, w8.s5, sc),
                                mtp_xmx_unpack_w8_scale(w8.s6, w8.s7, sc));
        const int8 a_hi = as_int8(intel_sub_group_block_read8(&As[cbuf][k_slice][1][0]));
        c0 = intel_sub_group_f16_f16_matrix_mad_k16(a_hi, bhi, c0);
      }
      ++iter;
    }

    if (k_par == 1u) {
      if (nb < nb_cnt && n < hidden_size) {
        if (0u < cnt) exp_out[(ulong)(p0 + j_base + 0u) * (ulong)hidden_size + n] = c0.s0;
        if (1u < cnt) exp_out[(ulong)(p0 + j_base + 1u) * (ulong)hidden_size + n] = c0.s1;
        if (2u < cnt) exp_out[(ulong)(p0 + j_base + 2u) * (ulong)hidden_size + n] = c0.s2;
        if (3u < cnt) exp_out[(ulong)(p0 + j_base + 3u) * (ulong)hidden_size + n] = c0.s3;
        if (4u < cnt) exp_out[(ulong)(p0 + j_base + 4u) * (ulong)hidden_size + n] = c0.s4;
        if (5u < cnt) exp_out[(ulong)(p0 + j_base + 5u) * (ulong)hidden_size + n] = c0.s5;
        if (6u < cnt) exp_out[(ulong)(p0 + j_base + 6u) * (ulong)hidden_size + n] = c0.s6;
        if (7u < cnt) exp_out[(ulong)(p0 + j_base + 7u) * (ulong)hidden_size + n] = c0.s7;
      }
    } else {
      const uint rbase = sg * 64u + lane;
      red[rbase + 0u * 8u] = c0.s0; red[rbase + 1u * 8u] = c0.s1;
      red[rbase + 2u * 8u] = c0.s2; red[rbase + 3u * 8u] = c0.s3;
      red[rbase + 4u * 8u] = c0.s4; red[rbase + 5u * 8u] = c0.s5;
      red[rbase + 6u * 8u] = c0.s6; red[rbase + 7u * 8u] = c0.s7;
      barrier(CLK_LOCAL_MEM_FENCE);
      if (nb < nb_cnt && k_slice == 0u && n < hidden_size) {
        const uint sg0 = local_nb * k_par;
        for (uint j = 0u; j < cnt; ++j) {
          float s = red[sg0 * 64u + j * 8u + lane];
          for (uint ks = 1u; ks < k_par; ++ks) s += red[(sg0 + ks) * 64u + j * 8u + lane];
          exp_out[(ulong)(p0 + j_base + j) * (ulong)hidden_size + n] = s;
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (j_base + 8u < total_cnt) {
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }
}


// BEGIN_V18_T04_VERIFY_KERNELS
// ============================================================================
// ARCJet v1.8 Kernel Speed Optimization: High-Bandwidth Zero-Spill M=1..4 &
// M=1..8 SIMT Dense (FP16/W8/W4/IQ4_XS/Q4_K/Q5_K/Q6_K), Fused HC Down/Up
// (W4/W8/Q5_K/Q6_K + FP16inj), and Double-Buffered L1+L3-Cached V4 MoE
// (W4/IQ4_XS/Q4_K) with Partial Intermediate Width (inter_active <= inter_full).
// ============================================================================

#include "xe_mtp_v18_macros.h"

// --- 1A. FP16_XE Single-Pass M=1..4 Fast Path, M=1..8, & Wide M<=12 MatMul (0 spills) ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_small_m_matmul_fp16_xe_m4_v18(__global const uchar* __restrict__ W,
                                                __global const float* __restrict__ A,
                                                __global float* __restrict__ C,
                                                uint M, uint N, uint K,
                                                uint gs_shift, uint has_zp, uint k_par) {
  (void)gs_shift; (void)has_zp;
  __local float red[16 * 4 * 8];
  if (get_local_size(0) > 128u) return;
  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint total_sgs = get_local_size(0) >> 3;
  const uint nb_per_wg = total_sgs / k_par;
  const uint local_nb = sg_id / k_par;
  const uint k_slice = sg_id - local_nb * k_par;
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint n = nb * 8u + lane;
  const uint cnt = min(4u, M);
  float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
  MTP_V18_FP16_M4_BODY(W, A, cnt, nb_cnt, nb, lane, K, k_slice, k_par, r0, r1, r2, r3);
  MTP_V18_REDUCE_STORE_4(red, sg_id, lane, local_nb, k_slice, k_par, (nb < nb_cnt), n, N,
                         C, cnt, r0, r1, r2, r3);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_small_m_matmul_fp16_xe_v18(__global const uchar* __restrict__ W,
                                             __global const float* __restrict__ A,
                                             __global float* __restrict__ C,
                                             uint M, uint N, uint K,
                                             uint gs_shift, uint has_zp, uint k_par) {
  (void)gs_shift; (void)has_zp;
  __local float red[16 * 4 * 8];
  if (get_local_size(0) > 128u) return;
  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint total_sgs = get_local_size(0) >> 3;
  const uint nb_per_wg = total_sgs / k_par;
  const uint local_nb = sg_id / k_par;
  const uint k_slice = sg_id - local_nb * k_par;
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint n = nb * 8u + lane;
  const uint cnt = min(8u, M);
  float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
  float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
  MTP_V18_FP16_CHUNK8_BODY(W, A, cnt, nb_cnt, nb, lane, K, k_slice, k_par,
                           r0, r1, r2, r3, r4, r5, r6, r7);
  MTP_V18_REDUCE_STORE_8(red, sg_id, lane, local_nb, k_slice, k_par, (nb < nb_cnt), n, N,
                         C, cnt, r0, r1, r2, r3, r4, r5, r6, r7);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_small_m_matmul_wide_fp16_xe_v18(__global const uchar* __restrict__ W,
                                                  __global const float* __restrict__ A,
                                                  __global float* __restrict__ C,
                                                  uint M, uint N, uint K,
                                                  uint gs_shift, uint has_zp, uint k_par) {
  (void)gs_shift; (void)has_zp;
  __local float red[16 * 4 * 8];
  if (get_local_size(0) > 128u) return;
  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint total_sgs = get_local_size(0) >> 3;
  const uint nb_per_wg = total_sgs / k_par;
  const uint local_nb = sg_id / k_par;
  const uint k_slice = sg_id - local_nb * k_par;
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint n = nb * 8u + lane;
  for (uint j0 = 0u; j0 < M; j0 += 12u) {
    const uint cnt = min(12u, M - j0);
    __global const float* Ac = A + (ulong)j0 * (ulong)K;
    __global float* Cc = C + (ulong)j0 * (ulong)N;
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
    float r8 = 0.0f, r9 = 0.0f, r10 = 0.0f, r11 = 0.0f;
    MTP_V18_FP16_CHUNK12_BODY(W, Ac, cnt, nb_cnt, nb, lane, K, k_slice, k_par,
                              r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11);
    MTP_V18_REDUCE_STORE_12(red, sg_id, lane, local_nb, k_slice, k_par, (nb < nb_cnt), n, N,
                            Cc, cnt, r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11);
  }
}

// --- 1B. W4_XE (Sym & Asym, g32 & g128) M=1..4, M=1..8, & Wide M<=12 MatMul (0 spills) ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_small_m_matmul_w4_xe_m4_v18(__global const uchar* __restrict__ W,
                                              __global const float* __restrict__ A,
                                              __global float* __restrict__ C,
                                              uint M, uint N, uint K,
                                              uint gs_shift, uint has_zp, uint k_par) {
  __local float red[16 * 4 * 8];
  if (get_local_size(0) > 128u) return;
  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint total_sgs = get_local_size(0) >> 3;
  const uint nb_per_wg = total_sgs / k_par;
  const uint local_nb = sg_id / k_par;
  const uint k_slice = sg_id - local_nb * k_par;
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint n = nb * 8u + lane;
  const uint cnt = min(4u, M);
  float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
  MTP_V18_W4_M4_BODY(W, A, cnt, nb_cnt, nb, lane, K, gs_shift, has_zp, k_slice, k_par,
                     r0, r1, r2, r3);
  MTP_V18_REDUCE_STORE_4(red, sg_id, lane, local_nb, k_slice, k_par, (nb < nb_cnt), n, N,
                         C, cnt, r0, r1, r2, r3);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_small_m_matmul_w4_xe_v18(__global const uchar* __restrict__ W,
                                           __global const float* __restrict__ A,
                                           __global float* __restrict__ C,
                                           uint M, uint N, uint K,
                                           uint gs_shift, uint has_zp, uint k_par) {
  __local float red[16 * 4 * 8];
  if (get_local_size(0) > 128u) return;
  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint total_sgs = get_local_size(0) >> 3;
  const uint nb_per_wg = total_sgs / k_par;
  const uint local_nb = sg_id / k_par;
  const uint k_slice = sg_id - local_nb * k_par;
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint n = nb * 8u + lane;
  const uint cnt = min(8u, M);
  float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
  float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
  MTP_V18_W4_CHUNK8_BODY(W, A, cnt, nb_cnt, nb, lane, K, gs_shift, has_zp, k_slice, k_par,
                         r0, r1, r2, r3, r4, r5, r6, r7);
  MTP_V18_REDUCE_STORE_8(red, sg_id, lane, local_nb, k_slice, k_par, (nb < nb_cnt), n, N,
                         C, cnt, r0, r1, r2, r3, r4, r5, r6, r7);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_small_m_matmul_wide_w4_xe_v18(__global const uchar* __restrict__ W,
                                                __global const float* __restrict__ A,
                                                __global float* __restrict__ C,
                                                uint M, uint N, uint K,
                                                uint gs_shift, uint has_zp, uint k_par) {
  __local float red[16 * 4 * 8];
  if (get_local_size(0) > 128u) return;
  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint total_sgs = get_local_size(0) >> 3;
  const uint nb_per_wg = total_sgs / k_par;
  const uint local_nb = sg_id / k_par;
  const uint k_slice = sg_id - local_nb * k_par;
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint n = nb * 8u + lane;
  for (uint j0 = 0u; j0 < M; j0 += 12u) {
    const uint cnt = min(12u, M - j0);
    __global const float* Ac = A + (ulong)j0 * (ulong)K;
    __global float* Cc = C + (ulong)j0 * (ulong)N;
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
    float r8 = 0.0f, r9 = 0.0f, r10 = 0.0f, r11 = 0.0f;
    MTP_V18_W4_CHUNK12_BODY(W, Ac, cnt, nb_cnt, nb, lane, K, gs_shift, has_zp, k_slice, k_par,
                            r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11);
    MTP_V18_REDUCE_STORE_12(red, sg_id, lane, local_nb, k_slice, k_par, (nb < nb_cnt), n, N,
                            Cc, cnt, r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11);
  }
}

// --- 1C. W8_XE / Q8_0_XE M=1..4 Fast Path, M=1..8, & Wide M<=12 MatMul (0 spills) ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_small_m_matmul_w8_xe_m4_v18(__global const uchar* __restrict__ W,
                                              __global const float* __restrict__ A,
                                              __global float* __restrict__ C,
                                              uint M, uint N, uint K,
                                              uint gs_shift, uint has_zp, uint k_par) {
  (void)has_zp;
  __local float red[16 * 4 * 8];
  if (get_local_size(0) > 128u) return;
  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint total_sgs = get_local_size(0) >> 3;
  const uint nb_per_wg = total_sgs / k_par;
  const uint local_nb = sg_id / k_par;
  const uint k_slice = sg_id - local_nb * k_par;
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint n = nb * 8u + lane;
  const uint cnt = min(4u, M);
  float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
  MTP_V18_W8_M4_BODY(W, A, cnt, nb_cnt, nb, lane, K, gs_shift, k_slice, k_par, r0, r1, r2, r3);
  MTP_V18_REDUCE_STORE_4(red, sg_id, lane, local_nb, k_slice, k_par, (nb < nb_cnt), n, N,
                         C, cnt, r0, r1, r2, r3);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_small_m_matmul_w8_xe_v18(__global const uchar* __restrict__ W,
                                           __global const float* __restrict__ A,
                                           __global float* __restrict__ C,
                                           uint M, uint N, uint K,
                                           uint gs_shift, uint has_zp, uint k_par) {
  (void)has_zp;
  __local float red[16 * 4 * 8];
  if (get_local_size(0) > 128u) return;
  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint total_sgs = get_local_size(0) >> 3;
  const uint nb_per_wg = total_sgs / k_par;
  const uint local_nb = sg_id / k_par;
  const uint k_slice = sg_id - local_nb * k_par;
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint n = nb * 8u + lane;
  const uint cnt = min(8u, M);
  float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
  float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
  MTP_V18_W8_CHUNK8_BODY(W, A, cnt, nb_cnt, nb, lane, K, gs_shift, k_slice, k_par,
                         r0, r1, r2, r3, r4, r5, r6, r7);
  MTP_V18_REDUCE_STORE_8(red, sg_id, lane, local_nb, k_slice, k_par, (nb < nb_cnt), n, N,
                         C, cnt, r0, r1, r2, r3, r4, r5, r6, r7);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_small_m_matmul_wide_w8_xe_v18(__global const uchar* __restrict__ W,
                                                __global const float* __restrict__ A,
                                                __global float* __restrict__ C,
                                                uint M, uint N, uint K,
                                                uint gs_shift, uint has_zp, uint k_par) {
  (void)has_zp;
  __local float red[16 * 4 * 8];
  if (get_local_size(0) > 128u) return;
  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint total_sgs = get_local_size(0) >> 3;
  const uint nb_per_wg = total_sgs / k_par;
  const uint local_nb = sg_id / k_par;
  const uint k_slice = sg_id - local_nb * k_par;
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint n = nb * 8u + lane;
  for (uint j0 = 0u; j0 < M; j0 += 12u) {
    const uint cnt = min(12u, M - j0);
    __global const float* Ac = A + (ulong)j0 * (ulong)K;
    __global float* Cc = C + (ulong)j0 * (ulong)N;
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
    float r8 = 0.0f, r9 = 0.0f, r10 = 0.0f, r11 = 0.0f;
    MTP_V18_W8_CHUNK12_BODY(W, Ac, cnt, nb_cnt, nb, lane, K, gs_shift, k_slice, k_par,
                            r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11);
    MTP_V18_REDUCE_STORE_12(red, sg_id, lane, local_nb, k_slice, k_par, (nb < nb_cnt), n, N,
                            Cc, cnt, r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11);
  }
}

// --- 1D. IQ4_XS_XE M=1..4 Fast Path, M=1..8, & Wide M<=12 MatMul (0 spills) ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_small_m_matmul_iq4_xs_xe_m4_v18(__global const uchar* __restrict__ W,
                                                  __global const float* __restrict__ A,
                                                  __global float* __restrict__ C,
                                                  uint M, uint N, uint K,
                                                  uint gs_shift, uint has_zp, uint k_par) {
  (void)gs_shift; (void)has_zp;
  __local float red[16 * 4 * 8];
  if (get_local_size(0) > 128u) return;
  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint total_sgs = get_local_size(0) >> 3;
  const uint nb_per_wg = total_sgs / k_par;
  const uint local_nb = sg_id / k_par;
  const uint k_slice = sg_id - local_nb * k_par;
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint n = nb * 8u + lane;
  const uint cnt = min(4u, M);
  float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
  MTP_V18_IQ4_M4_BODY(W, A, cnt, nb_cnt, nb, lane, K, k_slice, k_par, r0, r1, r2, r3);
  MTP_V18_REDUCE_STORE_4(red, sg_id, lane, local_nb, k_slice, k_par, (nb < nb_cnt), n, N,
                         C, cnt, r0, r1, r2, r3);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_small_m_matmul_iq4_xs_xe_v18(__global const uchar* __restrict__ W,
                                               __global const float* __restrict__ A,
                                               __global float* __restrict__ C,
                                               uint M, uint N, uint K,
                                               uint gs_shift, uint has_zp, uint k_par) {
  (void)gs_shift; (void)has_zp;
  __local float red[16 * 4 * 8];
  if (get_local_size(0) > 128u) return;
  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint total_sgs = get_local_size(0) >> 3;
  const uint nb_per_wg = total_sgs / k_par;
  const uint local_nb = sg_id / k_par;
  const uint k_slice = sg_id - local_nb * k_par;
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint n = nb * 8u + lane;
  const uint cnt = min(8u, M);
  float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
  float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
  MTP_V18_IQ4_CHUNK8_BODY(W, A, cnt, nb_cnt, nb, lane, K, k_slice, k_par,
                          r0, r1, r2, r3, r4, r5, r6, r7);
  MTP_V18_REDUCE_STORE_8(red, sg_id, lane, local_nb, k_slice, k_par, (nb < nb_cnt), n, N,
                         C, cnt, r0, r1, r2, r3, r4, r5, r6, r7);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_small_m_matmul_wide_iq4_xs_xe_v18(__global const uchar* __restrict__ W,
                                                    __global const float* __restrict__ A,
                                                    __global float* __restrict__ C,
                                                    uint M, uint N, uint K,
                                                    uint gs_shift, uint has_zp, uint k_par) {
  (void)gs_shift; (void)has_zp;
  __local float red[16 * 4 * 8];
  if (get_local_size(0) > 128u) return;
  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint total_sgs = get_local_size(0) >> 3;
  const uint nb_per_wg = total_sgs / k_par;
  const uint local_nb = sg_id / k_par;
  const uint k_slice = sg_id - local_nb * k_par;
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint n = nb * 8u + lane;
  for (uint j0 = 0u; j0 < M; j0 += 12u) {
    const uint cnt = min(12u, M - j0);
    __global const float* Ac = A + (ulong)j0 * (ulong)K;
    __global float* Cc = C + (ulong)j0 * (ulong)N;
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
    float r8 = 0.0f, r9 = 0.0f, r10 = 0.0f, r11 = 0.0f;
    MTP_V18_IQ4_CHUNK12_BODY(W, Ac, cnt, nb_cnt, nb, lane, K, k_slice, k_par,
                             r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11);
    MTP_V18_REDUCE_STORE_12(red, sg_id, lane, local_nb, k_slice, k_par, (nb < nb_cnt), n, N,
                            Cc, cnt, r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11);
  }
}

// --- 1E. Q4_K_XE M=1..4 Fast Path, M=1..8, & Wide MatMul (0 spills) ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_small_m_matmul_q4_k_xe_m4_v18(__global const uchar* __restrict__ W,
                                                __global const float* __restrict__ A,
                                                __global float* __restrict__ C,
                                                uint M, uint N, uint K,
                                                uint gs_shift, uint has_zp, uint k_par) {
  (void)gs_shift; (void)has_zp;
  __local float red[16 * 4 * 8];
  if (get_local_size(0) > 128u) return;
  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint total_sgs = get_local_size(0) >> 3;
  const uint nb_per_wg = total_sgs / k_par;
  const uint local_nb = sg_id / k_par;
  const uint k_slice = sg_id - local_nb * k_par;
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint n = nb * 8u + lane;
  const uint cnt = min(4u, M);
  float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
  MTP_V18_Q4K_M4_BODY(W, A, cnt, nb_cnt, nb, lane, K, k_slice, k_par, r0, r1, r2, r3);
  MTP_V18_REDUCE_STORE_4(red, sg_id, lane, local_nb, k_slice, k_par, (nb < nb_cnt), n, N,
                         C, cnt, r0, r1, r2, r3);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_small_m_matmul_q4_k_xe_v18(__global const uchar* __restrict__ W,
                                             __global const float* __restrict__ A,
                                             __global float* __restrict__ C,
                                             uint M, uint N, uint K,
                                             uint gs_shift, uint has_zp, uint k_par) {
  (void)gs_shift; (void)has_zp;
  __local float red[16 * 4 * 8];
  if (get_local_size(0) > 128u) return;
  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint total_sgs = get_local_size(0) >> 3;
  const uint nb_per_wg = total_sgs / k_par;
  const uint local_nb = sg_id / k_par;
  const uint k_slice = sg_id - local_nb * k_par;
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint n = nb * 8u + lane;
  const uint cnt = min(8u, M);
  float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
  float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
  MTP_V18_Q4K_CHUNK8_BODY(W, A, cnt, nb_cnt, nb, lane, K, k_slice, k_par,
                          r0, r1, r2, r3, r4, r5, r6, r7);
  MTP_V18_REDUCE_STORE_8(red, sg_id, lane, local_nb, k_slice, k_par, (nb < nb_cnt), n, N,
                         C, cnt, r0, r1, r2, r3, r4, r5, r6, r7);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_small_m_matmul_wide_q4_k_xe_v18(__global const uchar* __restrict__ W,
                                                  __global const float* __restrict__ A,
                                                  __global float* __restrict__ C,
                                                  uint M, uint N, uint K,
                                                  uint gs_shift, uint has_zp, uint k_par) {
  (void)gs_shift; (void)has_zp;
  __local float red[16 * 4 * 8];
  if (get_local_size(0) > 128u) return;
  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint total_sgs = get_local_size(0) >> 3;
  const uint nb_per_wg = total_sgs / k_par;
  const uint local_nb = sg_id / k_par;
  const uint k_slice = sg_id - local_nb * k_par;
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint n = nb * 8u + lane;
  for (uint j0 = 0u; j0 < M; j0 += 8u) {
    const uint cnt = min(8u, M - j0);
    __global const float* Ac = A + (ulong)j0 * (ulong)K;
    __global float* Cc = C + (ulong)j0 * (ulong)N;
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
    MTP_V18_Q4K_CHUNK8_BODY(W, Ac, cnt, nb_cnt, nb, lane, K, k_slice, k_par,
                            r0, r1, r2, r3, r4, r5, r6, r7);
    MTP_V18_REDUCE_STORE_8(red, sg_id, lane, local_nb, k_slice, k_par, (nb < nb_cnt), n, N,
                           Cc, cnt, r0, r1, r2, r3, r4, r5, r6, r7);
  }
}

// --- 1F. Q5_K_XE M=1..4 Fast Path, M=1..8, & Wide MatMul (0 spills) ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_small_m_matmul_q5_k_xe_m4_v18(__global const uchar* __restrict__ W,
                                                __global const float* __restrict__ A,
                                                __global float* __restrict__ C,
                                                uint M, uint N, uint K,
                                                uint gs_shift, uint has_zp, uint k_par) {
  (void)gs_shift; (void)has_zp;
  __local float red[16 * 4 * 8];
  if (get_local_size(0) > 128u) return;
  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint total_sgs = get_local_size(0) >> 3;
  const uint nb_per_wg = total_sgs / k_par;
  const uint local_nb = sg_id / k_par;
  const uint k_slice = sg_id - local_nb * k_par;
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint n = nb * 8u + lane;
  const uint cnt = min(4u, M);
  float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
  MTP_V18_Q5K_M4_BODY(W, A, cnt, nb_cnt, nb, lane, K, k_slice, k_par, r0, r1, r2, r3);
  MTP_V18_REDUCE_STORE_4(red, sg_id, lane, local_nb, k_slice, k_par, (nb < nb_cnt), n, N,
                         C, cnt, r0, r1, r2, r3);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_small_m_matmul_q5_k_xe_v18(__global const uchar* __restrict__ W,
                                             __global const float* __restrict__ A,
                                             __global float* __restrict__ C,
                                             uint M, uint N, uint K,
                                             uint gs_shift, uint has_zp, uint k_par) {
  (void)gs_shift; (void)has_zp;
  __local float red[16 * 4 * 8];
  if (get_local_size(0) > 128u) return;
  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint total_sgs = get_local_size(0) >> 3;
  const uint nb_per_wg = total_sgs / k_par;
  const uint local_nb = sg_id / k_par;
  const uint k_slice = sg_id - local_nb * k_par;
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint n = nb * 8u + lane;
  const uint cnt = min(8u, M);
  float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
  float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
  MTP_V18_Q5K_CHUNK8_BODY(W, A, cnt, nb_cnt, nb, lane, K, k_slice, k_par,
                          r0, r1, r2, r3, r4, r5, r6, r7);
  MTP_V18_REDUCE_STORE_8(red, sg_id, lane, local_nb, k_slice, k_par, (nb < nb_cnt), n, N,
                         C, cnt, r0, r1, r2, r3, r4, r5, r6, r7);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_small_m_matmul_wide_q5_k_xe_v18(__global const uchar* __restrict__ W,
                                                  __global const float* __restrict__ A,
                                                  __global float* __restrict__ C,
                                                  uint M, uint N, uint K,
                                                  uint gs_shift, uint has_zp, uint k_par) {
  (void)gs_shift; (void)has_zp;
  __local float red[16 * 4 * 8];
  if (get_local_size(0) > 128u) return;
  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint total_sgs = get_local_size(0) >> 3;
  const uint nb_per_wg = total_sgs / k_par;
  const uint local_nb = sg_id / k_par;
  const uint k_slice = sg_id - local_nb * k_par;
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint n = nb * 8u + lane;
  for (uint j0 = 0u; j0 < M; j0 += 8u) {
    const uint cnt = min(8u, M - j0);
    __global const float* Ac = A + (ulong)j0 * (ulong)K;
    __global float* Cc = C + (ulong)j0 * (ulong)N;
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
    MTP_V18_Q5K_CHUNK8_BODY(W, Ac, cnt, nb_cnt, nb, lane, K, k_slice, k_par,
                            r0, r1, r2, r3, r4, r5, r6, r7);
    MTP_V18_REDUCE_STORE_8(red, sg_id, lane, local_nb, k_slice, k_par, (nb < nb_cnt), n, N,
                           Cc, cnt, r0, r1, r2, r3, r4, r5, r6, r7);
  }
}

// --- 1G. Q6_K_XE M=1..4 Fast Path, M=1..8, & Wide MatMul (0 spills) ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_small_m_matmul_q6_k_xe_m4_v18(__global const uchar* __restrict__ W,
                                                __global const float* __restrict__ A,
                                                __global float* __restrict__ C,
                                                uint M, uint N, uint K,
                                                uint gs_shift, uint has_zp, uint k_par) {
  (void)gs_shift; (void)has_zp;
  __local float red[16 * 4 * 8];
  if (get_local_size(0) > 128u) return;
  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint total_sgs = get_local_size(0) >> 3;
  const uint nb_per_wg = total_sgs / k_par;
  const uint local_nb = sg_id / k_par;
  const uint k_slice = sg_id - local_nb * k_par;
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint n = nb * 8u + lane;
  const uint cnt = min(4u, M);
  float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
  MTP_V18_Q6K_M4_BODY(W, A, cnt, nb_cnt, nb, lane, K, k_slice, k_par, r0, r1, r2, r3);
  MTP_V18_REDUCE_STORE_4(red, sg_id, lane, local_nb, k_slice, k_par, (nb < nb_cnt), n, N,
                         C, cnt, r0, r1, r2, r3);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_small_m_matmul_q6_k_xe_v18(__global const uchar* __restrict__ W,
                                             __global const float* __restrict__ A,
                                             __global float* __restrict__ C,
                                             uint M, uint N, uint K,
                                             uint gs_shift, uint has_zp, uint k_par) {
  (void)gs_shift; (void)has_zp;
  __local float red[16 * 4 * 8];
  if (get_local_size(0) > 128u) return;
  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint total_sgs = get_local_size(0) >> 3;
  const uint nb_per_wg = total_sgs / k_par;
  const uint local_nb = sg_id / k_par;
  const uint k_slice = sg_id - local_nb * k_par;
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint n = nb * 8u + lane;
  const uint cnt = min(8u, M);
  float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
  float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
  MTP_V18_Q6K_CHUNK8_BODY(W, A, cnt, nb_cnt, nb, lane, K, k_slice, k_par,
                          r0, r1, r2, r3, r4, r5, r6, r7);
  MTP_V18_REDUCE_STORE_8(red, sg_id, lane, local_nb, k_slice, k_par, (nb < nb_cnt), n, N,
                         C, cnt, r0, r1, r2, r3, r4, r5, r6, r7);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_small_m_matmul_wide_q6_k_xe_v18(__global const uchar* __restrict__ W,
                                                  __global const float* __restrict__ A,
                                                  __global float* __restrict__ C,
                                                  uint M, uint N, uint K,
                                                  uint gs_shift, uint has_zp, uint k_par) {
  (void)gs_shift; (void)has_zp;
  __local float red[16 * 4 * 8];
  if (get_local_size(0) > 128u) return;
  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint total_sgs = get_local_size(0) >> 3;
  const uint nb_per_wg = total_sgs / k_par;
  const uint local_nb = sg_id / k_par;
  const uint k_slice = sg_id - local_nb * k_par;
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint n = nb * 8u + lane;
  for (uint j0 = 0u; j0 < M; j0 += 8u) {
    const uint cnt = min(8u, M - j0);
    __global const float* Ac = A + (ulong)j0 * (ulong)K;
    __global float* Cc = C + (ulong)j0 * (ulong)N;
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
    MTP_V18_Q6K_CHUNK8_BODY(W, Ac, cnt, nb_cnt, nb, lane, K, k_slice, k_par,
                            r0, r1, r2, r3, r4, r5, r6, r7);
    MTP_V18_REDUCE_STORE_8(red, sg_id, lane, local_nb, k_slice, k_par, (nb < nb_cnt), n, N,
                           Cc, cnt, r0, r1, r2, r3, r4, r5, r6, r7);
  }
}

// --- 1H. W6_XE M=1..4 Fast Path, M=1..8, & Wide MatMul (0 spills) ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_small_m_matmul_w6_xe_m4_v18(__global const uchar* __restrict__ W,
                                              __global const float* __restrict__ A,
                                              __global float* __restrict__ C,
                                              uint M, uint N, uint K,
                                              uint gs_shift, uint has_zp, uint k_par) {
  __local float red[16 * 4 * 8];
  if (get_local_size(0) > 128u) return;
  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint total_sgs = get_local_size(0) >> 3;
  const uint nb_per_wg = total_sgs / k_par;
  const uint local_nb = sg_id / k_par;
  const uint k_slice = sg_id - local_nb * k_par;
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint n = nb * 8u + lane;
  const uint cnt = min(4u, M);
  float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
  MTP_V18_W6_M4_BODY(W, A, cnt, nb_cnt, nb, lane, K, gs_shift, has_zp, k_slice, k_par,
                     r0, r1, r2, r3);
  MTP_V18_REDUCE_STORE_4(red, sg_id, lane, local_nb, k_slice, k_par, (nb < nb_cnt), n, N,
                         C, cnt, r0, r1, r2, r3);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_small_m_matmul_w6_xe_v18(__global const uchar* __restrict__ W,
                                           __global const float* __restrict__ A,
                                           __global float* __restrict__ C,
                                           uint M, uint N, uint K,
                                           uint gs_shift, uint has_zp, uint k_par) {
  __local float red[16 * 4 * 8];
  if (get_local_size(0) > 128u) return;
  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint total_sgs = get_local_size(0) >> 3;
  const uint nb_per_wg = total_sgs / k_par;
  const uint local_nb = sg_id / k_par;
  const uint k_slice = sg_id - local_nb * k_par;
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint n = nb * 8u + lane;
  const uint cnt = min(8u, M);
  float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
  float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
  MTP_V18_W6_CHUNK8_BODY(W, A, cnt, nb_cnt, nb, lane, K, gs_shift, has_zp, k_slice, k_par,
                         r0, r1, r2, r3, r4, r5, r6, r7);
  MTP_V18_REDUCE_STORE_8(red, sg_id, lane, local_nb, k_slice, k_par, (nb < nb_cnt), n, N,
                         C, cnt, r0, r1, r2, r3, r4, r5, r6, r7);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_small_m_matmul_wide_w6_xe_v18(__global const uchar* __restrict__ W,
                                                __global const float* __restrict__ A,
                                                __global float* __restrict__ C,
                                                uint M, uint N, uint K,
                                                uint gs_shift, uint has_zp, uint k_par) {
  __local float red[16 * 4 * 8];
  if (get_local_size(0) > 128u) return;
  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint total_sgs = get_local_size(0) >> 3;
  const uint nb_per_wg = total_sgs / k_par;
  const uint local_nb = sg_id / k_par;
  const uint k_slice = sg_id - local_nb * k_par;
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint n = nb * 8u + lane;
  for (uint j0 = 0u; j0 < M; j0 += 8u) {
    const uint cnt = min(8u, M - j0);
    __global const float* Ac = A + (ulong)j0 * (ulong)K;
    __global float* Cc = C + (ulong)j0 * (ulong)N;
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
    MTP_V18_W6_CHUNK8_BODY(W, Ac, cnt, nb_cnt, nb, lane, K, gs_shift, has_zp, k_slice, k_par,
                           r0, r1, r2, r3, r4, r5, r6, r7);
    MTP_V18_REDUCE_STORE_8(red, sg_id, lane, local_nb, k_slice, k_par, (nb < nb_cnt), n, N,
                           Cc, cnt, r0, r1, r2, r3, r4, r5, r6, r7);
  }
}

// --- 1I. W5_XE M=1..4 Fast Path, M=1..8, & Wide MatMul (0 spills) ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_small_m_matmul_w5_xe_m4_v18(__global const uchar* __restrict__ W,
                                              __global const float* __restrict__ A,
                                              __global float* __restrict__ C,
                                              uint M, uint N, uint K,
                                              uint gs_shift, uint has_zp, uint k_par) {
  __local float red[16 * 4 * 8];
  if (get_local_size(0) > 128u) return;
  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint total_sgs = get_local_size(0) >> 3;
  const uint nb_per_wg = total_sgs / k_par;
  const uint local_nb = sg_id / k_par;
  const uint k_slice = sg_id - local_nb * k_par;
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint n = nb * 8u + lane;
  const uint cnt = min(4u, M);
  float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
  MTP_V18_W5_M4_BODY(W, A, cnt, nb_cnt, nb, lane, K, gs_shift, has_zp, k_slice, k_par,
                     r0, r1, r2, r3);
  MTP_V18_REDUCE_STORE_4(red, sg_id, lane, local_nb, k_slice, k_par, (nb < nb_cnt), n, N,
                         C, cnt, r0, r1, r2, r3);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_small_m_matmul_w5_xe_v18(__global const uchar* __restrict__ W,
                                           __global const float* __restrict__ A,
                                           __global float* __restrict__ C,
                                           uint M, uint N, uint K,
                                           uint gs_shift, uint has_zp, uint k_par) {
  __local float red[16 * 4 * 8];
  if (get_local_size(0) > 128u) return;
  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint total_sgs = get_local_size(0) >> 3;
  const uint nb_per_wg = total_sgs / k_par;
  const uint local_nb = sg_id / k_par;
  const uint k_slice = sg_id - local_nb * k_par;
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint n = nb * 8u + lane;
  const uint cnt = min(8u, M);
  float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
  float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
  MTP_V18_W5_CHUNK8_BODY(W, A, cnt, nb_cnt, nb, lane, K, gs_shift, has_zp, k_slice, k_par,
                         r0, r1, r2, r3, r4, r5, r6, r7);
  MTP_V18_REDUCE_STORE_8(red, sg_id, lane, local_nb, k_slice, k_par, (nb < nb_cnt), n, N,
                         C, cnt, r0, r1, r2, r3, r4, r5, r6, r7);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_small_m_matmul_wide_w5_xe_v18(__global const uchar* __restrict__ W,
                                                __global const float* __restrict__ A,
                                                __global float* __restrict__ C,
                                                uint M, uint N, uint K,
                                                uint gs_shift, uint has_zp, uint k_par) {
  __local float red[16 * 4 * 8];
  if (get_local_size(0) > 128u) return;
  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint total_sgs = get_local_size(0) >> 3;
  const uint nb_per_wg = total_sgs / k_par;
  const uint local_nb = sg_id / k_par;
  const uint k_slice = sg_id - local_nb * k_par;
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint n = nb * 8u + lane;
  for (uint j0 = 0u; j0 < M; j0 += 8u) {
    const uint cnt = min(8u, M - j0);
    __global const float* Ac = A + (ulong)j0 * (ulong)K;
    __global float* Cc = C + (ulong)j0 * (ulong)N;
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
    MTP_V18_W5_CHUNK8_BODY(W, Ac, cnt, nb_cnt, nb, lane, K, gs_shift, has_zp, k_slice, k_par,
                           r0, r1, r2, r3, r4, r5, r6, r7);
    MTP_V18_REDUCE_STORE_8(red, sg_id, lane, local_nb, k_slice, k_par, (nb < nb_cnt), n, N,
                           Cc, cnt, r0, r1, r2, r3, r4, r5, r6, r7);
  }
}

// ============================================================================
// 2. Fused Hyper-Connection Down/Up Kernels (M<=4 fast path + M<=12 single-pass
//    W4/W8 + M<=8 Q5_K/Q6_K; Outermost __local red, 4-Row Batched SLM Epilogue)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void hc_down_silu_split_w4_asym_g32_fp16inj_m4(
    __global const uchar* __restrict__ W_down,
    __global const uchar* __restrict__ W_inject_fp16,
    __global const float* __restrict__ X,
    __global float* __restrict__ lo_out,
    __global float* __restrict__ inject_out,
    uint M, uint N_down, uint K,
    uint hc_lowrank, uint hc_count) {
  __local float red[16 * 4 * 8];
  MTP_V18_HC_DOWN_M4_BODY(red, 1u);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void hc_down_silu_split_w4_asym_g32_fp16inj(__global const uchar* __restrict__ W_down,
                                                     __global const uchar* __restrict__ W_inject_fp16,
                                                     __global const float* __restrict__ X,
                                                     __global float* __restrict__ lo_out,
                                                     __global float* __restrict__ inject_out,
                                                     uint M, uint N_down, uint K,
                                                     uint hc_lowrank, uint hc_count) {
  __local float red[16 * 4 * 8];
  MTP_V18_HC_DOWN_CHUNK12_BODY(red, 1u);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void hc_down_silu_split_w4_sym_g32_fp16inj_m4(
    __global const uchar* __restrict__ W_down,
    __global const uchar* __restrict__ W_inject_fp16,
    __global const float* __restrict__ X,
    __global float* __restrict__ lo_out,
    __global float* __restrict__ inject_out,
    uint M, uint N_down, uint K,
    uint hc_lowrank, uint hc_count) {
  __local float red[16 * 4 * 8];
  MTP_V18_HC_DOWN_M4_BODY(red, 0u);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void hc_down_silu_split_w4_sym_g32_fp16inj(__global const uchar* __restrict__ W_down,
                                                    __global const uchar* __restrict__ W_inject_fp16,
                                                    __global const float* __restrict__ X,
                                                    __global float* __restrict__ lo_out,
                                                    __global float* __restrict__ inject_out,
                                                    uint M, uint N_down, uint K,
                                                    uint hc_lowrank, uint hc_count) {
  __local float red[16 * 4 * 8];
  MTP_V18_HC_DOWN_CHUNK12_BODY(red, 0u);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void hc_down_silu_split_w8_g32_fp16inj_m4(
    __global const uchar* __restrict__ W_down,
    __global const uchar* __restrict__ W_inject_fp16,
    __global const float* __restrict__ X,
    __global float* __restrict__ lo_out,
    __global float* __restrict__ inject_out,
    uint M, uint N_down, uint K,
    uint hc_lowrank, uint hc_count) {
  __local float red[16 * 4 * 8];
  MTP_V18_HC_DOWN_M4_BODY(red, 2u);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void hc_down_silu_split_w8_g32_fp16inj(__global const uchar* __restrict__ W_down,
                                                __global const uchar* __restrict__ W_inject_fp16,
                                                __global const float* __restrict__ X,
                                                __global float* __restrict__ lo_out,
                                                __global float* __restrict__ inject_out,
                                                uint M, uint N_down, uint K,
                                                uint hc_lowrank, uint hc_count) {
  __local float red[16 * 4 * 8];
  MTP_V18_HC_DOWN_CHUNK12_BODY(red, 2u);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void hc_down_silu_split_q5_k_xe_m4_v18(__global const uchar* __restrict__ W_down,
                                                __global const uchar* __restrict__ W_inject_fp16,
                                                __global const float* __restrict__ X,
                                                __global float* __restrict__ lo_out,
                                                __global float* __restrict__ inject_out,
                                                uint M, uint N_down, uint K,
                                                uint hc_lowrank, uint hc_count) {
  __local float red[16 * 4 * 8];
  MTP_V18_HC_DOWN_M4_BODY(red, 3u);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void hc_down_silu_split_q5_k_xe_v18(__global const uchar* __restrict__ W_down,
                                             __global const uchar* __restrict__ W_inject_fp16,
                                             __global const float* __restrict__ X,
                                             __global float* __restrict__ lo_out,
                                             __global float* __restrict__ inject_out,
                                             uint M, uint N_down, uint K,
                                             uint hc_lowrank, uint hc_count) {
  __local float red[16 * 4 * 8];
  MTP_V18_HC_DOWN_BODY(red, 3u);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void hc_up_mix_collapse_w4_asym_g32_m4(__global const uchar* __restrict__ W_up,
                                                __global const float* __restrict__ lo,
                                                __global const float* __restrict__ x_norm,
                                                __global float* __restrict__ mixed_out,
                                                uint M, uint D, uint K,
                                                uint hc_count, uint k_par) {
  __local float red[32 * 4 * 8];
  MTP_V18_HC_UP_M4_BODY(red, 1u);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void hc_up_mix_collapse_w4_asym_g32(__global const uchar* __restrict__ W_up,
                                             __global const float* __restrict__ lo,
                                             __global const float* __restrict__ x_norm,
                                             __global float* __restrict__ mixed_out,
                                             uint M, uint D, uint K,
                                             uint hc_count, uint k_par) {
  __local float red[32 * 4 * 8];
  MTP_V18_HC_UP_CHUNK12_BODY(red, 1u);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void hc_up_mix_collapse_w4_sym_g32_m4(__global const uchar* __restrict__ W_up,
                                               __global const float* __restrict__ lo,
                                               __global const float* __restrict__ x_norm,
                                               __global float* __restrict__ mixed_out,
                                               uint M, uint D, uint K,
                                               uint hc_count, uint k_par) {
  __local float red[32 * 4 * 8];
  MTP_V18_HC_UP_M4_BODY(red, 0u);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void hc_up_mix_collapse_w4_sym_g32(__global const uchar* __restrict__ W_up,
                                            __global const float* __restrict__ lo,
                                            __global const float* __restrict__ x_norm,
                                            __global float* __restrict__ mixed_out,
                                            uint M, uint D, uint K,
                                            uint hc_count, uint k_par) {
  __local float red[32 * 4 * 8];
  MTP_V18_HC_UP_CHUNK12_BODY(red, 0u);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void hc_up_mix_collapse_w8_g32(__global const uchar* __restrict__ W_up,
                                        __global const float* __restrict__ lo,
                                        __global const float* __restrict__ x_norm,
                                        __global float* __restrict__ mixed_out,
                                        uint M, uint D, uint K,
                                        uint hc_count, uint k_par) {
  __local float red[32 * 4 * 8];
  MTP_V18_HC_UP_CHUNK12_BODY(red, 2u);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void hc_up_mix_collapse_q5_k_xe_v18(__global const uchar* __restrict__ W_up,
                                             __global const float* __restrict__ lo,
                                             __global const float* __restrict__ x_norm,
                                             __global float* __restrict__ mixed_out,
                                             uint M, uint D, uint K,
                                             uint hc_count, uint k_par) {
  __local float red[32 * 4 * 8];
  MTP_V18_HC_UP_BODY(red, 3u);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void hc_up_mix_collapse_q6_k_xe_v18(__global const uchar* __restrict__ W_up,
                                             __global const float* __restrict__ lo,
                                             __global const float* __restrict__ x_norm,
                                             __global float* __restrict__ mixed_out,
                                             uint M, uint D, uint K,
                                             uint hc_count, uint k_par) {
  __local float red[32 * 4 * 8];
  MTP_V18_HC_UP_BODY(red, 4u);
}

// ============================================================================
// 3. Fast 2-Level Scan APEX_FLOW Ascending Address-Ordered Expert-Union Builder
//    (3.5x fewer WG barriers than 9-stage Hillis-Steele; unique_expert_ids[]
//     strictly ascending e_0 < e_1 < ... == ascending LPDDR5X physical address!)
// ============================================================================
__kernel void mtp_moe_build_expert_union_v18_kernel(__global const uint* __restrict__ expert_ids,
                                                    uint M,
                                                    uint top_k,
                                                    uint num_experts,
                                                    __global uint* __restrict__ unique_expert_ids,
                                                    __global uint* __restrict__ unique_pair_offsets,
                                                    __global uint* __restrict__ unique_pair_counts,
                                                    __global uint* __restrict__ sorted_token_ids,
                                                    __global uint* __restrict__ inv_pair_pos,
                                                    __global uint* __restrict__ num_unique_out) {
  const uint lid = get_local_id(0);
  const uint total_pairs = M * top_k;
  const uint eff_experts = min(num_experts, 512u);

  __local uint counts[512];
  __local uint loc_pair_off[512];
  __local uint loc_uniq_off[512];
  __local uint blk_pair_sum[32];
  __local uint blk_uniq_sum[32];
  __local uint cursors[512];
  __local uint chunk_e[256];

  for (uint e = lid; e < 512u; e += 256u) {
    counts[e] = 0u;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  for (uint p = lid; p < total_pairs; p += 256u) {
    const uint e = OPT_LOAD_U32(expert_ids + p);
    if (e < eff_experts) {
      atomic_inc(&counts[e]);
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Level-1 scan: 32 threads each scan a 16-expert block in registers (0 intra-block barriers).
  if (lid < 32u) {
    const uint base = lid << 4;
    uint p_acc = 0u;
    uint u_acc = 0u;
    for (uint i = 0u; i < 16u; ++i) {
      const uint e = base + i;
      const uint c = (e < eff_experts) ? counts[e] : 0u;
      loc_pair_off[e] = p_acc;
      loc_uniq_off[e] = u_acc;
      p_acc += c;
      u_acc += (c > 0u) ? 1u : 0u;
    }
    blk_pair_sum[lid] = p_acc;
    blk_uniq_sum[lid] = u_acc;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Level-2 combine + emit unique_expert_ids in strictly ascending expert-ID (address) order.
  const uint num_blks = (eff_experts + 15u) >> 4;
  for (uint e = lid; e < eff_experts; e += 256u) {
    const uint b_lim = e >> 4;
    uint p_base = 0u;
    uint u_base = 0u;
    for (uint b = 0u; b < b_lim; ++b) {
      p_base += blk_pair_sum[b];
      u_base += blk_uniq_sum[b];
    }
    const uint c = counts[e];
    const uint off = p_base + loc_pair_off[e];
    cursors[e] = off;
    if (c > 0u) {
      const uint u = u_base + loc_uniq_off[e];
      unique_expert_ids[u] = e;
      unique_pair_offsets[u] = off;
      unique_pair_counts[u] = c;
    }
  }
  if (lid == 0u) {
    uint total_u = 0u;
    for (uint b = 0u; b < num_blks; ++b) total_u += blk_uniq_sum[b];
    num_unique_out[0] = total_u;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Deterministic ascending-pair scatter into each expert's contiguous span.
  for (uint p_base = 0u; p_base < total_pairs; p_base += 256u) {
    const uint p = p_base + lid;
    uint e = 0xFFFFFFFFu;
    if (p < total_pairs) {
      const uint raw_e = OPT_LOAD_U32(expert_ids + p);
      if (raw_e < eff_experts) e = raw_e;
    }
    chunk_e[lid] = e;
    barrier(CLK_LOCAL_MEM_FENCE);

    uint rank = 0u;
    if (p < total_pairs) {
      if (e != 0xFFFFFFFFu) {
        for (uint k = 0u; k < lid; ++k) {
          rank += (chunk_e[k] == e) ? 1u : 0u;
        }
        const uint pos = cursors[e] + rank;
        sorted_token_ids[pos] = p / top_k;
        inv_pair_pos[p] = pos;
      } else {
        inv_pair_pos[p] = 0xFFFFFFFFu;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (p_base + 256u < total_pairs) {
      if (e != 0xFFFFFFFFu && rank == 0u) {
        const uint k_lim = min(256u, total_pairs - p_base);
        uint chunk_cnt = 1u;
        for (uint k = lid + 1u; k < k_lim; ++k) {
          chunk_cnt += (chunk_e[k] == e) ? 1u : 0u;
        }
        cursors[e] += chunk_cnt;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }
}

// ============================================================================
// 4. V4 Zero-Spill Expert-Union MoE Kernels (W4_XE, IQ4_XS_XE, Q4_K_XE)
//    with Partial Intermediate Width (inter_active <= inter_full, <= 2 KiB SLM)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_eu_gate_up_swiglu_w4_xe_v4_v18(
    __global const uchar* __restrict__ W_gate_exps,
    __global const uchar* __restrict__ W_up_exps,
    uint gs_shift,
    uint has_zp,
    ulong gate_stride,
    ulong up_stride,
    __global const uint* __restrict__ unique_expert_ids,
    __global const uint* __restrict__ unique_pair_offsets,
    __global const uint* __restrict__ unique_pair_counts,
    __global const uint* __restrict__ sorted_token_ids,
    __global const uint* __restrict__ num_unique_dev,
    __global const float* __restrict__ X,
    __global float* __restrict__ mid_out,
    uint inter_active,
    uint inter_full,
    uint hidden_size,
    uint k_par) {
  __local float red_g[32 * 8];  // 1.0 KiB
  __local float red_u[32 * 8];  // 1.0 KiB (Total = 2.0 KiB <= 4 KiB)
  MTP_V18_EU_GU_W4_V4_KERNEL_BODY(red_g, red_u);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_eu_down_w4_xe_v4_v18(
    __global const uchar* __restrict__ W_down_exps,
    uint gs_shift,
    uint has_zp,
    ulong down_stride,
    __global const uint* __restrict__ unique_expert_ids,
    __global const uint* __restrict__ unique_pair_offsets,
    __global const uint* __restrict__ unique_pair_counts,
    __global const uint* __restrict__ num_unique_dev,
    __global const float* __restrict__ mid_in,
    __global float* __restrict__ exp_out,
    uint hidden_size,
    uint inter_active,
    uint inter_full,
    uint k_par) {
  __local float red[32 * 8];  // 1.0 KiB <= 4 KiB
  MTP_V18_EU_DN_W4_V4_KERNEL_BODY(red);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_eu_gate_up_swiglu_iq4_xs_xe_v4_v18(
    __global const uchar* __restrict__ W_gate_exps,
    __global const uchar* __restrict__ W_up_exps,
    ulong gate_stride,
    ulong up_stride,
    __global const uint* __restrict__ unique_expert_ids,
    __global const uint* __restrict__ unique_pair_offsets,
    __global const uint* __restrict__ unique_pair_counts,
    __global const uint* __restrict__ sorted_token_ids,
    __global const uint* __restrict__ num_unique_dev,
    __global const float* __restrict__ X,
    __global float* __restrict__ mid_out,
    uint inter_active,
    uint inter_full,
    uint hidden_size,
    uint k_par) {
  __local float red_g[32 * 8];  // 1.0 KiB
  __local float red_u[32 * 8];  // 1.0 KiB (Total = 2.0 KiB <= 4 KiB)
  MTP_V18_EU_GU_IQ4_V4_KERNEL_BODY(red_g, red_u);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_eu_down_iq4_xs_xe_v4_v18(
    __global const uchar* __restrict__ W_down_exps,
    ulong down_stride,
    __global const uint* __restrict__ unique_expert_ids,
    __global const uint* __restrict__ unique_pair_offsets,
    __global const uint* __restrict__ unique_pair_counts,
    __global const uint* __restrict__ num_unique_dev,
    __global const float* __restrict__ mid_in,
    __global float* __restrict__ exp_out,
    uint hidden_size,
    uint inter_active,
    uint inter_full,
    uint k_par) {
  __local float red[32 * 8];  // 1.0 KiB <= 4 KiB
  MTP_V18_EU_DN_IQ4_V4_KERNEL_BODY(red);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_eu_gate_up_swiglu_q4_k_xe_v4_v18(
    __global const uchar* __restrict__ W_gate_exps,
    __global const uchar* __restrict__ W_up_exps,
    ulong gate_stride,
    ulong up_stride,
    __global const uint* __restrict__ unique_expert_ids,
    __global const uint* __restrict__ unique_pair_offsets,
    __global const uint* __restrict__ unique_pair_counts,
    __global const uint* __restrict__ sorted_token_ids,
    __global const uint* __restrict__ num_unique_dev,
    __global const float* __restrict__ X,
    __global float* __restrict__ mid_out,
    uint inter_active,
    uint inter_full,
    uint hidden_size,
    uint k_par) {
  __local float red_g[32 * 8];  // 1.0 KiB
  __local float red_u[32 * 8];  // 1.0 KiB (Total = 2.0 KiB <= 4 KiB)
  MTP_V18_EU_GU_Q4K_V4_KERNEL_BODY(red_g, red_u);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void mtp_eu_down_q4_k_xe_v4_v18(
    __global const uchar* __restrict__ W_down_exps,
    ulong down_stride,
    __global const uint* __restrict__ unique_expert_ids,
    __global const uint* __restrict__ unique_pair_offsets,
    __global const uint* __restrict__ unique_pair_counts,
    __global const uint* __restrict__ num_unique_dev,
    __global const float* __restrict__ mid_in,
    __global float* __restrict__ exp_out,
    uint hidden_size,
    uint inter_active,
    uint inter_full,
    uint k_par) {
  __local float red[32 * 8];  // 1.0 KiB <= 4 KiB
  MTP_V18_EU_DN_Q4K_V4_KERNEL_BODY(red);
}
// END_V18_T04_VERIFY_KERNELS

// ============================================================================
// BEGIN_V19_T04_DUAL_TIER_MOE
// Single-Launch GPU Dual-Tier Ascending Address-Ordered Expert-Union Builder
//   - Partitions active unique experts (`1 <= cnt <= split_threshold` -> sparse,
//     `cnt > split_threshold` -> dense) in ascending expert-ID order with ZERO
//     host synchronization and exact conservation (`num_sparse + num_dense ==
//     num_unique`, zero dropped experts, zero dropped token-expert pairs).
//   - OpenCL C 3.0 outermost-scope `__local` only (`11.375 KiB` SLM), zero
//     private C arrays (`private_size == 0`, `0` GRF spills on `arl-h`).
// ============================================================================
__kernel void mtp_moe_build_expert_union_dual_tier_kernel(
    __global const uint* __restrict__ expert_ids,
    uint M,
    uint top_k,
    uint num_experts,
    uint split_threshold,
    __global uint* __restrict__ unique_expert_ids,
    __global uint* __restrict__ unique_pair_offsets,
    __global uint* __restrict__ unique_pair_counts,
    __global uint* __restrict__ sorted_token_ids,
    __global uint* __restrict__ inv_pair_pos,
    __global uint* __restrict__ num_unique_out,
    __global uint* __restrict__ sparse_expert_ids,
    __global uint* __restrict__ sparse_pair_offsets,
    __global uint* __restrict__ sparse_pair_counts,
    __global uint* __restrict__ num_sparse_out,
    __global uint* __restrict__ dense_expert_ids,
    __global uint* __restrict__ dense_pair_offsets,
    __global uint* __restrict__ dense_pair_counts,
    __global uint* __restrict__ num_dense_out) {
  const uint lid = get_local_id(0);
  const uint total_pairs = M * top_k;
  const uint eff_experts = min(num_experts, 512u);

  __local uint counts[512];
  __local uint loc_pair_off[512];
  __local uint loc_sparse_off[512];
  __local uint loc_dense_off[512];
  __local uint blk_pair_sum[32];
  __local uint blk_sparse_sum[32];
  __local uint blk_dense_sum[32];
  __local uint cursors[512];
  __local uint chunk_e[256];

  for (uint e = lid; e < 512u; e += 256u) {
    counts[e] = 0u;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  for (uint p = lid; p < total_pairs; p += 256u) {
    const uint e = OPT_LOAD_U32(expert_ids + p);
    if (e < eff_experts) {
      atomic_inc(&counts[e]);
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Level-1 scan: 32 threads each scan a 16-expert block in registers.
  if (lid < 32u) {
    const uint base = lid << 4;
    uint p_acc = 0u;
    uint s_acc = 0u;
    uint d_acc = 0u;
    for (uint i = 0u; i < 16u; ++i) {
      const uint e = base + i;
      const uint c = (e < eff_experts) ? counts[e] : 0u;
      loc_pair_off[e] = p_acc;
      loc_sparse_off[e] = s_acc;
      loc_dense_off[e] = d_acc;
      p_acc += c;
      if (c > 0u) {
        if (c <= split_threshold) {
          s_acc += 1u;
        } else {
          d_acc += 1u;
        }
      }
    }
    blk_pair_sum[lid] = p_acc;
    blk_sparse_sum[lid] = s_acc;
    blk_dense_sum[lid] = d_acc;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Level-2 combine: emit full union + disjoint sparse/dense lists in ascending ID order.
  const uint num_blks = (eff_experts + 15u) >> 4;
  for (uint e = lid; e < eff_experts; e += 256u) {
    const uint b_lim = e >> 4;
    uint p_base = 0u;
    uint s_base = 0u;
    uint d_base = 0u;
    for (uint b = 0u; b < b_lim; ++b) {
      p_base += blk_pair_sum[b];
      s_base += blk_sparse_sum[b];
      d_base += blk_dense_sum[b];
    }
    const uint c = counts[e];
    const uint off = p_base + loc_pair_off[e];
    cursors[e] = off;
    if (c > 0u) {
      const uint s_off = s_base + loc_sparse_off[e];
      const uint d_off = d_base + loc_dense_off[e];
      const uint u = s_off + d_off;
      unique_expert_ids[u] = e;
      unique_pair_offsets[u] = off;
      unique_pair_counts[u] = c;
      if (c <= split_threshold) {
        sparse_expert_ids[s_off] = e;
        sparse_pair_offsets[s_off] = off;
        sparse_pair_counts[s_off] = c;
      } else {
        dense_expert_ids[d_off] = e;
        dense_pair_offsets[d_off] = off;
        dense_pair_counts[d_off] = c;
      }
    }
  }
  if (lid == 0u) {
    uint total_s = 0u;
    uint total_d = 0u;
    for (uint b = 0u; b < num_blks; ++b) {
      total_s += blk_sparse_sum[b];
      total_d += blk_dense_sum[b];
    }
    num_unique_out[0] = total_s + total_d;
    num_sparse_out[0] = total_s;
    num_dense_out[0] = total_d;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Deterministic ascending-pair scatter into each expert's contiguous span.
  for (uint p_base = 0u; p_base < total_pairs; p_base += 256u) {
    const uint p = p_base + lid;
    uint e = 0xFFFFFFFFu;
    if (p < total_pairs) {
      const uint raw_e = OPT_LOAD_U32(expert_ids + p);
      if (raw_e < eff_experts) e = raw_e;
    }
    chunk_e[lid] = e;
    barrier(CLK_LOCAL_MEM_FENCE);

    uint rank = 0u;
    if (p < total_pairs) {
      if (e != 0xFFFFFFFFu) {
        for (uint k = 0u; k < lid; ++k) {
          rank += (chunk_e[k] == e) ? 1u : 0u;
        }
        const uint pos = cursors[e] + rank;
        sorted_token_ids[pos] = p / top_k;
        inv_pair_pos[p] = pos;
      } else {
        inv_pair_pos[p] = 0xFFFFFFFFu;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (p_base + 256u < total_pairs) {
      if (e != 0xFFFFFFFFu && rank == 0u) {
        const uint k_lim = min(256u, total_pairs - p_base);
        uint chunk_cnt = 1u;
        for (uint k = lid + 1u; k < k_lim; ++k) {
          chunk_cnt += (chunk_e[k] == e) ? 1u : 0u;
        }
        cursors[e] += chunk_cnt;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }
}
// END_V19_T04_DUAL_TIER_MOE
