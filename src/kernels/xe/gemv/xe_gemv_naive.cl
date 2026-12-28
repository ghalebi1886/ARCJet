#include "xe_quant_dequant.h"

// ============================================================================
// Naive SG=8 Coalesced Quantized GEMV Kernels (all 9 canonical matrix dtypes)
// y[n] = alpha * dot(dequant(W[n, :]), x[:]) + beta * y[n]
// Supports both dense (expert_ids == NULL) and expert-indexed 3D MoE weights.
// ============================================================================

inline __global const uchar* select_weight_ptr(__global const uchar* W_base,
                                               __global const uint* expert_ids,
                                               uint slot_idx,
                                               ulong expert_stride_bytes) {
  if (expert_ids == 0) {
    return W_base;
  }
  const uint eid = expert_ids[slot_idx];
  return (eid == 0xFFFFFFFFu) ? (__global const uchar*)0
                              : (W_base + (ulong)eid * expert_stride_bytes);
}

inline void write_y(__global float* y, uint n, float val, float alpha, float beta) {
  if (beta == 0.0f) {
    y[n] = alpha * val;
  } else {
    y[n] = fma(alpha, val, beta * y[n]);
  }
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemv_fp32(__global const uchar* W_base,
                        __global const float* x,
                        __global float* y,
                        __global const uint* expert_ids,
                        uint slot_idx,
                        ulong expert_stride_bytes,
                        uint N,
                        uint K,
                        float alpha,
                        float beta) {
  const uint n = get_global_id(0);
  if (n >= N) return;
  __global const float* W =
      (__global const float*)select_weight_ptr(W_base, expert_ids, slot_idx, expert_stride_bytes);
  write_y(y, n, (W != 0) ? dot_row_fp32(W, x, n, K) : 0.0f, alpha, beta);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemv_fp16_xe(__global const uchar* W_base,
                           __global const float* x,
                           __global float* y,
                           __global const uint* expert_ids,
                           uint slot_idx,
                           ulong expert_stride_bytes,
                           uint N,
                           uint K,
                           float alpha,
                           float beta) {
  const uint n = get_global_id(0);
  if (n >= N) return;
  __global const uchar* W = select_weight_ptr(W_base, expert_ids, slot_idx, expert_stride_bytes);
  write_y(y, n, (W != 0) ? dot_row_fp16_xe(W, x, n, K) : 0.0f, alpha, beta);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemv_w8_xe(__global const uchar* W_base,
                         __global const float* x,
                         __global float* y,
                         __global const uint* expert_ids,
                         uint slot_idx,
                         ulong expert_stride_bytes,
                         uint N,
                         uint K,
                         uint group_size,
                         float alpha,
                         float beta) {
  const uint n = get_global_id(0);
  if (n >= N) return;
  __global const uchar* W = select_weight_ptr(W_base, expert_ids, slot_idx, expert_stride_bytes);
  write_y(y, n, (W != 0) ? dot_row_w8_xe(W, x, n, N, K, group_size) : 0.0f, alpha, beta);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemv_w4_xe(__global const uchar* W_base,
                         __global const float* x,
                         __global float* y,
                         __global const uint* expert_ids,
                         uint slot_idx,
                         ulong expert_stride_bytes,
                         uint N,
                         uint K,
                         uint group_size,
                         uint has_zp,
                         float alpha,
                         float beta) {
  const uint n = get_global_id(0);
  if (n >= N) return;
  __global const uchar* W = select_weight_ptr(W_base, expert_ids, slot_idx, expert_stride_bytes);
  write_y(y, n, (W != 0) ? dot_row_w4_xe(W, x, n, N, K, group_size, has_zp) : 0.0f, alpha, beta);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemv_iq4_xs_xe(__global const uchar* W_base,
                             __global const float* x,
                             __global float* y,
                             __global const uint* expert_ids,
                             uint slot_idx,
                             ulong expert_stride_bytes,
                             uint N,
                             uint K,
                             float alpha,
                             float beta) {
  const uint n = get_global_id(0);
  if (n >= N) return;
  __global const uchar* W = select_weight_ptr(W_base, expert_ids, slot_idx, expert_stride_bytes);
  write_y(y, n, (W != 0) ? dot_row_iq4_xs_xe(W, x, n, N, K) : 0.0f, alpha, beta);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemv_q4_k_xe(__global const uchar* W_base,
                           __global const float* x,
                           __global float* y,
                           __global const uint* expert_ids,
                           uint slot_idx,
                           ulong expert_stride_bytes,
                           uint N,
                           uint K,
                           float alpha,
                           float beta) {
  const uint n = get_global_id(0);
  if (n >= N) return;
  __global const uchar* W = select_weight_ptr(W_base, expert_ids, slot_idx, expert_stride_bytes);
  write_y(y, n, (W != 0) ? dot_row_q4_k_xe(W, x, n, N, K) : 0.0f, alpha, beta);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemv_q5_k_xe(__global const uchar* W_base,
                           __global const float* x,
                           __global float* y,
                           __global const uint* expert_ids,
                           uint slot_idx,
                           ulong expert_stride_bytes,
                           uint N,
                           uint K,
                           float alpha,
                           float beta) {
  const uint n = get_global_id(0);
  if (n >= N) return;
  __global const uchar* W = select_weight_ptr(W_base, expert_ids, slot_idx, expert_stride_bytes);
  write_y(y, n, (W != 0) ? dot_row_q5_k_xe(W, x, n, N, K) : 0.0f, alpha, beta);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemv_q6_k_xe(__global const uchar* W_base,
                           __global const float* x,
                           __global float* y,
                           __global const uint* expert_ids,
                           uint slot_idx,
                           ulong expert_stride_bytes,
                           uint N,
                           uint K,
                           float alpha,
                           float beta) {
  const uint n = get_global_id(0);
  if (n >= N) return;
  __global const uchar* W = select_weight_ptr(W_base, expert_ids, slot_idx, expert_stride_bytes);
  write_y(y, n, (W != 0) ? dot_row_q6_k_xe(W, x, n, N, K) : 0.0f, alpha, beta);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemv_w6_xe(__global const uchar* W_base,
                         __global const float* x,
                         __global float* y,
                         __global const uint* expert_ids,
                         uint slot_idx,
                         ulong expert_stride_bytes,
                         uint N,
                         uint K,
                         uint group_size,
                         uint has_zp,
                         float alpha,
                         float beta) {
  const uint n = get_global_id(0);
  if (n >= N) return;
  __global const uchar* W = select_weight_ptr(W_base, expert_ids, slot_idx, expert_stride_bytes);
  write_y(y, n, (W != 0) ? dot_row_w6_xe(W, x, n, N, K, group_size, has_zp) : 0.0f, alpha, beta);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemv_w5_xe(__global const uchar* W_base,
                         __global const float* x,
                         __global float* y,
                         __global const uint* expert_ids,
                         uint slot_idx,
                         ulong expert_stride_bytes,
                         uint N,
                         uint K,
                         uint group_size,
                         uint has_zp,
                         float alpha,
                         float beta) {
  const uint n = get_global_id(0);
  if (n >= N) return;
  __global const uchar* W = select_weight_ptr(W_base, expert_ids, slot_idx, expert_stride_bytes);
  write_y(y, n, (W != 0) ? dot_row_w5_xe(W, x, n, N, K, group_size, has_zp) : 0.0f, alpha, beta);
}

// ============================================================================
// Token Embedding Lookup across all 11 canonical matrix dtypes
// out[t * K + c] = dequant(W[token_ids[t], c])
// ============================================================================

inline float dequant_elem_any(__global const uchar* W, uint dtype, uint N, uint K,
                              uint gs, uint has_zp, uint r, uint c) {
  if (dtype == 0u) {  // FP32
    return ((__global const float*)W)[(ulong)r * (ulong)K + (ulong)c];
  }
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb = r >> 3;
  const uint lane = r & 7u;

  if (dtype == 1u) {  // FP16_XE
    const uint kb16 = ((K + 15u) & ~15u) >> 4;
    const uint kb = c >> 4;
    const uint u = (c & 15u) >> 1;
    __global const uint* p1 = (__global const uint*)W;
    const uint w = p1[((ulong)nb * (ulong)kb16 + (ulong)kb) * 64ul + (ulong)u * 8ul + (ulong)lane];
    return u16_to_f32((ushort)((c & 1u) ? (w >> 16) : (w & 0xFFFFu)));
  }
  if (dtype == 2u || dtype == 3u) {  // W8_XE / Q8_0_XE
    const uint eff_gs = (dtype == 3u || gs == 0u) ? 32u : gs;
    const uint k_pad = align_up_u32(K, eff_gs);
    const uint kb32 = k_pad >> 5;
    const uint num_kg = k_pad / eff_gs;
    const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 256ul;
    __global const uint* p1 = (__global const uint*)W;
    __global const ushort* p2 = (__global const ushort*)(W + p1_bytes);
    const uint kb = c >> 5;
    const uint u = (c & 31u) >> 2;
    const uint w = p1[((ulong)nb * (ulong)kb32 + (ulong)kb) * 64ul + (ulong)u * 8ul + (ulong)lane];
    const char q = (char)((w >> ((c & 3u) * 8u)) & 0xFFu);
    const float sc = u16_to_f32(p2[soa_sg8_idx(nb, c / eff_gs, num_kg, lane)]);
    return sc * (float)q;
  }
  if (dtype == 4u) {  // W4_XE
    const uint eff_gs = (gs == 0u) ? 32u : gs;
    const uint k_pad = align_up_u32(K, eff_gs);
    const uint kb32 = k_pad >> 5;
    const uint num_kg = k_pad / eff_gs;
    const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;
    const ulong p2_bytes = (ulong)nb_cnt * (ulong)num_kg * 16ul;
    __global const uint* p1 = (__global const uint*)W;
    __global const ushort* p2 = (__global const ushort*)(W + p1_bytes);
    __global const ushort* p3 = (__global const ushort*)(W + p1_bytes + p2_bytes);
    const uint kb = c >> 5;
    const uint u = (c & 31u) >> 3;
    const uint nib = c & 7u;
    const uint w = p1[((ulong)nb * (ulong)kb32 + (ulong)kb) * 32ul + (ulong)u * 8ul + (ulong)lane];
    const uint q = (w >> (nib * 4u)) & 0xFu;
    const ulong sidx = soa_sg8_idx(nb, c / eff_gs, num_kg, lane);
    const ushort sw = p2[sidx];
    if (has_zp == 2u) {
      const float sc = decode_w4_sw_scale(sw);
      return sc * ((float)q - decode_w4_sw_zero(sw));
    }
    const float sc = u16_to_f32(sw);
    if (has_zp) {
      return (float)q * sc - u16_to_f32(p3[sidx]);
    }
    return sc * (float)((int)q - 8);
  }
  if (dtype == 9u) {  // W6_XE
    const uint eff_gs = (gs == 32u || gs == 64u) ? gs : 64u;
    const uint k_pad = align_up_u32(K, eff_gs);
    const uint kb32 = k_pad >> 5;
    const uint num_kg = k_pad / eff_gs;
    const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 192ul;
    __global const uint* p1 = (__global const uint*)W;
    __global const ushort* p2 = (__global const ushort*)(W + p1_bytes);
    const uint kb = c >> 5;
    const uint rem = c & 31u;
    const uint half_id = rem >> 4;
    const uint pos = rem & 15u;
    const uint d_base = half_id * 3u;
    const uint grp = pos >> 2;
    const uint vshift = (pos & 3u) * 8u;
    const ulong base = ((ulong)nb * (ulong)kb32 + (ulong)kb) * 48ul + (ulong)lane;
    uint u6 = 0u;
    if (grp < 3u) {
      u6 = (p1[base + (ulong)(d_base + grp) * 8ul] >> (vshift + 2u)) & 0x3Fu;
    } else {
      const uint b0 = (p1[base + (ulong)(d_base + 0u) * 8ul] >> vshift) & 3u;
      const uint b1 = (p1[base + (ulong)(d_base + 1u) * 8ul] >> vshift) & 3u;
      const uint b2 = (p1[base + (ulong)(d_base + 2u) * 8ul] >> vshift) & 3u;
      u6 = b0 | (b1 << 2) | (b2 << 4);
    }
    const int q_s = (u6 >= 32u) ? ((int)u6 - 64) : (int)u6;
    const ushort sw = p2[soa_sg8_idx(nb, c / eff_gs, num_kg, lane)];
    const float sc = u16_to_f32(has_zp ? (ushort)((sw & 0x03FFu) << 5) : sw);
    const int zs = has_zp ? ((int)(sw >> 10) - 32) : 0;
    return sc * (float)(q_s - zs);
  }
  if (dtype == 10u) {  // W5_XE
    const uint eff_gs = (gs == 32u || gs == 64u) ? gs : 64u;
    const uint k_pad = align_up_u32(K, 64u);
    const uint kb64 = k_pad >> 6;
    const uint num_kg = k_pad / eff_gs;
    const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb64 * 320ul;
    __global const uint* p1 = (__global const uint*)W;
    __global const ushort* p2 = (__global const ushort*)(W + p1_bytes);
    const uint k64 = c >> 6;
    const uint sub = (c >> 5) & 1u;
    const uint rem = c & 31u;
    const uint m = (rem >> 2) & 3u;
    const uint vshift = (rem & 3u) * 8u;
    const ulong sb =
        ((ulong)nb * (ulong)kb64 + (ulong)k64) * 80ul + (ulong)(sub * 40u) + (ulong)lane;
    uint u5 = 0u;
    if (rem < 16u) {
      u5 = (p1[sb + (ulong)m * 8ul] >> (vshift + 3u)) & 0x1Fu;
    } else {
      const uint wp = (p1[sb + (ulong)m * 8ul] >> vshift) & 7u;
      const uint wq = (p1[sb + 32ul] >> (vshift + m * 2u)) & 3u;
      u5 = (wp << 2) | wq;
    }
    const int q_s = (u5 >= 16u) ? ((int)u5 - 32) : (int)u5;
    const ushort sw = p2[soa_sg8_idx(nb, c / eff_gs, num_kg, lane)];
    const float sc = u16_to_f32(has_zp ? (ushort)((sw & 0x07FFu) << 4) : sw);
    const int zs = has_zp ? ((int)(sw >> 11) - 16) : 0;
    return sc * (float)(q_s - zs);
  }
  // K-quants: K_pad = align_up(K, 256)
  const uint k_pad = (K + 255u) & ~255u;
  const uint kb32 = k_pad >> 5;
  const uint kb256 = k_pad >> 8;
  const uint kb = c >> 5;
  const uint u = (c & 31u) >> 3;
  const uint nib = c & 7u;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;
  __global const uint* p1 = (__global const uint*)W;
  const uint w = p1[((ulong)nb * (ulong)kb32 + (ulong)kb) * 32ul + (ulong)u * 8ul + (ulong)lane];
  const uint lo = (w >> (nib * 4u)) & 0xFu;

  if (dtype == 5u) {  // IQ4_XS_XE
    const ulong p2_bytes = (ulong)nb_cnt * (ulong)kb32 * 8ul;
    __global const char* p2 = (__global const char*)(W + p1_bytes);
    __global const ushort* p3 = (__global const ushort*)(W + p1_bytes + p2_bytes);
    const float d = u16_to_f32(p3[soa_sg8_idx(nb, c >> 8, kb256, lane)]);
    const float ls = (float)p2[soa_sg8_idx(nb, kb, kb32, lane)];
    return d * ls * (float)kValuesIQ4NL[lo];
  }
  if (dtype == 6u) {  // Q4_K_XE
    const ulong p2_bytes = (ulong)nb_cnt * (ulong)kb32 * 16ul;
    __global const ushort* p2 = (__global const ushort*)(W + p1_bytes);
    __global const uint* p3 = (__global const uint*)(W + p1_bytes + p2_bytes);
    const ushort scm = p2[soa_sg8_idx(nb, kb, kb32, lane)];
    const uint dd = p3[soa_sg8_idx(nb, c >> 8, kb256, lane)];
    const float d = u16_to_f32((ushort)(dd & 0xFFFFu));
    const float dm = u16_to_f32((ushort)(dd >> 16));
    return d * (float)(scm & 0xFFu) * (float)lo - dm * (float)(scm >> 8);
  }
  if (dtype == 7u) {  // Q5_K_XE
    const ulong p2_bytes = (ulong)nb_cnt * (ulong)kb32 * 32ul;
    const ulong p3_bytes = (ulong)nb_cnt * (ulong)kb32 * 16ul;
    __global const uint* p2 = (__global const uint*)(W + p1_bytes);
    __global const ushort* p3 = (__global const ushort*)(W + p1_bytes + p2_bytes);
    __global const uint* p4 = (__global const uint*)(W + p1_bytes + p2_bytes + p3_bytes);
    const uint hi_w = p2[soa_sg8_idx(nb, kb, kb32, lane)];
    const uint q = lo | (((hi_w >> (c & 31u)) & 1u) << 4);
    const ushort scm = p3[soa_sg8_idx(nb, kb, kb32, lane)];
    const uint dd = p4[soa_sg8_idx(nb, c >> 8, kb256, lane)];
    const float d = u16_to_f32((ushort)(dd & 0xFFFFu));
    const float dm = u16_to_f32((ushort)(dd >> 16));
    return d * (float)(scm & 0xFFu) * (float)q - dm * (float)(scm >> 8);
  }
  if (dtype == 8u) {  // Q6_K_XE
    const uint kb16 = k_pad >> 4;
    const ulong p2_bytes = (ulong)nb_cnt * (ulong)kb32 * 64ul;
    const ulong p3_bytes = (ulong)nb_cnt * (ulong)kb16 * 8ul;
    __global const uint* p2 = (__global const uint*)(W + p1_bytes);
    __global const char* p3 = (__global const char*)(W + p1_bytes + p2_bytes);
    __global const ushort* p4 = (__global const ushort*)(W + p1_bytes + p2_bytes + p3_bytes);
    const uint rem = c & 31u;
    const uint u2 = rem >> 4;
    const uint pos = rem & 15u;
    const uint cw = p2[((ulong)nb * (ulong)kb32 + (ulong)kb) * 16ul + (ulong)u2 * 8ul + (ulong)lane];
    const uint hi = (cw >> (pos * 2u)) & 3u;
    const int q = (int)(lo | (hi << 4)) - 32;
    const float sc = (float)p3[soa_sg8_idx(nb, c >> 4, kb16, lane)];
    const float d = u16_to_f32(p4[soa_sg8_idx(nb, c >> 8, kb256, lane)]);
    return d * sc * (float)q;
  }
  return 0.0f;
}

__kernel void embed_lookup_any(__global const uchar* W,
                               __global const uint* token_ids,
                               __global float* out,
                               uint dtype,
                               uint N,
                               uint K,
                               uint group_size,
                               uint has_zp,
                               uint T) {
  const uint c = get_global_id(0);
  const uint t = get_global_id(1);
  if (c >= K || t >= T) return;
  const uint r = token_ids[t];
  if (r >= N) {
    out[(ulong)t * (ulong)K + (ulong)c] = 0.0f;
    return;
  }
  out[(ulong)t * (ulong)K + (ulong)c] = dequant_elem_any(W, dtype, N, K, group_size, has_zp, r, c);
}
