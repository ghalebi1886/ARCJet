#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable

inline float sigmoid_f(float x) {
  return 1.0f / (1.0f + exp(-x));
}

inline float u16_to_f32(ushort h) {
  return (float)as_half(h);
}

inline ushort f32_to_u16(float f) {
  return as_ushort((half)f);
}

inline float wg_reduce_sum_64_sg16(float val, __local float* sg_sums) {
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

inline void rope_neox_pair(float x0, float x1, uint j, uint rotary_dim, uint pos,
                           float rope_theta, float* o0, float* o1) {
  const float exp_arg = -2.0f * (float)j / (float)rotary_dim;
  const float freq = powr(rope_theta, exp_arg);
  const float angle = (float)pos * freq;
  float c;
  const float s = sincos(angle, &c);
  *o0 = fma(x0, c, -x1 * s);
  *o1 = fma(x0, s, x1 * c);
}

// ============================================================================
// 1. Fused QKV Prep (single dispatch for Q+gate + Q-RMSNorm + NeoX M-RoPE
//                    AND K-RMSNorm + NeoX M-RoPE + FP16 K/V cache append!)
// ============================================================================

#ifndef ARCJET_QSA_FSA_ONLY
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_prepare_qkv_fused_kernel(__global const float* q_gate_raw,
                                           __global const float* k_raw,
                                           __global const float* v_raw,
                                           __global const float* q_norm,
                                           __global const float* k_norm,
                                           __global float* q_out,
                                           __global float* gate_out,
                                           __global ushort* k_cache_fp16,
                                           __global ushort* v_cache_fp16,
                                           __global float* debug_q_normed,
                                           __global float* debug_k_normed,
                                           uint pos0,
                                           uint T,
                                           uint num_q_heads,
                                           uint num_kv_heads,
                                           uint head_dim,
                                           uint rotary_dim,
                                           float rope_theta,
                                           float eps) {
  const uint wg = get_group_id(0);
  const uint lid = get_local_id(0);
  const uint tq = T * num_q_heads;
  const uint n_pairs = rotary_dim >> 1;

  __local float sg_sums[4];

  if (wg < tq) {
    // Q + gate branch
    const uint t = wg / num_q_heads;
    const uint h = wg % num_q_heads;
    const uint pos = pos0 + t;
    const ulong q_dim = (ulong)num_q_heads * (ulong)head_dim;
    __global const float* src_q =
        q_gate_raw + (ulong)t * 2ul * q_dim + (ulong)h * 2ul * (ulong)head_dim;
    __global const float* src_g = src_q + (ulong)head_dim;
    __global float* dst_q = q_out + (ulong)t * q_dim + (ulong)h * (ulong)head_dim;
    __global float* dst_g = gate_out + (ulong)t * q_dim + (ulong)h * (ulong)head_dim;
    __global float* dbg_q = (debug_q_normed != 0)
        ? (debug_q_normed + (ulong)t * q_dim + (ulong)h * (ulong)head_dim)
        : 0;

    float sq = 0.0f;
    for (uint d = lid; d < head_dim; d += 64u) {
      const float v = src_q[d];
      sq = fma(v, v, sq);
      dst_g[d] = src_g[d];
    }
    const float total = wg_reduce_sum_64_sg16(sq, sg_sums);
    const float inv_rms = rsqrt(total / (float)head_dim + eps);

    for (uint j = lid; j < n_pairs; j += 64u) {
      const float x0 = src_q[j] * inv_rms * q_norm[j];
      const float x1 = src_q[j + n_pairs] * inv_rms * q_norm[j + n_pairs];
      if (dbg_q != 0) {
        dbg_q[j] = x0;
        dbg_q[j + n_pairs] = x1;
      }
      float r0, r1;
      rope_neox_pair(x0, x1, j, rotary_dim, pos, rope_theta, &r0, &r1);
      dst_q[j] = r0;
      dst_q[j + n_pairs] = r1;
    }
    for (uint d = rotary_dim + lid; d < head_dim; d += 64u) {
      const float v = src_q[d] * inv_rms * q_norm[d];
      if (dbg_q != 0) dbg_q[d] = v;
      dst_q[d] = v;
    }
  } else {
    // K + V cache append branch
    const uint local_wg = wg - tq;
    if (local_wg >= T * num_kv_heads) return;
    const uint t = local_wg / num_kv_heads;
    const uint h = local_wg % num_kv_heads;
    const uint pos = pos0 + t;
    const ulong kv_dim = (ulong)num_kv_heads * (ulong)head_dim;
    __global const float* src_k = k_raw + (ulong)t * kv_dim + (ulong)h * (ulong)head_dim;
    __global const float* src_v = v_raw + (ulong)t * kv_dim + (ulong)h * (ulong)head_dim;
    __global ushort* dst_k = k_cache_fp16 + (ulong)pos * kv_dim + (ulong)h * (ulong)head_dim;
    __global ushort* dst_v = v_cache_fp16 + (ulong)pos * kv_dim + (ulong)h * (ulong)head_dim;
    __global float* dbg_k = (debug_k_normed != 0)
        ? (debug_k_normed + (ulong)t * kv_dim + (ulong)h * (ulong)head_dim)
        : 0;

    float sq = 0.0f;
    for (uint d = lid; d < head_dim; d += 64u) {
      const float v = src_k[d];
      sq = fma(v, v, sq);
      dst_v[d] = f32_to_u16(src_v[d]);
    }
    const float total = wg_reduce_sum_64_sg16(sq, sg_sums);
    const float inv_rms = rsqrt(total / (float)head_dim + eps);

    for (uint j = lid; j < n_pairs; j += 64u) {
      const float x0 = src_k[j] * inv_rms * k_norm[j];
      const float x1 = src_k[j + n_pairs] * inv_rms * k_norm[j + n_pairs];
      if (dbg_k != 0) {
        dbg_k[j] = x0;
        dbg_k[j + n_pairs] = x1;
      }
      float r0, r1;
      rope_neox_pair(x0, x1, j, rotary_dim, pos, rope_theta, &r0, &r1);
      dst_k[j] = f32_to_u16(r0);
      dst_k[j + n_pairs] = f32_to_u16(r1);
    }
    for (uint d = rotary_dim + lid; d < head_dim; d += 64u) {
      const float v = src_k[d] * inv_rms * k_norm[d];
      if (dbg_k != 0) dbg_k[d] = v;
      dst_k[d] = f32_to_u16(v);
    }
  }
}

// ============================================================================
// 2. Fused Indexer Q + K_raw Update & Indexer K_pool Update
// ============================================================================

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_indexer_q_kraw_fused_kernel(__global const float* idx_q_raw,
                                              __global const float* idx_k_raw,
                                              __global const float* idx_q_norm,
                                              __global float* idx_q_out,
                                              __global ushort* idx_k_raw_cache_fp16,
                                              uint pos0,
                                              uint T,
                                              uint indexer_n_heads,
                                              uint indexer_head_dim,
                                              uint rotary_dim,
                                              float rope_theta,
                                              float eps) {
  const uint wg = get_group_id(0);
  const uint lid = get_local_id(0);
  const uint tq = T * indexer_n_heads;
  __local float sg_sums[4];

  if (wg < tq) {
    const uint t = wg / indexer_n_heads;
    const uint pos = pos0 + t;
    const ulong off = (ulong)wg * (ulong)indexer_head_dim;
    __global const float* src = idx_q_raw + off;
    __global float* dst = idx_q_out + off;

    float sq = 0.0f;
    for (uint d = lid; d < indexer_head_dim; d += 64u) {
      const float v = src[d];
      sq = fma(v, v, sq);
    }
    const float total = wg_reduce_sum_64_sg16(sq, sg_sums);
    const float inv_rms = rsqrt(total / (float)indexer_head_dim + eps);

    const uint eff_rot = min(rotary_dim, indexer_head_dim);
    const uint n_pairs = eff_rot >> 1;
    for (uint j = lid; j < n_pairs; j += 64u) {
      const float x0 = src[j] * inv_rms * idx_q_norm[j];
      const float x1 = src[j + n_pairs] * inv_rms * idx_q_norm[j + n_pairs];
      float r0, r1;
      rope_neox_pair(x0, x1, j, eff_rot, pos, rope_theta, &r0, &r1);
      dst[j] = r0;
      dst[j + n_pairs] = r1;
    }
    for (uint d = eff_rot + lid; d < indexer_head_dim; d += 64u) {
      dst[d] = src[d] * inv_rms * idx_q_norm[d];
    }
  } else {
    const uint t = wg - tq;
    if (t >= T) return;
    __global const float* src = idx_k_raw + (ulong)t * (ulong)indexer_head_dim;
    __global ushort* dst = idx_k_raw_cache_fp16 + (ulong)(pos0 + t) * (ulong)indexer_head_dim;
    for (uint d = lid; d < indexer_head_dim; d += 64u) {
      dst[d] = f32_to_u16(src[d]);
    }
  }
}

// Single-token (T=1) fused indexer Q + K_raw + conditional K_pool update:
// WG 0..idx_nh-1 process idx_q heads; WG idx_nh writes idx_k_raw[pos0] and,
// whenever (pos0 + 1) % kpool == 0, immediately pools [pos0-kpool+1..pos0]
// into idx_k_pool[pos0 / kpool] — eliminating a separate k_pool launch & barrier!
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_indexer_q_kraw_kpool_decode_kernel(__global const float* idx_q_raw,
                                                     __global const float* idx_k_raw,
                                                     __global const float* idx_q_norm,
                                                     __global const float* idx_k_norm,
                                                     __global float* idx_q_out,
                                                     __global ushort* idx_k_raw_cache_fp16,
                                                     __global ushort* idx_k_pool_cache_fp16,
                                                     uint pos0,
                                                     uint indexer_n_heads,
                                                     uint indexer_head_dim,
                                                     uint rotary_dim,
                                                     float rope_theta,
                                                     uint kpool,
                                                     float eps) {
  const uint wg = get_group_id(0);
  const uint lid = get_local_id(0);
  __local float sg_sums[4];
  __local float lmean[256];

  if (wg < indexer_n_heads) {
    const ulong off = (ulong)wg * (ulong)indexer_head_dim;
    __global const float* src = idx_q_raw + off;
    __global float* dst = idx_q_out + off;

    float sq = 0.0f;
    for (uint d = lid; d < indexer_head_dim; d += 64u) {
      const float v = src[d];
      sq = fma(v, v, sq);
    }
    const float total = wg_reduce_sum_64_sg16(sq, sg_sums);
    const float inv_rms = rsqrt(total / (float)indexer_head_dim + eps);

    const uint eff_rot = min(rotary_dim, indexer_head_dim);
    const uint n_pairs = eff_rot >> 1;
    for (uint j = lid; j < n_pairs; j += 64u) {
      const float x0 = src[j] * inv_rms * idx_q_norm[j];
      const float x1 = src[j + n_pairs] * inv_rms * idx_q_norm[j + n_pairs];
      float r0, r1;
      rope_neox_pair(x0, x1, j, eff_rot, pos0, rope_theta, &r0, &r1);
      dst[j] = r0;
      dst[j + n_pairs] = r1;
    }
    for (uint d = eff_rot + lid; d < indexer_head_dim; d += 64u) {
      dst[d] = src[d] * inv_rms * idx_q_norm[d];
    }
  } else if (wg == indexer_n_heads) {
    __global ushort* kraw_dst = idx_k_raw_cache_fp16 + (ulong)pos0 * (ulong)indexer_head_dim;
    for (uint d = lid; d < indexer_head_dim; d += 64u) {
      kraw_dst[d] = f32_to_u16(idx_k_raw[d]);
    }
    if (kpool > 0u && ((pos0 + 1u) % kpool) == 0u && indexer_head_dim <= 256u) {
      barrier(CLK_GLOBAL_MEM_FENCE);
      const uint b = pos0 / kpool;
      const uint block_pos = b * kpool;
      const float inv_kp = 1.0f / (float)kpool;
      float sq = 0.0f;
      for (uint d = lid; d < indexer_head_dim; d += 64u) {
        float acc = 0.0f;
        for (uint r = 0u; r < kpool; ++r) {
          acc += u16_to_f32(
              idx_k_raw_cache_fp16[(ulong)(block_pos + r) * (ulong)indexer_head_dim + (ulong)d]);
        }
        const float m = acc * inv_kp;
        lmean[d] = m;
        sq = fma(m, m, sq);
      }
      const float total = wg_reduce_sum_64_sg16(sq, sg_sums);
      const float inv_rms = rsqrt(total / (float)indexer_head_dim + eps);

      __global ushort* dst = idx_k_pool_cache_fp16 + (ulong)b * (ulong)indexer_head_dim;
      const uint eff_rot = min(rotary_dim, indexer_head_dim);
      const uint n_pairs = eff_rot >> 1;
      for (uint j = lid; j < n_pairs; j += 64u) {
        const float x0 = lmean[j] * inv_rms * idx_k_norm[j];
        const float x1 = lmean[j + n_pairs] * inv_rms * idx_k_norm[j + n_pairs];
        float r0, r1;
        rope_neox_pair(x0, x1, j, eff_rot, block_pos, rope_theta, &r0, &r1);
        dst[j] = f32_to_u16(r0);
        dst[j + n_pairs] = f32_to_u16(r1);
      }
      for (uint d = eff_rot + lid; d < indexer_head_dim; d += 64u) {
        dst[d] = f32_to_u16(lmean[d] * inv_rms * idx_k_norm[d]);
      }
    }
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_indexer_k_pool_kernel(__global const ushort* idx_k_raw_cache_fp16,
                                        __global const float* idx_k_norm,
                                        __global ushort* idx_k_pool_cache_fp16,
                                        uint first_pool,
                                        uint num_new_pools,
                                        uint indexer_head_dim,
                                        uint rotary_dim,
                                        float rope_theta,
                                        uint kpool,
                                        float eps) {
  const uint pi = get_group_id(0);
  const uint lid = get_local_id(0);
  if (pi >= num_new_pools) return;
  const uint b = first_pool + pi;
  const uint block_pos = b * kpool;

  __local float sg_sums[4];
  __local float lmean[256];
  const float inv_kp = 1.0f / (float)kpool;

  float sq = 0.0f;
  for (uint d = lid; d < indexer_head_dim; d += 64u) {
    float acc = 0.0f;
    for (uint r = 0; r < kpool; ++r) {
      acc += u16_to_f32(
          idx_k_raw_cache_fp16[(ulong)(block_pos + r) * (ulong)indexer_head_dim + (ulong)d]);
    }
    const float m = acc * inv_kp;
    lmean[d] = m;
    sq = fma(m, m, sq);
  }
  const float total = wg_reduce_sum_64_sg16(sq, sg_sums);
  const float inv_rms = rsqrt(total / (float)indexer_head_dim + eps);

  __global ushort* dst = idx_k_pool_cache_fp16 + (ulong)b * (ulong)indexer_head_dim;
  const uint eff_rot = min(rotary_dim, indexer_head_dim);
  const uint n_pairs = eff_rot >> 1;
  for (uint j = lid; j < n_pairs; j += 64u) {
    const float x0 = lmean[j] * inv_rms * idx_k_norm[j];
    const float x1 = lmean[j + n_pairs] * inv_rms * idx_k_norm[j + n_pairs];
    float r0, r1;
    rope_neox_pair(x0, x1, j, eff_rot, block_pos, rope_theta, &r0, &r1);
    dst[j] = f32_to_u16(r0);
    dst[j + n_pairs] = f32_to_u16(r1);
  }
  for (uint d = eff_rot + lid; d < indexer_head_dim; d += 64u) {
    dst[d] = f32_to_u16(lmean[d] * inv_rms * idx_k_norm[d]);
  }
}

// ============================================================================
// 3. Fast QSA Indexer Top-K Selection (register-cached 4-head coalesced dots
//    + exact O(N) 4-pass radix threshold + linear prefix-scan tie-breaking)
//    Preserves exact gx=1, lx=64 DecodeGraph contract & mutable arg 4 = pos0!
// ============================================================================

inline uint float_to_sortable_u32(float f) {
  const uint bits = as_uint(f + 0.0f);  // canonicalize -0.0f -> +0.0f
  return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_indexer_select_fast_kernel(__global const float* idx_q,
                                             __global const ushort* idx_k_pool_fp16,
                                             __global float* idx_scores,
                                             __global uchar* visible_mask,
                                             uint pos0,
                                             uint T,
                                             uint indexer_n_heads,
                                             uint indexer_head_dim,
                                             uint kpool,
                                             uint indexer_budget) {
  const uint t = get_group_id(0);
  const uint lid = get_local_id(0);
  if (t >= T) return;

  const uint sg_id = get_sub_group_id();        // 0..3
  const uint lane = get_sub_group_local_id();   // 0..15

  const uint seq_stride = pos0 + T;
  const uint visible_seq_len = pos0 + t + 1u;
  const uint n_pool = visible_seq_len / kpool;
  const uint max_top_pools = indexer_budget / kpool;
  const uint pool_stride = (seq_stride / kpool) + 1u;

  __global uchar* mask = visible_mask + (ulong)t * (ulong)seq_stride;
  if (n_pool <= max_top_pools) {
    for (uint p = lid; p < visible_seq_len; p += 64u) mask[p] = 1;
    for (uint p = visible_seq_len + lid; p < seq_stride; p += 64u) mask[p] = 0;
    return;
  }

  const bool mask_u32_aligned = (((ulong)mask & 3ul) == 0ul);
  if (mask_u32_aligned) {
    const uint seq4 = seq_stride >> 2;
    __global uint* mask4 = (__global uint*)mask;
    for (uint p4 = lid; p4 < seq4; p4 += 64u) mask4[p4] = 0u;
    for (uint p = (seq4 << 2) + lid; p < seq_stride; p += 64u) mask[p] = 0;
  } else {
    for (uint p = lid; p < seq_stride; p += 64u) mask[p] = 0;
  }
  barrier(CLK_GLOBAL_MEM_FENCE);

  __local uint lkeys[4096];  // 16 KiB SLM for sortable uint32 keys (n_pool <= 4096)
  __local uint sg_c0[2][4];
  __local uint sg_c1[2][4];
  __local uint sg_c2[2][4];
  __local uint sg_counts[4];

  const uint iq_len = indexer_n_heads * indexer_head_dim;
  __global const float* iq_t = idx_q + (ulong)t * (ulong)iq_len;
  __global float* scores = idx_scores + (ulong)t * (ulong)pool_stride;
  const float scale = rsqrt((float)indexer_head_dim);
  const bool use_lkeys = (n_pool <= 4096u);

  if (indexer_n_heads == 4u && indexer_head_dim == 128u) {
    // Fast path: all 4 heads (128 floats each) cached in registers across 16 lanes (8 floats/lane)!
    // Each subgroup processes 1 pool block at a time with ONE coalesced vload8 (16B/lane = 256B/SG)!
    const float8 q0 = vload8(lane, iq_t + 0u);
    const float8 q1 = vload8(lane, iq_t + 128u);
    const float8 q2 = vload8(lane, iq_t + 256u);
    const float8 q3 = vload8(lane, iq_t + 384u);

    __global const half* kpool_h = (__global const half*)idx_k_pool_fp16;
    for (uint b = sg_id; b < n_pool; b += 4u) {
      const float8 kv = convert_float8(vload8(lane, kpool_h + (ulong)b * 128ul));

      float p0 = fma(q0.s0, kv.s0, fma(q0.s1, kv.s1, fma(q0.s2, kv.s2, q0.s3 * kv.s3)));
      p0 = fma(q0.s4, kv.s4, fma(q0.s5, kv.s5, fma(q0.s6, kv.s6, fma(q0.s7, kv.s7, p0))));
      float p1 = fma(q1.s0, kv.s0, fma(q1.s1, kv.s1, fma(q1.s2, kv.s2, q1.s3 * kv.s3)));
      p1 = fma(q1.s4, kv.s4, fma(q1.s5, kv.s5, fma(q1.s6, kv.s6, fma(q1.s7, kv.s7, p1))));
      float p2 = fma(q2.s0, kv.s0, fma(q2.s1, kv.s1, fma(q2.s2, kv.s2, q2.s3 * kv.s3)));
      p2 = fma(q2.s4, kv.s4, fma(q2.s5, kv.s5, fma(q2.s6, kv.s6, fma(q2.s7, kv.s7, p2))));
      float p3 = fma(q3.s0, kv.s0, fma(q3.s1, kv.s1, fma(q3.s2, kv.s2, q3.s3 * kv.s3)));
      p3 = fma(q3.s4, kv.s4, fma(q3.s5, kv.s5, fma(q3.s6, kv.s6, fma(q3.s7, kv.s7, p3))));

      const float d0 = sub_group_reduce_add(p0);
      const float d1 = sub_group_reduce_add(p1);
      const float d2 = sub_group_reduce_add(p2);
      const float d3 = sub_group_reduce_add(p3);

      if (lane == 0u) {
        float acc = 0.0f;
        if (d0 > 0.0f) acc += d0 * scale;
        if (d1 > 0.0f) acc += d1 * scale;
        if (d2 > 0.0f) acc += d2 * scale;
        if (d3 > 0.0f) acc += d3 * scale;
        scores[b] = acc;
        if (use_lkeys) lkeys[b] = float_to_sortable_u32(acc);
      }
    }
  } else {
    for (uint b = lid; b < n_pool; b += 64u) {
      __global const ushort* kb = idx_k_pool_fp16 + (ulong)b * (ulong)indexer_head_dim;
      float acc = 0.0f;
      for (uint h = 0u; h < indexer_n_heads; ++h) {
        __global const float* qh = iq_t + (ulong)h * (ulong)indexer_head_dim;
        float dot = 0.0f;
        for (uint d = 0u; d < indexer_head_dim; ++d) {
          dot = fma(qh[d], u16_to_f32(kb[d]), dot);
        }
        if (dot > 0.0f) acc += dot * scale;
      }
      scores[b] = acc;
      if (use_lkeys) lkeys[b] = float_to_sortable_u32(acc);
    }
  }

  // Ensure global writes to scores[b] are visible across WG when !use_lkeys (n_pool > 4096)
  barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);

  // Zero-atomic parallel binary search on sortable uint32 keys!
  // Cache up to 10 keys/thread in registers when n_pool <= 640 (covers seq <= 2560!).
  uint rkeys[10];
  uint rcnt = 0u;
  uint loc_min = 0xFFFFFFFFu;
  uint loc_max = 0u;
  const bool use_rkeys = (n_pool <= 640u);
  if (use_rkeys) {
    for (uint b = lid; b < n_pool; b += 64u) {
      const uint k = lkeys[b];
      rkeys[rcnt++] = k;
      loc_min = min(loc_min, k);
      loc_max = max(loc_max, k);
    }
  } else {
    for (uint b = lid; b < n_pool; b += 64u) {
      const uint k = use_lkeys ? lkeys[b] : float_to_sortable_u32(scores[b]);
      loc_min = min(loc_min, k);
      loc_max = max(loc_max, k);
    }
  }

  // WG min & max reduction
  uint sg_mn = sub_group_reduce_min(loc_min);
  if (lane == 0u) sg_counts[sg_id] = sg_mn;
  barrier(CLK_LOCAL_MEM_FENCE);
  uint lo = min(min(sg_counts[0], sg_counts[1]), min(sg_counts[2], sg_counts[3]));
  barrier(CLK_LOCAL_MEM_FENCE);

  uint sg_mx = sub_group_reduce_max(loc_max);
  if (lane == 0u) sg_counts[sg_id] = sg_mx;
  barrier(CLK_LOCAL_MEM_FENCE);
  uint hi = max(max(sg_counts[0], sg_counts[1]), max(sg_counts[2], sg_counts[3]));
  barrier(CLK_LOCAL_MEM_FENCE);

  // Exact 4-way (2-bit/iter) parallel search with double-buffered SLM -> ONLY ~12 barriers total!
  uint iter = 0u;
  while (lo < hi) {
    const uint span = hi - lo;
    const uint buf = iter & 1u;
    if (span >= 3u) {
      const uint q1 = lo + (span >> 2);
      const uint q2 = lo + (span >> 1);
      const uint q3 = hi - (span >> 2);
      uint c1 = 0u, c2 = 0u, c3 = 0u;
      if (use_rkeys) {
        for (uint i = 0u; i < rcnt; ++i) {
          const uint k = rkeys[i];
          c1 += (k > q1) ? 1u : 0u;
          c2 += (k > q2) ? 1u : 0u;
          c3 += (k > q3) ? 1u : 0u;
        }
      } else if (use_lkeys) {
        for (uint b = lid; b < n_pool; b += 64u) {
          const uint k = lkeys[b];
          c1 += (k > q1) ? 1u : 0u;
          c2 += (k > q2) ? 1u : 0u;
          c3 += (k > q3) ? 1u : 0u;
        }
      } else {
        for (uint b = lid; b < n_pool; b += 64u) {
          const uint k = float_to_sortable_u32(scores[b]);
          c1 += (k > q1) ? 1u : 0u;
          c2 += (k > q2) ? 1u : 0u;
          c3 += (k > q3) ? 1u : 0u;
        }
      }
      const uint s1 = sub_group_reduce_add(c1);
      const uint s2 = sub_group_reduce_add(c2);
      const uint s3 = sub_group_reduce_add(c3);
      if (lane == 0u) {
        sg_c0[buf][sg_id] = s1;
        sg_c1[buf][sg_id] = s2;
        sg_c2[buf][sg_id] = s3;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      const uint t1 = sg_c0[buf][0] + sg_c0[buf][1] + sg_c0[buf][2] + sg_c0[buf][3];
      const uint t2 = sg_c1[buf][0] + sg_c1[buf][1] + sg_c1[buf][2] + sg_c1[buf][3];
      const uint t3 = sg_c2[buf][0] + sg_c2[buf][1] + sg_c2[buf][2] + sg_c2[buf][3];

      if (t3 >= max_top_pools) {
        lo = q3 + 1u;
      } else if (t2 >= max_top_pools) {
        lo = q2 + 1u;
        hi = q3;
      } else if (t1 >= max_top_pools) {
        lo = q1 + 1u;
        hi = q2;
      } else {
        hi = q1;
      }
    } else {
      const uint mid = lo + (span >> 1);
      uint c_gt = 0u;
      if (use_rkeys) {
        for (uint i = 0u; i < rcnt; ++i) c_gt += (rkeys[i] > mid) ? 1u : 0u;
      } else if (use_lkeys) {
        for (uint b = lid; b < n_pool; b += 64u) c_gt += (lkeys[b] > mid) ? 1u : 0u;
      } else {
        for (uint b = lid; b < n_pool; b += 64u) {
          c_gt += (float_to_sortable_u32(scores[b]) > mid) ? 1u : 0u;
        }
      }
      const uint sg_gt = sub_group_reduce_add(c_gt);
      if (lane == 0u) sg_c0[buf][sg_id] = sg_gt;
      barrier(CLK_LOCAL_MEM_FENCE);
      const uint tot_gt = sg_c0[buf][0] + sg_c0[buf][1] + sg_c0[buf][2] + sg_c0[buf][3];
      if (tot_gt >= max_top_pools) {
        lo = mid + 1u;
      } else {
        hi = mid;
      }
    }
    ++iter;
  }

  const uint thresh_key = lo;
  // Count exact number strictly above thresh_key AND equal to thresh_key
  uint c_abv = 0u, c_eq = 0u;
  if (use_rkeys) {
    for (uint i = 0u; i < rcnt; ++i) {
      c_abv += (rkeys[i] > thresh_key) ? 1u : 0u;
      c_eq  += (rkeys[i] == thresh_key) ? 1u : 0u;
    }
  } else if (use_lkeys) {
    for (uint b = lid; b < n_pool; b += 64u) {
      const uint k = lkeys[b];
      c_abv += (k > thresh_key) ? 1u : 0u;
      c_eq  += (k == thresh_key) ? 1u : 0u;
    }
  } else {
    for (uint b = lid; b < n_pool; b += 64u) {
      const uint k = float_to_sortable_u32(scores[b]);
      c_abv += (k > thresh_key) ? 1u : 0u;
      c_eq  += (k == thresh_key) ? 1u : 0u;
    }
  }
  const uint sg_abv = sub_group_reduce_add(c_abv);
  const uint sg_eq  = sub_group_reduce_add(c_eq);
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint cbuf = iter & 1u;
  if (lane == 0u) {
    sg_c0[cbuf][sg_id] = sg_abv;
    sg_c1[cbuf][sg_id] = sg_eq;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint above_count = sg_c0[cbuf][0] + sg_c0[cbuf][1] + sg_c0[cbuf][2] + sg_c0[cbuf][3];
  const uint eq_count    = sg_c1[cbuf][0] + sg_c1[cbuf][1] + sg_c1[cbuf][2] + sg_c1[cbuf][3];
  const uint rem_needed  = max_top_pools - above_count;

  if (eq_count <= rem_needed) {
    // Fast barrier-free mask write (99.9% of real inference: no ties at cutoff!)
    if (mask_u32_aligned && kpool == 4u) {
      __global uint* mask4 = (__global uint*)mask;
      if (use_rkeys) {
        uint idx = 0u;
        for (uint b = lid; b < n_pool; b += 64u) {
          if (rkeys[idx++] >= thresh_key) mask4[b] = 0x01010101u;
        }
      } else {
        for (uint b = lid; b < n_pool; b += 64u) {
          const uint key = use_lkeys ? lkeys[b] : float_to_sortable_u32(scores[b]);
          if (key >= thresh_key) mask4[b] = 0x01010101u;
        }
      }
    } else {
      for (uint b = lid; b < n_pool; b += 64u) {
        const uint key = use_lkeys ? lkeys[b] : float_to_sortable_u32(scores[b]);
        if (key >= thresh_key) {
          for (uint r = 0u; r < kpool; ++r) mask[b * kpool + r] = 1;
        }
      }
    }
  } else {
    // Exact ascending-index tie-breaking via WG prefix scan
    uint tied_seen = 0u;
    for (uint b0 = 0u; b0 < n_pool; b0 += 64u) {
      const uint b = b0 + lid;
      uint key = 0u;
      uint is_tie = 0u;
      if (b < n_pool) {
        key = use_lkeys ? lkeys[b] : float_to_sortable_u32(scores[b]);
        is_tie = (key == thresh_key) ? 1u : 0u;
      }

      const uint sg_excl = sub_group_scan_exclusive_add(is_tie);
      const uint sg_tot = sub_group_reduce_add(is_tie);
      if (lane == 0u) sg_counts[sg_id] = sg_tot;
      barrier(CLK_LOCAL_MEM_FENCE);

      uint wg_prefix = 0u;
      for (uint s = 0u; s < sg_id; ++s) wg_prefix += sg_counts[s];
      const uint wg_total = sg_counts[0] + sg_counts[1] + sg_counts[2] + sg_counts[3];
      const uint tie_rank = tied_seen + wg_prefix + sg_excl;
      tied_seen += wg_total;
      barrier(CLK_LOCAL_MEM_FENCE);

      if (b < n_pool) {
        if (key > thresh_key || (is_tie != 0u && tie_rank < rem_needed)) {
          if (mask_u32_aligned && kpool == 4u) {
            ((__global uint*)mask)[b] = 0x01010101u;
          } else {
            for (uint r = 0u; r < kpool; ++r) mask[b * kpool + r] = 1;
          }
        }
      }
    }
  }

  // Always include incomplete causal tail tokens
  for (uint p = n_pool * kpool + lid; p < visible_seq_len; p += 64u) {
    mask[p] = 1;
  }
}

// ============================================================================
// 3b. Parallel 2-Stage QSA Indexer Selection (multi-WG scores + 256-thread
//     register-cached 4-way binary search; covers seq <= 8192 in registers!)
// ============================================================================

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_indexer_scores_kernel(__global const float* idx_q,
                                        __global const ushort* idx_k_pool_fp16,
                                        __global float* idx_scores,
                                        uint pos0,
                                        uint T,
                                        uint indexer_n_heads,
                                        uint indexer_head_dim,
                                        uint kpool,
                                        uint indexer_budget) {
  const uint wg = get_group_id(0);
  const uint num_wgs = get_num_groups(0);
  const uint t = wg % T;
  const uint swg = wg / T;
  const uint swgs_per_t = num_wgs / T;
  if (swg >= swgs_per_t) return;

  const uint sg_id = get_sub_group_id();        // 0..3
  const uint lane = get_sub_group_local_id();   // 0..15
  const uint sg_global = swg * 4u + sg_id;
  const uint total_sgs = swgs_per_t * 4u;

  const uint seq_stride = pos0 + T;
  const uint visible_seq_len = pos0 + t + 1u;
  const uint n_pool = visible_seq_len / kpool;
  const uint max_top_pools = indexer_budget / kpool;
  if (n_pool <= max_top_pools) return;

  const uint pool_stride = (seq_stride / kpool) + 1u;
  const uint iq_len = indexer_n_heads * indexer_head_dim;
  __global const float* iq_t = idx_q + (ulong)t * (ulong)iq_len;
  __global float* scores = idx_scores + (ulong)t * (ulong)pool_stride;
  const float scale = rsqrt((float)indexer_head_dim);

  if (indexer_n_heads == 4u && indexer_head_dim == 128u) {
    const float2 q00 = vload2(lane + 0u,  iq_t + 0u);
    const float2 q01 = vload2(lane + 16u, iq_t + 0u);
    const float2 q02 = vload2(lane + 32u, iq_t + 0u);
    const float2 q03 = vload2(lane + 48u, iq_t + 0u);
    const float2 q10 = vload2(lane + 0u,  iq_t + 128u);
    const float2 q11 = vload2(lane + 16u, iq_t + 128u);
    const float2 q12 = vload2(lane + 32u, iq_t + 128u);
    const float2 q13 = vload2(lane + 48u, iq_t + 128u);
    const float2 q20 = vload2(lane + 0u,  iq_t + 256u);
    const float2 q21 = vload2(lane + 16u, iq_t + 256u);
    const float2 q22 = vload2(lane + 32u, iq_t + 256u);
    const float2 q23 = vload2(lane + 48u, iq_t + 256u);
    const float2 q30 = vload2(lane + 0u,  iq_t + 384u);
    const float2 q31 = vload2(lane + 16u, iq_t + 384u);
    const float2 q32 = vload2(lane + 32u, iq_t + 384u);
    const float2 q33 = vload2(lane + 48u, iq_t + 384u);

    __global const uint* kpool_u = (__global const uint*)idx_k_pool_fp16;
    for (uint b = sg_global; b < n_pool; b += total_sgs) {
      const uint4 ku = intel_sub_group_block_read4(kpool_u + (ulong)b * 64ul);
      const float2 kv0 = convert_float2(as_half2(ku.x));
      const float2 kv1 = convert_float2(as_half2(ku.y));
      const float2 kv2 = convert_float2(as_half2(ku.z));
      const float2 kv3 = convert_float2(as_half2(ku.w));

      float p0 = fma(q00.x, kv0.x, fma(q00.y, kv0.y, fma(q01.x, kv1.x, q01.y * kv1.y)));
      p0 = fma(q02.x, kv2.x, fma(q02.y, kv2.y, fma(q03.x, kv3.x, fma(q03.y, kv3.y, p0))));
      float p1 = fma(q10.x, kv0.x, fma(q10.y, kv0.y, fma(q11.x, kv1.x, q11.y * kv1.y)));
      p1 = fma(q12.x, kv2.x, fma(q12.y, kv2.y, fma(q13.x, kv3.x, fma(q13.y, kv3.y, p1))));
      float p2 = fma(q20.x, kv0.x, fma(q20.y, kv0.y, fma(q21.x, kv1.x, q21.y * kv1.y)));
      p2 = fma(q22.x, kv2.x, fma(q22.y, kv2.y, fma(q23.x, kv3.x, fma(q23.y, kv3.y, p2))));
      float p3 = fma(q30.x, kv0.x, fma(q30.y, kv0.y, fma(q31.x, kv1.x, q31.y * kv1.y)));
      p3 = fma(q32.x, kv2.x, fma(q32.y, kv2.y, fma(q33.x, kv3.x, fma(q33.y, kv3.y, p3))));

      const float d0 = sub_group_reduce_add(p0);
      const float d1 = sub_group_reduce_add(p1);
      const float d2 = sub_group_reduce_add(p2);
      const float d3 = sub_group_reduce_add(p3);

      if (lane == 0u) {
        float acc = 0.0f;
        if (d0 > 0.0f) acc += d0 * scale;
        if (d1 > 0.0f) acc += d1 * scale;
        if (d2 > 0.0f) acc += d2 * scale;
        if (d3 > 0.0f) acc += d3 * scale;
        scores[b] = acc;
      }
    }
  } else {
    const uint lid = get_local_id(0);
    const uint gid = swg * 64u + lid;
    const uint gstride = swgs_per_t * 64u;
    for (uint b = gid; b < n_pool; b += gstride) {
      __global const ushort* kb = idx_k_pool_fp16 + (ulong)b * (ulong)indexer_head_dim;
      float acc = 0.0f;
      for (uint h = 0u; h < indexer_n_heads; ++h) {
        __global const float* qh = iq_t + (ulong)h * (ulong)indexer_head_dim;
        float dot = 0.0f;
        for (uint d = 0u; d < indexer_head_dim; ++d) {
          dot = fma(qh[d], u16_to_f32(kb[d]), dot);
        }
        if (dot > 0.0f) acc += dot * scale;
      }
      scores[b] = acc;
    }
  }
}

// ============================================================================
// 3c. T17 Token-Tiled Prefill Indexer Scores (indexer_n_heads == 4, head_dim == 128)
//     1 WG (128 threads = 8 SG16) per (pool split, 8-query tile): the 8 queries of a tile walk
//     the SAME pooled-key rows so each row is fetched once per tile (L1-shared) instead of once
//     per query, and consecutive WGs of one split share rows in L3. The per-(t, b) arithmetic
//     (lane layout, fma order, sub_group_reduce_add, positive-part accumulation) is copied
//     verbatim from qsa_indexer_select_fast_kernel, so scores are bit-identical to it.
//     Zero SLM, zero barriers. WG order: wg = split * n_tiles + tile.
// ============================================================================

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_indexer_scores_prefill_kernel(__global const float* idx_q,
                                                __global const ushort* idx_k_pool_fp16,
                                                __global float* idx_scores,
                                                uint pos0,
                                                uint T,
                                                uint indexer_head_dim,
                                                uint kpool,
                                                uint indexer_budget,
                                                uint blocks_per_split) {
  const uint n_tiles = (T + 7u) >> 3;
  const uint wg = get_group_id(0);
  const uint tile = wg % n_tiles;
  const uint split = wg / n_tiles;
  const uint sg_id = get_sub_group_id();       // 0..7 -> query within the tile
  const uint lane = get_sub_group_local_id();  // 0..15
  const uint t = tile * 8u + sg_id;
  if (t >= T) return;

  const uint seq_stride = pos0 + T;
  const uint visible_seq_len = pos0 + t + 1u;
  const uint n_pool = visible_seq_len / kpool;
  const uint max_top_pools = indexer_budget / kpool;
  if (n_pool <= max_top_pools) return;
  const uint b0 = split * blocks_per_split;
  const uint b1 = min(b0 + blocks_per_split, n_pool);
  if (b0 >= b1) return;

  const uint pool_stride = (seq_stride / kpool) + 1u;
  __global const float* iq_t = idx_q + (ulong)t * 512ul;
  __global float* scores = idx_scores + (ulong)t * (ulong)pool_stride;
  const float scale = rsqrt((float)indexer_head_dim);

  const float8 q0 = vload8(lane, iq_t + 0u);
  const float8 q1 = vload8(lane, iq_t + 128u);
  const float8 q2 = vload8(lane, iq_t + 256u);
  const float8 q3 = vload8(lane, iq_t + 384u);

  __global const half* kpool_h = (__global const half*)idx_k_pool_fp16;
  for (uint b = b0; b < b1; ++b) {
    const float8 kv = convert_float8(vload8(lane, kpool_h + (ulong)b * 128ul));

    float p0 = fma(q0.s0, kv.s0, fma(q0.s1, kv.s1, fma(q0.s2, kv.s2, q0.s3 * kv.s3)));
    p0 = fma(q0.s4, kv.s4, fma(q0.s5, kv.s5, fma(q0.s6, kv.s6, fma(q0.s7, kv.s7, p0))));
    float p1 = fma(q1.s0, kv.s0, fma(q1.s1, kv.s1, fma(q1.s2, kv.s2, q1.s3 * kv.s3)));
    p1 = fma(q1.s4, kv.s4, fma(q1.s5, kv.s5, fma(q1.s6, kv.s6, fma(q1.s7, kv.s7, p1))));
    float p2 = fma(q2.s0, kv.s0, fma(q2.s1, kv.s1, fma(q2.s2, kv.s2, q2.s3 * kv.s3)));
    p2 = fma(q2.s4, kv.s4, fma(q2.s5, kv.s5, fma(q2.s6, kv.s6, fma(q2.s7, kv.s7, p2))));
    float p3 = fma(q3.s0, kv.s0, fma(q3.s1, kv.s1, fma(q3.s2, kv.s2, q3.s3 * kv.s3)));
    p3 = fma(q3.s4, kv.s4, fma(q3.s5, kv.s5, fma(q3.s6, kv.s6, fma(q3.s7, kv.s7, p3))));

    const float d0 = sub_group_reduce_add(p0);
    const float d1 = sub_group_reduce_add(p1);
    const float d2 = sub_group_reduce_add(p2);
    const float d3 = sub_group_reduce_add(p3);

    if (lane == 0u) {
      float acc = 0.0f;
      if (d0 > 0.0f) acc += d0 * scale;
      if (d1 > 0.0f) acc += d1 * scale;
      if (d2 > 0.0f) acc += d2 * scale;
      if (d3 > 0.0f) acc += d3 * scale;
      scores[b] = acc;
    }
  }
}

// ============================================================================
// 3c. T39 XMX `dpas.8x8x16` Prefill Indexer Score Sweep (SIMD8, grf=128, 0 spills)
//     Stacks 16 query tokens x 4 indexer heads = 64 query rows [64, 128] using
//     2-slice FP16 split (Q_hi + Q_lo -> ~22-bit mantissa precision, 0 selection
//     mismatches vs FP32 EU / FP64 reference) against 64 pooled FP16 keys
//     (stepped in 4 x 16-key SLM tiles -> 36 KiB SLM total, ~48 / 128 GRFs).
// ============================================================================

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void qsa_indexer_scores_xmx_prefill_kernel(__global const float* idx_q,
                                                    __global const ushort* idx_k_pool_fp16,
                                                    __global float* idx_scores,
                                                    uint pos0,
                                                    uint T,
                                                    uint indexer_head_dim,
                                                    uint kpool,
                                                    uint indexer_budget,
                                                    uint blocks_per_split) {
  const uint n_qtiles = (T + 15u) >> 4;
  const uint wg = get_group_id(0);
  const uint qtile = wg % n_qtiles;
  const uint split = wg / n_qtiles;
  const uint t_base = qtile * 16u;
  if (t_base >= T) return;

  const uint t_tile_end = min(T, t_base + 16u);
  const uint max_top_pools = indexer_budget / kpool;
  const uint n_pool_tile_max = (pos0 + t_tile_end) / kpool;
  if (n_pool_tile_max <= max_top_pools) return;

  const uint b_split_0 = split * blocks_per_split;
  const uint b_split_1 = min(b_split_0 + blocks_per_split, n_pool_tile_max);
  if (b_split_0 >= b_split_1) return;

  __local uint Q_hi[8][8][64];   // 16 KiB: [sg_q=0..7][kb=0..7][m*8 + u]
  __local uint Q_lo[8][8][64];   // 16 KiB
  __local uint K_slm[2][8][64];  //  4 KiB: [sg_k=0..1][kb=0..7][u*8 + key_col]

  const uint sg = get_sub_group_id();          // 0..15 (lx = 128 = 16 x SIMD8)
  const uint lane = get_sub_group_local_id();  // 0..7
  const uint seq_stride = pos0 + T;
  const uint pool_stride = (seq_stride / kpool) + 1u;
  const float scale = rsqrt((float)indexer_head_dim);

  // Each of the 16 subgroups loads 4 query rows out of 64 (16 tokens x 4 heads).
  for (uint r = 0u; r < 4u; ++r) {
    const uint q_row = sg * 4u + r;
    const uint q_tok = t_base + (q_row >> 2);
    const uint q_head = q_row & 3u;
    const uint sg_q_dst = q_row >> 3;
    const uint m_dst = q_row & 7u;
    const bool q_active = (q_tok < T) && (((pos0 + q_tok + 1u) / kpool) > max_top_pools);
    __global const float* iq_row =
        q_active ? (idx_q + (ulong)q_tok * 512ul + (ulong)q_head * 128ul) : 0;
    for (uint kb = 0u; kb < 8u; ++kb) {
      uint whi = 0u;
      uint wlo = 0u;
      if (q_active) {
        const uint d0 = kb * 16u + lane * 2u;
        const float f0 = iq_row[d0];
        const float f1 = iq_row[d0 + 1u];
        const half h0_hi = (half)f0;
        const half h1_hi = (half)f1;
        const half h0_lo = (half)(f0 - (float)h0_hi);
        const half h1_lo = (half)(f1 - (float)h1_hi);
        whi = (uint)as_ushort(h0_hi) | ((uint)as_ushort(h1_hi) << 16);
        wlo = (uint)as_ushort(h0_lo) | ((uint)as_ushort(h1_lo) << 16);
      }
      Q_hi[sg_q_dst][kb][m_dst * 8u + lane] = whi;
      Q_lo[sg_q_dst][kb][m_dst * 8u + lane] = wlo;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  const uint sg_q = sg >> 1;  // 0..7 -> owns t0 = t_base + 2*sg_q, t1 = t0 + 1
  const uint sg_k = sg & 1u;  // 0..1 -> owns 8 keys within each 16-key sub-tile
  const uint t0 = t_base + sg_q * 2u;
  const uint t1 = t0 + 1u;
  const uint n_pool0 = (t0 < T) ? ((pos0 + t0 + 1u) / kpool) : 0u;
  const uint n_pool1 = (t1 < T) ? ((pos0 + t1 + 1u) / kpool) : 0u;
  const bool act0 = (t0 < T) && (n_pool0 > max_top_pools);
  const bool act1 = (t1 < T) && (n_pool1 > max_top_pools);
  const uint b_lim0 = act0 ? min(b_split_1, n_pool0) : 0u;
  const uint b_lim1 = act1 ? min(b_split_1, n_pool1) : 0u;
  __global float* scores0 = act0 ? (idx_scores + (ulong)t0 * (ulong)pool_stride) : 0;
  __global float* scores1 = act1 ? (idx_scores + (ulong)t1 * (ulong)pool_stride) : 0;
  __global const uint* kpool_u32 = (__global const uint*)idx_k_pool_fp16;

  // Sweep 64 pooled keys per outer step (4 x 16-key SLM sub-tiles).
  for (uint b16 = b_split_0; b16 < b_split_1; b16 += 16u) {
    const uint b_load = b16 + sg;  // subgroup sg loads pooled key b16 + sg (16 keys total)
    const uint k_grp = sg >> 3;
    const uint k_col = sg & 7u;
    __global const uint* kp_row =
        (b_load < b_split_1) ? (kpool_u32 + (ulong)b_load * 64ul) : 0;
    for (uint kb = 0u; kb < 8u; ++kb) {
      const uint w = (b_load < b_split_1) ? kp_row[kb * 8u + lane] : 0u;
      K_slm[k_grp][kb][lane * 8u + k_col] = w;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float8 c = (float8)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (uint kb = 0u; kb < 8u; ++kb) {
      const int8 b = as_int8(intel_sub_group_block_read8(&K_slm[sg_k][kb][0]));
      const int8 a_hi = as_int8(intel_sub_group_block_read8(&Q_hi[sg_q][kb][0]));
      const int8 a_lo = as_int8(intel_sub_group_block_read8(&Q_lo[sg_q][kb][0]));
      c = intel_sub_group_f16_f16_matrix_mad_k16(a_hi, b, c);
      c = intel_sub_group_f16_f16_matrix_mad_k16(a_lo, b, c);
    }
    // Mandatory trailing barrier before next iteration overwrites K_slm (CODING_STANDARDS §3.4).
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint b_out = b16 + sg_k * 8u + lane;
    if (b_out < b_lim0) {
      const float sum0 =
          fmax(c.s0, 0.0f) + fmax(c.s1, 0.0f) + fmax(c.s2, 0.0f) + fmax(c.s3, 0.0f);
      scores0[b_out] = sum0 * scale;
    }
    if (b_out < b_lim1) {
      const float sum1 =
          fmax(c.s4, 0.0f) + fmax(c.s5, 0.0f) + fmax(c.s6, 0.0f) + fmax(c.s7, 0.0f);
      scores1[b_out] = sum1 * scale;
    }
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_indexer_select_from_scores_kernel(__global const float* idx_scores,
                                                    __global uchar* visible_mask,
                                                    uint pos0,
                                                    uint T,
                                                    uint kpool,
                                                    uint indexer_budget) {
  const uint t = get_group_id(0);
  const uint lid = get_local_id(0);  // 0..255 (16 subgroups of 16)
  if (t >= T) return;

  const uint sg_id = get_sub_group_id();        // 0..15
  const uint lane = get_sub_group_local_id();   // 0..15

  const uint seq_stride = pos0 + T;
  const uint visible_seq_len = pos0 + t + 1u;
  const uint n_pool = visible_seq_len / kpool;
  const uint max_top_pools = indexer_budget / kpool;
  const uint pool_stride = (seq_stride / kpool) + 1u;

  __global uchar* mask = visible_mask + (ulong)t * (ulong)seq_stride;
  if (n_pool <= max_top_pools) {
    for (uint p = lid; p < visible_seq_len; p += 256u) mask[p] = 1;
    for (uint p = visible_seq_len + lid; p < seq_stride; p += 256u) mask[p] = 0;
    return;
  }

  const bool mask_u32_aligned = (((ulong)mask & 3ul) == 0ul);

  __local uint lkeys[4096];  // 16 KiB SLM for 2048 < n_pool <= 4096
  __local uint sg_c[2][7][16];
  __local uint sg_counts[16];

  __global const float* scores = idx_scores + (ulong)t * (ulong)pool_stride;
  const bool use_rkeys = (n_pool <= 2048u);
  const bool use_lkeys = (!use_rkeys && n_pool <= 4096u);

  uint rkeys[8];
  uint rcnt = 0u;
  uint loc_min = 0xFFFFFFFFu;
  uint loc_max = 0u;
  uint thresh_key = 0u;
  uint iter = 0u;
  if (!use_rkeys && !use_lkeys) {
    // T17: n_pool > 4096 (seq > 16K). Exact 3-pass MSB radix select (11/11/10 bits) with SLM
    // histograms instead of ~11-16 binary-search passes over global scores. It returns the
    // max_top_pools-th largest sortable key, i.e. exactly the threshold the binary search
    // converges to, so the mask (incl. ascending-index tie-break below) is unchanged.
    __local uint* hist = lkeys;  // lkeys is unused on this path
    uint prefix = 0u;
    uint pmask = 0u;
    uint need = max_top_pools;
    for (uint pass = 0u; pass < 3u; ++pass) {
      const uint shift = (pass == 0u) ? 21u : ((pass == 1u) ? 10u : 0u);
      const uint nbins = (pass == 2u) ? 1024u : 2048u;
      for (uint i = lid; i < 2048u; i += 256u) hist[i] = 0u;
      barrier(CLK_LOCAL_MEM_FENCE);
      for (uint b = lid; b < n_pool; b += 256u) {
        const uint k = float_to_sortable_u32(scores[b]);
        if ((k & pmask) == prefix) {
          atomic_inc((volatile __local uint*)&hist[(k >> shift) & (nbins - 1u)]);
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      // Thread lid owns bins [hi_bin - per, hi_bin): ascending lid == descending key digits.
      const uint per = nbins >> 8;  // 8 or 4 bins per thread
      const uint hi_bin = nbins - per * lid;
      uint my_sum = 0u;
      for (uint j = 0u; j < per; ++j) my_sum += hist[hi_bin - 1u - j];
      const uint sg_excl = sub_group_scan_exclusive_add(my_sum);
      const uint sg_tot = sub_group_reduce_add(my_sum);
      if (lane == 0u) sg_counts[sg_id] = sg_tot;
      barrier(CLK_LOCAL_MEM_FENCE);
      const uint lane_cnt = sg_counts[lane];
      const uint sg_prefix = sub_group_broadcast(sub_group_scan_exclusive_add(lane_cnt), sg_id);
      uint run = sg_prefix + sg_excl;  // keys in all higher digits than this thread's bins
      for (uint j = 0u; j < per; ++j) {
        const uint d = hi_bin - 1u - j;
        const uint c = hist[d];
        if (run < need && run + c >= need) {
          sg_c[1][5][0] = d;    // exactly one thread finds the digit holding the need-th key
          sg_c[1][6][0] = run;  // keys strictly above that digit (within the current prefix)
        }
        run += c;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      const uint dsel = sg_c[1][5][0];
      const uint above_here = sg_c[1][6][0];
      barrier(CLK_LOCAL_MEM_FENCE);
      need -= above_here;
      prefix |= dsel << shift;
      pmask |= (nbins - 1u) << shift;
    }
    thresh_key = prefix;
  } else {
    if (use_rkeys) {
      for (uint b = lid; b < n_pool; b += 256u) {
        const uint k = float_to_sortable_u32(scores[b]);
        rkeys[rcnt++] = k;
        loc_min = min(loc_min, k);
        loc_max = max(loc_max, k);
      }
    } else if (use_lkeys) {
      for (uint b = lid; b < n_pool; b += 256u) {
        const uint k = float_to_sortable_u32(scores[b]);
        lkeys[b] = k;
        loc_min = min(loc_min, k);
        loc_max = max(loc_max, k);
      }
    } else {
      for (uint b = lid; b < n_pool; b += 256u) {
        const uint k = float_to_sortable_u32(scores[b]);
        loc_min = min(loc_min, k);
        loc_max = max(loc_max, k);
      }
    }

    // Fused WG min & max reduction across 16 subgroups (1 single barrier + trailing barrier per §3.4)
    const uint sg_mn = sub_group_reduce_min(loc_min);
    const uint sg_mx = sub_group_reduce_max(loc_max);
    if (lane == 0u) {
      sg_c[1][0][sg_id] = sg_mn;
      sg_c[1][1][sg_id] = sg_mx;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    uint lo = sub_group_reduce_min(sg_c[1][0][lane]);
    uint hi = sub_group_reduce_max(sg_c[1][1][lane]);
    barrier(CLK_LOCAL_MEM_FENCE);

    while (lo < hi) {
      const uint span = hi - lo;
      const uint buf = iter & 1u;
      if (span >= 7u) {
        // 8-way (3-bit/iter) parallel search -> ~8 barriers total instead of ~13!
        const uint step = span >> 3;
        const uint q1 = lo + step;
        const uint q2 = lo + (step << 1);
        const uint q3 = lo + step * 3u;
        const uint q4 = lo + (span >> 1);
        const uint q5 = q4 + step;
        const uint q6 = q4 + (step << 1);
        const uint q7 = hi - step;
        uint c1 = 0u, c2 = 0u, c3 = 0u, c4 = 0u, c5 = 0u, c6 = 0u, c7 = 0u;
        if (use_rkeys) {
          for (uint i = 0u; i < rcnt; ++i) {
            const uint k = rkeys[i];
            c1 += (k > q1) ? 1u : 0u;
            c2 += (k > q2) ? 1u : 0u;
            c3 += (k > q3) ? 1u : 0u;
            c4 += (k > q4) ? 1u : 0u;
            c5 += (k > q5) ? 1u : 0u;
            c6 += (k > q6) ? 1u : 0u;
            c7 += (k > q7) ? 1u : 0u;
          }
        } else if (use_lkeys) {
          for (uint b = lid; b < n_pool; b += 256u) {
            const uint k = lkeys[b];
            c1 += (k > q1) ? 1u : 0u;
            c2 += (k > q2) ? 1u : 0u;
            c3 += (k > q3) ? 1u : 0u;
            c4 += (k > q4) ? 1u : 0u;
            c5 += (k > q5) ? 1u : 0u;
            c6 += (k > q6) ? 1u : 0u;
            c7 += (k > q7) ? 1u : 0u;
          }
        } else {
          for (uint b = lid; b < n_pool; b += 256u) {
            const uint k = float_to_sortable_u32(scores[b]);
            c1 += (k > q1) ? 1u : 0u;
            c2 += (k > q2) ? 1u : 0u;
            c3 += (k > q3) ? 1u : 0u;
            c4 += (k > q4) ? 1u : 0u;
            c5 += (k > q5) ? 1u : 0u;
            c6 += (k > q6) ? 1u : 0u;
            c7 += (k > q7) ? 1u : 0u;
          }
        }
        const uint s1 = sub_group_reduce_add(c1);
        const uint s2 = sub_group_reduce_add(c2);
        const uint s3 = sub_group_reduce_add(c3);
        const uint s4 = sub_group_reduce_add(c4);
        const uint s5 = sub_group_reduce_add(c5);
        const uint s6 = sub_group_reduce_add(c6);
        const uint s7 = sub_group_reduce_add(c7);
        if (lane == 0u) {
          sg_c[buf][0][sg_id] = s1;
          sg_c[buf][1][sg_id] = s2;
          sg_c[buf][2][sg_id] = s3;
          sg_c[buf][3][sg_id] = s4;
          sg_c[buf][4][sg_id] = s5;
          sg_c[buf][5][sg_id] = s6;
          sg_c[buf][6][sg_id] = s7;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const uint t1 = sub_group_reduce_add(sg_c[buf][0][lane]);
        const uint t2 = sub_group_reduce_add(sg_c[buf][1][lane]);
        const uint t3 = sub_group_reduce_add(sg_c[buf][2][lane]);
        const uint t4 = sub_group_reduce_add(sg_c[buf][3][lane]);
        const uint t5 = sub_group_reduce_add(sg_c[buf][4][lane]);
        const uint t6 = sub_group_reduce_add(sg_c[buf][5][lane]);
        const uint t7 = sub_group_reduce_add(sg_c[buf][6][lane]);

        if (t7 >= max_top_pools) {
          lo = q7 + 1u;
        } else if (t6 >= max_top_pools) {
          lo = q6 + 1u; hi = q7;
        } else if (t5 >= max_top_pools) {
          lo = q5 + 1u; hi = q6;
        } else if (t4 >= max_top_pools) {
          lo = q4 + 1u; hi = q5;
        } else if (t3 >= max_top_pools) {
          lo = q3 + 1u; hi = q4;
        } else if (t2 >= max_top_pools) {
          lo = q2 + 1u; hi = q3;
        } else if (t1 >= max_top_pools) {
          lo = q1 + 1u; hi = q2;
        } else {
          hi = q1;
        }
      } else {
        const uint mid = lo + (span >> 1);
        uint c_gt = 0u;
        if (use_rkeys) {
          for (uint i = 0u; i < rcnt; ++i) c_gt += (rkeys[i] > mid) ? 1u : 0u;
        } else if (use_lkeys) {
          for (uint b = lid; b < n_pool; b += 256u) c_gt += (lkeys[b] > mid) ? 1u : 0u;
        } else {
          for (uint b = lid; b < n_pool; b += 256u) {
            c_gt += (float_to_sortable_u32(scores[b]) > mid) ? 1u : 0u;
          }
        }
        const uint sg_gt = sub_group_reduce_add(c_gt);
        if (lane == 0u) sg_c[buf][0][sg_id] = sg_gt;
        barrier(CLK_LOCAL_MEM_FENCE);
        const uint tot_gt = sub_group_reduce_add(sg_c[buf][0][lane]);
        if (tot_gt >= max_top_pools) {
          lo = mid + 1u;
        } else {
          hi = mid;
        }
      }
      ++iter;
    }
    thresh_key = lo;
  }

  uint c_abv = 0u, c_eq = 0u;
  if (use_rkeys) {
    for (uint i = 0u; i < rcnt; ++i) {
      c_abv += (rkeys[i] > thresh_key) ? 1u : 0u;
      c_eq  += (rkeys[i] == thresh_key) ? 1u : 0u;
    }
  } else if (use_lkeys) {
    for (uint b = lid; b < n_pool; b += 256u) {
      const uint k = lkeys[b];
      c_abv += (k > thresh_key) ? 1u : 0u;
      c_eq  += (k == thresh_key) ? 1u : 0u;
    }
  } else {
    const uint n_pool4 = n_pool >> 2;
    for (uint b4 = lid; b4 < n_pool4; b4 += 256u) {
      const float4 s4 = vload4(b4, scores);
      const uint k0 = float_to_sortable_u32(s4.x);
      const uint k1 = float_to_sortable_u32(s4.y);
      const uint k2 = float_to_sortable_u32(s4.z);
      const uint k3 = float_to_sortable_u32(s4.w);
      c_abv += ((k0 > thresh_key) ? 1u : 0u) + ((k1 > thresh_key) ? 1u : 0u) +
               ((k2 > thresh_key) ? 1u : 0u) + ((k3 > thresh_key) ? 1u : 0u);
      c_eq  += ((k0 == thresh_key) ? 1u : 0u) + ((k1 == thresh_key) ? 1u : 0u) +
               ((k2 == thresh_key) ? 1u : 0u) + ((k3 == thresh_key) ? 1u : 0u);
    }
    for (uint b = (n_pool4 << 2) + lid; b < n_pool; b += 256u) {
      const uint k = float_to_sortable_u32(scores[b]);
      c_abv += (k > thresh_key) ? 1u : 0u;
      c_eq  += (k == thresh_key) ? 1u : 0u;
    }
  }
  const uint sg_abv = sub_group_reduce_add(c_abv);
  const uint sg_eq  = sub_group_reduce_add(c_eq);
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint cbuf = iter & 1u;
  if (lane == 0u) {
    sg_c[cbuf][0][sg_id] = sg_abv;
    sg_c[cbuf][1][sg_id] = sg_eq;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint above_count = sub_group_reduce_add(sg_c[cbuf][0][lane]);
  const uint eq_count    = sub_group_reduce_add(sg_c[cbuf][1][lane]);
  const uint rem_needed  = max_top_pools - above_count;
  barrier(CLK_LOCAL_MEM_FENCE);

  if (eq_count <= rem_needed) {
    if (mask_u32_aligned && kpool == 4u) {
      __global uint* mask4 = (__global uint*)mask;
      if (use_rkeys) {
        uint idx = 0u;
        for (uint b = lid; b < n_pool; b += 256u) {
          mask4[b] = (rkeys[idx++] >= thresh_key) ? 0x01010101u : 0u;
        }
      } else {
        for (uint b = lid; b < n_pool; b += 256u) {
          const uint key = use_lkeys ? lkeys[b] : float_to_sortable_u32(scores[b]);
          mask4[b] = (key >= thresh_key) ? 0x01010101u : 0u;
        }
      }
    } else {
      if (use_rkeys) {
        uint idx = 0u;
        for (uint b = lid; b < n_pool; b += 256u) {
          const uchar mv = (rkeys[idx++] >= thresh_key) ? (uchar)1 : (uchar)0;
          for (uint r = 0u; r < kpool; ++r) mask[b * kpool + r] = mv;
        }
      } else {
        for (uint b = lid; b < n_pool; b += 256u) {
          const uint key = use_lkeys ? lkeys[b] : float_to_sortable_u32(scores[b]);
          const uchar mv = (key >= thresh_key) ? (uchar)1 : (uchar)0;
          for (uint r = 0u; r < kpool; ++r) mask[b * kpool + r] = mv;
        }
      }
    }
  } else {
    uint tied_seen = 0u;
    uint ridx = 0u;
    for (uint b0 = 0u; b0 < n_pool; b0 += 256u) {
      const uint b = b0 + lid;
      uint key = 0u;
      uint is_tie = 0u;
      if (b < n_pool) {
        key = use_rkeys ? rkeys[ridx++]
                        : (use_lkeys ? lkeys[b] : float_to_sortable_u32(scores[b]));
        is_tie = (key == thresh_key) ? 1u : 0u;
      }

      const uint sg_excl = sub_group_scan_exclusive_add(is_tie);
      const uint sg_tot = sub_group_reduce_add(is_tie);
      if (lane == 0u) sg_counts[sg_id] = sg_tot;
      barrier(CLK_LOCAL_MEM_FENCE);

      const uint lane_cnt = sg_counts[lane];
      const uint prefix_by_sg = sub_group_scan_exclusive_add(lane_cnt);
      const uint wg_total = sub_group_reduce_add(lane_cnt);
      const uint wg_prefix = sub_group_broadcast(prefix_by_sg, sg_id);
      const uint tie_rank = tied_seen + wg_prefix + sg_excl;
      tied_seen += wg_total;
      barrier(CLK_LOCAL_MEM_FENCE);

      if (b < n_pool) {
        const bool sel = (key > thresh_key || (is_tie != 0u && tie_rank < rem_needed));
        if (mask_u32_aligned && kpool == 4u) {
          ((__global uint*)mask)[b] = sel ? 0x01010101u : 0u;
        } else {
          const uchar mv = sel ? (uchar)1 : (uchar)0;
          for (uint r = 0u; r < kpool; ++r) mask[b * kpool + r] = mv;
        }
      }
    }
  }

  for (uint p = n_pool * kpool + lid; p < visible_seq_len; p += 256u) {
    mask[p] = 1;
  }
  for (uint p = visible_seq_len + lid; p < seq_stride; p += 256u) {
    mask[p] = 0;
  }
}

// ============================================================================
// 3d. T39 Compact Top-K Block-List Selection (SIMD16, lx=256, grf=128, 0 spills)
//     Identical 3-tier threshold search + ascending-index tie-breaking to
//     qsa_indexer_select_from_scores_kernel, emitting sorted ascending block IDs
//     into selected_blocks_out[t * max_top_pools + 0..cnt-1] + selected_counts_out[t].
// ============================================================================

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_indexer_select_compact_from_scores_kernel(__global const float* idx_scores,
                                                            __global uint* selected_blocks_out,
                                                            __global uint* selected_counts_out,
                                                            uint pos0,
                                                            uint T,
                                                            uint kpool,
                                                            uint indexer_budget) {
  const uint t = get_group_id(0);
  const uint lid = get_local_id(0);  // 0..255 (16 subgroups of 16)
  if (t >= T) return;

  const uint sg_id = get_sub_group_id();        // 0..15
  const uint lane = get_sub_group_local_id();   // 0..15

  const uint seq_stride = pos0 + T;
  const uint visible_seq_len = pos0 + t + 1u;
  const uint n_pool = visible_seq_len / kpool;
  const uint max_top_pools = indexer_budget / kpool;
  const uint pool_stride = (seq_stride / kpool) + 1u;

  __global uint* out_blocks = selected_blocks_out + (ulong)t * (ulong)max_top_pools;
  if (n_pool <= max_top_pools) {
    for (uint b = lid; b < n_pool; b += 256u) {
      out_blocks[b] = b;
    }
    if (lid == 0u) {
      selected_counts_out[t] = n_pool;
    }
    return;
  }

  __local uint lkeys[4096];  // 16 KiB SLM for 2048 < n_pool <= 4096 (aliased by radix hist)
  __local uint sg_c[2][7][16];
  __local uint sg_counts[16];

  __global const float* scores = idx_scores + (ulong)t * (ulong)pool_stride;
  const bool use_rkeys = (n_pool <= 2048u);
  const bool use_lkeys = (!use_rkeys && n_pool <= 4096u);

  uint rkeys[8];
  uint rcnt = 0u;
  uint loc_min = 0xFFFFFFFFu;
  uint loc_max = 0u;
  uint thresh_key = 0u;
  uint iter = 0u;

  if (!use_rkeys && !use_lkeys) {
    __local uint* hist = lkeys;
    uint prefix = 0u;
    uint pmask = 0u;
    uint need = max_top_pools;
    for (uint pass = 0u; pass < 3u; ++pass) {
      const uint shift = (pass == 0u) ? 21u : ((pass == 1u) ? 10u : 0u);
      const uint nbins = (pass == 2u) ? 1024u : 2048u;
      for (uint i = lid; i < 2048u; i += 256u) hist[i] = 0u;
      barrier(CLK_LOCAL_MEM_FENCE);
      const uint n_pool4 = n_pool >> 2;
      for (uint b4 = lid; b4 < n_pool4; b4 += 256u) {
        const float4 s4 = vload4(b4, scores);
        const uint k0 = float_to_sortable_u32(s4.x);
        const uint k1 = float_to_sortable_u32(s4.y);
        const uint k2 = float_to_sortable_u32(s4.z);
        const uint k3 = float_to_sortable_u32(s4.w);
        if ((k0 & pmask) == prefix) {
          atomic_inc((volatile __local uint*)&hist[(k0 >> shift) & (nbins - 1u)]);
        }
        if ((k1 & pmask) == prefix) {
          atomic_inc((volatile __local uint*)&hist[(k1 >> shift) & (nbins - 1u)]);
        }
        if ((k2 & pmask) == prefix) {
          atomic_inc((volatile __local uint*)&hist[(k2 >> shift) & (nbins - 1u)]);
        }
        if ((k3 & pmask) == prefix) {
          atomic_inc((volatile __local uint*)&hist[(k3 >> shift) & (nbins - 1u)]);
        }
      }
      for (uint b = (n_pool4 << 2) + lid; b < n_pool; b += 256u) {
        const uint k = float_to_sortable_u32(scores[b]);
        if ((k & pmask) == prefix) {
          atomic_inc((volatile __local uint*)&hist[(k >> shift) & (nbins - 1u)]);
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      const uint per = nbins >> 8;
      const uint hi_bin = nbins - per * lid;
      uint my_sum = 0u;
      for (uint j = 0u; j < per; ++j) my_sum += hist[hi_bin - 1u - j];
      const uint sg_excl = sub_group_scan_exclusive_add(my_sum);
      const uint sg_tot = sub_group_reduce_add(my_sum);
      if (lane == 0u) sg_counts[sg_id] = sg_tot;
      barrier(CLK_LOCAL_MEM_FENCE);
      const uint lane_cnt = sg_counts[lane];
      const uint sg_prefix = sub_group_broadcast(sub_group_scan_exclusive_add(lane_cnt), sg_id);
      uint run = sg_prefix + sg_excl;
      for (uint j = 0u; j < per; ++j) {
        const uint d = hi_bin - 1u - j;
        const uint c = hist[d];
        if (run < need && run + c >= need) {
          sg_c[1][5][0] = d;
          sg_c[1][6][0] = run;
        }
        run += c;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      const uint dsel = sg_c[1][5][0];
      const uint above_here = sg_c[1][6][0];
      const uint dsel_cnt = hist[dsel];
      barrier(CLK_LOCAL_MEM_FENCE);
      need -= above_here;
      prefix |= dsel << shift;
      pmask |= (nbins - 1u) << shift;
      if (dsel_cnt == need) {
        break;
      }
    }
    thresh_key = prefix;
  } else {
    if (use_rkeys) {
      for (uint b = lid; b < n_pool; b += 256u) {
        const uint k = float_to_sortable_u32(scores[b]);
        rkeys[rcnt++] = k;
        loc_min = min(loc_min, k);
        loc_max = max(loc_max, k);
      }
    } else {
      for (uint b = lid; b < n_pool; b += 256u) {
        const uint k = float_to_sortable_u32(scores[b]);
        lkeys[b] = k;
        loc_min = min(loc_min, k);
        loc_max = max(loc_max, k);
      }
    }

    const uint sg_mn = sub_group_reduce_min(loc_min);
    const uint sg_mx = sub_group_reduce_max(loc_max);
    if (lane == 0u) {
      sg_c[1][0][sg_id] = sg_mn;
      sg_c[1][1][sg_id] = sg_mx;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    uint lo = sub_group_reduce_min(sg_c[1][0][lane]);
    uint hi = sub_group_reduce_max(sg_c[1][1][lane]);
    barrier(CLK_LOCAL_MEM_FENCE);

    while (lo < hi) {
      const uint span = hi - lo;
      const uint buf = iter & 1u;
      if (span >= 7u) {
        const uint step = span >> 3;
        const uint q1 = lo + step;
        const uint q2 = lo + (step << 1);
        const uint q3 = lo + step * 3u;
        const uint q4 = lo + (span >> 1);
        const uint q5 = q4 + step;
        const uint q6 = q4 + (step << 1);
        const uint q7 = hi - step;
        uint c1 = 0u, c2 = 0u, c3 = 0u, c4 = 0u, c5 = 0u, c6 = 0u, c7 = 0u;
        if (use_rkeys) {
          for (uint i = 0u; i < rcnt; ++i) {
            const uint k = rkeys[i];
            c1 += (k > q1) ? 1u : 0u;
            c2 += (k > q2) ? 1u : 0u;
            c3 += (k > q3) ? 1u : 0u;
            c4 += (k > q4) ? 1u : 0u;
            c5 += (k > q5) ? 1u : 0u;
            c6 += (k > q6) ? 1u : 0u;
            c7 += (k > q7) ? 1u : 0u;
          }
        } else {
          for (uint b = lid; b < n_pool; b += 256u) {
            const uint k = lkeys[b];
            c1 += (k > q1) ? 1u : 0u;
            c2 += (k > q2) ? 1u : 0u;
            c3 += (k > q3) ? 1u : 0u;
            c4 += (k > q4) ? 1u : 0u;
            c5 += (k > q5) ? 1u : 0u;
            c6 += (k > q6) ? 1u : 0u;
            c7 += (k > q7) ? 1u : 0u;
          }
        }
        const uint s1 = sub_group_reduce_add(c1);
        const uint s2 = sub_group_reduce_add(c2);
        const uint s3 = sub_group_reduce_add(c3);
        const uint s4 = sub_group_reduce_add(c4);
        const uint s5 = sub_group_reduce_add(c5);
        const uint s6 = sub_group_reduce_add(c6);
        const uint s7 = sub_group_reduce_add(c7);
        if (lane == 0u) {
          sg_c[buf][0][sg_id] = s1;
          sg_c[buf][1][sg_id] = s2;
          sg_c[buf][2][sg_id] = s3;
          sg_c[buf][3][sg_id] = s4;
          sg_c[buf][4][sg_id] = s5;
          sg_c[buf][5][sg_id] = s6;
          sg_c[buf][6][sg_id] = s7;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const uint t1 = sub_group_reduce_add(sg_c[buf][0][lane]);
        const uint t2 = sub_group_reduce_add(sg_c[buf][1][lane]);
        const uint t3 = sub_group_reduce_add(sg_c[buf][2][lane]);
        const uint t4 = sub_group_reduce_add(sg_c[buf][3][lane]);
        const uint t5 = sub_group_reduce_add(sg_c[buf][4][lane]);
        const uint t6 = sub_group_reduce_add(sg_c[buf][5][lane]);
        const uint t7 = sub_group_reduce_add(sg_c[buf][6][lane]);

        if (t7 >= max_top_pools) {
          lo = q7 + 1u;
        } else if (t6 >= max_top_pools) {
          lo = q6 + 1u; hi = q7;
        } else if (t5 >= max_top_pools) {
          lo = q5 + 1u; hi = q6;
        } else if (t4 >= max_top_pools) {
          lo = q4 + 1u; hi = q5;
        } else if (t3 >= max_top_pools) {
          lo = q3 + 1u; hi = q4;
        } else if (t2 >= max_top_pools) {
          lo = q2 + 1u; hi = q3;
        } else if (t1 >= max_top_pools) {
          lo = q1 + 1u; hi = q2;
        } else {
          hi = q1;
        }
      } else {
        const uint mid = lo + (span >> 1);
        uint c_gt = 0u;
        if (use_rkeys) {
          for (uint i = 0u; i < rcnt; ++i) c_gt += (rkeys[i] > mid) ? 1u : 0u;
        } else {
          for (uint b = lid; b < n_pool; b += 256u) c_gt += (lkeys[b] > mid) ? 1u : 0u;
        }
        const uint sg_gt = sub_group_reduce_add(c_gt);
        if (lane == 0u) sg_c[buf][0][sg_id] = sg_gt;
        barrier(CLK_LOCAL_MEM_FENCE);
        const uint tot_gt = sub_group_reduce_add(sg_c[buf][0][lane]);
        if (tot_gt >= max_top_pools) {
          lo = mid + 1u;
        } else {
          hi = mid;
        }
      }
      ++iter;
    }
    thresh_key = lo;
  }

  uint c_abv = 0u, c_eq = 0u;
  if (use_rkeys) {
    for (uint i = 0u; i < rcnt; ++i) {
      c_abv += (rkeys[i] > thresh_key) ? 1u : 0u;
      c_eq  += (rkeys[i] == thresh_key) ? 1u : 0u;
    }
  } else if (use_lkeys) {
    for (uint b = lid; b < n_pool; b += 256u) {
      const uint k = lkeys[b];
      c_abv += (k > thresh_key) ? 1u : 0u;
      c_eq  += (k == thresh_key) ? 1u : 0u;
    }
  } else {
    const uint n_pool4 = n_pool >> 2;
    for (uint b4 = lid; b4 < n_pool4; b4 += 256u) {
      const float4 s4 = vload4(b4, scores);
      const uint k0 = float_to_sortable_u32(s4.x);
      const uint k1 = float_to_sortable_u32(s4.y);
      const uint k2 = float_to_sortable_u32(s4.z);
      const uint k3 = float_to_sortable_u32(s4.w);
      c_abv += ((k0 > thresh_key) ? 1u : 0u) + ((k1 > thresh_key) ? 1u : 0u) +
               ((k2 > thresh_key) ? 1u : 0u) + ((k3 > thresh_key) ? 1u : 0u);
      c_eq  += ((k0 == thresh_key) ? 1u : 0u) + ((k1 == thresh_key) ? 1u : 0u) +
               ((k2 == thresh_key) ? 1u : 0u) + ((k3 == thresh_key) ? 1u : 0u);
    }
    for (uint b = (n_pool4 << 2) + lid; b < n_pool; b += 256u) {
      const uint k = float_to_sortable_u32(scores[b]);
      c_abv += (k > thresh_key) ? 1u : 0u;
      c_eq  += (k == thresh_key) ? 1u : 0u;
    }
  }
  const uint sg_abv = sub_group_reduce_add(c_abv);
  const uint sg_eq  = sub_group_reduce_add(c_eq);
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint cbuf = iter & 1u;
  if (lane == 0u) {
    sg_c[cbuf][0][sg_id] = sg_abv;
    sg_c[cbuf][1][sg_id] = sg_eq;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint above_count = sub_group_reduce_add(sg_c[cbuf][0][lane]);
  const uint eq_count    = sub_group_reduce_add(sg_c[cbuf][1][lane]);
  const uint rem_needed  = max_top_pools - above_count;
  barrier(CLK_LOCAL_MEM_FENCE);

  const bool has_cutoff_tie = (eq_count > rem_needed);
  uint tied_seen = 0u;
  uint out_cursor = 0u;
  uint ridx = 0u;

  for (uint b0 = 0u; b0 < n_pool; b0 += 256u) {
    const uint b = b0 + lid;
    const bool in_range = (b < n_pool);
    uint key = 0u;
    if (in_range) {
      key = use_rkeys ? rkeys[ridx++]
                      : (use_lkeys ? lkeys[b] : float_to_sortable_u32(scores[b]));
    }

    uint sel = 0u;
    if (!has_cutoff_tie) {
      sel = (in_range && key >= thresh_key) ? 1u : 0u;
    } else {
      const uint is_tie = (in_range && key == thresh_key) ? 1u : 0u;
      const uint tie_sg_excl = sub_group_scan_exclusive_add(is_tie);
      const uint tie_sg_tot = sub_group_reduce_add(is_tie);
      if (lane == 0u) sg_counts[sg_id] = tie_sg_tot;
      barrier(CLK_LOCAL_MEM_FENCE);

      const uint tie_lane_cnt = sg_counts[lane];
      const uint tie_prefix_by_sg = sub_group_scan_exclusive_add(tie_lane_cnt);
      const uint tie_wg_total = sub_group_reduce_add(tie_lane_cnt);
      const uint tie_wg_prefix = sub_group_broadcast(tie_prefix_by_sg, sg_id);
      const uint tie_rank = tied_seen + tie_wg_prefix + tie_sg_excl;
      tied_seen += tie_wg_total;
      barrier(CLK_LOCAL_MEM_FENCE);

      sel = (in_range && (key > thresh_key || (is_tie != 0u && tie_rank < rem_needed))) ? 1u : 0u;
    }

    const uint out_sg_excl = sub_group_scan_exclusive_add(sel);
    const uint out_sg_tot = sub_group_reduce_add(sel);
    if (lane == 0u) sg_counts[sg_id] = out_sg_tot;
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint out_lane_cnt = sg_counts[lane];
    const uint out_prefix_by_sg = sub_group_scan_exclusive_add(out_lane_cnt);
    const uint out_wg_total = sub_group_reduce_add(out_lane_cnt);
    const uint out_wg_prefix = sub_group_broadcast(out_prefix_by_sg, sg_id);
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sel != 0u) {
      const uint dst_idx = out_cursor + out_wg_prefix + out_sg_excl;
      if (dst_idx < max_top_pools) {
        out_blocks[dst_idx] = b;
      }
    }
    out_cursor += out_wg_total;
    if (out_cursor >= max_top_pools) break;
  }

  if (lid == 0u) {
    selected_counts_out[t] = max_top_pools;
  }
}

// ============================================================================
// 4a. GQA-8 Shared-KV Split-S Flash-QSA Decode (head_dim == 256)
//     1 WG (128 threads = 8 SG16) per (split_s, h_kv, q_chunk, t):
//       - TILE_KV = 4 double-buffered uint SLM (`lK[2][4][128]` + `lV[2][4][128]`
//         = ONLY 8 KiB SLM -> 8 WGs/Xe-core = 64 WGs = 512 SGs resident!).
//       - Cooperative 256-byte `intel_sub_group_block_read4`: SGs 0..3 load 4 K
//         rows and SGs 4..7 load 4 V rows IN PARALLEL (2 block reads per SG!).
//       - 4-token blocked FlashAttention-2 online softmax: 4x fewer `alpha`
//         rescales and `exp2` calls, zero V rescale multiplies!
//       - Round-robin 4-token blocks across num_splits gives 100% sparse-mask
//         load balance AND contiguous 64 KiB page sweeps across all Xe-cores.
//       - (s, h_kv, q_chunk, t) WG order lets batched verify tokens (M=4)
//         share L2/L3 KV lines concurrently.
//     Stage 2 (`qsa_flash_decode_gqa8_reduce_kernel`) merges splits in FP32
//     log-sum-exp and applies the sigmoid output gate.
// ============================================================================

inline float qk_dot_slm_u32(__local const uint* k_row,
                            float2 q0, float2 q1, float2 q2, float2 q3,
                            float2 q4, float2 q5, float2 q6, float2 q7) {
  const uint4 kb0 = intel_sub_group_block_read4(k_row);
  float2 kf = convert_float2(as_half2(kb0.x));
  float p0 = fma(q0.x, kf.x, q0.y * kf.y);
  kf = convert_float2(as_half2(kb0.y));
  float p1 = fma(q1.x, kf.x, q1.y * kf.y);
  kf = convert_float2(as_half2(kb0.z));
  p0 = fma(q2.x, kf.x, fma(q2.y, kf.y, p0));
  kf = convert_float2(as_half2(kb0.w));
  p1 = fma(q3.x, kf.x, fma(q3.y, kf.y, p1));
  const uint4 kb1 = intel_sub_group_block_read4(k_row + 64u);
  kf = convert_float2(as_half2(kb1.x));
  p0 = fma(q4.x, kf.x, fma(q4.y, kf.y, p0));
  kf = convert_float2(as_half2(kb1.y));
  p1 = fma(q5.x, kf.x, fma(q5.y, kf.y, p1));
  kf = convert_float2(as_half2(kb1.z));
  p0 = fma(q6.x, kf.x, fma(q6.y, kf.y, p0));
  kf = convert_float2(as_half2(kb1.w));
  p1 = fma(q7.x, kf.x, fma(q7.y, kf.y, p1));
  return sub_group_reduce_add(p0 + p1);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_flash_decode_gqa8_split_kernel(__global const float* q,
                                                 __global const half* k_cache_fp16,
                                                 __global const half* v_cache_fp16,
                                                 __global const uchar* visible_mask,
                                                 __global float* split_acc,
                                                 __global float2* split_ml,
                                                 uint pos0,
                                                 uint T,
                                                 uint num_q_heads,
                                                 uint num_kv_heads,
                                                 uint num_splits,
                                                 uint use_mask) {
  const uint gqa_group = num_q_heads / num_kv_heads;
  const uint q_chunks = (gqa_group + 7u) >> 3;

  const uint wg = get_group_id(0);
  const uint t = wg % T;
  const uint tmp1 = wg / T;
  const uint q_chunk = tmp1 % q_chunks;
  const uint tmp2 = tmp1 / q_chunks;
  const uint h_kv = tmp2 % num_kv_heads;
  const uint split_id = tmp2 / num_kv_heads;
  if (split_id >= num_splits) return;

  const uint sg_id = get_sub_group_id();        // 0..7 -> 8 Q heads AND 8 KV tile rows!
  const uint lane = get_sub_group_local_id();   // 0..15 -> 8 float2s = 16 floats of head_dim=256
  const uint q_local = q_chunk * 8u + sg_id;
  const bool q_active = (q_local < gqa_group);
  const uint h = h_kv * gqa_group + q_local;

  const uint seq_stride = pos0 + T;
  const uint visible_seq_len = pos0 + t + 1u;
  const uint total_blocks = (visible_seq_len + 3u) >> 2;
  const ulong ml_idx = ((ulong)(t * num_q_heads + h) * (ulong)num_splits) + (ulong)split_id;

  // Dense/medium context (<= 4096 tokens): exact contiguous slice per split -> 100% 64 KiB
  // sequential DRAM streaming & zero tail stragglers (17..18 blocks/split at seq=2176).
  // Long sparse context (> 4096 tokens): 8-block (32 KiB) striped round-robin -> preserves
  // DRAM row-buffer locality while balancing clustered (sink + recent) sparse masks!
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

  // Exact FP32 Q pre-scaled by (1/sqrt(256)) * log2(e) in intel_sub_group_block_read4 lane order
  const float q_scale = 0.0625f * 1.4426950408889634f;
  const ulong q_dim = (ulong)num_q_heads * 256ul;
  const ulong kv_dim_u32 = (ulong)num_kv_heads * 128ul;  // 256 halfs = 128 uints per KV head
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

  // 8 KiB double-buffered SLM: 4 rows K + 4 rows V per ping-pong bank
  // -> 8 WGs/Xe-core = 64 WGs = 512 SGs = 100% HW thread & SLM occupancy!
  __local uint lK[2][4][128];
  __local uint lV[2][4][128];

  __global const uint* k_base_u = (__global const uint*)k_cache_fp16 + (ulong)h_kv * 128ul;
  __global const uint* v_base_u = (__global const uint*)v_cache_fp16 + (ulong)h_kv * 128ul;
  __global const uchar* mask = use_mask ? (visible_mask + (ulong)t * (ulong)seq_stride) : 0;
  const bool mask_u32 = (use_mask != 0u) && (((ulong)mask & 3ul) == 0ul);

  const uint load_row = sg_id & 3u;  // SGs 0..3 load K[0..3], SGs 4..7 load V[0..3] in parallel!
  const bool load_v = (sg_id >= 4u);
  __global const uint* my_kv_base = load_v ? v_base_u : k_base_u;

  uint iter = 0u;
  uint blk = blk_start;
  // T17: long sparse context -> skip whole 8-block stripes whose mask words are all zero with
  // one 32-byte read (WG-uniform), instead of 8 dependent per-block mask reads. The blocks that
  // are processed, and their order, are unchanged.
  const bool skip_empty_stripes = mask_u32 && (total_blocks > 1024u);
  bool at_stripe_start = true;
  while (blk < total_blocks) {
    // The 32-byte stripe probe must stay inside the visible mask row: without the bound below
    // it can read up to 3 bytes past `visible_seq_len` when `seq_stride % 32` is 29/30/31.
    // Falling through processes those blocks one by one, which is arithmetically identical.
    if (skip_empty_stripes && at_stripe_start && stripe_end - blk == 8u &&
        ((ulong)blk * 4ul + 32ul) <= (ulong)visible_seq_len) {
      const uint8 w = vload8(0, ((__global const uint*)mask) + blk);
      if ((w.s0 | w.s1 | w.s2 | w.s3 | w.s4 | w.s5 | w.s6 | w.s7) == 0u) {
        blk = stripe_end + stride_skip;
        stripe_end = min(blk + 8u, total_blocks);
        continue;
      }
    }
    at_stripe_start = false;
    const uint cur_blk = blk;
    ++blk;
    if (blk == stripe_end) {
      blk += stride_skip;
      stripe_end = min(blk + 8u, total_blocks);
      at_stripe_start = true;
    }

    const uint p_base = cur_blk << 2;
    const uint blk_len = min(4u, visible_seq_len - p_base);

    uint cnt = 0u;
    uint my_p = 0u;
    if (!use_mask) {
      cnt = blk_len;
      my_p = p_base + load_row;
    } else if (mask_u32 && blk_len == 4u) {
      const uint m4 = ((__global const uint*)mask)[cur_blk];
      if (m4 == 0u) continue;
      if (m4 == 0x01010101u) {
        cnt = 4u;
        my_p = p_base + load_row;
      } else {
        for (uint s = 0u; s < 4u; ++s) {
          if (mask[p_base + s] != 0) {
            if (load_row == cnt) my_p = p_base + s;
            ++cnt;
          }
        }
        if (cnt == 0u) continue;
      }
    } else {
      for (uint s = 0u; s < blk_len; ++s) {
        if (mask[p_base + s] != 0) {
          if (load_row == cnt) my_p = p_base + s;
          ++cnt;
        }
      }
      if (cnt == 0u) continue;
    }

    const uint cbuf = iter & 1u;
    if (load_row < cnt) {
      const ulong row_off = (ulong)my_p * kv_dim_u32;
      const uint4 b0 = intel_sub_group_block_read4(my_kv_base + row_off);
      const uint4 b1 = intel_sub_group_block_read4(my_kv_base + row_off + 64u);
      __local uint* dst = load_v ? lV[cbuf][load_row] : lK[cbuf][load_row];
      intel_sub_group_block_write4(dst, b0);
      intel_sub_group_block_write4(dst + 64u, b1);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (q_active) {
      if (cnt == 4u) {
        // 4-token blocked FP32 FlashAttention-2 online softmax (1 rescale per 4 tokens!)
        const float sc0 = qk_dot_slm_u32(lK[cbuf][0], q0, q1, q2, q3, q4, q5, q6, q7);
        const float sc1 = qk_dot_slm_u32(lK[cbuf][1], q0, q1, q2, q3, q4, q5, q6, q7);
        const float sc2 = qk_dot_slm_u32(lK[cbuf][2], q0, q1, q2, q3, q4, q5, q6, q7);
        const float sc3 = qk_dot_slm_u32(lK[cbuf][3], q0, q1, q2, q3, q4, q5, q6, q7);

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

        #define ACC_V_ROW(ROW, PVAL) \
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
        ACC_V_ROW(0, p0);
        ACC_V_ROW(1, p1);
        ACC_V_ROW(2, p2);
        ACC_V_ROW(3, p3);
        #undef ACC_V_ROW
      } else {
        for (uint r = 0u; r < cnt; ++r) {
          const float sc = qk_dot_slm_u32(lK[cbuf][r], q0, q1, q2, q3, q4, q5, q6, q7);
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
  }

  if (q_active) {
    if (lane == 0u) {
      split_ml[ml_idx] = (float2)(m_val, l_val);
    }
    if (l_val > 0.0f) {
      // 4 x 256B hardware block writes in exact SG-lane layout for reduce_kernel's block_read2!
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

// 2 WGs per (t, q_head), 64 threads (4 SGs) per WG -> 8 SGs per Q head (32 WGs = 128 SGs for M=1)!
// Each logical SG k (0..7) owns 32 floats = a_k (float2 per lane) matching split_kernel's block_write4!
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_flash_decode_gqa8_reduce_kernel(__global const float* split_acc,
                                                  __global const float2* split_ml,
                                                  __global const float* gate,
                                                  __global float* attn_pregate_out,
                                                  __global float* attn_gated_out,
                                                  uint T,
                                                  uint num_q_heads,
                                                  uint num_splits) {
  const uint wg = get_group_id(0);
  const uint head_wg = wg >> 1;
  const uint half_id = wg & 1u;
  if (head_wg >= T * num_q_heads) return;

  const uint sg_id = get_sub_group_id();        // 0..3
  const uint lane = get_sub_group_local_id();   // 0..15
  const uint k = half_id * 4u + sg_id;          // 0..7 -> 32 floats (1 float2/lane)
  const ulong base_ml = (ulong)head_wg * (ulong)num_splits;
  __global const uint* acc_base_u =
      (__global const uint*)(split_acc + base_ml * 256ul + (ulong)k * 32ul);

  float g_l = 0.0f;
  float2 o = (float2)(0.0f);
  if (num_splits <= 32u) {
    // Parallel-lane log-sum-exp combine (1-2 parallel exp2 across 16 lanes, 0 SLM, 0 barriers)
    // + 128B hardware intel_sub_group_block_read2 per active split!
    const float2 ml0 = (lane < num_splits) ? split_ml[base_ml + (ulong)lane]
                                           : (float2)(-3.402823466e+38f, 0.0f);
    const float2 ml1 = ((lane + 16u) < num_splits) ? split_ml[base_ml + (ulong)(lane + 16u)]
                                                   : (float2)(-3.402823466e+38f, 0.0f);
    const float m0 = (ml0.y > 0.0f) ? ml0.x : -3.402823466e+38f;
    const float m1 = (ml1.y > 0.0f) ? ml1.x : -3.402823466e+38f;
    const float g_m = sub_group_reduce_max(fmax(m0, m1));
    const float w0_lane = (ml0.y > 0.0f) ? native_exp2(ml0.x - g_m) : 0.0f;
    const float w1_lane = (ml1.y > 0.0f) ? native_exp2(ml1.x - g_m) : 0.0f;
    g_l = sub_group_reduce_add(fma(ml0.y, w0_lane, ml1.y * w1_lane));

    const uint n0 = min(num_splits, 16u);
    for (uint s = 0u; s < n0; ++s) {
      const float w = sub_group_broadcast(w0_lane, s);
      if (w > 0.0f) {
        const float2 v = as_float2(intel_sub_group_block_read2(acc_base_u + (ulong)s * 256ul));
        o = fma(v, (float2)(w), o);
      }
    }
    if (num_splits > 16u) {
      const uint n1 = num_splits - 16u;
      for (uint s = 0u; s < n1; ++s) {
        const float w = sub_group_broadcast(w1_lane, s);
        if (w > 0.0f) {
          const float2 v =
              as_float2(intel_sub_group_block_read2(acc_base_u + (ulong)(s + 16u) * 256ul));
          o = fma(v, (float2)(w), o);
        }
      }
    }
  } else {
    float g_m = -3.402823466e+38f;
    for (uint s = 0u; s < num_splits; ++s) {
      const float2 ml = split_ml[base_ml + (ulong)s];
      if (ml.y > 0.0f) g_m = fmax(g_m, ml.x);
    }
    for (uint s = 0u; s < num_splits; ++s) {
      const float2 ml = split_ml[base_ml + (ulong)s];
      if (ml.y > 0.0f) {
        const float w = native_exp2(ml.x - g_m);
        g_l = fma(ml.y, w, g_l);
        const float2 v = as_float2(intel_sub_group_block_read2(acc_base_u + (ulong)s * 256ul));
        o = fma(v, (float2)(w), o);
      }
    }
  }

  const ulong out_off = (ulong)head_wg * 256ul;
  const uint idx2 = k * 16u + lane;
  if (g_l <= 0.0f) {
    if (attn_pregate_out != 0) {
      vstore2((float2)(0.0f), idx2, attn_pregate_out + out_off);
    }
    vstore2((float2)(0.0f), idx2, attn_gated_out + out_off);
    return;
  }
  const float inv_l = 1.0f / g_l;
  const float2 pre = o * (float2)(inv_l);
  if (attn_pregate_out != 0) {
    vstore2(pre, idx2, attn_pregate_out + out_off);
  }
  const float2 g = vload2(idx2, gate + out_off);
  const float2 gated = (float2)(pre.x * sigmoid_f(g.x), pre.y * sigmoid_f(g.y));
  vstore2(gated, idx2, attn_gated_out + out_off);
}

// ============================================================================
// 4a. Intra-WG Split-KV Flash-QSA Decode (WG = 128 = 8 subgroups per Q head!)
//     128 subgroups total for 16-qhead / 2-kvhead GQA (16 per Xe-core = 100% EU occupancy!),
//     contiguous KV slices per subgroup, ZERO barriers inside KV loop,
//     1 single SLM merge barrier at end! Zero extra global scratch needed!
// ============================================================================

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_flash_decode_splitkv_kernel(__global const float* q,
                                              __global const float* gate,
                                              __global const half* k_cache_fp16,
                                              __global const half* v_cache_fp16,
                                              __global const uchar* visible_mask,
                                              __global float* attn_pregate_out,
                                              __global float* attn_gated_out,
                                              uint pos0,
                                              uint T,
                                              uint num_q_heads,
                                              uint num_kv_heads,
                                              uint use_mask) {
  const uint wg = get_group_id(0);
  if (wg >= T * num_q_heads) return;
  const uint t = wg / num_q_heads;
  const uint h = wg % num_q_heads;
  const uint sg_id = get_sub_group_id();        // 0..7 (8 KV-split slices)
  const uint lane = get_sub_group_local_id();   // 0..15 (16 floats = 4 float4s of head_dim=256)
  const uint gqa_group = num_q_heads / num_kv_heads;
  const uint h_kv = h / gqa_group;
  const uint seq_stride = pos0 + T;
  const uint visible_seq_len = pos0 + t + 1u;
  const float scale = 0.0625f;  // 1 / sqrt(256)

  const ulong q_dim = (ulong)num_q_heads * 256ul;
  const ulong kv_dim = (ulong)num_kv_heads * 256ul;
  __global const float* qh = q + (ulong)t * q_dim + (ulong)h * 256ul;
  __global const float* gh = gate + (ulong)t * q_dim + (ulong)h * 256ul;
  __global const uchar* mask = use_mask ? (visible_mask + (ulong)t * (ulong)seq_stride) : 0;

  __local float lM2[1][8];
  __local float lL2[1][8];
  __local float4 lA2[1][8 * 64];  // 8 KiB SLM (ZERO spills!)

  // Contiguous KV slice per subgroup for sequential HW prefetching
  const uint slice = (visible_seq_len + 7u) >> 3;
  const uint p_start = sg_id * slice;
  const uint p_end = min(p_start + slice, visible_seq_len);

  // Pre-scale Q by (1/sqrt(256)) * log2(e) ONCE so every token skips 3 multiplies!
  const float q_scale = scale * 1.4426950408889634f;
  const float4 q0 = vload4(lane + 0u, qh) * q_scale;
  const float4 q1 = vload4(lane + 16u, qh) * q_scale;
  const float4 q2 = vload4(lane + 32u, qh) * q_scale;
  const float4 q3 = vload4(lane + 48u, qh) * q_scale;

  float4 a0 = (float4)(0.0f);
  float4 a1 = (float4)(0.0f);
  float4 a2 = (float4)(0.0f);
  float4 a3 = (float4)(0.0f);
  float m_val = -1.0e20f;
  float l_val = 0.0f;

  const bool mask_u32 = (use_mask != 0u) && (((ulong)mask & 3ul) == 0ul);
  for (uint p = p_start; p < p_end; ++p) {
    if (use_mask) {
      if (mask_u32 && (p & 3u) == 0u && p + 3u < p_end) {
        if (((__global const uint*)mask)[p >> 2] == 0u) {
          p += 3u;
          continue;
        }
      }
      if (mask[p] == 0) continue;
    }
    __global const half* kh = k_cache_fp16 + (ulong)p * kv_dim + (ulong)h_kv * 256ul;
    __global const half* vh = v_cache_fp16 + (ulong)p * kv_dim + (ulong)h_kv * 256ul;

    const float4 k0 = convert_float4(vload4(lane + 0u, kh));
    const float4 k1 = convert_float4(vload4(lane + 16u, kh));
    const float4 k2 = convert_float4(vload4(lane + 32u, kh));
    const float4 k3 = convert_float4(vload4(lane + 48u, kh));

    float part = fma(q0.x, k0.x, fma(q0.y, k0.y, fma(q0.z, k0.z, q0.w * k0.w)));
    part = fma(q1.x, k1.x, fma(q1.y, k1.y, fma(q1.z, k1.z, fma(q1.w, k1.w, part))));
    part = fma(q2.x, k2.x, fma(q2.y, k2.y, fma(q2.z, k2.z, fma(q2.w, k2.w, part))));
    part = fma(q3.x, k3.x, fma(q3.y, k3.y, fma(q3.z, k3.z, fma(q3.w, k3.w, part))));

    const float sc = sub_group_reduce_add(part);
    const float m_new = fmax(m_val, sc);
    const float alpha = native_exp2(m_val - m_new);
    const float pw = native_exp2(sc - m_new);
    l_val = fma(l_val, alpha, pw);
    m_val = m_new;

    const float4 v0 = convert_float4(vload4(lane + 0u, vh));
    const float4 v1 = convert_float4(vload4(lane + 16u, vh));
    const float4 v2 = convert_float4(vload4(lane + 32u, vh));
    const float4 v3 = convert_float4(vload4(lane + 48u, vh));

    const float4 al4 = (float4)(alpha);
    const float4 pw4 = (float4)(pw);
    a0 = fma(pw4, v0, a0 * al4);
    a1 = fma(pw4, v1, a1 * al4);
    a2 = fma(pw4, v2, a2 * al4);
    a3 = fma(pw4, v3, a3 * al4);
  }

  // Merge 8 subgroups in SLM with 1 single barrier (m_val is already in log2 space!)
  if (lane == 0u) {
    lM2[0][sg_id] = m_val;
    lL2[0][sg_id] = l_val;
  }
  const uint base = sg_id * 64u;
  lA2[0][base + lane + 0u] = a0;
  lA2[0][base + lane + 16u] = a1;
  lA2[0][base + lane + 32u] = a2;
  lA2[0][base + lane + 48u] = a3;
  barrier(CLK_LOCAL_MEM_FENCE);

  // Subgroup 0 reduces across the 8 slices and writes final gated output
  if (sg_id == 0u) {
    float g_m = -1.0e20f;
    #pragma unroll
    for (uint s = 0; s < 8u; ++s) {
      if (lL2[0][s] > 0.0f) g_m = fmax(g_m, lM2[0][s]);
    }
    float g_l = 0.0f;
    float4 o0 = (float4)(0.0f), o1 = (float4)(0.0f), o2 = (float4)(0.0f), o3 = (float4)(0.0f);
    #pragma unroll
    for (uint s = 0; s < 8u; ++s) {
      const float ls = lL2[0][s];
      if (ls > 0.0f) {
        const float w = native_exp2(lM2[0][s] - g_m);
        g_l = fma(ls, w, g_l);
        const float4 w4 = (float4)(w);
        const uint sb = s * 64u;
        o0 = fma(lA2[0][sb + lane + 0u], w4, o0);
        o1 = fma(lA2[0][sb + lane + 16u], w4, o1);
        o2 = fma(lA2[0][sb + lane + 32u], w4, o2);
        o3 = fma(lA2[0][sb + lane + 48u], w4, o3);
      }
    }
    const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    const float4 inv4 = (float4)(inv_l);
    const float4 p0 = o0 * inv4, p1 = o1 * inv4, p2 = o2 * inv4, p3 = o3 * inv4;
    __global float* dst_pre = (attn_pregate_out != 0)
        ? (attn_pregate_out + (ulong)t * q_dim + (ulong)h * 256ul)
        : 0;
    __global float* dst_gat = attn_gated_out + (ulong)t * q_dim + (ulong)h * 256ul;
    if (dst_pre != 0) {
      vstore4(p0, lane + 0u, dst_pre);
      vstore4(p1, lane + 16u, dst_pre);
      vstore4(p2, lane + 32u, dst_pre);
      vstore4(p3, lane + 48u, dst_pre);
    }
    const float4 g0 = vload4(lane + 0u, gh);
    const float4 g1 = vload4(lane + 16u, gh);
    const float4 g2 = vload4(lane + 32u, gh);
    const float4 g3 = vload4(lane + 48u, gh);
    vstore4(p0 * (float4)(sigmoid_f(g0.x), sigmoid_f(g0.y), sigmoid_f(g0.z), sigmoid_f(g0.w)), lane + 0u, dst_gat);
    vstore4(p1 * (float4)(sigmoid_f(g1.x), sigmoid_f(g1.y), sigmoid_f(g1.z), sigmoid_f(g1.w)), lane + 16u, dst_gat);
    vstore4(p2 * (float4)(sigmoid_f(g2.x), sigmoid_f(g2.y), sigmoid_f(g2.z), sigmoid_f(g2.w)), lane + 32u, dst_gat);
    vstore4(p3 * (float4)(sigmoid_f(g3.x), sigmoid_f(g3.y), sigmoid_f(g3.z), sigmoid_f(g3.w)), lane + 48u, dst_gat);
  }
}

// ============================================================================
// 4b. Flash-QSA Generic Subgroup-16 Kernel (arbitrary head_dim <= 256)
// ============================================================================

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_flash_decode_sg16_kernel(__global const float* q,
                                           __global const float* gate,
                                           __global const half* k_cache_fp16,
                                           __global const half* v_cache_fp16,
                                           __global const uchar* visible_mask,
                                           __global float* attn_pregate_out,
                                           __global float* attn_gated_out,
                                           uint pos0,
                                           uint T,
                                           uint num_q_heads,
                                           uint num_kv_heads,
                                           uint head_dim,
                                           uint use_mask) {
  const uint wg = get_group_id(0);
  const uint lid = get_local_id(0);  // 0..15 (1 subgroup!)
  if (wg >= T * num_q_heads) return;
  const uint t = wg / num_q_heads;
  const uint h = wg % num_q_heads;
  const uint gqa_group = num_q_heads / num_kv_heads;
  const uint h_kv = h / gqa_group;
  const uint seq_stride = pos0 + T;
  const uint visible_seq_len = pos0 + t + 1u;
  const float scale = rsqrt((float)head_dim);

  const ulong q_dim = (ulong)num_q_heads * (ulong)head_dim;
  const ulong kv_dim = (ulong)num_kv_heads * (ulong)head_dim;
  __global const float* qh = q + (ulong)t * q_dim + (ulong)h * (ulong)head_dim;
  __global const float* gh = gate + (ulong)t * q_dim + (ulong)h * (ulong)head_dim;
  __global const uchar* mask = use_mask ? (visible_mask + (ulong)t * (ulong)seq_stride) : 0;

  // Fast vectorized path for head_dim == 256 (16 floats = 4 float4s per lane, ZERO barriers!)
  if (head_dim == 256u) {
    const float4 q0 = vload4(lid + 0u, qh);
    const float4 q1 = vload4(lid + 16u, qh);
    const float4 q2 = vload4(lid + 32u, qh);
    const float4 q3 = vload4(lid + 48u, qh);

    float4 a0 = (float4)(0.0f);
    float4 a1 = (float4)(0.0f);
    float4 a2 = (float4)(0.0f);
    float4 a3 = (float4)(0.0f);
    float m_val = -3.402823466e+38f;
    float l_val = 0.0f;

    for (uint p = 0; p < visible_seq_len; ++p) {
      if (use_mask && mask[p] == 0) continue;
      __global const half* kh = k_cache_fp16 + (ulong)p * kv_dim + (ulong)h_kv * 256ul;
      __global const half* vh = v_cache_fp16 + (ulong)p * kv_dim + (ulong)h_kv * 256ul;

      const float4 k0 = convert_float4(vload4(lid + 0u, kh));
      const float4 k1 = convert_float4(vload4(lid + 16u, kh));
      const float4 k2 = convert_float4(vload4(lid + 32u, kh));
      const float4 k3 = convert_float4(vload4(lid + 48u, kh));

      float part = 0.0f;
      part = fma(q0.x, k0.x, fma(q0.y, k0.y, fma(q0.z, k0.z, fma(q0.w, k0.w, part))));
      part = fma(q1.x, k1.x, fma(q1.y, k1.y, fma(q1.z, k1.z, fma(q1.w, k1.w, part))));
      part = fma(q2.x, k2.x, fma(q2.y, k2.y, fma(q2.z, k2.z, fma(q2.w, k2.w, part))));
      part = fma(q3.x, k3.x, fma(q3.y, k3.y, fma(q3.z, k3.z, fma(q3.w, k3.w, part))));

      const float sc = sub_group_reduce_add(part) * scale;
      const float m_new = fmax(m_val, sc);
      const float alpha = (l_val > 0.0f) ? exp(m_val - m_new) : 0.0f;
      const float pw = exp(sc - m_new);
      l_val = fma(l_val, alpha, pw);
      m_val = m_new;

      const float4 v0 = convert_float4(vload4(lid + 0u, vh));
      const float4 v1 = convert_float4(vload4(lid + 16u, vh));
      const float4 v2 = convert_float4(vload4(lid + 32u, vh));
      const float4 v3 = convert_float4(vload4(lid + 48u, vh));

      const float4 al4 = (float4)(alpha);
      const float4 pw4 = (float4)(pw);
      a0 = fma(pw4, v0, a0 * al4);
      a1 = fma(pw4, v1, a1 * al4);
      a2 = fma(pw4, v2, a2 * al4);
      a3 = fma(pw4, v3, a3 * al4);
    }

    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    const float4 inv4 = (float4)(inv_l);
    const float4 p0 = a0 * inv4, p1 = a1 * inv4, p2 = a2 * inv4, p3 = a3 * inv4;
    __global float* dst_pre = (attn_pregate_out != 0)
        ? (attn_pregate_out + (ulong)t * q_dim + (ulong)h * 256ul)
        : 0;
    __global float* dst_gat = attn_gated_out + (ulong)t * q_dim + (ulong)h * 256ul;
    if (dst_pre != 0) {
      vstore4(p0, lid + 0u, dst_pre);
      vstore4(p1, lid + 16u, dst_pre);
      vstore4(p2, lid + 32u, dst_pre);
      vstore4(p3, lid + 48u, dst_pre);
    }
    const float4 g0 = vload4(lid + 0u, gh);
    const float4 g1 = vload4(lid + 16u, gh);
    const float4 g2 = vload4(lid + 32u, gh);
    const float4 g3 = vload4(lid + 48u, gh);
    vstore4(p0 * (float4)(sigmoid_f(g0.x), sigmoid_f(g0.y), sigmoid_f(g0.z), sigmoid_f(g0.w)), lid + 0u, dst_gat);
    vstore4(p1 * (float4)(sigmoid_f(g1.x), sigmoid_f(g1.y), sigmoid_f(g1.z), sigmoid_f(g1.w)), lid + 16u, dst_gat);
    vstore4(p2 * (float4)(sigmoid_f(g2.x), sigmoid_f(g2.y), sigmoid_f(g2.z), sigmoid_f(g2.w)), lid + 32u, dst_gat);
    vstore4(p3 * (float4)(sigmoid_f(g3.x), sigmoid_f(g3.y), sigmoid_f(g3.z), sigmoid_f(g3.w)), lid + 48u, dst_gat);
    return;
  }

  // Generic head_dim <= 256 (16 floats/lane max)
  float qreg[16];
  float acc[16];
  for (uint i = 0; i < 16u; ++i) {
    const uint d = lid + i * 16u;
    qreg[i] = (d < head_dim) ? qh[d] : 0.0f;
    acc[i] = 0.0f;
  }
  float m_val = -3.402823466e+38f;
  float l_val = 0.0f;
  for (uint p = 0; p < visible_seq_len; ++p) {
    if (use_mask && mask[p] == 0) continue;
    __global const half* kh = k_cache_fp16 + (ulong)p * kv_dim + (ulong)h_kv * (ulong)head_dim;
    __global const half* vh = v_cache_fp16 + (ulong)p * kv_dim + (ulong)h_kv * (ulong)head_dim;
    float part = 0.0f;
    for (uint i = 0; i < 16u; ++i) {
      const uint d = lid + i * 16u;
      if (d < head_dim) part = fma(qreg[i], (float)kh[d], part);
    }
    const float sc = sub_group_reduce_add(part) * scale;
    const float m_new = fmax(m_val, sc);
    const float alpha = (l_val > 0.0f) ? exp(m_val - m_new) : 0.0f;
    const float pw = exp(sc - m_new);
    l_val = fma(l_val, alpha, pw);
    m_val = m_new;
    for (uint i = 0; i < 16u; ++i) {
      const uint d = lid + i * 16u;
      if (d < head_dim) acc[i] = fma(pw, (float)vh[d], acc[i] * alpha);
    }
  }
  const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
  __global float* dst_pre = (attn_pregate_out != 0)
      ? (attn_pregate_out + (ulong)t * q_dim + (ulong)h * (ulong)head_dim)
      : 0;
  __global float* dst_gat = attn_gated_out + (ulong)t * q_dim + (ulong)h * (ulong)head_dim;
  for (uint i = 0; i < 16u; ++i) {
    const uint d = lid + i * 16u;
    if (d < head_dim) {
      const float pre = acc[i] * inv_l;
      if (dst_pre != 0) dst_pre[d] = pre;
      dst_gat[d] = pre * sigmoid_f(gh[d]);
    }
  }
}

// ============================================================================
// 4c. T17 GQA-Grouped Masked Prefill Flash-QSA (head_dim == 256, T > 8)
//     1 WG (128 threads = 8 SG16) per (t, h_kv, q_chunk): the up-to-8 query heads that share a
//     KV head process the same selected positions at the same time, so each K/V row is fetched
//     once per WG (L1-shared) instead of once per head. The mask is scanned 64 positions per
//     subgroup step (one uchar4 per lane + sub_group_any) instead of one byte per iteration,
//     so the cost follows the ~2,048 selected tokens, not the full context.
//     Each subgroup's per-position math (vload4 lane layout, fma chain, sub_group_reduce_add,
//     exp online softmax, rescale order, output gate) is copied verbatim from the head_dim==256
//     path of qsa_flash_decode_sg16_kernel and visits the same positions in ascending order, so
//     outputs are byte-identical to it. Zero SLM, zero barriers (inactive SGs may exit early).
// ============================================================================

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_flash_prefill_gqa_masked_kernel(__global const float* q,
                                                  __global const float* gate,
                                                  __global const half* k_cache_fp16,
                                                  __global const half* v_cache_fp16,
                                                  __global const uchar* visible_mask,
                                                  __global float* attn_pregate_out,
                                                  __global float* attn_gated_out,
                                                  uint pos0,
                                                  uint T,
                                                  uint num_q_heads,
                                                  uint num_kv_heads,
                                                  uint head_dim,
                                                  uint use_mask) {
  const uint gqa_group = num_q_heads / num_kv_heads;
  const uint q_chunks = (gqa_group + 7u) >> 3;
  const uint wg = get_group_id(0);
  const uint t = wg % T;
  const uint tmp = wg / T;
  const uint q_chunk = tmp % q_chunks;
  const uint h_kv = tmp / q_chunks;
  if (h_kv >= num_kv_heads) return;
  const uint q_local = q_chunk * 8u + get_sub_group_id();
  if (q_local >= gqa_group) return;
  const uint h = h_kv * gqa_group + q_local;
  const uint lid = get_sub_group_local_id();  // 0..15
  const uint seq_stride = pos0 + T;
  const uint visible_seq_len = pos0 + t + 1u;
  const float scale = rsqrt((float)head_dim);

  const ulong q_dim = (ulong)num_q_heads * (ulong)head_dim;
  const ulong kv_dim = (ulong)num_kv_heads * (ulong)head_dim;
  __global const float* qh = q + (ulong)t * q_dim + (ulong)h * (ulong)head_dim;
  __global const float* gh = gate + (ulong)t * q_dim + (ulong)h * (ulong)head_dim;
  __global const uchar* mask = use_mask ? (visible_mask + (ulong)t * (ulong)seq_stride) : 0;

  const float4 q0 = vload4(lid + 0u, qh);
  const float4 q1 = vload4(lid + 16u, qh);
  const float4 q2 = vload4(lid + 32u, qh);
  const float4 q3 = vload4(lid + 48u, qh);

  float4 a0 = (float4)(0.0f);
  float4 a1 = (float4)(0.0f);
  float4 a2 = (float4)(0.0f);
  float4 a3 = (float4)(0.0f);
  float m_val = -3.402823466e+38f;
  float l_val = 0.0f;

#define QSA_PREFILL_ATTEND(P)                                                              \
  do {                                                                                     \
    __global const half* kh = k_cache_fp16 + (ulong)(P) * kv_dim + (ulong)h_kv * 256ul;    \
    __global const half* vh = v_cache_fp16 + (ulong)(P) * kv_dim + (ulong)h_kv * 256ul;    \
    const float4 k0 = convert_float4(vload4(lid + 0u, kh));                                \
    const float4 k1 = convert_float4(vload4(lid + 16u, kh));                               \
    const float4 k2 = convert_float4(vload4(lid + 32u, kh));                               \
    const float4 k3 = convert_float4(vload4(lid + 48u, kh));                               \
    float part = 0.0f;                                                                     \
    part = fma(q0.x, k0.x, fma(q0.y, k0.y, fma(q0.z, k0.z, fma(q0.w, k0.w, part))));      \
    part = fma(q1.x, k1.x, fma(q1.y, k1.y, fma(q1.z, k1.z, fma(q1.w, k1.w, part))));      \
    part = fma(q2.x, k2.x, fma(q2.y, k2.y, fma(q2.z, k2.z, fma(q2.w, k2.w, part))));      \
    part = fma(q3.x, k3.x, fma(q3.y, k3.y, fma(q3.z, k3.z, fma(q3.w, k3.w, part))));      \
    const float sc = sub_group_reduce_add(part) * scale;                                   \
    const float m_new = fmax(m_val, sc);                                                   \
    const float alpha = (l_val > 0.0f) ? exp(m_val - m_new) : 0.0f;                        \
    const float pw = exp(sc - m_new);                                                      \
    l_val = fma(l_val, alpha, pw);                                                         \
    m_val = m_new;                                                                         \
    const float4 v0 = convert_float4(vload4(lid + 0u, vh));                                \
    const float4 v1 = convert_float4(vload4(lid + 16u, vh));                               \
    const float4 v2 = convert_float4(vload4(lid + 32u, vh));                               \
    const float4 v3 = convert_float4(vload4(lid + 48u, vh));                               \
    const float4 al4 = (float4)(alpha);                                                    \
    const float4 pw4 = (float4)(pw);                                                       \
    a0 = fma(pw4, v0, a0 * al4);                                                           \
    a1 = fma(pw4, v1, a1 * al4);                                                           \
    a2 = fma(pw4, v2, a2 * al4);                                                           \
    a3 = fma(pw4, v3, a3 * al4);                                                           \
  } while (0)

  if (!use_mask) {
    for (uint p = 0; p < visible_seq_len; ++p) {
      QSA_PREFILL_ATTEND(p);
    }
  } else {
    for (uint w0 = 0u; w0 < visible_seq_len; w0 += 64u) {
      const uint pl = w0 + (lid << 2);
      uint m = 0u;
      if (pl + 3u < visible_seq_len) {
        m = as_uint(vload4(0, mask + pl));
      } else {
        for (uint s = 0u; s < 4u; ++s) {
          if (pl + s < visible_seq_len && mask[pl + s] != 0) m |= 1u << (s << 3);
        }
      }
      if (!sub_group_any(m != 0u)) continue;
      for (uint l = 0u; l < 16u; ++l) {
        const uint ml = sub_group_broadcast(m, l);
        if (ml == 0u) continue;
        for (uint s = 0u; s < 4u; ++s) {
          if (((ml >> (s << 3)) & 0xFFu) != 0u) {
            QSA_PREFILL_ATTEND(w0 + (l << 2) + s);
          }
        }
      }
    }
  }
#undef QSA_PREFILL_ATTEND

  const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
  const float4 inv4 = (float4)(inv_l);
  const float4 p0 = a0 * inv4, p1 = a1 * inv4, p2 = a2 * inv4, p3 = a3 * inv4;
  __global float* dst_pre = (attn_pregate_out != 0)
      ? (attn_pregate_out + (ulong)t * q_dim + (ulong)h * 256ul)
      : 0;
  __global float* dst_gat = attn_gated_out + (ulong)t * q_dim + (ulong)h * 256ul;
  if (dst_pre != 0) {
    vstore4(p0, lid + 0u, dst_pre);
    vstore4(p1, lid + 16u, dst_pre);
    vstore4(p2, lid + 32u, dst_pre);
    vstore4(p3, lid + 48u, dst_pre);
  }
  const float4 g0 = vload4(lid + 0u, gh);
  const float4 g1 = vload4(lid + 16u, gh);
  const float4 g2 = vload4(lid + 32u, gh);
  const float4 g3 = vload4(lid + 48u, gh);
  vstore4(p0 * (float4)(sigmoid_f(g0.x), sigmoid_f(g0.y), sigmoid_f(g0.z), sigmoid_f(g0.w)), lid + 0u, dst_gat);
  vstore4(p1 * (float4)(sigmoid_f(g1.x), sigmoid_f(g1.y), sigmoid_f(g1.z), sigmoid_f(g1.w)), lid + 16u, dst_gat);
  vstore4(p2 * (float4)(sigmoid_f(g2.x), sigmoid_f(g2.y), sigmoid_f(g2.z), sigmoid_f(g2.w)), lid + 32u, dst_gat);
  vstore4(p3 * (float4)(sigmoid_f(g3.x), sigmoid_f(g3.y), sigmoid_f(g3.z), sigmoid_f(g3.w)), lid + 48u, dst_gat);
}

// ============================================================================
// 4b. GQA-4 SLM-Tiled Flash-QSA Prefill (WG = 64 = 4 Q heads sharing 1 KV head)
//     Loads TILE_KV = 8 FP16 K/V rows into 8 KiB SLM and reuses 4x across Q heads!
//     Only used when head_dim == 256 and (num_q_heads / num_kv_heads) % 4 == 0.
// ============================================================================

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_flash_prefill_gqa4_kernel(__global const float* q,
                                            __global const float* gate,
                                            __global const half* k_cache_fp16,
                                            __global const half* v_cache_fp16,
                                            __global const uchar* visible_mask,
                                            __global float* attn_pregate_out,
                                            __global float* attn_gated_out,
                                            uint pos0,
                                            uint T,
                                            uint num_q_heads,
                                            uint num_kv_heads,
                                            uint use_mask) {
  const uint q_groups = num_q_heads >> 2;  // 4 Q heads per WG
  const uint wg = get_group_id(0);
  const uint t = wg / q_groups;
  const uint qg = wg % q_groups;
  if (t >= T) return;

  const uint sg_id = get_sub_group_id();        // 0..3 -> which of the 4 Q heads
  const uint lane = get_sub_group_local_id();   // 0..15 -> 16 floats (4 float4s) of head_dim=256
  const uint lid = get_local_id(0);             // 0..63
  const uint h = qg * 4u + sg_id;
  const uint gqa_group = num_q_heads / num_kv_heads;
  const uint h_kv = h / gqa_group;
  const uint seq_stride = pos0 + T;
  const uint visible_seq_len = pos0 + t + 1u;
  const float scale = 0.0625f;  // 1 / sqrt(256)

  const ulong q_dim = (ulong)num_q_heads * 256ul;
  const ulong kv_dim = (ulong)num_kv_heads * 256ul;
  __global const float* qh = q + (ulong)t * q_dim + (ulong)h * 256ul;
  __global const float* gh = gate + (ulong)t * q_dim + (ulong)h * 256ul;
  __global const uchar* mask = use_mask ? (visible_mask + (ulong)t * (ulong)seq_stride) : 0;

  const float4 q0 = vload4(lane + 0u, qh);
  const float4 q1 = vload4(lane + 16u, qh);
  const float4 q2 = vload4(lane + 32u, qh);
  const float4 q3 = vload4(lane + 48u, qh);

  float4 a0 = (float4)(0.0f);
  float4 a1 = (float4)(0.0f);
  float4 a2 = (float4)(0.0f);
  float4 a3 = (float4)(0.0f);
  float m_val = -3.402823466e+38f;
  float l_val = 0.0f;

  // 16 KiB SLM for 16 FP16 K rows + 16 FP16 V rows (64 half4s per row)
  __local half4 lK[16 * 64];
  __local half4 lV[16 * 64];
  __local uchar lValid[16];

  for (uint p0 = 0; p0 < visible_seq_len; p0 += 16u) {
    const uint tile_len = min(16u, visible_seq_len - p0);
    if (use_mask) {
      if (lid < 16u) lValid[lid] = (lid < tile_len) ? mask[p0 + lid] : 0;
      barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Collaboratively load K and V tiles into SLM (64 threads load 64 half4s per row!)
    for (uint r = 0; r < tile_len; ++r) {
      if (!use_mask || lValid[r] != 0) {
        const ulong kv_off = (ulong)(p0 + r) * kv_dim + (ulong)h_kv * 256ul;
        lK[r * 64u + lid] = vload4(lid, k_cache_fp16 + kv_off);
        lV[r * 64u + lid] = vload4(lid, v_cache_fp16 + kv_off);
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Each subgroup attends over the 16 cached KV rows with ZERO barriers
    for (uint r = 0; r < tile_len; ++r) {
      if (use_mask && lValid[r] == 0) continue;
      const uint base = r * 64u;
      const float4 k0 = convert_float4(lK[base + lane + 0u]);
      const float4 k1 = convert_float4(lK[base + lane + 16u]);
      const float4 k2 = convert_float4(lK[base + lane + 32u]);
      const float4 k3 = convert_float4(lK[base + lane + 48u]);

      float part = 0.0f;
      part = fma(q0.x, k0.x, fma(q0.y, k0.y, fma(q0.z, k0.z, fma(q0.w, k0.w, part))));
      part = fma(q1.x, k1.x, fma(q1.y, k1.y, fma(q1.z, k1.z, fma(q1.w, k1.w, part))));
      part = fma(q2.x, k2.x, fma(q2.y, k2.y, fma(q2.z, k2.z, fma(q2.w, k2.w, part))));
      part = fma(q3.x, k3.x, fma(q3.y, k3.y, fma(q3.z, k3.z, fma(q3.w, k3.w, part))));

      const float sc = sub_group_reduce_add(part) * scale;
      const float m_new = fmax(m_val, sc);
      const float alpha = (l_val > 0.0f) ? exp(m_val - m_new) : 0.0f;
      const float pw = exp(sc - m_new);
      l_val = fma(l_val, alpha, pw);
      m_val = m_new;

      const float4 v0 = convert_float4(lV[base + lane + 0u]);
      const float4 v1 = convert_float4(lV[base + lane + 16u]);
      const float4 v2 = convert_float4(lV[base + lane + 32u]);
      const float4 v3 = convert_float4(lV[base + lane + 48u]);

      const float4 al4 = (float4)(alpha);
      const float4 pw4 = (float4)(pw);
      a0 = fma(pw4, v0, a0 * al4);
      a1 = fma(pw4, v1, a1 * al4);
      a2 = fma(pw4, v2, a2 * al4);
      a3 = fma(pw4, v3, a3 * al4);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
  const float4 inv4 = (float4)(inv_l);
  const float4 p0 = a0 * inv4, p1 = a1 * inv4, p2 = a2 * inv4, p3 = a3 * inv4;
  __global float* dst_pre = (attn_pregate_out != 0)
      ? (attn_pregate_out + (ulong)t * q_dim + (ulong)h * 256ul)
      : 0;
  __global float* dst_gat = attn_gated_out + (ulong)t * q_dim + (ulong)h * 256ul;
  if (dst_pre != 0) {
    vstore4(p0, lane + 0u, dst_pre);
    vstore4(p1, lane + 16u, dst_pre);
    vstore4(p2, lane + 32u, dst_pre);
    vstore4(p3, lane + 48u, dst_pre);
  }
  const float4 g0 = vload4(lane + 0u, gh);
  const float4 g1 = vload4(lane + 16u, gh);
  const float4 g2 = vload4(lane + 32u, gh);
  const float4 g3 = vload4(lane + 48u, gh);
  vstore4(p0 * (float4)(sigmoid_f(g0.x), sigmoid_f(g0.y), sigmoid_f(g0.z), sigmoid_f(g0.w)), lane + 0u, dst_gat);
  vstore4(p1 * (float4)(sigmoid_f(g1.x), sigmoid_f(g1.y), sigmoid_f(g1.z), sigmoid_f(g1.w)), lane + 16u, dst_gat);
  vstore4(p2 * (float4)(sigmoid_f(g2.x), sigmoid_f(g2.y), sigmoid_f(g2.z), sigmoid_f(g2.w)), lane + 32u, dst_gat);
  vstore4(p3 * (float4)(sigmoid_f(g3.x), sigmoid_f(g3.y), sigmoid_f(g3.z), sigmoid_f(g3.w)), lane + 48u, dst_gat);
}


// ============================================================================
// 5. Track D (T36): Group-wise Asymmetric Q8g32 KV Cache Kernels
//    Layout per KV head (head_dim % 32 == 0, G = head_dim / 32):
//      bytes [0 .. head_dim - 1]            : uchar codes[head_dim]
//      bytes [head_dim .. head_dim + 4*G-1] : half2 sm[G] = (scale, min)
//    For head_dim = 256: 256 + 32 = 288 B/head (32-byte aligned = 72 uints).
//    For num_kv_heads = 2: 576 B/token (-43.75% vs FP16 1024 B/token).
//    Exact same argument counts & mutable pos0 indices as FP16 twins!
// ============================================================================

inline float q8g32_sanitize_f32(float v) {
  if (isnan(v)) return 0.0f;
  return clamp(v, -65504.0f, 65504.0f);
}

inline void q8g32_store_group_sg16(float2 x, uint lane, __global uchar* dst_codes_grp,
                                   __global half2* dst_sm_slot) {
  x = (float2)(q8g32_sanitize_f32(x.x), q8g32_sanitize_f32(x.y));
  const float gmin = sub_group_reduce_min(fmin(x.x, x.y));
  const float gmax = sub_group_reduce_max(fmax(x.x, x.y));
  ushort h_min_bits = as_ushort((half)gmin);
  if ((float)as_half(h_min_bits) > gmin) {
    if ((h_min_bits & 0x8000u) == 0u) {
      if (h_min_bits > 0u) h_min_bits -= 1u;
      else h_min_bits = 0x8001u;
    } else if (h_min_bits < 0xFBFFu) {
      h_min_bits += 1u;
    }
  }
  const half h_min = as_half(h_min_bits);
  const float f_min = (float)h_min;
  const float raw_scale = clamp(fmax(gmax - f_min, 0.0f) * (1.0f / 255.0f), 0.0f, 65504.0f);
  ushort h_sc_bits = as_ushort((half)raw_scale);
  if ((float)as_half(h_sc_bits) < raw_scale && h_sc_bits < 0x7BFFu) {
    h_sc_bits += 1u;
  }
  const half h_scale = as_half(h_sc_bits);
  const float f_scale = (float)h_scale;
  const float inv = (f_scale > 0.0f) ? (1.0f / f_scale) : 0.0f;
  const uchar2 q = convert_uchar2_sat_rte((x - (float2)(f_min)) * inv);
  vstore2(q, lane, dst_codes_grp);
  if (lane == 0u) *dst_sm_slot = (half2)(h_scale, h_min);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_prepare_qkv_q8g32_kernel(__global const float* q_gate_raw,
                                           __global const float* k_raw,
                                           __global const float* v_raw,
                                           __global const float* q_norm,
                                           __global const float* k_norm,
                                           __global float* q_out,
                                           __global float* gate_out,
                                           __global uchar* k_cache_q8g32,
                                           __global uchar* v_cache_q8g32,
                                           __global float* debug_q_normed,
                                           __global float* debug_k_normed,
                                           uint pos0,
                                           uint T,
                                           uint num_q_heads,
                                           uint num_kv_heads,
                                           uint head_dim,
                                           uint rotary_dim,
                                           float rope_theta,
                                           float eps) {
  const uint wg = get_group_id(0);
  const uint lid = get_local_id(0);
  const uint tq = T * num_q_heads;
  const uint n_pairs = rotary_dim >> 1;

  __local float sg_sums[4];
  __local float k_row[256];

  if (wg < tq) {
    const uint t = wg / num_q_heads;
    const uint h = wg % num_q_heads;
    const uint pos = pos0 + t;
    const ulong q_dim = (ulong)num_q_heads * (ulong)head_dim;
    __global const float* src_q =
        q_gate_raw + (ulong)t * 2ul * q_dim + (ulong)h * 2ul * (ulong)head_dim;
    __global const float* src_g = src_q + (ulong)head_dim;
    __global float* dst_q = q_out + (ulong)t * q_dim + (ulong)h * (ulong)head_dim;
    __global float* dst_g = gate_out + (ulong)t * q_dim + (ulong)h * (ulong)head_dim;
    __global float* dbg_q = (debug_q_normed != 0)
        ? (debug_q_normed + (ulong)t * q_dim + (ulong)h * (ulong)head_dim)
        : 0;

    float sq = 0.0f;
    for (uint d = lid; d < head_dim; d += 64u) {
      const float v = src_q[d];
      if (head_dim <= 256u) k_row[d] = v;
      sq = fma(v, v, sq);
      dst_g[d] = src_g[d];
    }
    const float total = wg_reduce_sum_64_sg16(sq, sg_sums);
    const float inv_rms = rsqrt(total / (float)head_dim + eps);

    for (uint j = lid; j < n_pairs; j += 64u) {
      const float qj0 = (head_dim <= 256u) ? k_row[j] : src_q[j];
      const float qj1 = (head_dim <= 256u) ? k_row[j + n_pairs] : src_q[j + n_pairs];
      const float x0 = qj0 * inv_rms * q_norm[j];
      const float x1 = qj1 * inv_rms * q_norm[j + n_pairs];
      if (dbg_q != 0) {
        dbg_q[j] = x0;
        dbg_q[j + n_pairs] = x1;
      }
      float r0, r1;
      rope_neox_pair(x0, x1, j, rotary_dim, pos, rope_theta, &r0, &r1);
      dst_q[j] = r0;
      dst_q[j + n_pairs] = r1;
    }
    for (uint d = rotary_dim + lid; d < head_dim; d += 64u) {
      const float qd = (head_dim <= 256u) ? k_row[d] : src_q[d];
      const float v = qd * inv_rms * q_norm[d];
      if (dbg_q != 0) dbg_q[d] = v;
      dst_q[d] = v;
    }
  } else {
    const uint local_wg = wg - tq;
    if (local_wg >= T * num_kv_heads) return;
    const uint t = local_wg / num_kv_heads;
    const uint h = local_wg % num_kv_heads;
    const uint pos = pos0 + t;
    const uint sg_id = get_sub_group_id();
    const uint lane = get_sub_group_local_id();
    const uint num_groups = head_dim >> 5;
    const ulong kv_dim = (ulong)num_kv_heads * (ulong)head_dim;
    const ulong head_bytes = (ulong)head_dim + (ulong)num_groups * 4ul;
    const ulong kv_row_bytes = (ulong)num_kv_heads * head_bytes;

    __global const float* src_k = k_raw + (ulong)t * kv_dim + (ulong)h * (ulong)head_dim;
    __global const float* src_v = v_raw + (ulong)t * kv_dim + (ulong)h * (ulong)head_dim;
    __global uchar* dst_k = k_cache_q8g32 + (ulong)pos * kv_row_bytes + (ulong)h * head_bytes;
    __global uchar* dst_v = v_cache_q8g32 + (ulong)pos * kv_row_bytes + (ulong)h * head_bytes;
    __global half2* dst_k_sm = (__global half2*)(dst_k + head_dim);
    __global half2* dst_v_sm = (__global half2*)(dst_v + head_dim);
    __global float* dbg_k = (debug_k_normed != 0)
        ? (debug_k_normed + (ulong)t * kv_dim + (ulong)h * (ulong)head_dim)
        : 0;

    float sq = 0.0f;
    for (uint d = lid; d < head_dim; d += 64u) {
      const float v = src_k[d];
      if (head_dim <= 256u) k_row[d] = v;
      sq = fma(v, v, sq);
    }
    const float total = wg_reduce_sum_64_sg16(sq, sg_sums);
    const float inv_rms = rsqrt(total / (float)head_dim + eps);

    for (uint j = lid; j < n_pairs; j += 64u) {
      const float kj0 = (head_dim <= 256u) ? k_row[j] : src_k[j];
      const float kj1 = (head_dim <= 256u) ? k_row[j + n_pairs] : src_k[j + n_pairs];
      const float x0 = kj0 * inv_rms * k_norm[j];
      const float x1 = kj1 * inv_rms * k_norm[j + n_pairs];
      if (dbg_k != 0) {
        dbg_k[j] = x0;
        dbg_k[j + n_pairs] = x1;
      }
      float r0, r1;
      rope_neox_pair(x0, x1, j, rotary_dim, pos, rope_theta, &r0, &r1);
      k_row[j] = r0;
      k_row[j + n_pairs] = r1;
    }
    for (uint d = rotary_dim + lid; d < head_dim; d += 64u) {
      const float kd = (head_dim <= 256u) ? k_row[d] : src_k[d];
      const float v = kd * inv_rms * k_norm[d];
      if (dbg_k != 0) dbg_k[d] = v;
      k_row[d] = v;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint g = sg_id; g < num_groups; g += 4u) {
      const uint base = g << 5;
      const float2 kx = (float2)(k_row[base + (lane << 1)], k_row[base + (lane << 1) + 1u]);
      q8g32_store_group_sg16(kx, lane, dst_k + base, dst_k_sm + g);
      const float2 vx = vload2((g << 4) + lane, src_v);
      q8g32_store_group_sg16(vx, lane, dst_v + base, dst_v_sm + g);
    }
  }
}

inline uint q8g32_acc_slot(uint e) {
  const uint k = e >> 5;
  const uint r = e & 31u;
  return 32u * k + 16u * (r & 1u) + (r >> 1);
}

inline void q8g32_store_acc4(__global float* dst, uint c, uint lane, float4 a) {
  const uint e = (c << 6) + (lane << 2);
  dst[q8g32_acc_slot(e + 0u)] = a.x;
  dst[q8g32_acc_slot(e + 1u)] = a.y;
  dst[q8g32_acc_slot(e + 2u)] = a.z;
  dst[q8g32_acc_slot(e + 3u)] = a.w;
}

inline float qk_dot_q8g32_slm(__local const uint* k_row, uint g_half,
                              float4 q0, float4 q1, float4 q2, float4 q3) {
  const uint4 kb = intel_sub_group_block_read4(k_row);
  float part;
  {
    const float2 sm = convert_float2(as_half2(k_row[64u + 0u + g_half]));
    const float4 k = convert_float4(as_uchar4(kb.x));
    const float d = fma(q0.x, k.x, fma(q0.y, k.y, fma(q0.z, k.z, q0.w * k.w)));
    part = fma(sm.x, d, sm.y * ((q0.x + q0.y) + (q0.z + q0.w)));
  }
  {
    const float2 sm = convert_float2(as_half2(k_row[64u + 2u + g_half]));
    const float4 k = convert_float4(as_uchar4(kb.y));
    const float d = fma(q1.x, k.x, fma(q1.y, k.y, fma(q1.z, k.z, q1.w * k.w)));
    part = fma(sm.x, d, fma(sm.y, (q1.x + q1.y) + (q1.z + q1.w), part));
  }
  {
    const float2 sm = convert_float2(as_half2(k_row[64u + 4u + g_half]));
    const float4 k = convert_float4(as_uchar4(kb.z));
    const float d = fma(q2.x, k.x, fma(q2.y, k.y, fma(q2.z, k.z, q2.w * k.w)));
    part = fma(sm.x, d, fma(sm.y, (q2.x + q2.y) + (q2.z + q2.w), part));
  }
  {
    const float2 sm = convert_float2(as_half2(k_row[64u + 6u + g_half]));
    const float4 k = convert_float4(as_uchar4(kb.w));
    const float d = fma(q3.x, k.x, fma(q3.y, k.y, fma(q3.z, k.z, q3.w * k.w)));
    part = fma(sm.x, d, fma(sm.y, (q3.x + q3.y) + (q3.z + q3.w), part));
  }
  return sub_group_reduce_add(part);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_flash_decode_gqa8_split_q8g32_legacy_kernel(__global const float* q,
                                                       __global const uchar* k_cache_q8g32,
                                                       __global const uchar* v_cache_q8g32,
                                                       __global const uchar* visible_mask,
                                                       __global float* split_acc,
                                                       __global float2* split_ml,
                                                       uint pos0,
                                                       uint T,
                                                       uint num_q_heads,
                                                       uint num_kv_heads,
                                                       uint num_splits,
                                                       uint use_mask) {
  const uint gqa_group = num_q_heads / num_kv_heads;
  const uint q_chunks = (gqa_group + 7u) >> 3;

  const uint wg = get_group_id(0);
  const uint t = wg % T;
  const uint tmp1 = wg / T;
  const uint q_chunk = tmp1 % q_chunks;
  const uint tmp2 = tmp1 / q_chunks;
  const uint h_kv = tmp2 % num_kv_heads;
  const uint split_id = tmp2 / num_kv_heads;
  if (split_id >= num_splits) return;

  const uint sg_id = get_sub_group_id();        // 0..7
  const uint lane = get_sub_group_local_id();   // 0..15
  const uint g_half = lane >> 3;                // 0 for lanes 0..7, 1 for lanes 8..15
  const uint q_local = q_chunk * 8u + sg_id;
  const bool q_active = (q_local < gqa_group);
  const uint h = h_kv * gqa_group + q_local;

  const uint seq_stride = pos0 + T;
  const uint visible_seq_len = pos0 + t + 1u;
  const uint total_blocks = (visible_seq_len + 3u) >> 2;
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

  const float q_scale = 0.0625f * 1.4426950408889634f;
  const ulong q_dim = (ulong)num_q_heads * 256ul;
  const ulong kv_dim_u32 = (ulong)num_kv_heads * 72ul;  // 288 B = 72 uints per KV head row
  float4 q0 = (float4)(0.0f), q1 = (float4)(0.0f), q2 = (float4)(0.0f), q3 = (float4)(0.0f);
  if (q_active) {
    __global const float* qh = q + (ulong)t * q_dim + (ulong)h * 256ul;
    q0 = vload4(lane + 0u,  qh) * q_scale;
    q1 = vload4(lane + 16u, qh) * q_scale;
    q2 = vload4(lane + 32u, qh) * q_scale;
    q3 = vload4(lane + 48u, qh) * q_scale;
  }

  float4 a0 = (float4)(0.0f), a1 = (float4)(0.0f), a2 = (float4)(0.0f), a3 = (float4)(0.0f);
  float m_val = -3.402823466e+38f;
  float l_val = 0.0f;

  // 4.5 KiB double-buffered SLM: 4 rows K + 4 rows V (72 uints/row = 64 codes + 8 half2)
  __local uint lK[2][4][72];
  __local uint lV[2][4][72];

  __global const uint* k_base_u = (__global const uint*)k_cache_q8g32 + (ulong)h_kv * 72ul;
  __global const uint* v_base_u = (__global const uint*)v_cache_q8g32 + (ulong)h_kv * 72ul;
  __global const uchar* mask = use_mask ? (visible_mask + (ulong)t * (ulong)seq_stride) : 0;
  const bool mask_u32 = (use_mask != 0u) && (((ulong)mask & 3ul) == 0ul);

  const uint load_row = sg_id & 3u;
  const bool load_v = (sg_id >= 4u);
  __global const uint* my_kv_base = load_v ? v_base_u : k_base_u;

  uint iter = 0u;
  uint blk = blk_start;
  const bool skip_empty_stripes = mask_u32 && (total_blocks > 1024u);
  bool at_stripe_start = true;
  while (blk < total_blocks) {
    if (skip_empty_stripes && at_stripe_start && stripe_end - blk == 8u &&
        ((ulong)blk * 4ul + 32ul) <= (ulong)visible_seq_len) {
      const uint8 w = vload8(0, ((__global const uint*)mask) + blk);
      if ((w.s0 | w.s1 | w.s2 | w.s3 | w.s4 | w.s5 | w.s6 | w.s7) == 0u) {
        blk = stripe_end + stride_skip;
        stripe_end = min(blk + 8u, total_blocks);
        continue;
      }
    }
    at_stripe_start = false;
    const uint cur_blk = blk;
    ++blk;
    if (blk == stripe_end) {
      blk += stride_skip;
      stripe_end = min(blk + 8u, total_blocks);
      at_stripe_start = true;
    }

    const uint p_base = cur_blk << 2;
    const uint blk_len = min(4u, visible_seq_len - p_base);

    uint cnt = 0u;
    uint my_p = 0u;
    if (!use_mask) {
      cnt = blk_len;
      my_p = p_base + load_row;
    } else if (mask_u32 && blk_len == 4u) {
      const uint m4 = ((__global const uint*)mask)[cur_blk];
      if (m4 == 0u) continue;
      if (m4 == 0x01010101u) {
        cnt = 4u;
        my_p = p_base + load_row;
      } else {
        for (uint s = 0u; s < 4u; ++s) {
          if (mask[p_base + s] != 0) {
            if (load_row == cnt) my_p = p_base + s;
            ++cnt;
          }
        }
        if (cnt == 0u) continue;
      }
    } else {
      for (uint s = 0u; s < blk_len; ++s) {
        if (mask[p_base + s] != 0) {
          if (load_row == cnt) my_p = p_base + s;
          ++cnt;
        }
      }
      if (cnt == 0u) continue;
    }

    const uint cbuf = iter & 1u;
    if (load_row < cnt) {
      const ulong row_off = (ulong)my_p * kv_dim_u32;
      const uint4 b0 = intel_sub_group_block_read4(my_kv_base + row_off);
      __local uint* dst = load_v ? lV[cbuf][load_row] : lK[cbuf][load_row];
      intel_sub_group_block_write4(dst, b0);
      if (lane < 8u) {
        dst[64u + lane] = my_kv_base[row_off + 64ul + (ulong)lane];
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (q_active) {
      __attribute__((opencl_unroll_hint(1)))
      for (uint r = 0u; r < cnt; ++r) {
        const float sc = qk_dot_q8g32_slm(lK[cbuf][r], g_half, q0, q1, q2, q3);
        const float m_new = fmax(m_val, sc);
        const float alpha = (l_val > 0.0f) ? native_exp2(m_val - m_new) : 0.0f;
        const float pw = native_exp2(sc - m_new);
        l_val = fma(l_val, alpha, pw);
        m_val = m_new;

        const float4 al4 = (float4)(alpha);
        __local const uint* vr = lV[cbuf][r];
        const uint4 vb = intel_sub_group_block_read4(vr);
        {
          const float2 sm = convert_float2(as_half2(vr[64u + 0u + g_half]));
          a0 = fma((float4)(pw * sm.x), convert_float4(as_uchar4(vb.x)), fma(a0, al4, (float4)(pw * sm.y)));
        }
        {
          const float2 sm = convert_float2(as_half2(vr[64u + 2u + g_half]));
          a1 = fma((float4)(pw * sm.x), convert_float4(as_uchar4(vb.y)), fma(a1, al4, (float4)(pw * sm.y)));
        }
        {
          const float2 sm = convert_float2(as_half2(vr[64u + 4u + g_half]));
          a2 = fma((float4)(pw * sm.x), convert_float4(as_uchar4(vb.z)), fma(a2, al4, (float4)(pw * sm.y)));
        }
        {
          const float2 sm = convert_float2(as_half2(vr[64u + 6u + g_half]));
          a3 = fma((float4)(pw * sm.x), convert_float4(as_uchar4(vb.w)), fma(a3, al4, (float4)(pw * sm.y)));
        }
      }
    }
    ++iter;
  }

  if (q_active) {
    if (lane == 0u) {
      split_ml[ml_idx] = (float2)(m_val, l_val);
    }
    if (l_val > 0.0f) {
      __global float* dst_f = split_acc + ml_idx * 256ul;
      q8g32_store_acc4(dst_f, 0u, lane, a0);
      q8g32_store_acc4(dst_f, 1u, lane, a1);
      q8g32_store_acc4(dst_f, 2u, lane, a2);
      q8g32_store_acc4(dst_f, 3u, lane, a3);
    }
  }
}

// ============================================================================
// v15 Ticket 21: short/mid-context pruned Q8G32 verify split kernel.
//
// Same launch geometry, 12-arg ABI, block/mask iteration, empty-split sentinels and
// q8g32_store_acc4 output layout as qsa_flash_decode_gqa8_split_q8g32_legacy_kernel. The penalty
// at M=2..5 / pos0~2051 was that every one of the 8 Q-head subgroups re-decoded every raw Q8G32
// KV code (4 uchar->float conversions + group scale/min math per quarter) for every query token,
// and ran online softmax per token (2 exp2 + 2 FMA/element/token).
//
// Here the 8 loader subgroups (SGs 0..3 -> K[0..3], SGs 4..7 -> V[0..3]) dequantize each fetched
// KV row ONCE into an 8 KiB single-buffered all-float SLM staging area (4 rows K + 4 rows V, 256
// floats = 1 KiB per row). Each 64-float quarter is stored block4-transposed so
// intel_sub_group_block_read4(row + 64*q) returns lane l's float4 for elements 64q+4l..64q+4l+3
// (identical Q/accumulator epilogue layout to the legacy kernel!). Compute subgroups then read
// ready float4s and use the same 4-token blocked online-softmax path as
// qsa_flash_decode_gqa8_split_kernel (1 rescale + 4 exp2 per block, 1 FMA/V element/token).
// SLM footprint stays 8192 B (same as the fp16 split kernel -> same 8 WGs/Xe-core occupancy).
//
// Numerical note (documented order change): KV group dequantization (scale * code + min) is now
// rounded to FP32 once per row and the K dot / probability-weighted V accumulation consume those
// dequantized floats directly, while the legacy kernel kept the group-factored form
// (scale * sum(q*code) + min * sum(q), pw*scale*code + pw*min) with per-token softmax updates.
// Mathematically identical; FP32 rounding differences are ~1e-6 relative, far below q8g32
// quantization noise. Keep/call qsa_flash_decode_gqa8_split_q8g32_legacy_kernel to A/B.
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_flash_decode_gqa8_split_q8g32_kernel(__global const float* q,
                                                       __global const uchar* k_cache_q8g32,
                                                       __global const uchar* v_cache_q8g32,
                                                       __global const uchar* visible_mask,
                                                       __global float* split_acc,
                                                       __global float2* split_ml,
                                                       uint pos0,
                                                       uint T,
                                                       uint num_q_heads,
                                                       uint num_kv_heads,
                                                       uint num_splits,
                                                       uint use_mask) {
  const uint gqa_group = num_q_heads / num_kv_heads;
  const uint q_chunks = (gqa_group + 7u) >> 3;

  const uint wg = get_group_id(0);
  const uint t = wg % T;
  const uint tmp1 = wg / T;
  const uint q_chunk = tmp1 % q_chunks;
  const uint tmp2 = tmp1 / q_chunks;
  const uint h_kv = tmp2 % num_kv_heads;
  const uint split_id = tmp2 / num_kv_heads;
  if (split_id >= num_splits) return;

  const uint sg_id = get_sub_group_id();        // 0..7
  const uint lane = get_sub_group_local_id();   // 0..15
  const uint g_half = lane >> 3;                // 0 for lanes 0..7, 1 for lanes 8..15
  const uint q_local = q_chunk * 8u + sg_id;
  const bool q_active = (q_local < gqa_group);
  const uint h = h_kv * gqa_group + q_local;

  const uint seq_stride = pos0 + T;
  const uint visible_seq_len = pos0 + t + 1u;
  const uint total_blocks = (visible_seq_len + 3u) >> 2;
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

  const float q_scale = 0.0625f * 1.4426950408889634f;
  const ulong q_dim = (ulong)num_q_heads * 256ul;
  const ulong kv_dim_u32 = (ulong)num_kv_heads * 72ul;  // 288 B = 72 uints per KV head row
  float4 q0 = (float4)(0.0f), q1 = (float4)(0.0f), q2 = (float4)(0.0f), q3 = (float4)(0.0f);
  if (q_active) {
    __global const float* qh = q + (ulong)t * q_dim + (ulong)h * 256ul;
    q0 = vload4(lane + 0u,  qh) * q_scale;
    q1 = vload4(lane + 16u, qh) * q_scale;
    q2 = vload4(lane + 32u, qh) * q_scale;
    q3 = vload4(lane + 48u, qh) * q_scale;
  }

  float4 a0 = (float4)(0.0f), a1 = (float4)(0.0f), a2 = (float4)(0.0f), a3 = (float4)(0.0f);
  float m_val = -3.402823466e+38f;
  float l_val = 0.0f;

  // 8 KiB single-buffered all-float SLM: 4 rows K + 4 rows V, 256 floats (1 KiB) per row.
  __local uint lK[4][256];
  __local uint lV[4][256];

  __global const uint* k_base_u = (__global const uint*)k_cache_q8g32 + (ulong)h_kv * 72ul;
  __global const uint* v_base_u = (__global const uint*)v_cache_q8g32 + (ulong)h_kv * 72ul;
  __global const uchar* mask = use_mask ? (visible_mask + (ulong)t * (ulong)seq_stride) : 0;
  const bool mask_u32 = (use_mask != 0u) && (((ulong)mask & 3ul) == 0ul);

  const uint load_row = sg_id & 3u;
  const bool load_v = (sg_id >= 4u);
  __global const uint* my_kv_base = load_v ? v_base_u : k_base_u;

  uint blk = blk_start;
  const bool skip_empty_stripes = mask_u32 && (total_blocks > 1024u);
  bool at_stripe_start = true;
  while (blk < total_blocks) {
    if (skip_empty_stripes && at_stripe_start && stripe_end - blk == 8u &&
        ((ulong)blk * 4ul + 32ul) <= (ulong)visible_seq_len) {
      const uint8 w = vload8(0, ((__global const uint*)mask) + blk);
      if ((w.s0 | w.s1 | w.s2 | w.s3 | w.s4 | w.s5 | w.s6 | w.s7) == 0u) {
        blk = stripe_end + stride_skip;
        stripe_end = min(blk + 8u, total_blocks);
        continue;
      }
    }
    at_stripe_start = false;
    const uint cur_blk = blk;
    ++blk;
    if (blk == stripe_end) {
      blk += stride_skip;
      stripe_end = min(blk + 8u, total_blocks);
      at_stripe_start = true;
    }

    const uint p_base = cur_blk << 2;
    const uint blk_len = min(4u, visible_seq_len - p_base);

    uint cnt = 0u;
    uint my_p = 0u;
    if (!use_mask) {
      cnt = blk_len;
      my_p = p_base + load_row;
    } else if (mask_u32 && blk_len == 4u) {
      const uint m4 = ((__global const uint*)mask)[cur_blk];
      if (m4 == 0u) continue;
      if (m4 == 0x01010101u) {
        cnt = 4u;
        my_p = p_base + load_row;
      } else {
        for (uint s = 0u; s < 4u; ++s) {
          if (mask[p_base + s] != 0) {
            if (load_row == cnt) my_p = p_base + s;
            ++cnt;
          }
        }
        if (cnt == 0u) continue;
      }
    } else {
      for (uint s = 0u; s < blk_len; ++s) {
        if (mask[p_base + s] != 0) {
          if (load_row == cnt) my_p = p_base + s;
          ++cnt;
        }
      }
      if (cnt == 0u) continue;
    }

    // Load + dequantize one raw KV row per loader subgroup (SGs 0..3 -> K[0..3], SGs 4..7 ->
    // V[0..3]). b0.x..w are quarters 0..3 of this lane's 16 codes; sm[2*q + g_half] is the
    // (scale, min) half2 for the 32-element group holding those 4 codes.
    if (load_row < cnt) {
      const ulong row_off = (ulong)my_p * kv_dim_u32;
      const uint4 b0 = intel_sub_group_block_read4(my_kv_base + row_off);
      __global const uint* sm_src = my_kv_base + row_off + 64ul;
      __local uint* dst = load_v ? lV[load_row] : lK[load_row];
      {
        const float2 sm = convert_float2(as_half2(sm_src[0u + g_half]));
        const float4 kf = fma((float4)(sm.x), convert_float4(as_uchar4(b0.x)), (float4)(sm.y));
        intel_sub_group_block_write4(dst + 0u, as_uint4(kf));
      }
      {
        const float2 sm = convert_float2(as_half2(sm_src[2u + g_half]));
        const float4 kf = fma((float4)(sm.x), convert_float4(as_uchar4(b0.y)), (float4)(sm.y));
        intel_sub_group_block_write4(dst + 64u, as_uint4(kf));
      }
      {
        const float2 sm = convert_float2(as_half2(sm_src[4u + g_half]));
        const float4 kf = fma((float4)(sm.x), convert_float4(as_uchar4(b0.z)), (float4)(sm.y));
        intel_sub_group_block_write4(dst + 128u, as_uint4(kf));
      }
      {
        const float2 sm = convert_float2(as_half2(sm_src[6u + g_half]));
        const float4 kf = fma((float4)(sm.x), convert_float4(as_uchar4(b0.w)), (float4)(sm.y));
        intel_sub_group_block_write4(dst + 192u, as_uint4(kf));
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (q_active) {
#define QSA_Q8G32_DOT_ROW(OUT_SC, KROW)                                                     \
  do {                                                                                      \
    const float4 k0 = as_float4(intel_sub_group_block_read4((KROW) + 0u));                  \
    float d = fma(q0.x, k0.x, fma(q0.y, k0.y, fma(q0.z, k0.z, q0.w * k0.w)));               \
    const float4 k1 = as_float4(intel_sub_group_block_read4((KROW) + 64u));                 \
    d = fma(q1.x, k1.x, fma(q1.y, k1.y, fma(q1.z, k1.z, q1.w * k1.w))) + d;                 \
    const float4 k2 = as_float4(intel_sub_group_block_read4((KROW) + 128u));                \
    d = fma(q2.x, k2.x, fma(q2.y, k2.y, fma(q2.z, k2.z, q2.w * k2.w))) + d;                 \
    const float4 k3 = as_float4(intel_sub_group_block_read4((KROW) + 192u));                \
    d = fma(q3.x, k3.x, fma(q3.y, k3.y, fma(q3.z, k3.z, q3.w * k3.w))) + d;                 \
    (OUT_SC) = sub_group_reduce_add(d);                                                     \
  } while (0)
      if (cnt == 4u) {
        // 4-token blocked FP32 FlashAttention-2 online softmax (mirrors the fp16 split kernel).
        float sc0, sc1, sc2, sc3;
        QSA_Q8G32_DOT_ROW(sc0, lK[0]);
        QSA_Q8G32_DOT_ROW(sc1, lK[1]);
        QSA_Q8G32_DOT_ROW(sc2, lK[2]);
        QSA_Q8G32_DOT_ROW(sc3, lK[3]);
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
          const float4 al4 = (float4)(alpha);
          a0 = a0 * al4;
          a1 = a1 * al4;
          a2 = a2 * al4;
          a3 = a3 * al4;
        } else {
          l_val += psum;
        }
#define QSA_Q8G32_ACC_V_ROW(R, PV)                                                          \
  do {                                                                                      \
    const float4 pw4 = (float4)(PV);                                                        \
    __local const uint* vr = lV[(R)];                                                       \
    a0 = fma(pw4, as_float4(intel_sub_group_block_read4(vr + 0u)), a0);                     \
    a1 = fma(pw4, as_float4(intel_sub_group_block_read4(vr + 64u)), a1);                    \
    a2 = fma(pw4, as_float4(intel_sub_group_block_read4(vr + 128u)), a2);                   \
    a3 = fma(pw4, as_float4(intel_sub_group_block_read4(vr + 192u)), a3);                   \
  } while (0)
        QSA_Q8G32_ACC_V_ROW(0u, p0);
        QSA_Q8G32_ACC_V_ROW(1u, p1);
        QSA_Q8G32_ACC_V_ROW(2u, p2);
        QSA_Q8G32_ACC_V_ROW(3u, p3);
#undef QSA_Q8G32_ACC_V_ROW
      } else {
        for (uint r = 0u; r < cnt; ++r) {
          float sc;
          QSA_Q8G32_DOT_ROW(sc, lK[r]);
          const float m_new = fmax(m_val, sc);
          const float alpha = (l_val > 0.0f) ? native_exp2(m_val - m_new) : 0.0f;
          const float pw = native_exp2(sc - m_new);
          l_val = fma(l_val, alpha, pw);
          m_val = m_new;
          const float4 al4 = (float4)(alpha);
          const float4 pw4 = (float4)(pw);
          __local const uint* vr = lV[r];
          a0 = fma(pw4, as_float4(intel_sub_group_block_read4(vr + 0u)), a0 * al4);
          a1 = fma(pw4, as_float4(intel_sub_group_block_read4(vr + 64u)), a1 * al4);
          a2 = fma(pw4, as_float4(intel_sub_group_block_read4(vr + 128u)), a2 * al4);
          a3 = fma(pw4, as_float4(intel_sub_group_block_read4(vr + 192u)), a3 * al4);
        }
      }
#undef QSA_Q8G32_DOT_ROW
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  if (q_active) {
    if (lane == 0u) {
      split_ml[ml_idx] = (float2)(m_val, l_val);
    }
    if (l_val > 0.0f) {
      __global float* dst_f = split_acc + ml_idx * 256ul;
      q8g32_store_acc4(dst_f, 0u, lane, a0);
      q8g32_store_acc4(dst_f, 1u, lane, a1);
      q8g32_store_acc4(dst_f, 2u, lane, a2);
      q8g32_store_acc4(dst_f, 3u, lane, a3);
    }
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_flash_prefill_gqa_masked_q8g32_kernel(__global const float* q,
                                                        __global const float* gate,
                                                        __global const uchar* k_cache_q8g32,
                                                        __global const uchar* v_cache_q8g32,
                                                        __global const uchar* visible_mask,
                                                        __global float* attn_pregate_out,
                                                        __global float* attn_gated_out,
                                                        uint pos0,
                                                        uint T,
                                                        uint num_q_heads,
                                                        uint num_kv_heads,
                                                        uint head_dim,
                                                        uint use_mask) {
  const uint gqa_group = num_q_heads / num_kv_heads;
  const uint q_chunks = (gqa_group + 7u) >> 3;
  const uint wg = get_group_id(0);
  const uint t = wg % T;
  const uint tmp = wg / T;
  const uint q_chunk = tmp % q_chunks;
  const uint h_kv = tmp / q_chunks;
  if (h_kv >= num_kv_heads) return;
  const uint q_local = q_chunk * 8u + get_sub_group_id();
  if (q_local >= gqa_group) return;
  const uint h = h_kv * gqa_group + q_local;
  const uint lid = get_sub_group_local_id();  // 0..15
  const uint g_half = lid >> 3;
  const uint seq_stride = pos0 + T;
  const uint visible_seq_len = pos0 + t + 1u;
  const float scale = rsqrt((float)head_dim);

  const ulong q_dim = (ulong)num_q_heads * 256ul;
  const ulong kv_row_bytes = (ulong)num_kv_heads * 288ul;
  __global const float* qh = q + (ulong)t * q_dim + (ulong)h * 256ul;
  __global const float* gh = gate + (ulong)t * q_dim + (ulong)h * 256ul;
  __global const uchar* mask = use_mask ? (visible_mask + (ulong)t * (ulong)seq_stride) : 0;

  const float4 q0 = vload4(lid + 0u, qh);
  const float4 q1 = vload4(lid + 16u, qh);
  const float4 q2 = vload4(lid + 32u, qh);
  const float4 q3 = vload4(lid + 48u, qh);
  const float4 qsum = (float4)(q0.x + q0.y + q0.z + q0.w,
                               q1.x + q1.y + q1.z + q1.w,
                               q2.x + q2.y + q2.z + q2.w,
                               q3.x + q3.y + q3.z + q3.w);

  float4 a0 = (float4)(0.0f);
  float4 a1 = (float4)(0.0f);
  float4 a2 = (float4)(0.0f);
  float4 a3 = (float4)(0.0f);
  float m_val = -3.402823466e+38f;
  float l_val = 0.0f;

#define QSA_PREFILL_ATTEND_Q8G32(P)                                                            \
  do {                                                                                         \
    const ulong kv_off = (ulong)(P) * kv_row_bytes + (ulong)h_kv * 288ul;                      \
    __global const uchar* kh = k_cache_q8g32 + kv_off;                                         \
    __global const half2* ksm = (__global const half2*)(kh + 256ul);                           \
    const float2 ksm0 = convert_float2(ksm[0u + g_half]);                                      \
    const float2 ksm1 = convert_float2(ksm[2u + g_half]);                                      \
    const float2 ksm2 = convert_float2(ksm[4u + g_half]);                                      \
    const float2 ksm3 = convert_float2(ksm[6u + g_half]);                                      \
    const float4 k0 = convert_float4(vload4(lid + 0u, kh));                                    \
    const float4 k1 = convert_float4(vload4(lid + 16u, kh));                                   \
    const float4 k2 = convert_float4(vload4(lid + 32u, kh));                                   \
    const float4 k3 = convert_float4(vload4(lid + 48u, kh));                                   \
    const float d0 = fma(q0.x, k0.x, fma(q0.y, k0.y, fma(q0.z, k0.z, q0.w * k0.w)));           \
    const float d1 = fma(q1.x, k1.x, fma(q1.y, k1.y, fma(q1.z, k1.z, q1.w * k1.w)));           \
    const float d2 = fma(q2.x, k2.x, fma(q2.y, k2.y, fma(q2.z, k2.z, q2.w * k2.w)));           \
    const float d3 = fma(q3.x, k3.x, fma(q3.y, k3.y, fma(q3.z, k3.z, q3.w * k3.w)));           \
    float part = fma(ksm0.x, d0, ksm0.y * qsum.x);                                             \
    part = fma(ksm1.x, d1, fma(ksm1.y, qsum.y, part));                                         \
    part = fma(ksm2.x, d2, fma(ksm2.y, qsum.z, part));                                         \
    part = fma(ksm3.x, d3, fma(ksm3.y, qsum.w, part));                                         \
    const float sc = sub_group_reduce_add(part) * scale;                                       \
    const float m_new = fmax(m_val, sc);                                                       \
    const float alpha = (l_val > 0.0f) ? exp(m_val - m_new) : 0.0f;                            \
    const float pw = exp(sc - m_new);                                                          \
    l_val = fma(l_val, alpha, pw);                                                             \
    m_val = m_new;                                                                             \
    __global const uchar* vh = v_cache_q8g32 + kv_off;                                         \
    __global const half2* vsm = (__global const half2*)(vh + 256ul);                           \
    const float2 vsm0 = convert_float2(vsm[0u + g_half]);                                      \
    const float2 vsm1 = convert_float2(vsm[2u + g_half]);                                      \
    const float2 vsm2 = convert_float2(vsm[4u + g_half]);                                      \
    const float2 vsm3 = convert_float2(vsm[6u + g_half]);                                      \
    const float4 v0 = convert_float4(vload4(lid + 0u, vh));                                    \
    const float4 v1 = convert_float4(vload4(lid + 16u, vh));                                   \
    const float4 v2 = convert_float4(vload4(lid + 32u, vh));                                   \
    const float4 v3 = convert_float4(vload4(lid + 48u, vh));                                   \
    const float4 al4 = (float4)(alpha);                                                        \
    a0 = fma((float4)(pw * vsm0.x), v0, fma(a0, al4, (float4)(pw * vsm0.y)));                  \
    a1 = fma((float4)(pw * vsm1.x), v1, fma(a1, al4, (float4)(pw * vsm1.y)));                  \
    a2 = fma((float4)(pw * vsm2.x), v2, fma(a2, al4, (float4)(pw * vsm2.y)));                  \
    a3 = fma((float4)(pw * vsm3.x), v3, fma(a3, al4, (float4)(pw * vsm3.y)));                  \
  } while (0)

  if (!use_mask) {
    for (uint p = 0; p < visible_seq_len; ++p) {
      QSA_PREFILL_ATTEND_Q8G32(p);
    }
  } else {
    for (uint w0 = 0u; w0 < visible_seq_len; w0 += 64u) {
      const uint pl = w0 + (lid << 2);
      uint m = 0u;
      if (pl + 3u < visible_seq_len) {
        m = as_uint(vload4(0, mask + pl));
      } else {
        for (uint s = 0u; s < 4u; ++s) {
          if (pl + s < visible_seq_len && mask[pl + s] != 0) m |= 1u << (s << 3);
        }
      }
      if (!sub_group_any(m != 0u)) continue;
      for (uint l = 0u; l < 16u; ++l) {
        const uint ml = sub_group_broadcast(m, l);
        if (ml == 0u) continue;
        for (uint s = 0u; s < 4u; ++s) {
          if (((ml >> (s << 3)) & 0xFFu) != 0u) {
            QSA_PREFILL_ATTEND_Q8G32(w0 + (l << 2) + s);
          }
        }
      }
    }
  }
#undef QSA_PREFILL_ATTEND_Q8G32

  const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
  const float4 inv4 = (float4)(inv_l);
  const float4 p0 = a0 * inv4, p1 = a1 * inv4, p2 = a2 * inv4, p3 = a3 * inv4;
  __global float* dst_pre = (attn_pregate_out != 0)
      ? (attn_pregate_out + (ulong)t * q_dim + (ulong)h * 256ul)
      : 0;
  __global float* dst_gat = attn_gated_out + (ulong)t * q_dim + (ulong)h * 256ul;
  if (dst_pre != 0) {
    vstore4(p0, lid + 0u, dst_pre);
    vstore4(p1, lid + 16u, dst_pre);
    vstore4(p2, lid + 32u, dst_pre);
    vstore4(p3, lid + 48u, dst_pre);
  }
  const float4 g0 = vload4(lid + 0u, gh);
  const float4 g1 = vload4(lid + 16u, gh);
  const float4 g2 = vload4(lid + 32u, gh);
  const float4 g3 = vload4(lid + 48u, gh);
  vstore4(p0 * (float4)(sigmoid_f(g0.x), sigmoid_f(g0.y), sigmoid_f(g0.z), sigmoid_f(g0.w)), lid + 0u, dst_gat);
  vstore4(p1 * (float4)(sigmoid_f(g1.x), sigmoid_f(g1.y), sigmoid_f(g1.z), sigmoid_f(g1.w)), lid + 16u, dst_gat);
  vstore4(p2 * (float4)(sigmoid_f(g2.x), sigmoid_f(g2.y), sigmoid_f(g2.z), sigmoid_f(g2.w)), lid + 32u, dst_gat);
  vstore4(p3 * (float4)(sigmoid_f(g3.x), sigmoid_f(g3.y), sigmoid_f(g3.z), sigmoid_f(g3.w)), lid + 48u, dst_gat);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_flash_decode_sg16_q8g32_kernel(__global const float* q,
                                                 __global const float* gate,
                                                 __global const uchar* k_cache_q8g32,
                                                 __global const uchar* v_cache_q8g32,
                                                 __global const uchar* visible_mask,
                                                 __global float* attn_pregate_out,
                                                 __global float* attn_gated_out,
                                                 uint pos0,
                                                 uint T,
                                                 uint num_q_heads,
                                                 uint num_kv_heads,
                                                 uint head_dim,
                                                 uint use_mask) {
  const uint wg = get_group_id(0);
  const uint t = wg / num_q_heads;
  const uint h = wg % num_q_heads;
  if (t >= T) return;

  const uint lid = get_sub_group_local_id();  // 0..15
  const uint gqa_group = num_q_heads / num_kv_heads;
  const uint h_kv = h / gqa_group;
  const uint seq_stride = pos0 + T;
  const uint visible_seq_len = pos0 + t + 1u;
  const float scale = rsqrt((float)head_dim);
  const uint num_groups = head_dim >> 5;  // <= 8 (head_dim <= 256)

  const ulong q_dim = (ulong)num_q_heads * (ulong)head_dim;
  const ulong head_bytes = (ulong)head_dim + (ulong)num_groups * 4ul;
  const ulong kv_row_bytes = (ulong)num_kv_heads * head_bytes;
  __global const float* qh = q + (ulong)t * q_dim + (ulong)h * (ulong)head_dim;
  __global const float* gh = gate + (ulong)t * q_dim + (ulong)h * (ulong)head_dim;
  __global const uchar* mask = use_mask ? (visible_mask + (ulong)t * (ulong)seq_stride) : 0;

  float2 q_reg[8];
  float2 acc[8];
  for (uint g = 0u; g < num_groups; ++g) {
    q_reg[g] = vload2((g << 4) + lid, qh);
    acc[g] = (float2)(0.0f);
  }
  float m_val = -3.402823466e+38f;
  float l_val = 0.0f;

  for (uint p = 0u; p < visible_seq_len; ++p) {
    if (use_mask && mask[p] == 0) continue;
    const ulong kv_off = (ulong)p * kv_row_bytes + (ulong)h_kv * head_bytes;
    __global const uchar* kh = k_cache_q8g32 + kv_off;
    __global const half2* ksm = (__global const half2*)(kh + head_dim);
    float part = 0.0f;
    for (uint g = 0u; g < num_groups; ++g) {
      const float2 sm = convert_float2(ksm[g]);
      const float2 kv = fma(convert_float2(vload2((g << 4) + lid, kh)), (float2)(sm.x), (float2)(sm.y));
      part = fma(q_reg[g].x, kv.x, fma(q_reg[g].y, kv.y, part));
    }
    const float sc = sub_group_reduce_add(part) * scale;
    const float m_new = fmax(m_val, sc);
    const float alpha = (l_val > 0.0f) ? exp(m_val - m_new) : 0.0f;
    const float pw = exp(sc - m_new);
    l_val = fma(l_val, alpha, pw);
    m_val = m_new;

    __global const uchar* vh = v_cache_q8g32 + kv_off;
    __global const half2* vsm = (__global const half2*)(vh + head_dim);
    for (uint g = 0u; g < num_groups; ++g) {
      const float2 sm = convert_float2(vsm[g]);
      const float2 vv = fma(convert_float2(vload2((g << 4) + lid, vh)), (float2)(sm.x), (float2)(sm.y));
      acc[g] = fma((float2)(pw), vv, acc[g] * (float2)(alpha));
    }
  }

  const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
  __global float* dst_pre = (attn_pregate_out != 0)
      ? (attn_pregate_out + (ulong)t * q_dim + (ulong)h * (ulong)head_dim)
      : 0;
  __global float* dst_gat = attn_gated_out + (ulong)t * q_dim + (ulong)h * (ulong)head_dim;
  #pragma unroll
  for (uint g = 0u; g < 8u; ++g) {
    if (g < num_groups) {
      const float2 pre = acc[g] * (float2)(inv_l);
      const uint idx2 = (g << 4) + lid;
      if (dst_pre != 0) vstore2(pre, idx2, dst_pre);
      const float2 gv = vload2(idx2, gh);
      vstore2((float2)(pre.x * sigmoid_f(gv.x), pre.y * sigmoid_f(gv.y)), idx2, dst_gat);
    }
  }
}

// ============================================================================
// 6. T39 Direct O(T * 2048) Group-Centric Compact Block-List QSA Prefill
//    (FP16 & Q8g32, plus generic SG16 fallbacks; grf=128, 0 spills, 0 mask scan!)
// ============================================================================

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_flash_prefill_gqa_compact_kernel(__global const float* q,
                                                   __global const float* gate,
                                                   __global const half* k_cache_fp16,
                                                   __global const half* v_cache_fp16,
                                                   __global const uint* selected_blocks,
                                                   __global const uint* selected_counts,
                                                   __global float* attn_pregate_out,
                                                   __global float* attn_gated_out,
                                                   uint pos0,
                                                   uint T,
                                                   uint num_q_heads,
                                                   uint num_kv_heads,
                                                   uint head_dim,
                                                   uint kpool,
                                                   uint max_blocks,
                                                   uint use_compact) {
  const uint gqa_group = num_q_heads / num_kv_heads;
  const uint q_chunks = (gqa_group + 7u) >> 3;
  const uint wg = get_group_id(0);
  const uint t = wg % T;
  const uint tmp = wg / T;
  const uint q_chunk = tmp % q_chunks;
  const uint h_kv = tmp / q_chunks;
  if (h_kv >= num_kv_heads) return;

  __local uint slm_kv_u32[8][128];  // 4 KiB 4B-aligned SLM: rows 0..3 = K, rows 4..7 = V

  const uint sg_id = get_sub_group_id();        // 0..7
  const uint lid = get_sub_group_local_id();    // 0..15
  const uint q_local = q_chunk * 8u + sg_id;
  const bool valid_h = (q_local < gqa_group);
  const uint h_eff = valid_h ? (h_kv * gqa_group + q_local) : (h_kv * gqa_group);
  const uint visible_seq_len = pos0 + t + 1u;
  const uint n_pool = visible_seq_len / kpool;
  const float scale = rsqrt((float)head_dim);

  const ulong q_dim = (ulong)num_q_heads * 256ul;
  const ulong kv_dim = (ulong)num_kv_heads * 256ul;
  __global const float* qh = q + (ulong)t * q_dim + (ulong)h_eff * 256ul;
  __global const float* gh = gate + (ulong)t * q_dim + (ulong)h_eff * 256ul;

  const float4 q0 = vload4(lid + 0u, qh);
  const float4 q1 = vload4(lid + 16u, qh);
  const float4 q2 = vload4(lid + 32u, qh);
  const float4 q3 = vload4(lid + 48u, qh);

  float4 a0 = (float4)(0.0f);
  float4 a1 = (float4)(0.0f);
  float4 a2 = (float4)(0.0f);
  float4 a3 = (float4)(0.0f);
  float m_val = -3.402823466e+38f;
  float l_val = 0.0f;

#define QSA_COMPACT_ATTEND_PTR_FP16(KH_PTR, VH_PTR)                                            \
  do {                                                                                         \
    float part = 0.0f;                                                                         \
    {                                                                                          \
      const float4 k0 = convert_float4(vload4(lid + 0u, (KH_PTR)));                            \
      part = fma(q0.x, k0.x, fma(q0.y, k0.y, fma(q0.z, k0.z, fma(q0.w, k0.w, part))));         \
    }                                                                                          \
    {                                                                                          \
      const float4 k1 = convert_float4(vload4(lid + 16u, (KH_PTR)));                           \
      part = fma(q1.x, k1.x, fma(q1.y, k1.y, fma(q1.z, k1.z, fma(q1.w, k1.w, part))));         \
    }                                                                                          \
    {                                                                                          \
      const float4 k2 = convert_float4(vload4(lid + 32u, (KH_PTR)));                           \
      part = fma(q2.x, k2.x, fma(q2.y, k2.y, fma(q2.z, k2.z, fma(q2.w, k2.w, part))));         \
    }                                                                                          \
    {                                                                                          \
      const float4 k3 = convert_float4(vload4(lid + 48u, (KH_PTR)));                           \
      part = fma(q3.x, k3.x, fma(q3.y, k3.y, fma(q3.z, k3.z, fma(q3.w, k3.w, part))));         \
    }                                                                                          \
    const float sc = sub_group_reduce_add(part) * scale;                                       \
    const float m_new = fmax(m_val, sc);                                                       \
    const float alpha = (l_val > 0.0f) ? exp(m_val - m_new) : 0.0f;                            \
    const float pw = exp(sc - m_new);                                                          \
    l_val = fma(l_val, alpha, pw);                                                             \
    m_val = m_new;                                                                             \
    const float4 al4 = (float4)(alpha);                                                        \
    const float4 pw4 = (float4)(pw);                                                           \
    { const float4 v0 = convert_float4(vload4(lid + 0u, (VH_PTR)));  a0 = fma(pw4, v0, a0 * al4); } \
    { const float4 v1 = convert_float4(vload4(lid + 16u, (VH_PTR))); a1 = fma(pw4, v1, a1 * al4); } \
    { const float4 v2 = convert_float4(vload4(lid + 32u, (VH_PTR))); a2 = fma(pw4, v2, a2 * al4); } \
    { const float4 v3 = convert_float4(vload4(lid + 48u, (VH_PTR))); a3 = fma(pw4, v3, a3 * al4); } \
  } while (0)

#define QSA_COMPACT_STAGE_AND_ATTEND_4_FP16(BASE_P)                                            \
  do {                                                                                         \
    const uint _r_ld = sg_id & 3u;                                                             \
    const uint _p_ld = (BASE_P) + _r_ld;                                                       \
    __global const uint* _src_u = (sg_id < 4u)                                                 \
        ? (__global const uint*)(k_cache_fp16 + (ulong)_p_ld * kv_dim + (ulong)h_kv * 256ul)   \
        : (__global const uint*)(v_cache_fp16 + (ulong)_p_ld * kv_dim + (ulong)h_kv * 256ul);  \
    __local uint* _dst_u = &slm_kv_u32[sg_id][0];                                              \
    __attribute__((opencl_unroll_hint(1)))                                                     \
    for (uint _c = 0u; _c < 8u; ++_c) {                                                        \
      _dst_u[_c * 16u + lid] = _src_u[_c * 16u + lid];                                         \
    }                                                                                          \
    barrier(CLK_LOCAL_MEM_FENCE);                                                              \
    __attribute__((opencl_unroll_hint(1)))                                                     \
    for (uint _r = 0u; _r < 4u; ++_r) {                                                        \
      QSA_COMPACT_ATTEND_PTR_FP16((__local const half*)&slm_kv_u32[_r][0],                     \
                                  (__local const half*)&slm_kv_u32[_r + 4u][0]);               \
    }                                                                                          \
    barrier(CLK_LOCAL_MEM_FENCE);                                                              \
  } while (0)

  __global const uint* sel_row =
      use_compact ? (selected_blocks + (ulong)t * (ulong)max_blocks) : (__global const uint*)0;
  const uint cnt =
      use_compact ? min(selected_counts[t], min(n_pool, max_blocks)) : (visible_seq_len / kpool);

  if (!use_compact || kpool == 4u) {
    const uint blk_iters = (!use_compact) ? (visible_seq_len >> 2) : cnt;
    __attribute__((opencl_unroll_hint(1)))
    for (uint i = 0u; i < blk_iters; ++i) {
      const uint b = (!use_compact) ? i : sel_row[i];
      if (!use_compact || b < n_pool) {
        QSA_COMPACT_STAGE_AND_ATTEND_4_FP16(b * 4u);
      }
    }
  }

  const uint tail_base = (!use_compact) ? ((visible_seq_len >> 2) * 4u) : (n_pool * kpool);
  const uint tail_cnt = visible_seq_len - tail_base;
  const uint fallback_blk_toks = (use_compact && kpool != 4u) ? (cnt * kpool) : 0u;
  const uint direct_steps = fallback_blk_toks + tail_cnt;
  __attribute__((opencl_unroll_hint(1)))
  for (uint s = 0u; s < direct_steps; ++s) {
    uint p = 0u;
    bool ok = true;
    if (s < fallback_blk_toks) {
      const uint b = sel_row[s / kpool];
      ok = (b < n_pool);
      p = b * kpool + (s % kpool);
    } else {
      p = tail_base + (s - fallback_blk_toks);
    }
    if (ok) {
      __global const half* kh = k_cache_fp16 + (ulong)p * kv_dim + (ulong)h_kv * 256ul;
      __global const half* vh = v_cache_fp16 + (ulong)p * kv_dim + (ulong)h_kv * 256ul;
      QSA_COMPACT_ATTEND_PTR_FP16(kh, vh);
    }
  }

#undef QSA_COMPACT_STAGE_AND_ATTEND_4_FP16
#undef QSA_COMPACT_ATTEND_PTR_FP16

  if (!valid_h) return;

  const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
  const float4 inv4 = (float4)(inv_l);
  const float4 p0 = a0 * inv4, p1 = a1 * inv4, p2 = a2 * inv4, p3 = a3 * inv4;
  __global float* dst_pre = (attn_pregate_out != 0)
      ? (attn_pregate_out + (ulong)t * q_dim + (ulong)h_eff * 256ul)
      : 0;
  __global float* dst_gat = attn_gated_out + (ulong)t * q_dim + (ulong)h_eff * 256ul;
  if (dst_pre != 0) {
    vstore4(p0, lid + 0u, dst_pre);
    vstore4(p1, lid + 16u, dst_pre);
    vstore4(p2, lid + 32u, dst_pre);
    vstore4(p3, lid + 48u, dst_pre);
  }
  const float4 g0 = vload4(lid + 0u, gh);
  const float4 g1 = vload4(lid + 16u, gh);
  const float4 g2 = vload4(lid + 32u, gh);
  const float4 g3 = vload4(lid + 48u, gh);
  vstore4(p0 * (float4)(sigmoid_f(g0.x), sigmoid_f(g0.y), sigmoid_f(g0.z), sigmoid_f(g0.w)), lid + 0u, dst_gat);
  vstore4(p1 * (float4)(sigmoid_f(g1.x), sigmoid_f(g1.y), sigmoid_f(g1.z), sigmoid_f(g1.w)), lid + 16u, dst_gat);
  vstore4(p2 * (float4)(sigmoid_f(g2.x), sigmoid_f(g2.y), sigmoid_f(g2.z), sigmoid_f(g2.w)), lid + 32u, dst_gat);
  vstore4(p3 * (float4)(sigmoid_f(g3.x), sigmoid_f(g3.y), sigmoid_f(g3.z), sigmoid_f(g3.w)), lid + 48u, dst_gat);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_flash_compact_sg16_kernel(__global const float* q,
                                            __global const float* gate,
                                            __global const half* k_cache_fp16,
                                            __global const half* v_cache_fp16,
                                            __global const uint* selected_blocks,
                                            __global const uint* selected_counts,
                                            __global float* attn_pregate_out,
                                            __global float* attn_gated_out,
                                            uint pos0,
                                            uint T,
                                            uint num_q_heads,
                                            uint num_kv_heads,
                                            uint head_dim,
                                            uint kpool,
                                            uint max_blocks,
                                            uint use_compact) {
  const uint wg = get_group_id(0);
  const uint t = wg / num_q_heads;
  const uint h = wg % num_q_heads;
  if (t >= T) return;

  const uint lid = get_sub_group_local_id();  // 0..15
  const uint gqa_group = num_q_heads / num_kv_heads;
  const uint h_kv = h / gqa_group;
  const uint visible_seq_len = pos0 + t + 1u;
  const uint n_pool = visible_seq_len / kpool;
  const float scale = rsqrt((float)head_dim);

  const ulong q_dim = (ulong)num_q_heads * (ulong)head_dim;
  const ulong kv_dim = (ulong)num_kv_heads * (ulong)head_dim;
  __global const float* qh = q + (ulong)t * q_dim + (ulong)h * (ulong)head_dim;
  __global const float* gh = gate + (ulong)t * q_dim + (ulong)h * (ulong)head_dim;

  __global const uint* sel_row =
      use_compact ? (selected_blocks + (ulong)t * (ulong)max_blocks) : (__global const uint*)0;
  const uint cnt = use_compact ? min(selected_counts[t], min(n_pool, max_blocks)) : 0u;
  const uint tail_start = n_pool * kpool;
  const uint blk_toks = cnt * kpool;
  const uint total_steps =
      (!use_compact) ? visible_seq_len : (blk_toks + (visible_seq_len - tail_start));

  if (head_dim == 256u) {
    const float4 q0 = vload4(lid + 0u, qh);
    const float4 q1 = vload4(lid + 16u, qh);
    const float4 q2 = vload4(lid + 32u, qh);
    const float4 q3 = vload4(lid + 48u, qh);
    float4 a0 = (float4)(0.0f), a1 = (float4)(0.0f), a2 = (float4)(0.0f), a3 = (float4)(0.0f);
    float m_val = -3.402823466e+38f, l_val = 0.0f;

    __attribute__((opencl_unroll_hint(1)))
    for (uint step = 0u; step < total_steps; ++step) {
      uint p = step;
      if (use_compact) {
        if (step < blk_toks) {
          const uint b = sel_row[step / kpool];
          if (b >= n_pool) continue;
          p = b * kpool + (step % kpool);
        } else {
          p = tail_start + (step - blk_toks);
        }
      }
      __global const half* kh = k_cache_fp16 + (ulong)p * kv_dim + (ulong)h_kv * 256ul;
      __global const half* vh = v_cache_fp16 + (ulong)p * kv_dim + (ulong)h_kv * 256ul;
      const float4 k0 = convert_float4(vload4(lid + 0u, kh));
      const float4 k1 = convert_float4(vload4(lid + 16u, kh));
      const float4 k2 = convert_float4(vload4(lid + 32u, kh));
      const float4 k3 = convert_float4(vload4(lid + 48u, kh));
      float part = 0.0f;
      part = fma(q0.x, k0.x, fma(q0.y, k0.y, fma(q0.z, k0.z, fma(q0.w, k0.w, part))));
      part = fma(q1.x, k1.x, fma(q1.y, k1.y, fma(q1.z, k1.z, fma(q1.w, k1.w, part))));
      part = fma(q2.x, k2.x, fma(q2.y, k2.y, fma(q2.z, k2.z, fma(q2.w, k2.w, part))));
      part = fma(q3.x, k3.x, fma(q3.y, k3.y, fma(q3.z, k3.z, fma(q3.w, k3.w, part))));
      const float sc = sub_group_reduce_add(part) * scale;
      const float m_new = fmax(m_val, sc);
      const float alpha = (l_val > 0.0f) ? exp(m_val - m_new) : 0.0f;
      const float pw = exp(sc - m_new);
      l_val = fma(l_val, alpha, pw);
      m_val = m_new;
      const float4 v0 = convert_float4(vload4(lid + 0u, vh));
      const float4 v1 = convert_float4(vload4(lid + 16u, vh));
      const float4 v2 = convert_float4(vload4(lid + 32u, vh));
      const float4 v3 = convert_float4(vload4(lid + 48u, vh));
      const float4 al4 = (float4)(alpha), pw4 = (float4)(pw);
      a0 = fma(pw4, v0, a0 * al4);
      a1 = fma(pw4, v1, a1 * al4);
      a2 = fma(pw4, v2, a2 * al4);
      a3 = fma(pw4, v3, a3 * al4);
    }

    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    const float4 inv4 = (float4)(inv_l);
    const float4 p0 = a0 * inv4, p1 = a1 * inv4, p2 = a2 * inv4, p3 = a3 * inv4;
    __global float* dst_pre =
        (attn_pregate_out != 0) ? (attn_pregate_out + (ulong)t * q_dim + (ulong)h * 256ul) : 0;
    __global float* dst_gat = attn_gated_out + (ulong)t * q_dim + (ulong)h * 256ul;
    if (dst_pre != 0) {
      vstore4(p0, lid + 0u, dst_pre);
      vstore4(p1, lid + 16u, dst_pre);
      vstore4(p2, lid + 32u, dst_pre);
      vstore4(p3, lid + 48u, dst_pre);
    }
    const float4 g0 = vload4(lid + 0u, gh), g1 = vload4(lid + 16u, gh);
    const float4 g2 = vload4(lid + 32u, gh), g3 = vload4(lid + 48u, gh);
    vstore4(p0 * (float4)(sigmoid_f(g0.x), sigmoid_f(g0.y), sigmoid_f(g0.z), sigmoid_f(g0.w)), lid + 0u, dst_gat);
    vstore4(p1 * (float4)(sigmoid_f(g1.x), sigmoid_f(g1.y), sigmoid_f(g1.z), sigmoid_f(g1.w)), lid + 16u, dst_gat);
    vstore4(p2 * (float4)(sigmoid_f(g2.x), sigmoid_f(g2.y), sigmoid_f(g2.z), sigmoid_f(g2.w)), lid + 32u, dst_gat);
    vstore4(p3 * (float4)(sigmoid_f(g3.x), sigmoid_f(g3.y), sigmoid_f(g3.z), sigmoid_f(g3.w)), lid + 48u, dst_gat);
    return;
  }

  // Generic head_dim <= 256 fallback (matches qsa_flash_decode_sg16_kernel 0-spill loop!)
  float qreg[16];
  float acc[16];
  for (uint ii = 0u; ii < 16u; ++ii) {
    const uint d = ii * 16u + lid;
    qreg[ii] = (d < head_dim) ? qh[d] : 0.0f;
    acc[ii] = 0.0f;
  }
  float m_val = -3.402823466e+38f, l_val = 0.0f;

  __attribute__((opencl_unroll_hint(1)))
  for (uint step = 0u; step < total_steps; ++step) {
    uint p = step;
    if (use_compact) {
      if (step < blk_toks) {
        const uint b = sel_row[step / kpool];
        if (b >= n_pool) continue;
        p = b * kpool + (step % kpool);
      } else {
        p = tail_start + (step - blk_toks);
      }
    }
    __global const half* kh = k_cache_fp16 + (ulong)p * kv_dim + (ulong)h_kv * head_dim;
    __global const half* vh = v_cache_fp16 + (ulong)p * kv_dim + (ulong)h_kv * head_dim;
    float part = 0.0f;
    for (uint ii = 0u; ii < 16u; ++ii) {
      const uint d = ii * 16u + lid;
      if (d < head_dim) part = fma(qreg[ii], (float)kh[d], part);
    }
    const float sc = sub_group_reduce_add(part) * scale;
    const float m_new = fmax(m_val, sc);
    const float alpha = (l_val > 0.0f) ? exp(m_val - m_new) : 0.0f;
    const float pw = exp(sc - m_new);
    l_val = fma(l_val, alpha, pw);
    m_val = m_new;
    for (uint ii = 0u; ii < 16u; ++ii) {
      const uint d = ii * 16u + lid;
      if (d < head_dim) acc[ii] = fma(pw, (float)vh[d], acc[ii] * alpha);
    }
  }

  const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
  __global float* dst_pre =
      (attn_pregate_out != 0) ? (attn_pregate_out + (ulong)t * q_dim + (ulong)h * head_dim) : 0;
  __global float* dst_gat = attn_gated_out + (ulong)t * q_dim + (ulong)h * head_dim;
  for (uint ii = 0u; ii < 16u; ++ii) {
    const uint d = ii * 16u + lid;
    if (d < head_dim) {
      const float pre = acc[ii] * inv_l;
      if (dst_pre != 0) dst_pre[d] = pre;
      dst_gat[d] = pre * sigmoid_f(gh[d]);
    }
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_flash_prefill_gqa_compact_q8g32_kernel(__global const float* q,
                                                         __global const float* gate,
                                                         __global const uchar* k_cache_q8g32,
                                                         __global const uchar* v_cache_q8g32,
                                                         __global const uint* selected_blocks,
                                                         __global const uint* selected_counts,
                                                         __global float* attn_pregate_out,
                                                         __global float* attn_gated_out,
                                                         uint pos0,
                                                         uint T,
                                                         uint num_q_heads,
                                                         uint num_kv_heads,
                                                         uint head_dim,
                                                         uint kpool,
                                                         uint max_blocks,
                                                         uint use_compact) {
  const uint gqa_group = num_q_heads / num_kv_heads;
  const uint q_chunks = (gqa_group + 7u) >> 3;
  const uint wg = get_group_id(0);
  const uint t = wg % T;
  const uint tmp = wg / T;
  const uint q_chunk = tmp % q_chunks;
  const uint h_kv = tmp / q_chunks;
  if (h_kv >= num_kv_heads) return;

  __local uint slm_kv_q8_u32[8][72];  // 2.25 KiB 4B-aligned SLM: rows 0..3 = K, rows 4..7 = V

  const uint sg_id = get_sub_group_id();        // 0..7
  const uint lid = get_sub_group_local_id();    // 0..15
  const uint g_half = lid >> 3;
  const uint q_local = q_chunk * 8u + sg_id;
  const bool valid_h = (q_local < gqa_group);
  const uint h_eff = valid_h ? (h_kv * gqa_group + q_local) : (h_kv * gqa_group);
  const uint visible_seq_len = pos0 + t + 1u;
  const uint n_pool = visible_seq_len / kpool;
  const float scale = rsqrt((float)head_dim);

  const ulong q_dim = (ulong)num_q_heads * 256ul;
  const ulong kv_row_bytes = (ulong)num_kv_heads * 288ul;
  __global const float* qh = q + (ulong)t * q_dim + (ulong)h_eff * 256ul;
  __global const float* gh = gate + (ulong)t * q_dim + (ulong)h_eff * 256ul;

  const float4 q0 = vload4(lid + 0u, qh);
  const float4 q1 = vload4(lid + 16u, qh);
  const float4 q2 = vload4(lid + 32u, qh);
  const float4 q3 = vload4(lid + 48u, qh);

  float4 a0 = (float4)(0.0f);
  float4 a1 = (float4)(0.0f);
  float4 a2 = (float4)(0.0f);
  float4 a3 = (float4)(0.0f);
  float m_val = -3.402823466e+38f;
  float l_val = 0.0f;

  // Scoped sequential temporaries (zero persistent qsum -> <= 48 GRFs, 0 spills at grf=128)
#define QSA_COMPACT_ATTEND_PTR_Q8G32(KH_PTR, VH_PTR, ADDR_SPACE)                               \
  do {                                                                                         \
    ADDR_SPACE const uchar* _kh = (KH_PTR);                                                    \
    ADDR_SPACE const half2* _ksm = (ADDR_SPACE const half2*)(_kh + 256ul);                     \
    float _part = 0.0f;                                                                        \
    {                                                                                          \
      const float2 _sm = convert_float2(_ksm[0u + g_half]);                                    \
      const float4 _k = convert_float4(vload4(lid + 0u, _kh));                                 \
      const float _d = fma(q0.x, _k.x, fma(q0.y, _k.y, fma(q0.z, _k.z, q0.w * _k.w)));         \
      _part = fma(_sm.x, _d, _sm.y * (((q0.x + q0.y) + q0.z) + q0.w));                         \
    }                                                                                          \
    {                                                                                          \
      const float2 _sm = convert_float2(_ksm[2u + g_half]);                                    \
      const float4 _k = convert_float4(vload4(lid + 16u, _kh));                                \
      const float _d = fma(q1.x, _k.x, fma(q1.y, _k.y, fma(q1.z, _k.z, q1.w * _k.w)));         \
      _part = fma(_sm.x, _d, fma(_sm.y, (((q1.x + q1.y) + q1.z) + q1.w), _part));              \
    }                                                                                          \
    {                                                                                          \
      const float2 _sm = convert_float2(_ksm[4u + g_half]);                                    \
      const float4 _k = convert_float4(vload4(lid + 32u, _kh));                                \
      const float _d = fma(q2.x, _k.x, fma(q2.y, _k.y, fma(q2.z, _k.z, q2.w * _k.w)));         \
      _part = fma(_sm.x, _d, fma(_sm.y, (((q2.x + q2.y) + q2.z) + q2.w), _part));              \
    }                                                                                          \
    {                                                                                          \
      const float2 _sm = convert_float2(_ksm[6u + g_half]);                                    \
      const float4 _k = convert_float4(vload4(lid + 48u, _kh));                                \
      const float _d = fma(q3.x, _k.x, fma(q3.y, _k.y, fma(q3.z, _k.z, q3.w * _k.w)));         \
      _part = fma(_sm.x, _d, fma(_sm.y, (((q3.x + q3.y) + q3.z) + q3.w), _part));              \
    }                                                                                          \
    const float _sc = sub_group_reduce_add(_part) * scale;                                     \
    const float _m_new = fmax(m_val, _sc);                                                     \
    const float _alpha = (l_val > 0.0f) ? exp(m_val - _m_new) : 0.0f;                          \
    const float _pw = exp(_sc - _m_new);                                                       \
    l_val = fma(l_val, _alpha, _pw);                                                           \
    m_val = _m_new;                                                                            \
    ADDR_SPACE const uchar* _vh = (VH_PTR);                                                    \
    ADDR_SPACE const half2* _vsm = (ADDR_SPACE const half2*)(_vh + 256ul);                     \
    const float4 _al4 = (float4)(_alpha);                                                      \
    {                                                                                          \
      const float2 _sm = convert_float2(_vsm[0u + g_half]);                                    \
      const float4 _v = convert_float4(vload4(lid + 0u, _vh));                                 \
      a0 = fma((float4)(_pw * _sm.x), _v, fma(a0, _al4, (float4)(_pw * _sm.y)));               \
    }                                                                                          \
    {                                                                                          \
      const float2 _sm = convert_float2(_vsm[2u + g_half]);                                    \
      const float4 _v = convert_float4(vload4(lid + 16u, _vh));                                \
      a1 = fma((float4)(_pw * _sm.x), _v, fma(a1, _al4, (float4)(_pw * _sm.y)));               \
    }                                                                                          \
    {                                                                                          \
      const float2 _sm = convert_float2(_vsm[4u + g_half]);                                    \
      const float4 _v = convert_float4(vload4(lid + 32u, _vh));                                \
      a2 = fma((float4)(_pw * _sm.x), _v, fma(a2, _al4, (float4)(_pw * _sm.y)));               \
    }                                                                                          \
    {                                                                                          \
      const float2 _sm = convert_float2(_vsm[6u + g_half]);                                    \
      const float4 _v = convert_float4(vload4(lid + 48u, _vh));                                \
      a3 = fma((float4)(_pw * _sm.x), _v, fma(a3, _al4, (float4)(_pw * _sm.y)));               \
    }                                                                                          \
  } while (0)

#define QSA_COMPACT_STAGE_AND_ATTEND_4_Q8G32(BASE_P)                                           \
  do {                                                                                         \
    const uint _r_ld = sg_id & 3u;                                                             \
    const uint _p_ld = (BASE_P) + _r_ld;                                                       \
    const ulong _off_ld = (ulong)_p_ld * kv_row_bytes + (ulong)h_kv * 288ul;                   \
    __global const uint* _src_u = (sg_id < 4u)                                                 \
        ? (__global const uint*)(k_cache_q8g32 + _off_ld)                                      \
        : (__global const uint*)(v_cache_q8g32 + _off_ld);                                     \
    __local uint* _dst_u = &slm_kv_q8_u32[sg_id][0];                                           \
    for (uint _c = 0u; _c < 4u; ++_c) {                                                        \
      _dst_u[_c * 16u + lid] = _src_u[_c * 16u + lid];                                         \
    }                                                                                          \
    if (lid < 8u) {                                                                            \
      _dst_u[64u + lid] = _src_u[64u + lid];                                                   \
    }                                                                                          \
    barrier(CLK_LOCAL_MEM_FENCE);                                                              \
    __attribute__((opencl_unroll_hint(1)))                                                     \
    for (uint _r = 0u; _r < 4u; ++_r) {                                                        \
      QSA_COMPACT_ATTEND_PTR_Q8G32((__local const uchar*)&slm_kv_q8_u32[_r][0],                \
                                   (__local const uchar*)&slm_kv_q8_u32[_r + 4u][0], __local); \
    }                                                                                          \
    barrier(CLK_LOCAL_MEM_FENCE);                                                              \
  } while (0)

  if (!use_compact) {
    const uint n4 = visible_seq_len >> 2;
    for (uint b = 0u; b < n4; ++b) {
      QSA_COMPACT_STAGE_AND_ATTEND_4_Q8G32(b * 4u);
    }
    for (uint p = n4 * 4u; p < visible_seq_len; ++p) {
      const ulong kv_off = (ulong)p * kv_row_bytes + (ulong)h_kv * 288ul;
      QSA_COMPACT_ATTEND_PTR_Q8G32(k_cache_q8g32 + kv_off, v_cache_q8g32 + kv_off, __global);
    }
  } else {
    __global const uint* sel_row = selected_blocks + (ulong)t * (ulong)max_blocks;
    const uint raw_cnt = selected_counts[t];
    const uint cnt = min(raw_cnt, min(n_pool, max_blocks));
    if (kpool == 4u) {
      for (uint i = 0u; i < cnt; ++i) {
        const uint b = sel_row[i];
        if (b < n_pool) {
          QSA_COMPACT_STAGE_AND_ATTEND_4_Q8G32(b * 4u);
        }
      }
    } else {
      for (uint i = 0u; i < cnt; ++i) {
        const uint b = sel_row[i];
        if (b < n_pool) {
          for (uint r = 0u; r < kpool; ++r) {
            const uint p = b * kpool + r;
            const ulong kv_off = (ulong)p * kv_row_bytes + (ulong)h_kv * 288ul;
            QSA_COMPACT_ATTEND_PTR_Q8G32(k_cache_q8g32 + kv_off, v_cache_q8g32 + kv_off, __global);
          }
        }
      }
    }
    for (uint p = n_pool * kpool; p < visible_seq_len; ++p) {
      const ulong kv_off = (ulong)p * kv_row_bytes + (ulong)h_kv * 288ul;
      QSA_COMPACT_ATTEND_PTR_Q8G32(k_cache_q8g32 + kv_off, v_cache_q8g32 + kv_off, __global);
    }
  }

#undef QSA_COMPACT_STAGE_AND_ATTEND_4_Q8G32
#undef QSA_COMPACT_ATTEND_PTR_Q8G32

  if (!valid_h) return;

  const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
  const float4 inv4 = (float4)(inv_l);
  const float4 p0 = a0 * inv4, p1 = a1 * inv4, p2 = a2 * inv4, p3 = a3 * inv4;
  __global float* dst_pre = (attn_pregate_out != 0)
      ? (attn_pregate_out + (ulong)t * q_dim + (ulong)h_eff * 256ul)
      : 0;
  __global float* dst_gat = attn_gated_out + (ulong)t * q_dim + (ulong)h_eff * 256ul;
  if (dst_pre != 0) {
    vstore4(p0, lid + 0u, dst_pre);
    vstore4(p1, lid + 16u, dst_pre);
    vstore4(p2, lid + 32u, dst_pre);
    vstore4(p3, lid + 48u, dst_pre);
  }
  const float4 g0 = vload4(lid + 0u, gh);
  const float4 g1 = vload4(lid + 16u, gh);
  const float4 g2 = vload4(lid + 32u, gh);
  const float4 g3 = vload4(lid + 48u, gh);
  vstore4(p0 * (float4)(sigmoid_f(g0.x), sigmoid_f(g0.y), sigmoid_f(g0.z), sigmoid_f(g0.w)), lid + 0u, dst_gat);
  vstore4(p1 * (float4)(sigmoid_f(g1.x), sigmoid_f(g1.y), sigmoid_f(g1.z), sigmoid_f(g1.w)), lid + 16u, dst_gat);
  vstore4(p2 * (float4)(sigmoid_f(g2.x), sigmoid_f(g2.y), sigmoid_f(g2.z), sigmoid_f(g2.w)), lid + 32u, dst_gat);
  vstore4(p3 * (float4)(sigmoid_f(g3.x), sigmoid_f(g3.y), sigmoid_f(g3.z), sigmoid_f(g3.w)), lid + 48u, dst_gat);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_flash_compact_sg16_q8g32_kernel(__global const float* q,
                                                  __global const float* gate,
                                                  __global const uchar* k_cache_q8g32,
                                                  __global const uchar* v_cache_q8g32,
                                                  __global const uint* selected_blocks,
                                                  __global const uint* selected_counts,
                                                  __global float* attn_pregate_out,
                                                  __global float* attn_gated_out,
                                                  uint pos0,
                                                  uint T,
                                                  uint num_q_heads,
                                                  uint num_kv_heads,
                                                  uint head_dim,
                                                  uint kpool,
                                                  uint max_blocks,
                                                  uint use_compact) {
  const uint wg = get_group_id(0);
  const uint t = wg / num_q_heads;
  const uint h = wg % num_q_heads;
  if (t >= T) return;

  const uint lid = get_sub_group_local_id();  // 0..15
  const uint gqa_group = num_q_heads / num_kv_heads;
  const uint h_kv = h / gqa_group;
  const uint visible_seq_len = pos0 + t + 1u;
  const uint n_pool = visible_seq_len / kpool;
  const float scale = rsqrt((float)head_dim);
  const uint num_groups = head_dim >> 5;

  const ulong q_dim = (ulong)num_q_heads * (ulong)head_dim;
  const ulong head_bytes = (ulong)head_dim + (ulong)num_groups * 4ul;
  const ulong kv_row_bytes = (ulong)num_kv_heads * head_bytes;
  __global const float* qh = q + (ulong)t * q_dim + (ulong)h * (ulong)head_dim;
  __global const float* gh = gate + (ulong)t * q_dim + (ulong)h * (ulong)head_dim;

  // Matches qsa_flash_decode_sg16_q8g32_kernel 0-spill loop!
  float2 q_reg[8];
  float2 acc[8];
  for (uint g = 0u; g < num_groups; ++g) {
    q_reg[g] = vload2((g << 4) + lid, qh);
    acc[g] = (float2)(0.0f);
  }
  float m_val = -3.402823466e+38f;
  float l_val = 0.0f;

  __global const uint* sel_row =
      use_compact ? (selected_blocks + (ulong)t * (ulong)max_blocks) : (__global const uint*)0;
  const uint cnt = use_compact ? min(selected_counts[t], min(n_pool, max_blocks)) : 0u;
  const uint tail_start = n_pool * kpool;
  const uint blk_toks = cnt * kpool;
  const uint total_steps =
      (!use_compact) ? visible_seq_len : (blk_toks + (visible_seq_len - tail_start));

  __attribute__((opencl_unroll_hint(1)))
  for (uint step = 0u; step < total_steps; ++step) {
    uint p = step;
    if (use_compact) {
      if (step < blk_toks) {
        const uint b = sel_row[step / kpool];
        if (b >= n_pool) continue;
        p = b * kpool + (step % kpool);
      } else {
        p = tail_start + (step - blk_toks);
      }
    }
    const ulong kv_off = (ulong)p * kv_row_bytes + (ulong)h_kv * head_bytes;
    __global const uchar* kh = k_cache_q8g32 + kv_off;
    __global const half2* ksm = (__global const half2*)(kh + head_dim);
    float part = 0.0f;
    for (uint g = 0u; g < num_groups; ++g) {
      const float2 sm = convert_float2(ksm[g]);
      const float2 kv =
          fma(convert_float2(vload2((g << 4) + lid, kh)), (float2)(sm.x), (float2)(sm.y));
      part = fma(q_reg[g].x, kv.x, fma(q_reg[g].y, kv.y, part));
    }
    const float sc = sub_group_reduce_add(part) * scale;
    const float m_new = fmax(m_val, sc);
    const float alpha = (l_val > 0.0f) ? exp(m_val - m_new) : 0.0f;
    const float pw = exp(sc - m_new);
    l_val = fma(l_val, alpha, pw);
    m_val = m_new;
    __global const uchar* vh = v_cache_q8g32 + kv_off;
    __global const half2* vsm = (__global const half2*)(vh + head_dim);
    for (uint g = 0u; g < num_groups; ++g) {
      const float2 sm = convert_float2(vsm[g]);
      const float2 vv =
          fma(convert_float2(vload2((g << 4) + lid, vh)), (float2)(sm.x), (float2)(sm.y));
      acc[g] = fma((float2)(pw), vv, acc[g] * (float2)(alpha));
    }
  }

  const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
  __global float* dst_pre = (attn_pregate_out != 0)
      ? (attn_pregate_out + (ulong)t * q_dim + (ulong)h * (ulong)head_dim)
      : 0;
  __global float* dst_gat = attn_gated_out + (ulong)t * q_dim + (ulong)h * (ulong)head_dim;
  for (uint g = 0u; g < num_groups; ++g) {
    const float2 pre = acc[g] * (float2)(inv_l);
    const uint idx2 = (g << 4) + lid;
    if (dst_pre != 0) vstore2(pre, idx2, dst_pre);
    const float2 gv = vload2(idx2, gh);
    vstore2((float2)(pre.x * sigmoid_f(gv.x), pre.y * sigmoid_f(gv.y)), idx2, dst_gat);
  }
}

// ============================================================================
// 7. Ticket 45a: Ancestor-Bitmask & Logical-Depth RoPE QSA Tree Verify
//    (`B <= 16`) + Race-Free Post-Accept KV & `idx_k_raw` Compaction
//
//    - Physical KV & `idx_k_raw` cache slot: `cache_pos = pos0 + t` (collision-free across
//      sibling branches).
//    - Logical RoPE rotation depth: `rope_pos = pos0 + max(popcount(anc_mask[t]), 1) - 1`.
//    - `qsa_indexer_k_pool_kernel` is skipped during tree verify; committed-prefix sparse
//      indexer selection operates strictly over completed pools `0 .. (pos0 / kpool) - 1`
//      and keeps unpooled committed tail `[n_pool * kpool .. pos0 - 1]` visible.
//    - Attention visibility for query node `t`:
//        * `p < pos0`: `(!use_mask) || (visible_mask[t, p] != 0)`
//        * `p >= pos0` (`tree_idx = p - pos0 < 16`): `((anc_mask[t] >> tree_idx) & 1u) != 0u`
//    - All mutable tree topology parameters are 4-byte `uint` scalars (`anc_lo0..3`,
//      `anc_hi0..3`, `path_lo`, `path_hi`, `commit_n`) for `PreRecordedCmdList` compatibility.
// ============================================================================

inline ushort unpack_qsa_tree_anc16(uint anc_lo0, uint anc_lo1, uint anc_lo2, uint anc_lo3,
                                    uint anc_hi0, uint anc_hi1, uint anc_hi2, uint anc_hi3,
                                    uint idx) {
  uint w = 0u;
  switch (idx >> 1) {
    case 0u: w = anc_lo0; break;
    case 1u: w = anc_lo1; break;
    case 2u: w = anc_lo2; break;
    case 3u: w = anc_lo3; break;
    case 4u: w = anc_hi0; break;
    case 5u: w = anc_hi1; break;
    case 6u: w = anc_hi2; break;
    default: w = anc_hi3; break;
  }
  return (ushort)(((idx & 1u) != 0u) ? (w >> 16) : (w & 0xFFFFu));
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_prepare_qkv_tree_fused_kernel(__global const float* q_gate_raw,
                                                __global const float* k_raw,
                                                __global const float* v_raw,
                                                __global const float* q_norm,
                                                __global const float* k_norm,
                                                __global float* q_out,
                                                __global float* gate_out,
                                                __global ushort* k_cache_fp16,
                                                __global ushort* v_cache_fp16,
                                                __global float* debug_q_normed,
                                                __global float* debug_k_normed,
                                                uint pos0,
                                                uint T,
                                                uint num_q_heads,
                                                uint num_kv_heads,
                                                uint head_dim,
                                                uint rotary_dim,
                                                float rope_theta,
                                                float eps,
                                                uint anc_lo0,
                                                uint anc_lo1,
                                                uint anc_lo2,
                                                uint anc_lo3,
                                                uint anc_hi0,
                                                uint anc_hi1,
                                                uint anc_hi2,
                                                uint anc_hi3) {
  const uint wg = get_group_id(0);
  const uint lid = get_local_id(0);
  const uint tq = T * num_q_heads;
  const uint n_pairs = rotary_dim >> 1;

  __local float sg_sums[4];

  if (wg < tq) {
    const uint t = wg / num_q_heads;
    const uint h = wg % num_q_heads;
    const uint anc_t = (t < 16u)
        ? (uint)unpack_qsa_tree_anc16(anc_lo0, anc_lo1, anc_lo2, anc_lo3, anc_hi0, anc_hi1, anc_hi2,
                                      anc_hi3, t)
        : 0u;
    const uint anc_cnt = popcount(anc_t);
    const uint rope_pos = pos0 + ((anc_cnt > 0u) ? (anc_cnt - 1u) : 0u);
    const ulong q_dim = (ulong)num_q_heads * (ulong)head_dim;
    __global const float* src_q =
        q_gate_raw + (ulong)t * 2ul * q_dim + (ulong)h * 2ul * (ulong)head_dim;
    __global const float* src_g = src_q + (ulong)head_dim;
    __global float* dst_q = q_out + (ulong)t * q_dim + (ulong)h * (ulong)head_dim;
    __global float* dst_g = gate_out + (ulong)t * q_dim + (ulong)h * (ulong)head_dim;
    __global float* dbg_q = (debug_q_normed != 0)
        ? (debug_q_normed + (ulong)t * q_dim + (ulong)h * (ulong)head_dim)
        : 0;

    float sq = 0.0f;
    for (uint d = lid; d < head_dim; d += 64u) {
      const float v = src_q[d];
      sq = fma(v, v, sq);
      dst_g[d] = src_g[d];
    }
    const float total = wg_reduce_sum_64_sg16(sq, sg_sums);
    const float inv_rms = rsqrt(total / (float)head_dim + eps);

    for (uint j = lid; j < n_pairs; j += 64u) {
      const float x0 = src_q[j] * inv_rms * q_norm[j];
      const float x1 = src_q[j + n_pairs] * inv_rms * q_norm[j + n_pairs];
      if (dbg_q != 0) {
        dbg_q[j] = x0;
        dbg_q[j + n_pairs] = x1;
      }
      float r0, r1;
      rope_neox_pair(x0, x1, j, rotary_dim, rope_pos, rope_theta, &r0, &r1);
      dst_q[j] = r0;
      dst_q[j + n_pairs] = r1;
    }
    for (uint d = rotary_dim + lid; d < head_dim; d += 64u) {
      const float v = src_q[d] * inv_rms * q_norm[d];
      if (dbg_q != 0) dbg_q[d] = v;
      dst_q[d] = v;
    }
  } else {
    const uint local_wg = wg - tq;
    if (local_wg >= T * num_kv_heads) return;
    const uint t = local_wg / num_kv_heads;
    const uint h = local_wg % num_kv_heads;
    const uint cache_pos = pos0 + t;
    const uint anc_t = (t < 16u)
        ? (uint)unpack_qsa_tree_anc16(anc_lo0, anc_lo1, anc_lo2, anc_lo3, anc_hi0, anc_hi1, anc_hi2,
                                      anc_hi3, t)
        : 0u;
    const uint anc_cnt = popcount(anc_t);
    const uint rope_pos = pos0 + ((anc_cnt > 0u) ? (anc_cnt - 1u) : 0u);
    const ulong kv_dim = (ulong)num_kv_heads * (ulong)head_dim;
    __global const float* src_k = k_raw + (ulong)t * kv_dim + (ulong)h * (ulong)head_dim;
    __global const float* src_v = v_raw + (ulong)t * kv_dim + (ulong)h * (ulong)head_dim;
    __global ushort* dst_k = k_cache_fp16 + (ulong)cache_pos * kv_dim + (ulong)h * (ulong)head_dim;
    __global ushort* dst_v = v_cache_fp16 + (ulong)cache_pos * kv_dim + (ulong)h * (ulong)head_dim;
    __global float* dbg_k = (debug_k_normed != 0)
        ? (debug_k_normed + (ulong)t * kv_dim + (ulong)h * (ulong)head_dim)
        : 0;

    float sq = 0.0f;
    for (uint d = lid; d < head_dim; d += 64u) {
      const float v = src_k[d];
      sq = fma(v, v, sq);
      dst_v[d] = f32_to_u16(src_v[d]);
    }
    const float total = wg_reduce_sum_64_sg16(sq, sg_sums);
    const float inv_rms = rsqrt(total / (float)head_dim + eps);

    for (uint j = lid; j < n_pairs; j += 64u) {
      const float x0 = src_k[j] * inv_rms * k_norm[j];
      const float x1 = src_k[j + n_pairs] * inv_rms * k_norm[j + n_pairs];
      if (dbg_k != 0) {
        dbg_k[j] = x0;
        dbg_k[j + n_pairs] = x1;
      }
      float r0, r1;
      rope_neox_pair(x0, x1, j, rotary_dim, rope_pos, rope_theta, &r0, &r1);
      dst_k[j] = f32_to_u16(r0);
      dst_k[j + n_pairs] = f32_to_u16(r1);
    }
    for (uint d = rotary_dim + lid; d < head_dim; d += 64u) {
      const float v = src_k[d] * inv_rms * k_norm[d];
      if (dbg_k != 0) dbg_k[d] = v;
      dst_k[d] = f32_to_u16(v);
    }
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_prepare_qkv_tree_q8g32_kernel(__global const float* q_gate_raw,
                                                __global const float* k_raw,
                                                __global const float* v_raw,
                                                __global const float* q_norm,
                                                __global const float* k_norm,
                                                __global float* q_out,
                                                __global float* gate_out,
                                                __global uchar* k_cache_q8g32,
                                                __global uchar* v_cache_q8g32,
                                                __global float* debug_q_normed,
                                                __global float* debug_k_normed,
                                                uint pos0,
                                                uint T,
                                                uint num_q_heads,
                                                uint num_kv_heads,
                                                uint head_dim,
                                                uint rotary_dim,
                                                float rope_theta,
                                                float eps,
                                                uint anc_lo0,
                                                uint anc_lo1,
                                                uint anc_lo2,
                                                uint anc_lo3,
                                                uint anc_hi0,
                                                uint anc_hi1,
                                                uint anc_hi2,
                                                uint anc_hi3) {
  const uint wg = get_group_id(0);
  const uint lid = get_local_id(0);
  const uint tq = T * num_q_heads;
  const uint n_pairs = rotary_dim >> 1;

  __local float sg_sums[4];
  __local float k_row[256];

  if (wg < tq) {
    const uint t = wg / num_q_heads;
    const uint h = wg % num_q_heads;
    const uint anc_t = (t < 16u)
        ? (uint)unpack_qsa_tree_anc16(anc_lo0, anc_lo1, anc_lo2, anc_lo3, anc_hi0, anc_hi1, anc_hi2,
                                      anc_hi3, t)
        : 0u;
    const uint anc_cnt = popcount(anc_t);
    const uint rope_pos = pos0 + ((anc_cnt > 0u) ? (anc_cnt - 1u) : 0u);
    const ulong q_dim = (ulong)num_q_heads * (ulong)head_dim;
    __global const float* src_q =
        q_gate_raw + (ulong)t * 2ul * q_dim + (ulong)h * 2ul * (ulong)head_dim;
    __global const float* src_g = src_q + (ulong)head_dim;
    __global float* dst_q = q_out + (ulong)t * q_dim + (ulong)h * (ulong)head_dim;
    __global float* dst_g = gate_out + (ulong)t * q_dim + (ulong)h * (ulong)head_dim;
    __global float* dbg_q = (debug_q_normed != 0)
        ? (debug_q_normed + (ulong)t * q_dim + (ulong)h * (ulong)head_dim)
        : 0;

    float sq = 0.0f;
    for (uint d = lid; d < head_dim; d += 64u) {
      const float v = src_q[d];
      if (head_dim <= 256u) k_row[d] = v;
      sq = fma(v, v, sq);
      dst_g[d] = src_g[d];
    }
    const float total = wg_reduce_sum_64_sg16(sq, sg_sums);
    const float inv_rms = rsqrt(total / (float)head_dim + eps);

    for (uint j = lid; j < n_pairs; j += 64u) {
      const float qj0 = (head_dim <= 256u) ? k_row[j] : src_q[j];
      const float qj1 = (head_dim <= 256u) ? k_row[j + n_pairs] : src_q[j + n_pairs];
      const float x0 = qj0 * inv_rms * q_norm[j];
      const float x1 = qj1 * inv_rms * q_norm[j + n_pairs];
      if (dbg_q != 0) {
        dbg_q[j] = x0;
        dbg_q[j + n_pairs] = x1;
      }
      float r0, r1;
      rope_neox_pair(x0, x1, j, rotary_dim, rope_pos, rope_theta, &r0, &r1);
      dst_q[j] = r0;
      dst_q[j + n_pairs] = r1;
    }
    for (uint d = rotary_dim + lid; d < head_dim; d += 64u) {
      const float qd = (head_dim <= 256u) ? k_row[d] : src_q[d];
      const float v = qd * inv_rms * q_norm[d];
      if (dbg_q != 0) dbg_q[d] = v;
      dst_q[d] = v;
    }
  } else {
    const uint local_wg = wg - tq;
    if (local_wg >= T * num_kv_heads) return;
    const uint t = local_wg / num_kv_heads;
    const uint h = local_wg % num_kv_heads;
    const uint cache_pos = pos0 + t;
    const uint anc_t = (t < 16u)
        ? (uint)unpack_qsa_tree_anc16(anc_lo0, anc_lo1, anc_lo2, anc_lo3, anc_hi0, anc_hi1, anc_hi2,
                                      anc_hi3, t)
        : 0u;
    const uint anc_cnt = popcount(anc_t);
    const uint rope_pos = pos0 + ((anc_cnt > 0u) ? (anc_cnt - 1u) : 0u);
    const uint sg_id = get_sub_group_id();
    const uint lane = get_sub_group_local_id();
    const uint num_groups = head_dim >> 5;
    const ulong kv_dim = (ulong)num_kv_heads * (ulong)head_dim;
    const ulong head_bytes = (ulong)head_dim + (ulong)num_groups * 4ul;
    const ulong kv_row_bytes = (ulong)num_kv_heads * head_bytes;

    __global const float* src_k = k_raw + (ulong)t * kv_dim + (ulong)h * (ulong)head_dim;
    __global const float* src_v = v_raw + (ulong)t * kv_dim + (ulong)h * (ulong)head_dim;
    __global uchar* dst_k = k_cache_q8g32 + (ulong)cache_pos * kv_row_bytes + (ulong)h * head_bytes;
    __global uchar* dst_v = v_cache_q8g32 + (ulong)cache_pos * kv_row_bytes + (ulong)h * head_bytes;
    __global half2* dst_k_sm = (__global half2*)(dst_k + head_dim);
    __global half2* dst_v_sm = (__global half2*)(dst_v + head_dim);
    __global float* dbg_k = (debug_k_normed != 0)
        ? (debug_k_normed + (ulong)t * kv_dim + (ulong)h * (ulong)head_dim)
        : 0;

    float sq = 0.0f;
    for (uint d = lid; d < head_dim; d += 64u) {
      const float v = src_k[d];
      if (head_dim <= 256u) k_row[d] = v;
      sq = fma(v, v, sq);
    }
    const float total = wg_reduce_sum_64_sg16(sq, sg_sums);
    const float inv_rms = rsqrt(total / (float)head_dim + eps);

    for (uint j = lid; j < n_pairs; j += 64u) {
      const float kj0 = (head_dim <= 256u) ? k_row[j] : src_k[j];
      const float kj1 = (head_dim <= 256u) ? k_row[j + n_pairs] : src_k[j + n_pairs];
      const float x0 = kj0 * inv_rms * k_norm[j];
      const float x1 = kj1 * inv_rms * k_norm[j + n_pairs];
      if (dbg_k != 0) {
        dbg_k[j] = x0;
        dbg_k[j + n_pairs] = x1;
      }
      float r0, r1;
      rope_neox_pair(x0, x1, j, rotary_dim, rope_pos, rope_theta, &r0, &r1);
      k_row[j] = r0;
      k_row[j + n_pairs] = r1;
    }
    for (uint d = rotary_dim + lid; d < head_dim; d += 64u) {
      const float kd = (head_dim <= 256u) ? k_row[d] : src_k[d];
      const float v = kd * inv_rms * k_norm[d];
      if (dbg_k != 0) dbg_k[d] = v;
      k_row[d] = v;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint g = sg_id; g < num_groups; g += 4u) {
      const uint base = g << 5;
      const float2 kx = (float2)(k_row[base + (lane << 1)], k_row[base + (lane << 1) + 1u]);
      q8g32_store_group_sg16(kx, lane, dst_k + base, dst_k_sm + g);
      const float2 vx = vload2((g << 4) + lane, src_v);
      q8g32_store_group_sg16(vx, lane, dst_v + base, dst_v_sm + g);
    }
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_indexer_q_kraw_tree_fused_kernel(__global const float* idx_q_raw,
                                                   __global const float* idx_k_raw,
                                                   __global const float* idx_q_norm,
                                                   __global float* idx_q_out,
                                                   __global ushort* idx_k_raw_cache_fp16,
                                                   uint pos0,
                                                   uint T,
                                                   uint indexer_n_heads,
                                                   uint indexer_head_dim,
                                                   uint rotary_dim,
                                                   float rope_theta,
                                                   float eps,
                                                   uint anc_lo0,
                                                   uint anc_lo1,
                                                   uint anc_lo2,
                                                   uint anc_lo3,
                                                   uint anc_hi0,
                                                   uint anc_hi1,
                                                   uint anc_hi2,
                                                   uint anc_hi3) {
  const uint wg = get_group_id(0);
  const uint lid = get_local_id(0);
  const uint tq = T * indexer_n_heads;
  __local float sg_sums[4];
  __local float idx_row[256];

  if (wg < tq) {
    const uint t = wg / indexer_n_heads;
    const uint anc_t = (t < 16u)
        ? (uint)unpack_qsa_tree_anc16(anc_lo0, anc_lo1, anc_lo2, anc_lo3, anc_hi0, anc_hi1, anc_hi2,
                                      anc_hi3, t)
        : 0u;
    const uint anc_cnt = popcount(anc_t);
    const uint rope_pos = pos0 + ((anc_cnt > 0u) ? (anc_cnt - 1u) : 0u);
    const ulong off = (ulong)wg * (ulong)indexer_head_dim;
    __global const float* src = idx_q_raw + off;
    __global float* dst = idx_q_out + off;

    float sq = 0.0f;
    for (uint d = lid; d < indexer_head_dim; d += 64u) {
      const float v = src[d];
      if (indexer_head_dim <= 256u) idx_row[d] = v;
      sq = fma(v, v, sq);
    }
    const float total = wg_reduce_sum_64_sg16(sq, sg_sums);
    const float inv_rms = rsqrt(total / (float)indexer_head_dim + eps);

    const uint eff_rot = min(rotary_dim, indexer_head_dim);
    const uint n_pairs = eff_rot >> 1;
    for (uint j = lid; j < n_pairs; j += 64u) {
      const float qj0 = (indexer_head_dim <= 256u) ? idx_row[j] : src[j];
      const float qj1 = (indexer_head_dim <= 256u) ? idx_row[j + n_pairs] : src[j + n_pairs];
      const float x0 = qj0 * inv_rms * idx_q_norm[j];
      const float x1 = qj1 * inv_rms * idx_q_norm[j + n_pairs];
      float r0, r1;
      rope_neox_pair(x0, x1, j, eff_rot, rope_pos, rope_theta, &r0, &r1);
      dst[j] = r0;
      dst[j + n_pairs] = r1;
    }
    for (uint d = eff_rot + lid; d < indexer_head_dim; d += 64u) {
      const float qd = (indexer_head_dim <= 256u) ? idx_row[d] : src[d];
      dst[d] = qd * inv_rms * idx_q_norm[d];
    }
  } else {
    const uint t = wg - tq;
    if (t >= T) return;
    __global const float* src = idx_k_raw + (ulong)t * (ulong)indexer_head_dim;
    __global ushort* dst = idx_k_raw_cache_fp16 + (ulong)(pos0 + t) * (ulong)indexer_head_dim;
    for (uint d = lid; d < indexer_head_dim; d += 64u) {
      dst[d] = f32_to_u16(src[d]);
    }
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_indexer_scores_tree_kernel(__global const float* idx_q,
                                             __global const ushort* idx_k_pool_fp16,
                                             __global float* idx_scores,
                                             uint pos0,
                                             uint T,
                                             uint indexer_n_heads,
                                             uint indexer_head_dim,
                                             uint kpool,
                                             uint indexer_budget) {
  const uint wg = get_group_id(0);
  const uint num_wgs = get_num_groups(0);
  const uint t = wg % T;
  const uint swg = wg / T;
  const uint swgs_per_t = num_wgs / T;
  if (swg >= swgs_per_t) return;

  const uint sg_id = get_sub_group_id();        // 0..3
  const uint lane = get_sub_group_local_id();   // 0..15
  const uint sg_global = swg * 4u + sg_id;
  const uint total_sgs = swgs_per_t * 4u;

  const uint seq_stride = pos0 + T;
  const uint n_pool = pos0 / kpool;
  const uint max_top_pools = indexer_budget / kpool;
  if (n_pool <= max_top_pools) return;

  const uint pool_stride = (seq_stride / kpool) + 1u;
  const uint iq_len = indexer_n_heads * indexer_head_dim;
  __global const float* iq_t = idx_q + (ulong)t * (ulong)iq_len;
  __global float* scores = idx_scores + (ulong)t * (ulong)pool_stride;
  const float scale = rsqrt((float)indexer_head_dim);

  if (indexer_n_heads == 4u && indexer_head_dim == 128u) {
    const float2 q00 = vload2(lane + 0u,  iq_t + 0u);
    const float2 q01 = vload2(lane + 16u, iq_t + 0u);
    const float2 q02 = vload2(lane + 32u, iq_t + 0u);
    const float2 q03 = vload2(lane + 48u, iq_t + 0u);
    const float2 q10 = vload2(lane + 0u,  iq_t + 128u);
    const float2 q11 = vload2(lane + 16u, iq_t + 128u);
    const float2 q12 = vload2(lane + 32u, iq_t + 128u);
    const float2 q13 = vload2(lane + 48u, iq_t + 128u);
    const float2 q20 = vload2(lane + 0u,  iq_t + 256u);
    const float2 q21 = vload2(lane + 16u, iq_t + 256u);
    const float2 q22 = vload2(lane + 32u, iq_t + 256u);
    const float2 q23 = vload2(lane + 48u, iq_t + 256u);
    const float2 q30 = vload2(lane + 0u,  iq_t + 384u);
    const float2 q31 = vload2(lane + 16u, iq_t + 384u);
    const float2 q32 = vload2(lane + 32u, iq_t + 384u);
    const float2 q33 = vload2(lane + 48u, iq_t + 384u);

    __global const uint* kpool_u = (__global const uint*)idx_k_pool_fp16;
    for (uint b = sg_global; b < n_pool; b += total_sgs) {
      const uint4 ku = intel_sub_group_block_read4(kpool_u + (ulong)b * 64ul);
      const float2 kv0 = convert_float2(as_half2(ku.x));
      const float2 kv1 = convert_float2(as_half2(ku.y));
      const float2 kv2 = convert_float2(as_half2(ku.z));
      const float2 kv3 = convert_float2(as_half2(ku.w));

      float p0 = fma(q00.x, kv0.x, fma(q00.y, kv0.y, fma(q01.x, kv1.x, q01.y * kv1.y)));
      p0 = fma(q02.x, kv2.x, fma(q02.y, kv2.y, fma(q03.x, kv3.x, fma(q03.y, kv3.y, p0))));
      float p1 = fma(q10.x, kv0.x, fma(q10.y, kv0.y, fma(q11.x, kv1.x, q11.y * kv1.y)));
      p1 = fma(q12.x, kv2.x, fma(q12.y, kv2.y, fma(q13.x, kv3.x, fma(q13.y, kv3.y, p1))));
      float p2 = fma(q20.x, kv0.x, fma(q20.y, kv0.y, fma(q21.x, kv1.x, q21.y * kv1.y)));
      p2 = fma(q22.x, kv2.x, fma(q22.y, kv2.y, fma(q23.x, kv3.x, fma(q23.y, kv3.y, p2))));
      float p3 = fma(q30.x, kv0.x, fma(q30.y, kv0.y, fma(q31.x, kv1.x, q31.y * kv1.y)));
      p3 = fma(q32.x, kv2.x, fma(q32.y, kv2.y, fma(q33.x, kv3.x, fma(q33.y, kv3.y, p3))));

      const float d0 = sub_group_reduce_add(p0);
      const float d1 = sub_group_reduce_add(p1);
      const float d2 = sub_group_reduce_add(p2);
      const float d3 = sub_group_reduce_add(p3);

      if (lane == 0u) {
        float acc = 0.0f;
        if (d0 > 0.0f) acc += d0 * scale;
        if (d1 > 0.0f) acc += d1 * scale;
        if (d2 > 0.0f) acc += d2 * scale;
        if (d3 > 0.0f) acc += d3 * scale;
        scores[b] = acc;
      }
    }
  } else {
    const uint lid = get_local_id(0);
    const uint gid = swg * 64u + lid;
    const uint gstride = swgs_per_t * 64u;
    for (uint b = gid; b < n_pool; b += gstride) {
      __global const ushort* kb = idx_k_pool_fp16 + (ulong)b * (ulong)indexer_head_dim;
      float acc = 0.0f;
      for (uint h = 0u; h < indexer_n_heads; ++h) {
        __global const float* qh = iq_t + (ulong)h * (ulong)indexer_head_dim;
        float dot = 0.0f;
        for (uint d = 0u; d < indexer_head_dim; ++d) {
          dot = fma(qh[d], u16_to_f32(kb[d]), dot);
        }
        if (dot > 0.0f) acc += dot * scale;
      }
      scores[b] = acc;
    }
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_indexer_select_tree_from_scores_kernel(__global const float* idx_scores,
                                                         __global uchar* visible_mask,
                                                         uint pos0,
                                                         uint T,
                                                         uint kpool,
                                                         uint indexer_budget) {
  const uint t = get_group_id(0);
  const uint lid = get_local_id(0);  // 0..255 (16 subgroups of 16)
  if (t >= T) return;

  const uint sg_id = get_sub_group_id();        // 0..15
  const uint lane = get_sub_group_local_id();   // 0..15

  const uint seq_stride = pos0 + T;
  const uint n_pool = pos0 / kpool;
  const uint max_top_pools = indexer_budget / kpool;
  const uint pool_stride = (seq_stride / kpool) + 1u;

  __global uchar* mask = visible_mask + (ulong)t * (ulong)seq_stride;
  if (n_pool <= max_top_pools) {
    for (uint p = lid; p < pos0; p += 256u) mask[p] = 1;
    for (uint p = pos0 + lid; p < seq_stride; p += 256u) mask[p] = 0;
    return;
  }

  const bool mask_u32_aligned = (((ulong)mask & 3ul) == 0ul);

  __local uint lkeys[4096];
  __local uint sg_c[2][7][16];
  __local uint sg_counts[16];

  __global const float* scores = idx_scores + (ulong)t * (ulong)pool_stride;
  const bool use_rkeys = (n_pool <= 2048u);
  const bool use_lkeys = (!use_rkeys && n_pool <= 4096u);

  uint rkeys[8];
  uint rcnt = 0u;
  uint loc_min = 0xFFFFFFFFu;
  uint loc_max = 0u;
  uint thresh_key = 0u;
  uint iter = 0u;
  if (!use_rkeys && !use_lkeys) {
    __local uint* hist = lkeys;
    uint prefix = 0u;
    uint pmask = 0u;
    uint need = max_top_pools;
    for (uint pass = 0u; pass < 3u; ++pass) {
      const uint shift = (pass == 0u) ? 21u : ((pass == 1u) ? 10u : 0u);
      const uint nbins = (pass == 2u) ? 1024u : 2048u;
      for (uint i = lid; i < 2048u; i += 256u) hist[i] = 0u;
      barrier(CLK_LOCAL_MEM_FENCE);
      const uint n_pool4 = n_pool >> 2;
      for (uint b4 = lid; b4 < n_pool4; b4 += 256u) {
        const float4 s4 = vload4(b4, scores);
        const uint k0 = float_to_sortable_u32(s4.x);
        const uint k1 = float_to_sortable_u32(s4.y);
        const uint k2 = float_to_sortable_u32(s4.z);
        const uint k3 = float_to_sortable_u32(s4.w);
        if ((k0 & pmask) == prefix) {
          atomic_inc((volatile __local uint*)&hist[(k0 >> shift) & (nbins - 1u)]);
        }
        if ((k1 & pmask) == prefix) {
          atomic_inc((volatile __local uint*)&hist[(k1 >> shift) & (nbins - 1u)]);
        }
        if ((k2 & pmask) == prefix) {
          atomic_inc((volatile __local uint*)&hist[(k2 >> shift) & (nbins - 1u)]);
        }
        if ((k3 & pmask) == prefix) {
          atomic_inc((volatile __local uint*)&hist[(k3 >> shift) & (nbins - 1u)]);
        }
      }
      for (uint b = (n_pool4 << 2) + lid; b < n_pool; b += 256u) {
        const uint k = float_to_sortable_u32(scores[b]);
        if ((k & pmask) == prefix) {
          atomic_inc((volatile __local uint*)&hist[(k >> shift) & (nbins - 1u)]);
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      const uint per = nbins >> 8;
      const uint hi_bin = nbins - per * lid;
      uint my_sum = 0u;
      for (uint j = 0u; j < per; ++j) my_sum += hist[hi_bin - 1u - j];
      const uint sg_excl = sub_group_scan_exclusive_add(my_sum);
      const uint sg_tot = sub_group_reduce_add(my_sum);
      if (lane == 0u) sg_counts[sg_id] = sg_tot;
      barrier(CLK_LOCAL_MEM_FENCE);
      const uint lane_cnt = sg_counts[lane];
      const uint sg_prefix = sub_group_broadcast(sub_group_scan_exclusive_add(lane_cnt), sg_id);
      uint run = sg_prefix + sg_excl;
      for (uint j = 0u; j < per; ++j) {
        const uint d = hi_bin - 1u - j;
        const uint c = hist[d];
        if (run < need && run + c >= need) {
          sg_c[1][5][0] = d;
          sg_c[1][6][0] = run;
        }
        run += c;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      const uint dsel = sg_c[1][5][0];
      const uint above_here = sg_c[1][6][0];
      const uint dsel_cnt = hist[dsel];
      barrier(CLK_LOCAL_MEM_FENCE);
      need -= above_here;
      prefix |= dsel << shift;
      pmask |= (nbins - 1u) << shift;
      if (dsel_cnt == need) {
        break;
      }
    }
    thresh_key = prefix;
  } else {
    if (use_rkeys) {
      for (uint b = lid; b < n_pool; b += 256u) {
        const uint k = float_to_sortable_u32(scores[b]);
        rkeys[rcnt++] = k;
        loc_min = min(loc_min, k);
        loc_max = max(loc_max, k);
      }
    } else if (use_lkeys) {
      for (uint b = lid; b < n_pool; b += 256u) {
        const uint k = float_to_sortable_u32(scores[b]);
        lkeys[b] = k;
        loc_min = min(loc_min, k);
        loc_max = max(loc_max, k);
      }
    } else {
      for (uint b = lid; b < n_pool; b += 256u) {
        const uint k = float_to_sortable_u32(scores[b]);
        loc_min = min(loc_min, k);
        loc_max = max(loc_max, k);
      }
    }

    const uint sg_mn = sub_group_reduce_min(loc_min);
    const uint sg_mx = sub_group_reduce_max(loc_max);
    if (lane == 0u) {
      sg_c[1][0][sg_id] = sg_mn;
      sg_c[1][1][sg_id] = sg_mx;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    uint lo = sub_group_reduce_min(sg_c[1][0][lane]);
    uint hi = sub_group_reduce_max(sg_c[1][1][lane]);
    barrier(CLK_LOCAL_MEM_FENCE);

    while (lo < hi) {
      const uint span = hi - lo;
      const uint buf = iter & 1u;
      if (span >= 7u) {
        const uint step = span >> 3;
        const uint q1 = lo + step;
        const uint q2 = lo + (step << 1);
        const uint q3 = lo + step * 3u;
        const uint q4 = lo + (span >> 1);
        const uint q5 = q4 + step;
        const uint q6 = q4 + (step << 1);
        const uint q7 = hi - step;
        uint c1 = 0u, c2 = 0u, c3 = 0u, c4 = 0u, c5 = 0u, c6 = 0u, c7 = 0u;
        if (use_rkeys) {
          for (uint i = 0u; i < rcnt; ++i) {
            const uint k = rkeys[i];
            c1 += (k > q1) ? 1u : 0u;
            c2 += (k > q2) ? 1u : 0u;
            c3 += (k > q3) ? 1u : 0u;
            c4 += (k > q4) ? 1u : 0u;
            c5 += (k > q5) ? 1u : 0u;
            c6 += (k > q6) ? 1u : 0u;
            c7 += (k > q7) ? 1u : 0u;
          }
        } else if (use_lkeys) {
          for (uint b = lid; b < n_pool; b += 256u) {
            const uint k = lkeys[b];
            c1 += (k > q1) ? 1u : 0u;
            c2 += (k > q2) ? 1u : 0u;
            c3 += (k > q3) ? 1u : 0u;
            c4 += (k > q4) ? 1u : 0u;
            c5 += (k > q5) ? 1u : 0u;
            c6 += (k > q6) ? 1u : 0u;
            c7 += (k > q7) ? 1u : 0u;
          }
        } else {
          for (uint b = lid; b < n_pool; b += 256u) {
            const uint k = float_to_sortable_u32(scores[b]);
            c1 += (k > q1) ? 1u : 0u;
            c2 += (k > q2) ? 1u : 0u;
            c3 += (k > q3) ? 1u : 0u;
            c4 += (k > q4) ? 1u : 0u;
            c5 += (k > q5) ? 1u : 0u;
            c6 += (k > q6) ? 1u : 0u;
            c7 += (k > q7) ? 1u : 0u;
          }
        }
        const uint s1 = sub_group_reduce_add(c1);
        const uint s2 = sub_group_reduce_add(c2);
        const uint s3 = sub_group_reduce_add(c3);
        const uint s4 = sub_group_reduce_add(c4);
        const uint s5 = sub_group_reduce_add(c5);
        const uint s6 = sub_group_reduce_add(c6);
        const uint s7 = sub_group_reduce_add(c7);
        if (lane == 0u) {
          sg_c[buf][0][sg_id] = s1;
          sg_c[buf][1][sg_id] = s2;
          sg_c[buf][2][sg_id] = s3;
          sg_c[buf][3][sg_id] = s4;
          sg_c[buf][4][sg_id] = s5;
          sg_c[buf][5][sg_id] = s6;
          sg_c[buf][6][sg_id] = s7;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const uint t1 = sub_group_reduce_add(sg_c[buf][0][lane]);
        const uint t2 = sub_group_reduce_add(sg_c[buf][1][lane]);
        const uint t3 = sub_group_reduce_add(sg_c[buf][2][lane]);
        const uint t4 = sub_group_reduce_add(sg_c[buf][3][lane]);
        const uint t5 = sub_group_reduce_add(sg_c[buf][4][lane]);
        const uint t6 = sub_group_reduce_add(sg_c[buf][5][lane]);
        const uint t7 = sub_group_reduce_add(sg_c[buf][6][lane]);

        if (t7 >= max_top_pools) {
          lo = q7 + 1u;
        } else if (t6 >= max_top_pools) {
          lo = q6 + 1u; hi = q7;
        } else if (t5 >= max_top_pools) {
          lo = q5 + 1u; hi = q6;
        } else if (t4 >= max_top_pools) {
          lo = q4 + 1u; hi = q5;
        } else if (t3 >= max_top_pools) {
          lo = q3 + 1u; hi = q4;
        } else if (t2 >= max_top_pools) {
          lo = q2 + 1u; hi = q3;
        } else if (t1 >= max_top_pools) {
          lo = q1 + 1u; hi = q2;
        } else {
          hi = q1;
        }
      } else {
        const uint mid = lo + (span >> 1);
        uint c_gt = 0u;
        if (use_rkeys) {
          for (uint i = 0u; i < rcnt; ++i) c_gt += (rkeys[i] > mid) ? 1u : 0u;
        } else if (use_lkeys) {
          for (uint b = lid; b < n_pool; b += 256u) c_gt += (lkeys[b] > mid) ? 1u : 0u;
        } else {
          for (uint b = lid; b < n_pool; b += 256u) {
            c_gt += (float_to_sortable_u32(scores[b]) > mid) ? 1u : 0u;
          }
        }
        const uint sg_gt = sub_group_reduce_add(c_gt);
        if (lane == 0u) sg_c[buf][0][sg_id] = sg_gt;
        barrier(CLK_LOCAL_MEM_FENCE);
        const uint tot_gt = sub_group_reduce_add(sg_c[buf][0][lane]);
        if (tot_gt >= max_top_pools) {
          lo = mid + 1u;
        } else {
          hi = mid;
        }
      }
      ++iter;
    }
    thresh_key = lo;
  }

  uint c_abv = 0u, c_eq = 0u;
  if (use_rkeys) {
    for (uint i = 0u; i < rcnt; ++i) {
      c_abv += (rkeys[i] > thresh_key) ? 1u : 0u;
      c_eq  += (rkeys[i] == thresh_key) ? 1u : 0u;
    }
  } else if (use_lkeys) {
    for (uint b = lid; b < n_pool; b += 256u) {
      const uint k = lkeys[b];
      c_abv += (k > thresh_key) ? 1u : 0u;
      c_eq  += (k == thresh_key) ? 1u : 0u;
    }
  } else {
    const uint n_pool4 = n_pool >> 2;
    for (uint b4 = lid; b4 < n_pool4; b4 += 256u) {
      const float4 s4 = vload4(b4, scores);
      const uint k0 = float_to_sortable_u32(s4.x);
      const uint k1 = float_to_sortable_u32(s4.y);
      const uint k2 = float_to_sortable_u32(s4.z);
      const uint k3 = float_to_sortable_u32(s4.w);
      c_abv += ((k0 > thresh_key) ? 1u : 0u) + ((k1 > thresh_key) ? 1u : 0u) +
               ((k2 > thresh_key) ? 1u : 0u) + ((k3 > thresh_key) ? 1u : 0u);
      c_eq  += ((k0 == thresh_key) ? 1u : 0u) + ((k1 == thresh_key) ? 1u : 0u) +
               ((k2 == thresh_key) ? 1u : 0u) + ((k3 == thresh_key) ? 1u : 0u);
    }
    for (uint b = (n_pool4 << 2) + lid; b < n_pool; b += 256u) {
      const uint k = float_to_sortable_u32(scores[b]);
      c_abv += (k > thresh_key) ? 1u : 0u;
      c_eq  += (k == thresh_key) ? 1u : 0u;
    }
  }
  const uint sg_abv = sub_group_reduce_add(c_abv);
  const uint sg_eq  = sub_group_reduce_add(c_eq);
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint cbuf = iter & 1u;
  if (lane == 0u) {
    sg_c[cbuf][0][sg_id] = sg_abv;
    sg_c[cbuf][1][sg_id] = sg_eq;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint above_count = sub_group_reduce_add(sg_c[cbuf][0][lane]);
  const uint eq_count    = sub_group_reduce_add(sg_c[cbuf][1][lane]);
  const uint rem_needed  = max_top_pools - above_count;
  barrier(CLK_LOCAL_MEM_FENCE);

  if (eq_count <= rem_needed) {
    if (mask_u32_aligned && kpool == 4u) {
      __global uint* mask4 = (__global uint*)mask;
      if (use_rkeys) {
        uint idx = 0u;
        for (uint b = lid; b < n_pool; b += 256u) {
          mask4[b] = (rkeys[idx++] >= thresh_key) ? 0x01010101u : 0u;
        }
      } else {
        for (uint b = lid; b < n_pool; b += 256u) {
          const uint key = use_lkeys ? lkeys[b] : float_to_sortable_u32(scores[b]);
          mask4[b] = (key >= thresh_key) ? 0x01010101u : 0u;
        }
      }
    } else {
      if (use_rkeys) {
        uint idx = 0u;
        for (uint b = lid; b < n_pool; b += 256u) {
          const uchar mv = (rkeys[idx++] >= thresh_key) ? (uchar)1 : (uchar)0;
          for (uint r = 0u; r < kpool; ++r) mask[b * kpool + r] = mv;
        }
      } else {
        for (uint b = lid; b < n_pool; b += 256u) {
          const uint key = use_lkeys ? lkeys[b] : float_to_sortable_u32(scores[b]);
          const uchar mv = (key >= thresh_key) ? (uchar)1 : (uchar)0;
          for (uint r = 0u; r < kpool; ++r) mask[b * kpool + r] = mv;
        }
      }
    }
  } else {
    uint tied_seen = 0u;
    uint ridx = 0u;
    for (uint b0 = 0u; b0 < n_pool; b0 += 256u) {
      const uint b = b0 + lid;
      uint key = 0u;
      uint is_tie = 0u;
      if (b < n_pool) {
        key = use_rkeys ? rkeys[ridx++]
                        : (use_lkeys ? lkeys[b] : float_to_sortable_u32(scores[b]));
        is_tie = (key == thresh_key) ? 1u : 0u;
      }

      const uint sg_excl = sub_group_scan_exclusive_add(is_tie);
      const uint sg_tot = sub_group_reduce_add(is_tie);
      if (lane == 0u) sg_counts[sg_id] = sg_tot;
      barrier(CLK_LOCAL_MEM_FENCE);

      const uint lane_cnt = sg_counts[lane];
      const uint prefix_by_sg = sub_group_scan_exclusive_add(lane_cnt);
      const uint wg_total = sub_group_reduce_add(lane_cnt);
      const uint wg_prefix = sub_group_broadcast(prefix_by_sg, sg_id);
      const uint tie_rank = tied_seen + wg_prefix + sg_excl;
      tied_seen += wg_total;
      barrier(CLK_LOCAL_MEM_FENCE);

      if (b < n_pool) {
        const bool sel = (key > thresh_key || (is_tie != 0u && tie_rank < rem_needed));
        if (mask_u32_aligned && kpool == 4u) {
          ((__global uint*)mask)[b] = sel ? 0x01010101u : 0u;
        } else {
          const uchar mv = sel ? (uchar)1 : (uchar)0;
          for (uint r = 0u; r < kpool; ++r) mask[b * kpool + r] = mv;
        }
      }
    }
  }

  for (uint p = n_pool * kpool + lid; p < pos0; p += 256u) {
    mask[p] = 1;
  }
  for (uint p = pos0 + lid; p < seq_stride; p += 256u) {
    mask[p] = 0;
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_flash_decode_gqa8_split_tree_kernel(__global const float* q,
                                                      __global const half* k_cache_fp16,
                                                      __global const half* v_cache_fp16,
                                                      __global const uchar* visible_mask,
                                                      __global float* split_acc,
                                                      __global float2* split_ml,
                                                      uint pos0,
                                                      uint T,
                                                      uint num_q_heads,
                                                      uint num_kv_heads,
                                                      uint num_splits,
                                                      uint use_mask,
                                                      uint anc_lo0,
                                                      uint anc_lo1,
                                                      uint anc_lo2,
                                                      uint anc_lo3,
                                                      uint anc_hi0,
                                                      uint anc_hi1,
                                                      uint anc_hi2,
                                                      uint anc_hi3) {
  const uint gqa_group = num_q_heads / num_kv_heads;
  const uint q_chunks = (gqa_group + 7u) >> 3;

  const uint wg = get_group_id(0);
  const uint t = wg % T;
  const uint tmp1 = wg / T;
  const uint q_chunk = tmp1 % q_chunks;
  const uint tmp2 = tmp1 / q_chunks;
  const uint h_kv = tmp2 % num_kv_heads;
  const uint split_id = tmp2 / num_kv_heads;
  if (split_id >= num_splits) return;

  const uint sg_id = get_sub_group_id();        // 0..7
  const uint lane = get_sub_group_local_id();   // 0..15
  const uint q_local = q_chunk * 8u + sg_id;
  const bool q_active = (q_local < gqa_group);
  const uint h = h_kv * gqa_group + q_local;

  const uint seq_stride = pos0 + T;
  const uint total_blocks = (seq_stride + 3u) >> 2;
  const ulong ml_idx = ((ulong)(t * num_q_heads + h) * (ulong)num_splits) + (ulong)split_id;

  const uint anc_t = (t < 16u)
      ? (uint)unpack_qsa_tree_anc16(anc_lo0, anc_lo1, anc_lo2, anc_lo3, anc_hi0, anc_hi1, anc_hi2,
                                    anc_hi3, t)
      : 0u;
  if (anc_t == 0u) {
    if (q_active && lane == 0u) {
      split_ml[ml_idx] = (float2)(-3.402823466e+38f, 0.0f);
    }
    return;
  }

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

  __local uint lK[2][4][128];
  __local uint lV[2][4][128];

  __global const uint* k_base_u = (__global const uint*)k_cache_fp16 + (ulong)h_kv * 128ul;
  __global const uint* v_base_u = (__global const uint*)v_cache_fp16 + (ulong)h_kv * 128ul;
  __global const uchar* mask = use_mask ? (visible_mask + (ulong)t * (ulong)seq_stride) : 0;
  const bool mask_u32 = (use_mask != 0u) && (((ulong)mask & 3ul) == 0ul);

  const uint load_row = sg_id & 3u;
  const bool load_v = (sg_id >= 4u);
  __global const uint* my_kv_base = load_v ? v_base_u : k_base_u;

  uint iter = 0u;
  uint blk = blk_start;
  const bool skip_empty_stripes = mask_u32 && (total_blocks > 1024u);
  bool at_stripe_start = true;
  while (blk < total_blocks) {
    if (skip_empty_stripes && at_stripe_start && stripe_end - blk == 8u &&
        ((ulong)blk * 4ul + 32ul) <= (ulong)pos0) {
      const uint8 w = vload8(0, ((__global const uint*)mask) + blk);
      if ((w.s0 | w.s1 | w.s2 | w.s3 | w.s4 | w.s5 | w.s6 | w.s7) == 0u) {
        blk = stripe_end + stride_skip;
        stripe_end = min(blk + 8u, total_blocks);
        continue;
      }
    }
    at_stripe_start = false;
    const uint cur_blk = blk;
    ++blk;
    if (blk == stripe_end) {
      blk += stride_skip;
      stripe_end = min(blk + 8u, total_blocks);
      at_stripe_start = true;
    }

    const uint p_base = cur_blk << 2;
    const uint blk_len = min(4u, seq_stride - p_base);

    uint cnt = 0u;
    uint my_p = 0u;
    if (p_base + 4u <= pos0) {
      if (!use_mask) {
        cnt = 4u;
        my_p = p_base + load_row;
      } else if (mask_u32) {
        const uint m4 = ((__global const uint*)mask)[cur_blk];
        if (m4 == 0u) continue;
        if (m4 == 0x01010101u) {
          cnt = 4u;
          my_p = p_base + load_row;
        } else {
          for (uint s = 0u; s < 4u; ++s) {
            if (mask[p_base + s] != 0) {
              if (load_row == cnt) my_p = p_base + s;
              ++cnt;
            }
          }
          if (cnt == 0u) continue;
        }
      } else {
        for (uint s = 0u; s < 4u; ++s) {
          if (mask[p_base + s] != 0) {
            if (load_row == cnt) my_p = p_base + s;
            ++cnt;
          }
        }
        if (cnt == 0u) continue;
      }
    } else {
      for (uint s = 0u; s < blk_len; ++s) {
        const uint p = p_base + s;
        const bool vis = (p < pos0)
            ? ((!use_mask) || (mask[p] != 0))
            : (((p - pos0) < 16u) && (((anc_t >> (p - pos0)) & 1u) != 0u));
        if (vis) {
          if (load_row == cnt) my_p = p;
          ++cnt;
        }
      }
      if (cnt == 0u) continue;
    }

    const uint cbuf = iter & 1u;
    if (load_row < cnt) {
      const ulong row_off = (ulong)my_p * kv_dim_u32;
      const uint4 b0 = intel_sub_group_block_read4(my_kv_base + row_off);
      const uint4 b1 = intel_sub_group_block_read4(my_kv_base + row_off + 64u);
      __local uint* dst = load_v ? lV[cbuf][load_row] : lK[cbuf][load_row];
      intel_sub_group_block_write4(dst, b0);
      intel_sub_group_block_write4(dst + 64u, b1);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (q_active) {
      if (cnt == 4u) {
        const float sc0 = qk_dot_slm_u32(lK[cbuf][0], q0, q1, q2, q3, q4, q5, q6, q7);
        const float sc1 = qk_dot_slm_u32(lK[cbuf][1], q0, q1, q2, q3, q4, q5, q6, q7);
        const float sc2 = qk_dot_slm_u32(lK[cbuf][2], q0, q1, q2, q3, q4, q5, q6, q7);
        const float sc3 = qk_dot_slm_u32(lK[cbuf][3], q0, q1, q2, q3, q4, q5, q6, q7);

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

        #define ACC_TREE_V_ROW(ROW, PVAL) \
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
        ACC_TREE_V_ROW(0, p0);
        ACC_TREE_V_ROW(1, p1);
        ACC_TREE_V_ROW(2, p2);
        ACC_TREE_V_ROW(3, p3);
        #undef ACC_TREE_V_ROW
      } else {
        for (uint r = 0u; r < cnt; ++r) {
          const float sc = qk_dot_slm_u32(lK[cbuf][r], q0, q1, q2, q3, q4, q5, q6, q7);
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
  }

  if (q_active) {
    if (lane == 0u) {
      split_ml[ml_idx] = (float2)(m_val, l_val);
    }
    if (l_val > 0.0f) {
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

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_flash_decode_gqa8_split_tree_q8g32_kernel(__global const float* q,
                                                            __global const uchar* k_cache_q8g32,
                                                            __global const uchar* v_cache_q8g32,
                                                            __global const uchar* visible_mask,
                                                            __global float* split_acc,
                                                            __global float2* split_ml,
                                                            uint pos0,
                                                            uint T,
                                                            uint num_q_heads,
                                                            uint num_kv_heads,
                                                            uint num_splits,
                                                            uint use_mask,
                                                            uint anc_lo0,
                                                            uint anc_lo1,
                                                            uint anc_lo2,
                                                            uint anc_lo3,
                                                            uint anc_hi0,
                                                            uint anc_hi1,
                                                            uint anc_hi2,
                                                            uint anc_hi3) {
  const uint gqa_group = num_q_heads / num_kv_heads;
  const uint q_chunks = (gqa_group + 7u) >> 3;

  const uint wg = get_group_id(0);
  const uint t = wg % T;
  const uint tmp1 = wg / T;
  const uint q_chunk = tmp1 % q_chunks;
  const uint tmp2 = tmp1 / q_chunks;
  const uint h_kv = tmp2 % num_kv_heads;
  const uint split_id = tmp2 / num_kv_heads;
  if (split_id >= num_splits) return;

  const uint sg_id = get_sub_group_id();        // 0..7
  const uint lane = get_sub_group_local_id();   // 0..15
  const uint g_half = lane >> 3;
  const uint q_local = q_chunk * 8u + sg_id;
  const bool q_active = (q_local < gqa_group);
  const uint h = h_kv * gqa_group + q_local;

  const uint seq_stride = pos0 + T;
  const uint total_blocks = (seq_stride + 3u) >> 2;
  const ulong ml_idx = ((ulong)(t * num_q_heads + h) * (ulong)num_splits) + (ulong)split_id;

  const uint anc_t = (t < 16u)
      ? (uint)unpack_qsa_tree_anc16(anc_lo0, anc_lo1, anc_lo2, anc_lo3, anc_hi0, anc_hi1, anc_hi2,
                                    anc_hi3, t)
      : 0u;
  if (anc_t == 0u) {
    if (q_active && lane == 0u) {
      split_ml[ml_idx] = (float2)(-3.402823466e+38f, 0.0f);
    }
    return;
  }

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

  const float q_scale = 0.0625f * 1.4426950408889634f;
  const ulong q_dim = (ulong)num_q_heads * 256ul;
  const ulong kv_dim_u32 = (ulong)num_kv_heads * 72ul;
  float4 q0 = (float4)(0.0f), q1 = (float4)(0.0f), q2 = (float4)(0.0f), q3 = (float4)(0.0f);
  if (q_active) {
    __global const float* qh = q + (ulong)t * q_dim + (ulong)h * 256ul;
    q0 = vload4(lane + 0u,  qh) * q_scale;
    q1 = vload4(lane + 16u, qh) * q_scale;
    q2 = vload4(lane + 32u, qh) * q_scale;
    q3 = vload4(lane + 48u, qh) * q_scale;
  }

  float4 a0 = (float4)(0.0f), a1 = (float4)(0.0f), a2 = (float4)(0.0f), a3 = (float4)(0.0f);
  float m_val = -3.402823466e+38f;
  float l_val = 0.0f;

  __local uint lK[2][4][72];
  __local uint lV[2][4][72];

  __global const uint* k_base_u = (__global const uint*)k_cache_q8g32 + (ulong)h_kv * 72ul;
  __global const uint* v_base_u = (__global const uint*)v_cache_q8g32 + (ulong)h_kv * 72ul;
  __global const uchar* mask = use_mask ? (visible_mask + (ulong)t * (ulong)seq_stride) : 0;
  const bool mask_u32 = (use_mask != 0u) && (((ulong)mask & 3ul) == 0ul);

  const uint load_row = sg_id & 3u;
  const bool load_v = (sg_id >= 4u);
  __global const uint* my_kv_base = load_v ? v_base_u : k_base_u;

  uint iter = 0u;
  uint blk = blk_start;
  const bool skip_empty_stripes = mask_u32 && (total_blocks > 1024u);
  bool at_stripe_start = true;
  while (blk < total_blocks) {
    if (skip_empty_stripes && at_stripe_start && stripe_end - blk == 8u &&
        ((ulong)blk * 4ul + 32ul) <= (ulong)pos0) {
      const uint8 w = vload8(0, ((__global const uint*)mask) + blk);
      if ((w.s0 | w.s1 | w.s2 | w.s3 | w.s4 | w.s5 | w.s6 | w.s7) == 0u) {
        blk = stripe_end + stride_skip;
        stripe_end = min(blk + 8u, total_blocks);
        continue;
      }
    }
    at_stripe_start = false;
    const uint cur_blk = blk;
    ++blk;
    if (blk == stripe_end) {
      blk += stride_skip;
      stripe_end = min(blk + 8u, total_blocks);
      at_stripe_start = true;
    }

    const uint p_base = cur_blk << 2;
    const uint blk_len = min(4u, seq_stride - p_base);

    uint cnt = 0u;
    uint my_p = 0u;
    if (p_base + 4u <= pos0) {
      if (!use_mask) {
        cnt = 4u;
        my_p = p_base + load_row;
      } else if (mask_u32) {
        const uint m4 = ((__global const uint*)mask)[cur_blk];
        if (m4 == 0u) continue;
        if (m4 == 0x01010101u) {
          cnt = 4u;
          my_p = p_base + load_row;
        } else {
          for (uint s = 0u; s < 4u; ++s) {
            if (mask[p_base + s] != 0) {
              if (load_row == cnt) my_p = p_base + s;
              ++cnt;
            }
          }
          if (cnt == 0u) continue;
        }
      } else {
        for (uint s = 0u; s < 4u; ++s) {
          if (mask[p_base + s] != 0) {
            if (load_row == cnt) my_p = p_base + s;
            ++cnt;
          }
        }
        if (cnt == 0u) continue;
      }
    } else {
      for (uint s = 0u; s < blk_len; ++s) {
        const uint p = p_base + s;
        const bool vis = (p < pos0)
            ? ((!use_mask) || (mask[p] != 0))
            : (((p - pos0) < 16u) && (((anc_t >> (p - pos0)) & 1u) != 0u));
        if (vis) {
          if (load_row == cnt) my_p = p;
          ++cnt;
        }
      }
      if (cnt == 0u) continue;
    }

    const uint cbuf = iter & 1u;
    if (load_row < cnt) {
      const ulong row_off = (ulong)my_p * kv_dim_u32;
      const uint4 b0 = intel_sub_group_block_read4(my_kv_base + row_off);
      __local uint* dst = load_v ? lV[cbuf][load_row] : lK[cbuf][load_row];
      intel_sub_group_block_write4(dst, b0);
      if (lane < 8u) {
        dst[64u + lane] = my_kv_base[row_off + 64ul + (ulong)lane];
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (q_active) {
      __attribute__((opencl_unroll_hint(1)))
      for (uint r = 0u; r < cnt; ++r) {
        const float sc = qk_dot_q8g32_slm(lK[cbuf][r], g_half, q0, q1, q2, q3);
        const float m_new = fmax(m_val, sc);
        const float alpha = (l_val > 0.0f) ? native_exp2(m_val - m_new) : 0.0f;
        const float pw = native_exp2(sc - m_new);
        l_val = fma(l_val, alpha, pw);
        m_val = m_new;

        const float4 al4 = (float4)(alpha);
        __local const uint* vr = lV[cbuf][r];
        const uint4 vb = intel_sub_group_block_read4(vr);
        {
          const float2 sm = convert_float2(as_half2(vr[64u + 0u + g_half]));
          a0 = fma((float4)(pw * sm.x), convert_float4(as_uchar4(vb.x)), fma(a0, al4, (float4)(pw * sm.y)));
        }
        {
          const float2 sm = convert_float2(as_half2(vr[64u + 2u + g_half]));
          a1 = fma((float4)(pw * sm.x), convert_float4(as_uchar4(vb.y)), fma(a1, al4, (float4)(pw * sm.y)));
        }
        {
          const float2 sm = convert_float2(as_half2(vr[64u + 4u + g_half]));
          a2 = fma((float4)(pw * sm.x), convert_float4(as_uchar4(vb.z)), fma(a2, al4, (float4)(pw * sm.y)));
        }
        {
          const float2 sm = convert_float2(as_half2(vr[64u + 6u + g_half]));
          a3 = fma((float4)(pw * sm.x), convert_float4(as_uchar4(vb.w)), fma(a3, al4, (float4)(pw * sm.y)));
        }
      }
    }
    ++iter;
  }

  if (q_active) {
    if (lane == 0u) {
      split_ml[ml_idx] = (float2)(m_val, l_val);
    }
    if (l_val > 0.0f) {
      __global float* dst_f = split_acc + ml_idx * 256ul;
      q8g32_store_acc4(dst_f, 0u, lane, a0);
      q8g32_store_acc4(dst_f, 1u, lane, a1);
      q8g32_store_acc4(dst_f, 2u, lane, a2);
      q8g32_store_acc4(dst_f, 3u, lane, a3);
    }
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_flash_decode_sg16_tree_kernel(__global const float* q,
                                                __global const float* gate,
                                                __global const half* k_cache_fp16,
                                                __global const half* v_cache_fp16,
                                                __global const uchar* visible_mask,
                                                __global float* attn_pregate_out,
                                                __global float* attn_gated_out,
                                                uint pos0,
                                                uint T,
                                                uint num_q_heads,
                                                uint num_kv_heads,
                                                uint head_dim,
                                                uint use_mask,
                                                uint anc_lo0,
                                                uint anc_lo1,
                                                uint anc_lo2,
                                                uint anc_lo3,
                                                uint anc_hi0,
                                                uint anc_hi1,
                                                uint anc_hi2,
                                                uint anc_hi3) {
  const uint wg = get_group_id(0);
  const uint lid = get_local_id(0);  // 0..15 (1 subgroup!)
  if (wg >= T * num_q_heads) return;
  const uint t = wg / num_q_heads;
  const uint h = wg % num_q_heads;
  const uint gqa_group = num_q_heads / num_kv_heads;
  const uint h_kv = h / gqa_group;
  const uint seq_stride = pos0 + T;
  const float scale = rsqrt((float)head_dim);

  const ulong q_dim = (ulong)num_q_heads * (ulong)head_dim;
  const ulong kv_dim = (ulong)num_kv_heads * (ulong)head_dim;
  __global const float* qh = q + (ulong)t * q_dim + (ulong)h * (ulong)head_dim;
  __global const float* gh = gate + (ulong)t * q_dim + (ulong)h * (ulong)head_dim;
  __global const uchar* mask = use_mask ? (visible_mask + (ulong)t * (ulong)seq_stride) : 0;

  const uint anc_t = (t < 16u)
      ? (uint)unpack_qsa_tree_anc16(anc_lo0, anc_lo1, anc_lo2, anc_lo3, anc_hi0, anc_hi1, anc_hi2,
                                    anc_hi3, t)
      : 0u;
  if (anc_t == 0u) {
    __global float* dst_pre = (attn_pregate_out != 0)
        ? (attn_pregate_out + (ulong)t * q_dim + (ulong)h * (ulong)head_dim)
        : 0;
    __global float* dst_gat = attn_gated_out + (ulong)t * q_dim + (ulong)h * (ulong)head_dim;
    for (uint d = lid; d < head_dim; d += 16u) {
      if (dst_pre != 0) dst_pre[d] = 0.0f;
      dst_gat[d] = 0.0f;
    }
    return;
  }

  float qreg[16];
  float acc[16];
  for (uint i = 0u; i < 16u; ++i) {
    const uint d = lid + i * 16u;
    qreg[i] = (d < head_dim) ? qh[d] : 0.0f;
    acc[i] = 0.0f;
  }
  float m_val = -3.402823466e+38f;
  float l_val = 0.0f;
  for (uint p = 0u; p < seq_stride; ++p) {
    if (p < pos0) {
      if (use_mask && mask[p] == 0) continue;
    } else {
      const uint tidx = p - pos0;
      if (tidx >= 16u || ((anc_t >> tidx) & 1u) == 0u) continue;
    }
    __global const half* kh = k_cache_fp16 + (ulong)p * kv_dim + (ulong)h_kv * (ulong)head_dim;
    __global const half* vh = v_cache_fp16 + (ulong)p * kv_dim + (ulong)h_kv * (ulong)head_dim;
    float part = 0.0f;
    for (uint i = 0u; i < 16u; ++i) {
      const uint d = lid + i * 16u;
      if (d < head_dim) part = fma(qreg[i], (float)kh[d], part);
    }
    const float sc = sub_group_reduce_add(part) * scale;
    const float m_new = fmax(m_val, sc);
    const float alpha = (l_val > 0.0f) ? exp(m_val - m_new) : 0.0f;
    const float pw = exp(sc - m_new);
    l_val = fma(l_val, alpha, pw);
    m_val = m_new;
    for (uint i = 0u; i < 16u; ++i) {
      const uint d = lid + i * 16u;
      if (d < head_dim) acc[i] = fma(pw, (float)vh[d], acc[i] * alpha);
    }
  }
  const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
  __global float* dst_pre = (attn_pregate_out != 0)
      ? (attn_pregate_out + (ulong)t * q_dim + (ulong)h * (ulong)head_dim)
      : 0;
  __global float* dst_gat = attn_gated_out + (ulong)t * q_dim + (ulong)h * (ulong)head_dim;
  for (uint i = 0u; i < 16u; ++i) {
    const uint d = lid + i * 16u;
    if (d < head_dim) {
      const float pre = acc[i] * inv_l;
      if (dst_pre != 0) dst_pre[d] = pre;
      dst_gat[d] = pre * sigmoid_f(gh[d]);
    }
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_flash_decode_sg16_tree_q8g32_kernel(__global const float* q,
                                                      __global const float* gate,
                                                      __global const uchar* k_cache_q8g32,
                                                      __global const uchar* v_cache_q8g32,
                                                      __global const uchar* visible_mask,
                                                      __global float* attn_pregate_out,
                                                      __global float* attn_gated_out,
                                                      uint pos0,
                                                      uint T,
                                                      uint num_q_heads,
                                                      uint num_kv_heads,
                                                      uint head_dim,
                                                      uint use_mask,
                                                      uint anc_lo0,
                                                      uint anc_lo1,
                                                      uint anc_lo2,
                                                      uint anc_lo3,
                                                      uint anc_hi0,
                                                      uint anc_hi1,
                                                      uint anc_hi2,
                                                      uint anc_hi3) {
  const uint wg = get_group_id(0);
  const uint t = wg / num_q_heads;
  const uint h = wg % num_q_heads;
  if (t >= T) return;

  const uint lid = get_sub_group_local_id();  // 0..15
  const uint gqa_group = num_q_heads / num_kv_heads;
  const uint h_kv = h / gqa_group;
  const uint seq_stride = pos0 + T;
  const float scale = rsqrt((float)head_dim);
  const uint num_groups = head_dim >> 5;

  const ulong q_dim = (ulong)num_q_heads * (ulong)head_dim;
  const ulong head_bytes = (ulong)head_dim + (ulong)num_groups * 4ul;
  const ulong kv_row_bytes = (ulong)num_kv_heads * head_bytes;
  __global const float* qh = q + (ulong)t * q_dim + (ulong)h * (ulong)head_dim;
  __global const float* gh = gate + (ulong)t * q_dim + (ulong)h * (ulong)head_dim;
  __global const uchar* mask = use_mask ? (visible_mask + (ulong)t * (ulong)seq_stride) : 0;

  const uint anc_t = (t < 16u)
      ? (uint)unpack_qsa_tree_anc16(anc_lo0, anc_lo1, anc_lo2, anc_lo3, anc_hi0, anc_hi1, anc_hi2,
                                    anc_hi3, t)
      : 0u;
  if (anc_t == 0u) {
    __global float* dst_pre = (attn_pregate_out != 0)
        ? (attn_pregate_out + (ulong)t * q_dim + (ulong)h * (ulong)head_dim)
        : 0;
    __global float* dst_gat = attn_gated_out + (ulong)t * q_dim + (ulong)h * (ulong)head_dim;
    for (uint d = lid; d < head_dim; d += 16u) {
      if (dst_pre != 0) dst_pre[d] = 0.0f;
      dst_gat[d] = 0.0f;
    }
    return;
  }

  float2 q_reg[8];
  float2 acc[8];
  for (uint g = 0u; g < num_groups; ++g) {
    q_reg[g] = vload2((g << 4) + lid, qh);
    acc[g] = (float2)(0.0f);
  }
  float m_val = -3.402823466e+38f;
  float l_val = 0.0f;

  for (uint p = 0u; p < seq_stride; ++p) {
    if (p < pos0) {
      if (use_mask && mask[p] == 0) continue;
    } else {
      const uint tidx = p - pos0;
      if (tidx >= 16u || ((anc_t >> tidx) & 1u) == 0u) continue;
    }
    const ulong kv_off = (ulong)p * kv_row_bytes + (ulong)h_kv * head_bytes;
    __global const uchar* kh = k_cache_q8g32 + kv_off;
    __global const half2* ksm = (__global const half2*)(kh + head_dim);
    float part = 0.0f;
    for (uint g = 0u; g < num_groups; ++g) {
      const float2 sm = convert_float2(ksm[g]);
      const float2 kv =
          fma(convert_float2(vload2((g << 4) + lid, kh)), (float2)(sm.x), (float2)(sm.y));
      part = fma(q_reg[g].x, kv.x, fma(q_reg[g].y, kv.y, part));
    }
    const float sc = sub_group_reduce_add(part) * scale;
    const float m_new = fmax(m_val, sc);
    const float alpha = (l_val > 0.0f) ? exp(m_val - m_new) : 0.0f;
    const float pw = exp(sc - m_new);
    l_val = fma(l_val, alpha, pw);
    m_val = m_new;

    __global const uchar* vh = v_cache_q8g32 + kv_off;
    __global const half2* vsm = (__global const half2*)(vh + head_dim);
    for (uint g = 0u; g < num_groups; ++g) {
      const float2 sm = convert_float2(vsm[g]);
      const float2 vv =
          fma(convert_float2(vload2((g << 4) + lid, vh)), (float2)(sm.x), (float2)(sm.y));
      acc[g] = fma((float2)(pw), vv, acc[g] * (float2)(alpha));
    }
  }

  const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
  __global float* dst_pre = (attn_pregate_out != 0)
      ? (attn_pregate_out + (ulong)t * q_dim + (ulong)h * (ulong)head_dim)
      : 0;
  __global float* dst_gat = attn_gated_out + (ulong)t * q_dim + (ulong)h * (ulong)head_dim;
  #pragma unroll
  for (uint g = 0u; g < 8u; ++g) {
    if (g < num_groups) {
      const float2 pre = acc[g] * (float2)(inv_l);
      const uint idx2 = (g << 4) + lid;
      if (dst_pre != 0) vstore2(pre, idx2, dst_pre);
      const float2 gv = vload2(idx2, gh);
      vstore2((float2)(pre.x * sigmoid_f(gv.x), pre.y * sigmoid_f(gv.y)), idx2, dst_gat);
    }
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_tree_kv_compact_kernel(__global uint* k_cache_u32,
                                         __global uint* v_cache_u32,
                                         __global ushort* idx_k_raw_fp16,
                                         uint pos0,
                                         uint path_lo,
                                         uint path_hi,
                                         uint commit_n,
                                         uint kv_row_u32,
                                         uint indexer_head_dim) {
  const uint col = get_global_id(0);
  const uint n_steps = min(commit_n, 16u);
  for (uint s = 0u; s < n_steps; ++s) {
    const uint word = (s < 8u) ? path_lo : path_hi;
    const uint shift = (s & 7u) << 2;
    const uint src_idx = (word >> shift) & 0xFu;
    if (src_idx == s) continue;
    const ulong src_row = (ulong)(pos0 + src_idx);
    const ulong dst_row = (ulong)(pos0 + s);
    if (col < kv_row_u32) {
      const ulong src_kv = src_row * (ulong)kv_row_u32 + (ulong)col;
      const ulong dst_kv = dst_row * (ulong)kv_row_u32 + (ulong)col;
      k_cache_u32[dst_kv] = k_cache_u32[src_kv];
      v_cache_u32[dst_kv] = v_cache_u32[src_kv];
    }
    if (idx_k_raw_fp16 != 0 && col < indexer_head_dim) {
      idx_k_raw_fp16[dst_row * (ulong)indexer_head_dim + (ulong)col] =
          idx_k_raw_fp16[src_row * (ulong)indexer_head_dim + (ulong)col];
    }
  }
}


// ============================================================================
// 11. ARCJet v1.4 T49 (Pillar 2) — Paged Address Helpers, FSA Query-Batched
//     XMX QSA (Q8g32 & FP16), Low-SLM (<=12 KiB) FP16 & INT8 XMX Indexer,
//     HISA 64-Tok Super-Block Coarse-to-Fine Selector, & M=4 Shared-KV Verify
// ============================================================================
#endif  // !ARCJET_QSA_FSA_ONLY

inline uint paged_kv_row(uint pos, __global const uint* page_table, uint pt_offset) {
  if (page_table == 0) return pos;
  return (page_table[pt_offset + (pos >> 6)] << 6) | (pos & 63u);
}

inline uint paged_pool_row(uint pool, __global const uint* page_table, uint pt_offset) {
  if (page_table == 0) return pool;
  return (page_table[pt_offset + (pool >> 4)] << 4) | (pool & 15u);
}

#ifndef ARCJET_QSA_FSA_ONLY
// --- 11a. FSA Stage 1: Exact 16-way sorted union of selected pool blocks per 16-query tile ---
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_fsa_build_union_kernel(__global const uint* __restrict__ selected_blocks,
                                         __global const uint* __restrict__ selected_counts,
                                         __global uint* __restrict__ union_blocks,
                                         __global ushort* __restrict__ union_qmask,
                                         __global uint* __restrict__ union_counts,
                                         uint pos0,
                                         uint T,
                                         uint kpool,
                                         uint max_blocks,
                                         uint max_union_blocks) {
  const uint qtile = get_group_id(0);
  const uint lane = get_sub_group_local_id();  // 0..15 = query token within tile
  const uint t = qtile * 16u + lane;
  const bool valid_t = (t < T);
  const uint n_pool = valid_t ? ((pos0 + t + 1u) / kpool) : 0u;
  const uint cnt = valid_t ? min(selected_counts[t], min(n_pool, max_blocks)) : 0u;
  __global const uint* sel_row = valid_t ? (selected_blocks + (ulong)t * (ulong)max_blocks) : 0;

  uint ptr = 0u;
  uint cur = (ptr < cnt) ? sel_row[0] : 0xFFFFFFFFu;
  while (cur < 0xFFFFFFFFu && cur >= n_pool) {
    ptr += 1u;
    cur = (ptr < cnt) ? sel_row[ptr] : 0xFFFFFFFFu;
  }

  __global uint* dst_b = union_blocks + (ulong)qtile * (ulong)max_union_blocks;
  __global ushort* dst_m = union_qmask + (ulong)qtile * (ulong)max_union_blocks;
  uint u_cnt = 0u;

  while (u_cnt < max_union_blocks) {
    const uint min_b = sub_group_reduce_min(cur);
    if (min_b == 0xFFFFFFFFu) break;
    const uint hit = (cur == min_b) ? (1u << lane) : 0u;
    const uint mask = sub_group_reduce_add(hit);
    if (lane == 0u) {
      dst_b[u_cnt] = min_b;
      dst_m[u_cnt] = (ushort)mask;
    }
    u_cnt += 1u;
    if (cur == min_b) {
      ptr += 1u;
      cur = (ptr < cnt) ? sel_row[ptr] : 0xFFFFFFFFu;
      while (cur < 0xFFFFFFFFu && cur >= n_pool) {
        ptr += 1u;
        cur = (ptr < cnt) ? sel_row[ptr] : 0xFFFFFFFFu;
      }
    }
  }
  if (lane == 0u) {
    union_counts[qtile] = u_cnt;
  }
}
#endif  // !ARCJET_QSA_FSA_ONLY

#if !defined(__OPENCL_VERSION__) || defined(ARCJET_BUILD_QSA_FSA_XMX)
// --- 11b. FSA Stage 2 (Q8g32): Query-Batched BM=8 GQA=8 XMX (dpas.8x8x16) QSA Prefill ---
// 32 SIMD8 SGs (256 threads): 4 M-tiles (2 tokens x 4 Q-heads = 8 rows) x 8 D-slices (32 dims).
// Peak ~78 GRFs/SG << 128 GRFs (ZERO private arrays, ZERO spills!), 18.75 KiB SLM, exact per-token
// causal+selected mask (consumes 16-tok union tiles split into 2 halves), and native 64-tok paged KV.
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void qsa_fsa_prefill_gqa8_xmx_q8g32_kernel(__global const float* __restrict__ q,
                                                    __global const float* __restrict__ gate,
                                                    __global const uchar* __restrict__ k_cache_q8g32,
                                                    __global const uchar* __restrict__ v_cache_q8g32,
                                                    __global const uint* __restrict__ union_blocks,
                                                    __global const ushort* __restrict__ union_qmask,
                                                    __global const uint* __restrict__ union_counts,
                                                    __global const uint* __restrict__ page_table,
                                                    uint pt_offset,
                                                    __global float* __restrict__ attn_pregate_out,
                                                    __global float* __restrict__ attn_gated_out,
                                                    uint pos0,
                                                    uint T,
                                                    uint num_q_heads,
                                                    uint num_kv_heads,
                                                    uint kpool,
                                                    uint max_union_blocks,
                                                    uint use_compact) {
#define FSA_LOAD_Q_WORD(DST_I, QT_V, QL_V, H_OFF)                                                   \
  do {                                                                                              \
    if ((QT_V) < T && (QL_V) < gqa_group) {                                                         \
      __global const float* _qp = q + (ulong)(QT_V) * q_dim + (ulong)(h_base + (H_OFF)) * 256ul + d2;\
      (DST_I) = as_int((half2)((half)_qp[0], (half)_qp[1]));                                        \
    } else {                                                                                        \
      (DST_I) = 0;                                                                                  \
    }                                                                                               \
  } while (0)
#define FSA_STORE_ROW(R_IDX, V0, V1, V2, V3)                                                        \
  do {                                                                                              \
    const uint _qt = t_base + sg_m * 2u + ((R_IDX) >> 2);                                           \
    const uint _ql = q_half * 4u + ((R_IDX) & 3u);                                                  \
    if (_qt < T && _ql < gqa_group) {                                                               \
      const ulong _ro = (ulong)_qt * q_dim + (ulong)(h_base + ((R_IDX) & 3u)) * 256ul;              \
      const float _lv = L_slm[sg_m][(R_IDX)];                                                       \
      const float _il = (_lv > 0.0f) ? (1.0f / _lv) : 0.0f;                                         \
      const uint _d0 = sg_d * 32u + lane;                                                           \
      { const float _v = (V0) * _il; if (attn_pregate_out != 0) attn_pregate_out[_ro + _d0] = _v;   \
        attn_gated_out[_ro + _d0] = _v * sigmoid_f(gate[_ro + _d0]); }                              \
      { const float _v = (V1) * _il; if (attn_pregate_out != 0) attn_pregate_out[_ro + _d0 + 8u] = _v; \
        attn_gated_out[_ro + _d0 + 8u] = _v * sigmoid_f(gate[_ro + _d0 + 8u]); }                    \
      { const float _v = (V2) * _il; if (attn_pregate_out != 0) attn_pregate_out[_ro + _d0 + 16u] = _v; \
        attn_gated_out[_ro + _d0 + 16u] = _v * sigmoid_f(gate[_ro + _d0 + 16u]); }                  \
      { const float _v = (V3) * _il; if (attn_pregate_out != 0) attn_pregate_out[_ro + _d0 + 24u] = _v; \
        attn_gated_out[_ro + _d0 + 24u] = _v * sigmoid_f(gate[_ro + _d0 + 24u]); }                  \
    }                                                                                               \
  } while (0)
  const uint gqa_group = num_q_heads / num_kv_heads;
  const uint q_halves = (gqa_group + 3u) >> 2;  // 2 for GQA=8 (4 Q-heads/WG)
  const uint n_qtiles8 = (T + 7u) >> 3;
  const uint wg = get_group_id(0);
  const uint qtile8 = wg % n_qtiles8;
  const uint tmp = wg / n_qtiles8;
  const uint q_half = tmp % q_halves;
  const uint h_kv = tmp / q_halves;
  if (h_kv >= num_kv_heads) return;

  const uint qtile16 = qtile8 >> 1;
  const uint q_sub_shift = (qtile8 & 1u) * 8u;

  __local uint KV_slm[32][64];    // 8 KiB: shared sequentially for K (16x256 f16) & V (16x256 f16)
  __local float S_slm[4][8][64];  // 8 KiB: 4 M-tiles x 8 D-slices x 8 rows x 8 keys
  __local float Sc_lo[4][64];     // 1 KiB: reduced s0 scores (eliminates sc_lo[8] GRF array)
  __local uint P_slm[4][64];      // 1 KiB: 4 M-tiles x 8 rows x 16 halfs (dpas A layout)
  __local float Alpha_slm[4][8];  // 128 B
  __local float M_slm[4][8];      // 128 B
  __local float L_slm[4][8];      // 128 B
  __local float P_row[4][16];     // 256 B: per-sg_m softmax row staging for uniform P_slm pack
  __local uint B_pos[16];         //  64 B: physical KV rows for current 16-token batch
  __local ushort B_mask[16];      //  32 B: 8-bit query-token mask per KV token in batch

  const uint sg = get_sub_group_id();          // 0..31
  const uint lane = get_sub_group_local_id();  // 0..7
  const uint sg_m = sg >> 3;                   // 0..3 -> 2 tokens x 4 heads = 8 Q-rows
  const uint sg_d = sg & 7u;                   // 0..7 -> 32 dims (d0 = sg_d * 32)
  const uint t_base = qtile8 * 8u;
  const uint t_tile_end = min(T, t_base + 8u);
  const uint h_base = h_kv * gqa_group + q_half * 4u;
  const ulong q_dim = (ulong)num_q_heads * 256ul;
  const ulong kv_row_bytes = (ulong)num_kv_heads * 288ul;
  const float scale = 0.0625f;  // rsqrt(256.0f)

  if (sg_d == 0u) {
    M_slm[sg_m][lane] = -3.402823466e+38f;
    L_slm[sg_m][lane] = 0.0f;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Only 4 float8 accumulators (32 GRFs total!) -> peak live ~78 GRFs << 128 GRFs (ZERO spills!)
  float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);

  const uint u_total = use_compact ? min(union_counts[qtile16], max_union_blocks) : 0u;
  const uint tail_start = use_compact ? (((pos0 + t_base + 1u) / kpool) * kpool) : 0u;
  const uint vis_max = pos0 + t_tile_end;
  const uint tail_len = (vis_max > tail_start) ? (vis_max - tail_start) : 0u;

  const uint n_union_batches = use_compact ? ((u_total + 3u) >> 2) : 0u;
  const uint n_tail_batches = (tail_len + 15u) >> 4;
  const uint total_batches = n_union_batches + n_tail_batches;

  __global const uint* ub_row = union_blocks + (ulong)qtile16 * (ulong)max_union_blocks;
  __global const ushort* um_row = union_qmask + (ulong)qtile16 * (ulong)max_union_blocks;

  for (uint batch = 0u; batch < total_batches; ++batch) {
    // 1. Populate 16 KV token positions & exact per-query 8-bit visibility masks
    if (sg == 0u) {
      for (uint rep = 0u; rep < 2u; ++rep) {
        const uint j = rep * 8u + lane;
        uint lpos = 0u;
        ushort qm = 0u;
        if (batch < n_union_batches) {
          const uint u_idx = batch * 4u + (j >> 2);
          if (u_idx < u_total) {
            const uint blk = ub_row[u_idx];
            lpos = blk * kpool + (j & 3u);
            qm = (ushort)((um_row[u_idx] >> q_sub_shift) & 0xFFu);
          }
        } else {
          const uint tb = batch - n_union_batches;
          const uint p = tail_start + tb * 16u + j;
          if (p < vis_max) {
            lpos = p;
            for (uint q_i = 0u; q_i < 8u; ++q_i) {
              const uint qt = t_base + q_i;
              if (qt < T) {
                const uint vis = pos0 + qt + 1u;
                if (use_compact) {
                  const uint np_q = vis / kpool;
                  if (p >= np_q * kpool && p < vis) qm |= (ushort)(1u << q_i);
                } else {
                  if (p < vis) qm |= (ushort)(1u << q_i);
                }
              }
            }
          }
        }
        B_pos[j] = (qm != 0u) ? paged_kv_row(lpos, page_table, pt_offset) : 0xFFFFFFFFu;
        B_mask[j] = qm;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 2. Stage 16 K rows (Q8g32 -> FP16) into KV_slm[k_grp*16 + kb][u*8 + k_col]
    {
      const uint k_idx = sg >> 1;      // 0..15
      const uint k_half = sg & 1u;     // 0: groups 0..3, 1: groups 4..7
      const uint k_grp = k_idx >> 3;   // 0..1
      const uint k_col = k_idx & 7u;   // 0..7
      const uint p_row = B_pos[k_idx];
      if (p_row != 0xFFFFFFFFu) {
        __global const uchar* kh = k_cache_q8g32 + (ulong)p_row * kv_row_bytes + (ulong)h_kv * 288ul;
        __global const half2* ksm = (__global const half2*)(kh + 256ul);
#ifdef __OPENCL_VERSION__
        __attribute__((opencl_unroll_hint(1)))
#endif
        for (uint g_loc = 0u; g_loc < 4u; ++g_loc) {
          const uint g = k_half * 4u + g_loc;
          const float2 sm = convert_float2(ksm[g]);
          const uint kb0 = g * 2u;
          const uchar2 c0 = vload2(g * 16u + lane, kh);
          const uchar2 c1 = vload2(g * 16u + 8u + lane, kh);
          const half2 h0 = (half2)((half)fma(sm.x, (float)c0.x, sm.y),
                                   (half)fma(sm.x, (float)c0.y, sm.y));
          const half2 h1 = (half2)((half)fma(sm.x, (float)c1.x, sm.y),
                                   (half)fma(sm.x, (float)c1.y, sm.y));
          KV_slm[k_grp * 16u + kb0 + 0u][lane * 8u + k_col] = as_uint(h0);
          KV_slm[k_grp * 16u + kb0 + 1u][lane * 8u + k_col] = as_uint(h1);
        }
      } else {
        for (uint g_loc = 0u; g_loc < 4u; ++g_loc) {
          const uint kb0 = (k_half * 4u + g_loc) * 2u;
          KV_slm[k_grp * 16u + kb0 + 0u][lane * 8u + k_col] = 0u;
          KV_slm[k_grp * 16u + kb0 + 1u][lane * 8u + k_col] = 0u;
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 3. Compute partial Q @ K^T over sg_d's 32 dims (2 K-blocks of 16) via dpas.8x8x16
    float8 s0 = (float8)(0.0f);
    float8 s1 = (float8)(0.0f);
    const uint qt0 = t_base + sg_m * 2u;
    const uint qt1 = qt0 + 1u;
    const uint ql0 = q_half * 4u;
    const uint d_off = sg_d * 32u;
    for (uint kb_loc = 0u; kb_loc < 2u; ++kb_loc) {
      const uint kb = sg_d * 2u + kb_loc;
      const uint d2 = d_off + kb_loc * 16u + lane * 2u;
      int qw0, qw1, qw2, qw3, qw4, qw5, qw6, qw7;
      FSA_LOAD_Q_WORD(qw0, qt0, ql0 + 0u, 0u);
      FSA_LOAD_Q_WORD(qw1, qt0, ql0 + 1u, 1u);
      FSA_LOAD_Q_WORD(qw2, qt0, ql0 + 2u, 2u);
      FSA_LOAD_Q_WORD(qw3, qt0, ql0 + 3u, 3u);
      FSA_LOAD_Q_WORD(qw4, qt1, ql0 + 0u, 0u);
      FSA_LOAD_Q_WORD(qw5, qt1, ql0 + 1u, 1u);
      FSA_LOAD_Q_WORD(qw6, qt1, ql0 + 2u, 2u);
      FSA_LOAD_Q_WORD(qw7, qt1, ql0 + 3u, 3u);
      const int8 qa = (int8)(qw0, qw1, qw2, qw3, qw4, qw5, qw6, qw7);
      s0 = intel_sub_group_f16_f16_matrix_mad_k16(qa, as_int8(intel_sub_group_block_read8(&KV_slm[0u + kb][0])), s0);
      s1 = intel_sub_group_f16_f16_matrix_mad_k16(qa, as_int8(intel_sub_group_block_read8(&KV_slm[16u + kb][0])), s1);
    }

    // 4. Reduce s0 (keys 0..7) across 8 D-slices into Sc_lo[sg_m]
    S_slm[sg_m][sg_d][0u * 8u + lane] = s0.s0;
    S_slm[sg_m][sg_d][1u * 8u + lane] = s0.s1;
    S_slm[sg_m][sg_d][2u * 8u + lane] = s0.s2;
    S_slm[sg_m][sg_d][3u * 8u + lane] = s0.s3;
    S_slm[sg_m][sg_d][4u * 8u + lane] = s0.s4;
    S_slm[sg_m][sg_d][5u * 8u + lane] = s0.s5;
    S_slm[sg_m][sg_d][6u * 8u + lane] = s0.s6;
    S_slm[sg_m][sg_d][7u * 8u + lane] = s0.s7;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg_d == 0u) {
      for (uint r = 0u; r < 8u; ++r) {
        const uint idx = r * 8u + lane;
        const float sum_a = (S_slm[sg_m][0][idx] + S_slm[sg_m][1][idx]) +
                            (S_slm[sg_m][2][idx] + S_slm[sg_m][3][idx]);
        const float sum_b = (S_slm[sg_m][4][idx] + S_slm[sg_m][5][idx]) +
                            (S_slm[sg_m][6][idx] + S_slm[sg_m][7][idx]);
        Sc_lo[sg_m][idx] = sum_a + sum_b;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Reduce s1 (keys 8..15) across 8 D-slices & stage V into KV_slm concurrently
    S_slm[sg_m][sg_d][0u * 8u + lane] = s1.s0;
    S_slm[sg_m][sg_d][1u * 8u + lane] = s1.s1;
    S_slm[sg_m][sg_d][2u * 8u + lane] = s1.s2;
    S_slm[sg_m][sg_d][3u * 8u + lane] = s1.s3;
    S_slm[sg_m][sg_d][4u * 8u + lane] = s1.s4;
    S_slm[sg_m][sg_d][5u * 8u + lane] = s1.s5;
    S_slm[sg_m][sg_d][6u * 8u + lane] = s1.s6;
    S_slm[sg_m][sg_d][7u * 8u + lane] = s1.s7;
    {
      const uint d_col = sg * 8u + lane;
      const uint g = sg >> 2;
#ifdef __OPENCL_VERSION__
      __attribute__((opencl_unroll_hint(1)))
#endif
      for (uint u = 0u; u < 8u; ++u) {
        const uint p0 = B_pos[u * 2u + 0u];
        const uint p1 = B_pos[u * 2u + 1u];
        float v0 = 0.0f, v1 = 0.0f;
        if (p0 != 0xFFFFFFFFu) {
          __global const uchar* vh = v_cache_q8g32 + (ulong)p0 * kv_row_bytes + (ulong)h_kv * 288ul;
          const float2 sm = convert_float2(((__global const half2*)(vh + 256ul))[g]);
          v0 = fma(sm.x, (float)vh[d_col], sm.y);
        }
        if (p1 != 0xFFFFFFFFu) {
          __global const uchar* vh = v_cache_q8g32 + (ulong)p1 * kv_row_bytes + (ulong)h_kv * 288ul;
          const float2 sm = convert_float2(((__global const half2*)(vh + 256ul))[g]);
          v1 = fma(sm.x, (float)vh[d_col], sm.y);
        }
        KV_slm[sg][u * 8u + lane] = as_uint((half2)((half)v0, (half)v1));
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 5. Online softmax over all 16 keys -> P_slm & Alpha_slm (computed by sg_d == 0)
    if (sg_d == 0u) {
      const ushort m_lo = B_mask[lane];
      const ushort m_hi = B_mask[8u + lane];
      for (uint r = 0u; r < 8u; ++r) {
        const uint q_loc = sg_m * 2u + (r >> 2);
        const uint q_bit = 1u << q_loc;
        const bool ok_lo = (m_lo & q_bit) != 0u;
        const bool ok_hi = (m_hi & q_bit) != 0u;
        const uint idx = r * 8u + lane;
        const float v_lo = ok_lo ? (Sc_lo[sg_m][idx] * scale) : -3.402823466e+38f;
        const float raw_hi =
            ((S_slm[sg_m][0][idx] + S_slm[sg_m][1][idx]) + (S_slm[sg_m][2][idx] + S_slm[sg_m][3][idx])) +
            ((S_slm[sg_m][4][idx] + S_slm[sg_m][5][idx]) + (S_slm[sg_m][6][idx] + S_slm[sg_m][7][idx]));
        const float v_hi = ok_hi ? (raw_hi * scale) : -3.402823466e+38f;
        const float bmax = sub_group_reduce_max(fmax(v_lo, v_hi));
        const float m_old = M_slm[sg_m][r];
        const float l_old = L_slm[sg_m][r];
        if (bmax > -3.0e+38f) {
          const float m_new = fmax(m_old, bmax);
          const float alpha = (l_old > 0.0f) ? exp(m_old - m_new) : 0.0f;
          const float p_lo = ok_lo ? exp(v_lo - m_new) : 0.0f;
          const float p_hi = ok_hi ? exp(v_hi - m_new) : 0.0f;
          const float l_add = sub_group_reduce_add(p_lo + p_hi);
          if (lane == 0u) {
            M_slm[sg_m][r] = m_new;
            L_slm[sg_m][r] = fma(l_old, alpha, l_add);
            Alpha_slm[sg_m][r] = alpha;
          }
          P_row[sg_m][lane] = p_lo;
          P_row[sg_m][8u + lane] = p_hi;
          sub_group_barrier(CLK_LOCAL_MEM_FENCE);
          P_slm[sg_m][r * 8u + lane] =
              as_uint((half2)((half)P_row[sg_m][lane * 2u], (half)P_row[sg_m][lane * 2u + 1u]));
          sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        } else {
          if (lane == 0u) Alpha_slm[sg_m][r] = 1.0f;
          P_slm[sg_m][r * 8u + lane] = 0u;
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 6. Rescale O[0..3] by Alpha_slm and run 4x dpas.8x8x16 for P @ V
    const float8 al = (float8)(Alpha_slm[sg_m][0], Alpha_slm[sg_m][1], Alpha_slm[sg_m][2], Alpha_slm[sg_m][3],
                               Alpha_slm[sg_m][4], Alpha_slm[sg_m][5], Alpha_slm[sg_m][6], Alpha_slm[sg_m][7]);
    o0 = o0 * al; o1 = o1 * al; o2 = o2 * al; o3 = o3 * al;

    const int8 pa = as_int8(intel_sub_group_block_read8(&P_slm[sg_m][0]));
    const uint vb = sg_d * 4u;
    o0 = intel_sub_group_f16_f16_matrix_mad_k16(pa, as_int8(intel_sub_group_block_read8(&KV_slm[vb + 0u][0])), o0);
    o1 = intel_sub_group_f16_f16_matrix_mad_k16(pa, as_int8(intel_sub_group_block_read8(&KV_slm[vb + 1u][0])), o1);
    o2 = intel_sub_group_f16_f16_matrix_mad_k16(pa, as_int8(intel_sub_group_block_read8(&KV_slm[vb + 2u][0])), o2);
    o3 = intel_sub_group_f16_f16_matrix_mad_k16(pa, as_int8(intel_sub_group_block_read8(&KV_slm[vb + 3u][0])), o3);
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  // 7. Fully unrolled epilogue (ZERO private arrays -> ZERO spills!)
  FSA_STORE_ROW(0u, o0.s0, o1.s0, o2.s0, o3.s0);
  FSA_STORE_ROW(1u, o0.s1, o1.s1, o2.s1, o3.s1);
  FSA_STORE_ROW(2u, o0.s2, o1.s2, o2.s2, o3.s2);
  FSA_STORE_ROW(3u, o0.s3, o1.s3, o2.s3, o3.s3);
  FSA_STORE_ROW(4u, o0.s4, o1.s4, o2.s4, o3.s4);
  FSA_STORE_ROW(5u, o0.s5, o1.s5, o2.s5, o3.s5);
  FSA_STORE_ROW(6u, o0.s6, o1.s6, o2.s6, o3.s6);
  FSA_STORE_ROW(7u, o0.s7, o1.s7, o2.s7, o3.s7);
#undef FSA_STORE_ROW
#undef FSA_LOAD_Q_WORD
}

// --- 11c. FSA Stage 2 (FP16): Query-Batched BM=8 GQA=8 XMX (dpas.8x8x16) QSA Prefill ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void qsa_fsa_prefill_gqa8_xmx_fp16_kernel(__global const float* __restrict__ q,
                                                   __global const float* __restrict__ gate,
                                                   __global const ushort* __restrict__ k_cache_fp16,
                                                   __global const ushort* __restrict__ v_cache_fp16,
                                                   __global const uint* __restrict__ union_blocks,
                                                   __global const ushort* __restrict__ union_qmask,
                                                   __global const uint* __restrict__ union_counts,
                                                   __global const uint* __restrict__ page_table,
                                                   uint pt_offset,
                                                   __global float* __restrict__ attn_pregate_out,
                                                   __global float* __restrict__ attn_gated_out,
                                                   uint pos0,
                                                   uint T,
                                                   uint num_q_heads,
                                                   uint num_kv_heads,
                                                   uint kpool,
                                                   uint max_union_blocks,
                                                   uint use_compact) {
#define FSA_LOAD_Q_WORD(DST_I, QT_V, QL_V, H_OFF)                                                   \
  do {                                                                                              \
    if ((QT_V) < T && (QL_V) < gqa_group) {                                                         \
      __global const float* _qp = q + (ulong)(QT_V) * q_dim + (ulong)(h_base + (H_OFF)) * 256ul + d2;\
      (DST_I) = as_int((half2)((half)_qp[0], (half)_qp[1]));                                        \
    } else {                                                                                        \
      (DST_I) = 0;                                                                                  \
    }                                                                                               \
  } while (0)
#define FSA_STORE_ROW(R_IDX, V0, V1, V2, V3)                                                        \
  do {                                                                                              \
    const uint _qt = t_base + sg_m * 2u + ((R_IDX) >> 2);                                           \
    const uint _ql = q_half * 4u + ((R_IDX) & 3u);                                                  \
    if (_qt < T && _ql < gqa_group) {                                                               \
      const ulong _ro = (ulong)_qt * q_dim + (ulong)(h_base + ((R_IDX) & 3u)) * 256ul;              \
      const float _lv = L_slm[sg_m][(R_IDX)];                                                       \
      const float _il = (_lv > 0.0f) ? (1.0f / _lv) : 0.0f;                                         \
      const uint _d0 = sg_d * 32u + lane;                                                           \
      { const float _v = (V0) * _il; if (attn_pregate_out != 0) attn_pregate_out[_ro + _d0] = _v;   \
        attn_gated_out[_ro + _d0] = _v * sigmoid_f(gate[_ro + _d0]); }                              \
      { const float _v = (V1) * _il; if (attn_pregate_out != 0) attn_pregate_out[_ro + _d0 + 8u] = _v; \
        attn_gated_out[_ro + _d0 + 8u] = _v * sigmoid_f(gate[_ro + _d0 + 8u]); }                    \
      { const float _v = (V2) * _il; if (attn_pregate_out != 0) attn_pregate_out[_ro + _d0 + 16u] = _v; \
        attn_gated_out[_ro + _d0 + 16u] = _v * sigmoid_f(gate[_ro + _d0 + 16u]); }                  \
      { const float _v = (V3) * _il; if (attn_pregate_out != 0) attn_pregate_out[_ro + _d0 + 24u] = _v; \
        attn_gated_out[_ro + _d0 + 24u] = _v * sigmoid_f(gate[_ro + _d0 + 24u]); }                  \
    }                                                                                               \
  } while (0)
  const uint gqa_group = num_q_heads / num_kv_heads;
  const uint q_halves = (gqa_group + 3u) >> 2;
  const uint n_qtiles8 = (T + 7u) >> 3;
  const uint wg = get_group_id(0);
  const uint qtile8 = wg % n_qtiles8;
  const uint tmp = wg / n_qtiles8;
  const uint q_half = tmp % q_halves;
  const uint h_kv = tmp / q_halves;
  if (h_kv >= num_kv_heads) return;

  const uint qtile16 = qtile8 >> 1;
  const uint q_sub_shift = (qtile8 & 1u) * 8u;

  __local uint KV_slm[32][64];
  __local float S_slm[4][8][64];
  __local float Sc_lo[4][64];
  __local uint P_slm[4][64];
  __local float Alpha_slm[4][8];
  __local float M_slm[4][8];
  __local float L_slm[4][8];
  __local float P_row[4][16];
  __local uint B_pos[16];
  __local ushort B_mask[16];

  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint sg_m = sg >> 3;
  const uint sg_d = sg & 7u;
  const uint t_base = qtile8 * 8u;
  const uint t_tile_end = min(T, t_base + 8u);
  const uint h_base = h_kv * gqa_group + q_half * 4u;
  const ulong q_dim = (ulong)num_q_heads * 256ul;
  const ulong kv_dim_u32 = (ulong)num_kv_heads * 128ul;
  const ulong kv_dim_f16 = (ulong)num_kv_heads * 256ul;
  const float scale = 0.0625f;

  if (sg_d == 0u) {
    M_slm[sg_m][lane] = -3.402823466e+38f;
    L_slm[sg_m][lane] = 0.0f;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);

  const uint u_total = use_compact ? min(union_counts[qtile16], max_union_blocks) : 0u;
  const uint tail_start = use_compact ? (((pos0 + t_base + 1u) / kpool) * kpool) : 0u;
  const uint vis_max = pos0 + t_tile_end;
  const uint tail_len = (vis_max > tail_start) ? (vis_max - tail_start) : 0u;

  const uint n_union_batches = use_compact ? ((u_total + 3u) >> 2) : 0u;
  const uint n_tail_batches = (tail_len + 15u) >> 4;
  const uint total_batches = n_union_batches + n_tail_batches;

  __global const uint* ub_row = union_blocks + (ulong)qtile16 * (ulong)max_union_blocks;
  __global const ushort* um_row = union_qmask + (ulong)qtile16 * (ulong)max_union_blocks;
  __global const uint* k_u32 = (__global const uint*)k_cache_fp16;

  for (uint batch = 0u; batch < total_batches; ++batch) {
    if (sg == 0u) {
      for (uint rep = 0u; rep < 2u; ++rep) {
        const uint j = rep * 8u + lane;
        uint lpos = 0u;
        ushort qm = 0u;
        if (batch < n_union_batches) {
          const uint u_idx = batch * 4u + (j >> 2);
          if (u_idx < u_total) {
            const uint blk = ub_row[u_idx];
            lpos = blk * kpool + (j & 3u);
            qm = (ushort)((um_row[u_idx] >> q_sub_shift) & 0xFFu);
          }
        } else {
          const uint tb = batch - n_union_batches;
          const uint p = tail_start + tb * 16u + j;
          if (p < vis_max) {
            lpos = p;
            for (uint q_i = 0u; q_i < 8u; ++q_i) {
              const uint qt = t_base + q_i;
              if (qt < T) {
                const uint vis = pos0 + qt + 1u;
                if (use_compact) {
                  const uint np_q = vis / kpool;
                  if (p >= np_q * kpool && p < vis) qm |= (ushort)(1u << q_i);
                } else {
                  if (p < vis) qm |= (ushort)(1u << q_i);
                }
              }
            }
          }
        }
        B_pos[j] = (qm != 0u) ? paged_kv_row(lpos, page_table, pt_offset) : 0xFFFFFFFFu;
        B_mask[j] = qm;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    {
      const uint k_idx = sg >> 1;
      const uint k_half = sg & 1u;
      const uint k_grp = k_idx >> 3;
      const uint k_col = k_idx & 7u;
      const uint p_row = B_pos[k_idx];
      if (p_row != 0xFFFFFFFFu) {
        __global const uint* kr = k_u32 + (ulong)p_row * kv_dim_u32 + (ulong)h_kv * 128ul;
        for (uint kb_loc = 0u; kb_loc < 8u; ++kb_loc) {
          const uint kb = k_half * 8u + kb_loc;
          KV_slm[k_grp * 16u + kb][lane * 8u + k_col] = kr[kb * 8u + lane];
        }
      } else {
        for (uint kb_loc = 0u; kb_loc < 8u; ++kb_loc) {
          KV_slm[k_grp * 16u + k_half * 8u + kb_loc][lane * 8u + k_col] = 0u;
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float8 s0 = (float8)(0.0f);
    float8 s1 = (float8)(0.0f);
    const uint qt0 = t_base + sg_m * 2u;
    const uint qt1 = qt0 + 1u;
    const uint ql0 = q_half * 4u;
    const uint d_off = sg_d * 32u;
    for (uint kb_loc = 0u; kb_loc < 2u; ++kb_loc) {
      const uint kb = sg_d * 2u + kb_loc;
      const uint d2 = d_off + kb_loc * 16u + lane * 2u;
      int qw0, qw1, qw2, qw3, qw4, qw5, qw6, qw7;
      FSA_LOAD_Q_WORD(qw0, qt0, ql0 + 0u, 0u);
      FSA_LOAD_Q_WORD(qw1, qt0, ql0 + 1u, 1u);
      FSA_LOAD_Q_WORD(qw2, qt0, ql0 + 2u, 2u);
      FSA_LOAD_Q_WORD(qw3, qt0, ql0 + 3u, 3u);
      FSA_LOAD_Q_WORD(qw4, qt1, ql0 + 0u, 0u);
      FSA_LOAD_Q_WORD(qw5, qt1, ql0 + 1u, 1u);
      FSA_LOAD_Q_WORD(qw6, qt1, ql0 + 2u, 2u);
      FSA_LOAD_Q_WORD(qw7, qt1, ql0 + 3u, 3u);
      const int8 qa = (int8)(qw0, qw1, qw2, qw3, qw4, qw5, qw6, qw7);
      s0 = intel_sub_group_f16_f16_matrix_mad_k16(qa, as_int8(intel_sub_group_block_read8(&KV_slm[0u + kb][0])), s0);
      s1 = intel_sub_group_f16_f16_matrix_mad_k16(qa, as_int8(intel_sub_group_block_read8(&KV_slm[16u + kb][0])), s1);
    }

    S_slm[sg_m][sg_d][0u * 8u + lane] = s0.s0;
    S_slm[sg_m][sg_d][1u * 8u + lane] = s0.s1;
    S_slm[sg_m][sg_d][2u * 8u + lane] = s0.s2;
    S_slm[sg_m][sg_d][3u * 8u + lane] = s0.s3;
    S_slm[sg_m][sg_d][4u * 8u + lane] = s0.s4;
    S_slm[sg_m][sg_d][5u * 8u + lane] = s0.s5;
    S_slm[sg_m][sg_d][6u * 8u + lane] = s0.s6;
    S_slm[sg_m][sg_d][7u * 8u + lane] = s0.s7;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg_d == 0u) {
      for (uint r = 0u; r < 8u; ++r) {
        const uint idx = r * 8u + lane;
        const float sum_a = (S_slm[sg_m][0][idx] + S_slm[sg_m][1][idx]) +
                            (S_slm[sg_m][2][idx] + S_slm[sg_m][3][idx]);
        const float sum_b = (S_slm[sg_m][4][idx] + S_slm[sg_m][5][idx]) +
                            (S_slm[sg_m][6][idx] + S_slm[sg_m][7][idx]);
        Sc_lo[sg_m][idx] = sum_a + sum_b;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    S_slm[sg_m][sg_d][0u * 8u + lane] = s1.s0;
    S_slm[sg_m][sg_d][1u * 8u + lane] = s1.s1;
    S_slm[sg_m][sg_d][2u * 8u + lane] = s1.s2;
    S_slm[sg_m][sg_d][3u * 8u + lane] = s1.s3;
    S_slm[sg_m][sg_d][4u * 8u + lane] = s1.s4;
    S_slm[sg_m][sg_d][5u * 8u + lane] = s1.s5;
    S_slm[sg_m][sg_d][6u * 8u + lane] = s1.s6;
    S_slm[sg_m][sg_d][7u * 8u + lane] = s1.s7;
    {
      const uint d_col = sg * 8u + lane;
      for (uint u = 0u; u < 8u; ++u) {
        const uint p0 = B_pos[u * 2u + 0u];
        const uint p1 = B_pos[u * 2u + 1u];
        const ushort h0 = (p0 != 0xFFFFFFFFu)
            ? v_cache_fp16[(ulong)p0 * kv_dim_f16 + (ulong)h_kv * 256ul + d_col] : 0u;
        const ushort h1 = (p1 != 0xFFFFFFFFu)
            ? v_cache_fp16[(ulong)p1 * kv_dim_f16 + (ulong)h_kv * 256ul + d_col] : 0u;
        KV_slm[sg][u * 8u + lane] = (uint)h0 | ((uint)h1 << 16);
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg_d == 0u) {
      const ushort m_lo = B_mask[lane];
      const ushort m_hi = B_mask[8u + lane];
      for (uint r = 0u; r < 8u; ++r) {
        const uint q_loc = sg_m * 2u + (r >> 2);
        const uint q_bit = 1u << q_loc;
        const bool ok_lo = (m_lo & q_bit) != 0u;
        const bool ok_hi = (m_hi & q_bit) != 0u;
        const uint idx = r * 8u + lane;
        const float v_lo = ok_lo ? (Sc_lo[sg_m][idx] * scale) : -3.402823466e+38f;
        const float raw_hi =
            ((S_slm[sg_m][0][idx] + S_slm[sg_m][1][idx]) + (S_slm[sg_m][2][idx] + S_slm[sg_m][3][idx])) +
            ((S_slm[sg_m][4][idx] + S_slm[sg_m][5][idx]) + (S_slm[sg_m][6][idx] + S_slm[sg_m][7][idx]));
        const float v_hi = ok_hi ? (raw_hi * scale) : -3.402823466e+38f;
        const float bmax = sub_group_reduce_max(fmax(v_lo, v_hi));
        const float m_old = M_slm[sg_m][r];
        const float l_old = L_slm[sg_m][r];
        if (bmax > -3.0e+38f) {
          const float m_new = fmax(m_old, bmax);
          const float alpha = (l_old > 0.0f) ? exp(m_old - m_new) : 0.0f;
          const float p_lo = ok_lo ? exp(v_lo - m_new) : 0.0f;
          const float p_hi = ok_hi ? exp(v_hi - m_new) : 0.0f;
          const float l_add = sub_group_reduce_add(p_lo + p_hi);
          if (lane == 0u) {
            M_slm[sg_m][r] = m_new;
            L_slm[sg_m][r] = fma(l_old, alpha, l_add);
            Alpha_slm[sg_m][r] = alpha;
          }
          P_row[sg_m][lane] = p_lo;
          P_row[sg_m][8u + lane] = p_hi;
          sub_group_barrier(CLK_LOCAL_MEM_FENCE);
          P_slm[sg_m][r * 8u + lane] =
              as_uint((half2)((half)P_row[sg_m][lane * 2u], (half)P_row[sg_m][lane * 2u + 1u]));
          sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        } else {
          if (lane == 0u) Alpha_slm[sg_m][r] = 1.0f;
          P_slm[sg_m][r * 8u + lane] = 0u;
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float8 al = (float8)(Alpha_slm[sg_m][0], Alpha_slm[sg_m][1], Alpha_slm[sg_m][2], Alpha_slm[sg_m][3],
                               Alpha_slm[sg_m][4], Alpha_slm[sg_m][5], Alpha_slm[sg_m][6], Alpha_slm[sg_m][7]);
    o0 = o0 * al; o1 = o1 * al; o2 = o2 * al; o3 = o3 * al;

    const int8 pa = as_int8(intel_sub_group_block_read8(&P_slm[sg_m][0]));
    const uint vb = sg_d * 4u;
    o0 = intel_sub_group_f16_f16_matrix_mad_k16(pa, as_int8(intel_sub_group_block_read8(&KV_slm[vb + 0u][0])), o0);
    o1 = intel_sub_group_f16_f16_matrix_mad_k16(pa, as_int8(intel_sub_group_block_read8(&KV_slm[vb + 1u][0])), o1);
    o2 = intel_sub_group_f16_f16_matrix_mad_k16(pa, as_int8(intel_sub_group_block_read8(&KV_slm[vb + 2u][0])), o2);
    o3 = intel_sub_group_f16_f16_matrix_mad_k16(pa, as_int8(intel_sub_group_block_read8(&KV_slm[vb + 3u][0])), o3);
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  FSA_STORE_ROW(0u, o0.s0, o1.s0, o2.s0, o3.s0);
  FSA_STORE_ROW(1u, o0.s1, o1.s1, o2.s1, o3.s1);
  FSA_STORE_ROW(2u, o0.s2, o1.s2, o2.s2, o3.s2);
  FSA_STORE_ROW(3u, o0.s3, o1.s3, o2.s3, o3.s3);
  FSA_STORE_ROW(4u, o0.s4, o1.s4, o2.s4, o3.s4);
  FSA_STORE_ROW(5u, o0.s5, o1.s5, o2.s5, o3.s5);
  FSA_STORE_ROW(6u, o0.s6, o1.s6, o2.s6, o3.s6);
  FSA_STORE_ROW(7u, o0.s7, o1.s7, o2.s7, o3.s7);
#undef FSA_STORE_ROW
#undef FSA_LOAD_Q_WORD
}
#endif  // !__OPENCL_VERSION__ || ARCJET_BUILD_QSA_FSA_XMX

#ifndef ARCJET_QSA_FSA_ONLY
// --- 11d. Low-SLM (12 KiB exact!) Single-Slice FP16 XMX Indexer Score Sweep (4x occupancy!) ---
// 8 SIMD8 SGs (64 threads): BM_Q = 8 tokens x 4 heads = 32 Q-rows; Q_slm=8 KiB + K_slm=4 KiB = 12 KiB!
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void qsa_indexer_scores_xmx_lowslm_prefill_kernel(__global const float* __restrict__ idx_q,
                                                           __global const ushort* __restrict__ idx_k_pool_fp16,
                                                           __global const uint* __restrict__ page_table,
                                                           uint pt_offset,
                                                           __global float* __restrict__ idx_scores,
                                                           uint pos0,
                                                           uint T,
                                                           uint indexer_head_dim,
                                                           uint kpool,
                                                           uint indexer_budget,
                                                           uint blocks_per_split) {
  const uint n_qtiles = (T + 7u) >> 3;
  const uint wg = get_group_id(0);
  const uint qtile = wg % n_qtiles;
  const uint split = wg / n_qtiles;
  const uint t_base = qtile * 8u;
  if (t_base >= T) return;

  const uint t_tile_end = min(T, t_base + 8u);
  const uint max_top_pools = indexer_budget / kpool;
  const uint n_pool_tile_max = (pos0 + t_tile_end) / kpool;
  if (n_pool_tile_max <= max_top_pools) return;

  const uint b_split_0 = split * blocks_per_split;
  const uint b_split_1 = min(b_split_0 + blocks_per_split, n_pool_tile_max);
  if (b_split_0 >= b_split_1) return;

  __local uint Q_slm[4][8][64];  //  8 KiB: [sg_q=0..3][kb=0..7][m*8 + lane]
  __local uint K_slm[2][8][64];  //  4 KiB: [sg_k=0..1][kb=0..7][lane*8 + k_col] -> 12.0 KiB total!

  const uint sg = get_sub_group_id();          // 0..7 (lsz=64)
  const uint lane = get_sub_group_local_id();  // 0..7
  const uint seq_stride = pos0 + T;
  const uint pool_stride = (seq_stride / kpool) + 1u;
  const float scale = rsqrt((float)indexer_head_dim);

  // Each of 8 SGs loads 4 query rows out of 32 (8 tokens x 4 heads)
  for (uint r = 0u; r < 4u; ++r) {
    const uint q_row = sg * 4u + r;
    const uint q_tok = t_base + (q_row >> 2);
    const uint q_head = q_row & 3u;
    const uint sg_q_dst = q_row >> 3;
    const uint m_dst = q_row & 7u;
    const bool q_active = (q_tok < T) && (((pos0 + q_tok + 1u) / kpool) > max_top_pools);
    __global const float* iq_row =
        q_active ? (idx_q + (ulong)q_tok * 512ul + (ulong)q_head * 128ul) : 0;
    for (uint kb = 0u; kb < 8u; ++kb) {
      uint w = 0u;
      if (q_active) {
        const uint d0 = kb * 16u + lane * 2u;
        w = as_uint((half2)((half)iq_row[d0], (half)iq_row[d0 + 1u]));
      }
      Q_slm[sg_q_dst][kb][m_dst * 8u + lane] = w;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  const uint sg_q = sg >> 1;  // 0..3 -> t0 = t_base + 2*sg_q, t1 = t0 + 1
  const uint sg_k = sg & 1u;  // 0..1 -> 8 keys each
  const uint t0 = t_base + sg_q * 2u;
  const uint t1 = t0 + 1u;
  const uint n_pool0 = (t0 < T) ? ((pos0 + t0 + 1u) / kpool) : 0u;
  const uint n_pool1 = (t1 < T) ? ((pos0 + t1 + 1u) / kpool) : 0u;
  const uint b_lim0 = (t0 < T && n_pool0 > max_top_pools) ? min(b_split_1, n_pool0) : 0u;
  const uint b_lim1 = (t1 < T && n_pool1 > max_top_pools) ? min(b_split_1, n_pool1) : 0u;
  __global float* scores0 = (b_lim0 > 0u) ? (idx_scores + (ulong)t0 * (ulong)pool_stride) : 0;
  __global float* scores1 = (b_lim1 > 0u) ? (idx_scores + (ulong)t1 * (ulong)pool_stride) : 0;
  __global const uint* kpool_u32 = (__global const uint*)idx_k_pool_fp16;

  for (uint b16 = b_split_0; b16 < b_split_1; b16 += 16u) {
    // Each of 8 SGs loads 2 pooled keys (16 keys total)
    for (uint rep = 0u; rep < 2u; ++rep) {
      const uint k_local = rep * 8u + sg;
      const uint b_load = b16 + k_local;
      const uint k_grp = k_local >> 3;
      const uint k_col = k_local & 7u;
      if (b_load < b_split_1) {
        const uint p_pool = paged_pool_row(b_load, page_table, pt_offset);
        __global const uint* kp = kpool_u32 + (ulong)p_pool * 64ul;
        for (uint kb = 0u; kb < 8u; ++kb) {
          K_slm[k_grp][kb][lane * 8u + k_col] = kp[kb * 8u + lane];
        }
      } else {
        for (uint kb = 0u; kb < 8u; ++kb) {
          K_slm[k_grp][kb][lane * 8u + k_col] = 0u;
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float8 c = (float8)(0.0f);
    for (uint kb = 0u; kb < 8u; ++kb) {
      const int8 b = as_int8(intel_sub_group_block_read8(&K_slm[sg_k][kb][0]));
      const int8 a = as_int8(intel_sub_group_block_read8(&Q_slm[sg_q][kb][0]));
      c = intel_sub_group_f16_f16_matrix_mad_k16(a, b, c);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint b_out = b16 + sg_k * 8u + lane;
    if (b_out < b_lim0) {
      scores0[b_out] = (fmax(c.s0, 0.0f) + fmax(c.s1, 0.0f) + fmax(c.s2, 0.0f) + fmax(c.s3, 0.0f)) * scale;
    }
    if (b_out < b_lim1) {
      scores1[b_out] = (fmax(c.s4, 0.0f) + fmax(c.s5, 0.0f) + fmax(c.s6, 0.0f) + fmax(c.s7, 0.0f)) * scale;
    }
  }
}

// --- 11e. Quantized INT8 idx_k_pool builder & 6.2 KiB SLM INT8 dpas.8x8x32 Indexer (4x XMX!) ---
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_indexer_k_pool_i8_kernel(__global const ushort* __restrict__ idx_k_pool_fp16,
                                           __global const uint* __restrict__ page_table,
                                           uint pt_offset,
                                           __global char* __restrict__ idx_k_pool_i8,
                                           __global ushort* __restrict__ idx_k_pool_i8_scale,
                                           uint pool_start,
                                           uint num_pools,
                                           uint indexer_head_dim) {
  const uint idx = get_group_id(0);
  if (idx >= num_pools) return;
  const uint lane = get_sub_group_local_id();  // 0..15
  const uint b_log = pool_start + idx;
  const uint p_pool = paged_pool_row(b_log, page_table, pt_offset);

  __global const ushort* src = idx_k_pool_fp16 + (ulong)p_pool * (ulong)indexer_head_dim;
  __global char* dst = idx_k_pool_i8 + (ulong)p_pool * (ulong)indexer_head_dim;

  float vals[8];
  float local_max = 0.0f;
  const uint n_chunks = indexer_head_dim >> 4;  // 8 for head_dim=128
  for (uint c = 0u; c < n_chunks; ++c) {
    const float v = u16_to_f32(src[c * 16u + lane]);
    vals[c] = v;
    local_max = fmax(local_max, fabs(v));
  }
  const float rmax = sub_group_reduce_max(local_max);
  const half h_sc = (half)((rmax > 0.0f) ? (rmax * (1.0f / 127.0f)) : 0.0f);
  const float f_sc = (float)h_sc;
  const float inv = (f_sc > 0.0f) ? (1.0f / f_sc) : 0.0f;
  if (lane == 0u) idx_k_pool_i8_scale[p_pool] = as_ushort(h_sc);
  for (uint c = 0u; c < n_chunks; ++c) {
    const float q = clamp(vals[c] * inv, -127.0f, 127.0f);
    const char4 q4 = convert_char4_sat_rte((float4)(q, 0.0f, 0.0f, 0.0f));
    dst[c * 16u + lane] = q4.x;
  }
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void qsa_indexer_scores_i8_xmx_prefill_kernel(__global const float* __restrict__ idx_q,
                                                       __global const char* __restrict__ idx_k_pool_i8,
                                                       __global const ushort* __restrict__ idx_k_pool_i8_scale,
                                                       __global const uint* __restrict__ page_table,
                                                       uint pt_offset,
                                                       __global float* __restrict__ idx_scores,
                                                       uint pos0,
                                                       uint T,
                                                       uint indexer_head_dim,
                                                       uint kpool,
                                                       uint indexer_budget,
                                                       uint blocks_per_split) {
  const uint n_qtiles = (T + 7u) >> 3;
  const uint wg = get_group_id(0);
  const uint qtile = wg % n_qtiles;
  const uint split = wg / n_qtiles;
  const uint t_base = qtile * 8u;
  if (t_base >= T) return;

  const uint t_tile_end = min(T, t_base + 8u);
  const uint max_top_pools = indexer_budget / kpool;
  const uint n_pool_tile_max = (pos0 + t_tile_end) / kpool;
  if (n_pool_tile_max <= max_top_pools) return;

  const uint b_split_0 = split * blocks_per_split;
  const uint b_split_1 = min(b_split_0 + blocks_per_split, n_pool_tile_max);
  if (b_split_0 >= b_split_1) return;

  __local uint Q_i8[4][4][64];  // 4 KiB: [sg_q=0..3][kb32=0..3][m*8 + u]
  __local uint K_i8[2][4][64];  // 2 KiB: [sg_k=0..1][kb32=0..3][u*8 + k_col]
  __local float Q_sc[32];       // 128 B
  __local float K_sc[16];       //  64 B -> 6.2 KiB SLM total!

  const uint sg = get_sub_group_id();          // 0..7
  const uint lane = get_sub_group_local_id();  // 0..7
  const uint seq_stride = pos0 + T;
  const uint pool_stride = (seq_stride / kpool) + 1u;
  const float scale = rsqrt((float)indexer_head_dim);

  // Quantize 32 query rows -> Q_i8 + Q_sc (each SG handles 4 rows)
  for (uint r = 0u; r < 4u; ++r) {
    const uint q_row = sg * 4u + r;
    const uint q_tok = t_base + (q_row >> 2);
    const uint q_head = q_row & 3u;
    const uint sg_q_dst = q_row >> 3;
    const uint m_dst = q_row & 7u;
    const bool q_active = (q_tok < T) && (((pos0 + q_tok + 1u) / kpool) > max_top_pools);
    __global const float* iq_row =
        q_active ? (idx_q + (ulong)q_tok * 512ul + (ulong)q_head * 128ul) : 0;

    float4 v0 = (float4)(0.0f), v1 = (float4)(0.0f), v2 = (float4)(0.0f), v3 = (float4)(0.0f);
    if (q_active) {
      v0 = vload4(0u * 8u + lane, iq_row);
      v1 = vload4(1u * 8u + lane, iq_row);
      v2 = vload4(2u * 8u + lane, iq_row);
      v3 = vload4(3u * 8u + lane, iq_row);
    }
    const float4 vmax4 = fmax(fmax(fabs(v0), fabs(v1)), fmax(fabs(v2), fabs(v3)));
    const float rmax = sub_group_reduce_max(fmax(fmax(vmax4.x, vmax4.y), fmax(vmax4.z, vmax4.w)));
    const float sc = (rmax > 0.0f) ? (rmax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
    if (lane == 0u) Q_sc[q_row] = sc * scale;
    Q_i8[sg_q_dst][0][m_dst * 8u + lane] = as_uint(convert_char4_sat_rte(v0 * inv));
    Q_i8[sg_q_dst][1][m_dst * 8u + lane] = as_uint(convert_char4_sat_rte(v1 * inv));
    Q_i8[sg_q_dst][2][m_dst * 8u + lane] = as_uint(convert_char4_sat_rte(v2 * inv));
    Q_i8[sg_q_dst][3][m_dst * 8u + lane] = as_uint(convert_char4_sat_rte(v3 * inv));
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  const uint sg_q = sg >> 1;
  const uint sg_k = sg & 1u;
  const uint t0 = t_base + sg_q * 2u;
  const uint t1 = t0 + 1u;
  const uint n_pool0 = (t0 < T) ? ((pos0 + t0 + 1u) / kpool) : 0u;
  const uint n_pool1 = (t1 < T) ? ((pos0 + t1 + 1u) / kpool) : 0u;
  const uint b_lim0 = (t0 < T && n_pool0 > max_top_pools) ? min(b_split_1, n_pool0) : 0u;
  const uint b_lim1 = (t1 < T && n_pool1 > max_top_pools) ? min(b_split_1, n_pool1) : 0u;
  __global float* scores0 = (b_lim0 > 0u) ? (idx_scores + (ulong)t0 * (ulong)pool_stride) : 0;
  __global float* scores1 = (b_lim1 > 0u) ? (idx_scores + (ulong)t1 * (ulong)pool_stride) : 0;
  __global const uint* kpool_u32 = (__global const uint*)idx_k_pool_i8;
  const float8 qsc8 = (float8)(Q_sc[sg_q * 8u + 0u], Q_sc[sg_q * 8u + 1u], Q_sc[sg_q * 8u + 2u], Q_sc[sg_q * 8u + 3u],
                               Q_sc[sg_q * 8u + 4u], Q_sc[sg_q * 8u + 5u], Q_sc[sg_q * 8u + 6u], Q_sc[sg_q * 8u + 7u]);

  for (uint b16 = b_split_0; b16 < b_split_1; b16 += 16u) {
    for (uint rep = 0u; rep < 2u; ++rep) {
      const uint k_local = rep * 8u + sg;
      const uint b_load = b16 + k_local;
      const uint k_grp = k_local >> 3;
      const uint k_col = k_local & 7u;
      if (b_load < b_split_1) {
        const uint p_pool = paged_pool_row(b_load, page_table, pt_offset);
        __global const uint* kp = kpool_u32 + (ulong)p_pool * 32ul;
        if (lane == 0u) K_sc[k_local] = u16_to_f32(idx_k_pool_i8_scale[p_pool]);
        for (uint kb = 0u; kb < 4u; ++kb) {
          K_i8[k_grp][kb][lane * 8u + k_col] = kp[kb * 8u + lane];
        }
      } else {
        if (lane == 0u) K_sc[k_local] = 0.0f;
        for (uint kb = 0u; kb < 4u; ++kb) {
          K_i8[k_grp][kb][lane * 8u + k_col] = 0u;
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int8 acc = (int8)(0);
    for (uint kb = 0u; kb < 4u; ++kb) {
      const int8 b = as_int8(intel_sub_group_block_read8(&K_i8[sg_k][kb][0]));
      const int8 a = as_int8(intel_sub_group_block_read8(&Q_i8[sg_q][kb][0]));
      acc = intel_sub_group_i8_i8_matrix_mad_k32(a, b, acc);
    }
    const float ksc = K_sc[sg_k * 8u + lane];
    barrier(CLK_LOCAL_MEM_FENCE);

    const float8 c = convert_float8(acc) * (qsc8 * ksc);
    const uint b_out = b16 + sg_k * 8u + lane;
    if (b_out < b_lim0) {
      scores0[b_out] = fmax(c.s0, 0.0f) + fmax(c.s1, 0.0f) + fmax(c.s2, 0.0f) + fmax(c.s3, 0.0f);
    }
    if (b_out < b_lim1) {
      scores1[b_out] = fmax(c.s4, 0.0f) + fmax(c.s5, 0.0f) + fmax(c.s6, 0.0f) + fmax(c.s7, 0.0f);
    }
  }
}

// --- 11f. HISA 64-Token Coarse Super-Block Pool Builder + 2-Stage Coarse-to-Fine Selector ---
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_hisa_build_superpool_kernel(__global const ushort* __restrict__ idx_k_pool_fp16,
                                              __global const uint* __restrict__ page_table,
                                              uint pt_offset,
                                              __global ushort* __restrict__ super_k_fp16,
                                              __global float* __restrict__ super_rmax,
                                              uint super_start,
                                              uint num_super,
                                              uint indexer_head_dim) {
  const uint idx = get_group_id(0);
  if (idx >= num_super) return;
  const uint lane = get_sub_group_local_id();  // 0..15
  const uint s_log = super_start + idx;
  const uint n_chunks = indexer_head_dim >> 4;  // 8 for head_dim=128

  float mean_v[8];
  for (uint c = 0u; c < n_chunks; ++c) mean_v[c] = 0.0f;

  for (uint r = 0u; r < 16u; ++r) {
    const uint p_pool = paged_pool_row(s_log * 16u + r, page_table, pt_offset);
    __global const ushort* kp = idx_k_pool_fp16 + (ulong)p_pool * (ulong)indexer_head_dim;
    for (uint c = 0u; c < n_chunks; ++c) {
      mean_v[c] += u16_to_f32(kp[c * 16u + lane]);
    }
  }
  __global ushort* dst = super_k_fp16 + (ulong)s_log * (ulong)indexer_head_dim;
  for (uint c = 0u; c < n_chunks; ++c) {
    mean_v[c] *= 0.0625f;
    dst[c * 16u + lane] = f32_to_u16(mean_v[c]);
  }

  float rmax = 0.0f;
  for (uint r = 0u; r < 16u; ++r) {
    const uint p_pool = paged_pool_row(s_log * 16u + r, page_table, pt_offset);
    __global const ushort* kp = idx_k_pool_fp16 + (ulong)p_pool * (ulong)indexer_head_dim;
    float sq = 0.0f;
    for (uint c = 0u; c < n_chunks; ++c) {
      const float diff = u16_to_f32(kp[c * 16u + lane]) - mean_v[c];
      sq = fma(diff, diff, sq);
    }
    const float nrm = sqrt(sub_group_reduce_add(sq));
    rmax = fmax(rmax, nrm);
  }
  if (lane == 0u) super_rmax[s_log] = rmax;
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_hisa_coarse_select_kernel(__global const float* __restrict__ idx_q,
                                            __global const ushort* __restrict__ super_k_fp16,
                                            __global const float* __restrict__ super_rmax,
                                            __global uint* __restrict__ coarse_sel,
                                            __global uint* __restrict__ coarse_cnt,
                                            uint pos0,
                                            uint T,
                                            uint indexer_head_dim,
                                            uint kpool,
                                            uint coarse_budget) {
  const uint t = get_group_id(0);
  if (t >= T) return;
  const uint lid = get_local_id(0);            // 0..63 (4 SIMD16 SGs)
  const uint sg_id = get_sub_group_id();       // 0..3
  const uint lane = get_sub_group_local_id();  // 0..15

  const uint n_pool = (pos0 + t + 1u) / kpool;
  const uint n_super = n_pool >> 4;
  __global uint* dst = coarse_sel + (ulong)t * (ulong)coarse_budget;

  if (n_super <= coarse_budget) {
    for (uint s = lid; s < n_super; s += 64u) dst[s] = s;
    if (lid == 0u) coarse_cnt[t] = n_super;
    return;
  }

  __local float q_slm[4][128];  // 2 KiB
  __local float q_nrm_sum[1];
  __local uint top_s[256];      // 1 KiB (coarse_budget <= 256)
  __local float top_v[256];     // 1 KiB
  __local float sg_best_v[4];

  const float scale = rsqrt((float)indexer_head_dim);
  __global const float* iq = idx_q + (ulong)t * 512ul;
  float h_sq = 0.0f;
  for (uint d = lane; d < indexer_head_dim; d += 16u) {
    const float v = iq[sg_id * 128u + d];
    q_slm[sg_id][d] = v;
    h_sq = fma(v, v, h_sq);
  }
  const float h_nrm = sqrt(sub_group_reduce_add(h_sq));
  if (lane == 0u) sg_best_v[sg_id] = h_nrm;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lid == 0u) {
    q_nrm_sum[0] = (sg_best_v[0] + sg_best_v[1] + sg_best_v[2] + sg_best_v[3]) * scale;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Score super-blocks using Cauchy-Schwarz upper bound: sum_h ReLU(q_h . mean_s) + 0.5 * sum_h ||q_h|| * rmax_s
  const float qns = q_nrm_sum[0];
  const uint keep_k = min(coarse_budget, 128u);
  const uint recency = min(4u, keep_k);
  const uint rec_start = n_super - recency;
  const uint select_k = keep_k - recency;

  // Initialize selected set via iterative argmax over super-blocks (n_super <= ~3125 at 200K!)
  // First score all super-blocks into a small iterative scan: each SG computes 1 super-block/step?
  // Even faster: keep a bitset or score array? We can run exact top-K in 1 pass using a tiny
  // per-thread candidate heap, or parallel argmax for select_k steps with 64 threads!
  // Better: compute coarse scores ONCE into top_v? No, n_super can be 3125; use 64 threads where
  // each thread evaluates its strided super-blocks in a local sorted top-4? Wait: select_k <= 252,
  // 252 / 64 = 4 candidates per thread -> 1 single pass over super-blocks!
  uint cand_s[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
  float cand_v[4] = {-1.0f, -1.0f, -1.0f, -1.0f};
  for (uint s = lid; s < rec_start; s += 64u) {
    __global const ushort* sk = super_k_fp16 + (ulong)s * (ulong)indexer_head_dim;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (uint d = 0u; d < indexer_head_dim; ++d) {
      const float kv = u16_to_f32(sk[d]);
      d0 = fma(q_slm[0][d], kv, d0);
      d1 = fma(q_slm[1][d], kv, d1);
      d2 = fma(q_slm[2][d], kv, d2);
      d3 = fma(q_slm[3][d], kv, d3);
    }
    const float sc = (fmax(d0, 0.0f) + fmax(d1, 0.0f) + fmax(d2, 0.0f) + fmax(d3, 0.0f)) * scale +
                     0.5f * qns * super_rmax[s];
    // Insert into thread's top-4 (descending sc, ascending s tie-break)
    if (sc > cand_v[3] || (sc == cand_v[3] && s < cand_s[3])) {
      cand_v[3] = sc;
      cand_s[3] = s;
      for (int i = 2; i >= 0; --i) {
        if (cand_v[i + 1] > cand_v[i] || (cand_v[i + 1] == cand_v[i] && cand_s[i + 1] < cand_s[i])) {
          const float tv = cand_v[i]; cand_v[i] = cand_v[i + 1]; cand_v[i + 1] = tv;
          const uint ts = cand_s[i]; cand_s[i] = cand_s[i + 1]; cand_s[i + 1] = ts;
        }
      }
    }
  }
  for (uint i = 0u; i < 4u; ++i) {
    top_s[lid * 4u + i] = cand_s[i];
    top_v[lid * 4u + i] = cand_v[i];
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Thread 0 picks top `select_k` out of the 256 thread-local top-4 candidates + `recency` newest
  if (lid == 0u) {
    uint out_n = 0u;
    for (uint k = 0u; k < select_k; ++k) {
      int best_i = -1;
      float best_v = -2.0f;
      uint best_s = 0xFFFFFFFFu;
      for (uint i = 0u; i < 256u; ++i) {
        const uint s = top_s[i];
        if (s == 0xFFFFFFFFu) continue;
        const float v = top_v[i];
        if (v > best_v || (v == best_v && s < best_s)) {
          best_v = v;
          best_s = s;
          best_i = (int)i;
        }
      }
      if (best_i < 0) break;
      dst[out_n++] = best_s;
      top_s[best_i] = 0xFFFFFFFFu;
    }
    for (uint r = 0u; r < recency; ++r) {
      dst[out_n++] = rec_start + r;
    }
    // Sort selected super-block IDs ascending
    for (uint i = 1u; i < out_n; ++i) {
      const uint key = dst[i];
      int j = (int)i - 1;
      while (j >= 0 && dst[j] > key) {
        dst[j + 1] = dst[j];
        j -= 1;
      }
      dst[j + 1] = key;
    }
    coarse_cnt[t] = out_n;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_hisa_fine_select_compact_kernel(__global const float* __restrict__ idx_q,
                                                  __global const ushort* __restrict__ idx_k_pool_fp16,
                                                  __global const uint* __restrict__ page_table,
                                                  uint pt_offset,
                                                  __global const uint* __restrict__ coarse_sel,
                                                  __global const uint* __restrict__ coarse_cnt,
                                                  __global uint* __restrict__ selected_blocks,
                                                  __global uint* __restrict__ selected_counts,
                                                  uint pos0,
                                                  uint T,
                                                  uint indexer_head_dim,
                                                  uint kpool,
                                                  uint indexer_budget,
                                                  uint coarse_budget) {
  const uint t = get_group_id(0);
  if (t >= T) return;
  const uint lid = get_local_id(0);            // 0..63 (4 SIMD16 SGs)
  const uint sg_id = get_sub_group_id();       // 0..3
  const uint lane = get_sub_group_local_id();  // 0..15

  const uint n_pool = (pos0 + t + 1u) / kpool;
  const uint max_top = indexer_budget / kpool;
  __global uint* dst = selected_blocks + (ulong)t * (ulong)max_top;

  if (n_pool <= max_top) {
    for (uint b = lid; b < n_pool; b += 64u) dst[b] = b;
    if (lid == 0u) selected_counts[t] = n_pool;
    return;
  }

  // Total SLM: 2 KiB (q_slm) + 0.5 KiB (c_slm) + 8.0625 KiB (cand_k) + 1 KiB (hist) = 11.56 KiB <= 12 KiB!
  __local float q_slm[4][128];   // 2,048 B
  __local uint c_slm[128];       //   512 B (staged coarse super-block IDs; b(idx) computed on the fly)
  __local uint cand_k[2064];     // 8,256 B (up to 128*16 + 15 = 2063 fine candidates)
  __local uint hist[256];        // 1,024 B

  __global const float* iq = idx_q + (ulong)t * 512ul;
  for (uint d = lane; d < indexer_head_dim; d += 16u) {
    q_slm[sg_id][d] = iq[sg_id * 128u + d];
  }
  const uint cb_cap = min(coarse_budget, 128u);
  const uint c_cnt = min(coarse_cnt[t], cb_cap);
  const uint n_super = n_pool >> 4;
  const uint tail_pools = n_pool - (n_super << 4);
  const uint n_cand = min(c_cnt * 16u + tail_pools, 2064u);
  __global const uint* c_row = coarse_sel + (ulong)t * (ulong)coarse_budget;
  for (uint i = lid; i < c_cnt; i += 64u) {
    c_slm[i] = c_row[i];
  }
  const float scale = rsqrt((float)indexer_head_dim);
  barrier(CLK_LOCAL_MEM_FENCE);

  // Score all `n_cand` candidate fine pools into cand_k (each thread scores strided candidates)
  for (uint idx = lid; idx < n_cand; idx += 64u) {
    const uint b = (idx < c_cnt * 16u) ? (c_slm[idx >> 4] * 16u + (idx & 15u))
                                       : ((n_super << 4) + (idx - c_cnt * 16u));
    const uint p_pool = paged_pool_row(b, page_table, pt_offset);
    __global const ushort* kp = idx_k_pool_fp16 + (ulong)p_pool * (ulong)indexer_head_dim;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (uint d = 0u; d < indexer_head_dim; ++d) {
      const float kv = u16_to_f32(kp[d]);
      d0 = fma(q_slm[0][d], kv, d0);
      d1 = fma(q_slm[1][d], kv, d1);
      d2 = fma(q_slm[2][d], kv, d2);
      d3 = fma(q_slm[3][d], kv, d3);
    }
    const float sc = (fmax(d0, 0.0f) + fmax(d1, 0.0f) + fmax(d2, 0.0f) + fmax(d3, 0.0f)) * scale;
    cand_k[idx] = float_to_sortable_u32(sc);
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Exact 4-pass MSB byte radix selection of the `max_top`-th largest sortable u32 key
  uint prefix = 0u;
  uint remain = min(max_top, n_cand);
  for (int pass = 3; pass >= 0; --pass) {
    const uint shift = (uint)pass * 8u;
    for (uint i = lid; i < 256u; i += 64u) hist[i] = 0u;
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint mask = (pass == 3) ? 0u : (~0u << ((uint)(pass + 1) * 8u));
    for (uint idx = lid; idx < n_cand; idx += 64u) {
      const uint k = cand_k[idx];
      if ((k & mask) == prefix) {
        const uint bucket = (k >> shift) & 0xFFu;
        atomic_inc((volatile __local uint*)&hist[bucket]);
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0u) {
      uint acc = 0u;
      for (int b = 255; b >= 0; --b) {
        const uint c = hist[b];
        if (acc + c >= remain) {
          hist[0] = (uint)b;
          hist[1] = remain - acc;
          break;
        }
        acc += c;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    prefix |= (hist[0] << shift);
    remain = hist[1];
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  // Emit exact top-`max_top` blocks (strictly > prefix, plus `remain` ascending-index ties == prefix)
  // Since `c_slm` is sorted ascending, `b(idx)` is ALREADY strictly sorted ascending!
  if (lid == 0u) {
    uint out_n = 0u;
    uint ties_left = remain;
    const uint limit = min(max_top, n_cand);
    for (uint idx = 0u; idx < n_cand && out_n < limit; ++idx) {
      const uint k = cand_k[idx];
      const uint b = (idx < c_cnt * 16u) ? (c_slm[idx >> 4] * 16u + (idx & 15u))
                                         : ((n_super << 4) + (idx - c_cnt * 16u));
      if (k > prefix) {
        dst[out_n++] = b;
      } else if (k == prefix && ties_left > 0u) {
        dst[out_n++] = b;
        ties_left -= 1u;
      }
    }
    selected_counts[t] = out_n;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}

// --- 11g. M=2..5 Shared-KV Multi-Query Verify Kernel (SIMD8, 1x KV sweep instead of 4x!) ---
// Launches `num_kv_heads * q_chunks * num_splits` WGs (NOT multiplied by T!), with `T * 8` SIMD8
// subgroups per WG (`128..320` threads for M=2..5). Each SG owns 1 `(t, h_local)` pair:
// 32 GRFs Q + 32 GRFs A + ~24 temps = ~88 GRFs << 128 GRFs (ZERO spills!), 2.25 KiB SLM!
// Writes directly into existing `split_acc` / `split_ml` layout for `qsa_flash_decode_gqa8_reduce_kernel`.
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void qsa_flash_verify_gqa8_split_q8g32_kernel(__global const float* __restrict__ q,
                                                       __global const uchar* __restrict__ k_cache_q8g32,
                                                       __global const uchar* __restrict__ v_cache_q8g32,
                                                       __global const uchar* __restrict__ visible_mask,
                                                       __global const uint* __restrict__ page_table,
                                                       uint pt_offset,
                                                       __global float* __restrict__ split_acc,
                                                       __global float2* __restrict__ split_ml,
                                                       uint pos0,
                                                       uint T,
                                                       uint num_q_heads,
                                                       uint num_kv_heads,
                                                       uint num_splits,
                                                       uint use_mask) {
  const uint gqa_group = num_q_heads / num_kv_heads;
  const uint q_chunks = (gqa_group + 7u) >> 3;
  const uint wg = get_group_id(0);
  const uint q_chunk = wg % q_chunks;
  const uint tmp = wg / q_chunks;
  const uint h_kv = tmp % num_kv_heads;
  const uint split_id = tmp / num_kv_heads;
  if (split_id >= num_splits) return;

  __local uint slm_kv_u32[8][72];  // 2.25 KiB: rows 0..3 = K, rows 4..7 = V

  const uint sg = get_sub_group_id();          // 0 .. T*8 - 1
  const uint lane = get_sub_group_local_id();  // 0..7
  const uint lid = get_local_id(0);
  const uint lsz = get_local_size(0);
  const uint t = sg >> 3;
  const uint h_sg = sg & 7u;
  const uint q_local = q_chunk * 8u + h_sg;
  const bool q_active = (t < T) && (q_local < gqa_group);
  const uint h = h_kv * gqa_group + q_local;

  const uint seq_stride = pos0 + T;
  const uint vis_t = pos0 + t + 1u;
  const uint max_vis = pos0 + T;
  const uint total_blocks = (max_vis + 3u) >> 2;
  const ulong ml_idx = ((ulong)(t * num_q_heads + h) * (ulong)num_splits) + (ulong)split_id;

  uint blk_start = 0u, stripe_end = 0u, stride_skip = 0u;
  if (total_blocks <= 1024u) {
    blk_start = (split_id * total_blocks) / num_splits;
    stripe_end = ((split_id + 1u) * total_blocks) / num_splits;
    stride_skip = total_blocks;
    if (blk_start >= stripe_end) {
      if (q_active && lane == 0u) split_ml[ml_idx] = (float2)(-3.402823466e+38f, 0.0f);
      return;
    }
  } else {
    blk_start = split_id * 8u;
    if (blk_start >= total_blocks) {
      if (q_active && lane == 0u) split_ml[ml_idx] = (float2)(-3.402823466e+38f, 0.0f);
      return;
    }
    stripe_end = min(blk_start + 8u, total_blocks);
    stride_skip = (num_splits - 1u) * 8u;
  }

  const float q_scale = 0.0625f * 1.4426950408889634f;
  const ulong q_dim = (ulong)num_q_heads * 256ul;
  const ulong kv_dim_u32 = (ulong)num_kv_heads * 72ul;
  float4 qv[8];
  float4 av[8];
  for (uint g = 0u; g < 8u; ++g) {
    av[g] = (float4)(0.0f);
    qv[g] = (float4)(0.0f);
  }
  if (q_active) {
    __global const float* qh = q + (ulong)t * q_dim + (ulong)h * 256ul;
    for (uint g = 0u; g < 8u; ++g) {
      qv[g] = vload4(g * 8u + lane, qh) * q_scale;
    }
  }

  __global const uint* k_u32 = (__global const uint*)k_cache_q8g32;
  __global const uint* v_u32 = (__global const uint*)v_cache_q8g32;
  __global const uchar* vmask_t = (use_mask && q_active) ? (visible_mask + (ulong)t * (ulong)seq_stride) : 0;
  // 4-byte-aligned mask rows: base + row stride divisible by 4 -> load one u32 per 4-token block.
  const bool mask_u32 = (use_mask != 0u) && (((ulong)visible_mask & 3ul) == 0ul) &&
                        ((seq_stride & 3u) == 0u);
  const uint mask_row_u32 = seq_stride >> 2;
  const bool mask_stripe_skip = use_mask && mask_u32 && (total_blocks > 1024u);

  float m_val = -3.402823466e+38f;
  float l_val = 0.0f;

  uint blk = blk_start;
  while (blk < total_blocks) {
    // Long-context striped path: skip an entire 8-block stripe when every row's mask word is zero
    // and the stripe is fully below pos0 + 1 (in range for all T rows). Uniform across the WG.
    if (mask_stripe_skip && (stripe_end - blk) == 8u &&
        ((ulong)stripe_end * 4ul) <= (ulong)(pos0 + 1u)) {
      uint stripe_any = 0u;
      for (uint qt = 0u; qt < T && stripe_any == 0u; ++qt) {
        const ulong wbase = (ulong)qt * (ulong)mask_row_u32 + (ulong)blk;
        for (uint k = 0u; k < 8u; ++k) {
          if (((__global const uint*)visible_mask)[wbase + (ulong)k] != 0u) {
            stripe_any = 1u;
            break;
          }
        }
      }
      if (stripe_any == 0u) {
        blk = stripe_end + stride_skip;
        stripe_end = min(blk + 8u, total_blocks);
        continue;
      }
    }

    const uint base_p = blk << 2;
    // Uniform block-level check: every thread reads the same mask data, so a fully pruned block
    // skips the SLM load, both barriers and the attention math (exact mask semantics preserved).
    uint need_blk = 1u;
    if (use_mask) {
      uint any_m = 0u;
      if (mask_u32) {
        for (uint qt = 0u; qt < T && any_m == 0u; ++qt) {
          const uint row_vis = pos0 + qt + 1u;
          if (blk < (row_vis >> 2)) {
            const ulong woff = (ulong)qt * (ulong)mask_row_u32 + (ulong)blk;
            if (((__global const uint*)visible_mask)[woff] != 0u) any_m = 1u;
          } else if (base_p < row_vis) {
            const ulong moff = (ulong)qt * (ulong)seq_stride + (ulong)base_p;
            for (uint r = 0u; r < 4u; ++r) {
              if (base_p + r < row_vis && visible_mask[moff + (ulong)r] != 0u) any_m = 1u;
            }
          }
        }
      } else {
        for (uint qt = 0u; qt < T && any_m == 0u; ++qt) {
          const uint row_vis = pos0 + qt + 1u;
          if (base_p >= row_vis) continue;
          const ulong moff = (ulong)qt * (ulong)seq_stride + (ulong)base_p;
          for (uint r = 0u; r < 4u; ++r) {
            if (base_p + r < row_vis && visible_mask[moff + (ulong)r] != 0u) any_m = 1u;
          }
        }
      }
      need_blk = any_m;
    }

    if (need_blk) {
      // Collaboratively load 4 K rows + 4 V rows (8 * 72 = 576 uints) ONCE across all T*8 SGs!
      for (uint idx = lid; idx < 576u; idx += lsz) {
        const uint row_slot = idx / 72u;   // 0..3 = K, 4..7 = V
        const uint w_off = idx % 72u;
        const uint r = row_slot & 3u;
        const uint lp = base_p + r;
        uint val = 0u;
        if (lp < max_vis) {
          const uint pp = paged_kv_row(lp, page_table, pt_offset);
          const ulong src_off = (ulong)pp * kv_dim_u32 + (ulong)h_kv * 72ul + w_off;
          val = (row_slot < 4u) ? k_u32[src_off] : v_u32[src_off];
        }
        slm_kv_u32[row_slot][w_off] = val;
      }
      barrier(CLK_LOCAL_MEM_FENCE);

      if (q_active) {
        for (uint r = 0u; r < 4u; ++r) {
          const uint lp = base_p + r;
          if (lp >= vis_t) continue;
          if (use_mask && vmask_t[lp] == 0u) continue;

          float part = 0.0f;
          for (uint g = 0u; g < 8u; ++g) {
            const float2 sm = convert_float2(as_half2(slm_kv_u32[r][64u + g]));
            const float4 kv = convert_float4(as_uchar4(slm_kv_u32[r][g * 8u + lane]));
            const float4 qg = qv[g];
            const float d = fma(qg.x, kv.x, fma(qg.y, kv.y, fma(qg.z, kv.z, qg.w * kv.w)));
            part = fma(sm.x, d, fma(sm.y, (qg.x + qg.y) + (qg.z + qg.w), part));
          }
          const float sc = sub_group_reduce_add(part);
          const float m_new = fmax(m_val, sc);
          const float alpha = (l_val > 0.0f) ? native_exp2(m_val - m_new) : 0.0f;
          const float pw = native_exp2(sc - m_new);
          l_val = fma(l_val, alpha, pw);
          m_val = m_new;
          const float4 al4 = (float4)(alpha);
          for (uint g = 0u; g < 8u; ++g) {
            const float2 sm = convert_float2(as_half2(slm_kv_u32[r + 4u][64u + g]));
            const float4 vv = convert_float4(as_uchar4(slm_kv_u32[r + 4u][g * 8u + lane]));
            av[g] = fma((float4)(pw * sm.x), vv, fma(av[g], al4, (float4)(pw * sm.y)));
          }
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }

    blk += 1u;
    if (blk >= stripe_end) {
      blk += stride_skip;
      stripe_end = min(blk + 8u, total_blocks);
    }
  }

  if (q_active) {
    if (lane == 0u) split_ml[ml_idx] = (float2)(m_val, l_val);
    if (l_val > 0.0f) {
      __global float* dst = split_acc + ml_idx * 256ul;
      for (uint g = 0u; g < 8u; ++g) {
        const uint e = g * 32u + lane * 4u;
        dst[q8g32_acc_slot(e + 0u)] = av[g].x;
        dst[q8g32_acc_slot(e + 1u)] = av[g].y;
        dst[q8g32_acc_slot(e + 2u)] = av[g].z;
        dst[q8g32_acc_slot(e + 3u)] = av[g].w;
      }
    }
  }
}


// ============================================================================
// 12. ARCJet v1.4 T49 (Pillar 3) — 64-Token Paged KV Kernels, In-Register
//     32-Point FWHT for Q8g32, and Native QAT NVFP4 (E2M1 + E4M3 g16) Kernels
// ============================================================================

inline float2 fwht32_sg16(float2 v, uint lane) {
  // Stage 0 (stride 1, intra-lane)
  v = (float2)(v.x + v.y, v.x - v.y);
  // Stages 1..4 (strides 2, 4, 8, 16 via intel_sub_group_shuffle_xor)
  #pragma unroll
  for (uint bit = 1u; bit <= 8u; bit <<= 1) {
    const float px = intel_sub_group_shuffle_xor(v.x, bit);
    const float py = intel_sub_group_shuffle_xor(v.y, bit);
    const bool hi = (lane & bit) != 0u;
    v.x = hi ? (px - v.x) : (v.x + px);
    v.y = hi ? (py - v.y) : (v.y + py);
  }
  return v * 0.17677669529663689f;  // 1 / sqrt(32)
}

// --- 12a. Paged 64-tok FP16 QKV Prepare ---
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_prepare_qkv_paged_kernel(__global const float* q_gate_raw,
                                           __global const float* k_raw,
                                           __global const float* v_raw,
                                           __global const float* q_norm,
                                           __global const float* k_norm,
                                           __global float* q_out,
                                           __global float* gate_out,
                                           __global ushort* k_cache_fp16,
                                           __global ushort* v_cache_fp16,
                                           __global const uint* page_table,
                                           uint pt_offset,
                                           __global float* debug_q_normed,
                                           __global float* debug_k_normed,
                                           uint pos0,
                                           uint T,
                                           uint num_q_heads,
                                           uint num_kv_heads,
                                           uint head_dim,
                                           uint rotary_dim,
                                           float rope_theta,
                                           float eps) {
  const uint wg = get_group_id(0);
  const uint lid = get_local_id(0);
  const uint tq = T * num_q_heads;
  const uint n_pairs = rotary_dim >> 1;
  __local float sg_sums[4];

  if (wg < tq) {
    const uint t = wg / num_q_heads;
    const uint h = wg % num_q_heads;
    const uint pos = pos0 + t;
    const ulong q_dim = (ulong)num_q_heads * (ulong)head_dim;
    __global const float* src_q = q_gate_raw + (ulong)t * 2ul * q_dim + (ulong)h * 2ul * (ulong)head_dim;
    __global const float* src_g = src_q + (ulong)head_dim;
    __global float* dst_q = q_out + (ulong)t * q_dim + (ulong)h * (ulong)head_dim;
    __global float* dst_g = gate_out + (ulong)t * q_dim + (ulong)h * (ulong)head_dim;
    __global float* dbg_q = (debug_q_normed != 0) ? (debug_q_normed + (ulong)t * q_dim + (ulong)h * (ulong)head_dim) : 0;

    float sq = 0.0f;
    for (uint d = lid; d < head_dim; d += 64u) {
      const float v = src_q[d];
      sq = fma(v, v, sq);
      dst_g[d] = src_g[d];
    }
    const float total = wg_reduce_sum_64_sg16(sq, sg_sums);
    const float inv_rms = rsqrt(total / (float)head_dim + eps);
    for (uint j = lid; j < n_pairs; j += 64u) {
      const float x0 = src_q[j] * inv_rms * q_norm[j];
      const float x1 = src_q[j + n_pairs] * inv_rms * q_norm[j + n_pairs];
      if (dbg_q != 0) { dbg_q[j] = x0; dbg_q[j + n_pairs] = x1; }
      float r0, r1;
      rope_neox_pair(x0, x1, j, rotary_dim, pos, rope_theta, &r0, &r1);
      dst_q[j] = r0;
      dst_q[j + n_pairs] = r1;
    }
    for (uint d = rotary_dim + lid; d < head_dim; d += 64u) {
      const float v = src_q[d] * inv_rms * q_norm[d];
      if (dbg_q != 0) dbg_q[d] = v;
      dst_q[d] = v;
    }
  } else {
    const uint local_wg = wg - tq;
    if (local_wg >= T * num_kv_heads) return;
    const uint t = local_wg / num_kv_heads;
    const uint h = local_wg % num_kv_heads;
    const uint pos = pos0 + t;
    const uint phys_pos = paged_kv_row(pos, page_table, pt_offset);
    const ulong kv_dim = (ulong)num_kv_heads * (ulong)head_dim;
    __global const float* src_k = k_raw + (ulong)t * kv_dim + (ulong)h * (ulong)head_dim;
    __global const float* src_v = v_raw + (ulong)t * kv_dim + (ulong)h * (ulong)head_dim;
    __global ushort* dst_k = k_cache_fp16 + (ulong)phys_pos * kv_dim + (ulong)h * (ulong)head_dim;
    __global ushort* dst_v = v_cache_fp16 + (ulong)phys_pos * kv_dim + (ulong)h * (ulong)head_dim;
    __global float* dbg_k = (debug_k_normed != 0) ? (debug_k_normed + (ulong)t * kv_dim + (ulong)h * (ulong)head_dim) : 0;

    float sq = 0.0f;
    for (uint d = lid; d < head_dim; d += 64u) {
      const float v = src_k[d];
      sq = fma(v, v, sq);
      dst_v[d] = f32_to_u16(src_v[d]);
    }
    const float total = wg_reduce_sum_64_sg16(sq, sg_sums);
    const float inv_rms = rsqrt(total / (float)head_dim + eps);
    for (uint j = lid; j < n_pairs; j += 64u) {
      const float x0 = src_k[j] * inv_rms * k_norm[j];
      const float x1 = src_k[j + n_pairs] * inv_rms * k_norm[j + n_pairs];
      if (dbg_k != 0) { dbg_k[j] = x0; dbg_k[j + n_pairs] = x1; }
      float r0, r1;
      rope_neox_pair(x0, x1, j, rotary_dim, pos, rope_theta, &r0, &r1);
      dst_k[j] = f32_to_u16(r0);
      dst_k[j + n_pairs] = f32_to_u16(r1);
    }
    for (uint d = rotary_dim + lid; d < head_dim; d += 64u) {
      const float v = src_k[d] * inv_rms * k_norm[d];
      if (dbg_k != 0) dbg_k[d] = v;
      dst_k[d] = f32_to_u16(v);
    }
  }
}

// --- 12b. Paged 64-tok Q8g32 QKV Prepare with optional in-register 32-pt FWHT ---
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_prepare_qkv_q8g32_paged_kernel(__global const float* q_gate_raw,
                                                 __global const float* k_raw,
                                                 __global const float* v_raw,
                                                 __global const float* q_norm,
                                                 __global const float* k_norm,
                                                 __global float* q_out,
                                                 __global float* gate_out,
                                                 __global uchar* k_cache_q8g32,
                                                 __global uchar* v_cache_q8g32,
                                                 __global const uint* page_table,
                                                 uint pt_offset,
                                                 __global float* debug_q_normed,
                                                 __global float* debug_k_normed,
                                                 uint pos0,
                                                 uint T,
                                                 uint num_q_heads,
                                                 uint num_kv_heads,
                                                 uint head_dim,
                                                 uint rotary_dim,
                                                 float rope_theta,
                                                 float eps,
                                                 uint use_fwht) {
  const uint wg = get_group_id(0);
  const uint lid = get_local_id(0);
  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint tq = T * num_q_heads;
  const uint n_pairs = rotary_dim >> 1;
  const uint num_groups = head_dim >> 5;

  __local float sg_sums[4];
  __local float row_slm[256];

  if (wg < tq) {
    const uint t = wg / num_q_heads;
    const uint h = wg % num_q_heads;
    const uint pos = pos0 + t;
    const ulong q_dim = (ulong)num_q_heads * (ulong)head_dim;
    __global const float* src_q = q_gate_raw + (ulong)t * 2ul * q_dim + (ulong)h * 2ul * (ulong)head_dim;
    __global const float* src_g = src_q + (ulong)head_dim;
    __global float* dst_q = q_out + (ulong)t * q_dim + (ulong)h * (ulong)head_dim;
    __global float* dst_g = gate_out + (ulong)t * q_dim + (ulong)h * (ulong)head_dim;
    __global float* dbg_q = (debug_q_normed != 0) ? (debug_q_normed + (ulong)t * q_dim + (ulong)h * (ulong)head_dim) : 0;

    float sq = 0.0f;
    for (uint d = lid; d < head_dim; d += 64u) {
      const float v = src_q[d];
      if (head_dim <= 256u) row_slm[d] = v;
      sq = fma(v, v, sq);
      dst_g[d] = src_g[d];
    }
    const float total = wg_reduce_sum_64_sg16(sq, sg_sums);
    const float inv_rms = rsqrt(total / (float)head_dim + eps);

    for (uint j = lid; j < n_pairs; j += 64u) {
      const float qj0 = (head_dim <= 256u) ? row_slm[j] : src_q[j];
      const float qj1 = (head_dim <= 256u) ? row_slm[j + n_pairs] : src_q[j + n_pairs];
      const float x0 = qj0 * inv_rms * q_norm[j];
      const float x1 = qj1 * inv_rms * q_norm[j + n_pairs];
      if (dbg_q != 0) { dbg_q[j] = x0; dbg_q[j + n_pairs] = x1; }
      float r0, r1;
      rope_neox_pair(x0, x1, j, rotary_dim, pos, rope_theta, &r0, &r1);
      if (use_fwht) {
        row_slm[j] = r0;
        row_slm[j + n_pairs] = r1;
      } else {
        dst_q[j] = r0;
        dst_q[j + n_pairs] = r1;
      }
    }
    for (uint d = rotary_dim + lid; d < head_dim; d += 64u) {
      const float qd = (head_dim <= 256u) ? row_slm[d] : src_q[d];
      const float v = qd * inv_rms * q_norm[d];
      if (dbg_q != 0) dbg_q[d] = v;
      if (use_fwht) row_slm[d] = v;
      else dst_q[d] = v;
    }
    if (use_fwht) {
      barrier(CLK_LOCAL_MEM_FENCE);
      for (uint g = sg_id; g < num_groups; g += 4u) {
        const uint base = g << 5;
        float2 qx = (float2)(row_slm[base + (lane << 1)], row_slm[base + (lane << 1) + 1u]);
        qx = fwht32_sg16(qx, lane);
        vstore2(qx, (g << 4) + lane, dst_q);
      }
    }
  } else {
    const uint local_wg = wg - tq;
    if (local_wg >= T * num_kv_heads) return;
    const uint t = local_wg / num_kv_heads;
    const uint h = local_wg % num_kv_heads;
    const uint pos = pos0 + t;
    const uint phys_pos = paged_kv_row(pos, page_table, pt_offset);
    const ulong kv_dim = (ulong)num_kv_heads * (ulong)head_dim;
    const ulong head_bytes = (ulong)head_dim + (ulong)num_groups * 4ul;
    const ulong kv_row_bytes = (ulong)num_kv_heads * head_bytes;

    __global const float* src_k = k_raw + (ulong)t * kv_dim + (ulong)h * (ulong)head_dim;
    __global const float* src_v = v_raw + (ulong)t * kv_dim + (ulong)h * (ulong)head_dim;
    __global uchar* dst_k = k_cache_q8g32 + (ulong)phys_pos * kv_row_bytes + (ulong)h * head_bytes;
    __global uchar* dst_v = v_cache_q8g32 + (ulong)phys_pos * kv_row_bytes + (ulong)h * head_bytes;
    __global half2* dst_k_sm = (__global half2*)(dst_k + head_dim);
    __global half2* dst_v_sm = (__global half2*)(dst_v + head_dim);
    __global float* dbg_k = (debug_k_normed != 0) ? (debug_k_normed + (ulong)t * kv_dim + (ulong)h * (ulong)head_dim) : 0;

    float sq = 0.0f;
    for (uint d = lid; d < head_dim; d += 64u) {
      const float v = src_k[d];
      if (head_dim <= 256u) row_slm[d] = v;
      sq = fma(v, v, sq);
    }
    const float total = wg_reduce_sum_64_sg16(sq, sg_sums);
    const float inv_rms = rsqrt(total / (float)head_dim + eps);

    for (uint j = lid; j < n_pairs; j += 64u) {
      const float kj0 = (head_dim <= 256u) ? row_slm[j] : src_k[j];
      const float kj1 = (head_dim <= 256u) ? row_slm[j + n_pairs] : src_k[j + n_pairs];
      const float x0 = kj0 * inv_rms * k_norm[j];
      const float x1 = kj1 * inv_rms * k_norm[j + n_pairs];
      if (dbg_k != 0) { dbg_k[j] = x0; dbg_k[j + n_pairs] = x1; }
      float r0, r1;
      rope_neox_pair(x0, x1, j, rotary_dim, pos, rope_theta, &r0, &r1);
      row_slm[j] = r0;
      row_slm[j + n_pairs] = r1;
    }
    for (uint d = rotary_dim + lid; d < head_dim; d += 64u) {
      const float kd = (head_dim <= 256u) ? row_slm[d] : src_k[d];
      const float v = kd * inv_rms * k_norm[d];
      if (dbg_k != 0) dbg_k[d] = v;
      row_slm[d] = v;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint g = sg_id; g < num_groups; g += 4u) {
      const uint base = g << 5;
      float2 kx = (float2)(row_slm[base + (lane << 1)], row_slm[base + (lane << 1) + 1u]);
      if (use_fwht) kx = fwht32_sg16(kx, lane);
      q8g32_store_group_sg16(kx, lane, dst_k + base, dst_k_sm + g);
      const float2 vx = vload2((g << 4) + lane, src_v);
      q8g32_store_group_sg16(vx, lane, dst_v + base, dst_v_sm + g);
    }
  }
}

// --- 12c. Paged 64-tok Indexer Q/Kraw & 16-pool-per-page Kpool Update ---
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_indexer_q_kraw_paged_kernel(__global const float* idx_q_raw,
                                              __global const float* idx_k_raw,
                                              __global const float* idx_q_norm,
                                              __global float* idx_q_out,
                                              __global ushort* idx_k_raw_cache_fp16,
                                              __global const uint* page_table,
                                              uint pt_offset,
                                              uint pos0,
                                              uint T,
                                              uint indexer_n_heads,
                                              uint indexer_head_dim,
                                              uint rotary_dim,
                                              float rope_theta,
                                              float eps) {
  const uint wg = get_group_id(0);
  const uint lid = get_local_id(0);
  const uint tq = T * indexer_n_heads;
  const uint n_pairs = rotary_dim >> 1;
  __local float sg_sums[4];

  if (wg < tq) {
    const uint t = wg / indexer_n_heads;
    const uint h = wg % indexer_n_heads;
    const uint pos = pos0 + t;
    const ulong q_stride = (ulong)indexer_n_heads * (ulong)indexer_head_dim;
    __global const float* src = idx_q_raw + (ulong)t * q_stride + (ulong)h * (ulong)indexer_head_dim;
    __global float* dst = idx_q_out + (ulong)t * q_stride + (ulong)h * (ulong)indexer_head_dim;

    float sq = 0.0f;
    for (uint d = lid; d < indexer_head_dim; d += 64u) {
      const float v = src[d];
      sq = fma(v, v, sq);
    }
    const float total = wg_reduce_sum_64_sg16(sq, sg_sums);
    const float inv_rms = rsqrt(total / (float)indexer_head_dim + eps);
    for (uint j = lid; j < n_pairs; j += 64u) {
      const float x0 = src[j] * inv_rms * idx_q_norm[j];
      const float x1 = src[j + n_pairs] * inv_rms * idx_q_norm[j + n_pairs];
      float r0, r1;
      rope_neox_pair(x0, x1, j, rotary_dim, pos, rope_theta, &r0, &r1);
      dst[j] = r0;
      dst[j + n_pairs] = r1;
    }
    for (uint d = rotary_dim + lid; d < indexer_head_dim; d += 64u) {
      dst[d] = src[d] * inv_rms * idx_q_norm[d];
    }
  } else {
    const uint t = wg - tq;
    if (t >= T) return;
    const uint phys_pos = paged_kv_row(pos0 + t, page_table, pt_offset);
    __global const float* src = idx_k_raw + (ulong)t * (ulong)indexer_head_dim;
    __global ushort* dst = idx_k_raw_cache_fp16 + (ulong)phys_pos * (ulong)indexer_head_dim;
    for (uint d = lid; d < indexer_head_dim; d += 64u) {
      dst[d] = f32_to_u16(src[d]);
    }
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_indexer_k_pool_paged_kernel(__global const ushort* idx_k_raw_cache_fp16,
                                              __global const float* idx_k_norm,
                                              __global ushort* idx_k_pool_cache_fp16,
                                              __global const uint* page_table,
                                              uint pt_offset,
                                              uint pool_start,
                                              uint num_pools,
                                              uint indexer_head_dim,
                                              uint rotary_dim,
                                              float rope_theta,
                                              uint kpool,
                                              float eps) {
  const uint idx = get_group_id(0);
  if (idx >= num_pools) return;
  const uint lid = get_local_id(0);
  const uint b = pool_start + idx;
  const uint pos_base = b * kpool;
  const uint n_pairs = rotary_dim >> 1;
  const float inv_kp = 1.0f / (float)kpool;

  __local float sg_sums[4];
  __local float mean_buf[128];

  float sq = 0.0f;
  for (uint d = lid; d < indexer_head_dim; d += 64u) {
    float acc = 0.0f;
    for (uint r = 0u; r < kpool; ++r) {
      const uint pp = paged_kv_row(pos_base + r, page_table, pt_offset);
      acc += u16_to_f32(idx_k_raw_cache_fp16[(ulong)pp * (ulong)indexer_head_dim + d]);
    }
    const float m = acc * inv_kp;
    mean_buf[d] = m;
    sq = fma(m, m, sq);
  }
  const float total = wg_reduce_sum_64_sg16(sq, sg_sums);
  const float inv_rms = rsqrt(total / (float)indexer_head_dim + eps);

  const uint phys_pool = paged_pool_row(b, page_table, pt_offset);
  __global ushort* dst = idx_k_pool_cache_fp16 + (ulong)phys_pool * (ulong)indexer_head_dim;
  for (uint j = lid; j < n_pairs; j += 64u) {
    const float x0 = mean_buf[j] * inv_rms * idx_k_norm[j];
    const float x1 = mean_buf[j + n_pairs] * inv_rms * idx_k_norm[j + n_pairs];
    float r0, r1;
    rope_neox_pair(x0, x1, j, rotary_dim, pos_base, rope_theta, &r0, &r1);
    dst[j] = f32_to_u16(r0);
    dst[j + n_pairs] = f32_to_u16(r1);
  }
  for (uint d = rotary_dim + lid; d < indexer_head_dim; d += 64u) {
    dst[d] = f32_to_u16(mean_buf[d] * inv_rms * idx_k_norm[d]);
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_indexer_scores_paged_kernel(__global const float* idx_q,
                                              __global const ushort* idx_k_pool_fp16,
                                              __global const uint* page_table,
                                              uint pt_offset,
                                              __global float* idx_scores,
                                              uint pos0,
                                              uint T,
                                              uint indexer_n_heads,
                                              uint indexer_head_dim,
                                              uint kpool,
                                              uint indexer_budget) {
  const uint wg = get_group_id(0);
  const uint num_wgs = get_num_groups(0);
  const uint t = wg % T;
  const uint swg = wg / T;
  const uint swgs_per_t = num_wgs / T;
  if (swg >= swgs_per_t) return;

  const uint sg_id = get_sub_group_id();        // 0..3
  const uint lane = get_sub_group_local_id();   // 0..15
  const uint sg_global = swg * 4u + sg_id;
  const uint total_sgs = swgs_per_t * 4u;

  const uint seq_stride = pos0 + T;
  const uint visible_seq_len = pos0 + t + 1u;
  const uint n_pool = visible_seq_len / kpool;
  const uint max_top_pools = indexer_budget / kpool;
  if (n_pool <= max_top_pools) return;

  const uint pool_stride = (seq_stride / kpool) + 1u;
  const uint iq_len = indexer_n_heads * indexer_head_dim;
  __global const float* iq_t = idx_q + (ulong)t * (ulong)iq_len;
  __global float* scores = idx_scores + (ulong)t * (ulong)pool_stride;
  const float scale = rsqrt((float)indexer_head_dim);

  if (indexer_n_heads == 4u && indexer_head_dim == 128u) {
    const float2 q00 = vload2(lane + 0u,  iq_t + 0u);
    const float2 q01 = vload2(lane + 16u, iq_t + 0u);
    const float2 q02 = vload2(lane + 32u, iq_t + 0u);
    const float2 q03 = vload2(lane + 48u, iq_t + 0u);
    const float2 q10 = vload2(lane + 0u,  iq_t + 128u);
    const float2 q11 = vload2(lane + 16u, iq_t + 128u);
    const float2 q12 = vload2(lane + 32u, iq_t + 128u);
    const float2 q13 = vload2(lane + 48u, iq_t + 128u);
    const float2 q20 = vload2(lane + 0u,  iq_t + 256u);
    const float2 q21 = vload2(lane + 16u, iq_t + 256u);
    const float2 q22 = vload2(lane + 32u, iq_t + 256u);
    const float2 q23 = vload2(lane + 48u, iq_t + 256u);
    const float2 q30 = vload2(lane + 0u,  iq_t + 384u);
    const float2 q31 = vload2(lane + 16u, iq_t + 384u);
    const float2 q32 = vload2(lane + 32u, iq_t + 384u);
    const float2 q33 = vload2(lane + 48u, iq_t + 384u);

    __global const uint* kpool_u = (__global const uint*)idx_k_pool_fp16;
    for (uint b = sg_global; b < n_pool; b += total_sgs) {
      const uint pb = paged_pool_row(b, page_table, pt_offset);
      const uint4 ku = intel_sub_group_block_read4(kpool_u + (ulong)pb * 64ul);
      const float2 kv0 = convert_float2(as_half2(ku.x));
      const float2 kv1 = convert_float2(as_half2(ku.y));
      const float2 kv2 = convert_float2(as_half2(ku.z));
      const float2 kv3 = convert_float2(as_half2(ku.w));

      float p0 = fma(q00.x, kv0.x, fma(q00.y, kv0.y, fma(q01.x, kv1.x, q01.y * kv1.y)));
      p0 = fma(q02.x, kv2.x, fma(q02.y, kv2.y, fma(q03.x, kv3.x, fma(q03.y, kv3.y, p0))));
      float p1 = fma(q10.x, kv0.x, fma(q10.y, kv0.y, fma(q11.x, kv1.x, q11.y * kv1.y)));
      p1 = fma(q12.x, kv2.x, fma(q12.y, kv2.y, fma(q13.x, kv3.x, fma(q13.y, kv3.y, p1))));
      float p2 = fma(q20.x, kv0.x, fma(q20.y, kv0.y, fma(q21.x, kv1.x, q21.y * kv1.y)));
      p2 = fma(q22.x, kv2.x, fma(q22.y, kv2.y, fma(q23.x, kv3.x, fma(q23.y, kv3.y, p2))));
      float p3 = fma(q30.x, kv0.x, fma(q30.y, kv0.y, fma(q31.x, kv1.x, q31.y * kv1.y)));
      p3 = fma(q32.x, kv2.x, fma(q32.y, kv2.y, fma(q33.x, kv3.x, fma(q33.y, kv3.y, p3))));

      const float d0 = sub_group_reduce_add(p0);
      const float d1 = sub_group_reduce_add(p1);
      const float d2 = sub_group_reduce_add(p2);
      const float d3 = sub_group_reduce_add(p3);

      if (lane == 0u) {
        float acc = 0.0f;
        if (d0 > 0.0f) acc += d0 * scale;
        if (d1 > 0.0f) acc += d1 * scale;
        if (d2 > 0.0f) acc += d2 * scale;
        if (d3 > 0.0f) acc += d3 * scale;
        scores[b] = acc;
      }
    }
  } else {
    const uint lid = get_local_id(0);
    const uint gid = swg * 64u + lid;
    const uint gstride = swgs_per_t * 64u;
    for (uint b = gid; b < n_pool; b += gstride) {
      const uint pb = paged_pool_row(b, page_table, pt_offset);
      __global const ushort* kb = idx_k_pool_fp16 + (ulong)pb * (ulong)indexer_head_dim;
      float acc = 0.0f;
      for (uint h = 0u; h < indexer_n_heads; ++h) {
        __global const float* qh = iq_t + (ulong)h * (ulong)indexer_head_dim;
        float dot = 0.0f;
        for (uint d = 0u; d < indexer_head_dim; ++d) {
          dot = fma(qh[d], u16_to_f32(kb[d]), dot);
        }
        if (dot > 0.0f) acc += dot * scale;
      }
      scores[b] = acc;
    }
  }
}

// --- 12d. Paged 64-tok FP16 & Q8g32 Split-KV Decode Kernels ---
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_flash_decode_gqa8_split_paged_kernel(__global const float* q,
                                                       __global const ushort* k_cache_fp16,
                                                       __global const ushort* v_cache_fp16,
                                                       __global const uchar* visible_mask,
                                                       __global const uint* page_table,
                                                       uint pt_offset,
                                                       __global float* split_acc,
                                                       __global float2* split_ml,
                                                       uint pos0,
                                                       uint T,
                                                       uint num_q_heads,
                                                       uint num_kv_heads,
                                                       uint num_splits,
                                                       uint use_mask) {
  const uint gqa_group = num_q_heads / num_kv_heads;
  const uint q_chunks = (gqa_group + 7u) >> 3;
  const uint wg = get_group_id(0);
  const uint t = wg % T;
  const uint tmp1 = wg / T;
  const uint q_chunk = tmp1 % q_chunks;
  const uint tmp2 = tmp1 / q_chunks;
  const uint h_kv = tmp2 % num_kv_heads;
  const uint split_id = tmp2 / num_kv_heads;
  if (split_id >= num_splits) return;

  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint q_local = q_chunk * 8u + sg_id;
  const bool q_active = (q_local < gqa_group);
  const uint h = h_kv * gqa_group + q_local;
  const uint seq_stride = pos0 + T;
  const uint visible_seq_len = pos0 + t + 1u;
  const uint total_blocks = (visible_seq_len + 3u) >> 2;
  const ulong ml_idx = ((ulong)(t * num_q_heads + h) * (ulong)num_splits) + (ulong)split_id;

  uint blk_start = 0u, stripe_end = 0u, stride_skip = 0u;
  if (total_blocks <= 1024u) {
    blk_start = (split_id * total_blocks) / num_splits;
    stripe_end = ((split_id + 1u) * total_blocks) / num_splits;
    stride_skip = total_blocks;
    if (blk_start >= stripe_end) {
      if (q_active && lane == 0u) split_ml[ml_idx] = (float2)(-3.402823466e+38f, 0.0f);
      return;
    }
  } else {
    blk_start = split_id * 8u;
    if (blk_start >= total_blocks) {
      if (q_active && lane == 0u) split_ml[ml_idx] = (float2)(-3.402823466e+38f, 0.0f);
      return;
    }
    stripe_end = min(blk_start + 8u, total_blocks);
    stride_skip = (num_splits - 1u) * 8u;
  }

  __local uint slm_k[4][128];
  __local uint slm_v[4][128];

  const float q_scale = 0.0625f * 1.4426950408889634f;
  const ulong q_dim = (ulong)num_q_heads * 256ul;
  const ulong kv_dim_u32 = (ulong)num_kv_heads * 128ul;
  float4 q0 = (float4)(0.0f), q1 = (float4)(0.0f), q2 = (float4)(0.0f), q3 = (float4)(0.0f);
  if (q_active) {
    __global const float* qh = q + (ulong)t * q_dim + (ulong)h * 256ul;
    q0 = vload4(lane +  0u, qh) * q_scale;
    q1 = vload4(lane + 16u, qh) * q_scale;
    q2 = vload4(lane + 32u, qh) * q_scale;
    q3 = vload4(lane + 48u, qh) * q_scale;
  }

  float4 a0 = (float4)(0.0f), a1 = (float4)(0.0f), a2 = (float4)(0.0f), a3 = (float4)(0.0f);
  float m_val = -3.402823466e+38f;
  float l_val = 0.0f;

  __global const uint* k_u32 = (__global const uint*)k_cache_fp16;
  __global const uint* v_u32 = (__global const uint*)v_cache_fp16;
  __global const uchar* vmask = use_mask ? (visible_mask + (ulong)t * (ulong)seq_stride) : 0;

  uint blk = blk_start;
  while (blk < total_blocks) {
    const uint base_p = blk << 2;
    uint mask_bits = 0u;
    for (uint r = 0u; r < 4u; ++r) {
      const uint p = base_p + r;
      if (p < visible_seq_len && (!use_mask || vmask[p] != 0u)) mask_bits |= (1u << r);
    }
    if (mask_bits != 0u) {
      const uint r_ld = sg_id & 3u;
      const uint p_ld = base_p + r_ld;
      if ((mask_bits & (1u << r_ld)) != 0u) {
        const uint pp = paged_kv_row(p_ld, page_table, pt_offset);
        const ulong off = (ulong)pp * kv_dim_u32 + (ulong)h_kv * 128ul;
        __global const uint* src = (sg_id < 4u) ? (k_u32 + off) : (v_u32 + off);
        __local uint* dst = (sg_id < 4u) ? &slm_k[r_ld][0] : &slm_v[r_ld][0];
        for (uint c = 0u; c < 8u; ++c) dst[c * 16u + lane] = src[c * 16u + lane];
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      if (q_active) {
        for (uint r = 0u; r < 4u; ++r) {
          if ((mask_bits & (1u << r)) == 0u) continue;
          const uint l0 = lane * 2u;
          const float2 k0a = convert_float2(as_half2(slm_k[r][l0 +  0u]));
          const float2 k0b = convert_float2(as_half2(slm_k[r][l0 +  1u]));
          const float2 k1a = convert_float2(as_half2(slm_k[r][l0 + 32u]));
          const float2 k1b = convert_float2(as_half2(slm_k[r][l0 + 33u]));
          const float2 k2a = convert_float2(as_half2(slm_k[r][l0 + 64u]));
          const float2 k2b = convert_float2(as_half2(slm_k[r][l0 + 65u]));
          const float2 k3a = convert_float2(as_half2(slm_k[r][l0 + 96u]));
          const float2 k3b = convert_float2(as_half2(slm_k[r][l0 + 97u]));
          float part = fma(q0.x, k0a.x, fma(q0.y, k0a.y, fma(q0.z, k0b.x, q0.w * k0b.y)));
          part = fma(q1.x, k1a.x, fma(q1.y, k1a.y, fma(q1.z, k1b.x, fma(q1.w, k1b.y, part))));
          part = fma(q2.x, k2a.x, fma(q2.y, k2a.y, fma(q2.z, k2b.x, fma(q2.w, k2b.y, part))));
          part = fma(q3.x, k3a.x, fma(q3.y, k3a.y, fma(q3.z, k3b.x, fma(q3.w, k3b.y, part))));
          const float sc = sub_group_reduce_add(part);
          const float m_new = fmax(m_val, sc);
          const float alpha = (l_val > 0.0f) ? native_exp2(m_val - m_new) : 0.0f;
          const float pw = native_exp2(sc - m_new);
          l_val = fma(l_val, alpha, pw);
          m_val = m_new;
          const float4 al4 = (float4)(alpha), pw4 = (float4)(pw);
          const float2 v0a = convert_float2(as_half2(slm_v[r][l0 +  0u]));
          const float2 v0b = convert_float2(as_half2(slm_v[r][l0 +  1u]));
          const float2 v1a = convert_float2(as_half2(slm_v[r][l0 + 32u]));
          const float2 v1b = convert_float2(as_half2(slm_v[r][l0 + 33u]));
          const float2 v2a = convert_float2(as_half2(slm_v[r][l0 + 64u]));
          const float2 v2b = convert_float2(as_half2(slm_v[r][l0 + 65u]));
          const float2 v3a = convert_float2(as_half2(slm_v[r][l0 + 96u]));
          const float2 v3b = convert_float2(as_half2(slm_v[r][l0 + 97u]));
          a0 = fma(pw4, (float4)(v0a.x, v0a.y, v0b.x, v0b.y), a0 * al4);
          a1 = fma(pw4, (float4)(v1a.x, v1a.y, v1b.x, v1b.y), a1 * al4);
          a2 = fma(pw4, (float4)(v2a.x, v2a.y, v2b.x, v2b.y), a2 * al4);
          a3 = fma(pw4, (float4)(v3a.x, v3a.y, v3b.x, v3b.y), a3 * al4);
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    blk += 1u;
    if (blk >= stripe_end) {
      blk += stride_skip;
      stripe_end = min(blk + 8u, total_blocks);
    }
  }
  if (q_active) {
    if (lane == 0u) split_ml[ml_idx] = (float2)(m_val, l_val);
    if (l_val > 0.0f) {
      __global float* dst = split_acc + ml_idx * 256ul;
      q8g32_store_acc4(dst, 0u, lane, a0);
      q8g32_store_acc4(dst, 1u, lane, a1);
      q8g32_store_acc4(dst, 2u, lane, a2);
      q8g32_store_acc4(dst, 3u, lane, a3);
    }
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_flash_decode_gqa8_split_q8g32_paged_kernel(__global const float* q,
                                                             __global const uchar* k_cache_q8g32,
                                                             __global const uchar* v_cache_q8g32,
                                                             __global const uchar* visible_mask,
                                                             __global const uint* page_table,
                                                             uint pt_offset,
                                                             __global float* split_acc,
                                                             __global float2* split_ml,
                                                             uint pos0,
                                                             uint T,
                                                             uint num_q_heads,
                                                             uint num_kv_heads,
                                                             uint num_splits,
                                                             uint use_mask) {
  const uint gqa_group = num_q_heads / num_kv_heads;
  const uint q_chunks = (gqa_group + 7u) >> 3;
  const uint wg = get_group_id(0);
  const uint t = wg % T;
  const uint tmp1 = wg / T;
  const uint q_chunk = tmp1 % q_chunks;
  const uint tmp2 = tmp1 / q_chunks;
  const uint h_kv = tmp2 % num_kv_heads;
  const uint split_id = tmp2 / num_kv_heads;
  if (split_id >= num_splits) return;

  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint g_half = lane >> 3;
  const uint q_local = q_chunk * 8u + sg_id;
  const bool q_active = (q_local < gqa_group);
  const uint h = h_kv * gqa_group + q_local;
  const uint seq_stride = pos0 + T;
  const uint visible_seq_len = pos0 + t + 1u;
  const uint total_blocks = (visible_seq_len + 3u) >> 2;
  const ulong ml_idx = ((ulong)(t * num_q_heads + h) * (ulong)num_splits) + (ulong)split_id;

  uint blk_start = 0u, stripe_end = 0u, stride_skip = 0u;
  if (total_blocks <= 1024u) {
    blk_start = (split_id * total_blocks) / num_splits;
    stripe_end = ((split_id + 1u) * total_blocks) / num_splits;
    stride_skip = total_blocks;
    if (blk_start >= stripe_end) {
      if (q_active && lane == 0u) split_ml[ml_idx] = (float2)(-3.402823466e+38f, 0.0f);
      return;
    }
  } else {
    blk_start = split_id * 8u;
    if (blk_start >= total_blocks) {
      if (q_active && lane == 0u) split_ml[ml_idx] = (float2)(-3.402823466e+38f, 0.0f);
      return;
    }
    stripe_end = min(blk_start + 8u, total_blocks);
    stride_skip = (num_splits - 1u) * 8u;
  }

  __local uint lK[4][72];
  __local uint lV[4][72];

  const float q_scale = 0.0625f * 1.4426950408889634f;
  const ulong q_dim = (ulong)num_q_heads * 256ul;
  const ulong kv_dim_u32 = (ulong)num_kv_heads * 72ul;
  float4 q0 = (float4)(0.0f), q1 = (float4)(0.0f), q2 = (float4)(0.0f), q3 = (float4)(0.0f);
  if (q_active) {
    __global const float* qh = q + (ulong)t * q_dim + (ulong)h * 256ul;
    q0 = vload4(lane +  0u, qh) * q_scale;
    q1 = vload4(lane + 16u, qh) * q_scale;
    q2 = vload4(lane + 32u, qh) * q_scale;
    q3 = vload4(lane + 48u, qh) * q_scale;
  }
  float4 a0 = (float4)(0.0f), a1 = (float4)(0.0f), a2 = (float4)(0.0f), a3 = (float4)(0.0f);
  float m_val = -3.402823466e+38f;
  float l_val = 0.0f;

  __global const uint* k_u32 = (__global const uint*)k_cache_q8g32;
  __global const uint* v_u32 = (__global const uint*)v_cache_q8g32;
  __global const uchar* vmask = use_mask ? (visible_mask + (ulong)t * (ulong)seq_stride) : 0;

  uint blk = blk_start;
  while (blk < total_blocks) {
    const uint base_p = blk << 2;
    uint mask_bits = 0u;
    for (uint r = 0u; r < 4u; ++r) {
      const uint p = base_p + r;
      if (p < visible_seq_len && (!use_mask || vmask[p] != 0u)) mask_bits |= (1u << r);
    }
    if (mask_bits != 0u) {
      const uint r_ld = sg_id & 3u;
      const uint p_ld = base_p + r_ld;
      if ((mask_bits & (1u << r_ld)) != 0u) {
        const uint pp = paged_kv_row(p_ld, page_table, pt_offset);
        const ulong off = (ulong)pp * kv_dim_u32 + (ulong)h_kv * 72ul;
        __global const uint* src = (sg_id < 4u) ? (k_u32 + off) : (v_u32 + off);
        __local uint* dst = (sg_id < 4u) ? &lK[r_ld][0] : &lV[r_ld][0];
        for (uint c = 0u; c < 4u; ++c) dst[c * 16u + lane] = src[c * 16u + lane];
        if (lane < 8u) dst[64u + lane] = src[64u + lane];
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      if (q_active) {
#ifdef __OPENCL_VERSION__
        __attribute__((opencl_unroll_hint(1)))
#endif
        for (uint r = 0u; r < 4u; ++r) {
          if ((mask_bits & (1u << r)) == 0u) continue;
          const float sc = qk_dot_q8g32_slm(lK[r], g_half, q0, q1, q2, q3);
          const float m_new = fmax(m_val, sc);
          const float alpha = (l_val > 0.0f) ? native_exp2(m_val - m_new) : 0.0f;
          const float pw = native_exp2(sc - m_new);
          l_val = fma(l_val, alpha, pw);
          m_val = m_new;
          const float4 al4 = (float4)(alpha);
          const uint4 vb = intel_sub_group_block_read4(lV[r]);
          {
            const float2 sm = convert_float2(as_half2(lV[r][64u + 0u + g_half]));
            a0 = fma((float4)(pw * sm.x), convert_float4(as_uchar4(vb.x)), fma(a0, al4, (float4)(pw * sm.y)));
          }
          {
            const float2 sm = convert_float2(as_half2(lV[r][64u + 2u + g_half]));
            a1 = fma((float4)(pw * sm.x), convert_float4(as_uchar4(vb.y)), fma(a1, al4, (float4)(pw * sm.y)));
          }
          {
            const float2 sm = convert_float2(as_half2(lV[r][64u + 4u + g_half]));
            a2 = fma((float4)(pw * sm.x), convert_float4(as_uchar4(vb.z)), fma(a2, al4, (float4)(pw * sm.y)));
          }
          {
            const float2 sm = convert_float2(as_half2(lV[r][64u + 6u + g_half]));
            a3 = fma((float4)(pw * sm.x), convert_float4(as_uchar4(vb.w)), fma(a3, al4, (float4)(pw * sm.y)));
          }
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    blk += 1u;
    if (blk >= stripe_end) {
      blk += stride_skip;
      stripe_end = min(blk + 8u, total_blocks);
    }
  }
  if (q_active) {
    if (lane == 0u) split_ml[ml_idx] = (float2)(m_val, l_val);
    if (l_val > 0.0f) {
      __global float* dst = split_acc + ml_idx * 256ul;
      q8g32_store_acc4(dst, 0u, lane, a0);
      q8g32_store_acc4(dst, 1u, lane, a1);
      q8g32_store_acc4(dst, 2u, lane, a2);
      q8g32_store_acc4(dst, 3u, lane, a3);
    }
  }
}

// --- 12d2. Paged 64-tok Non-FSA Compact Attention Fallback (`ARCJET_QSA_FSA=0`) ---
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_flash_compact_sg16_paged_kernel(__global const float* q,
                                                  __global const float* gate,
                                                  __global const half* k_cache_fp16,
                                                  __global const half* v_cache_fp16,
                                                  __global const uint* selected_blocks,
                                                  __global const uint* selected_counts,
                                                  __global const uint* page_table,
                                                  uint pt_offset,
                                                  __global float* attn_pregate_out,
                                                  __global float* attn_gated_out,
                                                  uint pos0,
                                                  uint T,
                                                  uint num_q_heads,
                                                  uint num_kv_heads,
                                                  uint head_dim,
                                                  uint kpool,
                                                  uint max_blocks,
                                                  uint use_compact) {
  const uint wg = get_group_id(0);
  const uint t = wg / num_q_heads;
  const uint h = wg % num_q_heads;
  if (t >= T) return;

  const uint lid = get_sub_group_local_id();  // 0..15
  const uint gqa_group = num_q_heads / num_kv_heads;
  const uint h_kv = h / gqa_group;
  const uint visible_seq_len = pos0 + t + 1u;
  const uint n_pool = visible_seq_len / kpool;
  const float scale = rsqrt((float)head_dim);

  const ulong q_dim = (ulong)num_q_heads * (ulong)head_dim;
  const ulong kv_dim = (ulong)num_kv_heads * (ulong)head_dim;
  __global const float* qh = q + (ulong)t * q_dim + (ulong)h * (ulong)head_dim;
  __global const float* gh = gate + (ulong)t * q_dim + (ulong)h * (ulong)head_dim;

  __global const uint* sel_row =
      use_compact ? (selected_blocks + (ulong)t * (ulong)max_blocks) : (__global const uint*)0;
  const uint cnt = use_compact ? min(selected_counts[t], min(n_pool, max_blocks)) : 0u;
  const uint tail_start = n_pool * kpool;
  const uint blk_toks = cnt * kpool;
  const uint total_steps =
      (!use_compact) ? visible_seq_len : (blk_toks + (visible_seq_len - tail_start));

  if (head_dim == 256u) {
    const float4 q0 = vload4(lid + 0u, qh);
    const float4 q1 = vload4(lid + 16u, qh);
    const float4 q2 = vload4(lid + 32u, qh);
    const float4 q3 = vload4(lid + 48u, qh);
    float4 a0 = (float4)(0.0f), a1 = (float4)(0.0f), a2 = (float4)(0.0f), a3 = (float4)(0.0f);
    float m_val = -3.402823466e+38f, l_val = 0.0f;

    __attribute__((opencl_unroll_hint(1)))
    for (uint step = 0u; step < total_steps; ++step) {
      uint p = step;
      if (use_compact) {
        if (step < blk_toks) {
          const uint b = sel_row[step / kpool];
          if (b >= n_pool) continue;
          p = b * kpool + (step % kpool);
        } else {
          p = tail_start + (step - blk_toks);
        }
      }
      const uint pp = paged_kv_row(p, page_table, pt_offset);
      __global const half* kh = k_cache_fp16 + (ulong)pp * kv_dim + (ulong)h_kv * 256ul;
      __global const half* vh = v_cache_fp16 + (ulong)pp * kv_dim + (ulong)h_kv * 256ul;
      const float4 k0 = convert_float4(vload4(lid + 0u, kh));
      const float4 k1 = convert_float4(vload4(lid + 16u, kh));
      const float4 k2 = convert_float4(vload4(lid + 32u, kh));
      const float4 k3 = convert_float4(vload4(lid + 48u, kh));
      float part = 0.0f;
      part = fma(q0.x, k0.x, fma(q0.y, k0.y, fma(q0.z, k0.z, fma(q0.w, k0.w, part))));
      part = fma(q1.x, k1.x, fma(q1.y, k1.y, fma(q1.z, k1.z, fma(q1.w, k1.w, part))));
      part = fma(q2.x, k2.x, fma(q2.y, k2.y, fma(q2.z, k2.z, fma(q2.w, k2.w, part))));
      part = fma(q3.x, k3.x, fma(q3.y, k3.y, fma(q3.z, k3.z, fma(q3.w, k3.w, part))));
      const float sc = sub_group_reduce_add(part) * scale;
      const float m_new = fmax(m_val, sc);
      const float alpha = (l_val > 0.0f) ? exp(m_val - m_new) : 0.0f;
      const float pw = exp(sc - m_new);
      l_val = fma(l_val, alpha, pw);
      m_val = m_new;
      const float4 v0 = convert_float4(vload4(lid + 0u, vh));
      const float4 v1 = convert_float4(vload4(lid + 16u, vh));
      const float4 v2 = convert_float4(vload4(lid + 32u, vh));
      const float4 v3 = convert_float4(vload4(lid + 48u, vh));
      const float4 al4 = (float4)(alpha), pw4 = (float4)(pw);
      a0 = fma(pw4, v0, a0 * al4);
      a1 = fma(pw4, v1, a1 * al4);
      a2 = fma(pw4, v2, a2 * al4);
      a3 = fma(pw4, v3, a3 * al4);
    }

    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    const float4 inv4 = (float4)(inv_l);
    const float4 p0 = a0 * inv4, p1 = a1 * inv4, p2 = a2 * inv4, p3 = a3 * inv4;
    __global float* dst_pre =
        (attn_pregate_out != 0) ? (attn_pregate_out + (ulong)t * q_dim + (ulong)h * 256ul) : 0;
    __global float* dst_gat = attn_gated_out + (ulong)t * q_dim + (ulong)h * 256ul;
    if (dst_pre != 0) {
      vstore4(p0, lid + 0u, dst_pre);
      vstore4(p1, lid + 16u, dst_pre);
      vstore4(p2, lid + 32u, dst_pre);
      vstore4(p3, lid + 48u, dst_pre);
    }
    const float4 g0 = vload4(lid + 0u, gh), g1 = vload4(lid + 16u, gh);
    const float4 g2 = vload4(lid + 32u, gh), g3 = vload4(lid + 48u, gh);
    vstore4(p0 * (float4)(sigmoid_f(g0.x), sigmoid_f(g0.y), sigmoid_f(g0.z), sigmoid_f(g0.w)), lid + 0u, dst_gat);
    vstore4(p1 * (float4)(sigmoid_f(g1.x), sigmoid_f(g1.y), sigmoid_f(g1.z), sigmoid_f(g1.w)), lid + 16u, dst_gat);
    vstore4(p2 * (float4)(sigmoid_f(g2.x), sigmoid_f(g2.y), sigmoid_f(g2.z), sigmoid_f(g2.w)), lid + 32u, dst_gat);
    vstore4(p3 * (float4)(sigmoid_f(g3.x), sigmoid_f(g3.y), sigmoid_f(g3.z), sigmoid_f(g3.w)), lid + 48u, dst_gat);
    return;
  }

  float qreg[16];
  float acc[16];
  for (uint ii = 0u; ii < 16u; ++ii) {
    const uint d = ii * 16u + lid;
    qreg[ii] = (d < head_dim) ? qh[d] : 0.0f;
    acc[ii] = 0.0f;
  }
  float m_val = -3.402823466e+38f, l_val = 0.0f;

  __attribute__((opencl_unroll_hint(1)))
  for (uint step = 0u; step < total_steps; ++step) {
    uint p = step;
    if (use_compact) {
      if (step < blk_toks) {
        const uint b = sel_row[step / kpool];
        if (b >= n_pool) continue;
        p = b * kpool + (step % kpool);
      } else {
        p = tail_start + (step - blk_toks);
      }
    }
    const uint pp = paged_kv_row(p, page_table, pt_offset);
    __global const half* kh = k_cache_fp16 + (ulong)pp * kv_dim + (ulong)h_kv * head_dim;
    __global const half* vh = v_cache_fp16 + (ulong)pp * kv_dim + (ulong)h_kv * head_dim;
    float part = 0.0f;
    for (uint ii = 0u; ii < 16u; ++ii) {
      const uint d = ii * 16u + lid;
      if (d < head_dim) part = fma(qreg[ii], (float)kh[d], part);
    }
    const float sc = sub_group_reduce_add(part) * scale;
    const float m_new = fmax(m_val, sc);
    const float alpha = (l_val > 0.0f) ? exp(m_val - m_new) : 0.0f;
    const float pw = exp(sc - m_new);
    l_val = fma(l_val, alpha, pw);
    m_val = m_new;
    for (uint ii = 0u; ii < 16u; ++ii) {
      const uint d = ii * 16u + lid;
      if (d < head_dim) acc[ii] = fma(pw, (float)vh[d], acc[ii] * alpha);
    }
  }
  const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
  __global float* dst_pre =
      (attn_pregate_out != 0) ? (attn_pregate_out + (ulong)t * q_dim + (ulong)h * head_dim) : 0;
  __global float* dst_gat = attn_gated_out + (ulong)t * q_dim + (ulong)h * head_dim;
  for (uint ii = 0u; ii < 16u; ++ii) {
    const uint d = ii * 16u + lid;
    if (d < head_dim) {
      const float pre = acc[ii] * inv_l;
      if (dst_pre != 0) dst_pre[d] = pre;
      dst_gat[d] = pre * sigmoid_f(gh[d]);
    }
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_flash_compact_sg16_q8g32_paged_kernel(__global const float* q,
                                                        __global const float* gate,
                                                        __global const uchar* k_cache_q8g32,
                                                        __global const uchar* v_cache_q8g32,
                                                        __global const uint* selected_blocks,
                                                        __global const uint* selected_counts,
                                                        __global const uint* page_table,
                                                        uint pt_offset,
                                                        __global float* attn_pregate_out,
                                                        __global float* attn_gated_out,
                                                        uint pos0,
                                                        uint T,
                                                        uint num_q_heads,
                                                        uint num_kv_heads,
                                                        uint head_dim,
                                                        uint kpool,
                                                        uint max_blocks,
                                                        uint use_compact) {
  const uint wg = get_group_id(0);
  const uint t = wg / num_q_heads;
  const uint h = wg % num_q_heads;
  if (t >= T) return;

  const uint lid = get_sub_group_local_id();  // 0..15
  const uint gqa_group = num_q_heads / num_kv_heads;
  const uint h_kv = h / gqa_group;
  const uint visible_seq_len = pos0 + t + 1u;
  const uint n_pool = visible_seq_len / kpool;
  const float scale = rsqrt((float)head_dim);
  const uint num_groups = head_dim >> 5;

  const ulong q_dim = (ulong)num_q_heads * (ulong)head_dim;
  const ulong head_bytes = (ulong)head_dim + (ulong)num_groups * 4ul;
  const ulong kv_row_bytes = (ulong)num_kv_heads * head_bytes;
  __global const float* qh = q + (ulong)t * q_dim + (ulong)h * (ulong)head_dim;
  __global const float* gh = gate + (ulong)t * q_dim + (ulong)h * (ulong)head_dim;

  float2 q_reg[8];
  float2 acc[8];
  for (uint g = 0u; g < num_groups; ++g) {
    q_reg[g] = vload2((g << 4) + lid, qh);
    acc[g] = (float2)(0.0f);
  }
  float m_val = -3.402823466e+38f;
  float l_val = 0.0f;

  __global const uint* sel_row =
      use_compact ? (selected_blocks + (ulong)t * (ulong)max_blocks) : (__global const uint*)0;
  const uint cnt = use_compact ? min(selected_counts[t], min(n_pool, max_blocks)) : 0u;
  const uint tail_start = n_pool * kpool;
  const uint blk_toks = cnt * kpool;
  const uint total_steps =
      (!use_compact) ? visible_seq_len : (blk_toks + (visible_seq_len - tail_start));

  __attribute__((opencl_unroll_hint(1)))
  for (uint step = 0u; step < total_steps; ++step) {
    uint p = step;
    if (use_compact) {
      if (step < blk_toks) {
        const uint b = sel_row[step / kpool];
        if (b >= n_pool) continue;
        p = b * kpool + (step % kpool);
      } else {
        p = tail_start + (step - blk_toks);
      }
    }
    const uint pp = paged_kv_row(p, page_table, pt_offset);
    const ulong kv_off = (ulong)pp * kv_row_bytes + (ulong)h_kv * head_bytes;
    __global const uchar* kh = k_cache_q8g32 + kv_off;
    __global const half2* ksm = (__global const half2*)(kh + head_dim);
    float part = 0.0f;
    for (uint g = 0u; g < num_groups; ++g) {
      const float2 sm = convert_float2(ksm[g]);
      const float2 kv =
          fma(convert_float2(vload2((g << 4) + lid, kh)), (float2)(sm.x), (float2)(sm.y));
      part = fma(q_reg[g].x, kv.x, fma(q_reg[g].y, kv.y, part));
    }
    const float sc = sub_group_reduce_add(part) * scale;
    const float m_new = fmax(m_val, sc);
    const float alpha = (l_val > 0.0f) ? exp(m_val - m_new) : 0.0f;
    const float pw = exp(sc - m_new);
    l_val = fma(l_val, alpha, pw);
    m_val = m_new;
    __global const uchar* vh = v_cache_q8g32 + kv_off;
    __global const half2* vsm = (__global const half2*)(vh + head_dim);
    for (uint g = 0u; g < num_groups; ++g) {
      const float2 sm = convert_float2(vsm[g]);
      const float2 vv =
          fma(convert_float2(vload2((g << 4) + lid, vh)), (float2)(sm.x), (float2)(sm.y));
      acc[g] = fma((float2)(pw), vv, acc[g] * (float2)(alpha));
    }
  }

  const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
  __global float* dst_pre = (attn_pregate_out != 0)
      ? (attn_pregate_out + (ulong)t * q_dim + (ulong)h * (ulong)head_dim)
      : 0;
  __global float* dst_gat = attn_gated_out + (ulong)t * q_dim + (ulong)h * (ulong)head_dim;
  for (uint g = 0u; g < num_groups; ++g) {
    const float2 pre = acc[g] * (float2)(inv_l);
    const uint idx2 = (g << 4) + lid;
    if (dst_pre != 0) vstore2(pre, idx2, dst_pre);
    const float2 gv = vload2(idx2, gh);
    vstore2((float2)(pre.x * sigmoid_f(gv.x), pre.y * sigmoid_f(gv.y)), idx2, dst_gat);
  }
}

// --- 12e. Native QAT NVFP4 (IEEE E2M1 + OCP FP8 E4M3 g16, 144 B per 256-dim head) ---
inline float nvfp4_e2m1_decode(uint nib) {
  const uint m = nib & 7u;
  const uint sgn = (nib & 8u) << 28;
  uint bits = 0u;
  if (m == 1u) {
    bits = 0x3F000000u;
  } else if (m >= 2u) {
    bits = ((126u + (m >> 1)) << 23) | ((m & 1u) << 22);
  }
  return as_float(sgn | bits);
}

inline uint nvfp4_e2m1_encode(float v) {
  const uint sgn = (v < 0.0f) ? 8u : 0u;
  const float a = fabs(v);
  uint code = 7u;
  if (a <= 0.25f) code = 0u;
  else if (a < 0.75f) code = 1u;
  else if (a <= 1.25f) code = 2u;
  else if (a < 1.75f) code = 3u;
  else if (a <= 2.5f) code = 4u;
  else if (a < 3.5f) code = 5u;
  else if (a <= 5.0f) code = 6u;
  return sgn | code;
}

inline float fp8_e4m3_to_f32(uchar b) {
  const uint exp_bits = (b >> 3) & 0xFu;
  const uint mant = b & 0x7u;
  if (exp_bits == 0u) return (float)mant * (1.0f / 512.0f);
  if (exp_bits == 15u && mant == 7u) return 448.0f;
  const uint f32_bits = ((exp_bits + 120u) << 23) | (mant << 20);
  return as_float(f32_bits);
}

inline uchar f32_to_fp8_e4m3_pos(float x) {
  if (!(x > 0.0f)) return 0u;
  if (x >= 448.0f) return 0x7Eu;
  const uint bits = as_uint(x);
  int e = (int)((bits >> 23) & 0xFFu) - 127;
  uint mant = bits & 0x7FFFFFu;
  if (e < -9) return 0x01u;
  if (e <= -7) {
    const float sc = x * 512.0f;
    uint m = (uint)clamp(ceil(sc), 1.0f, 8.0f);
    if (m >= 8u) return 0x08u;
    return (uchar)m;
  }
  uint e4 = (uint)(e + 7);
  uint m3 = (mant + 0xFFFFFu) >> 20;
  if (m3 >= 8u) { m3 = 0u; e4 += 1u; }
  if (e4 > 15u || (e4 == 15u && m3 >= 7u)) return 0x7Eu;
  return (uchar)((e4 << 3) | m3);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_prepare_qkv_nvfp4_kernel(__global const float* q_gate_raw,
                                           __global const float* k_raw,
                                           __global const float* v_raw,
                                           __global const float* q_norm,
                                           __global const float* k_norm,
                                           __global float* q_out,
                                           __global float* gate_out,
                                           __global uchar* k_cache_nvfp4,
                                           __global uchar* v_cache_nvfp4,
                                           __global const uint* page_table,
                                           uint pt_offset,
                                           uint pos0,
                                           uint T,
                                           uint num_q_heads,
                                           uint num_kv_heads,
                                           uint head_dim,
                                           uint rotary_dim,
                                           float rope_theta,
                                           float eps) {
  const uint wg = get_group_id(0);
  const uint lid = get_local_id(0);
  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint tq = T * num_q_heads;
  const uint n_pairs = rotary_dim >> 1;

  __local float sg_sums[4];
  __local float row_slm[256];

  if (wg < tq) {
    const uint t = wg / num_q_heads;
    const uint h = wg % num_q_heads;
    const uint pos = pos0 + t;
    const ulong q_dim = (ulong)num_q_heads * (ulong)head_dim;
    __global const float* src_q = q_gate_raw + (ulong)t * 2ul * q_dim + (ulong)h * 2ul * (ulong)head_dim;
    __global const float* src_g = src_q + (ulong)head_dim;
    __global float* dst_q = q_out + (ulong)t * q_dim + (ulong)h * (ulong)head_dim;
    __global float* dst_g = gate_out + (ulong)t * q_dim + (ulong)h * (ulong)head_dim;

    float sq = 0.0f;
    for (uint d = lid; d < head_dim; d += 64u) {
      const float v = src_q[d];
      sq = fma(v, v, sq);
      dst_g[d] = src_g[d];
    }
    const float total = wg_reduce_sum_64_sg16(sq, sg_sums);
    const float inv_rms = rsqrt(total / (float)head_dim + eps);
    for (uint j = lid; j < n_pairs; j += 64u) {
      const float x0 = src_q[j] * inv_rms * q_norm[j];
      const float x1 = src_q[j + n_pairs] * inv_rms * q_norm[j + n_pairs];
      float r0, r1;
      rope_neox_pair(x0, x1, j, rotary_dim, pos, rope_theta, &r0, &r1);
      dst_q[j] = r0;
      dst_q[j + n_pairs] = r1;
    }
    for (uint d = rotary_dim + lid; d < head_dim; d += 64u) {
      dst_q[d] = src_q[d] * inv_rms * q_norm[d];
    }
  } else {
    const uint local_wg = wg - tq;
    if (local_wg >= T * num_kv_heads) return;
    const uint t = local_wg / num_kv_heads;
    const uint h = local_wg % num_kv_heads;
    const uint pos = pos0 + t;
    const uint phys_pos = paged_kv_row(pos, page_table, pt_offset);
    const uint num_groups = head_dim >> 4;  // 16 groups of 16 elems for head_dim=256
    const ulong head_bytes = (ulong)(head_dim >> 1) + (ulong)num_groups;  // 128 + 16 = 144 B
    const ulong kv_row_bytes = (ulong)num_kv_heads * head_bytes;
    const ulong kv_dim = (ulong)num_kv_heads * (ulong)head_dim;

    __global const float* src_k = k_raw + (ulong)t * kv_dim + (ulong)h * (ulong)head_dim;
    __global const float* src_v = v_raw + (ulong)t * kv_dim + (ulong)h * (ulong)head_dim;
    __global uchar* dst_k = k_cache_nvfp4 + (ulong)phys_pos * kv_row_bytes + (ulong)h * head_bytes;
    __global uchar* dst_v = v_cache_nvfp4 + (ulong)phys_pos * kv_row_bytes + (ulong)h * head_bytes;

    float sq = 0.0f;
    for (uint d = lid; d < head_dim; d += 64u) {
      const float v = src_k[d];
      sq = fma(v, v, sq);
    }
    const float total = wg_reduce_sum_64_sg16(sq, sg_sums);
    const float inv_rms = rsqrt(total / (float)head_dim + eps);
    for (uint j = lid; j < n_pairs; j += 64u) {
      const float x0 = src_k[j] * inv_rms * k_norm[j];
      const float x1 = src_k[j + n_pairs] * inv_rms * k_norm[j + n_pairs];
      float r0, r1;
      rope_neox_pair(x0, x1, j, rotary_dim, pos, rope_theta, &r0, &r1);
      row_slm[j] = r0;
      row_slm[j + n_pairs] = r1;
    }
    for (uint d = rotary_dim + lid; d < head_dim; d += 64u) {
      row_slm[d] = src_k[d] * inv_rms * k_norm[d];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Quantize K and V in groups of 16 elements (1 SG16 lane per element -> 8 packed bytes + 1 E4M3 scale)
    for (uint g = sg_id; g < num_groups; g += 4u) {
      const uint base = g << 4;
      // K group
      {
        const float val = q8g32_sanitize_f32(row_slm[base + lane]);
        const float amax = sub_group_reduce_max(fabs(val));
        const uchar e4m3 = f32_to_fp8_e4m3_pos(amax * (1.0f / 6.0f));
        const float sc = fp8_e4m3_to_f32(e4m3);
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        const uint nib = nvfp4_e2m1_encode(val * inv);
        const uint peer = intel_sub_group_shuffle_xor(nib, 1u);
        if ((lane & 1u) == 0u) {
          dst_k[(base >> 1) + (lane >> 1)] = (uchar)(nib | (peer << 4));
        }
        if (lane == 0u) dst_k[(head_dim >> 1) + g] = e4m3;
      }
      // V group
      {
        const float val = q8g32_sanitize_f32(src_v[base + lane]);
        const float amax = sub_group_reduce_max(fabs(val));
        const uchar e4m3 = f32_to_fp8_e4m3_pos(amax * (1.0f / 6.0f));
        const float sc = fp8_e4m3_to_f32(e4m3);
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        const uint nib = nvfp4_e2m1_encode(val * inv);
        const uint peer = intel_sub_group_shuffle_xor(nib, 1u);
        if ((lane & 1u) == 0u) {
          dst_v[(base >> 1) + (lane >> 1)] = (uchar)(nib | (peer << 4));
        }
        if (lane == 0u) dst_v[(head_dim >> 1) + g] = e4m3;
      }
    }
  }
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void qsa_flash_decode_gqa8_split_nvfp4_kernel(__global const float* q,
                                                       __global const uchar* k_cache_nvfp4,
                                                       __global const uchar* v_cache_nvfp4,
                                                       __global const uchar* visible_mask,
                                                       __global const uint* page_table,
                                                       uint pt_offset,
                                                       __global float* split_acc,
                                                       __global float2* split_ml,
                                                       uint pos0,
                                                       uint T,
                                                       uint num_q_heads,
                                                       uint num_kv_heads,
                                                       uint num_splits,
                                                       uint use_mask) {
  const uint gqa_group = num_q_heads / num_kv_heads;
  const uint q_chunks = (gqa_group + 7u) >> 3;
  const uint wg = get_group_id(0);
  const uint t = wg % T;
  const uint tmp1 = wg / T;
  const uint q_chunk = tmp1 % q_chunks;
  const uint tmp2 = tmp1 / q_chunks;
  const uint h_kv = tmp2 % num_kv_heads;
  const uint split_id = tmp2 / num_kv_heads;
  if (split_id >= num_splits) return;

  __local uint slm_kv_u32[8][36];  // 1.125 KiB: rows 0..3 = K (144 B), rows 4..7 = V (144 B)

  const uint sg = get_sub_group_id();          // 0..7 (8 SGs = 64 threads)
  const uint lane = get_sub_group_local_id();  // 0..7
  const uint lid = get_local_id(0);
  const uint q_local = q_chunk * 8u + sg;
  const bool q_active = (q_local < gqa_group);
  const uint h = h_kv * gqa_group + q_local;
  const uint seq_stride = pos0 + T;
  const uint visible_seq_len = pos0 + t + 1u;
  const uint total_blocks = (visible_seq_len + 3u) >> 2;
  const ulong ml_idx = ((ulong)(t * num_q_heads + h) * (ulong)num_splits) + (ulong)split_id;

  uint blk_start = 0u, stripe_end = 0u, stride_skip = 0u;
  if (total_blocks <= 1024u) {
    blk_start = (split_id * total_blocks) / num_splits;
    stripe_end = ((split_id + 1u) * total_blocks) / num_splits;
    stride_skip = total_blocks;
    if (blk_start >= stripe_end) {
      if (q_active && lane == 0u) split_ml[ml_idx] = (float2)(-3.402823466e+38f, 0.0f);
      return;
    }
  } else {
    blk_start = split_id * 8u;
    if (blk_start >= total_blocks) {
      if (q_active && lane == 0u) split_ml[ml_idx] = (float2)(-3.402823466e+38f, 0.0f);
      return;
    }
    stripe_end = min(blk_start + 8u, total_blocks);
    stride_skip = (num_splits - 1u) * 8u;
  }

  const float q_scale = 0.0625f * 1.4426950408889634f;
  const ulong q_dim = (ulong)num_q_heads * 256ul;
  const ulong kv_dim_u32 = (ulong)num_kv_heads * 36ul;  // 144 B = 36 uints/head
  float4 qv[8], av[8];
  for (uint g = 0u; g < 8u; ++g) {
    qv[g] = (float4)(0.0f);
    av[g] = (float4)(0.0f);
  }
  if (q_active) {
    __global const float* qh = q + (ulong)t * q_dim + (ulong)h * 256ul;
    for (uint g = 0u; g < 8u; ++g) qv[g] = vload4(g * 8u + lane, qh) * q_scale;
  }

  __global const uint* k_u32 = (__global const uint*)k_cache_nvfp4;
  __global const uint* v_u32 = (__global const uint*)v_cache_nvfp4;
  __global const uchar* vmask = use_mask ? (visible_mask + (ulong)t * (ulong)seq_stride) : 0;
  float m_val = -3.402823466e+38f;
  float l_val = 0.0f;

  uint blk = blk_start;
  while (blk < total_blocks) {
    const uint base_p = blk << 2;
    uint mask_bits = 0u;
    for (uint r = 0u; r < 4u; ++r) {
      const uint p = base_p + r;
      if (p < visible_seq_len && (!use_mask || vmask[p] != 0u)) mask_bits |= (1u << r);
    }
    if (mask_bits != 0u) {
      for (uint idx = lid; idx < 288u; idx += 64u) {
        const uint row_slot = idx / 36u;
        const uint w_off = idx % 36u;
        const uint r = row_slot & 3u;
        uint val = 0u;
        if ((mask_bits & (1u << r)) != 0u) {
          const uint pp = paged_kv_row(base_p + r, page_table, pt_offset);
          const ulong src_off = (ulong)pp * kv_dim_u32 + (ulong)h_kv * 36ul + w_off;
          val = (row_slot < 4u) ? k_u32[src_off] : v_u32[src_off];
        }
        slm_kv_u32[row_slot][w_off] = val;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      if (q_active) {
        // Lane l owns elements [g*32 + l*4 .. +3]: lanes 0..3 -> 16-elem group 2*g, lanes 4..7 -> 2*g+1
        const uint half_g = lane >> 2;
        const uint word_in_g = lane >> 1;  // 0..3 uints per 32-elem chunk (16 bytes = 4 uints)
        const uint half_w = (lane & 1u) * 16u;
        for (uint r = 0u; r < 4u; ++r) {
          if ((mask_bits & (1u << r)) == 0u) continue;
          float part = 0.0f;
          for (uint g = 0u; g < 8u; ++g) {
            const uint g16 = g * 2u + half_g;
            const uint sc_word = slm_kv_u32[r][32u + (g16 >> 2)];
            const float sc = fp8_e4m3_to_f32((uchar)((sc_word >> ((g16 & 3u) * 8u)) & 0xFFu));
            const uint packed = (slm_kv_u32[r][g * 4u + word_in_g] >> half_w) & 0xFFFFu;
            const float4 kv = (float4)(
                nvfp4_e2m1_decode((packed >>  0u) & 0xFu),
                nvfp4_e2m1_decode((packed >>  4u) & 0xFu),
                nvfp4_e2m1_decode((packed >>  8u) & 0xFu),
                nvfp4_e2m1_decode((packed >> 12u) & 0xFu));
            const float4 qg = qv[g];
            part = fma(sc, fma(qg.x, kv.x, fma(qg.y, kv.y, fma(qg.z, kv.z, qg.w * kv.w))), part);
          }
          const float sc_dot = sub_group_reduce_add(part);
          const float m_new = fmax(m_val, sc_dot);
          const float alpha = (l_val > 0.0f) ? native_exp2(m_val - m_new) : 0.0f;
          const float pw = native_exp2(sc_dot - m_new);
          l_val = fma(l_val, alpha, pw);
          m_val = m_new;
          const float4 al4 = (float4)(alpha);
          for (uint g = 0u; g < 8u; ++g) {
            const uint g16 = g * 2u + half_g;
            const uint sc_word = slm_kv_u32[r + 4u][32u + (g16 >> 2)];
            const float sc = fp8_e4m3_to_f32((uchar)((sc_word >> ((g16 & 3u) * 8u)) & 0xFFu));
            const uint packed = (slm_kv_u32[r + 4u][g * 4u + word_in_g] >> half_w) & 0xFFFFu;
            const float4 vv = (float4)(
                nvfp4_e2m1_decode((packed >>  0u) & 0xFu),
                nvfp4_e2m1_decode((packed >>  4u) & 0xFu),
                nvfp4_e2m1_decode((packed >>  8u) & 0xFu),
                nvfp4_e2m1_decode((packed >> 12u) & 0xFu));
            av[g] = fma((float4)(pw * sc), vv, av[g] * al4);
          }
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    blk += 1u;
    if (blk >= stripe_end) {
      blk += stride_skip;
      stripe_end = min(blk + 8u, total_blocks);
    }
  }
  if (q_active) {
    if (lane == 0u) split_ml[ml_idx] = (float2)(m_val, l_val);
    if (l_val > 0.0f) {
      __global float* dst = split_acc + ml_idx * 256ul;
      for (uint g = 0u; g < 8u; ++g) {
        const uint e = g * 32u + lane * 4u;
        dst[q8g32_acc_slot(e + 0u)] = av[g].x;
        dst[q8g32_acc_slot(e + 1u)] = av[g].y;
        dst[q8g32_acc_slot(e + 2u)] = av[g].z;
        dst[q8g32_acc_slot(e + 3u)] = av[g].w;
      }
    }
  }
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void qsa_flash_prefill_nvfp4_kernel(__global const float* q,
                                             __global const float* gate,
                                             __global const uchar* k_cache_nvfp4,
                                             __global const uchar* v_cache_nvfp4,
                                             __global const uint* selected_blocks,
                                             __global const uint* selected_counts,
                                             __global const uint* page_table,
                                             uint pt_offset,
                                             __global float* attn_pregate_out,
                                             __global float* attn_gated_out,
                                             uint pos0,
                                             uint T,
                                             uint num_q_heads,
                                             uint num_kv_heads,
                                             uint kpool,
                                             uint max_blocks,
                                             uint use_compact) {
  const uint gqa_group = num_q_heads / num_kv_heads;
  const uint q_chunks = (gqa_group + 7u) >> 3;
  const uint wg = get_group_id(0);
  const uint t = wg % T;
  const uint tmp = wg / T;
  const uint q_chunk = tmp % q_chunks;
  const uint h_kv = tmp / q_chunks;
  if (h_kv >= num_kv_heads) return;

  __local uint slm_kv_u32[8][36];  // 1.125 KiB

  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint lid = get_local_id(0);
  const uint q_local = q_chunk * 8u + sg;
  const bool valid_h = (q_local < gqa_group);
  const uint h = h_kv * gqa_group + (valid_h ? q_local : 0u);
  const uint visible_seq_len = pos0 + t + 1u;
  const uint n_pool = visible_seq_len / kpool;
  const float scale = 0.0625f;

  const ulong q_dim = (ulong)num_q_heads * 256ul;
  const ulong kv_dim_u32 = (ulong)num_kv_heads * 36ul;
  __global const float* qh = q + (ulong)t * q_dim + (ulong)h * 256ul;
  __global const float* gh = gate + (ulong)t * q_dim + (ulong)h * 256ul;
  __global const uint* k_u32 = (__global const uint*)k_cache_nvfp4;
  __global const uint* v_u32 = (__global const uint*)v_cache_nvfp4;

  float4 qv[8], av[8];
  for (uint g = 0u; g < 8u; ++g) {
    qv[g] = vload4(g * 8u + lane, qh);
    av[g] = (float4)(0.0f);
  }
  float m_val = -3.402823466e+38f;
  float l_val = 0.0f;

  const uint half_g = lane >> 2;
  const uint word_in_g = lane >> 1;
  const uint half_w = (lane & 1u) * 16u;

#define NVFP4_ATTEND_SLM_ROW(R_IDX)                                                                \
  do {                                                                                             \
    float _part = 0.0f;                                                                            \
    for (uint _g = 0u; _g < 8u; ++_g) {                                                            \
      const uint _g16 = _g * 2u + half_g;                                                          \
      const uint _sw = slm_kv_u32[(R_IDX)][32u + (_g16 >> 2)];                                     \
      const float _sc = fp8_e4m3_to_f32((uchar)((_sw >> ((_g16 & 3u) * 8u)) & 0xFFu));             \
      const uint _pk = (slm_kv_u32[(R_IDX)][_g * 4u + word_in_g] >> half_w) & 0xFFFFu;             \
      const float4 _kv = (float4)(nvfp4_e2m1_decode((_pk >>  0u) & 0xFu),                          \
                                  nvfp4_e2m1_decode((_pk >>  4u) & 0xFu),                          \
                                  nvfp4_e2m1_decode((_pk >>  8u) & 0xFu),                          \
                                  nvfp4_e2m1_decode((_pk >> 12u) & 0xFu));                         \
      const float4 _qg = qv[_g];                                                                   \
      _part = fma(_sc, fma(_qg.x, _kv.x, fma(_qg.y, _kv.y, fma(_qg.z, _kv.z, _qg.w * _kv.w))), _part); \
    }                                                                                              \
    const float _s = sub_group_reduce_add(_part) * scale;                                          \
    const float _mn = fmax(m_val, _s);                                                             \
    const float _al = (l_val > 0.0f) ? exp(m_val - _mn) : 0.0f;                                    \
    const float _pw = exp(_s - _mn);                                                               \
    l_val = fma(l_val, _al, _pw);                                                                  \
    m_val = _mn;                                                                                   \
    const float4 _al4 = (float4)(_al);                                                             \
    for (uint _g = 0u; _g < 8u; ++_g) {                                                            \
      const uint _g16 = _g * 2u + half_g;                                                          \
      const uint _sw = slm_kv_u32[(R_IDX) + 4u][32u + (_g16 >> 2)];                                \
      const float _sc = fp8_e4m3_to_f32((uchar)((_sw >> ((_g16 & 3u) * 8u)) & 0xFFu));             \
      const uint _pk = (slm_kv_u32[(R_IDX) + 4u][_g * 4u + word_in_g] >> half_w) & 0xFFFFu;        \
      const float4 _vv = (float4)(nvfp4_e2m1_decode((_pk >>  0u) & 0xFu),                          \
                                  nvfp4_e2m1_decode((_pk >>  4u) & 0xFu),                          \
                                  nvfp4_e2m1_decode((_pk >>  8u) & 0xFu),                          \
                                  nvfp4_e2m1_decode((_pk >> 12u) & 0xFu));                         \
      av[_g] = fma((float4)(_pw * _sc), _vv, av[_g] * _al4);                                       \
    }                                                                                              \
  } while (0)

#define NVFP4_STAGE_AND_ATTEND_4(BASE_P, CNT_R)                                                    \
  do {                                                                                             \
    for (uint _idx = lid; _idx < 288u; _idx += 64u) {                                              \
      const uint _rs = _idx / 36u;                                                                 \
      const uint _wo = _idx % 36u;                                                                 \
      const uint _rr = _rs & 3u;                                                                   \
      uint _val = 0u;                                                                              \
      if (_rr < (CNT_R)) {                                                                         \
        const uint _pp = paged_kv_row((BASE_P) + _rr, page_table, pt_offset);                      \
        const ulong _so = (ulong)_pp * kv_dim_u32 + (ulong)h_kv * 36ul + _wo;                      \
        _val = (_rs < 4u) ? k_u32[_so] : v_u32[_so];                                               \
      }                                                                                            \
      slm_kv_u32[_rs][_wo] = _val;                                                                 \
    }                                                                                              \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                  \
    for (uint _rr = 0u; _rr < (CNT_R); ++_rr) {                                                    \
      NVFP4_ATTEND_SLM_ROW(_rr);                                                                   \
    }                                                                                              \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                  \
  } while (0)

  if (!use_compact) {
    const uint n4 = visible_seq_len >> 2;
    for (uint b = 0u; b < n4; ++b) {
      NVFP4_STAGE_AND_ATTEND_4(b * 4u, 4u);
    }
    const uint rem = visible_seq_len - n4 * 4u;
    if (rem > 0u) {
      NVFP4_STAGE_AND_ATTEND_4(n4 * 4u, rem);
    }
  } else {
    __global const uint* sel_row = selected_blocks + (ulong)t * (ulong)max_blocks;
    const uint cnt = min(selected_counts[t], min(n_pool, max_blocks));
    for (uint i = 0u; i < cnt; ++i) {
      const uint b = sel_row[i];
      if (b < n_pool) {
        for (uint r0 = 0u; r0 < kpool; r0 += 4u) {
          NVFP4_STAGE_AND_ATTEND_4(b * kpool + r0, min(4u, kpool - r0));
        }
      }
    }
    const uint tail0 = n_pool * kpool;
    for (uint r0 = tail0; r0 < visible_seq_len; r0 += 4u) {
      NVFP4_STAGE_AND_ATTEND_4(r0, min(4u, visible_seq_len - r0));
    }
  }

#undef NVFP4_STAGE_AND_ATTEND_4
#undef NVFP4_ATTEND_SLM_ROW

  if (!valid_h) return;
  const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
  const float4 inv4 = (float4)(inv_l);
  __global float* dst_pre = (attn_pregate_out != 0) ? (attn_pregate_out + (ulong)t * q_dim + (ulong)h * 256ul) : 0;
  __global float* dst_gat = attn_gated_out + (ulong)t * q_dim + (ulong)h * 256ul;
  for (uint g = 0u; g < 8u; ++g) {
    const float4 p = av[g] * inv4;
    if (dst_pre != 0) vstore4(p, g * 8u + lane, dst_pre);
    const float4 gv = vload4(g * 8u + lane, gh);
    vstore4(p * (float4)(sigmoid_f(gv.x), sigmoid_f(gv.y), sigmoid_f(gv.z), sigmoid_f(gv.w)),
            g * 8u + lane, dst_gat);
  }
}

// ============================================================================
// 12. v1.6 Ticket 04: Incremental INT8 QSA Indexer Pool Append, M=1..8
//     Query-Shared Single-Read INT8 Verify Scoring (SG=8 dp4a), and
//     Multi-WG Partitioned Histogram Radix Top-K Selector (P = 1..16)
// ============================================================================

inline float qsa_wg_reduce_max_64_sg16(float val, __local float* sg_max) {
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

inline int qsa_dp4a_s8x4(uint a, uint b, int acc) {
  const char4 ca = as_char4(a);
  const char4 cb = as_char4(b);
  acc += (int)ca.x * (int)cb.x;
  acc += (int)ca.y * (int)cb.y;
  acc += (int)ca.z * (int)cb.z;
  acc += (int)ca.w * (int)cb.w;
  return acc;
}

// 12a. Fused T=1 Decode Indexer Q/Kraw + Incremental INT8 Pool Update
//      (single launch, zero extra FP16 pool re-read; bit-identical to batch
//       k_pool_fp16 -> k_pool_i8 when quantizing through FP16 rounding).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_indexer_q_kraw_kpool_i8_decode_kernel(
    __global const float* __restrict__ idx_q_raw,
    __global const float* __restrict__ idx_k_raw,
    __global const float* __restrict__ idx_q_norm,
    __global const float* __restrict__ idx_k_norm,
    __global float* __restrict__ idx_q_out,
    __global ushort* __restrict__ idx_k_raw_cache_fp16,
    __global ushort* __restrict__ idx_k_pool_cache_fp16,
    __global char* __restrict__ idx_k_pool_i8,
    __global ushort* __restrict__ idx_k_pool_i8_scale,
    __global const uint* __restrict__ page_table,
    uint pt_offset,
    uint pos0,
    uint indexer_n_heads,
    uint indexer_head_dim,
    uint rotary_dim,
    float rope_theta,
    uint kpool,
    float eps) {
  const uint wg = get_group_id(0);
  const uint lid = get_local_id(0);  // 0..63 (4 x SG16)
  __local float sg_buf[4];
  __local float lmean[256];
  __local float lrot[256];

  if (wg < indexer_n_heads) {
    const ulong off = (ulong)wg * (ulong)indexer_head_dim;
    __global const float* src = idx_q_raw + off;
    __global float* dst = idx_q_out + off;

    float sq = 0.0f;
    for (uint d = lid; d < indexer_head_dim; d += 64u) {
      const float v = src[d];
      sq = fma(v, v, sq);
    }
    const float total = wg_reduce_sum_64_sg16(sq, sg_buf);
    const float inv_rms = rsqrt(total / (float)indexer_head_dim + eps);

    const uint eff_rot = min(rotary_dim, indexer_head_dim);
    const uint n_pairs = eff_rot >> 1;
    for (uint j = lid; j < n_pairs; j += 64u) {
      const float x0 = src[j] * inv_rms * idx_q_norm[j];
      const float x1 = src[j + n_pairs] * inv_rms * idx_q_norm[j + n_pairs];
      float r0, r1;
      rope_neox_pair(x0, x1, j, eff_rot, pos0, rope_theta, &r0, &r1);
      dst[j] = r0;
      dst[j + n_pairs] = r1;
    }
    for (uint d = eff_rot + lid; d < indexer_head_dim; d += 64u) {
      dst[d] = src[d] * inv_rms * idx_q_norm[d];
    }
  } else if (wg == indexer_n_heads) {
    const uint p_pos = paged_kv_row(pos0, page_table, pt_offset);
    __global ushort* kraw_dst = idx_k_raw_cache_fp16 + (ulong)p_pos * (ulong)indexer_head_dim;
    for (uint d = lid; d < indexer_head_dim; d += 64u) {
      kraw_dst[d] = f32_to_u16(idx_k_raw[d]);
    }
    if (kpool > 0u && ((pos0 + 1u) % kpool) == 0u && indexer_head_dim <= 256u) {
      barrier(CLK_GLOBAL_MEM_FENCE);
      const uint b = pos0 / kpool;
      const uint block_pos = b * kpool;
      const uint p_pool = paged_pool_row(b, page_table, pt_offset);
      const float inv_kp = 1.0f / (float)kpool;

      float sq = 0.0f;
      for (uint d = lid; d < indexer_head_dim; d += 64u) {
        float acc = 0.0f;
        for (uint r = 0u; r < kpool; ++r) {
          const uint p_r = paged_kv_row(block_pos + r, page_table, pt_offset);
          acc += u16_to_f32(idx_k_raw_cache_fp16[(ulong)p_r * (ulong)indexer_head_dim + (ulong)d]);
        }
        const float m = acc * inv_kp;
        lmean[d] = m;
        sq = fma(m, m, sq);
      }
      const float total = wg_reduce_sum_64_sg16(sq, sg_buf);
      const float inv_rms = rsqrt(total / (float)indexer_head_dim + eps);

      __global ushort* fp16_dst =
          (idx_k_pool_cache_fp16 != 0)
              ? (idx_k_pool_cache_fp16 + (ulong)p_pool * (ulong)indexer_head_dim)
              : 0;
      const uint eff_rot = min(rotary_dim, indexer_head_dim);
      const uint n_pairs = eff_rot >> 1;
      float local_max = 0.0f;
      for (uint j = lid; j < n_pairs; j += 64u) {
        const float x0 = lmean[j] * inv_rms * idx_k_norm[j];
        const float x1 = lmean[j + n_pairs] * inv_rms * idx_k_norm[j + n_pairs];
        float r0, r1;
        rope_neox_pair(x0, x1, j, eff_rot, block_pos, rope_theta, &r0, &r1);
        const ushort h0 = f32_to_u16(r0);
        const ushort h1 = f32_to_u16(r1);
        if (fp16_dst != 0) {
          fp16_dst[j] = h0;
          fp16_dst[j + n_pairs] = h1;
        }
        const float f0 = u16_to_f32(h0);
        const float f1 = u16_to_f32(h1);
        lrot[j] = f0;
        lrot[j + n_pairs] = f1;
        local_max = fmax(local_max, fmax(fabs(f0), fabs(f1)));
      }
      for (uint d = eff_rot + lid; d < indexer_head_dim; d += 64u) {
        const ushort hd = f32_to_u16(lmean[d] * inv_rms * idx_k_norm[d]);
        if (fp16_dst != 0) fp16_dst[d] = hd;
        const float fd = u16_to_f32(hd);
        lrot[d] = fd;
        local_max = fmax(local_max, fabs(fd));
      }
      const float rmax = qsa_wg_reduce_max_64_sg16(local_max, sg_buf);
      const half h_sc = (half)((rmax > 0.0f) ? (rmax * (1.0f / 127.0f)) : 0.0f);
      const float f_sc = (float)h_sc;
      const float inv_sc = (f_sc > 0.0f) ? (1.0f / f_sc) : 0.0f;
      if (lid == 0u) idx_k_pool_i8_scale[p_pool] = as_ushort(h_sc);
      __global char* i8_dst = idx_k_pool_i8 + (ulong)p_pool * (ulong)indexer_head_dim;
      for (uint d = lid; d < indexer_head_dim; d += 64u) {
        const float qv = clamp(lrot[d] * inv_sc, -127.0f, 127.0f);
        const char4 q4 = convert_char4_sat_rte((float4)(qv, 0.0f, 0.0f, 0.0f));
        i8_dst[d] = q4.x;
      }
    }
  }
}

// 12b. Incremental M = 1..8 (or arbitrary num_new_pools) INT8 Indexer Pool Append
//      Computes newly completed pools [first_pool .. first_pool + num_new_pools - 1]
//      directly from idx_k_raw_cache_fp16 -> idx_k_pool_i8 + idx_k_pool_i8_scale
//      (and optionally updates idx_k_pool_cache_fp16 if non-null).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_indexer_k_pool_i8_append_kernel(
    __global const ushort* __restrict__ idx_k_raw_cache_fp16,
    __global const float* __restrict__ idx_k_norm,
    __global ushort* __restrict__ idx_k_pool_cache_fp16,
    __global char* __restrict__ idx_k_pool_i8,
    __global ushort* __restrict__ idx_k_pool_i8_scale,
    __global const uint* __restrict__ page_table,
    uint pt_offset,
    uint first_pool,
    uint num_new_pools,
    uint indexer_head_dim,
    uint rotary_dim,
    float rope_theta,
    uint kpool,
    float eps) {
  const uint pi = get_group_id(0);
  const uint lid = get_local_id(0);  // 0..63 (4 x SG16)
  if (pi >= num_new_pools || kpool == 0u || indexer_head_dim > 256u) return;

  const uint b = first_pool + pi;
  const uint block_pos = b * kpool;
  const uint p_pool = paged_pool_row(b, page_table, pt_offset);
  const float inv_kp = 1.0f / (float)kpool;

  __local float sg_buf[4];
  __local float lmean[256];
  __local float lrot[256];

  float sq = 0.0f;
  for (uint d = lid; d < indexer_head_dim; d += 64u) {
    float acc = 0.0f;
    for (uint r = 0u; r < kpool; ++r) {
      const uint p_r = paged_kv_row(block_pos + r, page_table, pt_offset);
      acc += u16_to_f32(idx_k_raw_cache_fp16[(ulong)p_r * (ulong)indexer_head_dim + (ulong)d]);
    }
    const float m = acc * inv_kp;
    lmean[d] = m;
    sq = fma(m, m, sq);
  }
  const float total = wg_reduce_sum_64_sg16(sq, sg_buf);
  const float inv_rms = rsqrt(total / (float)indexer_head_dim + eps);

  __global ushort* fp16_dst =
      (idx_k_pool_cache_fp16 != 0)
          ? (idx_k_pool_cache_fp16 + (ulong)p_pool * (ulong)indexer_head_dim)
          : 0;
  const uint eff_rot = min(rotary_dim, indexer_head_dim);
  const uint n_pairs = eff_rot >> 1;
  float local_max = 0.0f;
  for (uint j = lid; j < n_pairs; j += 64u) {
    const float x0 = lmean[j] * inv_rms * idx_k_norm[j];
    const float x1 = lmean[j + n_pairs] * inv_rms * idx_k_norm[j + n_pairs];
    float r0, r1;
    rope_neox_pair(x0, x1, j, eff_rot, block_pos, rope_theta, &r0, &r1);
    const ushort h0 = f32_to_u16(r0);
    const ushort h1 = f32_to_u16(r1);
    if (fp16_dst != 0) {
      fp16_dst[j] = h0;
      fp16_dst[j + n_pairs] = h1;
    }
    const float f0 = u16_to_f32(h0);
    const float f1 = u16_to_f32(h1);
    lrot[j] = f0;
    lrot[j + n_pairs] = f1;
    local_max = fmax(local_max, fmax(fabs(f0), fabs(f1)));
  }
  for (uint d = eff_rot + lid; d < indexer_head_dim; d += 64u) {
    const ushort hd = f32_to_u16(lmean[d] * inv_rms * idx_k_norm[d]);
    if (fp16_dst != 0) fp16_dst[d] = hd;
    const float fd = u16_to_f32(hd);
    lrot[d] = fd;
    local_max = fmax(local_max, fabs(fd));
  }

  const float rmax = qsa_wg_reduce_max_64_sg16(local_max, sg_buf);
  const half h_sc = (half)((rmax > 0.0f) ? (rmax * (1.0f / 127.0f)) : 0.0f);
  const float f_sc = (float)h_sc;
  const float inv_sc = (f_sc > 0.0f) ? (1.0f / f_sc) : 0.0f;
  if (lid == 0u) idx_k_pool_i8_scale[p_pool] = as_ushort(h_sc);
  __global char* i8_dst = idx_k_pool_i8 + (ulong)p_pool * (ulong)indexer_head_dim;
  for (uint d = lid; d < indexer_head_dim; d += 64u) {
    const float qv = clamp(lrot[d] * inv_sc, -127.0f, 127.0f);
    const char4 q4 = convert_char4_sat_rte((float4)(qv, 0.0f, 0.0f, 0.0f));
    i8_dst[d] = q4.x;
  }
}

// 12c. Query-Shared Single-Read INT8 Verify Indexer Score Kernel (M = 1..8)
//      SG=8, lx=64 (8 subgroups/WG), 4.125 KiB SLM.
//      Quantizes all M*4 query rows ONCE into SLM, then loads each compressed
//      128-byte INT8 pool block ONCE via `intel_sub_group_block_read4` into
//      registers and scores all M queries against it via exact INT32 dp4a!
//      4-8x less DRAM traffic vs scanning FP16 M separate times; bit-identical
//      to `qsa_indexer_scores_i8_xmx_prefill_kernel` (`dpas.8x8x32`).
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void qsa_indexer_scores_i8_verify_kernel(
    __global const float* __restrict__ idx_q,
    __global const char* __restrict__ idx_k_pool_i8,
    __global const ushort* __restrict__ idx_k_pool_i8_scale,
    __global const uint* __restrict__ page_table,
    uint pt_offset,
    __global float* __restrict__ idx_scores,
    uint pos0,
    uint T,
    uint indexer_n_heads,
    uint indexer_head_dim,
    uint kpool,
    uint indexer_budget) {
  __local uint lQ_i8[8][4][32];  // 4 KiB
  __local float lQ_sc[8][4];     // 128 B

  if (T == 0u || kpool == 0u) return;
  const uint max_top_pools = indexer_budget / kpool;
  const uint seq_stride = pos0 + T;
  const uint n_pool_max = seq_stride / kpool;
  if (n_pool_max <= max_top_pools) return;

  const uint pool_stride = (seq_stride / kpool) + 1u;
  const float scale = rsqrt((float)indexer_head_dim);
  const uint wg = get_group_id(0);
  const uint num_wgs = get_num_groups(0);
  const uint sg = get_sub_group_id();          // 0..7
  const uint lane = get_sub_group_local_id();  // 0..7
  const uint sg_global = wg * 8u + sg;
  const uint total_sgs = num_wgs * 8u;

  if (indexer_n_heads == 4u && indexer_head_dim == 128u && T <= 8u) {

    // Each of the 8 SGs quantizes 4 query rows -> covers all 8 * 4 = 32 rows!
    for (uint r = 0u; r < 4u; ++r) {
      const uint q_row = sg * 4u + r;
      const uint t = q_row >> 2;
      const uint h = q_row & 3u;
      const bool active = (t < T) && (((pos0 + t + 1u) / kpool) > max_top_pools);
      float4 v0 = (float4)(0.0f), v1 = (float4)(0.0f), v2 = (float4)(0.0f), v3 = (float4)(0.0f);
      if (active) {
        __global const float* iq_row = idx_q + (ulong)t * 512ul + (ulong)h * 128ul;
        v0 = vload4(0u * 8u + lane, iq_row);
        v1 = vload4(1u * 8u + lane, iq_row);
        v2 = vload4(2u * 8u + lane, iq_row);
        v3 = vload4(3u * 8u + lane, iq_row);
      }
      const float4 vmax4 = fmax(fmax(fabs(v0), fabs(v1)), fmax(fabs(v2), fabs(v3)));
      const float rmax = sub_group_reduce_max(fmax(fmax(vmax4.x, vmax4.y), fmax(vmax4.z, vmax4.w)));
      const float sc = (rmax > 1.0e-30f) ? (rmax * (1.0f / 127.0f)) : 0.0f;
      const float inv = (rmax > 1.0e-30f) ? (127.0f / rmax) : 0.0f;
      if (lane == 0u) lQ_sc[t][h] = sc * scale;
      lQ_i8[t][h][0u * 8u + lane] = as_uint(convert_char4_sat_rte(v0 * inv));
      lQ_i8[t][h][1u * 8u + lane] = as_uint(convert_char4_sat_rte(v1 * inv));
      lQ_i8[t][h][2u * 8u + lane] = as_uint(convert_char4_sat_rte(v2 * inv));
      lQ_i8[t][h][3u * 8u + lane] = as_uint(convert_char4_sat_rte(v3 * inv));
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    __global const uint* kpool_u32 = (__global const uint*)idx_k_pool_i8;
    for (uint b = sg_global; b < n_pool_max; b += total_sgs) {
      const uint p_pool = paged_pool_row(b, page_table, pt_offset);
      const uint4 ku = intel_sub_group_block_read4(kpool_u32 + (ulong)p_pool * 32ul);
      const float ksc = u16_to_f32(idx_k_pool_i8_scale[p_pool]);

      for (uint t = 0u; t < T; ++t) {
        const uint n_pool_t = (pos0 + t + 1u) / kpool;
        if (n_pool_t <= max_top_pools || b >= n_pool_t) continue;
        float score_t = 0.0f;
        #pragma unroll
        for (uint h = 0u; h < 4u; ++h) {
          int acc = 0;
          acc = qsa_dp4a_s8x4(lQ_i8[t][h][0u * 8u + lane], ku.x, acc);
          acc = qsa_dp4a_s8x4(lQ_i8[t][h][1u * 8u + lane], ku.y, acc);
          acc = qsa_dp4a_s8x4(lQ_i8[t][h][2u * 8u + lane], ku.z, acc);
          acc = qsa_dp4a_s8x4(lQ_i8[t][h][3u * 8u + lane], ku.w, acc);
          const int d_sum = sub_group_reduce_add(acc);
          const float sh = (float)d_sum * (lQ_sc[t][h] * ksc);
          score_t += fmax(sh, 0.0f);
        }
        if (lane == 0u) {
          idx_scores[(ulong)t * (ulong)pool_stride + (ulong)b] = score_t;
        }
      }
    }
    return;
  }

  // Generic fallback for arbitrary (indexer_n_heads, indexer_head_dim, T)
  const uint lid = get_local_id(0);
  const uint gid = wg * 64u + lid;
  const uint gstride = num_wgs * 64u;
  const uint iq_len = indexer_n_heads * indexer_head_dim;
  for (uint b = gid; b < n_pool_max; b += gstride) {
    const uint p_pool = paged_pool_row(b, page_table, pt_offset);
    __global const char* kb = idx_k_pool_i8 + (ulong)p_pool * (ulong)indexer_head_dim;
    const float ksc = u16_to_f32(idx_k_pool_i8_scale[p_pool]);
    for (uint t = 0u; t < T; ++t) {
      const uint n_pool_t = (pos0 + t + 1u) / kpool;
      if (n_pool_t <= max_top_pools || b >= n_pool_t) continue;
      float score_t = 0.0f;
      for (uint h = 0u; h < indexer_n_heads; ++h) {
        __global const float* qh = idx_q + (ulong)t * (ulong)iq_len + (ulong)h * (ulong)indexer_head_dim;
        float rmax = 0.0f;
        for (uint d = 0u; d < indexer_head_dim; ++d) rmax = fmax(rmax, fabs(qh[d]));
        const float qsc = (rmax > 1.0e-30f) ? ((rmax * (1.0f / 127.0f)) * scale) : 0.0f;
        const float inv = (rmax > 1.0e-30f) ? (127.0f / rmax) : 0.0f;
        int dot = 0;
        for (uint d = 0u; d < indexer_head_dim; ++d) {
          const char4 q4 = convert_char4_sat_rte((float4)(qh[d] * inv, 0.0f, 0.0f, 0.0f));
          dot += (int)q4.x * (int)kb[d];
        }
        const float sh = (float)dot * (qsc * ksc);
        score_t += fmax(sh, 0.0f);
      }
      idx_scores[(ulong)t * (ulong)pool_stride + (ulong)b] = score_t;
    }
  }
}

// 12d. Multi-Workgroup Partitioned Histogram Radix Top-K Selector (1 <= P <= 16)
//      4-stage pipeline (`hist_part` -> `hist_reduce` x 3 passes, `part_count`, `part_emit`).
//      Guarantees 100% bit-identical ascending block IDs and deterministic lower-index
//      tie-breaking vs single-WG `qsa_indexer_select_compact_from_scores_kernel`.

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_radix_hist_part_kernel(__global const float* __restrict__ idx_scores,
                                         __global const uint* __restrict__ radix_state,
                                         __global uint* __restrict__ part_hist,
                                         uint pos0,
                                         uint T,
                                         uint P,
                                         uint kpool,
                                         uint indexer_budget,
                                         uint pass) {
  const uint wg = get_group_id(0);
  const uint t = wg / P;
  const uint p = wg % P;
  const uint lid = get_local_id(0);  // 0..255 (16 x SG16)
  if (t >= T || p >= P) return;

  const uint visible_seq_len = pos0 + t + 1u;
  const uint n_pool = visible_seq_len / kpool;
  const uint max_top_pools = indexer_budget / kpool;
  if (n_pool <= max_top_pools || max_top_pools == 0u) return;

  const uint seq_stride = pos0 + T;
  const uint pool_stride = (seq_stride / kpool) + 1u;
  const uint chunk = (n_pool + P - 1u) / P;
  const uint b_start = p * chunk;
  const uint b_end = min(b_start + chunk, n_pool);

  const uint shift = (pass == 0u) ? 21u : ((pass == 1u) ? 10u : 0u);
  const uint nbins = (pass == 2u) ? 1024u : 2048u;
  const uint prefix = (pass == 0u) ? 0u : radix_state[(ulong)t * 4ul + 0ul];
  const uint pmask = (pass == 0u) ? 0u : radix_state[(ulong)t * 4ul + 1ul];

  __local uint hist[2048];
  for (uint i = lid; i < nbins; i += 256u) hist[i] = 0u;
  barrier(CLK_LOCAL_MEM_FENCE);

  __global const float* scores = idx_scores + (ulong)t * (ulong)pool_stride;
  for (uint b = b_start + lid; b < b_end; b += 256u) {
    const uint k = float_to_sortable_u32(scores[b]);
    if ((k & pmask) == prefix) {
      atomic_inc((volatile __local uint*)&hist[(k >> shift) & (nbins - 1u)]);
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  __global uint* dst = part_hist + ((ulong)t * (ulong)P + (ulong)p) * 2048ul;
  for (uint i = lid; i < nbins; i += 256u) {
    dst[i] = hist[i];
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_radix_hist_reduce_kernel(__global const uint* __restrict__ part_hist,
                                           __global uint* __restrict__ radix_state,
                                           uint pos0,
                                           uint T,
                                           uint P,
                                           uint kpool,
                                           uint indexer_budget,
                                           uint pass) {
  const uint t = get_group_id(0);
  const uint lid = get_local_id(0);  // 0..255 (16 x SG16)
  if (t >= T) return;

  const uint visible_seq_len = pos0 + t + 1u;
  const uint n_pool = visible_seq_len / kpool;
  const uint max_top_pools = indexer_budget / kpool;
  if (n_pool <= max_top_pools || max_top_pools == 0u) return;

  const uint sg_id = get_sub_group_id();        // 0..15
  const uint lane = get_sub_group_local_id();   // 0..15
  const uint shift = (pass == 0u) ? 21u : ((pass == 1u) ? 10u : 0u);
  const uint nbins = (pass == 2u) ? 1024u : 2048u;
  const uint prefix = (pass == 0u) ? 0u : radix_state[(ulong)t * 4ul + 0ul];
  const uint pmask = (pass == 0u) ? 0u : radix_state[(ulong)t * 4ul + 1ul];
  const uint need = (pass == 0u) ? max_top_pools : radix_state[(ulong)t * 4ul + 2ul];

  __local uint hist[2048];
  __local uint sg_counts[16];
  __local uint lres[2];

  const ulong t_base = (ulong)t * (ulong)P * 2048ul;
  for (uint i = lid; i < nbins; i += 256u) {
    uint sum = 0u;
    for (uint p = 0u; p < P; ++p) {
      sum += part_hist[t_base + (ulong)p * 2048ul + (ulong)i];
    }
    hist[i] = sum;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  const uint per = nbins >> 8;  // 8 for 2048 bins, 4 for 1024 bins
  const uint hi_bin = nbins - per * lid;
  uint my_sum = 0u;
  for (uint j = 0u; j < per; ++j) my_sum += hist[hi_bin - 1u - j];

  const uint sg_excl = sub_group_scan_exclusive_add(my_sum);
  const uint sg_tot = sub_group_reduce_add(my_sum);
  if (lane == 0u) sg_counts[sg_id] = sg_tot;
  barrier(CLK_LOCAL_MEM_FENCE);

  const uint lane_cnt = sg_counts[lane];
  const uint sg_prefix = sub_group_broadcast(sub_group_scan_exclusive_add(lane_cnt), sg_id);
  uint run = sg_prefix + sg_excl;
  for (uint j = 0u; j < per; ++j) {
    const uint d = hi_bin - 1u - j;
    const uint c = hist[d];
    if (run < need && run + c >= need) {
      lres[0] = d;
      lres[1] = run;
    }
    run += c;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  if (lid == 0u) {
    const uint dsel = lres[0];
    const uint above_here = lres[1];
    const uint new_need = need - above_here;
    radix_state[(ulong)t * 4ul + 0ul] = prefix | (dsel << shift);
    radix_state[(ulong)t * 4ul + 1ul] = pmask | ((nbins - 1u) << shift);
    radix_state[(ulong)t * 4ul + 2ul] = new_need;
    if (pass == 2u) {
      radix_state[(ulong)t * 4ul + 3ul] = new_need;  // rem_needed
    }
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_radix_part_count_kernel(__global const float* __restrict__ idx_scores,
                                          __global const uint* __restrict__ radix_state,
                                          __global uint* __restrict__ part_counts,
                                          uint pos0,
                                          uint T,
                                          uint P,
                                          uint kpool,
                                          uint indexer_budget) {
  const uint wg = get_group_id(0);
  const uint t = wg / P;
  const uint p = wg % P;
  const uint lid = get_local_id(0);  // 0..255 (16 x SG16)
  if (t >= T || p >= P) return;

  const uint visible_seq_len = pos0 + t + 1u;
  const uint n_pool = visible_seq_len / kpool;
  const uint max_top_pools = indexer_budget / kpool;
  if (n_pool <= max_top_pools || max_top_pools == 0u) return;

  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint seq_stride = pos0 + T;
  const uint pool_stride = (seq_stride / kpool) + 1u;
  const uint chunk = (n_pool + P - 1u) / P;
  const uint b_start = p * chunk;
  const uint b_end = min(b_start + chunk, n_pool);
  const uint thresh_key = radix_state[(ulong)t * 4ul + 0ul];

  __global const float* scores = idx_scores + (ulong)t * (ulong)pool_stride;
  uint c_abv = 0u;
  uint c_eq = 0u;
  for (uint b = b_start + lid; b < b_end; b += 256u) {
    const uint k = float_to_sortable_u32(scores[b]);
    c_abv += (k > thresh_key) ? 1u : 0u;
    c_eq += (k == thresh_key) ? 1u : 0u;
  }

  __local uint sg_abv[16];
  __local uint sg_eq[16];
  const uint s_abv = sub_group_reduce_add(c_abv);
  const uint s_eq = sub_group_reduce_add(c_eq);
  if (lane == 0u) {
    sg_abv[sg_id] = s_abv;
    sg_eq[sg_id] = s_eq;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  const uint tot_abv = sub_group_reduce_add(sg_abv[lane]);
  const uint tot_eq = sub_group_reduce_add(sg_eq[lane]);
  barrier(CLK_LOCAL_MEM_FENCE);

  if (lid == 0u) {
    const ulong dst = ((ulong)t * (ulong)P + (ulong)p) * 2ul;
    part_counts[dst + 0ul] = tot_abv;
    part_counts[dst + 1ul] = tot_eq;
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_radix_part_emit_kernel(__global const float* __restrict__ idx_scores,
                                         __global const uint* __restrict__ radix_state,
                                         __global const uint* __restrict__ part_counts,
                                         __global uint* __restrict__ selected_blocks_out,
                                         __global uint* __restrict__ selected_counts_out,
                                         __global uchar* __restrict__ visible_mask_out,
                                         uint visible_mask_stride,
                                         uint pos0,
                                         uint T,
                                         uint P,
                                         uint kpool,
                                         uint indexer_budget) {
  const uint wg = get_group_id(0);
  const uint t = wg / P;
  const uint p = wg % P;
  const uint lid = get_local_id(0);  // 0..255 (16 x SG16)
  if (t >= T || p >= P) return;

  __local uint sg_counts[16];

  const uint seq_stride = pos0 + T;
  const uint visible_seq_len = pos0 + t + 1u;
  const uint n_pool = visible_seq_len / kpool;
  const uint max_top_pools = indexer_budget / kpool;
  const uint eff_mask_stride = (visible_mask_stride != 0u) ? visible_mask_stride : seq_stride;
  __global uchar* mask =
      (visible_mask_out != 0) ? (visible_mask_out + (ulong)t * (ulong)eff_mask_stride) : 0;
  const bool mask_u32_aligned = (mask != 0) && (((ulong)mask & 3ul) == 0ul) && (kpool == 4u);

  if (max_top_pools == 0u) {
    if (selected_counts_out != 0 && p == 0u && lid == 0u) selected_counts_out[t] = 0u;
    if (mask != 0 && p == P - 1u) {
      for (uint pos = lid; pos < seq_stride; pos += 256u) mask[pos] = (uchar)0;
    }
    return;
  }

  __global uint* out_blocks =
      (selected_blocks_out != 0) ? (selected_blocks_out + (ulong)t * (ulong)max_top_pools) : 0;
  const uint chunk = (n_pool + P - 1u) / P;
  const uint b_start = p * chunk;
  const uint b_end = min(b_start + chunk, n_pool);

  if (n_pool <= max_top_pools) {
    for (uint b = b_start + lid; b < b_end; b += 256u) {
      if (out_blocks != 0) out_blocks[b] = b;
      if (mask != 0) {
        if (mask_u32_aligned) {
          ((__global uint*)mask)[b] = 0x01010101u;
        } else {
          for (uint r = 0u; r < kpool; ++r) mask[(ulong)b * (ulong)kpool + (ulong)r] = (uchar)1;
        }
      }
    }
    if (selected_counts_out != 0 && p == 0u && lid == 0u) selected_counts_out[t] = n_pool;
    if (mask != 0 && p == P - 1u) {
      for (uint pos = n_pool * kpool + lid; pos < visible_seq_len; pos += 256u) {
        mask[pos] = (uchar)1;
      }
      for (uint pos = visible_seq_len + lid; pos < seq_stride; pos += 256u) {
        mask[pos] = (uchar)0;
      }
    }
    return;
  }

  if (selected_counts_out != 0 && p == 0u && lid == 0u) {
    selected_counts_out[t] = max_top_pools;
  }
  if (mask != 0 && p == P - 1u) {
    for (uint pos = n_pool * kpool + lid; pos < visible_seq_len; pos += 256u) {
      mask[pos] = (uchar)1;
    }
    for (uint pos = visible_seq_len + lid; pos < seq_stride; pos += 256u) {
      mask[pos] = (uchar)0;
    }
  }

  const uint sg_id = get_sub_group_id();        // 0..15
  const uint lane = get_sub_group_local_id();   // 0..15
  const uint thresh_key = radix_state[(ulong)t * 4ul + 0ul];
  const uint rem_needed = radix_state[(ulong)t * 4ul + 3ul];

  // Single-subgroup P-way prefix sum (P <= 16) for exact deterministic global offset & tie quota
  const ulong base_pc = (ulong)t * (ulong)P * 2ul;
  const uint my_abv = (lane < P) ? part_counts[base_pc + (ulong)lane * 2ul + 0ul] : 0u;
  const uint my_eq = (lane < P) ? part_counts[base_pc + (ulong)lane * 2ul + 1ul] : 0u;
  const uint eq_excl = sub_group_scan_exclusive_add(my_eq);
  const uint ties_rem_before = (rem_needed > eq_excl) ? (rem_needed - eq_excl) : 0u;
  const uint my_ties_taken = min(my_eq, ties_rem_before);
  const uint my_sel = my_abv + my_ties_taken;
  const uint out_excl = sub_group_scan_exclusive_add(my_sel);

  const uint tie_offset_p = sub_group_broadcast(eq_excl, p);
  const uint out_offset_p = sub_group_broadcast(out_excl, p);
  const uint my_sel_p = sub_group_broadcast(my_sel, p);
  const uint my_ties_p = sub_group_broadcast(my_ties_taken, p);
  const uint my_eq_p = sub_group_broadcast(my_eq, p);
  if (my_sel_p == 0u) {
    if (mask != 0) {
      for (uint b = b_start + lid; b < b_end; b += 256u) {
        if (mask_u32_aligned) {
          ((__global uint*)mask)[b] = 0u;
        } else {
          for (uint r = 0u; r < kpool; ++r) mask[(ulong)b * (ulong)kpool + (ulong)r] = (uchar)0;
        }
      }
    }
    return;
  }

  const uint pool_stride = (seq_stride / kpool) + 1u;
  __global const float* scores = idx_scores + (ulong)t * (ulong)pool_stride;

  const bool need_tie_scan = (my_ties_p < my_eq_p) && (my_ties_p > 0u);
  const bool take_all_eq = (my_ties_p == my_eq_p) && (my_eq_p > 0u);
  uint tied_seen = tie_offset_p;
  uint out_cursor = out_offset_p;
  const uint out_end = out_offset_p + my_sel_p;

  for (uint b0 = b_start; b0 < b_end; b0 += 256u) {
    const uint b = b0 + lid;
    const bool in_range = (b < b_end);
    const uint key = in_range ? float_to_sortable_u32(scores[b]) : 0u;

    uint sel = 0u;
    if (take_all_eq) {
      sel = (in_range && key >= thresh_key) ? 1u : 0u;
    } else if (!need_tie_scan) {
      sel = (in_range && key > thresh_key) ? 1u : 0u;
    } else {
      const uint is_tie = (in_range && key == thresh_key) ? 1u : 0u;
      const uint tie_sg_excl = sub_group_scan_exclusive_add(is_tie);
      const uint tie_sg_tot = sub_group_reduce_add(is_tie);
      if (lane == 0u) sg_counts[sg_id] = tie_sg_tot;
      barrier(CLK_LOCAL_MEM_FENCE);

      const uint tie_lane_cnt = sg_counts[lane];
      const uint tie_prefix_by_sg = sub_group_scan_exclusive_add(tie_lane_cnt);
      const uint tie_wg_total = sub_group_reduce_add(tie_lane_cnt);
      const uint tie_wg_prefix = sub_group_broadcast(tie_prefix_by_sg, sg_id);
      const uint tie_rank = tied_seen + tie_wg_prefix + tie_sg_excl;
      tied_seen += tie_wg_total;
      barrier(CLK_LOCAL_MEM_FENCE);

      sel = (in_range && (key > thresh_key || (is_tie != 0u && tie_rank < rem_needed))) ? 1u : 0u;
    }

    if (mask != 0 && in_range) {
      if (mask_u32_aligned) {
        ((__global uint*)mask)[b] = (sel != 0u) ? 0x01010101u : 0u;
      } else {
        const uchar mv = (sel != 0u) ? (uchar)1 : (uchar)0;
        for (uint r = 0u; r < kpool; ++r) mask[(ulong)b * (ulong)kpool + (ulong)r] = mv;
      }
    }

    if (out_blocks != 0) {
      const uint out_sg_excl = sub_group_scan_exclusive_add(sel);
      const uint out_sg_tot = sub_group_reduce_add(sel);
      if (lane == 0u) sg_counts[sg_id] = out_sg_tot;
      barrier(CLK_LOCAL_MEM_FENCE);

      const uint out_lane_cnt = sg_counts[lane];
      const uint out_prefix_by_sg = sub_group_scan_exclusive_add(out_lane_cnt);
      const uint out_wg_total = sub_group_reduce_add(out_lane_cnt);
      const uint out_wg_prefix = sub_group_broadcast(out_prefix_by_sg, sg_id);
      barrier(CLK_LOCAL_MEM_FENCE);

      if (sel != 0u) {
        const uint dst_idx = out_cursor + out_wg_prefix + out_sg_excl;
        if (dst_idx < max_top_pools) {
          out_blocks[dst_idx] = b;
        }
      }
      out_cursor += out_wg_total;
      if (mask == 0 && out_cursor >= out_end) break;
    }
  }
}

// ============================================================================
// 15. ARCJet v1.7 Ticket 01: Split-S Compact-Block Q8G32 Sparse Attention
//     (`M = 1..8`, GQA-8 `HQ = 16, HKV = 2, HD = 256`, `kpool = 4`)
//
// Iterates strictly over the `<= 512` compact selected block IDs per query row
// (`selected_blocks[t * max_blocks + bi]`, count `selected_counts[t]`) plus the
// `0..3` causal unpooled tail tokens `[n_pool * 4 .. pos0 + t]`, partitioned
// evenly across `num_splits` work-groups per `(t, h_kv, q_chunk)`.
// - Zero `visible_mask[200,000]` scan and zero `seq_stride % 4 != 0` alignment
//   cliff (eliminating the A3 `M = 5` explosion).
// - Zero cross-row SLM barriers; matches the proven 0-spill `arl-h` register
//   and 8 KiB single-buffered all-float SLM footprint of
//   `qsa_flash_decode_gqa8_split_q8g32_kernel` (8 WGs/Xe-core = 64 WGs/wave).
// - Feeds directly into `qsa_flash_decode_gqa8_reduce_kernel`; empty splits
//   (`split_id >= active_blocks` or all-OOB splits) emit `(-FLT_MAX, 0.0f)`.
// - Supports optional 64-token paged KV (`page_table == 0` for contiguous).
// - Mutable `pos0` argument at kernel arg index 9 for pre-recorded graphs.
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_flash_compact_gqa8_split_q8g32_kernel(
    __global const float* __restrict__ q,
    __global const uchar* __restrict__ k_cache_q8g32,
    __global const uchar* __restrict__ v_cache_q8g32,
    __global const uint* __restrict__ selected_blocks,
    __global const uint* __restrict__ selected_counts,
    __global const uint* __restrict__ page_table,
    uint pt_offset,
    __global float* __restrict__ split_acc,
    __global float2* __restrict__ split_ml,
    uint pos0,
    uint T,
    uint num_q_heads,
    uint num_kv_heads,
    uint max_blocks,
    uint num_splits,
    uint use_compact) {
  if (T == 0u || num_kv_heads == 0u || num_splits == 0u) return;

  const uint gqa_group = num_q_heads / num_kv_heads;
  const uint q_chunks = (gqa_group + 7u) >> 3;

  const uint wg = get_group_id(0);
  const uint t = wg % T;
  const uint tmp1 = wg / T;
  const uint q_chunk = tmp1 % q_chunks;
  const uint tmp2 = tmp1 / q_chunks;
  const uint h_kv = tmp2 % num_kv_heads;
  const uint split_id = tmp2 / num_kv_heads;
  if (split_id >= num_splits) return;

  const uint sg_id = get_sub_group_id();        // 0..7
  const uint lane = get_sub_group_local_id();   // 0..15
  const uint g_half = lane >> 3;                // 0 for lanes 0..7, 1 for lanes 8..15
  const uint q_local = q_chunk * 8u + sg_id;
  const bool q_active = (q_local < gqa_group);
  const uint h = h_kv * gqa_group + q_local;
  const ulong ml_idx = ((ulong)(t * num_q_heads + h) * (ulong)num_splits) + (ulong)split_id;

  const uint visible_seq_len = pos0 + t + 1u;
  const uint n_pool = visible_seq_len >> 2;
  const uint tail_start = n_pool << 2;
  const uint tail_len = visible_seq_len - tail_start;  // 0..3
  const uint has_tail = (tail_len > 0u) ? 1u : 0u;

  const bool compact_mode =
      (use_compact != 0u) && (selected_blocks != 0) && (selected_counts != 0);
  const uint sel_cnt = compact_mode ? min(selected_counts[t], min(n_pool, max_blocks)) : n_pool;
  const uint active_blocks = sel_cnt + has_tail;

  // Balanced contiguous partition over [0, active_blocks): every split gets floor or ceil
  // blocks in ascending order, and `split_id >= active_blocks` exits uniformly as empty.
  const uint base = active_blocks / num_splits;
  const uint rem = active_blocks % num_splits;
  const uint bi_start = split_id * base + min(split_id, rem);
  const uint bi_end = bi_start + base + ((split_id < rem) ? 1u : 0u);
  if (bi_start >= bi_end) {
    if (q_active && lane == 0u) {
      split_ml[ml_idx] = (float2)(-3.402823466e+38f, 0.0f);
    }
    return;
  }

  const float q_scale = 0.0625f * 1.4426950408889634f;
  const ulong q_dim = (ulong)num_q_heads * 256ul;
  const ulong kv_dim_u32 = (ulong)num_kv_heads * 72ul;  // 288 B = 72 uints per KV head row
  float4 q0 = (float4)(0.0f), q1 = (float4)(0.0f), q2 = (float4)(0.0f), q3 = (float4)(0.0f);
  if (q_active) {
    __global const float* qh = q + (ulong)t * q_dim + (ulong)h * 256ul;
    q0 = vload4(lane + 0u,  qh) * q_scale;
    q1 = vload4(lane + 16u, qh) * q_scale;
    q2 = vload4(lane + 32u, qh) * q_scale;
    q3 = vload4(lane + 48u, qh) * q_scale;
  }

  float4 a0 = (float4)(0.0f), a1 = (float4)(0.0f), a2 = (float4)(0.0f), a3 = (float4)(0.0f);
  float m_val = -3.402823466e+38f;
  float l_val = 0.0f;

  // 8 KiB single-buffered all-float SLM: 4 rows K + 4 rows V, 256 floats (1 KiB) per row.
  __local uint lK[4][256];
  __local uint lV[4][256];

  __global const uint* k_base_u = (__global const uint*)k_cache_q8g32 + (ulong)h_kv * 72ul;
  __global const uint* v_base_u = (__global const uint*)v_cache_q8g32 + (ulong)h_kv * 72ul;
  __global const uint* sel_row =
      compact_mode ? (selected_blocks + (ulong)t * (ulong)max_blocks) : (__global const uint*)0;

  const uint load_row = sg_id & 3u;
  const bool load_v = (sg_id >= 4u);
  __global const uint* my_kv_base = load_v ? v_base_u : k_base_u;

  for (uint bi = bi_start; bi < bi_end; ++bi) {
    uint p_base = tail_start;
    uint cnt = tail_len;
    if (bi < sel_cnt) {
      const uint b = compact_mode ? sel_row[bi] : bi;
      if (b >= n_pool) continue;  // Uniform across all 128 lanes in WG (safe before barriers)
      p_base = b << 2;
      cnt = 4u;
    }

    // Every 4-aligned block sits entirely inside a single 64-token page -> 1 page lookup/block.
    const uint pp_base = paged_kv_row(p_base, page_table, pt_offset);
    const uint my_pp = pp_base + load_row;

    // Dequantize each selected KV row ONCE per loader subgroup (SGs 0..3 -> K, SGs 4..7 -> V).
    if (load_row < cnt) {
      const ulong row_off = (ulong)my_pp * kv_dim_u32;
      const uint4 b0 = intel_sub_group_block_read4(my_kv_base + row_off);
      __global const uint* sm_src = my_kv_base + row_off + 64ul;
      __local uint* dst = load_v ? lV[load_row] : lK[load_row];
      {
        const float2 sm = convert_float2(as_half2(sm_src[0u + g_half]));
        const float4 kf = fma((float4)(sm.x), convert_float4(as_uchar4(b0.x)), (float4)(sm.y));
        intel_sub_group_block_write4(dst + 0u, as_uint4(kf));
      }
      {
        const float2 sm = convert_float2(as_half2(sm_src[2u + g_half]));
        const float4 kf = fma((float4)(sm.x), convert_float4(as_uchar4(b0.y)), (float4)(sm.y));
        intel_sub_group_block_write4(dst + 64u, as_uint4(kf));
      }
      {
        const float2 sm = convert_float2(as_half2(sm_src[4u + g_half]));
        const float4 kf = fma((float4)(sm.x), convert_float4(as_uchar4(b0.z)), (float4)(sm.y));
        intel_sub_group_block_write4(dst + 128u, as_uint4(kf));
      }
      {
        const float2 sm = convert_float2(as_half2(sm_src[6u + g_half]));
        const float4 kf = fma((float4)(sm.x), convert_float4(as_uchar4(b0.w)), (float4)(sm.y));
        intel_sub_group_block_write4(dst + 192u, as_uint4(kf));
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (q_active) {
#define QSA_COMPACT_Q8G32_DOT_ROW(OUT_SC, KROW)                                              \
  do {                                                                                       \
    const float4 k0 = as_float4(intel_sub_group_block_read4((KROW) + 0u));                   \
    float d = fma(q0.x, k0.x, fma(q0.y, k0.y, fma(q0.z, k0.z, q0.w * k0.w)));                \
    const float4 k1 = as_float4(intel_sub_group_block_read4((KROW) + 64u));                  \
    d = fma(q1.x, k1.x, fma(q1.y, k1.y, fma(q1.z, k1.z, q1.w * k1.w))) + d;                  \
    const float4 k2 = as_float4(intel_sub_group_block_read4((KROW) + 128u));                 \
    d = fma(q2.x, k2.x, fma(q2.y, k2.y, fma(q2.z, k2.z, q2.w * k2.w))) + d;                  \
    const float4 k3 = as_float4(intel_sub_group_block_read4((KROW) + 192u));                 \
    d = fma(q3.x, k3.x, fma(q3.y, k3.y, fma(q3.z, k3.z, q3.w * k3.w))) + d;                  \
    (OUT_SC) = sub_group_reduce_add(d);                                                      \
  } while (0)
      if (cnt == 4u) {
        float sc0, sc1, sc2, sc3;
        QSA_COMPACT_Q8G32_DOT_ROW(sc0, lK[0]);
        QSA_COMPACT_Q8G32_DOT_ROW(sc1, lK[1]);
        QSA_COMPACT_Q8G32_DOT_ROW(sc2, lK[2]);
        QSA_COMPACT_Q8G32_DOT_ROW(sc3, lK[3]);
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
          const float4 al4 = (float4)(alpha);
          a0 = a0 * al4;
          a1 = a1 * al4;
          a2 = a2 * al4;
          a3 = a3 * al4;
        } else {
          l_val += psum;
        }
#define QSA_COMPACT_Q8G32_ACC_V_ROW(R, PV)                                                   \
  do {                                                                                       \
    const float4 pw4 = (float4)(PV);                                                         \
    __local const uint* vr = lV[(R)];                                                        \
    a0 = fma(pw4, as_float4(intel_sub_group_block_read4(vr + 0u)), a0);                      \
    a1 = fma(pw4, as_float4(intel_sub_group_block_read4(vr + 64u)), a1);                     \
    a2 = fma(pw4, as_float4(intel_sub_group_block_read4(vr + 128u)), a2);                    \
    a3 = fma(pw4, as_float4(intel_sub_group_block_read4(vr + 192u)), a3);                    \
  } while (0)
        QSA_COMPACT_Q8G32_ACC_V_ROW(0u, p0);
        QSA_COMPACT_Q8G32_ACC_V_ROW(1u, p1);
        QSA_COMPACT_Q8G32_ACC_V_ROW(2u, p2);
        QSA_COMPACT_Q8G32_ACC_V_ROW(3u, p3);
#undef QSA_COMPACT_Q8G32_ACC_V_ROW
      } else {
        for (uint r = 0u; r < cnt; ++r) {
          float sc;
          QSA_COMPACT_Q8G32_DOT_ROW(sc, lK[r]);
          const float m_new = fmax(m_val, sc);
          const float alpha = (l_val > 0.0f) ? native_exp2(m_val - m_new) : 0.0f;
          const float pw = native_exp2(sc - m_new);
          l_val = fma(l_val, alpha, pw);
          m_val = m_new;
          const float4 al4 = (float4)(alpha);
          const float4 pw4 = (float4)(pw);
          __local const uint* vr = lV[r];
          a0 = fma(pw4, as_float4(intel_sub_group_block_read4(vr + 0u)), a0 * al4);
          a1 = fma(pw4, as_float4(intel_sub_group_block_read4(vr + 64u)), a1 * al4);
          a2 = fma(pw4, as_float4(intel_sub_group_block_read4(vr + 128u)), a2 * al4);
          a3 = fma(pw4, as_float4(intel_sub_group_block_read4(vr + 192u)), a3 * al4);
        }
      }
#undef QSA_COMPACT_Q8G32_DOT_ROW
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  if (q_active) {
    if (lane == 0u) {
      split_ml[ml_idx] = (float2)(m_val, l_val);
    }
    if (l_val > 0.0f) {
      __global float* dst_f = split_acc + ml_idx * 256ul;
      q8g32_store_acc4(dst_f, 0u, lane, a0);
      q8g32_store_acc4(dst_f, 1u, lane, a1);
      q8g32_store_acc4(dst_f, 2u, lane, a2);
      q8g32_store_acc4(dst_f, 3u, lane, a3);
    }
  }
}

// ============================================================================
// 16. ARCJet v1.8 Ticket 03: Tree-Aware Compact Split-S 200K Q8G32 QSA +
//     Dynamic Tree-Overlapping `comp_k` Scoring (`B = 1..16`, `kpool = 4`)
// ============================================================================

inline uint tree_nth_ancestor16(uint anc_mask, uint m) {
  uint rem = anc_mask;
  for (uint s = 0u; s < m; ++s) {
    rem &= (rem - 1u);
  }
  return ctz(rem);
}

inline uint tree_logical_to_slot(uint lp, uint pos0, uint anc_mask) {
  return (lp < pos0) ? lp : (pos0 + tree_nth_ancestor16(anc_mask, lp - pos0));
}

inline int qsa_wg_reduce_sum_i32_64_sg16(int val, __local int* sg_sums) {
  const uint sg_id = get_sub_group_id();
  const uint sg_lid = get_sub_group_local_id();
  const uint u_sum = sub_group_reduce_add(as_uint(val));
  if (sg_lid == 0u) sg_sums[sg_id] = as_int(u_sum);
  barrier(CLK_LOCAL_MEM_FENCE);
  const int partial = (sg_lid < 4u) ? sg_sums[sg_lid] : 0;
  const int total = as_int(sub_group_reduce_add(as_uint(partial)));
  barrier(CLK_LOCAL_MEM_FENCE);
  return total;
}

// 16a. Query-Shared Single-Read INT8 Tree Indexer Score Kernel (`B = 1..16`, `SG=8`, `lx=64`)
//      Quantizes all `B <= 16` x 4 query rows ONCE into 8.28 KiB SLM, then loads each committed
//      128-byte INT8 pool block (`b < pos0 / kpool`) ONCE via `intel_sub_group_block_read4` and
//      scores all active tree nodes via exact INT32 `dp4a`.
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void qsa_indexer_scores_i8_tree_kernel(
    __global const float* __restrict__ idx_q,
    __global const char* __restrict__ idx_k_pool_i8,
    __global const ushort* __restrict__ idx_k_pool_i8_scale,
    __global const uint* __restrict__ page_table,
    uint pt_offset,
    __global float* __restrict__ idx_scores,
    uint pos0,
    uint B,
    uint indexer_n_heads,
    uint indexer_head_dim,
    uint kpool,
    uint indexer_budget,
    uint anc_lo0,
    uint anc_lo1,
    uint anc_lo2,
    uint anc_lo3,
    uint anc_hi0,
    uint anc_hi1,
    uint anc_hi2,
    uint anc_hi3) {
  __local uint lQ_i8[16][4][32];  // 8,192 B (8.00 KiB)
  __local float lQ_sc[16][4];     //   256 B
  __local ushort lAnc[16];        //    32 B -> 8.28 KiB <= 20 KiB

  if (B == 0u || kpool == 0u) return;
  const uint B_clamp = min(B, 16u);
  const uint max_top_pools = indexer_budget / kpool;
  const uint n_committed_pools = pos0 / kpool;
  const uint max_possible_pools = (pos0 + B_clamp) / kpool;
  if (n_committed_pools == 0u || max_possible_pools <= max_top_pools) return;

  const uint pool_stride = ((pos0 + B) / kpool) + 1u;
  const float scale = rsqrt((float)indexer_head_dim);
  const uint wg = get_group_id(0);
  const uint num_wgs = get_num_groups(0);
  const uint sg = get_sub_group_id();          // 0..7
  const uint lane = get_sub_group_local_id();  // 0..7
  const uint lid = get_local_id(0);            // 0..63
  const uint sg_global = wg * 8u + sg;
  const uint total_sgs = num_wgs * 8u;

  if (lid < 16u) {
    lAnc[lid] = (lid < B_clamp)
                    ? unpack_qsa_tree_anc16(anc_lo0, anc_lo1, anc_lo2, anc_lo3, anc_hi0, anc_hi1,
                                            anc_hi2, anc_hi3, lid)
                    : (ushort)0u;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  if (indexer_n_heads == 4u && indexer_head_dim == 128u) {
    for (uint r = 0u; r < 8u; ++r) {
      const uint q_row = sg * 8u + r;
      const uint t = q_row >> 2;
      const uint h = q_row & 3u;
      const bool active = (t < B_clamp) && (lAnc[t] != 0u);
      float4 v0 = (float4)(0.0f), v1 = (float4)(0.0f), v2 = (float4)(0.0f), v3 = (float4)(0.0f);
      if (active) {
        __global const float* iq_row = idx_q + (ulong)t * 512ul + (ulong)h * 128ul;
        v0 = vload4(0u * 8u + lane, iq_row);
        v1 = vload4(1u * 8u + lane, iq_row);
        v2 = vload4(2u * 8u + lane, iq_row);
        v3 = vload4(3u * 8u + lane, iq_row);
      }
      const float4 vmax4 = fmax(fmax(fabs(v0), fabs(v1)), fmax(fabs(v2), fabs(v3)));
      const float rmax = sub_group_reduce_max(fmax(fmax(vmax4.x, vmax4.y), fmax(vmax4.z, vmax4.w)));
      const float sc = (rmax > 1.0e-30f) ? (rmax * (1.0f / 127.0f)) : 0.0f;
      const float inv = (rmax > 1.0e-30f) ? (127.0f / rmax) : 0.0f;
      if (lane == 0u) lQ_sc[t][h] = sc * scale;
      lQ_i8[t][h][0u * 8u + lane] = as_uint(convert_char4_sat_rte(v0 * inv));
      lQ_i8[t][h][1u * 8u + lane] = as_uint(convert_char4_sat_rte(v1 * inv));
      lQ_i8[t][h][2u * 8u + lane] = as_uint(convert_char4_sat_rte(v2 * inv));
      lQ_i8[t][h][3u * 8u + lane] = as_uint(convert_char4_sat_rte(v3 * inv));
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    __global const uint* kpool_u32 = (__global const uint*)idx_k_pool_i8;
    for (uint b = sg_global; b < n_committed_pools; b += total_sgs) {
      const uint p_pool = paged_pool_row(b, page_table, pt_offset);
      const uint4 ku = intel_sub_group_block_read4(kpool_u32 + (ulong)p_pool * 32ul);
      const float ksc = u16_to_f32(idx_k_pool_i8_scale[p_pool]);

      for (uint t = 0u; t < B_clamp; ++t) {
        if (lAnc[t] == 0u) continue;
        float score_t = 0.0f;
        #pragma unroll
        for (uint h = 0u; h < 4u; ++h) {
          const uint4 qu = intel_sub_group_block_read4((__local const uint*)&lQ_i8[t][h][0]);
          int acc = 0;
          acc = qsa_dp4a_s8x4(qu.x, ku.x, acc);
          acc = qsa_dp4a_s8x4(qu.y, ku.y, acc);
          acc = qsa_dp4a_s8x4(qu.z, ku.z, acc);
          acc = qsa_dp4a_s8x4(qu.w, ku.w, acc);
          const int d_sum = as_int(sub_group_reduce_add(as_uint(acc)));
          const float sh = (float)d_sum * (lQ_sc[t][h] * ksc);
          score_t += fmax(sh, 0.0f);
        }
        if (lane == 0u) {
          idx_scores[(ulong)t * (ulong)pool_stride + (ulong)b] = score_t;
        }
      }
    }
    return;
  }

  const uint gid = wg * 64u + lid;
  const uint gstride = num_wgs * 64u;
  const uint iq_len = indexer_n_heads * indexer_head_dim;
  for (uint b = gid; b < n_committed_pools; b += gstride) {
    const uint p_pool = paged_pool_row(b, page_table, pt_offset);
    __global const char* kb = idx_k_pool_i8 + (ulong)p_pool * (ulong)indexer_head_dim;
    const float ksc = u16_to_f32(idx_k_pool_i8_scale[p_pool]);
    for (uint t = 0u; t < B_clamp; ++t) {
      if (lAnc[t] == 0u) continue;
      float score_t = 0.0f;
      for (uint h = 0u; h < indexer_n_heads; ++h) {
        __global const float* qh = idx_q + (ulong)t * (ulong)iq_len + (ulong)h * (ulong)indexer_head_dim;
        float rmax = 0.0f;
        for (uint d = 0u; d < indexer_head_dim; ++d) rmax = fmax(rmax, fabs(qh[d]));
        const float qsc = (rmax > 1.0e-30f) ? ((rmax * (1.0f / 127.0f)) * scale) : 0.0f;
        const float inv = (rmax > 1.0e-30f) ? (127.0f / rmax) : 0.0f;
        int dot = 0;
        for (uint d = 0u; d < indexer_head_dim; ++d) {
          const char4 q4 = convert_char4_sat_rte((float4)(qh[d] * inv, 0.0f, 0.0f, 0.0f));
          dot += (int)q4.x * (int)kb[d];
        }
        const float sh = (float)dot * (qsc * ksc);
        score_t += fmax(sh, 0.0f);
      }
      idx_scores[(ulong)t * (ulong)pool_stride + (ulong)b] = score_t;
    }
  }
}

// 16b. Dynamic Tree-Overlapping Compressed-Key (`comp_k`) Scoring (`SG=16`, `lx=64`, `3.03 KiB` SLM)
//      Scores blocks `b` in `[pos0 / kpool .. (pos0 + plen_t) / kpool - 1]` when tree tokens cross
//      a 4-token block boundary, reading `idx_k_raw_cache_fp16` along node `t`'s ancestor path
//      without mutating shared `idx_k_pool` / `idx_k_pool_i8`, using exact symmetric INT8 quant
//      matching `qsa_indexer_k_pool_i8_append_kernel` + `qsa_indexer_scores_i8_verify_kernel`.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_indexer_scores_tree_overlap_kernel(
    __global const float* __restrict__ idx_q,
    __global const ushort* __restrict__ idx_k_raw_cache_fp16,
    __global const float* __restrict__ idx_k_norm,
    __global const uint* __restrict__ page_table,
    uint pt_offset,
    __global float* __restrict__ idx_scores,
    uint pos0,
    uint B,
    uint indexer_n_heads,
    uint indexer_head_dim,
    uint rotary_dim,
    float rope_theta,
    uint kpool,
    uint indexer_budget,
    float eps,
    uint anc_lo0,
    uint anc_lo1,
    uint anc_lo2,
    uint anc_lo3,
    uint anc_hi0,
    uint anc_hi1,
    uint anc_hi2,
    uint anc_hi3) {
  __local float sg_f32[4];
  __local int sg_i32[4];
  __local float lmean[256];
  __local float lrot[256];
  __local int lk_i8[256];  // Total SLM = 3,104 B (3.03 KiB <= 20 KiB)

  if (B == 0u || kpool == 0u || indexer_head_dim == 0u || indexer_head_dim > 256u) return;
  const uint wg = get_group_id(0);
  const uint lid = get_local_id(0);  // 0..63 (4 x SG16)
  const uint t = wg % B;
  const uint ov = wg / B;
  if (t >= 16u) return;

  const uint anc_t = (uint)unpack_qsa_tree_anc16(anc_lo0, anc_lo1, anc_lo2, anc_lo3, anc_hi0,
                                                 anc_hi1, anc_hi2, anc_hi3, t);
  if (anc_t == 0u) return;

  const uint plen = popcount(anc_t);
  const uint n_pool_t = (pos0 + plen) / kpool;
  const uint max_top_pools = indexer_budget / kpool;
  const uint b = (pos0 / kpool) + ov;
  if (n_pool_t <= max_top_pools || b >= n_pool_t) return;

  const uint block_pos = b * kpool;
  const float inv_kp = 1.0f / (float)kpool;
  float sq = 0.0f;
  for (uint d = lid; d < indexer_head_dim; d += 64u) {
    float acc = 0.0f;
    for (uint r = 0u; r < kpool; ++r) {
      const uint slot_r = tree_logical_to_slot(block_pos + r, pos0, anc_t);
      const uint p_r = paged_kv_row(slot_r, page_table, pt_offset);
      acc += u16_to_f32(idx_k_raw_cache_fp16[(ulong)p_r * (ulong)indexer_head_dim + (ulong)d]);
    }
    const float m = acc * inv_kp;
    lmean[d] = m;
    sq = fma(m, m, sq);
  }
  const float total = wg_reduce_sum_64_sg16(sq, sg_f32);
  const float inv_rms = rsqrt(total / (float)indexer_head_dim + eps);

  const uint eff_rot = min(rotary_dim, indexer_head_dim);
  const uint n_pairs = eff_rot >> 1;
  float local_max = 0.0f;
  for (uint j = lid; j < n_pairs; j += 64u) {
    const float x0 = lmean[j] * inv_rms * idx_k_norm[j];
    const float x1 = lmean[j + n_pairs] * inv_rms * idx_k_norm[j + n_pairs];
    float r0, r1;
    rope_neox_pair(x0, x1, j, eff_rot, block_pos, rope_theta, &r0, &r1);
    const float f0 = u16_to_f32(f32_to_u16(r0));
    const float f1 = u16_to_f32(f32_to_u16(r1));
    lrot[j] = f0;
    lrot[j + n_pairs] = f1;
    local_max = fmax(local_max, fmax(fabs(f0), fabs(f1)));
  }
  for (uint d = eff_rot + lid; d < indexer_head_dim; d += 64u) {
    const float fd = u16_to_f32(f32_to_u16(lmean[d] * inv_rms * idx_k_norm[d]));
    lrot[d] = fd;
    local_max = fmax(local_max, fabs(fd));
  }

  const float scale = rsqrt((float)indexer_head_dim);
  const uint iq_len = indexer_n_heads * indexer_head_dim;
  const uint pool_stride = ((pos0 + B) / kpool) + 1u;
  float score_tb = 0.0f;

  const float rmax_k = qsa_wg_reduce_max_64_sg16(local_max, sg_f32);
  const half h_ksc = (half)((rmax_k > 0.0f) ? (rmax_k * (1.0f / 127.0f)) : 0.0f);
  const float ksc = u16_to_f32(as_ushort(h_ksc));
  const float inv_ksc = (ksc > 0.0f) ? (1.0f / ksc) : 0.0f;
  for (uint d = lid; d < indexer_head_dim; d += 64u) {
    const float qv = clamp(lrot[d] * inv_ksc, -127.0f, 127.0f);
    lk_i8[d] = (int)convert_char4_sat_rte((float4)(qv, 0.0f, 0.0f, 0.0f)).x;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  for (uint h = 0u; h < indexer_n_heads; ++h) {
    __global const float* qh =
        idx_q + (ulong)t * (ulong)iq_len + (ulong)h * (ulong)indexer_head_dim;
    float q_loc_max = 0.0f;
    for (uint d = lid; d < indexer_head_dim; d += 64u) {
      q_loc_max = fmax(q_loc_max, fabs(qh[d]));
    }
    const float rmax_q = qsa_wg_reduce_max_64_sg16(q_loc_max, sg_f32);
    const float qsc = (rmax_q > 1.0e-30f) ? ((rmax_q * (1.0f / 127.0f)) * scale) : 0.0f;
    const float inv_q = (rmax_q > 1.0e-30f) ? (127.0f / rmax_q) : 0.0f;
    int dot_part = 0;
    for (uint d = lid; d < indexer_head_dim; d += 64u) {
      const int qi = (int)convert_char4_sat_rte((float4)(qh[d] * inv_q, 0.0f, 0.0f, 0.0f)).x;
      dot_part += qi * lk_i8[d];
    }
    const int d_sum = qsa_wg_reduce_sum_i32_64_sg16(dot_part, sg_i32);
    const float sh = (float)d_sum * (qsc * ksc);
    score_tb += fmax(sh, 0.0f);
  }

  if (lid == 0u) {
    idx_scores[(ulong)t * (ulong)pool_stride + (ulong)b] = score_tb;
  }
}

// 16c. Tree-Aware Compact Top-K Block-List Selector (`SG=16`, `lx=256`, `16.94 KiB <= 20 KiB` SLM)
//      Emits sorted ascending block IDs into `selected_blocks_out[t * max_top_pools + 0..cnt-1]`
//      + `selected_counts_out[t]` (`0` for dummy zero-mask tree slots).
//      `include_tree_pools != 0`: selects over `[0 .. (pos0 + plen_t) / kpool)`.
//      `include_tree_pools == 0`: selects over `[0 .. pos0 / kpool)`.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_indexer_select_compact_tree_from_scores_kernel(
    __global const float* __restrict__ idx_scores,
    __global uint* __restrict__ selected_blocks_out,
    __global uint* __restrict__ selected_counts_out,
    uint pos0,
    uint B,
    uint kpool,
    uint indexer_budget,
    uint include_tree_pools,
    uint anc_lo0,
    uint anc_lo1,
    uint anc_lo2,
    uint anc_lo3,
    uint anc_hi0,
    uint anc_hi1,
    uint anc_hi2,
    uint anc_hi3) {
  const uint t = get_group_id(0);
  const uint lid = get_local_id(0);  // 0..255 (16 x SG16)
  if (t >= B || kpool == 0u) return;

  const uint anc_t = (t < 16u)
                         ? (uint)unpack_qsa_tree_anc16(anc_lo0, anc_lo1, anc_lo2, anc_lo3, anc_hi0,
                                                       anc_hi1, anc_hi2, anc_hi3, t)
                         : 0u;
  const uint max_top_pools = indexer_budget / kpool;
  if (anc_t == 0u || max_top_pools == 0u) {
    if (lid == 0u) selected_counts_out[t] = 0u;
    return;
  }

  const uint sg_id = get_sub_group_id();        // 0..15
  const uint lane = get_sub_group_local_id();   // 0..15
  const uint plen = popcount(anc_t);
  const uint visible_seq_len = pos0 + plen;
  const uint n_pool = (include_tree_pools != 0u) ? (visible_seq_len / kpool) : (pos0 / kpool);
  const uint pool_stride = ((pos0 + B) / kpool) + 1u;

  __global uint* out_blocks = selected_blocks_out + (ulong)t * (ulong)max_top_pools;
  if (n_pool <= max_top_pools) {
    for (uint b = lid; b < n_pool; b += 256u) {
      out_blocks[b] = b;
    }
    if (lid == 0u) {
      selected_counts_out[t] = n_pool;
    }
    return;
  }

  __local uint lkeys[4096];    // 16 KiB SLM
  __local uint sg_c[2][7][16]; // 896 B (double-buffered across search loop)
  __local uint sg_counts[16];  // 64 B -> 16.94 KiB <= 20 KiB

  __global const float* scores = idx_scores + (ulong)t * (ulong)pool_stride;
  const bool use_rkeys = (n_pool <= 2048u);
  const bool use_lkeys = (!use_rkeys && n_pool <= 4096u);

  uint rkeys[8];
  uint rcnt = 0u;
  uint loc_min = 0xFFFFFFFFu;
  uint loc_max = 0u;
  uint thresh_key = 0u;
  uint iter = 0u;

  if (!use_rkeys && !use_lkeys) {
    __local uint* hist = lkeys;
    uint prefix = 0u;
    uint pmask = 0u;
    uint need = max_top_pools;
    for (uint pass = 0u; pass < 3u; ++pass) {
      const uint shift = (pass == 0u) ? 21u : ((pass == 1u) ? 10u : 0u);
      const uint nbins = (pass == 2u) ? 1024u : 2048u;
      for (uint i = lid; i < 2048u; i += 256u) hist[i] = 0u;
      barrier(CLK_LOCAL_MEM_FENCE);
      const uint n_pool4 = n_pool >> 2;
      for (uint b4 = lid; b4 < n_pool4; b4 += 256u) {
        const float4 s4 = vload4(b4, scores);
        const uint k0 = float_to_sortable_u32(s4.x);
        const uint k1 = float_to_sortable_u32(s4.y);
        const uint k2 = float_to_sortable_u32(s4.z);
        const uint k3 = float_to_sortable_u32(s4.w);
        if ((k0 & pmask) == prefix) {
          atomic_inc((volatile __local uint*)&hist[(k0 >> shift) & (nbins - 1u)]);
        }
        if ((k1 & pmask) == prefix) {
          atomic_inc((volatile __local uint*)&hist[(k1 >> shift) & (nbins - 1u)]);
        }
        if ((k2 & pmask) == prefix) {
          atomic_inc((volatile __local uint*)&hist[(k2 >> shift) & (nbins - 1u)]);
        }
        if ((k3 & pmask) == prefix) {
          atomic_inc((volatile __local uint*)&hist[(k3 >> shift) & (nbins - 1u)]);
        }
      }
      for (uint b = (n_pool4 << 2) + lid; b < n_pool; b += 256u) {
        const uint k = float_to_sortable_u32(scores[b]);
        if ((k & pmask) == prefix) {
          atomic_inc((volatile __local uint*)&hist[(k >> shift) & (nbins - 1u)]);
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      const uint per = nbins >> 8;
      const uint hi_bin = nbins - per * lid;
      uint my_sum = 0u;
      for (uint j = 0u; j < per; ++j) my_sum += hist[hi_bin - 1u - j];
      const uint sg_excl = sub_group_scan_exclusive_add(my_sum);
      const uint sg_tot = sub_group_reduce_add(my_sum);
      if (lane == 0u) sg_counts[sg_id] = sg_tot;
      barrier(CLK_LOCAL_MEM_FENCE);
      const uint lane_cnt = sg_counts[lane];
      const uint sg_prefix = sub_group_broadcast(sub_group_scan_exclusive_add(lane_cnt), sg_id);
      uint run = sg_prefix + sg_excl;
      for (uint j = 0u; j < per; ++j) {
        const uint d = hi_bin - 1u - j;
        const uint c = hist[d];
        if (run < need && run + c >= need) {
          sg_c[1][5][0] = d;
          sg_c[1][6][0] = run;
        }
        run += c;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      const uint dsel = sg_c[1][5][0];
      const uint above_here = sg_c[1][6][0];
      const uint dsel_cnt = hist[dsel];
      barrier(CLK_LOCAL_MEM_FENCE);
      need -= above_here;
      prefix |= dsel << shift;
      pmask |= (nbins - 1u) << shift;
      if (dsel_cnt == need) {
        break;
      }
    }
    thresh_key = prefix;
  } else {
    if (use_rkeys) {
      for (uint b = lid; b < n_pool; b += 256u) {
        const uint k = float_to_sortable_u32(scores[b]);
        rkeys[rcnt++] = k;
        loc_min = min(loc_min, k);
        loc_max = max(loc_max, k);
      }
    } else {
      for (uint b = lid; b < n_pool; b += 256u) {
        const uint k = float_to_sortable_u32(scores[b]);
        lkeys[b] = k;
        loc_min = min(loc_min, k);
        loc_max = max(loc_max, k);
      }
    }

    const uint sg_mn = sub_group_reduce_min(loc_min);
    const uint sg_mx = sub_group_reduce_max(loc_max);
    if (lane == 0u) {
      sg_c[1][0][sg_id] = sg_mn;
      sg_c[1][1][sg_id] = sg_mx;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    uint lo = sub_group_reduce_min(sg_c[1][0][lane]);
    uint hi = sub_group_reduce_max(sg_c[1][1][lane]);
    barrier(CLK_LOCAL_MEM_FENCE);

    while (lo < hi) {
      const uint span = hi - lo;
      const uint buf = iter & 1u;
      if (span >= 7u) {
        const uint step = span >> 3;
        const uint q1 = lo + step;
        const uint q2 = lo + (step << 1);
        const uint q3 = lo + step * 3u;
        const uint q4 = lo + (span >> 1);
        const uint q5 = q4 + step;
        const uint q6 = q4 + (step << 1);
        const uint q7 = hi - step;
        uint c1 = 0u, c2 = 0u, c3 = 0u, c4 = 0u, c5 = 0u, c6 = 0u, c7 = 0u;
        if (use_rkeys) {
          for (uint i = 0u; i < rcnt; ++i) {
            const uint k = rkeys[i];
            c1 += (k > q1) ? 1u : 0u;
            c2 += (k > q2) ? 1u : 0u;
            c3 += (k > q3) ? 1u : 0u;
            c4 += (k > q4) ? 1u : 0u;
            c5 += (k > q5) ? 1u : 0u;
            c6 += (k > q6) ? 1u : 0u;
            c7 += (k > q7) ? 1u : 0u;
          }
        } else {
          for (uint b = lid; b < n_pool; b += 256u) {
            const uint k = lkeys[b];
            c1 += (k > q1) ? 1u : 0u;
            c2 += (k > q2) ? 1u : 0u;
            c3 += (k > q3) ? 1u : 0u;
            c4 += (k > q4) ? 1u : 0u;
            c5 += (k > q5) ? 1u : 0u;
            c6 += (k > q6) ? 1u : 0u;
            c7 += (k > q7) ? 1u : 0u;
          }
        }
        const uint s1 = sub_group_reduce_add(c1);
        const uint s2 = sub_group_reduce_add(c2);
        const uint s3 = sub_group_reduce_add(c3);
        const uint s4 = sub_group_reduce_add(c4);
        const uint s5 = sub_group_reduce_add(c5);
        const uint s6 = sub_group_reduce_add(c6);
        const uint s7 = sub_group_reduce_add(c7);
        if (lane == 0u) {
          sg_c[buf][0][sg_id] = s1;
          sg_c[buf][1][sg_id] = s2;
          sg_c[buf][2][sg_id] = s3;
          sg_c[buf][3][sg_id] = s4;
          sg_c[buf][4][sg_id] = s5;
          sg_c[buf][5][sg_id] = s6;
          sg_c[buf][6][sg_id] = s7;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const uint t1 = sub_group_reduce_add(sg_c[buf][0][lane]);
        const uint t2 = sub_group_reduce_add(sg_c[buf][1][lane]);
        const uint t3 = sub_group_reduce_add(sg_c[buf][2][lane]);
        const uint t4 = sub_group_reduce_add(sg_c[buf][3][lane]);
        const uint t5 = sub_group_reduce_add(sg_c[buf][4][lane]);
        const uint t6 = sub_group_reduce_add(sg_c[buf][5][lane]);
        const uint t7 = sub_group_reduce_add(sg_c[buf][6][lane]);
        barrier(CLK_LOCAL_MEM_FENCE);

        if (t7 >= max_top_pools) {
          lo = q7 + 1u;
        } else if (t6 >= max_top_pools) {
          lo = q6 + 1u; hi = q7;
        } else if (t5 >= max_top_pools) {
          lo = q5 + 1u; hi = q6;
        } else if (t4 >= max_top_pools) {
          lo = q4 + 1u; hi = q5;
        } else if (t3 >= max_top_pools) {
          lo = q3 + 1u; hi = q4;
        } else if (t2 >= max_top_pools) {
          lo = q2 + 1u; hi = q3;
        } else if (t1 >= max_top_pools) {
          lo = q1 + 1u; hi = q2;
        } else {
          hi = q1;
        }
      } else {
        const uint mid = lo + (span >> 1);
        uint c_gt = 0u;
        if (use_rkeys) {
          for (uint i = 0u; i < rcnt; ++i) c_gt += (rkeys[i] > mid) ? 1u : 0u;
        } else {
          for (uint b = lid; b < n_pool; b += 256u) c_gt += (lkeys[b] > mid) ? 1u : 0u;
        }
        const uint sg_gt = sub_group_reduce_add(c_gt);
        if (lane == 0u) sg_c[buf][0][sg_id] = sg_gt;
        barrier(CLK_LOCAL_MEM_FENCE);
        const uint tot_gt = sub_group_reduce_add(sg_c[buf][0][lane]);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tot_gt >= max_top_pools) {
          lo = mid + 1u;
        } else {
          hi = mid;
        }
      }
      ++iter;
    }
    thresh_key = lo;
  }

  uint c_abv = 0u, c_eq = 0u;
  if (use_rkeys) {
    for (uint i = 0u; i < rcnt; ++i) {
      c_abv += (rkeys[i] > thresh_key) ? 1u : 0u;
      c_eq  += (rkeys[i] == thresh_key) ? 1u : 0u;
    }
  } else if (use_lkeys) {
    for (uint b = lid; b < n_pool; b += 256u) {
      const uint k = lkeys[b];
      c_abv += (k > thresh_key) ? 1u : 0u;
      c_eq  += (k == thresh_key) ? 1u : 0u;
    }
  } else {
    const uint n_pool4 = n_pool >> 2;
    for (uint b4 = lid; b4 < n_pool4; b4 += 256u) {
      const float4 s4 = vload4(b4, scores);
      const uint k0 = float_to_sortable_u32(s4.x);
      const uint k1 = float_to_sortable_u32(s4.y);
      const uint k2 = float_to_sortable_u32(s4.z);
      const uint k3 = float_to_sortable_u32(s4.w);
      c_abv += ((k0 > thresh_key) ? 1u : 0u) + ((k1 > thresh_key) ? 1u : 0u) +
               ((k2 > thresh_key) ? 1u : 0u) + ((k3 > thresh_key) ? 1u : 0u);
      c_eq  += ((k0 == thresh_key) ? 1u : 0u) + ((k1 == thresh_key) ? 1u : 0u) +
               ((k2 == thresh_key) ? 1u : 0u) + ((k3 == thresh_key) ? 1u : 0u);
    }
    for (uint b = (n_pool4 << 2) + lid; b < n_pool; b += 256u) {
      const uint k = float_to_sortable_u32(scores[b]);
      c_abv += (k > thresh_key) ? 1u : 0u;
      c_eq  += (k == thresh_key) ? 1u : 0u;
    }
  }
  const uint sg_abv = sub_group_reduce_add(c_abv);
  const uint sg_eq  = sub_group_reduce_add(c_eq);
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint cbuf = iter & 1u;
  if (lane == 0u) {
    sg_c[cbuf][0][sg_id] = sg_abv;
    sg_c[cbuf][1][sg_id] = sg_eq;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint above_count = sub_group_reduce_add(sg_c[cbuf][0][lane]);
  const uint eq_count    = sub_group_reduce_add(sg_c[cbuf][1][lane]);
  const uint rem_needed  = max_top_pools - above_count;
  barrier(CLK_LOCAL_MEM_FENCE);

  const bool has_cutoff_tie = (eq_count > rem_needed);
  uint tied_seen = 0u;
  uint out_cursor = 0u;
  uint ridx = 0u;

  for (uint b0 = 0u; b0 < n_pool; b0 += 256u) {
    const uint b = b0 + lid;
    const bool in_range = (b < n_pool);
    uint key = 0u;
    if (in_range) {
      key = use_rkeys ? rkeys[ridx++]
                      : (use_lkeys ? lkeys[b] : float_to_sortable_u32(scores[b]));
    }

    uint sel = 0u;
    if (!has_cutoff_tie) {
      sel = (in_range && key >= thresh_key) ? 1u : 0u;
    } else {
      const uint is_tie = (in_range && key == thresh_key) ? 1u : 0u;
      const uint tie_sg_excl = sub_group_scan_exclusive_add(is_tie);
      const uint tie_sg_tot = sub_group_reduce_add(is_tie);
      if (lane == 0u) sg_counts[sg_id] = tie_sg_tot;
      barrier(CLK_LOCAL_MEM_FENCE);

      const uint tie_lane_cnt = sg_counts[lane];
      const uint tie_prefix_by_sg = sub_group_scan_exclusive_add(tie_lane_cnt);
      const uint tie_wg_total = sub_group_reduce_add(tie_lane_cnt);
      const uint tie_wg_prefix = sub_group_broadcast(tie_prefix_by_sg, sg_id);
      const uint tie_rank = tied_seen + tie_wg_prefix + tie_sg_excl;
      tied_seen += tie_wg_total;
      barrier(CLK_LOCAL_MEM_FENCE);

      sel = (in_range && (key > thresh_key || (is_tie != 0u && tie_rank < rem_needed))) ? 1u : 0u;
    }

    const uint out_sg_excl = sub_group_scan_exclusive_add(sel);
    const uint out_sg_tot = sub_group_reduce_add(sel);
    if (lane == 0u) sg_counts[sg_id] = out_sg_tot;
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint out_lane_cnt = sg_counts[lane];
    const uint out_prefix_by_sg = sub_group_scan_exclusive_add(out_lane_cnt);
    const uint out_wg_total = sub_group_reduce_add(out_lane_cnt);
    const uint out_wg_prefix = sub_group_broadcast(out_prefix_by_sg, sg_id);
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sel != 0u) {
      const uint dst_idx = out_cursor + out_wg_prefix + out_sg_excl;
      if (dst_idx < max_top_pools) {
        out_blocks[dst_idx] = b;
      }
    }
    out_cursor += out_wg_total;
    if (out_cursor >= max_top_pools) break;
  }

  if (lid == 0u) {
    selected_counts_out[t] = max_top_pools;
  }
}

// 16d. Tree-Aware Split-S Compact-Block Q8G32 Sparse Attention (`B = 1..16`, `HD = 256`, `kpool = 4`)
//      8.00 KiB SLM (`8 WGs/Xe-core`), `lx = 256` (`16 x SG16` = 2 tree nodes x 8 GQA Q heads
//      sharing each dequantized 4-row KV block -> `128/128` 100% EU occupancy on Arc Pro 140T;
//      self-adapts to `lx = 128` for `B = 1`), `Split-S >= 64` WGs across 200K context, 0 GRF spills.
//      - `use_compact == 0`: unpruned dense ancestor-masked (`[0..pos0-1] U {pos0+u : u in anc_t}`)
//      - `use_compact == 1`: selected committed blocks `< pos0/4` + unpooled prefix + tree ancestors
//      - `use_compact == 2`: selected blocks `< (pos0+plen)/4` (including dynamic tree-overlapping
//                            `comp_k` blocks mapped via `tree_logical_to_slot`) + `0..3` tail
//      Mutable `uint32_t` scalar args: 9 = pos0, 10 = B, 15 = use_compact, 16..23 = anc_lo0..3/hi0..3.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_flash_compact_gqa8_split_tree_q8g32_kernel(
    __global const float* __restrict__ q,
    __global const uchar* __restrict__ k_cache_q8g32,
    __global const uchar* __restrict__ v_cache_q8g32,
    __global const uint* __restrict__ selected_blocks,
    __global const uint* __restrict__ selected_counts,
    __global const uint* __restrict__ page_table,
    uint pt_offset,
    __global float* __restrict__ split_acc,
    __global float2* __restrict__ split_ml,
    uint pos0,
    uint B,
    uint num_q_heads,
    uint num_kv_heads,
    uint max_blocks,
    uint num_splits,
    uint use_compact,
    uint anc_lo0,
    uint anc_lo1,
    uint anc_lo2,
    uint anc_lo3,
    uint anc_hi0,
    uint anc_hi1,
    uint anc_hi2,
    uint anc_hi3) {
  // Outermost-scope 8.00 KiB single-buffered all-float SLM (OpenCL 3.0 compliant; 8 WGs/Xe-core,
  // 16-SG parallel KV dequant, bounded unroll -> 0 GRF spills & 0 private_size on arl-h)
  __local uint lK[4][256];
  __local uint lV[4][256];

  if (B == 0u || num_kv_heads == 0u || num_splits == 0u) return;

  const uint bt_cap = max(1u, (uint)(get_local_size(0) >> 7));  // 1 for lx=128, 2 for lx=256
  const uint t_tiles = (B + bt_cap - 1u) / bt_cap;
  const uint gqa_group = num_q_heads / num_kv_heads;
  const uint q_chunks = (gqa_group + 7u) >> 3;

  const uint wg = get_group_id(0);
  const uint t_tile = wg % t_tiles;
  const uint tmp1 = wg / t_tiles;
  const uint q_chunk = tmp1 % q_chunks;
  const uint tmp2 = tmp1 / q_chunks;
  const uint h_kv = tmp2 % num_kv_heads;
  const uint split_id = tmp2 / num_kv_heads;
  if (split_id >= num_splits) return;

  const uint sg_id = get_sub_group_id();        // 0..7 (lx=128) or 0..15 (lx=256)
  const uint lane = get_sub_group_local_id();   // 0..15
  const uint node_slot = sg_id >> 3;            // 0 or 1
  const uint h_sg = sg_id & 7u;                 // 0..7
  const uint t0 = t_tile * bt_cap;
  const uint t1 = t0 + 1u;
  const uint t = t0 + node_slot;
  const uint q_local = q_chunk * 8u + h_sg;
  const bool in_b = (node_slot < bt_cap) && (t < B);
  const bool h_valid = (q_local < gqa_group);
  const uint h = h_kv * gqa_group + q_local;
  const ulong ml_idx = ((ulong)(t * num_q_heads + h) * (ulong)num_splits) + (ulong)split_id;

  const uint anc0 = (t0 < B && t0 < 16u)
                        ? (uint)unpack_qsa_tree_anc16(anc_lo0, anc_lo1, anc_lo2, anc_lo3, anc_hi0,
                                                      anc_hi1, anc_hi2, anc_hi3, t0)
                        : 0u;
  const uint anc1 = (bt_cap > 1u && t1 < B && t1 < 16u)
                        ? (uint)unpack_qsa_tree_anc16(anc_lo0, anc_lo1, anc_lo2, anc_lo3, anc_hi0,
                                                      anc_hi1, anc_hi2, anc_hi3, t1)
                        : 0u;
  const uint my_anc = (node_slot == 0u) ? anc0 : anc1;
  if (in_b && h_valid && my_anc == 0u && lane == 0u) {
    split_ml[ml_idx] = (float2)(-3.402823466e+38f, 0.0f);
  }
  if (anc0 == 0u && anc1 == 0u) {
    return;
  }

  const bool q_active = in_b && h_valid && (my_anc != 0u);
  const bool has_sel = (use_compact != 0u) && (selected_blocks != 0) && (selected_counts != 0);

  const float q_scale = 0.0625f * 1.4426950408889634f;
  const ulong q_dim = (ulong)num_q_heads * 256ul;
  const ulong kv_dim_u32 = (ulong)num_kv_heads * 72ul;
  float4 q0 = (float4)(0.0f), q1 = (float4)(0.0f), q2 = (float4)(0.0f), q3 = (float4)(0.0f);
  if (q_active) {
    __global const float* qh = q + (ulong)t * q_dim + (ulong)h * 256ul;
    q0 = vload4(lane + 0u,  qh) * q_scale;
    q1 = vload4(lane + 16u, qh) * q_scale;
    q2 = vload4(lane + 32u, qh) * q_scale;
    q3 = vload4(lane + 48u, qh) * q_scale;
  }

  float4 a0 = (float4)(0.0f), a1 = (float4)(0.0f), a2 = (float4)(0.0f), a3 = (float4)(0.0f);
  float m_val = -3.402823466e+38f;
  float l_val = 0.0f;

  __global const uint* k_base_u = (__global const uint*)k_cache_q8g32 + (ulong)h_kv * 72ul;
  __global const uint* v_base_u = (__global const uint*)v_cache_q8g32 + (ulong)h_kv * 72ul;

#define QSA_TREE_DEQUANT_KV_ROW(PHYS_ROW)                                                    \
  do {                                                                                       \
    const uint _sg = get_sub_group_id();                                                     \
    const uint _gh = get_sub_group_local_id() >> 3;                                          \
    const ulong _roff = (ulong)(PHYS_ROW) * kv_dim_u32;                                      \
    __global const uint* _kv_src = (((_sg & 4u) != 0u) ? v_base_u : k_base_u) + _roff;       \
    __global const uint* _sm_src = _kv_src + 64ul;                                           \
    __local uint* _dst = ((_sg & 4u) != 0u) ? lV[_sg & 3u] : lK[_sg & 3u];                   \
    const uint _h0 = (bt_cap > 1u) ? (_sg >> 3) : 0u;                                        \
    const uint _h1 = (bt_cap > 1u) ? (_h0 + 1u) : ((_sg < 8u) ? 2u : 0u);                    \
    __attribute__((opencl_unroll_hint(1)))                                                   \
    for (uint _hi = _h0; _hi < _h1; ++_hi) {                                                 \
      const uint _q_off = _hi << 7;                                                          \
      const uint _sm_off = _hi << 2;                                                         \
      const uint2 _bh = intel_sub_group_block_read2(_kv_src + (ulong)(_hi << 5));            \
      {                                                                                      \
        const float2 _sm = convert_float2(as_half2(_sm_src[_sm_off + 0u + _gh]));            \
        const float4 _kf =                                                                   \
            fma((float4)(_sm.x), convert_float4(as_uchar4(_bh.x)), (float4)(_sm.y));         \
        intel_sub_group_block_write4(_dst + _q_off + 0u, as_uint4(_kf));                     \
      }                                                                                      \
      {                                                                                      \
        const float2 _sm = convert_float2(as_half2(_sm_src[_sm_off + 2u + _gh]));            \
        const float4 _kf =                                                                   \
            fma((float4)(_sm.x), convert_float4(as_uchar4(_bh.y)), (float4)(_sm.y));         \
        intel_sub_group_block_write4(_dst + _q_off + 64u, as_uint4(_kf));                    \
      }                                                                                      \
    }                                                                                        \
  } while (0)

#define QSA_TREE_COMPACT_Q8G32_DOT_ROW(OUT_SC, KROW)                                         \
  do {                                                                                       \
    const float4 k0 = as_float4(intel_sub_group_block_read4((KROW) + 0u));                   \
    float d = fma(q0.x, k0.x, fma(q0.y, k0.y, fma(q0.z, k0.z, q0.w * k0.w)));                \
    const float4 k1 = as_float4(intel_sub_group_block_read4((KROW) + 64u));                  \
    d = fma(q1.x, k1.x, fma(q1.y, k1.y, fma(q1.z, k1.z, q1.w * k1.w))) + d;                  \
    const float4 k2 = as_float4(intel_sub_group_block_read4((KROW) + 128u));                 \
    d = fma(q2.x, k2.x, fma(q2.y, k2.y, fma(q2.z, k2.z, q2.w * k2.w))) + d;                  \
    const float4 k3 = as_float4(intel_sub_group_block_read4((KROW) + 192u));                 \
    d = fma(q3.x, k3.x, fma(q3.y, k3.y, fma(q3.z, k3.z, q3.w * k3.w))) + d;                  \
    (OUT_SC) = sub_group_reduce_add(d);                                                      \
  } while (0)

#define QSA_TREE_COMPACT_Q8G32_ACC_V_ROW(R, PV)                                              \
  do {                                                                                       \
    const float4 pw4 = (float4)(PV);                                                         \
    __local const uint* vr = lV[(R)];                                                        \
    a0 = fma(pw4, as_float4(intel_sub_group_block_read4(vr + 0u)), a0);                      \
    a1 = fma(pw4, as_float4(intel_sub_group_block_read4(vr + 64u)), a1);                     \
    a2 = fma(pw4, as_float4(intel_sub_group_block_read4(vr + 128u)), a2);                    \
    a3 = fma(pw4, as_float4(intel_sub_group_block_read4(vr + 192u)), a3);                    \
  } while (0)

#define QSA_TREE_ATTEND_FULL4()                                                              \
  do {                                                                                       \
    float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;                                    \
    __attribute__((opencl_unroll_hint(1)))                                                   \
    for (uint _r = 0u; _r < 4u; ++_r) {                                                      \
      float _sc;                                                                             \
      QSA_TREE_COMPACT_Q8G32_DOT_ROW(_sc, lK[_r]);                                           \
      if (_r == 0u) sc0 = _sc;                                                               \
      else if (_r == 1u) sc1 = _sc;                                                          \
      else if (_r == 2u) sc2 = _sc;                                                          \
      else sc3 = _sc;                                                                        \
    }                                                                                        \
    const float tmax = fmax(fmax(sc0, sc1), fmax(sc2, sc3));                                 \
    const float m_new = fmax(m_val, tmax);                                                   \
    const float p0 = native_exp2(sc0 - m_new);                                               \
    const float p1 = native_exp2(sc1 - m_new);                                               \
    const float p2 = native_exp2(sc2 - m_new);                                               \
    const float p3 = native_exp2(sc3 - m_new);                                               \
    const float psum = (p0 + p1) + (p2 + p3);                                                \
    if (m_new > m_val || l_val == 0.0f) {                                                    \
      const float alpha = (l_val > 0.0f) ? native_exp2(m_val - m_new) : 0.0f;                \
      l_val = fma(l_val, alpha, psum);                                                       \
      m_val = m_new;                                                                         \
      const float4 al4 = (float4)(alpha);                                                    \
      a0 = a0 * al4;                                                                         \
      a1 = a1 * al4;                                                                         \
      a2 = a2 * al4;                                                                         \
      a3 = a3 * al4;                                                                         \
    } else {                                                                                 \
      l_val += psum;                                                                         \
    }                                                                                        \
    __attribute__((opencl_unroll_hint(1)))                                                   \
    for (uint _r = 0u; _r < 4u; ++_r) {                                                      \
      const float _pv = (_r == 0u) ? p0 : ((_r == 1u) ? p1 : ((_r == 2u) ? p2 : p3));        \
      QSA_TREE_COMPACT_Q8G32_ACC_V_ROW(_r, _pv);                                             \
    }                                                                                        \
  } while (0)

#define QSA_TREE_ATTEND_MASK4(RMASK)                                                         \
  do {                                                                                       \
    if ((RMASK) == 0xFu) {                                                                   \
      QSA_TREE_ATTEND_FULL4();                                                               \
    } else if ((RMASK) != 0u) {                                                              \
      __attribute__((opencl_unroll_hint(1)))                                                 \
      for (uint r = 0u; r < 4u; ++r) {                                                       \
        if ((((RMASK) >> r) & 1u) == 0u) continue;                                           \
        float sc;                                                                            \
        QSA_TREE_COMPACT_Q8G32_DOT_ROW(sc, lK[r]);                                           \
        const float m_new = fmax(m_val, sc);                                                 \
        const float alpha = (l_val > 0.0f) ? native_exp2(m_val - m_new) : 0.0f;              \
        const float pw = native_exp2(sc - m_new);                                            \
        l_val = fma(l_val, alpha, pw);                                                       \
        m_val = m_new;                                                                       \
        const float4 al4 = (float4)(alpha);                                                  \
        const float4 pw4 = (float4)(pw);                                                     \
        __local const uint* vr = lV[r];                                                      \
        a0 = fma(pw4, as_float4(intel_sub_group_block_read4(vr + 0u)), a0 * al4);            \
        a1 = fma(pw4, as_float4(intel_sub_group_block_read4(vr + 64u)), a1 * al4);           \
        a2 = fma(pw4, as_float4(intel_sub_group_block_read4(vr + 128u)), a2 * al4);          \
        a3 = fma(pw4, as_float4(intel_sub_group_block_read4(vr + 192u)), a3 * al4);          \
      }                                                                                      \
    }                                                                                        \
  } while (0)

#define QSA_TREE_LOWER_BOUND_U32(OUT_IDX, ARR, N_LEN, TARGET_VAL)                            \
  do {                                                                                       \
    uint _lo = 0u;                                                                           \
    uint _hi = (N_LEN);                                                                      \
    const uint _tgt = (TARGET_VAL);                                                          \
    while (_lo < _hi) {                                                                      \
      const uint _mid = _lo + ((_hi - _lo) >> 1);                                            \
      if ((ARR)[_mid] < _tgt) {                                                              \
        _lo = _mid + 1u;                                                                     \
      } else {                                                                               \
        _hi = _mid;                                                                          \
      }                                                                                      \
    }                                                                                        \
    (OUT_IDX) = _lo;                                                                         \
  } while (0)

#define QSA_TREE_SLOT_IN_ANCESTOR(P_VAL, ANC_VAL)                                            \
  (((ANC_VAL) != 0u) && ((P_VAL) < pos0 + B) &&                                              \
   (((P_VAL) < pos0) ||                                                                      \
    ((((P_VAL) - pos0) < 16u) && ((((ANC_VAL) >> ((P_VAL) - pos0)) & 1u) != 0u))))

#define QSA_TREE_SLOT_IN_TAIL(P_VAL, ANC_VAL, TAIL_START_VAL)                                \
  (((ANC_VAL) != 0u) && ((P_VAL) < pos0 + B) &&                                              \
   (((P_VAL) < pos0)                                                                         \
        ? ((P_VAL) >= (TAIL_START_VAL))                                                      \
        : ((((P_VAL) - pos0) < 16u) &&                                                       \
           ((((ANC_VAL) >> ((P_VAL) - pos0)) & 1u) != 0u) &&                                 \
           ((pos0 + popcount((ANC_VAL) & ((1u << ((P_VAL) - pos0)) - 1u))) >=                \
            (TAIL_START_VAL)))))

  if (!has_sel) {
    // Short-context / QSA_SKIP dense ancestor-masked path: zero selected_blocks/counts reads,
    // dequantizing every committed prefix & tree KV block ONCE per (t0, t1) x 8 GQA Q-head WG!
    const uint total_phys_blocks = (pos0 + B + 3u) >> 2;
    const uint base = total_phys_blocks / num_splits;
    const uint rem = total_phys_blocks % num_splits;
    const uint blk_start = split_id * base + min(split_id, rem);
    const uint blk_end = blk_start + base + ((split_id < rem) ? 1u : 0u);
    if (blk_start >= blk_end) {
      if (q_active && lane == 0u) {
        split_ml[ml_idx] = (float2)(-3.402823466e+38f, 0.0f);
      }
      return;
    }

    __attribute__((opencl_unroll_hint(1)))
    for (uint b = blk_start; b < blk_end; ++b) {
      const uint p_base = b << 2;
      if (p_base + 4u <= pos0) {
        const uint my_pp = paged_kv_row(p_base, page_table, pt_offset) + (sg_id & 3u);
        QSA_TREE_DEQUANT_KV_ROW(my_pp);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (q_active) {
          QSA_TREE_ATTEND_FULL4();
        }
        barrier(CLK_LOCAL_MEM_FENCE);
      } else {
        uint mask0 = 0u;
        uint mask1 = 0u;
        for (uint r = 0u; r < 4u; ++r) {
          const uint p = p_base + r;
          if (QSA_TREE_SLOT_IN_ANCESTOR(p, anc0)) mask0 |= (1u << r);
          if (QSA_TREE_SLOT_IN_ANCESTOR(p, anc1)) mask1 |= (1u << r);
        }
        const uint union_mask = mask0 | mask1;
        if (union_mask == 0u) continue;
        if (((union_mask >> (sg_id & 3u)) & 1u) != 0u) {
          const uint my_pp = paged_kv_row(p_base + (sg_id & 3u), page_table, pt_offset);
          QSA_TREE_DEQUANT_KV_ROW(my_pp);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (q_active) {
          const uint my_mask = (node_slot == 0u) ? mask0 : mask1;
          QSA_TREE_ATTEND_MASK4(my_mask);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
      }
    }
  } else {
    // Compact sparse 2K-200K path: 2-way sorted-merge KV sharing across (t0, t1) x 8 GQA Q heads!
    const uint plen0 = (anc0 != 0u) ? popcount(anc0) : 0u;
    const uint plen1 = (anc1 != 0u) ? popcount(anc1) : 0u;
    const uint vis0 = pos0 + plen0;
    const uint vis1 = pos0 + plen1;
    const uint n_pool0 = (anc0 == 0u) ? 0u : ((use_compact == 1u) ? (pos0 >> 2) : (vis0 >> 2));
    const uint n_pool1 = (anc1 == 0u) ? 0u : ((use_compact == 1u) ? (pos0 >> 2) : (vis1 >> 2));
    const uint sel_cnt0 = (anc0 != 0u) ? min(selected_counts[t0], min(n_pool0, max_blocks)) : 0u;
    const uint sel_cnt1 = (anc1 != 0u) ? min(selected_counts[t1], min(n_pool1, max_blocks)) : 0u;
    __global const uint* sel_row0 =
        (sel_cnt0 > 0u) ? (selected_blocks + (ulong)t0 * (ulong)max_blocks) : (__global const uint*)0;
    __global const uint* sel_row1 =
        (sel_cnt1 > 0u) ? (selected_blocks + (ulong)t1 * (ulong)max_blocks) : (__global const uint*)0;

    uint c0 = 0u, e0 = 0u;
    uint c1 = 0u, e1 = 0u;
    const uint cnt_ref = max(sel_cnt0, sel_cnt1);
    if (cnt_ref > 0u) {
      __global const uint* ref_row = (sel_cnt0 >= sel_cnt1) ? sel_row0 : sel_row1;
      const uint ref_i0 = (split_id * cnt_ref) / num_splits;
      const uint ref_i1 = ((split_id + 1u) * cnt_ref) / num_splits;
      const uint b_lo =
          (split_id == 0u) ? 0u : ((ref_i0 < cnt_ref) ? ref_row[ref_i0] : 0xFFFFFFFFu);
      const uint b_hi = (split_id + 1u >= num_splits)
                            ? 0xFFFFFFFFu
                            : ((ref_i1 < cnt_ref) ? ref_row[ref_i1] : 0xFFFFFFFFu);
      if (b_lo < b_hi) {
        if (sel_cnt0 > 0u) {
          QSA_TREE_LOWER_BOUND_U32(c0, sel_row0, sel_cnt0, b_lo);
          if (b_hi == 0xFFFFFFFFu) {
            e0 = sel_cnt0;
          } else {
            QSA_TREE_LOWER_BOUND_U32(e0, sel_row0, sel_cnt0, b_hi);
          }
        }
        if (sel_cnt1 > 0u) {
          QSA_TREE_LOWER_BOUND_U32(c1, sel_row1, sel_cnt1, b_lo);
          if (b_hi == 0xFFFFFFFFu) {
            e1 = sel_cnt1;
          } else {
            QSA_TREE_LOWER_BOUND_U32(e1, sel_row1, sel_cnt1, b_hi);
          }
        }
      }
    }

    __attribute__((opencl_unroll_hint(1)))
    while (c0 < e0 || c1 < e1) {
      while (c0 < e0 && sel_row0[c0] >= n_pool0) ++c0;
      while (c1 < e1 && sel_row1[c1] >= n_pool1) ++c1;
      if (c0 >= e0 && c1 >= e1) break;

      const uint b0_cand = (c0 < e0) ? sel_row0[c0] : 0xFFFFFFFFu;
      const uint b1_cand = (c1 < e1) ? sel_row1[c1] : 0xFFFFFFFFu;
      const uint b_cur = min(b0_cand, b1_cand);
      const uint lp_base = b_cur << 2;
      bool match0 = (b0_cand == b_cur);
      bool match1 = (b1_cand == b_cur);

      uint my_pp;
      if (lp_base + 4u <= pos0) {
        if (match0) ++c0;
        if (match1) ++c1;
        my_pp = paged_kv_row(lp_base, page_table, pt_offset) + (sg_id & 3u);
      } else {
        if (match0 && match1) {
          __attribute__((opencl_unroll_hint(1)))
          for (uint r = 0u; r < 4u; ++r) {
            if (tree_logical_to_slot(lp_base + r, pos0, anc0) !=
                tree_logical_to_slot(lp_base + r, pos0, anc1)) {
              match1 = false;
              break;
            }
          }
        }
        if (match0) ++c0;
        if (match1) ++c1;
        const uint loader_anc = match0 ? anc0 : anc1;
        const uint slot = tree_logical_to_slot(lp_base + (sg_id & 3u), pos0, loader_anc);
        my_pp = paged_kv_row(slot, page_table, pt_offset);
      }
      QSA_TREE_DEQUANT_KV_ROW(my_pp);
      barrier(CLK_LOCAL_MEM_FENCE);

      const bool sg_match = (node_slot == 0u) ? match0 : match1;
      if (q_active && sg_match) {
        QSA_TREE_ATTEND_FULL4();
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }

    const uint tail_start0 = n_pool0 << 2;
    const uint tail_start1 = n_pool1 << 2;
    const uint min_tail_start =
        (anc0 != 0u && anc1 != 0u) ? min(tail_start0, tail_start1)
                                   : ((anc0 != 0u) ? tail_start0 : tail_start1);
    const uint tail_blk0 = min_tail_start >> 2;
    const uint tail_blk_end = (pos0 + B + 3u) >> 2;
    const uint total_tail_blks = (tail_blk_end > tail_blk0) ? (tail_blk_end - tail_blk0) : 0u;
    const uint t_base = total_tail_blks / num_splits;
    const uint t_rem = total_tail_blks % num_splits;
    const uint tb_start = tail_blk0 + split_id * t_base + min(split_id, t_rem);
    const uint tb_end = tb_start + t_base + ((split_id < t_rem) ? 1u : 0u);

    __attribute__((opencl_unroll_hint(1)))
    for (uint tb = tb_start; tb < tb_end; ++tb) {
      const uint p_base = tb << 2;
      uint mask0 = 0u;
      uint mask1 = 0u;
      for (uint r = 0u; r < 4u; ++r) {
        const uint p = p_base + r;
        if (QSA_TREE_SLOT_IN_TAIL(p, anc0, tail_start0)) mask0 |= (1u << r);
        if (QSA_TREE_SLOT_IN_TAIL(p, anc1, tail_start1)) mask1 |= (1u << r);
      }
      const uint union_mask = mask0 | mask1;
      if (union_mask == 0u) continue;
      if (((union_mask >> (sg_id & 3u)) & 1u) != 0u) {
        const uint my_pp = paged_kv_row(p_base + (sg_id & 3u), page_table, pt_offset);
        QSA_TREE_DEQUANT_KV_ROW(my_pp);
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      if (q_active) {
        const uint my_mask = (node_slot == 0u) ? mask0 : mask1;
        QSA_TREE_ATTEND_MASK4(my_mask);
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }

#undef QSA_TREE_SLOT_IN_ANCESTOR
#undef QSA_TREE_SLOT_IN_TAIL
#undef QSA_TREE_LOWER_BOUND_U32
#undef QSA_TREE_ATTEND_MASK4
#undef QSA_TREE_ATTEND_FULL4
#undef QSA_TREE_COMPACT_Q8G32_ACC_V_ROW
#undef QSA_TREE_COMPACT_Q8G32_DOT_ROW
#undef QSA_TREE_DEQUANT_KV_ROW

  if (q_active) {
    if (lane == 0u) {
      split_ml[ml_idx] = (float2)(m_val, l_val);
    }
    if (l_val > 0.0f) {
      __global float* dst_f = split_acc + ml_idx * 256ul;
      q8g32_store_acc4(dst_f, 0u, lane, a0);
      q8g32_store_acc4(dst_f, 1u, lane, a1);
      q8g32_store_acc4(dst_f, 2u, lane, a2);
      q8g32_store_acc4(dst_f, 3u, lane, a3);
    }
  }
}

// 16e. Paged-KV In-Place Forward Winning-Path KV & `idx_k_raw` Compaction (`win_path[s] >= s`)
//      Preserves `qsa_tree_kv_compact_kernel` unchanged for legacy callers while supporting
//      64-token paged KV tables (`page_table == 0` for contiguous caches). Because `page_table`
//      is injective on allocated pages and `src_idx >= s`, forward copy `s = 0..commit_n-1` never
//      clobbers any source row needed by a later step even across 64-token page boundaries.
//      Mutable `uint32_t` scalar args: 5 = pos0, 6 = path_lo, 7 = path_hi, 8 = commit_n.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_tree_kv_compact_paged_kernel(__global uint* k_cache_u32,
                                               __global uint* v_cache_u32,
                                               __global ushort* idx_k_raw_fp16,
                                               __global const uint* page_table,
                                               uint pt_offset,
                                               uint pos0,
                                               uint path_lo,
                                               uint path_hi,
                                               uint commit_n,
                                               uint kv_row_u32,
                                               uint indexer_head_dim) {
  const uint col = get_global_id(0);
  const uint n_steps = min(commit_n, 16u);
  for (uint s = 0u; s < n_steps; ++s) {
    const uint word = (s < 8u) ? path_lo : path_hi;
    const uint shift = (s & 7u) << 2;
    const uint src_idx = (word >> shift) & 0xFu;
    if (src_idx == s) continue;
    const ulong src_row = (ulong)paged_kv_row(pos0 + src_idx, page_table, pt_offset);
    const ulong dst_row = (ulong)paged_kv_row(pos0 + s, page_table, pt_offset);
    if (col < kv_row_u32) {
      const ulong src_kv = src_row * (ulong)kv_row_u32 + (ulong)col;
      const ulong dst_kv = dst_row * (ulong)kv_row_u32 + (ulong)col;
      k_cache_u32[dst_kv] = k_cache_u32[src_kv];
      v_cache_u32[dst_kv] = v_cache_u32[src_kv];
    }
    if (idx_k_raw_fp16 != 0 && col < indexer_head_dim) {
      idx_k_raw_fp16[dst_row * (ulong)indexer_head_dim + (ulong)col] =
          idx_k_raw_fp16[src_row * (ulong)indexer_head_dim + (ulong)col];
    }
  }
}
#endif  // !ARCJET_QSA_FSA_ONLY

// ============================================================================
// V06 (vision/v06-mrope): 3-axis (T, H, W) interleaved M-RoPE kernel variants.
//
// ADDITIONS ONLY. Every kernel above keeps its name, its argument list and its
// body, so the text-only path (no image, offset 0) compiles to the same code
// and runs with the same arguments as before.
//
// These variants serve the chunks and steps whose rope angle is NOT `pos0 + row`:
//   * a prefill chunk that contains image rows (per-row (t, h, w)),
//   * text after an image (one constant offset on all three axes),
//   * batched decode rows with a different offset per row,
//   * MTP draft / verify and the MTP prompt-KV pass.
// The KV cache row stays the logical token index `pos0 + row`; only the angle
// changes, so slot addressing, causal bounds and paging are untouched.
//
// Angle input (uniform for all three plans, no scalar twin):
//   `pos3`  : `__global const uint*`, 3 uints per row of the launch, laid out
//             `[3 * T]` as (t, h, w) for row 0, row 1, ... The host writes it
//             (USM host memory) before the launch / graph replay, so a
//             pre-recorded mutable graph needs no extra mutable scalar.
//   `pool_pos3` : same layout, indexed by POOL BLOCK `b`, so the host decides
//             which position a pooled indexer key rotates with (open question 1
//             of ADR-0010 stays a host-side switch, not a kernel constant).
//
// Axis map mirrors arcjet::cpu::apply_partial_mrope_interleaved
// (src/kernels/cpu/qsa_ref.cpp:10-40): pair j uses the H axis when
// (j % 3) == 1 && j < 3 * mrope_section[1], the W axis when
// (j % 3) == 2 && j < 3 * mrope_section[2], and the T axis otherwise; pairing
// is NeoX (j, j + rotary_dim / 2). With t == h == w the arithmetic is
// bit-identical to `rope_neox_pair`.
// ============================================================================

inline uint mrope_axis_pos(uint j, uint pos_t, uint pos_h, uint pos_w, uint sec_h, uint sec_w) {
  if ((j % 3u) == 1u && j < 3u * sec_h) return pos_h;
  if ((j % 3u) == 2u && j < 3u * sec_w) return pos_w;
  return pos_t;
}

inline void rope_neox_pair_mrope(float x0, float x1, uint j, uint rotary_dim, uint pos_t,
                                 uint pos_h, uint pos_w, uint sec_h, uint sec_w, float rope_theta,
                                 float* o0, float* o1) {
  const uint pos = mrope_axis_pos(j, pos_t, pos_h, pos_w, sec_h, sec_w);
  const float exp_arg = -2.0f * (float)j / (float)rotary_dim;
  const float freq = powr(rope_theta, exp_arg);
  const float angle = (float)pos * freq;
  float c;
  const float s = sincos(angle, &c);
  *o0 = fma(x0, c, -x1 * s);
  *o1 = fma(x0, s, x1 * c);
}

#ifndef ARCJET_QSA_FSA_ONLY

// ----------------------------------------------------------------------------
// V06-1. Fused QKV prep + Q8g32 KV append with a per-row 3-axis angle.
//        Twin of `qsa_prepare_qkv_q8g32_kernel`; extra args 19..21.
// ----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_prepare_qkv_q8g32_mrope_kernel(__global const float* q_gate_raw,
                                                 __global const float* k_raw,
                                                 __global const float* v_raw,
                                                 __global const float* q_norm,
                                                 __global const float* k_norm,
                                                 __global float* q_out,
                                                 __global float* gate_out,
                                                 __global uchar* k_cache_q8g32,
                                                 __global uchar* v_cache_q8g32,
                                                 __global float* debug_q_normed,
                                                 __global float* debug_k_normed,
                                                 uint pos0,
                                                 uint T,
                                                 uint num_q_heads,
                                                 uint num_kv_heads,
                                                 uint head_dim,
                                                 uint rotary_dim,
                                                 float rope_theta,
                                                 float eps,
                                                 __global const uint* pos3,
                                                 uint mrope_sec_h,
                                                 uint mrope_sec_w) {
  const uint wg = get_group_id(0);
  const uint lid = get_local_id(0);
  const uint tq = T * num_q_heads;
  const uint n_pairs = rotary_dim >> 1;

  __local float sg_sums[4];
  __local float k_row[256];

  if (wg < tq) {
    const uint t = wg / num_q_heads;
    const uint h = wg % num_q_heads;
    const uint ax_t = pos3[3u * t + 0u];
    const uint ax_h = pos3[3u * t + 1u];
    const uint ax_w = pos3[3u * t + 2u];
    const ulong q_dim = (ulong)num_q_heads * (ulong)head_dim;
    __global const float* src_q =
        q_gate_raw + (ulong)t * 2ul * q_dim + (ulong)h * 2ul * (ulong)head_dim;
    __global const float* src_g = src_q + (ulong)head_dim;
    __global float* dst_q = q_out + (ulong)t * q_dim + (ulong)h * (ulong)head_dim;
    __global float* dst_g = gate_out + (ulong)t * q_dim + (ulong)h * (ulong)head_dim;
    __global float* dbg_q = (debug_q_normed != 0)
        ? (debug_q_normed + (ulong)t * q_dim + (ulong)h * (ulong)head_dim)
        : 0;

    float sq = 0.0f;
    for (uint d = lid; d < head_dim; d += 64u) {
      const float v = src_q[d];
      if (head_dim <= 256u) k_row[d] = v;
      sq = fma(v, v, sq);
      dst_g[d] = src_g[d];
    }
    const float total = wg_reduce_sum_64_sg16(sq, sg_sums);
    const float inv_rms = rsqrt(total / (float)head_dim + eps);

    for (uint j = lid; j < n_pairs; j += 64u) {
      const float qj0 = (head_dim <= 256u) ? k_row[j] : src_q[j];
      const float qj1 = (head_dim <= 256u) ? k_row[j + n_pairs] : src_q[j + n_pairs];
      const float x0 = qj0 * inv_rms * q_norm[j];
      const float x1 = qj1 * inv_rms * q_norm[j + n_pairs];
      if (dbg_q != 0) {
        dbg_q[j] = x0;
        dbg_q[j + n_pairs] = x1;
      }
      float r0, r1;
      rope_neox_pair_mrope(x0, x1, j, rotary_dim, ax_t, ax_h, ax_w, mrope_sec_h, mrope_sec_w,
                           rope_theta, &r0, &r1);
      dst_q[j] = r0;
      dst_q[j + n_pairs] = r1;
    }
    for (uint d = rotary_dim + lid; d < head_dim; d += 64u) {
      const float qd = (head_dim <= 256u) ? k_row[d] : src_q[d];
      const float v = qd * inv_rms * q_norm[d];
      if (dbg_q != 0) dbg_q[d] = v;
      dst_q[d] = v;
    }
  } else {
    const uint local_wg = wg - tq;
    if (local_wg >= T * num_kv_heads) return;
    const uint t = local_wg / num_kv_heads;
    const uint h = local_wg % num_kv_heads;
    const uint pos = pos0 + t;
    const uint ax_t = pos3[3u * t + 0u];
    const uint ax_h = pos3[3u * t + 1u];
    const uint ax_w = pos3[3u * t + 2u];
    const uint sg_id = get_sub_group_id();
    const uint lane = get_sub_group_local_id();
    const uint num_groups = head_dim >> 5;
    const ulong kv_dim = (ulong)num_kv_heads * (ulong)head_dim;
    const ulong head_bytes = (ulong)head_dim + (ulong)num_groups * 4ul;
    const ulong kv_row_bytes = (ulong)num_kv_heads * head_bytes;

    __global const float* src_k = k_raw + (ulong)t * kv_dim + (ulong)h * (ulong)head_dim;
    __global const float* src_v = v_raw + (ulong)t * kv_dim + (ulong)h * (ulong)head_dim;
    __global uchar* dst_k = k_cache_q8g32 + (ulong)pos * kv_row_bytes + (ulong)h * head_bytes;
    __global uchar* dst_v = v_cache_q8g32 + (ulong)pos * kv_row_bytes + (ulong)h * head_bytes;
    __global half2* dst_k_sm = (__global half2*)(dst_k + head_dim);
    __global half2* dst_v_sm = (__global half2*)(dst_v + head_dim);
    __global float* dbg_k = (debug_k_normed != 0)
        ? (debug_k_normed + (ulong)t * kv_dim + (ulong)h * (ulong)head_dim)
        : 0;

    float sq = 0.0f;
    for (uint d = lid; d < head_dim; d += 64u) {
      const float v = src_k[d];
      if (head_dim <= 256u) k_row[d] = v;
      sq = fma(v, v, sq);
    }
    const float total = wg_reduce_sum_64_sg16(sq, sg_sums);
    const float inv_rms = rsqrt(total / (float)head_dim + eps);

    for (uint j = lid; j < n_pairs; j += 64u) {
      const float kj0 = (head_dim <= 256u) ? k_row[j] : src_k[j];
      const float kj1 = (head_dim <= 256u) ? k_row[j + n_pairs] : src_k[j + n_pairs];
      const float x0 = kj0 * inv_rms * k_norm[j];
      const float x1 = kj1 * inv_rms * k_norm[j + n_pairs];
      if (dbg_k != 0) {
        dbg_k[j] = x0;
        dbg_k[j + n_pairs] = x1;
      }
      float r0, r1;
      rope_neox_pair_mrope(x0, x1, j, rotary_dim, ax_t, ax_h, ax_w, mrope_sec_h, mrope_sec_w,
                           rope_theta, &r0, &r1);
      k_row[j] = r0;
      k_row[j + n_pairs] = r1;
    }
    for (uint d = rotary_dim + lid; d < head_dim; d += 64u) {
      const float kd = (head_dim <= 256u) ? k_row[d] : src_k[d];
      const float v = kd * inv_rms * k_norm[d];
      if (dbg_k != 0) dbg_k[d] = v;
      k_row[d] = v;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint g = sg_id; g < num_groups; g += 4u) {
      const uint base = g << 5;
      const float2 kx = (float2)(k_row[base + (lane << 1)], k_row[base + (lane << 1) + 1u]);
      q8g32_store_group_sg16(kx, lane, dst_k + base, dst_k_sm + g);
      const float2 vx = vload2((g << 4) + lane, src_v);
      q8g32_store_group_sg16(vx, lane, dst_v + base, dst_v_sm + g);
    }
  }
}

// ----------------------------------------------------------------------------
// V06-2. Fused indexer Q (norm + 3-axis rope) + idx_k_raw FP16 append.
//        Twin of `qsa_indexer_q_kraw_fused_kernel`; extra args 12..14.
// ----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_indexer_q_kraw_fused_mrope_kernel(__global const float* idx_q_raw,
                                                    __global const float* idx_k_raw,
                                                    __global const float* idx_q_norm,
                                                    __global float* idx_q_out,
                                                    __global ushort* idx_k_raw_cache_fp16,
                                                    uint pos0,
                                                    uint T,
                                                    uint indexer_n_heads,
                                                    uint indexer_head_dim,
                                                    uint rotary_dim,
                                                    float rope_theta,
                                                    float eps,
                                                    __global const uint* pos3,
                                                    uint mrope_sec_h,
                                                    uint mrope_sec_w) {
  const uint wg = get_group_id(0);
  const uint lid = get_local_id(0);
  const uint tq = T * indexer_n_heads;
  __local float sg_sums[4];

  if (wg < tq) {
    const uint t = wg / indexer_n_heads;
    const uint ax_t = pos3[3u * t + 0u];
    const uint ax_h = pos3[3u * t + 1u];
    const uint ax_w = pos3[3u * t + 2u];
    const ulong off = (ulong)wg * (ulong)indexer_head_dim;
    __global const float* src = idx_q_raw + off;
    __global float* dst = idx_q_out + off;

    float sq = 0.0f;
    for (uint d = lid; d < indexer_head_dim; d += 64u) {
      const float v = src[d];
      sq = fma(v, v, sq);
    }
    const float total = wg_reduce_sum_64_sg16(sq, sg_sums);
    const float inv_rms = rsqrt(total / (float)indexer_head_dim + eps);

    const uint eff_rot = min(rotary_dim, indexer_head_dim);
    const uint n_pairs = eff_rot >> 1;
    for (uint j = lid; j < n_pairs; j += 64u) {
      const float x0 = src[j] * inv_rms * idx_q_norm[j];
      const float x1 = src[j + n_pairs] * inv_rms * idx_q_norm[j + n_pairs];
      float r0, r1;
      rope_neox_pair_mrope(x0, x1, j, eff_rot, ax_t, ax_h, ax_w, mrope_sec_h, mrope_sec_w,
                           rope_theta, &r0, &r1);
      dst[j] = r0;
      dst[j + n_pairs] = r1;
    }
    for (uint d = eff_rot + lid; d < indexer_head_dim; d += 64u) {
      dst[d] = src[d] * inv_rms * idx_q_norm[d];
    }
  } else {
    const uint t = wg - tq;
    if (t >= T) return;
    __global const float* src = idx_k_raw + (ulong)t * (ulong)indexer_head_dim;
    __global ushort* dst = idx_k_raw_cache_fp16 + (ulong)(pos0 + t) * (ulong)indexer_head_dim;
    for (uint d = lid; d < indexer_head_dim; d += 64u) {
      dst[d] = f32_to_u16(src[d]);
    }
  }
}

// ----------------------------------------------------------------------------
// V06-3. FP16 pooled indexer key with a host-chosen per-pool 3-axis position.
//        Twin of `qsa_indexer_k_pool_kernel`; extra args 10..12.
// ----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_indexer_k_pool_mrope_kernel(__global const ushort* idx_k_raw_cache_fp16,
                                              __global const float* idx_k_norm,
                                              __global ushort* idx_k_pool_cache_fp16,
                                              uint first_pool,
                                              uint num_new_pools,
                                              uint indexer_head_dim,
                                              uint rotary_dim,
                                              float rope_theta,
                                              uint kpool,
                                              float eps,
                                              __global const uint* pool_pos3,
                                              uint mrope_sec_h,
                                              uint mrope_sec_w) {
  const uint pi = get_group_id(0);
  const uint lid = get_local_id(0);
  if (pi >= num_new_pools) return;
  const uint b = first_pool + pi;
  const uint block_pos = b * kpool;
  const uint ax_t = pool_pos3[3u * b + 0u];
  const uint ax_h = pool_pos3[3u * b + 1u];
  const uint ax_w = pool_pos3[3u * b + 2u];

  __local float sg_sums[4];
  __local float lmean[256];
  const float inv_kp = 1.0f / (float)kpool;

  float sq = 0.0f;
  for (uint d = lid; d < indexer_head_dim; d += 64u) {
    float acc = 0.0f;
    for (uint r = 0; r < kpool; ++r) {
      acc += u16_to_f32(
          idx_k_raw_cache_fp16[(ulong)(block_pos + r) * (ulong)indexer_head_dim + (ulong)d]);
    }
    const float m = acc * inv_kp;
    lmean[d] = m;
    sq = fma(m, m, sq);
  }
  const float total = wg_reduce_sum_64_sg16(sq, sg_sums);
  const float inv_rms = rsqrt(total / (float)indexer_head_dim + eps);

  __global ushort* dst = idx_k_pool_cache_fp16 + (ulong)b * (ulong)indexer_head_dim;
  const uint eff_rot = min(rotary_dim, indexer_head_dim);
  const uint n_pairs = eff_rot >> 1;
  for (uint j = lid; j < n_pairs; j += 64u) {
    const float x0 = lmean[j] * inv_rms * idx_k_norm[j];
    const float x1 = lmean[j + n_pairs] * inv_rms * idx_k_norm[j + n_pairs];
    float r0, r1;
    rope_neox_pair_mrope(x0, x1, j, eff_rot, ax_t, ax_h, ax_w, mrope_sec_h, mrope_sec_w,
                         rope_theta, &r0, &r1);
    dst[j] = f32_to_u16(r0);
    dst[j + n_pairs] = f32_to_u16(r1);
  }
  for (uint d = eff_rot + lid; d < indexer_head_dim; d += 64u) {
    dst[d] = f32_to_u16(lmean[d] * inv_rms * idx_k_norm[d]);
  }
}

// ----------------------------------------------------------------------------
// V06-4. Single-token (T = 1) fused indexer Q + K_raw + conditional FP16 pool
//        update with 3-axis angles. Twin of
//        `qsa_indexer_q_kraw_kpool_decode_kernel`; extra args 14..17
//        (the twin has 14 arguments, indices 0..13).
//        `pos3` is read at row 0; `pool_pos3` at pool block b = pos0 / kpool.
// ----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_indexer_q_kraw_kpool_decode_mrope_kernel(__global const float* idx_q_raw,
                                                           __global const float* idx_k_raw,
                                                           __global const float* idx_q_norm,
                                                           __global const float* idx_k_norm,
                                                           __global float* idx_q_out,
                                                           __global ushort* idx_k_raw_cache_fp16,
                                                           __global ushort* idx_k_pool_cache_fp16,
                                                           uint pos0,
                                                           uint indexer_n_heads,
                                                           uint indexer_head_dim,
                                                           uint rotary_dim,
                                                           float rope_theta,
                                                           uint kpool,
                                                           float eps,
                                                           __global const uint* pos3,
                                                           __global const uint* pool_pos3,
                                                           uint mrope_sec_h,
                                                           uint mrope_sec_w) {
  const uint wg = get_group_id(0);
  const uint lid = get_local_id(0);
  __local float sg_sums[4];
  __local float lmean[256];

  if (wg < indexer_n_heads) {
    const uint ax_t = pos3[0u];
    const uint ax_h = pos3[1u];
    const uint ax_w = pos3[2u];
    const ulong off = (ulong)wg * (ulong)indexer_head_dim;
    __global const float* src = idx_q_raw + off;
    __global float* dst = idx_q_out + off;

    float sq = 0.0f;
    for (uint d = lid; d < indexer_head_dim; d += 64u) {
      const float v = src[d];
      sq = fma(v, v, sq);
    }
    const float total = wg_reduce_sum_64_sg16(sq, sg_sums);
    const float inv_rms = rsqrt(total / (float)indexer_head_dim + eps);

    const uint eff_rot = min(rotary_dim, indexer_head_dim);
    const uint n_pairs = eff_rot >> 1;
    for (uint j = lid; j < n_pairs; j += 64u) {
      const float x0 = src[j] * inv_rms * idx_q_norm[j];
      const float x1 = src[j + n_pairs] * inv_rms * idx_q_norm[j + n_pairs];
      float r0, r1;
      rope_neox_pair_mrope(x0, x1, j, eff_rot, ax_t, ax_h, ax_w, mrope_sec_h, mrope_sec_w,
                           rope_theta, &r0, &r1);
      dst[j] = r0;
      dst[j + n_pairs] = r1;
    }
    for (uint d = eff_rot + lid; d < indexer_head_dim; d += 64u) {
      dst[d] = src[d] * inv_rms * idx_q_norm[d];
    }
  } else if (wg == indexer_n_heads) {
    __global ushort* kraw_dst = idx_k_raw_cache_fp16 + (ulong)pos0 * (ulong)indexer_head_dim;
    for (uint d = lid; d < indexer_head_dim; d += 64u) {
      kraw_dst[d] = f32_to_u16(idx_k_raw[d]);
    }
    if (kpool > 0u && ((pos0 + 1u) % kpool) == 0u && indexer_head_dim <= 256u) {
      barrier(CLK_GLOBAL_MEM_FENCE);
      const uint b = pos0 / kpool;
      const uint block_pos = b * kpool;
      const uint ax_t = pool_pos3[3u * b + 0u];
      const uint ax_h = pool_pos3[3u * b + 1u];
      const uint ax_w = pool_pos3[3u * b + 2u];
      const float inv_kp = 1.0f / (float)kpool;
      float sq = 0.0f;
      for (uint d = lid; d < indexer_head_dim; d += 64u) {
        float acc = 0.0f;
        for (uint r = 0u; r < kpool; ++r) {
          acc += u16_to_f32(
              idx_k_raw_cache_fp16[(ulong)(block_pos + r) * (ulong)indexer_head_dim + (ulong)d]);
        }
        const float m = acc * inv_kp;
        lmean[d] = m;
        sq = fma(m, m, sq);
      }
      const float total = wg_reduce_sum_64_sg16(sq, sg_sums);
      const float inv_rms = rsqrt(total / (float)indexer_head_dim + eps);

      __global ushort* dst = idx_k_pool_cache_fp16 + (ulong)b * (ulong)indexer_head_dim;
      const uint eff_rot = min(rotary_dim, indexer_head_dim);
      const uint n_pairs = eff_rot >> 1;
      for (uint j = lid; j < n_pairs; j += 64u) {
        const float x0 = lmean[j] * inv_rms * idx_k_norm[j];
        const float x1 = lmean[j + n_pairs] * inv_rms * idx_k_norm[j + n_pairs];
        float r0, r1;
        rope_neox_pair_mrope(x0, x1, j, eff_rot, ax_t, ax_h, ax_w, mrope_sec_h, mrope_sec_w,
                             rope_theta, &r0, &r1);
        dst[j] = f32_to_u16(r0);
        dst[j + n_pairs] = f32_to_u16(r1);
      }
      for (uint d = eff_rot + lid; d < indexer_head_dim; d += 64u) {
        dst[d] = f32_to_u16(lmean[d] * inv_rms * idx_k_norm[d]);
      }
    }
  }
}

// ----------------------------------------------------------------------------
// V06-5. Single-token (T = 1) fused indexer Q + K_raw + incremental INT8 pool
//        update with 3-axis angles. Twin of
//        `qsa_indexer_q_kraw_kpool_i8_decode_kernel`, contiguous KV only (the
//        paged twin is deliberately not built: paged KV is off in production and
//        the dispatch entry point refuses a page table). Extra args 16..19.
// ----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_indexer_q_kraw_kpool_i8_decode_mrope_kernel(
    __global const float* __restrict__ idx_q_raw,
    __global const float* __restrict__ idx_k_raw,
    __global const float* __restrict__ idx_q_norm,
    __global const float* __restrict__ idx_k_norm,
    __global float* __restrict__ idx_q_out,
    __global ushort* __restrict__ idx_k_raw_cache_fp16,
    __global ushort* __restrict__ idx_k_pool_cache_fp16,
    __global char* __restrict__ idx_k_pool_i8,
    __global ushort* __restrict__ idx_k_pool_i8_scale,
    uint pos0,
    uint indexer_n_heads,
    uint indexer_head_dim,
    uint rotary_dim,
    float rope_theta,
    uint kpool,
    float eps,
    __global const uint* __restrict__ pos3,
    __global const uint* __restrict__ pool_pos3,
    uint mrope_sec_h,
    uint mrope_sec_w) {
  const uint wg = get_group_id(0);
  const uint lid = get_local_id(0);  // 0..63 (4 x SG16)
  __local float sg_buf[4];
  __local float lmean[256];
  __local float lrot[256];

  if (wg < indexer_n_heads) {
    const uint ax_t = pos3[0u];
    const uint ax_h = pos3[1u];
    const uint ax_w = pos3[2u];
    const ulong off = (ulong)wg * (ulong)indexer_head_dim;
    __global const float* src = idx_q_raw + off;
    __global float* dst = idx_q_out + off;

    float sq = 0.0f;
    for (uint d = lid; d < indexer_head_dim; d += 64u) {
      const float v = src[d];
      sq = fma(v, v, sq);
    }
    const float total = wg_reduce_sum_64_sg16(sq, sg_buf);
    const float inv_rms = rsqrt(total / (float)indexer_head_dim + eps);

    const uint eff_rot = min(rotary_dim, indexer_head_dim);
    const uint n_pairs = eff_rot >> 1;
    for (uint j = lid; j < n_pairs; j += 64u) {
      const float x0 = src[j] * inv_rms * idx_q_norm[j];
      const float x1 = src[j + n_pairs] * inv_rms * idx_q_norm[j + n_pairs];
      float r0, r1;
      rope_neox_pair_mrope(x0, x1, j, eff_rot, ax_t, ax_h, ax_w, mrope_sec_h, mrope_sec_w,
                           rope_theta, &r0, &r1);
      dst[j] = r0;
      dst[j + n_pairs] = r1;
    }
    for (uint d = eff_rot + lid; d < indexer_head_dim; d += 64u) {
      dst[d] = src[d] * inv_rms * idx_q_norm[d];
    }
  } else if (wg == indexer_n_heads) {
    __global ushort* kraw_dst = idx_k_raw_cache_fp16 + (ulong)pos0 * (ulong)indexer_head_dim;
    for (uint d = lid; d < indexer_head_dim; d += 64u) {
      kraw_dst[d] = f32_to_u16(idx_k_raw[d]);
    }
    if (kpool > 0u && ((pos0 + 1u) % kpool) == 0u && indexer_head_dim <= 256u) {
      barrier(CLK_GLOBAL_MEM_FENCE);
      const uint b = pos0 / kpool;
      const uint block_pos = b * kpool;
      const uint ax_t = pool_pos3[3u * b + 0u];
      const uint ax_h = pool_pos3[3u * b + 1u];
      const uint ax_w = pool_pos3[3u * b + 2u];
      const float inv_kp = 1.0f / (float)kpool;

      float sq = 0.0f;
      for (uint d = lid; d < indexer_head_dim; d += 64u) {
        float acc = 0.0f;
        for (uint r = 0u; r < kpool; ++r) {
          acc += u16_to_f32(
              idx_k_raw_cache_fp16[(ulong)(block_pos + r) * (ulong)indexer_head_dim + (ulong)d]);
        }
        const float m = acc * inv_kp;
        lmean[d] = m;
        sq = fma(m, m, sq);
      }
      const float total = wg_reduce_sum_64_sg16(sq, sg_buf);
      const float inv_rms = rsqrt(total / (float)indexer_head_dim + eps);

      __global ushort* fp16_dst =
          (idx_k_pool_cache_fp16 != 0)
              ? (idx_k_pool_cache_fp16 + (ulong)b * (ulong)indexer_head_dim)
              : 0;
      const uint eff_rot = min(rotary_dim, indexer_head_dim);
      const uint n_pairs = eff_rot >> 1;
      float local_max = 0.0f;
      for (uint j = lid; j < n_pairs; j += 64u) {
        const float x0 = lmean[j] * inv_rms * idx_k_norm[j];
        const float x1 = lmean[j + n_pairs] * inv_rms * idx_k_norm[j + n_pairs];
        float r0, r1;
        rope_neox_pair_mrope(x0, x1, j, eff_rot, ax_t, ax_h, ax_w, mrope_sec_h, mrope_sec_w,
                             rope_theta, &r0, &r1);
        const ushort h0 = f32_to_u16(r0);
        const ushort h1 = f32_to_u16(r1);
        if (fp16_dst != 0) {
          fp16_dst[j] = h0;
          fp16_dst[j + n_pairs] = h1;
        }
        const float f0 = u16_to_f32(h0);
        const float f1 = u16_to_f32(h1);
        lrot[j] = f0;
        lrot[j + n_pairs] = f1;
        local_max = fmax(local_max, fmax(fabs(f0), fabs(f1)));
      }
      for (uint d = eff_rot + lid; d < indexer_head_dim; d += 64u) {
        const ushort hd = f32_to_u16(lmean[d] * inv_rms * idx_k_norm[d]);
        if (fp16_dst != 0) fp16_dst[d] = hd;
        const float fd = u16_to_f32(hd);
        lrot[d] = fd;
        local_max = fmax(local_max, fabs(fd));
      }
      const float rmax = qsa_wg_reduce_max_64_sg16(local_max, sg_buf);
      const half h_sc = (half)((rmax > 0.0f) ? (rmax * (1.0f / 127.0f)) : 0.0f);
      const float f_sc = (float)h_sc;
      const float inv_sc = (f_sc > 0.0f) ? (1.0f / f_sc) : 0.0f;
      if (lid == 0u) idx_k_pool_i8_scale[b] = as_ushort(h_sc);
      __global char* i8_dst = idx_k_pool_i8 + (ulong)b * (ulong)indexer_head_dim;
      for (uint d = lid; d < indexer_head_dim; d += 64u) {
        const float qv = clamp(lrot[d] * inv_sc, -127.0f, 127.0f);
        const char4 q4 = convert_char4_sat_rte((float4)(qv, 0.0f, 0.0f, 0.0f));
        i8_dst[d] = q4.x;
      }
    }
  }
}

// ----------------------------------------------------------------------------
// V06-6. Incremental INT8 pooled indexer key with a host-chosen per-pool 3-axis
//        position. Twin of `qsa_indexer_k_pool_i8_append_kernel`, contiguous KV
//        only. Extra args 12..14.
// ----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_indexer_k_pool_i8_append_mrope_kernel(
    __global const ushort* __restrict__ idx_k_raw_cache_fp16,
    __global const float* __restrict__ idx_k_norm,
    __global ushort* __restrict__ idx_k_pool_cache_fp16,
    __global char* __restrict__ idx_k_pool_i8,
    __global ushort* __restrict__ idx_k_pool_i8_scale,
    uint first_pool,
    uint num_new_pools,
    uint indexer_head_dim,
    uint rotary_dim,
    float rope_theta,
    uint kpool,
    float eps,
    __global const uint* __restrict__ pool_pos3,
    uint mrope_sec_h,
    uint mrope_sec_w) {
  const uint pi = get_group_id(0);
  const uint lid = get_local_id(0);  // 0..63 (4 x SG16)
  if (pi >= num_new_pools || kpool == 0u || indexer_head_dim > 256u) return;

  const uint b = first_pool + pi;
  const uint block_pos = b * kpool;
  const uint ax_t = pool_pos3[3u * b + 0u];
  const uint ax_h = pool_pos3[3u * b + 1u];
  const uint ax_w = pool_pos3[3u * b + 2u];
  const float inv_kp = 1.0f / (float)kpool;

  __local float sg_buf[4];
  __local float lmean[256];
  __local float lrot[256];

  float sq = 0.0f;
  for (uint d = lid; d < indexer_head_dim; d += 64u) {
    float acc = 0.0f;
    for (uint r = 0u; r < kpool; ++r) {
      acc += u16_to_f32(
          idx_k_raw_cache_fp16[(ulong)(block_pos + r) * (ulong)indexer_head_dim + (ulong)d]);
    }
    const float m = acc * inv_kp;
    lmean[d] = m;
    sq = fma(m, m, sq);
  }
  const float total = wg_reduce_sum_64_sg16(sq, sg_buf);
  const float inv_rms = rsqrt(total / (float)indexer_head_dim + eps);

  __global ushort* fp16_dst =
      (idx_k_pool_cache_fp16 != 0) ? (idx_k_pool_cache_fp16 + (ulong)b * (ulong)indexer_head_dim)
                                   : 0;
  const uint eff_rot = min(rotary_dim, indexer_head_dim);
  const uint n_pairs = eff_rot >> 1;
  float local_max = 0.0f;
  for (uint j = lid; j < n_pairs; j += 64u) {
    const float x0 = lmean[j] * inv_rms * idx_k_norm[j];
    const float x1 = lmean[j + n_pairs] * inv_rms * idx_k_norm[j + n_pairs];
    float r0, r1;
    rope_neox_pair_mrope(x0, x1, j, eff_rot, ax_t, ax_h, ax_w, mrope_sec_h, mrope_sec_w,
                         rope_theta, &r0, &r1);
    const ushort h0 = f32_to_u16(r0);
    const ushort h1 = f32_to_u16(r1);
    if (fp16_dst != 0) {
      fp16_dst[j] = h0;
      fp16_dst[j + n_pairs] = h1;
    }
    const float f0 = u16_to_f32(h0);
    const float f1 = u16_to_f32(h1);
    lrot[j] = f0;
    lrot[j + n_pairs] = f1;
    local_max = fmax(local_max, fmax(fabs(f0), fabs(f1)));
  }
  for (uint d = eff_rot + lid; d < indexer_head_dim; d += 64u) {
    const ushort hd = f32_to_u16(lmean[d] * inv_rms * idx_k_norm[d]);
    if (fp16_dst != 0) fp16_dst[d] = hd;
    const float fd = u16_to_f32(hd);
    lrot[d] = fd;
    local_max = fmax(local_max, fabs(fd));
  }

  const float rmax = qsa_wg_reduce_max_64_sg16(local_max, sg_buf);
  const half h_sc = (half)((rmax > 0.0f) ? (rmax * (1.0f / 127.0f)) : 0.0f);
  const float f_sc = (float)h_sc;
  const float inv_sc = (f_sc > 0.0f) ? (1.0f / f_sc) : 0.0f;
  if (lid == 0u) idx_k_pool_i8_scale[b] = as_ushort(h_sc);
  __global char* i8_dst = idx_k_pool_i8 + (ulong)b * (ulong)indexer_head_dim;
  for (uint d = lid; d < indexer_head_dim; d += 64u) {
    const float qv = clamp(lrot[d] * inv_sc, -127.0f, 127.0f);
    const char4 q4 = convert_char4_sat_rte((float4)(qv, 0.0f, 0.0f, 0.0f));
    i8_dst[d] = q4.x;
  }
}

#endif  // !ARCJET_QSA_FSA_ONLY
