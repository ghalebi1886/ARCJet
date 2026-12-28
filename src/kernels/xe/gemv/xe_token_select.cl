#pragma OPENCL EXTENSION cl_khr_fp16 : enable

// ============================================================================
// Model-agnostic Intel Arc / Xe on-device token selection & sampling kernels:
//   1. Exact 2-stage deterministic greedy argmax (NaN-safe, lowest-ID tie-break,
//      optional 0xFFFFFFFFu vocab_map masking)
//   2. Exact 3-pass 11/11/10-bit Radix Top-K (K <= 256) + lowest-ID tie-break
//      + 1-WG 256-element SLM Bitonic Sort + optional 0xFFFFFFFFu masking
//   3. Optional compensated-FP32 full-vocab softmax partition function (Z_all)
//      for lossless top_k=0 nucleus (top_p) sampling
//   4. Ticket 42: Position-keyed Philox-4x32-10 on-device stochastic sampling
//      (1-WG top-K/top-P CDF draw + early-exit 2-stage full-vocab Gumbel-max)
//   5. Ticket 42: SG=8 on-GPU dynamic W8_XE/Q8_0_XE -> symmetric g32 W4_XE
//      draft-vocabulary row updater (0 B lm_head D2H, fixed p2_offset)
//
// Compiled with strict IEEE-754 semantics (NO -cl-fast-relaxed-math).
// Zero GRF spills target on Arrow Lake-P Arc 140T (arl-h).
// ============================================================================

#define ST_PREFIX        0u
#define ST_REMAINING_K   1u
#define ST_TOTAL_VALID   2u
#define ST_ACTUAL_K      3u
#define ST_THRESHOLD_KEY 4u
#define ST_EQ_NEEDED     5u
#define ST_BIN_COUNT     6u
#define ST_GT_COUNT      7u
#define ST_OUT_COUNT     8u
#define ST_NEED_GUMBEL   15u

inline uint is_not_nan_f32(float v) {
  return ((as_uint(v) & 0x7FFFFFFFu) <= 0x7F800000u) ? 1u : 0u;
}

inline uint is_valid_sampled_f32(float v) {
  const uint bits = as_uint(v);
  // Valid iff not NaN and strictly > -Inf (matches host Sampler::sample).
  return (((bits & 0x7FFFFFFFu) <= 0x7F800000u) && (bits != 0xFF800000u)) ? 1u : 0u;
}

inline uint is_unmasked_idx(__global const uint* restrict vocab_map, uint idx) {
  return (vocab_map == 0 || vocab_map[idx] != 0xFFFFFFFFu) ? 1u : 0u;
}

inline uint float_to_ordered_uint(float v) {
  uint bits = as_uint(v);
  // Normalize -0.0f to +0.0f so -0.0f == +0.0f matches IEEE-754 comparison.
  if (bits == 0x80000000u) {
    bits = 0u;
  }
  return (bits & 0x80000000u) ? (~bits) : (bits ^ 0x80000000u);
}

inline bool cand_is_better(float va, uint ia, uint fa, float vb, uint ib, uint fb) {
  if (fa == 0u) return false;
  if (fb == 0u) return true;
  if (va != vb) return va > vb;
  return ia < ib;
}

inline void twosum_add(float a_hi, float a_lo, float b_hi, float b_lo,
                       float* out_hi, float* out_lo) {
  const float s = a_hi + b_hi;
  const float bb = s - a_hi;
  const float e = (a_hi - (s - bb)) + (b_hi - bb) + a_lo + b_lo;
  const float hi = s + e;
  *out_hi = hi;
  *out_lo = e - (hi - s);
}

// Random123 Philox-4x32-10 counter-based PRNG (bit-exact match with C++ philox4x32_10).
inline uint4 philox4x32_10(uint2 key, uint4 ctr) {
  const uint M0 = 0xD2511F53u;
  const uint M1 = 0xCD9E8D57u;
  const uint W0 = 0x9E3779B9u;
  const uint W1 = 0xBB67AE85u;
  #pragma unroll
  for (uint r = 0u; r < 10u; ++r) {
    const uint hi0 = mul_hi(M0, ctr.x);
    const uint lo0 = M0 * ctr.x;
    const uint hi1 = mul_hi(M1, ctr.z);
    const uint lo1 = M1 * ctr.z;
    ctr = (uint4)(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
    key.x += W0;
    key.y += W1;
  }
  return ctr;
}

inline float philox_uniform_01(uint r) {
  return (float)(r >> 9u) * (1.0f / 8388608.0f) + (0.5f / 8388608.0f);
}

// ----------------------------------------------------------------------------
// 1. Greedy Argmax Stage 1 (G <= 128 WGs, local_size = 256, SG = 16)
// ----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void token_select_argmax_stage1(
    __global const float* restrict logits,
    uint vocab_size,
    __global const uint* restrict vocab_map,
    __global float* restrict part_val,
    __global uint* restrict part_id,
    __global uint* restrict part_valid) {
  const uint lid = get_local_id(0);
  const uint wg = get_group_id(0);
  const uint ng = get_num_groups(0);
  const uint gid = wg * 256u + lid;
  const uint stride = ng * 256u;

  float best_v = 0.0f;
  uint best_id = 0xFFFFFFFFu;
  uint best_f = 0u;

  const uint n4 = vocab_size >> 2;
  if (vocab_map == 0 && n4 > 0u && (((ulong)logits) & 15UL) == 0UL) {
    __global const float4* restrict logits4 = (__global const float4*)logits;
    for (uint i4 = gid; i4 < n4; i4 += stride) {
      const float4 v4 = logits4[i4];
      const uint base = i4 << 2;
      const uint f0 = is_not_nan_f32(v4.x);
      if (cand_is_better(v4.x, base + 0u, f0, best_v, best_id, best_f)) {
        best_v = v4.x; best_id = base + 0u; best_f = f0;
      }
      const uint f1 = is_not_nan_f32(v4.y);
      if (cand_is_better(v4.y, base + 1u, f1, best_v, best_id, best_f)) {
        best_v = v4.y; best_id = base + 1u; best_f = f1;
      }
      const uint f2 = is_not_nan_f32(v4.z);
      if (cand_is_better(v4.z, base + 2u, f2, best_v, best_id, best_f)) {
        best_v = v4.z; best_id = base + 2u; best_f = f2;
      }
      const uint f3 = is_not_nan_f32(v4.w);
      if (cand_is_better(v4.w, base + 3u, f3, best_v, best_id, best_f)) {
        best_v = v4.w; best_id = base + 3u; best_f = f3;
      }
    }
    const uint tail_start = n4 << 2;
    for (uint idx = tail_start + gid; idx < vocab_size; idx += stride) {
      const float v = logits[idx];
      const uint f = is_not_nan_f32(v);
      if (cand_is_better(v, idx, f, best_v, best_id, best_f)) {
        best_v = v; best_id = idx; best_f = f;
      }
    }
  } else {
    for (uint idx = gid; idx < vocab_size; idx += stride) {
      if (!is_unmasked_idx(vocab_map, idx)) continue;
      const float v = logits[idx];
      const uint f = is_not_nan_f32(v);
      if (cand_is_better(v, idx, f, best_v, best_id, best_f)) {
        best_v = v; best_id = idx; best_f = f;
      }
    }
  }

  // Intra-subgroup reduction (SG = 16)
  #pragma unroll
  for (uint off = 8u; off >= 1u; off >>= 1u) {
    const float ov = intel_sub_group_shuffle_xor(best_v, off);
    const uint oi = intel_sub_group_shuffle_xor(best_id, off);
    const uint of = intel_sub_group_shuffle_xor(best_f, off);
    if (cand_is_better(ov, oi, of, best_v, best_id, best_f)) {
      best_v = ov; best_id = oi; best_f = of;
    }
  }

  __local float sm_v[16];
  __local uint sm_i[16];
  __local uint sm_f[16];

  const uint sgid = get_sub_group_id();
  const uint sglid = get_sub_group_local_id();
  if (sglid == 0u) {
    sm_v[sgid] = best_v;
    sm_i[sgid] = best_id;
    sm_f[sgid] = best_f;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  if (sgid == 0u) {
    float v = sm_v[sglid];
    uint id = sm_i[sglid];
    uint f = sm_f[sglid];
    #pragma unroll
    for (uint off = 8u; off >= 1u; off >>= 1u) {
      const float ov = intel_sub_group_shuffle_xor(v, off);
      const uint oi = intel_sub_group_shuffle_xor(id, off);
      const uint of = intel_sub_group_shuffle_xor(f, off);
      if (cand_is_better(ov, oi, of, v, id, f)) {
        v = ov; id = oi; f = of;
      }
    }
    if (sglid == 0u) {
      part_val[wg] = v;
      part_id[wg] = id;
      part_valid[wg] = f;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}

// ----------------------------------------------------------------------------
// 2. Greedy Argmax Stage 2 (G = 1, local_size = 128, SG = 16)
//    Writes 8-byte {uint32_t token_id, float max_logit} to `out_u32[0..1]`.
// ----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void token_select_argmax_stage2(
    __global const float* restrict part_val,
    __global const uint* restrict part_id,
    __global const uint* restrict part_valid,
    uint num_groups,
    __global uint* restrict out_u32) {
  const uint lid = get_local_id(0);
  float best_v = 0.0f;
  uint best_id = 0xFFFFFFFFu;
  uint best_f = 0u;

  if (lid < num_groups) {
    best_v = part_val[lid];
    best_id = part_id[lid];
    best_f = part_valid[lid];
  }

  #pragma unroll
  for (uint off = 8u; off >= 1u; off >>= 1u) {
    const float ov = intel_sub_group_shuffle_xor(best_v, off);
    const uint oi = intel_sub_group_shuffle_xor(best_id, off);
    const uint of = intel_sub_group_shuffle_xor(best_f, off);
    if (cand_is_better(ov, oi, of, best_v, best_id, best_f)) {
      best_v = ov; best_id = oi; best_f = of;
    }
  }

  __local float sm_v[8];
  __local uint sm_i[8];
  __local uint sm_f[8];

  const uint sgid = get_sub_group_id();
  const uint sglid = get_sub_group_local_id();
  if (sglid == 0u) {
    sm_v[sgid] = best_v;
    sm_i[sgid] = best_id;
    sm_f[sgid] = best_f;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  if (sgid == 0u) {
    float v = (sglid < 8u) ? sm_v[sglid] : 0.0f;
    uint id = (sglid < 8u) ? sm_i[sglid] : 0xFFFFFFFFu;
    uint f = (sglid < 8u) ? sm_f[sglid] : 0u;
    #pragma unroll
    for (uint off = 8u; off >= 1u; off >>= 1u) {
      const float ov = intel_sub_group_shuffle_xor(v, off);
      const uint oi = intel_sub_group_shuffle_xor(id, off);
      const uint of = intel_sub_group_shuffle_xor(f, off);
      if (cand_is_better(ov, oi, of, v, id, f)) {
        v = ov; id = oi; f = of;
      }
    }
    if (sglid == 0u) {
      if (f != 0u) {
        out_u32[0] = id;
        out_u32[1] = as_uint(v);
      } else {
        out_u32[0] = 0xFFFFFFFFu;
        out_u32[1] = 0u;
      }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}

// ----------------------------------------------------------------------------
// 3. Radix Top-K Reset (G = 1, local_size = 256)
// ----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void token_select_radix_reset(
    __global uint* restrict ghist,
    __global uint* restrict state,
    __global uint* restrict wg_eq_counts) {
  const uint lid = get_local_id(0);
  #pragma unroll
  for (uint j = 0u; j < 8u; ++j) {
    ghist[lid + j * 256u] = 0u;
  }
  if (lid < 16u) {
    state[lid] = 0u;
  }
  if (lid < 64u) {
    wg_eq_counts[lid] = 0u;
  }
}

// ----------------------------------------------------------------------------
// 4. Radix Top-K Histogram Pass (G = 64, local_size = 256, SG = 16)
// ----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void token_select_radix_hist(
    __global const float* restrict logits,
    uint vocab_size,
    __global const uint* restrict vocab_map,
    uint shift,
    uint bin_mask,
    uint prefix_mask,
    __global const uint* restrict state,
    __global uint* restrict ghist) {
  const uint lid = get_local_id(0);
  const uint wg = get_group_id(0);
  const uint ng = get_num_groups(0);
  const uint gid = wg * 256u + lid;
  const uint stride = ng * 256u;

  __local uint lhist[2048];
  const uint num_bins = bin_mask + 1u;
  for (uint b = lid; b < num_bins; b += 256u) {
    lhist[b] = 0u;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  const uint cur_prefix = (prefix_mask == 0u) ? 0u : state[ST_PREFIX];
  if (prefix_mask != 0u && state[ST_ACTUAL_K] == 0u) {
    barrier(CLK_LOCAL_MEM_FENCE);
    return;
  }

  const uint n4 = vocab_size >> 2;
  if (vocab_map == 0 && n4 > 0u && (((ulong)logits) & 15UL) == 0UL) {
    __global const float4* restrict logits4 = (__global const float4*)logits;
    for (uint i4 = gid; i4 < n4; i4 += stride) {
      const float4 v4 = logits4[i4];
      if (is_valid_sampled_f32(v4.x)) {
        const uint k = float_to_ordered_uint(v4.x);
        if ((k & prefix_mask) == cur_prefix) atomic_inc(&lhist[(k >> shift) & bin_mask]);
      }
      if (is_valid_sampled_f32(v4.y)) {
        const uint k = float_to_ordered_uint(v4.y);
        if ((k & prefix_mask) == cur_prefix) atomic_inc(&lhist[(k >> shift) & bin_mask]);
      }
      if (is_valid_sampled_f32(v4.z)) {
        const uint k = float_to_ordered_uint(v4.z);
        if ((k & prefix_mask) == cur_prefix) atomic_inc(&lhist[(k >> shift) & bin_mask]);
      }
      if (is_valid_sampled_f32(v4.w)) {
        const uint k = float_to_ordered_uint(v4.w);
        if ((k & prefix_mask) == cur_prefix) atomic_inc(&lhist[(k >> shift) & bin_mask]);
      }
    }
    const uint tail_start = n4 << 2;
    for (uint idx = tail_start + gid; idx < vocab_size; idx += stride) {
      const float v = logits[idx];
      if (is_valid_sampled_f32(v)) {
        const uint k = float_to_ordered_uint(v);
        if ((k & prefix_mask) == cur_prefix) atomic_inc(&lhist[(k >> shift) & bin_mask]);
      }
    }
  } else {
    for (uint idx = gid; idx < vocab_size; idx += stride) {
      if (!is_unmasked_idx(vocab_map, idx)) continue;
      const float v = logits[idx];
      if (is_valid_sampled_f32(v)) {
        const uint k = float_to_ordered_uint(v);
        if ((k & prefix_mask) == cur_prefix) atomic_inc(&lhist[(k >> shift) & bin_mask]);
      }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  for (uint b = lid; b < num_bins; b += 256u) {
    const uint c = lhist[b];
    if (c != 0u) {
      atomic_add(&ghist[b], c);
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}

// ----------------------------------------------------------------------------
// 5. Radix Top-K Step / Descending Prefix Scan (G = 1, local_size = 256, SG = 16)
// ----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void token_select_radix_step(
    uint pass,
    uint shift,
    uint num_bins,
    uint req_k,
    __global uint* restrict ghist,
    __global uint* restrict state) {
  const uint lid = get_local_id(0);
  const uint sgid = get_sub_group_id();
  const uint sglid = get_sub_group_local_id();

  const uint bins_per_thread = num_bins >> 8;
  const uint rev_base = lid * bins_per_thread;

  uint t_sum = 0u;
  for (uint j = 0u; j < bins_per_thread; ++j) {
    const uint bin = (num_bins - 1u) - (rev_base + j);
    t_sum += ghist[bin];
  }

  __local uint sm_scan[17];
  const uint sg_incl = sub_group_scan_inclusive_add(t_sum);
  const uint sg_excl = sg_incl - t_sum;
  if (sglid == 15u) {
    sm_scan[sgid] = sg_incl;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  if (sgid == 0u) {
    const uint s = sm_scan[sglid];
    const uint se = sub_group_scan_exclusive_add(s);
    sm_scan[sglid] = se;
    if (sglid == 15u) {
      sm_scan[16] = se + s;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  const uint t_excl = sm_scan[sgid] + sg_excl;
  const uint total_in_pass = sm_scan[16];
  barrier(CLK_LOCAL_MEM_FENCE);

  uint rem = 0u;
  uint actual_k = 0u;
  if (pass == 0u) {
    actual_k = (req_k < total_in_pass) ? req_k : total_in_pass;
    rem = actual_k;
    if (lid == 0u) {
      state[ST_TOTAL_VALID] = total_in_pass;
      state[ST_ACTUAL_K] = actual_k;
    }
  } else {
    actual_k = state[ST_ACTUAL_K];
    rem = state[ST_REMAINING_K];
  }

  if (rem == 0u) {
    if (lid == 0u) {
      state[ST_REMAINING_K] = 0u;
      state[ST_BIN_COUNT] = 0u;
      state[ST_EQ_NEEDED] = 0u;
      state[ST_GT_COUNT] = 0u;
      state[ST_OUT_COUNT] = 0u;
    }
  } else if (t_excl < rem && (t_excl + t_sum) >= rem) {
    uint running = t_excl;
    for (uint j = 0u; j < bins_per_thread; ++j) {
      const uint bin = (num_bins - 1u) - (rev_base + j);
      const uint c = ghist[bin];
      if (running < rem && (running + c) >= rem) {
        const uint new_prefix = state[ST_PREFIX] | (bin << shift);
        const uint new_rem = rem - running;
        state[ST_PREFIX] = new_prefix;
        state[ST_REMAINING_K] = new_rem;
        state[ST_BIN_COUNT] = c;
        if (pass == 2u) {
          state[ST_THRESHOLD_KEY] = new_prefix;
          state[ST_EQ_NEEDED] = new_rem;
          state[ST_GT_COUNT] = actual_k - new_rem;
          state[ST_OUT_COUNT] = 0u;
        }
        break;
      }
      running += c;
    }
  }

  barrier(CLK_GLOBAL_MEM_FENCE);
  for (uint j = 0u; j < bins_per_thread; ++j) {
    const uint bin = (num_bins - 1u) - (rev_base + j);
    ghist[bin] = 0u;
  }
}

// ----------------------------------------------------------------------------
// 6. Radix Top-K Gather (G = 64, local_size = 256, SG = 16)
// ----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void token_select_radix_gather(
    __global const float* restrict logits,
    uint vocab_size,
    __global const uint* restrict vocab_map,
    __global uint* restrict state,
    __global uint* restrict wg_eq_counts,
    __global float* restrict cand_val,
    __global uint* restrict cand_id) {
  __local uint sm_eq[16];
  const uint actual_k = state[ST_ACTUAL_K];
  if (actual_k == 0u) return;

  const uint thresh = state[ST_THRESHOLD_KEY];
  const uint eq_needed = state[ST_EQ_NEEDED];
  const uint bin_count = state[ST_BIN_COUNT];
  const uint need_tie_pass = (bin_count > eq_needed) ? 1u : 0u;

  const uint lid = get_local_id(0);
  const uint wg = get_group_id(0);
  const uint ng = get_num_groups(0);
  const uint chunk = (vocab_size + ng - 1u) / ng;
  const uint wg_start = wg * chunk;
  const uint wg_end = min(vocab_size, wg_start + chunk);

  uint local_eq = 0u;
  for (uint idx = wg_start + lid; idx < wg_end; idx += 256u) {
    if (!is_unmasked_idx(vocab_map, idx)) continue;
    const float v = logits[idx];
    if (!is_valid_sampled_f32(v)) continue;
    const uint k = float_to_ordered_uint(v);
    if (k > thresh) {
      const uint pos = atomic_inc(&state[ST_OUT_COUNT]);
      if (pos < actual_k) {
        cand_val[pos] = v;
        cand_id[pos] = idx;
      }
    } else if (k == thresh) {
      if (need_tie_pass == 0u) {
        const uint pos = atomic_inc(&state[ST_OUT_COUNT]);
        if (pos < actual_k) {
          cand_val[pos] = v;
          cand_id[pos] = idx;
        }
      } else {
        local_eq += 1u;
      }
    }
  }

  if (need_tie_pass != 0u) {
    const uint sg_sum = sub_group_reduce_add(local_eq);
    const uint sgid = get_sub_group_id();
    const uint sglid = get_sub_group_local_id();
    if (sglid == 0u) {
      sm_eq[sgid] = sg_sum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sgid == 0u) {
      const uint tot = sub_group_reduce_add(sm_eq[sglid]);
      if (sglid == 0u) {
        wg_eq_counts[wg] = tot;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
}

// ----------------------------------------------------------------------------
// 7. Radix Top-K Finalize + 256-Element SLM Bitonic Sort (G = 1, local = 256)
// ----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void token_select_radix_finalize(
    __global const float* restrict logits,
    uint vocab_size,
    __global const uint* restrict vocab_map,
    __global const uint* restrict state,
    __global const uint* restrict wg_eq_counts,
    __global float* restrict cand_val,
    __global uint* restrict cand_id,
    __global uint* restrict out_u32) {
  const uint lid = get_local_id(0);
  const uint sgid = get_sub_group_id();
  const uint sglid = get_sub_group_local_id();

  const uint actual_k = state[ST_ACTUAL_K];
  const uint total_valid = state[ST_TOTAL_VALID];
  if (actual_k == 0u) {
    if (lid == 0u) {
      out_u32[0] = 0u;
      out_u32[1] = total_valid;
      out_u32[2] = 0u;
      out_u32[3] = 0u;
    }
    return;
  }

  const uint thresh = state[ST_THRESHOLD_KEY];
  const uint eq_needed = state[ST_EQ_NEEDED];
  const uint bin_count = state[ST_BIN_COUNT];
  const uint gt_count = state[ST_GT_COUNT];

  __local uint sm_scan[17];

  if (bin_count > eq_needed) {
    const uint chunk = (vocab_size + 63u) / 64u;
    uint collected = 0u;
    for (uint wg = 0u; wg < 64u && collected < eq_needed; ++wg) {
      const uint wgc = wg_eq_counts[wg];
      if (wgc == 0u) continue;
      const uint wg_start = wg * chunk;
      const uint wg_end = min(vocab_size, wg_start + chunk);
      for (uint base = wg_start; base < wg_end && collected < eq_needed; base += 256u) {
        const uint idx = base + lid;
        uint match = 0u;
        float v = 0.0f;
        if (idx < wg_end && is_unmasked_idx(vocab_map, idx)) {
          v = logits[idx];
          if (is_valid_sampled_f32(v) && float_to_ordered_uint(v) == thresh) {
            match = 1u;
          }
        }
        const uint sg_incl = sub_group_scan_inclusive_add(match);
        const uint sg_excl = sg_incl - match;
        if (sglid == 15u) {
          sm_scan[sgid] = sg_incl;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sgid == 0u) {
          const uint s = sm_scan[sglid];
          const uint se = sub_group_scan_exclusive_add(s);
          sm_scan[sglid] = se;
          if (sglid == 15u) {
            sm_scan[16] = se + s;
          }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const uint rank = sm_scan[sgid] + sg_excl;
        const uint blk_tot = sm_scan[16];
        barrier(CLK_LOCAL_MEM_FENCE);

        if (match != 0u && (collected + rank) < eq_needed) {
          const uint dst = gt_count + collected + rank;
          if (dst < actual_k) {
            cand_val[dst] = v;
            cand_id[dst] = idx;
          }
        }
        const uint rem_need = eq_needed - collected;
        collected += (blk_tot < rem_need) ? blk_tot : rem_need;
      }
    }
    barrier(CLK_GLOBAL_MEM_FENCE);
  }

  __local float s_val[256];
  __local uint s_id[256];
  __local uint s_valid[256];

  if (lid < actual_k) {
    s_val[lid] = cand_val[lid];
    s_id[lid] = cand_id[lid];
    s_valid[lid] = 1u;
  } else {
    s_val[lid] = 0.0f;
    s_id[lid] = 0xFFFFFFFFu;
    s_valid[lid] = 0u;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  for (uint size = 2u; size <= 256u; size <<= 1u) {
    const bool dir = ((lid & size) == 0u);
    for (uint stride = size >> 1u; stride > 0u; stride >>= 1u) {
      const uint ixj = lid ^ stride;
      if (ixj > lid) {
        const float va = s_val[lid];
        const uint ia = s_id[lid];
        const uint fa = s_valid[lid];
        const float vb = s_val[ixj];
        const uint ib = s_id[ixj];
        const uint fb = s_valid[ixj];
        const bool a_better = cand_is_better(va, ia, fa, vb, ib, fb);
        const bool do_swap = dir ? (!a_better) : a_better;
        if (do_swap) {
          s_val[lid] = vb; s_id[lid] = ib; s_valid[lid] = fb;
          s_val[ixj] = va; s_id[ixj] = ia; s_valid[ixj] = fa;
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }

  if (lid == 0u) {
    out_u32[0] = actual_k;
    out_u32[1] = total_valid;
    out_u32[2] = 0u;
    out_u32[3] = 0u;
  }
  if (lid < actual_k) {
    out_u32[4u + (lid << 1) + 0u] = as_uint(s_val[lid]);
    out_u32[4u + (lid << 1) + 1u] = s_id[lid];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}

// ----------------------------------------------------------------------------
// 8. Optional Full-Vocab Compensated Exp-Sum Stage 1 (G = 64, local = 256)
// ----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void token_select_exp_sum_stage1(
    __global const float* restrict logits,
    uint vocab_size,
    __global const uint* restrict vocab_map,
    float inv_temperature,
    __global const uint* restrict out_u32,
    __global float* restrict part_hi,
    __global float* restrict part_lo) {
  const uint lid = get_local_id(0);
  const uint wg = get_group_id(0);
  const uint ng = get_num_groups(0);
  const uint gid = wg * 256u + lid;
  const uint stride = ng * 256u;

  const uint actual_k = out_u32[0];
  if (actual_k == 0u) {
    if (lid == 0u) {
      part_hi[wg] = 0.0f;
      part_lo[wg] = 0.0f;
    }
    return;
  }

  const float max_logit = as_float(out_u32[4]);
  if ((as_uint(max_logit) & 0x7F800000u) == 0x7F800000u) {
    if (lid == 0u) {
      part_hi[wg] = 0.0f;
      part_lo[wg] = 0.0f;
    }
    return;
  }

  float sum_hi = 0.0f;
  float sum_lo = 0.0f;
  for (uint idx = gid; idx < vocab_size; idx += stride) {
    if (!is_unmasked_idx(vocab_map, idx)) continue;
    const float v = logits[idx];
    if (is_valid_sampled_f32(v)) {
      const float p = exp((v - max_logit) * inv_temperature);
      twosum_add(sum_hi, sum_lo, p, 0.0f, &sum_hi, &sum_lo);
    }
  }

  #pragma unroll
  for (uint off = 8u; off >= 1u; off >>= 1u) {
    const float o_hi = intel_sub_group_shuffle_xor(sum_hi, off);
    const float o_lo = intel_sub_group_shuffle_xor(sum_lo, off);
    twosum_add(sum_hi, sum_lo, o_hi, o_lo, &sum_hi, &sum_lo);
  }

  __local float sm_hi[16];
  __local float sm_lo[16];
  const uint sgid = get_sub_group_id();
  const uint sglid = get_sub_group_local_id();
  if (sglid == 0u) {
    sm_hi[sgid] = sum_hi;
    sm_lo[sgid] = sum_lo;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  if (sgid == 0u) {
    float hi = sm_hi[sglid];
    float lo = sm_lo[sglid];
    #pragma unroll
    for (uint off = 8u; off >= 1u; off >>= 1u) {
      const float o_hi = intel_sub_group_shuffle_xor(hi, off);
      const float o_lo = intel_sub_group_shuffle_xor(lo, off);
      twosum_add(hi, lo, o_hi, o_lo, &hi, &lo);
    }
    if (sglid == 0u) {
      part_hi[wg] = hi;
      part_lo[wg] = lo;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}

// ----------------------------------------------------------------------------
// 9. Optional Full-Vocab Compensated Exp-Sum Stage 2 (G = 1, local = 64)
// ----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void token_select_exp_sum_stage2(
    __global const float* restrict part_hi,
    __global const float* restrict part_lo,
    uint num_groups,
    __global uint* restrict out_u32) {
  const uint lid = get_local_id(0);
  float hi = (lid < num_groups) ? part_hi[lid] : 0.0f;
  float lo = (lid < num_groups) ? part_lo[lid] : 0.0f;

  #pragma unroll
  for (uint off = 8u; off >= 1u; off >>= 1u) {
    const float o_hi = intel_sub_group_shuffle_xor(hi, off);
    const float o_lo = intel_sub_group_shuffle_xor(lo, off);
    twosum_add(hi, lo, o_hi, o_lo, &hi, &lo);
  }

  __local float sm_hi[4];
  __local float sm_lo[4];
  const uint sgid = get_sub_group_id();
  const uint sglid = get_sub_group_local_id();
  if (sglid == 0u) {
    sm_hi[sgid] = hi;
    sm_lo[sgid] = lo;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  if (sgid == 0u) {
    float r_hi = (sglid < 4u) ? sm_hi[sglid] : 0.0f;
    float r_lo = (sglid < 4u) ? sm_lo[sglid] : 0.0f;
    #pragma unroll
    for (uint off = 8u; off >= 1u; off >>= 1u) {
      const float o_hi = intel_sub_group_shuffle_xor(r_hi, off);
      const float o_lo = intel_sub_group_shuffle_xor(r_lo, off);
      twosum_add(r_hi, r_lo, o_hi, o_lo, &r_hi, &r_lo);
    }
    if (sglid == 0u) {
      out_u32[2] = as_uint(r_hi);
      out_u32[3] = as_uint(r_lo);
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}

// ----------------------------------------------------------------------------
// 10. Draft-vocabulary remap (G = 1, local_size = 16)
// ----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void token_select_remap_u32(__global const uint* restrict sel,
                                     __global const uint* restrict map,
                                     uint n,
                                     __global uint* restrict out) {
  if (get_global_id(0) == 0u) {
    const uint i = sel[0];
    out[0] = (i < n) ? map[i] : i;
  }
}

// ----------------------------------------------------------------------------
// 11. Ticket 42: Position-Keyed Philox Top-K / Nucleus Sampler (G = 1, local = 256, SG = 16)
//     Draws directly from `topk_out_u32` (temperature + top_k + top_p keeping >= 1 token),
//     falls back to deterministic argmax if all logits are -Inf, or sets `ST_NEED_GUMBEL = 1`
//     when `use_z_all != 0` and top-256 does not cover the requested mass.
// ----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void token_select_sample_topk_kernel(
    __global const float* restrict logits,
    uint vocab_size,
    __global const uint* restrict vocab_map,
    __global const uint* restrict topk_out_u32,
    __global uint* restrict radix_state,
    uint inv_temp_bits,
    uint top_p_bits,
    uint req_top_k,
    uint use_z_all,
    uint seed_lo,
    uint seed_hi,
    uint seq_pos,
    uint subseq,
    __global uint* restrict out_token_dev,
    __global uint* restrict out_active_probs_u32,
    uint min_p_bits) {
  const uint lid = get_local_id(0);
  const uint sgid = get_sub_group_id();
  const uint sglid = get_sub_group_local_id();

  __local float sm_f[17];
  __local uint sm_u[16];
  __local uint sm_f_valid[16];
  __local float s_pfx[256];

  const uint actual_k = topk_out_u32[0];
  const uint total_valid = topk_out_u32[1];

  // Fallback to deterministic argmax if all unmasked logits are -Inf or NaN (`actual_k == 0`).
  if (actual_k == 0u) {
    float best_v = 0.0f;
    uint best_id = 0xFFFFFFFFu;
    uint best_f = 0u;
    for (uint idx = lid; idx < vocab_size; idx += 256u) {
      if (!is_unmasked_idx(vocab_map, idx)) continue;
      const float v = logits[idx];
      const uint f = is_not_nan_f32(v);
      if (cand_is_better(v, idx, f, best_v, best_id, best_f)) {
        best_v = v; best_id = idx; best_f = f;
      }
    }
    #pragma unroll
    for (uint off = 8u; off >= 1u; off >>= 1u) {
      const float ov = intel_sub_group_shuffle_xor(best_v, off);
      const uint oi = intel_sub_group_shuffle_xor(best_id, off);
      const uint of = intel_sub_group_shuffle_xor(best_f, off);
      if (cand_is_better(ov, oi, of, best_v, best_id, best_f)) {
        best_v = ov; best_id = oi; best_f = of;
      }
    }
    if (sglid == 0u) {
      sm_f[sgid] = best_v;
      sm_u[sgid] = best_id;
      sm_f_valid[sgid] = best_f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sgid == 0u) {
      float v = sm_f[sglid];
      uint id = sm_u[sglid];
      uint f = sm_f_valid[sglid];
      #pragma unroll
      for (uint off = 8u; off >= 1u; off >>= 1u) {
        const float ov = intel_sub_group_shuffle_xor(v, off);
        const uint oi = intel_sub_group_shuffle_xor(id, off);
        const uint of = intel_sub_group_shuffle_xor(f, off);
        if (cand_is_better(ov, oi, of, v, id, f)) {
          v = ov; id = oi; f = of;
        }
      }
      if (sglid == 0u) {
        const uint chosen = (f != 0u) ? id : 0xFFFFFFFFu;
        radix_state[ST_NEED_GUMBEL] = 0u;
        out_token_dev[0] = chosen;
        if (out_active_probs_u32 != 0) {
          if (chosen != 0xFFFFFFFFu) {
            out_active_probs_u32[0] = 1u;
            out_active_probs_u32[1] = 0u;
            out_active_probs_u32[2] = 0u;
            out_active_probs_u32[3] = 0u;
            out_active_probs_u32[4] = as_uint(1.0f);
            out_active_probs_u32[5] = (vocab_map != 0) ? vocab_map[chosen] : chosen;
          } else {
            out_active_probs_u32[0] = 0u;
            out_active_probs_u32[1] = 0u;
          }
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    return;
  }

  const uint eff_k =
      (use_z_all == 0u && req_top_k > 0u && req_top_k < actual_k) ? req_top_k : actual_k;
  const float max_l = as_float(topk_out_u32[4u]);
  const uint top0_id = topk_out_u32[5u];
  const float inv_temp = as_float(inv_temp_bits);
  const float top_p = as_float(top_p_bits);
  const uint max_nonfinite = ((as_uint(max_l) & 0x7F800000u) == 0x7F800000u) ? 1u : 0u;

  if (inv_temp <= 0.0f || top_p <= 0.0f || (use_z_all == 0u && eff_k <= 1u) ||
      max_nonfinite != 0u) {
    if (lid == 0u) {
      radix_state[ST_NEED_GUMBEL] = 0u;
      out_token_dev[0] = top0_id;
      if (out_active_probs_u32 != 0) {
        out_active_probs_u32[0] = 1u;
        out_active_probs_u32[1] = total_valid;
        out_active_probs_u32[2] = 0u;
        out_active_probs_u32[3] = 0u;
        out_active_probs_u32[4] = as_uint(1.0f);
        out_active_probs_u32[5] = (vocab_map != 0) ? vocab_map[top0_id] : top0_id;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    return;
  }

  const float cand_l = (lid < eff_k) ? as_float(topk_out_u32[4u + (lid << 1)]) : 0.0f;
  const uint cand_id = (lid < eff_k) ? topk_out_u32[4u + (lid << 1) + 1u] : 0xFFFFFFFFu;
  const float min_p = as_float(min_p_bits);
  const float w_raw = (lid < eff_k) ? exp((cand_l - max_l) * inv_temp) : 0.0f;
  const float w = (lid < eff_k && (lid == 0u || !(min_p > 0.0f) || w_raw >= min_p)) ? w_raw : 0.0f;

  // Inclusive prefix sum across 256 threads
  const float sg_incl = sub_group_scan_inclusive_add(w);
  if (sglid == 15u) {
    sm_f[sgid] = sg_incl;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  if (sgid == 0u) {
    const float s = sm_f[sglid];
    const float se = sub_group_scan_exclusive_add(s);
    sm_f[sglid] = se;
    if (sglid == 15u) {
      sm_f[16] = se + s;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  const float incl_sum = sm_f[sgid] + sg_incl;
  const float sum_top = sm_f[16];
  s_pfx[lid] = incl_sum;
  barrier(CLK_LOCAL_MEM_FENCE);

  if (!(sum_top > 0.0f) || ((as_uint(sum_top) & 0x7F800000u) == 0x7F800000u)) {
    if (lid == 0u) {
      radix_state[ST_NEED_GUMBEL] = 0u;
      out_token_dev[0] = top0_id;
      if (out_active_probs_u32 != 0) {
        out_active_probs_u32[0] = 1u;
        out_active_probs_u32[1] = total_valid;
        out_active_probs_u32[2] = 0u;
        out_active_probs_u32[3] = 0u;
        out_active_probs_u32[4] = as_uint(1.0f);
        out_active_probs_u32[5] = (vocab_map != 0) ? vocab_map[top0_id] : top0_id;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    return;
  }

  float denom = sum_top;
  if (use_z_all != 0u) {
    const float z_all = as_float(topk_out_u32[2u]) + as_float(topk_out_u32[3u]);
    const uint z_ok =
        (z_all > 0.0f && ((as_uint(z_all) & 0x7F800000u) != 0x7F800000u)) ? 1u : 0u;
    const float last_l = as_float(topk_out_u32[4u + ((actual_k - 1u) << 1)]);
    const float last_w = exp((last_l - max_l) * inv_temp);
    const uint minp_fit = (min_p > 0.0f && last_w < min_p) ? 1u : 0u;
    const uint all_fit = ((actual_k == total_valid || minp_fit != 0u) &&
                          (req_top_k == 0u || req_top_k >= actual_k))
                             ? 1u
                             : 0u;
    const uint nuc_fit =
        (req_top_k == 0u && !(min_p > 0.0f) && top_p > 0.0f && top_p < 1.0f &&
         z_ok != 0u && sum_top >= top_p * z_all)
            ? 1u
            : 0u;
    if (all_fit != 0u) {
      denom = sum_top;
    } else if (nuc_fit != 0u) {
      denom = z_all;
    } else {
      if (lid == 0u) {
        radix_state[ST_NEED_GUMBEL] = 1u;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      return;
    }
  }

  // Nucleus top_p prefix cutoff (retaining >= 1 token)
  uint active = eff_k;
  if (top_p > 0.0f && top_p < 1.0f) {
    const float thresh = top_p * denom;
    const uint hit_idx = (lid < eff_k && incl_sum >= thresh) ? lid : 0xFFFFFFFFu;
    const uint sg_min = sub_group_reduce_min(hit_idx);
    if (sglid == 0u) {
      sm_u[sgid] = sg_min;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sgid == 0u) {
      const uint wg_min = sub_group_reduce_min(sm_u[sglid]);
      if (sglid == 0u) {
        sm_u[0] = (wg_min < eff_k) ? (wg_min + 1u) : eff_k;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    active = sm_u[0];
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  const float active_sum = s_pfx[active - 1u];
  const uint4 rnd = philox4x32_10((uint2)(seed_lo, seed_hi), (uint4)(seq_pos, subseq, 0u, 0u));
  const float r_draw = philox_uniform_01(rnd.x) * active_sum;

  const uint pick_idx = (lid < active && incl_sum >= r_draw) ? lid : 0xFFFFFFFFu;
  const uint sg_pick = sub_group_reduce_min(pick_idx);
  if (sglid == 0u) {
    sm_u[sgid] = sg_pick;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (sgid == 0u) {
    const uint wg_pick = sub_group_reduce_min(sm_u[sglid]);
    if (sglid == 0u) {
      const uint slot = (wg_pick < active) ? wg_pick : (active - 1u);
      radix_state[ST_NEED_GUMBEL] = 0u;
      out_token_dev[0] = topk_out_u32[4u + (slot << 1) + 1u];
      if (out_active_probs_u32 != 0) {
        out_active_probs_u32[0] = active;
        out_active_probs_u32[1] = total_valid;
        out_active_probs_u32[2] = 0u;
        out_active_probs_u32[3] = 0u;
      }
    }
  }
  if (out_active_probs_u32 != 0 && lid < active) {
    const float p_norm = w / active_sum;
    const uint mapped_id = (vocab_map != 0) ? vocab_map[cand_id] : cand_id;
    out_active_probs_u32[4u + (lid << 1) + 0u] = as_uint(p_norm);
    out_active_probs_u32[4u + (lid << 1) + 1u] = mapped_id;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}

// ----------------------------------------------------------------------------
// 12. Ticket 42: Full-Vocab Gumbel-Max Stage 1 (G <= 128, local = 256, SG = 16)
//     Early-exits in < 1 us whenever `radix_state[ST_NEED_GUMBEL] == 0`.
// ----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void token_select_gumbel_stage1(
    __global const float* restrict logits,
    uint vocab_size,
    __global const uint* restrict vocab_map,
    __global const uint* restrict topk_out_u32,
    __global const uint* restrict radix_state,
    uint inv_temp_bits,
    uint seed_lo,
    uint seed_hi,
    uint seq_pos,
    uint subseq,
    __global float* restrict part_val,
    __global uint* restrict part_id,
    __global uint* restrict part_valid) {
  if (radix_state[ST_NEED_GUMBEL] == 0u) return;

  const uint lid = get_local_id(0);
  const uint wg = get_group_id(0);
  const uint ng = get_num_groups(0);
  const uint gid = wg * 256u + lid;
  const uint stride = ng * 256u;

  const float max_l = as_float(topk_out_u32[4u]);
  const float inv_temp = as_float(inv_temp_bits);
  const uint2 key = (uint2)(seed_lo, seed_hi);

  float best_v = 0.0f;
  uint best_id = 0xFFFFFFFFu;
  uint best_f = 0u;

  for (uint idx = gid; idx < vocab_size; idx += stride) {
    if (!is_unmasked_idx(vocab_map, idx)) continue;
    const float v = logits[idx];
    if (!is_valid_sampled_f32(v)) continue;
    const uint4 rnd = philox4x32_10(key, (uint4)(seq_pos, subseq, idx, 1u));
    const float u = philox_uniform_01(rnd.x);
    const float score = (v - max_l) * inv_temp - log(-log(u));
    if (cand_is_better(score, idx, 1u, best_v, best_id, best_f)) {
      best_v = score;
      best_id = idx;
      best_f = 1u;
    }
  }

  #pragma unroll
  for (uint off = 8u; off >= 1u; off >>= 1u) {
    const float ov = intel_sub_group_shuffle_xor(best_v, off);
    const uint oi = intel_sub_group_shuffle_xor(best_id, off);
    const uint of = intel_sub_group_shuffle_xor(best_f, off);
    if (cand_is_better(ov, oi, of, best_v, best_id, best_f)) {
      best_v = ov; best_id = oi; best_f = of;
    }
  }

  __local float sm_v[16];
  __local uint sm_i[16];
  __local uint sm_f[16];

  const uint sgid = get_sub_group_id();
  const uint sglid = get_sub_group_local_id();
  if (sglid == 0u) {
    sm_v[sgid] = best_v;
    sm_i[sgid] = best_id;
    sm_f[sgid] = best_f;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  if (sgid == 0u) {
    float v = sm_v[sglid];
    uint id = sm_i[sglid];
    uint f = sm_f[sglid];
    #pragma unroll
    for (uint off = 8u; off >= 1u; off >>= 1u) {
      const float ov = intel_sub_group_shuffle_xor(v, off);
      const uint oi = intel_sub_group_shuffle_xor(id, off);
      const uint of = intel_sub_group_shuffle_xor(f, off);
      if (cand_is_better(ov, oi, of, v, id, f)) {
        v = ov; id = oi; f = of;
      }
    }
    if (sglid == 0u) {
      part_val[wg] = v;
      part_id[wg] = id;
      part_valid[wg] = f;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}

// ----------------------------------------------------------------------------
// 13. Ticket 42: Full-Vocab Gumbel-Max Stage 2 (G = 1, local = 128, SG = 16)
// ----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void token_select_gumbel_stage2(
    __global const uint* restrict radix_state,
    __global const float* restrict part_val,
    __global const uint* restrict part_id,
    __global const uint* restrict part_valid,
    uint num_groups,
    __global uint* restrict out_token_dev) {
  if (radix_state[ST_NEED_GUMBEL] == 0u) return;

  const uint lid = get_local_id(0);
  float best_v = 0.0f;
  uint best_id = 0xFFFFFFFFu;
  uint best_f = 0u;

  if (lid < num_groups) {
    best_v = part_val[lid];
    best_id = part_id[lid];
    best_f = part_valid[lid];
  }

  #pragma unroll
  for (uint off = 8u; off >= 1u; off >>= 1u) {
    const float ov = intel_sub_group_shuffle_xor(best_v, off);
    const uint oi = intel_sub_group_shuffle_xor(best_id, off);
    const uint of = intel_sub_group_shuffle_xor(best_f, off);
    if (cand_is_better(ov, oi, of, best_v, best_id, best_f)) {
      best_v = ov; best_id = oi; best_f = of;
    }
  }

  __local float sm_v[8];
  __local uint sm_i[8];
  __local uint sm_f[8];

  const uint sgid = get_sub_group_id();
  const uint sglid = get_sub_group_local_id();
  if (sglid == 0u) {
    sm_v[sgid] = best_v;
    sm_i[sgid] = best_id;
    sm_f[sgid] = best_f;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  if (sgid == 0u) {
    float v = (sglid < 8u) ? sm_v[sglid] : 0.0f;
    uint id = (sglid < 8u) ? sm_i[sglid] : 0xFFFFFFFFu;
    uint f = (sglid < 8u) ? sm_f[sglid] : 0u;
    #pragma unroll
    for (uint off = 8u; off >= 1u; off >>= 1u) {
      const float ov = intel_sub_group_shuffle_xor(v, off);
      const uint oi = intel_sub_group_shuffle_xor(id, off);
      const uint of = intel_sub_group_shuffle_xor(f, off);
      if (cand_is_better(ov, oi, of, v, id, f)) {
        v = ov; id = oi; f = of;
      }
    }
    if (sglid == 0u && f != 0u) {
      out_token_dev[0] = id;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}

// ----------------------------------------------------------------------------
// 14. Ticket 42: SG=8 On-GPU Dynamic W8_XE/Q8_0_XE -> Symmetric g32 W4_XE Row Updater
//     Reads source `lm_head` row `src_tok` directly in USM_Device, quantizes each 32-col
//     block (`d16 = half(smax / -8.0f)`, `qi = clamp(round(v / d) + 8, 0, 15)` matching
//     `cpu::requant_w8_xe_rows_to_w4_xe`), writes Plane 1 & Plane 2 at `dst_row` with
//     fixed `dst_rows = 41,312` (`p2_offset` invariant), and updates `draft_vocab_map[dst_row]`.
// ----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void token_select_update_dynamic_w4_rows(
    __global const uint* restrict src_w8_p1,
    __global const ushort* restrict src_w8_p2,
    uint src_rows,
    uint cols,
    uint src_gs,
    __global uint* restrict dst_w4_p1,
    __global ushort* restrict dst_w4_p2,
    __global uint* restrict draft_vocab_map,
    uint dst_rows,
    __global const uint2* restrict updates,
    uint num_updates) {
  const uint upd_idx = get_group_id(0);
  if (upd_idx >= num_updates) return;
  const uint lid = get_local_id(0);
  const uint2 upd = updates[upd_idx];
  const uint dst_row = upd.x;
  const uint src_tok = upd.y;

  if (dst_row >= dst_rows) return;
  if (lid == 0u) {
    draft_vocab_map[dst_row] = (src_tok < src_rows) ? src_tok : 0xFFFFFFFFu;
  }
  if (src_tok >= src_rows) return;

  const uint kb_cnt = cols >> 5;
  const uint num_kg8 = cols / src_gs;
  const uint gs8_blocks = src_gs >> 5;
  const uint snb = src_tok >> 3;
  const uint slane = src_tok & 7u;
  const uint dnb = dst_row >> 3;
  const uint dlane = dst_row & 7u;

  for (uint kb = lid; kb < kb_cnt; kb += 64u) {
    const uint kg8 = kb / gs8_blocks;
    const ushort d8_bits = src_w8_p2[((ulong)snb * (ulong)num_kg8 + (ulong)kg8) * 8ul + (ulong)slane];
    const float d8 = vload_half(0u, (__private const half*)&d8_bits);
    const ulong src_base = ((ulong)snb * (ulong)kb_cnt + (ulong)kb) * 64ul + (ulong)slane;

    uint w8[8];
    float smax = 0.0f;
    #pragma unroll
    for (uint u = 0u; u < 8u; ++u) {
      const uint w = src_w8_p1[src_base + (ulong)u * 8ul];
      w8[u] = w;
      const char4 q4 = as_char4(w);
      const float v0 = d8 * (float)q4.x;
      const float v1 = d8 * (float)q4.y;
      const float v2 = d8 * (float)q4.z;
      const float v3 = d8 * (float)q4.w;
      if (fabs(v0) > fabs(smax)) smax = v0;
      if (fabs(v1) > fabs(smax)) smax = v1;
      if (fabs(v2) > fabs(smax)) smax = v2;
      if (fabs(v3) > fabs(smax)) smax = v3;
    }

    ushort d4_bits = 0u;
    vstore_half_rte(smax * -0.125f, 0u, (__private half*)&d4_bits);
    const float d4 = vload_half(0u, (__private const half*)&d4_bits);
    const float inv_d4 = (d4 != 0.0f) ? (1.0f / d4) : 0.0f;
    const ulong dst_base = ((ulong)dnb * (ulong)kb_cnt + (ulong)kb) * 32ul + (ulong)dlane;

    #pragma unroll
    for (uint u4 = 0u; u4 < 4u; ++u4) {
      const char4 qa = as_char4(w8[(u4 << 1) + 0u]);
      const char4 qb = as_char4(w8[(u4 << 1) + 1u]);
      const float scale = d8 * inv_d4;
      const uint n0 = (uint)clamp((int)round((float)qa.x * scale) + 8, 0, 15);
      const uint n1 = (uint)clamp((int)round((float)qa.y * scale) + 8, 0, 15);
      const uint n2 = (uint)clamp((int)round((float)qa.z * scale) + 8, 0, 15);
      const uint n3 = (uint)clamp((int)round((float)qa.w * scale) + 8, 0, 15);
      const uint n4 = (uint)clamp((int)round((float)qb.x * scale) + 8, 0, 15);
      const uint n5 = (uint)clamp((int)round((float)qb.y * scale) + 8, 0, 15);
      const uint n6 = (uint)clamp((int)round((float)qb.z * scale) + 8, 0, 15);
      const uint n7 = (uint)clamp((int)round((float)qb.w * scale) + 8, 0, 15);
      const uint packed = n0 | (n1 << 4u) | (n2 << 8u) | (n3 << 12u) |
                          (n4 << 16u) | (n5 << 20u) | (n6 << 24u) | (n7 << 28u);
      dst_w4_p1[dst_base + (ulong)u4 * 8ul] = packed;
    }
    dst_w4_p2[((ulong)dnb * (ulong)kb_cnt + (ulong)kb) * 8ul + (ulong)dlane] = d4_bits;
  }
}


// BEGIN_T48_TOKEN_SELECT_PIVOT
// ============================================================================
// 15. Ticket 48: FlashInfer Sorting-Free GPU Dual-Pivot Rejection Sampling
//     Handles wide-vocab `top_p` and `min_p` (`top_k == 0`, top-256 insufficient)
//     with strict total-order `(w, -idx)` tie handling (exact `TV == 0.0` even
//     on uniform/tied logit plateaus!) and 4 bytes D2H (`0 B` full-logit download).
// ============================================================================
#define PS_DONE         0u
#define PS_LOW_W_BITS   1u
#define PS_HIGH_W_BITS  2u
#define PS_Z_MINP_BITS  3u
#define PS_CAND_ID      4u
#define PS_CAND_W_BITS  5u
#define PS_PIVOT2_BITS  6u
#define PS_LOW_ID       7u

__kernel void token_select_pivot_init_kernel(
    __global const uint* restrict radix_state,
    __global uint* restrict pivot_state,
    __global const uint* restrict topk_out_u32,
    uint min_p_bits) {
  if (get_global_id(0) != 0u) return;
  if (radix_state[ST_NEED_GUMBEL] == 0u) {
    pivot_state[PS_DONE] = 1u;
    return;
  }
  const float min_p = as_float(min_p_bits);
  const float low_init = (min_p > 0.0f) ? min_p : 0.0f;
  const float z_all = as_float(topk_out_u32[2u]) + as_float(topk_out_u32[3u]);
  pivot_state[PS_DONE] = 0u;
  pivot_state[PS_LOW_W_BITS] = as_uint(low_init);
  pivot_state[PS_HIGH_W_BITS] = as_uint(1.0f);
  pivot_state[PS_Z_MINP_BITS] = (min_p > 0.0f) ? as_uint(0.0f) : as_uint(z_all);
  pivot_state[PS_CAND_ID] = topk_out_u32[5u];
  pivot_state[PS_CAND_W_BITS] = as_uint(1.0f);
  pivot_state[PS_PIVOT2_BITS] = as_uint(1.0f);
  pivot_state[PS_LOW_ID] = 0xFFFFFFFFu;
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void token_select_pivot_draw_stage1(
    __global const float* restrict logits,
    uint vocab_size,
    __global const uint* restrict vocab_map,
    __global const uint* restrict topk_out_u32,
    __global const uint* restrict pivot_state,
    uint inv_temp_bits,
    uint min_p_bits,
    uint seed_lo,
    uint seed_hi,
    uint seq_pos,
    uint subseq,
    uint round_idx,
    __global float* restrict part_val,
    __global uint* restrict part_id,
    __global uint* restrict part_valid,
    __global float* restrict pivot_part_sums) {
  if (pivot_state[PS_DONE] != 0u) return;

  const uint lid = get_local_id(0);
  const uint wg = get_group_id(0);
  const uint ng = get_num_groups(0);
  const uint gid = wg * 256u + lid;
  const uint stride = ng * 256u;

  const float max_l = as_float(topk_out_u32[4u]);
  const uint top0_id = topk_out_u32[5u];
  const float inv_temp = as_float(inv_temp_bits);
  const float min_p = as_float(min_p_bits);
  const float low_w = as_float(pivot_state[PS_LOW_W_BITS]);
  const uint low_id = pivot_state[PS_LOW_ID];
  const uint2 key = (uint2)(seed_lo, seed_hi);
  const uint compute_z_minp = (round_idx == 0u && min_p > 0.0f) ? 1u : 0u;

  float best_v = 0.0f;
  uint best_id = 0xFFFFFFFFu;
  uint best_f = 0u;
  float z_sum = 0.0f;

  for (uint idx = gid; idx < vocab_size; idx += stride) {
    if (!is_unmasked_idx(vocab_map, idx)) continue;
    const float v = logits[idx];
    if (!is_valid_sampled_f32(v)) continue;
    const float w = exp((v - max_l) * inv_temp);
    const uint pass_minp = (idx == top0_id || !(min_p > 0.0f) || w >= min_p) ? 1u : 0u;
    if (compute_z_minp != 0u && pass_minp != 0u) {
      z_sum += w;
    }
    const uint in_order = (w > low_w || (w == low_w && idx < low_id)) ? 1u : 0u;
    const uint eligible =
        (round_idx == 0u) ? ((pass_minp != 0u && w > 0.0f) ? 1u : 0u)
                          : ((pass_minp != 0u && in_order != 0u && w > 0.0f) ? 1u : 0u);
    if (eligible == 0u) continue;
    const uint4 rnd = philox4x32_10(key, (uint4)(seq_pos, subseq, idx, 1u + round_idx));
    const float u = philox_uniform_01(rnd.x);
    const float score = (v - max_l) * inv_temp - log(-log(u));
    if (cand_is_better(score, idx, 1u, best_v, best_id, best_f)) {
      best_v = score;
      best_id = idx;
      best_f = 1u;
    }
  }

  #pragma unroll
  for (uint off = 8u; off >= 1u; off >>= 1u) {
    const float ov = intel_sub_group_shuffle_xor(best_v, off);
    const uint oi = intel_sub_group_shuffle_xor(best_id, off);
    const uint of = intel_sub_group_shuffle_xor(best_f, off);
    if (cand_is_better(ov, oi, of, best_v, best_id, best_f)) {
      best_v = ov; best_id = oi; best_f = of;
    }
  }
  const float sg_z = sub_group_reduce_add(z_sum);

  __local float sm_v[16];
  __local uint sm_i[16];
  __local uint sm_f[16];
  __local float sm_z[16];

  const uint sgid = get_sub_group_id();
  const uint sglid = get_sub_group_local_id();
  if (sglid == 0u) {
    sm_v[sgid] = best_v;
    sm_i[sgid] = best_id;
    sm_f[sgid] = best_f;
    sm_z[sgid] = sg_z;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  if (sgid == 0u) {
    float v = sm_v[sglid];
    uint id = sm_i[sglid];
    uint f = sm_f[sglid];
    #pragma unroll
    for (uint off = 8u; off >= 1u; off >>= 1u) {
      const float ov = intel_sub_group_shuffle_xor(v, off);
      const uint oi = intel_sub_group_shuffle_xor(id, off);
      const uint of = intel_sub_group_shuffle_xor(f, off);
      if (cand_is_better(ov, oi, of, v, id, f)) {
        v = ov; id = oi; f = of;
      }
    }
    const float wg_z = sub_group_reduce_add(sm_z[sglid]);
    if (sglid == 0u) {
      part_val[wg] = v;
      part_id[wg] = id;
      part_valid[wg] = f;
      if (compute_z_minp != 0u) {
        pivot_part_sums[wg * 4u + 0u] = wg_z;
      }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void token_select_pivot_draw_stage2(
    __global const float* restrict logits,
    __global const uint* restrict topk_out_u32,
    __global uint* restrict pivot_state,
    uint inv_temp_bits,
    uint top_p_bits,
    uint min_p_bits,
    uint round_idx,
    __global const float* restrict part_val,
    __global const uint* restrict part_id,
    __global const uint* restrict part_valid,
    __global const float* restrict pivot_part_sums,
    uint num_groups,
    __global uint* restrict out_token_dev) {
  if (pivot_state[PS_DONE] != 0u) return;

  const uint lid = get_local_id(0);
  const float max_l = as_float(topk_out_u32[4u]);
  const uint top0_id = topk_out_u32[5u];
  const float inv_temp = as_float(inv_temp_bits);
  const float top_p = as_float(top_p_bits);
  const float min_p = as_float(min_p_bits);
  const uint compute_z_minp = (round_idx == 0u && min_p > 0.0f) ? 1u : 0u;

  float best_v = 0.0f;
  uint best_id = 0xFFFFFFFFu;
  uint best_f = 0u;
  float z_part = 0.0f;
  if (lid < num_groups) {
    best_v = part_val[lid];
    best_id = part_id[lid];
    best_f = part_valid[lid];
    if (compute_z_minp != 0u) z_part = pivot_part_sums[lid * 4u + 0u];
  }

  #pragma unroll
  for (uint off = 8u; off >= 1u; off >>= 1u) {
    const float ov = intel_sub_group_shuffle_xor(best_v, off);
    const uint oi = intel_sub_group_shuffle_xor(best_id, off);
    const uint of = intel_sub_group_shuffle_xor(best_f, off);
    if (cand_is_better(ov, oi, of, best_v, best_id, best_f)) {
      best_v = ov; best_id = oi; best_f = of;
    }
  }
  const float sg_z = sub_group_reduce_add(z_part);

  __local float sm_v[8];
  __local uint sm_i[8];
  __local uint sm_f[8];
  __local float sm_z[8];

  const uint sgid = get_sub_group_id();
  const uint sglid = get_sub_group_local_id();
  if (sglid == 0u) {
    sm_v[sgid] = best_v;
    sm_i[sgid] = best_id;
    sm_f[sgid] = best_f;
    sm_z[sgid] = sg_z;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  if (sgid == 0u) {
    float v = (sglid < 8u) ? sm_v[sglid] : 0.0f;
    uint id = (sglid < 8u) ? sm_i[sglid] : 0xFFFFFFFFu;
    uint f = (sglid < 8u) ? sm_f[sglid] : 0u;
    #pragma unroll
    for (uint off = 4u; off >= 1u; off >>= 1u) {
      const float ov = intel_sub_group_shuffle_xor(v, off);
      const uint oi = intel_sub_group_shuffle_xor(id, off);
      const uint of = intel_sub_group_shuffle_xor(f, off);
      if (cand_is_better(ov, oi, of, v, id, f)) {
        v = ov; id = oi; f = of;
      }
    }
    const float z_tot = sub_group_reduce_add((sglid < 8u) ? sm_z[sglid] : 0.0f);
    if (sglid == 0u) {
      if (compute_z_minp != 0u) {
        pivot_state[PS_Z_MINP_BITS] = as_uint(z_tot);
      }
      const uint cand = (f != 0u) ? id : top0_id;
      const float cand_w = exp((logits[cand] - max_l) * inv_temp);
      const float high_w = as_float(pivot_state[PS_HIGH_W_BITS]);
      const float pivot_2 = 0.5f * (cand_w + high_w);
      pivot_state[PS_CAND_ID] = cand;
      pivot_state[PS_CAND_W_BITS] = as_uint(cand_w);
      pivot_state[PS_PIVOT2_BITS] = as_uint(pivot_2);
      if (f == 0u || !(top_p > 0.0f && top_p < 1.0f)) {
        out_token_dev[0] = cand;
        pivot_state[PS_DONE] = 1u;
      }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void token_select_pivot_check_stage1(
    __global const float* restrict logits,
    uint vocab_size,
    __global const uint* restrict vocab_map,
    __global const uint* restrict topk_out_u32,
    __global const uint* restrict pivot_state,
    uint inv_temp_bits,
    uint min_p_bits,
    __global float* restrict pivot_part_sums) {
  if (pivot_state[PS_DONE] != 0u) return;

  const uint lid = get_local_id(0);
  const uint wg = get_group_id(0);
  const uint ng = get_num_groups(0);
  const uint gid = wg * 256u + lid;
  const uint stride = ng * 256u;

  const float max_l = as_float(topk_out_u32[4u]);
  const uint top0_id = topk_out_u32[5u];
  const float inv_temp = as_float(inv_temp_bits);
  const float min_p = as_float(min_p_bits);
  const uint cand_id = pivot_state[PS_CAND_ID];
  const float p1 = as_float(pivot_state[PS_CAND_W_BITS]);
  const float p2 = as_float(pivot_state[PS_PIVOT2_BITS]);

  float s_ahead_p1 = 0.0f;
  float s_strict_p1 = 0.0f;
  float s_strict_p2 = 0.0f;

  for (uint idx = gid; idx < vocab_size; idx += stride) {
    if (!is_unmasked_idx(vocab_map, idx)) continue;
    const float v = logits[idx];
    if (!is_valid_sampled_f32(v)) continue;
    const float w = exp((v - max_l) * inv_temp);
    if (idx != top0_id && min_p > 0.0f && w < min_p) continue;
    if (w > p1) {
      s_strict_p1 += w;
      s_ahead_p1 += w;
    } else if (w == p1 && idx < cand_id) {
      s_ahead_p1 += w;
    }
    if (w > p2) {
      s_strict_p2 += w;
    }
  }

  const float sg_a1 = sub_group_reduce_add(s_ahead_p1);
  const float sg_s1 = sub_group_reduce_add(s_strict_p1);
  const float sg_s2 = sub_group_reduce_add(s_strict_p2);

  __local float sm_a1[16];
  __local float sm_s1[16];
  __local float sm_s2[16];
  const uint sgid = get_sub_group_id();
  const uint sglid = get_sub_group_local_id();
  if (sglid == 0u) {
    sm_a1[sgid] = sg_a1;
    sm_s1[sgid] = sg_s1;
    sm_s2[sgid] = sg_s2;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  if (sgid == 0u) {
    const float wg_a1 = sub_group_reduce_add(sm_a1[sglid]);
    const float wg_s1 = sub_group_reduce_add(sm_s1[sglid]);
    const float wg_s2 = sub_group_reduce_add(sm_s2[sglid]);
    if (sglid == 0u) {
      pivot_part_sums[wg * 4u + 0u] = wg_a1;
      pivot_part_sums[wg * 4u + 1u] = wg_s1;
      pivot_part_sums[wg * 4u + 2u] = wg_s2;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void token_select_pivot_check_stage2(
    __global const uint* restrict topk_out_u32,
    __global uint* restrict pivot_state,
    uint top_p_bits,
    __global const float* restrict pivot_part_sums,
    uint num_groups,
    uint is_last_round,
    __global uint* restrict out_token_dev) {
  if (pivot_state[PS_DONE] != 0u) return;

  const uint lid = get_local_id(0);
  const float a1_part = (lid < num_groups) ? pivot_part_sums[lid * 4u + 0u] : 0.0f;
  const float s1_part = (lid < num_groups) ? pivot_part_sums[lid * 4u + 1u] : 0.0f;
  const float s2_part = (lid < num_groups) ? pivot_part_sums[lid * 4u + 2u] : 0.0f;

  const float sg_a1 = sub_group_reduce_add(a1_part);
  const float sg_s1 = sub_group_reduce_add(s1_part);
  const float sg_s2 = sub_group_reduce_add(s2_part);

  __local float sm_a1[8];
  __local float sm_s1[8];
  __local float sm_s2[8];
  const uint sgid = get_sub_group_id();
  const uint sglid = get_sub_group_local_id();
  if (sglid == 0u) {
    sm_a1[sgid] = sg_a1;
    sm_s1[sgid] = sg_s1;
    sm_s2[sgid] = sg_s2;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  if (sgid == 0u) {
    const float mass_ahead_p1 = sub_group_reduce_add((sglid < 8u) ? sm_a1[sglid] : 0.0f);
    const float mass_strict_p1 = sub_group_reduce_add((sglid < 8u) ? sm_s1[sglid] : 0.0f);
    const float mass_strict_p2 = sub_group_reduce_add((sglid < 8u) ? sm_s2[sglid] : 0.0f);
    if (sglid == 0u) {
      const float top_p = as_float(top_p_bits);
      const float z_minp = as_float(pivot_state[PS_Z_MINP_BITS]);
      const float thresh = top_p * z_minp;
      const uint cand_id = pivot_state[PS_CAND_ID];
      const float p1 = as_float(pivot_state[PS_CAND_W_BITS]);
      const float p2 = as_float(pivot_state[PS_PIVOT2_BITS]);

      if (mass_ahead_p1 < thresh) {
        out_token_dev[0] = cand_id;
        pivot_state[PS_DONE] = 1u;
      } else if (is_last_round != 0u) {
        out_token_dev[0] = topk_out_u32[5u];
        pivot_state[PS_DONE] = 1u;
      } else if (mass_strict_p2 >= thresh) {
        pivot_state[PS_LOW_W_BITS] = as_uint(p2);
        pivot_state[PS_LOW_ID] = 0u;
      } else if (mass_strict_p1 >= thresh) {
        pivot_state[PS_LOW_W_BITS] = as_uint(p1);
        pivot_state[PS_LOW_ID] = 0u;
        pivot_state[PS_HIGH_W_BITS] = as_uint(p2);
      } else {
        // Cutoff lies inside tied plateau w == p1: keep {w > p1} U {w == p1 && idx < cand_id}!
        pivot_state[PS_LOW_W_BITS] = as_uint(p1);
        pivot_state[PS_LOW_ID] = cand_id;
        pivot_state[PS_HIGH_W_BITS] = as_uint(p1);
      }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}
// END_T48_TOKEN_SELECT_PIVOT
