// v3.0 W2-3 Slice 1: Level Zero / OpenCL C 3.0 Batch 512-State Tail-Biting Viterbi Encoder
// for Arc Pro 140T (`arl-h`, SG=8).
//
// Encodes rows in parallel (1 work-group of 256 threads = 32 SG=8 subgroups per output row),
// supporting all 4 XT codes (`XT2.5`, `XT3.0`, `XT4.0`, `XT5.0`), mixed-rate column splits
// (`XT4.5`, `XT2.75`, etc.), inter-ring Block-LDLQ error feedback (`E[:, :k0] @ B[:k0, sl]`),
// and per-survivor intra-ring feedback (`XtPspMode::Auto`/`All`/`None`).
//
// Strictly 0 private arrays (`private_size == 0`), outermost-scope `__local` SLM only (`44.6 KiB`),
// 0 GRF spills (`128` GRFs), and bit-identical IEEE-754 RNE FP16 row-scale rounding to CPU.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

#include "arcjet/xt_tables.h"

#ifdef __OPENCL_C_VERSION__
#pragma OPENCL FP_CONTRACT OFF
#define XTV_NOSPILL __attribute__((annotate("igc-do-not-spill")))
#else
#define XTV_NOSPILL
#endif

#define XTV_SG8 __attribute__((intel_reqd_sub_group_size(8)))
#define XTV_ISFINITE(F) ((as_uint((float)(F)) & 0x7F800000u) != 0x7F800000u)
#define XTV_INF         (as_float(0x7F800000u))
#define XTV_FLT_MAX     (as_float(0x7F7FFFFFu))

inline ushort xtv_f32_to_f16_rne(float f) {
  const uint x = as_uint(f);
  const uint sign = (x >> 16) & 0x8000u;
  const uint abs_x = x & 0x7FFFFFFFu;
  if (abs_x >= 0x7F800000u) {
    return (ushort)(sign | ((abs_x > 0x7F800000u) ? 0x7E00u : 0x7C00u));
  }
  if (abs_x < 0x33000000u) return (ushort)sign;
  const int exp = (int)((abs_x >> 23) & 0xFFu) - 127 + 15;
  if (exp > 30) return (ushort)(sign | 0x7C00u);
  const uint mant = (abs_x & 0x007FFFFFu) | 0x00800000u;
  if (exp <= 0) {
    const int shift = 14 - exp;
    if (shift > 24) return (ushort)sign;
    const uint half_bit = 1u << (uint)(shift - 1);
    const uint q = mant >> (uint)shift;
    const uint rem = mant & ((1u << (uint)shift) - 1u);
    const uint round_up = (rem > half_bit || (rem == half_bit && (q & 1u) != 0u)) ? 1u : 0u;
    return (ushort)(sign | (q + round_up));
  }
  const uint q = (mant >> 13) & 0x3FFu;
  const uint rem = mant & 0x1FFFu;
  const uint round_up = (rem > 0x1000u || (rem == 0x1000u && (q & 1u) != 0u)) ? 1u : 0u;
  uint h = ((uint)exp << 10) + q + round_up;
  if (h >= 0x7C00u) h = 0x7C00u;
  return (ushort)(sign | h);
}

inline float xtv_f16_to_f32(ushort h) {
  const uint sign = ((uint)(h & 0x8000u)) << 16;
  const uint exp = ((uint)h >> 10) & 0x1Fu;
  const uint mant = (uint)h & 0x03FFu;
  uint out = 0u;
  if (exp == 0u) {
    if (mant == 0u) {
      out = sign;
    } else {
      int e = -14;
      uint m = mant;
      while ((m & 0x0400u) == 0u) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      out = sign | ((uint)(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31u) {
    out = sign | 0x7F800000u | (mant << 13);
  } else {
    out = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  return as_float(out);
}

XTV_NOSPILL XTV_SG8 __attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xt_viterbi_encode_rows_kernel(
    __global const float* restrict src_nk,
    __global const uint* restrict trellis_order,
    __global const float* restrict d_weights,
    __global const float* restrict lam_kk,
    __global const uchar* restrict ring_use_psp,
    __global float* restrict err_scratch,
    __global float* restrict psp_scratch,
    __global const uint* restrict meta_u32,
    __global const float* restrict meta_c_unit,
    __global const ushort* restrict fwd_prev_all,
    __global const short* restrict fwd_val_all,
    __global const ushort* restrict bwd_w_all,
    __global const uint* restrict new_rules_all,
    __global uint* restrict payload_out,
    __global ushort* restrict scales_out,
    __global float* restrict dequant_out,
    __global char* restrict levels_out,
    uint row_offset,
    uint total_rows,
    uint cols,
    uint rate_a,
    uint rings_a,
    uint rate_b,
    uint rings_b,
    uint band_stride_u32,
    uint ncand,
    float scale_mult,
    uint has_ldlq,
    uint write_dequant,
    uint write_levels) {
  __local float a_curr[512];
  __local float a_next[512];
  __local float b_curr[512];
  __local float b_next[512];
  __local uchar bp[64 * 512];
  __local float w_ring[64];
  __local float y_ring[64];
  __local float d_ring[64];
  __local float fb_partials[256];
  __local ushort best_win[64];
  __local ushort cand_states[512];
  __local uchar cand_used[512];
  __local float red_f32[32];
  __local uint red_idx[32];
  __local float slm_s_row[2];  // [0] = s_row, [1] = best_closed_cost

  const uint row = row_offset + (uint)get_group_id(0);
  if (row >= total_rows) return;

  const uint lid = get_local_id(0);
  const uint sg = get_sub_group_id();
  const uint ln = get_sub_group_local_id();
  const uint nb = row >> 3;
  const uint lane = row & 7u;
  const float safe_mult = (XTV_ISFINITE(scale_mult) && scale_mult >= 0.0f) ? scale_mult : 1.0f;

  __global const float* src_row = src_nk + (ulong)row * (ulong)cols;
  __global float* err_row = err_scratch + (ulong)get_group_id(0) * (ulong)cols;
  __global float* psp_wg = psp_scratch + (ulong)get_group_id(0) * (2ul * 512ul * 64ul);

  // 1. Row RMS scale (exact IEEE-754 RNE FP16 round-before-Viterbi).
  float local_sq = 0.0f;
  __attribute__((opencl_unroll_hint(1)))
  for (uint k = lid; k < cols; k += 256u) {
    const float raw = src_row[trellis_order[k]];
    const float v = XTV_ISFINITE(raw) ? raw : 0.0f;
    local_sq = fma(v, v, local_sq);
    err_row[k] = 0.0f;
  }
  const float sg_sq = sub_group_reduce_add(local_sq);
  if (ln == 0u) red_f32[sg] = sg_sq;
  barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);

  if (lid == 0u) {
    float sum_sq = 0.0f;
    for (uint s = 0u; s < 32u; ++s) sum_sq += red_f32[s];
    const float rms = sqrt(sum_sq / (float)cols);
    const float prod = rms * safe_mult;
    const float s_clamped = XTV_ISFINITE(prod) ? clamp(prod, 0.0f, 65504.0f) : 65504.0f;
    const ushort s_f16 = xtv_f32_to_f16_rne(s_clamped);
    scales_out[row] = s_f16;
    slm_s_row[0] = xtv_f16_to_f32(s_f16);
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  const float s_row = slm_s_row[0];
  const uint total_rings = rings_a + rings_b;
  uint k0 = 0u;
  uint band_u32_off = 0u;

  __attribute__((opencl_unroll_hint(1)))
  for (uint ri = 0u; ri < total_rings; ++ri) {
    const uint rate = (ri < rings_a) ? rate_a : rate_b;
    const uint mbase = rate * 32u;
    const uint q_dw = meta_u32[mbase + 0u];
    const uint p_dw = meta_u32[mbase + 1u];
    const uint l_bits = meta_u32[mbase + 2u];
    const uint nl = meta_u32[mbase + 3u];
    const uint T = meta_u32[mbase + 4u];
    const uint edge_base = meta_u32[mbase + 5u];
    const uint rules_off = meta_u32[mbase + 6u];
    const uint rules_cnt = meta_u32[mbase + 7u];
    const float step_scale = s_row * meta_c_unit[rate];
    const uint ring_psp = (has_ldlq != 0u && ring_use_psp[ri] != 0u) ? 1u : 0u;

    if (lid < 64u) best_win[lid] = 0u;
    if (lid < T) {
      const float raw = src_row[trellis_order[k0 + lid]];
      w_ring[lid] = XTV_ISFINITE(raw) ? raw : 0.0f;
      const float dw_raw = d_weights[k0 + lid];
      d_ring[lid] = (XTV_ISFINITE(dw_raw) && dw_raw >= 0.0f) ? dw_raw : 1.0f;
    }

    // Cooperative 256-thread LDLQ inter-ring error feedback `fb[t] = sum_{p < k0} err[p] * Lam[p, k0+t]`.
    if (has_ldlq != 0u && k0 > 0u) {
      const uint t_col = lid & (T - 1u);
      const uint grp = lid / T;
      const uint n_grp = 256u / T;
      float acc_fb = 0.0f;
      __attribute__((opencl_unroll_hint(1)))
      for (uint p = grp; p < k0; p += n_grp) {
        acc_fb = fma(err_row[p], lam_kk[(ulong)p * (ulong)cols + (ulong)(k0 + t_col)], acc_fb);
      }
      fb_partials[lid] = acc_fb;
      barrier(CLK_LOCAL_MEM_FENCE);
      if (lid < T) {
        float tot_fb = 0.0f;
        for (uint g = 0u; g < n_grp; ++g) tot_fb += fb_partials[g * T + lid];
        const float yv = w_ring[lid] - tot_fb;
        y_ring[lid] = XTV_ISFINITE(yv) ? yv : w_ring[lid];
      }
    } else {
      if (lid < T) y_ring[lid] = w_ring[lid];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint s0_bits = meta_u32[mbase + 8u] & 0xFFu;
    const uint s0_cnt = 1u << s0_bits;
    for (uint s = lid; s < s0_cnt; s += 256u) {
      a_curr[s] = 0.0f;
      cand_states[s] = 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Two forward laps without traceback to warm tail-biting start metrics.
    __attribute__((opencl_unroll_hint(1)))
    for (uint lap = 0u; lap < 2u; ++lap) {
      __attribute__((opencl_unroll_hint(1)))
      for (uint step_t = 0u; step_t < T; ++step_t) {
        const uint j = step_t % p_dw;
        const uint ph_desc = meta_u32[mbase + 8u + j];
        const uint lw = (ph_desc >> 8) & 0xFFu;
        const uint so = (ph_desc >> 16) & 0xFFu;
        const uint n_next = 1u << so;
        const uint n_br = 1u << (lw - so);
        const uint off = edge_base + meta_u32[mbase + 16u + j];
        const float yt = y_ring[step_t];
        const float dt = d_ring[step_t];

        float thread_min = XTV_INF;
        for (uint sn = lid; sn < n_next; sn += 256u) {
          float best = XTV_INF;
          __attribute__((opencl_unroll_hint(1)))
          for (uint br = 0u; br < n_br; ++br) {
            const uint w = (br << so) | sn;
            const uint prev = (uint)fwd_prev_all[off + w];
            const float err = yt - step_scale * (float)fwd_val_all[off + w];
            const float step_c = dt * err * err;
            const float c = a_curr[prev] + (XTV_ISFINITE(step_c) ? step_c : XTV_FLT_MAX);
            if (br == 0u || c < best) best = c;
          }
          if (!XTV_ISFINITE(best)) best = XTV_FLT_MAX;
          a_next[sn] = best;
          if (best < thread_min) thread_min = best;
        }
        const float sg_min = sub_group_reduce_min(thread_min);
        if (ln == 0u) red_f32[sg] = sg_min;
        barrier(CLK_LOCAL_MEM_FENCE);
        float min_m = red_f32[0];
        for (uint s = 1u; s < 32u; ++s) min_m = fmin(min_m, red_f32[s]);
        const float shift = XTV_ISFINITE(min_m) ? min_m : 0.0f;
        for (uint sn = lid; sn < n_next; sn += 256u) {
          const float d = a_next[sn] - shift;
          a_curr[sn] = XTV_ISFINITE(d) ? d : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
      }
    }

    // One backward cost-to-go lap.
    const uint last_so = (meta_u32[mbase + 8u + (p_dw - 1u)] >> 16) & 0xFFu;
    const uint end_states = 1u << last_so;
    for (uint s = lid; s < end_states; s += 256u) b_curr[s] = 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);

    __attribute__((opencl_unroll_hint(1)))
    for (int step_i = (int)T - 1; step_i >= 0; --step_i) {
      const uint step_t = (uint)step_i;
      const uint j = step_t % p_dw;
      const uint ph_desc = meta_u32[mbase + 8u + j];
      const uint sin_b = ph_desc & 0xFFu;
      const uint lw = (ph_desc >> 8) & 0xFFu;
      const uint so = (ph_desc >> 16) & 0xFFu;
      const uint n_in = 1u << sin_b;
      const uint deg = 1u << (lw - sin_b);
      const uint sn_mask = (1u << so) - 1u;
      const uint off = edge_base + meta_u32[mbase + 16u + j];
      const float yt = y_ring[step_t];
      const float dt = d_ring[step_t];

      float thread_min = XTV_INF;
      for (uint st = lid; st < n_in; st += 256u) {
        float best = XTV_INF;
        const uint ebase = off + st * deg;
        __attribute__((opencl_unroll_hint(1)))
        for (uint d = 0u; d < deg; ++d) {
          const uint w = (uint)bwd_w_all[ebase + d];
          const uint sn = w & sn_mask;
          const float err = yt - step_scale * (float)fwd_val_all[off + w];
          const float step_c = dt * err * err;
          const float c = b_curr[sn] + (XTV_ISFINITE(step_c) ? step_c : XTV_FLT_MAX);
          if (d == 0u || c < best) best = c;
        }
        if (!XTV_ISFINITE(best)) best = XTV_FLT_MAX;
        b_next[st] = best;
        if (best < thread_min) thread_min = best;
      }
      const float sg_min = sub_group_reduce_min(thread_min);
      if (ln == 0u) red_f32[sg] = sg_min;
      barrier(CLK_LOCAL_MEM_FENCE);
      float min_m = red_f32[0];
      for (uint s = 1u; s < 32u; ++s) min_m = fmin(min_m, red_f32[s]);
      const float shift = XTV_ISFINITE(min_m) ? min_m : 0.0f;
      for (uint st = lid; st < n_in; st += 256u) {
        const float d = b_next[st] - shift;
        b_curr[st] = XTV_ISFINITE(d) ? d : 0.0f;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Rank start states and select top `k_cand` deterministically (tie-break: low idx).
    for (uint s = lid; s < s0_cnt; s += 256u) {
      const float sum_v = a_curr[s] + b_curr[s];
      a_curr[s] = XTV_ISFINITE(sum_v) ? sum_v : XTV_FLT_MAX;
      cand_used[s] = 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint k_cand = min(max(ncand, 1u), s0_cnt);
    __attribute__((opencl_unroll_hint(1)))
    for (uint c = 0u; c < k_cand; ++c) {
      float my_val = XTV_INF;
      uint my_idx = 0xFFFFu;
      for (uint s = lid; s < s0_cnt; s += 256u) {
        if (cand_used[s] == 0u) {
          const float v = a_curr[s];
          if (my_idx == 0xFFFFu || v < my_val || (v == my_val && s < my_idx)) {
            my_val = v;
            my_idx = s;
          }
        }
      }
      // Two-stage deterministic SLM argmin (avoids any shuffle_xor hazards on IGC 2.43).
      const float sg_min = sub_group_reduce_min(my_val);
      const uint match_idx = (my_idx != 0xFFFFu && my_val == sg_min) ? my_idx : 0xFFFFu;
      const uint sg_idx = sub_group_reduce_min(match_idx);
      if (ln == 0u) {
        red_f32[sg] = sg_min;
        red_idx[sg] = sg_idx;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      if (lid == 0u) {
        float best_v = red_f32[0];
        uint best_i = red_idx[0];
        for (uint s = 1u; s < 32u; ++s) {
          const float v = red_f32[s];
          const uint idx = red_idx[s];
          if (idx < s0_cnt && (best_i >= s0_cnt || v < best_v || (v == best_v && idx < best_i))) {
            best_v = v;
            best_i = idx;
          }
        }
        if (best_i >= s0_cnt) {
          best_i = 0u;
          for (uint fb = 0u; fb < s0_cnt; ++fb) {
            if (cand_used[fb] == 0u) {
              best_i = fb;
              break;
            }
          }
        }
        cand_states[c] = (ushort)best_i;
        cand_used[best_i] = 1u;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Closed tail-biting Viterbi over the `k_cand` start states.
    if (lid == 0u) slm_s_row[1] = XTV_INF;
    barrier(CLK_LOCAL_MEM_FENCE);

    __attribute__((opencl_unroll_hint(1)))
    for (uint c = 0u; c < k_cand; ++c) {
      const uint start_s = (uint)cand_states[c];
      for (uint s = lid; s < s0_cnt; s += 256u) {
        a_curr[s] = (s == start_s) ? 0.0f : XTV_INF;
      }
      if (ring_psp != 0u) {
        for (uint idx = lid; idx < s0_cnt * T; idx += 256u) psp_wg[idx] = 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
      } else {
        barrier(CLK_LOCAL_MEM_FENCE);
      }

      __attribute__((opencl_unroll_hint(1)))
      for (uint step_t = 0u; step_t < T; ++step_t) {
        const uint j = step_t % p_dw;
        const uint ph_desc = meta_u32[mbase + 8u + j];
        const uint lw = (ph_desc >> 8) & 0xFFu;
        const uint so = (ph_desc >> 16) & 0xFFu;
        const uint n_next = 1u << so;
        const uint n_br = 1u << (lw - so);
        const uint off = edge_base + meta_u32[mbase + 16u + j];
        const float yt = y_ring[step_t];
        const float dt = d_ring[step_t];
        __global const float* fb_curr = psp_wg + (ulong)((step_t & 1u) * 32768u);
        __global float* fb_next = psp_wg + (ulong)(((step_t + 1u) & 1u) * 32768u);

        for (uint sn = lid; sn < n_next; sn += 256u) {
          float best = XTV_INF;
          uchar best_br = 0u;
          uint have_br = 0u;
          __attribute__((opencl_unroll_hint(1)))
          for (uint br = 0u; br < n_br; ++br) {
            const uint w = (br << so) | sn;
            const uint prev = (uint)fwd_prev_all[off + w];
            const float prev_cost = a_curr[prev];
            if (XTV_ISFINITE(prev_cost)) {
              const float target =
                  (ring_psp != 0u) ? (yt - fb_curr[prev * T + step_t]) : yt;
              const float err = target - step_scale * (float)fwd_val_all[off + w];
              const float step_c = dt * err * err;
              const float cost = prev_cost + (XTV_ISFINITE(step_c) ? step_c : XTV_FLT_MAX);
              if (have_br == 0u || cost < best) {
                best = cost;
                best_br = (uchar)br;
                have_br = 1u;
              }
            }
          }
          a_next[sn] = best;
          bp[step_t * 512u + sn] = best_br;

          if (ring_psp != 0u && have_br != 0u && (step_t + 1u) < T) {
            const uint best_w = ((uint)best_br << so) | sn;
            const uint prev = (uint)fwd_prev_all[off + best_w];
            const float q_err =
                step_scale * (float)fwd_val_all[off + best_w] - w_ring[step_t];
            __global const float* prev_fb = fb_curr + prev * T;
            __global const float* lam_row =
                lam_kk + (ulong)(k0 + step_t) * (ulong)cols + (ulong)k0;
            __global float* dst_fb = fb_next + sn * T;
            __attribute__((opencl_unroll_hint(1)))
            for (uint u = step_t + 1u; u < T; ++u) {
              dst_fb[u] = fma(q_err, lam_row[u], prev_fb[u]);
            }
          }
        }
        if (ring_psp != 0u) {
          barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
        } else {
          barrier(CLK_LOCAL_MEM_FENCE);
        }
        for (uint sn = lid; sn < n_next; sn += 256u) a_curr[sn] = a_next[sn];
        barrier(CLK_LOCAL_MEM_FENCE);
      }

      if (lid == 0u) {
        const float closed_cost = a_curr[start_s];
        if (c == 0u || (XTV_ISFINITE(closed_cost) && closed_cost < slm_s_row[1])) {
          slm_s_row[1] = closed_cost;
          uint ns = start_s;
          for (int step_i = (int)T - 1; step_i >= 0; --step_i) {
            const uint st_u = (uint)step_i;
            const uint j = st_u % p_dw;
            const uint so = (meta_u32[mbase + 8u + j] >> 16) & 0xFFu;
            const uint br = (uint)bp[st_u * 512u + ns];
            const uint w = (br << so) | ns;
            best_win[st_u] = (ushort)w;
            ns = (uint)fwd_prev_all[edge_base + meta_u32[mbase + 16u + j] + w];
          }
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Parallel per-dword payload bit packing (`lid < q_dw`, 0 atomics).
    if (lid < q_dw) {
      uint word = 0u;
      for (uint step_t = 0u; step_t < T; ++step_t) {
        const uint j = step_t % p_dw;
        const int i_grp = (int)(step_t / p_dw);
        const uint w = (uint)best_win[step_t];
        for (uint r_idx = 0u; r_idx < rules_cnt; ++r_idx) {
          const uint rule = new_rules_all[rules_off + r_idx];
          const uint r_dw = (rule >> 4) & 7u;
          const uint r_ph = (rule >> 14) & 7u;
          if (r_dw != lid || r_ph != j) continue;
          const uint win_pos = rule & 15u;
          const uint bit_in_lane = (rule >> 7) & 7u;
          const int g_off = (int)((rule >> 10) & 15u) - 8;
          const int rem = (i_grp - g_off) % (int)nl;
          const uint lane_idx = (uint)((rem < 0) ? (rem + (int)nl) : rem);
          const uint bit = (w >> win_pos) & 1u;
          word |= (bit << (lane_idx * l_bits + bit_in_lane));
        }
      }
      payload_out[(ulong)nb * (ulong)band_stride_u32 + (ulong)band_u32_off +
                  (ulong)lid * 8ul + (ulong)lane] = word;
    }

    if (lid < T) {
      const uint j = lid % p_dw;
      const uint off = edge_base + meta_u32[mbase + 16u + j];
      const short lv = fwd_val_all[off + (uint)best_win[lid]];
      const float q_val = step_scale * (float)lv;
      err_row[k0 + lid] = q_val - w_ring[lid];
      if (write_dequant != 0u || write_levels != 0u) {
        const uint nat_col = trellis_order[k0 + lid];
        const ulong out_idx = (ulong)row * (ulong)cols + (ulong)nat_col;
        if (write_dequant != 0u) dequant_out[out_idx] = q_val;
        if (write_levels != 0u) levels_out[out_idx] = (char)lv;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);

    k0 += T;
    band_u32_off += q_dw * 8u;
  }
}
