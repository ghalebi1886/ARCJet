#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable

#include "xe_router_tail_policy.h"

inline float sigmoid_f(float x) {
  return 1.0f / (1.0f + exp(-x));
}

inline float silu_f(float x) {
  return x * sigmoid_f(x);
}

inline float wg_reduce_sum_128_sg16(float val, __local float* sg_sums) {
  val = sub_group_reduce_add(val);
  const uint sg_id = get_sub_group_id();
  const uint sg_lid = get_sub_group_local_id();
  if (sg_lid == 0u) sg_sums[sg_id] = val;
  barrier(CLK_LOCAL_MEM_FENCE);
  const float partial = (sg_lid < 8u) ? sg_sums[sg_lid] : 0.0f;
  const float total = sub_group_reduce_add(partial);
  barrier(CLK_LOCAL_MEM_FENCE);
  return total;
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

inline float wg_reduce_max_64_sg16(float val, __local float* sg_max) {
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

inline float wg_reduce_max_128_sg16(float val, __local float* sg_max) {
  val = sub_group_reduce_max(val);
  const uint sg_id = get_sub_group_id();
  const uint sg_lid = get_sub_group_local_id();
  if (sg_lid == 0u) sg_max[sg_id] = val;
  barrier(CLK_LOCAL_MEM_FENCE);
  const float partial = (sg_lid < 8u) ? sg_max[sg_lid] : -3.402823466e+38f;
  const float total = sub_group_reduce_max(partial);
  barrier(CLK_LOCAL_MEM_FENCE);
  return total;
}

// ============================================================================
// 1. RMSNorm & Grouped RMSNorm (register-cached float4 fast path + generic)
// ============================================================================

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void rms_norm_f4_reg_kernel(__global const float4* x4,
                                     __global const float4* w4,
                                     __global float4* out4,
                                     uint num_rows,
                                     uint dim4,
                                     uint w_groups,
                                     float eps) {
  const uint row = get_group_id(0);
  const uint lid = get_local_id(0);
  if (row >= num_rows) return;

  __local float sg_sums[8];
  __global const float4* xr = x4 + (ulong)row * (ulong)dim4;
  __global float4* orow = out4 + (ulong)row * (ulong)dim4;

  // dim <= 2048 => dim4 <= 512 => at most 4 float4s per thread across 128 threads
  float4 xreg[4];
  float sq = 0.0f;
  #pragma unroll
  for (uint k = 0; k < 4u; ++k) {
    const uint i = lid + k * 128u;
    if (i < dim4) {
      const float4 v = xr[i];
      xreg[k] = v;
      sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sq))));
    }
  }

  const float total = wg_reduce_sum_128_sg16(sq, sg_sums);
  const float inv_rms = rsqrt(total / (float)(dim4 * 4u) + eps);

  if (w4 != 0) {
    const uint g = (w_groups > 1u) ? (row % w_groups) : 0u;
    __global const float4* wr = w4 + (ulong)g * (ulong)dim4;
    #pragma unroll
    for (uint k = 0; k < 4u; ++k) {
      const uint i = lid + k * 128u;
      if (i < dim4) {
        orow[i] = xreg[k] * (inv_rms * wr[i]);
      }
    }
  } else {
    #pragma unroll
    for (uint k = 0; k < 4u; ++k) {
      const uint i = lid + k * 128u;
      if (i < dim4) {
        orow[i] = xreg[k] * inv_rms;
      }
    }
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void rms_norm_generic_kernel(__global const float* x,
                                      __global const float* w,
                                      __global float* out,
                                      uint num_rows,
                                      uint dim,
                                      uint w_groups,
                                      float eps) {
  const uint row = get_group_id(0);
  const uint lid = get_local_id(0);
  if (row >= num_rows) return;

  __local float sg_sums[4];
  __global const float* xr = x + (ulong)row * (ulong)dim;
  __global float* orow = out + (ulong)row * (ulong)dim;

  float sq = 0.0f;
  for (uint i = lid; i < dim; i += 64u) {
    const float v = xr[i];
    sq = fma(v, v, sq);
  }
  const float total = wg_reduce_sum_64_sg16(sq, sg_sums);
  const float inv_rms = rsqrt(total / (float)dim + eps);

  if (w != 0) {
    const uint g = (w_groups > 1u) ? (row % w_groups) : 0u;
    __global const float* wr = w + (ulong)g * (ulong)dim;
    for (uint i = lid; i < dim; i += 64u) {
      orow[i] = xr[i] * inv_rms * wr[i];
    }
  } else {
    for (uint i = lid; i < dim; i += 64u) {
      orow[i] = xr[i] * inv_rms;
    }
  }
}

// ============================================================================
// 2. 4-Stream Hyper-Connection (float4 vectorized, 1-pass combine)
// ============================================================================

__kernel void hc_init_f4_kernel(__global const float4* tok_embd4,
                                __global float4* res_hc4,
                                uint T,
                                uint hc_count,
                                uint dim4) {
  const uint d4 = get_global_id(0);
  const uint t = get_global_id(1);
  if (d4 >= dim4 || t >= T) return;
  const float4 v = tok_embd4[(ulong)t * (ulong)dim4 + (ulong)d4];
  const ulong base = (ulong)t * (ulong)hc_count * (ulong)dim4 + (ulong)d4;
  for (uint s = 0; s < hc_count; ++s) {
    res_hc4[base + (ulong)s * (ulong)dim4] = v;
  }
}

__kernel void hc_init_scalar_kernel(__global const float* tok_embd,
                                    __global float* res_hc,
                                    uint T,
                                    uint hc_count,
                                    uint hidden_size) {
  const uint gid = get_global_id(0);
  const uint total = T * hc_count * hidden_size;
  if (gid >= total) return;
  const uint d = gid % hidden_size;
  const uint ts = gid / hidden_size;
  const uint t = ts / hc_count;
  res_hc[gid] = tok_embd[(ulong)t * (ulong)hidden_size + (ulong)d];
}

__kernel void hc_down_silu_split_kernel(__global const float* down_inject,
                                        __global float* lo_out,
                                        __global float* inject_out,
                                        uint T,
                                        uint hc_lowrank,
                                        uint hc_count,
                                        uint src_stride) {
  const uint r = get_global_id(0);
  const uint t = get_global_id(1);
  if (t >= T) return;
  const float inv_hc = 1.0f / (float)hc_count;
  if (r < hc_lowrank) {
    const float v = down_inject[(ulong)t * (ulong)src_stride + (ulong)r] * inv_hc;
    lo_out[(ulong)t * (ulong)hc_lowrank + (ulong)r] = silu_f(v);
  }
  if (inject_out != 0 && r < hc_count) {
    const float v = down_inject[(ulong)t * (ulong)src_stride + (ulong)(hc_lowrank + r)] * inv_hc;
    inject_out[(ulong)t * (ulong)hc_count + (ulong)r] = v;
  }
}

__kernel void hc_mix_collapse_f4_kernel(__global const float4* x_norm4,
                                        __global const float4* gate4,
                                        __global float4* mixed_out4,
                                        uint T,
                                        uint hc_count,
                                        uint dim4) {
  const uint d4 = get_global_id(0);
  const uint t = get_global_id(1);
  if (d4 >= dim4 || t >= T) return;
  const ulong base = (ulong)t * (ulong)hc_count * (ulong)dim4 + (ulong)d4;
  float4 acc = (float4)(0.0f);
  for (uint s = 0; s < hc_count; ++s) {
    const ulong idx = base + (ulong)s * (ulong)dim4;
    const float4 xn = x_norm4[idx];
    const float4 g = gate4[idx];
    const float4 sg = (float4)(sigmoid_f(g.x), sigmoid_f(g.y), sigmoid_f(g.z), sigmoid_f(g.w));
    acc = fma(xn, sg, acc);
  }
  mixed_out4[(ulong)t * (ulong)dim4 + (ulong)d4] = acc * (1.0f / (float)hc_count);
}

__kernel void hc_mix_collapse_scalar_kernel(__global const float* x_norm,
                                            __global const float* gate,
                                            __global float* mixed_out,
                                            uint T,
                                            uint hc_count,
                                            uint hidden_size) {
  const uint d = get_global_id(0);
  const uint t = get_global_id(1);
  if (d >= hidden_size || t >= T) return;
  const ulong flat = (ulong)hc_count * (ulong)hidden_size;
  float acc = 0.0f;
  for (uint s = 0; s < hc_count; ++s) {
    const ulong idx = (ulong)t * flat + (ulong)s * (ulong)hidden_size + (ulong)d;
    acc = fma(x_norm[idx], sigmoid_f(gate[idx]), acc);
  }
  mixed_out[(ulong)t * (ulong)hidden_size + (ulong)d] = acc / (float)hc_count;
}

__kernel void hc_combine_f4_kernel(__global float4* res_hc4,
                                   __global const float4* y4,
                                   __global const float* inject,
                                   uint T,
                                   uint hc_count,
                                   uint dim4) {
  const uint d4 = get_global_id(0);
  const uint t = get_global_id(1);
  if (d4 >= dim4 || t >= T) return;
  // Load y4 ONCE and broadcast across all hc_count streams
  const float4 yv = y4[(ulong)t * (ulong)dim4 + (ulong)d4];
  const ulong base = (ulong)t * (ulong)hc_count * (ulong)dim4 + (ulong)d4;
  __global const float* inj_t = inject + (ulong)t * (ulong)hc_count;
  for (uint s = 0; s < hc_count; ++s) {
    const float scale = 2.0f * sigmoid_f(inj_t[s]);
    const ulong idx = base + (ulong)s * (ulong)dim4;
    res_hc4[idx] = fma(yv, (float4)(scale), res_hc4[idx]);
  }
}

__kernel void hc_combine_scalar_kernel(__global float* res_hc,
                                       __global const float* y,
                                       __global const float* inject,
                                       uint T,
                                       uint hc_count,
                                       uint hidden_size) {
  const uint d = get_global_id(0);
  const uint t = get_global_id(1);
  if (d >= hidden_size || t >= T) return;
  const float yv = y[(ulong)t * (ulong)hidden_size + (ulong)d];
  const ulong base = (ulong)t * (ulong)hc_count * (ulong)hidden_size + (ulong)d;
  __global const float* inj_t = inject + (ulong)t * (ulong)hc_count;
  for (uint s = 0; s < hc_count; ++s) {
    const float scale = 2.0f * sigmoid_f(inj_t[s]);
    const ulong idx = base + (ulong)s * (ulong)hidden_size;
    res_hc[idx] = fma(yv, scale, res_hc[idx]);
  }
}

// Fused post-subblock HC combine + next-subblock grouped RMSNorm (eliminates 1 launch,
// 1 full GPU barrier, and 1 full res_hc read/write round-trip per HC transition).
// Precondition: (hidden_size & 3) == 0 && hidden_size <= 2048 (dim4 <= 512).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hc_combine_rms_norm_f4_kernel(__global float4* res_hc4,
                                            __global const float4* y4,
                                            __global const float* inject,
                                            __global const float4* w_norm4,
                                            __global float4* x_norm4,
                                            uint T,
                                            uint hc_count,
                                            uint dim4,
                                            float eps) {
  const uint row = get_group_id(0);
  const uint lid = get_local_id(0);
  const uint num_rows = T * hc_count;
  if (row >= num_rows) return;

  const uint t = row / hc_count;
  const uint s = row % hc_count;
  const float scale = 2.0f * sigmoid_f(inject[(ulong)t * (ulong)hc_count + (ulong)s]);

  __local float sg_sums[8];
  __global float4* rr = res_hc4 + (ulong)row * (ulong)dim4;
  __global const float4* yr = y4 + (ulong)t * (ulong)dim4;
  __global const float4* wr = w_norm4 + (ulong)s * (ulong)dim4;
  __global float4* orow = x_norm4 + (ulong)row * (ulong)dim4;

  float4 rreg[4];
  float sq = 0.0f;
  #pragma unroll
  for (uint k = 0; k < 4u; ++k) {
    const uint i = lid + k * 128u;
    if (i < dim4) {
      const float4 r = fma(yr[i], (float4)(scale), rr[i]);
      rr[i] = r;
      rreg[k] = r;
      sq = fma(r.x, r.x, fma(r.y, r.y, fma(r.z, r.z, fma(r.w, r.w, sq))));
    }
  }

  const float total = wg_reduce_sum_128_sg16(sq, sg_sums);
  const float inv_rms = rsqrt(total / (float)(dim4 * 4u) + eps);

  if (w_norm4 != 0) {
    #pragma unroll
    for (uint k = 0; k < 4u; ++k) {
      const uint i = lid + k * 128u;
      if (i < dim4) {
        orow[i] = rreg[k] * (inv_rms * wr[i]);
      }
    }
  } else {
    #pragma unroll
    for (uint k = 0; k < 4u; ++k) {
      const uint i = lid + k * 128u;
      if (i < dim4) {
        orow[i] = rreg[k] * inv_rms;
      }
    }
  }
}

// ============================================================================
// 3. MoE Router (parallel subgroup top-k), SwiGLU, Weighted Accum, Shared Gate
// ============================================================================

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void moe_router_topk_softmax_kernel(__global const float* router_logits,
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

  __local float sg_buf[4];
  __local uint sg_idx[4];
  __local float top_wts[32];
  __local float tail_a[32];
  __local uint tail_ord[32];
  __global const float* row = router_logits + (ulong)t * (ulong)num_experts;

  // Fast register-resident path for num_experts <= 256 and top_k <= 32 (e.g. 256 experts, top_k=8)
  if (num_experts <= 256u && top_k <= 32u) {
    float vals[4];
    float local_max = -3.402823466e+38f;
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) {
      const uint e = lid + i * 64u;
      const float v = (e < num_experts) ? row[e] : -3.402823466e+38f;
      vals[i] = v;
      local_max = fmax(local_max, v);
    }
    const float max_val = wg_reduce_max_64_sg16(local_max, sg_buf);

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
    const float sum_exp = wg_reduce_sum_64_sg16(local_sum, sg_buf);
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
      if (sg_lid == 0u) {
        sg_buf[sg_id] = sg_max_p;
        sg_idx[sg_id] = sg_best_e;
      }
      barrier(CLK_LOCAL_MEM_FENCE);

      // Final 4-way deterministic reduction across subgroups
      float g_p = sg_buf[0];
      uint g_e = sg_idx[0];
      #pragma unroll
      for (uint s = 1u; s < 4u; ++s) {
        const float sp = sg_buf[s];
        const uint se = sg_idx[s];
        if (sp > g_p || (sp == g_p && se < g_e)) {
          g_p = sp;
          g_e = se;
        }
      }
      // Mask winner in owning thread's register
      #pragma unroll
      for (uint i = 0; i < 4u; ++i) {
        if (lid + i * 64u == g_e) vals[i] = -2.0f;
      }
      if (lid == 0u) {
        ids[k] = g_e;
        top_wts[k] = g_p;
        top_sum += g_p;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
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
    return;
  }

  // Generic fallback for num_experts > 256
  float local_max = -3.402823466e+38f;
  for (uint e = lid; e < num_experts; e += 64u) {
    local_max = fmax(local_max, row[e]);
  }
  const float max_val = wg_reduce_max_64_sg16(local_max, sg_buf);
  float local_sum = 0.0f;
  for (uint e = lid; e < num_experts; e += 64u) {
    local_sum += exp(row[e] - max_val);
  }
  const float sum_exp = wg_reduce_sum_64_sg16(local_sum, sg_buf);
  const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
  if (lid == 0u) {
    __global uint* ids = expert_ids_out + (ulong)t * (ulong)top_k;
    __global float* wts = expert_weights_out + (ulong)t * (ulong)top_k;
    float top_sum = 0.0f;
    for (uint k = 0; k < top_k; ++k) {
      float best_p = -1.0f;
      uint best_e = 0u;
      for (uint e = 0; e < num_experts; ++e) {
        bool used = false;
        for (uint j = 0; j < k; ++j) {
          if (ids[j] == e) { used = true; break; }
        }
        if (used) continue;
        const float p = exp(row[e] - max_val) * inv_sum;
        if (p > best_p) { best_p = p; best_e = e; }
      }
      ids[k] = best_e;
      wts[k] = best_p;
      top_sum += best_p;
    }
    const float inv_top = (top_sum > 0.0f) ? (1.0f / top_sum) : 0.0f;
    for (uint k = 0; k < top_k; ++k) wts[k] *= inv_top;
    if (eps2_tail > 0.0f) {
      apply_router_tail_policy_inplace(ids, wts, top_k, num_experts, expert_nu, rho_out, eps2_tail,
                                       tail_a, tail_ord);
    }
  }
}

__kernel void swiglu_mul_f4_kernel(__global const float4* gate4,
                                   __global const float4* up4,
                                   __global float4* out4,
                                   uint count4) {
  const uint i = get_global_id(0);
  if (i >= count4) return;
  const float4 g = gate4[i];
  const float4 u = up4[i];
  out4[i] = (float4)(silu_f(g.x), silu_f(g.y), silu_f(g.z), silu_f(g.w)) * u;
}

__kernel void swiglu_mul_scalar_kernel(__global const float* gate,
                                       __global const float* up,
                                       __global float* out,
                                       uint count) {
  const uint i = get_global_id(0);
  if (i >= count) return;
  out[i] = silu_f(gate[i]) * up[i];
}

__kernel void weighted_accum_f4_kernel(__global const float4* exp_out4,
                                       __global const float* expert_weights,
                                       uint slot_idx,
                                       __global float4* y_inout4,
                                       uint dim4) {
  const uint d4 = get_global_id(0);
  if (d4 >= dim4) return;
  const float w = expert_weights[slot_idx];
  if (w == 0.0f) return;
  y_inout4[d4] = fma((float4)(w), exp_out4[d4], y_inout4[d4]);
}

__kernel void weighted_accum_scalar_kernel(__global const float* exp_out,
                                           __global const float* expert_weights,
                                           uint slot_idx,
                                           __global float* y_inout,
                                           uint dim) {
  const uint d = get_global_id(0);
  if (d >= dim) return;
  const float w = expert_weights[slot_idx];
  if (w == 0.0f) return;
  y_inout[d] = fma(w, exp_out[d], y_inout[d]);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void shared_expert_gate_add_f4_kernel(__global const float4* x4,
                                               __global const float4* w4,
                                               __global const float4* sh_out4,
                                               __global float4* y_inout4,
                                               uint T,
                                               uint dim4) {
  const uint t = get_group_id(0);
  const uint lid = get_local_id(0);
  if (t >= T) return;

  __local float sg_sums[8];
  __global const float4* xt = x4 + (ulong)t * (ulong)dim4;
  __global const float4* so = sh_out4 + (ulong)t * (ulong)dim4;
  __global float4* yt = y_inout4 + (ulong)t * (ulong)dim4;

  float dot = 0.0f;
  for (uint i = lid; i < dim4; i += 128u) {
    const float4 xv = xt[i];
    const float4 wv = w4[i];
    dot = fma(wv.x, xv.x, fma(wv.y, xv.y, fma(wv.z, xv.z, fma(wv.w, xv.w, dot))));
  }
  const float g = sigmoid_f(wg_reduce_sum_128_sg16(dot, sg_sums));
  const float4 g4 = (float4)(g);
  for (uint i = lid; i < dim4; i += 128u) {
    yt[i] = fma(g4, so[i], yt[i]);
  }
}

// Fused post-FFN shared-expert gate-add + HC combine + next-subblock RMSNorm
// (Ticket 14). Bit-exact replacement for running
// shared_expert_gate_add_f4_kernel + hc_combine_rms_norm_f4_kernel in one
// launch (one work-group per (t, s), T*hc_count groups of 128 threads),
// eliminating 1 kernel launch + 1 GPU barrier per layer. Each work-group
// redundantly computes the identical shared-expert gate (same 128-thread
// partition and fma order as shared_expert_gate_add_f4_kernel) so no
// cross-work-group synchronization is needed. y_old4 holds the pre-gate
// y_sub (read-only here); this kernel deliberately does not write y_sub
// because work-groups s=1..3 read the same pre-gate row concurrently.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void shared_gate_hc_combine_rms_norm_f4_kernel(
    __global const float4* x4,
    __global const float4* w4,
    __global const float4* sh_out4,
    __global const float4* y_old4,
    __global float4* res_hc4,
    __global const float* inject,
    __global const float4* w_norm4,
    __global float4* x_norm4,
    uint T,
    uint hc_count,
    uint dim4,
    float eps) {
  const uint row = get_group_id(0);
  const uint lid = get_local_id(0);
  const uint num_rows = T * hc_count;
  if (row >= num_rows) return;

  const uint t = row / hc_count;
  const uint s = row % hc_count;

  __global const float4* xt = x4 + (ulong)t * (ulong)dim4;
  __global const float4* so = sh_out4 + (ulong)t * (ulong)dim4;
  __global const float4* yo = y_old4 + (ulong)t * (ulong)dim4;

  __local float sg_sums[8];
  float dot = 0.0f;
  for (uint i = lid; i < dim4; i += 128u) {
    const float4 xv = xt[i];
    const float4 wv = w4[i];
    dot = fma(wv.x, xv.x, fma(wv.y, xv.y, fma(wv.z, xv.z, fma(wv.w, xv.w, dot))));
  }
  const float g = sigmoid_f(wg_reduce_sum_128_sg16(dot, sg_sums));
  const float4 g4 = (float4)(g);

  const float scale = 2.0f * sigmoid_f(inject[(ulong)t * (ulong)hc_count + (ulong)s]);

  __global float4* rr = res_hc4 + (ulong)row * (ulong)dim4;
  __global const float4* wr = w_norm4 + (ulong)s * (ulong)dim4;
  __global float4* orow = x_norm4 + (ulong)row * (ulong)dim4;

  float4 rreg[4];
  float sq = 0.0f;
  #pragma unroll
  for (uint k = 0; k < 4u; ++k) {
    const uint i = lid + k * 128u;
    if (i < dim4) {
      const float4 yv = fma(g4, so[i], yo[i]);
      const float4 r = fma(yv, (float4)(scale), rr[i]);
      rr[i] = r;
      rreg[k] = r;
      sq = fma(r.x, r.x, fma(r.y, r.y, fma(r.z, r.z, fma(r.w, r.w, sq))));
    }
  }

  const float total = wg_reduce_sum_128_sg16(sq, sg_sums);
  const float inv_rms = rsqrt(total / (float)(dim4 * 4u) + eps);

  if (w_norm4 != 0) {
    #pragma unroll
    for (uint k = 0; k < 4u; ++k) {
      const uint i = lid + k * 128u;
      if (i < dim4) {
        orow[i] = rreg[k] * (inv_rms * wr[i]);
      }
    }
  } else {
    #pragma unroll
    for (uint k = 0; k < 4u; ++k) {
      const uint i = lid + k * 128u;
      if (i < dim4) {
        orow[i] = rreg[k] * inv_rms;
      }
    }
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void shared_expert_gate_add_scalar_kernel(__global const float* x,
                                                   __global const float* w,
                                                   __global const float* sh_out,
                                                   __global float* y_inout,
                                                   uint T,
                                                   uint hidden_size) {
  const uint t = get_group_id(0);
  const uint lid = get_local_id(0);
  if (t >= T) return;

  __local float sg_sums[4];
  __global const float* xt = x + (ulong)t * (ulong)hidden_size;
  __global const float* so = sh_out + (ulong)t * (ulong)hidden_size;
  __global float* yt = y_inout + (ulong)t * (ulong)hidden_size;

  float dot = 0.0f;
  for (uint d = lid; d < hidden_size; d += 64u) {
    dot = fma(w[d], xt[d], dot);
  }
  const float g = sigmoid_f(wg_reduce_sum_64_sg16(dot, sg_sums));
  for (uint d = lid; d < hidden_size; d += 64u) {
    yt[d] = fma(g, so[d], yt[d]);
  }
}

__kernel void zero_buffer_u4_kernel(__global uint4* dst4, uint count_u4) {
  const uint i = get_global_id(0);
  if (i >= count_u4) return;
  dst4[i] = (uint4)(0u);
}

__kernel void zero_buffer_u32_kernel(__global uint* dst, uint count_u32) {
  const uint i = get_global_id(0);
  if (i >= count_u32) return;
  dst[i] = 0u;
}
// ============================================================================
// 4. T20 — Fused Hyper-Connection prefill front end (combine + grouped RMSNorm
//    + per-token INT8 activation encode) for the HC down GEMM.
//
//    Bit-exactness contract (verified against the unfused chain on the NAS by
//    the T20 parity gate):
//      * The sum-of-squares reduction keeps the EXACT partition of
//        rms_norm_f4_reg_kernel: 128 work-items per stream row, work-item
//        `l128` accumulates float4s at `l128 + k*128` (k = 0..3) with the same
//        right-to-left fma chain, then sub_group_reduce_add over 8 SG16 partials.
//      * The INT8 row scale comes from a max-of-abs reduction, which is exact
//        and order-independent, so fusing it into a 256-thread work-group
//        (instead of prep_a_f32_to_i8_row's separate 256-thread launch) cannot
//        change a single bit of A_i8 or A_scale.
//      * `a_scale[t] = rmax * (1/127)` and `inv_scale = 127 / rmax` are copied
//        verbatim from prep_a_f32_to_i8_row.
//
//    Work-group: 256 work-items (16 x SG16), one work-group per token.
//    Work-items 0..127 own stream rows 0 and 1, work-items 128..255 own rows
//    2 and 3, so every stream row keeps the 128-thread reduction partition.
//    x_norm4 may be null (rows not stored); rms_inv, if not null, gets the factor of every stream row, so
//    that a later kernel can recompute x_norm = r * (rms_inv * w_norm) exactly.
//    Preconditions: hc_count in {2, 4}, hidden_size % 4 == 0, hidden_size <= 2048.
// ============================================================================

inline float hc_reduce_sum_8sg(float val, __local float* sums8, uint sg_base,
                               uint sg_id, uint sg_lid) {
  val = sub_group_reduce_add(val);
  if (sg_lid == 0u && sg_id >= sg_base && sg_id < sg_base + 8u) {
    sums8[sg_id - sg_base] = val;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const float partial = (sg_lid < 8u) ? sums8[sg_lid] : 0.0f;
  const float total = sub_group_reduce_add(partial);
  barrier(CLK_LOCAL_MEM_FENCE);
  return total;
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hc_norm_encode_f4_kernel(__global const float4* res_hc4,
                                       __global const float4* w_norm4,
                                       __global float4* x_norm4,
                                       __global uint* a_i8,
                                       __global float* a_scale,
                                       uint T,
                                       uint hc_count,
                                       uint dim4,
                                       float eps, __global float* rms_inv) {
  const uint t = get_group_id(0);
  if (t >= T) return;

  const uint lid = get_local_id(0);
  const uint half_id = lid >> 7;      // 0 -> stream rows 0,1 ; 1 -> stream rows 2,3
  const uint l128 = lid & 127u;        // index inside the 128-thread row partition
  const uint sg_id = get_sub_group_id();
  const uint sg_lid = get_sub_group_local_id();

  __local float sg_sums[4][8];
  __local float sg_max[16];

  const ulong tok_base = (ulong)t * (ulong)hc_count * (ulong)dim4;
  __global const float4* tok = res_hc4 + tok_base;

  // Pass 1: load the 2 owned rows and accumulate sum-of-squares with the
  // rms_norm_f4_reg_kernel partition (float4 index l128 + k*128).
  float4 nreg[2][4];
  float sq[2];
  #pragma unroll
  for (uint rs = 0u; rs < 2u; ++rs) {
    const uint row = half_id * 2u + rs;
    sq[rs] = 0.0f;
    if (row < hc_count) {
      __global const float4* rr = tok + (ulong)row * (ulong)dim4;
      #pragma unroll
      for (uint k = 0u; k < 4u; ++k) {
        const uint i = l128 + k * 128u;
        if (i < dim4) {
          const float4 v = rr[i];
          nreg[rs][k] = v;
          sq[rs] = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sq[rs]))));
        }
      }
    }
  }

  // Pass 2: per-row reductions. Rows 0,1 are reduced over SGs 0..7 and rows
  // 2,3 over SGs 8..15; every work-item evaluates all four totals so the
  // normalized values are available to their owner without another barrier.
  float row_total[4];
  #pragma unroll
  for (uint row = 0u; row < 4u; ++row) {
    const uint sg_base = (row >> 1) * 8u;
    const float val = (row == half_id * 2u) ? sq[0]
                    : ((row == half_id * 2u + 1u) ? sq[1] : 0.0f);
    row_total[row] = (row < hc_count)
        ? hc_reduce_sum_8sg(val, &sg_sums[row][0], sg_base, sg_id, sg_lid)
        : 0.0f;
  }

  // Pass 3: normalize (same expression as rms_norm_f4_reg_kernel), store
  // x_norm, and accumulate the per-token max-of-abs for the INT8 encode.
  float local_max = 0.0f;
  #pragma unroll
  for (uint rs = 0u; rs < 2u; ++rs) {
    const uint row = half_id * 2u + rs;
    if (row < hc_count) {
      const float inv_rms = rsqrt(row_total[row] / (float)(dim4 * 4u) + eps);
      if (rms_inv != 0 && l128 == 0u) rms_inv[(ulong)t * (ulong)hc_count + row] = inv_rms;
      __global const float4* wr = w_norm4 + (ulong)row * (ulong)dim4;
      __global float4* orow = (x_norm4 != 0) ? (x_norm4 + tok_base + (ulong)row * (ulong)dim4) : 0;
      #pragma unroll
      for (uint k = 0u; k < 4u; ++k) {
        const uint i = l128 + k * 128u;
        if (i < dim4) {
          const float4 n = nreg[rs][k] * (inv_rms * wr[i]);
          nreg[rs][k] = n;
          if (orow != 0) orow[i] = n;
          local_max = fmax(local_max,
                           fmax(fmax(fabs(n.x), fabs(n.y)), fmax(fabs(n.z), fabs(n.w))));
        }
      }
    }
  }

  // Pass 4: per-token max-of-abs (order-independent) + INT8 encode.
  const float smax = sub_group_reduce_max(local_max);
  if (sg_lid == 0u) sg_max[sg_id] = smax;
  barrier(CLK_LOCAL_MEM_FENCE);
  float vmax = 0.0f;
  for (uint i = sg_lid; i < 16u; i += 16u) vmax = fmax(vmax, sg_max[i]);
  const float rmax = sub_group_reduce_max(vmax);
  if (lid == 0u) {
    a_scale[t] = (rmax > 0.0f) ? (rmax * (1.0f / 127.0f)) : 0.0f;
  }
  const float inv_scale = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;

  __global uint* dst = a_i8 + (ulong)t * (ulong)(hc_count * dim4);
  #pragma unroll
  for (uint rs = 0u; rs < 2u; ++rs) {
    const uint row = half_id * 2u + rs;
    if (row < hc_count) {
      #pragma unroll
      for (uint k = 0u; k < 4u; ++k) {
        const uint i = l128 + k * 128u;
        if (i < dim4) {
          dst[(ulong)row * (ulong)dim4 + (ulong)i] =
              as_uint(convert_char4_sat_rte(nreg[rs][k] * inv_scale));
        }
      }
    }
  }
}

// Fused post-subblock HC combine + next-subblock grouped RMSNorm + INT8 encode.
// Identical to hc_combine_rms_norm_f4_kernel plus the Pass 3/4 encode, and
// identical to hc_combine_f4_kernel followed by hc_norm_encode_f4_kernel.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hc_combine_norm_encode_f4_kernel(__global float4* res_hc4,
                                                __global const float4* y4,
                                                __global const float* inject,
                                                __global const float4* w_norm4,
                                                __global float4* x_norm4,
                                                __global uint* a_i8,
                                                __global float* a_scale,
                                                uint T,
                                                uint hc_count,
                                                uint dim4,
                                                float eps, __global float* rms_inv) {
  const uint t = get_group_id(0);
  if (t >= T) return;

  const uint lid = get_local_id(0);
  const uint half_id = lid >> 7;
  const uint l128 = lid & 127u;
  const uint sg_id = get_sub_group_id();
  const uint sg_lid = get_sub_group_local_id();

  __local float sg_sums[4][8];
  __local float sg_max[16];

  const ulong tok_base = (ulong)t * (ulong)hc_count * (ulong)dim4;
  __global float4* tok = res_hc4 + tok_base;
  __global const float4* yr = y4 + (ulong)t * (ulong)dim4;
  __global const float* inj_t = inject + (ulong)t * (ulong)hc_count;

  // Pass 1: combine (same fma as hc_combine_f4_kernel) + sum-of-squares.
  float4 nreg[2][4];
  float sq[2];
  #pragma unroll
  for (uint rs = 0u; rs < 2u; ++rs) {
    const uint row = half_id * 2u + rs;
    sq[rs] = 0.0f;
    if (row < hc_count) {
      const float scale = 2.0f * sigmoid_f(inj_t[row]);
      __global float4* rr = tok + (ulong)row * (ulong)dim4;
      #pragma unroll
      for (uint k = 0u; k < 4u; ++k) {
        const uint i = l128 + k * 128u;
        if (i < dim4) {
          const float4 r = fma(yr[i], (float4)(scale), rr[i]);
          rr[i] = r;
          nreg[rs][k] = r;
          sq[rs] = fma(r.x, r.x, fma(r.y, r.y, fma(r.z, r.z, fma(r.w, r.w, sq[rs]))));
        }
      }
    }
  }

  float row_total[4];
  #pragma unroll
  for (uint row = 0u; row < 4u; ++row) {
    const uint sg_base = (row >> 1) * 8u;
    const float val = (row == half_id * 2u) ? sq[0]
                    : ((row == half_id * 2u + 1u) ? sq[1] : 0.0f);
    row_total[row] = (row < hc_count)
        ? hc_reduce_sum_8sg(val, &sg_sums[row][0], sg_base, sg_id, sg_lid)
        : 0.0f;
  }

  float local_max = 0.0f;
  #pragma unroll
  for (uint rs = 0u; rs < 2u; ++rs) {
    const uint row = half_id * 2u + rs;
    if (row < hc_count) {
      const float inv_rms = rsqrt(row_total[row] / (float)(dim4 * 4u) + eps);
      if (rms_inv != 0 && l128 == 0u) rms_inv[(ulong)t * (ulong)hc_count + row] = inv_rms;
      __global const float4* wr = w_norm4 + (ulong)row * (ulong)dim4;
      __global float4* orow = (x_norm4 != 0) ? (x_norm4 + tok_base + (ulong)row * (ulong)dim4) : 0;
      #pragma unroll
      for (uint k = 0u; k < 4u; ++k) {
        const uint i = l128 + k * 128u;
        if (i < dim4) {
          const float4 n = nreg[rs][k] * (inv_rms * wr[i]);
          nreg[rs][k] = n;
          if (orow != 0) orow[i] = n;
          local_max = fmax(local_max,
                           fmax(fmax(fabs(n.x), fabs(n.y)), fmax(fabs(n.z), fabs(n.w))));
        }
      }
    }
  }

  const float smax = sub_group_reduce_max(local_max);
  if (sg_lid == 0u) sg_max[sg_id] = smax;
  barrier(CLK_LOCAL_MEM_FENCE);
  float vmax = 0.0f;
  for (uint i = sg_lid; i < 16u; i += 16u) vmax = fmax(vmax, sg_max[i]);
  const float rmax = sub_group_reduce_max(vmax);
  if (lid == 0u) {
    a_scale[t] = (rmax > 0.0f) ? (rmax * (1.0f / 127.0f)) : 0.0f;
  }
  const float inv_scale = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;

  __global uint* dst = a_i8 + (ulong)t * (ulong)(hc_count * dim4);
  #pragma unroll
  for (uint rs = 0u; rs < 2u; ++rs) {
    const uint row = half_id * 2u + rs;
    if (row < hc_count) {
      #pragma unroll
      for (uint k = 0u; k < 4u; ++k) {
        const uint i = l128 + k * 128u;
        if (i < dim4) {
          dst[(ulong)row * (ulong)dim4 + (ulong)i] =
              as_uint(convert_char4_sat_rte(nreg[rs][k] * inv_scale));
        }
      }
    }
  }
}

// ============================================================================
// 5. v1.6 Ticket 04 — Fused M = 1..8 4-Stream Hyper-Connection Mix/Collapse
//    (+ Optional Post-Collapse RMSNorm & Per-Token Q8/INT8 Quant Prologue)
//
//    Eliminates intermediate `mixed_dev` DRAM writes/reads across all 80 HC
//    mixers per verify/decode step. When `apply_rms_norm == 0` (the 80 mixers
//    where pre-down `grouped_rms_norm` already normalized the 4 streams),
//    bypasses RMSNorm completely (zero `inv_rms` scaling, zero sum-of-squares
//    barriers) and writes `mixed_out` + optional row-wise symmetric Q8/INT8
//    activations directly from registers. Register-resident `float4 mreg[4]`
//    matches `rms_norm_f4_reg_kernel` (target: 0 GRF spills on arl-h, verified
//    via ocloc in Wave 2); every SLM helper ends with `barrier(CLK_LOCAL_MEM_FENCE)` (§3.4).
// ============================================================================

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hc_mix_collapse_rms_norm_f4_kernel(__global const float4* __restrict__ x_norm4,
                                                 __global const float4* __restrict__ gate4,
                                                 __global const float4* __restrict__ w_norm4,
                                                 __global float4* __restrict__ mixed_out4,
                                                 __global float4* __restrict__ normed_out4,
                                                 __global uint* __restrict__ a_i8_out,
                                                 __global float* __restrict__ a_scale_out,
                                                 uint T,
                                                 uint hc_count,
                                                 uint dim4,
                                                 float eps,
                                                 uint apply_rms_norm) {
  const uint t = get_group_id(0);
  const uint lid = get_local_id(0);  // 0..127 (8 x SG16)
  if (t >= T || hc_count == 0u || dim4 == 0u) return;

  __local float sg_buf[8];
  const float inv_hc = 1.0f / (float)hc_count;
  const ulong tok_base = (ulong)t * (ulong)hc_count * (ulong)dim4;
  __global float4* mrow = (mixed_out4 != 0) ? (mixed_out4 + (ulong)t * (ulong)dim4) : 0;
  __global float4* nrow = (normed_out4 != 0) ? (normed_out4 + (ulong)t * (ulong)dim4) : 0;
  const bool want_q8 = (a_i8_out != 0 && a_scale_out != 0);

  // Pass 1: 4-stream sigmoid collapse in registers (+ sum-of-squares if apply_rms_norm != 0,
  // or direct abs-max when bypassing post-collapse RMSNorm!)
  float4 mreg[4];
  float sq = 0.0f;
  float local_max = 0.0f;
  #pragma unroll
  for (uint k = 0u; k < 4u; ++k) {
    const uint i = lid + k * 128u;
    if (i < dim4) {
      float4 acc = (float4)(0.0f);
      for (uint s = 0u; s < hc_count; ++s) {
        const ulong idx = tok_base + (ulong)s * (ulong)dim4 + (ulong)i;
        const float4 xn = x_norm4[idx];
        const float4 g = gate4[idx];
        const float4 sg = (float4)(sigmoid_f(g.x), sigmoid_f(g.y), sigmoid_f(g.z), sigmoid_f(g.w));
        acc = fma(xn, sg, acc);
      }
      const float4 mv = acc * inv_hc;
      mreg[k] = mv;
      if (mrow != 0) mrow[i] = mv;
      if (apply_rms_norm != 0u) {
        sq = fma(mv.x, mv.x, fma(mv.y, mv.y, fma(mv.z, mv.z, fma(mv.w, mv.w, sq))));
      } else {
        if (nrow != 0) nrow[i] = mv;
        if (want_q8) {
          local_max = fmax(local_max,
                           fmax(fmax(fabs(mv.x), fabs(mv.y)), fmax(fabs(mv.z), fabs(mv.w))));
        }
      }
    }
  }

  // Pass 2 (optional): post-collapse RMSNorm in registers + abs-max for Q8 quant
  if (apply_rms_norm != 0u) {
    const float total = wg_reduce_sum_128_sg16(sq, sg_buf);
    const float inv_rms = rsqrt(total / (float)(dim4 * 4u) + eps);
    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
      const uint i = lid + k * 128u;
      if (i < dim4) {
        const float4 n = (w_norm4 != 0) ? (mreg[k] * (inv_rms * w_norm4[i])) : (mreg[k] * inv_rms);
        mreg[k] = n;
        if (nrow != 0) nrow[i] = n;
        if (want_q8) {
          local_max = fmax(local_max,
                           fmax(fmax(fabs(n.x), fabs(n.y)), fmax(fabs(n.z), fabs(n.w))));
        }
      }
    }
  }

  // Pass 3 (optional): per-token symmetric INT8/Q8 activation quantization prologue
  if (want_q8) {
    const float rmax = wg_reduce_max_128_sg16(local_max, sg_buf);
    if (lid == 0u) {
      a_scale_out[t] = (rmax > 0.0f) ? (rmax * (1.0f / 127.0f)) : 0.0f;
    }
    const float inv_scale = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
    __global uint* qrow = a_i8_out + (ulong)t * (ulong)dim4;
    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
      const uint i = lid + k * 128u;
      if (i < dim4) {
        qrow[i] = as_uint(convert_char4_sat_rte(mreg[k] * inv_scale));
      }
    }
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hc_mix_collapse_rms_norm_generic_kernel(__global const float* __restrict__ x_norm,
                                                      __global const float* __restrict__ gate,
                                                      __global const float* __restrict__ w_norm,
                                                      __global float* __restrict__ mixed_out,
                                                      __global float* __restrict__ normed_out,
                                                      __global char* __restrict__ a_i8_out,
                                                      __global float* __restrict__ a_scale_out,
                                                      uint T,
                                                      uint hc_count,
                                                      uint hidden_size,
                                                      float eps,
                                                      uint apply_rms_norm) {
  const uint t = get_group_id(0);
  const uint lid = get_local_id(0);  // 0..63 (4 x SG16)
  if (t >= T || hc_count == 0u || hidden_size == 0u) return;

  __local float sg_buf[4];
  const float inv_hc = 1.0f / (float)hc_count;
  const ulong flat = (ulong)hc_count * (ulong)hidden_size;
  const ulong tok_base = (ulong)t * flat;
  __global float* mrow = (mixed_out != 0) ? (mixed_out + (ulong)t * (ulong)hidden_size) : 0;
  __global float* nrow = (normed_out != 0) ? (normed_out + (ulong)t * (ulong)hidden_size) : 0;
  const bool want_q8 = (a_i8_out != 0 && a_scale_out != 0);

  float sq = 0.0f;
  float local_max = 0.0f;
  for (uint d = lid; d < hidden_size; d += 64u) {
    float acc = 0.0f;
    for (uint s = 0u; s < hc_count; ++s) {
      const ulong idx = tok_base + (ulong)s * (ulong)hidden_size + (ulong)d;
      acc = fma(x_norm[idx], sigmoid_f(gate[idx]), acc);
    }
    const float mv = acc * inv_hc;
    if (mrow != 0) mrow[d] = mv;
    if (apply_rms_norm != 0u) {
      sq = fma(mv, mv, sq);
    } else {
      if (nrow != 0) nrow[d] = mv;
      if (want_q8) local_max = fmax(local_max, fabs(mv));
    }
  }

  float inv_rms = 1.0f;
  if (apply_rms_norm != 0u) {
    const float total = wg_reduce_sum_64_sg16(sq, sg_buf);
    inv_rms = rsqrt(total / (float)hidden_size + eps);
    for (uint d = lid; d < hidden_size; d += 64u) {
      float acc = 0.0f;
      for (uint s = 0u; s < hc_count; ++s) {
        const ulong idx = tok_base + (ulong)s * (ulong)hidden_size + (ulong)d;
        acc = fma(x_norm[idx], sigmoid_f(gate[idx]), acc);
      }
      const float mv = acc * inv_hc;
      const float nv = (w_norm != 0) ? (mv * (inv_rms * w_norm[d])) : (mv * inv_rms);
      if (nrow != 0) nrow[d] = nv;
      if (want_q8) local_max = fmax(local_max, fabs(nv));
    }
  }

  if (want_q8) {
    const float rmax = wg_reduce_max_64_sg16(local_max, sg_buf);
    if (lid == 0u) {
      a_scale_out[t] = (rmax > 0.0f) ? (rmax * (1.0f / 127.0f)) : 0.0f;
    }
    const float inv_scale = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
    __global char* qrow = a_i8_out + (ulong)t * (ulong)hidden_size;
    for (uint d = lid; d < hidden_size; d += 64u) {
      float acc = 0.0f;
      for (uint s = 0u; s < hc_count; ++s) {
        const ulong idx = tok_base + (ulong)s * (ulong)hidden_size + (ulong)d;
        acc = fma(x_norm[idx], sigmoid_f(gate[idx]), acc);
      }
      const float mv = acc * inv_hc;
      const float nv = (apply_rms_norm != 0u)
                           ? ((w_norm != 0) ? (mv * (inv_rms * w_norm[d])) : (mv * inv_rms))
                           : mv;
      const char4 q4 = convert_char4_sat_rte((float4)(nv * inv_scale, 0.0f, 0.0f, 0.0f));
      qrow[d] = q4.x;
    }
  }
}
