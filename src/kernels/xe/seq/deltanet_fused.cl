#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable

inline float sigmoid_f(float x) {
  return 1.0f / (1.0f + exp(-x));
}

inline float silu_f(float x) {
  return x * sigmoid_f(x);
}

inline float softplus_f(float x) {
  return (x > 20.0f) ? x : log1p(exp(x));
}

inline float wg_reduce_sum_32_sg16(float val, __local float* sg_sums) {
  val = sub_group_reduce_add(val);
  const uint sg_id = get_sub_group_id();
  const uint sg_lid = get_sub_group_local_id();
  if (sg_lid == 0u) sg_sums[sg_id] = val;
  barrier(CLK_LOCAL_MEM_FENCE);
  return sg_sums[0] + sg_sums[1];
}

inline float wg_reduce_sum_64_sg16(float val, __local float* sg_sums) {
  val = sub_group_reduce_add(val);
  const uint sg_id = get_sub_group_id();
  const uint sg_lid = get_sub_group_local_id();
  if (sg_lid == 0u) sg_sums[sg_id] = val;
  barrier(CLK_LOCAL_MEM_FENCE);
  const float partial = (sg_lid < 4u) ? sg_sums[sg_lid] : 0.0f;
  return sub_group_reduce_add(partial);
}

// ============================================================================
// 1. Prep Gates (g_d = softplus(a + dt_bias) * ssm_a, beta = sigmoid(b))
// ============================================================================

__kernel void deltanet_prep_gates_kernel(__global const float* beta_alpha,
                                         __global const float* dt_bias,
                                         __global const float* ssm_a,
                                         __global float* g_d_out,
                                         __global float* beta_out,
                                         __global float* debug_softplus_out,
                                         uint T,
                                         uint num_v_heads,
                                         uint beta_offset,
                                         uint alpha_offset,
                                         uint src_stride) {
  const uint hv = get_global_id(0);
  const uint t = get_global_id(1);
  if (hv >= num_v_heads || t >= T) return;
  const ulong src_base = (ulong)t * (ulong)src_stride;
  const ulong dst_idx = (ulong)t * (ulong)num_v_heads + (ulong)hv;
  const float b_raw = beta_alpha[src_base + (ulong)(beta_offset + hv)];
  const float a_raw = beta_alpha[src_base + (ulong)(alpha_offset + hv)];
  const float sp = softplus_f(a_raw + dt_bias[hv]);
  if (debug_softplus_out != 0) debug_softplus_out[dst_idx] = sp;
  g_d_out[dst_idx] = sp * ssm_a[hv];
  beta_out[dst_idx] = sigmoid_f(b_raw);
}

// ============================================================================
// 2. Register-Buffered Causal Conv1d (kernel=4, [oldest..newest]) + SiLU
// ============================================================================

__kernel void causal_conv1d_silu_k4_kernel(__global const float* x,
                                           uint x_stride,
                                           __global const float* w_conv,
                                           __global float* raw_out,
                                           __global float* silu_out,
                                           __global float* conv_state,
                                           uint conv_pos,
                                           uint T,
                                           uint channels) {
  const uint c = get_global_id(0);
  if (c >= channels) return;

  const float4 wc = vload4(c, w_conv);  // [oldest=t-3, t-2, t-1, current=t]
  const uint p0 = conv_pos % 3u;
  const uint p1 = (p0 == 2u) ? 0u : (p0 + 1u);
  const uint p2 = (p1 == 2u) ? 0u : (p1 + 1u);

  float h0 = conv_state[(ulong)p0 * (ulong)channels + (ulong)c];
  float h1 = conv_state[(ulong)p1 * (ulong)channels + (ulong)c];
  float h2 = conv_state[(ulong)p2 * (ulong)channels + (ulong)c];

  for (uint t = 0; t < T; ++t) {
    const float cur = x[(ulong)t * (ulong)x_stride + (ulong)c];
    const float acc = fma(wc.w, cur, fma(wc.z, h2, fma(wc.y, h1, wc.x * h0)));
    const ulong oidx = (ulong)t * (ulong)channels + (ulong)c;
    if (raw_out != 0) raw_out[oidx] = acc;
    silu_out[oidx] = silu_f(acc);
    h0 = h1;
    h1 = h2;
    h2 = cur;
  }

  const uint e0 = (conv_pos + T) % 3u;
  const uint e1 = (e0 == 2u) ? 0u : (e0 + 1u);
  const uint e2 = (e1 == 2u) ? 0u : (e1 + 1u);
  conv_state[(ulong)e0 * (ulong)channels + (ulong)c] = h0;
  conv_state[(ulong)e1 * (ulong)channels + (ulong)c] = h1;
  conv_state[(ulong)e2 * (ulong)channels + (ulong)c] = h2;
}

// Ticket 45a: Tree-parent-walk causal conv1d (k=4, d=1, [oldest..newest] tap order) + SiLU.
// Reads `conv_state` strictly read-only (`__global const float*`) when ancestor walk steps above
// root node `0` (or hits a padded dummy root `pn >= cur_n`), leaving `conv_state` untouched for
// post-verify `conv1d_ring_tree_commit_kernel`.
// Mutable args: 6 = conv_pos, 9 = parent_lo, 10 = parent_hi.
__kernel void causal_conv1d_silu_tree_k4_kernel(__global const float* x,
                                                uint x_stride,
                                                __global const float* w_conv,
                                                __global float* raw_out,
                                                __global float* silu_out,
                                                __global const float* conv_state,
                                                uint conv_pos,
                                                uint B,
                                                uint channels,
                                                uint parent_lo,
                                                uint parent_hi) {
  const uint c = get_global_id(0);
  if (c >= channels) return;

  const float4 wc = vload4(c, w_conv);  // [oldest=t-3, t-2, t-1, current=t]
  const uint p0 = conv_pos % 3u;
  const uint p1_ring = (p0 == 2u) ? 0u : (p0 + 1u);
  const uint p2_ring = (p1_ring == 2u) ? 0u : (p1_ring + 1u);
  const float r0 = conv_state[(ulong)p0 * (ulong)channels + (ulong)c];       // pos0 - 3
  const float r1 = conv_state[(ulong)p1_ring * (ulong)channels + (ulong)c];  // pos0 - 2
  const float r2 = conv_state[(ulong)p2_ring * (ulong)channels + (ulong)c];  // pos0 - 1

  // Cache rows 0..7 in scalar registers as they stream in (zero private arrays -> 0 private_size,
  // eliminating up to 4x redundant global `x` re-reads across all 30 DeltaNet layers for B <= 8!).
  float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
  float x4 = 0.0f, x5 = 0.0f, x6 = 0.0f, x7 = 0.0f;

#define DN_CONV_LOAD_CACHED_X(IDX)                                                            \
  (((IDX) < 8u)                                                                               \
       ? (((IDX) < 4u) ? (((IDX) < 2u) ? (((IDX) == 0u) ? x0 : x1) : (((IDX) == 2u) ? x2 : x3))\
                       : (((IDX) < 6u) ? (((IDX) == 4u) ? x4 : x5) : (((IDX) == 6u) ? x6 : x7)))\
       : x[(ulong)(IDX) * (ulong)x_stride + (ulong)c])

  for (uint t = 0u; t < B; ++t) {
    const float cur = x[(ulong)t * (ulong)x_stride + (ulong)c];
    if (t == 0u) x0 = cur;
    else if (t == 1u) x1 = cur;
    else if (t == 2u) x2 = cur;
    else if (t == 3u) x3 = cur;
    else if (t == 4u) x4 = cur;
    else if (t == 5u) x5 = cur;
    else if (t == 6u) x6 = cur;
    else if (t == 7u) x7 = cur;

    // Lag 1 (wc.z)
    float tap1 = r2;
    uint p1 = 0xFu;
    if (t > 0u) {
      p1 = (((t < 8u) ? parent_lo : parent_hi) >> (4u * (t & 7u))) & 0xFu;
      if (p1 < t) {
        tap1 = DN_CONV_LOAD_CACHED_X(p1);
      }
    }

    // Lag 2 (wc.y)
    float tap2 = r1;
    uint p2 = 0xFu;
    if (t > 0u && p1 < t) {
      if (p1 == 0u) {
        tap2 = r2;
      } else {
        p2 = (((p1 < 8u) ? parent_lo : parent_hi) >> (4u * (p1 & 7u))) & 0xFu;
        tap2 = (p2 < p1) ? DN_CONV_LOAD_CACHED_X(p2) : r2;
      }
    }

    // Lag 3 (wc.x)
    float tap3 = r0;
    if (t > 0u && p1 < t) {
      if (p1 == 0u) {
        tap3 = r1;
      } else if (p2 < p1) {
        if (p2 == 0u) {
          tap3 = r2;
        } else {
          const uint p3 = (((p2 < 8u) ? parent_lo : parent_hi) >> (4u * (p2 & 7u))) & 0xFu;
          tap3 = (p3 < p2) ? DN_CONV_LOAD_CACHED_X(p3) : r2;
        }
      } else {
        tap3 = r1;
      }
    }

    const float acc = fma(wc.w, cur, fma(wc.z, tap1, fma(wc.y, tap2, wc.x * tap3)));
    const ulong oidx = (ulong)t * (ulong)channels + (ulong)c;
    if (raw_out != 0) raw_out[oidx] = acc;
    silu_out[oidx] = silu_f(acc);
  }
#undef DN_CONV_LOAD_CACHED_X
}

__kernel void causal_conv1d_silu_generic_kernel(__global const float* x,
                                                uint x_stride,
                                                __global const float* w_conv,
                                                __global float* raw_out,
                                                __global float* silu_out,
                                                __global float* conv_state,
                                                uint conv_pos,
                                                uint T,
                                                uint channels,
                                                uint kernel_size) {
  const uint c = get_global_id(0);
  if (c >= channels) return;
  const uint hist_len = (kernel_size > 1u) ? (kernel_size - 1u) : 0u;
  __global const float* wc = w_conv + (ulong)c * (ulong)kernel_size;

  uint pos = conv_pos;
  for (uint t = 0; t < T; ++t) {
    const float cur = x[(ulong)t * (ulong)x_stride + (ulong)c];
    float acc = wc[kernel_size - 1u] * cur;
    for (uint k = 0; k + 1u < kernel_size; ++k) {
      const uint lag = kernel_size - 1u - k;
      const uint slot = (pos + hist_len - lag) % hist_len;
      acc = fma(wc[k], conv_state[(ulong)slot * (ulong)channels + (ulong)c], acc);
    }
    const ulong oidx = (ulong)t * (ulong)channels + (ulong)c;
    if (raw_out != 0) raw_out[oidx] = acc;
    silu_out[oidx] = silu_f(acc);
    if (hist_len > 0u) {
      conv_state[(ulong)pos * (ulong)channels + (ulong)c] = cur;
      pos = (pos + 1u) % hist_len;
    }
  }
}

// ============================================================================
// 3. Split & Exact Per-Head L2 Norm (register-cached float4 fast path)
// ============================================================================

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void deltanet_split_l2_norm_f4_kernel(__global const float4* qkv_conv4,
                                               __global float4* q_out4,
                                               __global float4* k_out4,
                                               __global float4* v_out4,
                                               uint T,
                                               uint num_k_heads,
                                               uint head_k_dim4,
                                               uint num_v_heads,
                                               uint head_v_dim4,
                                               float eps) {
  const uint wg = get_group_id(0);
  const uint lid = get_local_id(0);
  const uint k_dim4 = num_k_heads * head_k_dim4;
  const uint v_dim4 = num_v_heads * head_v_dim4;
  const uint conv_ch4 = 2u * k_dim4 + v_dim4;

  __local float sg_sums[2];
  const uint tk = T * num_k_heads;
  if (wg < 2u * tk) {
    const uint is_k = (wg >= tk) ? 1u : 0u;
    const uint local_wg = is_k ? (wg - tk) : wg;
    const uint t = local_wg / num_k_heads;
    const uint h = local_wg % num_k_heads;
    __global const float4* src =
        qkv_conv4 + (ulong)t * (ulong)conv_ch4 + (ulong)(is_k * k_dim4 + h * head_k_dim4);
    __global float4* dst =
        (is_k ? k_out4 : q_out4) + (ulong)t * (ulong)k_dim4 + (ulong)(h * head_k_dim4);

    float4 vreg = (lid < head_k_dim4) ? src[lid] : (float4)(0.0f);
    float sq = fma(vreg.x, vreg.x, fma(vreg.y, vreg.y, fma(vreg.z, vreg.z, vreg.w * vreg.w)));
    for (uint i = lid + 32u; i < head_k_dim4; i += 32u) {
      const float4 v = src[i];
      sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sq))));
    }
    const float total = wg_reduce_sum_32_sg16(sq, sg_sums);
    const float inv = rsqrt(total + eps);
    if (lid < head_k_dim4) dst[lid] = vreg * inv;
    for (uint i = lid + 32u; i < head_k_dim4; i += 32u) {
      dst[i] = src[i] * inv;
    }
  } else {
    const uint local_wg = wg - 2u * tk;
    const uint t = local_wg / num_v_heads;
    const uint h = local_wg % num_v_heads;
    if (t >= T) return;
    __global const float4* src =
        qkv_conv4 + (ulong)t * (ulong)conv_ch4 + (ulong)(2u * k_dim4 + h * head_v_dim4);
    __global float4* dst = v_out4 + (ulong)t * (ulong)v_dim4 + (ulong)(h * head_v_dim4);
    for (uint i = lid; i < head_v_dim4; i += 32u) {
      dst[i] = src[i];
    }
  }
}

// ============================================================================
// 4a. Ultra-Fast Float4 Recurrent Kernel (WG = 16 = 1 subgroup, float4 along dv!)
//     64 WGs for 35B-A3B (32 v-heads * 2 tiles of 64 dv cols = 16 lanes * float4)
//     Only 1 KiB SLM (lq, lk), ZERO WG barriers (sub_group_barrier only!),
//     READ-ONLY Pass 1, SINGLE global write of S in Pass 2!
// ============================================================================

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void deltanet_recurrent_f4_kernel(__global const float* q,
                                           __global const float* k,
                                           __global const float4* v4,
                                           __global const float* g_d,
                                           __global const float* beta,
                                           __global float4* state4,
                                           __global float4* out4,
                                           uint T,
                                           uint num_k_heads,
                                           uint head_k_dim,
                                           uint num_v_heads,
                                           uint head_v_dim4) {
  const uint tiles_per_head = head_v_dim4 >> 4;  // (head_v_dim / 4) / 16
  const uint wg = get_group_id(0);
  const uint hv = wg / tiles_per_head;
  const uint tile = wg % tiles_per_head;
  const uint lane = get_local_id(0);  // 0..15 (1 subgroup!)
  if (hv >= num_v_heads) return;

  const uint dv4 = tile * 16u + lane;
  const uint hk = hv % num_k_heads;
  const uint k_dim = num_k_heads * head_k_dim;
  const uint v_dim4 = num_v_heads * head_v_dim4;
  const float scale = rsqrt((float)(head_v_dim4 * 4u));

  __local float lq[128];
  __local float lk[128];
  __local float lS[112 * 16];
  __global float4* S4 = state4 + (ulong)hv * (ulong)head_k_dim * (ulong)head_v_dim4;

  if (T == 0u) return;

  // T38 (#5D): Single-DRAM-read + single-DRAM-write fast path for production head_k_dim == 128.
  // Sub-tiles the WG's 64 dv columns into 4 unit-stride 16-lane cachelines:
  //   - dk = 0..15 held in register-resident float4 s_reg[4] (16 floats/lane = 32 GRFs, 0 spills on arl-h!)
  //   - dk = 16..127 held in bank-conflict-free SLM lS[112 * 16] (7 KiB + 1 KiB lq/lk = 8 KiB/WG,
  //     8 WGs/Xe-core -> 64 WGs full single-wave residency on Arc 140T)
  // Preserves exact sequential dk = 0..127 FMA order (0-ULP bitwise parity).
  // v15 T02: this scalarized 4-sub-tile path is decode-only (T == 1, where it saves 6x state DRAM
  // reads). At T > 1 (MTP verify / replay) it was 2.13x slower than the v1.1 multi-pass float4
  // loop below (7.49 ms vs 3.52 ms, dn_recurrent), so T > 1 falls through to that bit-identical loop.
  if (head_k_dim == 128u && T == 1u) {
    const uint head_v_dim = head_v_dim4 << 2;
    __global float* S = (__global float*)S4;
    __global const float* v_f = (__global const float*)v4;
    __global float* out_f = (__global float*)out4;

    __global const float* qh = q + (ulong)(hk * 128u);
    __global const float* kh = k + (ulong)(hk * 128u);
    for (uint dk = lane; dk < 128u; dk += 16u) {
      lq[dk] = qh[dk];
      lk[dk] = kh[dk];
    }
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);

    const float decay = exp(g_d[(ulong)hv]);
    const float b_val = beta[(ulong)hv];

    for (uint sub = 0u; sub < 4u; ++sub) {
      const uint dv = (tile << 6) + (sub << 4) + lane;
      const float v_val = v_f[(ulong)hv * (ulong)head_v_dim + (ulong)dv];

      float4 s_reg[4];
      float sk_raw = 0.0f;

      #pragma unroll
      for (uint r = 0u; r < 4u; ++r) {
        const uint dk0 = r << 2;
        const float s0 = S[(ulong)(dk0 + 0u) * (ulong)head_v_dim + (ulong)dv];
        const float s1 = S[(ulong)(dk0 + 1u) * (ulong)head_v_dim + (ulong)dv];
        const float s2 = S[(ulong)(dk0 + 2u) * (ulong)head_v_dim + (ulong)dv];
        const float s3 = S[(ulong)(dk0 + 3u) * (ulong)head_v_dim + (ulong)dv];
        s_reg[r].x = s0;
        s_reg[r].y = s1;
        s_reg[r].z = s2;
        s_reg[r].w = s3;
        sk_raw = fma(s0, lk[dk0 + 0u], sk_raw);
        sk_raw = fma(s1, lk[dk0 + 1u], sk_raw);
        sk_raw = fma(s2, lk[dk0 + 2u], sk_raw);
        sk_raw = fma(s3, lk[dk0 + 3u], sk_raw);
      }

      for (uint row = 0u; row < 112u; row += 4u) {
        const uint dk0 = 16u + row;
        const float s0 = S[(ulong)(dk0 + 0u) * (ulong)head_v_dim + (ulong)dv];
        const float s1 = S[(ulong)(dk0 + 1u) * (ulong)head_v_dim + (ulong)dv];
        const float s2 = S[(ulong)(dk0 + 2u) * (ulong)head_v_dim + (ulong)dv];
        const float s3 = S[(ulong)(dk0 + 3u) * (ulong)head_v_dim + (ulong)dv];
        lS[(row + 0u) * 16u + lane] = s0;
        lS[(row + 1u) * 16u + lane] = s1;
        lS[(row + 2u) * 16u + lane] = s2;
        lS[(row + 3u) * 16u + lane] = s3;
        sk_raw = fma(s0, lk[dk0 + 0u], sk_raw);
        sk_raw = fma(s1, lk[dk0 + 1u], sk_raw);
        sk_raw = fma(s2, lk[dk0 + 2u], sk_raw);
        sk_raw = fma(s3, lk[dk0 + 3u], sk_raw);
      }

      const float delta = (v_val - sk_raw * decay) * b_val;
      float sq = 0.0f;

      #pragma unroll
      for (uint r = 0u; r < 4u; ++r) {
        const uint dk0 = r << 2;
        const float s0 = fma(lk[dk0 + 0u], delta, s_reg[r].x * decay);
        const float s1 = fma(lk[dk0 + 1u], delta, s_reg[r].y * decay);
        const float s2 = fma(lk[dk0 + 2u], delta, s_reg[r].z * decay);
        const float s3 = fma(lk[dk0 + 3u], delta, s_reg[r].w * decay);
        S[(ulong)(dk0 + 0u) * (ulong)head_v_dim + (ulong)dv] = s0;
        S[(ulong)(dk0 + 1u) * (ulong)head_v_dim + (ulong)dv] = s1;
        S[(ulong)(dk0 + 2u) * (ulong)head_v_dim + (ulong)dv] = s2;
        S[(ulong)(dk0 + 3u) * (ulong)head_v_dim + (ulong)dv] = s3;
        sq = fma(s0, lq[dk0 + 0u], sq);
        sq = fma(s1, lq[dk0 + 1u], sq);
        sq = fma(s2, lq[dk0 + 2u], sq);
        sq = fma(s3, lq[dk0 + 3u], sq);
      }

      for (uint row = 0u; row < 112u; row += 4u) {
        const uint dk0 = 16u + row;
        const float s0 = fma(lk[dk0 + 0u], delta, lS[(row + 0u) * 16u + lane] * decay);
        const float s1 = fma(lk[dk0 + 1u], delta, lS[(row + 1u) * 16u + lane] * decay);
        const float s2 = fma(lk[dk0 + 2u], delta, lS[(row + 2u) * 16u + lane] * decay);
        const float s3 = fma(lk[dk0 + 3u], delta, lS[(row + 3u) * 16u + lane] * decay);
        S[(ulong)(dk0 + 0u) * (ulong)head_v_dim + (ulong)dv] = s0;
        S[(ulong)(dk0 + 1u) * (ulong)head_v_dim + (ulong)dv] = s1;
        S[(ulong)(dk0 + 2u) * (ulong)head_v_dim + (ulong)dv] = s2;
        S[(ulong)(dk0 + 3u) * (ulong)head_v_dim + (ulong)dv] = s3;
        sq = fma(s0, lq[dk0 + 0u], sq);
        sq = fma(s1, lq[dk0 + 1u], sq);
        sq = fma(s2, lq[dk0 + 2u], sq);
        sq = fma(s3, lq[dk0 + 3u], sq);
      }

      out_f[(ulong)hv * (ulong)head_v_dim + (ulong)dv] = sq * scale;
    }
    return;
  }

  for (uint t = 0; t < T; ++t) {
    __global const float* qh = q + (ulong)t * (ulong)k_dim + (ulong)(hk * head_k_dim);
    __global const float* kh = k + (ulong)t * (ulong)k_dim + (ulong)(hk * head_k_dim);
    for (uint dk = lane; dk < head_k_dim; dk += 16u) {
      lq[dk] = qh[dk];
      lk[dk] = kh[dk];
    }
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);

    const float decay = exp(g_d[(ulong)t * (ulong)num_v_heads + (ulong)hv]);
    const float b_val = beta[(ulong)t * (ulong)num_v_heads + (ulong)hv];
    const float4 v_val = v4[(ulong)t * (ulong)v_dim4 + (ulong)hv * (ulong)head_v_dim4 + (ulong)dv4];

    // Pass 1 (READ-ONLY!): compute sk_raw = (S^T k)[dv..dv+3], zero writes!
    float4 sk_raw = (float4)(0.0f);
    uint dk = 0;
    for (; dk + 3u < head_k_dim; dk += 4u) {
      sk_raw = fma(S4[(ulong)(dk + 0u) * (ulong)head_v_dim4 + (ulong)dv4], (float4)(lk[dk + 0u]), sk_raw);
      sk_raw = fma(S4[(ulong)(dk + 1u) * (ulong)head_v_dim4 + (ulong)dv4], (float4)(lk[dk + 1u]), sk_raw);
      sk_raw = fma(S4[(ulong)(dk + 2u) * (ulong)head_v_dim4 + (ulong)dv4], (float4)(lk[dk + 2u]), sk_raw);
      sk_raw = fma(S4[(ulong)(dk + 3u) * (ulong)head_v_dim4 + (ulong)dv4], (float4)(lk[dk + 3u]), sk_raw);
    }
    for (; dk < head_k_dim; ++dk) {
      sk_raw = fma(S4[(ulong)dk * (ulong)head_v_dim4 + (ulong)dv4], (float4)(lk[dk]), sk_raw);
    }

    const float4 delta = (v_val - sk_raw * decay) * b_val;
    const float4 dec4 = (float4)(decay);

    // Pass 2 (SINGLE WRITE!): S = S*decay + k*delta^T and sq = (S^T q)
    float4 sq = (float4)(0.0f);
    dk = 0;
    for (; dk + 3u < head_k_dim; dk += 4u) {
      const ulong i0 = (ulong)(dk + 0u) * (ulong)head_v_dim4 + (ulong)dv4;
      const ulong i1 = (ulong)(dk + 1u) * (ulong)head_v_dim4 + (ulong)dv4;
      const ulong i2 = (ulong)(dk + 2u) * (ulong)head_v_dim4 + (ulong)dv4;
      const ulong i3 = (ulong)(dk + 3u) * (ulong)head_v_dim4 + (ulong)dv4;
      const float4 s0 = fma((float4)(lk[dk + 0u]), delta, S4[i0] * dec4);
      const float4 s1 = fma((float4)(lk[dk + 1u]), delta, S4[i1] * dec4);
      const float4 s2 = fma((float4)(lk[dk + 2u]), delta, S4[i2] * dec4);
      const float4 s3 = fma((float4)(lk[dk + 3u]), delta, S4[i3] * dec4);
      S4[i0] = s0;
      S4[i1] = s1;
      S4[i2] = s2;
      S4[i3] = s3;
      sq = fma(s0, (float4)(lq[dk + 0u]), sq);
      sq = fma(s1, (float4)(lq[dk + 1u]), sq);
      sq = fma(s2, (float4)(lq[dk + 2u]), sq);
      sq = fma(s3, (float4)(lq[dk + 3u]), sq);
    }
    for (; dk < head_k_dim; ++dk) {
      const ulong idx = (ulong)dk * (ulong)head_v_dim4 + (ulong)dv4;
      const float4 sv = fma((float4)(lk[dk]), delta, S4[idx] * dec4);
      S4[idx] = sv;
      sq = fma(sv, (float4)(lq[dk]), sq);
    }

    out4[(ulong)t * (ulong)v_dim4 + (ulong)hv * (ulong)head_v_dim4 + (ulong)dv4] = sq * scale;
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
  }
}

// ============================================================================
// 4a-v2. Ticket 13: 64-lane scalar streaming recurrent kernel (bit-identical to 4a)
//        64 WGs x 64 threads (4 x SG16, one scalar dv column per lane) = 4x occupancy.
//        SLM = 2.5 KiB/WG (q double-buffered, k triple-buffered, 1 WG barrier/token).
//        S streams from L3; for T > 1 token t+1's pass 1 is fused into token t's pass 2
//        (sk_{t+1} = sum_dk S'[dk,dv] * k_{t+1}[dk] in the same dk=0..head_k_dim-1 order),
//        cutting state passes from 2T reads + T writes to (T+1) reads + T writes.
//        Per-element FMA operand order is identical to deltanet_recurrent_f4_kernel.
// ============================================================================

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void deltanet_recurrent_f4_v2_kernel(__global const float* q,
                                               __global const float* k,
                                               __global const float4* v4,
                                               __global const float* g_d,
                                               __global const float* beta,
                                               __global float4* state4,
                                               __global float4* out4,
                                               uint T,
                                               uint num_k_heads,
                                               uint head_k_dim,
                                               uint num_v_heads,
                                               uint head_v_dim4) {
  const uint tiles_per_head = head_v_dim4 >> 4;  // head_v_dim / 64
  const uint wg = get_group_id(0);
  const uint hv = wg / tiles_per_head;
  const uint tile = wg % tiles_per_head;
  const uint lid = get_local_id(0);  // 0..63 (4 subgroups)
  if (hv >= num_v_heads || T == 0u) return;

  const uint head_v_dim = head_v_dim4 << 2;
  const uint dv = (tile << 6) + lid;
  const uint hk = hv % num_k_heads;
  const uint k_dim = num_k_heads * head_k_dim;
  const uint v_dim = num_v_heads * head_v_dim;
  const float scale = rsqrt((float)(head_v_dim4 * 4u));

  __local float lq[2][128];
  __local float lk[3][128];

  const ulong S_base = (ulong)hv * (ulong)head_k_dim * (ulong)head_v_dim;
  __global const float* S_rd = (__global const float*)state4 + S_base;
  __global float* S_wr = (__global float*)state4 + S_base;
  __global const float* v_f = (__global const float*)v4;
  __global float* out_f = (__global float*)out4;

  // Preload q_0, k_0 and (when T > 1) k_1.
  {
    __global const float* qh0 = q + (ulong)(hk * head_k_dim);
    __global const float* kh0 = k + (ulong)(hk * head_k_dim);
    for (uint dk = lid; dk < head_k_dim; dk += 64u) {
      lq[0][dk] = qh0[dk];
      lk[0][dk] = kh0[dk];
    }
    if (T > 1u) {
      __global const float* kh1 = k + (ulong)k_dim + (ulong)(hk * head_k_dim);
      for (uint dk = lid; dk < head_k_dim; dk += 64u) {
        lk[1][dk] = kh1[dk];
      }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Pass 1 for token 0: sk_0 = sum_dk S_0[dk][dv] * k_0[dk] (exact sequential dk order).
  float sk = 0.0f;
  {
    uint dk = 0u;
    for (; dk + 3u < head_k_dim; dk += 4u) {
      sk = fma(S_rd[(ulong)(dk + 0u) * (ulong)head_v_dim + (ulong)dv], lk[0][dk + 0u], sk);
      sk = fma(S_rd[(ulong)(dk + 1u) * (ulong)head_v_dim + (ulong)dv], lk[0][dk + 1u], sk);
      sk = fma(S_rd[(ulong)(dk + 2u) * (ulong)head_v_dim + (ulong)dv], lk[0][dk + 2u], sk);
      sk = fma(S_rd[(ulong)(dk + 3u) * (ulong)head_v_dim + (ulong)dv], lk[0][dk + 3u], sk);
    }
    for (; dk < head_k_dim; ++dk) {
      sk = fma(S_rd[(ulong)dk * (ulong)head_v_dim + (ulong)dv], lk[0][dk], sk);
    }
  }

  uint qi = 0u;
  uint ki = 0u;
  for (uint t = 0u; t < T; ++t) {
    const uint qi_next = qi ^ 1u;
    const uint ki_next = (ki == 2u) ? 0u : (ki + 1u);
    const uint ki_next2 = (ki_next == 2u) ? 0u : (ki_next + 1u);

    // Prefetch q_{t+1} and k_{t+2} into buffers unused by this token's pass 2; the barrier at
    // the end of the iteration publishes them and retires the old buffers before reuse.
    if (t + 1u < T) {
      __global const float* qh = q + (ulong)(t + 1u) * (ulong)k_dim + (ulong)(hk * head_k_dim);
      for (uint dk = lid; dk < head_k_dim; dk += 64u) {
        lq[qi_next][dk] = qh[dk];
      }
      if (t + 2u < T) {
        __global const float* kh = k + (ulong)(t + 2u) * (ulong)k_dim + (ulong)(hk * head_k_dim);
        for (uint dk = lid; dk < head_k_dim; dk += 64u) {
          lk[ki_next2][dk] = kh[dk];
        }
      }
    }

    const float decay = exp(g_d[(ulong)t * (ulong)num_v_heads + (ulong)hv]);
    const float b_val = beta[(ulong)t * (ulong)num_v_heads + (ulong)hv];
    const float v_val = v_f[(ulong)t * (ulong)v_dim + (ulong)hv * (ulong)head_v_dim + (ulong)dv];
    const float delta = (v_val - sk * decay) * b_val;

    // Pass 2: S = fma(k_t, delta, S * decay), sq = (S^T q_t), and (if t+1 < T)
    // sk_{t+1} = (S'^T k_{t+1}) accumulated in the same dk order as token t+1's pass 1.
    float sq = 0.0f;
    float sk_next = 0.0f;
    const uint has_next = (t + 1u < T) ? 1u : 0u;
    uint dk = 0u;
    for (; dk + 3u < head_k_dim; dk += 4u) {
      const ulong i0 = (ulong)(dk + 0u) * (ulong)head_v_dim + (ulong)dv;
      const ulong i1 = (ulong)(dk + 1u) * (ulong)head_v_dim + (ulong)dv;
      const ulong i2 = (ulong)(dk + 2u) * (ulong)head_v_dim + (ulong)dv;
      const ulong i3 = (ulong)(dk + 3u) * (ulong)head_v_dim + (ulong)dv;
      const float s0 = fma(lk[ki][dk + 0u], delta, S_rd[i0] * decay);
      const float s1 = fma(lk[ki][dk + 1u], delta, S_rd[i1] * decay);
      const float s2 = fma(lk[ki][dk + 2u], delta, S_rd[i2] * decay);
      const float s3 = fma(lk[ki][dk + 3u], delta, S_rd[i3] * decay);
      S_wr[i0] = s0;
      S_wr[i1] = s1;
      S_wr[i2] = s2;
      S_wr[i3] = s3;
      sq = fma(s0, lq[qi][dk + 0u], sq);
      sq = fma(s1, lq[qi][dk + 1u], sq);
      sq = fma(s2, lq[qi][dk + 2u], sq);
      sq = fma(s3, lq[qi][dk + 3u], sq);
      if (has_next != 0u) {
        sk_next = fma(s0, lk[ki_next][dk + 0u], sk_next);
        sk_next = fma(s1, lk[ki_next][dk + 1u], sk_next);
        sk_next = fma(s2, lk[ki_next][dk + 2u], sk_next);
        sk_next = fma(s3, lk[ki_next][dk + 3u], sk_next);
      }
    }
    for (; dk < head_k_dim; ++dk) {
      const ulong idx = (ulong)dk * (ulong)head_v_dim + (ulong)dv;
      const float sv = fma(lk[ki][dk], delta, S_rd[idx] * decay);
      S_wr[idx] = sv;
      sq = fma(sv, lq[qi][dk], sq);
      if (has_next != 0u) {
        sk_next = fma(sv, lk[ki_next][dk], sk_next);
      }
    }

    out_f[(ulong)t * (ulong)v_dim + (ulong)hv * (ulong)head_v_dim + (ulong)dv] = sq * scale;
    sk = sk_next;
    qi = qi_next;
    ki = ki_next;
    if (t + 1u < T) {
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }
}

// ============================================================================
// 4b. SLM-Cached Tiled Recurrent Kernel (2 <= T <= 16, DV_TILE = 32)
// ============================================================================

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void deltanet_recurrent_slm_kernel(__global const float* q,
                                            __global const float* k,
                                            __global const float* v,
                                            __global const float* g_d,
                                            __global const float* beta,
                                            __global float* state,
                                            __global float* out,
                                            uint T,
                                            uint num_k_heads,
                                            uint head_k_dim,
                                            uint num_v_heads,
                                            uint head_v_dim) {
  const uint num_tiles = head_v_dim >> 5;
  const uint wg = get_group_id(0);
  const uint hv = wg / num_tiles;
  const uint tile = wg % num_tiles;
  const uint dv_l = get_local_id(0);
  if (hv >= num_v_heads) return;

  const uint dv = tile * 32u + dv_l;
  const uint hk = hv % num_k_heads;
  const uint k_dim = num_k_heads * head_k_dim;
  const uint v_dim = num_v_heads * head_v_dim;
  const float scale = rsqrt((float)head_v_dim);

  __global float* S = state + (ulong)hv * (ulong)head_k_dim * (ulong)head_v_dim;
  __local float lS[128 * 32];
  __local float lq[128];
  __local float lk[128];

  for (uint dk = 0; dk < head_k_dim; ++dk) {
    lS[dk * 32u + dv_l] = S[(ulong)dk * (ulong)head_v_dim + (ulong)dv];
  }

  for (uint t = 0; t < T; ++t) {
    __global const float* qh = q + (ulong)t * (ulong)k_dim + (ulong)(hk * head_k_dim);
    __global const float* kh = k + (ulong)t * (ulong)k_dim + (ulong)(hk * head_k_dim);
    for (uint dk = dv_l; dk < head_k_dim; dk += 32u) {
      lq[dk] = qh[dk];
      lk[dk] = kh[dk];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float decay = exp(g_d[(ulong)t * (ulong)num_v_heads + (ulong)hv]);
    const float b_val = beta[(ulong)t * (ulong)num_v_heads + (ulong)hv];
    const float v_val = v[(ulong)t * (ulong)v_dim + (ulong)(hv * head_v_dim + dv)];

    float sk = 0.0f;
    for (uint dk = 0; dk < head_k_dim; ++dk) {
      const float sv = lS[dk * 32u + dv_l] * decay;
      lS[dk * 32u + dv_l] = sv;
      sk = fma(sv, lk[dk], sk);
    }
    const float delta = (v_val - sk) * b_val;
    float sq = 0.0f;
    for (uint dk = 0; dk < head_k_dim; ++dk) {
      const float sv = fma(lk[dk], delta, lS[dk * 32u + dv_l]);
      lS[dk * 32u + dv_l] = sv;
      sq = fma(sv, lq[dk], sq);
    }
    out[(ulong)t * (ulong)v_dim + (ulong)(hv * head_v_dim + dv)] = sq * scale;
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  for (uint dk = 0; dk < head_k_dim; ++dk) {
    S[(ulong)dk * (ulong)head_v_dim + (ulong)dv] = lS[dk * 32u + dv_l];
  }
}

// ============================================================================
// 4c. High-Occupancy Chunkwise WY Prefill Kernel (C = 64, DV_TILE = 64, WG = 64)
//     64 WGs x 64 threads = 4,096 threads for 35B-A3B (32 v-heads x 2 tiles).
//     lA(16 KiB) + lU(16 KiB) = 32 KiB SLM -> 2x WG occupancy!
//     Reuses lA(16 KiB) as lKT[64][64] for Step 6 state update (2 passes over dk)!
// ============================================================================

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void deltanet_chunkwise_wy_kernel(__global const float* q,
                                           __global const float* k,
                                           __global const float* v,
                                           __global const float* g_d,
                                           __global const float* beta,
                                           __global float* state,
                                           __global float* out,
                                           uint T,
                                           uint num_k_heads,
                                           uint head_k_dim,
                                           uint num_v_heads,
                                           uint head_v_dim) {
  const uint num_tiles = head_v_dim >> 6;  // head_v_dim / 64
  const uint wg = get_group_id(0);
  const uint hv = wg / num_tiles;
  const uint tile = wg % num_tiles;
  const uint dv_l = get_local_id(0);  // 0..63
  if (hv >= num_v_heads) return;

  const uint dv = tile * 64u + dv_l;
  const uint hk = hv % num_k_heads;
  const uint k_dim = num_k_heads * head_k_dim;
  const uint v_dim = num_v_heads * head_v_dim;
  const float scale = rsqrt((float)head_v_dim);
  const uint dk4_cnt = head_k_dim >> 2;

  __global float* S = state + (ulong)hv * (ulong)head_k_dim * (ulong)head_v_dim;
  __local float lA[64 * 64];   // 16 KiB: A, then M=QK^T, then K_tile[64][64]!
  __local float lU[64 * 64];   // 16 KiB: U[i, dv_l]
  __local float lG[64];
  __local float lB[64];

  for (uint t0 = 0; t0 < T; t0 += 64u) {
    const uint L = min(64u, T - t0);

    // 1. Cumsum G[0..L-1] and load beta[0..L-1]
    if (dv_l == 0u) {
      float g_acc = 0.0f;
      for (uint i = 0; i < L; ++i) {
        g_acc += g_d[(ulong)(t0 + i) * (ulong)num_v_heads + (ulong)hv];
        lG[i] = g_acc;
        lB[i] = beta[(ulong)(t0 + i) * (ulong)num_v_heads + (ulong)hv];
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 2. Compute S^T K into lU[L][64] using lA as coalesced K_tile[L][64] (ONLY 2 dk tiles!)
    for (uint i = 0; i < L; ++i) lU[i * 64u + dv_l] = 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint dk0 = 0; dk0 < head_k_dim; dk0 += 64u) {
      const uint dk_len = min(64u, head_k_dim - dk0);
      for (uint j = 0; j < L; ++j) {
        if (dv_l < dk_len) {
          lA[j * 64u + dv_l] =
              k[(ulong)(t0 + j) * (ulong)k_dim + (ulong)(hk * head_k_dim + dk0 + dv_l)];
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);

      // 8-row register tiling over i: S[dk0..dk0+dk_len-1, dv] stays 100% L1-resident!
      for (uint i0 = 0; i0 < L; i0 += 8u) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
        const uint r1 = min(i0 + 1u, L - 1u);
        const uint r2 = min(i0 + 2u, L - 1u);
        const uint r3 = min(i0 + 3u, L - 1u);
        const uint r4 = min(i0 + 4u, L - 1u);
        const uint r5 = min(i0 + 5u, L - 1u);
        const uint r6 = min(i0 + 6u, L - 1u);
        const uint r7 = min(i0 + 7u, L - 1u);
        for (uint d = 0; d < dk_len; ++d) {
          const float s = S[(ulong)(dk0 + d) * (ulong)head_v_dim + (ulong)dv];
          acc0 = fma(s, lA[i0 * 64u + d], acc0);
          acc1 = fma(s, lA[r1 * 64u + d], acc1);
          acc2 = fma(s, lA[r2 * 64u + d], acc2);
          acc3 = fma(s, lA[r3 * 64u + d], acc3);
          acc4 = fma(s, lA[r4 * 64u + d], acc4);
          acc5 = fma(s, lA[r5 * 64u + d], acc5);
          acc6 = fma(s, lA[r6 * 64u + d], acc6);
          acc7 = fma(s, lA[r7 * 64u + d], acc7);
        }
        lU[i0 * 64u + dv_l] += acc0;
        if (i0 + 1u < L) lU[(i0 + 1u) * 64u + dv_l] += acc1;
        if (i0 + 2u < L) lU[(i0 + 2u) * 64u + dv_l] += acc2;
        if (i0 + 3u < L) lU[(i0 + 3u) * 64u + dv_l] += acc3;
        if (i0 + 4u < L) lU[(i0 + 4u) * 64u + dv_l] += acc4;
        if (i0 + 5u < L) lU[(i0 + 5u) * 64u + dv_l] += acc5;
        if (i0 + 6u < L) lU[(i0 + 6u) * 64u + dv_l] += acc6;
        if (i0 + 7u < L) lU[(i0 + 7u) * 64u + dv_l] += acc7;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }

    // 3. Parallel lower-triangular A[i, j] = beta_i * exp(G_i - G_j) * (k_i . k_j)
    for (uint i = 1u; i < L; ++i) {
      __global const float4* ki4 =
          (__global const float4*)(k + (ulong)(t0 + i) * (ulong)k_dim + (ulong)(hk * head_k_dim));
      const float gi = lG[i];
      const float bi = lB[i];
      if (dv_l < i) {
        __global const float4* kj4 =
            (__global const float4*)(k + (ulong)(t0 + dv_l) * (ulong)k_dim + (ulong)(hk * head_k_dim));
        float kk = 0.0f;
        for (uint d4 = 0; d4 < dk4_cnt; ++d4) {
          const float4 a = ki4[d4];
          const float4 b = kj4[d4];
          kk = fma(a.x, b.x, fma(a.y, b.y, fma(a.z, b.z, fma(a.w, b.w, kk))));
        }
        lA[i * 64u + dv_l] = bi * exp(gi - lG[dv_l]) * kk;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 4. Solve (I + A) U = beta_i * (v_i - exp(G_i) * (S^T k_i)) independently per dv_l (ZERO barriers!)
    for (uint i = 0; i < L; ++i) {
      const float vi = v[(ulong)(t0 + i) * (ulong)v_dim + (ulong)(hv * head_v_dim + dv)];
      const float sk = lU[i * 64u + dv_l];
      float val = lB[i] * (vi - exp(lG[i]) * sk);
      for (uint j = 0; j < i; ++j) {
        val = fma(-lA[i * 64u + j], lU[j * 64u + dv_l], val);
      }
      lU[i * 64u + dv_l] = val;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 5. Compute S^T Q into out[t0..t0+L-1, hv, dv] using lA as coalesced Q_tile[L][64] (ONLY 2 dk tiles!)
    for (uint i = 0; i < L; ++i) {
      out[(ulong)(t0 + i) * (ulong)v_dim + (ulong)(hv * head_v_dim + dv)] = 0.0f;
    }
    for (uint dk0 = 0; dk0 < head_k_dim; dk0 += 64u) {
      const uint dk_len = min(64u, head_k_dim - dk0);
      for (uint j = 0; j < L; ++j) {
        if (dv_l < dk_len) {
          lA[j * 64u + dv_l] =
              q[(ulong)(t0 + j) * (ulong)k_dim + (ulong)(hk * head_k_dim + dk0 + dv_l)];
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);

      for (uint i0 = 0; i0 < L; i0 += 8u) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
        const uint r1 = min(i0 + 1u, L - 1u);
        const uint r2 = min(i0 + 2u, L - 1u);
        const uint r3 = min(i0 + 3u, L - 1u);
        const uint r4 = min(i0 + 4u, L - 1u);
        const uint r5 = min(i0 + 5u, L - 1u);
        const uint r6 = min(i0 + 6u, L - 1u);
        const uint r7 = min(i0 + 7u, L - 1u);
        for (uint d = 0; d < dk_len; ++d) {
          const float s = S[(ulong)(dk0 + d) * (ulong)head_v_dim + (ulong)dv];
          acc0 = fma(s, lA[i0 * 64u + d], acc0);
          acc1 = fma(s, lA[r1 * 64u + d], acc1);
          acc2 = fma(s, lA[r2 * 64u + d], acc2);
          acc3 = fma(s, lA[r3 * 64u + d], acc3);
          acc4 = fma(s, lA[r4 * 64u + d], acc4);
          acc5 = fma(s, lA[r5 * 64u + d], acc5);
          acc6 = fma(s, lA[r6 * 64u + d], acc6);
          acc7 = fma(s, lA[r7 * 64u + d], acc7);
        }
        out[(ulong)(t0 + i0) * (ulong)v_dim + (ulong)(hv * head_v_dim + dv)] += acc0;
        if (i0 + 1u < L) out[(ulong)(t0 + i0 + 1u) * (ulong)v_dim + (ulong)(hv * head_v_dim + dv)] += acc1;
        if (i0 + 2u < L) out[(ulong)(t0 + i0 + 2u) * (ulong)v_dim + (ulong)(hv * head_v_dim + dv)] += acc2;
        if (i0 + 3u < L) out[(ulong)(t0 + i0 + 3u) * (ulong)v_dim + (ulong)(hv * head_v_dim + dv)] += acc3;
        if (i0 + 4u < L) out[(ulong)(t0 + i0 + 4u) * (ulong)v_dim + (ulong)(hv * head_v_dim + dv)] += acc4;
        if (i0 + 5u < L) out[(ulong)(t0 + i0 + 5u) * (ulong)v_dim + (ulong)(hv * head_v_dim + dv)] += acc5;
        if (i0 + 6u < L) out[(ulong)(t0 + i0 + 6u) * (ulong)v_dim + (ulong)(hv * head_v_dim + dv)] += acc6;
        if (i0 + 7u < L) out[(ulong)(t0 + i0 + 7u) * (ulong)v_dim + (ulong)(hv * head_v_dim + dv)] += acc7;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }

    // 6. Parallel lower-triangular M[i, j] = exp(G_i - G_j) * (q_i . k_j) into lA
    for (uint i = 0; i < L; ++i) {
      __global const float4* qi4 =
          (__global const float4*)(q + (ulong)(t0 + i) * (ulong)k_dim + (ulong)(hk * head_k_dim));
      const float gi = lG[i];
      if (dv_l <= i) {
        __global const float4* kj4 =
            (__global const float4*)(k + (ulong)(t0 + dv_l) * (ulong)k_dim + (ulong)(hk * head_k_dim));
        float qk = 0.0f;
        for (uint d4 = 0; d4 < dk4_cnt; ++d4) {
          const float4 a = qi4[d4];
          const float4 b = kj4[d4];
          qk = fma(a.x, b.x, fma(a.y, b.y, fma(a.z, b.z, fma(a.w, b.w, qk))));
        }
        lA[i * 64u + dv_l] = exp(gi - lG[dv_l]) * qk;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 7. Finalize chunk outputs: O_i = scale * (exp(G_i) * (S^T q_i) + sum_{j<=i} M[i, j] * U_j)
    for (uint i = 0; i < L; ++i) {
      const ulong oidx = (ulong)(t0 + i) * (ulong)v_dim + (ulong)(hv * head_v_dim + dv);
      float acc = exp(lG[i]) * out[oidx];
      for (uint j = 0; j <= i; ++j) {
        acc = fma(lA[i * 64u + j], lU[j * 64u + dv_l], acc);
      }
      out[oidx] = acc * scale;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 8. Inter-chunk state update: REUSE lA[64*64] as coalesced K_tile[L][64]!
    const float gl = lG[L - 1u];
    const float exp_gl = exp(gl);
    if (dv_l < L) lB[dv_l] = exp(gl - lG[dv_l]);
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint j = 0; j < L; ++j) {
      lU[j * 64u + dv_l] *= lB[j];
    }

    for (uint dk0 = 0; dk0 < head_k_dim; dk0 += 64u) {
      const uint dk_len = min(64u, head_k_dim - dk0);
      for (uint j = 0; j < L; ++j) {
        if (dv_l < dk_len) {
          lA[j * 64u + dv_l] =
              k[(ulong)(t0 + j) * (ulong)k_dim + (ulong)(hk * head_k_dim + dk0 + dv_l)];
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);

      for (uint d = 0; d < dk_len; ++d) {
        const ulong sidx = (ulong)(dk0 + d) * (ulong)head_v_dim + (ulong)dv;
        float s_val = S[sidx] * exp_gl;
        for (uint j = 0; j < L; ++j) {
          s_val = fma(lA[j * 64u + d], lU[j * 64u + dv_l], s_val);
        }
        S[sidx] = s_val;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }
}

// ============================================================================
// 4d. Zero-Spill 1-WG-Per-Head SG16 8x16 Register-Tiled FP32 Chunkwise WY
//     (C = 32, DV_TILE = 128 = full head_v_dim, WG = 512 = 32x SG16 = 4x8 SG grid!)
//     32 WGs x 32 SGs = 1,024 subgroups (30.25 KiB SLM -> 2 WGs/Xe-core = 64 SGs/Xe-core!).
//     ONLY 8 float accumulators/lane (c0..c7, s0..s7) -> ZERO register spills!
//     1 float4 load/thread for S[16,128], BK=64 K@K^T, BK=32 Q@K^T & K^T@U!
//     100% pure FP32 -> max_abs_err <= 1e-6 even through RMSNorm(o)!
// ============================================================================

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void deltanet_chunkwise_wy_xmx_kernel(__global const float* __restrict__ q,
                                               __global const float* __restrict__ k,
                                               __global const float* __restrict__ v,
                                               __global const float* __restrict__ g_d,
                                               __global const float* __restrict__ beta,
                                               __global float* __restrict__ state,
                                               __global float* __restrict__ out,
                                               uint T,
                                               uint num_k_heads,
                                               uint head_k_dim,
                                               uint num_v_heads,
                                               uint head_v_dim) {
  const uint hv = get_group_id(0);
  if (hv >= num_v_heads) return;

  const uint sg = get_sub_group_id();          // 0..31 (4x8 grid: 4 row-blocks of 8 x 8 col-blocks of 16)
  const uint lane = get_sub_group_local_id();  // 0..15
  const uint lid = sg * 16u + lane;            // 0..511

  const uint sg_m = sg >> 3;         // 0..3 -> rows sg_m*8 .. sg_m*8+7
  const uint sg_n = sg & 7u;         // 0..7 -> cols sg_n*16 + lane
  const uint r0 = sg_m * 8u;         // 0, 8, 16, 24
  const uint dv = sg_n * 16u + lane; // 0..127
  const uint hk = hv % num_k_heads;
  const uint k_dim = num_k_heads * 128u;
  const uint v_dim = num_v_heads * 128u;
  const float scale = rsqrt(128.0f);

  __global float* S = state + (ulong)hv * 128ul * 128ul;
  __global float4* S4 = (__global float4*)S;

  // Total SLM = 4 + 16 + 2 + 8 + 0.25 = 30.25 KiB (<= 32 KiB -> 2 WGs/Xe-core = 64 SGs/Xe-core!)
  __local float lA[32 * 32];       // 4 KiB: A[32,32] then M[32,32]
  __local float lU[32 * 128];      // 16 KiB: SK[32,128] then U[32,128]
  __local float lTileA[32 * 16];   // 2 KiB: [32, 16]
  __local float lTileB[16 * 128];  // 8 KiB: [16, 128] (aliased for KK^T / QK^T / K^T)
  __local float lG[32];
  __local float lB[32];

  // Coalesced load helpers for 512 threads
  const uint ld_r32 = lid >> 4;   // 0..31 (1 float/thread -> entire [32, 16] in 1 load!)
  const uint ld_c16 = lid & 15u;  // 0..15
  const uint s4_row = lid >> 5;   // 0..15 (1 float4/thread -> entire [16, 128] in 1 load!)
  const uint s4_col = lid & 31u;  // 0..31

  for (uint t0 = 0u; t0 < T; t0 += 32u) {
    const uint L = min(32u, T - t0);

    // ------------------------------------------------------------------------
    // Step 1: Cumsum G[0..L-1] and load beta[0..L-1]
    // ------------------------------------------------------------------------
    if (lid == 0u) {
      float g_acc = 0.0f;
      for (uint i = 0u; i < L; ++i) {
        g_acc += g_d[(ulong)(t0 + i) * (ulong)num_v_heads + (ulong)hv];
        lG[i] = g_acc;
        lB[i] = beta[(ulong)(t0 + i) * (ulong)num_v_heads + (ulong)hv];
      }
      for (uint i = L; i < 32u; ++i) {
        lG[i] = 0.0f;
        lB[i] = 0.0f;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // ------------------------------------------------------------------------
    // Step 2: SK = K_c @ S  ([32,128] @ [128,128] -> lU[32,128])
    //         ONLY 8 float accumulators (c0..c7) -> ZERO spills!
    // ------------------------------------------------------------------------
    {
      float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
      float c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;
      __local float4* lB4 = (__local float4*)lTileB;

      for (uint dk0 = 0u; dk0 < 128u; dk0 += 16u) {
        // 1 float4 load/thread -> entire S[dk0..dk0+15, 0..127] (8 KiB)!
        lB4[s4_row * 32u + s4_col] = S4[(ulong)(dk0 + s4_row) * 32ul + (ulong)s4_col];
        // 1 float load/thread -> entire K_c[0..31, dk0..dk0+15] (2 KiB)!
        lTileA[ld_r32 * 16u + ld_c16] = (ld_r32 < L)
            ? k[(ulong)(t0 + ld_r32) * (ulong)k_dim + (ulong)(hk * 128u + dk0 + ld_c16)]
            : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);

        #pragma unroll 4
        for (uint kk = 0u; kk < 16u; ++kk) {
          const float b = lTileB[kk * 128u + dv];
          c0 = fma(lTileA[(r0 + 0u) * 16u + kk], b, c0);
          c1 = fma(lTileA[(r0 + 1u) * 16u + kk], b, c1);
          c2 = fma(lTileA[(r0 + 2u) * 16u + kk], b, c2);
          c3 = fma(lTileA[(r0 + 3u) * 16u + kk], b, c3);
          c4 = fma(lTileA[(r0 + 4u) * 16u + kk], b, c4);
          c5 = fma(lTileA[(r0 + 5u) * 16u + kk], b, c5);
          c6 = fma(lTileA[(r0 + 6u) * 16u + kk], b, c6);
          c7 = fma(lTileA[(r0 + 7u) * 16u + kk], b, c7);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
      }

      lU[(r0 + 0u) * 128u + dv] = c0; lU[(r0 + 1u) * 128u + dv] = c1;
      lU[(r0 + 2u) * 128u + dv] = c2; lU[(r0 + 3u) * 128u + dv] = c3;
      lU[(r0 + 4u) * 128u + dv] = c4; lU[(r0 + 5u) * 128u + dv] = c5;
      lU[(r0 + 6u) * 128u + dv] = c6; lU[(r0 + 7u) * 128u + dv] = c7;
    }

    // ------------------------------------------------------------------------
    // Step 3: A = lower_tri(beta_i * exp(G_i - G_j) * (K_c @ K_c^T))
    //         512 threads -> ONLY 2 elements/thread (a0, a1), BK = 64 -> 2 iters!
    // ------------------------------------------------------------------------
    {
      const uint col = lid & 31u;      // 0..31
      const uint rr0 = (lid >> 5) * 2u; // 0, 2, ..., 30
      const uint ld_c64 = lid & 63u;   // 0..63
      const uint ld_r8  = lid >> 6;    // 0..7
      float a0 = 0.0f, a1 = 0.0f;

      for (uint dk0 = 0u; dk0 < 128u; dk0 += 64u) {
        #pragma unroll
        for (uint rb = 0u; rb < 4u; ++rb) {
          const uint r = rb * 8u + ld_r8;
          lTileB[r * 64u + ld_c64] = (r < L)
              ? k[(ulong)(t0 + r) * (ulong)k_dim + (ulong)(hk * 128u + dk0 + ld_c64)]
              : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        #pragma unroll 4
        for (uint d = 0u; d < 64u; ++d) {
          const float kj = lTileB[col * 64u + d];
          a0 = fma(lTileB[(rr0 + 0u) * 64u + d], kj, a0);
          a1 = fma(lTileB[(rr0 + 1u) * 64u + d], kj, a1);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
      }

      const float gc = lG[col];
      lA[(rr0 + 0u) * 32u + col] = (col < rr0 + 0u && rr0 + 0u < L) ? (lB[rr0 + 0u] * exp(lG[rr0 + 0u] - gc) * a0) : 0.0f;
      lA[(rr0 + 1u) * 32u + col] = (col < rr0 + 1u && rr0 + 1u < L) ? (lB[rr0 + 1u] * exp(lG[rr0 + 1u] - gc) * a1) : 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // ------------------------------------------------------------------------
    // Step 4: Exact FP32 forward-substitution (I + A) U = beta_i * (V_i - exp(G_i) * SK_i)
    // ------------------------------------------------------------------------
    if (lid < 128u) {
      for (uint i = 0u; i < L; ++i) {
        const float vi = v[(ulong)(t0 + i) * (ulong)v_dim + (ulong)(hv * 128u + lid)];
        float val = lB[i] * (vi - exp(lG[i]) * lU[i * 128u + lid]);
        for (uint j = 0u; j < i; ++j) {
          val = fma(-lA[i * 32u + j], lU[j * 128u + lid], val);
        }
        lU[i * 128u + lid] = val;
      }
      for (uint i = L; i < 32u; ++i) {
        lU[i * 128u + lid] = 0.0f;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // ------------------------------------------------------------------------
    // Step 5a: M = lower_tri(exp(G_i - G_j) * (Q_c @ K_c^T))
    //          512 threads -> ONLY 2 elements/thread (m0, m1), BK = 32 -> 4 iters!
    // ------------------------------------------------------------------------
    {
      __local float* lQf = lTileB;          // [32, 32]
      __local float* lKf = lTileB + 1024u;  // [32, 32]
      const uint col = lid & 31u;      // 0..31
      const uint rr0 = (lid >> 5) * 2u; // 0, 2, ..., 30
      const uint ld_r16 = lid >> 5;    // 0..15
      float m0 = 0.0f, m1 = 0.0f;

      for (uint dk0 = 0u; dk0 < 128u; dk0 += 32u) {
        const uint ra = ld_r16;
        const uint rb = ld_r16 + 16u;
        lQf[ra * 32u + col] = (ra < L) ? q[(ulong)(t0 + ra) * (ulong)k_dim + (ulong)(hk * 128u + dk0 + col)] : 0.0f;
        lQf[rb * 32u + col] = (rb < L) ? q[(ulong)(t0 + rb) * (ulong)k_dim + (ulong)(hk * 128u + dk0 + col)] : 0.0f;
        lKf[ra * 32u + col] = (ra < L) ? k[(ulong)(t0 + ra) * (ulong)k_dim + (ulong)(hk * 128u + dk0 + col)] : 0.0f;
        lKf[rb * 32u + col] = (rb < L) ? k[(ulong)(t0 + rb) * (ulong)k_dim + (ulong)(hk * 128u + dk0 + col)] : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);

        #pragma unroll 4
        for (uint d = 0u; d < 32u; ++d) {
          const float kj = lKf[col * 32u + d];
          m0 = fma(lQf[(rr0 + 0u) * 32u + d], kj, m0);
          m1 = fma(lQf[(rr0 + 1u) * 32u + d], kj, m1);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
      }

      const float gc = lG[col];
      lA[(rr0 + 0u) * 32u + col] = (col <= rr0 + 0u && rr0 + 0u < L) ? (exp(lG[rr0 + 0u] - gc) * m0) : 0.0f;
      lA[(rr0 + 1u) * 32u + col] = (col <= rr0 + 1u && rr0 + 1u < L) ? (exp(lG[rr0 + 1u] - gc) * m1) : 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // ------------------------------------------------------------------------
    // Step 5b: O = scale * (exp(G) * (Q_c @ S) + M @ U) -> single write to out!
    //          ONLY 8 float accumulators (c0..c7) -> ZERO spills!
    // ------------------------------------------------------------------------
    {
      float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
      float c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;
      __local float4* lB4 = (__local float4*)lTileB;

      for (uint dk0 = 0u; dk0 < 128u; dk0 += 16u) {
        lB4[s4_row * 32u + s4_col] = S4[(ulong)(dk0 + s4_row) * 32ul + (ulong)s4_col];
        lTileA[ld_r32 * 16u + ld_c16] = (ld_r32 < L)
            ? q[(ulong)(t0 + ld_r32) * (ulong)k_dim + (ulong)(hk * 128u + dk0 + ld_c16)]
            : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);

        #pragma unroll 4
        for (uint kk = 0u; kk < 16u; ++kk) {
          const float b = lTileB[kk * 128u + dv];
          c0 = fma(lTileA[(r0 + 0u) * 16u + kk], b, c0);
          c1 = fma(lTileA[(r0 + 1u) * 16u + kk], b, c1);
          c2 = fma(lTileA[(r0 + 2u) * 16u + kk], b, c2);
          c3 = fma(lTileA[(r0 + 3u) * 16u + kk], b, c3);
          c4 = fma(lTileA[(r0 + 4u) * 16u + kk], b, c4);
          c5 = fma(lTileA[(r0 + 5u) * 16u + kk], b, c5);
          c6 = fma(lTileA[(r0 + 6u) * 16u + kk], b, c6);
          c7 = fma(lTileA[(r0 + 7u) * 16u + kk], b, c7);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
      }

      c0 *= exp(lG[r0 + 0u]); c1 *= exp(lG[r0 + 1u]);
      c2 *= exp(lG[r0 + 2u]); c3 *= exp(lG[r0 + 3u]);
      c4 *= exp(lG[r0 + 4u]); c5 *= exp(lG[r0 + 5u]);
      c6 *= exp(lG[r0 + 6u]); c7 *= exp(lG[r0 + 7u]);

      for (uint j = 0u; j < L; ++j) {
        const float u = lU[j * 128u + dv];
        c0 = fma(lA[(r0 + 0u) * 32u + j], u, c0);
        c1 = fma(lA[(r0 + 1u) * 32u + j], u, c1);
        c2 = fma(lA[(r0 + 2u) * 32u + j], u, c2);
        c3 = fma(lA[(r0 + 3u) * 32u + j], u, c3);
        c4 = fma(lA[(r0 + 4u) * 32u + j], u, c4);
        c5 = fma(lA[(r0 + 5u) * 32u + j], u, c5);
        c6 = fma(lA[(r0 + 6u) * 32u + j], u, c6);
        c7 = fma(lA[(r0 + 7u) * 32u + j], u, c7);
      }

      #define WRITE_O(RR, VAL) { \
        if (r0 + (RR) < L) out[(ulong)(t0 + r0 + (RR)) * (ulong)v_dim + (ulong)(hv * 128u + dv)] = (VAL) * scale; \
      }
      WRITE_O(0u, c0); WRITE_O(1u, c1); WRITE_O(2u, c2); WRITE_O(3u, c3);
      WRITE_O(4u, c4); WRITE_O(5u, c5); WRITE_O(6u, c6); WRITE_O(7u, c7);
      #undef WRITE_O
    }

    // ------------------------------------------------------------------------
    // Step 6: State Update S = exp(G_{L-1}) * S + K_c^T @ U_scaled
    //         ONLY 8 float accumulators (s0..s7) -> ZERO spills!
    // ------------------------------------------------------------------------
    const float gl = lG[L - 1u];
    const float exp_gl = exp(gl);
    if (lid < L) lB[lid] = exp(gl - lG[lid]);
    barrier(CLK_LOCAL_MEM_FENCE);

    // All 512 threads scale lU[32][128] (8 writes/thread)
    for (uint j = sg_m; j < 32u; j += 4u) {
      lU[j * 128u + dv] *= (j < L) ? lB[j] : 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint d_c32 = lid & 31u;   // 0..31
    const uint j_r16 = lid >> 5;    // 0..15 (2 loads/thread -> entire [32,32]!)
    for (uint dk0 = 0u; dk0 < 128u; dk0 += 32u) {
      const uint ja = j_r16;
      const uint jb = j_r16 + 16u;
      lTileB[d_c32 * 32u + ja] = (ja < L)
          ? k[(ulong)(t0 + ja) * (ulong)k_dim + (ulong)(hk * 128u + dk0 + d_c32)]
          : 0.0f;
      lTileB[d_c32 * 32u + jb] = (jb < L)
          ? k[(ulong)(t0 + jb) * (ulong)k_dim + (ulong)(hk * 128u + dk0 + d_c32)]
          : 0.0f;
      barrier(CLK_LOCAL_MEM_FENCE);

      const uint sr0 = dk0 + r0;
      float s0 = S[(ulong)(sr0 + 0u) * 128ul + (ulong)dv] * exp_gl;
      float s1 = S[(ulong)(sr0 + 1u) * 128ul + (ulong)dv] * exp_gl;
      float s2 = S[(ulong)(sr0 + 2u) * 128ul + (ulong)dv] * exp_gl;
      float s3 = S[(ulong)(sr0 + 3u) * 128ul + (ulong)dv] * exp_gl;
      float s4 = S[(ulong)(sr0 + 4u) * 128ul + (ulong)dv] * exp_gl;
      float s5 = S[(ulong)(sr0 + 5u) * 128ul + (ulong)dv] * exp_gl;
      float s6 = S[(ulong)(sr0 + 6u) * 128ul + (ulong)dv] * exp_gl;
      float s7 = S[(ulong)(sr0 + 7u) * 128ul + (ulong)dv] * exp_gl;

      #pragma unroll 4
      for (uint j = 0u; j < 32u; ++j) {
        const float u = lU[j * 128u + dv];
        s0 = fma(lTileB[(r0 + 0u) * 32u + j], u, s0);
        s1 = fma(lTileB[(r0 + 1u) * 32u + j], u, s1);
        s2 = fma(lTileB[(r0 + 2u) * 32u + j], u, s2);
        s3 = fma(lTileB[(r0 + 3u) * 32u + j], u, s3);
        s4 = fma(lTileB[(r0 + 4u) * 32u + j], u, s4);
        s5 = fma(lTileB[(r0 + 5u) * 32u + j], u, s5);
        s6 = fma(lTileB[(r0 + 6u) * 32u + j], u, s6);
        s7 = fma(lTileB[(r0 + 7u) * 32u + j], u, s7);
      }

      S[(ulong)(sr0 + 0u) * 128ul + (ulong)dv] = s0;
      S[(ulong)(sr0 + 1u) * 128ul + (ulong)dv] = s1;
      S[(ulong)(sr0 + 2u) * 128ul + (ulong)dv] = s2;
      S[(ulong)(sr0 + 3u) * 128ul + (ulong)dv] = s3;
      S[(ulong)(sr0 + 4u) * 128ul + (ulong)dv] = s4;
      S[(ulong)(sr0 + 5u) * 128ul + (ulong)dv] = s5;
      S[(ulong)(sr0 + 6u) * 128ul + (ulong)dv] = s6;
      S[(ulong)(sr0 + 7u) * 128ul + (ulong)dv] = s7;
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }
}

// Generic fallback for non-multiple-of-32 head_v_dim or head_k_dim > 128
__kernel void deltanet_recurrent_generic_kernel(__global const float* q,
                                                __global const float* k,
                                                __global const float* v,
                                                __global const float* g_d,
                                                __global const float* beta,
                                                __global float* state,
                                                __global float* out,
                                                uint T,
                                                uint num_k_heads,
                                                uint head_k_dim,
                                                uint num_v_heads,
                                                uint head_v_dim) {
  const uint hv = get_group_id(0);
  const uint dv = get_local_id(0);
  if (hv >= num_v_heads || dv >= head_v_dim) return;

  const uint hk = hv % num_k_heads;
  const uint k_dim = num_k_heads * head_k_dim;
  const uint v_dim = num_v_heads * head_v_dim;
  const float scale = rsqrt((float)head_v_dim);

  __global float* S = state + (ulong)hv * (ulong)head_k_dim * (ulong)head_v_dim;
  __local float lq[256];
  __local float lk[256];

  for (uint t = 0; t < T; ++t) {
    __global const float* qh = q + (ulong)t * (ulong)k_dim + (ulong)(hk * head_k_dim);
    __global const float* kh = k + (ulong)t * (ulong)k_dim + (ulong)(hk * head_k_dim);
    for (uint dk = dv; dk < head_k_dim; dk += head_v_dim) {
      lq[dk] = qh[dk];
      lk[dk] = kh[dk];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float decay = exp(g_d[(ulong)t * (ulong)num_v_heads + (ulong)hv]);
    const float b_val = beta[(ulong)t * (ulong)num_v_heads + (ulong)hv];
    const float v_val = v[(ulong)t * (ulong)v_dim + (ulong)(hv * head_v_dim + dv)];

    float sk = 0.0f;
    for (uint dk = 0; dk < head_k_dim; ++dk) {
      const ulong sidx = (ulong)dk * (ulong)head_v_dim + (ulong)dv;
      const float sv = S[sidx] * decay;
      S[sidx] = sv;
      sk = fma(sv, lk[dk], sk);
    }
    const float delta = (v_val - sk) * b_val;
    float sq = 0.0f;
    for (uint dk = 0; dk < head_k_dim; ++dk) {
      const ulong sidx = (ulong)dk * (ulong)head_v_dim + (ulong)dv;
      const float sv = fma(lk[dk], delta, S[sidx]);
      S[sidx] = sv;
      sq = fma(sv, lq[dk], sq);
    }
    out[(ulong)t * (ulong)v_dim + (ulong)(hv * head_v_dim + dv)] = sq * scale;
    barrier(CLK_LOCAL_MEM_FENCE);
  }
}

// ============================================================================
// 5. Gated RMSNorm (`RMSNorm(o, ssm_norm, eps) * sigmoid(z)` or `silu(z)`)
// ============================================================================

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void deltanet_norm_gated_f4_kernel(__global const float4* o4,
                                            __global const float4* ssm_norm4,
                                            __global const float* z,
                                            uint z_offset,
                                            uint z_stride,
                                            __global float4* out4,
                                            uint T,
                                            uint num_v_heads,
                                            uint head_v_dim4,
                                            float eps,
                                            uint use_sigmoid_gate,
                                            uint ssm_norm_untied) {
  const uint wg = get_group_id(0);
  const uint lid = get_local_id(0);
  if (wg >= T * num_v_heads) return;
  const uint t = wg / num_v_heads;
  const uint hv = wg % num_v_heads;
  const uint v_dim4 = num_v_heads * head_v_dim4;

  __local float sg_sums[2];
  __global const float4* oh = o4 + (ulong)t * (ulong)v_dim4 + (ulong)(hv * head_v_dim4);
  __global const float4* nw4 =
      ssm_norm4 + (ssm_norm_untied ? (ulong)(hv * head_v_dim4) : 0ul);
  __global const float* zh =
      z + (ulong)t * (ulong)z_stride + (ulong)(z_offset + hv * (head_v_dim4 * 4u));
  __global float4* dst = out4 + (ulong)t * (ulong)v_dim4 + (ulong)(hv * head_v_dim4);

  float4 oreg = (lid < head_v_dim4) ? oh[lid] : (float4)(0.0f);
  float sq = fma(oreg.x, oreg.x, fma(oreg.y, oreg.y, fma(oreg.z, oreg.z, oreg.w * oreg.w)));
  for (uint i = lid + 32u; i < head_v_dim4; i += 32u) {
    const float4 v = oh[i];
    sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sq))));
  }
  const float total = wg_reduce_sum_32_sg16(sq, sg_sums);
  const float inv_rms = rsqrt(total / (float)(head_v_dim4 * 4u) + eps);

  if (lid < head_v_dim4) {
    const float4 zv = vload4(lid, zh);
    const float4 g = use_sigmoid_gate
        ? (float4)(sigmoid_f(zv.x), sigmoid_f(zv.y), sigmoid_f(zv.z), sigmoid_f(zv.w))
        : (float4)(silu_f(zv.x), silu_f(zv.y), silu_f(zv.z), silu_f(zv.w));
    dst[lid] = oreg * (inv_rms * nw4[lid]) * g;
  }
  for (uint i = lid + 32u; i < head_v_dim4; i += 32u) {
    const float4 zv = vload4(i, zh);
    const float4 g = use_sigmoid_gate
        ? (float4)(sigmoid_f(zv.x), sigmoid_f(zv.y), sigmoid_f(zv.z), sigmoid_f(zv.w))
        : (float4)(silu_f(zv.x), silu_f(zv.y), silu_f(zv.z), silu_f(zv.w));
    dst[i] = oh[i] * (inv_rms * nw4[i]) * g;
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void deltanet_norm_gated_generic_kernel(__global const float* o,
                                                 __global const float* ssm_norm,
                                                 __global const float* z,
                                                 uint z_offset,
                                                 uint z_stride,
                                                 __global float* out,
                                                 uint T,
                                                 uint num_v_heads,
                                                 uint head_v_dim,
                                                 float eps,
                                                 uint use_sigmoid_gate,
                                                 uint ssm_norm_untied) {
  const uint wg = get_group_id(0);
  const uint lid = get_local_id(0);
  if (wg >= T * num_v_heads) return;
  const uint t = wg / num_v_heads;
  const uint hv = wg % num_v_heads;
  const uint v_dim = num_v_heads * head_v_dim;

  __local float sg_sums[4];
  __global const float* oh = o + (ulong)t * (ulong)v_dim + (ulong)(hv * head_v_dim);
  __global const float* nw =
      ssm_norm + (ssm_norm_untied ? (ulong)(hv * head_v_dim) : 0ul);
  __global const float* zh = z + (ulong)t * (ulong)z_stride + (ulong)(z_offset + hv * head_v_dim);
  __global float* dst = out + (ulong)t * (ulong)v_dim + (ulong)(hv * head_v_dim);

  float sq = 0.0f;
  for (uint d = lid; d < head_v_dim; d += 64u) {
    const float v = oh[d];
    sq = fma(v, v, sq);
  }
  const float total = wg_reduce_sum_64_sg16(sq, sg_sums);
  const float inv_rms = rsqrt(total / (float)head_v_dim + eps);

  for (uint d = lid; d < head_v_dim; d += 64u) {
    const float g = use_sigmoid_gate ? sigmoid_f(zh[d]) : silu_f(zh[d]);
    dst[d] = oh[d] * inv_rms * nw[d] * g;
  }
}

// ============================================================================
// 6. T34: Batched Float4 Recurrent Kernel (M in 1..4 independent sequences,
//    T = 1 per row, 4 explicit state pointers -> 0 device pointer-table upload
//    and full PreRecordedCmdList compatibility; bit-identical to M x T=1!)
// ============================================================================

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void deltanet_recurrent_batched_f4_kernel(__global const float* q,
                                                   __global const float* k,
                                                   __global const float4* v4,
                                                   __global const float* g_d,
                                                   __global const float* beta,
                                                   __global float4* state0,
                                                   __global float4* state1,
                                                   __global float4* state2,
                                                   __global float4* state3,
                                                   __global float4* out4,
                                                   uint M,
                                                   uint num_k_heads,
                                                   uint head_k_dim,
                                                   uint num_v_heads,
                                                   uint head_v_dim4) {
  const uint row = get_group_id(1);
  if (row >= M) return;

  const uint tiles_per_head = head_v_dim4 >> 4;  // (head_v_dim / 4) / 16
  const uint wg = get_group_id(0);
  const uint hv = wg / tiles_per_head;
  const uint tile = wg % tiles_per_head;
  const uint lane = get_local_id(0);  // 0..15 (1 subgroup!)
  if (hv >= num_v_heads) return;

  const uint dv4 = tile * 16u + lane;
  const uint hk = hv % num_k_heads;
  const uint k_dim = num_k_heads * head_k_dim;
  const uint v_dim4 = num_v_heads * head_v_dim4;
  const float scale = rsqrt((float)(head_v_dim4 * 4u));

  __local float lq[128];
  __local float lk[128];
  __local float lS[96 * 16];

  __global float4* row_state4 = (row == 0u) ? state0
                              : (row == 1u) ? state1
                              : (row == 2u) ? state2 : state3;
  __global float4* S4 = row_state4 + (ulong)hv * (ulong)head_k_dim * (ulong)head_v_dim4;

  __global const float* qh = q + (ulong)row * (ulong)k_dim + (ulong)(hk * head_k_dim);
  __global const float* kh = k + (ulong)row * (ulong)k_dim + (ulong)(hk * head_k_dim);
  for (uint dk = lane; dk < head_k_dim; dk += 16u) {
    lq[dk] = qh[dk];
    lk[dk] = kh[dk];
  }
  sub_group_barrier(CLK_LOCAL_MEM_FENCE);

  const float decay = exp(g_d[(ulong)row * (ulong)num_v_heads + (ulong)hv]);
  const float b_val = beta[(ulong)row * (ulong)num_v_heads + (ulong)hv];

  // T38 (#5D): Single-DRAM-read + single-DRAM-write fast path for production head_k_dim == 128.
  if (head_k_dim == 128u) {
    const uint head_v_dim = head_v_dim4 << 2;
    const uint v_dim = v_dim4 << 2;
    __global float* S = (__global float*)S4;
    __global const float* v_f = (__global const float*)v4;
    __global float* out_f = (__global float*)out4;

    for (uint sub = 0u; sub < 4u; ++sub) {
      const uint dv = (tile << 6) + (sub << 4) + lane;
      const float v_val =
          v_f[(ulong)row * (ulong)v_dim + (ulong)hv * (ulong)head_v_dim + (ulong)dv];

      float4 s_reg[8];
      float sk_raw = 0.0f;

      #pragma unroll
      for (uint r = 0u; r < 8u; ++r) {
        const uint dk0 = r << 2;
        const float s0 = S[(ulong)(dk0 + 0u) * (ulong)head_v_dim + (ulong)dv];
        const float s1 = S[(ulong)(dk0 + 1u) * (ulong)head_v_dim + (ulong)dv];
        const float s2 = S[(ulong)(dk0 + 2u) * (ulong)head_v_dim + (ulong)dv];
        const float s3 = S[(ulong)(dk0 + 3u) * (ulong)head_v_dim + (ulong)dv];
        s_reg[r].x = s0;
        s_reg[r].y = s1;
        s_reg[r].z = s2;
        s_reg[r].w = s3;
        sk_raw = fma(s0, lk[dk0 + 0u], sk_raw);
        sk_raw = fma(s1, lk[dk0 + 1u], sk_raw);
        sk_raw = fma(s2, lk[dk0 + 2u], sk_raw);
        sk_raw = fma(s3, lk[dk0 + 3u], sk_raw);
      }

      for (uint row_k = 0u; row_k < 96u; row_k += 4u) {
        const uint dk0 = 32u + row_k;
        const float s0 = S[(ulong)(dk0 + 0u) * (ulong)head_v_dim + (ulong)dv];
        const float s1 = S[(ulong)(dk0 + 1u) * (ulong)head_v_dim + (ulong)dv];
        const float s2 = S[(ulong)(dk0 + 2u) * (ulong)head_v_dim + (ulong)dv];
        const float s3 = S[(ulong)(dk0 + 3u) * (ulong)head_v_dim + (ulong)dv];
        lS[(row_k + 0u) * 16u + lane] = s0;
        lS[(row_k + 1u) * 16u + lane] = s1;
        lS[(row_k + 2u) * 16u + lane] = s2;
        lS[(row_k + 3u) * 16u + lane] = s3;
        sk_raw = fma(s0, lk[dk0 + 0u], sk_raw);
        sk_raw = fma(s1, lk[dk0 + 1u], sk_raw);
        sk_raw = fma(s2, lk[dk0 + 2u], sk_raw);
        sk_raw = fma(s3, lk[dk0 + 3u], sk_raw);
      }

      const float delta = (v_val - sk_raw * decay) * b_val;
      float sq = 0.0f;

      #pragma unroll
      for (uint r = 0u; r < 8u; ++r) {
        const uint dk0 = r << 2;
        const float s0 = fma(lk[dk0 + 0u], delta, s_reg[r].x * decay);
        const float s1 = fma(lk[dk0 + 1u], delta, s_reg[r].y * decay);
        const float s2 = fma(lk[dk0 + 2u], delta, s_reg[r].z * decay);
        const float s3 = fma(lk[dk0 + 3u], delta, s_reg[r].w * decay);
        S[(ulong)(dk0 + 0u) * (ulong)head_v_dim + (ulong)dv] = s0;
        S[(ulong)(dk0 + 1u) * (ulong)head_v_dim + (ulong)dv] = s1;
        S[(ulong)(dk0 + 2u) * (ulong)head_v_dim + (ulong)dv] = s2;
        S[(ulong)(dk0 + 3u) * (ulong)head_v_dim + (ulong)dv] = s3;
        sq = fma(s0, lq[dk0 + 0u], sq);
        sq = fma(s1, lq[dk0 + 1u], sq);
        sq = fma(s2, lq[dk0 + 2u], sq);
        sq = fma(s3, lq[dk0 + 3u], sq);
      }

      for (uint row_k = 0u; row_k < 96u; row_k += 4u) {
        const uint dk0 = 32u + row_k;
        const float s0 = fma(lk[dk0 + 0u], delta, lS[(row_k + 0u) * 16u + lane] * decay);
        const float s1 = fma(lk[dk0 + 1u], delta, lS[(row_k + 1u) * 16u + lane] * decay);
        const float s2 = fma(lk[dk0 + 2u], delta, lS[(row_k + 2u) * 16u + lane] * decay);
        const float s3 = fma(lk[dk0 + 3u], delta, lS[(row_k + 3u) * 16u + lane] * decay);
        S[(ulong)(dk0 + 0u) * (ulong)head_v_dim + (ulong)dv] = s0;
        S[(ulong)(dk0 + 1u) * (ulong)head_v_dim + (ulong)dv] = s1;
        S[(ulong)(dk0 + 2u) * (ulong)head_v_dim + (ulong)dv] = s2;
        S[(ulong)(dk0 + 3u) * (ulong)head_v_dim + (ulong)dv] = s3;
        sq = fma(s0, lq[dk0 + 0u], sq);
        sq = fma(s1, lq[dk0 + 1u], sq);
        sq = fma(s2, lq[dk0 + 2u], sq);
        sq = fma(s3, lq[dk0 + 3u], sq);
      }

      out_f[(ulong)row * (ulong)v_dim + (ulong)hv * (ulong)head_v_dim + (ulong)dv] = sq * scale;
    }
    return;
  }

  const float4 v_val = v4[(ulong)row * (ulong)v_dim4 + (ulong)hv * (ulong)head_v_dim4 + (ulong)dv4];

  // Pass 1 (READ-ONLY!): compute sk_raw = (S^T k)[dv..dv+3], zero writes!
  float4 sk_raw = (float4)(0.0f);
  uint dk = 0;
  for (; dk + 3u < head_k_dim; dk += 4u) {
    sk_raw = fma(S4[(ulong)(dk + 0u) * (ulong)head_v_dim4 + (ulong)dv4], (float4)(lk[dk + 0u]), sk_raw);
    sk_raw = fma(S4[(ulong)(dk + 1u) * (ulong)head_v_dim4 + (ulong)dv4], (float4)(lk[dk + 1u]), sk_raw);
    sk_raw = fma(S4[(ulong)(dk + 2u) * (ulong)head_v_dim4 + (ulong)dv4], (float4)(lk[dk + 2u]), sk_raw);
    sk_raw = fma(S4[(ulong)(dk + 3u) * (ulong)head_v_dim4 + (ulong)dv4], (float4)(lk[dk + 3u]), sk_raw);
  }
  for (; dk < head_k_dim; ++dk) {
    sk_raw = fma(S4[(ulong)dk * (ulong)head_v_dim4 + (ulong)dv4], (float4)(lk[dk]), sk_raw);
  }

  const float4 delta = (v_val - sk_raw * decay) * b_val;
  const float4 dec4 = (float4)(decay);

  // Pass 2 (SINGLE WRITE!): S = S*decay + k*delta^T and sq = (S^T q)
  float4 sq = (float4)(0.0f);
  dk = 0;
  for (; dk + 3u < head_k_dim; dk += 4u) {
    const ulong i0 = (ulong)(dk + 0u) * (ulong)head_v_dim4 + (ulong)dv4;
    const ulong i1 = (ulong)(dk + 1u) * (ulong)head_v_dim4 + (ulong)dv4;
    const ulong i2 = (ulong)(dk + 2u) * (ulong)head_v_dim4 + (ulong)dv4;
    const ulong i3 = (ulong)(dk + 3u) * (ulong)head_v_dim4 + (ulong)dv4;
    const float4 s0 = fma((float4)(lk[dk + 0u]), delta, S4[i0] * dec4);
    const float4 s1 = fma((float4)(lk[dk + 1u]), delta, S4[i1] * dec4);
    const float4 s2 = fma((float4)(lk[dk + 2u]), delta, S4[i2] * dec4);
    const float4 s3 = fma((float4)(lk[dk + 3u]), delta, S4[i3] * dec4);
    S4[i0] = s0;
    S4[i1] = s1;
    S4[i2] = s2;
    S4[i3] = s3;
    sq = fma(s0, (float4)(lq[dk + 0u]), sq);
    sq = fma(s1, (float4)(lq[dk + 1u]), sq);
    sq = fma(s2, (float4)(lq[dk + 2u]), sq);
    sq = fma(s3, (float4)(lq[dk + 3u]), sq);
  }
  for (; dk < head_k_dim; ++dk) {
    const ulong idx = (ulong)dk * (ulong)head_v_dim4 + (ulong)dv4;
    const float4 sv = fma((float4)(lk[dk]), delta, S4[idx] * dec4);
    S4[idx] = sv;
    sq = fma(sv, (float4)(lq[dk]), sq);
  }

  out4[(ulong)row * (ulong)v_dim4 + (ulong)hv * (ulong)head_v_dim4 + (ulong)dv4] = sq * scale;
}
