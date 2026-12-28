#pragma OPENCL EXTENSION cl_intel_subgroups : enable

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

// ============================================================================
// Fused Kernel 1: key/query RMSNorm + dot + signed-sqrt gate (sgn(0)==0) +
//                 gated = value * gate + conv RMSNorm -> normed + gate_scalars
// Replaces 4 separate naive dispatches and eliminates key_n, query_n, gated DRAM I/O!
// ============================================================================

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void engram_fused_gate_norm_f4_kernel(__global const float4* res_hc4,
                                               __global const float4* key4,
                                               __global const float4* value4,
                                               __global const float4* w_norm_key4,
                                               __global const float4* w_norm_query4,
                                               __global const float4* w_norm_conv4,
                                               __global float4* normed_out4,
                                               __global float* gate_scalars_out,
                                               __global float* debug_gate_out,
                                               __global float4* debug_gated_out4,
                                               uint T,
                                               uint hc_count,
                                               uint dim4,
                                               float eps) {
  const uint ts = get_group_id(0);
  const uint lid = get_local_id(0);
  if (ts >= T * hc_count) return;
  const uint t = ts / hc_count;
  const uint s = ts % hc_count;
  const float hidden_f = (float)(dim4 * 4u);

  __local float sg_k[8];
  __local float sg_q[8];

  __global const float4* kr = key4 + (ulong)ts * (ulong)dim4;
  __global const float4* qr = res_hc4 + (ulong)ts * (ulong)dim4;
  __global const float4* vr = value4 + (ulong)t * (ulong)dim4;
  __global const float4* wnk = w_norm_key4 + (ulong)s * (ulong)dim4;
  __global const float4* wnq = w_norm_query4 + (ulong)s * (ulong)dim4;
  __global const float4* wnc = w_norm_conv4 + (ulong)s * (ulong)dim4;
  __global float4* dst_norm = normed_out4 + (ulong)ts * (ulong)dim4;
  __global float4* dbg_gated =
      (debug_gated_out4 != 0) ? (debug_gated_out4 + (ulong)ts * (ulong)dim4) : 0;

  // 1. Load key & query into registers (<= 4 float4s per thread for hidden_size <= 2048)
  float4 kreg[4];
  float4 qreg[4];
  float sq_k = 0.0f;
  float sq_q = 0.0f;
  #pragma unroll
  for (uint k = 0; k < 4u; ++k) {
    const uint i = lid + k * 128u;
    if (i < dim4) {
      const float4 kv = kr[i];
      const float4 qv = qr[i];
      kreg[k] = kv;
      qreg[k] = qv;
      sq_k = fma(kv.x, kv.x, fma(kv.y, kv.y, fma(kv.z, kv.z, fma(kv.w, kv.w, sq_k))));
      sq_q = fma(qv.x, qv.x, fma(qv.y, qv.y, fma(qv.z, qv.z, fma(qv.w, qv.w, sq_q))));
    }
  }

  // Reduce BOTH sq_k and sq_q in a single barrier
  const uint sg_id = get_sub_group_id();
  const uint sg_lid = get_sub_group_local_id();
  const float sgk = sub_group_reduce_add(sq_k);
  const float sgq = sub_group_reduce_add(sq_q);
  if (sg_lid == 0u) {
    sg_k[sg_id] = sgk;
    sg_q[sg_id] = sgq;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const float tot_k = sub_group_reduce_add((sg_lid < 8u) ? sg_k[sg_lid] : 0.0f);
  const float tot_q = sub_group_reduce_add((sg_lid < 8u) ? sg_q[sg_lid] : 0.0f);
  barrier(CLK_LOCAL_MEM_FENCE);  // Ensure all subgroups finish reading sg_k/sg_q before reuse
  const float inv_k = rsqrt(tot_k / hidden_f + eps);
  const float inv_q = rsqrt(tot_q / hidden_f + eps);

  // 2. Compute dot(key_n, query_n) entirely in registers
  float dot = 0.0f;
  #pragma unroll
  for (uint k = 0; k < 4u; ++k) {
    const uint i = lid + k * 128u;
    if (i < dim4) {
      const float4 kn = kreg[k] * (inv_k * wnk[i]);
      const float4 qn = qreg[k] * (inv_q * wnq[i]);
      dot = fma(kn.x, qn.x, fma(kn.y, qn.y, fma(kn.z, qn.z, fma(kn.w, qn.w, dot))));
    }
  }
  const float total_dot = wg_reduce_sum_128_sg16(dot, sg_k);
  const float s_val = total_dot * rsqrt(hidden_f);
  // Critical real-weight rule: sgn(0) == 0
  const float sgn = (s_val > 0.0f) ? 1.0f : ((s_val < 0.0f) ? -1.0f : 0.0f);
  const float g = sigmoid_f(sgn * sqrt(fmax(fabs(s_val), 1e-6f)));

  if (lid == 0u) {
    gate_scalars_out[ts] = g;
    if (debug_gate_out != 0) debug_gate_out[ts] = g;
  }

  // 3. Load value, gate it in registers, compute RMSNorm(gated, w_norm_conv)
  float4 greg[4];
  float sq_g = 0.0f;
  const float4 g4 = (float4)(g);
  #pragma unroll
  for (uint k = 0; k < 4u; ++k) {
    const uint i = lid + k * 128u;
    if (i < dim4) {
      const float4 gv = vr[i] * g4;
      greg[k] = gv;
      if (dbg_gated != 0) dbg_gated[i] = gv;
      sq_g = fma(gv.x, gv.x, fma(gv.y, gv.y, fma(gv.z, gv.z, fma(gv.w, gv.w, sq_g))));
    }
  }
  const float tot_g = wg_reduce_sum_128_sg16(sq_g, sg_q);
  const float inv_c = rsqrt(tot_g / hidden_f + eps);

  #pragma unroll
  for (uint k = 0; k < 4u; ++k) {
    const uint i = lid + k * 128u;
    if (i < dim4) {
      dst_norm[i] = greg[k] * (inv_c * wnc[i]);
    }
  }
}

// ============================================================================
// Fused Kernel 2: Depthwise causal dilated conv1d (kernel=4, dilation=3,
//                 [oldest..newest] tap order) + SiLU + residual add
//                 res_hc += value * gate_scalar + silu(conv)
// Keeps 9-element rolling ring buffer in registers for T > 1!
// ============================================================================

__kernel void engram_dilated_conv_add_k4d3_kernel(__global float* res_hc,
                                                  __global const float* value,
                                                  __global const float* gate_scalars,
                                                  __global const float* normed,
                                                  __global const float* w_conv,
                                                  __global float* conv_state,
                                                  __global float* debug_conv_out,
                                                  uint conv_pos,
                                                  uint T,
                                                  uint hc_count,
                                                  uint hidden_size) {
  const uint c = get_global_id(0);
  const uint flat_dim = hc_count * hidden_size;
  if (c >= flat_dim) return;

  const uint s = c / hidden_size;
  const uint d = c % hidden_size;
  const float4 wc = vload4(c, w_conv);  // [oldest=t-9, t-6, t-3, current=t]

  // Load 9-slot history into registers ONCE
  float hist[9];
  #pragma unroll
  for (uint h = 0; h < 9u; ++h) {
    hist[h] = conv_state[(ulong)h * (ulong)flat_dim + (ulong)c];
  }

  uint pos = conv_pos % 9u;
  for (uint t = 0; t < T; ++t) {
    const ulong idx = (ulong)t * (ulong)flat_dim + (ulong)c;
    const float cur = normed[idx];
    // lag 9 -> (pos + 9 - 9) % 9 = pos
    // lag 6 -> (pos + 3) % 9
    // lag 3 -> (pos + 6) % 9
    const uint s0 = pos;
    const uint s1 = (pos >= 6u) ? (pos - 6u) : (pos + 3u);
    const uint s2 = (pos >= 3u) ? (pos - 3u) : (pos + 6u);
    const float acc = fma(wc.w, cur,
                      fma(wc.z, hist[s2],
                      fma(wc.y, hist[s1], wc.x * hist[s0])));
    const float co = silu_f(acc);
    if (debug_conv_out != 0) debug_conv_out[idx] = co;

    const float g = gate_scalars[(ulong)t * (ulong)hc_count + (ulong)s];
    const float gated_v = value[(ulong)t * (ulong)hidden_size + (ulong)d] * g;
    res_hc[idx] = res_hc[idx] + gated_v + co;

    hist[pos] = cur;
    pos = (pos == 8u) ? 0u : (pos + 1u);
  }

  // Write updated 9-slot history back to DRAM ONCE
  #pragma unroll
  for (uint h = 0; h < 9u; ++h) {
    conv_state[(ulong)h * (ulong)flat_dim + (ulong)c] = hist[h];
  }
}

// Ticket 45a: Tree-parent-walk causal dilated conv1d (kernel=4, dilation=3, [oldest..newest] tap
// order) + SiLU + residual add. Reads `conv_state` strictly read-only (`__global const float*`)
// when walking `lag in {3, 6, 9}` hops above root node `0`, leaving `conv_state` untouched for
// post-verify `conv1d_ring_tree_commit_kernel`.
// Mutable args: 7 = conv_pos, 11 = parent_lo, 12 = parent_hi.
__kernel void engram_dilated_conv_add_tree_k4d3_kernel(__global float* res_hc,
                                                       __global const float* value,
                                                       __global const float* gate_scalars,
                                                       __global const float* normed,
                                                       __global const float* w_conv,
                                                       __global const float* conv_state,
                                                       __global float* debug_conv_out,
                                                       uint conv_pos,
                                                       uint B,
                                                       uint hc_count,
                                                       uint hidden_size,
                                                       uint parent_lo,
                                                       uint parent_hi) {
  const uint c = get_global_id(0);
  const uint flat_dim = hc_count * hidden_size;
  if (c >= flat_dim) return;

  const uint s = c / hidden_size;
  const uint d = c % hidden_size;
  const float4 wc = vload4(c, w_conv);  // [oldest=t-9, t-6, t-3, current=t]
  const uint p = conv_pos % 9u;

  // Zero private arrays (`private_size == 0`): avoid `float hist[9]` with runtime index `(p+9-rem)%9`
  // and cache `n0..n7` in scalar registers as rows stream in.
  float n0 = 0.0f, n1 = 0.0f, n2 = 0.0f, n3 = 0.0f;
  float n4 = 0.0f, n5 = 0.0f, n6 = 0.0f, n7 = 0.0f;

#define ENGRAM_TREE_CACHED_NORMED(IDX)                                                        \
  (((IDX) < 8u)                                                                               \
       ? (((IDX) < 4u) ? (((IDX) < 2u) ? (((IDX) == 0u) ? n0 : n1) : (((IDX) == 2u) ? n2 : n3))\
                       : (((IDX) < 6u) ? (((IDX) == 4u) ? n4 : n5) : (((IDX) == 6u) ? n6 : n7)))\
       : normed[(ulong)(IDX) * (ulong)flat_dim + (ulong)c])

#define ENGRAM_TREE_TAP(OUT_TAP, LAG_VAL)                                                     \
  do {                                                                                        \
    uint _cur_n = t;                                                                          \
    uint _rem = (LAG_VAL);                                                                    \
    while (_rem > 0u && _cur_n > 0u) {                                                        \
      const uint _pn =                                                                        \
          (((_cur_n < 8u) ? parent_lo : parent_hi) >> (4u * (_cur_n & 7u))) & 0xFu;           \
      if (_pn >= _cur_n) break;                                                               \
      _cur_n = _pn;                                                                           \
      --_rem;                                                                                 \
    }                                                                                         \
    if (_rem == 0u) {                                                                         \
      (OUT_TAP) = ENGRAM_TREE_CACHED_NORMED(_cur_n);                                          \
    } else {                                                                                  \
      const uint _slot = (p >= _rem) ? (p - _rem) : (p + 9u - _rem);                          \
      (OUT_TAP) = conv_state[(ulong)_slot * (ulong)flat_dim + (ulong)c];                      \
    }                                                                                         \
  } while (0)

  for (uint t = 0u; t < B; ++t) {
    const ulong idx = (ulong)t * (ulong)flat_dim + (ulong)c;
    const float cur = normed[idx];
    if (t == 0u) n0 = cur;
    else if (t == 1u) n1 = cur;
    else if (t == 2u) n2 = cur;
    else if (t == 3u) n3 = cur;
    else if (t == 4u) n4 = cur;
    else if (t == 5u) n5 = cur;
    else if (t == 6u) n6 = cur;
    else if (t == 7u) n7 = cur;

    float tap0, tap1, tap2;
    ENGRAM_TREE_TAP(tap0, 3u);
    ENGRAM_TREE_TAP(tap1, 6u);
    ENGRAM_TREE_TAP(tap2, 9u);

    const float acc = fma(wc.w, cur, fma(wc.z, tap0, fma(wc.y, tap1, wc.x * tap2)));
    const float co = silu_f(acc);
    if (debug_conv_out != 0) debug_conv_out[idx] = co;

    const float g = gate_scalars[(ulong)t * (ulong)hc_count + (ulong)s];
    const float gated_v = value[(ulong)t * (ulong)hidden_size + (ulong)d] * g;
    res_hc[idx] = res_hc[idx] + gated_v + co;
  }

#undef ENGRAM_TREE_TAP
#undef ENGRAM_TREE_CACHED_NORMED
}

// Generic fallback for non-(k=4, d=3) or hidden_size > 2048
__kernel void engram_dilated_conv_add_generic_kernel(__global float* res_hc,
                                                     __global const float* value,
                                                     __global const float* gate_scalars,
                                                     __global const float* normed,
                                                     __global const float* w_conv,
                                                     __global float* conv_state,
                                                     __global float* debug_conv_out,
                                                     uint conv_pos,
                                                     uint T,
                                                     uint hc_count,
                                                     uint hidden_size,
                                                     uint kernel_size,
                                                     uint dilation) {
  const uint c = get_global_id(0);
  const uint flat_dim = hc_count * hidden_size;
  if (c >= flat_dim) return;
  const uint s = c / hidden_size;
  const uint d = c % hidden_size;
  const uint hist_len = (kernel_size > 1u) ? (kernel_size - 1u) * dilation : 0u;
  __global const float* wc = w_conv + (ulong)c * (ulong)kernel_size;

  uint pos = conv_pos % 9u;
  for (uint t = 0; t < T; ++t) {
    const ulong idx = (ulong)t * (ulong)flat_dim + (ulong)c;
    const float cur = normed[idx];
    float acc = wc[kernel_size - 1u] * cur;
    for (uint k = 0; k + 1u < kernel_size; ++k) {
      const uint lag = (kernel_size - 1u - k) * dilation;
      const uint slot = (pos + hist_len - lag) % hist_len;
      acc = fma(wc[k], conv_state[(ulong)slot * (ulong)flat_dim + (ulong)c], acc);
    }
    const float co = silu_f(acc);
    if (debug_conv_out != 0) debug_conv_out[idx] = co;
    const float g = gate_scalars[(ulong)t * (ulong)hc_count + (ulong)s];
    const float gated_v = value[(ulong)t * (ulong)hidden_size + (ulong)d] * g;
    res_hc[idx] = res_hc[idx] + gated_v + co;
    if (hist_len > 0u) {
      conv_state[(ulong)pos * (ulong)flat_dim + (ulong)c] = cur;
      pos = (pos + 1u) % hist_len;
    }
  }
}
