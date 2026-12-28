// Gated DeltaNet chunkwise prefill (exact FP32), C = 16 tokens per chunk, head_k_dim = head_v_dim = 128.
//
// Compiled as its own AOT module with the large (256-entry) GRF file so one SIMD8 thread can keep
// a 128 x 8 slice of the recurrent state S in registers for the whole sequence.
//
// Math (per v-head, chunk of C tokens, S0 = state entering the chunk, Gamma_i = sum_{t<=i} g_t):
//   A_ij   = beta_i exp(Gamma_i - Gamma_j) (k_i . k_j)            (j < i, strictly lower)
//   Tinv   = (I + A)^-1                                           (unit lower triangular)
//   Tb     = Tinv diag(beta),  Tg = Tb diag(exp(Gamma))
//   U      = Tb V - Tg (K S0)                                     (= per-token deltas)
//   O      = scale exp(Gamma) (Q S0) + Mq U,   Mq_ij = scale exp(Gamma_i - Gamma_j)(q_i . k_j), j <= i
//   S_new  = exp(Gamma_C) S0 + K^T diag(exp(Gamma_C - Gamma)) U
// Every exponent is <= 0, so nothing overflows for strong decay. All products are FP32 FMA.
//
// Kernel 1 (deltanet_chunk_prep_c16_kernel): chunk-parallel, one SIMD16 subgroup per (chunk, k-head),
//   writes the small per-(chunk, v-head) operators Tb, Tg, Mq (16x16 each) and the gate vectors.
// Kernel 2 (deltanet_chunk_state_c16_kernel): one SIMD8 subgroup per (v-head, 8 dv columns); dv
//   columns are independent in the delta rule, so S[:, c0:c0+8] never leaves registers.

#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable

#define DN_C 16
#define DN_D 128
// Per-(chunk, v-head) workspace record, in floats: Tb[16][16], Tg[16][16], Mq[16][16], misc[256]
// where misc[0..15] = scale*exp(Gamma_i), misc[16..31] = exp(Gamma_C - Gamma_j),
// misc[32] = exp(Gamma_C).
#define DN_REC 1024u
#define DN_TB 0u
#define DN_TG 256u
#define DN_MQ 512u
#define DN_MISC 768u

inline float bread8(__global const float* p) {
  return as_float(intel_sub_group_block_read((__global const uint*)p));
}

inline void bwrite8(__global float* p, float v) {
  intel_sub_group_block_write((__global uint*)p, as_uint(v));
}

inline float dn_silu(float x) {
  return x * (1.0f / (1.0f + exp(-x)));
}

// ============================================================================
// 3b. Prefill-only fused causal conv1d(k=4) + SiLU + split + per-head L2 norm (T >= 32,
//     head_k_dim == head_v_dim == 128). Reads x once and writes q/k/v once, instead of
//     materializing the SiLU output and re-reading it (halves the DRAM traffic of the pair).
//     One SG16 per (128-channel head slice, 32-token block); lane owns channels 4*lane..+3 and
//     64+4*lane..+3 of the slice (two coalesced 256 B float4 rows per token).
//     Conv arithmetic and tap order are identical to causal_conv1d_silu_k4_prefill_f4_kernel
//     (deltanet_fused.cl). Lives in this large-GRF module: the 2 x float4 weight/history set per
//     lane spills in the 128-entry GRF file at SIMD16.
// ============================================================================

#define DN_CS_TB 32u

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void deltanet_conv_split_l2_prefill_kernel(__global const float4* __restrict__ x4,
                                                    uint x_stride4,
                                                    __global const float* __restrict__ w_conv,
                                                    __global float4* __restrict__ raw_out4,
                                                    __global float4* __restrict__ conv_state4,
                                                    uint conv_pos,
                                                    __global float4* __restrict__ q_out4,
                                                    __global float4* __restrict__ k_out4,
                                                    __global float4* __restrict__ v_out4,
                                                    uint T,
                                                    uint num_k_heads,
                                                    uint num_v_heads,
                                                    float eps) {
  const uint num_slices = 2u * num_k_heads + num_v_heads;
  const uint sg = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  const uint num_tb = (T + DN_CS_TB - 1u) / DN_CS_TB;
  if (sg >= num_slices * num_tb) return;
  const uint slice = sg % num_slices;
  const uint tb = sg / num_slices;
  const uint lane = get_sub_group_local_id();
  const uint channels4 = num_slices * 32u;

  float4 wt0[2], wt1[2], wt2[2], wt3[2];
  uint c4[2];
#pragma unroll
  for (uint h = 0; h < 2u; ++h) {
    c4[h] = slice * 32u + h * 16u + lane;
    const float4 wc0 = vload4(c4[h] * 4u + 0u, w_conv);
    const float4 wc1 = vload4(c4[h] * 4u + 1u, w_conv);
    const float4 wc2 = vload4(c4[h] * 4u + 2u, w_conv);
    const float4 wc3 = vload4(c4[h] * 4u + 3u, w_conv);
    wt0[h] = (float4)(wc0.x, wc1.x, wc2.x, wc3.x);
    wt1[h] = (float4)(wc0.y, wc1.y, wc2.y, wc3.y);
    wt2[h] = (float4)(wc0.z, wc1.z, wc2.z, wc3.z);
    wt3[h] = (float4)(wc0.w, wc1.w, wc2.w, wc3.w);
  }

  const uint t0 = tb * DN_CS_TB;
  const uint t_end = min(t0 + DN_CS_TB, T);
  float4 h0[2], h1[2], h2[2];
  if (tb == 0u) {
    const uint p0 = conv_pos % 3u;
    const uint p1 = (p0 == 2u) ? 0u : (p0 + 1u);
    const uint p2 = (p1 == 2u) ? 0u : (p1 + 1u);
    const uint e0 = (conv_pos + T) % 3u;
    const uint e1 = (e0 == 2u) ? 0u : (e0 + 1u);
    const uint e2 = (e1 == 2u) ? 0u : (e1 + 1u);
#pragma unroll
    for (uint h = 0; h < 2u; ++h) {
      h0[h] = conv_state4[(ulong)p0 * channels4 + c4[h]];
      h1[h] = conv_state4[(ulong)p1 * channels4 + c4[h]];
      h2[h] = conv_state4[(ulong)p2 * channels4 + c4[h]];
      // Same work-item reads the old ring entries above and writes the new ones here.
      if (T >= 3u) {
        conv_state4[(ulong)e0 * channels4 + c4[h]] = x4[(ulong)(T - 3u) * x_stride4 + c4[h]];
        conv_state4[(ulong)e1 * channels4 + c4[h]] = x4[(ulong)(T - 2u) * x_stride4 + c4[h]];
        conv_state4[(ulong)e2 * channels4 + c4[h]] = x4[(ulong)(T - 1u) * x_stride4 + c4[h]];
      } else if (T > 0u) {
        conv_state4[(ulong)e0 * channels4 + c4[h]] = (T == 2u) ? h2[h] : h1[h];
        conv_state4[(ulong)e1 * channels4 + c4[h]] = (T == 2u) ? x4[0ul * x_stride4 + c4[h]] : h2[h];
        conv_state4[(ulong)e2 * channels4 + c4[h]] = x4[(ulong)(T - 1u) * x_stride4 + c4[h]];
      }
    }
  } else {
#pragma unroll
    for (uint h = 0; h < 2u; ++h) {
      h0[h] = x4[(ulong)(t0 - 3u) * x_stride4 + c4[h]];
      h1[h] = x4[(ulong)(t0 - 2u) * x_stride4 + c4[h]];
      h2[h] = x4[(ulong)(t0 - 1u) * x_stride4 + c4[h]];
    }
  }

  const bool is_q = slice < num_k_heads;
  const bool is_k = !is_q && slice < 2u * num_k_heads;
  const uint k_dim4 = num_k_heads * 32u;
  const uint v_dim4 = num_v_heads * 32u;
  __global float4* dst;
  uint dst_stride4;
  if (is_q) {
    dst = q_out4 + slice * 32u;
    dst_stride4 = k_dim4;
  } else if (is_k) {
    dst = k_out4 + (slice - num_k_heads) * 32u;
    dst_stride4 = k_dim4;
  } else {
    dst = v_out4 + (slice - 2u * num_k_heads) * 32u;
    dst_stride4 = v_dim4;
  }

  for (uint t = t0; t < t_end; ++t) {
    float4 y[2];
#pragma unroll
    for (uint h = 0; h < 2u; ++h) {
      const float4 cur = x4[(ulong)t * x_stride4 + c4[h]];
      const float4 acc = fma(wt3[h], cur, fma(wt2[h], h2[h], fma(wt1[h], h1[h], wt0[h] * h0[h])));
      if (raw_out4 != 0) raw_out4[(ulong)t * channels4 + c4[h]] = acc;
      y[h] = (float4)(dn_silu(acc.x), dn_silu(acc.y), dn_silu(acc.z), dn_silu(acc.w));
      h0[h] = h1[h];
      h1[h] = h2[h];
      h2[h] = cur;
    }
    float inv = 1.0f;
    if (is_q || is_k) {
      float sq = fma(y[0].x, y[0].x, fma(y[0].y, y[0].y, fma(y[0].z, y[0].z, y[0].w * y[0].w)));
      sq = fma(y[1].x, y[1].x, fma(y[1].y, y[1].y, fma(y[1].z, y[1].z, fma(y[1].w, y[1].w, sq))));
      inv = rsqrt(sub_group_reduce_add(sq) + eps);
    }
    __global float4* drow = dst + (ulong)t * dst_stride4;
    drow[lane] = y[0] * inv;
    drow[lane + 16u] = y[1] * inv;
  }
}

// acc[i] (lane j) = sum_d rows[i][d] * k_j[d] over d = 0..127 (rows = K or Q of the chunk).
// The 16 broadcast row fragments of the next d-block are prefetched while the current block's
// 256 FMAs run, so the chunk does not pay one memory round trip per d-block.
inline void dn_gram_rows(float* xr, __global const float* base, uint t0, uint last, uint k_dim,
                         uint db) {
#pragma unroll
  for (uint i = 0; i < DN_C; ++i) {
    const ulong row = (ulong)min(t0 + i, last) * k_dim + db;
    xr[i] = as_float(intel_sub_group_block_read((__global const uint*)(base + row)));
  }
}

inline void dn_gram_pass(float* acc, __global const float* kj, __global const float* base,
                         uint t0, uint last, uint k_dim) {
#pragma unroll
  for (uint i = 0; i < DN_C; ++i) acc[i] = 0.0f;
  float xr[DN_C];
  float xn[DN_C] = {0.0f};
  dn_gram_rows(xr, base, t0, last, k_dim, 0u);
  for (uint db = 0; db < DN_D; db += 16u) {
    float kv[16];
#pragma unroll
    for (uint dd = 0; dd < 16u; dd += 4u) {
      const float4 x = vload4(0, kj + db + dd);
      kv[dd + 0u] = x.s0;
      kv[dd + 1u] = x.s1;
      kv[dd + 2u] = x.s2;
      kv[dd + 3u] = x.s3;
    }
    if (db + 16u < DN_D) dn_gram_rows(xn, base, t0, last, k_dim, db + 16u);
#pragma unroll
    for (uint i = 0; i < DN_C; ++i) {
#pragma unroll
      for (uint dd = 0; dd < 16u; ++dd) {
        acc[i] = fma(sub_group_broadcast(xr[i], dd), kv[dd], acc[i]);
      }
    }
    if (db + 16u < DN_D) {
#pragma unroll
      for (uint i = 0; i < DN_C; ++i) xr[i] = xn[i];
    }
  }
}

// ----------------------------------------------------------------------------
// Kernel 1: chunk-parallel prep. One SIMD16 subgroup per (chunk, k-head), 8 per work-group.
// ----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void deltanet_chunk_prep_c16_kernel(__global const float* __restrict__ q,
                                             __global const float* __restrict__ k,
                                             __global const float* __restrict__ g_d,
                                             __global const float* __restrict__ beta,
                                             __global float* __restrict__ ws,
                                             uint T,
                                             uint num_k_heads,
                                             uint num_v_heads) {
  // One subgroup per (chunk, k-head); several subgroups share a work-group so the dispatcher
  // is not limited by its per-Xe-core work-group cap with single-thread groups.
  const uint pair = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  const uint num_chunks = (T + DN_C - 1u) / DN_C;
  if (pair >= num_chunks * num_k_heads) return;
  const uint c = pair / num_k_heads;
  const uint hk = pair % num_k_heads;
  const uint lane = get_sub_group_local_id();
  const uint t0 = c * DN_C;
  const uint last = T - 1u;
  const uint k_dim = num_k_heads * DN_D;
  const float scale = rsqrt((float)DN_D);

  // Clamp padded rows onto the last valid token: every value stays finite, and the padded rows'
  // beta = 0 / g = 0 below makes their contribution exactly zero.
  const uint my_row = min(t0 + lane, last);
  __global const float* kj = k + (ulong)my_row * k_dim + hk * DN_D;
  __global const float* kbase = k + hk * DN_D;
  __global const float* qbase = q + hk * DN_D;

  // KK[i] (lane j) = k_i . k_j,  QK[i] (lane j) = q_i . k_j
  float KK[DN_C];
  float QK[DN_C];
  // Two software-pipelined passes (KK, then QK); see dn_gram_pass.
  dn_gram_pass(KK, kj, kbase, t0, last, k_dim);
  dn_gram_pass(QK, kj, qbase, t0, last, k_dim);
  const bool valid = (t0 + lane) < T;
  for (uint hv = hk; hv < num_v_heads; hv += num_k_heads) {
    const ulong gi = (ulong)(t0 + lane) * num_v_heads + hv;
    const float g = valid ? g_d[gi] : 0.0f;
    const float b = valid ? beta[gi] : 0.0f;
    const float G = sub_group_scan_inclusive_add(g);
    const float GC = sub_group_broadcast(G, DN_C - 1u);
    const float eGam = exp(G);

    // Decay between tokens j < i is exp(Gamma_i - Gamma_j). It is computed from the segment sum
    // D_i(j) = sum_{t=j+1..i} g_t (all terms <= 0, accumulated in token order) instead of the
    // difference of two prefix sums: after a strongly negative gate early in the chunk |Gamma|
    // is large and Gamma_i - Gamma_j would lose ~ulp(|Gamma|) absolute (seen on real layers as
    // a 10-100x larger carried-state error, 08_v2_audit_code_flip.log).
    // Forward substitution: X[i] (lane m) = Tinv[i][m]; X_i = e_i - sum_{j<i} A_ij X_j.
    __global float* rec = ws + ((ulong)c * num_v_heads + hv) * DN_REC;
    float X[DN_C];
    float D = 0.0f;  // D_i(lane j), valid for j <= i
#pragma unroll
    for (uint i = 0; i < DN_C; ++i) {
      if (i > 0u) {
        const float gi_ = sub_group_broadcast(g, i);
        D = (lane < i) ? D + gi_ : 0.0f;
      }
      const float Ei = exp(D);  // exp(Gamma_i - Gamma_j) for lane j <= i
      const float bi = sub_group_broadcast(b, i);
      // A_i (lane j) = beta_i exp(Gamma_i - Gamma_j) KK_ij for j < i
      const float Ai = (lane < i) ? bi * Ei * KK[i] : 0.0f;
      float x = (lane == i) ? 1.0f : 0.0f;
#pragma unroll
      for (uint j = 0; j < i; ++j) {
        x = fma(-sub_group_broadcast(Ai, j), X[j], x);
      }
      X[i] = x;
      const float mq = (lane <= i) ? scale * Ei * QK[i] : 0.0f;
      intel_sub_group_block_write((__global uint*)(rec + DN_MQ + i * DN_C), as_uint(mq));
    }
    // After the loop D = D_{C-1}(j) = Gamma_C - Gamma_j (padded tail rows carry g = 0).
    const float eD = exp(D);

#pragma unroll
    for (uint i = 0; i < DN_C; ++i) {
      const float tb = X[i] * b;
      intel_sub_group_block_write((__global uint*)(rec + DN_TB + i * DN_C), as_uint(tb));
      intel_sub_group_block_write((__global uint*)(rec + DN_TG + i * DN_C), as_uint(tb * eGam));
    }
    intel_sub_group_block_write((__global uint*)(rec + DN_MISC), as_uint(scale * eGam));
    intel_sub_group_block_write((__global uint*)(rec + DN_MISC + 16u), as_uint(eD));
    intel_sub_group_block_write((__global uint*)(rec + DN_MISC + 32u), as_uint(exp(GC)));
  }
}

// ----------------------------------------------------------------------------
// Kernel 2: sequential inter-chunk recurrence with S in registers.
// One SIMD8 subgroup owns S[0:128, c0:c0+8] of one v-head; work-groups hold consecutive column
// tiles of the same head.
// Optional fused epilogue (norm_w != 0, work-group must be exactly 16 subgroups = one v-head):
//   out = RMSNorm(o) * norm_w * gate(z), gate = sigmoid(z) or silu(z), written instead of raw o,
//   so `o` never round-trips through DRAM. Row sums of o^2 are exchanged through a
//   double-buffered 2 KiB SLM tile with one barrier per chunk.
// ----------------------------------------------------------------------------
inline float dn_gate(float z, uint use_sigmoid) {
  const float sg = 1.0f / (1.0f + exp(-z));
  return use_sigmoid ? sg : z * sg;
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void deltanet_chunk_state_c16_kernel(__global const float* __restrict__ q,
                                              __global const float* __restrict__ k,
                                              __global const float* __restrict__ v,
                                              __global const float* __restrict__ ws,
                                              __global float* __restrict__ state,
                                              __global float* __restrict__ out,
                                              uint T,
                                              uint num_k_heads,
                                              uint num_v_heads,
                                              __global const float* __restrict__ norm_w,
                                              __global const float* __restrict__ z,
                                              uint z_offset,
                                              uint z_stride,
                                              float eps,
                                              uint use_sigmoid,
                                              uint norm_untied) {
  __local float red[2][16][DN_C];
  const uint sg = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  const uint hv = sg >> 4;  // 16 column tiles of 8 per head
  if (hv >= num_v_heads) return;
  const uint c0 = (sg & 15u) * 8u;
  const uint hk = hv % num_k_heads;
  const uint k_dim = num_k_heads * DN_D;
  const uint v_dim = num_v_heads * DN_D;
  const uint last = T - 1u;
  const uint lane = get_sub_group_local_id();
  const uint sgl = get_sub_group_id();
  const bool fuse_norm = (norm_w != 0);
  const float nw = fuse_norm
                       ? norm_w[(norm_untied ? (ulong)(hv * DN_D) : 0ul) + (ulong)(c0 + lane)]
                       : 0.0f;

  __global float* Sg = state + (ulong)hv * DN_D * DN_D + c0;
  float S[DN_D];
#pragma unroll
  for (uint r = 0; r < DN_D; ++r) S[r] = bread8(Sg + r * DN_D);

  __global const float* kbase = k + hk * DN_D;
  __global const float* qbase = q + hk * DN_D;
  __global const float* vbase = v + hv * DN_D + c0;
  __global float* obase = out + hv * DN_D + c0;

  const uint num_chunks = (T + DN_C - 1u) / DN_C;
  for (uint c = 0; c < num_chunks; ++c) {
    const uint t0 = c * DN_C;
    __global const float* rec = ws + ((ulong)c * num_v_heads + hv) * DN_REC;
    // Padded tail rows are clamped onto the last token (finite values; their weights are zero).
#define ROW(i) ((uint)min(t0 + (i), last))

    // Phase 1: KS = K S0, QS = Q S0 (16 x 8 each).
    float KS[DN_C];
    float QS[DN_C];
#pragma unroll
    for (uint i = 0; i < DN_C; ++i) {
      KS[i] = 0.0f;
      QS[i] = 0.0f;
    }
    // The rb loops are macro-expanded so every S[] index is a compile-time constant (IGC would
    // otherwise demote S to private memory). Each rb step keeps 32 independent accumulators live.
#define DN_P1(rb)                                                                        \
  {                                                                                      \
    float kb[DN_C];                                                                      \
    float qb[DN_C];                                                                      \
    _Pragma("unroll") for (uint i = 0; i < DN_C; ++i) {                                  \
      kb[i] = bread8(kbase + ROW(i) * k_dim + (rb) * 8u);                                \
      qb[i] = bread8(qbase + ROW(i) * k_dim + (rb) * 8u);                                \
    }                                                                                    \
    _Pragma("unroll") for (uint rr = 0; rr < 8u; ++rr) {                                 \
      const float s = S[(rb) * 8u + rr];                                                 \
      _Pragma("unroll") for (uint i = 0; i < DN_C; ++i) {                                \
        KS[i] = fma(sub_group_broadcast(kb[i], rr), s, KS[i]);                           \
        QS[i] = fma(sub_group_broadcast(qb[i], rr), s, QS[i]);                           \
      }                                                                                  \
    }                                                                                    \
  }
    DN_P1(0) DN_P1(1) DN_P1(2) DN_P1(3) DN_P1(4) DN_P1(5) DN_P1(6) DN_P1(7)
    DN_P1(8) DN_P1(9) DN_P1(10) DN_P1(11) DN_P1(12) DN_P1(13) DN_P1(14) DN_P1(15)
#undef DN_P1

    // Phase 2: U = Tb V - Tg KS (lower triangular).
    float V[DN_C];
#pragma unroll
    for (uint j = 0; j < DN_C; ++j) V[j] = bread8(vbase + ROW(j) * v_dim);
    float U[DN_C];
#pragma unroll
    for (uint i = 0; i < DN_C; ++i) {
      const float tb0 = bread8(rec + DN_TB + i * DN_C);
      const float tb1 = bread8(rec + DN_TB + i * DN_C + 8u);
      const float tg0 = bread8(rec + DN_TG + i * DN_C);
      const float tg1 = bread8(rec + DN_TG + i * DN_C + 8u);
      float u = 0.0f;
#pragma unroll
      for (uint j = 0; j <= i; ++j) {
        const float tbj = (j < 8u) ? sub_group_broadcast(tb0, j) : sub_group_broadcast(tb1, j - 8u);
        const float tgj = (j < 8u) ? sub_group_broadcast(tg0, j) : sub_group_broadcast(tg1, j - 8u);
        u = fma(tbj, V[j], u);
        u = fma(-tgj, KS[j], u);
      }
      U[i] = u;
    }

    // Phase 3: O = scale exp(Gamma) QS + Mq U.
    const float eg0 = bread8(rec + DN_MISC);
    const float eg1 = bread8(rec + DN_MISC + 8u);
    const float ed0 = bread8(rec + DN_MISC + 16u);
    const float ed1 = bread8(rec + DN_MISC + 24u);
    const float gC = rec[DN_MISC + 32u];
    float O[DN_C];
#pragma unroll
    for (uint i = 0; i < DN_C; ++i) {
      const float m0 = bread8(rec + DN_MQ + i * DN_C);
      const float m1 = bread8(rec + DN_MQ + i * DN_C + 8u);
      const float egi = (i < 8u) ? sub_group_broadcast(eg0, i) : sub_group_broadcast(eg1, i - 8u);
      float o = egi * QS[i];
#pragma unroll
      for (uint j = 0; j <= i; ++j) {
        const float mj = (j < 8u) ? sub_group_broadcast(m0, j) : sub_group_broadcast(m1, j - 8u);
        o = fma(mj, U[j], o);
      }
      O[i] = o;
    }
    if (!fuse_norm) {
#pragma unroll
      for (uint i = 0; i < DN_C; ++i) {
        if (t0 + i < T) bwrite8(obase + (ulong)(t0 + i) * v_dim, O[i]);
      }
    } else {
      const uint cb = c & 1u;
      // Gate loads are issued before the reduction so their latency overlaps the barrier.
      float G8[DN_C];
#pragma unroll
      for (uint i = 0; i < DN_C; ++i) {
        G8[i] = z[(ulong)ROW(i) * z_stride + z_offset + hv * DN_D + c0 + lane];
      }
#pragma unroll
      for (uint i = 0; i < DN_C; ++i) {
        const float sq = sub_group_reduce_add(O[i] * O[i]);
        if (lane == 0u) red[cb][sgl][i] = sq;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      float tot_a = 0.0f;  // row `lane`
      float tot_b = 0.0f;  // row `lane + 8`
#pragma unroll
      for (uint s2 = 0; s2 < 16u; ++s2) {
        tot_a += red[cb][s2][lane];
        tot_b += red[cb][s2][lane + 8u];
      }
      const float inv_a = rsqrt(tot_a * (1.0f / (float)DN_D) + eps);
      const float inv_b = rsqrt(tot_b * (1.0f / (float)DN_D) + eps);
#pragma unroll
      for (uint i = 0; i < DN_C; ++i) {
        if (t0 + i < T) {
          const float inv = (i < 8u) ? sub_group_broadcast(inv_a, i) : sub_group_broadcast(inv_b, i - 8u);
          bwrite8(obase + (ulong)(t0 + i) * v_dim, O[i] * (inv * nw) * dn_gate(G8[i], use_sigmoid));
        }
      }
    }

    // Phase 4: S = exp(Gamma_C) S + K^T diag(exp(Gamma_C - Gamma)) U.
#pragma unroll
    for (uint i = 0; i < DN_C; ++i) {
      const float edi = (i < 8u) ? sub_group_broadcast(ed0, i) : sub_group_broadcast(ed1, i - 8u);
      U[i] *= edi;
    }
// Two 8-row blocks per step: 16 independent update chains of depth 16.
#define DN_P4(rb)                                                                        \
  {                                                                                      \
    float ka[DN_C];                                                                      \
    float kc[DN_C];                                                                      \
    _Pragma("unroll") for (uint i = 0; i < DN_C; ++i) {                                  \
      ka[i] = bread8(kbase + ROW(i) * k_dim + (rb) * 8u);                                \
      kc[i] = bread8(kbase + ROW(i) * k_dim + (rb) * 8u + 8u);                           \
    }                                                                                    \
    float sa[8];                                                                         \
    float sc[8];                                                                         \
    _Pragma("unroll") for (uint rr = 0; rr < 8u; ++rr) {                                 \
      sa[rr] = S[(rb) * 8u + rr] * gC;                                                   \
      sc[rr] = S[(rb) * 8u + 8u + rr] * gC;                                              \
    }                                                                                    \
    _Pragma("unroll") for (uint i = 0; i < DN_C; ++i) {                                  \
      _Pragma("unroll") for (uint rr = 0; rr < 8u; ++rr) {                               \
        sa[rr] = fma(sub_group_broadcast(ka[i], rr), U[i], sa[rr]);                      \
        sc[rr] = fma(sub_group_broadcast(kc[i], rr), U[i], sc[rr]);                      \
      }                                                                                  \
    }                                                                                    \
    _Pragma("unroll") for (uint rr = 0; rr < 8u; ++rr) {                                 \
      S[(rb) * 8u + rr] = sa[rr];                                                        \
      S[(rb) * 8u + 8u + rr] = sc[rr];                                                   \
    }                                                                                    \
  }
    DN_P4(0) DN_P4(2) DN_P4(4) DN_P4(6) DN_P4(8) DN_P4(10) DN_P4(12) DN_P4(14)
#undef DN_P4
#undef ROW
  }

#pragma unroll
  for (uint r = 0; r < DN_D; ++r) bwrite8(Sg + r * DN_D, S[r]);
}


// ============================================================================
// 4. Ticket 49 (v1.4): `fla` Unfused 4-Kernel `C=64` XMX (`dpas.8x8x16`)
//    WY-Representation Gated DeltaNet Prefill (`head_k_dim == head_v_dim == 128`).
//
//    Workspace per (chunk, v-head):
//      ws_f32: DN64_F32_REC = 4480 floats (17,920 B)
//        [0..4095]     A_f32[64][64] (strictly lower triangular, FP32)
//        [4096..4159]  g_raw[64]     (0 for padded tail)
//        [4160..4223]  beta[64]      (0 for padded tail)
//        [4224..4287]  exp(g_cum[i])
//        [4288..4351]  scale * exp(g_cum[i])
//        [4352..4415]  exp(g_cum[63] - g_cum[j])  (exact reverse suffix sum)
//        [4416]        exp(g_cum[63])
//      ws_f16: DN64_F16_REC = 28672 ushorts (57,344 B)
//        [0..4095]     Mq_f16[64][64]
//        [4096..8191]  Tb_f16[64][64] = T * diag(beta)
//        [8192..12287] Tg_f16[64][64] = T * diag(beta * exp(g_cum))
//        [12288..20479] W_f16[64][128] = Tg_f16 @ K
//        [20480..28671] U_f16[64][128] = Tb_f16 @ V
// ============================================================================

#define DN64_C           64u
#define DN64_D           128u
#define DN64_F32_REC     4480u
#define DN64_A              0u
#define DN64_G_RAW       4096u
#define DN64_BETA        4160u
#define DN64_EXP_G       4224u
#define DN64_SCALE_EXP_G 4288u
#define DN64_EXP_END_G   4352u
#define DN64_EXP_GC      4416u

#define DN64_F16_REC    28672u
#define DN64_MQ             0u
#define DN64_TB          4096u
#define DN64_TG          8192u
#define DN64_W          12288u
#define DN64_U          20480u

// ----------------------------------------------------------------------------
// Kernel 1: Chunk-parallel K*K^T and Q*K^T via dpas.8x8x16 + exact causal decay.
// Grid: num_chunks * num_v_heads WGs, local 128 (16 SIMD8 subgroups).
// SLM: 4.75 KiB. Peak GRFs: ~100.
// ----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void deltanet_chunk64_kkt_xmx_kernel(__global const float* __restrict__ q,
                                              __global const float* __restrict__ k,
                                              __global const float* __restrict__ g_d,
                                              __global const float* __restrict__ beta,
                                              __global float* __restrict__ ws_f32,
                                              __global ushort* __restrict__ ws_f16,
                                              uint T,
                                              uint num_k_heads,
                                              uint num_v_heads) {
  const uint wg = get_group_id(0);
  const uint num_chunks = (T + DN64_C - 1u) / DN64_C;
  if (wg >= num_chunks * num_v_heads) return;

  const uint c = wg / num_v_heads;
  const uint hv = wg % num_v_heads;
  const uint hk = hv % num_k_heads;
  const uint t0 = c * DN64_C;
  const uint k_dim = num_k_heads * DN64_D;
  const float scale = rsqrt((float)DN64_D);

  const uint lid = get_local_id(0);            // 0..127
  const uint sg = get_sub_group_id();          // 0..15
  const uint lane = get_sub_group_local_id();  // 0..7
  const uint sg_m = sg >> 2;                   // 0..3 -> 16 rows
  const uint sg_n = sg & 3u;                   // 0..3 -> 16 cols
  const uint row0 = sg_m * 16u;
  const uint col0 = sg_n * 16u;

  __local uint slm_k[64][8];
  __local uint slm_q[64][8];
  __local float slm_g[64];
  __local float slm_b[64];

  float8 kk00 = (float8)(0.0f), kk01 = (float8)(0.0f);
  float8 kk10 = (float8)(0.0f), kk11 = (float8)(0.0f);
  float8 qk00 = (float8)(0.0f), qk01 = (float8)(0.0f);
  float8 qk10 = (float8)(0.0f), qk11 = (float8)(0.0f);

  for (uint d0 = 0u; d0 < DN64_D; d0 += 16u) {
    for (uint idx = lid; idx < 512u; idx += 128u) {
      const uint r = idx >> 3;
      const uint u = idx & 7u;
      uint kp = 0u, qp = 0u;
      if (t0 + r < T) {
        const ulong off = (ulong)(t0 + r) * (ulong)k_dim + (ulong)hk * 128ul + (ulong)(d0 + u * 2u);
        kp = as_uint((half2)((half)k[off], (half)k[off + 1ul]));
        qp = as_uint((half2)((half)q[off], (half)q[off + 1ul]));
      }
      slm_k[r][u] = kp;
      slm_q[r][u] = qp;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg_n <= sg_m) {
      const uint ca = col0 + lane;
      const uint cb = col0 + 8u + lane;
      const int8 bk0 = (int8)(
          (int)slm_k[ca][0], (int)slm_k[ca][1], (int)slm_k[ca][2], (int)slm_k[ca][3],
          (int)slm_k[ca][4], (int)slm_k[ca][5], (int)slm_k[ca][6], (int)slm_k[ca][7]);
      const int8 bk1 = (int8)(
          (int)slm_k[cb][0], (int)slm_k[cb][1], (int)slm_k[cb][2], (int)slm_k[cb][3],
          (int)slm_k[cb][4], (int)slm_k[cb][5], (int)slm_k[cb][6], (int)slm_k[cb][7]);

      const int8 ak0 = (int8)(
          (int)slm_k[row0 + 0u][lane], (int)slm_k[row0 + 1u][lane],
          (int)slm_k[row0 + 2u][lane], (int)slm_k[row0 + 3u][lane],
          (int)slm_k[row0 + 4u][lane], (int)slm_k[row0 + 5u][lane],
          (int)slm_k[row0 + 6u][lane], (int)slm_k[row0 + 7u][lane]);
      kk00 = intel_sub_group_f16_f16_matrix_mad_k16(ak0, bk0, kk00);
      kk01 = intel_sub_group_f16_f16_matrix_mad_k16(ak0, bk1, kk01);

      const int8 aq0 = (int8)(
          (int)slm_q[row0 + 0u][lane], (int)slm_q[row0 + 1u][lane],
          (int)slm_q[row0 + 2u][lane], (int)slm_q[row0 + 3u][lane],
          (int)slm_q[row0 + 4u][lane], (int)slm_q[row0 + 5u][lane],
          (int)slm_q[row0 + 6u][lane], (int)slm_q[row0 + 7u][lane]);
      qk00 = intel_sub_group_f16_f16_matrix_mad_k16(aq0, bk0, qk00);
      qk01 = intel_sub_group_f16_f16_matrix_mad_k16(aq0, bk1, qk01);

      const int8 ak1 = (int8)(
          (int)slm_k[row0 +  8u][lane], (int)slm_k[row0 +  9u][lane],
          (int)slm_k[row0 + 10u][lane], (int)slm_k[row0 + 11u][lane],
          (int)slm_k[row0 + 12u][lane], (int)slm_k[row0 + 13u][lane],
          (int)slm_k[row0 + 14u][lane], (int)slm_k[row0 + 15u][lane]);
      kk10 = intel_sub_group_f16_f16_matrix_mad_k16(ak1, bk0, kk10);
      kk11 = intel_sub_group_f16_f16_matrix_mad_k16(ak1, bk1, kk11);

      const int8 aq1 = (int8)(
          (int)slm_q[row0 +  8u][lane], (int)slm_q[row0 +  9u][lane],
          (int)slm_q[row0 + 10u][lane], (int)slm_q[row0 + 11u][lane],
          (int)slm_q[row0 + 12u][lane], (int)slm_q[row0 + 13u][lane],
          (int)slm_q[row0 + 14u][lane], (int)slm_q[row0 + 15u][lane]);
      qk10 = intel_sub_group_f16_f16_matrix_mad_k16(aq1, bk0, qk10);
      qk11 = intel_sub_group_f16_f16_matrix_mad_k16(aq1, bk1, qk11);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  __global float* rec_f32 = ws_f32 + (ulong)wg * (ulong)DN64_F32_REC;
  __global ushort* rec_f16 = ws_f16 + (ulong)wg * (ulong)DN64_F16_REC;

  if (lid < DN64_C) {
    const bool valid = (t0 + lid) < T;
    const ulong gi = (ulong)(t0 + lid) * (ulong)num_v_heads + (ulong)hv;
    const float gv = valid ? g_d[gi] : 0.0f;
    const float bv = valid ? beta[gi] : 0.0f;
    slm_g[lid] = gv;
    slm_b[lid] = bv;
    rec_f32[DN64_G_RAW + lid] = gv;
    rec_f32[DN64_BETA + lid] = bv;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  if (lid == 0u) {
    float g_acc = 0.0f;
    for (uint i = 0u; i < DN64_C; ++i) {
      g_acc += slm_g[i];
      const float eg = exp(g_acc);
      rec_f32[DN64_EXP_G + i] = eg;
      rec_f32[DN64_SCALE_EXP_G + i] = scale * eg;
    }
    rec_f32[DN64_EXP_GC] = exp(g_acc);
    float rem = 0.0f;
    for (int j = (int)DN64_C - 1; j >= 0; --j) {
      rec_f32[DN64_EXP_END_G + (uint)j] = exp(rem);
      rem += slm_g[j];
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

#define DN64_STORE_KK_QK_TILE(R_OFF, C_OFF, KK_V, QK_V)                                     \
  do {                                                                                      \
    const uint _j = col0 + (C_OFF) + lane;                                                  \
    const uint _rbase = row0 + (R_OFF);                                                     \
    float _D = 0.0f;                                                                        \
    if (_j < _rbase) {                                                                      \
      for (uint _r = _j + 1u; _r < _rbase; ++_r) _D += slm_g[_r];                           \
    }                                                                                       \
    const float _kk[8] = {(KK_V).s0, (KK_V).s1, (KK_V).s2, (KK_V).s3,                       \
                          (KK_V).s4, (KK_V).s5, (KK_V).s6, (KK_V).s7};                      \
    const float _qk[8] = {(QK_V).s0, (QK_V).s1, (QK_V).s2, (QK_V).s3,                       \
                          (QK_V).s4, (QK_V).s5, (QK_V).s6, (QK_V).s7};                      \
    for (uint _m = 0u; _m < 8u; ++_m) {                                                     \
      const uint _i = _rbase + _m;                                                          \
      if (_i > _j) _D += slm_g[_i];                                                         \
      const float _eD = (_j <= _i) ? exp(_D) : 0.0f;                                        \
      rec_f32[DN64_A + _i * 64u + _j] = (_j < _i) ? (slm_b[_i] * _eD * _kk[_m]) : 0.0f;     \
      rec_f16[DN64_MQ + _i * 64u + _j] =                                                    \
          (_j <= _i) ? as_ushort((half)(scale * _eD * _qk[_m])) : (ushort)0u;               \
    }                                                                                       \
  } while (0)

  if (sg_n <= sg_m) {
    DN64_STORE_KK_QK_TILE(0u, 0u, kk00, qk00);
    DN64_STORE_KK_QK_TILE(0u, 8u, kk01, qk01);
    DN64_STORE_KK_QK_TILE(8u, 0u, kk10, qk10);
    DN64_STORE_KK_QK_TILE(8u, 8u, kk11, qk11);
  } else {
    for (uint m = 0u; m < 16u; ++m) {
      const uint i = row0 + m;
      rec_f32[DN64_A + i * 64u + col0 + lane] = 0.0f;
      rec_f32[DN64_A + i * 64u + col0 + 8u + lane] = 0.0f;
      rec_f16[DN64_MQ + i * 64u + col0 + lane] = (ushort)0u;
      rec_f16[DN64_MQ + i * 64u + col0 + 8u + lane] = (ushort)0u;
    }
  }
#undef DN64_STORE_KK_QK_TILE
}

// ----------------------------------------------------------------------------
// Kernel 2: 16x16 block-hierarchical exact FP32 unit lower-triangular inversion
//   T = (I + A)^(-1) -> writes Tb_f16 = T*diag(beta), Tg_f16 = Tb*diag(exp(g_cum)).
// Grid: num_chunks * num_v_heads WGs, local 64 (4 SIMD16 subgroups).
// SLM: 16.5 KiB. Peak GRFs: ~40 (zero spills).
// ----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void deltanet_chunk64_solve_tril_kernel(__global const float* __restrict__ ws_f32,
                                                 __global ushort* __restrict__ ws_f16,
                                                 uint num_chunks,
                                                 uint num_v_heads) {
  const uint wg = get_group_id(0);
  if (wg >= num_chunks * num_v_heads) return;

  const uint sg = get_sub_group_id();          // 0..3
  const uint lane = get_sub_group_local_id();  // 0..15
  const uint lid = get_local_id(0);            // 0..63

  __global const float* rec_f32 = ws_f32 + (ulong)wg * (ulong)DN64_F32_REC;
  __global const float* A_g = rec_f32 + DN64_A;
  __global ushort* rec_f16 = ws_f16 + (ulong)wg * (ulong)DN64_F16_REC;

  __local float T_slm[64][64];
  __local float B_slm[64];
  __local float EG_slm[64];

  B_slm[lid] = rec_f32[DN64_BETA + lid];
  EG_slm[lid] = rec_f32[DN64_EXP_G + lid];

  // Stage 1: Invert all 4 diagonal 16x16 blocks in parallel (1 SG16 per block).
  {
    const uint b0 = sg * 16u;
    float X[16];
    for (uint i = 0u; i < 16u; ++i) {
      const float a_ij = (lane < i) ? A_g[(b0 + i) * 64u + b0 + lane] : 0.0f;
      float x = (lane == i) ? 1.0f : 0.0f;
      for (uint j = 0u; j < i; ++j) {
        x = fma(-sub_group_broadcast(a_ij, j), X[j], x);
      }
      X[i] = x;
      T_slm[b0 + i][b0 + lane] = x;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Stage 2a: First sub-diagonal blocks T10 (sg=0), T21 (sg=1), T32 (sg=2).
  if (sg < 3u) {
    const uint rb = (sg + 1u) * 16u;
    const uint cb = sg * 16u;
    float M[16];
    for (uint i = 0u; i < 16u; ++i) {
      float acc = 0.0f;
      for (uint k = 0u; k < 16u; ++k) {
        acc = fma(A_g[(rb + i) * 64u + cb + k], T_slm[cb + k][cb + lane], acc);
      }
      M[i] = acc;
    }
    for (uint i = 0u; i < 16u; ++i) {
      float acc = 0.0f;
      for (uint k = 0u; k <= i; ++k) {
        acc = fma(-T_slm[rb + i][rb + k], M[k], acc);
      }
      T_slm[rb + i][cb + lane] = acc;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Stage 2b: Second sub-diagonal blocks T20 (sg=0) and T31 (sg=1).
  if (sg < 2u) {
    const uint rb = (sg + 2u) * 16u;
    const uint mb = (sg + 1u) * 16u;
    const uint cb = sg * 16u;
    float M[16];
    for (uint i = 0u; i < 16u; ++i) {
      float acc = 0.0f;
      for (uint k = 0u; k < 16u; ++k) {
        acc = fma(A_g[(rb + i) * 64u + cb + k], T_slm[cb + k][cb + lane], acc);
        acc = fma(A_g[(rb + i) * 64u + mb + k], T_slm[mb + k][cb + lane], acc);
      }
      M[i] = acc;
    }
    for (uint i = 0u; i < 16u; ++i) {
      float acc = 0.0f;
      for (uint k = 0u; k <= i; ++k) {
        acc = fma(-T_slm[rb + i][rb + k], M[k], acc);
      }
      T_slm[rb + i][cb + lane] = acc;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Stage 2c: Bottom-left block T30 (sg=0).
  if (sg == 0u) {
    float M[16];
    for (uint i = 0u; i < 16u; ++i) {
      float acc = 0.0f;
      for (uint k = 0u; k < 48u; ++k) {
        acc = fma(A_g[(48u + i) * 64u + k], T_slm[k][lane], acc);
      }
      M[i] = acc;
    }
    for (uint i = 0u; i < 16u; ++i) {
      float acc = 0.0f;
      for (uint k = 0u; k <= i; ++k) {
        acc = fma(-T_slm[48u + i][48u + k], M[k], acc);
      }
      T_slm[48u + i][lane] = acc;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Write Tb_f16 = T * diag(beta) and Tg_f16 = Tb * diag(exp(g_cum)).
  for (uint r = sg; r < DN64_C; r += 4u) {
    for (uint c_blk = 0u; c_blk < 4u; ++c_blk) {
      const uint j = c_blk * 16u + lane;
      float tb = 0.0f, tg = 0.0f;
      if (j <= r) {
        tb = T_slm[r][j] * B_slm[j];
        tg = tb * EG_slm[j];
      }
      rec_f16[DN64_TB + r * 64u + j] = as_ushort((half)tb);
      rec_f16[DN64_TG + r * 64u + j] = as_ushort((half)tg);
    }
  }
}

// ----------------------------------------------------------------------------
// Kernel 3: Chunk-parallel WY transform via dpas.8x8x16.
//   U_f16[64, 128] = Tb_f16[64, 64] @ V[64, 128]
//   W_f16[64, 128] = Tg_f16[64, 64] @ K[64, 128]
// Grid: num_chunks * num_v_heads WGs, local 128 (16 SIMD8 subgroups).
// SLM: 6 KiB. Peak GRFs: ~96.
// ----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void deltanet_chunk64_wy_xmx_kernel(__global const float* __restrict__ k,
                                             __global const float* __restrict__ v,
                                             __global ushort* __restrict__ ws_f16,
                                             uint T,
                                             uint num_k_heads,
                                             uint num_v_heads) {
  const uint wg = get_group_id(0);
  const uint num_chunks = (T + DN64_C - 1u) / DN64_C;
  if (wg >= num_chunks * num_v_heads) return;

  const uint c = wg / num_v_heads;
  const uint hv = wg % num_v_heads;
  const uint hk = hv % num_k_heads;
  const uint t0 = c * DN64_C;
  const uint k_dim = num_k_heads * DN64_D;
  const uint v_dim = num_v_heads * DN64_D;

  const uint lid = get_local_id(0);            // 0..127
  const uint sg = get_sub_group_id();          // 0..15
  const uint lane = get_sub_group_local_id();  // 0..7
  const uint sg_m = sg >> 2;                   // 0..3 -> 16 rows
  const uint sg_n = sg & 3u;                   // 0..3 -> 32 cols (4 x 8)
  const uint rm0 = sg_m * 16u;
  const uint rn0 = sg_n * 32u;

  __global ushort* rec_f16 = ws_f16 + (ulong)wg * (ulong)DN64_F16_REC;
  __local uint slm_t[64][8];
  __local uint slm_kv[128][8];

#define DN64_WY_STORE_COL8(DST_OFF, CVEC, R_OFF, COL_OFF)                                         \
  do {                                                                                            \
    const uint _col = rn0 + (COL_OFF) + lane;                                                     \
    rec_f16[(DST_OFF) + (rm0 + (R_OFF) + 0u) * 128u + _col] = as_ushort((half)(CVEC).s0);         \
    rec_f16[(DST_OFF) + (rm0 + (R_OFF) + 1u) * 128u + _col] = as_ushort((half)(CVEC).s1);         \
    rec_f16[(DST_OFF) + (rm0 + (R_OFF) + 2u) * 128u + _col] = as_ushort((half)(CVEC).s2);         \
    rec_f16[(DST_OFF) + (rm0 + (R_OFF) + 3u) * 128u + _col] = as_ushort((half)(CVEC).s3);         \
    rec_f16[(DST_OFF) + (rm0 + (R_OFF) + 4u) * 128u + _col] = as_ushort((half)(CVEC).s4);         \
    rec_f16[(DST_OFF) + (rm0 + (R_OFF) + 5u) * 128u + _col] = as_ushort((half)(CVEC).s5);         \
    rec_f16[(DST_OFF) + (rm0 + (R_OFF) + 6u) * 128u + _col] = as_ushort((half)(CVEC).s6);         \
    rec_f16[(DST_OFF) + (rm0 + (R_OFF) + 7u) * 128u + _col] = as_ushort((half)(CVEC).s7);         \
  } while (0)

#define DN64_RUN_WY_GEMM(T_OFF, SRC_PTR, SRC_STRIDE, SRC_H_OFF, DST_OFF)                          \
  do {                                                                                            \
    float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f), c02 = (float8)(0.0f), c03 = (float8)(0.0f);\
    float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f), c12 = (float8)(0.0f), c13 = (float8)(0.0f);\
    for (uint k0 = 0u; k0 < DN64_C; k0 += 16u) {                                                  \
      for (uint idx = lid; idx < 512u; idx += 128u) {                                             \
        const uint r = idx >> 3;                                                                  \
        const uint u = idx & 7u;                                                                  \
        const uint off_t = (T_OFF) + r * 64u + k0 + u * 2u;                                       \
        slm_t[r][u] = (uint)rec_f16[off_t] | ((uint)rec_f16[off_t + 1u] << 16);                   \
      }                                                                                           \
      for (uint idx = lid; idx < 1024u; idx += 128u) {                                            \
        const uint n = idx >> 3;                                                                  \
        const uint u = idx & 7u;                                                                  \
        const uint r0 = t0 + k0 + u * 2u;                                                         \
        const float v0 = (r0 < T) ? (SRC_PTR)[(ulong)r0 * (ulong)(SRC_STRIDE) + (SRC_H_OFF) + n] : 0.0f; \
        const float v1 = (r0 + 1u < T) ? (SRC_PTR)[(ulong)(r0 + 1u) * (ulong)(SRC_STRIDE) + (SRC_H_OFF) + n] : 0.0f; \
        slm_kv[n][u] = as_uint((half2)((half)v0, (half)v1));                                      \
      }                                                                                           \
      barrier(CLK_LOCAL_MEM_FENCE);                                                               \
      const int8 a0 = (int8)(                                                                     \
          (int)slm_t[rm0 + 0u][lane], (int)slm_t[rm0 + 1u][lane],                                 \
          (int)slm_t[rm0 + 2u][lane], (int)slm_t[rm0 + 3u][lane],                                 \
          (int)slm_t[rm0 + 4u][lane], (int)slm_t[rm0 + 5u][lane],                                 \
          (int)slm_t[rm0 + 6u][lane], (int)slm_t[rm0 + 7u][lane]);                                \
      const int8 a1 = (int8)(                                                                     \
          (int)slm_t[rm0 +  8u][lane], (int)slm_t[rm0 +  9u][lane],                               \
          (int)slm_t[rm0 + 10u][lane], (int)slm_t[rm0 + 11u][lane],                               \
          (int)slm_t[rm0 + 12u][lane], (int)slm_t[rm0 + 13u][lane],                               \
          (int)slm_t[rm0 + 14u][lane], (int)slm_t[rm0 + 15u][lane]);                              \
      const uint n0 = rn0 +  0u + lane;                                                           \
      const uint n1 = rn0 +  8u + lane;                                                           \
      const uint n2 = rn0 + 16u + lane;                                                           \
      const uint n3 = rn0 + 24u + lane;                                                           \
      const int8 b0 = (int8)(                                                                     \
          (int)slm_kv[n0][0], (int)slm_kv[n0][1], (int)slm_kv[n0][2], (int)slm_kv[n0][3],         \
          (int)slm_kv[n0][4], (int)slm_kv[n0][5], (int)slm_kv[n0][6], (int)slm_kv[n0][7]);        \
      c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b0, c00);                                  \
      c10 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b0, c10);                                  \
      const int8 b1 = (int8)(                                                                     \
          (int)slm_kv[n1][0], (int)slm_kv[n1][1], (int)slm_kv[n1][2], (int)slm_kv[n1][3],         \
          (int)slm_kv[n1][4], (int)slm_kv[n1][5], (int)slm_kv[n1][6], (int)slm_kv[n1][7]);        \
      c01 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b1, c01);                                  \
      c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b1, c11);                                  \
      const int8 b2 = (int8)(                                                                     \
          (int)slm_kv[n2][0], (int)slm_kv[n2][1], (int)slm_kv[n2][2], (int)slm_kv[n2][3],         \
          (int)slm_kv[n2][4], (int)slm_kv[n2][5], (int)slm_kv[n2][6], (int)slm_kv[n2][7]);        \
      c02 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b2, c02);                                  \
      c12 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b2, c12);                                  \
      const int8 b3 = (int8)(                                                                     \
          (int)slm_kv[n3][0], (int)slm_kv[n3][1], (int)slm_kv[n3][2], (int)slm_kv[n3][3],         \
          (int)slm_kv[n3][4], (int)slm_kv[n3][5], (int)slm_kv[n3][6], (int)slm_kv[n3][7]);        \
      c03 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b3, c03);                                  \
      c13 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b3, c13);                                  \
      barrier(CLK_LOCAL_MEM_FENCE);                                                               \
    }                                                                                             \
    DN64_WY_STORE_COL8(DST_OFF, c00, 0u,  0u); DN64_WY_STORE_COL8(DST_OFF, c01, 0u,  8u);         \
    DN64_WY_STORE_COL8(DST_OFF, c02, 0u, 16u); DN64_WY_STORE_COL8(DST_OFF, c03, 0u, 24u);         \
    DN64_WY_STORE_COL8(DST_OFF, c10, 8u,  0u); DN64_WY_STORE_COL8(DST_OFF, c11, 8u,  8u);         \
    DN64_WY_STORE_COL8(DST_OFF, c12, 8u, 16u); DN64_WY_STORE_COL8(DST_OFF, c13, 8u, 24u);         \
  } while (0)

  DN64_RUN_WY_GEMM(DN64_TB, v, v_dim, (ulong)hv * 128ul, DN64_U);
  DN64_RUN_WY_GEMM(DN64_TG, k, k_dim, (ulong)hk * 128ul, DN64_W);

#undef DN64_RUN_WY_GEMM
#undef DN64_WY_STORE_COL8
}

// ----------------------------------------------------------------------------
// Kernel 4: Sequential inter-chunk state H[64, 8] per SG in registers (2 K-halves
//   x 16 V-column tiles = 32 SIMD8 SGs = 256 threads per hv) + XMX dpas.8x8x16
//   for U_new = U - W@H, O = scale*exp(g)*(Q@H) + Mq@U_new (+ optional fused
//   RMSNorm*norm_w*gate(z)), and H = exp(g_C)*H + K_dec^T @ U_new.
// Grid: num_v_heads WGs, local 256 (32 SIMD8 subgroups = 1 v-head).
// SLM: 28 KiB. Peak GRFs: ~116 << 256 (ZERO private arrays, ZERO spills!).
// ----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void deltanet_chunk64_h_and_o_xmx_kernel(__global const float* __restrict__ q,
                                                  __global const float* __restrict__ k,
                                                  __global const float* __restrict__ ws_f32,
                                                  __global const ushort* __restrict__ ws_f16,
                                                  __global float* __restrict__ state,
                                                  __global float* __restrict__ out,
                                                  uint T,
                                                  uint num_k_heads,
                                                  uint num_v_heads,
                                                  __global const float* __restrict__ norm_w,
                                                  __global const float* __restrict__ z,
                                                  uint z_offset,
                                                  uint z_stride,
                                                  float eps,
                                                  uint use_sigmoid,
                                                  uint norm_untied) {
  const uint hv = get_group_id(0);
  if (hv >= num_v_heads) return;

  const uint lid = get_local_id(0);            // 0..255
  const uint sg = get_sub_group_id();          // 0..31
  const uint lane = get_sub_group_local_id();  // 0..7
  const uint k_half = sg >> 4;                 // 0: K[0..63], 1: K[64..127]
  const uint sgl = sg & 15u;                   // 0..15 -> 8 V-columns each
  const uint k_base = k_half * 64u;
  const uint c0 = sgl * 8u;
  const uint col = c0 + lane;
  const uint hk = hv % num_k_heads;
  const uint k_dim = num_k_heads * DN64_D;
  const uint v_dim = num_v_heads * DN64_D;
  const bool fuse_norm = (norm_w != 0);
  const float nw = (fuse_norm && k_half == 0u)
                       ? norm_w[(norm_untied ? (ulong)(hv * DN64_D) : 0ul) + (ulong)col]
                       : 0.0f;

  __local uint slm_ab[128][8];       //  4 KiB
  __local ushort slm_unew[64][128];  // 16 KiB
  __local float slm_part[16][128];   //  8 KiB (partial K-half sums & reused for RMSNorm reduce)

  __global float* Sg = state + (ulong)hv * 128ul * 128ul + (ulong)c0;
  float H[64];  // 64 GRFs per SG (half of 128 -> peak ~116 GRFs << 256!)
#pragma unroll
  for (uint r = 0u; r < 64u; ++r) H[r] = bread8(Sg + (k_base + r) * 128u);

  const uint num_chunks = (T + DN64_C - 1u) / DN64_C;

#define DN64_PACK_H_B(K0)                                                               \
  (int8)(                                                                               \
      as_int((half2)((half)H[(K0) +  0u], (half)H[(K0) +  1u])),                        \
      as_int((half2)((half)H[(K0) +  2u], (half)H[(K0) +  3u])),                        \
      as_int((half2)((half)H[(K0) +  4u], (half)H[(K0) +  5u])),                        \
      as_int((half2)((half)H[(K0) +  6u], (half)H[(K0) +  7u])),                        \
      as_int((half2)((half)H[(K0) +  8u], (half)H[(K0) +  9u])),                        \
      as_int((half2)((half)H[(K0) + 10u], (half)H[(K0) + 11u])),                        \
      as_int((half2)((half)H[(K0) + 12u], (half)H[(K0) + 13u])),                        \
      as_int((half2)((half)H[(K0) + 14u], (half)H[(K0) + 15u])))

#define DN64_DPAS_2ROWS(AB_BASE, B_VEC, C0, C1)                                         \
  do {                                                                                  \
    const int8 _a0 = (int8)(                                                            \
        (int)slm_ab[(AB_BASE) +  0u][lane], (int)slm_ab[(AB_BASE) +  1u][lane],         \
        (int)slm_ab[(AB_BASE) +  2u][lane], (int)slm_ab[(AB_BASE) +  3u][lane],         \
        (int)slm_ab[(AB_BASE) +  4u][lane], (int)slm_ab[(AB_BASE) +  5u][lane],         \
        (int)slm_ab[(AB_BASE) +  6u][lane], (int)slm_ab[(AB_BASE) +  7u][lane]);        \
    (C0) = intel_sub_group_f16_f16_matrix_mad_k16(_a0, (B_VEC), (C0));                  \
    const int8 _a1 = (int8)(                                                            \
        (int)slm_ab[(AB_BASE) +  8u][lane], (int)slm_ab[(AB_BASE) +  9u][lane],         \
        (int)slm_ab[(AB_BASE) + 10u][lane], (int)slm_ab[(AB_BASE) + 11u][lane],         \
        (int)slm_ab[(AB_BASE) + 12u][lane], (int)slm_ab[(AB_BASE) + 13u][lane],         \
        (int)slm_ab[(AB_BASE) + 14u][lane], (int)slm_ab[(AB_BASE) + 15u][lane]);        \
    (C1) = intel_sub_group_f16_f16_matrix_mad_k16(_a1, (B_VEC), (C1));                  \
  } while (0)

#define DN64_WH_STEP(K_LOC)                                                             \
  do {                                                                                  \
    const uint _kh = lid >> 7;                                                          \
    const uint _r = (lid >> 3) & 15u;                                                   \
    const uint _u = lid & 7u;                                                           \
    const uint _off = DN64_W + (r0 + _r) * 128u + (_kh * 64u + (K_LOC)) + _u * 2u;      \
    slm_ab[_kh * 16u + _r][_u] = (uint)rec_f16[_off] | ((uint)rec_f16[_off + 1u] << 16);\
    barrier(CLK_LOCAL_MEM_FENCE);                                                       \
    const int8 _bh = DN64_PACK_H_B(K_LOC);                                              \
    DN64_DPAS_2ROWS(k_half * 16u, _bh, a0, a1);                                         \
    barrier(CLK_LOCAL_MEM_FENCE);                                                       \
  } while (0)

#define DN64_QH_STEP(K_LOC)                                                             \
  do {                                                                                  \
    const uint _kh = lid >> 7;                                                          \
    const uint _r = (lid >> 3) & 15u;                                                   \
    const uint _u = lid & 7u;                                                           \
    const uint _row = t0 + r0 + _r;                                                     \
    uint _qp = 0u;                                                                      \
    if (_row < T) {                                                                     \
      const ulong _off = (ulong)_row * (ulong)k_dim + (ulong)hk * 128ul +               \
                         (_kh * 64u + (K_LOC)) + _u * 2u;                               \
      _qp = as_uint((half2)((half)q[_off], (half)q[_off + 1ul]));                       \
    }                                                                                   \
    slm_ab[_kh * 16u + _r][_u] = _qp;                                                   \
    barrier(CLK_LOCAL_MEM_FENCE);                                                       \
    const int8 _bh = DN64_PACK_H_B(K_LOC);                                              \
    DN64_DPAS_2ROWS(k_half * 16u, _bh, o0, o1);                                         \
    barrier(CLK_LOCAL_MEM_FENCE);                                                       \
  } while (0)

#define DN64_STORE_UNEW_ONE(R_LOC, VAL_A)                                               \
  do {                                                                                  \
    const uint _rw = r0 + (R_LOC);                                                      \
    const float _uv = (float)as_half(rec_f16[DN64_U + _rw * 128u + col]);               \
    slm_unew[_rw][col] = as_ushort((half)(_uv - ((VAL_A) + slm_part[(R_LOC)][col])));   \
  } while (0)

#define DN64_STORE_RAW_ONE(R_LOC, VAL_O)                                                \
  do {                                                                                  \
    const uint _rw = t0 + r0 + (R_LOC);                                                 \
    if (_rw < T) out[(ulong)_rw * (ulong)v_dim + (ulong)hv * 128ul + (ulong)col] = (VAL_O); \
  } while (0)

#define DN64_RED_SQ_ONE(R_LOC, VAL_O)                                                   \
  do {                                                                                  \
    const float _sq = sub_group_reduce_add((VAL_O) * (VAL_O));                          \
    if (lane == 0u) slm_part[(R_LOC)][sgl] = _sq;                                       \
  } while (0)

#define DN64_STORE_NORM_ONE(R_LOC, INV_VEC, BCAST_L, VAL_O)                             \
  do {                                                                                  \
    const uint _rw = t0 + r0 + (R_LOC);                                                 \
    const float _inv = sub_group_broadcast((INV_VEC), (BCAST_L));                       \
    if (_rw < T) {                                                                      \
      const float _zv = z[(ulong)_rw * (ulong)z_stride + (ulong)z_offset +              \
                          (ulong)hv * 128ul + (ulong)col];                              \
      out[(ulong)_rw * (ulong)v_dim + (ulong)hv * 128ul + (ulong)col] =                 \
          (VAL_O) * (_inv * nw) * dn_gate(_zv, use_sigmoid);                            \
    }                                                                                   \
  } while (0)

#define DN64_UPD_H_ROW8(MB)                                                                        \
  do {                                                                                             \
    const uint _kb = k_base + (MB) * 8u;                                                           \
    const int8 _ak = (int8)(                                                                       \
        (int)slm_ab[_kb + 0u][lane], (int)slm_ab[_kb + 1u][lane],                                  \
        (int)slm_ab[_kb + 2u][lane], (int)slm_ab[_kb + 3u][lane],                                  \
        (int)slm_ab[_kb + 4u][lane], (int)slm_ab[_kb + 5u][lane],                                  \
        (int)slm_ab[_kb + 6u][lane], (int)slm_ab[_kb + 7u][lane]);                                 \
    float8 _hv = (float8)(H[(MB)*8u+0u], H[(MB)*8u+1u], H[(MB)*8u+2u], H[(MB)*8u+3u],              \
                          H[(MB)*8u+4u], H[(MB)*8u+5u], H[(MB)*8u+6u], H[(MB)*8u+7u]);             \
    _hv = intel_sub_group_f16_f16_matrix_mad_k16(_ak, bu, _hv);                                    \
    H[(MB)*8u+0u] = _hv.s0; H[(MB)*8u+1u] = _hv.s1; H[(MB)*8u+2u] = _hv.s2; H[(MB)*8u+3u] = _hv.s3;\
    H[(MB)*8u+4u] = _hv.s4; H[(MB)*8u+5u] = _hv.s5; H[(MB)*8u+6u] = _hv.s6; H[(MB)*8u+7u] = _hv.s7;\
  } while (0)

  for (uint c = 0u; c < num_chunks; ++c) {
    const uint t0 = c * DN64_C;
    const ulong rec_id = (ulong)c * (ulong)num_v_heads + (ulong)hv;
    __global const float* rec_f32 = ws_f32 + rec_id * (ulong)DN64_F32_REC;
    __global const ushort* rec_f16 = ws_f16 + rec_id * (ulong)DN64_F16_REC;

    // Phase A: U_new[0..63, c0..c0+7] = U - W @ H (4x 16-row quarter-passes, 2x K-half parallel).
    for (uint q_c = 0u; q_c < 4u; ++q_c) {
      const uint r0 = q_c * 16u;
      float8 a0 = (float8)(0.0f), a1 = (float8)(0.0f);
      DN64_WH_STEP( 0u); DN64_WH_STEP(16u); DN64_WH_STEP(32u); DN64_WH_STEP(48u);

      if (k_half == 1u) {
        slm_part[ 0u][col] = a0.s0; slm_part[ 1u][col] = a0.s1;
        slm_part[ 2u][col] = a0.s2; slm_part[ 3u][col] = a0.s3;
        slm_part[ 4u][col] = a0.s4; slm_part[ 5u][col] = a0.s5;
        slm_part[ 6u][col] = a0.s6; slm_part[ 7u][col] = a0.s7;
        slm_part[ 8u][col] = a1.s0; slm_part[ 9u][col] = a1.s1;
        slm_part[10u][col] = a1.s2; slm_part[11u][col] = a1.s3;
        slm_part[12u][col] = a1.s4; slm_part[13u][col] = a1.s5;
        slm_part[14u][col] = a1.s6; slm_part[15u][col] = a1.s7;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      if (k_half == 0u) {
        DN64_STORE_UNEW_ONE( 0u, a0.s0); DN64_STORE_UNEW_ONE( 1u, a0.s1);
        DN64_STORE_UNEW_ONE( 2u, a0.s2); DN64_STORE_UNEW_ONE( 3u, a0.s3);
        DN64_STORE_UNEW_ONE( 4u, a0.s4); DN64_STORE_UNEW_ONE( 5u, a0.s5);
        DN64_STORE_UNEW_ONE( 6u, a0.s6); DN64_STORE_UNEW_ONE( 7u, a0.s7);
        DN64_STORE_UNEW_ONE( 8u, a1.s0); DN64_STORE_UNEW_ONE( 9u, a1.s1);
        DN64_STORE_UNEW_ONE(10u, a1.s2); DN64_STORE_UNEW_ONE(11u, a1.s3);
        DN64_STORE_UNEW_ONE(12u, a1.s4); DN64_STORE_UNEW_ONE(13u, a1.s5);
        DN64_STORE_UNEW_ONE(14u, a1.s6); DN64_STORE_UNEW_ONE(15u, a1.s7);
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Phase B: O[0..63, c0..c0+7] = scale*exp(g)*(Q@H) + Mq@U_new (+ optional RMSNorm*gate(z)).
    for (uint q_c = 0u; q_c < 4u; ++q_c) {
      const uint r0 = q_c * 16u;
      float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f);
      DN64_QH_STEP( 0u); DN64_QH_STEP(16u); DN64_QH_STEP(32u); DN64_QH_STEP(48u);

      if (k_half == 1u) {
        slm_part[ 0u][col] = o0.s0; slm_part[ 1u][col] = o0.s1;
        slm_part[ 2u][col] = o0.s2; slm_part[ 3u][col] = o0.s3;
        slm_part[ 4u][col] = o0.s4; slm_part[ 5u][col] = o0.s5;
        slm_part[ 6u][col] = o0.s6; slm_part[ 7u][col] = o0.s7;
        slm_part[ 8u][col] = o1.s0; slm_part[ 9u][col] = o1.s1;
        slm_part[10u][col] = o1.s2; slm_part[11u][col] = o1.s3;
        slm_part[12u][col] = o1.s4; slm_part[13u][col] = o1.s5;
        slm_part[14u][col] = o1.s6; slm_part[15u][col] = o1.s7;
      }
      barrier(CLK_LOCAL_MEM_FENCE);

      if (k_half == 0u) {
        o0.s0 = (o0.s0 + slm_part[ 0u][col]) * rec_f32[DN64_SCALE_EXP_G + r0 +  0u];
        o0.s1 = (o0.s1 + slm_part[ 1u][col]) * rec_f32[DN64_SCALE_EXP_G + r0 +  1u];
        o0.s2 = (o0.s2 + slm_part[ 2u][col]) * rec_f32[DN64_SCALE_EXP_G + r0 +  2u];
        o0.s3 = (o0.s3 + slm_part[ 3u][col]) * rec_f32[DN64_SCALE_EXP_G + r0 +  3u];
        o0.s4 = (o0.s4 + slm_part[ 4u][col]) * rec_f32[DN64_SCALE_EXP_G + r0 +  4u];
        o0.s5 = (o0.s5 + slm_part[ 5u][col]) * rec_f32[DN64_SCALE_EXP_G + r0 +  5u];
        o0.s6 = (o0.s6 + slm_part[ 6u][col]) * rec_f32[DN64_SCALE_EXP_G + r0 +  6u];
        o0.s7 = (o0.s7 + slm_part[ 7u][col]) * rec_f32[DN64_SCALE_EXP_G + r0 +  7u];
        o1.s0 = (o1.s0 + slm_part[ 8u][col]) * rec_f32[DN64_SCALE_EXP_G + r0 +  8u];
        o1.s1 = (o1.s1 + slm_part[ 9u][col]) * rec_f32[DN64_SCALE_EXP_G + r0 +  9u];
        o1.s2 = (o1.s2 + slm_part[10u][col]) * rec_f32[DN64_SCALE_EXP_G + r0 + 10u];
        o1.s3 = (o1.s3 + slm_part[11u][col]) * rec_f32[DN64_SCALE_EXP_G + r0 + 11u];
        o1.s4 = (o1.s4 + slm_part[12u][col]) * rec_f32[DN64_SCALE_EXP_G + r0 + 12u];
        o1.s5 = (o1.s5 + slm_part[13u][col]) * rec_f32[DN64_SCALE_EXP_G + r0 + 13u];
        o1.s6 = (o1.s6 + slm_part[14u][col]) * rec_f32[DN64_SCALE_EXP_G + r0 + 14u];
        o1.s7 = (o1.s7 + slm_part[15u][col]) * rec_f32[DN64_SCALE_EXP_G + r0 + 15u];
      }
      barrier(CLK_LOCAL_MEM_FENCE);

      // Accumulate Mq[r0..r0+15, 0..63] @ U_new[0..63, c0..c0+7].
      for (uint k0 = 0u; k0 < DN64_C; k0 += 16u) {
        if (lid < 128u) {
          const uint r = lid >> 3;
          const uint u = lid & 7u;
          const uint off = DN64_MQ + (r0 + r) * 64u + k0 + u * 2u;
          slm_ab[r][u] = (uint)rec_f16[off] | ((uint)rec_f16[off + 1u] << 16);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (k_half == 0u) {
          const int8 bu = (int8)(
              (int)((uint)slm_unew[k0 +  0u][col] | ((uint)slm_unew[k0 +  1u][col] << 16)),
              (int)((uint)slm_unew[k0 +  2u][col] | ((uint)slm_unew[k0 +  3u][col] << 16)),
              (int)((uint)slm_unew[k0 +  4u][col] | ((uint)slm_unew[k0 +  5u][col] << 16)),
              (int)((uint)slm_unew[k0 +  6u][col] | ((uint)slm_unew[k0 +  7u][col] << 16)),
              (int)((uint)slm_unew[k0 +  8u][col] | ((uint)slm_unew[k0 +  9u][col] << 16)),
              (int)((uint)slm_unew[k0 + 10u][col] | ((uint)slm_unew[k0 + 11u][col] << 16)),
              (int)((uint)slm_unew[k0 + 12u][col] | ((uint)slm_unew[k0 + 13u][col] << 16)),
              (int)((uint)slm_unew[k0 + 14u][col] | ((uint)slm_unew[k0 + 15u][col] << 16)));
          DN64_DPAS_2ROWS(0u, bu, o0, o1);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
      }

      if (!fuse_norm) {
        if (k_half == 0u) {
          DN64_STORE_RAW_ONE( 0u, o0.s0); DN64_STORE_RAW_ONE( 1u, o0.s1);
          DN64_STORE_RAW_ONE( 2u, o0.s2); DN64_STORE_RAW_ONE( 3u, o0.s3);
          DN64_STORE_RAW_ONE( 4u, o0.s4); DN64_STORE_RAW_ONE( 5u, o0.s5);
          DN64_STORE_RAW_ONE( 6u, o0.s6); DN64_STORE_RAW_ONE( 7u, o0.s7);
          DN64_STORE_RAW_ONE( 8u, o1.s0); DN64_STORE_RAW_ONE( 9u, o1.s1);
          DN64_STORE_RAW_ONE(10u, o1.s2); DN64_STORE_RAW_ONE(11u, o1.s3);
          DN64_STORE_RAW_ONE(12u, o1.s4); DN64_STORE_RAW_ONE(13u, o1.s5);
          DN64_STORE_RAW_ONE(14u, o1.s6); DN64_STORE_RAW_ONE(15u, o1.s7);
        }
      } else {
        if (k_half == 0u) {
          DN64_RED_SQ_ONE( 0u, o0.s0); DN64_RED_SQ_ONE( 1u, o0.s1);
          DN64_RED_SQ_ONE( 2u, o0.s2); DN64_RED_SQ_ONE( 3u, o0.s3);
          DN64_RED_SQ_ONE( 4u, o0.s4); DN64_RED_SQ_ONE( 5u, o0.s5);
          DN64_RED_SQ_ONE( 6u, o0.s6); DN64_RED_SQ_ONE( 7u, o0.s7);
          DN64_RED_SQ_ONE( 8u, o1.s0); DN64_RED_SQ_ONE( 9u, o1.s1);
          DN64_RED_SQ_ONE(10u, o1.s2); DN64_RED_SQ_ONE(11u, o1.s3);
          DN64_RED_SQ_ONE(12u, o1.s4); DN64_RED_SQ_ONE(13u, o1.s5);
          DN64_RED_SQ_ONE(14u, o1.s6); DN64_RED_SQ_ONE(15u, o1.s7);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (k_half == 0u) {
          float tot0 = 0.0f, tot1 = 0.0f;
          for (uint s2 = 0u; s2 < 16u; ++s2) {
            tot0 += slm_part[lane + 0u][s2];
            tot1 += slm_part[lane + 8u][s2];
          }
          const float inv0 = rsqrt(tot0 * (1.0f / 128.0f) + eps);
          const float inv1 = rsqrt(tot1 * (1.0f / 128.0f) + eps);
          DN64_STORE_NORM_ONE( 0u, inv0, 0u, o0.s0); DN64_STORE_NORM_ONE( 1u, inv0, 1u, o0.s1);
          DN64_STORE_NORM_ONE( 2u, inv0, 2u, o0.s2); DN64_STORE_NORM_ONE( 3u, inv0, 3u, o0.s3);
          DN64_STORE_NORM_ONE( 4u, inv0, 4u, o0.s4); DN64_STORE_NORM_ONE( 5u, inv0, 5u, o0.s5);
          DN64_STORE_NORM_ONE( 6u, inv0, 6u, o0.s6); DN64_STORE_NORM_ONE( 7u, inv0, 7u, o0.s7);
          DN64_STORE_NORM_ONE( 8u, inv1, 0u, o1.s0); DN64_STORE_NORM_ONE( 9u, inv1, 1u, o1.s1);
          DN64_STORE_NORM_ONE(10u, inv1, 2u, o1.s2); DN64_STORE_NORM_ONE(11u, inv1, 3u, o1.s3);
          DN64_STORE_NORM_ONE(12u, inv1, 4u, o1.s4); DN64_STORE_NORM_ONE(13u, inv1, 5u, o1.s5);
          DN64_STORE_NORM_ONE(14u, inv1, 6u, o1.s6); DN64_STORE_NORM_ONE(15u, inv1, 7u, o1.s7);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
      }
    }

    // Phase C: H = exp(g_cum[63]) * H + K_decayed^T @ U_new via dpas.8x8x16 (both K-halves parallel!).
    const float gC = rec_f32[DN64_EXP_GC];
#pragma unroll
    for (uint r = 0u; r < 64u; ++r) H[r] *= gC;

    for (uint k0 = 0u; k0 < DN64_C; k0 += 16u) {
      for (uint idx = lid; idx < 1024u; idx += 256u) {
        const uint d = idx >> 3;
        const uint u = idx & 7u;
        const uint r_a = k0 + u * 2u;
        const uint r_b = r_a + 1u;
        const float ka = (t0 + r_a < T)
            ? (k[(ulong)(t0 + r_a) * (ulong)k_dim + (ulong)hk * 128ul + (ulong)d] *
               rec_f32[DN64_EXP_END_G + r_a])
            : 0.0f;
        const float kb = (t0 + r_b < T)
            ? (k[(ulong)(t0 + r_b) * (ulong)k_dim + (ulong)hk * 128ul + (ulong)d] *
               rec_f32[DN64_EXP_END_G + r_b])
            : 0.0f;
        slm_ab[d][u] = as_uint((half2)((half)ka, (half)kb));
      }
      barrier(CLK_LOCAL_MEM_FENCE);

      const int8 bu = (int8)(
          (int)((uint)slm_unew[k0 +  0u][col] | ((uint)slm_unew[k0 +  1u][col] << 16)),
          (int)((uint)slm_unew[k0 +  2u][col] | ((uint)slm_unew[k0 +  3u][col] << 16)),
          (int)((uint)slm_unew[k0 +  4u][col] | ((uint)slm_unew[k0 +  5u][col] << 16)),
          (int)((uint)slm_unew[k0 +  6u][col] | ((uint)slm_unew[k0 +  7u][col] << 16)),
          (int)((uint)slm_unew[k0 +  8u][col] | ((uint)slm_unew[k0 +  9u][col] << 16)),
          (int)((uint)slm_unew[k0 + 10u][col] | ((uint)slm_unew[k0 + 11u][col] << 16)),
          (int)((uint)slm_unew[k0 + 12u][col] | ((uint)slm_unew[k0 + 13u][col] << 16)),
          (int)((uint)slm_unew[k0 + 14u][col] | ((uint)slm_unew[k0 + 15u][col] << 16)));

      DN64_UPD_H_ROW8(0u); DN64_UPD_H_ROW8(1u); DN64_UPD_H_ROW8(2u); DN64_UPD_H_ROW8(3u);
      DN64_UPD_H_ROW8(4u); DN64_UPD_H_ROW8(5u); DN64_UPD_H_ROW8(6u); DN64_UPD_H_ROW8(7u);
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }

#undef DN64_UPD_H_ROW8
#undef DN64_STORE_NORM_ONE
#undef DN64_RED_SQ_ONE
#undef DN64_STORE_RAW_ONE
#undef DN64_STORE_UNEW_ONE
#undef DN64_QH_STEP
#undef DN64_WH_STEP
#undef DN64_DPAS_2ROWS
#undef DN64_PACK_H_B

#pragma unroll
  for (uint r = 0u; r < 64u; ++r) bwrite8(Sg + (k_base + r) * 128u, H[r]);
}
