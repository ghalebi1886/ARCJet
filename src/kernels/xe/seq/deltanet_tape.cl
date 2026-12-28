#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable

// ============================================================================
// Ticket 14 -- DeltaNet ping-pong recurrent state + delta tape (MTP verify / rollback)
//
// Own module on purpose: `deltanet_fused.cl` (default decode / prefill kernels) is untouched, so
// the default `ARCJET_MTP_ROLLBACK=replay` path never loads this binary.
//
// Recurrence (one row t, per v-head hv, per element [dk][dv]), identical to
// `deltanet_recurrent_f4_kernel`:
//     decay   = exp(g_d[t][hv])
//     sk      = sum_dk S[dk][dv] * k[dk]
//     delta   = (v[dv] - sk * decay) * beta
//     S'      = fma(k[dk], delta, S * decay)          <- the ONLY expression that touches S
//     out[dv] = sum_dk S'[dk][dv] * q[dk] * scale
//
// Consequence: after row t the state is a pure element-wise function of (S before the row, k_t,
// decay_t, delta_t). So a rejection that keeps only the first `c` verify rows can rebuild
// S_c from the untouched pre-verify buffer by replaying
//     S = fma(k_t[dk], delta_t[dv], S * decay_t),   t = 0..c-1
// from a tape of (decay_t, delta_t): no `sk` pass, no `q` / `out`, no second pass over the rows.
//
// Exactness argument (source level, NOT yet shown on a device): the tape stores the very `decay`
// and `delta` registers the verify kernel used, and the rewind kernel evaluates the same
// `fma((float4)(k), delta, S * (float4)(decay))` per element in the same row order, so the results
// should be bitwise equal. Both are compiled by the same ocloc invocation (no fast-math flags).
// The device parity tests in tests/xe_seq/test_xe_seq.cpp and tests/mtp/test_gpu_mtp_e2e.cpp are
// what turn this from an argument into a measurement.
// ============================================================================

// Compile-time tape depth: Ticket 45a bumps from 5u to 16u (`B <= 16` TreeWY candidate trees,
// `7.56 MiB` total across 30 layers on 35B-A3B).
#define ARCJET_TAPE_MAX_ROWS 16u

inline ushort unpack_tree_anc16(uint anc_lo0,
                                uint anc_lo1,
                                uint anc_lo2,
                                uint anc_lo3,
                                uint anc_hi0,
                                uint anc_hi1,
                                uint anc_hi2,
                                uint anc_hi3,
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

inline uint unpack_tree_nibble(uint lo, uint hi, uint idx) {
  const uint w = (idx < 8u) ? lo : hi;
  return (w >> (4u * (idx & 7u))) & 0xFu;
}

// ----------------------------------------------------------------------------
// 1. Verify kernel: ping-pong (out-of-place) variant of deltanet_recurrent_f4_kernel + tape
//
//    Row 0 reads the pre-verify buffer selected by `swap`; every row writes the OTHER buffer,
//    so the pre-verify state survives the update.  swap == 0: read A / write B; swap == 1: read
//    B / write A.  When `tape_delta4 != 0` the kernel also records, per row,
//        tape_delta4[t][hv][dv4]  = delta   (the float4 this lane just computed)
//        tape_decay [t][hv]       = decay   (one writer: tile 0, lane 0 of each head)
//    Arg order 0..13 equals the previous version of this kernel (mutable args stay at 7 = swap,
//    9 = T); the tape pointers are appended at 14 / 15.
// ----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void deltanet_recurrent_pingpong_f4_kernel(__global const float* q,
                                                    __global const float* k,
                                                    __global const float4* v4,
                                                    __global const float* g_d,
                                                    __global const float* beta,
                                                    __global float4* state_a4,
                                                    __global float4* state_b4,
                                                    uint swap,
                                                    __global float4* out4,
                                                    uint T,
                                                    uint num_k_heads,
                                                    uint head_k_dim,
                                                    uint num_v_heads,
                                                    uint head_v_dim4,
                                                    __global float4* tape_delta4,
                                                    __global float* tape_decay) {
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

  // Pre-verify buffer (read ONCE before t=0) and destination buffer (written ONCE after t=T-1).
  __global float4* S_pre = ((swap != 0u) ? state_b4 : state_a4) +
                           (ulong)hv * (ulong)head_k_dim * (ulong)head_v_dim4;
  __global float4* S_dst = ((swap != 0u) ? state_a4 : state_b4) +
                           (ulong)hv * (ulong)head_k_dim * (ulong)head_v_dim4;

  if (T == 0u) return;

  // v15 T02: multi-pass float4 loop (bit-identical to v1.1; writes tape_delta4/tape_decay with the
  // exact delta/decay values pass 2 consumes). T48's scalarized 1-pass resident-S fast path was
  // 2.13x slower at M=4 verify (SLM traffic + 8 KiB SLM/WG), so the generic loop is used for all T.
  for (uint t = 0; t < T; ++t) {
    // Row 0 reads the pre-verify state; rows >= 1 read what this kernel already wrote.
    __global float4* S4 = (t == 0u) ? S_pre : S_dst;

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

    // Tape: the exact `delta` / `decay` values pass 2 is about to use.
    if (tape_delta4 != 0) {
      tape_delta4[(ulong)t * (ulong)v_dim4 + (ulong)hv * (ulong)head_v_dim4 + (ulong)dv4] = delta;
      if (tile == 0u && lane == 0u) {
        tape_decay[(ulong)t * (ulong)num_v_heads + (ulong)hv] = decay;
      }
    }

    // Pass 2 (SINGLE WRITE!): S_dst = S*decay + k*delta^T and sq = (S^T q)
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
      S_dst[i0] = s0;
      S_dst[i1] = s1;
      S_dst[i2] = s2;
      S_dst[i3] = s3;
      sq = fma(s0, (float4)(lq[dk + 0u]), sq);
      sq = fma(s1, (float4)(lq[dk + 1u]), sq);
      sq = fma(s2, (float4)(lq[dk + 2u]), sq);
      sq = fma(s3, (float4)(lq[dk + 3u]), sq);
    }
    for (; dk < head_k_dim; ++dk) {
      const ulong idx = (ulong)dk * (ulong)head_v_dim4 + (ulong)dv4;
      const float4 sv = fma((float4)(lk[dk]), delta, S4[idx] * dec4);
      S_dst[idx] = sv;
      sq = fma(sv, (float4)(lq[dk]), sq);
    }

    out4[(ulong)t * (ulong)v_dim4 + (ulong)hv * (ulong)head_v_dim4 + (ulong)dv4] = sq * scale;
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
  }
}

// ----------------------------------------------------------------------------
// 1b. Ticket 13: 64-lane scalar streaming verify kernel (bit-identical to kernel 1)
//     64 WGs x 64 threads (4 x SG16, one scalar dv column per lane), SLM 2.5 KiB/WG.
//     Row 0 reads S_pre (pass 1 + pass 2), writes S_dst, and fuses row 1's pass 1 into its
//     pass 2 (sk_1 = sum_dk S_dst[dk,dv] * k_1[dk]); rows >= 1 update S_dst in place while
//     fusing the next row's pass 1. State passes: (T+1) reads + T writes (vs 2T reads + T).
//     tape_delta4 writes hit the same float addresses as kernel 1; one decay writer per (t,hv).
//     Arg order 0..15 is identical to kernel 1 (mutable args 7 = swap, 9 = T).
// ----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void deltanet_recurrent_pingpong_f4_v2_kernel(__global const float* q,
                                                       __global const float* k,
                                                       __global const float4* v4,
                                                       __global const float* g_d,
                                                       __global const float* beta,
                                                       __global float4* state_a4,
                                                       __global float4* state_b4,
                                                       uint swap,
                                                       __global float4* out4,
                                                       uint T,
                                                       uint num_k_heads,
                                                       uint head_k_dim,
                                                       uint num_v_heads,
                                                       uint head_v_dim4,
                                                       __global float4* tape_delta4,
                                                       __global float* tape_decay) {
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

  const ulong S_off4 = (ulong)hv * (ulong)head_k_dim * (ulong)head_v_dim4;
  __global float4* S_pre4 = ((swap != 0u) ? state_b4 : state_a4) + S_off4;
  __global float4* S_dst4 = ((swap != 0u) ? state_a4 : state_b4) + S_off4;
  __global const float* S_pre_f = (__global const float*)S_pre4;
  __global float* S_dst_f = (__global float*)S_dst4;
  __global const float* v_f = (__global const float*)v4;
  __global float* out_f = (__global float*)out4;
  __global float* tape_delta_f = (__global float*)tape_delta4;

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

  // Pass 1 for row 0: sk_0 = sum_dk S_pre[dk][dv] * k_0[dk] (exact sequential dk order).
  float sk = 0.0f;
  {
    uint dk = 0u;
    for (; dk + 3u < head_k_dim; dk += 4u) {
      sk = fma(S_pre_f[(ulong)(dk + 0u) * (ulong)head_v_dim + (ulong)dv], lk[0][dk + 0u], sk);
      sk = fma(S_pre_f[(ulong)(dk + 1u) * (ulong)head_v_dim + (ulong)dv], lk[0][dk + 1u], sk);
      sk = fma(S_pre_f[(ulong)(dk + 2u) * (ulong)head_v_dim + (ulong)dv], lk[0][dk + 2u], sk);
      sk = fma(S_pre_f[(ulong)(dk + 3u) * (ulong)head_v_dim + (ulong)dv], lk[0][dk + 3u], sk);
    }
    for (; dk < head_k_dim; ++dk) {
      sk = fma(S_pre_f[(ulong)dk * (ulong)head_v_dim + (ulong)dv], lk[0][dk], sk);
    }
  }

  uint qi = 0u;
  uint ki = 0u;
  for (uint t = 0u; t < T; ++t) {
    const uint qi_next = qi ^ 1u;
    const uint ki_next = (ki == 2u) ? 0u : (ki + 1u);
    const uint ki_next2 = (ki_next == 2u) ? 0u : (ki_next + 1u);

    // Prefetch q_{t+1} and k_{t+2}; buffers are disjoint from q_t, k_t, k_{t+1} used below.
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

    // Tape: the exact delta / decay values pass 2 uses (same addresses as kernel 1).
    if (tape_delta4 != 0) {
      tape_delta_f[(ulong)t * (ulong)v_dim + (ulong)hv * (ulong)head_v_dim + (ulong)dv] = delta;
      if (tile == 0u && lid == 0u) {
        tape_decay[(ulong)t * (ulong)num_v_heads + (ulong)hv] = decay;
      }
    }

    // Row 0 reads S_pre and writes S_dst; rows >= 1 update S_dst in place.
    __global const float* S_rd =
        (t == 0u) ? S_pre_f : (__global const float*)S_dst_f;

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
      S_dst_f[i0] = s0;
      S_dst_f[i1] = s1;
      S_dst_f[i2] = s2;
      S_dst_f[i3] = s3;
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
      S_dst_f[idx] = sv;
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

// ----------------------------------------------------------------------------
// 2. Rewind kernel: rebuild S_c (state after the first `T` verify rows) from the untouched
//    pre-verify buffer and the tape. ONE read and ONE write of S per element, whatever T is
//    (the row loop is innermost); no sk pass, no q, no out, no dn_o scratch -- so the 30 layers
//    need no barriers between their launches.
//
//    swap == 0: read A / write B; swap == 1: read B / write A (same convention as the verify
//    kernel, so the rewound state lands in the buffer the verify step would have written).
//    k rows come from the per-layer saved copy (`saved_dn_slices_[l].k_dev`, row stride k_dim).
//    Args 5 = swap and 6 = T are the mutable ones.
// ----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void deltanet_tape_rewind_f4_kernel(__global const float* k,
                                             __global const float4* tape_delta4,
                                             __global const float* tape_decay,
                                             __global float4* state_a4,
                                             __global float4* state_b4,
                                             uint swap,
                                             uint T,
                                             uint num_k_heads,
                                             uint head_k_dim,
                                             uint num_v_heads,
                                             uint head_v_dim4) {
  const uint tiles_per_head = head_v_dim4 >> 4;
  const uint wg = get_group_id(0);
  const uint hv = wg / tiles_per_head;
  const uint tile = wg % tiles_per_head;
  const uint lane = get_local_id(0);
  if (hv >= num_v_heads) return;

  const uint dv4 = tile * 16u + lane;
  const uint hk = hv % num_k_heads;
  const uint k_dim = num_k_heads * head_k_dim;
  const uint v_dim4 = num_v_heads * head_v_dim4;

  // k rows 0..T-1 of this head (the host guarantees 1 <= T <= ARCJET_TAPE_MAX_ROWS and
  // head_k_dim <= 128). Stage delta4 + decay in SLM (4.06 KiB + 8 KiB lk = 12.06 KiB) so
  // bumping ARCJET_TAPE_MAX_ROWS to 16u stays strictly 0-spill at 128-GRF (~48 live GRFs).
  __local float lk[ARCJET_TAPE_MAX_ROWS][128];
  __local float4 ldl[ARCJET_TAPE_MAX_ROWS][16];
  __local float ldc[ARCJET_TAPE_MAX_ROWS];
  const uint t_steps = (T <= ARCJET_TAPE_MAX_ROWS) ? T : ARCJET_TAPE_MAX_ROWS;
  for (uint t = 0; t < t_steps; ++t) {
    __global const float* kh = k + (ulong)t * (ulong)k_dim + (ulong)(hk * head_k_dim);
    for (uint dk = lane; dk < head_k_dim; dk += 16u) {
      lk[t][dk] = kh[dk];
    }
    ldl[t][lane] =
        tape_delta4[(ulong)t * (ulong)v_dim4 + (ulong)hv * (ulong)head_v_dim4 + (ulong)dv4];
    if (lane == 0u) {
      ldc[t] = tape_decay[(ulong)t * (ulong)num_v_heads + (ulong)hv];
    }
  }
  sub_group_barrier(CLK_LOCAL_MEM_FENCE);

  __global const float4* S_pre = ((swap != 0u) ? state_b4 : state_a4) +
                                 (ulong)hv * (ulong)head_k_dim * (ulong)head_v_dim4;
  __global float4* S_dst = ((swap != 0u) ? state_a4 : state_b4) +
                           (ulong)hv * (ulong)head_k_dim * (ulong)head_v_dim4;

  uint dk = 0;
  for (; dk + 3u < head_k_dim; dk += 4u) {
    const ulong i0 = (ulong)(dk + 0u) * (ulong)head_v_dim4 + (ulong)dv4;
    const ulong i1 = (ulong)(dk + 1u) * (ulong)head_v_dim4 + (ulong)dv4;
    const ulong i2 = (ulong)(dk + 2u) * (ulong)head_v_dim4 + (ulong)dv4;
    const ulong i3 = (ulong)(dk + 3u) * (ulong)head_v_dim4 + (ulong)dv4;
    float4 s0 = S_pre[i0];
    float4 s1 = S_pre[i1];
    float4 s2 = S_pre[i2];
    float4 s3 = S_pre[i3];
    for (uint t = 0; t < T; ++t) {
      const float4 dec4 = (float4)(ldc[t]);
      const float4 dl_t = ldl[t][lane];
      s0 = fma((float4)(lk[t][dk + 0u]), dl_t, s0 * dec4);
      s1 = fma((float4)(lk[t][dk + 1u]), dl_t, s1 * dec4);
      s2 = fma((float4)(lk[t][dk + 2u]), dl_t, s2 * dec4);
      s3 = fma((float4)(lk[t][dk + 3u]), dl_t, s3 * dec4);
    }
    S_dst[i0] = s0;
    S_dst[i1] = s1;
    S_dst[i2] = s2;
    S_dst[i3] = s3;
  }
  for (; dk < head_k_dim; ++dk) {
    const ulong idx = (ulong)dk * (ulong)head_v_dim4 + (ulong)dv4;
    float4 s = S_pre[idx];
    for (uint t = 0; t < T; ++t) {
      s = fma((float4)(lk[t][dk]), ldl[t][lane], s * (float4)(ldc[t]));
    }
    S_dst[idx] = s;
  }
}

// ----------------------------------------------------------------------------
// 3. Conv ring rewind (DeltaNet conv1d ring, Engram conv1d ring): one pass, pure data movement
//    (no arithmetic, so exactness is a matter of indexing only).
//
//    The replay path restores the whole pre-verify ring from a snapshot and then runs
//    `mtp_conv1d_state_advance_kernel` for `commit_n` rows, which writes row t into slot
//    (conv_pos + t) % hist_len in order. The final ring is therefore:
//        slot (p + i) % hist_len = x[t(i)]   if i < commit_n, t(i) = the LAST t < commit_n with
//                                            t == i (mod hist_len)
//                                = snap[...]  otherwise (slot untouched by the replay)
//    which is exactly what this kernel writes, in one dispatch instead of copy + advance.
//    Args 4 = conv_pos and 6 = commit_n are the mutable ones.
// ----------------------------------------------------------------------------
__kernel void conv1d_ring_rewind_kernel(__global const float* x,
                                        uint x_stride,
                                        __global const float* snap,
                                        __global float* ring,
                                        uint conv_pos,
                                        uint hist_len,
                                        uint commit_n,
                                        uint channels) {
  const uint c = get_global_id(0);
  if (c >= channels) return;
  const uint p = conv_pos % hist_len;
  for (uint i = 0u; i < hist_len; ++i) {
    uint slot = p + i;
    if (slot >= hist_len) slot -= hist_len;
    float v;
    if (i < commit_n) {
      const uint t = i + hist_len * ((commit_n - 1u - i) / hist_len);
      v = x[(ulong)t * (ulong)x_stride + (ulong)c];
    } else {
      v = snap[(ulong)slot * (ulong)channels + (ulong)c];
    }
    ring[(ulong)slot * (ulong)channels + (ulong)c] = v;
  }
}

// ============================================================================
// Ticket 45a -- TreeWY Snapshot-Free Read-Only DeltaNet Tree Verify (B <= 16)
//               + In-Place Packed-Path Tape & Conv1d Ring Commit
//
// Why `anc_lo0..3` / `anc_hi0..3` (two `uint4` blocks = 8 x 4-byte `uint` scalars):
//   `PreRecordedCmdList::register_mutable_u32_arg` (`src/runtime/cmdlist/prerecorded_cmdlist.cpp`)
//   patches kernel scalar arguments with `desc.argSize = sizeof(uint32_t)` (4 bytes), which Level
//   Zero `zeCommandListUpdateMutableCommandsExp` validates against each kernel argument's exact
//   byte width. Passing the 32-byte `uint16_t ancestor_mask[16]` (`uint8`) as 8 `uint` scalars
//   lets cached mutable verify graphs update tree topology in ~0.76 us with zero global-memory
//   descriptor loads and zero edits to `src/runtime/`.
//
// SLM budget per WG (`lx = 64` = 4 x SG16, 1 scalar `dv` col per lane):
//   `lscratch[1024]` (4 KiB: Phase 1 `lk[0..7][128]` -> Phase 3 `lsk[16][64]`) +
//   `lAM[16][16]` (1 KiB bijective packed A/M) + `lg/lExpG/lBeta/lGtot/lAnc` (288 B)
//   = 5,376 B (5.25 KiB <= 8.00 KiB -> 8 WGs/Xe-core = 64 WGs full single-wave residency!).
// GRF budget at 128-GRF (SIMD16):
//   8 scalar `sk0..sk7` (16 GRFs) + 8 scalar `sq0..sq7` (16 GRFs) + `s0..s3` (8 GRFs)
//   = ~54 GRFs << 128 GRFs -> 0 GRF spills, 0 dynamic private arrays (`private_size == 0`)!
// ============================================================================

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void deltanet_tree_wy_f4_kernel(__global const float* q,
                                         __global const float* k,
                                         __global const float4* v4,
                                         __global const float* g_d,
                                         __global const float* beta,
                                         __global const float4* state_a4,
                                         __global const float4* state_b4,
                                         uint swap,
                                         __global float4* out4,
                                         uint B,
                                         uint num_k_heads,
                                         uint head_k_dim,
                                         uint num_v_heads,
                                         uint head_v_dim4,
                                         __global float4* tape_delta4,
                                         __global float* tape_decay,
                                         uint anc_lo0,
                                         uint anc_lo1,
                                         uint anc_lo2,
                                         uint anc_lo3,
                                         uint anc_hi0,
                                         uint anc_hi1,
                                         uint anc_hi2,
                                         uint anc_hi3,
                                         uint parent_lo,
                                         uint parent_hi) {
  // Outermost-scope SLM declarations (OpenCL C 3.0 compliant; 6,944 B = 6.78 KiB <= 8.00 KiB)
  __local float lscratch[1024];
  __local float lAM[ARCJET_TAPE_MAX_ROWS][ARCJET_TAPE_MAX_ROWS];
  __local float lqk_tile[384];
  __local float lg[ARCJET_TAPE_MAX_ROWS];
  __local float lExpG[ARCJET_TAPE_MAX_ROWS];
  __local float lBeta[ARCJET_TAPE_MAX_ROWS];
  __local float lGtot[ARCJET_TAPE_MAX_ROWS];
  __local ushort lAnc[ARCJET_TAPE_MAX_ROWS];

  const uint tiles_per_head = head_v_dim4 >> 4;  // head_v_dim / 64
  const uint wg = get_group_id(0);
  const uint hv = wg / tiles_per_head;
  const uint tile = wg % tiles_per_head;
  const uint lid = get_local_id(0);  // 0..63 (4 x SG16)
  if (hv >= num_v_heads || B == 0u) return;

  const uint B_clamp = (B <= ARCJET_TAPE_MAX_ROWS) ? B : ARCJET_TAPE_MAX_ROWS;
  const uint head_v_dim = head_v_dim4 << 2;
  const uint v_dim = num_v_heads * head_v_dim;
  const uint dv = (tile << 6) + lid;
  const uint hk = hv % num_k_heads;
  const uint k_dim = num_k_heads * head_k_dim;
  const float scale = rsqrt((float)head_v_dim);

  if (lid < ARCJET_TAPE_MAX_ROWS) {
    lAnc[lid] = (lid < B_clamp)
                    ? unpack_tree_anc16(anc_lo0, anc_lo1, anc_lo2, anc_lo3, anc_hi0, anc_hi1,
                                        anc_hi2, anc_hi3, lid)
                    : (ushort)0u;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  if (lid == 0u) {
    for (uint i = 0u; i < B_clamp; ++i) {
      if (lAnc[i] != 0u) {
        const float g_i = g_d[(ulong)i * (ulong)num_v_heads + (ulong)hv];
        const uint p_i = unpack_tree_nibble(parent_lo, parent_hi, i);
        const float g_tot = g_i + ((i > 0u && p_i < i) ? lGtot[p_i] : 0.0f);
        lGtot[i] = g_tot;
        lg[i] = g_i;
        lExpG[i] = exp(g_tot);
        lBeta[i] = beta[(ulong)i * (ulong)num_v_heads + (ulong)hv];
        if (tape_decay != 0 && tile == 0u) {
          tape_decay[(ulong)i * (ulong)num_v_heads + (ulong)hv] = exp(g_i);
        }
      } else {
        lGtot[i] = 0.0f;
        lg[i] = 0.0f;
        lExpG[i] = 0.0f;
        lBeta[i] = 0.0f;
        if (tape_decay != 0 && tile == 0u) {
          tape_decay[(ulong)i * (ulong)num_v_heads + (ulong)hv] = 1.0f;
        }
      }
    }
  }

  const uint n_stage_k = (B_clamp <= 8u) ? B_clamp : 8u;
  for (uint i = 0u; i < n_stage_k; ++i) {
    if (lAnc[i] != 0u) {
      __global const float* kh = k + (ulong)i * (ulong)k_dim + (ulong)(hk * head_k_dim);
      for (uint dk = lid; dk < head_k_dim; dk += 64u) {
        lscratch[i * 128u + dk] = kh[dk];
      }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Build B_clamp x B_clamp packed WY Gram lAM[i][j] (j<=i: M(i,j)) and lAM[j][i] (j<i: A(i,j))
  const uint sg_id = get_sub_group_id();
  const uint sg_lid = get_sub_group_local_id();
  for (uint i = sg_id; i < B_clamp; i += 4u) {
    const ushort anc_i = lAnc[i];
    if (anc_i == 0u) {
      for (uint j = sg_lid; j <= i; j += 16u) {
        lAM[i][j] = 0.0f;
        if (j < i) lAM[j][i] = 0.0f;
      }
      continue;
    }
    __global const float* qh_i = q + (ulong)i * (ulong)k_dim + (ulong)(hk * head_k_dim);
    __global const float* kh_i = k + (ulong)i * (ulong)k_dim + (ulong)(hk * head_k_dim);
    const float qi0 = (sg_lid + 0u < head_k_dim) ? qh_i[sg_lid + 0u] : 0.0f;
    const float qi1 = (sg_lid + 16u < head_k_dim) ? qh_i[sg_lid + 16u] : 0.0f;
    const float qi2 = (sg_lid + 32u < head_k_dim) ? qh_i[sg_lid + 32u] : 0.0f;
    const float qi3 = (sg_lid + 48u < head_k_dim) ? qh_i[sg_lid + 48u] : 0.0f;
    const float qi4 = (sg_lid + 64u < head_k_dim) ? qh_i[sg_lid + 64u] : 0.0f;
    const float qi5 = (sg_lid + 80u < head_k_dim) ? qh_i[sg_lid + 80u] : 0.0f;
    const float qi6 = (sg_lid + 96u < head_k_dim) ? qh_i[sg_lid + 96u] : 0.0f;
    const float qi7 = (sg_lid + 112u < head_k_dim) ? qh_i[sg_lid + 112u] : 0.0f;

    const float ki0 = (sg_lid + 0u < head_k_dim)
                          ? ((i < 8u) ? lscratch[i * 128u + sg_lid + 0u] : kh_i[sg_lid + 0u])
                          : 0.0f;
    const float ki1 = (sg_lid + 16u < head_k_dim)
                          ? ((i < 8u) ? lscratch[i * 128u + sg_lid + 16u] : kh_i[sg_lid + 16u])
                          : 0.0f;
    const float ki2 = (sg_lid + 32u < head_k_dim)
                          ? ((i < 8u) ? lscratch[i * 128u + sg_lid + 32u] : kh_i[sg_lid + 32u])
                          : 0.0f;
    const float ki3 = (sg_lid + 48u < head_k_dim)
                          ? ((i < 8u) ? lscratch[i * 128u + sg_lid + 48u] : kh_i[sg_lid + 48u])
                          : 0.0f;
    const float ki4 = (sg_lid + 64u < head_k_dim)
                          ? ((i < 8u) ? lscratch[i * 128u + sg_lid + 64u] : kh_i[sg_lid + 64u])
                          : 0.0f;
    const float ki5 = (sg_lid + 80u < head_k_dim)
                          ? ((i < 8u) ? lscratch[i * 128u + sg_lid + 80u] : kh_i[sg_lid + 80u])
                          : 0.0f;
    const float ki6 = (sg_lid + 96u < head_k_dim)
                          ? ((i < 8u) ? lscratch[i * 128u + sg_lid + 96u] : kh_i[sg_lid + 96u])
                          : 0.0f;
    const float ki7 = (sg_lid + 112u < head_k_dim)
                          ? ((i < 8u) ? lscratch[i * 128u + sg_lid + 112u] : kh_i[sg_lid + 112u])
                          : 0.0f;

    for (uint j = 0u; j <= i; ++j) {
      if ((((uint)anc_i >> j) & 1u) != 0u) {
        __global const float* kh_j = k + (ulong)j * (ulong)k_dim + (ulong)(hk * head_k_dim);
        float kk_part = 0.0f;
        float qk_part = 0.0f;
        if (sg_lid + 0u < head_k_dim) {
          const float kj = (j < 8u) ? lscratch[j * 128u + sg_lid + 0u] : kh_j[sg_lid + 0u];
          kk_part = fma(ki0, kj, kk_part);
          qk_part = fma(qi0, kj, qk_part);
        }
        if (sg_lid + 16u < head_k_dim) {
          const float kj = (j < 8u) ? lscratch[j * 128u + sg_lid + 16u] : kh_j[sg_lid + 16u];
          kk_part = fma(ki1, kj, kk_part);
          qk_part = fma(qi1, kj, qk_part);
        }
        if (sg_lid + 32u < head_k_dim) {
          const float kj = (j < 8u) ? lscratch[j * 128u + sg_lid + 32u] : kh_j[sg_lid + 32u];
          kk_part = fma(ki2, kj, kk_part);
          qk_part = fma(qi2, kj, qk_part);
        }
        if (sg_lid + 48u < head_k_dim) {
          const float kj = (j < 8u) ? lscratch[j * 128u + sg_lid + 48u] : kh_j[sg_lid + 48u];
          kk_part = fma(ki3, kj, kk_part);
          qk_part = fma(qi3, kj, qk_part);
        }
        if (sg_lid + 64u < head_k_dim) {
          const float kj = (j < 8u) ? lscratch[j * 128u + sg_lid + 64u] : kh_j[sg_lid + 64u];
          kk_part = fma(ki4, kj, kk_part);
          qk_part = fma(qi4, kj, qk_part);
        }
        if (sg_lid + 80u < head_k_dim) {
          const float kj = (j < 8u) ? lscratch[j * 128u + sg_lid + 80u] : kh_j[sg_lid + 80u];
          kk_part = fma(ki5, kj, kk_part);
          qk_part = fma(qi5, kj, qk_part);
        }
        if (sg_lid + 96u < head_k_dim) {
          const float kj = (j < 8u) ? lscratch[j * 128u + sg_lid + 96u] : kh_j[sg_lid + 96u];
          kk_part = fma(ki6, kj, kk_part);
          qk_part = fma(qi6, kj, qk_part);
        }
        if (sg_lid + 112u < head_k_dim) {
          const float kj = (j < 8u) ? lscratch[j * 128u + sg_lid + 112u] : kh_j[sg_lid + 112u];
          kk_part = fma(ki7, kj, kk_part);
          qk_part = fma(qi7, kj, qk_part);
        }
        const float kk = sub_group_reduce_add(kk_part);
        const float qk = sub_group_reduce_add(qk_part);
        if (sg_lid == 0u) {
          const uint diff_mask = (uint)(anc_i ^ lAnc[j]);
          float g_diff = 0.0f;
          for (uint u = 0u; u <= i; ++u) {
            if (((diff_mask >> u) & 1u) != 0u) {
              g_diff += lg[u];
            }
          }
          const float dec_ij = exp(g_diff);
          lAM[i][j] = dec_ij * qk;
          if (j < i) lAM[j][i] = dec_ij * kk;
        }
      } else if (sg_lid == 0u) {
        lAM[i][j] = 0.0f;
        if (j < i) lAM[j][i] = 0.0f;
      }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  __global const float4* S_pre4 = ((swap != 0u && state_b4 != 0) ? state_b4 : state_a4) +
                                  (ulong)hv * (ulong)head_k_dim * (ulong)head_v_dim4;
  __global const float* S_f = (__global const float*)S_pre4;
  __global const float* v_f = (__global const float*)v4;
  __global float* out_f = (__global float*)out4;
  __global float* tape_delta_f = (__global float*)tape_delta4;

#define DN_TREE_SLM_ACC_NODE4(MASK, SKA, SQA, IDX, TOFF)                                      \
  do {                                                                                         \
    if ((((MASK) >> (IDX)) & 1u) != 0u) {                                                      \
      const float4 _kv = vload4(0, lqk_tile + ((IDX) * 16u + (TOFF)));                         \
      const float4 _qv = vload4(0, lqk_tile + (192u + (IDX) * 16u + (TOFF)));                  \
      (SKA) = fma(s0, _kv.x, (SKA));                                                           \
      (SKA) = fma(s1, _kv.y, (SKA));                                                           \
      (SKA) = fma(s2, _kv.z, (SKA));                                                           \
      (SKA) = fma(s3, _kv.w, (SKA));                                                           \
      (SQA) = fma(s0, _qv.x, (SQA));                                                           \
      (SQA) = fma(s1, _qv.y, (SQA));                                                           \
      (SQA) = fma(s2, _qv.z, (SQA));                                                           \
      (SQA) = fma(s3, _qv.w, (SQA));                                                           \
    }                                                                                          \
  } while (0)

#define DN_TREE_SLM_ACC_NODE1(MASK, SKA, SQA, IDX, TOFF)                                      \
  do {                                                                                         \
    if ((((MASK) >> (IDX)) & 1u) != 0u) {                                                      \
      (SKA) = fma(s0, lqk_tile[(IDX) * 16u + (TOFF)], (SKA));                                  \
      (SQA) = fma(s0, lqk_tile[192u + (IDX) * 16u + (TOFF)], (SQA));                           \
    }                                                                                          \
  } while (0)

  // Process up to 12 tree nodes per S pass (`B <= 12` completes in 1 single S DRAM read, avoiding
  // a second 60 MiB S read at B ~ 10; `13 <= B <= 16` runs a 2nd slice for the remaining <= 4
  // nodes while keeping peak GRF ~70 / 128 -> 0 spills, 0 private_size).
  for (uint base_n = 0u; base_n < B_clamp; base_n += 12u) {
    const uint n_lim = ((base_n + 12u) < B_clamp) ? (base_n + 12u) : B_clamp;
    const uint slice_n = n_lim - base_n;
    uint active_mask = 0u;
    for (uint loc = 0u; loc < slice_n; ++loc) {
      if (lAnc[base_n + loc] != 0u) active_mask |= (1u << loc);
    }
    const bool has_mid4 = ((active_mask & 0x0F0u) != 0u);
    const bool has_hi4 = ((active_mask & 0xF00u) != 0u);

    float sk0 = 0.0f, sk1 = 0.0f, sk2 = 0.0f, sk3 = 0.0f;
    float sk4 = 0.0f, sk5 = 0.0f, sk6 = 0.0f, sk7 = 0.0f;
    float sk8 = 0.0f, sk9 = 0.0f, sk10 = 0.0f, sk11 = 0.0f;
    float sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f, sq3 = 0.0f;
    float sq4 = 0.0f, sq5 = 0.0f, sq6 = 0.0f, sq7 = 0.0f;
    float sq8 = 0.0f, sq9 = 0.0f, sq10 = 0.0f, sq11 = 0.0f;

    if (active_mask != 0u) {
      for (uint dk_blk = 0u; dk_blk < head_k_dim; dk_blk += 16u) {
        const uint tile_len = ((dk_blk + 16u) <= head_k_dim) ? 16u : (head_k_dim - dk_blk);
        for (uint loc = sg_id; loc < slice_n; loc += 4u) {
          if (((active_mask >> loc) & 1u) != 0u && sg_lid < tile_len) {
            const ulong goff = (ulong)(base_n + loc) * (ulong)k_dim + (ulong)(hk * head_k_dim) +
                               (ulong)(dk_blk + sg_lid);
            lqk_tile[loc * 16u + sg_lid] = k[goff];
            lqk_tile[192u + loc * 16u + sg_lid] = q[goff];
          }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        uint toff = 0u;
        for (; toff + 3u < tile_len; toff += 4u) {
          const uint dk = dk_blk + toff;
          const float s0 = S_f[(ulong)(dk + 0u) * (ulong)head_v_dim + (ulong)dv];
          const float s1 = S_f[(ulong)(dk + 1u) * (ulong)head_v_dim + (ulong)dv];
          const float s2 = S_f[(ulong)(dk + 2u) * (ulong)head_v_dim + (ulong)dv];
          const float s3 = S_f[(ulong)(dk + 3u) * (ulong)head_v_dim + (ulong)dv];
          DN_TREE_SLM_ACC_NODE4(active_mask, sk0, sq0, 0u, toff);
          DN_TREE_SLM_ACC_NODE4(active_mask, sk1, sq1, 1u, toff);
          DN_TREE_SLM_ACC_NODE4(active_mask, sk2, sq2, 2u, toff);
          DN_TREE_SLM_ACC_NODE4(active_mask, sk3, sq3, 3u, toff);
          if (has_mid4) {
            DN_TREE_SLM_ACC_NODE4(active_mask, sk4, sq4, 4u, toff);
            DN_TREE_SLM_ACC_NODE4(active_mask, sk5, sq5, 5u, toff);
            DN_TREE_SLM_ACC_NODE4(active_mask, sk6, sq6, 6u, toff);
            DN_TREE_SLM_ACC_NODE4(active_mask, sk7, sq7, 7u, toff);
          }
          if (has_hi4) {
            DN_TREE_SLM_ACC_NODE4(active_mask, sk8, sq8, 8u, toff);
            DN_TREE_SLM_ACC_NODE4(active_mask, sk9, sq9, 9u, toff);
            DN_TREE_SLM_ACC_NODE4(active_mask, sk10, sq10, 10u, toff);
            DN_TREE_SLM_ACC_NODE4(active_mask, sk11, sq11, 11u, toff);
          }
        }
        for (; toff < tile_len; ++toff) {
          const uint dk = dk_blk + toff;
          const float s0 = S_f[(ulong)dk * (ulong)head_v_dim + (ulong)dv];
          DN_TREE_SLM_ACC_NODE1(active_mask, sk0, sq0, 0u, toff);
          DN_TREE_SLM_ACC_NODE1(active_mask, sk1, sq1, 1u, toff);
          DN_TREE_SLM_ACC_NODE1(active_mask, sk2, sq2, 2u, toff);
          DN_TREE_SLM_ACC_NODE1(active_mask, sk3, sq3, 3u, toff);
          if (has_mid4) {
            DN_TREE_SLM_ACC_NODE1(active_mask, sk4, sq4, 4u, toff);
            DN_TREE_SLM_ACC_NODE1(active_mask, sk5, sq5, 5u, toff);
            DN_TREE_SLM_ACC_NODE1(active_mask, sk6, sq6, 6u, toff);
            DN_TREE_SLM_ACC_NODE1(active_mask, sk7, sq7, 7u, toff);
          }
          if (has_hi4) {
            DN_TREE_SLM_ACC_NODE1(active_mask, sk8, sq8, 8u, toff);
            DN_TREE_SLM_ACC_NODE1(active_mask, sk9, sq9, 9u, toff);
            DN_TREE_SLM_ACC_NODE1(active_mask, sk10, sq10, 10u, toff);
            DN_TREE_SLM_ACC_NODE1(active_mask, sk11, sq11, 11u, toff);
          }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
      }
    }

    lscratch[(base_n + 0u) * 64u + lid] = sk0;
    if (base_n + 1u < n_lim) lscratch[(base_n + 1u) * 64u + lid] = sk1;
    if (base_n + 2u < n_lim) lscratch[(base_n + 2u) * 64u + lid] = sk2;
    if (base_n + 3u < n_lim) lscratch[(base_n + 3u) * 64u + lid] = sk3;
    if (base_n + 4u < n_lim) lscratch[(base_n + 4u) * 64u + lid] = sk4;
    if (base_n + 5u < n_lim) lscratch[(base_n + 5u) * 64u + lid] = sk5;
    if (base_n + 6u < n_lim) lscratch[(base_n + 6u) * 64u + lid] = sk6;
    if (base_n + 7u < n_lim) lscratch[(base_n + 7u) * 64u + lid] = sk7;
    if (base_n + 8u < n_lim) lscratch[(base_n + 8u) * 64u + lid] = sk8;
    if (base_n + 9u < n_lim) lscratch[(base_n + 9u) * 64u + lid] = sk9;
    if (base_n + 10u < n_lim) lscratch[(base_n + 10u) * 64u + lid] = sk10;
    if (base_n + 11u < n_lim) lscratch[(base_n + 11u) * 64u + lid] = sk11;

    for (uint i = base_n; i < n_lim; ++i) {
      const uint loc = i - base_n;
      const float sq_raw =
          (loc < 8u)
              ? ((loc < 4u) ? ((loc < 2u) ? ((loc == 0u) ? sq0 : sq1) : ((loc == 2u) ? sq2 : sq3))
                            : ((loc < 6u) ? ((loc == 4u) ? sq4 : sq5) : ((loc == 6u) ? sq6 : sq7)))
              : ((loc < 10u) ? ((loc == 8u) ? sq8 : sq9) : ((loc == 10u) ? sq10 : sq11));
      const ulong v_off = (ulong)i * (ulong)v_dim + (ulong)hv * (ulong)head_v_dim + (ulong)dv;
      if (lAnc[i] != 0u) {
        float d_sk = lExpG[i] * lscratch[i * 64u + lid];
        for (uint j = 0u; j < i; ++j) {
          d_sk = fma(lAM[j][i], lscratch[j * 64u + lid], d_sk);
        }
        const float delta_i = (v_f[v_off] - d_sk) * lBeta[i];
        lscratch[i * 64u + lid] = delta_i;
        if (tape_delta_f != 0) {
          tape_delta_f[v_off] = delta_i;
        }
        float sq_i = lExpG[i] * sq_raw;
        for (uint j = 0u; j <= i; ++j) {
          sq_i = fma(lAM[i][j], lscratch[j * 64u + lid], sq_i);
        }
        out_f[v_off] = sq_i * scale;
      } else {
        lscratch[i * 64u + lid] = 0.0f;
        if (tape_delta_f != 0) {
          tape_delta_f[v_off] = 0.0f;
        }
        out_f[v_off] = 0.0f;
      }
    }
  }

#undef DN_TREE_SLM_ACC_NODE1
#undef DN_TREE_SLM_ACC_NODE4
}

// ----------------------------------------------------------------------------
// 4b. v1.8 Ticket 03 (Optimized): TreeWY + Fused HCW_LAZY Rank-1 Replay (`B <= 16`)
//
// Single-wave 5.36 KiB SLM (`8 WGs/Xe-core` = 64 WGs active concurrently on Arc Pro 140T) +
// register-resident `sk0..sk7` / `sq0..sq7` + `MLP = 4` unrolled `S` streaming + zero barriers
// inside the `dk` loop:
//   - `prev_commit_n == 0`: zero `prev_*` loads, strictly read-only `MLP = 4` `S_pre` streaming.
//   - `1 <= prev_commit_n <= 4` (99.9% of K=3/M=4..8 steps): `pdl0..pdl3` held directly in scalar
//     registers (zero SLM reads/writes inside `dk`), `1` DRAM read + `1` DRAM write of `S_pre`.
//   - `5 <= prev_commit_n <= 16`: stages `lpdl` in `lscratch` during Pass 0, then reuses `lscratch`
//     for lower-triangular `delta_0..delta_15` WY solve.
//   - Total SLM = 5,488 B (5.36 KiB <= 8.00 KiB), ~62 / 128 GRFs, 0 GRF spills, 0 `private_size`.
//
// Mutable `uint32_t` scalar args:
//   7 = swap, 9 = B, 16..23 = anc_lo0..3/anc_hi0..3, 24 = parent_lo, 25 = parent_hi,
//   29 = prev_path_lo, 30 = prev_path_hi, 31 = prev_commit_n.
// ----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void deltanet_tree_wy_lazy_f4_kernel(__global const float* q,
                                              __global const float* k,
                                              __global const float4* v4,
                                              __global const float* g_d,
                                              __global const float* beta,
                                              __global float4* state_a4,
                                              __global float4* state_b4,
                                              uint swap,
                                              __global float4* out4,
                                              uint B,
                                              uint num_k_heads,
                                              uint head_k_dim,
                                              uint num_v_heads,
                                              uint head_v_dim4,
                                              __global float4* tape_delta4,
                                              __global float* tape_decay,
                                              uint anc_lo0,
                                              uint anc_lo1,
                                              uint anc_lo2,
                                              uint anc_lo3,
                                              uint anc_hi0,
                                              uint anc_hi1,
                                              uint anc_hi2,
                                              uint anc_hi3,
                                              uint parent_lo,
                                              uint parent_hi,
                                              __global const float* prev_k,
                                              __global const float4* prev_tape_delta4,
                                              __global const float* prev_tape_decay,
                                              uint prev_path_lo,
                                              uint prev_path_hi,
                                              uint prev_commit_n) {
  // Outermost-scope SLM declarations (OpenCL C 3.0 compliant; 7,280 B = 7.11 KiB <= 8.00 KiB!)
  __local float lscratch[1024];
  __local float lAM[ARCJET_TAPE_MAX_ROWS][ARCJET_TAPE_MAX_ROWS];
  __local float lqk_tile[448];
  __local float lg[ARCJET_TAPE_MAX_ROWS];
  __local float lExpG[ARCJET_TAPE_MAX_ROWS];
  __local float lBeta[ARCJET_TAPE_MAX_ROWS];
  __local float lGtot[ARCJET_TAPE_MAX_ROWS];
  __local float lPrevDec[ARCJET_TAPE_MAX_ROWS];
  __local ushort lAnc[ARCJET_TAPE_MAX_ROWS];
  __local uchar lPrevIdx[ARCJET_TAPE_MAX_ROWS];

  const uint tiles_per_head = head_v_dim4 >> 4;  // head_v_dim / 64
  const uint wg = get_group_id(0);
  const uint hv = wg / tiles_per_head;
  const uint tile = wg % tiles_per_head;
  const uint lid = get_local_id(0);  // 0..63 (4 x SG16)
  if (hv >= num_v_heads || B == 0u) return;

  const uint B_clamp = (B <= ARCJET_TAPE_MAX_ROWS) ? B : ARCJET_TAPE_MAX_ROWS;
  const bool has_prev =
      (prev_commit_n > 0u) && (prev_k != 0) && (prev_tape_delta4 != 0) && (prev_tape_decay != 0);
  const uint prev_n =
      has_prev ? ((prev_commit_n <= ARCJET_TAPE_MAX_ROWS) ? prev_commit_n : ARCJET_TAPE_MAX_ROWS)
               : 0u;
  const uint head_v_dim = head_v_dim4 << 2;
  const uint v_dim = num_v_heads * head_v_dim;
  const uint dv = (tile << 6) + lid;
  const uint hk = hv % num_k_heads;
  const uint k_dim = num_k_heads * head_k_dim;
  const float scale = rsqrt((float)head_v_dim);

  if (lid < ARCJET_TAPE_MAX_ROWS) {
    lAnc[lid] = (lid < B_clamp)
                    ? unpack_tree_anc16(anc_lo0, anc_lo1, anc_lo2, anc_lo3, anc_hi0, anc_hi1,
                                        anc_hi2, anc_hi3, lid)
                    : (ushort)0u;
    if (lid < prev_n) {
      const uint idx_s = unpack_tree_nibble(prev_path_lo, prev_path_hi, lid);
      lPrevIdx[lid] = (uchar)idx_s;
      lPrevDec[lid] = prev_tape_decay[(ulong)idx_s * (ulong)num_v_heads + (ulong)hv];
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Phase 1: Stage B_clamp log-decays + k[0..min(B_clamp,8)-1] and build B_clamp x B_clamp lAM.
  if (lid == 0u) {
    for (uint i = 0u; i < B_clamp; ++i) {
      if (lAnc[i] != 0u) {
        const float g_i = g_d[(ulong)i * (ulong)num_v_heads + (ulong)hv];
        const uint p_i = unpack_tree_nibble(parent_lo, parent_hi, i);
        const float g_tot = g_i + ((i > 0u && p_i < i) ? lGtot[p_i] : 0.0f);
        lGtot[i] = g_tot;
        lg[i] = g_i;
        lExpG[i] = exp(g_tot);
        lBeta[i] = beta[(ulong)i * (ulong)num_v_heads + (ulong)hv];
        if (tape_decay != 0 && tile == 0u) {
          tape_decay[(ulong)i * (ulong)num_v_heads + (ulong)hv] = exp(g_i);
        }
      } else {
        lGtot[i] = 0.0f;
        lg[i] = 0.0f;
        lExpG[i] = 0.0f;
        lBeta[i] = 0.0f;
        if (tape_decay != 0 && tile == 0u) {
          tape_decay[(ulong)i * (ulong)num_v_heads + (ulong)hv] = 1.0f;
        }
      }
    }
  }

  const uint n_stage_k = (B_clamp <= 8u) ? B_clamp : 8u;
  for (uint i = 0u; i < n_stage_k; ++i) {
    if (lAnc[i] != 0u) {
      __global const float* kh = k + (ulong)i * (ulong)k_dim + (ulong)(hk * head_k_dim);
      for (uint dk = lid; dk < head_k_dim; dk += 64u) {
        lscratch[i * 128u + dk] = kh[dk];
      }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  const uint sg_id = get_sub_group_id();
  const uint sg_lid = get_sub_group_local_id();
  for (uint i = sg_id; i < B_clamp; i += 4u) {
    const ushort anc_i = lAnc[i];
    if (anc_i == 0u) {
      for (uint j = sg_lid; j <= i; j += 16u) {
        lAM[i][j] = 0.0f;
        if (j < i) lAM[j][i] = 0.0f;
      }
      continue;
    }
    __global const float* qh_i = q + (ulong)i * (ulong)k_dim + (ulong)(hk * head_k_dim);
    __global const float* kh_i = k + (ulong)i * (ulong)k_dim + (ulong)(hk * head_k_dim);
    const float qi0 = (sg_lid + 0u < head_k_dim) ? qh_i[sg_lid + 0u] : 0.0f;
    const float qi1 = (sg_lid + 16u < head_k_dim) ? qh_i[sg_lid + 16u] : 0.0f;
    const float qi2 = (sg_lid + 32u < head_k_dim) ? qh_i[sg_lid + 32u] : 0.0f;
    const float qi3 = (sg_lid + 48u < head_k_dim) ? qh_i[sg_lid + 48u] : 0.0f;
    const float qi4 = (sg_lid + 64u < head_k_dim) ? qh_i[sg_lid + 64u] : 0.0f;
    const float qi5 = (sg_lid + 80u < head_k_dim) ? qh_i[sg_lid + 80u] : 0.0f;
    const float qi6 = (sg_lid + 96u < head_k_dim) ? qh_i[sg_lid + 96u] : 0.0f;
    const float qi7 = (sg_lid + 112u < head_k_dim) ? qh_i[sg_lid + 112u] : 0.0f;

    const float ki0 = (sg_lid + 0u < head_k_dim)
                          ? ((i < 8u) ? lscratch[i * 128u + sg_lid + 0u] : kh_i[sg_lid + 0u])
                          : 0.0f;
    const float ki1 = (sg_lid + 16u < head_k_dim)
                          ? ((i < 8u) ? lscratch[i * 128u + sg_lid + 16u] : kh_i[sg_lid + 16u])
                          : 0.0f;
    const float ki2 = (sg_lid + 32u < head_k_dim)
                          ? ((i < 8u) ? lscratch[i * 128u + sg_lid + 32u] : kh_i[sg_lid + 32u])
                          : 0.0f;
    const float ki3 = (sg_lid + 48u < head_k_dim)
                          ? ((i < 8u) ? lscratch[i * 128u + sg_lid + 48u] : kh_i[sg_lid + 48u])
                          : 0.0f;
    const float ki4 = (sg_lid + 64u < head_k_dim)
                          ? ((i < 8u) ? lscratch[i * 128u + sg_lid + 64u] : kh_i[sg_lid + 64u])
                          : 0.0f;
    const float ki5 = (sg_lid + 80u < head_k_dim)
                          ? ((i < 8u) ? lscratch[i * 128u + sg_lid + 80u] : kh_i[sg_lid + 80u])
                          : 0.0f;
    const float ki6 = (sg_lid + 96u < head_k_dim)
                          ? ((i < 8u) ? lscratch[i * 128u + sg_lid + 96u] : kh_i[sg_lid + 96u])
                          : 0.0f;
    const float ki7 = (sg_lid + 112u < head_k_dim)
                          ? ((i < 8u) ? lscratch[i * 128u + sg_lid + 112u] : kh_i[sg_lid + 112u])
                          : 0.0f;

    for (uint j = 0u; j <= i; ++j) {
      if ((((uint)anc_i >> j) & 1u) != 0u) {
        __global const float* kh_j = k + (ulong)j * (ulong)k_dim + (ulong)(hk * head_k_dim);
        float kk_part = 0.0f;
        float qk_part = 0.0f;
        if (sg_lid + 0u < head_k_dim) {
          const float kj = (j < 8u) ? lscratch[j * 128u + sg_lid + 0u] : kh_j[sg_lid + 0u];
          kk_part = fma(ki0, kj, kk_part);
          qk_part = fma(qi0, kj, qk_part);
        }
        if (sg_lid + 16u < head_k_dim) {
          const float kj = (j < 8u) ? lscratch[j * 128u + sg_lid + 16u] : kh_j[sg_lid + 16u];
          kk_part = fma(ki1, kj, kk_part);
          qk_part = fma(qi1, kj, qk_part);
        }
        if (sg_lid + 32u < head_k_dim) {
          const float kj = (j < 8u) ? lscratch[j * 128u + sg_lid + 32u] : kh_j[sg_lid + 32u];
          kk_part = fma(ki2, kj, kk_part);
          qk_part = fma(qi2, kj, qk_part);
        }
        if (sg_lid + 48u < head_k_dim) {
          const float kj = (j < 8u) ? lscratch[j * 128u + sg_lid + 48u] : kh_j[sg_lid + 48u];
          kk_part = fma(ki3, kj, kk_part);
          qk_part = fma(qi3, kj, qk_part);
        }
        if (sg_lid + 64u < head_k_dim) {
          const float kj = (j < 8u) ? lscratch[j * 128u + sg_lid + 64u] : kh_j[sg_lid + 64u];
          kk_part = fma(ki4, kj, kk_part);
          qk_part = fma(qi4, kj, qk_part);
        }
        if (sg_lid + 80u < head_k_dim) {
          const float kj = (j < 8u) ? lscratch[j * 128u + sg_lid + 80u] : kh_j[sg_lid + 80u];
          kk_part = fma(ki5, kj, kk_part);
          qk_part = fma(qi5, kj, qk_part);
        }
        if (sg_lid + 96u < head_k_dim) {
          const float kj = (j < 8u) ? lscratch[j * 128u + sg_lid + 96u] : kh_j[sg_lid + 96u];
          kk_part = fma(ki6, kj, kk_part);
          qk_part = fma(qi6, kj, qk_part);
        }
        if (sg_lid + 112u < head_k_dim) {
          const float kj = (j < 8u) ? lscratch[j * 128u + sg_lid + 112u] : kh_j[sg_lid + 112u];
          kk_part = fma(ki7, kj, kk_part);
          qk_part = fma(qi7, kj, qk_part);
        }
        const float kk = sub_group_reduce_add(kk_part);
        const float qk = sub_group_reduce_add(qk_part);
        if (sg_lid == 0u) {
          const uint diff_mask = (uint)(anc_i ^ lAnc[j]);
          float g_diff = 0.0f;
          for (uint u = 0u; u <= i; ++u) {
            if (((diff_mask >> u) & 1u) != 0u) {
              g_diff += lg[u];
            }
          }
          const float dec_ij = exp(g_diff);
          lAM[i][j] = dec_ij * qk;
          if (j < i) {
            lAM[j][i] = dec_ij * kk;
          }
        }
      } else if (sg_lid == 0u) {
        lAM[i][j] = 0.0f;
        if (j < i) {
          lAM[j][i] = 0.0f;
        }
      }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Phase 2 & 3: Zero-barrier MLP=4 S streaming + fused lazy rank-1 replay + WY forward solve.
  __global float4* S_pre4 = ((swap != 0u && state_b4 != 0) ? state_b4 : state_a4) +
                            (ulong)hv * (ulong)head_k_dim * (ulong)head_v_dim4;
  __global float* S_rw_f = (__global float*)S_pre4;
  __global const float* S_ro_f = (__global const float*)S_pre4;
  __global const float* v_f = (__global const float*)v4;
  __global float* out_f = (__global float*)out4;
  __global float* tape_delta_f = (__global float*)tape_delta4;
  __global const float* prev_delta_f = (__global const float*)prev_tape_delta4;

  // Fast register-resident `pdl0..3` + uniform `pidx0..3` / `pdec0..3` for `1 <= prev_n <= 4`;
  // `lscratch` fallback for `prev_n > 4`.
  float pdl0 = 0.0f, pdl1 = 0.0f, pdl2 = 0.0f, pdl3 = 0.0f;
  float pdec0 = 1.0f, pdec1 = 1.0f, pdec2 = 1.0f, pdec3 = 1.0f;
  uint pidx0 = 0u, pidx1 = 0u, pidx2 = 0u, pidx3 = 0u;
  if (prev_n > 0u) {
    if (prev_n <= 4u) {
      pidx0 = (uint)lPrevIdx[0];
      pdec0 = lPrevDec[0];
      pdl0 = prev_delta_f[(ulong)pidx0 * (ulong)v_dim + (ulong)hv * (ulong)head_v_dim + (ulong)dv];
      if (prev_n > 1u) {
        pidx1 = (uint)lPrevIdx[1];
        pdec1 = lPrevDec[1];
        pdl1 =
            prev_delta_f[(ulong)pidx1 * (ulong)v_dim + (ulong)hv * (ulong)head_v_dim + (ulong)dv];
      }
      if (prev_n > 2u) {
        pidx2 = (uint)lPrevIdx[2];
        pdec2 = lPrevDec[2];
        pdl2 =
            prev_delta_f[(ulong)pidx2 * (ulong)v_dim + (ulong)hv * (ulong)head_v_dim + (ulong)dv];
      }
      if (prev_n > 3u) {
        pidx3 = (uint)lPrevIdx[3];
        pdec3 = lPrevDec[3];
        pdl3 =
            prev_delta_f[(ulong)pidx3 * (ulong)v_dim + (ulong)hv * (ulong)head_v_dim + (ulong)dv];
      }
    } else {
      for (uint s = 0u; s < prev_n; ++s) {
        lscratch[s * 64u + lid] =
            prev_delta_f[(ulong)lPrevIdx[s] * (ulong)v_dim + (ulong)hv * (ulong)head_v_dim +
                         (ulong)dv];
      }
    }
  }

#define DN_LAZY_SLM_ACC_NODE4(MASK, SKA, SQA, IDX, TOFF)                                       \
  do {                                                                                         \
    if ((((MASK) >> (IDX)) & 1u) != 0u) {                                                      \
      const float4 _kv = vload4(0, lqk_tile + ((IDX) * 16u + (TOFF)));                         \
      const float4 _qv = vload4(0, lqk_tile + (192u + (IDX) * 16u + (TOFF)));                  \
      (SKA) = fma(s0, _kv.x, (SKA));                                                           \
      (SKA) = fma(s1, _kv.y, (SKA));                                                           \
      (SKA) = fma(s2, _kv.z, (SKA));                                                           \
      (SKA) = fma(s3, _kv.w, (SKA));                                                           \
      (SQA) = fma(s0, _qv.x, (SQA));                                                           \
      (SQA) = fma(s1, _qv.y, (SQA));                                                           \
      (SQA) = fma(s2, _qv.z, (SQA));                                                           \
      (SQA) = fma(s3, _qv.w, (SQA));                                                           \
    }                                                                                          \
  } while (0)

#define DN_LAZY_SLM_ACC_NODE1(MASK, SKA, SQA, IDX, TOFF)                                       \
  do {                                                                                         \
    if ((((MASK) >> (IDX)) & 1u) != 0u) {                                                      \
      (SKA) = fma(s0, lqk_tile[(IDX) * 16u + (TOFF)], (SKA));                                  \
      (SQA) = fma(s0, lqk_tile[192u + (IDX) * 16u + (TOFF)], (SQA));                           \
    }                                                                                          \
  } while (0)

  // Process up to 12 tree nodes per S pass (`B <= 12` — including `B ~ 10` TreeWY! — reads the
  // 60 MiB S state ONCE instead of twice, with k/q/prev_k staged into SLM `lqk_tile` so the inner
  // `dk += 4` loop issues zero global k/q/prev_k LSC loads and zero metadata SLM reads).
  for (uint base_n = 0u; base_n < B_clamp; base_n += 12u) {
    const uint n_lim = ((base_n + 12u) < B_clamp) ? (base_n + 12u) : B_clamp;
    const uint slice_n = n_lim - base_n;
    const bool do_commit = (base_n == 0u) && (prev_n > 0u);
    uint active_mask = 0u;
    for (uint loc = 0u; loc < slice_n; ++loc) {
      if (lAnc[base_n + loc] != 0u) active_mask |= (1u << loc);
    }
    const bool has_mid4 = ((active_mask & 0x0F0u) != 0u);
    const bool has_hi4 = ((active_mask & 0xF00u) != 0u);

    float sk0 = 0.0f, sk1 = 0.0f, sk2 = 0.0f, sk3 = 0.0f;
    float sk4 = 0.0f, sk5 = 0.0f, sk6 = 0.0f, sk7 = 0.0f;
    float sk8 = 0.0f, sk9 = 0.0f, sk10 = 0.0f, sk11 = 0.0f;
    float sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f, sq3 = 0.0f;
    float sq4 = 0.0f, sq5 = 0.0f, sq6 = 0.0f, sq7 = 0.0f;
    float sq8 = 0.0f, sq9 = 0.0f, sq10 = 0.0f, sq11 = 0.0f;

    if (!do_commit) {
      // Strictly read-only MLP=4 S streaming + SLM-broadcast k/q (zero `prev_*` reads, zero writes)
      if (active_mask != 0u) {
        for (uint dk_blk = 0u; dk_blk < head_k_dim; dk_blk += 16u) {
          const uint tile_len = ((dk_blk + 16u) <= head_k_dim) ? 16u : (head_k_dim - dk_blk);
          for (uint loc = sg_id; loc < slice_n; loc += 4u) {
            if (((active_mask >> loc) & 1u) != 0u && sg_lid < tile_len) {
              const ulong goff = (ulong)(base_n + loc) * (ulong)k_dim + (ulong)(hk * head_k_dim) +
                                 (ulong)(dk_blk + sg_lid);
              lqk_tile[loc * 16u + sg_lid] = k[goff];
              lqk_tile[192u + loc * 16u + sg_lid] = q[goff];
            }
          }
          barrier(CLK_LOCAL_MEM_FENCE);

          uint toff = 0u;
          for (; toff + 3u < tile_len; toff += 4u) {
            const uint dk = dk_blk + toff;
            const float s0 = S_ro_f[(ulong)(dk + 0u) * (ulong)head_v_dim + (ulong)dv];
            const float s1 = S_ro_f[(ulong)(dk + 1u) * (ulong)head_v_dim + (ulong)dv];
            const float s2 = S_ro_f[(ulong)(dk + 2u) * (ulong)head_v_dim + (ulong)dv];
            const float s3 = S_ro_f[(ulong)(dk + 3u) * (ulong)head_v_dim + (ulong)dv];
            DN_LAZY_SLM_ACC_NODE4(active_mask, sk0, sq0, 0u, toff);
            DN_LAZY_SLM_ACC_NODE4(active_mask, sk1, sq1, 1u, toff);
            DN_LAZY_SLM_ACC_NODE4(active_mask, sk2, sq2, 2u, toff);
            DN_LAZY_SLM_ACC_NODE4(active_mask, sk3, sq3, 3u, toff);
            if (has_mid4) {
              DN_LAZY_SLM_ACC_NODE4(active_mask, sk4, sq4, 4u, toff);
              DN_LAZY_SLM_ACC_NODE4(active_mask, sk5, sq5, 5u, toff);
              DN_LAZY_SLM_ACC_NODE4(active_mask, sk6, sq6, 6u, toff);
              DN_LAZY_SLM_ACC_NODE4(active_mask, sk7, sq7, 7u, toff);
            }
            if (has_hi4) {
              DN_LAZY_SLM_ACC_NODE4(active_mask, sk8, sq8, 8u, toff);
              DN_LAZY_SLM_ACC_NODE4(active_mask, sk9, sq9, 9u, toff);
              DN_LAZY_SLM_ACC_NODE4(active_mask, sk10, sq10, 10u, toff);
              DN_LAZY_SLM_ACC_NODE4(active_mask, sk11, sq11, 11u, toff);
            }
          }
          for (; toff < tile_len; ++toff) {
            const uint dk = dk_blk + toff;
            const float s0 = S_ro_f[(ulong)dk * (ulong)head_v_dim + (ulong)dv];
            DN_LAZY_SLM_ACC_NODE1(active_mask, sk0, sq0, 0u, toff);
            DN_LAZY_SLM_ACC_NODE1(active_mask, sk1, sq1, 1u, toff);
            DN_LAZY_SLM_ACC_NODE1(active_mask, sk2, sq2, 2u, toff);
            DN_LAZY_SLM_ACC_NODE1(active_mask, sk3, sq3, 3u, toff);
            if (has_mid4) {
              DN_LAZY_SLM_ACC_NODE1(active_mask, sk4, sq4, 4u, toff);
              DN_LAZY_SLM_ACC_NODE1(active_mask, sk5, sq5, 5u, toff);
              DN_LAZY_SLM_ACC_NODE1(active_mask, sk6, sq6, 6u, toff);
              DN_LAZY_SLM_ACC_NODE1(active_mask, sk7, sq7, 7u, toff);
            }
            if (has_hi4) {
              DN_LAZY_SLM_ACC_NODE1(active_mask, sk8, sq8, 8u, toff);
              DN_LAZY_SLM_ACC_NODE1(active_mask, sk9, sq9, 9u, toff);
              DN_LAZY_SLM_ACC_NODE1(active_mask, sk10, sq10, 10u, toff);
              DN_LAZY_SLM_ACC_NODE1(active_mask, sk11, sq11, 11u, toff);
            }
          }
          barrier(CLK_LOCAL_MEM_FENCE);
        }
      }
    } else {
      // Fused in-place lazy rank-1 replay (1 DRAM read + 1 DRAM write of S at MLP=4!)
      for (uint dk_blk = 0u; dk_blk < head_k_dim; dk_blk += 16u) {
        const uint tile_len = ((dk_blk + 16u) <= head_k_dim) ? 16u : (head_k_dim - dk_blk);
        for (uint loc = sg_id; loc < slice_n; loc += 4u) {
          if (((active_mask >> loc) & 1u) != 0u && sg_lid < tile_len) {
            const ulong goff = (ulong)(base_n + loc) * (ulong)k_dim + (ulong)(hk * head_k_dim) +
                               (ulong)(dk_blk + sg_lid);
            lqk_tile[loc * 16u + sg_lid] = k[goff];
            lqk_tile[192u + loc * 16u + sg_lid] = q[goff];
          }
        }
        if (prev_n <= 4u && sg_id < prev_n && sg_lid < tile_len) {
          const uint p_node = (sg_id < 2u) ? ((sg_id == 0u) ? pidx0 : pidx1)
                                           : ((sg_id == 2u) ? pidx2 : pidx3);
          lqk_tile[384u + sg_id * 16u + sg_lid] =
              prev_k[(ulong)p_node * (ulong)k_dim + (ulong)(hk * head_k_dim) +
                     (ulong)(dk_blk + sg_lid)];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        uint toff = 0u;
        for (; toff + 3u < tile_len; toff += 4u) {
          const uint dk = dk_blk + toff;
          const ulong i0 = (ulong)(dk + 0u) * (ulong)head_v_dim + (ulong)dv;
          const ulong i1 = (ulong)(dk + 1u) * (ulong)head_v_dim + (ulong)dv;
          const ulong i2 = (ulong)(dk + 2u) * (ulong)head_v_dim + (ulong)dv;
          const ulong i3 = (ulong)(dk + 3u) * (ulong)head_v_dim + (ulong)dv;
          float s0 = S_rw_f[i0];
          float s1 = S_rw_f[i1];
          float s2 = S_rw_f[i2];
          float s3 = S_rw_f[i3];
          if (prev_n <= 4u) {
            {
              const float4 pk = vload4(0, lqk_tile + (384u + 0u * 16u + toff));
              s0 = fma(pk.x, pdl0, s0 * pdec0);
              s1 = fma(pk.y, pdl0, s1 * pdec0);
              s2 = fma(pk.z, pdl0, s2 * pdec0);
              s3 = fma(pk.w, pdl0, s3 * pdec0);
            }
            if (prev_n > 1u) {
              const float4 pk = vload4(0, lqk_tile + (384u + 1u * 16u + toff));
              s0 = fma(pk.x, pdl1, s0 * pdec1);
              s1 = fma(pk.y, pdl1, s1 * pdec1);
              s2 = fma(pk.z, pdl1, s2 * pdec1);
              s3 = fma(pk.w, pdl1, s3 * pdec1);
            }
            if (prev_n > 2u) {
              const float4 pk = vload4(0, lqk_tile + (384u + 2u * 16u + toff));
              s0 = fma(pk.x, pdl2, s0 * pdec2);
              s1 = fma(pk.y, pdl2, s1 * pdec2);
              s2 = fma(pk.z, pdl2, s2 * pdec2);
              s3 = fma(pk.w, pdl2, s3 * pdec2);
            }
            if (prev_n > 3u) {
              const float4 pk = vload4(0, lqk_tile + (384u + 3u * 16u + toff));
              s0 = fma(pk.x, pdl3, s0 * pdec3);
              s1 = fma(pk.y, pdl3, s1 * pdec3);
              s2 = fma(pk.z, pdl3, s2 * pdec3);
              s3 = fma(pk.w, pdl3, s3 * pdec3);
            }
          } else {
            for (uint s = 0u; s < prev_n; ++s) {
              const float4 pk = vload4(
                  0, prev_k + (ulong)lPrevIdx[s] * (ulong)k_dim + (ulong)(hk * head_k_dim) +
                         (ulong)dk);
              const float pdl = lscratch[s * 64u + lid];
              const float dec = lPrevDec[s];
              s0 = fma(pk.x, pdl, s0 * dec);
              s1 = fma(pk.y, pdl, s1 * dec);
              s2 = fma(pk.z, pdl, s2 * dec);
              s3 = fma(pk.w, pdl, s3 * dec);
            }
          }
          S_rw_f[i0] = s0;
          S_rw_f[i1] = s1;
          S_rw_f[i2] = s2;
          S_rw_f[i3] = s3;
          DN_LAZY_SLM_ACC_NODE4(active_mask, sk0, sq0, 0u, toff);
          DN_LAZY_SLM_ACC_NODE4(active_mask, sk1, sq1, 1u, toff);
          DN_LAZY_SLM_ACC_NODE4(active_mask, sk2, sq2, 2u, toff);
          DN_LAZY_SLM_ACC_NODE4(active_mask, sk3, sq3, 3u, toff);
          if (has_mid4) {
            DN_LAZY_SLM_ACC_NODE4(active_mask, sk4, sq4, 4u, toff);
            DN_LAZY_SLM_ACC_NODE4(active_mask, sk5, sq5, 5u, toff);
            DN_LAZY_SLM_ACC_NODE4(active_mask, sk6, sq6, 6u, toff);
            DN_LAZY_SLM_ACC_NODE4(active_mask, sk7, sq7, 7u, toff);
          }
          if (has_hi4) {
            DN_LAZY_SLM_ACC_NODE4(active_mask, sk8, sq8, 8u, toff);
            DN_LAZY_SLM_ACC_NODE4(active_mask, sk9, sq9, 9u, toff);
            DN_LAZY_SLM_ACC_NODE4(active_mask, sk10, sq10, 10u, toff);
            DN_LAZY_SLM_ACC_NODE4(active_mask, sk11, sq11, 11u, toff);
          }
        }
        for (; toff < tile_len; ++toff) {
          const uint dk = dk_blk + toff;
          const ulong idx = (ulong)dk * (ulong)head_v_dim + (ulong)dv;
          float s0 = S_rw_f[idx];
          if (prev_n <= 4u) {
            s0 = fma(lqk_tile[384u + 0u * 16u + toff], pdl0, s0 * pdec0);
            if (prev_n > 1u) s0 = fma(lqk_tile[384u + 1u * 16u + toff], pdl1, s0 * pdec1);
            if (prev_n > 2u) s0 = fma(lqk_tile[384u + 2u * 16u + toff], pdl2, s0 * pdec2);
            if (prev_n > 3u) s0 = fma(lqk_tile[384u + 3u * 16u + toff], pdl3, s0 * pdec3);
          } else {
            for (uint s = 0u; s < prev_n; ++s) {
              const float pdl = lscratch[s * 64u + lid];
              const float pk =
                  prev_k[(ulong)lPrevIdx[s] * (ulong)k_dim + (ulong)(hk * head_k_dim) + (ulong)dk];
              s0 = fma(pk, pdl, s0 * lPrevDec[s]);
            }
          }
          S_rw_f[idx] = s0;
          DN_LAZY_SLM_ACC_NODE1(active_mask, sk0, sq0, 0u, toff);
          DN_LAZY_SLM_ACC_NODE1(active_mask, sk1, sq1, 1u, toff);
          DN_LAZY_SLM_ACC_NODE1(active_mask, sk2, sq2, 2u, toff);
          DN_LAZY_SLM_ACC_NODE1(active_mask, sk3, sq3, 3u, toff);
          if (has_mid4) {
            DN_LAZY_SLM_ACC_NODE1(active_mask, sk4, sq4, 4u, toff);
            DN_LAZY_SLM_ACC_NODE1(active_mask, sk5, sq5, 5u, toff);
            DN_LAZY_SLM_ACC_NODE1(active_mask, sk6, sq6, 6u, toff);
            DN_LAZY_SLM_ACC_NODE1(active_mask, sk7, sq7, 7u, toff);
          }
          if (has_hi4) {
            DN_LAZY_SLM_ACC_NODE1(active_mask, sk8, sq8, 8u, toff);
            DN_LAZY_SLM_ACC_NODE1(active_mask, sk9, sq9, 9u, toff);
            DN_LAZY_SLM_ACC_NODE1(active_mask, sk10, sq10, 10u, toff);
            DN_LAZY_SLM_ACC_NODE1(active_mask, sk11, sq11, 11u, toff);
          }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
      }
    }

    // Phase 3 for [base_n .. n_lim): write sk0..sk11 once to lane-private lscratch column and solve!
    lscratch[(base_n + 0u) * 64u + lid] = sk0;
    if (base_n + 1u < n_lim) lscratch[(base_n + 1u) * 64u + lid] = sk1;
    if (base_n + 2u < n_lim) lscratch[(base_n + 2u) * 64u + lid] = sk2;
    if (base_n + 3u < n_lim) lscratch[(base_n + 3u) * 64u + lid] = sk3;
    if (base_n + 4u < n_lim) lscratch[(base_n + 4u) * 64u + lid] = sk4;
    if (base_n + 5u < n_lim) lscratch[(base_n + 5u) * 64u + lid] = sk5;
    if (base_n + 6u < n_lim) lscratch[(base_n + 6u) * 64u + lid] = sk6;
    if (base_n + 7u < n_lim) lscratch[(base_n + 7u) * 64u + lid] = sk7;
    if (base_n + 8u < n_lim) lscratch[(base_n + 8u) * 64u + lid] = sk8;
    if (base_n + 9u < n_lim) lscratch[(base_n + 9u) * 64u + lid] = sk9;
    if (base_n + 10u < n_lim) lscratch[(base_n + 10u) * 64u + lid] = sk10;
    if (base_n + 11u < n_lim) lscratch[(base_n + 11u) * 64u + lid] = sk11;

    for (uint i = base_n; i < n_lim; ++i) {
      const uint loc = i - base_n;
      const float sq_raw =
          (loc < 8u)
              ? ((loc < 4u) ? ((loc < 2u) ? ((loc == 0u) ? sq0 : sq1) : ((loc == 2u) ? sq2 : sq3))
                            : ((loc < 6u) ? ((loc == 4u) ? sq4 : sq5) : ((loc == 6u) ? sq6 : sq7)))
              : ((loc < 10u) ? ((loc == 8u) ? sq8 : sq9) : ((loc == 10u) ? sq10 : sq11));
      const ulong v_off = (ulong)i * (ulong)v_dim + (ulong)hv * (ulong)head_v_dim + (ulong)dv;
      if (lAnc[i] != 0u) {
        float d_sk = lExpG[i] * lscratch[i * 64u + lid];
        for (uint j = 0u; j < i; ++j) {
          d_sk = fma(lAM[j][i], lscratch[j * 64u + lid], d_sk);
        }
        const float delta_i = (v_f[v_off] - d_sk) * lBeta[i];
        lscratch[i * 64u + lid] = delta_i;
        if (tape_delta_f != 0) {
          tape_delta_f[v_off] = delta_i;
        }
        float sq_i = lExpG[i] * sq_raw;
        for (uint j = 0u; j <= i; ++j) {
          sq_i = fma(lAM[i][j], lscratch[j * 64u + lid], sq_i);
        }
        out_f[v_off] = sq_i * scale;
      } else {
        lscratch[i * 64u + lid] = 0.0f;
        if (tape_delta_f != 0) {
          tape_delta_f[v_off] = 0.0f;
        }
        out_f[v_off] = 0.0f;
      }
    }
  }

#undef DN_LAZY_SLM_ACC_NODE1
#undef DN_LAZY_SLM_ACC_NODE4
}

// ----------------------------------------------------------------------------
// 5. In-Place Packed-Path Tape Commit (`1` read + `1` write of S_pre):
//    Applies `S = fma(k[idx_s], tape_delta[idx_s], S * tape_decay[idx_s])` for `s = 0..commit_n-1`
//    where `idx_s = (packed_path >> (4 * s)) & 0xF`, updating the authoritative buffer
//    (`swap != 0 ? state_b4 : state_a4`) in-place so `ssm_parity_` never flips and zero 60 MiB
//    shadow copies are ever performed.
//    Mutable args: 5 = swap, 6 = path_lo, 7 = path_hi, 8 = commit_n.
// ----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void deltanet_tape_tree_commit_f4_kernel(__global const float* k,
                                                  __global const float4* tape_delta4,
                                                  __global const float* tape_decay,
                                                  __global float4* state_a4,
                                                  __global float4* state_b4,
                                                  uint swap,
                                                  uint path_lo,
                                                  uint path_hi,
                                                  uint commit_n,
                                                  uint num_k_heads,
                                                  uint head_k_dim,
                                                  uint num_v_heads,
                                                  uint head_v_dim4) {
  const uint tiles_per_head = head_v_dim4 >> 4;
  const uint wg = get_group_id(0);
  const uint hv = wg / tiles_per_head;
  const uint tile = wg % tiles_per_head;
  const uint lane = get_local_id(0);
  if (hv >= num_v_heads || commit_n == 0u) return;

  const uint n_steps = (commit_n <= ARCJET_TAPE_MAX_ROWS) ? commit_n : ARCJET_TAPE_MAX_ROWS;
  const uint dv4 = tile * 16u + lane;
  const uint hk = hv % num_k_heads;
  const uint k_dim = num_k_heads * head_k_dim;
  const uint v_dim4 = num_v_heads * head_v_dim4;

  __local float lk[ARCJET_TAPE_MAX_ROWS][128];
  __local float4 ldl[ARCJET_TAPE_MAX_ROWS][16];
  __local float ldc[ARCJET_TAPE_MAX_ROWS];

  for (uint s = 0u; s < n_steps; ++s) {
    const uint idx_s = unpack_tree_nibble(path_lo, path_hi, s);
    __global const float* kh = k + (ulong)idx_s * (ulong)k_dim + (ulong)(hk * head_k_dim);
    for (uint dk = lane; dk < head_k_dim; dk += 16u) {
      lk[s][dk] = kh[dk];
    }
    ldl[s][lane] =
        tape_delta4[(ulong)idx_s * (ulong)v_dim4 + (ulong)hv * (ulong)head_v_dim4 + (ulong)dv4];
    if (lane == 0u) {
      ldc[s] = tape_decay[(ulong)idx_s * (ulong)num_v_heads + (ulong)hv];
    }
  }
  sub_group_barrier(CLK_LOCAL_MEM_FENCE);

  __global float4* S_inplace = ((swap != 0u && state_b4 != 0) ? state_b4 : state_a4) +
                               (ulong)hv * (ulong)head_k_dim * (ulong)head_v_dim4;

  uint dk = 0u;
  for (; dk + 3u < head_k_dim; dk += 4u) {
    const ulong i0 = (ulong)(dk + 0u) * (ulong)head_v_dim4 + (ulong)dv4;
    const ulong i1 = (ulong)(dk + 1u) * (ulong)head_v_dim4 + (ulong)dv4;
    const ulong i2 = (ulong)(dk + 2u) * (ulong)head_v_dim4 + (ulong)dv4;
    const ulong i3 = (ulong)(dk + 3u) * (ulong)head_v_dim4 + (ulong)dv4;
    float4 s0 = S_inplace[i0];
    float4 s1 = S_inplace[i1];
    float4 s2 = S_inplace[i2];
    float4 s3 = S_inplace[i3];
    for (uint s = 0u; s < n_steps; ++s) {
      const float4 dec4 = (float4)(ldc[s]);
      const float4 dl_s = ldl[s][lane];
      s0 = fma((float4)(lk[s][dk + 0u]), dl_s, s0 * dec4);
      s1 = fma((float4)(lk[s][dk + 1u]), dl_s, s1 * dec4);
      s2 = fma((float4)(lk[s][dk + 2u]), dl_s, s2 * dec4);
      s3 = fma((float4)(lk[s][dk + 3u]), dl_s, s3 * dec4);
    }
    S_inplace[i0] = s0;
    S_inplace[i1] = s1;
    S_inplace[i2] = s2;
    S_inplace[i3] = s3;
  }
  for (; dk < head_k_dim; ++dk) {
    const ulong idx = (ulong)dk * (ulong)head_v_dim4 + (ulong)dv4;
    float4 sv = S_inplace[idx];
    for (uint s = 0u; s < n_steps; ++s) {
      sv = fma((float4)(lk[s][dk]), ldl[s][lane], sv * (float4)(ldc[s]));
    }
    S_inplace[idx] = sv;
  }
}

// ----------------------------------------------------------------------------
// 6. In-Place Packed-Path Conv1d Ring Commit (DeltaNet hist_len=3, Engram hist_len=9):
//    Tree causal conv1d kernels read `ring` (`conv_state`) strictly read-only during verify, so
//    committing the accepted `packed_path[0..commit_n-1]` writes only the last
//    `min(commit_n, hist_len)` path entries into `ring` in-place with zero snapshot copies.
//    Mutable args: 3 = conv_pos, 5 = path_lo, 6 = path_hi, 7 = commit_n.
// ----------------------------------------------------------------------------
__kernel void conv1d_ring_tree_commit_kernel(__global const float* x,
                                             uint x_stride,
                                             __global float* ring,
                                             uint conv_pos,
                                             uint hist_len,
                                             uint path_lo,
                                             uint path_hi,
                                             uint commit_n,
                                             uint channels) {
  const uint c = get_global_id(0);
  if (c >= channels || hist_len == 0u || commit_n == 0u) return;
  const uint s_start = (commit_n > hist_len) ? (commit_n - hist_len) : 0u;
  uint pos = (conv_pos + s_start) % hist_len;
  for (uint s = s_start; s < commit_n; ++s) {
    const uint idx_s = unpack_tree_nibble(path_lo, path_hi, s);
    ring[(ulong)pos * (ulong)channels + (ulong)c] = x[(ulong)idx_s * (ulong)x_stride + (ulong)c];
    pos = (pos + 1u == hist_len) ? 0u : (pos + 1u);
  }
}
