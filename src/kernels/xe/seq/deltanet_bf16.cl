#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable

// ============================================================================
// v1.6 Ticket 04 -- BF16 Gated DeltaNet Recurrent State (60 MiB -> 30 MiB)
//
// Dedicated module (lazily loaded when ARCJET_DN_STATE_BF16=1) so existing FP32
// kernels in `deltanet_fused.cl` and `deltanet_tape.cl` remain untouched.
//
// Precision & Bit-Exactness Contract:
//   - State S[num_v_heads, head_k_dim, head_v_dim] is stored in IEEE bfloat16
//     (`ushort` / packed `uint` pairs), cutting state DRAM traffic 2x.
//   - ALL inner recurrence math (`sk = S^T k`, `delta = (v - sk * decay) * beta`,
//     `S' = fma(k, delta, S * decay)`, `sq = S'^T q`) executes in FP32 registers.
//   - Exact round-to-nearest-even (RNE) `FP32 -> BF16` is applied at every token
//     boundary when storing `S'`, and verify row `t+1` computes `sk_{t+1}` from
//     `bf16_to_f32(S'_{bf16})`. Consequently:
//       (1) M = 2..8 verify outputs & states are 100% bit-identical to M
//           sequential M = 1 BF16 decode steps;
//       (2) partial-accept c-step tape replay (`deltanet_bf16_tape_replay_batch_kernel`)
//           is 100% bit-identical to verify's intermediate state after row c - 1.
// ============================================================================

#define ARCJET_BF16_TAPE_MAX_ROWS 16u

inline ushort f32_to_bf16_rne(float f) {
  const uint u = as_uint(f);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
    return (ushort)((u >> 16) | 0x0040u);
  }
  const uint rounding_bias = 0x00007FFFu + ((u >> 16) & 1u);
  return (ushort)((u + rounding_bias) >> 16);
}

inline float bf16_to_f32(ushort b) {
  return as_float(((uint)b) << 16);
}

inline uint f32x2_to_bf16x2_rne(float2 v) {
  return ((uint)f32_to_bf16_rne(v.x)) | (((uint)f32_to_bf16_rne(v.y)) << 16);
}

inline float2 bf16x2_to_f32x2(uint p) {
  return (float2)(as_float((p & 0xFFFFu) << 16), as_float(p & 0xFFFF0000u));
}

// ----------------------------------------------------------------------------
// 0. FP32 <-> BF16 state conversion utilities (for prefill/checkpoint interop)
// ----------------------------------------------------------------------------
__kernel void deltanet_bf16_convert_from_f32_kernel(__global const float* src_f32,
                                                    __global ushort* dst_bf16,
                                                    uint count) {
  const uint i = get_global_id(0);
  if (i >= count) return;
  dst_bf16[i] = f32_to_bf16_rne(src_f32[i]);
}

__kernel void deltanet_bf16_convert_to_f32_kernel(__global const ushort* src_bf16,
                                                  __global float* dst_f32,
                                                  uint count) {
  const uint i = get_global_id(0);
  if (i >= count) return;
  dst_f32[i] = bf16_to_f32(src_bf16[i]);
}

// ----------------------------------------------------------------------------
// 1. M = 1 Single-Step BF16 Decode Recurrent Kernel (1 read + 1 write of S)
//    Grid: num_v_heads * (head_v_dim / 64) WGs, lx = 32 (2 x SG16).
//    For head_k_dim == 128: processes 2 sub-tiles of 32 contiguous BF16 dv
//    columns (64 bytes = 1 exact cacheline per dk row). Holds dk = 0..15 in
//    8 packed uint registers (16 GRFs) and dk = 16..127 in 7 KiB SLM
//    (`lS[112 * 32]` of ushort) -> 8 KiB SLM/WG (8 WGs/Xe-core; target: 0 GRF
//    spills on arl-h, verified via ocloc in Wave 2).
// ----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void deltanet_bf16_decode_kernel(__global const float* q,
                                          __global const float* k,
                                          __global const float* v,
                                          __global const float* g_d,
                                          __global const float* beta,
                                          __global ushort* state_bf16,
                                          __global float* out,
                                          uint num_k_heads,
                                          uint head_k_dim,
                                          uint num_v_heads,
                                          uint head_v_dim) {
  const uint tiles_per_head = head_v_dim >> 6;  // head_v_dim / 64
  const uint wg = get_group_id(0);
  const uint hv = wg / tiles_per_head;
  const uint tile = wg % tiles_per_head;
  const uint lid = get_local_id(0);  // 0..31 (2 x SG16)
  if (hv >= num_v_heads) return;

  const uint hk = hv % num_k_heads;
  const float scale = rsqrt((float)head_v_dim);

  __local float lq[128];
  __local float lk[128];
  __local ushort lS[112 * 32];

  __global const float* qh = q + (ulong)(hk * head_k_dim);
  __global const float* kh = k + (ulong)(hk * head_k_dim);
  for (uint dk = lid; dk < head_k_dim; dk += 32u) {
    lq[dk] = qh[dk];
    lk[dk] = kh[dk];
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  const float decay = exp(g_d[(ulong)hv]);
  const float b_val = beta[(ulong)hv];
  __global ushort* S = state_bf16 + (ulong)hv * (ulong)head_k_dim * (ulong)head_v_dim;

  if (head_k_dim == 128u) {
    for (uint sub = 0u; sub < 2u; ++sub) {
      const uint dv = (tile << 6) + (sub << 5) + lid;
      const float v_val = v[(ulong)hv * (ulong)head_v_dim + (ulong)dv];

      uint s_pack[8];
      float sk_raw = 0.0f;

      #pragma unroll
      for (uint r = 0u; r < 8u; ++r) {
        const uint dk0 = r << 1;
        const ushort b0 = S[(ulong)(dk0 + 0u) * (ulong)head_v_dim + (ulong)dv];
        const ushort b1 = S[(ulong)(dk0 + 1u) * (ulong)head_v_dim + (ulong)dv];
        s_pack[r] = ((uint)b0) | (((uint)b1) << 16);
        sk_raw = fma(bf16_to_f32(b0), lk[dk0 + 0u], sk_raw);
        sk_raw = fma(bf16_to_f32(b1), lk[dk0 + 1u], sk_raw);
      }

      for (uint row = 0u; row < 112u; row += 4u) {
        const uint dk0 = 16u + row;
        const ushort b0 = S[(ulong)(dk0 + 0u) * (ulong)head_v_dim + (ulong)dv];
        const ushort b1 = S[(ulong)(dk0 + 1u) * (ulong)head_v_dim + (ulong)dv];
        const ushort b2 = S[(ulong)(dk0 + 2u) * (ulong)head_v_dim + (ulong)dv];
        const ushort b3 = S[(ulong)(dk0 + 3u) * (ulong)head_v_dim + (ulong)dv];
        lS[(row + 0u) * 32u + lid] = b0;
        lS[(row + 1u) * 32u + lid] = b1;
        lS[(row + 2u) * 32u + lid] = b2;
        lS[(row + 3u) * 32u + lid] = b3;
        sk_raw = fma(bf16_to_f32(b0), lk[dk0 + 0u], sk_raw);
        sk_raw = fma(bf16_to_f32(b1), lk[dk0 + 1u], sk_raw);
        sk_raw = fma(bf16_to_f32(b2), lk[dk0 + 2u], sk_raw);
        sk_raw = fma(bf16_to_f32(b3), lk[dk0 + 3u], sk_raw);
      }

      const float delta = (v_val - sk_raw * decay) * b_val;
      float sq = 0.0f;

      #pragma unroll
      for (uint r = 0u; r < 8u; ++r) {
        const uint dk0 = r << 1;
        const float2 sp = bf16x2_to_f32x2(s_pack[r]);
        const float s0 = fma(lk[dk0 + 0u], delta, sp.x * decay);
        const float s1 = fma(lk[dk0 + 1u], delta, sp.y * decay);
        S[(ulong)(dk0 + 0u) * (ulong)head_v_dim + (ulong)dv] = f32_to_bf16_rne(s0);
        S[(ulong)(dk0 + 1u) * (ulong)head_v_dim + (ulong)dv] = f32_to_bf16_rne(s1);
        sq = fma(s0, lq[dk0 + 0u], sq);
        sq = fma(s1, lq[dk0 + 1u], sq);
      }

      for (uint row = 0u; row < 112u; row += 4u) {
        const uint dk0 = 16u + row;
        const float s0 = fma(lk[dk0 + 0u], delta, bf16_to_f32(lS[(row + 0u) * 32u + lid]) * decay);
        const float s1 = fma(lk[dk0 + 1u], delta, bf16_to_f32(lS[(row + 1u) * 32u + lid]) * decay);
        const float s2 = fma(lk[dk0 + 2u], delta, bf16_to_f32(lS[(row + 2u) * 32u + lid]) * decay);
        const float s3 = fma(lk[dk0 + 3u], delta, bf16_to_f32(lS[(row + 3u) * 32u + lid]) * decay);
        S[(ulong)(dk0 + 0u) * (ulong)head_v_dim + (ulong)dv] = f32_to_bf16_rne(s0);
        S[(ulong)(dk0 + 1u) * (ulong)head_v_dim + (ulong)dv] = f32_to_bf16_rne(s1);
        S[(ulong)(dk0 + 2u) * (ulong)head_v_dim + (ulong)dv] = f32_to_bf16_rne(s2);
        S[(ulong)(dk0 + 3u) * (ulong)head_v_dim + (ulong)dv] = f32_to_bf16_rne(s3);
        sq = fma(s0, lq[dk0 + 0u], sq);
        sq = fma(s1, lq[dk0 + 1u], sq);
        sq = fma(s2, lq[dk0 + 2u], sq);
        sq = fma(s3, lq[dk0 + 3u], sq);
      }

      out[(ulong)hv * (ulong)head_v_dim + (ulong)dv] = sq * scale;
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    return;
  }

  // Generic head_k_dim != 128 (still head_k_dim <= 128)
  for (uint sub = 0u; sub < 2u; ++sub) {
    const uint dv = (tile << 6) + (sub << 5) + lid;
    const float v_val = v[(ulong)hv * (ulong)head_v_dim + (ulong)dv];
    float sk_raw = 0.0f;
    for (uint dk = 0u; dk < head_k_dim; ++dk) {
      sk_raw = fma(bf16_to_f32(S[(ulong)dk * (ulong)head_v_dim + (ulong)dv]), lk[dk], sk_raw);
    }
    const float delta = (v_val - sk_raw * decay) * b_val;
    float sq = 0.0f;
    for (uint dk = 0u; dk < head_k_dim; ++dk) {
      const ulong idx = (ulong)dk * (ulong)head_v_dim + (ulong)dv;
      const float sv = fma(lk[dk], delta, bf16_to_f32(S[idx]) * decay);
      S[idx] = f32_to_bf16_rne(sv);
      sq = fma(sv, lq[dk], sq);
    }
    out[(ulong)hv * (ulong)head_v_dim + (ulong)dv] = sq * scale;
  }
}

// ----------------------------------------------------------------------------
// 2. M = 1..16 Non-Destructive BF16 Verify Ping-Pong + FP32 Tape-Capture Kernel
//    Grid: num_v_heads * (head_v_dim / 64) WGs, lx = 64 (4 x SG16).
//    SLM = 2.5 KiB/WG (double-buffered q, triple-buffered k).
//    Row 0 reads S_pre = (swap ? state_b : state_a) read-only and writes
//    S_dst = (swap ? state_a : state_b); rows >= 1 update S_dst in place while
//    fusing next row's sk_next from the exact BF16-rounded state so partial-accept
//    tape replay matches intermediate verify states bit-for-bit.
//    Mutable args: 7 = swap, 9 = T.
// ----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void deltanet_bf16_verify_pingpong_kernel(__global const float* q,
                                                   __global const float* k,
                                                   __global const float* v,
                                                   __global const float* g_d,
                                                   __global const float* beta,
                                                   __global ushort* state_a_bf16,
                                                   __global ushort* state_b_bf16,
                                                   uint swap,
                                                   __global float* out,
                                                   uint T,
                                                   uint num_k_heads,
                                                   uint head_k_dim,
                                                   uint num_v_heads,
                                                   uint head_v_dim,
                                                   __global float* tape_delta,
                                                   __global float* tape_decay) {
  const uint tiles_per_head = head_v_dim >> 6;  // head_v_dim / 64
  const uint wg = get_group_id(0);
  const uint hv = wg / tiles_per_head;
  const uint tile = wg % tiles_per_head;
  const uint lid = get_local_id(0);  // 0..63 (4 x SG16)
  if (hv >= num_v_heads || T == 0u) return;

  const uint dv = (tile << 6) + lid;
  const uint hk = hv % num_k_heads;
  const uint k_dim = num_k_heads * head_k_dim;
  const uint v_dim = num_v_heads * head_v_dim;
  const float scale = rsqrt((float)head_v_dim);

  __local float lq[2][128];
  __local float lk[3][128];

  const ulong S_off = (ulong)hv * (ulong)head_k_dim * (ulong)head_v_dim;
  __global const ushort* S_pre = ((swap != 0u) ? state_b_bf16 : state_a_bf16) + S_off;
  __global ushort* S_dst = ((swap != 0u) ? state_a_bf16 : state_b_bf16) + S_off;

  // Preload q_0, k_0 and (when T > 1) k_1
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

  // Pass 1 for row 0: sk_0 = sum_dk bf16_to_f32(S_pre[dk][dv]) * k_0[dk]
  float sk = 0.0f;
  {
    uint dk = 0u;
    for (; dk + 3u < head_k_dim; dk += 4u) {
      sk = fma(bf16_to_f32(S_pre[(ulong)(dk + 0u) * (ulong)head_v_dim + (ulong)dv]), lk[0][dk + 0u], sk);
      sk = fma(bf16_to_f32(S_pre[(ulong)(dk + 1u) * (ulong)head_v_dim + (ulong)dv]), lk[0][dk + 1u], sk);
      sk = fma(bf16_to_f32(S_pre[(ulong)(dk + 2u) * (ulong)head_v_dim + (ulong)dv]), lk[0][dk + 2u], sk);
      sk = fma(bf16_to_f32(S_pre[(ulong)(dk + 3u) * (ulong)head_v_dim + (ulong)dv]), lk[0][dk + 3u], sk);
    }
    for (; dk < head_k_dim; ++dk) {
      sk = fma(bf16_to_f32(S_pre[(ulong)dk * (ulong)head_v_dim + (ulong)dv]), lk[0][dk], sk);
    }
  }

  uint qi = 0u;
  uint ki = 0u;
  for (uint t = 0u; t < T; ++t) {
    const uint qi_next = qi ^ 1u;
    const uint ki_next = (ki == 2u) ? 0u : (ki + 1u);
    const uint ki_next2 = (ki_next == 2u) ? 0u : (ki_next + 1u);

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
    const float v_val = v[(ulong)t * (ulong)v_dim + (ulong)hv * (ulong)head_v_dim + (ulong)dv];
    const float delta = (v_val - sk * decay) * b_val;

    if (tape_delta != 0) {
      tape_delta[(ulong)t * (ulong)v_dim + (ulong)hv * (ulong)head_v_dim + (ulong)dv] = delta;
      if (tape_decay != 0 && tile == 0u && lid == 0u) {
        tape_decay[(ulong)t * (ulong)num_v_heads + (ulong)hv] = decay;
      }
    }

    __global const ushort* S_rd = (t == 0u) ? S_pre : (__global const ushort*)S_dst;

    float sq = 0.0f;
    float sk_next = 0.0f;
    const uint has_next = (t + 1u < T) ? 1u : 0u;
    uint dk = 0u;
    for (; dk + 3u < head_k_dim; dk += 4u) {
      const ulong i0 = (ulong)(dk + 0u) * (ulong)head_v_dim + (ulong)dv;
      const ulong i1 = (ulong)(dk + 1u) * (ulong)head_v_dim + (ulong)dv;
      const ulong i2 = (ulong)(dk + 2u) * (ulong)head_v_dim + (ulong)dv;
      const ulong i3 = (ulong)(dk + 3u) * (ulong)head_v_dim + (ulong)dv;
      const float s0 = fma(lk[ki][dk + 0u], delta, bf16_to_f32(S_rd[i0]) * decay);
      const float s1 = fma(lk[ki][dk + 1u], delta, bf16_to_f32(S_rd[i1]) * decay);
      const float s2 = fma(lk[ki][dk + 2u], delta, bf16_to_f32(S_rd[i2]) * decay);
      const float s3 = fma(lk[ki][dk + 3u], delta, bf16_to_f32(S_rd[i3]) * decay);
      const ushort b0 = f32_to_bf16_rne(s0);
      const ushort b1 = f32_to_bf16_rne(s1);
      const ushort b2 = f32_to_bf16_rne(s2);
      const ushort b3 = f32_to_bf16_rne(s3);
      S_dst[i0] = b0;
      S_dst[i1] = b1;
      S_dst[i2] = b2;
      S_dst[i3] = b3;
      sq = fma(s0, lq[qi][dk + 0u], sq);
      sq = fma(s1, lq[qi][dk + 1u], sq);
      sq = fma(s2, lq[qi][dk + 2u], sq);
      sq = fma(s3, lq[qi][dk + 3u], sq);
      if (has_next != 0u) {
        // Use exact BF16-rounded state so row t+1 matches M=1 decode & tape replay bit-for-bit!
        sk_next = fma(bf16_to_f32(b0), lk[ki_next][dk + 0u], sk_next);
        sk_next = fma(bf16_to_f32(b1), lk[ki_next][dk + 1u], sk_next);
        sk_next = fma(bf16_to_f32(b2), lk[ki_next][dk + 2u], sk_next);
        sk_next = fma(bf16_to_f32(b3), lk[ki_next][dk + 3u], sk_next);
      }
    }
    for (; dk < head_k_dim; ++dk) {
      const ulong idx = (ulong)dk * (ulong)head_v_dim + (ulong)dv;
      const float sv = fma(lk[ki][dk], delta, bf16_to_f32(S_rd[idx]) * decay);
      const ushort bv = f32_to_bf16_rne(sv);
      S_dst[idx] = bv;
      sq = fma(sv, lq[qi][dk], sq);
      if (has_next != 0u) {
        sk_next = fma(bf16_to_f32(bv), lk[ki_next][dk], sk_next);
      }
    }

    out[(ulong)t * (ulong)v_dim + (ulong)hv * (ulong)head_v_dim + (ulong)dv] = sq * scale;
    sk = sk_next;
    qi = qi_next;
    ki = ki_next;
    if (t + 1u < T) {
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }
}

// ----------------------------------------------------------------------------
// 3. Single-Dispatch Multi-Layer (e.g. 30-Layer) BF16 Tape-Replay / Commit Kernel
//    Eliminates 30 per-layer host launches & barriers on speculative rejection!
//    Grid: num_layers * num_v_heads * (head_v_dim / 64) WGs, lx = 64 (4 x SG16).
//    SLM = 12.06 KiB/WG (lk[16][128] + ldl[16][64] + ldc[16]); target: 0 GRF
//    spills on arl-h (verified via ocloc in Wave 2).
//    ONE read + ONE write of BF16 S per element across all `commit_n` steps,
//    applying exact BF16 RNE rounding at every token boundary so the committed
//    state is 100% bit-identical to verify row `commit_n - 1`.
//    When `commit_n == 0` and `in_place == 0`, copies `S_pre -> S_dst` cleanly
//    so 0-accepted speculative rollbacks overwrite rejected state in `S_dst`
//    (and mutable command-list ID alignment is preserved).
//
//    Addressing modes:
//      - `layer_offsets_elems == 0`: uniform element strides
//        `k_layer_stride`, `tape_delta_layer_stride`, `tape_decay_layer_stride`,
//        `state_layer_stride` per layer `l`.
//      - `layer_offsets_elems != 0`: 5 ulong element offsets per layer `l`:
//        `[l*5 + 0] = k_off`, `[l*5 + 1] = delta_off`, `[l*5 + 2] = decay_off`,
//        `[l*5 + 3] = state_a_off`, `[l*5 + 4] = state_b_off`.
//    Modes:
//      - `in_place == 0`: out-of-place ping-pong (`swap == 0`: A -> B; `swap == 1`: B -> A)
//      - `in_place != 0`: in-place commit into `(swap != 0 && state_b != 0) ? B : A`
//    Mutable args: 10 = swap, 11 = in_place, 12 = commit_n.
// ----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void deltanet_bf16_tape_replay_batch_kernel(__global const float* k_base,
                                                     __global const float* tape_delta_base,
                                                     __global const float* tape_decay_base,
                                                     __global ushort* state_a_base,
                                                     __global ushort* state_b_base,
                                                     __global const ulong* layer_offsets_elems,
                                                     ulong k_layer_stride,
                                                     ulong tape_delta_layer_stride,
                                                     ulong tape_decay_layer_stride,
                                                     ulong state_layer_stride,
                                                     uint swap,
                                                     uint in_place,
                                                     uint commit_n,
                                                     uint num_layers,
                                                     uint num_k_heads,
                                                     uint head_k_dim,
                                                     uint num_v_heads,
                                                     uint head_v_dim) {
  const uint tiles_per_head = head_v_dim >> 6;  // head_v_dim / 64
  const uint wgs_per_layer = num_v_heads * tiles_per_head;
  const uint wg = get_group_id(0);
  const uint layer = wg / wgs_per_layer;
  const uint wg_rem = wg % wgs_per_layer;
  const uint hv = wg_rem / tiles_per_head;
  const uint tile = wg_rem % tiles_per_head;
  const uint lid = get_local_id(0);  // 0..63 (4 x SG16)
  if (layer >= num_layers || hv >= num_v_heads || (commit_n == 0u && in_place != 0u)) return;

  const uint n_steps =
      (commit_n <= ARCJET_BF16_TAPE_MAX_ROWS) ? commit_n : ARCJET_BF16_TAPE_MAX_ROWS;
  const uint dv = (tile << 6) + lid;
  const uint hk = hv % num_k_heads;
  const uint k_dim = num_k_heads * head_k_dim;
  const uint v_dim = num_v_heads * head_v_dim;

  ulong k_off = 0ul;
  ulong td_off = 0ul;
  ulong tc_off = 0ul;
  ulong sa_off = 0ul;
  ulong sb_off = 0ul;
  if (layer_offsets_elems != 0) {
    const ulong loff = (ulong)layer * 5ul;
    k_off = layer_offsets_elems[loff + 0ul];
    td_off = layer_offsets_elems[loff + 1ul];
    tc_off = layer_offsets_elems[loff + 2ul];
    sa_off = layer_offsets_elems[loff + 3ul];
    sb_off = layer_offsets_elems[loff + 4ul];
  } else {
    k_off = (ulong)layer * k_layer_stride;
    td_off = (ulong)layer * tape_delta_layer_stride;
    tc_off = (ulong)layer * tape_decay_layer_stride;
    sa_off = (ulong)layer * state_layer_stride;
    sb_off = (ulong)layer * state_layer_stride;
  }

  __local float lk[ARCJET_BF16_TAPE_MAX_ROWS][128];
  __local float ldl[ARCJET_BF16_TAPE_MAX_ROWS][64];
  __local float ldc[ARCJET_BF16_TAPE_MAX_ROWS];

  if (n_steps > 0u) {
    __global const float* k_l = k_base + k_off;
    __global const float* td_l = tape_delta_base + td_off;
    __global const float* tc_l = tape_decay_base + tc_off;
    for (uint t = 0u; t < n_steps; ++t) {
      __global const float* kh = k_l + (ulong)t * (ulong)k_dim + (ulong)(hk * head_k_dim);
      for (uint dk = lid; dk < head_k_dim; dk += 64u) {
        lk[t][dk] = kh[dk];
      }
      ldl[t][lid] = td_l[(ulong)t * (ulong)v_dim + (ulong)hv * (ulong)head_v_dim + (ulong)dv];
      if (lid == 0u) {
        ldc[t] = tc_l[(ulong)t * (ulong)num_v_heads + (ulong)hv];
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  const ulong head_off = (ulong)hv * (ulong)head_k_dim * (ulong)head_v_dim;
  __global ushort* sa_h = state_a_base + sa_off + head_off;
  __global ushort* sb_h = (state_b_base != 0) ? (state_b_base + sb_off + head_off) : sa_h;

  __global const ushort* S_pre = (swap != 0u && state_b_base != 0) ? sb_h : sa_h;
  __global ushort* S_dst =
      (in_place != 0u) ? ((swap != 0u && state_b_base != 0) ? sb_h : sa_h)
                       : ((swap != 0u && state_b_base != 0) ? sa_h : sb_h);

  uint dk = 0u;
  for (; dk + 3u < head_k_dim; dk += 4u) {
    const ulong i0 = (ulong)(dk + 0u) * (ulong)head_v_dim + (ulong)dv;
    const ulong i1 = (ulong)(dk + 1u) * (ulong)head_v_dim + (ulong)dv;
    const ulong i2 = (ulong)(dk + 2u) * (ulong)head_v_dim + (ulong)dv;
    const ulong i3 = (ulong)(dk + 3u) * (ulong)head_v_dim + (ulong)dv;
    ushort s0 = S_pre[i0];
    ushort s1 = S_pre[i1];
    ushort s2 = S_pre[i2];
    ushort s3 = S_pre[i3];
    for (uint t = 0u; t < n_steps; ++t) {
      const float dec = ldc[t];
      const float dl = ldl[t][lid];
      s0 = f32_to_bf16_rne(fma(lk[t][dk + 0u], dl, bf16_to_f32(s0) * dec));
      s1 = f32_to_bf16_rne(fma(lk[t][dk + 1u], dl, bf16_to_f32(s1) * dec));
      s2 = f32_to_bf16_rne(fma(lk[t][dk + 2u], dl, bf16_to_f32(s2) * dec));
      s3 = f32_to_bf16_rne(fma(lk[t][dk + 3u], dl, bf16_to_f32(s3) * dec));
    }
    S_dst[i0] = s0;
    S_dst[i1] = s1;
    S_dst[i2] = s2;
    S_dst[i3] = s3;
  }
  for (; dk < head_k_dim; ++dk) {
    const ulong idx = (ulong)dk * (ulong)head_v_dim + (ulong)dv;
    ushort sv = S_pre[idx];
    for (uint t = 0u; t < n_steps; ++t) {
      sv = f32_to_bf16_rne(fma(lk[t][dk], ldl[t][lid], bf16_to_f32(sv) * ldc[t]));
    }
    S_dst[idx] = sv;
  }
}
