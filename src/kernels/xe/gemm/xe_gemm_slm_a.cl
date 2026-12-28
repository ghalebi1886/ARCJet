#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#ifndef SA_CPU_EMULATION
#include "xe_quant_dequant.h"
#endif

// Prefill products in which every activation block read serves two weight blocks: the routed experts
// (first part) and the dense W6_XE matrices (last part).
//
// Grouped-MoE prefill, INT8 activations x W4_XE(g32) weights with scale-word zero points (Plane 1 +
// Plane 2 only). Same quantised inputs, tiles and output layout as `moe_{gu,dn}_w4_zp_i8*_m32`, so the
// routes can be swapped freely; tiles hold up to 32 token rows.
//
// What differs, and why:
//   - Each activation block read from SLM feeds two weight blocks (gate + up, or two neighbouring
//     down blocks). SLM delivers half a 8x8x32 `dpas` operand per clock and Xe-core, one block per
//     `dpas` therefore caps XMX at 50 %.
//   - The per-group activation steps of 8 rows arrive in one register and are used by region
//     broadcast instead of one SLM load per row and group.
//   - The zero-point term sum_g xsum[row,g] * (8 - z[g,col]) * s[g,col] is one small FP16 product
//     (4 `dpas` per 64 groups) ahead of the main loop instead of a multiply-add per group. Row sums are
//     divided by their row maximum first, so the FP16 values stay within +-1.
//   - Two activation buffers: the next phase loads while the current one is computed.

#ifndef SA_ROW_STEP  // region broadcast of lane J; P is the same data in memory (used by the CPU emulation)
#define SA_ROW_STEP(V, P, J) sub_group_broadcast((V), (J))
#endif

#define SA_FLIP4(W) as_int4((W) ^ (uint4)(0x88888888u))

// One 8-row block against two weight blocks.
#define SA_STEP(A_PTR, SX, SX_PTR, WA, FA, WB, FB, CA, CB)                                          \
  {                                                                                                \
    const int8 _a = as_int8(intel_sub_group_block_read8(A_PTR));                                   \
    {                                                                                              \
      const float8 _d = convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(_a, (WA), (int8)(0))); \
      SA_FMA8(CA, _d, FA, SX, SX_PTR)                                                              \
    }                                                                                              \
    {                                                                                              \
      const float8 _d = convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(_a, (WB), (int8)(0))); \
      SA_FMA8(CB, _d, FB, SX, SX_PTR)                                                              \
    }                                                                                              \
  }
#define SA_FMA1(C, D, F, SX, SX_PTR, J) (C).s##J = fma((D).s##J * (F), SA_ROW_STEP(SX, SX_PTR, J##u), (C).s##J);
#define SA_FMA8(C, D, F, SX, SX_PTR)                                                               \
  SA_FMA1(C, D, F, SX, SX_PTR, 0) SA_FMA1(C, D, F, SX, SX_PTR, 1) SA_FMA1(C, D, F, SX, SX_PTR, 2)  \
  SA_FMA1(C, D, F, SX, SX_PTR, 3) SA_FMA1(C, D, F, SX, SX_PTR, 4) SA_FMA1(C, D, F, SX, SX_PTR, 5)  \
  SA_FMA1(C, D, F, SX, SX_PTR, 6) SA_FMA1(C, D, F, SX, SX_PTR, 7)

// All 32 rows against weight group KB of the blocks at PA / PB (nibbles) and SA / SB (scale words).
// A: 4 x 8 rows of 32 bytes, the rows of that K-block, SXP[32]: their activation steps. One group at a time: two
// 128-byte weight reads leave room for the 16 accumulator registers of every 8 rows at 128 GRF.
#define SA_GROUP(PA, SA, PB, SB, KB, A, SXP)                                                       \
  {                                                                                                \
    const int4 _b4a = SA_FLIP4(intel_sub_group_block_read4((PA) + (KB) * 32u));                    \
    const int4 _b4b = SA_FLIP4(intel_sub_group_block_read4((PB) + (KB) * 32u));                    \
    const float _fa = decode_w4_sw_scale(intel_sub_group_block_read_us((SA) + (KB) * 8u));         \
    const float _fb = decode_w4_sw_scale(intel_sub_group_block_read_us((SB) + (KB) * 8u));         \
    const float4 _sx = as_float4(intel_sub_group_block_read4((__local const uint*)(SXP)));         \
    SA_STEP((A) + 0u, _sx.x, (SXP) + 0u, _b4a, _fa, _b4b, _fb, a0, b0)                               \
    if (m_cnt > 8u) SA_STEP((A) + 64u, _sx.y, (SXP) + 8u, _b4a, _fa, _b4b, _fb, a1, b1)               \
    if (m_cnt > 16u) SA_STEP((A) + 128u, _sx.z, (SXP) + 16u, _b4a, _fa, _b4b, _fb, a2, b2)             \
    if (m_cnt > 24u) SA_STEP((A) + 192u, _sx.w, (SXP) + 24u, _b4a, _fa, _b4b, _fb, a3, b3)             \
  }

// (8 - z) * s of two neighbouring groups, packed for the FP16 `dpas`.
inline int sa_bias2(ushort s0, ushort s1) {
  const float v0 = (8.0f - decode_w4_sw_zero(s0)) * decode_w4_sw_scale(s0);
  const float v1 = (8.0f - decode_w4_sw_zero(s1)) * decode_w4_sw_scale(s1);
  return as_int((half2)((half)v0, (half)v1));
}
#define SA_BIAS16(DST, S, FN)                                                                          \
  int8 DST;                                                                                        \
  {                                                                                                \
    const ushort8 _p = intel_sub_group_block_read_us8(S), _q = intel_sub_group_block_read_us8((S) + 64u); \
    DST = (int8)(FN(_p.s0, _p.s1), FN(_p.s2, _p.s3), FN(_p.s4, _p.s5),           \
                 FN(_p.s6, _p.s7), FN(_q.s0, _q.s1), FN(_q.s2, _q.s3),           \
                 FN(_q.s4, _q.s5), FN(_q.s6, _q.s7));                                  \
  }
// SM[32][16]: normalised sums of 16 groups for all rows.
#define SA_BIAS_STEP(SM, BA, BB)                                                                   \
  {                                                                                                \
    SA_BIAS_ROWS(SM, 0u, BA, BB, a0, b0)                                                           \
    if (m_cnt > 8u) SA_BIAS_ROWS(SM, 8u, BA, BB, a1, b1)                                           \
    if (m_cnt > 16u) SA_BIAS_ROWS(SM, 16u, BA, BB, a2, b2)                                         \
    if (m_cnt > 24u) SA_BIAS_ROWS(SM, 24u, BA, BB, a3, b3)                                         \
  }
#define SA_BIAS_ROWS(SM, R0, BA, BB, CA, CB) SA_BIAS_ROWS_AT((SM)[R0], BA, BB, CA, CB)
#define SA_BIAS_ROWS_AT(P, BA, BB, CA, CB)                                                         \
  {                                                                                                \
    const int8 _s = as_int8(intel_sub_group_block_read8((__local const uint*)(P)));                \
    CA = intel_sub_group_f16_f16_matrix_mad_k16(_s, BA, CA);                                       \
    CB = intel_sub_group_f16_f16_matrix_mad_k16(_s, BB, CB);                                       \
  }
#define SA_SCALE8(C, SX, P)                                                                        \
  C = (float8)((C).s0 * SA_ROW_STEP(SX, P, 0u), (C).s1 * SA_ROW_STEP(SX, P, 1u),                   \
               (C).s2 * SA_ROW_STEP(SX, P, 2u), (C).s3 * SA_ROW_STEP(SX, P, 3u),                   \
               (C).s4 * SA_ROW_STEP(SX, P, 4u), (C).s5 * SA_ROW_STEP(SX, P, 5u),                   \
               (C).s6 * SA_ROW_STEP(SX, P, 6u), (C).s7 * SA_ROW_STEP(SX, P, 7u));
#define SA_UNNORM()                                                                                \
  {                                                                                                \
    const float4 _n = as_float4(intel_sub_group_block_read4((__local const uint*)Norm));           \
    SA_SCALE8(a0, _n.x, Norm) SA_SCALE8(b0, _n.x, Norm)                                            \
    SA_SCALE8(a1, _n.y, Norm + 8) SA_SCALE8(b1, _n.y, Norm + 8)                                    \
    SA_SCALE8(a2, _n.z, Norm + 16) SA_SCALE8(b2, _n.z, Norm + 16)                                  \
    SA_SCALE8(a3, _n.w, Norm + 24) SA_SCALE8(b3, _n.w, Norm + 24)                                  \
  }

// Gate + up + SwiGLU -> per-group INT8 intermediate. One WG of 64 SGs per tile; N <= 512, K <= 2048,
// N % 32 == 0, K % 512 == 0.
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void moe_gu_w4_swzp_i8_slm_a(__global const uchar* restrict W_gate,
                                         __global const uchar* restrict W_up,
                                         ulong gate_stride, ulong up_stride,
                                         __global const uint* restrict X_i8,
                                         __global const float* restrict X_step,
                                         __global const float* restrict X_sum,
                                         __global const uint* restrict sorted_tok,
                                         __global uint* restrict Mid_i8,
                                         __global float* restrict Mid_step,
                                         __global float* restrict Mid_sum,
                                         __global const uint4* restrict tile_desc,
                                         __global const uint* restrict tile_count,
                                         uint N, uint K) {
  // 22 KiB: a WG that needs more than half of a Xe-core's SLM would run alone there and leave half of
  // its threads idle. The intermediate reuses the activation buffers, 16 rows at a time.
  __local uint Buf[4096];
  __local float Sx[2][8][32];
  __local half Sm[4][32][16];
  __local float Norm[32];
#define SA_A(B, S) (Buf + ((B) * 8u + (S)) * 256u)                     // [2][8][4 row blocks][64]
#define SA_MIDP(NB, R) ((__local ushort*)Buf + ((NB) * 16u + (R)) * 8u)  // [64 column blocks][16 rows][8]
  const uint slot = get_group_id(0);
  if (slot >= tile_count[0]) return;
  const uint4 td = tile_desc[slot];
  const uint m0 = td.y, m_cnt = td.z;
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint row = sg & 31u, hf = sg >> 5;
  const uint kbs = K >> 5, nbs = N >> 3;
  const bool row_ok = row < m_cnt;
  const ulong tok = row_ok ? sorted_tok[m0 + row] : 0u;
  __global const uint* xrow = X_i8 + tok * (ulong)(K >> 2);
  __global const float* xstep = X_step + tok * (ulong)kbs;

#define SA_LOAD_PHASE(PH)                                                                          \
  {                                                                                                \
    const uint _b = (PH) & 1u, _k = (PH) * 8u + hf * 4u;                                           \
    const uint4 _v = row_ok ? intel_sub_group_block_read4(xrow + _k * 8u) : (uint4)(0u);           \
    __local uint* _d = SA_A(_b, hf * 4u) + row * 8u;                                                \
    intel_sub_group_block_write(_d, _v.x);                                                         \
    intel_sub_group_block_write(_d + 256, _v.y);                                                   \
    intel_sub_group_block_write(_d + 512, _v.z);                                                   \
    intel_sub_group_block_write(_d + 768, _v.w);                                                   \
    if (hf == 0u) Sx[_b][lane][row] = row_ok ? xstep[(PH) * 8u + lane] : 0.0f;                     \
  }

  if (hf == 1u) {
    __global const float* xs = X_sum + tok * (ulong)kbs;
    float mx = 0.0f;
    if (row_ok) for (uint k = lane; k < kbs; k += 8u) mx = fmax(mx, fabs(xs[k]));
    mx = sub_group_reduce_max(mx);
    const float inv = mx > 0.0f ? 1.0f / mx : 0.0f;
    for (uint k = lane; k < kbs; k += 8u) Sm[k >> 4][row][k & 15u] = (half)(row_ok ? xs[k] * inv : 0.0f);
    if (lane == 0u) Norm[row] = mx;
  }
  SA_LOAD_PHASE(0u)
  barrier(CLK_LOCAL_MEM_FENCE);

  const uint nb = min(sg, nbs - 1u);
  const ulong p1 = (ulong)nbs * (ulong)kbs * 128ul;
  __global const uchar* wg = W_gate + (ulong)td.x * gate_stride;
  __global const uchar* wu = W_up + (ulong)td.x * up_stride;
  __global const uint* pg = (__global const uint*)wg + nb * kbs * 32u;
  __global const uint* pu = (__global const uint*)wu + nb * kbs * 32u;
  __global const ushort* sgw = (__global const ushort*)(wg + p1) + nb * kbs * 8u;
  __global const ushort* suw = (__global const ushort*)(wu + p1) + nb * kbs * 8u;
  float8 a0 = (float8)(0.0f), a1 = (float8)(0.0f), a2 = (float8)(0.0f), a3 = (float8)(0.0f);
  float8 b0 = (float8)(0.0f), b1 = (float8)(0.0f), b2 = (float8)(0.0f), b3 = (float8)(0.0f);
  __attribute__((opencl_unroll_hint(1)))
  for (uint g = 0u; g < kbs; g += 16u) {
    SA_BIAS16(bg, sgw + g * 8u, sa_bias2)
    SA_BIAS16(bu, suw + g * 8u, sa_bias2)
    SA_BIAS_STEP(Sm[g >> 4], bg, bu)
  }
  SA_UNNORM()

  __attribute__((opencl_unroll_hint(1)))
  for (uint kb0 = 0u; kb0 < kbs; kb0 += 8u) {
    const uint ph = kb0 >> 3;
    if (kb0 + 8u < kbs) SA_LOAD_PHASE(ph + 1u)
    __attribute__((opencl_unroll_hint(1)))
    for (uint s = 0u; s < 8u; ++s) {
      SA_GROUP(pg, sgw, pu, suw, kb0 + s, SA_A(ph & 1u, s), Sx[ph & 1u][s])
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
#undef SA_LOAD_PHASE

#define SA_SWIGLU(G, U) G = (G) / ((float8)(1.0f) + exp(-(G))) * (U);
#define SA_MIDROW(R0, V, J) intel_sub_group_block_write_us(SA_MIDP(sg, (R0) + J##u), as_ushort((half)(V).s##J));
#define SA_MID(R0, V)                                                                              \
  SA_MIDROW(R0, V, 0) SA_MIDROW(R0, V, 1) SA_MIDROW(R0, V, 2) SA_MIDROW(R0, V, 3)                  \
  SA_MIDROW(R0, V, 4) SA_MIDROW(R0, V, 5) SA_MIDROW(R0, V, 6) SA_MIDROW(R0, V, 7)
  // Finish all products first: that frees the `up` registers before the quantisation needs some.
  SA_SWIGLU(a0, b0)
  SA_SWIGLU(a1, b1)
  SA_SWIGLU(a2, b2)
  SA_SWIGLU(a3, b3)
  const uint kgs = N >> 5;
#define SA_COL(J) convert_float(as_half(intel_sub_group_block_read_us(SA_MIDP(kg * 4u + J##u, sg >> 2))))
// Each SG quantises a quarter row: 4 groups of 32 values = 4 neighbouring column blocks each.
#define SA_QUANT16(R0)                                                                             \
  if ((R0) + (sg >> 2) < m_cnt) {                                                                  \
    const ulong out_row = (ulong)(m0 + (R0) + (sg >> 2));                                          \
    __global uchar* dst = (__global uchar*)Mid_i8 + out_row * (ulong)N;                            \
    __attribute__((opencl_unroll_hint(1)))                                                         \
    for (uint kg = (sg & 3u) * 4u; kg < min(kgs, (sg & 3u) * 4u + 4u); ++kg) {                     \
      const float4 v = (float4)(SA_COL(0), SA_COL(1), SA_COL(2), SA_COL(3));                       \
      const float4 av = fabs(v);                                                                   \
      const float mx = sub_group_reduce_max(fmax(fmax(av.x, av.y), fmax(av.z, av.w)));             \
      const float sum = sub_group_reduce_add(v.x + v.y + v.z + v.w);                               \
      const uchar4 q = as_uchar4(convert_char4_sat_rte(v * (mx > 0.0f ? 127.0f / mx : 0.0f)));     \
      intel_sub_group_block_write_uc4(dst + kg * 32u, q);                                          \
      if (lane == 0u) {                                                                            \
        const ulong gi = out_row * (ulong)kgs + kg;                                                \
        Mid_step[gi] = mx * (1.0f / 127.0f);                                                       \
        Mid_sum[gi] = sum;                                                                         \
      }                                                                                            \
    }                                                                                              \
  }
  SA_MID(0u, a0)
  SA_MID(8u, a1)
  barrier(CLK_LOCAL_MEM_FENCE);
  SA_QUANT16(0u)
  if (m_cnt > 16u) {
    barrier(CLK_LOCAL_MEM_FENCE);
    SA_MID(0u, a2)
    SA_MID(8u, a3)
    barrier(CLK_LOCAL_MEM_FENCE);
    SA_QUANT16(16u)
  }
#undef SA_QUANT16
#undef SA_COL
#undef SA_MID
#undef SA_MIDROW
#undef SA_SWIGLU
#undef SA_MIDP
#undef SA_A
}

// Down projection -> FP32 rows. One WG of N / 32 SGs per tile covers all N columns;
// K == 512, N <= 2048, N % 256 == 0.
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void moe_dn_w4_swzp_i8_slm_a(__global const uchar* restrict W_down, ulong down_stride,
                                      __global const uint* restrict Mid_i8,
                                      __global const float* restrict Mid_step,
                                      __global const float* restrict Mid_sum,
                                      __global float* restrict Out,
                                      __global const uint4* restrict tile_desc,
                                      __global const uint* restrict tile_count,
                                      uint N) {
  __local uint As[4096];  // [16 K-blocks][4 row blocks][64]
  __local float Sx[16][32];
  __local half Sm[32][16];
  __local float Norm[32];
  const uint slot = get_group_id(0);
  if (slot >= tile_count[0]) return;
  const uint4 td = tile_desc[slot];
  const uint m0 = td.y, m_cnt = td.z;
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint nsg = N >> 5;
  __attribute__((opencl_unroll_hint(1)))
  for (uint row = sg; row < 32u; row += nsg) {
    const bool row_ok = row < m_cnt;
    const uint r = row_ok ? m0 + row : m0;
    __global const uint* src = Mid_i8 + (ulong)r * 128ul;
    __local uint* d = As + row * 8u;
    __attribute__((opencl_unroll_hint(1)))
    for (uint h = 0u; h < 16u; h += 4u) {
      const uint4 v = row_ok ? intel_sub_group_block_read4(src + h * 8u) : (uint4)(0u);
      intel_sub_group_block_write(d + h * 256u, v.x);
      intel_sub_group_block_write(d + h * 256u + 256u, v.y);
      intel_sub_group_block_write(d + h * 256u + 512u, v.z);
      intel_sub_group_block_write(d + h * 256u + 768u, v.w);
    }
    __global const float* st = Mid_step + (ulong)r * 16ul + lane;
    __global const float* sm = Mid_sum + (ulong)r * 16ul + lane;
    const float2 sv = row_ok ? (float2)(sm[0], sm[8]) : (float2)(0.0f);
    const float mx = sub_group_reduce_max(fmax(fabs(sv.x), fabs(sv.y)));
    const float inv = mx > 0.0f ? 1.0f / mx : 0.0f;
    Sm[row][lane] = (half)(sv.x * inv);
    Sm[row][lane + 8u] = (half)(sv.y * inv);
    Sx[lane][row] = row_ok ? st[0] : 0.0f;
    Sx[lane + 8u][row] = row_ok ? st[8] : 0.0f;
    if (lane == 0u) Norm[row] = mx;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  __global const uchar* w = W_down + (ulong)td.x * down_stride;
  const ulong p1 = (ulong)N * 256ul;
  __attribute__((opencl_unroll_hint(1)))
  for (uint half_i = 0u; half_i < 2u; ++half_i) {
    const uint nb = sg * 4u + half_i * 2u;
    __global const uint* pa = (__global const uint*)w + nb * 512u;
    __global const uint* pb = pa + 512u;
    __global const ushort* sa = (__global const ushort*)(w + p1) + nb * 128u;
    __global const ushort* sb = sa + 128u;
    float8 a0 = (float8)(0.0f), a1 = (float8)(0.0f), a2 = (float8)(0.0f), a3 = (float8)(0.0f);
    float8 b0 = (float8)(0.0f), b1 = (float8)(0.0f), b2 = (float8)(0.0f), b3 = (float8)(0.0f);
    {
      SA_BIAS16(ba, sa, sa_bias2)
      SA_BIAS16(bb, sb, sa_bias2)
      SA_BIAS_STEP(Sm, ba, bb)
    }
    SA_UNNORM()
    __attribute__((opencl_unroll_hint(1)))
    for (uint s = 0u; s < 16u; ++s) {
      SA_GROUP(pa, sa, pb, sb, s, As + s * 256u, Sx[s])
    }
    __global uint* o = (__global uint*)Out + (ulong)m0 * (ulong)N + nb * 8u;
#define SA_OUT1(R0, CA, CB, J) \
  if (m_cnt > (R0) + J##u) intel_sub_group_block_write2(o + ((R0) + J##u) * N, as_uint2((float2)((CA).s##J, (CB).s##J)));
#define SA_OUT(R0, CA, CB)                                                                         \
  SA_OUT1(R0, CA, CB, 0) SA_OUT1(R0, CA, CB, 1) SA_OUT1(R0, CA, CB, 2) SA_OUT1(R0, CA, CB, 3)      \
  SA_OUT1(R0, CA, CB, 4) SA_OUT1(R0, CA, CB, 5) SA_OUT1(R0, CA, CB, 6) SA_OUT1(R0, CA, CB, 7)
    SA_OUT(0u, a0, b0)
    if (m_cnt > 8u) { SA_OUT(8u, a1, b1) }
    if (m_cnt > 16u) { SA_OUT(16u, a2, b2) }
    if (m_cnt > 24u) { SA_OUT(24u, a3, b3) }
#undef SA_OUT
#undef SA_OUT1
  }
}

// ---- dense W6_XE(g32) ----

// -4 * zero * s of two neighbouring groups (codes are unpacked times 4).
inline int sa_w6_bias2(ushort s0, ushort s1) {
  const float v0 = (float)(-4 * decode_w6_zs(s0, 1u)) * decode_w6_scale(s0, 1u);
  const float v1 = (float)(-4 * decode_w6_zs(s1, 1u)) * decode_w6_scale(s1, 1u);
  return as_int((half2)((half)v0, (half)v1));
}

#define SA_DSTEP(A, WA, FA, WB, FB, CA, CB)                                                        \
  {                                                                                                \
    const int8 _a = as_int8(intel_sub_group_block_read8(A));                                       \
    CA = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(_a, (WA), (int8)(0))), (FA), CA); \
    CB = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(_a, (WB), (int8)(0))), (FB), CB); \
  }

#define SA_BIAS8(P, B, C, I)                                                                       \
  C = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8((__local const uint*)(P))), B, I);
#define SA_BIAS_COL(P, B, C0, C1, C2, C3, I0, I1, I2, I3)                                          \
  SA_BIAS8(P, B, C0, I0) SA_BIAS8((P) + 128u, B, C1, I1)                                           \
  SA_BIAS8((P) + 256u, B, C2, I2) SA_BIAS8((P) + 384u, B, C3, I3)

// C[M][N] = alpha * step[row] * (A_i8 W^T) with one activation step per row. A work-group of 32 SGs
// computes 32 rows x 512 columns, 16 columns per SG, so every activation block serves two weight
// blocks. K % 512 == 0, K <= 4096, N % 16 == 0. 8 KiB SLM.
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_w6_i8_slm_a(__global const uchar* restrict W,
                                  __global const uint* restrict A_i8,
                                  __global const float* restrict A_step,
                                  __global const int* restrict A_sum,
                                  __global float* restrict C,
                                  uint M, uint N, uint K, uint has_zp, float alpha) {
  __local uint Buf[2048];  // sums [K / 512][32 rows][16], then activations [2][4 K-blocks][4 row blocks][64]
  // Exactly 8 KiB, the 32 row factors share the buffer: SLM is handed out in powers of two, and 16 KiB per
  // work-group cost 14 %.
#define Norm ((__local float*)Buf)
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint m0 = get_group_id(0) * 32u, m_cnt = min(32u, M - m0);
  const uint kbs = K >> 5, nbs = N >> 3;
  const bool row_ok = sg < m_cnt;
  const ulong row = (ulong)(m0 + (row_ok ? sg : 0u));
  const uint nb0 = (get_group_id(1) * 32u + sg) * 2u;
  const bool col_ok = nb0 < nbs;
  const uint nb = col_ok ? nb0 : 0u;
  __global const uint* pa = (__global const uint*)W + (ulong)nb * (ulong)kbs * 48ul;
  __global const uint* pb = pa + kbs * 48u;
  __global const ushort* sa = (__global const ushort*)(W + (ulong)nbs * (ulong)kbs * 192ul) + (ulong)nb * (ulong)kbs * 8ul;
  __global const ushort* sb = sa + kbs * 8u;
  float8 a0, a1, a2, a3, b0, b1, b2, b3;

  // Zero-point term. Always executed and the accumulators start in it: zeros that live across the row
  // sums, or a branch around them, cost the registers the main loop needs.
  {
    __global const int* xs = A_sum + row * (ulong)kbs;
    __local half* sums = (__local half*)Buf;
    float mx = 0.0f;
    if (row_ok) for (uint k = lane; k < kbs; k += 8u) mx = fmax(mx, fabs((has_zp ? (float)xs[k] : 0.0f)));
    mx = sub_group_reduce_max(mx);
    const float inv = mx > 0.0f ? 1.0f / mx : 0.0f;
    for (uint k = lane; k < kbs; k += 8u) {
      sums[((k >> 4) * 32u + sg) * 16u + (k & 15u)] = (half)(row_ok ? (has_zp ? (float)xs[k] : 0.0f) * inv : 0.0f);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
#define SA_W6B(P, Q) (has_zp != 0u ? sa_w6_bias2(P, Q) : 0)  // plain FP16 scales would decode to Inf
    const float8 zero = (float8)(0.0f);
    { SA_BIAS16(ba, sa, SA_W6B) SA_BIAS_COL(sums, ba, a0, a1, a2, a3, zero, zero, zero, zero) }
    { SA_BIAS16(bb, sb, SA_W6B) SA_BIAS_COL(sums, bb, b0, b1, b2, b3, zero, zero, zero, zero) }
    __attribute__((opencl_unroll_hint(1)))
    for (uint g = 16u; g < kbs; g += 16u) {
      { SA_BIAS16(ba, sa + g * 8u, SA_W6B) SA_BIAS_COL(sums + g * 32u, ba, a0, a1, a2, a3, a0, a1, a2, a3) }
      { SA_BIAS16(bb, sb + g * 8u, SA_W6B) SA_BIAS_COL(sums + g * 32u, bb, b0, b1, b2, b3, b0, b1, b2, b3) }
    }
#undef SA_W6B
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0u) Norm[sg] = mx;
    barrier(CLK_LOCAL_MEM_FENCE);
    SA_UNNORM()
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  __global const uint* xrow = A_i8 + row * (ulong)(K >> 2);
#define SA_LOAD4(KB)                                                                               \
  {                                                                                                \
    const uint4 _v = row_ok ? intel_sub_group_block_read4(xrow + (KB) * 8u) : (uint4)(0u);         \
    __local uint* _d = Buf + (((KB) >> 2) & 1u) * 1024u + sg * 8u;                                 \
    intel_sub_group_block_write(_d, _v.x);                                                         \
    intel_sub_group_block_write(_d + 256, _v.y);                                                   \
    intel_sub_group_block_write(_d + 512, _v.z);                                                   \
    intel_sub_group_block_write(_d + 768, _v.w);                                                   \
  }
  SA_LOAD4(0u)
  barrier(CLK_LOCAL_MEM_FENCE);
  __attribute__((opencl_unroll_hint(1)))
  for (uint kb0 = 0u; kb0 < kbs; kb0 += 4u) {
    if (kb0 + 4u < kbs) SA_LOAD4(kb0 + 4u)
    if (col_ok) {
      __attribute__((opencl_unroll_hint(1)))
      for (uint s = 0u; s < 4u; ++s) {
        const uint kb = kb0 + s;
        __local const uint* act = Buf + (((kb0 >> 2) & 1u) * 4u + s) * 256u;
        const int8 wa = unpack_w6_xe_k32(intel_sub_group_block_read4(pa + kb * 48u),
                                         intel_sub_group_block_read2(pa + kb * 48u + 32u));
        const int8 wb = unpack_w6_xe_k32(intel_sub_group_block_read4(pb + kb * 48u),
                                         intel_sub_group_block_read2(pb + kb * 48u + 32u));
        const float fa = decode_w6_scale(intel_sub_group_block_read_us(sa + kb * 8u), has_zp);
        const float fb = decode_w6_scale(intel_sub_group_block_read_us(sb + kb * 8u), has_zp);
        SA_DSTEP(act, wa, fa, wb, fb, a0, b0)
        if (m_cnt > 8u) SA_DSTEP(act + 64, wa, fa, wb, fb, a1, b1)
        if (m_cnt > 16u) SA_DSTEP(act + 128, wa, fa, wb, fb, a2, b2)
        if (m_cnt > 24u) SA_DSTEP(act + 192, wa, fa, wb, fb, a3, b3)
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
#undef SA_LOAD4
  // One register per 8 rows instead of 32 scalar loads next to 64 live accumulators.
  if (sg < 4u) {
    const uint r = m0 + sg * 8u + lane;
    Norm[sg * 8u + lane] = (r < M) ? A_step[r] * alpha : 0.0f;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (!col_ok) return;
  SA_UNNORM()
  __global uint* o = (__global uint*)C + (ulong)m0 * (ulong)N + nb * 8u;
#define SA_OUT1(R0, CA, CB, J)                                                                     \
  if (m_cnt > (R0) + J##u) {                                                                       \
    intel_sub_group_block_write2(o, as_uint2((float2)((CA).s##J, (CB).s##J)));                     \
    o += N;                                                                                        \
  }
#define SA_OUT(R0, CA, CB)                                                                         \
  SA_OUT1(R0, CA, CB, 0) SA_OUT1(R0, CA, CB, 1) SA_OUT1(R0, CA, CB, 2) SA_OUT1(R0, CA, CB, 3)      \
  SA_OUT1(R0, CA, CB, 4) SA_OUT1(R0, CA, CB, 5) SA_OUT1(R0, CA, CB, 6) SA_OUT1(R0, CA, CB, 7)
  SA_OUT(0u, a0, b0)
  if (m_cnt > 8u) { SA_OUT(8u, a1, b1) }
  if (m_cnt > 16u) { SA_OUT(16u, a2, b2) }
  if (m_cnt > 24u) { SA_OUT(24u, a3, b3) }
#undef SA_OUT
#undef SA_OUT1
}
#undef Norm

// ---- dense FP16_XE (128-GRF SLM-A directly from FP32 activations) ----
// C[M][N] = alpha * (half(A_f32) @ B_vnni2^T). One WG of 16 SIMD8 SGs computes 32 rows x 256 cols
// (covering an entire 256-expert MoE router in 1 WG per 32 rows without a separate prep_a_f16 pass).
// K % 64 == 0, N % 16 == 0, 8 KiB double-buffered SLM, bit-identical DPAS order to gemm_fp16_xe_xmx.
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_fp16_xe_slm_a(__global const uint* restrict B_vnni2,
                                 __global const float* restrict A_f32,
                                 __global float* restrict C,
                                 uint M, uint N, uint K, float alpha) {
  __local uint As[2][4][4][64];  // [ping/pong][4 K16-blocks][4 row-blocks][8 rows x 8 half2]
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint m0 = get_group_id(0) * 32u;
  const uint m_cnt = min(32u, M - m0);
  const uint K16 = K >> 4, nbs = N >> 3;
  const uint nb0 = (get_group_id(1) * 16u + sg) * 2u;
  const bool col_ok = nb0 < nbs;
  const uint nb = col_ok ? nb0 : 0u;
  __global const uint* bp0 = B_vnni2 + (ulong)nb * (ulong)K16 * 64ul;
  __global const uint* bp1 = bp0 + (ulong)K16 * 64ul;

  const uint r0 = sg, r1 = sg + 16u;
  const bool ok0 = r0 < m_cnt, ok1 = r1 < m_cnt;
  __global const float* src0 = A_f32 + (ulong)(m0 + (ok0 ? r0 : 0u)) * (ulong)K;
  __global const float* src1 = A_f32 + (ulong)(m0 + (ok1 ? r1 : 0u)) * (ulong)K;
  const uint rb0 = r0 >> 3, rr0 = r0 & 7u;
  const uint rb1 = r1 >> 3, rr1 = r1 & 7u;

#define SA_FP16_LOAD4(KB0, BUF)                                                                    \
  {                                                                                                \
    const uint _kbase = (KB0) * 16u;                                                               \
    __attribute__((opencl_unroll_hint(4)))                                                         \
    for (uint _s = 0u; _s < 4u; ++_s) {                                                            \
      const uint _off = _kbase + _s * 16u;                                                         \
      const float2 _v0 = ok0 ? vload2(lane, src0 + _off) : (float2)(0.0f);                         \
      const float2 _v1 = ok1 ? vload2(lane, src1 + _off) : (float2)(0.0f);                         \
      As[(BUF)][_s][rb0][rr0 * 8u + lane] = as_uint((half2)((half)_v0.x, (half)_v0.y));            \
      As[(BUF)][_s][rb1][rr1 * 8u + lane] = as_uint((half2)((half)_v1.x, (half)_v1.y));            \
    }                                                                                              \
  }

  float8 a0 = (float8)(0.0f), a1 = (float8)(0.0f), a2 = (float8)(0.0f), a3 = (float8)(0.0f);
  float8 b0 = (float8)(0.0f), b1 = (float8)(0.0f), b2 = (float8)(0.0f), b3 = (float8)(0.0f);

  SA_FP16_LOAD4(0u, 0u)
  barrier(CLK_LOCAL_MEM_FENCE);

  __attribute__((opencl_unroll_hint(1)))
  for (uint kb0 = 0u; kb0 < K16; kb0 += 4u) {
    const uint buf = (kb0 >> 2) & 1u;
    if (kb0 + 4u < K16) SA_FP16_LOAD4(kb0 + 4u, buf ^ 1u)
    if (col_ok) {
      __attribute__((opencl_unroll_hint(1)))
      for (uint s = 0u; s < 4u; ++s) {
        const ulong boff = (ulong)(kb0 + s) * 64ul;
        const int8 wb0 = as_int8(intel_sub_group_block_read8(bp0 + boff));
        const int8 wb1 = as_int8(intel_sub_group_block_read8(bp1 + boff));
#define SA_FP16_STEP(RB, CA, CB)                                                                   \
  {                                                                                                \
    const int8 _a = as_int8(intel_sub_group_block_read8(&As[buf][s][(RB)][0]));                    \
    CA = intel_sub_group_f16_f16_matrix_mad_k16(_a, wb0, CA);                                      \
    CB = intel_sub_group_f16_f16_matrix_mad_k16(_a, wb1, CB);                                      \
  }
        SA_FP16_STEP(0u, a0, b0)
        if (m_cnt > 8u) SA_FP16_STEP(1u, a1, b1)
        if (m_cnt > 16u) SA_FP16_STEP(2u, a2, b2)
        if (m_cnt > 24u) SA_FP16_STEP(3u, a3, b3)
#undef SA_FP16_STEP
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
#undef SA_FP16_LOAD4

  if (!col_ok) return;
  __global uint* o = (__global uint*)C + (ulong)m0 * (ulong)N + nb * 8u;
#define SA_FP16_OUT1(R0, CA, CB, J)                                                                \
  if (m_cnt > (R0) + J##u) {                                                                       \
    intel_sub_group_block_write2(o, as_uint2((float2)((CA).s##J * alpha, (CB).s##J * alpha)));     \
    o += N;                                                                                        \
  }
#define SA_FP16_OUT(R0, CA, CB)                                                                    \
  SA_FP16_OUT1(R0, CA, CB, 0) SA_FP16_OUT1(R0, CA, CB, 1)                                          \
  SA_FP16_OUT1(R0, CA, CB, 2) SA_FP16_OUT1(R0, CA, CB, 3)                                          \
  SA_FP16_OUT1(R0, CA, CB, 4) SA_FP16_OUT1(R0, CA, CB, 5)                                          \
  SA_FP16_OUT1(R0, CA, CB, 6) SA_FP16_OUT1(R0, CA, CB, 7)
  SA_FP16_OUT(0u, a0, b0)
  if (m_cnt > 8u) { SA_FP16_OUT(8u, a1, b1) }
  if (m_cnt > 16u) { SA_FP16_OUT(16u, a2, b2) }
  if (m_cnt > 24u) { SA_FP16_OUT(24u, a3, b3) }
#undef SA_FP16_OUT
#undef SA_FP16_OUT1
}
