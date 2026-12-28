// v2.0 T06: routed-expert MoE for M = 2..16 rows on SG=8 XMX `dpas`, reading today's W4_XE(g32) bytes.
//   gate/up: W4_XE(g32) symmetric, K=2048 -> N=512.   down: W4_XE(g32) with zero-offset plane, K=512 -> N=2048.
//
// Activations are 16-bit fixed point, value = q * (256 * hi + lo) with signed bytes hi, lo:
//   x : one step size q per row (token);   h : one step size per 64 values.
//   q = max|v| / 32512, so nothing ever clips. All-zero input gives exact zeros.
//   A NaN or Inf anywhere in a row/64-group makes q NaN, so it reaches the output instead of vanishing.
// Weights: a nibble n placed in the top half of a byte with its sign bit flipped is 16 * (n - 8), exact.
// So W4 weights and all sums up to the per-32-weight int32 are exact; the only rounding is the 16-bit
// activation step and the FP32 accumulation.
//
// Scheduling rule: all loads of a 64-weight block are issued before its first `dpas`.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#ifdef __OPENCL_C_VERSION__
#define MW_DEF(V)
#else
#define MW_DEF(V) = (V)
#endif

#define MW_D 2048u         // hidden size
#define MW_X_G64 32u       // 64-value groups in an x row
#define MW_H_G64 8u        // 64-value groups in an h row
#define MW_A_G64 128u      // activation bytes per row per 64-group (hi and lo byte rows)
#define MW_P1_B 524288ul   // nibble plane bytes per expert matrix (512 x 2048 / 2)
#define MW_P2_DN_B 65536ul // down scale plane bytes per expert
#define MW_QMAX 32512.0f
#define MW_ABS_INF 0x7F800000u
#define MW_TINY 1.0e-30f  // only avoids 0/0; 32512 / 1e-30 still fits FP32

#define MW_S16(HI, LO) (((HI) << 8) + (LO))
#define MW_MAD intel_sub_group_i8_i8_matrix_mad_k32
#define MW_NIB(W) as_int((((W) << 4) & 0xF0F0F0F0u) ^ 0x80808080u), as_int(((W) & 0xF0F0F0F0u) ^ 0x80808080u)
#define MW_NIB8(A, B, C, D) (int8)(MW_NIB(A), MW_NIB(B), MW_NIB(C), MW_NIB(D))

// BM = activation rows per pass (tokens sharing the expert). _i<J> = {hi0, lo0, hi1, lo1} byte rows of token J.
#define MW_ACC_1 int2 _c = (int2)(0);
#define MW_ACC_2 int4 _c = (int4)(0);
#define MW_ACC_4 int8 _c = (int8)(0);
#define MW_B32_0(V) (V).lo  // byte rows of the first / second 32 weights of the 64-group
#define MW_B32_1(V) (V).hi
#define MW_DP_1(HALF, B) _c = MW_MAD(HALF(_i0), (B), _c);
#define MW_DP_2(HALF, B) _c = MW_MAD((int4)(HALF(_i0), HALF(_i1)), (B), _c);
#define MW_DP_4(HALF, B) _c = MW_MAD((int8)(HALF(_i0), HALF(_i1), HALF(_i2), HALF(_i3)), (B), _c);
#define MW_FINJ(Y, J, HI, LO, G, SC, B32) \
  Y.s##J = fma(MW_Q(J, G), fma((SC) * 0.0625f, (float)MW_S16(HI, LO), MW_BIAS(J, B32)), Y.s##J);
#define MW_FIN_1(Y, G, SC, B32) MW_FINJ(Y, 0, _c.s0, _c.s1, G, SC, B32)
#define MW_FIN_2(Y, G, SC, B32) MW_FIN_1(Y, G, SC, B32) MW_FINJ(Y, 1, _c.s2, _c.s3, G, SC, B32)
#define MW_FIN_4(Y, G, SC, B32)                                                       \
  MW_FIN_2(Y, G, SC, B32) MW_FINJ(Y, 2, _c.s4, _c.s5, G, SC, B32)                     \
  MW_FINJ(Y, 3, _c.s6, _c.s7, G, SC, B32)
#define MW_LDA(J, O) const int4 _i##J = as_int4(intel_sub_group_block_read4((__global const uint*)(a##J + (O))));
#define MW_LDA_1(O) MW_LDA(0, O)
#define MW_LDA_2(O) MW_LDA(0, O) MW_LDA(1, O)
#define MW_LDA_4(O) MW_LDA(0, O) MW_LDA(1, O) MW_LDA(2, O) MW_LDA(3, O)
#define MW_CALC64(BM, G, B0, B1, Y)                                                              \
  { MW_ACC_##BM const int8 _b = MW_NIB8(_w.s0, _w.s1, _w.s2, _w.s3); MW_DP_##BM(MW_B32_0, _b)          \
    const float _zo = _zd.x; (void)_zo; MW_FIN_##BM(Y, G, _sc.x, B0) }                                      \
  { MW_ACC_##BM const int8 _b = MW_NIB8(_w.s4, _w.s5, _w.s6, _w.s7); MW_DP_##BM(MW_B32_1, _b)          \
    const float _zo = _zd.y; (void)_zo; MW_FIN_##BM(Y, G, _sc.y, B1) }

// One K-slice (every second 64-group) of 8 gate or up rows.
#define MW_SLICE_GU(BM, P, Y)                                                                    \
  {                                                                                              \
    __global const uint* _p1 = (__global const uint*)(P) + nb * (64u * 32u);                     \
    __global const ushort* _p2 = (__global const ushort*)((P) + MW_P1_B) + nb * (64u * 8u);      \
    __attribute__((opencl_unroll_hint(1)))                                                       \
    for (uint _k = ks; _k < MW_X_G64; _k += 2u) {                                                \
      const uint8 _w = intel_sub_group_block_read8(_p1 + _k * 64u);                              \
      const ushort2 _s2 = intel_sub_group_block_read_us2(_p2 + _k * 16u);                        \
      MW_LDA_##BM(_k * MW_A_G64)                                                                 \
      ushort2 _s2_bits = _s2;                                                                    \
      if (gu_zp_mode == 2u) {                                                                    \
        _s2_bits.x = (ushort)((_s2.x & 0x0FFFu) << 3);                                           \
        _s2_bits.y = (ushort)((_s2.y & 0x0FFFu) << 3);                                           \
      }                                                                                          \
      const float2 _sc = convert_float2(as_half2(_s2_bits));                                     \
      const float2 _zd = (gu_zp_mode == 2u)                                                      \
                             ? (float2)((8.0f - (float)(_s2.x >> 12)) * _sc.x,                   \
                                        (8.0f - (float)(_s2.y >> 12)) * _sc.y)                   \
                             : (float2)(0.0f);                                                   \
      MW_CALC64(BM, 0, 0u, 1u, Y)                                                                \
    }                                                                                            \
  }
#define MW_DN64(BM, G, B0, B1, Y)                                                                \
  {                                                                                              \
    const uint8 _w = intel_sub_group_block_read8(_p1 + G * 64u);                                 \
    const ushort2 _s2 = intel_sub_group_block_read_us2(_p2 + G * 16u);                           \
    MW_LDA_##BM(G * MW_A_G64)                                                                    \
    ushort2 _s2_bits = _s2;                                                                      \
    if (dn_zp_mode == 2u) {                                                                      \
      _s2_bits.x = (ushort)((_s2.x & 0x0FFFu) << 3);                                             \
      _s2_bits.y = (ushort)((_s2.y & 0x0FFFu) << 3);                                             \
    }                                                                                            \
    const float2 _sc = convert_float2(as_half2(_s2_bits));                                       \
    float2 _zd = (float2)(0.0f);                                                                 \
    if (dn_zp_mode == 2u) {                                                                      \
      _zd = (float2)((8.0f - (float)(_s2.x >> 12)) * _sc.x,                                      \
                     (8.0f - (float)(_s2.y >> 12)) * _sc.y);                                     \
    } else if (dn_zp_mode != 0u) {                                                               \
      const ushort2 _z2 = intel_sub_group_block_read_us2(_p3 + G * 16u);                         \
      _zd = 8.0f * _sc - convert_float2(as_half2(_z2));                                          \
    }                                                                                            \
    MW_CALC64(BM, G, B0, B1, Y)                                                                  \
  }

// Stores 16-bit value A16 of position k = I*8 + lane in its 64-group: 32-block I>>2, dword
// 2*(I&3) + (lane&1), byte lane>>1; hi bytes first, lo bytes 32 B later.
#define MW_PUT(DST, I, A16)                                                                          \
  {                                                                                                  \
    const int _lo = ((A16) << 24) >> 24;                                                             \
    __global uchar* _d = (DST) + ((I) >> 2) * 64u + 4u * (2u * ((I) & 3u) + (lane & 1u)) + (lane >> 1); \
    _d[0] = (uchar)(((A16) - _lo) >> 8);                                                             \
    _d[32] = (uchar)_lo;                                                                             \
  }

// x[M][2048] -> 16-bit fixed point. One WG (32 SGs) per row.
__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void moe_w4_dpas_prep_x(__global const float* restrict X, __global uchar* restrict Xa,
                                 __global float* restrict Xq,
                                 __global int* restrict Xs MW_DEF(0)) {
  const uint lane = get_sub_group_local_id(), g = get_sub_group_id(), r = get_group_id(1);
  const uint8 b = intel_sub_group_block_read8((__global const uint*)(X + r * MW_D + g * 64u));
  // |x| as integer bits: ordered like the values, with Inf and NaN above every finite number.
  const uint8 ab = b & (uint8)(0x7FFFFFFFu);
  const uint4 m4 = max(ab.lo, ab.hi);
  const uint mb = work_group_reduce_max(max(max(m4.x, m4.y), max(m4.z, m4.w)));
  const float mx = fmax(as_float(mb), MW_TINY);
  const int8 a = convert_int8_rte(as_float8(b) * (mb >= MW_ABS_INF ? 0.0f : MW_QMAX / mx));
  __global uchar* dst = Xa + (r * MW_X_G64 + g) * MW_A_G64;
  MW_PUT(dst, 0u, a.s0) MW_PUT(dst, 1u, a.s1) MW_PUT(dst, 2u, a.s2) MW_PUT(dst, 3u, a.s3)
  MW_PUT(dst, 4u, a.s4) MW_PUT(dst, 5u, a.s5) MW_PUT(dst, 6u, a.s6) MW_PUT(dst, 7u, a.s7)
  if (Xs != 0) {
    const int s0 = sub_group_reduce_add(a.s0 + a.s1 + a.s2 + a.s3);
    const int s1 = sub_group_reduce_add(a.s4 + a.s5 + a.s6 + a.s7);
    if (lane == 0u) {
      Xs[r * 64u + g * 2u + 0u] = s0;
      Xs[r * 64u + g * 2u + 1u] = s1;
    }
  }
  if (get_local_id(0) == 0u) Xq[r] = mb >= MW_ABS_INF ? NAN : mx / MW_QMAX;
}

#define MW_A_PTRS(BASE, ROWW, R0, R1, R2, R3)                                                        \
  __global const uchar *a0 = (BASE) + (R0) * (ROWW) * MW_A_G64, *a1 = (BASE) + (R1) * (ROWW) * MW_A_G64, \
                       *a2 = (BASE) + (R2) * (ROWW) * MW_A_G64, *a3 = (BASE) + (R3) * (ROWW) * MW_A_G64;
#define MW_TOK(J) (((J) < cnt) ? tok_ids[p0 + jb + (J)] : tok_ids[p0 + jb])

// h = silu(gate) * up for every (expert, token) pair, stored as 16-bit fixed point for the down stage.
// WG = 16 SGs = 8 row blocks (64 output rows = one down 64-group) x 2 K-slices; 8 WGs per expert.
#define MW_Q(J, G) 1.0f
#define MW_BIAS(J, B32) \
  ((gu_zp_mode == 2u && Xs != 0) ? (_zo * (float)Xs[r##J * 64u + _k * 2u + (B32)]) : 0.0f)
__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void moe_w4_dpas_gate_up(__global const uchar* restrict Wg, __global const uchar* restrict Wu,
                                  ulong stride_g, ulong stride_u, __global const uint* restrict uniq,
                                  __global const uint* restrict poff, __global const uint* restrict pcnt,
                                  __global const uint* restrict tok_ids, __global const uint* restrict nuniq,
                                  __global const uchar* restrict Xa, __global const float* restrict Xq,
                                  __global uchar* restrict Ha, __global float* restrict Hq,
                                  __global int* restrict Hs,
                                  __global const int* restrict Xs MW_DEF(0),
                                  uint gu_zp_mode MW_DEF(0u)) {
  __local float red[16 * 64];
  __local uint lmx[32];
  __local int lsum[32];
  const uint u = get_group_id(1);
  if (u >= nuniq[0]) return;
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint nbl = sg >> 1, ks = sg & 1u, gx = get_group_id(0), nb = gx * 8u + nbl;
  const uint e = uniq[u], p0 = poff[u], total = pcnt[u];
  for (uint jb = 0u; jb < total; jb += 4u) {
    const uint cnt = min(4u, total - jb);
    float4 yg = (float4)(0.0f), yu = (float4)(0.0f);
    const uint r0 = MW_TOK(0u), r1 = MW_TOK(1u), r2 = MW_TOK(2u), r3 = MW_TOK(3u);
    {
      MW_A_PTRS(Xa, MW_X_G64, r0, r1, r2, r3)
      // One loop body for both matrices: writing gate and up out separately spills registers.
      __attribute__((opencl_unroll_hint(1)))
      for (uint mat = 0u; mat < 2u; ++mat) {
        __global const uchar* W = mat ? Wu + (ulong)e * stride_u : Wg + (ulong)e * stride_g;
        float4 y = (float4)(0.0f);
        if (cnt == 1u) { MW_SLICE_GU(1, W, y) }
        else if (cnt == 2u) { MW_SLICE_GU(2, W, y) }
        else { MW_SLICE_GU(4, W, y) }
        if (mat) yu = y; else yg = y;
      }
    }
    const float4 xq = (float4)(Xq[r0], Xq[r1], Xq[r2], Xq[r3]);
    yg = yg * xq;
    yu = yu * xq;
    intel_sub_group_block_write8((__local uint*)(red + sg * 64u), as_uint8((float8)(yg, yu)));
    barrier(CLK_LOCAL_MEM_FENCE);
    float4 h = (float4)(0.0f);
    if (ks == 0u) {
      const float8 o = as_float8(intel_sub_group_block_read8((__local const uint*)(red + (sg + 1u) * 64u)));
      const float4 g2 = yg + o.lo, u2 = yu + o.hi;
      h = g2 * (1.0f / (1.0f + exp(-g2))) * u2;
#define MW_MXJ(J)                                                                          \
  {                                                                                        \
    const uint _v = sub_group_reduce_max(as_uint(h.s##J) & 0x7FFFFFFFu);                   \
    if (lane == 0u) lmx[nbl * 4u + J] = _v;                                                \
  }
      MW_MXJ(0)
      if (cnt > 1u) MW_MXJ(1)
      if (cnt > 2u) { MW_MXJ(2) MW_MXJ(3) }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (ks == 0u) {
      __global uchar* dst0 = Ha + ((p0 + jb) * MW_H_G64 + gx) * MW_A_G64;
#define MW_QJ(J)                                                                           \
  {                                                                                        \
    uint _mb = 0u;                                                                         \
    for (uint b = 0u; b < 8u; ++b) _mb = max(_mb, lmx[b * 4u + J]);                        \
    const float _m = fmax(as_float(_mb), MW_TINY);                                         \
    const int _a = convert_int_rte(h.s##J * (_mb >= MW_ABS_INF ? 0.0f : MW_QMAX / _m));    \
    MW_PUT(dst0 + J * MW_H_G64 * MW_A_G64, nbl, _a)                                        \
    if (nbl == 0u && lane == 0u)                                                           \
      Hq[(p0 + jb + J) * MW_H_G64 + gx] = _mb >= MW_ABS_INF ? NAN : _m / MW_QMAX;          \
    const int _s = sub_group_reduce_add(_a);                                               \
    if (lane == 0u) lsum[nbl * 4u + J] = _s;                                               \
  }
      MW_QJ(0)
      if (cnt > 1u) MW_QJ(1)
      if (cnt > 2u) MW_QJ(2)
      if (cnt > 3u) MW_QJ(3)
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    {  // the down zero-offset needs sum(a) per 32 activations
      const uint j = get_local_id(0) >> 1, half_i = get_local_id(0) & 1u;
      if (j < cnt) {
        int s = 0;
        for (uint b = 0u; b < 4u; ++b) s += lsum[(half_i * 4u + b) * 4u + j];
        Hs[(p0 + jb + j) * 16u + gx * 2u + half_i] = s;
      }
    }
    if (jb + 4u < total) barrier(CLK_LOCAL_MEM_FENCE);
  }
}
#undef MW_Q
#undef MW_BIAS

// Per 64-group activation step (8 per row) and sum(a) per 32 (16 per row), fetched once per token.
#define MW_Q(J, G) sub_group_broadcast(_q##J, G)
#define MW_BIAS(J, B32) (_zo * (float)sub_group_broadcast((B32) < 8u ? _n##J.s0 : _n##J.s1, (B32) & 7u))
#define MW_META(J)                                                                                      \
  const float _q##J = as_float(intel_sub_group_block_read((__global const uint*)(Hq + r##J * MW_H_G64))); \
  const int2 _n##J = as_int2(intel_sub_group_block_read2((__global const uint*)(Hs + r##J * 16u)));
#define MW_META_1 MW_META(0)
#define MW_META_2 MW_META(0) MW_META(1)
#define MW_META_4 MW_META(0) MW_META(1) MW_META(2) MW_META(3)
#define MW_ROW_DN(BM, P, Y)                                                                             \
  {                                                                                                     \
    MW_META_##BM                                                                                        \
    __global const uint* _p1 = (__global const uint*)(P) + nb * (16u * 32u);                            \
    __global const ushort* _p2 = (__global const ushort*)((P) + MW_P1_B) + nb * (16u * 8u);             \
    __global const ushort* _p3 = (__global const ushort*)((P) + MW_P1_B + MW_P2_DN_B) + nb * (16u * 8u); \
    MW_DN64(BM, 0u, 0u, 1u, Y) MW_DN64(BM, 1u, 2u, 3u, Y) MW_DN64(BM, 2u, 4u, 5u, Y)                    \
    MW_DN64(BM, 3u, 6u, 7u, Y) MW_DN64(BM, 4u, 8u, 9u, Y) MW_DN64(BM, 5u, 10u, 11u, Y)                  \
    MW_DN64(BM, 6u, 12u, 13u, Y) MW_DN64(BM, 7u, 14u, 15u, Y)                                           \
  }

// One SG per (expert, 8 output rows); writes per-pair rows for `mtp_expert_union_reduce_kernel`.
__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void moe_w4_dpas_down_asym(__global const uchar* restrict Wd, ulong stride_d,
                                    __global const uint* restrict uniq, __global const uint* restrict poff,
                                    __global const uint* restrict pcnt, __global const uint* restrict nuniq,
                                    __global const uchar* restrict Ha, __global const float* restrict Hq,
                                    __global const int* restrict Hs, __global float* restrict exp_out,
                                    uint dn_zp_mode MW_DEF(1u)) {
  const uint u = get_group_id(1);
  if (u >= nuniq[0]) return;
  const uint nb = get_group_id(0) * 8u + get_sub_group_id();
  const uint p0 = poff[u], total = pcnt[u];
  __global const uchar* W = Wd + (ulong)uniq[u] * stride_d;
  for (uint jb = 0u; jb < total; jb += 4u) {
    const uint cnt = min(4u, total - jb);
    float4 y = (float4)(0.0f);
    const uint r0 = p0 + jb, r1 = r0 + min(1u, cnt - 1u), r2 = r0 + min(2u, cnt - 1u), r3 = r0 + min(3u, cnt - 1u);
    {
      MW_A_PTRS(Ha, MW_H_G64, r0, r1, r2, r3)
      if (cnt == 1u) { MW_ROW_DN(1, W, y) }
      else if (cnt == 2u) { MW_ROW_DN(2, W, y) }
      else { MW_ROW_DN(4, W, y) }
    }
    __global uint* o = (__global uint*)(exp_out + r0 * MW_D + nb * 8u);
#define MW_WJ(J) if (cnt > J##u) intel_sub_group_block_write(o + J##u * MW_D, as_uint(y.s##J));
    MW_WJ(0) MW_WJ(1) MW_WJ(2) MW_WJ(3)
  }
}
