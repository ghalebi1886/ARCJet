#pragma OPENCL EXTENSION cl_khr_fp16 : enable

// Prefill attention on the Q8g32 KV cache with XMX, for GQA groups of 8 query heads and head_dim 256.
// Same result as `qsa_flash_prefill_gqa_compact_q8g32_kernel` (exact running softmax over the visible or
// selected positions), other route: the 8 query heads that share one KV head are the 8 rows of a `dpas`,
// so one unpacked key or value serves all of them. No batching across tokens, hence no block union and
// no masking when every token has its own selection.
//
// One work-group of 32 sub-groups per (token, KV head), in chunks of 256 positions:
//   1. sub-group s scores positions 8s..8s+7 for all heads (S = Q K^T);
//   2. sub-group (head, quarter) turns 64 scores into weights relative to the new running maximum;
//   3. sub-group (dim group of 32, quarter) adds P V for its 64 positions.
// The four quarters are added at the end. 13.3 KiB SLM, so that four groups fit a Xe-core.
//
// FP16 is only the format of the matrix unit, not the precision of the sums: a factor that is not exact in
// FP16 goes in as two terms (rounded value and rest), and the factors are scaled so that neither end of the
// FP16 range matters. Weights (<= 1) times 2^14; value scales times a power of two that brings the largest of
// 16 positions to [0.5, 1), at most 2 for scales up to 512 (FP16 offsets allow no larger ones); the codes take
// the inverse power (exact: 2^-14 .. 255 * 2^8). Offsets are brought to [0.5, 1) the same way. So |factor|
// <= 2^15, and a weight has to fall below 4e-9 before its rounded value turns subnormal.

#ifndef QX_CPU_EMULATION
#define QX_LANE(V, P, J) sub_group_broadcast((V), (J))  // P: the same data in memory (CPU emulation)
#endif
#define QX_CHUNK 256u
#define QX_NONE (-3.402823466e+38f)
#define QX_ROW 288ul  // one head of one position: 256 codes, then 8 half2 (scale, offset)
#define QX_WSCALE 16384.0f
#define QX_ALL8(M) (int8)(M(0), M(1), M(2), M(3), M(4), M(5), M(6), M(7))
#define QX_EACH8(M) M(0) M(1) M(2) M(3) M(4) M(5) M(6) M(7)

// Codes 0, 1 and 2, 3 of a word as half2.
inline int qx_h01(uint w) {
  const half4 h = convert_half4(as_uchar4(w));
  return as_int((half2)(h.x, h.y));
}
inline int qx_h23(uint w) {
  const half4 h = convert_half4(as_uchar4(w));
  return as_int((half2)(h.z, h.w));
}
#define QX_VNNI16(W0, W1, W2, W3) \
  (int8)(qx_h01(W0), qx_h23(W0), qx_h01(W1), qx_h23(W1), qx_h01(W2), qx_h23(W2), qx_h01(W3), qx_h23(W3))

// Position of a step: all visible ones in order, or the selected blocks of 4 followed by the open tail.
// QX_INVALID marks steps past the end and selections that are not complete blocks yet.
#define QX_INVALID 0xFFFFFFFFu
inline uint qx_position(uint step, uint total, uint blk_toks, uint tail_start, uint n_pool,
                        __global const uint* sel) {
  if (step >= total) return QX_INVALID;
  if (sel == 0) return step;
  if (step >= blk_toks) return tail_start + (step - blk_toks);
  const uint b = sel[step >> 2];
  return b < n_pool ? b * 4u + (step & 3u) : QX_INVALID;
}

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void qsa_prefill_gqa8_xmx_q8g32_kernel(__global const float* restrict q,
                                                __global const float* restrict gate,
                                                __global const uchar* restrict k_cache,
                                                __global const uchar* restrict v_cache,
                                                __global const uint* restrict selected_blocks,
                                                __global const uint* restrict selected_counts,
                                                __global float* restrict pregate_out,
                                                __global float* restrict gated_out,
                                                uint pos0, uint T, uint num_kv_heads,
                                                uint max_blocks, uint use_compact) {
  __local uint Q[16][8][8];     // [16 dims][head][8 half2]
  __local float Qsum[8][8];     // [dim group][head]
  __local float Sc[8][256];     // [head][position]: scores, then weights
  __local float Mx[8][32];      // [head][sub-group]
  __local float Al[8];
  const uint wg = get_group_id(0);
  const uint t = wg % T, h_kv = wg / T;
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint g8 = sg & 7u, quarter = sg >> 3;
  const uint visible = pos0 + t + 1u, n_pool = visible >> 2;
  __global const uint* sel = use_compact ? selected_blocks + (ulong)t * (ulong)max_blocks : 0;
  const uint blk_toks = use_compact ? min(selected_counts[t], min(n_pool, max_blocks)) * 4u : 0u;
  const uint tail_start = n_pool * 4u;
  const uint total = use_compact ? blk_toks + (visible - tail_start) : visible;
  const ulong pos_bytes = (ulong)num_kv_heads * QX_ROW;
  const ulong head_row = ((ulong)t * (ulong)num_kv_heads + (ulong)h_kv) * 2048ul;
  __global const uchar* kb = k_cache + (ulong)h_kv * QX_ROW;
  __global const uchar* vb = v_cache + (ulong)h_kv * QX_ROW;

  __attribute__((opencl_unroll_hint(1)))
  for (uint j = 0u; j < 2u; ++j) {
    const uint r = sg * 2u + j, grp = r >> 3, h = r & 7u;
    __global const float* src = q + head_row + h * 256u + grp * 32u;
    const float2 x0 = vload2(lane, src), x1 = vload2(lane, src + 16);
    intel_sub_group_block_write(&Q[grp * 2u][h][0], as_uint(convert_half2(x0)));
    intel_sub_group_block_write(&Q[grp * 2u + 1u][h][0], as_uint(convert_half2(x1)));
    const float s = sub_group_reduce_add(x0.x + x0.y + x1.x + x1.y);
    if (lane == 0u) Qsum[grp][h] = s;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  float m_val = QX_NONE, l_val = 0.0f;
  float8 a0 = (float8)(0.0f), a1 = (float8)(0.0f), a2 = (float8)(0.0f), a3 = (float8)(0.0f);
  float ab = 0.0f;  // offset part: equal for all dims of the group, so one lane per head

  __attribute__((opencl_unroll_hint(1)))
  for (uint c0 = 0u; c0 < total; c0 += QX_CHUNK) {
    // 1. scores
    {
      const uint p = qx_position(c0 + sg * 8u + lane, total, blk_toks, tail_start, n_pool, sel);
      const bool ok = p != QX_INVALID;
      __global const uint* kp = (__global const uint*)(kb + (ulong)(ok ? p : 0u) * pos_bytes);
      float8 s = (float8)(0.0f);
      __attribute__((opencl_unroll_hint(1)))
      for (uint g = 0u; g < 8u; ++g) {
        const uint8 w = vload8(g, kp);
        int8 d_b = QX_VNNI16(w.s0, w.s1, w.s2, w.s3);
        float8 d = intel_sub_group_f16_f16_matrix_mad_k16(
            as_int8(intel_sub_group_block_read8(&Q[g * 2u][0][0])), d_b, (float8)(0.0f));
        d_b = QX_VNNI16(w.s4, w.s5, w.s6, w.s7);
        d = intel_sub_group_f16_f16_matrix_mad_k16(
            as_int8(intel_sub_group_block_read8(&Q[g * 2u + 1u][0][0])), d_b, d);
        const float2 sm = convert_float2(as_half2(kp[64u + g]));
        const float qs = as_float(intel_sub_group_block_read((__local const uint*)&Qsum[g][0]));
#define QX_ADD(J) s.s##J = fma(sm.x, d.s##J, fma(sm.y, QX_LANE(qs, &Qsum[g][0], J##u), s.s##J));
        QX_EACH8(QX_ADD)
#undef QX_ADD
      }
#define QX_PUT(J)                                                                                   \
  {                                                                                                 \
    const float v = ok ? s.s##J * 0.0625f : QX_NONE; /* 1 / sqrt(256) */                            \
    intel_sub_group_block_write((__local uint*)&Sc[J][sg * 8u], as_uint(v));                        \
    const float mv = sub_group_reduce_max(v);                                                       \
    if (lane == 0u) Mx[J][sg] = mv;                                                                 \
  }
      QX_EACH8(QX_PUT)
#undef QX_PUT
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 2. weights of 64 positions of one head
    {
      const float4 m4 = as_float4(intel_sub_group_block_read4((__local const uint*)&Mx[g8][0]));
      const float m_new = fmax(m_val, sub_group_reduce_max(fmax(fmax(m4.x, m4.y), fmax(m4.z, m4.w))));
      if (quarter == 0u && lane == 0u) Al[g8] = (m_val > QX_NONE) ? exp(m_val - m_new) : 0.0f;
      l_val = (m_val > QX_NONE) ? l_val * exp(m_val - m_new) : 0.0f;
      m_val = m_new;
      __local uint* row = (__local uint*)&Sc[g8][quarter * 64u];
      const float8 x = as_float8(intel_sub_group_block_read8(row));
#define QX_EXP(V) (((V) > QX_NONE) ? exp((V) - m_new) : 0.0f)
      const float4 e0 = (float4)(QX_EXP(x.s0), QX_EXP(x.s2), QX_EXP(x.s4), QX_EXP(x.s6));
      const float4 e1 = (float4)(QX_EXP(x.s1), QX_EXP(x.s3), QX_EXP(x.s5), QX_EXP(x.s7));
#undef QX_EXP
      const float4 es = e0 + e1;
      l_val += sub_group_reduce_add(es.x + es.y + es.z + es.w);
      intel_sub_group_block_write4(row, as_uint4((float4)(e0.x, e1.x, e0.y, e1.y)));
      intel_sub_group_block_write4(row + 32, as_uint4((float4)(e0.z, e1.z, e0.w, e1.w)));
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 3. values of 64 positions, 32 dims
    {
      const float al = as_float(intel_sub_group_block_read((__local const uint*)Al));
#define QX_DECAY(J)                                   \
  {                                                   \
    const float f = QX_LANE(al, Al, J##u);            \
    a0.s##J *= f; a1.s##J *= f; a2.s##J *= f; a3.s##J *= f; \
  }
      QX_EACH8(QX_DECAY)
      ab *= al;
#undef QX_DECAY
      __attribute__((opencl_unroll_hint(1)))
      for (uint c = 0u; c < 4u; ++c) {
        const uint slot = quarter * 64u + c * 16u, step = c0 + slot;
        if (step >= total) break;
        // scale and offset of the 16 positions, one lane each for positions l and l + 8
        const uint p0 = qx_position(step + lane, total, blk_toks, tail_start, n_pool, sel);
        const uint p1 = qx_position(step + 8u + lane, total, blk_toks, tail_start, n_pool, sel);
        __global const uchar* vm = vb + 256ul + (ulong)(g8 * 4u);
        const half2 z0 = as_half2((p0 == QX_INVALID) ? 0u : *(__global const uint*)(vm + (ulong)p0 * pos_bytes));
        const half2 z1 = as_half2((p1 == QX_INVALID) ? 0u : *(__global const uint*)(vm + (ulong)p1 * pos_bytes));
        const float2 yf = convert_float2((half2)(z0.y, z1.y));
        const int y2 = clamp((int)(as_uint(sub_group_reduce_max(fmax(fabs(yf.x), fabs(yf.y)))) >> 23) - 126, -24, 16);
        const int sy = as_int(convert_half2(yf * as_float((uint)(127 - y2) << 23)));
        const float2 sf = convert_float2((half2)(z0.x, z1.x));
        const int e2 = clamp((int)(as_uint(sub_group_reduce_max(fmax(sf.x, sf.y))) >> 23) - 126, -14, 8);
        const float2 sx = sf * as_float((uint)(127 - e2) << 23);
        const half dn = (half)as_float((uint)(127 + e2) << 23);
        __local const uint* wrow = (__local const uint*)&Sc[0][slot];
#define QX_W(J)                                                                                     \
  const float2 w##J = as_float2(intel_sub_group_block_read2(wrow + J##u * 256u)) * QX_WSCALE;       \
  const half2 wh##J = convert_half2(w##J);
        QX_EACH8(QX_W)
#undef QX_W
#define QX_HI(J) as_int(wh##J)
#define QX_LO(J) as_int(convert_half2(w##J - convert_float2(wh##J)))
        {
          const int8 by = (int8)(sub_group_broadcast(sy, 0u), sub_group_broadcast(sy, 1u),
                                 sub_group_broadcast(sy, 2u), sub_group_broadcast(sy, 3u),
                                 sub_group_broadcast(sy, 4u), sub_group_broadcast(sy, 5u),
                                 sub_group_broadcast(sy, 6u), sub_group_broadcast(sy, 7u));
          float8 d = intel_sub_group_f16_f16_matrix_mad_k16(QX_ALL8(QX_HI), by, (float8)(0.0f));
          d = intel_sub_group_f16_f16_matrix_mad_k16(QX_ALL8(QX_LO), by, d);
          // every lane holds the same column; lane j keeps head j
          const float lo4 = (lane & 2u) ? ((lane & 1u) ? d.s3 : d.s2) : ((lane & 1u) ? d.s1 : d.s0);
          const float hi4 = (lane & 2u) ? ((lane & 1u) ? d.s7 : d.s6) : ((lane & 1u) ? d.s5 : d.s4);
          ab += ((lane & 4u) ? hi4 : lo4) * as_float((uint)(127 + y2) << 23);
        }
#undef QX_HI
#undef QX_LO
#define QX_PX(J)                                                                                    \
  const float2 wp##J = w##J * sx;                                                                    \
  const half2 wph##J = convert_half2(wp##J);
        QX_EACH8(QX_PX)
#undef QX_PX
#define QX_HI(J) as_int(wph##J)
#define QX_LO(J) as_int(convert_half2(wp##J - convert_float2(wph##J)))
        const int8 px = QX_ALL8(QX_HI), pl = QX_ALL8(QX_LO);
#undef QX_HI
#undef QX_LO
        int8 b0, b1, b2, b3;
#define QX_VAL(J)                                                                                   \
  {                                                                                                 \
    const uint pa = sub_group_broadcast(p0, J##u), pb = sub_group_broadcast(p1, J##u);              \
    const uchar4 va = intel_sub_group_block_read_uc4(                                               \
        vb + (ulong)(pa == QX_INVALID ? 0u : pa) * pos_bytes + (ulong)(g8 * 32u));                  \
    const uchar4 vz = intel_sub_group_block_read_uc4(                                               \
        vb + (ulong)(pb == QX_INVALID ? 0u : pb) * pos_bytes + (ulong)(g8 * 32u));                  \
    const half4 ha = convert_half4(va) * dn, hb = convert_half4(vz) * dn;                           \
    b0.s##J = as_int((half2)(ha.x, hb.x));                                                          \
    b1.s##J = as_int((half2)(ha.y, hb.y));                                                          \
    b2.s##J = as_int((half2)(ha.z, hb.z));                                                          \
    b3.s##J = as_int((half2)(ha.w, hb.w));                                                          \
  }
        QX_EACH8(QX_VAL)
#undef QX_VAL
        a0 = intel_sub_group_f16_f16_matrix_mad_k16(pl, b0, intel_sub_group_f16_f16_matrix_mad_k16(px, b0, a0));
        a1 = intel_sub_group_f16_f16_matrix_mad_k16(pl, b1, intel_sub_group_f16_f16_matrix_mad_k16(px, b1, a1));
        a2 = intel_sub_group_f16_f16_matrix_mad_k16(pl, b2, intel_sub_group_f16_f16_matrix_mad_k16(px, b2, a2));
        a3 = intel_sub_group_f16_f16_matrix_mad_k16(pl, b3, intel_sub_group_f16_f16_matrix_mad_k16(px, b3, a3));
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  // Add the four quarters; Sc is free now and holds one quarter: [head][32 * dim group + dim].
  if (lane == 0u) Mx[g8][quarter] = l_val;
  {
    __local float* abm = &Sc[0][sg * 8u];
    intel_sub_group_block_write((__local uint*)abm, as_uint(ab));
    barrier(CLK_LOCAL_MEM_FENCE);
#define QX_OFF(J) { const float f = QX_LANE(ab, abm, J##u); a0.s##J += f; a1.s##J += f; a2.s##J += f; a3.s##J += f; }
    QX_EACH8(QX_OFF)
#undef QX_OFF
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  __attribute__((opencl_unroll_hint(1)))
  for (uint k = 1u; k < 4u; ++k) {
    if (quarter == k) {
#define QX_SAVE(J)                                                                                  \
  {                                                                                                 \
    __local uint* d = (__local uint*)&Sc[J][g8 * 32u];                                              \
    intel_sub_group_block_write4(d, as_uint4((float4)(a0.s##J, a1.s##J, a2.s##J, a3.s##J)));        \
  }
      QX_EACH8(QX_SAVE)
#undef QX_SAVE
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (quarter == 0u) {
#define QX_SUM(J)                                                                                   \
  {                                                                                                 \
    const float4 v = as_float4(intel_sub_group_block_read4((__local const uint*)&Sc[J][g8 * 32u])); \
    a0.s##J += v.x; a1.s##J += v.y; a2.s##J += v.z; a3.s##J += v.w;                                 \
  }
      QX_EACH8(QX_SUM)
#undef QX_SUM
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (quarter != 0u) return;
#define QX_OUT(J)                                                                                   \
  {                                                                                                 \
    const float l = Mx[J][0] + Mx[J][1] + Mx[J][2] + Mx[J][3];                                      \
    const float4 v = (float4)(a0.s##J, a1.s##J, a2.s##J, a3.s##J) * (l > 0.0f ? 1.0f / (l * QX_WSCALE) : 0.0f);   \
    const ulong o = head_row + J##ul * 256ul + (ulong)(g8 * 32u);                                   \
    if (pregate_out != 0) intel_sub_group_block_write4((__global uint*)(pregate_out + o), as_uint4(v)); \
    const float4 gv = as_float4(intel_sub_group_block_read4((__global const uint*)(gate + o)));     \
    const float4 sig = (float4)(1.0f) / ((float4)(1.0f) + exp(-gv));                                \
    intel_sub_group_block_write4((__global uint*)(gated_out + o), as_uint4(v * sig));               \
  }
  QX_EACH8(QX_OUT)
#undef QX_OUT
}
