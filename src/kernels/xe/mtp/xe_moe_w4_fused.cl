// v3.0 W1-2: 1-launch fused quarter-expert `dp4a` SIMT MoE kernels for M = 1..7 on planar
// `.arcjet` W4_XE(g32) weights (symmetric gate/up `inter_storage x 2048`, asymmetric down
// `2048 x inter_storage` with p3 ZP — supporting both full `512` and compact hetero `320` views).
//
// Compiled with `STREAM_BYPASS_L2 ON` (`-igc_opts 'LscLoadCacheControlOverride=5'`) so single-use
// weight `intel_sub_group_block_read*` loads emit `.st.uc` (L1 streaming, L2 bypassed), while hot
// small activation & task-table reads explicitly pin in L1+L2 via `LSC_LDCC_L1C_L3C`.
//
// Zero atomics, zero local C stack arrays (`private_size == 0`), 19,520 B outermost `__local` SLM,
// 128-GRF spill-free (`__attribute__((annotate("igc-do-not-spill")))`), GT stays at 2100 MHz.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#if defined(cl_khr_integer_dot_product) || \
    defined(__opencl_c_integer_dot_product_input_4x8bit_packed)
#pragma OPENCL EXTENSION cl_khr_integer_dot_product : enable
#endif

#ifdef __OPENCL_C_VERSION__
#pragma OPENCL FP_CONTRACT OFF
#ifndef cl_intel_pvc_lsc_validation
enum LSC_LDCC {
  LSC_LDCC_L1C_L3C = 4
};
__attribute__((pure)) uint __builtin_IB_lsc_load_global_uint(const __global uint* base,
                                                             int immElemOff,
                                                             enum LSC_LDCC cacheOpt);
__attribute__((pure)) uint4 __builtin_IB_lsc_load_global_uint4(const __global uint4* base,
                                                               int immElemOff,
                                                               enum LSC_LDCC cacheOpt);
#endif
#define MF_LD_U32(P) __builtin_IB_lsc_load_global_uint((const __global uint*)(P), 0, LSC_LDCC_L1C_L3C)
#define MF_LD_U4(P)  __builtin_IB_lsc_load_global_uint4((const __global uint4*)(P), 0, LSC_LDCC_L1C_L3C)
#define MF_NOSPILL   __attribute__((annotate("igc-do-not-spill")))
#define MF_DEF(V)
#else
#define MF_LD_U32(P) (*(P))
#define MF_LD_U4(P)  (*(P))
#define MF_NOSPILL
#define MF_DEF(V) = (V)
#endif

#define MF_SG8 __attribute__((intel_reqd_sub_group_size(8)))

#define MF_D        2048u
#define MF_PH       128u
#define MF_KM       4u
#define MF_NSG      64u
#define MF_ABS_INF  0x7F800000u
#define MF_TINY     1.0e-30f

// ----------------------------------------------------------------------------
// 1. Per-token activation quantization: X[M, 2048] FP32 -> X_i8[M, 512 uint32]
//    (even/odd byte-interleaved per 8-element word for zero-shuffle dp4a) +
//    SX[M, 64] FP32 group-32 scales. Full-row NaN/Inf check propagates NaN cleanly.
// ----------------------------------------------------------------------------
MF_NOSPILL MF_SG8 __attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void moe_w4_fused_prep_x(__global const float* restrict X,
                                  __global uint* restrict X_i8,
                                  __global float* restrict SX,
                                  __global float* restrict X_gsum MF_DEF(0)) {
  __local uint lrow_max[64];
  const uint lid = get_local_id(0);
  const uint ln = get_sub_group_local_id();
  const uint r = get_group_id(1);

  __global const float* x_ptr = X + (ulong)r * 2048ul + (ulong)lid * 8ul;
  const float4 v0 = as_float4(MF_LD_U4((__global const uint4*)(x_ptr)));
  const float4 v1 = as_float4(MF_LD_U4((__global const uint4*)(x_ptr + 4u)));
  const uint m0 = max(max(as_uint(v0.x) & 0x7FFFFFFFu, as_uint(v0.y) & 0x7FFFFFFFu),
                      max(as_uint(v0.z) & 0x7FFFFFFFu, as_uint(v0.w) & 0x7FFFFFFFu));
  const uint m1 = max(max(as_uint(v1.x) & 0x7FFFFFFFu, as_uint(v1.y) & 0x7FFFFFFFu),
                      max(as_uint(v1.z) & 0x7FFFFFFFu, as_uint(v1.w) & 0x7FFFFFFFu));
  uint grp_mb = max(m0, m1);
  grp_mb = max(grp_mb, intel_sub_group_shuffle_xor(grp_mb, 1u));
  grp_mb = max(grp_mb, intel_sub_group_shuffle_xor(grp_mb, 2u));

  // Avoid chained uint intel_sub_group_shuffle_xor(..., 4u) after xor 1/2: IGC 2.43 on arl-h
  // misschedules the xor-4 max before the global load completes (reading an uninitialized GRF).
  // Each 32-element group (ln == 0 and ln == 4) stores its already-reduced grp_mb directly.
  if ((ln & 3u) == 0u) lrow_max[lid >> 2] = grp_mb;
  barrier(CLK_LOCAL_MEM_FENCE);
  uint row_mb = 0u;
  for (uint s = 0u; s < 64u; ++s) row_mb = max(row_mb, lrow_max[s]);

  const uint bad_row = (row_mb >= MF_ABS_INF) ? 1u : 0u;
  const float mx = fmax(as_float(grp_mb), MF_TINY);
  const float inv_q = (bad_row != 0u || grp_mb == 0u) ? 0.0f : (127.0f / mx);

  const float4 ve = (bad_row != 0u) ? (float4)(0.0f) : ((float4)(v0.x, v0.z, v1.x, v1.z) * inv_q);
  const float4 vo = (bad_row != 0u) ? (float4)(0.0f) : ((float4)(v0.y, v0.w, v1.y, v1.w) * inv_q);
  const char4 qe = convert_char4_sat_rte(ve);
  const char4 qo = convert_char4_sat_rte(vo);
  __global uint* dst = X_i8 + (ulong)r * 512ul + lid * 2u;
  dst[0] = as_uint(qe);
  dst[1] = as_uint(qo);

  const float sx = (bad_row != 0u) ? NAN : ((grp_mb == 0u) ? 0.0f : (mx * (1.0f / 127.0f)));
  if ((ln & 3u) == 0u) {
    SX[(ulong)r * 64ul + (lid >> 2)] = sx;
  }
  if (X_gsum != 0) {
    float qsum = convert_float((int)qe.x + (int)qe.y + (int)qe.z + (int)qe.w +
                               (int)qo.x + (int)qo.y + (int)qo.z + (int)qo.w);
    qsum += intel_sub_group_shuffle_xor(qsum, 1u);
    qsum += intel_sub_group_shuffle_xor(qsum, 2u);
    if ((ln & 3u) == 0u) {
      X_gsum[(ulong)r * 64ul + (lid >> 2)] = (bad_row != 0u) ? NAN : (sx * qsum);
    }
  }
}

// ----------------------------------------------------------------------------
// 2. GPU task-table builder (0 host sync): expands ascending-address expert union
//    into 4-token-capped quarter-expert tasks `uint4(e, part | (p_base << 8), cnt, tok)`.
// ----------------------------------------------------------------------------
MF_NOSPILL MF_SG8 __attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void moe_w4_fused_build_tasks(__global const uint* restrict uniq,
                                       __global const uint* restrict poff,
                                       __global const uint* restrict pcnt,
                                       __global const uint* restrict tok_ids,
                                       __global const uint* restrict nuniq,
                                       uint num_parts,
                                       __global uint4* restrict tasks,
                                       __global uint* restrict ntask_out) {
  __local uint nch[512];
  __local uint loc_off[512];
  __local uint blk_sum[32];

  const uint lid = get_local_id(0);
  const uint nu = min(MF_LD_U32(nuniq), 512u);

  for (uint u = lid; u < 512u; u += 256u) {
    const uint eu = (u < nu) ? MF_LD_U32(uniq + u) : 0xFFFFFFFFu;
    nch[u] = (u < nu && eu != 0xFFFFFFFFu) ? ((MF_LD_U32(pcnt + u) + 3u) >> 2) : 0u;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  if (lid < 32u) {
    const uint base = lid << 4;
    uint acc = 0u;
    for (uint i = 0u; i < 16u; ++i) {
      const uint u = base + i;
      const uint c = nch[u];
      loc_off[u] = acc;
      acc += c;
    }
    blk_sum[lid] = acc;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  for (uint u = lid; u < nu; u += 256u) {
    const uint b_lim = u >> 4;
    uint c_base = loc_off[u];
    for (uint b = 0u; b < b_lim; ++b) c_base += blk_sum[b];
    const uint e = MF_LD_U32(uniq + u);
    const uint p0 = MF_LD_U32(poff + u);
    const uint total = MF_LD_U32(pcnt + u);
    const uint nc = nch[u];
    for (uint ch = 0u; ch < nc; ++ch) {
      const uint jb = ch * 4u;
      const uint cnt = min(4u, total - jb);
      const uint p_base = p0 + jb;
      uint tok = MF_LD_U32(tok_ids + p_base) & 15u;
      if (cnt > 1u) tok |= (MF_LD_U32(tok_ids + p_base + 1u) & 15u) << 4;
      if (cnt > 2u) tok |= (MF_LD_U32(tok_ids + p_base + 2u) & 15u) << 8;
      if (cnt > 3u) tok |= (MF_LD_U32(tok_ids + p_base + 3u) & 15u) << 12;
      const uint t0 = (c_base + ch) * num_parts;
      for (uint part = 0u; part < num_parts; ++part) {
        tasks[t0 + part] = (uint4)(e, part | (p_base << 8), cnt, tok);
      }
    }
  }

  if (lid == 0u) {
    uint total_chunks = 0u;
    for (uint b = 0u; b < 32u; ++b) total_chunks += blk_sum[b];
    ntask_out[0] = total_chunks * num_parts;
  }
}

// ----------------------------------------------------------------------------
// 3. 1-launch fused quarter-expert `dp4a` SIMT (`gate + up -> SiLU -> down`).
//    Planar W4_XE(g32):
//      - gate/up (512x2048 sym): nibble q in [0, 15] -> ((q << 4) ^ 0x80) = 16 * (q - 8) exact!
//      - down (2048x512 asym):   sc * sum(q * h) - zp * sum(h), reading p1, p2, p3 directly!
// ----------------------------------------------------------------------------
#define MF_W_EVEN(W) ((((W) << 4) & 0xF0F0F0F0u) ^ 0x80808080u)
#define MF_W_ODD(W)  (((W) & 0xF0F0F0F0u) ^ 0x80808080u)
#define MF_DOT4(a0, a1, a2, a3, X) \
  (dot_4x8packed_ss_int(MF_W_EVEN(a0), (X).s0) + dot_4x8packed_ss_int(MF_W_ODD(a0), (X).s1) + \
   dot_4x8packed_ss_int(MF_W_EVEN(a1), (X).s2) + dot_4x8packed_ss_int(MF_W_ODD(a1), (X).s3) + \
   dot_4x8packed_ss_int(MF_W_EVEN(a2), (X).s4) + dot_4x8packed_ss_int(MF_W_ODD(a2), (X).s5) + \
   dot_4x8packed_ss_int(MF_W_EVEN(a3), (X).s6) + dot_4x8packed_ss_int(MF_W_ODD(a3), (X).s7))

#define MF_GU_TOK(ACC, MIDX) \
  { \
    __local const uint* _xp = XL + (MIDX) * 512u + g * 8u; \
    const float4 _q = vload4(0, SL + (MIDX) * 64u + g) * 0.0625f; \
    const uint8 _x0 = vload8(0, _xp), _x1 = vload8(1, _xp); \
    const uint8 _x2 = vload8(2, _xp), _x3 = vload8(3, _xp); \
    (ACC) = fma(convert_float(MF_DOT4(a.s0, a.s1, a.s2, a.s3, _x0)), s.s0 * _q.s0, (ACC)); \
    (ACC) = fma(convert_float(MF_DOT4(a.s4, a.s5, a.s6, a.s7, _x1)), s.s1 * _q.s1, (ACC)); \
    (ACC) = fma(convert_float(MF_DOT4(b.s0, b.s1, b.s2, b.s3, _x2)), s.s2 * _q.s2, (ACC)); \
    (ACC) = fma(convert_float(MF_DOT4(b.s4, b.s5, b.s6, b.s7, _x3)), s.s3 * _q.s3, (ACC)); \
    if (gu_zp_mode == 2u && X_gsum != 0) { \
      const float4 _xs = vload4(0, XSL + (MIDX) * 64u + g); \
      (ACC) = fma(bz.x, _xs.x, fma(bz.y, _xs.y, fma(bz.z, _xs.z, fma(bz.w, _xs.w, (ACC))))); \
    } \
  }

#define MF_GU_STEP_1 MF_GU_TOK(acc0, 0u)
#define MF_GU_STEP_2 MF_GU_STEP_1 MF_GU_TOK(acc1, 1u)
#define MF_GU_STEP_3 MF_GU_STEP_2 MF_GU_TOK(acc2, 2u)
#define MF_GU_STEP_4 MF_GU_STEP_3 MF_GU_TOK(acc3, 3u)

#define MF_GU_STORE_1 S[(sg * 4u + 0u) * 8u + ln] = acc0;
#define MF_GU_STORE_2 MF_GU_STORE_1 S[(sg * 4u + 1u) * 8u + ln] = acc1;
#define MF_GU_STORE_3 MF_GU_STORE_2 S[(sg * 4u + 2u) * 8u + ln] = acc2;
#define MF_GU_STORE_4 MF_GU_STORE_3 S[(sg * 4u + 3u) * 8u + ln] = acc3;

#define MF_STAGE1(N) \
  { \
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f; \
    (void)acc1; (void)acc2; (void)acc3; \
    for (uint r = 0u; r < 8u; ++r, p1 += 128u, p2 += 32u) { \
      const uint8 a = intel_sub_group_block_read8(p1); \
      const uint8 b = intel_sub_group_block_read8(p1 + 64u); \
      ushort4 sw = intel_sub_group_block_read_us4(p2); \
      float4 bz = (float4)(0.0f); \
      if (gu_zp_mode == 2u) { \
        bz = (float4)(8.0f - convert_float((uint)(sw.s0 >> 12)), \
                      8.0f - convert_float((uint)(sw.s1 >> 12)), \
                      8.0f - convert_float((uint)(sw.s2 >> 12)), \
                      8.0f - convert_float((uint)(sw.s3 >> 12))); \
        sw.s0 = (ushort)((sw.s0 & 0x0FFFu) << 3); \
        sw.s1 = (ushort)((sw.s1 & 0x0FFFu) << 3); \
        sw.s2 = (ushort)((sw.s2 & 0x0FFFu) << 3); \
        sw.s3 = (ushort)((sw.s3 & 0x0FFFu) << 3); \
      } \
      const float4 s = convert_float4(as_half4(sw)); \
      if (gu_zp_mode == 2u) { \
        bz = (float4)(bz.x * s.s0, bz.y * s.s1, bz.z * s.s2, bz.w * s.s3); \
      } \
      const uint g = (seg * 8u + r) * 4u; \
      MF_GU_STEP_##N \
    } \
    MF_GU_STORE_##N \
  }

#define MF_NIB(W, K) convert_float(((W) >> ((K) * 4)) & 15u)

#define MF_DN_TOK8(TVAR, MIDX, KBLK) \
  { \
    const float8 _h = vload8(KBLK, hp + (MIDX) * MF_PH); \
    (TVAR) = fma(u0, _h.s0, (TVAR)); \
    (TVAR) = fma(u1, _h.s1, (TVAR)); \
    (TVAR) = fma(u2, _h.s2, (TVAR)); \
    (TVAR) = fma(u3, _h.s3, (TVAR)); \
    (TVAR) = fma(u4, _h.s4, (TVAR)); \
    (TVAR) = fma(u5, _h.s5, (TVAR)); \
    (TVAR) = fma(u6, _h.s6, (TVAR)); \
    (TVAR) = fma(u7, _h.s7, (TVAR)); \
  }

#define MF_DN_D8_1(KBLK) MF_DN_TOK8(t0, 0u, KBLK)
#define MF_DN_D8_2(KBLK) MF_DN_D8_1(KBLK) MF_DN_TOK8(t1, 1u, KBLK)
#define MF_DN_D8_3(KBLK) MF_DN_D8_2(KBLK) MF_DN_TOK8(t2, 2u, KBLK)
#define MF_DN_D8_4(KBLK) MF_DN_D8_3(KBLK) MF_DN_TOK8(t3, 3u, KBLK)

#define MF_DN_W8(N, WWORD, KBLK) \
  { \
    const float u0 = MF_NIB(WWORD, 0), u1 = MF_NIB(WWORD, 1), u2 = MF_NIB(WWORD, 2), u3 = MF_NIB(WWORD, 3); \
    const float u4 = MF_NIB(WWORD, 4), u5 = MF_NIB(WWORD, 5), u6 = MF_NIB(WWORD, 6), u7 = MF_NIB(WWORD, 7); \
    MF_DN_D8_##N(KBLK) \
  }

#define MF_DN_FIN_1(SC, ZP, GIDX) \
  acc0 = fma(t0, (SC), acc0); acc0 = fma(-(ZP), HS[(GIDX) * 4u + 0u], acc0);
#define MF_DN_FIN_2(SC, ZP, GIDX) \
  MF_DN_FIN_1(SC, ZP, GIDX) \
  acc1 = fma(t1, (SC), acc1); acc1 = fma(-(ZP), HS[(GIDX) * 4u + 1u], acc1);
#define MF_DN_FIN_3(SC, ZP, GIDX) \
  MF_DN_FIN_2(SC, ZP, GIDX) \
  acc2 = fma(t2, (SC), acc2); acc2 = fma(-(ZP), HS[(GIDX) * 4u + 2u], acc2);
#define MF_DN_FIN_4(SC, ZP, GIDX) \
  MF_DN_FIN_3(SC, ZP, GIDX) \
  acc3 = fma(t3, (SC), acc3); acc3 = fma(-(ZP), HS[(GIDX) * 4u + 3u], acc3);

#define MF_DN_WRITE_ONE(MIDX, ACC) \
  intel_sub_group_block_write( \
      (__global uint*)(Y + (ulong)((p_out_base + (MIDX)) * num_parts + part) * 2048ul + rb * 8u), \
      as_uint(ACC));

#define MF_DN_WRITE_1 MF_DN_WRITE_ONE(0u, acc0)
#define MF_DN_WRITE_2 MF_DN_WRITE_1 MF_DN_WRITE_ONE(1u, acc1)
#define MF_DN_WRITE_3 MF_DN_WRITE_2 MF_DN_WRITE_ONE(2u, acc2)
#define MF_DN_WRITE_4 MF_DN_WRITE_3 MF_DN_WRITE_ONE(3u, acc3)

#define MF_STAGE2(N) \
  { \
    for (uint j = 0u; j < 4u; ++j) { \
      const uint rb = sg * 4u + j; \
      __global const uint* dp1 = \
          (__global const uint*)W_dn + rb * inter_storage + gd_base * 32u; \
      __global const ushort* dp2 = \
          (__global const ushort*)(W_dn + p1_bytes) + rb * dn_p2_rb_stride + gd_base * 8u; \
      __global const ushort* dp3 = \
          (__global const ushort*)(W_dn + p1_bytes + p2_dn_bytes) + rb * dn_p2_rb_stride + \
          gd_base * 8u; \
      float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f; \
      (void)acc1; (void)acc2; (void)acc3; \
      for (uint gg = 0u; gg < gd_active; gg += 2u) { \
        const uint8 a = intel_sub_group_block_read8(dp1 + gg * 32u); \
        ushort2 sw2 = intel_sub_group_block_read_us2(dp2 + gg * 8u); \
        float2 s = (float2)(0.0f); \
        float2 z = (float2)(0.0f); \
        if (dn_zp_mode == 2u) { \
          const float zx = convert_float((uint)(sw2.x >> 12)); \
          const float zy = convert_float((uint)(sw2.y >> 12)); \
          sw2.x = (ushort)((sw2.x & 0x0FFFu) << 3); \
          sw2.y = (ushort)((sw2.y & 0x0FFFu) << 3); \
          s = convert_float2(as_half2(sw2)); \
          z = (float2)(s.x * zx, s.y * zy); \
        } else { \
          s = convert_float2(as_half2(sw2)); \
          z = (dn_zp_mode != 0u) \
                  ? convert_float2(as_half2(intel_sub_group_block_read_us2(dp3 + gg * 8u))) \
                  : (float2)(8.0f * s.x, 8.0f * s.y); \
        } \
        { \
          float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f; \
          (void)t1; (void)t2; (void)t3; \
          __local const float* hp = H + gg * 32u; \
          MF_DN_W8(N, a.s0, 0) MF_DN_W8(N, a.s1, 1) MF_DN_W8(N, a.s2, 2) MF_DN_W8(N, a.s3, 3) \
          MF_DN_FIN_##N(s.x, z.x, gg) \
        } \
        { \
          float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f; \
          (void)t1; (void)t2; (void)t3; \
          __local const float* hp = H + gg * 32u + 32u; \
          MF_DN_W8(N, a.s4, 0) MF_DN_W8(N, a.s5, 1) MF_DN_W8(N, a.s6, 2) MF_DN_W8(N, a.s7, 3) \
          MF_DN_FIN_##N(s.y, z.y, gg + 1u) \
        } \
      } \
      MF_DN_WRITE_##N \
    } \
  }

MF_NOSPILL MF_SG8 __attribute__((reqd_work_group_size(512, 1, 1)))
__kernel void moe_w4_quarter_simt_dp4a(__global const uchar* restrict Wg,
                                       __global const uchar* restrict Wu,
                                       __global const uchar* restrict Wd,
                                       ulong stride_g,
                                       ulong stride_u,
                                       ulong stride_d,
                                       __global const uint4* restrict T,
                                       __global const uint* restrict ntask_dev,
                                       __global const uint* restrict X_i8,
                                       __global const float* restrict SX,
                                       __global float* restrict Y,
                                       uint inter_storage,
                                       uint inter_active,
                                       __global const float* restrict X_gsum MF_DEF(0),
                                       uint gu_zp_mode MF_DEF(0u),
                                       uint dn_zp_mode MF_DEF(1u)) {
  __local uint XL[4 * 512];
  __local float SL[4 * 64];
  __local float XSL[4 * 64];
  __local float S[64 * 4 * 8];
  __local float H[4 * 128];
  __local float HS[4 * 4];

  const uint id = (uint)get_group_id(0);
  if (id >= MF_LD_U32(ntask_dev)) return;

  const uint sg = get_sub_group_id();
  const uint ln = get_sub_group_local_id();
  const uint lid = sg * 8u + ln;

  const uint4 t = MF_LD_U4(T + id);
  const uint e = t.x;
  const uint part = t.y & 255u;
  const uint p_out_base = t.y >> 8;
  const uint n = t.z;
  const uint tok = t.w;

  const uint h_base = part * MF_PH;
  const uint ph_active = min(MF_PH, inter_active - h_base);
  const uint rb_active = ph_active >> 3;
  const uint gd_active = ph_active >> 5;
  const uint num_parts = (inter_active + MF_PH - 1u) >> 7;
  const ulong p1_bytes = (ulong)inter_storage * 1024ul;
  const ulong p2_dn_bytes = (ulong)inter_storage * 128ul;
  const uint dn_p2_rb_stride = inter_storage >> 2;

  // Stage 0: load up to 4 tokens' int8 X and FP32 group scales into SLM via L1+L2 cached loads.
  for (uint m = 0u; m < n; ++m) {
    const uint tk = (tok >> (4u * m)) & 15u;
    XL[m * 512u + lid] = MF_LD_U32(X_i8 + (ulong)tk * 512ul + lid);
    if (lid < 64u) {
      SL[m * 64u + lid] = as_float(MF_LD_U32((__global const uint*)SX + (ulong)tk * 64ul + lid));
      if (gu_zp_mode == 2u) {
        XSL[m * 64u + lid] =
            (X_gsum != 0)
                ? as_float(MF_LD_U32((__global const uint*)X_gsum + (ulong)tk * 64ul + lid))
                : 0.0f;
      }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Stage 1: gate & up projections (64 SGs = 32 row-blocks x 2 K-segments of 1024 inputs).
  {
    const uint rb_gu = sg >> 1;
    const uint seg = sg & 1u;
    const uint is_up = (rb_gu >= 16u) ? 1u : 0u;
    const uint local_rb = is_up ? (rb_gu - 16u) : rb_gu;
    if (local_rb < rb_active) {
      __global const uchar* W_mat =
          is_up ? (Wu + (ulong)e * stride_u) : (Wg + (ulong)e * stride_g);
      const uint nb = part * 16u + local_rb;
      __global const uint* p1 = (__global const uint*)W_mat + nb * 2048u + seg * 1024u;
      __global const ushort* p2 =
          (__global const ushort*)(W_mat + p1_bytes) + nb * 512u + seg * 256u;
      if (n == 1u) {
        MF_STAGE1(1)
      } else if (n == 2u) {
        MF_STAGE1(2)
      } else if (n == 3u) {
        MF_STAGE1(3)
      } else {
        MF_STAGE1(4)
      }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Stage 1b: SwiGLU h = silu(gate) * up + per-32-group sum(h) for asymmetric down zero-points.
#define MF_SWIGLU_RB(HOUT, J) \
  { \
    const uint _rb = g * 4u + (J); \
    const float _a = \
        S[((_rb * 2u + 0u) * 4u + m) * 8u + ln] + S[((_rb * 2u + 1u) * 4u + m) * 8u + ln]; \
    const float _u = S[(((16u + _rb) * 2u + 0u) * 4u + m) * 8u + ln] + \
                     S[(((16u + _rb) * 2u + 1u) * 4u + m) * 8u + ln]; \
    (HOUT) = (_a * (1.0f / (1.0f + exp(-_a)))) * _u; \
    H[m * MF_PH + _rb * 8u + ln] = (HOUT); \
  }
  {
    const uint g = sg >> 2;
    const uint m = sg & 3u;
    if (g < gd_active && m < n) {
      float h0, h1, h2, h3;
      MF_SWIGLU_RB(h0, 0u)
      MF_SWIGLU_RB(h1, 1u)
      MF_SWIGLU_RB(h2, 2u)
      MF_SWIGLU_RB(h3, 3u)
      float v = ((h0 + h1) + h2) + h3;
      v = v + intel_sub_group_shuffle_xor(v, 1u);
      v = v + intel_sub_group_shuffle_xor(v, 2u);
      v = v + intel_sub_group_shuffle_xor(v, 4u);
      if (ln == 0u) HS[g * 4u + m] = v;
    }
  }
#undef MF_SWIGLU_RB
  barrier(CLK_LOCAL_MEM_FENCE);

  // Stage 2: asymmetric W4_XE(g32) down projection -> writes deterministic slot (pair * num_parts + part).
  {
    __global const uchar* W_dn = Wd + (ulong)e * stride_d;
    const uint gd_base = part * 4u;
    if (n == 1u) {
      MF_STAGE2(1)
    } else if (n == 2u) {
      MF_STAGE2(2)
    } else if (n == 3u) {
      MF_STAGE2(3)
    } else {
      MF_STAGE2(4)
    }
  }
}

// ----------------------------------------------------------------------------
// 4. Deterministic atomic-free partial-sum + top-K weighted reduction into y_out[M, 2048].
// ----------------------------------------------------------------------------
MF_NOSPILL MF_SG8 __attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void moe_w4_fused_reduce(__global const float* restrict exp_out,
                                  __global const float* restrict reduce_weights,
                                  __global const uint* restrict inv_pair_pos,
                                  __global float* restrict y_out,
                                  uint M,
                                  uint top_k,
                                  uint num_parts) {
  const uint t = get_global_id(1);
  const uint d4 = get_global_id(0);
  if (t >= M || d4 >= 512u) return;
  const uint base = t * top_k;
  float4 acc = (float4)(0.0f);
  for (uint s = 0u; s < top_k; ++s) {
    const uint pos = MF_LD_U32(inv_pair_pos + base + s);
    if (pos == 0xFFFFFFFFu) continue;
    const float w = as_float(MF_LD_U32((__global const uint*)(reduce_weights + base + s)));
    __global const float* row_base = exp_out + (ulong)(pos * num_parts) * 2048ul;
    float4 psum = vload4(d4, row_base);
    for (uint p = 1u; p < num_parts; ++p) {
      psum = psum + vload4(d4, row_base + (ulong)p * 2048ul);
    }
    acc = fma((float4)(w), psum, acc);
  }
  vstore4(acc, d4, y_out + (ulong)t * 2048ul);
}
