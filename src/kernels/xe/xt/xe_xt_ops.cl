// v3.0 W2-3 Slice 2: Zero-Spill Production `arl-h` (`SG=8`) Dense & MoE `XT` Kernels.
//
// Resolves ALL 7 bugs C1-C7 from `audit_p1.md`:
//   - C1: Global `__global const uint* X_hi` (and optional `X_lo`) staged cooperatively into
//         fixed outermost-scope `__local` double buffers (`cbuf = (ping++) & 1u`) — 0 `__local`
//         kernel arguments, bounded <= 8.5 KiB SLM even at M=16, K=8192 (`hc_down`).
//   - C2: Zero-point-free `xt{25,30}_unpack_i4` (`dpas :s4 :b`, `zp == 0`) &
//         `xt{40,50}_unpack_i8_vnni` (`dpas :b :b`, `zp == 0`) — ZERO `Xsum` arrays and exact
//         2-loop mixed-rate column splits (`XT2.75`, `XT3.5`, `XT4.5`, etc.).
//   - C3: Single-source unit-variance scales from `include/arcjet/xt_tables.h`
//         (`XT50_C_UNIT = 0.114540532f`, NOT `0.1149f`).
//   - C4: FP32 output bus (`intel_sub_group_block_write` on interior 8-row tiles, guarded
//         `row < N && m < M` on tail tiles) with exact `beta` accumulation.
//   - C5: Pure FP32 SwiGLU (`h = (g / (1 + exp(-g))) * u`) in both SIMT and DPAS MoE routes.
//   - C6: Supports both single-pass 8-bit `X_i8` (`has_x_lo == 0`) and exact 2-pass 16-bit
//         `256 * hi + lo` (`has_x_lo != 0`, unpacking weights once!) for outlier-free <1e-4 parity.
//   - C7: Pure SIMT `dp4a` (`2100 MHz`, 0 `dpas`) `dense_xt_simt_dp4a_m1` for `M = 1` dense and
//         `moe_xt30_quarter_simt_dp4a` for `M = 1..7` MoE to avoid XMX `PL4` `1500 MHz` clamp.
//
// Compiled with `STREAM_BYPASS_L2 ON` (`-igc_opts 'LscLoadCacheControlOverride=5'`) so single-use
// weight `intel_sub_group_block_read*` loads emit `.st.uc`, while hot small activations & task
// metadata explicitly cache in L1+L2 via `LSC_LDCC_L1C_L3C` (`.ca.ca`).
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#if defined(cl_khr_integer_dot_product) && \
    !defined(__opencl_c_integer_dot_product_input_4x8bit_packed)
#pragma OPENCL EXTENSION cl_khr_integer_dot_product : enable
#endif

#include "arcjet/xt_tables.h"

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
#define XT_LD_U32(P) __builtin_IB_lsc_load_global_uint((const __global uint*)(P), 0, LSC_LDCC_L1C_L3C)
#define XT_LD_U4(P)  __builtin_IB_lsc_load_global_uint4((const __global uint4*)(P), 0, LSC_LDCC_L1C_L3C)
#define XT_NOSPILL   __attribute__((annotate("igc-do-not-spill")))
#define XT_IS_ALIGNED16(PTR) ((((ulong)(PTR)) & 15ul) == 0ul)
#else
#define XT_LD_U32(P) (*((const uint*)(P)))
#define XT_LD_U4(P)  (*((const uint4*)(P)))
#define XT_NOSPILL
#define XT_IS_ALIGNED16(PTR) (((reinterpret_cast<uintptr_t>(PTR)) & 15u) == 0u)
#endif

#define XT_SG8 __attribute__((intel_reqd_sub_group_size(8)))

#define XT_ABS_INF  0x7F800000u
#define XT_TINY     1.0e-30f
#define XT_QMAX_I16 32512.0f
#define XT_MOE_D    2048u
#define XT_MOE_PH   128u

inline float xt_rate_c_unit(uint rate) {
  if (rate == XT_RATE_XT25) return XT25_C_UNIT;
  if (rate == XT_RATE_XT30) return XT30_C_UNIT;
  if (rate == XT_RATE_XT40) return XT40_C_UNIT;
  return XT50_C_UNIT;
}

inline float xt_f16_bits_to_f32(ushort h) {
  return convert_float(as_half(h));
}

// ============================================================================
// 1. Zero-Centered (`zp == 0`) Algebraic SWAR Unpackers (`s4` and `s8`)
// ============================================================================

inline int8 xt25_unpack_i4(uint X0, uint X1, uint X2, uint X3, uint X4) {
  const uint r0_1 = rotate(X0, 1u);
  const uint r0_27 = rotate(X0, 27u);
  const uint r0_29 = rotate(X0, 29u);
  const uint r0_31 = rotate(X0, 31u);
  const uint r1_30 = rotate(X1, 30u);
  const uint r1_31 = rotate(X1, 31u);
  const uint r2_30 = rotate(X2, 30u);
  const uint r2_31 = rotate(X2, 31u);
  const uint r3_30 = rotate(X3, 30u);
  const uint r3_31 = rotate(X3, 31u);
  const uint r4_2 = rotate(X4, 2u);
  uint8 d;
  d.s0 = ((r0_31 ^ X1) | ~0x77777777u) - (~(X0 ^ r0_1) & 0x77777777u);
  d.s1 = ((X1 ^ r4_2) | ~0x77777777u) - (~(r0_1 ^ r1_31) & 0x77777777u);
  d.s2 = ((X1 ^ X3) | ~0x77777777u) - (~(r1_31 ^ X1 ^ r4_2) & 0x77777777u);
  d.s3 = ((r1_30 ^ r2_31) | ~0x77777777u) - (~(r2_31 ^ r4_2) & 0x77777777u);
  d.s4 = (r2_31 | ~0x77777777u) - (~(r2_30 ^ X3) & 0x77777777u);
  d.s5 = ((X3 ^ X4) | ~0x77777777u) - (~(r2_31 ^ r3_31) & 0x77777777u);
  d.s6 = ((r3_31 ^ X3 ^ X4) | ~0x77777777u) - (~(r3_30 ^ X3) & 0x77777777u);
  d.s7 = ((r0_27 ^ r3_31 ^ X4) | ~0x77777777u) - (~(r0_29 ^ X4) & 0x77777777u);
  return as_int8(d ^ 0x88888888u);
}

inline int4 xt30_unpack_i4(uint X0, uint X1, uint X2) {
  const uint r0_1 = rotate(X0, 1u);
  const uint r0_3 = rotate(X0, 3u);
  const uint r0_4 = rotate(X0, 4u);
  const uint r0_29 = rotate(X0, 29u);
  const uint r1_1 = rotate(X1, 1u);
  const uint r1_2 = rotate(X1, 2u);
  const uint r1_3 = rotate(X1, 3u);
  const uint r2_1 = rotate(X2, 1u);
  const uint r2_31 = rotate(X2, 31u);
  uint4 d;
  d.x = ((r0_4 ^ r1_1) | ~0x77777777u) - (~(r0_3 ^ r1_2) & 0x77777777u);
  d.y = ((r0_1 ^ X1 ^ r1_3 ^ r2_1) | ~0x77777777u) - (~r1_2 & 0x77777777u);
  d.z = (r2_31 | ~0x77777777u) - (~(X1 ^ r1_3) & 0x77777777u);
  d.w = ((r0_29 ^ r1_3) | ~0x77777777u) - (~(X0 ^ r1_2) & 0x77777777u);
  return as_int4(d ^ 0x88888888u);
}

// Expands 4 signed-nibble dwords `s4_vec` (each holding 8 signed two's-complement nibbles `v` in
// [-7..+7]) into 8 `int32` dwords holding even/odd `16 * v` signed bytes for zero-shuffle `dp4a`.
inline int8 xt_s4_to_i8_even_odd(int4 s4_vec) {
  const uint4 u = (uint4)(as_uint(s4_vec.s0), as_uint(s4_vec.s1), as_uint(s4_vec.s2),
                          as_uint(s4_vec.s3));
  const uint4 ev = (u << 4) & 0xF0F0F0F0u;
  const uint4 od = u & 0xF0F0F0F0u;
  return as_int8((uint8)(ev.x, od.x, ev.y, od.y, ev.z, od.z, ev.w, od.w));
}

inline int8 xt30_unpack_i8_vnni(uint X0, uint X1, uint X2) {
  return xt_s4_to_i8_even_odd(xt30_unpack_i4(X0, X1, X2));
}

inline int8 xt40_unpack_i8_vnni(uint X0, uint X1, uint X2, uint X3) {
  const uint r0_28 = rotate(X0, 28u);
  const uint r0_29 = rotate(X0, 29u);
  const uint r1_28 = rotate(X1, 28u);
  const uint r1_29 = rotate(X1, 29u);
  const uint r1_31 = rotate(X1, 31u);
  const uint r2_27 = rotate(X2, 27u);
  const uint r2_28 = rotate(X2, 28u);
  const uint r2_30 = rotate(X2, 30u);
  const uint r2_31 = rotate(X2, 31u);
  const uint r3_4 = rotate(X3, 4u);
  const uint r3_8 = rotate(X3, 8u);
  const uint r3_27 = rotate(X3, 27u);
  const uint r3_30 = rotate(X3, 30u);
  uint8 N;
  N.s0 = (r0_29 & 0x0F0F0F0Fu) + ((r3_4 ^ r3_8) & 0x0F0F0F0Fu) + 0x71717171u;
  N.s1 = ((X0 ^ r3_4) & 0x0F0F0F0Fu) + ((r0_28 ^ r0_29) & 0x0F0F0F0Fu) + 0x71717171u;
  N.s2 = (X0 & 0x0F0F0F0Fu) + ((r0_28 ^ X1) & 0x0F0F0F0Fu) + 0x71717171u;
  N.s3 = ((r0_28 ^ r1_31 ^ X1) & 0x0F0F0F0Fu) + ((r1_28 ^ X1) & 0x0F0F0F0Fu) + 0x71717171u;
  N.s4 = (X1 & 0x0F0F0F0Fu) + ((r1_29 ^ r2_28) & 0x0F0F0F0Fu) + 0x71717171u;
  N.s5 = ((r2_30 ^ r2_31) & 0x0F0F0F0Fu) + (r2_27 & 0x0F0F0F0Fu) + 0x71717171u;
  N.s6 = (r2_31 & 0x0F0F0F0Fu) + ((r1_31 ^ X3) & 0x0F0F0F0Fu) + 0x71717171u;
  N.s7 = ((r2_31 ^ r3_27) & 0x0F0F0F0Fu) + (r3_30 & 0x0F0F0F0Fu) + 0x71717171u;
  return as_int8(N ^ 0x80808080u);
}

inline int8 xt50_unpack_i8_vnni(uint X0, uint X1, uint X2, uint X3, uint X4) {
  const uint r0_1 = rotate(X0, 1u);
  const uint r0_30 = rotate(X0, 30u);
  const uint r0_31 = rotate(X0, 31u);
  const uint r1_1 = rotate(X1, 1u);
  const uint r1_29 = rotate(X1, 29u);
  const uint r2_28 = rotate(X2, 28u);
  const uint r2_29 = rotate(X2, 29u);
  const uint r2_31 = rotate(X2, 31u);
  const uint r3_25 = rotate(X3, 25u);
  const uint r3_27 = rotate(X3, 27u);
  const uint r3_29 = rotate(X3, 29u);
  const uint r4_4 = rotate(X4, 4u);
  const uint r4_5 = rotate(X4, 5u);
  const uint r4_7 = rotate(X4, 7u);
  const uint r4_31 = rotate(X4, 31u);
  uint8 N;
  N.s0 = ((r0_31 ^ r4_7) & 0x1F1F1F1Fu) + (r0_30 & 0x1F1F1F1Fu) + 0x61616161u;
  N.s1 = ((r4_4 ^ r4_5) & 0x1F1F1F1Fu) + ((r0_1 ^ r4_5) & 0x1F1F1F1Fu) + 0x61616161u;
  N.s2 = (r1_1 & 0x1F1F1F1Fu) + (r0_1 & 0x1F1F1F1Fu) + 0x61616161u;
  N.s3 = (r2_29 & 0x1F1F1F1Fu) + ((X1 ^ r1_1) & 0x1F1F1F1Fu) + 0x61616161u;
  N.s4 = ((r1_29 ^ r2_29) & 0x1F1F1F1Fu) + ((r2_28 ^ r2_29) & 0x1F1F1F1Fu) + 0x61616161u;
  N.s5 = (r3_27 & 0x1F1F1F1Fu) + (r2_31 & 0x1F1F1F1Fu) + 0x61616161u;
  N.s6 = (r3_25 & 0x1F1F1F1Fu) + (r3_29 & 0x1F1F1F1Fu) + 0x61616161u;
  N.s7 = ((r3_27 ^ r4_31) & 0x1F1F1F1Fu) + (X4 & 0x1F1F1F1Fu) + 0x61616161u;
  return as_int8(N ^ 0x80808080u);
}

// ============================================================================
// 2. Per-Row Natural Activation Quantizers (`int8` and exact 16-bit `(hi, lo)`)
//    Zero IGC 2.43 `shuffle_xor(4)` usage (uses `sub_group_reduce_max` + SLM).
// ============================================================================

XT_NOSPILL XT_SG8 __attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xt_quant_x_i8(__global const float* restrict A,
                            __global uint* restrict X_i8,
                            __global float* restrict Sx,
                            uint M,
                            uint K) {
  __local uint lrow_max[32];
  const uint m = get_group_id(1);
  if (m >= M) return;

  const uint lid = get_local_id(0);
  const uint sg = get_sub_group_id();
  const uint ln = get_sub_group_local_id();
  const uint vec4_cnt = K >> 2;
  __global const float* row_ptr = A + (ulong)m * (ulong)K;

  uint local_mb = 0u;
  __attribute__((opencl_unroll_hint(1)))
  for (uint v4 = lid; v4 < vec4_cnt; v4 += 256u) {
    const uint4 u = XT_LD_U4((__global const uint4*)(row_ptr + (ulong)v4 * 4ul));
    const uint m01 = max(u.x & 0x7FFFFFFFu, u.y & 0x7FFFFFFFu);
    const uint m23 = max(u.z & 0x7FFFFFFFu, u.w & 0x7FFFFFFFu);
    local_mb = max(local_mb, max(m01, m23));
  }
  const uint sg_mb = sub_group_reduce_max(local_mb);
  if (ln == 0u) lrow_max[sg] = sg_mb;
  barrier(CLK_LOCAL_MEM_FENCE);

  uint row_mb = 0u;
  for (uint s = 0u; s < 32u; ++s) row_mb = max(row_mb, lrow_max[s]);

  const uint bad = (row_mb >= XT_ABS_INF) ? 1u : 0u;
  const float mx = fmax(as_float(row_mb), XT_TINY);
  const float inv_q = (bad != 0u || row_mb == 0u) ? 0.0f : (127.0f / mx);

  __global uint* dst_row = X_i8 + (ulong)m * (ulong)vec4_cnt;
  __attribute__((opencl_unroll_hint(1)))
  for (uint v4 = lid; v4 < vec4_cnt; v4 += 256u) {
    const float4 fv = as_float4(XT_LD_U4((__global const uint4*)(row_ptr + (ulong)v4 * 4ul)));
    const float4 sc_v = (bad != 0u) ? (float4)(0.0f) : (fv * inv_q);
    dst_row[v4] = as_uint(convert_char4_sat_rte(sc_v));
  }
  if (lid == 0u) {
    Sx[m] = (bad != 0u) ? NAN : ((row_mb == 0u) ? 0.0f : (mx * (1.0f / 127.0f)));
  }
}

#define XT_SPLIT_I16_BYTE(A16, HI_OUT, LO_OUT) \
  const int _lo_##HI_OUT = ((A16) & 255) - (((A16) & 128) << 1); \
  const uchar LO_OUT = (uchar)_lo_##HI_OUT; \
  const uchar HI_OUT = (uchar)(((A16) - _lo_##HI_OUT) >> 8)

XT_NOSPILL XT_SG8 __attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xt_quant_x_i16(__global const float* restrict A,
                             __global uint* restrict X_hi_i8,
                             __global uint* restrict X_lo_i8,
                             __global float* restrict Sx,
                             uint M,
                             uint K) {
  __local uint lrow_max[32];
  const uint m = get_group_id(1);
  if (m >= M) return;

  const uint lid = get_local_id(0);
  const uint sg = get_sub_group_id();
  const uint ln = get_sub_group_local_id();
  const uint vec4_cnt = K >> 2;
  __global const float* row_ptr = A + (ulong)m * (ulong)K;

  uint local_mb = 0u;
  __attribute__((opencl_unroll_hint(1)))
  for (uint v4 = lid; v4 < vec4_cnt; v4 += 256u) {
    const uint4 u = XT_LD_U4((__global const uint4*)(row_ptr + (ulong)v4 * 4ul));
    const uint m01 = max(u.x & 0x7FFFFFFFu, u.y & 0x7FFFFFFFu);
    const uint m23 = max(u.z & 0x7FFFFFFFu, u.w & 0x7FFFFFFFu);
    local_mb = max(local_mb, max(m01, m23));
  }
  const uint sg_mb = sub_group_reduce_max(local_mb);
  if (ln == 0u) lrow_max[sg] = sg_mb;
  barrier(CLK_LOCAL_MEM_FENCE);

  uint row_mb = 0u;
  for (uint s = 0u; s < 32u; ++s) row_mb = max(row_mb, lrow_max[s]);

  const uint bad = (row_mb >= XT_ABS_INF) ? 1u : 0u;
  const float mx = fmax(as_float(row_mb), XT_TINY);
  const float inv_q = (bad != 0u || row_mb == 0u) ? 0.0f : (XT_QMAX_I16 / mx);

  __global uint* dst_hi = X_hi_i8 + (ulong)m * (ulong)vec4_cnt;
  __global uint* dst_lo = X_lo_i8 + (ulong)m * (ulong)vec4_cnt;
  __attribute__((opencl_unroll_hint(1)))
  for (uint v4 = lid; v4 < vec4_cnt; v4 += 256u) {
    const float4 fv = as_float4(XT_LD_U4((__global const uint4*)(row_ptr + (ulong)v4 * 4ul)));
    const int4 a16 = (bad != 0u || row_mb == 0u) ? (int4)(0) : convert_int4_rte(fv * inv_q);
    XT_SPLIT_I16_BYTE(a16.s0, h0, l0);
    XT_SPLIT_I16_BYTE(a16.s1, h1, l1);
    XT_SPLIT_I16_BYTE(a16.s2, h2, l2);
    XT_SPLIT_I16_BYTE(a16.s3, h3, l3);
    dst_hi[v4] = as_uint((uchar4)(h0, h1, h2, h3));
    dst_lo[v4] = as_uint((uchar4)(l0, l1, l2, l3));
  }
  if (lid == 0u) {
    Sx[m] = (bad != 0u) ? NAN : ((row_mb == 0u) ? 0.0f : (mx * (1.0f / XT_QMAX_I16)));
  }
}

// ============================================================================
// 3. Dense `XT` Kernels:
//    - `dense_xt_simt_dp4a_m1` (`2100 MHz` pure SIMT `dp4a`, 0 `dpas`, Bug C7)
//    - `dense_xt_dpas_{m1,m4,m8,m16}` (SG=8 XMX `:s4 :b` & `:b :b`, `zp == 0`)
// ============================================================================

inline int xt_dp4a_tile32(int8 w8, __local const uint* xp) {
  return dot_4x8packed_ss_int(as_uint(w8.s0), xp[0]) +
         dot_4x8packed_ss_int(as_uint(w8.s1), xp[1]) +
         dot_4x8packed_ss_int(as_uint(w8.s2), xp[2]) +
         dot_4x8packed_ss_int(as_uint(w8.s3), xp[3]) +
         dot_4x8packed_ss_int(as_uint(w8.s4), xp[4]) +
         dot_4x8packed_ss_int(as_uint(w8.s5), xp[5]) +
         dot_4x8packed_ss_int(as_uint(w8.s6), xp[6]) +
         dot_4x8packed_ss_int(as_uint(w8.s7), xp[7]);
}

XT_NOSPILL XT_SG8 __attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void dense_xt_simt_dp4a_m1(__global const uint* restrict W_pay,
                                    __global const ushort* restrict W_sc,
                                    __global const uint* restrict X_hi,
                                    __global const uint* restrict X_lo,
                                    __global const float* restrict Sx,
                                    __global float* restrict C,
                                    uint N,
                                    uint tiles_a,
                                    uint rate_a,
                                    uint tiles_b,
                                    uint rate_b,
                                    uint seg_b_off_u32,
                                    uint band_stride_u32,
                                    uint has_x_lo,
                                    float beta) {
  __local uint slm_hi[2][32];
  __local uint slm_lo[2][32];

  const uint lid = get_local_id(0);
  const uint sg = get_sub_group_id();
  const uint ln = get_sub_group_local_id();
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb = get_group_id(0) * 16u + sg;
  const bool valid_nb = (nb < nb_cnt);
  const uint row = nb * 8u + ln;
  __global const uint* band_base =
      W_pay + (valid_nb ? ((ulong)nb * (ulong)band_stride_u32) : 0ul);

  uint ping = 0u;
  float total_dot = 0.0f;

  __attribute__((opencl_unroll_hint(1)))
  for (uint seg = 0u; seg < 2u; ++seg) {
    const uint seg_tiles = (seg == 0u) ? tiles_a : tiles_b;
    if (seg_tiles == 0u) continue;
    const uint seg_rate = (seg == 0u) ? rate_a : rate_b;
    const uint tile_base = (seg == 0u) ? 0u : tiles_a;
    const bool is_nibble = (seg_rate == XT_RATE_XT25 || seg_rate == XT_RATE_XT30);
    __global const uint* w_ptr = band_base + ((seg == 0u) ? 0u : seg_b_off_u32);

    int acc_hi = 0;
    int acc_lo = 0;
    const uint n_steps = (seg_tiles + 3u) >> 2;

    __attribute__((opencl_unroll_hint(1)))
    for (uint step = 0u; step < n_steps; ++step) {
      const uint cbuf = (ping++) & 1u;
      const uint t0 = tile_base + step * 4u;
      const uint cur_tiles = min(4u, (tile_base + seg_tiles) - t0);

      // First 16 threads cooperatively stage up to 4 tiles (`32` uint32s = 128 B), permuting
      // pairs `(x0, x1) -> (xe, xo)` once in SLM for nibble codes (`XT25`, `XT30`).
      if (lid < 16u) {
        const uint pair_idx = lid;
        const uint u_off = t0 * 8u + pair_idx * 2u;
        const bool in_range = (pair_idx < cur_tiles * 4u);
        const uint xh0 = in_range ? XT_LD_U32(X_hi + u_off) : 0u;
        const uint xh1 = in_range ? XT_LD_U32(X_hi + u_off + 1u) : 0u;
        if (is_nibble) {
          const uchar4 c0 = as_uchar4(xh0), c1 = as_uchar4(xh1);
          slm_hi[cbuf][pair_idx * 2u + 0u] = as_uint((uchar4)(c0.x, c0.z, c1.x, c1.z));
          slm_hi[cbuf][pair_idx * 2u + 1u] = as_uint((uchar4)(c0.y, c0.w, c1.y, c1.w));
        } else {
          slm_hi[cbuf][pair_idx * 2u + 0u] = xh0;
          slm_hi[cbuf][pair_idx * 2u + 1u] = xh1;
        }
        if (has_x_lo != 0u) {
          const uint xl0 = in_range ? XT_LD_U32(X_lo + u_off) : 0u;
          const uint xl1 = in_range ? XT_LD_U32(X_lo + u_off + 1u) : 0u;
          if (is_nibble) {
            const uchar4 d0 = as_uchar4(xl0), d1 = as_uchar4(xl1);
            slm_lo[cbuf][pair_idx * 2u + 0u] = as_uint((uchar4)(d0.x, d0.z, d1.x, d1.z));
            slm_lo[cbuf][pair_idx * 2u + 1u] = as_uint((uchar4)(d0.y, d0.w, d1.y, d1.w));
          } else {
            slm_lo[cbuf][pair_idx * 2u + 0u] = xl0;
            slm_lo[cbuf][pair_idx * 2u + 1u] = xl1;
          }
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);

      if (valid_nb) {
        if (seg_rate == XT_RATE_XT25) {
          if (cur_tiles == 4u) {
            const uint8 p0 = intel_sub_group_block_read8(w_ptr);
            const uint2 p1 = intel_sub_group_block_read2(w_ptr + 64u);
            w_ptr += 80u;
            const int8 s0 = xt25_unpack_i4(p0.s0, p0.s1, p0.s2, p0.s3, p0.s4);
            const int8 w_t0 = xt_s4_to_i8_even_odd((int4)(s0.s0, s0.s1, s0.s2, s0.s3));
            const int8 w_t1 = xt_s4_to_i8_even_odd((int4)(s0.s4, s0.s5, s0.s6, s0.s7));
            acc_hi += xt_dp4a_tile32(w_t0, &slm_hi[cbuf][0]) +
                      xt_dp4a_tile32(w_t1, &slm_hi[cbuf][8]);
            if (has_x_lo != 0u) {
              acc_lo += xt_dp4a_tile32(w_t0, &slm_lo[cbuf][0]) +
                        xt_dp4a_tile32(w_t1, &slm_lo[cbuf][8]);
            }
            const int8 s1 = xt25_unpack_i4(p0.s5, p0.s6, p0.s7, p1.x, p1.y);
            const int8 w_t2 = xt_s4_to_i8_even_odd((int4)(s1.s0, s1.s1, s1.s2, s1.s3));
            const int8 w_t3 = xt_s4_to_i8_even_odd((int4)(s1.s4, s1.s5, s1.s6, s1.s7));
            acc_hi += xt_dp4a_tile32(w_t2, &slm_hi[cbuf][16]) +
                      xt_dp4a_tile32(w_t3, &slm_hi[cbuf][24]);
            if (has_x_lo != 0u) {
              acc_lo += xt_dp4a_tile32(w_t2, &slm_lo[cbuf][16]) +
                        xt_dp4a_tile32(w_t3, &slm_lo[cbuf][24]);
            }
          } else {
            // Single 64-col XT2.5 ring tail (cur_tiles == 2):
            const uint4 p0 = intel_sub_group_block_read4(w_ptr);
            const uint p1 = intel_sub_group_block_read(w_ptr + 32u);
            w_ptr += 40u;
            const int8 s0 = xt25_unpack_i4(p0.x, p0.y, p0.z, p0.w, p1);
            const int8 w_t0 = xt_s4_to_i8_even_odd((int4)(s0.s0, s0.s1, s0.s2, s0.s3));
            const int8 w_t1 = xt_s4_to_i8_even_odd((int4)(s0.s4, s0.s5, s0.s6, s0.s7));
            acc_hi += xt_dp4a_tile32(w_t0, &slm_hi[cbuf][0]) +
                      xt_dp4a_tile32(w_t1, &slm_hi[cbuf][8]);
            if (has_x_lo != 0u) {
              acc_lo += xt_dp4a_tile32(w_t0, &slm_lo[cbuf][0]) +
                        xt_dp4a_tile32(w_t1, &slm_lo[cbuf][8]);
            }
          }
        } else if (seg_rate == XT_RATE_XT30) {
          for (uint lt = 0u; lt < cur_tiles; ++lt, w_ptr += 24u) {
            const uint2 p0 = intel_sub_group_block_read2(w_ptr);
            const uint p1 = intel_sub_group_block_read(w_ptr + 16u);
            const int8 w8 = xt30_unpack_i8_vnni(p0.x, p0.y, p1);
            acc_hi += xt_dp4a_tile32(w8, &slm_hi[cbuf][lt * 8u]);
            if (has_x_lo != 0u) acc_lo += xt_dp4a_tile32(w8, &slm_lo[cbuf][lt * 8u]);
          }
        } else if (seg_rate == XT_RATE_XT40) {
          for (uint lt = 0u; lt < cur_tiles; ++lt, w_ptr += 32u) {
            const uint4 p0 = intel_sub_group_block_read4(w_ptr);
            const int8 w8 = xt40_unpack_i8_vnni(p0.x, p0.y, p0.z, p0.w);
            acc_hi += xt_dp4a_tile32(w8, &slm_hi[cbuf][lt * 8u]);
            if (has_x_lo != 0u) acc_lo += xt_dp4a_tile32(w8, &slm_lo[cbuf][lt * 8u]);
          }
        } else {
          for (uint lt = 0u; lt < cur_tiles; ++lt, w_ptr += 40u) {
            const uint4 p0 = intel_sub_group_block_read4(w_ptr);
            const uint p1 = intel_sub_group_block_read(w_ptr + 32u);
            const int8 w8 = xt50_unpack_i8_vnni(p0.x, p0.y, p0.z, p0.w, p1);
            acc_hi += xt_dp4a_tile32(w8, &slm_hi[cbuf][lt * 8u]);
            if (has_x_lo != 0u) acc_lo += xt_dp4a_tile32(w8, &slm_lo[cbuf][lt * 8u]);
          }
        }
      }
    }

    const float raw_acc = (has_x_lo != 0u)
                              ? fma(convert_float(acc_hi), 256.0f, convert_float(acc_lo))
                              : convert_float(acc_hi);
    const float nib_scale = is_nibble ? 0.0625f : 1.0f;
    total_dot = fma(raw_acc, xt_rate_c_unit(seg_rate) * nib_scale, total_dot);
  }

  if (valid_nb) {
    const float sx0 = as_float(XT_LD_U32((__global const uint*)Sx));
    const float s_row = (row < N) ? xt_f16_bits_to_f32(W_sc[row]) : 0.0f;
    const float y = total_dot * s_row * sx0;
    __global float* dst = C + nb * 8u;
    if (nb * 8u + 8u <= N && beta == 0.0f && XT_IS_ALIGNED16(dst)) {
      intel_sub_group_block_write((__global uint*)dst, as_uint(y));
    } else if (row < N) {
      C[row] = (beta != 0.0f) ? fma(beta, C[row], y) : y;
    }
  }
}

// Shared DPAS tile-accumulation step macros for BM = 1, 4, 8, 16 (zero `Xsum` arrays, `zp == 0`).
#define XT_DPAS_TILE_I4_1(LT, W4) \
  { \
    const int _ah = as_int(intel_sub_group_block_read(&slm_hi[cbuf][(LT) * 8u])); \
    acc_hi = intel_sub_group_i8_i4_matrix_mad_k32(_ah, (W4), acc_hi); \
    if (has_x_lo != 0u) { \
      const int _al = as_int(intel_sub_group_block_read(&slm_lo[cbuf][(LT) * 8u])); \
      acc_lo = intel_sub_group_i8_i4_matrix_mad_k32(_al, (W4), acc_lo); \
    } \
  }

#define XT_DPAS_TILE_I8_1(LT, W8) \
  { \
    const int _ah = as_int(intel_sub_group_block_read(&slm_hi[cbuf][(LT) * 8u])); \
    acc_hi = intel_sub_group_i8_i8_matrix_mad_k32(_ah, (W8), acc_hi); \
    if (has_x_lo != 0u) { \
      const int _al = as_int(intel_sub_group_block_read(&slm_lo[cbuf][(LT) * 8u])); \
      acc_lo = intel_sub_group_i8_i8_matrix_mad_k32(_al, (W8), acc_lo); \
    } \
  }

#define XT_DPAS_TILE_I4_4(LT, W4) \
  { \
    const int4 _ah = as_int4(intel_sub_group_block_read4(&slm_hi[cbuf][(LT) * 32u])); \
    acc_hi = intel_sub_group_i8_i4_matrix_mad_k32(_ah, (W4), acc_hi); \
    if (has_x_lo != 0u) { \
      const int4 _al = as_int4(intel_sub_group_block_read4(&slm_lo[cbuf][(LT) * 32u])); \
      acc_lo = intel_sub_group_i8_i4_matrix_mad_k32(_al, (W4), acc_lo); \
    } \
  }

#define XT_DPAS_TILE_I8_4(LT, W8) \
  { \
    const int4 _ah = as_int4(intel_sub_group_block_read4(&slm_hi[cbuf][(LT) * 32u])); \
    acc_hi = intel_sub_group_i8_i8_matrix_mad_k32(_ah, (W8), acc_hi); \
    if (has_x_lo != 0u) { \
      const int4 _al = as_int4(intel_sub_group_block_read4(&slm_lo[cbuf][(LT) * 32u])); \
      acc_lo = intel_sub_group_i8_i8_matrix_mad_k32(_al, (W8), acc_lo); \
    } \
  }

#define XT_DPAS_TILE_I4_8(LT, W4) \
  { \
    const int8 _ah = as_int8(intel_sub_group_block_read8(&slm_hi[cbuf][(LT) * 64u])); \
    acc_hi = intel_sub_group_i8_i4_matrix_mad_k32(_ah, (W4), acc_hi); \
    if (has_x_lo != 0u) { \
      const int8 _al = as_int8(intel_sub_group_block_read8(&slm_lo[cbuf][(LT) * 64u])); \
      acc_lo = intel_sub_group_i8_i4_matrix_mad_k32(_al, (W4), acc_lo); \
    } \
  }

#define XT_DPAS_TILE_I8_8(LT, W8) \
  { \
    const int8 _ah = as_int8(intel_sub_group_block_read8(&slm_hi[cbuf][(LT) * 64u])); \
    acc_hi = intel_sub_group_i8_i8_matrix_mad_k32(_ah, (W8), acc_hi); \
    if (has_x_lo != 0u) { \
      const int8 _al = as_int8(intel_sub_group_block_read8(&slm_lo[cbuf][(LT) * 64u])); \
      acc_lo = intel_sub_group_i8_i8_matrix_mad_k32(_al, (W8), acc_lo); \
    } \
  }

#define XT_DPAS_TILE_I4_16(LT, W4) \
  { \
    const int8 _ah0 = as_int8(intel_sub_group_block_read8(&slm_hi[cbuf][((LT) * 2u + 0u) * 64u])); \
    acc0_hi = intel_sub_group_i8_i4_matrix_mad_k32(_ah0, (W4), acc0_hi); \
    if (m_cnt > 8u) { \
      const int8 _ah1 = as_int8(intel_sub_group_block_read8(&slm_hi[cbuf][((LT) * 2u + 1u) * 64u])); \
      acc1_hi = intel_sub_group_i8_i4_matrix_mad_k32(_ah1, (W4), acc1_hi); \
    } \
    if (has_x_lo != 0u) { \
      const int8 _al0 = as_int8(intel_sub_group_block_read8(&slm_lo[cbuf][((LT) * 2u + 0u) * 64u])); \
      acc0_lo = intel_sub_group_i8_i4_matrix_mad_k32(_al0, (W4), acc0_lo); \
      if (m_cnt > 8u) { \
        const int8 _al1 = as_int8(intel_sub_group_block_read8(&slm_lo[cbuf][((LT) * 2u + 1u) * 64u])); \
        acc1_lo = intel_sub_group_i8_i4_matrix_mad_k32(_al1, (W4), acc1_lo); \
      } \
    } \
  }

#define XT_DPAS_TILE_I8_16(LT, W8) \
  { \
    const int8 _ah0 = as_int8(intel_sub_group_block_read8(&slm_hi[cbuf][((LT) * 2u + 0u) * 64u])); \
    acc0_hi = intel_sub_group_i8_i8_matrix_mad_k32(_ah0, (W8), acc0_hi); \
    if (m_cnt > 8u) { \
      const int8 _ah1 = as_int8(intel_sub_group_block_read8(&slm_hi[cbuf][((LT) * 2u + 1u) * 64u])); \
      acc1_hi = intel_sub_group_i8_i8_matrix_mad_k32(_ah1, (W8), acc1_hi); \
    } \
    if (has_x_lo != 0u) { \
      const int8 _al0 = as_int8(intel_sub_group_block_read8(&slm_lo[cbuf][((LT) * 2u + 0u) * 64u])); \
      acc0_lo = intel_sub_group_i8_i8_matrix_mad_k32(_al0, (W8), acc0_lo); \
      if (m_cnt > 8u) { \
        const int8 _al1 = as_int8(intel_sub_group_block_read8(&slm_lo[cbuf][((LT) * 2u + 1u) * 64u])); \
        acc1_lo = intel_sub_group_i8_i8_matrix_mad_k32(_al1, (W8), acc1_lo); \
      } \
    } \
  }

#define XT_DPAS_STEP_DISPATCH(BM) \
  if (seg_rate == XT_RATE_XT25) { \
    if (cur_tiles == 4u) { \
      const uint8 _p0 = intel_sub_group_block_read8(w_ptr); \
      const uint2 _p1 = intel_sub_group_block_read2(w_ptr + 64u); \
      w_ptr += 80u; \
      const int8 _s0 = xt25_unpack_i4(_p0.s0, _p0.s1, _p0.s2, _p0.s3, _p0.s4); \
      XT_DPAS_TILE_I4_##BM(0u, (int4)(_s0.s0, _s0.s1, _s0.s2, _s0.s3)) \
      XT_DPAS_TILE_I4_##BM(1u, (int4)(_s0.s4, _s0.s5, _s0.s6, _s0.s7)) \
      const int8 _s1 = xt25_unpack_i4(_p0.s5, _p0.s6, _p0.s7, _p1.x, _p1.y); \
      XT_DPAS_TILE_I4_##BM(2u, (int4)(_s1.s0, _s1.s1, _s1.s2, _s1.s3)) \
      XT_DPAS_TILE_I4_##BM(3u, (int4)(_s1.s4, _s1.s5, _s1.s6, _s1.s7)) \
    } else { \
      const uint4 _p0 = intel_sub_group_block_read4(w_ptr); \
      const uint _p1 = intel_sub_group_block_read(w_ptr + 32u); \
      w_ptr += 40u; \
      const int8 _s0 = xt25_unpack_i4(_p0.x, _p0.y, _p0.z, _p0.w, _p1); \
      XT_DPAS_TILE_I4_##BM(0u, (int4)(_s0.s0, _s0.s1, _s0.s2, _s0.s3)) \
      XT_DPAS_TILE_I4_##BM(1u, (int4)(_s0.s4, _s0.s5, _s0.s6, _s0.s7)) \
    } \
  } else if (seg_rate == XT_RATE_XT30) { \
    if (cur_tiles >= 2u) { \
      const uint4 _p0 = intel_sub_group_block_read4(w_ptr); \
      const uint2 _p1 = intel_sub_group_block_read2(w_ptr + 32u); \
      w_ptr += 48u; \
      XT_DPAS_TILE_I4_##BM(0u, xt30_unpack_i4(_p0.x, _p0.y, _p0.z)) \
      XT_DPAS_TILE_I4_##BM(1u, xt30_unpack_i4(_p0.w, _p1.x, _p1.y)) \
    } \
    if (cur_tiles == 4u) { \
      const uint4 _p0 = intel_sub_group_block_read4(w_ptr); \
      const uint2 _p1 = intel_sub_group_block_read2(w_ptr + 32u); \
      w_ptr += 48u; \
      XT_DPAS_TILE_I4_##BM(2u, xt30_unpack_i4(_p0.x, _p0.y, _p0.z)) \
      XT_DPAS_TILE_I4_##BM(3u, xt30_unpack_i4(_p0.w, _p1.x, _p1.y)) \
    } else if ((cur_tiles & 1u) != 0u) { \
      const uint _lt = cur_tiles - 1u; \
      const uint2 _p0 = intel_sub_group_block_read2(w_ptr); \
      const uint _p1 = intel_sub_group_block_read(w_ptr + 16u); \
      w_ptr += 24u; \
      XT_DPAS_TILE_I4_##BM(_lt, xt30_unpack_i4(_p0.x, _p0.y, _p1)) \
    } \
  } else if (seg_rate == XT_RATE_XT40) { \
    if (cur_tiles >= 2u) { \
      const uint8 _p0 = intel_sub_group_block_read8(w_ptr); \
      w_ptr += 64u; \
      XT_DPAS_TILE_I8_##BM(0u, xt40_unpack_i8_vnni(_p0.s0, _p0.s1, _p0.s2, _p0.s3)) \
      XT_DPAS_TILE_I8_##BM(1u, xt40_unpack_i8_vnni(_p0.s4, _p0.s5, _p0.s6, _p0.s7)) \
    } \
    if (cur_tiles == 4u) { \
      const uint8 _p0 = intel_sub_group_block_read8(w_ptr); \
      w_ptr += 64u; \
      XT_DPAS_TILE_I8_##BM(2u, xt40_unpack_i8_vnni(_p0.s0, _p0.s1, _p0.s2, _p0.s3)) \
      XT_DPAS_TILE_I8_##BM(3u, xt40_unpack_i8_vnni(_p0.s4, _p0.s5, _p0.s6, _p0.s7)) \
    } else if ((cur_tiles & 1u) != 0u) { \
      const uint _lt = cur_tiles - 1u; \
      const uint4 _p0 = intel_sub_group_block_read4(w_ptr); \
      w_ptr += 32u; \
      XT_DPAS_TILE_I8_##BM(_lt, xt40_unpack_i8_vnni(_p0.x, _p0.y, _p0.z, _p0.w)) \
    } \
  } else { \
    if (cur_tiles >= 2u) { \
      const uint8 _p0 = intel_sub_group_block_read8(w_ptr); \
      const uint2 _p1 = intel_sub_group_block_read2(w_ptr + 64u); \
      w_ptr += 80u; \
      XT_DPAS_TILE_I8_##BM(0u, xt50_unpack_i8_vnni(_p0.s0, _p0.s1, _p0.s2, _p0.s3, _p0.s4)) \
      XT_DPAS_TILE_I8_##BM(1u, xt50_unpack_i8_vnni(_p0.s5, _p0.s6, _p0.s7, _p1.x, _p1.y)) \
    } \
    if (cur_tiles == 4u) { \
      const uint8 _p0 = intel_sub_group_block_read8(w_ptr); \
      const uint2 _p1 = intel_sub_group_block_read2(w_ptr + 64u); \
      w_ptr += 80u; \
      XT_DPAS_TILE_I8_##BM(2u, xt50_unpack_i8_vnni(_p0.s0, _p0.s1, _p0.s2, _p0.s3, _p0.s4)) \
      XT_DPAS_TILE_I8_##BM(3u, xt50_unpack_i8_vnni(_p0.s5, _p0.s6, _p0.s7, _p1.x, _p1.y)) \
    } else if ((cur_tiles & 1u) != 0u) { \
      const uint _lt = cur_tiles - 1u; \
      const uint4 _p0 = intel_sub_group_block_read4(w_ptr); \
      const uint _p1 = intel_sub_group_block_read(w_ptr + 32u); \
      w_ptr += 40u; \
      XT_DPAS_TILE_I8_##BM(_lt, xt50_unpack_i8_vnni(_p0.x, _p0.y, _p0.z, _p0.w, _p1)) \
    } \
  }

#define XT_STORE_ROW_FP32(M_IDX, Y_VAL) \
  if ((M_IDX) < M) { \
    __global float* _cr = C + (ulong)(M_IDX) * (ulong)N; \
    __global float* _dst = _cr + nb * 8u; \
    if (full_nb && beta == 0.0f && (N & 3u) == 0u && XT_IS_ALIGNED16(_dst)) { \
      intel_sub_group_block_write((__global uint*)_dst, as_uint(Y_VAL)); \
    } else if (row < N) { \
      _cr[row] = (beta != 0.0f) ? fma(beta, _cr[row], (Y_VAL)) : (Y_VAL); \
    } \
  }

XT_NOSPILL XT_SG8 __attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void dense_xt_dpas_m1(__global const uint* restrict W_pay,
                               __global const ushort* restrict W_sc,
                               __global const uint* restrict X_hi,
                               __global const uint* restrict X_lo,
                               __global const float* restrict Sx,
                               __global float* restrict C,
                               uint N,
                               uint tiles_a,
                               uint rate_a,
                               uint tiles_b,
                               uint rate_b,
                               uint seg_b_off_u32,
                               uint band_stride_u32,
                               uint has_x_lo,
                               float beta) {
  __local uint slm_hi[2][32];
  __local uint slm_lo[2][32];

  const uint lid = get_local_id(0);
  const uint sg = get_sub_group_id();
  const uint ln = get_sub_group_local_id();
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb = get_group_id(0) * 16u + sg;
  const bool valid_nb = (nb < nb_cnt);
  const uint row = nb * 8u + ln;
  __global const uint* band_base =
      W_pay + (valid_nb ? ((ulong)nb * (ulong)band_stride_u32) : 0ul);

  uint ping = 0u;
  float total_dot = 0.0f;

  __attribute__((opencl_unroll_hint(1)))
  for (uint seg = 0u; seg < 2u; ++seg) {
    const uint seg_tiles = (seg == 0u) ? tiles_a : tiles_b;
    if (seg_tiles == 0u) continue;
    const uint seg_rate = (seg == 0u) ? rate_a : rate_b;
    const uint tile_base = (seg == 0u) ? 0u : tiles_a;
    __global const uint* w_ptr = band_base + ((seg == 0u) ? 0u : seg_b_off_u32);

    int acc_hi = 0;
    int acc_lo = 0;
    const uint n_steps = (seg_tiles + 3u) >> 2;
    __attribute__((opencl_unroll_hint(1)))
    for (uint step = 0u; step < n_steps; ++step) {
      const uint cbuf = (ping++) & 1u;
      const uint t0 = tile_base + step * 4u;
      const uint cur_tiles = min(4u, (tile_base + seg_tiles) - t0);
      if (lid < 32u) {
        const bool in_r = (lid < cur_tiles * 8u);
        slm_hi[cbuf][lid] = in_r ? XT_LD_U32(X_hi + t0 * 8u + lid) : 0u;
        if (has_x_lo != 0u) {
          slm_lo[cbuf][lid] = in_r ? XT_LD_U32(X_lo + t0 * 8u + lid) : 0u;
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      if (valid_nb) {
        XT_DPAS_STEP_DISPATCH(1)
      }
    }
    const float raw_acc = (has_x_lo != 0u)
                              ? fma(convert_float(acc_hi), 256.0f, convert_float(acc_lo))
                              : convert_float(acc_hi);
    total_dot = fma(raw_acc, xt_rate_c_unit(seg_rate), total_dot);
  }

  if (valid_nb) {
    const float sx0 = as_float(XT_LD_U32((__global const uint*)Sx));
    const float s_row = (row < N) ? xt_f16_bits_to_f32(W_sc[row]) : 0.0f;
    const float y = total_dot * s_row * sx0;
    __global float* dst = C + nb * 8u;
    if (nb * 8u + 8u <= N && beta == 0.0f && XT_IS_ALIGNED16(dst)) {
      intel_sub_group_block_write((__global uint*)dst, as_uint(y));
    } else if (row < N) {
      C[row] = (beta != 0.0f) ? fma(beta, C[row], y) : y;
    }
  }
}

XT_NOSPILL XT_SG8 __attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void dense_xt_dpas_m4(__global const uint* restrict W_pay,
                               __global const ushort* restrict W_sc,
                               __global const uint* restrict X_hi,
                               __global const uint* restrict X_lo,
                               __global const float* restrict Sx,
                               __global float* restrict C,
                               uint M,
                               uint N,
                               uint tiles_a,
                               uint rate_a,
                               uint tiles_b,
                               uint rate_b,
                               uint seg_b_off_u32,
                               uint band_stride_u32,
                               uint has_x_lo,
                               float beta) {
  __local uint slm_hi[2][128];
  __local uint slm_lo[2][128];

  const uint lid = get_local_id(0);
  const uint sg = get_sub_group_id();
  const uint ln = get_sub_group_local_id();
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb = get_group_id(0) * 16u + sg;
  const bool valid_nb = (nb < nb_cnt);
  const bool full_nb = (nb * 8u + 8u <= N);
  const uint row = nb * 8u + ln;
  const uint total_tiles = tiles_a + tiles_b;
  const ulong x_row_u32 = (ulong)total_tiles * 8ul;
  __global const uint* band_base =
      W_pay + (valid_nb ? ((ulong)nb * (ulong)band_stride_u32) : 0ul);

  uint ping = 0u;
  float4 y_acc = (float4)(0.0f);

  __attribute__((opencl_unroll_hint(1)))
  for (uint seg = 0u; seg < 2u; ++seg) {
    const uint seg_tiles = (seg == 0u) ? tiles_a : tiles_b;
    if (seg_tiles == 0u) continue;
    const uint seg_rate = (seg == 0u) ? rate_a : rate_b;
    const uint tile_base = (seg == 0u) ? 0u : tiles_a;
    __global const uint* w_ptr = band_base + ((seg == 0u) ? 0u : seg_b_off_u32);

    int4 acc_hi = (int4)(0);
    int4 acc_lo = (int4)(0);
    const uint n_steps = (seg_tiles + 3u) >> 2;
    __attribute__((opencl_unroll_hint(1)))
    for (uint step = 0u; step < n_steps; ++step) {
      const uint cbuf = (ping++) & 1u;
      const uint t0 = tile_base + step * 4u;
      const uint cur_tiles = min(4u, (tile_base + seg_tiles) - t0);

      // 128 threads load 4 tiles x 4 rows x 8 uint32s = 128 uint32s (1 load/thread!).
      const uint lt = lid >> 5;
      const uint rm = (lid >> 3) & 3u;
      const uint u = lid & 7u;
      const bool valid_x = (lt < cur_tiles && rm < M);
      const ulong x_idx = (ulong)rm * x_row_u32 + (ulong)(t0 + lt) * 8ul + (ulong)u;
      slm_hi[cbuf][lid] = valid_x ? XT_LD_U32(X_hi + x_idx) : 0u;
      if (has_x_lo != 0u) {
        slm_lo[cbuf][lid] = valid_x ? XT_LD_U32(X_lo + x_idx) : 0u;
      }
      barrier(CLK_LOCAL_MEM_FENCE);

      if (valid_nb) {
        XT_DPAS_STEP_DISPATCH(4)
      }
    }

    const float4 raw4 = (has_x_lo != 0u)
                            ? fma(convert_float4(acc_hi), (float4)(256.0f), convert_float4(acc_lo))
                            : convert_float4(acc_hi);
    y_acc = fma(raw4, (float4)(xt_rate_c_unit(seg_rate)), y_acc);
  }

  if (valid_nb) {
    const float s_row = (row < N) ? xt_f16_bits_to_f32(W_sc[row]) : 0.0f;
    const float sx0 = (0u < M) ? as_float(XT_LD_U32((__global const uint*)(Sx + 0u))) : 0.0f;
    const float sx1 = (1u < M) ? as_float(XT_LD_U32((__global const uint*)(Sx + 1u))) : 0.0f;
    const float sx2 = (2u < M) ? as_float(XT_LD_U32((__global const uint*)(Sx + 2u))) : 0.0f;
    const float sx3 = (3u < M) ? as_float(XT_LD_U32((__global const uint*)(Sx + 3u))) : 0.0f;
    const float4 y = y_acc * (float4)(sx0, sx1, sx2, sx3) * s_row;
    XT_STORE_ROW_FP32(0u, y.x)
    XT_STORE_ROW_FP32(1u, y.y)
    XT_STORE_ROW_FP32(2u, y.z)
    XT_STORE_ROW_FP32(3u, y.w)
  }
}

XT_NOSPILL XT_SG8 __attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void dense_xt_dpas_m8(__global const uint* restrict W_pay,
                               __global const ushort* restrict W_sc,
                               __global const uint* restrict X_hi,
                               __global const uint* restrict X_lo,
                               __global const float* restrict Sx,
                               __global float* restrict C,
                               uint M,
                               uint N,
                               uint tiles_a,
                               uint rate_a,
                               uint tiles_b,
                               uint rate_b,
                               uint seg_b_off_u32,
                               uint band_stride_u32,
                               uint has_x_lo,
                               float beta) {
  __local uint slm_hi[2][256];
  __local uint slm_lo[2][256];

  const uint lid = get_local_id(0);
  const uint sg = get_sub_group_id();
  const uint ln = get_sub_group_local_id();
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb = get_group_id(0) * 16u + sg;
  const bool valid_nb = (nb < nb_cnt);
  const bool full_nb = (nb * 8u + 8u <= N);
  const uint row = nb * 8u + ln;
  const uint total_tiles = tiles_a + tiles_b;
  const ulong x_row_u32 = (ulong)total_tiles * 8ul;
  __global const uint* band_base =
      W_pay + (valid_nb ? ((ulong)nb * (ulong)band_stride_u32) : 0ul);

  uint ping = 0u;
  float8 y_acc = (float8)(0.0f);

  __attribute__((opencl_unroll_hint(1)))
  for (uint seg = 0u; seg < 2u; ++seg) {
    const uint seg_tiles = (seg == 0u) ? tiles_a : tiles_b;
    if (seg_tiles == 0u) continue;
    const uint seg_rate = (seg == 0u) ? rate_a : rate_b;
    const uint tile_base = (seg == 0u) ? 0u : tiles_a;
    __global const uint* w_ptr = band_base + ((seg == 0u) ? 0u : seg_b_off_u32);

    int8 acc_hi = (int8)(0);
    int8 acc_lo = (int8)(0);
    const uint n_steps = (seg_tiles + 3u) >> 2;
    __attribute__((opencl_unroll_hint(1)))
    for (uint step = 0u; step < n_steps; ++step) {
      const uint cbuf = (ping++) & 1u;
      const uint t0 = tile_base + step * 4u;
      const uint cur_tiles = min(4u, (tile_base + seg_tiles) - t0);

      for (uint pass = 0u; pass < 2u; ++pass) {
        const uint idx = lid + pass * 128u;
        const uint lt = idx >> 6;
        const uint rm = (idx >> 3) & 7u;
        const uint u = idx & 7u;
        const bool valid_x = (lt < cur_tiles && rm < M);
        const ulong x_idx = (ulong)rm * x_row_u32 + (ulong)(t0 + lt) * 8ul + (ulong)u;
        slm_hi[cbuf][idx] = valid_x ? XT_LD_U32(X_hi + x_idx) : 0u;
        if (has_x_lo != 0u) {
          slm_lo[cbuf][idx] = valid_x ? XT_LD_U32(X_lo + x_idx) : 0u;
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);

      if (valid_nb) {
        XT_DPAS_STEP_DISPATCH(8)
      }
    }

    const float8 raw8 = (has_x_lo != 0u)
                            ? fma(convert_float8(acc_hi), (float8)(256.0f), convert_float8(acc_lo))
                            : convert_float8(acc_hi);
    y_acc = fma(raw8, (float8)(xt_rate_c_unit(seg_rate)), y_acc);
  }

  if (valid_nb) {
    const float s_row = (row < N) ? xt_f16_bits_to_f32(W_sc[row]) : 0.0f;
    const float8 sx = (float8)(
        (0u < M) ? as_float(XT_LD_U32((__global const uint*)(Sx + 0u))) : 0.0f,
        (1u < M) ? as_float(XT_LD_U32((__global const uint*)(Sx + 1u))) : 0.0f,
        (2u < M) ? as_float(XT_LD_U32((__global const uint*)(Sx + 2u))) : 0.0f,
        (3u < M) ? as_float(XT_LD_U32((__global const uint*)(Sx + 3u))) : 0.0f,
        (4u < M) ? as_float(XT_LD_U32((__global const uint*)(Sx + 4u))) : 0.0f,
        (5u < M) ? as_float(XT_LD_U32((__global const uint*)(Sx + 5u))) : 0.0f,
        (6u < M) ? as_float(XT_LD_U32((__global const uint*)(Sx + 6u))) : 0.0f,
        (7u < M) ? as_float(XT_LD_U32((__global const uint*)(Sx + 7u))) : 0.0f);
    const float8 y = y_acc * sx * s_row;
    XT_STORE_ROW_FP32(0u, y.s0)
    XT_STORE_ROW_FP32(1u, y.s1)
    XT_STORE_ROW_FP32(2u, y.s2)
    XT_STORE_ROW_FP32(3u, y.s3)
    XT_STORE_ROW_FP32(4u, y.s4)
    XT_STORE_ROW_FP32(5u, y.s5)
    XT_STORE_ROW_FP32(6u, y.s6)
    XT_STORE_ROW_FP32(7u, y.s7)
  }
}

XT_NOSPILL XT_SG8 __attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void dense_xt_dpas_m16(__global const uint* restrict W_pay,
                                __global const ushort* restrict W_sc,
                                __global const uint* restrict X_hi,
                                __global const uint* restrict X_lo,
                                __global const float* restrict Sx,
                                __global float* restrict C,
                                uint M,
                                uint N,
                                uint tiles_a,
                                uint rate_a,
                                uint tiles_b,
                                uint rate_b,
                                uint seg_b_off_u32,
                                uint band_stride_u32,
                                uint has_x_lo,
                                float beta) {
  __local uint slm_hi[2][512];
  __local uint slm_lo[2][512];

  const uint m0 = get_group_id(1) * 16u;
  if (m0 >= M) return;
  const uint m_cnt = min(16u, M - m0);

  const uint lid = get_local_id(0);
  const uint sg = get_sub_group_id();
  const uint ln = get_sub_group_local_id();
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb = get_group_id(0) * 16u + sg;
  const bool valid_nb = (nb < nb_cnt);
  const bool full_nb = (nb * 8u + 8u <= N);
  const uint row = nb * 8u + ln;
  const uint total_tiles = tiles_a + tiles_b;
  const ulong x_row_u32 = (ulong)total_tiles * 8ul;
  __global const uint* band_base =
      W_pay + (valid_nb ? ((ulong)nb * (ulong)band_stride_u32) : 0ul);

  uint ping = 0u;
  float8 y0_acc = (float8)(0.0f);
  float8 y1_acc = (float8)(0.0f);

  __attribute__((opencl_unroll_hint(1)))
  for (uint seg = 0u; seg < 2u; ++seg) {
    const uint seg_tiles = (seg == 0u) ? tiles_a : tiles_b;
    if (seg_tiles == 0u) continue;
    const uint seg_rate = (seg == 0u) ? rate_a : rate_b;
    const uint tile_base = (seg == 0u) ? 0u : tiles_a;
    __global const uint* w_ptr = band_base + ((seg == 0u) ? 0u : seg_b_off_u32);

    int8 acc0_hi = (int8)(0), acc0_lo = (int8)(0);
    int8 acc1_hi = (int8)(0), acc1_lo = (int8)(0);
    const uint n_steps = (seg_tiles + 3u) >> 2;

    __attribute__((opencl_unroll_hint(1)))
    for (uint step = 0u; step < n_steps; ++step) {
      const uint cbuf = (ping++) & 1u;
      const uint t0 = tile_base + step * 4u;
      const uint cur_tiles = min(4u, (tile_base + seg_tiles) - t0);

      for (uint pass = 0u; pass < 4u; ++pass) {
        const uint idx = lid + pass * 128u;
        const uint lt = idx >> 7;
        const uint half_m = (idx >> 6) & 1u;
        const uint rm_local = (idx >> 3) & 7u;
        const uint u = idx & 7u;
        const uint rm = m0 + half_m * 8u + rm_local;
        const bool valid_x = (lt < cur_tiles && rm < M);
        const ulong x_idx = (ulong)rm * x_row_u32 + (ulong)(t0 + lt) * 8ul + (ulong)u;
        slm_hi[cbuf][idx] = valid_x ? XT_LD_U32(X_hi + x_idx) : 0u;
        if (has_x_lo != 0u) {
          slm_lo[cbuf][idx] = valid_x ? XT_LD_U32(X_lo + x_idx) : 0u;
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);

      if (valid_nb) {
        XT_DPAS_STEP_DISPATCH(16)
      }
    }

    const float c_u = xt_rate_c_unit(seg_rate);
    const float8 raw0 = (has_x_lo != 0u)
                            ? fma(convert_float8(acc0_hi), (float8)(256.0f), convert_float8(acc0_lo))
                            : convert_float8(acc0_hi);
    y0_acc = fma(raw0, (float8)(c_u), y0_acc);
    if (m_cnt > 8u) {
      const float8 raw1 = (has_x_lo != 0u)
                              ? fma(convert_float8(acc1_hi), (float8)(256.0f),
                                    convert_float8(acc1_lo))
                              : convert_float8(acc1_hi);
      y1_acc = fma(raw1, (float8)(c_u), y1_acc);
    }
  }

  if (valid_nb) {
    const float s_row = (row < N) ? xt_f16_bits_to_f32(W_sc[row]) : 0.0f;
    const float8 sx0 = (float8)(
        (m0 + 0u < M) ? as_float(XT_LD_U32((__global const uint*)(Sx + m0 + 0u))) : 0.0f,
        (m0 + 1u < M) ? as_float(XT_LD_U32((__global const uint*)(Sx + m0 + 1u))) : 0.0f,
        (m0 + 2u < M) ? as_float(XT_LD_U32((__global const uint*)(Sx + m0 + 2u))) : 0.0f,
        (m0 + 3u < M) ? as_float(XT_LD_U32((__global const uint*)(Sx + m0 + 3u))) : 0.0f,
        (m0 + 4u < M) ? as_float(XT_LD_U32((__global const uint*)(Sx + m0 + 4u))) : 0.0f,
        (m0 + 5u < M) ? as_float(XT_LD_U32((__global const uint*)(Sx + m0 + 5u))) : 0.0f,
        (m0 + 6u < M) ? as_float(XT_LD_U32((__global const uint*)(Sx + m0 + 6u))) : 0.0f,
        (m0 + 7u < M) ? as_float(XT_LD_U32((__global const uint*)(Sx + m0 + 7u))) : 0.0f);
    const float8 y0 = y0_acc * sx0 * s_row;
    XT_STORE_ROW_FP32(m0 + 0u, y0.s0)
    XT_STORE_ROW_FP32(m0 + 1u, y0.s1)
    XT_STORE_ROW_FP32(m0 + 2u, y0.s2)
    XT_STORE_ROW_FP32(m0 + 3u, y0.s3)
    XT_STORE_ROW_FP32(m0 + 4u, y0.s4)
    XT_STORE_ROW_FP32(m0 + 5u, y0.s5)
    XT_STORE_ROW_FP32(m0 + 6u, y0.s6)
    XT_STORE_ROW_FP32(m0 + 7u, y0.s7)

    if (m_cnt > 8u) {
      const float8 sx1 = (float8)(
          (m0 + 8u < M) ? as_float(XT_LD_U32((__global const uint*)(Sx + m0 + 8u))) : 0.0f,
          (m0 + 9u < M) ? as_float(XT_LD_U32((__global const uint*)(Sx + m0 + 9u))) : 0.0f,
          (m0 + 10u < M) ? as_float(XT_LD_U32((__global const uint*)(Sx + m0 + 10u))) : 0.0f,
          (m0 + 11u < M) ? as_float(XT_LD_U32((__global const uint*)(Sx + m0 + 11u))) : 0.0f,
          (m0 + 12u < M) ? as_float(XT_LD_U32((__global const uint*)(Sx + m0 + 12u))) : 0.0f,
          (m0 + 13u < M) ? as_float(XT_LD_U32((__global const uint*)(Sx + m0 + 13u))) : 0.0f,
          (m0 + 14u < M) ? as_float(XT_LD_U32((__global const uint*)(Sx + m0 + 14u))) : 0.0f,
          (m0 + 15u < M) ? as_float(XT_LD_U32((__global const uint*)(Sx + m0 + 15u))) : 0.0f);
      const float8 y1 = y1_acc * sx1 * s_row;
      XT_STORE_ROW_FP32(m0 + 8u, y1.s0)
      XT_STORE_ROW_FP32(m0 + 9u, y1.s1)
      XT_STORE_ROW_FP32(m0 + 10u, y1.s2)
      XT_STORE_ROW_FP32(m0 + 11u, y1.s3)
      XT_STORE_ROW_FP32(m0 + 12u, y1.s4)
      XT_STORE_ROW_FP32(m0 + 13u, y1.s5)
      XT_STORE_ROW_FP32(m0 + 14u, y1.s6)
      XT_STORE_ROW_FP32(m0 + 15u, y1.s7)
    }
  }
}

// ============================================================================
// 4. Routed-Expert MoE `XT3.0` Kernels:
//    - `xt_moe_build_expert_union`: 0-atomic deterministic ascending-ID union for any M >= 1
//    - `moe_xt30_build_tasks` + `moe_xt30_quarter_simt_dp4a`: M = 1..7 @ 2100 MHz (0 dpas)
//    - `moe_xt30_dpas_{gate_up,down}`: M = 8..16 & prefill M > 16 (`dpas :s4 :b`, `zp == 0`)
//    - `moe_xt30_fused_reduce`: 0-atomic weighted partial-sum reduction
// ============================================================================

XT_NOSPILL XT_SG8 __attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xt_moe_build_expert_union(__global const uint* restrict expert_ids,
                                        __global const float* restrict expert_weights,
                                        uint M,
                                        uint top_k,
                                        uint num_experts,
                                        uint budget,
                                        uint write_budgeted_weights,
                                        __global uint* restrict uniq,
                                        __global uint* restrict poff,
                                        __global uint* restrict pcnt,
                                        __global uint* restrict tok_ids,
                                        __global uint* restrict inv_pair_pos,
                                        __global float* restrict budgeted_weights,
                                        __global uint* restrict nuniq_out) {
  __local uint l_cnt[512];
  __local uint l_off[512];
  __local uchar l_keep[512];

  const uint lid = get_local_id(0);
  const uint ne = min(num_experts, 512u);
  const uint pairs = M * top_k;
  const bool budgeted = (budget > 0u && write_budgeted_weights != 0u);

  for (uint e = lid; e < 512u; e += 256u) {
    l_cnt[e] = 0u;
    l_keep[e] = budgeted ? 0u : 1u;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Deterministic per-expert hit count (each expert `e` owned by one thread `lid`, 0 atomics).
  for (uint e = lid; e < ne; e += 256u) {
    uint c = 0u;
    __attribute__((opencl_unroll_hint(1)))
    for (uint p = 0u; p < pairs; ++p) {
      if (XT_LD_U32(expert_ids + p) == e) ++c;
    }
    l_cnt[e] = c;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  if (budgeted) {
    // Pin all valid root-row (m = 0) experts unconditionally, then fill remaining budget by count.
    for (uint s = lid; s < top_k; s += 256u) {
      const uint e = XT_LD_U32(expert_ids + s);
      if (e < ne) l_keep[e] = 1u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid == 0u) {
      uint kept = 0u;
      for (uint e = 0u; e < ne; ++e) {
        if (l_keep[e] != 0u && l_cnt[e] > 0u) ++kept;
      }
      while (kept < budget) {
        uint best_c = 0u;
        uint best_e = 512u;
        for (uint e = 0u; e < ne; ++e) {
          if (l_keep[e] == 0u && l_cnt[e] > best_c) {
            best_c = l_cnt[e];
            best_e = e;
          }
        }
        if (best_e >= ne || best_c == 0u) break;
        l_keep[best_e] = 1u;
        ++kept;
      }
      for (uint e = 0u; e < ne; ++e) {
        if (l_keep[e] == 0u) l_cnt[e] = 0u;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  if (lid == 0u) {
    uint nu = 0u;
    uint off = 0u;
    for (uint e = 0u; e < ne; ++e) {
      const uint c = l_cnt[e];
      l_off[e] = off;
      if (c > 0u) {
        uniq[nu] = e;
        poff[nu] = off;
        pcnt[nu] = c;
        ++nu;
        off += c;
      }
    }
    nuniq_out[0] = nu;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Initialize dropped/invalid pair positions to 0xFFFFFFFFu, then scatter surviving pairs in
  // deterministic ascending `p` order.
  for (uint p = lid; p < pairs; p += 256u) {
    const uint e = XT_LD_U32(expert_ids + p);
    if (e >= ne || l_cnt[e] == 0u) inv_pair_pos[p] = 0xFFFFFFFFu;
  }
  for (uint e = lid; e < ne; e += 256u) {
    if (l_cnt[e] == 0u) continue;
    uint cur = l_off[e];
    __attribute__((opencl_unroll_hint(1)))
    for (uint p = 0u; p < pairs; ++p) {
      if (XT_LD_U32(expert_ids + p) == e) {
        tok_ids[cur] = p / top_k;
        inv_pair_pos[p] = cur;
        ++cur;
      }
    }
  }

  if (budgeted) {
    for (uint m = lid; m < M; m += 256u) {
      const uint base = m * top_k;
      float wsum = 0.0f;
      for (uint s = 0u; s < top_k; ++s) {
        const uint e = XT_LD_U32(expert_ids + base + s);
        if (e < ne && l_keep[e] != 0u) {
          wsum += as_float(XT_LD_U32((__global const uint*)(expert_weights + base + s)));
        }
      }
      const float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
      for (uint s = 0u; s < top_k; ++s) {
        const uint e = XT_LD_U32(expert_ids + base + s);
        const float w = as_float(XT_LD_U32((__global const uint*)(expert_weights + base + s)));
        budgeted_weights[base + s] = (e < ne && l_keep[e] != 0u) ? (w * inv_w) : 0.0f;
      }
    }
  }
}

XT_NOSPILL XT_SG8 __attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void moe_xt30_build_tasks(__global const uint* restrict uniq,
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
  const uint nu = min(XT_LD_U32(nuniq), 512u);

  for (uint u = lid; u < 512u; u += 256u) {
    nch[u] = (u < nu) ? ((XT_LD_U32(pcnt + u) + 3u) >> 2) : 0u;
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
    const uint e = XT_LD_U32(uniq + u);
    const uint p0 = XT_LD_U32(poff + u);
    const uint total = XT_LD_U32(pcnt + u);
    const uint nc = nch[u];
    for (uint ch = 0u; ch < nc; ++ch) {
      const uint jb = ch * 4u;
      const uint cnt = min(4u, total - jb);
      const uint p_base = p0 + jb;
      uint tok = XT_LD_U32(tok_ids + p_base) & 255u;
      if (cnt > 1u) tok |= (XT_LD_U32(tok_ids + p_base + 1u) & 255u) << 8;
      if (cnt > 2u) tok |= (XT_LD_U32(tok_ids + p_base + 2u) & 255u) << 16;
      if (cnt > 3u) tok |= (XT_LD_U32(tok_ids + p_base + 3u) & 255u) << 24;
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

#define XT_MOE_GU_TOK(ACC_HI, ACC_LO, MIDX) \
  { \
    __local const uint* _xh = XL_hi + (MIDX) * 512u + tile_off * 8u; \
    (ACC_HI) += xt_dp4a_tile32(w0, _xh) + xt_dp4a_tile32(w1, _xh + 8u); \
    if (has_x_lo != 0u) { \
      __local const uint* _xl = XL_lo + (MIDX) * 512u + tile_off * 8u; \
      (ACC_LO) += xt_dp4a_tile32(w0, _xl) + xt_dp4a_tile32(w1, _xl + 8u); \
    } \
  }

#define XT_MOE_GU_STEP_1 XT_MOE_GU_TOK(ah0, al0, 0u)
#define XT_MOE_GU_STEP_2 XT_MOE_GU_STEP_1 XT_MOE_GU_TOK(ah1, al1, 1u)
#define XT_MOE_GU_STEP_3 XT_MOE_GU_STEP_2 XT_MOE_GU_TOK(ah2, al2, 2u)
#define XT_MOE_GU_STEP_4 XT_MOE_GU_STEP_3 XT_MOE_GU_TOK(ah3, al3, 3u)

#define XT_MOE_GU_FIN_ONE(AH, AL, MIDX) \
  { \
    const float _raw = (has_x_lo != 0u) ? fma(convert_float(AH), 256.0f, convert_float(AL)) \
                                        : convert_float(AH); \
    S_gu[(sg * 4u + (MIDX)) * 8u + ln] = _raw * row_unit_sc * SL[MIDX]; \
  }

#define XT_MOE_GU_FIN_1 XT_MOE_GU_FIN_ONE(ah0, al0, 0u)
#define XT_MOE_GU_FIN_2 XT_MOE_GU_FIN_1 XT_MOE_GU_FIN_ONE(ah1, al1, 1u)
#define XT_MOE_GU_FIN_3 XT_MOE_GU_FIN_2 XT_MOE_GU_FIN_ONE(ah2, al2, 2u)
#define XT_MOE_GU_FIN_4 XT_MOE_GU_FIN_3 XT_MOE_GU_FIN_ONE(ah3, al3, 3u)

#define XT_MOE_STAGE1(N) \
  { \
    int ah0 = 0, ah1 = 0, ah2 = 0, ah3 = 0; \
    int al0 = 0, al1 = 0, al2 = 0, al3 = 0; \
    (void)ah1; (void)ah2; (void)ah3; (void)al1; (void)al2; (void)al3; \
    __attribute__((opencl_unroll_hint(1))) \
    for (uint r = 0u; r < 16u; ++r, p1 += 48u) { \
      const uint4 p0 = intel_sub_group_block_read4(p1); \
      const uint2 p1w = intel_sub_group_block_read2(p1 + 32u); \
      const int8 w0 = xt30_unpack_i8_vnni(p0.x, p0.y, p0.z); \
      const int8 w1 = xt30_unpack_i8_vnni(p0.w, p1w.x, p1w.y); \
      const uint tile_off = seg * 32u + r * 2u; \
      XT_MOE_GU_STEP_##N \
    } \
    XT_MOE_GU_FIN_##N \
  }

// Sign-extended nibble `K` (`0..7`) of signed `int` word `SW` (`v in [-7..+7]`):
#define XT_SNIB_F32(SW, K) convert_float((((int)(SW)) << (28 - (K) * 4)) >> 28)

#define XT_MOE_DN_TOK8(ACC_F, MIDX, KBLK) \
  { \
    __local const float* _hq = hp + (MIDX) * XT_MOE_PH + (KBLK) * 8u; \
    (ACC_F) = fma(u0, _hq[0], (ACC_F)); \
    (ACC_F) = fma(u1, _hq[1], (ACC_F)); \
    (ACC_F) = fma(u2, _hq[2], (ACC_F)); \
    (ACC_F) = fma(u3, _hq[3], (ACC_F)); \
    (ACC_F) = fma(u4, _hq[4], (ACC_F)); \
    (ACC_F) = fma(u5, _hq[5], (ACC_F)); \
    (ACC_F) = fma(u6, _hq[6], (ACC_F)); \
    (ACC_F) = fma(u7, _hq[7], (ACC_F)); \
  }

#define XT_MOE_DN_D8_1(KBLK) XT_MOE_DN_TOK8(acc0, 0u, KBLK)
#define XT_MOE_DN_D8_2(KBLK) XT_MOE_DN_D8_1(KBLK) XT_MOE_DN_TOK8(acc1, 1u, KBLK)
#define XT_MOE_DN_D8_3(KBLK) XT_MOE_DN_D8_2(KBLK) XT_MOE_DN_TOK8(acc2, 2u, KBLK)
#define XT_MOE_DN_D8_4(KBLK) XT_MOE_DN_D8_3(KBLK) XT_MOE_DN_TOK8(acc3, 3u, KBLK)

#define XT_MOE_DN_W8(N, SWORD, KBLK) \
  { \
    const float u0 = XT_SNIB_F32(SWORD, 0), u1 = XT_SNIB_F32(SWORD, 1); \
    const float u2 = XT_SNIB_F32(SWORD, 2), u3 = XT_SNIB_F32(SWORD, 3); \
    const float u4 = XT_SNIB_F32(SWORD, 4), u5 = XT_SNIB_F32(SWORD, 5); \
    const float u6 = XT_SNIB_F32(SWORD, 6), u7 = XT_SNIB_F32(SWORD, 7); \
    XT_MOE_DN_D8_##N(KBLK) \
  }

#define XT_MOE_DN_WRITE_ONE(MIDX, ACC_F) \
  intel_sub_group_block_write( \
      (__global uint*)(exp_out + (ulong)((p_out_base + (MIDX)) * num_parts + part) * 2048ul + \
                       rb * 8u), \
      as_uint((ACC_F) * dn_row_sc));

#define XT_MOE_DN_WRITE_1 XT_MOE_DN_WRITE_ONE(0u, acc0)
#define XT_MOE_DN_WRITE_2 XT_MOE_DN_WRITE_1 XT_MOE_DN_WRITE_ONE(1u, acc1)
#define XT_MOE_DN_WRITE_3 XT_MOE_DN_WRITE_2 XT_MOE_DN_WRITE_ONE(2u, acc2)
#define XT_MOE_DN_WRITE_4 XT_MOE_DN_WRITE_3 XT_MOE_DN_WRITE_ONE(3u, acc3)

#define XT_MOE_STAGE2(N) \
  { \
    for (uint j = 0u; j < 4u; ++j) { \
      const uint rb = sg * 4u + j; \
      const float dn_row_sc = xt_f16_bits_to_f32(dn_sc_ptr[rb * 8u + ln]) * XT30_C_UNIT; \
      __global const uint* dp1 = \
          (__global const uint*)W_dn + rb * dn_band_u32 + gd_base * 24u; \
      float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f; \
      (void)acc1; (void)acc2; (void)acc3; \
      for (uint gg = 0u; gg < gd_active; gg += 2u) { \
        const uint4 p0 = intel_sub_group_block_read4(dp1 + gg * 24u); \
        const uint2 p1w = intel_sub_group_block_read2(dp1 + gg * 24u + 32u); \
        const int4 v0 = xt30_unpack_i4(p0.x, p0.y, p0.z); \
        const int4 v1 = xt30_unpack_i4(p0.w, p1w.x, p1w.y); \
        { \
          __local const float* hp = H_mid + gg * 32u; \
          XT_MOE_DN_W8(N, v0.s0, 0) XT_MOE_DN_W8(N, v0.s1, 1) \
          XT_MOE_DN_W8(N, v0.s2, 2) XT_MOE_DN_W8(N, v0.s3, 3) \
        } \
        { \
          __local const float* hp = H_mid + gg * 32u + 32u; \
          XT_MOE_DN_W8(N, v1.s0, 0) XT_MOE_DN_W8(N, v1.s1, 1) \
          XT_MOE_DN_W8(N, v1.s2, 2) XT_MOE_DN_W8(N, v1.s3, 3) \
        } \
      } \
      XT_MOE_DN_WRITE_##N \
    } \
  }

XT_NOSPILL XT_SG8 __attribute__((reqd_work_group_size(512, 1, 1)))
__kernel void moe_xt30_quarter_simt_dp4a(__global const uchar* restrict Wg,
                                         __global const uchar* restrict Wu,
                                         __global const uchar* restrict Wd,
                                         ulong stride_g,
                                         ulong stride_u,
                                         ulong stride_d,
                                         __global const uint4* restrict T,
                                         __global const uint* restrict ntask_dev,
                                         __global const uint* restrict X_hi,
                                         __global const uint* restrict X_lo,
                                         __global const float* restrict Sx,
                                         __global float* restrict exp_out,
                                         uint inter_storage,
                                         uint inter_active,
                                         uint has_x_lo) {
  __local uint XL_hi[4 * 512];
  __local uint XL_lo[4 * 512];
  __local float SL[4];
  __local float S_gu[64 * 4 * 8];
  __local float H_mid[4 * 128];

  const uint id = (uint)get_group_id(0);
  if (id >= XT_LD_U32(ntask_dev)) return;

  const uint sg = get_sub_group_id();
  const uint ln = get_sub_group_local_id();
  const uint lid = sg * 8u + ln;

  const uint4 t = XT_LD_U4(T + id);
  const uint e = t.x;
  const uint part = t.y & 255u;
  const uint p_out_base = t.y >> 8;
  const uint n = t.z;
  const uint tok = t.w;

  const uint h_base = part * XT_MOE_PH;
  const uint ph_active = min(XT_MOE_PH, inter_active - h_base);
  const uint rb_active = ph_active >> 3;
  const uint gd_active = ph_active >> 5;
  const uint num_parts = (inter_active + XT_MOE_PH - 1u) >> 7;

  // XT3.0 plane sizes:
  //   gate/up [inter_storage, 2048]: band_u32 = 64 * 24 = 1536 u32 (6144 B), sc_off = (inter/8)*6144
  //   down    [2048, inter_storage]: rings = inter_storage / 32, band_u32 = align_up(rings*24, 16)
  const ulong gu_sc_off = (ulong)(inter_storage >> 3) * 6144ul;
  const uint dn_raw_u32 = (inter_storage >> 5) * 24u;
  const uint dn_band_u32 = (dn_raw_u32 + 15u) & ~15u;
  const ulong dn_sc_off = 256ul * (ulong)dn_band_u32 * 4ul;

  // Stage 0: Load up to 4 tokens' natural X_i8 into SLM, permuting `(x0, x1) -> (xe, xo)` once
  // per token (`lid < 256` handles 256 pairs = 512 uint32s) for zero-shuffle 2100 MHz `dp4a`.
  for (uint m = 0u; m < n; ++m) {
    const uint tk = (tok >> (8u * m)) & 255u;
    if (lid < 256u) {
      const ulong base_u = (ulong)tk * 512ul + (ulong)lid * 2ul;
      const uint xh0 = XT_LD_U32(X_hi + base_u);
      const uint xh1 = XT_LD_U32(X_hi + base_u + 1ul);
      const uchar4 c0 = as_uchar4(xh0), c1 = as_uchar4(xh1);
      XL_hi[m * 512u + lid * 2u + 0u] = as_uint((uchar4)(c0.x, c0.z, c1.x, c1.z));
      XL_hi[m * 512u + lid * 2u + 1u] = as_uint((uchar4)(c0.y, c0.w, c1.y, c1.w));
      if (has_x_lo != 0u) {
        const uint xl0 = XT_LD_U32(X_lo + base_u);
        const uint xl1 = XT_LD_U32(X_lo + base_u + 1ul);
        const uchar4 d0 = as_uchar4(xl0), d1 = as_uchar4(xl1);
        XL_lo[m * 512u + lid * 2u + 0u] = as_uint((uchar4)(d0.x, d0.z, d1.x, d1.z));
        XL_lo[m * 512u + lid * 2u + 1u] = as_uint((uchar4)(d0.y, d0.w, d1.y, d1.w));
      }
    }
    if (lid == 0u) {
      SL[m] = as_float(XT_LD_U32((__global const uint*)(Sx + tk)));
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Stage 1: gate & up projections (64 SGs = 32 row-blocks x 2 K-segments of 1024 cols).
  {
    const uint rb_gu = sg >> 1;
    const uint seg = sg & 1u;
    const uint is_up = (rb_gu >= 16u) ? 1u : 0u;
    const uint local_rb = is_up ? (rb_gu - 16u) : rb_gu;
    if (local_rb < rb_active) {
      __global const uchar* W_mat =
          is_up ? (Wu + (ulong)e * stride_u) : (Wg + (ulong)e * stride_g);
      const uint nb = part * 16u + local_rb;
      __global const uint* p1 = (__global const uint*)W_mat + nb * 1536u + seg * 768u;
      __global const ushort* gu_sc = (__global const ushort*)(W_mat + gu_sc_off);
      const float row_unit_sc =
          xt_f16_bits_to_f32(gu_sc[nb * 8u + ln]) * (XT30_C_UNIT * 0.0625f);
      if (n == 1u) {
        XT_MOE_STAGE1(1)
      } else if (n == 2u) {
        XT_MOE_STAGE1(2)
      } else if (n == 3u) {
        XT_MOE_STAGE1(3)
      } else {
        XT_MOE_STAGE1(4)
      }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Stage 1b: Pure FP32 SwiGLU `h = (g / (1 + exp(-g))) * u` (zero `HS` sum needed since `zp == 0`).
  {
    const uint g = sg >> 2;
    const uint m = sg & 3u;
    if (g < gd_active && m < n) {
      for (uint j = 0u; j < 4u; ++j) {
        const uint rb = g * 4u + j;
        const float gv =
            S_gu[((rb * 2u + 0u) * 4u + m) * 8u + ln] + S_gu[((rb * 2u + 1u) * 4u + m) * 8u + ln];
        const float uv = S_gu[(((16u + rb) * 2u + 0u) * 4u + m) * 8u + ln] +
                         S_gu[(((16u + rb) * 2u + 1u) * 4u + m) * 8u + ln];
        H_mid[m * XT_MOE_PH + rb * 8u + ln] = (gv * (1.0f / (1.0f + exp(-gv)))) * uv;
      }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Stage 2: Zero-point-free `XT3.0` down projection -> deterministic partial slot.
  {
    __global const uchar* W_dn = Wd + (ulong)e * stride_d;
    __global const ushort* dn_sc_ptr = (__global const ushort*)(W_dn + dn_sc_off);
    const uint gd_base = part * 4u;
    if (n == 1u) {
      XT_MOE_STAGE2(1)
    } else if (n == 2u) {
      XT_MOE_STAGE2(2)
    } else if (n == 3u) {
      XT_MOE_STAGE2(3)
    } else {
      XT_MOE_STAGE2(4)
    }
  }
}

// `moe_xt30_dpas_gate_up`: M = 8..16 & prefill M > 16 (`dpas.8x8 :s4 :b`, `zp == 0`).
// 16 SGs (`128` threads) = 8 row-blocks (64 rows of gate & up) x 2 K-slices (32 tiles/slice).
XT_NOSPILL XT_SG8 __attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void moe_xt30_dpas_gate_up(__global const uchar* restrict Wg,
                                    __global const uchar* restrict Wu,
                                    ulong stride_g,
                                    ulong stride_u,
                                    __global const uint* restrict uniq,
                                    __global const uint* restrict poff,
                                    __global const uint* restrict pcnt,
                                    __global const uint* restrict tok_ids,
                                    __global const uint* restrict nuniq,
                                    __global const uint* restrict X_hi,
                                    __global const uint* restrict X_lo,
                                    __global const float* restrict Sx,
                                    __global uint* restrict H_hi,
                                    __global uint* restrict H_lo,
                                    __global float* restrict H_sc,
                                    __global float* restrict H_mid_f32,
                                    uint inter_storage,
                                    uint inter_active,
                                    uint has_x_lo,
                                    uint write_h_f32) {
  __local uint slm_hi[2][256];  // [2][4 tiles * 8 tokens * 8 u32]
  __local uint slm_lo[2][256];
  __local float red_gu[16 * 128];  // 16 SGs * (float8 yg + float8 yu) * 8 lanes = 8 KiB
  __local uint lmx[8 * 8];
  __local uchar h_bytes_hi[8 * 64];
  __local uchar h_bytes_lo[8 * 64];

  const uint u = get_group_id(1);
  if (u >= XT_LD_U32(nuniq)) return;

  const uint lid = get_local_id(0);
  const uint sg = get_sub_group_id();
  const uint ln = get_sub_group_local_id();
  const uint nbl = sg >> 1;
  const uint ks = sg & 1u;
  const uint gx = get_group_id(0);
  const uint nb = gx * 8u + nbl;
  const uint gd64_cnt = inter_active >> 6;

  const uint e = XT_LD_U32(uniq + u);
  const uint p0 = XT_LD_U32(poff + u);
  const uint total = XT_LD_U32(pcnt + u);
  const ulong gu_sc_off = (ulong)(inter_storage >> 3) * 6144ul;

  uint ping = 0u;

  __attribute__((opencl_unroll_hint(1)))
  for (uint jb = 0u; jb < total; jb += 8u) {
    const uint cnt = min(8u, total - jb);
    int8 g_hi = (int8)(0), g_lo = (int8)(0);
    int8 u_hi = (int8)(0), u_lo = (int8)(0);

    __global const uchar* Wg_e = Wg + (ulong)e * stride_g;
    __global const uchar* Wu_e = Wu + (ulong)e * stride_u;
    __global const uint* pg = (__global const uint*)Wg_e + nb * 1536u + ks * 48u;
    __global const uint* pu = (__global const uint*)Wu_e + nb * 1536u + ks * 48u;

    // 64 tiles of 32 cols = 2048 cols; step 4 tiles (128 cols) per barrier -> 16 steps!
    // In each 4-tile step, `ks == 0` processes tiles `{0, 1}` (1st 2-ring pass) and `ks == 1`
    // processes tiles `{2, 3}` (2nd 2-ring pass) — both slices share the SAME staged 4 tiles!
    __attribute__((opencl_unroll_hint(1)))
    for (uint step = 0u; step < 16u; ++step) {
      const uint cbuf = (ping++) & 1u;
      const uint t0 = step * 4u;

      for (uint pass = 0u; pass < 2u; ++pass) {
        const uint idx = lid + pass * 128u;
        const uint lt = idx >> 6;
        const uint rm = (idx >> 3) & 7u;
        const uint lane_u = idx & 7u;
        if (rm < cnt) {
          const uint tk = XT_LD_U32(tok_ids + p0 + jb + rm);
          const ulong x_idx = (ulong)tk * 512ul + (ulong)(t0 + lt) * 8ul + (ulong)lane_u;
          slm_hi[cbuf][idx] = XT_LD_U32(X_hi + x_idx);
          if (has_x_lo != 0u) slm_lo[cbuf][idx] = XT_LD_U32(X_lo + x_idx);
        } else {
          slm_hi[cbuf][idx] = 0u;
          if (has_x_lo != 0u) slm_lo[cbuf][idx] = 0u;
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);

      const uint lt_base = ks * 2u;
      const int8 ah0 = as_int8(intel_sub_group_block_read8(&slm_hi[cbuf][(lt_base + 0u) * 64u]));
      const int8 ah1 = as_int8(intel_sub_group_block_read8(&slm_hi[cbuf][(lt_base + 1u) * 64u]));
      {
        const uint4 p0w = intel_sub_group_block_read4(pg);
        const uint2 p1w = intel_sub_group_block_read2(pg + 32u);
        const int4 w0 = xt30_unpack_i4(p0w.x, p0w.y, p0w.z);
        const int4 w1 = xt30_unpack_i4(p0w.w, p1w.x, p1w.y);
        g_hi = intel_sub_group_i8_i4_matrix_mad_k32(ah0, w0, g_hi);
        g_hi = intel_sub_group_i8_i4_matrix_mad_k32(ah1, w1, g_hi);
        if (has_x_lo != 0u) {
          const int8 al0 = as_int8(intel_sub_group_block_read8(&slm_lo[cbuf][(lt_base + 0u) * 64u]));
          const int8 al1 = as_int8(intel_sub_group_block_read8(&slm_lo[cbuf][(lt_base + 1u) * 64u]));
          g_lo = intel_sub_group_i8_i4_matrix_mad_k32(al0, w0, g_lo);
          g_lo = intel_sub_group_i8_i4_matrix_mad_k32(al1, w1, g_lo);
        }
      }
      {
        const uint4 p0w = intel_sub_group_block_read4(pu);
        const uint2 p1w = intel_sub_group_block_read2(pu + 32u);
        const int4 w0 = xt30_unpack_i4(p0w.x, p0w.y, p0w.z);
        const int4 w1 = xt30_unpack_i4(p0w.w, p1w.x, p1w.y);
        u_hi = intel_sub_group_i8_i4_matrix_mad_k32(ah0, w0, u_hi);
        u_hi = intel_sub_group_i8_i4_matrix_mad_k32(ah1, w1, u_hi);
        if (has_x_lo != 0u) {
          const int8 al0 = as_int8(intel_sub_group_block_read8(&slm_lo[cbuf][(lt_base + 0u) * 64u]));
          const int8 al1 = as_int8(intel_sub_group_block_read8(&slm_lo[cbuf][(lt_base + 1u) * 64u]));
          u_lo = intel_sub_group_i8_i4_matrix_mad_k32(al0, w0, u_lo);
          u_lo = intel_sub_group_i8_i4_matrix_mad_k32(al1, w1, u_lo);
        }
      }
      pg += 96u;
      pu += 96u;
    }

    const float sc_g =
        xt_f16_bits_to_f32(((__global const ushort*)(Wg_e + gu_sc_off))[nb * 8u + ln]) *
        XT30_C_UNIT;
    const float sc_u =
        xt_f16_bits_to_f32(((__global const ushort*)(Wu_e + gu_sc_off))[nb * 8u + ln]) *
        XT30_C_UNIT;
    const float8 yg_part =
        ((has_x_lo != 0u) ? fma(convert_float8(g_hi), (float8)(256.0f), convert_float8(g_lo))
                          : convert_float8(g_hi)) *
        sc_g;
    const float8 yu_part =
        ((has_x_lo != 0u) ? fma(convert_float8(u_hi), (float8)(256.0f), convert_float8(u_lo))
                          : convert_float8(u_hi)) *
        sc_u;

    __local uint* sg_red = (__local uint*)(red_gu + sg * 128u);
    intel_sub_group_block_write4(sg_red + 0u, as_uint4((float4)(yg_part.s0, yg_part.s1, yg_part.s2, yg_part.s3)));
    intel_sub_group_block_write4(sg_red + 32u, as_uint4((float4)(yg_part.s4, yg_part.s5, yg_part.s6, yg_part.s7)));
    intel_sub_group_block_write4(sg_red + 64u, as_uint4((float4)(yu_part.s0, yu_part.s1, yu_part.s2, yu_part.s3)));
    intel_sub_group_block_write4(sg_red + 96u, as_uint4((float4)(yu_part.s4, yu_part.s5, yu_part.s6, yu_part.s7)));
    barrier(CLK_LOCAL_MEM_FENCE);

    float8 h_val = (float8)(0.0f);
    if (ks == 0u) {
      __local const uint* peer = (__local const uint*)(red_gu + (sg + 1u) * 128u);
      const float4 pg0 = as_float4(intel_sub_group_block_read4(peer + 0u));
      const float4 pg1 = as_float4(intel_sub_group_block_read4(peer + 32u));
      const float4 pu0 = as_float4(intel_sub_group_block_read4(peer + 64u));
      const float4 pu1 = as_float4(intel_sub_group_block_read4(peer + 96u));
      const float8 sx = (float8)(
          (0u < cnt) ? as_float(XT_LD_U32((__global const uint*)(Sx + XT_LD_U32(tok_ids + p0 + jb + 0u)))) : 0.0f,
          (1u < cnt) ? as_float(XT_LD_U32((__global const uint*)(Sx + XT_LD_U32(tok_ids + p0 + jb + 1u)))) : 0.0f,
          (2u < cnt) ? as_float(XT_LD_U32((__global const uint*)(Sx + XT_LD_U32(tok_ids + p0 + jb + 2u)))) : 0.0f,
          (3u < cnt) ? as_float(XT_LD_U32((__global const uint*)(Sx + XT_LD_U32(tok_ids + p0 + jb + 3u)))) : 0.0f,
          (4u < cnt) ? as_float(XT_LD_U32((__global const uint*)(Sx + XT_LD_U32(tok_ids + p0 + jb + 4u)))) : 0.0f,
          (5u < cnt) ? as_float(XT_LD_U32((__global const uint*)(Sx + XT_LD_U32(tok_ids + p0 + jb + 5u)))) : 0.0f,
          (6u < cnt) ? as_float(XT_LD_U32((__global const uint*)(Sx + XT_LD_U32(tok_ids + p0 + jb + 6u)))) : 0.0f,
          (7u < cnt) ? as_float(XT_LD_U32((__global const uint*)(Sx + XT_LD_U32(tok_ids + p0 + jb + 7u)))) : 0.0f);
      const float8 g_tot =
          (yg_part + (float8)(pg0.x, pg0.y, pg0.z, pg0.w, pg1.x, pg1.y, pg1.z, pg1.w)) * sx;
      const float8 u_tot =
          (yu_part + (float8)(pu0.x, pu0.y, pu0.z, pu0.w, pu1.x, pu1.y, pu1.z, pu1.w)) * sx;
      h_val = (g_tot / ((float8)(1.0f) + exp(-g_tot))) * u_tot;

      if (write_h_f32 != 0u) {
        const uint col = gx * 64u + nbl * 8u + ln;
#define XT_HF32_WRITE_ONE(J) \
  if ((J) < cnt) H_mid_f32[(ulong)(p0 + jb + (J)) * 512ul + (ulong)col] = h_val.s##J;
        XT_HF32_WRITE_ONE(0) XT_HF32_WRITE_ONE(1) XT_HF32_WRITE_ONE(2) XT_HF32_WRITE_ONE(3)
        XT_HF32_WRITE_ONE(4) XT_HF32_WRITE_ONE(5) XT_HF32_WRITE_ONE(6) XT_HF32_WRITE_ONE(7)
#undef XT_HF32_WRITE_ONE
      } else {
#define XT_HMX_ONE(J) \
  { \
    const uint _v = sub_group_reduce_max(as_uint(h_val.s##J) & 0x7FFFFFFFu); \
    if (ln == 0u) lmx[nbl * 8u + (J)] = _v; \
  }
        XT_HMX_ONE(0) XT_HMX_ONE(1) XT_HMX_ONE(2) XT_HMX_ONE(3)
        XT_HMX_ONE(4) XT_HMX_ONE(5) XT_HMX_ONE(6) XT_HMX_ONE(7)
#undef XT_HMX_ONE
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (write_h_f32 == 0u) {
      if (ks == 0u) {
        const uint c64 = nbl * 8u + ln;
#define XT_HQUANT_ONE(J) \
  if ((J) < cnt) { \
    uint _mb = 0u; \
    for (uint _b = 0u; _b < 8u; ++_b) _mb = max(_mb, lmx[_b * 8u + (J)]); \
    const float _mx = fmax(as_float(_mb), XT_TINY); \
    const int _a16 = (_mb == 0u || _mb >= XT_ABS_INF) \
                         ? 0 \
                         : convert_int_rte(h_val.s##J * (XT_QMAX_I16 / _mx)); \
    XT_SPLIT_I16_BYTE(_a16, _hb, _lb); \
    h_bytes_hi[(J) * 64u + c64] = _hb; \
    h_bytes_lo[(J) * 64u + c64] = _lb; \
    if (c64 == 0u) { \
      H_sc[(ulong)(p0 + jb + (J)) * (ulong)gd64_cnt + (ulong)gx] = \
          (_mb >= XT_ABS_INF) ? NAN : ((_mb == 0u) ? 0.0f : (_mx * (1.0f / XT_QMAX_I16))); \
    } \
  }
        XT_HQUANT_ONE(0) XT_HQUANT_ONE(1) XT_HQUANT_ONE(2) XT_HQUANT_ONE(3)
        XT_HQUANT_ONE(4) XT_HQUANT_ONE(5) XT_HQUANT_ONE(6) XT_HQUANT_ONE(7)
#undef XT_HQUANT_ONE
      }
      barrier(CLK_LOCAL_MEM_FENCE);

      // Coalesced natural 32-bit dword write of `cnt * 16` uint32s (`cnt <= 8 -> <= 128` dwords).
      if (lid < cnt * 16u) {
        const uint j = lid >> 4;
        const uint dw = lid & 15u;
        const uint b0 = j * 64u + dw * 4u;
        const ulong dst_off = ((ulong)(p0 + jb + j) * (ulong)gd64_cnt + (ulong)gx) * 16ul + dw;
        H_hi[dst_off] = as_uint((uchar4)(h_bytes_hi[b0 + 0u], h_bytes_hi[b0 + 1u],
                                         h_bytes_hi[b0 + 2u], h_bytes_hi[b0 + 3u]));
        H_lo[dst_off] = as_uint((uchar4)(h_bytes_lo[b0 + 0u], h_bytes_lo[b0 + 1u],
                                         h_bytes_lo[b0 + 2u], h_bytes_lo[b0 + 3u]));
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }
}

// C5 FP32 `H_512` epilogue (`1-WG x 512` channels per surviving `(expert, token)` pair):
//   Loads FP32 `H_mid_f32[pair, 0..511]` (zero-masking `c >= inter_active`), runs 9-stage
//   orthonormal `H_512` (`1 / sqrt(512)`) in 2 KiB FP32 SLM, and quantizes into per-64-group
//   `H_hi` (+ optional `H_lo` when `write_h_lo != 0`) + `H_sc` (`grf=128`, `0` spills).
XT_NOSPILL XT_SG8 __attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void moe_xt30_fwht512_quant_i8(__global const float* restrict H_mid_f32,
                                        __global const uint* restrict poff,
                                        __global const uint* restrict pcnt,
                                        __global const uint* restrict nuniq,
                                        __global uint* restrict H_hi,
                                        __global uint* restrict H_lo,
                                        __global float* restrict H_sc,
                                        uint inter_active,
                                        uint write_h_lo) {
  __local float s_h[512];
  __local uint lmx[16];

  const uint nu = min(XT_LD_U32(nuniq), 512u);
  const uint total_pairs =
      (nu > 0u) ? (XT_LD_U32(poff + nu - 1u) + XT_LD_U32(pcnt + nu - 1u)) : 0u;
  const uint pair_idx = (uint)get_group_id(0);
  if (pair_idx >= total_pairs) return;

  const uint lid = get_local_id(0);
  const uint sg = get_sub_group_id();
  const uint ln = get_sub_group_local_id();

  __global const float* src_row = H_mid_f32 + (ulong)pair_idx * 512ul;
  s_h[lid] = (lid < inter_active) ? src_row[lid] : 0.0f;
  s_h[lid + 256u] = ((lid + 256u) < inter_active) ? src_row[lid + 256u] : 0.0f;
  barrier(CLK_LOCAL_MEM_FENCE);

  for (uint h = 1u; h < 512u; h <<= 1u) {
    const uint i0 = ((lid & ~(h - 1u)) << 1) + (lid & (h - 1u));
    const uint i1 = i0 + h;
    const float a = s_h[i0];
    const float b = s_h[i1];
    s_h[i0] = a + b;
    s_h[i1] = a - b;
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  float4 fv = (float4)(0.0f);
  uint m4 = 0u;
  if (lid < 128u) {
    const uint c_base = lid * 4u;
    fv = (float4)(s_h[c_base + 0u], s_h[c_base + 1u], s_h[c_base + 2u], s_h[c_base + 3u]) *
         0.04419417382415922f;
    const uint m01 = max(as_uint(fv.x) & 0x7FFFFFFFu, as_uint(fv.y) & 0x7FFFFFFFu);
    const uint m23 = max(as_uint(fv.z) & 0x7FFFFFFFu, as_uint(fv.w) & 0x7FFFFFFFu);
    m4 = max(m01, m23);
  }
  const uint sg_mb = sub_group_reduce_max(m4);
  if (ln == 0u && sg < 16u) lmx[sg] = sg_mb;
  barrier(CLK_LOCAL_MEM_FENCE);

  if (lid < 128u) {
    const uint g = lid >> 4;
    const uint dw = lid & 15u;
    const uint mb = max(lmx[g * 2u + 0u], lmx[g * 2u + 1u]);
    const uint bad = (mb >= XT_ABS_INF) ? 1u : 0u;
    const float mx = fmax(as_float(mb), XT_TINY);
    const ulong dst_off = ((ulong)pair_idx * 8ul + (ulong)g) * 16ul + (ulong)dw;
    if (write_h_lo != 0u) {
      const float inv_q = (bad != 0u || mb == 0u) ? 0.0f : (XT_QMAX_I16 / mx);
      const int4 a16 = (bad != 0u || mb == 0u) ? (int4)(0) : convert_int4_rte(fv * inv_q);
      XT_SPLIT_I16_BYTE(a16.s0, h0, l0);
      XT_SPLIT_I16_BYTE(a16.s1, h1, l1);
      XT_SPLIT_I16_BYTE(a16.s2, h2, l2);
      XT_SPLIT_I16_BYTE(a16.s3, h3, l3);
      H_hi[dst_off] = as_uint((uchar4)(h0, h1, h2, h3));
      H_lo[dst_off] = as_uint((uchar4)(l0, l1, l2, l3));
      if (dw == 0u) {
        H_sc[(ulong)pair_idx * 8ul + (ulong)g] =
            (bad != 0u) ? NAN : ((mb == 0u) ? 0.0f : (mx * (1.0f / XT_QMAX_I16)));
      }
    } else {
      const float inv_q = (bad != 0u || mb == 0u) ? 0.0f : (127.0f / mx);
      const float4 sc_v = (bad != 0u || mb == 0u) ? (float4)(0.0f) : (fv * inv_q);
      H_hi[dst_off] = as_uint(convert_char4_sat_rte(sc_v));
      if (dw == 0u) {
        H_sc[(ulong)pair_idx * 8ul + (ulong)g] =
            (bad != 0u) ? NAN : ((mb == 0u) ? 0.0f : (mx * (1.0f / 127.0f)));
      }
    }
  }
}

// `moe_xt30_dpas_down`: 8 SGs (`64` threads = 64 output rows/WG, `gx = 0..31` covering 2048 rows).
XT_NOSPILL XT_SG8 __attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void moe_xt30_dpas_down(__global const uchar* restrict Wd,
                                 ulong stride_d,
                                 __global const uint* restrict uniq,
                                 __global const uint* restrict poff,
                                 __global const uint* restrict pcnt,
                                 __global const uint* restrict nuniq,
                                 __global const uint* restrict H_hi,
                                 __global const uint* restrict H_lo,
                                 __global const float* restrict H_sc,
                                 __global float* restrict exp_out,
                                 uint inter_storage,
                                 uint inter_active,
                                 uint has_h_lo) {
  __local uint slm_hi[2][128];  // [2][2 tiles * 8 pairs * 8 u32]
  __local uint slm_lo[2][128];
  __local float slm_hsc[2][8];

  const uint u = get_group_id(1);
  if (u >= XT_LD_U32(nuniq)) return;

  const uint lid = get_local_id(0);
  const uint sg = get_sub_group_id();
  const uint ln = get_sub_group_local_id();
  const uint nb = get_group_id(0) * 8u + sg;
  const uint e = XT_LD_U32(uniq + u);
  const uint p0 = XT_LD_U32(poff + u);
  const uint total = XT_LD_U32(pcnt + u);
  const uint gd64_cnt = inter_active >> 6;

  const uint dn_raw_u32 = (inter_storage >> 5) * 24u;
  const uint dn_band_u32 = (dn_raw_u32 + 15u) & ~15u;
  const ulong dn_sc_off = 256ul * (ulong)dn_band_u32 * 4ul;

  __global const uchar* W_dn = Wd + (ulong)e * stride_d;
  const float row_unit_sc =
      xt_f16_bits_to_f32(((__global const ushort*)(W_dn + dn_sc_off))[nb * 8u + ln]) * XT30_C_UNIT;

  uint ping = 0u;

  __attribute__((opencl_unroll_hint(1)))
  for (uint jb = 0u; jb < total; jb += 8u) {
    const uint cnt = min(8u, total - jb);
    float8 y_acc = (float8)(0.0f);
    __global const uint* dp1 = (__global const uint*)W_dn + nb * dn_band_u32;

    __attribute__((opencl_unroll_hint(1)))
    for (uint gx64 = 0u; gx64 < gd64_cnt; ++gx64, dp1 += 48u) {
      const uint cbuf = (ping++) & 1u;

      // 64 threads load 2 tiles x 8 pairs x 8 u32 = 128 u32 (2 loads/thread).
      for (uint pass = 0u; pass < 2u; ++pass) {
        const uint idx = lid + pass * 64u;
        const uint lt = idx >> 6;
        const uint j = (idx >> 3) & 7u;
        const uint dw = idx & 7u;
        if (j < cnt) {
          const ulong h_idx =
              ((ulong)(p0 + jb + j) * (ulong)gd64_cnt + (ulong)gx64) * 16ul + lt * 8u + dw;
          slm_hi[cbuf][idx] = XT_LD_U32(H_hi + h_idx);
          if (has_h_lo != 0u) slm_lo[cbuf][idx] = XT_LD_U32(H_lo + h_idx);
        } else {
          slm_hi[cbuf][idx] = 0u;
          if (has_h_lo != 0u) slm_lo[cbuf][idx] = 0u;
        }
      }
      if (lid < 8u) {
        slm_hsc[cbuf][lid] =
            (lid < cnt)
                ? as_float(XT_LD_U32((__global const uint*)(H_sc + (ulong)(p0 + jb + lid) *
                                                                       (ulong)gd64_cnt +
                                                            (ulong)gx64)))
                : 0.0f;
      }
      barrier(CLK_LOCAL_MEM_FENCE);

      const uint4 p0w = intel_sub_group_block_read4(dp1);
      const uint2 p1w = intel_sub_group_block_read2(dp1 + 32u);
      const int4 w0 = xt30_unpack_i4(p0w.x, p0w.y, p0w.z);
      const int4 w1 = xt30_unpack_i4(p0w.w, p1w.x, p1w.y);

      const int8 ah0 = as_int8(intel_sub_group_block_read8(&slm_hi[cbuf][0]));
      int8 c0 = intel_sub_group_i8_i4_matrix_mad_k32(ah0, w0, (int8)(0));
      if (has_h_lo != 0u) {
        const int8 al0 = as_int8(intel_sub_group_block_read8(&slm_lo[cbuf][0]));
        c0 = intel_sub_group_i8_i4_matrix_mad_k32(al0, w0, c0 * 256);
      }

      const int8 ah1 = as_int8(intel_sub_group_block_read8(&slm_hi[cbuf][64]));
      int8 c1 = intel_sub_group_i8_i4_matrix_mad_k32(ah1, w1, (int8)(0));
      if (has_h_lo != 0u) {
        const int8 al1 = as_int8(intel_sub_group_block_read8(&slm_lo[cbuf][64]));
        c1 = intel_sub_group_i8_i4_matrix_mad_k32(al1, w1, c1 * 256);
      }

      const float8 hq = (float8)(slm_hsc[cbuf][0], slm_hsc[cbuf][1], slm_hsc[cbuf][2],
                                 slm_hsc[cbuf][3], slm_hsc[cbuf][4], slm_hsc[cbuf][5],
                                 slm_hsc[cbuf][6], slm_hsc[cbuf][7]);
      y_acc = fma(convert_float8(c0 + c1), hq, y_acc);
    }

    const float8 y_out_pair = y_acc * row_unit_sc;
    __global uint* o = (__global uint*)(exp_out + (ulong)(p0 + jb) * 2048ul + nb * 8u);
#define XT_DN_WJ(J) if (cnt > (J##u)) intel_sub_group_block_write(o + (ulong)(J##u) * 2048ul, as_uint(y_out_pair.s##J));
    XT_DN_WJ(0) XT_DN_WJ(1) XT_DN_WJ(2) XT_DN_WJ(3)
    XT_DN_WJ(4) XT_DN_WJ(5) XT_DN_WJ(6) XT_DN_WJ(7)
#undef XT_DN_WJ
  }
}

XT_NOSPILL XT_SG8 __attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void moe_xt30_fused_reduce(__global const float* restrict exp_out,
                                    __global const float* restrict reduce_weights,
                                    __global const uint* restrict inv_pair_pos,
                                    __global float* restrict y_out,
                                    uint M,
                                    uint top_k,
                                    uint num_parts,
                                    float beta) {
  const uint t = get_global_id(1);
  const uint d4 = get_global_id(0);
  if (t >= M || d4 >= 512u) return;

  const uint base = t * top_k;
  float4 acc = (float4)(0.0f);
  for (uint s = 0u; s < top_k; ++s) {
    const uint pos = XT_LD_U32(inv_pair_pos + base + s);
    if (pos == 0xFFFFFFFFu) continue;
    const float w = as_float(XT_LD_U32((__global const uint*)(reduce_weights + base + s)));
    __global const float* row_base = exp_out + (ulong)(pos * num_parts) * 2048ul;
    float4 psum = as_float4(XT_LD_U4((__global const uint4*)(row_base + (ulong)d4 * 4ul)));
    for (uint p = 1u; p < num_parts; ++p) {
      psum = psum + as_float4(XT_LD_U4(
                        (__global const uint4*)(row_base + (ulong)p * 2048ul + (ulong)d4 * 4ul)));
    }
    acc = fma((float4)(w), psum, acc);
  }
  __global float* dst = y_out + (ulong)t * 2048ul;
  if (beta != 0.0f) {
    const float4 old_v = as_float4(XT_LD_U4((__global const uint4*)(dst + (ulong)d4 * 4ul)));
    acc = fma((float4)(beta), old_v, acc);
  }
  vstore4(acc, d4, dst);
}
