#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#include "xe_quant_dequant.h"

// ============================================================================
// ARCJet v1.1 T07 — 128-GRF High-Occupancy (8 HW threads/EU, ZERO spills!)
//   Flat Adjacent m16 Tile-Parallel Grouped-MoE Kernels:
//     - Single flat tile_desc[] of adjacent m<=16 tiles per expert (LPT-ordered):
//       all tiles of a hot expert run concurrently across Xe-cores -> 1x DRAM
//       weight read shared in L2 cache + zero tail-latency stragglers!
//     - 32-SG (BN=512, gx=1) Gate+Up -> direct Mid_i8 + Mid_scale fusion when
//       inter_pad <= 512 && dn_i8 (eliminates Mid_f16 & moe_prep_mid_f16_to_i8!)
//     - 16-SG (BN=256) Gate+Up -> Mid_f16 fallback for inter_pad > 512 or !dn_i8
//     - 16-SG (BN=512) Software-Pipelined Down -> compact Out_f16 (2x less DRAM
//       write traffic in Down & 2x less read traffic in FP32 weighted reduce!)
// ============================================================================

inline float8 m16_load_sc8_idx(__global const float* sc,
                               __global const uint* stoks,
                               uint m0, uint ro, uint m_cnt) {
  return (float8)(
      (ro + 0u < m_cnt) ? sc[stoks[m0 + ro + 0u]] : 0.0f,
      (ro + 1u < m_cnt) ? sc[stoks[m0 + ro + 1u]] : 0.0f,
      (ro + 2u < m_cnt) ? sc[stoks[m0 + ro + 2u]] : 0.0f,
      (ro + 3u < m_cnt) ? sc[stoks[m0 + ro + 3u]] : 0.0f,
      (ro + 4u < m_cnt) ? sc[stoks[m0 + ro + 4u]] : 0.0f,
      (ro + 5u < m_cnt) ? sc[stoks[m0 + ro + 5u]] : 0.0f,
      (ro + 6u < m_cnt) ? sc[stoks[m0 + ro + 6u]] : 0.0f,
      (ro + 7u < m_cnt) ? sc[stoks[m0 + ro + 7u]] : 0.0f);
}

inline float8 m16_load_sc8_lin(__global const float* sc,
                               uint m0, uint ro, uint m_cnt) {
  return (float8)(
      (ro + 0u < m_cnt) ? sc[m0 + ro + 0u] : 0.0f,
      (ro + 1u < m_cnt) ? sc[m0 + ro + 1u] : 0.0f,
      (ro + 2u < m_cnt) ? sc[m0 + ro + 2u] : 0.0f,
      (ro + 3u < m_cnt) ? sc[m0 + ro + 3u] : 0.0f,
      (ro + 4u < m_cnt) ? sc[m0 + ro + 4u] : 0.0f,
      (ro + 5u < m_cnt) ? sc[m0 + ro + 5u] : 0.0f,
      (ro + 6u < m_cnt) ? sc[m0 + ro + 6u] : 0.0f,
      (ro + 7u < m_cnt) ? sc[m0 + ro + 7u] : 0.0f);
}

#define M16_STORE_MID_8X8_F16(Mid_u, m0, row_off, m_cnt, cn, N, N_pad, gv, uv, asc) \
  do { \
    if ((cn) < (N_pad)) { \
      float8 _s = (float8)(0.0f); \
      if ((cn) < (N)) { \
        const float8 _g = (gv) * (asc); \
        const float8 _u = (uv) * (asc); \
        _s = (_g / ((float8)(1.0f) + exp(-_g))) * _u; \
      } \
      const uint _r0 = (row_off); \
      __global half* _p = (__global half*)(Mid_u) + (ulong)((m0) + _r0) * (ulong)(N_pad) + (ulong)(cn); \
      if (_r0 + 7u < (m_cnt)) { \
        _p[0u * (N_pad)] = (half)_s.s0; _p[1u * (N_pad)] = (half)_s.s1; \
        _p[2u * (N_pad)] = (half)_s.s2; _p[3u * (N_pad)] = (half)_s.s3; \
        _p[4u * (N_pad)] = (half)_s.s4; _p[5u * (N_pad)] = (half)_s.s5; \
        _p[6u * (N_pad)] = (half)_s.s6; _p[7u * (N_pad)] = (half)_s.s7; \
      } else { \
        if (_r0 + 0u < (m_cnt)) _p[0u * (N_pad)] = (half)_s.s0; \
        if (_r0 + 1u < (m_cnt)) _p[1u * (N_pad)] = (half)_s.s1; \
        if (_r0 + 2u < (m_cnt)) _p[2u * (N_pad)] = (half)_s.s2; \
        if (_r0 + 3u < (m_cnt)) _p[3u * (N_pad)] = (half)_s.s3; \
        if (_r0 + 4u < (m_cnt)) _p[4u * (N_pad)] = (half)_s.s4; \
        if (_r0 + 5u < (m_cnt)) _p[5u * (N_pad)] = (half)_s.s5; \
        if (_r0 + 6u < (m_cnt)) _p[6u * (N_pad)] = (half)_s.s6; \
        if (_r0 + 7u < (m_cnt)) _p[7u * (N_pad)] = (half)_s.s7; \
      } \
    } \
  } while (0)

#define M16_STORE_MID_8X8_F16_UNSCALED(Mid_u, m0, row_off, m_cnt, cn, N, N_pad, gv, uv) \
  do { \
    if ((cn) < (N_pad)) { \
      float8 _s = (float8)(0.0f); \
      if ((cn) < (N)) { \
        const float8 _g = (gv); \
        _s = (_g / ((float8)(1.0f) + exp(-_g))) * (uv); \
      } \
      const uint _r0 = (row_off); \
      __global half* _p = (__global half*)(Mid_u) + (ulong)((m0) + _r0) * (ulong)(N_pad) + (ulong)(cn); \
      if (_r0 + 7u < (m_cnt)) { \
        _p[0u * (N_pad)] = (half)_s.s0; _p[1u * (N_pad)] = (half)_s.s1; \
        _p[2u * (N_pad)] = (half)_s.s2; _p[3u * (N_pad)] = (half)_s.s3; \
        _p[4u * (N_pad)] = (half)_s.s4; _p[5u * (N_pad)] = (half)_s.s5; \
        _p[6u * (N_pad)] = (half)_s.s6; _p[7u * (N_pad)] = (half)_s.s7; \
      } else { \
        if (_r0 + 0u < (m_cnt)) _p[0u * (N_pad)] = (half)_s.s0; \
        if (_r0 + 1u < (m_cnt)) _p[1u * (N_pad)] = (half)_s.s1; \
        if (_r0 + 2u < (m_cnt)) _p[2u * (N_pad)] = (half)_s.s2; \
        if (_r0 + 3u < (m_cnt)) _p[3u * (N_pad)] = (half)_s.s3; \
        if (_r0 + 4u < (m_cnt)) _p[4u * (N_pad)] = (half)_s.s4; \
        if (_r0 + 5u < (m_cnt)) _p[5u * (N_pad)] = (half)_s.s5; \
        if (_r0 + 6u < (m_cnt)) _p[6u * (N_pad)] = (half)_s.s6; \
        if (_r0 + 7u < (m_cnt)) _p[7u * (N_pad)] = (half)_s.s7; \
      } \
    } \
  } while (0)

// Exact FP32 Out_f32 epilogue (zero overflow, full 23-bit mantissa -> 128/128 greedy parity!)
#define M16_STORE_OUT_8X8_F32(Out_f, m0, row_off, m_cnt, cn, N, cv, asc) \
  do { \
    if ((cn) < (N)) { \
      const float8 _v = (cv) * (asc); \
      const uint _r0 = (row_off); \
      __global float* _p = (Out_f) + (ulong)((m0) + _r0) * (ulong)(N) + (ulong)(cn); \
      if (_r0 + 7u < (m_cnt)) { \
        _p[0u * (N)] = _v.s0; _p[1u * (N)] = _v.s1; \
        _p[2u * (N)] = _v.s2; _p[3u * (N)] = _v.s3; \
        _p[4u * (N)] = _v.s4; _p[5u * (N)] = _v.s5; \
        _p[6u * (N)] = _v.s6; _p[7u * (N)] = _v.s7; \
      } else { \
        if (_r0 + 0u < (m_cnt)) _p[0u * (N)] = _v.s0; \
        if (_r0 + 1u < (m_cnt)) _p[1u * (N)] = _v.s1; \
        if (_r0 + 2u < (m_cnt)) _p[2u * (N)] = _v.s2; \
        if (_r0 + 3u < (m_cnt)) _p[3u * (N)] = _v.s3; \
        if (_r0 + 4u < (m_cnt)) _p[4u * (N)] = _v.s4; \
        if (_r0 + 5u < (m_cnt)) _p[5u * (N)] = _v.s5; \
        if (_r0 + 6u < (m_cnt)) _p[6u * (N)] = _v.s6; \
        if (_r0 + 7u < (m_cnt)) _p[7u * (N)] = _v.s7; \
      } \
    } \
  } while (0)

#define M16_STORE_OUT_8X8_F32_UNSCALED(Out_f, m0, row_off, m_cnt, cn, N, cv) \
  do { \
    if ((cn) < (N)) { \
      const float8 _v = (cv); \
      const uint _r0 = (row_off); \
      __global float* _p = (Out_f) + (ulong)((m0) + _r0) * (ulong)(N) + (ulong)(cn); \
      if (_r0 + 7u < (m_cnt)) { \
        _p[0u * (N)] = _v.s0; _p[1u * (N)] = _v.s1; \
        _p[2u * (N)] = _v.s2; _p[3u * (N)] = _v.s3; \
        _p[4u * (N)] = _v.s4; _p[5u * (N)] = _v.s5; \
        _p[6u * (N)] = _v.s6; _p[7u * (N)] = _v.s7; \
      } else { \
        if (_r0 + 0u < (m_cnt)) _p[0u * (N)] = _v.s0; \
        if (_r0 + 1u < (m_cnt)) _p[1u * (N)] = _v.s1; \
        if (_r0 + 2u < (m_cnt)) _p[2u * (N)] = _v.s2; \
        if (_r0 + 3u < (m_cnt)) _p[3u * (N)] = _v.s3; \
        if (_r0 + 4u < (m_cnt)) _p[4u * (N)] = _v.s4; \
        if (_r0 + 5u < (m_cnt)) _p[5u * (N)] = _v.s5; \
        if (_r0 + 6u < (m_cnt)) _p[6u * (N)] = _v.s6; \
        if (_r0 + 7u < (m_cnt)) _p[7u * (N)] = _v.s7; \
      } \
    } \
  } while (0)

#define _M16_ST_SLM_ROW(R, A0, A1) \
  do { \
    const half _h0 = (half)(_v0_ok ? (A0) : 0.0f); \
    const half _h1 = (half)(_v1_ok ? (A1) : 0.0f); \
    if (_p0_ok) Mid_slm[(R)][_c0] = _h0; \
    if (_p1_ok) Mid_slm[(R)][_c1] = _h1; \
    const float _mx = sub_group_reduce_max(fmax(fabs((float)_h0), fabs((float)_h1))); \
    if (lane == 0u) Row_max[(R)][sg] = _mx; \
  } while (0)

// Fused 32-SG (BN=512, gx=1) SwiGLU + SLM row-max + direct Mid_i8 + Mid_scale epilogue!
// Handles ANY N <= N_pad <= 512 (zero-pads N..N_pad-1 cleanly for non-multiple-of-32 inter).
#define M16_FUSED_SWIGLU_TO_MID_I8_EPILOGUE() \
  do { \
    const uint _c0 = n0 + lane, _c1 = n0 + 8u + lane; \
    const uint _v0_ok = (_c0 < N) ? 1u : 0u; \
    const uint _v1_ok = (_c1 < N) ? 1u : 0u; \
    const uint _p0_ok = (_c0 < N_pad) ? 1u : 0u; \
    const uint _p1_ok = (_c1 < N_pad) ? 1u : 0u; \
    { \
      const float8 _as0 = m16_load_sc8_idx(X_scale, sorted_token_ids, m0, 0u, m_cnt); \
      const float8 _g0 = g00 * _as0, _g1 = g01 * _as0; \
      const float8 _s00 = (_g0 / ((float8)(1.0f) + exp(-_g0))) * (u00 * _as0); \
      const float8 _s01 = (_g1 / ((float8)(1.0f) + exp(-_g1))) * (u01 * _as0); \
      _M16_ST_SLM_ROW(0u, _s00.s0, _s01.s0); _M16_ST_SLM_ROW(1u, _s00.s1, _s01.s1); \
      _M16_ST_SLM_ROW(2u, _s00.s2, _s01.s2); _M16_ST_SLM_ROW(3u, _s00.s3, _s01.s3); \
      _M16_ST_SLM_ROW(4u, _s00.s4, _s01.s4); _M16_ST_SLM_ROW(5u, _s00.s5, _s01.s5); \
      _M16_ST_SLM_ROW(6u, _s00.s6, _s01.s6); _M16_ST_SLM_ROW(7u, _s00.s7, _s01.s7); \
    } \
    if (m_cnt > 8u) { \
      const float8 _as1 = m16_load_sc8_idx(X_scale, sorted_token_ids, m0, 8u, m_cnt); \
      const float8 _g0 = g10 * _as1, _g1 = g11 * _as1; \
      const float8 _s10 = (_g0 / ((float8)(1.0f) + exp(-_g0))) * (u10 * _as1); \
      const float8 _s11 = (_g1 / ((float8)(1.0f) + exp(-_g1))) * (u11 * _as1); \
      _M16_ST_SLM_ROW( 8u, _s10.s0, _s11.s0); _M16_ST_SLM_ROW( 9u, _s10.s1, _s11.s1); \
      _M16_ST_SLM_ROW(10u, _s10.s2, _s11.s2); _M16_ST_SLM_ROW(11u, _s10.s3, _s11.s3); \
      _M16_ST_SLM_ROW(12u, _s10.s4, _s11.s4); _M16_ST_SLM_ROW(13u, _s10.s5, _s11.s5); \
      _M16_ST_SLM_ROW(14u, _s10.s6, _s11.s6); _M16_ST_SLM_ROW(15u, _s10.s7, _s11.s7); \
    } \
    barrier(CLK_LOCAL_MEM_FENCE); \
    if (l_row < m_cnt) { \
      float _rmax = 0.0f; \
      for (uint _i = 0u; _i < 4u; ++_i) _rmax = fmax(_rmax, Row_max[l_row][_i * 8u + lane]); \
      _rmax = sub_group_reduce_max(_rmax); \
      if (l_half == 0u && lane == 0u) { \
        Mid_scale[m0 + l_row] = (_rmax > 0.0f) ? (_rmax * (1.0f / 127.0f)) : 0.0f; \
      } \
      const float _inv = (_rmax > 0.0f) ? (127.0f / _rmax) : 0.0f; \
      const uint _n_pad4 = N_pad >> 2; \
      __global uint* _dst = Mid_i8 + (ulong)(m0 + l_row) * (ulong)_n_pad4; \
      for (uint _k4 = l_half * 8u + lane; _k4 < _n_pad4; _k4 += 16u) { \
        const uint _b = _k4 << 2; \
        const float4 _fv = (float4)((float)Mid_slm[l_row][_b + 0u], (float)Mid_slm[l_row][_b + 1u], \
                                    (float)Mid_slm[l_row][_b + 2u], (float)Mid_slm[l_row][_b + 3u]); \
        _dst[_k4] = as_uint(convert_char4_sat_rte(_fv * _inv)); \
      } \
    } \
    barrier(CLK_LOCAL_MEM_FENCE); \
  } while (0)

inline int m16_unpack_4nib_iq4_i8x4(uint nib16) {
  return as_int((char4)(
      kValuesIQ4NL[(nib16 >>  0u) & 0xFu],
      kValuesIQ4NL[(nib16 >>  4u) & 0xFu],
      kValuesIQ4NL[(nib16 >>  8u) & 0xFu],
      kValuesIQ4NL[(nib16 >> 12u) & 0xFu]));
}

inline int8 m16_unpack_iq4_raw_to_i8(uint4 w4) {
  return (int8)(
      m16_unpack_4nib_iq4_i8x4(w4.s0 & 0xFFFFu), m16_unpack_4nib_iq4_i8x4(w4.s0 >> 16),
      m16_unpack_4nib_iq4_i8x4(w4.s1 & 0xFFFFu), m16_unpack_4nib_iq4_i8x4(w4.s1 >> 16),
      m16_unpack_4nib_iq4_i8x4(w4.s2 & 0xFFFFu), m16_unpack_4nib_iq4_i8x4(w4.s2 >> 16),
      m16_unpack_4nib_iq4_i8x4(w4.s3 & 0xFFFFu), m16_unpack_4nib_iq4_i8x4(w4.s3 >> 16));
}

// ============================================================================
// 1. FUSED 32-SG (BN=512, gx=1) Gate+Up -> direct Mid_i8 + Mid_scale!
//    (Used whenever dn_i8 && inter_pad <= 512 — ZERO Mid_f16, ZERO prep_mid!)
// ============================================================================

// --- 1A. W4_XE symmetric g32 fused Mid_i8 (32-SG, 128-GRF, ZERO spills!) ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void moe_gu_w4_sym_g32_fused_i8(__global const uchar* __restrict__ W_gate_exps,
                                         __global const uchar* __restrict__ W_up_exps,
                                         ulong gate_stride, ulong up_stride,
                                         __global const uint* __restrict__ X_i8,
                                         __global const float* __restrict__ X_scale,
                                         __global const uint* __restrict__ sorted_token_ids,
                                         __global uint* __restrict__ Mid_i8,
                                         __global float* __restrict__ Mid_scale,
                                         __global const uint4* __restrict__ tile_desc,
                                         __global const uint* __restrict__ tile_count_dev,
                                         uint N, uint N_pad, uint K_pad) {
  const uint slot = get_group_id(0);
  if (slot >= tile_count_dev[0]) return;
  __local uint As[16][2][64];     // 8 KiB
  __local half Mid_slm[16][512];  // 16 KiB
  __local float Row_max[16][32];  // 2 KiB
  const uint4 td = tile_desc[slot];
  const uint eid = td.x, m0 = td.y, m_cnt = td.z;
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint n0 = sg * 16u;
  const uint K4 = K_pad >> 2, K32 = K_pad >> 5;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u);
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u);
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;
  __global const uchar* Wgb = W_gate_exps + (ulong)eid * gate_stride;
  __global const uchar* Wub = W_up_exps + (ulong)eid * up_stride;
  __global const uint* Wgp = (__global const uint*)Wgb;
  __global const ushort* Wgs = (__global const ushort*)(Wgb + p1_bytes);
  __global const uint* Wup = (__global const uint*)Wub;
  __global const ushort* Wus = (__global const ushort*)(Wub + p1_bytes);

  const uint l_row = sg & 15u;
  const uint l_half = sg >> 4;
  const uint tok = (l_row < m_cnt) ? sorted_token_ids[m0 + l_row] : 0u;
  const uint r_hi = l_row >> 3, r_lo = (l_row & 7u) * 8u + lane;

  float8 g00 = (float8)(0.0f), g01 = (float8)(0.0f), g10 = (float8)(0.0f), g11 = (float8)(0.0f);
  float8 u00 = (float8)(0.0f), u01 = (float8)(0.0f), u10 = (float8)(0.0f), u11 = (float8)(0.0f);

  for (uint kb0 = 0u; kb0 < K32; kb0 += 16u) {
    const uint k_cnt = min(16u, K32 - kb0);
    const uint k_even = k_cnt & ~1u;
    const uint s_beg = l_half * 8u;
    const uint s_end = min(s_beg + 8u, k_cnt);
    for (uint s = s_beg; s < s_end; ++s) {
      As[s][r_hi][r_lo] = (l_row < m_cnt) ? X_i8[(ulong)tok * (ulong)K4 + (kb0 + s) * 8u + lane] : 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    #define FUSED_W4_G32_1NB(WP, WS, NB, C0, C1) \
      do { \
        for (uint _s = 0u; _s < k_even; _s += 2u) { \
          const uint8 _w = intel_sub_group_block_read8((WP) + ((ulong)(NB) * (ulong)K32 + kb0 + _s) * 32ul); \
          const ushort2 _sc = intel_sub_group_block_read_us2((WS) + ((ulong)(NB) * (ulong)K32 + kb0 + _s) * 8ul); \
          { \
            const int4 _b0 = as_int4(_w.lo ^ (uint4)(0x88888888u)); \
            const float _f0 = u16_to_f32(_sc.x); \
            (C0) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][0][0])), _b0, (int8)(0))), _f0, (C0)); \
            if (m_cnt > 8u) (C1) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][1][0])), _b0, (int8)(0))), _f0, (C1)); \
          } \
          { \
            const int4 _b1 = as_int4(_w.hi ^ (uint4)(0x88888888u)); \
            const float _f1 = u16_to_f32(_sc.y); \
            (C0) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s + 1u][0][0])), _b1, (int8)(0))), _f1, (C0)); \
            if (m_cnt > 8u) (C1) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s + 1u][1][0])), _b1, (int8)(0))), _f1, (C1)); \
          } \
        } \
        if (k_cnt > k_even) { \
          const uint _s = k_even; \
          const int4 _b = as_int4(intel_sub_group_block_read4((WP) + ((ulong)(NB) * (ulong)K32 + kb0 + _s) * 32ul) ^ (uint4)(0x88888888u)); \
          const float _f = u16_to_f32((WS)[soa_sg8_idx((NB), kb0 + _s, K32, lane)]); \
          (C0) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][0][0])), _b, (int8)(0))), _f, (C0)); \
          if (m_cnt > 8u) (C1) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][1][0])), _b, (int8)(0))), _f, (C1)); \
        } \
      } while (0)

    FUSED_W4_G32_1NB(Wgp, Wgs, nb0, g00, g10);
    FUSED_W4_G32_1NB(Wgp, Wgs, nb1, g01, g11);
    FUSED_W4_G32_1NB(Wup, Wus, nb0, u00, u10);
    FUSED_W4_G32_1NB(Wup, Wus, nb1, u01, u11);
    #undef FUSED_W4_G32_1NB
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  M16_FUSED_SWIGLU_TO_MID_I8_EPILOGUE();
}

// --- 1B. W4_XE symmetric g128 fused Mid_i8 (32-SG, 128-GRF, 4x INT32 accum, ZERO spills!) ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void moe_gu_w4_sym_g128_fused_i8(__global const uchar* __restrict__ W_gate_exps,
                                          __global const uchar* __restrict__ W_up_exps,
                                          ulong gate_stride, ulong up_stride,
                                          __global const uint* __restrict__ X_i8,
                                          __global const float* __restrict__ X_scale,
                                          __global const uint* __restrict__ sorted_token_ids,
                                          __global uint* __restrict__ Mid_i8,
                                          __global float* __restrict__ Mid_scale,
                                          __global const uint4* __restrict__ tile_desc,
                                          __global const uint* __restrict__ tile_count_dev,
                                          uint N, uint N_pad, uint K_pad) {
  const uint slot = get_group_id(0);
  if (slot >= tile_count_dev[0]) return;
  __local uint As[16][2][64];
  __local half Mid_slm[16][512];
  __local float Row_max[16][32];
  const uint4 td = tile_desc[slot];
  const uint eid = td.x, m0 = td.y, m_cnt = td.z;
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint n0 = sg * 16u;
  const uint K4 = K_pad >> 2, K32 = K_pad >> 5, num_kg = K_pad >> 7;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u);
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u);
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;
  __global const uchar* Wgb = W_gate_exps + (ulong)eid * gate_stride;
  __global const uchar* Wub = W_up_exps + (ulong)eid * up_stride;
  __global const uint* Wgp = (__global const uint*)Wgb;
  __global const ushort* Wgs = (__global const ushort*)(Wgb + p1_bytes);
  __global const uint* Wup = (__global const uint*)Wub;
  __global const ushort* Wus = (__global const ushort*)(Wub + p1_bytes);

  const uint l_row = sg & 15u;
  const uint l_half = sg >> 4;
  const uint tok = (l_row < m_cnt) ? sorted_token_ids[m0 + l_row] : 0u;
  const uint r_hi = l_row >> 3, r_lo = (l_row & 7u) * 8u + lane;

  float8 g00 = (float8)(0.0f), g01 = (float8)(0.0f), g10 = (float8)(0.0f), g11 = (float8)(0.0f);
  float8 u00 = (float8)(0.0f), u01 = (float8)(0.0f), u10 = (float8)(0.0f), u11 = (float8)(0.0f);

  for (uint kg0 = 0u; kg0 < num_kg; kg0 += 4u) {
    const uint kg_cnt = min(4u, num_kg - kg0);
    const uint kb0 = kg0 * 4u;
    const uint s_beg = l_half * 8u;
    const uint s_end = min(s_beg + 8u, kg_cnt * 4u);
    for (uint s = s_beg; s < s_end; ++s) {
      As[s][r_hi][r_lo] = (l_row < m_cnt) ? X_i8[(ulong)tok * (ulong)K4 + (kb0 + s) * 8u + lane] : 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    #define FUSED_W4_G128_1NB(WP, WS, NB, C0, C1) \
      for (uint _g = 0u; _g < kg_cnt; ++_g) { \
        const uint _s0 = _g * 4u; \
        int8 _i0 = (int8)(0), _i1 = (int8)(0); \
        { \
          const uint8 _w = intel_sub_group_block_read8((WP) + ((ulong)(NB) * (ulong)K32 + kb0 + _s0) * 32ul); \
          const int4 _b0 = as_int4(_w.lo ^ (uint4)(0x88888888u)); \
          _i0 = intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s0 + 0u][0][0])), _b0, _i0); \
          if (m_cnt > 8u) _i1 = intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s0 + 0u][1][0])), _b0, _i1); \
          const int4 _b1 = as_int4(_w.hi ^ (uint4)(0x88888888u)); \
          _i0 = intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s0 + 1u][0][0])), _b1, _i0); \
          if (m_cnt > 8u) _i1 = intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s0 + 1u][1][0])), _b1, _i1); \
        } \
        { \
          const uint8 _w = intel_sub_group_block_read8((WP) + ((ulong)(NB) * (ulong)K32 + kb0 + _s0 + 2u) * 32ul); \
          const int4 _b2 = as_int4(_w.lo ^ (uint4)(0x88888888u)); \
          _i0 = intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s0 + 2u][0][0])), _b2, _i0); \
          if (m_cnt > 8u) _i1 = intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s0 + 2u][1][0])), _b2, _i1); \
          const int4 _b3 = as_int4(_w.hi ^ (uint4)(0x88888888u)); \
          _i0 = intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s0 + 3u][0][0])), _b3, _i0); \
          if (m_cnt > 8u) _i1 = intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s0 + 3u][1][0])), _b3, _i1); \
        } \
        const float _f = u16_to_f32((WS)[soa_sg8_idx((NB), kg0 + _g, num_kg, lane)]); \
        (C0) = fma(convert_float8(_i0), _f, (C0)); \
        if (m_cnt > 8u) (C1) = fma(convert_float8(_i1), _f, (C1)); \
      }

    FUSED_W4_G128_1NB(Wgp, Wgs, nb0, g00, g10);
    FUSED_W4_G128_1NB(Wgp, Wgs, nb1, g01, g11);
    FUSED_W4_G128_1NB(Wup, Wus, nb0, u00, u10);
    FUSED_W4_G128_1NB(Wup, Wus, nb1, u01, u11);
    #undef FUSED_W4_G128_1NB
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  M16_FUSED_SWIGLU_TO_MID_I8_EPILOGUE();
}

// --- 1C. W8_XE / Q8_0_XE g32 fused Mid_i8 ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void moe_gu_w8_g32_fused_i8(__global const uchar* __restrict__ W_gate_exps,
                                     __global const uchar* __restrict__ W_up_exps,
                                     ulong gate_stride, ulong up_stride,
                                     __global const uint* __restrict__ X_i8,
                                     __global const float* __restrict__ X_scale,
                                     __global const uint* __restrict__ sorted_token_ids,
                                     __global uint* __restrict__ Mid_i8,
                                     __global float* __restrict__ Mid_scale,
                                     __global const uint4* __restrict__ tile_desc,
                                     __global const uint* __restrict__ tile_count_dev,
                                     uint N, uint N_pad, uint K_pad) {
  const uint slot = get_group_id(0);
  if (slot >= tile_count_dev[0]) return;
  __local uint As[16][2][64];
  __local half Mid_slm[16][512];
  __local float Row_max[16][32];
  const uint4 td = tile_desc[slot];
  const uint eid = td.x, m0 = td.y, m_cnt = td.z;
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint n0 = sg * 16u;
  const uint K4 = K_pad >> 2, K32 = K_pad >> 5;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u);
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u);
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 256ul;
  __global const uchar* Wgb = W_gate_exps + (ulong)eid * gate_stride;
  __global const uchar* Wub = W_up_exps + (ulong)eid * up_stride;
  __global const uint* Wgp = (__global const uint*)Wgb;
  __global const ushort* Wgs = (__global const ushort*)(Wgb + p1_bytes);
  __global const uint* Wup = (__global const uint*)Wub;
  __global const ushort* Wus = (__global const ushort*)(Wub + p1_bytes);

  const uint l_row = sg & 15u;
  const uint l_half = sg >> 4;
  const uint tok = (l_row < m_cnt) ? sorted_token_ids[m0 + l_row] : 0u;
  const uint r_hi = l_row >> 3, r_lo = (l_row & 7u) * 8u + lane;

  float8 g00 = (float8)(0.0f), g01 = (float8)(0.0f), g10 = (float8)(0.0f), g11 = (float8)(0.0f);
  float8 u00 = (float8)(0.0f), u01 = (float8)(0.0f), u10 = (float8)(0.0f), u11 = (float8)(0.0f);

  for (uint kb0 = 0u; kb0 < K32; kb0 += 16u) {
    const uint k_cnt = min(16u, K32 - kb0);
    const uint s_beg = l_half * 8u;
    const uint s_end = min(s_beg + 8u, k_cnt);
    for (uint s = s_beg; s < s_end; ++s) {
      As[s][r_hi][r_lo] = (l_row < m_cnt) ? X_i8[(ulong)tok * (ulong)K4 + (kb0 + s) * 8u + lane] : 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    #define FUSED_W8_G32_1NB(WP, WS, NB, C0, C1) \
      for (uint _s = 0u; _s < k_cnt; ++_s) { \
        const int8 _b = as_int8(intel_sub_group_block_read8((WP) + ((ulong)(NB) * (ulong)K32 + kb0 + _s) * 64ul)); \
        const float _f = u16_to_f32((WS)[soa_sg8_idx((NB), kb0 + _s, K32, lane)]); \
        (C0) = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][0][0])), _b, (int8)(0))), _f, (C0)); \
        if (m_cnt > 8u) (C1) = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][1][0])), _b, (int8)(0))), _f, (C1)); \
      }

    FUSED_W8_G32_1NB(Wgp, Wgs, nb0, g00, g10);
    FUSED_W8_G32_1NB(Wgp, Wgs, nb1, g01, g11);
    FUSED_W8_G32_1NB(Wup, Wus, nb0, u00, u10);
    FUSED_W8_G32_1NB(Wup, Wus, nb1, u01, u11);
    #undef FUSED_W8_G32_1NB
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  M16_FUSED_SWIGLU_TO_MID_I8_EPILOGUE();
}

// --- 1D. W8_XE g128 fused Mid_i8 ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void moe_gu_w8_g128_fused_i8(__global const uchar* __restrict__ W_gate_exps,
                                      __global const uchar* __restrict__ W_up_exps,
                                      ulong gate_stride, ulong up_stride,
                                      __global const uint* __restrict__ X_i8,
                                      __global const float* __restrict__ X_scale,
                                      __global const uint* __restrict__ sorted_token_ids,
                                      __global uint* __restrict__ Mid_i8,
                                      __global float* __restrict__ Mid_scale,
                                      __global const uint4* __restrict__ tile_desc,
                                      __global const uint* __restrict__ tile_count_dev,
                                      uint N, uint N_pad, uint K_pad) {
  const uint slot = get_group_id(0);
  if (slot >= tile_count_dev[0]) return;
  __local uint As[16][2][64];
  __local half Mid_slm[16][512];
  __local float Row_max[16][32];
  const uint4 td = tile_desc[slot];
  const uint eid = td.x, m0 = td.y, m_cnt = td.z;
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint n0 = sg * 16u;
  const uint K4 = K_pad >> 2, K32 = K_pad >> 5, num_kg = K_pad >> 7;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u);
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u);
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 256ul;
  __global const uchar* Wgb = W_gate_exps + (ulong)eid * gate_stride;
  __global const uchar* Wub = W_up_exps + (ulong)eid * up_stride;
  __global const uint* Wgp = (__global const uint*)Wgb;
  __global const ushort* Wgs = (__global const ushort*)(Wgb + p1_bytes);
  __global const uint* Wup = (__global const uint*)Wub;
  __global const ushort* Wus = (__global const ushort*)(Wub + p1_bytes);

  const uint l_row = sg & 15u;
  const uint l_half = sg >> 4;
  const uint tok = (l_row < m_cnt) ? sorted_token_ids[m0 + l_row] : 0u;
  const uint r_hi = l_row >> 3, r_lo = (l_row & 7u) * 8u + lane;

  float8 g00 = (float8)(0.0f), g01 = (float8)(0.0f), g10 = (float8)(0.0f), g11 = (float8)(0.0f);
  float8 u00 = (float8)(0.0f), u01 = (float8)(0.0f), u10 = (float8)(0.0f), u11 = (float8)(0.0f);

  for (uint kg0 = 0u; kg0 < num_kg; kg0 += 4u) {
    const uint kg_cnt = min(4u, num_kg - kg0);
    const uint kb0 = kg0 * 4u;
    const uint s_beg = l_half * 8u;
    const uint s_end = min(s_beg + 8u, kg_cnt * 4u);
    for (uint s = s_beg; s < s_end; ++s) {
      As[s][r_hi][r_lo] = (l_row < m_cnt) ? X_i8[(ulong)tok * (ulong)K4 + (kb0 + s) * 8u + lane] : 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    #define FUSED_W8_G128_1NB(WP, WS, NB, C0, C1) \
      for (uint _g = 0u; _g < kg_cnt; ++_g) { \
        const uint _s0 = _g * 4u; \
        int8 _i0 = (int8)(0), _i1 = (int8)(0); \
        for (uint _ks = 0u; _ks < 4u; ++_ks) { \
          const int8 _b = as_int8(intel_sub_group_block_read8((WP) + ((ulong)(NB) * (ulong)K32 + kb0 + _s0 + _ks) * 64ul)); \
          _i0 = intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s0 + _ks][0][0])), _b, _i0); \
          if (m_cnt > 8u) _i1 = intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s0 + _ks][1][0])), _b, _i1); \
        } \
        const float _f = u16_to_f32((WS)[soa_sg8_idx((NB), kg0 + _g, num_kg, lane)]); \
        (C0) = fma(convert_float8(_i0), _f, (C0)); \
        if (m_cnt > 8u) (C1) = fma(convert_float8(_i1), _f, (C1)); \
      }

    FUSED_W8_G128_1NB(Wgp, Wgs, nb0, g00, g10);
    FUSED_W8_G128_1NB(Wgp, Wgs, nb1, g01, g11);
    FUSED_W8_G128_1NB(Wup, Wus, nb0, u00, u10);
    FUSED_W8_G128_1NB(Wup, Wus, nb1, u01, u11);
    #undef FUSED_W8_G128_1NB
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  M16_FUSED_SWIGLU_TO_MID_I8_EPILOGUE();
}

// --- 1E. IQ4_XS_XE fused Mid_i8 ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void moe_gu_iq4_xs_fused_i8(__global const uchar* __restrict__ W_gate_exps,
                                     __global const uchar* __restrict__ W_up_exps,
                                     ulong gate_stride, ulong up_stride,
                                     __global const uint* __restrict__ X_i8,
                                     __global const float* __restrict__ X_scale,
                                     __global const uint* __restrict__ sorted_token_ids,
                                     __global uint* __restrict__ Mid_i8,
                                     __global float* __restrict__ Mid_scale,
                                     __global const uint4* __restrict__ tile_desc,
                                     __global const uint* __restrict__ tile_count_dev,
                                     uint N, uint N_pad, uint K_pad) {
  const uint slot = get_group_id(0);
  if (slot >= tile_count_dev[0]) return;
  __local uint As[16][2][64];
  __local half Mid_slm[16][512];
  __local float Row_max[16][32];
  const uint4 td = tile_desc[slot];
  const uint eid = td.x, m0 = td.y, m_cnt = td.z;
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint n0 = sg * 16u;
  const uint K4 = K_pad >> 2, K32 = K_pad >> 5, kb256 = K32 >> 3;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u);
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u);
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)K32 * 8ul;
  __global const uchar* Wgb = W_gate_exps + (ulong)eid * gate_stride;
  __global const uchar* Wub = W_up_exps + (ulong)eid * up_stride;
  __global const uint* Wgp1 = (__global const uint*)Wgb;
  __global const char* Wgp2 = (__global const char*)(Wgb + p1_bytes);
  __global const ushort* Wgp3 = (__global const ushort*)(Wgb + p1_bytes + p2_bytes);
  __global const uint* Wup1 = (__global const uint*)Wub;
  __global const char* Wup2 = (__global const char*)(Wub + p1_bytes);
  __global const ushort* Wup3 = (__global const ushort*)(Wub + p1_bytes + p2_bytes);

  const uint l_row = sg & 15u;
  const uint l_half = sg >> 4;
  const uint tok = (l_row < m_cnt) ? sorted_token_ids[m0 + l_row] : 0u;
  const uint r_hi = l_row >> 3, r_lo = (l_row & 7u) * 8u + lane;

  float8 g00 = (float8)(0.0f), g01 = (float8)(0.0f), g10 = (float8)(0.0f), g11 = (float8)(0.0f);
  float8 u00 = (float8)(0.0f), u01 = (float8)(0.0f), u10 = (float8)(0.0f), u11 = (float8)(0.0f);

  for (uint kb0 = 0u; kb0 < K32; kb0 += 16u) {
    const uint k_cnt = min(16u, K32 - kb0);
    const uint s_beg = l_half * 8u;
    const uint s_end = min(s_beg + 8u, k_cnt);
    for (uint s = s_beg; s < s_end; ++s) {
      As[s][r_hi][r_lo] = (l_row < m_cnt) ? X_i8[(ulong)tok * (ulong)K4 + (kb0 + s) * 8u + lane] : 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    #define FUSED_IQ4_1NB(P1, P2, P3, NB, C0, C1) \
      for (uint _s = 0u; _s < k_cnt; ++_s) { \
        const uint _kb = kb0 + _s; \
        const int8 _b = m16_unpack_iq4_raw_to_i8(intel_sub_group_block_read4((P1) + ((ulong)(NB) * (ulong)K32 + _kb) * 32ul)); \
        const float _f = u16_to_f32((P3)[soa_sg8_idx((NB), _kb >> 3, kb256, lane)]) * (float)(P2)[soa_sg8_idx((NB), _kb, K32, lane)]; \
        (C0) = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][0][0])), _b, (int8)(0))), _f, (C0)); \
        if (m_cnt > 8u) (C1) = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][1][0])), _b, (int8)(0))), _f, (C1)); \
      }

    FUSED_IQ4_1NB(Wgp1, Wgp2, Wgp3, nb0, g00, g10);
    FUSED_IQ4_1NB(Wgp1, Wgp2, Wgp3, nb1, g01, g11);
    FUSED_IQ4_1NB(Wup1, Wup2, Wup3, nb0, u00, u10);
    FUSED_IQ4_1NB(Wup1, Wup2, Wup3, nb1, u01, u11);
    #undef FUSED_IQ4_1NB
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  M16_FUSED_SWIGLU_TO_MID_I8_EPILOGUE();
}

// ============================================================================
// 2. Generic 16-SG (BN=256) Gate+Up -> Mid_f16 (inter_pad > 512 or !dn_i8)
// ============================================================================

// --- 2A. W4_XE symmetric g32 Mid_f16 ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void moe_gu_w4_sym_g32_m16(__global const uchar* __restrict__ W_gate_exps,
                                    __global const uchar* __restrict__ W_up_exps,
                                    ulong gate_stride, ulong up_stride,
                                    __global const uint* __restrict__ X_i8,
                                    __global const float* __restrict__ X_scale,
                                    __global const uint* __restrict__ sorted_token_ids,
                                    __global uint* __restrict__ Mid_f16,
                                    __global const uint4* __restrict__ tile_desc,
                                    __global const uint* __restrict__ tile_count_dev,
                                    uint N, uint N_pad, uint K_pad) {
  const uint bx = get_group_id(0);
  const uint slot = get_group_id(1);
  if (slot >= tile_count_dev[0]) return;
  __local uint As[16][2][64];
  const uint4 td = tile_desc[slot];
  const uint eid = td.x, m0 = td.y, m_cnt = td.z;
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint n0 = bx * 256u + sg * 16u;
  const uint K4 = K_pad >> 2, K32 = K_pad >> 5;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u);
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u);
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;
  __global const uchar* Wgb = W_gate_exps + (ulong)eid * gate_stride;
  __global const uchar* Wub = W_up_exps + (ulong)eid * up_stride;
  __global const uint* Wgp = (__global const uint*)Wgb;
  __global const ushort* Wgs = (__global const ushort*)(Wgb + p1_bytes);
  __global const uint* Wup = (__global const uint*)Wub;
  __global const ushort* Wus = (__global const ushort*)(Wub + p1_bytes);

  const uint tok = (sg < m_cnt) ? sorted_token_ids[m0 + sg] : 0u;
  const uint sg_hi = sg >> 3, sg_lo = (sg & 7u) * 8u + lane;
  float8 g00 = (float8)(0.0f), g01 = (float8)(0.0f), g10 = (float8)(0.0f), g11 = (float8)(0.0f);
  float8 u00 = (float8)(0.0f), u01 = (float8)(0.0f), u10 = (float8)(0.0f), u11 = (float8)(0.0f);

  for (uint kb0 = 0u; kb0 < K32; kb0 += 16u) {
    const uint k_cnt = min(16u, K32 - kb0);
    const uint k_even = k_cnt & ~1u;
    for (uint s = 0u; s < k_cnt; ++s) {
      As[s][sg_hi][sg_lo] = (sg < m_cnt) ? X_i8[(ulong)tok * (ulong)K4 + (kb0 + s) * 8u + lane] : 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    #define GU_W4_G32_1NB(WP, WS, NB, C0, C1) \
      do { \
        for (uint _s = 0u; _s < k_even; _s += 2u) { \
          const uint8 _w = intel_sub_group_block_read8((WP) + ((ulong)(NB) * (ulong)K32 + kb0 + _s) * 32ul); \
          const ushort2 _sc = intel_sub_group_block_read_us2((WS) + ((ulong)(NB) * (ulong)K32 + kb0 + _s) * 8ul); \
          { \
            const int4 _b0 = as_int4(_w.lo ^ (uint4)(0x88888888u)); \
            const float _f0 = u16_to_f32(_sc.x); \
            (C0) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][0][0])), _b0, (int8)(0))), _f0, (C0)); \
            if (m_cnt > 8u) (C1) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][1][0])), _b0, (int8)(0))), _f0, (C1)); \
          } \
          { \
            const int4 _b1 = as_int4(_w.hi ^ (uint4)(0x88888888u)); \
            const float _f1 = u16_to_f32(_sc.y); \
            (C0) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s + 1u][0][0])), _b1, (int8)(0))), _f1, (C0)); \
            if (m_cnt > 8u) (C1) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s + 1u][1][0])), _b1, (int8)(0))), _f1, (C1)); \
          } \
        } \
        if (k_cnt > k_even) { \
          const uint _s = k_even; \
          const int4 _b = as_int4(intel_sub_group_block_read4((WP) + ((ulong)(NB) * (ulong)K32 + kb0 + _s) * 32ul) ^ (uint4)(0x88888888u)); \
          const float _f = u16_to_f32((WS)[soa_sg8_idx((NB), kb0 + _s, K32, lane)]); \
          (C0) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][0][0])), _b, (int8)(0))), _f, (C0)); \
          if (m_cnt > 8u) (C1) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][1][0])), _b, (int8)(0))), _f, (C1)); \
        } \
      } while (0)

    GU_W4_G32_1NB(Wgp, Wgs, nb0, g00, g10);
    GU_W4_G32_1NB(Wgp, Wgs, nb1, g01, g11);
    GU_W4_G32_1NB(Wup, Wus, nb0, u00, u10);
    GU_W4_G32_1NB(Wup, Wus, nb1, u01, u11);
    #undef GU_W4_G32_1NB
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  const float8 as0 = m16_load_sc8_idx(X_scale, sorted_token_ids, m0, 0u, m_cnt);
  M16_STORE_MID_8X8_F16(Mid_f16, m0, 0u, m_cnt, n0 + 0u + lane, N, N_pad, g00, u00, as0);
  M16_STORE_MID_8X8_F16(Mid_f16, m0, 0u, m_cnt, n0 + 8u + lane, N, N_pad, g01, u01, as0);
  if (m_cnt > 8u) {
    const float8 as1 = m16_load_sc8_idx(X_scale, sorted_token_ids, m0, 8u, m_cnt);
    M16_STORE_MID_8X8_F16(Mid_f16, m0, 8u, m_cnt, n0 + 0u + lane, N, N_pad, g10, u10, as1);
    M16_STORE_MID_8X8_F16(Mid_f16, m0, 8u, m_cnt, n0 + 8u + lane, N, N_pad, g11, u11, as1);
  }
}

// --- 2B. W4_XE symmetric g128 Mid_f16 ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void moe_gu_w4_sym_g128_m16(__global const uchar* __restrict__ W_gate_exps,
                                     __global const uchar* __restrict__ W_up_exps,
                                     ulong gate_stride, ulong up_stride,
                                     __global const uint* __restrict__ X_i8,
                                     __global const float* __restrict__ X_scale,
                                     __global const uint* __restrict__ sorted_token_ids,
                                     __global uint* __restrict__ Mid_f16,
                                     __global const uint4* __restrict__ tile_desc,
                                     __global const uint* __restrict__ tile_count_dev,
                                     uint N, uint N_pad, uint K_pad) {
  const uint bx = get_group_id(0);
  const uint slot = get_group_id(1);
  if (slot >= tile_count_dev[0]) return;
  __local uint As[16][2][64];
  const uint4 td = tile_desc[slot];
  const uint eid = td.x, m0 = td.y, m_cnt = td.z;
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint n0 = bx * 256u + sg * 16u;
  const uint K4 = K_pad >> 2, K32 = K_pad >> 5, num_kg = K_pad >> 7;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u);
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u);
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;
  __global const uchar* Wgb = W_gate_exps + (ulong)eid * gate_stride;
  __global const uchar* Wub = W_up_exps + (ulong)eid * up_stride;
  __global const uint* Wgp = (__global const uint*)Wgb;
  __global const ushort* Wgs = (__global const ushort*)(Wgb + p1_bytes);
  __global const uint* Wup = (__global const uint*)Wub;
  __global const ushort* Wus = (__global const ushort*)(Wub + p1_bytes);

  const uint tok = (sg < m_cnt) ? sorted_token_ids[m0 + sg] : 0u;
  const uint sg_hi = sg >> 3, sg_lo = (sg & 7u) * 8u + lane;
  float8 g00 = (float8)(0.0f), g01 = (float8)(0.0f), g10 = (float8)(0.0f), g11 = (float8)(0.0f);
  float8 u00 = (float8)(0.0f), u01 = (float8)(0.0f), u10 = (float8)(0.0f), u11 = (float8)(0.0f);

  for (uint kg0 = 0u; kg0 < num_kg; kg0 += 4u) {
    const uint kg_cnt = min(4u, num_kg - kg0);
    const uint kb0 = kg0 * 4u;
    for (uint s = 0u; s < kg_cnt * 4u; ++s) {
      As[s][sg_hi][sg_lo] = (sg < m_cnt) ? X_i8[(ulong)tok * (ulong)K4 + (kb0 + s) * 8u + lane] : 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    #define GU_W4_G128_1NB(WP, WS, NB, C0, C1) \
      for (uint _g = 0u; _g < kg_cnt; ++_g) { \
        const uint _s0 = _g * 4u; \
        int8 _i0 = (int8)(0), _i1 = (int8)(0); \
        { \
          const uint8 _w = intel_sub_group_block_read8((WP) + ((ulong)(NB) * (ulong)K32 + kb0 + _s0) * 32ul); \
          const int4 _b0 = as_int4(_w.lo ^ (uint4)(0x88888888u)); \
          _i0 = intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s0 + 0u][0][0])), _b0, _i0); \
          if (m_cnt > 8u) _i1 = intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s0 + 0u][1][0])), _b0, _i1); \
          const int4 _b1 = as_int4(_w.hi ^ (uint4)(0x88888888u)); \
          _i0 = intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s0 + 1u][0][0])), _b1, _i0); \
          if (m_cnt > 8u) _i1 = intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s0 + 1u][1][0])), _b1, _i1); \
        } \
        { \
          const uint8 _w = intel_sub_group_block_read8((WP) + ((ulong)(NB) * (ulong)K32 + kb0 + _s0 + 2u) * 32ul); \
          const int4 _b2 = as_int4(_w.lo ^ (uint4)(0x88888888u)); \
          _i0 = intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s0 + 2u][0][0])), _b2, _i0); \
          if (m_cnt > 8u) _i1 = intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s0 + 2u][1][0])), _b2, _i1); \
          const int4 _b3 = as_int4(_w.hi ^ (uint4)(0x88888888u)); \
          _i0 = intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s0 + 3u][0][0])), _b3, _i0); \
          if (m_cnt > 8u) _i1 = intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s0 + 3u][1][0])), _b3, _i1); \
        } \
        const float _f = u16_to_f32((WS)[soa_sg8_idx((NB), kg0 + _g, num_kg, lane)]); \
        (C0) = fma(convert_float8(_i0), _f, (C0)); \
        if (m_cnt > 8u) (C1) = fma(convert_float8(_i1), _f, (C1)); \
      }

    GU_W4_G128_1NB(Wgp, Wgs, nb0, g00, g10);
    GU_W4_G128_1NB(Wgp, Wgs, nb1, g01, g11);
    GU_W4_G128_1NB(Wup, Wus, nb0, u00, u10);
    GU_W4_G128_1NB(Wup, Wus, nb1, u01, u11);
    #undef GU_W4_G128_1NB
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  const float8 as0 = m16_load_sc8_idx(X_scale, sorted_token_ids, m0, 0u, m_cnt);
  M16_STORE_MID_8X8_F16(Mid_f16, m0, 0u, m_cnt, n0 + 0u + lane, N, N_pad, g00, u00, as0);
  M16_STORE_MID_8X8_F16(Mid_f16, m0, 0u, m_cnt, n0 + 8u + lane, N, N_pad, g01, u01, as0);
  if (m_cnt > 8u) {
    const float8 as1 = m16_load_sc8_idx(X_scale, sorted_token_ids, m0, 8u, m_cnt);
    M16_STORE_MID_8X8_F16(Mid_f16, m0, 8u, m_cnt, n0 + 0u + lane, N, N_pad, g10, u10, as1);
    M16_STORE_MID_8X8_F16(Mid_f16, m0, 8u, m_cnt, n0 + 8u + lane, N, N_pad, g11, u11, as1);
  }
}

// --- 2C. W8_XE / Q8_0_XE g32 Mid_f16 ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void moe_gu_w8_g32_m16(__global const uchar* __restrict__ W_gate_exps,
                                __global const uchar* __restrict__ W_up_exps,
                                ulong gate_stride, ulong up_stride,
                                __global const uint* __restrict__ X_i8,
                                __global const float* __restrict__ X_scale,
                                __global const uint* __restrict__ sorted_token_ids,
                                __global uint* __restrict__ Mid_f16,
                                __global const uint4* __restrict__ tile_desc,
                                __global const uint* __restrict__ tile_count_dev,
                                uint N, uint N_pad, uint K_pad) {
  const uint bx = get_group_id(0);
  const uint slot = get_group_id(1);
  if (slot >= tile_count_dev[0]) return;
  __local uint As[16][2][64];
  const uint4 td = tile_desc[slot];
  const uint eid = td.x, m0 = td.y, m_cnt = td.z;
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint n0 = bx * 256u + sg * 16u;
  const uint K4 = K_pad >> 2, K32 = K_pad >> 5;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u);
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u);
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 256ul;
  __global const uchar* Wgb = W_gate_exps + (ulong)eid * gate_stride;
  __global const uchar* Wub = W_up_exps + (ulong)eid * up_stride;
  __global const uint* Wgp = (__global const uint*)Wgb;
  __global const ushort* Wgs = (__global const ushort*)(Wgb + p1_bytes);
  __global const uint* Wup = (__global const uint*)Wub;
  __global const ushort* Wus = (__global const ushort*)(Wub + p1_bytes);

  const uint tok = (sg < m_cnt) ? sorted_token_ids[m0 + sg] : 0u;
  const uint sg_hi = sg >> 3, sg_lo = (sg & 7u) * 8u + lane;
  float8 g00 = (float8)(0.0f), g01 = (float8)(0.0f), g10 = (float8)(0.0f), g11 = (float8)(0.0f);
  float8 u00 = (float8)(0.0f), u01 = (float8)(0.0f), u10 = (float8)(0.0f), u11 = (float8)(0.0f);

  for (uint kb0 = 0u; kb0 < K32; kb0 += 16u) {
    const uint k_cnt = min(16u, K32 - kb0);
    for (uint s = 0u; s < k_cnt; ++s) {
      As[s][sg_hi][sg_lo] = (sg < m_cnt) ? X_i8[(ulong)tok * (ulong)K4 + (kb0 + s) * 8u + lane] : 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    #define GU_W8_G32_1NB(WP, WS, NB, C0, C1) \
      for (uint _s = 0u; _s < k_cnt; ++_s) { \
        const int8 _b = as_int8(intel_sub_group_block_read8((WP) + ((ulong)(NB) * (ulong)K32 + kb0 + _s) * 64ul)); \
        const float _f = u16_to_f32((WS)[soa_sg8_idx((NB), kb0 + _s, K32, lane)]); \
        (C0) = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][0][0])), _b, (int8)(0))), _f, (C0)); \
        if (m_cnt > 8u) (C1) = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][1][0])), _b, (int8)(0))), _f, (C1)); \
      }

    GU_W8_G32_1NB(Wgp, Wgs, nb0, g00, g10);
    GU_W8_G32_1NB(Wgp, Wgs, nb1, g01, g11);
    GU_W8_G32_1NB(Wup, Wus, nb0, u00, u10);
    GU_W8_G32_1NB(Wup, Wus, nb1, u01, u11);
    #undef GU_W8_G32_1NB
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  const float8 as0 = m16_load_sc8_idx(X_scale, sorted_token_ids, m0, 0u, m_cnt);
  M16_STORE_MID_8X8_F16(Mid_f16, m0, 0u, m_cnt, n0 + 0u + lane, N, N_pad, g00, u00, as0);
  M16_STORE_MID_8X8_F16(Mid_f16, m0, 0u, m_cnt, n0 + 8u + lane, N, N_pad, g01, u01, as0);
  if (m_cnt > 8u) {
    const float8 as1 = m16_load_sc8_idx(X_scale, sorted_token_ids, m0, 8u, m_cnt);
    M16_STORE_MID_8X8_F16(Mid_f16, m0, 8u, m_cnt, n0 + 0u + lane, N, N_pad, g10, u10, as1);
    M16_STORE_MID_8X8_F16(Mid_f16, m0, 8u, m_cnt, n0 + 8u + lane, N, N_pad, g11, u11, as1);
  }
}

// --- 2D. W8_XE g128 Mid_f16 ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void moe_gu_w8_g128_m16(__global const uchar* __restrict__ W_gate_exps,
                                 __global const uchar* __restrict__ W_up_exps,
                                 ulong gate_stride, ulong up_stride,
                                 __global const uint* __restrict__ X_i8,
                                 __global const float* __restrict__ X_scale,
                                 __global const uint* __restrict__ sorted_token_ids,
                                 __global uint* __restrict__ Mid_f16,
                                 __global const uint4* __restrict__ tile_desc,
                                 __global const uint* __restrict__ tile_count_dev,
                                 uint N, uint N_pad, uint K_pad) {
  const uint bx = get_group_id(0);
  const uint slot = get_group_id(1);
  if (slot >= tile_count_dev[0]) return;
  __local uint As[16][2][64];
  const uint4 td = tile_desc[slot];
  const uint eid = td.x, m0 = td.y, m_cnt = td.z;
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint n0 = bx * 256u + sg * 16u;
  const uint K4 = K_pad >> 2, K32 = K_pad >> 5, num_kg = K_pad >> 7;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u);
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u);
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 256ul;
  __global const uchar* Wgb = W_gate_exps + (ulong)eid * gate_stride;
  __global const uchar* Wub = W_up_exps + (ulong)eid * up_stride;
  __global const uint* Wgp = (__global const uint*)Wgb;
  __global const ushort* Wgs = (__global const ushort*)(Wgb + p1_bytes);
  __global const uint* Wup = (__global const uint*)Wub;
  __global const ushort* Wus = (__global const ushort*)(Wub + p1_bytes);

  const uint tok = (sg < m_cnt) ? sorted_token_ids[m0 + sg] : 0u;
  const uint sg_hi = sg >> 3, sg_lo = (sg & 7u) * 8u + lane;
  float8 g00 = (float8)(0.0f), g01 = (float8)(0.0f), g10 = (float8)(0.0f), g11 = (float8)(0.0f);
  float8 u00 = (float8)(0.0f), u01 = (float8)(0.0f), u10 = (float8)(0.0f), u11 = (float8)(0.0f);

  for (uint kg0 = 0u; kg0 < num_kg; kg0 += 4u) {
    const uint kg_cnt = min(4u, num_kg - kg0);
    const uint kb0 = kg0 * 4u;
    for (uint s = 0u; s < kg_cnt * 4u; ++s) {
      As[s][sg_hi][sg_lo] = (sg < m_cnt) ? X_i8[(ulong)tok * (ulong)K4 + (kb0 + s) * 8u + lane] : 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    #define GU_W8_G128_1NB(WP, WS, NB, C0, C1) \
      for (uint _g = 0u; _g < kg_cnt; ++_g) { \
        const uint _s0 = _g * 4u; \
        int8 _i0 = (int8)(0), _i1 = (int8)(0); \
        for (uint _ks = 0u; _ks < 4u; ++_ks) { \
          const int8 _b = as_int8(intel_sub_group_block_read8((WP) + ((ulong)(NB) * (ulong)K32 + kb0 + _s0 + _ks) * 64ul)); \
          _i0 = intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s0 + _ks][0][0])), _b, _i0); \
          if (m_cnt > 8u) _i1 = intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s0 + _ks][1][0])), _b, _i1); \
        } \
        const float _f = u16_to_f32((WS)[soa_sg8_idx((NB), kg0 + _g, num_kg, lane)]); \
        (C0) = fma(convert_float8(_i0), _f, (C0)); \
        if (m_cnt > 8u) (C1) = fma(convert_float8(_i1), _f, (C1)); \
      }

    GU_W8_G128_1NB(Wgp, Wgs, nb0, g00, g10);
    GU_W8_G128_1NB(Wgp, Wgs, nb1, g01, g11);
    GU_W8_G128_1NB(Wup, Wus, nb0, u00, u10);
    GU_W8_G128_1NB(Wup, Wus, nb1, u01, u11);
    #undef GU_W8_G128_1NB
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  const float8 as0 = m16_load_sc8_idx(X_scale, sorted_token_ids, m0, 0u, m_cnt);
  M16_STORE_MID_8X8_F16(Mid_f16, m0, 0u, m_cnt, n0 + 0u + lane, N, N_pad, g00, u00, as0);
  M16_STORE_MID_8X8_F16(Mid_f16, m0, 0u, m_cnt, n0 + 8u + lane, N, N_pad, g01, u01, as0);
  if (m_cnt > 8u) {
    const float8 as1 = m16_load_sc8_idx(X_scale, sorted_token_ids, m0, 8u, m_cnt);
    M16_STORE_MID_8X8_F16(Mid_f16, m0, 8u, m_cnt, n0 + 0u + lane, N, N_pad, g10, u10, as1);
    M16_STORE_MID_8X8_F16(Mid_f16, m0, 8u, m_cnt, n0 + 8u + lane, N, N_pad, g11, u11, as1);
  }
}

// --- 2E. IQ4_XS_XE Mid_f16 ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void moe_gu_iq4_xs_m16(__global const uchar* __restrict__ W_gate_exps,
                                __global const uchar* __restrict__ W_up_exps,
                                ulong gate_stride, ulong up_stride,
                                __global const uint* __restrict__ X_i8,
                                __global const float* __restrict__ X_scale,
                                __global const uint* __restrict__ sorted_token_ids,
                                __global uint* __restrict__ Mid_f16,
                                __global const uint4* __restrict__ tile_desc,
                                __global const uint* __restrict__ tile_count_dev,
                                uint N, uint N_pad, uint K_pad) {
  const uint bx = get_group_id(0);
  const uint slot = get_group_id(1);
  if (slot >= tile_count_dev[0]) return;
  __local uint As[16][2][64];
  const uint4 td = tile_desc[slot];
  const uint eid = td.x, m0 = td.y, m_cnt = td.z;
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint n0 = bx * 256u + sg * 16u;
  const uint K4 = K_pad >> 2, K32 = K_pad >> 5, kb256 = K32 >> 3;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u);
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u);
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)K32 * 8ul;
  __global const uchar* Wgb = W_gate_exps + (ulong)eid * gate_stride;
  __global const uchar* Wub = W_up_exps + (ulong)eid * up_stride;
  __global const uint* Wgp1 = (__global const uint*)Wgb;
  __global const char* Wgp2 = (__global const char*)(Wgb + p1_bytes);
  __global const ushort* Wgp3 = (__global const ushort*)(Wgb + p1_bytes + p2_bytes);
  __global const uint* Wup1 = (__global const uint*)Wub;
  __global const char* Wup2 = (__global const char*)(Wub + p1_bytes);
  __global const ushort* Wup3 = (__global const ushort*)(Wub + p1_bytes + p2_bytes);

  const uint tok = (sg < m_cnt) ? sorted_token_ids[m0 + sg] : 0u;
  const uint sg_hi = sg >> 3, sg_lo = (sg & 7u) * 8u + lane;
  float8 g00 = (float8)(0.0f), g01 = (float8)(0.0f), g10 = (float8)(0.0f), g11 = (float8)(0.0f);
  float8 u00 = (float8)(0.0f), u01 = (float8)(0.0f), u10 = (float8)(0.0f), u11 = (float8)(0.0f);

  for (uint kb0 = 0u; kb0 < K32; kb0 += 16u) {
    const uint k_cnt = min(16u, K32 - kb0);
    for (uint s = 0u; s < k_cnt; ++s) {
      As[s][sg_hi][sg_lo] = (sg < m_cnt) ? X_i8[(ulong)tok * (ulong)K4 + (kb0 + s) * 8u + lane] : 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    #define GU_IQ4_1NB(P1, P2, P3, NB, C0, C1) \
      for (uint _s = 0u; _s < k_cnt; ++_s) { \
        const uint _kb = kb0 + _s; \
        const int8 _b = m16_unpack_iq4_raw_to_i8(intel_sub_group_block_read4((P1) + ((ulong)(NB) * (ulong)K32 + _kb) * 32ul)); \
        const float _f = u16_to_f32((P3)[soa_sg8_idx((NB), _kb >> 3, kb256, lane)]) * (float)(P2)[soa_sg8_idx((NB), _kb, K32, lane)]; \
        (C0) = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][0][0])), _b, (int8)(0))), _f, (C0)); \
        if (m_cnt > 8u) (C1) = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][1][0])), _b, (int8)(0))), _f, (C1)); \
      }

    GU_IQ4_1NB(Wgp1, Wgp2, Wgp3, nb0, g00, g10);
    GU_IQ4_1NB(Wgp1, Wgp2, Wgp3, nb1, g01, g11);
    GU_IQ4_1NB(Wup1, Wup2, Wup3, nb0, u00, u10);
    GU_IQ4_1NB(Wup1, Wup2, Wup3, nb1, u01, u11);
    #undef GU_IQ4_1NB
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  const float8 as0 = m16_load_sc8_idx(X_scale, sorted_token_ids, m0, 0u, m_cnt);
  M16_STORE_MID_8X8_F16(Mid_f16, m0, 0u, m_cnt, n0 + 0u + lane, N, N_pad, g00, u00, as0);
  M16_STORE_MID_8X8_F16(Mid_f16, m0, 0u, m_cnt, n0 + 8u + lane, N, N_pad, g01, u01, as0);
  if (m_cnt > 8u) {
    const float8 as1 = m16_load_sc8_idx(X_scale, sorted_token_ids, m0, 8u, m_cnt);
    M16_STORE_MID_8X8_F16(Mid_f16, m0, 8u, m_cnt, n0 + 0u + lane, N, N_pad, g10, u10, as1);
    M16_STORE_MID_8X8_F16(Mid_f16, m0, 8u, m_cnt, n0 + 8u + lane, N, N_pad, g11, u11, as1);
  }
}

// --- 2F. FP16_XE Mid_f16 ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void moe_gu_fp16_m16(__global const uchar* __restrict__ W_gate_exps,
                              __global const uchar* __restrict__ W_up_exps,
                              ulong gate_stride, ulong up_stride,
                              __global const uint* __restrict__ X_f16,
                              __global const uint* __restrict__ sorted_token_ids,
                              __global uint* __restrict__ Mid_f16,
                              __global const uint4* __restrict__ tile_desc,
                              __global const uint* __restrict__ tile_count_dev,
                              uint N, uint N_pad, uint K_pad) {
  const uint bx = get_group_id(0);
  const uint slot = get_group_id(1);
  if (slot >= tile_count_dev[0]) return;
  __local uint As[16][2][64];
  const uint4 td = tile_desc[slot];
  const uint eid = td.x, m0 = td.y, m_cnt = td.z;
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint n0 = bx * 256u + sg * 16u;
  const uint K2 = K_pad >> 1, K16 = K_pad >> 4;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u);
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u);
  __global const uint* Wgp = (__global const uint*)(W_gate_exps + (ulong)eid * gate_stride);
  __global const uint* Wup = (__global const uint*)(W_up_exps + (ulong)eid * up_stride);

  const uint tok = (sg < m_cnt) ? sorted_token_ids[m0 + sg] : 0u;
  const uint sg_hi = sg >> 3, sg_lo = (sg & 7u) * 8u + lane;
  float8 g00 = (float8)(0.0f), g01 = (float8)(0.0f), g10 = (float8)(0.0f), g11 = (float8)(0.0f);
  float8 u00 = (float8)(0.0f), u01 = (float8)(0.0f), u10 = (float8)(0.0f), u11 = (float8)(0.0f);

  for (uint kb0 = 0u; kb0 < K16; kb0 += 16u) {
    const uint k_cnt = min(16u, K16 - kb0);
    for (uint s = 0u; s < k_cnt; ++s) {
      As[s][sg_hi][sg_lo] = (sg < m_cnt) ? X_f16[(ulong)tok * (ulong)K2 + (kb0 + s) * 8u + lane] : 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    #define GU_FP16_1NB(WP, NB, C0, C1) \
      for (uint _s = 0u; _s < k_cnt; ++_s) { \
        const int8 _b = as_int8(intel_sub_group_block_read8((WP) + ((ulong)(NB) * (ulong)K16 + kb0 + _s) * 64ul)); \
        (C0) = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[_s][0][0])), _b, (C0)); \
        if (m_cnt > 8u) (C1) = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[_s][1][0])), _b, (C1)); \
      }

    GU_FP16_1NB(Wgp, nb0, g00, g10);
    GU_FP16_1NB(Wgp, nb1, g01, g11);
    GU_FP16_1NB(Wup, nb0, u00, u10);
    GU_FP16_1NB(Wup, nb1, u01, u11);
    #undef GU_FP16_1NB
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  M16_STORE_MID_8X8_F16_UNSCALED(Mid_f16, m0, 0u, m_cnt, n0 + 0u + lane, N, N_pad, g00, u00);
  M16_STORE_MID_8X8_F16_UNSCALED(Mid_f16, m0, 0u, m_cnt, n0 + 8u + lane, N, N_pad, g01, u01);
  if (m_cnt > 8u) {
    M16_STORE_MID_8X8_F16_UNSCALED(Mid_f16, m0, 8u, m_cnt, n0 + 0u + lane, N, N_pad, g10, u10);
    M16_STORE_MID_8X8_F16_UNSCALED(Mid_f16, m0, 8u, m_cnt, n0 + 8u + lane, N, N_pad, g11, u11);
  }
}

// ============================================================================
// 3. Down Projection (16 SGs, BN=512, 128-GRF, Software-Pipelined -> Out_f16!)
//    1-barrier K<=512 fast path + generic K>512 path.
// ============================================================================

// --- 3A. W4_XE symmetric g32 Down (16 SGs, BN=512, software-pipelined -> Out_f32!) ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void moe_dn_w4_sym_g32_m16(__global const uchar* __restrict__ W_down_exps,
                                    ulong down_stride,
                                    __global const uint* __restrict__ Mid_i8,
                                    __global const float* __restrict__ Mid_scale,
                                    __global float* __restrict__ Out_f32,
                                    __global const uint4* __restrict__ tile_desc,
                                    __global const uint* __restrict__ tile_count_dev,
                                    uint N, uint K_pad) {
  const uint bx = get_group_id(0);
  const uint slot = get_group_id(1);
  if (slot >= tile_count_dev[0]) return;
  __local uint As[16][2][64];
  const uint4 td = tile_desc[slot];
  const uint eid = td.x, m0 = td.y, m_cnt = td.z;
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint n0 = bx * 512u + sg * 32u;
  const uint K4 = K_pad >> 2, K32 = K_pad >> 5;
  const uint nb_cnt = (N + 7u) >> 3;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;
  __global const uchar* Wdb = W_down_exps + (ulong)eid * down_stride;
  __global const uint* Wdp = (__global const uint*)Wdb;
  __global const ushort* Wds = (__global const ushort*)(Wdb + p1_bytes);
  const uint sg_hi = sg >> 3, sg_lo = (sg & 7u) * 8u + lane;
  const float8 as0 = m16_load_sc8_lin(Mid_scale, m0, 0u, m_cnt);
  const float8 as1 = m16_load_sc8_lin(Mid_scale, m0, 8u, m_cnt);

  #define DN_W4_G32_PIPE(KB0, KCNT) \
    do { \
      const uint _keven = (KCNT) & ~1u; \
      if (_keven > 0u) { \
        uint8 _wc = intel_sub_group_block_read8(Wdp + ((ulong)nb * (ulong)K32 + (KB0)) * 32ul); \
        ushort2 _scc = intel_sub_group_block_read_us2(Wds + ((ulong)nb * (ulong)K32 + (KB0)) * 8ul); \
        for (uint _s = 0u; _s < _keven; _s += 2u) { \
          uint8 _wn; ushort2 _scn; \
          if (_s + 2u < _keven) { \
            _wn = intel_sub_group_block_read8(Wdp + ((ulong)nb * (ulong)K32 + (KB0) + _s + 2u) * 32ul); \
            _scn = intel_sub_group_block_read_us2(Wds + ((ulong)nb * (ulong)K32 + (KB0) + _s + 2u) * 8ul); \
          } \
          { \
            const int4 _b0 = as_int4(_wc.lo ^ (uint4)(0x88888888u)); \
            const float _f0 = u16_to_f32(_scc.x); \
            c0 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][0][0])), _b0, (int8)(0))), _f0, c0); \
            if (m_cnt > 8u) c1 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][1][0])), _b0, (int8)(0))), _f0, c1); \
          } \
          { \
            const int4 _b1 = as_int4(_wc.hi ^ (uint4)(0x88888888u)); \
            const float _f1 = u16_to_f32(_scc.y); \
            c0 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s + 1u][0][0])), _b1, (int8)(0))), _f1, c0); \
            if (m_cnt > 8u) c1 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s + 1u][1][0])), _b1, (int8)(0))), _f1, c1); \
          } \
          _wc = _wn; _scc = _scn; \
        } \
      } \
      if ((KCNT) > _keven) { \
        const uint _s = _keven; \
        const int4 _b = as_int4(intel_sub_group_block_read4(Wdp + ((ulong)nb * (ulong)K32 + (KB0) + _s) * 32ul) ^ (uint4)(0x88888888u)); \
        const float _f = u16_to_f32(Wds[soa_sg8_idx(nb, (KB0) + _s, K32, lane)]); \
        c0 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][0][0])), _b, (int8)(0))), _f, c0); \
        if (m_cnt > 8u) c1 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][1][0])), _b, (int8)(0))), _f, c1); \
      } \
    } while (0)

  if (K32 <= 16u) {
    for (uint s = 0u; s < K32; ++s) {
      As[s][sg_hi][sg_lo] = (sg < m_cnt) ? Mid_i8[(ulong)(m0 + sg) * (ulong)K4 + s * 8u + lane] : 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint bi = 0u; bi < 4u; ++bi) {
      const uint nb = min((n0 >> 3) + bi, nb_cnt - 1u);
      float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f);
      DN_W4_G32_PIPE(0u, K32);
      M16_STORE_OUT_8X8_F32(Out_f32, m0, 0u, m_cnt, n0 + bi * 8u + lane, N, c0, as0);
      if (m_cnt > 8u) M16_STORE_OUT_8X8_F32(Out_f32, m0, 8u, m_cnt, n0 + bi * 8u + lane, N, c1, as1);
    }
  } else {
    for (uint bi = 0u; bi < 4u; ++bi) {
      const uint nb = min((n0 >> 3) + bi, nb_cnt - 1u);
      float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f);
      for (uint kb0 = 0u; kb0 < K32; kb0 += 16u) {
        const uint k_cnt = min(16u, K32 - kb0);
        for (uint s = 0u; s < k_cnt; ++s) {
          As[s][sg_hi][sg_lo] = (sg < m_cnt) ? Mid_i8[(ulong)(m0 + sg) * (ulong)K4 + (kb0 + s) * 8u + lane] : 0u;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        DN_W4_G32_PIPE(kb0, k_cnt);
        barrier(CLK_LOCAL_MEM_FENCE);
      }
      M16_STORE_OUT_8X8_F32(Out_f32, m0, 0u, m_cnt, n0 + bi * 8u + lane, N, c0, as0);
      if (m_cnt > 8u) M16_STORE_OUT_8X8_F32(Out_f32, m0, 8u, m_cnt, n0 + bi * 8u + lane, N, c1, as1);
    }
  }
  #undef DN_W4_G32_PIPE
}

// --- 3B. W4_XE symmetric g128 Down (16 SGs, BN=512, 4x INT32 accum -> Out_f32!) ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void moe_dn_w4_sym_g128_m16(__global const uchar* __restrict__ W_down_exps,
                                     ulong down_stride,
                                     __global const uint* __restrict__ Mid_i8,
                                     __global const float* __restrict__ Mid_scale,
                                     __global float* __restrict__ Out_f32,
                                     __global const uint4* __restrict__ tile_desc,
                                     __global const uint* __restrict__ tile_count_dev,
                                     uint N, uint K_pad) {
  const uint bx = get_group_id(0);
  const uint slot = get_group_id(1);
  if (slot >= tile_count_dev[0]) return;
  __local uint As[16][2][64];
  const uint4 td = tile_desc[slot];
  const uint eid = td.x, m0 = td.y, m_cnt = td.z;
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint n0 = bx * 512u + sg * 32u;
  const uint K4 = K_pad >> 2, K32 = K_pad >> 5, num_kg = K_pad >> 7;
  const uint nb_cnt = (N + 7u) >> 3;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;
  __global const uchar* Wdb = W_down_exps + (ulong)eid * down_stride;
  __global const uint* Wdp = (__global const uint*)Wdb;
  __global const ushort* Wds = (__global const ushort*)(Wdb + p1_bytes);
  const uint sg_hi = sg >> 3, sg_lo = (sg & 7u) * 8u + lane;
  const float8 as0 = m16_load_sc8_lin(Mid_scale, m0, 0u, m_cnt);
  const float8 as1 = m16_load_sc8_lin(Mid_scale, m0, 8u, m_cnt);

  #define DN_W4_G128_BODY(KB0, KG0, KGCNT) \
    for (uint _g = 0u; _g < (KGCNT); ++_g) { \
      const uint _s0 = _g * 4u; \
      int8 _i0 = (int8)(0), _i1 = (int8)(0); \
      const uint8 _w0 = intel_sub_group_block_read8(Wdp + ((ulong)nb * (ulong)K32 + (KB0) + _s0) * 32ul); \
      const uint8 _w1 = intel_sub_group_block_read8(Wdp + ((ulong)nb * (ulong)K32 + (KB0) + _s0 + 2u) * 32ul); \
      { \
        const int4 _b0 = as_int4(_w0.lo ^ (uint4)(0x88888888u)); \
        _i0 = intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s0 + 0u][0][0])), _b0, _i0); \
        if (m_cnt > 8u) _i1 = intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s0 + 0u][1][0])), _b0, _i1); \
        const int4 _b1 = as_int4(_w0.hi ^ (uint4)(0x88888888u)); \
        _i0 = intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s0 + 1u][0][0])), _b1, _i0); \
        if (m_cnt > 8u) _i1 = intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s0 + 1u][1][0])), _b1, _i1); \
      } \
      { \
        const int4 _b2 = as_int4(_w1.lo ^ (uint4)(0x88888888u)); \
        _i0 = intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s0 + 2u][0][0])), _b2, _i0); \
        if (m_cnt > 8u) _i1 = intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s0 + 2u][1][0])), _b2, _i1); \
        const int4 _b3 = as_int4(_w1.hi ^ (uint4)(0x88888888u)); \
        _i0 = intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s0 + 3u][0][0])), _b3, _i0); \
        if (m_cnt > 8u) _i1 = intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s0 + 3u][1][0])), _b3, _i1); \
      } \
      const float _f = u16_to_f32(Wds[soa_sg8_idx(nb, (KG0) + _g, num_kg, lane)]); \
      c0 = fma(convert_float8(_i0), _f, c0); \
      if (m_cnt > 8u) c1 = fma(convert_float8(_i1), _f, c1); \
    }

  if (num_kg <= 4u) {
    for (uint s = 0u; s < num_kg * 4u; ++s) {
      As[s][sg_hi][sg_lo] = (sg < m_cnt) ? Mid_i8[(ulong)(m0 + sg) * (ulong)K4 + s * 8u + lane] : 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint bi = 0u; bi < 4u; ++bi) {
      const uint nb = min((n0 >> 3) + bi, nb_cnt - 1u);
      float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f);
      DN_W4_G128_BODY(0u, 0u, num_kg);
      M16_STORE_OUT_8X8_F32(Out_f32, m0, 0u, m_cnt, n0 + bi * 8u + lane, N, c0, as0);
      if (m_cnt > 8u) M16_STORE_OUT_8X8_F32(Out_f32, m0, 8u, m_cnt, n0 + bi * 8u + lane, N, c1, as1);
    }
  } else {
    for (uint bi = 0u; bi < 4u; ++bi) {
      const uint nb = min((n0 >> 3) + bi, nb_cnt - 1u);
      float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f);
      for (uint kg0 = 0u; kg0 < num_kg; kg0 += 4u) {
        const uint kg_cnt = min(4u, num_kg - kg0);
        const uint kb0 = kg0 * 4u;
        for (uint s = 0u; s < kg_cnt * 4u; ++s) {
          As[s][sg_hi][sg_lo] = (sg < m_cnt) ? Mid_i8[(ulong)(m0 + sg) * (ulong)K4 + (kb0 + s) * 8u + lane] : 0u;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        DN_W4_G128_BODY(kb0, kg0, kg_cnt);
        barrier(CLK_LOCAL_MEM_FENCE);
      }
      M16_STORE_OUT_8X8_F32(Out_f32, m0, 0u, m_cnt, n0 + bi * 8u + lane, N, c0, as0);
      if (m_cnt > 8u) M16_STORE_OUT_8X8_F32(Out_f32, m0, 8u, m_cnt, n0 + bi * 8u + lane, N, c1, as1);
    }
  }
  #undef DN_W4_G128_BODY
}

// --- 3C. W8_XE / Q8_0_XE g32 Down (software-pipelined -> Out_f16) ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void moe_dn_w8_g32_m16(__global const uchar* __restrict__ W_down_exps,
                                ulong down_stride,
                                __global const uint* __restrict__ Mid_i8,
                                __global const float* __restrict__ Mid_scale,
                                __global float* __restrict__ Out_f32,
                                __global const uint4* __restrict__ tile_desc,
                                __global const uint* __restrict__ tile_count_dev,
                                uint N, uint K_pad) {
  const uint bx = get_group_id(0);
  const uint slot = get_group_id(1);
  if (slot >= tile_count_dev[0]) return;
  __local uint As[16][2][64];
  const uint4 td = tile_desc[slot];
  const uint eid = td.x, m0 = td.y, m_cnt = td.z;
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint n0 = bx * 512u + sg * 32u;
  const uint K4 = K_pad >> 2, K32 = K_pad >> 5;
  const uint nb_cnt = (N + 7u) >> 3;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 256ul;
  __global const uchar* Wdb = W_down_exps + (ulong)eid * down_stride;
  __global const uint* Wdp = (__global const uint*)Wdb;
  __global const ushort* Wds = (__global const ushort*)(Wdb + p1_bytes);
  const uint sg_hi = sg >> 3, sg_lo = (sg & 7u) * 8u + lane;
  const float8 as0 = m16_load_sc8_lin(Mid_scale, m0, 0u, m_cnt);
  const float8 as1 = m16_load_sc8_lin(Mid_scale, m0, 8u, m_cnt);

  #define DN_W8_G32_PIPE(KB0, KCNT) \
    do { \
      if ((KCNT) > 0u) { \
        int8 _bc = as_int8(intel_sub_group_block_read8(Wdp + ((ulong)nb * (ulong)K32 + (KB0)) * 64ul)); \
        ushort _sc = Wds[soa_sg8_idx(nb, (KB0), K32, lane)]; \
        for (uint _s = 0u; _s < (KCNT); ++_s) { \
          int8 _bn; ushort _sn; \
          if (_s + 1u < (KCNT)) { \
            _bn = as_int8(intel_sub_group_block_read8(Wdp + ((ulong)nb * (ulong)K32 + (KB0) + _s + 1u) * 64ul)); \
            _sn = Wds[soa_sg8_idx(nb, (KB0) + _s + 1u, K32, lane)]; \
          } \
          const float _f = u16_to_f32(_sc); \
          c0 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][0][0])), _bc, (int8)(0))), _f, c0); \
          if (m_cnt > 8u) c1 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][1][0])), _bc, (int8)(0))), _f, c1); \
          _bc = _bn; _sc = _sn; \
        } \
      } \
    } while (0)

  if (K32 <= 16u) {
    for (uint s = 0u; s < K32; ++s) {
      As[s][sg_hi][sg_lo] = (sg < m_cnt) ? Mid_i8[(ulong)(m0 + sg) * (ulong)K4 + s * 8u + lane] : 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint bi = 0u; bi < 4u; ++bi) {
      const uint nb = min((n0 >> 3) + bi, nb_cnt - 1u);
      float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f);
      DN_W8_G32_PIPE(0u, K32);
      M16_STORE_OUT_8X8_F32(Out_f32, m0, 0u, m_cnt, n0 + bi * 8u + lane, N, c0, as0);
      if (m_cnt > 8u) M16_STORE_OUT_8X8_F32(Out_f32, m0, 8u, m_cnt, n0 + bi * 8u + lane, N, c1, as1);
    }
  } else {
    for (uint bi = 0u; bi < 4u; ++bi) {
      const uint nb = min((n0 >> 3) + bi, nb_cnt - 1u);
      float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f);
      for (uint kb0 = 0u; kb0 < K32; kb0 += 16u) {
        const uint k_cnt = min(16u, K32 - kb0);
        for (uint s = 0u; s < k_cnt; ++s) {
          As[s][sg_hi][sg_lo] = (sg < m_cnt) ? Mid_i8[(ulong)(m0 + sg) * (ulong)K4 + (kb0 + s) * 8u + lane] : 0u;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        DN_W8_G32_PIPE(kb0, k_cnt);
        barrier(CLK_LOCAL_MEM_FENCE);
      }
      M16_STORE_OUT_8X8_F32(Out_f32, m0, 0u, m_cnt, n0 + bi * 8u + lane, N, c0, as0);
      if (m_cnt > 8u) M16_STORE_OUT_8X8_F32(Out_f32, m0, 8u, m_cnt, n0 + bi * 8u + lane, N, c1, as1);
    }
  }
  #undef DN_W8_G32_PIPE
}

// --- 3D. W8_XE g128 Down (software-pipelined -> Out_f16) ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void moe_dn_w8_g128_m16(__global const uchar* __restrict__ W_down_exps,
                                 ulong down_stride,
                                 __global const uint* __restrict__ Mid_i8,
                                 __global const float* __restrict__ Mid_scale,
                                 __global float* __restrict__ Out_f32,
                                 __global const uint4* __restrict__ tile_desc,
                                 __global const uint* __restrict__ tile_count_dev,
                                 uint N, uint K_pad) {
  const uint bx = get_group_id(0);
  const uint slot = get_group_id(1);
  if (slot >= tile_count_dev[0]) return;
  __local uint As[16][2][64];
  const uint4 td = tile_desc[slot];
  const uint eid = td.x, m0 = td.y, m_cnt = td.z;
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint n0 = bx * 512u + sg * 32u;
  const uint K4 = K_pad >> 2, K32 = K_pad >> 5, num_kg = K_pad >> 7;
  const uint nb_cnt = (N + 7u) >> 3;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 256ul;
  __global const uchar* Wdb = W_down_exps + (ulong)eid * down_stride;
  __global const uint* Wdp = (__global const uint*)Wdb;
  __global const ushort* Wds = (__global const ushort*)(Wdb + p1_bytes);
  const uint sg_hi = sg >> 3, sg_lo = (sg & 7u) * 8u + lane;
  const float8 as0 = m16_load_sc8_lin(Mid_scale, m0, 0u, m_cnt);
  const float8 as1 = m16_load_sc8_lin(Mid_scale, m0, 8u, m_cnt);

  #define DN_W8_G128_BODY(KB0, KG0, KGCNT) \
    for (uint _g = 0u; _g < (KGCNT); ++_g) { \
      const uint _s0 = _g * 4u; \
      int8 _i0 = (int8)(0), _i1 = (int8)(0); \
      int8 _bc = as_int8(intel_sub_group_block_read8(Wdp + ((ulong)nb * (ulong)K32 + (KB0) + _s0) * 64ul)); \
      for (uint _ks = 0u; _ks < 4u; ++_ks) { \
        int8 _bn; \
        if (_ks + 1u < 4u) _bn = as_int8(intel_sub_group_block_read8(Wdp + ((ulong)nb * (ulong)K32 + (KB0) + _s0 + _ks + 1u) * 64ul)); \
        _i0 = intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s0 + _ks][0][0])), _bc, _i0); \
        if (m_cnt > 8u) _i1 = intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s0 + _ks][1][0])), _bc, _i1); \
        _bc = _bn; \
      } \
      const float _f = u16_to_f32(Wds[soa_sg8_idx(nb, (KG0) + _g, num_kg, lane)]); \
      c0 = fma(convert_float8(_i0), _f, c0); \
      if (m_cnt > 8u) c1 = fma(convert_float8(_i1), _f, c1); \
    }

  if (num_kg <= 4u) {
    for (uint s = 0u; s < num_kg * 4u; ++s) {
      As[s][sg_hi][sg_lo] = (sg < m_cnt) ? Mid_i8[(ulong)(m0 + sg) * (ulong)K4 + s * 8u + lane] : 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint bi = 0u; bi < 4u; ++bi) {
      const uint nb = min((n0 >> 3) + bi, nb_cnt - 1u);
      float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f);
      DN_W8_G128_BODY(0u, 0u, num_kg);
      M16_STORE_OUT_8X8_F32(Out_f32, m0, 0u, m_cnt, n0 + bi * 8u + lane, N, c0, as0);
      if (m_cnt > 8u) M16_STORE_OUT_8X8_F32(Out_f32, m0, 8u, m_cnt, n0 + bi * 8u + lane, N, c1, as1);
    }
  } else {
    for (uint bi = 0u; bi < 4u; ++bi) {
      const uint nb = min((n0 >> 3) + bi, nb_cnt - 1u);
      float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f);
      for (uint kg0 = 0u; kg0 < num_kg; kg0 += 4u) {
        const uint kg_cnt = min(4u, num_kg - kg0);
        const uint kb0 = kg0 * 4u;
        for (uint s = 0u; s < kg_cnt * 4u; ++s) {
          As[s][sg_hi][sg_lo] = (sg < m_cnt) ? Mid_i8[(ulong)(m0 + sg) * (ulong)K4 + (kb0 + s) * 8u + lane] : 0u;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        DN_W8_G128_BODY(kb0, kg0, kg_cnt);
        barrier(CLK_LOCAL_MEM_FENCE);
      }
      M16_STORE_OUT_8X8_F32(Out_f32, m0, 0u, m_cnt, n0 + bi * 8u + lane, N, c0, as0);
      if (m_cnt > 8u) M16_STORE_OUT_8X8_F32(Out_f32, m0, 8u, m_cnt, n0 + bi * 8u + lane, N, c1, as1);
    }
  }
  #undef DN_W8_G128_BODY
}

// --- 3E. IQ4_XS_XE Down (Out_f16) ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void moe_dn_iq4_xs_m16(__global const uchar* __restrict__ W_down_exps,
                                ulong down_stride,
                                __global const uint* __restrict__ Mid_i8,
                                __global const float* __restrict__ Mid_scale,
                                __global float* __restrict__ Out_f32,
                                __global const uint4* __restrict__ tile_desc,
                                __global const uint* __restrict__ tile_count_dev,
                                uint N, uint K_pad) {
  const uint bx = get_group_id(0);
  const uint slot = get_group_id(1);
  if (slot >= tile_count_dev[0]) return;
  __local uint As[16][2][64];
  const uint4 td = tile_desc[slot];
  const uint eid = td.x, m0 = td.y, m_cnt = td.z;
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint n0 = bx * 512u + sg * 32u;
  const uint K4 = K_pad >> 2, K32 = K_pad >> 5, kb256 = K32 >> 3;
  const uint nb_cnt = (N + 7u) >> 3;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)K32 * 8ul;
  __global const uchar* Wdb = W_down_exps + (ulong)eid * down_stride;
  __global const uint* Wdp1 = (__global const uint*)Wdb;
  __global const char* Wdp2 = (__global const char*)(Wdb + p1_bytes);
  __global const ushort* Wdp3 = (__global const ushort*)(Wdb + p1_bytes + p2_bytes);
  const uint sg_hi = sg >> 3, sg_lo = (sg & 7u) * 8u + lane;
  const float8 as0 = m16_load_sc8_lin(Mid_scale, m0, 0u, m_cnt);
  const float8 as1 = m16_load_sc8_lin(Mid_scale, m0, 8u, m_cnt);

  if (K32 <= 16u) {
    for (uint s = 0u; s < K32; ++s) {
      As[s][sg_hi][sg_lo] = (sg < m_cnt) ? Mid_i8[(ulong)(m0 + sg) * (ulong)K4 + s * 8u + lane] : 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint bi = 0u; bi < 4u; ++bi) {
      const uint nb = min((n0 >> 3) + bi, nb_cnt - 1u);
      float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f);
      for (uint s = 0u; s < K32; ++s) {
        const int8 b = m16_unpack_iq4_raw_to_i8(intel_sub_group_block_read4(Wdp1 + ((ulong)nb * (ulong)K32 + s) * 32ul));
        const float f = u16_to_f32(Wdp3[soa_sg8_idx(nb, s >> 3, kb256, lane)]) * (float)Wdp2[soa_sg8_idx(nb, s, K32, lane)];
        c0 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[s][0][0])), b, (int8)(0))), f, c0);
        if (m_cnt > 8u) c1 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[s][1][0])), b, (int8)(0))), f, c1);
      }
      M16_STORE_OUT_8X8_F32(Out_f32, m0, 0u, m_cnt, n0 + bi * 8u + lane, N, c0, as0);
      if (m_cnt > 8u) M16_STORE_OUT_8X8_F32(Out_f32, m0, 8u, m_cnt, n0 + bi * 8u + lane, N, c1, as1);
    }
  } else {
    for (uint bi = 0u; bi < 4u; ++bi) {
      const uint nb = min((n0 >> 3) + bi, nb_cnt - 1u);
      float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f);
      for (uint kb0 = 0u; kb0 < K32; kb0 += 16u) {
        const uint k_cnt = min(16u, K32 - kb0);
        for (uint s = 0u; s < k_cnt; ++s) {
          As[s][sg_hi][sg_lo] = (sg < m_cnt) ? Mid_i8[(ulong)(m0 + sg) * (ulong)K4 + (kb0 + s) * 8u + lane] : 0u;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint s = 0u; s < k_cnt; ++s) {
          const uint kb = kb0 + s;
          const int8 b = m16_unpack_iq4_raw_to_i8(intel_sub_group_block_read4(Wdp1 + ((ulong)nb * (ulong)K32 + kb) * 32ul));
          const float f = u16_to_f32(Wdp3[soa_sg8_idx(nb, kb >> 3, kb256, lane)]) * (float)Wdp2[soa_sg8_idx(nb, kb, K32, lane)];
          c0 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[s][0][0])), b, (int8)(0))), f, c0);
          if (m_cnt > 8u) c1 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[s][1][0])), b, (int8)(0))), f, c1);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
      }
      M16_STORE_OUT_8X8_F32(Out_f32, m0, 0u, m_cnt, n0 + bi * 8u + lane, N, c0, as0);
      if (m_cnt > 8u) M16_STORE_OUT_8X8_F32(Out_f32, m0, 8u, m_cnt, n0 + bi * 8u + lane, N, c1, as1);
    }
  }
}

// --- 3F. FP16_XE Down (Out_f16) ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void moe_dn_fp16_m16(__global const uchar* __restrict__ W_down_exps,
                              ulong down_stride,
                              __global const uint* __restrict__ Mid_f16,
                              __global float* __restrict__ Out_f32,
                              __global const uint4* __restrict__ tile_desc,
                              __global const uint* __restrict__ tile_count_dev,
                              uint N, uint K_pad) {
  const uint bx = get_group_id(0);
  const uint slot = get_group_id(1);
  if (slot >= tile_count_dev[0]) return;
  __local uint As[16][2][64];
  const uint4 td = tile_desc[slot];
  const uint eid = td.x, m0 = td.y, m_cnt = td.z;
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint n0 = bx * 512u + sg * 32u;
  const uint K2 = K_pad >> 1, K16 = K_pad >> 4;
  const uint nb_cnt = (N + 7u) >> 3;
  __global const uint* Wdp = (__global const uint*)(W_down_exps + (ulong)eid * down_stride);
  const uint sg_hi = sg >> 3, sg_lo = (sg & 7u) * 8u + lane;

  for (uint bi = 0u; bi < 4u; ++bi) {
    const uint nb = min((n0 >> 3) + bi, nb_cnt - 1u);
    float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f);
    for (uint kb0 = 0u; kb0 < K16; kb0 += 16u) {
      const uint k_cnt = min(16u, K16 - kb0);
      for (uint s = 0u; s < k_cnt; ++s) {
        As[s][sg_hi][sg_lo] = (sg < m_cnt) ? Mid_f16[(ulong)(m0 + sg) * (ulong)K2 + (kb0 + s) * 8u + lane] : 0u;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      for (uint s = 0u; s < k_cnt; ++s) {
        const int8 b = as_int8(intel_sub_group_block_read8(Wdp + ((ulong)nb * (ulong)K16 + kb0 + s) * 64ul));
        c0 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[s][0][0])), b, c0);
        if (m_cnt > 8u) c1 = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(intel_sub_group_block_read8(&As[s][1][0])), b, c1);
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    M16_STORE_OUT_8X8_F32_UNSCALED(Out_f32, m0, 0u, m_cnt, n0 + bi * 8u + lane, N, c0);
    if (m_cnt > 8u) M16_STORE_OUT_8X8_F32_UNSCALED(Out_f32, m0, 8u, m_cnt, n0 + bi * 8u + lane, N, c1);
  }
}

// ============================================================================
// 4. T35 Prefill V2: BM=32 Grouped-MoE Kernels for W4_XE symmetric g32
//    (128-GRF high-occupancy, 0 spills, ~40% fewer tiles & DRAM weight reads
//     at T=1024 where M_exp=32, uniform m_cnt guards skip dead DPAS!)
// ============================================================================

#define _M32_ST_SLM_ROW(R, A0) \
  do { \
    const half _h0 = (half)(_v0_ok ? (A0) : 0.0f); \
    if (_p0_ok) Mid_slm[(R)][_c0] = _h0; \
    const float _mx = sub_group_reduce_max(fabs((float)_h0)); \
    if (lane == 0u) Row_max[(R)][sg] = _mx; \
  } while (0)

// --- 4A. W4_XE symmetric g32 fused Mid_i8 (64-SG, BN=512, BM=32, 128-GRF) ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void moe_gu_w4_sym_g32_fused_i8_m32(__global const uchar* __restrict__ W_gate_exps,
                                             __global const uchar* __restrict__ W_up_exps,
                                             ulong gate_stride, ulong up_stride,
                                             __global const uint* __restrict__ X_i8,
                                             __global const float* __restrict__ X_scale,
                                             __global const uint* __restrict__ sorted_token_ids,
                                             __global uint* __restrict__ Mid_i8,
                                             __global float* __restrict__ Mid_scale,
                                             __global const uint4* __restrict__ tile_desc,
                                             __global const uint* __restrict__ tile_count_dev,
                                             uint N, uint N_pad, uint K_pad) {
  const uint slot = get_group_id(0);
  if (slot >= tile_count_dev[0]) return;
  __local uint As[8][4][64];      // 8 KiB
  __local half Mid_slm[16][512];  // 16 KiB (reused in 2 passes for rows 0..15 & 16..31)
  __local float Row_max[16][64];  // 4 KiB
  const uint4 td = tile_desc[slot];
  const uint eid = td.x, m0 = td.y, m_cnt = td.z;
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint n0 = sg * 8u;
  const uint K4 = K_pad >> 2, K32 = K_pad >> 5;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb = min(sg, nb_cnt - 1u);
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;
  __global const uchar* Wgb = W_gate_exps + (ulong)eid * gate_stride;
  __global const uchar* Wub = W_up_exps + (ulong)eid * up_stride;
  __global const uint* Wgp = (__global const uint*)Wgb;
  __global const ushort* Wgs = (__global const ushort*)(Wgb + p1_bytes);
  __global const uint* Wup = (__global const uint*)Wub;
  __global const ushort* Wus = (__global const ushort*)(Wub + p1_bytes);

  const uint l_row = sg & 31u;
  const uint l_half = sg >> 5;
  const uint tok = (l_row < m_cnt) ? sorted_token_ids[m0 + l_row] : 0u;
  const uint r_hi = l_row >> 3, r_lo = (l_row & 7u) * 8u + lane;

  float8 g0 = (float8)(0.0f), g1 = (float8)(0.0f), g2 = (float8)(0.0f), g3 = (float8)(0.0f);
  float8 u0 = (float8)(0.0f), u1 = (float8)(0.0f), u2 = (float8)(0.0f), u3 = (float8)(0.0f);

  for (uint kb0 = 0u; kb0 < K32; kb0 += 8u) {
    const uint k_cnt = min(8u, K32 - kb0);
    const uint k_even = k_cnt & ~1u;
    const uint s_beg = l_half * 4u;
    const uint s_end = min(s_beg + 4u, k_cnt);
    for (uint s = s_beg; s < s_end; ++s) {
      As[s][r_hi][r_lo] = (l_row < m_cnt) ? X_i8[(ulong)tok * (ulong)K4 + (kb0 + s) * 8u + lane] : 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    #define FUSED_W4_G32_M32_1NB(WP, WS, C0, C1, C2, C3) \
      do { \
        for (uint _s = 0u; _s < k_even; _s += 2u) { \
          const uint8 _w = intel_sub_group_block_read8((WP) + ((ulong)nb * (ulong)K32 + kb0 + _s) * 32ul); \
          const ushort2 _sc = intel_sub_group_block_read_us2((WS) + ((ulong)nb * (ulong)K32 + kb0 + _s) * 8ul); \
          { \
            const int4 _b0 = as_int4(_w.lo ^ (uint4)(0x88888888u)); \
            const float _f0 = u16_to_f32(_sc.x); \
            (C0) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][0][0])), _b0, (int8)(0))), _f0, (C0)); \
            if (m_cnt > 8u)  (C1) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][1][0])), _b0, (int8)(0))), _f0, (C1)); \
            if (m_cnt > 16u) (C2) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][2][0])), _b0, (int8)(0))), _f0, (C2)); \
            if (m_cnt > 24u) (C3) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][3][0])), _b0, (int8)(0))), _f0, (C3)); \
          } \
          { \
            const int4 _b1 = as_int4(_w.hi ^ (uint4)(0x88888888u)); \
            const float _f1 = u16_to_f32(_sc.y); \
            (C0) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s + 1u][0][0])), _b1, (int8)(0))), _f1, (C0)); \
            if (m_cnt > 8u)  (C1) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s + 1u][1][0])), _b1, (int8)(0))), _f1, (C1)); \
            if (m_cnt > 16u) (C2) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s + 1u][2][0])), _b1, (int8)(0))), _f1, (C2)); \
            if (m_cnt > 24u) (C3) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s + 1u][3][0])), _b1, (int8)(0))), _f1, (C3)); \
          } \
        } \
        if (k_cnt > k_even) { \
          const uint _s = k_even; \
          const int4 _b = as_int4(intel_sub_group_block_read4((WP) + ((ulong)nb * (ulong)K32 + kb0 + _s) * 32ul) ^ (uint4)(0x88888888u)); \
          const float _f = u16_to_f32((WS)[soa_sg8_idx(nb, kb0 + _s, K32, lane)]); \
          (C0) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][0][0])), _b, (int8)(0))), _f, (C0)); \
          if (m_cnt > 8u)  (C1) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][1][0])), _b, (int8)(0))), _f, (C1)); \
          if (m_cnt > 16u) (C2) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][2][0])), _b, (int8)(0))), _f, (C2)); \
          if (m_cnt > 24u) (C3) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][3][0])), _b, (int8)(0))), _f, (C3)); \
        } \
      } while (0)

    FUSED_W4_G32_M32_1NB(Wgp, Wgs, g0, g1, g2, g3);
    FUSED_W4_G32_M32_1NB(Wup, Wus, u0, u1, u2, u3);
    #undef FUSED_W4_G32_M32_1NB
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  const uint _c0 = n0 + lane;
  const uint _v0_ok = (_c0 < N) ? 1u : 0u;
  const uint _p0_ok = (_c0 < N_pad) ? 1u : 0u;
  const uint e_row = sg & 15u;
  const uint e_qtr = sg >> 4;
  const uint _n_pad4 = N_pad >> 2;

  // Epilogue Pass 1: rows 0..15
  {
    const float8 _as0 = m16_load_sc8_idx(X_scale, sorted_token_ids, m0, 0u, m_cnt);
    const float8 _g0 = g0 * _as0;
    const float8 _s0 = (_g0 / ((float8)(1.0f) + exp(-_g0))) * (u0 * _as0);
    _M32_ST_SLM_ROW(0u, _s0.s0); _M32_ST_SLM_ROW(1u, _s0.s1);
    _M32_ST_SLM_ROW(2u, _s0.s2); _M32_ST_SLM_ROW(3u, _s0.s3);
    _M32_ST_SLM_ROW(4u, _s0.s4); _M32_ST_SLM_ROW(5u, _s0.s5);
    _M32_ST_SLM_ROW(6u, _s0.s6); _M32_ST_SLM_ROW(7u, _s0.s7);
  }
  if (m_cnt > 8u) {
    const float8 _as1 = m16_load_sc8_idx(X_scale, sorted_token_ids, m0, 8u, m_cnt);
    const float8 _g1 = g1 * _as1;
    const float8 _s1 = (_g1 / ((float8)(1.0f) + exp(-_g1))) * (u1 * _as1);
    _M32_ST_SLM_ROW( 8u, _s1.s0); _M32_ST_SLM_ROW( 9u, _s1.s1);
    _M32_ST_SLM_ROW(10u, _s1.s2); _M32_ST_SLM_ROW(11u, _s1.s3);
    _M32_ST_SLM_ROW(12u, _s1.s4); _M32_ST_SLM_ROW(13u, _s1.s5);
    _M32_ST_SLM_ROW(14u, _s1.s6); _M32_ST_SLM_ROW(15u, _s1.s7);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (e_row < m_cnt) {
    float _rmax = 0.0f;
    for (uint _i = 0u; _i < 8u; ++_i) _rmax = fmax(_rmax, Row_max[e_row][_i * 8u + lane]);
    _rmax = sub_group_reduce_max(_rmax);
    if (e_qtr == 0u && lane == 0u) {
      Mid_scale[m0 + e_row] = (_rmax > 0.0f) ? (_rmax * (1.0f / 127.0f)) : 0.0f;
    }
    const float _inv = (_rmax > 0.0f) ? (127.0f / _rmax) : 0.0f;
    __global uint* _dst = Mid_i8 + (ulong)(m0 + e_row) * (ulong)_n_pad4;
    for (uint _k4 = e_qtr * 8u + lane; _k4 < _n_pad4; _k4 += 32u) {
      const uint _b = _k4 << 2;
      const float4 _fv = (float4)((float)Mid_slm[e_row][_b + 0u], (float)Mid_slm[e_row][_b + 1u],
                                  (float)Mid_slm[e_row][_b + 2u], (float)Mid_slm[e_row][_b + 3u]);
      _dst[_k4] = as_uint(convert_char4_sat_rte(_fv * _inv));
    }
  }

  // Epilogue Pass 2: rows 16..31 (uniform branch across entire WG)
  if (m_cnt > 16u) {
    barrier(CLK_LOCAL_MEM_FENCE);
    {
      const float8 _as2 = m16_load_sc8_idx(X_scale, sorted_token_ids, m0, 16u, m_cnt);
      const float8 _g2 = g2 * _as2;
      const float8 _s2 = (_g2 / ((float8)(1.0f) + exp(-_g2))) * (u2 * _as2);
      _M32_ST_SLM_ROW(0u, _s2.s0); _M32_ST_SLM_ROW(1u, _s2.s1);
      _M32_ST_SLM_ROW(2u, _s2.s2); _M32_ST_SLM_ROW(3u, _s2.s3);
      _M32_ST_SLM_ROW(4u, _s2.s4); _M32_ST_SLM_ROW(5u, _s2.s5);
      _M32_ST_SLM_ROW(6u, _s2.s6); _M32_ST_SLM_ROW(7u, _s2.s7);
    }
    if (m_cnt > 24u) {
      const float8 _as3 = m16_load_sc8_idx(X_scale, sorted_token_ids, m0, 24u, m_cnt);
      const float8 _g3 = g3 * _as3;
      const float8 _s3 = (_g3 / ((float8)(1.0f) + exp(-_g3))) * (u3 * _as3);
      _M32_ST_SLM_ROW( 8u, _s3.s0); _M32_ST_SLM_ROW( 9u, _s3.s1);
      _M32_ST_SLM_ROW(10u, _s3.s2); _M32_ST_SLM_ROW(11u, _s3.s3);
      _M32_ST_SLM_ROW(12u, _s3.s4); _M32_ST_SLM_ROW(13u, _s3.s5);
      _M32_ST_SLM_ROW(14u, _s3.s6); _M32_ST_SLM_ROW(15u, _s3.s7);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint e_row_abs = 16u + e_row;
    if (e_row_abs < m_cnt) {
      float _rmax = 0.0f;
      for (uint _i = 0u; _i < 8u; ++_i) _rmax = fmax(_rmax, Row_max[e_row][_i * 8u + lane]);
      _rmax = sub_group_reduce_max(_rmax);
      if (e_qtr == 0u && lane == 0u) {
        Mid_scale[m0 + e_row_abs] = (_rmax > 0.0f) ? (_rmax * (1.0f / 127.0f)) : 0.0f;
      }
      const float _inv = (_rmax > 0.0f) ? (127.0f / _rmax) : 0.0f;
      __global uint* _dst = Mid_i8 + (ulong)(m0 + e_row_abs) * (ulong)_n_pad4;
      for (uint _k4 = e_qtr * 8u + lane; _k4 < _n_pad4; _k4 += 32u) {
        const uint _b = _k4 << 2;
        const float4 _fv = (float4)((float)Mid_slm[e_row][_b + 0u], (float)Mid_slm[e_row][_b + 1u],
                                    (float)Mid_slm[e_row][_b + 2u], (float)Mid_slm[e_row][_b + 3u]);
        _dst[_k4] = as_uint(convert_char4_sat_rte(_fv * _inv));
      }
    }
  }
}

#undef _M32_ST_SLM_ROW

// --- 4B. W4_XE symmetric g32 Down (16 SGs, BN=512, BM=32, software-pipelined -> Out_f32!) ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void moe_dn_w4_sym_g32_m32(__global const uchar* __restrict__ W_down_exps,
                                    ulong down_stride,
                                    __global const uint* __restrict__ Mid_i8,
                                    __global const float* __restrict__ Mid_scale,
                                    __global float* __restrict__ Out_f32,
                                    __global const uint4* __restrict__ tile_desc,
                                    __global const uint* __restrict__ tile_count_dev,
                                    uint N, uint K_pad) {
  const uint bx = get_group_id(0);
  const uint slot = get_group_id(1);
  if (slot >= tile_count_dev[0]) return;
  __local uint As[16][4][64];  // 16 KiB
  const uint4 td = tile_desc[slot];
  const uint eid = td.x, m0 = td.y, m_cnt = td.z;
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint n0 = bx * 512u + sg * 32u;
  const uint K4 = K_pad >> 2, K32 = K_pad >> 5;
  const uint nb_cnt = (N + 7u) >> 3;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;
  __global const uchar* Wdb = W_down_exps + (ulong)eid * down_stride;
  __global const uint* Wdp = (__global const uint*)Wdb;
  __global const ushort* Wds = (__global const ushort*)(Wdb + p1_bytes);
  const uint sg_hi0 = sg >> 3, sg_hi1 = sg_hi0 + 2u, sg_lo = (sg & 7u) * 8u + lane;
  const float8 as0 = m16_load_sc8_lin(Mid_scale, m0,  0u, m_cnt);
  const float8 as1 = m16_load_sc8_lin(Mid_scale, m0,  8u, m_cnt);
  const float8 as2 = m16_load_sc8_lin(Mid_scale, m0, 16u, m_cnt);
  const float8 as3 = m16_load_sc8_lin(Mid_scale, m0, 24u, m_cnt);

  #define DN_W4_G32_M32_PIPE(KB0, KCNT) \
    do { \
      const uint _keven = (KCNT) & ~1u; \
      if (_keven > 0u) { \
        uint8 _wc = intel_sub_group_block_read8(Wdp + ((ulong)nb * (ulong)K32 + (KB0)) * 32ul); \
        ushort2 _scc = intel_sub_group_block_read_us2(Wds + ((ulong)nb * (ulong)K32 + (KB0)) * 8ul); \
        for (uint _s = 0u; _s < _keven; _s += 2u) { \
          uint8 _wn; ushort2 _scn; \
          if (_s + 2u < _keven) { \
            _wn = intel_sub_group_block_read8(Wdp + ((ulong)nb * (ulong)K32 + (KB0) + _s + 2u) * 32ul); \
            _scn = intel_sub_group_block_read_us2(Wds + ((ulong)nb * (ulong)K32 + (KB0) + _s + 2u) * 8ul); \
          } \
          { \
            const int4 _b0 = as_int4(_wc.lo ^ (uint4)(0x88888888u)); \
            const float _f0 = u16_to_f32(_scc.x); \
            c0 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][0][0])), _b0, (int8)(0))), _f0, c0); \
            if (m_cnt > 8u)  c1 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][1][0])), _b0, (int8)(0))), _f0, c1); \
            if (m_cnt > 16u) c2 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][2][0])), _b0, (int8)(0))), _f0, c2); \
            if (m_cnt > 24u) c3 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][3][0])), _b0, (int8)(0))), _f0, c3); \
          } \
          { \
            const int4 _b1 = as_int4(_wc.hi ^ (uint4)(0x88888888u)); \
            const float _f1 = u16_to_f32(_scc.y); \
            c0 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s + 1u][0][0])), _b1, (int8)(0))), _f1, c0); \
            if (m_cnt > 8u)  c1 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s + 1u][1][0])), _b1, (int8)(0))), _f1, c1); \
            if (m_cnt > 16u) c2 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s + 1u][2][0])), _b1, (int8)(0))), _f1, c2); \
            if (m_cnt > 24u) c3 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s + 1u][3][0])), _b1, (int8)(0))), _f1, c3); \
          } \
          _wc = _wn; _scc = _scn; \
        } \
      } \
      if ((KCNT) > _keven) { \
        const uint _s = _keven; \
        const int4 _b = as_int4(intel_sub_group_block_read4(Wdp + ((ulong)nb * (ulong)K32 + (KB0) + _s) * 32ul) ^ (uint4)(0x88888888u)); \
        const float _f = u16_to_f32(Wds[soa_sg8_idx(nb, (KB0) + _s, K32, lane)]); \
        c0 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][0][0])), _b, (int8)(0))), _f, c0); \
        if (m_cnt > 8u)  c1 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][1][0])), _b, (int8)(0))), _f, c1); \
        if (m_cnt > 16u) c2 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][2][0])), _b, (int8)(0))), _f, c2); \
        if (m_cnt > 24u) c3 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][3][0])), _b, (int8)(0))), _f, c3); \
      } \
    } while (0)

  if (K32 <= 16u) {
    for (uint s = 0u; s < K32; ++s) {
      As[s][sg_hi0][sg_lo] = (sg < m_cnt) ? Mid_i8[(ulong)(m0 + sg) * (ulong)K4 + s * 8u + lane] : 0u;
      As[s][sg_hi1][sg_lo] = (sg + 16u < m_cnt) ? Mid_i8[(ulong)(m0 + sg + 16u) * (ulong)K4 + s * 8u + lane] : 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint bi = 0u; bi < 4u; ++bi) {
      const uint nb = min((n0 >> 3) + bi, nb_cnt - 1u);
      float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f), c2 = (float8)(0.0f), c3 = (float8)(0.0f);
      DN_W4_G32_M32_PIPE(0u, K32);
      const uint cn = n0 + bi * 8u + lane;
      M16_STORE_OUT_8X8_F32(Out_f32, m0,  0u, m_cnt, cn, N, c0, as0);
      if (m_cnt > 8u)  M16_STORE_OUT_8X8_F32(Out_f32, m0,  8u, m_cnt, cn, N, c1, as1);
      if (m_cnt > 16u) M16_STORE_OUT_8X8_F32(Out_f32, m0, 16u, m_cnt, cn, N, c2, as2);
      if (m_cnt > 24u) M16_STORE_OUT_8X8_F32(Out_f32, m0, 24u, m_cnt, cn, N, c3, as3);
    }
  } else {
    for (uint bi = 0u; bi < 4u; ++bi) {
      const uint nb = min((n0 >> 3) + bi, nb_cnt - 1u);
      float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f), c2 = (float8)(0.0f), c3 = (float8)(0.0f);
      for (uint kb0 = 0u; kb0 < K32; kb0 += 16u) {
        const uint k_cnt = min(16u, K32 - kb0);
        for (uint s = 0u; s < k_cnt; ++s) {
          As[s][sg_hi0][sg_lo] = (sg < m_cnt) ? Mid_i8[(ulong)(m0 + sg) * (ulong)K4 + (kb0 + s) * 8u + lane] : 0u;
          As[s][sg_hi1][sg_lo] = (sg + 16u < m_cnt) ? Mid_i8[(ulong)(m0 + sg + 16u) * (ulong)K4 + (kb0 + s) * 8u + lane] : 0u;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        DN_W4_G32_M32_PIPE(kb0, k_cnt);
        barrier(CLK_LOCAL_MEM_FENCE);
      }
      const uint cn = n0 + bi * 8u + lane;
      M16_STORE_OUT_8X8_F32(Out_f32, m0,  0u, m_cnt, cn, N, c0, as0);
      if (m_cnt > 8u)  M16_STORE_OUT_8X8_F32(Out_f32, m0,  8u, m_cnt, cn, N, c1, as1);
      if (m_cnt > 16u) M16_STORE_OUT_8X8_F32(Out_f32, m0, 16u, m_cnt, cn, N, c2, as2);
      if (m_cnt > 24u) M16_STORE_OUT_8X8_F32(Out_f32, m0, 24u, m_cnt, cn, N, c3, as3);
    }
  }
  #undef DN_W4_G32_M32_PIPE
}

// ============================================================================
// 5. T39 Expert-Persistent Multi-Tile W4_XE g32 Kernels (128-GRF, 0 spills!)
//    Each WG owns ONE `(n_tile, active_expert)` 72 KiB weight ribbon:
//      - Gate+Up (`lsz=64` = 8 SGs, `BN=32` Gate + `BN=32` Up = 72 KiB, 10 KiB SLM
//        -> <= 48 active WGs = 3.375 MiB < 8.00 MiB GPU L3!)
//      - Down (`lsz=128` = 16 SGs, `BN=256` = 72 KiB, 8 KiB SLM
//        -> <= 64 active WGs = 4.50 MiB < 8.00 MiB GPU L3!)
//    and loops `m_off = 0, 16, 32 .. < total_m` across all tokens routed to that
//    expert so every expert's weights are fetched from DRAM 1.00x at T = 512..4096.
// ============================================================================

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void moe_gu_w4_sym_g32_persist_m16(__global const uchar* __restrict__ W_gate_exps,
                                            __global const uchar* __restrict__ W_up_exps,
                                            ulong gate_stride,
                                            ulong up_stride,
                                            __global const uint* __restrict__ X_i8,
                                            __global const float* __restrict__ X_scale,
                                            __global const uint* __restrict__ sorted_token_ids,
                                            __global uint* __restrict__ Mid_f16,
                                            __global const uint4* __restrict__ tile_desc,
                                            __global const uint* __restrict__ tile_count_dev,
                                            uint N,
                                            uint N_pad,
                                            uint K_pad) {
  const uint bx = get_group_id(0);
  const uint slot = get_group_id(1);
  if (slot >= tile_count_dev[0]) return;

  __local uint As[16][2][64];     // 8 KiB
  __local float Gate_slm[4][128]; // 2 KiB

  const uint4 td = tile_desc[slot];
  const uint eid = td.x;
  const uint base_m0 = td.y;
  const uint total_m = td.z;

  const uint sg = get_sub_group_id();          // 0..7 (lsz = 64 = 8 x SIMD8)
  const uint lane = get_sub_group_local_id();  // 0..7
  const uint is_up = sg >> 2;                  // 0 = Gate (sg 0..3), 1 = Up (sg 4..7)
  const uint bi = sg & 3u;                     // 0..3 -> 32 columns per WG
  const uint cn0 = bx * 32u + bi * 8u;

  const uint K4 = K_pad >> 2;
  const uint K32 = K_pad >> 5;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb = min(cn0 >> 3, nb_cnt - 1u);
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;

  __global const uchar* Wb =
      (is_up != 0u) ? (W_up_exps + (ulong)eid * up_stride) : (W_gate_exps + (ulong)eid * gate_stride);
  __global const uint* Wp = (__global const uint*)Wb;
  __global const ushort* Ws = (__global const ushort*)(Wb + p1_bytes);

  const uint r0 = sg * 2u;
  const uint r1 = sg * 2u + 1u;
  const uint r0_hi = r0 >> 3;
  const uint r0_lo = (r0 & 7u) * 8u + lane;
  const uint r1_hi = r1 >> 3;
  const uint r1_lo = (r1 & 7u) * 8u + lane;

  for (uint m_off = 0u; m_off < total_m; m_off += 16u) {
    const uint m0 = base_m0 + m_off;
    const uint m_cnt = min(16u, total_m - m_off);
    const uint tok0 = (r0 < m_cnt) ? sorted_token_ids[m0 + r0] : 0u;
    const uint tok1 = (r1 < m_cnt) ? sorted_token_ids[m0 + r1] : 0u;

    float8 c0 = (float8)(0.0f);
    float8 c1 = (float8)(0.0f);

    for (uint kb0 = 0u; kb0 < K32; kb0 += 16u) {
      const uint k_cnt = min(16u, K32 - kb0);
      const uint k_even = k_cnt & ~1u;
      for (uint s = 0u; s < k_cnt; ++s) {
        As[s][r0_hi][r0_lo] =
            (r0 < m_cnt) ? X_i8[(ulong)tok0 * (ulong)K4 + (kb0 + s) * 8u + lane] : 0u;
        As[s][r1_hi][r1_lo] =
            (r1 < m_cnt) ? X_i8[(ulong)tok1 * (ulong)K4 + (kb0 + s) * 8u + lane] : 0u;
      }
      barrier(CLK_LOCAL_MEM_FENCE);

      for (uint _s = 0u; _s < k_even; _s += 2u) {
        const uint8 _w =
            intel_sub_group_block_read8(Wp + ((ulong)nb * (ulong)K32 + kb0 + _s) * 32ul);
        const ushort2 _sc =
            intel_sub_group_block_read_us2(Ws + ((ulong)nb * (ulong)K32 + kb0 + _s) * 8ul);
        {
          const int4 _b0 = as_int4(_w.lo ^ (uint4)(0x88888888u));
          const float _f0 = u16_to_f32(_sc.x);
          c0 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(
                       as_int8(intel_sub_group_block_read8(&As[_s][0][0])), _b0, (int8)(0))),
                   _f0, c0);
          c1 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(
                       as_int8(intel_sub_group_block_read8(&As[_s][1][0])), _b0, (int8)(0))),
                   _f0, c1);
        }
        {
          const int4 _b1 = as_int4(_w.hi ^ (uint4)(0x88888888u));
          const float _f1 = u16_to_f32(_sc.y);
          c0 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(
                       as_int8(intel_sub_group_block_read8(&As[_s + 1u][0][0])), _b1, (int8)(0))),
                   _f1, c0);
          c1 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(
                       as_int8(intel_sub_group_block_read8(&As[_s + 1u][1][0])), _b1, (int8)(0))),
                   _f1, c1);
        }
      }
      if (k_cnt > k_even) {
        const uint _s = k_even;
        const int4 _b = as_int4(
            intel_sub_group_block_read4(Wp + ((ulong)nb * (ulong)K32 + kb0 + _s) * 32ul) ^
            (uint4)(0x88888888u));
        const float _f = u16_to_f32(Ws[soa_sg8_idx(nb, kb0 + _s, K32, lane)]);
        c0 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(
                     as_int8(intel_sub_group_block_read8(&As[_s][0][0])), _b, (int8)(0))),
                 _f, c0);
        c1 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(
                     as_int8(intel_sub_group_block_read8(&As[_s][1][0])), _b, (int8)(0))),
                 _f, c1);
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (is_up == 0u) {
      Gate_slm[bi][ 0u * 8u + lane] = c0.s0;
      Gate_slm[bi][ 1u * 8u + lane] = c0.s1;
      Gate_slm[bi][ 2u * 8u + lane] = c0.s2;
      Gate_slm[bi][ 3u * 8u + lane] = c0.s3;
      Gate_slm[bi][ 4u * 8u + lane] = c0.s4;
      Gate_slm[bi][ 5u * 8u + lane] = c0.s5;
      Gate_slm[bi][ 6u * 8u + lane] = c0.s6;
      Gate_slm[bi][ 7u * 8u + lane] = c0.s7;
      Gate_slm[bi][ 8u * 8u + lane] = c1.s0;
      Gate_slm[bi][ 9u * 8u + lane] = c1.s1;
      Gate_slm[bi][10u * 8u + lane] = c1.s2;
      Gate_slm[bi][11u * 8u + lane] = c1.s3;
      Gate_slm[bi][12u * 8u + lane] = c1.s4;
      Gate_slm[bi][13u * 8u + lane] = c1.s5;
      Gate_slm[bi][14u * 8u + lane] = c1.s6;
      Gate_slm[bi][15u * 8u + lane] = c1.s7;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (is_up != 0u) {
      const float8 g0 = (float8)(Gate_slm[bi][0u * 8u + lane], Gate_slm[bi][1u * 8u + lane],
                                 Gate_slm[bi][2u * 8u + lane], Gate_slm[bi][3u * 8u + lane],
                                 Gate_slm[bi][4u * 8u + lane], Gate_slm[bi][5u * 8u + lane],
                                 Gate_slm[bi][6u * 8u + lane], Gate_slm[bi][7u * 8u + lane]);
      const float8 g1 = (float8)(Gate_slm[bi][ 8u * 8u + lane], Gate_slm[bi][ 9u * 8u + lane],
                                 Gate_slm[bi][10u * 8u + lane], Gate_slm[bi][11u * 8u + lane],
                                 Gate_slm[bi][12u * 8u + lane], Gate_slm[bi][13u * 8u + lane],
                                 Gate_slm[bi][14u * 8u + lane], Gate_slm[bi][15u * 8u + lane]);
      const float8 as0 = m16_load_sc8_idx(X_scale, sorted_token_ids, m0, 0u, m_cnt);
      const float8 as1 = m16_load_sc8_idx(X_scale, sorted_token_ids, m0, 8u, m_cnt);
      M16_STORE_MID_8X8_F16(Mid_f16, m0, 0u, m_cnt, cn0 + lane, N, N_pad, g0, c0, as0);
      M16_STORE_MID_8X8_F16(Mid_f16, m0, 8u, m_cnt, cn0 + lane, N, N_pad, g1, c1, as1);
    }
    // Mandatory trailing barrier before next m_off iteration writes Gate_slm (CODING_STANDARDS §3.4)
    barrier(CLK_LOCAL_MEM_FENCE);
  }
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void moe_dn_w4_sym_g32_persist_m16(__global const uchar* __restrict__ W_down_exps,
                                            ulong down_stride,
                                            __global const uint* __restrict__ Mid_i8,
                                            __global const float* __restrict__ Mid_scale,
                                            __global float* __restrict__ Out_f32,
                                            __global const uint4* __restrict__ tile_desc,
                                            __global const uint* __restrict__ tile_count_dev,
                                            uint N,
                                            uint K_pad) {
  const uint bx = get_group_id(0);
  const uint slot = get_group_id(1);
  if (slot >= tile_count_dev[0]) return;

  __local uint As[16][2][64];  // 8 KiB

  const uint4 td = tile_desc[slot];
  const uint eid = td.x;
  const uint base_m0 = td.y;
  const uint total_m = td.z;

  const uint sg = get_sub_group_id();          // 0..15 (lsz = 128 = 16 x SIMD8)
  const uint lane = get_sub_group_local_id();  // 0..7
  const uint n0 = bx * 256u + sg * 16u;
  const uint K4 = K_pad >> 2;
  const uint K32 = K_pad >> 5;
  const uint nb_cnt = (N + 7u) >> 3;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;

  __global const uchar* Wdb = W_down_exps + (ulong)eid * down_stride;
  __global const uint* Wdp = (__global const uint*)Wdb;
  __global const ushort* Wds = (__global const ushort*)(Wdb + p1_bytes);
  const uint sg_hi = sg >> 3;
  const uint sg_lo = (sg & 7u) * 8u + lane;

#define DN_W4_G32_PERSIST_PIPE(KB0, KCNT)                                                         \
  do {                                                                                            \
    const uint _keven = (KCNT) & ~1u;                                                             \
    if (_keven > 0u) {                                                                            \
      uint8 _wc = intel_sub_group_block_read8(Wdp + ((ulong)nb * (ulong)K32 + (KB0)) * 32ul);     \
      ushort2 _scc = intel_sub_group_block_read_us2(Wds + ((ulong)nb * (ulong)K32 + (KB0)) * 8ul);\
      for (uint _s = 0u; _s < _keven; _s += 2u) {                                                 \
        uint8 _wn = (uint8)(0u);                                                                  \
        ushort2 _scn = (ushort2)(0, 0);                                                           \
        if (_s + 2u < _keven) {                                                                   \
          _wn = intel_sub_group_block_read8(Wdp + ((ulong)nb * (ulong)K32 + (KB0) + _s + 2u) * 32ul);\
          _scn = intel_sub_group_block_read_us2(Wds + ((ulong)nb * (ulong)K32 + (KB0) + _s + 2u) * 8ul);\
        }                                                                                         \
        {                                                                                         \
          const int4 _b0 = as_int4(_wc.lo ^ (uint4)(0x88888888u));                                \
          const float _f0 = u16_to_f32(_scc.x);                                                   \
          c0 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(                           \
                       as_int8(intel_sub_group_block_read8(&As[_s][0][0])), _b0, (int8)(0))),     \
                   _f0, c0);                                                                      \
          c1 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(                           \
                       as_int8(intel_sub_group_block_read8(&As[_s][1][0])), _b0, (int8)(0))),     \
                   _f0, c1);                                                                      \
        }                                                                                         \
        {                                                                                         \
          const int4 _b1 = as_int4(_wc.hi ^ (uint4)(0x88888888u));                                \
          const float _f1 = u16_to_f32(_scc.y);                                                   \
          c0 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(                           \
                       as_int8(intel_sub_group_block_read8(&As[_s + 1u][0][0])), _b1, (int8)(0))),\
                   _f1, c0);                                                                      \
          c1 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(                           \
                       as_int8(intel_sub_group_block_read8(&As[_s + 1u][1][0])), _b1, (int8)(0))),\
                   _f1, c1);                                                                      \
        }                                                                                         \
        _wc = _wn;                                                                                \
        _scc = _scn;                                                                              \
      }                                                                                           \
    }                                                                                             \
    if ((KCNT) > _keven) {                                                                        \
      const uint _s = _keven;                                                                     \
      const int4 _b = as_int4(                                                                    \
          intel_sub_group_block_read4(Wdp + ((ulong)nb * (ulong)K32 + (KB0) + _s) * 32ul) ^       \
          (uint4)(0x88888888u));                                                                  \
      const float _f = u16_to_f32(Wds[soa_sg8_idx(nb, (KB0) + _s, K32, lane)]);                   \
      c0 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(                               \
                   as_int8(intel_sub_group_block_read8(&As[_s][0][0])), _b, (int8)(0))),          \
               _f, c0);                                                                           \
      c1 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(                               \
                   as_int8(intel_sub_group_block_read8(&As[_s][1][0])), _b, (int8)(0))),          \
               _f, c1);                                                                           \
    }                                                                                             \
  } while (0)

  for (uint m_off = 0u; m_off < total_m; m_off += 16u) {
    const uint m0 = base_m0 + m_off;
    const uint m_cnt = min(16u, total_m - m_off);
    const float8 as0 = m16_load_sc8_lin(Mid_scale, m0, 0u, m_cnt);
    const float8 as1 = m16_load_sc8_lin(Mid_scale, m0, 8u, m_cnt);

    if (K32 <= 16u) {
      for (uint s = 0u; s < K32; ++s) {
        As[s][sg_hi][sg_lo] =
            (sg < m_cnt) ? Mid_i8[(ulong)(m0 + sg) * (ulong)K4 + s * 8u + lane] : 0u;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      for (uint bi = 0u; bi < 2u; ++bi) {
        const uint nb = min((n0 >> 3) + bi, nb_cnt - 1u);
        float8 c0 = (float8)(0.0f);
        float8 c1 = (float8)(0.0f);
        DN_W4_G32_PERSIST_PIPE(0u, K32);
        M16_STORE_OUT_8X8_F32(Out_f32, m0, 0u, m_cnt, n0 + bi * 8u + lane, N, c0, as0);
        M16_STORE_OUT_8X8_F32(Out_f32, m0, 8u, m_cnt, n0 + bi * 8u + lane, N, c1, as1);
      }
      // Mandatory trailing barrier before next m_off iteration overwrites As (CODING_STANDARDS §3.4)
      barrier(CLK_LOCAL_MEM_FENCE);
    } else {
      for (uint bi = 0u; bi < 2u; ++bi) {
        const uint nb = min((n0 >> 3) + bi, nb_cnt - 1u);
        float8 c0 = (float8)(0.0f);
        float8 c1 = (float8)(0.0f);
        for (uint kb0 = 0u; kb0 < K32; kb0 += 16u) {
          const uint k_cnt = min(16u, K32 - kb0);
          for (uint s = 0u; s < k_cnt; ++s) {
            As[s][sg_hi][sg_lo] =
                (sg < m_cnt) ? Mid_i8[(ulong)(m0 + sg) * (ulong)K4 + (kb0 + s) * 8u + lane] : 0u;
          }
          barrier(CLK_LOCAL_MEM_FENCE);
          DN_W4_G32_PERSIST_PIPE(kb0, k_cnt);
          barrier(CLK_LOCAL_MEM_FENCE);
        }
        M16_STORE_OUT_8X8_F32(Out_f32, m0, 0u, m_cnt, n0 + bi * 8u + lane, N, c0, as0);
        M16_STORE_OUT_8X8_F32(Out_f32, m0, 8u, m_cnt, n0 + bi * 8u + lane, N, c1, as1);
      }
    }
  }
#undef DN_W4_G32_PERSIST_PIPE
}


// ============================================================================
// ARCJet v1.6 Ticket 06 — Chunk-896 / Chunk-1024 BM=32 INT8 XMX Grouped-MoE
//   Prefill Kernels (target: 0 GRF spills on arl-h, pending Wave-2 ocloc
//   verification):
//     - `moe_gu_w4_sym_g128_fused_i8_m32` & `moe_dn_w4_sym_g128_m32` (W4_XE g128 sym)
//     - `moe_gu_w4_zp_i8_fused_m32` & `moe_dn_w4_zp_i8_m32` (W4_XE g32/g128 sym, AutoRound zp,
//       and fused block-32 FWHT on Mid -> W_down_exps)
// ============================================================================

inline float4 fwht32_sg8(float4 v, uint lane) {
  v = (float4)(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
  v = (float4)(v.x + v.z, v.y + v.w, v.x - v.z, v.y - v.w);
  {
    const float4 p = (float4)(intel_sub_group_shuffle_xor(v.x, 1u),
                              intel_sub_group_shuffle_xor(v.y, 1u),
                              intel_sub_group_shuffle_xor(v.z, 1u),
                              intel_sub_group_shuffle_xor(v.w, 1u));
    v = ((lane & 1u) == 0u) ? (v + p) : (p - v);
  }
  {
    const float4 p = (float4)(intel_sub_group_shuffle_xor(v.x, 2u),
                              intel_sub_group_shuffle_xor(v.y, 2u),
                              intel_sub_group_shuffle_xor(v.z, 2u),
                              intel_sub_group_shuffle_xor(v.w, 2u));
    v = ((lane & 2u) == 0u) ? (v + p) : (p - v);
  }
  {
    const float4 p = (float4)(intel_sub_group_shuffle_xor(v.x, 4u),
                              intel_sub_group_shuffle_xor(v.y, 4u),
                              intel_sub_group_shuffle_xor(v.z, 4u),
                              intel_sub_group_shuffle_xor(v.w, 4u));
    v = ((lane & 4u) == 0u) ? (v + p) : (p - v);
  }
  return v * 0.17677669529663688f;
}

inline float8 m32_load_grp8_idx(__global const float* grp,
                                __global const uint* stoks,
                                uint m0, uint ro, uint m_cnt,
                                uint kg, uint num_kg) {
  return (float8)(
      (ro + 0u < m_cnt) ? grp[(ulong)stoks[m0 + ro + 0u] * (ulong)num_kg + kg] : 0.0f,
      (ro + 1u < m_cnt) ? grp[(ulong)stoks[m0 + ro + 1u] * (ulong)num_kg + kg] : 0.0f,
      (ro + 2u < m_cnt) ? grp[(ulong)stoks[m0 + ro + 2u] * (ulong)num_kg + kg] : 0.0f,
      (ro + 3u < m_cnt) ? grp[(ulong)stoks[m0 + ro + 3u] * (ulong)num_kg + kg] : 0.0f,
      (ro + 4u < m_cnt) ? grp[(ulong)stoks[m0 + ro + 4u] * (ulong)num_kg + kg] : 0.0f,
      (ro + 5u < m_cnt) ? grp[(ulong)stoks[m0 + ro + 5u] * (ulong)num_kg + kg] : 0.0f,
      (ro + 6u < m_cnt) ? grp[(ulong)stoks[m0 + ro + 6u] * (ulong)num_kg + kg] : 0.0f,
      (ro + 7u < m_cnt) ? grp[(ulong)stoks[m0 + ro + 7u] * (ulong)num_kg + kg] : 0.0f);
}

inline float8 m32_load_grp8_lin(__global const float* grp,
                                uint m0, uint ro, uint m_cnt,
                                uint kg, uint num_kg) {
  return (float8)(
      (ro + 0u < m_cnt) ? grp[(ulong)(m0 + ro + 0u) * (ulong)num_kg + kg] : 0.0f,
      (ro + 1u < m_cnt) ? grp[(ulong)(m0 + ro + 1u) * (ulong)num_kg + kg] : 0.0f,
      (ro + 2u < m_cnt) ? grp[(ulong)(m0 + ro + 2u) * (ulong)num_kg + kg] : 0.0f,
      (ro + 3u < m_cnt) ? grp[(ulong)(m0 + ro + 3u) * (ulong)num_kg + kg] : 0.0f,
      (ro + 4u < m_cnt) ? grp[(ulong)(m0 + ro + 4u) * (ulong)num_kg + kg] : 0.0f,
      (ro + 5u < m_cnt) ? grp[(ulong)(m0 + ro + 5u) * (ulong)num_kg + kg] : 0.0f,
      (ro + 6u < m_cnt) ? grp[(ulong)(m0 + ro + 6u) * (ulong)num_kg + kg] : 0.0f,
      (ro + 7u < m_cnt) ? grp[(ulong)(m0 + ro + 7u) * (ulong)num_kg + kg] : 0.0f);
}

#define _M32_ST_SLM_ROW_G128(R, A0) \
  do { \
    const half _h0 = (half)(_v0_ok ? (A0) : 0.0f); \
    if (_p0_ok) Mid_slm[(R)][_c0] = _h0; \
    const float _mx = sub_group_reduce_max(fabs((float)_h0)); \
    if (lane == 0u) Row_max[(R)][sg] = _mx; \
  } while (0)

// --- 6A. W4_XE symmetric g128 fused Mid_i8 (64-SG, BN=512, BM=32; target: 0 GRF spills on arl-h, pending Wave-2 ocloc verification) ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void moe_gu_w4_sym_g128_fused_i8_m32(__global const uchar* __restrict__ W_gate_exps,
                                              __global const uchar* __restrict__ W_up_exps,
                                              ulong gate_stride, ulong up_stride,
                                              __global const uint* __restrict__ X_i8,
                                              __global const float* __restrict__ X_scale,
                                              __global const uint* __restrict__ sorted_token_ids,
                                              __global uint* __restrict__ Mid_i8,
                                              __global float* __restrict__ Mid_scale,
                                              __global const uint4* __restrict__ tile_desc,
                                              __global const uint* __restrict__ tile_count_dev,
                                              uint N, uint N_pad, uint K_pad) {
  const uint slot = get_group_id(0);
  if (slot >= tile_count_dev[0]) return;
  __local uint As[8][4][64];      // 8 KiB (2 groups of K=128)
  __local half Mid_slm[16][512];  // 16 KiB
  __local float Row_max[16][64];  // 4 KiB
  const uint4 td = tile_desc[slot];
  const uint eid = td.x, m0 = td.y, m_cnt = td.z;
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint n0 = sg * 8u;
  const uint K4 = K_pad >> 2, K32 = K_pad >> 5;
  const uint num_kg = K32 >> 2;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb = min(sg, nb_cnt - 1u);
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;
  __global const uchar* Wgb = W_gate_exps + (ulong)eid * gate_stride;
  __global const uchar* Wub = W_up_exps + (ulong)eid * up_stride;
  __global const uint* Wgp = (__global const uint*)Wgb;
  __global const ushort* Wgs = (__global const ushort*)(Wgb + p1_bytes);
  __global const uint* Wup = (__global const uint*)Wub;
  __global const ushort* Wus = (__global const ushort*)(Wub + p1_bytes);

  const uint l_row = sg & 31u;
  const uint l_half = sg >> 5;
  const uint tok = (l_row < m_cnt) ? sorted_token_ids[m0 + l_row] : 0u;
  const uint r_hi = l_row >> 3, r_lo = (l_row & 7u) * 8u + lane;

  float8 g0 = (float8)(0.0f), g1 = (float8)(0.0f), g2 = (float8)(0.0f), g3 = (float8)(0.0f);
  float8 u0 = (float8)(0.0f), u1 = (float8)(0.0f), u2 = (float8)(0.0f), u3 = (float8)(0.0f);

  for (uint kb0 = 0u; kb0 < K32; kb0 += 8u) {
    const uint k_cnt = min(8u, K32 - kb0);
    const uint s_beg = l_half * 4u;
    const uint s_end = min(s_beg + 4u, k_cnt);
    for (uint s = s_beg; s < s_end; ++s) {
      As[s][r_hi][r_lo] = (l_row < m_cnt) ? X_i8[(ulong)tok * (ulong)K4 + (kb0 + s) * 8u + lane] : 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    #define FUSED_W4_G128_M32_1NB(WP, WS, C0, C1, C2, C3) \
      do { \
        for (uint _g = 0u; _g < k_cnt; _g += 4u) { \
          const uint _kg = (kb0 + _g) >> 2; \
          const float _sc = u16_to_f32((WS)[soa_sg8_idx(nb, _kg, num_kg, lane)]); \
          for (uint _p = 0u; _p < 4u && (_g + _p) < k_cnt; _p += 2u) { \
            const uint _s = _g + _p; \
            const uint8 _w = intel_sub_group_block_read8((WP) + ((ulong)nb * (ulong)K32 + kb0 + _s) * 32ul); \
            { \
              const int4 _b0 = as_int4(_w.lo ^ (uint4)(0x88888888u)); \
              (C0) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][0][0])), _b0, (int8)(0))), _sc, (C0)); \
              if (m_cnt > 8u)  (C1) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][1][0])), _b0, (int8)(0))), _sc, (C1)); \
              if (m_cnt > 16u) (C2) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][2][0])), _b0, (int8)(0))), _sc, (C2)); \
              if (m_cnt > 24u) (C3) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][3][0])), _b0, (int8)(0))), _sc, (C3)); \
            } \
            if (_s + 1u < k_cnt) { \
              const int4 _b1 = as_int4(_w.hi ^ (uint4)(0x88888888u)); \
              (C0) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s + 1u][0][0])), _b1, (int8)(0))), _sc, (C0)); \
              if (m_cnt > 8u)  (C1) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s + 1u][1][0])), _b1, (int8)(0))), _sc, (C1)); \
              if (m_cnt > 16u) (C2) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s + 1u][2][0])), _b1, (int8)(0))), _sc, (C2)); \
              if (m_cnt > 24u) (C3) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s + 1u][3][0])), _b1, (int8)(0))), _sc, (C3)); \
            } \
          } \
        } \
      } while (0)

    FUSED_W4_G128_M32_1NB(Wgp, Wgs, g0, g1, g2, g3);
    FUSED_W4_G128_M32_1NB(Wup, Wus, u0, u1, u2, u3);
    #undef FUSED_W4_G128_M32_1NB
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  const uint _c0 = n0 + lane;
  const uint _v0_ok = (_c0 < N) ? 1u : 0u;
  const uint _p0_ok = (_c0 < N_pad) ? 1u : 0u;
  const uint e_row = sg & 15u;
  const uint e_qtr = sg >> 4;
  const uint _n_pad4 = N_pad >> 2;

  // Epilogue Pass 1: rows 0..15
  {
    const float8 _as0 = m16_load_sc8_idx(X_scale, sorted_token_ids, m0, 0u, m_cnt);
    const float8 _g0 = g0 * _as0;
    const float8 _s0 = (_g0 / ((float8)(1.0f) + exp(-_g0))) * (u0 * _as0);
    _M32_ST_SLM_ROW_G128(0u, _s0.s0); _M32_ST_SLM_ROW_G128(1u, _s0.s1);
    _M32_ST_SLM_ROW_G128(2u, _s0.s2); _M32_ST_SLM_ROW_G128(3u, _s0.s3);
    _M32_ST_SLM_ROW_G128(4u, _s0.s4); _M32_ST_SLM_ROW_G128(5u, _s0.s5);
    _M32_ST_SLM_ROW_G128(6u, _s0.s6); _M32_ST_SLM_ROW_G128(7u, _s0.s7);
  }
  if (m_cnt > 8u) {
    const float8 _as1 = m16_load_sc8_idx(X_scale, sorted_token_ids, m0, 8u, m_cnt);
    const float8 _g1 = g1 * _as1;
    const float8 _s1 = (_g1 / ((float8)(1.0f) + exp(-_g1))) * (u1 * _as1);
    _M32_ST_SLM_ROW_G128( 8u, _s1.s0); _M32_ST_SLM_ROW_G128( 9u, _s1.s1);
    _M32_ST_SLM_ROW_G128(10u, _s1.s2); _M32_ST_SLM_ROW_G128(11u, _s1.s3);
    _M32_ST_SLM_ROW_G128(12u, _s1.s4); _M32_ST_SLM_ROW_G128(13u, _s1.s5);
    _M32_ST_SLM_ROW_G128(14u, _s1.s6); _M32_ST_SLM_ROW_G128(15u, _s1.s7);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (e_row < m_cnt) {
    float _rmax = 0.0f;
    for (uint _i = 0u; _i < 8u; ++_i) _rmax = fmax(_rmax, Row_max[e_row][_i * 8u + lane]);
    _rmax = sub_group_reduce_max(_rmax);
    if (e_qtr == 0u && lane == 0u) {
      Mid_scale[m0 + e_row] = (_rmax > 0.0f) ? (_rmax * (1.0f / 127.0f)) : 0.0f;
    }
    const float _inv = (_rmax > 0.0f) ? (127.0f / _rmax) : 0.0f;
    __global uint* _dst = Mid_i8 + (ulong)(m0 + e_row) * (ulong)_n_pad4;
    for (uint _k4 = e_qtr * 8u + lane; _k4 < _n_pad4; _k4 += 32u) {
      const uint _b = _k4 << 2;
      const float4 _fv = (float4)((float)Mid_slm[e_row][_b + 0u], (float)Mid_slm[e_row][_b + 1u],
                                  (float)Mid_slm[e_row][_b + 2u], (float)Mid_slm[e_row][_b + 3u]);
      _dst[_k4] = as_uint(convert_char4_sat_rte(_fv * _inv));
    }
  }

  // Epilogue Pass 2: rows 16..31
  if (m_cnt > 16u) {
    barrier(CLK_LOCAL_MEM_FENCE);
    {
      const float8 _as2 = m16_load_sc8_idx(X_scale, sorted_token_ids, m0, 16u, m_cnt);
      const float8 _g2 = g2 * _as2;
      const float8 _s2 = (_g2 / ((float8)(1.0f) + exp(-_g2))) * (u2 * _as2);
      _M32_ST_SLM_ROW_G128(0u, _s2.s0); _M32_ST_SLM_ROW_G128(1u, _s2.s1);
      _M32_ST_SLM_ROW_G128(2u, _s2.s2); _M32_ST_SLM_ROW_G128(3u, _s2.s3);
      _M32_ST_SLM_ROW_G128(4u, _s2.s4); _M32_ST_SLM_ROW_G128(5u, _s2.s5);
      _M32_ST_SLM_ROW_G128(6u, _s2.s6); _M32_ST_SLM_ROW_G128(7u, _s2.s7);
    }
    if (m_cnt > 24u) {
      const float8 _as3 = m16_load_sc8_idx(X_scale, sorted_token_ids, m0, 24u, m_cnt);
      const float8 _g3 = g3 * _as3;
      const float8 _s3 = (_g3 / ((float8)(1.0f) + exp(-_g3))) * (u3 * _as3);
      _M32_ST_SLM_ROW_G128( 8u, _s3.s0); _M32_ST_SLM_ROW_G128( 9u, _s3.s1);
      _M32_ST_SLM_ROW_G128(10u, _s3.s2); _M32_ST_SLM_ROW_G128(11u, _s3.s3);
      _M32_ST_SLM_ROW_G128(12u, _s3.s4); _M32_ST_SLM_ROW_G128(13u, _s3.s5);
      _M32_ST_SLM_ROW_G128(14u, _s3.s6); _M32_ST_SLM_ROW_G128(15u, _s3.s7);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint e_row_abs = 16u + e_row;
    if (e_row_abs < m_cnt) {
      float _rmax = 0.0f;
      for (uint _i = 0u; _i < 8u; ++_i) _rmax = fmax(_rmax, Row_max[e_row][_i * 8u + lane]);
      _rmax = sub_group_reduce_max(_rmax);
      if (e_qtr == 0u && lane == 0u) {
        Mid_scale[m0 + e_row_abs] = (_rmax > 0.0f) ? (_rmax * (1.0f / 127.0f)) : 0.0f;
      }
      const float _inv = (_rmax > 0.0f) ? (127.0f / _rmax) : 0.0f;
      __global uint* _dst = Mid_i8 + (ulong)(m0 + e_row_abs) * (ulong)_n_pad4;
      for (uint _k4 = e_qtr * 8u + lane; _k4 < _n_pad4; _k4 += 32u) {
        const uint _b = _k4 << 2;
        const float4 _fv = (float4)((float)Mid_slm[e_row][_b + 0u], (float)Mid_slm[e_row][_b + 1u],
                                    (float)Mid_slm[e_row][_b + 2u], (float)Mid_slm[e_row][_b + 3u]);
        _dst[_k4] = as_uint(convert_char4_sat_rte(_fv * _inv));
      }
    }
  }
}

#undef _M32_ST_SLM_ROW_G128

// --- 6B. W4_XE symmetric g128 Down (16 SGs, BN=512, BM=32, 4x INT32 accum -> Out_f32!) ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void moe_dn_w4_sym_g128_m32(__global const uchar* __restrict__ W_down_exps,
                                     ulong down_stride,
                                     __global const uint* __restrict__ Mid_i8,
                                     __global const float* __restrict__ Mid_scale,
                                     __global float* __restrict__ Out_f32,
                                     __global const uint4* __restrict__ tile_desc,
                                     __global const uint* __restrict__ tile_count_dev,
                                     uint N, uint K_pad) {
  const uint bx = get_group_id(0);
  const uint slot = get_group_id(1);
  if (slot >= tile_count_dev[0]) return;
  __local uint As[16][4][64];  // 16 KiB
  const uint4 td = tile_desc[slot];
  const uint eid = td.x, m0 = td.y, m_cnt = td.z;
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint n0 = bx * 512u + sg * 32u;
  const uint K4 = K_pad >> 2, K32 = K_pad >> 5;
  const uint num_kg = K32 >> 2;
  const uint nb_cnt = (N + 7u) >> 3;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;
  __global const uchar* Wdb = W_down_exps + (ulong)eid * down_stride;
  __global const uint* Wdp = (__global const uint*)Wdb;
  __global const ushort* Wds = (__global const ushort*)(Wdb + p1_bytes);
  const uint sg_hi0 = sg >> 3, sg_hi1 = sg_hi0 + 2u, sg_lo = (sg & 7u) * 8u + lane;
  const float8 as0 = m16_load_sc8_lin(Mid_scale, m0,  0u, m_cnt);
  const float8 as1 = m16_load_sc8_lin(Mid_scale, m0,  8u, m_cnt);
  const float8 as2 = m16_load_sc8_lin(Mid_scale, m0, 16u, m_cnt);
  const float8 as3 = m16_load_sc8_lin(Mid_scale, m0, 24u, m_cnt);

  #define DN_W4_G128_M32_BODY(KB0, KCNT) \
    do { \
      for (uint _g = 0u; _g < (KCNT); _g += 4u) { \
        const uint _kg = ((KB0) + _g) >> 2; \
        int8 _i0 = (int8)(0), _i1 = (int8)(0), _i2 = (int8)(0), _i3 = (int8)(0); \
        for (uint _p = 0u; _p < 4u && (_g + _p) < (KCNT); ++_p) { \
          const uint _s = _g + _p; \
          const int4 _b = as_int4(intel_sub_group_block_read4(Wdp + ((ulong)nb * (ulong)K32 + (KB0) + _s) * 32ul) ^ (uint4)(0x88888888u)); \
          _i0 = intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][0][0])), _b, _i0); \
          if (m_cnt > 8u)  _i1 = intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][1][0])), _b, _i1); \
          if (m_cnt > 16u) _i2 = intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][2][0])), _b, _i2); \
          if (m_cnt > 24u) _i3 = intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][3][0])), _b, _i3); \
        } \
        const float _f = u16_to_f32(Wds[soa_sg8_idx(nb, _kg, num_kg, lane)]); \
        c0 = fma(convert_float8(_i0), _f, c0); \
        if (m_cnt > 8u)  c1 = fma(convert_float8(_i1), _f, c1); \
        if (m_cnt > 16u) c2 = fma(convert_float8(_i2), _f, c2); \
        if (m_cnt > 24u) c3 = fma(convert_float8(_i3), _f, c3); \
      } \
    } while (0)

  if (K32 <= 16u) {
    for (uint s = 0u; s < K32; ++s) {
      As[s][sg_hi0][sg_lo] = (sg < m_cnt) ? Mid_i8[(ulong)(m0 + sg) * (ulong)K4 + s * 8u + lane] : 0u;
      As[s][sg_hi1][sg_lo] = (sg + 16u < m_cnt) ? Mid_i8[(ulong)(m0 + sg + 16u) * (ulong)K4 + s * 8u + lane] : 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint bi = 0u; bi < 4u; ++bi) {
      const uint nb = min((n0 >> 3) + bi, nb_cnt - 1u);
      float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f), c2 = (float8)(0.0f), c3 = (float8)(0.0f);
      DN_W4_G128_M32_BODY(0u, K32);
      const uint cn = n0 + bi * 8u + lane;
      M16_STORE_OUT_8X8_F32(Out_f32, m0,  0u, m_cnt, cn, N, c0, as0);
      if (m_cnt > 8u)  M16_STORE_OUT_8X8_F32(Out_f32, m0,  8u, m_cnt, cn, N, c1, as1);
      if (m_cnt > 16u) M16_STORE_OUT_8X8_F32(Out_f32, m0, 16u, m_cnt, cn, N, c2, as2);
      if (m_cnt > 24u) M16_STORE_OUT_8X8_F32(Out_f32, m0, 24u, m_cnt, cn, N, c3, as3);
    }
  } else {
    for (uint bi = 0u; bi < 4u; ++bi) {
      const uint nb = min((n0 >> 3) + bi, nb_cnt - 1u);
      float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f), c2 = (float8)(0.0f), c3 = (float8)(0.0f);
      for (uint kb0 = 0u; kb0 < K32; kb0 += 16u) {
        const uint k_cnt = min(16u, K32 - kb0);
        for (uint s = 0u; s < k_cnt; ++s) {
          As[s][sg_hi0][sg_lo] = (sg < m_cnt) ? Mid_i8[(ulong)(m0 + sg) * (ulong)K4 + (kb0 + s) * 8u + lane] : 0u;
          As[s][sg_hi1][sg_lo] = (sg + 16u < m_cnt) ? Mid_i8[(ulong)(m0 + sg + 16u) * (ulong)K4 + (kb0 + s) * 8u + lane] : 0u;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        DN_W4_G128_M32_BODY(kb0, k_cnt);
        barrier(CLK_LOCAL_MEM_FENCE);
      }
      const uint cn = n0 + bi * 8u + lane;
      M16_STORE_OUT_8X8_F32(Out_f32, m0,  0u, m_cnt, cn, N, c0, as0);
      if (m_cnt > 8u)  M16_STORE_OUT_8X8_F32(Out_f32, m0,  8u, m_cnt, cn, N, c1, as1);
      if (m_cnt > 16u) M16_STORE_OUT_8X8_F32(Out_f32, m0, 16u, m_cnt, cn, N, c2, as2);
      if (m_cnt > 24u) M16_STORE_OUT_8X8_F32(Out_f32, m0, 24u, m_cnt, cn, N, c3, as3);
    }
  }
  #undef DN_W4_G128_M32_BODY
}

#define _M32_ST_SLM_ROW_NO_MAX(R, A0) \
  do { \
    const half _h0 = (half)(_v0_ok ? (A0) : 0.0f); \
    if (_p0_ok) Mid_slm[(R)][_c0] = _h0; \
  } while (0)

// --- 6C. W4_XE (g32/g128, sym & asymmetric AutoRound has_zp=1, optional fused FWHT-32 on Mid)
//         fused per-group Mid_i8 (64-SG, BN=512, BM=32, 26 KiB SLM; 128-GRF, 0 GRF spills,
//         0 private_size: SLM-staged X_scale_grp/X_sum_grp, block_read8, zero-array 2-pass g128!) ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void moe_gu_w4_zp_i8_fused_m32(__global const uchar* __restrict__ W_gate_exps,
                                        __global const uchar* __restrict__ W_up_exps,
                                        ulong gate_stride, ulong up_stride,
                                        __global const uint* __restrict__ X_i8,
                                        __global const float* __restrict__ X_scale_grp,
                                        __global const float* __restrict__ X_sum_grp,
                                        __global const uint* __restrict__ sorted_token_ids,
                                        __global uint* __restrict__ Mid_i8,
                                        __global float* __restrict__ Mid_scale_grp,
                                        __global float* __restrict__ Mid_sum_grp,
                                        __global const uint4* __restrict__ tile_desc,
                                        __global const uint* __restrict__ tile_count_dev,
                                        uint N, uint N_pad, uint K_pad,
                                        uint gu_gs_shift, uint has_zp, uint dn_gs,
                                        uint x_per_row, uint dn_fwht32) {
  const uint slot = get_group_id(0);
  if (slot >= tile_count_dev[0]) return;
  __local uint As[8][4][64];      // 8 KiB
  __local half Mid_slm[16][512];  // 16 KiB
  __local float Xsc_s[8][32];     // 1 KiB (SLM-staged X_scale_grp: eliminates 64x redundant loads)
  __local float Xsm_s[8][32];     // 1 KiB (SLM-staged X_sum_grp: total 26 KiB SLM, 0 private_size!)
  const uint4 td = tile_desc[slot];
  const uint eid = td.x, m0 = td.y, m_cnt = td.z;
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint n0 = sg * 8u;
  const uint K4 = K_pad >> 2, K32 = K_pad >> 5;
  const uint kb_per_grp = 1u << gu_gs_shift;
  const uint num_kg = K32 >> gu_gs_shift;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb = min(sg, nb_cnt - 1u);
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)num_kg * 16ul;

  __global const uchar* Wgb = W_gate_exps + (ulong)eid * gate_stride;
  __global const uchar* Wub = W_up_exps + (ulong)eid * up_stride;

  const uint l_row = sg & 31u;
  const uint l_half = sg >> 5;
  const uint tok = (l_row < m_cnt) ? sorted_token_ids[m0 + l_row] : 0u;
  const uint r_hi = l_row >> 3, r_lo = (l_row & 7u) * 8u + lane;

  float8 g0 = (float8)(0.0f), g1 = (float8)(0.0f), g2 = (float8)(0.0f), g3 = (float8)(0.0f);
  float8 u0 = (float8)(0.0f), u1 = (float8)(0.0f), u2 = (float8)(0.0f), u3 = (float8)(0.0f);

  // Scalar-SLM FMA helpers: keep Xsc_s/Xsm_s as uniform scalar broadcasts (0 extra float8 GRFs!).
  #define _GU32_FMA_SC(C, D, G, RO) \
    do { \
      (C).s0 = fma((D).s0, Xsc_s[(G)][(RO) + 0u], (C).s0); \
      (C).s1 = fma((D).s1, Xsc_s[(G)][(RO) + 1u], (C).s1); \
      (C).s2 = fma((D).s2, Xsc_s[(G)][(RO) + 2u], (C).s2); \
      (C).s3 = fma((D).s3, Xsc_s[(G)][(RO) + 3u], (C).s3); \
      (C).s4 = fma((D).s4, Xsc_s[(G)][(RO) + 4u], (C).s4); \
      (C).s5 = fma((D).s5, Xsc_s[(G)][(RO) + 5u], (C).s5); \
      (C).s6 = fma((D).s6, Xsc_s[(G)][(RO) + 6u], (C).s6); \
      (C).s7 = fma((D).s7, Xsc_s[(G)][(RO) + 7u], (C).s7); \
    } while (0)
  #define _GU32_FMA_SM(C, BZ, G, RO) \
    do { \
      (C).s0 = fma(Xsm_s[(G)][(RO) + 0u], (BZ), (C).s0); \
      (C).s1 = fma(Xsm_s[(G)][(RO) + 1u], (BZ), (C).s1); \
      (C).s2 = fma(Xsm_s[(G)][(RO) + 2u], (BZ), (C).s2); \
      (C).s3 = fma(Xsm_s[(G)][(RO) + 3u], (BZ), (C).s3); \
      (C).s4 = fma(Xsm_s[(G)][(RO) + 4u], (BZ), (C).s4); \
      (C).s5 = fma(Xsm_s[(G)][(RO) + 5u], (BZ), (C).s5); \
      (C).s6 = fma(Xsm_s[(G)][(RO) + 6u], (BZ), (C).s6); \
      (C).s7 = fma(Xsm_s[(G)][(RO) + 7u], (BZ), (C).s7); \
    } while (0)
  #define _GU32_STEP(S_IDX, G_IDX, B4, F_SC, C0, C1, C2, C3) \
    do { \
      { \
        const float8 _d = convert_float8(intel_sub_group_i8_i4_matrix_mad_k32( \
            as_int8(intel_sub_group_block_read8(&As[(S_IDX)][0][0])), (B4), (int8)(0))) * (F_SC); \
        _GU32_FMA_SC((C0), _d, (G_IDX), 0u); \
      } \
      if (m_cnt > 8u) { \
        const float8 _d = convert_float8(intel_sub_group_i8_i4_matrix_mad_k32( \
            as_int8(intel_sub_group_block_read8(&As[(S_IDX)][1][0])), (B4), (int8)(0))) * (F_SC); \
        _GU32_FMA_SC((C1), _d, (G_IDX), 8u); \
      } \
      if (m_cnt > 16u) { \
        const float8 _d = convert_float8(intel_sub_group_i8_i4_matrix_mad_k32( \
            as_int8(intel_sub_group_block_read8(&As[(S_IDX)][2][0])), (B4), (int8)(0))) * (F_SC); \
        _GU32_FMA_SC((C2), _d, (G_IDX), 16u); \
      } \
      if (m_cnt > 24u) { \
        const float8 _d = convert_float8(intel_sub_group_i8_i4_matrix_mad_k32( \
            as_int8(intel_sub_group_block_read8(&As[(S_IDX)][3][0])), (B4), (int8)(0))) * (F_SC); \
        _GU32_FMA_SC((C3), _d, (G_IDX), 24u); \
      } \
    } while (0)

  #define _GU_ZP32_1NB(WB, C0, C1, C2, C3) \
    do { \
      __global const uint* _wp = (__global const uint*)(WB); \
      __global const ushort* _ws = (__global const ushort*)((WB) + p1_bytes); \
      __global const ushort* _wz = (__global const ushort*)((WB) + p1_bytes + p2_bytes); \
      if (gu_gs_shift == 0u) { \
        const uint _keven = k_cnt & ~1u; \
        for (uint _s = 0u; _s < _keven; _s += 2u) { \
          const uint8 _w = intel_sub_group_block_read8(_wp + ((ulong)nb * (ulong)K32 + kb0 + _s) * 32ul); \
          const ushort2 _sc2 = intel_sub_group_block_read_us2(_ws + ((ulong)nb * (ulong)num_kg + kb0 + _s) * 8ul); \
          const ushort2 _zp2 = (has_zp == 1u) \
                                   ? intel_sub_group_block_read_us2(_wz + ((ulong)nb * (ulong)num_kg + kb0 + _s) * 8ul) \
                                   : (ushort2)(0, 0); \
          { \
            const int4 _b0 = as_int4(_w.lo ^ (uint4)(0x88888888u)); \
            const float _f0 = (has_zp == 2u) ? decode_w4_sw_scale(_sc2.x) : u16_to_f32(_sc2.x); \
            _GU32_STEP(_s, _s, _b0, _f0, C0, C1, C2, C3); \
            if (has_zp != 0u) { \
              const float _bz0 = (has_zp == 2u) ? ((8.0f - decode_w4_sw_zero(_sc2.x)) * _f0) \
                                                : fma(8.0f, _f0, -u16_to_f32(_zp2.x)); \
              _GU32_FMA_SM((C0), _bz0, _s, 0u); \
              if (m_cnt >  8u) _GU32_FMA_SM((C1), _bz0, _s,  8u); \
              if (m_cnt > 16u) _GU32_FMA_SM((C2), _bz0, _s, 16u); \
              if (m_cnt > 24u) _GU32_FMA_SM((C3), _bz0, _s, 24u); \
            } \
          } \
          { \
            const int4 _b1 = as_int4(_w.hi ^ (uint4)(0x88888888u)); \
            const float _f1 = (has_zp == 2u) ? decode_w4_sw_scale(_sc2.y) : u16_to_f32(_sc2.y); \
            _GU32_STEP(_s + 1u, _s + 1u, _b1, _f1, C0, C1, C2, C3); \
            if (has_zp != 0u) { \
              const float _bz1 = (has_zp == 2u) ? ((8.0f - decode_w4_sw_zero(_sc2.y)) * _f1) \
                                                : fma(8.0f, _f1, -u16_to_f32(_zp2.y)); \
              _GU32_FMA_SM((C0), _bz1, _s + 1u, 0u); \
              if (m_cnt >  8u) _GU32_FMA_SM((C1), _bz1, _s + 1u,  8u); \
              if (m_cnt > 16u) _GU32_FMA_SM((C2), _bz1, _s + 1u, 16u); \
              if (m_cnt > 24u) _GU32_FMA_SM((C3), _bz1, _s + 1u, 24u); \
            } \
          } \
        } \
        if (k_cnt > _keven) { \
          const uint _s = _keven; \
          const int4 _b = as_int4(intel_sub_group_block_read4(_wp + ((ulong)nb * (ulong)K32 + kb0 + _s) * 32ul) ^ (uint4)(0x88888888u)); \
          const ulong _sidx = soa_sg8_idx(nb, kb0 + _s, num_kg, lane); \
          const ushort _sw = _ws[_sidx]; \
          const float _f = (has_zp == 2u) ? decode_w4_sw_scale(_sw) : u16_to_f32(_sw); \
          _GU32_STEP(_s, _s, _b, _f, C0, C1, C2, C3); \
          if (has_zp != 0u) { \
            const float _bz = (has_zp == 2u) ? ((8.0f - decode_w4_sw_zero(_sw)) * _f) \
                                             : fma(8.0f, _f, -u16_to_f32(_wz[_sidx])); \
            _GU32_FMA_SM((C0), _bz, _s, 0u); \
            if (m_cnt >  8u) _GU32_FMA_SM((C1), _bz, _s,  8u); \
            if (m_cnt > 16u) _GU32_FMA_SM((C2), _bz, _s, 16u); \
            if (m_cnt > 24u) _GU32_FMA_SM((C3), _bz, _s, 24u); \
          } \
        } \
      } else { \
        for (uint _g = 0u; _g < g_cnt; ++_g) { \
          const uint _s0 = _g << 2; \
          const uint _kg = (kb0 >> 2) + _g; \
          const ulong _sidx = soa_sg8_idx(nb, _kg, num_kg, lane); \
          const ushort _sw = _ws[_sidx]; \
          const float _sc = (has_zp == 2u) ? decode_w4_sw_scale(_sw) : u16_to_f32(_sw); \
          for (uint _p = 0u; _p < 4u && (_s0 + _p) < k_cnt; _p += 2u) { \
            const uint _s = _s0 + _p; \
            if (_s + 1u < k_cnt) { \
              const uint8 _w = intel_sub_group_block_read8(_wp + ((ulong)nb * (ulong)K32 + kb0 + _s) * 32ul); \
              const int4 _b0 = as_int4(_w.lo ^ (uint4)(0x88888888u)); \
              _GU32_STEP(_s, _g, _b0, _sc, C0, C1, C2, C3); \
              const int4 _b1 = as_int4(_w.hi ^ (uint4)(0x88888888u)); \
              _GU32_STEP(_s + 1u, _g, _b1, _sc, C0, C1, C2, C3); \
            } else { \
              const int4 _b = as_int4(intel_sub_group_block_read4(_wp + ((ulong)nb * (ulong)K32 + kb0 + _s) * 32ul) ^ (uint4)(0x88888888u)); \
              _GU32_STEP(_s, _g, _b, _sc, C0, C1, C2, C3); \
            } \
          } \
          if (has_zp != 0u) { \
            const float _bz = (has_zp == 2u) ? ((8.0f - decode_w4_sw_zero(_sw)) * _sc) \
                                             : fma(8.0f, _sc, -u16_to_f32(_wz[_sidx])); \
            _GU32_FMA_SM((C0), _bz, _g, 0u); \
            if (m_cnt >  8u) _GU32_FMA_SM((C1), _bz, _g,  8u); \
            if (m_cnt > 16u) _GU32_FMA_SM((C2), _bz, _g, 16u); \
            if (m_cnt > 24u) _GU32_FMA_SM((C3), _bz, _g, 24u); \
          } \
        } \
      } \
    } while (0)

  for (uint kb0 = 0u; kb0 < K32; kb0 += 8u) {
    const uint k_cnt = min(8u, K32 - kb0);
    const uint g_cnt = (k_cnt + kb_per_grp - 1u) >> gu_gs_shift;
    const uint s_beg = l_half * 4u;
    const uint s_end = min(s_beg + 4u, k_cnt);
    for (uint s = s_beg; s < s_end; ++s) {
      As[s][r_hi][r_lo] = (l_row < m_cnt) ? X_i8[(ulong)tok * (ulong)K4 + (kb0 + s) * 8u + lane] : 0u;
    }
    if (l_half == 0u && lane < g_cnt) {
      const uint x_kg = (x_per_row != 0u) ? 0u : ((kb0 >> gu_gs_shift) + lane);
      const uint x_nkg = (x_per_row != 0u) ? 1u : num_kg;
      Xsc_s[lane][l_row] = (l_row < m_cnt) ? X_scale_grp[(ulong)tok * (ulong)x_nkg + x_kg] : 0.0f;
    }
    if (l_half == 1u && has_zp != 0u && lane < g_cnt) {
      const uint kg_abs = (kb0 >> gu_gs_shift) + lane;
      Xsm_s[lane][l_row] = (l_row < m_cnt) ? X_sum_grp[(ulong)tok * (ulong)num_kg + kg_abs] : 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    _GU_ZP32_1NB(Wgb, g0, g1, g2, g3);
    _GU_ZP32_1NB(Wub, u0, u1, u2, u3);
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  #undef _GU_ZP32_1NB
  #undef _GU32_STEP
  #undef _GU32_FMA_SM
  #undef _GU32_FMA_SC

  const uint _c0 = n0 + lane;
  const uint _v0_ok = (_c0 < N) ? 1u : 0u;
  const uint _p0_ok = (_c0 < N_pad) ? 1u : 0u;
  const uint e_row = sg & 15u;
  const uint e_qtr = sg >> 4;
  const uint n_pad4 = N_pad >> 2;
  const uint mid_num_kg = N_pad / dn_gs;

  // Zero-private-array per-group quantization epilogue (2-pass SLM for dn_gs=128 -> 0 private_size!)
  #define QUANT_MID_SLM_ROW_GRP(SLM_R, ABS_R) \
    do { \
      __global uint* _dst = Mid_i8 + (ulong)(m0 + (ABS_R)) * (ulong)n_pad4; \
      if (dn_gs == 32u) { \
        for (uint _kg = e_qtr; _kg < mid_num_kg; _kg += 4u) { \
          const uint _b = (_kg << 5) + (lane << 2); \
          float4 _fv = (float4)((float)Mid_slm[(SLM_R)][_b + 0u], (float)Mid_slm[(SLM_R)][_b + 1u], \
                                (float)Mid_slm[(SLM_R)][_b + 2u], (float)Mid_slm[(SLM_R)][_b + 3u]); \
          if (dn_fwht32 != 0u) _fv = fwht32_sg8(_fv, lane); \
          const float4 _av = fabs(_fv); \
          const float _gmax = sub_group_reduce_max(fmax(fmax(_av.x, _av.y), fmax(_av.z, _av.w))); \
          const float _gsum = sub_group_reduce_add(_fv.x + _fv.y + _fv.z + _fv.w); \
          if (lane == 0u) { \
            const ulong _gi = (ulong)(m0 + (ABS_R)) * (ulong)mid_num_kg + _kg; \
            Mid_scale_grp[_gi] = (_gmax > 0.0f) ? (_gmax * (1.0f / 127.0f)) : 0.0f; \
            Mid_sum_grp[_gi] = _gsum; \
          } \
          const float _inv = (_gmax > 0.0f) ? (127.0f / _gmax) : 0.0f; \
          _dst[_kg * 8u + lane] = as_uint(convert_char4_sat_rte(_fv * _inv)); \
        } \
      } else { \
        for (uint _kg = e_qtr; _kg < mid_num_kg; _kg += 4u) { \
          const uint _kb0 = _kg << 2; \
          float _lm = 0.0f, _ls = 0.0f; \
          for (uint _s = 0u; _s < 4u; ++_s) { \
            const uint _b = ((_kb0 + _s) << 5) + (lane << 2); \
            float4 _fv = (float4)((float)Mid_slm[(SLM_R)][_b + 0u], (float)Mid_slm[(SLM_R)][_b + 1u], \
                                  (float)Mid_slm[(SLM_R)][_b + 2u], (float)Mid_slm[(SLM_R)][_b + 3u]); \
            if (dn_fwht32 != 0u) _fv = fwht32_sg8(_fv, lane); \
            const float4 _av = fabs(_fv); \
            _lm = fmax(_lm, fmax(fmax(_av.x, _av.y), fmax(_av.z, _av.w))); \
            _ls += _fv.x + _fv.y + _fv.z + _fv.w; \
          } \
          const float _gmax = sub_group_reduce_max(_lm); \
          const float _gsum = sub_group_reduce_add(_ls); \
          if (lane == 0u) { \
            const ulong _gi = (ulong)(m0 + (ABS_R)) * (ulong)mid_num_kg + _kg; \
            Mid_scale_grp[_gi] = (_gmax > 0.0f) ? (_gmax * (1.0f / 127.0f)) : 0.0f; \
            Mid_sum_grp[_gi] = _gsum; \
          } \
          const float _inv = (_gmax > 0.0f) ? (127.0f / _gmax) : 0.0f; \
          for (uint _s = 0u; _s < 4u; ++_s) { \
            const uint _b = ((_kb0 + _s) << 5) + (lane << 2); \
            float4 _fv = (float4)((float)Mid_slm[(SLM_R)][_b + 0u], (float)Mid_slm[(SLM_R)][_b + 1u], \
                                  (float)Mid_slm[(SLM_R)][_b + 2u], (float)Mid_slm[(SLM_R)][_b + 3u]); \
            if (dn_fwht32 != 0u) _fv = fwht32_sg8(_fv, lane); \
            _dst[(_kb0 + _s) * 8u + lane] = as_uint(convert_char4_sat_rte(_fv * _inv)); \
          } \
        } \
      } \
    } while (0)

  // Epilogue Pass 1: rows 0..15
  {
    const float8 _s0 = (g0 / ((float8)(1.0f) + exp(-g0))) * u0;
    _M32_ST_SLM_ROW_NO_MAX(0u, _s0.s0); _M32_ST_SLM_ROW_NO_MAX(1u, _s0.s1);
    _M32_ST_SLM_ROW_NO_MAX(2u, _s0.s2); _M32_ST_SLM_ROW_NO_MAX(3u, _s0.s3);
    _M32_ST_SLM_ROW_NO_MAX(4u, _s0.s4); _M32_ST_SLM_ROW_NO_MAX(5u, _s0.s5);
    _M32_ST_SLM_ROW_NO_MAX(6u, _s0.s6); _M32_ST_SLM_ROW_NO_MAX(7u, _s0.s7);
  }
  if (m_cnt > 8u) {
    const float8 _s1 = (g1 / ((float8)(1.0f) + exp(-g1))) * u1;
    _M32_ST_SLM_ROW_NO_MAX( 8u, _s1.s0); _M32_ST_SLM_ROW_NO_MAX( 9u, _s1.s1);
    _M32_ST_SLM_ROW_NO_MAX(10u, _s1.s2); _M32_ST_SLM_ROW_NO_MAX(11u, _s1.s3);
    _M32_ST_SLM_ROW_NO_MAX(12u, _s1.s4); _M32_ST_SLM_ROW_NO_MAX(13u, _s1.s5);
    _M32_ST_SLM_ROW_NO_MAX(14u, _s1.s6); _M32_ST_SLM_ROW_NO_MAX(15u, _s1.s7);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (e_row < m_cnt) {
    QUANT_MID_SLM_ROW_GRP(e_row, e_row);
  }

  // Epilogue Pass 2: rows 16..31
  if (m_cnt > 16u) {
    barrier(CLK_LOCAL_MEM_FENCE);
    {
      const float8 _s2 = (g2 / ((float8)(1.0f) + exp(-g2))) * u2;
      _M32_ST_SLM_ROW_NO_MAX(0u, _s2.s0); _M32_ST_SLM_ROW_NO_MAX(1u, _s2.s1);
      _M32_ST_SLM_ROW_NO_MAX(2u, _s2.s2); _M32_ST_SLM_ROW_NO_MAX(3u, _s2.s3);
      _M32_ST_SLM_ROW_NO_MAX(4u, _s2.s4); _M32_ST_SLM_ROW_NO_MAX(5u, _s2.s5);
      _M32_ST_SLM_ROW_NO_MAX(6u, _s2.s6); _M32_ST_SLM_ROW_NO_MAX(7u, _s2.s7);
    }
    if (m_cnt > 24u) {
      const float8 _s3 = (g3 / ((float8)(1.0f) + exp(-g3))) * u3;
      _M32_ST_SLM_ROW_NO_MAX( 8u, _s3.s0); _M32_ST_SLM_ROW_NO_MAX( 9u, _s3.s1);
      _M32_ST_SLM_ROW_NO_MAX(10u, _s3.s2); _M32_ST_SLM_ROW_NO_MAX(11u, _s3.s3);
      _M32_ST_SLM_ROW_NO_MAX(12u, _s3.s4); _M32_ST_SLM_ROW_NO_MAX(13u, _s3.s5);
      _M32_ST_SLM_ROW_NO_MAX(14u, _s3.s6); _M32_ST_SLM_ROW_NO_MAX(15u, _s3.s7);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint e_row_abs = 16u + e_row;
    if (e_row_abs < m_cnt) {
      QUANT_MID_SLM_ROW_GRP(e_row, e_row_abs);
    }
  }
  #undef QUANT_MID_SLM_ROW_GRP
}

// --- 6C2. W4_XE (g32/g128, sym & asym AutoRound has_zp=1) fused per-group Mid_i8
//          (32-SG, BN=512, BM=16, 26 KiB SLM; 2 concurrent WGs/Xe-core, 0 spills, 0 private_size!) ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void moe_gu_w4_zp_i8_fused_m16(__global const uchar* __restrict__ W_gate_exps,
                                        __global const uchar* __restrict__ W_up_exps,
                                        ulong gate_stride, ulong up_stride,
                                        __global const uint* __restrict__ X_i8,
                                        __global const float* __restrict__ X_scale_grp,
                                        __global const float* __restrict__ X_sum_grp,
                                        __global const uint* __restrict__ sorted_token_ids,
                                        __global uint* __restrict__ Mid_i8,
                                        __global float* __restrict__ Mid_scale_grp,
                                        __global float* __restrict__ Mid_sum_grp,
                                        __global const uint4* __restrict__ tile_desc,
                                        __global const uint* __restrict__ tile_count_dev,
                                        uint N, uint N_pad, uint K_pad,
                                        uint gu_gs_shift, uint has_zp, uint dn_gs,
                                        uint x_per_row, uint dn_fwht32) {
  const uint slot = get_group_id(0);
  if (slot >= tile_count_dev[0]) return;
  __local uint As[16][2][64];     // 8 KiB
  __local half Mid_slm[16][512];  // 16 KiB
  __local float Xsc_s[16][16];    // 1 KiB
  __local float Xsm_s[16][16];    // 1 KiB (total 26 KiB SLM, 0 private_size!)
  const uint4 td = tile_desc[slot];
  const uint eid = td.x, m0 = td.y, m_cnt = td.z;
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint n0 = sg * 16u;
  const uint K4 = K_pad >> 2, K32 = K_pad >> 5;
  const uint kb_per_grp = 1u << gu_gs_shift;
  const uint num_kg = K32 >> gu_gs_shift;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u);
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u);
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)num_kg * 16ul;

  __global const uchar* Wgb = W_gate_exps + (ulong)eid * gate_stride;
  __global const uchar* Wub = W_up_exps + (ulong)eid * up_stride;

  const uint l_row = sg & 15u;
  const uint l_half = sg >> 4;
  const uint tok = (l_row < m_cnt) ? sorted_token_ids[m0 + l_row] : 0u;
  const uint r_hi = l_row >> 3, r_lo = (l_row & 7u) * 8u + lane;

  float8 g00 = (float8)(0.0f), g01 = (float8)(0.0f), g10 = (float8)(0.0f), g11 = (float8)(0.0f);
  float8 u00 = (float8)(0.0f), u01 = (float8)(0.0f), u10 = (float8)(0.0f), u11 = (float8)(0.0f);

  // Scalar-SLM FMA helpers: 0 extra float8 GRFs + no int8 _i0/_i1 in g128 -> guaranteed 0 spills!
  #define _GU16_FMA_SC(C, D, G, RO) \
    do { \
      (C).s0 = fma((D).s0, Xsc_s[(G)][(RO) + 0u], (C).s0); \
      (C).s1 = fma((D).s1, Xsc_s[(G)][(RO) + 1u], (C).s1); \
      (C).s2 = fma((D).s2, Xsc_s[(G)][(RO) + 2u], (C).s2); \
      (C).s3 = fma((D).s3, Xsc_s[(G)][(RO) + 3u], (C).s3); \
      (C).s4 = fma((D).s4, Xsc_s[(G)][(RO) + 4u], (C).s4); \
      (C).s5 = fma((D).s5, Xsc_s[(G)][(RO) + 5u], (C).s5); \
      (C).s6 = fma((D).s6, Xsc_s[(G)][(RO) + 6u], (C).s6); \
      (C).s7 = fma((D).s7, Xsc_s[(G)][(RO) + 7u], (C).s7); \
    } while (0)
  #define _GU16_FMA_SM(C, BZ, G, RO) \
    do { \
      (C).s0 = fma(Xsm_s[(G)][(RO) + 0u], (BZ), (C).s0); \
      (C).s1 = fma(Xsm_s[(G)][(RO) + 1u], (BZ), (C).s1); \
      (C).s2 = fma(Xsm_s[(G)][(RO) + 2u], (BZ), (C).s2); \
      (C).s3 = fma(Xsm_s[(G)][(RO) + 3u], (BZ), (C).s3); \
      (C).s4 = fma(Xsm_s[(G)][(RO) + 4u], (BZ), (C).s4); \
      (C).s5 = fma(Xsm_s[(G)][(RO) + 5u], (BZ), (C).s5); \
      (C).s6 = fma(Xsm_s[(G)][(RO) + 6u], (BZ), (C).s6); \
      (C).s7 = fma(Xsm_s[(G)][(RO) + 7u], (BZ), (C).s7); \
    } while (0)
  #define _GU16_STEP(S_IDX, G_IDX, B4, F_SC, C0, C1) \
    do { \
      { \
        const float8 _d = convert_float8(intel_sub_group_i8_i4_matrix_mad_k32( \
            as_int8(intel_sub_group_block_read8(&As[(S_IDX)][0][0])), (B4), (int8)(0))) * (F_SC); \
        _GU16_FMA_SC((C0), _d, (G_IDX), 0u); \
      } \
      if (m_cnt > 8u) { \
        const float8 _d = convert_float8(intel_sub_group_i8_i4_matrix_mad_k32( \
            as_int8(intel_sub_group_block_read8(&As[(S_IDX)][1][0])), (B4), (int8)(0))) * (F_SC); \
        _GU16_FMA_SC((C1), _d, (G_IDX), 8u); \
      } \
    } while (0)

  #define _GU_ZP16_1NB(WB, NB, C0, C1) \
    do { \
      __global const uint* _wp = (__global const uint*)(WB); \
      __global const ushort* _ws = (__global const ushort*)((WB) + p1_bytes); \
      __global const ushort* _wz = (__global const ushort*)((WB) + p1_bytes + p2_bytes); \
      if (gu_gs_shift == 0u) { \
        const uint _keven = k_cnt & ~1u; \
        for (uint _s = 0u; _s < _keven; _s += 2u) { \
          const uint8 _w = intel_sub_group_block_read8(_wp + ((ulong)(NB) * (ulong)K32 + kb0 + _s) * 32ul); \
          const ushort2 _sc2 = intel_sub_group_block_read_us2(_ws + ((ulong)(NB) * (ulong)num_kg + kb0 + _s) * 8ul); \
          const ushort2 _zp2 = (has_zp == 1u) \
                                   ? intel_sub_group_block_read_us2(_wz + ((ulong)(NB) * (ulong)num_kg + kb0 + _s) * 8ul) \
                                   : (ushort2)(0, 0); \
          { \
            const int4 _b0 = as_int4(_w.lo ^ (uint4)(0x88888888u)); \
            const float _f0 = (has_zp == 2u) ? decode_w4_sw_scale(_sc2.x) : u16_to_f32(_sc2.x); \
            _GU16_STEP(_s, _s, _b0, _f0, C0, C1); \
            if (has_zp != 0u) { \
              const float _bz0 = (has_zp == 2u) ? ((8.0f - decode_w4_sw_zero(_sc2.x)) * _f0) \
                                                : fma(8.0f, _f0, -u16_to_f32(_zp2.x)); \
              _GU16_FMA_SM((C0), _bz0, _s, 0u); \
              if (m_cnt > 8u) _GU16_FMA_SM((C1), _bz0, _s, 8u); \
            } \
          } \
          { \
            const int4 _b1 = as_int4(_w.hi ^ (uint4)(0x88888888u)); \
            const float _f1 = (has_zp == 2u) ? decode_w4_sw_scale(_sc2.y) : u16_to_f32(_sc2.y); \
            _GU16_STEP(_s + 1u, _s + 1u, _b1, _f1, C0, C1); \
            if (has_zp != 0u) { \
              const float _bz1 = (has_zp == 2u) ? ((8.0f - decode_w4_sw_zero(_sc2.y)) * _f1) \
                                                : fma(8.0f, _f1, -u16_to_f32(_zp2.y)); \
              _GU16_FMA_SM((C0), _bz1, _s + 1u, 0u); \
              if (m_cnt > 8u) _GU16_FMA_SM((C1), _bz1, _s + 1u, 8u); \
            } \
          } \
        } \
        if (k_cnt > _keven) { \
          const uint _s = _keven; \
          const int4 _b = as_int4(intel_sub_group_block_read4(_wp + ((ulong)(NB) * (ulong)K32 + kb0 + _s) * 32ul) ^ (uint4)(0x88888888u)); \
          const ulong _sidx = soa_sg8_idx((NB), kb0 + _s, num_kg, lane); \
          const ushort _sw = _ws[_sidx]; \
          const float _f = (has_zp == 2u) ? decode_w4_sw_scale(_sw) : u16_to_f32(_sw); \
          _GU16_STEP(_s, _s, _b, _f, C0, C1); \
          if (has_zp != 0u) { \
            const float _bz = (has_zp == 2u) ? ((8.0f - decode_w4_sw_zero(_sw)) * _f) \
                                             : fma(8.0f, _f, -u16_to_f32(_wz[_sidx])); \
            _GU16_FMA_SM((C0), _bz, _s, 0u); \
            if (m_cnt > 8u) _GU16_FMA_SM((C1), _bz, _s, 8u); \
          } \
        } \
      } else { \
        for (uint _g = 0u; _g < g_cnt; ++_g) { \
          const uint _s0 = _g << 2; \
          const uint _kg = (kb0 >> 2) + _g; \
          const ulong _sidx = soa_sg8_idx((NB), _kg, num_kg, lane); \
          const ushort _sw = _ws[_sidx]; \
          const float _sc = (has_zp == 2u) ? decode_w4_sw_scale(_sw) : u16_to_f32(_sw); \
          for (uint _p = 0u; _p < 4u && (_s0 + _p) < k_cnt; _p += 2u) { \
            const uint _s = _s0 + _p; \
            if (_s + 1u < k_cnt) { \
              const uint8 _w = intel_sub_group_block_read8(_wp + ((ulong)(NB) * (ulong)K32 + kb0 + _s) * 32ul); \
              const int4 _b0 = as_int4(_w.lo ^ (uint4)(0x88888888u)); \
              _GU16_STEP(_s, _g, _b0, _sc, C0, C1); \
              const int4 _b1 = as_int4(_w.hi ^ (uint4)(0x88888888u)); \
              _GU16_STEP(_s + 1u, _g, _b1, _sc, C0, C1); \
            } else { \
              const int4 _b = as_int4(intel_sub_group_block_read4(_wp + ((ulong)(NB) * (ulong)K32 + kb0 + _s) * 32ul) ^ (uint4)(0x88888888u)); \
              _GU16_STEP(_s, _g, _b, _sc, C0, C1); \
            } \
          } \
          if (has_zp != 0u) { \
            const float _bz = (has_zp == 2u) ? ((8.0f - decode_w4_sw_zero(_sw)) * _sc) \
                                             : fma(8.0f, _sc, -u16_to_f32(_wz[_sidx])); \
            _GU16_FMA_SM((C0), _bz, _g, 0u); \
            if (m_cnt > 8u) _GU16_FMA_SM((C1), _bz, _g, 8u); \
          } \
        } \
      } \
    } while (0)

  for (uint kb0 = 0u; kb0 < K32; kb0 += 16u) {
    const uint k_cnt = min(16u, K32 - kb0);
    const uint g_cnt = (k_cnt + kb_per_grp - 1u) >> gu_gs_shift;
    const uint s_beg = l_half * 8u;
    const uint s_end = min(s_beg + 8u, k_cnt);
    for (uint s = s_beg; s < s_end; ++s) {
      As[s][r_hi][r_lo] = (l_row < m_cnt) ? X_i8[(ulong)tok * (ulong)K4 + (kb0 + s) * 8u + lane] : 0u;
    }
    const uint g_load = l_half * 8u + lane;
    if (g_load < g_cnt) {
      const uint x_kg = (x_per_row != 0u) ? 0u : ((kb0 >> gu_gs_shift) + g_load);
      const uint x_nkg = (x_per_row != 0u) ? 1u : num_kg;
      Xsc_s[g_load][l_row] = (l_row < m_cnt) ? X_scale_grp[(ulong)tok * (ulong)x_nkg + x_kg] : 0.0f;
      if (has_zp != 0u) {
        const uint kg_abs = (kb0 >> gu_gs_shift) + g_load;
        Xsm_s[g_load][l_row] = (l_row < m_cnt) ? X_sum_grp[(ulong)tok * (ulong)num_kg + kg_abs] : 0.0f;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    _GU_ZP16_1NB(Wgb, nb0, g00, g10);
    _GU_ZP16_1NB(Wgb, nb1, g01, g11);
    _GU_ZP16_1NB(Wub, nb0, u00, u10);
    _GU_ZP16_1NB(Wub, nb1, u01, u11);
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  #undef _GU_ZP16_1NB
  #undef _GU16_STEP
  #undef _GU16_FMA_SM
  #undef _GU16_FMA_SC

  const uint _c0 = n0 + lane, _c1 = n0 + 8u + lane;
  const uint _v0_ok = (_c0 < N) ? 1u : 0u;
  const uint _v1_ok = (_c1 < N) ? 1u : 0u;
  const uint _p0_ok = (_c0 < N_pad) ? 1u : 0u;
  const uint _p1_ok = (_c1 < N_pad) ? 1u : 0u;
  #define _ST_M16_NO_MAX(R, A0, A1) \
    do { \
      if (_p0_ok) Mid_slm[(R)][_c0] = (half)(_v0_ok ? (A0) : 0.0f); \
      if (_p1_ok) Mid_slm[(R)][_c1] = (half)(_v1_ok ? (A1) : 0.0f); \
    } while (0)
  {
    const float8 _s00 = (g00 / ((float8)(1.0f) + exp(-g00))) * u00;
    const float8 _s01 = (g01 / ((float8)(1.0f) + exp(-g01))) * u01;
    _ST_M16_NO_MAX(0u, _s00.s0, _s01.s0); _ST_M16_NO_MAX(1u, _s00.s1, _s01.s1);
    _ST_M16_NO_MAX(2u, _s00.s2, _s01.s2); _ST_M16_NO_MAX(3u, _s00.s3, _s01.s3);
    _ST_M16_NO_MAX(4u, _s00.s4, _s01.s4); _ST_M16_NO_MAX(5u, _s00.s5, _s01.s5);
    _ST_M16_NO_MAX(6u, _s00.s6, _s01.s6); _ST_M16_NO_MAX(7u, _s00.s7, _s01.s7);
  }
  if (m_cnt > 8u) {
    const float8 _s10 = (g10 / ((float8)(1.0f) + exp(-g10))) * u10;
    const float8 _s11 = (g11 / ((float8)(1.0f) + exp(-g11))) * u11;
    _ST_M16_NO_MAX( 8u, _s10.s0, _s11.s0); _ST_M16_NO_MAX( 9u, _s10.s1, _s11.s1);
    _ST_M16_NO_MAX(10u, _s10.s2, _s11.s2); _ST_M16_NO_MAX(11u, _s10.s3, _s11.s3);
    _ST_M16_NO_MAX(12u, _s10.s4, _s11.s4); _ST_M16_NO_MAX(13u, _s10.s5, _s11.s5);
    _ST_M16_NO_MAX(14u, _s10.s6, _s11.s6); _ST_M16_NO_MAX(15u, _s10.s7, _s11.s7);
  }
  #undef _ST_M16_NO_MAX
  barrier(CLK_LOCAL_MEM_FENCE);

  if (l_row < m_cnt) {
    const uint n_pad4 = N_pad >> 2;
    const uint mid_num_kg = N_pad / dn_gs;
    __global uint* _dst = Mid_i8 + (ulong)(m0 + l_row) * (ulong)n_pad4;
    if (dn_gs == 32u) {
      for (uint _kg = l_half; _kg < mid_num_kg; _kg += 2u) {
        const uint _b = (_kg << 5) + (lane << 2);
        float4 _fv = (float4)((float)Mid_slm[l_row][_b + 0u], (float)Mid_slm[l_row][_b + 1u],
                              (float)Mid_slm[l_row][_b + 2u], (float)Mid_slm[l_row][_b + 3u]);
        if (dn_fwht32 != 0u) _fv = fwht32_sg8(_fv, lane);
        const float4 _av = fabs(_fv);
        const float _gmax = sub_group_reduce_max(fmax(fmax(_av.x, _av.y), fmax(_av.z, _av.w)));
        const float _gsum = sub_group_reduce_add(_fv.x + _fv.y + _fv.z + _fv.w);
        if (lane == 0u) {
          const ulong _gi = (ulong)(m0 + l_row) * (ulong)mid_num_kg + _kg;
          Mid_scale_grp[_gi] = (_gmax > 0.0f) ? (_gmax * (1.0f / 127.0f)) : 0.0f;
          Mid_sum_grp[_gi] = _gsum;
        }
        const float _inv = (_gmax > 0.0f) ? (127.0f / _gmax) : 0.0f;
        _dst[_kg * 8u + lane] = as_uint(convert_char4_sat_rte(_fv * _inv));
      }
    } else {
      for (uint _kg = l_half; _kg < mid_num_kg; _kg += 2u) {
        const uint _kb0 = _kg << 2;
        float _lm = 0.0f, _ls = 0.0f;
        for (uint _s = 0u; _s < 4u; ++_s) {
          const uint _b = ((_kb0 + _s) << 5) + (lane << 2);
          float4 _fv = (float4)((float)Mid_slm[l_row][_b + 0u], (float)Mid_slm[l_row][_b + 1u],
                                (float)Mid_slm[l_row][_b + 2u], (float)Mid_slm[l_row][_b + 3u]);
          if (dn_fwht32 != 0u) _fv = fwht32_sg8(_fv, lane);
          const float4 _av = fabs(_fv);
          _lm = fmax(_lm, fmax(fmax(_av.x, _av.y), fmax(_av.z, _av.w)));
          _ls += _fv.x + _fv.y + _fv.z + _fv.w;
        }
        const float _gmax = sub_group_reduce_max(_lm);
        const float _gsum = sub_group_reduce_add(_ls);
        if (lane == 0u) {
          const ulong _gi = (ulong)(m0 + l_row) * (ulong)mid_num_kg + _kg;
          Mid_scale_grp[_gi] = (_gmax > 0.0f) ? (_gmax * (1.0f / 127.0f)) : 0.0f;
          Mid_sum_grp[_gi] = _gsum;
        }
        const float _inv = (_gmax > 0.0f) ? (127.0f / _gmax) : 0.0f;
        for (uint _s = 0u; _s < 4u; ++_s) {
          const uint _b = ((_kb0 + _s) << 5) + (lane << 2);
          float4 _fv = (float4)((float)Mid_slm[l_row][_b + 0u], (float)Mid_slm[l_row][_b + 1u],
                                (float)Mid_slm[l_row][_b + 2u], (float)Mid_slm[l_row][_b + 3u]);
          if (dn_fwht32 != 0u) _fv = fwht32_sg8(_fv, lane);
          _dst[(_kb0 + _s) * 8u + lane] = as_uint(convert_char4_sat_rte(_fv * _inv));
        }
      }
    }
  }
}

// ============================================================================
// ARCJet v2.0 Speed Track S1 — Symmetric Gate+Up -> Per-Group Mid_i8 Kernels
//   When W_gate_exps / W_up_exps are symmetric (has_zero_point=0) and W_down_exps
//   is asymmetric (has_zero_point=1, live v18-qwen4-fp8-mixed-w8-w4-asym-down pack!):
//     - Gate+Up executes the exact fast 128-GRF symmetric K-loop (block_read8 +
//       block_read_us2, ZERO X_scale loads in the K-loop, X_scale applied ONCE in
//       the epilogue!), then quantizes Mid_slm per-group (dn_gs=32/128, optional
//       FWHT-32) with ZERO private arrays (0 spills, 0 private_size, 24 KiB SLM!).
//     - Adaptive BM=16 (32-SG, 2 concurrent WGs/Xe-core at pp512 avg_m_e=16) and
//       BM=32 (64-SG, 2x weight reuse at pp896/pp1024/pp2048 avg_m_e >= 24).
// ============================================================================

// --- 6E1. Symmetric W4_XE g32 Gate+Up -> Per-Group Mid_i8 (BM=16, 32-SG, 24 KiB SLM) ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void moe_gu_w4_sym_g32_fused_i8_grp_m16(__global const uchar* __restrict__ W_gate_exps,
                                                 __global const uchar* __restrict__ W_up_exps,
                                                 ulong gate_stride, ulong up_stride,
                                                 __global const uint* __restrict__ X_i8,
                                                 __global const float* __restrict__ X_scale,
                                                 __global const uint* __restrict__ sorted_token_ids,
                                                 __global uint* __restrict__ Mid_i8,
                                                 __global float* __restrict__ Mid_scale_grp,
                                                 __global float* __restrict__ Mid_sum_grp,
                                                 __global const uint4* __restrict__ tile_desc,
                                                 __global const uint* __restrict__ tile_count_dev,
                                                 uint N, uint N_pad, uint K_pad,
                                                 uint dn_gs, uint dn_fwht32) {
  const uint slot = get_group_id(0);
  if (slot >= tile_count_dev[0]) return;
  __local uint As[16][2][64];     // 8 KiB
  __local half Mid_slm[16][512];  // 16 KiB (total 24 KiB SLM, ZERO Row_max, ZERO private_size!)
  const uint4 td = tile_desc[slot];
  const uint eid = td.x, m0 = td.y, m_cnt = td.z;
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint n0 = sg * 16u;
  const uint K4 = K_pad >> 2, K32 = K_pad >> 5;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u);
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u);
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;
  __global const uchar* Wgb = W_gate_exps + (ulong)eid * gate_stride;
  __global const uchar* Wub = W_up_exps + (ulong)eid * up_stride;
  __global const uint* Wgp = (__global const uint*)Wgb;
  __global const ushort* Wgs = (__global const ushort*)(Wgb + p1_bytes);
  __global const uint* Wup = (__global const uint*)Wub;
  __global const ushort* Wus = (__global const ushort*)(Wub + p1_bytes);

  const uint l_row = sg & 15u;
  const uint l_half = sg >> 4;
  const uint tok = (l_row < m_cnt) ? sorted_token_ids[m0 + l_row] : 0u;
  const uint r_hi = l_row >> 3, r_lo = (l_row & 7u) * 8u + lane;

  float8 g00 = (float8)(0.0f), g01 = (float8)(0.0f), g10 = (float8)(0.0f), g11 = (float8)(0.0f);
  float8 u00 = (float8)(0.0f), u01 = (float8)(0.0f), u10 = (float8)(0.0f), u11 = (float8)(0.0f);

  for (uint kb0 = 0u; kb0 < K32; kb0 += 16u) {
    const uint k_cnt = min(16u, K32 - kb0);
    const uint k_even = k_cnt & ~1u;
    const uint s_beg = l_half * 8u;
    const uint s_end = min(s_beg + 8u, k_cnt);
    for (uint s = s_beg; s < s_end; ++s) {
      As[s][r_hi][r_lo] = (l_row < m_cnt) ? X_i8[(ulong)tok * (ulong)K4 + (kb0 + s) * 8u + lane] : 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    #define _S1_G32_M16_1NB(WP, WS, NB, C0, C1) \
      do { \
        for (uint _s = 0u; _s < k_even; _s += 2u) { \
          const uint8 _w = intel_sub_group_block_read8((WP) + ((ulong)(NB) * (ulong)K32 + kb0 + _s) * 32ul); \
          const ushort2 _sc = intel_sub_group_block_read_us2((WS) + ((ulong)(NB) * (ulong)K32 + kb0 + _s) * 8ul); \
          { \
            const int4 _b0 = as_int4(_w.lo ^ (uint4)(0x88888888u)); \
            const float _f0 = u16_to_f32(_sc.x); \
            (C0) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][0][0])), _b0, (int8)(0))), _f0, (C0)); \
            if (m_cnt > 8u) (C1) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][1][0])), _b0, (int8)(0))), _f0, (C1)); \
          } \
          { \
            const int4 _b1 = as_int4(_w.hi ^ (uint4)(0x88888888u)); \
            const float _f1 = u16_to_f32(_sc.y); \
            (C0) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s + 1u][0][0])), _b1, (int8)(0))), _f1, (C0)); \
            if (m_cnt > 8u) (C1) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s + 1u][1][0])), _b1, (int8)(0))), _f1, (C1)); \
          } \
        } \
        if (k_cnt > k_even) { \
          const uint _s = k_even; \
          const int4 _b = as_int4(intel_sub_group_block_read4((WP) + ((ulong)(NB) * (ulong)K32 + kb0 + _s) * 32ul) ^ (uint4)(0x88888888u)); \
          const float _f = u16_to_f32((WS)[soa_sg8_idx((NB), kb0 + _s, K32, lane)]); \
          (C0) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][0][0])), _b, (int8)(0))), _f, (C0)); \
          if (m_cnt > 8u) (C1) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][1][0])), _b, (int8)(0))), _f, (C1)); \
        } \
      } while (0)

    _S1_G32_M16_1NB(Wgp, Wgs, nb0, g00, g10);
    _S1_G32_M16_1NB(Wgp, Wgs, nb1, g01, g11);
    _S1_G32_M16_1NB(Wup, Wus, nb0, u00, u10);
    _S1_G32_M16_1NB(Wup, Wus, nb1, u01, u11);
    #undef _S1_G32_M16_1NB
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  const uint _c0 = n0 + lane, _c1 = n0 + 8u + lane;
  const uint _v0_ok = (_c0 < N) ? 1u : 0u;
  const uint _v1_ok = (_c1 < N) ? 1u : 0u;
  const uint _p0_ok = (_c0 < N_pad) ? 1u : 0u;
  const uint _p1_ok = (_c1 < N_pad) ? 1u : 0u;
  #define _S1_ST_M16(R, A0, A1) \
    do { \
      if (_p0_ok) Mid_slm[(R)][_c0] = (half)(_v0_ok ? (A0) : 0.0f); \
      if (_p1_ok) Mid_slm[(R)][_c1] = (half)(_v1_ok ? (A1) : 0.0f); \
    } while (0)
  {
    const float8 _as0 = m16_load_sc8_idx(X_scale, sorted_token_ids, m0, 0u, m_cnt);
    const float8 _g0 = g00 * _as0, _g1 = g01 * _as0;
    const float8 _s00 = (_g0 / ((float8)(1.0f) + exp(-_g0))) * (u00 * _as0);
    const float8 _s01 = (_g1 / ((float8)(1.0f) + exp(-_g1))) * (u01 * _as0);
    _S1_ST_M16(0u, _s00.s0, _s01.s0); _S1_ST_M16(1u, _s00.s1, _s01.s1);
    _S1_ST_M16(2u, _s00.s2, _s01.s2); _S1_ST_M16(3u, _s00.s3, _s01.s3);
    _S1_ST_M16(4u, _s00.s4, _s01.s4); _S1_ST_M16(5u, _s00.s5, _s01.s5);
    _S1_ST_M16(6u, _s00.s6, _s01.s6); _S1_ST_M16(7u, _s00.s7, _s01.s7);
  }
  if (m_cnt > 8u) {
    const float8 _as1 = m16_load_sc8_idx(X_scale, sorted_token_ids, m0, 8u, m_cnt);
    const float8 _g0 = g10 * _as1, _g1 = g11 * _as1;
    const float8 _s10 = (_g0 / ((float8)(1.0f) + exp(-_g0))) * (u10 * _as1);
    const float8 _s11 = (_g1 / ((float8)(1.0f) + exp(-_g1))) * (u11 * _as1);
    _S1_ST_M16( 8u, _s10.s0, _s11.s0); _S1_ST_M16( 9u, _s10.s1, _s11.s1);
    _S1_ST_M16(10u, _s10.s2, _s11.s2); _S1_ST_M16(11u, _s10.s3, _s11.s3);
    _S1_ST_M16(12u, _s10.s4, _s11.s4); _S1_ST_M16(13u, _s10.s5, _s11.s5);
    _S1_ST_M16(14u, _s10.s6, _s11.s6); _S1_ST_M16(15u, _s10.s7, _s11.s7);
  }
  #undef _S1_ST_M16
  barrier(CLK_LOCAL_MEM_FENCE);

  if (l_row < m_cnt) {
    const uint n_pad4 = N_pad >> 2;
    const uint mid_num_kg = N_pad / dn_gs;
    __global uint* _dst = Mid_i8 + (ulong)(m0 + l_row) * (ulong)n_pad4;
    if (dn_gs == 32u) {
      for (uint _kg = l_half; _kg < mid_num_kg; _kg += 2u) {
        const uint _b = (_kg << 5) + (lane << 2);
        float4 _fv = (float4)((float)Mid_slm[l_row][_b + 0u], (float)Mid_slm[l_row][_b + 1u],
                              (float)Mid_slm[l_row][_b + 2u], (float)Mid_slm[l_row][_b + 3u]);
        if (dn_fwht32 != 0u) _fv = fwht32_sg8(_fv, lane);
        const float4 _av = fabs(_fv);
        const float _gmax = sub_group_reduce_max(fmax(fmax(_av.x, _av.y), fmax(_av.z, _av.w)));
        const float _gsum = sub_group_reduce_add(_fv.x + _fv.y + _fv.z + _fv.w);
        if (lane == 0u) {
          const ulong _gi = (ulong)(m0 + l_row) * (ulong)mid_num_kg + _kg;
          Mid_scale_grp[_gi] = (_gmax > 0.0f) ? (_gmax * (1.0f / 127.0f)) : 0.0f;
          Mid_sum_grp[_gi] = _gsum;
        }
        const float _inv = (_gmax > 0.0f) ? (127.0f / _gmax) : 0.0f;
        _dst[_kg * 8u + lane] = as_uint(convert_char4_sat_rte(_fv * _inv));
      }
    } else {
      for (uint _kg = l_half; _kg < mid_num_kg; _kg += 2u) {
        const uint _kb0 = _kg << 2;
        float _lm = 0.0f, _ls = 0.0f;
        for (uint _s = 0u; _s < 4u; ++_s) {
          const uint _b = ((_kb0 + _s) << 5) + (lane << 2);
          float4 _fv = (float4)((float)Mid_slm[l_row][_b + 0u], (float)Mid_slm[l_row][_b + 1u],
                                (float)Mid_slm[l_row][_b + 2u], (float)Mid_slm[l_row][_b + 3u]);
          if (dn_fwht32 != 0u) _fv = fwht32_sg8(_fv, lane);
          const float4 _av = fabs(_fv);
          _lm = fmax(_lm, fmax(fmax(_av.x, _av.y), fmax(_av.z, _av.w)));
          _ls += _fv.x + _fv.y + _fv.z + _fv.w;
        }
        const float _gmax = sub_group_reduce_max(_lm);
        const float _gsum = sub_group_reduce_add(_ls);
        if (lane == 0u) {
          const ulong _gi = (ulong)(m0 + l_row) * (ulong)mid_num_kg + _kg;
          Mid_scale_grp[_gi] = (_gmax > 0.0f) ? (_gmax * (1.0f / 127.0f)) : 0.0f;
          Mid_sum_grp[_gi] = _gsum;
        }
        const float _inv = (_gmax > 0.0f) ? (127.0f / _gmax) : 0.0f;
        for (uint _s = 0u; _s < 4u; ++_s) {
          const uint _b = ((_kb0 + _s) << 5) + (lane << 2);
          float4 _fv = (float4)((float)Mid_slm[l_row][_b + 0u], (float)Mid_slm[l_row][_b + 1u],
                                (float)Mid_slm[l_row][_b + 2u], (float)Mid_slm[l_row][_b + 3u]);
          if (dn_fwht32 != 0u) _fv = fwht32_sg8(_fv, lane);
          _dst[(_kb0 + _s) * 8u + lane] = as_uint(convert_char4_sat_rte(_fv * _inv));
        }
      }
    }
  }
}

// --- 6E2. Symmetric W4_XE g32 Gate+Up -> Per-Group Mid_i8 (BM=32, 64-SG, 24 KiB SLM) ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void moe_gu_w4_sym_g32_fused_i8_grp_m32(__global const uchar* __restrict__ W_gate_exps,
                                                 __global const uchar* __restrict__ W_up_exps,
                                                 ulong gate_stride, ulong up_stride,
                                                 __global const uint* __restrict__ X_i8,
                                                 __global const float* __restrict__ X_scale,
                                                 __global const uint* __restrict__ sorted_token_ids,
                                                 __global uint* __restrict__ Mid_i8,
                                                 __global float* __restrict__ Mid_scale_grp,
                                                 __global float* __restrict__ Mid_sum_grp,
                                                 __global const uint4* __restrict__ tile_desc,
                                                 __global const uint* __restrict__ tile_count_dev,
                                                 uint N, uint N_pad, uint K_pad,
                                                 uint dn_gs, uint dn_fwht32) {
  const uint slot = get_group_id(0);
  if (slot >= tile_count_dev[0]) return;
  __local uint As[8][4][64];      // 8 KiB
  __local half Mid_slm[16][512];  // 16 KiB (total 24 KiB SLM, ZERO Row_max, ZERO private_size!)
  const uint4 td = tile_desc[slot];
  const uint eid = td.x, m0 = td.y, m_cnt = td.z;
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint n0 = sg * 8u;
  const uint K4 = K_pad >> 2, K32 = K_pad >> 5;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb = min(sg, nb_cnt - 1u);
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;
  __global const uchar* Wgb = W_gate_exps + (ulong)eid * gate_stride;
  __global const uchar* Wub = W_up_exps + (ulong)eid * up_stride;
  __global const uint* Wgp = (__global const uint*)Wgb;
  __global const ushort* Wgs = (__global const ushort*)(Wgb + p1_bytes);
  __global const uint* Wup = (__global const uint*)Wub;
  __global const ushort* Wus = (__global const ushort*)(Wub + p1_bytes);

  const uint l_row = sg & 31u;
  const uint l_half = sg >> 5;
  const uint tok = (l_row < m_cnt) ? sorted_token_ids[m0 + l_row] : 0u;
  const uint r_hi = l_row >> 3, r_lo = (l_row & 7u) * 8u + lane;

  float8 g0 = (float8)(0.0f), g1 = (float8)(0.0f), g2 = (float8)(0.0f), g3 = (float8)(0.0f);
  float8 u0 = (float8)(0.0f), u1 = (float8)(0.0f), u2 = (float8)(0.0f), u3 = (float8)(0.0f);

  for (uint kb0 = 0u; kb0 < K32; kb0 += 8u) {
    const uint k_cnt = min(8u, K32 - kb0);
    const uint k_even = k_cnt & ~1u;
    const uint s_beg = l_half * 4u;
    const uint s_end = min(s_beg + 4u, k_cnt);
    for (uint s = s_beg; s < s_end; ++s) {
      As[s][r_hi][r_lo] = (l_row < m_cnt) ? X_i8[(ulong)tok * (ulong)K4 + (kb0 + s) * 8u + lane] : 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    #define _S1_G32_M32_1NB(WP, WS, C0, C1, C2, C3) \
      do { \
        for (uint _s = 0u; _s < k_even; _s += 2u) { \
          const uint8 _w = intel_sub_group_block_read8((WP) + ((ulong)nb * (ulong)K32 + kb0 + _s) * 32ul); \
          const ushort2 _sc = intel_sub_group_block_read_us2((WS) + ((ulong)nb * (ulong)K32 + kb0 + _s) * 8ul); \
          { \
            const int4 _b0 = as_int4(_w.lo ^ (uint4)(0x88888888u)); \
            const float _f0 = u16_to_f32(_sc.x); \
            (C0) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][0][0])), _b0, (int8)(0))), _f0, (C0)); \
            if (m_cnt >  8u) (C1) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][1][0])), _b0, (int8)(0))), _f0, (C1)); \
            if (m_cnt > 16u) (C2) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][2][0])), _b0, (int8)(0))), _f0, (C2)); \
            if (m_cnt > 24u) (C3) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][3][0])), _b0, (int8)(0))), _f0, (C3)); \
          } \
          { \
            const int4 _b1 = as_int4(_w.hi ^ (uint4)(0x88888888u)); \
            const float _f1 = u16_to_f32(_sc.y); \
            (C0) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s + 1u][0][0])), _b1, (int8)(0))), _f1, (C0)); \
            if (m_cnt >  8u) (C1) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s + 1u][1][0])), _b1, (int8)(0))), _f1, (C1)); \
            if (m_cnt > 16u) (C2) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s + 1u][2][0])), _b1, (int8)(0))), _f1, (C2)); \
            if (m_cnt > 24u) (C3) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s + 1u][3][0])), _b1, (int8)(0))), _f1, (C3)); \
          } \
        } \
        if (k_cnt > k_even) { \
          const uint _s = k_even; \
          const int4 _b = as_int4(intel_sub_group_block_read4((WP) + ((ulong)nb * (ulong)K32 + kb0 + _s) * 32ul) ^ (uint4)(0x88888888u)); \
          const float _f = u16_to_f32((WS)[soa_sg8_idx(nb, kb0 + _s, K32, lane)]); \
          (C0) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][0][0])), _b, (int8)(0))), _f, (C0)); \
          if (m_cnt >  8u) (C1) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][1][0])), _b, (int8)(0))), _f, (C1)); \
          if (m_cnt > 16u) (C2) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][2][0])), _b, (int8)(0))), _f, (C2)); \
          if (m_cnt > 24u) (C3) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][3][0])), _b, (int8)(0))), _f, (C3)); \
        } \
      } while (0)

    _S1_G32_M32_1NB(Wgp, Wgs, g0, g1, g2, g3);
    _S1_G32_M32_1NB(Wup, Wus, u0, u1, u2, u3);
    #undef _S1_G32_M32_1NB
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  const uint _c0 = n0 + lane;
  const uint _v0_ok = (_c0 < N) ? 1u : 0u;
  const uint _p0_ok = (_c0 < N_pad) ? 1u : 0u;
  const uint e_row = sg & 15u;
  const uint e_qtr = sg >> 4;
  const uint n_pad4 = N_pad >> 2;
  const uint mid_num_kg = N_pad / dn_gs;

  #define _S1_M32_QUANT_GRP(SLM_R, ABS_R) \
    do { \
      __global uint* _dst = Mid_i8 + (ulong)(m0 + (ABS_R)) * (ulong)n_pad4; \
      if (dn_gs == 32u) { \
        for (uint _kg = e_qtr; _kg < mid_num_kg; _kg += 4u) { \
          const uint _b = (_kg << 5) + (lane << 2); \
          float4 _fv = (float4)((float)Mid_slm[(SLM_R)][_b + 0u], (float)Mid_slm[(SLM_R)][_b + 1u], \
                                (float)Mid_slm[(SLM_R)][_b + 2u], (float)Mid_slm[(SLM_R)][_b + 3u]); \
          if (dn_fwht32 != 0u) _fv = fwht32_sg8(_fv, lane); \
          const float4 _av = fabs(_fv); \
          const float _gmax = sub_group_reduce_max(fmax(fmax(_av.x, _av.y), fmax(_av.z, _av.w))); \
          const float _gsum = sub_group_reduce_add(_fv.x + _fv.y + _fv.z + _fv.w); \
          if (lane == 0u) { \
            const ulong _gi = (ulong)(m0 + (ABS_R)) * (ulong)mid_num_kg + _kg; \
            Mid_scale_grp[_gi] = (_gmax > 0.0f) ? (_gmax * (1.0f / 127.0f)) : 0.0f; \
            Mid_sum_grp[_gi] = _gsum; \
          } \
          const float _inv = (_gmax > 0.0f) ? (127.0f / _gmax) : 0.0f; \
          _dst[_kg * 8u + lane] = as_uint(convert_char4_sat_rte(_fv * _inv)); \
        } \
      } else { \
        for (uint _kg = e_qtr; _kg < mid_num_kg; _kg += 4u) { \
          const uint _kb0 = _kg << 2; \
          float _lm = 0.0f, _ls = 0.0f; \
          for (uint _s = 0u; _s < 4u; ++_s) { \
            const uint _b = ((_kb0 + _s) << 5) + (lane << 2); \
            float4 _fv = (float4)((float)Mid_slm[(SLM_R)][_b + 0u], (float)Mid_slm[(SLM_R)][_b + 1u], \
                                  (float)Mid_slm[(SLM_R)][_b + 2u], (float)Mid_slm[(SLM_R)][_b + 3u]); \
            if (dn_fwht32 != 0u) _fv = fwht32_sg8(_fv, lane); \
            const float4 _av = fabs(_fv); \
            _lm = fmax(_lm, fmax(fmax(_av.x, _av.y), fmax(_av.z, _av.w))); \
            _ls += _fv.x + _fv.y + _fv.z + _fv.w; \
          } \
          const float _gmax = sub_group_reduce_max(_lm); \
          const float _gsum = sub_group_reduce_add(_ls); \
          if (lane == 0u) { \
            const ulong _gi = (ulong)(m0 + (ABS_R)) * (ulong)mid_num_kg + _kg; \
            Mid_scale_grp[_gi] = (_gmax > 0.0f) ? (_gmax * (1.0f / 127.0f)) : 0.0f; \
            Mid_sum_grp[_gi] = _gsum; \
          } \
          const float _inv = (_gmax > 0.0f) ? (127.0f / _gmax) : 0.0f; \
          for (uint _s = 0u; _s < 4u; ++_s) { \
            const uint _b = ((_kb0 + _s) << 5) + (lane << 2); \
            float4 _fv = (float4)((float)Mid_slm[(SLM_R)][_b + 0u], (float)Mid_slm[(SLM_R)][_b + 1u], \
                                  (float)Mid_slm[(SLM_R)][_b + 2u], (float)Mid_slm[(SLM_R)][_b + 3u]); \
            if (dn_fwht32 != 0u) _fv = fwht32_sg8(_fv, lane); \
            _dst[(_kb0 + _s) * 8u + lane] = as_uint(convert_char4_sat_rte(_fv * _inv)); \
          } \
        } \
      } \
    } while (0)

  // Epilogue Pass 1: rows 0..15 (X_scale loaded ONCE here!)
  {
    const float8 _as0 = m16_load_sc8_idx(X_scale, sorted_token_ids, m0, 0u, m_cnt);
    const float8 _g0 = g0 * _as0;
    const float8 _s0 = (_g0 / ((float8)(1.0f) + exp(-_g0))) * (u0 * _as0);
    _M32_ST_SLM_ROW_NO_MAX(0u, _s0.s0); _M32_ST_SLM_ROW_NO_MAX(1u, _s0.s1);
    _M32_ST_SLM_ROW_NO_MAX(2u, _s0.s2); _M32_ST_SLM_ROW_NO_MAX(3u, _s0.s3);
    _M32_ST_SLM_ROW_NO_MAX(4u, _s0.s4); _M32_ST_SLM_ROW_NO_MAX(5u, _s0.s5);
    _M32_ST_SLM_ROW_NO_MAX(6u, _s0.s6); _M32_ST_SLM_ROW_NO_MAX(7u, _s0.s7);
  }
  if (m_cnt > 8u) {
    const float8 _as1 = m16_load_sc8_idx(X_scale, sorted_token_ids, m0, 8u, m_cnt);
    const float8 _g1 = g1 * _as1;
    const float8 _s1 = (_g1 / ((float8)(1.0f) + exp(-_g1))) * (u1 * _as1);
    _M32_ST_SLM_ROW_NO_MAX( 8u, _s1.s0); _M32_ST_SLM_ROW_NO_MAX( 9u, _s1.s1);
    _M32_ST_SLM_ROW_NO_MAX(10u, _s1.s2); _M32_ST_SLM_ROW_NO_MAX(11u, _s1.s3);
    _M32_ST_SLM_ROW_NO_MAX(12u, _s1.s4); _M32_ST_SLM_ROW_NO_MAX(13u, _s1.s5);
    _M32_ST_SLM_ROW_NO_MAX(14u, _s1.s6); _M32_ST_SLM_ROW_NO_MAX(15u, _s1.s7);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (e_row < m_cnt) {
    _S1_M32_QUANT_GRP(e_row, e_row);
  }

  // Epilogue Pass 2: rows 16..31
  if (m_cnt > 16u) {
    barrier(CLK_LOCAL_MEM_FENCE);
    {
      const float8 _as2 = m16_load_sc8_idx(X_scale, sorted_token_ids, m0, 16u, m_cnt);
      const float8 _g2 = g2 * _as2;
      const float8 _s2 = (_g2 / ((float8)(1.0f) + exp(-_g2))) * (u2 * _as2);
      _M32_ST_SLM_ROW_NO_MAX(0u, _s2.s0); _M32_ST_SLM_ROW_NO_MAX(1u, _s2.s1);
      _M32_ST_SLM_ROW_NO_MAX(2u, _s2.s2); _M32_ST_SLM_ROW_NO_MAX(3u, _s2.s3);
      _M32_ST_SLM_ROW_NO_MAX(4u, _s2.s4); _M32_ST_SLM_ROW_NO_MAX(5u, _s2.s5);
      _M32_ST_SLM_ROW_NO_MAX(6u, _s2.s6); _M32_ST_SLM_ROW_NO_MAX(7u, _s2.s7);
    }
    if (m_cnt > 24u) {
      const float8 _as3 = m16_load_sc8_idx(X_scale, sorted_token_ids, m0, 24u, m_cnt);
      const float8 _g3 = g3 * _as3;
      const float8 _s3 = (_g3 / ((float8)(1.0f) + exp(-_g3))) * (u3 * _as3);
      _M32_ST_SLM_ROW_NO_MAX( 8u, _s3.s0); _M32_ST_SLM_ROW_NO_MAX( 9u, _s3.s1);
      _M32_ST_SLM_ROW_NO_MAX(10u, _s3.s2); _M32_ST_SLM_ROW_NO_MAX(11u, _s3.s3);
      _M32_ST_SLM_ROW_NO_MAX(12u, _s3.s4); _M32_ST_SLM_ROW_NO_MAX(13u, _s3.s5);
      _M32_ST_SLM_ROW_NO_MAX(14u, _s3.s6); _M32_ST_SLM_ROW_NO_MAX(15u, _s3.s7);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint e_row_abs = 16u + e_row;
    if (e_row_abs < m_cnt) {
      _S1_M32_QUANT_GRP(e_row, e_row_abs);
    }
  }
  #undef _S1_M32_QUANT_GRP
}

// --- 6E3. Symmetric W4_XE g128 Gate+Up -> Per-Group Mid_i8 (BM=16, 32-SG, 24 KiB SLM) ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void moe_gu_w4_sym_g128_fused_i8_grp_m16(__global const uchar* __restrict__ W_gate_exps,
                                                  __global const uchar* __restrict__ W_up_exps,
                                                  ulong gate_stride, ulong up_stride,
                                                  __global const uint* __restrict__ X_i8,
                                                  __global const float* __restrict__ X_scale,
                                                  __global const uint* __restrict__ sorted_token_ids,
                                                  __global uint* __restrict__ Mid_i8,
                                                  __global float* __restrict__ Mid_scale_grp,
                                                  __global float* __restrict__ Mid_sum_grp,
                                                  __global const uint4* __restrict__ tile_desc,
                                                  __global const uint* __restrict__ tile_count_dev,
                                                  uint N, uint N_pad, uint K_pad,
                                                  uint dn_gs, uint dn_fwht32) {
  const uint slot = get_group_id(0);
  if (slot >= tile_count_dev[0]) return;
  __local uint As[16][2][64];     // 8 KiB
  __local half Mid_slm[16][512];  // 16 KiB
  const uint4 td = tile_desc[slot];
  const uint eid = td.x, m0 = td.y, m_cnt = td.z;
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint n0 = sg * 16u;
  const uint K4 = K_pad >> 2, K32 = K_pad >> 5, num_kg = K_pad >> 7;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt - 1u);
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt - 1u);
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;
  __global const uchar* Wgb = W_gate_exps + (ulong)eid * gate_stride;
  __global const uchar* Wub = W_up_exps + (ulong)eid * up_stride;
  __global const uint* Wgp = (__global const uint*)Wgb;
  __global const ushort* Wgs = (__global const ushort*)(Wgb + p1_bytes);
  __global const uint* Wup = (__global const uint*)Wub;
  __global const ushort* Wus = (__global const ushort*)(Wub + p1_bytes);

  const uint l_row = sg & 15u;
  const uint l_half = sg >> 4;
  const uint tok = (l_row < m_cnt) ? sorted_token_ids[m0 + l_row] : 0u;
  const uint r_hi = l_row >> 3, r_lo = (l_row & 7u) * 8u + lane;

  float8 g00 = (float8)(0.0f), g01 = (float8)(0.0f), g10 = (float8)(0.0f), g11 = (float8)(0.0f);
  float8 u00 = (float8)(0.0f), u01 = (float8)(0.0f), u10 = (float8)(0.0f), u11 = (float8)(0.0f);

  for (uint kg0 = 0u; kg0 < num_kg; kg0 += 4u) {
    const uint kg_cnt = min(4u, num_kg - kg0);
    const uint kb0 = kg0 * 4u;
    const uint s_beg = l_half * 8u;
    const uint s_end = min(s_beg + 8u, kg_cnt * 4u);
    for (uint s = s_beg; s < s_end; ++s) {
      As[s][r_hi][r_lo] = (l_row < m_cnt) ? X_i8[(ulong)tok * (ulong)K4 + (kb0 + s) * 8u + lane] : 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    #define _S1_G128_M16_1NB(WP, WS, NB, C0, C1) \
      for (uint _g = 0u; _g < kg_cnt; ++_g) { \
        const uint _s0 = _g * 4u; \
        int8 _i0 = (int8)(0), _i1 = (int8)(0); \
        { \
          const uint8 _w = intel_sub_group_block_read8((WP) + ((ulong)(NB) * (ulong)K32 + kb0 + _s0) * 32ul); \
          const int4 _b0 = as_int4(_w.lo ^ (uint4)(0x88888888u)); \
          _i0 = intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s0 + 0u][0][0])), _b0, _i0); \
          if (m_cnt > 8u) _i1 = intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s0 + 0u][1][0])), _b0, _i1); \
          const int4 _b1 = as_int4(_w.hi ^ (uint4)(0x88888888u)); \
          _i0 = intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s0 + 1u][0][0])), _b1, _i0); \
          if (m_cnt > 8u) _i1 = intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s0 + 1u][1][0])), _b1, _i1); \
        } \
        { \
          const uint8 _w = intel_sub_group_block_read8((WP) + ((ulong)(NB) * (ulong)K32 + kb0 + _s0 + 2u) * 32ul); \
          const int4 _b2 = as_int4(_w.lo ^ (uint4)(0x88888888u)); \
          _i0 = intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s0 + 2u][0][0])), _b2, _i0); \
          if (m_cnt > 8u) _i1 = intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s0 + 2u][1][0])), _b2, _i1); \
          const int4 _b3 = as_int4(_w.hi ^ (uint4)(0x88888888u)); \
          _i0 = intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s0 + 3u][0][0])), _b3, _i0); \
          if (m_cnt > 8u) _i1 = intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s0 + 3u][1][0])), _b3, _i1); \
        } \
        const float _f = u16_to_f32((WS)[soa_sg8_idx((NB), kg0 + _g, num_kg, lane)]); \
        (C0) = fma(convert_float8(_i0), _f, (C0)); \
        if (m_cnt > 8u) (C1) = fma(convert_float8(_i1), _f, (C1)); \
      }

    _S1_G128_M16_1NB(Wgp, Wgs, nb0, g00, g10);
    _S1_G128_M16_1NB(Wgp, Wgs, nb1, g01, g11);
    _S1_G128_M16_1NB(Wup, Wus, nb0, u00, u10);
    _S1_G128_M16_1NB(Wup, Wus, nb1, u01, u11);
    #undef _S1_G128_M16_1NB
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  const uint _c0 = n0 + lane, _c1 = n0 + 8u + lane;
  const uint _v0_ok = (_c0 < N) ? 1u : 0u;
  const uint _v1_ok = (_c1 < N) ? 1u : 0u;
  const uint _p0_ok = (_c0 < N_pad) ? 1u : 0u;
  const uint _p1_ok = (_c1 < N_pad) ? 1u : 0u;
  #define _S1_ST_G128_M16(R, A0, A1) \
    do { \
      if (_p0_ok) Mid_slm[(R)][_c0] = (half)(_v0_ok ? (A0) : 0.0f); \
      if (_p1_ok) Mid_slm[(R)][_c1] = (half)(_v1_ok ? (A1) : 0.0f); \
    } while (0)
  {
    const float8 _as0 = m16_load_sc8_idx(X_scale, sorted_token_ids, m0, 0u, m_cnt);
    const float8 _g0 = g00 * _as0, _g1 = g01 * _as0;
    const float8 _s00 = (_g0 / ((float8)(1.0f) + exp(-_g0))) * (u00 * _as0);
    const float8 _s01 = (_g1 / ((float8)(1.0f) + exp(-_g1))) * (u01 * _as0);
    _S1_ST_G128_M16(0u, _s00.s0, _s01.s0); _S1_ST_G128_M16(1u, _s00.s1, _s01.s1);
    _S1_ST_G128_M16(2u, _s00.s2, _s01.s2); _S1_ST_G128_M16(3u, _s00.s3, _s01.s3);
    _S1_ST_G128_M16(4u, _s00.s4, _s01.s4); _S1_ST_G128_M16(5u, _s00.s5, _s01.s5);
    _S1_ST_G128_M16(6u, _s00.s6, _s01.s6); _S1_ST_G128_M16(7u, _s00.s7, _s01.s7);
  }
  if (m_cnt > 8u) {
    const float8 _as1 = m16_load_sc8_idx(X_scale, sorted_token_ids, m0, 8u, m_cnt);
    const float8 _g0 = g10 * _as1, _g1 = g11 * _as1;
    const float8 _s10 = (_g0 / ((float8)(1.0f) + exp(-_g0))) * (u10 * _as1);
    const float8 _s11 = (_g1 / ((float8)(1.0f) + exp(-_g1))) * (u11 * _as1);
    _S1_ST_G128_M16( 8u, _s10.s0, _s11.s0); _S1_ST_G128_M16( 9u, _s10.s1, _s11.s1);
    _S1_ST_G128_M16(10u, _s10.s2, _s11.s2); _S1_ST_G128_M16(11u, _s10.s3, _s11.s3);
    _S1_ST_G128_M16(12u, _s10.s4, _s11.s4); _S1_ST_G128_M16(13u, _s10.s5, _s11.s5);
    _S1_ST_G128_M16(14u, _s10.s6, _s11.s6); _S1_ST_G128_M16(15u, _s10.s7, _s11.s7);
  }
  #undef _S1_ST_G128_M16
  barrier(CLK_LOCAL_MEM_FENCE);

  if (l_row < m_cnt) {
    const uint n_pad4 = N_pad >> 2;
    const uint mid_num_kg = N_pad / dn_gs;
    __global uint* _dst = Mid_i8 + (ulong)(m0 + l_row) * (ulong)n_pad4;
    if (dn_gs == 32u) {
      for (uint _kg = l_half; _kg < mid_num_kg; _kg += 2u) {
        const uint _b = (_kg << 5) + (lane << 2);
        float4 _fv = (float4)((float)Mid_slm[l_row][_b + 0u], (float)Mid_slm[l_row][_b + 1u],
                              (float)Mid_slm[l_row][_b + 2u], (float)Mid_slm[l_row][_b + 3u]);
        if (dn_fwht32 != 0u) _fv = fwht32_sg8(_fv, lane);
        const float4 _av = fabs(_fv);
        const float _gmax = sub_group_reduce_max(fmax(fmax(_av.x, _av.y), fmax(_av.z, _av.w)));
        const float _gsum = sub_group_reduce_add(_fv.x + _fv.y + _fv.z + _fv.w);
        if (lane == 0u) {
          const ulong _gi = (ulong)(m0 + l_row) * (ulong)mid_num_kg + _kg;
          Mid_scale_grp[_gi] = (_gmax > 0.0f) ? (_gmax * (1.0f / 127.0f)) : 0.0f;
          Mid_sum_grp[_gi] = _gsum;
        }
        const float _inv = (_gmax > 0.0f) ? (127.0f / _gmax) : 0.0f;
        _dst[_kg * 8u + lane] = as_uint(convert_char4_sat_rte(_fv * _inv));
      }
    } else {
      for (uint _kg = l_half; _kg < mid_num_kg; _kg += 2u) {
        const uint _kb0 = _kg << 2;
        float _lm = 0.0f, _ls = 0.0f;
        for (uint _s = 0u; _s < 4u; ++_s) {
          const uint _b = ((_kb0 + _s) << 5) + (lane << 2);
          float4 _fv = (float4)((float)Mid_slm[l_row][_b + 0u], (float)Mid_slm[l_row][_b + 1u],
                                (float)Mid_slm[l_row][_b + 2u], (float)Mid_slm[l_row][_b + 3u]);
          if (dn_fwht32 != 0u) _fv = fwht32_sg8(_fv, lane);
          const float4 _av = fabs(_fv);
          _lm = fmax(_lm, fmax(fmax(_av.x, _av.y), fmax(_av.z, _av.w)));
          _ls += _fv.x + _fv.y + _fv.z + _fv.w;
        }
        const float _gmax = sub_group_reduce_max(_lm);
        const float _gsum = sub_group_reduce_add(_ls);
        if (lane == 0u) {
          const ulong _gi = (ulong)(m0 + l_row) * (ulong)mid_num_kg + _kg;
          Mid_scale_grp[_gi] = (_gmax > 0.0f) ? (_gmax * (1.0f / 127.0f)) : 0.0f;
          Mid_sum_grp[_gi] = _gsum;
        }
        const float _inv = (_gmax > 0.0f) ? (127.0f / _gmax) : 0.0f;
        for (uint _s = 0u; _s < 4u; ++_s) {
          const uint _b = ((_kb0 + _s) << 5) + (lane << 2);
          float4 _fv = (float4)((float)Mid_slm[l_row][_b + 0u], (float)Mid_slm[l_row][_b + 1u],
                                (float)Mid_slm[l_row][_b + 2u], (float)Mid_slm[l_row][_b + 3u]);
          if (dn_fwht32 != 0u) _fv = fwht32_sg8(_fv, lane);
          _dst[(_kb0 + _s) * 8u + lane] = as_uint(convert_char4_sat_rte(_fv * _inv));
        }
      }
    }
  }
}

// --- 6E4. Symmetric W4_XE g128 Gate+Up -> Per-Group Mid_i8 (BM=32, 64-SG, 24 KiB SLM) ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void moe_gu_w4_sym_g128_fused_i8_grp_m32(__global const uchar* __restrict__ W_gate_exps,
                                                  __global const uchar* __restrict__ W_up_exps,
                                                  ulong gate_stride, ulong up_stride,
                                                  __global const uint* __restrict__ X_i8,
                                                  __global const float* __restrict__ X_scale,
                                                  __global const uint* __restrict__ sorted_token_ids,
                                                  __global uint* __restrict__ Mid_i8,
                                                  __global float* __restrict__ Mid_scale_grp,
                                                  __global float* __restrict__ Mid_sum_grp,
                                                  __global const uint4* __restrict__ tile_desc,
                                                  __global const uint* __restrict__ tile_count_dev,
                                                  uint N, uint N_pad, uint K_pad,
                                                  uint dn_gs, uint dn_fwht32) {
  const uint slot = get_group_id(0);
  if (slot >= tile_count_dev[0]) return;
  __local uint As[8][4][64];      // 8 KiB
  __local half Mid_slm[16][512];  // 16 KiB
  const uint4 td = tile_desc[slot];
  const uint eid = td.x, m0 = td.y, m_cnt = td.z;
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint n0 = sg * 8u;
  const uint K4 = K_pad >> 2, K32 = K_pad >> 5;
  const uint num_kg = K32 >> 2;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb = min(sg, nb_cnt - 1u);
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;
  __global const uchar* Wgb = W_gate_exps + (ulong)eid * gate_stride;
  __global const uchar* Wub = W_up_exps + (ulong)eid * up_stride;
  __global const uint* Wgp = (__global const uint*)Wgb;
  __global const ushort* Wgs = (__global const ushort*)(Wgb + p1_bytes);
  __global const uint* Wup = (__global const uint*)Wub;
  __global const ushort* Wus = (__global const ushort*)(Wub + p1_bytes);

  const uint l_row = sg & 31u;
  const uint l_half = sg >> 5;
  const uint tok = (l_row < m_cnt) ? sorted_token_ids[m0 + l_row] : 0u;
  const uint r_hi = l_row >> 3, r_lo = (l_row & 7u) * 8u + lane;

  float8 g0 = (float8)(0.0f), g1 = (float8)(0.0f), g2 = (float8)(0.0f), g3 = (float8)(0.0f);
  float8 u0 = (float8)(0.0f), u1 = (float8)(0.0f), u2 = (float8)(0.0f), u3 = (float8)(0.0f);

  for (uint kb0 = 0u; kb0 < K32; kb0 += 8u) {
    const uint k_cnt = min(8u, K32 - kb0);
    const uint s_beg = l_half * 4u;
    const uint s_end = min(s_beg + 4u, k_cnt);
    for (uint s = s_beg; s < s_end; ++s) {
      As[s][r_hi][r_lo] = (l_row < m_cnt) ? X_i8[(ulong)tok * (ulong)K4 + (kb0 + s) * 8u + lane] : 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    #define _S1_G128_M32_1NB(WP, WS, C0, C1, C2, C3) \
      do { \
        for (uint _g = 0u; _g < k_cnt; _g += 4u) { \
          const uint _kg = (kb0 + _g) >> 2; \
          const float _sc = u16_to_f32((WS)[soa_sg8_idx(nb, _kg, num_kg, lane)]); \
          for (uint _p = 0u; _p < 4u && (_g + _p) < k_cnt; _p += 2u) { \
            const uint _s = _g + _p; \
            const uint8 _w = intel_sub_group_block_read8((WP) + ((ulong)nb * (ulong)K32 + kb0 + _s) * 32ul); \
            { \
              const int4 _b0 = as_int4(_w.lo ^ (uint4)(0x88888888u)); \
              (C0) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][0][0])), _b0, (int8)(0))), _sc, (C0)); \
              if (m_cnt >  8u) (C1) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][1][0])), _b0, (int8)(0))), _sc, (C1)); \
              if (m_cnt > 16u) (C2) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][2][0])), _b0, (int8)(0))), _sc, (C2)); \
              if (m_cnt > 24u) (C3) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][3][0])), _b0, (int8)(0))), _sc, (C3)); \
            } \
            if (_s + 1u < k_cnt) { \
              const int4 _b1 = as_int4(_w.hi ^ (uint4)(0x88888888u)); \
              (C0) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s + 1u][0][0])), _b1, (int8)(0))), _sc, (C0)); \
              if (m_cnt >  8u) (C1) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s + 1u][1][0])), _b1, (int8)(0))), _sc, (C1)); \
              if (m_cnt > 16u) (C2) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s + 1u][2][0])), _b1, (int8)(0))), _sc, (C2)); \
              if (m_cnt > 24u) (C3) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s + 1u][3][0])), _b1, (int8)(0))), _sc, (C3)); \
            } \
          } \
        } \
      } while (0)

    _S1_G128_M32_1NB(Wgp, Wgs, g0, g1, g2, g3);
    _S1_G128_M32_1NB(Wup, Wus, u0, u1, u2, u3);
    #undef _S1_G128_M32_1NB
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  const uint _c0 = n0 + lane;
  const uint _v0_ok = (_c0 < N) ? 1u : 0u;
  const uint _p0_ok = (_c0 < N_pad) ? 1u : 0u;
  const uint e_row = sg & 15u;
  const uint e_qtr = sg >> 4;
  const uint n_pad4 = N_pad >> 2;
  const uint mid_num_kg = N_pad / dn_gs;

  #define _S1_G128_M32_QUANT(SLM_R, ABS_R) \
    do { \
      __global uint* _dst = Mid_i8 + (ulong)(m0 + (ABS_R)) * (ulong)n_pad4; \
      if (dn_gs == 32u) { \
        for (uint _kg = e_qtr; _kg < mid_num_kg; _kg += 4u) { \
          const uint _b = (_kg << 5) + (lane << 2); \
          float4 _fv = (float4)((float)Mid_slm[(SLM_R)][_b + 0u], (float)Mid_slm[(SLM_R)][_b + 1u], \
                                (float)Mid_slm[(SLM_R)][_b + 2u], (float)Mid_slm[(SLM_R)][_b + 3u]); \
          if (dn_fwht32 != 0u) _fv = fwht32_sg8(_fv, lane); \
          const float4 _av = fabs(_fv); \
          const float _gmax = sub_group_reduce_max(fmax(fmax(_av.x, _av.y), fmax(_av.z, _av.w))); \
          const float _gsum = sub_group_reduce_add(_fv.x + _fv.y + _fv.z + _fv.w); \
          if (lane == 0u) { \
            const ulong _gi = (ulong)(m0 + (ABS_R)) * (ulong)mid_num_kg + _kg; \
            Mid_scale_grp[_gi] = (_gmax > 0.0f) ? (_gmax * (1.0f / 127.0f)) : 0.0f; \
            Mid_sum_grp[_gi] = _gsum; \
          } \
          const float _inv = (_gmax > 0.0f) ? (127.0f / _gmax) : 0.0f; \
          _dst[_kg * 8u + lane] = as_uint(convert_char4_sat_rte(_fv * _inv)); \
        } \
      } else { \
        for (uint _kg = e_qtr; _kg < mid_num_kg; _kg += 4u) { \
          const uint _kb0 = _kg << 2; \
          float _lm = 0.0f, _ls = 0.0f; \
          for (uint _s = 0u; _s < 4u; ++_s) { \
            const uint _b = ((_kb0 + _s) << 5) + (lane << 2); \
            float4 _fv = (float4)((float)Mid_slm[(SLM_R)][_b + 0u], (float)Mid_slm[(SLM_R)][_b + 1u], \
                                  (float)Mid_slm[(SLM_R)][_b + 2u], (float)Mid_slm[(SLM_R)][_b + 3u]); \
            if (dn_fwht32 != 0u) _fv = fwht32_sg8(_fv, lane); \
            const float4 _av = fabs(_fv); \
            _lm = fmax(_lm, fmax(fmax(_av.x, _av.y), fmax(_av.z, _av.w))); \
            _ls += _fv.x + _fv.y + _fv.z + _fv.w; \
          } \
          const float _gmax = sub_group_reduce_max(_lm); \
          const float _gsum = sub_group_reduce_add(_ls); \
          if (lane == 0u) { \
            const ulong _gi = (ulong)(m0 + (ABS_R)) * (ulong)mid_num_kg + _kg; \
            Mid_scale_grp[_gi] = (_gmax > 0.0f) ? (_gmax * (1.0f / 127.0f)) : 0.0f; \
            Mid_sum_grp[_gi] = _gsum; \
          } \
          const float _inv = (_gmax > 0.0f) ? (127.0f / _gmax) : 0.0f; \
          for (uint _s = 0u; _s < 4u; ++_s) { \
            const uint _b = ((_kb0 + _s) << 5) + (lane << 2); \
            float4 _fv = (float4)((float)Mid_slm[(SLM_R)][_b + 0u], (float)Mid_slm[(SLM_R)][_b + 1u], \
                                  (float)Mid_slm[(SLM_R)][_b + 2u], (float)Mid_slm[(SLM_R)][_b + 3u]); \
            if (dn_fwht32 != 0u) _fv = fwht32_sg8(_fv, lane); \
            _dst[(_kb0 + _s) * 8u + lane] = as_uint(convert_char4_sat_rte(_fv * _inv)); \
          } \
        } \
      } \
    } while (0)

  // Epilogue Pass 1: rows 0..15
  {
    const float8 _as0 = m16_load_sc8_idx(X_scale, sorted_token_ids, m0, 0u, m_cnt);
    const float8 _g0 = g0 * _as0;
    const float8 _s0 = (_g0 / ((float8)(1.0f) + exp(-_g0))) * (u0 * _as0);
    _M32_ST_SLM_ROW_NO_MAX(0u, _s0.s0); _M32_ST_SLM_ROW_NO_MAX(1u, _s0.s1);
    _M32_ST_SLM_ROW_NO_MAX(2u, _s0.s2); _M32_ST_SLM_ROW_NO_MAX(3u, _s0.s3);
    _M32_ST_SLM_ROW_NO_MAX(4u, _s0.s4); _M32_ST_SLM_ROW_NO_MAX(5u, _s0.s5);
    _M32_ST_SLM_ROW_NO_MAX(6u, _s0.s6); _M32_ST_SLM_ROW_NO_MAX(7u, _s0.s7);
  }
  if (m_cnt > 8u) {
    const float8 _as1 = m16_load_sc8_idx(X_scale, sorted_token_ids, m0, 8u, m_cnt);
    const float8 _g1 = g1 * _as1;
    const float8 _s1 = (_g1 / ((float8)(1.0f) + exp(-_g1))) * (u1 * _as1);
    _M32_ST_SLM_ROW_NO_MAX( 8u, _s1.s0); _M32_ST_SLM_ROW_NO_MAX( 9u, _s1.s1);
    _M32_ST_SLM_ROW_NO_MAX(10u, _s1.s2); _M32_ST_SLM_ROW_NO_MAX(11u, _s1.s3);
    _M32_ST_SLM_ROW_NO_MAX(12u, _s1.s4); _M32_ST_SLM_ROW_NO_MAX(13u, _s1.s5);
    _M32_ST_SLM_ROW_NO_MAX(14u, _s1.s6); _M32_ST_SLM_ROW_NO_MAX(15u, _s1.s7);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (e_row < m_cnt) {
    _S1_G128_M32_QUANT(e_row, e_row);
  }

  // Epilogue Pass 2: rows 16..31
  if (m_cnt > 16u) {
    barrier(CLK_LOCAL_MEM_FENCE);
    {
      const float8 _as2 = m16_load_sc8_idx(X_scale, sorted_token_ids, m0, 16u, m_cnt);
      const float8 _g2 = g2 * _as2;
      const float8 _s2 = (_g2 / ((float8)(1.0f) + exp(-_g2))) * (u2 * _as2);
      _M32_ST_SLM_ROW_NO_MAX(0u, _s2.s0); _M32_ST_SLM_ROW_NO_MAX(1u, _s2.s1);
      _M32_ST_SLM_ROW_NO_MAX(2u, _s2.s2); _M32_ST_SLM_ROW_NO_MAX(3u, _s2.s3);
      _M32_ST_SLM_ROW_NO_MAX(4u, _s2.s4); _M32_ST_SLM_ROW_NO_MAX(5u, _s2.s5);
      _M32_ST_SLM_ROW_NO_MAX(6u, _s2.s6); _M32_ST_SLM_ROW_NO_MAX(7u, _s2.s7);
    }
    if (m_cnt > 24u) {
      const float8 _as3 = m16_load_sc8_idx(X_scale, sorted_token_ids, m0, 24u, m_cnt);
      const float8 _g3 = g3 * _as3;
      const float8 _s3 = (_g3 / ((float8)(1.0f) + exp(-_g3))) * (u3 * _as3);
      _M32_ST_SLM_ROW_NO_MAX( 8u, _s3.s0); _M32_ST_SLM_ROW_NO_MAX( 9u, _s3.s1);
      _M32_ST_SLM_ROW_NO_MAX(10u, _s3.s2); _M32_ST_SLM_ROW_NO_MAX(11u, _s3.s3);
      _M32_ST_SLM_ROW_NO_MAX(12u, _s3.s4); _M32_ST_SLM_ROW_NO_MAX(13u, _s3.s5);
      _M32_ST_SLM_ROW_NO_MAX(14u, _s3.s6); _M32_ST_SLM_ROW_NO_MAX(15u, _s3.s7);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint e_row_abs = 16u + e_row;
    if (e_row_abs < m_cnt) {
      _S1_G128_M32_QUANT(e_row, e_row_abs);
    }
  }
  #undef _S1_G128_M32_QUANT
}

#undef _M32_ST_SLM_ROW_NO_MAX

// --- 6D1. W4_XE (g32/g128, sym & asymmetric AutoRound has_zp=1) per-group INT8 Down
//          (16 SGs, BN=512, BM=16, 10 KiB SLM: SLM-staged Mid_scale_grp/Mid_sum_grp +
//           software-pipelined block_read8 + block_read_us2 -> Out_f32, 0 spills, 0 private_size!) ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void moe_dn_w4_zp_i8_m16(__global const uchar* __restrict__ W_down_exps,
                                  ulong down_stride,
                                  __global const uint* __restrict__ Mid_i8,
                                  __global const float* __restrict__ Mid_scale_grp,
                                  __global const float* __restrict__ Mid_sum_grp,
                                  __global float* __restrict__ Out_f32,
                                  __global const uint4* __restrict__ tile_desc,
                                  __global const uint* __restrict__ tile_count_dev,
                                  uint N, uint K_pad,
                                  uint dn_gs_shift, uint has_zp) {
  const uint bx = get_group_id(0);
  const uint slot = get_group_id(1);
  if (slot >= tile_count_dev[0]) return;
  __local uint As[16][2][64];  // 8 KiB
  __local float Sc_s[16][16];  // 1 KiB (SLM-staged Mid_scale_grp)
  __local float Sm_s[16][16];  // 1 KiB (SLM-staged Mid_sum_grp; total 10 KiB SLM!)
  const uint4 td = tile_desc[slot];
  const uint eid = td.x, m0 = td.y, m_cnt = td.z;
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint n0 = bx * 512u + sg * 32u;
  const uint K4 = K_pad >> 2, K32 = K_pad >> 5;
  const uint kb_per_grp = 1u << dn_gs_shift;
  const uint num_kg = K32 >> dn_gs_shift;
  const uint nb_cnt = (N + 7u) >> 3;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)num_kg * 16ul;

  __global const uchar* Wdb = W_down_exps + (ulong)eid * down_stride;
  __global const uint* Wdp = (__global const uint*)Wdb;
  __global const ushort* Wds = (__global const ushort*)(Wdb + p1_bytes);
  __global const ushort* Wdz = (__global const ushort*)(Wdb + p1_bytes + p2_bytes);
  const uint sg_hi = sg >> 3, sg_lo = (sg & 7u) * 8u + lane;

  #define _DN16_FMA_SC(C, D, G, RO) \
    do { \
      (C).s0 = fma((D).s0, Sc_s[(G)][(RO) + 0u], (C).s0); \
      (C).s1 = fma((D).s1, Sc_s[(G)][(RO) + 1u], (C).s1); \
      (C).s2 = fma((D).s2, Sc_s[(G)][(RO) + 2u], (C).s2); \
      (C).s3 = fma((D).s3, Sc_s[(G)][(RO) + 3u], (C).s3); \
      (C).s4 = fma((D).s4, Sc_s[(G)][(RO) + 4u], (C).s4); \
      (C).s5 = fma((D).s5, Sc_s[(G)][(RO) + 5u], (C).s5); \
      (C).s6 = fma((D).s6, Sc_s[(G)][(RO) + 6u], (C).s6); \
      (C).s7 = fma((D).s7, Sc_s[(G)][(RO) + 7u], (C).s7); \
    } while (0)
  #define _DN16_FMA_SM(C, BZ, G, RO) \
    do { \
      (C).s0 = fma(Sm_s[(G)][(RO) + 0u], (BZ), (C).s0); \
      (C).s1 = fma(Sm_s[(G)][(RO) + 1u], (BZ), (C).s1); \
      (C).s2 = fma(Sm_s[(G)][(RO) + 2u], (BZ), (C).s2); \
      (C).s3 = fma(Sm_s[(G)][(RO) + 3u], (BZ), (C).s3); \
      (C).s4 = fma(Sm_s[(G)][(RO) + 4u], (BZ), (C).s4); \
      (C).s5 = fma(Sm_s[(G)][(RO) + 5u], (BZ), (C).s5); \
      (C).s6 = fma(Sm_s[(G)][(RO) + 6u], (BZ), (C).s6); \
      (C).s7 = fma(Sm_s[(G)][(RO) + 7u], (BZ), (C).s7); \
    } while (0)

  #define DN_W4_ZP_M16_BODY(KB0, KCNT) \
    do { \
      if (dn_gs_shift == 0u) { \
        const uint _keven = (KCNT) & ~1u; \
        if (_keven > 0u) { \
          uint8 _wc = intel_sub_group_block_read8(Wdp + ((ulong)nb * (ulong)K32 + (KB0)) * 32ul); \
          ushort2 _scc = intel_sub_group_block_read_us2(Wds + ((ulong)nb * (ulong)num_kg + (KB0)) * 8ul); \
          ushort2 _zpc = (has_zp == 1u) \
                             ? intel_sub_group_block_read_us2(Wdz + ((ulong)nb * (ulong)num_kg + (KB0)) * 8ul) \
                             : (ushort2)(0, 0); \
          for (uint _s = 0u; _s < _keven; _s += 2u) { \
            uint8 _wn = (uint8)(0u); \
            ushort2 _scn = (ushort2)(0, 0); \
            ushort2 _zpn = (ushort2)(0, 0); \
            if (_s + 2u < _keven) { \
              _wn = intel_sub_group_block_read8(Wdp + ((ulong)nb * (ulong)K32 + (KB0) + _s + 2u) * 32ul); \
              _scn = intel_sub_group_block_read_us2(Wds + ((ulong)nb * (ulong)num_kg + (KB0) + _s + 2u) * 8ul); \
              if (has_zp == 1u) { \
                _zpn = intel_sub_group_block_read_us2(Wdz + ((ulong)nb * (ulong)num_kg + (KB0) + _s + 2u) * 8ul); \
              } \
            } \
            { \
              const int4 _b0 = as_int4(_wc.lo ^ (uint4)(0x88888888u)); \
              const float _f0 = (has_zp == 2u) ? decode_w4_sw_scale(_scc.x) : u16_to_f32(_scc.x); \
              { \
                const float8 _d = convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][0][0])), _b0, (int8)(0))) * _f0; \
                _DN16_FMA_SC(c0, _d, _s, 0u); \
              } \
              if (m_cnt > 8u) { \
                const float8 _d = convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][1][0])), _b0, (int8)(0))) * _f0; \
                _DN16_FMA_SC(c1, _d, _s, 8u); \
              } \
              if (has_zp != 0u) { \
                const float _bz0 = (has_zp == 2u) ? ((8.0f - decode_w4_sw_zero(_scc.x)) * _f0) \
                                                  : fma(8.0f, _f0, -u16_to_f32(_zpc.x)); \
                _DN16_FMA_SM(c0, _bz0, _s, 0u); \
                if (m_cnt > 8u) _DN16_FMA_SM(c1, _bz0, _s, 8u); \
              } \
            } \
            { \
              const int4 _b1 = as_int4(_wc.hi ^ (uint4)(0x88888888u)); \
              const float _f1 = (has_zp == 2u) ? decode_w4_sw_scale(_scc.y) : u16_to_f32(_scc.y); \
              { \
                const float8 _d = convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s + 1u][0][0])), _b1, (int8)(0))) * _f1; \
                _DN16_FMA_SC(c0, _d, _s + 1u, 0u); \
              } \
              if (m_cnt > 8u) { \
                const float8 _d = convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s + 1u][1][0])), _b1, (int8)(0))) * _f1; \
                _DN16_FMA_SC(c1, _d, _s + 1u, 8u); \
              } \
              if (has_zp != 0u) { \
                const float _bz1 = (has_zp == 2u) ? ((8.0f - decode_w4_sw_zero(_scc.y)) * _f1) \
                                                  : fma(8.0f, _f1, -u16_to_f32(_zpc.y)); \
                _DN16_FMA_SM(c0, _bz1, _s + 1u, 0u); \
                if (m_cnt > 8u) _DN16_FMA_SM(c1, _bz1, _s + 1u, 8u); \
              } \
            } \
            _wc = _wn; _scc = _scn; _zpc = _zpn; \
          } \
        } \
        if ((KCNT) > _keven) { \
          const uint _s = _keven; \
          const int4 _b = as_int4(intel_sub_group_block_read4(Wdp + ((ulong)nb * (ulong)K32 + (KB0) + _s) * 32ul) ^ (uint4)(0x88888888u)); \
          const ulong _sidx = soa_sg8_idx(nb, (KB0) + _s, num_kg, lane); \
          const ushort _sw = Wds[_sidx]; \
          const float _f = (has_zp == 2u) ? decode_w4_sw_scale(_sw) : u16_to_f32(_sw); \
          { \
            const float8 _d = convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][0][0])), _b, (int8)(0))) * _f; \
            _DN16_FMA_SC(c0, _d, _s, 0u); \
          } \
          if (m_cnt > 8u) { \
            const float8 _d = convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][1][0])), _b, (int8)(0))) * _f; \
            _DN16_FMA_SC(c1, _d, _s, 8u); \
          } \
          if (has_zp != 0u) { \
            const float _bz = (has_zp == 2u) ? ((8.0f - decode_w4_sw_zero(_sw)) * _f) \
                                             : fma(8.0f, _f, -u16_to_f32(Wdz[_sidx])); \
            _DN16_FMA_SM(c0, _bz, _s, 0u); \
            if (m_cnt > 8u) _DN16_FMA_SM(c1, _bz, _s, 8u); \
          } \
        } \
      } else { \
        const uint _gcnt = ((KCNT) + kb_per_grp - 1u) >> dn_gs_shift; \
        for (uint _g = 0u; _g < _gcnt; ++_g) { \
          const uint _s0 = _g << 2; \
          const uint _kg = ((KB0) >> 2) + _g; \
          int8 _i0 = (int8)(0), _i1 = (int8)(0); \
          for (uint _p = 0u; _p < 4u && (_s0 + _p) < (KCNT); _p += 2u) { \
            const uint _s = _s0 + _p; \
            if (_s + 1u < (KCNT)) { \
              const uint8 _w = intel_sub_group_block_read8(Wdp + ((ulong)nb * (ulong)K32 + (KB0) + _s) * 32ul); \
              const int4 _b0 = as_int4(_w.lo ^ (uint4)(0x88888888u)); \
              _i0 = intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][0][0])), _b0, _i0); \
              if (m_cnt > 8u) _i1 = intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][1][0])), _b0, _i1); \
              const int4 _b1 = as_int4(_w.hi ^ (uint4)(0x88888888u)); \
              _i0 = intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s + 1u][0][0])), _b1, _i0); \
              if (m_cnt > 8u) _i1 = intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s + 1u][1][0])), _b1, _i1); \
            } else { \
              const int4 _b = as_int4(intel_sub_group_block_read4(Wdp + ((ulong)nb * (ulong)K32 + (KB0) + _s) * 32ul) ^ (uint4)(0x88888888u)); \
              _i0 = intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][0][0])), _b, _i0); \
              if (m_cnt > 8u) _i1 = intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][1][0])), _b, _i1); \
            } \
          } \
          const ulong _sidx = soa_sg8_idx(nb, _kg, num_kg, lane); \
          const ushort _sw = Wds[_sidx]; \
          const float _sc = (has_zp == 2u) ? decode_w4_sw_scale(_sw) : u16_to_f32(_sw); \
          { \
            const float8 _d = convert_float8(_i0) * _sc; \
            _DN16_FMA_SC(c0, _d, _g, 0u); \
          } \
          if (m_cnt > 8u) { \
            const float8 _d = convert_float8(_i1) * _sc; \
            _DN16_FMA_SC(c1, _d, _g, 8u); \
          } \
          if (has_zp != 0u) { \
            const float _bz = (has_zp == 2u) ? ((8.0f - decode_w4_sw_zero(_sw)) * _sc) \
                                             : fma(8.0f, _sc, -u16_to_f32(Wdz[_sidx])); \
            _DN16_FMA_SM(c0, _bz, _g, 0u); \
            if (m_cnt > 8u) _DN16_FMA_SM(c1, _bz, _g, 8u); \
          } \
        } \
      } \
    } while (0)

  if (K32 <= 16u) {
    for (uint s = 0u; s < K32; ++s) {
      As[s][sg_hi][sg_lo] = (sg < m_cnt) ? Mid_i8[(ulong)(m0 + sg) * (ulong)K4 + s * 8u + lane] : 0u;
    }
    const uint g_cnt = (K32 + kb_per_grp - 1u) >> dn_gs_shift;
    for (uint g = lane; g < g_cnt; g += 8u) {
      const ulong gi = (ulong)(m0 + sg) * (ulong)num_kg + (ulong)g;
      Sc_s[g][sg] = (sg < m_cnt) ? Mid_scale_grp[gi] : 0.0f;
      if (has_zp != 0u) Sm_s[g][sg] = (sg < m_cnt) ? Mid_sum_grp[gi] : 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint bi = 0u; bi < 4u; ++bi) {
      const uint nb = min((n0 >> 3) + bi, nb_cnt - 1u);
      float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f);
      DN_W4_ZP_M16_BODY(0u, K32);
      const uint cn = n0 + bi * 8u + lane;
      M16_STORE_OUT_8X8_F32_UNSCALED(Out_f32, m0, 0u, m_cnt, cn, N, c0);
      if (m_cnt > 8u) M16_STORE_OUT_8X8_F32_UNSCALED(Out_f32, m0, 8u, m_cnt, cn, N, c1);
    }
  } else {
    for (uint bi = 0u; bi < 4u; ++bi) {
      const uint nb = min((n0 >> 3) + bi, nb_cnt - 1u);
      float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f);
      for (uint kb0 = 0u; kb0 < K32; kb0 += 16u) {
        const uint k_cnt = min(16u, K32 - kb0);
        const uint g0 = kb0 >> dn_gs_shift;
        const uint g_cnt = (k_cnt + kb_per_grp - 1u) >> dn_gs_shift;
        for (uint s = 0u; s < k_cnt; ++s) {
          As[s][sg_hi][sg_lo] = (sg < m_cnt) ? Mid_i8[(ulong)(m0 + sg) * (ulong)K4 + (kb0 + s) * 8u + lane] : 0u;
        }
        for (uint g = lane; g < g_cnt; g += 8u) {
          const ulong gi = (ulong)(m0 + sg) * (ulong)num_kg + (ulong)(g0 + g);
          Sc_s[g][sg] = (sg < m_cnt) ? Mid_scale_grp[gi] : 0.0f;
          if (has_zp != 0u) Sm_s[g][sg] = (sg < m_cnt) ? Mid_sum_grp[gi] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        DN_W4_ZP_M16_BODY(kb0, k_cnt);
        barrier(CLK_LOCAL_MEM_FENCE);
      }
      const uint cn = n0 + bi * 8u + lane;
      M16_STORE_OUT_8X8_F32_UNSCALED(Out_f32, m0, 0u, m_cnt, cn, N, c0);
      if (m_cnt > 8u) M16_STORE_OUT_8X8_F32_UNSCALED(Out_f32, m0, 8u, m_cnt, cn, N, c1);
    }
  }
  #undef DN_W4_ZP_M16_BODY
  #undef _DN16_FMA_SM
  #undef _DN16_FMA_SC
}

// --- 6D2. W4_XE (g32/g128, sym & asymmetric AutoRound has_zp=1) per-group INT8 Down
//          (16 SGs, BN=512, BM=32, 20 KiB SLM: SLM-staged Mid_scale_grp/Mid_sum_grp +
//           software-pipelined block_read8 + block_read_us2 -> Out_f32, 0 spills, 0 private_size!) ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void moe_dn_w4_zp_i8_m32(__global const uchar* __restrict__ W_down_exps,
                                  ulong down_stride,
                                  __global const uint* __restrict__ Mid_i8,
                                  __global const float* __restrict__ Mid_scale_grp,
                                  __global const float* __restrict__ Mid_sum_grp,
                                  __global float* __restrict__ Out_f32,
                                  __global const uint4* __restrict__ tile_desc,
                                  __global const uint* __restrict__ tile_count_dev,
                                  uint N, uint K_pad,
                                  uint dn_gs_shift, uint has_zp) {
  const uint bx = get_group_id(0);
  const uint slot = get_group_id(1);
  if (slot >= tile_count_dev[0]) return;
  __local uint As[16][4][64];  // 16 KiB
  __local float Sc_s[16][32];  //  2 KiB (SLM-staged Mid_scale_grp)
  __local float Sm_s[16][32];  //  2 KiB (SLM-staged Mid_sum_grp; total 20 KiB SLM!)
  const uint4 td = tile_desc[slot];
  const uint eid = td.x, m0 = td.y, m_cnt = td.z;
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint n0 = bx * 512u + sg * 32u;
  const uint K4 = K_pad >> 2, K32 = K_pad >> 5;
  const uint kb_per_grp = 1u << dn_gs_shift;
  const uint num_kg = K32 >> dn_gs_shift;
  const uint nb_cnt = (N + 7u) >> 3;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)num_kg * 16ul;

  __global const uchar* Wdb = W_down_exps + (ulong)eid * down_stride;
  __global const uint* Wdp = (__global const uint*)Wdb;
  __global const ushort* Wds = (__global const ushort*)(Wdb + p1_bytes);
  __global const ushort* Wdz = (__global const ushort*)(Wdb + p1_bytes + p2_bytes);
  const uint sg_hi0 = sg >> 3, sg_hi1 = sg_hi0 + 2u, sg_lo = (sg & 7u) * 8u + lane;

  #define _DN32_FMA_SC(C, D, G, RO) \
    do { \
      (C).s0 = fma((D).s0, Sc_s[(G)][(RO) + 0u], (C).s0); \
      (C).s1 = fma((D).s1, Sc_s[(G)][(RO) + 1u], (C).s1); \
      (C).s2 = fma((D).s2, Sc_s[(G)][(RO) + 2u], (C).s2); \
      (C).s3 = fma((D).s3, Sc_s[(G)][(RO) + 3u], (C).s3); \
      (C).s4 = fma((D).s4, Sc_s[(G)][(RO) + 4u], (C).s4); \
      (C).s5 = fma((D).s5, Sc_s[(G)][(RO) + 5u], (C).s5); \
      (C).s6 = fma((D).s6, Sc_s[(G)][(RO) + 6u], (C).s6); \
      (C).s7 = fma((D).s7, Sc_s[(G)][(RO) + 7u], (C).s7); \
    } while (0)
  #define _DN32_FMA_SM(C, BZ, G, RO) \
    do { \
      (C).s0 = fma(Sm_s[(G)][(RO) + 0u], (BZ), (C).s0); \
      (C).s1 = fma(Sm_s[(G)][(RO) + 1u], (BZ), (C).s1); \
      (C).s2 = fma(Sm_s[(G)][(RO) + 2u], (BZ), (C).s2); \
      (C).s3 = fma(Sm_s[(G)][(RO) + 3u], (BZ), (C).s3); \
      (C).s4 = fma(Sm_s[(G)][(RO) + 4u], (BZ), (C).s4); \
      (C).s5 = fma(Sm_s[(G)][(RO) + 5u], (BZ), (C).s5); \
      (C).s6 = fma(Sm_s[(G)][(RO) + 6u], (BZ), (C).s6); \
      (C).s7 = fma(Sm_s[(G)][(RO) + 7u], (BZ), (C).s7); \
    } while (0)
  #define _DN32_STEP(S_IDX, G_IDX, B4, F_SC) \
    do { \
      { \
        const float8 _d = convert_float8(intel_sub_group_i8_i4_matrix_mad_k32( \
            as_int8(intel_sub_group_block_read8(&As[(S_IDX)][0][0])), (B4), (int8)(0))) * (F_SC); \
        _DN32_FMA_SC(c0, _d, (G_IDX), 0u); \
      } \
      if (m_cnt > 8u) { \
        const float8 _d = convert_float8(intel_sub_group_i8_i4_matrix_mad_k32( \
            as_int8(intel_sub_group_block_read8(&As[(S_IDX)][1][0])), (B4), (int8)(0))) * (F_SC); \
        _DN32_FMA_SC(c1, _d, (G_IDX), 8u); \
      } \
      if (m_cnt > 16u) { \
        const float8 _d = convert_float8(intel_sub_group_i8_i4_matrix_mad_k32( \
            as_int8(intel_sub_group_block_read8(&As[(S_IDX)][2][0])), (B4), (int8)(0))) * (F_SC); \
        _DN32_FMA_SC(c2, _d, (G_IDX), 16u); \
      } \
      if (m_cnt > 24u) { \
        const float8 _d = convert_float8(intel_sub_group_i8_i4_matrix_mad_k32( \
            as_int8(intel_sub_group_block_read8(&As[(S_IDX)][3][0])), (B4), (int8)(0))) * (F_SC); \
        _DN32_FMA_SC(c3, _d, (G_IDX), 24u); \
      } \
    } while (0)

  #define DN_W4_ZP_M32_BODY(KB0, KCNT) \
    do { \
      if (dn_gs_shift == 0u) { \
        const uint _keven = (KCNT) & ~1u; \
        if (_keven > 0u) { \
          uint8 _wc = intel_sub_group_block_read8(Wdp + ((ulong)nb * (ulong)K32 + (KB0)) * 32ul); \
          ushort2 _scc = intel_sub_group_block_read_us2(Wds + ((ulong)nb * (ulong)num_kg + (KB0)) * 8ul); \
          ushort2 _zpc = (has_zp == 1u) \
                             ? intel_sub_group_block_read_us2(Wdz + ((ulong)nb * (ulong)num_kg + (KB0)) * 8ul) \
                             : (ushort2)(0, 0); \
          for (uint _s = 0u; _s < _keven; _s += 2u) { \
            uint8 _wn = (uint8)(0u); \
            ushort2 _scn = (ushort2)(0, 0); \
            ushort2 _zpn = (ushort2)(0, 0); \
            if (_s + 2u < _keven) { \
              _wn = intel_sub_group_block_read8(Wdp + ((ulong)nb * (ulong)K32 + (KB0) + _s + 2u) * 32ul); \
              _scn = intel_sub_group_block_read_us2(Wds + ((ulong)nb * (ulong)num_kg + (KB0) + _s + 2u) * 8ul); \
              if (has_zp == 1u) { \
                _zpn = intel_sub_group_block_read_us2(Wdz + ((ulong)nb * (ulong)num_kg + (KB0) + _s + 2u) * 8ul); \
              } \
            } \
            { \
              const int4 _b0 = as_int4(_wc.lo ^ (uint4)(0x88888888u)); \
              const float _f0 = (has_zp == 2u) ? decode_w4_sw_scale(_scc.x) : u16_to_f32(_scc.x); \
              _DN32_STEP(_s, _s, _b0, _f0); \
              if (has_zp != 0u) { \
                const float _bz0 = (has_zp == 2u) ? ((8.0f - decode_w4_sw_zero(_scc.x)) * _f0) \
                                                  : fma(8.0f, _f0, -u16_to_f32(_zpc.x)); \
                _DN32_FMA_SM(c0, _bz0, _s, 0u); \
                if (m_cnt >  8u) _DN32_FMA_SM(c1, _bz0, _s,  8u); \
                if (m_cnt > 16u) _DN32_FMA_SM(c2, _bz0, _s, 16u); \
                if (m_cnt > 24u) _DN32_FMA_SM(c3, _bz0, _s, 24u); \
              } \
            } \
            { \
              const int4 _b1 = as_int4(_wc.hi ^ (uint4)(0x88888888u)); \
              const float _f1 = (has_zp == 2u) ? decode_w4_sw_scale(_scc.y) : u16_to_f32(_scc.y); \
              _DN32_STEP(_s + 1u, _s + 1u, _b1, _f1); \
              if (has_zp != 0u) { \
                const float _bz1 = (has_zp == 2u) ? ((8.0f - decode_w4_sw_zero(_scc.y)) * _f1) \
                                                  : fma(8.0f, _f1, -u16_to_f32(_zpc.y)); \
                _DN32_FMA_SM(c0, _bz1, _s + 1u, 0u); \
                if (m_cnt >  8u) _DN32_FMA_SM(c1, _bz1, _s + 1u,  8u); \
                if (m_cnt > 16u) _DN32_FMA_SM(c2, _bz1, _s + 1u, 16u); \
                if (m_cnt > 24u) _DN32_FMA_SM(c3, _bz1, _s + 1u, 24u); \
              } \
            } \
            _wc = _wn; _scc = _scn; _zpc = _zpn; \
          } \
        } \
        if ((KCNT) > _keven) { \
          const uint _s = _keven; \
          const int4 _b = as_int4(intel_sub_group_block_read4(Wdp + ((ulong)nb * (ulong)K32 + (KB0) + _s) * 32ul) ^ (uint4)(0x88888888u)); \
          const ulong _sidx = soa_sg8_idx(nb, (KB0) + _s, num_kg, lane); \
          const ushort _sw = Wds[_sidx]; \
          const float _f = (has_zp == 2u) ? decode_w4_sw_scale(_sw) : u16_to_f32(_sw); \
          _DN32_STEP(_s, _s, _b, _f); \
          if (has_zp != 0u) { \
            const float _bz = (has_zp == 2u) ? ((8.0f - decode_w4_sw_zero(_sw)) * _f) \
                                             : fma(8.0f, _f, -u16_to_f32(Wdz[_sidx])); \
            _DN32_FMA_SM(c0, _bz, _s, 0u); \
            if (m_cnt >  8u) _DN32_FMA_SM(c1, _bz, _s,  8u); \
            if (m_cnt > 16u) _DN32_FMA_SM(c2, _bz, _s, 16u); \
            if (m_cnt > 24u) _DN32_FMA_SM(c3, _bz, _s, 24u); \
          } \
        } \
      } else { \
        const uint _gcnt = ((KCNT) + kb_per_grp - 1u) >> dn_gs_shift; \
        for (uint _g = 0u; _g < _gcnt; ++_g) { \
          const uint _s0 = _g << 2; \
          const uint _kg = ((KB0) >> 2) + _g; \
          const ulong _sidx = soa_sg8_idx(nb, _kg, num_kg, lane); \
          const ushort _sw = Wds[_sidx]; \
          const float _sc = (has_zp == 2u) ? decode_w4_sw_scale(_sw) : u16_to_f32(_sw); \
          for (uint _p = 0u; _p < 4u && (_s0 + _p) < (KCNT); _p += 2u) { \
            const uint _s = _s0 + _p; \
            if (_s + 1u < (KCNT)) { \
              const uint8 _w = intel_sub_group_block_read8(Wdp + ((ulong)nb * (ulong)K32 + (KB0) + _s) * 32ul); \
              const int4 _b0 = as_int4(_w.lo ^ (uint4)(0x88888888u)); \
              _DN32_STEP(_s, _g, _b0, _sc); \
              const int4 _b1 = as_int4(_w.hi ^ (uint4)(0x88888888u)); \
              _DN32_STEP(_s + 1u, _g, _b1, _sc); \
            } else { \
              const int4 _b = as_int4(intel_sub_group_block_read4(Wdp + ((ulong)nb * (ulong)K32 + (KB0) + _s) * 32ul) ^ (uint4)(0x88888888u)); \
              _DN32_STEP(_s, _g, _b, _sc); \
            } \
          } \
          if (has_zp != 0u) { \
            const float _bz = (has_zp == 2u) ? ((8.0f - decode_w4_sw_zero(_sw)) * _sc) \
                                             : fma(8.0f, _sc, -u16_to_f32(Wdz[_sidx])); \
            _DN32_FMA_SM(c0, _bz, _g, 0u); \
            if (m_cnt >  8u) _DN32_FMA_SM(c1, _bz, _g,  8u); \
            if (m_cnt > 16u) _DN32_FMA_SM(c2, _bz, _g, 16u); \
            if (m_cnt > 24u) _DN32_FMA_SM(c3, _bz, _g, 24u); \
          } \
        } \
      } \
    } while (0)

  if (K32 <= 16u) {
    for (uint s = 0u; s < K32; ++s) {
      As[s][sg_hi0][sg_lo] = (sg < m_cnt) ? Mid_i8[(ulong)(m0 + sg) * (ulong)K4 + s * 8u + lane] : 0u;
      As[s][sg_hi1][sg_lo] = (sg + 16u < m_cnt) ? Mid_i8[(ulong)(m0 + sg + 16u) * (ulong)K4 + s * 8u + lane] : 0u;
    }
    const uint g_cnt = (K32 + kb_per_grp - 1u) >> dn_gs_shift;
    for (uint g = lane; g < g_cnt; g += 8u) {
      const ulong gi0 = (ulong)(m0 + sg) * (ulong)num_kg + (ulong)g;
      Sc_s[g][sg] = (sg < m_cnt) ? Mid_scale_grp[gi0] : 0.0f;
      if (has_zp != 0u) Sm_s[g][sg] = (sg < m_cnt) ? Mid_sum_grp[gi0] : 0.0f;
      const ulong gi1 = (ulong)(m0 + sg + 16u) * (ulong)num_kg + (ulong)g;
      Sc_s[g][sg + 16u] = (sg + 16u < m_cnt) ? Mid_scale_grp[gi1] : 0.0f;
      if (has_zp != 0u) Sm_s[g][sg + 16u] = (sg + 16u < m_cnt) ? Mid_sum_grp[gi1] : 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint bi = 0u; bi < 4u; ++bi) {
      const uint nb = min((n0 >> 3) + bi, nb_cnt - 1u);
      float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f), c2 = (float8)(0.0f), c3 = (float8)(0.0f);
      DN_W4_ZP_M32_BODY(0u, K32);
      const uint cn = n0 + bi * 8u + lane;
      M16_STORE_OUT_8X8_F32_UNSCALED(Out_f32, m0,  0u, m_cnt, cn, N, c0);
      if (m_cnt > 8u)  M16_STORE_OUT_8X8_F32_UNSCALED(Out_f32, m0,  8u, m_cnt, cn, N, c1);
      if (m_cnt > 16u) M16_STORE_OUT_8X8_F32_UNSCALED(Out_f32, m0, 16u, m_cnt, cn, N, c2);
      if (m_cnt > 24u) M16_STORE_OUT_8X8_F32_UNSCALED(Out_f32, m0, 24u, m_cnt, cn, N, c3);
    }
  } else {
    for (uint bi = 0u; bi < 4u; ++bi) {
      const uint nb = min((n0 >> 3) + bi, nb_cnt - 1u);
      float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f), c2 = (float8)(0.0f), c3 = (float8)(0.0f);
      for (uint kb0 = 0u; kb0 < K32; kb0 += 16u) {
        const uint k_cnt = min(16u, K32 - kb0);
        const uint g0 = kb0 >> dn_gs_shift;
        const uint g_cnt = (k_cnt + kb_per_grp - 1u) >> dn_gs_shift;
        for (uint s = 0u; s < k_cnt; ++s) {
          As[s][sg_hi0][sg_lo] = (sg < m_cnt) ? Mid_i8[(ulong)(m0 + sg) * (ulong)K4 + (kb0 + s) * 8u + lane] : 0u;
          As[s][sg_hi1][sg_lo] = (sg + 16u < m_cnt) ? Mid_i8[(ulong)(m0 + sg + 16u) * (ulong)K4 + (kb0 + s) * 8u + lane] : 0u;
        }
        for (uint g = lane; g < g_cnt; g += 8u) {
          const ulong gi0 = (ulong)(m0 + sg) * (ulong)num_kg + (ulong)(g0 + g);
          Sc_s[g][sg] = (sg < m_cnt) ? Mid_scale_grp[gi0] : 0.0f;
          if (has_zp != 0u) Sm_s[g][sg] = (sg < m_cnt) ? Mid_sum_grp[gi0] : 0.0f;
          const ulong gi1 = (ulong)(m0 + sg + 16u) * (ulong)num_kg + (ulong)(g0 + g);
          Sc_s[g][sg + 16u] = (sg + 16u < m_cnt) ? Mid_scale_grp[gi1] : 0.0f;
          if (has_zp != 0u) Sm_s[g][sg + 16u] = (sg + 16u < m_cnt) ? Mid_sum_grp[gi1] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        DN_W4_ZP_M32_BODY(kb0, k_cnt);
        barrier(CLK_LOCAL_MEM_FENCE);
      }
      const uint cn = n0 + bi * 8u + lane;
      M16_STORE_OUT_8X8_F32_UNSCALED(Out_f32, m0,  0u, m_cnt, cn, N, c0);
      if (m_cnt > 8u)  M16_STORE_OUT_8X8_F32_UNSCALED(Out_f32, m0,  8u, m_cnt, cn, N, c1);
      if (m_cnt > 16u) M16_STORE_OUT_8X8_F32_UNSCALED(Out_f32, m0, 16u, m_cnt, cn, N, c2);
      if (m_cnt > 24u) M16_STORE_OUT_8X8_F32_UNSCALED(Out_f32, m0, 24u, m_cnt, cn, N, c3);
    }
  }
  #undef DN_W4_ZP_M32_BODY
  #undef _DN32_STEP
  #undef _DN32_FMA_SM
  #undef _DN32_FMA_SC
}

// BEGIN_V18_T04_MOE_PARTIAL_KERNELS
// ============================================================================
// ARCJet v1.8 T04: Partial Intermediate Width (I_active <= I_full, e.g. 320/512)
// Grouped-MoE XMX Kernels for Heterogeneous GPU (320) + CPU (192) MoE Split.
// Skips inactive Gate+Up output blocks (>= N_active) and Down K-blocks (>= K_active_pad),
// cutting DRAM weight traffic by 37.5% on in-place 512-wide expert views!
// ============================================================================

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void moe_gu_w4_sym_g32_fused_i8_partial(__global const uchar* __restrict__ W_gate_exps,
                                                 __global const uchar* __restrict__ W_up_exps,
                                                 ulong gate_stride, ulong up_stride,
                                                 __global const uint* __restrict__ X_i8,
                                                 __global const float* __restrict__ X_scale,
                                                 __global const uint* __restrict__ sorted_token_ids,
                                                 __global uint* __restrict__ Mid_i8,
                                                 __global float* __restrict__ Mid_scale,
                                                 __global const uint4* __restrict__ tile_desc,
                                                 __global const uint* __restrict__ tile_count_dev,
                                                 uint N_active, uint N_full, uint N_pad, uint K_pad) {
  const uint slot = get_group_id(0);
  if (slot >= tile_count_dev[0]) return;
  __local uint As[16][2][64];
  __local half Mid_slm[16][512];
  __local float Row_max[16][32];
  const uint4 td = tile_desc[slot];
  const uint eid = td.x, m0 = td.y, m_cnt = td.z;
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint n0 = sg * 16u;
  const uint K4 = K_pad >> 2, K32 = K_pad >> 5;
  const uint nb_cnt_act = (N_active + 7u) >> 3;
  const uint nb_cnt_full = (N_full + 7u) >> 3;
  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt_act - 1u);
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt_act - 1u);
  const ulong p1_bytes = (ulong)nb_cnt_full * (ulong)K32 * 128ul;
  __global const uchar* Wgb = W_gate_exps + (ulong)eid * gate_stride;
  __global const uchar* Wub = W_up_exps + (ulong)eid * up_stride;
  __global const uint* Wgp = (__global const uint*)Wgb;
  __global const ushort* Wgs = (__global const ushort*)(Wgb + p1_bytes);
  __global const uint* Wup = (__global const uint*)Wub;
  __global const ushort* Wus = (__global const ushort*)(Wub + p1_bytes);

  const uint l_row = sg & 15u;
  const uint l_half = sg >> 4;
  const uint tok = (l_row < m_cnt) ? sorted_token_ids[m0 + l_row] : 0u;
  const uint r_hi = l_row >> 3, r_lo = (l_row & 7u) * 8u + lane;

  float8 g00 = (float8)(0.0f), g01 = (float8)(0.0f), g10 = (float8)(0.0f), g11 = (float8)(0.0f);
  float8 u00 = (float8)(0.0f), u01 = (float8)(0.0f), u10 = (float8)(0.0f), u11 = (float8)(0.0f);

  for (uint kb0 = 0u; kb0 < K32; kb0 += 16u) {
    const uint k_cnt = min(16u, K32 - kb0);
    const uint k_even = k_cnt & ~1u;
    const uint s_beg = l_half * 8u;
    const uint s_end = min(s_beg + 8u, k_cnt);
    for (uint s = s_beg; s < s_end; ++s) {
      As[s][r_hi][r_lo] = (l_row < m_cnt) ? X_i8[(ulong)tok * (ulong)K4 + (kb0 + s) * 8u + lane] : 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if ((n0 >> 3) < nb_cnt_act) {
      #define PART_W4_G32_1NB(WP, WS, NB, C0, C1) \
        do { \
          for (uint _s = 0u; _s < k_even; _s += 2u) { \
            const uint8 _w = intel_sub_group_block_read8((WP) + ((ulong)(NB) * (ulong)K32 + kb0 + _s) * 32ul); \
            const ushort2 _sc = intel_sub_group_block_read_us2((WS) + ((ulong)(NB) * (ulong)K32 + kb0 + _s) * 8ul); \
            { \
              const int4 _b0 = as_int4(_w.lo ^ (uint4)(0x88888888u)); \
              const float _f0 = u16_to_f32(_sc.x); \
              (C0) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][0][0])), _b0, (int8)(0))), _f0, (C0)); \
              if (m_cnt > 8u) (C1) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][1][0])), _b0, (int8)(0))), _f0, (C1)); \
            } \
            { \
              const int4 _b1 = as_int4(_w.hi ^ (uint4)(0x88888888u)); \
              const float _f1 = u16_to_f32(_sc.y); \
              (C0) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s + 1u][0][0])), _b1, (int8)(0))), _f1, (C0)); \
              if (m_cnt > 8u) (C1) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s + 1u][1][0])), _b1, (int8)(0))), _f1, (C1)); \
            } \
          } \
          if (k_cnt > k_even) { \
            const uint _s = k_even; \
            const int4 _b = as_int4(intel_sub_group_block_read4((WP) + ((ulong)(NB) * (ulong)K32 + kb0 + _s) * 32ul) ^ (uint4)(0x88888888u)); \
            const float _f = u16_to_f32((WS)[soa_sg8_idx((NB), kb0 + _s, K32, lane)]); \
            (C0) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][0][0])), _b, (int8)(0))), _f, (C0)); \
            if (m_cnt > 8u) (C1) = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][1][0])), _b, (int8)(0))), _f, (C1)); \
          } \
        } while (0)
      PART_W4_G32_1NB(Wgp, Wgs, nb0, g00, g10);
      PART_W4_G32_1NB(Wgp, Wgs, nb1, g01, g11);
      PART_W4_G32_1NB(Wup, Wus, nb0, u00, u10);
      PART_W4_G32_1NB(Wup, Wus, nb1, u01, u11);
      #undef PART_W4_G32_1NB
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  const uint N = N_active;
  M16_FUSED_SWIGLU_TO_MID_I8_EPILOGUE();
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void moe_dn_w4_sym_g32_m16_partial(__global const uchar* __restrict__ W_down_exps,
                                            ulong down_stride,
                                            __global const uint* __restrict__ Mid_i8,
                                            __global const float* __restrict__ Mid_scale,
                                            __global float* __restrict__ Out_f32,
                                            __global const uint4* __restrict__ tile_desc,
                                            __global const uint* __restrict__ tile_count_dev,
                                            uint N, uint K_active_pad, uint K_full_pad) {
  const uint bx = get_group_id(0);
  const uint slot = get_group_id(1);
  if (slot >= tile_count_dev[0]) return;
  __local uint As[16][2][64];
  const uint4 td = tile_desc[slot];
  const uint eid = td.x, m0 = td.y, m_cnt = td.z;
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint n0 = bx * 512u + sg * 32u;
  const uint K_act_aligned = (K_active_pad + 31u) & ~31u;
  const uint K_full_aligned = (K_full_pad + 31u) & ~31u;
  const uint K4_mid = K_act_aligned >> 2;
  const uint K32_act = K_act_aligned >> 5;
  const uint K32_full = K_full_aligned >> 5;
  const uint nb_cnt = (N + 7u) >> 3;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32_full * 128ul;
  __global const uchar* Wdb = W_down_exps + (ulong)eid * down_stride;
  __global const uint* Wdp = (__global const uint*)Wdb;
  __global const ushort* Wds = (__global const ushort*)(Wdb + p1_bytes);
  const uint sg_hi = sg >> 3, sg_lo = (sg & 7u) * 8u + lane;
  const float8 as0 = m16_load_sc8_lin(Mid_scale, m0, 0u, m_cnt);
  const float8 as1 = m16_load_sc8_lin(Mid_scale, m0, 8u, m_cnt);

  for (uint bi = 0u; bi < 4u; ++bi) {
    const uint nb = min((n0 >> 3) + bi, nb_cnt - 1u);
    float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f);
    for (uint kb0 = 0u; kb0 < K32_act; kb0 += 16u) {
      const uint k_cnt = min(16u, K32_act - kb0);
      const uint k_even = k_cnt & ~1u;
      for (uint s = 0u; s < k_cnt; ++s) {
        As[s][sg_hi][sg_lo] =
            (sg < m_cnt) ? Mid_i8[(ulong)(m0 + sg) * (ulong)K4_mid + (kb0 + s) * 8u + lane] : 0u;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      for (uint s = 0u; s < k_even; s += 2u) {
        const uint8 wc = intel_sub_group_block_read8(Wdp + ((ulong)nb * (ulong)K32_full + kb0 + s) * 32ul);
        const ushort2 scc = intel_sub_group_block_read_us2(Wds + ((ulong)nb * (ulong)K32_full + kb0 + s) * 8ul);
        {
          const int4 b0 = as_int4(wc.lo ^ (uint4)(0x88888888u));
          const float f0 = u16_to_f32(scc.x);
          c0 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[s][0][0])), b0, (int8)(0))), f0, c0);
          if (m_cnt > 8u) c1 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[s][1][0])), b0, (int8)(0))), f0, c1);
        }
        {
          const int4 b1 = as_int4(wc.hi ^ (uint4)(0x88888888u));
          const float f1 = u16_to_f32(scc.y);
          c0 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[s + 1u][0][0])), b1, (int8)(0))), f1, c0);
          if (m_cnt > 8u) c1 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[s + 1u][1][0])), b1, (int8)(0))), f1, c1);
        }
      }
      if (k_cnt > k_even) {
        const uint s = k_even;
        const int4 b = as_int4(intel_sub_group_block_read4(Wdp + ((ulong)nb * (ulong)K32_full + kb0 + s) * 32ul) ^ (uint4)(0x88888888u));
        const float f = u16_to_f32(Wds[soa_sg8_idx(nb, kb0 + s, K32_full, lane)]);
        c0 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[s][0][0])), b, (int8)(0))), f, c0);
        if (m_cnt > 8u) c1 = fma(convert_float8(intel_sub_group_i8_i4_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[s][1][0])), b, (int8)(0))), f, c1);
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    M16_STORE_OUT_8X8_F32(Out_f32, m0, 0u, m_cnt, n0 + bi * 8u + lane, N, c0, as0);
    if (m_cnt > 8u) M16_STORE_OUT_8X8_F32(Out_f32, m0, 8u, m_cnt, n0 + bi * 8u + lane, N, c1, as1);
  }
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void moe_gu_iq4_xs_fused_i8_partial(__global const uchar* __restrict__ W_gate_exps,
                                             __global const uchar* __restrict__ W_up_exps,
                                             ulong gate_stride, ulong up_stride,
                                             __global const uint* __restrict__ X_i8,
                                             __global const float* __restrict__ X_scale,
                                             __global const uint* __restrict__ sorted_token_ids,
                                             __global uint* __restrict__ Mid_i8,
                                             __global float* __restrict__ Mid_scale,
                                             __global const uint4* __restrict__ tile_desc,
                                             __global const uint* __restrict__ tile_count_dev,
                                             uint N_active, uint N_full, uint N_pad, uint K_pad) {
  const uint slot = get_group_id(0);
  if (slot >= tile_count_dev[0]) return;
  __local uint As[16][2][64];
  __local half Mid_slm[16][512];
  __local float Row_max[16][32];
  const uint4 td = tile_desc[slot];
  const uint eid = td.x, m0 = td.y, m_cnt = td.z;
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint n0 = sg * 16u;
  const uint K4 = K_pad >> 2, K32 = K_pad >> 5, kb256 = K32 >> 3;
  const uint nb_cnt_act = (N_active + 7u) >> 3;
  const uint nb_cnt_full = (N_full + 7u) >> 3;
  const uint nb0 = min((n0 >> 3) + 0u, nb_cnt_act - 1u);
  const uint nb1 = min((n0 >> 3) + 1u, nb_cnt_act - 1u);
  const ulong p1_bytes = (ulong)nb_cnt_full * (ulong)K32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt_full * (ulong)K32 * 8ul;
  __global const uchar* Wgb = W_gate_exps + (ulong)eid * gate_stride;
  __global const uchar* Wub = W_up_exps + (ulong)eid * up_stride;
  __global const uint* Wgp1 = (__global const uint*)Wgb;
  __global const char* Wgp2 = (__global const char*)(Wgb + p1_bytes);
  __global const ushort* Wgp3 = (__global const ushort*)(Wgb + p1_bytes + p2_bytes);
  __global const uint* Wup1 = (__global const uint*)Wub;
  __global const char* Wup2 = (__global const char*)(Wub + p1_bytes);
  __global const ushort* Wup3 = (__global const ushort*)(Wub + p1_bytes + p2_bytes);

  const uint l_row = sg & 15u;
  const uint l_half = sg >> 4;
  const uint tok = (l_row < m_cnt) ? sorted_token_ids[m0 + l_row] : 0u;
  const uint r_hi = l_row >> 3, r_lo = (l_row & 7u) * 8u + lane;

  float8 g00 = (float8)(0.0f), g01 = (float8)(0.0f), g10 = (float8)(0.0f), g11 = (float8)(0.0f);
  float8 u00 = (float8)(0.0f), u01 = (float8)(0.0f), u10 = (float8)(0.0f), u11 = (float8)(0.0f);

  for (uint kb0 = 0u; kb0 < K32; kb0 += 16u) {
    const uint k_cnt = min(16u, K32 - kb0);
    const uint s_beg = l_half * 8u;
    const uint s_end = min(s_beg + 8u, k_cnt);
    for (uint s = s_beg; s < s_end; ++s) {
      As[s][r_hi][r_lo] = (l_row < m_cnt) ? X_i8[(ulong)tok * (ulong)K4 + (kb0 + s) * 8u + lane] : 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if ((n0 >> 3) < nb_cnt_act) {
      #define PART_IQ4_1NB(WP1, WP2, WP3, NB, C0, C1) \
        for (uint _s = 0u; _s < k_cnt; ++_s) { \
          const uint _kb = kb0 + _s; \
          const int8 _b = m16_unpack_iq4_raw_to_i8(intel_sub_group_block_read4((WP1) + ((ulong)(NB) * (ulong)K32 + _kb) * 32ul)); \
          const float _f = u16_to_f32((WP3)[soa_sg8_idx((NB), _kb >> 3, kb256, lane)]) * (float)(WP2)[soa_sg8_idx((NB), _kb, K32, lane)]; \
          (C0) = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][0][0])), _b, (int8)(0))), _f, (C0)); \
          if (m_cnt > 8u) (C1) = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(as_int8(intel_sub_group_block_read8(&As[_s][1][0])), _b, (int8)(0))), _f, (C1)); \
        }
      PART_IQ4_1NB(Wgp1, Wgp2, Wgp3, nb0, g00, g10);
      PART_IQ4_1NB(Wgp1, Wgp2, Wgp3, nb1, g01, g11);
      PART_IQ4_1NB(Wup1, Wup2, Wup3, nb0, u00, u10);
      PART_IQ4_1NB(Wup1, Wup2, Wup3, nb1, u01, u11);
      #undef PART_IQ4_1NB
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  const uint N = N_active;
  M16_FUSED_SWIGLU_TO_MID_I8_EPILOGUE();
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void moe_dn_iq4_xs_m16_partial(__global const uchar* __restrict__ W_down_exps,
                                        ulong down_stride,
                                        __global const uint* __restrict__ Mid_i8,
                                        __global const float* __restrict__ Mid_scale,
                                        __global float* __restrict__ Out_f32,
                                        __global const uint4* __restrict__ tile_desc,
                                        __global const uint* __restrict__ tile_count_dev,
                                        uint N, uint K_active_pad, uint K_full_pad) {
  const uint bx = get_group_id(0);
  const uint slot = get_group_id(1);
  if (slot >= tile_count_dev[0]) return;
  __local uint As[16][2][64];
  const uint4 td = tile_desc[slot];
  const uint eid = td.x, m0 = td.y, m_cnt = td.z;
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint n0 = bx * 512u + sg * 32u;
  const uint K_mid_pad = (K_active_pad + 255u) & ~255u;
  const uint K_full_aligned = (K_full_pad + 255u) & ~255u;
  const uint K4_mid = K_mid_pad >> 2;
  const uint K32_act = (K_active_pad + 31u) >> 5;
  const uint K32_full = K_full_aligned >> 5;
  const uint kb256_full = K32_full >> 3;
  const uint nb_cnt = (N + 7u) >> 3;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32_full * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)K32_full * 8ul;
  __global const uchar* Wdb = W_down_exps + (ulong)eid * down_stride;
  __global const uint* Wdp1 = (__global const uint*)Wdb;
  __global const char* Wdp2 = (__global const char*)(Wdb + p1_bytes);
  __global const ushort* Wdp3 = (__global const ushort*)(Wdb + p1_bytes + p2_bytes);
  const uint sg_hi = sg >> 3, sg_lo = (sg & 7u) * 8u + lane;
  const float8 as0 = m16_load_sc8_lin(Mid_scale, m0, 0u, m_cnt);
  const float8 as1 = m16_load_sc8_lin(Mid_scale, m0, 8u, m_cnt);

  for (uint bi = 0u; bi < 4u; ++bi) {
    const uint nb = min((n0 >> 3) + bi, nb_cnt - 1u);
    float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f);
    for (uint kb0 = 0u; kb0 < K32_act; kb0 += 16u) {
      const uint k_cnt = min(16u, K32_act - kb0);
      for (uint s = 0u; s < k_cnt; ++s) {
        As[s][sg_hi][sg_lo] =
            (sg < m_cnt) ? Mid_i8[(ulong)(m0 + sg) * (ulong)K4_mid + (kb0 + s) * 8u + lane] : 0u;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      for (uint s = 0u; s < k_cnt; ++s) {
        const uint kb = kb0 + s;
        const int8 b = m16_unpack_iq4_raw_to_i8(
            intel_sub_group_block_read4(Wdp1 + ((ulong)nb * (ulong)K32_full + kb) * 32ul));
        const float f = u16_to_f32(Wdp3[soa_sg8_idx(nb, kb >> 3, kb256_full, lane)]) *
                        (float)Wdp2[soa_sg8_idx(nb, kb, K32_full, lane)];
        c0 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(
                     as_int8(intel_sub_group_block_read8(&As[s][0][0])), b, (int8)(0))),
                 f, c0);
        if (m_cnt > 8u) {
          c1 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(
                       as_int8(intel_sub_group_block_read8(&As[s][1][0])), b, (int8)(0))),
                   f, c1);
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    M16_STORE_OUT_8X8_F32(Out_f32, m0, 0u, m_cnt, n0 + bi * 8u + lane, N, c0, as0);
    if (m_cnt > 8u) M16_STORE_OUT_8X8_F32(Out_f32, m0, 8u, m_cnt, n0 + bi * 8u + lane, N, c1, as1);
  }
}
// END_V18_T04_MOE_PARTIAL_KERNELS

