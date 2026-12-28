// ARCJet v1.8 Ticket 04 — Strict TDD Host-Emulated OpenCL C Parity & VerifyDispatchPlan Tests:
//   Seam 1: FP16_XE router (+ W4_XE sym/asym, W8_XE, IQ4_XS_XE dense) small_m_matmul & wide
//           host-emulation parity across M = 1, 4, 5, 8 (+ M = 13 wide bit-identity) vs FP32 CPU
//           reference (max_err < 1e-4, 100% top-8 index match).
//   Seam 2: W4_XE(g32) symmetric + asymmetric HC + separate FP16_XE hc_inject fused
//           hc_down_silu_split_w4_{sym,asym}_g32_fp16inj & hc_up_mix_collapse_w4_{sym,asym}_g32
//           host-emulation parity across M = 1, 4, 5, 8 (+ M = 12) vs CPU reference (max_err < 1e-3).
//   Seam 3: V4 moe_swiglu_expert_union host-emulation parity for BOTH W4_XE(g32) (sym & asym) and
//           IQ4_XS_XE across M = 1, 4, 5, 7, 8 with APEX_FLOW ascending address-ordered union AND
//           partial I_active = 320 slice (I_gpu=320 + I_cpu=192 exact sum == monolithic I=512,
//           max_err < 1e-4), plus xe::gemm prefill MoE partial I_active = 320 at M = 8.
//   Seam 4: VerifyDispatchPlan unit tests across M = 1..16 asserting FP32/FP16_XE router NEVER
//           routes to matmul_f32 (kGemmPrefill), ARCJET_MTP_XMX_VERIFY defaults OFF, dense M <= 8
//           stays on coalesced SIMT, and moe_eu selects V4 (M <= 5) vs prefill (M >= 6).

#include "test_harness.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#include "arcjet/cpu_ops.h"
#include "arcjet/repack_xe.h"
#include "xe_gemm_i8.h"
#include "xe_mtp_dispatch.h"
#include "../xe_seq/cl_xmx_cpu_shim.h"

// Shared OpenCL device inline helpers mirrored for extracted kernel bodies.
inline float dot(float4 a, float4 b) {
  return std::fma(a.x, b.x, std::fma(a.y, b.y, std::fma(a.z, b.z, a.w * b.w)));
}
inline float u16_to_f32(ushort h) { return static_cast<float>(as_half(h)); }
inline ulong soa_sg8_idx(uint nb, uint kg, uint num_kg, uint lane) {
  return (static_cast<ulong>(nb) * static_cast<ulong>(num_kg) + static_cast<ulong>(kg)) * 8ul +
         static_cast<ulong>(lane);
}
inline float mtp_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float mtp_silu(float x) { return x * mtp_sigmoid(x); }
inline float mtp_sum_f4(float4 v) { return (v.x + v.y) + (v.z + v.w); }

inline float mtp_iq4_lookup_reg(uint q) {
  const uint lo = (q & 4u) ? 0xF6EADDCFu : 0xBFAD9881u;
  const uint hi = (q & 4u) ? 0x71594535u : 0x26190D01u;
  const uint word = (q & 8u) ? hi : lo;
  return static_cast<float>(static_cast<int8_t>((word >> ((q & 3u) << 3)) & 0xFFu));
}

inline void unpack_nib8_u4(uint wu, float4* qe, float4* qo) {
  *qe = convert_float4(as_uchar4(wu & 0x0F0F0F0Fu));
  *qo = convert_float4(as_uchar4((wu >> 4) & 0x0F0F0F0Fu));
}

inline void unpack_q5_8(uint wu, uint hb, float4* qe, float4* qo) {
  const uint lo_u = wu & 0x0F0F0F0Fu;
  const uint hi_u = (wu >> 4) & 0x0F0F0F0Fu;
  const uint he = ((hb & 0x01u) << 4) | ((hb & 0x04u) << 10) |
                  ((hb & 0x10u) << 16) | ((hb & 0x40u) << 22);
  const uint hb1 = hb >> 1;
  const uint ho = ((hb1 & 0x01u) << 4) | ((hb1 & 0x04u) << 10) |
                  ((hb1 & 0x10u) << 16) | ((hb1 & 0x40u) << 22);
  *qe = convert_float4(as_uchar4(lo_u | he));
  *qo = convert_float4(as_uchar4(hi_u | ho));
}

inline void unpack_q6_8(uint wu, uint c16, float4* qe, float4* qo) {
  const uint lo_u = wu & 0x0F0F0F0Fu;
  const uint hi_u = (wu >> 4) & 0x0F0F0F0Fu;
  const uint ce = ((c16 & 0x0003u) << 4) | ((c16 & 0x0030u) << 8) |
                  ((c16 & 0x0300u) << 12) | ((c16 & 0x3000u) << 16);
  const uint c_odd = c16 >> 2;
  const uint co = ((c_odd & 0x0003u) << 4) | ((c_odd & 0x0030u) << 8) |
                  ((c_odd & 0x0300u) << 12) | ((c_odd & 0x3000u) << 16);
  *qe = convert_float4(as_uchar4(lo_u | ce));
  *qo = convert_float4(as_uchar4(hi_u | co));
}

inline void unpack_iq4_8(uint wu, float4* q0, float4* q1) {
  *q0 = float4(mtp_iq4_lookup_reg(wu & 15u), mtp_iq4_lookup_reg((wu >> 4) & 15u),
               mtp_iq4_lookup_reg((wu >> 8) & 15u), mtp_iq4_lookup_reg((wu >> 12) & 15u));
  *q1 = float4(mtp_iq4_lookup_reg((wu >> 16) & 15u), mtp_iq4_lookup_reg((wu >> 20) & 15u),
               mtp_iq4_lookup_reg((wu >> 24) & 15u), mtp_iq4_lookup_reg(wu >> 28));
}

inline float dot_eo_pair(float4 qe, float4 qo, float4 xa, float4 xb) {
  const float4 xe = float4(xa.x, xa.z, xb.x, xb.z);
  const float4 xo = float4(xa.y, xa.w, xb.y, xb.w);
  return dot(qe, xe) + dot(qo, xo);
}

inline float4 mtp_v18_bcast_f4(float4 v, uint src_lane) {
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  float* dst = reinterpret_cast<float*>(cl_xmx::g_wg->slots[sg][lane].vec_i32);
  dst[0] = v.x;
  dst[1] = v.y;
  dst[2] = v.z;
  dst[3] = v.w;
  cl_xmx::g_wg->sg_barriers[sg].wait();
  const float* src = reinterpret_cast<const float*>(cl_xmx::g_wg->slots[sg][src_lane].vec_i32);
  const float4 out(src[0], src[1], src[2], src[3]);
  cl_xmx::g_wg->sg_barriers[sg].wait();
  return out;
}

// Helpers used by xe_gemm_moe_m16.cl partial kernels.
__constant char kValuesIQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

inline float8 m16_load_sc8_idx(const float* sc, const uint* stoks, uint m0, uint ro, uint m_cnt) {
  return float8((ro + 0u < m_cnt) ? sc[stoks[m0 + ro + 0u]] : 0.0f,
                (ro + 1u < m_cnt) ? sc[stoks[m0 + ro + 1u]] : 0.0f,
                (ro + 2u < m_cnt) ? sc[stoks[m0 + ro + 2u]] : 0.0f,
                (ro + 3u < m_cnt) ? sc[stoks[m0 + ro + 3u]] : 0.0f,
                (ro + 4u < m_cnt) ? sc[stoks[m0 + ro + 4u]] : 0.0f,
                (ro + 5u < m_cnt) ? sc[stoks[m0 + ro + 5u]] : 0.0f,
                (ro + 6u < m_cnt) ? sc[stoks[m0 + ro + 6u]] : 0.0f,
                (ro + 7u < m_cnt) ? sc[stoks[m0 + ro + 7u]] : 0.0f);
}

inline float8 m16_load_sc8_lin(const float* sc, uint m0, uint ro, uint m_cnt) {
  return float8((ro + 0u < m_cnt) ? sc[m0 + ro + 0u] : 0.0f,
                (ro + 1u < m_cnt) ? sc[m0 + ro + 1u] : 0.0f,
                (ro + 2u < m_cnt) ? sc[m0 + ro + 2u] : 0.0f,
                (ro + 3u < m_cnt) ? sc[m0 + ro + 3u] : 0.0f,
                (ro + 4u < m_cnt) ? sc[m0 + ro + 4u] : 0.0f,
                (ro + 5u < m_cnt) ? sc[m0 + ro + 5u] : 0.0f,
                (ro + 6u < m_cnt) ? sc[m0 + ro + 6u] : 0.0f,
                (ro + 7u < m_cnt) ? sc[m0 + ro + 7u] : 0.0f);
}

inline int m16_unpack_4nib_iq4_i8x4(uint nib16) {
  return as_int(char4(kValuesIQ4NL[(nib16 >> 0u) & 0xFu], kValuesIQ4NL[(nib16 >> 4u) & 0xFu],
                      kValuesIQ4NL[(nib16 >> 8u) & 0xFu], kValuesIQ4NL[(nib16 >> 12u) & 0xFu]));
}

inline int8 m16_unpack_iq4_raw_to_i8(uint4 w4) {
  return int8(m16_unpack_4nib_iq4_i8x4(w4.x & 0xFFFFu), m16_unpack_4nib_iq4_i8x4(w4.x >> 16),
              m16_unpack_4nib_iq4_i8x4(w4.y & 0xFFFFu), m16_unpack_4nib_iq4_i8x4(w4.y >> 16),
              m16_unpack_4nib_iq4_i8x4(w4.z & 0xFFFFu), m16_unpack_4nib_iq4_i8x4(w4.z >> 16),
              m16_unpack_4nib_iq4_i8x4(w4.w & 0xFFFFu), m16_unpack_4nib_iq4_i8x4(w4.w >> 16));
}

#define M16_STORE_OUT_8X8_F32(Out_f, m0, row_off, m_cnt, cn, N, cv, asc)                           \
  do {                                                                                             \
    if ((cn) < (N)) {                                                                              \
      const float8 _v = (cv) * (asc);                                                              \
      const uint _r0 = (row_off);                                                                  \
      float* _p = (Out_f) + (ulong)((m0) + _r0) * (ulong)(N) + (ulong)(cn);                        \
      if (_r0 + 0u < (m_cnt)) _p[0u * (N)] = _v.s0;                                                \
      if (_r0 + 1u < (m_cnt)) _p[1u * (N)] = _v.s1;                                                \
      if (_r0 + 2u < (m_cnt)) _p[2u * (N)] = _v.s2;                                                \
      if (_r0 + 3u < (m_cnt)) _p[3u * (N)] = _v.s3;                                                \
      if (_r0 + 4u < (m_cnt)) _p[4u * (N)] = _v.s4;                                                \
      if (_r0 + 5u < (m_cnt)) _p[5u * (N)] = _v.s5;                                                \
      if (_r0 + 6u < (m_cnt)) _p[6u * (N)] = _v.s6;                                                \
      if (_r0 + 7u < (m_cnt)) _p[7u * (N)] = _v.s7;                                                \
    }                                                                                              \
  } while (0)

#define _M16_ST_SLM_ROW(R, A0, A1)                                                                 \
  do {                                                                                             \
    const half _h0 = half(_v0_ok ? (A0) : 0.0f);                                                   \
    const half _h1 = half(_v1_ok ? (A1) : 0.0f);                                                   \
    if (_p0_ok) Mid_slm[(R)][_c0] = _h0;                                                           \
    if (_p1_ok) Mid_slm[(R)][_c1] = _h1;                                                           \
    const float _mx = sub_group_reduce_max(fmax(fabs(float(_h0)), fabs(float(_h1))));              \
    if (lane == 0u) Row_max[(R)][sg] = _mx;                                                        \
  } while (0)

#define M16_FUSED_SWIGLU_TO_MID_I8_EPILOGUE()                                                      \
  do {                                                                                             \
    const uint _c0 = n0 + lane, _c1 = n0 + 8u + lane;                                              \
    const uint _v0_ok = (_c0 < N) ? 1u : 0u;                                                       \
    const uint _v1_ok = (_c1 < N) ? 1u : 0u;                                                       \
    const uint _p0_ok = (_c0 < N_pad) ? 1u : 0u;                                                   \
    const uint _p1_ok = (_c1 < N_pad) ? 1u : 0u;                                                   \
    {                                                                                              \
      const float8 _as0 = m16_load_sc8_idx(X_scale, sorted_token_ids, m0, 0u, m_cnt);              \
      const float8 _g0 = g00 * _as0, _g1 = g01 * _as0;                                             \
      const float8 _s00 = (_g0 / (float8(1.0f) + exp(-_g0))) * (u00 * _as0);                       \
      const float8 _s01 = (_g1 / (float8(1.0f) + exp(-_g1))) * (u01 * _as0);                       \
      _M16_ST_SLM_ROW(0u, _s00.s0, _s01.s0); _M16_ST_SLM_ROW(1u, _s00.s1, _s01.s1);                \
      _M16_ST_SLM_ROW(2u, _s00.s2, _s01.s2); _M16_ST_SLM_ROW(3u, _s00.s3, _s01.s3);                \
      _M16_ST_SLM_ROW(4u, _s00.s4, _s01.s4); _M16_ST_SLM_ROW(5u, _s00.s5, _s01.s5);                \
      _M16_ST_SLM_ROW(6u, _s00.s6, _s01.s6); _M16_ST_SLM_ROW(7u, _s00.s7, _s01.s7);                \
    }                                                                                              \
    {                                                                                              \
      const float8 _as1 = m16_load_sc8_idx(X_scale, sorted_token_ids, m0, 8u, m_cnt);              \
      const float8 _g0 = g10 * _as1, _g1 = g11 * _as1;                                             \
      const float8 _s10 = (_g0 / (float8(1.0f) + exp(-_g0))) * (u10 * _as1);                       \
      const float8 _s11 = (_g1 / (float8(1.0f) + exp(-_g1))) * (u11 * _as1);                       \
      _M16_ST_SLM_ROW(8u, _s10.s0, _s11.s0);  _M16_ST_SLM_ROW(9u, _s10.s1, _s11.s1);               \
      _M16_ST_SLM_ROW(10u, _s10.s2, _s11.s2); _M16_ST_SLM_ROW(11u, _s10.s3, _s11.s3);              \
      _M16_ST_SLM_ROW(12u, _s10.s4, _s11.s4); _M16_ST_SLM_ROW(13u, _s10.s5, _s11.s5);              \
      _M16_ST_SLM_ROW(14u, _s10.s6, _s11.s6); _M16_ST_SLM_ROW(15u, _s10.s7, _s11.s7);              \
    }                                                                                              \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                  \
    if (l_row < m_cnt) {                                                                           \
      float _rmax = 0.0f;                                                                          \
      for (uint _i = 0u; _i < 4u; ++_i) _rmax = fmax(_rmax, Row_max[l_row][_i * 8u + lane]);       \
      _rmax = sub_group_reduce_max(_rmax);                                                         \
      if (l_half == 0u && lane == 0u) {                                                            \
        Mid_scale[m0 + l_row] = (_rmax > 0.0f) ? (_rmax * (1.0f / 127.0f)) : 0.0f;                 \
      }                                                                                            \
      const float _inv = (_rmax > 0.0f) ? (127.0f / _rmax) : 0.0f;                                 \
      const uint _n_pad4 = N_pad >> 2;                                                             \
      uint* _dst = Mid_i8 + (ulong)(m0 + l_row) * (ulong)_n_pad4;                                  \
      for (uint _k4 = l_half * 8u + lane; _k4 < _n_pad4; _k4 += 16u) {                             \
        const uint _b = _k4 << 2;                                                                  \
        const float4 _fv = float4(float(Mid_slm[l_row][_b + 0u]), float(Mid_slm[l_row][_b + 1u]),  \
                                  float(Mid_slm[l_row][_b + 2u]), float(Mid_slm[l_row][_b + 3u])); \
        _dst[_k4] = as_uint(convert_char4_sat_rte(_fv * _inv));                                    \
      }                                                                                            \
    }                                                                                              \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                  \
  } while (0)

#define OPT_LOAD_U32(p) (*(p))
#define OPT_LOAD_F32(p) (*(p))

#include "xe_mtp_v18_macros.h"
#include "v18_mtp_verify_kernels.inc"
#include "v18_prep_a_kernels.inc"
#include "v18_moe_sort_kernels.inc"
#include "v18_gemm_moe_partial_kernels.inc"

// Host-emulation wrappers for new v1.8 speed-optimization kernels (executing the exact shared
// production macros in xe_mtp_v18_macros.h with outermost static SLM matching extract_cl_kernel.py).
#define DEFINE_TEST_DENSE_M4_WRAPPER(NAME, MACRO_M4)                                               \
  static void NAME(const uchar* W, const float* A, float* C, uint M, uint N, uint K,               \
                   uint gs_shift, uint has_zp, uint k_par) {                                       \
    (void)gs_shift; (void)has_zp;                                                                  \
    static float red[16 * 4 * 8];                                                                  \
    if (get_local_size(0) > 128u) return;                                                          \
    const uint sg_id = get_sub_group_id();                                                         \
    const uint lane = get_sub_group_local_id();                                                    \
    const uint total_sgs = get_local_size(0) >> 3;                                                 \
    const uint nb_per_wg = total_sgs / k_par;                                                      \
    const uint local_nb = sg_id / k_par;                                                           \
    const uint k_slice = sg_id - local_nb * k_par;                                                 \
    const uint nb = get_group_id(0) * nb_per_wg + local_nb;                                        \
    const uint nb_cnt = (N + 7u) >> 3;                                                             \
    const uint n = nb * 8u + lane;                                                                 \
    const uint cnt = min(4u, M);                                                                   \
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;                                              \
    MACRO_M4;                                                                                      \
    MTP_V18_REDUCE_STORE_4(red, sg_id, lane, local_nb, k_slice, k_par, (nb < nb_cnt), n, N,        \
                           C, cnt, r0, r1, r2, r3);                                                \
  }

#define DEFINE_TEST_DENSE_M8_WIDE_WRAPPERS(TAG, MACRO_M8)                                          \
  static void mtp_small_m_matmul_##TAG##_v18(const uchar* W, const float* A, float* C,             \
                                             uint M, uint N, uint K, uint gs_shift, uint has_zp,   \
                                             uint k_par) {                                         \
    (void)gs_shift; (void)has_zp;                                                                  \
    static float red[16 * 4 * 8];                                                                  \
    if (get_local_size(0) > 128u) return;                                                          \
    const uint sg_id = get_sub_group_id();                                                         \
    const uint lane = get_sub_group_local_id();                                                    \
    const uint total_sgs = get_local_size(0) >> 3;                                                 \
    const uint nb_per_wg = total_sgs / k_par;                                                      \
    const uint local_nb = sg_id / k_par;                                                           \
    const uint k_slice = sg_id - local_nb * k_par;                                                 \
    const uint nb = get_group_id(0) * nb_per_wg + local_nb;                                        \
    const uint nb_cnt = (N + 7u) >> 3;                                                             \
    const uint n = nb * 8u + lane;                                                                 \
    const uint cnt = min(8u, M);                                                                   \
    const float* Ac = A;                                                                           \
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;                                              \
    float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;                                              \
    MACRO_M8;                                                                                      \
    MTP_V18_REDUCE_STORE_8(red, sg_id, lane, local_nb, k_slice, k_par, (nb < nb_cnt), n, N,        \
                           C, cnt, r0, r1, r2, r3, r4, r5, r6, r7);                                \
  }                                                                                                \
  static void mtp_small_m_matmul_wide_##TAG##_v18(const uchar* W, const float* A, float* C,        \
                                                  uint M, uint N, uint K, uint gs_shift,           \
                                                  uint has_zp, uint k_par) {                       \
    (void)gs_shift; (void)has_zp;                                                                  \
    static float red[16 * 4 * 8];                                                                  \
    if (get_local_size(0) > 128u) return;                                                          \
    const uint sg_id = get_sub_group_id();                                                         \
    const uint lane = get_sub_group_local_id();                                                    \
    const uint total_sgs = get_local_size(0) >> 3;                                                 \
    const uint nb_per_wg = total_sgs / k_par;                                                      \
    const uint local_nb = sg_id / k_par;                                                           \
    const uint k_slice = sg_id - local_nb * k_par;                                                 \
    const uint nb = get_group_id(0) * nb_per_wg + local_nb;                                        \
    const uint nb_cnt = (N + 7u) >> 3;                                                             \
    const uint n = nb * 8u + lane;                                                                 \
    for (uint j0 = 0u; j0 < M; j0 += 8u) {                                                         \
      const uint cnt = min(8u, M - j0);                                                            \
      const float* Ac = A + (ulong)j0 * (ulong)K;                                                  \
      float* Cc = C + (ulong)j0 * (ulong)N;                                                        \
      float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;                                            \
      float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;                                            \
      MACRO_M8;                                                                                    \
      MTP_V18_REDUCE_STORE_8(red, sg_id, lane, local_nb, k_slice, k_par, (nb < nb_cnt), n, N,      \
                             Cc, cnt, r0, r1, r2, r3, r4, r5, r6, r7);                             \
    }                                                                                              \
  }

DEFINE_TEST_DENSE_M4_WRAPPER(
    mtp_small_m_matmul_fp16_xe_m4_v18,
    MTP_V18_FP16_M4_BODY(W, A, cnt, nb_cnt, nb, lane, K, k_slice, k_par, r0, r1, r2, r3))
DEFINE_TEST_DENSE_M4_WRAPPER(
    mtp_small_m_matmul_w4_xe_m4_v18,
    MTP_V18_W4_M4_BODY(W, A, cnt, nb_cnt, nb, lane, K, gs_shift, has_zp, k_slice, k_par, r0, r1, r2, r3))
DEFINE_TEST_DENSE_M4_WRAPPER(
    mtp_small_m_matmul_w8_xe_m4_v18,
    MTP_V18_W8_M4_BODY(W, A, cnt, nb_cnt, nb, lane, K, gs_shift, k_slice, k_par, r0, r1, r2, r3))
DEFINE_TEST_DENSE_M4_WRAPPER(
    mtp_small_m_matmul_iq4_xs_xe_m4_v18,
    MTP_V18_IQ4_M4_BODY(W, A, cnt, nb_cnt, nb, lane, K, k_slice, k_par, r0, r1, r2, r3))
DEFINE_TEST_DENSE_M4_WRAPPER(
    mtp_small_m_matmul_q4_k_xe_m4_v18,
    MTP_V18_Q4K_M4_BODY(W, A, cnt, nb_cnt, nb, lane, K, k_slice, k_par, r0, r1, r2, r3))
DEFINE_TEST_DENSE_M4_WRAPPER(
    mtp_small_m_matmul_q5_k_xe_m4_v18,
    MTP_V18_Q5K_M4_BODY(W, A, cnt, nb_cnt, nb, lane, K, k_slice, k_par, r0, r1, r2, r3))
DEFINE_TEST_DENSE_M4_WRAPPER(
    mtp_small_m_matmul_q6_k_xe_m4_v18,
    MTP_V18_Q6K_M4_BODY(W, A, cnt, nb_cnt, nb, lane, K, k_slice, k_par, r0, r1, r2, r3))

DEFINE_TEST_DENSE_M8_WIDE_WRAPPERS(
    q4_k_xe,
    MTP_V18_Q4K_CHUNK8_BODY(W, Ac, cnt, nb_cnt, nb, lane, K, k_slice, k_par, r0, r1, r2, r3, r4, r5, r6, r7))
DEFINE_TEST_DENSE_M8_WIDE_WRAPPERS(
    q5_k_xe,
    MTP_V18_Q5K_CHUNK8_BODY(W, Ac, cnt, nb_cnt, nb, lane, K, k_slice, k_par, r0, r1, r2, r3, r4, r5, r6, r7))
DEFINE_TEST_DENSE_M8_WIDE_WRAPPERS(
    q6_k_xe,
    MTP_V18_Q6K_CHUNK8_BODY(W, Ac, cnt, nb_cnt, nb, lane, K, k_slice, k_par, r0, r1, r2, r3, r4, r5, r6, r7))

static void hc_down_silu_split_w4_asym_g32_fp16inj_m4(
    const uchar* W_down, const uchar* W_inject_fp16, const float* X, float* lo_out,
    float* inject_out, uint M, uint N_down, uint K, uint hc_lowrank, uint hc_count) {
  static float red[16 * 4 * 8];
  MTP_V18_HC_DOWN_M4_BODY(red, 1u);
}

static void hc_down_silu_split_w4_sym_g32_fp16inj_m4(
    const uchar* W_down, const uchar* W_inject_fp16, const float* X, float* lo_out,
    float* inject_out, uint M, uint N_down, uint K, uint hc_lowrank, uint hc_count) {
  static float red[16 * 4 * 8];
  MTP_V18_HC_DOWN_M4_BODY(red, 0u);
}

static void hc_down_silu_split_w8_g32_fp16inj_m4(
    const uchar* W_down, const uchar* W_inject_fp16, const float* X, float* lo_out,
    float* inject_out, uint M, uint N_down, uint K, uint hc_lowrank, uint hc_count) {
  static float red[16 * 4 * 8];
  MTP_V18_HC_DOWN_M4_BODY(red, 2u);
}

static void hc_down_silu_split_q5_k_xe_m4_v18(const uchar* W_down, const uchar* W_inject_fp16,
                                              const float* X, float* lo_out, float* inject_out,
                                              uint M, uint N_down, uint K,
                                              uint hc_lowrank, uint hc_count) {
  static float red[16 * 4 * 8];
  MTP_V18_HC_DOWN_M4_BODY(red, 3u);
}

static void hc_down_silu_split_q5_k_xe_v18(const uchar* W_down, const uchar* W_inject_fp16,
                                           const float* X, float* lo_out, float* inject_out,
                                           uint M, uint N_down, uint K,
                                           uint hc_lowrank, uint hc_count) {
  static float red[16 * 4 * 8];
  MTP_V18_HC_DOWN_BODY(red, 3u);
}

static void hc_up_mix_collapse_w4_asym_g32_m4(const uchar* W_up, const float* lo,
                                              const float* x_norm, float* mixed_out,
                                              uint M, uint D, uint K,
                                              uint hc_count, uint k_par) {
  static float red[32 * 4 * 8];
  MTP_V18_HC_UP_M4_BODY(red, 1u);
}

static void hc_up_mix_collapse_w4_sym_g32_m4(const uchar* W_up, const float* lo,
                                             const float* x_norm, float* mixed_out,
                                             uint M, uint D, uint K,
                                             uint hc_count, uint k_par) {
  static float red[32 * 4 * 8];
  MTP_V18_HC_UP_M4_BODY(red, 0u);
}

static void hc_up_mix_collapse_q5_k_xe_v18(const uchar* W_up, const float* lo,
                                           const float* x_norm, float* mixed_out,
                                           uint M, uint D, uint K,
                                           uint hc_count, uint k_par) {
  static float red[32 * 4 * 8];
  MTP_V18_HC_UP_BODY(red, 3u);
}

static void hc_up_mix_collapse_q6_k_xe_v18(const uchar* W_up, const float* lo,
                                           const float* x_norm, float* mixed_out,
                                           uint M, uint D, uint K,
                                           uint hc_count, uint k_par) {
  static float red[32 * 4 * 8];
  MTP_V18_HC_UP_BODY(red, 4u);
}

static void mtp_eu_gate_up_swiglu_q4_k_xe_v4_v18(
    const uchar* W_gate_exps, const uchar* W_up_exps, ulong gate_stride, ulong up_stride,
    const uint* unique_expert_ids, const uint* unique_pair_offsets, const uint* unique_pair_counts,
    const uint* sorted_token_ids, const uint* num_unique_dev, const float* X, float* mid_out,
    uint inter_active, uint inter_full, uint hidden_size, uint k_par) {
  static float red_g[32 * 8];
  static float red_u[32 * 8];
  MTP_V18_EU_GU_Q4K_V4_KERNEL_BODY(red_g, red_u);
}

static void mtp_eu_down_q4_k_xe_v4_v18(
    const uchar* W_down_exps, ulong down_stride,
    const uint* unique_expert_ids, const uint* unique_pair_offsets, const uint* unique_pair_counts,
    const uint* num_unique_dev, const float* mid_in, float* exp_out,
    uint hidden_size, uint inter_active, uint inter_full, uint k_par) {
  static float red[32 * 8];
  MTP_V18_EU_DN_Q4K_V4_KERNEL_BODY(red);
}

namespace {

std::vector<float> rand_f32(size_t n, uint32_t seed, float lo = -0.6f, float hi = 0.6f) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<float> v(n);
  for (auto& x : v) x = dist(rng);
  return v;
}

// Quantize FP32 router weights with FP16-representable values (matching BF16->FP16 lossless router
// provenance with zero subnormal underflow) and well-separated row norms so top-8 is never on a
// tie boundary.
std::vector<float> make_fp16_exact_router_weights(uint32_t N, uint32_t K, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-0.45f, 0.45f);
  std::vector<float> w(static_cast<size_t>(N) * K);
  for (uint32_t r = 0; r < N; ++r) {
    const float row_gain = 0.6f + 0.8f * static_cast<float>((r * 37u) % N) / static_cast<float>(N);
    for (uint32_t c = 0; c < K; ++c) {
      const uint16_t h = arcjet::cpu::fp32_to_fp16(dist(rng) * row_gain);
      w[static_cast<size_t>(r) * K + c] = arcjet::cpu::fp16_to_fp32(h);
    }
  }
  return w;
}

void pack_w4_matrix(uint32_t N, uint32_t K, uint16_t gs, bool has_zp, uint32_t seed,
                    std::vector<uint8_t>& packed, std::vector<float>& deq_ref) {
  const uint32_t k_pad = ((K + gs - 1u) / gs) * gs;
  const uint32_t ng = k_pad / gs;
  std::mt19937 rng(seed);
  std::vector<uint8_t> nibs(static_cast<size_t>(N) * K);
  std::vector<uint16_t> sc(static_cast<size_t>(N) * ng);
  std::vector<uint16_t> zp(static_cast<size_t>(N) * ng, 0u);
  for (auto& v : nibs) v = static_cast<uint8_t>(rng() & 0xFu);
  for (auto& s : sc) {
    s = arcjet::cpu::fp32_to_fp16(0.004f * (1.0f + static_cast<float>(rng() % 6u)));
  }
  if (has_zp) {
    for (auto& z : zp) {
      const float zf = -0.02f + 0.01f * static_cast<float>(rng() % 9u);
      z = arcjet::cpu::fp32_to_fp16(zf);
    }
  }
  packed.assign(arcjet::cpu::w4_xe_bytes(N, K, gs, has_zp), 0u);
  arcjet::cpu::pack_w4_xe(nibs.data(), sc.data(), has_zp ? zp.data() : nullptr, packed.data(), N,
                          K, gs);
  deq_ref.assign(static_cast<size_t>(N) * K, 0.0f);
  arcjet::cpu::dequant_w4_xe(packed.data(), deq_ref.data(), N, K, gs, has_zp);
}

void pack_iq4_xs_matrix(uint32_t N, uint32_t K, uint32_t seed, std::vector<uint8_t>& packed,
                        std::vector<float>& deq_ref) {
  // K must be a multiple of 256 for GGUF IQ4_XS super-blocks (136 bytes per 256 elements).
  // Use strictly normal FP16 super-scales (d >= 7e-5 > 6.10e-5 normal threshold) and signed
  // sub-scales ls in [28..36] (ls_off in [-4..+4]) so weights lie in realistic [-0.11, +0.11].
  if ((K % 256u) != 0u) std::abort();
  const size_t sb_per_row = K / 256u;
  std::mt19937 rng(seed);
  std::vector<uint8_t> gguf(static_cast<size_t>(N) * sb_per_row * 136u, 0u);
  for (size_t blk_idx = 0; blk_idx < static_cast<size_t>(N) * sb_per_row; ++blk_idx) {
    uint8_t* blk = gguf.data() + blk_idx * 136u;
    const uint16_t dh = arcjet::cpu::fp32_to_fp16(0.00007f * (1.0f + static_cast<float>(rng() % 3u)));
    std::memcpy(blk, &dh, sizeof(uint16_t));
    uint16_t sh = 0u;
    for (int ib = 0; ib < 8; ++ib) {
      uint32_t ls = 28u + (rng() % 9u);  // [28..36] -> ls - 32 in [-4..+4]
      if (ls == 32u) ls = 33u;           // keep sub-blocks non-zero
      const uint8_t lo4 = static_cast<uint8_t>(ls & 0xFu);
      const uint16_t hi2 = static_cast<uint16_t>((ls >> 4) & 0x3u);
      if ((ib & 1) == 0) {
        blk[4 + (ib >> 1)] = lo4;
      } else {
        blk[4 + (ib >> 1)] |= static_cast<uint8_t>(lo4 << 4);
      }
      sh |= static_cast<uint16_t>(hi2 << (2 * ib));
    }
    std::memcpy(blk + 2, &sh, sizeof(uint16_t));
    for (int i = 0; i < 128; ++i) blk[8 + i] = static_cast<uint8_t>(rng() & 0xFFu);
  }
  packed.assign(arcjet::cpu::iq4_xs_xe_bytes(N, K), 0u);
  arcjet::cpu::pack_iq4_xs_xe_from_gguf(gguf.data(), packed.data(), N, K);
  deq_ref.assign(static_cast<size_t>(N) * K, 0.0f);
  arcjet::cpu::dequant_iq4_xs_xe(packed.data(), deq_ref.data(), N, K);
}

void pack_q4_k_matrix(uint32_t N, uint32_t K, uint32_t seed, std::vector<uint8_t>& packed,
                      std::vector<float>& deq_ref) {
  const size_t sb_per_row = (K + 255u) / 256u;
  std::mt19937 rng(seed);
  std::vector<uint8_t> gguf(static_cast<size_t>(N) * sb_per_row * 144u, 0u);
  for (size_t blk_idx = 0; blk_idx < static_cast<size_t>(N) * sb_per_row; ++blk_idx) {
    uint8_t* blk = gguf.data() + blk_idx * 144u;
    const uint16_t dh = arcjet::cpu::fp32_to_fp16(0.00025f * (1.0f + static_cast<float>(rng() % 3u)));
    const uint16_t dm = arcjet::cpu::fp32_to_fp16(0.00020f * (1.0f + static_cast<float>(rng() % 3u)));
    std::memcpy(blk, &dh, 2u);
    std::memcpy(blk + 2, &dm, 2u);
    for (int i = 0; i < 12; ++i) blk[4 + i] = static_cast<uint8_t>(rng() & 0x3Fu);
    for (int i = 0; i < 128; ++i) blk[16 + i] = static_cast<uint8_t>(rng() & 0xFFu);
  }
  packed.assign(arcjet::cpu::q4_k_xe_bytes(N, K), 0u);
  arcjet::cpu::pack_q4_k_xe_from_gguf(gguf.data(), packed.data(), N, K);
  deq_ref.assign(static_cast<size_t>(N) * K, 0.0f);
  arcjet::cpu::dequant_q4_k_xe(packed.data(), deq_ref.data(), N, K);
}

void pack_q5_k_matrix(uint32_t N, uint32_t K, uint32_t seed, std::vector<uint8_t>& packed,
                      std::vector<float>& deq_ref) {
  const size_t sb_per_row = (K + 255u) / 256u;
  std::mt19937 rng(seed);
  std::vector<uint8_t> gguf(static_cast<size_t>(N) * sb_per_row * 176u, 0u);
  for (size_t blk_idx = 0; blk_idx < static_cast<size_t>(N) * sb_per_row; ++blk_idx) {
    uint8_t* blk = gguf.data() + blk_idx * 176u;
    const uint16_t dh = arcjet::cpu::fp32_to_fp16(0.0005f * (1.0f + static_cast<float>(rng() % 4u)));
    const uint16_t dm = arcjet::cpu::fp32_to_fp16(0.0004f * (1.0f + static_cast<float>(rng() % 4u)));
    std::memcpy(blk, &dh, 2u);
    std::memcpy(blk + 2, &dm, 2u);
    for (int i = 0; i < 12; ++i) blk[4 + i] = static_cast<uint8_t>(rng() & 0x3Fu);
    for (int i = 0; i < 32; ++i) blk[16 + i] = static_cast<uint8_t>(rng() & 0xFFu);
    for (int i = 0; i < 128; ++i) blk[48 + i] = static_cast<uint8_t>(rng() & 0xFFu);
  }
  packed.assign(arcjet::cpu::q5_k_xe_bytes(N, K), 0u);
  arcjet::cpu::pack_q5_k_xe_from_gguf(gguf.data(), packed.data(), N, K);
  deq_ref.assign(static_cast<size_t>(N) * K, 0.0f);
  arcjet::cpu::dequant_q5_k_xe(packed.data(), deq_ref.data(), N, K);
}

void pack_q6_k_matrix(uint32_t N, uint32_t K, uint32_t seed, std::vector<uint8_t>& packed,
                      std::vector<float>& deq_ref) {
  const size_t sb_per_row = (K + 255u) / 256u;
  std::mt19937 rng(seed);
  std::vector<uint8_t> gguf(static_cast<size_t>(N) * sb_per_row * 210u, 0u);
  for (size_t blk_idx = 0; blk_idx < static_cast<size_t>(N) * sb_per_row; ++blk_idx) {
    uint8_t* blk = gguf.data() + blk_idx * 210u;
    for (int i = 0; i < 128; ++i) blk[i] = static_cast<uint8_t>(rng() & 0xFFu);
    for (int i = 0; i < 64; ++i) blk[128 + i] = static_cast<uint8_t>(rng() & 0xFFu);
    for (int i = 0; i < 16; ++i) {
      const int sc = static_cast<int>(rng() % 13u) - 6;
      blk[192 + i] = static_cast<uint8_t>(static_cast<int8_t>(sc == 0 ? 1 : sc));
    }
    const uint16_t dh = arcjet::cpu::fp32_to_fp16(0.0012f * (1.0f + static_cast<float>(rng() % 4u)));
    std::memcpy(blk + 208, &dh, 2u);
  }
  packed.assign(arcjet::cpu::q6_k_xe_bytes(N, K), 0u);
  arcjet::cpu::pack_q6_k_xe_from_gguf(gguf.data(), packed.data(), N, K);
  deq_ref.assign(static_cast<size_t>(N) * K, 0.0f);
  arcjet::cpu::dequant_q6_k_xe(packed.data(), deq_ref.data(), N, K);
}

void pack_fp16_matrix(const std::vector<float>& src, uint32_t N, uint32_t K,
                      std::vector<uint8_t>& packed, std::vector<float>& deq_ref) {
  auto r = arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::FP16_XE, 0u, N, K, src.data(),
                                            packed);
  if (!r.ok()) std::abort();
  deq_ref.assign(static_cast<size_t>(N) * K, 0.0f);
  arcjet::cpu::dequant_fp16_xe(packed.data(), deq_ref.data(), N, K);
}

std::vector<float> cpu_gemm_f32_ref(const std::vector<float>& A, const std::vector<float>& W,
                                    uint32_t M, uint32_t N, uint32_t K) {
  std::vector<float> C(static_cast<size_t>(M) * N, 0.0f);
  for (uint32_t m = 0; m < M; ++m) {
    for (uint32_t n = 0; n < N; ++n) {
      double acc = 0.0;
      for (uint32_t k = 0; k < K; ++k) {
        acc += static_cast<double>(A[static_cast<size_t>(m) * K + k]) *
               static_cast<double>(W[static_cast<size_t>(n) * K + k]);
      }
      C[static_cast<size_t>(m) * N + n] = static_cast<float>(acc);
    }
  }
  return C;
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  double mx = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    mx = std::max(mx, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
  }
  return mx;
}

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
  double dot_ab = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    dot_ab += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  return (na > 0.0 && nb > 0.0) ? (dot_ab / std::sqrt(na * nb)) : 1.0;
}

std::vector<uint32_t> topk_indices(const float* logits, uint32_t N, uint32_t top_k) {
  std::vector<uint32_t> idx(N);
  std::iota(idx.begin(), idx.end(), 0u);
  std::partial_sort(idx.begin(), idx.begin() + top_k, idx.end(), [&](uint32_t a, uint32_t b) {
    if (logits[a] != logits[b]) return logits[a] > logits[b];
    return a < b;
  });
  idx.resize(top_k);
  return idx;
}

// Reference CPU MoE SwiGLU over intermediate channel slice [i_begin, i_end).
std::vector<float> cpu_moe_swiglu_slice_ref(const std::vector<float>& X,
                                            const std::vector<float>& Wg_deq,
                                            const std::vector<float>& Wu_deq,
                                            const std::vector<float>& Wd_deq,
                                            const std::vector<uint32_t>& eids,
                                            const std::vector<float>& ewts,
                                            uint32_t M,
                                            uint32_t top_k,
                                            uint32_t D,
                                            uint32_t I_full,
                                            uint32_t i_begin,
                                            uint32_t i_end) {
  std::vector<float> Y(static_cast<size_t>(M) * D, 0.0f);
  const size_t exp_gu_elems = static_cast<size_t>(I_full) * D;
  const size_t exp_dn_elems = static_cast<size_t>(D) * I_full;
  std::vector<float> mid(i_end - i_begin, 0.0f);
  for (uint32_t m = 0; m < M; ++m) {
    const float* xm = X.data() + static_cast<size_t>(m) * D;
    for (uint32_t s = 0; s < top_k; ++s) {
      const uint32_t e = eids[static_cast<size_t>(m) * top_k + s];
      const float wt = ewts[static_cast<size_t>(m) * top_k + s];
      const float* wg = Wg_deq.data() + static_cast<size_t>(e) * exp_gu_elems;
      const float* wu = Wu_deq.data() + static_cast<size_t>(e) * exp_gu_elems;
      const float* wd = Wd_deq.data() + static_cast<size_t>(e) * exp_dn_elems;
      for (uint32_t i = i_begin; i < i_end; ++i) {
        double g = 0.0;
        double u = 0.0;
        for (uint32_t d = 0; d < D; ++d) {
          g += static_cast<double>(wg[static_cast<size_t>(i) * D + d]) * xm[d];
          u += static_cast<double>(wu[static_cast<size_t>(i) * D + d]) * xm[d];
        }
        const float gf = static_cast<float>(g);
        const float uf = static_cast<float>(u);
        mid[i - i_begin] = (gf / (1.0f + std::exp(-gf))) * uf;
      }
      for (uint32_t d = 0; d < D; ++d) {
        double acc = 0.0;
        for (uint32_t i = i_begin; i < i_end; ++i) {
          acc += static_cast<double>(wd[static_cast<size_t>(d) * I_full + i]) * mid[i - i_begin];
        }
        Y[static_cast<size_t>(m) * D + d] += wt * static_cast<float>(acc);
      }
    }
  }
  return Y;
}

}  // namespace

// ============================================================================
// Seam 1: FP16_XE Router (+ W4_XE sym/asym, W8_XE, IQ4_XS_XE Dense) small_m_matmul
//         Host-Emulation Parity (M = 1, 4, 5, 8) & Wide Bit-Identity (M = 13)
// ============================================================================
ARCJET_TEST(v18_seam1_fp16_xe_router_and_dense_small_m_parity) {
  // Verify exact production SmallMVerifyGeometry contracts first.
  {
    uint8_t dummy = 0u;
    const arcjet::xe::QuantMatrixView w_rtr{&dummy, arcjet::ArcjetDType::FP16_XE, 256u, 2048u, 0u,
                                            false, 0u};
    const auto g_rtr = arcjet::xe::mtp::small_m_verify_geometry(w_rtr);
    ASSERT_EQ(g_rtr.local_x, 128u);
    ASSERT_EQ(g_rtr.k_par, 16u);
    ASSERT_EQ(g_rtr.groups_x, 32u);
  }

  struct RouterShape {
    uint32_t N;
    uint32_t K;
    uint32_t local_x;
    uint32_t k_par;
  };
  // {256, 128}: 256-expert router shape with k_par=2 multi-SG SLM reduction (local_x=32 -> 4 SGs);
  // {64, 64}: k_par=1 zero-SLM direct-store fast path;
  // {72, 100}: non-multiple-of-16 N and K tails with k_par=2.
  const RouterShape r_shapes[] = {{256u, 128u, 32u, 2u}, {64u, 64u, 32u, 1u}, {72u, 100u, 32u, 2u}};
  const uint32_t batch_ms[] = {1u, 4u, 5u, 8u};

  for (const auto& sh : r_shapes) {
    const auto w_f32 = make_fp16_exact_router_weights(sh.N, sh.K, 8101u + sh.N + sh.K);
    std::vector<uint8_t> w_pack;
    std::vector<float> w_deq;
    pack_fp16_matrix(w_f32, sh.N, sh.K, w_pack, w_deq);
    const uint32_t nb_cnt = (sh.N + 7u) >> 3;
    const uint32_t nb_per_wg = (sh.local_x >> 3) / sh.k_par;
    const uint32_t gx = (nb_cnt + nb_per_wg - 1u) / nb_per_wg;

    for (uint32_t M : batch_ms) {
      const auto A = rand_f32(static_cast<size_t>(M) * sh.K, 8200u + M * 13u + sh.K, -0.5f, 0.5f);
      const auto C_ref = cpu_gemm_f32_ref(A, w_f32, M, sh.N, sh.K);
      std::vector<float> C_got(static_cast<size_t>(M) * sh.N, -777.0f);

      cl_xmx::launch_nd(gx, 1u, sh.local_x, 8u, [&] {
        mtp_small_m_matmul_fp16_xe_v18(w_pack.data(), A.data(), C_got.data(), M, sh.N, sh.K, 0u,
                                       0u, sh.k_par);
      });

      const double err = max_abs_diff(C_ref, C_got);
      ASSERT_TRUE(err < 1e-4);

      // 100% exact top-8 expert index match across all M tokens!
      for (uint32_t m = 0; m < M; ++m) {
        const auto top_ref = topk_indices(C_ref.data() + static_cast<size_t>(m) * sh.N, sh.N, 8u);
        const auto top_got = topk_indices(C_got.data() + static_cast<size_t>(m) * sh.N, sh.N, 8u);
        ASSERT_EQ(top_ref.size(), top_got.size());
        for (uint32_t k = 0; k < 8u; ++k) {
          ASSERT_EQ(top_ref[k], top_got[k]);
        }
      }
    }

    // Wide M = 13 bit-identity check (wide single-launch == chunked-8 host loop bit-for-bit).
    {
      constexpr uint32_t M_wide = 13u;
      const auto A = rand_f32(static_cast<size_t>(M_wide) * sh.K, 8299u + sh.N);
      std::vector<float> C_chunk(static_cast<size_t>(M_wide) * sh.N, -1.0f);
      std::vector<float> C_wide(static_cast<size_t>(M_wide) * sh.N, -2.0f);
      for (uint32_t j0 = 0; j0 < M_wide; j0 += 8u) {
        const uint32_t cnt = std::min(8u, M_wide - j0);
        cl_xmx::launch_nd(gx, 1u, sh.local_x, 8u, [&] {
          mtp_small_m_matmul_fp16_xe_v18(w_pack.data(), A.data() + static_cast<size_t>(j0) * sh.K,
                                         C_chunk.data() + static_cast<size_t>(j0) * sh.N, cnt,
                                         sh.N, sh.K, 0u, 0u, sh.k_par);
        });
      }
      cl_xmx::launch_nd(gx, 1u, sh.local_x, 8u, [&] {
        mtp_small_m_matmul_wide_fp16_xe_v18(w_pack.data(), A.data(), C_wide.data(), M_wide, sh.N,
                                            sh.K, 0u, 0u, sh.k_par);
      });
      ASSERT_EQ(std::memcmp(C_chunk.data(), C_wide.data(), C_wide.size() * sizeof(float)), 0);
    }
  }

  // Dense quantized formats (W4_XE sym & asym g32, W8_XE g32, IQ4_XS_XE) across M = 1, 4, 5, 8
  {
    constexpr uint32_t N = 40u;   // hits N % 16 != 0 tail
    constexpr uint32_t K = 256u;  // exact 256 super-block for IQ4_XS_XE
    constexpr uint32_t lx = 32u;  // 4 subgroups: nb_per_wg = 2, k_par = 2
    constexpr uint32_t kp = 2u;
    constexpr uint32_t gx = 3u;   // covers 5 nb blocks with tail nb guard
    for (int mode = 0; mode < 4; ++mode) {
      std::vector<uint8_t> w_pack;
      std::vector<float> w_deq;
      arcjet::ArcjetDType dt = arcjet::ArcjetDType::W4_XE;
      bool has_zp = false;
      if (mode == 0 || mode == 1) {
        dt = arcjet::ArcjetDType::W4_XE;
        has_zp = (mode == 1);
        pack_w4_matrix(N, K, 32u, has_zp, 8300u + static_cast<uint32_t>(mode), w_pack, w_deq);
      } else if (mode == 2) {
        dt = arcjet::ArcjetDType::W8_XE;
        const auto src = rand_f32(static_cast<size_t>(N) * K, 8310u);
        ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(dt, 32u, N, K, src.data(), w_pack).ok());
        w_deq.assign(static_cast<size_t>(N) * K, 0.0f);
        arcjet::cpu::dequant_w8_xe(w_pack.data(), w_deq.data(), N, K, 32u);
      } else {
        dt = arcjet::ArcjetDType::IQ4_XS_XE;
        pack_iq4_xs_matrix(N, K, 8320u, w_pack, w_deq);
      }
      const uint32_t hz = has_zp ? 1u : 0u;

      for (uint32_t M : batch_ms) {
        const auto A = rand_f32(static_cast<size_t>(M) * K, 8400u + M * 7u + static_cast<uint32_t>(mode));
        const auto C_ref = cpu_gemm_f32_ref(A, w_deq, M, N, K);
        std::vector<float> C_got(static_cast<size_t>(M) * N, -999.0f);
        cl_xmx::launch_nd(gx, 1u, lx, 8u, [&] {
          if (dt == arcjet::ArcjetDType::W4_XE) {
            mtp_small_m_matmul_w4_xe_v18(w_pack.data(), A.data(), C_got.data(), M, N, K, 0u, hz,
                                         kp);
          } else if (dt == arcjet::ArcjetDType::W8_XE) {
            mtp_small_m_matmul_w8_xe_v18(w_pack.data(), A.data(), C_got.data(), M, N, K, 0u, 0u,
                                         kp);
          } else {
            mtp_small_m_matmul_iq4_xs_xe_v18(w_pack.data(), A.data(), C_got.data(), M, N, K, 0u,
                                             0u, kp);
          }
        });
        ASSERT_TRUE(max_abs_diff(C_ref, C_got) < 1e-4);
      }
    }
  }
}

// ============================================================================
// Seam 2: W4_XE(g32) Symmetric + Asymmetric HC + Separate FP16_XE hc_inject
//         Fused Kernels Parity (M = 1, 4, 5, 8, 12) vs CPU Reference (< 1e-3)
// ============================================================================
ARCJET_TEST(v18_seam2_w4_g32_sym_and_asym_hc_with_fp16_inject_parity) {
  constexpr uint32_t HC = 4u;
  constexpr uint32_t D = 64u;
  constexpr uint32_t FLAT = HC * D;  // 256 (k_par = 4 on hc_down)
  constexpr uint32_t LR = 64u;       // k_par = 2 on hc_up
  const uint32_t batch_ms[] = {1u, 4u, 5u, 8u, 12u};

  for (bool has_zp : {false, true}) {
    std::vector<uint8_t> w_down_pack, w_up_pack, w_inj_pack;
    std::vector<float> w_down_deq, w_up_deq, w_inj_deq;
    pack_w4_matrix(LR, FLAT, 32u, has_zp, has_zp ? 9101u : 9100u, w_down_pack, w_down_deq);
    pack_w4_matrix(FLAT, LR, 32u, has_zp, has_zp ? 9201u : 9200u, w_up_pack, w_up_deq);
    const auto w_inj_src = rand_f32(static_cast<size_t>(HC) * FLAT, 9300u, -0.35f, 0.35f);
    pack_fp16_matrix(w_inj_src, HC, FLAT, w_inj_pack, w_inj_deq);

    const auto dn_geo =
        arcjet::xe::mtp::hc_down_w4_g32_fp16inj_geometry(LR, FLAT, LR, HC, /*separate_fp16_inject=*/true);
    const auto up_geo = arcjet::xe::mtp::hc_up_w4_g32_geometry(D, LR, HC);

    for (uint32_t M : batch_ms) {
      const auto x_norm = rand_f32(static_cast<size_t>(M) * FLAT, 9400u + M * 19u + (has_zp ? 1u : 0u));

      // Exact CPU FP32 reference:
      //   lo_ref[m, r]     = silu((x_norm[m] @ w_down_deq[r]) / HC)
      //   inject_ref[m, s] = (x_norm[m] @ w_inj_deq[s]) / HC
      //   mixed_ref[m, d]  = (1 / HC) * sum_{s=0..HC-1} x_norm[m, s*D + d] * sigmoid(lo_ref[m] @ w_up_deq[s*D + d])
      const auto raw_down = cpu_gemm_f32_ref(x_norm, w_down_deq, M, LR, FLAT);
      const auto raw_inj = cpu_gemm_f32_ref(x_norm, w_inj_deq, M, HC, FLAT);
      const float inv_hc = 1.0f / static_cast<float>(HC);

      std::vector<float> lo_ref(static_cast<size_t>(M) * LR);
      std::vector<float> inj_ref(static_cast<size_t>(M) * HC);
      for (size_t i = 0; i < lo_ref.size(); ++i) {
        const float v = raw_down[i] * inv_hc;
        lo_ref[i] = v / (1.0f + std::exp(-v));
      }
      for (size_t i = 0; i < inj_ref.size(); ++i) {
        inj_ref[i] = raw_inj[i] * inv_hc;
      }
      const auto gate_ref = cpu_gemm_f32_ref(lo_ref, w_up_deq, M, FLAT, LR);
      std::vector<float> mixed_ref(static_cast<size_t>(M) * D, 0.0f);
      for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t d = 0; d < D; ++d) {
          double acc = 0.0;
          for (uint32_t s = 0; s < HC; ++s) {
            const float gv = gate_ref[static_cast<size_t>(m) * FLAT + s * D + d];
            const float sig = 1.0f / (1.0f + std::exp(-gv));
            acc += static_cast<double>(x_norm[static_cast<size_t>(m) * FLAT + s * D + d]) * sig;
          }
          mixed_ref[static_cast<size_t>(m) * D + d] = static_cast<float>(acc) * inv_hc;
        }
      }

      std::vector<float> lo_got(lo_ref.size(), -555.0f);
      std::vector<float> inj_got(inj_ref.size(), -555.0f);
      std::vector<float> mixed_got(mixed_ref.size(), -555.0f);

      cl_xmx::launch_nd(dn_geo.groups_x, 1u, dn_geo.local_x, 8u, [&] {
        if (has_zp) {
          hc_down_silu_split_w4_asym_g32_fp16inj(w_down_pack.data(), w_inj_pack.data(),
                                                 x_norm.data(), lo_got.data(), inj_got.data(), M,
                                                 LR, FLAT, LR, HC);
        } else {
          hc_down_silu_split_w4_sym_g32_fp16inj(w_down_pack.data(), w_inj_pack.data(),
                                                x_norm.data(), lo_got.data(), inj_got.data(), M, LR,
                                                FLAT, LR, HC);
        }
      });

      cl_xmx::launch_nd(up_geo.groups_x, 1u, up_geo.local_x, 8u, [&] {
        if (has_zp) {
          hc_up_mix_collapse_w4_asym_g32(w_up_pack.data(), lo_got.data(), x_norm.data(),
                                         mixed_got.data(), M, D, LR, HC, up_geo.k_par);
        } else {
          hc_up_mix_collapse_w4_sym_g32(w_up_pack.data(), lo_got.data(), x_norm.data(),
                                        mixed_got.data(), M, D, LR, HC, up_geo.k_par);
        }
      });

      ASSERT_TRUE(max_abs_diff(lo_ref, lo_got) < 1e-3);
      ASSERT_TRUE(max_abs_diff(inj_ref, inj_got) < 1e-3);
      ASSERT_TRUE(max_abs_diff(mixed_ref, mixed_got) < 1e-3);
    }
  }
}

// ============================================================================
// Seam 3: V4 moe_swiglu_expert_union (W4_XE sym/asym & IQ4_XS_XE) across
//         M = 1, 4, 5, 7, 8 + APEX_FLOW Ascending Address-Ordered Union +
//         Partial I_active = 320 + I_cpu = 192 == Monolithic I = 512 (< 1e-4)
// ============================================================================
ARCJET_TEST(v18_seam3_v4_moe_address_order_and_partial_i320_split) {
  constexpr uint32_t kNumExpertsFull = 256u;
  constexpr uint32_t kTopK = 8u;
  const uint32_t batch_ms[] = {1u, 4u, 5u, 7u, 8u};

  // 3A. APEX_FLOW ascending expert-ID / memory-address ordering across 256 experts (M = 1,4,5,7,8).
  for (uint32_t M : batch_ms) {
    std::mt19937 rng(10100u + M);
    std::vector<uint32_t> eids(static_cast<size_t>(M) * kTopK);
    for (uint32_t m = 0; m < M; ++m) {
      // Deliberately assign descending/scrambled unique expert IDs per token!
      std::vector<uint32_t> pool(kNumExpertsFull);
      std::iota(pool.begin(), pool.end(), 0u);
      std::shuffle(pool.begin(), pool.end(), rng);
      for (uint32_t s = 0; s < kTopK; ++s) {
        eids[static_cast<size_t>(m) * kTopK + s] = pool[s];
      }
    }

    const uint32_t P = M * kTopK;
    std::vector<uint32_t> u_eids(P, 999u), u_offs(P, 0u), u_cnts(P, 0u), s_toks(P, 0u),
        inv_pos(P, 0u);
    uint32_t num_uniq = 0u;
    cl_xmx::launch_nd(1u, 1u, 256u, 16u, [&] {
      mtp_moe_build_expert_union_v18_kernel(eids.data(), M, kTopK, kNumExpertsFull, u_eids.data(),
                                            u_offs.data(), u_cnts.data(), s_toks.data(),
                                            inv_pos.data(), &num_uniq);
    });

    ASSERT_TRUE(num_uniq >= kTopK && num_uniq <= P);
    uint32_t sum_cnt = 0u;
    for (uint32_t u = 0; u < num_uniq; ++u) {
      if (u > 0u) {
        // Strictly ascending expert ID == monotonically ascending physical address e * stride!
        ASSERT_TRUE(u_eids[u - 1u] < u_eids[u]);
      }
      ASSERT_EQ(u_offs[u], sum_cnt);
      ASSERT_TRUE(u_cnts[u] >= 1u);
      sum_cnt += u_cnts[u];
    }
    ASSERT_EQ(sum_cnt, P);
    for (uint32_t p = 0; p < P; ++p) {
      ASSERT_TRUE(inv_pos[p] < P);
      ASSERT_EQ(s_toks[inv_pos[p]], p / kTopK);
    }
  }

  // 3B. Full V4 MoE + Heterogeneous I_gpu=320 + I_cpu=192 == Monolithic I=512 Parity
  //     for W4_XE(g32, sym), W4_XE(g32, asym), and IQ4_XS_XE across M = 1, 4, 5, 7, 8!
  constexpr uint32_t kTopKV4 = 2u;
  constexpr uint32_t kNumExperts = 4u;
  constexpr uint32_t I_full = 512u;
  constexpr uint32_t I_gpu = 320u;

  for (int dtype_mode = 0; dtype_mode < 3; ++dtype_mode) {
    const bool is_iq4 = (dtype_mode == 2);
    const bool has_zp = (dtype_mode == 1);
    const uint32_t hz = has_zp ? 1u : 0u;
    const uint32_t D = is_iq4 ? 256u : 64u;

    const uint64_t g_stride_full =
        is_iq4 ? arcjet::cpu::iq4_xs_xe_bytes(I_full, D)
               : arcjet::cpu::w4_xe_bytes(I_full, D, 32u, has_zp);
    const uint64_t d_stride_full =
        is_iq4 ? arcjet::cpu::iq4_xs_xe_bytes(D, I_full)
               : arcjet::cpu::w4_xe_bytes(D, I_full, 32u, has_zp);
    const uint64_t g_stride_320 =
        is_iq4 ? arcjet::cpu::iq4_xs_xe_bytes(I_gpu, D)
               : arcjet::cpu::w4_xe_bytes(I_gpu, D, 32u, has_zp);
    const uint64_t d_stride_320 =
        is_iq4 ? arcjet::cpu::iq4_xs_xe_bytes(D, I_gpu)
               : arcjet::cpu::w4_xe_bytes(D, I_gpu, 32u, has_zp);

    std::vector<uint8_t> wg_pack_full(kNumExperts * g_stride_full);
    std::vector<uint8_t> wu_pack_full(kNumExperts * g_stride_full);
    std::vector<uint8_t> wd_pack_full(kNumExperts * d_stride_full);
    std::vector<uint8_t> wg_pack_320(kNumExperts * g_stride_320);
    std::vector<uint8_t> wu_pack_320(kNumExperts * g_stride_320);
    std::vector<uint8_t> wd_pack_320(kNumExperts * d_stride_320);

    std::vector<float> wg_deq(static_cast<size_t>(kNumExperts) * I_full * D);
    std::vector<float> wu_deq(static_cast<size_t>(kNumExperts) * I_full * D);
    std::vector<float> wd_deq(static_cast<size_t>(kNumExperts) * D * I_full);

    for (uint32_t e = 0; e < kNumExperts; ++e) {
      std::vector<uint8_t> pg, pu, pd;
      std::vector<float> dg, du, dd;
      if (is_iq4) {
        pack_iq4_xs_matrix(I_full, D, 11100u + e * 3u, pg, dg);
        pack_iq4_xs_matrix(I_full, D, 11200u + e * 3u, pu, du);
        pack_iq4_xs_matrix(D, I_full, 11300u + e * 3u, pd, dd);
      } else {
        pack_w4_matrix(I_full, D, 32u, has_zp, 12100u + e * 3u + hz, pg, dg);
        pack_w4_matrix(I_full, D, 32u, has_zp, 12200u + e * 3u + hz, pu, du);
        pack_w4_matrix(D, I_full, 32u, has_zp, 12300u + e * 3u + hz, pd, dd);
      }
      std::memcpy(wg_pack_full.data() + e * g_stride_full, pg.data(), g_stride_full);
      std::memcpy(wu_pack_full.data() + e * g_stride_full, pu.data(), g_stride_full);
      std::memcpy(wd_pack_full.data() + e * d_stride_full, pd.data(), d_stride_full);
      std::memcpy(wg_deq.data() + static_cast<size_t>(e) * I_full * D, dg.data(),
                  static_cast<size_t>(I_full) * D * sizeof(float));
      std::memcpy(wu_deq.data() + static_cast<size_t>(e) * I_full * D, du.data(),
                  static_cast<size_t>(I_full) * D * sizeof(float));
      std::memcpy(wd_deq.data() + static_cast<size_t>(e) * D * I_full, dd.data(),
                  static_cast<size_t>(D) * I_full * sizeof(float));

      // Also build pre-sliced 320-wide packed device tensors (exact bit-for-bit repack of [0..319])
      std::vector<float> dg_320(dg.begin(), dg.begin() + static_cast<size_t>(I_gpu) * D);
      std::vector<float> du_320(du.begin(), du.begin() + static_cast<size_t>(I_gpu) * D);
      std::vector<float> dd_320(static_cast<size_t>(D) * I_gpu);
      for (uint32_t r = 0; r < D; ++r) {
        std::memcpy(dd_320.data() + static_cast<size_t>(r) * I_gpu,
                    dd.data() + static_cast<size_t>(r) * I_full, I_gpu * sizeof(float));
      }
      if (is_iq4) {
        // Slice IQ4_XS_XE planes directly from pg/pu/pd so weights [0..319] are 100% bit-identical!
        // Gate/Up: rows [0..319] = first 40 nb row-blocks out of 64.
        const size_t kb32_d = D / 32u;
        const size_t kb256_d = D / 256u;
        const size_t nb_full = I_full / 8u, nb_320 = I_gpu / 8u;
        uint8_t* dst_g = wg_pack_320.data() + e * g_stride_320;
        std::memcpy(dst_g, pg.data(), nb_320 * kb32_d * 128u);
        std::memcpy(dst_g + nb_320 * kb32_d * 128u, pg.data() + nb_full * kb32_d * 128u,
                    nb_320 * kb32_d * 8u);
        std::memcpy(dst_g + nb_320 * kb32_d * 136u, pg.data() + nb_full * kb32_d * 136u,
                    nb_320 * kb256_d * 16u);
        uint8_t* dst_u = wu_pack_320.data() + e * g_stride_320;
        std::memcpy(dst_u, pu.data(), nb_320 * kb32_d * 128u);
        std::memcpy(dst_u + nb_320 * kb32_d * 128u, pu.data() + nb_full * kb32_d * 128u,
                    nb_320 * kb32_d * 8u);
        std::memcpy(dst_u + nb_320 * kb32_d * 136u, pu.data() + nb_full * kb32_d * 136u,
                    nb_320 * kb256_d * 16u);
        // Down: cols=320 pads to k_pad=512 in IQ4_XS_XE (super-block=256), with cols [320..511] zeroed!
        uint8_t* dst_d = wd_pack_320.data() + e * d_stride_320;
        std::memcpy(dst_d, pd.data(), d_stride_320);
        const size_t nb_dn = D / 8u;
        for (size_t nb = 0; nb < nb_dn; ++nb) {
          for (size_t kb = I_gpu / 32u; kb < 16u; ++kb) {
            std::memset(dst_d + (nb * 16u + kb) * 128u, 0x88, 128u);  // kValuesIQ4NL[8] = +1 -> zero scale!
            std::memset(dst_d + nb_dn * 16u * 128u + (nb * 16u + kb) * 8u, 0, 8u);  // ls_off = 0 -> exact 0!
          }
        }
      } else {
        // Slice W4_XE(g32) planes directly so weights [0..319] are 100% bit-identical!
        const size_t kb32_d = D / 32u;
        const size_t nb_full = I_full / 8u, nb_320 = I_gpu / 8u;
        auto slice_gu = [&](const uint8_t* src, uint8_t* dst) {
          std::memcpy(dst, src, nb_320 * kb32_d * 128u);
          std::memcpy(dst + nb_320 * kb32_d * 128u, src + nb_full * kb32_d * 128u,
                      nb_320 * kb32_d * 16u);
          if (has_zp) {
            std::memcpy(dst + nb_320 * kb32_d * 144u, src + nb_full * kb32_d * 144u,
                        nb_320 * kb32_d * 16u);
          }
        };
        slice_gu(pg.data(), wg_pack_320.data() + e * g_stride_320);
        slice_gu(pu.data(), wu_pack_320.data() + e * g_stride_320);

        const size_t nb_dn = D / 8u;
        const size_t kb_full = I_full / 32u, kb_320 = I_gpu / 32u;
        uint8_t* dst_d = wd_pack_320.data() + e * d_stride_320;
        for (size_t nb = 0; nb < nb_dn; ++nb) {
          std::memcpy(dst_d + nb * kb_320 * 128u, pd.data() + nb * kb_full * 128u, kb_320 * 128u);
          std::memcpy(dst_d + nb_dn * kb_320 * 128u + nb * kb_320 * 16u,
                      pd.data() + nb_dn * kb_full * 128u + nb * kb_full * 16u, kb_320 * 16u);
          if (has_zp) {
            std::memcpy(dst_d + nb_dn * kb_320 * 144u + nb * kb_320 * 16u,
                        pd.data() + nb_dn * kb_full * 144u + nb * kb_full * 16u, kb_320 * 16u);
          }
        }
      }
    }

    auto run_v4_moe = [&](const uint8_t* wg_ptr, const uint8_t* wu_ptr, const uint8_t* wd_ptr,
                          uint64_t gs_bytes, uint64_t ds_bytes, uint32_t inter_active,
                          uint32_t inter_full_arg, const std::vector<float>& X,
                          const std::vector<uint32_t>& eids, const std::vector<float>& ewts,
                          uint32_t M) {
      const uint32_t P = M * kTopKV4;
      std::vector<uint32_t> u_eids(P), u_offs(P), u_cnts(P), s_toks(P), inv_pos(P);
      uint32_t num_uniq = 0u;
      cl_xmx::launch_nd(1u, 1u, 256u, 16u, [&] {
        mtp_moe_build_expert_union_v18_kernel(eids.data(), M, kTopKV4, kNumExperts, u_eids.data(),
                                              u_offs.data(), u_cnts.data(), s_toks.data(),
                                              inv_pos.data(), &num_uniq);
      });

      std::vector<float> mid(static_cast<size_t>(P) * inter_active, -111.0f);
      std::vector<float> exp_out(static_cast<size_t>(P) * D, -222.0f);
      std::vector<float> y_out(static_cast<size_t>(M) * D, -333.0f);

      const uint32_t lx = (M == 5u) ? 64u : 32u;  // M=5 tests full 64-thread WG SLM boundary!
      const uint32_t sgs = lx >> 3;
      const uint32_t gu_nb_cnt = (inter_active + 7u) >> 3;
      const uint32_t gu_kpar = ((D + 31u) >> 5) >= 4u ? 2u : 1u;
      const uint32_t gu_nb_per_wg = sgs / gu_kpar;
      const uint32_t gu_gx = (gu_nb_cnt + gu_nb_per_wg - 1u) / gu_nb_per_wg;
      const uint32_t max_u = std::min(P, kNumExperts);

      cl_xmx::launch_nd(gu_gx, max_u, lx, 8u, [&] {
        if (is_iq4) {
          mtp_eu_gate_up_swiglu_iq4_xs_xe_v4_v18(
              wg_ptr, wu_ptr, gs_bytes, gs_bytes, u_eids.data(), u_offs.data(), u_cnts.data(),
              s_toks.data(), &num_uniq, X.data(), mid.data(), inter_active, inter_full_arg, D,
              gu_kpar);
        } else {
          mtp_eu_gate_up_swiglu_w4_xe_v4_v18(
              wg_ptr, wu_ptr, 0u, hz, gs_bytes, gs_bytes, u_eids.data(), u_offs.data(),
              u_cnts.data(), s_toks.data(), &num_uniq, X.data(), mid.data(), inter_active,
              inter_full_arg, D, gu_kpar);
        }
      });

      const uint32_t dn_nb_cnt = (D + 7u) >> 3;
      const uint32_t dn_kpar = ((inter_active + 31u) >> 5) >= 4u ? 2u : 1u;
      const uint32_t dn_nb_per_wg = sgs / dn_kpar;
      const uint32_t dn_gx = (dn_nb_cnt + dn_nb_per_wg - 1u) / dn_nb_per_wg;

      cl_xmx::launch_nd(dn_gx, max_u, lx, 8u, [&] {
        if (is_iq4) {
          mtp_eu_down_iq4_xs_xe_v4_v18(wd_ptr, ds_bytes, u_eids.data(), u_offs.data(),
                                       u_cnts.data(), &num_uniq, mid.data(), exp_out.data(), D,
                                       inter_active, inter_full_arg, dn_kpar);
        } else {
          mtp_eu_down_w4_xe_v4_v18(wd_ptr, 0u, hz, ds_bytes, u_eids.data(), u_offs.data(),
                                   u_cnts.data(), &num_uniq, mid.data(), exp_out.data(), D,
                                   inter_active, inter_full_arg, dn_kpar);
        }
      });

      const uint32_t red_work = D >> 2;
      cl_xmx::launch_nd((red_work + 63u) / 64u, M, 64u, 16u, [&] {
        mtp_expert_union_reduce_kernel(exp_out.data(), ewts.data(), inv_pos.data(), y_out.data(),
                                       M, kTopKV4, D);
      });
      return y_out;
    };

    for (uint32_t M : batch_ms) {
      std::mt19937 rng(13000u + M * 29u + static_cast<uint32_t>(dtype_mode));
      const auto X = rand_f32(static_cast<size_t>(M) * D, 13100u + M + static_cast<uint32_t>(dtype_mode));
      std::vector<uint32_t> eids(static_cast<size_t>(M) * kTopKV4);
      std::vector<float> ewts(static_cast<size_t>(M) * kTopKV4);
      for (uint32_t m = 0; m < M; ++m) {
        std::vector<uint32_t> pool(kNumExperts);
        std::iota(pool.begin(), pool.end(), 0u);
        std::shuffle(pool.begin(), pool.end(), rng);
        float wsum = 0.0f;
        for (uint32_t s = 0; s < kTopKV4; ++s) {
          eids[static_cast<size_t>(m) * kTopKV4 + s] = pool[s];
          const float w = 0.05f + 0.1f * static_cast<float>(kTopKV4 - s);
          ewts[static_cast<size_t>(m) * kTopKV4 + s] = w;
          wsum += w;
        }
        for (uint32_t s = 0; s < kTopKV4; ++s) ewts[static_cast<size_t>(m) * kTopKV4 + s] /= wsum;
      }

      // 1) Monolithic I = 512 V4 MoE vs FP32 CPU reference
      const auto y_ref_512 = cpu_moe_swiglu_slice_ref(X, wg_deq, wu_deq, wd_deq, eids, ewts, M,
                                                      kTopKV4, D, I_full, 0u, I_full);
      const auto y_v4_512 =
          run_v4_moe(wg_pack_full.data(), wu_pack_full.data(), wd_pack_full.data(), g_stride_full,
                     d_stride_full, I_full, I_full, X, eids, ewts, M);
      ASSERT_TRUE(max_abs_diff(y_ref_512, y_v4_512) < 1e-4);

      // 2) Partial I_active = 320 (in-place on 512-wide weights) + CPU I_cpu = 192 [320..512)
      const auto y_cpu_192 = cpu_moe_swiglu_slice_ref(X, wg_deq, wu_deq, wd_deq, eids, ewts, M,
                                                      kTopKV4, D, I_full, I_gpu, I_full);
      const auto y_v4_320_inplace =
          run_v4_moe(wg_pack_full.data(), wu_pack_full.data(), wd_pack_full.data(), g_stride_full,
                     d_stride_full, I_gpu, I_full, X, eids, ewts, M);
      std::vector<float> y_sum_inplace(y_ref_512.size());
      for (size_t i = 0; i < y_sum_inplace.size(); ++i) {
        y_sum_inplace[i] = y_v4_320_inplace[i] + y_cpu_192[i];
      }
      ASSERT_TRUE(max_abs_diff(y_ref_512, y_sum_inplace) < 1e-4);

      // 3) Partial I_active = 320 on pre-sliced 320-wide device weights (must match in-place bit-for-bit!)
      const auto y_v4_320_presliced =
          run_v4_moe(wg_pack_320.data(), wu_pack_320.data(), wd_pack_320.data(), g_stride_320,
                     d_stride_320, I_gpu, I_gpu, X, eids, ewts, M);
      ASSERT_EQ(std::memcmp(y_v4_320_inplace.data(), y_v4_320_presliced.data(),
                            y_v4_320_inplace.size() * sizeof(float)),
                0);

      // 3b) At M = 4: also verify odd-kb32 partial slice I_active = 288 (9*32, odd kb32=9) + CPU 224!
      if (M == 4u) {
        constexpr uint32_t I_odd = 288u;
        const auto y_cpu_224 = cpu_moe_swiglu_slice_ref(X, wg_deq, wu_deq, wd_deq, eids, ewts, M,
                                                        kTopKV4, D, I_full, I_odd, I_full);
        const auto y_v4_288 =
            run_v4_moe(wg_pack_full.data(), wu_pack_full.data(), wd_pack_full.data(), g_stride_full,
                       d_stride_full, I_odd, I_full, X, eids, ewts, M);
        std::vector<float> y_sum_odd(y_ref_512.size());
        for (size_t i = 0; i < y_sum_odd.size(); ++i) {
          y_sum_odd[i] = y_v4_288[i] + y_cpu_224[i];
        }
        ASSERT_TRUE(max_abs_diff(y_ref_512, y_sum_odd) < 1e-4);
      }

      // 4) At M = 8 (symmetric W4_XE & IQ4_XS_XE): also verify xe::gemm prefill partial I_active=320 kernels!
      if (M == 8u && !has_zp) {
        const uint32_t P = M * kTopKV4;
        const uint32_t max_tiles = P;
        std::vector<uint32_t> cursors(256u, 0u), sorted_tok(P, 0u), inv_p(P, 0u);
        std::vector<uint4> tile_desc(max_tiles);
        uint32_t tile_cnt = 0u;
        cl_xmx::launch_nd(1u, 1u, 256u, 16u, [&] {
          moe_sort_histogram_and_tiles(eids.data(), P, 16u, cursors.data(), tile_desc.data(),
                                       &tile_cnt);
        });
        cl_xmx::launch_nd((P + 63u) / 64u, 1u, 64u, 16u, [&] {
          moe_sort_scatter(eids.data(), P, kTopKV4, cursors.data(), sorted_tok.data(),
                           inv_p.data());
        });

        std::vector<uint32_t> x_i8(static_cast<size_t>(M) * (D / 4u), 0u);
        std::vector<float> x_sc(M, 0.0f);
        cl_xmx::launch_nd(M, 1u, 128u, 8u, [&] {
          prep_a_f32_to_i8_row(X.data(), x_i8.data(), x_sc.data(), M, D, D);
        });

        const uint32_t inter_active_pad = is_iq4 ? 512u : I_gpu;
        std::vector<uint32_t> mid_i8(static_cast<size_t>(P) * (inter_active_pad / 4u), 0u);
        std::vector<float> mid_sc(P, 0.0f);
        std::vector<float> out_f32(static_cast<size_t>(P) * D, 0.0f);
        std::vector<float> y_prefill_320(static_cast<size_t>(M) * D, -99.0f);

        cl_xmx::launch_nd(tile_cnt, 1u, 256u, 8u, [&] {
          if (is_iq4) {
            moe_gu_iq4_xs_fused_i8_partial(wg_pack_full.data(), wu_pack_full.data(), g_stride_full,
                                           g_stride_full, x_i8.data(), x_sc.data(),
                                           sorted_tok.data(), mid_i8.data(), mid_sc.data(),
                                           tile_desc.data(), &tile_cnt, I_gpu, I_full,
                                           inter_active_pad, D);
          } else {
            moe_gu_w4_sym_g32_fused_i8_partial(
                wg_pack_full.data(), wu_pack_full.data(), g_stride_full, g_stride_full, x_i8.data(),
                x_sc.data(), sorted_tok.data(), mid_i8.data(), mid_sc.data(), tile_desc.data(),
                &tile_cnt, I_gpu, I_full, inter_active_pad, D);
          }
        });
        cl_xmx::launch_nd((D + 511u) / 512u, tile_cnt, 128u, 8u, [&] {
          if (is_iq4) {
            moe_dn_iq4_xs_m16_partial(wd_pack_full.data(), d_stride_full, mid_i8.data(),
                                      mid_sc.data(), out_f32.data(), tile_desc.data(), &tile_cnt, D,
                                      I_gpu, I_full);
          } else {
            moe_dn_w4_sym_g32_m16_partial(wd_pack_full.data(), d_stride_full, mid_i8.data(),
                                          mid_sc.data(), out_f32.data(), tile_desc.data(),
                                          &tile_cnt, D, I_gpu, I_full);
          }
        });
        cl_xmx::launch_nd(((D / 4u) + 63u) / 64u, M, 64u, 16u, [&] {
          moe_weighted_reduce_f32_vec4(reinterpret_cast<const float4*>(out_f32.data()),
                                       inv_p.data(), ewts.data(),
                                       reinterpret_cast<float4*>(y_prefill_320.data()), M, kTopKV4,
                                       D / 4u);
        });

        // Compare INT8 XMX prefill 320-slice against exact FP32 320-slice reference (INT8 quant tol).
        const auto y_ref_320 = cpu_moe_swiglu_slice_ref(X, wg_deq, wu_deq, wd_deq, eids, ewts, M,
                                                        kTopKV4, D, I_full, 0u, I_gpu);
        ASSERT_TRUE(cosine_sim(y_ref_320, y_prefill_320) >= 0.9995);
        ASSERT_TRUE(max_abs_diff(y_ref_320, y_prefill_320) < 1e-2);
      }
    }
  }
}

// ============================================================================
// Seam 4: VerifyDispatchPlan Unit Contracts across M = 1..16
// ============================================================================
ARCJET_TEST(v18_seam4_verify_dispatch_plan_m1_to_m16_contracts) {
  using arcjet::ArcjetDType;
  using arcjet::xe::QuantMatrixView;
  using arcjet::xe::mtp::VerifyDispatchOptions;
  using arcjet::xe::mtp::VerifyLinearRoute;
  using arcjet::xe::mtp::VerifyMoeRoute;

  ::unsetenv("ARCJET_MTP_XMX_VERIFY");
  ::unsetenv("ARCJET_WIDE_VERIFY_SIMT");
  ::unsetenv("ARCJET_WIDE_VERIFY_DENSE_XMX");
  ::unsetenv("ARCJET_VERIFY_PREFILL_MOE_MIN_M");

  // 1. Default environment: xmx_verify MUST default OFF and prefill_moe_min_m == 8 (keeping M=1..7 at 2100 MHz).
  const auto def_opts = arcjet::xe::mtp::verify_dispatch_options_from_env();
  ASSERT_TRUE(!def_opts.xmx_verify_enabled);
  ASSERT_TRUE(!def_opts.force_simt);
  ASSERT_TRUE(!def_opts.force_dense_xmx_wide);
  ASSERT_EQ(def_opts.prefill_moe_min_m, 8u);

  uint8_t dummy = 0u;
  const QuantMatrixView w_router_fp32{&dummy, ArcjetDType::FP32, 256u, 2048u, 0u, false, 0u};
  const QuantMatrixView w_router_fp16{&dummy, ArcjetDType::FP16_XE, 256u, 2048u, 0u, false, 0u};
  const QuantMatrixView w_dense_w4{&dummy, ArcjetDType::W4_XE, 4096u, 2048u, 32u, false, 0u};
  const QuantMatrixView w_dense_iq4{&dummy, ArcjetDType::IQ4_XS_XE, 4096u, 2048u, 32u, false, 0u};
  const QuantMatrixView w_moe_gate_w4{&dummy, ArcjetDType::W4_XE, 512u, 2048u, 32u, false, 1024u};
  const QuantMatrixView w_moe_up_w4{&dummy, ArcjetDType::W4_XE, 512u, 2048u, 32u, false, 1024u};
  const QuantMatrixView w_moe_dn_w4{&dummy, ArcjetDType::W4_XE, 2048u, 512u, 32u, false, 1024u};
  const QuantMatrixView w_moe_gate_iq4{&dummy, ArcjetDType::IQ4_XS_XE, 320u, 2048u, 32u, false,
                                       1024u};
  const QuantMatrixView w_moe_up_iq4{&dummy, ArcjetDType::IQ4_XS_XE, 320u, 2048u, 32u, false,
                                     1024u};
  const QuantMatrixView w_moe_dn_iq4{&dummy, ArcjetDType::IQ4_XS_XE, 2048u, 320u, 32u, false,
                                     1024u};

  // 2. Sweep M = 1..16 under default options for BOTH FP32 & FP16_XE routers and W4_XE / IQ4_XS_XE.
  for (uint32_t M = 1u; M <= 16u; ++M) {
    const auto p_fp32 = arcjet::xe::mtp::plan_verify_dispatch(
        M, w_router_fp32, w_dense_w4, w_moe_gate_w4, w_moe_up_w4, w_moe_dn_w4);
    const auto p_fp16 = arcjet::xe::mtp::plan_verify_dispatch(
        M, w_router_fp16, w_dense_iq4, w_moe_gate_iq4, w_moe_up_iq4, w_moe_dn_iq4);

    ASSERT_TRUE(!p_fp32.xmx_verify_active);
    ASSERT_TRUE(!p_fp16.xmx_verify_active);
    ASSERT_TRUE(p_fp32.fuse_hc_small_m);
    ASSERT_TRUE(p_fp16.fuse_hc_small_m);

    // CRITICAL INVARIANT: FP32 and FP16_XE routers NEVER route to matmul_f32 (kGemmPrefill) or XMX!
    ASSERT_TRUE(p_fp32.router_route != VerifyLinearRoute::kGemmPrefill);
    ASSERT_TRUE(p_fp32.router_route != VerifyLinearRoute::kXmxVerify);
    ASSERT_TRUE(p_fp16.router_route != VerifyLinearRoute::kGemmPrefill);
    ASSERT_TRUE(p_fp16.router_route != VerifyLinearRoute::kXmxVerify);

    if (M == 1u) {
      ASSERT_EQ(static_cast<int>(p_fp32.router_route), static_cast<int>(VerifyLinearRoute::kGemv));
      ASSERT_EQ(static_cast<int>(p_fp16.router_route), static_cast<int>(VerifyLinearRoute::kGemv));
      ASSERT_EQ(static_cast<int>(p_fp32.dense_route), static_cast<int>(VerifyLinearRoute::kGemv));
      ASSERT_EQ(static_cast<int>(p_fp32.moe_route), static_cast<int>(VerifyMoeRoute::kDecodeGemv));
    } else if (M <= 8u) {
      ASSERT_EQ(static_cast<int>(p_fp32.router_route),
                static_cast<int>(VerifyLinearRoute::kSmallM));
      ASSERT_EQ(static_cast<int>(p_fp16.router_route),
                static_cast<int>(VerifyLinearRoute::kSmallM));
      // Dense projections MUST stay on coalesced small_m_matmul for M <= 8!
      ASSERT_EQ(static_cast<int>(p_fp32.dense_route), static_cast<int>(VerifyLinearRoute::kSmallM));
      ASSERT_EQ(static_cast<int>(p_fp16.dense_route), static_cast<int>(VerifyLinearRoute::kSmallM));
    } else {
      ASSERT_EQ(static_cast<int>(p_fp32.router_route),
                static_cast<int>(VerifyLinearRoute::kSmallM));
      ASSERT_EQ(static_cast<int>(p_fp16.router_route),
                static_cast<int>(VerifyLinearRoute::kSmallMWide));
      ASSERT_EQ(static_cast<int>(p_fp32.dense_route),
                static_cast<int>(VerifyLinearRoute::kSmallMWide));
      ASSERT_EQ(static_cast<int>(p_fp16.dense_route),
                static_cast<int>(VerifyLinearRoute::kSmallMWide));
    }

    // MoE routing: expert-union SIMT for M = 2..7 (2100 MHz), prefill XMX for M = 8..16.
    if (M >= 2u && M <= 7u) {
      ASSERT_EQ(static_cast<int>(p_fp32.moe_route),
                static_cast<int>(VerifyMoeRoute::kExpertUnionV4));
      ASSERT_EQ(static_cast<int>(p_fp16.moe_route),
                static_cast<int>(VerifyMoeRoute::kExpertUnionV4));
    } else if (M >= 8u) {
      ASSERT_EQ(static_cast<int>(p_fp32.moe_route), static_cast<int>(VerifyMoeRoute::kGemmPrefill));
      ASSERT_EQ(static_cast<int>(p_fp16.moe_route), static_cast<int>(VerifyMoeRoute::kGemmPrefill));
    }
  }

  // 3. Even if force_dense_xmx_wide or xmx_verify_enabled are forced ON, routers STILL never hit
  //    kGemmPrefill or kXmxVerify!
  VerifyDispatchOptions aggressive{};
  aggressive.xmx_verify_enabled = true;
  aggressive.force_dense_xmx_wide = true;
  aggressive.prefill_moe_min_m = 6u;
  for (uint32_t M = 1u; M <= 16u; ++M) {
    const auto r32 =
        arcjet::xe::mtp::plan_verify_linear_route(w_router_fp32, M, /*is_router=*/true, aggressive);
    const auto r16 =
        arcjet::xe::mtp::plan_verify_linear_route(w_router_fp16, M, /*is_router=*/true, aggressive);
    ASSERT_TRUE(r32 != VerifyLinearRoute::kGemmPrefill && r32 != VerifyLinearRoute::kXmxVerify);
    ASSERT_TRUE(r16 != VerifyLinearRoute::kGemmPrefill && r16 != VerifyLinearRoute::kXmxVerify);
  }

  // 4. Env overrides: ARCJET_WIDE_VERIFY_SIMT=1 keeps MoE on V4 across M=2..16;
  //    ARCJET_VERIFY_PREFILL_MOE_MIN_M=7 shifts crossover to M=7.
  ::setenv("ARCJET_VERIFY_PREFILL_MOE_MIN_M", "7", 1);
  ASSERT_EQ(arcjet::xe::mtp::verify_prefill_moe_min_m_from_env(), 7u);
  const auto p_m6_shift = arcjet::xe::mtp::plan_verify_dispatch(
      6u, w_router_fp16, w_dense_w4, w_moe_gate_w4, w_moe_up_w4, w_moe_dn_w4);
  const auto p_m7_shift = arcjet::xe::mtp::plan_verify_dispatch(
      7u, w_router_fp16, w_dense_w4, w_moe_gate_w4, w_moe_up_w4, w_moe_dn_w4);
  ASSERT_EQ(static_cast<int>(p_m6_shift.moe_route),
            static_cast<int>(VerifyMoeRoute::kExpertUnionV4));
  ASSERT_EQ(static_cast<int>(p_m7_shift.moe_route), static_cast<int>(VerifyMoeRoute::kGemmPrefill));

  ::setenv("ARCJET_WIDE_VERIFY_SIMT", "1", 1);
  const auto p_m8_simt = arcjet::xe::mtp::plan_verify_dispatch(
      8u, w_router_fp16, w_dense_w4, w_moe_gate_w4, w_moe_up_w4, w_moe_dn_w4);
  ASSERT_EQ(static_cast<int>(p_m8_simt.moe_route),
            static_cast<int>(VerifyMoeRoute::kExpertUnionV4));

  ::unsetenv("ARCJET_VERIFY_PREFILL_MOE_MIN_M");
  ::unsetenv("ARCJET_WIDE_VERIFY_SIMT");
}

// ============================================================================
// Review 1 Regression Seam (Strict TDD RED -> GREEN for Findings #1..#4):
//   1. Single-pass M=1..8 HC + W8_XE(g32) HC (separate FP16_XE inject & fused nullptr)
//      + W4_XE(g32) fused nullptr + cnt < 4 (M = 2, 3) with k_par > 1.
//   2. dispatch_verify_linear must NOT be hijacked to kXmxVerify when ARCJET_MTP_XMX_VERIFY=1
//      is set in env while VerifyDispatchOptions disables XMX or forces SIMT.
//   3. plan_verify_dispatch effective_gs (group_size==0 -> 32) & FP16_XE MoE exclusion,
//      plus moe_swiglu_prefill_partial_supported validating W_up_exps.group_size == 32.
//   4. V4 MoE kernels guard local_x <= 64 (early return on local_x = 128 without SLM OOB).
// ============================================================================
ARCJET_TEST(v18_review1_fixes_contract_and_w8_hc_parity) {
  using arcjet::ArcjetDType;
  using arcjet::xe::QuantMatrixView;
  using arcjet::xe::mtp::VerifyDispatchOptions;
  using arcjet::xe::mtp::VerifyLinearRoute;
  using arcjet::xe::mtp::VerifyMoeRoute;

  // Finding #2: ARCJET_MTP_XMX_VERIFY=1 in env must NOT hijack dispatch_verify_linear when
  // VerifyDispatchOptions sets xmx_verify_enabled=false or force_simt=true!
  {
    uint8_t dummy = 0u;
    const QuantMatrixView w_dense_w4{&dummy, ArcjetDType::W4_XE, 4096u, 2048u, 32u, false, 0u};
    ::setenv("ARCJET_MTP_XMX_VERIFY", "1", 1);
    VerifyDispatchOptions simt_opts{};
    simt_opts.xmx_verify_enabled = false;
    simt_opts.force_simt = false;
    ASSERT_EQ(static_cast<int>(arcjet::xe::mtp::effective_verify_linear_dispatch_route(
                  w_dense_w4, 5u, /*is_router=*/false, simt_opts)),
              static_cast<int>(VerifyLinearRoute::kSmallM));
    ASSERT_EQ(static_cast<int>(arcjet::xe::mtp::effective_verify_linear_dispatch_route(
                  w_dense_w4, 8u, /*is_router=*/false, simt_opts)),
              static_cast<int>(VerifyLinearRoute::kSmallM));
    ASSERT_EQ(static_cast<int>(arcjet::xe::mtp::effective_verify_linear_dispatch_route(
                  w_dense_w4, 12u, /*is_router=*/false, simt_opts)),
              static_cast<int>(VerifyLinearRoute::kSmallMWide));

    VerifyDispatchOptions forced_simt{};
    forced_simt.xmx_verify_enabled = true;
    forced_simt.force_simt = true;
    ASSERT_EQ(static_cast<int>(arcjet::xe::mtp::effective_verify_linear_dispatch_route(
                  w_dense_w4, 5u, /*is_router=*/false, forced_simt)),
              static_cast<int>(VerifyLinearRoute::kSmallM));
    ASSERT_TRUE(!arcjet::xe::mtp::small_m_should_hijack_xmx(w_dense_w4, 5u, false));
    ::unsetenv("ARCJET_MTP_XMX_VERIFY");
  }

  // Finding #3: effective_gs (group_size==0 -> 32), FP16_XE MoE exclusion, and
  // moe_swiglu_prefill_partial_supported checking W_up_exps.group_size == 32!
  {
    uint8_t dummy = 0u;
    const QuantMatrixView w_rtr{&dummy, ArcjetDType::FP16_XE, 256u, 2048u, 0u, false, 0u};
    const QuantMatrixView w_dn{&dummy, ArcjetDType::W4_XE, 4096u, 2048u, 32u, false, 0u};
    const QuantMatrixView w_g_gs0{&dummy, ArcjetDType::W4_XE, 512u, 2048u, 0u, false, 1024u};
    const QuantMatrixView w_u_gs32{&dummy, ArcjetDType::W4_XE, 512u, 2048u, 32u, false, 1024u};
    const QuantMatrixView w_u_gs128{&dummy, ArcjetDType::W4_XE, 512u, 2048u, 128u, false, 1024u};
    const QuantMatrixView w_d_gs32{&dummy, ArcjetDType::W4_XE, 2048u, 512u, 32u, false, 1024u};
    const QuantMatrixView w_g_fp16{&dummy, ArcjetDType::FP16_XE, 512u, 2048u, 0u, false, 1024u};
    const QuantMatrixView w_u_fp16{&dummy, ArcjetDType::FP16_XE, 512u, 2048u, 0u, false, 1024u};
    const QuantMatrixView w_d_fp16{&dummy, ArcjetDType::FP16_XE, 2048u, 512u, 0u, false, 1024u};

    VerifyDispatchOptions def_opts{};
    const auto p_gs0_m7 =
        arcjet::xe::mtp::plan_verify_dispatch(7u, w_rtr, w_dn, w_g_gs0, w_u_gs32, w_d_gs32, def_opts);
    ASSERT_EQ(static_cast<int>(p_gs0_m7.moe_route),
              static_cast<int>(VerifyMoeRoute::kExpertUnionV4));
    const auto p_gs0 =
        arcjet::xe::mtp::plan_verify_dispatch(8u, w_rtr, w_dn, w_g_gs0, w_u_gs32, w_d_gs32, def_opts);
    ASSERT_EQ(static_cast<int>(p_gs0.moe_route), static_cast<int>(VerifyMoeRoute::kGemmPrefill));

    const auto p_fp16_moe = arcjet::xe::mtp::plan_verify_dispatch(
        8u, w_rtr, w_dn, w_g_fp16, w_u_fp16, w_d_fp16, def_opts);
    ASSERT_EQ(static_cast<int>(p_fp16_moe.moe_route),
              static_cast<int>(VerifyMoeRoute::kExpertUnionV4));

    ASSERT_TRUE(arcjet::xe::gemm::moe_swiglu_prefill_partial_supported(w_g_gs0, w_u_gs32, w_d_gs32,
                                                                       320u));
    ASSERT_TRUE(!arcjet::xe::gemm::moe_swiglu_prefill_partial_supported(w_g_gs0, w_u_gs128,
                                                                        w_d_gs32, 320u));
    ASSERT_TRUE(!arcjet::xe::gemm::moe_swiglu_prefill_partial_supported(w_g_fp16, w_u_fp16,
                                                                        w_d_fp16, 320u));
  }

  // Finding #1: W8_XE(g32) single-pass HC (separate FP16_XE inject AND fused nullptr) +
  // W4_XE(g32) fused nullptr + cnt < 4 (M = 2, 3) with k_par > 1!
  {
    constexpr uint32_t HC = 4u;
    constexpr uint32_t D = 64u;
    constexpr uint32_t FLAT = HC * D;  // 256
    constexpr uint32_t LR = 64u;
    const uint32_t test_ms[] = {2u, 3u, 5u, 8u, 11u};

    // 1a. W8_XE(g32) separate FP16_XE inject + W8_XE(g32) hc_up
    {
      const auto dn_src = rand_f32(static_cast<size_t>(LR) * FLAT, 14100u, -0.3f, 0.3f);
      const auto up_src = rand_f32(static_cast<size_t>(FLAT) * LR, 14200u, -0.3f, 0.3f);
      const auto inj_src = rand_f32(static_cast<size_t>(HC) * FLAT, 14300u, -0.3f, 0.3f);
      std::vector<uint8_t> w_dn_p, w_up_p, w_inj_p;
      std::vector<float> w_dn_d(dn_src.size()), w_up_d(up_src.size()), w_inj_d;
      ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(ArcjetDType::W8_XE, 32u, LR, FLAT, dn_src.data(),
                                                   w_dn_p)
                      .ok());
      ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(ArcjetDType::W8_XE, 32u, FLAT, LR, up_src.data(),
                                                   w_up_p)
                      .ok());
      arcjet::cpu::dequant_w8_xe(w_dn_p.data(), w_dn_d.data(), LR, FLAT, 32u);
      arcjet::cpu::dequant_w8_xe(w_up_p.data(), w_up_d.data(), FLAT, LR, 32u);
      pack_fp16_matrix(inj_src, HC, FLAT, w_inj_p, w_inj_d);

      const auto dn_geo =
          arcjet::xe::mtp::hc_down_w8_g32_fp16inj_geometry(LR, FLAT, LR, HC, /*sep=*/true);
      const auto up_geo = arcjet::xe::mtp::hc_up_w8_g32_geometry(D, LR, HC);
      const float inv_hc = 1.0f / static_cast<float>(HC);

      for (uint32_t M : test_ms) {
        const auto x_norm = rand_f32(static_cast<size_t>(M) * FLAT, 14400u + M * 11u);
        const auto raw_dn = cpu_gemm_f32_ref(x_norm, w_dn_d, M, LR, FLAT);
        const auto raw_inj = cpu_gemm_f32_ref(x_norm, w_inj_d, M, HC, FLAT);
        std::vector<float> lo_ref(raw_dn.size()), inj_ref(raw_inj.size());
        for (size_t i = 0; i < lo_ref.size(); ++i) {
          const float v = raw_dn[i] * inv_hc;
          lo_ref[i] = v / (1.0f + std::exp(-v));
        }
        for (size_t i = 0; i < inj_ref.size(); ++i) inj_ref[i] = raw_inj[i] * inv_hc;
        const auto gate_ref = cpu_gemm_f32_ref(lo_ref, w_up_d, M, FLAT, LR);
        std::vector<float> mixed_ref(static_cast<size_t>(M) * D, 0.0f);
        for (uint32_t m = 0; m < M; ++m) {
          for (uint32_t d = 0; d < D; ++d) {
            double acc = 0.0;
            for (uint32_t s = 0; s < HC; ++s) {
              const float gv = gate_ref[static_cast<size_t>(m) * FLAT + s * D + d];
              acc += static_cast<double>(x_norm[static_cast<size_t>(m) * FLAT + s * D + d]) *
                     (1.0f / (1.0f + std::exp(-gv)));
            }
            mixed_ref[static_cast<size_t>(m) * D + d] = static_cast<float>(acc) * inv_hc;
          }
        }

        std::vector<float> lo_got(lo_ref.size(), -99.0f);
        std::vector<float> inj_got(inj_ref.size(), -99.0f);
        std::vector<float> mixed_got(mixed_ref.size(), -99.0f);
        cl_xmx::launch_nd(dn_geo.groups_x, 1u, dn_geo.local_x, 8u, [&] {
          hc_down_silu_split_w8_g32_fp16inj(w_dn_p.data(), w_inj_p.data(), x_norm.data(),
                                            lo_got.data(), inj_got.data(), M, LR, FLAT, LR, HC);
        });
        cl_xmx::launch_nd(up_geo.groups_x, 1u, up_geo.local_x, 8u, [&] {
          hc_up_mix_collapse_w8_g32(w_up_p.data(), lo_got.data(), x_norm.data(), mixed_got.data(),
                                    M, D, LR, HC, up_geo.k_par);
        });
        ASSERT_TRUE(max_abs_diff(lo_ref, lo_got) < 1e-3);
        ASSERT_TRUE(max_abs_diff(inj_ref, inj_got) < 1e-3);
        ASSERT_TRUE(max_abs_diff(mixed_ref, mixed_got) < 1e-3);
      }
    }

    // 1b. Fused W_inject_fp16 == nullptr (W_down has [LR + HC, FLAT] rows) for W4_XE sym/asym & W8_XE!
    for (int mode = 0; mode < 3; ++mode) {
      constexpr uint32_t N_fused = LR + HC;  // 68
      std::vector<uint8_t> w_fused_p;
      std::vector<float> w_fused_d;
      if (mode < 2) {
        pack_w4_matrix(N_fused, FLAT, 32u, /*has_zp=*/(mode == 1), 14500u + static_cast<uint32_t>(mode),
                       w_fused_p, w_fused_d);
      } else {
        const auto src = rand_f32(static_cast<size_t>(N_fused) * FLAT, 14510u, -0.3f, 0.3f);
        ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(ArcjetDType::W8_XE, 32u, N_fused, FLAT,
                                                     src.data(), w_fused_p)
                        .ok());
        w_fused_d.assign(src.size(), 0.0f);
        arcjet::cpu::dequant_w8_xe(w_fused_p.data(), w_fused_d.data(), N_fused, FLAT, 32u);
      }
      const auto dn_geo = (mode < 2)
                              ? arcjet::xe::mtp::hc_down_w4_g32_fp16inj_geometry(
                                    N_fused, FLAT, LR, HC, /*separate_fp16_inject=*/false)
                              : arcjet::xe::mtp::hc_down_w8_g32_fp16inj_geometry(
                                    N_fused, FLAT, LR, HC, /*separate_fp16_inject=*/false);
      const float inv_hc = 1.0f / static_cast<float>(HC);
      for (uint32_t M : {2u, 7u}) {
        const auto x_norm = rand_f32(static_cast<size_t>(M) * FLAT, 14600u + M + static_cast<uint32_t>(mode));
        const auto raw = cpu_gemm_f32_ref(x_norm, w_fused_d, M, N_fused, FLAT);
        std::vector<float> lo_ref(static_cast<size_t>(M) * LR), inj_ref(static_cast<size_t>(M) * HC);
        for (uint32_t m = 0; m < M; ++m) {
          for (uint32_t r = 0; r < LR; ++r) {
            const float v = raw[static_cast<size_t>(m) * N_fused + r] * inv_hc;
            lo_ref[static_cast<size_t>(m) * LR + r] = v / (1.0f + std::exp(-v));
          }
          for (uint32_t s = 0; s < HC; ++s) {
            inj_ref[static_cast<size_t>(m) * HC + s] =
                raw[static_cast<size_t>(m) * N_fused + LR + s] * inv_hc;
          }
        }
        std::vector<float> lo_got(lo_ref.size(), -77.0f), inj_got(inj_ref.size(), -77.0f);
        cl_xmx::launch_nd(dn_geo.groups_x, 1u, dn_geo.local_x, 8u, [&] {
          if (mode == 0) {
            hc_down_silu_split_w4_sym_g32_fp16inj(w_fused_p.data(), nullptr, x_norm.data(),
                                                  lo_got.data(), inj_got.data(), M, N_fused, FLAT,
                                                  LR, HC);
          } else if (mode == 1) {
            hc_down_silu_split_w4_asym_g32_fp16inj(w_fused_p.data(), nullptr, x_norm.data(),
                                                   lo_got.data(), inj_got.data(), M, N_fused, FLAT,
                                                   LR, HC);
          } else {
            hc_down_silu_split_w8_g32_fp16inj(w_fused_p.data(), nullptr, x_norm.data(),
                                              lo_got.data(), inj_got.data(), M, N_fused, FLAT, LR,
                                              HC);
          }
        });
        ASSERT_TRUE(max_abs_diff(lo_ref, lo_got) < 1e-3);
        ASSERT_TRUE(max_abs_diff(inj_ref, inj_got) < 1e-3);
      }
    }
  }

  // Finding #4: V4 MoE kernels must safely early-return when local_x > 64 without touching output!
  {
    std::vector<uint8_t> dummy_w(4096u, 0u);
    std::vector<uint32_t> u_eids(1u, 0u), u_offs(1u, 0u), u_cnts(1u, 1u), s_toks(1u, 0u);
    uint32_t num_uniq = 1u;
    std::vector<float> x(64u, 1.0f), mid(64u, -123.0f), exp_out(64u, -456.0f);
    cl_xmx::launch_nd(1u, 1u, 128u, 8u, [&] {
      mtp_eu_gate_up_swiglu_w4_xe_v4_v18(dummy_w.data(), dummy_w.data(), 0u, 0u, 0u, 0u,
                                         u_eids.data(), u_offs.data(), u_cnts.data(), s_toks.data(),
                                         &num_uniq, x.data(), mid.data(), 64u, 64u, 64u, 1u);
    });
    cl_xmx::launch_nd(1u, 1u, 128u, 8u, [&] {
      mtp_eu_down_w4_xe_v4_v18(dummy_w.data(), 0u, 0u, 0u, u_eids.data(), u_offs.data(),
                               u_cnts.data(), &num_uniq, x.data(), exp_out.data(), 64u, 64u, 64u,
                               1u);
    });
    ASSERT_EQ(mid[0], -123.0f);
    ASSERT_EQ(exp_out[0], -456.0f);
  }
}

// ============================================================================
// v1.8 Kernel Speed Optimization — Dispatch & Occupancy Contract Tests
// ============================================================================
ARCJET_TEST(v18_speed_dispatch_and_geometry_contracts) {
  using arcjet::ArcjetDType;
  using arcjet::xe::QuantMatrixView;
  using arcjet::xe::mtp::VerifyDispatchOptions;
  using arcjet::xe::mtp::VerifyLinearRoute;

  uint8_t dummy = 0u;
  const VerifyDispatchOptions def_opts{};

  // 1. Q4_K_XE, Q5_K_XE (attn_qkv_gate [12288,2048]), Q6_K_XE (hc_up [8192,256]) MUST stay on
  //    single-pass kSmallM for M = 2..8 (and kSmallMWide for M = 9..16), never splitting at M=6..8!
  const QuantMatrixView w_q4k{&dummy, ArcjetDType::Q4_K_XE, 2048u, 2048u, 0u, false, 0u};
  const QuantMatrixView w_q5k{&dummy, ArcjetDType::Q5_K_XE, 12288u, 2048u, 0u, false, 0u};
  const QuantMatrixView w_q6k{&dummy, ArcjetDType::Q6_K_XE, 8192u, 256u, 0u, false, 0u};
  for (uint32_t M = 2u; M <= 8u; ++M) {
    ASSERT_EQ(static_cast<int>(arcjet::xe::mtp::plan_verify_linear_route(w_q4k, M, false, def_opts)),
              static_cast<int>(VerifyLinearRoute::kSmallM));
    ASSERT_EQ(static_cast<int>(arcjet::xe::mtp::plan_verify_linear_route(w_q5k, M, false, def_opts)),
              static_cast<int>(VerifyLinearRoute::kSmallM));
    ASSERT_EQ(static_cast<int>(arcjet::xe::mtp::plan_verify_linear_route(w_q6k, M, false, def_opts)),
              static_cast<int>(VerifyLinearRoute::kSmallM));
  }
  for (uint32_t M = 9u; M <= 16u; ++M) {
    ASSERT_EQ(static_cast<int>(arcjet::xe::mtp::plan_verify_linear_route(w_q4k, M, false, def_opts)),
              static_cast<int>(VerifyLinearRoute::kSmallMWide));
    ASSERT_EQ(static_cast<int>(arcjet::xe::mtp::plan_verify_linear_route(w_q5k, M, false, def_opts)),
              static_cast<int>(VerifyLinearRoute::kSmallMWide));
    ASSERT_EQ(static_cast<int>(arcjet::xe::mtp::plan_verify_linear_route(w_q6k, M, false, def_opts)),
              static_cast<int>(VerifyLinearRoute::kSmallMWide));
  }

  // 2. Narrow-N projection dn_ba [64, 2048] (nb_cnt = 8) MUST launch 8 work-groups (1 per Xe-core)
  //    for both W8_XE and W4_XE instead of leaving 4-6 Xe-cores idle!
  const QuantMatrixView w_dn_ba_w8{&dummy, ArcjetDType::W8_XE, 64u, 2048u, 32u, false, 0u};
  const QuantMatrixView w_dn_ba_w4{&dummy, ArcjetDType::W4_XE, 64u, 2048u, 32u, false, 0u};
  const auto g_ba_w8 = arcjet::xe::mtp::small_m_verify_geometry(w_dn_ba_w8);
  const auto g_ba_w4 = arcjet::xe::mtp::small_m_verify_geometry(w_dn_ba_w4);
  ASSERT_EQ(g_ba_w8.groups_x, 8u);
  ASSERT_EQ(g_ba_w8.k_par, 8u);
  ASSERT_EQ(g_ba_w8.local_x, 64u);
  ASSERT_EQ(g_ba_w4.groups_x, 8u);
  ASSERT_EQ(g_ba_w4.k_par, 4u);
  ASSERT_EQ(g_ba_w4.local_x, 32u);

  // 3. Pure dispatch helpers: single-pass dtypes, M<=4 vs M=5..8 vs wide kernel names, V4 MoE dtypes.
  ASSERT_TRUE(arcjet::xe::mtp::is_v18_small_m_single_pass_dtype(ArcjetDType::FP16_XE));
  ASSERT_TRUE(arcjet::xe::mtp::is_v18_small_m_single_pass_dtype(ArcjetDType::W8_XE));
  ASSERT_TRUE(arcjet::xe::mtp::is_v18_small_m_single_pass_dtype(ArcjetDType::Q8_0_XE));
  ASSERT_TRUE(arcjet::xe::mtp::is_v18_small_m_single_pass_dtype(ArcjetDType::W4_XE));
  ASSERT_TRUE(arcjet::xe::mtp::is_v18_small_m_single_pass_dtype(ArcjetDType::IQ4_XS_XE));
  ASSERT_TRUE(arcjet::xe::mtp::is_v18_small_m_single_pass_dtype(ArcjetDType::Q4_K_XE));
  ASSERT_TRUE(arcjet::xe::mtp::is_v18_small_m_single_pass_dtype(ArcjetDType::Q5_K_XE));
  ASSERT_TRUE(arcjet::xe::mtp::is_v18_small_m_single_pass_dtype(ArcjetDType::Q6_K_XE));
  ASSERT_TRUE(!arcjet::xe::mtp::is_v18_small_m_single_pass_dtype(ArcjetDType::FP32));

  ASSERT_TRUE(arcjet::xe::mtp::moe_eu_v4_v18_supported_dtype(ArcjetDType::W4_XE));
  ASSERT_TRUE(arcjet::xe::mtp::moe_eu_v4_v18_supported_dtype(ArcjetDType::IQ4_XS_XE));
  ASSERT_TRUE(arcjet::xe::mtp::moe_eu_v4_v18_supported_dtype(ArcjetDType::Q4_K_XE));
  ASSERT_TRUE(!arcjet::xe::mtp::moe_eu_v4_v18_supported_dtype(ArcjetDType::FP32));

  const QuantMatrixView w_w4{&dummy, ArcjetDType::W4_XE, 2048u, 2048u, 32u, false, 0u};
  ASSERT_EQ(std::strcmp(arcjet::xe::mtp::small_m_v18_kernel_name(w_w4, 4u, false),
                        "mtp_small_m_matmul_w4_xe_m4_v18"), 0);
  ASSERT_EQ(std::strcmp(arcjet::xe::mtp::small_m_v18_kernel_name(w_w4, 5u, false),
                        "mtp_small_m_matmul_w4_xe_v18"), 0);
  ASSERT_EQ(std::strcmp(arcjet::xe::mtp::small_m_v18_kernel_name(w_w4, 12u, true),
                        "mtp_small_m_matmul_wide_w4_xe_v18"), 0);
  ASSERT_EQ(std::strcmp(arcjet::xe::mtp::small_m_v18_kernel_name(w_q5k, 4u, false),
                        "mtp_small_m_matmul_q5_k_xe_m4_v18"), 0);
  ASSERT_EQ(std::strcmp(arcjet::xe::mtp::small_m_v18_kernel_name(w_q5k, 8u, false),
                        "mtp_small_m_matmul_q5_k_xe_v18"), 0);
  ASSERT_EQ(std::strcmp(arcjet::xe::mtp::small_m_v18_kernel_name(w_q6k, 10u, true),
                        "mtp_small_m_matmul_wide_q6_k_xe_v18"), 0);

  // 4. V4 MoE kernel routing: full-width symmetric W4_XE (g32/g128) -> proven v1.5 V4;
  //    asymmetric W4_XE, partial i_active, IQ4_XS_XE, Q4_K_XE -> single-buffered v4_v18.
  const QuantMatrixView w_moe_w4_sym_g32{&dummy, ArcjetDType::W4_XE, 512u, 2048u, 32u, false, 0u};
  const QuantMatrixView w_moe_w4_sym_g128{&dummy, ArcjetDType::W4_XE, 512u, 2048u, 128u, false, 0u};
  const QuantMatrixView w_moe_w4_asym_g32{&dummy, ArcjetDType::W4_XE, 512u, 2048u, 32u, true, 0u};
  const QuantMatrixView w_moe_dn_w4_sym_g32{&dummy, ArcjetDType::W4_XE, 2048u, 512u, 32u, false, 0u};
  const QuantMatrixView w_moe_dn_w4_sym_g128{&dummy, ArcjetDType::W4_XE, 2048u, 512u, 128u, false, 0u};
  const QuantMatrixView w_moe_dn_w4_asym_g32{&dummy, ArcjetDType::W4_XE, 2048u, 512u, 32u, true, 0u};
  const QuantMatrixView w_moe_iq4{&dummy, ArcjetDType::IQ4_XS_XE, 512u, 2048u, 32u, false, 0u};
  const QuantMatrixView w_moe_q4k{&dummy, ArcjetDType::Q4_K_XE, 2048u, 512u, 0u, false, 0u};
  const QuantMatrixView w_moe_fp32{&dummy, ArcjetDType::FP32, 512u, 2048u, 0u, false, 0u};

  ASSERT_EQ(std::strcmp(arcjet::xe::mtp::moe_eu_v4_kernel_name(w_moe_w4_sym_g32, true, 0u),
                        "mtp_eu_gate_up_swiglu_w4_xe_v4"), 0);
  ASSERT_EQ(std::strcmp(arcjet::xe::mtp::moe_eu_v4_kernel_name(w_moe_w4_sym_g32, true, 512u),
                        "mtp_eu_gate_up_swiglu_w4_xe_v4"), 0);
  ASSERT_EQ(std::strcmp(arcjet::xe::mtp::moe_eu_v4_kernel_name(w_moe_w4_sym_g128, true, 0u),
                        "mtp_eu_gate_up_swiglu_w4_xe_v4_g128"), 0);
  ASSERT_EQ(std::strcmp(arcjet::xe::mtp::moe_eu_v4_kernel_name(w_moe_w4_asym_g32, true, 0u),
                        "mtp_eu_gate_up_swiglu_w4_xe_v4_v18"), 0);
  ASSERT_EQ(std::strcmp(arcjet::xe::mtp::moe_eu_v4_kernel_name(w_moe_w4_sym_g32, true, 320u),
                        "mtp_eu_gate_up_swiglu_w4_xe_v4_v18"), 0);
  ASSERT_EQ(std::strcmp(arcjet::xe::mtp::moe_eu_v4_kernel_name(w_moe_w4_sym_g128, true, 320u),
                        "mtp_eu_gate_up_swiglu_w4_xe_v4_v18"), 0);
  ASSERT_EQ(std::strcmp(arcjet::xe::mtp::moe_eu_v4_kernel_name(w_moe_dn_w4_sym_g32, false, 0u),
                        "mtp_eu_down_w4_xe_v4"), 0);
  ASSERT_EQ(std::strcmp(arcjet::xe::mtp::moe_eu_v4_kernel_name(w_moe_dn_w4_sym_g128, false, 0u),
                        "mtp_eu_down_w4_xe_v4_g128"), 0);
  ASSERT_EQ(std::strcmp(arcjet::xe::mtp::moe_eu_v4_kernel_name(w_moe_dn_w4_asym_g32, false, 0u),
                        "mtp_eu_down_w4_xe_v4_v18"), 0);
  ASSERT_EQ(std::strcmp(arcjet::xe::mtp::moe_eu_v4_kernel_name(w_moe_dn_w4_sym_g32, false, 320u),
                        "mtp_eu_down_w4_xe_v4_v18"), 0);
  ASSERT_EQ(std::strcmp(arcjet::xe::mtp::moe_eu_v4_kernel_name(w_moe_iq4, true, 0u),
                        "mtp_eu_gate_up_swiglu_iq4_xs_xe_v4_v18"), 0);
  ASSERT_EQ(std::strcmp(arcjet::xe::mtp::moe_eu_v4_kernel_name(w_moe_iq4, false, 320u),
                        "mtp_eu_down_iq4_xs_xe_v4_v18"), 0);
  ASSERT_EQ(std::strcmp(arcjet::xe::mtp::moe_eu_v4_kernel_name(w_moe_q4k, true, 0u),
                        "mtp_eu_gate_up_swiglu_q4_k_xe_v4_v18"), 0);
  ASSERT_EQ(std::strcmp(arcjet::xe::mtp::moe_eu_v4_kernel_name(w_moe_q4k, false, 0u),
                        "mtp_eu_down_q4_k_xe_v4_v18"), 0);
  ASSERT_TRUE(arcjet::xe::mtp::moe_eu_v4_kernel_name(w_moe_fp32, true, 0u) == nullptr);
  ASSERT_TRUE(arcjet::xe::mtp::moe_eu_v4_kernel_name(w_dn_ba_w8, false, 0u) == nullptr);

  // 5. HC kernel routing: W8/Q8_0/Q5_K/Q6_K M<=5 !sep_inj -> proven v1.5 mtp_hc_*;
  //    W4_XE & sep_inj M<=4 -> dedicated zero-private-size *_m4; M>=5..16 -> CHUNK12/CHUNK8 wide.
  const QuantMatrixView w_hc_w8{&dummy, ArcjetDType::W8_XE, 260u, 8192u, 32u, false, 0u};
  const QuantMatrixView w_hc_q8{&dummy, ArcjetDType::Q8_0_XE, 260u, 8192u, 32u, false, 0u};
  const QuantMatrixView w_hc_w4_sym{&dummy, ArcjetDType::W4_XE, 256u, 8192u, 32u, false, 0u};
  const QuantMatrixView w_hc_w4_asym{&dummy, ArcjetDType::W4_XE, 256u, 8192u, 32u, true, 0u};
  ASSERT_EQ(std::strcmp(arcjet::xe::mtp::hc_down_v18_kernel_name(w_hc_w8, false, 4u),
                        "mtp_hc_down_silu_split_w8_xe"), 0);
  ASSERT_EQ(std::strcmp(arcjet::xe::mtp::hc_down_v18_kernel_name(w_hc_q8, false, 5u),
                        "mtp_hc_down_silu_split_w8_xe"), 0);
  ASSERT_EQ(std::strcmp(arcjet::xe::mtp::hc_down_v18_kernel_name(w_hc_w8, true, 4u),
                        "hc_down_silu_split_w8_g32_fp16inj_m4"), 0);
  ASSERT_EQ(std::strcmp(arcjet::xe::mtp::hc_down_v18_kernel_name(w_hc_w8, false, 10u),
                        "hc_down_silu_split_w8_g32_fp16inj"), 0);
  ASSERT_EQ(std::strcmp(arcjet::xe::mtp::hc_down_v18_kernel_name(w_q5k, false, 4u),
                        "mtp_hc_down_silu_split_q5_k_xe"), 0);
  ASSERT_EQ(std::strcmp(arcjet::xe::mtp::hc_down_v18_kernel_name(w_q5k, true, 4u),
                        "hc_down_silu_split_q5_k_xe_m4_v18"), 0);
  ASSERT_EQ(std::strcmp(arcjet::xe::mtp::hc_down_v18_kernel_name(w_q5k, false, 10u),
                        "hc_down_silu_split_q5_k_xe_v18"), 0);
  ASSERT_EQ(std::strcmp(arcjet::xe::mtp::hc_down_v18_kernel_name(w_hc_w4_sym, true, 4u),
                        "hc_down_silu_split_w4_sym_g32_fp16inj_m4"), 0);
  ASSERT_EQ(std::strcmp(arcjet::xe::mtp::hc_down_v18_kernel_name(w_hc_w4_asym, false, 4u),
                        "hc_down_silu_split_w4_asym_g32_fp16inj_m4"), 0);
  ASSERT_EQ(std::strcmp(arcjet::xe::mtp::hc_down_v18_kernel_name(w_hc_w4_sym, true, 10u),
                        "hc_down_silu_split_w4_sym_g32_fp16inj"), 0);
  ASSERT_EQ(std::strcmp(arcjet::xe::mtp::hc_down_v18_kernel_name(w_hc_w4_asym, false, 5u),
                        "hc_down_silu_split_w4_asym_g32_fp16inj"), 0);
  ASSERT_EQ(std::strcmp(arcjet::xe::mtp::hc_up_v18_kernel_name(w_hc_w8, 4u),
                        "mtp_hc_up_mix_collapse_w8_xe"), 0);
  ASSERT_EQ(std::strcmp(arcjet::xe::mtp::hc_up_v18_kernel_name(w_hc_w8, 10u),
                        "hc_up_mix_collapse_w8_g32"), 0);
  ASSERT_EQ(std::strcmp(arcjet::xe::mtp::hc_up_v18_kernel_name(w_q5k, 5u),
                        "mtp_hc_up_mix_collapse_q5_k_xe"), 0);
  ASSERT_EQ(std::strcmp(arcjet::xe::mtp::hc_up_v18_kernel_name(w_q5k, 6u),
                        "hc_up_mix_collapse_q5_k_xe_v18"), 0);
  ASSERT_EQ(std::strcmp(arcjet::xe::mtp::hc_up_v18_kernel_name(w_q6k, 4u),
                        "mtp_hc_up_mix_collapse_q6_k_xe"), 0);
  ASSERT_EQ(std::strcmp(arcjet::xe::mtp::hc_up_v18_kernel_name(w_q6k, 10u),
                        "hc_up_mix_collapse_q6_k_xe_v18"), 0);
  ASSERT_EQ(std::strcmp(arcjet::xe::mtp::hc_up_v18_kernel_name(w_hc_w4_sym, 4u),
                        "hc_up_mix_collapse_w4_sym_g32_m4"), 0);
  ASSERT_EQ(std::strcmp(arcjet::xe::mtp::hc_up_v18_kernel_name(w_hc_w4_asym, 4u),
                        "hc_up_mix_collapse_w4_asym_g32_m4"), 0);
  ASSERT_EQ(std::strcmp(arcjet::xe::mtp::hc_up_v18_kernel_name(w_hc_w4_sym, 10u),
                        "hc_up_mix_collapse_w4_sym_g32"), 0);
  ASSERT_EQ(std::strcmp(arcjet::xe::mtp::hc_up_v18_kernel_name(w_hc_w4_asym, 5u),
                        "hc_up_mix_collapse_w4_asym_g32"), 0);
}

// ============================================================================
// v1.8 Kernel Speed Optimization — All 7 Dense Dtypes (FP16, W8, W4 sym/asym/g128,
// IQ4_XS, Q4_K, Q5_K, Q6_K): Parity vs CPU Ref + m4 vs m8 vs wide Bit-Identity!
// ============================================================================
ARCJET_TEST(v18_speed_dense_m4_m8_wide_parity_and_bit_identity) {
  struct Shape {
    uint32_t N;
    uint32_t K;
    uint32_t lx;
    uint32_t kp;
  };
  // {40, 256}: exact super-block with k_par=2 multi-SG SLM reduction & tail nb guard;
  // {24, 300}: odd kb32 + partial <32 K tail with k_par=1 direct-store path.
  const Shape shapes[] = {{40u, 256u, 32u, 2u}, {24u, 300u, 16u, 1u}};
  const uint32_t ms_single[] = {1u, 2u, 3u, 4u, 5u, 6u, 8u};
  const uint32_t ms_wide[] = {9u, 10u, 11u, 12u, 13u};

  // Mode 0: FP16_XE, 1: W8_XE(g32), 2: W4_XE(sym,g32), 3: W4_XE(asym,g32),
  // 4: W4_XE(sym,g128), 5: IQ4_XS_XE (K%256==0), 6: Q4_K_XE, 7: Q5_K_XE, 8: Q6_K_XE.
  for (int mode = 0; mode < 9; ++mode) {
    for (const auto& sh : shapes) {
      if (mode == 5 && (sh.K % 256u) != 0u) continue;  // pack_iq4_xs_matrix requires K%256==0
      const uint32_t nb_cnt = (sh.N + 7u) >> 3;
      const uint32_t nb_per_wg = (sh.lx >> 3) / sh.kp;
      const uint32_t gx = (nb_cnt + nb_per_wg - 1u) / nb_per_wg;

      std::vector<uint8_t> w_pack;
      std::vector<float> w_deq;
      uint32_t gs_shift = 0u;
      uint32_t hz = 0u;
      const uint32_t seed = 16000u + static_cast<uint32_t>(mode) * 100u + sh.K;

      if (mode == 0) {
        const auto src = make_fp16_exact_router_weights(sh.N, sh.K, seed);
        pack_fp16_matrix(src, sh.N, sh.K, w_pack, w_deq);
      } else if (mode == 1) {
        const auto src = rand_f32(static_cast<size_t>(sh.N) * sh.K, seed);
        ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W8_XE, 32u, sh.N, sh.K,
                                                     src.data(), w_pack).ok());
        w_deq.assign(static_cast<size_t>(sh.N) * sh.K, 0.0f);
        arcjet::cpu::dequant_w8_xe(w_pack.data(), w_deq.data(), sh.N, sh.K, 32u);
      } else if (mode == 2 || mode == 3) {
        hz = (mode == 3) ? 1u : 0u;
        pack_w4_matrix(sh.N, sh.K, 32u, hz != 0u, seed, w_pack, w_deq);
      } else if (mode == 4) {
        gs_shift = 2u;  // g128
        pack_w4_matrix(sh.N, sh.K, 128u, false, seed, w_pack, w_deq);
      } else if (mode == 5) {
        pack_iq4_xs_matrix(sh.N, sh.K, seed, w_pack, w_deq);
      } else if (mode == 6) {
        pack_q4_k_matrix(sh.N, sh.K, seed, w_pack, w_deq);
      } else if (mode == 7) {
        pack_q5_k_matrix(sh.N, sh.K, seed, w_pack, w_deq);
      } else {
        pack_q6_k_matrix(sh.N, sh.K, seed, w_pack, w_deq);
      }

      auto run_m4 = [&](const float* A_ptr, float* C_ptr, uint32_t M) {
        cl_xmx::launch_nd(gx, 1u, sh.lx, 8u, [&] {
          switch (mode) {
            case 0: mtp_small_m_matmul_fp16_xe_m4_v18(w_pack.data(), A_ptr, C_ptr, M, sh.N, sh.K, 0u, 0u, sh.kp); break;
            case 1: mtp_small_m_matmul_w8_xe_m4_v18(w_pack.data(), A_ptr, C_ptr, M, sh.N, sh.K, gs_shift, 0u, sh.kp); break;
            case 2:
            case 3:
            case 4: mtp_small_m_matmul_w4_xe_m4_v18(w_pack.data(), A_ptr, C_ptr, M, sh.N, sh.K, gs_shift, hz, sh.kp); break;
            case 5: mtp_small_m_matmul_iq4_xs_xe_m4_v18(w_pack.data(), A_ptr, C_ptr, M, sh.N, sh.K, 0u, 0u, sh.kp); break;
            case 6: mtp_small_m_matmul_q4_k_xe_m4_v18(w_pack.data(), A_ptr, C_ptr, M, sh.N, sh.K, 0u, 0u, sh.kp); break;
            case 7: mtp_small_m_matmul_q5_k_xe_m4_v18(w_pack.data(), A_ptr, C_ptr, M, sh.N, sh.K, 0u, 0u, sh.kp); break;
            default: mtp_small_m_matmul_q6_k_xe_m4_v18(w_pack.data(), A_ptr, C_ptr, M, sh.N, sh.K, 0u, 0u, sh.kp); break;
          }
        });
      };
      auto run_m8 = [&](const float* A_ptr, float* C_ptr, uint32_t M) {
        cl_xmx::launch_nd(gx, 1u, sh.lx, 8u, [&] {
          switch (mode) {
            case 0: mtp_small_m_matmul_fp16_xe_v18(w_pack.data(), A_ptr, C_ptr, M, sh.N, sh.K, 0u, 0u, sh.kp); break;
            case 1: mtp_small_m_matmul_w8_xe_v18(w_pack.data(), A_ptr, C_ptr, M, sh.N, sh.K, gs_shift, 0u, sh.kp); break;
            case 2:
            case 3:
            case 4: mtp_small_m_matmul_w4_xe_v18(w_pack.data(), A_ptr, C_ptr, M, sh.N, sh.K, gs_shift, hz, sh.kp); break;
            case 5: mtp_small_m_matmul_iq4_xs_xe_v18(w_pack.data(), A_ptr, C_ptr, M, sh.N, sh.K, 0u, 0u, sh.kp); break;
            case 6: mtp_small_m_matmul_q4_k_xe_v18(w_pack.data(), A_ptr, C_ptr, M, sh.N, sh.K, 0u, 0u, sh.kp); break;
            case 7: mtp_small_m_matmul_q5_k_xe_v18(w_pack.data(), A_ptr, C_ptr, M, sh.N, sh.K, 0u, 0u, sh.kp); break;
            default: mtp_small_m_matmul_q6_k_xe_v18(w_pack.data(), A_ptr, C_ptr, M, sh.N, sh.K, 0u, 0u, sh.kp); break;
          }
        });
      };
      auto run_wide = [&](const float* A_ptr, float* C_ptr, uint32_t M) {
        cl_xmx::launch_nd(gx, 1u, sh.lx, 8u, [&] {
          switch (mode) {
            case 0: mtp_small_m_matmul_wide_fp16_xe_v18(w_pack.data(), A_ptr, C_ptr, M, sh.N, sh.K, 0u, 0u, sh.kp); break;
            case 1: mtp_small_m_matmul_wide_w8_xe_v18(w_pack.data(), A_ptr, C_ptr, M, sh.N, sh.K, gs_shift, 0u, sh.kp); break;
            case 2:
            case 3:
            case 4: mtp_small_m_matmul_wide_w4_xe_v18(w_pack.data(), A_ptr, C_ptr, M, sh.N, sh.K, gs_shift, hz, sh.kp); break;
            case 5: mtp_small_m_matmul_wide_iq4_xs_xe_v18(w_pack.data(), A_ptr, C_ptr, M, sh.N, sh.K, 0u, 0u, sh.kp); break;
            case 6: mtp_small_m_matmul_wide_q4_k_xe_v18(w_pack.data(), A_ptr, C_ptr, M, sh.N, sh.K, 0u, 0u, sh.kp); break;
            case 7: mtp_small_m_matmul_wide_q5_k_xe_v18(w_pack.data(), A_ptr, C_ptr, M, sh.N, sh.K, 0u, 0u, sh.kp); break;
            default: mtp_small_m_matmul_wide_q6_k_xe_v18(w_pack.data(), A_ptr, C_ptr, M, sh.N, sh.K, 0u, 0u, sh.kp); break;
          }
        });
      };

      for (uint32_t M : ms_single) {
        const auto A = rand_f32(static_cast<size_t>(M) * sh.K, seed + M * 17u);
        const auto C_ref = cpu_gemm_f32_ref(A, w_deq, M, sh.N, sh.K);
        std::vector<float> C_m8(C_ref.size(), -111.0f);
        run_m8(A.data(), C_m8.data(), M);
        ASSERT_TRUE(max_abs_diff(C_ref, C_m8) < 1e-4);
        ASSERT_TRUE(cosine_sim(C_ref, C_m8) >= 0.999999);
        if (M <= 4u) {
          std::vector<float> C_m4(C_ref.size(), -222.0f);
          run_m4(A.data(), C_m4.data(), M);
          // Specialized M<=4 kernel MUST be bit-identical to M<=8 kernel!
          ASSERT_EQ(std::memcmp(C_m4.data(), C_m8.data(), C_m4.size() * sizeof(float)), 0);
        }
      }

      for (uint32_t M : ms_wide) {
        const auto A = rand_f32(static_cast<size_t>(M) * sh.K, seed + M * 29u);
        const auto C_ref = cpu_gemm_f32_ref(A, w_deq, M, sh.N, sh.K);
        std::vector<float> C_chunk(C_ref.size(), -333.0f);
        std::vector<float> C_wide(C_ref.size(), -444.0f);
        for (uint32_t j0 = 0u; j0 < M; j0 += 8u) {
          const uint32_t cnt = std::min(8u, M - j0);
          if (cnt <= 4u) {
            run_m4(A.data() + static_cast<size_t>(j0) * sh.K,
                   C_chunk.data() + static_cast<size_t>(j0) * sh.N, cnt);
          } else {
            run_m8(A.data() + static_cast<size_t>(j0) * sh.K,
                   C_chunk.data() + static_cast<size_t>(j0) * sh.N, cnt);
          }
        }
        run_wide(A.data(), C_wide.data(), M);
        ASSERT_EQ(std::memcmp(C_chunk.data(), C_wide.data(), C_wide.size() * sizeof(float)), 0);
        ASSERT_TRUE(max_abs_diff(C_ref, C_wide) < 1e-4);
      }
    }
  }
}

// ============================================================================
// v1.8 Kernel Speed Optimization — Q5_K_XE & Q6_K_XE Single-Pass HC Kernels
// with 4-Row Batched SLM Epilogue (M = 1, 2, 4, 5, 8, 12; k_par = 1 & 2)
// ============================================================================
ARCJET_TEST(v18_speed_hc_q5k_q6k_and_batched_up_parity) {
  constexpr uint32_t HC = 4u;
  constexpr uint32_t D = 64u;
  constexpr uint32_t FLAT = HC * D;  // 256
  constexpr uint32_t LR = 256u;      // matches production hc_lowrank=256 (k_par=2 on hc_up)
  const uint32_t test_ms[] = {1u, 2u, 4u, 5u, 8u, 12u};
  const float inv_hc = 1.0f / static_cast<float>(HC);

  std::vector<uint8_t> w_dn_q5, w_inj_fp16, w_up_q5, w_up_q6, w_fused_q5;
  std::vector<float> w_dn_d, w_inj_d, w_up_q5_d, w_up_q6_d, w_fused_d;
  pack_q5_k_matrix(LR, FLAT, 17100u, w_dn_q5, w_dn_d);
  const auto inj_src = rand_f32(static_cast<size_t>(HC) * FLAT, 17200u, -0.35f, 0.35f);
  pack_fp16_matrix(inj_src, HC, FLAT, w_inj_fp16, w_inj_d);
  pack_q5_k_matrix(FLAT, LR, 17300u, w_up_q5, w_up_q5_d);
  pack_q6_k_matrix(FLAT, LR, 17400u, w_up_q6, w_up_q6_d);
  pack_q5_k_matrix(LR + HC, FLAT, 17500u, w_fused_q5, w_fused_d);

  const auto dn_geo = arcjet::xe::mtp::hc_down_q5_k_xe_geometry(LR, FLAT, LR, HC, true);
  const auto dn_fused_geo = arcjet::xe::mtp::hc_down_q5_k_xe_geometry(LR + HC, FLAT, LR, HC, false);
  const auto up_q5_geo = arcjet::xe::mtp::hc_up_q5_k_xe_geometry(D, LR, HC);
  const auto up_q6_geo = arcjet::xe::mtp::hc_up_q6_k_xe_geometry(D, LR, HC);

  for (uint32_t M : test_ms) {
    const auto x_norm = rand_f32(static_cast<size_t>(M) * FLAT, 17600u + M * 13u);
    const auto raw_dn = cpu_gemm_f32_ref(x_norm, w_dn_d, M, LR, FLAT);
    const auto raw_inj = cpu_gemm_f32_ref(x_norm, w_inj_d, M, HC, FLAT);
    std::vector<float> lo_ref(raw_dn.size()), inj_ref(raw_inj.size());
    for (size_t i = 0; i < lo_ref.size(); ++i) {
      const float v = raw_dn[i] * inv_hc;
      lo_ref[i] = v / (1.0f + std::exp(-v));
    }
    for (size_t i = 0; i < inj_ref.size(); ++i) inj_ref[i] = raw_inj[i] * inv_hc;

    std::vector<float> lo_got(lo_ref.size(), -99.0f), inj_got(inj_ref.size(), -99.0f);
    cl_xmx::launch_nd(dn_geo.groups_x, 1u, dn_geo.local_x, 8u, [&] {
      hc_down_silu_split_q5_k_xe_v18(w_dn_q5.data(), w_inj_fp16.data(), x_norm.data(),
                                     lo_got.data(), inj_got.data(), M, LR, FLAT, LR, HC);
    });
    ASSERT_TRUE(max_abs_diff(lo_ref, lo_got) < 1e-3);
    ASSERT_TRUE(max_abs_diff(inj_ref, inj_got) < 1e-3);

    // Test both Q5_K_XE and Q6_K_XE hc_up with both k_par = up_geo.k_par (>=2) and k_par = 1!
    for (int up_mode = 0; up_mode < 2; ++up_mode) {
      const auto& w_up_p = (up_mode == 0) ? w_up_q5 : w_up_q6;
      const auto& w_up_d = (up_mode == 0) ? w_up_q5_d : w_up_q6_d;
      const auto& geo = (up_mode == 0) ? up_q5_geo : up_q6_geo;
      const auto gate_ref = cpu_gemm_f32_ref(lo_ref, w_up_d, M, FLAT, LR);
      std::vector<float> mixed_ref(static_cast<size_t>(M) * D, 0.0f);
      for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t d = 0; d < D; ++d) {
          double acc = 0.0;
          for (uint32_t s = 0; s < HC; ++s) {
            const float gv = gate_ref[static_cast<size_t>(m) * FLAT + s * D + d];
            acc += static_cast<double>(x_norm[static_cast<size_t>(m) * FLAT + s * D + d]) *
                   (1.0f / (1.0f + std::exp(-gv)));
          }
          mixed_ref[static_cast<size_t>(m) * D + d] = static_cast<float>(acc) * inv_hc;
        }
      }
      for (uint32_t kp : {geo.k_par, 1u}) {
        const uint32_t nb_d_cnt = D >> 3;
        const uint32_t sgs_per_nbd = HC * kp;
        const uint32_t nb_per_wg = (sgs_per_nbd < 8u) ? std::min(8u / sgs_per_nbd, nb_d_cnt) : 1u;
        const uint32_t gx = (nb_d_cnt + nb_per_wg - 1u) / nb_per_wg;
        const uint32_t lx = nb_per_wg * sgs_per_nbd * 8u;
        std::vector<float> mixed_got(mixed_ref.size(), -88.0f);
        cl_xmx::launch_nd(gx, 1u, lx, 8u, [&] {
          if (up_mode == 0) {
            hc_up_mix_collapse_q5_k_xe_v18(w_up_p.data(), lo_ref.data(), x_norm.data(),
                                           mixed_got.data(), M, D, LR, HC, kp);
          } else {
            hc_up_mix_collapse_q6_k_xe_v18(w_up_p.data(), lo_ref.data(), x_norm.data(),
                                           mixed_got.data(), M, D, LR, HC, kp);
          }
        });
        ASSERT_TRUE(max_abs_diff(mixed_ref, mixed_got) < 1e-3);
        ASSERT_TRUE(cosine_sim(mixed_ref, mixed_got) >= 0.99999);
      }
    }
  }

  // Fused Q5_K_XE down+inject (W_inject_fp16 == nullptr) at M = 7.
  {
    constexpr uint32_t M = 7u;
    const auto x_norm = rand_f32(static_cast<size_t>(M) * FLAT, 17901u);
    const auto raw = cpu_gemm_f32_ref(x_norm, w_fused_d, M, LR + HC, FLAT);
    std::vector<float> lo_ref(static_cast<size_t>(M) * LR), inj_ref(static_cast<size_t>(M) * HC);
    for (uint32_t m = 0; m < M; ++m) {
      for (uint32_t r = 0; r < LR; ++r) {
        const float v = raw[static_cast<size_t>(m) * (LR + HC) + r] * inv_hc;
        lo_ref[static_cast<size_t>(m) * LR + r] = v / (1.0f + std::exp(-v));
      }
      for (uint32_t s = 0; s < HC; ++s) {
        inj_ref[static_cast<size_t>(m) * HC + s] =
            raw[static_cast<size_t>(m) * (LR + HC) + LR + s] * inv_hc;
      }
    }
    std::vector<float> lo_got(lo_ref.size(), -77.0f), inj_got(inj_ref.size(), -77.0f);
    cl_xmx::launch_nd(dn_fused_geo.groups_x, 1u, dn_fused_geo.local_x, 8u, [&] {
      hc_down_silu_split_q5_k_xe_v18(w_fused_q5.data(), nullptr, x_norm.data(), lo_got.data(),
                                     inj_got.data(), M, LR + HC, FLAT, LR, HC);
    });
    ASSERT_TRUE(max_abs_diff(lo_ref, lo_got) < 1e-3);
    ASSERT_TRUE(max_abs_diff(inj_ref, inj_got) < 1e-3);
  }
}

// ============================================================================
// v1.8 Kernel Speed Optimization — V4 MoE Q4_K_XE & Production UD-IQ4_XS Combo
// (IQ4_XS_XE gate/up + Q4_K_XE down) across M = 1, 2, 4, 5, 7, 8 + Partial I
// ============================================================================
ARCJET_TEST(v18_speed_v4_moe_q4k_and_ud_iq4_xs_combo_parity) {
  constexpr uint32_t kNumExperts = 4u;
  constexpr uint32_t kTopK = 2u;
  constexpr uint32_t D = 256u;
  constexpr uint32_t I_full = 512u;
  const uint32_t batch_ms[] = {1u, 2u, 4u, 5u, 7u, 8u};
  const uint32_t active_is[] = {512u, 320u, 288u};  // full, hetero-split, odd-kb32 tail

  // combo 0: production UD-IQ4_XS (IQ4_XS_XE gate/up + Q4_K_XE down)
  // combo 1: monolithic Q4_K_XE (Q4_K_XE gate/up + Q4_K_XE down)
  for (int combo = 0; combo < 2; ++combo) {
    const bool gu_iq4 = (combo == 0);
    const uint64_t g_stride = gu_iq4 ? arcjet::cpu::iq4_xs_xe_bytes(I_full, D)
                                     : arcjet::cpu::q4_k_xe_bytes(I_full, D);
    const uint64_t d_stride = arcjet::cpu::q4_k_xe_bytes(D, I_full);

    std::vector<uint8_t> wg_pack(kNumExperts * g_stride);
    std::vector<uint8_t> wu_pack(kNumExperts * g_stride);
    std::vector<uint8_t> wd_pack(kNumExperts * d_stride);
    std::vector<float> wg_deq(static_cast<size_t>(kNumExperts) * I_full * D);
    std::vector<float> wu_deq(static_cast<size_t>(kNumExperts) * I_full * D);
    std::vector<float> wd_deq(static_cast<size_t>(kNumExperts) * D * I_full);

    for (uint32_t e = 0; e < kNumExperts; ++e) {
      std::vector<uint8_t> pg, pu, pd;
      std::vector<float> dg, du, dd;
      if (gu_iq4) {
        pack_iq4_xs_matrix(I_full, D, 18100u + e * 5u, pg, dg);
        pack_iq4_xs_matrix(I_full, D, 18200u + e * 5u, pu, du);
      } else {
        pack_q4_k_matrix(I_full, D, 18300u + e * 5u, pg, dg);
        pack_q4_k_matrix(I_full, D, 18400u + e * 5u, pu, du);
      }
      pack_q4_k_matrix(D, I_full, 18500u + e * 5u + static_cast<uint32_t>(combo), pd, dd);
      std::memcpy(wg_pack.data() + e * g_stride, pg.data(), g_stride);
      std::memcpy(wu_pack.data() + e * g_stride, pu.data(), g_stride);
      std::memcpy(wd_pack.data() + e * d_stride, pd.data(), d_stride);
      std::memcpy(wg_deq.data() + static_cast<size_t>(e) * I_full * D, dg.data(),
                  static_cast<size_t>(I_full) * D * sizeof(float));
      std::memcpy(wu_deq.data() + static_cast<size_t>(e) * I_full * D, du.data(),
                  static_cast<size_t>(I_full) * D * sizeof(float));
      std::memcpy(wd_deq.data() + static_cast<size_t>(e) * D * I_full, dd.data(),
                  static_cast<size_t>(D) * I_full * sizeof(float));
    }

    for (uint32_t M : batch_ms) {
      const auto X = rand_f32(static_cast<size_t>(M) * D, 18600u + M * 17u + static_cast<uint32_t>(combo));
      std::mt19937 rng(18700u + M * 7u);
      const uint32_t P = M * kTopK;
      std::vector<uint32_t> eids(P);
      std::vector<float> ewts(P);
      for (uint32_t m = 0; m < M; ++m) {
        const uint32_t e0 = rng() % kNumExperts;
        const uint32_t e1 = (e0 + 1u + (rng() % (kNumExperts - 1u))) % kNumExperts;
        eids[m * kTopK + 0u] = e0;
        eids[m * kTopK + 1u] = e1;
        ewts[m * kTopK + 0u] = 0.62f;
        ewts[m * kTopK + 1u] = 0.38f;
      }

      std::vector<uint32_t> u_eids(P), u_offs(P), u_cnts(P), s_toks(P), inv_pos(P);
      uint32_t num_uniq = 0u;
      cl_xmx::launch_nd(1u, 1u, 256u, 16u, [&] {
        mtp_moe_build_expert_union_v18_kernel(eids.data(), M, kTopK, kNumExperts, u_eids.data(),
                                              u_offs.data(), u_cnts.data(), s_toks.data(),
                                              inv_pos.data(), &num_uniq);
      });

      for (uint32_t I_act : active_is) {
        if (M != 4u && M != 7u && I_act != I_full) continue;
        const auto Y_ref = cpu_moe_swiglu_slice_ref(X, wg_deq, wu_deq, wd_deq, eids, ewts, M,
                                                    kTopK, D, I_full, 0u, I_act);
        const uint32_t kp = (I_act == 288u) ? 1u : 2u;
        const uint32_t nb_per_wg = 8u / kp;
        const uint32_t gx_gu = (((I_act + 7u) >> 3) + nb_per_wg - 1u) / nb_per_wg;
        const uint32_t gx_dn = (((D + 7u) >> 3) + nb_per_wg - 1u) / nb_per_wg;

        std::vector<float> mid(static_cast<size_t>(P) * I_act, -99.0f);
        std::vector<float> exp_out(static_cast<size_t>(P) * D, -99.0f);
        cl_xmx::launch_nd(gx_gu, num_uniq, 64u, 8u, [&] {
          if (gu_iq4) {
            mtp_eu_gate_up_swiglu_iq4_xs_xe_v4_v18(
                wg_pack.data(), wu_pack.data(), g_stride, g_stride, u_eids.data(), u_offs.data(),
                u_cnts.data(), s_toks.data(), &num_uniq, X.data(), mid.data(), I_act, I_full, D,
                kp);
          } else {
            mtp_eu_gate_up_swiglu_q4_k_xe_v4_v18(
                wg_pack.data(), wu_pack.data(), g_stride, g_stride, u_eids.data(), u_offs.data(),
                u_cnts.data(), s_toks.data(), &num_uniq, X.data(), mid.data(), I_act, I_full, D,
                kp);
          }
        });
        cl_xmx::launch_nd(gx_dn, num_uniq, 64u, 8u, [&] {
          mtp_eu_down_q4_k_xe_v4_v18(wd_pack.data(), d_stride, u_eids.data(), u_offs.data(),
                                     u_cnts.data(), &num_uniq, mid.data(), exp_out.data(), D, I_act,
                                     I_full, kp);
        });

        std::vector<float> Y_got(static_cast<size_t>(M) * D, 0.0f);
        for (uint32_t m = 0; m < M; ++m) {
          for (uint32_t s = 0; s < kTopK; ++s) {
            const uint32_t pos = inv_pos[m * kTopK + s];
            const float wt = ewts[m * kTopK + s];
            for (uint32_t d = 0; d < D; ++d) {
              Y_got[static_cast<size_t>(m) * D + d] += wt * exp_out[static_cast<size_t>(pos) * D + d];
            }
          }
        }
        ASSERT_TRUE(max_abs_diff(Y_ref, Y_got) < 1e-4);
        ASSERT_TRUE(cosine_sim(Y_ref, Y_got) >= 0.999999);
      }
    }
  }

  // Guard check: local_x = 128 must safely early-return without writing output.
  {
    std::vector<uint8_t> dummy_w(4096u, 0u);
    std::vector<uint32_t> u_eids(1u, 0u), u_offs(1u, 0u), u_cnts(1u, 1u), s_toks(1u, 0u);
    uint32_t num_uniq = 1u;
    std::vector<float> x(256u, 1.0f), mid(64u, -123.0f), exp_out(64u, -456.0f);
    cl_xmx::launch_nd(1u, 1u, 128u, 8u, [&] {
      mtp_eu_gate_up_swiglu_q4_k_xe_v4_v18(dummy_w.data(), dummy_w.data(), 0u, 0u, u_eids.data(),
                                           u_offs.data(), u_cnts.data(), s_toks.data(), &num_uniq,
                                           x.data(), mid.data(), 64u, 64u, 256u, 1u);
    });
    cl_xmx::launch_nd(1u, 1u, 128u, 8u, [&] {
      mtp_eu_down_q4_k_xe_v4_v18(dummy_w.data(), 0u, u_eids.data(), u_offs.data(), u_cnts.data(),
                                 &num_uniq, x.data(), exp_out.data(), 64u, 64u, 256u, 1u);
    });
    ASSERT_EQ(mid[0], -123.0f);
    ASSERT_EQ(exp_out[0], -456.0f);
  }
}

// ============================================================================
// v1.8 Bottleneck Hunt — Dedicated _m4 HC Bit-Identity, CHUNK12 Wide HC
// (M = 1..4, 10, 12, 13), and local_x > 128 Safety Guard Tests
// ============================================================================
ARCJET_TEST(v18_hunt_hc_m4_chunk12_and_local_x_guards) {
  constexpr uint32_t HC = 4u;
  constexpr uint32_t D = 64u;
  constexpr uint32_t FLAT = HC * D;  // 256
  constexpr uint32_t LR = 128u;
  const float inv_hc = 1.0f / static_cast<float>(HC);

  std::vector<uint8_t> w_dn_w4s, w_dn_w4a, w_dn_w8, w_dn_q5, w_inj_fp16;
  std::vector<uint8_t> w_up_w4s, w_up_w4a, w_up_w8;
  std::vector<float> w_dn_w4s_d, w_dn_w4a_d, w_dn_w8_d, w_dn_q5_d, w_inj_d;
  std::vector<float> w_up_w4s_d, w_up_w4a_d, w_up_w8_d;

  pack_w4_matrix(LR, FLAT, 32u, false, 19100u, w_dn_w4s, w_dn_w4s_d);
  pack_w4_matrix(LR, FLAT, 32u, true, 19110u, w_dn_w4a, w_dn_w4a_d);
  {
    const auto src = rand_f32(static_cast<size_t>(LR) * FLAT, 19120u);
    ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W8_XE, 32u, LR, FLAT,
                                                 src.data(), w_dn_w8).ok());
    w_dn_w8_d.assign(static_cast<size_t>(LR) * FLAT, 0.0f);
    arcjet::cpu::dequant_w8_xe(w_dn_w8.data(), w_dn_w8_d.data(), LR, FLAT, 32u);
  }
  pack_q5_k_matrix(LR, FLAT, 19130u, w_dn_q5, w_dn_q5_d);
  {
    const auto inj_src = rand_f32(static_cast<size_t>(HC) * FLAT, 19140u, -0.35f, 0.35f);
    pack_fp16_matrix(inj_src, HC, FLAT, w_inj_fp16, w_inj_d);
  }
  pack_w4_matrix(FLAT, LR, 32u, false, 19150u, w_up_w4s, w_up_w4s_d);
  pack_w4_matrix(FLAT, LR, 32u, true, 19160u, w_up_w4a, w_up_w4a_d);
  {
    const auto src = rand_f32(static_cast<size_t>(FLAT) * LR, 19170u);
    ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W8_XE, 32u, FLAT, LR,
                                                 src.data(), w_up_w8).ok());
    w_up_w8_d.assign(static_cast<size_t>(FLAT) * LR, 0.0f);
    arcjet::cpu::dequant_w8_xe(w_up_w8.data(), w_up_w8_d.data(), FLAT, LR, 32u);
  }

  const auto dn_w4_geo = arcjet::xe::mtp::hc_down_w4_g32_fp16inj_geometry(LR, FLAT, LR, HC, true);
  const auto dn_w8_geo = arcjet::xe::mtp::hc_down_w8_g32_fp16inj_geometry(LR, FLAT, LR, HC, true);
  const auto dn_q5_geo = arcjet::xe::mtp::hc_down_q5_k_xe_geometry(LR, FLAT, LR, HC, true);
  const auto up_w4_geo = arcjet::xe::mtp::hc_up_w4_g32_geometry(D, LR, HC);
  const auto up_w8_geo = arcjet::xe::mtp::hc_up_w8_g32_geometry(D, LR, HC);

  // 1. M = 1, 2, 3, 4: dedicated _m4 HC kernels must be bit-identical to CHUNK12/CHUNK8 HC kernels
  //    AND match FP32 CPU reference (< 1e-3).
  for (uint32_t M : {1u, 2u, 3u, 4u}) {
    const auto x_norm = rand_f32(static_cast<size_t>(M) * FLAT, 19200u + M * 19u);
    const auto raw_inj = cpu_gemm_f32_ref(x_norm, w_inj_d, M, HC, FLAT);
    std::vector<float> inj_ref(raw_inj.size());
    for (size_t i = 0; i < inj_ref.size(); ++i) inj_ref[i] = raw_inj[i] * inv_hc;

    for (int mode = 0; mode < 4; ++mode) {
      const auto& w_dn_d = (mode == 0) ? w_dn_w4s_d
                         : (mode == 1) ? w_dn_w4a_d
                         : (mode == 2) ? w_dn_w8_d : w_dn_q5_d;
      const auto& geo = (mode == 2) ? dn_w8_geo : (mode == 3 ? dn_q5_geo : dn_w4_geo);
      const auto raw_dn = cpu_gemm_f32_ref(x_norm, w_dn_d, M, LR, FLAT);
      std::vector<float> lo_ref(raw_dn.size());
      for (size_t i = 0; i < lo_ref.size(); ++i) {
        const float v = raw_dn[i] * inv_hc;
        lo_ref[i] = v / (1.0f + std::exp(-v));
      }

      std::vector<float> lo_m4(lo_ref.size(), -11.0f), inj_m4(inj_ref.size(), -11.0f);
      std::vector<float> lo_w(lo_ref.size(), -22.0f), inj_w(inj_ref.size(), -22.0f);
      cl_xmx::launch_nd(geo.groups_x, 1u, geo.local_x, 8u, [&] {
        if (mode == 0) {
          hc_down_silu_split_w4_sym_g32_fp16inj_m4(w_dn_w4s.data(), w_inj_fp16.data(),
                                                   x_norm.data(), lo_m4.data(), inj_m4.data(),
                                                   M, LR, FLAT, LR, HC);
        } else if (mode == 1) {
          hc_down_silu_split_w4_asym_g32_fp16inj_m4(w_dn_w4a.data(), w_inj_fp16.data(),
                                                    x_norm.data(), lo_m4.data(), inj_m4.data(),
                                                    M, LR, FLAT, LR, HC);
        } else if (mode == 2) {
          hc_down_silu_split_w8_g32_fp16inj_m4(w_dn_w8.data(), w_inj_fp16.data(),
                                               x_norm.data(), lo_m4.data(), inj_m4.data(),
                                               M, LR, FLAT, LR, HC);
        } else {
          hc_down_silu_split_q5_k_xe_m4_v18(w_dn_q5.data(), w_inj_fp16.data(),
                                            x_norm.data(), lo_m4.data(), inj_m4.data(),
                                            M, LR, FLAT, LR, HC);
        }
      });
      cl_xmx::launch_nd(geo.groups_x, 1u, geo.local_x, 8u, [&] {
        if (mode == 0) {
          hc_down_silu_split_w4_sym_g32_fp16inj(w_dn_w4s.data(), w_inj_fp16.data(),
                                                x_norm.data(), lo_w.data(), inj_w.data(),
                                                M, LR, FLAT, LR, HC);
        } else if (mode == 1) {
          hc_down_silu_split_w4_asym_g32_fp16inj(w_dn_w4a.data(), w_inj_fp16.data(),
                                                 x_norm.data(), lo_w.data(), inj_w.data(),
                                                 M, LR, FLAT, LR, HC);
        } else if (mode == 2) {
          hc_down_silu_split_w8_g32_fp16inj(w_dn_w8.data(), w_inj_fp16.data(),
                                            x_norm.data(), lo_w.data(), inj_w.data(),
                                            M, LR, FLAT, LR, HC);
        } else {
          hc_down_silu_split_q5_k_xe_v18(w_dn_q5.data(), w_inj_fp16.data(),
                                         x_norm.data(), lo_w.data(), inj_w.data(),
                                         M, LR, FLAT, LR, HC);
        }
      });
      ASSERT_EQ(std::memcmp(lo_m4.data(), lo_w.data(), lo_m4.size() * sizeof(float)), 0);
      ASSERT_EQ(std::memcmp(inj_m4.data(), inj_w.data(), inj_m4.size() * sizeof(float)), 0);
      ASSERT_TRUE(max_abs_diff(lo_ref, lo_m4) < 1e-3);
      ASSERT_TRUE(max_abs_diff(inj_ref, inj_m4) < 1e-3);

      // W4_sym & W4_asym hc_up _m4 vs CHUNK12 bit-identity + CPU ref parity.
      if (mode == 0 || mode == 1) {
        const auto& w_up_d = (mode == 0) ? w_up_w4s_d : w_up_w4a_d;
        const auto gate_ref = cpu_gemm_f32_ref(lo_ref, w_up_d, M, FLAT, LR);
        std::vector<float> mixed_ref(static_cast<size_t>(M) * D, 0.0f);
        for (uint32_t m = 0; m < M; ++m) {
          for (uint32_t d = 0; d < D; ++d) {
            double acc = 0.0;
            for (uint32_t s = 0; s < HC; ++s) {
              const float gv = gate_ref[static_cast<size_t>(m) * FLAT + s * D + d];
              acc += static_cast<double>(x_norm[static_cast<size_t>(m) * FLAT + s * D + d]) *
                     (1.0f / (1.0f + std::exp(-gv)));
            }
            mixed_ref[static_cast<size_t>(m) * D + d] = static_cast<float>(acc) * inv_hc;
          }
        }
        std::vector<float> mix_m4(mixed_ref.size(), -33.0f), mix_w(mixed_ref.size(), -44.0f);
        cl_xmx::launch_nd(up_w4_geo.groups_x, 1u, up_w4_geo.local_x, 8u, [&] {
          if (mode == 0) {
            hc_up_mix_collapse_w4_sym_g32_m4(w_up_w4s.data(), lo_ref.data(), x_norm.data(),
                                             mix_m4.data(), M, D, LR, HC, up_w4_geo.k_par);
          } else {
            hc_up_mix_collapse_w4_asym_g32_m4(w_up_w4a.data(), lo_ref.data(), x_norm.data(),
                                              mix_m4.data(), M, D, LR, HC, up_w4_geo.k_par);
          }
        });
        cl_xmx::launch_nd(up_w4_geo.groups_x, 1u, up_w4_geo.local_x, 8u, [&] {
          if (mode == 0) {
            hc_up_mix_collapse_w4_sym_g32(w_up_w4s.data(), lo_ref.data(), x_norm.data(),
                                          mix_w.data(), M, D, LR, HC, up_w4_geo.k_par);
          } else {
            hc_up_mix_collapse_w4_asym_g32(w_up_w4a.data(), lo_ref.data(), x_norm.data(),
                                           mix_w.data(), M, D, LR, HC, up_w4_geo.k_par);
          }
        });
        ASSERT_EQ(std::memcmp(mix_m4.data(), mix_w.data(), mix_m4.size() * sizeof(float)), 0);
        ASSERT_TRUE(max_abs_diff(mixed_ref, mix_m4) < 1e-3);
      }
    }
  }

  // 2. Wide CHUNK12 HC parity across M = 10, 12, 13 (single-pass M<=12 + multi-chunk M=13)
  //    for W4_sym, W4_asym, and W8 (both down + up).
  for (uint32_t M : {10u, 12u, 13u}) {
    const auto x_norm = rand_f32(static_cast<size_t>(M) * FLAT, 19500u + M * 23u);
    const auto raw_inj = cpu_gemm_f32_ref(x_norm, w_inj_d, M, HC, FLAT);
    std::vector<float> inj_ref(raw_inj.size());
    for (size_t i = 0; i < inj_ref.size(); ++i) inj_ref[i] = raw_inj[i] * inv_hc;

    for (int mode = 0; mode < 3; ++mode) {
      const auto& w_dn_d = (mode == 0) ? w_dn_w4s_d : (mode == 1 ? w_dn_w4a_d : w_dn_w8_d);
      const auto& w_up_d = (mode == 0) ? w_up_w4s_d : (mode == 1 ? w_up_w4a_d : w_up_w8_d);
      const auto& dgeo = (mode == 2) ? dn_w8_geo : dn_w4_geo;
      const auto& ugeo = (mode == 2) ? up_w8_geo : up_w4_geo;
      const auto raw_dn = cpu_gemm_f32_ref(x_norm, w_dn_d, M, LR, FLAT);
      std::vector<float> lo_ref(raw_dn.size());
      for (size_t i = 0; i < lo_ref.size(); ++i) {
        const float v = raw_dn[i] * inv_hc;
        lo_ref[i] = v / (1.0f + std::exp(-v));
      }
      std::vector<float> lo_got(lo_ref.size(), -55.0f), inj_got(inj_ref.size(), -55.0f);
      cl_xmx::launch_nd(dgeo.groups_x, 1u, dgeo.local_x, 8u, [&] {
        if (mode == 0) {
          hc_down_silu_split_w4_sym_g32_fp16inj(w_dn_w4s.data(), w_inj_fp16.data(),
                                                x_norm.data(), lo_got.data(), inj_got.data(),
                                                M, LR, FLAT, LR, HC);
        } else if (mode == 1) {
          hc_down_silu_split_w4_asym_g32_fp16inj(w_dn_w4a.data(), w_inj_fp16.data(),
                                                 x_norm.data(), lo_got.data(), inj_got.data(),
                                                 M, LR, FLAT, LR, HC);
        } else {
          hc_down_silu_split_w8_g32_fp16inj(w_dn_w8.data(), w_inj_fp16.data(),
                                            x_norm.data(), lo_got.data(), inj_got.data(),
                                            M, LR, FLAT, LR, HC);
        }
      });
      ASSERT_TRUE(max_abs_diff(lo_ref, lo_got) < 1e-3);
      ASSERT_TRUE(max_abs_diff(inj_ref, inj_got) < 1e-3);

      const auto gate_ref = cpu_gemm_f32_ref(lo_ref, w_up_d, M, FLAT, LR);
      std::vector<float> mixed_ref(static_cast<size_t>(M) * D, 0.0f);
      for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t d = 0; d < D; ++d) {
          double acc = 0.0;
          for (uint32_t s = 0; s < HC; ++s) {
            const float gv = gate_ref[static_cast<size_t>(m) * FLAT + s * D + d];
            acc += static_cast<double>(x_norm[static_cast<size_t>(m) * FLAT + s * D + d]) *
                   (1.0f / (1.0f + std::exp(-gv)));
          }
          mixed_ref[static_cast<size_t>(m) * D + d] = static_cast<float>(acc) * inv_hc;
        }
      }
      std::vector<float> mixed_got(mixed_ref.size(), -66.0f);
      cl_xmx::launch_nd(ugeo.groups_x, 1u, ugeo.local_x, 8u, [&] {
        if (mode == 0) {
          hc_up_mix_collapse_w4_sym_g32(w_up_w4s.data(), lo_ref.data(), x_norm.data(),
                                        mixed_got.data(), M, D, LR, HC, ugeo.k_par);
        } else if (mode == 1) {
          hc_up_mix_collapse_w4_asym_g32(w_up_w4a.data(), lo_ref.data(), x_norm.data(),
                                         mixed_got.data(), M, D, LR, HC, ugeo.k_par);
        } else {
          hc_up_mix_collapse_w8_g32(w_up_w8.data(), lo_ref.data(), x_norm.data(),
                                    mixed_got.data(), M, D, LR, HC, ugeo.k_par);
        }
      });
      ASSERT_TRUE(max_abs_diff(mixed_ref, mixed_got) < 1e-3);
      ASSERT_TRUE(cosine_sim(mixed_ref, mixed_got) >= 0.99999);
    }
  }

  // 3. Safety guard: local_x = 256 (> 128) must early-return without touching outputs on
  //    dense m4/v18/wide (2 KiB SLM) and hc_down (2 KiB SLM).
  {
    std::vector<float> A(4u * FLAT, 1.0f);
    std::vector<float> C_out(4u * LR, -321.0f);
    std::vector<float> lo_out(4u * LR, -654.0f), inj_out(4u * HC, -987.0f);
    cl_xmx::launch_nd(1u, 1u, 256u, 8u, [&] {
      mtp_small_m_matmul_w4_xe_m4_v18(w_dn_w4s.data(), A.data(), C_out.data(), 4u, LR, FLAT, 0u,
                                      0u, 1u);
      mtp_small_m_matmul_wide_w8_xe_v18(w_dn_w8.data(), A.data(), C_out.data(), 4u, LR, FLAT, 0u,
                                        0u, 1u);
      hc_down_silu_split_w8_g32_fp16inj_m4(w_dn_w8.data(), w_inj_fp16.data(), A.data(),
                                           lo_out.data(), inj_out.data(), 4u, LR, FLAT, LR, HC);
      hc_down_silu_split_w4_sym_g32_fp16inj(w_dn_w4s.data(), w_inj_fp16.data(), A.data(),
                                            lo_out.data(), inj_out.data(), 4u, LR, FLAT, LR, HC);
    });
    ASSERT_EQ(C_out[0], -321.0f);
    ASSERT_EQ(lo_out[0], -654.0f);
    ASSERT_EQ(inj_out[0], -987.0f);
  }
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
