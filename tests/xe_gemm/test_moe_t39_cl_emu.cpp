// Ticket 39 -- host multi-threaded OpenCL-C-as-C++ execution of the PRODUCTION expert-persistent
// multi-tile grouped-MoE W4_XE g32 kernels (`moe_gu_w4_sym_g32_persist_m16` &
// `moe_dn_w4_sym_g32_persist_m16`) against the existing flat-tile reference kernels & CPU oracle.

#include "test_harness.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "arcjet/cpu_ops.h"
#include "../xe_seq/cl_xmx_cpu_shim.h"

// Shared helpers from xe_quant_dequant.h and xe_gemm_moe_m16.cl:
inline float u16_to_f32(ushort h) { return (float)as_half(h); }
inline ulong soa_sg8_idx(uint nb, uint kg, uint num_kg, uint lane) {
  return ((ulong)nb * (ulong)num_kg + (ulong)kg) * 8ul + (ulong)lane;
}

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

#define M16_STORE_MID_8X8_F16(Mid_u, m0, row_off, m_cnt, cn, N, N_pad, gv, uv, asc)               \
  do {                                                                                             \
    if ((cn) < (N_pad)) {                                                                          \
      float8 _s = float8(0.0f);                                                                    \
      if ((cn) < (N)) {                                                                            \
        const float8 _g = (gv) * (asc);                                                            \
        const float8 _u = (uv) * (asc);                                                            \
        _s = (_g / (float8(1.0f) + exp(-_g))) * _u;                                                \
      }                                                                                            \
      const uint _r0 = (row_off);                                                                  \
      half* _p = reinterpret_cast<half*>(Mid_u) + (ulong)((m0) + _r0) * (ulong)(N_pad) + (cn);     \
      if (_r0 + 0u < (m_cnt)) _p[0u * (N_pad)] = (half)_s.s0;                                      \
      if (_r0 + 1u < (m_cnt)) _p[1u * (N_pad)] = (half)_s.s1;                                      \
      if (_r0 + 2u < (m_cnt)) _p[2u * (N_pad)] = (half)_s.s2;                                      \
      if (_r0 + 3u < (m_cnt)) _p[3u * (N_pad)] = (half)_s.s3;                                      \
      if (_r0 + 4u < (m_cnt)) _p[4u * (N_pad)] = (half)_s.s4;                                      \
      if (_r0 + 5u < (m_cnt)) _p[5u * (N_pad)] = (half)_s.s5;                                      \
      if (_r0 + 6u < (m_cnt)) _p[6u * (N_pad)] = (half)_s.s6;                                      \
      if (_r0 + 7u < (m_cnt)) _p[7u * (N_pad)] = (half)_s.s7;                                      \
    }                                                                                              \
  } while (0)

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
    const half _h0 = (half)(_v0_ok ? (A0) : 0.0f);                                                 \
    const half _h1 = (half)(_v1_ok ? (A1) : 0.0f);                                                 \
    if (_p0_ok) Mid_slm[(R)][_c0] = _h0;                                                           \
    if (_p1_ok) Mid_slm[(R)][_c1] = _h1;                                                           \
    const float _mx = sub_group_reduce_max(fmax(fabs((float)_h0), fabs((float)_h1)));              \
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
      _M16_ST_SLM_ROW(0u, _s00.s0, _s01.s0);                                                       \
      _M16_ST_SLM_ROW(1u, _s00.s1, _s01.s1);                                                       \
      _M16_ST_SLM_ROW(2u, _s00.s2, _s01.s2);                                                       \
      _M16_ST_SLM_ROW(3u, _s00.s3, _s01.s3);                                                       \
      _M16_ST_SLM_ROW(4u, _s00.s4, _s01.s4);                                                       \
      _M16_ST_SLM_ROW(5u, _s00.s5, _s01.s5);                                                       \
      _M16_ST_SLM_ROW(6u, _s00.s6, _s01.s6);                                                       \
      _M16_ST_SLM_ROW(7u, _s00.s7, _s01.s7);                                                       \
    }                                                                                              \
    {                                                                                              \
      const float8 _as1 = m16_load_sc8_idx(X_scale, sorted_token_ids, m0, 8u, m_cnt);              \
      const float8 _g0 = g10 * _as1, _g1 = g11 * _as1;                                             \
      const float8 _s10 = (_g0 / (float8(1.0f) + exp(-_g0))) * (u10 * _as1);                       \
      const float8 _s11 = (_g1 / (float8(1.0f) + exp(-_g1))) * (u11 * _as1);                       \
      _M16_ST_SLM_ROW(8u, _s10.s0, _s11.s0);                                                       \
      _M16_ST_SLM_ROW(9u, _s10.s1, _s11.s1);                                                       \
      _M16_ST_SLM_ROW(10u, _s10.s2, _s11.s2);                                                      \
      _M16_ST_SLM_ROW(11u, _s10.s3, _s11.s3);                                                      \
      _M16_ST_SLM_ROW(12u, _s10.s4, _s11.s4);                                                      \
      _M16_ST_SLM_ROW(13u, _s10.s5, _s11.s5);                                                      \
      _M16_ST_SLM_ROW(14u, _s10.s6, _s11.s6);                                                      \
      _M16_ST_SLM_ROW(15u, _s10.s7, _s11.s7);                                                      \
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
        const float4 _fv = float4((float)Mid_slm[l_row][_b + 0u], (float)Mid_slm[l_row][_b + 1u],  \
                                  (float)Mid_slm[l_row][_b + 2u], (float)Mid_slm[l_row][_b + 3u]); \
        _dst[_k4] = as_uint(convert_char4_sat_rte(_fv * _inv));                                    \
      }                                                                                            \
    }                                                                                              \
  } while (0)

#include "moe_base_kernels.inc"
#include "moe_m16_t39_kernels.inc"

namespace {

std::vector<float> rand_f32(size_t n, uint32_t seed, float lo = -0.35f, float hi = 0.35f) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<float> v(n);
  for (auto& x : v) x = dist(rng);
  return v;
}

void quantize_rows_i8(const std::vector<float>& src, uint32_t rows, uint32_t K, uint32_t K_pad,
                      std::vector<uint32_t>& dst_i8, std::vector<float>& dst_scale) {
  dst_i8.assign(static_cast<size_t>(rows) * (K_pad / 4u), 0u);
  dst_scale.assign(rows, 0.0f);
  for (uint32_t r = 0; r < rows; ++r) {
    float rmax = 0.0f;
    for (uint32_t k = 0; k < K; ++k) rmax = std::fmax(rmax, std::fabs(src[static_cast<size_t>(r) * K + k]));
    dst_scale[r] = (rmax > 0.0f) ? (rmax / 127.0f) : 0.0f;
    const float inv = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
    int8_t* row_b = reinterpret_cast<int8_t*>(dst_i8.data() + static_cast<size_t>(r) * (K_pad / 4u));
    for (uint32_t k = 0; k < K; ++k) {
      row_b[k] = sat_rte_i8(src[static_cast<size_t>(r) * K + k] * inv);
    }
  }
}

}  // namespace

ARCJET_TEST(moe_t39_cl_emu_expert_persistent_multi_tile_bit_exact) {
  // Test both power-of-2 inter=64 and non-multiple-of-32 inter=52 (N_pad=64) with hot experts
  // receiving > 32 tokens (3 m16 iterations in a single persistent WG!).
  for (uint32_t inter : {64u, 52u}) {
    constexpr uint32_t D = 256u, NUM_EXP = 6u, TOP_K = 4u, T = 24u;
    const uint32_t P = T * TOP_K;  // 96 pairs -> hot expert 1 gets ~40 pairs (3 m16 tiles!)
    const uint32_t inter_pad = ((inter + 31u) / 32u) * 32u;

    const size_t gu_exp_bytes = arcjet::cpu::w4_xe_bytes(inter, D, 32u, false);
    const size_t dn_exp_bytes = arcjet::cpu::w4_xe_bytes(D, inter, 32u, false);
    std::vector<uint8_t> wg_pack(NUM_EXP * gu_exp_bytes, 0u);
    std::vector<uint8_t> wu_pack(NUM_EXP * gu_exp_bytes, 0u);
    std::vector<uint8_t> wd_pack(NUM_EXP * dn_exp_bytes, 0u);

    auto pack_sym_w4 = [](uint32_t rows, uint32_t cols, uint8_t* dst, uint32_t seed) {
      const uint32_t ng = (cols + 31u) / 32u;
      std::vector<uint8_t> q4(static_cast<size_t>(rows) * cols);
      std::vector<uint16_t> sc(static_cast<size_t>(rows) * ng);
      std::mt19937 rng(seed);
      for (auto& q : q4) q = static_cast<uint8_t>(rng() & 0x0Fu);
      for (auto& s : sc) s = arcjet::cpu::fp32_to_fp16(0.02f * (1.0f + static_cast<float>(rng() % 4u)));
      arcjet::cpu::pack_w4_xe(q4.data(), sc.data(), nullptr, dst, rows, cols, 32u);
    };
    for (uint32_t e = 0; e < NUM_EXP; ++e) {
      pack_sym_w4(inter, D, wg_pack.data() + e * gu_exp_bytes, 5100u + e);
      pack_sym_w4(inter, D, wu_pack.data() + e * gu_exp_bytes, 5200u + e);
      pack_sym_w4(D, inter, wd_pack.data() + e * dn_exp_bytes, 5300u + e);
    }

    const auto x_f32 = rand_f32(static_cast<size_t>(T) * D, 5400u + inter);
    std::vector<uint32_t> x_i8;
    std::vector<float> x_sc;
    quantize_rows_i8(x_f32, T, D, D, x_i8, x_sc);

    // Skewed routing: expert 1 gets 37 tokens (3 tiles: 16 + 16 + 5), expert 3 gets 24 (16 + 8),
    // expert 0 is completely inactive (0 tokens), remaining experts get <= 17 tokens.
    std::vector<uint32_t> expert_ids(P);
    std::vector<float> expert_weights(P);
    for (uint32_t t = 0; t < T; ++t) {
      expert_ids[t * TOP_K + 0] = 1u;
      expert_ids[t * TOP_K + 1] = (t < 13u) ? 2u : 3u;
      expert_ids[t * TOP_K + 2] = (t < 13u) ? 1u : 4u;
      expert_ids[t * TOP_K + 3] = (t % 2u == 0u) ? 3u : 5u;
      expert_weights[t * TOP_K + 0] = 0.40f;
      expert_weights[t * TOP_K + 1] = 0.30f;
      expert_weights[t * TOP_K + 2] = 0.20f;
      expert_weights[t * TOP_K + 3] = 0.10f;
    }

    // ---- Run A: Baseline flat m16 tiles (moe_gu_w4_sym_g32_fused_i8 + moe_dn_w4_sym_g32_m16) ----
    std::vector<uint32_t> curs_ref(256, 0u), tc_ref(16, 0u), stoks_ref(P, 0u), inv_ref(P, 0u);
    std::vector<uint4> td_ref(256);
    cl_xmx::launch_nd(1u, 1u, 256u, 8u, [&] {
      moe_sort_histogram_and_tiles(expert_ids.data(), P, 16u, curs_ref.data(), td_ref.data(),
                                   tc_ref.data());
    });
    cl_xmx::launch_nd((P + 63u) / 64u, 1u, 64u, 8u, [&] {
      moe_sort_scatter(expert_ids.data(), P, TOP_K, curs_ref.data(), stoks_ref.data(),
                       inv_ref.data());
    });
    std::vector<uint32_t> mid_i8_ref(static_cast<size_t>(P) * (inter_pad / 4u), 0u);
    std::vector<float> mid_sc_ref(P, 0.0f);
    std::vector<float> out_ref(static_cast<size_t>(P) * D, -99.0f);
    std::vector<float> y_ref(static_cast<size_t>(T) * D, -99.0f);

    cl_xmx::launch_nd(tc_ref[0], 1u, 256u, 8u, [&] {
      moe_gu_w4_sym_g32_fused_i8(wg_pack.data(), wu_pack.data(), gu_exp_bytes, gu_exp_bytes,
                                 x_i8.data(), x_sc.data(), stoks_ref.data(), mid_i8_ref.data(),
                                 mid_sc_ref.data(), td_ref.data(), tc_ref.data(), inter, inter_pad,
                                 D);
    });
    cl_xmx::launch_nd((D + 511u) / 512u, tc_ref[0], 128u, 8u, [&] {
      moe_dn_w4_sym_g32_m16(wd_pack.data(), dn_exp_bytes, mid_i8_ref.data(), mid_sc_ref.data(),
                            out_ref.data(), td_ref.data(), tc_ref.data(), D, inter_pad);
    });
    cl_xmx::launch_nd(((D / 4u) + 63u) / 64u, T, 64u, 8u, [&] {
      moe_weighted_reduce_f32_vec4(reinterpret_cast<const float4*>(out_ref.data()), inv_ref.data(),
                                   expert_weights.data(), reinterpret_cast<float4*>(y_ref.data()),
                                   T, TOP_K, D / 4u);
    });

    // ---- Run B: T39 Expert-Persistent Multi-Tile M-Loop (tile_m = 0xFFFFFFFFu) ----
    std::vector<uint32_t> curs_p(256, 0u), tc_p(16, 0u);
    std::vector<uint4> td_p(256);
    cl_xmx::launch_nd(1u, 1u, 256u, 8u, [&] {
      moe_sort_histogram_and_tiles(expert_ids.data(), P, 0xFFFFFFFFu, curs_p.data(), td_p.data(),
                                   tc_p.data());
    });
    ASSERT_EQ(tc_p[0], 5u);  // Exactly 5 active experts (expert 0 has count == 0)

    // Use identical sorted_token_ids & inv_pos order from scatter so per-row index comparison on
    // Mid_i8, Mid_scale, Out_f32 AND final Y_out is 100% deterministic & byte-comparable!
    std::vector<uint32_t> mid_f16_p(static_cast<size_t>(P) * (inter_pad / 2u), 0u);
    std::vector<uint32_t> mid_i8_p(static_cast<size_t>(P) * (inter_pad / 4u), 0u);
    std::vector<float> mid_sc_p(P, 0.0f);
    std::vector<float> out_p(static_cast<size_t>(P) * D, -77.0f);
    std::vector<float> y_p(static_cast<size_t>(T) * D, -77.0f);

    cl_xmx::launch_nd((inter_pad + 31u) / 32u, tc_p[0], 64u, 8u, [&] {
      moe_gu_w4_sym_g32_persist_m16(wg_pack.data(), wu_pack.data(), gu_exp_bytes, gu_exp_bytes,
                                    x_i8.data(), x_sc.data(), stoks_ref.data(), mid_f16_p.data(),
                                    td_p.data(), tc_p.data(), inter, inter_pad, D);
    });
    cl_xmx::launch_nd(P, 1u, 32u, 8u, [&] {
      moe_prep_mid_f16_to_i8(mid_f16_p.data(), mid_i8_p.data(), mid_sc_p.data(), P, inter_pad);
    });
    cl_xmx::launch_nd((D + 255u) / 256u, tc_p[0], 128u, 8u, [&] {
      moe_dn_w4_sym_g32_persist_m16(wd_pack.data(), dn_exp_bytes, mid_i8_p.data(), mid_sc_p.data(),
                                    out_p.data(), td_p.data(), tc_p.data(), D, inter_pad);
    });
    cl_xmx::launch_nd(((D / 4u) + 63u) / 64u, T, 64u, 8u, [&] {
      moe_weighted_reduce_f32_vec4(reinterpret_cast<const float4*>(out_p.data()), inv_ref.data(),
                                   expert_weights.data(), reinterpret_cast<float4*>(y_p.data()), T,
                                   TOP_K, D / 4u);
    });

    ASSERT_EQ(std::memcmp(mid_sc_ref.data(), mid_sc_p.data(), mid_sc_ref.size() * sizeof(float)),
              0);
    ASSERT_EQ(std::memcmp(mid_i8_ref.data(), mid_i8_p.data(), mid_i8_ref.size() * sizeof(uint32_t)),
              0);
    ASSERT_EQ(std::memcmp(out_ref.data(), out_p.data(), out_ref.size() * sizeof(float)), 0);
    ASSERT_EQ(std::memcmp(y_ref.data(), y_p.data(), y_ref.size() * sizeof(float)), 0);
  }
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
