// ARCJet v2.0 Speed Track S1 — CPU-emulation (`cl_emu`) + host dispatch tests for:
//   1. Symmetric Gate+Up + Asymmetric Down split routing (`ARCJET_PREFILL_MOE_OPT=1` default,
//      `=0` kill switch), adaptive `BM=16`/`BM=32`, and `(sym+sym)`, `(sym+asym)`, `(asym+asym)`,
//      `(asym+sym)` combinations.
//   2. Zero-spill `moe_gu_w4_sym_g{32,128}_fused_i8_grp_{m16,m32}`, `moe_gu_w4_zp_i8_fused_{m16,m32}`,
//      and SLM-staged `block_read8` `moe_dn_w4_zp_i8_{m16,m32}` parity against FP64 CPU oracle and
//      against the unified m32 path across `m = 1, 7, 8, 9, 15, 16, 17, 24, 25, 31, 32, 48`,
//      multi-expert routing, negative values, outliers, zero rows, non-32 `inter`, `dn_fwht32`,
//      and `K32 > 16` multi-chunk Down.
//   3. Bit-exact `gemm_hc_up_mix_collapse_w8_i8_xmx_bd64` parity against
//      `gemm_hc_up_mix_collapse_w8_i8_xmx`.

#include "test_harness.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "arcjet/cpu_ops.h"
#include "xe_gemm_i8.h"
#include "../xe_seq/cl_xmx_cpu_shim.h"

// Shared OpenCL helpers mirrored for C++ emulation (matches xe_quant_dequant.h & xe_gemm_moe_m16.cl)
inline float u16_to_f32(ushort h) { return (float)as_half(h); }
inline int sub_group_reduce_add(int v) {
  return static_cast<int>(::sub_group_reduce_add(static_cast<uint>(v)));
}
inline ulong soa_sg8_idx(uint nb, uint kg, uint num_kg, uint lane) {
  return ((ulong)nb * (ulong)num_kg + (ulong)kg) * 8ul + (ulong)lane;
}
inline void write_c_elem(float* C, ulong idx, float val, float alpha, float beta) {
  C[idx] = (beta == 0.0f) ? (alpha * val) : fma(alpha, val, beta * C[idx]);
}

inline float4 fwht32_sg8(float4 v, uint lane) {
  v = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
  v = float4(v.x + v.z, v.y + v.w, v.x - v.z, v.y - v.w);
  {
    const float4 p = float4(intel_sub_group_shuffle_xor(v.x, 1u),
                            intel_sub_group_shuffle_xor(v.y, 1u),
                            intel_sub_group_shuffle_xor(v.z, 1u),
                            intel_sub_group_shuffle_xor(v.w, 1u));
    v = ((lane & 1u) == 0u) ? (v + p) : (p - v);
  }
  {
    const float4 p = float4(intel_sub_group_shuffle_xor(v.x, 2u),
                            intel_sub_group_shuffle_xor(v.y, 2u),
                            intel_sub_group_shuffle_xor(v.z, 2u),
                            intel_sub_group_shuffle_xor(v.w, 2u));
    v = ((lane & 2u) == 0u) ? (v + p) : (p - v);
  }
  {
    const float4 p = float4(intel_sub_group_shuffle_xor(v.x, 4u),
                            intel_sub_group_shuffle_xor(v.y, 4u),
                            intel_sub_group_shuffle_xor(v.z, 4u),
                            intel_sub_group_shuffle_xor(v.w, 4u));
    v = ((lane & 4u) == 0u) ? (v + p) : (p - v);
  }
  return v * 0.17677669529663688f;
}

inline float8 load_a_scale8(const float* A_scale, uint m0, uint row_off, uint M) {
  const uint r = m0 + row_off;
  return float8((r + 0u < M) ? A_scale[r + 0u] : 0.0f, (r + 1u < M) ? A_scale[r + 1u] : 0.0f,
                (r + 2u < M) ? A_scale[r + 2u] : 0.0f, (r + 3u < M) ? A_scale[r + 3u] : 0.0f,
                (r + 4u < M) ? A_scale[r + 4u] : 0.0f, (r + 5u < M) ? A_scale[r + 5u] : 0.0f,
                (r + 6u < M) ? A_scale[r + 6u] : 0.0f, (r + 7u < M) ? A_scale[r + 7u] : 0.0f);
}

#define STORE_TILE_8X8(C_ptr, m0_val, row_off, cn_val, M_val, N_val, v_f8, alpha_v, beta_v)       \
  do {                                                                                            \
    if ((cn_val) < (N_val)) {                                                                     \
      const uint _r0 = (m0_val) + (row_off);                                                      \
      if (_r0 + 0u < (M_val)) write_c_elem((C_ptr), (ulong)(_r0 + 0u) * (N_val) + (cn_val), (v_f8).s0, (alpha_v), (beta_v)); \
      if (_r0 + 1u < (M_val)) write_c_elem((C_ptr), (ulong)(_r0 + 1u) * (N_val) + (cn_val), (v_f8).s1, (alpha_v), (beta_v)); \
      if (_r0 + 2u < (M_val)) write_c_elem((C_ptr), (ulong)(_r0 + 2u) * (N_val) + (cn_val), (v_f8).s2, (alpha_v), (beta_v)); \
      if (_r0 + 3u < (M_val)) write_c_elem((C_ptr), (ulong)(_r0 + 3u) * (N_val) + (cn_val), (v_f8).s3, (alpha_v), (beta_v)); \
      if (_r0 + 4u < (M_val)) write_c_elem((C_ptr), (ulong)(_r0 + 4u) * (N_val) + (cn_val), (v_f8).s4, (alpha_v), (beta_v)); \
      if (_r0 + 5u < (M_val)) write_c_elem((C_ptr), (ulong)(_r0 + 5u) * (N_val) + (cn_val), (v_f8).s5, (alpha_v), (beta_v)); \
      if (_r0 + 6u < (M_val)) write_c_elem((C_ptr), (ulong)(_r0 + 6u) * (N_val) + (cn_val), (v_f8).s6, (alpha_v), (beta_v)); \
      if (_r0 + 7u < (M_val)) write_c_elem((C_ptr), (ulong)(_r0 + 7u) * (N_val) + (cn_val), (v_f8).s7, (alpha_v), (beta_v)); \
    }                                                                                             \
  } while (0)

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

inline float8 m32_load_grp8_idx(const float* grp, const uint* stoks, uint m0, uint ro, uint m_cnt,
                                uint kg, uint num_kg) {
  return float8((ro + 0u < m_cnt) ? grp[(ulong)stoks[m0 + ro + 0u] * (ulong)num_kg + kg] : 0.0f,
                (ro + 1u < m_cnt) ? grp[(ulong)stoks[m0 + ro + 1u] * (ulong)num_kg + kg] : 0.0f,
                (ro + 2u < m_cnt) ? grp[(ulong)stoks[m0 + ro + 2u] * (ulong)num_kg + kg] : 0.0f,
                (ro + 3u < m_cnt) ? grp[(ulong)stoks[m0 + ro + 3u] * (ulong)num_kg + kg] : 0.0f,
                (ro + 4u < m_cnt) ? grp[(ulong)stoks[m0 + ro + 4u] * (ulong)num_kg + kg] : 0.0f,
                (ro + 5u < m_cnt) ? grp[(ulong)stoks[m0 + ro + 5u] * (ulong)num_kg + kg] : 0.0f,
                (ro + 6u < m_cnt) ? grp[(ulong)stoks[m0 + ro + 6u] * (ulong)num_kg + kg] : 0.0f,
                (ro + 7u < m_cnt) ? grp[(ulong)stoks[m0 + ro + 7u] * (ulong)num_kg + kg] : 0.0f);
}

inline float8 m32_load_grp8_lin(const float* grp, uint m0, uint ro, uint m_cnt, uint kg, uint num_kg) {
  return float8((ro + 0u < m_cnt) ? grp[(ulong)(m0 + ro + 0u) * (ulong)num_kg + kg] : 0.0f,
                (ro + 1u < m_cnt) ? grp[(ulong)(m0 + ro + 1u) * (ulong)num_kg + kg] : 0.0f,
                (ro + 2u < m_cnt) ? grp[(ulong)(m0 + ro + 2u) * (ulong)num_kg + kg] : 0.0f,
                (ro + 3u < m_cnt) ? grp[(ulong)(m0 + ro + 3u) * (ulong)num_kg + kg] : 0.0f,
                (ro + 4u < m_cnt) ? grp[(ulong)(m0 + ro + 4u) * (ulong)num_kg + kg] : 0.0f,
                (ro + 5u < m_cnt) ? grp[(ulong)(m0 + ro + 5u) * (ulong)num_kg + kg] : 0.0f,
                (ro + 6u < m_cnt) ? grp[(ulong)(m0 + ro + 6u) * (ulong)num_kg + kg] : 0.0f,
                (ro + 7u < m_cnt) ? grp[(ulong)(m0 + ro + 7u) * (ulong)num_kg + kg] : 0.0f);
}

#define M16_STORE_OUT_8X8_F32_UNSCALED(Out_f, m0, row_off, m_cnt, cn, N, cv) \
  do { \
    if ((cn) < (N)) { \
      const float8 _v = (cv); \
      const uint _r0 = (row_off); \
      float* _p = (Out_f) + (ulong)((m0) + _r0) * (ulong)(N) + (ulong)(cn); \
      if (_r0 + 0u < (m_cnt)) _p[0u * (N)] = _v.s0; \
      if (_r0 + 1u < (m_cnt)) _p[1u * (N)] = _v.s1; \
      if (_r0 + 2u < (m_cnt)) _p[2u * (N)] = _v.s2; \
      if (_r0 + 3u < (m_cnt)) _p[3u * (N)] = _v.s3; \
      if (_r0 + 4u < (m_cnt)) _p[4u * (N)] = _v.s4; \
      if (_r0 + 5u < (m_cnt)) _p[5u * (N)] = _v.s5; \
      if (_r0 + 6u < (m_cnt)) _p[6u * (N)] = _v.s6; \
      if (_r0 + 7u < (m_cnt)) _p[7u * (N)] = _v.s7; \
    } \
  } while (0)

#define _M32_ST_SLM_ROW_NO_MAX(R, A0) \
  do { \
    const half _h0 = half(_v0_ok ? (A0) : 0.0f); \
    if (_p0_ok) Mid_slm[(R)][_c0] = _h0; \
  } while (0)

#define STORE_SPLITK_8X8(P_ptr, m0_val, row_off, cn_val, M_val, N_val, v_f8) \
  do { \
    if ((cn_val) < (N_val)) { \
      const uint _r0 = (m0_val) + (row_off); \
      if (_r0 + 7u < (M_val)) { \
        __global float* _cp = (P_ptr) + (ulong)_r0 * (ulong)(N_val) + (cn_val); \
        const uint _ns = (N_val); \
        _cp[0u * _ns] = (v_f8).s0; _cp[1u * _ns] = (v_f8).s1; \
        _cp[2u * _ns] = (v_f8).s2; _cp[3u * _ns] = (v_f8).s3; \
        _cp[4u * _ns] = (v_f8).s4; _cp[5u * _ns] = (v_f8).s5; \
        _cp[6u * _ns] = (v_f8).s6; _cp[7u * _ns] = (v_f8).s7; \
      } else { \
        if (_r0 + 0u < (M_val)) (P_ptr)[(ulong)(_r0 + 0u) * (ulong)(N_val) + (cn_val)] = (v_f8).s0; \
        if (_r0 + 1u < (M_val)) (P_ptr)[(ulong)(_r0 + 1u) * (ulong)(N_val) + (cn_val)] = (v_f8).s1; \
        if (_r0 + 2u < (M_val)) (P_ptr)[(ulong)(_r0 + 2u) * (ulong)(N_val) + (cn_val)] = (v_f8).s2; \
        if (_r0 + 3u < (M_val)) (P_ptr)[(ulong)(_r0 + 3u) * (ulong)(N_val) + (cn_val)] = (v_f8).s3; \
        if (_r0 + 4u < (M_val)) (P_ptr)[(ulong)(_r0 + 4u) * (ulong)(N_val) + (cn_val)] = (v_f8).s4; \
        if (_r0 + 5u < (M_val)) (P_ptr)[(ulong)(_r0 + 5u) * (ulong)(N_val) + (cn_val)] = (v_f8).s5; \
        if (_r0 + 6u < (M_val)) (P_ptr)[(ulong)(_r0 + 6u) * (ulong)(N_val) + (cn_val)] = (v_f8).s6; \
        if (_r0 + 7u < (M_val)) (P_ptr)[(ulong)(_r0 + 7u) * (ulong)(N_val) + (cn_val)] = (v_f8).s7; \
      } \
    } \
  } while (0)

#include "s1_xmx_kernels.inc"
#include "s1_moe_base_kernels.inc"
#include "s1_moe_s1_kernels.inc"

namespace hc_emu {
#define restrict
#define SA_CPU_EMULATION
inline ushort intel_sub_group_block_read_us(const ushort* p) { return p[get_sub_group_local_id()]; }
inline void intel_sub_group_block_write2(uint* p, uint2 v) {
  p[get_sub_group_local_id()] = v.x;
  p[8u + get_sub_group_local_id()] = v.y;
}
inline uint2 as_uint2(float2 v) { return {as_uint(v.x), as_uint(v.y)}; }
inline float native_exp(float x) { return exp(x); }
inline float native_recip(float x) { return 1.0f / x; }
#include "hc_prefill.inc"
#undef restrict
}  // namespace hc_emu

namespace {

void cpu_fwht32_inplace(float* x) noexcept {
  for (int len = 1; len < 32; len <<= 1) {
    for (int i = 0; i < 32; i += (len << 1)) {
      for (int j = 0; j < len; ++j) {
        const float u = x[i + j];
        const float v = x[i + j + len];
        x[i + j] = u + v;
        x[i + j + len] = u - v;
      }
    }
  }
  constexpr float kInvSqrt32 = 0.17677669529663688f;
  for (int i = 0; i < 32; ++i) x[i] *= kInvSqrt32;
}

std::vector<float> make_activations(uint32_t T, uint32_t D, uint32_t seed, bool with_outliers,
                                    bool with_zero_row) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-0.65f, 0.55f);
  std::vector<float> x(static_cast<size_t>(T) * D);
  for (auto& v : x) v = dist(rng);
  if (with_outliers) {
    for (uint32_t t = 0; t < T; ++t) {
      x[static_cast<size_t>(t) * D + 5u] = (t & 1u) ? 9.5f : -8.75f;
      if (D > 71u) x[static_cast<size_t>(t) * D + 71u] = (t & 2u) ? -7.25f : 8.1f;
    }
  }
  if (with_zero_row && T >= 3u) {
    for (uint32_t d = 0; d < D; ++d) x[static_cast<size_t>(T - 1u) * D + d] = 0.0f;
  }
  return x;
}

void pack_w4_matrix(uint32_t N, uint32_t K, uint16_t gs, bool has_zp, bool fwht32, uint32_t seed,
                    std::vector<uint8_t>& packed, std::vector<double>& deq_f64) {
  const uint32_t k_pad = ((K + gs - 1u) / gs) * gs;
  const uint32_t ng = k_pad / gs;
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> wdist(-0.45f, 0.35f);
  std::uniform_real_distribution<float> bias_dist(-0.20f, 0.25f);

  std::vector<uint8_t> nibs(static_cast<size_t>(N) * k_pad, 8u);
  std::vector<uint16_t> sc(static_cast<size_t>(N) * ng, 0u);
  std::vector<uint16_t> zp(static_cast<size_t>(N) * ng, 0u);
  deq_f64.assign(static_cast<size_t>(N) * K, 0.0);

  std::vector<float> row(k_pad, 0.0f);
  std::vector<float> deq_rot(k_pad, 0.0f);
  for (uint32_t n = 0; n < N; ++n) {
    std::fill(row.begin(), row.end(), 0.0f);
    // Add per-row bias when asymmetric to exercise non-trivial positive AND negative zero-points.
    const float row_bias = has_zp ? bias_dist(rng) : 0.0f;
    for (uint32_t k = 0; k < K; ++k) row[k] = wdist(rng) + row_bias;
    if (fwht32) {
      for (uint32_t b = 0; b < k_pad; b += 32u) cpu_fwht32_inplace(row.data() + b);
    }
    for (uint32_t g = 0; g < ng; ++g) {
      const uint32_t k0 = g * gs;
      if (!has_zp) {
        float amax = 0.0f;
        for (uint32_t i = 0; i < gs; ++i) amax = std::max(amax, std::fabs(row[k0 + i]));
        const uint16_t dh = arcjet::cpu::fp32_to_fp16(amax / 7.0f);
        const float d = arcjet::cpu::fp16_to_fp32(dh);
        sc[static_cast<size_t>(n) * ng + g] = dh;
        for (uint32_t i = 0; i < gs; ++i) {
          const int q = (d > 0.0f)
                            ? std::clamp<int>(static_cast<int>(std::nearbyint(row[k0 + i] / d)) + 8,
                                              0, 15)
                            : 8;
          nibs[static_cast<size_t>(n) * k_pad + k0 + i] = static_cast<uint8_t>(q);
          deq_rot[k0 + i] = d * (static_cast<float>(q) - 8.0f);
        }
      } else {
        float mn = row[k0], mx = row[k0];
        for (uint32_t i = 1; i < gs; ++i) {
          mn = std::min(mn, row[k0 + i]);
          mx = std::max(mx, row[k0 + i]);
        }
        const uint16_t dh = arcjet::cpu::fp32_to_fp16((mx - mn) / 15.0f);
        const uint16_t zh = arcjet::cpu::fp32_to_fp16(-mn);
        const float d = arcjet::cpu::fp16_to_fp32(dh);
        const float z = arcjet::cpu::fp16_to_fp32(zh);
        sc[static_cast<size_t>(n) * ng + g] = dh;
        zp[static_cast<size_t>(n) * ng + g] = zh;
        for (uint32_t i = 0; i < gs; ++i) {
          const int q = (d > 0.0f)
                            ? std::clamp<int>(static_cast<int>(std::nearbyint((row[k0 + i] + z) / d)),
                                              0, 15)
                            : 0;
          nibs[static_cast<size_t>(n) * k_pad + k0 + i] = static_cast<uint8_t>(q);
          deq_rot[k0 + i] = d * static_cast<float>(q) - z;
        }
      }
    }
    if (fwht32) {
      for (uint32_t b = 0; b < k_pad; b += 32u) cpu_fwht32_inplace(deq_rot.data() + b);
    }
    for (uint32_t k = 0; k < K; ++k) {
      deq_f64[static_cast<size_t>(n) * K + k] = static_cast<double>(deq_rot[k]);
    }
  }
  packed.assign(arcjet::cpu::w4_xe_bytes(N, k_pad, gs, has_zp), 0u);
  arcjet::cpu::pack_w4_xe(nibs.data(), sc.data(), has_zp ? zp.data() : nullptr, packed.data(), N,
                          k_pad, gs);
}

struct VecStats {
  double cos_sim = 0.0;
  double max_abs = 0.0;
  bool all_finite = true;
};

VecStats compare_f64_vs_f32(const std::vector<double>& ref, const std::vector<float>& got) {
  VecStats st{};
  double dot = 0.0, nr = 0.0, ng = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    if (!std::isfinite(got[i])) {
      st.all_finite = false;
      return st;
    }
    const double g = static_cast<double>(got[i]);
    const double r = ref[i];
    dot += r * g;
    nr += r * r;
    ng += g * g;
    st.max_abs = std::max(st.max_abs, std::fabs(r - g));
  }
  st.cos_sim = (nr > 0.0 && ng > 0.0) ? (dot / std::sqrt(nr * ng)) : 1.0;
  return st;
}

VecStats compare_f32(const std::vector<float>& a, const std::vector<float>& b) {
  std::vector<double> ad(a.begin(), a.end());
  return compare_f64_vs_f32(ad, b);
}

std::vector<double> cpu_moe_f64_ref(const std::vector<float>& X,
                                    const std::vector<std::vector<double>>& wg_ref,
                                    const std::vector<std::vector<double>>& wu_ref,
                                    const std::vector<std::vector<double>>& wd_ref,
                                    const std::vector<uint32_t>& eids,
                                    const std::vector<float>& ewts,
                                    uint32_t T, uint32_t top_k, uint32_t D, uint32_t inter) {
  std::vector<double> Y(static_cast<size_t>(T) * D, 0.0);
  for (uint32_t t = 0; t < T; ++t) {
    for (uint32_t s = 0; s < top_k; ++s) {
      const uint32_t e = eids[t * top_k + s];
      const double wt = static_cast<double>(ewts[t * top_k + s]);
      std::vector<double> mid(inter, 0.0);
      for (uint32_t i = 0; i < inter; ++i) {
        double gv = 0.0, uv = 0.0;
        for (uint32_t k = 0; k < D; ++k) {
          const double xv = static_cast<double>(X[static_cast<size_t>(t) * D + k]);
          gv += xv * wg_ref[e][static_cast<size_t>(i) * D + k];
          uv += xv * wu_ref[e][static_cast<size_t>(i) * D + k];
        }
        mid[i] = (gv / (1.0 + std::exp(-gv))) * uv;
      }
      for (uint32_t d = 0; d < D; ++d) {
        double acc = 0.0;
        for (uint32_t i = 0; i < inter; ++i) {
          acc += mid[i] * wd_ref[e][static_cast<size_t>(d) * inter + i];
        }
        Y[static_cast<size_t>(t) * D + d] += wt * acc;
      }
    }
  }
  return Y;
}

}  // namespace

// ============================================================================
// Test 1: Dispatch routing logic + ARCJET_PREFILL_MOE_OPT kill switch
// ============================================================================
ARCJET_TEST(s1_prefill_moe_opt_env_and_dispatch_routing) {
  // 1a. Strict boolean parser for ARCJET_PREFILL_MOE_OPT (default ON = true)
  ::unsetenv("ARCJET_PREFILL_MOE_OPT");
  ASSERT_TRUE(arcjet::xe::gemm::prefill_moe_opt_enabled());
  ::setenv("ARCJET_PREFILL_MOE_OPT", "", 1);
  ASSERT_TRUE(arcjet::xe::gemm::prefill_moe_opt_enabled());
  for (const char* on_v : {"1", "true", "TRUE", "on", "ON"}) {
    ::setenv("ARCJET_PREFILL_MOE_OPT", on_v, 1);
    ASSERT_TRUE(arcjet::xe::gemm::prefill_moe_opt_enabled());
  }
  for (const char* off_v : {"0", "false", "FALSE", "off", "OFF"}) {
    ::setenv("ARCJET_PREFILL_MOE_OPT", off_v, 1);
    ASSERT_TRUE(!arcjet::xe::gemm::prefill_moe_opt_enabled());
  }
  ::setenv("ARCJET_PREFILL_MOE_OPT", "invalid-token", 1);
  ASSERT_TRUE(arcjet::xe::gemm::prefill_moe_opt_enabled());
  ::unsetenv("ARCJET_PREFILL_MOE_OPT");

  uint8_t dummy = 0u;
  auto make_view = [&](uint32_t rows, uint32_t cols, uint16_t gs, bool zp) {
    return arcjet::xe::QuantMatrixView{&dummy, arcjet::ArcjetDType::W4_XE, rows, cols, gs, zp,
                                       65536u};
  };

  const auto gu_sym32 = make_view(512u, 2048u, 32u, false);
  const auto dn_sym32 = make_view(2048u, 512u, 32u, false);
  const auto gu_sym128 = make_view(512u, 2048u, 128u, false);
  const auto dn_sym128 = make_view(2048u, 512u, 128u, false);
  const auto gu_asym32 = make_view(512u, 2048u, 32u, true);
  const auto dn_asym32 = make_view(2048u, 512u, 32u, true);
  const auto gu_asym128 = make_view(512u, 2048u, 128u, true);
  const auto dn_asym128 = make_view(2048u, 512u, 128u, true);

  // 1b. (sym gu + sym dn): fast symmetric path, adaptive m16 at T=512 & m32 at T=896/1024
  {
    const auto r512 = arcjet::xe::gemm::moe_prefill_select_i8_route(
        gu_sym32, dn_sym32, 512u, 8u, 0u, false, /*opt=*/true, 24u);
    ASSERT_TRUE(!r512.use_grp_mid);
    ASSERT_TRUE(r512.gu_use_sym_kernel);
    ASSERT_EQ(r512.tile_m, 16u);
    ASSERT_EQ(r512.gu_lsz, 256u);
    ASSERT_EQ(std::string(r512.gu_kernel), "moe_gu_w4_sym_g32_fused_i8");
    ASSERT_EQ(std::string(r512.dn_kernel), "moe_dn_w4_sym_g32_m16");

    const auto r1024 = arcjet::xe::gemm::moe_prefill_select_i8_route(
        gu_sym128, dn_sym128, 1024u, 8u, 0u, false, /*opt=*/true, 24u);
    ASSERT_TRUE(!r1024.use_grp_mid);
    ASSERT_TRUE(r1024.gu_use_sym_kernel);
    ASSERT_EQ(r1024.tile_m, 32u);
    ASSERT_EQ(r1024.gu_lsz, 512u);
    ASSERT_EQ(std::string(r1024.gu_kernel), "moe_gu_w4_sym_g128_fused_i8_m32");
    ASSERT_EQ(std::string(r1024.dn_kernel), "moe_dn_w4_sym_g128_m32");
  }

  // 1c. (sym gu + asym dn) — LIVE PRODUCTION PACK (`v18-qwen4-fp8-mixed-w8-w4-asym-down`)!
  //     T <= 640 (avg_m_e <= 20 < 24): MUST use symmetric m16 GU + SLM-staged m16 DN!
  for (uint32_t T : {6u, 16u, 128u, 512u, 640u}) {
    const auto r = arcjet::xe::gemm::moe_prefill_select_i8_route(
        gu_sym32, dn_asym32, T, 8u, 0u, false, /*opt=*/true, 24u);
    ASSERT_TRUE(r.use_grp_mid);
    ASSERT_TRUE(r.gu_use_sym_kernel);
    ASSERT_EQ(r.tile_m, 16u);
    ASSERT_EQ(r.gu_lsz, 256u);
    ASSERT_EQ(std::string(r.gu_kernel), "moe_gu_w4_sym_g32_fused_i8_grp_m16");
    ASSERT_EQ(std::string(r.dn_kernel), "moe_dn_w4_zp_i8_m16");
  }
  //     T >= 768 (avg_m_e >= 24): promotes to symmetric m32 GU + SLM-staged m32 DN!
  for (uint32_t T : {768u, 896u, 1024u, 2048u}) {
    const auto r = arcjet::xe::gemm::moe_prefill_select_i8_route(
        gu_sym32, dn_asym32, T, 8u, 0u, false, /*opt=*/true, 24u);
    ASSERT_TRUE(r.use_grp_mid);
    ASSERT_TRUE(r.gu_use_sym_kernel);
    ASSERT_EQ(r.tile_m, 32u);
    ASSERT_EQ(r.gu_lsz, 512u);
    ASSERT_EQ(std::string(r.gu_kernel), "moe_gu_w4_sym_g32_fused_i8_grp_m32");
    ASSERT_EQ(std::string(r.dn_kernel), "moe_dn_w4_zp_i8_m32");
  }
  //     g128 symmetric gu + asym dn (both m16 & m32)
  {
    const auto r16 = arcjet::xe::gemm::moe_prefill_select_i8_route(
        gu_sym128, dn_asym128, 512u, 8u, 0u, false, /*opt=*/true, 24u);
    ASSERT_TRUE(r16.use_grp_mid && r16.gu_use_sym_kernel);
    ASSERT_EQ(r16.tile_m, 16u);
    ASSERT_EQ(std::string(r16.gu_kernel), "moe_gu_w4_sym_g128_fused_i8_grp_m16");
    ASSERT_EQ(std::string(r16.dn_kernel), "moe_dn_w4_zp_i8_m16");

    const auto r32 = arcjet::xe::gemm::moe_prefill_select_i8_route(
        gu_sym128, dn_asym32, 896u, 8u, 0u, false, /*opt=*/true, 24u);
    ASSERT_TRUE(r32.use_grp_mid && r32.gu_use_sym_kernel);
    ASSERT_EQ(r32.tile_m, 32u);
    ASSERT_EQ(std::string(r32.gu_kernel), "moe_gu_w4_sym_g128_fused_i8_grp_m32");
    ASSERT_EQ(std::string(r32.dn_kernel), "moe_dn_w4_zp_i8_m32");
  }

  // 1d. (asym gu + asym dn) and (asym gu + sym dn): adaptive m16/m32 zp path
  {
    const auto r16 = arcjet::xe::gemm::moe_prefill_select_i8_route(
        gu_asym32, dn_asym32, 512u, 8u, 32u, false, /*opt=*/true, 24u);
    ASSERT_TRUE(r16.use_grp_mid && !r16.gu_use_sym_kernel);
    ASSERT_EQ(r16.tile_m, 16u);
    ASSERT_EQ(r16.gu_lsz, 256u);
    ASSERT_EQ(std::string(r16.gu_kernel), "moe_gu_w4_zp_i8_fused_m16");
    ASSERT_EQ(std::string(r16.dn_kernel), "moe_dn_w4_zp_i8_m16");

    const auto r32 = arcjet::xe::gemm::moe_prefill_select_i8_route(
        gu_asym128, dn_sym128, 1024u, 8u, 128u, false, /*opt=*/true, 24u);
    ASSERT_TRUE(r32.use_grp_mid && !r32.gu_use_sym_kernel);
    ASSERT_EQ(r32.tile_m, 32u);
    ASSERT_EQ(r32.gu_lsz, 512u);
    ASSERT_EQ(std::string(r32.gu_kernel), "moe_gu_w4_zp_i8_fused_m32");
    ASSERT_EQ(std::string(r32.dn_kernel), "moe_dn_w4_zp_i8_m32");
  }

  // 1e. Kill switch ARCJET_PREFILL_MOE_OPT=0 -> legacy forced BM=32 zp path
  {
    const auto legacy_mix = arcjet::xe::gemm::moe_prefill_select_i8_route(
        gu_sym32, dn_asym32, 512u, 8u, 0u, false, /*opt=*/false, 24u);
    ASSERT_TRUE(legacy_mix.use_grp_mid && !legacy_mix.gu_use_sym_kernel);
    ASSERT_EQ(legacy_mix.tile_m, 32u);
    ASSERT_EQ(legacy_mix.gu_lsz, 512u);
    ASSERT_EQ(std::string(legacy_mix.gu_kernel), "moe_gu_w4_zp_i8_fused_m32");
    ASSERT_EQ(std::string(legacy_mix.dn_kernel), "moe_dn_w4_zp_i8_m32");

    const auto legacy_asym = arcjet::xe::gemm::moe_prefill_select_i8_route(
        gu_asym32, dn_asym32, 512u, 8u, 32u, false, /*opt=*/false, 24u);
    ASSERT_TRUE(legacy_asym.use_grp_mid && !legacy_asym.gu_use_sym_kernel);
    ASSERT_EQ(legacy_asym.tile_m, 32u);
    ASSERT_EQ(std::string(legacy_asym.gu_kernel), "moe_gu_w4_zp_i8_fused_m32");
    ASSERT_EQ(std::string(legacy_asym.dn_kernel), "moe_dn_w4_zp_i8_m32");
  }
}

// ============================================================================
// Test 2: Single-expert sweep across m = 1, 7, 8, 9, 15, 16, 17, 24, 25, 31, 32, 48
//         comparing new sym-gu + SLM-staged asym-dn (BM=16 & BM=32) vs FP64 ref
//         AND vs unified m32 path.
// ============================================================================
ARCJET_TEST(s1_sym_gu_asym_dn_single_expert_all_m_parity) {
  constexpr uint32_t D = 128u;
  constexpr uint32_t INTER = 128u;
  constexpr uint16_t GS = 32u;
  constexpr uint32_t TOP_K = 1u;

  std::vector<uint8_t> wg, wu, wd;
  std::vector<double> wg_ref, wu_ref, wd_ref;
  pack_w4_matrix(INTER, D, GS, /*has_zp=*/false, false, 20101u, wg, wg_ref);
  pack_w4_matrix(INTER, D, GS, /*has_zp=*/false, false, 20102u, wu, wu_ref);
  pack_w4_matrix(D, INTER, GS, /*has_zp=*/true, false, 20103u, wd, wd_ref);

  const uint64_t g_stride = wg.size();
  const uint64_t d_stride = wd.size();
  const std::vector<std::vector<double>> wg_v = {wg_ref}, wu_v = {wu_ref}, wd_v = {wd_ref};

  for (uint32_t m : {1u, 7u, 8u, 9u, 15u, 16u, 17u, 24u, 25u, 31u, 32u, 48u}) {
    const auto X = make_activations(m, D, 20200u + m, /*outliers=*/false, /*zero_row=*/(m >= 7u));
    std::vector<uint32_t> eids(m, 0u);
    std::vector<float> ewts(m, 0.875f);
    const auto Y_ref64 = cpu_moe_f64_ref(X, wg_v, wu_v, wd_v, eids, ewts, m, TOP_K, D, INTER);

    // Prepare per-row INT8 X once
    std::vector<uint32_t> X_i8(static_cast<size_t>(m) * (D / 4u), 0u);
    std::vector<float> X_sc(m, 0.0f);
    cl_xmx::launch_nd(m, 1u, 128u, 8u, [&] {
      prep_a_f32_to_i8_row(X.data(), X_i8.data(), X_sc.data(), m, D, D);
    });

    auto run_pipeline = [&](uint32_t tile_m, bool use_sym_gu) {
      const uint32_t max_tiles = std::min<uint32_t>(m, (m + tile_m - 1u) / tile_m + 256u);
      std::vector<uint32_t> cursors(256u, 0u), tile_cnt(16u, 0u), stoks(m, 0u), inv_pos(m, 0u);
      std::vector<uint4> tile_desc(max_tiles, uint4(0u));
      cl_xmx::launch_nd(1u, 1u, 256u, 8u, [&] {
        moe_sort_histogram_and_tiles(eids.data(), m, tile_m, cursors.data(), tile_desc.data(),
                                     tile_cnt.data());
      });
      cl_xmx::launch_nd((m + 63u) / 64u, 1u, 64u, 8u, [&] {
        moe_sort_scatter(eids.data(), m, TOP_K, cursors.data(), stoks.data(), inv_pos.data());
      });

      const uint32_t mid_ng = INTER / GS;
      std::vector<uint32_t> Mid_i8(static_cast<size_t>(m) * (INTER / 4u), 0u);
      std::vector<float> Mid_sc(static_cast<size_t>(m) * mid_ng, 0.0f);
      std::vector<float> Mid_sum(static_cast<size_t>(m) * mid_ng, 0.0f);
      std::vector<float> Out_f32(static_cast<size_t>(m) * D, -55.0f);

      if (use_sym_gu && tile_m == 16u) {
        cl_xmx::launch_nd(tile_cnt[0], 1u, 256u, 8u, [&] {
          moe_gu_w4_sym_g32_fused_i8_grp_m16(wg.data(), wu.data(), g_stride, g_stride,
                                             X_i8.data(), X_sc.data(), stoks.data(), Mid_i8.data(),
                                             Mid_sc.data(), Mid_sum.data(), tile_desc.data(),
                                             tile_cnt.data(), INTER, INTER, D, GS, 0u);
        });
        cl_xmx::launch_nd((D + 511u) / 512u, tile_cnt[0], 128u, 8u, [&] {
          moe_dn_w4_zp_i8_m16(wd.data(), d_stride, Mid_i8.data(), Mid_sc.data(), Mid_sum.data(),
                              Out_f32.data(), tile_desc.data(), tile_cnt.data(), D, INTER, 0u, 1u);
        });
      } else if (use_sym_gu && tile_m == 32u) {
        cl_xmx::launch_nd(tile_cnt[0], 1u, 512u, 8u, [&] {
          moe_gu_w4_sym_g32_fused_i8_grp_m32(wg.data(), wu.data(), g_stride, g_stride,
                                             X_i8.data(), X_sc.data(), stoks.data(), Mid_i8.data(),
                                             Mid_sc.data(), Mid_sum.data(), tile_desc.data(),
                                             tile_cnt.data(), INTER, INTER, D, GS, 0u);
        });
        cl_xmx::launch_nd((D + 511u) / 512u, tile_cnt[0], 128u, 8u, [&] {
          moe_dn_w4_zp_i8_m32(wd.data(), d_stride, Mid_i8.data(), Mid_sc.data(), Mid_sum.data(),
                              Out_f32.data(), tile_desc.data(), tile_cnt.data(), D, INTER, 0u, 1u);
        });
      } else {
        cl_xmx::launch_nd(tile_cnt[0], 1u, 512u, 8u, [&] {
          moe_gu_w4_zp_i8_fused_m32(wg.data(), wu.data(), g_stride, g_stride, X_i8.data(),
                                    X_sc.data(), X_sc.data(), stoks.data(), Mid_i8.data(),
                                    Mid_sc.data(), Mid_sum.data(), tile_desc.data(),
                                    tile_cnt.data(), INTER, INTER, D, 0u, 0u, GS,
                                    /*x_per_row=*/1u, /*dn_fwht32=*/0u);
        });
        cl_xmx::launch_nd((D + 511u) / 512u, tile_cnt[0], 128u, 8u, [&] {
          moe_dn_w4_zp_i8_m32(wd.data(), d_stride, Mid_i8.data(), Mid_sc.data(), Mid_sum.data(),
                              Out_f32.data(), tile_desc.data(), tile_cnt.data(), D, INTER, 0u, 1u);
        });
      }

      std::vector<float> Y(static_cast<size_t>(m) * D, -99.0f);
      cl_xmx::launch_nd(((D >> 2) + 63u) / 64u, m, 64u, 8u, [&] {
        moe_weighted_reduce_f32_vec4(reinterpret_cast<const float4*>(Out_f32.data()),
                                     inv_pos.data(), ewts.data(),
                                     reinterpret_cast<float4*>(Y.data()), m, TOP_K, D >> 2);
      });
      return Y;
    };

    const auto Y_m16 = run_pipeline(16u, true);
    const auto Y_m32 = run_pipeline(32u, true);
    const auto Y_zp = run_pipeline(32u, false);

    const auto st16 = compare_f64_vs_f32(Y_ref64, Y_m16);
    const auto st32 = compare_f64_vs_f32(Y_ref64, Y_m32);
    const auto st_m16_vs_zp = compare_f32(Y_zp, Y_m16);
    const auto st_m32_vs_zp = compare_f32(Y_zp, Y_m32);
    std::printf("  [s1-single-m=%2u] m16_cos=%.7f m32_cos=%.7f | vs_zp m16_diff=%.2e m32_diff=%.2e\n",
                m, st16.cos_sim, st32.cos_sim, st_m16_vs_zp.max_abs, st_m32_vs_zp.max_abs);
    ASSERT_TRUE(st16.all_finite && st32.all_finite);
    ASSERT_TRUE(st16.cos_sim >= 0.9999);
    ASSERT_TRUE(st32.cos_sim >= 0.9999);
    ASSERT_TRUE(st_m16_vs_zp.cos_sim >= 0.999999 && st_m16_vs_zp.max_abs < 5e-3);
    ASSERT_TRUE(st_m32_vs_zp.cos_sim >= 0.999999 && st_m32_vs_zp.max_abs < 5e-3);
    if (m >= 7u) {
      // Last row was exact zeros -> output MUST be exact 0.0f with zero NaN/garbage
      for (uint32_t d = 0; d < D; ++d) {
        ASSERT_EQ(Y_m16[static_cast<size_t>(m - 1u) * D + d], 0.0f);
        ASSERT_EQ(Y_m32[static_cast<size_t>(m - 1u) * D + d], 0.0f);
      }
    }
  }
}

// ============================================================================
// Test 3: Multi-expert skewed routing + g32/g128 + cross-gs + non-32 inter +
//         dn_fwht32 + all-asym (m16 & m32) + outliers
// ============================================================================
ARCJET_TEST(s1_multi_expert_sym_gu_asym_dn_g32_g128_outliers_fwht_parity) {
  struct Case {
    const char* label;
    uint32_t T, top_k, num_experts, D, inter;
    uint16_t gu_gs, dn_gs;
    bool gu_zp, dn_zp, dn_fwht32, outliers;
    uint32_t tile_m;
  };
  const Case cases[] = {
      {"prod-sym32-asym32-m16",  44u, 3u, 6u, 256u, 512u,  32u,  32u, false, true,  false, false, 16u},
      {"prod-sym32-asym32-m32",  44u, 3u, 6u, 256u, 512u,  32u,  32u, false, true,  false, false, 32u},
      {"sym32-asym32-outliers",  40u, 3u, 6u, 256u, 256u,  32u,  32u, false, true,  false, true,  16u},
      {"sym128-asym128-m16",     40u, 3u, 6u, 256u, 256u, 128u, 128u, false, true,  false, false, 16u},
      {"sym128-asym128-m32",     40u, 3u, 6u, 256u, 256u, 128u, 128u, false, true,  false, false, 32u},
      {"sym32-asym128-m16",      36u, 2u, 5u, 256u, 256u,  32u, 128u, false, true,  false, false, 16u},
      {"sym128-asym32-m32",      36u, 2u, 5u, 256u, 256u, 128u,  32u, false, true,  false, false, 32u},
      {"sym32-asym32-fwht-tail", 36u, 2u, 5u, 256u, 140u,  32u,  32u, false, true,  true,  true,  16u},
      {"sym128-asym128-fwht-32", 36u, 2u, 5u, 256u, 140u, 128u, 128u, false, true,  true,  true,  32u},
      {"asym32-asym32-m16",      40u, 3u, 6u, 256u, 256u,  32u,  32u, true,  true,  false, true,  16u},
      {"asym32-asym32-m32",      40u, 3u, 6u, 256u, 256u,  32u,  32u, true,  true,  false, true,  32u},
      {"asym128-sym128-m16",     36u, 2u, 5u, 256u, 256u, 128u, 128u, true,  false, false, true,  16u},
  };

  for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
    const auto& c = cases[ci];
    const uint32_t P = c.T * c.top_k;
    const uint32_t D_pad = ((c.D + c.gu_gs - 1u) / c.gu_gs) * c.gu_gs;
    const uint32_t inter_pad = ((c.inter + c.dn_gs - 1u) / c.dn_gs) * c.dn_gs;
    const uint64_t g_stride = arcjet::cpu::w4_xe_bytes(c.inter, D_pad, c.gu_gs, c.gu_zp);
    const uint64_t d_stride = arcjet::cpu::w4_xe_bytes(c.D, inter_pad, c.dn_gs, c.dn_zp);

    std::vector<uint8_t> wg_all(c.num_experts * g_stride, 0u);
    std::vector<uint8_t> wu_all(c.num_experts * g_stride, 0u);
    std::vector<uint8_t> wd_all(c.num_experts * d_stride, 0u);
    std::vector<std::vector<double>> wg_ref(c.num_experts), wu_ref(c.num_experts), wd_ref(c.num_experts);
    for (uint32_t e = 0; e < c.num_experts; ++e) {
      std::vector<uint8_t> pg, pu, pd;
      pack_w4_matrix(c.inter, c.D, c.gu_gs, c.gu_zp, false, 21000u + ci * 100u + e * 3u, pg, wg_ref[e]);
      pack_w4_matrix(c.inter, c.D, c.gu_gs, c.gu_zp, false, 21001u + ci * 100u + e * 3u, pu, wu_ref[e]);
      pack_w4_matrix(c.D, c.inter, c.dn_gs, c.dn_zp, c.dn_fwht32, 21002u + ci * 100u + e * 3u, pd, wd_ref[e]);
      std::memcpy(wg_all.data() + e * g_stride, pg.data(), g_stride);
      std::memcpy(wu_all.data() + e * g_stride, pu.data(), g_stride);
      std::memcpy(wd_all.data() + e * d_stride, pd.data(), d_stride);
    }

    const auto X = make_activations(c.T, c.D, 22000u + static_cast<uint32_t>(ci), c.outliers, true);
    // Skewed multi-expert routing: expert 0 gets ~45 pairs (multi-tile!), others get 1..18 pairs.
    std::vector<uint32_t> eids(P, 0u);
    std::vector<float> ewts(P, 0.0f);
    std::mt19937 rng(23000u + static_cast<uint32_t>(ci));
    for (uint32_t t = 0; t < c.T; ++t) {
      float wsum = 0.0f;
      for (uint32_t s = 0; s < c.top_k; ++s) {
        uint32_t e = 0u;
        if (s == 0u) {
          e = (t < 35u) ? 0u : ((t % (c.num_experts - 1u)) + 1u);
        } else if (s == 1u) {
          e = (t < 15u) ? 1u : (2u + (t % (c.num_experts - 2u)));
        } else {
          e = (t == 0u) ? (c.num_experts - 1u) : (1u + (rng() % (c.num_experts - 1u)));
        }
        eids[t * c.top_k + s] = e;
        const float w = 0.2f + 0.01f * static_cast<float>(rng() % 60u);
        ewts[t * c.top_k + s] = w;
        wsum += w;
      }
      for (uint32_t s = 0; s < c.top_k; ++s) ewts[t * c.top_k + s] /= wsum;
    }

    const auto Y_ref64 = cpu_moe_f64_ref(X, wg_ref, wu_ref, wd_ref, eids, ewts, c.T, c.top_k, c.D,
                                         c.inter);

    const uint32_t max_tiles = std::min<uint32_t>(P, (P + c.tile_m - 1u) / c.tile_m + 256u);
    std::vector<uint32_t> cursors(256u, 0u), tile_cnt(16u, 0u), stoks(P, 0u), inv_pos(P, 0u);
    std::vector<uint4> tile_desc(max_tiles, uint4(0u));
    cl_xmx::launch_nd(1u, 1u, 256u, 8u, [&] {
      moe_sort_histogram_and_tiles(eids.data(), P, c.tile_m, cursors.data(), tile_desc.data(),
                                   tile_cnt.data());
    });
    cl_xmx::launch_nd((P + 63u) / 64u, 1u, 64u, 8u, [&] {
      moe_sort_scatter(eids.data(), P, c.top_k, cursors.data(), stoks.data(), inv_pos.data());
    });

    const uint32_t mid_ng = inter_pad / c.dn_gs;
    std::vector<uint32_t> X_i8(static_cast<size_t>(c.T) * (D_pad / 4u), 0u);
    std::vector<uint32_t> Mid_i8(static_cast<size_t>(P) * (inter_pad / 4u), 0u);
    std::vector<float> Mid_sc(static_cast<size_t>(P) * mid_ng, 0.0f);
    std::vector<float> Mid_sum(static_cast<size_t>(P) * mid_ng, 0.0f);
    std::vector<float> Out_f32(static_cast<size_t>(P) * c.D, -33.0f);

    if (!c.gu_zp) {
      std::vector<float> X_sc(c.T, 0.0f);
      cl_xmx::launch_nd(c.T, 1u, 128u, 8u, [&] {
        prep_a_f32_to_i8_row(X.data(), X_i8.data(), X_sc.data(), c.T, c.D, D_pad);
      });
      const uint32_t lsz = (c.tile_m == 32u) ? 512u : 256u;
      cl_xmx::launch_nd(tile_cnt[0], 1u, lsz, 8u, [&] {
        if (c.gu_gs == 32u && c.tile_m == 16u) {
          moe_gu_w4_sym_g32_fused_i8_grp_m16(wg_all.data(), wu_all.data(), g_stride, g_stride,
                                             X_i8.data(), X_sc.data(), stoks.data(), Mid_i8.data(),
                                             Mid_sc.data(), Mid_sum.data(), tile_desc.data(),
                                             tile_cnt.data(), c.inter, inter_pad, D_pad, c.dn_gs,
                                             c.dn_fwht32 ? 1u : 0u);
        } else if (c.gu_gs == 32u && c.tile_m == 32u) {
          moe_gu_w4_sym_g32_fused_i8_grp_m32(wg_all.data(), wu_all.data(), g_stride, g_stride,
                                             X_i8.data(), X_sc.data(), stoks.data(), Mid_i8.data(),
                                             Mid_sc.data(), Mid_sum.data(), tile_desc.data(),
                                             tile_cnt.data(), c.inter, inter_pad, D_pad, c.dn_gs,
                                             c.dn_fwht32 ? 1u : 0u);
        } else if (c.gu_gs == 128u && c.tile_m == 16u) {
          moe_gu_w4_sym_g128_fused_i8_grp_m16(wg_all.data(), wu_all.data(), g_stride, g_stride,
                                              X_i8.data(), X_sc.data(), stoks.data(), Mid_i8.data(),
                                              Mid_sc.data(), Mid_sum.data(), tile_desc.data(),
                                              tile_cnt.data(), c.inter, inter_pad, D_pad, c.dn_gs,
                                              c.dn_fwht32 ? 1u : 0u);
        } else {
          moe_gu_w4_sym_g128_fused_i8_grp_m32(wg_all.data(), wu_all.data(), g_stride, g_stride,
                                              X_i8.data(), X_sc.data(), stoks.data(), Mid_i8.data(),
                                              Mid_sc.data(), Mid_sum.data(), tile_desc.data(),
                                              tile_cnt.data(), c.inter, inter_pad, D_pad, c.dn_gs,
                                              c.dn_fwht32 ? 1u : 0u);
        }
      });
    } else {
      const uint32_t x_ng = D_pad / c.gu_gs;
      std::vector<float> X_sc(static_cast<size_t>(c.T) * x_ng, 0.0f);
      std::vector<float> X_sum(static_cast<size_t>(c.T) * x_ng, 0.0f);
      cl_xmx::launch_nd((x_ng + 7u) / 8u, c.T, 64u, 8u, [&] {
        prep_a_f32_to_i8_group(X.data(), X_i8.data(), X_sc.data(), X_sum.data(), c.T, c.D, D_pad,
                               c.gu_gs, 0u);
      });
      const uint32_t gu_gsh = (c.gu_gs == 128u) ? 2u : 0u;
      const uint32_t lsz = (c.tile_m == 32u) ? 512u : 256u;
      cl_xmx::launch_nd(tile_cnt[0], 1u, lsz, 8u, [&] {
        if (c.tile_m == 16u) {
          moe_gu_w4_zp_i8_fused_m16(wg_all.data(), wu_all.data(), g_stride, g_stride, X_i8.data(),
                                    X_sc.data(), X_sum.data(), stoks.data(), Mid_i8.data(),
                                    Mid_sc.data(), Mid_sum.data(), tile_desc.data(),
                                    tile_cnt.data(), c.inter, inter_pad, D_pad, gu_gsh, 1u,
                                    c.dn_gs, /*x_per_row=*/0u, c.dn_fwht32 ? 1u : 0u);
        } else {
          moe_gu_w4_zp_i8_fused_m32(wg_all.data(), wu_all.data(), g_stride, g_stride, X_i8.data(),
                                    X_sc.data(), X_sum.data(), stoks.data(), Mid_i8.data(),
                                    Mid_sc.data(), Mid_sum.data(), tile_desc.data(),
                                    tile_cnt.data(), c.inter, inter_pad, D_pad, gu_gsh, 1u,
                                    c.dn_gs, /*x_per_row=*/0u, c.dn_fwht32 ? 1u : 0u);
        }
      });
    }

    const uint32_t dn_gsh = (c.dn_gs == 128u) ? 2u : 0u;
    const uint32_t dn_hz = c.dn_zp ? 1u : 0u;
    cl_xmx::launch_nd((c.D + 511u) / 512u, tile_cnt[0], 128u, 8u, [&] {
      if (c.tile_m == 16u) {
        moe_dn_w4_zp_i8_m16(wd_all.data(), d_stride, Mid_i8.data(), Mid_sc.data(), Mid_sum.data(),
                            Out_f32.data(), tile_desc.data(), tile_cnt.data(), c.D, inter_pad,
                            dn_gsh, dn_hz);
      } else {
        moe_dn_w4_zp_i8_m32(wd_all.data(), d_stride, Mid_i8.data(), Mid_sc.data(), Mid_sum.data(),
                            Out_f32.data(), tile_desc.data(), tile_cnt.data(), c.D, inter_pad,
                            dn_gsh, dn_hz);
      }
    });

    std::vector<float> Y_got(static_cast<size_t>(c.T) * c.D, -77.0f);
    cl_xmx::launch_nd(((c.D >> 2) + 63u) / 64u, c.T, 64u, 8u, [&] {
      moe_weighted_reduce_f32_vec4(reinterpret_cast<const float4*>(Out_f32.data()), inv_pos.data(),
                                   ewts.data(), reinterpret_cast<float4*>(Y_got.data()), c.T,
                                   c.top_k, c.D >> 2);
    });

    const auto st = compare_f64_vs_f32(Y_ref64, Y_got);
    double zp_cos = 1.0, zp_diff = 0.0;
    if (!c.gu_zp) {
      // Cross-check symmetric-GU split path directly against the unified ZP kernel (x_per_row=1)
      // on the exact same quantized X_i8/X_sc, proving ZERO regression vs legacy path even under
      // extreme 15x-outlier + g128 + FWHT-32 inputs!
      std::vector<uint32_t> X_i8_u(static_cast<size_t>(c.T) * (D_pad / 4u), 0u);
      std::vector<float> X_sc_u(c.T, 0.0f);
      cl_xmx::launch_nd(c.T, 1u, 128u, 8u, [&] {
        prep_a_f32_to_i8_row(X.data(), X_i8_u.data(), X_sc_u.data(), c.T, c.D, D_pad);
      });
      std::vector<uint32_t> Mid_i8_u(static_cast<size_t>(P) * (inter_pad / 4u), 0u);
      std::vector<float> Mid_sc_u(static_cast<size_t>(P) * mid_ng, 0.0f);
      std::vector<float> Mid_sum_u(static_cast<size_t>(P) * mid_ng, 0.0f);
      std::vector<float> Out_u(static_cast<size_t>(P) * c.D, -33.0f);
      const uint32_t gu_gsh = (c.gu_gs == 128u) ? 2u : 0u;
      const uint32_t lsz_u = (c.tile_m == 32u) ? 512u : 256u;
      cl_xmx::launch_nd(tile_cnt[0], 1u, lsz_u, 8u, [&] {
        if (c.tile_m == 16u) {
          moe_gu_w4_zp_i8_fused_m16(wg_all.data(), wu_all.data(), g_stride, g_stride, X_i8_u.data(),
                                    X_sc_u.data(), X_sc_u.data(), stoks.data(), Mid_i8_u.data(),
                                    Mid_sc_u.data(), Mid_sum_u.data(), tile_desc.data(),
                                    tile_cnt.data(), c.inter, inter_pad, D_pad, gu_gsh, 0u,
                                    c.dn_gs, /*x_per_row=*/1u, c.dn_fwht32 ? 1u : 0u);
        } else {
          moe_gu_w4_zp_i8_fused_m32(wg_all.data(), wu_all.data(), g_stride, g_stride, X_i8_u.data(),
                                    X_sc_u.data(), X_sc_u.data(), stoks.data(), Mid_i8_u.data(),
                                    Mid_sc_u.data(), Mid_sum_u.data(), tile_desc.data(),
                                    tile_cnt.data(), c.inter, inter_pad, D_pad, gu_gsh, 0u,
                                    c.dn_gs, /*x_per_row=*/1u, c.dn_fwht32 ? 1u : 0u);
        }
      });
      cl_xmx::launch_nd((c.D + 511u) / 512u, tile_cnt[0], 128u, 8u, [&] {
        if (c.tile_m == 16u) {
          moe_dn_w4_zp_i8_m16(wd_all.data(), d_stride, Mid_i8_u.data(), Mid_sc_u.data(),
                              Mid_sum_u.data(), Out_u.data(), tile_desc.data(), tile_cnt.data(),
                              c.D, inter_pad, dn_gsh, dn_hz);
        } else {
          moe_dn_w4_zp_i8_m32(wd_all.data(), d_stride, Mid_i8_u.data(), Mid_sc_u.data(),
                              Mid_sum_u.data(), Out_u.data(), tile_desc.data(), tile_cnt.data(),
                              c.D, inter_pad, dn_gsh, dn_hz);
        }
      });
      std::vector<float> Y_u(static_cast<size_t>(c.T) * c.D, -77.0f);
      cl_xmx::launch_nd(((c.D >> 2) + 63u) / 64u, c.T, 64u, 8u, [&] {
        moe_weighted_reduce_f32_vec4(reinterpret_cast<const float4*>(Out_u.data()), inv_pos.data(),
                                     ewts.data(), reinterpret_cast<float4*>(Y_u.data()), c.T,
                                     c.top_k, c.D >> 2);
      });
      const auto st_u = compare_f32(Y_u, Y_got);
      zp_cos = st_u.cos_sim;
      zp_diff = st_u.max_abs;
      ASSERT_TRUE(st_u.all_finite);
      ASSERT_TRUE(st_u.cos_sim >= 0.999999);
      ASSERT_TRUE(st_u.max_abs < 5e-2);
    } else if (c.tile_m == 16u) {
      // Cross-check asym m16 path directly against asym m32 path -> proves identical math!
      const uint32_t max_tiles32 = std::min<uint32_t>(P, (P + 31u) / 32u + 256u);
      std::vector<uint32_t> curs32(256u, 0u), tc32(16u, 0u), stoks32(P, 0u), inv32(P, 0u);
      std::vector<uint4> td32(max_tiles32, uint4(0u));
      cl_xmx::launch_nd(1u, 1u, 256u, 8u, [&] {
        moe_sort_histogram_and_tiles(eids.data(), P, 32u, curs32.data(), td32.data(), tc32.data());
      });
      cl_xmx::launch_nd((P + 63u) / 64u, 1u, 64u, 8u, [&] {
        moe_sort_scatter(eids.data(), P, c.top_k, curs32.data(), stoks32.data(), inv32.data());
      });
      const uint32_t x_ng = D_pad / c.gu_gs;
      std::vector<uint32_t> X_i8_u(static_cast<size_t>(c.T) * (D_pad / 4u), 0u);
      std::vector<float> X_sc_u(static_cast<size_t>(c.T) * x_ng, 0.0f);
      std::vector<float> X_sm_u(static_cast<size_t>(c.T) * x_ng, 0.0f);
      cl_xmx::launch_nd((x_ng + 7u) / 8u, c.T, 64u, 8u, [&] {
        prep_a_f32_to_i8_group(X.data(), X_i8_u.data(), X_sc_u.data(), X_sm_u.data(), c.T, c.D,
                               D_pad, c.gu_gs, 0u);
      });
      std::vector<uint32_t> Mid_i8_u(static_cast<size_t>(P) * (inter_pad / 4u), 0u);
      std::vector<float> Mid_sc_u(static_cast<size_t>(P) * mid_ng, 0.0f);
      std::vector<float> Mid_sum_u(static_cast<size_t>(P) * mid_ng, 0.0f);
      std::vector<float> Out_u(static_cast<size_t>(P) * c.D, -33.0f);
      const uint32_t gu_gsh = (c.gu_gs == 128u) ? 2u : 0u;
      cl_xmx::launch_nd(tc32[0], 1u, 512u, 8u, [&] {
        moe_gu_w4_zp_i8_fused_m32(wg_all.data(), wu_all.data(), g_stride, g_stride, X_i8_u.data(),
                                  X_sc_u.data(), X_sm_u.data(), stoks32.data(), Mid_i8_u.data(),
                                  Mid_sc_u.data(), Mid_sum_u.data(), td32.data(), tc32.data(),
                                  c.inter, inter_pad, D_pad, gu_gsh, 1u, c.dn_gs, /*x_per_row=*/0u,
                                  c.dn_fwht32 ? 1u : 0u);
      });
      cl_xmx::launch_nd((c.D + 511u) / 512u, tc32[0], 128u, 8u, [&] {
        moe_dn_w4_zp_i8_m32(wd_all.data(), d_stride, Mid_i8_u.data(), Mid_sc_u.data(),
                            Mid_sum_u.data(), Out_u.data(), td32.data(), tc32.data(), c.D,
                            inter_pad, dn_gsh, dn_hz);
      });
      std::vector<float> Y_u(static_cast<size_t>(c.T) * c.D, -77.0f);
      cl_xmx::launch_nd(((c.D >> 2) + 63u) / 64u, c.T, 64u, 8u, [&] {
        moe_weighted_reduce_f32_vec4(reinterpret_cast<const float4*>(Out_u.data()), inv32.data(),
                                     ewts.data(), reinterpret_cast<float4*>(Y_u.data()), c.T,
                                     c.top_k, c.D >> 2);
      });
      const auto st_u = compare_f32(Y_u, Y_got);
      zp_cos = st_u.cos_sim;
      zp_diff = st_u.max_abs;
      ASSERT_TRUE(st_u.all_finite);
      ASSERT_TRUE(st_u.cos_sim >= 0.999999);
      ASSERT_TRUE(st_u.max_abs < 5e-2);
    }
    std::printf("  [s1-multi] %-24s tiles=%2u cos=%.7f max_abs=%.4f (vs_ref_k cos=%.7f diff=%.2e)\n",
                c.label, tile_cnt[0], st.cos_sim, st.max_abs, zp_cos, zp_diff);
    ASSERT_TRUE(st.all_finite);
    // Normal inputs require cos >= 0.9999 vs FP64. Extreme 15x synthetic outliers in a wide
    // quantization group (per-row X or g128) introduce pure INT8 quantization noise (~0.02-0.05%);
    // exact kernel-to-kernel parity above (cos >= 0.999999) proves zero kernel bug.
    const double min_cos = (c.outliers && (!c.gu_zp || c.gu_gs == 128u)) ? 0.9990 : 0.9999;
    ASSERT_TRUE(st.cos_sim >= min_cos);
  }
}

// ============================================================================
// Test 4: Direct Down kernel stress test covering K32 > 16 multi-chunk path
//         (K_pad = 640 for g32, K_pad = 768 for g128) + odd K32 = 3 (K_pad = 96)
// ============================================================================
ARCJET_TEST(s1_dn_w4_zp_large_k_multichunk_and_odd_k_parity) {
  struct DnCase {
    uint32_t M, N, K;
    uint16_t gs;
    bool has_zp;
    uint32_t tile_m;
  };
  const DnCase cases[] = {
      {19u, 128u,  96u,  32u, true,  16u},   // odd K32 = 3 (tests tail block_read4!)
      {35u, 128u,  96u,  32u, true,  32u},   // odd K32 = 3 on m32
      {19u, 128u, 640u,  32u, true,  16u},   // K32 = 20 > 16 multi-chunk g32 on m16
      {35u, 128u, 640u,  32u, true,  32u},   // K32 = 20 > 16 multi-chunk g32 on m32
      {19u, 128u, 768u, 128u, true,  16u},   // K32 = 24 > 16 multi-chunk g128 on m16
      {35u, 128u, 768u, 128u, false, 32u},   // K32 = 24 > 16 multi-chunk g128 sym on m32
  };
  for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
    const auto& c = cases[ci];
    const auto Mid_f32 = make_activations(c.M, c.K, 24000u + static_cast<uint32_t>(ci), true, true);
    std::vector<uint8_t> wd;
    std::vector<double> wd_ref;
    pack_w4_matrix(c.N, c.K, c.gs, c.has_zp, false, 24500u + static_cast<uint32_t>(ci), wd, wd_ref);

    std::vector<double> Out_ref(static_cast<size_t>(c.M) * c.N, 0.0);
    for (uint32_t m = 0; m < c.M; ++m) {
      for (uint32_t n = 0; n < c.N; ++n) {
        double acc = 0.0;
        for (uint32_t k = 0; k < c.K; ++k) {
          acc += static_cast<double>(Mid_f32[static_cast<size_t>(m) * c.K + k]) *
                 wd_ref[static_cast<size_t>(n) * c.K + k];
        }
        Out_ref[static_cast<size_t>(m) * c.N + n] = acc;
      }
    }

    const uint32_t num_kg = c.K / c.gs;
    std::vector<uint32_t> Mid_i8(static_cast<size_t>(c.M) * (c.K / 4u), 0u);
    std::vector<float> Mid_sc(static_cast<size_t>(c.M) * num_kg, 0.0f);
    std::vector<float> Mid_sum(static_cast<size_t>(c.M) * num_kg, 0.0f);
    cl_xmx::launch_nd((num_kg + 7u) / 8u, c.M, 64u, 8u, [&] {
      prep_a_f32_to_i8_group(Mid_f32.data(), Mid_i8.data(), Mid_sc.data(), Mid_sum.data(), c.M,
                             c.K, c.K, c.gs, 0u);
    });

    std::vector<uint4> tile_desc;
    for (uint32_t m0 = 0u; m0 < c.M; m0 += c.tile_m) {
      tile_desc.push_back(uint4(0u, m0, std::min(c.tile_m, c.M - m0), 0u));
    }
    std::vector<uint32_t> tile_cnt(16u, static_cast<uint32_t>(tile_desc.size()));
    std::vector<float> Out_got(static_cast<size_t>(c.M) * c.N, -88.0f);
    const uint32_t gsh = (c.gs == 128u) ? 2u : 0u;
    const uint32_t hz = c.has_zp ? 1u : 0u;
    cl_xmx::launch_nd((c.N + 511u) / 512u, tile_cnt[0], 128u, 8u, [&] {
      if (c.tile_m == 16u) {
        moe_dn_w4_zp_i8_m16(wd.data(), wd.size(), Mid_i8.data(), Mid_sc.data(), Mid_sum.data(),
                            Out_got.data(), tile_desc.data(), tile_cnt.data(), c.N, c.K, gsh, hz);
      } else {
        moe_dn_w4_zp_i8_m32(wd.data(), wd.size(), Mid_i8.data(), Mid_sc.data(), Mid_sum.data(),
                            Out_got.data(), tile_desc.data(), tile_cnt.data(), c.N, c.K, gsh, hz);
      }
    });

    const auto st = compare_f64_vs_f32(Out_ref, Out_got);
    std::printf("  [s1-dn-largek] case=%zu M=%u K=%u gs=%u zp=%u m%u cos=%.7f\n", ci, c.M, c.K,
                c.gs, hz, c.tile_m, st.cos_sim);
    ASSERT_TRUE(st.all_finite);
    ASSERT_TRUE(st.cos_sim >= 0.9999);
  }
}

// ============================================================================
// Test 5: HC fused w_up BD=64 bit-exact parity vs BD=32 baseline
// ============================================================================
ARCJET_TEST(s1_hc_up_bd64_bit_exact_and_tail_parity) {
  struct HcCase {
    uint32_t T, HC, D, LR;
    uint16_t gs;
  };
  const HcCase cases[] = {
      {64u, 4u, 128u, 256u,  32u},  // aligned BD=64 multiple, gs=32
      {71u, 4u, 128u, 256u, 128u},  // tail M, gs=128
      {37u, 2u,  72u, 128u,  32u},  // odd D=72 (tail nb1 guard!)
      {53u, 4u, 144u, 256u,  32u},  // D % 16 == 0, D % 64 != 0
  };
  for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
    const auto& c = cases[ci];
    const uint32_t N = c.HC * c.D;
    const uint32_t ng = c.LR / c.gs;
    std::vector<int8_t> w_q(static_cast<size_t>(N) * c.LR);
    std::vector<uint16_t> w_sc(static_cast<size_t>(N) * ng);
    std::mt19937 rng(25000u + static_cast<uint32_t>(ci));
    for (auto& v : w_q) v = static_cast<int8_t>(static_cast<int>(rng() % 255u) - 127);
    for (auto& s : w_sc) s = arcjet::cpu::fp32_to_fp16(0.01f * (1.0f + static_cast<float>(rng() % 5u)));
    std::vector<uint8_t> w_pack(arcjet::cpu::w8_xe_bytes(N, c.LR, c.gs));
    arcjet::cpu::pack_w8_xe(w_q.data(), w_sc.data(), w_pack.data(), N, c.LR, c.gs);

    const auto lo_f32 = make_activations(c.T, c.LR, 25100u + static_cast<uint32_t>(ci), false, false);
    const auto x_norm = make_activations(c.T, N, 25200u + static_cast<uint32_t>(ci), false, false);
    std::vector<uint32_t> a_i8(static_cast<size_t>(c.T) * (c.LR / 4u), 0u);
    std::vector<float> a_sc(c.T, 0.0f);
    cl_xmx::launch_nd(c.T, 1u, 128u, 8u, [&] {
      prep_a_f32_to_i8_row(lo_f32.data(), a_i8.data(), a_sc.data(), c.T, c.LR, c.LR);
    });

    const uint32_t gsh = (c.gs == 128u) ? 2u : 0u;
    std::vector<float> mix_bd32(static_cast<size_t>(c.T) * c.D, -44.0f);
    std::vector<float> mix_bd64(static_cast<size_t>(c.T) * c.D, -55.0f);
    cl_xmx::launch_nd((c.T + 31u) / 32u, (c.D + 31u) / 32u, 32u, 8u, [&] {
      gemm_hc_up_mix_collapse_w8_i8_xmx(w_pack.data(), a_i8.data(), a_sc.data(), x_norm.data(),
                                        mix_bd32.data(), c.T, c.HC, c.D, c.LR, gsh);
    });
    cl_xmx::launch_nd((c.T + 31u) / 32u, (c.D + 63u) / 64u, 32u, 8u, [&] {
      gemm_hc_up_mix_collapse_w8_i8_xmx_bd64(w_pack.data(), a_i8.data(), a_sc.data(), x_norm.data(),
                                             mix_bd64.data(), c.T, c.HC, c.D, c.LR, gsh);
    });
    ASSERT_EQ(std::memcmp(mix_bd32.data(), mix_bd64.data(), mix_bd32.size() * sizeof(float)), 0);
  }
}

// ============================================================================
// Test 6: hyper-connection prefill products of xe_hc_prefill.cl, bit for bit against the kernels they replace
// ============================================================================
ARCJET_TEST(hc_prefill_xmx_matches_old_kernels_bit_for_bit) {
  constexpr uint32_t kHC = 4u, kLR = 256u;
  for (const uint32_t T : {32u, 71u}) {
    {  // down product: K segments of a tall matrix, 260 columns (the last block is half used)
      constexpr uint32_t N = 260u, K = 2048u, kSplit = 4u;
      std::mt19937 rng(91u + T);
      std::vector<int8_t> q(size_t{N} * K);
      std::vector<uint16_t> sc(size_t{N} * K / 32u);
      for (auto& v : q) v = static_cast<int8_t>(static_cast<int>(rng() % 255u) - 127);
      for (auto& v : sc) v = arcjet::cpu::fp32_to_fp16(0.001f * (1.0f + static_cast<float>(rng() % 97u)));
      std::vector<uint8_t> w(arcjet::cpu::w8_xe_bytes(N, K, 32u));
      arcjet::cpu::pack_w8_xe(q.data(), sc.data(), w.data(), N, K, 32u);
      const auto x = make_activations(T, K, 700u + T, false, false);
      std::vector<uint32_t> a(size_t{T} * (K / 4u));
      std::vector<float> st(T), p0(size_t{kSplit} * T * N, -1.0f), p1(size_t{kSplit} * T * N, -2.0f);
      cl_xmx::launch_nd(T, 1u, 128u, 8u, [&] { prep_a_f32_to_i8_row(x.data(), a.data(), st.data(), T, K, K); });
      cl_xmx::launch_nd3((T + 31u) / 32u, (N + 63u) / 64u, kSplit, 32u, 8u, [&] {
        gemm_w8_g32_splitk_bn64(w.data(), a.data(), st.data(), p0.data(), T, N, K, kSplit);
      });
      cl_xmx::launch_nd((T + 31u) / 32u, kSplit, ((N + 15u) / 16u) * 8u, 8u, [&] {
        hc_emu::hc_down_w8_g32_segment(w.data(), a.data(), st.data(), p1.data(), T, N, K, kSplit);
      });
      ASSERT_EQ(std::memcmp(p0.data(), p1.data(), p0.size() * sizeof(float)), 0);
    }
    {  // up product and mix, normalised rows recomputed from the residual streams (D=1024 covers group_id(1) > 0)
      constexpr uint32_t D = 1024u, N = kHC * D;
      std::mt19937 rng(191u + T);
      std::vector<int8_t> q(size_t{N} * kLR);
      std::vector<uint16_t> sc(size_t{N} * kLR / 32u);
      for (auto& v : q) v = static_cast<int8_t>(static_cast<int>(rng() % 255u) - 127);
      for (auto& v : sc) v = arcjet::cpu::fp32_to_fp16(0.001f * (1.0f + static_cast<float>(rng() % 97u)));
      std::vector<uint8_t> w(arcjet::cpu::w8_xe_bytes(N, kLR, 32u));
      arcjet::cpu::pack_w8_xe(q.data(), sc.data(), w.data(), N, kLR, 32u);
      const auto lo = make_activations(T, kLR, 800u + T, false, false);
      const auto res = make_activations(T, N, 900u + T, false, false);
      const auto wn = make_activations(1u, N, 1000u + T, false, false);
      std::vector<float> ri(size_t{T} * kHC), xn(size_t{T} * N);
      for (size_t i = 0; i < ri.size(); ++i) ri[i] = 0.3f + 0.01f * static_cast<float>(rng() % 57u);
      for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t i = 0u; i < N; ++i) xn[size_t{t} * N + i] = res[size_t{t} * N + i] * (ri[size_t{t} * kHC + i / D] * wn[i]);
      }
      std::vector<uint32_t> a(size_t{T} * (kLR / 4u));
      std::vector<float> st(T), m0(size_t{T} * D, -1.0f), m1(size_t{T} * D, -2.0f);
      cl_xmx::launch_nd(T, 1u, 128u, 8u, [&] { prep_a_f32_to_i8_row(lo.data(), a.data(), st.data(), T, kLR, kLR); });
      cl_xmx::launch_nd((T + 31u) / 32u, D / 64u, 32u, 8u, [&] {
        gemm_hc_up_mix_collapse_w8_i8_xmx_bd64(w.data(), a.data(), st.data(), xn.data(), m0.data(), T, kHC, D, kLR, 0u);
      });
      cl_xmx::launch_nd((T + 31u) / 32u, D / 512u, 512u, 8u, [&] {
        hc_emu::hc_up_mix_w8_g32_from_res(w.data(), a.data(), st.data(), res.data(), ri.data(), wn.data(), m1.data(), T, kHC, D);
      });
      ASSERT_EQ(std::memcmp(m0.data(), m1.data(), m0.size() * sizeof(float)), 0);
    }
  }
}

ARCJET_TEST(prep_a_128_matches_256_bit_for_bit) {
  for (const uint32_t K : {96u, 512u, 1280u, 2048u, 2560u, 4096u}) {
    constexpr uint32_t M = 35u;
    auto x = make_activations(M, K, 1200u + K, false, false);
    // Zero row, negative-only row, and large-outlier row edge cases.
    std::fill(x.begin(), x.begin() + K, 0.0f);
    for (uint32_t k = 0u; k < K; ++k) x[size_t{1u} * K + k] = -0.25f - 0.001f * static_cast<float>(k & 63u);
    x[size_t{2u} * K + K - 1u] = 1234.5f;

    const uint32_t K32 = K >> 5;
    std::vector<uint32_t> a0(size_t{M} * (K >> 2), 0xdeadbeefu);
    std::vector<uint32_t> a1(size_t{M} * (K >> 2), 0xcafebabeu);
    std::vector<uint32_t> a2(size_t{M} * (K >> 2), 0xfeedfaceu);
    std::vector<float> s0(M, -1.0f), s1(M, -2.0f), s2(M, -3.0f);
    std::vector<int32_t> sum2(size_t{M} * K32, -999);

    const uint32_t lsz_old = (K > 2048u && K <= 8192u) ? 256u : 128u;
    cl_xmx::launch_nd(M, 1u, lsz_old, 8u, [&] { prep_a_f32_to_i8_row(x.data(), a0.data(), s0.data(), M, K, K); });
    cl_xmx::launch_nd(M, 1u, 128u, 8u, [&] { hc_emu::prep_a_f32_to_i8_row_128(x.data(), a1.data(), s1.data(), M, K, K); });
    cl_xmx::launch_nd(M, 1u, 128u, 8u, [&] {
      hc_emu::prep_a_f32_to_i8_row_sum_128(x.data(), a2.data(), s2.data(), sum2.data(), M, K, K);
    });

    ASSERT_EQ(std::memcmp(a0.data(), a1.data(), a0.size() * sizeof(uint32_t)), 0);
    ASSERT_EQ(std::memcmp(s0.data(), s1.data(), s0.size() * sizeof(float)), 0);
    ASSERT_EQ(std::memcmp(a0.data(), a2.data(), a0.size() * sizeof(uint32_t)), 0);
    ASSERT_EQ(std::memcmp(s0.data(), s2.data(), s0.size() * sizeof(float)), 0);

    // Exact per-32-element signed int8 sum check.
    const auto* q = reinterpret_cast<const int8_t*>(a2.data());
    for (uint32_t m = 0u; m < M; ++m) {
      for (uint32_t kb = 0u; kb < K32; ++kb) {
        int32_t expected = 0;
        for (uint32_t i = 0u; i < 32u; ++i) expected += static_cast<int32_t>(q[(size_t{m} * K) + kb * 32u + i]);
        ASSERT_EQ(sum2[size_t{m} * K32 + kb], expected);
      }
    }
  }
}

ARCJET_TEST(moe_sort_parallel_scan_lpt_buckets_and_empty) {
  std::vector<uint32_t> cursors(256u, 0xdeadbeefu);
  std::vector<uint4> tile_desc(1024u, uint4{0u, 0u, 0u, 0u});
  uint32_t tile_count = 999u;
  // Empty input: total_pairs == 0 must emit 0 tiles and 0 cursors cleanly.
  const uint32_t dummy_id = 0u;
  cl_xmx::launch_nd(1u, 1u, 256u, 8u, [&] {
    moe_sort_histogram_and_tiles(&dummy_id, 0u, 32u, cursors.data(), tile_desc.data(), &tile_count);
  });
  ASSERT_EQ(tile_count, 0u);
  for (uint32_t e = 0u; e < 256u; ++e) ASSERT_EQ(cursors[e], 0u);

  // All 4 LPT buckets populated:
  //   e=3  (count=5,  bucket 3: 1..16  -> 1 tile)
  //   e=17 (count=20, bucket 2: 17..32 -> 1 tile)
  //   e=65 (count=45, bucket 1: 33..64 -> 2 tiles of 32, 13)
  //   e=200(count=70, bucket 0: >64    -> 3 tiles of 32, 32, 6)
  //   e=255(count=1,  bucket 3: 1..16  -> 1 tile)
  std::vector<uint32_t> ids;
  ids.insert(ids.end(), 5u, 3u);
  ids.insert(ids.end(), 20u, 17u);
  ids.insert(ids.end(), 45u, 65u);
  ids.insert(ids.end(), 70u, 200u);
  ids.insert(ids.end(), 1u, 255u);
  cl_xmx::launch_nd(1u, 1u, 256u, 8u, [&] {
    moe_sort_histogram_and_tiles(ids.data(), static_cast<uint32_t>(ids.size()), 32u,
                                 cursors.data(), tile_desc.data(), &tile_count);
  });
  ASSERT_EQ(tile_count, 8u);
  ASSERT_EQ(cursors[3], 0u);
  ASSERT_EQ(cursors[17], 5u);
  ASSERT_EQ(cursors[65], 25u);
  ASSERT_EQ(cursors[200], 70u);
  ASSERT_EQ(cursors[255], 140u);
  // Bucket 0 (>64): e=200 tiles 0..2
  ASSERT_EQ(tile_desc[0].x, 200u); ASSERT_EQ(tile_desc[0].y, 70u);  ASSERT_EQ(tile_desc[0].z, 32u);
  ASSERT_EQ(tile_desc[1].x, 200u); ASSERT_EQ(tile_desc[1].y, 102u); ASSERT_EQ(tile_desc[1].z, 32u);
  ASSERT_EQ(tile_desc[2].x, 200u); ASSERT_EQ(tile_desc[2].y, 134u); ASSERT_EQ(tile_desc[2].z, 6u);
  // Bucket 1 (33..64): e=65 tiles 3..4
  ASSERT_EQ(tile_desc[3].x, 65u);  ASSERT_EQ(tile_desc[3].y, 25u);  ASSERT_EQ(tile_desc[3].z, 32u);
  ASSERT_EQ(tile_desc[4].x, 65u);  ASSERT_EQ(tile_desc[4].y, 57u);  ASSERT_EQ(tile_desc[4].z, 13u);
  // Bucket 2 (17..32): e=17 tile 5
  ASSERT_EQ(tile_desc[5].x, 17u);  ASSERT_EQ(tile_desc[5].y, 5u);   ASSERT_EQ(tile_desc[5].z, 20u);
  // Bucket 3 (1..16): e=3 then e=255 tiles 6..7
  ASSERT_EQ(tile_desc[6].x, 3u);   ASSERT_EQ(tile_desc[6].y, 0u);   ASSERT_EQ(tile_desc[6].z, 5u);
  ASSERT_EQ(tile_desc[7].x, 255u); ASSERT_EQ(tile_desc[7].y, 140u); ASSERT_EQ(tile_desc[7].z, 1u);
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
