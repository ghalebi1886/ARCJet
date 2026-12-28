// ARCJet v1.6 Ticket 06 — Host contract & multi-threaded OpenCL-C-as-C++ XMX emulation tests
// for shared-activation, block-32 FWHT & per-group INT8 XMX (dpas.8x8x32) dense prefill GEMMs
// (including symmetric & asymmetric AutoRound W4_XE g32/g128 and W8_XE g32/g128) + chunk-896/1024
// INT8 XMX grouped MoE prefill.

#include "test_harness.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "arcjet/cpu_ops.h"
#include "xe_gemm_i8.h"
#include "../xe_seq/cl_xmx_cpu_shim.h"

inline float u16_to_f32(ushort h) { return (float)as_half(h); }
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
  return float8((r + 0u < M) ? A_scale[r + 0u] : 0.0f,
                (r + 1u < M) ? A_scale[r + 1u] : 0.0f,
                (r + 2u < M) ? A_scale[r + 2u] : 0.0f,
                (r + 3u < M) ? A_scale[r + 3u] : 0.0f,
                (r + 4u < M) ? A_scale[r + 4u] : 0.0f,
                (r + 5u < M) ? A_scale[r + 5u] : 0.0f,
                (r + 6u < M) ? A_scale[r + 6u] : 0.0f,
                (r + 7u < M) ? A_scale[r + 7u] : 0.0f);
}

inline float8 load_a_grp8(const float* A_grp, uint m0, uint row_off, uint M, uint kg, uint num_kg) {
  const uint r = m0 + row_off;
  return float8((r + 0u < M) ? A_grp[(ulong)(r + 0u) * (ulong)num_kg + kg] : 0.0f,
                (r + 1u < M) ? A_grp[(ulong)(r + 1u) * (ulong)num_kg + kg] : 0.0f,
                (r + 2u < M) ? A_grp[(ulong)(r + 2u) * (ulong)num_kg + kg] : 0.0f,
                (r + 3u < M) ? A_grp[(ulong)(r + 3u) * (ulong)num_kg + kg] : 0.0f,
                (r + 4u < M) ? A_grp[(ulong)(r + 4u) * (ulong)num_kg + kg] : 0.0f,
                (r + 5u < M) ? A_grp[(ulong)(r + 5u) * (ulong)num_kg + kg] : 0.0f,
                (r + 6u < M) ? A_grp[(ulong)(r + 6u) * (ulong)num_kg + kg] : 0.0f,
                (r + 7u < M) ? A_grp[(ulong)(r + 7u) * (ulong)num_kg + kg] : 0.0f);
}

inline int4 load_w4_s4_k32(const uint* p1, uint nb, uint kb, uint K32) {
  return as_int4(intel_sub_group_block_read4(p1 + ((ulong)nb * (ulong)K32 + (ulong)kb) * 32ul) ^
                 uint4(0x88888888u));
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

#define STORE_TILE_8X8_SCALED(C_ptr, m0_val, row_off, cn_val, M_val, N_val, v_f8, asc_f8, alpha_v, beta_v) \
  do {                                                                                                     \
    const float8 _sv = (v_f8) * (asc_f8);                                                                  \
    STORE_TILE_8X8((C_ptr), (m0_val), (row_off), (cn_val), (M_val), (N_val), _sv, (alpha_v), (beta_v));    \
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

#define M16_STORE_OUT_8X8_F32(Out_f, m0, row_off, m_cnt, cn, N, cv, asc) \
  do { \
    if ((cn) < (N)) { \
      const float8 _v = (cv) * (asc); \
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

#define _M32_ST_SLM_ROW(R, A0) \
  do { \
    const half _h0 = half(_v0_ok ? (A0) : 0.0f); \
    if (_p0_ok) Mid_slm[(R)][_c0] = _h0; \
    const float _mx = sub_group_reduce_max(fabs((float)_h0)); \
    if (lane == 0u) Row_max[(R)][sg] = _mx; \
  } while (0)
#define _M32_ST_SLM_ROW_G128 _M32_ST_SLM_ROW

#define _M32_ST_SLM_ROW_NO_MAX(R, A0) \
  do { \
    const half _h0 = half(_v0_ok ? (A0) : 0.0f); \
    if (_p0_ok) Mid_slm[(R)][_c0] = _h0; \
  } while (0)

#include "v16_i8_dense_kernels.inc"
#include "v16_i8_moe_base_kernels.inc"
#include "v16_i8_moe_m32_kernels.inc"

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

std::vector<float> rand_f32_with_outliers(uint32_t M, uint32_t K, uint32_t seed, bool outliers) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
  std::vector<float> v(static_cast<size_t>(M) * K);
  for (auto& x : v) x = dist(rng);
  if (outliers) {
    // Inject strong channel outliers (40x magnitude) on select channels
    for (uint32_t m = 0; m < M; ++m) {
      v[static_cast<size_t>(m) * K + 3u] = (m & 1u) ? 18.0f : -16.5f;
      if (K > 67u) v[static_cast<size_t>(m) * K + 67u] = (m & 2u) ? -14.0f : 15.2f;
    }
  }
  return v;
}

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
}

void pack_random_w4(uint32_t N, uint32_t K, uint16_t gs, bool has_zp, bool fwht_rotate,
                    uint32_t seed, std::vector<uint8_t>& packed, std::vector<float>& deq_orig_ref) {
  const uint32_t k_pad = ((K + gs - 1u) / gs) * gs;
  const uint32_t ng = k_pad / gs;
  std::mt19937 rng(seed);
  std::vector<uint8_t> nibs(static_cast<size_t>(N) * K);
  std::vector<uint16_t> sc(static_cast<size_t>(N) * ng);
  std::vector<uint16_t> zp(static_cast<size_t>(N) * ng, 0u);
  for (auto& v : nibs) v = static_cast<uint8_t>(rng() & 0xFu);
  for (auto& s : sc) s = arcjet::cpu::fp32_to_fp16(0.01f * (1.0f + static_cast<float>(rng() % 5u)));
  if (has_zp) {
    for (auto& z : zp) z = arcjet::cpu::fp32_to_fp16(0.03f * static_cast<float>(rng() % 7u));
  }
  packed.assign(arcjet::cpu::w4_xe_bytes(N, K, gs, has_zp), 0u);
  arcjet::cpu::pack_w4_xe(nibs.data(), sc.data(), has_zp ? zp.data() : nullptr,
                          packed.data(), N, K, gs);
  deq_orig_ref.resize(static_cast<size_t>(N) * K);
  for (uint32_t n = 0; n < N; ++n) {
    for (uint32_t k = 0; k < K; ++k) {
      const uint32_t g = k / gs;
      const float s = arcjet::cpu::fp16_to_fp32(sc[static_cast<size_t>(n) * ng + g]);
      const float q = static_cast<float>(nibs[static_cast<size_t>(n) * K + k]);
      deq_orig_ref[static_cast<size_t>(n) * K + k] =
          has_zp ? (s * q - arcjet::cpu::fp16_to_fp32(zp[static_cast<size_t>(n) * ng + g]))
                 : (s * (q - 8.0f));
    }
    if (fwht_rotate) {
      // Since packed holds W_rot = H32 * W_orig and H32 is involutory (H32^2 = I),
      // W_orig = H32 * W_rot!
      for (uint32_t b = 0; b + 32u <= K; b += 32u) {
        cpu_fwht32_inplace(deq_orig_ref.data() + static_cast<size_t>(n) * K + b);
      }
    }
  }
}

void pack_random_w4_repack_fwht(uint32_t N, uint32_t K, uint16_t gs, bool has_zp, uint32_t seed,
                                std::vector<uint8_t>& packed, std::vector<float>& deq_orig_ref) {
  // Exact mirror of src/pack/repack_xe.cpp:750-775: zero-pad each row to k_pad, apply FWHT-32
  // to EVERY kb < k_pad/32 block (including the partial tail when K % 32 != 0), quantize to W4_XE,
  // and invert FWHT-32 on the dequantized rotated row to get the exact FP32 oracle W_orig[N, K].
  const uint32_t k_pad = ((K + gs - 1u) / gs) * gs;
  const uint32_t ng = k_pad / gs;
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
  std::vector<uint8_t> nibs(static_cast<size_t>(N) * k_pad, 8u);
  std::vector<uint16_t> sc(static_cast<size_t>(N) * ng, 0u);
  std::vector<uint16_t> zp(static_cast<size_t>(N) * ng, 0u);
  deq_orig_ref.assign(static_cast<size_t>(N) * K, 0.0f);

  std::vector<float> row_buf(k_pad, 0.0f);
  std::vector<float> deq_rot(k_pad, 0.0f);
  for (uint32_t n = 0; n < N; ++n) {
    std::fill(row_buf.begin(), row_buf.end(), 0.0f);
    for (uint32_t k = 0; k < K; ++k) row_buf[k] = dist(rng);
    for (uint32_t b = 0; b < k_pad; b += 32u) cpu_fwht32_inplace(row_buf.data() + b);

    for (uint32_t g = 0; g < ng; ++g) {
      const uint32_t k0 = g * gs;
      if (!has_zp) {
        float amax = 0.0f;
        for (uint32_t i = 0; i < gs; ++i) amax = std::max(amax, std::fabs(row_buf[k0 + i]));
        const uint16_t dh = arcjet::cpu::fp32_to_fp16(amax / 7.0f);
        const float d = arcjet::cpu::fp16_to_fp32(dh);
        sc[static_cast<size_t>(n) * ng + g] = dh;
        for (uint32_t i = 0; i < gs; ++i) {
          const int q = (d > 0.0f) ? std::clamp<int>(static_cast<int>(std::nearbyint(row_buf[k0 + i] / d)) + 8, 0, 15) : 8;
          nibs[static_cast<size_t>(n) * k_pad + k0 + i] = static_cast<uint8_t>(q);
          deq_rot[k0 + i] = d * (static_cast<float>(q) - 8.0f);
        }
      } else {
        float mn = row_buf[k0], mx = row_buf[k0];
        for (uint32_t i = 1; i < gs; ++i) {
          mn = std::min(mn, row_buf[k0 + i]);
          mx = std::max(mx, row_buf[k0 + i]);
        }
        const uint16_t dh = arcjet::cpu::fp32_to_fp16((mx - mn) / 15.0f);
        const uint16_t zh = arcjet::cpu::fp32_to_fp16(-mn);
        const float d = arcjet::cpu::fp16_to_fp32(dh);
        const float z = arcjet::cpu::fp16_to_fp32(zh);
        sc[static_cast<size_t>(n) * ng + g] = dh;
        zp[static_cast<size_t>(n) * ng + g] = zh;
        for (uint32_t i = 0; i < gs; ++i) {
          const int q = (d > 0.0f) ? std::clamp<int>(static_cast<int>(std::nearbyint((row_buf[k0 + i] + z) / d)), 0, 15) : 0;
          nibs[static_cast<size_t>(n) * k_pad + k0 + i] = static_cast<uint8_t>(q);
          deq_rot[k0 + i] = d * static_cast<float>(q) - z;
        }
      }
    }
    for (uint32_t b = 0; b < k_pad; b += 32u) cpu_fwht32_inplace(deq_rot.data() + b);
    for (uint32_t k = 0; k < K; ++k) deq_orig_ref[static_cast<size_t>(n) * K + k] = deq_rot[k];
  }
  packed.assign(arcjet::cpu::w4_xe_bytes(N, k_pad, gs, has_zp), 0u);
  arcjet::cpu::pack_w4_xe(nibs.data(), sc.data(), has_zp ? zp.data() : nullptr,
                          packed.data(), N, k_pad, gs);
}

void pack_random_w8(uint32_t N, uint32_t K, uint16_t gs, uint32_t seed,
                    std::vector<uint8_t>& packed, std::vector<float>& deq_ref) {
  const uint32_t k_pad = ((K + gs - 1u) / gs) * gs;
  const uint32_t ng = k_pad / gs;
  std::mt19937 rng(seed);
  std::vector<int8_t> qv(static_cast<size_t>(N) * K);
  std::vector<uint16_t> sc(static_cast<size_t>(N) * ng);
  for (auto& v : qv) v = static_cast<int8_t>(static_cast<int>(rng() % 255u) - 127);
  for (auto& s : sc) s = arcjet::cpu::fp32_to_fp16(0.002f * (1.0f + static_cast<float>(rng() % 5u)));
  packed.assign(arcjet::cpu::w8_xe_bytes(N, K, gs), 0u);
  arcjet::cpu::pack_w8_xe(qv.data(), sc.data(), packed.data(), N, K, gs);
  deq_ref.resize(static_cast<size_t>(N) * K);
  for (uint32_t n = 0; n < N; ++n) {
    for (uint32_t k = 0; k < K; ++k) {
      const uint32_t g = k / gs;
      const float s = arcjet::cpu::fp16_to_fp32(sc[static_cast<size_t>(n) * ng + g]);
      deq_ref[static_cast<size_t>(n) * K + k] =
          s * static_cast<float>(qv[static_cast<size_t>(n) * K + k]);
    }
  }
}

std::vector<float> cpu_gemm_ref(const std::vector<float>& A, const std::vector<float>& W,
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

}  // namespace

ARCJET_TEST(v16_i8_prefill_host_contract) {
  uint8_t dummy = 0u;
  arcjet::xe::QuantMatrixView w4_sym{&dummy, arcjet::ArcjetDType::W4_XE, 512u, 2048u, 32u, false, 0u};
  arcjet::xe::QuantMatrixView w4_zp128{&dummy, arcjet::ArcjetDType::W4_XE, 512u, 2048u, 128u, true, 0u};
  arcjet::xe::QuantMatrixView w8_g128{&dummy, arcjet::ArcjetDType::W8_XE, 512u, 2048u, 128u, false, 0u};
  arcjet::xe::QuantMatrixView fp32{&dummy, arcjet::ArcjetDType::FP32, 512u, 2048u, 0u, false, 0u};

  ASSERT_TRUE(arcjet::xe::gemm::matmul_i8_in_supported(w4_sym, 0u));
  ASSERT_TRUE(arcjet::xe::gemm::matmul_i8_in_supported(w4_sym, 32u));
  ASSERT_TRUE(!arcjet::xe::gemm::matmul_i8_in_supported(w4_zp128, 0u));   // zp needs group sum
  ASSERT_TRUE(arcjet::xe::gemm::matmul_i8_in_supported(w4_zp128, 128u));  // zp supported with group!
  ASSERT_TRUE(arcjet::xe::gemm::matmul_i8_in_supported(w8_g128, 0u));
  ASSERT_TRUE(arcjet::xe::gemm::matmul_i8_in_supported(w8_g128, 128u));
  ASSERT_TRUE(!arcjet::xe::gemm::matmul_i8_in_supported(fp32, 0u));
  ASSERT_TRUE(!arcjet::xe::gemm::matmul_i8_in_supported(fp32, 32u));

  // Verify default env flags
  ::unsetenv("ARCJET_PREFILL_I8_GROUP");
  ASSERT_TRUE(arcjet::xe::gemm::prefill_i8_group_enabled());
}

ARCJET_TEST(v16_i8_fwht32_rotated_and_shared_bus_dense_parity) {
  // Single activation matrix A (with 40x channel outliers!) quantized ONCE via block-32 FWHT
  // and reused across two distinct projections (Q and K style shared bus).
  const uint32_t M = 37u, K = 256u;
  const auto A = rand_f32_with_outliers(M, K, 9101u, /*outliers=*/true);

  // Prepare shared FWHT-32 per-row INT8 ONCE
  std::vector<uint32_t> A_i8_row(static_cast<size_t>(M) * (K / 4u), 0u);
  std::vector<float> A_sc_row(M, 0.0f);
  cl_xmx::launch_nd(M, 1u, 128u, 8u, [&] {
    prep_a_f32_fwht32_to_i8_row(A.data(), A_i8_row.data(), A_sc_row.data(), M, K, K);
  });

  // Projection 1: W4_XE g32 symmetric (BN=64), FWHT-rotated
  {
    const uint32_t N = 72u;
    std::vector<uint8_t> w_pack;
    std::vector<float> w_orig_ref;
    pack_random_w4(N, K, 32u, false, /*fwht_rotate=*/true, 9201u, w_pack, w_orig_ref);
    const auto C_ref = cpu_gemm_ref(A, w_orig_ref, M, N, K);
    std::vector<float> C_got(static_cast<size_t>(M) * N, -88.0f);
    cl_xmx::launch_nd((M + 31u) / 32u, (N + 63u) / 64u, 32u, 8u, [&] {
      gemm_w4_sym_i8_xmx_bn64(w_pack.data(), A_i8_row.data(), A_sc_row.data(), C_got.data(),
                              M, N, K, 0u, 1.0f, 0.0f);
    });
    const double cos = cosine_sim(C_ref, C_got);
    std::printf("  [fwht32-row-w4-g32] cos=%.7f\n", cos);
    ASSERT_TRUE(cos >= 0.9995);
  }

  // Projection 2 (reusing SAME A_i8_row/A_sc_row!): W4_XE g128 symmetric (BN=128)
  {
    const uint32_t N = 136u;
    std::vector<uint8_t> w_pack;
    std::vector<float> w_orig_ref;
    pack_random_w4(N, K, 128u, false, /*fwht_rotate=*/true, 9202u, w_pack, w_orig_ref);
    const auto C_ref = cpu_gemm_ref(A, w_orig_ref, M, N, K);
    std::vector<float> C_got(static_cast<size_t>(M) * N, -88.0f);
    cl_xmx::launch_nd((M + 31u) / 32u, (N + 127u) / 128u, 32u, 8u, [&] {
      gemm_w4_sym_i8_xmx_bn128(w_pack.data(), A_i8_row.data(), A_sc_row.data(), C_got.data(),
                               M, N, K, 2u, 1.0f, 0.0f);
    });
    const double cos = cosine_sim(C_ref, C_got);
    std::printf("  [fwht32-row-w4-g128] cos=%.7f\n", cos);
    ASSERT_TRUE(cos >= 0.9995);
  }
}

ARCJET_TEST(v16_i8_group_sym_and_asymmetric_zp_dense_parity) {
  struct Case {
    uint32_t M, N, K;
    uint16_t gs;
    bool has_zp;
    bool use_fwht;
    bool bn128;
  };
  const Case cases[] = {
      {37u, 72u, 256u, 32u, false, false, false},    // Unrotated sym W4 g32 + outliers
      {37u, 72u, 256u, 32u, true, false, false},     // Unrotated AutoRound/zp W4 g32 + outliers
      {41u, 136u, 256u, 128u, false, false, true},   // Unrotated sym W4 g128 BN=128 + outliers
      {41u, 136u, 256u, 128u, true, false, true},    // Unrotated AutoRound W4 g128 zp BN=128!
      {35u, 132u, 256u, 128u, true, true, true},     // FWHT-32 + per-group + AutoRound W4 g128 zp!
  };
  for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
    const auto& c = cases[ci];
    const auto A = rand_f32_with_outliers(c.M, c.K, 9300u + static_cast<uint32_t>(ci), /*outliers=*/true);
    std::vector<uint8_t> w_pack;
    std::vector<float> w_orig_ref;
    pack_random_w4(c.N, c.K, c.gs, c.has_zp, c.use_fwht, 9400u + static_cast<uint32_t>(ci), w_pack,
                   w_orig_ref);
    const auto C_ref = cpu_gemm_ref(A, w_orig_ref, c.M, c.N, c.K);

    const uint32_t num_kg = c.K / c.gs;
    std::vector<uint32_t> A_i8(static_cast<size_t>(c.M) * (c.K / 4u), 0u);
    std::vector<float> A_sc(static_cast<size_t>(c.M) * num_kg, 0.0f);
    std::vector<float> A_sum(static_cast<size_t>(c.M) * num_kg, 0.0f);
    cl_xmx::launch_nd((num_kg + 7u) / 8u, c.M, 64u, 8u, [&] {
      prep_a_f32_to_i8_group(A.data(), A_i8.data(), A_sc.data(), A_sum.data(), c.M, c.K, c.K,
                             c.gs, c.use_fwht ? 1u : 0u);
    });

    std::vector<float> C_got(static_cast<size_t>(c.M) * c.N, -77.0f);
    const uint32_t gsh = (c.gs == 128u) ? 2u : 0u;
    const uint32_t hz = c.has_zp ? 1u : 0u;
    if (!c.bn128) {
      cl_xmx::launch_nd((c.M + 31u) / 32u, (c.N + 63u) / 64u, 32u, 8u, [&] {
        gemm_w4_grp_i8_xmx_bn64(w_pack.data(), A_i8.data(), A_sc.data(), A_sum.data(),
                                C_got.data(), c.M, c.N, c.K, gsh, hz, 1.0f, 0.0f);
      });
    } else {
      cl_xmx::launch_nd((c.M + 31u) / 32u, (c.N + 127u) / 128u, 64u, 8u, [&] {
        gemm_w4_grp_i8_xmx_bn128(w_pack.data(), A_i8.data(), A_sc.data(), A_sum.data(),
                                 C_got.data(), c.M, c.N, c.K, gsh, hz, 1.0f, 0.0f);
      });
    }
    const double cos = cosine_sim(C_ref, C_got);
    std::printf("  [grp-i8-w4] case=%zu gs=%u zp=%u fwht=%u bn128=%u cos=%.7f\n",
                ci, c.gs, hz, c.use_fwht ? 1u : 0u, c.bn128 ? 1u : 0u, cos);
    ASSERT_TRUE(cos >= 0.9995);
  }

  // Also test W8_XE g32 & g128 per-group INT8 XMX
  for (uint16_t gs : {uint16_t(32u), uint16_t(128u)}) {
    const uint32_t M = 35u, N = 72u, K = 256u;
    const auto A = rand_f32_with_outliers(M, K, 9500u + gs, /*outliers=*/true);
    std::vector<uint8_t> w_pack;
    std::vector<float> w_ref;
    pack_random_w8(N, K, gs, 9600u + gs, w_pack, w_ref);
    const auto C_ref = cpu_gemm_ref(A, w_ref, M, N, K);

    const uint32_t num_kg = K / gs;
    std::vector<uint32_t> A_i8(static_cast<size_t>(M) * (K / 4u), 0u);
    std::vector<float> A_sc(static_cast<size_t>(M) * num_kg, 0.0f);
    std::vector<float> A_sum(static_cast<size_t>(M) * num_kg, 0.0f);
    cl_xmx::launch_nd((num_kg + 7u) / 8u, M, 64u, 8u, [&] {
      prep_a_f32_to_i8_group(A.data(), A_i8.data(), A_sc.data(), A_sum.data(), M, K, K, gs, 0u);
    });

    std::vector<float> C_got(static_cast<size_t>(M) * N, -77.0f);
    const uint32_t gsh = (gs == 128u) ? 2u : 0u;
    cl_xmx::launch_nd((M + 31u) / 32u, (N + 63u) / 64u, 32u, 8u, [&] {
      gemm_w8_grp_i8_xmx_bn64(w_pack.data(), A_i8.data(), A_sc.data(), C_got.data(),
                              M, N, K, gsh, 1.0f, 0.0f);
    });
    const double cos = cosine_sim(C_ref, C_got);
    std::printf("  [grp-i8-w8] gs=%u cos=%.7f\n", gs, cos);
    ASSERT_TRUE(cos >= 0.9995);
  }
}

ARCJET_TEST(v16_moe_prefill_chunk896_and_chunk1024_routing_contract) {
  ::unsetenv("ARCJET_MOE_XMX_MIN_AVG_ME");
  ASSERT_EQ(arcjet::xe::gemm::moe_xmx_min_avg_m_e(), 24u);

  uint8_t dummy = 0u;
  arcjet::xe::QuantMatrixView w4_g32{&dummy, arcjet::ArcjetDType::W4_XE, 512u, 2048u, 32u, false, 65536u};
  arcjet::xe::QuantMatrixView w4_g32_dn{&dummy, arcjet::ArcjetDType::W4_XE, 2048u, 512u, 32u, false, 65536u};
  arcjet::xe::QuantMatrixView w4_g128{&dummy, arcjet::ArcjetDType::W4_XE, 512u, 2048u, 128u, false, 65536u};
  arcjet::xe::QuantMatrixView w4_g128_dn{&dummy, arcjet::ArcjetDType::W4_XE, 2048u, 512u, 128u, false, 65536u};
  arcjet::xe::QuantMatrixView w4_zp128{&dummy, arcjet::ArcjetDType::W4_XE, 512u, 2048u, 128u, true, 65536u};
  arcjet::xe::QuantMatrixView w4_zp128_dn{&dummy, arcjet::ArcjetDType::W4_XE, 2048u, 512u, 128u, true, 65536u};

  // Chunk 512 (avg_m_e = 16 < 24): stays on m16
  {
    const auto p = arcjet::xe::gemm::moe_prefill_select_plan(w4_g32, w4_g32_dn, 512u, 8u, false, true, 24u);
    ASSERT_EQ(p.avg_m_e, 16u);
    ASSERT_TRUE(!p.use_i8_m32 && !p.use_w4a16);
    ASSERT_EQ(p.tile_m, 16u);
  }
  // Chunk 896 (avg_m_e = 28 >= 24) AND Chunk 1024 (avg_m_e = 32 >= 24): BOTH hit BM=32 XMX!
  for (uint32_t chunk : {896u, 1024u}) {
    const auto p_g32 = arcjet::xe::gemm::moe_prefill_select_plan(w4_g32, w4_g32_dn, chunk, 8u, false, true, 24u);
    ASSERT_TRUE(p_g32.use_i8_m32 && !p_g32.use_i8_zp);
    ASSERT_EQ(p_g32.tile_m, 32u);

    const auto p_g128 = arcjet::xe::gemm::moe_prefill_select_plan(w4_g128, w4_g128_dn, chunk, 8u, false, true, 24u);
    ASSERT_TRUE(p_g128.use_i8_m32 && !p_g128.use_i8_zp);
    ASSERT_EQ(p_g128.tile_m, 32u);

    const auto p_zp = arcjet::xe::gemm::moe_prefill_select_plan(w4_zp128, w4_zp128_dn, chunk, 8u, false, true, 24u);
    ASSERT_TRUE(p_zp.use_i8_m32 && p_zp.use_i8_zp);
    ASSERT_EQ(p_zp.tile_m, 32u);

    const auto p_w4a16 = arcjet::xe::gemm::moe_prefill_select_plan(w4_g32, w4_g32_dn, chunk, 8u, true, true, 24u);
    ASSERT_TRUE(p_w4a16.use_w4a16);
    ASSERT_EQ(p_w4a16.tile_m, 32u);
  }
  // Chunk 2048 (avg_m_e = 64): W4A16 promotes to BM=64, INT8 stays BM=32
  {
    const auto p = arcjet::xe::gemm::moe_prefill_select_plan(w4_g32, w4_g32_dn, 2048u, 8u, true, true, 24u);
    ASSERT_TRUE(p.use_w4a16);
    ASSERT_EQ(p.tile_m, 64u);
  }
}

ARCJET_TEST(v16_i8_moe_prefill_m32_g32_g128_sym_and_zp_parity) {
  struct Case {
    uint32_t T, top_k, num_experts, D, inter;
    uint16_t gs;
    bool has_zp;
    bool use_fwht;
  };
  const Case cases[] = {
      {40u, 2u, 4u, 128u, 128u, 32u, false, false},    // sym g32 BM=32
      {40u, 2u, 4u, 128u, 128u, 128u, false, false},   // sym g128 BM=32
      {40u, 2u, 4u, 128u, 128u, 32u, true, false},     // asym zp g32 BM=32
      {40u, 2u, 4u, 128u, 128u, 128u, true, false},    // asym AutoRound zp g128 BM=32!
      {36u, 2u, 4u, 128u, 128u, 128u, false, true},    // FWHT-32 + sym g128 BM=32!
  };
  for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
    const auto& c = cases[ci];
    const uint32_t P = c.T * c.top_k;
    const size_t g_stride = arcjet::cpu::w4_xe_bytes(c.inter, c.D, c.gs, c.has_zp);
    const size_t d_stride = arcjet::cpu::w4_xe_bytes(c.D, c.inter, c.gs, c.has_zp);

    std::vector<uint8_t> wg_all(c.num_experts * g_stride, 0u);
    std::vector<uint8_t> wu_all(c.num_experts * g_stride, 0u);
    std::vector<uint8_t> wd_all(c.num_experts * d_stride, 0u);
    std::vector<std::vector<float>> wg_ref(c.num_experts), wu_ref(c.num_experts), wd_ref(c.num_experts);
    for (uint32_t e = 0; e < c.num_experts; ++e) {
      std::vector<uint8_t> pg, pu, pd;
      pack_random_w4(c.inter, c.D, c.gs, c.has_zp, c.use_fwht, 9700u + static_cast<uint32_t>(ci) * 50u + e * 3u, pg, wg_ref[e]);
      pack_random_w4(c.inter, c.D, c.gs, c.has_zp, c.use_fwht, 9701u + static_cast<uint32_t>(ci) * 50u + e * 3u, pu, wu_ref[e]);
      pack_random_w4(c.D, c.inter, c.gs, c.has_zp, /*fwht=*/false, 9702u + static_cast<uint32_t>(ci) * 50u + e * 3u, pd, wd_ref[e]);
      std::memcpy(wg_all.data() + e * g_stride, pg.data(), g_stride);
      std::memcpy(wu_all.data() + e * g_stride, pu.data(), g_stride);
      std::memcpy(wd_all.data() + e * d_stride, pd.data(), d_stride);
    }

    const auto X = rand_f32_with_outliers(c.T, c.D, 9800u + static_cast<uint32_t>(ci), /*outliers=*/c.has_zp || c.use_fwht);
    std::vector<uint32_t> eids(P, 0u);
    std::vector<float> ewts(P, 0.0f);
    std::mt19937 rng(9850u + static_cast<uint32_t>(ci));
    for (uint32_t t = 0; t < c.T; ++t) {
      eids[t * c.top_k + 0u] = t % c.num_experts;
      eids[t * c.top_k + 1u] = (t + 1u) % c.num_experts;
      const float w0 = 0.3f + 0.005f * static_cast<float>(rng() % 80u);
      ewts[t * c.top_k + 0u] = w0;
      ewts[t * c.top_k + 1u] = 1.0f - w0;
    }

    // Exact CPU FP32 reference
    std::vector<float> Y_ref(static_cast<size_t>(c.T) * c.D, 0.0f);
    for (uint32_t t = 0; t < c.T; ++t) {
      for (uint32_t s = 0; s < c.top_k; ++s) {
        const uint32_t e = eids[t * c.top_k + s];
        const float wt = ewts[t * c.top_k + s];
        std::vector<float> mid(c.inter, 0.0f);
        for (uint32_t i = 0; i < c.inter; ++i) {
          double gv = 0.0, uv = 0.0;
          for (uint32_t k = 0; k < c.D; ++k) {
            const double xv = X[static_cast<size_t>(t) * c.D + k];
            gv += xv * wg_ref[e][static_cast<size_t>(i) * c.D + k];
            uv += xv * wu_ref[e][static_cast<size_t>(i) * c.D + k];
          }
          mid[i] = static_cast<float>((gv / (1.0 + std::exp(-gv))) * uv);
        }
        for (uint32_t d = 0; d < c.D; ++d) {
          double acc = 0.0;
          for (uint32_t i = 0; i < c.inter; ++i) {
            acc += static_cast<double>(mid[i]) * wd_ref[e][static_cast<size_t>(d) * c.inter + i];
          }
          Y_ref[static_cast<size_t>(t) * c.D + d] += wt * static_cast<float>(acc);
        }
      }
    }

    // Step 1+2: Sort tokens into BM=32 tiles
    const uint32_t tile_m = 32u;
    const uint32_t max_tiles = std::min<uint32_t>(P, (P + tile_m - 1u) / tile_m + 256u);
    std::vector<uint32_t> cursors(256u, 0u), tile_cnt(16u, 0u), stoks(P, 0u), inv_pos(P, 0u);
    std::vector<uint4> tile_desc(max_tiles, uint4(0u));
    cl_xmx::launch_nd(1u, 1u, 256u, 8u, [&] {
      moe_sort_histogram_and_tiles(eids.data(), P, tile_m, cursors.data(), tile_desc.data(), tile_cnt.data());
    });
    cl_xmx::launch_nd((P + 63u) / 64u, 1u, 64u, 8u, [&] {
      moe_sort_scatter(eids.data(), P, c.top_k, cursors.data(), stoks.data(), inv_pos.data());
    });

    std::vector<uint32_t> X_i8(static_cast<size_t>(c.T) * (c.D / 4u), 0u);
    std::vector<uint32_t> Mid_i8(static_cast<size_t>(P) * (c.inter / 4u), 0u);
    std::vector<float> Out_f32(static_cast<size_t>(P) * c.D, 0.0f);

    if (!c.has_zp) {
      std::vector<float> X_sc(c.T, 0.0f);
      std::vector<float> Mid_sc(P, 0.0f);
      cl_xmx::launch_nd(c.T, 1u, 128u, 8u, [&] {
        if (c.use_fwht) {
          prep_a_f32_fwht32_to_i8_row(X.data(), X_i8.data(), X_sc.data(), c.T, c.D, c.D);
        } else {
          prep_a_f32_to_i8_row(X.data(), X_i8.data(), X_sc.data(), c.T, c.D, c.D);
        }
      });
      cl_xmx::launch_nd(tile_cnt[0], 1u, 512u, 8u, [&] {
        if (c.gs == 32u) {
          moe_gu_w4_sym_g32_fused_i8_m32(wg_all.data(), wu_all.data(), g_stride, g_stride,
                                         X_i8.data(), X_sc.data(), stoks.data(), Mid_i8.data(),
                                         Mid_sc.data(), tile_desc.data(), tile_cnt.data(),
                                         c.inter, c.inter, c.D);
        } else {
          moe_gu_w4_sym_g128_fused_i8_m32(wg_all.data(), wu_all.data(), g_stride, g_stride,
                                          X_i8.data(), X_sc.data(), stoks.data(), Mid_i8.data(),
                                          Mid_sc.data(), tile_desc.data(), tile_cnt.data(),
                                          c.inter, c.inter, c.D);
        }
      });
      cl_xmx::launch_nd((c.D + 511u) / 512u, tile_cnt[0], 128u, 8u, [&] {
        if (c.gs == 32u) {
          moe_dn_w4_sym_g32_m32(wd_all.data(), d_stride, Mid_i8.data(), Mid_sc.data(),
                                Out_f32.data(), tile_desc.data(), tile_cnt.data(), c.D, c.inter);
        } else {
          moe_dn_w4_sym_g128_m32(wd_all.data(), d_stride, Mid_i8.data(), Mid_sc.data(),
                                 Out_f32.data(), tile_desc.data(), tile_cnt.data(), c.D, c.inter);
        }
      });
    } else {
      const uint32_t x_ng = c.D / c.gs;
      const uint32_t mid_ng = c.inter / c.gs;
      std::vector<float> X_sc(static_cast<size_t>(c.T) * x_ng, 0.0f);
      std::vector<float> X_sum(static_cast<size_t>(c.T) * x_ng, 0.0f);
      std::vector<float> Mid_sc(static_cast<size_t>(P) * mid_ng, 0.0f);
      std::vector<float> Mid_sum(static_cast<size_t>(P) * mid_ng, 0.0f);
      cl_xmx::launch_nd((x_ng + 7u) / 8u, c.T, 64u, 8u, [&] {
        prep_a_f32_to_i8_group(X.data(), X_i8.data(), X_sc.data(), X_sum.data(), c.T, c.D, c.D,
                               c.gs, c.use_fwht ? 1u : 0u);
      });
      const uint32_t gsh = (c.gs == 128u) ? 2u : 0u;
      cl_xmx::launch_nd(tile_cnt[0], 1u, 512u, 8u, [&] {
        moe_gu_w4_zp_i8_fused_m32(wg_all.data(), wu_all.data(), g_stride, g_stride,
                                  X_i8.data(), X_sc.data(), X_sum.data(), stoks.data(),
                                  Mid_i8.data(), Mid_sc.data(), Mid_sum.data(),
                                  tile_desc.data(), tile_cnt.data(),
                                  c.inter, c.inter, c.D, gsh, 1u, c.gs,
                                  /*x_per_row=*/0u, /*dn_fwht32=*/0u);
      });
      cl_xmx::launch_nd((c.D + 511u) / 512u, tile_cnt[0], 128u, 8u, [&] {
        moe_dn_w4_zp_i8_m32(wd_all.data(), d_stride, Mid_i8.data(), Mid_sc.data(), Mid_sum.data(),
                            Out_f32.data(), tile_desc.data(), tile_cnt.data(), c.D, c.inter, gsh, 1u);
      });
    }

    std::vector<float> Y_got(static_cast<size_t>(c.T) * c.D, -77.0f);
    cl_xmx::launch_nd(((c.D >> 2) + 63u) / 64u, c.T, 64u, 8u, [&] {
      moe_weighted_reduce_f32_vec4(reinterpret_cast<const float4*>(Out_f32.data()), inv_pos.data(),
                                   ewts.data(), reinterpret_cast<float4*>(Y_got.data()),
                                   c.T, c.top_k, c.D >> 2);
    });
    const double cos = cosine_sim(Y_ref, Y_got);
    std::printf("  [moe-m32-i8] case=%zu gs=%u zp=%u fwht=%u tiles=%u cos=%.7f\n",
                ci, c.gs, c.has_zp ? 1u : 0u, c.use_fwht ? 1u : 0u, tile_cnt[0], cos);
    ASSERT_TRUE(cos >= 0.9995);
  }
}

// Test 6: K % 32 != 0 padded-tail FWHT-32 parity matching repack_xe.cpp:750-757
ARCJET_TEST(v16_i8_prefill_fwht32_non32_tail_parity) {
  struct TailCase {
    uint32_t M, N, K;
    uint16_t gs;
    bool has_zp;
    bool per_group;
  };
  const TailCase cases[] = {
      {12u, 64u, 100u, 32u, false, false},   // K_pad=128, per-row FWHT-32 tail block [96..127]
      {12u, 64u,  70u, 32u, false, true},    // K_pad=96,  per-group gs=32 FWHT-32 tail [64..95]
      {12u, 64u, 100u, 128u, true, true},    // K_pad=128, per-group gs=128 asym zp + FWHT-32 tail
      {12u, 64u, 140u, 128u, false, true},   // K_pad=256, per-group gs=128 partial + all-zero tail
  };
  for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
    const auto& c = cases[ci];
    const uint32_t k_pad = ((c.K + c.gs - 1u) / c.gs) * c.gs;
    const auto A = rand_f32_with_outliers(c.M, c.K, 9100u + static_cast<uint32_t>(ci), true);
    std::vector<uint8_t> Wp;
    std::vector<float> Wref;
    pack_random_w4_repack_fwht(c.N, c.K, c.gs, c.has_zp, 9200u + static_cast<uint32_t>(ci), Wp, Wref);

    std::vector<float> C_ref(static_cast<size_t>(c.M) * c.N, 0.0f);
    for (uint32_t m = 0; m < c.M; ++m) {
      for (uint32_t n = 0; n < c.N; ++n) {
        double acc = 0.0;
        for (uint32_t k = 0; k < c.K; ++k) {
          acc += static_cast<double>(A[static_cast<size_t>(m) * c.K + k]) *
                 static_cast<double>(Wref[static_cast<size_t>(n) * c.K + k]);
        }
        C_ref[static_cast<size_t>(m) * c.N + n] = static_cast<float>(acc);
      }
    }

    std::vector<uint32_t> A_i8(static_cast<size_t>(c.M) * (k_pad / 4u), 0u);
    std::vector<float> C_got(static_cast<size_t>(c.M) * c.N, 0.0f);
    const uint32_t gsh = (c.gs == 128u) ? 2u : 0u;

    if (!c.per_group) {
      std::vector<float> A_sc(c.M, 0.0f);
      cl_xmx::launch_nd(c.M, 1u, 128u, 8u, [&] {
        prep_a_f32_fwht32_to_i8_row(A.data(), A_i8.data(), A_sc.data(), c.M, c.K, k_pad);
      });
      cl_xmx::launch_nd((c.M + 31u) / 32u, (c.N + 63u) / 64u, 32u, 8u, [&] {
        gemm_w4_sym_i8_xmx_bn64(Wp.data(), A_i8.data(), A_sc.data(), C_got.data(),
                                c.M, c.N, k_pad, gsh, 1.0f, 0.0f);
      });
    } else {
      const uint32_t ng = k_pad / c.gs;
      std::vector<float> A_sc(static_cast<size_t>(c.M) * ng, 0.0f);
      std::vector<float> A_sum(static_cast<size_t>(c.M) * ng, 0.0f);
      cl_xmx::launch_nd((ng + 7u) / 8u, c.M, 64u, 8u, [&] {
        prep_a_f32_to_i8_group(A.data(), A_i8.data(), A_sc.data(), A_sum.data(),
                               c.M, c.K, k_pad, c.gs, 1u);
      });
      cl_xmx::launch_nd((c.M + 31u) / 32u, (c.N + 63u) / 64u, 32u, 8u, [&] {
        gemm_w4_grp_i8_xmx_bn64(Wp.data(), A_i8.data(), A_sc.data(), A_sum.data(), C_got.data(),
                                c.M, c.N, k_pad, gsh, c.has_zp ? 1u : 0u, 1.0f, 0.0f);
      });
    }
    const double cos = cosine_sim(C_ref, C_got);
    std::printf("  [fwht32-tail] case=%zu K=%u/%u gs=%u zp=%u grp=%u cos=%.7f\n",
                ci, c.K, k_pad, c.gs, c.has_zp ? 1u : 0u, c.per_group ? 1u : 0u, cos);
    ASSERT_TRUE(cos >= 0.9995);
  }
}

// Test 7: End-to-end MoE BM=32 with BOTH W_gate/W_up AND W_down_exps packed with FWHT-32
//   (covers per-row X & per-group X, dn_gs=32/128, sym & asym zp, and non-32-aligned inter!)
ARCJET_TEST(v16_i8_prefill_moe_m32_down_fwht32_parity) {
  struct MoeFwhtCase {
    uint32_t T, D, inter, top_k, num_experts;
    uint16_t gu_gs, dn_gs;
    bool has_zp;
    bool x_per_row;
  };
  const MoeFwhtCase cases[] = {
      {20u, 256u, 128u, 2u, 4u,  32u,  32u, false, true},   // per-row FWHT X + sym g32 FWHT W_down
      {20u, 256u, 256u, 2u, 4u, 128u, 128u, false, true},   // per-row FWHT X + sym g128 FWHT W_down
      {20u, 256u, 140u, 2u, 4u, 128u, 128u, true,  false},  // per-group FWHT X + asym zp + non-32 inter=140
      {20u, 256u, 128u, 2u, 4u,  32u,  32u, true,  false},  // per-group FWHT X + asym zp g32 FWHT W_down
  };

  for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
    const auto& c = cases[ci];
    const uint32_t P = c.T * c.top_k;
    const uint32_t D_pad = ((c.D + c.gu_gs - 1u) / c.gu_gs) * c.gu_gs;
    const uint32_t inter_pad = ((c.inter + c.dn_gs - 1u) / c.dn_gs) * c.dn_gs;
    const auto X = rand_f32_with_outliers(c.T, c.D, 9500u + static_cast<uint32_t>(ci), true);

    const uint64_t g_stride = arcjet::cpu::w4_xe_bytes(c.inter, D_pad, c.gu_gs, c.has_zp);
    const uint64_t d_stride = arcjet::cpu::w4_xe_bytes(c.D, inter_pad, c.dn_gs, c.has_zp);
    std::vector<uint8_t> wg_all(c.num_experts * g_stride, 0u);
    std::vector<uint8_t> wu_all(c.num_experts * g_stride, 0u);
    std::vector<uint8_t> wd_all(c.num_experts * d_stride, 0u);
    std::vector<std::vector<float>> wg_ref(c.num_experts), wu_ref(c.num_experts), wd_ref(c.num_experts);
    for (uint32_t e = 0; e < c.num_experts; ++e) {
      std::vector<uint8_t> pg, pu, pd;
      pack_random_w4_repack_fwht(c.inter, c.D, c.gu_gs, c.has_zp, 9600u + e * 11u + static_cast<uint32_t>(ci), pg, wg_ref[e]);
      pack_random_w4_repack_fwht(c.inter, c.D, c.gu_gs, c.has_zp, 9700u + e * 11u + static_cast<uint32_t>(ci), pu, wu_ref[e]);
      pack_random_w4_repack_fwht(c.D, c.inter, c.dn_gs, c.has_zp, 9800u + e * 11u + static_cast<uint32_t>(ci), pd, wd_ref[e]);
      std::memcpy(wg_all.data() + e * g_stride, pg.data(), g_stride);
      std::memcpy(wu_all.data() + e * g_stride, pu.data(), g_stride);
      std::memcpy(wd_all.data() + e * d_stride, pd.data(), d_stride);
    }

    std::mt19937 rng(9900u + static_cast<uint32_t>(ci));
    std::vector<uint32_t> eids(P);
    std::vector<float> ewts(P);
    for (uint32_t t = 0; t < c.T; ++t) {
      const uint32_t e0 = rng() % c.num_experts;
      const uint32_t e1 = (e0 + 1u + (rng() % (c.num_experts - 1u))) % c.num_experts;
      eids[t * c.top_k + 0u] = e0;
      eids[t * c.top_k + 1u] = e1;
      const float w0 = 0.25f + 0.5f * static_cast<float>(rng() % 100u) / 100.0f;
      ewts[t * c.top_k + 0u] = w0;
      ewts[t * c.top_k + 1u] = 1.0f - w0;
    }

    std::vector<float> Y_ref(static_cast<size_t>(c.T) * c.D, 0.0f);
    for (uint32_t t = 0; t < c.T; ++t) {
      for (uint32_t s = 0; s < c.top_k; ++s) {
        const uint32_t e = eids[t * c.top_k + s];
        const float wt = ewts[t * c.top_k + s];
        std::vector<float> mid(c.inter, 0.0f);
        for (uint32_t i = 0; i < c.inter; ++i) {
          double gv = 0.0, uv = 0.0;
          for (uint32_t k = 0; k < c.D; ++k) {
            const double xv = X[static_cast<size_t>(t) * c.D + k];
            gv += xv * wg_ref[e][static_cast<size_t>(i) * c.D + k];
            uv += xv * wu_ref[e][static_cast<size_t>(i) * c.D + k];
          }
          mid[i] = static_cast<float>((gv / (1.0 + std::exp(-gv))) * uv);
        }
        for (uint32_t d = 0; d < c.D; ++d) {
          double acc = 0.0;
          for (uint32_t i = 0; i < c.inter; ++i) {
            acc += static_cast<double>(mid[i]) * wd_ref[e][static_cast<size_t>(d) * c.inter + i];
          }
          Y_ref[static_cast<size_t>(t) * c.D + d] += wt * static_cast<float>(acc);
        }
      }
    }

    const uint32_t tile_m = 32u;
    const uint32_t max_tiles = std::min<uint32_t>(P, (P + tile_m - 1u) / tile_m + 256u);
    std::vector<uint32_t> cursors(256u, 0u), tile_cnt(16u, 0u), stoks(P, 0u), inv_pos(P, 0u);
    std::vector<uint4> tile_desc(max_tiles, uint4(0u));
    cl_xmx::launch_nd(1u, 1u, 256u, 8u, [&] {
      moe_sort_histogram_and_tiles(eids.data(), P, tile_m, cursors.data(), tile_desc.data(), tile_cnt.data());
    });
    cl_xmx::launch_nd((P + 63u) / 64u, 1u, 64u, 8u, [&] {
      moe_sort_scatter(eids.data(), P, c.top_k, cursors.data(), stoks.data(), inv_pos.data());
    });

    const uint32_t x_ng = c.x_per_row ? 1u : (D_pad / c.gu_gs);
    const uint32_t mid_ng = inter_pad / c.dn_gs;
    std::vector<uint32_t> X_i8(static_cast<size_t>(c.T) * (D_pad / 4u), 0u);
    std::vector<float> X_sc(static_cast<size_t>(c.T) * x_ng, 0.0f);
    std::vector<float> X_sum(static_cast<size_t>(c.T) * x_ng, 0.0f);
    std::vector<uint32_t> Mid_i8(static_cast<size_t>(P) * (inter_pad / 4u), 0u);
    std::vector<float> Mid_sc(static_cast<size_t>(P) * mid_ng, 0.0f);
    std::vector<float> Mid_sum(static_cast<size_t>(P) * mid_ng, 0.0f);
    std::vector<float> Out_f32(static_cast<size_t>(P) * c.D, 0.0f);

    if (c.x_per_row) {
      cl_xmx::launch_nd(c.T, 1u, 128u, 8u, [&] {
        prep_a_f32_fwht32_to_i8_row(X.data(), X_i8.data(), X_sc.data(), c.T, c.D, D_pad);
      });
    } else {
      cl_xmx::launch_nd((x_ng + 7u) / 8u, c.T, 64u, 8u, [&] {
        prep_a_f32_to_i8_group(X.data(), X_i8.data(), X_sc.data(), X_sum.data(),
                               c.T, c.D, D_pad, c.gu_gs, 1u);
      });
    }

    const uint32_t gu_gsh = (c.gu_gs == 128u) ? 2u : 0u;
    const uint32_t dn_gsh = (c.dn_gs == 128u) ? 2u : 0u;
    cl_xmx::launch_nd(tile_cnt[0], 1u, 512u, 8u, [&] {
      moe_gu_w4_zp_i8_fused_m32(wg_all.data(), wu_all.data(), g_stride, g_stride,
                                X_i8.data(), X_sc.data(), X_sum.data(), stoks.data(),
                                Mid_i8.data(), Mid_sc.data(), Mid_sum.data(),
                                tile_desc.data(), tile_cnt.data(),
                                c.inter, inter_pad, D_pad, gu_gsh,
                                c.has_zp ? 1u : 0u, c.dn_gs,
                                c.x_per_row ? 1u : 0u, /*dn_fwht32=*/1u);
    });
    cl_xmx::launch_nd((c.D + 511u) / 512u, tile_cnt[0], 128u, 8u, [&] {
      moe_dn_w4_zp_i8_m32(wd_all.data(), d_stride, Mid_i8.data(), Mid_sc.data(), Mid_sum.data(),
                          Out_f32.data(), tile_desc.data(), tile_cnt.data(), c.D, inter_pad,
                          dn_gsh, c.has_zp ? 1u : 0u);
    });

    std::vector<float> Y_got(static_cast<size_t>(c.T) * c.D, -77.0f);
    cl_xmx::launch_nd(((c.D >> 2) + 63u) / 64u, c.T, 64u, 8u, [&] {
      moe_weighted_reduce_f32_vec4(reinterpret_cast<const float4*>(Out_f32.data()), inv_pos.data(),
                                   ewts.data(), reinterpret_cast<float4*>(Y_got.data()),
                                   c.T, c.top_k, c.D >> 2);
    });
    const double cos = cosine_sim(Y_ref, Y_got);
    std::printf("  [moe-m32-down-fwht32] case=%zu inter=%u/%u gu_gs=%u dn_gs=%u zp=%u xrow=%u cos=%.7f\n",
                ci, c.inter, inter_pad, c.gu_gs, c.dn_gs, c.has_zp ? 1u : 0u, c.x_per_row ? 1u : 0u, cos);
    ASSERT_TRUE(cos >= 0.9995);
  }
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
