// ARCJet v2.1 Track W2-K2 — Multi-threaded OpenCL-C-as-C++ XMX & Naive GEMM Host Emulation Test
// Exercises production OpenCL kernels extracted directly from `xe_gemm_xmx.cl` & `xe_gemm_naive.cl`:
//   - `prep_a_f32_to_i8_row_sum` (1-pass 4x/8x float4 & 2-pass tail paths vs `prep_a_f32_to_i8_row`)
//   - `gemm_w6_xe_xmx_bn64` & `gemm_w6_xe_xmx_bn128` (chained int32 g64 & g32, sym & scale-word ZP)
//   - `gemm_w5_xe_xmx_bn64` & `gemm_w5_xe_xmx_bn128` (chained int32 g64 & g32, sym & scale-word ZP)
//   - `gemm_w6_xe` & `gemm_w5_xe` (SG=8 coalesced naive fallback)
// Across M in {1, 8, 16, 32, 64, 130}, N in {8, 64, 128, 256} (+ unaligned N/K & odd-K32 tails),
// K in {64, 128, 512, 2048} (+ K=4096 256-thread path), gs in {32, 64}, has_zp in {0, 1},
// beta in {0.0f, 1.0f}.

#include "test_harness.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "arcjet/cpu_ops.h"
#include "xe_gemm_i8.h"
#include "../xe_seq/cl_xmx_cpu_shim.h"

// Additional OpenCL C built-ins & vector operators for host C++ shim execution
inline int sub_group_reduce_add(int v) {
  return static_cast<int>(sub_group_reduce_add(static_cast<uint>(v)));
}

inline uint bitselect(uint a, uint b, uint c) {
  return (a & ~c) | (b & c);
}

inline uint8 as_uint8(int8 v) {
  return bit_cast_cl<uint8>(v);
}

inline int8 vload8(size_t off, const int* p) {
  const int* q = p + off * 8;
  return {q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7]};
}

inline int8 operator*(int8 a, int s) {
  return {a.s0 * s, a.s1 * s, a.s2 * s, a.s3 * s,
          a.s4 * s, a.s5 * s, a.s6 * s, a.s7 * s};
}

inline int8& operator-=(int8& a, int8 b) {
  a.s0 -= b.s0; a.s1 -= b.s1; a.s2 -= b.s2; a.s3 -= b.s3;
  a.s4 -= b.s4; a.s5 -= b.s5; a.s6 -= b.s6; a.s7 -= b.s7;
  return a;
}

// Helpers matching `src/kernels/xe/common/xe_quant_dequant.h` verbatim
inline float u16_to_f32(ushort h) {
  return static_cast<float>(as_half(h));
}

inline uint align_up_u32(uint v, uint a) {
  return ((v + a - 1u) / a) * a;
}

inline ulong soa_sg8_idx(uint nb, uint kg, uint num_kg, uint lane) {
  return ((ulong)nb * (ulong)num_kg + (ulong)kg) * 8ul + (ulong)lane;
}

inline int8 unpack_w6_xe_k32(uint4 lo4, uint2 hi2) {
  const uint b0  = lo4.x & 0xFCFCFCFCu;
  const uint b1  = lo4.y & 0xFCFCFCFCu;
  const uint b2  = lo4.z & 0xFCFCFCFCu;
  const uint t01 = ((lo4.x << 2) & 0x0C0C0C0Cu) | ((lo4.y << 4) & 0x30303030u);
  const uint b3  = bitselect(lo4.z << 6, t01, 0x3F3F3F3Fu);

  const uint b4  = lo4.w & 0xFCFCFCFCu;
  const uint b5  = hi2.x & 0xFCFCFCFCu;
  const uint b6  = hi2.y & 0xFCFCFCFCu;
  const uint t45 = ((lo4.w << 2) & 0x0C0C0C0Cu) | ((hi2.x << 4) & 0x30303030u);
  const uint b7  = bitselect(hi2.y << 6, t45, 0x3F3F3F3Fu);
  return as_int8(uint8(b0, b1, b2, b3, b4, b5, b6, b7));
}

inline int8 unpack_w5_xe_k32(uint4 p, uint q) {
  const uint b0 = p.x & 0xF8F8F8F8u;
  const uint b1 = p.y & 0xF8F8F8F8u;
  const uint b2 = p.z & 0xF8F8F8F8u;
  const uint b3 = p.w & 0xF8F8F8F8u;
  const uint b4 = bitselect(p.x << 5, (q << 3) & 0x18181818u, 0x1F1F1F1Fu);
  const uint b5 = bitselect(p.y << 5, (q << 1) & 0x18181818u, 0x1F1F1F1Fu);
  const uint b6 = bitselect(p.z << 5, (q >> 1) & 0x18181818u, 0x1F1F1F1Fu);
  const uint b7 = bitselect(p.w << 5, (q >> 3) & 0x18181818u, 0x1F1F1F1Fu);
  return as_int8(uint8(b0, b1, b2, b3, b4, b5, b6, b7));
}

inline float decode_w6_scale(ushort sw, uint has_zp) {
  return u16_to_f32(has_zp ? static_cast<ushort>((sw & 0x03FFu) << 5) : sw);
}

inline int decode_w6_zs(ushort sw, uint has_zp) {
  return has_zp ? (static_cast<int>(sw >> 10) - 32) : 0;
}

inline float decode_w5_scale(ushort sw, uint has_zp) {
  return u16_to_f32(has_zp ? static_cast<ushort>((sw & 0x07FFu) << 4) : sw);
}

inline int decode_w5_zs(ushort sw, uint has_zp) {
  return has_zp ? (static_cast<int>(sw >> 11) - 16) : 0;
}

inline void accum_i8x4_tail(const float* x, uint wu, uint k0, uint K,
                            float* qx_io, float* sx_io) {
  float qx = *qx_io;
  float sx = *sx_io;
  if (k0 + 3u < K) {
    const float x0 = x[k0 + 0u];
    const float x1 = x[k0 + 1u];
    const float x2 = x[k0 + 2u];
    const float x3 = x[k0 + 3u];
    qx = fma(static_cast<float>(static_cast<int8_t>(wu & 0xFFu)), x0, qx);
    qx = fma(static_cast<float>(static_cast<int8_t>((wu >> 8) & 0xFFu)), x1, qx);
    qx = fma(static_cast<float>(static_cast<int8_t>((wu >> 16) & 0xFFu)), x2, qx);
    qx = fma(static_cast<float>(static_cast<int8_t>(wu >> 24)), x3, qx);
    sx += (x0 + x1) + (x2 + x3);
  } else {
    for (uint b = 0u; b < 4u; ++b) {
      const uint k = k0 + b;
      if (k < K) {
        const float xv = x[k];
        qx = fma(static_cast<float>(static_cast<int8_t>((wu >> (b * 8u)) & 0xFFu)), xv, qx);
        sx += xv;
      }
    }
  }
  *qx_io = qx;
  *sx_io = sx;
}

inline float dot_row_w6_xe(const uchar* W, const float* x,
                           uint n, uint N, uint K, uint gs, uint has_zp) {
  const uint eff_gs = (gs == 32u || gs == 64u) ? gs : 64u;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb = n >> 3;
  const uint lane = n & 7u;
  const uint k_pad = align_up_u32(K, eff_gs);
  const uint kb32 = k_pad >> 5;
  const uint num_kg = k_pad / eff_gs;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 192ul;

  const uint* p1 = reinterpret_cast<const uint*>(W);
  const ushort* p2 = reinterpret_cast<const ushort*>(W + p1_bytes);

  float acc = 0.0f;
  for (uint kb = 0u; kb < kb32; ++kb) {
    const uint kg = (kb * 32u) / eff_gs;
    const ushort sw = p2[soa_sg8_idx(nb, kg, num_kg, lane)];
    const float sc = decode_w6_scale(sw, has_zp);
    const float zs = static_cast<float>(decode_w6_zs(sw, has_zp));

    const ulong base = ((ulong)nb * (ulong)kb32 + (ulong)kb) * 48ul + (ulong)lane;
    const uint4 lo4(p1[base + 0ul], p1[base + 8ul], p1[base + 16ul], p1[base + 24ul]);
    const uint2 hi2(p1[base + 32ul], p1[base + 40ul]);
    const uint8 w = as_uint8(unpack_w6_xe_k32(lo4, hi2));
    const uint kbase = kb * 32u;

    float qx = 0.0f;
    float sx = 0.0f;
    accum_i8x4_tail(x, w.s0, kbase +  0u, K, &qx, &sx);
    accum_i8x4_tail(x, w.s1, kbase +  4u, K, &qx, &sx);
    accum_i8x4_tail(x, w.s2, kbase +  8u, K, &qx, &sx);
    accum_i8x4_tail(x, w.s3, kbase + 12u, K, &qx, &sx);
    accum_i8x4_tail(x, w.s4, kbase + 16u, K, &qx, &sx);
    accum_i8x4_tail(x, w.s5, kbase + 20u, K, &qx, &sx);
    accum_i8x4_tail(x, w.s6, kbase + 24u, K, &qx, &sx);
    accum_i8x4_tail(x, w.s7, kbase + 28u, K, &qx, &sx);
    acc = fma(sc, fma(-zs, sx, 0.25f * qx), acc);
  }
  return acc;
}

inline float dot_row_w5_xe(const uchar* W, const float* x,
                           uint n, uint N, uint K, uint gs, uint has_zp) {
  const uint eff_gs = (gs == 32u || gs == 64u) ? gs : 64u;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb = n >> 3;
  const uint lane = n & 7u;
  const uint k_pad = align_up_u32(K, 64u);
  const uint kb64 = k_pad >> 6;
  const uint num_kg = k_pad / eff_gs;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb64 * 320ul;

  const uint* p1 = reinterpret_cast<const uint*>(W);
  const ushort* p2 = reinterpret_cast<const ushort*>(W + p1_bytes);

  float acc = 0.0f;
  for (uint k64 = 0u; k64 < kb64; ++k64) {
    const ulong base = ((ulong)nb * (ulong)kb64 + (ulong)k64) * 80ul + (ulong)lane;
    for (uint sub = 0u; sub < 2u; ++sub) {
      const uint kb = k64 * 2u + sub;
      const uint kg = (kb * 32u) / eff_gs;
      const ushort sw = p2[soa_sg8_idx(nb, kg, num_kg, lane)];
      const float sc = decode_w5_scale(sw, has_zp);
      const float zs = static_cast<float>(decode_w5_zs(sw, has_zp));

      const ulong sb = base + (ulong)(sub * 40u);
      const uint4 pv(p1[sb + 0ul], p1[sb + 8ul], p1[sb + 16ul], p1[sb + 24ul]);
      const uint qv = p1[sb + 32ul];
      const uint8 w = as_uint8(unpack_w5_xe_k32(pv, qv));
      const uint kbase = kb * 32u;

      float qx = 0.0f;
      float sx = 0.0f;
      accum_i8x4_tail(x, w.s0, kbase +  0u, K, &qx, &sx);
      accum_i8x4_tail(x, w.s1, kbase +  4u, K, &qx, &sx);
      accum_i8x4_tail(x, w.s2, kbase +  8u, K, &qx, &sx);
      accum_i8x4_tail(x, w.s3, kbase + 12u, K, &qx, &sx);
      accum_i8x4_tail(x, w.s4, kbase + 16u, K, &qx, &sx);
      accum_i8x4_tail(x, w.s5, kbase + 20u, K, &qx, &sx);
      accum_i8x4_tail(x, w.s6, kbase + 24u, K, &qx, &sx);
      accum_i8x4_tail(x, w.s7, kbase + 28u, K, &qx, &sx);
      acc = fma(sc, fma(-zs, sx, 0.125f * qx), acc);
    }
  }
  return acc;
}

inline void write_c(float* C, ulong idx, float val, float alpha, float beta) {
  C[idx] = (beta == 0.0f) ? (alpha * val) : fma(alpha, val, beta * C[idx]);
}

inline void write_c_elem(float* C, ulong idx, float val, float alpha, float beta) {
  C[idx] = (beta == 0.0f) ? (alpha * val) : fma(alpha, val, beta * C[idx]);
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

#define STORE_TILE_8X8_SCALED(C_ptr, m0_val, row_off, cn_val, M_val, N_val, v_f8, asc_f8, a_v, b_v) \
  do {                                                                                              \
    const float8 _sv = (v_f8) * (asc_f8);                                                           \
    STORE_TILE_8X8((C_ptr), (m0_val), (row_off), (cn_val), (M_val), (N_val), _sv, (a_v), (b_v));    \
  } while (0)

#include "w5_w6_naive_kernels.inc"
#include "w5_w6_xmx_kernels.inc"
#include "slm_a_emu.h"

namespace {

struct PackedTestWeights {
  std::vector<uint8_t> packed;
  std::vector<float> w_deq;  // [N, K] exact dequantized FP32 weights
};

// Canonical W6_XE test packer matching `xe_quant_dequant.h` 2-plane ABI:
//   Plane 1: [nb_cnt][K32][6][8] uint32_t (192 B/tile, MSB-aligned 4*q_s in int8)
//   Plane 2: [nb_cnt][num_kg][8] uint16_t (raw FP16 scale when has_zp=0; 10b scale + 6b z_s when has_zp=1)
PackedTestWeights make_w6_xe_weights(uint32_t N, uint32_t K, uint32_t gs, uint32_t has_zp,
                                     uint32_t seed) {
  const uint32_t nb_cnt = (N + 7u) >> 3;
  const uint32_t K_pad = align_up_u32(K, gs);
  const uint32_t K32 = K_pad >> 5;
  const uint32_t num_kg = K_pad / gs;
  const size_t p1_bytes = static_cast<size_t>(nb_cnt) * K32 * 192u;
  const size_t p2_bytes = static_cast<size_t>(nb_cnt) * num_kg * 16u;

  PackedTestWeights out;
  out.packed.assign(p1_bytes + p2_bytes, 0u);
  out.w_deq.assign(static_cast<size_t>(N) * K, 0.0f);

  auto* p1 = reinterpret_cast<uint32_t*>(out.packed.data());
  auto* p2 = reinterpret_cast<uint16_t*>(out.packed.data() + p1_bytes);

  std::mt19937 rng(seed);
  // Pre-generate scales & zero-points per (n, kg)
  std::vector<float> sc_tbl(static_cast<size_t>(nb_cnt * 8u) * num_kg, 0.0f);
  std::vector<int> zs_tbl(static_cast<size_t>(nb_cnt * 8u) * num_kg, 0);

  for (uint32_t nb = 0; nb < nb_cnt; ++nb) {
    for (uint32_t kg = 0; kg < num_kg; ++kg) {
      for (uint32_t lane = 0; lane < 8u; ++lane) {
        const uint32_t n = nb * 8u + lane;
        uint16_t sw = 0u;
        if (n < N) {
          const float raw_sc = 0.004f + 0.02f * static_cast<float>(rng() % 17u) / 16.0f;
          if (has_zp != 0u) {
            const uint16_t h16 = static_cast<uint16_t>(arcjet::cpu::fp32_to_fp16(raw_sc) & 0x7FE0u);
            const int z_s = static_cast<int>(rng() % 25u) - 12;  // asymmetric shift in [-12, +12]
            sw = static_cast<uint16_t>((h16 >> 5) | (static_cast<uint16_t>(z_s + 32) << 10));
          } else {
            sw = arcjet::cpu::fp32_to_fp16(raw_sc);
          }
        }
        p2[soa_sg8_idx(nb, kg, num_kg, lane)] = sw;
        sc_tbl[static_cast<size_t>(n) * num_kg + kg] = decode_w6_scale(sw, has_zp);
        zs_tbl[static_cast<size_t>(n) * num_kg + kg] = decode_w6_zs(sw, has_zp);
      }
    }
  }

  for (uint32_t nb = 0; nb < nb_cnt; ++nb) {
    for (uint32_t kb = 0; kb < K32; ++kb) {
      const uint32_t kg = (kb * 32u) / gs;
      const size_t tile_base = (static_cast<size_t>(nb) * K32 + kb) * 48u;
      for (uint32_t lane = 0; lane < 8u; ++lane) {
        const uint32_t n = nb * 8u + lane;
        uint32_t u6[32]{};
        for (uint32_t i = 0; i < 32u; ++i) {
          const uint32_t k = kb * 32u + i;
          int q_s = 0;
          if (n < N && k < K) {
            q_s = static_cast<int>(rng() % 64u) - 32;  // full [-32, +31] range
            const float sc = sc_tbl[static_cast<size_t>(n) * num_kg + kg];
            const int zs = zs_tbl[static_cast<size_t>(n) * num_kg + kg];
            out.w_deq[static_cast<size_t>(n) * K + k] = sc * static_cast<float>(q_s - zs);
          }
          u6[i] = static_cast<uint32_t>(q_s) & 0x3Fu;
        }
        for (uint32_t half_blk = 0; half_blk < 2u; ++half_blk) {
          const uint32_t e_base = half_blk * 16u;
          uint32_t w0 = 0u, w1 = 0u, w2 = 0u;
          for (uint32_t b = 0; b < 4u; ++b) {
            const uint32_t c0 = u6[e_base +  0u + b];
            const uint32_t c1 = u6[e_base +  4u + b];
            const uint32_t c2 = u6[e_base +  8u + b];
            const uint32_t c3 = u6[e_base + 12u + b];
            w0 |= (((c0 << 2) | ((c3 >> 0) & 0x3u)) & 0xFFu) << (b * 8u);
            w1 |= (((c1 << 2) | ((c3 >> 2) & 0x3u)) & 0xFFu) << (b * 8u);
            w2 |= (((c2 << 2) | ((c3 >> 4) & 0x3u)) & 0xFFu) << (b * 8u);
          }
          p1[tile_base + (half_blk * 3u + 0u) * 8u + lane] = w0;
          p1[tile_base + (half_blk * 3u + 1u) * 8u + lane] = w1;
          p1[tile_base + (half_blk * 3u + 2u) * 8u + lane] = w2;
        }
      }
    }
  }
  return out;
}

// Canonical W5_XE test packer matching `xe_quant_dequant.h` 2-plane ABI:
//   Plane 1: [nb_cnt][K64][10][8] uint32_t (320 B/super-tile, MSB-aligned 8*q_s in int8)
//   Plane 2: [nb_cnt][num_kg][8] uint16_t (raw FP16 scale when has_zp=0; 11b scale + 5b z_s when has_zp=1)
PackedTestWeights make_w5_xe_weights(uint32_t N, uint32_t K, uint32_t gs, uint32_t has_zp,
                                     uint32_t seed) {
  const uint32_t nb_cnt = (N + 7u) >> 3;
  const uint32_t K_pad = align_up_u32(K, 64u);
  const uint32_t K64 = K_pad >> 6;
  const uint32_t num_kg = K_pad / gs;
  const size_t p1_bytes = static_cast<size_t>(nb_cnt) * K64 * 320u;
  const size_t p2_bytes = static_cast<size_t>(nb_cnt) * num_kg * 16u;

  PackedTestWeights out;
  out.packed.assign(p1_bytes + p2_bytes, 0u);
  out.w_deq.assign(static_cast<size_t>(N) * K, 0.0f);

  auto* p1 = reinterpret_cast<uint32_t*>(out.packed.data());
  auto* p2 = reinterpret_cast<uint16_t*>(out.packed.data() + p1_bytes);

  std::mt19937 rng(seed);
  std::vector<float> sc_tbl(static_cast<size_t>(nb_cnt * 8u) * num_kg, 0.0f);
  std::vector<int> zs_tbl(static_cast<size_t>(nb_cnt * 8u) * num_kg, 0);

  for (uint32_t nb = 0; nb < nb_cnt; ++nb) {
    for (uint32_t kg = 0; kg < num_kg; ++kg) {
      for (uint32_t lane = 0; lane < 8u; ++lane) {
        const uint32_t n = nb * 8u + lane;
        uint16_t sw = 0u;
        if (n < N) {
          const float raw_sc = 0.008f + 0.03f * static_cast<float>(rng() % 17u) / 16.0f;
          if (has_zp != 0u) {
            const uint16_t h16 = static_cast<uint16_t>(arcjet::cpu::fp32_to_fp16(raw_sc) & 0x7FF0u);
            const int z_s = static_cast<int>(rng() % 13u) - 6;  // asymmetric shift in [-6, +6]
            sw = static_cast<uint16_t>((h16 >> 4) | (static_cast<uint16_t>(z_s + 16) << 11));
          } else {
            sw = arcjet::cpu::fp32_to_fp16(raw_sc);
          }
        }
        p2[soa_sg8_idx(nb, kg, num_kg, lane)] = sw;
        sc_tbl[static_cast<size_t>(n) * num_kg + kg] = decode_w5_scale(sw, has_zp);
        zs_tbl[static_cast<size_t>(n) * num_kg + kg] = decode_w5_zs(sw, has_zp);
      }
    }
  }

  for (uint32_t nb = 0; nb < nb_cnt; ++nb) {
    for (uint32_t k64 = 0; k64 < K64; ++k64) {
      const size_t super_base = (static_cast<size_t>(nb) * K64 + k64) * 80u;
      for (uint32_t sub = 0; sub < 2u; ++sub) {
        const uint32_t kb = k64 * 2u + sub;
        const uint32_t kg = (kb * 32u) / gs;
        const size_t sub_base = super_base + sub * 40u;
        for (uint32_t lane = 0; lane < 8u; ++lane) {
          const uint32_t n = nb * 8u + lane;
          uint32_t u5[32]{};
          for (uint32_t i = 0; i < 32u; ++i) {
            const uint32_t k = kb * 32u + i;
            int q_s = 0;
            if (n < N && k < K) {
              q_s = static_cast<int>(rng() % 32u) - 16;  // full [-16, +15] range
              const float sc = sc_tbl[static_cast<size_t>(n) * num_kg + kg];
              const int zs = zs_tbl[static_cast<size_t>(n) * num_kg + kg];
              out.w_deq[static_cast<size_t>(n) * K + k] = sc * static_cast<float>(q_s - zs);
            }
            u5[i] = static_cast<uint32_t>(q_s) & 0x1Fu;
          }
          uint32_t p_words[4]{};
          uint32_t q_word = 0u;
          for (uint32_t b = 0; b < 4u; ++b) {
            for (uint32_t r = 0; r < 4u; ++r) {
              const uint32_t lo_e = u5[r * 4u + b];
              const uint32_t hi_e = u5[16u + r * 4u + b];
              const uint32_t byte_p = ((lo_e << 3) | ((hi_e >> 2) & 0x7u)) & 0xFFu;
              p_words[r] |= byte_p << (b * 8u);
            }
            const uint32_t q_byte = ((u5[16u + b] & 0x3u) << 0) |
                                    ((u5[20u + b] & 0x3u) << 2) |
                                    ((u5[24u + b] & 0x3u) << 4) |
                                    ((u5[28u + b] & 0x3u) << 6);
            q_word |= q_byte << (b * 8u);
          }
          for (uint32_t r = 0; r < 4u; ++r) {
            p1[sub_base + r * 8u + lane] = p_words[r];
          }
          p1[sub_base + 32u + lane] = q_word;
        }
      }
    }
  }
  return out;
}

std::vector<float> make_rand_f32(size_t count, uint32_t seed, float lo = -1.25f, float hi = 1.25f) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<float> v(count);
  for (float& x : v) x = dist(rng);
  return v;
}

void ref_gemm_f32(const float* A, const float* W_deq, const float* C_init, float* C_out,
                  uint32_t M, uint32_t N, uint32_t K, float alpha, float beta) {
  for (uint32_t m = 0; m < M; ++m) {
    const float* a_row = A + static_cast<size_t>(m) * K;
    for (uint32_t n = 0; n < N; ++n) {
      const float* w_row = W_deq + static_cast<size_t>(n) * K;
      double acc = 0.0;
      for (uint32_t k = 0; k < K; ++k) {
        acc += static_cast<double>(a_row[k]) * static_cast<double>(w_row[k]);
      }
      const size_t idx = static_cast<size_t>(m) * N + n;
      const double base = (beta == 0.0f) ? 0.0 : static_cast<double>(beta) * C_init[idx];
      C_out[idx] = static_cast<float>(static_cast<double>(alpha) * acc + base);
    }
  }
}

void ref_gemm_i8_quantized(const uint32_t* A_i8_u32, const float* A_scale, const float* W_deq,
                           const float* C_init, float* C_out, uint32_t M, uint32_t N, uint32_t K,
                           uint32_t K_pad, float alpha, float beta) {
  const auto* a_i8 = reinterpret_cast<const int8_t*>(A_i8_u32);
  for (uint32_t m = 0; m < M; ++m) {
    const int8_t* q_row = a_i8 + static_cast<size_t>(m) * K_pad;
    const double asc = static_cast<double>(A_scale[m]);
    for (uint32_t n = 0; n < N; ++n) {
      const float* w_row = W_deq + static_cast<size_t>(n) * K;
      double acc = 0.0;
      for (uint32_t k = 0; k < K; ++k) {
        acc += (static_cast<double>(q_row[k]) * asc) * static_cast<double>(w_row[k]);
      }
      const size_t idx = static_cast<size_t>(m) * N + n;
      const double base = (beta == 0.0f) ? 0.0 : static_cast<double>(beta) * C_init[idx];
      C_out[idx] = static_cast<float>(static_cast<double>(alpha) * acc + base);
    }
  }
}

void verify_outputs(const std::vector<float>& got,
                    const std::vector<float>& ref_i8,
                    const std::vector<float>& ref_f32,
                    float max_i8_tol,
                    double min_cos_f32,
                    const char* tag) {
  ASSERT_EQ(got.size(), ref_i8.size());
  ASSERT_EQ(got.size(), ref_f32.size());

  float max_abs_i8 = 0.0f;
  double dot = 0.0;
  double ng = 0.0;
  double nr = 0.0;
  for (size_t i = 0; i < got.size(); ++i) {
    const float g = got[i];
    if (!std::isfinite(g)) {
      std::fprintf(stderr, "[FAIL %s] non-finite output at idx=%zu val=%g\n", tag, i, g);
    }
    ASSERT_TRUE(std::isfinite(g));
    const float diff_i8 = std::fabs(g - ref_i8[i]);
    if (diff_i8 > max_abs_i8) max_abs_i8 = diff_i8;
    dot += static_cast<double>(g) * static_cast<double>(ref_f32[i]);
    ng += static_cast<double>(g) * static_cast<double>(g);
    nr += static_cast<double>(ref_f32[i]) * static_cast<double>(ref_f32[i]);
  }
  if (max_abs_i8 >= max_i8_tol) {
    std::fprintf(stderr, "[FAIL %s] max_abs_i8=%g >= tol=%g\n", tag, max_abs_i8, max_i8_tol);
  }
  ASSERT_TRUE(max_abs_i8 < max_i8_tol);

  if (nr > 1e-12) {
    const double cos_sim = dot / (std::sqrt(ng) * std::sqrt(nr));
    if (cos_sim < min_cos_f32) {
      std::fprintf(stderr, "[FAIL %s] cos_f32=%.8f < %.8f\n", tag, cos_sim, min_cos_f32);
    }
    ASSERT_TRUE(cos_sim >= min_cos_f32);
  }
}

void run_single_case(bool is_w6, uint32_t M, uint32_t N, uint32_t K, uint32_t gs, uint32_t has_zp,
                     float alpha, float beta, uint32_t seed) {
  const uint32_t K_pad = align_up_u32(K, is_w6 ? gs : 64u);
  const uint32_t K32 = K_pad >> 5;
  const PackedTestWeights pw = is_w6 ? make_w6_xe_weights(N, K, gs, has_zp, seed)
                                     : make_w5_xe_weights(N, K, gs, has_zp, seed + 17u);
  const std::vector<float> A = make_rand_f32(static_cast<size_t>(M) * K, seed + 101u);
  const std::vector<float> C_init = make_rand_f32(static_cast<size_t>(M) * N, seed + 202u, -0.5f, 0.5f);

  std::vector<float> C_ref_f32(static_cast<size_t>(M) * N, 0.0f);
  ref_gemm_f32(A.data(), pw.w_deq.data(), C_init.data(), C_ref_f32.data(), M, N, K, alpha, beta);

  // 1. Naive OpenCL GEMM kernel (`gemm_w6_xe` / `gemm_w5_xe`)
  //    Test production 64-thread work-group indexing on compact grids, and fast 1-thread
  //    execution on large (M*N) grids (naive kernel uses zero SLM/subgroup barriers).
  {
    std::vector<float> C_naive = C_init;
    const bool use_mt_naive = (M <= 16u && N <= 64u);
    const uint32_t n_lsz = use_mt_naive ? 64u : 1u;
    const uint32_t n_sg = use_mt_naive ? 8u : 1u;
    cl_xmx::launch_nd((N + n_lsz - 1u) / n_lsz, M, n_lsz, n_sg, [&] {
      if (is_w6) {
        gemm_w6_xe(pw.packed.data(), A.data(), C_naive.data(), M, N, K, gs, has_zp, alpha, beta);
      } else {
        gemm_w5_xe(pw.packed.data(), A.data(), C_naive.data(), M, N, K, gs, has_zp, alpha, beta);
      }
    });
    verify_outputs(C_naive, C_ref_f32, C_ref_f32, 1e-4f, 0.999999, "naive_vs_f32");
  }

  // 2. Activation prep (`prep_a_f32_to_i8_row_sum`) + exact sum verification
  //    (128-thread & 256-thread paths are exhaustively verified in Test 1; use 32 threads for
  //    large-M sweep cases to avoid 128-thread oversubscription futex storms on host CPU).
  const uint32_t prep_lsz =
      (M <= 16u) ? ((K == K_pad && K_pad > 2048u && K_pad <= 8192u) ? 256u : 128u) : 32u;
  std::vector<uint32_t> A_i8(static_cast<size_t>(M) * (K_pad >> 2), 0u);
  std::vector<float> A_scale(M, 0.0f);
  std::vector<int> A_sum_i32(static_cast<size_t>(M) * K32, -999999);

  cl_xmx::launch_nd(M, 1u, prep_lsz, 8u, [&] {
    prep_a_f32_to_i8_row_sum(A.data(), A_i8.data(), A_scale.data(), A_sum_i32.data(), M, K, K_pad);
  });

  // Verify A_sum_i32 equals exact integer block-32 sum of A_i8
  const auto* a_i8_bytes = reinterpret_cast<const int8_t*>(A_i8.data());
  for (uint32_t m = 0; m < M; ++m) {
    ASSERT_TRUE(std::isfinite(A_scale[m]));
    for (uint32_t kb = 0; kb < K32; ++kb) {
      int expected_sum = 0;
      for (uint32_t i = 0; i < 32u; ++i) {
        expected_sum += static_cast<int>(a_i8_bytes[static_cast<size_t>(m) * K_pad + kb * 32u + i]);
      }
      ASSERT_EQ(A_sum_i32[static_cast<size_t>(m) * K32 + kb], expected_sum);
    }
  }

  std::vector<float> C_ref_i8(static_cast<size_t>(M) * N, 0.0f);
  ref_gemm_i8_quantized(A_i8.data(), A_scale.data(), pw.w_deq.data(), C_init.data(),
                        C_ref_i8.data(), M, N, K, K_pad, alpha, beta);

  const float alpha_eff = alpha * (is_w6 ? 0.25f : 0.125f);
  const int* sum_ptr = (has_zp != 0u) ? A_sum_i32.data() : nullptr;

  // 3. XMX INT8 `bn64` (`gemm_w6_xe_xmx_bn64` / `gemm_w5_xe_xmx_bn64`)
  std::vector<float> C_bn64 = C_init;
  cl_xmx::launch_nd((M + 31u) / 32u, (N + 63u) / 64u, 32u, 8u, [&] {
    if (is_w6) {
      gemm_w6_xe_xmx_bn64(pw.packed.data(), A_i8.data(), A_scale.data(), sum_ptr, C_bn64.data(),
                          M, N, K_pad, gs, has_zp, alpha_eff, beta);
    } else {
      gemm_w5_xe_xmx_bn64(pw.packed.data(), A_i8.data(), A_scale.data(), sum_ptr, C_bn64.data(),
                          M, N, K_pad, gs, has_zp, alpha_eff, beta);
    }
  });
  verify_outputs(C_bn64, C_ref_i8, C_ref_f32, 1e-4f, 0.999, "xmx_bn64");

  // 4. XMX INT8 `bn128` (`gemm_w6_xe_xmx_bn128` / `gemm_w5_xe_xmx_bn128`)
  std::vector<float> C_bn128 = C_init;
  cl_xmx::launch_nd((M + 31u) / 32u, (N + 127u) / 128u, 32u, 8u, [&] {
    if (is_w6) {
      gemm_w6_xe_xmx_bn128(pw.packed.data(), A_i8.data(), A_scale.data(), sum_ptr, C_bn128.data(),
                           M, N, K_pad, gs, has_zp, alpha_eff, beta);
    } else {
      gemm_w5_xe_xmx_bn128(pw.packed.data(), A_i8.data(), A_scale.data(), sum_ptr, C_bn128.data(),
                           M, N, K_pad, gs, has_zp, alpha_eff, beta);
    }
  });
  verify_outputs(C_bn128, C_ref_i8, C_ref_f32, 1e-4f, 0.999, "xmx_bn128");

  // Under -ffp-contract=off IEEE FP32, bn64 and bn128 accumulate identical operations in identical order!
  ASSERT_EQ(std::memcmp(C_bn64.data(), C_bn128.data(), C_bn64.size() * sizeof(float)), 0);
}

}  // namespace

ARCJET_TEST(prep_a_f32_to_i8_row_sum_matches_row_across_all_3_paths) {
  struct PrepShape {
    uint32_t M;
    uint32_t K;
    uint32_t K_pad;
    uint32_t lsz;
  };
  const PrepShape shapes[] = {
      {17u, 64u, 64u, 128u},     // Path 1: 1-pass 4x float4 (partial SGs active, K32=2 <= 64)
      {8u, 2048u, 2048u, 128u},  // Path 1: 1-pass 4x float4 (full 2048, lsz=128 -> K32=64 <= 64)
      {5u, 4096u, 4096u, 256u},  // Path 1: 1-pass 4x float4 (lsz=256 -> K32=128 <= 128)
      {3u, 6144u, 6144u, 256u},  // Path 2: 1-pass 8x float4 (lsz=256 -> 128 < K32=192 <= 256, partial kb4..kb7)
      {5u, 8192u, 8192u, 256u},  // Path 2: 1-pass 8x float4 (lsz=256 -> K32=256 == nsg*8, full kb0..kb7)
      {9u, 91u, 96u, 128u},      // Path 3: 2-pass generic unaligned K < K_pad, odd K32 = 3
      {2u, 8256u, 8256u, 128u},  // Path 3: 2-pass generic K == K_pad > 8192 (K32=258 > nsg*8=128)
      {4u, 256u, 256u, 128u},    // Path 1 + zero-row rmax == 0.0f edge case tested below
  };

  constexpr uint32_t kNumShapes = static_cast<uint32_t>(sizeof(shapes) / sizeof(shapes[0]));
  for (uint32_t si = 0; si < kNumShapes; ++si) {
    const auto& s = shapes[si];
    std::vector<float> A = make_rand_f32(static_cast<size_t>(s.M) * s.K, 900u + si);
    if (si + 1u == kNumShapes) {
      // Zero out row 1 completely to test rmax == 0.0f guard!
      std::fill(A.begin() + s.K, A.begin() + 2u * s.K, 0.0f);
    }
    const uint32_t K32 = s.K_pad >> 5;
    std::vector<uint32_t> i8_ref(static_cast<size_t>(s.M) * (s.K_pad >> 2), 0xDEADBEEFu);
    std::vector<float> sc_ref(s.M, -1.0f);
    std::vector<uint32_t> i8_got(static_cast<size_t>(s.M) * (s.K_pad >> 2), 0xCAFEBABEu);
    std::vector<float> sc_got(s.M, -2.0f);
    std::vector<int> sum_got(static_cast<size_t>(s.M) * K32, 123456);

    cl_xmx::launch_nd(s.M, 1u, s.lsz, 8u, [&] {
      prep_a_f32_to_i8_row(A.data(), i8_ref.data(), sc_ref.data(), s.M, s.K, s.K_pad);
    });
    cl_xmx::launch_nd(s.M, 1u, s.lsz, 8u, [&] {
      prep_a_f32_to_i8_row_sum(A.data(), i8_got.data(), sc_got.data(), sum_got.data(), s.M, s.K,
                               s.K_pad);
    });

    ASSERT_EQ(std::memcmp(i8_ref.data(), i8_got.data(), i8_ref.size() * sizeof(uint32_t)), 0);
    ASSERT_EQ(std::memcmp(sc_ref.data(), sc_got.data(), sc_ref.size() * sizeof(float)), 0);

    const auto* q_bytes = reinterpret_cast<const int8_t*>(i8_got.data());
    for (uint32_t m = 0; m < s.M; ++m) {
      for (uint32_t kb = 0; kb < K32; ++kb) {
        int sum = 0;
        for (uint32_t i = 0; i < 32u; ++i) {
          sum += static_cast<int>(q_bytes[static_cast<size_t>(m) * s.K_pad + kb * 32u + i]);
        }
        ASSERT_EQ(sum_got[static_cast<size_t>(m) * K32 + kb], sum);
      }
    }
  }
}

ARCJET_TEST(w6_xe_and_w5_xe_xmx_and_naive_matrix_sweep) {
  struct SweepCase {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t gs;
    uint32_t has_zp;
    float alpha;
    float beta;
  };
  // Covers every M in {1, 8, 16, 32, 64, 130}, every N in {8, 64, 128, 256},
  // every K in {64, 128, 512, 2048}, both gs in {32, 64}, both has_zp in {0, 1},
  // and both beta in {0.0f, 1.0f} across BOTH W6_XE and W5_XE (`bn64`, `bn128`, and `naive`)!
  const SweepCase cases[] = {
      // M = 1 (single-row edge case)
      {1u, 8u, 64u, 64u, 0u, 1.0f, 0.0f},
      {1u, 64u, 128u, 32u, 1u, 0.75f, 1.0f},
      // M = 8 (minimum prefill XMX threshold)
      {8u, 64u, 64u, 32u, 0u, 1.0f, 0.0f},
      {8u, 128u, 128u, 64u, 1u, 1.0f, 1.0f},
      {8u, 8u, 2048u, 64u, 1u, 1.0f, 0.0f},
      // M = 16
      {16u, 8u, 512u, 32u, 1u, 1.0f, 0.0f},
      {16u, 256u, 128u, 64u, 0u, 0.8f, 1.0f},
      {16u, 64u, 2048u, 32u, 1u, 1.0f, 1.0f},
      // M = 32 (full 1-WG BM=32 tile)
      {32u, 128u, 512u, 64u, 1u, 1.0f, 0.0f},
      {32u, 256u, 64u, 32u, 0u, 1.0f, 1.0f},
      {32u, 128u, 2048u, 64u, 0u, 1.0f, 0.0f},
      {32u, 64u, 2048u, 64u, 1u, 1.0f, 1.0f},
      // M = 64 (multi-WG BM=32)
      {64u, 64u, 512u, 32u, 0u, 1.0f, 0.0f},
      {64u, 256u, 128u, 64u, 1u, 0.9f, 1.0f},
      // M = 130 (multi-WG + M tail 130 % 32 == 2, BN=64 & BN=128 multi-tile N=256)
      {130u, 8u, 64u, 32u, 1u, 1.0f, 0.0f},
      {130u, 128u, 128u, 64u, 0u, 1.0f, 1.0f},
      {130u, 256u, 512u, 64u, 1u, 1.0f, 0.0f},
  };

  uint32_t seed_id = 0;
  for (bool is_w6 : {true, false}) {
    for (const auto& c : cases) {
      run_single_case(is_w6, c.M, c.N, c.K, c.gs, c.has_zp, c.alpha, c.beta,
                      1000u + (++seed_id) * 29u);
    }
  }

  // Odd-K32 tail (`W6_XE g32` with K=96 -> K32=3, and unaligned K=91 -> K_pad=96, K32=3)
  // plus unaligned N/K/M tails for both W6_XE and W5_XE
  run_single_case(/*is_w6=*/true, 35u, 71u, 96u, 32u, 0u, 1.0f, 0.0f, 9101u);
  run_single_case(/*is_w6=*/true, 35u, 133u, 96u, 32u, 1u, 0.85f, 1.0f, 9102u);
  run_single_case(/*is_w6=*/true, 19u, 13u, 91u, 32u, 1u, 1.0f, 0.0f, 9103u);
  run_single_case(/*is_w6=*/true, 19u, 133u, 100u, 64u, 1u, 1.0f, 1.0f, 9104u);
  run_single_case(/*is_w6=*/false, 37u, 133u, 100u, 32u, 1u, 1.0f, 0.0f, 9105u);
  run_single_case(/*is_w6=*/false, 37u, 71u, 100u, 64u, 1u, 0.9f, 1.0f, 9106u);
}

ARCJET_TEST(w6_xe_and_w5_xe_dispatch_host_contracts) {
  uint8_t dummy[64]{};
  arcjet::xe::QuantMatrixView w6_sym{};
  w6_sym.data = dummy;
  w6_sym.dtype = arcjet::ArcjetDType::W6_XE;
  w6_sym.rows = 512u;
  w6_sym.cols = 2048u;
  w6_sym.group_size = 64u;
  w6_sym.has_zero_point = false;

  arcjet::xe::QuantMatrixView w6_default_gs = w6_sym;
  w6_default_gs.group_size = 0u;  // defaults to 64u

  arcjet::xe::QuantMatrixView w6_zp = w6_sym;
  w6_zp.has_zero_point = true;

  arcjet::xe::QuantMatrixView w5_sym = w6_sym;
  w5_sym.dtype = arcjet::ArcjetDType::W5_XE;
  w5_sym.group_size = 32u;

  arcjet::xe::QuantMatrixView w5_zp = w5_sym;
  w5_zp.has_zero_point = true;

  // Symmetric per-row INT8 shared bus is supported for gs in {32, 64} (and default 0 -> 64)
  ASSERT_TRUE(arcjet::xe::gemm::matmul_i8_in_supported(w6_sym, 0u));
  ASSERT_TRUE(arcjet::xe::gemm::matmul_i8_in_supported(w6_default_gs, 0u));
  ASSERT_TRUE(arcjet::xe::gemm::matmul_i8_in_supported(w5_sym, 0u));
  // Invalid group_size (16, 128) must be rejected for both W6_XE and W5_XE
  for (uint16_t bad_gs : {uint16_t(16u), uint16_t(128u)}) {
    arcjet::xe::QuantMatrixView w6_bad = w6_sym;
    w6_bad.group_size = bad_gs;
    arcjet::xe::QuantMatrixView w5_bad = w5_sym;
    w5_bad.group_size = bad_gs;
    ASSERT_TRUE(!arcjet::xe::gemm::matmul_i8_in_supported(w6_bad, 0u));
    ASSERT_TRUE(!arcjet::xe::gemm::matmul_i8_in_supported(w5_bad, 0u));
  }
  // has_zp=1 requires per-32-element A_sum_i32 via matmul_f32 or matmul_shared_a_i8_f32
  ASSERT_TRUE(!arcjet::xe::gemm::matmul_i8_in_supported(w6_zp, 0u));
  ASSERT_TRUE(!arcjet::xe::gemm::matmul_i8_in_supported(w5_zp, 0u));
  ASSERT_TRUE(!arcjet::xe::gemm::matmul_i8_in_supported(w6_zp, 64u));

  // Shared-A per-row bus supports W6_XE/W5_XE(has_zp=1) alongside W8_XE(has_zp=0) in one prep_a_row_sum
  arcjet::xe::QuantMatrixView w8_sym = w6_sym;
  w8_sym.dtype = arcjet::ArcjetDType::W8_XE;
  w8_sym.group_size = 32u;
  w8_sym.has_zero_point = false;
  arcjet::xe::QuantMatrixView w6_zp_g32 = w6_zp;
  w6_zp_g32.group_size = 32u;
  const arcjet::xe::QuantMatrixView shared_w6zp_w8[3] = {w6_zp_g32, w6_zp_g32, w8_sym};
  ASSERT_TRUE(arcjet::xe::gemm::matmul_shared_a_i8_supported(shared_w6zp_w8, 3u, false, 0u));
  ASSERT_TRUE(!arcjet::xe::gemm::matmul_shared_a_i8_supported(shared_w6zp_w8, 3u, true, 0u));
  ASSERT_TRUE(!arcjet::xe::gemm::matmul_shared_a_i8_supported(shared_w6zp_w8, 3u, false, 32u));

  // gemm_fp16_slm_a_selected: strictly gated on prompt_read, FP16_XE, beta==0, M>=32, K%64==0, N%16==0
  arcjet::xe::QuantMatrixView w_fp16{};
  w_fp16.dtype = arcjet::ArcjetDType::FP16_XE;
  w_fp16.data = &dummy;
  w_fp16.rows = 256u;
  w_fp16.cols = 2048u;
  ASSERT_TRUE(arcjet::xe::gemm::gemm_fp16_slm_a_selected(true, w_fp16, 32u, 2048u, 0.0f));
  ASSERT_TRUE(!arcjet::xe::gemm::gemm_fp16_slm_a_selected(false, w_fp16, 32u, 2048u, 0.0f));
  ASSERT_TRUE(!arcjet::xe::gemm::gemm_fp16_slm_a_selected(true, w_fp16, 31u, 2048u, 0.0f));
  ASSERT_TRUE(!arcjet::xe::gemm::gemm_fp16_slm_a_selected(true, w_fp16, 32u, 2048u, 1.0f));
  ASSERT_TRUE(!arcjet::xe::gemm::gemm_fp16_slm_a_selected(true, w6_sym, 32u, 2048u, 0.0f));
  arcjet::xe::QuantMatrixView w_fp16_badk = w_fp16;
  w_fp16_badk.cols = 2032u;
  ASSERT_TRUE(!arcjet::xe::gemm::gemm_fp16_slm_a_selected(true, w_fp16_badk, 32u, 2048u, 0.0f));

  const arcjet::xe::QuantMatrixView shared_sym[2] = {w6_sym, w5_sym};
  ASSERT_TRUE(arcjet::xe::gemm::matmul_shared_a_i8_supported(shared_sym, 2u, false, 0u));
  ASSERT_TRUE(!arcjet::xe::gemm::matmul_shared_a_i8_supported(shared_sym, 2u, true, 0u));

  // Mixed tile_k=32 (`W6_XE g32`) + tile_k=64 (`W5_XE g32`) when K % 64 != 0 (e.g. K=96) must
  // reject shared-bus packing mismatch (96 != 128), while K % 64 == 0 (e.g. K=128) succeeds!
  arcjet::xe::QuantMatrixView w6_g32_k96 = w6_sym;
  w6_g32_k96.group_size = 32u;
  w6_g32_k96.cols = 96u;
  arcjet::xe::QuantMatrixView w5_g32_k96 = w5_sym;
  w5_g32_k96.group_size = 32u;
  w5_g32_k96.cols = 96u;
  const arcjet::xe::QuantMatrixView mixed_k96[2] = {w6_g32_k96, w5_g32_k96};
  ASSERT_TRUE(!arcjet::xe::gemm::matmul_shared_a_i8_supported(mixed_k96, 2u, false, 0u));

  arcjet::xe::QuantMatrixView w6_g32_k128 = w6_g32_k96;
  w6_g32_k128.cols = 128u;
  arcjet::xe::QuantMatrixView w5_g32_k128 = w5_g32_k96;
  w5_g32_k128.cols = 128u;
  const arcjet::xe::QuantMatrixView mixed_k128[2] = {w6_g32_k128, w5_g32_k128};
  ASSERT_TRUE(arcjet::xe::gemm::matmul_shared_a_i8_supported(mixed_k128, 2u, false, 0u));
}

// The shared-activation kernel against the exact product of the quantised activations, next to the
// bn128 kernel: full and partial 32-row tiles, more than one 512-column group, both zero-point modes.
ARCJET_TEST(w6_slm_a_matches_exact_product) {
  struct Case {
    uint32_t M, N, K, has_zp;
  };
  for (const Case& c : {Case{32u, 512u, 512u, 1u}, Case{45u, 528u, 1024u, 1u}, Case{33u, 512u, 4096u, 1u},
                        Case{40u, 512u, 512u, 0u}}) {
    const auto w = make_w6_xe_weights(c.N, c.K, 32u, c.has_zp, 77u + c.K);
    std::mt19937 rng(5u + c.M);
    std::normal_distribution<float> nd(0.1f, 0.8f);
    std::vector<float> a(size_t(c.M) * c.K);
    for (auto& v : a) v = nd(rng);
    std::fill_n(a.begin() + std::ptrdiff_t{3} * c.K, c.K, 0.0f);
    std::vector<uint32_t> ai(size_t(c.M) * (c.K / 4u));
    std::vector<float> step(c.M), out(size_t(c.M) * c.N + 16u, 0.0f);
    std::vector<int> sums(size_t(c.M) * (c.K / 32u));
    const uint32_t lsz = (c.K > 2048u) ? 256u : 128u;
    cl_xmx::launch_nd(c.M, 1u, lsz, 8u, [&] {
      prep_a_f32_to_i8_row_sum(a.data(), ai.data(), step.data(), sums.data(), c.M, c.K, c.K);
    });
    cl_xmx::launch_nd((c.M + 31u) / 32u, (c.N + 511u) / 512u, 256u, 8u, [&] {
      slm_a_emu::gemm_w6_i8_slm_a(w.packed.data(), ai.data(), step.data(), sums.data(), out.data(),
                                        c.M, c.N, c.K, c.has_zp, 0.25f);
    });
    const auto* codes = reinterpret_cast<const int8_t*>(ai.data());
    double e = 0.0, s = 0.0;
    for (uint32_t m = 0u; m < c.M; ++m) {
      for (uint32_t n = 0u; n < c.N; ++n) {
        double r = 0.0;
        for (uint32_t k = 0u; k < c.K; ++k) r += double(w.w_deq[size_t(n) * c.K + k]) * codes[size_t(m) * c.K + k];
        r *= step[m];
        e += std::pow(r - out[size_t(m) * c.N + n], 2);
        s += r * r;
        if (m == 3u) ASSERT_EQ(out[size_t(m) * c.N + n], 0.0f);
      }
    }
    std::printf("w6 slm_a M=%u N=%u K=%u zp=%u: rel error %.2e\n", c.M, c.N, c.K, c.has_zp, std::sqrt(e / s));
    ASSERT_TRUE(std::sqrt(e / s) < 1.0e-3);
    for (size_t i = size_t(c.M) * c.N; i < out.size(); ++i) ASSERT_EQ(out[i], 0.0f);
  }
}

// CPU emulation test of 128-GRF `gemm_fp16_xe_slm_a` directly from FP32 activations (full + partial
// 32-row tiles, 1 and 2 256-column groups, non-unit alpha) vs exact FP16-rounded FP32 dot product.
ARCJET_TEST(fp16_slm_a_matches_exact_product) {
  auto to_f16 = [](float x) -> uint16_t { return as_ushort(half(x)); };
  auto to_f32 = [](uint16_t h) -> float { return u16_to_f32(h); };
  struct Case {
    uint32_t M, N, K;
    float alpha;
  };
  for (const Case& c : {Case{32u, 256u, 128u, 1.0f}, Case{45u, 272u, 256u, 0.5f}}) {
    std::mt19937 rng(19u + c.M);
    std::normal_distribution<float> nd(0.0f, 0.6f);
    std::vector<float> a(size_t(c.M) * c.K);
    for (auto& v : a) v = nd(rng);
    std::vector<float> b_f32(size_t(c.N) * c.K);
    for (auto& v : b_f32) v = to_f32(to_f16(nd(rng)));
    // Pack B into FP16_XE VNNI2 layout: [nb][K16][8][8] uint32 (each uint32 = 2 k-adjacent halfs)
    const uint32_t nbs = c.N >> 3, K16 = c.K >> 4;
    std::vector<uint32_t> b_vnni2(size_t(nbs) * K16 * 64u, 0u);
    for (uint32_t nb = 0u; nb < nbs; ++nb) {
      for (uint32_t kb = 0u; kb < K16; ++kb) {
        for (uint32_t u = 0u; u < 8u; ++u) {
          for (uint32_t lane = 0u; lane < 8u; ++lane) {
            const uint32_t n = nb * 8u + lane;
            const uint32_t k0 = kb * 16u + u * 2u;
            const uint16_t h0 = to_f16(b_f32[size_t(n) * c.K + k0]);
            const uint16_t h1 = to_f16(b_f32[size_t(n) * c.K + k0 + 1u]);
            b_vnni2[(size_t(nb) * K16 + kb) * 64u + u * 8u + lane] =
                uint32_t(h0) | (uint32_t(h1) << 16);
          }
        }
      }
    }
    std::vector<float> out(size_t(c.M) * c.N + 16u, 0.0f);
    cl_xmx::launch_nd((c.M + 31u) / 32u, (c.N + 255u) / 256u, 128u, 8u, [&] {
      slm_a_emu::gemm_fp16_xe_slm_a(b_vnni2.data(), a.data(), out.data(), c.M, c.N, c.K, c.alpha);
    });
    double max_err = 0.0;
    for (uint32_t m = 0u; m < c.M; ++m) {
      for (uint32_t n = 0u; n < c.N; ++n) {
        double ref = 0.0;
        for (uint32_t k = 0u; k < c.K; ++k) {
          const float ah = to_f32(to_f16(a[size_t(m) * c.K + k]));
          ref += double(ah) * double(b_f32[size_t(n) * c.K + k]);
        }
        ref *= double(c.alpha);
        max_err = std::max(max_err, std::abs(ref - double(out[size_t(m) * c.N + n])));
      }
    }
    std::printf("fp16 slm_a M=%u N=%u K=%u alpha=%.1f: max_err %.2e\n", c.M, c.N, c.K, c.alpha, max_err);
    ASSERT_TRUE(max_err < 1.0e-4);
    for (size_t i = size_t(c.M) * c.N; i < out.size(); ++i) ASSERT_EQ(out[i], 0.0f);
  }
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
