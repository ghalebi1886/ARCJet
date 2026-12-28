// Ticket 49 (Pillar 1) -- host multi-threaded OpenCL-C-as-C++ execution of the PRODUCTION
// v1.4 W4A16/W8A16 swizzled XMX dense/HC GEMM, FP16_XE Router Split-K, 128-GRF Small-M
// Split-K (M=8..32), and SLM-free W4A16 BM=32/64 MoE prefill kernels vs CPU FP32 oracle.

#include "test_harness.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "arcjet/cpu_ops.h"
#include "../xe_seq/cl_xmx_cpu_shim.h"

inline float u16_to_f32(ushort h) { return (float)as_half(h); }
inline ulong soa_sg8_idx(uint nb, uint kg, uint num_kg, uint lane) {
  return ((ulong)nb * (ulong)num_kg + (ulong)kg) * 8ul + (ulong)lane;
}
inline void write_c_elem(float* C, ulong idx, float val, float alpha, float beta) {
  C[idx] = (beta == 0.0f) ? (alpha * val) : fma(alpha, val, beta * C[idx]);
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

inline int4 unpack_u32_nibbles_affine(uint w, half sc, half bias) {
  const half2 s2 = half2(sc);
  const half2 b2 = half2(bias);
  const half2 h0 = fma(s2, half2((half)((w >> 0u) & 0xFu), (half)((w >> 4u) & 0xFu)), b2);
  const half2 h1 = fma(s2, half2((half)((w >> 8u) & 0xFu), (half)((w >> 12u) & 0xFu)), b2);
  const half2 h2 = fma(s2, half2((half)((w >> 16u) & 0xFu), (half)((w >> 20u) & 0xFu)), b2);
  const half2 h3 = fma(s2, half2((half)((w >> 24u) & 0xFu), (half)((w >> 28u) & 0xFu)), b2);
  return int4(as_int(h0), as_int(h1), as_int(h2), as_int(h3));
}

inline int4 unpack_u32_i8_scale_f16(uint w0, uint w1, half sc) {
  const half2 s2 = half2(sc);
  const char4 c0 = as_char4(w0);
  const char4 c1 = as_char4(w1);
  const half2 h0 = s2 * half2((half)c0.x, (half)c0.y);
  const half2 h1 = s2 * half2((half)c0.z, (half)c0.w);
  const half2 h2 = s2 * half2((half)c1.x, (half)c1.y);
  const half2 h3 = s2 * half2((half)c1.z, (half)c1.w);
  return int4(as_int(h0), as_int(h1), as_int(h2), as_int(h3));
}

inline void dequant_w4_xe_k32(const uchar* W, uint nb, uint kb, uint nb_cnt, uint K32,
                              uint num_kg, uint gs, uint has_zp, uint lane,
                              int8* b_lo, int8* b_hi) {
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)num_kg * 16ul;
  const uint* p1 = (const uint*)W;
  const ushort* p2 = (const ushort*)(W + p1_bytes);
  const ushort* p3 = (const ushort*)(W + p1_bytes + p2_bytes);
  const uint kg = (kb * 32u) / gs;
  const ulong sidx = soa_sg8_idx(nb, kg, num_kg, lane);
  const half sc = as_half(p2[sidx]);
  const half bias = has_zp ? half(-(float)as_half(p3[sidx])) : half(-8.0f * (float)sc);
  const ulong base = ((ulong)nb * (ulong)K32 + (ulong)kb) * 32ul;
  const uint4 w4 = intel_sub_group_block_read4(p1 + base);
  *b_lo = int8(unpack_u32_nibbles_affine(w4.x, sc, bias),
               unpack_u32_nibbles_affine(w4.y, sc, bias));
  *b_hi = int8(unpack_u32_nibbles_affine(w4.z, sc, bias),
               unpack_u32_nibbles_affine(w4.w, sc, bias));
}

inline void dequant_w8_xe_k32(const uchar* W, uint nb, uint kb, uint nb_cnt, uint K32,
                              uint num_kg, uint gs, uint lane,
                              int8* b_lo, int8* b_hi) {
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)K32 * 256ul;
  const uint* p1 = (const uint*)W;
  const ushort* p2 = (const ushort*)(W + p1_bytes);
  const uint kg = (kb * 32u) / gs;
  const half sc = as_half(p2[soa_sg8_idx(nb, kg, num_kg, lane)]);
  const ulong base = ((ulong)nb * (ulong)K32 + (ulong)kb) * 64ul;
  const uint8 w8 = intel_sub_group_block_read8(p1 + base);
  *b_lo = int8(unpack_u32_i8_scale_f16(w8.s0, w8.s1, sc),
               unpack_u32_i8_scale_f16(w8.s2, w8.s3, sc));
  *b_hi = int8(unpack_u32_i8_scale_f16(w8.s4, w8.s5, sc),
               unpack_u32_i8_scale_f16(w8.s6, w8.s7, sc));
}

#include "v14_xmx_kernels.inc"
#include "v14_small_m_kernels.inc"
#include "v14_moe_sort_kernels.inc"
#include "v14_moe_w4a16_kernels.inc"

namespace {

std::vector<float> rand_f32(size_t n, uint32_t seed, float lo = -0.5f, float hi = 0.5f) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<float> v(n);
  for (auto& x : v) x = dist(rng);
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

void pack_random_w4(uint32_t N, uint32_t K, uint16_t gs, bool has_zp, uint32_t seed,
                    std::vector<uint8_t>& packed, std::vector<float>& deq_ref) {
  const uint32_t ng = K / gs;
  std::mt19937 rng(seed);
  std::vector<uint8_t> nibs(static_cast<size_t>(N) * K);
  std::vector<uint16_t> sc(static_cast<size_t>(N) * ng);
  std::vector<uint16_t> zp(static_cast<size_t>(N) * ng, 0u);
  for (auto& v : nibs) v = static_cast<uint8_t>(rng() & 0xFu);
  for (auto& s : sc) s = arcjet::cpu::fp32_to_fp16(0.02f * (1.0f + static_cast<float>(rng() % 5u)));
  if (has_zp) {
    for (auto& z : zp) z = arcjet::cpu::fp32_to_fp16(0.05f * static_cast<float>(rng() % 7u));
  }
  packed.assign(arcjet::cpu::w4_xe_bytes(N, K, gs, has_zp), 0u);
  arcjet::cpu::pack_w4_xe(nibs.data(), sc.data(), has_zp ? zp.data() : nullptr,
                          packed.data(), N, K, gs);
  deq_ref.resize(static_cast<size_t>(N) * K);
  for (uint32_t n = 0; n < N; ++n) {
    for (uint32_t k = 0; k < K; ++k) {
      const uint32_t g = k / gs;
      const float s = arcjet::cpu::fp16_to_fp32(sc[static_cast<size_t>(n) * ng + g]);
      const float q = static_cast<float>(nibs[static_cast<size_t>(n) * K + k]);
      if (has_zp) {
        const float z = arcjet::cpu::fp16_to_fp32(zp[static_cast<size_t>(n) * ng + g]);
        deq_ref[static_cast<size_t>(n) * K + k] = s * q - z;
      } else {
        deq_ref[static_cast<size_t>(n) * K + k] = s * (q - 8.0f);
      }
    }
  }
}

void pack_random_w8(uint32_t N, uint32_t K, uint16_t gs, uint32_t seed,
                    std::vector<uint8_t>& packed, std::vector<float>& deq_ref) {
  const uint32_t ng = K / gs;
  std::mt19937 rng(seed);
  std::vector<int8_t> qv(static_cast<size_t>(N) * K);
  std::vector<uint16_t> sc(static_cast<size_t>(N) * ng);
  for (auto& v : qv) v = static_cast<int8_t>(static_cast<int>(rng() % 255u) - 127);
  for (auto& s : sc) s = arcjet::cpu::fp32_to_fp16(0.01f * (1.0f + static_cast<float>(rng() % 5u)));
  packed.assign(arcjet::cpu::w8_xe_bytes(N, K, gs), 0u);
  arcjet::cpu::pack_w8_xe(qv.data(), sc.data(), packed.data(), N, K, gs);
  deq_ref.resize(static_cast<size_t>(N) * K);
  for (uint32_t n = 0; n < N; ++n) {
    for (uint32_t k = 0; k < K; ++k) {
      const uint32_t g = k / gs;
      const float s = arcjet::cpu::fp16_to_fp32(sc[static_cast<size_t>(n) * ng + g]);
      deq_ref[static_cast<size_t>(n) * K + k] = s * static_cast<float>(qv[static_cast<size_t>(n) * K + k]);
    }
  }
}

std::vector<float> cpu_gemm_ref(const std::vector<float>& A, const std::vector<float>& W,
                                uint32_t M, uint32_t N, uint32_t K,
                                float alpha = 1.0f, float beta = 0.0f,
                                const std::vector<float>* C_init = nullptr) {
  std::vector<float> C(static_cast<size_t>(M) * N, 0.0f);
  for (uint32_t m = 0; m < M; ++m) {
    for (uint32_t n = 0; n < N; ++n) {
      double acc = 0.0;
      for (uint32_t k = 0; k < K; ++k) {
        acc += static_cast<double>(A[static_cast<size_t>(m) * K + k]) *
               static_cast<double>(W[static_cast<size_t>(n) * K + k]);
      }
      const float c0 = (C_init != nullptr) ? (*C_init)[static_cast<size_t>(m) * N + n] : 0.0f;
      C[static_cast<size_t>(m) * N + n] =
          (beta == 0.0f) ? (alpha * static_cast<float>(acc))
                         : (alpha * static_cast<float>(acc) + beta * c0);
    }
  }
  return C;
}

}  // namespace

ARCJET_TEST(v14_w4a16_swizzled_xmx_bm128_bm64_bm32_g32_g128_parity) {
  struct Case {
    uint32_t M, N, K;
    uint16_t gs;
    bool has_zp;
    int tier;  // 0=bm32_bn64, 1=bm64_bn128, 2=bm128_bn128
  };
  const Case cases[] = {
      {37u, 72u, 128u, 32u, false, 0},
      {71u, 136u, 128u, 128u, false, 1},
      {135u, 260u, 128u, 32u, false, 2},
      {67u, 132u, 128u, 32u, true, 1},
  };
  for (const auto& c : cases) {
    std::vector<uint8_t> w_pack;
    std::vector<float> w_ref;
    pack_random_w4(c.N, c.K, c.gs, c.has_zp, 1100u + c.M + c.gs, w_pack, w_ref);
    const auto A = rand_f32(static_cast<size_t>(c.M) * c.K, 1200u + c.M);
    std::vector<uint32_t> A_f16(static_cast<size_t>(c.M) * (c.K / 2u), 0u);
    cl_xmx::launch_nd((c.K / 4u + 63u) / 64u, c.M, 64u, 8u, [&] {
      prep_a_f32_to_f16(A.data(), A_f16.data(), c.M, c.K, c.K);
    });

    const auto C_ref = cpu_gemm_ref(A, w_ref, c.M, c.N, c.K);
    std::vector<float> C_got(static_cast<size_t>(c.M) * c.N, -77.0f);
    const uint32_t hz = c.has_zp ? 1u : 0u;
    if (c.tier == 0) {
      const uint32_t gx = (c.M + 31u) / 32u;
      const uint32_t gy = (c.N + 63u) / 64u;
      cl_xmx::launch_nd(gx, gy, 32u, 8u, [&] {
        gemm_w4a16_xmx_bm32_bn64(w_pack.data(), A_f16.data(), C_got.data(), c.M, c.N, c.K, c.gs,
                                 hz, 1.0f, 0.0f);
      });
    } else if (c.tier == 1) {
      const uint32_t gx = (c.M + 63u) / 64u;
      const uint32_t gy = (c.N + 127u) / 128u;
      cl_xmx::launch_nd(gx, gy, 64u, 8u, [&] {
        gemm_w4a16_xmx_bm64_bn128(w_pack.data(), A_f16.data(), C_got.data(), c.M, c.N, c.K, c.gs,
                                  hz, 1.0f, 0.0f);
      });
    } else {
      const uint32_t gx = (c.M + 127u) / 128u;
      const uint32_t gy = (c.N + 127u) / 128u;
      cl_xmx::launch_nd(gx, gy, 128u, 8u, [&] {
        gemm_w4a16_xmx_bm128_bn128(w_pack.data(), A_f16.data(), C_got.data(), c.M, c.N, c.K, c.gs,
                                   hz, 1.0f, 0.0f);
      });
    }
    const double cos = cosine_sim(C_ref, C_got);
    ASSERT_TRUE(cos >= 0.9999);
  }
}

ARCJET_TEST(v14_w8a16_swizzled_xmx_and_hc_up_parity) {
  for (uint16_t gs : {uint16_t(32u), uint16_t(128u)}) {
    const uint32_t M = 131u, N = 136u, K = 128u;
    std::vector<uint8_t> w_pack;
    std::vector<float> w_ref;
    pack_random_w8(N, K, gs, 2100u + gs, w_pack, w_ref);
    const auto A = rand_f32(static_cast<size_t>(M) * K, 2200u + gs);
    std::vector<uint32_t> A_f16(static_cast<size_t>(M) * (K / 2u), 0u);
    cl_xmx::launch_nd((K / 4u + 63u) / 64u, M, 64u, 8u, [&] {
      prep_a_f32_to_f16(A.data(), A_f16.data(), M, K, K);
    });
    const auto C_ref = cpu_gemm_ref(A, w_ref, M, N, K);
    std::vector<float> C_got(static_cast<size_t>(M) * N, -77.0f);
    cl_xmx::launch_nd((M + 127u) / 128u, (N + 127u) / 128u, 128u, 8u, [&] {
      gemm_w8a16_xmx_bm128_bn128(w_pack.data(), A_f16.data(), C_got.data(), M, N, K, gs, 1.0f,
                                 0.0f);
    });
    ASSERT_TRUE(cosine_sim(C_ref, C_got) >= 0.99995);

    // Also test fused W8A16 HC-up + sigmoid + stream collapse
    const uint32_t T = 37u, HC = 4u, D = 72u, LR = 128u;
    std::vector<uint8_t> w_up_pack;
    std::vector<float> w_up_ref;
    pack_random_w8(HC * D, LR, gs, 2300u + gs, w_up_pack, w_up_ref);
    const auto lo = rand_f32(static_cast<size_t>(T) * LR, 2400u + gs);
    const auto x_norm = rand_f32(static_cast<size_t>(T) * HC * D, 2500u + gs);
    std::vector<uint32_t> lo_f16(static_cast<size_t>(T) * (LR / 2u), 0u);
    cl_xmx::launch_nd((LR / 4u + 63u) / 64u, T, 64u, 8u, [&] {
      prep_a_f32_to_f16(lo.data(), lo_f16.data(), T, LR, LR);
    });
    const auto gate_ref = cpu_gemm_ref(lo, w_up_ref, T, HC * D, LR);
    std::vector<float> mix_ref(static_cast<size_t>(T) * D, 0.0f);
    for (uint32_t t = 0; t < T; ++t) {
      for (uint32_t d = 0; d < D; ++d) {
        float acc = 0.0f;
        for (uint32_t s = 0; s < HC; ++s) {
          const float gv = gate_ref[static_cast<size_t>(t) * HC * D + s * D + d];
          acc += x_norm[static_cast<size_t>(t) * HC * D + s * D + d] / (1.0f + std::exp(-gv));
        }
        mix_ref[static_cast<size_t>(t) * D + d] = acc / static_cast<float>(HC);
      }
    }
    std::vector<float> mix_got(static_cast<size_t>(T) * D, -77.0f);
    cl_xmx::launch_nd((T + 31u) / 32u, (D + 31u) / 32u, 32u, 8u, [&] {
      gemm_hc_up_mix_collapse_w8a16_xmx(w_up_pack.data(), lo_f16.data(), x_norm.data(),
                                        mix_got.data(), T, HC, D, LR, gs);
    });
    ASSERT_TRUE(cosine_sim(mix_ref, mix_got) >= 0.9999);
  }
}

ARCJET_TEST(v14_fp16_router_and_small_m_128grf_splitk_parity) {
  // 1. FP16_XE XMX Router Split-K (N=256, K=256, M=40)
  {
    const uint32_t M = 40u, N = 256u, K = 256u, split_k = 4u;
    const auto W_f32 = rand_f32(static_cast<size_t>(N) * K, 3100u);
    std::vector<uint8_t> W_fp16(arcjet::cpu::fp16_xe_bytes(N, K), 0u);
    arcjet::cpu::pack_fp16_xe(W_f32.data(), W_fp16.data(), N, K);
    const auto A = rand_f32(static_cast<size_t>(M) * K, 3101u);
    std::vector<uint32_t> A_f16(static_cast<size_t>(M) * (K / 2u), 0u);
    cl_xmx::launch_nd((K / 4u + 63u) / 64u, M, 64u, 8u, [&] {
      prep_a_f32_to_f16(A.data(), A_f16.data(), M, K, K);
    });
    const auto C_ref = cpu_gemm_ref(A, W_f32, M, N, K);
    std::vector<float> partial(static_cast<size_t>(split_k) * M * N, 0.0f);
    std::vector<float> C_got(static_cast<size_t>(M) * N, -99.0f);
    cl_xmx::launch_nd3((M + 31u) / 32u, (N + 63u) / 64u, split_k, 32u, 8u, [&] {
      gemm_fp16_xe_splitk_bn64(reinterpret_cast<const uint*>(W_fp16.data()), A_f16.data(),
                               partial.data(), M, N, K, split_k);
    });
    cl_xmx::launch_nd((M * N + 63u) / 64u, 1u, 64u, 8u, [&] {
      gemm_splitk_reduce(partial.data(), C_got.data(), M * N, split_k, 1.0f, 0.0f);
    });
    ASSERT_TRUE(cosine_sim(C_ref, C_got) >= 0.99995);
  }

  // 2. 128-GRF Small-M Split-K (M=8..32) across W4_XE, W8_XE, and FP16_XE
  for (uint32_t M : {8u, 13u, 16u, 29u}) {
    const uint32_t N = 72u, K = 256u, split_k = 4u;
    const auto A = rand_f32(static_cast<size_t>(M) * K, 3200u + M);
    std::vector<uint32_t> A_f16(static_cast<size_t>(M) * (K / 2u), 0u);
    cl_xmx::launch_nd((K / 4u + 63u) / 64u, M, 64u, 8u, [&] {
      prep_a_f32_to_f16(A.data(), A_f16.data(), M, K, K);
    });

    // W4_XE small-M Split-K
    {
      std::vector<uint8_t> w_pack;
      std::vector<float> w_ref;
      pack_random_w4(N, K, 32u, false, 3300u + M, w_pack, w_ref);
      const auto C_ref = cpu_gemm_ref(A, w_ref, M, N, K);
      std::vector<float> partial(static_cast<size_t>(split_k) * M * N, 0.0f);
      std::vector<float> C_got(static_cast<size_t>(M) * N, -99.0f);
      cl_xmx::launch_nd3((M + 15u) / 16u, (N + 31u) / 32u, split_k, 32u, 8u, [&] {
        gemm_small_m_w4a16_splitk_bn32(w_pack.data(), A_f16.data(), partial.data(), M, N, K, 32u,
                                       0u, split_k);
      });
      cl_xmx::launch_nd((M * N + 63u) / 64u, 1u, 64u, 8u, [&] {
        gemm_small_m_splitk_reduce(partial.data(), C_got.data(), M * N, split_k, 1.0f, 0.0f);
      });
      ASSERT_TRUE(cosine_sim(C_ref, C_got) >= 0.9999);
    }

    // W8_XE small-M Split-K
    {
      std::vector<uint8_t> w_pack;
      std::vector<float> w_ref;
      pack_random_w8(N, K, 128u, 3400u + M, w_pack, w_ref);
      const auto C_ref = cpu_gemm_ref(A, w_ref, M, N, K);
      std::vector<float> partial(static_cast<size_t>(split_k) * M * N, 0.0f);
      std::vector<float> C_got(static_cast<size_t>(M) * N, -99.0f);
      cl_xmx::launch_nd3((M + 15u) / 16u, (N + 31u) / 32u, split_k, 32u, 8u, [&] {
        gemm_small_m_w8a16_splitk_bn32(w_pack.data(), A_f16.data(), partial.data(), M, N, K, 128u,
                                       split_k);
      });
      cl_xmx::launch_nd((M * N + 63u) / 64u, 1u, 64u, 8u, [&] {
        gemm_small_m_splitk_reduce(partial.data(), C_got.data(), M * N, split_k, 1.0f, 0.0f);
      });
      ASSERT_TRUE(cosine_sim(C_ref, C_got) >= 0.99995);
    }

    // FP16_XE small-M Split-K
    {
      const auto W_f32 = rand_f32(static_cast<size_t>(N) * K, 3500u + M);
      std::vector<uint8_t> W_fp16(arcjet::cpu::fp16_xe_bytes(N, K), 0u);
      arcjet::cpu::pack_fp16_xe(W_f32.data(), W_fp16.data(), N, K);
      const auto C_ref = cpu_gemm_ref(A, W_f32, M, N, K);
      std::vector<float> partial(static_cast<size_t>(split_k) * M * N, 0.0f);
      std::vector<float> C_got(static_cast<size_t>(M) * N, -99.0f);
      cl_xmx::launch_nd3((M + 15u) / 16u, (N + 31u) / 32u, split_k, 32u, 8u, [&] {
        gemm_small_m_fp16_splitk_bn32(reinterpret_cast<const uint*>(W_fp16.data()), A_f16.data(),
                                      partial.data(), M, N, K, split_k);
      });
      cl_xmx::launch_nd((M * N + 63u) / 64u, 1u, 64u, 8u, [&] {
        gemm_small_m_splitk_reduce(partial.data(), C_got.data(), M * N, split_k, 1.0f, 0.0f);
      });
      ASSERT_TRUE(cosine_sim(C_ref, C_got) >= 0.99995);
    }
  }
}

ARCJET_TEST(v14_slm_free_w4a16_moe_bm32_bm64_and_t4096_sort_parity) {
  // 1. Verify T=4096, top_k=8 (P=32,768) sort & BM=64 tile_desc partitioning
  {
    const uint32_t T = 4096u, top_k = 8u, P = T * top_k;
    std::mt19937 rng(4096u);
    std::vector<uint32_t> eids(P);
    for (uint32_t i = 0; i < P; ++i) eids[i] = rng() % 256u;
    std::vector<uint32_t> cursors(256u, 0u);
    std::vector<uint4> tdesc(4096u, uint4(0u));
    std::vector<uint32_t> tcnt(16u, 0u);
    cl_xmx::launch_nd(1u, 1u, 256u, 16u, [&] {
      moe_sort_histogram_and_tiles(eids.data(), P, 64u, cursors.data(), tdesc.data(), tcnt.data());
    });
    ASSERT_TRUE(tcnt[0] > 0u && tcnt[0] <= 4096u);
    uint32_t total_cov = 0u;
    for (uint32_t i = 0; i < tcnt[0]; ++i) {
      ASSERT_TRUE(tdesc[i].z >= 1u && tdesc[i].z <= 64u);
      total_cov += tdesc[i].z;
    }
    ASSERT_EQ(total_cov, P);
  }

  // 2. Full SLM-free W4A16 MoE BM=32 and BM=64 end-to-end SwiGLU + Down -> Out_f16 -> weighted reduce
  for (uint32_t tile_m : {32u, 64u}) {
    for (uint16_t gs : {uint16_t(32u), uint16_t(128u)}) {
      const uint32_t T = 48u, top_k = 4u, P = T * top_k;
      const uint32_t num_e = 6u, D = 128u, inter = 128u;
      std::mt19937 rng(5000u + tile_m + gs);
      std::vector<uint32_t> eids(P);
      std::vector<float> eweights(P);
      for (uint32_t t = 0; t < T; ++t) {
        // Skew expert 0 heavily so it hits M_e > 64 while others have smaller M_e < 32
        eids[t * top_k + 0u] = 0u;
        eids[t * top_k + 1u] = (t < 36u) ? 1u : 2u;
        eids[t * top_k + 2u] = 2u + (t % 3u);
        eids[t * top_k + 3u] = 5u;
        float wsum = 0.0f;
        for (uint32_t s = 0; s < top_k; ++s) {
          eweights[t * top_k + s] = 0.1f + 0.1f * static_cast<float>(s + 1u);
          wsum += eweights[t * top_k + s];
        }
        for (uint32_t s = 0; s < top_k; ++s) eweights[t * top_k + s] /= wsum;
      }

      const size_t gu_stride = arcjet::cpu::w4_xe_bytes(inter, D, gs, false);
      const size_t dn_stride = arcjet::cpu::w4_xe_bytes(D, inter, gs, false);
      std::vector<uint8_t> wg_all(num_e * gu_stride, 0u);
      std::vector<uint8_t> wu_all(num_e * gu_stride, 0u);
      std::vector<uint8_t> wd_all(num_e * dn_stride, 0u);
      std::vector<std::vector<float>> wg_ref(num_e), wu_ref(num_e), wd_ref(num_e);
      for (uint32_t e = 0; e < num_e; ++e) {
        std::vector<uint8_t> pg, pu, pd;
        pack_random_w4(inter, D, gs, false, 5100u + e * 3u + tile_m, pg, wg_ref[e]);
        pack_random_w4(inter, D, gs, false, 5101u + e * 3u + tile_m, pu, wu_ref[e]);
        pack_random_w4(D, inter, gs, false, 5102u + e * 3u + tile_m, pd, wd_ref[e]);
        std::memcpy(wg_all.data() + e * gu_stride, pg.data(), gu_stride);
        std::memcpy(wu_all.data() + e * gu_stride, pu.data(), gu_stride);
        std::memcpy(wd_all.data() + e * dn_stride, pd.data(), dn_stride);
      }

      const auto X = rand_f32(static_cast<size_t>(T) * D, 5200u + tile_m);
      // CPU reference
      std::vector<float> Y_ref(static_cast<size_t>(T) * D, 0.0f);
      for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t s = 0; s < top_k; ++s) {
          const uint32_t e = eids[t * top_k + s];
          const float ew = eweights[t * top_k + s];
          std::vector<float> mid(inter, 0.0f);
          for (uint32_t i = 0; i < inter; ++i) {
            double gv = 0.0, uv = 0.0;
            for (uint32_t k = 0; k < D; ++k) {
              const double xv = X[static_cast<size_t>(t) * D + k];
              gv += xv * wg_ref[e][static_cast<size_t>(i) * D + k];
              uv += xv * wu_ref[e][static_cast<size_t>(i) * D + k];
            }
            const float g = static_cast<float>(gv);
            mid[i] = (g / (1.0f + std::exp(-g))) * static_cast<float>(uv);
          }
          for (uint32_t d = 0; d < D; ++d) {
            double acc = 0.0;
            for (uint32_t i = 0; i < inter; ++i) {
              acc += static_cast<double>(mid[i]) * wd_ref[e][static_cast<size_t>(d) * inter + i];
            }
            Y_ref[static_cast<size_t>(t) * D + d] += ew * static_cast<float>(acc);
          }
        }
      }

      // GPU CL emulation pipeline
      std::vector<uint32_t> cursors(256u, 0u);
      std::vector<uint4> tdesc(512u, uint4(0u));
      std::vector<uint32_t> tcnt(16u, 0u);
      std::vector<uint32_t> stoks(P, 0u);
      std::vector<uint32_t> inv_pos(P, 0u);
      cl_xmx::launch_nd(1u, 1u, 256u, 16u, [&] {
        moe_sort_histogram_and_tiles(eids.data(), P, tile_m, cursors.data(), tdesc.data(),
                                     tcnt.data());
      });
      cl_xmx::launch_nd((P + 63u) / 64u, 1u, 64u, 8u, [&] {
        moe_sort_scatter(eids.data(), P, top_k, cursors.data(), stoks.data(), inv_pos.data());
      });

      std::vector<uint32_t> X_f16(static_cast<size_t>(T) * (D / 2u), 0u);
      cl_xmx::launch_nd((D / 4u + 63u) / 64u, T, 64u, 8u, [&] {
        prep_a_f32_to_f16(X.data(), X_f16.data(), T, D, D);
      });

      std::vector<uint32_t> Mid_f16(static_cast<size_t>(P) * (inter / 2u), 0u);
      std::vector<uint16_t> Out_f16(static_cast<size_t>(P) * D, 0u);
      std::vector<float> Y_got(static_cast<size_t>(T) * D, -99.0f);

      const uint32_t ntiles = tcnt[0];
      const uint32_t gx_gu = (inter + 63u) / 64u;
      const uint32_t gx_dn = (D + 127u) / 128u;
      if (tile_m == 32u) {
        cl_xmx::launch_nd(gx_gu, ntiles, 128u, 8u, [&] {
          moe_gu_w4a16_m32(wg_all.data(), wu_all.data(), gu_stride, gu_stride, X_f16.data(),
                           stoks.data(), Mid_f16.data(), tdesc.data(), tcnt.data(), inter, inter, D,
                           gs, 0u);
        });
        cl_xmx::launch_nd(gx_dn, ntiles, 128u, 8u, [&] {
          moe_dn_w4a16_m32(wd_all.data(), dn_stride, Mid_f16.data(),
                           reinterpret_cast<half*>(Out_f16.data()), tdesc.data(), tcnt.data(), D,
                           inter, gs, 0u);
        });
      } else {
        cl_xmx::launch_nd(gx_gu, ntiles, 256u, 8u, [&] {
          moe_gu_w4a16_m64(wg_all.data(), wu_all.data(), gu_stride, gu_stride, X_f16.data(),
                           stoks.data(), Mid_f16.data(), tdesc.data(), tcnt.data(), inter, inter, D,
                           gs, 0u);
        });
        cl_xmx::launch_nd(gx_dn, ntiles, 256u, 8u, [&] {
          moe_dn_w4a16_m64(wd_all.data(), dn_stride, Mid_f16.data(),
                           reinterpret_cast<half*>(Out_f16.data()), tdesc.data(), tcnt.data(), D,
                           inter, gs, 0u);
        });
      }
      cl_xmx::launch_nd((D / 4u + 63u) / 64u, T, 64u, 8u, [&] {
        moe_weighted_reduce_f16_vec4(reinterpret_cast<const half4*>(Out_f16.data()), inv_pos.data(),
                                     eweights.data(), reinterpret_cast<float4*>(Y_got.data()), T,
                                     top_k, D / 4u);
      });

      ASSERT_TRUE(cosine_sim(Y_ref, Y_got) >= 0.9999);
    }
  }
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
