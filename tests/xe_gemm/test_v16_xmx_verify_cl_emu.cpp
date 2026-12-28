// ARCJet v1.6 Ticket 06 — Host contract & multi-threaded OpenCL-C-as-C++ XMX emulation tests
// for wide M = 5..16 SG=8 XMX dpas verification kernels (dense & single-pass expert-union MoE).

#include "test_harness.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "arcjet/cpu_ops.h"
#include "xe_mtp_dispatch.h"
#include "../xe_seq/cl_xmx_cpu_shim.h"

inline float u16_to_f32(ushort h) { return (float)as_half(h); }
inline ulong soa_sg8_idx(uint nb, uint kg, uint num_kg, uint lane) {
  return ((ulong)nb * (ulong)num_kg + (ulong)kg) * 8ul + (ulong)lane;
}
inline float mtp_silu(float x) { return x / (1.0f + exp(-x)); }

inline int4 mtp_xmx_unpack_w4_affine(uint w, half sc, half bias) {
  const half2 s2 = half2(sc);
  const half2 b2 = half2(bias);
  const half2 h0 = fma(s2, half2((half)((w >> 0u) & 0xFu), (half)((w >> 4u) & 0xFu)), b2);
  const half2 h1 = fma(s2, half2((half)((w >> 8u) & 0xFu), (half)((w >> 12u) & 0xFu)), b2);
  const half2 h2 = fma(s2, half2((half)((w >> 16u) & 0xFu), (half)((w >> 20u) & 0xFu)), b2);
  const half2 h3 = fma(s2, half2((half)((w >> 24u) & 0xFu), (half)((w >> 28u) & 0xFu)), b2);
  return int4(as_int(h0), as_int(h1), as_int(h2), as_int(h3));
}

inline int4 mtp_xmx_unpack_w8_scale(uint w0, uint w1, half sc) {
  const half2 s2 = half2(sc);
  const char4 c0 = as_char4(w0);
  const char4 c1 = as_char4(w1);
  const half2 h0 = s2 * half2((half)c0.x, (half)c0.y);
  const half2 h1 = s2 * half2((half)c0.z, (half)c0.w);
  const half2 h2 = s2 * half2((half)c1.x, (half)c1.y);
  const half2 h3 = s2 * half2((half)c1.z, (half)c1.w);
  return int4(as_int(h0), as_int(h1), as_int(h2), as_int(h3));
}

inline void mtp_xmx_stage_f32_row_to_f16(const float* A,
                                         ulong row_off,
                                         uint K,
                                         uint kb,
                                         uint lane,
                                         uint* dst_lo,
                                         uint* dst_hi) {
  const uint k0 = (kb << 5) + (lane << 2);
  float4 v;
  if (k0 + 3u < K) {
    v = vload4(0, A + row_off + k0);
  } else {
    v = float4((k0 + 0u < K) ? A[row_off + k0 + 0u] : 0.0f,
               (k0 + 1u < K) ? A[row_off + k0 + 1u] : 0.0f,
               (k0 + 2u < K) ? A[row_off + k0 + 2u] : 0.0f,
               (k0 + 3u < K) ? A[row_off + k0 + 3u] : 0.0f);
  }
  const uint u0 = as_uint(half2((half)v.x, (half)v.y));
  const uint u1 = as_uint(half2((half)v.z, (half)v.w));
  const uint col2 = (lane & 3u) << 1;
  if (lane < 4u) {
    dst_lo[col2 + 0u] = u0;
    dst_lo[col2 + 1u] = u1;
  } else {
    dst_hi[col2 + 0u] = u0;
    dst_hi[col2 + 1u] = u1;
  }
}

#define OPT_LOAD_U32(p) (*(p))
#define OPT_LOAD_F32(p) (*(p))

#include "v16_mtp_xmx_dense_kernels.inc"
#include "v16_mtp_xmx_moe_kernels.inc"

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

double max_abs_err(const std::vector<float>& a, const std::vector<float>& b) {
  double mx = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    mx = std::max(mx, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
  }
  return mx;
}

void pack_random_w4(uint32_t N, uint32_t K, uint16_t gs, bool has_zp, uint32_t seed,
                    std::vector<uint8_t>& packed, std::vector<float>& deq_ref) {
  const uint32_t k_pad = ((K + gs - 1u) / gs) * gs;
  const uint32_t ng = k_pad / gs;
  std::mt19937 rng(seed);
  std::vector<uint8_t> nibs(static_cast<size_t>(N) * K);
  std::vector<uint16_t> sc(static_cast<size_t>(N) * ng);
  std::vector<uint16_t> zp(static_cast<size_t>(N) * ng, 0u);
  for (auto& v : nibs) v = static_cast<uint8_t>(rng() & 0xFu);
  for (auto& s : sc) s = arcjet::cpu::fp32_to_fp16(0.004f * (1.0f + static_cast<float>(rng() % 5u)));
  if (has_zp) {
    for (auto& z : zp) z = arcjet::cpu::fp32_to_fp16(0.01f * static_cast<float>(rng() % 7u));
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
      deq_ref[static_cast<size_t>(n) * K + k] =
          has_zp ? (s * q - arcjet::cpu::fp16_to_fp32(zp[static_cast<size_t>(n) * ng + g]))
                 : (s * (q - 8.0f));
    }
  }
}

void pack_random_w8(uint32_t N, uint32_t K, uint16_t gs, uint32_t seed,
                    std::vector<uint8_t>& packed, std::vector<float>& deq_ref) {
  const uint32_t k_pad = ((K + gs - 1u) / gs) * gs;
  const uint32_t ng = k_pad / gs;
  std::mt19937 rng(seed);
  std::vector<int8_t> qv(static_cast<size_t>(N) * K);
  std::vector<uint16_t> sc(static_cast<size_t>(N) * ng);
  for (auto& v : qv) v = static_cast<int8_t>(static_cast<int>(rng() % 255u) - 127);
  for (auto& s : sc) s = arcjet::cpu::fp32_to_fp16(0.0003f * (1.0f + static_cast<float>(rng() % 5u)));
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

uint32_t gs_to_shift(uint16_t gs) {
  return (gs == 128u) ? 2u : 0u;
}

}  // namespace

ARCJET_TEST(v16_xmx_verify_dense_host_contract) {
  ::unsetenv("ARCJET_MTP_XMX_VERIFY");
  ASSERT_TRUE(!arcjet::xe::mtp::xmx_verify_enabled());
  ::setenv("ARCJET_MTP_XMX_VERIFY", "1", 1);
  ASSERT_TRUE(arcjet::xe::mtp::xmx_verify_enabled());
  ::setenv("ARCJET_MTP_XMX_VERIFY", "0", 1);
  ASSERT_TRUE(!arcjet::xe::mtp::xmx_verify_enabled());
  ::unsetenv("ARCJET_MTP_XMX_VERIFY");

  uint8_t dummy = 0u;
  arcjet::xe::QuantMatrixView w4_g32{&dummy, arcjet::ArcjetDType::W4_XE, 512u, 2048u, 32u, false, 0u};
  arcjet::xe::QuantMatrixView w4_g128_zp{&dummy, arcjet::ArcjetDType::W4_XE, 260u, 1024u, 128u, true, 0u};
  arcjet::xe::QuantMatrixView w8_g128{&dummy, arcjet::ArcjetDType::W8_XE, 2048u, 512u, 128u, false, 0u};
  arcjet::xe::QuantMatrixView fp32{&dummy, arcjet::ArcjetDType::FP32, 256u, 2048u, 0u, false, 0u};

  ASSERT_TRUE(!arcjet::xe::mtp::xmx_verify_matmul_supported(w4_g32, 4u));
  ASSERT_TRUE(arcjet::xe::mtp::xmx_verify_matmul_supported(w4_g32, 5u));
  ASSERT_TRUE(arcjet::xe::mtp::xmx_verify_matmul_supported(w4_g32, 8u));
  ASSERT_TRUE(arcjet::xe::mtp::xmx_verify_matmul_supported(w4_g32, 16u));
  ASSERT_TRUE(!arcjet::xe::mtp::xmx_verify_matmul_supported(w4_g32, 17u));
  ASSERT_TRUE(arcjet::xe::mtp::xmx_verify_matmul_supported(w4_g128_zp, 7u));
  ASSERT_TRUE(arcjet::xe::mtp::xmx_verify_matmul_supported(w8_g128, 6u));
  ASSERT_TRUE(!arcjet::xe::mtp::xmx_verify_matmul_supported(fp32, 8u));

  const auto g_m8 = arcjet::xe::mtp::xmx_verify_matmul_geometry(w4_g32, 8u);
  ASSERT_EQ(g_m8.local_x, 64u);
  ASSERT_EQ(g_m8.k_par * g_m8.nb_per_wg, 8u);
  ASSERT_TRUE(!g_m8.two_tile);

  const auto g_m12 = arcjet::xe::mtp::xmx_verify_matmul_geometry(w4_g32, 12u);
  ASSERT_EQ(g_m12.local_x, 64u);
  ASSERT_EQ(g_m12.k_par * g_m12.nb_per_wg, 8u);
  ASSERT_TRUE(g_m12.two_tile);
}

ARCJET_TEST(v16_xmx_verify_dense_w4_m5_to_m16_parity) {
  struct Case {
    uint32_t M, N, K;
    uint16_t gs;
    bool has_zp;
  };
  const Case cases[] = {
      {5u, 72u, 256u, 32u, false},
      {6u, 136u, 512u, 32u, false},
      {7u, 100u, 256u, 128u, false},
      {8u, 132u, 256u, 128u, true},   // AutoRound W4_XE(g128) asymmetric zp + tail N!
      {8u, 64u, 200u, 32u, true},     // Non-multiple-of-32 K tail + k_par=2/4
      {9u, 96u, 256u, 32u, false},    // Two-tile M=9..16 single-pass
      {13u, 132u, 256u, 128u, true},  // Two-tile asymmetric g128 + tail N
      {16u, 72u, 512u, 32u, false},   // Full two-tile M=16
  };
  for (const auto& c : cases) {
    std::vector<uint8_t> w_pack;
    std::vector<float> w_ref;
    pack_random_w4(c.N, c.K, c.gs, c.has_zp, 6100u + c.M * 31u + c.N + c.gs, w_pack, w_ref);
    const auto A = rand_f32(static_cast<size_t>(c.M) * c.K, 6200u + c.M * 17u + c.K);
    const auto C_ref = cpu_gemm_ref(A, w_ref, c.M, c.N, c.K);

    arcjet::xe::QuantMatrixView W{w_pack.data(), arcjet::ArcjetDType::W4_XE, c.N, c.K, c.gs,
                                  c.has_zp, 0u};
    const auto geo = arcjet::xe::mtp::xmx_verify_matmul_geometry(W, c.M);
    std::vector<float> C_got(static_cast<size_t>(c.M) * c.N, -99.0f);
    const uint32_t gsh = gs_to_shift(c.gs);
    const uint32_t hz = c.has_zp ? 1u : 0u;
    if (!geo.two_tile) {
      cl_xmx::launch_nd(geo.groups_x, 1u, geo.local_x, 8u, [&] {
        mtp_xmx_verify_matmul_w4_xe_m8(w_pack.data(), A.data(), C_got.data(), c.M, c.N, c.K, gsh,
                                       hz, geo.k_par);
      });
    } else {
      cl_xmx::launch_nd(geo.groups_x, 1u, geo.local_x, 8u, [&] {
        mtp_xmx_verify_matmul_w4_xe_m16(w_pack.data(), A.data(), C_got.data(), c.M, c.N, c.K, gsh,
                                        hz, geo.k_par);
      });
    }
    const double cos = cosine_sim(C_ref, C_got);
    const double merr = max_abs_err(C_ref, C_got);
    double mref = 0.0;
    for (float v : C_ref) mref = std::max(mref, std::fabs(static_cast<double>(v)));
    std::printf("  [w4] M=%u N=%u K=%u gs=%u zp=%u k_par=%u cos=%.7f merr=%.6g mref=%.4g\n",
                c.M, c.N, c.K, c.gs, hz, geo.k_par, cos, merr, mref);
    ASSERT_TRUE(cos >= 0.9999);
    ASSERT_TRUE(merr <= 1e-3);
  }
}

ARCJET_TEST(v16_xmx_verify_dense_w8_m5_to_m16_parity) {
  struct Case {
    uint32_t M, N, K;
    uint16_t gs;
  };
  const Case cases[] = {
      {5u, 72u, 256u, 32u},
      {6u, 100u, 256u, 128u},
      {8u, 132u, 512u, 128u},
      {8u, 64u, 196u, 32u},
      {11u, 100u, 256u, 128u},
      {16u, 72u, 256u, 32u},
  };
  for (const auto& c : cases) {
    std::vector<uint8_t> w_pack;
    std::vector<float> w_ref;
    pack_random_w8(c.N, c.K, c.gs, 6300u + c.M * 29u + c.N + c.gs, w_pack, w_ref);
    const auto A = rand_f32(static_cast<size_t>(c.M) * c.K, 6400u + c.M * 19u + c.K);
    const auto C_ref = cpu_gemm_ref(A, w_ref, c.M, c.N, c.K);

    arcjet::xe::QuantMatrixView W{w_pack.data(), arcjet::ArcjetDType::W8_XE, c.N, c.K, c.gs,
                                  false, 0u};
    const auto geo = arcjet::xe::mtp::xmx_verify_matmul_geometry(W, c.M);
    std::vector<float> C_got(static_cast<size_t>(c.M) * c.N, -99.0f);
    const uint32_t gsh = gs_to_shift(c.gs);
    if (!geo.two_tile) {
      cl_xmx::launch_nd(geo.groups_x, 1u, geo.local_x, 8u, [&] {
        mtp_xmx_verify_matmul_w8_xe_m8(w_pack.data(), A.data(), C_got.data(), c.M, c.N, c.K, gsh,
                                       geo.k_par);
      });
    } else {
      cl_xmx::launch_nd(geo.groups_x, 1u, geo.local_x, 8u, [&] {
        mtp_xmx_verify_matmul_w8_xe_m16(w_pack.data(), A.data(), C_got.data(), c.M, c.N, c.K, gsh,
                                        geo.k_par);
      });
    }
    const double cos = cosine_sim(C_ref, C_got);
    const double merr = max_abs_err(C_ref, C_got);
    double mref = 0.0;
    for (float v : C_ref) mref = std::max(mref, std::fabs(static_cast<double>(v)));
    std::printf("  [w8] M=%u N=%u K=%u gs=%u k_par=%u cos=%.7f merr=%.6g mref=%.4g\n",
                c.M, c.N, c.K, c.gs, geo.k_par, cos, merr, mref);
    ASSERT_TRUE(cos >= 0.9999);
    ASSERT_TRUE(merr <= 1e-3);
  }
}

ARCJET_TEST(v16_xmx_verify_moe_host_contract) {
  uint8_t dummy = 0u;
  arcjet::xe::QuantMatrixView w4_g32{&dummy, arcjet::ArcjetDType::W4_XE, 128u, 256u, 32u, false, 16384u};
  arcjet::xe::QuantMatrixView w4_g128_zp{&dummy, arcjet::ArcjetDType::W4_XE, 128u, 256u, 128u, true, 16384u};
  arcjet::xe::QuantMatrixView w4_dn{&dummy, arcjet::ArcjetDType::W4_XE, 256u, 128u, 128u, true, 16384u};
  arcjet::xe::QuantMatrixView w8_dn{&dummy, arcjet::ArcjetDType::W8_XE, 256u, 128u, 128u, false, 32768u};
  arcjet::xe::QuantMatrixView fp32_w{&dummy, arcjet::ArcjetDType::FP32, 128u, 256u, 0u, false, 131072u};

  ASSERT_TRUE(!arcjet::xe::mtp::xmx_verify_moe_supported(w4_g32, w4_g32, w4_dn, 4u));
  ASSERT_TRUE(arcjet::xe::mtp::xmx_verify_moe_supported(w4_g32, w4_g32, w4_dn, 5u));
  ASSERT_TRUE(arcjet::xe::mtp::xmx_verify_moe_supported(w4_g128_zp, w4_g128_zp, w4_dn, 8u));
  ASSERT_TRUE(arcjet::xe::mtp::xmx_verify_moe_supported(w4_g128_zp, w4_g128_zp, w8_dn, 8u));
  ASSERT_TRUE(arcjet::xe::mtp::xmx_verify_moe_supported(w4_g32, w4_g32, w8_dn, 16u));
  ASSERT_TRUE(!arcjet::xe::mtp::xmx_verify_moe_supported(w4_g32, w4_g32, w8_dn, 17u));
  ASSERT_TRUE(!arcjet::xe::mtp::xmx_verify_moe_supported(w4_g32, w4_g128_zp, w4_dn, 8u));
  ASSERT_TRUE(!arcjet::xe::mtp::xmx_verify_moe_supported(fp32_w, fp32_w, w4_dn, 8u));
}

ARCJET_TEST(v16_xmx_verify_moe_expert_union_1_to_64_experts_parity) {
  struct Case {
    uint32_t M, top_k, num_experts, D, inter;
    arcjet::ArcjetDType gu_dt, dn_dt;
    uint16_t gu_gs, dn_gs;
    bool gu_zp, dn_zp;
    int topo;  // 0=all_same_1_expert, 1=all_disjoint_64, 2=mixed_overlap
  };
  const Case cases[] = {
      {8u, 1u, 16u, 128u, 64u, arcjet::ArcjetDType::W4_XE, arcjet::ArcjetDType::W4_XE, 32u, 32u, false, false, 0},
      {5u, 4u, 32u, 128u, 64u, arcjet::ArcjetDType::W4_XE, arcjet::ArcjetDType::W4_XE, 32u, 32u, false, false, 2},
      {8u, 8u, 64u, 128u, 64u, arcjet::ArcjetDType::W4_XE, arcjet::ArcjetDType::W4_XE, 128u, 128u, false, false, 1},
      {7u, 4u, 32u, 128u, 128u, arcjet::ArcjetDType::W4_XE, arcjet::ArcjetDType::W4_XE, 128u, 128u, true, true, 2},
      {6u, 4u, 32u, 128u, 64u, arcjet::ArcjetDType::W8_XE, arcjet::ArcjetDType::W4_XE, 128u, 32u, false, true, 2},
      {8u, 2u, 16u, 128u, 128u, arcjet::ArcjetDType::W4_XE, arcjet::ArcjetDType::W8_XE, 32u, 128u, false, false, 2},
      {12u, 2u, 8u, 128u, 64u, arcjet::ArcjetDType::W4_XE, arcjet::ArcjetDType::W4_XE, 32u, 32u, true, false, 0},
  };

  for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
    const auto& c = cases[ci];
    const uint32_t max_pairs = c.M * c.top_k;
    const size_t g_stride = (c.gu_dt == arcjet::ArcjetDType::W4_XE)
                                ? arcjet::cpu::w4_xe_bytes(c.inter, c.D, c.gu_gs, c.gu_zp)
                                : arcjet::cpu::w8_xe_bytes(c.inter, c.D, c.gu_gs);
    const size_t d_stride = (c.dn_dt == arcjet::ArcjetDType::W4_XE)
                                ? arcjet::cpu::w4_xe_bytes(c.D, c.inter, c.dn_gs, c.dn_zp)
                                : arcjet::cpu::w8_xe_bytes(c.D, c.inter, c.dn_gs);

    std::vector<uint8_t> wg_all(c.num_experts * g_stride, 0u);
    std::vector<uint8_t> wu_all(c.num_experts * g_stride, 0u);
    std::vector<uint8_t> wd_all(c.num_experts * d_stride, 0u);
    std::vector<std::vector<float>> wg_ref(c.num_experts), wu_ref(c.num_experts), wd_ref(c.num_experts);

    for (uint32_t e = 0; e < c.num_experts; ++e) {
      std::vector<uint8_t> pg, pu, pd;
      if (c.gu_dt == arcjet::ArcjetDType::W4_XE) {
        pack_random_w4(c.inter, c.D, c.gu_gs, c.gu_zp, 7000u + static_cast<uint32_t>(ci) * 300u + e * 3u, pg, wg_ref[e]);
        pack_random_w4(c.inter, c.D, c.gu_gs, c.gu_zp, 7001u + static_cast<uint32_t>(ci) * 300u + e * 3u, pu, wu_ref[e]);
      } else {
        pack_random_w8(c.inter, c.D, c.gu_gs, 7000u + static_cast<uint32_t>(ci) * 300u + e * 3u, pg, wg_ref[e]);
        pack_random_w8(c.inter, c.D, c.gu_gs, 7001u + static_cast<uint32_t>(ci) * 300u + e * 3u, pu, wu_ref[e]);
      }
      if (c.dn_dt == arcjet::ArcjetDType::W4_XE) {
        pack_random_w4(c.D, c.inter, c.dn_gs, c.dn_zp, 7002u + static_cast<uint32_t>(ci) * 300u + e * 3u, pd, wd_ref[e]);
      } else {
        pack_random_w8(c.D, c.inter, c.dn_gs, 7002u + static_cast<uint32_t>(ci) * 300u + e * 3u, pd, wd_ref[e]);
      }
      std::memcpy(wg_all.data() + e * g_stride, pg.data(), g_stride);
      std::memcpy(wu_all.data() + e * g_stride, pu.data(), g_stride);
      std::memcpy(wd_all.data() + e * d_stride, pd.data(), d_stride);
    }

    const auto X = rand_f32(static_cast<size_t>(c.M) * c.D, 8100u + static_cast<uint32_t>(ci));
    std::vector<uint32_t> eids(max_pairs, 0u);
    std::vector<float> ewts(max_pairs, 0.0f);
    std::mt19937 rng(8200u + static_cast<uint32_t>(ci));
    for (uint32_t t = 0; t < c.M; ++t) {
      float sum_w = 0.0f;
      for (uint32_t s = 0; s < c.top_k; ++s) {
        uint32_t eid = 0u;
        if (c.topo == 0) {
          eid = s % c.num_experts;  // every token hits the EXACT same expert(s) -> full overlap!
        } else if (c.topo == 1) {
          eid = (t * c.top_k + s) % c.num_experts;  // 64 unique experts!
        } else {
          // Mix of hot experts (0, 1) and unique per-token experts
          eid = (s == 0u) ? (t & 1u) : ((t * 5u + s * 7u + 2u) % c.num_experts);
          // Ensure distinct per token
          bool dup = true;
          while (dup) {
            dup = false;
            for (uint32_t ps = 0; ps < s; ++ps) {
              if (eids[t * c.top_k + ps] == eid) {
                eid = (eid + 1u) % c.num_experts;
                dup = true;
                break;
              }
            }
          }
        }
        eids[t * c.top_k + s] = eid;
        const float w = 0.2f + static_cast<float>((rng() % 100u)) * 0.01f;
        ewts[t * c.top_k + s] = w;
        sum_w += w;
      }
      for (uint32_t s = 0; s < c.top_k; ++s) ewts[t * c.top_k + s] /= sum_w;
    }

    // Exact CPU FP32 reference
    std::vector<float> Y_ref(static_cast<size_t>(c.M) * c.D, 0.0f);
    for (uint32_t t = 0; t < c.M; ++t) {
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
          const double g_f = gv;
          mid[i] = static_cast<float>((g_f / (1.0 + std::exp(-g_f))) * uv);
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

    // Stage 1: mtp_expert_union_build_kernel
    std::vector<uint32_t> uniq_eids(max_pairs, 0u), uniq_offs(max_pairs, 0u),
        uniq_cnts(max_pairs, 0u), sorted_toks(max_pairs, 0u), inv_pos(max_pairs, 0xFFFFFFFFu),
        num_unique(1u, 0u);
    cl_xmx::launch_nd(1u, 1u, 256u, 8u, [&] {
      mtp_expert_union_build_kernel(eids.data(), c.M, c.top_k, c.num_experts, uniq_eids.data(),
                                    uniq_offs.data(), uniq_cnts.data(), sorted_toks.data(),
                                    inv_pos.data(), num_unique.data());
    });
    if (c.topo == 0) ASSERT_EQ(num_unique[0], c.top_k);
    if (c.topo == 1) ASSERT_EQ(num_unique[0], max_pairs);

    // Stage 2: mtp_eu_gate_up_swiglu_*_xmx
    std::vector<float> mid_buf(static_cast<size_t>(max_pairs) * c.inter, -55.0f);
    {
      const uint32_t nb_cnt = (c.inter + 7u) >> 3;
      const uint32_t k_par = ((c.D >> 5) >= 4u) ? 2u : 1u;
      const uint32_t nb_per_wg = 8u / k_par;
      const uint32_t gx = (nb_cnt + nb_per_wg - 1u) / nb_per_wg;
      const uint32_t gsh = gs_to_shift(c.gu_gs);
      const uint32_t gzp = c.gu_zp ? 1u : 0u;
      cl_xmx::launch_nd(gx, max_pairs, 64u, 8u, [&] {
        if (c.gu_dt == arcjet::ArcjetDType::W4_XE) {
          mtp_eu_gate_up_swiglu_w4_xe_xmx(wg_all.data(), wu_all.data(), gsh, gzp, g_stride,
                                          g_stride, uniq_eids.data(), uniq_offs.data(),
                                          uniq_cnts.data(), sorted_toks.data(), num_unique.data(),
                                          X.data(), mid_buf.data(), c.inter, c.D, k_par);
        } else {
          mtp_eu_gate_up_swiglu_w8_xe_xmx(wg_all.data(), wu_all.data(), gsh, g_stride, g_stride,
                                          uniq_eids.data(), uniq_offs.data(), uniq_cnts.data(),
                                          sorted_toks.data(), num_unique.data(), X.data(),
                                          mid_buf.data(), c.inter, c.D, k_par);
        }
      });
    }

    // Stage 3: mtp_eu_down_*_xmx
    std::vector<float> exp_out(static_cast<size_t>(max_pairs) * c.D, -55.0f);
    {
      const uint32_t nb_cnt = (c.D + 7u) >> 3;
      const uint32_t k_par = ((c.inter >> 5) >= 4u) ? 2u : 1u;
      const uint32_t nb_per_wg = 8u / k_par;
      const uint32_t gx = (nb_cnt + nb_per_wg - 1u) / nb_per_wg;
      const uint32_t dsh = gs_to_shift(c.dn_gs);
      const uint32_t dzp = c.dn_zp ? 1u : 0u;
      cl_xmx::launch_nd(gx, max_pairs, 64u, 8u, [&] {
        if (c.dn_dt == arcjet::ArcjetDType::W4_XE) {
          mtp_eu_down_w4_xe_xmx(wd_all.data(), dsh, dzp, d_stride, uniq_eids.data(),
                                uniq_offs.data(), uniq_cnts.data(), num_unique.data(),
                                mid_buf.data(), exp_out.data(), c.D, c.inter, k_par);
        } else {
          mtp_eu_down_w8_xe_xmx(wd_all.data(), dsh, d_stride, uniq_eids.data(), uniq_offs.data(),
                                uniq_cnts.data(), num_unique.data(), mid_buf.data(),
                                exp_out.data(), c.D, c.inter, k_par);
        }
      });
    }

    // Stage 4: mtp_expert_union_reduce_kernel
    std::vector<float> Y_got(static_cast<size_t>(c.M) * c.D, -77.0f);
    {
      const uint32_t work = ((c.D & 3u) == 0u) ? (c.D >> 2) : c.D;
      const uint32_t gx = (work + 63u) / 64u;
      cl_xmx::launch_nd(gx, c.M, 64u, 8u, [&] {
        mtp_expert_union_reduce_kernel(exp_out.data(), ewts.data(), inv_pos.data(), Y_got.data(),
                                       c.M, c.top_k, c.D);
      });
    }

    const double cos = cosine_sim(Y_ref, Y_got);
    const double merr = max_abs_err(Y_ref, Y_got);
    std::printf("  [moe-eu-xmx] case=%zu M=%u topk=%u uniq=%u/%u gu_gs=%u zp=%u/%u cos=%.7f merr=%.6g\n",
                ci, c.M, c.top_k, num_unique[0], max_pairs, c.gu_gs, c.gu_zp ? 1u : 0u,
                c.dn_zp ? 1u : 0u, cos, merr);
    ASSERT_TRUE(cos >= 0.9999);
    ASSERT_TRUE(merr <= 1e-3);
  }
}

ARCJET_TEST(v16_xmx_verify_m5_routing_dispatch_contract) {
  uint8_t dummy[64]{};
  arcjet::xe::QuantMatrixView w4{};
  w4.data = dummy;
  w4.dtype = arcjet::ArcjetDType::W4_XE;
  w4.rows = 256u;
  w4.cols = 256u;
  w4.group_size = 128u;

  arcjet::xe::QuantMatrixView w8 = w4;
  w8.dtype = arcjet::ArcjetDType::W8_XE;
  w8.group_size = 32u;

  arcjet::xe::QuantMatrixView fp32 = w4;
  fp32.dtype = arcjet::ArcjetDType::FP32;

  ::setenv("ARCJET_MTP_XMX_VERIFY", "0", 1);
  ASSERT_TRUE(!arcjet::xe::mtp::xmx_verify_should_dispatch_dense(w4, 5u));
  ASSERT_TRUE(!arcjet::xe::mtp::xmx_verify_should_dispatch_dense(w4, 8u));

  ::setenv("ARCJET_MTP_XMX_VERIFY", "1", 1);
  ASSERT_TRUE(!arcjet::xe::mtp::xmx_verify_should_dispatch_dense(w4, 4u));
  ASSERT_TRUE(arcjet::xe::mtp::xmx_verify_should_dispatch_dense(w4, 5u));
  ASSERT_TRUE(arcjet::xe::mtp::xmx_verify_should_dispatch_dense(w8, 5u));
  ASSERT_TRUE(arcjet::xe::mtp::xmx_verify_should_dispatch_dense(w4, 8u));
  ASSERT_TRUE(arcjet::xe::mtp::xmx_verify_should_dispatch_dense(w4, 16u));
  ASSERT_TRUE(!arcjet::xe::mtp::xmx_verify_should_dispatch_dense(w4, 17u));
  ASSERT_TRUE(!arcjet::xe::mtp::xmx_verify_should_dispatch_dense(fp32, 5u));
  ::unsetenv("ARCJET_MTP_XMX_VERIFY");
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
