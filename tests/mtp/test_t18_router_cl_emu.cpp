// v15 Ticket 18 -- host execution of the PRODUCTION verify router FP32 GEMV and router
// top-k/softmax kernels (extracted verbatim from xe_mtp_ops.cl / hc_and_norm.cl via
// extract_t18.py) + host geometry / env / source contracts.
//
// WHAT THIS SHOWS (IEEE binary32, -ffp-contract=off):
//   * production verify dispatch parity is M=2..5 (M=1 uses linear_op -> matvec_f32 /
//     gemv_sg16_fp32 and is intentionally excluded); mtp_verify_router_f32_kernel with
//     k_par=1 is bit-identical to mtp_small_m_matmul_fp32 for M=2..5, N even/partial,
//     K=64..2048, and a separate KERNEL-ONLY M=1 test covers the M=1 kernel branch;
//   * the production k_par>1 geometry matches the legacy logits within FP32
//     reassociation tolerance and matches a double-precision reference;
//   * mtp_verify_router_topk_softmax_kernel is bit-identical (ids + weights) to the
//     legacy moe_router_topk_softmax_kernel for T=M=2..5, E<=256, top_k=1..32,
//     including exact lowest-id tie ordering and softmax normalization;
//   * verify_router_fusion_enabled / geometry / supported contracts and source wiring.
//     supported() must reject M=1 so production M=1 stays exact legacy.
// WHAT IT DOES NOT SHOW: ocloc/IGC codegen, GRF pressure, spills, scheduling or exp()
// accuracy on Arc 140T -- those need the NAS GPU build + tests.
#include "test_harness.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "arcjet/xe_dispatch.h"
#include "xe_mtp_dispatch.h"

#include "cl_cpu_shim.h"

namespace t18r {

inline uint get_group_id(int) noexcept { return cl_cpu::tl_wg; }
inline uint get_local_id(int) noexcept { return cl_cpu::tl_lane; }
inline uint get_local_size(int) noexcept { return cl_cpu::g_lanes; }
inline uint get_sub_group_id() noexcept { return cl_cpu::tl_lane >> 4; }
inline uint get_sub_group_local_id() noexcept { return cl_cpu::tl_lane & 15u; }
inline void barrier(int) { cl_cpu::g_barrier->wait(); }
inline uint min(uint a, uint b) noexcept { return (a < b) ? a : b; }
inline uint max(uint a, uint b) noexcept { return (a > b) ? a : b; }

inline float dot(float4 a, float4 b) noexcept {
  return (a.x * b.x + a.y * b.y) + (a.z * b.z + a.w * b.w);
}

inline float sub_group_reduce_max(float x) {
  const uint sg = cl_cpu::tl_lane >> 4;
  const uint lid = cl_cpu::tl_lane & 15u;
  const uint sg_sz = ((sg + 1u) * 16u <= cl_cpu::g_lanes) ? 16u : (cl_cpu::g_lanes - sg * 16u);
  cl_cpu::g_sg_vals[sg][lid] = x;
  cl_cpu::g_sg_barriers[sg]->wait();
  float m = cl_cpu::g_sg_vals[sg][0];
  for (uint i = 1u; i < sg_sz; ++i) m = fmax(m, cl_cpu::g_sg_vals[sg][i]);
  cl_cpu::g_sg_barriers[sg]->wait();
  return m;
}

inline uint& sg_u32_slot(uint sg, uint lid) {
  static uint slots[16][16];
  return slots[sg][lid];
}

inline uint sub_group_reduce_min(uint x) {
  const uint sg = cl_cpu::tl_lane >> 4;
  const uint lid = cl_cpu::tl_lane & 15u;
  const uint sg_sz = ((sg + 1u) * 16u <= cl_cpu::g_lanes) ? 16u : (cl_cpu::g_lanes - sg * 16u);
  sg_u32_slot(sg, lid) = x;
  cl_cpu::g_sg_barriers[sg]->wait();
  uint m = sg_u32_slot(sg, 0u);
  for (uint i = 1u; i < sg_sz; ++i) m = min(m, sg_u32_slot(sg, i));
  cl_cpu::g_sg_barriers[sg]->wait();
  return m;
}

}  // namespace t18r

#define __restrict__
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-pragmas"
#pragma clang diagnostic ignored "-Wunused-parameter"
#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-but-set-variable"
#endif
namespace t18r {
#include "router_mtp.inc"
#include "router_legacy_topk.inc"
}  // namespace t18r
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
#undef __restrict__

namespace {

template <typename F>
void run_wgs(uint32_t gx, uint32_t lanes, F&& fn) {
  if (gx == 0u || lanes == 0u) return;
  cl_cpu::launch_work_groups(gx, lanes, [&] { fn(); });
}

std::string read_text_file(const std::string& path) {
  std::ifstream ifs(path);
  std::ostringstream oss;
  oss << ifs.rdbuf();
  return oss.str();
}

std::vector<float> rnd_vec(size_t n, uint32_t seed, float lo, float hi) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<float> v(n);
  for (auto& x : v) x = dist(rng);
  return v;
}

struct LegacyFp32Geometry {
  uint32_t k_par = 1u;
  uint32_t local_x = 64u;
  uint32_t groups_x = 1u;
};

// Pre-T17 production dispatch_small_m_chunk geometry for FP32 dense matrices
// (same formula as main e0703fc small_m_geometry; T18 helpers must not depend on T17).
LegacyFp32Geometry legacy_fp32_geometry(uint32_t rows, uint32_t cols) noexcept {
  LegacyFp32Geometry geo{};
  if (rows >= 128u) {
    geo.k_par = 1u;
    const uint32_t rows_per_wg = std::max(1u, std::min(4u, rows));
    geo.local_x = rows_per_wg * 16u;
    geo.groups_x = (rows + rows_per_wg - 1u) / rows_per_wg;
    return geo;
  }
  const uint32_t total_k4 = cols >> 2;
  const uint32_t max_kpar = std::max(1u, std::min(8u, total_k4 / 64u));
  const uint32_t desired = (256u + rows - 1u) / rows;
  const uint32_t want = std::min(desired, max_kpar);
  uint32_t p = 1u;
  while ((p << 1) <= want && (p << 1) <= 8u) p <<= 1;
  geo.k_par = p;
  const uint32_t rows_per_wg = std::max(1u, std::min(16u / geo.k_par, rows));
  geo.local_x = rows_per_wg * geo.k_par * 16u;
  geo.groups_x = (rows + rows_per_wg - 1u) / rows_per_wg;
  return geo;
}

void run_legacy_router(const std::vector<float>& W,
                       const std::vector<float>& A,
                       std::vector<float>& C,
                       uint32_t M,
                       uint32_t N,
                       uint32_t K) {
  const LegacyFp32Geometry geo = legacy_fp32_geometry(N, K);
  C.assign(static_cast<size_t>(M) * N, 0.0f);
  run_wgs(geo.groups_x, geo.local_x, [&] {
    t18r::mtp_small_m_matmul_fp32(reinterpret_cast<const uint8_t*>(W.data()), A.data(),
                                  C.data(), M, N, K, 0u, 0u, geo.k_par);
  });
}

void run_fused_router(const std::vector<float>& W,
                      const std::vector<float>& A,
                      std::vector<float>& C,
                      uint32_t M,
                      uint32_t N,
                      uint32_t K,
                      const arcjet::xe::mtp::VerifyRouterGeometry& geo) {
  C.assign(static_cast<size_t>(M) * N, 0.0f);
  run_wgs(geo.groups_x, geo.local_x, [&] {
    t18r::mtp_verify_router_f32_kernel(reinterpret_cast<const uint8_t*>(W.data()), A.data(),
                                       C.data(), M, N, K, geo.k_par);
  });
}

void run_topk_legacy(const std::vector<float>& logits,
                     std::vector<uint32_t>& ids,
                     std::vector<float>& wts,
                     uint32_t T,
                     uint32_t E,
                     uint32_t top_k) {
  ids.assign(static_cast<size_t>(T) * top_k, 0xDEADBEEFu);
  wts.assign(static_cast<size_t>(T) * top_k, -1.0f);
  run_wgs(T, 64u, [&] {
    t18r::moe_router_topk_softmax_kernel(logits.data(), ids.data(), wts.data(), T, E, top_k);
  });
}

void run_topk_fused(const std::vector<float>& logits,
                    std::vector<uint32_t>& ids,
                    std::vector<float>& wts,
                    uint32_t T,
                    uint32_t E,
                    uint32_t top_k) {
  ids.assign(static_cast<size_t>(T) * top_k, 0xDEADBEEFu);
  wts.assign(static_cast<size_t>(T) * top_k, -1.0f);
  run_wgs(T, 64u, [&] {
    t18r::mtp_verify_router_topk_softmax_kernel(logits.data(), ids.data(), wts.data(), T, E,
                                                top_k);
  });
}

ARCJET_TEST(t18_router_env_geometry_source_contract) {
  unsetenv("ARCJET_MTP_VERIFY_ROUTER_FUSE");
  ASSERT_TRUE(!arcjet::xe::mtp::verify_router_fusion_enabled());
  setenv("ARCJET_MTP_VERIFY_ROUTER_FUSE", "0", 1);
  ASSERT_TRUE(!arcjet::xe::mtp::verify_router_fusion_enabled());
  setenv("ARCJET_MTP_VERIFY_ROUTER_FUSE", "false", 1);
  ASSERT_TRUE(!arcjet::xe::mtp::verify_router_fusion_enabled());
  setenv("ARCJET_MTP_VERIFY_ROUTER_FUSE", "off", 1);
  ASSERT_TRUE(!arcjet::xe::mtp::verify_router_fusion_enabled());
  setenv("ARCJET_MTP_VERIFY_ROUTER_FUSE", "1", 1);
  ASSERT_TRUE(arcjet::xe::mtp::verify_router_fusion_enabled());
  unsetenv("ARCJET_MTP_VERIFY_ROUTER_FUSE");

  const auto geo = arcjet::xe::mtp::verify_router_f32_geometry(256u, 2048u);
  ASSERT_EQ(geo.k_par, 2u);
  ASSERT_EQ(geo.local_x, 128u);
  ASSERT_EQ(geo.groups_x, 32u);
  const auto geo_small_k = arcjet::xe::mtp::verify_router_f32_geometry(256u, 64u);
  ASSERT_EQ(geo_small_k.k_par, 1u);
  ASSERT_EQ(geo_small_k.local_x, 128u);
  ASSERT_EQ(geo_small_k.groups_x, 16u);
  const auto geo_odd_rows = arcjet::xe::mtp::verify_router_f32_geometry(34u, 2048u);
  ASSERT_EQ(geo_odd_rows.groups_x, 5u);

  float dummy[8] = {};
  arcjet::xe::QuantMatrixView W{};
  W.dtype = arcjet::ArcjetDType::FP32;
  W.rows = 256u;
  W.cols = 2048u;
  W.data = dummy;
  for (uint32_t M = 2u; M <= 5u; ++M) {
    ASSERT_TRUE(arcjet::xe::mtp::verify_router_f32_supported(W, M));
  }
  ASSERT_TRUE(!arcjet::xe::mtp::verify_router_f32_supported(W, 0u));
  // Production verify M=1 uses linear_op -> matvec_f32 (gemv_sg16_fp32), not the fused
  // small-M path; the T18 dispatch predicate must reject M=1.
  ASSERT_TRUE(!arcjet::xe::mtp::verify_router_f32_supported(W, 1u));
  ASSERT_TRUE(!arcjet::xe::mtp::verify_router_f32_supported(W, 6u));
  W.rows = 255u;
  ASSERT_TRUE(!arcjet::xe::mtp::verify_router_f32_supported(W, 4u));
  W.rows = 256u;
  W.cols = 2050u;
  ASSERT_TRUE(!arcjet::xe::mtp::verify_router_f32_supported(W, 4u));
  W.cols = 2048u;
  W.dtype = arcjet::ArcjetDType::W4_XE;
  ASSERT_TRUE(!arcjet::xe::mtp::verify_router_f32_supported(W, 4u));
  W.dtype = arcjet::ArcjetDType::FP32;
  W.has_zero_point = true;
  ASSERT_TRUE(!arcjet::xe::mtp::verify_router_f32_supported(W, 4u));
  W.has_zero_point = false;
  W.expert_stride_bytes = 64u;
  ASSERT_TRUE(!arcjet::xe::mtp::verify_router_f32_supported(W, 4u));
  W.expert_stride_bytes = 0u;
  W.data = nullptr;
  ASSERT_TRUE(!arcjet::xe::mtp::verify_router_f32_supported(W, 4u));

  ASSERT_TRUE(arcjet::xe::mtp::verify_router_topk_supported(256u, 8u));
  ASSERT_TRUE(arcjet::xe::mtp::verify_router_topk_supported(37u, 32u));
  ASSERT_TRUE(!arcjet::xe::mtp::verify_router_topk_supported(257u, 8u));
  ASSERT_TRUE(!arcjet::xe::mtp::verify_router_topk_supported(256u, 33u));
  ASSERT_TRUE(!arcjet::xe::mtp::verify_router_topk_supported(256u, 0u));
  ASSERT_TRUE(!arcjet::xe::mtp::verify_router_topk_supported(8u, 9u));

  const std::string cl =
      read_text_file(std::string(ARCJET_SOURCE_DIR) + "/src/kernels/xe/mtp/xe_mtp_ops.cl");
  for (const char* sym : {"mtp_verify_router_f32_kernel", "mtp_verify_router_topk_softmax_kernel",
                          "BEGIN_T18_VERIFY_ROUTER_SHARED"}) {
    ASSERT_TRUE(cl.find(sym) != std::string::npos);
  }
  const std::string cpp =
      read_text_file(std::string(ARCJET_SOURCE_DIR) + "/src/kernels/xe/mtp/xe_mtp_dispatch.cpp");
  for (const char* sym : {"ARCJET_MTP_VERIFY_ROUTER_FUSE", "mtp_verify_router_f32_kernel",
                          "mtp_verify_router_topk_softmax_kernel", "verify_router_f32_supported"}) {
    ASSERT_TRUE(cpp.find(sym) != std::string::npos);
  }
  const std::string runner =
      read_text_file(std::string(ARCJET_SOURCE_DIR) + "/src/models/qwen4_35b_a3b/mtp_runner.cpp");
  for (const char* sym : {"verify_router_fusion_enabled", "verify_router_f32_supported",
                          "verify_router_topk_supported", "xe::seq::moe_router_topk_softmax",
                          "M >= 2u && M <= 5u && xe::mtp::verify_router_fusion_enabled()"}) {
    ASSERT_TRUE(runner.find(sym) != std::string::npos);
  }
}

ARCJET_TEST(t18_router_f32_parity_m_variants) {
  struct Case {
    uint32_t N, K, M;
  };
  // Production verify dispatch parity: M=2..5 only (M=1 stays on the legacy matvec path).
  const Case cases[] = {
      {32u, 64u, 2u},   {32u, 128u, 2u},  {64u, 128u, 3u}, {64u, 256u, 4u},
      {66u, 256u, 5u},  {128u, 512u, 4u}, {256u, 2048u, 2u}, {256u, 2048u, 4u},
      {34u, 128u, 5u},
  };
  for (const auto& c : cases) {
    const std::vector<float> W = rnd_vec(static_cast<size_t>(c.N) * c.K, 101u + c.N + c.K, -0.5f, 0.5f);
    const std::vector<float> A = rnd_vec(static_cast<size_t>(c.M) * c.K, 202u + c.M + c.K, -0.8f, 0.8f);
    std::vector<float> ref;
    run_legacy_router(W, A, ref, c.M, c.N, c.K);

    // k_par=1 must be bit-identical to the legacy kernel.
    arcjet::xe::mtp::VerifyRouterGeometry one{};
    one.k_par = 1u;
    one.local_x = 128u;
    one.groups_x = (c.N + 15u) / 16u;
    std::vector<float> got1;
    run_fused_router(W, A, got1, c.M, c.N, c.K, one);
    ASSERT_EQ(got1.size(), ref.size());
    for (size_t i = 0; i < ref.size(); ++i) {
      ASSERT_EQ(std::memcmp(&got1[i], &ref[i], sizeof(float)), 0);
    }

    // Production geometry (k_par=2 for K>=128): tight FP32 reassociation tolerance.
    const auto geo = arcjet::xe::mtp::verify_router_f32_geometry(c.N, c.K);
    std::vector<float> got;
    run_fused_router(W, A, got, c.M, c.N, c.K, geo);
    float max_abs = 0.0f;
    float max_ref = 1.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
      max_abs = std::max(max_abs, std::fabs(got[i] - ref[i]));
      max_ref = std::max(max_ref, std::fabs(ref[i]));
    }
    ASSERT_TRUE(max_abs <= 2e-5f * max_ref + 1e-5f);

    // Double-precision reference check for the first/last row/token.
    for (uint32_t m = 0; m < c.M; ++m) {
      for (uint32_t n : {0u, c.N - 1u}) {
        double sum = 0.0;
        for (uint32_t k = 0; k < c.K; ++k) {
          sum += static_cast<double>(W[static_cast<size_t>(n) * c.K + k]) *
                 static_cast<double>(A[static_cast<size_t>(m) * c.K + k]);
        }
        ASSERT_NEAR(got[static_cast<size_t>(m) * c.N + n], static_cast<float>(sum),
                    2e-4f * (std::fabs(static_cast<float>(sum)) + 1.0f));
      }
    }
  }
}

// KERNEL-ONLY M=1 parity (not production fallback equivalence): production verify M=1
// uses linear_op -> matvec_f32 / gemv_sg16_fp32 and T18 dispatch is gated to M=2..5.
// This checks only that the new kernel's M=1 branch stays correct against the legacy
// small-M FP32 kernel it was derived from.
ARCJET_TEST(t18_router_f32_kernel_only_parity_m1) {
  const uint32_t N = 64u, K = 256u, M = 1u;
  const std::vector<float> W = rnd_vec(static_cast<size_t>(N) * K, 404u, -0.5f, 0.5f);
  const std::vector<float> A = rnd_vec(static_cast<size_t>(M) * K, 405u, -0.8f, 0.8f);
  std::vector<float> ref;
  run_legacy_router(W, A, ref, M, N, K);

  arcjet::xe::mtp::VerifyRouterGeometry one{};
  one.k_par = 1u;
  one.local_x = 128u;
  one.groups_x = (N + 15u) / 16u;
  std::vector<float> got1;
  run_fused_router(W, A, got1, M, N, K, one);
  for (size_t i = 0; i < ref.size(); ++i) {
    ASSERT_EQ(std::memcmp(&got1[i], &ref[i], sizeof(float)), 0);
  }

  const auto geo = arcjet::xe::mtp::verify_router_f32_geometry(N, K);
  std::vector<float> got;
  run_fused_router(W, A, got, M, N, K, geo);
  float max_abs = 0.0f;
  float max_ref = 1.0f;
  for (size_t i = 0; i < ref.size(); ++i) {
    max_abs = std::max(max_abs, std::fabs(got[i] - ref[i]));
    max_ref = std::max(max_ref, std::fabs(ref[i]));
  }
  ASSERT_TRUE(max_abs <= 2e-5f * max_ref + 1e-5f);
}

ARCJET_TEST(t18_router_topk_softmax_parity_and_ties) {
  struct Case {
    uint32_t T, E, top_k;
  };
  // Production verify dispatch parity: T=M=2..5 only (M=1 uses the legacy topk path).
  const Case cases[] = {
      {2u, 256u, 8u}, {3u, 256u, 8u}, {4u, 256u, 8u}, {5u, 256u, 8u},
      {4u, 37u, 4u},  {3u, 128u, 1u}, {5u, 64u, 32u}, {2u, 256u, 16u},
  };
  for (const auto& c : cases) {
    const std::vector<float> logits = rnd_vec(static_cast<size_t>(c.T) * c.E, 303u + c.T + c.E,
                                              -6.0f, 6.0f);
    std::vector<uint32_t> ids_ref, ids_got;
    std::vector<float> w_ref, w_got;
    run_topk_legacy(logits, ids_ref, w_ref, c.T, c.E, c.top_k);
    run_topk_fused(logits, ids_got, w_got, c.T, c.E, c.top_k);
    ASSERT_EQ(ids_got.size(), ids_ref.size());
    ASSERT_EQ(w_got.size(), w_ref.size());
    for (size_t i = 0; i < ids_ref.size(); ++i) {
      ASSERT_EQ(ids_got[i], ids_ref[i]);
      ASSERT_EQ(std::memcmp(&w_got[i], &w_ref[i], sizeof(float)), 0);
    }
    // Softmax weights over the selected top-k sum to 1.
    for (uint32_t t = 0; t < c.T; ++t) {
      double sum = 0.0;
      for (uint32_t k = 0; k < c.top_k; ++k) {
        sum += w_got[static_cast<size_t>(t) * c.top_k + k];
      }
      ASSERT_NEAR(sum, 1.0, 2e-6);
    }
  }

  // Exact tie handling: equal logits -> probability tie, lowest expert id wins; sorted descending.
  {
    const uint32_t T = 3u, E = 64u, top_k = 8u;
    std::vector<float> logits(T * E, -3.0f);
    for (uint32_t t = 0; t < T; ++t) {
      logits[t * E + 5u] = 1.0f;
      logits[t * E + 40u] = 1.0f;
      logits[t * E + 12u] = 0.5f;
    }
    std::vector<uint32_t> ids_ref, ids_got;
    std::vector<float> w_ref, w_got;
    run_topk_legacy(logits, ids_ref, w_ref, T, E, top_k);
    run_topk_fused(logits, ids_got, w_got, T, E, top_k);
    for (uint32_t t = 0; t < T; ++t) {
      const size_t base = static_cast<size_t>(t) * top_k;
      ASSERT_EQ(ids_got[base + 0u], 5u);
      ASSERT_EQ(ids_got[base + 1u], 40u);
      ASSERT_EQ(ids_got[base + 2u], 12u);
      // Remaining tied logits (-3.0f) pick the lowest ids in ascending order,
      // skipping the three higher-probability experts {5, 12, 40}.
      uint32_t next_id = 0u;
      for (uint32_t k = 3u; k < top_k; ++k) {
        while (next_id == 5u || next_id == 12u || next_id == 40u) ++next_id;
        ASSERT_EQ(ids_got[base + k], next_id);
        ASSERT_EQ(ids_got[base + k], ids_ref[base + k]);
        ++next_id;
      }
      for (uint32_t k = 0; k < top_k; ++k) {
        ASSERT_EQ(ids_got[base + k], ids_ref[base + k]);
        ASSERT_EQ(std::memcmp(&w_got[base + k], &w_ref[base + k], sizeof(float)), 0);
      }
    }
  }

  // All-equal rows and padded experts (E not multiple of 64).
  {
    const uint32_t T = 2u, E = 37u, top_k = 8u;
    std::vector<float> logits(T * E, 2.5f);
    std::vector<uint32_t> ids_ref, ids_got;
    std::vector<float> w_ref, w_got;
    run_topk_legacy(logits, ids_ref, w_ref, T, E, top_k);
    run_topk_fused(logits, ids_got, w_got, T, E, top_k);
    for (uint32_t t = 0; t < T; ++t) {
      for (uint32_t k = 0; k < top_k; ++k) {
        const size_t idx = static_cast<size_t>(t) * top_k + k;
        ASSERT_EQ(ids_got[idx], k);
        ASSERT_EQ(ids_got[idx], ids_ref[idx]);
        ASSERT_EQ(std::memcmp(&w_got[idx], &w_ref[idx], sizeof(float)), 0);
      }
    }
  }
}

}  // namespace

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
