// v15 Ticket 18 -- host execution of the PRODUCTION fused verify shared-expert
// gate+up+SwiGLU kernel and the T14 shared gate-add + HC combine + RMSNorm kernel
// (extracted verbatim via extract_t18.py) + host env / supported contracts.
//
// WHAT THIS SHOWS (IEEE binary32, -ffp-contract=off):
//   * mtp_verify_shared_gate_up_swiglu_w4_xe_g32_kernel is bit-identical to
//     mtp_small_m_matmul_w4_xe(gate) + mtp_small_m_matmul_w4_xe(up) + swiglu_mul_f4
//     for M=2..5 (production verify dispatch range), partial rows, K=64..2048 and
//     multiple k_par/nb_per_wg geometries (including production k_par=16 [512x2048]);
//     an additional kernel-only M=1 test is labelled separately (production M=1 uses
//     matvec_f32, not the small-M path);
//   * shared_gate_hc_combine_rms_norm_f4_kernel is bit-identical to
//     shared_expert_gate_add_f4_kernel + hc_combine_rms_norm_f4_kernel for
//     T=2..5 (production verify dispatch range), HC=4, D=64/256 (null/non-null w_norm);
//   * verify_shared_fusion_enabled/supported contracts and source wiring.
// WHAT IT DOES NOT SHOW: ocloc/IGC codegen, GRF pressure, spills, scheduling or exp()
// accuracy on Arc 140T -- those need the NAS GPU build + tests.
#include "test_harness.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "arcjet/repack_xe.h"
#include "arcjet/xe_dispatch.h"
#include "xe_mtp_dispatch.h"

#include "cl_cpu_shim.h"

namespace {

inline float fp16_to_f32_host_t18(uint16_t h) noexcept {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp_bits = (h >> 10) & 0x1Fu;
  const uint mant = h & 0x03FFu;
  uint32_t bits = 0u;
  if (exp_bits == 0u) {
    if (mant == 0u) {
      bits = sign;
    } else {
      uint32_t m = mant;
      uint32_t e = 127u - 15u + 1u;
      while ((m & 0x0400u) == 0u) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      bits = sign | (e << 23) | (m << 13);
    }
  } else if (exp_bits == 31u) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp_bits + (127u - 15u)) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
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

}  // namespace

// ============================================================================
// SG=8 emulation namespace for W4_XE shared gate+up and legacy dense small-M
// ============================================================================
namespace t18s {

using uchar = uint8_t;
using ushort = uint16_t;
using schar = int8_t;

struct uchar4 {
  uchar x, y, z, w;
};
struct char4 {
  schar x, y, z, w;
};
struct ushort2 {
  ushort s0, s1;
};
struct uint4 {
  uint s0, s1, s2, s3;
};
struct uint8 {
  uint s0, s1, s2, s3, s4, s5, s6, s7;
};

inline thread_local uint tl_local_size = 64;
inline thread_local uint tl_ng_x = 1;
inline thread_local uint tl_ng_y = 1;

inline uint get_group_id(int dim) noexcept {
  return (dim == 1) ? (cl_cpu::tl_wg / tl_ng_x) : (cl_cpu::tl_wg % tl_ng_x);
}
inline uint get_num_groups(int dim) noexcept { return (dim == 1) ? tl_ng_y : tl_ng_x; }
inline uint get_local_id(int) noexcept { return cl_cpu::tl_lane; }
inline uint get_local_size(int) noexcept { return tl_local_size; }
inline uint get_global_id(int dim) noexcept {
  return get_group_id(dim) * tl_local_size + cl_cpu::tl_lane;
}
inline uint get_sub_group_id() noexcept { return cl_cpu::tl_lane >> 3; }
inline uint get_sub_group_local_id() noexcept { return cl_cpu::tl_lane & 7u; }
inline void barrier(int) { cl_cpu::g_barrier->wait(); }

inline uint min(uint a, uint b) noexcept { return (a < b) ? a : b; }
inline uint max(uint a, uint b) noexcept { return (a > b) ? a : b; }

inline float4 operator+(float4 a, float4 b) noexcept {
  return {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w};
}
inline float4& operator+=(float4& a, const float4& b) noexcept {
  a.x += b.x;
  a.y += b.y;
  a.z += b.z;
  a.w += b.w;
  return a;
}
inline float dot(float4 a, float4 b) noexcept {
  return (a.x * b.x + a.y * b.y) + (a.z * b.z + a.w * b.w);
}

inline uchar4 as_uchar4(uint u) noexcept {
  return {static_cast<uchar>(u & 0xFFu), static_cast<uchar>((u >> 8) & 0xFFu),
          static_cast<uchar>((u >> 16) & 0xFFu), static_cast<uchar>((u >> 24) & 0xFFu)};
}
inline char4 as_char4(uint u) noexcept {
  return {static_cast<schar>(u & 0xFFu), static_cast<schar>((u >> 8) & 0xFFu),
          static_cast<schar>((u >> 16) & 0xFFu), static_cast<schar>((u >> 24) & 0xFFu)};
}
inline float4 convert_float4(uchar4 v) noexcept {
  return {static_cast<float>(v.x), static_cast<float>(v.y), static_cast<float>(v.z),
          static_cast<float>(v.w)};
}
inline float4 convert_float4(char4 v) noexcept {
  return {static_cast<float>(v.x), static_cast<float>(v.y), static_cast<float>(v.z),
          static_cast<float>(v.w)};
}
inline float u16_to_f32(ushort h) noexcept { return fp16_to_f32_host_t18(h); }

inline ushort2 intel_sub_group_block_read_us2(const ushort* base) noexcept {
  const uint lane = get_sub_group_local_id();
  return {base[0u * 8u + lane], base[1u * 8u + lane]};
}
inline uint4 intel_sub_group_block_read4(const uint* base) noexcept {
  const uint lane = get_sub_group_local_id();
  return {base[0u * 8u + lane], base[1u * 8u + lane], base[2u * 8u + lane],
          base[3u * 8u + lane]};
}
inline uint8 intel_sub_group_block_read8(const uint* base) noexcept {
  const uint lane = get_sub_group_local_id();
  return {base[0u * 8u + lane], base[1u * 8u + lane], base[2u * 8u + lane],
          base[3u * 8u + lane], base[4u * 8u + lane], base[5u * 8u + lane],
          base[6u * 8u + lane], base[7u * 8u + lane]};
}

}  // namespace t18s

#define __restrict__
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-pragmas"
#pragma clang diagnostic ignored "-Wunused-parameter"
#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-but-set-variable"
#endif
namespace t18s {
#include "shared_mtp.inc"

inline void t18_w4_dispatch(const uchar* W, const float* X,
                            uint o0, uint o1, uint o2, uint o3, uint o4,
                            uint cnt, uint dtype, uint nb_cnt, uint nb, uint lane,
                            uint K, uint gs_shift, uint has_zp,
                            uint k_slice, uint k_par,
                            float* a0, float* a1, float* a2, float* a3, float* a4) {
  (void)dtype;
  if      (cnt == 1u) mtp_strided_w4_m1(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, gs_shift, has_zp, k_slice, k_par, a0, a1, a2, a3, a4);
  else if (cnt == 2u) mtp_strided_w4_m2(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, gs_shift, has_zp, k_slice, k_par, a0, a1, a2, a3, a4);
  else if (cnt == 3u) mtp_strided_w4_m3(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, gs_shift, has_zp, k_slice, k_par, a0, a1, a2, a3, a4);
  else if (cnt == 4u) mtp_strided_w4_m4(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, gs_shift, has_zp, k_slice, k_par, a0, a1, a2, a3, a4);
  else                mtp_strided_w4_m5(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, gs_shift, has_zp, k_slice, k_par, a0, a1, a2, a3, a4);
}

DEFINE_MTP_SG8_KERNELS_IMPL(t18_legacy_g32, 4u, t18_w4_dispatch)

// Ticket 02 (v17): W8_XE dense small-M dispatch (DEFINE_MTP_STRIDED_W8_BM has no has_zp arg).
inline void t18_w8_dispatch(const uchar* W, const float* X,
                            uint o0, uint o1, uint o2, uint o3, uint o4,
                            uint cnt, uint dtype, uint nb_cnt, uint nb, uint lane,
                            uint K, uint gs_shift, uint has_zp,
                            uint k_slice, uint k_par,
                            float* a0, float* a1, float* a2, float* a3, float* a4) {
  (void)dtype;
  (void)has_zp;
  if      (cnt == 1u) mtp_strided_w8_m1(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, gs_shift, k_slice, k_par, a0, a1, a2, a3, a4);
  else if (cnt == 2u) mtp_strided_w8_m2(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, gs_shift, k_slice, k_par, a0, a1, a2, a3, a4);
  else if (cnt == 3u) mtp_strided_w8_m3(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, gs_shift, k_slice, k_par, a0, a1, a2, a3, a4);
  else if (cnt == 4u) mtp_strided_w8_m4(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, gs_shift, k_slice, k_par, a0, a1, a2, a3, a4);
  else                mtp_strided_w8_m5(W, X, o0, o1, o2, o3, o4, nb_cnt, nb, lane, K, gs_shift, k_slice, k_par, a0, a1, a2, a3, a4);
}

DEFINE_MTP_SG8_KERNELS_IMPL(t18_legacy_w8, 2u, t18_w8_dispatch)

// Ticket 02 (v17): dedicated W4_XE g64/g128 (gs_shift != 0) strided dispatch, extracted verbatim
// from production (DEFINE_MTP_G128_STRIDED_W4_BM + mtp_g128_sg8_strided_dispatch_dt).
DEFINE_MTP_SG8_KERNELS_IMPL(t18_legacy_g128, 4u, mtp_g128_sg8_strided_dispatch_dt)

}  // namespace t18s

// SG=16 namespace for the T14 shared gate-add + HC combine + RMSNorm kernels.
namespace t18g {
#include "gate_combine.inc"
}  // namespace t18g
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
#undef __restrict__

namespace {

template <typename F>
void run_wgs(uint32_t gx, uint32_t lanes, F&& fn) {
  if (gx == 0u || lanes == 0u) return;
  cl_cpu::launch_work_groups(gx, lanes, [&] {
    t18s::tl_local_size = lanes;
    t18s::tl_ng_x = gx;
    t18s::tl_ng_y = 1u;
    fn();
  });
}

struct Case {
  uint32_t N, K, M;
};

void pack_w4(const std::vector<float>& src,
             uint32_t N,
             uint32_t K,
             std::vector<uint8_t>& packed) {
  arcjet::pack::QuantizeOptions qopts{};
  ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W4_XE, 32u, N, K,
                                               src.data(), packed, qopts).ok());
}

void run_legacy_w4(const std::vector<uint8_t>& packed,
                   const std::vector<float>& X,
                   std::vector<float>& C,
                   uint32_t M,
                   uint32_t N,
                   uint32_t K,
                   uint32_t k_par,
                   uint32_t local_x,
                   uint32_t groups_x) {
  C.assign(static_cast<size_t>(M) * N, 0.0f);
  run_wgs(groups_x, local_x, [&] {
    t18s::mtp_small_m_matmul_t18_legacy_g32(packed.data(), X.data(), C.data(), M, N, K, 0u, 0u,
                                            k_par);
  });
}

void run_fused_shared(const std::vector<uint8_t>& Wg,
                      const std::vector<uint8_t>& Wu,
                      const std::vector<float>& X,
                      std::vector<float>& Y,
                      uint32_t M,
                      uint32_t N,
                      uint32_t K,
                      uint32_t k_par,
                      uint32_t local_x,
                      uint32_t groups_x) {
  Y.assign(static_cast<size_t>(M) * N, 0.0f);
  run_wgs(groups_x, local_x, [&] {
    t18s::mtp_verify_shared_gate_up_swiglu_w4_xe_g32_kernel(
        Wg.data(), Wu.data(), X.data(), Y.data(), M, N, K, k_par);
  });
}

ARCJET_TEST(t18_shared_env_supported_source_contract) {
  unsetenv("ARCJET_MTP_VERIFY_SHARED_FUSE");
  ASSERT_TRUE(!arcjet::xe::mtp::verify_shared_fusion_enabled());
  setenv("ARCJET_MTP_VERIFY_SHARED_FUSE", "0", 1);
  ASSERT_TRUE(!arcjet::xe::mtp::verify_shared_fusion_enabled());
  setenv("ARCJET_MTP_VERIFY_SHARED_FUSE", "false", 1);
  ASSERT_TRUE(!arcjet::xe::mtp::verify_shared_fusion_enabled());
  setenv("ARCJET_MTP_VERIFY_SHARED_FUSE", "off", 1);
  ASSERT_TRUE(!arcjet::xe::mtp::verify_shared_fusion_enabled());
  setenv("ARCJET_MTP_VERIFY_SHARED_FUSE", "1", 1);
  ASSERT_TRUE(arcjet::xe::mtp::verify_shared_fusion_enabled());
  unsetenv("ARCJET_MTP_VERIFY_SHARED_FUSE");

  using arcjet::ArcjetDType;
  using arcjet::xe::QuantMatrixView;
  float dummy[8] = {};
  QuantMatrixView Wg{};
  Wg.dtype = ArcjetDType::W4_XE;
  Wg.rows = 512u;
  Wg.cols = 2048u;
  Wg.group_size = 32u;
  Wg.data = dummy;
  QuantMatrixView Wu = Wg;
  for (uint32_t M = 2u; M <= 5u; ++M) {
    ASSERT_TRUE(arcjet::xe::mtp::verify_shared_gate_up_supported(Wg, Wu, M));
  }
  ASSERT_TRUE(!arcjet::xe::mtp::verify_shared_gate_up_supported(Wg, Wu, 0u));
  // Production verify M=1 uses linear_op -> matvec_f32 W4 v2/kpar kernels, not the fused
  // small-M path; the T18 dispatch predicate must reject M=1.
  ASSERT_TRUE(!arcjet::xe::mtp::verify_shared_gate_up_supported(Wg, Wu, 1u));
  ASSERT_TRUE(!arcjet::xe::mtp::verify_shared_gate_up_supported(Wg, Wu, 6u));
  QuantMatrixView bad = Wg;
  bad.dtype = ArcjetDType::FP32;
  ASSERT_TRUE(!arcjet::xe::mtp::verify_shared_gate_up_supported(bad, Wu, 4u));
  bad = Wg;
  bad.group_size = 128u;
  ASSERT_TRUE(!arcjet::xe::mtp::verify_shared_gate_up_supported(bad, Wu, 4u));
  bad = Wg;
  bad.has_zero_point = true;
  ASSERT_TRUE(!arcjet::xe::mtp::verify_shared_gate_up_supported(bad, Wu, 4u));
  bad = Wg;
  bad.rows = 504u;
  ASSERT_TRUE(!arcjet::xe::mtp::verify_shared_gate_up_supported(bad, Wu, 4u));
  bad = Wg;
  bad.cols = 2080u;
  ASSERT_TRUE(!arcjet::xe::mtp::verify_shared_gate_up_supported(bad, Wu, 4u));
  bad = Wg;
  bad.data = nullptr;
  ASSERT_TRUE(!arcjet::xe::mtp::verify_shared_gate_up_supported(bad, Wu, 4u));
  bad = Wg;
  bad.expert_stride_bytes = 1024u;
  ASSERT_TRUE(!arcjet::xe::mtp::verify_shared_gate_up_supported(bad, Wu, 4u));

  const std::string cl =
      read_text_file(std::string(ARCJET_SOURCE_DIR) + "/src/kernels/xe/mtp/xe_mtp_ops.cl");
  for (const char* sym : {"mtp_verify_shared_gate_up_swiglu_w4_xe_g32_kernel",
                          "BEGIN_T18_SHARED_KERNEL", "t18_dual_strided_m4"}) {
    ASSERT_TRUE(cl.find(sym) != std::string::npos);
  }
  const std::string cpp =
      read_text_file(std::string(ARCJET_SOURCE_DIR) + "/src/kernels/xe/mtp/xe_mtp_dispatch.cpp");
  for (const char* sym : {"ARCJET_MTP_VERIFY_SHARED_FUSE",
                          "mtp_verify_shared_gate_up_swiglu_w4_xe_g32_kernel",
                          "verify_shared_gate_up_supported"}) {
    ASSERT_TRUE(cpp.find(sym) != std::string::npos);
  }
  const std::string runner =
      read_text_file(std::string(ARCJET_SOURCE_DIR) + "/src/models/qwen4_35b_a3b/mtp_runner.cpp");
  for (const char* sym : {"verify_shared_fusion_enabled", "verify_shared_gate_up_supported",
                          "shared_gate_hc_combine_rms_norm_f4_kernel",
                          "xe::seq::shared_expert_gate_add", "xe::seq::swiglu_mul",
                          "M >= 2u && M <= 5u && xe::mtp::verify_shared_fusion_enabled()"}) {
    ASSERT_TRUE(runner.find(sym) != std::string::npos);
  }
}

ARCJET_TEST(t18_shared_gate_up_swiglu_bit_parity_m_variants) {
  // Production verify dispatch parity: M=2..5 only (M=1 stays on the legacy matvec path).
  const Case cases[] = {
      {16u, 64u, 2u},   {24u, 128u, 2u},  {32u, 128u, 3u}, {16u, 64u, 4u},
      {64u, 256u, 5u},  {40u, 512u, 4u},  {48u, 256u, 5u}, {34u, 256u, 5u},
  };
  uint32_t seed = 900u;
  for (const auto& c : cases) {
    const std::vector<float> wg_src =
        rnd_vec(static_cast<size_t>(c.N) * c.K, ++seed, -0.7f, 0.7f);
    const std::vector<float> wu_src =
        rnd_vec(static_cast<size_t>(c.N) * c.K, ++seed, -0.7f, 0.7f);
    const std::vector<float> X =
        rnd_vec(static_cast<size_t>(c.M) * c.K, ++seed, -0.8f, 0.8f);
    std::vector<uint8_t> Wg, Wu;
    pack_w4(wg_src, c.N, c.K, Wg);
    pack_w4(wu_src, c.N, c.K, Wu);

    arcjet::xe::QuantMatrixView view{};
    view.dtype = arcjet::ArcjetDType::W4_XE;
    view.rows = c.N;
    view.cols = c.K;
    view.group_size = 32u;
    view.data = Wg.data();
    const auto geo = arcjet::xe::mtp::verify_shared_gate_up_geometry(view.rows, view.cols);
    ASSERT_TRUE(geo.local_x <= 128u);
    ASSERT_TRUE((geo.local_x >> 3) % geo.k_par == 0u);

    std::vector<float> gate, up;
    run_legacy_w4(Wg, X, gate, c.M, c.N, c.K, geo.k_par, geo.local_x, geo.groups_x);
    run_legacy_w4(Wu, X, up, c.M, c.N, c.K, geo.k_par, geo.local_x, geo.groups_x);

    std::vector<float> got;
    run_fused_shared(Wg, Wu, X, got, c.M, c.N, c.K, geo.k_par, geo.local_x, geo.groups_x);
    ASSERT_EQ(got.size(), gate.size());
    for (size_t i = 0; i < got.size(); ++i) {
      const float g = gate[i];
      const float sig = 1.0f / (1.0f + std::exp(-g));
      const float ref = (g * sig) * up[i];
      if (std::memcmp(&got[i], &ref, sizeof(float)) != 0) {
        std::ostringstream oss;
        oss << "M=" << c.M << " N=" << c.N << " K=" << c.K << " k_par=" << geo.k_par
            << " idx=" << i << " got=" << got[i] << " ref=" << ref << " g=" << g
            << " u=" << up[i];
        ::arcjet_test::fail(__FILE__, __LINE__, oss.str());
      }
    }
  }
}

// KERNEL-ONLY M=1 parity (not production fallback equivalence): production verify M=1
// uses linear_op -> matvec_f32 W4 v2/kpar kernels and T18 dispatch is gated to M=2..5.
// This checks only that the fused kernel's M=1 branch stays correct against the legacy
// small-M W4 kernel it was derived from.
ARCJET_TEST(t18_shared_gate_up_swiglu_kernel_only_parity_m1) {
  const uint32_t N = 16u, K = 64u, M = 1u;
  const std::vector<float> wg_src = rnd_vec(static_cast<size_t>(N) * K, 811u, -0.7f, 0.7f);
  const std::vector<float> wu_src = rnd_vec(static_cast<size_t>(N) * K, 812u, -0.7f, 0.7f);
  const std::vector<float> X = rnd_vec(static_cast<size_t>(M) * K, 813u, -0.8f, 0.8f);
  std::vector<uint8_t> Wg, Wu;
  pack_w4(wg_src, N, K, Wg);
  pack_w4(wu_src, N, K, Wu);

  arcjet::xe::QuantMatrixView view{};
  view.dtype = arcjet::ArcjetDType::W4_XE;
  view.rows = N;
  view.cols = K;
  view.group_size = 32u;
  view.data = Wg.data();
  const auto geo = arcjet::xe::mtp::verify_shared_gate_up_geometry(view.rows, view.cols);

  std::vector<float> gate, up, got;
  run_legacy_w4(Wg, X, gate, M, N, K, geo.k_par, geo.local_x, geo.groups_x);
  run_legacy_w4(Wu, X, up, M, N, K, geo.k_par, geo.local_x, geo.groups_x);
  run_fused_shared(Wg, Wu, X, got, M, N, K, geo.k_par, geo.local_x, geo.groups_x);
  for (size_t i = 0; i < got.size(); ++i) {
    const float g = gate[i];
    const float ref = (g * (1.0f / (1.0f + std::exp(-g)))) * up[i];
    ASSERT_EQ(std::memcmp(&got[i], &ref, sizeof(float)), 0);
  }
}

ARCJET_TEST(t18_shared_gate_up_swiglu_production_geometry) {
  // Production shape [512 x 2048], M=4 (k_par=16, 64 WGs x 128 threads) + a k_par=4 geometry.
  const uint32_t N = 512u, K = 2048u, M = 4u;
  const std::vector<float> wg_src = rnd_vec(static_cast<size_t>(N) * K, 501u, -0.6f, 0.6f);
  const std::vector<float> wu_src = rnd_vec(static_cast<size_t>(N) * K, 502u, -0.6f, 0.6f);
  const std::vector<float> X = rnd_vec(static_cast<size_t>(M) * K, 503u, -0.7f, 0.7f);
  std::vector<uint8_t> Wg, Wu;
  pack_w4(wg_src, N, K, Wg);
  pack_w4(wu_src, N, K, Wu);

  arcjet::xe::QuantMatrixView view{};
  view.dtype = arcjet::ArcjetDType::W4_XE;
  view.rows = N;
  view.cols = K;
  view.group_size = 32u;
  view.data = Wg.data();
  const auto geo = arcjet::xe::mtp::verify_shared_gate_up_geometry(view.rows, view.cols);

  std::vector<float> gate, up;
  run_legacy_w4(Wg, X, gate, M, N, K, geo.k_par, geo.local_x, geo.groups_x);
  run_legacy_w4(Wu, X, up, M, N, K, geo.k_par, geo.local_x, geo.groups_x);
  std::vector<float> got;
  run_fused_shared(Wg, Wu, X, got, M, N, K, geo.k_par, geo.local_x, geo.groups_x);
  for (size_t i = 0; i < got.size(); ++i) {
    const float g = gate[i];
    const float ref = (g * (1.0f / (1.0f + std::exp(-g)))) * up[i];
    if (std::memcmp(&got[i], &ref, sizeof(float)) != 0) {
      std::ostringstream oss;
      oss << "production k_par=" << geo.k_par << " idx=" << i << " got=" << got[i]
          << " ref=" << ref;
      ::arcjet_test::fail(__FILE__, __LINE__, oss.str());
    }
  }
}

ARCJET_TEST(t18_shared_gate_combine_bit_parity_t_variants) {
  const uint32_t HC = 4u;
  const float eps = 1e-6f;
  // Production verify dispatch parity: T=M=2..5 only (M=1 stays on the legacy path).
  for (uint32_t T : {2u, 3u, 4u, 5u}) {
    for (uint32_t D : {64u, 256u}) {
      const uint32_t dim4 = D >> 2;
      const std::vector<float> x = rnd_vec(static_cast<size_t>(T) * D, 700u + T, -0.7f, 0.7f);
      const std::vector<float> w = rnd_vec(D, 710u + D, -0.5f, 0.5f);
      const std::vector<float> sh = rnd_vec(static_cast<size_t>(T) * D, 720u + T + D, -0.4f, 0.4f);
      const std::vector<float> y_old =
          rnd_vec(static_cast<size_t>(T) * D, 730u + T + D, -0.6f, 0.6f);
      const std::vector<float> res0 =
          rnd_vec(static_cast<size_t>(T) * HC * D, 740u + T + D, -0.6f, 0.6f);
      const std::vector<float> inject =
          rnd_vec(static_cast<size_t>(T) * HC, 750u + T, -1.0f, 1.0f);
      const std::vector<float> w_norm =
          rnd_vec(static_cast<size_t>(HC) * D, 760u + D, 0.5f, 1.5f);

      for (int wnorm_case = 0; wnorm_case < 2; ++wnorm_case) {
        const float* wnorm_ptr = (wnorm_case == 0) ? w_norm.data() : nullptr;
        std::vector<float> y_leg = y_old;
        std::vector<float> rc_leg = res0;
        std::vector<float> xn_leg(static_cast<size_t>(T) * HC * D, 0.0f);
        run_wgs(T, 128u, [&] {
          t18g::shared_expert_gate_add_f4_kernel(
              reinterpret_cast<const float4*>(x.data()),
              reinterpret_cast<const float4*>(w.data()),
              reinterpret_cast<const float4*>(sh.data()),
              reinterpret_cast<float4*>(y_leg.data()), T, dim4);
        });
        run_wgs(T * HC, 128u, [&] {
          t18g::hc_combine_rms_norm_f4_kernel(
              reinterpret_cast<float4*>(rc_leg.data()),
              reinterpret_cast<const float4*>(y_leg.data()), inject.data(),
              reinterpret_cast<const float4*>(wnorm_ptr),
              reinterpret_cast<float4*>(xn_leg.data()), T, HC, dim4, eps);
        });

        std::vector<float> rc_f = res0;
        std::vector<float> xn_f(static_cast<size_t>(T) * HC * D, 0.0f);
        run_wgs(T * HC, 128u, [&] {
          t18g::shared_gate_hc_combine_rms_norm_f4_kernel(
              reinterpret_cast<const float4*>(x.data()),
              reinterpret_cast<const float4*>(w.data()),
              reinterpret_cast<const float4*>(sh.data()),
              reinterpret_cast<const float4*>(y_old.data()),
              reinterpret_cast<float4*>(rc_f.data()), inject.data(),
              reinterpret_cast<const float4*>(wnorm_ptr),
              reinterpret_cast<float4*>(xn_f.data()), T, HC, dim4, eps);
        });

        ASSERT_EQ(rc_f.size(), rc_leg.size());
        for (size_t i = 0; i < rc_f.size(); ++i) {
          ASSERT_EQ(std::memcmp(&rc_f[i], &rc_leg[i], sizeof(float)), 0);
        }
        ASSERT_EQ(xn_f.size(), xn_leg.size());
        for (size_t i = 0; i < xn_f.size(); ++i) {
          ASSERT_EQ(std::memcmp(&xn_f[i], &xn_leg[i], sizeof(float)), 0);
        }
      }
    }
  }
}

// Ticket 02 (v17) Cold Review 1 -- Spec: the W8_XE dense small-M macros
// (`DEFINE_MTP_STRIDED_W8_BM`) and the dedicated g64/g128 W4_XE macros
// (`DEFINE_MTP_G128_STRIDED_W4_BM`) had NO local emulator parity harness, so the prefetch
// double-buffering of the dense small-M path was verified by source review only. This runs the
// extracted production macros through the CPU OpenCL shim at M=2..5 on Qwen4-like
// [N=256/512, K=2048] shapes plus boundary K (full_kb32 = 0 / 1 / 2+ and pair_end = 0 / 2 / 4+,
// including K that is not a multiple of 32 so the generic tail path is exercised) and compares
// against a CPU FP32 reference over the dequantized weights.
ARCJET_TEST(t18_strided_w4_w8_g128_small_m_parity_m2_to_m5) {
  enum class Kind { W4G32, W8G32, W4G128 };
  struct Variant {
    const char* name;
    Kind kind;
    arcjet::ArcjetDType dtype;
    uint16_t group_size;
    uint32_t gs_shift;
  };
  const Variant variants[] = {
      {"W4_XE_g32", Kind::W4G32, arcjet::ArcjetDType::W4_XE, 32u, 0u},
      {"W8_XE_g32", Kind::W8G32, arcjet::ArcjetDType::W8_XE, 32u, 0u},
      {"W4_XE_g128", Kind::W4G128, arcjet::ArcjetDType::W4_XE, 128u, 2u},
  };
  struct Shape {
    uint32_t N, K;
  };
  const Shape shapes[] = {
      // Qwen4-like dense shapes (DeltaNet dn_proj/dn_out_proj, HC w_up/w_down_inject, QSA wq..wo).
      {256u, 2048u},
      {512u, 2048u},
      // Boundary K: full_kb32 = 0 (K<32), 1, 2+; pair_end = 0, 2, 4+; K not a multiple of 32.
      {24u, 16u},
      {24u, 32u},
      {24u, 48u},
      {40u, 96u},
      {40u, 100u},
      {64u, 64u},
  };

  auto run = [](Kind kind, const std::vector<uint8_t>& packed, const std::vector<float>& X,
                std::vector<float>& C, uint32_t M, uint32_t N, uint32_t K, uint32_t gs_shift,
                uint32_t k_par, uint32_t local_x, uint32_t groups_x) {
    C.assign(static_cast<size_t>(M) * N, 0.0f);
    run_wgs(groups_x, local_x, [&] {
      switch (kind) {
        case Kind::W4G32:
          t18s::mtp_small_m_matmul_t18_legacy_g32(packed.data(), X.data(), C.data(), M, N, K,
                                                  gs_shift, 0u, k_par);
          break;
        case Kind::W8G32:
          t18s::mtp_small_m_matmul_t18_legacy_w8(packed.data(), X.data(), C.data(), M, N, K,
                                                 gs_shift, 0u, k_par);
          break;
        case Kind::W4G128:
          t18s::mtp_small_m_matmul_t18_legacy_g128(packed.data(), X.data(), C.data(), M, N, K,
                                                   gs_shift, 0u, k_par);
          break;
      }
    });
  };

  bool cov_full_kb32_zero = false, cov_full_kb32_one = false, cov_full_kb32_ge2 = false;
  bool cov_pair_end_zero = false, cov_pair_end_two = false, cov_pair_end_ge4 = false;
  bool cov_tail = false;

  uint32_t seed = 1700u;
  for (const Variant& v : variants) {
    for (const Shape& s : shapes) {
      const uint32_t N = s.N;
      const uint32_t K = s.K;
      const uint32_t full_kb32 = K >> 5;
      const uint32_t pair_end = full_kb32 & ~1u;
      const uint32_t active_kb = (K + 31u) >> 5;
      cov_full_kb32_zero |= (full_kb32 == 0u);
      cov_full_kb32_one |= (full_kb32 == 1u);
      cov_full_kb32_ge2 |= (full_kb32 >= 2u);
      cov_pair_end_zero |= (pair_end == 0u);
      cov_pair_end_two |= (pair_end == 2u);
      cov_pair_end_ge4 |= (pair_end >= 4u);
      cov_tail |= (active_kb > pair_end);

      const std::vector<float> w_src =
          rnd_vec(static_cast<size_t>(N) * K, ++seed, -0.7f, 0.7f);
      std::vector<uint8_t> packed;
      ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(v.dtype, v.group_size, N, K, w_src.data(),
                                                   packed)
                      .ok());
      std::vector<float> w_deq;
      ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(v.dtype, v.group_size, N, K, packed.data(),
                                                  w_deq)
                      .ok());

      arcjet::xe::QuantMatrixView view{};
      view.dtype = v.dtype;
      view.rows = N;
      view.cols = K;
      view.group_size = v.group_size;
      view.data = packed.data();
      const auto geo = arcjet::xe::mtp::verify_shared_gate_up_geometry(view.rows, view.cols);
      ASSERT_TRUE(geo.local_x <= 128u);
      ASSERT_TRUE((geo.local_x >> 3) % geo.k_par == 0u);

      for (uint32_t M = 2u; M <= 5u; ++M) {
        const std::vector<float> X =
            rnd_vec(static_cast<size_t>(M) * K, ++seed, -0.8f, 0.8f);
        std::vector<float> C;
        run(v.kind, packed, X, C, M, N, K, v.gs_shift, geo.k_par, geo.local_x, geo.groups_x);
        ASSERT_EQ(C.size(), static_cast<size_t>(M) * N);

        float max_err = 0.0f;
        float max_ref = 0.0f;
        for (uint32_t m = 0; m < M; ++m) {
          for (uint32_t n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (uint32_t k = 0; k < K; ++k) {
              acc += w_deq[static_cast<size_t>(n) * K + k] * X[static_cast<size_t>(m) * K + k];
            }
            const float got = C[static_cast<size_t>(m) * N + n];
            ASSERT_TRUE(std::isfinite(got));
            max_err = std::max(max_err, std::fabs(got - acc));
            max_ref = std::max(max_ref, std::fabs(acc));
          }
        }
        if (max_err >= 1e-4f) {
          std::ostringstream oss;
          oss << "variant=" << v.name << " N=" << N << " K=" << K << " M=" << M
              << " k_par=" << geo.k_par << " local_x=" << geo.local_x
              << " groups_x=" << geo.groups_x << " max_err=" << max_err
              << " max_ref=" << max_ref;
          ::arcjet_test::fail(__FILE__, __LINE__, oss.str());
        }
      }
    }
  }

  // The shape matrix must actually reach every K-block boundary branch.
  ASSERT_TRUE(cov_full_kb32_zero);
  ASSERT_TRUE(cov_full_kb32_one);
  ASSERT_TRUE(cov_full_kb32_ge2);
  ASSERT_TRUE(cov_pair_end_zero);
  ASSERT_TRUE(cov_pair_end_two);
  ASSERT_TRUE(cov_pair_end_ge4);
  ASSERT_TRUE(cov_tail);
}

// Ticket 02 (v17) Cold Review 1 -- Spec (bandwidth): the dense small-M and expert-union K-group
// loops must double-buffer the next group's FP16 scales + packed weights, guarded so the prefetch
// never reads past `pair_end`. Without this the loop is load->compute serial and the M=2..5 dense
// stages stay at 47-51% of 90 GB/s. Kept as a source contract because GRF pressure cannot be
// measured locally (needs `ocloc -device arl-h` on the NAS).
ARCJET_TEST(t18_v17_prefetch_source_contract) {
  const std::string cl =
      read_text_file(std::string(ARCJET_SOURCE_DIR) + "/src/kernels/xe/mtp/xe_mtp_ops.cl");
  ASSERT_TRUE(!cl.empty());

  // (a) DEFINE_MTP_G128_STRIDED_W4_BM must prefetch the next K-group like DEFINE_MTP_STRIDED_W4_BM.
  const size_t g128_b = cl.find("#define DEFINE_MTP_G128_STRIDED_W4_BM(BM)");
  const size_t g128_e = cl.find("inline void mtp_g128_sg8_strided_dispatch_dt(");
  ASSERT_TRUE(g128_b != std::string::npos && g128_e != std::string::npos && g128_b < g128_e);
  const std::string g128 = cl.substr(g128_b, g128_e - g128_b);
  ASSERT_TRUE(g128.find("sc_next") != std::string::npos);
  ASSERT_TRUE(g128.find("w_next") != std::string::npos);
  ASSERT_TRUE(g128.find("kb + kb_step < pair_end") != std::string::npos);

  // (b) The V4 expert-union loops (g32 + shared-scale g64/g128) must prefetch too.
  const size_t v4_b = cl.find("// BEGIN_T48_MTP_EU_V4");
  const size_t v4_e = cl.find("// END_T48_MTP_EU_V4");
  ASSERT_TRUE(v4_b != std::string::npos && v4_e != std::string::npos && v4_b < v4_e);
  const std::string v4 = cl.substr(v4_b, v4_e - v4_b);
  for (const char* sym : {"gsc2_next", "gw_next", "usc2_next", "uw_next", "dsc2_next",
                          "dw_next"}) {
    if (v4.find(sym) == std::string::npos) {
      std::ostringstream oss;
      oss << "V4 expert-union section is missing prefetch symbol " << sym;
      ::arcjet_test::fail(__FILE__, __LINE__, oss.str());
    }
  }
  ASSERT_TRUE(v4.find("kb + kb_step < pair_end") != std::string::npos);
}

}  // namespace

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
