#include "test_harness.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "arcjet/format.h"
#include "arcjet/repack_xe.h"
#include "arcjet/xe_dispatch.h"

#include "cl_cpu_shim.h"

namespace {

inline float fp16_bits_to_f32_host(uint16_t h) noexcept {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp_bits = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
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

}  // namespace

// ============================================================================
// CPU-emulation namespace for Ticket 20 decode MoE shared/router fusion kernels
// Compiled from the REAL production xe_gemv_opt.cl text (gemv_t20.inc).
// ============================================================================
namespace t20_emu {

using uchar = uint8_t;
using ushort = uint16_t;
using std::exp;

struct uchar4 {
  uchar x, y, z, w;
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
struct half4 {
  float x, y, z, w;
};

inline uint g_local_size = 8u;
inline uint g_sg_size = 8u;
inline thread_local uint tl_wg_y = 0u;
inline thread_local uint tl_num_groups = 1u;

inline uint get_group_id(int dim) noexcept {
  return (dim == 1) ? tl_wg_y : cl_cpu::tl_wg;
}
inline uint get_num_groups(int) noexcept { return tl_num_groups; }
inline uint get_local_id(int) noexcept { return cl_cpu::tl_lane; }
inline uint get_local_size(int) noexcept { return g_local_size; }
inline uint get_global_id(int) noexcept { return cl_cpu::tl_gid; }
inline uint get_sub_group_id() noexcept {
  return (g_sg_size == 16u) ? (cl_cpu::tl_lane >> 4) : (cl_cpu::tl_lane >> 3);
}
inline uint get_sub_group_local_id() noexcept {
  return (g_sg_size == 16u) ? (cl_cpu::tl_lane & 15u) : (cl_cpu::tl_lane & 7u);
}
inline void barrier(int) { cl_cpu::g_barrier->wait(); }
inline uint min(uint a, uint b) noexcept { return (a < b) ? a : b; }

inline float u16_to_f32(ushort h) noexcept { return fp16_bits_to_f32_host(h); }
inline float decode_w4_sw_scale(ushort sw) noexcept {
  return u16_to_f32(static_cast<ushort>((sw & 0x0FFFu) << 3));
}
inline float decode_w4_sw_zero(ushort sw) noexcept {
  return static_cast<float>(sw >> 12);
}
inline void decode_w4_scale_and_zp(ushort sw,
                                   const ushort* p3_ptr,
                                   ulong p3_idx,
                                   uint has_zp,
                                   float* sc_out,
                                   float* zp_out) noexcept {
  if (has_zp == 2u) {
    const float sc = decode_w4_sw_scale(sw);
    *sc_out = sc;
    *zp_out = sc * decode_w4_sw_zero(sw);
  } else {
    const float sc = u16_to_f32(sw);
    *sc_out = sc;
    *zp_out = (has_zp != 0u) ? u16_to_f32(p3_ptr[p3_idx]) : 0.0f;
  }
}
inline float4 operator+(float4 a, float4 b) noexcept {
  return {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w};
}
inline float dot(float4 a, float4 b) noexcept {
  return (a.x * b.x + a.y * b.y) + (a.z * b.z + a.w * b.w);
}
inline float sum_f4(float4 v) noexcept { return (v.x + v.y) + (v.z + v.w); }
inline uchar4 as_uchar4(uint u) noexcept {
  return {static_cast<uchar>(u & 0xFFu), static_cast<uchar>((u >> 8) & 0xFFu),
          static_cast<uchar>((u >> 16) & 0xFFu), static_cast<uchar>((u >> 24) & 0xFFu)};
}
inline float4 convert_float4(uchar4 v) noexcept {
  return {static_cast<float>(v.x), static_cast<float>(v.y), static_cast<float>(v.z),
          static_cast<float>(v.w)};
}
inline half4 convert_half4(uchar4 v) noexcept {
  // Nibbles are 0..15, exactly representable in FP16 -> same values in FP32.
  return {static_cast<float>(v.x), static_cast<float>(v.y), static_cast<float>(v.z),
          static_cast<float>(v.w)};
}
inline float dot_h4_f32(half4 a, float4 b) noexcept {
  return (a.x * b.x + a.y * b.y) + (a.z * b.z + a.w * b.w);
}
inline float dot_nib8_u4_f16(uint wu, float4 xa, float4 xb) noexcept {
  const half4 q_even = convert_half4(as_uchar4(wu & 0x0F0F0F0Fu));
  const half4 q_odd = convert_half4(as_uchar4((wu >> 4) & 0x0F0F0F0Fu));
  const float4 x_even = {xa.x, xa.z, xb.x, xb.z};
  const float4 x_odd = {xa.y, xa.w, xb.y, xb.w};
  return dot_h4_f32(q_even, x_even) + dot_h4_f32(q_odd, x_odd);
}

inline float4 OPT_LOAD_X4(const float4* base, int imm_off) noexcept { return base[imm_off]; }
inline float OPT_LOAD_F32(const float* p) noexcept { return *p; }
inline uint OPT_LOAD_U32(const uint* p) noexcept { return *p; }

inline ushort2 intel_sub_group_block_read_us2(const ushort* base) noexcept {
  const uint lane = get_sub_group_local_id();
  return {base[lane], base[8u + lane]};
}
inline uint4 intel_sub_group_block_read4(const uint* base) noexcept {
  const uint lane = get_sub_group_local_id();
  return {base[lane], base[8u + lane], base[16u + lane], base[24u + lane]};
}
inline uint8 intel_sub_group_block_read8(const uint* base) noexcept {
  const uint lane = get_sub_group_local_id();
  return {base[lane], base[8u + lane], base[16u + lane], base[24u + lane],
          base[32u + lane], base[40u + lane], base[48u + lane], base[56u + lane]};
}

inline void opt_write_y(float* y, uint n, float val, float alpha, float beta) noexcept {
  if (beta == 0.0f) {
    y[n] = alpha * val;
  } else {
    y[n] = std::fma(alpha, val, beta * y[n]);
  }
}

inline const uchar* opt_select_weight_ptr(const uchar* W_base,
                                          const uint* expert_ids,
                                          uint slot_idx,
                                          ulong expert_stride_bytes) noexcept {
  if (expert_ids == 0) return W_base;
  return W_base + static_cast<ulong>(OPT_LOAD_U32(expert_ids + slot_idx)) * expert_stride_bytes;
}

#define __restrict__
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-pragmas"
#endif
#include "gemv_t20.inc"
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
#undef __restrict__

}  // namespace t20_emu

namespace {

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
  double dot_ab = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    dot_ab += static_cast<double>(a[i]) * b[i];
    na += static_cast<double>(a[i]) * a[i];
    nb += static_cast<double>(b[i]) * b[i];
  }
  if (na == 0.0 || nb == 0.0) return 1.0;
  return dot_ab / (std::sqrt(na) * std::sqrt(nb));
}

bool bit_equal(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) return false;
  return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

std::vector<float> run_kpar_w4(const std::vector<uint8_t>& W,
                               const std::vector<float>& x,
                               uint32_t N,
                               uint32_t K,
                               uint32_t gs_shift,
                               uint32_t k_par,
                               uint32_t local_x,
                               uint32_t groups_x) {
  std::vector<float> y(N, 0.0f);
  t20_emu::g_local_size = local_x;
  t20_emu::g_sg_size = 8u;
  cl_cpu::launch_work_groups(groups_x, local_x, [&]() {
    t20_emu::gemv_sg8_kpar_w4_xe_v2(W.data(), x.data(), y.data(), N, K, gs_shift, 0u, k_par,
                                    1.0f, 0.0f);
  });
  return y;
}

std::vector<float> run_dual_w4(const std::vector<uint8_t>& Wg,
                               const std::vector<uint8_t>& Wu,
                               const std::vector<float>& x,
                               uint32_t N,
                               uint32_t K,
                               uint32_t gs_shift,
                               uint32_t k_par,
                               uint32_t local_x,
                               uint32_t groups_x) {
  std::vector<float> act(N, 0.0f);
  t20_emu::g_local_size = local_x;
  t20_emu::g_sg_size = 8u;
  cl_cpu::launch_work_groups(groups_x, local_x, [&]() {
    t20_emu::gemv_sg8_kpar_w4_xe_gate_up_swiglu_v2(Wg.data(), Wu.data(), x.data(), act.data(), N,
                                                   K, gs_shift, 0u, k_par);
  });
  return act;
}

std::vector<float> run_router_legacy(const std::vector<float>& W,
                                     const std::vector<float>& x,
                                     uint32_t N,
                                     uint32_t K,
                                     uint32_t split_k,
                                     float alpha,
                                     float beta,
                                     const std::vector<float>& y_init) {
  std::vector<float> partials(static_cast<size_t>(split_k) * N, 0.0f);
  const uint32_t local_x = (N <= 128u) ? 32u : 64u;
  const uint32_t rows_per_wg = local_x >> 4;
  const uint32_t groups_x = (N + rows_per_wg - 1u) / rows_per_wg;
  t20_emu::g_local_size = local_x;
  t20_emu::g_sg_size = 16u;
  for (uint32_t ks = 0; ks < split_k; ++ks) {
    cl_cpu::launch_work_groups(groups_x, local_x, [&]() {
      t20_emu::tl_wg_y = ks;
      t20_emu::tl_num_groups = split_k;
      t20_emu::gemv_sg16_fp32(reinterpret_cast<const uint8_t*>(W.data()), x.data(),
                              partials.data(), nullptr, 0u, 0ull, N, K, 0u, 0u, alpha, beta);
    });
  }
  std::vector<float> y = y_init;
  cl_cpu::launch_global_ids(N, [&]() {
    t20_emu::gemv_splitk_reduce_f32(partials.data(), y.data(), N, split_k, alpha, beta);
  });
  return y;
}

std::vector<float> run_router_kpar(const std::vector<float>& W,
                                   const std::vector<float>& x,
                                   uint32_t N,
                                   uint32_t K,
                                   uint32_t split_k,
                                   float alpha,
                                   float beta,
                                   const std::vector<float>& y_init) {
  std::vector<float> y = y_init;
  const uint32_t nb_per_wg = std::max<uint32_t>(1u, 16u / split_k);
  const uint32_t local_x = nb_per_wg * split_k * 16u;
  const uint32_t groups_x = (N + nb_per_wg - 1u) / nb_per_wg;
  t20_emu::g_local_size = local_x;
  t20_emu::g_sg_size = 16u;
  cl_cpu::launch_work_groups(groups_x, local_x, [&]() {
    t20_emu::gemv_sg16_fp32_kpar(reinterpret_cast<const uint8_t*>(W.data()), x.data(),
                                 y.data(), nullptr, 0u, 0ull, N, K, 0u, 0u, split_k, alpha, beta);
  });
  return y;
}

}  // namespace

ARCJET_TEST(t20_shared_gate_up_swiglu_bit_identical_cl_emu) {
  struct Case {
    uint32_t N, K, gs, k_par, local_x, groups;
    uint32_t seed;
  };
  // Production-shape (512x2048 W4 g32, k_par=16) plus g128 and g32 small cases.
  const Case cases[] = {
      {512u, 2048u, 32u, 16u, 128u, 64u, 2001u},
      {64u, 256u, 128u, 2u, 16u, 8u, 2002u},
      {64u, 256u, 32u, 2u, 16u, 8u, 2003u},
  };
  for (const auto& c : cases) {
    std::mt19937 rng(c.seed);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
    std::vector<float> Wg_f32(static_cast<size_t>(c.N) * c.K);
    std::vector<float> Wu_f32(static_cast<size_t>(c.N) * c.K);
    std::vector<float> x(c.K);
    for (auto& v : Wg_f32) v = dist(rng);
    for (auto& v : Wu_f32) v = dist(rng);
    for (auto& v : x) v = dist(rng);

    std::vector<uint8_t> Wg, Wu;
    std::vector<float> Wg_deq, Wu_deq;
    ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W4_XE, c.gs, c.N, c.K,
                                                 Wg_f32.data(), Wg)
                    .ok());
    ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W4_XE, c.gs, c.N, c.K,
                                                 Wu_f32.data(), Wu)
                    .ok());
    ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, c.gs, c.N, c.K,
                                                Wg.data(), Wg_deq)
                    .ok());
    ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, c.gs, c.N, c.K,
                                                Wu.data(), Wu_deq)
                    .ok());
    const uint32_t gs_shift = (c.gs == 128u) ? 2u : 0u;

    // Legacy 2-launch path: gemv_sg8_kpar_w4_xe_v2(gate) + (up) + silu_f(g)*u.
    const std::vector<float> y_gate =
        run_kpar_w4(Wg, x, c.N, c.K, gs_shift, c.k_par, c.local_x, c.groups);
    const std::vector<float> y_up =
        run_kpar_w4(Wu, x, c.N, c.K, gs_shift, c.k_par, c.local_x, c.groups);
    std::vector<float> act_ref(c.N, 0.0f);
    for (uint32_t n = 0; n < c.N; ++n) {
      const float g = y_gate[n];
      const float g_sig = 1.0f / (1.0f + std::exp(-g));
      act_ref[n] = (g * g_sig) * y_up[n];
    }

    // Fused single-launch path must be bit-identical.
    const std::vector<float> act_got =
        run_dual_w4(Wg, Wu, x, c.N, c.K, gs_shift, c.k_par, c.local_x, c.groups);
    ASSERT_TRUE(bit_equal(act_got, act_ref));

    // F32 dequant reference sanity (cosine parity, same threshold as rb4/kpar tests).
    std::vector<float> act_f32(c.N, 0.0f);
    for (uint32_t n = 0; n < c.N; ++n) {
      float g = 0.0f, u = 0.0f;
      for (uint32_t k = 0; k < c.K; ++k) {
        g += Wg_deq[static_cast<size_t>(n) * c.K + k] * x[k];
        u += Wu_deq[static_cast<size_t>(n) * c.K + k] * x[k];
      }
      act_f32[n] = (g / (1.0f + std::exp(-g))) * u;
    }
    ASSERT_TRUE(cosine_sim(act_got, act_f32) >= 0.9999);
  }
}

ARCJET_TEST(t20_router_fp32_kpar_bit_identical_cl_emu) {
  struct Case {
    uint32_t N, K, split_k;
    float alpha, beta;
    bool nonzero_y;
    uint32_t seed;
  };
  // Production router shape (256x2048, split_k=4) and a K%4 != 0 tail case with alpha/beta.
  const Case cases[] = {
      {256u, 2048u, 4u, 1.0f, 0.0f, false, 2101u},
      {128u, 1030u, 4u, 0.5f, 0.25f, true, 2102u},
  };
  for (const auto& c : cases) {
    std::mt19937 rng(c.seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> W(static_cast<size_t>(c.N) * c.K);
    std::vector<float> x(c.K);
    std::vector<float> y_init(c.N, 0.0f);
    for (auto& v : W) v = dist(rng);
    for (auto& v : x) v = dist(rng);
    if (c.nonzero_y) {
      for (auto& v : y_init) v = dist(rng);
    }

    const std::vector<float> y_legacy =
        run_router_legacy(W, x, c.N, c.K, c.split_k, c.alpha, c.beta, y_init);
    const std::vector<float> y_kpar =
        run_router_kpar(W, x, c.N, c.K, c.split_k, c.alpha, c.beta, y_init);
    ASSERT_TRUE(bit_equal(y_kpar, y_legacy));

    // CPU reference sanity: |y_new - (alpha*W@x + beta*y_init)| small.
    float max_err = 0.0f;
    float max_ref = 1.0f;
    for (uint32_t n = 0; n < c.N; ++n) {
      double acc = 0.0;
      for (uint32_t k = 0; k < c.K; ++k) {
        acc += static_cast<double>(W[static_cast<size_t>(n) * c.K + k]) * x[k];
      }
      const double ref = static_cast<double>(c.alpha) * acc +
                         static_cast<double>(c.beta) * y_init[n];
      max_err = std::max(max_err, static_cast<float>(std::fabs(y_kpar[n] - ref)));
      max_ref = std::max(max_ref, static_cast<float>(std::fabs(ref)));
    }
    ASSERT_TRUE(max_err <= 2e-4f * max_ref);
  }
}

ARCJET_TEST(t20_decode_moe_fusion_env_and_support_contract) {
  using arcjet::ArcjetDType;
  using arcjet::xe::QuantMatrixView;
  ::unsetenv("ARCJET_DECODE_MOE_FUSION");
  ::unsetenv("ARCJET_W4_OPT_V2");
  ASSERT_TRUE(!arcjet::xe::gemv::decode_moe_fusion_enabled());

  uint8_t dummy = 0;
  QuantMatrixView gate{};
  gate.data = &dummy;
  gate.dtype = ArcjetDType::W4_XE;
  gate.rows = 512u;
  gate.cols = 2048u;
  gate.group_size = 32u;
  gate.has_zero_point = false;
  QuantMatrixView up = gate;
  ASSERT_TRUE(!arcjet::xe::gemv::dense_gate_up_swiglu_supported(gate, up));

  ::setenv("ARCJET_DECODE_MOE_FUSION", "1", 1);
  ASSERT_TRUE(arcjet::xe::gemv::decode_moe_fusion_enabled());
  ASSERT_TRUE(arcjet::xe::gemv::dense_gate_up_swiglu_supported(gate, up));
  ::setenv("ARCJET_DECODE_MOE_FUSION", "0", 1);
  ASSERT_TRUE(!arcjet::xe::gemv::decode_moe_fusion_enabled());
  ASSERT_TRUE(!arcjet::xe::gemv::dense_gate_up_swiglu_supported(gate, up));
  ::setenv("ARCJET_DECODE_MOE_FUSION", "1", 1);
  ASSERT_TRUE(arcjet::xe::gemv::decode_moe_fusion_enabled());
  ASSERT_TRUE(arcjet::xe::gemv::dense_gate_up_swiglu_supported(gate, up));

  ::setenv("ARCJET_W4_OPT_V2", "0", 1);
  ASSERT_TRUE(!arcjet::xe::gemv::dense_gate_up_swiglu_supported(gate, up));
  ::unsetenv("ARCJET_W4_OPT_V2");

  QuantMatrixView bad = up;
  bad.rows = 256u;
  ASSERT_TRUE(!arcjet::xe::gemv::dense_gate_up_swiglu_supported(gate, bad));
  bad = up;
  bad.cols = 128u;  // active_kb=4 < 8 -> plan k_par=1
  ASSERT_TRUE(!arcjet::xe::gemv::dense_gate_up_swiglu_supported(gate, bad));
  bad = up;
  bad.rows = 8192u;  // nb_cnt=1024 -> plan k_par=1
  ASSERT_TRUE(!arcjet::xe::gemv::dense_gate_up_swiglu_supported(gate, bad));
  bad = up;
  bad.dtype = ArcjetDType::W8_XE;
  ASSERT_TRUE(!arcjet::xe::gemv::dense_gate_up_swiglu_supported(gate, bad));
  bad = up;
  bad.group_size = 128u;
  ASSERT_TRUE(!arcjet::xe::gemv::dense_gate_up_swiglu_supported(gate, bad));
  bad = up;
  bad.expert_stride_bytes = 1024u;
  ASSERT_TRUE(!arcjet::xe::gemv::dense_gate_up_swiglu_supported(gate, bad));
  bad = gate;
  bad.expert_stride_bytes = 1024u;
  ASSERT_TRUE(!arcjet::xe::gemv::dense_gate_up_swiglu_supported(bad, up));

  // GPU-disabled host build rejects the launch cleanly; GPU build rejects null args.
  arcjet::xe::XeExecContext exec{};
  auto res = arcjet::xe::gemv::dense_gate_up_swiglu_f32(exec, gate, up, nullptr, nullptr);
  ASSERT_TRUE(!res.ok());
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
