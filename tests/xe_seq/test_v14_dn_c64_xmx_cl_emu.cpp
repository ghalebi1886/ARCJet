// Ticket 49 (Pillar 4) -- host multi-threaded OpenCL-C-as-C++ execution of the PRODUCTION
// v1.4 `fla` unfused 4-kernel `C=64` XMX (`dpas.8x8x16`) WY Gated DeltaNet pipeline:
//   1. deltanet_chunk64_kkt_xmx_kernel
//   2. deltanet_chunk64_solve_tril_kernel
//   3. deltanet_chunk64_wy_xmx_kernel
//   4. deltanet_chunk64_h_and_o_xmx_kernel (raw & fused RMSNorm + gate(z) epilogue)
// Verified against `arcjet::cpu::deltanet_recurrent` across exact multiples (T=64),
// multi-chunk non-multiples (T=137, tail T%64 != 0), and strong decay regimes.

#include "test_harness.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "arcjet/cpu_ops.h"
#include "cl_xmx_cpu_shim.h"

using std::log1p;
inline float sigmoid_f(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float softplus_f(float x) { return (x > 20.0f) ? x : log1p(exp(x)); }

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-pragmas"
#endif
#include "dn_prep_gates_kernel.inc"
#include "dn_chunk_t39_kernels.inc"
#if defined(__clang__)
#pragma clang diagnostic pop
#endif

namespace {

std::vector<float> rand_f32(size_t n, uint32_t seed, float lo = -0.35f, float hi = 0.35f) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<float> v(n);
  for (auto& x : v) x = dist(rng);
  return v;
}

void run_c64_pipeline_and_compare(uint32_t T, bool fuse_norm, bool use_sigmoid, uint32_t seed) {
  constexpr uint32_t HK = 1u, DK = 128u, HV = 2u, DV = 128u, KSIZE = 4u;
  constexpr uint32_t KDIM = HK * DK;
  constexpr uint32_t VDIM = HV * DV;
  constexpr uint32_t CCH = 2u * KDIM + VDIM;
  constexpr uint32_t QKVZ_STRIDE = CCH + VDIM;
  constexpr uint32_t BA_STRIDE = 2u * HV;
  constexpr float EPS = 1e-6f;

  const auto qkvz = rand_f32(static_cast<size_t>(T) * QKVZ_STRIDE, seed + 1u, -0.35f, 0.35f);
  const auto ba = rand_f32(static_cast<size_t>(T) * BA_STRIDE, seed + 2u, -0.5f, 0.5f);
  const auto w_conv = rand_f32(static_cast<size_t>(CCH) * KSIZE, seed + 3u, -0.25f, 0.25f);
  const auto dt_bias = rand_f32(HV, seed + 4u, -0.6f, 0.1f);
  const auto ssm_a = rand_f32(HV, seed + 5u, -0.4f, -0.05f);
  const auto ssm_norm = rand_f32(DV, seed + 6u, 0.7f, 1.3f);
  const auto init_conv = rand_f32(3u * CCH, seed + 7u, -0.2f, 0.2f);
  const auto init_ssm = rand_f32(static_cast<size_t>(HV) * DK * DV, seed + 8u, -0.08f, 0.08f);

  // 1. Exact CPU FP32 oracle
  std::vector<float> conv_ref = init_conv;
  std::vector<float> ssm_ref = init_ssm;
  std::vector<float> out_ref(static_cast<size_t>(T) * VDIM, 0.0f);
  {
    std::vector<float> qkv_dense(static_cast<size_t>(T) * CCH);
    for (uint32_t t = 0; t < T; ++t) {
      std::memcpy(qkv_dense.data() + static_cast<size_t>(t) * CCH,
                  qkvz.data() + static_cast<size_t>(t) * QKVZ_STRIDE, CCH * sizeof(float));
    }
    std::vector<float> conv_silu(static_cast<size_t>(T) * CCH);
    size_t conv_pos_ref = 0u;
    arcjet::cpu::causal_conv1d_silu(qkv_dense.data(), w_conv.data(), conv_silu.data(),
                                    conv_ref.data(), conv_pos_ref, T, CCH, KSIZE);

    std::vector<float> q(static_cast<size_t>(T) * KDIM);
    std::vector<float> k(static_cast<size_t>(T) * KDIM);
    std::vector<float> v(static_cast<size_t>(T) * VDIM);
    for (uint32_t t = 0; t < T; ++t) {
      const float* row = conv_silu.data() + static_cast<size_t>(t) * CCH;
      arcjet::cpu::gdn_l2_norm(row, q.data() + static_cast<size_t>(t) * KDIM, HK, DK, EPS);
      arcjet::cpu::gdn_l2_norm(row + KDIM, k.data() + static_cast<size_t>(t) * KDIM, HK, DK, EPS);
      std::memcpy(v.data() + static_cast<size_t>(t) * VDIM, row + 2u * KDIM, VDIM * sizeof(float));
    }

    std::vector<float> gd(static_cast<size_t>(T) * HV);
    std::vector<float> beta(static_cast<size_t>(T) * HV);
    for (uint32_t t = 0; t < T; ++t) {
      const float* bar = ba.data() + static_cast<size_t>(t) * BA_STRIDE;
      for (uint32_t hv = 0; hv < HV; ++hv) {
        beta[t * HV + hv] = arcjet::cpu::sigmoid_f32(bar[hv]);
        const float x = bar[HV + hv] + dt_bias[hv];
        const float sp = (x > 20.0f) ? x : std::log1p(std::exp(x));
        gd[t * HV + hv] = sp * ssm_a[hv];
      }
    }

    std::vector<float> o_raw(static_cast<size_t>(T) * VDIM);
    std::vector<float> scr(DV, 0.0f);
    arcjet::cpu::deltanet_recurrent(q.data(), k.data(), v.data(), gd.data(), beta.data(),
                                    ssm_ref.data(), o_raw.data(), scr.data(), T, HK, DK, HV, DV);

    if (!fuse_norm) {
      out_ref = o_raw;
    } else {
      for (uint32_t t = 0; t < T; ++t) {
        const float* zr = qkvz.data() + static_cast<size_t>(t) * QKVZ_STRIDE + CCH;
        for (uint32_t hv = 0; hv < HV; ++hv) {
          float normed[DV];
          arcjet::cpu::rms_norm(o_raw.data() + (static_cast<size_t>(t) * HV + hv) * DV,
                                ssm_norm.data(), normed, DV, EPS);
          float* dst = out_ref.data() + (static_cast<size_t>(t) * HV + hv) * DV;
          for (uint32_t d = 0; d < DV; ++d) {
            const float zv = zr[hv * DV + d];
            const float gv = use_sigmoid ? arcjet::cpu::sigmoid_f32(zv) : arcjet::cpu::silu_f32(zv);
            dst[d] = normed[d] * gv;
          }
        }
      }
    }
  }

  // 2. Production 4-kernel C=64 XMX WY DeltaNet pipeline
  std::vector<float> conv_got = init_conv;
  std::vector<float> ssm_got = init_ssm;
  std::vector<float> out_got(static_cast<size_t>(T) * VDIM, -99.0f);
  std::vector<float> gd_c(static_cast<size_t>(T) * HV, 0.0f);
  std::vector<float> beta_c(static_cast<size_t>(T) * HV, 0.0f);
  std::vector<float> q_c(static_cast<size_t>(T) * KDIM, 0.0f);
  std::vector<float> k_c(static_cast<size_t>(T) * KDIM, 0.0f);
  std::vector<float> v_c(static_cast<size_t>(T) * VDIM, 0.0f);

  const uint32_t num_chunks = (T + 63u) / 64u;
  constexpr uint32_t DN64_F32_REC_SZ = 4480u;
  constexpr uint32_t DN64_F16_REC_SZ = 28672u;
  std::vector<float> ws_f32(static_cast<size_t>(num_chunks) * HV * DN64_F32_REC_SZ, 0.0f);
  std::vector<uint16_t> ws_f16(static_cast<size_t>(num_chunks) * HV * DN64_F16_REC_SZ, 0u);

  cl_xmx::launch_nd((HV + 15u) / 16u, T, 16u, 16u, [&] {
    deltanet_prep_gates_kernel(ba.data(), dt_bias.data(), ssm_a.data(), gd_c.data(), beta_c.data(),
                               nullptr, T, HV, 0u, HV, BA_STRIDE);
  });

  const uint32_t num_slices = 2u * HK + HV;
  const uint32_t num_tb = (T + 31u) / 32u;
  cl_xmx::launch_nd((num_slices * num_tb + 7u) / 8u, 1u, 128u, 16u, [&] {
    deltanet_conv_split_l2_prefill_kernel(
        reinterpret_cast<const float4*>(qkvz.data()), QKVZ_STRIDE / 4u, w_conv.data(), nullptr,
        reinterpret_cast<float4*>(conv_got.data()), 0u, reinterpret_cast<float4*>(q_c.data()),
        reinterpret_cast<float4*>(k_c.data()), reinterpret_cast<float4*>(v_c.data()), T, HK, HV,
        EPS);
  });

  // Kernel 1: KKT & QK XMX + causal decay A_f32, Mq_f16, misc_f32
  cl_xmx::launch_nd(num_chunks * HV, 1u, 128u, 8u, [&] {
    deltanet_chunk64_kkt_xmx_kernel(q_c.data(), k_c.data(), gd_c.data(), beta_c.data(),
                                    ws_f32.data(), ws_f16.data(), T, HK, HV);
  });

  // Kernel 2: 16x16 block-hierarchical exact FP32 solve_tril -> Tb_f16, Tg_f16
  cl_xmx::launch_nd(num_chunks * HV, 1u, 64u, 16u, [&] {
    deltanet_chunk64_solve_tril_kernel(ws_f32.data(), ws_f16.data(), num_chunks, HV);
  });

  // Kernel 3: XMX WY transform W_f16 = Tg @ K, U_f16 = Tb @ V
  cl_xmx::launch_nd(num_chunks * HV, 1u, 128u, 8u, [&] {
    deltanet_chunk64_wy_xmx_kernel(k_c.data(), v_c.data(), ws_f16.data(), T, HK, HV);
  });

  // Kernel 4: XMX sequential inter-chunk state H + output O (+ optional fused RMSNorm*gate(z))
  // 32 SIMD8 SGs (256 threads): k_half=0..1 x 16 V-tiles -> 64 GRFs for H (zero GRF spills!)
  cl_xmx::launch_nd(HV, 1u, 256u, 8u, [&] {
    deltanet_chunk64_h_and_o_xmx_kernel(q_c.data(), k_c.data(), ws_f32.data(), ws_f16.data(),
                                        ssm_got.data(), out_got.data(), T, HK, HV,
                                        fuse_norm ? ssm_norm.data() : nullptr,
                                        fuse_norm ? qkvz.data() : nullptr, CCH, QKVZ_STRIDE, EPS,
                                        use_sigmoid ? 1u : 0u, 0u);
  });

  double max_o_err = 0.0;
  for (size_t i = 0; i < out_ref.size(); ++i) {
    max_o_err = std::max(max_o_err, std::fabs(static_cast<double>(out_ref[i]) - out_got[i]));
  }
  double max_s_err = 0.0;
  for (size_t i = 0; i < ssm_ref.size(); ++i) {
    max_s_err = std::max(max_s_err, std::fabs(static_cast<double>(ssm_ref[i]) - ssm_got[i]));
  }
  ASSERT_TRUE(max_o_err <= 2e-3);
  ASSERT_TRUE(max_s_err <= 2e-3);
}

}  // namespace

ARCJET_TEST(v14_dn_c64_xmx_exact_chunk_raw) {
  run_c64_pipeline_and_compare(64u, false, false, 7000u);
}

ARCJET_TEST(v14_dn_c64_xmx_multi_chunk_tail_fused_norm_sigmoid_and_silu) {
  run_c64_pipeline_and_compare(137u, true, true, 7100u);
  run_c64_pipeline_and_compare(137u, true, false, 7200u);
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
