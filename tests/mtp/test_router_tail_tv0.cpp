// v3.0 Wave 2 Track W2-1 (Slice 2 — Prompt 2 Win (b)):
// Red->Green TDD tests for Token-Local Norm-Weighted Adaptive Top-K (`RouterTailPolicy`,
// `TV == 0.0`, `0` repack):
//   1. `include/arcjet/router_tail_policy.h` (`RouterTailConfig`, `ARCJET_MOE_TAIL_ENERGY_TAU`
//      default `0.0` bit-identical off, `k_kept >= 1`, `alpha* = 1 + C/A` with `alpha* == 1`
//      when `rho_out == 0`, and MSE optimality proof beating naive `1/(1 - delta)` renorm).
//   2. Bit-exact OpenCL kernel parity between `moe_router_topk_softmax_kernel` (`hc_and_norm.cl`),
//      `mtp_verify_router_topk_softmax_kernel` (`xe_mtp_ops.cl`), and `router_tail_apply_token`.
//   3. `TV == 0.0` (`uint32` bit-identical `M = 1` vs `M = 4` vs `T = 16`) & `exp_out[0] = NaN`
//      poison + `0xFFFFFFFFu` OOB safety across:
//        - `mtp_expert_union_build_kernel` + `mtp_eu_*_v4_v18` + `mtp_expert_union_reduce_kernel`
//        - `mtp_moe_build_expert_union_v18_kernel` + `xe_moe_w4_fused.cl`
//        - `moe_gate_up_w4_xe` + `moe_down_w4_xe` + `weighted_accum_f4_kernel`
//        - `moe_sort_histogram_and_tiles` + `moe_sort_scatter` + `moe_weighted_reduce_f32_vec4`

#include "test_harness.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include "arcjet/cpu_ops.h"
#include "arcjet/repack_xe.h"
#include "arcjet/router_tail_policy.h"
#include "arcjet/xe_dispatch.h"
#include "cl_xmx_cpu_shim.h"
#include "xe_gemm_i8.h"
#include "xe_moe_w4_fused.h"
#include "xe_mtp_dispatch.h"

#define restrict
#define reqd_work_group_size(x, y, z)
#define OPT_LOAD_U32(p) (*(p))
#define OPT_LOAD_F32(p) (*(p))
#define OPT_LOAD_X4(base, imm_off) ((base)[(imm_off)])

namespace {

[[maybe_unused]] inline float u16_to_f32(ushort h) noexcept {
  return static_cast<float>(as_half(h));
}
[[maybe_unused]] inline ulong soa_sg8_idx(uint nb, uint kg, uint num_kg, uint lane) noexcept {
  return (static_cast<ulong>(nb) * static_cast<ulong>(num_kg) + static_cast<ulong>(kg)) * 8ul +
         static_cast<ulong>(lane);
}
[[maybe_unused]] inline uint align_up_u32(uint v, uint a) noexcept {
  return ((v + a - 1u) / a) * a;
}
inline float dot(float4 a, float4 b) noexcept {
  return std::fma(a.x, b.x, std::fma(a.y, b.y, std::fma(a.z, b.z, a.w * b.w)));
}
inline float sum_f4(float4 v) noexcept { return (v.x + v.y) + (v.z + v.w); }
inline float opt_silu(float v) noexcept { return v / (1.0f + std::exp(-v)); }
}  // namespace

inline float2& operator+=(float2& a, float2 b) noexcept {
  a.x += b.x;
  a.y += b.y;
  return a;
}

namespace {

inline float dot_nib8_u4(uint wu, float4 xa, float4 xb) noexcept {
  const float4 qe = convert_float4(as_uchar4(wu & 0x0F0F0F0Fu));
  const float4 qo = convert_float4(as_uchar4((wu >> 4) & 0x0F0F0F0Fu));
  return dot(qe, float4(xa.x, xa.z, xb.x, xb.z)) + dot(qo, float4(xa.y, xa.w, xb.y, xb.w));
}

inline float eval_w4_dual_pair(uint8 w, float sc0, float sc1, const float4* x4, uint kb,
                               float acc) noexcept {
  const uint k4a = kb << 3;
  float4 xs = float4(0.0f);
  float qx = 0.0f;
  for (uint u = 0u; u < 4u; ++u) {
    const uint wu = (u == 0u) ? w.s0 : ((u == 1u) ? w.s1 : ((u == 2u) ? w.s2 : w.s3));
    const float4 xa = x4[k4a + u * 2u + 0u], xb = x4[k4a + u * 2u + 1u];
    xs += xa + xb;
    qx += dot_nib8_u4(wu, xa, xb);
  }
  acc = std::fma(sc0, std::fma(-8.0f, sum_f4(xs), qx), acc);
  const uint k4b = k4a + 8u;
  xs = float4(0.0f);
  qx = 0.0f;
  for (uint u = 0u; u < 4u; ++u) {
    const uint wu = (u == 0u) ? w.s4 : ((u == 1u) ? w.s5 : ((u == 2u) ? w.s6 : w.s7));
    const float4 xa = x4[k4b + u * 2u + 0u], xb = x4[k4b + u * 2u + 1u];
    xs += xa + xb;
    qx += dot_nib8_u4(wu, xa, xb);
  }
  return std::fma(sc1, std::fma(-8.0f, sum_f4(xs), qx), acc);
}

inline float eval_w4_dual_pair_zp(uint8 w, float sc0, float sc1, float zp0, float zp1,
                                  const float4* x4, uint kb, float acc) noexcept {
  const uint k4a = kb << 3;
  float4 xs = float4(0.0f);
  float qx = 0.0f;
  for (uint u = 0u; u < 4u; ++u) {
    const uint wu = (u == 0u) ? w.s0 : ((u == 1u) ? w.s1 : ((u == 2u) ? w.s2 : w.s3));
    const float4 xa = x4[k4a + u * 2u + 0u], xb = x4[k4a + u * 2u + 1u];
    xs += xa + xb;
    qx += dot_nib8_u4(wu, xa, xb);
  }
  acc = std::fma(sc0, qx, std::fma(-zp0, sum_f4(xs), acc));
  const uint k4b = k4a + 8u;
  xs = float4(0.0f);
  qx = 0.0f;
  for (uint u = 0u; u < 4u; ++u) {
    const uint wu = (u == 0u) ? w.s4 : ((u == 1u) ? w.s5 : ((u == 2u) ? w.s6 : w.s7));
    const float4 xa = x4[k4b + u * 2u + 0u], xb = x4[k4b + u * 2u + 1u];
    xs += xa + xb;
    qx += dot_nib8_u4(wu, xa, xb);
  }
  return std::fma(sc1, qx, std::fma(-zp1, sum_f4(xs), acc));
}

inline float eval_w4_pair(uint8 w, ushort2 sc2, const float4* x4, uint kb, float acc) noexcept {
  return eval_w4_dual_pair(w, u16_to_f32(sc2.x), u16_to_f32(sc2.y), x4, kb, acc);
}
inline float eval_w4_shared_pair(uint8 w, float sc, const float4* x4, uint kb, float acc) noexcept {
  return eval_w4_dual_pair(w, sc, sc, x4, kb, acc);
}

inline uint32_t f32_bits(float v) noexcept {
  uint32_t u = 0u;
  std::memcpy(&u, &v, sizeof(u));
  return u;
}

}  // namespace

// 1. Router OpenCL kernels (`moe_router_topk_softmax_kernel` & `mtp_verify_router_topk_softmax_kernel`)
namespace rt_router_emu {
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-parameter"
#endif
#include "../../src/kernels/xe/common/xe_router_tail_policy.h"
#include "rt_router_topk.inc"
#include "rt_router_mtp_topk.inc"
#include "rt_weighted_accum.inc"
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
}  // namespace rt_router_emu

// 2. Expert-union build (both legacy & v18) + V18 V4 SIMT MoE + reduce
namespace rt_eu_emu {
inline float mtp_sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float mtp_silu(float x) { return x * mtp_sigmoid(x); }
inline float mtp_sum_f4(float4 v) { return (v.x + v.y) + (v.z + v.w); }
inline float mtp_iq4_lookup_reg(uint q) {
  const uint lo = (q & 4u) ? 0xF6EADDCFu : 0xBFAD9881u;
  const uint hi = (q & 4u) ? 0x71594535u : 0x26190D01u;
  const uint word = (q & 8u) ? hi : lo;
  return static_cast<float>(static_cast<int8_t>((word >> ((q & 3u) << 3)) & 0xFFu));
}
inline void unpack_nib8_u4(uint wu, float4* qe, float4* qo) {
  *qe = convert_float4(as_uchar4(wu & 0x0F0F0F0Fu));
  *qo = convert_float4(as_uchar4((wu >> 4) & 0x0F0F0F0Fu));
}
inline void unpack_q5_8(uint wu, uint, float4* qe, float4* qo) { unpack_nib8_u4(wu, qe, qo); }
inline void unpack_q6_8(uint wu, uint, float4* qe, float4* qo) { unpack_nib8_u4(wu, qe, qo); }
inline void unpack_iq4_8(uint, float4* q0, float4* q1) {
  *q0 = float4(0.0f);
  *q1 = float4(0.0f);
}
inline float dot_eo_pair(float4 qe, float4 qo, float4 xa, float4 xb) {
  return dot(qe, float4(xa.x, xa.z, xb.x, xb.z)) + dot(qo, float4(xa.y, xa.w, xb.y, xb.w));
}
#include "../../src/kernels/xe/mtp/xe_mtp_v18_macros.h"
#include "rt_eu_build_legacy.inc"
#include "rt_eu_build_v18.inc"
#include "rt_eu_v4_v18.inc"
#include "rt_eu_reduce.inc"
}  // namespace rt_eu_emu

// 3. Fused quarter-expert dp4a SIMT MoE
namespace rt_fused_emu {
using std::isfinite;
struct ushort4 {
  ushort s0, s1, s2, s3;
};
using ::as_half2;
inline half2 as_half2(ushort2 u) { return {as_half(u.x), as_half(u.y)}; }
inline half4 as_half4(ushort4 u) {
  return {as_half(u.s0), as_half(u.s1), as_half(u.s2), as_half(u.s3)};
}
inline ushort4 intel_sub_group_block_read_us4(const ushort* p) {
  const uint sg_sz = cl_xmx::g_wg->sg_sz;
  const uint ln = get_sub_group_local_id();
  return {p[0u * sg_sz + ln], p[1u * sg_sz + ln], p[2u * sg_sz + ln], p[3u * sg_sz + ln]};
}
inline float convert_float(int32_t v) { return static_cast<float>(v); }
inline float convert_float(uint32_t v) { return static_cast<float>(v); }
inline int32_t dot_4x8packed_ss_int(uint32_t a, uint32_t b) {
  int32_t sum = 0;
  for (uint i = 0u; i < 4u; ++i) {
    sum += static_cast<int32_t>(static_cast<int8_t>((a >> (i * 8u)) & 0xFFu)) *
           static_cast<int32_t>(static_cast<int8_t>((b >> (i * 8u)) & 0xFFu));
  }
  return sum;
}
#include "rt_moe_w4_fused.inc"
}  // namespace rt_fused_emu

// 4. M=1 Decode MoE GEMV (`moe_gate_up_w4_xe` + `moe_down_w4_xe`)
namespace rt_gemv_emu {
inline float sg8_moe_strided_w8(const uchar*, const float*, uint, uint, uint, uint, uint, uint,
                                uint) {
  return 0.0f;
}
inline float sg8_moe_strided_iq4_xs(const uchar*, const float*, uint, uint, uint, uint, uint,
                                    uint) {
  return 0.0f;
}
inline float sg8_moe_strided_q4_k(const uchar*, const float*, uint, uint, uint, uint, uint, uint) {
  return 0.0f;
}
inline float sg8_moe_strided_q5_k(const uchar*, const float*, uint, uint, uint, uint, uint, uint) {
  return 0.0f;
}
inline float sg8_moe_strided_q6_k(const uchar*, const float*, uint, uint, uint, uint, uint, uint) {
  return 0.0f;
}
inline float sg8_moe_strided_fp16(const uchar*, const float*, uint, uint, uint, uint) {
  return 0.0f;
}
#include "rt_gemv_moe_w4.inc"
}  // namespace rt_gemv_emu

// 5. Prefill MoE sort/scatter/reduce + fallback `moe_batched_slot_gemm`
namespace rt_prefill_emu {
#include "rt_prefill_sort_reduce.inc"
}  // namespace rt_prefill_emu

namespace rt_slot_naive_emu {
inline float dot_row_fp32(const float*, const float*, uint, uint) { return 0.0f; }
inline float dot_row_fp16_xe(const uchar*, const float*, uint, uint) { return 0.0f; }
inline float dot_row_w8_xe(const uchar*, const float*, uint, uint, uint, uint) { return 0.0f; }
inline float dot_row_iq4_xs_xe(const uchar*, const float*, uint, uint, uint) { return 0.0f; }
inline float dot_row_q4_k_xe(const uchar*, const float*, uint, uint, uint) { return 0.0f; }
inline float dot_row_q5_k_xe(const uchar*, const float*, uint, uint, uint) { return 0.0f; }
inline float dot_row_q6_k_xe(const uchar*, const float*, uint, uint, uint) { return 0.0f; }
inline float dot_row_w6_xe(const uchar*, const float*, uint, uint, uint, uint, uint) {
  return 0.0f;
}
inline float dot_row_w5_xe(const uchar*, const float*, uint, uint, uint, uint, uint) {
  return 0.0f;
}
#include "rt_moe_slot_naive.inc"
}  // namespace rt_slot_naive_emu

namespace {

ARCJET_TEST(router_tail_policy_env_and_zero_tau_invariance) {
  unsetenv("ARCJET_MOE_TAIL_ENERGY_TAU");
  unsetenv("ARCJET_MOE_TAIL_RHO_OUT");
  {
    const auto cfg = arcjet::router_tail_config_from_env();
    ASSERT_TRUE(!cfg.enabled());
    ASSERT_EQ(f32_bits(cfg.eps2_tail), f32_bits(0.0f));
    ASSERT_EQ(f32_bits(cfg.rho_out), f32_bits(0.0f));
    ASSERT_TRUE(cfg.expert_nu == nullptr);
  }

  for (const char* off_val : {"", "0", "0.0", "-0.01", "off", "false", "nan", "inf", "1.0", "1.5"}) {
    ASSERT_EQ(f32_bits(arcjet::parse_router_tail_tau_env(off_val)), f32_bits(0.0f));
  }
  ASSERT_NEAR(arcjet::parse_router_tail_tau_env("0.003"), 0.003f, 1e-8f);
  ASSERT_NEAR(arcjet::parse_router_tail_tau_env("  0.01  "), 0.01f, 1e-8f);
  ASSERT_NEAR(arcjet::parse_router_tail_rho_env("0.025"), 0.025f, 1e-8f);
  ASSERT_EQ(f32_bits(arcjet::parse_router_tail_rho_env("-0.2")), f32_bits(0.0f));

  setenv("ARCJET_MOE_TAIL_ENERGY_TAU", "0.01", 1);
  setenv("ARCJET_MOE_TAIL_RHO_OUT", "0.033", 1);
  {
    const auto cfg = arcjet::router_tail_config_from_env();
    ASSERT_TRUE(cfg.enabled());
    ASSERT_NEAR(cfg.eps2_tail, 0.01f, 1e-8f);
    ASSERT_NEAR(cfg.rho_out, 0.033f, 1e-8f);
  }
  unsetenv("ARCJET_MOE_TAIL_ENERGY_TAU");
  unsetenv("ARCJET_MOE_TAIL_RHO_OUT");

  // 0-ULP pass-through when eps2_tail == 0.0f:
  std::vector<uint32_t> ids = {17u, 3u, 129u, 44u, 200u, 8u, 91u, 255u};
  std::vector<float> wts = {0.42f, 0.25f, 0.14f, 0.09f, 0.05f, 0.03f, 0.015f, 0.005f};
  const auto ids_orig = ids;
  const auto wts_orig = wts;
  const auto st0 = arcjet::router_tail_apply_token(ids.data(), wts.data(), 8u, 256u, {});
  ASSERT_EQ(st0.k_kept, 8u);
  ASSERT_EQ(f32_bits(st0.alpha_star), f32_bits(1.0f));
  for (size_t i = 0; i < 8u; ++i) {
    ASSERT_EQ(ids[i], ids_orig[i]);
    ASSERT_EQ(f32_bits(wts[i]), f32_bits(wts_orig[i]));
  }

  // Always keeps >= 1 expert even under extreme tau:
  arcjet::RouterTailConfig extreme{};
  extreme.eps2_tail = 0.9999f;
  extreme.rho_out = 0.0f;
  const auto st1 = arcjet::router_tail_apply_token(ids.data(), wts.data(), 8u, 256u, extreme);
  ASSERT_TRUE(st1.k_kept >= 1u);
  ASSERT_EQ(ids[0], ids_orig[0]);
  ASSERT_EQ(f32_bits(wts[0]), f32_bits(wts_orig[0]));
  for (size_t i = st1.k_kept; i < 8u; ++i) {
    ASSERT_EQ(ids[i], arcjet::kRouterDroppedExpertId);
    ASSERT_EQ(f32_bits(wts[i]), f32_bits(0.0f));
  }
}

ARCJET_TEST(router_tail_alpha_star_optimality_and_nonuniform_nu) {
  // 1. Exact alpha* == 1.0 when rho_out == 0.0f:
  ASSERT_EQ(f32_bits(arcjet::router_tail_alpha_star(0.85f, 0.30f, 0.15f, 0.0f)), f32_bits(1.0f));
  // And exact alpha* == 1.0 when s1_tail == 0.0f even for rho_out > 0:
  ASSERT_EQ(f32_bits(arcjet::router_tail_alpha_star(0.85f, 0.30f, 0.0f, 0.05f)), f32_bits(1.0f));

  // 2. Non-uniform expert_nu reorders tail drop by w_s * nu[e_s]:
  {
    std::vector<float> nu(16u, 1.0f);
    nu[7] = 10.0f;  // Last probability slot has 10x larger output norm -> MUST NOT be dropped!
    nu[6] = 0.1f;   // Slot 6 has tiny norm -> SHOULD be dropped!
    std::vector<uint32_t> ids = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u};
    std::vector<float> wts = {0.40f, 0.20f, 0.12f, 0.10f, 0.07f, 0.05f, 0.035f, 0.025f};
    arcjet::RouterTailConfig cfg{};
    cfg.expert_nu = nu.data();
    cfg.rho_out = 0.0f;
    cfg.eps2_tail = 0.002f;
    const auto st = arcjet::router_tail_apply_token(ids.data(), wts.data(), 8u, 16u, cfg);
    ASSERT_EQ(st.k_kept, 7u);
    ASSERT_EQ(ids[6], arcjet::kRouterDroppedExpertId);
    ASSERT_EQ(f32_bits(wts[6]), f32_bits(0.0f));
    ASSERT_EQ(ids[7], 7u);
    ASSERT_EQ(f32_bits(wts[7]), f32_bits(0.025f));
  }

  // 3. Synthetic 256-dim correlated expert ensemble proving alpha* beats naive 1/(1 - delta) renorm
  //    across rho in {0.0, 0.016, 0.049, 0.10}:
  std::mt19937 rng(20261226u);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  constexpr uint32_t kTrials = 600u;
  constexpr uint32_t kDim = 256u;
  constexpr uint32_t kTopK = 8u;

  // Qwen4 peaked top-2 + 6 weak tail distribution (matching p2_sparsity_probe.log k_mean ~ 2.6,
  // where 6 tail experts carry ~24% of linear probability mass delta=0.24 but < 3.1% of L2 energy):
  const float w_peaked[kTopK] = {0.48f, 0.28f, 0.048f, 0.044f, 0.041f, 0.039f, 0.036f, 0.032f};
  for (float rho : {0.0f, 0.016f, 0.049f, 0.10f}) {
    const float c_common = std::sqrt(rho);
    const float c_indep = std::sqrt(1.0f - rho);
    double mse_alpha_sum = 0.0;
    double mse_naive_sum = 0.0;
    double y_energy_sum = 0.0;

    for (uint32_t tr = 0u; tr < kTrials; ++tr) {
      float u_shared[kDim];
      double u_n2 = 0.0;
      for (uint32_t d = 0u; d < kDim; ++d) {
        u_shared[d] = nd(rng);
        u_n2 += static_cast<double>(u_shared[d]) * u_shared[d];
      }
      const float inv_un = 1.0f / static_cast<float>(std::sqrt(u_n2));
      for (uint32_t d = 0u; d < kDim; ++d) u_shared[d] *= inv_un;

      float v_exp[kTopK][kDim];
      float nu[kTopK];
      for (uint32_t s = 0u; s < kTopK; ++s) {
        nu[s] = 1.2f - 0.1f * static_cast<float>(s & 3u);
        float z[kDim];
        double zn2 = 0.0;
        for (uint32_t d = 0u; d < kDim; ++d) {
          z[d] = nd(rng);
          zn2 += static_cast<double>(z[d]) * z[d];
        }
        const float inv_zn = 1.0f / static_cast<float>(std::sqrt(zn2));
        for (uint32_t d = 0u; d < kDim; ++d) {
          v_exp[s][d] = nu[s] * (c_common * u_shared[d] + c_indep * (z[d] * inv_zn));
        }
      }

      float y_full[kDim] = {};
      for (uint32_t s = 0u; s < kTopK; ++s) {
        for (uint32_t d = 0u; d < kDim; ++d) y_full[d] += w_peaked[s] * v_exp[s][d];
      }

      uint32_t ids[kTopK] = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u};
      float w_pol[kTopK];
      std::memcpy(w_pol, w_peaked, sizeof(w_peaked));
      arcjet::RouterTailConfig cfg{};
      cfg.expert_nu = nu;
      cfg.rho_out = rho;
      cfg.eps2_tail = 0.038f;  // Drops the 6 flat tail experts (k_kept = 2, delta = 0.24)
      const auto st = arcjet::router_tail_apply_token(ids, w_pol, kTopK, kTopK, cfg);
      ASSERT_TRUE(st.k_kept < kTopK);
      if (rho == 0.0f) {
        ASSERT_EQ(f32_bits(st.alpha_star), f32_bits(1.0f));
      } else {
        ASSERT_TRUE(st.alpha_star > 1.0f);
      }

      float kept_w_sum = 0.0f;
      for (uint32_t s = 0u; s < kTopK; ++s) {
        if (ids[s] != arcjet::kRouterDroppedExpertId) kept_w_sum += w_peaked[s];
      }
      const float alpha_naive = 1.0f / kept_w_sum;

      float y_alpha[kDim] = {};
      float y_naive[kDim] = {};
      for (uint32_t s = 0u; s < kTopK; ++s) {
        if (ids[s] == arcjet::kRouterDroppedExpertId) continue;
        for (uint32_t d = 0u; d < kDim; ++d) {
          y_alpha[d] += w_pol[s] * v_exp[s][d];
          y_naive[d] += (alpha_naive * w_peaked[s]) * v_exp[s][d];
        }
      }

      for (uint32_t d = 0u; d < kDim; ++d) {
        const double da = static_cast<double>(y_full[d]) - y_alpha[d];
        const double dn = static_cast<double>(y_full[d]) - y_naive[d];
        mse_alpha_sum += da * da;
        mse_naive_sum += dn * dn;
        y_energy_sum += static_cast<double>(y_full[d]) * y_full[d];
      }
    }

    const double mse_alpha = mse_alpha_sum / y_energy_sum;
    const double mse_naive = mse_naive_sum / y_energy_sum;
    // Across all Qwen4 rho values (0.0 .. 0.10), alpha* beats naive 1/(1-delta) by >= 3x!
    ASSERT_TRUE(mse_naive / mse_alpha > 3.0);
  }
}

ARCJET_TEST(router_cl_kernels_legacy_and_mtp_verify_bit_exact_parity) {
  std::mt19937 rng(991122u);
  std::uniform_real_distribution<float> ldist(-4.0f, 4.0f);
  std::uniform_real_distribution<float> nudist(0.4f, 2.6f);

  for (uint32_t E : {37u, 256u}) {
    std::vector<float> nu(E);
    for (auto& v : nu) v = nudist(rng);

    for (uint32_t T : {1u, 4u, 9u}) {
      std::vector<float> logits(static_cast<size_t>(T) * E);
      for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t e = 0u; e < E; ++e) logits[static_cast<size_t>(t) * E + e] = ldist(rng);
        // Make top-2 peaked so tail pruning activates cleanly at tau >= 0.003:
        logits[static_cast<size_t>(t) * E + (t * 7u) % E] = 8.5f;
        logits[static_cast<size_t>(t) * E + (t * 13u + 3u) % E] = 7.8f;
      }

      for (uint32_t top_k : {4u, 8u}) {
        // Baseline tau=0 reference:
        std::vector<uint32_t> base_ids(static_cast<size_t>(T) * top_k);
        std::vector<float> base_wts(static_cast<size_t>(T) * top_k);
        cl_xmx::launch_nd(T, 1u, 64u, 16u, [&] {
          rt_router_emu::moe_router_topk_softmax_kernel(logits.data(), base_ids.data(),
                                                        base_wts.data(), T, E, top_k);
        });

        for (bool use_nu : {false, true}) {
          const float* nu_ptr = use_nu ? nu.data() : nullptr;
          for (float tau : {0.0f, 0.003f, 0.01f, 0.03f}) {
            for (float rho : {0.0f, 0.025f}) {
              std::vector<uint32_t> ids_seq(static_cast<size_t>(T) * top_k, 0xAAAAAAAAu);
              std::vector<float> wts_seq(static_cast<size_t>(T) * top_k, -1.0f);
              std::vector<uint32_t> ids_mtp(static_cast<size_t>(T) * top_k, 0xBBBBBBBBu);
              std::vector<float> wts_mtp(static_cast<size_t>(T) * top_k, -2.0f);

              cl_xmx::launch_nd(T, 1u, 64u, 16u, [&] {
                rt_router_emu::moe_router_topk_softmax_kernel(
                    logits.data(), ids_seq.data(), wts_seq.data(), T, E, top_k, nu_ptr, rho, tau);
              });
              cl_xmx::launch_nd(T, 1u, 64u, 16u, [&] {
                rt_router_emu::mtp_verify_router_topk_softmax_kernel(
                    logits.data(), ids_mtp.data(), wts_mtp.data(), T, E, top_k, nu_ptr, rho, tau);
              });

              std::vector<uint32_t> ids_cpu = base_ids;
              std::vector<float> wts_cpu = base_wts;
              arcjet::RouterTailConfig cfg{nu_ptr, rho, tau};
              for (uint32_t t = 0u; t < T; ++t) {
                (void)arcjet::router_tail_apply_token(
                    ids_cpu.data() + static_cast<size_t>(t) * top_k,
                    wts_cpu.data() + static_cast<size_t>(t) * top_k, top_k, E, cfg);
              }

              for (size_t i = 0; i < ids_cpu.size(); ++i) {
                ASSERT_EQ(ids_seq[i], ids_cpu[i]);
                ASSERT_EQ(ids_mtp[i], ids_cpu[i]);
                ASSERT_EQ(f32_bits(wts_seq[i]), f32_bits(wts_cpu[i]));
                ASSERT_EQ(f32_bits(wts_mtp[i]), f32_bits(wts_cpu[i]));
              }
            }
          }
        }
      }
    }
  }
}

ARCJET_TEST(tv0_batch_invariance_and_exp_out0_nan_poison_across_all_moe_paths) {
  constexpr uint32_t kD = 2048u;
  constexpr uint32_t kI = 512u;
  constexpr uint32_t kNumExp = 4u;  // Tiny 4-expert buffer -> any 0xFFFFFFFFu * stride OOB crashes!
  constexpr uint32_t kTopK = 8u;
  constexpr uint64_t kStride = 589824ULL;
  const float qnan = std::numeric_limits<float>::quiet_NaN();

  std::mt19937 rng(778899u);
  std::normal_distribution<float> wdist(0.02f, 0.08f);
  std::normal_distribution<float> xdist(0.0f, 0.5f);

  std::vector<uint8_t> wg_all(kNumExp * kStride);
  std::vector<uint8_t> wu_all(kNumExp * kStride);
  std::vector<uint8_t> wd_all(kNumExp * kStride);
  arcjet::pack::QuantizeOptions qopts{};
  qopts.scale_word_zp = true;
  qopts.zp_no_subnormal = true;
  for (uint32_t e = 0u; e < kNumExp; ++e) {
    std::vector<float> fg(static_cast<size_t>(kI) * kD);
    std::vector<float> fu(static_cast<size_t>(kI) * kD);
    std::vector<float> fd(static_cast<size_t>(kD) * kI);
    for (auto& v : fg) v = wdist(rng);
    for (auto& v : fu) v = wdist(rng);
    for (auto& v : fd) v = wdist(rng);
    std::vector<uint8_t> pg, pu, pd;
    ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W4_XE, 32u, kI, kD, fg.data(),
                                                 pg, qopts)
                    .ok());
    ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W4_XE, 32u, kI, kD, fu.data(),
                                                 pu, qopts)
                    .ok());
    ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W4_XE, 32u, kD, kI, fd.data(),
                                                 pd, qopts)
                    .ok());
    std::memcpy(wg_all.data() + e * kStride, pg.data(), kStride);
    std::memcpy(wu_all.data() + e * kStride, pu.data(), kStride);
    std::memcpy(wd_all.data() + e * kStride, pd.data(), kStride);
  }

  // Build 4 tokens of activations & 256-expert logits where only experts {1, 2, 3} win for target
  // token (never expert 0!) and 6 of 8 slots drop to 0xFFFFFFFFu, while sibling tokens pick expert 0!
  std::vector<float> x_toks(4u * kD);
  for (auto& v : x_toks) v = xdist(rng);

  std::vector<float> logits_m4(4u * 256u, -12.0f);
  // Target token (placed at row 0 in M=1 and row 2 in M=4): experts 2 and 3 dominate, 6 tail slots drop!
  auto set_target_logits = [&](float* row) {
    row[2] = 9.0f;
    row[3] = 8.4f;
    row[1] = 2.0f;
    row[0] = 1.5f;
  };
  // Sibling tokens in M=4 pick expert 0 (so exp_out[0] is live or NaN-poisoned!):
  logits_m4[0u * 256u + 0u] = 10.0f;
  logits_m4[0u * 256u + 1u] = 9.2f;
  logits_m4[1u * 256u + 0u] = 9.5f;
  logits_m4[1u * 256u + 3u] = 8.8f;
  set_target_logits(logits_m4.data() + 2u * 256u);
  logits_m4[3u * 256u + 1u] = 9.1f;
  logits_m4[3u * 256u + 2u] = 8.7f;

  std::vector<float> logits_m1(256u, -12.0f);
  set_target_logits(logits_m1.data());

  constexpr float kTau = 0.01f;
  constexpr float kRho = 0.025f;

  std::vector<uint32_t> ids_m1(kTopK), ids_m4(4u * kTopK);
  std::vector<float> wts_m1(kTopK), wts_m4(4u * kTopK);
  cl_xmx::launch_nd(1u, 1u, 64u, 16u, [&] {
    rt_router_emu::moe_router_topk_softmax_kernel(
        logits_m1.data(), ids_m1.data(), wts_m1.data(), 1u, 256u, kTopK, nullptr, kRho, kTau);
  });
  cl_xmx::launch_nd(4u, 1u, 64u, 16u, [&] {
    rt_router_emu::mtp_verify_router_topk_softmax_kernel(
        logits_m4.data(), ids_m4.data(), wts_m4.data(), 4u, 256u, kTopK, nullptr, kRho, kTau);
  });

  uint32_t dropped_cnt = 0u;
  for (uint32_t s = 0u; s < kTopK; ++s) {
    ASSERT_EQ(ids_m1[s], ids_m4[2u * kTopK + s]);
    ASSERT_EQ(f32_bits(wts_m1[s]), f32_bits(wts_m4[2u * kTopK + s]));
    if (ids_m1[s] == arcjet::kRouterDroppedExpertId) ++dropped_cnt;
  }
  ASSERT_TRUE(dropped_cnt >= 4u);

  const float* x_target = x_toks.data() + 2u * kD;

  // --- Path A: Legacy `mtp_expert_union_build_kernel` + V4 V18 MoE + `mtp_expert_union_reduce` ---
  auto run_v4_eu = [&](uint32_t M, const float* X, const uint32_t* ids, const float* wts) {
    const uint32_t P = M * kTopK;
    std::vector<uint32_t> u_e(P, 0xFFFFFFFFu), u_off(P, 0u), u_cnt(P, 0u), stok(P, 0u), inv(P, 0u);
    uint32_t n_uniq = 0u;
    cl_xmx::launch_nd(1u, 1u, 64u, 16u, [&] {
      rt_eu_emu::mtp_expert_union_build_kernel(ids, M, kTopK, kNumExp, u_e.data(), u_off.data(),
                                               u_cnt.data(), stok.data(), inv.data(), &n_uniq);
    });
    std::vector<float> mid(static_cast<size_t>(P) * kI, qnan);
    std::vector<float> exp_out(static_cast<size_t>(std::max(P, 1u)) * kD, qnan);  // NaN-poisoned!
    std::vector<float> y(static_cast<size_t>(M) * kD, qnan);
    const uint32_t gu_gx = (((kI + 7u) >> 3) + 3u) / 4u;
    const uint32_t dn_gx = (((kD + 7u) >> 3) + 3u) / 4u;
    cl_xmx::launch_nd(gu_gx, P, 64u, 8u, [&] {
      rt_eu_emu::mtp_eu_gate_up_swiglu_w4_xe_v4_v18(
          wg_all.data(), wu_all.data(), 0u, 2u, kStride, kStride, u_e.data(), u_off.data(),
          u_cnt.data(), stok.data(), &n_uniq, X, mid.data(), kI, kI, kD, 2u);
    });
    cl_xmx::launch_nd(dn_gx, P, 64u, 8u, [&] {
      rt_eu_emu::mtp_eu_down_w4_xe_v4_v18(
          wd_all.data(), 0u, 2u, kStride, u_e.data(), u_off.data(), u_cnt.data(), &n_uniq,
          mid.data(), exp_out.data(), kD, kI, kI, 2u);
    });
    cl_xmx::launch_nd(((kD >> 2) + 63u) / 64u, M, 64u, 8u, [&] {
      rt_eu_emu::mtp_expert_union_reduce_kernel(exp_out.data(), wts, inv.data(), y.data(), M, kTopK,
                                                kD);
    });
    return y;
  };
  const auto y_eu_m1 = run_v4_eu(1u, x_target, ids_m1.data(), wts_m1.data());
  const auto y_eu_m4 = run_v4_eu(4u, x_toks.data(), ids_m4.data(), wts_m4.data());
  for (uint32_t d = 0u; d < kD; ++d) {
    ASSERT_TRUE(std::isfinite(y_eu_m1[d]));
    ASSERT_EQ(f32_bits(y_eu_m1[d]), f32_bits(y_eu_m4[2u * kD + d]));  // Exact TV == 0.0!
  }

  // Also test all-dropped slots with exp_out[0] = NaN -> must return exact 0.0f, NEVER NaN!
  {
    std::vector<uint32_t> all_drop(kTopK, arcjet::kRouterDroppedExpertId);
    std::vector<float> zero_wts(kTopK, 0.0f);
    const auto y_zero = run_v4_eu(1u, x_target, all_drop.data(), zero_wts.data());
    for (uint32_t d = 0u; d < kD; ++d) {
      ASSERT_EQ(f32_bits(y_zero[d]), f32_bits(0.0f));
    }
  }

  // --- Path B: `mtp_moe_build_expert_union_v18_kernel` + `xe_moe_w4_fused.cl` ---
  auto run_fused_simt = [&](uint32_t M, const float* X, const uint32_t* ids, const float* wts) {
    const uint32_t P = M * kTopK;
    std::vector<uint32_t> u_e(P, 0xFFFFFFFFu), u_off(P, 0u), u_cnt(P, 0u), stok(P, 0u), inv(P, 0u);
    uint32_t n_uniq = 0u;
    cl_xmx::launch_nd(1u, 1u, 256u, 8u, [&] {
      rt_eu_emu::mtp_moe_build_expert_union_v18_kernel(
          ids, M, kTopK, kNumExp, u_e.data(), u_off.data(), u_cnt.data(), stok.data(), inv.data(),
          &n_uniq);
    });
    std::vector<uint32_t> x_i8(static_cast<size_t>(M) * 512u, 0u);
    std::vector<float> sx(static_cast<size_t>(M) * 64u, 0.0f);
    std::vector<float> xg(static_cast<size_t>(M) * 64u, 0.0f);
    cl_xmx::launch_nd(1u, M, 256u, 8u, [&] {
      rt_fused_emu::moe_w4_fused_prep_x(X, x_i8.data(), sx.data(), xg.data());
    });
    std::vector<uint4> tasks(P * 4u);
    uint32_t n_tasks = 0u;
    cl_xmx::launch_nd(1u, 1u, 256u, 8u, [&] {
      rt_fused_emu::moe_w4_fused_build_tasks(u_e.data(), u_off.data(), u_cnt.data(), stok.data(),
                                             &n_uniq, 4u, tasks.data(), &n_tasks);
    });
    std::vector<float> exp_out(static_cast<size_t>(std::max(P, 1u)) * 4u * kD, qnan);  // NaN!
    cl_xmx::launch_nd(P * 4u, 1u, 512u, 8u, [&] {
      rt_fused_emu::moe_w4_quarter_simt_dp4a(
          wg_all.data(), wu_all.data(), wd_all.data(), kStride, kStride, kStride, tasks.data(),
          &n_tasks, x_i8.data(), sx.data(), exp_out.data(), kI, kI, xg.data(), 2u, 2u);
    });
    std::vector<float> y(static_cast<size_t>(M) * kD, qnan);
    cl_xmx::launch_nd(8u, M, 64u, 8u, [&] {
      rt_fused_emu::moe_w4_fused_reduce(exp_out.data(), wts, inv.data(), y.data(), M, kTopK, 4u);
    });
    return y;
  };
  const auto y_fs_m1 = run_fused_simt(1u, x_target, ids_m1.data(), wts_m1.data());
  const auto y_fs_m4 = run_fused_simt(4u, x_toks.data(), ids_m4.data(), wts_m4.data());
  for (uint32_t d = 0u; d < kD; ++d) {
    ASSERT_TRUE(std::isfinite(y_fs_m1[d]));
    ASSERT_EQ(f32_bits(y_fs_m1[d]), f32_bits(y_fs_m4[2u * kD + d]));  // Exact TV == 0.0!
  }
  {
    std::vector<uint32_t> all_drop(kTopK, arcjet::kRouterDroppedExpertId);
    std::vector<float> zero_wts(kTopK, 0.0f);
    const auto y_zero = run_fused_simt(1u, x_target, all_drop.data(), zero_wts.data());
    for (uint32_t d = 0u; d < kD; ++d) ASSERT_EQ(f32_bits(y_zero[d]), f32_bits(0.0f));
  }

  // --- Path C: M=1 `moe_swiglu_decode` (`moe_gate_up_w4_xe` + `moe_down_w4_xe` + `weighted_accum`) ---
  {
    std::vector<float> h_buf(static_cast<size_t>(kTopK) * kI, qnan);  // NaN-poisoned!
    std::vector<float> y_dec(kD, qnan);
    cl_xmx::launch_nd(kI / 8u, kTopK, 16u, 8u, [&] {
      rt_gemv_emu::moe_gate_up_w4_xe(wg_all.data(), wu_all.data(), ids_m1.data(), x_target,
                                     h_buf.data(), kStride, kStride, kI, kI, kD, 0u, 2u, 2u);
    });
    cl_xmx::launch_nd(kD / 8u, 1u, 128u, 8u, [&] {
      rt_gemv_emu::moe_down_w4_xe(wd_all.data(), ids_m1.data(), wts_m1.data(), h_buf.data(),
                                  y_dec.data(), kStride, kD, kI, kI, kTopK, 0u, 2u, 2u, kTopK);
    });
    for (uint32_t d = 0u; d < kD; ++d) {
      ASSERT_TRUE(std::isfinite(y_dec[d]));
      ASSERT_NEAR(y_dec[d], y_eu_m1[d], 1e-4f);
    }

    // Verify `weighted_accum_f4_kernel` skips NaN-poisoned `exp_out` when `expert_weights[slot] == 0.0f`:
    std::vector<float> poison_exp(kD, qnan);
    std::vector<float> y_acc = y_dec;
    for (uint32_t s = 0u; s < kTopK; ++s) {
      if (ids_m1[s] != arcjet::kRouterDroppedExpertId) continue;
      cl_xmx::launch_nd((kD >> 2) / 64u, 1u, 64u, 16u, [&] {
        rt_router_emu::weighted_accum_f4_kernel(reinterpret_cast<const float4*>(poison_exp.data()),
                                                wts_m1.data(), s,
                                                reinterpret_cast<float4*>(y_acc.data()), kD >> 2);
      });
    }
    for (uint32_t d = 0u; d < kD; ++d) {
      ASSERT_EQ(f32_bits(y_acc[d]), f32_bits(y_dec[d]));
    }
  }

  // --- Path D: Prefill `moe_sort_histogram_and_tiles` + `moe_sort_scatter` + `moe_weighted_reduce` ---
  auto run_prefill_reduce = [&](uint32_t T, const uint32_t* ids, const float* wts) {
    const uint32_t P = T * kTopK;
    std::vector<uint32_t> cursors(256u, 0u), stok(P, 0u), inv_pos(P, 0u);  // Pre-filled 0u trap!
    std::vector<uint4> tiles(P + 256u);
    uint32_t tile_cnt = 0u;
    cl_xmx::launch_nd(1u, 1u, 256u, 8u, [&] {
      rt_prefill_emu::moe_sort_histogram_and_tiles(ids, P, 16u, cursors.data(), tiles.data(),
                                                   &tile_cnt);
    });
    cl_xmx::launch_nd((P + 63u) / 64u, 1u, 64u, 8u, [&] {
      rt_prefill_emu::moe_sort_scatter(ids, P, kTopK, cursors.data(), stok.data(), inv_pos.data());
    });
    // Populate active expert slots deterministically from expert ID + token ID, leave unused
    // slots (and slot 0 if expert 0 is active for sibling tokens!) poisoned when unreferenced:
    std::vector<float> out_f32(static_cast<size_t>(std::max(P, 1u)) * kD, qnan);
    for (uint32_t ti = 0u; ti < tile_cnt; ++ti) {
      const uint32_t eid = tiles[ti].x;
      const uint32_t m0 = tiles[ti].y;
      const uint32_t mc = tiles[ti].z;
      for (uint32_t r = 0u; r < mc; ++r) {
        const uint32_t tok = stok[m0 + r];
        const float x0 = (T == 1u) ? x_target[0] : x_toks[tok * kD + 0u];
        for (uint32_t d = 0u; d < kD; ++d) {
          out_f32[static_cast<size_t>(m0 + r) * kD + d] =
              static_cast<float>(eid + 1u) * 0.125f * x0 + static_cast<float>(d) * 1e-4f;
        }
      }
    }
    std::vector<float> y(static_cast<size_t>(T) * kD, qnan);
    cl_xmx::launch_nd(((kD >> 2) + 63u) / 64u, T, 64u, 8u, [&] {
      rt_prefill_emu::moe_weighted_reduce_f32_vec4(
          reinterpret_cast<const float4*>(out_f32.data()), inv_pos.data(), wts,
          reinterpret_cast<float4*>(y.data()), T, kTopK, kD >> 2);
    });
    return y;
  };
  const auto y_pf_t1 = run_prefill_reduce(1u, ids_m1.data(), wts_m1.data());
  const auto y_pf_t4 = run_prefill_reduce(4u, ids_m4.data(), wts_m4.data());
  for (uint32_t d = 0u; d < kD; ++d) {
    ASSERT_TRUE(std::isfinite(y_pf_t1[d]));
    ASSERT_EQ(f32_bits(y_pf_t1[d]), f32_bits(y_pf_t4[2u * kD + d]));  // Exact TV == 0.0!
  }

  // --- Path E: Fallback prefill `moe_batched_slot_gemm` (`xe_gemm_naive.cl`) `0xFFFFFFFFu` OOB & `0*NaN` guard ---
  auto run_slot_naive = [&](uint32_t T, const float* X, const uint32_t* ids, const float* wts) {
    std::vector<float> y(static_cast<size_t>(T) * kD, 0.0f);
    std::vector<float> gate(static_cast<size_t>(T) * kI, qnan);
    std::vector<float> up(static_cast<size_t>(T) * kI, qnan);
    std::vector<float> mid(static_cast<size_t>(T) * kI, qnan);
    for (uint32_t s = 0u; s < kTopK; ++s) {
      std::fill(gate.begin(), gate.end(), qnan);
      std::fill(up.begin(), up.end(), qnan);
      cl_xmx::launch_nd((kI + 63u) / 64u, T, 64u, 8u, [&] {
        rt_slot_naive_emu::moe_batched_slot_gemm(wg_all.data(), X, gate.data(), ids, wts, s, kTopK,
                                                 kStride, 4u, T, kI, kD, 32u, 2u, 0u);
      });
      cl_xmx::launch_nd((kI + 63u) / 64u, T, 64u, 8u, [&] {
        rt_slot_naive_emu::moe_batched_slot_gemm(wu_all.data(), X, up.data(), ids, wts, s, kTopK,
                                                 kStride, 4u, T, kI, kD, 32u, 2u, 0u);
      });
      // Poison dropped rows in `mid` with NaN so `accum_weighted=1` proves `0*NaN` immunity even
      // if an active expert ID were ever paired with `w == 0.0f`!
      for (uint32_t t = 0u; t < T; ++t) {
        const uint32_t eid = ids[t * kTopK + s];
        for (uint32_t i = 0u; i < kI; ++i) {
          mid[static_cast<size_t>(t) * kI + i] =
              (eid == arcjet::kRouterDroppedExpertId)
                  ? qnan
                  : (opt_silu(gate[static_cast<size_t>(t) * kI + i]) *
                     up[static_cast<size_t>(t) * kI + i]);
        }
      }
      cl_xmx::launch_nd((kD + 63u) / 64u, T, 64u, 8u, [&] {
        rt_slot_naive_emu::moe_batched_slot_gemm(wd_all.data(), mid.data(), y.data(), ids, wts, s,
                                                 kTopK, kStride, 4u, T, kD, kI, 32u, 2u, 1u);
      });
    }
    // Also verify valid `eid = 0` with `w == 0.0f` and NaN-poisoned `mid` does NOT poison `y`:
    std::vector<uint32_t> valid_eid(T * kTopK, 0u);
    std::vector<float> zero_w(T * kTopK, 0.0f);
    std::fill(mid.begin(), mid.end(), qnan);
    const auto y_before = y;
    cl_xmx::launch_nd((kD + 63u) / 64u, T, 64u, 8u, [&] {
      rt_slot_naive_emu::moe_batched_slot_gemm(wd_all.data(), mid.data(), y.data(),
                                               valid_eid.data(), zero_w.data(), 0u, kTopK, kStride,
                                               4u, T, kD, kI, 32u, 2u, 1u);
    });
    for (size_t idx = 0; idx < y.size(); ++idx) {
      ASSERT_EQ(f32_bits(y[idx]), f32_bits(y_before[idx]));
    }
    return y;
  };
  const auto y_sn_t1 = run_slot_naive(1u, x_target, ids_m1.data(), wts_m1.data());
  const auto y_sn_t4 = run_slot_naive(4u, x_toks.data(), ids_m4.data(), wts_m4.data());
  for (uint32_t d = 0u; d < kD; ++d) {
    ASSERT_TRUE(std::isfinite(y_sn_t1[d]));
    ASSERT_EQ(f32_bits(y_sn_t1[d]), f32_bits(y_sn_t4[2u * kD + d]));  // Exact TV == 0.0!
    ASSERT_NEAR(y_sn_t1[d], y_eu_m1[d], 1e-4f);
  }
}

}  // namespace

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
