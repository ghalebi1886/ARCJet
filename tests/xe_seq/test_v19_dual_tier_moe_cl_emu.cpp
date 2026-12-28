// ARCJet v1.9 Ticket 04 — Host Contract & Multi-Threaded OpenCL-C-as-C++ Emulation Tests for
// Exact Dual-Tier M = 1..16 MoE Routed Expert Union (cnt <= 7 SIMT / cnt >= 8 XMX).

#include "test_harness.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "arcjet/cpu_ops.h"
#include "xe_mtp_dispatch.h"
#include "cl_xmx_cpu_shim.h"

// Shared OpenCL device inline helpers mirrored for extracted production kernel bodies.
inline float dot(float4 a, float4 b) {
  return std::fma(a.x, b.x, std::fma(a.y, b.y, std::fma(a.z, b.z, a.w * b.w)));
}
inline float u16_to_f32(ushort h) { return static_cast<float>(as_half(h)); }
inline ulong soa_sg8_idx(uint nb, uint kg, uint num_kg, uint lane) {
  return (static_cast<ulong>(nb) * static_cast<ulong>(num_kg) + static_cast<ulong>(kg)) * 8ul +
         static_cast<ulong>(lane);
}
inline float mtp_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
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

inline void unpack_iq4_8(uint wu, float4* q0, float4* q1) {
  *q0 = float4(mtp_iq4_lookup_reg(wu & 15u), mtp_iq4_lookup_reg((wu >> 4) & 15u),
               mtp_iq4_lookup_reg((wu >> 8) & 15u), mtp_iq4_lookup_reg((wu >> 12) & 15u));
  *q1 = float4(mtp_iq4_lookup_reg((wu >> 16) & 15u), mtp_iq4_lookup_reg((wu >> 20) & 15u),
               mtp_iq4_lookup_reg((wu >> 24) & 15u), mtp_iq4_lookup_reg(wu >> 28));
}

inline float dot_eo_pair(float4 qe, float4 qo, float4 xa, float4 xb) {
  const float4 xe = float4(xa.x, xa.z, xb.x, xb.z);
  const float4 xo = float4(xa.y, xa.w, xb.y, xb.w);
  return dot(qe, xe) + dot(qo, xo);
}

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

#include "xe_mtp_v18_macros.h"
#include "v19_dual_tier_moe_kernels.inc"

namespace {

struct EnvGuard {
  const char* name = nullptr;
  bool had = false;
  std::string prev;
  explicit EnvGuard(const char* n) : name(n) {
    const char* v = std::getenv(n);
    if (v != nullptr) {
      had = true;
      prev = v;
    }
  }
  ~EnvGuard() {
    if (had) {
      ::setenv(name, prev.c_str(), 1);
    } else {
      ::unsetenv(name);
    }
  }
};

std::vector<float> rand_f32(size_t n, uint32_t seed, float lo = -0.5f, float hi = 0.5f) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<float> v(n);
  for (auto& x : v) x = dist(rng);
  return v;
}

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
  double dp = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    dp += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  return (na > 0.0 && nb > 0.0) ? (dp / std::sqrt(na * nb)) : 1.0;
}

double max_abs_err(const std::vector<float>& a, const std::vector<float>& b) {
  double mx = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    mx = std::max(mx, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
  }
  return mx;
}

void pack_random_w4_exps(uint32_t E, uint32_t N, uint32_t K, uint16_t gs, bool has_zp,
                         uint32_t seed, std::vector<uint8_t>& packed_all,
                         uint64_t& stride_bytes, std::vector<float>& deq_all) {
  stride_bytes = arcjet::cpu::w4_xe_bytes(N, K, gs, has_zp);
  packed_all.assign(static_cast<size_t>(E) * stride_bytes, 0u);
  deq_all.resize(static_cast<size_t>(E) * N * K);
  const uint32_t k_pad = ((K + gs - 1u) / gs) * gs;
  const uint32_t ng = k_pad / gs;
  std::mt19937 rng(seed);
  std::vector<uint8_t> nibs(static_cast<size_t>(N) * K);
  std::vector<uint16_t> sc(static_cast<size_t>(N) * ng);
  std::vector<uint16_t> zp(static_cast<size_t>(N) * ng, 0u);
  for (uint32_t e = 0u; e < E; ++e) {
    for (auto& v : nibs) v = static_cast<uint8_t>(rng() & 0xFu);
    for (auto& s : sc) {
      s = arcjet::cpu::fp32_to_fp16(0.004f * (1.0f + static_cast<float>(rng() % 5u)));
    }
    if (has_zp) {
      for (auto& z : zp) z = arcjet::cpu::fp32_to_fp16(0.01f * static_cast<float>(rng() % 7u));
    }
    arcjet::cpu::pack_w4_xe(nibs.data(), sc.data(), has_zp ? zp.data() : nullptr,
                            packed_all.data() + static_cast<size_t>(e) * stride_bytes, N, K, gs);
    float* deq = deq_all.data() + static_cast<size_t>(e) * N * K;
    for (uint32_t n = 0u; n < N; ++n) {
      for (uint32_t k = 0u; k < K; ++k) {
        const uint32_t g = k / gs;
        const float s = arcjet::cpu::fp16_to_fp32(sc[static_cast<size_t>(n) * ng + g]);
        const float q = static_cast<float>(nibs[static_cast<size_t>(n) * K + k]);
        deq[static_cast<size_t>(n) * K + k] =
            has_zp ? (s * q - arcjet::cpu::fp16_to_fp32(zp[static_cast<size_t>(n) * ng + g]))
                   : (s * (q - 8.0f));
      }
    }
  }
}

std::vector<float> cpu_moe_swiglu_ref(const std::vector<float>& X,
                                      const std::vector<float>& Wg,
                                      const std::vector<float>& Wu,
                                      const std::vector<float>& Wd,
                                      const std::vector<uint32_t>& eids,
                                      const std::vector<float>& ewts,
                                      uint32_t M,
                                      uint32_t top_k,
                                      uint32_t H,
                                      uint32_t I) {
  std::vector<float> Y(static_cast<size_t>(M) * H, 0.0f);
  std::vector<double> mid(I, 0.0);
  for (uint32_t t = 0u; t < M; ++t) {
    std::vector<double> acc_h(H, 0.0);
    for (uint32_t s = 0u; s < top_k; ++s) {
      const uint32_t e = eids[static_cast<size_t>(t) * top_k + s];
      const double w = static_cast<double>(ewts[static_cast<size_t>(t) * top_k + s]);
      const float* wg = Wg.data() + static_cast<size_t>(e) * I * H;
      const float* wu = Wu.data() + static_cast<size_t>(e) * I * H;
      const float* wd = Wd.data() + static_cast<size_t>(e) * H * I;
      for (uint32_t i = 0u; i < I; ++i) {
        double g = 0.0, u = 0.0;
        for (uint32_t k = 0u; k < H; ++k) {
          const double xv = static_cast<double>(X[static_cast<size_t>(t) * H + k]);
          g += xv * static_cast<double>(wg[static_cast<size_t>(i) * H + k]);
          u += xv * static_cast<double>(wu[static_cast<size_t>(i) * H + k]);
        }
        const double silu_g = g / (1.0 + std::exp(-g));
        mid[i] = silu_g * u;
      }
      for (uint32_t d = 0u; d < H; ++d) {
        double o = 0.0;
        for (uint32_t i = 0u; i < I; ++i) {
          o += mid[i] * static_cast<double>(wd[static_cast<size_t>(d) * I + i]);
        }
        acc_h[d] += w * o;
      }
    }
    for (uint32_t d = 0u; d < H; ++d) {
      Y[static_cast<size_t>(t) * H + d] = static_cast<float>(acc_h[d]);
    }
  }
  return Y;
}

uint32_t gs_to_shift_u32(uint16_t gs) { return (gs == 128u) ? 2u : 0u; }

}  // namespace

// ============================================================================
// Test 1: ExpertUnionScratch dual-tier sizing, 64B alignment & non-overlap
//         across M = 1..16 (top_k = 8, num_experts = 256 / 512).
// ============================================================================
ARCJET_TEST(v19_dual_tier_moe_scratch_sizing_and_non_overlap) {
  constexpr uint32_t kTopK = 8u;
  constexpr uint32_t kHidden = 2048u;
  constexpr uint32_t kInter = 512u;

  uint64_t prev_bytes = 0ULL;
  for (uint32_t M : {1u, 4u, 5u, 8u, 12u, 16u}) {
    for (uint32_t E : {256u, 512u}) {
      const uint64_t total_bytes =
          arcjet::xe::mtp::expert_union_scratch_bytes(M, kTopK, E, kHidden, kInter);
      ASSERT_TRUE(total_bytes >= 4096ULL);
      if (E == 256u) {
        ASSERT_TRUE(total_bytes >= prev_bytes);
        prev_bytes = total_bytes;
      }

      constexpr uintptr_t kBaseAddr = 0x10000000ULL;
      auto* base_ptr = reinterpret_cast<void*>(kBaseAddr);
      arcjet::xe::mtp::ExpertUnionScratch sc{};
      arcjet::xe::mtp::bind_expert_union_scratch(base_ptr, M, kTopK, E, kHidden, kInter, sc);

      const uint64_t max_pairs = static_cast<uint64_t>(M) * kTopK;
      struct Span {
        const void* ptr;
        uint64_t bytes;
      };
      const Span spans[] = {
          {sc.unique_expert_ids_dev, max_pairs * sizeof(uint32_t)},
          {sc.unique_pair_offsets_dev, max_pairs * sizeof(uint32_t)},
          {sc.unique_pair_counts_dev, max_pairs * sizeof(uint32_t)},
          {sc.sorted_token_ids_dev, max_pairs * sizeof(uint32_t)},
          {sc.inv_pair_pos_dev, max_pairs * sizeof(uint32_t)},
          {sc.num_unique_dev, sizeof(uint32_t)},
          {sc.mid_buf_dev, max_pairs * kInter * sizeof(float)},
          {sc.exp_out_buf_dev, max_pairs * kHidden * sizeof(float)},
          {sc.budgeted_weights_dev, max_pairs * sizeof(float)},
          {sc.sparse_expert_ids_dev, max_pairs * sizeof(uint32_t)},
          {sc.sparse_pair_offsets_dev, max_pairs * sizeof(uint32_t)},
          {sc.sparse_pair_counts_dev, max_pairs * sizeof(uint32_t)},
          {sc.num_sparse_dev, sizeof(uint32_t)},
          {sc.dense_expert_ids_dev, max_pairs * sizeof(uint32_t)},
          {sc.dense_pair_offsets_dev, max_pairs * sizeof(uint32_t)},
          {sc.dense_pair_counts_dev, max_pairs * sizeof(uint32_t)},
          {sc.num_dense_dev, sizeof(uint32_t)},
      };

      std::vector<std::pair<uint64_t, uint64_t>> intervals;
      intervals.reserve(sizeof(spans) / sizeof(spans[0]));
      for (const auto& sp : spans) {
        ASSERT_TRUE(sp.ptr != nullptr);
        const uintptr_t addr = reinterpret_cast<uintptr_t>(sp.ptr);
        ASSERT_EQ(addr & 63u, 0u);
        ASSERT_TRUE(addr >= kBaseAddr);
        const uint64_t off = static_cast<uint64_t>(addr - kBaseAddr);
        ASSERT_TRUE(off + sp.bytes <= total_bytes);
        intervals.emplace_back(off, off + sp.bytes);
      }
      std::sort(intervals.begin(), intervals.end());
      for (size_t i = 1u; i < intervals.size(); ++i) {
        ASSERT_TRUE(intervals[i - 1u].second <= intervals[i].first);
      }
    }
  }

  arcjet::xe::mtp::ExpertUnionScratch null_sc{};
  uint32_t sentinel = 0u;
  null_sc.sparse_expert_ids_dev = &sentinel;
  null_sc.num_dense_dev = &sentinel;
  arcjet::xe::mtp::bind_expert_union_scratch(nullptr, 16u, kTopK, 256u, kHidden, kInter, null_sc);
  ASSERT_TRUE(null_sc.unique_expert_ids_dev == nullptr);
  ASSERT_TRUE(null_sc.sparse_expert_ids_dev == nullptr);
  ASSERT_TRUE(null_sc.num_dense_dev == nullptr);
}

// ============================================================================
// Test 2: ARCJET_MOE_DUAL_TIER env parsing (default ON) & pure host planner
//         across M = 1..16, dtypes, partial i_active, and budget invariants.
// ============================================================================
ARCJET_TEST(v19_dual_tier_moe_env_and_dispatch_plan) {
  {
    EnvGuard g("ARCJET_MOE_DUAL_TIER");
    ::unsetenv("ARCJET_MOE_DUAL_TIER");
    ASSERT_TRUE(arcjet::xe::mtp::moe_dual_tier_enabled());
    ::setenv("ARCJET_MOE_DUAL_TIER", "0", 1);
    ASSERT_TRUE(!arcjet::xe::mtp::moe_dual_tier_enabled());
    ::setenv("ARCJET_MOE_DUAL_TIER", "false", 1);
    ASSERT_TRUE(!arcjet::xe::mtp::moe_dual_tier_enabled());
    ::setenv("ARCJET_MOE_DUAL_TIER", "OFF", 1);
    ASSERT_TRUE(!arcjet::xe::mtp::moe_dual_tier_enabled());
    ::setenv("ARCJET_MOE_DUAL_TIER", "1", 1);
    ASSERT_TRUE(arcjet::xe::mtp::moe_dual_tier_enabled());
    ::setenv("ARCJET_MOE_DUAL_TIER", "true", 1);
    ASSERT_TRUE(arcjet::xe::mtp::moe_dual_tier_enabled());
    ::setenv("ARCJET_MOE_DUAL_TIER", "ON", 1);
    ASSERT_TRUE(arcjet::xe::mtp::moe_dual_tier_enabled());
  }

  ASSERT_EQ(arcjet::xe::mtp::kMoeDualTierDefaultSparseMaxCnt, 7u);
  ASSERT_EQ(arcjet::xe::mtp::kMoeDualTierMinM, 5u);
  ASSERT_EQ(arcjet::xe::mtp::kMoeDualTierMaxM, 16u);

  uint8_t dummy = 0u;
  arcjet::xe::QuantMatrixView w4_gu{&dummy, arcjet::ArcjetDType::W4_XE, 512u, 2048u, 32u, false, 1u};
  arcjet::xe::QuantMatrixView w4_dn_asym{&dummy, arcjet::ArcjetDType::W4_XE, 2048u, 512u, 32u, true, 1u};
  arcjet::xe::QuantMatrixView w8_gu{&dummy, arcjet::ArcjetDType::W8_XE, 512u, 2048u, 32u, false, 1u};
  arcjet::xe::QuantMatrixView w8_dn{&dummy, arcjet::ArcjetDType::W8_XE, 2048u, 512u, 32u, false, 1u};
  arcjet::xe::QuantMatrixView iq4_gu{&dummy, arcjet::ArcjetDType::IQ4_XS_XE, 512u, 2048u, 32u, false, 1u};
  arcjet::xe::QuantMatrixView iq4_dn{&dummy, arcjet::ArcjetDType::IQ4_XS_XE, 2048u, 512u, 32u, false, 1u};
  arcjet::xe::QuantMatrixView w4_bad_dn{&dummy, arcjet::ArcjetDType::W4_XE, 2048u, 256u, 32u, false, 1u};

  // M = 1..7 at default split_threshold = 7:
  //   - M = 1..4: below kMoeDualTierMinM
  //   - M = 5..7: M <= split_threshold -> distinct top-K routing guarantees num_dense == 0,
  //     so route directly to single-tier SIMT (max_dense_launch == 0, zero no-op XMX launches!).
  for (uint32_t M = 1u; M <= 7u; ++M) {
    const auto p = arcjet::xe::mtp::plan_moe_dual_tier_dispatch(
        w4_gu, w4_gu, w4_dn_asym, M, 8u, 256u, /*dual_tier_enabled=*/true);
    ASSERT_TRUE(!p.use_dual_tier);
    ASSERT_EQ(p.max_dense_launch, 0u);
  }

  // Custom lower split_threshold = 4 enables dual-tier for M = 5..7 since M > split_threshold.
  for (uint32_t M = 5u; M <= 7u; ++M) {
    const auto p = arcjet::xe::mtp::plan_moe_dual_tier_dispatch(
        w4_gu, w4_gu, w4_dn_asym, M, 8u, 256u, /*dual_tier_enabled=*/true,
        /*xmx_verify_all_enabled=*/false, /*max_unique_experts=*/0u, /*i_active=*/0u,
        /*split_threshold=*/4u);
    ASSERT_TRUE(p.use_dual_tier);
    ASSERT_EQ(p.split_threshold, 4u);
    ASSERT_EQ(p.max_dense_launch, std::min(256u, (M * 8u) / 5u));
  }

  // M = 8..16 at default split_threshold = 7: dense experts (cnt >= 8) are reachable.
  for (uint32_t M = 8u; M <= 16u; ++M) {
    const auto p = arcjet::xe::mtp::plan_moe_dual_tier_dispatch(
        w4_gu, w4_gu, w4_dn_asym, M, 8u, 256u, /*dual_tier_enabled=*/true);
    ASSERT_TRUE(p.use_dual_tier);
    ASSERT_EQ(p.split_threshold, 7u);
    ASSERT_EQ(p.max_pairs, M * 8u);
    ASSERT_EQ(p.max_sparse_launch, std::min(M * 8u, 256u));
    ASSERT_EQ(p.max_dense_launch, std::min(256u, (M * 8u) / 8u));
    ASSERT_TRUE(p.dense_gu_is_w4);
    ASSERT_TRUE(p.dense_dn_is_w4);

    const auto pw8 = arcjet::xe::mtp::plan_moe_dual_tier_dispatch(
        w8_gu, w8_gu, w8_dn, M, 8u, 256u, /*dual_tier_enabled=*/true);
    ASSERT_TRUE(pw8.use_dual_tier);
    ASSERT_TRUE(!pw8.dense_gu_is_w4);
    ASSERT_TRUE(!pw8.dense_dn_is_w4);
  }

  ASSERT_TRUE(!arcjet::xe::mtp::plan_moe_dual_tier_dispatch(
                   w4_gu, w4_gu, w4_dn_asym, 12u, 8u, 256u, /*dual_tier_enabled=*/false)
                   .use_dual_tier);
  ASSERT_TRUE(!arcjet::xe::mtp::plan_moe_dual_tier_dispatch(
                   w4_gu, w4_gu, w4_dn_asym, 17u, 8u, 256u, true)
                   .use_dual_tier);
  ASSERT_TRUE(!arcjet::xe::mtp::plan_moe_dual_tier_dispatch(
                   w4_gu, w4_gu, w4_dn_asym, 12u, 8u, 256u, true, /*xmx_verify_all=*/true)
                   .use_dual_tier);
  ASSERT_TRUE(!arcjet::xe::mtp::plan_moe_dual_tier_dispatch(
                   w4_gu, w4_gu, w4_dn_asym, 12u, 8u, 256u, true, false, /*budget=*/32u)
                   .use_dual_tier);
  ASSERT_TRUE(!arcjet::xe::mtp::plan_moe_dual_tier_dispatch(
                   w4_gu, w4_gu, w4_dn_asym, 12u, 8u, 256u, true, false, 0u, /*i_active=*/320u)
                   .use_dual_tier);
  ASSERT_TRUE(!arcjet::xe::mtp::plan_moe_dual_tier_dispatch(
                   iq4_gu, iq4_gu, iq4_dn, 12u, 8u, 256u, true)
                   .use_dual_tier);
  ASSERT_TRUE(!arcjet::xe::mtp::plan_moe_dual_tier_dispatch(
                   w4_gu, w4_gu, w4_bad_dn, 12u, 8u, 256u, true)
                   .use_dual_tier);
}

// ============================================================================
// Test 3: GPU entry-point argument validation with `#ifdef ARCJET_ENABLE_GPU`
//         parity (CODING_STANDARDS.md §5.5).
// ============================================================================
ARCJET_TEST(v19_dual_tier_moe_dispatch_validation_parity) {
  arcjet::xe::XeExecContext empty_exec{};
  arcjet::xe::mtp::ExpertUnionScratch empty_sc{};
  uint8_t dummy = 0u;
  arcjet::xe::QuantMatrixView w4_gu{&dummy, arcjet::ArcjetDType::W4_XE, 64u, 128u, 32u, false, 1u};
  arcjet::xe::QuantMatrixView w4_dn{&dummy, arcjet::ArcjetDType::W4_XE, 128u, 64u, 32u, true, 1u};

  ASSERT_EQ(static_cast<int>(arcjet::xe::mtp::moe_build_expert_union_dual_tier(
                                 empty_exec, nullptr, 0u, 8u, 256u, 7u, empty_sc)
                                 .error()),
            static_cast<int>(arcjet::ErrorCode::INVALID_ARGUMENT));
  ASSERT_EQ(static_cast<int>(arcjet::xe::mtp::moe_build_expert_union_dual_tier(
                                 empty_exec, nullptr, 12u, 8u, 513u, 7u, empty_sc)
                                 .error()),
            static_cast<int>(arcjet::ErrorCode::INVALID_ARGUMENT));
  ASSERT_EQ(static_cast<int>(arcjet::xe::mtp::moe_swiglu_expert_union_dual_tier(
                                 empty_exec, w4_gu, w4_gu, w4_dn, nullptr, nullptr, 0u, 8u, 256u,
                                 nullptr, empty_sc, nullptr)
                                 .error()),
            static_cast<int>(arcjet::ErrorCode::INVALID_ARGUMENT));

#ifdef ARCJET_ENABLE_GPU
  constexpr auto kExpectedErr = arcjet::ErrorCode::INVALID_ARGUMENT;
#else
  constexpr auto kExpectedErr = arcjet::ErrorCode::UNSUPPORTED;
#endif
  ASSERT_EQ(static_cast<int>(arcjet::xe::mtp::moe_build_expert_union_dual_tier(
                                 empty_exec, nullptr, 12u, 8u, 256u, 7u, empty_sc)
                                 .error()),
            static_cast<int>(kExpectedErr));
  ASSERT_EQ(static_cast<int>(arcjet::xe::mtp::moe_swiglu_expert_union_dual_tier(
                                 empty_exec, w4_gu, w4_gu, w4_dn, nullptr, nullptr, 12u, 8u, 256u,
                                 nullptr, empty_sc, nullptr)
                                 .error()),
            static_cast<int>(kExpectedErr));
}

// ============================================================================
// Test 4: GPU `mtp_moe_build_expert_union_dual_tier_kernel` OpenCL-C-as-C++
//         exact conservation, ascending-ID order, and bimodal/all-sparse/
//         all-dense/out-of-range invariants across M = 1..16 (E = 256 & 512).
// ============================================================================
ARCJET_TEST(v19_dual_tier_moe_builder_conservation_and_partition_m1_to_m16) {
  auto verify_case = [](const std::vector<uint32_t>& eids, uint32_t M, uint32_t top_k, uint32_t E,
                        uint32_t threshold, uint32_t expect_min_sparse, uint32_t expect_min_dense) {
    const uint32_t total_pairs = M * top_k;
    std::vector<uint32_t> u_ids(total_pairs, 0xDEADu), u_offs(total_pairs, 0xDEADu),
        u_cnts(total_pairs, 0xDEADu), s_toks(total_pairs, 0xDEADu), inv_pos(total_pairs, 0xDEADu);
    std::vector<uint32_t> sp_ids(total_pairs, 0xDEADu), sp_offs(total_pairs, 0xDEADu),
        sp_cnts(total_pairs, 0xDEADu);
    std::vector<uint32_t> dn_ids(total_pairs, 0xDEADu), dn_offs(total_pairs, 0xDEADu),
        dn_cnts(total_pairs, 0xDEADu);
    uint32_t num_u = 0xDEADu, num_sp = 0xDEADu, num_dn = 0xDEADu;

    cl_xmx::launch_nd(1u, 1u, 256u, 16u, [&] {
      mtp_moe_build_expert_union_dual_tier_kernel(
          eids.data(), M, top_k, E, threshold, u_ids.data(), u_offs.data(), u_cnts.data(),
          s_toks.data(), inv_pos.data(), &num_u, sp_ids.data(), sp_offs.data(), sp_cnts.data(),
          &num_sp, dn_ids.data(), dn_offs.data(), dn_cnts.data(), &num_dn);
    });

    // Independent CPU ground truth histogram.
    std::vector<uint32_t> ref_cnt(E, 0u);
    uint32_t valid_pairs = 0u;
    for (uint32_t p = 0u; p < total_pairs; ++p) {
      if (eids[p] < E) {
        ref_cnt[eids[p]]++;
        valid_pairs++;
      }
    }
    uint32_t ref_u = 0u, ref_sp = 0u, ref_dn = 0u;
    for (uint32_t e = 0u; e < E; ++e) {
      if (ref_cnt[e] > 0u) {
        ref_u++;
        if (ref_cnt[e] <= threshold) ref_sp++;
        else ref_dn++;
      }
    }

    // Exact conservation (zero dropped experts, zero dropped token-expert pairs).
    ASSERT_EQ(num_u, ref_u);
    ASSERT_EQ(num_sp, ref_sp);
    ASSERT_EQ(num_dn, ref_dn);
    ASSERT_EQ(num_sp + num_dn, num_u);
    ASSERT_TRUE(num_sp >= expect_min_sparse);
    ASSERT_TRUE(num_dn >= expect_min_dense);

    // Strictly ascending expert IDs and exact span partition across [0, valid_pairs).
    std::vector<uint32_t> covered(valid_pairs, 0u);
    std::vector<uint32_t> pos_to_expert(valid_pairs, 0xFFFFFFFFu);
    uint32_t sum_pairs = 0u;
    for (uint32_t i = 0u; i < num_sp; ++i) {
      if (i > 0u) ASSERT_TRUE(sp_ids[i - 1u] < sp_ids[i]);
      ASSERT_TRUE(sp_cnts[i] >= 1u && sp_cnts[i] <= threshold);
      ASSERT_EQ(sp_cnts[i], ref_cnt[sp_ids[i]]);
      sum_pairs += sp_cnts[i];
      for (uint32_t j = 0u; j < sp_cnts[i]; ++j) {
        const uint32_t pos = sp_offs[i] + j;
        ASSERT_TRUE(pos < valid_pairs);
        covered[pos]++;
        pos_to_expert[pos] = sp_ids[i];
      }
    }
    for (uint32_t i = 0u; i < num_dn; ++i) {
      if (i > 0u) ASSERT_TRUE(dn_ids[i - 1u] < dn_ids[i]);
      ASSERT_TRUE(dn_cnts[i] > threshold);
      ASSERT_EQ(dn_cnts[i], ref_cnt[dn_ids[i]]);
      sum_pairs += dn_cnts[i];
      for (uint32_t j = 0u; j < dn_cnts[i]; ++j) {
        const uint32_t pos = dn_offs[i] + j;
        ASSERT_TRUE(pos < valid_pairs);
        covered[pos]++;
        pos_to_expert[pos] = dn_ids[i];
      }
    }
    ASSERT_EQ(sum_pairs, valid_pairs);
    for (uint32_t pos = 0u; pos < valid_pairs; ++pos) {
      ASSERT_EQ(covered[pos], 1u);
    }

    // Verify inverse mapping for EVERY pair p = t * top_k + s.
    for (uint32_t p = 0u; p < total_pairs; ++p) {
      if (eids[p] < E) {
        const uint32_t pos = inv_pos[p];
        ASSERT_TRUE(pos < valid_pairs);
        ASSERT_EQ(pos_to_expert[pos], eids[p]);
        ASSERT_EQ(s_toks[pos], p / top_k);
      } else {
        ASSERT_EQ(inv_pos[p], 0xFFFFFFFFu);
      }
    }

    // Verify unified union output matches v18 builder bit-for-bit on valid inputs.
    if (valid_pairs == total_pairs) {
      std::vector<uint32_t> v18_ids(total_pairs, 0u), v18_offs(total_pairs, 0u),
          v18_cnts(total_pairs, 0u), v18_toks(total_pairs, 0u), v18_inv(total_pairs, 0u);
      uint32_t v18_num = 0u;
      cl_xmx::launch_nd(1u, 1u, 256u, 16u, [&] {
        mtp_moe_build_expert_union_v18_kernel(eids.data(), M, top_k, E, v18_ids.data(),
                                              v18_offs.data(), v18_cnts.data(), v18_toks.data(),
                                              v18_inv.data(), &v18_num);
      });
      ASSERT_EQ(num_u, v18_num);
      for (uint32_t i = 0u; i < num_u; ++i) {
        ASSERT_EQ(u_ids[i], v18_ids[i]);
        ASSERT_EQ(u_offs[i], v18_offs[i]);
        ASSERT_EQ(u_cnts[i], v18_cnts[i]);
      }
      for (uint32_t p = 0u; p < total_pairs; ++p) {
        ASSERT_EQ(s_toks[p], v18_toks[p]);
        ASSERT_EQ(inv_pos[p], v18_inv[p]);
      }
    }
  };

  // 4a. Bimodal M = 12 & M = 16 with E = 256 and E = 512 (exact boundary cnt == 7 vs cnt == 8).
  for (uint32_t M : {8u, 12u, 16u}) {
    for (uint32_t E : {256u, 512u}) {
      constexpr uint32_t kTopK = 8u;
      std::vector<uint32_t> eids(M * kTopK, 0u);
      for (uint32_t t = 0u; t < M; ++t) {
        // Shared dense experts: e=3 (all M tokens -> cnt=M>=8), e=E-5 (8 tokens -> exact cnt=8!).
        eids[t * kTopK + 0u] = 3u;
        eids[t * kTopK + 1u] = (t < 8u) ? (E - 5u) : (20u + t);
        // Boundary sparse expert: e=11 hit by exactly 7 tokens (cnt == 7 <= threshold!).
        eids[t * kTopK + 2u] = (t < 7u) ? 11u : (60u + t);
        // Remaining 5 slots unique per token (cnt == 1..2).
        for (uint32_t s = 3u; s < kTopK; ++s) {
          eids[t * kTopK + s] = (100u + t * 7u + s * 13u) % E;
          if (eids[t * kTopK + s] == 3u || eids[t * kTopK + s] == 11u ||
              eids[t * kTopK + s] == E - 5u) {
            eids[t * kTopK + s] = 40u + s;
          }
        }
      }
      verify_case(eids, M, kTopK, E, /*threshold=*/7u, /*min_sparse=*/5u, /*min_dense=*/2u);
    }
  }

  // 4b. All-sparse (M = 5, distinct top-8 per token -> num_dense == 0).
  {
    std::vector<uint32_t> eids(5u * 8u);
    for (uint32_t i = 0u; i < 40u; ++i) eids[i] = (i * 5u + 7u) % 256u;
    verify_case(eids, 5u, 8u, 256u, 7u, 1u, 0u);
  }

  // 4c. All-dense (M = 12, every token hits identical 8 experts -> num_sparse == 0, num_dense == 8).
  {
    std::vector<uint32_t> eids(12u * 8u);
    for (uint32_t t = 0u; t < 12u; ++t) {
      for (uint32_t s = 0u; s < 8u; ++s) eids[t * 8u + s] = 10u + s * 19u;
    }
    verify_case(eids, 12u, 8u, 256u, 7u, 0u, 8u);
  }

  // 4d. Threshold edge cases (threshold == 0 -> all dense; out-of-range expert ID safely sentinel'd).
  {
    std::vector<uint32_t> eids(9u * 8u);
    for (uint32_t p = 0u; p < 72u; ++p) eids[p] = (p == 17u) ? 999u : ((p * 3u) % 64u);
    verify_case(eids, 9u, 8u, 256u, 7u, 1u, 0u);
    std::vector<uint32_t> valid_eids(6u * 8u);
    for (uint32_t p = 0u; p < 48u; ++p) valid_eids[p] = (p * 11u) % 128u;
    verify_case(valid_eids, 6u, 8u, 128u, 0u, 0u, 1u);
  }
}

// ============================================================================
// Test 5: Full End-to-End Bimodal Dual-Tier MoE (SIMT V4_v18 for cnt <= 7 +
//         XMX dpas 8x8x16 for cnt >= 8 + atomic-free reduce) vs FP64 CPU Ref!
//         Covers M = 8 all-sparse (num_dense == 0), M = 8 all-dense
//         (num_sparse == 0), M = 9 (8+1 XMX tail), M = 12 (flagship sym
//         gate/up + asym down W4_XE g32), and M = 16 (2-tile W4_XE g128).
// ============================================================================
ARCJET_TEST(v19_dual_tier_moe_bimodal_simt_plus_xmx_e2e_parity) {
  struct Case {
    uint32_t M;
    uint32_t E;
    uint32_t top_k;
    uint32_t H;
    uint32_t I;
    uint16_t gs;
    bool gu_zp;
    bool dn_zp;
    uint32_t num_dense_exps;
    bool all_dense;
  };
  const Case cases[] = {
      // M = 8: all-sparse (num_dense == 0 -> empty dense XMX launch must leave outputs intact)
      {8u, 64u, 8u, 128u, 64u, 32u, false, true, 0u, false},
      // M = 8: all-dense (num_sparse == 0 -> empty sparse SIMT launch must leave outputs intact)
      {8u, 64u, 8u, 128u, 64u, 32u, false, true, 8u, true},
      // M = 9: 2 dense experts (cnt = 9 -> 8+1 XMX tile + tail) + sparse cnt = 1..7
      {9u, 48u, 8u, 128u, 64u, 32u, false, true, 2u, false},
      // M = 12: flagship W4_XE(g32) sym gate/up + asym down (3 dense: cnt=8,10,12 + boundary cnt=7)
      {12u, 64u, 8u, 128u, 64u, 32u, false, true, 3u, false},
      // M = 16: W4_XE(g128) asym gate/up/down (4 dense: cnt=8,12,15,16 -> full 2-tile XMX)
      {16u, 64u, 8u, 128u, 64u, 128u, true, true, 4u, false},
  };

  for (size_t ci = 0u; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
    const auto& c = cases[ci];
    const uint32_t max_pairs = c.M * c.top_k;
    std::vector<uint8_t> wg_pack, wu_pack, wd_pack;
    std::vector<float> wg_ref, wu_ref, wd_ref;
    uint64_t wg_stride = 0u, wu_stride = 0u, wd_stride = 0u;
    pack_random_w4_exps(c.E, c.I, c.H, c.gs, c.gu_zp, 7100u + static_cast<uint32_t>(ci) * 101u,
                        wg_pack, wg_stride, wg_ref);
    pack_random_w4_exps(c.E, c.I, c.H, c.gs, c.gu_zp, 7200u + static_cast<uint32_t>(ci) * 101u,
                        wu_pack, wu_stride, wu_ref);
    pack_random_w4_exps(c.E, c.H, c.I, c.gs, c.dn_zp, 7300u + static_cast<uint32_t>(ci) * 101u,
                        wd_pack, wd_stride, wd_ref);

    const auto X = rand_f32(static_cast<size_t>(c.M) * c.H, 7400u + static_cast<uint32_t>(ci) * 37u);
    std::vector<uint32_t> eids(max_pairs, 0u);
    std::vector<float> ewts(max_pairs, 0.0f);
    std::mt19937 rng(7500u + static_cast<uint32_t>(ci) * 19u);

    // Build deterministic distinct top_k experts per token with controlled dense/sparse split.
    const uint32_t dense_pool[8] = {2u, 7u, 15u, 29u, 31u, 37u, 41u, 43u};
    for (uint32_t t = 0u; t < c.M; ++t) {
      std::vector<uint32_t> chosen;
      if (c.all_dense) {
        for (uint32_t s = 0u; s < c.top_k; ++s) chosen.push_back(dense_pool[s]);
      } else {
        // Inject shared dense experts with counts in [8, M].
        for (uint32_t d = 0u; d < c.num_dense_exps; ++d) {
          const uint32_t target_cnt =
              (d == 0u) ? c.M : std::min<uint32_t>(c.M, 8u + d * 2u);
          if (t < target_cnt) chosen.push_back(dense_pool[d]);
        }
        // Inject exact boundary sparse expert (id 5 -> cnt == min(7, M)).
        if (t < 7u) chosen.push_back(5u);
        // Fill remaining slots with distinct sparse experts (avoiding dense_pool & 5,
        // and guaranteeing each filler stays strictly sparse <= 7 even at M = 8).
        uint32_t cand = (16u + t * 7u) % c.E;
        while (chosen.size() < c.top_k) {
          bool clash = (cand == 5u);
          for (uint32_t d = 0u; d < c.num_dense_exps; ++d) {
            if (cand == dense_pool[d]) clash = true;
          }
          for (uint32_t x : chosen) {
            if (x == cand) clash = true;
          }
          if (!clash) chosen.push_back(cand);
          cand = (cand + 1u) % c.E;
        }
      }
      float sum_w = 0.0f;
      for (uint32_t s = 0u; s < c.top_k; ++s) {
        eids[t * c.top_k + s] = chosen[s];
        const float w = 0.2f + static_cast<float>(rng() % 100u) * 0.01f;
        ewts[t * c.top_k + s] = w;
        sum_w += w;
      }
      for (uint32_t s = 0u; s < c.top_k; ++s) ewts[t * c.top_k + s] /= sum_w;
    }

    const auto Y_ref = cpu_moe_swiglu_ref(X, wg_ref, wu_ref, wd_ref, eids, ewts, c.M, c.top_k, c.H,
                                          c.I);

    // Allocate single contiguous ExpertUnionScratch buffer via production sizing/binding API!
    const uint64_t sc_bytes =
        arcjet::xe::mtp::expert_union_scratch_bytes(c.M, c.top_k, c.E, c.H, c.I);
    std::vector<uint8_t> sc_raw(static_cast<size_t>(sc_bytes) + 64u, 0u);
    uintptr_t aligned_addr = (reinterpret_cast<uintptr_t>(sc_raw.data()) + 63u) & ~uintptr_t(63u);
    arcjet::xe::mtp::ExpertUnionScratch sc{};
    arcjet::xe::mtp::bind_expert_union_scratch(reinterpret_cast<void*>(aligned_addr), c.M, c.top_k,
                                               c.E, c.H, c.I, sc);

    arcjet::xe::QuantMatrixView wg_v{wg_pack.data(), arcjet::ArcjetDType::W4_XE, c.I, c.H, c.gs,
                                     c.gu_zp, wg_stride};
    arcjet::xe::QuantMatrixView wu_v{wu_pack.data(), arcjet::ArcjetDType::W4_XE, c.I, c.H, c.gs,
                                     c.gu_zp, wu_stride};
    arcjet::xe::QuantMatrixView wd_v{wd_pack.data(), arcjet::ArcjetDType::W4_XE, c.H, c.I, c.gs,
                                     c.dn_zp, wd_stride};
    const auto plan = arcjet::xe::mtp::plan_moe_dual_tier_dispatch(
        wg_v, wu_v, wd_v, c.M, c.top_k, c.E, /*dual_tier_enabled=*/true);
    ASSERT_TRUE(plan.use_dual_tier);

    // Stage 1: GPU Dual-Tier Builder
    cl_xmx::launch_nd(1u, 1u, 256u, 16u, [&] {
      mtp_moe_build_expert_union_dual_tier_kernel(
          eids.data(), c.M, c.top_k, c.E, plan.split_threshold, sc.unique_expert_ids_dev,
          sc.unique_pair_offsets_dev, sc.unique_pair_counts_dev, sc.sorted_token_ids_dev,
          sc.inv_pair_pos_dev, sc.num_unique_dev, sc.sparse_expert_ids_dev,
          sc.sparse_pair_offsets_dev, sc.sparse_pair_counts_dev, sc.num_sparse_dev,
          sc.dense_expert_ids_dev, sc.dense_pair_offsets_dev, sc.dense_pair_counts_dev,
          sc.num_dense_dev);
    });
    ASSERT_EQ(*sc.num_sparse_dev + *sc.num_dense_dev, *sc.num_unique_dev);
    ASSERT_EQ(*sc.num_dense_dev, c.num_dense_exps);
    if (c.all_dense) {
      ASSERT_EQ(*sc.num_sparse_dev, 0u);
    } else {
      ASSERT_TRUE(*sc.num_sparse_dev > 0u);
    }

    const uint32_t gsh = gs_to_shift_u32(c.gs);
    const uint32_t gu_zp = c.gu_zp ? 1u : 0u;
    const uint32_t dn_zp = c.dn_zp ? 1u : 0u;
    const uint32_t gu_kpar = (((c.H + 31u) >> 5) >= 4u) ? 2u : 1u;
    const uint32_t gu_gx = (((c.I + 7u) >> 3) + (8u / gu_kpar) - 1u) / (8u / gu_kpar);
    const uint32_t dn_kpar = (((c.I + 31u) >> 5) >= 4u) ? 2u : 1u;
    const uint32_t dn_gx = (((c.H + 7u) >> 3) + (8u / dn_kpar) - 1u) / (8u / dn_kpar);

    // Stage 2a: Sparse Gate+Up (SIMT V4_v18)
    cl_xmx::launch_nd(gu_gx, plan.max_sparse_launch, 64u, 8u, [&] {
      mtp_eu_gate_up_swiglu_w4_xe_v4_v18(
          wg_pack.data(), wu_pack.data(), gsh, gu_zp, wg_stride, wu_stride,
          sc.sparse_expert_ids_dev, sc.sparse_pair_offsets_dev, sc.sparse_pair_counts_dev,
          sc.sorted_token_ids_dev, sc.num_sparse_dev, X.data(), sc.mid_buf_dev, c.I, c.I, c.H,
          gu_kpar);
    });
    // Stage 2b: Dense Gate+Up (XMX dpas 8x8x16)
    if (plan.max_dense_launch > 0u) {
      cl_xmx::launch_nd(gu_gx, plan.max_dense_launch, 64u, 8u, [&] {
        mtp_eu_gate_up_swiglu_w4_xe_xmx(
            wg_pack.data(), wu_pack.data(), gsh, gu_zp, wg_stride, wu_stride,
            sc.dense_expert_ids_dev, sc.dense_pair_offsets_dev, sc.dense_pair_counts_dev,
            sc.sorted_token_ids_dev, sc.num_dense_dev, X.data(), sc.mid_buf_dev, c.I, c.H, gu_kpar);
      });
    }
    // Stage 3a: Sparse Down (SIMT V4_v18)
    cl_xmx::launch_nd(dn_gx, plan.max_sparse_launch, 64u, 8u, [&] {
      mtp_eu_down_w4_xe_v4_v18(
          wd_pack.data(), gsh, dn_zp, wd_stride, sc.sparse_expert_ids_dev,
          sc.sparse_pair_offsets_dev, sc.sparse_pair_counts_dev, sc.num_sparse_dev, sc.mid_buf_dev,
          sc.exp_out_buf_dev, c.H, c.I, c.I, dn_kpar);
    });
    // Stage 3b: Dense Down (XMX dpas 8x8x16)
    if (plan.max_dense_launch > 0u) {
      cl_xmx::launch_nd(dn_gx, plan.max_dense_launch, 64u, 8u, [&] {
        mtp_eu_down_w4_xe_xmx(
            wd_pack.data(), gsh, dn_zp, wd_stride, sc.dense_expert_ids_dev,
            sc.dense_pair_offsets_dev, sc.dense_pair_counts_dev, sc.num_dense_dev, sc.mid_buf_dev,
            sc.exp_out_buf_dev, c.H, c.I, dn_kpar);
      });
    }
    // Stage 4: Deterministic weighted reduction
    std::vector<float> Y_got(static_cast<size_t>(c.M) * c.H, -99.0f);
    const uint32_t red_gx = ((c.H >> 2) + 63u) / 64u;
    cl_xmx::launch_nd(red_gx, c.M, 64u, 16u, [&] {
      mtp_expert_union_reduce_kernel(sc.exp_out_buf_dev, ewts.data(), sc.inv_pair_pos_dev,
                                     Y_got.data(), c.M, c.top_k, c.H);
    });

    const double cos = cosine_sim(Y_ref, Y_got);
    const double merr = max_abs_err(Y_ref, Y_got);
    std::printf(
        "  [dual-tier] M=%2u gs=%3u zp=(%u,%u) uniq=%2u (sparse=%2u, dense=%u) cos=%.7f merr=%.6g\n",
        c.M, c.gs, gu_zp, dn_zp, *sc.num_unique_dev, *sc.num_sparse_dev, *sc.num_dense_dev, cos,
        merr);
    ASSERT_TRUE(cos >= 0.9999);
    ASSERT_TRUE(merr <= 2e-3);
  }
}

// ============================================================================
// Test 6: Static OpenCL C 3.0 outermost-scope `__local`, zero private arrays,
//         and zero `Qwen4` symbol hygiene audit across modified src/kernels/.
// ============================================================================
ARCJET_TEST(v19_dual_tier_kernel_cl30_outermost_local_and_zero_qwen4_audit) {
  // 6a. Audit `mtp_moe_build_expert_union_dual_tier_kernel` in `xe_mtp_ops.cl`.
  {
    std::ifstream ifs(ARCJET_SOURCE_DIR "/src/kernels/xe/mtp/xe_mtp_ops.cl");
    ASSERT_TRUE(ifs.is_open());
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string src = oss.str();

    const auto pos = src.find("mtp_moe_build_expert_union_dual_tier_kernel");
    ASSERT_TRUE(pos != std::string::npos);
    const auto open_brace = src.find('{', pos);
    ASSERT_TRUE(open_brace != std::string::npos);

    int depth = 0;
    size_t end_pos = open_brace;
    for (size_t i = open_brace; i < src.size(); ++i) {
      if (src[i] == '{') ++depth;
      else if (src[i] == '}') {
        --depth;
        if (depth == 0) {
          end_pos = i;
          break;
        }
      }
    }
    ASSERT_TRUE(end_pos > open_brace);
    const std::string body = src.substr(open_brace, end_pos - open_brace + 1u);

    std::istringstream lines(body);
    std::string line;
    int brace_depth = 0;
    int local_decls = 0;
    while (std::getline(lines, line)) {
      const bool has_local = (line.find("__local ") != std::string::npos);
      if (has_local) {
        ASSERT_EQ(brace_depth, 1);  // CODING_STANDARDS §3.7: outermost kernel scope ONLY
        ++local_decls;
      }
      if (!has_local) {
        for (const char* t : {"uint ", "int ", "float ", "short ", "ushort ", "char ", "uchar "}) {
          const auto tp = line.find(t);
          if (tp != std::string::npos && line.find("__global") == std::string::npos &&
              line.find("//") > tp) {
            const auto eq = line.find('=', tp);
            const auto br = line.find('[', tp);
            if (br != std::string::npos && (eq == std::string::npos || br < eq)) {
              ASSERT_TRUE(false);  // Zero private C arrays (private_size == 0)
            }
          }
        }
      }
      for (char ch : line) {
        if (ch == '{') ++brace_depth;
        else if (ch == '}') --brace_depth;
      }
    }
    ASSERT_TRUE(local_decls >= 5);
  }

  // 6b. CODING_STANDARDS §5.1: ZERO case-insensitive `qwen4` symbols in modified `src/kernels/`.
  const char* files[] = {
      ARCJET_SOURCE_DIR "/src/kernels/xe/gemv/xe_two_level_head.h",
      ARCJET_SOURCE_DIR "/src/kernels/xe/gemv/xe_two_level_head.cpp",
      ARCJET_SOURCE_DIR "/src/kernels/xe/mtp/xe_mtp_dispatch.h",
      ARCJET_SOURCE_DIR "/src/kernels/xe/mtp/xe_mtp_dispatch.cpp",
      ARCJET_SOURCE_DIR "/src/kernels/xe/mtp/xe_mtp_ops.cl",
  };
  for (const char* path : files) {
    std::ifstream ifs(path);
    ASSERT_TRUE(ifs.is_open());
    std::ostringstream oss;
    oss << ifs.rdbuf();
    std::string lower = oss.str();
    for (char& ch : lower) {
      ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    ASSERT_TRUE(lower.find("qwen4") == std::string::npos);
  }

  // 6c. CODING_STANDARDS §1.5: ZERO `std::string` allocations in T04 MoE GPU hot-path launchers.
  {
    std::ifstream ifs(ARCJET_SOURCE_DIR "/src/kernels/xe/mtp/xe_mtp_dispatch.cpp");
    ASSERT_TRUE(ifs.is_open());
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string src = oss.str();

    const char* hot_fns[] = {
        "const char* eu_simt_kernel_name(",
        "Result<void> launch_eu_gate_up_simt(",
        "Result<void> launch_eu_down_simt(",
        "Result<void> launch_eu_gate_up_xmx(",
        "Result<void> launch_eu_down_xmx(",
        "Result<void> launch_eu_reduce(",
        "Result<void> moe_build_expert_union_dual_tier(",
        "Result<void> moe_swiglu_expert_union_dual_tier(",
    };
    for (const char* sig : hot_fns) {
      const auto pos = src.find(sig);
      ASSERT_TRUE(pos != std::string::npos);
      const auto open_brace = src.find('{', pos);
      ASSERT_TRUE(open_brace != std::string::npos);
      int depth = 0;
      size_t end_pos = open_brace;
      for (size_t i = open_brace; i < src.size(); ++i) {
        if (src[i] == '{') ++depth;
        else if (src[i] == '}') {
          --depth;
          if (depth == 0) {
            end_pos = i;
            break;
          }
        }
      }
      ASSERT_TRUE(end_pos > open_brace);
      const std::string body = src.substr(open_brace, end_pos - open_brace + 1u);
      ASSERT_TRUE(body.find("std::string") == std::string::npos);
      ASSERT_TRUE(body.find("mod_mtp_name()") == std::string::npos);
    }
  }
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
