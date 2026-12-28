// S3 (v2.0): CPU thread emulation tests for production xe_dense_w8_dpas.cl against FP64 references
// decoded by the packer's own W8_XE / FP16_XE reference decoder, plus host dispatch/plan contract
// tests covering every dense and Hyper-Connection projection shape across M = 2..33.
#include "test_harness.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include "arcjet/repack_xe.h"
#include "cl_emu_types.h"
#include "xe_dense_w8_dpas.h"

using arcjet::ArcjetDType;
using arcjet::xe::QuantMatrixView;
namespace mtp = arcjet::xe::mtp;

namespace {

template <class T>
struct Aligned {
  std::vector<uint8_t> raw;
  T* p = nullptr;
  explicit Aligned(size_t n, uint8_t fill = 0u) : raw(n * sizeof(T) + 64u, fill) {
    p = reinterpret_cast<T*>((reinterpret_cast<uintptr_t>(raw.data()) + 63u) & ~uintptr_t{63u});
  }
};

struct PackedW8 {
  uint32_t N = 0u;
  uint32_t K = 0u;
  Aligned<uint8_t> packed{1u};
  std::vector<float> deq;

  PackedW8(uint32_t rows, uint32_t cols, uint32_t seed, float sigma = 0.05f)
      : N(rows), K(cols) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, sigma);
    std::vector<float> w(size_t(N) * K);
    for (float& v : w) v = nd(rng);
    std::vector<uint8_t> pk;
    ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(ArcjetDType::W8_XE, 32, N, K, w.data(), pk).ok());
    packed = Aligned<uint8_t>(pk.size(), 0xA5);
    std::copy(pk.begin(), pk.end(), packed.p);
    ASSERT_TRUE(
        arcjet::pack::dequant_xe_to_f32(ArcjetDType::W8_XE, 32, N, K, pk.data(), deq, false).ok());
  }

  QuantMatrixView view() const {
    QuantMatrixView v{};
    v.data = packed.p;
    v.dtype = ArcjetDType::W8_XE;
    v.rows = N;
    v.cols = K;
    v.group_size = 32u;
    v.has_zero_point = false;
    return v;
  }
};

struct PackedFp16 {
  uint32_t N = 0u;
  uint32_t K = 0u;
  Aligned<uint8_t> packed{1u};
  std::vector<float> deq;

  PackedFp16(uint32_t rows, uint32_t cols, uint32_t seed, float sigma = 0.05f)
      : N(rows), K(cols) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, sigma);
    std::vector<float> w(size_t(N) * K);
    for (float& v : w) v = nd(rng);
    std::vector<uint8_t> pk;
    ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(ArcjetDType::FP16_XE, 0, N, K, w.data(), pk).ok());
    packed = Aligned<uint8_t>(pk.size(), 0xA5);
    std::copy(pk.begin(), pk.end(), packed.p);
    ASSERT_TRUE(
        arcjet::pack::dequant_xe_to_f32(ArcjetDType::FP16_XE, 0, N, K, pk.data(), deq, false).ok());
  }

  QuantMatrixView view() const {
    QuantMatrixView v{};
    v.data = packed.p;
    v.dtype = ArcjetDType::FP16_XE;
    v.rows = N;
    v.cols = K;
    v.group_size = 0u;
    v.has_zero_point = false;
    return v;
  }
};

std::vector<float> make_act(uint32_t M, uint32_t K, uint32_t seed, float sigma = 1.0f) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.0f, sigma);
  std::vector<float> a(size_t(M) * K);
  for (float& v : a) v = nd(rng);
  return a;
}

std::vector<double> ref_matmul_f64(const std::vector<float>& w_deq, const std::vector<float>& a,
                                   uint32_t M, uint32_t N, uint32_t K,
                                   const std::vector<float>* c_init = nullptr, float beta = 0.0f) {
  std::vector<double> out(size_t(M) * N, 0.0);
  for (uint32_t m = 0u; m < M; ++m) {
    for (uint32_t n = 0u; n < N; ++n) {
      double acc = 0.0;
      for (uint32_t k = 0u; k < K; ++k) {
        acc += double(a[size_t(m) * K + k]) * double(w_deq[size_t(n) * K + k]);
      }
      if (beta != 0.0f && c_init != nullptr) {
        acc += double(beta) * double((*c_init)[size_t(m) * N + n]);
      }
      out[size_t(m) * N + n] = acc;
    }
  }
  return out;
}

struct ErrorMetrics {
  double max_row_rel = 0.0;
  double median_row_rel = 0.0;
  double min_cosine = 1.0;
};

ErrorMetrics measure_rows(const float* got, const std::vector<double>& ref, uint32_t M,
                          uint32_t N) {
  std::vector<double> rels;
  rels.reserve(M);
  double min_cos = 1.0;
  for (uint32_t m = 0u; m < M; ++m) {
    double err2 = 0.0, ref2 = 0.0, got2 = 0.0, dot = 0.0;
    for (uint32_t n = 0u; n < N; ++n) {
      const double g = double(got[size_t(m) * N + n]);
      const double r = ref[size_t(m) * N + n];
      if (!std::isfinite(g)) {
        return {std::numeric_limits<double>::infinity(),
                std::numeric_limits<double>::infinity(), -1.0};
      }
      err2 += (g - r) * (g - r);
      ref2 += r * r;
      got2 += g * g;
      dot += g * r;
    }
    const double rel = (ref2 > 0.0) ? std::sqrt(err2 / ref2) : std::sqrt(err2);
    rels.push_back(rel);
    if (ref2 > 0.0 && got2 > 0.0) {
      min_cos = std::min(min_cos, dot / std::sqrt(ref2 * got2));
    }
  }
  std::sort(rels.begin(), rels.end());
  return {rels.back(), rels[rels.size() / 2u], min_cos};
}

std::vector<float> run_dense_emu(const PackedW8& W, const std::vector<float>& A, uint32_t M,
                                 const std::vector<float>* C_init = nullptr, float beta = 0.0f,
                                 int force_family = 0 /* 0=plan, 1=coop, 2=kpar8 */) {
  const auto plan = mtp::dense_w8_dpas_plan(W.view(), M);
  ASSERT_TRUE(plan.kernel_name != nullptr);

  Aligned<float> a_buf(A.size());
  std::copy(A.begin(), A.end(), a_buf.p);
  Aligned<float> c_buf(size_t(M) * W.N, 0xFF);  // NaN-pattern if uninitialized!
  if (C_init != nullptr) {
    std::copy(C_init->begin(), C_init->end(), c_buf.p);
  }

  const uint32_t nb_cnt = (W.N + 7u) >> 3;
  uint32_t gx = plan.groups_x;
  uint32_t gy = plan.groups_y;
  uint32_t lx = plan.local_x;
  mtp::DenseW8DpasKernelKind kind = plan.kind;

  if (force_family == 1) {
    gx = (nb_cnt + 15u) / 16u;
    lx = 128u;
    if (M <= 4u) {
      kind = mtp::DenseW8DpasKernelKind::kCoopM4;
      gy = 1u;
    } else if (M <= 8u) {
      kind = mtp::DenseW8DpasKernelKind::kCoopM8;
      gy = 1u;
    } else {
      kind = mtp::DenseW8DpasKernelKind::kCoopM16;
      gy = (M + 15u) / 16u;
    }
  } else if (force_family == 2) {
    gx = nb_cnt;
    lx = 64u;
    if (M <= 4u) {
      kind = mtp::DenseW8DpasKernelKind::kKpar8M4;
      gy = 1u;
    } else if (M <= 8u) {
      kind = mtp::DenseW8DpasKernelKind::kKpar8M8;
      gy = 1u;
    } else {
      kind = mtp::DenseW8DpasKernelKind::kKpar8M16;
      gy = (M + 15u) / 16u;
    }
  }

  cl_xmx::launch_nd(gx, gy, lx, 8u, [&] {
    switch (kind) {
      case mtp::DenseW8DpasKernelKind::kCoopM4:
        dense_w8_emu::dense_w8_dpas_coop_m4(W.packed.p, a_buf.p, c_buf.p, M, W.N, W.K, beta);
        break;
      case mtp::DenseW8DpasKernelKind::kCoopM8:
        dense_w8_emu::dense_w8_dpas_coop_m8(W.packed.p, a_buf.p, c_buf.p, M, W.N, W.K, beta);
        break;
      case mtp::DenseW8DpasKernelKind::kCoopM16:
        dense_w8_emu::dense_w8_dpas_coop_m16(W.packed.p, a_buf.p, c_buf.p, M, W.N, W.K, beta);
        break;
      case mtp::DenseW8DpasKernelKind::kKpar8M4:
        dense_w8_emu::dense_w8_dpas_kpar8_m4(W.packed.p, a_buf.p, c_buf.p, M, W.N, W.K, beta);
        break;
      case mtp::DenseW8DpasKernelKind::kKpar8M8:
        dense_w8_emu::dense_w8_dpas_kpar8_m8(W.packed.p, a_buf.p, c_buf.p, M, W.N, W.K, beta);
        break;
      case mtp::DenseW8DpasKernelKind::kKpar8M16:
        dense_w8_emu::dense_w8_dpas_kpar8_m16(W.packed.p, a_buf.p, c_buf.p, M, W.N, W.K, beta);
        break;
      case mtp::DenseW8DpasKernelKind::kNone:
        break;
    }
  });
  return {c_buf.p, c_buf.p + size_t(M) * W.N};
}

}  // namespace

ARCJET_TEST(plan_contract_all_production_shapes) {
  alignas(64) uint8_t dummy[64] = {};
  auto make_w = [&](uint32_t N, uint32_t K, ArcjetDType dt = ArcjetDType::W8_XE,
                    uint16_t gs = 32u, bool zp = false) {
    QuantMatrixView w{};
    w.data = dummy;
    w.dtype = dt;
    w.rows = N;
    w.cols = K;
    w.group_size = gs;
    w.has_zero_point = zp;
    return w;
  };

  // Production dense projection shapes: wide (nb_cnt >= 128) -> coop, narrow (nb_cnt < 128, kb32 >= 16) -> kpar8.
  struct ShapeCase {
    uint32_t N;
    uint32_t K;
    bool expect_kpar8;
  };
  const ShapeCase cases[] = {
      {12288u, 2048u, false},  // deltanet w_qkvz
      {2048u, 4096u, false},   // deltanet w_out / qsa wo
      {64u, 2048u, true},      // deltanet w_ba
      {8192u, 2048u, false},   // qsa wq
      {512u, 2048u, true},     // shexp gate/up, qsa wk/wv/idx_q
      {128u, 2048u, true},     // qsa idx_k
      {2048u, 512u, false},    // shexp down
      {64u, 256u, false},      // small K (kb32 = 8 < 16) -> coop
  };

  for (const auto& sc : cases) {
    const auto W = make_w(sc.N, sc.K);
    ASSERT_TRUE(!mtp::dense_w8_dpas_supported(W, 0u));
    ASSERT_TRUE(!mtp::dense_w8_dpas_supported(W, 1u));
    ASSERT_TRUE(mtp::dense_w8_dpas_plan(W, 1u).kernel_name == nullptr);

    for (uint32_t M : {2u, 3u, 4u, 5u, 8u, 9u, 12u, 16u, 17u, 25u, 33u}) {
      ASSERT_TRUE(mtp::dense_w8_dpas_supported(W, M));
      const auto p = mtp::dense_w8_dpas_plan(W, M);
      ASSERT_TRUE(p.kernel_name != nullptr);
      const uint32_t nb_cnt = (sc.N + 7u) >> 3;
      if (sc.expect_kpar8) {
        ASSERT_EQ(p.local_x, 64u);
        ASSERT_EQ(p.groups_x, nb_cnt);
      } else {
        ASSERT_EQ(p.local_x, 128u);
        ASSERT_EQ(p.groups_x, (nb_cnt + 15u) / 16u);
      }
      if (M <= 4u) {
        ASSERT_EQ(p.groups_y, 1u);
        ASSERT_EQ(p.kind, sc.expect_kpar8 ? mtp::DenseW8DpasKernelKind::kKpar8M4
                                          : mtp::DenseW8DpasKernelKind::kCoopM4);
      } else if (M <= 8u) {
        ASSERT_EQ(p.groups_y, 1u);
        ASSERT_EQ(p.kind, sc.expect_kpar8 ? mtp::DenseW8DpasKernelKind::kKpar8M8
                                          : mtp::DenseW8DpasKernelKind::kCoopM8);
      } else {
        ASSERT_EQ(p.groups_y, (M + 15u) / 16u);
        ASSERT_EQ(p.kind, sc.expect_kpar8 ? mtp::DenseW8DpasKernelKind::kKpar8M16
                                          : mtp::DenseW8DpasKernelKind::kCoopM16);
      }
    }
  }

  // HC down & HC up production shapes: [260/264, 8192], [256, 8192] + [4, 8192] FP16, [8192, 256].
  const auto w_hc_dn_260 = make_w(260u, 8192u);
  const auto w_hc_dn_264 = make_w(264u, 8192u);
  const auto w_hc_dn_256 = make_w(256u, 8192u);
  const auto w_inj_fp16 = make_w(4u, 8192u, ArcjetDType::FP16_XE, 0u, false);
  const auto w_hc_up = make_w(8192u, 256u);

  ASSERT_TRUE(!mtp::dense_w8_dpas_hc_down_supported(w_hc_dn_260, nullptr, 1u, 256u, 4u));
  ASSERT_TRUE(!mtp::dense_w8_dpas_hc_up_supported(w_hc_up, 1u, 4u, 2048u));

  for (uint32_t M : {4u, 5u, 8u, 9u, 12u, 16u}) {
    const auto pd260 = mtp::dense_w8_dpas_hc_down_plan(w_hc_dn_260, nullptr, M, 256u, 4u);
    ASSERT_TRUE(pd260.kernel_name != nullptr);
    ASSERT_EQ(pd260.local_x, 64u);
    ASSERT_EQ(pd260.groups_x, 33u);

    const auto pd264 = mtp::dense_w8_dpas_hc_down_plan(w_hc_dn_264, nullptr, M, 256u, 4u);
    ASSERT_TRUE(pd264.kernel_name != nullptr);
    ASSERT_EQ(pd264.groups_x, 33u);

    const auto pd_sep = mtp::dense_w8_dpas_hc_down_plan(w_hc_dn_256, &w_inj_fp16, M, 256u, 4u);
    ASSERT_TRUE(pd_sep.kernel_name != nullptr);
    ASSERT_EQ(pd_sep.groups_x, 33u);

    const auto pu = mtp::dense_w8_dpas_hc_up_plan(w_hc_up, M, 4u, 2048u);
    ASSERT_TRUE(pu.kernel_name != nullptr);
    ASSERT_EQ(pu.local_x, 128u);
    ASSERT_EQ(pu.groups_x, 64u);
  }
}

ARCJET_TEST(dense_coop_and_kpar8_parity_across_m) {
  // Exercise BOTH coop (N=1040 => nb_cnt=130 >= 128, plus small-K N=136,K=96) and
  // kpar8 (N=64,K=512 exact w_ba-ratio and N=104,K=512 tail-N) across M = 2..17, 25.
  struct TestShape {
    uint32_t N;
    uint32_t K;
    bool expect_kpar8;
  };
  const TestShape shapes[] = {
      {1040u, 128u, false},  // coop: nb_cnt=130 (non-mult-of-16 nb_cnt tail!)
      {136u, 96u, false},    // coop: odd kb32=3 (exercises K_step=2 odd-block tail!)
      {64u, 512u, true},     // kpar8: exact w_ba N=64, kb32=16
      {104u, 544u, true},    // kpar8: nb_cnt=13, kb32=17 (non-mult-of-8 kb32)
  };

  const uint32_t Ms[] = {2u, 3u, 4u, 5u, 8u, 9u, 12u, 16u, 17u, 25u, 33u};
  double worst_max = 0.0;
  double worst_med = 0.0;
  double worst_cos = 1.0;

  for (size_t si = 0; si < sizeof(shapes) / sizeof(shapes[0]); ++si) {
    const auto& sh = shapes[si];
    const PackedW8 W(sh.N, sh.K, 100u + uint32_t(si));
    for (uint32_t M : Ms) {
      const auto p = mtp::dense_w8_dpas_plan(W.view(), M);
      ASSERT_EQ(p.local_x, sh.expect_kpar8 ? 64u : 128u);
      const auto A = make_act(M, sh.K, 1000u + uint32_t(si) * 100u + M);
      const auto got = run_dense_emu(W, A, M);
      const auto ref = ref_matmul_f64(W.deq, A, M, sh.N, sh.K);
      const auto m = measure_rows(got.data(), ref, M, sh.N);
      worst_max = std::max(worst_max, m.max_row_rel);
      worst_med = std::max(worst_med, m.median_row_rel);
      worst_cos = std::min(worst_cos, m.min_cosine);
      ASSERT_TRUE(m.max_row_rel < 1e-3);
      ASSERT_TRUE(m.median_row_rel < 1e-4);
      ASSERT_TRUE(m.min_cosine > 0.99999);
    }
  }
  std::printf("  [dense parity] worst_max=%.2e worst_med=%.2e min_cos=%.8f\n", worst_max,
              worst_med, worst_cos);
}

ARCJET_TEST(dense_tails_and_beta_accumulate) {
  // Non-multiple-of-32 K, non-multiple-of-8 N, and beta != 0 residual accumulate on BOTH families.
  struct TailCase {
    uint32_t N;
    uint32_t K;
    int family;  // 1=coop, 2=kpar8
  };
  const TailCase cases[] = {
      {13u, 37u, 1},    // coop, odd kb32=2, K tail + N tail
      {69u, 100u, 1},   // coop, kb32=4, K tail + N tail
      {29u, 523u, 2},   // kpar8, kb32=17, K tail + N tail
      {53u, 600u, 2},   // kpar8, kb32=19, K tail + N tail
  };

  for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
    const auto& tc = cases[ci];
    const PackedW8 W(tc.N, tc.K, 300u + uint32_t(ci));
    for (uint32_t M : {4u, 7u, 9u, 13u}) {
      const auto A = make_act(M, tc.K, 400u + uint32_t(ci) * 32u + M);
      const auto C0 = make_act(M, tc.N, 500u + uint32_t(ci) * 32u + M, 0.5f);

      // beta == 0.0f must overwrite NaN-filled output cleanly without propagating NaN.
      const auto got0 = run_dense_emu(W, A, M, nullptr, 0.0f, tc.family);
      const auto ref0 = ref_matmul_f64(W.deq, A, M, tc.N, tc.K);
      const auto m0 = measure_rows(got0.data(), ref0, M, tc.N);
      ASSERT_TRUE(m0.max_row_rel < 1e-3);
      ASSERT_TRUE(m0.min_cosine > 0.99999);

      // beta == 0.75f must accumulate accurately onto C0.
      const auto gotb = run_dense_emu(W, A, M, &C0, 0.75f, tc.family);
      const auto refb = ref_matmul_f64(W.deq, A, M, tc.N, tc.K, &C0, 0.75f);
      const auto mb = measure_rows(gotb.data(), refb, M, tc.N);
      ASSERT_TRUE(mb.max_row_rel < 1e-3);
      ASSERT_TRUE(mb.min_cosine > 0.99999);
    }
  }
}

ARCJET_TEST(dense_outliers_zero_nan_inf_and_extremes) {
  // Test BOTH coop (family 1) and kpar8 (family 2) on M=10 (exercises tile 0 + tile 1).
  const uint32_t M = 10u, N = 48u, K = 512u;
  const PackedW8 W(N, K, 701u);
  const auto clean_A = make_act(M, K, 702u);

  for (int fam : {1, 2}) {
    const auto clean_out = run_dense_emu(W, clean_A, M, nullptr, 0.0f, fam);
    auto bad_A = clean_A;
    const float inf = std::numeric_limits<float>::infinity();
    std::fill_n(&bad_A[1u * K], K, 0.0f);                           // row 1: all zero
    bad_A[2u * K + 37u] = std::numeric_limits<float>::quiet_NaN();  // row 2: one NaN
    bad_A[3u * K + 511u] = -inf;                                    // row 3: one -Inf
    for (uint32_t k = 0u; k < K; ++k) {
      bad_A[4u * K + k] *= 1e12f;   // row 4: huge finite
      bad_A[5u * K + k] *= 1e-12f;  // row 5: tiny finite
      bad_A[6u * K + k] *= 1e-35f;  // row 6: subnormal finite
    }
    bad_A[7u * K + 19u] = 1.0e4f;   // row 7: +1e4 outlier in 1 channel
    bad_A[8u * K + 200u] = -1.0e4f; // row 8: -1e4 outlier in tile 1

    const auto out = run_dense_emu(W, bad_A, M, nullptr, 0.0f, fam);
    const auto ref = ref_matmul_f64(W.deq, bad_A, M, N, K);

    for (uint32_t n = 0u; n < N; ++n) {
      // Neighbor clean rows (0 and 9) must be BIT-IDENTICAL to clean run.
      ASSERT_EQ(out[0u * N + n], clean_out[0u * N + n]);
      ASSERT_EQ(out[9u * N + n], clean_out[9u * N + n]);
      // Row 1 (all zero) must be exact 0.0f (no spurious NaN).
      ASSERT_EQ(out[1u * N + n], 0.0f);
      // Rows 2 and 3 (NaN / Inf) must propagate NaN across the entire row.
      ASSERT_TRUE(std::isnan(out[2u * N + n]));
      ASSERT_TRUE(std::isnan(out[3u * N + n]));
      // Row 6 (subnormal 1e-35) must stay finite (no NaN/Inf).
      ASSERT_TRUE(std::isfinite(out[6u * N + n]));
    }

    for (uint32_t r : {4u, 5u, 7u, 8u}) {
      double e2 = 0.0, s2 = 0.0;
      for (uint32_t n = 0u; n < N; ++n) {
        const double d = double(out[r * N + n]) - ref[r * N + n];
        e2 += d * d;
        s2 += ref[r * N + n] * ref[r * N + n];
      }
      const double rel = std::sqrt(e2 / s2);
      ASSERT_TRUE(std::isfinite(rel));
      ASSERT_TRUE(rel < 1e-3);
    }
  }
}

ARCJET_TEST(hc_down_fused_and_separate_fp16_inject) {
  // Test both fused W8_XE [hc_lowrank+hc_count, K] and separate W8_XE [hc_lowrank, K] + FP16_XE
  // [hc_count, K], plus inject_out == nullptr and non-multiple-of-32 K.
  const uint32_t hc_lowrank = 64u;
  const uint32_t hc_count = 4u;
  const float inv_hc = 1.0f / float(hc_count);

  for (uint32_t K : {512u, 523u}) {
    const PackedW8 W_fused(hc_lowrank + hc_count, K, 801u + K);
    const PackedW8 W_lr(hc_lowrank, K, 802u + K);
    const PackedFp16 W_inj(hc_count, K, 803u + K);

    for (uint32_t M : {4u, 5u, 8u, 9u, 12u, 16u, 17u}) {
      const auto X = make_act(M, K, 900u + K + M);
      Aligned<float> x_buf(X.size());
      std::copy(X.begin(), X.end(), x_buf.p);

      // 1. Fused W8_XE (hc_lowrank + hc_count rows)
      {
        const auto plan =
            mtp::dense_w8_dpas_hc_down_plan(W_fused.view(), nullptr, M, hc_lowrank, hc_count);
        ASSERT_TRUE(plan.kernel_name != nullptr);
        Aligned<float> lo(size_t(M) * hc_lowrank, 0xFF);
        Aligned<float> inj(size_t(M) * hc_count, 0xFF);
        cl_xmx::launch_nd(plan.groups_x, plan.groups_y, plan.local_x, 8u, [&] {
          if (M <= 4u) {
            dense_w8_emu::hc_down_w8_dpas_m4(W_fused.packed.p, nullptr, x_buf.p, lo.p, inj.p, M,
                                             W_fused.N, K, hc_lowrank, hc_count);
          } else if (M <= 8u) {
            dense_w8_emu::hc_down_w8_dpas_m8(W_fused.packed.p, nullptr, x_buf.p, lo.p, inj.p, M,
                                             W_fused.N, K, hc_lowrank, hc_count);
          } else {
            dense_w8_emu::hc_down_w8_dpas_m16(W_fused.packed.p, nullptr, x_buf.p, lo.p, inj.p, M,
                                              W_fused.N, K, hc_lowrank, hc_count);
          }
        });

        const auto raw = ref_matmul_f64(W_fused.deq, X, M, W_fused.N, K);
        std::vector<double> ref_lo(size_t(M) * hc_lowrank);
        std::vector<double> ref_inj(size_t(M) * hc_count);
        for (uint32_t m = 0u; m < M; ++m) {
          for (uint32_t r = 0u; r < hc_lowrank; ++r) {
            const double v = raw[size_t(m) * W_fused.N + r] * double(inv_hc);
            ref_lo[size_t(m) * hc_lowrank + r] = v / (1.0 + std::exp(-v));
          }
          for (uint32_t h = 0u; h < hc_count; ++h) {
            ref_inj[size_t(m) * hc_count + h] =
                raw[size_t(m) * W_fused.N + hc_lowrank + h] * double(inv_hc);
          }
        }
        const auto m_lo = measure_rows(lo.p, ref_lo, M, hc_lowrank);
        const auto m_inj = measure_rows(inj.p, ref_inj, M, hc_count);
        ASSERT_TRUE(m_lo.max_row_rel < 1e-3 && m_lo.min_cosine > 0.99999);
        ASSERT_TRUE(m_inj.max_row_rel < 1e-3 && m_inj.min_cosine > 0.99999);
      }

      // 2. Separate FP16_XE inject
      {
        const auto inj_v = W_inj.view();
        const auto plan =
            mtp::dense_w8_dpas_hc_down_plan(W_lr.view(), &inj_v, M, hc_lowrank, hc_count);
        ASSERT_TRUE(plan.kernel_name != nullptr);
        Aligned<float> lo(size_t(M) * hc_lowrank, 0xFF);
        Aligned<float> inj(size_t(M) * hc_count, 0xFF);
        cl_xmx::launch_nd(plan.groups_x, plan.groups_y, plan.local_x, 8u, [&] {
          if (M <= 4u) {
            dense_w8_emu::hc_down_w8_dpas_m4(W_lr.packed.p, W_inj.packed.p, x_buf.p, lo.p, inj.p, M,
                                             W_lr.N, K, hc_lowrank, hc_count);
          } else if (M <= 8u) {
            dense_w8_emu::hc_down_w8_dpas_m8(W_lr.packed.p, W_inj.packed.p, x_buf.p, lo.p, inj.p, M,
                                             W_lr.N, K, hc_lowrank, hc_count);
          } else {
            dense_w8_emu::hc_down_w8_dpas_m16(W_lr.packed.p, W_inj.packed.p, x_buf.p, lo.p, inj.p,
                                              M, W_lr.N, K, hc_lowrank, hc_count);
          }
        });
        const auto raw_lr = ref_matmul_f64(W_lr.deq, X, M, hc_lowrank, K);
        const auto raw_inj = ref_matmul_f64(W_inj.deq, X, M, hc_count, K);
        std::vector<double> ref_lo(size_t(M) * hc_lowrank);
        std::vector<double> ref_inj(size_t(M) * hc_count);
        for (uint32_t m = 0u; m < M; ++m) {
          for (uint32_t r = 0u; r < hc_lowrank; ++r) {
            const double v = raw_lr[size_t(m) * hc_lowrank + r] * double(inv_hc);
            ref_lo[size_t(m) * hc_lowrank + r] = v / (1.0 + std::exp(-v));
          }
          for (uint32_t h = 0u; h < hc_count; ++h) {
            ref_inj[size_t(m) * hc_count + h] = raw_inj[size_t(m) * hc_count + h] * double(inv_hc);
          }
        }
        const auto m_lo = measure_rows(lo.p, ref_lo, M, hc_lowrank);
        const auto m_inj = measure_rows(inj.p, ref_inj, M, hc_count);
        ASSERT_TRUE(m_lo.max_row_rel < 1e-3 && m_lo.min_cosine > 0.99999);
        ASSERT_TRUE(m_inj.max_row_rel < 1e-4 && m_inj.min_cosine > 0.999999);
      }

      // 3. Fused without inject_out (inject_out == nullptr)
      {
        const auto plan = mtp::dense_w8_dpas_hc_down_plan(W_lr.view(), nullptr, M, hc_lowrank,
                                                          hc_count, /*has_inject_out=*/false);
        ASSERT_TRUE(plan.kernel_name != nullptr);
        Aligned<float> lo(size_t(M) * hc_lowrank, 0xFF);
        cl_xmx::launch_nd(plan.groups_x, plan.groups_y, plan.local_x, 8u, [&] {
          if (M <= 4u) {
            dense_w8_emu::hc_down_w8_dpas_m4(W_lr.packed.p, nullptr, x_buf.p, lo.p, nullptr, M,
                                             W_lr.N, K, hc_lowrank, hc_count);
          } else if (M <= 8u) {
            dense_w8_emu::hc_down_w8_dpas_m8(W_lr.packed.p, nullptr, x_buf.p, lo.p, nullptr, M,
                                             W_lr.N, K, hc_lowrank, hc_count);
          } else {
            dense_w8_emu::hc_down_w8_dpas_m16(W_lr.packed.p, nullptr, x_buf.p, lo.p, nullptr, M,
                                              W_lr.N, K, hc_lowrank, hc_count);
          }
        });
        const auto raw_lr = ref_matmul_f64(W_lr.deq, X, M, hc_lowrank, K);
        std::vector<double> ref_lo(size_t(M) * hc_lowrank);
        for (size_t i = 0; i < ref_lo.size(); ++i) {
          const double v = raw_lr[i] * double(inv_hc);
          ref_lo[i] = v / (1.0 + std::exp(-v));
        }
        const auto m_lo = measure_rows(lo.p, ref_lo, M, hc_lowrank);
        ASSERT_TRUE(m_lo.max_row_rel < 1e-3 && m_lo.min_cosine > 0.99999);
      }
    }
  }
}

ARCJET_TEST(hc_up_mix_collapse_parity) {
  // Test hc_count = 4 (exact Qwen4 stream count, nb_d_per_wg = 4) AND hc_count = 3 (non-power-of-2,
  // tests idle-SG barrier participation & nb_d tail) with both K = 256 (exact) and K = 100 (tail).
  struct HcUpCase {
    uint32_t hc_count;
    uint32_t D;
    uint32_t K;
  };
  const HcUpCase cases[] = {
      {4u, 128u, 256u},  // exact hc_count=4, K=256 (kb32=8)
      {4u, 104u, 100u},  // hc_count=4, nb_d_cnt=13 (tail WG!), K=100 (odd tail!)
      {3u, 88u, 96u},    // hc_count=3 (15 active SGs + 1 idle SG per WG!), odd kb32=3
  };

  for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
    const auto& hc = cases[ci];
    const PackedW8 W_up(hc.hc_count * hc.D, hc.K, 1200u + uint32_t(ci));
    for (uint32_t M : {4u, 5u, 8u, 9u, 12u, 16u, 17u}) {
      const auto plan = mtp::dense_w8_dpas_hc_up_plan(W_up.view(), M, hc.hc_count, hc.D);
      ASSERT_TRUE(plan.kernel_name != nullptr);

      const auto lo = make_act(M, hc.K, 1300u + uint32_t(ci) * 32u + M);
      const auto x_norm = make_act(M, hc.hc_count * hc.D, 1400u + uint32_t(ci) * 32u + M);
      Aligned<float> lo_buf(lo.size()), xn_buf(x_norm.size());
      Aligned<float> out_buf(size_t(M) * hc.D, 0xFF);
      std::copy(lo.begin(), lo.end(), lo_buf.p);
      std::copy(x_norm.begin(), x_norm.end(), xn_buf.p);

      cl_xmx::launch_nd(plan.groups_x, plan.groups_y, plan.local_x, 8u, [&] {
        if (M <= 4u) {
          dense_w8_emu::hc_up_w8_dpas_m4(W_up.packed.p, lo_buf.p, xn_buf.p, out_buf.p, M, hc.D,
                                         hc.K, hc.hc_count);
        } else if (M <= 8u) {
          dense_w8_emu::hc_up_w8_dpas_m8(W_up.packed.p, lo_buf.p, xn_buf.p, out_buf.p, M, hc.D,
                                         hc.K, hc.hc_count);
        } else {
          dense_w8_emu::hc_up_w8_dpas_m16(W_up.packed.p, lo_buf.p, xn_buf.p, out_buf.p, M, hc.D,
                                          hc.K, hc.hc_count);
        }
      });

      const auto gates = ref_matmul_f64(W_up.deq, lo, M, hc.hc_count * hc.D, hc.K);
      std::vector<double> ref(size_t(M) * hc.D, 0.0);
      const double inv_hc = 1.0 / double(hc.hc_count);
      for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t d = 0u; d < hc.D; ++d) {
          double sum = 0.0;
          for (uint32_t s = 0u; s < hc.hc_count; ++s) {
            const double g = gates[size_t(m) * (hc.hc_count * hc.D) + size_t(s) * hc.D + d];
            const double sig = 1.0 / (1.0 + std::exp(-g));
            const double xv = x_norm[size_t(m) * (hc.hc_count * hc.D) + size_t(s) * hc.D + d];
            sum += xv * sig;
          }
          ref[size_t(m) * hc.D + d] = sum * inv_hc;
        }
      }
      const auto err = measure_rows(out_buf.p, ref, M, hc.D);
      ASSERT_TRUE(err.max_row_rel < 1e-3);
      ASSERT_TRUE(err.median_row_rel < 1e-4);
      ASSERT_TRUE(err.min_cosine > 0.99999);
    }
  }
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
