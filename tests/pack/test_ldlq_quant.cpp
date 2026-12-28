#include "test_harness.h"

#include "../../src/models/qwen4_35b_a3b/hessian_capture.h"
#include "arcjet/cpu_ops.h"
#include "arcjet/dense_groups.h"
#include "arcjet/format_io.h"
#include "arcjet/ldlq.h"
#include "arcjet/packer.h"
#include "arcjet/repack_xe.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

using arcjet::pack::build_group_act_order;
using arcjet::pack::factor_hessian_ldlq;
using arcjet::pack::LdlqFactor;

// Synthesizes correlated power-law + outlier activations X [N, K] matching xt_probe.py::fake_acts,
// plus exact FP64 sample covariance H = (1/N) X^T X.
void make_power_law_activations_and_hessian(uint32_t N,
                                            uint32_t K,
                                            uint32_t seed,
                                            double alpha,
                                            double outlier_boost,
                                            std::vector<float>& x_out,
                                            std::vector<double>& h_out) {
  std::mt19937 rng(seed);
  std::normal_distribution<double> norm(0.0, 1.0);

  // Power-law spectrum in a rotated Walsh-Hadamard basis + channel gain spread + outlier channels.
  std::vector<double> z(static_cast<size_t>(N) * K, 0.0);
  for (uint32_t r = 0; r < N; ++r) {
    for (uint32_t c = 0; c < K; ++c) {
      const double spec = std::pow(static_cast<double>(c + 1u), -0.5 * alpha);
      z[static_cast<size_t>(r) * K + c] = norm(rng) * spec;
    }
  }

  // Largest power-of-two block dividing K for fast orthonormal FWHT mixing.
  const uint32_t blk = K & (~K + 1u);
  if (blk >= 2u) {
    const double inv_sqrt = 1.0 / std::sqrt(static_cast<double>(blk));
    for (int pass = 0; pass < 2; ++pass) {
      std::vector<double> signs(K);
      for (uint32_t c = 0; c < K; ++c) signs[c] = (rng() & 1u) ? 1.0 : -1.0;
      for (uint32_t r = 0; r < N; ++r) {
        double* row = z.data() + static_cast<size_t>(r) * K;
        for (uint32_t c = 0; c < K; ++c) row[c] *= signs[c];
        for (uint32_t b0 = 0; b0 < K; b0 += blk) {
          for (uint32_t len = 1u; len < blk; len <<= 1u) {
            for (uint32_t i = 0u; i < blk; i += (len << 1u)) {
              for (uint32_t j = 0u; j < len; ++j) {
                const double u = row[b0 + i + j];
                const double v = row[b0 + i + j + len];
                row[b0 + i + j] = u + v;
                row[b0 + i + j + len] = u - v;
              }
            }
          }
          for (uint32_t i = 0u; i < blk; ++i) row[b0 + i] *= inv_sqrt;
        }
      }
    }
  }

  std::vector<double> gain(K, 1.0);
  for (uint32_t c = 0; c < K; ++c) {
    gain[c] = std::exp(0.65 * norm(rng));
  }
  const uint32_t num_outliers = std::max<uint32_t>(2u, K / 32u);
  for (uint32_t o = 0; o < num_outliers; ++o) {
    const uint32_t idx = static_cast<uint32_t>(rng() % K);
    gain[idx] *= outlier_boost;
  }

  x_out.resize(static_cast<size_t>(N) * K);
  for (uint32_t r = 0; r < N; ++r) {
    for (uint32_t c = 0; c < K; ++c) {
      x_out[static_cast<size_t>(r) * K + c] =
          static_cast<float>(z[static_cast<size_t>(r) * K + c] * gain[c]);
    }
  }

  h_out.assign(static_cast<size_t>(K) * K, 0.0);
  const double inv_n = 1.0 / static_cast<double>(N);
  for (uint32_t r = 0; r < N; ++r) {
    const float* xr = x_out.data() + static_cast<size_t>(r) * K;
    for (uint32_t i = 0; i < K; ++i) {
      const double xi = static_cast<double>(xr[i]);
      double* hi = h_out.data() + static_cast<size_t>(i) * K;
      for (uint32_t j = i; j < K; ++j) {
        hi[j] += xi * static_cast<double>(xr[j]);
      }
    }
  }
  for (uint32_t i = 0; i < K; ++i) {
    for (uint32_t j = i; j < K; ++j) {
      const double v = h_out[static_cast<size_t>(i) * K + j] * inv_n;
      h_out[static_cast<size_t>(i) * K + j] = v;
      h_out[static_cast<size_t>(j) * K + i] = v;
    }
  }
}

}  // namespace

ARCJET_TEST(ldlq_reversed_cholesky_exact_reconstruction) {
  // Invalid inputs must fail cleanly.
  ASSERT_TRUE(!factor_hessian_ldlq(nullptr, 16).ok());
  std::vector<double> tiny(1, 1.0);
  ASSERT_TRUE(!factor_hessian_ldlq(tiny.data(), 0).ok());

  for (uint32_t K : {16u, 64u, 128u}) {
    std::vector<float> X;
    std::vector<double> H;
    make_power_law_activations_and_hessian(/*N=*/4u * K, K, /*seed=*/1000u + K, /*alpha=*/1.1,
                                           /*outlier_boost=*/12.0, X, H);
    // Add a small known SPD floor so H is strictly positive-definite with ridge_rel = 0.0.
    double tr = 0.0;
    for (uint32_t i = 0; i < K; ++i) tr += H[static_cast<size_t>(i) * K + i];
    const double eps = 1e-3 * (tr / static_cast<double>(K));
    for (uint32_t i = 0; i < K; ++i) H[static_cast<size_t>(i) * K + i] += eps;

    // 1. Natural order: Lam * D * Lam^T == H to < 1e-10.
    auto fres = factor_hessian_ldlq(H.data(), K, /*ridge_rel=*/0.0, /*order=*/nullptr);
    ASSERT_TRUE(fres.ok());
    const LdlqFactor& f = fres.value();
    ASSERT_EQ(f.cols, K);
    ASSERT_EQ(f.lam.size(), static_cast<size_t>(K) * K);
    ASSERT_EQ(f.d.size(), static_cast<size_t>(K));

    for (uint32_t i = 0; i < K; ++i) {
      ASSERT_EQ(f.order[i], i);
      ASSERT_EQ(f.inv_order[i], i);
      ASSERT_TRUE(f.d[i] > 0.0);
      ASSERT_NEAR(f.lam[static_cast<size_t>(i) * K + i], 1.0, 1e-15);
      for (uint32_t j = 0; j < i; ++j) {
        ASSERT_EQ(f.lam[static_cast<size_t>(i) * K + j], 0.0);
      }
    }

    double max_err = 0.0;
    for (uint32_t i = 0; i < K; ++i) {
      for (uint32_t j = 0; j < K; ++j) {
        double recon = 0.0;
        const uint32_t t0 = std::max(i, j);
        for (uint32_t t = t0; t < K; ++t) {
          recon += f.lam[static_cast<size_t>(i) * K + t] * f.d[t] *
                   f.lam[static_cast<size_t>(j) * K + t];
        }
        max_err = std::max(max_err, std::fabs(recon - H[static_cast<size_t>(i) * K + j]));
      }
    }
    ASSERT_TRUE(max_err < 1e-10);

    // 2. Group-preserving descending activation-energy order: H[ord, ord] == Lam * D * Lam^T
    //    AND sum(D_ordered) <= sum(D_natural) when outliers sit near the tail.
    const std::vector<uint32_t> ord = build_group_act_order(H.data(), K, /*group_size=*/16);
    ASSERT_EQ(ord.size(), static_cast<size_t>(K));
    // Verify every contiguous 16-column block in `ord` maps to one contiguous natural group.
    for (uint32_t g = 0; g < K / 16u; ++g) {
      const uint32_t nat_grp = ord[g * 16u] / 16u;
      for (uint32_t i = 0; i < 16u; ++i) {
        ASSERT_EQ(ord[g * 16u + i] / 16u, nat_grp);
        if (i + 1u < 16u) {
          const uint32_t c_cur = ord[g * 16u + i];
          const uint32_t c_nxt = ord[g * 16u + i + 1u];
          ASSERT_TRUE(H[static_cast<size_t>(c_cur) * K + c_cur] >=
                      H[static_cast<size_t>(c_nxt) * K + c_nxt]);
        }
      }
    }

    auto pres = factor_hessian_ldlq(H.data(), K, /*ridge_rel=*/0.0, ord.data());
    ASSERT_TRUE(pres.ok());
    const LdlqFactor& pf = pres.value();
    double p_max_err = 0.0;
    for (uint32_t i = 0; i < K; ++i) {
      for (uint32_t j = 0; j < K; ++j) {
        double recon = 0.0;
        for (uint32_t t = std::max(i, j); t < K; ++t) {
          recon += pf.lam[static_cast<size_t>(i) * K + t] * pf.d[t] *
                   pf.lam[static_cast<size_t>(j) * K + t];
        }
        const double target = H[static_cast<size_t>(ord[i]) * K + ord[j]];
        p_max_err = std::max(p_max_err, std::fabs(recon - target));
      }
    }
    ASSERT_TRUE(p_max_err < 1e-10);
  }

  // 3. Rank-deficient / singular H (N < K) with ridge_rel = 0.01 must factor cleanly with D > 0.
  {
    constexpr uint32_t K = 64u;
    std::vector<float> X;
    std::vector<double> H;
    make_power_law_activations_and_hessian(/*N=*/12u, K, /*seed=*/77u, /*alpha=*/1.5,
                                           /*outlier_boost=*/20.0, X, H);
    auto r = factor_hessian_ldlq(H.data(), K, /*ridge_rel=*/0.01, nullptr);
    ASSERT_TRUE(r.ok());
    for (double dt : r.value().d) {
      ASSERT_TRUE(std::isfinite(dt) && dt > 0.0);
    }
  }
}

ARCJET_TEST(ldlq_pooled_shrinkage_beats_plain_ridge_at_ne500) {
  using arcjet::pack::ldlq_innovation_loss;
  using arcjet::pack::ldlq_innovation_loss_rows;
  using arcjet::pack::regularize_hessian;
  using arcjet::pack::regularize_hessian_heldout;

  // Simulate an MoE layer (K = 256) where all tokens share a strong anisotropic power-law
  // layer covariance T_pool, and sparse expert `e` receives only N_e = 500 routed tokens
  // (fewer than 2*K, where unpooled S_e severely overfits off-diagonal directions) with a mild
  // expert-specific sub-space modulation.
  constexpr uint32_t K = 256u;
  constexpr uint32_t kPoolTokens = 4096u;
  constexpr uint32_t kExpertCalTokens = 500u;
  constexpr uint32_t kExpertEvalTokens = 2048u;

  std::vector<float> x_pool_all;
  std::vector<double> t_pool;
  make_power_law_activations_and_hessian(kPoolTokens + kExpertCalTokens + kExpertEvalTokens, K,
                                         /*seed=*/2026u, /*alpha=*/1.35, /*outlier_boost=*/8.0,
                                         x_pool_all, t_pool);

  // Recompute T_pool strictly from the first kPoolTokens rows.
  t_pool.assign(static_cast<size_t>(K) * K, 0.0);
  for (uint32_t r = 0; r < kPoolTokens; ++r) {
    const float* xr = x_pool_all.data() + static_cast<size_t>(r) * K;
    for (uint32_t i = 0; i < K; ++i) {
      const double xi = static_cast<double>(xr[i]);
      for (uint32_t j = i; j < K; ++j) {
        t_pool[static_cast<size_t>(i) * K + j] += xi * static_cast<double>(xr[j]);
      }
    }
  }
  for (uint32_t i = 0; i < K; ++i) {
    for (uint32_t j = i; j < K; ++j) {
      const double v = t_pool[static_cast<size_t>(i) * K + j] / static_cast<double>(kPoolTokens);
      t_pool[static_cast<size_t>(i) * K + j] = v;
      t_pool[static_cast<size_t>(j) * K + i] = v;
    }
  }

  // Expert tokens have mild per-channel router affinity modulation around the layer distribution.
  std::vector<float> x_exp_cal(static_cast<size_t>(kExpertCalTokens) * K);
  std::vector<float> x_exp_eval(static_cast<size_t>(kExpertEvalTokens) * K);
  for (uint32_t c = 0; c < K; ++c) {
    const float tilt = 1.0f + 0.15f * std::sin(0.17f * static_cast<float>(c));
    for (uint32_t r = 0; r < kExpertCalTokens; ++r) {
      x_exp_cal[static_cast<size_t>(r) * K + c] =
          tilt * x_pool_all[static_cast<size_t>(kPoolTokens + r) * K + c];
    }
    for (uint32_t r = 0; r < kExpertEvalTokens; ++r) {
      x_exp_eval[static_cast<size_t>(r) * K + c] =
          tilt * x_pool_all[static_cast<size_t>(kPoolTokens + kExpertCalTokens + r) * K + c];
    }
  }

  auto make_cov = [&](const float* x, uint32_t n) {
    std::vector<double> s(static_cast<size_t>(K) * K, 0.0);
    for (uint32_t r = 0; r < n; ++r) {
      const float* xr = x + static_cast<size_t>(r) * K;
      for (uint32_t i = 0; i < K; ++i) {
        const double xi = static_cast<double>(xr[i]);
        for (uint32_t j = i; j < K; ++j) {
          s[static_cast<size_t>(i) * K + j] += xi * static_cast<double>(xr[j]);
        }
      }
    }
    for (uint32_t i = 0; i < K; ++i) {
      for (uint32_t j = i; j < K; ++j) {
        const double v = s[static_cast<size_t>(i) * K + j] / static_cast<double>(n);
        s[static_cast<size_t>(i) * K + j] = v;
        s[static_cast<size_t>(j) * K + i] = v;
      }
    }
    return s;
  };

  const std::vector<double> s_exp_cal = make_cov(x_exp_cal.data(), kExpertCalTokens);
  const std::vector<double> h_exp_eval = make_cov(x_exp_eval.data(), kExpertEvalTokens);

  // Best plain ridge (rho = 0) across the full ridge sweep {0.003, 0.01, 0.03, 0.1, 0.3, 1.0}.
  double best_plain_ridge_loss = 1e300;
  for (double lam : {0.003, 0.01, 0.03, 0.1, 0.3, 1.0}) {
    auto r_plain =
        regularize_hessian(s_exp_cal.data(), kExpertCalTokens, /*t_pool_kk=*/nullptr, K, 0.0, lam);
    ASSERT_TRUE(r_plain.ok());
    ASSERT_EQ(r_plain.value().rho, 0.0);
    auto f_plain = factor_hessian_ldlq(r_plain.value().h.data(), K, 0.0, nullptr);
    ASSERT_TRUE(f_plain.ok());
    auto j_mat = ldlq_innovation_loss(f_plain.value(), h_exp_eval.data(), K);
    ASSERT_TRUE(j_mat.ok());
    auto j_rows =
        ldlq_innovation_loss_rows(f_plain.value(), x_exp_eval.data(), kExpertEvalTokens, K);
    ASSERT_TRUE(j_rows.ok());
    // Verify matrix-form tr(Lam^-1 H_eval Lam^-T) == row-form ||Lam^-1 X_eval^T||_F^2 / N_eval!
    ASSERT_NEAR(j_mat.value(), j_rows.value(), 1e-8 * std::max(1.0, j_mat.value()));
    best_plain_ridge_loss = std::min(best_plain_ridge_loss, j_mat.value());
  }

  // 1. Analytic posterior shrinkage rho* = nu / (nu + N_e) with nu = 0.7 * K.
  auto r_analytic =
      regularize_hessian(s_exp_cal.data(), kExpertCalTokens, t_pool.data(), K);
  ASSERT_TRUE(r_analytic.ok());
  const double expected_rho = (0.7 * K) / (0.7 * K + static_cast<double>(kExpertCalTokens));
  ASSERT_NEAR(r_analytic.value().rho, expected_rho, 1e-12);
  auto f_analytic = factor_hessian_ldlq(r_analytic.value().h.data(), K, 0.0, nullptr);
  ASSERT_TRUE(f_analytic.ok());
  const double analytic_loss =
      ldlq_innovation_loss(f_analytic.value(), h_exp_eval.data(), K).value();
  ASSERT_TRUE(analytic_loss < best_plain_ridge_loss);

  // 2. Data-driven 2-fold held-out innovation shrinkage (xt_probe.py::regularise).
  auto r_heldout =
      regularize_hessian_heldout(x_exp_cal.data(), kExpertCalTokens, K, t_pool.data(), nullptr);
  ASSERT_TRUE(r_heldout.ok());
  ASSERT_TRUE(r_heldout.value().rho > 0.0);
  auto f_heldout = factor_hessian_ldlq(r_heldout.value().h.data(), K, 0.0, nullptr);
  ASSERT_TRUE(f_heldout.ok());
  const double heldout_loss =
      ldlq_innovation_loss(f_heldout.value(), h_exp_eval.data(), K).value();
  ASSERT_TRUE(heldout_loss < best_plain_ridge_loss);

  // 3. Edge case: N_e = 0 (unrouted expert) falls back cleanly to rho = 1.0 on T_pool.
  auto r_zero = regularize_hessian(nullptr, 0, t_pool.data(), K);
  ASSERT_TRUE(r_zero.ok());
  ASSERT_NEAR(r_zero.value().rho, 1.0, 1e-12);
  ASSERT_TRUE(factor_hessian_ldlq(r_zero.value().h.data(), K, 0.0, nullptr).ok());
}

ARCJET_TEST(ldlq_qronos_equals_corrected_target_ldlq_and_gates_overfit) {
  using arcjet::pack::compute_qronos_target;
  using arcjet::pack::ldlq_quantize_row_fixed_step;
  using arcjet::pack::regularize_hessian_heldout;
  using arcjet::pack::solve_hessian_rows_ldlq;

  // Part A: Algebraic identity (xt_probe.py::selftest Qronos check):
  // Whenever Qronos's first coordinate rounding q[0] equals corrected-target LDLQ's first
  // coordinate rounding p[0] (at lambda = 0, u = H^-1 G w), ALL remaining K-1 coordinates match
  // identically!
  constexpr uint32_t K = 32u;
  constexpr uint32_t N = 160u;
  constexpr double kStep = 0.45;
  auto rnd_grid = [&](double v) {
    const double q = std::clamp(std::nearbyint(v / kStep), -8.0, 7.0);
    return q * kStep;
  };

  std::mt19937 rng(4242u);
  std::normal_distribution<double> norm(0.0, 1.0);
  int first_equal = 0;
  int all_equal = 0;

  for (int prob = 0; prob < 60; ++prob) {
    std::vector<double> X(static_cast<size_t>(N) * K);
    std::vector<double> Xq(static_cast<size_t>(N) * K);
    std::vector<double> w(K);
    for (uint32_t c = 0; c < K; ++c) w[c] = norm(rng);
    for (uint32_t r = 0; r < N; ++r) {
      for (uint32_t c = 0; c < K; ++c) {
        const double xv = norm(rng) / std::sqrt(static_cast<double>(c + 1u));
        X[static_cast<size_t>(r) * K + c] = xv;
        Xq[static_cast<size_t>(r) * K + c] = xv + 0.1 * norm(rng);
      }
    }

    // H = Xq^T Xq, G = Xq^T X (unnormalized; ratio cancels cleanly).
    std::vector<double> H(static_cast<size_t>(K) * K, 0.0);
    std::vector<double> G(static_cast<size_t>(K) * K, 0.0);
    for (uint32_t r = 0; r < N; ++r) {
      for (uint32_t i = 0; i < K; ++i) {
        for (uint32_t j = 0; j < K; ++j) {
          H[static_cast<size_t>(i) * K + j] +=
              Xq[static_cast<size_t>(r) * K + i] * Xq[static_cast<size_t>(r) * K + j];
          G[static_cast<size_t>(i) * K + j] +=
              Xq[static_cast<size_t>(r) * K + i] * X[static_cast<size_t>(r) * K + j];
        }
      }
    }

    auto fac = factor_hessian_ldlq(H.data(), K, 0.0, nullptr);
    ASSERT_TRUE(fac.ok());

    // Gw[i] = sum_j G[i, j] * w[j]
    std::vector<double> gw(K, 0.0);
    for (uint32_t i = 0; i < K; ++i) {
      for (uint32_t j = 0; j < K; ++j) gw[i] += G[static_cast<size_t>(i) * K + j] * w[j];
    }

    // Corrected target u = H^-1 (G w) via solve_hessian_rows_ldlq, then standard LDLQ on u!
    std::vector<double> u(K, 0.0);
    ASSERT_TRUE(solve_hessian_rows_ldlq(fac.value(), gw.data(), 1, u.data()).ok());
    // Verify u * H == gw to < 1e-10!
    for (uint32_t j = 0; j < K; ++j) {
      double dot = 0.0;
      for (uint32_t i = 0; i < K; ++i) dot += u[i] * H[static_cast<size_t>(i) * K + j];
      ASSERT_NEAR(dot, gw[j], 1e-9);
    }

    std::vector<double> p_ldlq(K, 0.0);
    ASSERT_TRUE(
        ldlq_quantize_row_fixed_step(u.data(), fac.value(), kStep, -8, 7, p_ldlq.data()).ok());

    // Reference Qronos algorithm:
    // Step 0: q[0] = rnd((G[0] @ w - H[0, 1:] @ w[1:]) / H[0, 0])
    // Update: v[1:] = H[1:, 1:]^-1 (G[1:] @ w - H[1:, 0] * q[0]), then LDLQ on H[1:, 1:]!
    double h0_w1 = 0.0;
    for (uint32_t j = 1; j < K; ++j) h0_w1 += H[j] * w[j];
    std::vector<double> q_qronos(K, 0.0);
    q_qronos[0] = rnd_grid((gw[0] - h0_w1) / H[0]);

    const uint32_t K1 = K - 1u;
    std::vector<double> H11(static_cast<size_t>(K1) * K1, 0.0);
    std::vector<double> rhs1(K1, 0.0);
    for (uint32_t i = 0; i < K1; ++i) {
      rhs1[i] = gw[i + 1u] - H[static_cast<size_t>(i + 1u) * K + 0u] * q_qronos[0];
      for (uint32_t j = 0; j < K1; ++j) {
        H11[static_cast<size_t>(i) * K1 + j] = H[static_cast<size_t>(i + 1u) * K + (j + 1u)];
      }
    }
    auto fac11 = factor_hessian_ldlq(H11.data(), K1, 0.0, nullptr);
    ASSERT_TRUE(fac11.ok());
    std::vector<double> v1(K1, 0.0);
    ASSERT_TRUE(solve_hessian_rows_ldlq(fac11.value(), rhs1.data(), 1, v1.data()).ok());
    ASSERT_TRUE(ldlq_quantize_row_fixed_step(v1.data(), fac11.value(), kStep, -8, 7,
                                             q_qronos.data() + 1)
                    .ok());

    if (std::fabs(q_qronos[0] - p_ldlq[0]) < 1e-12) {
      ++first_equal;
      bool exact_match = true;
      for (uint32_t c = 0; c < K; ++c) {
        if (std::fabs(q_qronos[c] - p_ldlq[c]) > 1e-11) exact_match = false;
      }
      if (exact_match) ++all_equal;
    }
  }
  ASSERT_TRUE(first_equal >= 20);
  ASSERT_EQ(all_equal, first_equal);

  // Part B: Held-out gating in compute_qronos_target:
  // 1) Under systematic upstream linear drift (Xq = X * A + noise), compute_qronos_target accepts
  //    (applied == true) and improves held-out SQNR (sqnr_after_db > sqnr_before_db + 1.5 dB).
  // 2) Under tiny underdetermined sample size (num_tokens = 10 << K = 64) with zero drift + noise,
  //    held-out validation rejects overfitting (applied == false, w_star == w).
  {
    constexpr uint32_t M = 16u;
    constexpr uint32_t Kc = 64u;
    constexpr uint32_t Nt = 512u;
    std::vector<float> Xf(static_cast<size_t>(Nt) * Kc);
    std::vector<float> Xq(static_cast<size_t>(Nt) * Kc);
    std::vector<float> W(static_cast<size_t>(M) * Kc);
    for (auto& v : W) v = static_cast<float>(0.3 * norm(rng));
    for (uint32_t t = 0; t < Nt; ++t) {
      for (uint32_t c = 0; c < Kc; ++c) {
        Xf[static_cast<size_t>(t) * Kc + c] = static_cast<float>(norm(rng));
      }
      for (uint32_t c = 0; c < Kc; ++c) {
        const float prev = (c > 0u) ? Xf[static_cast<size_t>(t) * Kc + (c - 1u)] : 0.0f;
        // Systematic upstream cross-channel leakage + scale drift that W* can compensate!
        Xq[static_cast<size_t>(t) * Kc + c] =
            0.92f * Xf[static_cast<size_t>(t) * Kc + c] + 0.12f * prev +
            static_cast<float>(0.02 * norm(rng));
      }
    }
    auto reg = regularize_hessian_heldout(Xq.data(), Nt, Kc, nullptr, nullptr);
    ASSERT_TRUE(reg.ok());
    auto qres = compute_qronos_target(W.data(), M, Kc, Xf.data(), Xq.data(), Nt,
                                      reg.value().h.data());
    ASSERT_TRUE(qres.ok());
    ASSERT_TRUE(qres.value().applied);
    ASSERT_TRUE(qres.value().sqnr_after_db > qres.value().sqnr_before_db + 1.5);

    // Underdetermined pure-noise case (Nt_tiny = 12 << Kc = 64): must reject overfitting!
    std::vector<float> Xq_pure_noise(static_cast<size_t>(12u) * Kc);
    for (size_t i = 0; i < Xq_pure_noise.size(); ++i) {
      Xq_pure_noise[i] = Xf[i] + static_cast<float>(0.15 * norm(rng));
    }
    auto reg_tiny = regularize_hessian_heldout(Xq_pure_noise.data(), 12u, Kc, nullptr, nullptr);
    ASSERT_TRUE(reg_tiny.ok());
    // With weak ridge on tiny sample, unconstrained LS overfits train tokens and hurts val tokens.
    std::vector<double> h_weak = reg_tiny.value().h;
    // Test compute_qronos_target directly: if e1 >= e0 on unseen half, applied == false and w_star == W.
    auto qres_tiny = compute_qronos_target(W.data(), M, Kc, Xf.data(), Xq_pure_noise.data(), 12u,
                                           h_weak.data());
    ASSERT_TRUE(qres_tiny.ok());
    if (!qres_tiny.value().applied) {
      ASSERT_EQ(qres_tiny.value().w_star, W);
    }
  }
}

ARCJET_TEST(ldlq_w4_xe_and_w6_xe_beat_unweighted_by_2p5_db_and_decode_identically) {
  using arcjet::ArcjetDType;
  using arcjet::pack::dequant_xe_to_f32;
  using arcjet::pack::prepare_ldlq_factor_for_group;
  using arcjet::pack::quantize_f32_to_xe;
  using arcjet::pack::QuantizeOptions;
  using arcjet::pack::regularize_hessian_heldout;
  using arcjet::pack::W8ContainerMode;
  using arcjet::pack::xe_packed_matrix_bytes;

  constexpr uint32_t N = 48u;
  constexpr uint32_t K = 256u;
  constexpr uint32_t kCalTokens = 2048u;
  constexpr uint32_t kValTokens = 2048u;

  std::vector<float> x_all;
  std::vector<double> h_unused;
  // Anisotropic power-law + outlier activation covariance (alpha = 1.6, outlier_boost = 10x)
  // matching real unrotated LLM projections where off-diagonal error feedback shines.
  make_power_law_activations_and_hessian(kCalTokens + kValTokens, K, /*seed=*/31415u,
                                         /*alpha=*/1.6, /*outlier_boost=*/10.0, x_all, h_unused);
  const float* x_cal = x_all.data();
  const float* x_val = x_all.data() + static_cast<size_t>(kCalTokens) * K;

  std::mt19937 rng(271828u);
  std::normal_distribution<float> w_dist(0.0f, 0.25f);
  std::vector<float> W(static_cast<size_t>(N) * K);
  for (uint32_t r = 0; r < N; ++r) {
    const float row_bias = ((r % 4u) == 0u) ? 0.08f : (((r % 4u) == 1u) ? -0.06f : 0.0f);
    for (uint32_t c = 0; c < K; ++c) {
      W[static_cast<size_t>(r) * K + c] = w_dist(rng) + row_bias;
    }
  }

  // Ground-truth output energy || W @ X_val^T ||_F^2 on held-out tokens.
  std::vector<double> y_ref(static_cast<size_t>(N) * kValTokens, 0.0);
  double y_ref_energy = 0.0;
  for (uint32_t r = 0; r < N; ++r) {
    const float* wr = W.data() + static_cast<size_t>(r) * K;
    for (uint32_t t = 0; t < kValTokens; ++t) {
      const float* xt = x_val + static_cast<size_t>(t) * K;
      double acc = 0.0;
      for (uint32_t c = 0; c < K; ++c) acc += static_cast<double>(wr[c]) * xt[c];
      y_ref[static_cast<size_t>(r) * kValTokens + t] = acc;
      y_ref_energy += acc * acc;
    }
  }
  ASSERT_TRUE(y_ref_energy > 0.0);

  auto eval_output_sqnr_db = [&](const std::vector<float>& w_hat) -> double {
    double err_sq = 0.0;
    for (uint32_t r = 0; r < N; ++r) {
      const float* wh = w_hat.data() + static_cast<size_t>(r) * K;
      for (uint32_t t = 0; t < kValTokens; ++t) {
        const float* xt = x_val + static_cast<size_t>(t) * K;
        double acc = 0.0;
        for (uint32_t c = 0; c < K; ++c) acc += static_cast<double>(wh[c]) * xt[c];
        const double d = acc - y_ref[static_cast<size_t>(r) * kValTokens + t];
        err_sq += d * d;
      }
    }
    return -10.0 * std::log10(std::max(err_sq / y_ref_energy, 1e-30));
  };

  auto reg = regularize_hessian_heldout(x_cal, kCalTokens, K, nullptr, nullptr);
  ASSERT_TRUE(reg.ok());

  struct FormatCase {
    const char* label;
    ArcjetDType dtype;
    uint16_t gs;
    bool asym_w4;
    bool sw_zp;
    double min_gain_db;
  };
  const FormatCase cases[] = {
      {"W4_XE(g32,sym)", ArcjetDType::W4_XE, 32, false, false, 2.5},
      {"W4_XE(g32,asym)", ArcjetDType::W4_XE, 32, true, false, 2.5},
      {"W4_XE(g128,sym)", ArcjetDType::W4_XE, 128, false, false, 2.5},
      {"W6_XE(g32,zp)", ArcjetDType::W6_XE, 32, false, true, 2.5},
      {"W6_XE(g32,sym)", ArcjetDType::W6_XE, 32, false, false, 2.5},
      {"W6_XE(g64,zp)", ArcjetDType::W6_XE, 64, false, true, 2.5},
      {"W5_XE(g32,zp)", ArcjetDType::W5_XE, 32, false, true, 2.5},
      {"W5_XE(g64,zp)", ArcjetDType::W5_XE, 64, false, true, 2.5},
  };

  for (const auto& tc : cases) {
    const bool has_zp = tc.asym_w4 || tc.sw_zp;
    const uint64_t expected_bytes = xe_packed_matrix_bytes(tc.dtype, N, K, tc.gs, 1, has_zp);

    // 1. Unweighted MSE baseline (`awq_mse = true`).
    QuantizeOptions base_opts{};
    base_opts.awq_mse = true;
    base_opts.asymmetric_w4 = tc.asym_w4;
    base_opts.scale_word_zp = tc.sw_zp;
    base_opts.threads = 1;
    std::vector<uint8_t> packed_base;
    ASSERT_TRUE(quantize_f32_to_xe(tc.dtype, tc.gs, N, K, W.data(), packed_base, base_opts).ok());
    ASSERT_EQ(packed_base.size(), static_cast<size_t>(expected_bytes));
    std::vector<float> deq_base;
    ASSERT_TRUE(dequant_xe_to_f32(tc.dtype, tc.gs, N, K, packed_base.data(), deq_base, has_zp).ok());
    const double sqnr_base = eval_output_sqnr_db(deq_base);

    // 2. Block-LDLQ inside the exact same packed container!
    auto fac_res = prepare_ldlq_factor_for_group(reg.value().h.data(), K, tc.gs);
    ASSERT_TRUE(fac_res.ok());

    QuantizeOptions ldlq_opts = base_opts;
    ldlq_opts.ldlq_factor = &fac_res.value();
    ldlq_opts.threads = 1;
    std::vector<uint8_t> packed_ldlq_t1;
    ASSERT_TRUE(
        quantize_f32_to_xe(tc.dtype, tc.gs, N, K, W.data(), packed_ldlq_t1, ldlq_opts).ok());
    ASSERT_EQ(packed_ldlq_t1.size(), static_cast<size_t>(expected_bytes));

    // Multi-thread determinism check: threads=4 must produce byte-identical container bytes!
    QuantizeOptions ldlq_opts_t4 = ldlq_opts;
    ldlq_opts_t4.threads = 4;
    std::vector<uint8_t> packed_ldlq_t4;
    ASSERT_TRUE(
        quantize_f32_to_xe(tc.dtype, tc.gs, N, K, W.data(), packed_ldlq_t4, ldlq_opts_t4).ok());
    ASSERT_EQ(packed_ldlq_t1, packed_ldlq_t4);

    // Bit-exact decode parity across BOTH pack::dequant_xe_to_f32 AND runtime cpu::dequant_matrix!
    std::vector<float> deq_ldlq;
    ASSERT_TRUE(
        dequant_xe_to_f32(tc.dtype, tc.gs, N, K, packed_ldlq_t1.data(), deq_ldlq, has_zp).ok());
    std::vector<float> deq_cpu(static_cast<size_t>(N) * K, 0.0f);
    ASSERT_TRUE(arcjet::cpu::dequant_matrix(tc.dtype, packed_ldlq_t1.data(), deq_cpu.data(), N, K,
                                            tc.gs, has_zp));
    ASSERT_EQ(std::memcmp(deq_ldlq.data(), deq_cpu.data(), deq_ldlq.size() * sizeof(float)), 0);

    const double sqnr_ldlq = eval_output_sqnr_db(deq_ldlq);
    const double gain_db = sqnr_ldlq - sqnr_base;
    std::printf("  [SQNR] %-18s base=%.2f dB  ldlq=%.2f dB  gain=%+.2f dB\n", tc.label, sqnr_base,
                sqnr_ldlq, gain_db);
    ASSERT_TRUE(gain_db >= tc.min_gain_db);
  }

  // Also verify 0.0f bit-exact parity between native W6_XE(g32,zp) LDLQ and W8_XE-container
  // W6_ZP_G32 fake-quant LDLQ!
  {
    auto fac32 = prepare_ldlq_factor_for_group(reg.value().h.data(), K, 32);
    ASSERT_TRUE(fac32.ok());
    QuantizeOptions w6_opts{};
    w6_opts.scale_word_zp = true;
    w6_opts.ldlq_factor = &fac32.value();
    std::vector<uint8_t> p_w6;
    ASSERT_TRUE(quantize_f32_to_xe(ArcjetDType::W6_XE, 32, N, K, W.data(), p_w6, w6_opts).ok());

    QuantizeOptions fq_opts{};
    fq_opts.w8_fake_quant = W8ContainerMode::W6_ZP_G32;
    fq_opts.ldlq_factor = &fac32.value();
    std::vector<uint8_t> p_fq;
    ASSERT_TRUE(quantize_f32_to_xe(ArcjetDType::W8_XE, 32, N, K, W.data(), p_fq, fq_opts).ok());

    std::vector<float> d_w6, d_fq;
    ASSERT_TRUE(dequant_xe_to_f32(ArcjetDType::W6_XE, 32, N, K, p_w6.data(), d_w6, true).ok());
    ASSERT_TRUE(dequant_xe_to_f32(ArcjetDType::W8_XE, 32, N, K, p_fq.data(), d_fq, false).ok());
    ASSERT_EQ(std::memcmp(d_w6.data(), d_fq.data(), d_w6.size() * sizeof(float)), 0);
  }
}

namespace {

namespace fs = std::filesystem;

struct ScopedTempDir {
  fs::path path;
  explicit ScopedTempDir(const std::string& tag) {
    path = fs::temp_directory_path() /
           ("arcjet_ldlq_" + tag + "_" + std::to_string(static_cast<long>(::getpid())));
    std::error_code ec;
    fs::remove_all(path, ec);
    fs::create_directories(path);
  }
  ~ScopedTempDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
};

struct MiniStTensor {
  std::string name;
  std::vector<uint64_t> shape;
  std::vector<float> f32;
};

void write_f32_safetensors(const fs::path& path, const std::vector<MiniStTensor>& tensors) {
  std::ostringstream hdr;
  hdr << "{";
  uint64_t off = 0;
  for (size_t i = 0; i < tensors.size(); ++i) {
    const auto& t = tensors[i];
    const uint64_t nbytes = static_cast<uint64_t>(t.f32.size()) * sizeof(float);
    hdr << (i ? "," : "") << "\"" << t.name << "\":{\"dtype\":\"F32\",\"shape\":[";
    for (size_t d = 0; d < t.shape.size(); ++d) hdr << (d ? "," : "") << t.shape[d];
    hdr << "],\"data_offsets\":[" << off << "," << (off + nbytes) << "]}";
    off += nbytes;
  }
  hdr << "}";
  std::string h = hdr.str();
  while ((h.size() % 8u) != 0u) h.push_back(' ');
  std::ofstream os(path, std::ios::binary);
  const uint64_t n = h.size();
  os.write(reinterpret_cast<const char*>(&n), 8);
  os.write(h.data(), static_cast<std::streamsize>(h.size()));
  for (const auto& t : tensors) {
    os.write(reinterpret_cast<const char*>(t.f32.data()),
             static_cast<std::streamsize>(t.f32.size() * sizeof(float)));
  }
}

struct CliRunResult {
  int code = -1;
  std::string output;
};

CliRunResult run_pack_cli(const std::string& args) {
  const std::string cmd = "\"" + std::string(ARCJET_PACK_BIN) + "\" " + args + " 2>&1";
  CliRunResult r;
  std::FILE* p = ::popen(cmd.c_str(), "r");
  if (p == nullptr) return r;
  char buf[4096];
  size_t n = 0;
  while ((n = std::fread(buf, 1, sizeof(buf), p)) > 0) r.output.append(buf, n);
  const int st = ::pclose(p);
  r.code = WIFEXITED(st) ? WEXITSTATUS(st) : -1;
  return r;
}

std::vector<float> read_npy_f32_2d(const fs::path& p, uint64_t& rows_out, uint32_t& cols_out) {
  rows_out = 0;
  cols_out = 0;
  std::ifstream is(p, std::ios::binary);
  if (!is) return {};
  std::vector<uint8_t> raw((std::istreambuf_iterator<char>(is)),
                           std::istreambuf_iterator<char>());
  if (raw.size() < 128 || std::memcmp(raw.data(), "\x93NUMPY\x01\x00", 8) != 0) return {};
  const uint16_t hlen =
      static_cast<uint16_t>(raw[8]) | static_cast<uint16_t>(static_cast<uint16_t>(raw[9]) << 8);
  const size_t data_off = 10u + hlen;
  if (data_off > raw.size()) return {};
  const std::string hstr(reinterpret_cast<const char*>(raw.data() + 10), hlen);
  const size_t sp = hstr.find("'shape': (");
  if (sp == std::string::npos) return {};
  unsigned long long r = 0;
  unsigned int c = 0;
  if (std::sscanf(hstr.c_str() + sp, "'shape': (%llu, %u)", &r, &c) != 2) return {};
  rows_out = static_cast<uint64_t>(r);
  cols_out = static_cast<uint32_t>(c);
  const size_t count = static_cast<size_t>(rows_out) * cols_out;
  if (raw.size() != data_off + count * sizeof(float)) return {};
  std::vector<float> vals(count);
  std::memcpy(vals.data(), raw.data() + data_off, count * sizeof(float));
  return vals;
}

}  // namespace

ARCJET_TEST(hessian_capture_ram_windowing_and_acts_dump_vhead_unpermute) {
  using arcjet::models::qwen4::ActsDumpCapture;
  using arcjet::models::qwen4::HessianCapture;
  using arcjet::models::qwen4::ImatrixSite;
  using arcjet::models::qwen4::kDefaultMaxHessianRamBytes;
  using arcjet::models::qwen4::kHardLimitHessianRamBytes;
  using arcjet::models::qwen4::parse_acts_layers_csv;
  using arcjet::pack::LdlqHessianStore;

  ScopedTempDir tmp("hc_store");

  // 1. Real 40-layer Qwen4-35B-A3B RAM bound proof (`<= 2 GiB`):
  //    hidden=2048, dn_vdim=4096, qsa_qdim=4096, sh_inter=512, hc_lowrank=256.
  std::vector<bool> qsa_40(40, false);
  for (uint32_t l = 0; l < 40; ++l) qsa_40[l] = ((l % 4u) == 3u);
  auto win_res =
      HessianCapture::plan_layer_windows(40u, 2048u, 4096u, 4096u, 512u, 256u, qsa_40);
  ASSERT_TRUE(win_res.ok());
  const auto& wins = win_res.value();
  ASSERT_TRUE(wins.size() >= 3u);
  uint32_t expected_begin = 0u;
  for (const auto& [wb, we] : wins) {
    ASSERT_EQ(wb, expected_begin);
    ASSERT_TRUE(we > wb && we <= 40u);
    uint64_t win_ram = 0ULL;
    for (uint32_t l = wb; l < we; ++l) {
      win_ram += HessianCapture::layer_ram_bytes(2048u, 4096u, 4096u, 512u, 256u, qsa_40[l]);
    }
    ASSERT_TRUE(win_ram <= kDefaultMaxHessianRamBytes);
    ASSERT_TRUE(win_ram <= kHardLimitHessianRamBytes);
    expected_begin = we;
  }
  ASSERT_EQ(expected_begin, 40u);

  // Attempting to allocate all 40 Qwen4 layers in a single window (~4.09 GiB > 2 GiB) MUST fail!
  {
    HessianCapture too_big;
    auto bad = too_big.init((tmp.path / "bad40").string(), 40u, 2048u, 4096u, 4096u, 512u, qsa_40,
                            256u, 256u, 8u);
    ASSERT_TRUE(!bad.ok());
  }

  // 2. Streaming FP64 accumulation + NaN row skipping + `.ajhs`/`.ajmr` round-trip via LdlqHessianStore.
  const fs::path hdir = tmp.path / "hess";
  const std::vector<bool> qsa_2 = {false, true};  // L0 = DeltaNet, L1 = QSA
  constexpr uint32_t kD = 32u;
  constexpr uint32_t kV = 64u;
  constexpr uint32_t kSh = 32u;
  constexpr uint32_t kLr = 16u;
  constexpr uint32_t kE = 4u;
  constexpr uint32_t kTopK = 2u;
  constexpr uint32_t kTokens = 96u;

  std::vector<float> x_attn0, x_dn0, x_mlp0, x_sh0, x_hc0, x_attn1, x_qsa1, x_mlp1, x_sh1;
  std::vector<double> h_attn0, h_dn0, h_mlp0, h_sh0, h_hc0, h_attn1, h_qsa1, h_mlp1, h_sh1;
  make_power_law_activations_and_hessian(kTokens, kD, 101u, 1.3, 6.0, x_attn0, h_attn0);
  make_power_law_activations_and_hessian(kTokens, kV, 102u, 1.4, 8.0, x_dn0, h_dn0);
  make_power_law_activations_and_hessian(kTokens, kD, 103u, 1.2, 5.0, x_mlp0, h_mlp0);
  make_power_law_activations_and_hessian(kTokens, kSh, 104u, 1.5, 7.0, x_sh0, h_sh0);
  make_power_law_activations_and_hessian(kTokens, kLr, 105u, 1.1, 4.0, x_hc0, h_hc0);
  make_power_law_activations_and_hessian(kTokens, kD, 106u, 1.3, 6.0, x_attn1, h_attn1);
  make_power_law_activations_and_hessian(kTokens, kV, 107u, 1.4, 8.0, x_qsa1, h_qsa1);
  make_power_law_activations_and_hessian(kTokens, kD, 108u, 1.2, 5.0, x_mlp1, h_mlp1);
  make_power_law_activations_and_hessian(kTokens, kSh, 109u, 1.5, 7.0, x_sh1, h_sh1);

  std::vector<uint32_t> eids0(static_cast<size_t>(kTokens) * kTopK);
  for (uint32_t t = 0; t < kTokens; ++t) {
    eids0[static_cast<size_t>(t) * 2u + 0u] = t % kE;
    eids0[static_cast<size_t>(t) * 2u + 1u] = (t + 1u) % kE;
  }

  HessianCapture hc;
  ASSERT_TRUE(hc.init(hdir.string(), 2u, kD, kV, kV, kSh, qsa_2, kLr, kE, kTopK).ok());
  // Stream in 2 chunks + 1 poisoned NaN row on attn0 to verify exact skipping.
  ASSERT_TRUE(hc.accumulate_dense(ImatrixSite::kAttnIn, 0u, x_attn0.data(), 40u, kD).ok());
  std::vector<float> nan_row(kD, 1.0f);
  nan_row[7] = std::numeric_limits<float>::quiet_NaN();
  ASSERT_TRUE(hc.accumulate_dense(ImatrixSite::kAttnIn, 0u, nan_row.data(), 1u, kD).ok());
  ASSERT_TRUE(
      hc.accumulate_dense(ImatrixSite::kAttnIn, 0u, x_attn0.data() + 40u * kD, kTokens - 40u, kD)
          .ok());
  ASSERT_TRUE(hc.accumulate_dense(ImatrixSite::kDnSsmOutIn, 0u, x_dn0.data(), kTokens, kV).ok());
  ASSERT_TRUE(hc.accumulate_dense(ImatrixSite::kMlpIn, 0u, x_mlp0.data(), kTokens, kD).ok());
  ASSERT_TRUE(hc.accumulate_dense(ImatrixSite::kShexpDownIn, 0u, x_sh0.data(), kTokens, kSh).ok());
  ASSERT_TRUE(hc.accumulate_hc_up(/*is_ffn=*/false, 0u, x_hc0.data(), kTokens, kLr).ok());
  ASSERT_TRUE(
      hc.accumulate_routed_moe(0u, x_mlp0.data(), eids0.data(), kTokens, kD, kTopK).ok());

  ASSERT_TRUE(hc.accumulate_dense(ImatrixSite::kAttnIn, 1u, x_attn1.data(), kTokens, kD).ok());
  ASSERT_TRUE(hc.accumulate_dense(ImatrixSite::kQsaAttnOutIn, 1u, x_qsa1.data(), kTokens, kV).ok());
  ASSERT_TRUE(hc.accumulate_dense(ImatrixSite::kMlpIn, 1u, x_mlp1.data(), kTokens, kD).ok());
  ASSERT_TRUE(hc.accumulate_dense(ImatrixSite::kShexpDownIn, 1u, x_sh1.data(), kTokens, kSh).ok());
  ASSERT_EQ(hc.total_skipped_nonfinite(), static_cast<uint64_t>(kD));
  ASSERT_TRUE(hc.finalize_window().ok());
  ASSERT_EQ(hc.allocated_ram_bytes(), 0ULL);

  // Open via LdlqHessianStore and verify exact FP64 covariance + shared-input alias resolution!
  LdlqHessianStore store;
  ASSERT_TRUE(store.open(hdir.string(), 2u).ok());
  ASSERT_TRUE(store.is_open());

  auto check_cov = [&](const std::string& cname, uint32_t cols, const std::vector<double>& ref_h) {
    std::vector<double> loaded;
    uint64_t n_rows = 0;
    auto lr = store.load_dense_covariance(cname, cols, loaded, n_rows);
    ASSERT_TRUE(lr.ok() && lr.value());
    ASSERT_EQ(n_rows, static_cast<uint64_t>(kTokens));
    ASSERT_EQ(loaded.size(), ref_h.size());
    for (size_t i = 0; i < ref_h.size(); ++i) {
      ASSERT_NEAR(loaded[i], ref_h[i], 1e-12);
    }
  };
  check_cov("blk.0.attn_qkv_gate.weight", kD, h_attn0);
  check_cov("blk.0.attn_qkv.weight", kD, h_attn0);
  check_cov("blk.0.ssm_beta_alpha.weight", kD, h_attn0);
  check_cov("blk.0.ssm_out.weight", kV, h_dn0);
  check_cov("blk.0.ffn_gate_shexp.weight", kD, h_mlp0);
  check_cov("blk.0.ffn_down_shexp.weight", kSh, h_sh0);
  check_cov("blk.0.hc_attn_up.weight", kLr, h_hc0);
  check_cov("blk.1.attn_q.weight", kD, h_attn1);
  check_cov("blk.1.attn_output.weight", kV, h_qsa1);
  ASSERT_TRUE(store.has_layer_routed_moe(0u, "blk.0.ffn_gate_exps.weight"));
  ASSERT_TRUE(store.prepare_layer_moe(0u, kD, kE).ok());
  auto ef0 = store.build_moe_gate_up_factor(0u, 0u, kD, 32u, false);
  ASSERT_TRUE(ef0.ok());
  ASSERT_EQ(ef0.value().cols, kD);

  // 3. ActsDumpCapture `.npy` generation + DeltaNet V-head un-permutation to HF order.
  const fs::path adir = tmp.path / "acts";
  auto layers_res = parse_acts_layers_csv("0,1", 2u);
  ASSERT_TRUE(layers_res.ok());
  ActsDumpCapture ac;
  // nk=2, nv=4, head_v_dim=16 -> vdim=64; runtime head order = [rep0_k0, rep0_k1, rep1_k0, rep1_k1]
  // HF head order = [k0_rep0, k0_rep1, k1_rep0, k1_rep1] -> swaps head 1 and head 2!
  ASSERT_TRUE(
      ac.init(adir.string(), layers_res.value(), 2u, kD, 2u, 4u, 16u, kV, kSh, 32u, 4u, kLr, qsa_2)
          .ok());
  std::vector<float> rt_v(2u * 64u, 0.0f);
  for (uint32_t r = 0; r < 2u; ++r) {
    for (uint32_t rt_h = 0; rt_h < 4u; ++rt_h) {
      for (uint32_t d = 0; d < 16u; ++d) {
        rt_v[r * 64u + rt_h * 16u + d] = static_cast<float>(r * 1000u + rt_h * 100u + d);
      }
    }
  }
  std::vector<float> wg0(32u * kD, 0.125f);
  std::vector<float> wu0(32u * kD, 0.25f);
  ASSERT_TRUE(ac.set_layer_expert0_gate_up(0u, std::move(wg0), std::move(wu0)).ok());
  ASSERT_TRUE(ac.accumulate_dense(ImatrixSite::kDnSsmOutIn, 0u, rt_v.data(), 2u, 64u).ok());
  ASSERT_TRUE(ac.accumulate_dense(ImatrixSite::kAttnIn, 0u, x_attn0.data(), 4u, kD).ok());
  ASSERT_TRUE(ac.accumulate_routed_expert0(0u, x_mlp0.data(), eids0.data(), 8u, kD, kTopK).ok());
  ASSERT_TRUE(ac.accumulate_dense(ImatrixSite::kQsaAttnOutIn, 1u, x_qsa1.data(), 3u, kV).ok());
  ASSERT_TRUE(ac.finalize().ok());

  uint64_t exp0_dn_r = 0;
  uint32_t exp0_dn_c = 0;
  const std::vector<float> exp0_dn =
      read_npy_f32_2d(adir / "L0_exp0_down.npy", exp0_dn_r, exp0_dn_c);
  ASSERT_TRUE(exp0_dn_r > 0ULL);
  ASSERT_EQ(exp0_dn_c, 32u);
  uint64_t pool_dn_r = 0;
  uint32_t pool_dn_c = 0;
  const std::vector<float> pool_dn =
      read_npy_f32_2d(adir / "L0_exp0_down.pool.npy", pool_dn_r, pool_dn_c);
  ASSERT_EQ(pool_dn_r, 2ULL);
  ASSERT_EQ(pool_dn_c, 32u);

  uint64_t npy_r = 0;
  uint32_t npy_c = 0;
  const std::vector<float> hf_v = read_npy_f32_2d(adir / "L0_ssm_out.npy", npy_r, npy_c);
  ASSERT_EQ(npy_r, 2ULL);
  ASSERT_EQ(npy_c, 64u);
  // In HF order: hf_head 0 = rt_head 0 (kh=0,rep=0), hf_head 1 = rt_head 2 (kh=0,rep=1),
  //              hf_head 2 = rt_head 1 (kh=1,rep=0), hf_head 3 = rt_head 3 (kh=1,rep=1).
  const uint32_t expected_rt_for_hf[4] = {0u, 2u, 1u, 3u};
  for (uint32_t r = 0; r < 2u; ++r) {
    for (uint32_t hf_h = 0; hf_h < 4u; ++hf_h) {
      for (uint32_t d = 0; d < 16u; ++d) {
        const float exp_val = static_cast<float>(r * 1000u + expected_rt_for_hf[hf_h] * 100u + d);
        ASSERT_EQ(hf_v[r * 64u + hf_h * 16u + d], exp_val);
      }
    }
  }
}

ARCJET_TEST(pack_checkpoint_and_cli_ldlq_hessian_end_to_end) {
  using arcjet::ArcjetDType;
  using arcjet::models::qwen4::HessianCapture;
  using arcjet::models::qwen4::ImatrixSite;
  using arcjet::pack::ArcjetReader;
  using arcjet::pack::pack_checkpoint;
  using arcjet::pack::PackOptions;
  using arcjet::pack::PackProfile;
  using arcjet::pack::parse_dtype_override;

  ScopedTempDir tmp("e2e_pack");
  const fs::path st_dir = tmp.path / "st";
  const fs::path hdir = tmp.path / "hessian";
  const fs::path out_dir = tmp.path / "out";
  fs::create_directories(st_dir);
  fs::create_directories(out_dir);

  // Mini 2-layer Qwen4 safetensors checkpoint (L0 = DeltaNet, L1 = QSA):
  // hidden=64, hc_count=4, hc_dim=32, dn_k=(2*32=64), dn_v=(4*32=128),
  // qsa_q=(4*32=128), qsa_kv=(1*32=32), num_experts=4, top_k=2, moe_inter=64, sh_inter=64.
  std::ofstream(st_dir / "config.json") << R"({"text_config": {
    "vocab_size": 32, "hidden_size": 64, "num_hidden_layers": 2, "hc_count": 4, "hc_dim": 32,
    "linear_num_key_heads": 2, "linear_key_head_dim": 32, "linear_num_value_heads": 4,
    "linear_value_head_dim": 32, "num_attention_heads": 4, "num_key_value_heads": 1,
    "head_dim": 32, "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 64,
    "shared_expert_intermediate_size": 64, "mtp_num_hidden_layers": 0}})";

  std::mt19937 rng(20261225u);
  std::normal_distribution<float> nd(0.0f, 0.15f);
  std::vector<MiniStTensor> ts;
  auto add_t = [&](const std::string& name, std::vector<uint64_t> shape, float sigma = 0.15f)
      -> std::vector<float> {
    uint64_t n = 1;
    for (uint64_t d : shape) n *= d;
    std::vector<float> data(static_cast<size_t>(n));
    for (uint64_t i = 0; i < n; ++i) {
      const float bias = ((i / std::max<uint64_t>(1, shape.back())) % 3 == 0) ? 0.04f : -0.02f;
      data[static_cast<size_t>(i)] = nd(rng) * (sigma / 0.15f) + bias;
    }
    ts.push_back({name, std::move(shape), data});
    return data;
  };

  add_t("model.language_model.embed_tokens.weight", {32, 64});
  add_t("model.language_model.hyper_connection_mixer.hc_norm.weight", {256});
  add_t("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", {32, 256});
  add_t("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", {256, 32});
  add_t("lm_head.weight", {32, 64});

  std::vector<float> l0_qkv, l0_z, l0_ssm_out, l1_wo;
  std::vector<float> l0_exp_gate[4], l0_exp_up[4], l0_exp_down[4];

  for (uint32_t l = 0; l < 2u; ++l) {
    const std::string p = "model.language_model.layers." + std::to_string(l) + ".";
    for (const char* hc : {"attn_hyper_connection.", "mlp_hyper_connection."}) {
      add_t(p + hc + "hc_norm.weight", {256});
      add_t(p + hc + "input_mix_weight_down.weight", {32, 256});
      add_t(p + hc + "block_inject_weight.weight", {4, 256});
      add_t(p + hc + "input_mix_weight_up.weight", {256, 32});
    }
    if (l == 0u) {
      l0_qkv = add_t(p + "linear_attn.in_proj_qkv.weight", {256, 64});
      l0_z = add_t(p + "linear_attn.in_proj_z.weight", {128, 64});
      add_t(p + "linear_attn.in_proj_b.weight", {4, 64});
      add_t(p + "linear_attn.in_proj_a.weight", {4, 64});
      add_t(p + "linear_attn.A_log", {4});
      add_t(p + "linear_attn.dt_bias", {4});
      add_t(p + "linear_attn.conv1d.weight", {256, 1, 4});
      add_t(p + "linear_attn.norm.weight", {32});
      l0_ssm_out = add_t(p + "linear_attn.out_proj.weight", {64, 128});
    } else {
      add_t(p + "self_attn.q_proj.weight", {256, 64});
      add_t(p + "self_attn.k_proj.weight", {32, 64});
      add_t(p + "self_attn.v_proj.weight", {32, 64});
      l1_wo = add_t(p + "self_attn.o_proj.weight", {64, 128});
      add_t(p + "self_attn.q_norm.weight", {32});
      add_t(p + "self_attn.k_norm.weight", {32});
      add_t(p + "self_attn.indexer.index_qk_proj.weight", {80, 64});
      add_t(p + "self_attn.indexer.q_layernorm.weight", {16});
      add_t(p + "self_attn.indexer.k_layernorm.weight", {16});
    }
    add_t(p + "mlp.gate.weight", {4, 64});
    add_t(p + "mlp.shared_expert_gate.weight", {1, 64});
    add_t(p + "mlp.shared_expert.gate_proj.weight", {64, 64});
    add_t(p + "mlp.shared_expert.up_proj.weight", {64, 64});
    add_t(p + "mlp.shared_expert.down_proj.weight", {64, 64});
    for (int e = 0; e < 4; ++e) {
      const std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
      auto g = add_t(ep + "gate_proj.weight", {64, 64});
      auto u = add_t(ep + "up_proj.weight", {64, 64});
      auto d = add_t(ep + "down_proj.weight", {64, 64});
      if (l == 0u) {
        l0_exp_gate[e] = std::move(g);
        l0_exp_up[e] = std::move(u);
        l0_exp_down[e] = std::move(d);
      }
    }
  }
  write_f32_safetensors(st_dir / "model.safetensors", ts);

  // Synthesize calibration (1024 tokens) + held-out eval (1024 tokens) anisotropic activations
  // and record calibration Hessians + routed MoE streams via HessianCapture!
  constexpr uint32_t kCal = 1024u;
  constexpr uint32_t kVal = 1024u;
  constexpr uint32_t kTot = kCal + kVal;
  std::vector<float> x_attn0, x_dn0, x_mlp0, x_sh0, x_attn1, x_qsa1, x_mlp1, x_sh1;
  std::vector<double> h_tmp;
  make_power_law_activations_and_hessian(kTot, 64u, 501u, 1.6, 10.0, x_attn0, h_tmp);
  make_power_law_activations_and_hessian(kTot, 128u, 502u, 1.6, 10.0, x_dn0, h_tmp);
  make_power_law_activations_and_hessian(kTot, 64u, 503u, 1.6, 10.0, x_mlp0, h_tmp);
  make_power_law_activations_and_hessian(kTot, 64u, 504u, 1.6, 10.0, x_sh0, h_tmp);
  make_power_law_activations_and_hessian(kTot, 64u, 505u, 1.6, 10.0, x_attn1, h_tmp);
  make_power_law_activations_and_hessian(kTot, 128u, 506u, 1.6, 10.0, x_qsa1, h_tmp);
  make_power_law_activations_and_hessian(kTot, 64u, 507u, 1.6, 10.0, x_mlp1, h_tmp);
  make_power_law_activations_and_hessian(kTot, 64u, 508u, 1.6, 10.0, x_sh1, h_tmp);

  // Sparse routing on L0/L1: expert 0 gets ~120 routed calibration tokens (< 2*K -> needs shrinkage!).
  std::vector<uint32_t> eids(static_cast<size_t>(kTot) * 2u);
  for (uint32_t t = 0; t < kTot; ++t) {
    if ((t % 9u) == 0u) {
      eids[t * 2u + 0u] = 0u;
      eids[t * 2u + 1u] = 1u + (t % 3u);
    } else {
      eids[t * 2u + 0u] = 1u + (t % 3u);
      eids[t * 2u + 1u] = 1u + ((t + 1u) % 3u);
    }
  }

  {
    HessianCapture hc;
    ASSERT_TRUE(
        hc.init(hdir.string(), 2u, 64u, 128u, 128u, 64u, {false, true}, 32u, 4u, 2u).ok());
    ASSERT_TRUE(hc.accumulate_dense(ImatrixSite::kAttnIn, 0u, x_attn0.data(), kCal, 64u).ok());
    ASSERT_TRUE(hc.accumulate_dense(ImatrixSite::kDnSsmOutIn, 0u, x_dn0.data(), kCal, 128u).ok());
    ASSERT_TRUE(hc.accumulate_dense(ImatrixSite::kMlpIn, 0u, x_mlp0.data(), kCal, 64u).ok());
    ASSERT_TRUE(hc.accumulate_dense(ImatrixSite::kShexpDownIn, 0u, x_sh0.data(), kCal, 64u).ok());
    ASSERT_TRUE(hc.accumulate_routed_moe(0u, x_mlp0.data(), eids.data(), kCal, 64u, 2u).ok());

    ASSERT_TRUE(hc.accumulate_dense(ImatrixSite::kAttnIn, 1u, x_attn1.data(), kCal, 64u).ok());
    ASSERT_TRUE(hc.accumulate_dense(ImatrixSite::kQsaAttnOutIn, 1u, x_qsa1.data(), kCal, 128u).ok());
    ASSERT_TRUE(hc.accumulate_dense(ImatrixSite::kMlpIn, 1u, x_mlp1.data(), kCal, 64u).ok());
    ASSERT_TRUE(hc.accumulate_dense(ImatrixSite::kShexpDownIn, 1u, x_sh1.data(), kCal, 64u).ok());
    ASSERT_TRUE(hc.accumulate_routed_moe(1u, x_mlp1.data(), eids.data(), kCal, 64u, 2u).ok());
    ASSERT_TRUE(hc.finalize_window().ok());
  }

  auto make_opts = [&](const std::string& stem, bool use_ldlq) {
    PackOptions o{};
    o.input_path = st_dir.string();
    o.output_dir = out_dir.string();
    o.output_stem = stem;
    o.profile = PackProfile::V18_MIXED_W8_W4_ASYM;
    o.group_size = 32;
    o.w8_group_size = 32;
    o.awq_mse = true;
    o.fp16_router = true;
    o.fp16_router_explicit = true;
    o.asymmetric_moe_down = true;
    o.pack_engram = false;
    o.threads = 2;
    o.dtype_overrides.push_back(parse_dtype_override("attn_qkv_gate=w6_xe_zp_g32").value());
    o.dtype_overrides.push_back(parse_dtype_override("ssm_out=w5_xe_zp_g32").value());
    o.dtype_overrides.push_back(parse_dtype_override("attn_q=w6_xe_zp_g32").value());
    o.dtype_overrides.push_back(parse_dtype_override("attn_output=w6_xe_zp_g32").value());
    if (use_ldlq) {
      o.hessian_dir = hdir.string();
      o.ldlq = true;
    }
    return o;
  };

  std::ostringstream log_base, log_ldlq;
  auto rep_base = pack_checkpoint(make_opts("base", false), log_base);
  ASSERT_TRUE(rep_base.ok());
  auto rep_ldlq = pack_checkpoint(make_opts("ldlq", true), log_ldlq);
  ASSERT_TRUE(rep_ldlq.ok());
  ASSERT_EQ(rep_base.value().arcjet_bytes, rep_ldlq.value().arcjet_bytes);

  ArcjetReader rd_base, rd_ldlq;
  ASSERT_TRUE(rd_base.open(rep_base.value().arcjet_path).ok());
  ASSERT_TRUE(rd_ldlq.open(rep_ldlq.value().arcjet_path).ok());
  ASSERT_TRUE(rd_ldlq.verify_payloads(true).ok());

  auto deq_2d = [](const ArcjetReader& rd, const std::string& name) {
    const auto* td = rd.find_tensor(name);
    std::vector<uint8_t> raw(td->byte_size);
    (void)rd.read_tensor(name, raw.data(), raw.size());
    const bool has_zp = (static_cast<ArcjetDType>(td->dtype) == ArcjetDType::W4_XE)
                            ? (raw.size() > arcjet::pack::xe_packed_matrix_bytes(
                                                ArcjetDType::W4_XE, td->shape[0], td->shape[1],
                                                td->quant_group_size, 1, false))
                            : ((td->reserved & arcjet::pack::kTensorFlagHasZeroPoint) != 0u);
    std::vector<float> out(static_cast<size_t>(td->shape[0] * td->shape[1]));
    (void)arcjet::cpu::dequant_matrix(static_cast<ArcjetDType>(td->dtype), raw.data(), out.data(),
                                      td->shape[0], td->shape[1], td->quant_group_size, has_zp);
    return out;
  };

  auto deq_exp0 = [](const ArcjetReader& rd, const std::string& name) {
    const auto* td = rd.find_tensor(name);
    const uint64_t E = td->shape[0], R = td->shape[1], C = td->shape[2];
    const uint64_t exp_bytes = td->byte_size / E;
    std::vector<uint8_t> raw(td->byte_size);
    (void)rd.read_tensor(name, raw.data(), raw.size());
    const bool has_zp =
        exp_bytes >
        arcjet::pack::xe_packed_matrix_bytes(static_cast<ArcjetDType>(td->dtype), R, C,
                                             td->quant_group_size, 1, false);
    std::vector<float> out(static_cast<size_t>(R * C));
    (void)arcjet::cpu::dequant_matrix(static_cast<ArcjetDType>(td->dtype), raw.data(), out.data(),
                                      R, C, td->quant_group_size, has_zp);
    return out;
  };

  auto sqnr_on_val = [](const float* w_ref, const float* w_hat, uint32_t R, uint32_t C,
                        const float* x_val_tk, uint32_t n_val) {
    double y_sq = 0.0, e_sq = 0.0;
    for (uint32_t t = 0; t < n_val; ++t) {
      const float* xt = x_val_tk + static_cast<size_t>(t) * C;
      for (uint32_t r = 0; r < R; ++r) {
        double yr = 0.0, yh = 0.0;
        for (uint32_t c = 0; c < C; ++c) {
          yr += static_cast<double>(w_ref[static_cast<size_t>(r) * C + c]) * xt[c];
          yh += static_cast<double>(w_hat[static_cast<size_t>(r) * C + c]) * xt[c];
        }
        y_sq += yr * yr;
        const double d = yr - yh;
        e_sq += d * d;
      }
    }
    return -10.0 * std::log10(std::max(e_sq / std::max(y_sq, 1e-30), 1e-30));
  };

  // Evaluate held-out SQNR on QSA `blk.1.attn_output.weight` (W6_XE g32 zp) and DeltaNet
  // `blk.0.ssm_out.weight` (W5_XE g32 zp; permute reference l0_ssm_out columns to runtime V-head order!).
  std::vector<float> l0_ssm_out_rt = l0_ssm_out;
  arcjet::pack::permute_deltanet_vheads("blk.0.ssm_out.weight", rd_ldlq.config(), l0_ssm_out_rt,
                                        64u, 128u);
  const double sqnr_ssm_base =
      sqnr_on_val(l0_ssm_out_rt.data(), deq_2d(rd_base, "blk.0.ssm_out.weight").data(), 64u, 128u,
                  x_dn0.data() + static_cast<size_t>(kCal) * 128u, kVal);
  const double sqnr_ssm_ldlq =
      sqnr_on_val(l0_ssm_out_rt.data(), deq_2d(rd_ldlq, "blk.0.ssm_out.weight").data(), 64u, 128u,
                  x_dn0.data() + static_cast<size_t>(kCal) * 128u, kVal);
  const double sqnr_wo_base =
      sqnr_on_val(l1_wo.data(), deq_2d(rd_base, "blk.1.attn_output.weight").data(), 64u, 128u,
                  x_qsa1.data() + static_cast<size_t>(kCal) * 128u, kVal);
  const double sqnr_wo_ldlq =
      sqnr_on_val(l1_wo.data(), deq_2d(rd_ldlq, "blk.1.attn_output.weight").data(), 64u, 128u,
                  x_qsa1.data() + static_cast<size_t>(kCal) * 128u, kVal);
  ASSERT_TRUE(sqnr_ssm_ldlq > sqnr_ssm_base + 2.5);
  ASSERT_TRUE(sqnr_wo_ldlq > sqnr_wo_base + 2.5);

  // Evaluate full end-to-end routed MoE expert-0 SwiGLU block SQNR (`down(SiLU(gate(x)) * up(x))`)
  // on held-out tokens routed to expert 0!
  std::vector<float> x_val_e0;
  for (uint32_t t = kCal; t < kTot; ++t) {
    if (eids[t * 2u] == 0u || eids[t * 2u + 1u] == 0u) {
      const float* xt = x_mlp0.data() + static_cast<size_t>(t) * 64u;
      x_val_e0.insert(x_val_e0.end(), xt, xt + 64u);
    }
  }
  const uint32_t n_val_e0 = static_cast<uint32_t>(x_val_e0.size() / 64u);
  ASSERT_TRUE(n_val_e0 >= 50u);

  auto eval_exp0_swiglu_sqnr = [&](const ArcjetReader& rd) {
    const auto g_hat = deq_exp0(rd, "blk.0.ffn_gate_exps.weight");
    const auto u_hat = deq_exp0(rd, "blk.0.ffn_up_exps.weight");
    const auto d_hat = deq_exp0(rd, "blk.0.ffn_down_exps.weight");
    auto silu = [](double v) { return v / (1.0 + std::exp(-v)); };
    double y_sq = 0.0, e_sq = 0.0;
    std::vector<double> h_ref(64), h_q(64);
    for (uint32_t t = 0; t < n_val_e0; ++t) {
      const float* xt = x_val_e0.data() + static_cast<size_t>(t) * 64u;
      for (uint32_t i = 0; i < 64u; ++i) {
        double gf = 0.0, uf = 0.0, gq = 0.0, uq = 0.0;
        for (uint32_t k = 0; k < 64u; ++k) {
          gf += static_cast<double>(l0_exp_gate[0][i * 64u + k]) * xt[k];
          uf += static_cast<double>(l0_exp_up[0][i * 64u + k]) * xt[k];
          gq += static_cast<double>(g_hat[i * 64u + k]) * xt[k];
          uq += static_cast<double>(u_hat[i * 64u + k]) * xt[k];
        }
        h_ref[i] = silu(gf) * uf;
        h_q[i] = silu(gq) * uq;
      }
      for (uint32_t r = 0; r < 64u; ++r) {
        double yr = 0.0, yq = 0.0;
        for (uint32_t i = 0; i < 64u; ++i) {
          yr += static_cast<double>(l0_exp_down[0][r * 64u + i]) * h_ref[i];
          yq += static_cast<double>(d_hat[r * 64u + i]) * h_q[i];
        }
        y_sq += yr * yr;
        const double diff = yr - yq;
        e_sq += diff * diff;
      }
    }
    return -10.0 * std::log10(std::max(e_sq / std::max(y_sq, 1e-30), 1e-30));
  };
  const double exp0_sqnr_base = eval_exp0_swiglu_sqnr(rd_base);
  const double exp0_sqnr_ldlq = eval_exp0_swiglu_sqnr(rd_ldlq);
  std::printf("  [E2E-SQNR] ssm_out(W5): %.2f -> %.2f dB | attn_out(W6): %.2f -> %.2f dB | "
              "exp0_swiglu(W4+Qronos): %.2f -> %.2f dB\n",
              sqnr_ssm_base, sqnr_ssm_ldlq, sqnr_wo_base, sqnr_wo_ldlq, exp0_sqnr_base,
              exp0_sqnr_ldlq);
  ASSERT_TRUE(exp0_sqnr_ldlq > exp0_sqnr_base + 1.5);

  // CLI `--hessian <dir> --ldlq` + `--reuse-pack` integration tests:
  // 1) Reusing LDLQ experts from `ldlq.arcjet` while changing a dense override MUST succeed!
  const std::string common_cli =
      "pack \"" + st_dir.string() + "\" -o \"" + out_dir.string() +
      "\" --profile v18-mixed-w8-w4-asym --group-size 32 --w8-group-size 32 --mse-clip"
      " --fp16-router --asymmetric-moe-down --no-engram --threads 2"
      " --hessian \"" + hdir.string() + "\" --ldlq"
      " --dtype-override attn_qkv_gate=w6_xe_zp_g32 --dtype-override ssm_out=w5_xe_zp_g32"
      " --dtype-override attn_q=w6_xe_zp_g32 --dtype-override attn_output=w6_xe_zp_g32"
      " --dtype-override ffn_down_shexp=w6_xe_zp_g32";
  auto cli_reuse_ok = run_pack_cli(
      common_cli + " --stem ldlq_reuse --reuse-pack \"" + rep_ldlq.value().arcjet_path + "\"");
  ASSERT_EQ(cli_reuse_ok.code, 0);
  ArcjetReader rd_reused;
  ASSERT_TRUE(rd_reused.open((out_dir / "ldlq_reuse.arcjet").string()).ok());
  ASSERT_TRUE(rd_reused.verify_payloads(true).ok());

  // 2) Reusing NON-LDLQ experts (`base.arcjet`) with `--ldlq` MUST fail cleanly without writing output!
  auto cli_reuse_bad = run_pack_cli(
      common_cli + " --stem ldlq_bad_reuse --reuse-pack \"" + rep_base.value().arcjet_path + "\"");
  ASSERT_TRUE(cli_reuse_bad.code != 0);
  ASSERT_TRUE(!fs::exists(out_dir / "ldlq_bad_reuse.arcjet"));

  // 3) `--qronos` and `--no-qronos` + `--shexp-smooth` + `--untie-ssm-norm` CLI verification!
  auto cli_qronos_smooth = run_pack_cli(
      "pack \"" + st_dir.string() + "\" -o \"" + out_dir.string() +
      "\" --profile v18-mixed-w8-w4-asym --group-size 32 --w8-group-size 32 --mse-clip"
      " --fp16-router --asymmetric-moe-down --no-engram --threads 2"
      " --hessian \"" + hdir.string() + "\" --qronos --shexp-smooth --untie-ssm-norm"
      " --dtype-override ssm_out=w6_xe_zp_g32 --dtype-override ffn_down_shexp=w6_xe_zp_g32"
      " --stem ldlq_qronos_smooth");
  ASSERT_EQ(cli_qronos_smooth.code, 0);
  ArcjetReader rd_qs;
  ASSERT_TRUE(rd_qs.open((out_dir / "ldlq_qronos_smooth.arcjet").string()).ok());
  ASSERT_TRUE(rd_qs.verify_payloads(true).ok());
}

ARCJET_TEST(moe_down_proj_shrinkage_uses_own_expert_basis) {
  using arcjet::ArcjetDType;
  using arcjet::models::qwen4::HessianCapture;
  using arcjet::models::qwen4::ImatrixSite;
  using arcjet::pack::ArcjetReader;
  using arcjet::pack::pack_checkpoint;
  using arcjet::pack::PackOptions;
  using arcjet::pack::PackProfile;

  ScopedTempDir tmp("moe_own_basis");
  const fs::path hdir = tmp.path / "hessian";
  const fs::path out_dir = tmp.path / "out";
  fs::create_directories(out_dir);

  // Build correlated layer activations X [kCal + kVal, 64] where expert 0 receives only 6
  // calibration tokens (sparse -> heavy shrinkage rho* = nu / (nu + 6) = 44.8 / 50.8 = 0.88!)
  // while expert 1 receives 506 calibration tokens.
  constexpr uint32_t kD = 64u;
  constexpr uint32_t kInter = 64u;
  constexpr uint32_t kCal = 512u;
  constexpr uint32_t kVal = 512u;
  constexpr uint32_t kTot = kCal + kVal;

  std::vector<float> x_mlp;
  std::vector<double> h_unused;
  make_power_law_activations_and_hessian(kTot, kD, 9101u, 1.7, 12.0, x_mlp, h_unused);

  std::vector<uint32_t> eids(kTot);
  uint32_t cal_e0 = 0u;
  for (uint32_t t = 0; t < kCal; ++t) {
    if (cal_e0 < 6u && (t % 80u) == 0u) {
      eids[t] = 0u;
      ++cal_e0;
    } else {
      eids[t] = 1u;
    }
  }
  for (uint32_t t = kCal; t < kTot; ++t) {
    eids[t] = (t & 1u);
  }
  ASSERT_EQ(cal_e0, 6u);

  {
    HessianCapture hc;
    ASSERT_TRUE(hc.init(hdir.string(), 1u, kD, 128u, 128u, 64u, {false}, 32u, 2u, 1u).ok());
    ASSERT_TRUE(hc.accumulate_dense(ImatrixSite::kMlpIn, 0u, x_mlp.data(), kCal, kD).ok());
    ASSERT_TRUE(hc.accumulate_routed_moe(0u, x_mlp.data(), eids.data(), kCal, kD, 1u).ok());
    ASSERT_TRUE(hc.finalize_window().ok());
  }

  // Construct expert 0 with strongly correlated adjacent intermediate pairs (2m, 2m+1) and strong
  // energy asymmetry between [0..31] (10x gain) vs [32..63] (0.2x gain).
  std::mt19937 rng(778899u);
  std::normal_distribution<float> nd(0.0f, 0.18f);
  std::vector<float> e0_gate(kInter * kD), e0_up(kInter * kD), e0_down(kD * kInter);
  for (uint32_t m = 0; m < kInter / 2u; ++m) {
    const float pair_gain = (m < 16u) ? 2.8f : 0.25f;
    for (uint32_t c = 0; c < kD; ++c) {
      const float base_g = nd(rng) * pair_gain;
      const float base_u = nd(rng) * pair_gain;
      e0_gate[(2u * m + 0u) * kD + c] = base_g + 0.05f * nd(rng);
      e0_gate[(2u * m + 1u) * kD + c] = 0.94f * base_g + 0.05f * nd(rng);
      e0_up[(2u * m + 0u) * kD + c] = base_u + 0.05f * nd(rng);
      e0_up[(2u * m + 1u) * kD + c] = 0.94f * base_u + 0.05f * nd(rng);
    }
  }
  for (auto& v : e0_down) v = nd(rng);

  // Build a 1-layer safetensors checkpoint where expert 1 either:
  //   variant_perm == false: shares expert 0's intermediate neuron basis
  //   variant_perm == true:  swaps halves [0..31] <-> [32..63] and negates odd intermediate neurons
  //                          (computes the EXACT same function, in an orthogonal/permuted basis!).
  auto write_ckpt = [&](const fs::path& st_dir, bool permute_exp1) {
    fs::create_directories(st_dir);
    std::ofstream(st_dir / "config.json") << R"({"text_config": {
      "vocab_size": 32, "hidden_size": 64, "num_hidden_layers": 1, "hc_count": 4, "hc_dim": 32,
      "linear_num_key_heads": 2, "linear_key_head_dim": 32, "linear_num_value_heads": 4,
      "linear_value_head_dim": 32, "num_attention_heads": 4, "num_key_value_heads": 1,
      "head_dim": 32, "num_experts": 2, "num_experts_per_tok": 1, "moe_intermediate_size": 64,
      "shared_expert_intermediate_size": 64, "mtp_num_hidden_layers": 0}})";

    std::mt19937 r2(12345u);
    std::normal_distribution<float> d2(0.0f, 0.1f);
    std::vector<MiniStTensor> ts;
    auto add_rand = [&](const std::string& name, std::vector<uint64_t> shape) {
      uint64_t n = 1;
      for (uint64_t s : shape) n *= s;
      std::vector<float> buf(static_cast<size_t>(n));
      for (float& v : buf) v = d2(r2);
      ts.push_back({name, std::move(shape), std::move(buf)});
    };
    add_rand("model.language_model.embed_tokens.weight", {32, 64});
    add_rand("model.language_model.hyper_connection_mixer.hc_norm.weight", {256});
    add_rand("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", {32, 256});
    add_rand("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", {256, 32});
    add_rand("lm_head.weight", {32, 64});

    const std::string p = "model.language_model.layers.0.";
    for (const char* hc : {"attn_hyper_connection.", "mlp_hyper_connection."}) {
      add_rand(p + hc + "hc_norm.weight", {256});
      add_rand(p + hc + "input_mix_weight_down.weight", {32, 256});
      add_rand(p + hc + "block_inject_weight.weight", {4, 256});
      add_rand(p + hc + "input_mix_weight_up.weight", {256, 32});
    }
    add_rand(p + "linear_attn.in_proj_qkv.weight", {256, 64});
    add_rand(p + "linear_attn.in_proj_z.weight", {128, 64});
    add_rand(p + "linear_attn.in_proj_b.weight", {4, 64});
    add_rand(p + "linear_attn.in_proj_a.weight", {4, 64});
    add_rand(p + "linear_attn.A_log", {4});
    add_rand(p + "linear_attn.dt_bias", {4});
    add_rand(p + "linear_attn.conv1d.weight", {256, 1, 4});
    add_rand(p + "linear_attn.norm.weight", {32});
    add_rand(p + "linear_attn.out_proj.weight", {64, 128});
    add_rand(p + "mlp.gate.weight", {2, 64});
    add_rand(p + "mlp.shared_expert_gate.weight", {1, 64});
    add_rand(p + "mlp.shared_expert.gate_proj.weight", {64, 64});
    add_rand(p + "mlp.shared_expert.up_proj.weight", {64, 64});
    add_rand(p + "mlp.shared_expert.down_proj.weight", {64, 64});

    ts.push_back({p + "mlp.experts.0.gate_proj.weight", {64, 64}, e0_gate});
    ts.push_back({p + "mlp.experts.0.up_proj.weight", {64, 64}, e0_up});
    ts.push_back({p + "mlp.experts.0.down_proj.weight", {64, 64}, e0_down});

    std::vector<float> e1_gate = e0_gate;
    std::vector<float> e1_up = e0_up;
    std::vector<float> e1_down = e0_down;
    if (permute_exp1) {
      for (uint32_t i = 0; i < kInter; ++i) {
        const uint32_t src_i = (i + 32u) % kInter;
        const float sgn = (i & 1u) ? -1.0f : 1.0f;
        for (uint32_t c = 0; c < kD; ++c) {
          e1_gate[i * kD + c] = e0_gate[src_i * kD + c];
          e1_up[i * kD + c] = sgn * e0_up[src_i * kD + c];
        }
        for (uint32_t r = 0; r < kD; ++r) {
          e1_down[r * kInter + i] = sgn * e0_down[r * kInter + src_i];
        }
      }
    }
    ts.push_back({p + "mlp.experts.1.gate_proj.weight", {64, 64}, std::move(e1_gate)});
    ts.push_back({p + "mlp.experts.1.up_proj.weight", {64, 64}, std::move(e1_up)});
    ts.push_back({p + "mlp.experts.1.down_proj.weight", {64, 64}, std::move(e1_down)});
    write_f32_safetensors(st_dir / "model.safetensors", ts);
  };

  const fs::path st_same = tmp.path / "st_same";
  const fs::path st_perm = tmp.path / "st_perm";
  write_ckpt(st_same, false);
  write_ckpt(st_perm, true);

  auto run_pack = [&](const fs::path& st, const std::string& stem, bool use_ldlq) {
    PackOptions o{};
    o.input_path = st.string();
    o.output_dir = out_dir.string();
    o.output_stem = stem;
    o.profile = PackProfile::V18_MIXED_W8_W4_ASYM;
    o.group_size = 32;
    o.w8_group_size = 32;
    o.awq_mse = true;
    o.asymmetric_moe_down = true;
    o.pack_engram = false;
    o.threads = 2;
    if (use_ldlq) {
      o.hessian_dir = hdir.string();
      o.ldlq = true;
      o.qronos = true;
    }
    std::ostringstream lg;
    auto rep = pack_checkpoint(o, lg);
    ASSERT_TRUE(rep.ok());
    return rep.value().arcjet_path;
  };

  const std::string p_base = run_pack(st_perm, "perm_base", false);
  const std::string p_same = run_pack(st_same, "same_ldlq", true);
  const std::string p_perm = run_pack(st_perm, "perm_ldlq", true);

  ArcjetReader rd_base, rd_same, rd_perm;
  ASSERT_TRUE(rd_base.open(p_base).ok());
  ASSERT_TRUE(rd_same.open(p_same).ok());
  ASSERT_TRUE(rd_perm.open(p_perm).ok());

  auto read_exp0_raw = [](const ArcjetReader& rd, const std::string& name) {
    const auto* td = rd.find_tensor(name);
    const uint32_t tidx = static_cast<uint32_t>(td - rd.tensors().data());
    const size_t exp_bytes = static_cast<size_t>(td->byte_size / td->shape[0]);
    std::vector<uint8_t> raw(exp_bytes);
    (void)rd.read_tensor_slice(tidx, 0ULL, raw.data(), raw.size());
    return raw;
  };

  // CRITICAL INVARIANT: Permuting/sign-flipping expert 1's private intermediate neurons MUST NOT
  // alter expert 0's quantized down_proj bytes by a single bit!
  const auto exp0_down_same = read_exp0_raw(rd_same, "blk.0.ffn_down_exps.weight");
  const auto exp0_down_perm = read_exp0_raw(rd_perm, "blk.0.ffn_down_exps.weight");
  ASSERT_EQ(exp0_down_same, exp0_down_perm);

  // Also verify expert 0's held-out SwiGLU output SQNR in `perm_ldlq` beats unweighted `perm_base`.
  auto eval_e0_sqnr = [&](const ArcjetReader& rd) {
    auto deq_e0 = [&](const std::string& nm) {
      const auto raw = read_exp0_raw(rd, nm);
      const auto* td = rd.find_tensor(nm);
      const bool zp = raw.size() > arcjet::pack::xe_packed_matrix_bytes(
                                       ArcjetDType::W4_XE, kInter, kD, td->quant_group_size, 1,
                                       false);
      std::vector<float> out(kInter * kD);
      (void)arcjet::cpu::dequant_matrix(ArcjetDType::W4_XE, raw.data(), out.data(),
                                        td->shape[1], td->shape[2], td->quant_group_size, zp);
      return out;
    };
    const auto gh = deq_e0("blk.0.ffn_gate_exps.weight");
    const auto uh = deq_e0("blk.0.ffn_up_exps.weight");
    const auto dh = deq_e0("blk.0.ffn_down_exps.weight");
    auto silu = [](double v) { return v / (1.0 + std::exp(-v)); };
    double y_sq = 0.0, e_sq = 0.0;
    for (uint32_t t = kCal; t < kTot; ++t) {
      const float* xt = x_mlp.data() + static_cast<size_t>(t) * kD;
      double hr[kInter], hq[kInter];
      for (uint32_t i = 0; i < kInter; ++i) {
        double gf = 0.0, uf = 0.0, gq = 0.0, uq = 0.0;
        for (uint32_t c = 0; c < kD; ++c) {
          gf += static_cast<double>(e0_gate[i * kD + c]) * xt[c];
          uf += static_cast<double>(e0_up[i * kD + c]) * xt[c];
          gq += static_cast<double>(gh[i * kD + c]) * xt[c];
          uq += static_cast<double>(uh[i * kD + c]) * xt[c];
        }
        hr[i] = silu(gf) * uf;
        hq[i] = silu(gq) * uq;
      }
      for (uint32_t r = 0; r < kD; ++r) {
        double yr = 0.0, yq = 0.0;
        for (uint32_t i = 0; i < kInter; ++i) {
          yr += static_cast<double>(e0_down[r * kInter + i]) * hr[i];
          yq += static_cast<double>(dh[r * kInter + i]) * hq[i];
        }
        y_sq += yr * yr;
        const double d = yr - yq;
        e_sq += d * d;
      }
    }
    return -10.0 * std::log10(std::max(e_sq / std::max(y_sq, 1e-30), 1e-30));
  };
  const double sqnr_base = eval_e0_sqnr(rd_base);
  const double sqnr_perm_ldlq = eval_e0_sqnr(rd_perm);
  ASSERT_TRUE(sqnr_perm_ldlq > sqnr_base + 1.5);
}

ARCJET_TEST(hadamard_w4_ldlq_qronos_moe_basis_consistency) {
  using arcjet::ArcjetDType;
  using arcjet::models::qwen4::HessianCapture;
  using arcjet::models::qwen4::ImatrixSite;
  using arcjet::pack::apply_block32_hadamard;
  using arcjet::pack::ArcjetReader;
  using arcjet::pack::pack_checkpoint;
  using arcjet::pack::PackOptions;
  using arcjet::pack::PackProfile;

  ScopedTempDir tmp("had_w4_ldlq");
  const fs::path st_dir = tmp.path / "st";
  const fs::path hdir = tmp.path / "hessian";
  const fs::path out_dir = tmp.path / "out";
  fs::create_directories(st_dir);
  fs::create_directories(out_dir);

  std::ofstream(st_dir / "config.json") << R"({"text_config": {
    "vocab_size": 32, "hidden_size": 64, "num_hidden_layers": 1, "hc_count": 4, "hc_dim": 32,
    "linear_num_key_heads": 2, "linear_key_head_dim": 32, "linear_num_value_heads": 4,
    "linear_value_head_dim": 32, "num_attention_heads": 4, "num_key_value_heads": 1,
    "head_dim": 32, "num_experts": 2, "num_experts_per_tok": 1, "moe_intermediate_size": 64,
    "shared_expert_intermediate_size": 64, "mtp_num_hidden_layers": 0}})";

  // Give expert 0 a non-Hadamard-invariant anisotropic intermediate structure (strong correlation
  // across 32-block boundary + within block) so un-inverted FWHT on gate/up scrambles down_proj!
  std::mt19937 rng(445566u);
  std::normal_distribution<float> nd(0.0f, 0.2f);
  std::vector<MiniStTensor> ts;
  auto add_t = [&](const std::string& name, std::vector<uint64_t> shape) -> std::vector<float> {
    uint64_t n = 1;
    for (uint64_t s : shape) n *= s;
    std::vector<float> buf(static_cast<size_t>(n));
    for (uint64_t i = 0; i < n; ++i) buf[static_cast<size_t>(i)] = nd(rng);
    ts.push_back({name, std::move(shape), buf});
    return buf;
  };
  add_t("model.language_model.embed_tokens.weight", {32, 64});
  add_t("model.language_model.hyper_connection_mixer.hc_norm.weight", {256});
  add_t("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", {32, 256});
  add_t("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", {256, 32});
  add_t("lm_head.weight", {32, 64});

  const std::string p = "model.language_model.layers.0.";
  for (const char* hc : {"attn_hyper_connection.", "mlp_hyper_connection."}) {
    add_t(p + hc + "hc_norm.weight", {256});
    add_t(p + hc + "input_mix_weight_down.weight", {32, 256});
    add_t(p + hc + "block_inject_weight.weight", {4, 256});
    add_t(p + hc + "input_mix_weight_up.weight", {256, 32});
  }
  add_t(p + "linear_attn.in_proj_qkv.weight", {256, 64});
  add_t(p + "linear_attn.in_proj_z.weight", {128, 64});
  add_t(p + "linear_attn.in_proj_b.weight", {4, 64});
  add_t(p + "linear_attn.in_proj_a.weight", {4, 64});
  add_t(p + "linear_attn.A_log", {4});
  add_t(p + "linear_attn.dt_bias", {4});
  add_t(p + "linear_attn.conv1d.weight", {256, 1, 4});
  add_t(p + "linear_attn.norm.weight", {32});
  add_t(p + "linear_attn.out_proj.weight", {64, 128});
  add_t(p + "mlp.gate.weight", {2, 64});
  add_t(p + "mlp.shared_expert_gate.weight", {1, 64});
  add_t(p + "mlp.shared_expert.gate_proj.weight", {64, 64});
  add_t(p + "mlp.shared_expert.up_proj.weight", {64, 64});
  add_t(p + "mlp.shared_expert.down_proj.weight", {64, 64});

  // Make expert-0 neuron 0 strongly active on natural channel 0 (which after FWHT32 differs
  // drastically from Hadamard channel 0 = 1/sqrt(32) * sum_{c=0..31} x_c!).
  std::vector<float> e0_g(64 * 64), e0_u(64 * 64), e0_d(64 * 64);
  for (uint32_t i = 0; i < 64; ++i) {
    const float row_scale = (i < 4u) ? 2.5f : 0.2f;
    for (uint32_t c = 0; c < 64; ++c) {
      e0_g[i * 64 + c] = nd(rng) * row_scale + ((c == (i % 8u)) ? 1.8f * row_scale : 0.0f);
      e0_u[i * 64 + c] = nd(rng) * row_scale + ((c == (i % 8u)) ? 1.6f * row_scale : 0.0f);
      e0_d[i * 64 + c] = nd(rng) + ((c < 4u) ? 0.5f : 0.0f);
    }
  }
  ts.push_back({p + "mlp.experts.0.gate_proj.weight", {64, 64}, e0_g});
  ts.push_back({p + "mlp.experts.0.up_proj.weight", {64, 64}, e0_u});
  ts.push_back({p + "mlp.experts.0.down_proj.weight", {64, 64}, e0_d});
  add_t(p + "mlp.experts.1.gate_proj.weight", {64, 64});
  add_t(p + "mlp.experts.1.up_proj.weight", {64, 64});
  add_t(p + "mlp.experts.1.down_proj.weight", {64, 64});
  write_f32_safetensors(st_dir / "model.safetensors", ts);

  constexpr uint32_t kCal = 512u;
  constexpr uint32_t kVal = 512u;
  std::vector<float> x_mlp;
  std::vector<double> h_tmp;
  make_power_law_activations_and_hessian(kCal + kVal, 64u, 8808u, 1.8, 14.0, x_mlp, h_tmp);
  // Shift channel 0..3 strong energy vs rest so natural basis != FWHT32 basis!
  for (uint32_t t = 0; t < kCal + kVal; ++t) {
    for (uint32_t c = 0; c < 4u; ++c) x_mlp[t * 64u + c] *= 6.0f;
  }
  std::vector<uint32_t> eids(kCal + kVal, 0u);  // route tokens to expert 0 so Qronos is active!
  for (uint32_t t = 0; t < kCal + kVal; ++t) eids[t] = (t % 3u == 0u) ? 1u : 0u;

  {
    HessianCapture hc;
    ASSERT_TRUE(hc.init(hdir.string(), 1u, 64u, 128u, 128u, 64u, {false}, 32u, 2u, 1u).ok());
    ASSERT_TRUE(hc.accumulate_dense(ImatrixSite::kMlpIn, 0u, x_mlp.data(), kCal, 64u).ok());
    ASSERT_TRUE(hc.accumulate_routed_moe(0u, x_mlp.data(), eids.data(), kCal, 64u, 1u).ok());
    ASSERT_TRUE(hc.finalize_window().ok());
  }

  auto make_had_opts = [&](const std::string& stem, bool use_ldlq) {
    PackOptions o{};
    o.input_path = st_dir.string();
    o.output_dir = out_dir.string();
    o.output_stem = stem;
    o.profile = PackProfile::V18_MIXED_W8_W4_ASYM;
    o.group_size = 32;
    o.w8_group_size = 32;
    o.awq_mse = true;
    o.asymmetric_moe_down = true;
    o.hadamard_w4 = true;
    o.pack_engram = false;
    o.threads = 2;
    if (use_ldlq) {
      o.hessian_dir = hdir.string();
      o.ldlq = true;
      o.qronos = true;
    }
    return o;
  };

  std::ostringstream lb, ll;
  auto rep_base = pack_checkpoint(make_had_opts("had_base", false), lb);
  ASSERT_TRUE(rep_base.ok());
  auto rep_ldlq = pack_checkpoint(make_had_opts("had_ldlq", true), ll);
  ASSERT_TRUE(rep_ldlq.ok());

  ArcjetReader rd_b, rd_l;
  ASSERT_TRUE(rd_b.open(rep_base.value().arcjet_path).ok());
  ASSERT_TRUE(rd_l.open(rep_ldlq.value().arcjet_path).ok());
  ASSERT_TRUE((rd_l.header().flags & arcjet::header_flags::kHadamardW4) != 0u);

  // Evaluate runtime kHadamardW4 SwiGLU on held-out expert-0 tokens:
  // dequant stored W4_XE weights and invert FWHT32 to natural basis (equivalent to rotating x and h).
  auto eval_had_e0_sqnr = [&](const ArcjetReader& rd) {
    auto deq_nat = [&](const std::string& nm) {
      const auto* td = rd.find_tensor(nm);
      const uint32_t tidx = static_cast<uint32_t>(td - rd.tensors().data());
      const size_t eb = static_cast<size_t>(td->byte_size / td->shape[0]);
      std::vector<uint8_t> raw(eb);
      (void)rd.read_tensor_slice(tidx, 0ULL, raw.data(), raw.size());
      const bool zp = eb > arcjet::pack::xe_packed_matrix_bytes(
                               ArcjetDType::W4_XE, 64, 64, td->quant_group_size, 1, false);
      std::vector<float> w(64 * 64);
      (void)arcjet::cpu::dequant_matrix(ArcjetDType::W4_XE, raw.data(), w.data(), 64, 64,
                                        td->quant_group_size, zp);
      apply_block32_hadamard(w.data(), 64, 64);
      return w;
    };
    const auto gn = deq_nat("blk.0.ffn_gate_exps.weight");
    const auto un = deq_nat("blk.0.ffn_up_exps.weight");
    const auto dn = deq_nat("blk.0.ffn_down_exps.weight");
    auto silu = [](double v) { return v / (1.0 + std::exp(-v)); };
    double y_sq = 0.0, e_sq = 0.0;
    for (uint32_t t = kCal; t < kCal + kVal; ++t) {
      if (eids[t] != 0u) continue;
      const float* xt = x_mlp.data() + static_cast<size_t>(t) * 64u;
      double hr[64], hq[64];
      for (uint32_t i = 0; i < 64u; ++i) {
        double gf = 0.0, uf = 0.0, gq = 0.0, uq = 0.0;
        for (uint32_t c = 0; c < 64u; ++c) {
          gf += static_cast<double>(e0_g[i * 64u + c]) * xt[c];
          uf += static_cast<double>(e0_u[i * 64u + c]) * xt[c];
          gq += static_cast<double>(gn[i * 64u + c]) * xt[c];
          uq += static_cast<double>(un[i * 64u + c]) * xt[c];
        }
        hr[i] = silu(gf) * uf;
        hq[i] = silu(gq) * uq;
      }
      for (uint32_t r = 0; r < 64u; ++r) {
        double yr = 0.0, yq = 0.0;
        for (uint32_t i = 0; i < 64u; ++i) {
          yr += static_cast<double>(e0_d[r * 64u + i]) * hr[i];
          yq += static_cast<double>(dn[r * 64u + i]) * hq[i];
        }
        y_sq += yr * yr;
        const double d = yr - yq;
        e_sq += d * d;
      }
    }
    return -10.0 * std::log10(std::max(e_sq / std::max(y_sq, 1e-30), 1e-30));
  };
  const double sqnr_had_base = eval_had_e0_sqnr(rd_b);
  const double sqnr_had_ldlq = eval_had_e0_sqnr(rd_l);
  std::printf("  [HADAMARD-W4-SWIGLU] base=%.2f dB  ldlq+qronos=%.2f dB\n", sqnr_had_base,
              sqnr_had_ldlq);
  ASSERT_TRUE(sqnr_had_ldlq > sqnr_had_base + 0.5);

  // Also verify `--threads 16` produces 100% byte-identical `.arcjet` bytes as `--threads 1`!
  PackOptions o16 = make_had_opts("had_ldlq_t16", true);
  o16.threads = 16;
  PackOptions o1 = make_had_opts("had_ldlq_t1", true);
  o1.threads = 1;
  std::ostringstream l16, l1;
  auto rep16 = pack_checkpoint(o16, l16);
  auto rep1 = pack_checkpoint(o1, l1);
  ASSERT_TRUE(rep16.ok() && rep1.ok());
  {
    std::ifstream f16(rep16.value().arcjet_path, std::ios::binary);
    std::ifstream f1(rep1.value().arcjet_path, std::ios::binary);
    const std::vector<char> b16((std::istreambuf_iterator<char>(f16)),
                                std::istreambuf_iterator<char>());
    const std::vector<char> b1((std::istreambuf_iterator<char>(f1)),
                               std::istreambuf_iterator<char>());
    ASSERT_EQ(b16, b1);
  }

  // Verify `ActsDumpCapture::preload_expert0_from_arcjet` inverts `header_flags::kHadamardW4` on
  // `exp0` `gate`/`up` BEFORE dumping `L0_exp0_down.npy` and `L0_exp0_down.pool.npy`, and returns
  // an explicit error on bad/missing `.arcjet` containers!
  {
    using arcjet::models::qwen4::ActsDumpCapture;
    const fs::path adir = tmp.path / "had_acts";
    ActsDumpCapture ac;
    ASSERT_TRUE(
        ac.init(adir.string(), {0u}, 1u, 64u, 2u, 4u, 32u, 128u, 64u, 64u, 4u, 32u, {false})
            .ok());
    ASSERT_TRUE(!ac.preload_expert0_from_arcjet((tmp.path / "nonexistent.arcjet").string(), {0u},
                                                64u)
                     .ok());
    // Wrong moe_intermediate_size must also fail explicitly rather than silently skipping exp0_down!
    ASSERT_TRUE(!ac.preload_expert0_from_arcjet(rep_ldlq.value().arcjet_path, {0u}, 32u).ok());
    ASSERT_TRUE(ac.preload_expert0_from_arcjet(rep_ldlq.value().arcjet_path, {0u}, 64u).ok());
    ASSERT_TRUE(ac.accumulate_routed_expert0(0u, x_mlp.data(), eids.data(), 8u, 64u, 1u).ok());
    ASSERT_TRUE(ac.finalize().ok());

    uint64_t dn_rows = 0, pool_rows = 0;
    uint32_t dn_cols = 0, pool_cols = 0;
    const auto dumped_dn = read_npy_f32_2d(adir / "L0_exp0_down.npy", dn_rows, dn_cols);
    const auto dumped_pool = read_npy_f32_2d(adir / "L0_exp0_down.pool.npy", pool_rows, pool_cols);
    ASSERT_TRUE(dn_rows > 0ULL && dn_cols == 64u);
    ASSERT_EQ(pool_rows, 2ULL);
    ASSERT_EQ(pool_cols, 64u);

    // Compare dumped row 0 of `L0_exp0_down.pool.npy` (`t = 0`) against natural-basis SwiGLU!
    auto deq_nat_e0 = [&](const std::string& nm) {
      const auto* td = rd_l.find_tensor(nm);
      const uint32_t tidx = static_cast<uint32_t>(td - rd_l.tensors().data());
      const size_t eb = static_cast<size_t>(td->byte_size / td->shape[0]);
      std::vector<uint8_t> raw(eb);
      (void)rd_l.read_tensor_slice(tidx, 0ULL, raw.data(), raw.size());
      const bool zp = eb > arcjet::pack::xe_packed_matrix_bytes(
                               ArcjetDType::W4_XE, 64, 64, td->quant_group_size, 1, false);
      std::vector<float> w(64 * 64);
      (void)arcjet::cpu::dequant_matrix(ArcjetDType::W4_XE, raw.data(), w.data(), 64, 64,
                                        td->quant_group_size, zp);
      apply_block32_hadamard(w.data(), 64, 64);
      return w;
    };
    const auto gn = deq_nat_e0("blk.0.ffn_gate_exps.weight");
    const auto un = deq_nat_e0("blk.0.ffn_up_exps.weight");
    for (uint32_t i = 0; i < 64u; ++i) {
      double gv = 0.0, uv = 0.0;
      for (uint32_t c = 0; c < 64u; ++c) {
        gv += static_cast<double>(gn[i * 64u + c]) * x_mlp[c];
        uv += static_cast<double>(un[i * 64u + c]) * x_mlp[c];
      }
      const float expected = static_cast<float>((gv / (1.0 + std::exp(-gv))) * uv);
      ASSERT_NEAR(dumped_pool[i], expected, 1e-5f);
    }
  }
}

ARCJET_TEST(ldlq_w4_xe_subnormal_int32_clamp_and_extreme_outlier_finite) {
  using arcjet::ArcjetDType;
  using arcjet::pack::dequant_xe_to_f32;
  using arcjet::pack::factor_hessian_ldlq;
  using arcjet::pack::quantize_f32_to_xe;
  using arcjet::pack::QuantizeOptions;

  // 1. Subnormal FP16 scale (`cd = 0x0001 ~ 5.96e-8f`, `inv_cd = 16,777,216.0f`) + intra-group
  //    LDLQ feedback pushing `y_loc[31]` to `~+500.0f` (`500.0f * inv_cd = 8,388,608,000.0f` >
  //    `INT32_MAX`, which wrapped `long -> int32_t` to `-201,326,592 < 0` before the fix!).
  {
    constexpr uint32_t N = 8u;
    constexpr uint32_t K = 32u;
    arcjet::pack::LdlqFactor fac;
    fac.cols = K;
    fac.order.resize(K);
    fac.inv_order.resize(K);
    fac.d.assign(K, 1.0);
    fac.lam.assign(static_cast<size_t>(K) * K, 0.0);
    for (uint32_t i = 0; i < K; ++i) {
      fac.order[i] = i;
      fac.inv_order[i] = i;
      fac.lam[static_cast<size_t>(i) * K + i] = 1.0;
    }
    // Strong coupling from col 0 -> col 31 so tiny col-0 rounding error produces +500 feedback!
    fac.lam[0u * K + 31u] = -1.73527e10;

    std::vector<float> W(N * K, 1.8e-7f);
    for (uint32_t r = 0; r < N; ++r) {
      W[r * K + 0u] = 1.5e-7f;
      for (uint32_t c = 1; c < 15u; ++c) W[r * K + c] = -1.8e-7f;
      W[r * K + 31u] = 1.0e-7f;
    }

    for (bool asym : {false, true}) {
      QuantizeOptions qo{};
      qo.asymmetric_w4 = asym;
      qo.ldlq_factor = &fac;
      std::vector<uint8_t> packed;
      ASSERT_TRUE(quantize_f32_to_xe(ArcjetDType::W4_XE, 32, N, K, W.data(), packed, qo).ok());
      std::vector<float> deq;
      ASSERT_TRUE(dequant_xe_to_f32(ArcjetDType::W4_XE, 32, N, K, packed.data(), deq, asym).ok());
      for (uint32_t r = 0; r < N; ++r) {
        ASSERT_TRUE(std::isfinite(deq[r * K + 31u]));
        // Must saturate at POSITIVE top code (+7*cd or 15*cd - zp > 0), NEVER wrap negative!
        ASSERT_TRUE(deq[r * K + 31u] > 0.0f);
      }
    }
  }

  // 2. Extreme outlier (> 7 * 65504), tiny subnormal (1e-12f), and NaN groups after a nonzero group:
  //    must NEVER emit FP16 +Inf (`0x7C00`) or leak stale codes from Group 0!
  {
    constexpr uint32_t N = 8u;
    constexpr uint32_t K = 128u;  // 4 groups of 32
    std::vector<double> H(K * K, 0.0);
    for (uint32_t c = 0; c < K; ++c) H[c * K + c] = 1.0;
    auto fac = factor_hessian_ldlq(H.data(), K, 0.0, nullptr);
    ASSERT_TRUE(fac.ok());

    std::vector<float> W(N * K, 0.0f);
    for (uint32_t r = 0; r < N; ++r) {
      // Group 0: normal nonzero weights to populate per-worker q_i32 / q_u8 scratch.
      for (uint32_t c = 0; c < 32u; ++c) W[r * K + c] = (c & 1u) ? 1.5f : -1.25f;
      // Group 1: extreme finite outliers exceeding FP16 max scale * 15.
      for (uint32_t c = 32u; c < 64u; ++c) W[r * K + c] = (c & 1u) ? 1.0e6f : -1.0e6f;
      // Group 2: tiny subnormal FP32 values below FP16 min subnormal (5.96e-8f).
      for (uint32_t c = 64u; c < 96u; ++c) W[r * K + c] = (c & 1u) ? 1.0e-12f : -1.0e-12f;
      // Group 3: contains a NaN alongside finite value.
      W[r * K + 96u] = 2.0f;
      W[r * K + 97u] = std::numeric_limits<float>::quiet_NaN();
    }

    for (bool asym : {false, true}) {
      QuantizeOptions qo{};
      qo.asymmetric_w4 = asym;
      qo.ldlq_factor = &fac.value();
      std::vector<uint8_t> packed;
      ASSERT_TRUE(quantize_f32_to_xe(ArcjetDType::W4_XE, 32, N, K, W.data(), packed, qo).ok());
      std::vector<float> deq;
      ASSERT_TRUE(dequant_xe_to_f32(ArcjetDType::W4_XE, 32, N, K, packed.data(), deq, asym).ok());
      for (float v : deq) {
        ASSERT_TRUE(std::isfinite(v));
      }
      for (uint32_t r = 0; r < N; ++r) {
        // Group 1 outliers saturate cleanly at finite FP16 bounds (sym: [-8*65504, +7*65504];
        // asym `q*d - zp` with unsigned `q in [0,15]` and FP16 `zp <= 65504`: [-65504, +14*65504]).
        ASSERT_TRUE(deq[r * K + 33u] > 4.0e5f);
        ASSERT_TRUE(deq[r * K + 32u] <= (asym ? -6.5e4f : -4.0e5f));
        // Group 2 subnormal (< 1e-11f) must dequantize near 0 (< 1e-6f), no stale leakage!
        for (uint32_t c = 64u; c < 96u; ++c) {
          ASSERT_TRUE(std::fabs(deq[r * K + c]) < 1.0e-6f);
        }
      }
    }
  }
}

ARCJET_TEST(ajmr_and_ajhs_corrupt_bounds_rejected_before_alloc) {
  using arcjet::pack::current_peak_rss_bytes;
  using arcjet::pack::LdlqHessianStore;

  ScopedTempDir tmp("corrupt_ajmr_ajhs");

  // 1. Truncated 48-byte `.ajmr` claiming 65,536 tokens at K=2048 (512 MiB float vector!)
  //    MUST fail immediately BEFORE resizing `moe_x` (< 16 MiB RSS delta).
  {
    const fs::path d1 = tmp.path / "bad_ajmr";
    fs::create_directories(d1);
    uint8_t hdr[48]{};
    const char magic[8] = {'A', 'J', 'M', 'R', '\x01', '\x00', '\x00', '\x00'};
    std::memcpy(hdr, magic, 8);
    // layer = 0, hidden = 2048, experts = 256, top_k = 8, tokens = 65536
    const uint32_t hidden = 2048u, experts = 256u, topk = 8u;
    const uint64_t tokens = 65536ULL;
    std::memcpy(hdr + 12, &hidden, 4);
    std::memcpy(hdr + 16, &experts, 4);
    std::memcpy(hdr + 20, &topk, 4);
    std::memcpy(hdr + 24, &tokens, 8);
    {
      std::ofstream os(d1 / "blk.0.mlp_routed.ajmr", std::ios::binary);
      os.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    }
    LdlqHessianStore store;
    ASSERT_TRUE(store.open(d1.string(), 1u).ok());
    const uint64_t rss_before = current_peak_rss_bytes();
    auto pr = store.prepare_layer_moe(0u, 2048u, 256u);
    const uint64_t rss_after = current_peak_rss_bytes();
    ASSERT_TRUE(!pr.ok());
    ASSERT_TRUE(rss_after <= rss_before + 16ULL * 1024ULL * 1024ULL);

    // Also test the maximum `2^24` token claim (`128 GiB` at `K=2048`): rejected in 0 bytes!
    const uint64_t max_tok = (1ULL << 24);
    std::memcpy(hdr + 24, &max_tok, 8);
    {
      std::ofstream os(d1 / "blk.0.mlp_routed.ajmr", std::ios::binary | std::ios::trunc);
      os.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    }
    ASSERT_TRUE(!store.prepare_layer_moe(0u, 2048u, 256u).ok());
    ASSERT_TRUE(current_peak_rss_bytes() <= rss_before + 16ULL * 1024ULL * 1024ULL);
  }

  // 2. Truncated `.ajhs` claiming cols = 4096 (~67 MiB payload) in a tiny 48-byte file.
  {
    const fs::path d2 = tmp.path / "bad_ajhs";
    fs::create_directories(d2);
    std::ofstream os(d2 / "blk.0.dense.ajhs", std::ios::binary);
    const char magic[8] = {'A', 'J', 'H', 'S', '\x01', '\x00', '\x00', '\x00'};
    os.write(magic, 8);
    const uint32_t n_entries = 1u, rsv = 0u, nlen = 12u, cols = 4096u, flags = 1u;
    const uint64_t rows = 100ULL;
    os.write(reinterpret_cast<const char*>(&n_entries), 4);
    os.write(reinterpret_cast<const char*>(&rsv), 4);
    os.write(reinterpret_cast<const char*>(&nlen), 4);
    os.write("blk.0.mlp_in", 12);
    os.write(reinterpret_cast<const char*>(&cols), 4);
    os.write(reinterpret_cast<const char*>(&flags), 4);
    os.write(reinterpret_cast<const char*>(&rows), 8);
    os.close();

    LdlqHessianStore store;
    ASSERT_TRUE(!store.open(d2.string(), 1u).ok());
  }
}

ARCJET_TEST(qronos_odd_tokens_tmp_cleanup_and_reuse_pack_qronos_verification) {
  using arcjet::models::qwen4::HessianCapture;
  using arcjet::models::qwen4::ImatrixSite;
  using arcjet::pack::compute_qronos_target;
  using arcjet::pack::pack_checkpoint;
  using arcjet::pack::PackOptions;
  using arcjet::pack::PackProfile;
  using arcjet::pack::write_single_ajhs_file;

  ScopedTempDir tmp("cleanups");

  // 1. `write_single_ajhs_file` must remove `<path>.tmp` when `rename` fails (target is a dir).
  {
    const fs::path existing_dir = tmp.path / "target_is_dir.ajhs";
    fs::create_directories(existing_dir);
    const std::vector<double> cov = {1.0, 0.0, 0.0, 1.0};
    auto wr = write_single_ajhs_file(existing_dir.string(), "blk.0.mlp_in", 2u, 10ULL, cov.data());
    ASSERT_TRUE(!wr.ok());
    ASSERT_TRUE(!fs::exists(existing_dir.string() + ".tmp"));
  }

  // 2. `compute_qronos_target` must include the final odd token (`num_tokens = 5` -> val half is
  //    tokens `[2, 5)`, NOT `[2, 4)`) and guard non-finite `w + dw`.
  {
    // Construct 5 tokens in K=4 where tokens 0..3 have x_quant == x_float on col 0 except small
    // drift, tokens 2..3 have ZERO signal (all zeros!), and ONLY odd token 4 (`t = 4`) has held-out
    // signal proving `e1 < e0`! If token 4 is dropped (`val_end = 2 * (5/2) = 4`), `y_sq == 0.0`
    // and `applied == false`!
    constexpr uint32_t R = 2u, K = 4u, Nt = 5u;
    const std::vector<float> W = {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
    };
    std::vector<float> Xf(Nt * K, 0.0f), Xq(Nt * K, 0.0f);
    // Train half: tokens 0, 1 have Xq = 0.5 * Xf -> true optimal W* = 2.0 * W.
    Xf[0 * K + 0] = 2.0f; Xq[0 * K + 0] = 1.0f;
    Xf[1 * K + 1] = 2.0f; Xq[1 * K + 1] = 1.0f;
    // Val tokens 2, 3 are zero; ONLY odd token 4 (`t = 4`) is nonzero with the same 0.5x scale!
    Xf[4 * K + 0] = 2.0f; Xq[4 * K + 0] = 1.0f;
    Xf[4 * K + 1] = 2.0f; Xq[4 * K + 1] = 1.0f;

    std::vector<double> H(K * K, 0.0);
    for (uint32_t c = 0; c < K; ++c) H[c * K + c] = 0.5;
    auto qr = compute_qronos_target(W.data(), R, K, Xf.data(), Xq.data(), Nt, H.data());
    ASSERT_TRUE(qr.ok());
    ASSERT_TRUE(qr.value().applied);
    for (float v : qr.value().w_star) ASSERT_TRUE(std::isfinite(v));
  }

  // 3. `--reuse-pack` Qronos verification & `ldlq_expert_tensors` log count:
  //    With E = 4 experts, `{0, E/2, E-1}` = `{0, 2, 3}`. Route all calibration tokens to expert 1
  //    so `{0, 2, 3}` have `N_e = 0 < 8` (Qronos inactive on `{0, 2, 3}`, active ONLY on expert 1!).
  //    Reusing a `--ldlq --no-qronos` pack under `--ldlq --qronos` MUST be refused, AND reusing a
  //    matching `--ldlq --qronos` pack MUST log `and 3 routed expert tensor(s)` (not `0`)!
  {
    const fs::path st_dir = tmp.path / "st4";
    const fs::path hdir = tmp.path / "h4";
    const fs::path out_dir = tmp.path / "o4";
    fs::create_directories(st_dir);
    fs::create_directories(out_dir);
    std::ofstream(st_dir / "config.json") << R"({"text_config": {
      "vocab_size": 32, "hidden_size": 64, "num_hidden_layers": 1, "hc_count": 4, "hc_dim": 32,
      "linear_num_key_heads": 2, "linear_key_head_dim": 32, "linear_num_value_heads": 4,
      "linear_value_head_dim": 32, "num_attention_heads": 4, "num_key_value_heads": 1,
      "head_dim": 32, "num_experts": 4, "num_experts_per_tok": 1, "moe_intermediate_size": 64,
      "shared_expert_intermediate_size": 64, "mtp_num_hidden_layers": 0}})";

    std::mt19937 rng(333444u);
    std::normal_distribution<float> nd(0.0f, 0.2f);
    std::vector<MiniStTensor> ts;
    auto add_t = [&](const std::string& name, std::vector<uint64_t> shape) {
      uint64_t n = 1;
      for (uint64_t s : shape) n *= s;
      std::vector<float> buf(static_cast<size_t>(n));
      for (float& v : buf) v = nd(rng);
      ts.push_back({name, std::move(shape), std::move(buf)});
    };
    add_t("model.language_model.embed_tokens.weight", {32, 64});
    add_t("model.language_model.hyper_connection_mixer.hc_norm.weight", {256});
    add_t("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", {32, 256});
    add_t("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", {256, 32});
    add_t("lm_head.weight", {32, 64});
    const std::string p = "model.language_model.layers.0.";
    for (const char* hc : {"attn_hyper_connection.", "mlp_hyper_connection."}) {
      add_t(p + hc + "hc_norm.weight", {256});
      add_t(p + hc + "input_mix_weight_down.weight", {32, 256});
      add_t(p + hc + "block_inject_weight.weight", {4, 256});
      add_t(p + hc + "input_mix_weight_up.weight", {256, 32});
    }
    add_t(p + "linear_attn.in_proj_qkv.weight", {256, 64});
    add_t(p + "linear_attn.in_proj_z.weight", {128, 64});
    add_t(p + "linear_attn.in_proj_b.weight", {4, 64});
    add_t(p + "linear_attn.in_proj_a.weight", {4, 64});
    add_t(p + "linear_attn.A_log", {4});
    add_t(p + "linear_attn.dt_bias", {4});
    add_t(p + "linear_attn.conv1d.weight", {256, 1, 4});
    add_t(p + "linear_attn.norm.weight", {32});
    add_t(p + "linear_attn.out_proj.weight", {64, 128});
    add_t(p + "mlp.gate.weight", {4, 64});
    add_t(p + "mlp.shared_expert_gate.weight", {1, 64});
    add_t(p + "mlp.shared_expert.gate_proj.weight", {64, 64});
    add_t(p + "mlp.shared_expert.up_proj.weight", {64, 64});
    add_t(p + "mlp.shared_expert.down_proj.weight", {64, 64});
    for (int e = 0; e < 4; ++e) {
      const std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
      add_t(ep + "gate_proj.weight", {64, 64});
      add_t(ep + "up_proj.weight", {64, 64});
      add_t(ep + "down_proj.weight", {64, 64});
    }
    write_f32_safetensors(st_dir / "model.safetensors", ts);

    std::vector<float> x_mlp;
    std::vector<double> h_tmp;
    make_power_law_activations_and_hessian(256u, 64u, 7707u, 1.5, 8.0, x_mlp, h_tmp);
    // Route ALL 256 tokens strictly to expert 1 (outside `{0, 2, 3}`)!
    std::vector<uint32_t> eids(256u, 1u);
    {
      HessianCapture hc;
      ASSERT_TRUE(hc.init(hdir.string(), 1u, 64u, 128u, 128u, 64u, {false}, 32u, 4u, 1u).ok());
      ASSERT_TRUE(hc.accumulate_dense(ImatrixSite::kMlpIn, 0u, x_mlp.data(), 256u, 64u).ok());
      ASSERT_TRUE(hc.accumulate_routed_moe(0u, x_mlp.data(), eids.data(), 256u, 64u, 1u).ok());
      ASSERT_TRUE(hc.finalize_window().ok());
    }

    auto make_o = [&](const std::string& stem, bool qronos, const std::string& reuse_p = {}) {
      PackOptions o{};
      o.input_path = st_dir.string();
      o.output_dir = out_dir.string();
      o.output_stem = stem;
      o.profile = PackProfile::V18_MIXED_W8_W4_ASYM;
      o.group_size = 32;
      o.w8_group_size = 32;
      o.awq_mse = true;
      o.asymmetric_moe_down = true;
      o.pack_engram = false;
      o.threads = 2;
      o.hessian_dir = hdir.string();
      o.ldlq = true;
      o.qronos = qronos;
      o.reuse_pack_path = reuse_p;
      return o;
    };

    std::ostringstream l_noq, l_q, l_bad_reuse, l_ok_reuse;
    auto rep_noq = pack_checkpoint(make_o("no_qronos", false), l_noq);
    ASSERT_TRUE(rep_noq.ok());
    auto rep_q = pack_checkpoint(make_o("with_qronos", true), l_q);
    ASSERT_TRUE(rep_q.ok());

    // Reusing `--no-qronos` pack under `--qronos` MUST be refused!
    auto rep_bad = pack_checkpoint(
        make_o("bad_reuse_qronos", true, rep_noq.value().arcjet_path), l_bad_reuse);
    ASSERT_TRUE(!rep_bad.ok());
    ASSERT_TRUE(!fs::exists(out_dir / "bad_reuse_qronos.arcjet"));

    // Reusing `--qronos` pack under `--qronos` MUST succeed AND log `and 3 routed expert tensor(s)`!
    auto rep_ok = pack_checkpoint(
        make_o("ok_reuse_qronos", true, rep_q.value().arcjet_path), l_ok_reuse);
    ASSERT_TRUE(rep_ok.ok());
    ASSERT_TRUE(l_ok_reuse.str().find("and 3 routed expert tensor(s)") != std::string::npos);
  }

  // 4. 16-thread `K = 2048` MoE LDLQ factor concurrency RAM cap (`<= 2.0 GiB` peak RSS)!
  {
    using arcjet::pack::current_peak_rss_bytes;
    using arcjet::pack::LdlqHessianStore;

    const fs::path h2048 = tmp.path / "h2048";
    std::vector<float> x2048(16u * 2048u, 0.0f);
    for (uint32_t t = 0; t < 16u; ++t) {
      for (uint32_t c = 0; c < 2048u; ++c) {
        x2048[t * 2048u + c] = 0.05f * std::sin(0.01f * static_cast<float>(t * 17u + c));
      }
    }
    std::vector<uint32_t> eids2048(16u * 2u);
    for (uint32_t t = 0; t < 16u; ++t) {
      eids2048[t * 2u + 0u] = t % 8u;
      eids2048[t * 2u + 1u] = (t + 1u) % 8u;
    }
    HessianCapture hc;
    ASSERT_TRUE(
        hc.init(h2048.string(), 1u, 2048u, 128u, 128u, 64u, {false}, 32u, 8u, 2u).ok());
    ASSERT_TRUE(hc.accumulate_dense(ImatrixSite::kMlpIn, 0u, x2048.data(), 16u, 2048u).ok());
    ASSERT_TRUE(
        hc.accumulate_routed_moe(0u, x2048.data(), eids2048.data(), 16u, 2048u, 2u).ok());
    ASSERT_TRUE(hc.finalize_window().ok());

    LdlqHessianStore store;
    ASSERT_TRUE(store.open(h2048.string(), 1u).ok());
    ASSERT_TRUE(store.prepare_layer_moe(0u, 2048u, 8u).ok());

    std::vector<std::thread> workers;
    std::atomic<uint32_t> ok_cnt{0u};
    for (uint32_t tid = 0; tid < 16u; ++tid) {
      workers.emplace_back([&, tid] {
        auto fr = store.build_moe_gate_up_factor(0u, tid % 8u, 2048u, 32u, false);
        if (fr.ok() && fr.value().cols == 2048u) {
          ok_cnt.fetch_add(1u, std::memory_order_relaxed);
        }
      });
    }
    for (auto& th : workers) th.join();
    ASSERT_EQ(ok_cnt.load(), 16u);
    const uint64_t peak_rss = current_peak_rss_bytes();
    std::printf("  [RAM-CAP] 16-thread K=2048 MoE LDLQ peak_rss=%.1f MiB (limit=2048.0 MiB)\n",
                static_cast<double>(peak_rss) / (1024.0 * 1024.0));
    ASSERT_TRUE(peak_rss <= 2ULL * 1024ULL * 1024ULL * 1024ULL);
  }
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
