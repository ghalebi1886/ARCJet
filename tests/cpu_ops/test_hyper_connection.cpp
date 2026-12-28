#include "arcjet/cpu_ops.h"
#include "test_harness.h"

#include <cmath>
#include <vector>

using namespace arcjet::cpu;

ARCJET_TEST(rms_norm_and_grouped_rms_norm) {
  const float x[4] = {1.0f, -2.0f, 3.0f, -4.0f};
  const float w[4] = {1.0f, 0.5f, 2.0f, 1.5f};
  float out[4] = {};
  rms_norm(x, w, out, 4, 1e-6f);
  // mean(x^2) = (1 + 4 + 9 + 16) / 4 = 7.5
  const float inv_rms = 1.0f / std::sqrt(7.5f + 1e-6f);
  for (int i = 0; i < 4; ++i) {
    ASSERT_NEAR(out[i], x[i] * inv_rms * w[i], 1e-6f);
  }

  // Grouped RMSNorm: 2 groups of dim 2
  const float gx[4] = {3.0f, 4.0f, 0.0f, 2.0f};
  const float gw[4] = {1.0f, 1.0f, 2.0f, 3.0f};
  float gout[4] = {};
  grouped_rms_norm(gx, gw, gout, 2, 2, 1e-6f);
  const float r0 = 1.0f / std::sqrt(12.5f + 1e-6f);
  const float r1 = 1.0f / std::sqrt(2.0f + 1e-6f);
  ASSERT_NEAR(gout[0], 3.0f * r0, 1e-6f);
  ASSERT_NEAR(gout[1], 4.0f * r0, 1e-6f);
  ASSERT_NEAR(gout[2], 0.0f, 1e-6f);
  ASSERT_NEAR(gout[3], 2.0f * r1 * 3.0f, 1e-6f);
}

ARCJET_TEST(hc_zero_inject_reduces_to_exact_residual_add) {
  constexpr size_t T = 2;
  constexpr size_t HC = 4;
  constexpr size_t D = 8;
  constexpr size_t LR = 4;

  std::vector<float> tok(T * D);
  for (size_t i = 0; i < tok.size(); ++i) tok[i] = 0.25f * static_cast<float>(i + 1);

  std::vector<float> res_hc(T * HC * D, 0.0f);
  hc_init(tok.data(), res_hc.data(), T, HC, D);
  for (size_t t = 0; t < T; ++t) {
    for (size_t s = 0; s < HC; ++s) {
      for (size_t d = 0; d < D; ++d) {
        ASSERT_NEAR(res_hc[(t * HC + s) * D + d], tok[t * D + d], 0.0f);
      }
    }
  }

  std::vector<float> w_norm(HC * D, 1.0f);
  std::vector<float> w_down(LR * HC * D, 0.0f);
  std::vector<float> w_up(HC * D * LR, 0.0f);
  std::vector<float> w_inject(HC * HC * D, 0.0f);  // zero-init -> inject = 0 -> 2*sigmoid(0) = 1.0
  std::vector<float> mixed(T * D, 0.0f);
  std::vector<float> inject(T * HC, 99.0f);
  std::vector<float> scratch(hc_mix_scratch_floats(HC, D, LR), 0.0f);

  hc_mix(res_hc.data(), w_norm.data(), w_down.data(), w_up.data(), w_inject.data(),
         mixed.data(), inject.data(), scratch.data(), T, HC, D, LR, 1e-6f);

  // When w_down = w_up = 0, gate = 0 -> sigmoid(0) = 0.5 -> mixed = 0.5 * rms_norm(tok)
  for (size_t t = 0; t < T; ++t) {
    float norm_tok[D] = {};
    rms_norm(tok.data() + t * D, w_norm.data(), norm_tok, D, 1e-6f);
    for (size_t d = 0; d < D; ++d) {
      ASSERT_NEAR(mixed[t * D + d], 0.5f * norm_tok[d], 1e-6f);
    }
    for (size_t s = 0; s < HC; ++s) {
      ASSERT_NEAR(inject[t * HC + s], 0.0f, 1e-6f);
    }
  }

  std::vector<float> y(T * D);
  for (size_t i = 0; i < y.size(); ++i) y[i] = -0.1f * static_cast<float>(i + 1);
  std::vector<float> expected = res_hc;
  for (size_t t = 0; t < T; ++t) {
    for (size_t s = 0; s < HC; ++s) {
      for (size_t d = 0; d < D; ++d) {
        expected[(t * HC + s) * D + d] += y[t * D + d];
      }
    }
  }

  hc_combine(res_hc.data(), y.data(), inject.data(), T, HC, D);
  for (size_t i = 0; i < res_hc.size(); ++i) {
    ASSERT_NEAR(res_hc[i], expected[i], 1e-6f);
  }
}

ARCJET_TEST(hc_mix_nonzero_gate_and_head_collapse) {
  constexpr size_t T = 1;
  constexpr size_t HC = 4;
  constexpr size_t D = 4;
  constexpr size_t LR = 2;

  std::vector<float> res_hc(HC * D);
  for (size_t i = 0; i < res_hc.size(); ++i) {
    res_hc[i] = static_cast<float>(static_cast<int>(i % 7) - 3) * 0.5f;
  }
  std::vector<float> w_norm(HC * D, 1.0f);
  std::vector<float> w_down(LR * HC * D, 0.1f);
  std::vector<float> w_up(HC * D * LR, 0.2f);
  std::vector<float> scratch(hc_mix_scratch_floats(HC, D, LR), 0.0f);
  std::vector<float> mixed(D, 0.0f);

  // Final head collapse: w_inject = nullptr, inject_out = nullptr
  hc_mix(res_hc.data(), w_norm.data(), w_down.data(), w_up.data(), nullptr,
         mixed.data(), nullptr, scratch.data(), T, HC, D, LR, 1e-6f);

  // Independent hand calculation
  float xn[HC * D] = {};
  grouped_rms_norm(res_hc.data(), w_norm.data(), xn, HC, D, 1e-6f);
  float sum_xn = 0.0f;
  for (float v : xn) sum_xn += v;
  // Each row of w_down is all 0.1 -> (w_down @ xn) / 4 = 0.1 * sum_xn / 4
  float lo_in = 0.1f * sum_xn / 4.0f;
  float lo_val = lo_in / (1.0f + std::exp(-lo_in));
  // Each row of w_up is [0.2, 0.2] -> gate = 0.4 * lo_val
  float sig_gate = 1.0f / (1.0f + std::exp(-0.4f * lo_val));
  for (size_t d = 0; d < D; ++d) {
    float acc = 0.0f;
    for (size_t s = 0; s < HC; ++s) acc += xn[s * D + d] * sig_gate;
    ASSERT_NEAR(mixed[d], acc / 4.0f, 1e-6f);
  }
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
