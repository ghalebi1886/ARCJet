#include "arcjet/cpu_ops.h"
#include "test_harness.h"

#include <cmath>
#include <vector>

using namespace arcjet::cpu;

ARCJET_TEST(gdn_l2_norm_distinct_from_rmsnorm) {
  const float x[4] = {3.0f, 4.0f, 0.0f, 0.0f};
  float out[4] = {};
  gdn_l2_norm(x, out, 1, 4, 1e-6f);
  // Exact L2 norm: denom = sqrt(9 + 16 + 1e-6) = sqrt(25 + 1e-6) ~= 5.0
  // (RMSNorm would divide by sqrt(25/4) = 2.5 instead!)
  const float inv = 1.0f / std::sqrt(25.0f + 1e-6f);
  ASSERT_NEAR(out[0], 3.0f * inv, 1e-6f);
  ASSERT_NEAR(out[1], 4.0f * inv, 1e-6f);
  ASSERT_NEAR(out[2], 0.0f, 1e-6f);
  ASSERT_NEAR(out[3], 0.0f, 1e-6f);
}

ARCJET_TEST(deltanet_cyclic_head_broadcast_iv1_mod_16) {
  // Verify iv1=16 uses ik1=0 (NOT ik1=8 as contiguous GQA grouping would!)
  constexpr size_t HK = 16;
  constexpr size_t HV = 32;
  constexpr size_t DK = 4;
  constexpr size_t DV = 4;

  std::vector<float> q(HK * DK, 0.0f);
  std::vector<float> k(HK * DK, 0.0f);
  std::vector<float> v(HV * DV, 0.0f);
  std::vector<float> g_d(HV, 0.0f);   // exp(0) = 1
  std::vector<float> beta(HV, 1.0f);  // full write

  // Put distinct unit vectors ONLY in k_head=0 and k_head=8
  k[0 * DK + 0] = 1.0f;
  q[0 * DK + 0] = 1.0f;
  k[8 * DK + 1] = 1.0f;
  q[8 * DK + 1] = 1.0f;

  // Put distinct values in v_head=16 and v_head=0
  for (size_t d = 0; d < DV; ++d) {
    v[0 * DV + d] = 2.0f;
    v[16 * DV + d] = 5.0f;
  }

  std::vector<float> state(HV * DK * DV, 0.0f);
  std::vector<float> out(HV * DV, 0.0f);
  std::vector<float> scratch(DV, 0.0f);

  deltanet_recurrent(q.data(), k.data(), v.data(), g_d.data(), beta.data(),
                     state.data(), out.data(), scratch.data(), 1, HK, DK, HV, DV);

  const float scale = 1.0f / std::sqrt(static_cast<float>(DV));
  // v_head=16 maps to k_head = 16 % 16 = 0 -> S[0, d] = 1.0 * 5.0 -> out = 5.0 * scale
  // If it mistakenly used 16 / 2 = 8, k[8] is [0,1,0,0] so S[1,d]=5.0, S[0,d]=0!
  for (size_t d = 0; d < DV; ++d) {
    ASSERT_NEAR(state[(16 * DK + 0) * DV + d], 5.0f, 1e-6f);
    ASSERT_NEAR(state[(16 * DK + 1) * DV + d], 0.0f, 1e-6f);
    ASSERT_NEAR(out[16 * DV + d], 5.0f * scale, 1e-6f);
  }
}

ARCJET_TEST(deltanet_chunkwise_matches_recurrent_over_130_tokens) {
  constexpr size_t T = 130;  // 64 + 64 + 2 (multi-chunk + partial tail)
  constexpr size_t HK = 4;
  constexpr size_t HV = 8;
  constexpr size_t DK = 8;
  constexpr size_t DV = 8;

  std::vector<float> q(T * HK * DK);
  std::vector<float> k(T * HK * DK);
  std::vector<float> v(T * HV * DV);
  std::vector<float> g_d(T * HV);
  std::vector<float> beta(T * HV);

  for (size_t i = 0; i < q.size(); ++i) q[i] = std::sin(0.17f * static_cast<float>(i + 1));
  for (size_t i = 0; i < k.size(); ++i) k[i] = std::cos(0.23f * static_cast<float>(i + 1));
  for (size_t t = 0; t < T; ++t) {
    gdn_l2_norm(q.data() + t * HK * DK, q.data() + t * HK * DK, HK, DK, 1e-6f);
    gdn_l2_norm(k.data() + t * HK * DK, k.data() + t * HK * DK, HK, DK, 1e-6f);
  }
  for (size_t i = 0; i < v.size(); ++i) v[i] = 0.5f * std::sin(0.31f * static_cast<float>(i + 1));
  for (size_t i = 0; i < g_d.size(); ++i) g_d[i] = -0.05f - 0.1f * std::fabs(std::sin(0.13f * static_cast<float>(i)));
  for (size_t i = 0; i < beta.size(); ++i) beta[i] = sigmoid_f32(std::sin(0.29f * static_cast<float>(i)));

  std::vector<float> state_rec(HV * DK * DV, 0.0f);
  std::vector<float> state_chk(HV * DK * DV, 0.0f);
  std::vector<float> out_rec(T * HV * DV, 0.0f);
  std::vector<float> out_chk(T * HV * DV, 0.0f);
  std::vector<float> scratch_rec(DV, 0.0f);
  std::vector<float> scratch_chk(deltanet_chunkwise_scratch_floats(64, DV), 0.0f);

  // Sequential token-by-token recurrent decode
  for (size_t t = 0; t < T; ++t) {
    deltanet_recurrent(q.data() + t * HK * DK, k.data() + t * HK * DK,
                       v.data() + t * HV * DV, g_d.data() + t * HV,
                       beta.data() + t * HV, state_rec.data(),
                       out_rec.data() + t * HV * DV, scratch_rec.data(),
                       1, HK, DK, HV, DV);
  }

  // Chunkwise prefill (C = 64)
  deltanet_chunkwise(q.data(), k.data(), v.data(), g_d.data(), beta.data(),
                     state_chk.data(), out_chk.data(), scratch_chk.data(),
                     T, HK, DK, HV, DV, 64);

  float max_out_err = 0.0f;
  float max_out_mag = 0.0f;
  for (size_t i = 0; i < out_rec.size(); ++i) {
    max_out_err = std::fmax(max_out_err, std::fabs(out_rec[i] - out_chk[i]));
    max_out_mag = std::fmax(max_out_mag, std::fabs(out_rec[i]));
  }
  ASSERT_TRUE(max_out_mag > 0.01f);
  ASSERT_TRUE(max_out_err <= 1e-5f);

  float max_state_err = 0.0f;
  for (size_t i = 0; i < state_rec.size(); ++i) {
    max_state_err = std::fmax(max_state_err, std::fabs(state_rec[i] - state_chk[i]));
  }
  ASSERT_TRUE(max_state_err <= 1e-5f);
}

ARCJET_TEST(deltanet_norm_gated_and_conv1d_silu) {
  const float o[4] = {1.0f, -1.0f, 2.0f, -2.0f};
  const float w[4] = {1.0f, 2.0f, 0.5f, 1.5f};
  const float z[4] = {0.5f, -0.5f, 1.0f, -1.0f};
  float out[4] = {};
  deltanet_norm_gated(o, w, z, out, 1, 1, 4, 1e-6f);

  float rn[4] = {};
  rms_norm(o, w, rn, 4, 1e-6f);
  for (int i = 0; i < 4; ++i) {
    ASSERT_NEAR(out[i], rn[i] * silu_f32(z[i]), 1e-6f);
  }

  // Verify GGUF/PyTorch [oldest..newest] conv1d tap order: wc = [1, 2, 3, 4]
  const float x_imp[5] = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  const float wc[4] = {1.0f, 2.0f, 3.0f, 4.0f};  // wc[3] = current t, wc[0] = t-3
  float conv_out[5] = {};
  float conv_state[3] = {};
  size_t conv_pos = 0;
  causal_conv1d_silu(x_imp, wc, conv_out, conv_state, conv_pos, 5, 1, 4);
  ASSERT_NEAR(conv_out[0], silu_f32(4.0f), 1e-6f);
  ASSERT_NEAR(conv_out[1], silu_f32(3.0f), 1e-6f);
  ASSERT_NEAR(conv_out[2], silu_f32(2.0f), 1e-6f);
  ASSERT_NEAR(conv_out[3], silu_f32(1.0f), 1e-6f);
  ASSERT_NEAR(conv_out[4], 0.0f, 1e-6f);
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
