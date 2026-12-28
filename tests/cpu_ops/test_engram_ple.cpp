#include "arcjet/cpu_ops.h"
#include "test_harness.h"

#include <cmath>
#include <vector>

using namespace arcjet;
using namespace arcjet::cpu;

ARCJET_TEST(engram_hash_and_eos_truncation) {
  constexpr uint32_t EOS = Qwen4Config::eos_token_id;
  constexpr uint32_t IMG = Qwen4Config::image_token_id;
  const uint32_t tokens[5] = {10, EOS, 20, IMG, 30};

  // Position 0: no predecessors -> [10, EOS, EOS]
  uint32_t ctx[3] = {};
  engram_build_context(tokens, 0, EOS, ctx, 3);
  ASSERT_EQ(ctx[0], 10u);
  ASSERT_EQ(ctx[1], EOS);
  ASSERT_EQ(ctx[2], EOS);

  // Position 2: token[1] is EOS -> truncates -> [20, EOS, EOS]
  engram_build_context(tokens, 2, EOS, ctx, 3);
  ASSERT_EQ(ctx[0], 20u);
  ASSERT_EQ(ctx[1], EOS);
  ASSERT_EQ(ctx[2], EOS);

  // Position 3: token[2]=20, token[1]=EOS -> [IMG, 20, EOS]
  engram_build_context(tokens, 3, EOS, ctx, 3);
  ASSERT_EQ(ctx[0], IMG);
  ASSERT_EQ(ctx[1], 20u);
  ASSERT_EQ(ctx[2], EOS);

  // Position 4: [30, IMG, 20]
  engram_build_context(tokens, 4, EOS, ctx, 3);
  ASSERT_EQ(ctx[0], 30u);
  ASSERT_EQ(ctx[1], IMG);
  ASSERT_EQ(ctx[2], 20u);

  const uint64_t mults[3] = {2654435761ULL, 40503ULL, 11400714819323198485ULL};
  uint64_t vocabs[16], offsets[16], rows[16] = {};
  for (int h = 0; h < 16; ++h) {
    vocabs[h] = 1000ULL + static_cast<uint64_t>(h * 17);
    offsets[h] = static_cast<uint64_t>(h) * 2000ULL;
  }

  engram_hash_heads(ctx, mults, vocabs, offsets, rows, 3, 8);
  const uint64_t m2 = (uint64_t{30} * mults[0]) ^ (uint64_t{IMG} * mults[1]);
  const uint64_t m3 = m2 ^ (uint64_t{20} * mults[2]);
  for (int h = 0; h < 8; ++h) {
    ASSERT_EQ(rows[h], (m2 % vocabs[h]) + offsets[h]);
  }
  for (int h = 8; h < 16; ++h) {
    ASSERT_EQ(rows[h], (m3 % vocabs[h]) + offsets[h]);
  }
}

ARCJET_TEST(engram_signed_sqrt_gate_and_dilated_conv_prefill_vs_decode) {
  constexpr size_t T = 12;
  constexpr size_t HC = 4;
  constexpr size_t D = 8;
  constexpr size_t PLE_DIM = 8;
  constexpr size_t K = 4;
  constexpr size_t DIL = 3;
  constexpr size_t HIST = (K - 1) * DIL;  // 9

  // Test negative dot sign preservation explicitly:
  // If key_n and query_n are opposite, s < 0 -> gate = sigmoid(-sqrt(|s|)) < 0.5
  std::vector<float> res_neg(HC * D, 1.0f);
  std::vector<float> emb_neg(PLE_DIM, 1.0f);
  std::vector<float> w_key_neg(HC * D * PLE_DIM, -0.25f);  // negative key -> dot < 0
  std::vector<float> w_val_one(D * PLE_DIM, 0.125f);       // value = 1.0
  std::vector<float> ones_norm(HC * D, 1.0f);
  std::vector<float> zero_conv(HC * D * K, 0.0f);
  std::vector<float> cstate_neg(HIST * HC * D, 0.0f);
  size_t cpos_neg = 0;
  std::vector<float> scratch(engram_apply_scratch_floats(HC, D), 0.0f);

  engram_apply(res_neg.data(), emb_neg.data(), w_key_neg.data(), w_val_one.data(),
               ones_norm.data(), ones_norm.data(), ones_norm.data(), zero_conv.data(),
               cstate_neg.data(), cpos_neg, scratch.data(), 1, HC, D, PLE_DIM, K, DIL, 1e-6f);

  // key_n = -1, query_n = +1 -> dot = -D -> s = -D / sqrt(D) = -sqrt(D)
  const float s_expected = -std::sqrt(static_cast<float>(D));
  const float g_expected = 1.0f / (1.0f + std::exp(std::sqrt(std::fabs(s_expected))));
  ASSERT_TRUE(g_expected < 0.2f);
  // res = hidden(1.0) + value(1.0)*g_expected + silu(0)
  ASSERT_NEAR(res_neg[0], 1.0f + g_expected, 1e-5f);

  // Now verify prefill(T=12) == 12 step-by-step decodes with non-zero dilated conv1d
  std::vector<float> res_prefill(T * HC * D);
  std::vector<float> emb(T * PLE_DIM);
  for (size_t i = 0; i < res_prefill.size(); ++i) {
    res_prefill[i] = std::sin(0.3f * static_cast<float>(i + 1));
  }
  for (size_t i = 0; i < emb.size(); ++i) {
    emb[i] = std::cos(0.2f * static_cast<float>(i + 1));
  }
  std::vector<float> res_decode = res_prefill;

  std::vector<float> w_key(HC * D * PLE_DIM);
  std::vector<float> w_val(D * PLE_DIM);
  std::vector<float> w_conv(HC * D * K);
  for (size_t i = 0; i < w_key.size(); ++i) w_key[i] = 0.05f * std::sin(static_cast<float>(i + 1));
  for (size_t i = 0; i < w_val.size(); ++i) w_val[i] = 0.07f * std::cos(static_cast<float>(i + 1));
  for (size_t i = 0; i < w_conv.size(); ++i) w_conv[i] = 0.2f * std::sin(0.7f * static_cast<float>(i + 1));

  std::vector<float> cstate_pre(HIST * HC * D, 0.0f);
  std::vector<float> cstate_dec(HIST * HC * D, 0.0f);
  size_t cpos_pre = 0, cpos_dec = 0;

  engram_apply(res_prefill.data(), emb.data(), w_key.data(), w_val.data(),
               ones_norm.data(), ones_norm.data(), ones_norm.data(), w_conv.data(),
               cstate_pre.data(), cpos_pre, scratch.data(), T, HC, D, PLE_DIM, K, DIL, 1e-6f);

  for (size_t t = 0; t < T; ++t) {
    engram_apply(res_decode.data() + t * HC * D, emb.data() + t * PLE_DIM,
                 w_key.data(), w_val.data(), ones_norm.data(), ones_norm.data(),
                 ones_norm.data(), w_conv.data(), cstate_dec.data(), cpos_dec,
                 scratch.data(), 1, HC, D, PLE_DIM, K, DIL, 1e-6f);
  }

  for (size_t i = 0; i < res_prefill.size(); ++i) {
    ASSERT_NEAR(res_prefill[i], res_decode[i], 1e-6f);
  }
  ASSERT_EQ(cpos_pre, cpos_dec);
}

ARCJET_TEST(engram_dilation_3_impulse_response_and_tap_order_and_zero_sgn) {
  // Impulse at t=0 only (emb[0]=1, emb[t>0]=0) with hidden=0:
  //   At t=0, query_n=0 -> s_val=0.0 -> sgn(0)=0.0 -> gate=sigmoid(0)=0.5 -> gated[0]=0.5.
  //   normed[0] = rms_norm([0.5,0.5,0.5,0.5]) = [1,1,1,1] (to ~1e-6).
  //   With kernel=4, dilation=3, GGUF/PyTorch [oldest..newest] w_conv=[1, 2, 3, 4]:
  //   - t=0: wc[3]*1 = 4 -> res = 0.5 + silu(4)
  //   - t=3: wc[2]*1 = 3 -> res = silu(3)
  //   - t=6: wc[1]*1 = 2 -> res = silu(2)
  //   - t=9: wc[0]*1 = 1 -> res = silu(1)
  //   - all other t: 0.0
  constexpr size_t T = 12;
  constexpr size_t HC = 1;
  constexpr size_t D = 4;
  constexpr size_t PLE_DIM = 4;
  constexpr size_t K = 4;
  constexpr size_t DIL = 3;
  constexpr size_t HIST = (K - 1) * DIL;

  std::vector<float> res(T * HC * D, 0.0f);
  std::vector<float> emb(T * PLE_DIM, 0.0f);
  for (size_t i = 0; i < PLE_DIM; ++i) emb[i] = 1.0f;  // impulse at t=0 only
  std::vector<float> w_key(HC * D * PLE_DIM, 0.25f);
  std::vector<float> w_val(D * PLE_DIM, 0.25f);       // value[0] = 1.0
  std::vector<float> ones_norm(HC * D, 1.0f);
  std::vector<float> w_conv(HC * D * K, 0.0f);
  for (size_t c = 0; c < HC * D; ++c) {
    w_conv[c * K + 0] = 1.0f;  // oldest tap (t - 9)
    w_conv[c * K + 1] = 2.0f;  // t - 6
    w_conv[c * K + 2] = 3.0f;  // t - 3
    w_conv[c * K + 3] = 4.0f;  // newest/current tap (t)
  }
  std::vector<float> cstate(HIST * HC * D, 0.0f);
  size_t cpos = 0;
  std::vector<float> scratch(engram_apply_scratch_floats(HC, D), 0.0f);

  engram_apply(res.data(), emb.data(), w_key.data(), w_val.data(),
               ones_norm.data(), ones_norm.data(), ones_norm.data(), w_conv.data(),
               cstate.data(), cpos, scratch.data(), T, HC, D, PLE_DIM, K, DIL, 1e-6f);

  ASSERT_NEAR(res[0 * D], 0.5f + silu_f32(4.0f), 1e-4f);
  ASSERT_NEAR(res[3 * D], silu_f32(3.0f), 1e-4f);
  ASSERT_NEAR(res[6 * D], silu_f32(2.0f), 1e-4f);
  ASSERT_NEAR(res[9 * D], silu_f32(1.0f), 1e-4f);
  for (size_t t = 0; t < T; ++t) {
    if (t != 0 && t != 3 && t != 6 && t != 9) {
      ASSERT_NEAR(res[t * D], 0.0f, 1e-6f);
    }
  }
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
