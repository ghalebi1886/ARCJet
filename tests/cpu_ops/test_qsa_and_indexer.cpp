#include "arcjet/cpu_ops.h"
#include "test_harness.h"

#include <cmath>
#include <vector>

using namespace arcjet;
using namespace arcjet::cpu;

ARCJET_TEST(partial_interleaved_mrope_preserves_tail_dims) {
  constexpr size_t HEAD_DIM = 256;
  constexpr size_t ROT_DIM = 64;
  std::vector<float> x(HEAD_DIM);
  for (size_t i = 0; i < HEAD_DIM; ++i) x[i] = static_cast<float>(i + 1) * 0.1f;
  std::vector<float> orig = x;

  apply_partial_mrope_interleaved(x.data(), 1, HEAD_DIM, ROT_DIM, 7, 7, 7,
                                  Qwen4Config::qsa_rope_theta,
                                  Qwen4Config::qsa_mrope_section);

  // NeoX half-split pairing: pair 0 is (dims 0, 32), theta_0 = 1.0, angle = 7.0
  const float c0 = std::cos(7.0f);
  const float s0 = std::sin(7.0f);
  ASSERT_NEAR(x[0], orig[0] * c0 - orig[32] * s0, 1e-5f);
  ASSERT_NEAR(x[32], orig[0] * s0 + orig[32] * c0, 1e-5f);

  // Pair 1 is (dims 1, 33), theta_1 = 1e7^(-2/64)
  const double a1 = 7.0 * std::pow(static_cast<double>(Qwen4Config::qsa_rope_theta), -2.0 / 64.0);
  const float c1 = static_cast<float>(std::cos(a1));
  const float s1 = static_cast<float>(std::sin(a1));
  ASSERT_NEAR(x[1], orig[1] * c1 - orig[33] * s1, 1e-5f);
  ASSERT_NEAR(x[33], orig[1] * s1 + orig[33] * c1, 1e-5f);

  // Dims 64..255 must be strictly untouched
  for (size_t i = ROT_DIM; i < HEAD_DIM; ++i) {
    ASSERT_NEAR(x[i], orig[i], 0.0f);
  }
}

ARCJET_TEST(qsa_indexer_full_selection_under_budget_and_top512_over_budget) {
  constexpr size_t NH = 4;
  constexpr size_t HD = 16;  // scaled head dim for fast test
  constexpr size_t KPOOL = 4;
  constexpr size_t BUDGET = 2048;

  // Case 1: seq_len = 2000 <= 2048 -> 100% of visible causal keys selected
  {
    constexpr size_t SEQ = 2000;
    constexpr size_t NPOOL = SEQ / KPOOL;  // 500 <= 512
    std::vector<float> q_idx(NH * HD, 0.5f);
    std::vector<float> k_pool(NPOOL * HD, 0.25f);
    std::vector<float> scores(NPOOL, 0.0f);
    std::vector<uint32_t> idxs(NPOOL, 0);
    std::vector<uint8_t> mask(SEQ, 0);

    const size_t n_sel = qsa_indexer_select(
        q_idx.data(), k_pool.data(), NH, HD, SEQ, SEQ - 1, KPOOL, BUDGET,
        scores.data(), idxs.data(), mask.data());
    ASSERT_EQ(n_sel, SEQ);
    for (size_t p = 0; p < SEQ; ++p) ASSERT_EQ(mask[p], uint8_t{1});
  }

  // Case 2: seq_len = 2500 -> n_pool = 625 (> 512), tail = 0 (2500 % 4 == 0).
  // Also test seq_len = 2503 -> n_pool = 625, tail = 3 -> selects 512*4 + 3 = 2051 keys!
  {
    constexpr size_t SEQ = 2503;
    constexpr size_t NPOOL = SEQ / KPOOL;  // 625
    std::vector<float> q_idx(NH * HD, 0.0f);
    for (size_t h = 0; h < NH; ++h) q_idx[h * HD + 0] = 1.0f;

    std::vector<float> k_pool(NPOOL * HD, 0.0f);
    // Give blocks 100..611 (512 blocks) high positive score, blocks 0..99 & 612..624 low/negative score
    for (size_t b = 0; b < NPOOL; ++b) {
      k_pool[b * HD + 0] = (b >= 100 && b < 612) ? 2.0f : -1.0f;
    }

    std::vector<float> scores(NPOOL, 0.0f);
    std::vector<uint32_t> idxs(NPOOL, 0);
    std::vector<uint8_t> mask(SEQ, 0);

    const size_t n_sel = qsa_indexer_select(
        q_idx.data(), k_pool.data(), NH, HD, SEQ, SEQ - 1, KPOOL, BUDGET,
        scores.data(), idxs.data(), mask.data());
    ASSERT_EQ(n_sel, size_t{512 * 4 + 3});
    // High-scoring block 100 must be selected, low-scoring block 0 must be unselected
    ASSERT_EQ(mask[100 * 4], uint8_t{1});
    ASSERT_EQ(mask[0], uint8_t{0});
    // All 3 tail tokens [2500, 2501, 2502] must be selected
    ASSERT_EQ(mask[2500], uint8_t{1});
    ASSERT_EQ(mask[2501], uint8_t{1});
    ASSERT_EQ(mask[2502], uint8_t{1});
  }
}

ARCJET_TEST(qsa_sigmoid_output_gate_and_prefill_vs_decode) {
  constexpr size_t T = 8;
  constexpr size_t D = 16;
  constexpr size_t NQ = 4;
  constexpr size_t NKV = 2;
  constexpr size_t HD = 8;
  constexpr size_t ROT = 4;
  constexpr size_t IDX_NH = 2;
  constexpr size_t IDX_HD = 8;
  constexpr size_t KPOOL = 4;

  std::vector<float> wq(NQ * HD * 2 * D);
  std::vector<float> wk(NKV * HD * D);
  std::vector<float> wv(NKV * HD * D);
  std::vector<float> wo(D * NQ * HD);
  std::vector<float> qn(HD, 1.0f), kn(HD, 1.0f);
  std::vector<float> iqp(IDX_NH * IDX_HD * D);
  std::vector<float> ikp(IDX_HD * D);
  std::vector<float> iqn(IDX_HD, 1.0f), ikn(IDX_HD, 1.0f);

  for (size_t i = 0; i < wq.size(); ++i) wq[i] = 0.08f * std::sin(0.11f * static_cast<float>(i + 1));
  for (size_t i = 0; i < wk.size(); ++i) wk[i] = 0.08f * std::cos(0.13f * static_cast<float>(i + 1));
  for (size_t i = 0; i < wv.size(); ++i) wv[i] = 0.08f * std::sin(0.17f * static_cast<float>(i + 1));
  for (size_t i = 0; i < wo.size(); ++i) wo[i] = 0.08f * std::cos(0.19f * static_cast<float>(i + 1));
  for (size_t i = 0; i < iqp.size(); ++i) iqp[i] = 0.07f * std::sin(0.23f * static_cast<float>(i + 1));
  for (size_t i = 0; i < ikp.size(); ++i) ikp[i] = 0.07f * std::cos(0.29f * static_cast<float>(i + 1));

  QsaWeights w{wq.data(), wk.data(), wv.data(), wo.data(), qn.data(), kn.data(),
               iqp.data(), ikp.data(), iqn.data(), ikn.data()};

  std::vector<float> x(T * D);
  for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(0.31f * static_cast<float>(i + 1));

  const std::array<uint32_t, 3> msec = {1, 1, 0};

  // Prefill T=8
  std::vector<float> kc1(T * NKV * HD, 0.0f), vc1(T * NKV * HD, 0.0f);
  std::vector<float> ikr1(T * IDX_HD, 0.0f), ikp1((T / KPOOL) * IDX_HD, 0.0f);
  QsaCache c1{kc1.data(), vc1.data(), ikr1.data(), ikp1.data(), 0};
  std::vector<float> y_pre(T * D, 0.0f);
  std::vector<float> fscr(qsa_forward_scratch_floats(T, T, NQ, NKV, HD, IDX_NH, IDX_HD, KPOOL));
  std::vector<uint32_t> iscr(T / KPOOL + 1);
  std::vector<uint8_t> mscr(T);

  qsa_forward(x.data(), w, c1, y_pre.data(), fscr.data(), iscr.data(), mscr.data(),
              T, D, NQ, NKV, HD, ROT, Qwen4Config::qsa_rope_theta, msec,
              IDX_NH, IDX_HD, KPOOL, 2048, 1e-6f);

  // Step-by-step decode T=1 x 8
  std::vector<float> kc2(T * NKV * HD, 0.0f), vc2(T * NKV * HD, 0.0f);
  std::vector<float> ikr2(T * IDX_HD, 0.0f), ikp2((T / KPOOL) * IDX_HD, 0.0f);
  QsaCache c2{kc2.data(), vc2.data(), ikr2.data(), ikp2.data(), 0};
  std::vector<float> y_dec(T * D, 0.0f);

  for (size_t t = 0; t < T; ++t) {
    qsa_forward(x.data() + t * D, w, c2, y_dec.data() + t * D, fscr.data(),
                iscr.data(), mscr.data(), 1, D, NQ, NKV, HD, ROT,
                Qwen4Config::qsa_rope_theta, msec, IDX_NH, IDX_HD, KPOOL, 2048, 1e-6f);
  }

  float max_mag = 0.0f;
  for (size_t i = 0; i < y_pre.size(); ++i) {
    max_mag = std::fmax(max_mag, std::fabs(y_pre[i]));
    ASSERT_NEAR(y_pre[i], y_dec[i], 1e-5f);
  }
  ASSERT_TRUE(max_mag > 1e-3f);
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
