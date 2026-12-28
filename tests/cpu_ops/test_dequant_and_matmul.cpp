#include "arcjet/cpu_ops.h"
#include "test_harness.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using namespace arcjet;
using namespace arcjet::cpu;

namespace {

void write_u16(uint8_t* p, uint16_t v) {
  p[0] = static_cast<uint8_t>(v & 0xFFu);
  p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

void write_u32(uint8_t* p, uint32_t v) {
  p[0] = static_cast<uint8_t>(v & 0xFFu);
  p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
  p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
  p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

}  // namespace

ARCJET_TEST(fp16_roundtrip_and_specials) {
  ASSERT_NEAR(fp16_to_fp32(0x0000), 0.0f, 0.0f);
  ASSERT_NEAR(fp16_to_fp32(0x3C00), 1.0f, 0.0f);
  ASSERT_NEAR(fp16_to_fp32(0xBC00), -1.0f, 0.0f);
  ASSERT_NEAR(fp16_to_fp32(0x4000), 2.0f, 0.0f);
  ASSERT_NEAR(fp16_to_fp32(0x3800), 0.5f, 0.0f);
  // Smallest positive normal: 2^-14 = 6.103515625e-5
  ASSERT_NEAR(fp16_to_fp32(0x0400), 6.103515625e-5f, 1e-10f);
  // Smallest positive subnormal: 2^-24
  ASSERT_NEAR(fp16_to_fp32(0x0001), 5.960464477539063e-8f, 1e-12f);
  // Inf and NaN
  ASSERT_TRUE(std::isinf(fp16_to_fp32(0x7C00)) && fp16_to_fp32(0x7C00) > 0);
  ASSERT_TRUE(std::isinf(fp16_to_fp32(0xFC00)) && fp16_to_fp32(0xFC00) < 0);
  ASSERT_TRUE(std::isnan(fp16_to_fp32(0x7E00)));

  ASSERT_EQ(fp32_to_fp16(1.0f), uint16_t{0x3C00});
  ASSERT_EQ(fp32_to_fp16(-2.0f), uint16_t{0xC000});
  ASSERT_EQ(fp32_to_fp16(0.5f), uint16_t{0x3800});
}

ARCJET_TEST(dequant_q8_0_and_engram_row) {
  uint8_t block[34] = {};
  write_u16(block, fp32_to_fp16(0.25f));
  for (int i = 0; i < 32; ++i) {
    block[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(i - 16));
  }
  float out[32] = {};
  dequant_row_q8_0(block, out, 32);
  for (int i = 0; i < 32; ++i) {
    ASSERT_NEAR(out[i], 0.25f * static_cast<float>(i - 16), 1e-6f);
  }
  ASSERT_EQ(quant_row_bytes(ArcjetDType::Q8_0, 128), size_t{136});
}

ARCJET_TEST(dequant_iq4_nl_and_w4_row128) {
  uint8_t block[18] = {};
  write_u16(block, fp32_to_fp16(0.5f));
  for (int j = 0; j < 16; ++j) {
    uint8_t lo = static_cast<uint8_t>(j);
    uint8_t hi = static_cast<uint8_t>(15 - j);
    block[2 + j] = static_cast<uint8_t>(lo | (hi << 4));
  }
  float out[32] = {};
  dequant_row_iq4_nl(block, out, 32);
  for (int j = 0; j < 16; ++j) {
    ASSERT_NEAR(out[j], 0.5f * kValuesIQ4NL[j], 1e-6f);
    ASSERT_NEAR(out[j + 16], 0.5f * kValuesIQ4NL[15 - j], 1e-6f);
  }
  ASSERT_EQ(quant_row_bytes(ArcjetDType::IQ4_NL, 128), size_t{72});

  // W4_ROW128: 4 blocks * (2B fp16 scale + 16B nibbles) = 72B
  ASSERT_EQ(quant_row_bytes(ArcjetDType::W4_ROW128, 128), size_t{72});
  uint8_t w4row[72] = {};
  for (int b = 0; b < 4; ++b) {
    uint8_t* bp = w4row + b * 18;
    write_u16(bp, fp32_to_fp16(0.25f * (b + 1)));
    for (int j = 0; j < 16; ++j) {
      uint8_t lo = static_cast<uint8_t>((j + b) & 0xF);
      uint8_t hi = static_cast<uint8_t>((15 - j) & 0xF);
      bp[2 + j] = static_cast<uint8_t>(lo | (hi << 4));
    }
  }
  float w4out[128] = {};
  ASSERT_TRUE(dequant_engram_row(ArcjetDType::W4_ROW128, w4row, w4out, 128));
  for (int b = 0; b < 4; ++b) {
    float s = 0.25f * (b + 1);
    for (int j = 0; j < 16; ++j) {
      int lo = (j + b) & 0xF;
      int hi = (15 - j) & 0xF;
      ASSERT_NEAR(w4out[b * 32 + j], s * static_cast<float>(lo - 8), 1e-6f);
      ASSERT_NEAR(w4out[b * 32 + j + 16], s * static_cast<float>(hi - 8), 1e-6f);
    }
  }
}

ARCJET_TEST(dequant_q5_1) {
  uint8_t block[24] = {};
  write_u16(block, fp32_to_fp16(0.5f));     // d
  write_u16(block + 2, fp32_to_fp16(-3.0f)); // m
  uint32_t qh = 0xA5A55A5Au;
  write_u32(block + 4, qh);
  for (int j = 0; j < 16; ++j) {
    block[8 + j] = static_cast<uint8_t>((j & 0xF) | (((15 - j) & 0xF) << 4));
  }
  float out[32] = {};
  dequant_row_q5_1(block, out, 32);
  for (int j = 0; j < 16; ++j) {
    int x0 = j + (((qh >> j) & 1u) ? 16 : 0);
    int x1 = (15 - j) + (((qh >> (j + 16)) & 1u) ? 16 : 0);
    ASSERT_NEAR(out[j], 0.5f * x0 - 3.0f, 1e-5f);
    ASSERT_NEAR(out[j + 16], 0.5f * x1 - 3.0f, 1e-5f);
  }
  ASSERT_EQ(quant_row_bytes(ArcjetDType::Q5_1, 128), size_t{96});
}

ARCJET_TEST(dequant_iq4_xs_and_xe_equivalence) {
  constexpr size_t N = 8;
  constexpr size_t K = 256;
  std::vector<uint8_t> gguf(N * 136, 0);
  for (size_t n = 0; n < N; ++n) {
    uint8_t* blk = gguf.data() + n * 136;
    write_u16(blk, fp32_to_fp16(0.125f * static_cast<float>(n + 1)));
    uint16_t sh = static_cast<uint16_t>(0x1B4Eu ^ (n * 0x1111u));
    write_u16(blk + 2, sh);
    for (int i = 0; i < 4; ++i) blk[4 + i] = static_cast<uint8_t>(0x35u + i * 7 + n);
    for (int i = 0; i < 128; ++i) blk[8 + i] = static_cast<uint8_t>((i * 13 + n * 5) & 0xFFu);
  }

  std::vector<float> ref(N * K);
  for (size_t n = 0; n < N; ++n) {
    dequant_row_iq4_xs(gguf.data() + n * 136, ref.data() + n * K, K);
  }

  // Spot-check row 0, sub-block 0, elem 0
  const uint8_t* b0 = gguf.data();
  int ls0 = (b0[4] & 0xF) | ((b0[2] & 0x3) << 4);
  float dl0 = 0.125f * static_cast<float>(ls0 - 32);
  ASSERT_NEAR(ref[0], dl0 * kValuesIQ4NL[b0[8] & 0xF], 1e-6f);

  std::vector<uint8_t> xe(iq4_xs_xe_bytes(N, K));
  ASSERT_TRUE(!xe.empty());
  pack_iq4_xs_xe_from_gguf(gguf.data(), xe.data(), N, K);
  std::vector<float> got(N * K);
  dequant_iq4_xs_xe(xe.data(), got.data(), N, K);
  for (size_t i = 0; i < N * K; ++i) {
    ASSERT_NEAR(got[i], ref[i], 0.0f);
  }
}

ARCJET_TEST(dequant_q4_k_q5_k_q6_k_and_xe_equivalence) {
  constexpr size_t N = 8;
  constexpr size_t K = 256;

  // Q4_K (144B/block)
  {
    std::vector<uint8_t> gguf(N * 144, 0);
    for (size_t n = 0; n < N; ++n) {
      uint8_t* b = gguf.data() + n * 144;
      write_u16(b, fp32_to_fp16(0.25f));
      write_u16(b + 2, fp32_to_fp16(0.125f));
      for (int i = 0; i < 12; ++i) b[4 + i] = static_cast<uint8_t>((i * 19 + n * 11 + 3) & 0xFFu);
      for (int i = 0; i < 128; ++i) b[16 + i] = static_cast<uint8_t>((i * 7 + n * 3) & 0xFFu);
    }
    std::vector<float> ref(N * K);
    for (size_t n = 0; n < N; ++n) dequant_row_q4_k(gguf.data() + n * 144, ref.data() + n * K, K);

    // Spot check sub-block 0, elem 0: sc = scales[0]&63, m = scales[4]&63
    const uint8_t* b0 = gguf.data();
    float expected0 = 0.25f * (b0[4] & 63) * (b0[16] & 0xF) - 0.125f * (b0[8] & 63);
    ASSERT_NEAR(ref[0], expected0, 1e-6f);

    std::vector<uint8_t> xe(q4_k_xe_bytes(N, K));
    pack_q4_k_xe_from_gguf(gguf.data(), xe.data(), N, K);
    std::vector<float> got(N * K);
    dequant_q4_k_xe(xe.data(), got.data(), N, K);
    for (size_t i = 0; i < N * K; ++i) ASSERT_NEAR(got[i], ref[i], 0.0f);
  }

  // Q5_K (176B/block)
  {
    std::vector<uint8_t> gguf(N * 176, 0);
    for (size_t n = 0; n < N; ++n) {
      uint8_t* b = gguf.data() + n * 176;
      write_u16(b, fp32_to_fp16(0.25f));
      write_u16(b + 2, fp32_to_fp16(0.125f));
      for (int i = 0; i < 12; ++i) b[4 + i] = static_cast<uint8_t>((i * 23 + n * 5 + 1) & 0xFFu);
      for (int i = 0; i < 32; ++i) b[16 + i] = static_cast<uint8_t>((i * 17 + n * 9) & 0xFFu);
      for (int i = 0; i < 128; ++i) b[48 + i] = static_cast<uint8_t>((i * 11 + n * 7) & 0xFFu);
    }
    std::vector<float> ref(N * K);
    for (size_t n = 0; n < N; ++n) dequant_row_q5_k(gguf.data() + n * 176, ref.data() + n * K, K);

    std::vector<uint8_t> xe(q5_k_xe_bytes(N, K));
    pack_q5_k_xe_from_gguf(gguf.data(), xe.data(), N, K);
    std::vector<float> got(N * K);
    dequant_q5_k_xe(xe.data(), got.data(), N, K);
    for (size_t i = 0; i < N * K; ++i) ASSERT_NEAR(got[i], ref[i], 0.0f);
  }

  // Q6_K (210B/block)
  {
    std::vector<uint8_t> gguf(N * 210, 0);
    for (size_t n = 0; n < N; ++n) {
      uint8_t* b = gguf.data() + n * 210;
      for (int i = 0; i < 128; ++i) b[i] = static_cast<uint8_t>((i * 5 + n * 13) & 0xFFu);
      for (int i = 0; i < 64; ++i) b[128 + i] = static_cast<uint8_t>((i * 9 + n * 3) & 0xFFu);
      for (int i = 0; i < 16; ++i) b[192 + i] = static_cast<uint8_t>(static_cast<int8_t>(i - 8 + static_cast<int>(n)));
      write_u16(b + 208, fp32_to_fp16(0.0625f));
    }
    std::vector<float> ref(N * K);
    for (size_t n = 0; n < N; ++n) dequant_row_q6_k(gguf.data() + n * 210, ref.data() + n * K, K);

    std::vector<uint8_t> xe(q6_k_xe_bytes(N, K));
    pack_q6_k_xe_from_gguf(gguf.data(), xe.data(), N, K);
    std::vector<float> got(N * K);
    dequant_q6_k_xe(xe.data(), got.data(), N, K);
    for (size_t i = 0; i < N * K; ++i) ASSERT_NEAR(got[i], ref[i], 0.0f);
  }
}

ARCJET_TEST(dequant_fp16_xe_w8_xe_w4_xe_and_gemv) {
  constexpr size_t N = 16;
  constexpr size_t K = 64;

  // FP16_XE
  std::vector<float> mat(N * K);
  for (size_t i = 0; i < N * K; ++i) {
    mat[i] = static_cast<float>((static_cast<int>(i % 19) - 9)) * 0.25f;
  }
  std::vector<uint8_t> fp16xe(fp16_xe_bytes(N, K));
  pack_fp16_xe(mat.data(), fp16xe.data(), N, K);
  std::vector<float> fp16out(N * K);
  dequant_fp16_xe(fp16xe.data(), fp16out.data(), N, K);
  for (size_t i = 0; i < N * K; ++i) ASSERT_NEAR(fp16out[i], mat[i], 1e-3f);

  // W8_XE (group=32)
  std::vector<int8_t> q8(N * K);
  std::vector<uint16_t> s8(N * (K / 32));
  for (size_t i = 0; i < N * K; ++i) q8[i] = static_cast<int8_t>((i % 25) - 12);
  for (size_t i = 0; i < s8.size(); ++i) s8[i] = fp32_to_fp16(0.125f * static_cast<float>((i % 4) + 1));
  std::vector<uint8_t> w8xe(w8_xe_bytes(N, K, 32));
  pack_w8_xe(q8.data(), s8.data(), w8xe.data(), N, K, 32);
  std::vector<float> w8out(N * K);
  dequant_w8_xe(w8xe.data(), w8out.data(), N, K, 32);
  for (size_t n = 0; n < N; ++n) {
    for (size_t k = 0; k < K; ++k) {
      float expected = static_cast<float>(q8[n * K + k]) * fp16_to_fp32(s8[n * (K / 32) + k / 32]);
      ASSERT_NEAR(w8out[n * K + k], expected, 1e-6f);
    }
  }

  // W4_XE (group=32, no zero point)
  std::vector<uint8_t> q4(N * K);
  for (size_t i = 0; i < N * K; ++i) q4[i] = static_cast<uint8_t>(i & 0xFu);
  std::vector<uint8_t> w4xe(w4_xe_bytes(N, K, 32, false));
  pack_w4_xe(q4.data(), s8.data(), nullptr, w4xe.data(), N, K, 32);
  std::vector<float> w4out(N * K);
  dequant_w4_xe(w4xe.data(), w4out.data(), N, K, 32, false);
  for (size_t n = 0; n < N; ++n) {
    for (size_t k = 0; k < K; ++k) {
      float expected = static_cast<float>(static_cast<int>(q4[n * K + k]) - 8) *
                       fp16_to_fp32(s8[n * (K / 32) + k / 32]);
      ASSERT_NEAR(w4out[n * K + k], expected, 1e-6f);
    }
  }

  // GEMV & GEMM vs quantized GEMV
  std::vector<float> x(K);
  for (size_t k = 0; k < K; ++k) x[k] = 0.1f * static_cast<float>(k + 1);
  std::vector<float> y_f32(N), y_q(N), scratch(N * K);
  gemv_f32_nt(x.data(), w8out.data(), y_f32.data(), N, K);
  ASSERT_TRUE(gemv_quant_nt(ArcjetDType::W8_XE, x.data(), w8xe.data(), y_q.data(), N, K, scratch.data(), 32, false));
  for (size_t n = 0; n < N; ++n) ASSERT_NEAR(y_q[n], y_f32[n], 1e-5f);

  // Invalid / zero dimension and group_size validation in dequant_matrix
  ASSERT_TRUE(!dequant_matrix(ArcjetDType::FP16_XE, fp16xe.data(), fp16out.data(), 0, 16));
  ASSERT_TRUE(!dequant_matrix(ArcjetDType::FP16_XE, fp16xe.data(), fp16out.data(), 8, 0));
  ASSERT_TRUE(!dequant_matrix(ArcjetDType::FP16_XE, nullptr, fp16out.data(), 8, 16));
  ASSERT_TRUE(!dequant_matrix(ArcjetDType::FP16_XE, fp16xe.data(), nullptr, 8, 16));
  ASSERT_TRUE(!dequant_matrix(ArcjetDType::W8_XE, w8xe.data(), w8out.data(), 8, 64, 0));
  ASSERT_TRUE(!dequant_matrix(ArcjetDType::W8_XE, w8xe.data(), w8out.data(), 8, 64, 16));
  ASSERT_TRUE(!dequant_matrix(ArcjetDType::W4_XE, w4xe.data(), w4out.data(), 8, 64, 16));
  ASSERT_TRUE(!dequant_matrix(ArcjetDType::IQ4_NL, w8xe.data(), w8out.data(), 8, 64));
}

namespace {

// Requantize a W8_XE matrix to W4_XE through the chunkable row-block API, optionally in two
// chunks split at `split_nb`, and return the W4_XE bytes.
std::vector<uint8_t> requant_w8_to_w4_chunked(const std::vector<uint8_t>& w8, size_t N, size_t K,
                                              size_t gs8, size_t gs4, bool asym, size_t split_nb) {
  const XeRowBlockPlanes p8 = w8_xe_row_block_planes(N, K, gs8);
  const XeRowBlockPlanes p4 = w4_xe_row_block_planes(N, K, gs4, asym);
  std::vector<uint8_t> w4(w4_xe_bytes(N, K, gs4, asym), 0xAAu);
  const size_t nb_cnt = (N + 7) / 8;
  const size_t cuts[3] = {0, std::min(split_nb, nb_cnt), nb_cnt};
  for (int c = 0; c < 2; ++c) {
    const size_t nb0 = cuts[c];
    const size_t nbn = cuts[c + 1] - nb0;
    if (nbn == 0) continue;
    uint8_t* w4_p3 = asym ? (w4.data() + p4.p3_offset + nb0 * p4.p2_per_nb) : nullptr;
    requant_w8_xe_rows_to_w4_xe(w8.data() + nb0 * p8.p1_per_nb,
                                w8.data() + p8.p2_offset + nb0 * p8.p2_per_nb, gs8,
                                w4.data() + nb0 * p4.p1_per_nb,
                                w4.data() + p4.p2_offset + nb0 * p4.p2_per_nb, w4_p3, gs4, nbn, K);
  }
  return w4;
}

}  // namespace

// Ticket 13: load-time W8_XE -> W4_XE shadow requantization for the MTP draft-only lm_head.
ARCJET_TEST(requant_w8_xe_to_w4_xe_shadow_rows) {
  constexpr size_t N = 260;  // 33 row-blocks, last one partially padded
  std::mt19937 rng(1313u);
  std::uniform_int_distribution<int> qd(-127, 127);
  std::uniform_real_distribution<float> sd(0.001f, 0.02f);

  for (size_t K : {static_cast<size_t>(256), static_cast<size_t>(96)}) {
    const size_t num_kg8 = K / 32;
    std::vector<int8_t> q8(N * K);
    std::vector<uint16_t> s8(N * num_kg8);
    for (auto& q : q8) q = static_cast<int8_t>(qd(rng));
    for (auto& s : s8) s = fp32_to_fp16(sd(rng));
    std::vector<uint8_t> w8(w8_xe_bytes(N, K, 32));
    pack_w8_xe(q8.data(), s8.data(), w8.data(), N, K, 32);
    std::vector<float> ref(N * K);
    dequant_w8_xe(w8.data(), ref.data(), N, K, 32);

    struct Variant {
      size_t gs4;
      bool asym;
    };
    for (const Variant v : {Variant{32, false}, Variant{64, true}, Variant{128, false}}) {
      const auto whole = requant_w8_to_w4_chunked(w8, N, K, 32, v.gs4, v.asym, 33);
      const auto chunked = requant_w8_to_w4_chunked(w8, N, K, 32, v.gs4, v.asym, 10);
      ASSERT_EQ(whole.size(), w4_xe_bytes(N, K, v.gs4, v.asym));
      ASSERT_TRUE(whole == chunked);  // row-block chunking is byte-identical

      std::vector<float> got(N * K);
      dequant_w4_xe(whole.data(), got.data(), N, K, v.gs4, v.asym);
      double err2 = 0.0, ref2 = 0.0;
      for (size_t n = 0; n < N; ++n) {
        for (size_t g0 = 0; g0 < K; g0 += v.gs4) {
          const size_t g1 = std::min(K, g0 + v.gs4);
          float mn = ref[n * K + g0], mx = mn, amax = 0.0f;
          for (size_t k = g0; k < g1; ++k) {
            mn = std::min(mn, ref[n * K + k]);
            mx = std::max(mx, ref[n * K + k]);
            amax = std::max(amax, std::fabs(ref[n * K + k]));
          }
          // One 4-bit step of this group (+ fp16 scale/zero-point rounding slack).
          const float step = v.asym ? (mx - mn) / 15.0f : amax / 8.0f;
          const float tol = (v.asym ? 0.5f : 1.0f) * step * 1.01f + 2e-3f * amax + 1e-7f;
          for (size_t k = g0; k < g1; ++k) {
            const float e = std::fabs(got[n * K + k] - ref[n * K + k]);
            ASSERT_TRUE(e <= tol);
            err2 += static_cast<double>(e) * e;
            ref2 += static_cast<double>(ref[n * K + k]) * ref[n * K + k];
          }
        }
      }
      // Whole-matrix relative RMS error of a 4-bit requant stays well under 15%.
      ASSERT_TRUE(std::sqrt(err2 / ref2) < 0.15);
    }
  }

  // Invalid arguments are rejected without touching memory (nullptr planes / bad groups).
  uint8_t dummy = 0x5Au;
  requant_w8_xe_rows_to_w4_xe(nullptr, nullptr, 32, &dummy, &dummy, nullptr, 32, 1, 32);
  requant_w8_xe_rows_to_w4_xe(&dummy, &dummy, 32, &dummy, &dummy, nullptr, 48, 1, 32);
  ASSERT_EQ(dummy, 0x5Au);
}

// Ticket 13: gather selected rows of a W8_XE head into a compact W8_XE draft-vocabulary head.
ARCJET_TEST(gather_w8_xe_rows_subset_head) {
  constexpr size_t N = 300;
  constexpr size_t K = 128;
  std::mt19937 rng(77u);
  std::uniform_int_distribution<int> qd(-127, 127);
  std::vector<int8_t> q8(N * K);
  std::vector<uint16_t> s8(N * (K / 32));
  for (auto& q : q8) q = static_cast<int8_t>(qd(rng));
  for (size_t i = 0; i < s8.size(); ++i) s8[i] = fp32_to_fp16(0.001f * static_cast<float>(i % 97 + 1));
  std::vector<uint8_t> w8(w8_xe_bytes(N, K, 32));
  pack_w8_xe(q8.data(), s8.data(), w8.data(), N, K, 32);
  std::vector<float> full(N * K);
  dequant_w8_xe(w8.data(), full.data(), N, K, 32);

  const std::vector<uint32_t> ids = {0, 3, 7, 8, 9, 64, 65, 130, 199, 200, 257, 298, 299};
  const size_t M = ids.size();
  const XeRowBlockPlanes ps = w8_xe_row_block_planes(N, K, 32);
  const XeRowBlockPlanes pd = w8_xe_row_block_planes(M, K, 32);
  std::vector<uint8_t> sub(w8_xe_bytes(M, K, 32), 0);
  // Two source chunks (row-blocks [0,20) and [20,38)) to prove chunked gathering.
  const size_t nb_split = 20;
  size_t i0 = 0;
  for (int c = 0; c < 2; ++c) {
    const size_t nb0 = c == 0 ? 0 : nb_split;
    const size_t nb1 = c == 0 ? nb_split : (N + 7) / 8;
    size_t i1 = i0;
    while (i1 < M && ids[i1] < nb1 * 8) ++i1;
    gather_w8_xe_rows(w8.data() + nb0 * ps.p1_per_nb, w8.data() + ps.p2_offset + nb0 * ps.p2_per_nb,
                      nb0, ids.data() + i0, i1 - i0, i0, sub.data(), sub.data() + pd.p2_offset, K,
                      32);
    i0 = i1;
  }
  ASSERT_EQ(i0, M);
  std::vector<float> got(M * K);
  dequant_w8_xe(sub.data(), got.data(), M, K, 32);
  for (size_t r = 0; r < M; ++r) {
    for (size_t k = 0; k < K; ++k) ASSERT_EQ(got[r * K + k], full[ids[r] * K + k]);
  }
}

ARCJET_TEST(canonical_sg8_coalesced_u32_layouts) {
  // Verify exact canonical SG=8 coalesced u32 plane order & bit offsets
  // matching src/pack/repack_xe.cpp bit-for-bit.
  constexpr size_t N = 8;
  constexpr size_t K = 256;

  auto read_u32 = [](const uint8_t* p) -> uint32_t {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
  };
  auto read_u16 = [](const uint8_t* p) -> uint16_t {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
  };

  // 1. W4_XE: Plane 1 [N/8, K/32, 4(u), 8(lane)] u32 nibbles + Plane 2 SOA fp16 scales
  {
    std::vector<uint8_t> q4(N * K, 0);
    std::vector<uint16_t> s4(N * (K / 32), fp32_to_fp16(0.5f));
    // Put nibble 0xA at (n=3, k=13) -> kb=0, rem=13 -> u=1, nib=5, lane=3
    q4[3 * K + 13] = 0xAu;
    // Put nibble 0x7 at (n=5, k=40) -> kb=1, rem=8 -> u=1, nib=0, lane=5
    q4[5 * K + 40] = 0x7u;
    std::vector<uint8_t> xe(w4_xe_bytes(N, K, 32, false));
    ASSERT_EQ(xe.size(), size_t{(N * K) / 2 + N * (K / 32) * 2});
    pack_w4_xe(q4.data(), s4.data(), nullptr, xe.data(), N, K, 32);

    const size_t k_blocks_32 = K / 32;
    const size_t widx0 = (0 * k_blocks_32 + 0) * 32 + 1 * 8 + 3;
    const size_t widx1 = (0 * k_blocks_32 + 1) * 32 + 1 * 8 + 5;
    ASSERT_EQ((read_u32(xe.data() + widx0 * 4) >> (5 * 4)) & 0xFu, uint32_t{0xAu});
    ASSERT_EQ((read_u32(xe.data() + widx1 * 4) >> (0 * 4)) & 0xFu, uint32_t{0x7u});
    // Scale at (nb=0, kg=2, lane=3)
    const uint8_t* p2 = xe.data() + (N * K) / 2;
    ASSERT_EQ(read_u16(p2 + ((0 * (K / 32) + 2) * 8 + 3) * 2), fp32_to_fp16(0.5f));
  }

  // 2. IQ4_XS_XE: Plane order [nibbles, ls(int8), d(fp16)]
  {
    std::vector<uint8_t> gguf(N * 136, 0);
    for (size_t n = 0; n < N; ++n) {
      uint8_t* b = gguf.data() + n * 136;
      write_u16(b, fp32_to_fp16(0.25f * static_cast<float>(n + 1)));
      write_u16(b + 2, 0x1234u);
      for (int i = 0; i < 4; ++i) b[4 + i] = static_cast<uint8_t>(0x42u + i + n);
      for (int i = 0; i < 128; ++i) b[8 + i] = static_cast<uint8_t>((i * 3 + n) & 0xFFu);
    }
    std::vector<uint8_t> xe(iq4_xs_xe_bytes(N, K));
    const size_t p1_bytes = (N / 8) * (K / 32) * 128;
    const size_t p2_bytes = (N / 8) * (K / 32) * 8;
    const size_t p3_bytes = (N / 8) * (K / 256) * 16;
    ASSERT_EQ(xe.size(), p1_bytes + p2_bytes + p3_bytes);
    pack_iq4_xs_xe_from_gguf(gguf.data(), xe.data(), N, K);

    // Check Plane 1 nibble for row 2, sub-block ib=1, elem j=5 -> k = 32 + 5 = 37 (kb=1, u=0, nib=5)
    const uint8_t expected_nib = gguf[2 * 136 + 8 + 1 * 16 + 5] & 0x0Fu;
    const size_t widx = (0 * (K / 32) + 1) * 32 + 0 * 8 + 2;
    ASSERT_EQ((read_u32(xe.data() + widx * 4) >> (5 * 4)) & 0xFu, uint32_t{expected_nib});

    // Check Plane 2 (ls-32) at ib=0, row 2
    const int8_t* p2 = reinterpret_cast<const int8_t*>(xe.data() + p1_bytes);
    const uint16_t sh2 = read_u16(gguf.data() + 2 * 136 + 2);
    const int ls2_0 = (gguf[2 * 136 + 4] & 0x0Fu) | ((sh2 & 0x03u) << 4);
    ASSERT_EQ(p2[0 * 8 + 2], static_cast<int8_t>(ls2_0 - 32));

    // Check Plane 3 (fp16 d) at row 2
    const uint8_t* p3 = xe.data() + p1_bytes + p2_bytes;
    ASSERT_EQ(read_u16(p3 + 2 * 2), fp32_to_fp16(0.75f));
  }

  // 3. Q4_K_XE: Plane order [nibbles, (sc,m), (d,dmin)]
  {
    std::vector<uint8_t> gguf(N * 144, 0);
    for (size_t n = 0; n < N; ++n) {
      uint8_t* b = gguf.data() + n * 144;
      write_u16(b, fp32_to_fp16(0.5f));
      write_u16(b + 2, fp32_to_fp16(0.125f));
      for (int i = 0; i < 12; ++i) b[4 + i] = static_cast<uint8_t>((i * 5 + n + 1) & 0xFFu);
      for (int i = 0; i < 128; ++i) b[16 + i] = static_cast<uint8_t>((i * 11 + n) & 0xFFu);
    }
    std::vector<uint8_t> xe(q4_k_xe_bytes(N, K));
    const size_t p1_bytes = (N / 8) * (K / 32) * 128;
    const size_t p2_bytes = (N / 8) * (K / 32) * 16;
    const size_t p3_bytes = (N / 8) * (K / 256) * 32;
    ASSERT_EQ(xe.size(), p1_bytes + p2_bytes + p3_bytes);
    pack_q4_k_xe_from_gguf(gguf.data(), xe.data(), N, K);

    // Check Plane 1 nibble at row 4, c=0, l=35? No, l in [0..31], c=0 high nibble -> k=32+l (l=3 -> k=35: kb=1, u=0, nib=3)
    const uint8_t expected_hi = gguf[4 * 144 + 16 + 3] >> 4;
    const size_t widx = (0 * (K / 32) + 1) * 32 + 0 * 8 + 4;
    ASSERT_EQ((read_u32(xe.data() + widx * 4) >> (3 * 4)) & 0xFu, uint32_t{expected_hi});

    // Check Plane 2 (sc | m<<8) at ib=0, row 4
    const uint8_t* p2 = xe.data() + p1_bytes;
    const uint16_t scm4 = read_u16(p2 + 4 * 2);
    ASSERT_EQ(scm4 & 0xFFu, static_cast<uint16_t>(gguf[4 * 144 + 4] & 63u));
    ASSERT_EQ(scm4 >> 8, static_cast<uint16_t>(gguf[4 * 144 + 8] & 63u));

    // Check Plane 3 (d | dmin<<16) at row 4
    const uint8_t* p3 = xe.data() + p1_bytes + p2_bytes;
    const uint32_t dd4 = read_u32(p3 + 4 * 4);
    ASSERT_EQ(dd4 & 0xFFFFu, uint32_t{fp32_to_fp16(0.5f)});
    ASSERT_EQ(dd4 >> 16, uint32_t{fp32_to_fp16(0.125f)});
  }

  // 4. Q5_K_XE: Plane order [ql, qh(u32), (sc,m), (d,dmin)]
  {
    std::vector<uint8_t> gguf(N * 176, 0);
    for (size_t n = 0; n < N; ++n) {
      uint8_t* b = gguf.data() + n * 176;
      write_u16(b, fp32_to_fp16(0.5f));
      write_u16(b + 2, fp32_to_fp16(0.25f));
      for (int i = 0; i < 12; ++i) b[4 + i] = static_cast<uint8_t>((i * 7 + n) & 0xFFu);
      for (int i = 0; i < 32; ++i) b[16 + i] = static_cast<uint8_t>((i * 13 + n + 1) & 0xFFu);
      for (int i = 0; i < 128; ++i) b[48 + i] = static_cast<uint8_t>((i * 9 + n) & 0xFFu);
    }
    std::vector<uint8_t> xe(q5_k_xe_bytes(N, K));
    const size_t p1_bytes = (N / 8) * (K / 32) * 128;
    const size_t p2_bytes = (N / 8) * (K / 32) * 32;
    const size_t p3_bytes = (N / 8) * (K / 32) * 16;
    const size_t p4_bytes = (N / 8) * (K / 256) * 32;
    ASSERT_EQ(xe.size(), p1_bytes + p2_bytes + p3_bytes + p4_bytes);
    pack_q5_k_xe_from_gguf(gguf.data(), xe.data(), N, K);

    // Check Plane 2 qh bit for row 1, k=5 (c=0, l=5, u1=1)
    const uint8_t* p2 = xe.data() + p1_bytes;
    const uint32_t hi_w = read_u32(p2 + (0 * 8 + 1) * 4);
    const uint32_t expected_bit = (gguf[1 * 176 + 16 + 5] & 1u) ? 1u : 0u;
    ASSERT_EQ((hi_w >> 5) & 1u, expected_bit);

    // Check Plane 4 (d | dmin<<16) at row 1
    const uint8_t* p4 = xe.data() + p1_bytes + p2_bytes + p3_bytes;
    const uint32_t dd1 = read_u32(p4 + 1 * 4);
    ASSERT_EQ(dd1 & 0xFFFFu, uint32_t{fp32_to_fp16(0.5f)});
    ASSERT_EQ(dd1 >> 16, uint32_t{fp32_to_fp16(0.25f)});
  }

  // 5. Q6_K_XE: Plane order [ql, qh(u32 2b crumbs), sc(int8), d(fp16)]
  {
    std::vector<uint8_t> gguf(N * 210, 0);
    for (size_t n = 0; n < N; ++n) {
      uint8_t* b = gguf.data() + n * 210;
      for (int i = 0; i < 128; ++i) b[i] = static_cast<uint8_t>((i * 5 + n) & 0xFFu);
      for (int i = 0; i < 64; ++i) b[128 + i] = static_cast<uint8_t>((i * 11 + n) & 0xFFu);
      for (int i = 0; i < 16; ++i) b[192 + i] = static_cast<uint8_t>(static_cast<int8_t>(i - 8));
      write_u16(b + 208, fp32_to_fp16(0.0625f));
    }
    std::vector<uint8_t> xe(q6_k_xe_bytes(N, K));
    const size_t p1_bytes = (N / 8) * (K / 32) * 128;
    const size_t p2_bytes = (N / 8) * (K / 32) * 64;
    const size_t p3_bytes = (N / 8) * (K / 16) * 8;
    const size_t p4_bytes = (N / 8) * (K / 256) * 16;
    ASSERT_EQ(xe.size(), p1_bytes + p2_bytes + p3_bytes + p4_bytes);
    pack_q6_k_xe_from_gguf(gguf.data(), xe.data(), N, K);

    // Check Plane 2 qh 2-bit crumb at row 6, k=19 -> kb=0, rem=19 -> u=1, pos=3
    // In Q6_K: half=0, k=19 corresponds to l=19, q1 -> (qhp[19] >> 0) & 3
    const uint8_t* p2 = xe.data() + p1_bytes;
    const size_t qh_widx = (0 * (K / 32) + 0) * 16 + 1 * 8 + 6;
    const uint32_t crumb = (read_u32(p2 + qh_widx * 4) >> (3 * 2)) & 3u;
    const uint32_t expected_crumb = gguf[6 * 210 + 128 + 19] & 3u;
    ASSERT_EQ(crumb, expected_crumb);

    // Check Plane 3 scale at is16=5, row 6
    const int8_t* p3 = reinterpret_cast<const int8_t*>(xe.data() + p1_bytes + p2_bytes);
    ASSERT_EQ(p3[5 * 8 + 6], static_cast<int8_t>(5 - 8));

    // Check Plane 4 fp16 d at row 6
    const uint8_t* p4 = xe.data() + p1_bytes + p2_bytes + p3_bytes;
    ASSERT_EQ(read_u16(p4 + 6 * 2), fp32_to_fp16(0.0625f));
  }
}

ARCJET_TEST(xe_non_multiple_of_8_n260_k128_roundtrip) {
  // Explicit [N=260, K=128] round-trip test for all 7 Xe-Tile formats
  // (e.g., real GGUF hc_*_down_inject.weight has N=260 -> padded N=264).
  constexpr size_t N = 260;
  constexpr size_t K = 128;
  constexpr size_t N_pad = 264;
  constexpr size_t K_pad_256 = 256;

  // Verify hc_*_down_inject.weight [260, 8192] exact byte size matches T02 (2297856 bytes for W8_XE gs=32)
  ASSERT_EQ(w8_xe_bytes(260, 8192, 32), size_t{2297856});

  // 1. FP16_XE
  {
    std::vector<float> mat(N * K);
    for (size_t i = 0; i < N * K; ++i) {
      mat[i] = static_cast<float>(static_cast<int>(i % 23) - 11) * 0.25f;
    }
    const size_t bytes = fp16_xe_bytes(N, K);
    ASSERT_EQ(bytes, N_pad * K * 2);
    std::vector<uint8_t> xe(bytes, 0xAA);
    pack_fp16_xe(mat.data(), xe.data(), N, K);
    std::vector<float> got(N * K, 0.0f);
    ASSERT_TRUE(dequant_matrix(ArcjetDType::FP16_XE, xe.data(), got.data(), N, K));
    for (size_t i = 0; i < N * K; ++i) ASSERT_NEAR(got[i], mat[i], 1e-3f);
  }

  // 2. W8_XE (group_size=32 and group_size=128) & Q8_0_XE
  for (size_t gs : {size_t{32}, size_t{128}}) {
    std::vector<int8_t> q8(N * K);
    const size_t num_kg = K / gs;
    std::vector<uint16_t> s8(N * num_kg);
    for (size_t i = 0; i < N * K; ++i) q8[i] = static_cast<int8_t>(static_cast<int>(i % 41) - 20);
    for (size_t i = 0; i < s8.size(); ++i) s8[i] = fp32_to_fp16(0.125f * static_cast<float>((i % 5) + 1));

    const size_t bytes = w8_xe_bytes(N, K, gs);
    ASSERT_EQ(bytes, N_pad * K + N_pad * num_kg * 2);
    std::vector<uint8_t> xe(bytes, 0xAA);
    pack_w8_xe(q8.data(), s8.data(), xe.data(), N, K, gs);

    std::vector<float> got(N * K, 0.0f);
    ASSERT_TRUE(dequant_matrix(ArcjetDType::W8_XE, xe.data(), got.data(), N, K, gs));
    for (size_t r = 0; r < N; ++r) {
      for (size_t c = 0; c < K; ++c) {
        float expected = static_cast<float>(q8[r * K + c]) * fp16_to_fp32(s8[r * num_kg + c / gs]);
        ASSERT_NEAR(got[r * K + c], expected, 1e-6f);
      }
    }

    if (gs == 32) {
      std::vector<float> got_q80(N * K, 0.0f);
      ASSERT_TRUE(dequant_matrix(ArcjetDType::Q8_0_XE, xe.data(), got_q80.data(), N, K));
      for (size_t i = 0; i < N * K; ++i) ASSERT_NEAR(got_q80[i], got[i], 0.0f);
    }
  }

  // 3. W4_XE (without and with zero-point)
  for (bool has_zp : {false, true}) {
    constexpr size_t gs = 32;
    const size_t num_kg = K / gs;
    std::vector<uint8_t> q4(N * K);
    std::vector<uint16_t> s4(N * num_kg);
    std::vector<uint16_t> zp(N * num_kg);
    for (size_t i = 0; i < N * K; ++i) q4[i] = static_cast<uint8_t>((i * 7 + 3) & 0xFu);
    for (size_t i = 0; i < s4.size(); ++i) {
      s4[i] = fp32_to_fp16(0.25f * static_cast<float>((i % 3) + 1));
      zp[i] = fp32_to_fp16(0.5f * static_cast<float>(i % 4));
    }

    const size_t bytes = w4_xe_bytes(N, K, gs, has_zp);
    ASSERT_EQ(bytes, (N_pad * K) / 2 + N_pad * num_kg * 2 * (has_zp ? 2 : 1));
    std::vector<uint8_t> xe(bytes, 0xAA);
    pack_w4_xe(q4.data(), s4.data(), has_zp ? zp.data() : nullptr, xe.data(), N, K, gs);

    std::vector<float> got(N * K, 0.0f);
    ASSERT_TRUE(dequant_matrix(ArcjetDType::W4_XE, xe.data(), got.data(), N, K, gs, has_zp));
    for (size_t r = 0; r < N; ++r) {
      for (size_t c = 0; c < K; ++c) {
        float sc = fp16_to_fp32(s4[r * num_kg + c / gs]);
        float expected = has_zp
                             ? (static_cast<float>(q4[r * K + c]) * sc - fp16_to_fp32(zp[r * num_kg + c / gs]))
                             : (static_cast<float>(static_cast<int>(q4[r * K + c]) - 8) * sc);
        ASSERT_NEAR(got[r * K + c], expected, 1e-6f);
      }
    }
  }

  // 4. IQ4_XS_XE (K=128 -> K_pad=256)
  {
    std::vector<uint8_t> gguf(N * 136, 0);
    for (size_t n = 0; n < N; ++n) {
      uint8_t* blk = gguf.data() + n * 136;
      write_u16(blk, fp32_to_fp16(0.125f * static_cast<float>((n % 7) + 1)));
      write_u16(blk + 2, static_cast<uint16_t>(0x1B4Eu ^ (n * 0x0101u)));
      for (int i = 0; i < 4; ++i) blk[4 + i] = static_cast<uint8_t>((0x35u + i * 7 + n) & 0xFFu);
      for (int i = 0; i < 128; ++i) blk[8 + i] = static_cast<uint8_t>((i * 13 + n * 5) & 0xFFu);
    }
    std::vector<float> ref_full(N * K_pad_256);
    for (size_t n = 0; n < N; ++n) dequant_row_iq4_xs(gguf.data() + n * 136, ref_full.data() + n * K_pad_256, K_pad_256);

    const size_t bytes = iq4_xs_xe_bytes(N, K);
    ASSERT_EQ(bytes, (N_pad / 8) * (K_pad_256 / 32) * (128 + 8) + (N_pad / 8) * (K_pad_256 / 256) * 16);
    std::vector<uint8_t> xe(bytes, 0xAA);
    pack_iq4_xs_xe_from_gguf(gguf.data(), xe.data(), N, K);

    std::vector<float> got(N * K, 0.0f);
    ASSERT_TRUE(dequant_matrix(ArcjetDType::IQ4_XS_XE, xe.data(), got.data(), N, K));
    for (size_t r = 0; r < N; ++r) {
      for (size_t c = 0; c < K; ++c) ASSERT_NEAR(got[r * K + c], ref_full[r * K_pad_256 + c], 0.0f);
    }
  }

  // 5. Q4_K_XE (K=128 -> K_pad=256)
  {
    std::vector<uint8_t> gguf(N * 144, 0);
    for (size_t n = 0; n < N; ++n) {
      uint8_t* b = gguf.data() + n * 144;
      write_u16(b, fp32_to_fp16(0.25f));
      write_u16(b + 2, fp32_to_fp16(0.125f));
      for (int i = 0; i < 12; ++i) b[4 + i] = static_cast<uint8_t>((i * 19 + n * 11 + 3) & 0xFFu);
      for (int i = 0; i < 128; ++i) b[16 + i] = static_cast<uint8_t>((i * 7 + n * 3) & 0xFFu);
    }
    std::vector<float> ref_full(N * K_pad_256);
    for (size_t n = 0; n < N; ++n) dequant_row_q4_k(gguf.data() + n * 144, ref_full.data() + n * K_pad_256, K_pad_256);

    const size_t bytes = q4_k_xe_bytes(N, K);
    ASSERT_EQ(bytes, (N_pad / 8) * (K_pad_256 / 32) * (128 + 16) + (N_pad / 8) * (K_pad_256 / 256) * 32);
    std::vector<uint8_t> xe(bytes, 0xAA);
    pack_q4_k_xe_from_gguf(gguf.data(), xe.data(), N, K);

    std::vector<float> got(N * K, 0.0f);
    ASSERT_TRUE(dequant_matrix(ArcjetDType::Q4_K_XE, xe.data(), got.data(), N, K));
    for (size_t r = 0; r < N; ++r) {
      for (size_t c = 0; c < K; ++c) ASSERT_NEAR(got[r * K + c], ref_full[r * K_pad_256 + c], 0.0f);
    }
  }

  // 6. Q5_K_XE (K=128 -> K_pad=256)
  {
    std::vector<uint8_t> gguf(N * 176, 0);
    for (size_t n = 0; n < N; ++n) {
      uint8_t* b = gguf.data() + n * 176;
      write_u16(b, fp32_to_fp16(0.25f));
      write_u16(b + 2, fp32_to_fp16(0.125f));
      for (int i = 0; i < 12; ++i) b[4 + i] = static_cast<uint8_t>((i * 23 + n * 5 + 1) & 0xFFu);
      for (int i = 0; i < 32; ++i) b[16 + i] = static_cast<uint8_t>((i * 17 + n * 9) & 0xFFu);
      for (int i = 0; i < 128; ++i) b[48 + i] = static_cast<uint8_t>((i * 11 + n * 7) & 0xFFu);
    }
    std::vector<float> ref_full(N * K_pad_256);
    for (size_t n = 0; n < N; ++n) dequant_row_q5_k(gguf.data() + n * 176, ref_full.data() + n * K_pad_256, K_pad_256);

    const size_t bytes = q5_k_xe_bytes(N, K);
    ASSERT_EQ(bytes, (N_pad / 8) * (K_pad_256 / 32) * (128 + 32 + 16) + (N_pad / 8) * (K_pad_256 / 256) * 32);
    std::vector<uint8_t> xe(bytes, 0xAA);
    pack_q5_k_xe_from_gguf(gguf.data(), xe.data(), N, K);

    std::vector<float> got(N * K, 0.0f);
    ASSERT_TRUE(dequant_matrix(ArcjetDType::Q5_K_XE, xe.data(), got.data(), N, K));
    for (size_t r = 0; r < N; ++r) {
      for (size_t c = 0; c < K; ++c) ASSERT_NEAR(got[r * K + c], ref_full[r * K_pad_256 + c], 0.0f);
    }
  }

  // 7. Q6_K_XE (K=128 -> K_pad=256) + gemv_quant_nt check
  {
    std::vector<uint8_t> gguf(N * 210, 0);
    for (size_t n = 0; n < N; ++n) {
      uint8_t* b = gguf.data() + n * 210;
      for (int i = 0; i < 128; ++i) b[i] = static_cast<uint8_t>((i * 5 + n * 13) & 0xFFu);
      for (int i = 0; i < 64; ++i) b[128 + i] = static_cast<uint8_t>((i * 9 + n * 3) & 0xFFu);
      for (int i = 0; i < 16; ++i) b[192 + i] = static_cast<uint8_t>(static_cast<int8_t>(i - 8 + static_cast<int>(n % 5)));
      write_u16(b + 208, fp32_to_fp16(0.0625f));
    }
    std::vector<float> ref_full(N * K_pad_256);
    for (size_t n = 0; n < N; ++n) dequant_row_q6_k(gguf.data() + n * 210, ref_full.data() + n * K_pad_256, K_pad_256);

    const size_t bytes = q6_k_xe_bytes(N, K);
    ASSERT_EQ(bytes, (N_pad / 8) * (K_pad_256 / 32) * (128 + 64) + (N_pad / 8) * (K_pad_256 / 16) * 8 + (N_pad / 8) * (K_pad_256 / 256) * 16);
    std::vector<uint8_t> xe(bytes, 0xAA);
    pack_q6_k_xe_from_gguf(gguf.data(), xe.data(), N, K);

    std::vector<float> got(N * K, 0.0f);
    ASSERT_TRUE(dequant_matrix(ArcjetDType::Q6_K_XE, xe.data(), got.data(), N, K));
    for (size_t r = 0; r < N; ++r) {
      for (size_t c = 0; c < K; ++c) ASSERT_NEAR(got[r * K + c], ref_full[r * K_pad_256 + c], 0.0f);
    }

    std::vector<float> x(K, 0.125f);
    std::vector<float> y_f32(N), y_q(N), scratch(N * K);
    gemv_f32_nt(x.data(), got.data(), y_f32.data(), N, K);
    ASSERT_TRUE(gemv_quant_nt(ArcjetDType::Q6_K_XE, x.data(), xe.data(), y_q.data(), N, K, scratch.data()));
    for (size_t n = 0; n < N; ++n) ASSERT_NEAR(y_q[n], y_f32[n], 1e-5f);
  }
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
