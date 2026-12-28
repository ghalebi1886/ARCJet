// v2.0 T02: FP32 -> Q5_K_XE / Q6_K_XE quantizers.
//
// Layout is proven two independent ways:
//   1. The plane writers produce byte-identical buffers to the GGUF repack path (the path whose
//      Q5_K/Q6_K packs already run on the GPU) for the same scales and codes.
//   2. Both CPU dequantizers (pack library and kernel reference library) decode the result to the
//      same values, over the full 8-bit range of the Q5 scale/min fields.
#include "arcjet/cpu_ops.h"
#include "arcjet/format_io.h"
#include "arcjet/kquant_xe.h"
#include "arcjet/repack_xe.h"
#include "arcjet/safetensors_reader.h"
#include "test_harness.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using arcjet::ArcjetDType;
using arcjet::pack::GgmlType;
using arcjet::pack::KQuantFit;
using arcjet::pack::Q5KSuperblock;
using arcjet::pack::Q6KSuperblock;
using arcjet::pack::QuantizeOptions;

namespace {

float u01(std::mt19937& g) { return static_cast<float>(g() >> 8) / static_cast<float>(1u << 24); }

/// Sum of 12 uniforms: near-Gaussian without libm, so every platform sees the same weights.
float gauss(std::mt19937& g) {
  float s = -6.0f;
  for (int i = 0; i < 12; ++i) s += u01(g);
  return s;
}

std::vector<float> gaussian_matrix(uint64_t n, uint64_t k, float sigma, uint32_t seed) {
  std::mt19937 g(seed);
  std::vector<float> w(static_cast<size_t>(n * k));
  for (float& x : w) x = sigma * gauss(g);
  return w;
}

double rel_err(const std::vector<float>& ref, const std::vector<float>& got) {
  double e = 0.0, r = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double d = static_cast<double>(ref[i]) - static_cast<double>(got[i]);
    e += d * d;
    r += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
  }
  return std::sqrt(e / r);
}

std::vector<float> round_trip(ArcjetDType dt, uint64_t n, uint64_t k, const std::vector<float>& w,
                              const QuantizeOptions& qo, std::vector<uint8_t>* packed_out = nullptr) {
  const uint16_t gs = (dt == ArcjetDType::W8_XE) ? 32 : 256;
  std::vector<uint8_t> packed;
  std::vector<float> got;
  if (!arcjet::pack::quantize_f32_to_xe(dt, gs, n, k, w.data(), packed, qo).ok()) return got;
  if (packed.size() != arcjet::pack::xe_packed_matrix_bytes(dt, n, k, gs)) return got;
  if (!arcjet::pack::dequant_xe_to_f32(dt, gs, n, k, packed.data(), got).ok()) got.clear();
  if (packed_out) *packed_out = std::move(packed);
  return got;
}

QuantizeOptions searched() {
  QuantizeOptions qo{};
  qo.kquant_search = true;
  return qo;
}

void pack_six_bit_scales(const uint8_t sc[8], const uint8_t m[8], uint8_t out[12]) {
  std::memset(out, 0, 12);
  for (int j = 0; j < 4; ++j) {
    out[j] = static_cast<uint8_t>((sc[j] & 63u) | ((sc[j + 4] >> 4) << 6));
    out[j + 4] = static_cast<uint8_t>((m[j] & 63u) | ((m[j + 4] >> 4) << 6));
    out[j + 8] = static_cast<uint8_t>((sc[j + 4] & 15u) | ((m[j + 4] & 15u) << 4));
  }
}

}  // namespace

ARCJET_TEST(q5_plane_writer_is_byte_identical_to_gguf_repack) {
  constexpr uint64_t N = 11, K = 512, SB = K / 256;
  std::mt19937 g(1u);
  std::vector<Q5KSuperblock> blocks(N * SB);
  std::vector<uint8_t> ggml(N * SB * 176, 0);
  for (size_t b = 0; b < blocks.size(); ++b) {
    auto& s = blocks[b];
    s.d = static_cast<uint16_t>(1u + g() % 0x2000u);  // includes FP16 subnormals
    s.dmin = static_cast<uint16_t>(1u + g() % 0x2000u);
    for (int i = 0; i < 8; ++i) {
      s.sc[i] = static_cast<uint8_t>(g() & 63u);  // GGUF stores 6-bit scales
      s.m[i] = static_cast<uint8_t>(g() & 63u);
    }
    for (int i = 0; i < 256; ++i) s.q[i] = static_cast<uint8_t>(g() & 31u);
    uint8_t* o = ggml.data() + b * 176;
    std::memcpy(o, &s.d, 2);
    std::memcpy(o + 2, &s.dmin, 2);
    pack_six_bit_scales(s.sc, s.m, o + 4);
    for (int c = 0; c < 4; ++c) {
      for (int l = 0; l < 32; ++l) {
        const uint8_t lo = s.q[c * 64 + l], hi = s.q[c * 64 + 32 + l];
        o[48 + c * 32 + l] = static_cast<uint8_t>((lo & 15u) | ((hi & 15u) << 4));
        o[16 + l] = static_cast<uint8_t>(o[16 + l] | ((lo >> 4) << (2 * c)) |
                                         ((hi >> 4) << (2 * c + 1)));
      }
    }
  }
  std::vector<uint8_t> a, b;
  ASSERT_TRUE(arcjet::pack::pack_q5_k_xe_superblocks(N, K, blocks.data(), a).ok());
  ASSERT_TRUE(arcjet::pack::repack_ggml_to_xe(GgmlType::Q5_K, ArcjetDType::Q5_K_XE, N, K,
                                              ggml.data(), b, 256)
                  .ok());
  ASSERT_TRUE(a == b);
}

ARCJET_TEST(q6_plane_writer_is_byte_identical_to_gguf_repack) {
  constexpr uint64_t N = 11, K = 512, SB = K / 256;
  std::mt19937 g(2u);
  std::vector<Q6KSuperblock> blocks(N * SB);
  std::vector<uint8_t> ggml(N * SB * 210, 0);
  for (size_t b = 0; b < blocks.size(); ++b) {
    auto& s = blocks[b];
    s.d = static_cast<uint16_t>(1u + g() % 0x2000u);
    for (int i = 0; i < 16; ++i) s.sc[i] = static_cast<int8_t>(static_cast<int>(g() % 256u) - 128);
    for (int i = 0; i < 256; ++i) s.q[i] = static_cast<uint8_t>(g() & 63u);
    uint8_t* o = ggml.data() + b * 210;
    for (int h = 0; h < 2; ++h) {
      for (int l = 0; l < 32; ++l) {
        const uint8_t q0 = s.q[h * 128 + l], q1 = s.q[h * 128 + 32 + l];
        const uint8_t q2 = s.q[h * 128 + 64 + l], q3 = s.q[h * 128 + 96 + l];
        o[h * 64 + l] = static_cast<uint8_t>((q0 & 15u) | ((q2 & 15u) << 4));
        o[h * 64 + 32 + l] = static_cast<uint8_t>((q1 & 15u) | ((q3 & 15u) << 4));
        o[128 + h * 32 + l] = static_cast<uint8_t>((q0 >> 4) | ((q1 >> 4) << 2) |
                                                   ((q2 >> 4) << 4) | ((q3 >> 4) << 6));
      }
    }
    std::memcpy(o + 192, s.sc, 16);
    std::memcpy(o + 208, &s.d, 2);
  }
  std::vector<uint8_t> a, b;
  ASSERT_TRUE(arcjet::pack::pack_q6_k_xe_superblocks(N, K, blocks.data(), a).ok());
  ASSERT_TRUE(arcjet::pack::repack_ggml_to_xe(GgmlType::Q6_K, ArcjetDType::Q6_K_XE, N, K,
                                              ggml.data(), b, 256)
                  .ok());
  ASSERT_TRUE(a == b);
}

ARCJET_TEST(q5_full_8bit_scale_fields_decode_identically_in_both_cpu_dequantizers) {
  // GGUF only reaches 63 in these fields; the XE plane and every kernel decoder use all 8 bits.
  constexpr uint64_t N = 8, K = 256;
  std::mt19937 g(3u);
  std::vector<Q5KSuperblock> blocks(N);
  for (size_t b = 0; b < N; ++b) {
    blocks[b].d = arcjet::pack::f32_to_fp16(2.0e-5f);  // subnormal, typical for real weights
    blocks[b].dmin = arcjet::pack::f32_to_fp16(3.0e-4f);
    for (int i = 0; i < 8; ++i) {
      blocks[b].sc[i] = static_cast<uint8_t>(i == 0 ? 255u : (g() & 255u));
      blocks[b].m[i] = static_cast<uint8_t>(i == 1 ? 255u : (g() & 255u));
    }
    for (int i = 0; i < 256; ++i) blocks[b].q[i] = static_cast<uint8_t>(g() & 31u);
  }
  std::vector<uint8_t> packed;
  ASSERT_TRUE(arcjet::pack::pack_q5_k_xe_superblocks(N, K, blocks.data(), packed).ok());
  std::vector<float> a, b(N * K);
  ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(ArcjetDType::Q5_K_XE, 256, N, K, packed.data(), a).ok());
  arcjet::cpu::dequant_q5_k_xe(packed.data(), b.data(), N, K);
  for (uint64_t r = 0; r < N; ++r) {
    const float d = arcjet::pack::fp16_to_f32(blocks[r].d);
    const float dm = arcjet::pack::fp16_to_f32(blocks[r].dmin);
    for (uint64_t c = 0; c < K; ++c) {
      const float want = d * static_cast<float>(blocks[r].sc[c / 32]) *
                             static_cast<float>(blocks[r].q[c]) -
                         dm * static_cast<float>(blocks[r].m[c / 32]);
      ASSERT_NEAR(a[r * K + c], want, 1e-7f);
      ASSERT_NEAR(b[r * K + c], want, 1e-7f);
    }
  }
}

ARCJET_TEST(searched_kquants_beat_absmax_and_order_w8_q6_q5) {
  constexpr uint64_t N = 64, K = 2048;
  struct Shape {
    const char* name;
    std::vector<float> w;
  };
  std::vector<Shape> shapes;
  shapes.push_back({"gaussian", gaussian_matrix(N, K, 0.02f, 11u)});
  {
    auto w = gaussian_matrix(N, K, 0.02f, 12u);
    for (size_t i = 5; i < w.size(); i += 97) w[i] *= 4.0f;
    shapes.push_back({"heavy_tail", std::move(w)});
  }
  {
    auto w = gaussian_matrix(N, K, 0.02f, 13u);
    for (size_t i = 0; i < w.size(); ++i) w[i] *= 0.2f + 0.1f * static_cast<float>((i / 16) % 20);
    shapes.push_back({"mixed_scale", std::move(w)});
  }
  for (const auto& s : shapes) {
    const auto w8 = round_trip(ArcjetDType::W8_XE, N, K, s.w, {});
    const auto q6a = round_trip(ArcjetDType::Q6_K_XE, N, K, s.w, {});
    const auto q6s = round_trip(ArcjetDType::Q6_K_XE, N, K, s.w, searched());
    const auto q5a = round_trip(ArcjetDType::Q5_K_XE, N, K, s.w, {});
    const auto q5s = round_trip(ArcjetDType::Q5_K_XE, N, K, s.w, searched());
    ASSERT_EQ(q6a.size(), s.w.size());
    ASSERT_EQ(q6s.size(), s.w.size());
    ASSERT_EQ(q5a.size(), s.w.size());
    ASSERT_EQ(q5s.size(), s.w.size());
    const double e8 = rel_err(s.w, w8), e6a = rel_err(s.w, q6a), e6s = rel_err(s.w, q6s);
    const double e5a = rel_err(s.w, q5a), e5s = rel_err(s.w, q5s);
    std::printf("[kquant] %-12s W8=%.3f%% Q6 absmax=%.3f%% searched=%.3f%% (-%.1f%%)  "
                "Q5 absmax=%.3f%% searched=%.3f%% (-%.1f%%)\n",
                s.name, e8 * 100, e6a * 100, e6s * 100, (1 - e6s / e6a) * 100, e5a * 100,
                e5s * 100, (1 - e5s / e5a) * 100);
    ASSERT_TRUE(e8 < e6s);
    ASSERT_TRUE(e6s < e5s);
    ASSERT_TRUE(e6s < e6a * 0.95);
    ASSERT_TRUE(e5s < e5a * 0.95);
  }
}

ARCJET_TEST(search_never_loses_to_absmax_on_any_superblock) {
  std::mt19937 g(21u);
  for (int trial = 0; trial < 400; ++trial) {
    float x[256];
    const float sigma = std::exp2(-static_cast<float>(g() % 20u));
    for (float& v : x) {
      v = sigma * gauss(g);
      if (g() % 64u == 0u) v *= 8.0f;
      if (trial % 5 == 0) v = std::fabs(v);          // one-sided blocks
      if (trial % 7 == 0 && (g() & 1u)) v = 0.0f;    // sparse blocks
    }
    Q5KSuperblock a5{}, s5{};
    Q6KSuperblock a6{}, s6{};
    arcjet::pack::fit_q5_k_superblock(x, nullptr, 256, KQuantFit::kAbsmax, a5);
    arcjet::pack::fit_q5_k_superblock(x, nullptr, 256, KQuantFit::kSearch, s5);
    arcjet::pack::fit_q6_k_superblock(x, nullptr, 256, KQuantFit::kAbsmax, a6);
    arcjet::pack::fit_q6_k_superblock(x, nullptr, 256, KQuantFit::kSearch, s6);
    ASSERT_TRUE(arcjet::pack::superblock_error(s5, x, nullptr, 256) <=
                arcjet::pack::superblock_error(a5, x, nullptr, 256));
    ASSERT_TRUE(arcjet::pack::superblock_error(s6, x, nullptr, 256) <=
                arcjet::pack::superblock_error(a6, x, nullptr, 256));
  }
}

ARCJET_TEST(kquant_edge_blocks_stay_finite_and_bounded) {
  // K = 300 is not a multiple of 256 and N = 9 not a multiple of 8: padding must not leak in.
  constexpr uint64_t N = 9, K = 300;
  std::vector<float> w(N * K, 0.0f);  // row 0 stays all-zero
  std::mt19937 g(31u);
  for (uint64_t c = 0; c < K; ++c) {
    w[1 * K + c] = 0.25f;                                        // constant positive
    w[2 * K + c] = -0.25f;                                       // constant negative
    w[3 * K + c] = (c == 17) ? 3.0f : 0.001f * gauss(g);         // single outlier
    w[4 * K + c] = 1e-6f * gauss(g);                             // tiny
    w[5 * K + c] = 1e-9f * gauss(g);                             // below FP16 range
    w[6 * K + c] = 40.0f * gauss(g);                             // large
    w[7 * K + c] = (c < 32) ? 0.0f : 0.02f * gauss(g);           // one zero sub-block
    w[8 * K + c] = 0.02f * gauss(g);
  }
  for (ArcjetDType dt : {ArcjetDType::Q5_K_XE, ArcjetDType::Q6_K_XE}) {
    for (bool search : {false, true}) {
      QuantizeOptions qo{};
      qo.kquant_search = search;
      const auto got = round_trip(dt, N, K, w, qo);
      ASSERT_EQ(got.size(), w.size());
      for (uint64_t r = 0; r < N; ++r) {
        double e = 0.0, p = 0.0;
        for (uint64_t c = 0; c < K; ++c) {
          ASSERT_TRUE(std::isfinite(got[r * K + c]));
          const double d = static_cast<double>(w[r * K + c]) - static_cast<double>(got[r * K + c]);
          e += d * d;
          p += static_cast<double>(w[r * K + c]) * static_cast<double>(w[r * K + c]);
        }
        if (r == 0) ASSERT_EQ(e, 0.0);
        if (r == 1 || r == 2) ASSERT_TRUE(std::sqrt(e / p) < 0.01);
        if (r == 3 || r == 6 || r == 7 || r == 8) ASSERT_TRUE(std::sqrt(e / p) < 0.06);
        if (r == 4 || r == 5) ASSERT_TRUE(e <= p * 1.0001);  // never worse than storing zeros
      }
    }
  }
}

ARCJET_TEST(kquant_rejects_non_finite_weights) {
  auto w = gaussian_matrix(8, 256, 0.02f, 41u);
  w[300] = std::numeric_limits<float>::quiet_NaN();
  std::vector<uint8_t> packed;
  ASSERT_TRUE(!arcjet::pack::quantize_f32_to_xe(ArcjetDType::Q5_K_XE, 256, 8, 256, w.data(), packed,
                                                searched())
                   .ok());
  ASSERT_TRUE(!arcjet::pack::quantize_f32_to_xe(ArcjetDType::Q6_K_XE, 256, 8, 256, w.data(), packed,
                                                searched())
                   .ok());
}

ARCJET_TEST(kquant_threads_do_not_change_bytes) {
  constexpr uint64_t N = 77, K = 512;
  const auto w = gaussian_matrix(N, K, 0.02f, 51u);
  for (ArcjetDType dt : {ArcjetDType::Q5_K_XE, ArcjetDType::Q6_K_XE}) {
    std::vector<uint8_t> one, four;
    QuantizeOptions qo = searched();
    ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(dt, 256, N, K, w.data(), one, qo).ok());
    qo.threads = 4;
    ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(dt, 256, N, K, w.data(), four, qo).ok());
    ASSERT_TRUE(one == four);
  }
}

ARCJET_TEST(kquant_importance_weights_lower_the_weighted_error) {
  constexpr uint64_t N = 32, K = 512;
  const auto w = gaussian_matrix(N, K, 0.02f, 61u);
  std::vector<float> imp(K, 1.0f);
  for (uint64_t c = 0; c < K; c += 9) imp[c] = 50.0f;
  auto weighted = [&](const std::vector<float>& got) {
    double e = 0.0;
    for (size_t i = 0; i < w.size(); ++i) {
      const double d = static_cast<double>(w[i]) - static_cast<double>(got[i]);
      e += static_cast<double>(imp[i % K]) * d * d;
    }
    return e;
  };
  for (ArcjetDType dt : {ArcjetDType::Q5_K_XE, ArcjetDType::Q6_K_XE}) {
    QuantizeOptions qo = searched();
    const double plain = weighted(round_trip(dt, N, K, w, qo));
    qo.imatrix = imp.data();
    qo.imatrix_len = imp.size();
    ASSERT_TRUE(weighted(round_trip(dt, N, K, w, qo)) < plain * 0.95);
  }
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
