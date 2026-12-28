// Shared by the CPU-emulation and GPU tests of xe_w6_decode: packed weights and FP64 references built from the packer's own decoder.
#pragma once
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "arcjet/repack_xe.h"
#include "arcjet/xe_dispatch.h"
#include "test_harness.h"

namespace w6_ref {

using arcjet::ArcjetDType;
using arcjet::xe::QuantMatrixView;

inline std::vector<float> random_f32(size_t n, uint32_t seed, float scale) {
  std::mt19937 rng(seed);
  std::vector<float> v(n);
  for (auto& x : v) x = scale * (static_cast<float>(rng() >> 8) * 0x1p-23f - 1.0f);
  return v;
}

struct Matrix {
  std::vector<uint8_t> bytes;
  std::vector<float> f32;  // [N][K] as the packer decodes it
  QuantMatrixView view;
};

// W6_XE g32 with scale-word zero point, or symmetric W8_XE g32.
inline Matrix pack(ArcjetDType dt, uint32_t N, uint32_t K, uint32_t seed) {
  const bool w6 = (dt == ArcjetDType::W6_XE);
  auto src = random_f32(size_t{N} * K, seed, 0.06f);
  for (size_t i = 0; i < src.size(); ++i) src[i] += w6 ? 0.01f * static_cast<float>(i / 32u % 5u) : 0.0f;
  Matrix m;
  arcjet::pack::QuantizeOptions q{};
  q.scale_word_zp = w6;
  ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(dt, 32, N, K, src.data(), m.bytes, q).ok());
  ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(dt, 32, N, K, m.bytes.data(), m.f32, w6).ok());
  m.view.data = m.bytes.data();
  m.view.dtype = dt;
  m.view.rows = N;
  m.view.cols = K;
  m.view.group_size = 32u;
  m.view.has_zero_point = w6;
  return m;
}

inline std::vector<double> matmul(const Matrix& w, const std::vector<float>& a, uint32_t M) {
  const uint32_t N = w.view.rows, K = w.view.cols;
  std::vector<double> c(size_t{M} * N);
  for (uint32_t m = 0; m < M; ++m) {
    for (uint32_t n = 0; n < N; ++n) {
      double s = 0.0;
      for (uint32_t k = 0; k < K; ++k) s += double{w.f32[size_t{n} * K + k]} * double{a[size_t{m} * K + k]};
      c[size_t{m} * N + n] = s;
    }
  }
  return c;
}

// mean over 4 streams of x_norm * sigmoid(lo @ W_up^T)
inline std::vector<double> hc_up(const Matrix& w, const std::vector<float>& lo, const std::vector<float>& x_norm, uint32_t M) {
  const uint32_t D = w.view.rows / 4u;
  const auto g = matmul(w, lo, M);
  std::vector<double> out(size_t{M} * D, 0.0);
  for (uint32_t m = 0; m < M; ++m) {
    for (uint32_t i = 0; i < 4u * D; ++i) {
      const size_t at = size_t{m} * 4u * D + i;
      out[size_t{m} * D + i % D] += 0.25 * double{x_norm[at]} / (1.0 + std::exp(-g[at]));
    }
  }
  return out;
}

// RMS error relative to the RMS of the reference; infinite when a value is not finite.
inline double rel_rms(const std::vector<double>& ref, const float* got) {
  double e = 0.0, r = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    if (!std::isfinite(got[i])) return INFINITY;
    e += (got[i] - ref[i]) * (got[i] - ref[i]);
    r += ref[i] * ref[i];
  }
  return std::sqrt(e / r);
}

}  // namespace w6_ref
