#include "arcjet/cpu_ops.h"

#include <cstring>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace arcjet::cpu {

namespace {

inline float dot_f32(const float* a, const float* b, size_t K) noexcept {
#if defined(__AVX2__)
  __m256 acc = _mm256_setzero_ps();
  size_t k = 0;
  for (; k + 8 <= K; k += 8) {
    const __m256 va = _mm256_loadu_ps(a + k);
    const __m256 vb = _mm256_loadu_ps(b + k);
#if defined(__FMA__)
    acc = _mm256_fmadd_ps(va, vb, acc);
#else
    acc = _mm256_add_ps(acc, _mm256_mul_ps(va, vb));
#endif
  }
  __m128 hi = _mm256_extractf128_ps(acc, 1);
  __m128 lo = _mm256_castps256_ps128(acc);
  __m128 sum4 = _mm_add_ps(lo, hi);
  __m128 shuf = _mm_movehdup_ps(sum4);
  __m128 sum2 = _mm_add_ps(sum4, shuf);
  shuf = _mm_movehl_ps(shuf, sum2);
  float sum = _mm_cvtss_f32(_mm_add_ss(sum2, shuf));
  for (; k < K; ++k) {
    sum += a[k] * b[k];
  }
  return sum;
#else
  double acc = 0.0;
  for (size_t k = 0; k < K; ++k) {
    acc += static_cast<double>(a[k]) * static_cast<double>(b[k]);
  }
  return static_cast<float>(acc);
#endif
}

}  // namespace

void gemm_f32_nt(const float* A, const float* B_nk, float* C, size_t M,
                 size_t N, size_t K, float alpha, float beta) noexcept {
  for (size_t m = 0; m < M; ++m) {
    const float* a_row = A + m * K;
    float* c_row = C + m * N;
    for (size_t n = 0; n < N; ++n) {
      const float prod = alpha * dot_f32(a_row, B_nk + n * K, K);
      c_row[n] = (beta == 0.0f) ? prod : (prod + beta * c_row[n]);
    }
  }
}

void gemv_f32_nt(const float* x, const float* W_nk, float* y, size_t N,
                 size_t K) noexcept {
  for (size_t n = 0; n < N; ++n) {
    y[n] = dot_f32(x, W_nk + n * K, K);
  }
}

bool gemv_quant_nt(ArcjetDType dtype, const float* x, const uint8_t* W_quant,
                   float* y, size_t N, size_t K, float* scratch,
                   size_t group_size, bool has_zero_point) noexcept {
  if (dtype == ArcjetDType::FP32) {
    for (size_t n = 0; n < N; ++n) {
      std::memcpy(scratch, W_quant + n * K * sizeof(float), K * sizeof(float));
      y[n] = dot_f32(x, scratch, K);
    }
    return true;
  }
  if (dtype == ArcjetDType::IQ4_NL || dtype == ArcjetDType::Q5_1 ||
      dtype == ArcjetDType::Q8_0 || dtype == ArcjetDType::W4_ROW128) {
    const size_t stride = quant_row_bytes(dtype, K);
    if (stride == 0) return false;
    for (size_t n = 0; n < N; ++n) {
      if (!dequant_engram_row(dtype, W_quant + n * stride, scratch, K)) return false;
      y[n] = dot_f32(x, scratch, K);
    }
    return true;
  }
  if (!dequant_matrix(dtype, W_quant, scratch, N, K, group_size, has_zero_point)) {
    return false;
  }
  gemv_f32_nt(x, scratch, y, N, K);
  return true;
}

}  // namespace arcjet::cpu
