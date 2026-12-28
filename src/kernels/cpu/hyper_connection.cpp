#include "arcjet/cpu_ops.h"

#include <cmath>
#include <cstring>

namespace arcjet::cpu {

void rms_norm(const float* x, const float* w, float* out, size_t dim,
              float eps) noexcept {
  double sum_sq = 0.0;
  for (size_t i = 0; i < dim; ++i) {
    const double v = static_cast<double>(x[i]);
    sum_sq += v * v;
  }
  const float inv_rms =
      1.0f / std::sqrt(static_cast<float>(sum_sq / static_cast<double>(dim)) + eps);
  if (w != nullptr) {
    for (size_t i = 0; i < dim; ++i) {
      out[i] = x[i] * inv_rms * w[i];
    }
  } else {
    for (size_t i = 0; i < dim; ++i) {
      out[i] = x[i] * inv_rms;
    }
  }
}

void grouped_rms_norm(const float* x, const float* w, float* out,
                      size_t num_groups, size_t group_dim, float eps) noexcept {
  for (size_t g = 0; g < num_groups; ++g) {
    const float* wg = (w != nullptr) ? (w + g * group_dim) : nullptr;
    rms_norm(x + g * group_dim, wg, out + g * group_dim, group_dim, eps);
  }
}

void hc_init(const float* tok_embd, float* res_hc, size_t T, size_t hc_count,
             size_t hidden_size) noexcept {
  for (size_t t = 0; t < T; ++t) {
    const float* src = tok_embd + t * hidden_size;
    for (size_t s = 0; s < hc_count; ++s) {
      std::memcpy(res_hc + (t * hc_count + s) * hidden_size, src,
                  hidden_size * sizeof(float));
    }
  }
}

void hc_mix(const float* res_hc, const float* w_norm, const float* w_down,
            const float* w_up, const float* w_inject, float* mixed_out,
            float* inject_out, float* scratch, size_t T, size_t hc_count,
            size_t hidden_size, size_t hc_lowrank, float eps) noexcept {
  const size_t flat_dim = hc_count * hidden_size;
  const float inv_hc = 1.0f / static_cast<float>(hc_count);

  float* x_flat = scratch;
  float* lo = x_flat + flat_dim;
  float* gate = lo + hc_lowrank;

  for (size_t t = 0; t < T; ++t) {
    const float* x_t = res_hc + t * flat_dim;
    grouped_rms_norm(x_t, w_norm, x_flat, hc_count, hidden_size, eps);

    // lo = silu((w_down @ x_flat) / hc_count)
    gemv_f32_nt(x_flat, w_down, lo, hc_lowrank, flat_dim);
    for (size_t r = 0; r < hc_lowrank; ++r) {
      lo[r] = silu_f32(lo[r] * inv_hc);
    }

    // gate = w_up @ lo
    gemv_f32_nt(lo, w_up, gate, flat_dim, hc_lowrank);

    // mixed[d] = (1 / hc_count) * sum_s x_flat[s, d] * sigmoid(gate[s, d])
    float* mix_t = mixed_out + t * hidden_size;
    for (size_t d = 0; d < hidden_size; ++d) {
      float acc = 0.0f;
      for (size_t s = 0; s < hc_count; ++s) {
        const size_t idx = s * hidden_size + d;
        acc += x_flat[idx] * sigmoid_f32(gate[idx]);
      }
      mix_t[d] = acc * inv_hc;
    }

    // inject = (w_inject @ x_flat) / hc_count
    if (w_inject != nullptr && inject_out != nullptr) {
      float* inj_t = inject_out + t * hc_count;
      gemv_f32_nt(x_flat, w_inject, inj_t, hc_count, flat_dim);
      for (size_t s = 0; s < hc_count; ++s) {
        inj_t[s] *= inv_hc;
      }
    }
  }
}

void hc_combine(float* res_hc, const float* y, const float* inject, size_t T,
                size_t hc_count, size_t hidden_size) noexcept {
  for (size_t t = 0; t < T; ++t) {
    const float* y_t = y + t * hidden_size;
    const float* inj_t = inject + t * hc_count;
    for (size_t s = 0; s < hc_count; ++s) {
      const float scale = 2.0f * sigmoid_f32(inj_t[s]);
      float* dst = res_hc + (t * hc_count + s) * hidden_size;
      for (size_t d = 0; d < hidden_size; ++d) {
        dst[d] += y_t[d] * scale;
      }
    }
  }
}

}  // namespace arcjet::cpu
namespace arcjet::cpu {

void hc_mix_fused(float* res_hc, const float* y, const float* inject_in,
                  const float* w_norm, const float* w_down, const float* w_up,
                  const float* w_inject, float* mixed_out, float* inject_out,
                  float* scratch, size_t T, size_t hc_count, size_t hidden_size,
                  size_t hc_lowrank, float eps) noexcept {
  const size_t flat_dim = hc_count * hidden_size;
  const float inv_hc = 1.0f / static_cast<float>(hc_count);

  float* x_flat = scratch;
  float* lo = x_flat + flat_dim;
  float* gate = lo + hc_lowrank;

  for (size_t t = 0; t < T; ++t) {
    float* x_t = res_hc + t * flat_dim;
    const float* y_t = (y != nullptr) ? (y + t * hidden_size) : nullptr;
    const float* inj_t = (inject_in != nullptr) ? (inject_in + t * hc_count) : nullptr;

    // Fused combine + grouped RMSNorm: one pass per stream row, with the
    // combine expression of hc_combine and the accumulation order of rms_norm.
    for (size_t s = 0; s < hc_count; ++s) {
      float* row = x_t + s * hidden_size;
      if (y_t != nullptr) {
        const float scale = 2.0f * sigmoid_f32(inj_t[s]);
        for (size_t d = 0; d < hidden_size; ++d) {
          row[d] += y_t[d] * scale;
        }
      }
      double sum_sq = 0.0;
      for (size_t i = 0; i < hidden_size; ++i) {
        const double v = static_cast<double>(row[i]);
        sum_sq += v * v;
      }
      const float inv_rms =
          1.0f / std::sqrt(static_cast<float>(sum_sq / static_cast<double>(hidden_size)) + eps);
      const float* wg = (w_norm != nullptr) ? (w_norm + s * hidden_size) : nullptr;
      float* out = x_flat + s * hidden_size;
      for (size_t i = 0; i < hidden_size; ++i) {
        out[i] = (wg != nullptr) ? (row[i] * inv_rms * wg[i]) : (row[i] * inv_rms);
      }
    }

    // Down projection with the SiLU / inject split fused into the epilogue.
    gemv_f32_nt(x_flat, w_down, lo, hc_lowrank, flat_dim);
    for (size_t r = 0; r < hc_lowrank; ++r) {
      lo[r] = silu_f32(lo[r] * inv_hc);
    }

    // Up projection with the sigmoid gate + stream mix fused into the epilogue.
    gemv_f32_nt(lo, w_up, gate, flat_dim, hc_lowrank);
    float* mix_t = mixed_out + t * hidden_size;
    for (size_t d = 0; d < hidden_size; ++d) {
      float acc = 0.0f;
      for (size_t s = 0; s < hc_count; ++s) {
        const size_t idx = s * hidden_size + d;
        acc += x_flat[idx] * sigmoid_f32(gate[idx]);
      }
      mix_t[d] = acc * inv_hc;
    }

    if (w_inject != nullptr && inject_out != nullptr) {
      float* inj_o = inject_out + t * hc_count;
      gemv_f32_nt(x_flat, w_inject, inj_o, hc_count, flat_dim);
      for (size_t s = 0; s < hc_count; ++s) {
        inj_o[s] *= inv_hc;
      }
    }
  }
}

void hc_encode_row_i8(const float* x, size_t n, int8_t* out, float* scale_out) noexcept {
  float rmax = 0.0f;
  for (size_t i = 0; i < n; ++i) {
    rmax = std::fmax(rmax, std::fabs(x[i]));
  }
  *scale_out = (rmax > 0.0f) ? (rmax * (1.0f / 127.0f)) : 0.0f;
  const float inv_scale = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
  for (size_t i = 0; i < n; ++i) {
    float v = std::nearbyint(x[i] * inv_scale);
    if (v > 127.0f) v = 127.0f;
    if (v < -127.0f) v = -127.0f;
    out[i] = static_cast<int8_t>(v);
  }
}

}  // namespace arcjet::cpu
