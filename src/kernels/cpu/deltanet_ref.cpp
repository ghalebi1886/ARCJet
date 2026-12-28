#include "arcjet/cpu_ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace arcjet::cpu {

void gdn_l2_norm(const float* x, float* out, size_t num_heads, size_t head_dim,
                 float eps) noexcept {
  for (size_t h = 0; h < num_heads; ++h) {
    const float* xh = x + h * head_dim;
    float* oh = out + h * head_dim;
    double sum_sq = 0.0;
    for (size_t i = 0; i < head_dim; ++i) {
      const double v = static_cast<double>(xh[i]);
      sum_sq += v * v;
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(sum_sq) + eps);
    for (size_t i = 0; i < head_dim; ++i) {
      oh[i] = xh[i] * inv;
    }
  }
}

void causal_conv1d_silu(const float* x, const float* w_conv, float* out,
                        float* conv_state, size_t& conv_pos, size_t T,
                        size_t channels, size_t kernel_size) noexcept {
  const size_t hist_len = (kernel_size > 1) ? (kernel_size - 1) : 0;
  for (size_t t = 0; t < T; ++t) {
    const float* xt = x + t * channels;
    float* ot = out + t * channels;
    for (size_t c = 0; c < channels; ++c) {
      const float* wc = w_conv + c * kernel_size;
      // GGUF/PyTorch [oldest..newest] tap order: wc[0] = t-(K-1), wc[K-1] = current t.
      float acc = wc[kernel_size - 1] * xt[c];
      for (size_t k = 0; k + 1 < kernel_size; ++k) {
        const size_t lag = kernel_size - 1 - k;
        const size_t slot = (conv_pos + hist_len - lag) % hist_len;
        acc += wc[k] * conv_state[slot * channels + c];
      }
      ot[c] = silu_f32(acc);
    }
    if (hist_len > 0) {
      std::memcpy(conv_state + conv_pos * channels, xt, channels * sizeof(float));
      conv_pos = (conv_pos + 1) % hist_len;
    }
  }
}

void deltanet_recurrent(const float* q, const float* k, const float* v,
                        const float* g_d, const float* beta, float* state,
                        float* out, float* scratch, size_t T,
                        size_t num_k_heads, size_t head_k_dim,
                        size_t num_v_heads, size_t head_v_dim) noexcept {
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_v_dim));
  float* delta = scratch;

  for (size_t t = 0; t < T; ++t) {
    const float* qt = q + t * num_k_heads * head_k_dim;
    const float* kt = k + t * num_k_heads * head_k_dim;
    const float* vt = v + t * num_v_heads * head_v_dim;
    const float* gt = g_d + t * num_v_heads;
    const float* bt = beta + t * num_v_heads;
    float* ot = out + t * num_v_heads * head_v_dim;

    for (size_t hv = 0; hv < num_v_heads; ++hv) {
      // Cyclic/modular head broadcast: iq1 = iv1 % num_k_heads, ik1 = iv1 % num_k_heads
      const size_t hk = hv % num_k_heads;
      const float* qh = qt + hk * head_k_dim;
      const float* kh = kt + hk * head_k_dim;
      const float* vh = vt + hv * head_v_dim;
      float* S = state + hv * head_k_dim * head_v_dim;
      float* oh = ot + hv * head_v_dim;

      const float decay = std::exp(gt[hv]);
      const float b_val = bt[hv];

      // 1. Decay state: S *= exp(g_d)
      for (size_t idx = 0; idx < head_k_dim * head_v_dim; ++idx) {
        S[idx] *= decay;
      }

      // 2. delta = (v - S^T k) * beta
      for (size_t dv = 0; dv < head_v_dim; ++dv) {
        double sk = 0.0;
        for (size_t dk = 0; dk < head_k_dim; ++dk) {
          sk += static_cast<double>(S[dk * head_v_dim + dv]) *
                static_cast<double>(kh[dk]);
        }
        delta[dv] = (vh[dv] - static_cast<float>(sk)) * b_val;
      }

      // 3. Rank-1 state update: S[dk, dv] += k[dk] * delta[dv]
      for (size_t dk = 0; dk < head_k_dim; ++dk) {
        const float k_val = kh[dk];
        float* s_row = S + dk * head_v_dim;
        for (size_t dv = 0; dv < head_v_dim; ++dv) {
          s_row[dv] += k_val * delta[dv];
        }
      }

      // 4. Output: out = (S^T q) / sqrt(head_v_dim)
      for (size_t dv = 0; dv < head_v_dim; ++dv) {
        double sq = 0.0;
        for (size_t dk = 0; dk < head_k_dim; ++dk) {
          sq += static_cast<double>(S[dk * head_v_dim + dv]) *
                static_cast<double>(qh[dk]);
        }
        oh[dv] = static_cast<float>(sq) * scale;
      }
    }
  }
}

void deltanet_chunkwise(const float* q, const float* k, const float* v,
                        const float* g_d, const float* beta, float* state,
                        float* out, float* scratch, size_t T,
                        size_t num_k_heads, size_t head_k_dim,
                        size_t num_v_heads, size_t head_v_dim,
                        size_t chunk_size) noexcept {
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_v_dim));
  float* A = scratch;                         // [chunk_size, chunk_size]
  float* U = A + chunk_size * chunk_size;     // [chunk_size, head_v_dim]
  float* G = U + chunk_size * head_v_dim;     // [chunk_size]

  for (size_t t0 = 0; t0 < T; t0 += chunk_size) {
    const size_t L = std::min(chunk_size, T - t0);

    for (size_t hv = 0; hv < num_v_heads; ++hv) {
      const size_t hk = hv % num_k_heads;
      float* S = state + hv * head_k_dim * head_v_dim;

      // 1. Cumulative log-decay within chunk: G[i] = sum_{r=0..i} g_d[t0 + r, hv]
      double g_acc = 0.0;
      for (size_t i = 0; i < L; ++i) {
        g_acc += static_cast<double>(g_d[(t0 + i) * num_v_heads + hv]);
        G[i] = static_cast<float>(g_acc);
      }

      // 2. Strictly lower-triangular A[i, j] = beta_i * exp(G_i - G_j) * (k_i . k_j)
      for (size_t i = 0; i < L; ++i) {
        const float* ki = k + ((t0 + i) * num_k_heads + hk) * head_k_dim;
        const float bi = beta[(t0 + i) * num_v_heads + hv];
        for (size_t j = 0; j < i; ++j) {
          const float* kj = k + ((t0 + j) * num_k_heads + hk) * head_k_dim;
          double kk = 0.0;
          for (size_t dk = 0; dk < head_k_dim; ++dk) {
            kk += static_cast<double>(ki[dk]) * static_cast<double>(kj[dk]);
          }
          A[i * L + j] = bi * std::exp(G[i] - G[j]) * static_cast<float>(kk);
        }
      }

      // 3. RHS[i, dv] = beta_i * (v_i[dv] - exp(G_i) * (S^T k_i)[dv])
      //    and exact forward substitution solving (I + A) U = RHS
      for (size_t i = 0; i < L; ++i) {
        const float* ki = k + ((t0 + i) * num_k_heads + hk) * head_k_dim;
        const float* vi = v + ((t0 + i) * num_v_heads + hv) * head_v_dim;
        const float bi = beta[(t0 + i) * num_v_heads + hv];
        const float exp_gi = std::exp(G[i]);
        float* ui = U + i * head_v_dim;

        for (size_t dv = 0; dv < head_v_dim; ++dv) {
          double sk = 0.0;
          for (size_t dk = 0; dk < head_k_dim; ++dk) {
            sk += static_cast<double>(S[dk * head_v_dim + dv]) *
                  static_cast<double>(ki[dk]);
          }
          double val = static_cast<double>(bi) *
                       (static_cast<double>(vi[dv]) - static_cast<double>(exp_gi) * sk);
          for (size_t j = 0; j < i; ++j) {
            val -= static_cast<double>(A[i * L + j]) *
                   static_cast<double>(U[j * head_v_dim + dv]);
          }
          ui[dv] = static_cast<float>(val);
        }
      }

      // 4. Chunk outputs: O_i = scale * (exp(G_i) * S^T q_i + sum_{j<=i} exp(G_i - G_j) (q_i . k_j) U_j)
      for (size_t i = 0; i < L; ++i) {
        const float* qi = q + ((t0 + i) * num_k_heads + hk) * head_k_dim;
        const float exp_gi = std::exp(G[i]);
        float* oi = out + ((t0 + i) * num_v_heads + hv) * head_v_dim;

        for (size_t dv = 0; dv < head_v_dim; ++dv) {
          double inter = 0.0;
          for (size_t dk = 0; dk < head_k_dim; ++dk) {
            inter += static_cast<double>(S[dk * head_v_dim + dv]) *
                     static_cast<double>(qi[dk]);
          }
          oi[dv] = exp_gi * static_cast<float>(inter);
        }

        for (size_t j = 0; j <= i; ++j) {
          const float* kj = k + ((t0 + j) * num_k_heads + hk) * head_k_dim;
          double qk = 0.0;
          for (size_t dk = 0; dk < head_k_dim; ++dk) {
            qk += static_cast<double>(qi[dk]) * static_cast<double>(kj[dk]);
          }
          const float m_ij = std::exp(G[i] - G[j]) * static_cast<float>(qk);
          const float* uj = U + j * head_v_dim;
          for (size_t dv = 0; dv < head_v_dim; ++dv) {
            oi[dv] += m_ij * uj[dv];
          }
        }

        for (size_t dv = 0; dv < head_v_dim; ++dv) {
          oi[dv] *= scale;
        }
      }

      // 5. Update state: S = exp(G_{L-1}) * S + sum_{j=0..L-1} exp(G_{L-1} - G_j) * k_j * U_j^T
      const float exp_gl = std::exp(G[L - 1]);
      for (size_t idx = 0; idx < head_k_dim * head_v_dim; ++idx) {
        S[idx] *= exp_gl;
      }
      for (size_t j = 0; j < L; ++j) {
        const float w_j = std::exp(G[L - 1] - G[j]);
        const float* kj = k + ((t0 + j) * num_k_heads + hk) * head_k_dim;
        const float* uj = U + j * head_v_dim;
        for (size_t dk = 0; dk < head_k_dim; ++dk) {
          const float wk = w_j * kj[dk];
          float* s_row = S + dk * head_v_dim;
          for (size_t dv = 0; dv < head_v_dim; ++dv) {
            s_row[dv] += wk * uj[dv];
          }
        }
      }
    }
  }
}

void deltanet_norm_gated(const float* o, const float* ssm_norm, const float* z,
                         float* out, size_t T, size_t num_v_heads,
                         size_t head_v_dim, float eps) noexcept {
  const size_t total_heads = T * num_v_heads;
  for (size_t h = 0; h < total_heads; ++h) {
    const float* oh = o + h * head_v_dim;
    const float* zh = z + h * head_v_dim;
    float* dst = out + h * head_v_dim;
    rms_norm(oh, ssm_norm, dst, head_v_dim, eps);
    for (size_t d = 0; d < head_v_dim; ++d) {
      dst[d] *= silu_f32(zh[d]);
    }
  }
}

size_t deltanet_forward_scratch_floats(size_t T, size_t num_k_heads,
                                       size_t head_k_dim, size_t num_v_heads,
                                       size_t head_v_dim, bool use_chunkwise,
                                       size_t chunk_size) noexcept {
  const size_t k_dim = num_k_heads * head_k_dim;
  const size_t v_dim = num_v_heads * head_v_dim;
  const size_t conv_ch = 2 * k_dim + v_dim;
  const size_t core_scratch =
      use_chunkwise ? deltanet_chunkwise_scratch_floats(chunk_size, head_v_dim)
                    : head_v_dim;
  // qkv_raw, qkv_conv, q, k, v, z, g_d, beta, attn_out, norm_out, core_scratch
  return T * (2 * conv_ch + 2 * k_dim + 4 * v_dim + 2 * num_v_heads) + core_scratch;
}

void deltanet_forward(const float* x, const DeltaNetWeights& w,
                      float* conv_state, size_t& conv_pos, float* ssm_state,
                      float* y_out, float* scratch, size_t T,
                      size_t hidden_size, size_t num_k_heads, size_t head_k_dim,
                      size_t num_v_heads, size_t head_v_dim,
                      size_t conv_kernel, float eps, bool use_chunkwise,
                      size_t chunk_size) noexcept {
  const size_t k_dim = num_k_heads * head_k_dim;
  const size_t v_dim = num_v_heads * head_v_dim;
  const size_t conv_ch = 2 * k_dim + v_dim;

  float* ptr = scratch;
  float* qkv_raw = ptr;   ptr += T * conv_ch;
  float* qkv_conv = ptr;  ptr += T * conv_ch;
  float* q = ptr;         ptr += T * k_dim;
  float* k = ptr;         ptr += T * k_dim;
  float* v = ptr;         ptr += T * v_dim;
  float* z = ptr;         ptr += T * v_dim;
  float* g_d = ptr;       ptr += T * num_v_heads;
  float* beta = ptr;      ptr += T * num_v_heads;
  float* attn_out = ptr;  ptr += T * v_dim;
  float* norm_out = ptr;  ptr += T * v_dim;
  float* core_scratch = ptr;

  // 1. Input projections
  gemm_f32_nt(x, w.w_in_qkv, qkv_raw, T, conv_ch, hidden_size);
  gemm_f32_nt(x, w.w_in_z, z, T, v_dim, hidden_size);
  gemm_f32_nt(x, w.w_in_a, g_d, T, num_v_heads, hidden_size);
  gemm_f32_nt(x, w.w_in_b, beta, T, num_v_heads, hidden_size);

  for (size_t t = 0; t < T; ++t) {
    for (size_t hv = 0; hv < num_v_heads; ++hv) {
      const size_t idx = t * num_v_heads + hv;
      g_d[idx] = softplus_f32(g_d[idx] + w.dt_bias[hv]) * w.ssm_a[hv];
      beta[idx] = sigmoid_f32(beta[idx]);
    }
  }

  // 2. Causal conv1d + SiLU
  causal_conv1d_silu(qkv_raw, w.w_conv, qkv_conv, conv_state, conv_pos, T,
                     conv_ch, conv_kernel);

  // 3. Channel split + per-head L2 norm on Q and K
  for (size_t t = 0; t < T; ++t) {
    const float* row = qkv_conv + t * conv_ch;
    gdn_l2_norm(row, q + t * k_dim, num_k_heads, head_k_dim, eps);
    gdn_l2_norm(row + k_dim, k + t * k_dim, num_k_heads, head_k_dim, eps);
    std::memcpy(v + t * v_dim, row + 2 * k_dim, v_dim * sizeof(float));
  }

  // 4. Recurrent or Chunkwise DeltaNet
  if (use_chunkwise && T > 1) {
    deltanet_chunkwise(q, k, v, g_d, beta, ssm_state, attn_out, core_scratch, T,
                       num_k_heads, head_k_dim, num_v_heads, head_v_dim,
                       chunk_size);
  } else {
    deltanet_recurrent(q, k, v, g_d, beta, ssm_state, attn_out, core_scratch, T,
                       num_k_heads, head_k_dim, num_v_heads, head_v_dim);
  }

  // 5. Gated RMSNorm
  deltanet_norm_gated(attn_out, w.ssm_norm, z, norm_out, T, num_v_heads,
                      head_v_dim, eps);

  // 6. Output projection
  gemm_f32_nt(norm_out, w.w_out, y_out, T, hidden_size, v_dim);
}

}  // namespace arcjet::cpu
