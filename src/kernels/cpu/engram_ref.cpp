#include "arcjet/cpu_ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace arcjet::cpu {

void engram_build_context(const uint32_t* tokens, size_t pos,
                          uint32_t eos_token_id, uint32_t* ctx_out,
                          size_t ngram_size) noexcept {
  if (ngram_size == 0) return;
  ctx_out[0] = tokens[pos];
  bool hit_eos = false;
  for (size_t j = 1; j < ngram_size; ++j) {
    if (hit_eos || pos < j || tokens[pos - j] == eos_token_id) {
      ctx_out[j] = eos_token_id;
      hit_eos = true;
    } else {
      ctx_out[j] = tokens[pos - j];
    }
  }
}

void engram_hash_heads(const uint32_t* ctx, const uint64_t* multipliers,
                       const uint64_t* head_vocab_sizes,
                       const uint64_t* head_offsets, uint64_t* row_ids_out,
                       size_t ngram_size, size_t heads_per_ngram) noexcept {
  for (size_t n = 2; n <= ngram_size; ++n) {
    uint64_t mixed = 0;
    for (size_t j = 0; j < n; ++j) {
      mixed ^= static_cast<uint64_t>(ctx[j]) * multipliers[j];
    }
    const size_t base_head = (n - 2) * heads_per_ngram;
    for (size_t h_local = 0; h_local < heads_per_ngram; ++h_local) {
      const size_t h = base_head + h_local;
      row_ids_out[h] = (mixed % head_vocab_sizes[h]) + head_offsets[h];
    }
  }
}

bool engram_gather_rows(ArcjetDType row_dtype, const uint8_t* table_data,
                        size_t row_byte_stride, size_t row_dim,
                        const uint64_t* row_ids, size_t total_heads,
                        float* emb_out) noexcept {
  for (size_t h = 0; h < total_heads; ++h) {
    const uint8_t* row_ptr = table_data + row_ids[h] * row_byte_stride;
    if (!dequant_engram_row(row_dtype, row_ptr, emb_out + h * row_dim, row_dim)) {
      return false;
    }
  }
  return true;
}

void engram_apply(float* res_hc, const float* emb, const float* w_ple_key,
                  const float* w_ple_value, const float* w_norm_key,
                  const float* w_norm_query, const float* w_norm_conv,
                  const float* w_conv, float* conv_state, size_t& conv_pos,
                  float* scratch, size_t T, size_t hc_count, size_t hidden_size,
                  size_t ple_embed_dim, size_t kernel_size, size_t dilation,
                  float eps) noexcept {
  const size_t flat_dim = hc_count * hidden_size;
  const size_t hist_len = (kernel_size > 1) ? (kernel_size - 1) * dilation : 0;
  const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(hidden_size));

  float* key = scratch;
  float* key_n = key + flat_dim;
  float* query_n = key_n + flat_dim;
  float* gated = query_n + flat_dim;
  float* normed = gated + flat_dim;
  float* value = normed + flat_dim;

  for (size_t t = 0; t < T; ++t) {
    float* hidden_t = res_hc + t * flat_dim;
    const float* emb_t = emb + t * ple_embed_dim;

    gemv_f32_nt(emb_t, w_ple_key, key, flat_dim, ple_embed_dim);
    gemv_f32_nt(emb_t, w_ple_value, value, hidden_size, ple_embed_dim);

    grouped_rms_norm(key, w_norm_key, key_n, hc_count, hidden_size, eps);
    grouped_rms_norm(hidden_t, w_norm_query, query_n, hc_count, hidden_size, eps);

    // Per-stream signed-sqrt sigmoid gate
    for (size_t s = 0; s < hc_count; ++s) {
      double dot = 0.0;
      const float* kn = key_n + s * hidden_size;
      const float* qn = query_n + s * hidden_size;
      for (size_t d = 0; d < hidden_size; ++d) {
        dot += static_cast<double>(kn[d]) * static_cast<double>(qn[d]);
      }
      const float s_val = static_cast<float>(dot) * inv_sqrt_d;
      const float sgn = (s_val > 0.0f) ? 1.0f : ((s_val < 0.0f) ? -1.0f : 0.0f);
      const float g = sigmoid_f32(sgn * std::sqrt(std::max(std::fabs(s_val), 1e-6f)));
      float* dst = gated + s * hidden_size;
      for (size_t d = 0; d < hidden_size; ++d) {
        dst[d] = value[d] * g;
      }
    }

    // Grouped RMSNorm + depthwise causal dilated conv1d + SiLU + residual add
    // Tap order: GGUF/PyTorch [oldest..newest] (wc[0] = t-(K-1)*d, wc[K-1] = current t).
    grouped_rms_norm(gated, w_norm_conv, normed, hc_count, hidden_size, eps);

    for (size_t c = 0; c < flat_dim; ++c) {
      const float* wc = w_conv + c * kernel_size;
      float acc = wc[kernel_size - 1] * normed[c];
      for (size_t k = 0; k + 1 < kernel_size; ++k) {
        const size_t lag = (kernel_size - 1 - k) * dilation;
        const size_t slot = (conv_pos + hist_len - lag) % hist_len;
        acc += wc[k] * conv_state[slot * flat_dim + c];
      }
      hidden_t[c] = hidden_t[c] + gated[c] + silu_f32(acc);
    }

    if (hist_len > 0) {
      std::memcpy(conv_state + conv_pos * flat_dim, normed, flat_dim * sizeof(float));
      conv_pos = (conv_pos + 1) % hist_len;
    }
  }
}

}  // namespace arcjet::cpu
