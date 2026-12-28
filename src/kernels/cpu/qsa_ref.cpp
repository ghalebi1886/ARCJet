#include "arcjet/cpu_ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace arcjet::cpu {

void apply_partial_mrope_interleaved(
    float* x, size_t num_heads, size_t head_dim, size_t rotary_dim,
    uint32_t pos_t, uint32_t pos_h, uint32_t pos_w, float rope_theta,
    const std::array<uint32_t, 3>& mrope_section) noexcept {
  const size_t n_pairs = rotary_dim / 2;
  const double inv_rot = -2.0 / static_cast<double>(rotary_dim);
  const double theta_d = static_cast<double>(rope_theta);

  for (size_t j = 0; j < n_pairs; ++j) {
    uint32_t pos = pos_t;
    if ((j % 3) == 1 && j < 3 * static_cast<size_t>(mrope_section[1])) {
      pos = pos_h;
    } else if ((j % 3) == 2 && j < 3 * static_cast<size_t>(mrope_section[2])) {
      pos = pos_w;
    }
    const double freq = std::pow(theta_d, static_cast<double>(j) * inv_rot);
    const double angle = static_cast<double>(pos) * freq;
    const float c = static_cast<float>(std::cos(angle));
    const float s = static_cast<float>(std::sin(angle));

    for (size_t h = 0; h < num_heads; ++h) {
      float* xh = x + h * head_dim;
      // NeoX half-split 2D rotation pairing (j, j + rotary_dim/2) matching
      // GGML_ROPE_TYPE_IMROPE / HF rotate_half, with interleaved (T, H, W) axes.
      const float x0 = xh[j];
      const float x1 = xh[j + n_pairs];
      xh[j] = x0 * c - x1 * s;
      xh[j + n_pairs] = x0 * s + x1 * c;
    }
  }
}

size_t qsa_indexer_select(const float* q_idx, const float* k_pool_cache,
                          size_t indexer_n_heads, size_t indexer_head_dim,
                          size_t seq_len, uint32_t query_pos,
                          size_t kpool, size_t indexer_budget,
                          float* scores_scratch, uint32_t* idx_scratch,
                          uint8_t* visible_mask) noexcept {
  std::memset(visible_mask, 0, seq_len);
  const size_t n_pool = seq_len / kpool;
  const size_t max_top_pools = indexer_budget / kpool;
  const float scale = 1.0f / std::sqrt(static_cast<float>(indexer_head_dim));
  const float neg_inf_fp16 = fp16_to_fp32(0xFC00u);  // -inf in fp16

  if (n_pool > 0) {
    for (size_t b = 0; b < n_pool; ++b) {
      const bool causal = (b * kpool <= static_cast<size_t>(query_pos));
      if (!causal) {
        scores_scratch[b] = neg_inf_fp16;
      } else {
        const float* kb = k_pool_cache + b * indexer_head_dim;
        float acc = 0.0f;
        for (size_t h = 0; h < indexer_n_heads; ++h) {
          const float* qh = q_idx + h * indexer_head_dim;
          double dot = 0.0;
          for (size_t d = 0; d < indexer_head_dim; ++d) {
            dot += static_cast<double>(qh[d]) * static_cast<double>(kb[d]);
          }
          if (dot > 0.0) {
            acc += static_cast<float>(dot) * scale;
          }
        }
        scores_scratch[b] = acc;
      }
      idx_scratch[b] = static_cast<uint32_t>(b);
    }

    const size_t n_top = std::min(n_pool, max_top_pools);
    if (n_top < n_pool) {
      std::partial_sort(idx_scratch, idx_scratch + n_top, idx_scratch + n_pool,
                        [scores_scratch](uint32_t a, uint32_t b) {
                          if (scores_scratch[a] != scores_scratch[b]) {
                            return scores_scratch[a] > scores_scratch[b];
                          }
                          return a < b;
                        });
    }

    for (size_t i = 0; i < n_top; ++i) {
      const size_t b = idx_scratch[i];
      if (b * kpool > static_cast<size_t>(query_pos)) continue;
      for (size_t r = 0; r < kpool; ++r) {
        const size_t p = b * kpool + r;
        if (p < seq_len && p <= static_cast<size_t>(query_pos)) {
          visible_mask[p] = 1;
        }
      }
    }
  }

  // Always include incomplete tail tokens [n_pool * kpool .. seq_len - 1] that are causal
  for (size_t p = n_pool * kpool; p < seq_len; ++p) {
    if (p <= static_cast<size_t>(query_pos)) {
      visible_mask[p] = 1;
    }
  }

  size_t count = 0;
  for (size_t p = 0; p < seq_len; ++p) {
    count += visible_mask[p];
  }
  return count;
}

size_t qsa_forward_scratch_floats(size_t T, size_t max_seq_len,
                                  size_t num_q_heads, size_t num_kv_heads,
                                  size_t head_dim, size_t indexer_n_heads,
                                  size_t indexer_head_dim,
                                  size_t kpool) noexcept {
  const size_t q_dim = num_q_heads * head_dim;
  const size_t kv_dim = num_kv_heads * head_dim;
  const size_t idx_q_dim = indexer_n_heads * indexer_head_dim;
  const size_t max_pools = (max_seq_len / kpool) + 1;
  // q_gate_raw (T*2*q_dim), q (T*q_dim), gate (T*q_dim), k (T*kv_dim), v (T*kv_dim),
  // idx_q (T*idx_q_dim), attn_out (T*q_dim), attn_scores (max_seq_len),
  // idx_scores (max_pools), pool_mean (indexer_head_dim)
  return T * (5 * q_dim + 2 * kv_dim + idx_q_dim) + max_seq_len + max_pools +
         indexer_head_dim;
}

void qsa_forward(const float* x, const QsaWeights& w, QsaCache& cache,
                 float* y_out, float* float_scratch, uint32_t* idx_scratch,
                 uint8_t* mask_scratch, size_t T, size_t hidden_size,
                 size_t num_q_heads, size_t num_kv_heads, size_t head_dim,
                 size_t rotary_dim, float rope_theta,
                 const std::array<uint32_t, 3>& mrope_section,
                 size_t indexer_n_heads, size_t indexer_head_dim,
                 size_t kpool, size_t indexer_budget, float eps) noexcept {
  const size_t q_dim = num_q_heads * head_dim;
  const size_t kv_dim = num_kv_heads * head_dim;
  const size_t idx_q_dim = indexer_n_heads * indexer_head_dim;
  const size_t pos0 = cache.seq_len;
  const size_t new_seq_len = pos0 + T;
  const size_t max_pools = (new_seq_len / kpool) + 1;

  float* ptr = float_scratch;
  float* q_gate_raw = ptr;   ptr += T * 2 * q_dim;
  float* q = ptr;            ptr += T * q_dim;
  float* gate = ptr;         ptr += T * q_dim;
  float* k = ptr;            ptr += T * kv_dim;
  float* v = ptr;            ptr += T * kv_dim;
  float* idx_q = ptr;        ptr += T * idx_q_dim;
  float* attn_out = ptr;     ptr += T * q_dim;
  float* attn_scores = ptr;  ptr += new_seq_len;
  float* idx_scores = ptr;   ptr += max_pools;
  float* pool_mean = ptr;

  // 1. Projections
  gemm_f32_nt(x, w.wq, q_gate_raw, T, 2 * q_dim, hidden_size);
  gemm_f32_nt(x, w.wk, k, T, kv_dim, hidden_size);
  gemm_f32_nt(x, w.wv, v, T, kv_dim, hidden_size);
  gemm_f32_nt(x, w.index_q_proj, idx_q, T, idx_q_dim, hidden_size);

  // 2. Interleaved [Q | gate] split, Q/K RMSNorm, partial M-RoPE, KV & Indexer cache append
  for (size_t t = 0; t < T; ++t) {
    const uint32_t pos = static_cast<uint32_t>(pos0 + t);

    // Split interleaved [Q_h | gate_h] per head
    const float* qg_t = q_gate_raw + t * 2 * q_dim;
    float* q_t = q + t * q_dim;
    float* g_t = gate + t * q_dim;
    for (size_t h = 0; h < num_q_heads; ++h) {
      const float* src_q = qg_t + h * 2 * head_dim;
      const float* src_g = src_q + head_dim;
      rms_norm(src_q, w.q_norm, q_t + h * head_dim, head_dim, eps);
      std::memcpy(g_t + h * head_dim, src_g, head_dim * sizeof(float));
    }
    apply_partial_mrope_interleaved(q_t, num_q_heads, head_dim, rotary_dim,
                                    pos, pos, pos, rope_theta, mrope_section);

    // K RMSNorm + partial M-RoPE + append to KV cache
    float* k_t = k + t * kv_dim;
    float* k_dst = cache.k_cache + (pos0 + t) * kv_dim;
    for (size_t h = 0; h < num_kv_heads; ++h) {
      rms_norm(k_t + h * head_dim, w.k_norm, k_dst + h * head_dim, head_dim, eps);
    }
    apply_partial_mrope_interleaved(k_dst, num_kv_heads, head_dim, rotary_dim,
                                    pos, pos, pos, rope_theta, mrope_section);
    std::memcpy(cache.v_cache + (pos0 + t) * kv_dim, v + t * kv_dim,
                kv_dim * sizeof(float));

    // Indexer Q norm + M-RoPE
    float* iq_t = idx_q + t * idx_q_dim;
    for (size_t h = 0; h < indexer_n_heads; ++h) {
      rms_norm(iq_t + h * indexer_head_dim, w.index_q_norm,
               iq_t + h * indexer_head_dim, indexer_head_dim, eps);
    }
    const size_t idx_rot = std::min(rotary_dim, indexer_head_dim);
    apply_partial_mrope_interleaved(iq_t, indexer_n_heads, indexer_head_dim,
                                    idx_rot, pos, pos, pos, rope_theta,
                                    mrope_section);

    // Indexer K raw append + complete 4-token block pooling
    float* ik_raw_dst = cache.idx_k_raw + (pos0 + t) * indexer_head_dim;
    gemv_f32_nt(x + t * hidden_size, w.index_k_proj, ik_raw_dst,
                indexer_head_dim, hidden_size);

    if (((pos0 + t + 1) % kpool) == 0) {
      const size_t b = (pos0 + t + 1) / kpool - 1;
      const float inv_kpool = 1.0f / static_cast<float>(kpool);
      std::memset(pool_mean, 0, indexer_head_dim * sizeof(float));
      for (size_t r = 0; r < kpool; ++r) {
        const float* raw_r = cache.idx_k_raw + (b * kpool + r) * indexer_head_dim;
        for (size_t d = 0; d < indexer_head_dim; ++d) {
          pool_mean[d] += raw_r[d];
        }
      }
      for (size_t d = 0; d < indexer_head_dim; ++d) {
        pool_mean[d] *= inv_kpool;
      }
      float* kp_dst = cache.idx_k_pool + b * indexer_head_dim;
      rms_norm(pool_mean, w.index_k_norm, kp_dst, indexer_head_dim, eps);
      const uint32_t block_pos = static_cast<uint32_t>(b * kpool);
      apply_partial_mrope_interleaved(kp_dst, 1, indexer_head_dim, idx_rot,
                                      block_pos, block_pos, block_pos,
                                      rope_theta, mrope_section);
    }
  }

  cache.seq_len = new_seq_len;

  // 3. QSA Indexer selection + GQA causal attention + sigmoid output gate
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  const size_t gqa_group = num_q_heads / num_kv_heads;

  for (size_t t = 0; t < T; ++t) {
    const uint32_t query_pos = static_cast<uint32_t>(pos0 + t);
    const size_t visible_seq_len = pos0 + t + 1;

    qsa_indexer_select(idx_q + t * idx_q_dim, cache.idx_k_pool,
                       indexer_n_heads, indexer_head_dim, visible_seq_len,
                       query_pos, kpool, indexer_budget, idx_scores,
                       idx_scratch, mask_scratch);

    const float* q_t = q + t * q_dim;
    const float* g_t = gate + t * q_dim;
    float* o_t = attn_out + t * q_dim;

    for (size_t h = 0; h < num_q_heads; ++h) {
      const size_t h_kv = h / gqa_group;
      const float* qh = q_t + h * head_dim;
      const float* gh = g_t + h * head_dim;
      float* oh = o_t + h * head_dim;

      float max_score = -std::numeric_limits<float>::infinity();
      for (size_t p = 0; p < visible_seq_len; ++p) {
        if (!mask_scratch[p]) {
          attn_scores[p] = -std::numeric_limits<float>::infinity();
          continue;
        }
        const float* kh = cache.k_cache + p * kv_dim + h_kv * head_dim;
        double dot = 0.0;
        for (size_t d = 0; d < head_dim; ++d) {
          dot += static_cast<double>(qh[d]) * static_cast<double>(kh[d]);
        }
        const float sc = static_cast<float>(dot) * attn_scale;
        attn_scores[p] = sc;
        if (sc > max_score) max_score = sc;
      }

      double sum_exp = 0.0;
      for (size_t p = 0; p < visible_seq_len; ++p) {
        if (!mask_scratch[p]) {
          attn_scores[p] = 0.0f;
        } else {
          const float e = std::exp(attn_scores[p] - max_score);
          attn_scores[p] = e;
          sum_exp += static_cast<double>(e);
        }
      }

      const float inv_sum = (sum_exp > 0.0) ? static_cast<float>(1.0 / sum_exp) : 0.0f;
      std::memset(oh, 0, head_dim * sizeof(float));
      for (size_t p = 0; p < visible_seq_len; ++p) {
        if (!mask_scratch[p]) continue;
        const float prob = attn_scores[p] * inv_sum;
        const float* vh = cache.v_cache + p * kv_dim + h_kv * head_dim;
        for (size_t d = 0; d < head_dim; ++d) {
          oh[d] += prob * vh[d];
        }
      }

      // Sigmoid output gate applied BEFORE wo
      for (size_t d = 0; d < head_dim; ++d) {
        oh[d] *= sigmoid_f32(gh[d]);
      }
    }
  }

  // 4. Output projection wo
  gemm_f32_nt(attn_out, w.wo, y_out, T, hidden_size, q_dim);
}

}  // namespace arcjet::cpu
