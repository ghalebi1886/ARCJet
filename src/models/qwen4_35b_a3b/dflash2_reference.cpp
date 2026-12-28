#include "dflash2_reference.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace arcjet::models::qwen4 {

namespace {

void matmul_rows(const float* x,
                 uint32_t rows,
                 const float* w,
                 uint32_t out_dim,
                 uint32_t in_dim,
                 float* y) {
  for (uint32_t r = 0u; r < rows; ++r) {
    const float* xr = x + static_cast<size_t>(r) * in_dim;
    float* yr = y + static_cast<size_t>(r) * out_dim;
    for (uint32_t o = 0u; o < out_dim; ++o) {
      const float* wr = w + static_cast<size_t>(o) * in_dim;
      double acc = 0.0;
      for (uint32_t i = 0u; i < in_dim; ++i) {
        acc += static_cast<double>(wr[i]) * static_cast<double>(xr[i]);
      }
      yr[o] = static_cast<float>(acc);
    }
  }
}

class Lcg {
 public:
  explicit Lcg(uint64_t seed) : state_(seed == 0ULL ? 88172645463325252ULL : seed) {}
  uint32_t next_u32() noexcept {
    state_ = state_ * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<uint32_t>(state_ >> 32);
  }
  float uniform_signed() noexcept {
    const float u = static_cast<float>(next_u32() & 0xFFFFFFu) / 16777216.0f;
    return u * 2.0f - 1.0f;
  }

 private:
  uint64_t state_;
};

std::vector<float> make_vec(Lcg& lcg, size_t n, float scale, float offset = 0.0f) {
  std::vector<float> v(n);
  for (auto& x : v) x = offset + lcg.uniform_signed() * scale;
  return v;
}

bool dims_ok(const Dflash2RefDims& d) noexcept {
  if (d.hidden_size == 0u || d.intermediate_size == 0u || d.num_hidden_layers == 0u) return false;
  if (d.num_attention_heads == 0u || d.num_key_value_heads == 0u || d.head_dim < 2u) return false;
  if (d.head_dim % 2u != 0u) return false;
  if (d.num_attention_heads % d.num_key_value_heads != 0u) return false;
  if (d.vocab_size == 0u || d.block_size < 2u) return false;
  if (d.conv_kernel_size == 0u || d.conv_group_size == 0u) return false;
  if (d.hidden_size % d.conv_group_size != 0u) return false;
  if (d.selector_rank == 0u || d.selector_top_k == 0u) return false;
  if (d.mask_token_id >= d.vocab_size) return false;
  return true;
}

bool weights_ok(const Dflash2RefDims& d, const Dflash2RefWeights& w) {
  if (!dims_ok(d)) return false;
  const size_t H = d.hidden_size;
  const size_t FF = d.intermediate_size;
  const size_t q_dim = d.q_dim();
  const size_t kv_dim = d.kv_dim();
  const size_t K = d.conv_kernel_size;
  const size_t G = d.conv_num_groups();
  const size_t R = d.selector_rank;
  const size_t V = d.vocab_size;
  if (w.fc.size() != H * kDflash2RefTapCount * H) return false;
  if (w.hidden_norm.size() != H || w.norm.size() != H) return false;
  if (w.layers.size() != d.num_hidden_layers) return false;
  if (w.selector_proj.size() != R * H) return false;
  if (w.predecessor_codebook.size() != V * R || w.successor_codebook.size() != V * R) return false;
  if (w.target_embed.size() != V * H || w.target_lm_head.size() != V * H) return false;
  for (const auto& l : w.layers) {
    if (l.input_layernorm.size() != H || l.post_attention_layernorm.size() != H) return false;
    if (l.q_proj.size() != q_dim * H || l.k_proj.size() != kv_dim * H ||
        l.v_proj.size() != kv_dim * H || l.o_proj.size() != H * q_dim) {
      return false;
    }
    if (l.q_norm.size() != d.head_dim || l.k_norm.size() != d.head_dim) return false;
    if (l.gate_proj.size() != FF * H || l.up_proj.size() != FF * H ||
        l.down_proj.size() != H * FF) {
      return false;
    }
    if (l.attention_conv_base.size() != 2u * K * H ||
        l.attention_conv_proj.size() != 2u * K * G * H ||
        l.mlp_conv_base.size() != 2u * K * H || l.mlp_conv_proj.size() != 2u * K * G * H) {
      return false;
    }
  }
  return true;
}

}  // namespace

Dflash2RefWeights make_dflash2_ref_weights(const Dflash2RefDims& dims,
                                           uint32_t seed,
                                           bool identity_conv) {
  Dflash2RefWeights w;
  Lcg lcg(static_cast<uint64_t>(seed) * 0x9E3779B97F4A7C15ULL + 0x1234567ULL);
  const size_t H = dims.hidden_size;
  const size_t FF = dims.intermediate_size;
  const size_t q_dim = dims.q_dim();
  const size_t kv_dim = dims.kv_dim();
  const size_t K = dims.conv_kernel_size;
  const size_t G = dims.conv_num_groups();
  const size_t R = dims.selector_rank;
  const size_t V = dims.vocab_size;

  w.fc = make_vec(lcg, H * kDflash2RefTapCount * H, 0.25f);
  w.hidden_norm = make_vec(lcg, H, 0.1f, 1.0f);
  w.norm = make_vec(lcg, H, 0.1f, 1.0f);
  w.selector_proj = make_vec(lcg, R * H, 0.35f);
  w.predecessor_codebook = make_vec(lcg, V * R, 0.25f);
  w.successor_codebook = make_vec(lcg, V * R, 0.25f);
  w.target_embed = make_vec(lcg, V * H, 0.4f);
  w.target_lm_head = make_vec(lcg, V * H, 0.35f);

  w.layers.resize(dims.num_hidden_layers);
  for (auto& l : w.layers) {
    l.input_layernorm = make_vec(lcg, H, 0.1f, 1.0f);
    l.post_attention_layernorm = make_vec(lcg, H, 0.1f, 1.0f);
    l.q_proj = make_vec(lcg, q_dim * H, 0.3f);
    l.k_proj = make_vec(lcg, kv_dim * H, 0.3f);
    l.v_proj = make_vec(lcg, kv_dim * H, 0.3f);
    l.o_proj = make_vec(lcg, H * q_dim, 0.3f);
    l.q_norm = make_vec(lcg, dims.head_dim, 0.1f, 1.0f);
    l.k_norm = make_vec(lcg, dims.head_dim, 0.1f, 1.0f);
    l.gate_proj = make_vec(lcg, FF * H, 0.3f);
    l.up_proj = make_vec(lcg, FF * H, 0.3f);
    l.down_proj = make_vec(lcg, H * FF, 0.25f);
    if (identity_conv) {
      l.attention_conv_base.assign(2u * K * H, 0.0f);
      l.mlp_conv_base.assign(2u * K * H, 0.0f);
      for (size_t h = 0u; h < H; ++h) {
        l.attention_conv_base[h] = 1.0f;              // side 0, tap 0
        l.attention_conv_base[K * H + h] = 1.0f;      // side 1, tap 0
        l.mlp_conv_base[h] = 1.0f;
        l.mlp_conv_base[K * H + h] = 1.0f;
      }
      l.attention_conv_proj.assign(2u * K * G * H, 0.0f);
      l.mlp_conv_proj.assign(2u * K * G * H, 0.0f);
    } else {
      l.attention_conv_base.assign(2u * K * H, 0.0f);
      l.mlp_conv_base.assign(2u * K * H, 0.0f);
      for (size_t side = 0u; side < 2u; ++side) {
        for (size_t tap = 0u; tap < K; ++tap) {
          for (size_t h = 0u; h < H; ++h) {
            const float noise = lcg.uniform_signed() * 0.1f;
            l.attention_conv_base[(side * K + tap) * H + h] = noise + ((tap == 0u) ? 1.0f : 0.0f);
            l.mlp_conv_base[(side * K + tap) * H + h] = noise + ((tap == 0u) ? 1.0f : 0.0f);
          }
        }
      }
      l.attention_conv_proj = make_vec(lcg, 2u * K * G * H, 0.05f);
      l.mlp_conv_proj = make_vec(lcg, 2u * K * G * H, 0.05f);
    }
  }
  return w;
}

void dflash2_ref_rmsnorm(const float* x,
                         const float* weight,
                         uint32_t rows,
                         uint32_t dim,
                         float eps,
                         float* out) {
  if (x == nullptr || weight == nullptr || out == nullptr || dim == 0u) return;
  for (uint32_t r = 0u; r < rows; ++r) {
    const float* xr = x + static_cast<size_t>(r) * dim;
    float* yr = out + static_cast<size_t>(r) * dim;
    double ss = 0.0;
    for (uint32_t d = 0u; d < dim; ++d) ss += static_cast<double>(xr[d]) * static_cast<double>(xr[d]);
    const float inv =
        1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(dim)) + eps);
    for (uint32_t d = 0u; d < dim; ++d) {
      yr[d] = static_cast<float>(static_cast<double>(xr[d]) * inv * static_cast<double>(weight[d]));
    }
  }
}

void dflash2_ref_rope_neox_row(const float* in,
                               uint32_t num_heads,
                               uint32_t head_dim,
                               uint32_t position,
                               double theta,
                               float* out) {
  if (in == nullptr || out == nullptr || num_heads == 0u || head_dim < 2u) return;
  const uint32_t half = head_dim / 2u;
  for (uint32_t h = 0u; h < num_heads; ++h) {
    const float* x = in + static_cast<size_t>(h) * head_dim;
    float* y = out + static_cast<size_t>(h) * head_dim;
    for (uint32_t i = 0u; i < half; ++i) {
      const double freq =
          1.0 / std::pow(theta, (2.0 * static_cast<double>(i)) / static_cast<double>(head_dim));
      const double angle = static_cast<double>(position) * freq;
      const double c = std::cos(angle);
      const double s = std::sin(angle);
      const double a = static_cast<double>(x[i]);
      const double b = static_cast<double>(x[i + half]);
      y[i] = static_cast<float>(a * c - b * s);
      y[i + half] = static_cast<float>(b * c + a * s);
    }
    if (head_dim % 2u != 0u) y[head_dim - 1u] = x[head_dim - 1u];
  }
}

void dflash2_ref_project_conv_deltas(const float* x_norm,
                                     uint32_t rows,
                                     uint32_t hidden_size,
                                     const float* conv_proj_weight,
                                     uint32_t kernel,
                                     uint32_t groups,
                                     float* out_deltas) {
  if (x_norm == nullptr || conv_proj_weight == nullptr || out_deltas == nullptr ||
      hidden_size == 0u || kernel == 0u || groups == 0u) {
    return;
  }
  const uint32_t proj_rows = 2u * kernel * groups;
  matmul_rows(x_norm, rows, conv_proj_weight, proj_rows, hidden_size, out_deltas);
}

void dflash2_ref_grouped_conv_side(const float* x,
                                   uint32_t rows,
                                   uint32_t hidden_size,
                                   uint32_t kernel,
                                   uint32_t group_size,
                                   uint32_t side,
                                   const float* base_kernel,
                                   const float* deltas,
                                   float* out) {
  if (x == nullptr || base_kernel == nullptr || deltas == nullptr || out == nullptr ||
      hidden_size == 0u || kernel == 0u || group_size == 0u || side > 1u) {
    return;
  }
  const uint32_t groups = hidden_size / group_size;
  const uint32_t row_delta = 2u * kernel * groups;
  std::fill(out, out + static_cast<size_t>(rows) * hidden_size, 0.0f);
  for (uint32_t p = 0u; p < rows; ++p) {
    float* orow = out + static_cast<size_t>(p) * hidden_size;
    for (uint32_t t = 0u; t < kernel && t <= p; ++t) {
      const float* xr = x + static_cast<size_t>(p - t) * hidden_size;
      const size_t base_off = static_cast<size_t>(side * kernel + t) * hidden_size;
      const size_t delta_off =
          static_cast<size_t>(p) * row_delta + static_cast<size_t>(side * kernel + t) * groups;
      for (uint32_t h = 0u; h < hidden_size; ++h) {
        const uint32_t g = h / group_size;
        const float coeff = base_kernel[base_off + h] + deltas[delta_off + g];
        orow[h] += coeff * xr[h];
      }
    }
  }
}

uint32_t dflash2_ref_selector_pick(uint32_t predecessor,
                                   const float* hidden_proj,
                                   const uint32_t* candidate_ids,
                                   const float* candidate_logits,
                                   uint32_t num_candidates,
                                   const float* predecessor_codebook,
                                   const float* successor_codebook,
                                   uint32_t vocab_size,
                                   uint32_t rank,
                                   float* out_score) {
  if (hidden_proj == nullptr || candidate_ids == nullptr || candidate_logits == nullptr ||
      predecessor_codebook == nullptr || successor_codebook == nullptr || num_candidates == 0u ||
      rank == 0u || predecessor >= vocab_size) {
    return UINT32_MAX;
  }
  const float* pred = predecessor_codebook + static_cast<size_t>(predecessor) * rank;
  uint32_t best = UINT32_MAX;
  float best_score = -std::numeric_limits<float>::infinity();
  bool have = false;
  for (uint32_t i = 0u; i < num_candidates; ++i) {
    const uint32_t b = candidate_ids[i];
    if (b >= vocab_size) continue;
    const float* succ = successor_codebook + static_cast<size_t>(b) * rank;
    double interaction = 0.0;
    for (uint32_t r = 0u; r < rank; ++r) {
      interaction += static_cast<double>(pred[r]) * static_cast<double>(hidden_proj[r]) *
                     static_cast<double>(succ[r]);
    }
    const float score = candidate_logits[i] + static_cast<float>(interaction);
    if (!have || score > best_score || (score == best_score && b < best)) {
      have = true;
      best = b;
      best_score = score;
    }
  }
  if (!have) return UINT32_MAX;
  if (out_score != nullptr) *out_score = best_score;
  return best;
}

Dflash2RefDrafter::Dflash2RefDrafter(const Dflash2RefDims& dims, const Dflash2RefWeights& weights)
    : dims_(dims), weights_(&weights) {
  valid_ = weights_ok(dims_, weights);
  if (dims_.sliding_window > 0xFFFFFFFFu - dims_.block_size) {
    valid_ = false;
  }
  ring_capacity_ = dims_.sliding_window + dims_.block_size;
  if (ring_capacity_ == 0u) ring_capacity_ = 1u;
  if (!valid_) return;
  kv_.resize(dims_.num_hidden_layers);
  for (auto& l : kv_) {
    l.k.assign(static_cast<size_t>(ring_capacity_) * dims_.kv_dim(), 0.0f);
    l.v.assign(static_cast<size_t>(ring_capacity_) * dims_.kv_dim(), 0.0f);
  }
  ring_pos_.assign(ring_capacity_, 0u);
  ring_valid_.assign(ring_capacity_, 0u);
}

void Dflash2RefDrafter::reset() {
  ring_next_ = 0u;
  ring_rows_ = 0u;
  context_len_ = 0u;
  std::fill(ring_pos_.begin(), ring_pos_.end(), 0u);
  std::fill(ring_valid_.begin(), ring_valid_.end(), 0u);
}

bool Dflash2RefDrafter::append_context(const float* taps_concat,
                                       uint32_t rows,
                                       const uint32_t* positions) {
  if (!valid_) return false;
  if (rows == 0u) return true;
  if (taps_concat == nullptr) return false;
  const uint32_t H = dims_.hidden_size;
  const uint32_t kv_dim = dims_.kv_dim();
  const uint32_t head_dim = dims_.head_dim;
  const uint32_t taps_dim = dims_.taps_concat_dim();
  std::vector<float> hidden_pre(H);
  std::vector<float> normed(H);
  std::vector<float> krow(kv_dim);
  std::vector<float> vrow(kv_dim);
  std::vector<float> khead(head_dim);
  std::vector<float> krot(head_dim);

  for (uint32_t r = 0u; r < rows; ++r) {
    const float* taps = taps_concat + static_cast<size_t>(r) * taps_dim;
    matmul_rows(taps, 1u, weights_->fc.data(), H, taps_dim, hidden_pre.data());
    dflash2_ref_rmsnorm(hidden_pre.data(), weights_->hidden_norm.data(), 1u, H, dims_.rms_norm_eps,
                        normed.data());
    const uint32_t pos = (positions != nullptr) ? positions[r] : (context_len_ + r);
    const uint32_t slot = (ring_next_ + r) % ring_capacity_;
    for (uint32_t l = 0u; l < dims_.num_hidden_layers; ++l) {
      const auto& lw = weights_->layers[l];
      matmul_rows(normed.data(), 1u, lw.k_proj.data(), kv_dim, H, krow.data());
      matmul_rows(normed.data(), 1u, lw.v_proj.data(), kv_dim, H, vrow.data());
      float* kdst = kv_[l].k.data() + static_cast<size_t>(slot) * kv_dim;
      float* vdst = kv_[l].v.data() + static_cast<size_t>(slot) * kv_dim;
      for (uint32_t h = 0u; h < dims_.num_key_value_heads; ++h) {
        dflash2_ref_rmsnorm(krow.data() + static_cast<size_t>(h) * head_dim, lw.k_norm.data(), 1u,
                            head_dim, dims_.rms_norm_eps, khead.data());
        dflash2_ref_rope_neox_row(khead.data(), 1u, head_dim, pos, dims_.rope_theta, krot.data());
        std::copy(krot.begin(), krot.end(), kdst + static_cast<size_t>(h) * head_dim);
      }
      std::copy(vrow.begin(), vrow.end(), vdst);
    }
    ring_pos_[slot] = pos;
    ring_valid_[slot] = 1u;
  }
  ring_next_ = (ring_next_ + rows) % ring_capacity_;
  ring_rows_ = std::min<uint32_t>(ring_rows_ + rows, ring_capacity_);
  if (positions != nullptr) {
    uint32_t max_pos = positions[0];
    for (uint32_t r = 1u; r < rows; ++r) {
      if (positions[r] > max_pos) max_pos = positions[r];
    }
    if (max_pos + 1u > context_len_) context_len_ = max_pos + 1u;
  } else {
    context_len_ += rows;
  }
  return true;
}

uint32_t Dflash2RefDrafter::propose_block(uint32_t anchor_token,
                                          uint32_t anchor_position,
                                          uint32_t max_drafts,
                                          uint32_t* out_tokens) const {
  if (!valid_ || out_tokens == nullptr || max_drafts == 0u) return 0u;
  if (anchor_token >= dims_.vocab_size) return 0u;
  const uint32_t B = dims_.block_size;
  const uint32_t H = dims_.hidden_size;
  const uint32_t FF = dims_.intermediate_size;
  const uint32_t q_dim = dims_.q_dim();
  const uint32_t kv_dim = dims_.kv_dim();
  const uint32_t head_dim = dims_.head_dim;
  const uint32_t K = dims_.conv_kernel_size;
  const uint32_t G = dims_.conv_num_groups();
  const uint32_t group_size = dims_.conv_group_size;
  const uint32_t q_heads = dims_.num_attention_heads;
  const uint32_t kv_heads = dims_.num_key_value_heads;
  const uint32_t heads_per_kv = q_heads / kv_heads;
  const uint32_t R = dims_.selector_rank;
  const float eps = dims_.rms_norm_eps;

  std::vector<float> hidden(static_cast<size_t>(B) * H, 0.0f);
  std::vector<uint32_t> qpos(B, 0u);
  for (uint32_t p = 0u; p < B; ++p) {
    qpos[p] = anchor_position + p;
    const uint32_t tok = (p == 0u) ? anchor_token : dims_.mask_token_id;
    const float* emb = weights_->target_embed.data() + static_cast<size_t>(tok) * H;
    std::copy(emb, emb + H, hidden.data() + static_cast<size_t>(p) * H);
  }

  const size_t delta_stride = static_cast<size_t>(2u) * K * G;
  std::vector<float> x_norm(static_cast<size_t>(B) * H);
  std::vector<float> deltas(static_cast<size_t>(B) * delta_stride);
  std::vector<float> prepared(static_cast<size_t>(B) * H);
  std::vector<float> q(static_cast<size_t>(B) * q_dim);
  std::vector<float> k_blk(static_cast<size_t>(B) * kv_dim);
  std::vector<float> v_blk(static_cast<size_t>(B) * kv_dim);
  std::vector<float> q_rope(static_cast<size_t>(B) * q_dim);
  std::vector<float> k_rope(static_cast<size_t>(B) * kv_dim);
  std::vector<float> attn_out(static_cast<size_t>(B) * q_dim);
  std::vector<float> tmp(static_cast<size_t>(B) * H);
  std::vector<float> head_norm(head_dim);
  std::vector<float> head_rot(head_dim);
  std::vector<float> scores;
  std::vector<float> weights;
  std::vector<const float*> values;
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

  for (uint32_t l = 0u; l < dims_.num_hidden_layers; ++l) {
    const auto& lw = weights_->layers[l];

    // ---- attention sublayer ----
    dflash2_ref_rmsnorm(hidden.data(), lw.input_layernorm.data(), B, H, eps, x_norm.data());
    dflash2_ref_project_conv_deltas(x_norm.data(), B, H, lw.attention_conv_proj.data(), K, G,
                                    deltas.data());
    dflash2_ref_grouped_conv_side(x_norm.data(), B, H, K, group_size, 0u,
                                  lw.attention_conv_base.data(), deltas.data(), prepared.data());
    matmul_rows(prepared.data(), B, lw.q_proj.data(), q_dim, H, q.data());
    matmul_rows(prepared.data(), B, lw.k_proj.data(), kv_dim, H, k_blk.data());
    matmul_rows(prepared.data(), B, lw.v_proj.data(), kv_dim, H, v_blk.data());

    for (uint32_t p = 0u; p < B; ++p) {
      for (uint32_t h = 0u; h < q_heads; ++h) {
        const float* qsrc =
            q.data() + static_cast<size_t>(p) * q_dim + static_cast<size_t>(h) * head_dim;
        dflash2_ref_rmsnorm(qsrc, lw.q_norm.data(), 1u, head_dim, eps, head_norm.data());
        dflash2_ref_rope_neox_row(head_norm.data(), 1u, head_dim, qpos[p], dims_.rope_theta,
                                  head_rot.data());
        std::copy(head_rot.begin(), head_rot.end(),
                  q_rope.data() + static_cast<size_t>(p) * q_dim +
                      static_cast<size_t>(h) * head_dim);
      }
      for (uint32_t h = 0u; h < kv_heads; ++h) {
        const float* ksrc =
            k_blk.data() + static_cast<size_t>(p) * kv_dim + static_cast<size_t>(h) * head_dim;
        dflash2_ref_rmsnorm(ksrc, lw.k_norm.data(), 1u, head_dim, eps, head_norm.data());
        dflash2_ref_rope_neox_row(head_norm.data(), 1u, head_dim, qpos[p], dims_.rope_theta,
                                  head_rot.data());
        std::copy(head_rot.begin(), head_rot.end(),
                  k_rope.data() + static_cast<size_t>(p) * kv_dim +
                      static_cast<size_t>(h) * head_dim);
      }
    }

    std::fill(attn_out.begin(), attn_out.end(), 0.0f);
    for (uint32_t p = 0u; p < B; ++p) {
      const uint32_t qp = qpos[p];
      for (uint32_t h = 0u; h < q_heads; ++h) {
        const uint32_t kvh = h / heads_per_kv;
        const float* qh =
            q_rope.data() + static_cast<size_t>(p) * q_dim + static_cast<size_t>(h) * head_dim;
        scores.clear();
        values.clear();
        if (dims_.sliding_window > 0u) {
          for (uint32_t slot = 0u; slot < ring_capacity_; ++slot) {
            if (!ring_valid_[slot]) continue;
            const uint32_t kp = ring_pos_[slot];
            if (kp >= qp) continue;
            if (qp - kp >= dims_.sliding_window) continue;
            const float* kvec =
                kv_[l].k.data() + static_cast<size_t>(slot) * kv_dim +
                static_cast<size_t>(kvh) * head_dim;
            const float* vvec =
                kv_[l].v.data() + static_cast<size_t>(slot) * kv_dim +
                static_cast<size_t>(kvh) * head_dim;
            double dot = 0.0;
            for (uint32_t d = 0u; d < head_dim; ++d) {
              dot += static_cast<double>(qh[d]) * static_cast<double>(kvec[d]);
            }
            scores.push_back(static_cast<float>(dot) * scale);
            values.push_back(vvec);
          }
        }
        // Non-causal over the whole block.
        for (uint32_t j = 0u; j < B; ++j) {
          const float* kvec =
              k_rope.data() + static_cast<size_t>(j) * kv_dim +
              static_cast<size_t>(kvh) * head_dim;
          const float* vvec =
              v_blk.data() + static_cast<size_t>(j) * kv_dim +
              static_cast<size_t>(kvh) * head_dim;
          double dot = 0.0;
          for (uint32_t d = 0u; d < head_dim; ++d) {
            dot += static_cast<double>(qh[d]) * static_cast<double>(kvec[d]);
          }
          scores.push_back(static_cast<float>(dot) * scale);
          values.push_back(vvec);
        }
        float max_score = -std::numeric_limits<float>::infinity();
        for (float s : scores) {
          if (s > max_score) max_score = s;
        }
        weights.assign(scores.size(), 0.0f);
        double denom = 0.0;
        for (size_t i = 0u; i < scores.size(); ++i) {
          const float e = std::exp(scores[i] - max_score);
          weights[i] = e;
          denom += static_cast<double>(e);
        }
        float* dst = attn_out.data() + static_cast<size_t>(p) * q_dim +
                     static_cast<size_t>(h) * head_dim;
        for (size_t i = 0u; i < scores.size(); ++i) {
          const float wgt = static_cast<float>(static_cast<double>(weights[i]) / denom);
          const float* vvec = values[i];
          for (uint32_t d = 0u; d < head_dim; ++d) dst[d] += wgt * vvec[d];
        }
      }
    }
    matmul_rows(attn_out.data(), B, lw.o_proj.data(), H, q_dim, tmp.data());
    dflash2_ref_grouped_conv_side(tmp.data(), B, H, K, group_size, 1u,
                                  lw.attention_conv_base.data(), deltas.data(), prepared.data());
    for (size_t i = 0u; i < hidden.size(); ++i) hidden[i] += prepared[i];

    // ---- MLP sublayer ----
    dflash2_ref_rmsnorm(hidden.data(), lw.post_attention_layernorm.data(), B, H, eps,
                        x_norm.data());
    dflash2_ref_project_conv_deltas(x_norm.data(), B, H, lw.mlp_conv_proj.data(), K, G,
                                    deltas.data());
    dflash2_ref_grouped_conv_side(x_norm.data(), B, H, K, group_size, 0u,
                                  lw.mlp_conv_base.data(), deltas.data(), prepared.data());
    std::vector<float> gate(static_cast<size_t>(B) * FF);
    std::vector<float> up(static_cast<size_t>(B) * FF);
    matmul_rows(prepared.data(), B, lw.gate_proj.data(), FF, H, gate.data());
    matmul_rows(prepared.data(), B, lw.up_proj.data(), FF, H, up.data());
    for (size_t i = 0u; i < gate.size(); ++i) {
      const float g = gate[i];
      const float s = 1.0f / (1.0f + std::exp(-g));
      gate[i] = g * s * up[i];
    }
    matmul_rows(gate.data(), B, lw.down_proj.data(), H, FF, tmp.data());
    dflash2_ref_grouped_conv_side(tmp.data(), B, H, K, group_size, 1u, lw.mlp_conv_base.data(),
                                  deltas.data(), prepared.data());
    for (size_t i = 0u; i < hidden.size(); ++i) hidden[i] += prepared[i];
  }

  std::vector<float> hn(H);
  std::vector<float> hp(R);
  std::vector<float> logits(dims_.vocab_size);
  std::vector<uint32_t> order(dims_.vocab_size);
  std::vector<uint32_t> cand_ids;
  std::vector<float> cand_logits;
  const uint32_t top_k = std::min<uint32_t>(dims_.selector_top_k, dims_.vocab_size);
  std::vector<uint32_t> proposals(B - 1u, 0u);
  uint32_t predecessor = anchor_token;
  for (uint32_t p = 1u; p < B; ++p) {
    dflash2_ref_rmsnorm(hidden.data() + static_cast<size_t>(p) * H, weights_->norm.data(), 1u, H,
                        eps, hn.data());
    matmul_rows(hn.data(), 1u, weights_->selector_proj.data(), R, H, hp.data());
    matmul_rows(hn.data(), 1u, weights_->target_lm_head.data(), dims_.vocab_size, H,
                logits.data());
    std::iota(order.begin(), order.end(), 0u);
    std::partial_sort(order.begin(), order.begin() + top_k, order.end(),
                      [&logits](uint32_t a, uint32_t b) {
                        if (logits[a] != logits[b]) return logits[a] > logits[b];
                        return a < b;
                      });
    cand_ids.assign(order.begin(), order.begin() + top_k);
    cand_logits.resize(top_k);
    for (uint32_t i = 0u; i < top_k; ++i) cand_logits[i] = logits[cand_ids[i]];
    const uint32_t pick = dflash2_ref_selector_pick(
        predecessor, hp.data(), cand_ids.data(), cand_logits.data(), top_k,
        weights_->predecessor_codebook.data(), weights_->successor_codebook.data(),
        dims_.vocab_size, R);
    if (pick == UINT32_MAX) return 0u;
    proposals[p - 1u] = pick;
    predecessor = pick;
  }
  const uint32_t want = std::min<uint32_t>(
      std::min<uint32_t>(max_drafts, B - 1u), kDflash2RefMaxProposals);
  if (want == 0u) return 0u;
  for (uint32_t i = 0u; i < want; ++i) out_tokens[i] = proposals[i];
  return want;
}

}  // namespace arcjet::models::qwen4
