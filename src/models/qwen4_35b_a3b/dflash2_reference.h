#pragma once

// Ticket 07 (v15): host CPU reference implementation of the DFlash2 draft block (synthetic dims).
//
// This is a test oracle for the DFlash2 inference contract, NOT a GPU runtime and NOT fast.  It
// implements the published architecture on tiny synthetic dimensions so host tests can lock the
// semantics (FC tap projection + hidden_norm, context KV ring with sliding window, 5-layer
// non-causal block attention, grouped dynamic conv prepare/finish around attention and MLP, final
// norm + target-head top-k, rank selector greedy walk) and compare a future provider against it.
//
// Assumptions that must be confirmed against the real checkpoint on the NAS (see ticket Unverified):
//   * conv kernel_projection output layout is [side][tap][group] (reshape [..., 2, kernel, groups]).
//   * group conv looks back at rows within the current block only (zero padding at block start).
//   * block attention is non-causal over the block; context keys are visible when
//     kpos < qpos and (qpos - kpos) < sliding_window (standard Qwen sliding-window boundary).
//   * selector hidden_projection consumes the final-normed hidden state, and the selector score is
//     unary logit + dot(pred_codebook[pred] * projected_hidden, succ_codebook[cand]).
//   * top-k ties break toward the lower token id; greedy selector ties break toward lower token id.

#include <cstdint>
#include <vector>

namespace arcjet::models::qwen4 {

inline constexpr uint32_t kDflash2RefMaxProposals = 7u;
inline constexpr uint32_t kDflash2RefTapCount = 5u;

struct Dflash2RefDims {
  uint32_t hidden_size = 8u;
  uint32_t intermediate_size = 16u;
  uint32_t num_hidden_layers = 2u;
  uint32_t num_attention_heads = 2u;
  uint32_t num_key_value_heads = 1u;
  uint32_t head_dim = 4u;
  uint32_t vocab_size = 32u;
  uint32_t block_size = 8u;
  uint32_t max_position_embeddings = 64u;
  uint32_t conv_kernel_size = 2u;
  uint32_t conv_group_size = 2u;
  uint32_t selector_rank = 4u;
  uint32_t selector_top_k = 3u;
  uint32_t sliding_window = 4u;
  uint32_t mask_token_id = 31u;
  float rms_norm_eps = 1e-6f;
  double rope_theta = 10000.0;

  uint32_t q_dim() const noexcept { return num_attention_heads * head_dim; }
  uint32_t kv_dim() const noexcept { return num_key_value_heads * head_dim; }
  uint32_t conv_num_groups() const noexcept {
    return (conv_group_size > 0u) ? (hidden_size / conv_group_size) : 0u;
  }
  uint32_t conv_projection_rows() const noexcept {
    return 2u * conv_kernel_size * conv_num_groups();
  }
  uint32_t taps_concat_dim() const noexcept { return kDflash2RefTapCount * hidden_size; }
  uint32_t max_block_drafts() const noexcept { return (block_size > 1u) ? (block_size - 1u) : 0u; }
};

/// Weights of one DFlash2 layer plus the two dynamic-conv blocks.  All matrices are row-major
/// [out_dim, in_dim]; conv bases are [2, kernel, hidden]; conv projections are
/// [2 * kernel * groups, hidden].
struct Dflash2RefLayerWeights {
  std::vector<float> input_layernorm;          // [H]
  std::vector<float> q_proj;                   // [q_dim, H]
  std::vector<float> k_proj;                   // [kv_dim, H]
  std::vector<float> v_proj;                   // [kv_dim, H]
  std::vector<float> o_proj;                   // [H, q_dim]
  std::vector<float> q_norm;                   // [head_dim]
  std::vector<float> k_norm;                   // [head_dim]
  std::vector<float> post_attention_layernorm; // [H]
  std::vector<float> gate_proj;                // [FF, H]
  std::vector<float> up_proj;                  // [FF, H]
  std::vector<float> down_proj;                // [H, FF]
  std::vector<float> attention_conv_base;      // [2, K, H]
  std::vector<float> attention_conv_proj;      // [2*K*G, H]
  std::vector<float> mlp_conv_base;            // [2, K, H]
  std::vector<float> mlp_conv_proj;            // [2*K*G, H]
};

/// Full DFlash2 reference weights.  target_embed / target_lm_head are test-only stand-ins for the
/// target model's shared token embedding and LM head (the DFlash2 checkpoint ships neither).
struct Dflash2RefWeights {
  std::vector<float> fc;                      // [H, 5*H]
  std::vector<float> hidden_norm;             // [H]
  std::vector<float> norm;                    // [H]
  std::vector<Dflash2RefLayerWeights> layers; // [num_hidden_layers]
  std::vector<float> selector_proj;           // [R, H]
  std::vector<float> predecessor_codebook;    // [V, R]
  std::vector<float> successor_codebook;      // [V, R]
  std::vector<float> target_embed;            // [V, H]
  std::vector<float> target_lm_head;          // [V, H]
};

/// Deterministic synthetic weights from a fixed LCG.  identity_conv=true makes the dynamic convs
/// exact identity (base[0][0]=1, base[1][0]=0, projections zero).
Dflash2RefWeights make_dflash2_ref_weights(const Dflash2RefDims& dims,
                                           uint32_t seed = 1u,
                                           bool identity_conv = false);

/// out[r,d] = weight[d] * x[r,d] / sqrt(mean(x[r,:]^2) + eps)
void dflash2_ref_rmsnorm(const float* x,
                         const float* weight,
                         uint32_t rows,
                         uint32_t dim,
                         float eps,
                         float* out);

/// NeoX-style RoPE on one token's [num_heads * head_dim] tensor at absolute position.
void dflash2_ref_rope_neox_row(const float* in,
                               uint32_t num_heads,
                               uint32_t head_dim,
                               uint32_t position,
                               double theta,
                               float* out);

/// deltas[r, side, tap, group] = sum_d conv_proj[(side*K + tap)*G + group, d] * x_norm[r, d].
/// Output layout is [rows][2][kernel][groups] flattened side-major then tap then group.
void dflash2_ref_project_conv_deltas(const float* x_norm,
                                     uint32_t rows,
                                     uint32_t hidden_size,
                                     const float* conv_proj_weight,
                                     uint32_t kernel,
                                     uint32_t groups,
                                     float* out_deltas);

/// One side (0 = prepare, 1 = finish) of the block-local grouped dynamic causal conv:
/// out[p,h] = sum_{t=0..kernel-1, t<=p} (base[side,t,h] + delta[p,side,t,group(h)]) * x[p-t,h].
/// Rows before the block start contribute zero (p-t < 0 is skipped; never crosses block boundary).
void dflash2_ref_grouped_conv_side(const float* x,
                                   uint32_t rows,
                                   uint32_t hidden_size,
                                   uint32_t kernel,
                                   uint32_t group_size,
                                   uint32_t side,
                                   const float* base_kernel,
                                   const float* deltas,
                                   float* out);

/// Pick the best candidate for one selector step:
/// score(cand) = candidate_logits[i] + dot(pred_codebook[predecessor] * hidden_proj,
///                                         succ_codebook[cand]).
/// Ties break toward the lower token id.  Returns UINT32_MAX on invalid inputs.
uint32_t dflash2_ref_selector_pick(uint32_t predecessor,
                                   const float* hidden_proj,
                                   const uint32_t* candidate_ids,
                                   const float* candidate_logits,
                                   uint32_t num_candidates,
                                   const float* predecessor_codebook,
                                   const float* successor_codebook,
                                   uint32_t vocab_size,
                                   uint32_t rank,
                                   float* out_score = nullptr);

/// Stateful host reference drafter: ring context KV per layer + block proposal.
class Dflash2RefDrafter {
 public:
  Dflash2RefDrafter(const Dflash2RefDims& dims, const Dflash2RefWeights& weights);

  void reset();
  bool valid() const noexcept { return valid_; }
  uint32_t context_len() const noexcept { return context_len_; }
  uint32_t ring_capacity() const noexcept { return ring_capacity_; }
  uint32_t ring_rows() const noexcept { return ring_rows_; }

  /// Append context rows to the draft KV ring.  taps_concat is row-major [rows, 5 * H] where the
  /// five tap slots are concatenated in target_layer_ids order.  positions may be nullptr, in
  /// which case positions run contiguously from context_len().
  bool append_context(const float* taps_concat, uint32_t rows, const uint32_t* positions = nullptr);

  /// Draft up to max_drafts proposals from anchor_token at anchor_position.  Always runs the full
  /// block_size block (anchor + block_size-1 masks) and returns the first min(max_drafts, B-1)
  /// proposals (greedy selector walk).  Returns 0 on invalid input.
  uint32_t propose_block(uint32_t anchor_token,
                         uint32_t anchor_position,
                         uint32_t max_drafts,
                         uint32_t* out_tokens) const;

 private:
  struct LayerKv {
    std::vector<float> k;  // [ring_capacity * kv_dim]
    std::vector<float> v;  // [ring_capacity * kv_dim]
  };

  Dflash2RefDims dims_{};
  const Dflash2RefWeights* weights_ = nullptr;
  bool valid_ = false;
  uint32_t ring_capacity_ = 0u;
  uint32_t ring_next_ = 0u;
  uint32_t ring_rows_ = 0u;
  uint32_t context_len_ = 0u;
  std::vector<LayerKv> kv_;
  std::vector<uint32_t> ring_pos_;
  std::vector<uint8_t> ring_valid_;
};

}  // namespace arcjet::models::qwen4
