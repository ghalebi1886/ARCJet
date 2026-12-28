#include "arcjet/cpu_ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace arcjet::cpu {

void moe_router_topk_softmax(const float* router_logits, size_t num_experts,
                             size_t top_k, uint32_t* expert_ids_out,
                             float* expert_weights_out, float* probs_scratch,
                             uint32_t* idx_scratch) noexcept {
  float max_logit = router_logits[0];
  for (size_t e = 1; e < num_experts; ++e) {
    if (router_logits[e] > max_logit) max_logit = router_logits[e];
  }

  double sum_exp = 0.0;
  for (size_t e = 0; e < num_experts; ++e) {
    const float p = std::exp(router_logits[e] - max_logit);
    probs_scratch[e] = p;
    sum_exp += static_cast<double>(p);
    idx_scratch[e] = static_cast<uint32_t>(e);
  }
  const float inv_sum = (sum_exp > 0.0) ? static_cast<float>(1.0 / sum_exp) : 0.0f;
  for (size_t e = 0; e < num_experts; ++e) {
    probs_scratch[e] *= inv_sum;
  }

  const size_t k = std::min(top_k, num_experts);
  std::partial_sort(idx_scratch, idx_scratch + k, idx_scratch + num_experts,
                    [probs_scratch](uint32_t a, uint32_t b) {
                      if (probs_scratch[a] != probs_scratch[b]) {
                        return probs_scratch[a] > probs_scratch[b];
                      }
                      return a < b;
                    });

  double top_sum = 0.0;
  for (size_t i = 0; i < k; ++i) {
    expert_ids_out[i] = idx_scratch[i];
    expert_weights_out[i] = probs_scratch[idx_scratch[i]];
    top_sum += static_cast<double>(expert_weights_out[i]);
  }
  const float inv_top = (top_sum > 0.0) ? static_cast<float>(1.0 / top_sum) : 0.0f;
  for (size_t i = 0; i < k; ++i) {
    expert_weights_out[i] *= inv_top;
  }
}

size_t moe_forward_scratch_floats(size_t num_experts, size_t top_k,
                                  size_t hidden_size, size_t moe_intermediate,
                                  size_t shared_intermediate) noexcept {
  const size_t max_inter = std::max(moe_intermediate, shared_intermediate);
  // router_logits (num_experts) + probs (num_experts) + exp_weights (top_k) +
  // gate (max_inter) + up (max_inter) + expert_out (hidden_size)
  return 2 * num_experts + top_k + 2 * max_inter + hidden_size;
}

void moe_shared_expert_forward(const float* x, const MoeWeights& w,
                               float* y_out, float* float_scratch,
                               uint32_t* idx_scratch, size_t T,
                               size_t hidden_size, size_t num_experts,
                               size_t top_k, size_t moe_intermediate,
                               size_t shared_intermediate) noexcept {
  const size_t max_inter = std::max(moe_intermediate, shared_intermediate);
  float* ptr = float_scratch;
  float* router_logits = ptr;  ptr += num_experts;
  float* probs = ptr;          ptr += num_experts;
  float* exp_weights = ptr;    ptr += top_k;
  float* gate_buf = ptr;       ptr += max_inter;
  float* up_buf = ptr;         ptr += max_inter;
  float* exp_out = ptr;

  uint32_t* sort_idx = idx_scratch;
  uint32_t* exp_ids = idx_scratch + num_experts;

  for (size_t t = 0; t < T; ++t) {
    const float* x_t = x + t * hidden_size;
    float* y_t = y_out + t * hidden_size;
    std::memset(y_t, 0, hidden_size * sizeof(float));

    // 1. Routed MoE: softmax top-k with weight renormalization
    gemv_f32_nt(x_t, w.w_router, router_logits, num_experts, hidden_size);
    moe_router_topk_softmax(router_logits, num_experts, top_k, exp_ids,
                            exp_weights, probs, sort_idx);

    const size_t k = std::min(top_k, num_experts);
    for (size_t i = 0; i < k; ++i) {
      const size_t e = exp_ids[i];
      const float wt = exp_weights[i];
      const float* wg = w.w_exp_gate + e * moe_intermediate * hidden_size;
      const float* wu = w.w_exp_up + e * moe_intermediate * hidden_size;
      const float* wd = w.w_exp_down + e * hidden_size * moe_intermediate;

      gemv_f32_nt(x_t, wg, gate_buf, moe_intermediate, hidden_size);
      gemv_f32_nt(x_t, wu, up_buf, moe_intermediate, hidden_size);
      for (size_t j = 0; j < moe_intermediate; ++j) {
        gate_buf[j] = silu_f32(gate_buf[j]) * up_buf[j];
      }
      gemv_f32_nt(gate_buf, wd, exp_out, hidden_size, moe_intermediate);
      for (size_t d = 0; d < hidden_size; ++d) {
        y_t[d] += wt * exp_out[d];
      }
    }

    // 2. Always-active Shared Expert with scalar sigmoid gate
    double sh_dot = 0.0;
    for (size_t d = 0; d < hidden_size; ++d) {
      sh_dot += static_cast<double>(w.w_sh_gate_scalar[d]) * static_cast<double>(x_t[d]);
    }
    const float sh_gate = sigmoid_f32(static_cast<float>(sh_dot));

    gemv_f32_nt(x_t, w.w_sh_gate, gate_buf, shared_intermediate, hidden_size);
    gemv_f32_nt(x_t, w.w_sh_up, up_buf, shared_intermediate, hidden_size);
    for (size_t j = 0; j < shared_intermediate; ++j) {
      gate_buf[j] = silu_f32(gate_buf[j]) * up_buf[j];
    }
    gemv_f32_nt(gate_buf, w.w_sh_down, exp_out, hidden_size, shared_intermediate);
    for (size_t d = 0; d < hidden_size; ++d) {
      y_t[d] += sh_gate * exp_out[d];
    }
  }
}

}  // namespace arcjet::cpu
