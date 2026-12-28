#include "arcjet/cpu_ops.h"

#include <algorithm>
#include <cstring>

namespace arcjet::cpu {

size_t mtp_forward_scratch_floats(const Qwen4RefConfig& cfg, size_t T,
                                  size_t max_seq_len) noexcept {
  const size_t D = cfg.hidden_size;
  const size_t HC = cfg.hc_count;
  const size_t sub_hc = hc_mix_scratch_floats(HC, D, cfg.hc_lowrank);
  const size_t sub_qsa = qsa_forward_scratch_floats(
      T, max_seq_len, cfg.qsa_num_attention_heads, cfg.qsa_num_kv_heads,
      cfg.qsa_head_dim, cfg.indexer_n_heads, cfg.indexer_head_dim,
      cfg.indexer_compress_ratio);
  const size_t sub_moe = moe_forward_scratch_floats(
      cfg.num_experts, cfg.num_experts_per_tok, D, cfg.moe_intermediate_size,
      cfg.shared_expert_intermediate_size);
  const size_t sub_max = std::max({sub_hc, sub_qsa, sub_moe});
  // e_norm (D) + h_norm (HC*D) + eh_cat (2*D) + mixed (T*D) + y_sub (T*D) + inject (T*HC) + sub_max
  return D + HC * D + 2 * D + 2 * T * D + T * HC + sub_max;
}

void mtp_forward(const Qwen4RefConfig& cfg, const MtpWeights& w,
                 const float* w_lm_head, const float* tok_embd,
                 const float* h_backbone, QsaCache& mtp_qsa_cache,
                 float* res_hc_mtp_out, float* logits_out,
                 float* float_scratch, uint32_t* idx_scratch,
                 uint8_t* mask_scratch, size_t T, size_t /*max_seq_len*/) noexcept {
  const size_t D = cfg.hidden_size;
  const size_t HC = cfg.hc_count;
  const size_t FLAT = HC * D;

  float* ptr = float_scratch;
  float* e_norm = ptr;   ptr += D;
  float* h_norm = ptr;   ptr += FLAT;
  float* eh_cat = ptr;   ptr += 2 * D;
  float* mixed = ptr;    ptr += T * D;
  float* y_sub = ptr;    ptr += T * D;
  float* inject = ptr;   ptr += T * HC;
  float* sub_scr = ptr;

  // 1. MTP fusion: eh_proj @ concat(e_norm, h_norm) per stream
  for (size_t t = 0; t < T; ++t) {
    rms_norm(tok_embd + t * D, w.w_e_norm, e_norm, D, cfg.rms_norm_eps);
    grouped_rms_norm(h_backbone + t * FLAT, w.w_h_norm, h_norm, HC, D,
                     cfg.rms_norm_eps);
    for (size_t s = 0; s < HC; ++s) {
      std::memcpy(eh_cat, e_norm, D * sizeof(float));
      std::memcpy(eh_cat + D, h_norm + s * D, D * sizeof(float));
      gemv_f32_nt(eh_cat, w.w_eh_proj, res_hc_mtp_out + (t * HC + s) * D, D,
                  2 * D);
    }
  }

  // 2. Attention sub-block (hc_attn -> QSA -> hc_combine)
  hc_mix(res_hc_mtp_out, w.hc_attn.w_norm, w.hc_attn.w_down, w.hc_attn.w_up,
         w.hc_attn.w_inject, mixed, inject, sub_scr, T, HC, D, cfg.hc_lowrank,
         cfg.rms_norm_eps);

  qsa_forward(mixed, w.qsa, mtp_qsa_cache, y_sub, sub_scr, idx_scratch,
              mask_scratch, T, D, cfg.qsa_num_attention_heads,
              cfg.qsa_num_kv_heads, cfg.qsa_head_dim, cfg.qsa_rotary_dim,
              cfg.qsa_rope_theta, cfg.qsa_mrope_section, cfg.indexer_n_heads,
              cfg.indexer_head_dim, cfg.indexer_compress_ratio,
              cfg.indexer_budget, cfg.rms_norm_eps);

  hc_combine(res_hc_mtp_out, y_sub, inject, T, HC, D);

  // 3. FFN sub-block (hc_ffn -> MoE + Shared Expert -> hc_combine)
  hc_mix(res_hc_mtp_out, w.hc_ffn.w_norm, w.hc_ffn.w_down, w.hc_ffn.w_up,
         w.hc_ffn.w_inject, mixed, inject, sub_scr, T, HC, D, cfg.hc_lowrank,
         cfg.rms_norm_eps);

  moe_shared_expert_forward(mixed, w.moe, y_sub, sub_scr, idx_scratch, T, D,
                            cfg.num_experts, cfg.num_experts_per_tok,
                            cfg.moe_intermediate_size,
                            cfg.shared_expert_intermediate_size);

  hc_combine(res_hc_mtp_out, y_sub, inject, T, HC, D);

  // 4. Final MTP head collapse -> shared lm_head -> logits
  hc_mix(res_hc_mtp_out, w.hc_head.w_norm, w.hc_head.w_down, w.hc_head.w_up,
         nullptr, mixed, nullptr, sub_scr, T, HC, D, cfg.hc_lowrank,
         cfg.rms_norm_eps);

  gemm_f32_nt(mixed, w_lm_head, logits_out, T, cfg.vocab_size, D);
}

}  // namespace arcjet::cpu
