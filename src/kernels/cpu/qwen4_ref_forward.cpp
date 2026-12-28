#include "arcjet/cpu_ops.h"

#include <algorithm>
#include <cstring>

namespace arcjet::cpu {

size_t qwen4_ref_forward_scratch_floats(const Qwen4RefConfig& cfg, size_t T,
                                        size_t max_seq_len,
                                        bool use_chunkwise_deltanet) noexcept {
  const size_t D = cfg.hidden_size;
  const size_t HC = cfg.hc_count;
  const size_t FLAT = HC * D;
  const size_t ple_heads = (cfg.ple_ngram_size - 1) * cfg.ple_heads_per_ngram;
  const size_t ple_dim = ple_heads * cfg.ple_row_dim;

  const size_t sub_hc = hc_mix_scratch_floats(HC, D, cfg.hc_lowrank);
  const size_t sub_engram = engram_apply_scratch_floats(HC, D);
  const size_t sub_dn = deltanet_forward_scratch_floats(
      T, cfg.deltanet_num_k_heads, cfg.deltanet_head_k_dim,
      cfg.deltanet_num_v_heads, cfg.deltanet_head_v_dim,
      use_chunkwise_deltanet);
  const size_t sub_qsa = qsa_forward_scratch_floats(
      T, max_seq_len, cfg.qsa_num_attention_heads, cfg.qsa_num_kv_heads,
      cfg.qsa_head_dim, cfg.indexer_n_heads, cfg.indexer_head_dim,
      cfg.indexer_compress_ratio);
  const size_t sub_moe = moe_forward_scratch_floats(
      cfg.num_experts, cfg.num_experts_per_tok, D, cfg.moe_intermediate_size,
      cfg.shared_expert_intermediate_size);

  const size_t sub_max = std::max({sub_hc, sub_engram, sub_dn, sub_qsa, sub_moe});
  // res_hc (T*FLAT) + tok_emb (T*D) + mixed (T*D) + y_sub (T*D) + inject (T*HC) + ple_emb (T*ple_dim) + sub_max
  return T * (FLAT + 3 * D + HC + ple_dim) + sub_max;
}

void qwen4_ref_forward(const Qwen4RefConfig& cfg,
                       const Qwen4RefModelWeights& w, Qwen4RefState& state,
                       const uint32_t* tokens, size_t T, size_t /*max_seq_len*/,
                       float* logits_out, float* res_hc_out,
                       float* float_scratch, uint32_t* idx_scratch,
                       uint8_t* mask_scratch,
                       bool use_chunkwise_deltanet) noexcept {
  const size_t D = cfg.hidden_size;
  const size_t HC = cfg.hc_count;
  const size_t FLAT = HC * D;
  const size_t ple_heads = (cfg.ple_ngram_size - 1) * cfg.ple_heads_per_ngram;
  const size_t ple_dim = ple_heads * cfg.ple_row_dim;

  float* ptr = float_scratch;
  float* res_hc = ptr;   ptr += T * FLAT;
  float* tok_emb = ptr;  ptr += T * D;
  float* mixed = ptr;    ptr += T * D;
  float* y_sub = ptr;    ptr += T * D;
  float* inject = ptr;   ptr += T * HC;
  float* ple_emb = ptr;  ptr += T * ple_dim;
  float* sub_scr = ptr;

  const size_t pos0 = state.seq_len;
  for (size_t t = 0; t < T; ++t) {
    state.token_history[pos0 + t] = tokens[t];
    std::memcpy(tok_emb + t * D, w.tok_embd + static_cast<size_t>(tokens[t]) * D,
                D * sizeof(float));
  }
  state.seq_len = pos0 + T;

  // 1. Initialize 4-stream Hyper-Connection residual
  hc_init(tok_emb, res_hc, T, HC, D);

  // 2. Run all Backbone layers
  for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
    const Qwen4RefLayerWeights& lw = w.layers[l];
    Qwen4RefLayerState& ls = state.layers[l];

    // Layer-2 Engram (PLE) before layer-2 attention
    if (l == cfg.ple_layer_id && w.engram != nullptr &&
        cfg.ple_ngram_size <= 8 && ple_heads <= 32) {
      const EngramWeights& ew = *w.engram;
      uint32_t ctx[8] = {};
      uint64_t row_ids[32] = {};
      for (size_t t = 0; t < T; ++t) {
        engram_build_context(state.token_history, pos0 + t, cfg.eos_token_id,
                             ctx, cfg.ple_ngram_size);
        engram_hash_heads(ctx, ew.multipliers, ew.head_vocab_sizes,
                          ew.head_offsets, row_ids, cfg.ple_ngram_size,
                          cfg.ple_heads_per_ngram);
        engram_gather_rows(ew.row_dtype, ew.table_data, ew.row_byte_stride,
                           cfg.ple_row_dim, row_ids, ple_heads,
                           ple_emb + t * ple_dim);
      }
      engram_apply(res_hc, ple_emb, ew.w_ple_key, ew.w_ple_value,
                   ew.w_norm_key, ew.w_norm_query, ew.w_norm_conv, ew.w_conv,
                   state.engram_conv_state, state.engram_conv_pos, sub_scr, T,
                   HC, D, ple_dim, cfg.ple_conv_kernel, cfg.ple_dilation,
                   cfg.rms_norm_eps);
    }

    // Attention sub-block (DeltaNet or QSA)
    hc_mix(res_hc, lw.hc_attn.w_norm, lw.hc_attn.w_down, lw.hc_attn.w_up,
           lw.hc_attn.w_inject, mixed, inject, sub_scr, T, HC, D,
           cfg.hc_lowrank, cfg.rms_norm_eps);

    if (cfg.is_qsa_layer(l)) {
      qsa_forward(mixed, lw.qsa, ls.qsa_cache, y_sub, sub_scr, idx_scratch,
                  mask_scratch, T, D, cfg.qsa_num_attention_heads,
                  cfg.qsa_num_kv_heads, cfg.qsa_head_dim, cfg.qsa_rotary_dim,
                  cfg.qsa_rope_theta, cfg.qsa_mrope_section,
                  cfg.indexer_n_heads, cfg.indexer_head_dim,
                  cfg.indexer_compress_ratio, cfg.indexer_budget,
                  cfg.rms_norm_eps);
    } else {
      deltanet_forward(mixed, lw.deltanet, ls.dn_conv_state, ls.dn_conv_pos,
                       ls.dn_ssm_state, y_sub, sub_scr, T, D,
                       cfg.deltanet_num_k_heads, cfg.deltanet_head_k_dim,
                       cfg.deltanet_num_v_heads, cfg.deltanet_head_v_dim,
                       cfg.deltanet_conv_kernel, cfg.rms_norm_eps,
                       use_chunkwise_deltanet);
    }

    hc_combine(res_hc, y_sub, inject, T, HC, D);

    // FFN sub-block (MoE + Shared Expert)
    hc_mix(res_hc, lw.hc_ffn.w_norm, lw.hc_ffn.w_down, lw.hc_ffn.w_up,
           lw.hc_ffn.w_inject, mixed, inject, sub_scr, T, HC, D,
           cfg.hc_lowrank, cfg.rms_norm_eps);

    moe_shared_expert_forward(mixed, lw.moe, y_sub, sub_scr, idx_scratch, T, D,
                              cfg.num_experts, cfg.num_experts_per_tok,
                              cfg.moe_intermediate_size,
                              cfg.shared_expert_intermediate_size);

    hc_combine(res_hc, y_sub, inject, T, HC, D);
  }

  // Optionally expose pre-head 4-stream res_hc (input to MTP Head)
  if (res_hc_out != nullptr) {
    std::memcpy(res_hc_out, res_hc, T * FLAT * sizeof(float));
  }

  // 3. Final head collapse (no separate output_norm) -> lm_head -> logits
  hc_mix(res_hc, w.hc_head.w_norm, w.hc_head.w_down, w.hc_head.w_up, nullptr,
         mixed, nullptr, sub_scr, T, HC, D, cfg.hc_lowrank, cfg.rms_norm_eps);

  gemm_f32_nt(mixed, w.w_lm_head, logits_out, T, cfg.vocab_size, D);
}

}  // namespace arcjet::cpu
