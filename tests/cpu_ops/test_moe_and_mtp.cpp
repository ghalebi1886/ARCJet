#include "arcjet/cpu_ops.h"
#include "test_harness.h"

#include <cmath>
#include <cstring>
#include <vector>

using namespace arcjet;
using namespace arcjet::cpu;

namespace {

void fill_det(std::vector<float>& v, float scale, float phase) {
  for (size_t i = 0; i < v.size(); ++i) {
    v[i] = scale * std::sin(phase + 0.137f * static_cast<float>(i + 1));
  }
}

}  // namespace

ARCJET_TEST(moe_256_expert_top8_softmax_renorm_and_shared_gate) {
  constexpr size_t NE = 256;
  constexpr size_t K = 8;
  std::vector<float> logits(NE);
  for (size_t i = 0; i < NE; ++i) logits[i] = -2.0f + 0.01f * static_cast<float>(i);
  // Make experts {5, 17, 42, 99, 128, 177, 200, 250} clearly top-8
  const uint32_t expected_top[K] = {250, 200, 177, 128, 99, 42, 17, 5};
  for (size_t i = 0; i < K; ++i) {
    logits[expected_top[i]] = 10.0f - 0.2f * static_cast<float>(i);
  }

  uint32_t ids[K] = {};
  float weights[K] = {};
  std::vector<float> pscr(NE);
  std::vector<uint32_t> iscr(NE);

  moe_router_topk_softmax(logits.data(), NE, K, ids, weights, pscr.data(), iscr.data());
  float sum_w = 0.0f;
  for (size_t i = 0; i < K; ++i) {
    ASSERT_EQ(ids[i], expected_top[i]);
    ASSERT_TRUE(weights[i] > 0.0f);
    sum_w += weights[i];
  }
  ASSERT_NEAR(sum_w, 1.0f, 1e-6f);

  // Verify shared expert scalar sigmoid gate
  constexpr size_t D = 8;
  constexpr size_t INTER = 4;
  std::vector<float> x(D, 1.0f);
  std::vector<float> w_router(4 * D, 0.0f);
  std::vector<float> w_eg(4 * INTER * D, 0.0f);
  std::vector<float> w_eu(4 * INTER * D, 0.0f);
  std::vector<float> w_ed(4 * D * INTER, 0.0f);  // routed experts output 0
  std::vector<float> w_sh_g(D, 0.25f);           // dot(w_sh_g, x) = 2.0 -> sigmoid(2.0)
  std::vector<float> w_sh_gate(INTER * D, 0.125f);  // gate = 1.0
  std::vector<float> w_sh_up(INTER * D, 0.125f);    // up = 1.0
  std::vector<float> w_sh_down(D * INTER, 0.25f);   // down = silu(1.0)

  MoeWeights mw{w_router.data(), w_eg.data(), w_eu.data(), w_ed.data(),
                w_sh_g.data(), w_sh_gate.data(), w_sh_up.data(), w_sh_down.data()};
  std::vector<float> y(D, 0.0f);
  std::vector<float> fscr(moe_forward_scratch_floats(4, 2, D, INTER, INTER));
  std::vector<uint32_t> idx_scr(4 + 2);
  moe_shared_expert_forward(x.data(), mw, y.data(), fscr.data(), idx_scr.data(),
                            1, D, 4, 2, INTER, INTER);

  const float expected_y = sigmoid_f32(2.0f) * silu_f32(1.0f);
  for (size_t d = 0; d < D; ++d) {
    ASSERT_NEAR(y[d], expected_y, 1e-6f);
  }
}

ARCJET_TEST(mini_qwen4_4layer_with_engram_and_mtp_prefill_equals_decode) {
  // Synthetic 4-layer mini-Qwen4:
  //   Layers 0, 1, 2: Gated DeltaNet (with Layer-2 Engram dilation=3)
  //   Layer 3: QSA + QSA Indexer + partial M-RoPE
  //   Plus 1-layer MTP Head!
  Qwen4RefConfig cfg;
  cfg.num_hidden_layers = 4;
  cfg.hidden_size = 16;
  cfg.vocab_size = 32;
  cfg.rms_norm_eps = 1e-6f;
  cfg.full_attention_interval = 4;
  cfg.hc_count = 4;
  cfg.hc_lowrank = 8;
  cfg.ple_layer_id = 2;
  cfg.ple_ngram_size = 3;
  cfg.ple_heads_per_ngram = 2;  // 4 total heads (2 bigrams + 2 trigrams)
  cfg.ple_row_dim = 4;          // ple_embed_dim = 16
  cfg.ple_conv_kernel = 4;
  cfg.ple_dilation = 3;
  cfg.eos_token_id = 31;
  cfg.deltanet_num_k_heads = 2;
  cfg.deltanet_head_k_dim = 4;
  cfg.deltanet_num_v_heads = 4;
  cfg.deltanet_head_v_dim = 4;
  cfg.deltanet_conv_kernel = 4;
  cfg.qsa_num_attention_heads = 4;
  cfg.qsa_num_kv_heads = 2;
  cfg.qsa_head_dim = 8;
  cfg.qsa_rotary_dim = 4;
  cfg.qsa_mrope_section = {1, 1, 0};
  cfg.indexer_budget = 64;
  cfg.indexer_compress_ratio = 4;
  cfg.indexer_head_dim = 8;
  cfg.indexer_n_heads = 2;
  cfg.num_experts = 8;
  cfg.num_experts_per_tok = 2;
  cfg.moe_intermediate_size = 8;
  cfg.shared_expert_intermediate_size = 8;

  constexpr size_t T = 8;
  const uint32_t tokens[T] = {1, 5, 12, 3, 7, 19, 2, 14};

  const size_t D = cfg.hidden_size;
  const size_t HC = cfg.hc_count;
  const size_t FLAT = HC * D;
  const size_t PLE_HEADS = (cfg.ple_ngram_size - 1) * cfg.ple_heads_per_ngram;
  const size_t PLE_DIM = PLE_HEADS * cfg.ple_row_dim;
  const size_t DN_K = cfg.deltanet_num_k_heads * cfg.deltanet_head_k_dim;
  const size_t DN_V = cfg.deltanet_num_v_heads * cfg.deltanet_head_v_dim;
  const size_t DN_CH = 2 * DN_K + DN_V;
  const size_t Q_DIM = cfg.qsa_num_attention_heads * cfg.qsa_head_dim;
  const size_t KV_DIM = cfg.qsa_num_kv_heads * cfg.qsa_head_dim;
  const size_t IDX_Q_DIM = cfg.indexer_n_heads * cfg.indexer_head_dim;

  // Allocate deterministic weights
  struct HcBuf {
    std::vector<float> wn, wd, wu, wi;
    HcWeights view(const Qwen4RefConfig& c, bool has_inject, float ph) {
      const size_t flat = c.hc_count * c.hidden_size;
      wn.assign(flat, 1.0f);
      wd.resize(c.hc_lowrank * flat); fill_det(wd, 0.05f, ph + 1.0f);
      wu.resize(flat * c.hc_lowrank); fill_det(wu, 0.05f, ph + 2.0f);
      if (has_inject) {
        wi.resize(c.hc_count * flat); fill_det(wi, 0.05f, ph + 3.0f);
      }
      return {wn.data(), wd.data(), wu.data(), has_inject ? wi.data() : nullptr};
    }
  };
  struct MoeBuf {
    std::vector<float> wr, weg, weu, wed, wshs, wshg, wshu, wshd;
    MoeWeights view(const Qwen4RefConfig& c, float ph) {
      wr.resize(c.num_experts * c.hidden_size); fill_det(wr, 0.06f, ph + 1.0f);
      weg.resize(c.num_experts * c.moe_intermediate_size * c.hidden_size); fill_det(weg, 0.05f, ph + 2.0f);
      weu.resize(c.num_experts * c.moe_intermediate_size * c.hidden_size); fill_det(weu, 0.05f, ph + 3.0f);
      wed.resize(c.num_experts * c.hidden_size * c.moe_intermediate_size); fill_det(wed, 0.05f, ph + 4.0f);
      wshs.resize(c.hidden_size); fill_det(wshs, 0.07f, ph + 5.0f);
      wshg.resize(c.shared_expert_intermediate_size * c.hidden_size); fill_det(wshg, 0.05f, ph + 6.0f);
      wshu.resize(c.shared_expert_intermediate_size * c.hidden_size); fill_det(wshu, 0.05f, ph + 7.0f);
      wshd.resize(c.hidden_size * c.shared_expert_intermediate_size); fill_det(wshd, 0.05f, ph + 8.0f);
      return {wr.data(), weg.data(), weu.data(), wed.data(),
              wshs.data(), wshg.data(), wshu.data(), wshd.data()};
    }
  };
  struct QsaBuf {
    std::vector<float> wq, wk, wv, wo, qn, kn, iqp, ikp, iqn, ikn;
    QsaWeights view(size_t d, size_t qd, size_t kvd, size_t hd, size_t iqd, size_t ihd, float ph) {
      wq.resize(2 * qd * d); fill_det(wq, 0.05f, ph + 1.0f);
      wk.resize(kvd * d); fill_det(wk, 0.05f, ph + 2.0f);
      wv.resize(kvd * d); fill_det(wv, 0.05f, ph + 3.0f);
      wo.resize(d * qd); fill_det(wo, 0.05f, ph + 4.0f);
      qn.assign(hd, 1.0f);
      kn.assign(hd, 1.0f);
      iqp.resize(iqd * d); fill_det(iqp, 0.05f, ph + 5.0f);
      ikp.resize(ihd * d); fill_det(ikp, 0.05f, ph + 6.0f);
      iqn.assign(ihd, 1.0f);
      ikn.assign(ihd, 1.0f);
      return {wq.data(), wk.data(), wv.data(), wo.data(), qn.data(), kn.data(),
              iqp.data(), ikp.data(), iqn.data(), ikn.data()};
    }
  };
  struct DnBuf {
    std::vector<float> wqkv, wz, wa, wb, dtb, ssma, wconv, ssmn, wo;
    DeltaNetWeights view(size_t d, size_t ch, size_t vdim, size_t nhv, size_t hdv, size_t ck, float ph) {
      wqkv.resize(ch * d); fill_det(wqkv, 0.05f, ph + 1.0f);
      wz.resize(vdim * d); fill_det(wz, 0.05f, ph + 2.0f);
      wa.resize(nhv * d); fill_det(wa, 0.05f, ph + 3.0f);
      wb.resize(nhv * d); fill_det(wb, 0.05f, ph + 4.0f);
      dtb.assign(nhv, 0.1f);
      ssma.assign(nhv, -0.25f);
      wconv.resize(ch * ck); fill_det(wconv, 0.1f, ph + 5.0f);
      ssmn.assign(hdv, 1.0f);
      wo.resize(d * vdim); fill_det(wo, 0.05f, ph + 6.0f);
      return {wqkv.data(), wz.data(), wa.data(), wb.data(), dtb.data(),
              ssma.data(), wconv.data(), ssmn.data(), wo.data()};
    }
  };

  std::vector<float> tok_embd(cfg.vocab_size * D); fill_det(tok_embd, 0.2f, 0.5f);
  std::vector<float> lm_head(cfg.vocab_size * D); fill_det(lm_head, 0.1f, 1.5f);

  std::vector<HcBuf> hc_attn_b(4), hc_ffn_b(4);
  std::vector<DnBuf> dn_b(4);
  std::vector<QsaBuf> qsa_b(4);
  std::vector<MoeBuf> moe_b(4);
  std::vector<Qwen4RefLayerWeights> layers(4);

  for (uint32_t l = 0; l < 4; ++l) {
    const float ph = static_cast<float>(l) * 10.0f;
    layers[l].hc_attn = hc_attn_b[l].view(cfg, true, ph);
    if (cfg.is_qsa_layer(l)) {
      layers[l].qsa = qsa_b[l].view(D, Q_DIM, KV_DIM, cfg.qsa_head_dim, IDX_Q_DIM, cfg.indexer_head_dim, ph + 20.0f);
    } else {
      layers[l].deltanet = dn_b[l].view(D, DN_CH, DN_V, cfg.deltanet_num_v_heads, cfg.deltanet_head_v_dim, cfg.deltanet_conv_kernel, ph + 20.0f);
    }
    layers[l].hc_ffn = hc_ffn_b[l].view(cfg, true, ph + 40.0f);
    layers[l].moe = moe_b[l].view(cfg, ph + 60.0f);
  }

  // Layer-2 Engram weights (FP32 table of 64 rows)
  std::vector<float> engram_table(64 * cfg.ple_row_dim);
  fill_det(engram_table, 0.15f, 3.0f);
  const uint64_t mults[3] = {2654435761ULL, 40503ULL, 11400714819323198485ULL};
  const uint64_t vocabs[4] = {16, 16, 16, 16};
  const uint64_t offsets[4] = {0, 16, 32, 48};
  std::vector<float> w_pk(FLAT * PLE_DIM); fill_det(w_pk, 0.05f, 71.0f);
  std::vector<float> w_pv(D * PLE_DIM); fill_det(w_pv, 0.05f, 72.0f);
  std::vector<float> w_pnk(FLAT, 1.0f), w_pnq(FLAT, 1.0f), w_pnc(FLAT, 1.0f);
  std::vector<float> w_pconv(FLAT * cfg.ple_conv_kernel); fill_det(w_pconv, 0.15f, 73.0f);
  EngramWeights ew{ArcjetDType::FP32,
                   reinterpret_cast<const uint8_t*>(engram_table.data()),
                   cfg.ple_row_dim * sizeof(float),
                   mults, vocabs, offsets,
                   w_pk.data(), w_pv.data(), w_pnk.data(), w_pnq.data(),
                   w_pnc.data(), w_pconv.data()};

  HcBuf hc_head_b;
  Qwen4RefModelWeights mw{tok_embd.data(), layers.data(), &ew,
                          hc_head_b.view(cfg, false, 90.0f), lm_head.data()};

  // Helper to allocate fresh state
  struct StateBuf {
    std::vector<std::vector<float>> dn_conv, dn_ssm, kc, vc, ikr, ikp;
    std::vector<Qwen4RefLayerState> lstates;
    std::vector<float> econv;
    std::vector<uint32_t> hist;
    Qwen4RefState view(const Qwen4RefConfig& c, size_t max_t) {
      const size_t flat = c.hc_count * c.hidden_size;
      const size_t dnk = c.deltanet_num_k_heads * c.deltanet_head_k_dim;
      const size_t dnv = c.deltanet_num_v_heads * c.deltanet_head_v_dim;
      const size_t dnch = 2 * dnk + dnv;
      const size_t kvd = c.qsa_num_kv_heads * c.qsa_head_dim;
      dn_conv.resize(c.num_hidden_layers);
      dn_ssm.resize(c.num_hidden_layers);
      kc.resize(c.num_hidden_layers);
      vc.resize(c.num_hidden_layers);
      ikr.resize(c.num_hidden_layers);
      ikp.resize(c.num_hidden_layers);
      lstates.resize(c.num_hidden_layers);
      for (uint32_t l = 0; l < c.num_hidden_layers; ++l) {
        if (c.is_qsa_layer(l)) {
          kc[l].assign(max_t * kvd, 0.0f);
          vc[l].assign(max_t * kvd, 0.0f);
          ikr[l].assign(max_t * c.indexer_head_dim, 0.0f);
          ikp[l].assign((max_t / c.indexer_compress_ratio + 1) * c.indexer_head_dim, 0.0f);
          lstates[l].qsa_cache = {kc[l].data(), vc[l].data(), ikr[l].data(), ikp[l].data(), 0};
        } else {
          dn_conv[l].assign((c.deltanet_conv_kernel - 1) * dnch, 0.0f);
          dn_ssm[l].assign(c.deltanet_num_v_heads * c.deltanet_head_k_dim * c.deltanet_head_v_dim, 0.0f);
          lstates[l].dn_conv_state = dn_conv[l].data();
          lstates[l].dn_conv_pos = 0;
          lstates[l].dn_ssm_state = dn_ssm[l].data();
        }
      }
      econv.assign((c.ple_conv_kernel - 1) * c.ple_dilation * flat, 0.0f);
      hist.assign(max_t, 0);
      return {lstates.data(), econv.data(), 0, hist.data(), 0};
    }
  };

  StateBuf sb_pre, sb_dec;
  Qwen4RefState st_pre = sb_pre.view(cfg, T);
  Qwen4RefState st_dec = sb_dec.view(cfg, T);

  std::vector<float> logits_pre(T * cfg.vocab_size, 0.0f);
  std::vector<float> logits_dec(T * cfg.vocab_size, 0.0f);
  std::vector<float> rhc_pre(T * FLAT, 0.0f);
  std::vector<float> rhc_dec(T * FLAT, 0.0f);

  std::vector<float> fscr(qwen4_ref_forward_scratch_floats(cfg, T, T, true));
  std::vector<uint32_t> iscr(cfg.num_experts + cfg.num_experts_per_tok + T + 16);
  std::vector<uint8_t> mscr(T + 16);

  // Prefill all T=8 tokens at once (using chunkwise DeltaNet!)
  qwen4_ref_forward(cfg, mw, st_pre, tokens, T, T, logits_pre.data(),
                    rhc_pre.data(), fscr.data(), iscr.data(), mscr.data(), true);

  // Autoregressive step-by-step decode (T=1 x 8)
  for (size_t t = 0; t < T; ++t) {
    qwen4_ref_forward(cfg, mw, st_dec, tokens + t, 1, T,
                      logits_dec.data() + t * cfg.vocab_size,
                      rhc_dec.data() + t * FLAT,
                      fscr.data(), iscr.data(), mscr.data(), false);
  }

  float max_mag = 0.0f;
  for (size_t i = 0; i < logits_pre.size(); ++i) {
    max_mag = std::fmax(max_mag, std::fabs(logits_pre[i]));
    ASSERT_NEAR(logits_pre[i], logits_dec[i], 1e-5f);
  }
  ASSERT_TRUE(max_mag > 1e-3f);
  for (size_t i = 0; i < rhc_pre.size(); ++i) {
    ASSERT_NEAR(rhc_pre[i], rhc_dec[i], 1e-5f);
  }

  // Now verify 1-layer MTP Head prefill(T=8) == 8 sequential decode steps
  std::vector<float> mtp_en(D, 1.0f), mtp_hn(FLAT, 1.0f);
  std::vector<float> mtp_eh(D * 2 * D); fill_det(mtp_eh, 0.05f, 101.0f);
  HcBuf mtp_hca, mtp_hcf, mtp_hch;
  QsaBuf mtp_qsa;
  MoeBuf mtp_moe;
  MtpWeights mtpw{mtp_en.data(), mtp_hn.data(), mtp_eh.data(),
                  mtp_hca.view(cfg, true, 110.0f),
                  mtp_qsa.view(D, Q_DIM, KV_DIM, cfg.qsa_head_dim, IDX_Q_DIM, cfg.indexer_head_dim, 120.0f),
                  mtp_hcf.view(cfg, true, 130.0f),
                  mtp_moe.view(cfg, 140.0f),
                  mtp_hch.view(cfg, false, 150.0f)};

  std::vector<float> mtp_tok_emb(T * D);
  for (size_t t = 0; t < T; ++t) {
    std::memcpy(mtp_tok_emb.data() + t * D, tok_embd.data() + tokens[t] * D, D * sizeof(float));
  }

  std::vector<float> mkc1(T * KV_DIM, 0.0f), mvc1(T * KV_DIM, 0.0f);
  std::vector<float> mikr1(T * cfg.indexer_head_dim, 0.0f), mikp1((T / 4 + 1) * cfg.indexer_head_dim, 0.0f);
  QsaCache mc1{mkc1.data(), mvc1.data(), mikr1.data(), mikp1.data(), 0};

  std::vector<float> mkc2(T * KV_DIM, 0.0f), mvc2(T * KV_DIM, 0.0f);
  std::vector<float> mikr2(T * cfg.indexer_head_dim, 0.0f), mikp2((T / 4 + 1) * cfg.indexer_head_dim, 0.0f);
  QsaCache mc2{mkc2.data(), mvc2.data(), mikr2.data(), mikp2.data(), 0};

  std::vector<float> mtp_rhc_pre(T * FLAT, 0.0f), mtp_rhc_dec(T * FLAT, 0.0f);
  std::vector<float> mtp_log_pre(T * cfg.vocab_size, 0.0f), mtp_log_dec(T * cfg.vocab_size, 0.0f);
  std::vector<float> mtp_fscr(mtp_forward_scratch_floats(cfg, T, T));

  mtp_forward(cfg, mtpw, lm_head.data(), mtp_tok_emb.data(), rhc_pre.data(),
              mc1, mtp_rhc_pre.data(), mtp_log_pre.data(), mtp_fscr.data(),
              iscr.data(), mscr.data(), T, T);

  for (size_t t = 0; t < T; ++t) {
    mtp_forward(cfg, mtpw, lm_head.data(), mtp_tok_emb.data() + t * D,
                rhc_dec.data() + t * FLAT, mc2, mtp_rhc_dec.data() + t * FLAT,
                mtp_log_dec.data() + t * cfg.vocab_size, mtp_fscr.data(),
                iscr.data(), mscr.data(), 1, T);
  }

  float mtp_mag = 0.0f;
  for (size_t i = 0; i < mtp_log_pre.size(); ++i) {
    mtp_mag = std::fmax(mtp_mag, std::fabs(mtp_log_pre[i]));
    ASSERT_NEAR(mtp_log_pre[i], mtp_log_dec[i], 1e-5f);
  }
  ASSERT_TRUE(mtp_mag > 1e-3f);
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
