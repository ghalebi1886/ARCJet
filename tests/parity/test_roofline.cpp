#include "arcjet/format.h"
#include "arcjet/format_io.h"
#include "arcjet/repack_xe.h"
#include "arcjet/types.h"
#include "decode_graph.h"
#include "roofline.h"
#include "runner.h"
#include "test_harness.h"

#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace {

using arcjet::ArcjetDType;
using arcjet::ArcjetLayout;
using arcjet::ArcjetModelConfig;
using arcjet::ArcjetTensorDesc;
using arcjet::pack::ArcjetReader;
using arcjet::pack::ArcjetWriter;
using arcjet::pack::PlannedTensorInput;
using arcjet::pack::xe_packed_matrix_bytes;
using arcjet::models::qwen4::DecodeStageProfile;
using arcjet::models::qwen4::PrefillStageProfile;
using arcjet::models::qwen4::StageByteBudget;

struct ExpectedFixtureBytes {
  uint64_t embed_row = 0;
  uint64_t hc_total = 0;
  uint64_t dn_proj_total = 0;
  uint64_t dn_seq_weights = 0;
  uint64_t qsa_proj_total = 0;
  uint64_t qsa_seq_weights = 0;
  uint64_t moe_decode_total = 0;
  uint64_t moe_prefill_all_experts = 0;
  uint64_t moe_seq_total = 0;
  uint64_t lm_head = 0;
};

// Writes a real `.arcjet` v1 container with tiny shapes (4 layers: 3 DeltaNet + 1 QSA,
// 8 experts, top_k=2) using the exact requested weight dtype (`W4_XE`, `Q8_0_XE`, or `Q6_K_XE`)
// plus a 5th MTP layer (`blk.4.*`) that must NOT be counted in backbone stages.
std::string write_synthetic_arcjet(const std::string& tag,
                                   ArcjetDType weight_dtype,
                                   uint16_t group_size,
                                   ArcjetModelConfig& cfg_out,
                                   ExpectedFixtureBytes& exp_out) {
  cfg_out = ArcjetModelConfig{};
  cfg_out.num_hidden_layers = 4;
  cfg_out.hidden_size = 256;
  cfg_out.vocab_size = 128;
  cfg_out.full_attention_interval = 4;  // blk.0..2 = DeltaNet, blk.3 = QSA
  cfg_out.hc_count = 4;
  cfg_out.hc_lowrank = 32;
  cfg_out.ple_layer_id = 99;  // no PLE in this minimal fixture
  cfg_out.deltanet_num_k_heads = 2;
  cfg_out.deltanet_head_k_dim = 32;
  cfg_out.deltanet_num_v_heads = 4;
  cfg_out.deltanet_head_v_dim = 64;
  cfg_out.qsa_num_attention_heads = 8;
  cfg_out.qsa_num_kv_heads = 2;
  cfg_out.qsa_head_dim = 32;
  cfg_out.indexer_budget = 64;
  cfg_out.indexer_compress_ratio = 4;
  cfg_out.num_experts = 8;
  cfg_out.num_experts_per_tok = 2;
  cfg_out.moe_intermediate_size = 256;
  cfg_out.shared_expert_intermediate_size = 256;
  cfg_out.mtp_num_hidden_layers = 1;

  exp_out = ExpectedFixtureBytes{};
  const std::string path =
      (std::filesystem::temp_directory_path() / ("arcjet_test_roofline_" + tag + ".arcjet"))
          .string();
  std::remove(path.c_str());

  ArcjetWriter writer;
  std::array<uint8_t, 32> zero_sha{};
  auto r = writer.open(path, cfg_out, arcjet::header_flags::kHasMtp, zero_sha);
  if (!r.ok()) {
    throw std::runtime_error("ArcjetWriter::open failed: " + r.message());
  }

  std::vector<std::pair<uint32_t, uint64_t>> planned;
  auto add_2d = [&](const std::string& name, ArcjetDType dt, uint64_t n, uint64_t k,
                    uint16_t gs, uint16_t layer_idx, uint8_t kind) -> uint64_t {
    PlannedTensorInput p{};
    p.name = name;
    p.dtype = dt;
    p.layout = (dt == ArcjetDType::FP32) ? ArcjetLayout::ROW_MAJOR : ArcjetLayout::XE_TILE;
    p.ndim = 2;
    p.quant_group_size = (dt == ArcjetDType::FP32) ? 0 : gs;
    p.shape = {n, k, 0, 0};
    p.byte_size = (dt == ArcjetDType::FP32)
                      ? (n * k * sizeof(float))
                      : xe_packed_matrix_bytes(dt, n, k, gs, 1);
    p.layer_idx = layer_idx;
    p.group_kind = kind;
    auto idx = writer.add_tensor_plan(p);
    if (!idx.ok()) throw std::runtime_error("add_tensor_plan failed: " + idx.message());
    planned.emplace_back(idx.value(), p.byte_size);
    return p.byte_size;
  };
  auto add_1d_f32 = [&](const std::string& name, uint64_t n, uint16_t layer_idx,
                        uint8_t kind) -> uint64_t {
    PlannedTensorInput p{};
    p.name = name;
    p.dtype = ArcjetDType::FP32;
    p.layout = ArcjetLayout::ROW_MAJOR;
    p.ndim = 1;
    p.shape = {n, 0, 0, 0};
    p.byte_size = n * sizeof(float);
    p.layer_idx = layer_idx;
    p.group_kind = kind;
    auto idx = writer.add_tensor_plan(p);
    if (!idx.ok()) throw std::runtime_error("add_tensor_plan failed: " + idx.message());
    planned.emplace_back(idx.value(), p.byte_size);
    return p.byte_size;
  };
  auto add_3d = [&](const std::string& name, ArcjetDType dt, uint64_t e, uint64_t n, uint64_t k,
                    uint16_t gs, uint16_t layer_idx, uint8_t kind) -> uint64_t {
    PlannedTensorInput p{};
    p.name = name;
    p.dtype = dt;
    p.layout = ArcjetLayout::XE_TILE;
    p.ndim = 3;
    p.quant_group_size = gs;
    p.shape = {e, n, k, 0};
    p.byte_size = xe_packed_matrix_bytes(dt, n, k, gs, e);
    p.layer_idx = layer_idx;
    p.group_kind = kind;
    auto idx = writer.add_tensor_plan(p);
    if (!idx.ok()) throw std::runtime_error("add_tensor_plan failed: " + idx.message());
    planned.emplace_back(idx.value(), p.byte_size);
    return p.byte_size;
  };

  const uint64_t H = cfg_out.hidden_size;
  const uint64_t flat = cfg_out.hc_count * H;

  // Global Arena 0
  const uint64_t emb_total = add_2d("token_embd.weight", ArcjetDType::Q8_0_XE, cfg_out.vocab_size,
                                    H, 32, 0, 0);
  exp_out.embed_row = emb_total / cfg_out.vocab_size;

  exp_out.lm_head = add_2d("output.weight", ArcjetDType::Q8_0_XE, cfg_out.vocab_size, H, 32, 0, 0);
  exp_out.hc_total += add_1d_f32("output_hc_norm.weight", flat, 0, 0);
  exp_out.hc_total +=
      add_2d("output_hc_down.weight", ArcjetDType::Q8_0_XE, cfg_out.hc_lowrank, flat, 32, 0, 0);
  exp_out.hc_total +=
      add_2d("output_hc_up.weight", ArcjetDType::Q8_0_XE, flat, cfg_out.hc_lowrank, 32, 0, 0);

  // Backbone layers 0..3
  for (uint32_t l = 0; l < cfg_out.num_hidden_layers; ++l) {
    const std::string pfx = "blk." + std::to_string(l) + ".";
    const bool is_qsa = ((l % cfg_out.full_attention_interval) ==
                         (cfg_out.full_attention_interval - 1u));

    for (const char* sub : {"hc_attn", "hc_ffn"}) {
      exp_out.hc_total += add_1d_f32(pfx + sub + "_norm.weight", flat, static_cast<uint16_t>(l), 1);
      exp_out.hc_total += add_2d(pfx + sub + "_down_inject.weight", ArcjetDType::Q8_0_XE,
                                 cfg_out.hc_lowrank + cfg_out.hc_count, flat, 32,
                                 static_cast<uint16_t>(l), 1);
      exp_out.hc_total += add_2d(pfx + sub + "_up.weight", ArcjetDType::Q8_0_XE, flat,
                                 cfg_out.hc_lowrank, 32, static_cast<uint16_t>(l), 1);
    }

    if (!is_qsa) {
      const uint64_t conv_ch = cfg_out.deltanet_num_k_heads * cfg_out.deltanet_head_k_dim * 2 +
                               cfg_out.deltanet_num_v_heads * cfg_out.deltanet_head_v_dim;
      const uint64_t v_dim = cfg_out.deltanet_num_v_heads * cfg_out.deltanet_head_v_dim;
      exp_out.dn_proj_total += add_2d(pfx + "attn_qkv_gate.weight", weight_dtype, conv_ch + v_dim,
                                      H, group_size, static_cast<uint16_t>(l), 1);
      exp_out.dn_proj_total += add_2d(pfx + "ssm_beta_alpha.weight", weight_dtype,
                                      2 * cfg_out.deltanet_num_v_heads, H, group_size,
                                      static_cast<uint16_t>(l), 1);
      exp_out.dn_proj_total += add_2d(pfx + "ssm_out.weight", weight_dtype, H, v_dim, group_size,
                                      static_cast<uint16_t>(l), 1);
      exp_out.dn_seq_weights +=
          add_1d_f32(pfx + "ssm_dt.bias", cfg_out.deltanet_num_v_heads, static_cast<uint16_t>(l), 1);
      exp_out.dn_seq_weights +=
          add_1d_f32(pfx + "ssm_a", cfg_out.deltanet_num_v_heads, static_cast<uint16_t>(l), 1);
      exp_out.dn_seq_weights +=
          add_2d(pfx + "ssm_conv1d.weight", ArcjetDType::FP32, conv_ch, 4, 0,
                 static_cast<uint16_t>(l), 1);
      exp_out.dn_seq_weights += add_1d_f32(pfx + "ssm_norm.weight", cfg_out.deltanet_head_v_dim,
                                           static_cast<uint16_t>(l), 1);
    } else {
      const uint64_t q_dim = cfg_out.qsa_num_attention_heads * cfg_out.qsa_head_dim;
      const uint64_t kv_dim = cfg_out.qsa_num_kv_heads * cfg_out.qsa_head_dim;
      exp_out.qsa_proj_total += add_2d(pfx + "attn_q.weight", weight_dtype, q_dim * 2, H,
                                       group_size, static_cast<uint16_t>(l), 1);
      exp_out.qsa_proj_total += add_2d(pfx + "attn_k.weight", weight_dtype, kv_dim, H, group_size,
                                       static_cast<uint16_t>(l), 1);
      exp_out.qsa_proj_total += add_2d(pfx + "attn_v.weight", weight_dtype, kv_dim, H, group_size,
                                       static_cast<uint16_t>(l), 1);
      exp_out.qsa_proj_total += add_2d(pfx + "attn_output.weight", weight_dtype, H, q_dim,
                                       group_size, static_cast<uint16_t>(l), 1);
      exp_out.qsa_proj_total += add_2d(pfx + "indexer.q_proj.weight", weight_dtype, 64, H,
                                       group_size, static_cast<uint16_t>(l), 1);
      exp_out.qsa_proj_total += add_2d(pfx + "indexer.k_proj.weight", weight_dtype, 32, H,
                                       group_size, static_cast<uint16_t>(l), 1);
      exp_out.qsa_seq_weights += add_1d_f32(pfx + "attn_q_norm.weight", cfg_out.qsa_head_dim,
                                            static_cast<uint16_t>(l), 1);
      exp_out.qsa_seq_weights += add_1d_f32(pfx + "attn_k_norm.weight", cfg_out.qsa_head_dim,
                                            static_cast<uint16_t>(l), 1);
      exp_out.qsa_seq_weights +=
          add_1d_f32(pfx + "indexer.q_norm.weight", 32, static_cast<uint16_t>(l), 1);
      exp_out.qsa_seq_weights +=
          add_1d_f32(pfx + "indexer.k_norm.weight", 32, static_cast<uint16_t>(l), 1);
    }

    // MoE
    const uint64_t router_b = add_2d(pfx + "ffn_gate_inp.weight", ArcjetDType::FP32,
                                     cfg_out.num_experts, H, 0, static_cast<uint16_t>(l), 1);
    const uint64_t eg_b = add_3d(pfx + "ffn_gate_exps.weight", weight_dtype, cfg_out.num_experts,
                                 cfg_out.moe_intermediate_size, H, group_size,
                                 static_cast<uint16_t>(l), 1);
    const uint64_t eu_b = add_3d(pfx + "ffn_up_exps.weight", weight_dtype, cfg_out.num_experts,
                                 cfg_out.moe_intermediate_size, H, group_size,
                                 static_cast<uint16_t>(l), 1);
    const uint64_t ed_b = add_3d(pfx + "ffn_down_exps.weight", weight_dtype, cfg_out.num_experts,
                                 H, cfg_out.moe_intermediate_size, group_size,
                                 static_cast<uint16_t>(l), 1);
    const uint64_t sg_b = add_2d(pfx + "ffn_gate_shexp.weight", weight_dtype,
                                 cfg_out.shared_expert_intermediate_size, H, group_size,
                                 static_cast<uint16_t>(l), 1);
    const uint64_t su_b = add_2d(pfx + "ffn_up_shexp.weight", weight_dtype,
                                 cfg_out.shared_expert_intermediate_size, H, group_size,
                                 static_cast<uint16_t>(l), 1);
    const uint64_t sd_b = add_2d(pfx + "ffn_down_shexp.weight", weight_dtype, H,
                                 cfg_out.shared_expert_intermediate_size, group_size,
                                 static_cast<uint16_t>(l), 1);
    exp_out.moe_seq_total +=
        add_1d_f32(pfx + "ffn_gate_inp_shexp.weight", H, static_cast<uint16_t>(l), 1);

    const uint64_t exps_all = eg_b + eu_b + ed_b;
    const uint64_t exps_active =
        (exps_all / cfg_out.num_experts) * cfg_out.num_experts_per_tok;
    exp_out.moe_decode_total += router_b + exps_active + sg_b + su_b + sd_b;
    exp_out.moe_prefill_all_experts += router_b + exps_all + sg_b + su_b + sd_b;
  }

  // Extra MTP layer (blk.4.*) — must be ignored by backbone stage byte accounting!
  add_2d("blk.4.ffn_gate_inp.weight", ArcjetDType::FP32, cfg_out.num_experts, H, 0, 4, 2);
  add_3d("blk.4.ffn_gate_exps.weight", weight_dtype, cfg_out.num_experts,
         cfg_out.moe_intermediate_size, H, group_size, 4, 2);

  r = writer.begin_arenas();
  if (!r.ok()) throw std::runtime_error("begin_arenas failed: " + r.message());
  for (const auto& [idx, sz] : planned) {
    std::vector<uint8_t> zeros(static_cast<size_t>(sz), 0u);
    r = writer.write_tensor(idx, zeros.data(), zeros.size());
    if (!r.ok()) throw std::runtime_error("write_tensor failed: " + r.message());
  }
  r = writer.finalize();
  if (!r.ok()) throw std::runtime_error("finalize failed: " + r.message());
  return path;
}

void verify_dtype_accounting(const std::string& tag, ArcjetDType dt, uint16_t gs) {
  ArcjetModelConfig cfg{};
  ExpectedFixtureBytes exp{};
  const std::string path = write_synthetic_arcjet(tag, dt, gs, cfg, exp);

  // seq_len = 48 (<= indexer_budget=64, unpruned)
  auto dec_res = arcjet::models::qwen4::derive_decode_stage_bytes_from_file(path, /*seq_len=*/48u);
  ASSERT_TRUE(dec_res.ok());
  const StageByteBudget& d = dec_res.value();

  ASSERT_EQ(d.embed_and_hc_init, exp.embed_row);
  ASSERT_EQ(d.hc_norm_and_proj, exp.hc_total);
  ASSERT_EQ(d.deltanet_proj, exp.dn_proj_total);
  ASSERT_EQ(d.qsa_proj, exp.qsa_proj_total);
  ASSERT_EQ(d.moe_gemv, exp.moe_decode_total);
  ASSERT_EQ(d.moe_seq, exp.moe_seq_total);
  ASSERT_EQ(d.lm_head, exp.lm_head);
  ASSERT_EQ(d.logits_copy, uint64_t(cfg.vocab_size) * sizeof(float));

  // Verify DeltaNet recurrent state bytes (3 DeltaNet layers, read+write FP32)
  const uint64_t conv_ch = cfg.deltanet_num_k_heads * cfg.deltanet_head_k_dim * 2 +
                           cfg.deltanet_num_v_heads * cfg.deltanet_head_v_dim;
  const uint64_t expected_dn_state =
      3ULL * 2ULL *
      (uint64_t(cfg.deltanet_num_v_heads) * cfg.deltanet_head_k_dim * cfg.deltanet_head_v_dim +
       3ULL * conv_ch) *
      sizeof(float);
  ASSERT_EQ(d.deltanet_seq, exp.dn_seq_weights + expected_dn_state);

  // Verify QSA necessary K/V bytes (1 QSA layer, 48 visible tokens + 1 write, FP16, unique KV heads)
  const uint64_t kv_tok_bytes =
      2ULL * cfg.qsa_num_kv_heads * cfg.qsa_head_dim * sizeof(uint16_t);
  const uint64_t expected_qsa_kv = 1ULL * (48ULL + 1ULL) * kv_tok_bytes;
  ASSERT_EQ(d.qsa_seq, exp.qsa_seq_weights + expected_qsa_kv);
  // GQA ratio = 8 / 2 = 4x duplication in current flash decode
  ASSERT_EQ(d.qsa_seq_current_duplicated_bytes, 1ULL * 48ULL * kv_tok_bytes * 4ULL);

  // Verify pruning clamp when seq_len > indexer_budget (seq_len = 256 > budget 64)
  auto dec_pruned =
      arcjet::models::qwen4::derive_decode_stage_bytes_from_file(path, /*seq_len=*/256u);
  ASSERT_TRUE(dec_pruned.ok());
  const uint64_t expected_pruned_kv =
      1ULL * (64ULL + 1ULL) * kv_tok_bytes +
      1ULL * (256ULL / 4ULL) * 32ULL * sizeof(uint16_t);  // idx_k_pool scan
  ASSERT_EQ(dec_pruned.value().qsa_seq, exp.qsa_seq_weights + expected_pruned_kv);

  // Prefill T=256 (with E=8, k=2, (6/8)^256 ~ 1e-32 -> all 8 experts touched)
  auto pref_res =
      arcjet::models::qwen4::derive_prefill_stage_bytes_from_file(path, /*num_tokens=*/256u);
  ASSERT_TRUE(pref_res.ok());
  const StageByteBudget& p = pref_res.value();
  ASSERT_EQ(p.hc_norm_and_proj, exp.hc_total);
  ASSERT_EQ(p.deltanet_proj, exp.dn_proj_total);
  ASSERT_EQ(p.qsa_proj, exp.qsa_proj_total);
  ASSERT_EQ(p.moe_gemv, exp.moe_prefill_all_experts);
  ASSERT_EQ(p.lm_head, exp.lm_head);
  ASSERT_TRUE(p.moe_gemv > d.moe_gemv);  // all experts > top_k experts

  std::remove(path.c_str());
}

}  // namespace

ARCJET_TEST(roofline_byte_accounting_w4_q8_q6) {
  // Ticket 01 AC #2: pin derivation across at least three dtypes (W4_XE, Q8_0_XE, Q6_K_XE).
  verify_dtype_accounting("w4_xe", ArcjetDType::W4_XE, 32);
  verify_dtype_accounting("q8_0_xe", ArcjetDType::Q8_0_XE, 32);
  verify_dtype_accounting("q6_k_xe", ArcjetDType::Q6_K_XE, 256);

  // Also verify monotonicity across dtypes on identical shapes: W4_XE < Q6_K_XE < Q8_0_XE.
  ArcjetModelConfig c4{}, c6{}, c8{};
  ExpectedFixtureBytes e4{}, e6{}, e8{};
  const std::string p4 = write_synthetic_arcjet("cmp_w4", ArcjetDType::W4_XE, 32, c4, e4);
  const std::string p6 = write_synthetic_arcjet("cmp_q6", ArcjetDType::Q6_K_XE, 256, c6, e6);
  const std::string p8 = write_synthetic_arcjet("cmp_q8", ArcjetDType::Q8_0_XE, 32, c8, e8);
  auto b4 = arcjet::models::qwen4::derive_decode_stage_bytes_from_file(p4, 48u);
  auto b6 = arcjet::models::qwen4::derive_decode_stage_bytes_from_file(p6, 48u);
  auto b8 = arcjet::models::qwen4::derive_decode_stage_bytes_from_file(p8, 48u);
  ASSERT_TRUE(b4.ok() && b6.ok() && b8.ok());
  ASSERT_TRUE(b4.value().moe_gemv < b6.value().moe_gemv);
  ASSERT_TRUE(b6.value().moe_gemv < b8.value().moe_gemv);
  std::remove(p4.c_str());
  std::remove(p6.c_str());
  std::remove(p8.c_str());
}

ARCJET_TEST(roofline_table_formatting) {
  DecodeStageProfile dp{};
  dp.seq_pos = 2176;
  dp.hc_norm_and_proj_us = 13780.0;
  dp.deltanet_proj_us = 15490.0;
  dp.moe_gemv_us = 20390.0;
  dp.lm_head_us = 5640.0;
  dp.gpu_total_us = 69300.0;
  dp.host_wall_us = 70000.0;

  StageByteBudget sb{};
  sb.hc_norm_and_proj = 367ULL * 1000 * 1000;
  sb.deltanet_proj = 402ULL * 1000 * 1000;
  sb.moe_gemv = 601ULL * 1000 * 1000;
  sb.lm_head = 540ULL * 1000 * 1000;

  const std::string tbl = arcjet::models::qwen4::format_decode_roofline_table(dp, sb);
  ASSERT_TRUE(tbl.find("hc_norm+proj") != std::string::npos);
  ASSERT_TRUE(tbl.find("lm_head") != std::string::npos);
  ASSERT_TRUE(tbl.find("GB/s") != std::string::npos);
  ASSERT_TRUE(tbl.find("93.51") != std::string::npos);

  PrefillStageProfile pp{};
  pp.num_tokens = 512;
  pp.moe_gemm_us = 1483800.0;
  pp.gpu_total_us = 2228700.0;
  pp.host_wall_us = 2230000.0;
  const std::string ptbl = arcjet::models::qwen4::format_prefill_roofline_table(pp, sb);
  ASSERT_TRUE(ptbl.find("moe_gemm") != std::string::npos);
  ASSERT_TRUE(ptbl.find("GB/s") != std::string::npos);
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
