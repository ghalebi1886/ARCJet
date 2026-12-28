#include "test_harness.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include "arcjet/cpu_ops.h"
#include "arcjet/format.h"
#include "arcjet/format_io.h"
#include "arcjet/repack_xe.h"
#include "runner.h"

namespace {

struct CosineStats {
  double cos_sim = 0.0;
  double max_abs_err = 0.0;
};

CosineStats compare_vecs(const std::vector<float>& ref, const std::vector<float>& cand) {
  CosineStats st{};
  double dot = 0.0, nr = 0.0, nc = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double r = ref[i];
    const double c = cand[i];
    dot += r * c;
    nr += r * r;
    nc += c * c;
    const double e = std::fabs(r - c);
    if (e > st.max_abs_err) st.max_abs_err = e;
  }
  st.cos_sim = (nr > 0.0 && nc > 0.0) ? (dot / (std::sqrt(nr) * std::sqrt(nc))) : 0.0;
  return st;
}

std::vector<float> rand_f32(std::mt19937& rng, size_t n, float scale) {
  std::uniform_real_distribution<float> dist(-scale, scale);
  std::vector<float> v(n);
  for (auto& x : v) x = dist(rng);
  return v;
}

// Helper to pack a 2D FP32 matrix into an *_XE format AND return the exact dequantized FP32
// matrix so the CPU reference uses bit-identical dequantized weights!
struct PackedTensor {
  arcjet::pack::PlannedTensorInput plan;
  std::vector<uint8_t> bytes;
  std::vector<float> dequant_f32;
};

PackedTensor make_packed_2d(const std::string& name, const std::vector<float>& src, uint32_t N,
                            uint32_t K, arcjet::ArcjetDType dtype, uint16_t group_size,
                            uint16_t layer_idx, uint8_t group_kind) {
  PackedTensor pt;
  pt.plan.name = name;
  pt.plan.dtype = dtype;
  pt.plan.ndim = 2;
  pt.plan.quant_group_size = group_size;
  pt.plan.shape = {N, K, 1, 1};
  pt.plan.layer_idx = layer_idx;
  pt.plan.group_kind = group_kind;

  if (dtype == arcjet::ArcjetDType::FP32) {
    pt.plan.layout = arcjet::ArcjetLayout::ROW_MAJOR;
    pt.bytes.resize(src.size() * sizeof(float));
    std::memcpy(pt.bytes.data(), src.data(), pt.bytes.size());
    pt.dequant_f32 = src;
  } else {
    pt.plan.layout = (dtype == arcjet::ArcjetDType::FP16_XE)
                         ? arcjet::ArcjetLayout::XE_VNNI2
                         : ((dtype == arcjet::ArcjetDType::W8_XE ||
                             dtype == arcjet::ArcjetDType::Q8_0_XE)
                                ? arcjet::ArcjetLayout::XE_VNNI4
                                : arcjet::ArcjetLayout::XE_SG8_NIBBLE);
    auto r = arcjet::pack::quantize_f32_to_xe(dtype, group_size, N, K, src.data(), pt.bytes);
    ASSERT_TRUE(r.ok());
    pt.dequant_f32.resize(static_cast<size_t>(N) * K);
    ASSERT_TRUE(arcjet::cpu::dequant_matrix(dtype, pt.bytes.data(), pt.dequant_f32.data(), N, K,
                                            group_size, false));
  }
  pt.plan.byte_size = pt.bytes.size();
  return pt;
}

PackedTensor make_packed_3d_exps(const std::string& name, const std::vector<float>& src,
                                 uint32_t E, uint32_t N, uint32_t K, arcjet::ArcjetDType dtype,
                                 uint16_t group_size, uint16_t layer_idx) {
  PackedTensor pt;
  pt.plan.name = name;
  pt.plan.dtype = dtype;
  pt.plan.layout = (dtype == arcjet::ArcjetDType::W8_XE || dtype == arcjet::ArcjetDType::Q8_0_XE)
                       ? arcjet::ArcjetLayout::XE_VNNI4
                       : arcjet::ArcjetLayout::XE_SG8_NIBBLE;
  pt.plan.ndim = 3;
  pt.plan.quant_group_size = group_size;
  pt.plan.shape = {E, N, K, 1};
  pt.plan.layer_idx = layer_idx;
  pt.plan.group_kind = 1;

  pt.dequant_f32.resize(static_cast<size_t>(E) * N * K);
  for (uint32_t e = 0; e < E; ++e) {
    std::vector<uint8_t> pe;
    auto r = arcjet::pack::quantize_f32_to_xe(dtype, group_size, N, K,
                                              src.data() + static_cast<size_t>(e) * N * K, pe);
    ASSERT_TRUE(r.ok());
    ASSERT_TRUE(arcjet::cpu::dequant_matrix(
        dtype, pe.data(), pt.dequant_f32.data() + static_cast<size_t>(e) * N * K, N, K, group_size,
        false));
    pt.bytes.insert(pt.bytes.end(), pe.begin(), pe.end());
  }
  pt.plan.byte_size = pt.bytes.size();
  return pt;
}

PackedTensor make_f32_1d(const std::string& name, const std::vector<float>& src,
                         uint16_t layer_idx, uint8_t group_kind) {
  PackedTensor pt;
  pt.plan.name = name;
  pt.plan.dtype = arcjet::ArcjetDType::FP32;
  pt.plan.layout = arcjet::ArcjetLayout::ROW_MAJOR;
  pt.plan.ndim = 1;
  pt.plan.shape = {src.size(), 1, 1, 1};
  pt.plan.layer_idx = layer_idx;
  pt.plan.group_kind = group_kind;
  pt.bytes.resize(src.size() * sizeof(float));
  std::memcpy(pt.bytes.data(), src.data(), pt.bytes.size());
  pt.plan.byte_size = pt.bytes.size();
  pt.dequant_f32 = src;
  return pt;
}

}  // namespace

ARCJET_TEST(gpu_4layer_mini_qwen4_end_to_end_parity) {
  namespace fs = std::filesystem;
  const fs::path model_path = fs::temp_directory_path() / "arcjet_t05_mini_qwen4.arcjet";
  const fs::path engram_path = fs::temp_directory_path() / "arcjet_t05_mini_qwen4.arcjet-engram";

  // 4-layer mini Qwen4 matching real architecture:
  // Layers 0, 1, 2 = Gated DeltaNet; Layer 1 = Engram (PLE); Layer 3 = QSA!
  arcjet::ArcjetModelConfig mcfg{};
  mcfg.num_hidden_layers = 4;
  mcfg.hidden_size = 128;
  mcfg.vocab_size = 256;
  mcfg.rms_norm_eps = 1e-6f;
  mcfg.max_position_embeddings = 256;
  mcfg.full_attention_interval = 4;
  mcfg.hc_count = 4;
  mcfg.hc_lowrank = 32;
  mcfg.ple_layer_id = 1;  // Dynamic PLE at layer 1 just like real GGUF!
  mcfg.deltanet_num_k_heads = 4;
  mcfg.deltanet_head_k_dim = 32;
  mcfg.deltanet_num_v_heads = 8;
  mcfg.deltanet_head_v_dim = 32;
  mcfg.qsa_num_attention_heads = 8;
  mcfg.qsa_num_kv_heads = 2;
  mcfg.qsa_head_dim = 64;
  mcfg.qsa_rotary_dim = 16;
  mcfg.qsa_rope_theta = 1e7f;
  mcfg.indexer_budget = 64;
  mcfg.indexer_compress_ratio = 4;
  mcfg.num_experts = 16;
  mcfg.num_experts_per_tok = 4;
  mcfg.moe_intermediate_size = 64;
  mcfg.shared_expert_intermediate_size = 64;
  mcfg.mtp_num_hidden_layers = 0;

  constexpr uint32_t D = 128, HC = 4, FLAT = HC * D, LR = 32;
  constexpr uint32_t DN_HK = 4, DN_DK = 32, DN_HV = 8, DN_DV = 32;
  constexpr uint32_t DN_KDIM = DN_HK * DN_DK, DN_VDIM = DN_HV * DN_DV;
  constexpr uint32_t DN_CCH = 2 * DN_KDIM + DN_VDIM;  // 512
  constexpr uint32_t QSA_HQ = 8, QSA_HKV = 2, QSA_HD = 64;
  constexpr uint32_t IDX_HQ = 4, IDX_HD = 32;
  constexpr uint32_t NE = 16, MI = 64, SI = 64, V = 256;
  // PLE: 2 heads (1 bigram + 1 trigram) * 128 = 256 (row_dim=128 per ADR-0002)
  constexpr uint32_t PLE_ROW_DIM = 128, PLE_HEADS_PER_NG = 1, PLE_NGRAM = 3;
  constexpr uint32_t PLE_TOTAL_HEADS = (PLE_NGRAM - 1) * PLE_HEADS_PER_NG;  // 2
  constexpr uint32_t PLE_DIM = PLE_TOTAL_HEADS * PLE_ROW_DIM;              // 256

  std::mt19937 rng(4242);
  std::vector<PackedTensor> all_tensors;
  auto add = [&](PackedTensor pt) -> size_t {
    all_tensors.push_back(std::move(pt));
    return all_tensors.size() - 1;
  };

  // Arena 0: token_embd (W8_XE), output_hc_*, output.weight (Q6_K_XE? K=128<256 so use W8_XE/FP16_XE)
  const size_t i_tok = add(make_packed_2d("token_embd.weight", rand_f32(rng, V * D, 0.2f), V, D,
                                          arcjet::ArcjetDType::W8_XE, 32, 0, 0));
  const size_t i_ohc_n =
      add(make_f32_1d("output_hc_norm.weight", rand_f32(rng, FLAT, 1.0f), 0, 0));
  const size_t i_ohc_d = add(make_packed_2d("output_hc_down.weight", rand_f32(rng, LR * FLAT, 0.08f),
                                            LR, FLAT, arcjet::ArcjetDType::Q8_0_XE, 32, 0, 0));
  const size_t i_ohc_u = add(make_packed_2d("output_hc_up.weight", rand_f32(rng, FLAT * LR, 0.08f),
                                            FLAT, LR, arcjet::ArcjetDType::FP16_XE, 0, 0, 0));
  const size_t i_out = add(make_packed_2d("output.weight", rand_f32(rng, V * D, 0.1f), V, D,
                                          arcjet::ArcjetDType::W8_XE, 32, 0, 0));

  struct LayerIdx {
    size_t hca_n, hca_di, hca_u;
    size_t hcf_n, hcf_di, hcf_u;
    // DeltaNet
    size_t dn_qkvz, dn_ba, dn_dt, dn_a, dn_conv, dn_norm, dn_out;
    // QSA
    size_t q_w, k_w, v_w, o_w, qn, kn, iq_w, ik_w, iqn, ikn;
    // MoE
    size_t moe_r, moe_eg, moe_eu, moe_ed, sh_s, sh_g, sh_u, sh_d;
  };
  std::vector<LayerIdx> lidx(4);
  size_t ple_key_i = 0, ple_val_i = 0, ple_nk_i = 0, ple_nq_i = 0, ple_nc_i = 0, ple_conv_i = 0;

  for (uint32_t l = 0; l < 4; ++l) {
    const std::string pfx = "blk." + std::to_string(l) + ".";
    auto& li = lidx[l];
    li.hca_n = add(make_f32_1d(pfx + "hc_attn_norm.weight", rand_f32(rng, FLAT, 1.0f), l, 1));
    // Non-multiple-of-8 N = 32 + 4 = 36!
    li.hca_di = add(make_packed_2d(pfx + "hc_attn_down_inject.weight",
                                   rand_f32(rng, (LR + HC) * FLAT, 0.08f), LR + HC, FLAT,
                                   arcjet::ArcjetDType::Q8_0_XE, 32, l, 1));
    li.hca_u = add(make_packed_2d(pfx + "hc_attn_up.weight", rand_f32(rng, FLAT * LR, 0.08f), FLAT,
                                  LR, arcjet::ArcjetDType::FP16_XE, 0, l, 1));

    li.hcf_n = add(make_f32_1d(pfx + "hc_ffn_norm.weight", rand_f32(rng, FLAT, 1.0f), l, 1));
    li.hcf_di = add(make_packed_2d(pfx + "hc_ffn_down_inject.weight",
                                   rand_f32(rng, (LR + HC) * FLAT, 0.08f), LR + HC, FLAT,
                                   arcjet::ArcjetDType::Q8_0_XE, 32, l, 1));
    li.hcf_u = add(make_packed_2d(pfx + "hc_ffn_up.weight", rand_f32(rng, FLAT * LR, 0.08f), FLAT,
                                  LR, arcjet::ArcjetDType::FP16_XE, 0, l, 1));

    if (l == mcfg.ple_layer_id) {
      ple_key_i = add(make_packed_2d(pfx + "ple_key.weight", rand_f32(rng, FLAT * PLE_DIM, 0.08f),
                                     FLAT, PLE_DIM, arcjet::ArcjetDType::FP16_XE, 0, l, 1));
      ple_val_i = add(make_packed_2d(pfx + "ple_value.weight", rand_f32(rng, D * PLE_DIM, 0.08f), D,
                                     PLE_DIM, arcjet::ArcjetDType::FP16_XE, 0, l, 1));
      ple_nk_i = add(make_f32_1d(pfx + "ple_norm_key.weight", rand_f32(rng, FLAT, 1.0f), l, 1));
      ple_nq_i = add(make_f32_1d(pfx + "ple_norm_query.weight", rand_f32(rng, FLAT, 1.0f), l, 1));
      ple_nc_i = add(make_f32_1d(pfx + "ple_norm_conv.weight", rand_f32(rng, FLAT, 1.0f), l, 1));
      PackedTensor pc = make_packed_2d(pfx + "ple_conv1d.weight", rand_f32(rng, FLAT * 4, 0.2f),
                                       FLAT, 4, arcjet::ArcjetDType::FP32, 0, l, 1);
      ple_conv_i = add(std::move(pc));
    }

    if (l == 3) {
      // QSA layer
      li.q_w = add(make_packed_2d(pfx + "attn_q.weight",
                                  rand_f32(rng, QSA_HQ * QSA_HD * 2 * D, 0.08f), QSA_HQ * QSA_HD * 2,
                                  D, arcjet::ArcjetDType::Q8_0_XE, 32, l, 1));
      li.k_w = add(make_packed_2d(pfx + "attn_k.weight", rand_f32(rng, QSA_HKV * QSA_HD * D, 0.08f),
                                  QSA_HKV * QSA_HD, D, arcjet::ArcjetDType::Q8_0_XE, 32, l, 1));
      li.v_w = add(make_packed_2d(pfx + "attn_v.weight", rand_f32(rng, QSA_HKV * QSA_HD * D, 0.08f),
                                  QSA_HKV * QSA_HD, D, arcjet::ArcjetDType::Q8_0_XE, 32, l, 1));
      li.o_w = add(make_packed_2d(pfx + "attn_output.weight",
                                  rand_f32(rng, D * QSA_HQ * QSA_HD, 0.08f), D, QSA_HQ * QSA_HD,
                                  arcjet::ArcjetDType::Q8_0_XE, 32, l, 1));
      li.qn = add(make_f32_1d(pfx + "attn_q_norm.weight", rand_f32(rng, QSA_HD, 1.0f), l, 1));
      li.kn = add(make_f32_1d(pfx + "attn_k_norm.weight", rand_f32(rng, QSA_HD, 1.0f), l, 1));
      li.iq_w = add(make_packed_2d(pfx + "indexer.q_proj.weight",
                                   rand_f32(rng, IDX_HQ * IDX_HD * D, 0.08f), IDX_HQ * IDX_HD, D,
                                   arcjet::ArcjetDType::FP16_XE, 0, l, 1));
      li.ik_w = add(make_packed_2d(pfx + "indexer.k_proj.weight", rand_f32(rng, IDX_HD * D, 0.08f),
                                   IDX_HD, D, arcjet::ArcjetDType::FP16_XE, 0, l, 1));
      li.iqn = add(make_f32_1d(pfx + "indexer.q_norm.weight", rand_f32(rng, IDX_HD, 1.0f), l, 1));
      li.ikn = add(make_f32_1d(pfx + "indexer.k_norm.weight", rand_f32(rng, IDX_HD, 1.0f), l, 1));
    } else {
      // DeltaNet layer
      li.dn_qkvz = add(make_packed_2d(pfx + "attn_qkv_gate.weight",
                                      rand_f32(rng, (DN_CCH + DN_VDIM) * D, 0.08f), DN_CCH + DN_VDIM,
                                      D, arcjet::ArcjetDType::W4_XE, 32, l, 1));
      li.dn_ba = add(make_packed_2d(pfx + "ssm_beta_alpha.weight",
                                    rand_f32(rng, 2 * DN_HV * D, 0.08f), 2 * DN_HV, D,
                                    arcjet::ArcjetDType::Q8_0_XE, 32, l, 1));
      li.dn_dt = add(make_f32_1d(pfx + "ssm_dt.bias", rand_f32(rng, DN_HV, 0.3f), l, 1));
      li.dn_a = add(make_f32_1d(pfx + "ssm_a", std::vector<float>(DN_HV, -0.4f), l, 1));
      li.dn_conv = add(make_packed_2d(pfx + "ssm_conv1d.weight", rand_f32(rng, DN_CCH * 4, 0.2f),
                                      DN_CCH, 4, arcjet::ArcjetDType::FP32, 0, l, 1));
      li.dn_norm = add(make_f32_1d(pfx + "ssm_norm.weight", rand_f32(rng, DN_DV, 1.0f), l, 1));
      li.dn_out = add(make_packed_2d(pfx + "ssm_out.weight", rand_f32(rng, D * DN_VDIM, 0.08f), D,
                                     DN_VDIM, arcjet::ArcjetDType::Q8_0_XE, 32, l, 1));
    }

    // MoE + Shared Expert
    li.moe_r = add(make_packed_2d(pfx + "ffn_gate_inp.weight", rand_f32(rng, NE * D, 0.15f), NE, D,
                                  arcjet::ArcjetDType::FP32, 0, l, 1));
    li.moe_eg = add(make_packed_3d_exps(pfx + "ffn_gate_exps.weight",
                                        rand_f32(rng, NE * MI * D, 0.08f), NE, MI, D,
                                        arcjet::ArcjetDType::W4_XE, 32, l));
    li.moe_eu = add(make_packed_3d_exps(pfx + "ffn_up_exps.weight",
                                        rand_f32(rng, NE * MI * D, 0.08f), NE, MI, D,
                                        arcjet::ArcjetDType::W4_XE, 32, l));
    li.moe_ed = add(make_packed_3d_exps(pfx + "ffn_down_exps.weight",
                                        rand_f32(rng, NE * D * MI, 0.08f), NE, D, MI,
                                        arcjet::ArcjetDType::W4_XE, 32, l));
    li.sh_s = add(make_f32_1d(pfx + "ffn_gate_inp_shexp.weight", rand_f32(rng, D, 0.15f), l, 1));
    li.sh_g = add(make_packed_2d(pfx + "ffn_gate_shexp.weight", rand_f32(rng, SI * D, 0.08f), SI, D,
                                 arcjet::ArcjetDType::Q8_0_XE, 32, l, 1));
    li.sh_u = add(make_packed_2d(pfx + "ffn_up_shexp.weight", rand_f32(rng, SI * D, 0.08f), SI, D,
                                 arcjet::ArcjetDType::Q8_0_XE, 32, l, 1));
    li.sh_d = add(make_packed_2d(pfx + "ffn_down_shexp.weight", rand_f32(rng, D * SI, 0.08f), D, SI,
                                 arcjet::ArcjetDType::Q8_0_XE, 32, l, 1));
  }

  // Write .arcjet container
  {
    arcjet::pack::ArcjetWriter wr;
    std::array<uint8_t, 32> zero_sha{};
    ASSERT_TRUE(wr.open(model_path.string(), mcfg, 0, zero_sha).ok());
    std::vector<uint32_t> tids;
    for (const auto& pt : all_tensors) {
      auto tid = wr.add_tensor_plan(pt.plan);
      ASSERT_TRUE(tid.ok());
      tids.push_back(tid.value());
    }
    ASSERT_TRUE(wr.begin_arenas().ok());
    for (size_t i = 0; i < all_tensors.size(); ++i) {
      ASSERT_TRUE(wr.write_tensor(tids[i], all_tensors[i].bytes.data(), all_tensors[i].bytes.size()).ok());
    }
    ASSERT_TRUE(wr.finalize().ok());
  }

  // Write .arcjet-engram container (Q8_0 rows: 32 elems = 34 B/row)
  constexpr uint64_t kEngramRows = 256;
  constexpr uint32_t kEngramStride = (PLE_ROW_DIM / 32) * 34;
  arcjet::ArcjetEngramHeader ehdr{};
  ehdr.row_dtype = static_cast<uint32_t>(arcjet::ArcjetDType::Q8_0);
  ehdr.num_rows = kEngramRows;
  ehdr.row_dim = PLE_ROW_DIM;
  ehdr.row_byte_stride = kEngramStride;
  ehdr.ple_layer_id = mcfg.ple_layer_id;
  ehdr.ple_ngram_size = PLE_NGRAM;
  ehdr.ple_heads_per_ngram = PLE_HEADS_PER_NG;
  ehdr.ple_eos_token_id = 255;
  ehdr.ple_image_token_id = 254;
  ehdr.ple_layer_multipliers[0] = 23703573157769ULL;
  ehdr.ple_layer_multipliers[1] = 20109073645365ULL;
  ehdr.ple_layer_multipliers[2] = 8052911324071ULL;
  for (uint32_t h = 0; h < PLE_TOTAL_HEADS; ++h) {
    ehdr.ple_head_vocab_sizes[h] = 61;
    ehdr.ple_head_offsets[h] = static_cast<uint64_t>(h) * 61ULL;
  }
  std::vector<uint8_t> engram_table_q8(kEngramRows * kEngramStride, 0);
  for (uint64_t r = 0; r < kEngramRows; ++r) {
    for (uint32_t b = 0; b < PLE_ROW_DIM / 32; ++b) {
      uint8_t* blk = engram_table_q8.data() + r * kEngramStride + b * 34;
      const uint16_t d = arcjet::cpu::fp32_to_fp16(0.005f);
      blk[0] = static_cast<uint8_t>(d & 0xFFu);
      blk[1] = static_cast<uint8_t>(d >> 8);
      for (uint32_t j = 0; j < 32; ++j) {
        blk[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(rng() % 121) - 60));
      }
    }
  }
  {
    arcjet::pack::EngramWriter ew;
    ASSERT_TRUE(ew.open(engram_path.string(), ehdr).ok());
    ASSERT_TRUE(ew.write_rows(engram_table_q8.data(), kEngramRows).ok());
    ASSERT_TRUE(ew.finalize().ok());
  }

  // Build CPU reference model weights from dequantized buffers
  arcjet::cpu::Qwen4RefConfig rcfg{};
  rcfg.num_hidden_layers = 4;
  rcfg.hidden_size = D;
  rcfg.vocab_size = V;
  rcfg.rms_norm_eps = 1e-6f;
  rcfg.full_attention_interval = 4;
  rcfg.hc_count = HC;
  rcfg.hc_lowrank = LR;
  rcfg.ple_layer_id = mcfg.ple_layer_id;
  rcfg.ple_ngram_size = PLE_NGRAM;
  rcfg.ple_heads_per_ngram = PLE_HEADS_PER_NG;
  rcfg.ple_row_dim = PLE_ROW_DIM;
  rcfg.ple_conv_kernel = 4;
  rcfg.ple_dilation = 3;
  rcfg.eos_token_id = 255;
  rcfg.deltanet_num_k_heads = DN_HK;
  rcfg.deltanet_head_k_dim = DN_DK;
  rcfg.deltanet_num_v_heads = DN_HV;
  rcfg.deltanet_head_v_dim = DN_DV;
  rcfg.deltanet_conv_kernel = 4;
  rcfg.qsa_num_attention_heads = QSA_HQ;
  rcfg.qsa_num_kv_heads = QSA_HKV;
  rcfg.qsa_head_dim = QSA_HD;
  rcfg.qsa_rotary_dim = 16;
  rcfg.qsa_rope_theta = 1e7f;
  rcfg.indexer_budget = 64;
  rcfg.indexer_compress_ratio = 4;
  rcfg.indexer_head_dim = IDX_HD;
  rcfg.indexer_n_heads = IDX_HQ;
  rcfg.num_experts = NE;
  rcfg.num_experts_per_tok = 4;
  rcfg.moe_intermediate_size = MI;
  rcfg.shared_expert_intermediate_size = SI;

  std::vector<arcjet::cpu::Qwen4RefLayerWeights> cpu_layers(4);
  for (uint32_t l = 0; l < 4; ++l) {
    const auto& li = lidx[l];
    auto& cw = cpu_layers[l];
    cw.hc_attn = {all_tensors[li.hca_n].dequant_f32.data(),
                  all_tensors[li.hca_di].dequant_f32.data(),
                  all_tensors[li.hca_u].dequant_f32.data(),
                  all_tensors[li.hca_di].dequant_f32.data() + LR * FLAT};
    cw.hc_ffn = {all_tensors[li.hcf_n].dequant_f32.data(),
                 all_tensors[li.hcf_di].dequant_f32.data(),
                 all_tensors[li.hcf_u].dequant_f32.data(),
                 all_tensors[li.hcf_di].dequant_f32.data() + LR * FLAT};
    if (l == 3) {
      cw.qsa = {all_tensors[li.q_w].dequant_f32.data(),  all_tensors[li.k_w].dequant_f32.data(),
                all_tensors[li.v_w].dequant_f32.data(),  all_tensors[li.o_w].dequant_f32.data(),
                all_tensors[li.qn].dequant_f32.data(),   all_tensors[li.kn].dequant_f32.data(),
                all_tensors[li.iq_w].dequant_f32.data(), all_tensors[li.ik_w].dequant_f32.data(),
                all_tensors[li.iqn].dequant_f32.data(),  all_tensors[li.ikn].dequant_f32.data()};
    } else {
      cw.deltanet = {all_tensors[li.dn_qkvz].dequant_f32.data(),
                     all_tensors[li.dn_qkvz].dequant_f32.data() + DN_CCH * D,
                     all_tensors[li.dn_ba].dequant_f32.data() + DN_HV * D,  // alpha is second half
                     all_tensors[li.dn_ba].dequant_f32.data(),              // beta is first half
                     all_tensors[li.dn_dt].dequant_f32.data(),
                     all_tensors[li.dn_a].dequant_f32.data(),
                     all_tensors[li.dn_conv].dequant_f32.data(),
                     all_tensors[li.dn_norm].dequant_f32.data(),
                     all_tensors[li.dn_out].dequant_f32.data()};
    }
    cw.moe = {all_tensors[li.moe_r].dequant_f32.data(),
              all_tensors[li.moe_eg].dequant_f32.data(),
              all_tensors[li.moe_eu].dequant_f32.data(),
              all_tensors[li.moe_ed].dequant_f32.data(),
              all_tensors[li.sh_s].dequant_f32.data(),
              all_tensors[li.sh_g].dequant_f32.data(),
              all_tensors[li.sh_u].dequant_f32.data(),
              all_tensors[li.sh_d].dequant_f32.data()};
  }

  arcjet::cpu::EngramWeights ew_cpu{};
  ew_cpu.row_dtype = arcjet::ArcjetDType::Q8_0;
  ew_cpu.table_data = engram_table_q8.data();
  ew_cpu.row_byte_stride = kEngramStride;
  ew_cpu.multipliers = ehdr.ple_layer_multipliers;
  ew_cpu.head_vocab_sizes = ehdr.ple_head_vocab_sizes;
  ew_cpu.head_offsets = ehdr.ple_head_offsets;
  ew_cpu.w_ple_key = all_tensors[ple_key_i].dequant_f32.data();
  ew_cpu.w_ple_value = all_tensors[ple_val_i].dequant_f32.data();
  ew_cpu.w_norm_key = all_tensors[ple_nk_i].dequant_f32.data();
  ew_cpu.w_norm_query = all_tensors[ple_nq_i].dequant_f32.data();
  ew_cpu.w_norm_conv = all_tensors[ple_nc_i].dequant_f32.data();
  ew_cpu.w_conv = all_tensors[ple_conv_i].dequant_f32.data();

  arcjet::cpu::Qwen4RefModelWeights mw_cpu{};
  mw_cpu.tok_embd = all_tensors[i_tok].dequant_f32.data();
  mw_cpu.layers = cpu_layers.data();
  mw_cpu.engram = &ew_cpu;
  mw_cpu.hc_head = {all_tensors[i_ohc_n].dequant_f32.data(),
                    all_tensors[i_ohc_d].dequant_f32.data(),
                    all_tensors[i_ohc_u].dequant_f32.data(), nullptr};
  mw_cpu.w_lm_head = all_tensors[i_out].dequant_f32.data();

  constexpr size_t MAX_SEQ = 64;
  std::vector<arcjet::cpu::Qwen4RefLayerState> cpu_lst(4);
  std::vector<std::vector<float>> dn_conv_bufs(4), dn_ssm_bufs(4);
  std::vector<float> qsa_kc(MAX_SEQ * QSA_HKV * QSA_HD, 0.0f);
  std::vector<float> qsa_vc(MAX_SEQ * QSA_HKV * QSA_HD, 0.0f);
  std::vector<float> qsa_ikr(MAX_SEQ * IDX_HD, 0.0f);
  std::vector<float> qsa_ikp((MAX_SEQ / 4) * IDX_HD, 0.0f);
  for (uint32_t l = 0; l < 4; ++l) {
    if (l == 3) {
      cpu_lst[l].qsa_cache = {qsa_kc.data(), qsa_vc.data(), qsa_ikr.data(), qsa_ikp.data(), 0};
    } else {
      dn_conv_bufs[l].assign(3 * DN_CCH, 0.0f);
      dn_ssm_bufs[l].assign(DN_HV * DN_DK * DN_DV, 0.0f);
      cpu_lst[l].dn_conv_state = dn_conv_bufs[l].data();
      cpu_lst[l].dn_ssm_state = dn_ssm_bufs[l].data();
    }
  }
  std::vector<float> engram_conv_st(9 * FLAT, 0.0f);
  std::vector<uint32_t> tok_hist(MAX_SEQ, 0);
  arcjet::cpu::Qwen4RefState cpu_st{cpu_lst.data(), engram_conv_st.data(), 0, tok_hist.data(), 0};

  const std::vector<uint32_t> prompt = {5, 17, 42, 99, 12};
  std::vector<float> cpu_logits(prompt.size() * V, 0.0f);
  std::vector<float> fscr(arcjet::cpu::qwen4_ref_forward_scratch_floats(rcfg, prompt.size(), MAX_SEQ));
  std::vector<uint32_t> iscr(NE + 64);
  std::vector<uint8_t> mscr(MAX_SEQ);
  arcjet::cpu::qwen4_ref_forward(rcfg, mw_cpu, cpu_st, prompt.data(), prompt.size(), MAX_SEQ,
                                 cpu_logits.data(), nullptr, fscr.data(), iscr.data(), mscr.data());

  // Run GPU Qwen4Runner on identical synthetic container
  // (T04 cpu_ops currently uses silu(z); real Qwen4-35B-A3B uses sigmoid(z))
  arcjet::models::qwen4::Qwen4Runner runner;
  runner.set_deltanet_sigmoid_gate(false);
  arcjet::LoadOptions lopts{};
  lopts.model_path = model_path.string();
  lopts.engram_path = engram_path.string();
  lopts.context_length = MAX_SEQ;
  lopts.enable_mtp = false;
  lopts.min_host_headroom_bytes = 1ULL * 1024 * 1024 * 1024;
  auto r = runner.load(lopts);
  ASSERT_TRUE(r.ok());

  std::vector<float> gpu_logits;
  r = runner.forward_tokens(prompt.data(), static_cast<uint32_t>(prompt.size()), gpu_logits, nullptr,
                            0);
  ASSERT_TRUE(r.ok());
  ASSERT_EQ(gpu_logits.size(), V);

  std::vector<float> cpu_last_logits(cpu_logits.begin() + (prompt.size() - 1) * V,
                                     cpu_logits.end());
  auto st_pre = compare_vecs(cpu_last_logits, gpu_logits);
  ASSERT_TRUE(st_pre.cos_sim >= 0.9999);
  ASSERT_TRUE(st_pre.max_abs_err <= 5e-4);

  // Follow with 3 autoregressive decode steps (T = 1)
  uint32_t next_tok = 0;
  for (uint32_t step = 0; step < 3; ++step) {
    next_tok = static_cast<uint32_t>(
        std::max_element(cpu_last_logits.begin(), cpu_last_logits.end()) - cpu_last_logits.begin());
    const uint32_t gpu_tok = static_cast<uint32_t>(
        std::max_element(gpu_logits.begin(), gpu_logits.end()) - gpu_logits.begin());
    ASSERT_EQ(gpu_tok, next_tok);

    std::vector<float> step_cpu_logits(V, 0.0f);
    arcjet::cpu::qwen4_ref_forward(rcfg, mw_cpu, cpu_st, &next_tok, 1, MAX_SEQ,
                                   step_cpu_logits.data(), nullptr, fscr.data(), iscr.data(),
                                   mscr.data());
    r = runner.forward_tokens(&next_tok, 1, gpu_logits, nullptr, static_cast<int32_t>(step + 1));
    ASSERT_TRUE(r.ok());

    auto st_dec = compare_vecs(step_cpu_logits, gpu_logits);
    ASSERT_TRUE(st_dec.cos_sim >= 0.9999);
    ASSERT_TRUE(st_dec.max_abs_err <= 5e-4);
    cpu_last_logits = std::move(step_cpu_logits);
  }

  std::error_code ec;
  fs::remove(model_path, ec);
  fs::remove(engram_path, ec);
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
