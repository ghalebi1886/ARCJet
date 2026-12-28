#include "arcjet/format_io.h"
#include "arcjet/packer.h"
#include "arcjet/repack_xe.h"
#include "arcjet/safetensors_reader.h"
#include "test_harness.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;

fs::path temp_dir(const char* sub) {
  auto dir = fs::temp_directory_path() / "arcjet_v16_packer_tests" / sub;
  fs::remove_all(dir);
  fs::create_directories(dir);
  return dir;
}

struct StTensorWrite {
  std::string name;
  std::string dtype;
  std::vector<uint64_t> shape;
  std::vector<uint8_t> data;
};

void write_safetensors_file(const fs::path& path, const std::vector<StTensorWrite>& tensors) {
  std::ostringstream hdr;
  hdr << "{";
  uint64_t off = 0;
  for (size_t i = 0; i < tensors.size(); ++i) {
    const auto& t = tensors[i];
    if (i) hdr << ",";
    hdr << "\"" << t.name << "\":{\"dtype\":\"" << t.dtype << "\",\"shape\":[";
    for (size_t d = 0; d < t.shape.size(); ++d) {
      if (d) hdr << ",";
      hdr << t.shape[d];
    }
    hdr << "],\"data_offsets\":[" << off << "," << (off + t.data.size()) << "]}";
    off += t.data.size();
  }
  hdr << "}";
  std::string hstr = hdr.str();
  while ((hstr.size() % 8) != 0) hstr.push_back(' ');

  std::ofstream ofs(path, std::ios::binary);
  const uint64_t hlen = hstr.size();
  ofs.write(reinterpret_cast<const char*>(&hlen), 8);
  ofs.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
  for (const auto& t : tensors) {
    if (!t.data.empty()) {
      ofs.write(reinterpret_cast<const char*>(t.data.data()),
                static_cast<std::streamsize>(t.data.size()));
    }
  }
}

std::vector<uint8_t> floats_to_bytes(const std::vector<float>& v) {
  std::vector<uint8_t> out(v.size() * 4);
  if (!out.empty()) std::memcpy(out.data(), v.data(), out.size());
  return out;
}

std::vector<uint8_t> f16_to_bytes(const std::vector<float>& v) {
  std::vector<uint8_t> out(v.size() * 2);
  for (size_t i = 0; i < v.size(); ++i) {
    const uint16_t h = arcjet::pack::f32_to_fp16(v[i]);
    std::memcpy(out.data() + i * 2, &h, 2);
  }
  return out;
}

std::vector<uint8_t> i64_to_bytes(const std::vector<int64_t>& v) {
  std::vector<uint8_t> out(v.size() * 8);
  if (!out.empty()) std::memcpy(out.data(), v.data(), out.size());
  return out;
}

std::vector<uint8_t> f32_to_bf16_bytes(const std::vector<float>& v) {
  std::vector<uint8_t> out(v.size() * 2);
  for (size_t i = 0; i < v.size(); ++i) {
    uint32_t u = 0;
    std::memcpy(&u, &v[i], 4);
    const uint16_t b = static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    std::memcpy(out.data() + i * 2, &b, 2);
  }
  return out;
}

std::vector<uint8_t> pack_nibbles_rowmajor(const std::vector<uint8_t>& q, uint64_t n, uint64_t k) {
  const uint64_t words_per_row = (k + 7) / 8;
  std::vector<uint32_t> words(static_cast<size_t>(n * words_per_row), 0);
  for (uint64_t r = 0; r < n; ++r) {
    for (uint64_t c = 0; c < k; ++c) {
      const uint8_t nib = q[static_cast<size_t>(r * k + c)] & 0x0Fu;
      words[static_cast<size_t>(r * words_per_row + c / 8)] |=
          (static_cast<uint32_t>(nib) << (4u * static_cast<unsigned>(c % 8)));
    }
  }
  std::vector<uint8_t> out(words.size() * 4);
  if (!out.empty()) std::memcpy(out.data(), words.data(), out.size());
  return out;
}

std::vector<uint8_t> pack_nibbles_colmajor(const std::vector<uint8_t>& q, uint64_t k, uint64_t n) {
  const uint64_t words_per_row = (n + 7) / 8;
  std::vector<uint32_t> words(static_cast<size_t>(k * words_per_row), 0);
  for (uint64_t r = 0; r < k; ++r) {
    for (uint64_t c = 0; c < n; ++c) {
      const uint8_t nib = q[static_cast<size_t>(r * n + c)] & 0x0Fu;
      words[static_cast<size_t>(r * words_per_row + c / 8)] |=
          (static_cast<uint32_t>(nib) << (4u * static_cast<unsigned>(c % 8)));
    }
  }
  std::vector<uint8_t> out(words.size() * 4);
  if (!out.empty()) std::memcpy(out.data(), words.data(), out.size());
  return out;
}

std::vector<uint8_t> pack_zp_nibbles_rows(const std::vector<uint8_t>& zp, uint64_t n, uint64_t g) {
  const uint64_t words_per_row = (g + 7) / 8;
  std::vector<uint32_t> words(static_cast<size_t>(n * words_per_row), 0);
  for (uint64_t r = 0; r < n; ++r) {
    for (uint64_t j = 0; j < g; ++j) {
      words[static_cast<size_t>(r * words_per_row + j / 8)] |=
          (static_cast<uint32_t>(zp[static_cast<size_t>(r * g + j)] & 0x0Fu)
           << (4u * static_cast<unsigned>(j % 8)));
    }
  }
  std::vector<uint8_t> out(words.size() * 4);
  if (!out.empty()) std::memcpy(out.data(), words.data(), out.size());
  return out;
}

std::vector<uint8_t> pack_zp_nibbles_cols(const std::vector<uint8_t>& zp, uint64_t g, uint64_t n) {
  const uint64_t words_per_row = (n + 7) / 8;
  std::vector<uint32_t> words(static_cast<size_t>(g * words_per_row), 0);
  for (uint64_t j = 0; j < g; ++j) {
    for (uint64_t c = 0; c < n; ++c) {
      words[static_cast<size_t>(j * words_per_row + c / 8)] |=
          (static_cast<uint32_t>(zp[static_cast<size_t>(j * n + c)] & 0x0Fu)
           << (4u * static_cast<unsigned>(c % 8)));
    }
  }
  std::vector<uint8_t> out(words.size() * 4);
  if (!out.empty()) std::memcpy(out.data(), words.data(), out.size());
  return out;
}

uint8_t pattern_nibble(uint64_t seed, uint64_t i) {
  return static_cast<uint8_t>((seed * 7 + i * 5 + (i >> 3) * 3) % 16);
}


// Packs [N,K] nibbles into AutoGPTQ [K/8, N] words (nibbles along K).
std::vector<uint8_t> pack_nibbles_k8n(const std::vector<uint8_t>& q, uint64_t n, uint64_t k) {
  const uint64_t word_rows = k / 8;
  std::vector<uint32_t> words(static_cast<size_t>(word_rows * n), 0);
  for (uint64_t r = 0; r < n; ++r) {
    for (uint64_t c = 0; c < k; ++c) {
      const uint8_t nib = q[static_cast<size_t>(r * k + c)] & 0x0Fu;
      words[static_cast<size_t>((c / 8) * n + r)] |=
          (static_cast<uint32_t>(nib) << (4u * static_cast<unsigned>(c % 8)));
    }
  }
  std::vector<uint8_t> out(words.size() * 4);
  if (!out.empty()) std::memcpy(out.data(), words.data(), out.size());
  return out;
}
}  // namespace

ARCJET_TEST(w4_xe_zp_plane_symmetric_and_asymmetric_roundtrip) {
  const uint64_t N = 16;
  const uint64_t K = 256;
  const uint16_t GS = 128;
  const uint64_t G = K / GS;

  std::vector<uint8_t> q(static_cast<size_t>(N * K));
  for (uint64_t r = 0; r < N; ++r) {
    for (uint64_t c = 0; c < K; ++c) q[static_cast<size_t>(r * K + c)] = pattern_nibble(r + 1, c);
  }
  std::vector<uint16_t> scales_h(static_cast<size_t>(N * G));
  for (uint64_t r = 0; r < N; ++r) {
    for (uint64_t g = 0; g < G; ++g) {
      const float s = (g == 0 ? 0.015625f : 0.03125f) * (1.0f + 0.125f * static_cast<float>(r % 3));
      scales_h[static_cast<size_t>(r * G + g)] = arcjet::pack::f32_to_fp16(s);
    }
  }

  std::vector<uint8_t> sym_bytes;
  ASSERT_TRUE(arcjet::pack::pack_w4_xe_quantized(N, K, GS, q.data(), scales_h.data(), nullptr, sym_bytes).ok());
  ASSERT_EQ(sym_bytes.size(),
            static_cast<size_t>(arcjet::pack::xe_packed_matrix_bytes(
                arcjet::ArcjetDType::W4_XE, N, K, GS, 1, false)));
  std::vector<float> sym_deq;
  ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, GS, N, K, sym_bytes.data(),
                                              sym_deq, false)
                  .ok());
  double mse_sym = 0.0;
  for (uint64_t r = 0; r < N; ++r) {
    for (uint64_t c = 0; c < K; ++c) {
      const uint64_t g = c / GS;
      const float sc = arcjet::pack::fp16_to_f32(scales_h[static_cast<size_t>(r * G + g)]);
      const double exp = static_cast<double>(static_cast<int>(q[static_cast<size_t>(r * K + c)]) - 8) * sc;
      const double diff = static_cast<double>(sym_deq[static_cast<size_t>(r * K + c)]) - exp;
      mse_sym += diff * diff;
    }
  }
  ASSERT_TRUE(mse_sym < 1e-12);

  std::vector<uint16_t> zp_bias_h(static_cast<size_t>(N * G));
  for (uint64_t r = 0; r < N; ++r) {
    for (uint64_t g = 0; g < G; ++g) {
      const uint8_t zp = static_cast<uint8_t>((r + g) % 2 == 0 ? 3 : 11);
      const float sc = arcjet::pack::fp16_to_f32(scales_h[static_cast<size_t>(r * G + g)]);
      zp_bias_h[static_cast<size_t>(r * G + g)] = arcjet::pack::f32_to_fp16(static_cast<float>(zp) * sc);
    }
  }
  std::vector<uint8_t> asym_bytes;
  ASSERT_TRUE(arcjet::pack::pack_w4_xe_quantized(N, K, GS, q.data(), scales_h.data(), zp_bias_h.data(),
                                                 asym_bytes)
                  .ok());
  ASSERT_EQ(asym_bytes.size(),
            static_cast<size_t>(arcjet::pack::xe_packed_matrix_bytes(
                arcjet::ArcjetDType::W4_XE, N, K, GS, 1, true)));
  ASSERT_TRUE(asym_bytes.size() > sym_bytes.size());
  std::vector<float> asym_deq;
  ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, GS, N, K, asym_bytes.data(),
                                              asym_deq, true)
                  .ok());
  double mse_asym = 0.0;
  for (uint64_t r = 0; r < N; ++r) {
    for (uint64_t c = 0; c < K; ++c) {
      const uint64_t g = c / GS;
      const float sc = arcjet::pack::fp16_to_f32(scales_h[static_cast<size_t>(r * G + g)]);
      const double bias = arcjet::pack::fp16_to_f32(zp_bias_h[static_cast<size_t>(r * G + g)]);
      const double exp = static_cast<double>(q[static_cast<size_t>(r * K + c)]) * sc - bias;
      const double diff = static_cast<double>(asym_deq[static_cast<size_t>(r * K + c)]) - exp;
      mse_asym += diff * diff;
    }
  }
  ASSERT_TRUE(mse_asym < 1e-12);
  std::vector<float> wrong_deq;
  ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, GS, N, K, asym_bytes.data(),
                                              wrong_deq, false)
                  .ok());
  double wrong_mse = 0.0;
  for (size_t i = 0; i < asym_deq.size(); ++i) {
    const double d = static_cast<double>(asym_deq[i]) - wrong_deq[i];
    wrong_mse += d * d;
  }
  ASSERT_TRUE(wrong_mse > 1e-4);
}

ARCJET_TEST(autoround_compressed_tensors_experts_w4_g128_and_dense_w8_g32) {
  const auto dir = temp_dir("autoround_compressed");
  const auto out_dir = temp_dir("autoround_compressed_out");
  const uint64_t H = 256;
  const uint64_t N_EXP = 2;
  const uint64_t FF = 128;

  {
    std::ofstream cfg(dir / "config.json");
    cfg << R"({"text_config":{"num_hidden_layers":1,"hidden_size":256,"vocab_size":64,"full_attention_interval":1,"hc_count":4,"hc_lowrank":32,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":64,"num_experts":2,"num_experts_per_tok":1,"moe_intermediate_size":128,"shared_expert_intermediate_size":128,"mtp_num_hidden_layers":1}})";
  }

  struct ExpSpec {
    uint64_t n = 0, k = 0, g = 0;
    std::vector<uint8_t> q;
    std::vector<float> scales;
  };
  std::vector<ExpSpec> gate(N_EXP), up(N_EXP), down(N_EXP);
  std::vector<StTensorWrite> ts;

  for (uint64_t e = 0; e < N_EXP; ++e) {
    auto fill = [&](ExpSpec& sp, uint64_t n, uint64_t k, uint64_t seed) {
      sp.n = n;
      sp.k = k;
      sp.g = k / 128;
      sp.q.resize(static_cast<size_t>(n * k));
      for (size_t i = 0; i < sp.q.size(); ++i) sp.q[i] = pattern_nibble(seed + e, i);
      sp.scales.resize(static_cast<size_t>(n * sp.g));
      for (uint64_t r = 0; r < n; ++r) {
        for (uint64_t g = 0; g < sp.g; ++g) {
          sp.scales[static_cast<size_t>(r * sp.g + g)] = (sp.g == 2 && g == 1) ? 0.03125f : 0.015625f;
        }
      }
    };
    fill(gate[e], FF, H, 3);
    fill(up[e], FF, H, 6);
    fill(down[e], H, FF, 9);

    const std::string epfx = "model.language_model.layers.0.mlp.experts." + std::to_string(e) + ".";
    auto add_packed = [&](const std::string& proj, const ExpSpec& sp) {
      const std::string base = epfx + proj + "_proj";
      ts.push_back({base + ".weight_packed", "I32", {sp.n, sp.k / 8},
                    pack_nibbles_rowmajor(sp.q, sp.n, sp.k)});
      ts.push_back({base + ".weight_scale", "F16", {sp.n, sp.g}, f16_to_bytes(sp.scales)});
      ts.push_back({base + ".weight_shape", "I64", {2},
                    i64_to_bytes({static_cast<int64_t>(sp.n), static_cast<int64_t>(sp.k)})});
    };
    add_packed("gate", gate[e]);
    add_packed("up", up[e]);
    add_packed("down", down[e]);
  }

  auto add_bf16 = [&](const std::string& name, const std::vector<uint64_t>& shape, float v) {
    uint64_t n = 1;
    for (uint64_t d : shape) n *= d;
    ts.push_back({name, "BF16", shape, f32_to_bf16_bytes(std::vector<float>(static_cast<size_t>(n), v))});
  };
  const std::string pfx = "model.language_model.layers.0.";
  add_bf16(pfx + "attn_hyper_connection.block_inject_weight.weight", {4, 1024}, 0.125f);
  add_bf16(pfx + "attn_hyper_connection.hc_norm.weight", {1024}, 0.0f);
  add_bf16(pfx + "attn_hyper_connection.input_mix_weight_down.weight", {32, 1024}, 0.25f);
  add_bf16(pfx + "attn_hyper_connection.input_mix_weight_up.weight", {1024, 32}, 0.25f);
  add_bf16(pfx + "mlp_hyper_connection.hc_norm.weight", {1024}, 0.0f);
  add_bf16(pfx + "self_attn.q_proj.weight", {128, 256}, 0.5f);
  add_bf16(pfx + "mlp.gate.weight", {2, 256}, 0.0f);
  add_bf16(pfx + "mlp.shared_expert.gate_proj.weight", {128, 256}, 1.0f);
  add_bf16("model.embed_tokens.weight", {64, 256}, 0.25f);
  add_bf16("model.lm_head.weight", {64, 256}, 0.125f);
  add_bf16("model.language_model.hyper_connection_mixer.hc_norm.weight", {1024}, 0.0f);
  add_bf16("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
           {32, 1024}, 0.25f);
  add_bf16(pfx + "mlp.shared_expert_gate.weight", {1, 256}, 0.5f);
  ts.push_back({pfx + "ple.key_proj.weight", "F32", {32, 256},
                floats_to_bytes(std::vector<float>(32 * 256, 0.125f))});
  ts.push_back({pfx + "ple.value_proj.weight", "F32", {16, 256},
                floats_to_bytes(std::vector<float>(16 * 256, 0.25f))});
  ts.push_back({"mtp.fc_embedding.weight", "F32", {256, 256},
                floats_to_bytes(std::vector<float>(256 * 256, 0.5f))});
  ts.push_back({"mtp.fc_hidden.weight", "F32", {256, 256},
                floats_to_bytes(std::vector<float>(256 * 256, -0.5f))});
  ts.push_back({"mtp.pre_fc_norm_embedding.weight", "F32", {256},
                floats_to_bytes(std::vector<float>(256, 3.0f))});
  ts.push_back({pfx + "self_attn.indexer.q_norm.weight", "F32", {64},
                floats_to_bytes(std::vector<float>(64, 0.25f))});
  ts.push_back({pfx + "self_attn.indexer.k_norm.weight", "F32", {64},
                floats_to_bytes(std::vector<float>(64, 0.75f))});

  {
    std::vector<float> idx(static_cast<size_t>(640 * 256), 2.0f);
    for (size_t i = 0; i < 128 * 256; ++i) idx[static_cast<size_t>(512 * 256) + i] = 3.0f;
    ts.push_back({pfx + "self_attn.indexer.index_qk_proj.weight", "F32", {640, 256},
                  floats_to_bytes(idx)});
  }
  write_safetensors_file(dir / "model.safetensors", ts);

  arcjet::pack::PackOptions opts;
  opts.input_path = dir.string();
  opts.output_dir = out_dir.string();
  opts.output_stem = "ar";
  opts.profile = arcjet::pack::PackProfile::MIXED_W8_W4;
  opts.group_size = 32;
  opts.w8_group_size = 32;
  opts.dense_w4_group_size = 32;
  opts.pack_engram = false;
  std::ostringstream log;
  auto rep = arcjet::pack::pack_checkpoint(opts, log);
  if (!rep.ok()) std::fprintf(stderr, "pack failed: %s\n", rep.message().c_str());
  ASSERT_TRUE(rep.ok());

  arcjet::pack::ArcjetReader rd;
  ASSERT_TRUE(rd.open(rep.value().arcjet_path).ok());
  ASSERT_TRUE(rd.verify_payloads(true).ok());

  const auto* qp = rd.find_tensor("blk.0.attn_q.weight");
  ASSERT_TRUE(qp != nullptr);
  ASSERT_EQ(qp->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::W8_XE));
  ASSERT_EQ(qp->quant_group_size, 32u);
  const char* dense_w8[] = {"blk.0.hc_attn_down_inject.weight", "blk.0.hc_attn_up.weight",
                            "blk.0.ffn_gate_shexp.weight",
                            "token_embd.weight", "output.weight", "output_hc_down.weight",
                            "blk.0.ple_key.weight", "blk.0.ple_value.weight"};
  for (const char* nm : dense_w8) {
    const auto* td = rd.find_tensor(nm);
    ASSERT_TRUE(td != nullptr);
    ASSERT_EQ(td->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::W8_XE));
    ASSERT_EQ(td->quant_group_size, 32u);
  }
  const auto* out_hc_norm = rd.find_tensor("output_hc_norm.weight");
  ASSERT_TRUE(out_hc_norm != nullptr);
  ASSERT_EQ(out_hc_norm->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::FP32));
  const auto* shexp_gate = rd.find_tensor("blk.0.ffn_gate_inp_shexp.weight");
  ASSERT_TRUE(shexp_gate != nullptr);
  ASSERT_EQ(shexp_gate->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::FP32));
  ASSERT_EQ(shexp_gate->ndim, 1u);
  ASSERT_EQ(shexp_gate->shape[0], 256u);
  std::vector<float> shexp_vals(256, 0.0f);
  ASSERT_TRUE(rd.read_tensor("blk.0.ffn_gate_inp_shexp.weight", shexp_vals.data(),
                             shexp_vals.size() * 4)
                  .ok());
  ASSERT_NEAR(shexp_vals[0], 0.5f, 1e-4f);

  // Full safetensors pack combines mtp.fc_embedding + mtp.fc_hidden into eh_proj [H, 2H].
  const auto* eh = rd.find_tensor("blk.1.nextn.eh_proj.weight");
  ASSERT_TRUE(eh != nullptr);
  ASSERT_EQ(eh->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::W8_XE));
  ASSERT_EQ(eh->shape[0], 256u);
  ASSERT_EQ(eh->shape[1], 512u);
  {
    std::vector<uint8_t> raw(static_cast<size_t>(eh->byte_size));
    ASSERT_TRUE(rd.read_tensor("blk.1.nextn.eh_proj.weight", raw.data(), raw.size()).ok());
    std::vector<float> deq;
    ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W8_XE, 32, 256, 512,
                                                raw.data(), deq)
                    .ok());
    ASSERT_NEAR(deq[0], 0.5f, 0.05f);
    ASSERT_NEAR(deq[256], -0.5f, 0.05f);
  }
  std::vector<float> mtp_enorm(256, 0.0f);
  ASSERT_TRUE(rd.read_tensor("blk.1.nextn.enorm.weight", mtp_enorm.data(), mtp_enorm.size() * 4).ok());
  // HF safetensors zero-centered MTP en/h norms get the 1+w fold.
  ASSERT_NEAR(mtp_enorm[0], 4.0f, 1e-5f);
  {
    const auto* iqn = rd.find_tensor("blk.0.indexer.q_norm.weight");
    const auto* ikn = rd.find_tensor("blk.0.indexer.k_norm.weight");
    ASSERT_TRUE(iqn != nullptr && ikn != nullptr);
    ASSERT_EQ(iqn->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::FP32));
    ASSERT_EQ(ikn->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::FP32));
    std::vector<float> qn(64, 0.0f), kn(64, 0.0f);
    ASSERT_TRUE(rd.read_tensor("blk.0.indexer.q_norm.weight", qn.data(), qn.size() * 4).ok());
    ASSERT_TRUE(rd.read_tensor("blk.0.indexer.k_norm.weight", kn.data(), kn.size() * 4).ok());
    ASSERT_NEAR(qn[0], 1.25f, 1e-5f);
    ASSERT_NEAR(kn[0], 1.75f, 1e-5f);
  }
  const auto* hc_norm = rd.find_tensor("blk.0.hc_attn_norm.weight");
  ASSERT_TRUE(hc_norm != nullptr);
  ASSERT_EQ(hc_norm->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::FP32));
  std::vector<float> hc_norm_vals(1024, 0.0f);
  ASSERT_TRUE(rd.read_tensor("blk.0.hc_attn_norm.weight", hc_norm_vals.data(), hc_norm_vals.size() * 4).ok());
  ASSERT_NEAR(hc_norm_vals[0], 1.0f, 1e-4f);

  const auto* iq = rd.find_tensor("blk.0.indexer.q_proj.weight");
  const auto* ik = rd.find_tensor("blk.0.indexer.k_proj.weight");
  ASSERT_TRUE(iq != nullptr && ik != nullptr);
  ASSERT_EQ(iq->shape[0], 512u);
  ASSERT_EQ(iq->shape[1], 256u);
  ASSERT_EQ(ik->shape[0], 128u);
  ASSERT_EQ(ik->shape[1], 256u);
  {
    std::vector<uint8_t> rawq(static_cast<size_t>(iq->byte_size));
    std::vector<uint8_t> rawk(static_cast<size_t>(ik->byte_size));
    ASSERT_TRUE(rd.read_tensor("blk.0.indexer.q_proj.weight", rawq.data(), rawq.size()).ok());
    ASSERT_TRUE(rd.read_tensor("blk.0.indexer.k_proj.weight", rawk.data(), rawk.size()).ok());
    std::vector<float> dq, dk;
    ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W8_XE, 32, 512, 256, rawq.data(), dq).ok());
    ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W8_XE, 32, 128, 256, rawk.data(), dk).ok());
    ASSERT_NEAR(dq[0], 2.0f, 0.05f);
    ASSERT_NEAR(dk[0], 3.0f, 0.05f);
  }

  auto check_expert_tensor = [&](const std::string& cname, const std::vector<ExpSpec>& specs,
                                 uint64_t n, uint64_t k) {
    const auto* td = rd.find_tensor(cname);
    ASSERT_TRUE(td != nullptr);
    ASSERT_EQ(td->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::W4_XE));
    ASSERT_EQ(td->layout, static_cast<uint16_t>(arcjet::ArcjetLayout::XE_SG8_NIBBLE));
    ASSERT_EQ(td->quant_group_size, 128u);
    ASSERT_EQ(td->ndim, 3u);
    ASSERT_EQ(td->shape[0], N_EXP);
    ASSERT_EQ(td->shape[1], n);
    ASSERT_EQ(td->shape[2], k);
    const uint64_t eb = arcjet::pack::xe_packed_matrix_bytes(arcjet::ArcjetDType::W4_XE, n, k, 128, 1, false);
    ASSERT_EQ(td->byte_size, eb * N_EXP);
    std::vector<uint8_t> raw(static_cast<size_t>(td->byte_size));
    ASSERT_TRUE(rd.read_tensor(cname, raw.data(), raw.size()).ok());
    for (uint64_t e = 0; e < N_EXP; ++e) {
      std::vector<float> deq;
      ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 128, n, k,
                                                  raw.data() + e * eb, deq, false)
                      .ok());
      double mse = 0.0;
      for (uint64_t r = 0; r < n; ++r) {
        for (uint64_t c = 0; c < k; ++c) {
          const uint64_t g = c / 128;
          const float sc = arcjet::pack::fp16_to_f32(arcjet::pack::f32_to_fp16(
              specs[e].scales[static_cast<size_t>(r * specs[e].g + g)]));
          const double exp =
              static_cast<double>(static_cast<int>(specs[e].q[static_cast<size_t>(r * k + c)]) - 8) * sc;
          const double diff = static_cast<double>(deq[static_cast<size_t>(r * k + c)]) - exp;
          mse += diff * diff;
        }
      }
      ASSERT_TRUE(mse < 1e-12);
    }
  };
  check_expert_tensor("blk.0.ffn_gate_exps.weight", gate, FF, H);
  check_expert_tensor("blk.0.ffn_up_exps.weight", up, FF, H);
  check_expert_tensor("blk.0.ffn_down_exps.weight", down, H, FF);
}

ARCJET_TEST(autoround_gptq_qweight_qzeros_asymmetric_uses_zp_plane) {
  const auto dir = temp_dir("autoround_gptq");
  const auto out_dir = temp_dir("autoround_gptq_out");
  const uint64_t H = 256;
  const uint64_t FF = 128;
  const uint64_t E = 2;
  const uint64_t G = 2;

  {
    std::ofstream cfg(dir / "config.json");
    cfg << R"({"text_config":{"num_hidden_layers":1,"hidden_size":256,"vocab_size":64,"full_attention_interval":1,"hc_count":4,"hc_lowrank":32,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":64,"num_experts":2,"num_experts_per_tok":1,"moe_intermediate_size":128,"shared_expert_intermediate_size":128,"mtp_num_hidden_layers":0}})";
  }

  std::vector<StTensorWrite> ts;
  std::vector<std::vector<uint8_t>> gate_q(E), gate_zp(E), up_q(E), down_q(E), down_zp(E);
  std::vector<std::vector<float>> gate_scale(E), up_scale(E), down_scale(E);

  for (uint64_t e = 0; e < E; ++e) {
    const std::string epfx = "model.layers.0.mlp.experts." + std::to_string(e) + ".";
    {
      const uint64_t N = FF, K = H;
      gate_q[e].resize(static_cast<size_t>(N * K));
      for (size_t i = 0; i < gate_q[e].size(); ++i) gate_q[e][i] = pattern_nibble(e + 11, i);
      gate_scale[e].resize(static_cast<size_t>(N * G));
      gate_zp[e].resize(static_cast<size_t>(N * G));
      for (uint64_t r = 0; r < N; ++r) {
        for (uint64_t g = 0; g < G; ++g) {
          gate_scale[e][r * G + g] = (g == 0 ? 0.015625f : 0.03125f);
          gate_zp[e][r * G + g] = static_cast<uint8_t>((r + g) % 2 == 0 ? 6 : 10);
        }
      }
      ts.push_back({epfx + "gate_proj.qweight", "I32", {N, K / 8},
                    pack_nibbles_rowmajor(gate_q[e], N, K)});
      ts.push_back({epfx + "gate_proj.scales", "F16", {N, G}, f16_to_bytes(gate_scale[e])});
      // AutoGPTQ/GPTQ stores qzeros as zp - 1 (symmetric zp=8 -> 0x77777777).
      std::vector<uint8_t> gate_zp_stored(static_cast<size_t>(N * G));
      for (size_t i = 0; i < gate_zp[e].size(); ++i) gate_zp_stored[i] = gate_zp[e][i] - 1;
      ts.push_back({epfx + "gate_proj.qzeros", "I32", {N, (G + 7) / 8},
                    pack_zp_nibbles_rows(gate_zp_stored, N, G)});
      ts.push_back({epfx + "gate_proj.weight_shape", "I64", {2},
                    i64_to_bytes({static_cast<int64_t>(N), static_cast<int64_t>(K)})});
    }
    {
      const uint64_t N = FF, K = H;
      up_q[e].resize(static_cast<size_t>(N * K));
      for (size_t i = 0; i < up_q[e].size(); ++i) up_q[e][i] = pattern_nibble(e + 17, i);
      up_scale[e].assign(static_cast<size_t>(N * G), 0.015625f);
      std::vector<uint8_t> zp7(static_cast<size_t>(N * G), 7);  // stored zp-1; decodes to 8
      ts.push_back({epfx + "up_proj.qweight", "I32", {N, K / 8},
                    pack_nibbles_rowmajor(up_q[e], N, K)});
      ts.push_back({epfx + "up_proj.scales", "F16", {N, G}, f16_to_bytes(up_scale[e])});
      ts.push_back({epfx + "up_proj.qzeros", "I32", {N, (G + 7) / 8},
                    pack_zp_nibbles_rows(zp7, N, G)});
    }
    {
      const uint64_t N = H, K = FF;
      down_q[e].resize(static_cast<size_t>(K * N));  // stored [K, N] matching GPTQ packing
      for (uint64_t k = 0; k < K; ++k) {
        for (uint64_t n = 0; n < N; ++n) {
          down_q[e][k * N + n] = pattern_nibble(e + 23, n * K + k);
        }
      }
      down_scale[e].resize(static_cast<size_t>(N));
      down_zp[e].resize(static_cast<size_t>(N));
      for (uint64_t n = 0; n < N; ++n) {
        down_scale[e][n] = (n % 2 == 0 ? 0.0078125f : 0.015625f);
        down_zp[e][n] = static_cast<uint8_t>(n % 2 == 0 ? 4 : 12);
      }
      ts.push_back({epfx + "down_proj.qweight", "I32", {K, N / 8},
                    pack_nibbles_colmajor(down_q[e], K, N)});
      ts.push_back({epfx + "down_proj.scales", "F16", {1, N}, f16_to_bytes(down_scale[e])});
      std::vector<uint8_t> down_zp_stored(static_cast<size_t>(N));
      for (size_t i = 0; i < down_zp[e].size(); ++i) down_zp_stored[i] = down_zp[e][i] - 1;
      ts.push_back({epfx + "down_proj.qzeros", "I32", {1, N / 8},
                    pack_zp_nibbles_cols(down_zp_stored, 1, N)});
      ts.push_back({epfx + "down_proj.weight_shape", "I64", {2},
                    i64_to_bytes({static_cast<int64_t>(N), static_cast<int64_t>(K)})});
    }
  }
  write_safetensors_file(dir / "model.safetensors", ts);

  arcjet::pack::PackOptions opts;
  opts.input_path = dir.string();
  opts.output_dir = out_dir.string();
  opts.output_stem = "ar-gptq";
  opts.profile = arcjet::pack::PackProfile::MIXED_W8_W4;
  opts.group_size = 32;
  opts.w8_group_size = 32;
  opts.dense_w4_group_size = 32;
  opts.pack_engram = false;
  std::ostringstream log;
  auto rep = arcjet::pack::pack_checkpoint(opts, log);
  if (!rep.ok()) std::fprintf(stderr, "gptq pack failed: %s\n", rep.message().c_str());
  ASSERT_TRUE(rep.ok());

  arcjet::pack::ArcjetReader rd;
  ASSERT_TRUE(rd.open(rep.value().arcjet_path).ok());
  ASSERT_TRUE(rd.verify_payloads(true).ok());

  // gate_proj asymmetric [N=128,K=256] row-major layout with zp plane.
  {
    const uint64_t n = FF, k = H;
    const auto* td = rd.find_tensor("blk.0.ffn_gate_exps.weight");
    ASSERT_TRUE(td != nullptr);
    ASSERT_EQ(td->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::W4_XE));
    ASSERT_EQ(td->quant_group_size, 128u);
    const uint64_t eb =
        arcjet::pack::xe_packed_matrix_bytes(arcjet::ArcjetDType::W4_XE, n, k, 128, 1, true);
    ASSERT_EQ(td->byte_size, eb * E);
    std::vector<uint8_t> raw(static_cast<size_t>(td->byte_size));
    ASSERT_TRUE(rd.read_tensor("blk.0.ffn_gate_exps.weight", raw.data(), raw.size()).ok());
    for (uint64_t e = 0; e < E; ++e) {
      std::vector<float> deq;
      ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 128, n, k,
                                                  raw.data() + e * eb, deq, true)
                      .ok());
      double mse = 0.0;
      for (uint64_t r = 0; r < n; ++r) {
        for (uint64_t c = 0; c < k; ++c) {
          const uint64_t g = c / 128;
          const float sc = arcjet::pack::fp16_to_f32(arcjet::pack::f32_to_fp16(gate_scale[e][r * G + g]));
          const double zp = gate_zp[e][r * G + g];
          const double exp = (static_cast<double>(gate_q[e][r * k + c]) - zp) * sc;
          const double diff = static_cast<double>(deq[r * k + c]) - exp;
          mse += diff * diff;
        }
      }
      ASSERT_TRUE(mse < 1e-6);
    }
  }
  // up_proj symmetric zp=8 -> no zp plane.
  {
    const uint64_t n = FF, k = H;
    const auto* td = rd.find_tensor("blk.0.ffn_up_exps.weight");
    ASSERT_TRUE(td != nullptr);
    ASSERT_EQ(td->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::W4_XE));
    ASSERT_EQ(td->quant_group_size, 128u);
    const uint64_t eb =
        arcjet::pack::xe_packed_matrix_bytes(arcjet::ArcjetDType::W4_XE, n, k, 128, 1, false);
    ASSERT_EQ(td->byte_size, eb * E);
    std::vector<uint8_t> raw(static_cast<size_t>(td->byte_size));
    ASSERT_TRUE(rd.read_tensor("blk.0.ffn_up_exps.weight", raw.data(), raw.size()).ok());
    for (uint64_t e = 0; e < E; ++e) {
      std::vector<float> deq;
      ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 128, n, k,
                                                  raw.data() + e * eb, deq, false)
                      .ok());
      double mse = 0.0;
      for (uint64_t r = 0; r < n; ++r) {
        for (uint64_t c = 0; c < k; ++c) {
          const uint64_t g = c / 128;
          const float sc = arcjet::pack::fp16_to_f32(arcjet::pack::f32_to_fp16(up_scale[e][r * G + g]));
          const double exp = (static_cast<double>(up_q[e][r * k + c]) - 8.0) * sc;
          const double diff = static_cast<double>(deq[r * k + c]) - exp;
          mse += diff * diff;
        }
      }
      ASSERT_TRUE(mse < 1e-12);
    }
  }
  // down_proj column-major layout [N=256,K=128] asymmetric with zp plane.
  {
    const uint64_t n = H, k = FF;
    const auto* td = rd.find_tensor("blk.0.ffn_down_exps.weight");
    ASSERT_TRUE(td != nullptr);
    ASSERT_EQ(td->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::W4_XE));
    ASSERT_EQ(td->quant_group_size, 128u);
    const uint64_t eb =
        arcjet::pack::xe_packed_matrix_bytes(arcjet::ArcjetDType::W4_XE, n, k, 128, 1, true);
    ASSERT_EQ(td->byte_size, eb * E);
    std::vector<uint8_t> raw(static_cast<size_t>(td->byte_size));
    ASSERT_TRUE(rd.read_tensor("blk.0.ffn_down_exps.weight", raw.data(), raw.size()).ok());
    for (uint64_t e = 0; e < E; ++e) {
      std::vector<float> deq;
      ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 128, n, k,
                                                  raw.data() + e * eb, deq, true)
                      .ok());
      double mse = 0.0;
      for (uint64_t r = 0; r < n; ++r) {
        for (uint64_t c = 0; c < k; ++c) {
          const float sc = arcjet::pack::fp16_to_f32(arcjet::pack::f32_to_fp16(down_scale[e][r]));
          const double zp = down_zp[e][r];
          const uint8_t q = down_q[e][c * n + r];
          const double exp = (static_cast<double>(q) - zp) * sc;
          const double diff = static_cast<double>(deq[r * k + c]) - exp;
          mse += diff * diff;
        }
      }
      ASSERT_TRUE(mse < 1e-6);
    }
  }
}

ARCJET_TEST(dense_w4_group_size_keeps_dense_at_g32_while_experts_stay_g128) {
  const auto dir = temp_dir("dense_w4_gs");
  const auto out_dir = temp_dir("dense_w4_gs_out");
  {
    std::ofstream cfg(dir / "config.json");
    cfg << R"({"text_config":{"num_hidden_layers":1,"hidden_size":256,"vocab_size":64,"full_attention_interval":1,"hc_count":4,"hc_lowrank":32,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":64,"num_experts":2,"num_experts_per_tok":1,"moe_intermediate_size":128,"shared_expert_intermediate_size":128,"mtp_num_hidden_layers":0}})";
  }
  std::vector<StTensorWrite> ts;
  auto add_f32 = [&](const std::string& name, uint64_t r, uint64_t c, float v) {
    ts.push_back({name, "F32", {r, c}, floats_to_bytes(std::vector<float>(static_cast<size_t>(r * c), v))});
  };
  add_f32("model.layers.0.self_attn.q_proj.weight", 128, 256, 0.25f);
  add_f32("model.embed_tokens.weight", 64, 256, 0.125f);
  add_f32("model.lm_head.weight", 64, 256, 0.0625f);
  for (uint64_t e = 0; e < 2; ++e) {
    std::vector<uint8_t> q(static_cast<size_t>(128 * 256));
    for (size_t i = 0; i < q.size(); ++i) q[i] = pattern_nibble(e + 2, i);
    std::vector<float> sc(static_cast<size_t>(128 * 2), 0.015625f);
    const std::string base = "model.layers.0.mlp.experts." + std::to_string(e) + ".gate_proj";
    ts.push_back({base + ".weight_packed", "I32", {128, 32}, pack_nibbles_rowmajor(q, 128, 256)});
    ts.push_back({base + ".weight_scale", "F16", {128, 2}, f16_to_bytes(sc)});
  }
  write_safetensors_file(dir / "model.safetensors", ts);

  arcjet::pack::PackOptions opts;
  opts.input_path = dir.string();
  opts.output_dir = out_dir.string();
  opts.output_stem = "dw4";
  opts.profile = arcjet::pack::PackProfile::NATIVE_W4;
  opts.group_size = 128;
  opts.dense_w4_group_size = 32;
  opts.w8_group_size = 32;
  opts.pack_engram = false;
  std::ostringstream log;
  auto rep = arcjet::pack::pack_checkpoint(opts, log);
  if (!rep.ok()) std::fprintf(stderr, "dense w4 pack failed: %s\n", rep.message().c_str());
  ASSERT_TRUE(rep.ok());
  arcjet::pack::ArcjetReader rd;
  ASSERT_TRUE(rd.open(rep.value().arcjet_path).ok());
  ASSERT_TRUE(rd.verify_payloads(true).ok());
  const auto* qp = rd.find_tensor("blk.0.attn_q.weight");
  ASSERT_TRUE(qp != nullptr);
  ASSERT_EQ(qp->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::W4_XE));
  ASSERT_EQ(qp->quant_group_size, 32u);
  const auto* ex = rd.find_tensor("blk.0.ffn_gate_exps.weight");
  ASSERT_TRUE(ex != nullptr);
  ASSERT_EQ(ex->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::W4_XE));
  ASSERT_EQ(ex->quant_group_size, 128u);
  const auto* emb = rd.find_tensor("token_embd.weight");
  ASSERT_TRUE(emb != nullptr);
  ASSERT_EQ(emb->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::W8_XE));
  ASSERT_EQ(emb->quant_group_size, 32u);
}


ARCJET_TEST(autoround_autogptq_k8n_layout_qzeros_plus_one_and_stray_shard_filter) {
  const auto dir = temp_dir("autoround_autogptq_k8n");
  const auto out_dir = temp_dir("autoround_autogptq_k8n_out");
  const uint64_t H = 256;
  const uint64_t FF = 128;
  const uint64_t E = 2;
  {
    std::ofstream cfg(dir / "config.json");
    cfg << R"({"text_config":{"num_hidden_layers":1,"hidden_size":256,"vocab_size":64,"full_attention_interval":1,"hc_count":4,"hc_lowrank":32,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":64,"num_experts":2,"num_experts_per_tok":1,"moe_intermediate_size":128,"shared_expert_intermediate_size":128,"mtp_num_hidden_layers":0},"quantization_config":{"quant_method":"auto-round","bits":4,"group_size":128,"sym":true,"packing_format":"auto_round:auto_gptq"}})";
  }
  std::vector<StTensorWrite> ts;
  // Dense tensor so the model shard is recognized and packed.
  ts.push_back({"model.language_model.layers.0.self_attn.q_proj.weight", "BF16", {64, 256},
                f32_to_bf16_bytes(std::vector<float>(64 * 256, 0.5f))});

  std::vector<std::vector<uint8_t>> gate_q(E), up_q(E), down_q(E);
  std::vector<std::vector<float>> gate_sc(E), up_sc(E), down_sc(E);
  std::vector<std::vector<uint8_t>> down_zp_actual(E);
  for (uint64_t e = 0; e < E; ++e) {
    const std::string epfx = "model.language_model.layers.0.mlp.experts." + std::to_string(e) + ".";
    auto add_proj = [&](const std::string& proj, uint64_t n, uint64_t k, uint64_t g,
                        const std::vector<uint8_t>& q, const std::vector<float>& sc,
                        const std::vector<uint8_t>& zp_actual) {
      const std::string base = epfx + proj + "_proj";
      ts.push_back({base + ".qweight", "I32", {k / 8, n}, pack_nibbles_k8n(q, n, k)});
      ts.push_back({base + ".scales", "F16", {g, n}, f16_to_bytes(sc)});
      std::vector<uint8_t> zp_stored(zp_actual.size());
      for (size_t i = 0; i < zp_actual.size(); ++i) zp_stored[i] = zp_actual[i] - 1;
      ts.push_back({base + ".qzeros", "I32", {g, n / 8}, pack_zp_nibbles_cols(zp_stored, g, n)});
    };
    for (const bool is_up : {false, true}) {
      auto& q = is_up ? up_q[e] : gate_q[e];
      auto& sc = is_up ? up_sc[e] : gate_sc[e];
      q.resize(static_cast<size_t>(FF * H));
      for (size_t i = 0; i < q.size(); ++i) q[i] = pattern_nibble((is_up ? 31 : 11) + e, i);
      sc.resize(static_cast<size_t>(2 * FF));  // scales are [G, N] for auto_gptq layout
      for (uint64_t r = 0; r < FF; ++r) {
        sc[0 * FF + r] = 0.015625f;
        sc[1 * FF + r] = 0.03125f;
      }
      std::vector<uint8_t> zp(static_cast<size_t>(2 * FF), 8);
      add_proj(is_up ? "up" : "gate", FF, H, 2, q, sc, zp);
    }
    down_q[e].resize(static_cast<size_t>(H * FF));
    for (size_t i = 0; i < down_q[e].size(); ++i) down_q[e][i] = pattern_nibble(47 + e, i);
    down_sc[e].resize(static_cast<size_t>(H));
    down_zp_actual[e].resize(static_cast<size_t>(H));
    for (uint64_t n = 0; n < H; ++n) {
      down_sc[e][n] = (n % 2 == 0) ? 0.0078125f : 0.015625f;
      down_zp_actual[e][n] = static_cast<uint8_t>((n % 2 == 0) ? 6 : 10);
    }
    add_proj("down", H, FF, 1, down_q[e], down_sc[e], down_zp_actual[e]);
  }
  write_safetensors_file(dir / "shard-a.safetensors", ts);
  // Non-model abliteration sidecar in the same directory (no index/model.safetensors).
  {
    std::vector<StTensorWrite> stray;
    stray.push_back({"B", "F32", {1, 8}, floats_to_bytes(std::vector<float>(8, 1.0f))});
    stray.push_back({"scale", "F32", {1}, floats_to_bytes(std::vector<float>(1, 2.0f))});
    write_safetensors_file(dir / "abliteration-direction.safetensors", stray);
  }

  arcjet::pack::SafetensorsReader sr;
  ASSERT_TRUE(sr.open(dir.string()).ok());
  ASSERT_TRUE(sr.find_tensor("B") == nullptr);
  ASSERT_TRUE(sr.find_tensor("scale") == nullptr);
  ASSERT_TRUE(sr.find_tensor("model.language_model.layers.0.self_attn.q_proj.weight") != nullptr);

  arcjet::pack::PackOptions opts;
  opts.input_path = dir.string();
  opts.output_dir = out_dir.string();
  opts.output_stem = "ar-autogptq";
  opts.profile = arcjet::pack::PackProfile::MIXED_W8_W4;
  opts.group_size = 32;
  opts.w8_group_size = 32;
  opts.dense_w4_group_size = 32;
  opts.pack_engram = false;
  std::ostringstream log;
  auto rep = arcjet::pack::pack_checkpoint(opts, log);
  if (!rep.ok()) std::fprintf(stderr, "autogptq pack failed: %s\n", rep.message().c_str());
  ASSERT_TRUE(rep.ok());
  arcjet::pack::ArcjetReader rd;
  ASSERT_TRUE(rd.open(rep.value().arcjet_path).ok());
  ASSERT_TRUE(rd.verify_payloads(true).ok());
  ASSERT_TRUE(rd.find_tensor("B") == nullptr);

  auto check_sym = [&](const std::string& cname, const std::vector<std::vector<uint8_t>>& qs,
                       const std::vector<std::vector<float>>& scs) {
    const uint64_t n = FF, k = H;
    const auto* td = rd.find_tensor(cname);
    ASSERT_TRUE(td != nullptr);
    ASSERT_EQ(td->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::W4_XE));
    ASSERT_EQ(td->quant_group_size, 128u);
    const uint64_t eb =
        arcjet::pack::xe_packed_matrix_bytes(arcjet::ArcjetDType::W4_XE, n, k, 128, 1, false);
    ASSERT_EQ(td->byte_size, eb * E);
    std::vector<uint8_t> raw(static_cast<size_t>(td->byte_size));
    ASSERT_TRUE(rd.read_tensor(cname, raw.data(), raw.size()).ok());
    for (uint64_t e = 0; e < E; ++e) {
      std::vector<float> deq;
      ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 128, n, k,
                                                  raw.data() + e * eb, deq, false)
                      .ok());
      double mse = 0.0;
      for (uint64_t r = 0; r < n; ++r) {
        for (uint64_t c = 0; c < k; ++c) {
          const float sc = arcjet::pack::fp16_to_f32(
              arcjet::pack::f32_to_fp16(scs[e][(c / 128) * n + r]));
          const double exp = (static_cast<double>(qs[e][r * k + c]) - 8.0) * sc;
          const double diff = static_cast<double>(deq[r * k + c]) - exp;
          mse += diff * diff;
        }
      }
      ASSERT_TRUE(mse < 1e-12);
    }
  };
  check_sym("blk.0.ffn_gate_exps.weight", gate_q, gate_sc);
  check_sym("blk.0.ffn_up_exps.weight", up_q, up_sc);

  // down_proj asymmetric [K/8,N] with stored zp-1 decoded to actual zp -> Plane 3.
  {
    const uint64_t n = H, k = FF;
    const auto* td = rd.find_tensor("blk.0.ffn_down_exps.weight");
    ASSERT_TRUE(td != nullptr);
    ASSERT_EQ(td->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::W4_XE));
    ASSERT_EQ(td->quant_group_size, 128u);
    const uint64_t eb =
        arcjet::pack::xe_packed_matrix_bytes(arcjet::ArcjetDType::W4_XE, n, k, 128, 1, true);
    ASSERT_EQ(td->byte_size, eb * E);
    std::vector<uint8_t> raw(static_cast<size_t>(td->byte_size));
    ASSERT_TRUE(rd.read_tensor("blk.0.ffn_down_exps.weight", raw.data(), raw.size()).ok());
    for (uint64_t e = 0; e < E; ++e) {
      std::vector<float> deq;
      ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 128, n, k,
                                                  raw.data() + e * eb, deq, true)
                      .ok());
      double mse = 0.0;
      for (uint64_t r = 0; r < n; ++r) {
        for (uint64_t c = 0; c < k; ++c) {
          const float sc = arcjet::pack::fp16_to_f32(
              arcjet::pack::f32_to_fp16(down_sc[e][r]));
          const double exp =
              (static_cast<double>(down_q[e][r * k + c]) - static_cast<double>(down_zp_actual[e][r])) * sc;
          const double diff = static_cast<double>(deq[r * k + c]) - exp;
          mse += diff * diff;
        }
      }
      ASSERT_TRUE(mse < 1e-6);
    }
  }
}

ARCJET_TEST(full_pack_hf_deltanet_vhead_permutation_and_actual_ple_layer) {
  const auto dir = temp_dir("deltanet_ple");
  const auto out_dir = temp_dir("deltanet_ple_out");
  {
    std::ofstream cfg(dir / "config.json");
    cfg << R"({"text_config":{"num_hidden_layers":2,"hidden_size":64,"vocab_size":64,"full_attention_interval":4,"hc_count":4,"hc_lowrank":32,"linear_num_key_heads":2,"linear_key_head_dim":8,"linear_num_value_heads":4,"linear_value_head_dim":8,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":32,"num_experts":2,"moe_intermediate_size":32,"shared_expert_intermediate_size":32,"ple_layer_ids":[2],"mtp_num_hidden_layers":0}})";
  }
  std::vector<StTensorWrite> ts;
  auto add_f32 = [&](const std::string& name, const std::vector<uint64_t>& shape,
                     const std::vector<float>& vals) {
    ts.push_back({name, "F32", shape, floats_to_bytes(vals)});
  };
  const std::string l0 = "model.language_model.layers.0.";
  const std::string l1 = "model.language_model.layers.1.";

  // Layer 0 DeltaNet: HF [num_k=2, reps=2, ...] order must become runtime [reps=2, num_k=2].
  {
    std::vector<float> qkv(64 * 64, 3.0f);
    for (uint64_t r = 32; r < 64; ++r) {
      const uint64_t old_head = (r - 32) / 8;
      const float v = 10.0f * static_cast<float>(old_head + 1);  // 10,20,30,40
      for (uint64_t c = 0; c < 64; ++c) qkv[r * 64 + c] = v;
    }
    add_f32(l0 + "linear_attn.in_proj_qkv.weight", {64, 64}, qkv);
    std::vector<float> z(32 * 64);
    for (uint64_t r = 0; r < 32; ++r) {
      const float v = 11.0f * static_cast<float>(r / 8 + 1);  // 11,22,33,44
      for (uint64_t c = 0; c < 64; ++c) z[r * 64 + c] = v;
    }
    add_f32(l0 + "linear_attn.in_proj_z.weight", {32, 64}, z);
    std::vector<float> out(64 * 32);
    for (uint64_t c = 0; c < 32; ++c) {
      const float v = static_cast<float>(c / 8 + 1);  // 1,2,3,4
      for (uint64_t r = 0; r < 64; ++r) out[r * 32 + c] = v;
    }
    add_f32(l0 + "linear_attn.out_proj.weight", {64, 32}, out);
    std::vector<float> conv(64 * 4, 5.0f);
    for (uint64_t r = 32; r < 64; ++r) {
      const float v = 101.0f * static_cast<float>((r - 32) / 8 + 1);  // 101,202,303,404
      for (uint64_t k = 0; k < 4; ++k) conv[r * 4 + k] = v;
    }
    add_f32(l0 + "linear_attn.conv1d.weight", {64, 1, 4}, conv);
    std::vector<float> ab(4 * 64), bb(4 * 64);
    for (uint64_t r = 0; r < 4; ++r) {
      for (uint64_t c = 0; c < 64; ++c) {
        ab[r * 64 + c] = static_cast<float>(r + 1);
        bb[r * 64 + c] = static_cast<float>(r + 5);
      }
    }
    add_f32(l0 + "linear_attn.in_proj_a.weight", {4, 64}, ab);
    add_f32(l0 + "linear_attn.in_proj_b.weight", {4, 64}, bb);
    add_f32(l0 + "linear_attn.A_log", {4}, {0.0f, std::log(2.0f), std::log(3.0f), std::log(4.0f)});
    add_f32(l0 + "linear_attn.dt_bias", {4}, {10.0f, 20.0f, 30.0f, 40.0f});
    add_f32(l0 + "linear_attn.norm.weight", {8}, std::vector<float>(8, 0.5f));
    add_f32(l0 + "self_attn.indexer.q_norm.weight", {16}, std::vector<float>(16, 0.25f));
    add_f32(l0 + "self_attn.indexer.k_norm.weight", {16}, std::vector<float>(16, 0.75f));
  }
  // Layer 1: PLE tensors live at layers.1 while config says ple_layer_ids [2] (1-indexed).
  {
    add_f32(l1 + "ple.key_proj.weight", {16, 64}, std::vector<float>(16 * 64, 0.5f));
    add_f32(l1 + "ple.value_proj.weight", {8, 64}, std::vector<float>(8 * 64, 0.25f));
    add_f32(l1 + "ple.norm_key.weight", {16}, std::vector<float>(16, 0.0f));
    add_f32(l1 + "ple.norm_query.weight", {16}, std::vector<float>(16, 0.25f));
    add_f32(l1 + "ple.norm_conv.weight", {16}, std::vector<float>(16, 0.5f));
    add_f32(l1 + "ple.conv1d.weight", {16, 1, 4}, std::vector<float>(16 * 4, 0.125f));
    std::vector<float> qkvz(96 * 64, 3.0f);
    for (uint64_t r = 32; r < 64; ++r) {
      const float v = 10.0f * static_cast<float>((r - 32) / 8 + 1);
      for (uint64_t c = 0; c < 64; ++c) qkvz[r * 64 + c] = v;
    }
    for (uint64_t r = 64; r < 96; ++r) {
      const float v = 50.0f + 10.0f * static_cast<float>((r - 64) / 8);
      for (uint64_t c = 0; c < 64; ++c) qkvz[r * 64 + c] = v;
    }
    add_f32(l1 + "linear_attn.in_proj_qkvz.weight", {96, 64}, qkvz);
    std::vector<float> ba(8 * 64);
    for (uint64_t r = 0; r < 8; ++r) {
      const float v = r < 4 ? static_cast<float>(r + 5) : static_cast<float>(r - 3);
      for (uint64_t c = 0; c < 64; ++c) ba[r * 64 + c] = v;
    }
    add_f32(l1 + "linear_attn.in_proj_ba.weight", {8, 64}, ba);
  }
  write_safetensors_file(dir / "model.safetensors", ts);

  arcjet::pack::PackOptions opts;
  opts.input_path = dir.string();
  opts.output_dir = out_dir.string();
  opts.output_stem = "dn-ple";
  opts.profile = arcjet::pack::PackProfile::NATIVE_W8;
  opts.pack_engram = false;
  std::ostringstream log;
  auto rep = arcjet::pack::pack_checkpoint(opts, log);
  if (!rep.ok()) std::fprintf(stderr, "dn/ple pack failed: %s\n", rep.message().c_str());
  ASSERT_TRUE(rep.ok());
  arcjet::pack::ArcjetReader rd;
  ASSERT_TRUE(rd.open(rep.value().arcjet_path).ok());
  ASSERT_TRUE(rd.verify_payloads(true).ok());

  ASSERT_EQ(rd.config().ple_layer_id, 1u);
  ASSERT_TRUE(rd.find_tensor("blk.1.ple_key.weight") != nullptr);
  ASSERT_TRUE(rd.find_tensor("blk.2.ple_key.weight") == nullptr);
  ASSERT_TRUE(rd.find_tensor("blk.1.ple_norm_key.weight") != nullptr);
  {
    std::vector<float> nk(16, 0.0f), nq(16, 0.0f), nc(16, 0.0f);
    ASSERT_TRUE(rd.read_tensor("blk.1.ple_norm_key.weight", nk.data(), nk.size() * 4).ok());
    ASSERT_TRUE(rd.read_tensor("blk.1.ple_norm_query.weight", nq.data(), nq.size() * 4).ok());
    ASSERT_TRUE(rd.read_tensor("blk.1.ple_norm_conv.weight", nc.data(), nc.size() * 4).ok());
    ASSERT_NEAR(nk[0], 1.0f, 1e-5f);
    ASSERT_NEAR(nq[0], 1.25f, 1e-5f);
    ASSERT_NEAR(nc[0], 1.5f, 1e-5f);
  }
  ASSERT_TRUE(rd.find_tensor("blk.0.indexer.q_norm.weight") != nullptr);
  {
    std::vector<float> qn(16, 0.0f), kn(16, 0.0f);
    ASSERT_TRUE(rd.read_tensor("blk.0.indexer.q_norm.weight", qn.data(), qn.size() * 4).ok());
    ASSERT_TRUE(rd.read_tensor("blk.0.indexer.k_norm.weight", kn.data(), kn.size() * 4).ok());
    ASSERT_NEAR(qn[0], 1.25f, 1e-5f);
    ASSERT_NEAR(kn[0], 1.75f, 1e-5f);
  }

  auto deq_mat = [&](const std::string& name, uint64_t rows, uint64_t cols) {
    std::vector<float> out;
    const auto* td = rd.find_tensor(name);
    if (!td) return out;
    std::vector<uint8_t> raw(static_cast<size_t>(td->byte_size));
    if (!rd.read_tensor(name, raw.data(), raw.size()).ok()) return out;
    if (static_cast<arcjet::ArcjetDType>(td->dtype) == arcjet::ArcjetDType::FP32) {
      out.resize(rows * cols);
      std::memcpy(out.data(), raw.data(), out.size() * 4);
      return out;
    }
    if (!arcjet::pack::dequant_xe_to_f32(static_cast<arcjet::ArcjetDType>(td->dtype),
                                         td->quant_group_size, rows, cols, raw.data(), out)
             .ok()) {
      return std::vector<float>();
    }
    return out;
  };
  {
    auto pk = deq_mat("blk.1.ple_key.weight", 16, 64);
    auto pv = deq_mat("blk.1.ple_value.weight", 8, 64);
    ASSERT_TRUE(!pk.empty() && !pv.empty());
    ASSERT_NEAR(pk[0], 0.5f, 0.05f);
    ASSERT_NEAR(pv[0], 0.25f, 0.05f);
  }
  {
    auto qkvz0 = deq_mat("blk.0.attn_qkv_gate.weight", 96, 64);
    ASSERT_TRUE(!qkvz0.empty());
    ASSERT_NEAR(qkvz0[32 * 64], 10.0f, 0.1f);
    ASSERT_NEAR(qkvz0[40 * 64], 30.0f, 0.1f);
    ASSERT_NEAR(qkvz0[48 * 64], 20.0f, 0.1f);
    ASSERT_NEAR(qkvz0[56 * 64], 40.0f, 0.1f);
    ASSERT_NEAR(qkvz0[64 * 64], 11.0f, 0.2f);
    ASSERT_NEAR(qkvz0[72 * 64], 33.0f, 0.2f);
    ASSERT_NEAR(qkvz0[80 * 64], 22.0f, 0.2f);
    ASSERT_NEAR(qkvz0[88 * 64], 44.0f, 0.2f);
    auto outw = deq_mat("blk.0.ssm_out.weight", 64, 32);
    ASSERT_TRUE(!outw.empty());
    ASSERT_NEAR(outw[0], 1.0f, 0.1f);
    ASSERT_NEAR(outw[8], 3.0f, 0.1f);
    ASSERT_NEAR(outw[16], 2.0f, 0.1f);
    ASSERT_NEAR(outw[24], 4.0f, 0.1f);
    auto conv = deq_mat("blk.0.ssm_conv1d.weight", 64, 4);
    ASSERT_TRUE(!conv.empty());
    ASSERT_NEAR(conv[32 * 4], 101.0f, 1e-4f);
    ASSERT_NEAR(conv[40 * 4], 303.0f, 1e-4f);
    ASSERT_NEAR(conv[48 * 4], 202.0f, 1e-4f);
    ASSERT_NEAR(conv[56 * 4], 404.0f, 1e-4f);
    auto ba0 = deq_mat("blk.0.ssm_beta_alpha.weight", 8, 64);
    ASSERT_TRUE(!ba0.empty());
    ASSERT_NEAR(ba0[0], 5.0f, 0.1f);
    ASSERT_NEAR(ba0[1 * 64], 7.0f, 0.1f);
    ASSERT_NEAR(ba0[2 * 64], 6.0f, 0.1f);
    ASSERT_NEAR(ba0[3 * 64], 8.0f, 0.1f);
    ASSERT_NEAR(ba0[4 * 64], 1.0f, 0.1f);
    ASSERT_NEAR(ba0[5 * 64], 3.0f, 0.1f);
    ASSERT_NEAR(ba0[6 * 64], 2.0f, 0.1f);
    ASSERT_NEAR(ba0[7 * 64], 4.0f, 0.1f);
    auto ssma = deq_mat("blk.0.ssm_a", 1, 4);
    ASSERT_TRUE(!ssma.empty());
    ASSERT_NEAR(ssma[0], -1.0f, 1e-4f);
    ASSERT_NEAR(ssma[1], -3.0f, 1e-4f);
    ASSERT_NEAR(ssma[2], -2.0f, 1e-4f);
    ASSERT_NEAR(ssma[3], -4.0f, 1e-4f);
    auto dt = deq_mat("blk.0.ssm_dt.bias", 1, 4);
    ASSERT_TRUE(!dt.empty());
    ASSERT_NEAR(dt[0], 10.0f, 1e-4f);
    ASSERT_NEAR(dt[1], 30.0f, 1e-4f);
    ASSERT_NEAR(dt[2], 20.0f, 1e-4f);
    ASSERT_NEAR(dt[3], 40.0f, 1e-4f);
    auto snorm = deq_mat("blk.0.ssm_norm.weight", 1, 8);
    ASSERT_TRUE(!snorm.empty());
    ASSERT_NEAR(snorm[0], 0.5f, 1e-5f);
    auto qkvz = deq_mat("blk.1.attn_qkv_gate.weight", 96, 64);
    ASSERT_TRUE(!qkvz.empty());
    ASSERT_NEAR(qkvz[32 * 64], 10.0f, 0.1f);
    ASSERT_NEAR(qkvz[40 * 64], 30.0f, 0.1f);
    ASSERT_NEAR(qkvz[48 * 64], 20.0f, 0.1f);
    ASSERT_NEAR(qkvz[56 * 64], 40.0f, 0.1f);
    ASSERT_NEAR(qkvz[64 * 64], 50.0f, 0.1f);
    ASSERT_NEAR(qkvz[72 * 64], 70.0f, 0.1f);
    ASSERT_NEAR(qkvz[80 * 64], 60.0f, 0.1f);
    ASSERT_NEAR(qkvz[88 * 64], 80.0f, 0.1f);
    auto ba = deq_mat("blk.1.ssm_beta_alpha.weight", 8, 64);
    ASSERT_TRUE(!ba.empty());
    ASSERT_NEAR(ba[0], 5.0f, 0.1f);
    ASSERT_NEAR(ba[1 * 64], 7.0f, 0.1f);
    ASSERT_NEAR(ba[2 * 64], 6.0f, 0.1f);
    ASSERT_NEAR(ba[3 * 64], 8.0f, 0.1f);
    ASSERT_NEAR(ba[4 * 64], 1.0f, 0.1f);
    ASSERT_NEAR(ba[5 * 64], 3.0f, 0.1f);
    ASSERT_NEAR(ba[6 * 64], 2.0f, 0.1f);
    ASSERT_NEAR(ba[7 * 64], 4.0f, 0.1f);
  }
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
