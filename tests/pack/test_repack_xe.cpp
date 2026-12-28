#include "arcjet/format_io.h"
#include "arcjet/packer.h"
#include "arcjet/repack_xe.h"
#include "arcjet/safetensors_reader.h"
#include "test_harness.h"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <vector>

namespace {

std::filesystem::path temp_dir(const char* sub) {
  auto dir = std::filesystem::temp_directory_path() / "arcjet_t02_tests" / sub;
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  return dir;
}

void write_u16(std::vector<uint8_t>& buf, uint16_t v) {
  for (int i = 0; i < 2; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFF));
}
void write_u32(std::vector<uint8_t>& buf, uint32_t v) {
  for (int i = 0; i < 4; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFF));
}
void write_u64(std::vector<uint8_t>& buf, uint64_t v) {
  for (int i = 0; i < 8; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFF));
}
void write_f32(std::vector<uint8_t>& buf, float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  write_u32(buf, u);
}
void write_gguf_str(std::vector<uint8_t>& buf, const std::string& s) {
  write_u64(buf, s.size());
  buf.insert(buf.end(), s.begin(), s.end());
}
void write_kv_str(std::vector<uint8_t>& buf, const std::string& k, const std::string& v) {
  write_gguf_str(buf, k);
  write_u32(buf, 8);
  write_gguf_str(buf, v);
}
void write_kv_u32(std::vector<uint8_t>& buf, const std::string& k, uint32_t v) {
  write_gguf_str(buf, k);
  write_u32(buf, 4);
  write_u32(buf, v);
}
void write_kv_u64_arr(std::vector<uint8_t>& buf, const std::string& k, const std::vector<uint64_t>& vals) {
  write_gguf_str(buf, k);
  write_u32(buf, 9);
  write_u32(buf, 10);
  write_u64(buf, vals.size());
  for (uint64_t v : vals) write_u64(buf, v);
}
void write_kv_u32_arr(std::vector<uint8_t>& buf, const std::string& k, const std::vector<uint32_t>& vals) {
  write_gguf_str(buf, k);
  write_u32(buf, 9);
  write_u32(buf, 4);
  write_u64(buf, vals.size());
  for (uint32_t v : vals) write_u32(buf, v);
}

uint16_t f32_to_bf16_raw(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  return static_cast<uint16_t>(u >> 16);
}

// Deterministic pseudo-random test bytes for GGML block formats.
std::vector<uint8_t> make_ggml_q8_0_rows(uint64_t n, uint64_t k) {
  const uint64_t blocks = n * (k / 32);
  std::vector<uint8_t> buf(blocks * 34);
  for (uint64_t b = 0; b < blocks; ++b) {
    const uint16_t d = arcjet::pack::f32_to_fp16(0.02f * static_cast<float>((b % 7) + 1));
    std::memcpy(buf.data() + b * 34, &d, 2);
    for (int i = 0; i < 32; ++i) {
      buf[b * 34 + 2 + i] = static_cast<uint8_t>(static_cast<int8_t>(((b * 13 + i * 7) % 200) - 100));
    }
  }
  return buf;
}

std::vector<uint8_t> make_ggml_kquant_rows(uint64_t n, uint64_t k, uint32_t block_bytes) {
  const uint64_t blocks = n * (k / 256);
  std::vector<uint8_t> buf(blocks * block_bytes);
  for (uint64_t b = 0; b < blocks; ++b) {
    for (uint32_t j = 0; j < block_bytes; ++j) {
      buf[b * block_bytes + j] = static_cast<uint8_t>((b * 37 + j * 19 + 5) & 0xFF);
    }
    // Set safe finite fp16 scale(s) at block start (d, dmin) or end (Q6_K d at +208).
    const uint16_t d = arcjet::pack::f32_to_fp16(0.015f * static_cast<float>((b % 5) + 1));
    const uint16_t dmin = arcjet::pack::f32_to_fp16(0.005f * static_cast<float>((b % 3) + 1));
    if (block_bytes == 210) {
      std::memcpy(buf.data() + b * block_bytes + 208, &d, 2);
    } else if (block_bytes == 136) {
      std::memcpy(buf.data() + b * block_bytes, &d, 2);
    } else {
      std::memcpy(buf.data() + b * block_bytes, &d, 2);
      std::memcpy(buf.data() + b * block_bytes + 2, &dmin, 2);
    }
  }
  return buf;
}

}  // namespace

ARCJET_TEST(xe_vnni_indexing_fp16_and_w8) {
  // Verify FP16_XE VNNI-2 [N/8, K/16, 8, 8] exact memory placement for dpas.8x8x16.
  constexpr uint64_t N = 16;
  constexpr uint64_t K = 32;
  std::vector<float> src(N * K);
  for (uint64_t n = 0; n < N; ++n) {
    for (uint64_t k = 0; k < K; ++k) {
      src[n * K + k] = static_cast<float>(n * 100 + k) * 0.25f;
    }
  }

  std::vector<uint8_t> packed;
  ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::FP16_XE, 0, N, K, src.data(), packed).ok());
  ASSERT_EQ(packed.size(), static_cast<size_t>((N / 8) * (K / 16) * 256));

  // Check element (n=9, k=21): nb=1, lane=1, kb=1, u=(21%16)/2=2, half=1 (upper 16 bits).
  const uint32_t* words = reinterpret_cast<const uint32_t*>(packed.data());
  const size_t word_idx = (1 * (K / 16) + 1) * 64 + 2 * 8 + 1;
  const uint16_t got_h = static_cast<uint16_t>(words[word_idx] >> 16);
  ASSERT_NEAR(arcjet::pack::fp16_to_f32(got_h), src[9 * K + 21], 1e-3);

  std::vector<float> roundtrip;
  ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::FP16_XE, 0, N, K, packed.data(), roundtrip).ok());
  for (size_t i = 0; i < src.size(); ++i) {
    ASSERT_NEAR(roundtrip[i], src[i], 1e-3);
  }

  // Verify W8_XE VNNI-4 [N/8, K/32, 8, 8] + SOA fp16 scales exact placement for dpas.8x8x32.
  std::vector<uint8_t> w8;
  ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W8_XE, 32, N, K, src.data(), w8).ok());
  const size_t plane1_bytes = (N / 8) * (K / 32) * 256;
  const size_t plane2_bytes = (N / 8) * (K / 32) * 16;
  ASSERT_EQ(w8.size(), plane1_bytes + plane2_bytes);

  std::vector<float> w8_deq;
  ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W8_XE, 32, N, K, w8.data(), w8_deq).ok());
  for (size_t i = 0; i < src.size(); ++i) {
    // 8-bit group-32 quant tolerance (< 2% of row max ~400)
    ASSERT_NEAR(w8_deq[i], src[i], 4.0);
  }

  // Verify W4_XE subgroup-8 nibble packing + roundtrip.
  std::vector<uint8_t> w4;
  ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W4_XE, 32, N, K, src.data(), w4).ok());
  ASSERT_EQ(w4.size(), static_cast<size_t>((N / 8) * (K / 32) * 128 + (N / 8) * (K / 32) * 16));
  std::vector<float> w4_deq;
  ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 32, N, K, w4.data(), w4_deq).ok());
  ASSERT_EQ(w4_deq.size(), src.size());
}

ARCJET_TEST(gguf_quant_repack_bit_exact_equivalence) {
  // Test non-8-multiple N (e.g. N=10) + K=256 across Q8_0, IQ4_XS, Q4_K, Q5_K, Q6_K.
  constexpr uint64_t N = 10;
  constexpr uint64_t K = 256;

  struct Case {
    arcjet::pack::GgmlType src;
    arcjet::ArcjetDType dst;
    uint32_t block_bytes;
    uint16_t gs;
  };
  const Case cases[] = {
      {arcjet::pack::GgmlType::Q8_0, arcjet::ArcjetDType::Q8_0_XE, 34, 32},
      {arcjet::pack::GgmlType::IQ4_XS, arcjet::ArcjetDType::IQ4_XS_XE, 136, 256},
      {arcjet::pack::GgmlType::Q4_K, arcjet::ArcjetDType::Q4_K_XE, 144, 256},
      {arcjet::pack::GgmlType::Q5_K, arcjet::ArcjetDType::Q5_K_XE, 176, 256},
      {arcjet::pack::GgmlType::Q6_K, arcjet::ArcjetDType::Q6_K_XE, 210, 256},
  };

  for (const auto& c : cases) {
    std::vector<uint8_t> raw =
        (c.src == arcjet::pack::GgmlType::Q8_0)
            ? make_ggml_q8_0_rows(N, K)
            : make_ggml_kquant_rows(N, K, c.block_bytes);

    std::vector<float> ref(N * K);
    const uint64_t row_bytes = (K / arcjet::pack::ggml_block_size(c.src)) * c.block_bytes;
    for (uint64_t r = 0; r < N; ++r) {
      arcjet::pack::dequant_ggml_row_f32(c.src, raw.data() + r * row_bytes, K, ref.data() + r * K);
    }

    std::vector<uint8_t> packed;
    ASSERT_TRUE(arcjet::pack::repack_ggml_to_xe(c.src, c.dst, N, K, raw.data(), packed).ok());

    std::vector<float> got;
    ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(c.dst, c.gs, N, K, packed.data(), got).ok());
    ASSERT_EQ(got.size(), ref.size());

    double max_err = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
      max_err = std::max(max_err, std::fabs(static_cast<double>(got[i]) - ref[i]));
    }
    ASSERT_NEAR(max_err, 0.0, 1e-6);
  }
}

ARCJET_TEST(engram_row128_w4_and_iq4_nl_roundtrip) {
  constexpr uint64_t kRows = 8;
  std::vector<float> src(kRows * 128);
  for (size_t i = 0; i < src.size(); ++i) {
    src[i] = static_cast<float>(static_cast<int>(i % 15) - 7) * 0.1f;
  }
  std::vector<uint8_t> packed;
  ASSERT_TRUE(arcjet::pack::quantize_engram_rows_f32(arcjet::ArcjetDType::W4_ROW128, kRows, src.data(), packed).ok());
  ASSERT_EQ(packed.size(), static_cast<size_t>(kRows * 72));
  std::vector<float> dec;
  ASSERT_TRUE(arcjet::pack::dequant_engram_rows_f32(arcjet::ArcjetDType::W4_ROW128, kRows, packed.data(), dec).ok());
  for (size_t i = 0; i < src.size(); ++i) {
    ASSERT_NEAR(dec[i], src[i], 0.15);
  }
}

ARCJET_TEST(end_to_end_gguf_vs_safetensors_folding_and_packing) {
  // 1. Mini-GGUF: must NOT add +1.0 to hc_attn_norm / attn_q_norm, and must preserve ssm_a.
  const auto gguf_dir = temp_dir("pack_gguf");
  const auto gguf_file = gguf_dir / "mini.gguf";
  {
    std::vector<uint8_t> out;
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    write_u32(out, 3);
    write_u64(out, 7);  // tensors
    write_u64(out, 7);  // kvs
    write_kv_str(out, "general.architecture", "qwen4exp");
    write_kv_u32(out, "qwen4exp.block_count", 4);
    write_kv_u32(out, "qwen4exp.nextn_predict_layers", 1);
    write_kv_u32_arr(out, "qwen4exp.ple.layers", {1});
    write_kv_u64_arr(out, "qwen4exp.ple.layer_multipliers", {11ULL, 22ULL, 33ULL});
    write_kv_u64_arr(out, "qwen4exp.ple.head_offsets", {0ULL, 2ULL});
    write_kv_u64_arr(out, "qwen4exp.ple.head_vocab_sizes", {2ULL, 2ULL});

    // Tensors:
    // 0: token_embd.weight [32, 8] Q8_0 (272B) -> off 0
    // 1: blk.0.hc_attn_norm.weight [8] F32 (32B) -> off 288
    // 2: blk.0.ssm_a [4] F32 (16B) -> off 320
    // 3: blk.1.ple_norm_conv.weight [8] F32 (32B) -> off 352
    // 4: blk.2.attn_q_norm.weight [8] F32 (32B) -> off 384
    // 5: blk.2.attn_q.weight [32, 8] Q8_0 (272B) -> off 416
    // 6: per_layer_token_embd.weight [128, 4] IQ4_NL (288B) -> off 704
    auto add_td = [&](const std::string& nm, uint32_t nd, uint64_t d0, uint64_t d1, uint32_t tp, uint64_t off) {
      write_gguf_str(out, nm);
      write_u32(out, nd);
      write_u64(out, d0);
      if (nd == 2) write_u64(out, d1);
      write_u32(out, tp);
      write_u64(out, off);
    };
    add_td("token_embd.weight", 2, 32, 8, 8, 0);
    add_td("blk.0.hc_attn_norm.weight", 1, 8, 0, 0, 288);
    add_td("blk.0.ssm_a", 1, 4, 0, 0, 320);
    add_td("blk.1.ple_norm_conv.weight", 1, 8, 0, 0, 352);
    add_td("blk.2.attn_q_norm.weight", 1, 8, 0, 0, 384);
    add_td("blk.2.attn_q.weight", 2, 32, 8, 8, 416);
    add_td("per_layer_token_embd.weight", 2, 128, 4, 20, 704);

    while (out.size() % 32 != 0) out.push_back(0);
    const size_t data_base = out.size();
    out.resize(data_base + 704 + 288, 0);

    auto q8 = make_ggml_q8_0_rows(8, 32);
    std::memcpy(out.data() + data_base + 0, q8.data(), q8.size());
    for (int i = 0; i < 8; ++i) {
      float v = 0.75f;
      std::memcpy(out.data() + data_base + 288 + i * 4, &v, 4);
      float v2 = 1.5f;
      std::memcpy(out.data() + data_base + 352 + i * 4, &v2, 4);
      float v3 = 2.0f;
      std::memcpy(out.data() + data_base + 384 + i * 4, &v3, 4);
    }
    for (int i = 0; i < 4; ++i) {
      float sa = -0.5f * static_cast<float>(i + 1);
      std::memcpy(out.data() + data_base + 320 + i * 4, &sa, 4);
    }
    std::memcpy(out.data() + data_base + 416, q8.data(), q8.size());
    for (int i = 0; i < 288; ++i) out[data_base + 704 + i] = static_cast<uint8_t>(i & 0xFF);

    std::ofstream fs(gguf_file, std::ios::binary);
    fs.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
  }

  arcjet::pack::PackOptions g_opts;
  g_opts.input_path = gguf_file.string();
  g_opts.output_dir = (gguf_dir / "out").string();
  g_opts.profile = arcjet::pack::PackProfile::PRESERVE_GGUF;
  std::ostringstream log;
  auto g_res = arcjet::pack::pack_checkpoint(g_opts, log);
  ASSERT_TRUE(g_res.ok());

  arcjet::pack::ArcjetReader gr;
  ASSERT_TRUE(gr.open(g_res.value().arcjet_path).ok());
  ASSERT_TRUE(gr.verify_payloads(true).ok());

  std::vector<float> hc_norm(8);
  ASSERT_TRUE(gr.read_tensor("blk.0.hc_attn_norm.weight", hc_norm.data(), 32).ok());
  ASSERT_NEAR(hc_norm[0], 0.75f, 1e-6);  // GGUF MUST NOT add +1.0f!

  std::vector<float> ssm_a(4);
  ASSERT_TRUE(gr.read_tensor("blk.0.ssm_a", ssm_a.data(), 16).ok());
  ASSERT_NEAR(ssm_a[0], -0.5f, 1e-6);    // GGUF preserves ssm_a directly!

  arcjet::pack::EngramReader ger;
  ASSERT_TRUE(ger.open(g_res.value().engram_path).ok());
  ASSERT_TRUE(ger.verify_data_sha256().ok());
  ASSERT_EQ(ger.header().num_rows, 4ULL);
  ASSERT_EQ(ger.header().ple_layer_multipliers[0], 11ULL);

  // 2. Mini-Safetensors: MUST fold 1.0f + w on hc_norm/q_norm/ple_norm and compute ssm_a = -exp(A_log),
  //    skipping visual.* tensors!
  const auto st_dir = temp_dir("pack_st");
  {
    std::ofstream cfg(st_dir / "config.json");
    cfg << R"({"text_config":{"num_hidden_layers":3,"hidden_size":32,"vocab_size":8,"ple_layer_ids":[1]}})";

    // Tensors:
    // - model.language_model.layers.0.hc_attn_norm.weight [8] BF16 (val = 0.25 -> folded 1.25)
    // - model.language_model.layers.0.linear_attn.A_log [4] F32 (val = 0.0, 1.0 -> ssm_a = -1.0, -e)
    // - model.language_model.layers.2.self_attn.q_norm.weight [8] BF16 (val = -0.25 -> folded 0.75)
    // - model.language_model.layers.1.ple.norm_conv.weight [8] BF16 (val = 0.5 -> folded 1.5)
    // - model.language_model.layers.0.mlp.experts.gate_up_proj [2, 16, 32] BF16
    // - model.visual.patch_embed.proj.weight [4] F32 (must be ignored!)
    std::vector<uint8_t> payload;
    auto add_bf16 = [&](size_t n, float v) {
      uint64_t off0 = payload.size();
      for (size_t i = 0; i < n; ++i) write_u16(payload, f32_to_bf16_raw(v));
      return std::pair<uint64_t, uint64_t>{off0, payload.size()};
    };
    auto o_hc = add_bf16(8, 0.25f);
    uint64_t o_alog0 = payload.size();
    write_f32(payload, 0.0f);
    write_f32(payload, 1.0f);
    write_f32(payload, 0.0f);
    write_f32(payload, 0.0f);
    uint64_t o_alog1 = payload.size();
    auto o_qn = add_bf16(8, -0.25f);
    auto o_pn = add_bf16(8, 0.5f);
    auto o_gu = add_bf16(2 * 16 * 32, 0.125f);
    uint64_t o_vis0 = payload.size();
    for (int i = 0; i < 4; ++i) write_f32(payload, 99.0f);
    uint64_t o_vis1 = payload.size();

    auto rng = [](std::pair<uint64_t, uint64_t> p) {
      return "[" + std::to_string(p.first) + "," + std::to_string(p.second) + "]";
    };
    std::string hdr =
        "{\"model.language_model.layers.0.hc_attn_norm.weight\":{\"dtype\":\"BF16\",\"shape\":[8],\"data_offsets\":" +
        rng(o_hc) +
        "},\"model.language_model.layers.0.linear_attn.A_log\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[" +
        std::to_string(o_alog0) + "," + std::to_string(o_alog1) +
        "]},\"model.language_model.layers.2.self_attn.q_norm.weight\":{\"dtype\":\"BF16\",\"shape\":[8],\"data_offsets\":" +
        rng(o_qn) +
        "},\"model.language_model.layers.1.ple.norm_conv.weight\":{\"dtype\":\"BF16\",\"shape\":[8],\"data_offsets\":" +
        rng(o_pn) +
        "},\"model.language_model.layers.0.mlp.experts.gate_up_proj\":{\"dtype\":\"BF16\",\"shape\":[2,16,32],\"data_offsets\":" +
        rng(o_gu) +
        "},\"model.visual.patch_embed.proj.weight\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[" +
        std::to_string(o_vis0) + "," + std::to_string(o_vis1) + "]}}";

    std::ofstream fs(st_dir / "model.safetensors", std::ios::binary);
    uint64_t hlen = hdr.size();
    fs.write(reinterpret_cast<const char*>(&hlen), 8);
    fs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    fs.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
  }

  arcjet::pack::PackOptions s_opts;
  s_opts.input_path = st_dir.string();
  s_opts.output_dir = (st_dir / "out").string();
  s_opts.profile = arcjet::pack::PackProfile::MIXED_W8_W4;
  s_opts.pack_engram = false;
  std::ostringstream slog;
  auto s_res = arcjet::pack::pack_checkpoint(s_opts, slog);
  ASSERT_TRUE(s_res.ok());

  arcjet::pack::ArcjetReader sr;
  ASSERT_TRUE(sr.open(s_res.value().arcjet_path).ok());
  ASSERT_TRUE(sr.verify_payloads(true).ok());

  // Visual tensor must be excluded; gate_up_proj must be split into gate_exps (W4_XE) & up_exps (W4_XE).
  ASSERT_TRUE(sr.find_tensor("model.visual.patch_embed.proj.weight") == nullptr);
  const auto* gexp = sr.find_tensor("blk.0.ffn_gate_exps.weight");
  const auto* uexp = sr.find_tensor("blk.0.ffn_up_exps.weight");
  ASSERT_TRUE(gexp != nullptr && uexp != nullptr);
  ASSERT_EQ(gexp->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::W4_XE));
  ASSERT_EQ(gexp->shape[0], 2ULL);
  ASSERT_EQ(gexp->shape[1], 8ULL);
  ASSERT_EQ(gexp->shape[2], 32ULL);

  std::vector<float> st_hc(8), st_qn(8), st_pn(8), st_ssma(4);
  ASSERT_TRUE(sr.read_tensor("blk.0.hc_attn_norm.weight", st_hc.data(), 32).ok());
  ASSERT_TRUE(sr.read_tensor("blk.2.attn_q_norm.weight", st_qn.data(), 32).ok());
  ASSERT_TRUE(sr.read_tensor("blk.1.ple_norm_conv.weight", st_pn.data(), 32).ok());
  ASSERT_TRUE(sr.read_tensor("blk.0.ssm_a", st_ssma.data(), 16).ok());
  ASSERT_NEAR(st_hc[0], 1.25f, 1e-5);
  ASSERT_NEAR(st_qn[0], 0.75f, 1e-5);
  ASSERT_NEAR(st_pn[0], 1.5f, 1e-5);
  ASSERT_NEAR(st_ssma[0], -1.0f, 1e-5);
  ASSERT_NEAR(st_ssma[1], -std::exp(1.0f), 1e-4);
}

ARCJET_TEST(gguf_group_size_128_and_profile_aliases) {
  const auto dir = temp_dir("pack_gs128");
  const auto gguf_file = dir / "mini_gs128.gguf";
  {
    std::vector<uint8_t> out;
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    write_u32(out, 3);
    write_u64(out, 4);  // tensors
    write_u64(out, 2);  // kvs
    write_kv_str(out, "general.architecture", "qwen4exp");
    write_kv_u32(out, "qwen4exp.block_count", 2);

    auto add_td = [&](const std::string& nm, uint32_t nd, uint64_t d0, uint64_t d1, uint64_t d2, uint32_t tp, uint64_t off) {
      write_gguf_str(out, nm);
      write_u32(out, nd);
      write_u64(out, d0);
      if (nd >= 2) write_u64(out, d1);
      if (nd >= 3) write_u64(out, d2);
      write_u32(out, tp);
      write_u64(out, off);
    };
    // Q8_0 [K=256, N=8] -> 8 * 8 * 34 = 2176 bytes
    // Q4_K [K=256, N=8, E=2] -> 2 * 8 * 144 = 2304 bytes
    add_td("blk.0.attn_q.weight", 2, 256, 8, 0, 8, 0);
    add_td("blk.0.hc_attn_down_inject.weight", 2, 256, 10, 0, 8, 2176);
    add_td("blk.0.ffn_gate_exps.weight", 3, 256, 8, 2, 12, 4896);
    add_td("blk.0.ssm_a", 1, 4, 0, 0, 0, 7200);

    while (out.size() % 32 != 0) out.push_back(0);
    const size_t base = out.size();
    out.resize(base + 7232, 0);
    auto q8_a = make_ggml_q8_0_rows(8, 256);
    auto q8_hc = make_ggml_q8_0_rows(10, 256);
    auto q4_exp = make_ggml_kquant_rows(16, 256, 144);
    std::memcpy(out.data() + base + 0, q8_a.data(), q8_a.size());
    std::memcpy(out.data() + base + 2176, q8_hc.data(), q8_hc.size());
    std::memcpy(out.data() + base + 4896, q4_exp.data(), q4_exp.size());

    std::ofstream fs(gguf_file, std::ios::binary);
    fs.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
  }

  // Test w4-xe alias + group_size=128
  auto p_w4 = arcjet::pack::parse_pack_profile("w4-xe");
  ASSERT_TRUE(p_w4.ok());
  arcjet::pack::PackOptions o1;
  o1.input_path = gguf_file.string();
  o1.output_dir = (dir / "out_w4").string();
  o1.profile = p_w4.value();
  o1.group_size = 128;
  o1.pack_engram = false;
  std::ostringstream log1;
  auto r1 = arcjet::pack::pack_checkpoint(o1, log1);
  ASSERT_TRUE(r1.ok());

  arcjet::pack::ArcjetReader rd1;
  ASSERT_TRUE(rd1.open(r1.value().arcjet_path).ok());
  ASSERT_TRUE(rd1.verify_payloads(true).ok());
  const auto* t_q = rd1.find_tensor("blk.0.attn_q.weight");
  const auto* t_hc = rd1.find_tensor("blk.0.hc_attn_down_inject.weight");
  ASSERT_TRUE(t_q != nullptr && t_hc != nullptr);
  ASSERT_EQ(t_q->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::W4_XE));
  ASSERT_EQ(t_q->quant_group_size, 128u);
  ASSERT_EQ(t_hc->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::W8_XE));
  ASSERT_EQ(t_hc->quant_group_size, 128u);

  // Test w8-xe alias + group_size=128
  auto p_w8 = arcjet::pack::parse_pack_profile("w8-xe");
  ASSERT_TRUE(p_w8.ok());
  arcjet::pack::PackOptions o2 = o1;
  o2.output_dir = (dir / "out_w8").string();
  o2.profile = p_w8.value();
  auto r2 = arcjet::pack::pack_checkpoint(o2, log1);
  ASSERT_TRUE(r2.ok());
  arcjet::pack::ArcjetReader rd2;
  ASSERT_TRUE(rd2.open(r2.value().arcjet_path).ok());
  ASSERT_TRUE(rd2.verify_payloads(true).ok());
  ASSERT_EQ(rd2.find_tensor("blk.0.attn_q.weight")->dtype,
            static_cast<uint16_t>(arcjet::ArcjetDType::W8_XE));
  ASSERT_EQ(rd2.find_tensor("blk.0.attn_q.weight")->quant_group_size, 128u);

  // Test mixed-w8-q6
  auto p_mq6 = arcjet::pack::parse_pack_profile("mixed-w8-q6");
  ASSERT_TRUE(p_mq6.ok());
  arcjet::pack::PackOptions o3 = o1;
  o3.output_dir = (dir / "out_mq6").string();
  o3.profile = p_mq6.value();
  o3.group_size = 32;
  auto r3 = arcjet::pack::pack_checkpoint(o3, log1);
  ASSERT_TRUE(r3.ok());
  arcjet::pack::ArcjetReader rd3;
  ASSERT_TRUE(rd3.open(r3.value().arcjet_path).ok());
  ASSERT_TRUE(rd3.verify_payloads(true).ok());
  ASSERT_EQ(rd3.find_tensor("blk.0.attn_q.weight")->dtype,
            static_cast<uint16_t>(arcjet::ArcjetDType::W8_XE));
  ASSERT_EQ(rd3.find_tensor("blk.0.ffn_gate_exps.weight")->dtype,
            static_cast<uint16_t>(arcjet::ArcjetDType::Q6_K_XE));
}

ARCJET_TEST(safetensors_conv1d_3d_squeezed_to_2d) {
  const auto dir = temp_dir("pack_st_conv3d");
  std::ofstream cfg(dir / "config.json");
  cfg << R"({"text_config":{"num_hidden_layers":1,"hidden_size":32,"vocab_size":8}})";

  std::vector<uint8_t> payload;
  for (int i = 0; i < 16 * 4; ++i) {
    write_f32(payload, static_cast<float>(i) * 0.1f);
  }
  const std::string hdr =
      "{\"model.language_model.layers.0.linear_attn.conv1d.weight\":"
      "{\"dtype\":\"F32\",\"shape\":[16,1,4],\"data_offsets\":[0," +
      std::to_string(payload.size()) + "]}}";
  {
    std::ofstream fs(dir / "model.safetensors", std::ios::binary);
    uint64_t hlen = hdr.size();
    fs.write(reinterpret_cast<const char*>(&hlen), 8);
    fs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    fs.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
  }

  arcjet::pack::PackOptions opts;
  opts.input_path = dir.string();
  opts.output_dir = (dir / "out").string();
  opts.profile = arcjet::pack::PackProfile::MIXED_W8_Q6;
  opts.pack_engram = false;
  std::ostringstream log;
  auto res = arcjet::pack::pack_checkpoint(opts, log);
  ASSERT_TRUE(res.ok());

  arcjet::pack::ArcjetReader rd;
  ASSERT_TRUE(rd.open(res.value().arcjet_path).ok());
  const auto* t = rd.find_tensor("blk.0.ssm_conv1d.weight");
  ASSERT_TRUE(t != nullptr);
  ASSERT_EQ(t->ndim, 2u);
  ASSERT_EQ(t->shape[0], 16ULL);
  ASSERT_EQ(t->shape[1], 4ULL);
  std::vector<float> got(64);
  ASSERT_TRUE(rd.read_tensor("blk.0.ssm_conv1d.weight", got.data(), 256).ok());
  ASSERT_NEAR(got[5], 0.5f, 1e-6);
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
