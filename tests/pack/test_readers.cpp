#include "arcjet/gguf_reader.h"
#include "arcjet/safetensors_reader.h"
#include "test_harness.h"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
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

void write_kv_u16(std::vector<uint8_t>& buf, const std::string& k, uint16_t v) {
  write_gguf_str(buf, k);
  write_u32(buf, 2);
  write_u16(buf, v);
}

void write_kv_u64_arr(std::vector<uint8_t>& buf,
                      const std::string& k,
                      const std::vector<uint64_t>& vals) {
  write_gguf_str(buf, k);
  write_u32(buf, 9);   // array
  write_u32(buf, 10);  // uint64
  write_u64(buf, vals.size());
  for (uint64_t v : vals) write_u64(buf, v);
}

void write_kv_u32_arr(std::vector<uint8_t>& buf,
                      const std::string& k,
                      const std::vector<uint32_t>& vals) {
  write_gguf_str(buf, k);
  write_u32(buf, 9);  // array
  write_u32(buf, 4);  // uint32
  write_u64(buf, vals.size());
  for (uint32_t v : vals) write_u32(buf, v);
}

uint16_t f32_to_bf16_raw(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  return static_cast<uint16_t>(u >> 16);
}

uint8_t encode_fp8_e4m3fn(float f) {
  // Exact small test values: 0 -> 0x00, 1.0 -> 0x38, 1.5 -> 0x3C, -2.0 -> 0xC0, 0.5 -> 0x30.
  if (f == 0.0f) return 0x00;
  if (f == 1.0f) return 0x38;
  if (f == 1.5f) return 0x3C;
  if (f == -2.0f) return 0xC0;
  if (f == 0.5f) return 0x30;
  return 0x38;
}

}  // namespace

ARCJET_TEST(multi_shard_gguf_inspection_and_streaming_read) {
  const auto dir = temp_dir("gguf_multi");
  const auto shard1 = dir / "MiniQwen4-00001-of-00002.gguf";
  const auto shard2 = dir / "MiniQwen4-00002-of-00002.gguf";

  // Build shard 1: 3 tensors (blk.0.ssm_a F32, blk.1.hc_attn_norm.weight F32, blk.2.attn_q.weight Q8_0)
  {
    std::vector<uint8_t> out;
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    write_u32(out, 3);   // version 3
    write_u64(out, 3);   // n_tensors
    write_u64(out, 11);  // n_kv
    write_kv_str(out, "general.architecture", "qwen4exp");
    write_kv_str(out, "general.name", "MiniQwen4");
    write_kv_u32(out, "qwen4exp.block_count", 3);
    write_kv_u32(out, "qwen4exp.embedding_length", 64);
    write_kv_u32(out, "qwen4exp.ple.ngram_size", 3);
    write_kv_u32(out, "qwen4exp.ple.heads_per_ngram", 8);
    write_kv_u32_arr(out, "qwen4exp.ple.layers", {1});
    write_kv_u64_arr(out, "qwen4exp.ple.layer_multipliers", {23703573157769ULL, 20109073645365ULL, 8052911324071ULL});
    write_kv_u64_arr(out, "qwen4exp.ple.head_offsets", {0, 4});
    write_kv_u64_arr(out, "qwen4exp.ple.head_vocab_sizes", {4, 4});
    write_kv_u16(out, "split.count", 2);

    // Tensor 0: blk.0.ssm_a [4] F32 (16 bytes) -> offset 0
    write_gguf_str(out, "blk.0.ssm_a");
    write_u32(out, 1);
    write_u64(out, 4);
    write_u32(out, 0);  // F32
    write_u64(out, 0);

    // Tensor 1: blk.1.hc_attn_norm.weight [8] F32 (32 bytes) -> offset 32
    write_gguf_str(out, "blk.1.hc_attn_norm.weight");
    write_u32(out, 1);
    write_u64(out, 8);
    write_u32(out, 0);
    write_u64(out, 32);

    // Tensor 2: blk.2.attn_q.weight [32, 8] Q8_0 (8 * 34 = 272 bytes) -> offset 64
    write_gguf_str(out, "blk.2.attn_q.weight");
    write_u32(out, 2);
    write_u64(out, 32);  // ne0 = K
    write_u64(out, 8);   // ne1 = N
    write_u32(out, 8);   // Q8_0
    write_u64(out, 64);

    while (out.size() % 32 != 0) out.push_back(0);
    // Data offset 0: 4 floats (-0.25f, -0.5f, -1.0f, -2.0f) + 16B pad
    write_f32(out, -0.25f);
    write_f32(out, -0.5f);
    write_f32(out, -1.0f);
    write_f32(out, -2.0f);
    while (out.size() % 32 != 0) out.push_back(0);
    // Data offset 32: 8 floats (1.25f each)
    for (int i = 0; i < 8; ++i) write_f32(out, 1.25f);
    // Data offset 64: 8 Q8_0 blocks (272 bytes)
    for (int i = 0; i < 272; ++i) out.push_back(static_cast<uint8_t>((i + 5) & 0xFF));

    std::ofstream fs(shard1, std::ios::binary);
    fs.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
  }

  // Build shard 2: per_layer_token_embd.weight [128, 4] IQ4_NL (4 * 72 = 288 bytes)
  {
    std::vector<uint8_t> out;
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    write_u32(out, 3);
    write_u64(out, 1);
    write_u64(out, 2);
    write_kv_u16(out, "split.no", 1);
    write_kv_u16(out, "split.count", 2);

    write_gguf_str(out, "per_layer_token_embd.weight");
    write_u32(out, 2);
    write_u64(out, 128);  // ne0 = 128
    write_u64(out, 4);    // ne1 = 4 rows
    write_u32(out, 20);   // IQ4_NL
    write_u64(out, 0);

    while (out.size() % 32 != 0) out.push_back(0);
    for (int i = 0; i < 288; ++i) out.push_back(static_cast<uint8_t>(0xA0 + (i % 17)));

    std::ofstream fs(shard2, std::ios::binary);
    fs.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
  }

  arcjet::pack::GgufReader reader;
  auto r = reader.open(shard1.string());
  ASSERT_TRUE(r.ok());
  ASSERT_EQ(reader.shard_paths().size(), 2u);
  ASSERT_EQ(reader.tensors().size(), 4u);
  ASSERT_EQ(reader.summary().architecture, std::string("qwen4exp"));
  ASSERT_EQ(reader.summary().ple.layer_id, 1u);
  ASSERT_EQ(reader.summary().ple.layer_multipliers.size(), 3u);
  ASSERT_EQ(reader.summary().ple.layer_multipliers[0], 23703573157769ULL);

  const auto* ple_t = reader.find_tensor("per_layer_token_embd.weight");
  ASSERT_TRUE(ple_t != nullptr);
  ASSERT_EQ(ple_t->shard_idx, 1u);
  ASSERT_EQ(ple_t->row_major_shape[0], 4ULL);
  ASSERT_EQ(ple_t->row_major_shape[1], 128ULL);
  ASSERT_EQ(ple_t->byte_size, 288ULL);

  std::vector<uint8_t> ple_bytes(288);
  ASSERT_TRUE(reader.read_tensor_bytes(*ple_t, 0, ple_bytes.data(), ple_bytes.size()).ok());
  ASSERT_EQ(ple_bytes[0], 0xA0u);
  ASSERT_EQ(ple_bytes[17], 0xA0u);

  const auto* ssm_t = reader.find_tensor("blk.0.ssm_a");
  ASSERT_TRUE(ssm_t != nullptr);
  std::vector<float> ssm_vals(4);
  ASSERT_TRUE(reader.read_tensor_bytes(*ssm_t, 0, ssm_vals.data(), 16).ok());
  ASSERT_NEAR(ssm_vals[2], -1.0f, 1e-6);
}

ARCJET_TEST(safetensors_fp8_blockwise_scale_and_bf16_sharded_reader) {
  const auto dir = temp_dir("st_fp8");

  // Write config.json
  {
    std::ofstream cfg(dir / "config.json");
    cfg << R"({
      "text_config": {
        "hidden_size": 2048,
        "num_hidden_layers": 40,
        "vocab_size": 248320,
        "ple_layer_ids": [2]
      }
    })";
  }

  // Shard 0:
  // - "model.language_model.layers.0.self_attn.q_proj.weight" shape [130, 130] F8_E4M3
  // - "model.language_model.layers.0.self_attn.q_proj.weight_scale_inv" shape [2, 2] F32
  //   blocks: [0,0]=2.0, [0,1]=4.0, [1,0]=0.5, [1,1]=8.0
  // - "model.language_model.layers.0.linear_attn.A_log" shape [4] BF16
  // Shard 1:
  // - "model.language_model.layers.2.ple.ple_embedding.layer_multipliers" shape [3] U64
  // - "model.language_model.layers.2.self_attn.q_norm.weight" shape [4] BF16 (unscaled)
  const uint64_t q_rows = 130, q_cols = 130;
  std::vector<uint8_t> q_fp8(q_rows * q_cols, encode_fp8_e4m3fn(1.0f));
  q_fp8[0 * q_cols + 0] = encode_fp8_e4m3fn(1.5f);    // block (0,0) -> 1.5 * 2.0 = 3.0
  q_fp8[0 * q_cols + 129] = encode_fp8_e4m3fn(0.5f);  // block (0,1) -> 0.5 * 4.0 = 2.0
  q_fp8[129 * q_cols + 0] = encode_fp8_e4m3fn(-2.0f); // block (1,0) -> -2.0 * 0.5 = -1.0
  q_fp8[129 * q_cols + 129] = encode_fp8_e4m3fn(1.5f);// block (1,1) -> 1.5 * 8.0 = 12.0

  std::vector<float> q_scales = {2.0f, 4.0f, 0.5f, 8.0f};
  std::vector<uint16_t> a_log_bf16 = {
      f32_to_bf16_raw(0.0f), f32_to_bf16_raw(1.0f), f32_to_bf16_raw(-1.0f), f32_to_bf16_raw(2.0f)};

  {
    const uint64_t q_off0 = 0;
    const uint64_t q_off1 = q_fp8.size();
    const uint64_t s_off0 = q_off1;
    const uint64_t s_off1 = s_off0 + q_scales.size() * 4;
    const uint64_t a_off0 = s_off1;
    const uint64_t a_off1 = a_off0 + a_log_bf16.size() * 2;
    const std::string hdr =
        "{\"model.language_model.layers.0.self_attn.q_proj.weight\":"
        "{\"dtype\":\"F8_E4M3\",\"shape\":[130,130],\"data_offsets\":[" +
        std::to_string(q_off0) + "," + std::to_string(q_off1) + "]},"
        "\"model.language_model.layers.0.self_attn.q_proj.weight_scale_inv\":"
        "{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[" +
        std::to_string(s_off0) + "," + std::to_string(s_off1) + "]},"
        "\"model.language_model.layers.0.linear_attn.A_log\":"
        "{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[" +
        std::to_string(a_off0) + "," + std::to_string(a_off1) + "]}}";
    std::ofstream fs(dir / "model-00001-of-00002.safetensors", std::ios::binary);
    uint64_t hlen = hdr.size();
    fs.write(reinterpret_cast<const char*>(&hlen), 8);
    fs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    fs.write(reinterpret_cast<const char*>(q_fp8.data()), static_cast<std::streamsize>(q_fp8.size()));
    fs.write(reinterpret_cast<const char*>(q_scales.data()), static_cast<std::streamsize>(q_scales.size() * 4));
    fs.write(reinterpret_cast<const char*>(a_log_bf16.data()), static_cast<std::streamsize>(a_log_bf16.size() * 2));
  }

  {
    std::vector<uint64_t> mults = {111ULL, 222ULL, 333ULL};
    std::vector<uint16_t> qnorm = {
        f32_to_bf16_raw(0.25f), f32_to_bf16_raw(-0.5f), f32_to_bf16_raw(0.0f), f32_to_bf16_raw(1.0f)};
    const std::string hdr =
        "{\"model.language_model.layers.2.ple.ple_embedding.layer_multipliers\":"
        "{\"dtype\":\"U64\",\"shape\":[3],\"data_offsets\":[0,24]},"
        "\"model.language_model.layers.2.self_attn.q_norm.weight\":"
        "{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[24,32]}}";
    std::ofstream fs(dir / "model-00002-of-00002.safetensors", std::ios::binary);
    uint64_t hlen = hdr.size();
    fs.write(reinterpret_cast<const char*>(&hlen), 8);
    fs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    fs.write(reinterpret_cast<const char*>(mults.data()), 24);
    fs.write(reinterpret_cast<const char*>(qnorm.data()), 8);
  }

  {
    std::ofstream idx(dir / "model.safetensors.index.json");
    idx << R"({
      "weight_map": {
        "model.language_model.layers.0.self_attn.q_proj.weight": "model-00001-of-00002.safetensors",
        "model.language_model.layers.0.self_attn.q_proj.weight_scale_inv": "model-00001-of-00002.safetensors",
        "model.language_model.layers.0.linear_attn.A_log": "model-00001-of-00002.safetensors",
        "model.language_model.layers.2.ple.ple_embedding.layer_multipliers": "model-00002-of-00002.safetensors",
        "model.language_model.layers.2.self_attn.q_norm.weight": "model-00002-of-00002.safetensors"
      }
    })";
  }

  arcjet::pack::SafetensorsReader sr;
  ASSERT_TRUE(sr.open(dir.string()).ok());
  ASSERT_EQ(sr.shard_paths().size(), 2u);
  ASSERT_EQ(sr.tensors().size(), 5u);
  ASSERT_EQ(sr.ple_metadata().layer_id, 2u);
  ASSERT_EQ(sr.ple_metadata().layer_multipliers.size(), 3u);
  ASSERT_EQ(sr.ple_metadata().layer_multipliers[2], 333ULL);

  auto qf = sr.read_tensor_as_f32("model.language_model.layers.0.self_attn.q_proj.weight");
  ASSERT_TRUE(qf.ok());
  ASSERT_EQ(qf.value().size(), q_rows * q_cols);
  ASSERT_NEAR(qf.value()[0 * q_cols + 0], 3.0f, 1e-5);
  ASSERT_NEAR(qf.value()[0 * q_cols + 129], 2.0f, 1e-5);
  ASSERT_NEAR(qf.value()[129 * q_cols + 0], -1.0f, 1e-5);
  ASSERT_NEAR(qf.value()[129 * q_cols + 129], 12.0f, 1e-5);

  auto qnf = sr.read_tensor_as_f32("model.language_model.layers.2.self_attn.q_norm.weight");
  ASSERT_TRUE(qnf.ok());
  ASSERT_NEAR(qnf.value()[0], 0.25f, 1e-5);
  ASSERT_NEAR(qnf.value()[1], -0.5f, 1e-5);
}

ARCJET_TEST(gguf_rejects_rel_offset_overflow_and_exports_token_types) {
  const auto dir = temp_dir("gguf_edge");

  // 1. Valid GGUF with tokenizer.ggml.tokens + token_type -> exported in metadata_kv_json
  const auto ok_path = dir / "tok.gguf";
  {
    std::vector<uint8_t> out;
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    write_u32(out, 3);
    write_u64(out, 0);
    write_u64(out, 2);

    write_gguf_str(out, "tokenizer.ggml.tokens");
    write_u32(out, 9);
    write_u32(out, 8);
    write_u64(out, 2);
    write_gguf_str(out, "a");
    write_gguf_str(out, "b");

    write_gguf_str(out, "tokenizer.ggml.token_type");
    write_u32(out, 9);
    write_u32(out, 5);  // int32
    write_u64(out, 2);
    write_u32(out, 1);
    write_u32(out, 3);

    std::ofstream fs(ok_path, std::ios::binary);
    fs.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
  }
  arcjet::pack::GgufReader ok_r;
  ASSERT_TRUE(ok_r.open(ok_path.string()).ok());
  const auto kv = ok_r.build_metadata_kv_json();
  const std::string kv_str(kv.begin(), kv.end());
  ASSERT_TRUE(kv_str.find("\"tokenizer_token_types\":[1,3]") != std::string::npos);

  // 2. Malformed GGUF with rel_offset = UINT64_MAX - 8 -> must fail without overflow wrap!
  const auto bad_path = dir / "bad_off.gguf";
  {
    std::vector<uint8_t> out;
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    write_u32(out, 3);
    write_u64(out, 1);
    write_u64(out, 0);
    write_gguf_str(out, "blk.0.ssm_a");
    write_u32(out, 1);
    write_u64(out, 4);
    write_u32(out, 0);
    write_u64(out, UINT64_MAX - 8ULL);
    while (out.size() % 32 != 0) out.push_back(0);
    out.resize(out.size() + 32, 0);
    std::ofstream fs(bad_path, std::ios::binary);
    fs.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
  }
  arcjet::pack::GgufReader bad_r;
  auto bad_res = bad_r.open(bad_path.string());
  ASSERT_TRUE(!bad_res.ok());
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
