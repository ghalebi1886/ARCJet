#include "arcjet/checksum.h"
#include "arcjet/format.h"
#include "arcjet/format_io.h"
#include "arcjet/packer.h"
#include "arcjet/repack_xe.h"
#include "arcjet/safetensors_reader.h"
#include "test_harness.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

namespace fs = std::filesystem;

const fs::path& pid_temp_root() {
  static const struct TempRootGuard {
    fs::path root = fs::temp_directory_path() /
                    ("arcjet_v18_t01_tests_" + std::to_string(static_cast<long long>(::getpid())));
    ~TempRootGuard() {
      std::error_code ec;
      fs::remove_all(root, ec);
    }
  } guard;
  return guard.root;
}

fs::path temp_dir(const char* sub) {
  auto dir = pid_temp_root() / sub;
  std::error_code ec;
  fs::remove_all(dir, ec);
  fs::create_directories(dir);
  return dir;
}

uint16_t f32_to_bf16_raw(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  return static_cast<uint16_t>(u >> 16);
}

uint8_t encode_fp8_e4m3fn_exact(float f) {
  if (f == 0.0f) return 0x00;
  if (f == 0.25f) return 0x28;
  if (f == 0.5f) return 0x30;
  if (f == 1.0f) return 0x38;
  if (f == 1.5f) return 0x3C;
  if (f == 2.0f) return 0x40;
  if (f == -1.0f) return 0xB8;
  if (f == -2.0f) return 0xC0;
  return 0x38;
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

std::vector<uint8_t> bf16_to_bytes(const std::vector<float>& v) {
  std::vector<uint8_t> out(v.size() * 2);
  for (size_t i = 0; i < v.size(); ++i) {
    const uint16_t b = f32_to_bf16_raw(v[i]);
    std::memcpy(out.data() + i * 2, &b, 2);
  }
  return out;
}

std::vector<uint8_t> u64_to_bytes(const std::vector<uint64_t>& v) {
  std::vector<uint8_t> out(v.size() * 8);
  if (!out.empty()) std::memcpy(out.data(), v.data(), out.size());
  return out;
}

void write_u32_le(std::vector<uint8_t>& buf, uint32_t v) {
  for (int i = 0; i < 4; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFF));
}

void write_u64_le(std::vector<uint8_t>& buf, uint64_t v) {
  for (int i = 0; i < 8; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFF));
}

void write_gguf_str(std::vector<uint8_t>& buf, const std::string& s) {
  write_u64_le(buf, s.size());
  buf.insert(buf.end(), s.begin(), s.end());
}

void write_kv_str(std::vector<uint8_t>& buf, const std::string& k, const std::string& v) {
  write_gguf_str(buf, k);
  write_u32_le(buf, 8);
  write_gguf_str(buf, v);
}

void write_kv_u32(std::vector<uint8_t>& buf, const std::string& k, uint32_t v) {
  write_gguf_str(buf, k);
  write_u32_le(buf, 4);
  write_u32_le(buf, v);
}

double compute_sqnr_db(const std::vector<float>& ref, const std::vector<float>& got) {
  double sig = 0.0;
  double noise = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double r = static_cast<double>(ref[i]);
    const double e = r - static_cast<double>(got[i]);
    sig += r * r;
    noise += e * e;
  }
  if (noise == 0.0) return 200.0;
  return 10.0 * std::log10(sig / noise);
}

double compute_cosine(const std::vector<float>& a, const std::vector<float>& b) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  return dot / (std::sqrt(na) * std::sqrt(nb));
}

std::vector<uint8_t> make_iq4_xs_blocks(uint64_t num_rows, uint64_t k, uint32_t seed) {
  const uint64_t blocks = num_rows * (k / 256);
  std::vector<uint8_t> buf(static_cast<size_t>(blocks * 136));
  for (uint64_t b = 0; b < blocks; ++b) {
    uint8_t* blk = buf.data() + b * 136;
    const uint16_t d = arcjet::pack::f32_to_fp16(0.01f * static_cast<float>(((b + seed) % 7) + 1));
    std::memcpy(blk, &d, 2);
    for (uint32_t j = 2; j < 136; ++j) {
      blk[j] = static_cast<uint8_t>((b * 37 + j * 19 + seed * 13 + 7) & 0xFF);
    }
  }
  return buf;
}

std::vector<uint8_t> make_q8_0_blocks(uint64_t num_rows, uint64_t k) {
  const uint64_t blocks = num_rows * (k / 32);
  std::vector<uint8_t> buf(static_cast<size_t>(blocks * 34));
  for (uint64_t b = 0; b < blocks; ++b) {
    uint8_t* blk = buf.data() + b * 34;
    const uint16_t d = arcjet::pack::f32_to_fp16(0.02f * static_cast<float>((b % 5) + 1));
    std::memcpy(blk, &d, 2);
    for (int i = 0; i < 32; ++i) {
      blk[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(((b * 11 + i * 7) % 180) - 90));
    }
  }
  return buf;
}

}  // namespace

ARCJET_TEST(v18_fp8_safetensors_full_stacking_ple_global_scale_and_mtp) {
  const auto dir = temp_dir("fp8_full_fixture");
  const auto out_dir = temp_dir("fp8_full_out");

  // 2 backbone layers (layer 0 DeltaNet, layer 1 DeltaNet + PLE) + 1 MTP layer (blk.2).
  {
    std::ofstream cfg(dir / "config.json");
    cfg << R"({
      "text_config": {
        "num_hidden_layers": 2,
        "hidden_size": 128,
        "vocab_size": 64,
        "full_attention_interval": 4,
        "hc_count": 4,
        "hc_lowrank": 32,
        "ple_layer_ids": [2],
        "linear_num_key_heads": 2,
        "linear_key_head_dim": 16,
        "linear_num_value_heads": 4,
        "linear_value_head_dim": 16,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 32,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 64,
        "shared_expert_intermediate_size": 64,
        "mtp_num_hidden_layers": 1
      }
    })";
  }

  std::vector<StTensorWrite> ts;
  const std::string p0 = "model.language_model.layers.0.";
  const std::string p1 = "model.language_model.layers.1.";

  // Unstacked 4 per-expert FP8 gate/up/down + blockwise/scalar weight_scale_inv on layer 0.
  for (int e = 0; e < 4; ++e) {
    const float sc_e = 0.5f * static_cast<float>(e + 1);
    const std::string ep = p0 + "mlp.experts." + std::to_string(e) + ".";
    ts.push_back({ep + "gate_proj.weight", "F8_E4M3", {64, 128},
                  std::vector<uint8_t>(64 * 128, encode_fp8_e4m3fn_exact(1.0f))});
    ts.push_back({ep + "gate_proj.weight_scale_inv", "F32", {1, 1}, floats_to_bytes({sc_e})});
    ts.push_back({ep + "up_proj.weight", "F8_E4M3", {64, 128},
                  std::vector<uint8_t>(64 * 128, encode_fp8_e4m3fn_exact(0.5f))});
    ts.push_back({ep + "up_proj.weight_scale_inv", "F32", {1, 1}, floats_to_bytes({sc_e * 2.0f})});
    ts.push_back({ep + "down_proj.weight", "F8_E4M3", {128, 64},
                  std::vector<uint8_t>(128 * 64, encode_fp8_e4m3fn_exact(1.5f))});
    ts.push_back({ep + "down_proj.weight_scale_inv", "F32", {1, 1}, floats_to_bytes({sc_e})});
  }

  // Separate in_proj_a / in_proj_b -> fused ssm_beta_alpha.weight [8, 128] (4 beta + 4 alpha).
  {
    std::vector<float> b_vals(4 * 128), a_vals(4 * 128);
    for (int r = 0; r < 4; ++r) {
      std::fill(b_vals.begin() + r * 128, b_vals.begin() + (r + 1) * 128, 0.25f * (r + 1));
      std::fill(a_vals.begin() + r * 128, a_vals.begin() + (r + 1) * 128, -0.25f * (r + 1));
    }
    ts.push_back({p0 + "linear_attn.in_proj_b.weight", "BF16", {4, 128}, bf16_to_bytes(b_vals)});
    ts.push_back({p0 + "linear_attn.in_proj_a.weight", "BF16", {4, 128}, bf16_to_bytes(a_vals)});
  }

  // Separate block_inject_weight / input_mix_weight_down -> fused hc_attn_down_inject [36, 512].
  ts.push_back({p0 + "attn_hyper_connection.hc_norm.weight", "BF16", {512},
                bf16_to_bytes(std::vector<float>(512, 0.25f))});
  ts.push_back({p0 + "attn_hyper_connection.input_mix_weight_down.weight", "BF16", {32, 512},
                bf16_to_bytes(std::vector<float>(32 * 512, 0.5f))});
  ts.push_back({p0 + "attn_hyper_connection.block_inject_weight.weight", "BF16", {4, 512},
                bf16_to_bytes(std::vector<float>(4 * 512, 1.5f))});
  ts.push_back({p0 + "attn_hyper_connection.input_mix_weight_up.weight", "BF16", {512, 32},
                bf16_to_bytes(std::vector<float>(512 * 32, 0.25f))});

  // Layer-1 PLE key_proj / value_proj / norms / conv1d + sharded FP8 engram with GLOBAL BF16 weight_scale [1].
  ts.push_back({p1 + "ple.key_proj.weight", "BF16", {128, 128},
                bf16_to_bytes(std::vector<float>(128 * 128, 0.5f))});
  ts.push_back({p1 + "ple.value_proj.weight", "BF16", {128, 128},
                bf16_to_bytes(std::vector<float>(128 * 128, 0.25f))});
  ts.push_back({p1 + "ple.norm_key.weight", "BF16", {128},
                bf16_to_bytes(std::vector<float>(128, 0.0f))});
  ts.push_back({p1 + "ple.norm_query.weight", "BF16", {128},
                bf16_to_bytes(std::vector<float>(128, 0.5f))});
  ts.push_back({p1 + "ple.norm_conv.weight", "BF16", {128},
                bf16_to_bytes(std::vector<float>(128, 0.25f))});
  ts.push_back({p1 + "ple.conv1d.weight", "BF16", {128, 1, 4},
                bf16_to_bytes(std::vector<float>(128 * 4, 0.125f))});
  ts.push_back({p1 + "ple.ple_embedding.layer_multipliers", "U64", {3},
                u64_to_bytes({11ULL, 22ULL, 33ULL})});
  ts.push_back({p1 + "ple.ple_embedding.ngram_heads_offsets", "U64", {2},
                u64_to_bytes({0ULL, 4ULL})});
  ts.push_back({p1 + "ple.ple_embedding.ngram_heads_vocab_sizes", "U64", {2},
                u64_to_bytes({4ULL, 4ULL})});
  // Two FP8 engram shards (shard_0 without .weight suffix, shard_1 with .weight suffix)
  // sharing a SINGLE checkpoint-level BF16 weight_scale [1] = 3.0f (must be skipped as shard AND applied!).
  ts.push_back({p1 + "ple.ple_embedding.ngram_embedding.shard_0", "F8_E4M3", {4, 128},
                std::vector<uint8_t>(4 * 128, encode_fp8_e4m3fn_exact(1.0f))});
  ts.push_back({p1 + "ple.ple_embedding.ngram_embedding.shard_1.weight", "F8_E4M3", {4, 128},
                std::vector<uint8_t>(4 * 128, encode_fp8_e4m3fn_exact(-1.0f))});
  ts.push_back({p1 + "ple.ple_embedding.ngram_embedding.weight_scale", "BF16", {1},
                bf16_to_bytes({3.0f})});

  // MTP fc_embedding + fc_hidden as FP8 with distinct scales -> blk.2.nextn.eh_proj.weight [128, 256].
  ts.push_back({"mtp.fc_embedding.weight", "F8_E4M3", {128, 128},
                std::vector<uint8_t>(128 * 128, encode_fp8_e4m3fn_exact(1.0f))});
  ts.push_back({"mtp.fc_embedding.weight_scale_inv", "F32", {1, 1}, floats_to_bytes({2.0f})});
  ts.push_back({"mtp.fc_hidden.weight", "F8_E4M3", {128, 128},
                std::vector<uint8_t>(128 * 128, encode_fp8_e4m3fn_exact(1.0f))});
  ts.push_back({"mtp.fc_hidden.weight_scale_inv", "F32", {1, 1}, floats_to_bytes({4.0f})});
  ts.push_back({"mtp.pre_fc_norm_embedding.weight", "BF16", {128},
                bf16_to_bytes(std::vector<float>(128, 0.5f))});

  write_safetensors_file(dir / "model.safetensors", ts);

  arcjet::pack::PackOptions opts;
  opts.input_path = dir.string();
  opts.output_dir = out_dir.string();
  opts.output_stem = "v18-fp8-fixture";
  opts.profile = arcjet::pack::PackProfile::NATIVE_W8;
  opts.pack_engram = true;
  opts.engram_dtype = arcjet::ArcjetDType::Q8_0;
  opts.engram_dtype_explicit = true;
  opts.verify_after_pack = true;
  std::ostringstream log;
  auto rep = arcjet::pack::pack_checkpoint(opts, log);
  if (!rep.ok()) {
    std::fprintf(stderr, "pack_checkpoint failed: %s\n", rep.message().c_str());
  }
  ASSERT_TRUE(rep.ok());

  arcjet::pack::ArcjetReader rd;
  ASSERT_TRUE(rd.open(rep.value().arcjet_path).ok());
  ASSERT_TRUE(rd.verify_payloads(true).ok());
  ASSERT_EQ(rd.config().ple_layer_id, 1u);

  // 1. Stacked experts [4, out, in]
  const auto* gexp = rd.find_tensor("blk.0.ffn_gate_exps.weight");
  const auto* uexp = rd.find_tensor("blk.0.ffn_up_exps.weight");
  const auto* dexp = rd.find_tensor("blk.0.ffn_down_exps.weight");
  ASSERT_TRUE(gexp != nullptr && uexp != nullptr && dexp != nullptr);
  ASSERT_EQ(gexp->ndim, 3u);
  ASSERT_EQ(gexp->shape[0], 4u);
  ASSERT_EQ(gexp->shape[1], 64u);
  ASSERT_EQ(gexp->shape[2], 128u);
  ASSERT_EQ(dexp->shape[1], 128u);
  ASSERT_EQ(dexp->shape[2], 64u);

  std::vector<uint8_t> graw(static_cast<size_t>(gexp->byte_size));
  ASSERT_TRUE(rd.read_tensor("blk.0.ffn_gate_exps.weight", graw.data(), graw.size()).ok());
  const size_t ebytes = graw.size() / 4;
  for (int e = 0; e < 4; ++e) {
    std::vector<float> ef;
    ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W8_XE, 32, 64, 128,
                                                graw.data() + e * ebytes, ef)
                    .ok());
    ASSERT_NEAR(ef[0], 0.5f * static_cast<float>(e + 1), 0.05f);
  }

  // 2. Fused in_proj_b + in_proj_a -> ssm_beta_alpha.weight [8, 128]
  const auto* ba = rd.find_tensor("blk.0.ssm_beta_alpha.weight");
  ASSERT_TRUE(ba != nullptr);
  ASSERT_EQ(ba->ndim, 2u);
  ASSERT_EQ(ba->shape[0], 8u);
  ASSERT_EQ(ba->shape[1], 128u);

  // 3. Fused HC down + inject -> hc_attn_down_inject.weight [36, 512]
  const auto* hcdi = rd.find_tensor("blk.0.hc_attn_down_inject.weight");
  ASSERT_TRUE(hcdi != nullptr);
  ASSERT_EQ(hcdi->shape[0], 36u);
  ASSERT_EQ(hcdi->shape[1], 512u);

  // 4. Layer-1 PLE tensors
  ASSERT_TRUE(rd.find_tensor("blk.1.ple_key.weight") != nullptr);
  ASSERT_TRUE(rd.find_tensor("blk.1.ple_value.weight") != nullptr);
  ASSERT_TRUE(rd.find_tensor("blk.1.ple_conv1d.weight") != nullptr);

  // 5. MTP eh_proj FP8 scales preserved on BOTH fc_embedding (2.0) and fc_hidden (4.0) halves!
  const auto* eh = rd.find_tensor("blk.2.nextn.eh_proj.weight");
  ASSERT_TRUE(eh != nullptr);
  ASSERT_EQ(eh->shape[0], 128u);
  ASSERT_EQ(eh->shape[1], 256u);
  std::vector<uint8_t> eh_raw(static_cast<size_t>(eh->byte_size));
  ASSERT_TRUE(rd.read_tensor("blk.2.nextn.eh_proj.weight", eh_raw.data(), eh_raw.size()).ok());
  std::vector<float> eh_f32;
  ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W8_XE, 32, 128, 256,
                                              eh_raw.data(), eh_f32)
                  .ok());
  ASSERT_NEAR(eh_f32[0], 2.0f, 0.05f);
  ASSERT_NEAR(eh_f32[128], 4.0f, 0.05f);

  // 6. Engram: 8 rows, zero overflow, global BF16 weight_scale=3.0 applied to BOTH shards!
  ASSERT_TRUE(!rep.value().engram_path.empty());
  arcjet::pack::EngramReader er;
  ASSERT_TRUE(er.open(rep.value().engram_path).ok());
  ASSERT_TRUE(er.verify_data_sha256().ok());
  ASSERT_EQ(er.header().num_rows, 8u);
  ASSERT_EQ(er.header().ple_layer_id, 1u);
  std::vector<uint8_t> eraw(8 * er.header().row_byte_stride);
  ASSERT_TRUE(er.read_rows(0, 8, eraw.data(), eraw.size()).ok());
  std::vector<float> ef32;
  ASSERT_TRUE(arcjet::pack::dequant_engram_rows_f32(arcjet::ArcjetDType::Q8_0, 8, eraw.data(), ef32)
                  .ok());
  ASSERT_NEAR(ef32[0 * 128 + 0], 3.0f, 0.05f);   // shard_0: +1.0 * 3.0
  ASSERT_NEAR(ef32[4 * 128 + 0], -3.0f, 0.05f);  // shard_1: -1.0 * 3.0
}

ARCJET_TEST(v18_fp16_router_lossless_parity_without_widening_hc) {
  const auto dir = temp_dir("fp16_router_st");
  const auto out_dir = temp_dir("fp16_router_out");

  {
    std::ofstream cfg(dir / "config.json");
    cfg << R"({
      "text_config": {
        "num_hidden_layers": 1,
        "hidden_size": 128,
        "vocab_size": 64,
        "hc_count": 4,
        "hc_lowrank": 32,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 64
      }
    })";
  }

  // Deterministic BF16-sourced [256, 128] MoE router weights (normal + occasional small entries).
  constexpr uint64_t E = 256;
  constexpr uint64_t H = 128;
  std::vector<float> router_bf16_ref(E * H);
  for (uint64_t e = 0; e < E; ++e) {
    for (uint64_t c = 0; c < H; ++c) {
      float raw = 0.2f * std::sin(static_cast<float>(e * 37 + c * 13) * 0.17f) +
                  0.05f * std::cos(static_cast<float>(e * 7 - c * 29) * 0.31f);
      if ((e + c) % 53 == 0) raw = 2.5e-5f;  // Sub-normal FP16 test entry
      router_bf16_ref[e * H + c] = arcjet::pack::bf16_to_f32(f32_to_bf16_raw(raw));
    }
  }

  std::vector<StTensorWrite> ts;
  ts.push_back({"model.language_model.layers.0.mlp.gate.weight", "BF16", {E, H},
                bf16_to_bytes(router_bf16_ref)});
  ts.push_back({"model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
                "BF16", {32, 512}, bf16_to_bytes(std::vector<float>(32 * 512, 0.25f))});
  ts.push_back({"model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight",
                "BF16", {4, 512}, bf16_to_bytes(std::vector<float>(4 * 512, 0.125f))});
  ts.push_back({"model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
                "BF16", {512, 32}, bf16_to_bytes(std::vector<float>(512 * 32, 0.25f))});
  ts.push_back({"model.language_model.layers.0.attn_hyper_connection.hc_norm.weight", "BF16",
                {512}, bf16_to_bytes(std::vector<float>(512, 0.0f))});
  write_safetensors_file(dir / "model.safetensors", ts);

  arcjet::pack::PackOptions opts;
  opts.input_path = dir.string();
  opts.output_dir = out_dir.string();
  opts.output_stem = "fp16-router-only";
  opts.profile = arcjet::pack::PackProfile::NATIVE_W4;
  opts.fp16_router = true;
  opts.fp16_router_hc = false;
  opts.pack_engram = false;
  std::ostringstream log;
  auto rep = arcjet::pack::pack_checkpoint(opts, log);
  ASSERT_TRUE(rep.ok());

  arcjet::pack::ArcjetReader rd;
  ASSERT_TRUE(rd.open(rep.value().arcjet_path).ok());
  ASSERT_TRUE(rd.verify_payloads(true).ok());

  // Router must be FP16_XE; HC must stay W8_XE (NOT widened to FP16_XE!).
  const auto* r_desc = rd.find_tensor("blk.0.ffn_gate_inp.weight");
  ASSERT_TRUE(r_desc != nullptr);
  ASSERT_EQ(r_desc->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::FP16_XE));
  const auto* hc_di = rd.find_tensor("blk.0.hc_attn_down_inject.weight");
  ASSERT_TRUE(hc_di != nullptr);
  ASSERT_EQ(hc_di->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::W8_XE));
  const auto* hc_up = rd.find_tensor("blk.0.hc_attn_up.weight");
  ASSERT_TRUE(hc_up != nullptr);
  ASSERT_EQ(hc_up->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::W8_XE));

  std::vector<uint8_t> r_raw(static_cast<size_t>(r_desc->byte_size));
  ASSERT_TRUE(rd.read_tensor("blk.0.ffn_gate_inp.weight", r_raw.data(), r_raw.size()).ok());
  std::vector<float> r_deq;
  ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::FP16_XE, 0, E, H, r_raw.data(),
                                              r_deq)
                  .ok());

  const double sqnr = compute_sqnr_db(router_bf16_ref, r_deq);
  const double cos = compute_cosine(router_bf16_ref, r_deq);
  ASSERT_TRUE(sqnr >= 140.0);
  ASSERT_TRUE(cos >= 0.999999);

  // 100% top-8 index agreement across 32 hidden-state test vectors.
  for (int t = 0; t < 32; ++t) {
    std::vector<float> x(H);
    for (uint64_t c = 0; c < H; ++c) {
      x[c] = std::sin(static_cast<float>(t * 19 + c * 5) * 0.23f);
    }
    std::vector<std::pair<float, uint32_t>> ref_logits(E), got_logits(E);
    for (uint64_t e = 0; e < E; ++e) {
      float s0 = 0.0f, s1 = 0.0f;
      for (uint64_t c = 0; c < H; ++c) {
        s0 += router_bf16_ref[e * H + c] * x[c];
        s1 += r_deq[e * H + c] * x[c];
      }
      ref_logits[e] = {s0, static_cast<uint32_t>(e)};
      got_logits[e] = {s1, static_cast<uint32_t>(e)};
    }
    auto cmp = [](const auto& a, const auto& b) { return a.first > b.first; };
    std::partial_sort(ref_logits.begin(), ref_logits.begin() + 8, ref_logits.end(), cmp);
    std::partial_sort(got_logits.begin(), got_logits.begin() + 8, got_logits.end(), cmp);
    for (int k = 0; k < 8; ++k) {
      ASSERT_EQ(got_logits[k].second, ref_logits[k].second);
    }
  }
}

ARCJET_TEST(v18_preserve_gguf_with_fp16_router_no_double_quant) {
  const auto dir = temp_dir("preserve_gguf_fp16r");
  const auto gguf_path = dir / "abliterated-iq4xs.gguf";
  const auto out_dir = dir / "out";

  constexpr uint64_t E = 4;
  constexpr uint64_t N = 16;
  constexpr uint64_t K = 256;

  std::vector<float> router_f32(E * K);
  for (size_t i = 0; i < router_f32.size(); ++i) {
    router_f32[i] = 0.15f * std::sin(static_cast<float>(i) * 0.13f);
  }
  const auto exp_gate_raw = make_iq4_xs_blocks(E * N, K, 1);
  const auto exp_up_raw = make_iq4_xs_blocks(E * N, K, 2);
  const auto exp_down_raw = make_iq4_xs_blocks(E * N, K, 3);
  const auto hc_raw = make_q8_0_blocks(20, K);

  // Build synthetic GGUF with IQ4_XS routed experts + F32 router + Q8_0 HC.
  {
    std::vector<uint8_t> out;
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    write_u32_le(out, 3);  // version 3
    write_u64_le(out, 5);  // n_tensors
    write_u64_le(out, 6);  // n_kv
    write_kv_str(out, "general.architecture", "qwen4exp");
    write_kv_u32(out, "qwen4exp.block_count", 1);
    write_kv_u32(out, "qwen4exp.embedding_length", K);
    write_kv_u32(out, "qwen4exp.expert_count", E);
    write_kv_u32(out, "qwen4exp.expert_feed_forward_length", N);
    write_kv_u32(out, "qwen4exp.hc_count", 4);

    auto align32 = [](uint64_t v) { return (v + 31ULL) & ~31ULL; };
    const uint64_t off_r = 0;
    const uint64_t off_g = align32(off_r + router_f32.size() * 4);
    const uint64_t off_u = align32(off_g + exp_gate_raw.size());
    const uint64_t off_d = align32(off_u + exp_up_raw.size());
    const uint64_t off_hc = align32(off_d + exp_down_raw.size());
    const uint64_t data_total = align32(off_hc + hc_raw.size());

    auto add_2d = [&](const std::string& nm, uint64_t d0, uint64_t d1, uint32_t tp, uint64_t off) {
      write_gguf_str(out, nm);
      write_u32_le(out, 2);
      write_u64_le(out, d0);
      write_u64_le(out, d1);
      write_u32_le(out, tp);
      write_u64_le(out, off);
    };
    auto add_3d = [&](const std::string& nm, uint64_t d0, uint64_t d1, uint64_t d2, uint32_t tp,
                      uint64_t off) {
      write_gguf_str(out, nm);
      write_u32_le(out, 3);
      write_u64_le(out, d0);
      write_u64_le(out, d1);
      write_u64_le(out, d2);
      write_u32_le(out, tp);
      write_u64_le(out, off);
    };

    add_2d("blk.0.ffn_gate_inp.weight", K, E, 0, off_r);         // F32
    add_3d("blk.0.ffn_gate_exps.weight", K, N, E, 23, off_g);    // IQ4_XS
    add_3d("blk.0.ffn_up_exps.weight", K, N, E, 23, off_u);      // IQ4_XS
    add_3d("blk.0.ffn_down_exps.weight", K, N, E, 23, off_d);    // IQ4_XS
    add_2d("blk.0.hc_attn_down_inject.weight", K, 20, 8, off_hc); // Q8_0

    while ((out.size() % 32) != 0) out.push_back(0);
    const size_t base = out.size();
    out.resize(base + static_cast<size_t>(data_total), 0);
    std::memcpy(out.data() + base + off_r, router_f32.data(), router_f32.size() * 4);
    std::memcpy(out.data() + base + off_g, exp_gate_raw.data(), exp_gate_raw.size());
    std::memcpy(out.data() + base + off_u, exp_up_raw.data(), exp_up_raw.size());
    std::memcpy(out.data() + base + off_d, exp_down_raw.data(), exp_down_raw.size());
    std::memcpy(out.data() + base + off_hc, hc_raw.data(), hc_raw.size());

    std::ofstream ofs(gguf_path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
  }

  // Test via arcjet-pack CLI using `--preserve-gguf --fp16-router` shorthand!
  const std::string cmd = std::string("\"") + ARCJET_PACK_BIN + "\" pack \"" + gguf_path.string() +
                          "\" -o \"" + out_dir.string() +
                          "\" --stem abl-iq4xs --preserve-gguf --fp16-router --no-engram";
  ASSERT_EQ(std::system(cmd.c_str()), 0);

  arcjet::pack::ArcjetReader rd;
  ASSERT_TRUE(rd.open((out_dir / "abl-iq4xs.arcjet").string()).ok());
  ASSERT_TRUE(rd.verify_payloads(true).ok());

  // Router upgraded from F32 -> FP16_XE; HC preserved as Q8_0_XE; experts preserved bit-exact IQ4_XS_XE.
  const auto* r_desc = rd.find_tensor("blk.0.ffn_gate_inp.weight");
  ASSERT_TRUE(r_desc != nullptr);
  ASSERT_EQ(r_desc->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::FP16_XE));

  const auto* hc_desc = rd.find_tensor("blk.0.hc_attn_down_inject.weight");
  ASSERT_TRUE(hc_desc != nullptr);
  ASSERT_EQ(hc_desc->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::Q8_0_XE));

  const auto* g_desc = rd.find_tensor("blk.0.ffn_gate_exps.weight");
  ASSERT_TRUE(g_desc != nullptr);
  ASSERT_EQ(g_desc->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::IQ4_XS_XE));
  std::vector<uint8_t> got_gate(static_cast<size_t>(g_desc->byte_size));
  ASSERT_TRUE(rd.read_tensor("blk.0.ffn_gate_exps.weight", got_gate.data(), got_gate.size()).ok());

  const uint64_t exp_raw_bytes = exp_gate_raw.size() / E;
  const uint64_t exp_xe_bytes = got_gate.size() / E;
  for (uint64_t e = 0; e < E; ++e) {
    std::vector<uint8_t> expected_xe;
    ASSERT_TRUE(arcjet::pack::repack_ggml_to_xe(arcjet::pack::GgmlType::IQ4_XS,
                                                arcjet::ArcjetDType::IQ4_XS_XE, N, K,
                                                exp_gate_raw.data() + e * exp_raw_bytes,
                                                expected_xe)
                    .ok());
    ASSERT_EQ(expected_xe.size(), static_cast<size_t>(exp_xe_bytes));
    ASSERT_EQ(std::memcmp(got_gate.data() + e * exp_xe_bytes, expected_xe.data(),
                          expected_xe.size()),
              0);
  }
}

ARCJET_TEST(v18_mse_clip_w4_sym_asym_and_direct_iq4_xs_xe) {
  constexpr uint64_t N = 16;
  constexpr uint64_t K = 256;

  // Heavy-tailed Gaussian-like + asymmetric outlier matrix.
  std::vector<float> W(N * K);
  uint32_t rng = 0x12345678u;
  auto next_u01 = [&]() -> float {
    rng = rng * 1664525u + 1013904223u;
    return static_cast<float>((rng >> 8) & 0xFFFFFFu) / static_cast<float>(1u << 24);
  };
  for (uint64_t r = 0; r < N; ++r) {
    for (uint64_t c = 0; c < K; ++c) {
      // Heavy-tailed Gaussian-like distribution (normal + 3.5-sigma tail) + mild DC shift.
      float g = -3.0f;
      for (int s = 0; s < 6; ++s) g += next_u01();
      float val = 0.05f * g + 0.03f;
      if ((c % 32) == 0) val += (r % 2 == 0) ? 0.16f : -0.18f;
      W[r * K + c] = val;
    }
  }
  // Put a constant non-zero g32 group on row 0, cols 32..63 to verify zero-range stability.
  for (uint64_t c = 32; c < 64; ++c) {
    W[0 * K + c] = 0.375f;
  }

  // 1. Symmetric W4_XE(g32): RTN vs MSE-clipped (alpha in [0.75..1.00]).
  std::vector<uint8_t> sym_rtn_buf, sym_mse_buf;
  ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W4_XE, 32, N, K, W.data(),
                                               sym_rtn_buf)
                  .ok());
  arcjet::pack::QuantizeOptions q_sym_mse{};
  q_sym_mse.awq_mse = true;
  ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W4_XE, 32, N, K, W.data(),
                                               sym_mse_buf, q_sym_mse)
                  .ok());
  std::vector<float> sym_rtn_f32, sym_mse_f32;
  ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 32, N, K,
                                              sym_rtn_buf.data(), sym_rtn_f32, false)
                  .ok());
  ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 32, N, K,
                                              sym_mse_buf.data(), sym_mse_f32, false)
                  .ok());
  const double sqnr_sym_rtn = compute_sqnr_db(W, sym_rtn_f32);
  const double sqnr_sym_mse = compute_sqnr_db(W, sym_mse_f32);
  ASSERT_TRUE(sqnr_sym_mse > sqnr_sym_rtn + 0.3);

  // 2. Asymmetric W4_XE(g32) with Plane 3 zero-point bias (RTN vs MSE-clipped).
  arcjet::pack::QuantizeOptions q_asym_rtn{};
  q_asym_rtn.asymmetric_w4 = true;
  arcjet::pack::QuantizeOptions q_asym_mse{};
  q_asym_mse.asymmetric_w4 = true;
  q_asym_mse.awq_mse = true;

  std::vector<uint8_t> asym_rtn_buf, asym_mse_buf;
  ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W4_XE, 32, N, K, W.data(),
                                               asym_rtn_buf, q_asym_rtn)
                  .ok());
  ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W4_XE, 32, N, K, W.data(),
                                               asym_mse_buf, q_asym_mse)
                  .ok());
  const uint64_t expected_asym_bytes =
      arcjet::pack::xe_packed_matrix_bytes(arcjet::ArcjetDType::W4_XE, N, K, 32, 1, true);
  ASSERT_EQ(asym_mse_buf.size(), static_cast<size_t>(expected_asym_bytes));

  std::vector<float> asym_rtn_f32, asym_mse_f32;
  ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 32, N, K,
                                              asym_rtn_buf.data(), asym_rtn_f32, true)
                  .ok());
  ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 32, N, K,
                                              asym_mse_buf.data(), asym_mse_f32, true)
                  .ok());
  const double sqnr_asym_rtn = compute_sqnr_db(W, asym_rtn_f32);
  const double sqnr_asym_mse = compute_sqnr_db(W, asym_mse_f32);
  ASSERT_TRUE(sqnr_asym_mse > sqnr_asym_rtn + 0.3);
  ASSERT_TRUE(sqnr_asym_mse > sqnr_sym_mse + 0.5);
  // Constant non-zero group must dequantize accurately (zero range -> exact bias).
  for (uint64_t c = 32; c < 64; ++c) {
    ASSERT_NEAR(asym_mse_f32[0 * K + c], 0.375f, 1e-3f);
  }

  // 3. Direct FP32 -> IQ4_XS_XE (kValuesIQ4NL) quantization (small & normal LLM weight scales).
  std::vector<float> G(N * K);
  for (size_t i = 0; i < G.size(); ++i) {
    float g = -3.0f;
    for (int s = 0; s < 6; ++s) g += next_u01();
    G[i] = 0.03f * g;  // Typical Qwen4 weight scale ~0.03 (tests FP16 subnormal safety!)
  }
  std::vector<uint8_t> iq4_buf;
  ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::IQ4_XS_XE, 256, N, K, G.data(),
                                               iq4_buf, q_sym_mse)
                  .ok());
  ASSERT_EQ(iq4_buf.size(),
            static_cast<size_t>(
                arcjet::pack::xe_packed_matrix_bytes(arcjet::ArcjetDType::IQ4_XS_XE, N, K, 256, 1)));
  std::vector<float> iq4_f32;
  ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::IQ4_XS_XE, 256, N, K,
                                              iq4_buf.data(), iq4_f32)
                  .ok());
  const double sqnr_iq4 = compute_sqnr_db(G, iq4_f32);
  ASSERT_TRUE(sqnr_iq4 >= 19.5);

  // 4. Direct FP8 safetensors -> V18_IQ4_XS pack end-to-end (defaults fp16_router ON).
  const auto st_dir = temp_dir("v18_iq4xs_st");
  const auto out_dir = temp_dir("v18_iq4xs_out");
  {
    std::ofstream cfg(st_dir / "config.json");
    cfg << R"({"text_config":{"num_hidden_layers":1,"hidden_size":256,"vocab_size":64,"num_experts":2,"moe_intermediate_size":64}})";
    std::vector<StTensorWrite> ts;
    ts.push_back({"model.language_model.layers.0.mlp.gate.weight", "BF16", {2, 256},
                  bf16_to_bytes(std::vector<float>(2 * 256, 0.125f))});
    ts.push_back({"model.language_model.layers.0.self_attn.q_proj.weight", "F8_E4M3", {256, 256},
                  std::vector<uint8_t>(256 * 256, encode_fp8_e4m3fn_exact(1.0f))});
    ts.push_back({"model.language_model.layers.0.self_attn.q_proj.weight_scale_inv", "F32", {2, 2},
                  floats_to_bytes({0.05f, 0.05f, 0.05f, 0.05f})});
    ts.push_back({"model.language_model.lm_head.weight", "BF16", {64, 256},
                  bf16_to_bytes(std::vector<float>(64 * 256, 0.05f))});
    write_safetensors_file(st_dir / "model.safetensors", ts);
  }
  arcjet::pack::PackOptions opts;
  opts.input_path = st_dir.string();
  opts.output_dir = out_dir.string();
  opts.output_stem = "v18-iq4xs";
  opts.profile = arcjet::pack::PackProfile::V18_IQ4_XS;
  opts.pack_engram = false;
  std::ostringstream log;
  auto rep = arcjet::pack::pack_checkpoint(opts, log);
  ASSERT_TRUE(rep.ok());

  arcjet::pack::ArcjetReader rd;
  ASSERT_TRUE(rd.open(rep.value().arcjet_path).ok());
  ASSERT_TRUE(rd.verify_payloads(true).ok());
  ASSERT_EQ(rd.find_tensor("blk.0.ffn_gate_inp.weight")->dtype,
            static_cast<uint16_t>(arcjet::ArcjetDType::FP16_XE));
  ASSERT_EQ(rd.find_tensor("blk.0.attn_q.weight")->dtype,
            static_cast<uint16_t>(arcjet::ArcjetDType::IQ4_XS_XE));
  ASSERT_EQ(rd.find_tensor("output.weight")->dtype,
            static_cast<uint16_t>(arcjet::ArcjetDType::W8_XE));
}

ARCJET_TEST(v18_hc_w4_mse_keeps_inject_fp16_and_norm_fp32) {
  const auto dir = temp_dir("hc_w4_mse_st");
  const auto out_dir = temp_dir("hc_w4_mse_out");

  {
    std::ofstream cfg(dir / "config.json");
    cfg << R"({
      "text_config": {
        "num_hidden_layers": 1,
        "hidden_size": 128,
        "vocab_size": 64,
        "hc_count": 4,
        "hc_lowrank": 32,
        "num_experts": 4,
        "moe_intermediate_size": 64,
        "mtp_num_hidden_layers": 1
      }
    })";
  }

  auto make_mat = [](uint64_t r, uint64_t c, float scale, float bias) {
    std::vector<float> v(r * c);
    for (uint64_t i = 0; i < r * c; ++i) {
      v[i] = scale * std::sin(static_cast<float>(i * 17 + 3) * 0.13f) + bias;
    }
    return v;
  };

  const auto down_ref = make_mat(32, 512, 0.2f, 0.03f);
  const auto inject_ref = make_mat(4, 512, 0.5f, 0.0f);
  const auto up_ref = make_mat(512, 32, 0.2f, -0.02f);

  std::vector<StTensorWrite> ts;
  const std::string p0 = "model.language_model.layers.0.";
  ts.push_back({p0 + "attn_hyper_connection.hc_norm.weight", "BF16", {512},
                bf16_to_bytes(std::vector<float>(512, 0.25f))});
  ts.push_back({p0 + "attn_hyper_connection.input_mix_weight_down.weight", "BF16", {32, 512},
                bf16_to_bytes(down_ref)});
  ts.push_back({p0 + "attn_hyper_connection.block_inject_weight.weight", "BF16", {4, 512},
                bf16_to_bytes(inject_ref)});
  ts.push_back({p0 + "attn_hyper_connection.input_mix_weight_up.weight", "BF16", {512, 32},
                bf16_to_bytes(up_ref)});
  ts.push_back({p0 + "mlp_hyper_connection.hc_norm.weight", "BF16", {512},
                bf16_to_bytes(std::vector<float>(512, 0.5f))});
  ts.push_back({p0 + "mlp_hyper_connection.input_mix_weight_down.weight", "BF16", {32, 512},
                bf16_to_bytes(down_ref)});
  ts.push_back({p0 + "mlp_hyper_connection.block_inject_weight.weight", "BF16", {4, 512},
                bf16_to_bytes(inject_ref)});
  ts.push_back({p0 + "mlp_hyper_connection.input_mix_weight_up.weight", "BF16", {512, 32},
                bf16_to_bytes(up_ref)});
  ts.push_back({"model.language_model.hyper_connection_mixer.hc_norm.weight", "BF16", {512},
                bf16_to_bytes(std::vector<float>(512, 0.0f))});
  ts.push_back({"model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", "BF16",
                {32, 512}, bf16_to_bytes(down_ref)});
  ts.push_back({"model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", "BF16",
                {512, 32}, bf16_to_bytes(up_ref)});
  ts.push_back({"mtp.hyper_connection_mixer.hc_norm.weight", "BF16", {512},
                bf16_to_bytes(std::vector<float>(512, 0.0f))});
  ts.push_back({"mtp.hyper_connection_mixer.input_mix_weight_down.weight", "BF16", {32, 512},
                bf16_to_bytes(down_ref)});
  ts.push_back({"mtp.hyper_connection_mixer.input_mix_weight_up.weight", "BF16", {512, 32},
                bf16_to_bytes(up_ref)});
  ts.push_back({p0 + "mlp.gate.weight", "BF16", {4, 128},
                bf16_to_bytes(std::vector<float>(4 * 128, 0.125f))});
  ts.push_back({"model.language_model.embed_tokens.weight", "BF16", {64, 128},
                bf16_to_bytes(std::vector<float>(64 * 128, 0.1f))});
  ts.push_back({"lm_head.weight", "BF16", {64, 128},
                bf16_to_bytes(std::vector<float>(64 * 128, 0.1f))});
  write_safetensors_file(dir / "model.safetensors", ts);

  // 1. CLI test: --profile v18-w4-xe --hc-w4-mse
  const std::string cmd = std::string("\"") + ARCJET_PACK_BIN + "\" pack \"" + dir.string() +
                          "\" -o \"" + out_dir.string() +
                          "\" --stem hc-w4-asym --profile v18-w4-xe --hc-w4-mse --no-engram";
  ASSERT_EQ(std::system(cmd.c_str()), 0);

  arcjet::pack::ArcjetReader rd;
  ASSERT_TRUE(rd.open((out_dir / "hc-w4-asym.arcjet").string()).ok());
  ASSERT_TRUE(rd.verify_payloads(true).ok());

  // Unfused hc_down (W4_XE asym g32) + hc_inject (FP16_XE) + hc_up (W4_XE asym g32) + hc_norm (FP32)
  ASSERT_TRUE(rd.find_tensor("blk.0.hc_attn_down_inject.weight") == nullptr);
  ASSERT_TRUE(rd.find_tensor("blk.0.hc_ffn_down_inject.weight") == nullptr);

  const uint64_t down_asym_bytes =
      arcjet::pack::xe_packed_matrix_bytes(arcjet::ArcjetDType::W4_XE, 32, 512, 32, 1, true);
  const uint64_t up_asym_bytes =
      arcjet::pack::xe_packed_matrix_bytes(arcjet::ArcjetDType::W4_XE, 512, 32, 32, 1, true);

  for (const char* nm : {"blk.0.hc_attn_down.weight", "blk.0.hc_ffn_down.weight",
                         "output_hc_down.weight", "blk.1.nextn.hc_head_down.weight"}) {
    const auto* td = rd.find_tensor(nm);
    ASSERT_TRUE(td != nullptr);
    ASSERT_EQ(td->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::W4_XE));
    ASSERT_EQ(td->quant_group_size, 32u);
    ASSERT_EQ(td->byte_size, down_asym_bytes);
  }
  for (const char* nm : {"blk.0.hc_attn_up.weight", "blk.0.hc_ffn_up.weight",
                         "output_hc_up.weight", "blk.1.nextn.hc_head_up.weight"}) {
    const auto* td = rd.find_tensor(nm);
    ASSERT_TRUE(td != nullptr);
    ASSERT_EQ(td->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::W4_XE));
    ASSERT_EQ(td->quant_group_size, 32u);
    ASSERT_EQ(td->byte_size, up_asym_bytes);
  }
  for (const char* nm : {"blk.0.hc_attn_inject.weight", "blk.0.hc_ffn_inject.weight"}) {
    const auto* td = rd.find_tensor(nm);
    ASSERT_TRUE(td != nullptr);
    ASSERT_EQ(td->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::FP16_XE));
    ASSERT_EQ(td->shape[0], 4u);
    ASSERT_EQ(td->shape[1], 512u);
  }
  for (const char* nm : {"blk.0.hc_attn_norm.weight", "blk.0.hc_ffn_norm.weight",
                         "output_hc_norm.weight", "blk.1.nextn.hc_head_norm.weight"}) {
    const auto* td = rd.find_tensor(nm);
    ASSERT_TRUE(td != nullptr);
    ASSERT_EQ(td->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::FP32));
  }
  ASSERT_EQ(rd.find_tensor("blk.0.ffn_gate_inp.weight")->dtype,
            static_cast<uint16_t>(arcjet::ArcjetDType::FP16_XE));
  ASSERT_EQ(rd.find_tensor("token_embd.weight")->dtype,
            static_cast<uint16_t>(arcjet::ArcjetDType::W8_XE));
  ASSERT_EQ(rd.find_tensor("output.weight")->dtype,
            static_cast<uint16_t>(arcjet::ArcjetDType::W8_XE));

  // Verify dequantized SQNR on hc_attn_down (asymmetric W4_XE) and hc_attn_inject (FP16_XE).
  std::vector<uint8_t> d_raw(static_cast<size_t>(down_asym_bytes));
  ASSERT_TRUE(rd.read_tensor("blk.0.hc_attn_down.weight", d_raw.data(), d_raw.size()).ok());
  std::vector<float> d_deq;
  ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 32, 32, 512, d_raw.data(),
                                              d_deq, true)
                  .ok());
  ASSERT_TRUE(compute_sqnr_db(down_ref, d_deq) >= 20.0);

  const auto* inj_td = rd.find_tensor("blk.0.hc_attn_inject.weight");
  std::vector<uint8_t> inj_raw(static_cast<size_t>(inj_td->byte_size));
  ASSERT_TRUE(rd.read_tensor("blk.0.hc_attn_inject.weight", inj_raw.data(), inj_raw.size()).ok());
  std::vector<float> inj_deq;
  ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::FP16_XE, 0, 4, 512,
                                              inj_raw.data(), inj_deq)
                  .ok());
  ASSERT_TRUE(compute_sqnr_db(inject_ref, inj_deq) >= 40.0);

  // 2. Symmetric variant (--hc-w4-sym) keeps inject FP16_XE and uses 2-plane symmetric W4_XE.
  {
    arcjet::pack::PackOptions sopts;
    sopts.input_path = dir.string();
    sopts.output_dir = out_dir.string();
    sopts.output_stem = "hc-w4-sym";
    sopts.profile = arcjet::pack::PackProfile::V18_W4_XE;
    sopts.hc_w4_mse = true;
    sopts.hc_w4_sym = true;
    sopts.pack_engram = false;
    std::ostringstream log;
    auto rep = arcjet::pack::pack_checkpoint(sopts, log);
    ASSERT_TRUE(rep.ok());

    arcjet::pack::ArcjetReader srd;
    ASSERT_TRUE(srd.open(rep.value().arcjet_path).ok());
    ASSERT_TRUE(srd.verify_payloads(true).ok());
    const auto* sd = srd.find_tensor("blk.0.hc_attn_down.weight");
    ASSERT_TRUE(sd != nullptr);
    ASSERT_EQ(sd->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::W4_XE));
    ASSERT_EQ(sd->byte_size,
              arcjet::pack::xe_packed_matrix_bytes(arcjet::ArcjetDType::W4_XE, 32, 512, 32, 1,
                                                   false));
    ASSERT_EQ(srd.find_tensor("blk.0.hc_attn_inject.weight")->dtype,
              static_cast<uint16_t>(arcjet::ArcjetDType::FP16_XE));
  }

  // 3. Fused GGUF `blk.0.hc_attn_down_inject.weight` [36, 256] splits cleanly under --hc-w4-mse!
  {
    const auto gpath = dir / "fused_hc.gguf";
    const auto q8_di = make_q8_0_blocks(36, 256);
    const auto q8_up = make_q8_0_blocks(256, 32);
    std::vector<uint8_t> out;
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    write_u32_le(out, 3);
    write_u64_le(out, 3);  // n_tensors
    write_u64_le(out, 4);  // n_kv
    write_kv_str(out, "general.architecture", "qwen4exp");
    write_kv_u32(out, "qwen4exp.block_count", 1);
    write_kv_u32(out, "qwen4exp.hc_count", 4);
    write_kv_u32(out, "qwen4exp.hc_lowrank", 32);

    auto align32 = [](uint64_t v) { return (v + 31ULL) & ~31ULL; };
    const uint64_t off_di = 0;
    const uint64_t off_up = align32(off_di + q8_di.size());
    const uint64_t off_nm = align32(off_up + q8_up.size());
    const uint64_t total = align32(off_nm + 256 * 4);

    write_gguf_str(out, "blk.0.hc_attn_down_inject.weight");
    write_u32_le(out, 2);
    write_u64_le(out, 256);
    write_u64_le(out, 36);
    write_u32_le(out, 8);  // Q8_0
    write_u64_le(out, off_di);

    write_gguf_str(out, "blk.0.hc_attn_up.weight");
    write_u32_le(out, 2);
    write_u64_le(out, 32);
    write_u64_le(out, 256);
    write_u32_le(out, 8);  // Q8_0
    write_u64_le(out, off_up);

    write_gguf_str(out, "blk.0.hc_attn_norm.weight");
    write_u32_le(out, 1);
    write_u64_le(out, 256);
    write_u32_le(out, 0);  // F32
    write_u64_le(out, off_nm);

    while ((out.size() % 32) != 0) out.push_back(0);
    const size_t base = out.size();
    out.resize(base + static_cast<size_t>(total), 0);
    std::memcpy(out.data() + base + off_di, q8_di.data(), q8_di.size());
    std::memcpy(out.data() + base + off_up, q8_up.data(), q8_up.size());
    std::vector<float> nm(256, 1.0f);
    std::memcpy(out.data() + base + off_nm, nm.data(), nm.size() * 4);
    std::ofstream gfs(gpath, std::ios::binary);
    gfs.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
    gfs.close();

    arcjet::pack::PackOptions gopts;
    gopts.input_path = gpath.string();
    gopts.output_dir = out_dir.string();
    gopts.output_stem = "gguf-hc-split";
    gopts.profile = arcjet::pack::PackProfile::V18_W4_XE;
    gopts.hc_w4_mse = true;
    gopts.pack_engram = false;
    std::ostringstream log;
    auto grep = arcjet::pack::pack_checkpoint(gopts, log);
    if (!grep.ok()) {
      std::fprintf(stderr, "grep failed: %s\n", grep.message().c_str());
    }
    ASSERT_TRUE(grep.ok());

    arcjet::pack::ArcjetReader grd;
    ASSERT_TRUE(grd.open(grep.value().arcjet_path).ok());
    ASSERT_TRUE(grd.verify_payloads(true).ok());
    ASSERT_TRUE(grd.find_tensor("blk.0.hc_attn_down_inject.weight") == nullptr);
    ASSERT_EQ(grd.find_tensor("blk.0.hc_attn_down.weight")->dtype,
              static_cast<uint16_t>(arcjet::ArcjetDType::W4_XE));
    ASSERT_EQ(grd.find_tensor("blk.0.hc_attn_down.weight")->shape[0], 32u);
    ASSERT_EQ(grd.find_tensor("blk.0.hc_attn_inject.weight")->dtype,
              static_cast<uint16_t>(arcjet::ArcjetDType::FP16_XE));
    ASSERT_EQ(grd.find_tensor("blk.0.hc_attn_inject.weight")->shape[0], 4u);
    ASSERT_EQ(grd.find_tensor("blk.0.hc_attn_up.weight")->dtype,
              static_cast<uint16_t>(arcjet::ArcjetDType::W4_XE));
    ASSERT_EQ(grd.find_tensor("blk.0.hc_attn_norm.weight")->dtype,
              static_cast<uint16_t>(arcjet::ArcjetDType::FP32));
  }

  // 4. Contradictory --hc-w4-mse + --fp16-router-hc rejected cleanly.
  {
    arcjet::pack::PackOptions bad;
    bad.input_path = dir.string();
    bad.output_dir = out_dir.string();
    bad.output_stem = "bad-combo";
    bad.profile = arcjet::pack::PackProfile::V18_W4_XE;
    bad.hc_w4_mse = true;
    bad.fp16_router_hc = true;
    bad.pack_engram = false;
    std::ostringstream log;
    auto brep = arcjet::pack::pack_checkpoint(bad, log);
    ASSERT_TRUE(!brep.ok());
    ASSERT_EQ(static_cast<int>(brep.error()),
              static_cast<int>(arcjet::ErrorCode::INVALID_ARGUMENT));
  }
}

ARCJET_TEST(v18_overflow_safe_parsing_and_size_checks) {
  const auto dir = temp_dir("overflow_guards");

  auto write_raw_st = [&](const fs::path& p, const std::string& hdr_json,
                          const std::vector<uint8_t>& payload = {}) {
    std::ofstream ofs(p, std::ios::binary);
    const uint64_t hlen = hdr_json.size();
    ofs.write(reinterpret_cast<const char*>(&hlen), 8);
    ofs.write(hdr_json.data(), static_cast<std::streamsize>(hdr_json.size()));
    if (!payload.empty()) {
      ofs.write(reinterpret_cast<const char*>(payload.data()),
                static_cast<std::streamsize>(payload.size()));
    }
    ofs.close();
  };

  // 1. Negative shape dimension in safetensors header must be rejected!
  {
    const auto p = dir / "neg_dim.safetensors";
    write_raw_st(
        p, "{\"model.layers.0.self_attn.q_proj.weight\":{\"dtype\":\"F32\",\"shape\":[-1,16],\"data_offsets\":[0,0]}}");
    arcjet::pack::SafetensorsReader sr;
    auto r = sr.open(p.string());
    ASSERT_TRUE(!r.ok());
    ASSERT_EQ(static_cast<int>(r.error()), static_cast<int>(arcjet::ErrorCode::CORRUPT_FORMAT));
  }

  // 2. Huge 2D shape whose product overflows uint64_t (2^60 * 32 wraps to 0) must be rejected!
  {
    const auto p = dir / "mul_overflow.safetensors";
    write_raw_st(
        p, "{\"model.layers.0.self_attn.q_proj.weight\":{\"dtype\":\"F32\",\"shape\":[1152921504606846976,32],\"data_offsets\":[0,0]}}");
    arcjet::pack::SafetensorsReader sr;
    auto r = sr.open(p.string());
    ASSERT_TRUE(!r.ok());
    ASSERT_EQ(static_cast<int>(r.error()), static_cast<int>(arcjet::ErrorCode::CORRUPT_FORMAT));
  }

  // 3. Negative data_offsets in safetensors header must be rejected!
  {
    const auto p = dir / "neg_off.safetensors";
    write_raw_st(
        p, "{\"model.layers.0.self_attn.q_proj.weight\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[-16,-4]}}");
    arcjet::pack::SafetensorsReader sr;
    auto r = sr.open(p.string());
    ASSERT_TRUE(!r.ok());
    ASSERT_EQ(static_cast<int>(r.error()), static_cast<int>(arcjet::ErrorCode::CORRUPT_FORMAT));
  }

  // 3b. Truncated / oversized data_offsets span vs shape*dtype bytes must be rejected!
  {
    const auto p_short = dir / "short_span.safetensors";
    write_raw_st(
        p_short,
        "{\"model.layers.0.self_attn.q_proj.weight\":{\"dtype\":\"F32\",\"shape\":[4,4],\"data_offsets\":[0,16]}}",
        std::vector<uint8_t>(16, 0));
    arcjet::pack::SafetensorsReader sr_short;
    auto r_short = sr_short.open(p_short.string());
    ASSERT_TRUE(!r_short.ok());
    ASSERT_EQ(static_cast<int>(r_short.error()),
              static_cast<int>(arcjet::ErrorCode::CORRUPT_FORMAT));

    const auto p_long = dir / "long_span.safetensors";
    write_raw_st(
        p_long,
        "{\"model.layers.0.self_attn.q_proj.weight\":{\"dtype\":\"F32\",\"shape\":[4,4],\"data_offsets\":[0,128]}}",
        std::vector<uint8_t>(128, 0));
    arcjet::pack::SafetensorsReader sr_long;
    auto r_long = sr_long.open(p_long.string());
    ASSERT_TRUE(!r_long.ok());
    ASSERT_EQ(static_cast<int>(r_long.error()),
              static_cast<int>(arcjet::ErrorCode::CORRUPT_FORMAT));
  }

  // 4. xe_packed_matrix_bytes overflow must return 0 cleanly (never wrap to bogus small size).
  ASSERT_EQ(arcjet::pack::xe_packed_matrix_bytes(arcjet::ArcjetDType::W4_XE,
                                                 std::numeric_limits<uint64_t>::max() - 1ULL, 32,
                                                 32, 1),
            0ULL);
  ASSERT_EQ(arcjet::pack::xe_packed_matrix_bytes(arcjet::ArcjetDType::W8_XE, 1ULL << 40,
                                                 1ULL << 30, 32, 1),
            0ULL);
  ASSERT_EQ(arcjet::pack::xe_packed_matrix_bytes(arcjet::ArcjetDType::FP32, 1ULL << 40, 1ULL << 30,
                                                 0, 1),
            0ULL);
  ASSERT_EQ(arcjet::pack::xe_packed_matrix_bytes(arcjet::ArcjetDType::W4_XE, 1024, 1024, 32,
                                                 std::numeric_limits<uint64_t>::max() / 16ULL),
            0ULL);

  // 5. quantize_f32_to_xe & dequant_xe_to_f32 reject overflowing dims cleanly.
  {
    float dummy = 0.0f;
    std::vector<uint8_t> out_b;
    auto qr = arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W4_XE, 32, 1ULL << 40,
                                               1ULL << 30, &dummy, out_b);
    ASSERT_TRUE(!qr.ok());
    ASSERT_EQ(static_cast<int>(qr.error()), static_cast<int>(arcjet::ErrorCode::INVALID_ARGUMENT));

    std::vector<float> out_f;
    uint8_t dummy_b = 0;
    auto dr = arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 32, 1ULL << 40,
                                              1ULL << 30, &dummy_b, out_f);
    ASSERT_TRUE(!dr.ok());
    ASSERT_EQ(static_cast<int>(dr.error()), static_cast<int>(arcjet::ErrorCode::INVALID_ARGUMENT));
  }
}

ARCJET_TEST(v18_iq4_xs_xe_zero_fp16_subnormals_ftz_safe) {
  constexpr uint64_t N = 16;
  constexpr uint64_t K = 256;
  const uint64_t nb_cnt = (N + 7ULL) / 8ULL;
  const uint64_t k_blocks_32 = K / 32ULL;
  const uint64_t k_blocks_256 = K / 256ULL;
  const size_t p3_off =
      static_cast<size_t>(nb_cnt * k_blocks_32 * 128ULL + nb_cnt * k_blocks_32 * 8ULL);
  const size_t p3_count = static_cast<size_t>(nb_cnt * k_blocks_256 * 8ULL);

  const float target_amaxes[4] = {0.5f, 0.05f, 0.002f, 1e-5f};
  uint32_t rng = 0x51A7BEEFu;
  auto next_u01 = [&]() -> float {
    rng = rng * 1664525u + 1013904223u;
    return static_cast<float>((rng >> 8) & 0xFFFFFFu) / static_cast<float>(1u << 24);
  };

  std::vector<float> base(N * K);
  float base_max = 0.0f;
  for (size_t i = 0; i < base.size(); ++i) {
    float g = -3.0f;
    for (int s = 0; s < 6; ++s) g += next_u01();
    base[i] = g;
    base_max = std::max(base_max, std::fabs(g));
  }

  for (float target_amax : target_amaxes) {
    std::vector<float> W(N * K);
    const float gain = target_amax / base_max;
    for (size_t i = 0; i < W.size(); ++i) W[i] = base[i] * gain;

    for (bool mse : {false, true}) {
      arcjet::pack::QuantizeOptions qo{};
      qo.awq_mse = mse;
      std::vector<uint8_t> packed;
      ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::IQ4_XS_XE, 256, N, K,
                                                   W.data(), packed, qo)
                      .ok());

      // Inspect raw Plane 3 FP16 super-block scales: ZERO subnormals allowed (GPU FTZ safety).
      std::vector<uint8_t> ftz_packed = packed;
      size_t subnormal_count = 0;
      for (size_t i = 0; i < p3_count; ++i) {
        uint16_t d_h = 0;
        std::memcpy(&d_h, packed.data() + p3_off + i * 2, 2);
        const uint16_t abs_bits = static_cast<uint16_t>(d_h & 0x7FFFu);
        const bool is_subnormal = (abs_bits != 0u) && ((abs_bits & 0x7C00u) == 0u);
        if (is_subnormal) {
          ++subnormal_count;
          const uint16_t zero = 0u;
          std::memcpy(ftz_packed.data() + p3_off + i * 2, &zero, 2);
        }
      }
      ASSERT_EQ(subnormal_count, 0u);

      std::vector<float> deq_cpu, deq_ftz;
      ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::IQ4_XS_XE, 256, N, K,
                                                  packed.data(), deq_cpu)
                      .ok());
      ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::IQ4_XS_XE, 256, N, K,
                                                  ftz_packed.data(), deq_ftz)
                      .ok());
      float max_ftz_diff = 0.0f;
      float max_abs_deq = 0.0f;
      float max_abs_err = 0.0f;
      for (size_t i = 0; i < W.size(); ++i) {
        ASSERT_TRUE(std::isfinite(deq_cpu[i]));
        max_ftz_diff = std::max(max_ftz_diff, std::fabs(deq_cpu[i] - deq_ftz[i]));
        max_abs_deq = std::max(max_abs_deq, std::fabs(deq_cpu[i]));
        max_abs_err = std::max(max_abs_err, std::fabs(deq_cpu[i] - W[i]));
      }
      ASSERT_EQ(max_ftz_diff, 0.0f);

      if (target_amax >= 0.05f) {
        const double sqnr = compute_sqnr_db(W, deq_cpu);
        ASSERT_TRUE(sqnr >= 19.5);
      } else if (target_amax >= 0.001f) {
        ASSERT_TRUE(max_abs_deq >= 0.001f);
        const double sqnr = compute_sqnr_db(W, deq_cpu);
        ASSERT_TRUE(sqnr >= 10.0);
      } else {
        ASSERT_TRUE(max_abs_err <= 2e-5f);
      }
    }
  }
}

ARCJET_TEST(v18_bare_engram_shard_per_shard_scales) {
  const auto dir = temp_dir("engram_bare_scales_st");
  const auto out_dir = temp_dir("engram_bare_scales_out");

  {
    std::ofstream cfg(dir / "config.json");
    cfg << R"({
      "text_config": {
        "num_hidden_layers": 2,
        "hidden_size": 128,
        "vocab_size": 64,
        "ple_layer_ids": [2]
      }
    })";
  }

  std::vector<StTensorWrite> ts;
  const std::string p1 = "model.language_model.layers.1.";
  ts.push_back({p1 + "ple.key_proj.weight", "BF16", {128, 128},
                bf16_to_bytes(std::vector<float>(128 * 128, 0.25f))});
  ts.push_back({p1 + "ple.ple_embedding.layer_multipliers", "U64", {3},
                u64_to_bytes({11ULL, 22ULL, 33ULL})});
  ts.push_back({p1 + "ple.ple_embedding.ngram_heads_offsets", "U64", {2},
                u64_to_bytes({0ULL, 4ULL})});
  ts.push_back({p1 + "ple.ple_embedding.ngram_heads_vocab_sizes", "U64", {2},
                u64_to_bytes({4ULL, 4ULL})});
  // Bare shard_0 paired with shard_0.weight_scale (BF16 = 2.5f).
  ts.push_back({p1 + "ple.ple_embedding.ngram_embedding.shard_0", "F8_E4M3", {4, 128},
                std::vector<uint8_t>(4 * 128, encode_fp8_e4m3fn_exact(1.0f))});
  ts.push_back({p1 + "ple.ple_embedding.ngram_embedding.shard_0.weight_scale", "BF16", {1},
                bf16_to_bytes({2.5f})});
  // Bare shard_1 paired with shard_1.scale (F32 = 4.0f).
  ts.push_back({p1 + "ple.ple_embedding.ngram_embedding.shard_1", "F8_E4M3", {4, 128},
                std::vector<uint8_t>(4 * 128, encode_fp8_e4m3fn_exact(-1.0f))});
  ts.push_back({p1 + "ple.ple_embedding.ngram_embedding.shard_1.scale", "F32", {1},
                floats_to_bytes({4.0f})});
  // 2D scale tensor ending in _scale must NOT be mistaken for an engram shard!
  ts.push_back({p1 + "ple.ple_embedding.ngram_embedding.aux_scale", "F32", {2, 128},
                floats_to_bytes(std::vector<float>(2 * 128, 1.0f))});
  write_safetensors_file(dir / "model.safetensors", ts);

  arcjet::pack::PackOptions opts;
  opts.input_path = dir.string();
  opts.output_dir = out_dir.string();
  opts.output_stem = "engram-bare-scales";
  opts.profile = arcjet::pack::PackProfile::NATIVE_W8;
  opts.pack_engram = true;
  opts.engram_dtype = arcjet::ArcjetDType::Q8_0;
  opts.engram_dtype_explicit = true;
  opts.verify_after_pack = true;
  std::ostringstream log;
  auto rep = arcjet::pack::pack_checkpoint(opts, log);
  ASSERT_TRUE(rep.ok());
  ASSERT_TRUE(!rep.value().engram_path.empty());

  arcjet::pack::EngramReader er;
  ASSERT_TRUE(er.open(rep.value().engram_path).ok());
  ASSERT_TRUE(er.verify_data_sha256().ok());
  ASSERT_EQ(er.header().num_rows, 8u);
  std::vector<uint8_t> eraw(8 * er.header().row_byte_stride);
  ASSERT_TRUE(er.read_rows(0, 8, eraw.data(), eraw.size()).ok());
  std::vector<float> ef32;
  ASSERT_TRUE(arcjet::pack::dequant_engram_rows_f32(arcjet::ArcjetDType::Q8_0, 8, eraw.data(), ef32)
                  .ok());
  ASSERT_NEAR(ef32[0 * 128 + 0], 2.5f, 0.05f);   // shard_0: +1.0 * 2.5
  ASSERT_NEAR(ef32[4 * 128 + 0], -4.0f, 0.05f);  // shard_1: -1.0 * 4.0
}

ARCJET_TEST(v18_patch_mtp_preserves_asymmetric_w4_and_unfused_hc) {
  const auto base_dir = temp_dir("patch_mtp_asym_base");
  const auto mtp_dir = temp_dir("patch_mtp_asym_new");
  const auto out_dir = temp_dir("patch_mtp_asym_out");

  auto make_mat = [](uint64_t r, uint64_t c, float scale, float bias, float phase) {
    std::vector<float> v(r * c);
    for (uint64_t i = 0; i < r * c; ++i) {
      v[i] = scale * std::sin(static_cast<float>(i * 13 + 7) * 0.11f + phase) + bias;
    }
    return v;
  };

  auto write_cfg = [](const fs::path& d) {
    std::ofstream cfg(d / "config.json");
    cfg << R"({
      "text_config": {
        "num_hidden_layers": 1,
        "hidden_size": 128,
        "vocab_size": 64,
        "hc_count": 4,
        "hc_lowrank": 32,
        "num_experts": 4,
        "moe_intermediate_size": 64,
        "mtp_num_hidden_layers": 1
      }
    })";
  };

  write_cfg(base_dir);
  write_cfg(mtp_dir);

  // Base checkpoint with layer 0 + MTP layer 1 (unfused HC + hc_head_down/up).
  {
    std::vector<StTensorWrite> ts;
    const std::string p0 = "model.language_model.layers.0.";
    ts.push_back({p0 + "attn_hyper_connection.input_mix_weight_down.weight", "BF16", {32, 512},
                  bf16_to_bytes(make_mat(32, 512, 0.2f, 0.04f, 0.0f))});
    ts.push_back({p0 + "attn_hyper_connection.block_inject_weight.weight", "BF16", {4, 512},
                  bf16_to_bytes(make_mat(4, 512, 0.4f, 0.0f, 0.1f))});
    ts.push_back({p0 + "attn_hyper_connection.input_mix_weight_up.weight", "BF16", {512, 32},
                  bf16_to_bytes(make_mat(512, 32, 0.2f, -0.03f, 0.2f))});
    ts.push_back({"mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight", "BF16",
                  {32, 512}, bf16_to_bytes(make_mat(32, 512, 0.2f, 0.05f, 0.3f))});
    ts.push_back({"mtp.layers.0.attn_hyper_connection.block_inject_weight.weight", "BF16", {4, 512},
                  bf16_to_bytes(make_mat(4, 512, 0.4f, 0.0f, 0.4f))});
    ts.push_back({"mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight", "BF16",
                  {512, 32}, bf16_to_bytes(make_mat(512, 32, 0.2f, -0.04f, 0.5f))});
    ts.push_back({"mtp.hyper_connection_mixer.input_mix_weight_down.weight", "BF16", {32, 512},
                  bf16_to_bytes(make_mat(32, 512, 0.2f, 0.06f, 0.6f))});
    ts.push_back({"mtp.hyper_connection_mixer.input_mix_weight_up.weight", "BF16", {512, 32},
                  bf16_to_bytes(make_mat(512, 32, 0.2f, -0.05f, 0.7f))});
    write_safetensors_file(base_dir / "model.safetensors", ts);
  }

  arcjet::pack::PackOptions opts;
  opts.input_path = base_dir.string();
  opts.output_dir = out_dir.string();
  opts.output_stem = "base-hcw4";
  opts.profile = arcjet::pack::PackProfile::V18_W4_XE;
  opts.hc_w4_mse = true;
  opts.pack_engram = false;
  std::ostringstream log;
  auto base_rep = arcjet::pack::pack_checkpoint(opts, log);
  ASSERT_TRUE(base_rep.ok());

  // New MTP source with distinct biased weights.
  const auto new_attn_down = make_mat(32, 512, 0.25f, 0.09f, 1.5f);
  const auto new_attn_inject = make_mat(4, 512, 0.5f, 0.02f, 1.8f);
  const auto new_head_down = make_mat(32, 512, 0.25f, -0.08f, 2.1f);
  const auto new_head_up = make_mat(512, 32, 0.25f, 0.07f, 2.4f);
  {
    std::vector<StTensorWrite> ts;
    ts.push_back({"mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight", "BF16",
                  {32, 512}, bf16_to_bytes(new_attn_down)});
    ts.push_back({"mtp.layers.0.attn_hyper_connection.block_inject_weight.weight", "BF16", {4, 512},
                  bf16_to_bytes(new_attn_inject)});
    ts.push_back({"mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight", "BF16",
                  {512, 32}, bf16_to_bytes(make_mat(512, 32, 0.2f, 0.03f, 2.0f))});
    ts.push_back({"mtp.hyper_connection_mixer.input_mix_weight_down.weight", "BF16", {32, 512},
                  bf16_to_bytes(new_head_down)});
    ts.push_back({"mtp.hyper_connection_mixer.input_mix_weight_up.weight", "BF16", {512, 32},
                  bf16_to_bytes(new_head_up)});
    write_safetensors_file(mtp_dir / "model.safetensors", ts);
  }

  arcjet::pack::PatchMtpOptions popts;
  popts.existing_arcjet_path = base_rep.value().arcjet_path;
  popts.mtp_source_path = mtp_dir.string();
  popts.output_arcjet_path = (out_dir / "patched-hcw4.arcjet").string();
  popts.verify_after_pack = true;
  auto prep = arcjet::pack::patch_mtp_checkpoint(popts, log);
  if (!prep.ok()) {
    std::fprintf(stderr, "patch_mtp_checkpoint failed: %s\n", prep.message().c_str());
  }
  ASSERT_TRUE(prep.ok());

  arcjet::pack::ArcjetReader rd;
  ASSERT_TRUE(rd.open(popts.output_arcjet_path).ok());
  ASSERT_TRUE(rd.verify_payloads(true).ok());

  const uint64_t down_asym_bytes =
      arcjet::pack::xe_packed_matrix_bytes(arcjet::ArcjetDType::W4_XE, 32, 512, 32, 1, true);
  // Unfused HC must be preserved (NOT re-fused into 4-bit down_inject), AND 3-plane asym W4_XE kept!
  ASSERT_TRUE(rd.find_tensor("blk.1.hc_attn_down_inject.weight") == nullptr);
  const auto* td_ad = rd.find_tensor("blk.1.hc_attn_down.weight");
  const auto* td_ai = rd.find_tensor("blk.1.hc_attn_inject.weight");
  const auto* td_hd = rd.find_tensor("blk.1.nextn.hc_head_down.weight");
  ASSERT_TRUE(td_ad != nullptr && td_ai != nullptr && td_hd != nullptr);
  ASSERT_EQ(td_ad->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::W4_XE));
  ASSERT_EQ(td_ad->byte_size, down_asym_bytes);
  ASSERT_EQ(td_ai->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::FP16_XE));
  ASSERT_EQ(td_hd->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::W4_XE));
  ASSERT_EQ(td_hd->byte_size, down_asym_bytes);

  std::vector<uint8_t> raw_hd(static_cast<size_t>(down_asym_bytes));
  ASSERT_TRUE(rd.read_tensor("blk.1.nextn.hc_head_down.weight", raw_hd.data(), raw_hd.size()).ok());
  std::vector<float> deq_hd;
  ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 32, 32, 512, raw_hd.data(),
                                              deq_hd, true)
                  .ok());
  ASSERT_TRUE(compute_sqnr_db(new_head_down, deq_hd) >= 20.0);

  std::vector<uint8_t> raw_ad(static_cast<size_t>(down_asym_bytes));
  ASSERT_TRUE(rd.read_tensor("blk.1.hc_attn_down.weight", raw_ad.data(), raw_ad.size()).ok());
  std::vector<float> deq_ad;
  ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 32, 32, 512, raw_ad.data(),
                                              deq_ad, true)
                  .ok());
  ASSERT_TRUE(compute_sqnr_db(new_attn_down, deq_ad) >= 20.0);
}

ARCJET_TEST(v18_cli_asymmetric_w4_mse_general_tensors) {
  const auto dir = temp_dir("asym_w4_cli_st");
  const auto out_dir = temp_dir("asym_w4_cli_out");

  {
    std::ofstream cfg(dir / "config.json");
    cfg << R"({
      "text_config": {
        "num_hidden_layers": 1,
        "hidden_size": 128,
        "vocab_size": 64,
        "num_experts": 4,
        "moe_intermediate_size": 64
      }
    })";
  }

  auto make_biased = [](uint64_t r, uint64_t c, float bias, float phase) {
    std::vector<float> v(r * c);
    for (uint64_t i = 0; i < r * c; ++i) {
      v[i] = 0.15f * std::sin(static_cast<float>(i * 11 + 5) * 0.17f + phase) + bias;
    }
    return v;
  };

  const auto q_ref = make_biased(64, 128, 0.08f, 0.0f);
  const auto e0_gate_ref = make_biased(64, 128, -0.07f, 0.5f);
  std::vector<StTensorWrite> ts;
  const std::string p0 = "model.language_model.layers.0.";
  ts.push_back({p0 + "self_attn.q_proj.weight", "BF16", {64, 128}, bf16_to_bytes(q_ref)});
  ts.push_back({p0 + "mlp.gate.weight", "BF16", {4, 128},
                bf16_to_bytes(std::vector<float>(4 * 128, 0.125f))});
  for (int e = 0; e < 4; ++e) {
    const std::string ep = p0 + "mlp.experts." + std::to_string(e) + ".";
    const auto g = (e == 0) ? e0_gate_ref : make_biased(64, 128, 0.06f, static_cast<float>(e));
    ts.push_back({ep + "gate_proj.weight", "BF16", {64, 128}, bf16_to_bytes(g)});
    ts.push_back({ep + "up_proj.weight", "BF16", {64, 128},
                  bf16_to_bytes(make_biased(64, 128, -0.05f, static_cast<float>(e + 10)))});
    ts.push_back({ep + "down_proj.weight", "BF16", {128, 64},
                  bf16_to_bytes(make_biased(128, 64, 0.05f, static_cast<float>(e + 20)))});
  }
  write_safetensors_file(dir / "model.safetensors", ts);

  const std::string cmd = std::string("\"") + ARCJET_PACK_BIN + "\" pack \"" + dir.string() +
                          "\" -o \"" + out_dir.string() +
                          "\" --stem general-asym-w4 --profile v18-w4-xe --mse-clip "
                          "--asymmetric-w4 --no-engram";
  ASSERT_EQ(std::system(cmd.c_str()), 0);

  arcjet::pack::ArcjetReader rd;
  ASSERT_TRUE(rd.open((out_dir / "general-asym-w4.arcjet").string()).ok());
  ASSERT_TRUE(rd.verify_payloads(true).ok());

  const uint64_t q_asym_bytes =
      arcjet::pack::xe_packed_matrix_bytes(arcjet::ArcjetDType::W4_XE, 64, 128, 32, 1, true);
  const uint64_t exp_asym_bytes =
      arcjet::pack::xe_packed_matrix_bytes(arcjet::ArcjetDType::W4_XE, 64, 128, 32, 4, true);

  const auto* qd = rd.find_tensor("blk.0.attn_q.weight");
  const auto* gd = rd.find_tensor("blk.0.ffn_gate_exps.weight");
  ASSERT_TRUE(qd != nullptr && gd != nullptr);
  ASSERT_EQ(qd->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::W4_XE));
  ASSERT_EQ(qd->byte_size, q_asym_bytes);
  ASSERT_EQ(gd->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::W4_XE));
  ASSERT_EQ(gd->byte_size, exp_asym_bytes);

  std::vector<uint8_t> q_raw(static_cast<size_t>(q_asym_bytes));
  ASSERT_TRUE(rd.read_tensor("blk.0.attn_q.weight", q_raw.data(), q_raw.size()).ok());
  std::vector<float> q_deq;
  ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 32, 64, 128, q_raw.data(),
                                              q_deq, true)
                  .ok());
  ASSERT_TRUE(compute_sqnr_db(q_ref, q_deq) >= 20.0);

  std::vector<uint8_t> g_raw(static_cast<size_t>(exp_asym_bytes));
  ASSERT_TRUE(rd.read_tensor("blk.0.ffn_gate_exps.weight", g_raw.data(), g_raw.size()).ok());
  std::vector<float> e0_deq;
  ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 32, 64, 128, g_raw.data(),
                                              e0_deq, true)
                  .ok());
  ASSERT_TRUE(compute_sqnr_db(e0_gate_ref, e0_deq) >= 20.0);
}

ARCJET_TEST(v18_hybrid_w4_selective_safetensors_dtypes_and_mse_clip) {
  const auto dir = temp_dir("hybrid_w4_8layer_st");
  const auto out_dir = temp_dir("hybrid_w4_8layer_out");

  // 1. Profile parser & canonical name round-trip.
  const auto parsed = arcjet::pack::parse_pack_profile("v18-hybrid-w4");
  ASSERT_TRUE(parsed.ok());
  ASSERT_EQ(std::string(arcjet::pack::pack_profile_name(parsed.value())),
            std::string("v18-hybrid-w4"));

  // 2. Build an 8-layer Qwen4 safetensors fixture + 1 MTP layer (blk.8):
  //    - Boundary layers kept in W8_XE: L in {0, 1, 6, 7} + blk.8 MTP
  //      (L=0: DN, L=1: DN + PLE, L=6: DN, L=7: QSA, L=8: MTP QSA)
  //    - Middle layers L in {2, 3, 4, 5}:
  //      * L in {2, 4, 5} (DeltaNet): attn_qkv_gate + ssm_out + ffn_{gate,up,down}_shexp -> W4_XE(g32) MSE,
  //        while ssm_beta_alpha + hc_* stay W8_XE(g32) and ssm_{a,dt.bias,conv1d,norm} stay FP32.
  //      * L = 3 (QSA): attn_{q,k,v,output} + indexer.{q,k}_proj + hc_* stay W8_XE(g32),
  //        while ffn_{gate,up,down}_shexp -> W4_XE(g32) MSE.
  //    - All layers L in {0..8}: routed experts ffn_{gate,up,down}_exps -> W4_XE(g32) MSE,
  //      routers ffn_gate_inp -> FP16_XE.
  {
    std::ofstream cfg(dir / "config.json");
    cfg << R"({
      "text_config": {
        "num_hidden_layers": 8,
        "hidden_size": 64,
        "vocab_size": 64,
        "full_attention_interval": 4,
        "hc_count": 4,
        "hc_lowrank": 32,
        "ple_layer_ids": [2],
        "linear_num_key_heads": 2,
        "linear_key_head_dim": 16,
        "linear_num_value_heads": 4,
        "linear_value_head_dim": 16,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 32,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 32,
        "shared_expert_intermediate_size": 32,
        "mtp_num_hidden_layers": 1
      }
    })";
  }

  // Heavy-tailed deterministic matrix generator so MSE clipping beats unclipped RTN by >0.3 dB.
  auto make_spiked_bf16_vec = [](uint64_t rows, uint64_t cols, uint32_t seed) {
    std::vector<float> v(rows * cols);
    uint32_t rng = 0x9E3779B9u ^ (seed * 747796405u);
    auto next_u01 = [&]() -> float {
      rng = rng * 1664525u + 1013904223u;
      return static_cast<float>((rng >> 8) & 0xFFFFFFu) / static_cast<float>(1u << 24);
    };
    for (uint64_t r = 0; r < rows; ++r) {
      for (uint64_t c = 0; c < cols; ++c) {
        float g = -3.0f;
        for (int s = 0; s < 6; ++s) g += next_u01();
        float val = 0.04f * g;
        if ((c % 32) == 0) val += (r % 2 == 0) ? 0.22f : -0.22f;
        v[r * cols + c] = arcjet::pack::bf16_to_f32(f32_to_bf16_raw(val));
      }
    }
    return v;
  };

  const auto mid_sh_gate_ref = make_spiked_bf16_vec(32, 64, 42u);
  const auto mid_exp0_gate_ref = make_spiked_bf16_vec(32, 64, 99u);

  std::vector<StTensorWrite> ts;
  ts.push_back({"model.language_model.embed_tokens.weight", "BF16", {64, 64},
                bf16_to_bytes(make_spiked_bf16_vec(64, 64, 1u))});
  ts.push_back({"model.language_model.hyper_connection_mixer.hc_norm.weight", "BF16", {256},
                bf16_to_bytes(std::vector<float>(256, 0.0f))});
  ts.push_back({"model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", "BF16",
                {32, 256}, bf16_to_bytes(make_spiked_bf16_vec(32, 256, 2u))});
  ts.push_back({"model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", "BF16",
                {256, 32}, bf16_to_bytes(make_spiked_bf16_vec(256, 32, 3u))});
  ts.push_back({"lm_head.weight", "BF16", {64, 64},
                bf16_to_bytes(make_spiked_bf16_vec(64, 64, 4u))});

  auto add_layer_common = [&](const std::string& pfx, uint32_t lid, bool is_qsa) {
    for (const char* hcp : {"attn_hyper_connection.", "mlp_hyper_connection."}) {
      ts.push_back({pfx + hcp + "hc_norm.weight", "BF16", {256},
                    bf16_to_bytes(std::vector<float>(256, 0.1f))});
      ts.push_back({pfx + hcp + "input_mix_weight_down.weight", "BF16", {32, 256},
                    bf16_to_bytes(make_spiked_bf16_vec(32, 256, lid * 20u + 5u))});
      ts.push_back({pfx + hcp + "block_inject_weight.weight", "BF16", {4, 256},
                    bf16_to_bytes(make_spiked_bf16_vec(4, 256, lid * 20u + 6u))});
      ts.push_back({pfx + hcp + "input_mix_weight_up.weight", "BF16", {256, 32},
                    bf16_to_bytes(make_spiked_bf16_vec(256, 32, lid * 20u + 7u))});
    }
    if (is_qsa) {
      ts.push_back({pfx + "self_attn.q_proj.weight", "BF16", {128, 64},
                    bf16_to_bytes(make_spiked_bf16_vec(128, 64, lid * 20u + 8u))});
      ts.push_back({pfx + "self_attn.k_proj.weight", "BF16", {32, 64},
                    bf16_to_bytes(make_spiked_bf16_vec(32, 64, lid * 20u + 9u))});
      ts.push_back({pfx + "self_attn.v_proj.weight", "BF16", {32, 64},
                    bf16_to_bytes(make_spiked_bf16_vec(32, 64, lid * 20u + 10u))});
      ts.push_back({pfx + "self_attn.o_proj.weight", "BF16", {64, 64},
                    bf16_to_bytes(make_spiked_bf16_vec(64, 64, lid * 20u + 11u))});
      ts.push_back({pfx + "self_attn.q_norm.weight", "BF16", {32},
                    bf16_to_bytes(std::vector<float>(32, 0.0f))});
      ts.push_back({pfx + "self_attn.k_norm.weight", "BF16", {32},
                    bf16_to_bytes(std::vector<float>(32, 0.0f))});
      ts.push_back({pfx + "self_attn.indexer.q_proj.weight", "BF16", {128, 64},
                    bf16_to_bytes(make_spiked_bf16_vec(128, 64, lid * 20u + 12u))});
      ts.push_back({pfx + "self_attn.indexer.k_proj.weight", "BF16", {32, 64},
                    bf16_to_bytes(make_spiked_bf16_vec(32, 64, lid * 20u + 13u))});
      ts.push_back({pfx + "self_attn.indexer.q_norm.weight", "BF16", {32},
                    bf16_to_bytes(std::vector<float>(32, 0.0f))});
      ts.push_back({pfx + "self_attn.indexer.k_norm.weight", "BF16", {32},
                    bf16_to_bytes(std::vector<float>(32, 0.0f))});
    } else {
      // conv_ch = 2 * 2 * 16 + 4 * 16 = 128; v_dim = 64 -> qkv = [128, 64], z = [64, 64]
      ts.push_back({pfx + "linear_attn.in_proj_qkv.weight", "BF16", {128, 64},
                    bf16_to_bytes(make_spiked_bf16_vec(128, 64, lid * 20u + 8u))});
      ts.push_back({pfx + "linear_attn.in_proj_z.weight", "BF16", {64, 64},
                    bf16_to_bytes(make_spiked_bf16_vec(64, 64, lid * 20u + 9u))});
      ts.push_back({pfx + "linear_attn.in_proj_b.weight", "BF16", {4, 64},
                    bf16_to_bytes(make_spiked_bf16_vec(4, 64, lid * 20u + 10u))});
      ts.push_back({pfx + "linear_attn.in_proj_a.weight", "BF16", {4, 64},
                    bf16_to_bytes(make_spiked_bf16_vec(4, 64, lid * 20u + 11u))});
      ts.push_back({pfx + "linear_attn.A_log", "F32", {4}, floats_to_bytes({0.1f, 0.2f, 0.3f, 0.4f})});
      ts.push_back({pfx + "linear_attn.dt_bias", "F32", {4}, floats_to_bytes({0.0f, 0.0f, 0.0f, 0.0f})});
      ts.push_back({pfx + "linear_attn.conv1d.weight", "BF16", {128, 1, 4},
                    bf16_to_bytes(std::vector<float>(128 * 4, 0.125f))});
      ts.push_back({pfx + "linear_attn.norm.weight", "BF16", {16},
                    bf16_to_bytes(std::vector<float>(16, 1.0f))});
      ts.push_back({pfx + "linear_attn.out_proj.weight", "BF16", {64, 64},
                    bf16_to_bytes(make_spiked_bf16_vec(64, 64, lid * 20u + 12u))});
    }

    ts.push_back({pfx + "mlp.gate.weight", "BF16", {4, 64},
                  bf16_to_bytes(make_spiked_bf16_vec(4, 64, lid * 20u + 14u))});
    ts.push_back({pfx + "mlp.shared_expert_gate.weight", "BF16", {1, 64},
                  bf16_to_bytes(std::vector<float>(64, 0.25f))});
    const auto sh_g = (lid == 2u) ? mid_sh_gate_ref : make_spiked_bf16_vec(32, 64, lid * 20u + 15u);
    ts.push_back({pfx + "mlp.shared_expert.gate_proj.weight", "BF16", {32, 64}, bf16_to_bytes(sh_g)});
    ts.push_back({pfx + "mlp.shared_expert.up_proj.weight", "BF16", {32, 64},
                  bf16_to_bytes(make_spiked_bf16_vec(32, 64, lid * 20u + 16u))});
    ts.push_back({pfx + "mlp.shared_expert.down_proj.weight", "BF16", {64, 32},
                  bf16_to_bytes(make_spiked_bf16_vec(64, 32, lid * 20u + 17u))});

    for (uint32_t e = 0; e < 4; ++e) {
      const std::string ep = pfx + "mlp.experts." + std::to_string(e) + ".";
      const auto eg = (lid == 2u && e == 0u)
                          ? mid_exp0_gate_ref
                          : make_spiked_bf16_vec(32, 64, lid * 100u + e * 3u + 1u);
      ts.push_back({ep + "gate_proj.weight", "BF16", {32, 64}, bf16_to_bytes(eg)});
      ts.push_back({ep + "up_proj.weight", "BF16", {32, 64},
                    bf16_to_bytes(make_spiked_bf16_vec(32, 64, lid * 100u + e * 3u + 2u))});
      ts.push_back({ep + "down_proj.weight", "BF16", {64, 32},
                    bf16_to_bytes(make_spiked_bf16_vec(64, 32, lid * 100u + e * 3u + 3u))});
    }
  };

  for (uint32_t l = 0; l < 8; ++l) {
    const std::string pfx = "model.language_model.layers." + std::to_string(l) + ".";
    add_layer_common(pfx, l, (l % 4u) == 3u);
    if (l == 1u) {
      ts.push_back({pfx + "ple.key_proj.weight", "BF16", {256, 64},
                    bf16_to_bytes(make_spiked_bf16_vec(256, 64, 701u))});
      ts.push_back({pfx + "ple.value_proj.weight", "BF16", {64, 64},
                    bf16_to_bytes(make_spiked_bf16_vec(64, 64, 702u))});
      ts.push_back({pfx + "ple.norm_key.weight", "BF16", {256},
                    bf16_to_bytes(std::vector<float>(256, 0.0f))});
      ts.push_back({pfx + "ple.norm_query.weight", "BF16", {256},
                    bf16_to_bytes(std::vector<float>(256, 0.0f))});
      ts.push_back({pfx + "ple.norm_conv.weight", "BF16", {256},
                    bf16_to_bytes(std::vector<float>(256, 0.0f))});
      ts.push_back({pfx + "ple.conv1d.weight", "BF16", {256, 1, 4},
                    bf16_to_bytes(std::vector<float>(256 * 4, 0.125f))});
    }
  }

  // MTP layer (blk.8)
  ts.push_back({"mtp.pre_fc_norm_embedding.weight", "BF16", {64},
                bf16_to_bytes(std::vector<float>(64, 0.0f))});
  ts.push_back({"mtp.pre_fc_norm_hidden.weight", "BF16", {256},
                bf16_to_bytes(std::vector<float>(256, 0.0f))});
  ts.push_back({"mtp.fc_embedding.weight", "BF16", {64, 64},
                bf16_to_bytes(make_spiked_bf16_vec(64, 64, 801u))});
  ts.push_back({"mtp.fc_hidden.weight", "BF16", {64, 64},
                bf16_to_bytes(make_spiked_bf16_vec(64, 64, 802u))});
  add_layer_common("mtp.layers.0.", 8u, /*is_qsa=*/true);
  ts.push_back({"mtp.hyper_connection_mixer.hc_norm.weight", "BF16", {256},
                bf16_to_bytes(std::vector<float>(256, 0.0f))});
  ts.push_back({"mtp.hyper_connection_mixer.input_mix_weight_down.weight", "BF16", {32, 256},
                bf16_to_bytes(make_spiked_bf16_vec(32, 256, 803u))});
  ts.push_back({"mtp.hyper_connection_mixer.input_mix_weight_up.weight", "BF16", {256, 32},
                bf16_to_bytes(make_spiked_bf16_vec(256, 32, 804u))});

  write_safetensors_file(dir / "model.safetensors", ts);

  arcjet::pack::PackOptions opts;
  opts.input_path = dir.string();
  opts.output_dir = out_dir.string();
  opts.output_stem = "hybrid-w4-8l";
  opts.profile = parsed.value();
  opts.pack_engram = false;
  std::ostringstream log;
  auto rep = arcjet::pack::pack_checkpoint(opts, log);
  ASSERT_TRUE(rep.ok());

  arcjet::pack::ArcjetReader rd;
  ASSERT_TRUE(rd.open(rep.value().arcjet_path).ok());
  ASSERT_TRUE(rd.verify_payloads(true).ok());
  ASSERT_TRUE((rd.header().flags & arcjet::header_flags::kMixedPrec) != 0);
  ASSERT_TRUE((rd.header().flags & arcjet::header_flags::kLocalityOrdered) != 0);
  ASSERT_TRUE((rd.header().flags & arcjet::header_flags::kMoeExpertInterleaved) != 0);

  auto expect_dt = [&](const std::string& name, arcjet::ArcjetDType dt, uint16_t gs = 0) {
    const auto* td = rd.find_tensor(name);
    if (td == nullptr) {
      std::fprintf(stderr, "Missing tensor: %s\n", name.c_str());
    }
    ASSERT_TRUE(td != nullptr);
    if (td->dtype != static_cast<uint16_t>(dt)) {
      std::fprintf(stderr, "Dtype mismatch on %s: got %u expected %u\n", name.c_str(), td->dtype,
                   static_cast<unsigned>(dt));
    }
    ASSERT_EQ(td->dtype, static_cast<uint16_t>(dt));
    if (gs != 0) {
      ASSERT_EQ(td->quant_group_size, gs);
    }
  };

  // Globals & output HC
  expect_dt("token_embd.weight", arcjet::ArcjetDType::W8_XE, 32);
  expect_dt("output.weight", arcjet::ArcjetDType::W8_XE, 32);
  expect_dt("output_hc_norm.weight", arcjet::ArcjetDType::FP32);
  expect_dt("output_hc_down.weight", arcjet::ArcjetDType::W8_XE, 32);
  expect_dt("output_hc_up.weight", arcjet::ArcjetDType::W8_XE, 32);

  // Layer-1 PLE projections stay W8_XE(g32)
  expect_dt("blk.1.ple_key.weight", arcjet::ArcjetDType::W8_XE, 32);
  expect_dt("blk.1.ple_value.weight", arcjet::ArcjetDType::W8_XE, 32);
  expect_dt("blk.1.ple_conv1d.weight", arcjet::ArcjetDType::FP32);

  for (uint32_t l = 0; l <= 8; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    const bool is_mtp = (l == 8u);
    const bool is_qsa = is_mtp || ((l % 4u) == 3u);
    const bool is_mid = (!is_mtp && l >= 2u && (l + 2u) < 8u);  // {2, 3, 4, 5}

    // Routers = FP16_XE; HC = W8_XE(g32); Routed MoE experts = W4_XE(g32) across ALL layers
    expect_dt(p + "ffn_gate_inp.weight", arcjet::ArcjetDType::FP16_XE);
    expect_dt(p + "ffn_gate_inp_shexp.weight", arcjet::ArcjetDType::FP32);
    expect_dt(p + "hc_attn_norm.weight", arcjet::ArcjetDType::FP32);
    expect_dt(p + "hc_attn_down_inject.weight", arcjet::ArcjetDType::W8_XE, 32);
    expect_dt(p + "hc_attn_up.weight", arcjet::ArcjetDType::W8_XE, 32);
    expect_dt(p + "hc_ffn_norm.weight", arcjet::ArcjetDType::FP32);
    expect_dt(p + "hc_ffn_down_inject.weight", arcjet::ArcjetDType::W8_XE, 32);
    expect_dt(p + "hc_ffn_up.weight", arcjet::ArcjetDType::W8_XE, 32);
    expect_dt(p + "ffn_gate_exps.weight", arcjet::ArcjetDType::W4_XE, 32);
    expect_dt(p + "ffn_up_exps.weight", arcjet::ArcjetDType::W4_XE, 32);
    expect_dt(p + "ffn_down_exps.weight", arcjet::ArcjetDType::W4_XE, 32);

    // Shared expert: W4_XE(g32) on middle layers {2..5}, W8_XE(g32) on boundary {0,1,6,7} & blk.8
    const auto expected_sh_dt = is_mid ? arcjet::ArcjetDType::W4_XE : arcjet::ArcjetDType::W8_XE;
    expect_dt(p + "ffn_gate_shexp.weight", expected_sh_dt, 32);
    expect_dt(p + "ffn_up_shexp.weight", expected_sh_dt, 32);
    expect_dt(p + "ffn_down_shexp.weight", expected_sh_dt, 32);

    if (is_qsa) {
      // ALL QSA/attention projections stay W8_XE(g32) even on middle QSA layer 3!
      expect_dt(p + "attn_q.weight", arcjet::ArcjetDType::W8_XE, 32);
      expect_dt(p + "attn_k.weight", arcjet::ArcjetDType::W8_XE, 32);
      expect_dt(p + "attn_v.weight", arcjet::ArcjetDType::W8_XE, 32);
      expect_dt(p + "attn_output.weight", arcjet::ArcjetDType::W8_XE, 32);
      expect_dt(p + "indexer.q_proj.weight", arcjet::ArcjetDType::W8_XE, 32);
      expect_dt(p + "indexer.k_proj.weight", arcjet::ArcjetDType::W8_XE, 32);
    } else {
      // DeltaNet bulk projections (qkvz, out): W4_XE(g32) on middle layers {2,4,5}, W8_XE on {0,1,6}
      // DeltaNet recurrence decay/step projection (ssm_beta_alpha): W8_XE(g32) on ALL layers!
      expect_dt(p + "attn_qkv_gate.weight", expected_sh_dt, 32);
      expect_dt(p + "ssm_out.weight", expected_sh_dt, 32);
      expect_dt(p + "ssm_beta_alpha.weight", arcjet::ArcjetDType::W8_XE, 32);
      expect_dt(p + "ssm_conv1d.weight", arcjet::ArcjetDType::FP32);
      expect_dt(p + "ssm_a", arcjet::ArcjetDType::FP32);
      expect_dt(p + "ssm_dt.bias", arcjet::ArcjetDType::FP32);
      expect_dt(p + "ssm_norm.weight", arcjet::ArcjetDType::FP32);
    }
  }
  expect_dt("blk.8.nextn.eh_proj.weight", arcjet::ArcjetDType::W8_XE, 32);
  expect_dt("blk.8.nextn.hc_head_down.weight", arcjet::ArcjetDType::W8_XE, 32);
  expect_dt("blk.8.nextn.hc_head_up.weight", arcjet::ArcjetDType::W8_XE, 32);
  expect_dt("blk.8.nextn.hc_head_norm.weight", arcjet::ArcjetDType::FP32);

  // 3. Verify MSE-optimal clipping is active by default on BOTH mid-layer W4_XE dense and routed MoE!
  {
    const auto* sh_td = rd.find_tensor("blk.2.ffn_gate_shexp.weight");
    std::vector<uint8_t> sh_raw(static_cast<size_t>(sh_td->byte_size));
    ASSERT_TRUE(rd.read_tensor("blk.2.ffn_gate_shexp.weight", sh_raw.data(), sh_raw.size()).ok());
    std::vector<float> sh_got, sh_rtn;
    ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 32, 32, 64,
                                                sh_raw.data(), sh_got)
                    .ok());
    std::vector<uint8_t> rtn_buf;
    ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W4_XE, 32, 32, 64,
                                                 mid_sh_gate_ref.data(), rtn_buf)
                    .ok());
    ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 32, 32, 64,
                                                rtn_buf.data(), sh_rtn)
                    .ok());
    ASSERT_TRUE(compute_sqnr_db(mid_sh_gate_ref, sh_got) >
                compute_sqnr_db(mid_sh_gate_ref, sh_rtn) + 0.25);

    const auto* exp_td = rd.find_tensor("blk.2.ffn_gate_exps.weight");
    std::vector<uint8_t> exp_raw(static_cast<size_t>(exp_td->byte_size));
    ASSERT_TRUE(rd.read_tensor("blk.2.ffn_gate_exps.weight", exp_raw.data(), exp_raw.size()).ok());
    std::vector<float> exp0_got, exp0_rtn;
    ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 32, 32, 64,
                                                exp_raw.data(), exp0_got)
                    .ok());
    std::vector<uint8_t> exp_rtn_buf;
    ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W4_XE, 32, 32, 64,
                                                 mid_exp0_gate_ref.data(), exp_rtn_buf)
                    .ok());
    ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 32, 32, 64,
                                                exp_rtn_buf.data(), exp0_rtn)
                    .ok());
    ASSERT_TRUE(compute_sqnr_db(mid_exp0_gate_ref, exp0_got) >
                compute_sqnr_db(mid_exp0_gate_ref, exp0_rtn) + 0.25);
  }

  // 4. --no-fp16-router override falls back router to FP32 while keeping hybrid W4/W8 layout.
  {
    arcjet::pack::PackOptions no_fp16 = opts;
    no_fp16.output_stem = "hybrid-w4-fp32r";
    no_fp16.fp16_router = false;
    no_fp16.fp16_router_explicit = true;
    std::ostringstream log2;
    auto rep2 = arcjet::pack::pack_checkpoint(no_fp16, log2);
    ASSERT_TRUE(rep2.ok());
    arcjet::pack::ArcjetReader rd2;
    ASSERT_TRUE(rd2.open(rep2.value().arcjet_path).ok());
    ASSERT_EQ(rd2.find_tensor("blk.0.ffn_gate_inp.weight")->dtype,
              static_cast<uint16_t>(arcjet::ArcjetDType::FP32));
    ASSERT_EQ(rd2.find_tensor("blk.2.attn_qkv_gate.weight")->dtype,
              static_cast<uint16_t>(arcjet::ArcjetDType::W4_XE));
    ASSERT_EQ(rd2.find_tensor("blk.0.attn_qkv_gate.weight")->dtype,
              static_cast<uint16_t>(arcjet::ArcjetDType::W8_XE));
  }
}

ARCJET_TEST(v18_hybrid_w4_40layer_cli_active_bytes_and_gguf_backward_compat) {
  // 1. Verify backward compatibility of every existing profile string & canonical name.
  struct ProfileExpect {
    const char* cli_name;
    arcjet::pack::PackProfile expected_enum;
    const char* canonical;
  };
  const ProfileExpect kProfiles[] = {
      {"preserve-gguf", arcjet::pack::PackProfile::PRESERVE_GGUF, "preserve-gguf"},
      {"native-w4", arcjet::pack::PackProfile::NATIVE_W4, "native-w4"},
      {"w4-xe", arcjet::pack::PackProfile::NATIVE_W4, "native-w4"},
      {"native-w8", arcjet::pack::PackProfile::NATIVE_W8, "native-w8"},
      {"w8-xe", arcjet::pack::PackProfile::NATIVE_W8, "native-w8"},
      {"mixed-w8-w4", arcjet::pack::PackProfile::MIXED_W8_W4, "mixed-w8-w4"},
      {"mixed-w8-q6", arcjet::pack::PackProfile::MIXED_W8_Q6, "mixed-w8-q6"},
      {"native-iq4-xs", arcjet::pack::PackProfile::NATIVE_IQ4_XS, "native-iq4-xs"},
      {"iq4-xs", arcjet::pack::PackProfile::NATIVE_IQ4_XS, "native-iq4-xs"},
      {"iq4-nl-xe", arcjet::pack::PackProfile::NATIVE_IQ4_XS, "native-iq4-xs"},
      {"mixed-w8-iq4-xs", arcjet::pack::PackProfile::MIXED_W8_IQ4_XS, "mixed-w8-iq4-xs"},
      {"v18-w4-xe", arcjet::pack::PackProfile::V18_W4_XE, "v18-w4-xe"},
      {"v18-iq4-xs", arcjet::pack::PackProfile::V18_IQ4_XS, "v18-iq4-xs"},
      {"v18-hybrid-w4", arcjet::pack::PackProfile::V18_HYBRID_W4, "v18-hybrid-w4"},
  };
  for (const auto& pe : kProfiles) {
    const auto r = arcjet::pack::parse_pack_profile(pe.cli_name);
    ASSERT_TRUE(r.ok());
    ASSERT_EQ(static_cast<int>(r.value()), static_cast<int>(pe.expected_enum));
    ASSERT_EQ(std::string(arcjet::pack::pack_profile_name(r.value())), std::string(pe.canonical));
  }
  ASSERT_TRUE(!arcjet::pack::parse_pack_profile("no-such-profile").ok());

  // 2. Exact full-scale Qwen4-35B-A3B byte-budget verification from xe_packed_matrix_bytes
  //    against independent ground-truth byte literals (matching live NAS container sizes:
  //    UD-IQ4_XS = 20.833 GB, mixed-w8-w4 = 21.659 GB, v18-w4-xe = 20.918 GB,
  //    v18-hybrid-w4 = 21.150 GB) and >= 20% active trunk dense DRAM reduction vs mixed-w8-w4!
  {
    using arcjet::ArcjetDType;
    using arcjet::pack::xe_packed_matrix_bytes;
    auto calc_qwen4_35b_budget = [&](arcjet::pack::PackProfile prof, uint64_t& out_active_dense,
                                     uint64_t& out_active_non_hc_dense, uint64_t& out_active_moe,
                                     uint64_t& out_total_weights) {
      out_active_dense = 0;
      out_active_non_hc_dense = 0;
      out_active_moe = 0;
      out_total_weights = 0;

      const uint64_t emb_b = xe_packed_matrix_bytes(ArcjetDType::W8_XE, 248320, 2048, 32);
      const uint64_t lm_b = xe_packed_matrix_bytes(ArcjetDType::W8_XE, 248320, 2048, 32);
      out_total_weights += emb_b + lm_b;
      out_active_dense += emb_b / 248320ULL;  // 1 token embedding row per decode step

      const uint64_t out_hc_b = 8192ULL * 4ULL +
                                xe_packed_matrix_bytes(ArcjetDType::W8_XE, 256, 8192, 32) +
                                xe_packed_matrix_bytes(ArcjetDType::W8_XE, 8192, 256, 32);
      out_total_weights += out_hc_b;
      out_active_dense += out_hc_b;

      for (uint32_t l = 0; l < 40; ++l) {
        const bool is_qsa = ((l % 4u) == 3u);
        const bool is_mid = (l >= 2u && l <= 37u);
        const uint64_t hc_b =
            2ULL * (8192ULL * 4ULL +
                    xe_packed_matrix_bytes(ArcjetDType::W8_XE, 260, 8192, 32) +
                    xe_packed_matrix_bytes(ArcjetDType::W8_XE, 8192, 256, 32));
        out_total_weights += hc_b;
        out_active_dense += hc_b;

        if (l == 1u) {
          const ArcjetDType ple_dt =
              (prof == arcjet::pack::PackProfile::V18_W4_XE) ? ArcjetDType::W4_XE
                                                             : ArcjetDType::W8_XE;
          const uint64_t ple_b = (8192ULL * 4ULL + 8192ULL * 3ULL) * 4ULL +
                                 xe_packed_matrix_bytes(ple_dt, 8192, 2048, 32) +
                                 xe_packed_matrix_bytes(ple_dt, 2048, 2048, 32);
          out_total_weights += ple_b;
          out_active_dense += ple_b;
          out_active_non_hc_dense += ple_b;
        }

        if (!is_qsa) {
          ArcjetDType bulk_dn_dt = ArcjetDType::W8_XE;
          ArcjetDType ba_dt = ArcjetDType::W8_XE;
          if (prof == arcjet::pack::PackProfile::V18_W4_XE) {
            bulk_dn_dt = ArcjetDType::W4_XE;
            ba_dt = ArcjetDType::W4_XE;
          } else if (prof == arcjet::pack::PackProfile::V18_HYBRID_W4 && is_mid) {
            bulk_dn_dt = ArcjetDType::W4_XE;
          }
          const uint64_t dn_b = (32ULL + 32ULL + 128ULL + 8192ULL * 4ULL) * 4ULL +
                                xe_packed_matrix_bytes(bulk_dn_dt, 12288, 2048, 32) +
                                xe_packed_matrix_bytes(ba_dt, 64, 2048, 32) +
                                xe_packed_matrix_bytes(bulk_dn_dt, 2048, 4096, 32);
          out_total_weights += dn_b;
          out_active_dense += dn_b;
          out_active_non_hc_dense += dn_b;
        } else {
          const ArcjetDType qsa_dt =
              (prof == arcjet::pack::PackProfile::V18_W4_XE) ? ArcjetDType::W4_XE
                                                             : ArcjetDType::W8_XE;
          const uint64_t qsa_b = (256ULL * 2ULL + 128ULL * 2ULL) * 4ULL +
                                 xe_packed_matrix_bytes(qsa_dt, 8192, 2048, 32) +
                                 xe_packed_matrix_bytes(qsa_dt, 512, 2048, 32) +
                                 xe_packed_matrix_bytes(qsa_dt, 512, 2048, 32) +
                                 xe_packed_matrix_bytes(qsa_dt, 2048, 4096, 32) +
                                 xe_packed_matrix_bytes(qsa_dt, 512, 2048, 32) +
                                 xe_packed_matrix_bytes(qsa_dt, 128, 2048, 32);
          out_total_weights += qsa_b;
          out_active_dense += qsa_b;
          out_active_non_hc_dense += qsa_b;
        }

        const uint64_t rtr_b = xe_packed_matrix_bytes(ArcjetDType::FP16_XE, 256, 2048);
        ArcjetDType sh_dt = ArcjetDType::W8_XE;
        if (prof == arcjet::pack::PackProfile::V18_W4_XE ||
            (prof == arcjet::pack::PackProfile::V18_HYBRID_W4 && is_mid)) {
          sh_dt = ArcjetDType::W4_XE;
        }
        const uint64_t sh_b = 2048ULL * 4ULL +
                              2ULL * xe_packed_matrix_bytes(sh_dt, 512, 2048, 32) +
                              xe_packed_matrix_bytes(sh_dt, 2048, 512, 32);
        out_total_weights += rtr_b + sh_b;
        out_active_dense += rtr_b + sh_b;
        out_active_non_hc_dense += rtr_b + sh_b;

        const uint64_t exp_1 = 2ULL * xe_packed_matrix_bytes(ArcjetDType::W4_XE, 512, 2048, 32) +
                               xe_packed_matrix_bytes(ArcjetDType::W4_XE, 2048, 512, 32);
        out_total_weights += 256ULL * exp_1;
        out_active_moe += 8ULL * exp_1;
      }

      // blk.40 MTP layer
      const ArcjetDType b40_dt =
          (prof == arcjet::pack::PackProfile::V18_W4_XE) ? ArcjetDType::W4_XE : ArcjetDType::W8_XE;
      const uint64_t b40_f32 =
          (2048ULL + 8192ULL + 8192ULL * 3ULL + 256ULL * 2ULL + 128ULL * 2ULL + 2048ULL) * 4ULL;
      const uint64_t b40_hc =
          2ULL * (xe_packed_matrix_bytes(ArcjetDType::W8_XE, 260, 8192, 32) +
                  xe_packed_matrix_bytes(ArcjetDType::W8_XE, 8192, 256, 32)) +
          xe_packed_matrix_bytes(ArcjetDType::W8_XE, 256, 8192, 32) +
          xe_packed_matrix_bytes(ArcjetDType::W8_XE, 8192, 256, 32);
      const uint64_t b40_dense =
          xe_packed_matrix_bytes(ArcjetDType::FP16_XE, 256, 2048) +
          xe_packed_matrix_bytes(b40_dt, 2048, 4096, 32) +
          xe_packed_matrix_bytes(b40_dt, 8192, 2048, 32) +
          2ULL * xe_packed_matrix_bytes(b40_dt, 512, 2048, 32) +
          xe_packed_matrix_bytes(b40_dt, 2048, 4096, 32) +
          xe_packed_matrix_bytes(b40_dt, 512, 2048, 32) +
          xe_packed_matrix_bytes(b40_dt, 128, 2048, 32) +
          2ULL * xe_packed_matrix_bytes(b40_dt, 512, 2048, 32) +
          xe_packed_matrix_bytes(b40_dt, 2048, 512, 32);
      const uint64_t b40_moe =
          256ULL * (2ULL * xe_packed_matrix_bytes(ArcjetDType::W4_XE, 512, 2048, 32) +
                    xe_packed_matrix_bytes(ArcjetDType::W4_XE, 2048, 512, 32));
      out_total_weights += b40_f32 + b40_hc + b40_dense + b40_moe;
    };

    uint64_t mix_dense = 0, mix_non_hc = 0, mix_moe = 0, mix_tot = 0;
    uint64_t hyb_dense = 0, hyb_non_hc = 0, hyb_moe = 0, hyb_tot = 0;
    calc_qwen4_35b_budget(arcjet::pack::PackProfile::MIXED_W8_W4, mix_dense, mix_non_hc, mix_moe,
                          mix_tot);
    calc_qwen4_35b_budget(arcjet::pack::PackProfile::V18_HYBRID_W4, hyb_dense, hyb_non_hc, hyb_moe,
                          hyb_tot);

    // Exact worked literals for Qwen4-35B-A3B:
    ASSERT_EQ(mix_dense, 1948981888ULL);
    ASSERT_EQ(hyb_dense, 1439373952ULL);
    ASSERT_EQ(mix_dense - hyb_dense, 509607936ULL);  // -509.61 MB active dense DRAM per token!
    ASSERT_EQ(mix_moe, 566231040ULL);
    ASSERT_EQ(hyb_moe, 566231040ULL);
    ASSERT_EQ(mix_tot, 21659368960ULL);  // 21.66 GB on NAS
    ASSERT_EQ(hyb_tot, 21149761024ULL);  // 21.15 GB

    const double dense_reduction =
        static_cast<double>(mix_dense - hyb_dense) / static_cast<double>(mix_dense);
    const double non_hc_reduction =
        static_cast<double>(mix_non_hc - hyb_non_hc) / static_cast<double>(mix_non_hc);
    ASSERT_TRUE(dense_reduction >= 0.25);   // 26.15% >= 20% gate
    ASSERT_TRUE(non_hc_reduction >= 0.32);  // 32.26% on non-HC active dense
  }

  // 3. End-to-end 40-layer CLI pack (`--profile v18-hybrid-w4` vs `--profile mixed-w8-w4`):
  //    Verify exact boundary layers {0, 1, 38, 39} + blk.40 vs middle layers {2..37} AND
  //    measured container active-dense-bytes-per-token reduction >= 20%!
  const auto st_dir = temp_dir("hybrid_w4_40layer_cli_st");
  const auto out_dir = temp_dir("hybrid_w4_40layer_cli_out");
  {
    std::ofstream cfg(st_dir / "config.json");
    cfg << R"({
      "text_config": {
        "num_hidden_layers": 40,
        "hidden_size": 256,
        "vocab_size": 64,
        "full_attention_interval": 4,
        "hc_count": 4,
        "hc_lowrank": 32,
        "ple_layer_ids": [2],
        "linear_num_key_heads": 2,
        "linear_key_head_dim": 128,
        "linear_num_value_heads": 4,
        "linear_value_head_dim": 128,
        "num_attention_heads": 8,
        "num_key_value_heads": 1,
        "head_dim": 64,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 64,
        "shared_expert_intermediate_size": 64,
        "mtp_num_hidden_layers": 1
      }
    })";

    std::vector<StTensorWrite> ts;
    const auto z_bf16 = [](size_t n, float val = 0.125f) {
      return bf16_to_bytes(std::vector<float>(n, val));
    };
    ts.push_back(
        {"model.language_model.embed_tokens.weight", "BF16", {64, 256}, z_bf16(64 * 256)});
    ts.push_back({"model.language_model.hyper_connection_mixer.hc_norm.weight", "BF16", {1024},
                  z_bf16(1024, 0.0f)});
    ts.push_back({"model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
                  "BF16", {32, 1024}, z_bf16(32 * 1024)});
    ts.push_back({"model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", "BF16",
                  {1024, 32}, z_bf16(1024 * 32)});
    ts.push_back({"lm_head.weight", "BF16", {64, 256}, z_bf16(64 * 256)});

    auto emit_layer = [&](const std::string& pfx, bool is_qsa) {
      for (const char* hcp : {"attn_hyper_connection.", "mlp_hyper_connection."}) {
        ts.push_back({pfx + hcp + "hc_norm.weight", "BF16", {1024}, z_bf16(1024, 0.0f)});
        ts.push_back(
            {pfx + hcp + "input_mix_weight_down.weight", "BF16", {32, 1024}, z_bf16(32 * 1024)});
        ts.push_back(
            {pfx + hcp + "block_inject_weight.weight", "BF16", {4, 1024}, z_bf16(4 * 1024)});
        ts.push_back(
            {pfx + hcp + "input_mix_weight_up.weight", "BF16", {1024, 32}, z_bf16(1024 * 32)});
      }
      if (is_qsa) {
        ts.push_back({pfx + "self_attn.q_proj.weight", "BF16", {1024, 256}, z_bf16(1024 * 256)});
        ts.push_back({pfx + "self_attn.k_proj.weight", "BF16", {64, 256}, z_bf16(64 * 256)});
        ts.push_back({pfx + "self_attn.v_proj.weight", "BF16", {64, 256}, z_bf16(64 * 256)});
        ts.push_back({pfx + "self_attn.o_proj.weight", "BF16", {256, 512}, z_bf16(256 * 512)});
        ts.push_back({pfx + "self_attn.q_norm.weight", "BF16", {64}, z_bf16(64, 0.0f)});
        ts.push_back({pfx + "self_attn.k_norm.weight", "BF16", {64}, z_bf16(64, 0.0f)});
        ts.push_back(
            {pfx + "self_attn.indexer.q_proj.weight", "BF16", {64, 256}, z_bf16(64 * 256)});
        ts.push_back(
            {pfx + "self_attn.indexer.k_proj.weight", "BF16", {16, 256}, z_bf16(16 * 256)});
        ts.push_back({pfx + "self_attn.indexer.q_norm.weight", "BF16", {16}, z_bf16(16, 0.0f)});
        ts.push_back({pfx + "self_attn.indexer.k_norm.weight", "BF16", {16}, z_bf16(16, 0.0f)});
      } else {
        // 1/8-scale Qwen4 DeltaNet: conv_ch = 2*2*128 + 4*128 = 1024, v_dim = 512 -> qkvz = [1536, 256]
        ts.push_back({pfx + "linear_attn.in_proj_qkvz.weight", "BF16", {1536, 256},
                      z_bf16(1536 * 256)});
        ts.push_back({pfx + "linear_attn.in_proj_ba.weight", "BF16", {8, 256}, z_bf16(8 * 256)});
        ts.push_back(
            {pfx + "linear_attn.A_log", "F32", {4}, floats_to_bytes({0.1f, 0.1f, 0.1f, 0.1f})});
        ts.push_back(
            {pfx + "linear_attn.dt_bias", "F32", {4}, floats_to_bytes({0.0f, 0.0f, 0.0f, 0.0f})});
        ts.push_back({pfx + "linear_attn.conv1d.weight", "BF16", {1024, 1, 4}, z_bf16(1024 * 4)});
        ts.push_back({pfx + "linear_attn.norm.weight", "BF16", {128}, z_bf16(128, 1.0f)});
        ts.push_back({pfx + "linear_attn.out_proj.weight", "BF16", {256, 512}, z_bf16(256 * 512)});
      }
      ts.push_back({pfx + "mlp.gate.weight", "BF16", {4, 256}, z_bf16(4 * 256)});
      ts.push_back({pfx + "mlp.shared_expert_gate.weight", "BF16", {1, 256}, z_bf16(256)});
      ts.push_back(
          {pfx + "mlp.shared_expert.gate_proj.weight", "BF16", {64, 256}, z_bf16(64 * 256)});
      ts.push_back(
          {pfx + "mlp.shared_expert.up_proj.weight", "BF16", {64, 256}, z_bf16(64 * 256)});
      ts.push_back(
          {pfx + "mlp.shared_expert.down_proj.weight", "BF16", {256, 64}, z_bf16(256 * 64)});
      ts.push_back(
          {pfx + "mlp.experts.gate_up_proj.weight", "BF16", {4, 128, 256}, z_bf16(4 * 128 * 256)});
      ts.push_back(
          {pfx + "mlp.experts.down_proj.weight", "BF16", {4, 256, 64}, z_bf16(4 * 256 * 64)});
    };

    for (uint32_t l = 0; l < 40; ++l) {
      const std::string pfx = "model.language_model.layers." + std::to_string(l) + ".";
      emit_layer(pfx, (l % 4u) == 3u);
      if (l == 1u) {
        ts.push_back({pfx + "ple.key_proj.weight", "BF16", {1024, 256}, z_bf16(1024 * 256)});
        ts.push_back({pfx + "ple.value_proj.weight", "BF16", {256, 256}, z_bf16(256 * 256)});
        ts.push_back({pfx + "ple.norm_key.weight", "BF16", {1024}, z_bf16(1024, 0.0f)});
        ts.push_back({pfx + "ple.norm_query.weight", "BF16", {1024}, z_bf16(1024, 0.0f)});
        ts.push_back({pfx + "ple.norm_conv.weight", "BF16", {1024}, z_bf16(1024, 0.0f)});
        ts.push_back({pfx + "ple.conv1d.weight", "BF16", {1024, 1, 4}, z_bf16(1024 * 4)});
      }
    }
    ts.push_back({"mtp.pre_fc_norm_embedding.weight", "BF16", {256}, z_bf16(256, 0.0f)});
    ts.push_back({"mtp.pre_fc_norm_hidden.weight", "BF16", {1024}, z_bf16(1024, 0.0f)});
    ts.push_back({"mtp.fc_embedding.weight", "BF16", {256, 256}, z_bf16(256 * 256)});
    ts.push_back({"mtp.fc_hidden.weight", "BF16", {256, 256}, z_bf16(256 * 256)});
    emit_layer("mtp.layers.0.", /*is_qsa=*/true);
    ts.push_back({"mtp.hyper_connection_mixer.hc_norm.weight", "BF16", {1024}, z_bf16(1024, 0.0f)});
    ts.push_back({"mtp.hyper_connection_mixer.input_mix_weight_down.weight", "BF16", {32, 1024},
                  z_bf16(32 * 1024)});
    ts.push_back({"mtp.hyper_connection_mixer.input_mix_weight_up.weight", "BF16", {1024, 32},
                  z_bf16(1024 * 32)});
    write_safetensors_file(st_dir / "model.safetensors", ts);
  }

  const std::string cmd_hyb =
      std::string("\"") + ARCJET_PACK_BIN + "\" pack \"" + st_dir.string() + "\" -o \"" +
      out_dir.string() +
      "\" --stem cli-40l-hybrid --profile v18-hybrid-w4 --group-size 32 --w8-group-size 32 "
      "--mse-clip --fp16-router --no-engram";
  const std::string cmd_mix =
      std::string("\"") + ARCJET_PACK_BIN + "\" pack \"" + st_dir.string() + "\" -o \"" +
      out_dir.string() +
      "\" --stem cli-40l-mixed --profile mixed-w8-w4 --group-size 32 --w8-group-size 32 "
      "--mse-clip --fp16-router --no-engram";
  ASSERT_EQ(std::system(cmd_hyb.c_str()), 0);
  ASSERT_EQ(std::system(cmd_mix.c_str()), 0);

  arcjet::pack::ArcjetReader rd_hyb, rd_mix;
  ASSERT_TRUE(rd_hyb.open((out_dir / "cli-40l-hybrid.arcjet").string()).ok());
  ASSERT_TRUE(rd_mix.open((out_dir / "cli-40l-mixed.arcjet").string()).ok());
  ASSERT_TRUE(rd_hyb.verify_payloads(true).ok());
  ASSERT_TRUE(rd_mix.verify_payloads(true).ok());

  for (uint32_t l = 0; l <= 40; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    const bool is_mtp = (l == 40u);
    const bool is_qsa = is_mtp || ((l % 4u) == 3u);
    const bool is_mid = (!is_mtp && l >= 2u && l <= 37u);
    const uint16_t exp_bulk = static_cast<uint16_t>(
        is_mid ? arcjet::ArcjetDType::W4_XE : arcjet::ArcjetDType::W8_XE);
    const uint16_t w8 = static_cast<uint16_t>(arcjet::ArcjetDType::W8_XE);
    const uint16_t w4 = static_cast<uint16_t>(arcjet::ArcjetDType::W4_XE);
    const uint16_t fp16 = static_cast<uint16_t>(arcjet::ArcjetDType::FP16_XE);

    ASSERT_EQ(rd_hyb.find_tensor(p + "ffn_gate_inp.weight")->dtype, fp16);
    ASSERT_EQ(rd_hyb.find_tensor(p + "hc_attn_down_inject.weight")->dtype, w8);
    ASSERT_EQ(rd_hyb.find_tensor(p + "hc_ffn_up.weight")->dtype, w8);
    ASSERT_EQ(rd_hyb.find_tensor(p + "ffn_gate_exps.weight")->dtype, w4);
    ASSERT_EQ(rd_hyb.find_tensor(p + "ffn_up_exps.weight")->dtype, w4);
    ASSERT_EQ(rd_hyb.find_tensor(p + "ffn_down_exps.weight")->dtype, w4);
    ASSERT_EQ(rd_hyb.find_tensor(p + "ffn_gate_shexp.weight")->dtype, exp_bulk);
    ASSERT_EQ(rd_hyb.find_tensor(p + "ffn_up_shexp.weight")->dtype, exp_bulk);
    ASSERT_EQ(rd_hyb.find_tensor(p + "ffn_down_shexp.weight")->dtype, exp_bulk);
    if (is_qsa) {
      ASSERT_EQ(rd_hyb.find_tensor(p + "attn_q.weight")->dtype, w8);
      ASSERT_EQ(rd_hyb.find_tensor(p + "attn_output.weight")->dtype, w8);
      ASSERT_EQ(rd_hyb.find_tensor(p + "indexer.q_proj.weight")->dtype, w8);
    } else {
      ASSERT_EQ(rd_hyb.find_tensor(p + "attn_qkv_gate.weight")->dtype, exp_bulk);
      ASSERT_EQ(rd_hyb.find_tensor(p + "ssm_out.weight")->dtype, exp_bulk);
      ASSERT_EQ(rd_hyb.find_tensor(p + "ssm_beta_alpha.weight")->dtype, w8);
    }
  }
  ASSERT_EQ(rd_hyb.find_tensor("blk.40.nextn.eh_proj.weight")->dtype,
            static_cast<uint16_t>(arcjet::ArcjetDType::W8_XE));

  auto sum_active_trunk_dense = [](const arcjet::pack::ArcjetReader& r, bool only_2d) -> uint64_t {
    uint64_t sum = 0;
    for (const auto& td : r.tensors()) {
      const std::string nm(td.name, ::strnlen(td.name, sizeof(td.name)));
      if (nm == "output.weight") continue;
      if (nm == "token_embd.weight") {
        sum += td.byte_size / std::max<uint64_t>(td.shape[0], 1ULL);
        continue;
      }
      if (nm.find("_exps.weight") != std::string::npos) continue;
      if (nm.rfind("blk.40.", 0) == 0) continue;
      if (only_2d && (td.ndim != 2 || td.dtype == static_cast<uint16_t>(arcjet::ArcjetDType::FP32))) {
        continue;
      }
      sum += td.byte_size;
    }
    return sum;
  };
  const uint64_t mix_40l_dense = sum_active_trunk_dense(rd_mix, /*only_2d=*/false);
  const uint64_t hyb_40l_dense = sum_active_trunk_dense(rd_hyb, /*only_2d=*/false);
  const uint64_t mix_40l_2d = sum_active_trunk_dense(rd_mix, /*only_2d=*/true);
  const uint64_t hyb_40l_2d = sum_active_trunk_dense(rd_hyb, /*only_2d=*/true);
  ASSERT_TRUE(hyb_40l_dense < mix_40l_dense);
  const double red_40l =
      static_cast<double>(mix_40l_dense - hyb_40l_dense) / static_cast<double>(mix_40l_dense);
  const double red_40l_2d =
      static_cast<double>(mix_40l_2d - hyb_40l_2d) / static_cast<double>(mix_40l_2d);
  ASSERT_TRUE(red_40l >= 0.20);
  ASSERT_TRUE(red_40l_2d >= 0.25);

  // 4. GGUF input with `--profile v18-hybrid-w4` matches identical boundary/mid/QSA/router rules.
  {
    const auto gguf_path = st_dir / "mini8_hybrid.gguf";
    const auto q8_64x64 = make_q8_0_blocks(64, 64);
    std::vector<float> rtr_f32(4 * 64, 0.1f);
    std::vector<uint8_t> out;
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    write_u32_le(out, 3);
    write_u64_le(out, 7);  // n_tensors
    write_u64_le(out, 2);  // n_kv
    write_kv_str(out, "general.architecture", "qwen4exp");
    write_kv_u32(out, "qwen4exp.block_count", 8);

    auto align32 = [](uint64_t v) { return (v + 31ULL) & ~31ULL; };
    uint64_t cur = 0;
    auto alloc_off = [&](uint64_t sz) {
      const uint64_t o = cur;
      cur = align32(cur + sz);
      return o;
    };
    const uint64_t o0 = alloc_off(q8_64x64.size());
    const uint64_t o1 = alloc_off(q8_64x64.size());
    const uint64_t o2 = alloc_off(q8_64x64.size());
    const uint64_t o3 = alloc_off(q8_64x64.size());
    const uint64_t o4 = alloc_off(q8_64x64.size());
    const uint64_t o5 = alloc_off(q8_64x64.size());
    const uint64_t o6 = alloc_off(rtr_f32.size() * 4);

    auto add_2d = [&](const std::string& nm, uint64_t cols, uint64_t rows, uint32_t tp,
                      uint64_t off) {
      write_gguf_str(out, nm);
      write_u32_le(out, 2);
      write_u64_le(out, cols);
      write_u64_le(out, rows);
      write_u32_le(out, tp);
      write_u64_le(out, off);
    };
    add_2d("blk.0.attn_qkv_gate.weight", 64, 64, 8, o0);   // boundary L=0 -> W8_XE
    add_2d("blk.2.attn_qkv_gate.weight", 64, 64, 8, o1);   // mid L=2 DN -> W4_XE
    add_2d("blk.2.ssm_beta_alpha.weight", 64, 64, 8, o2);  // mid L=2 ba -> W8_XE
    add_2d("blk.3.attn_q.weight", 64, 64, 8, o3);          // mid L=3 QSA -> W8_XE
    add_2d("blk.3.ffn_down_shexp.weight", 64, 64, 8, o4);  // mid L=3 shexp -> W4_XE
    add_2d("blk.6.ssm_out.weight", 64, 64, 8, o5);         // boundary L=6 (8-2) -> W8_XE
    add_2d("blk.2.ffn_gate_inp.weight", 64, 4, 0, o6);     // router -> FP16_XE

    while ((out.size() % 32) != 0) out.push_back(0);
    const size_t base = out.size();
    out.resize(base + static_cast<size_t>(cur), 0);
    for (uint64_t off : {o0, o1, o2, o3, o4, o5}) {
      std::memcpy(out.data() + base + off, q8_64x64.data(), q8_64x64.size());
    }
    std::memcpy(out.data() + base + o6, rtr_f32.data(), rtr_f32.size() * 4);
    std::ofstream gfs(gguf_path, std::ios::binary);
    gfs.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
    gfs.close();

    arcjet::pack::PackOptions gopts;
    gopts.input_path = gguf_path.string();
    gopts.output_dir = out_dir.string();
    gopts.output_stem = "gguf-hybrid-w4";
    gopts.profile = arcjet::pack::PackProfile::V18_HYBRID_W4;
    gopts.pack_engram = false;
    std::ostringstream glog;
    auto grep = arcjet::pack::pack_checkpoint(gopts, glog);
    ASSERT_TRUE(grep.ok());

    arcjet::pack::ArcjetReader grd;
    ASSERT_TRUE(grd.open(grep.value().arcjet_path).ok());
    ASSERT_TRUE(grd.verify_payloads(true).ok());
    ASSERT_EQ(grd.find_tensor("blk.0.attn_qkv_gate.weight")->dtype,
              static_cast<uint16_t>(arcjet::ArcjetDType::W8_XE));
    ASSERT_EQ(grd.find_tensor("blk.2.attn_qkv_gate.weight")->dtype,
              static_cast<uint16_t>(arcjet::ArcjetDType::W4_XE));
    ASSERT_EQ(grd.find_tensor("blk.2.ssm_beta_alpha.weight")->dtype,
              static_cast<uint16_t>(arcjet::ArcjetDType::W8_XE));
    ASSERT_EQ(grd.find_tensor("blk.3.attn_q.weight")->dtype,
              static_cast<uint16_t>(arcjet::ArcjetDType::W8_XE));
    ASSERT_EQ(grd.find_tensor("blk.3.ffn_down_shexp.weight")->dtype,
              static_cast<uint16_t>(arcjet::ArcjetDType::W4_XE));
    ASSERT_EQ(grd.find_tensor("blk.6.ssm_out.weight")->dtype,
              static_cast<uint16_t>(arcjet::ArcjetDType::W8_XE));
    ASSERT_EQ(grd.find_tensor("blk.2.ffn_gate_inp.weight")->dtype,
              static_cast<uint16_t>(arcjet::ArcjetDType::FP16_XE));
  }
}

ARCJET_TEST(v18_mixed_w8_w4_asym_pareto_sqnr_40layer_budget_and_cli) {
  // 1. Profile parse & canonical round-trip for v18-mixed-w8-w4-asym.
  {
    const auto r = arcjet::pack::parse_pack_profile("v18-mixed-w8-w4-asym");
    ASSERT_TRUE(r.ok());
    ASSERT_EQ(static_cast<int>(r.value()),
              static_cast<int>(arcjet::pack::PackProfile::V18_MIXED_W8_W4_ASYM));
    ASSERT_EQ(std::string(arcjet::pack::pack_profile_name(r.value())),
              std::string("v18-mixed-w8-w4-asym"));
  }

  // 2. Upgraded 2D (d, zp) Lloyd-Max + FP16-ULP MSE W4_XE(g32) SQNR verification:
  //    - Gaussian N(0, 0.02^2): asym MSE >= 23.05 dB (exceeds legacy 26-step 22.97 dB ceiling,
  //      beats sym MSE by >= +1.80 dB and IQ4_XS_XE by >= +0.45 dB).
  //    - Heavy-tail 5-sigma MoE outlier weights: asym MSE beats sym MSE by >= +3.0 dB
  //      (proving wider alpha < 0.75 search + 2x2 least-squares + FP16 ULP polish).
  //    - Diagonal imatrix-weighted MSE strictly lowers imatrix-weighted squared error vs unweighted.
  {
    constexpr uint64_t N = 64;
    constexpr uint64_t K = 512;  // 1,024 g=32 groups (32,768 weights)
    std::vector<float> W_gauss(N * K);
    std::vector<float> W_outlier(N * K);
    uint32_t rng = 0x9E3779B9u;
    auto next_u01 = [&]() -> float {
      rng = rng * 1664525u + 1013904223u;
      return (static_cast<float>((rng >> 8) & 0xFFFFFFu) + 0.5f) / static_cast<float>(1u << 24);
    };
    auto next_norm = [&]() -> float {
      const float u1 = next_u01();
      const float u2 = next_u01();
      return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.28318530718f * u2);
    };
    for (size_t i = 0; i < W_gauss.size(); ++i) {
      const float z = next_norm();
      W_gauss[i] = 0.02f * z;
      float hv = 0.015f * z;
      if ((i % 32u) == 3u) hv += 0.095f;  // Asymmetric post-SwiGLU / FP8 MoE channel spike
      W_outlier[i] = hv;
    }

    arcjet::pack::QuantizeOptions q_sym{};
    q_sym.awq_mse = true;
    arcjet::pack::QuantizeOptions q_asym{};
    q_asym.awq_mse = true;
    q_asym.asymmetric_w4 = true;

    std::vector<uint8_t> b_sym, b_asym, b_iq4;
    std::vector<float> d_sym, d_asym, d_iq4;
    ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W4_XE, 32, N, K,
                                                 W_gauss.data(), b_sym, q_sym)
                    .ok());
    ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W4_XE, 32, N, K,
                                                 W_gauss.data(), b_asym, q_asym)
                    .ok());
    ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::IQ4_XS_XE, 256, N, K,
                                                 W_gauss.data(), b_iq4, q_sym)
                    .ok());
    ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 32, N, K, b_sym.data(),
                                                d_sym, false)
                    .ok());
    ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 32, N, K, b_asym.data(),
                                                d_asym, true)
                    .ok());
    ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::IQ4_XS_XE, 256, N, K,
                                                b_iq4.data(), d_iq4, false)
                    .ok());

    const double sqnr_g_sym = compute_sqnr_db(W_gauss, d_sym);
    const double sqnr_g_asym = compute_sqnr_db(W_gauss, d_asym);
    const double sqnr_g_iq4 = compute_sqnr_db(W_gauss, d_iq4);
    ASSERT_TRUE(sqnr_g_asym >= 23.05);
    ASSERT_TRUE(sqnr_g_asym >= sqnr_g_sym + 1.80);
    ASSERT_TRUE(sqnr_g_asym >= sqnr_g_iq4 + 0.45);

    std::vector<uint8_t> bo_sym, bo_asym;
    std::vector<float> do_sym, do_asym;
    ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W4_XE, 32, N, K,
                                                 W_outlier.data(), bo_sym, q_sym)
                    .ok());
    ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W4_XE, 32, N, K,
                                                 W_outlier.data(), bo_asym, q_asym)
                    .ok());
    ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 32, N, K,
                                                bo_sym.data(), do_sym, false)
                    .ok());
    ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 32, N, K,
                                                bo_asym.data(), do_asym, true)
                    .ok());
    const double sqnr_o_sym = compute_sqnr_db(W_outlier, do_sym);
    const double sqnr_o_asym = compute_sqnr_db(W_outlier, do_asym);
    // Theoretical 16-level uniform ceiling on W_outlier is 20.51 dB (vs 15.60 dB symmetric).
    ASSERT_TRUE(sqnr_o_asym >= 20.4);
    ASSERT_TRUE(sqnr_o_asym >= sqnr_o_sym + 4.5);

    // Weighted imatrix test on non-endpoint salient channel (7 mod 32):
    std::vector<float> imat(K, 1.0f);
    for (uint64_t c = 7; c < K; c += 32) imat[c] = 64.0f;
    arcjet::pack::QuantizeOptions q_asym_imat = q_asym;
    q_asym_imat.imatrix = imat.data();
    q_asym_imat.imatrix_len = imat.size();
    std::vector<uint8_t> bo_imat;
    std::vector<float> do_imat;
    ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W4_XE, 32, N, K,
                                                 W_outlier.data(), bo_imat, q_asym_imat)
                    .ok());
    ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 32, N, K,
                                                bo_imat.data(), do_imat, true)
                    .ok());
    auto weighted_mse = [&](const std::vector<float>& got) -> double {
      double acc = 0.0;
      for (uint64_t r = 0; r < N; ++r) {
        for (uint64_t c = 0; c < K; ++c) {
          const double d = static_cast<double>(W_outlier[r * K + c] - got[r * K + c]);
          acc += static_cast<double>(imat[c]) * d * d;
        }
      }
      return acc;
    };
    ASSERT_TRUE(weighted_mse(do_imat) < weighted_mse(do_asym) * 0.70);
  }

  // 3. Exact full-scale Qwen4-35B-A3B byte-budget & 2 GiB arena-fit verification:
  //    - Plane-3 FP16 zero-point adds +16 B per [8, 32] SG8 block (144 B -> 160 B, 4.50 -> 5.00 bpw).
  //    - Per [256, 512, 2048] MoE tensor: 150,994,944 B -> 167,772,160 B (+16,777,216 B).
  //    - Across 40 backbone layers + blk.40 MTP (41 layers):
  //      * down-only asym: +687,865,856 B (+0.688 GB -> 22,347,234,816 B; 4-layer MoE arena = 1,879,048,192 B <= 2 GiB).
  //      * full 3-proj asym: +2,063,597,568 B (+2.064 GB -> 23,722,966,528 B; 4-layer MoE arena = 2,013,265,920 B <= 2 GiB).
  {
    using arcjet::ArcjetDType;
    using arcjet::pack::xe_packed_matrix_bytes;
    const uint64_t sym_exp_1 =
        xe_packed_matrix_bytes(ArcjetDType::W4_XE, 512, 2048, 32, 1, /*has_zp=*/false);
    const uint64_t asym_exp_1 =
        xe_packed_matrix_bytes(ArcjetDType::W4_XE, 512, 2048, 32, 1, /*has_zp=*/true);
    const uint64_t sym_dn_1 =
        xe_packed_matrix_bytes(ArcjetDType::W4_XE, 2048, 512, 32, 1, /*has_zp=*/false);
    const uint64_t asym_dn_1 =
        xe_packed_matrix_bytes(ArcjetDType::W4_XE, 2048, 512, 32, 1, /*has_zp=*/true);

    ASSERT_EQ(sym_exp_1, 589824ULL);
    ASSERT_EQ(asym_exp_1, 655360ULL);
    ASSERT_EQ(sym_dn_1, 589824ULL);
    ASSERT_EQ(asym_dn_1, 655360ULL);

    const uint64_t sym_layer_moe = 256ULL * (2ULL * sym_exp_1 + sym_dn_1);
    const uint64_t down_asym_layer_moe = 256ULL * (2ULL * sym_exp_1 + asym_dn_1);
    const uint64_t full_asym_layer_moe = 256ULL * (2ULL * asym_exp_1 + asym_dn_1);
    ASSERT_EQ(sym_layer_moe, 452984832ULL);
    ASSERT_EQ(down_asym_layer_moe, 469762048ULL);
    ASSERT_EQ(full_asym_layer_moe, 503316480ULL);

    // 4-layer interleaved MoE arena sizes MUST stay <= kArcjetMaxArenaBytes (2,147,483,648 B = 2 GiB)
    // so both variants preserve the exact 13-arena locality layout!
    ASSERT_EQ(4ULL * sym_layer_moe, 1811939328ULL);
    ASSERT_EQ(4ULL * down_asym_layer_moe, 1879048192ULL);
    ASSERT_EQ(4ULL * full_asym_layer_moe, 2013265920ULL);
    ASSERT_TRUE(4ULL * down_asym_layer_moe <= arcjet::kArcjetMaxArenaBytes);
    ASSERT_TRUE(4ULL * full_asym_layer_moe <= arcjet::kArcjetMaxArenaBytes);

    const uint64_t down_asym_delta_41l = 41ULL * (down_asym_layer_moe - sym_layer_moe);
    const uint64_t full_asym_delta_41l = 41ULL * (full_asym_layer_moe - sym_layer_moe);
    ASSERT_EQ(down_asym_delta_41l, 687865856ULL);
    ASSERT_EQ(full_asym_delta_41l, 2063597568ULL);
    ASSERT_EQ(21659368960ULL + down_asym_delta_41l, 22347234816ULL);
    ASSERT_EQ(21659368960ULL + full_asym_delta_41l, 23722966528ULL);
  }

  // 4. End-to-end 40-layer + blk.40 CLI pack test for:
  //    (a) `--profile v18-mixed-w8-w4-asym` (defaults awq_mse=true, fp16_router=true, all 3 _exps asym W4_XE)
  //    (b) `--profile v18-mixed-w8-w4-asym --asymmetric-moe-down` (gate/up sym W4_XE + down asym W4_XE)
  const auto st_dir = temp_dir("mixed_asym_40layer_cli_st");
  const auto out_dir = temp_dir("mixed_asym_40layer_cli_out");
  {
    std::ofstream cfg(st_dir / "config.json");
    cfg << R"({
      "text_config": {
        "num_hidden_layers": 40,
        "hidden_size": 256,
        "vocab_size": 64,
        "full_attention_interval": 4,
        "hc_count": 4,
        "hc_lowrank": 32,
        "ple_layer_ids": [2],
        "linear_num_key_heads": 2,
        "linear_key_head_dim": 128,
        "linear_num_value_heads": 4,
        "linear_value_head_dim": 128,
        "num_attention_heads": 8,
        "num_key_value_heads": 1,
        "head_dim": 64,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 64,
        "shared_expert_intermediate_size": 64,
        "mtp_num_hidden_layers": 1
      }
    })";

    std::vector<StTensorWrite> ts;
    const auto z_bf16 = [](size_t n, float val = 0.125f) {
      return bf16_to_bytes(std::vector<float>(n, val));
    };
    ts.push_back(
        {"model.language_model.embed_tokens.weight", "BF16", {64, 256}, z_bf16(64 * 256)});
    ts.push_back({"model.language_model.hyper_connection_mixer.hc_norm.weight", "BF16", {1024},
                  z_bf16(1024, 0.0f)});
    ts.push_back({"model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
                  "BF16", {32, 1024}, z_bf16(32 * 1024)});
    ts.push_back({"model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", "BF16",
                  {1024, 32}, z_bf16(1024 * 32)});
    ts.push_back({"lm_head.weight", "BF16", {64, 256}, z_bf16(64 * 256)});

    // Skewed non-trivial expert weights on layer 0 to prove MSE + asymmetric zero-point roundtrip.
    std::vector<float> l0_gu(4 * 128 * 256);
    std::vector<float> l0_dn(4 * 256 * 64);
    for (size_t i = 0; i < l0_gu.size(); ++i) {
      l0_gu[i] = 0.04f * std::sin(static_cast<float>(i) * 0.37f) + 0.025f;
    }
    for (size_t i = 0; i < l0_dn.size(); ++i) {
      l0_dn[i] = 0.05f * std::cos(static_cast<float>(i) * 0.29f) + 0.035f;
    }

    auto emit_layer = [&](const std::string& pfx, bool is_qsa, bool rich_moe) {
      for (const char* hcp : {"attn_hyper_connection.", "mlp_hyper_connection."}) {
        ts.push_back({pfx + hcp + "hc_norm.weight", "BF16", {1024}, z_bf16(1024, 0.0f)});
        ts.push_back(
            {pfx + hcp + "input_mix_weight_down.weight", "BF16", {32, 1024}, z_bf16(32 * 1024)});
        ts.push_back(
            {pfx + hcp + "block_inject_weight.weight", "BF16", {4, 1024}, z_bf16(4 * 1024)});
        ts.push_back(
            {pfx + hcp + "input_mix_weight_up.weight", "BF16", {1024, 32}, z_bf16(1024 * 32)});
      }
      if (is_qsa) {
        ts.push_back({pfx + "self_attn.q_proj.weight", "BF16", {1024, 256}, z_bf16(1024 * 256)});
        ts.push_back({pfx + "self_attn.k_proj.weight", "BF16", {64, 256}, z_bf16(64 * 256)});
        ts.push_back({pfx + "self_attn.v_proj.weight", "BF16", {64, 256}, z_bf16(64 * 256)});
        ts.push_back({pfx + "self_attn.o_proj.weight", "BF16", {256, 512}, z_bf16(256 * 512)});
        ts.push_back({pfx + "self_attn.q_norm.weight", "BF16", {64}, z_bf16(64, 0.0f)});
        ts.push_back({pfx + "self_attn.k_norm.weight", "BF16", {64}, z_bf16(64, 0.0f)});
        ts.push_back(
            {pfx + "self_attn.indexer.q_proj.weight", "BF16", {64, 256}, z_bf16(64 * 256)});
        ts.push_back(
            {pfx + "self_attn.indexer.k_proj.weight", "BF16", {16, 256}, z_bf16(16 * 256)});
        ts.push_back({pfx + "self_attn.indexer.q_norm.weight", "BF16", {16}, z_bf16(16, 0.0f)});
        ts.push_back({pfx + "self_attn.indexer.k_norm.weight", "BF16", {16}, z_bf16(16, 0.0f)});
      } else {
        ts.push_back({pfx + "linear_attn.in_proj_qkvz.weight", "BF16", {1536, 256},
                      z_bf16(1536 * 256)});
        ts.push_back({pfx + "linear_attn.in_proj_ba.weight", "BF16", {8, 256}, z_bf16(8 * 256)});
        ts.push_back(
            {pfx + "linear_attn.A_log", "F32", {4}, floats_to_bytes({0.1f, 0.1f, 0.1f, 0.1f})});
        ts.push_back(
            {pfx + "linear_attn.dt_bias", "F32", {4}, floats_to_bytes({0.0f, 0.0f, 0.0f, 0.0f})});
        ts.push_back({pfx + "linear_attn.conv1d.weight", "BF16", {1024, 1, 4}, z_bf16(1024 * 4)});
        ts.push_back({pfx + "linear_attn.norm.weight", "BF16", {128}, z_bf16(128, 1.0f)});
        ts.push_back({pfx + "linear_attn.out_proj.weight", "BF16", {256, 512}, z_bf16(256 * 512)});
      }
      ts.push_back({pfx + "mlp.gate.weight", "BF16", {4, 256}, z_bf16(4 * 256)});
      ts.push_back({pfx + "mlp.shared_expert_gate.weight", "BF16", {1, 256}, z_bf16(256)});
      ts.push_back(
          {pfx + "mlp.shared_expert.gate_proj.weight", "BF16", {64, 256}, z_bf16(64 * 256)});
      ts.push_back(
          {pfx + "mlp.shared_expert.up_proj.weight", "BF16", {64, 256}, z_bf16(64 * 256)});
      ts.push_back(
          {pfx + "mlp.shared_expert.down_proj.weight", "BF16", {256, 64}, z_bf16(256 * 64)});
      ts.push_back({pfx + "mlp.experts.gate_up_proj.weight", "BF16", {4, 128, 256},
                    rich_moe ? bf16_to_bytes(l0_gu) : z_bf16(4 * 128 * 256)});
      ts.push_back({pfx + "mlp.experts.down_proj.weight", "BF16", {4, 256, 64},
                    rich_moe ? bf16_to_bytes(l0_dn) : z_bf16(4 * 256 * 64)});
    };

    for (uint32_t l = 0; l < 40; ++l) {
      const std::string pfx = "model.language_model.layers." + std::to_string(l) + ".";
      emit_layer(pfx, (l % 4u) == 3u, l == 0u);
      if (l == 1u) {
        ts.push_back({pfx + "ple.key_proj.weight", "BF16", {1024, 256}, z_bf16(1024 * 256)});
        ts.push_back({pfx + "ple.value_proj.weight", "BF16", {256, 256}, z_bf16(256 * 256)});
        ts.push_back({pfx + "ple.norm_key.weight", "BF16", {1024}, z_bf16(1024, 0.0f)});
        ts.push_back({pfx + "ple.norm_query.weight", "BF16", {1024}, z_bf16(1024, 0.0f)});
        ts.push_back({pfx + "ple.norm_conv.weight", "BF16", {1024}, z_bf16(1024, 0.0f)});
        ts.push_back({pfx + "ple.conv1d.weight", "BF16", {1024, 1, 4}, z_bf16(1024 * 4)});
      }
    }
    ts.push_back({"mtp.pre_fc_norm_embedding.weight", "BF16", {256}, z_bf16(256, 0.0f)});
    ts.push_back({"mtp.pre_fc_norm_hidden.weight", "BF16", {1024}, z_bf16(1024, 0.0f)});
    ts.push_back({"mtp.fc_embedding.weight", "BF16", {256, 256}, z_bf16(256 * 256)});
    ts.push_back({"mtp.fc_hidden.weight", "BF16", {256, 256}, z_bf16(256 * 256)});
    emit_layer("mtp.layers.0.", /*is_qsa=*/true, /*rich_moe=*/false);
    ts.push_back({"mtp.hyper_connection_mixer.hc_norm.weight", "BF16", {1024}, z_bf16(1024, 0.0f)});
    ts.push_back({"mtp.hyper_connection_mixer.input_mix_weight_down.weight", "BF16", {32, 1024},
                  z_bf16(32 * 1024)});
    ts.push_back({"mtp.hyper_connection_mixer.input_mix_weight_up.weight", "BF16", {1024, 32},
                  z_bf16(1024 * 32)});
    write_safetensors_file(st_dir / "model.safetensors", ts);
  }

  // Note: Omit --mse-clip and --fp16-router deliberately on CLI to verify v18-mixed-w8-w4-asym
  // enables both by default as a first-class v18 profile!
  const std::string cmd_full_asym =
      std::string("\"") + ARCJET_PACK_BIN + "\" pack \"" + st_dir.string() + "\" -o \"" +
      out_dir.string() +
      "\" --stem cli-40l-mixed-asym --profile v18-mixed-w8-w4-asym --group-size 32 "
      "--w8-group-size 32 --no-engram";
  const std::string cmd_down_asym =
      std::string("\"") + ARCJET_PACK_BIN + "\" pack \"" + st_dir.string() + "\" -o \"" +
      out_dir.string() +
      "\" --stem cli-40l-mixed-down-asym --profile v18-mixed-w8-w4-asym --asymmetric-moe-down "
      "--group-size 32 --w8-group-size 32 --no-engram";
  ASSERT_EQ(std::system(cmd_full_asym.c_str()), 0);
  ASSERT_EQ(std::system(cmd_down_asym.c_str()), 0);

  arcjet::pack::ArcjetReader rd_full, rd_down;
  ASSERT_TRUE(rd_full.open((out_dir / "cli-40l-mixed-asym.arcjet").string()).ok());
  ASSERT_TRUE(rd_down.open((out_dir / "cli-40l-mixed-down-asym.arcjet").string()).ok());
  ASSERT_TRUE(rd_full.verify_payloads(true).ok());
  ASSERT_TRUE(rd_down.verify_payloads(true).ok());

  const uint64_t exp_gu_sym_bytes =
      arcjet::pack::xe_packed_matrix_bytes(arcjet::ArcjetDType::W4_XE, 64, 256, 32, 4, false);
  const uint64_t exp_gu_asym_bytes =
      arcjet::pack::xe_packed_matrix_bytes(arcjet::ArcjetDType::W4_XE, 64, 256, 32, 4, true);
  const uint64_t exp_dn_asym_bytes =
      arcjet::pack::xe_packed_matrix_bytes(arcjet::ArcjetDType::W4_XE, 256, 64, 32, 4, true);
  ASSERT_TRUE(exp_gu_asym_bytes > exp_gu_sym_bytes);

  for (uint32_t l = 0; l <= 40; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    const bool is_mtp = (l == 40u);
    const bool is_qsa = is_mtp || ((l % 4u) == 3u);
    const uint16_t w8 = static_cast<uint16_t>(arcjet::ArcjetDType::W8_XE);
    const uint16_t w4 = static_cast<uint16_t>(arcjet::ArcjetDType::W4_XE);
    const uint16_t fp16 = static_cast<uint16_t>(arcjet::ArcjetDType::FP16_XE);

    // Every dense trunk + shared-expert tensor stays W8_XE; every router is FP16_XE!
    ASSERT_EQ(rd_full.find_tensor(p + "ffn_gate_inp.weight")->dtype, fp16);
    ASSERT_EQ(rd_down.find_tensor(p + "ffn_gate_inp.weight")->dtype, fp16);
    ASSERT_EQ(rd_full.find_tensor(p + "ffn_gate_shexp.weight")->dtype, w8);
    ASSERT_EQ(rd_full.find_tensor(p + "ffn_up_shexp.weight")->dtype, w8);
    ASSERT_EQ(rd_full.find_tensor(p + "ffn_down_shexp.weight")->dtype, w8);
    ASSERT_EQ(rd_full.find_tensor(p + "hc_attn_down_inject.weight")->dtype, w8);
    if (is_qsa) {
      ASSERT_EQ(rd_full.find_tensor(p + "attn_q.weight")->dtype, w8);
      ASSERT_EQ(rd_full.find_tensor(p + "attn_output.weight")->dtype, w8);
    } else {
      ASSERT_EQ(rd_full.find_tensor(p + "attn_qkv_gate.weight")->dtype, w8);
      ASSERT_EQ(rd_full.find_tensor(p + "ssm_out.weight")->dtype, w8);
    }

    // Routed MoE experts: full asym has Plane-3 zp on all 3; down-asym has Plane-3 zp ONLY on down!
    const auto* fg_g = rd_full.find_tensor(p + "ffn_gate_exps.weight");
    const auto* fg_u = rd_full.find_tensor(p + "ffn_up_exps.weight");
    const auto* fg_d = rd_full.find_tensor(p + "ffn_down_exps.weight");
    ASSERT_EQ(fg_g->dtype, w4);
    ASSERT_EQ(fg_u->dtype, w4);
    ASSERT_EQ(fg_d->dtype, w4);
    ASSERT_EQ(fg_g->byte_size, exp_gu_asym_bytes);
    ASSERT_EQ(fg_u->byte_size, exp_gu_asym_bytes);
    ASSERT_EQ(fg_d->byte_size, exp_dn_asym_bytes);
    ASSERT_EQ(fg_g->shape[3] % arcjet::kArcjetXmxTensorAlignment, 0ULL);

    const auto* dg_g = rd_down.find_tensor(p + "ffn_gate_exps.weight");
    const auto* dg_u = rd_down.find_tensor(p + "ffn_up_exps.weight");
    const auto* dg_d = rd_down.find_tensor(p + "ffn_down_exps.weight");
    ASSERT_EQ(dg_g->dtype, w4);
    ASSERT_EQ(dg_u->dtype, w4);
    ASSERT_EQ(dg_d->dtype, w4);
    ASSERT_EQ(dg_g->byte_size, exp_gu_sym_bytes);
    ASSERT_EQ(dg_u->byte_size, exp_gu_sym_bytes);
    ASSERT_EQ(dg_d->byte_size, exp_dn_asym_bytes);
    ASSERT_EQ(dg_g->shape[3] % arcjet::kArcjetXmxTensorAlignment, 0ULL);
  }

  // Verify dequantized SQNR of blk.0.ffn_down_exps expert 0 from the packed container >= 22.0 dB!
  {
    std::vector<uint8_t> dn_raw(static_cast<size_t>(exp_dn_asym_bytes));
    ASSERT_TRUE(rd_down.read_tensor("blk.0.ffn_down_exps.weight", dn_raw.data(), dn_raw.size()).ok());
    std::vector<float> dn_e0_got;
    ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 32, 256, 64,
                                                dn_raw.data(), dn_e0_got, /*has_zero_point=*/true)
                    .ok());
    std::vector<float> dn_e0_ref(256 * 64);
    for (size_t i = 0; i < dn_e0_ref.size(); ++i) {
      const float raw = 0.05f * std::cos(static_cast<float>(i) * 0.29f) + 0.035f;
      dn_e0_ref[i] = arcjet::pack::bf16_to_f32(f32_to_bf16_raw(raw));
    }
    ASSERT_TRUE(compute_sqnr_db(dn_e0_ref, dn_e0_got) >= 22.0);
  }
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
