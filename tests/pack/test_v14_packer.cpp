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
#include <vector>

namespace {

namespace fs = std::filesystem;

fs::path temp_dir(const char* sub) {
  auto dir = fs::temp_directory_path() / "arcjet_t51_packer_tests" / sub;
  fs::remove_all(dir);
  fs::create_directories(dir);
  return dir;
}

uint8_t encode_fp8_e4m3fn_exact(float f) {
  if (f == 0.0f) return 0x00;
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

void write_u32(std::vector<uint8_t>& buf, uint32_t v) {
  for (int i = 0; i < 4; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFF));
}
void write_u64(std::vector<uint8_t>& buf, uint64_t v) {
  for (int i = 0; i < 8; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFF));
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

std::vector<uint8_t> read_file_slice(const fs::path& p, uint64_t off, uint64_t len) {
  std::ifstream ifs(p, std::ios::binary);
  ifs.seekg(static_cast<std::streamoff>(off));
  std::vector<uint8_t> buf(static_cast<size_t>(len));
  ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(len));
  return buf;
}

}  // namespace

ARCJET_TEST(fp8_safetensors_block128_expert_stacking_and_mtp_aliases) {
  const auto dir = temp_dir("fp8_st_pack");
  const auto out_dir = temp_dir("fp8_st_out");

  // Write minimal config.json with 1 hidden layer, hidden=256, moe_inter=128, num_experts=2, mtp=1
  {
    std::ofstream cfg(dir / "config.json");
    cfg << R"({
      "text_config": {
        "num_hidden_layers": 1,
        "hidden_size": 256,
        "vocab_size": 64,
        "full_attention_interval": 1,
        "hc_count": 4,
        "hc_lowrank": 32,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 64,
        "num_experts": 2,
        "num_experts_per_tok": 1,
        "moe_intermediate_size": 128,
        "shared_expert_intermediate_size": 128,
        "mtp_num_hidden_layers": 1
      }
    })";
  }

  std::vector<StTensorWrite> shard1;
  std::vector<StTensorWrite> shard2;

  // 2D FP8 weight [256, 256] with 2x2 [128, 128] block scales: [1.0, 2.0; 0.5, 4.0]
  {
    std::vector<uint8_t> w(256 * 256, encode_fp8_e4m3fn_exact(1.0f));
    for (size_t r = 0; r < 256; ++r) {
      for (size_t c = 0; c < 256; ++c) {
        w[r * 256 + c] = encode_fp8_e4m3fn_exact(((r + c) % 2 == 0) ? 1.0f : -1.0f);
      }
    }
    std::vector<float> sc = {1.0f, 2.0f, 0.5f, 4.0f};
    shard1.push_back({"model.layers.0.self_attn.q_proj.weight", "F8_E4M3", {256, 256}, w});
    shard1.push_back(
        {"model.layers.0.self_attn.q_proj.weight_scale_inv", "F32", {2, 2}, floats_to_bytes(sc)});
  }

  // Scalar [1] FP8 scale_inv test
  {
    std::vector<uint8_t> w(256 * 256, encode_fp8_e4m3fn_exact(1.5f));
    std::vector<float> sc = {2.0f};
    shard1.push_back({"model.layers.0.self_attn.o_proj.weight", "F8_E4M3", {256, 256}, w});
    shard1.push_back(
        {"model.layers.0.self_attn.o_proj.weight_scale_inv", "F32", {1}, floats_to_bytes(sc)});
  }

  // Per-expert 2D FP8 tensors experts.{0,1}.{gate,up,down}_proj.weight + scale_inv
  for (int e = 0; e < 2; ++e) {
    const float sc_val = (e == 0) ? 0.5f : 1.5f;
    std::vector<uint8_t> gu(128 * 256, encode_fp8_e4m3fn_exact(1.0f));
    std::vector<float> gu_sc = {sc_val, sc_val * 2.0f};
    std::vector<uint8_t> dn(256 * 128, encode_fp8_e4m3fn_exact(1.0f));
    std::vector<float> dn_sc = {sc_val, sc_val * 2.0f};

    const std::string epfx = "model.layers.0.mlp.experts." + std::to_string(e) + ".";
    shard1.push_back({epfx + "gate_proj.weight", "F8_E4M3", {128, 256}, gu});
    shard1.push_back({epfx + "gate_proj.weight_scale_inv", "F32", {1, 2}, floats_to_bytes(gu_sc)});
    shard1.push_back({epfx + "up_proj.weight", "F8_E4M3", {128, 256}, gu});
    shard1.push_back({epfx + "up_proj.weight_scale_inv", "F32", {1, 2}, floats_to_bytes(gu_sc)});
    shard1.push_back({epfx + "down_proj.weight", "F8_E4M3", {256, 128}, dn});
    shard1.push_back({epfx + "down_proj.weight_scale_inv", "F32", {2, 1}, floats_to_bytes(dn_sc)});
  }

  // MTP tensors using HF aliases: mtp.fc.weight, mtp.pre_fc_norm_embedding.weight,
  // mtp.pre_fc_norm_hidden.weight, mtp.layers.0.self_attn.q_proj.weight
  {
    std::vector<uint8_t> fc(256 * 512, encode_fp8_e4m3fn_exact(1.0f));
    std::vector<float> fc_sc(2 * 4, 0.25f);
    shard2.push_back({"mtp.fc.weight", "F8_E4M3", {256, 512}, fc});
    shard2.push_back({"mtp.fc.weight_scale_inv", "F32", {2, 4}, floats_to_bytes(fc_sc)});
    shard2.push_back({"mtp.pre_fc_norm_embedding.weight", "F32", {256},
                      floats_to_bytes(std::vector<float>(256, 0.5f))});
    shard2.push_back({"mtp.pre_fc_norm_hidden.weight", "F32", {256},
                      floats_to_bytes(std::vector<float>(256, 0.75f))});
    shard2.push_back({"mtp.layers.0.self_attn.q_proj.weight", "F8_E4M3", {256, 256},
                      std::vector<uint8_t>(256 * 256, encode_fp8_e4m3fn_exact(0.5f))});
    shard2.push_back({"mtp.layers.0.self_attn.q_proj.weight_scale_inv", "F32", {2, 2},
                      floats_to_bytes(std::vector<float>(4, 2.0f))});
  }

  write_safetensors_file(dir / "model-00001-of-00002.safetensors", shard1);
  write_safetensors_file(dir / "model-00002-of-00002.safetensors", shard2);

  // Write model.safetensors.index.json
  {
    std::ofstream idx(dir / "model.safetensors.index.json");
    idx << "{\"weight_map\":{";
    bool first = true;
    for (const auto& t : shard1) {
      if (!first) idx << ",";
      first = false;
      idx << "\"" << t.name << "\":\"model-00001-of-00002.safetensors\"";
    }
    for (const auto& t : shard2) {
      if (!first) idx << ",";
      first = false;
      idx << "\"" << t.name << "\":\"model-00002-of-00002.safetensors\"";
    }
    idx << "}}";
  }

  // Verify reader exact block-128 & scalar dequant
  arcjet::pack::SafetensorsReader sr;
  ASSERT_TRUE(sr.open(dir.string()).ok());
  auto q_f32 = sr.read_tensor_as_f32("model.layers.0.self_attn.q_proj.weight");
  ASSERT_TRUE(q_f32.ok());
  ASSERT_EQ(q_f32.value().size(), 256u * 256u);
  ASSERT_NEAR(q_f32.value()[0 * 256 + 0], 1.0f, 1e-5f);
  ASSERT_NEAR(q_f32.value()[0 * 256 + 128], 2.0f, 1e-5f);
  ASSERT_NEAR(q_f32.value()[128 * 256 + 0], 0.5f, 1e-5f);
  ASSERT_NEAR(q_f32.value()[128 * 256 + 128], 4.0f, 1e-5f);

  auto o_f32 = sr.read_tensor_as_f32("model.layers.0.self_attn.o_proj.weight");
  ASSERT_TRUE(o_f32.ok());
  // Scalar scale_inv=2.0 must apply to ALL blocks, not just block (0,0)!
  ASSERT_NEAR(o_f32.value()[0], 3.0f, 1e-5f);
  ASSERT_NEAR(o_f32.value()[255 * 256 + 255], 3.0f, 1e-5f);

  // Verify canonicalization of MTP aliases & *_scale_inv skip
  ASSERT_EQ(arcjet::pack::canonicalize_safetensors_name("mtp.fc.weight"),
            std::string("blk.40.nextn.eh_proj.weight"));
  ASSERT_EQ(arcjet::pack::canonicalize_safetensors_name("mtp.pre_fc_norm_embedding.weight"),
            std::string("blk.40.nextn.enorm.weight"));
  ASSERT_EQ(arcjet::pack::canonicalize_safetensors_name("mtp.pre_fc_norm_hidden.weight"),
            std::string("blk.40.nextn.hnorm.weight"));
  ASSERT_EQ(arcjet::pack::canonicalize_safetensors_name("model.layers.0.mlp.experts.down_proj_scale_inv"),
            std::string(""));

  // Pack full checkpoint and verify 3D stacked experts + MTP tensors exist with exact values
  arcjet::pack::PackOptions opts;
  opts.input_path = dir.string();
  opts.output_dir = out_dir.string();
  opts.output_stem = "fp8-test";
  opts.profile = arcjet::pack::PackProfile::NATIVE_W8;
  opts.pack_engram = false;
  std::ostringstream log;
  auto rep = arcjet::pack::pack_checkpoint(opts, log);
  ASSERT_TRUE(rep.ok());

  arcjet::pack::ArcjetReader rd;
  ASSERT_TRUE(rd.open(rep.value().arcjet_path).ok());
  ASSERT_TRUE(rd.verify_payloads(true).ok());

  const auto* gate_exps = rd.find_tensor("blk.0.ffn_gate_exps.weight");
  ASSERT_TRUE(gate_exps != nullptr);
  ASSERT_EQ(gate_exps->ndim, 3u);
  ASSERT_EQ(gate_exps->shape[0], 2u);
  ASSERT_EQ(gate_exps->shape[1], 128u);
  ASSERT_EQ(gate_exps->shape[2], 256u);

  // Verify dequantized expert 0 vs expert 1 values match their distinct FP8 scales!
  std::vector<uint8_t> gate_raw(static_cast<size_t>(gate_exps->byte_size));
  ASSERT_TRUE(rd.read_tensor("blk.0.ffn_gate_exps.weight", gate_raw.data(), gate_raw.size()).ok());
  const size_t exp_bytes = gate_raw.size() / 2;
  std::vector<float> exp0, exp1;
  ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W8_XE, 32, 128, 256,
                                              gate_raw.data(), exp0)
                  .ok());
  ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W8_XE, 32, 128, 256,
                                              gate_raw.data() + exp_bytes, exp1)
                  .ok());
  ASSERT_NEAR(exp0[0], 0.5f, 0.05f);
  ASSERT_NEAR(exp0[128], 1.0f, 0.05f);
  ASSERT_NEAR(exp1[0], 1.5f, 0.05f);
  ASSERT_NEAR(exp1[128], 3.0f, 0.05f);

  // Verify MTP tensors mapped to blk.1.* (since config num_hidden_layers == 1)
  ASSERT_TRUE(rd.find_tensor("blk.1.nextn.eh_proj.weight") != nullptr);
  ASSERT_TRUE(rd.find_tensor("blk.1.nextn.enorm.weight") != nullptr);
  ASSERT_TRUE(rd.find_tensor("blk.1.nextn.hnorm.weight") != nullptr);
  ASSERT_TRUE(rd.find_tensor("blk.1.attn_q.weight") != nullptr);
}

ARCJET_TEST(surgical_patch_mtp_preserves_backbone_verbatim_and_rejects_mismatch) {
  const auto dir = temp_dir("patch_mtp");
  const auto base_path = dir / "base.arcjet";
  const auto patched_path = dir / "patched.arcjet";
  const auto mtp_st_dir = dir / "mtp_fp8_st";
  const auto bad_st_dir = dir / "mtp_bad_dims";
  fs::create_directories(mtp_st_dir);
  fs::create_directories(bad_st_dir);

  // 1. Build a synthetic base .arcjet with 2 backbone layers (blk.0, blk.1) + MTP layer blk.2
  arcjet::ArcjetModelConfig cfg{};
  cfg.arch_id = arcjet::Qwen4Config::arch_id;
  cfg.num_hidden_layers = 2;
  cfg.hidden_size = 64;
  cfg.vocab_size = 64;
  cfg.qsa_num_attention_heads = 2;
  cfg.qsa_num_kv_heads = 1;
  cfg.qsa_head_dim = 32;
  cfg.num_experts = 2;
  cfg.moe_intermediate_size = 32;
  cfg.shared_expert_intermediate_size = 32;
  cfg.mtp_num_hidden_layers = 1;

  {
    arcjet::pack::ArcjetWriter w(16ULL * 1024 * 1024);
    const std::array<uint8_t, 32> fp{};
    const uint32_t flags = arcjet::header_flags::kLocalityOrdered |
                           arcjet::header_flags::kMoeExpertInterleaved |
                           arcjet::header_flags::kHasMtp;
    ASSERT_TRUE(w.open(base_path.string(), cfg, flags, fp).ok());

    std::vector<uint8_t> w8_64x64;
    ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(
                    arcjet::ArcjetDType::W8_XE, 32, 64, 64,
                    std::vector<float>(64 * 64, 0.25f).data(), w8_64x64)
                    .ok());
    std::vector<uint8_t> w8_64x128;
    ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(
                    arcjet::ArcjetDType::W8_XE, 32, 64, 128,
                    std::vector<float>(64 * 128, 0.25f).data(), w8_64x128)
                    .ok());
    std::vector<float> norm_old(64, 1.0f);

    auto add_2d = [&](const std::string& nm, uint64_t r, uint64_t c, uint64_t bytes,
                      uint8_t gk, uint16_t lid, uint16_t eo) {
      arcjet::pack::PlannedTensorInput p{};
      p.name = nm;
      p.dtype = arcjet::ArcjetDType::W8_XE;
      p.layout = arcjet::ArcjetLayout::XE_VNNI4;
      p.ndim = 2;
      p.quant_group_size = 32;
      p.shape = {r, c, 0, 0};
      p.byte_size = bytes;
      p.group_kind = gk;
      p.layer_idx = lid;
      p.exec_order = eo;
      return w.add_tensor_plan(p).value();
    };
    auto add_1d = [&](const std::string& nm, uint64_t r, uint8_t gk, uint16_t lid, uint16_t eo) {
      arcjet::pack::PlannedTensorInput p{};
      p.name = nm;
      p.dtype = arcjet::ArcjetDType::FP32;
      p.layout = arcjet::ArcjetLayout::ROW_MAJOR;
      p.ndim = 1;
      p.shape = {r, 0, 0, 0};
      p.byte_size = r * 4;
      p.group_kind = gk;
      p.layer_idx = lid;
      p.exec_order = eo;
      return w.add_tensor_plan(p).value();
    };

    const uint32_t t_emb = add_2d("token_embd.weight", 64, 64, w8_64x64.size(), 0, 0, 0);
    const uint32_t t_b0 = add_2d("blk.0.attn_q.weight", 64, 64, w8_64x64.size(), 1, 0, 40);
    const uint32_t t_b1 = add_2d("blk.1.attn_q.weight", 64, 64, w8_64x64.size(), 1, 1, 40);
    const uint32_t t_me = add_1d("blk.2.nextn.enorm.weight", 64, 3, 2, 1);
    const uint32_t t_mp = add_2d("blk.2.nextn.eh_proj.weight", 64, 128, w8_64x128.size(), 3, 2, 3);
    const uint32_t t_mq = add_2d("blk.2.attn_q.weight", 64, 64, w8_64x64.size(), 3, 2, 40);

    ASSERT_TRUE(w.begin_arenas().ok());
    ASSERT_TRUE(w.write_tensor(t_emb, w8_64x64.data(), w8_64x64.size()).ok());
    ASSERT_TRUE(w.write_tensor(t_b0, w8_64x64.data(), w8_64x64.size()).ok());
    ASSERT_TRUE(w.write_tensor(t_b1, w8_64x64.data(), w8_64x64.size()).ok());
    ASSERT_TRUE(w.write_tensor(t_me, norm_old.data(), norm_old.size() * 4).ok());
    ASSERT_TRUE(w.write_tensor(t_mp, w8_64x128.data(), w8_64x128.size()).ok());
    ASSERT_TRUE(w.write_tensor(t_mq, w8_64x64.data(), w8_64x64.size()).ok());
    ASSERT_TRUE(w.finalize().ok());
  }

  // 2. Build FP8 safetensors MTP source with updated weights (val = 2.0)
  {
    std::ofstream cf(mtp_st_dir / "config.json");
    cf << R"({"text_config":{"num_hidden_layers":2,"hidden_size":64,"vocab_size":64,"num_experts":2,"moe_intermediate_size":32,"shared_expert_intermediate_size":32,"mtp_num_hidden_layers":1}})";

    std::vector<StTensorWrite> ts;
    ts.push_back({"mtp.pre_fc_norm_embedding.weight", "F32", {64},
                  floats_to_bytes(std::vector<float>(64, 3.0f))});
    ts.push_back({"mtp.fc.weight", "F8_E4M3", {64, 128},
                  std::vector<uint8_t>(64 * 128, encode_fp8_e4m3fn_exact(1.0f))});
    ts.push_back({"mtp.fc.weight_scale_inv", "F32", {1, 1}, floats_to_bytes({2.0f})});
    ts.push_back({"mtp.layers.0.self_attn.q_proj.weight", "F8_E4M3", {64, 64},
                  std::vector<uint8_t>(64 * 64, encode_fp8_e4m3fn_exact(1.5f))});
    ts.push_back(
        {"mtp.layers.0.self_attn.q_proj.weight_scale_inv", "F32", {1, 1}, floats_to_bytes({2.0f})});
    write_safetensors_file(mtp_st_dir / "model.safetensors", ts);
  }

  // 3. Patch MTP surgically
  arcjet::pack::PatchMtpOptions popts;
  popts.existing_arcjet_path = base_path.string();
  popts.mtp_source_path = mtp_st_dir.string();
  popts.output_arcjet_path = patched_path.string();
  std::ostringstream log;
  auto pres = arcjet::pack::patch_mtp_checkpoint(popts, log);
  ASSERT_TRUE(pres.ok());

  arcjet::pack::ArcjetReader base_rd, patched_rd;
  ASSERT_TRUE(base_rd.open(base_path.string()).ok());
  ASSERT_TRUE(patched_rd.open(patched_path.string()).ok());
  ASSERT_TRUE(patched_rd.verify_payloads(true).ok());

  // Verify ALL non-MTP arenas (arena 0 and arena 1) are 100% byte-identical!
  ASSERT_EQ(patched_rd.arenas().size(), base_rd.arenas().size());
  for (size_t i = 0; i < base_rd.arenas().size(); ++i) {
    const auto& ba = base_rd.arenas()[i];
    const auto& pa = patched_rd.arenas()[i];
    if (ba.layer_start < cfg.num_hidden_layers) {
      ASSERT_EQ(pa.byte_size, ba.byte_size);
      ASSERT_EQ(pa.crc32c, ba.crc32c);
      const auto b_bytes = read_file_slice(base_path, ba.file_offset, ba.byte_size);
      const auto p_bytes = read_file_slice(patched_path, pa.file_offset, pa.byte_size);
      ASSERT_TRUE(b_bytes == p_bytes);
    } else {
      // MTP arena CRC must have changed!
      ASSERT_TRUE(pa.crc32c != ba.crc32c);
    }
  }

  // Verify updated MTP tensor values
  std::vector<float> new_enorm(64, 0.0f);
  ASSERT_TRUE(patched_rd.read_tensor("blk.2.nextn.enorm.weight", new_enorm.data(), 64 * 4).ok());
  // HF safetensors zero-centered nextn.enorm gets the 1+w fold (3.0 -> 4.0).
  ASSERT_NEAR(new_enorm[0], 4.0f, 1e-5f);

  const auto* mp_desc = patched_rd.find_tensor("blk.2.nextn.eh_proj.weight");
  ASSERT_TRUE(mp_desc != nullptr);
  ASSERT_EQ(mp_desc->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::W8_XE));
  std::vector<uint8_t> mp_raw(static_cast<size_t>(mp_desc->byte_size));
  ASSERT_TRUE(
      patched_rd.read_tensor("blk.2.nextn.eh_proj.weight", mp_raw.data(), mp_raw.size()).ok());
  std::vector<float> mp_f32;
  ASSERT_TRUE(
      arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W8_XE, 32, 64, 128, mp_raw.data(), mp_f32)
          .ok());
  ASSERT_NEAR(mp_f32[0], 2.0f, 0.05f);

  // 4. Verify mismatched architecture/dims returns clean INVALID_ARGUMENT
  {
    std::ofstream cf(bad_st_dir / "config.json");
    cf << R"({"text_config":{"num_hidden_layers":2,"hidden_size":128,"vocab_size":64}})";
    std::vector<StTensorWrite> ts;
    ts.push_back({"mtp.pre_fc_norm_embedding.weight", "F32", {128},
                  floats_to_bytes(std::vector<float>(128, 1.0f))});
    write_safetensors_file(bad_st_dir / "model.safetensors", ts);
  }
  arcjet::pack::PatchMtpOptions bad_opts;
  bad_opts.existing_arcjet_path = base_path.string();
  bad_opts.mtp_source_path = bad_st_dir.string();
  bad_opts.output_arcjet_path = (dir / "bad_out.arcjet").string();
  auto bad_res = arcjet::pack::patch_mtp_checkpoint(bad_opts, log);
  ASSERT_TRUE(!bad_res.ok());
  ASSERT_EQ(static_cast<int>(bad_res.error()),
            static_cast<int>(arcjet::ErrorCode::INVALID_ARGUMENT));

  // 5. Verify GGUF --mtp-source also patches blk.2.* cleanly while preserving backbone verbatim
  const auto mtp_gguf = dir / "mtp_src.gguf";
  const auto patched_gguf_out = dir / "patched_from_gguf.arcjet";
  {
    std::vector<uint8_t> out;
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    write_u32(out, 3);   // version 3
    write_u64(out, 1);   // n_tensors
    write_u64(out, 7);   // n_kv
    write_kv_str(out, "general.architecture", "qwen4exp");
    write_kv_u32(out, "qwen4exp.block_count", 2);
    write_kv_u32(out, "qwen4exp.embedding_length", 64);
    write_kv_u32(out, "qwen4exp.vocab_size", 64);
    write_kv_u32(out, "qwen4exp.expert_count", 2);
    write_kv_u32(out, "qwen4exp.expert_feed_forward_length", 32);
    write_kv_u32(out, "qwen4exp.expert_shared_feed_forward_length", 32);
    // Tensor: blk.2.nextn.enorm.weight F32 [64]
    write_gguf_str(out, "blk.2.nextn.enorm.weight");
    write_u32(out, 1);
    write_u64(out, 64);
    write_u32(out, 0);  // F32
    write_u64(out, 0);  // offset
    while (out.size() % 32 != 0) out.push_back(0);
    const auto payload = floats_to_bytes(std::vector<float>(64, 7.5f));
    out.insert(out.end(), payload.begin(), payload.end());
    std::ofstream gfs(mtp_gguf, std::ios::binary);
    gfs.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
  }
  arcjet::pack::PatchMtpOptions gopts;
  gopts.existing_arcjet_path = base_path.string();
  gopts.mtp_source_path = mtp_gguf.string();
  gopts.output_arcjet_path = patched_gguf_out.string();
  auto gres = arcjet::pack::patch_mtp_checkpoint(gopts, log);
  if (!gres.ok()) {
    std::fprintf(stderr, "GGUF patch_mtp_checkpoint failed: %s\n", gres.message().c_str());
  }
  ASSERT_TRUE(gres.ok());
  arcjet::pack::ArcjetReader grd;
  ASSERT_TRUE(grd.open(patched_gguf_out.string()).ok());
  ASSERT_TRUE(grd.verify_payloads(true).ok());
  std::vector<float> gguf_enorm(64, 0.0f);
  ASSERT_TRUE(grd.read_tensor("blk.2.nextn.enorm.weight", gguf_enorm.data(), 64 * 4).ok());
  ASSERT_NEAR(gguf_enorm[0], 7.5f, 1e-5f);
  // Backbone arenas still byte-identical!
  ASSERT_EQ(grd.arenas()[0].crc32c, base_rd.arenas()[0].crc32c);
  ASSERT_EQ(grd.arenas()[1].crc32c, base_rd.arenas()[1].crc32c);
}

ARCJET_TEST(awq_mse_imatrix_hadamard_w4_g128_and_fp16_router_hc) {
  // 1. Verify header_flags::kHadamardW4
  ASSERT_EQ(arcjet::header_flags::kHadamardW4, (1u << 5));

  // 2. Verify 32-point orthonormal FWHT is self-inverse and preserves L2 norm
  std::vector<float> v(32);
  float norm_before = 0.0f;
  for (int i = 0; i < 32; ++i) {
    v[i] = std::sin(static_cast<float>(i) * 0.37f) + (i == 7 ? 5.0f : 0.0f);
    norm_before += v[i] * v[i];
  }
  std::vector<float> orig = v;
  arcjet::pack::fwht32_inplace(v.data());
  float norm_after = 0.0f;
  for (float x : v) norm_after += x * x;
  ASSERT_NEAR(norm_after, norm_before, 1e-4f);
  arcjet::pack::fwht32_inplace(v.data());
  for (int i = 0; i < 32; ++i) {
    ASSERT_NEAR(v[i], orig[i], 1e-5f);
  }

  // 3. Verify AWQ MSE clipping reduces MSE vs naive absmax on outlier-heavy W4_XE(g128)
  constexpr uint64_t N = 16;
  constexpr uint64_t K = 128;
  std::vector<float> W(N * K);
  for (uint64_t r = 0; r < N; ++r) {
    for (uint64_t c = 0; c < K; ++c) {
      // Mostly small values in [-0.5, 0.5] plus one strong outlier per row
      float val = 0.35f * std::sin(static_cast<float>(r * 13 + c) * 0.21f);
      if (c == 0) val = 3.5f;
      W[r * K + c] = val;
    }
  }
  std::vector<uint8_t> naive_buf, mse_buf;
  ASSERT_TRUE(
      arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W4_XE, 128, N, K, W.data(), naive_buf)
          .ok());
  arcjet::pack::QuantizeOptions qopts{};
  qopts.awq_mse = true;
  ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W4_XE, 128, N, K, W.data(),
                                               mse_buf, qopts)
                  .ok());
  std::vector<float> naive_deq, mse_deq;
  ASSERT_TRUE(
      arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 128, N, K, naive_buf.data(),
                                      naive_deq)
          .ok());
  ASSERT_TRUE(
      arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 128, N, K, mse_buf.data(),
                                      mse_deq)
          .ok());
  double naive_mse = 0.0, opt_mse = 0.0;
  for (size_t i = 0; i < W.size(); ++i) {
    const double e0 = static_cast<double>(W[i] - naive_deq[i]);
    const double e1 = static_cast<double>(W[i] - mse_deq[i]);
    naive_mse += e0 * e0;
    opt_mse += e1 * e1;
  }
  ASSERT_TRUE(opt_mse < naive_mse);

  // 4. Verify Hadamard W4_XE(g128) round-trip + inverse FWHT reduces outlier error dramatically
  arcjet::pack::QuantizeOptions hopts{};
  hopts.hadamard_w4 = true;
  hopts.awq_mse = true;
  std::vector<uint8_t> had_buf;
  ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W4_XE, 128, N, K, W.data(),
                                               had_buf, hopts)
                  .ok());
  std::vector<float> had_deq;
  ASSERT_TRUE(
      arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 128, N, K, had_buf.data(),
                                      had_deq)
          .ok());
  // Apply inverse FWHT per 32-element block to recover original weight space
  arcjet::pack::apply_block32_hadamard(had_deq.data(), N, K);
  double had_mse = 0.0;
  for (size_t i = 0; i < W.size(); ++i) {
    const double e = static_cast<double>(W[i] - had_deq[i]);
    had_mse += e * e;
  }
  ASSERT_TRUE(had_mse < naive_mse * 0.5);

  // 5. Verify --fp16-router-hc and --hadamard-w4 flags in pack_checkpoint
  const auto st_dir = temp_dir("fp16_rhc_st");
  const auto out_dir = temp_dir("fp16_rhc_out");
  {
    std::ofstream cf(st_dir / "config.json");
    cf << R"({"text_config":{"num_hidden_layers":1,"hidden_size":128,"vocab_size":64,"hc_count":4,"hc_lowrank":32,"num_experts":8,"moe_intermediate_size":64}})";
    std::vector<StTensorWrite> ts;
    ts.push_back({"model.layers.0.mlp.gate.weight", "F32", {8, 128},
                  floats_to_bytes(std::vector<float>(8 * 128, 0.25f))});
    ts.push_back({"model.layers.0.hc_attn.down_inject.weight", "F32", {36, 512},
                  floats_to_bytes(std::vector<float>(36 * 512, 0.1f))});
    ts.push_back({"model.layers.0.hc_attn.up.weight", "F32", {512, 32},
                  floats_to_bytes(std::vector<float>(512 * 32, 0.1f))});
    ts.push_back({"model.layers.0.hc_attn.norm.weight", "F32", {512},
                  floats_to_bytes(std::vector<float>(512, 0.0f))});
    ts.push_back({"model.layers.0.self_attn.q_proj.weight", "F32", {128, 128},
                  floats_to_bytes(std::vector<float>(128 * 128, 0.5f))});
    write_safetensors_file(st_dir / "model.safetensors", ts);
  }
  arcjet::pack::PackOptions opts;
  opts.input_path = st_dir.string();
  opts.output_dir = out_dir.string();
  opts.output_stem = "v14-g128";
  opts.profile = arcjet::pack::PackProfile::NATIVE_W4;
  opts.group_size = 128;
  opts.awq_mse = true;
  opts.hadamard_w4 = true;
  opts.fp16_router_hc = true;
  opts.pack_engram = false;
  std::ostringstream log;
  auto rep = arcjet::pack::pack_checkpoint(opts, log);
  ASSERT_TRUE(rep.ok());

  arcjet::pack::ArcjetReader rd;
  ASSERT_TRUE(rd.open(rep.value().arcjet_path).ok());
  ASSERT_TRUE(rd.verify_payloads(true).ok());
  ASSERT_TRUE((rd.header().flags & arcjet::header_flags::kHadamardW4) != 0);

  const auto* router = rd.find_tensor("blk.0.ffn_gate_inp.weight");
  ASSERT_TRUE(router != nullptr);
  ASSERT_EQ(router->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::FP16_XE));
  const auto* hc_di = rd.find_tensor("blk.0.hc_attn_down_inject.weight");
  ASSERT_TRUE(hc_di != nullptr);
  ASSERT_EQ(hc_di->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::FP16_XE));
  const auto* hc_up = rd.find_tensor("blk.0.hc_attn_up.weight");
  ASSERT_TRUE(hc_up != nullptr);
  ASSERT_EQ(hc_up->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::FP16_XE));
  const auto* hc_norm = rd.find_tensor("blk.0.hc_attn_norm.weight");
  ASSERT_TRUE(hc_norm != nullptr);
  ASSERT_EQ(hc_norm->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::FP32));
  const auto* attn_q = rd.find_tensor("blk.0.attn_q.weight");
  ASSERT_TRUE(attn_q != nullptr);
  ASSERT_EQ(attn_q->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::W4_XE));
  ASSERT_EQ(attn_q->quant_group_size, 128u);
}

ARCJET_TEST(fp8_engram_pack_and_3d_per_expert_scalar_scales) {
  const auto dir = temp_dir("fp8_engram_3d");
  const auto out_dir = temp_dir("fp8_engram_3d_out");

  {
    std::ofstream cfg(dir / "config.json");
    cfg << R"({"text_config":{"num_hidden_layers":1,"hidden_size":64,"vocab_size":64,"num_experts":2,"moe_intermediate_size":64,"shared_expert_intermediate_size":64}})";
  }

  std::vector<StTensorWrite> ts;
  // FP8 Engram shard [4, 128] + [4, 1] .weight_scale alias (must NOT be pushed to engram_shards!)
  std::vector<uint8_t> eng(4 * 128, encode_fp8_e4m3fn_exact(1.0f));
  std::vector<float> eng_sc = {0.5f, 1.0f, 1.5f, 2.0f};
  ts.push_back({"model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight", "F8_E4M3",
                {4, 128}, eng});
  ts.push_back({"model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight_scale", "F32",
                {4, 1}, floats_to_bytes(eng_sc)});

  // 3D FP8 [2, 64, 64] with 1D [2] and 2D [2, 1] per-expert scalar scales
  std::vector<uint8_t> exp3d(2 * 64 * 64, encode_fp8_e4m3fn_exact(1.0f));
  ts.push_back({"model.layers.0.mlp.experts.gate_proj", "F8_E4M3", {2, 64, 64}, exp3d});
  ts.push_back({"model.layers.0.mlp.experts.gate_proj_scale_inv", "F32", {2},
                floats_to_bytes({0.25f, 1.75f})});
  ts.push_back({"model.layers.0.mlp.experts.up_proj", "F8_E4M3", {2, 64, 64}, exp3d});
  ts.push_back({"model.layers.0.mlp.experts.up_proj_scale_inv", "F32", {2, 1},
                floats_to_bytes({0.5f, 2.5f})});

  write_safetensors_file(dir / "model.safetensors", ts);

  // Verify 3D FP8 per-expert scalar dequantization directly
  arcjet::pack::SafetensorsReader sr;
  ASSERT_TRUE(sr.open(dir.string()).ok());
  auto g3d = sr.read_tensor_as_f32("model.layers.0.mlp.experts.gate_proj");
  ASSERT_TRUE(g3d.ok());
  ASSERT_NEAR(g3d.value()[0], 0.25f, 1e-5f);
  ASSERT_NEAR(g3d.value()[64 * 64], 1.75f, 1e-5f);
  auto u3d = sr.read_tensor_as_f32("model.layers.0.mlp.experts.up_proj");
  ASSERT_TRUE(u3d.ok());
  ASSERT_NEAR(u3d.value()[0], 0.5f, 1e-5f);
  ASSERT_NEAR(u3d.value()[64 * 64], 2.5f, 1e-5f);

  // Pack with pack_engram = true -> zero heap over-read, valid .arcjet-engram!
  arcjet::pack::PackOptions opts;
  opts.input_path = dir.string();
  opts.output_dir = out_dir.string();
  opts.output_stem = "fp8-eng";
  opts.profile = arcjet::pack::PackProfile::NATIVE_W8;
  opts.pack_engram = true;
  opts.engram_dtype = arcjet::ArcjetDType::Q8_0;
  opts.engram_dtype_explicit = true;
  std::ostringstream log;
  auto rep = arcjet::pack::pack_checkpoint(opts, log);
  ASSERT_TRUE(rep.ok());
  ASSERT_TRUE(!rep.value().engram_path.empty());

  arcjet::pack::EngramReader er;
  ASSERT_TRUE(er.open(rep.value().engram_path).ok());
  ASSERT_TRUE(er.verify_data_sha256().ok());
  ASSERT_EQ(er.header().num_rows, 4u);
  std::vector<uint8_t> raw_rows(4 * er.header().row_byte_stride);
  ASSERT_TRUE(er.read_rows(0, 4, raw_rows.data(), raw_rows.size()).ok());
  std::vector<float> f32_rows;
  ASSERT_TRUE(
      arcjet::pack::dequant_engram_rows_f32(arcjet::ArcjetDType::Q8_0, 4, raw_rows.data(), f32_rows)
          .ok());
  ASSERT_NEAR(f32_rows[0 * 128 + 0], 0.5f, 0.05f);
  ASSERT_NEAR(f32_rows[1 * 128 + 0], 1.0f, 0.05f);
  ASSERT_NEAR(f32_rows[2 * 128 + 0], 1.5f, 0.05f);
  ASSERT_NEAR(f32_rows[3 * 128 + 0], 2.0f, 0.05f);
}

ARCJET_TEST(patch_mtp_shexp_gate_2d_to_1d_and_no_prior_mtp_fp32_fallback) {
  const auto dir = temp_dir("patch_mtp_shexp");
  const auto base_with_mtp = dir / "base_with_mtp.arcjet";
  const auto base_no_mtp = dir / "base_no_mtp.arcjet";
  const auto mtp_st_dir = dir / "mtp_st";
  fs::create_directories(mtp_st_dir);

  arcjet::ArcjetModelConfig cfg{};
  cfg.arch_id = arcjet::Qwen4Config::arch_id;
  cfg.num_hidden_layers = 2;
  cfg.hidden_size = 64;
  cfg.vocab_size = 64;
  cfg.qsa_num_attention_heads = 2;
  cfg.qsa_num_kv_heads = 1;
  cfg.qsa_head_dim = 32;
  cfg.hc_count = 4;
  cfg.hc_lowrank = 32;
  cfg.num_experts = 2;
  cfg.moe_intermediate_size = 32;
  cfg.shared_expert_intermediate_size = 32;
  cfg.mtp_num_hidden_layers = 1;

  auto build_base = [&](const fs::path& p, bool with_mtp) {
    arcjet::pack::ArcjetWriter w(16ULL * 1024 * 1024);
    const std::array<uint8_t, 32> fp{};
    const uint32_t flags = arcjet::header_flags::kLocalityOrdered |
                           (with_mtp ? arcjet::header_flags::kHasMtp : 0u);
    ASSERT_TRUE(w.open(p.string(), cfg, flags, fp).ok());
    std::vector<uint8_t> w8;
    ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(
                    arcjet::ArcjetDType::W8_XE, 32, 64, 64,
                    std::vector<float>(64 * 64, 0.5f).data(), w8)
                    .ok());
    arcjet::pack::PlannedTensorInput p0{};
    p0.name = "blk.0.attn_q.weight";
    p0.dtype = arcjet::ArcjetDType::W8_XE;
    p0.layout = arcjet::ArcjetLayout::XE_VNNI4;
    p0.ndim = 2;
    p0.quant_group_size = 32;
    p0.shape = {64, 64, 0, 0};
    p0.byte_size = w8.size();
    p0.group_kind = 1;
    p0.layer_idx = 0;
    const uint32_t t0 = w.add_tensor_plan(p0).value();

    uint32_t t_sg = 0;
    if (with_mtp) {
      arcjet::pack::PlannedTensorInput psg{};
      psg.name = "blk.2.ffn_gate_inp_shexp.weight";
      psg.dtype = arcjet::ArcjetDType::FP32;
      psg.layout = arcjet::ArcjetLayout::ROW_MAJOR;
      psg.ndim = 1;
      psg.shape = {64, 0, 0, 0};
      psg.byte_size = 64 * 4;
      psg.group_kind = 3;
      psg.layer_idx = 2;
      t_sg = w.add_tensor_plan(psg).value();
    }
    ASSERT_TRUE(w.begin_arenas().ok());
    ASSERT_TRUE(w.write_tensor(t0, w8.data(), w8.size()).ok());
    if (with_mtp) {
      std::vector<float> old_sg(64, 1.0f);
      ASSERT_TRUE(w.write_tensor(t_sg, old_sg.data(), old_sg.size() * 4).ok());
    }
    ASSERT_TRUE(w.finalize().ok());
  };

  build_base(base_with_mtp, true);
  build_base(base_no_mtp, false);

  // HF safetensors MTP source storing shared_expert_gate.weight as 2D [1, 64]
  {
    std::ofstream cf(mtp_st_dir / "config.json");
    cf << R"({"text_config":{"num_hidden_layers":2,"hidden_size":64,"vocab_size":64,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":32,"hc_count":4,"hc_lowrank":32,"num_experts":2,"moe_intermediate_size":32,"shared_expert_intermediate_size":32}})";
    std::vector<StTensorWrite> ts;
    ts.push_back({"mtp.layers.0.mlp.shared_expert_gate.weight", "F32", {1, 64},
                  floats_to_bytes(std::vector<float>(64, 4.25f))});
    write_safetensors_file(mtp_st_dir / "model.safetensors", ts);
  }

  std::ostringstream log;
  for (const auto& [in_p, out_name] : std::vector<std::pair<fs::path, std::string>>{
           {base_with_mtp, "out_with.arcjet"}, {base_no_mtp, "out_without.arcjet"}}) {
    arcjet::pack::PatchMtpOptions po{};
    po.existing_arcjet_path = in_p.string();
    po.mtp_source_path = (mtp_st_dir / "model.safetensors").string();
    po.output_arcjet_path = (dir / out_name).string();
    auto pr = arcjet::pack::patch_mtp_checkpoint(po, log);
    ASSERT_TRUE(pr.ok());

    arcjet::pack::ArcjetReader rd;
    ASSERT_TRUE(rd.open(po.output_arcjet_path).ok());
    ASSERT_TRUE(rd.verify_payloads(true).ok());
    const auto* td = rd.find_tensor("blk.2.ffn_gate_inp_shexp.weight");
    ASSERT_TRUE(td != nullptr);
    ASSERT_EQ(td->ndim, 1u);
    ASSERT_EQ(td->shape[0], 64u);
    ASSERT_EQ(td->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::FP32));
    std::vector<float> got(64, 0.0f);
    ASSERT_TRUE(rd.read_tensor("blk.2.ffn_gate_inp_shexp.weight", got.data(), 64 * 4).ok());
    ASSERT_NEAR(got[0], 4.25f, 1e-5f);
  }
}

ARCJET_TEST(calib_imatrix_json_multiline_text_and_mse_weighting) {
  const auto dir = temp_dir("imatrix_test");
  const auto st_dir = dir / "st";
  const auto out_dir = dir / "out";
  fs::create_directories(st_dir);

  // Build synthetic 1-layer safetensors with outlier-heavy weights
  {
    std::ofstream cf(st_dir / "config.json");
    cf << R"({"text_config":{"num_hidden_layers":1,"hidden_size":128,"vocab_size":64}})";
    std::vector<float> w(16 * 128, 0.25f);
    for (size_t r = 0; r < 16; ++r) {
      w[r * 128 + 0] = 4.0f;  // Strong outlier in col 0
    }
    std::vector<StTensorWrite> ts;
    ts.push_back({"model.layers.0.self_attn.q_proj.weight", "F32", {16, 128}, floats_to_bytes(w)});
    ts.push_back({"model.layers.0.self_attn.k_proj.weight", "F32", {16, 128}, floats_to_bytes(w)});
    write_safetensors_file(st_dir / "model.safetensors", ts);
  }

  // 1. Multi-line JSON imatrix with two tensors: heavy weight on col 0 for q_proj
  const auto json_imat = dir / "imatrix.json";
  {
    std::ofstream jf(json_imat);
    jf << "{\n  \"blk.0.attn_q.weight\": [\n    10000.0";
    for (int i = 1; i < 128; ++i) jf << ", 1.0";
    jf << "\n  ],\n  \"blk.0.attn_k.weight\": [";
    for (int i = 0; i < 128; ++i) jf << (i ? ", " : "") << "1.0";
    jf << "]\n}\n";
  }

  arcjet::pack::PackOptions opts;
  opts.input_path = st_dir.string();
  opts.output_dir = out_dir.string();
  opts.output_stem = "imat-json";
  opts.profile = arcjet::pack::PackProfile::NATIVE_W4;
  opts.group_size = 128;
  opts.awq_mse = true;
  opts.calib_imatrix_path = json_imat.string();
  opts.pack_engram = false;
  std::ostringstream log;
  auto rep = arcjet::pack::pack_checkpoint(opts, log);
  ASSERT_TRUE(rep.ok());

  // Verify q_proj (col-0 importance=10000) preserves col-0 outlier MUCH better than k_proj (uniform)
  arcjet::pack::ArcjetReader rd;
  ASSERT_TRUE(rd.open(rep.value().arcjet_path).ok());
  const auto* qd = rd.find_tensor("blk.0.attn_q.weight");
  const auto* kd = rd.find_tensor("blk.0.attn_k.weight");
  ASSERT_TRUE(qd != nullptr && kd != nullptr);
  std::vector<uint8_t> qb(static_cast<size_t>(qd->byte_size)), kb(static_cast<size_t>(kd->byte_size));
  ASSERT_TRUE(rd.read_tensor("blk.0.attn_q.weight", qb.data(), qb.size()).ok());
  ASSERT_TRUE(rd.read_tensor("blk.0.attn_k.weight", kb.data(), kb.size()).ok());
  std::vector<float> qf, kf;
  ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 128, 16, 128, qb.data(), qf).ok());
  ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 128, 16, 128, kb.data(), kf).ok());
  ASSERT_TRUE(std::fabs(qf[0] - 4.0f) < std::fabs(kf[0] - 4.0f));

  // 2. Malformed JSON imatrix must return an explicit error (not silent empty Ok)
  const auto bad_json = dir / "bad.json";
  {
    std::ofstream bf(bad_json);
    bf << "{ \"blk.0.attn_q.weight\": [1.0, bad_num] }";
  }
  opts.output_stem = "imat-bad";
  opts.calib_imatrix_path = bad_json.string();
  auto bad_rep = arcjet::pack::pack_checkpoint(opts, log);
  ASSERT_TRUE(!bad_rep.ok());
}


// Ticket 05 (v15): W4_XE g128 AWQ pack (no Hadamard) with W8 layers kept at g32.
ARCJET_TEST(t05_w4_g128_awq_keeps_w8_g32_and_roundtrips) {
  const auto st_dir = temp_dir("t05_g128_st");
  const auto out32 = temp_dir("t05_g128_out32");
  const auto out128 = temp_dir("t05_g128_out128");
  std::vector<float> qsrc(128 * 128);
  for (int r = 0; r < 128; ++r) {
    for (int c = 0; c < 128; ++c) {
      float v = 0.35f * std::sin(static_cast<float>(r * 13 + c) * 0.21f);
      if (c == 0) v = 3.5f;
      qsrc[static_cast<size_t>(r) * 128 + c] = v;
    }
  }
  {
    std::ofstream cf(st_dir / "config.json");
    cf << R"({"text_config":{"num_hidden_layers":1,"hidden_size":128,"vocab_size":64,"hc_count":4,"hc_lowrank":32,"num_experts":8,"moe_intermediate_size":64}})";
    std::vector<StTensorWrite> ts;
    ts.push_back({"model.layers.0.self_attn.q_proj.weight", "F32", {128, 128},
                  floats_to_bytes(qsrc)});
    ts.push_back({"model.layers.0.hc_attn.down_inject.weight", "F32", {36, 512},
                  floats_to_bytes(std::vector<float>(36 * 512, 0.1f))});
    ts.push_back({"model.embed_tokens.weight", "F32", {64, 128},
                  floats_to_bytes(std::vector<float>(64 * 128, 0.25f))});
    ts.push_back({"model.lm_head.weight", "F32", {64, 128},
                  floats_to_bytes(std::vector<float>(64 * 128, 0.05f))});
    write_safetensors_file(st_dir / "model.safetensors", ts);
  }

  arcjet::pack::PackOptions base;
  base.input_path = st_dir.string();
  base.output_dir = out32.string();
  base.output_stem = "t05-g32";
  base.profile = arcjet::pack::PackProfile::NATIVE_W4;
  base.group_size = 32;
  base.pack_engram = false;
  std::ostringstream log;
  auto r32 = arcjet::pack::pack_checkpoint(base, log);
  ASSERT_TRUE(r32.ok());

  arcjet::pack::PackOptions g128 = base;
  g128.output_dir = out128.string();
  g128.output_stem = "t05-g128-awq";
  g128.group_size = 128;
  g128.w8_group_size = 32;
  g128.awq_mse = true;
  g128.hadamard_w4 = false;
  g128.fp16_router_hc = false;
  auto r128 = arcjet::pack::pack_checkpoint(g128, log);
  ASSERT_TRUE(r128.ok());

  arcjet::pack::ArcjetReader rd32;
  arcjet::pack::ArcjetReader rd128;
  ASSERT_TRUE(rd32.open(r32.value().arcjet_path).ok());
  ASSERT_TRUE(rd128.open(r128.value().arcjet_path).ok());
  ASSERT_TRUE(rd32.verify_payloads(true).ok());
  ASSERT_TRUE(rd128.verify_payloads(true).ok());

  // T05 packs W4 g128 WITHOUT Hadamard rotation.
  ASSERT_EQ((rd128.header().flags & arcjet::header_flags::kHadamardW4), 0u);
  ASSERT_EQ((rd32.header().flags & arcjet::header_flags::kHadamardW4), 0u);

  const auto* q32 = rd32.find_tensor("blk.0.attn_q.weight");
  const auto* q128 = rd128.find_tensor("blk.0.attn_q.weight");
  ASSERT_TRUE(q32 != nullptr && q128 != nullptr);
  ASSERT_EQ(q32->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::W4_XE));
  ASSERT_EQ(q128->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::W4_XE));
  ASSERT_EQ(q32->quant_group_size, 32u);
  ASSERT_EQ(q128->quant_group_size, 128u);
  ASSERT_EQ(q32->byte_size,
            arcjet::pack::xe_packed_matrix_bytes(arcjet::ArcjetDType::W4_XE, 128, 128, 32, 1));
  ASSERT_EQ(q128->byte_size,
            arcjet::pack::xe_packed_matrix_bytes(arcjet::ArcjetDType::W4_XE, 128, 128, 128, 1));
  ASSERT_TRUE(q128->byte_size < q32->byte_size);

  // W8 lm_head / shared / HC layers stay W8_XE g32 and are byte-identical to the g32 baseline.
  const char* w8_names[] = {"blk.0.hc_attn_down_inject.weight", "token_embd.weight",
                            "output.weight"};
  for (const char* nm : w8_names) {
    const auto* t32 = rd32.find_tensor(nm);
    const auto* t128 = rd128.find_tensor(nm);
    ASSERT_TRUE(t32 != nullptr && t128 != nullptr);
    ASSERT_EQ(t128->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::W8_XE));
    ASSERT_EQ(t128->quant_group_size, 32u);
    ASSERT_EQ(t32->quant_group_size, 32u);
    ASSERT_EQ(t128->byte_size, t32->byte_size);
    std::vector<uint8_t> b32(static_cast<size_t>(t32->byte_size));
    std::vector<uint8_t> b128(static_cast<size_t>(t128->byte_size));
    ASSERT_TRUE(rd32.read_tensor(nm, b32.data(), b32.size()).ok());
    ASSERT_TRUE(rd128.read_tensor(nm, b128.data(), b128.size()).ok());
    ASSERT_TRUE(b32 == b128);
  }

  // g128 AWQ/MSE dequantizes the outlier-heavy W4 matrix closer than naive g128 absmax.
  std::vector<uint8_t> q128_raw(static_cast<size_t>(q128->byte_size));
  ASSERT_TRUE(rd128.read_tensor("blk.0.attn_q.weight", q128_raw.data(), q128_raw.size()).ok());
  std::vector<float> q128_deq;
  ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 128, 128, 128,
                                              q128_raw.data(), q128_deq)
                  .ok());
  std::vector<uint8_t> naive128;
  ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W4_XE, 128, 128, 128,
                                               qsrc.data(), naive128, arcjet::pack::QuantizeOptions{})
                  .ok());
  std::vector<float> naive_deq;
  ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 128, 128, 128,
                                              naive128.data(), naive_deq)
                  .ok());
  double mse_awq = 0.0, mse_naive = 0.0;
  for (size_t i = 0; i < qsrc.size(); ++i) {
    ASSERT_TRUE(std::isfinite(q128_deq[i]));
    const double ea = static_cast<double>(qsrc[i] - q128_deq[i]);
    const double en = static_cast<double>(qsrc[i] - naive_deq[i]);
    mse_awq += ea * ea;
    mse_naive += en * en;
  }
  ASSERT_TRUE(mse_awq < mse_naive);
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
