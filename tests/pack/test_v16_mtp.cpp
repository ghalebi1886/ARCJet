#include "arcjet/checksum.h"
#include "arcjet/format.h"
#include "arcjet/format_io.h"
#include "arcjet/packer.h"
#include "arcjet/repack_xe.h"
#include "arcjet/safetensors_reader.h"
#include "arcjet/talus_mtp.h"
#include "test_harness.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;

fs::path temp_dir(const char* sub) {
  auto dir = fs::temp_directory_path() / "arcjet_v16_mtp_tests" / sub;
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

std::vector<uint8_t> read_file_slice(const fs::path& p, uint64_t off, uint64_t len) {
  std::ifstream ifs(p, std::ios::binary);
  ifs.seekg(static_cast<std::streamoff>(off));
  std::vector<uint8_t> buf(static_cast<size_t>(len));
  ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(len));
  return buf;
}

// Q8_0 encoder with fp16 scale = 1.0 and int8 values for synthetic Talus fixtures.
std::vector<uint8_t> encode_q8_0_const(uint64_t rows, uint64_t cols, float v) {
  if (cols % 32 != 0) return {};
  const int8_t q = static_cast<int8_t>(std::lrintf(v));
  std::vector<uint8_t> out(static_cast<size_t>(rows * (cols / 32) * 34), 0);
  size_t off = 0;
  const uint16_t one_h = arcjet::pack::f32_to_fp16(1.0f);
  for (uint64_t r = 0; r < rows; ++r) {
    for (uint64_t b = 0; b < cols / 32; ++b) {
      std::memcpy(out.data() + off, &one_h, 2);
      off += 2;
      std::memset(out.data() + off, static_cast<int>(q), 32);
      off += 32;
    }
  }
  return out;
}

std::vector<uint8_t> make_w8(uint64_t r, uint64_t c, float v) {
  std::vector<uint8_t> out;
  std::vector<float> f(static_cast<size_t>(r * c), v);
  auto res = arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W8_XE, 32, r, c, f.data(), out);
  if (!res.ok()) return {};
  return out;
}

std::vector<uint8_t> make_w4(uint64_t r, uint64_t c, float v) {
  std::vector<uint8_t> out;
  std::vector<float> f(static_cast<size_t>(r * c), v);
  auto res = arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W4_XE, 32, r, c, f.data(), out);
  if (!res.ok()) return {};
  return out;
}

arcjet::ArcjetModelConfig make_test_cfg() {
  arcjet::ArcjetModelConfig cfg{};
  cfg.arch_id = arcjet::Qwen4Config::arch_id;
  cfg.num_hidden_layers = 2;
  cfg.hidden_size = 64;
  cfg.vocab_size = 64;
  cfg.full_attention_interval = 1;
  cfg.hc_count = 4;
  cfg.hc_lowrank = 32;
  cfg.qsa_num_attention_heads = 2;
  cfg.qsa_num_kv_heads = 1;
  cfg.qsa_head_dim = 32;
  cfg.num_experts = 2;
  cfg.num_experts_per_tok = 1;
  cfg.moe_intermediate_size = 32;
  cfg.shared_expert_intermediate_size = 32;
  cfg.mtp_num_hidden_layers = 1;
  return cfg;
}

// Builds a synthetic base .arcjet with 2 backbone layers + MTP blk.2 (dense + routed experts).
void build_base_arcjet(const fs::path& base_path, bool with_mtp_experts = true) {
  const auto cfg = make_test_cfg();
  arcjet::pack::ArcjetWriter w(32ULL * 1024 * 1024);
  const std::array<uint8_t, 32> fp{};
  const uint32_t flags = arcjet::header_flags::kLocalityOrdered |
                         arcjet::header_flags::kMoeExpertInterleaved |
                         arcjet::header_flags::kHasMtp;
  auto r = w.open(base_path.string(), cfg, flags, fp);
  ASSERT_TRUE(r.ok());

  auto w8_64 = make_w8(64, 64, 0.25f);
  auto w8_128 = make_w8(64, 128, 0.25f);
  auto w8_36x256 = make_w8(36, 256, 0.25f);
  auto w8_512x64 = make_w8(512, 64, 0.25f);
  auto w8_128x64 = make_w8(128, 64, 0.25f);
  auto w8_2x64 = make_w8(2, 64, 0.1f);
  auto w8_64x32 = make_w8(64, 32, 0.25f);
  auto f32_64 = std::vector<float>(64, 1.0f);
  auto f32_router = std::vector<float>(2 * 64, 0.1f);

  auto add = [&](const std::string& nm, arcjet::ArcjetDType dt, arcjet::ArcjetLayout lay,
                 uint8_t ndim, uint16_t gs, std::array<uint64_t, 4> sh, uint64_t bytes,
                 uint8_t gk, uint16_t lid, uint16_t eo, uint32_t ig) -> uint32_t {
    arcjet::pack::PlannedTensorInput p{};
    p.name = nm;
    p.dtype = dt;
    p.layout = lay;
    p.ndim = ndim;
    p.quant_group_size = gs;
    p.shape = sh;
    p.byte_size = bytes;
    p.group_kind = gk;
    p.layer_idx = lid;
    p.exec_order = eo;
    p.interleave_group = ig;
    auto t = w.add_tensor_plan(p);
    ASSERT_TRUE(t.ok());
    return t.value();
  };

  const uint32_t t_emb = add("token_embd.weight", arcjet::ArcjetDType::W8_XE,
                             arcjet::ArcjetLayout::XE_VNNI4, 2, 32, {64, 64, 0, 0},
                             w8_64.size(), 0, 0, 0, 0);
  const uint32_t t_out = add("output.weight", arcjet::ArcjetDType::W8_XE,
                             arcjet::ArcjetLayout::XE_VNNI4, 2, 32, {64, 64, 0, 0},
                             w8_64.size(), 0, 0, 20, 0);
  const uint32_t t_b0q = add("blk.0.attn_q.weight", arcjet::ArcjetDType::W8_XE,
                             arcjet::ArcjetLayout::XE_VNNI4, 2, 32, {64, 64, 0, 0},
                             w8_64.size(), 1, 0, 40, 0);
  const uint32_t t_b0r = add("blk.0.ffn_gate_inp.weight", arcjet::ArcjetDType::FP32,
                             arcjet::ArcjetLayout::ROW_MAJOR, 2, 0, {2, 64, 0, 0},
                             f32_router.size() * 4, 1, 0, 60, 0);
  const uint32_t t_b0hc = add("blk.0.hc_attn_down_inject.weight", arcjet::ArcjetDType::W8_XE,
                              arcjet::ArcjetLayout::XE_VNNI4, 2, 32, {36, 256, 0, 0},
                              w8_36x256.size(), 1, 0, 11, 0);
  const uint32_t t_b1q = add("blk.1.attn_q.weight", arcjet::ArcjetDType::W8_XE,
                             arcjet::ArcjetLayout::XE_VNNI4, 2, 32, {64, 64, 0, 0},
                             w8_64.size(), 1, 1, 40, 0);

  const uint32_t t_men = add("blk.2.nextn.enorm.weight", arcjet::ArcjetDType::FP32,
                             arcjet::ArcjetLayout::ROW_MAJOR, 1, 0, {64, 0, 0, 0}, 64 * 4, 3, 2,
                             1, 0);
  const uint32_t t_meh = add("blk.2.nextn.eh_proj.weight", arcjet::ArcjetDType::W8_XE,
                             arcjet::ArcjetLayout::XE_VNNI4, 2, 32, {64, 128, 0, 0},
                             w8_128.size(), 3, 2, 3, 0);
  const uint32_t t_mq = add("blk.2.attn_q.weight", arcjet::ArcjetDType::W8_XE,
                            arcjet::ArcjetLayout::XE_VNNI4, 2, 32, {64, 64, 0, 0},
                            w8_64.size(), 3, 2, 40, 0);
  const uint32_t t_miq = add("blk.2.indexer.q_proj.weight", arcjet::ArcjetDType::W8_XE,
                             arcjet::ArcjetLayout::XE_VNNI4, 2, 32, {512, 64, 0, 0},
                             w8_512x64.size(), 3, 2, 45, 0);
  const uint32_t t_mik = add("blk.2.indexer.k_proj.weight", arcjet::ArcjetDType::W8_XE,
                             arcjet::ArcjetLayout::XE_VNNI4, 2, 32, {128, 64, 0, 0},
                             w8_128x64.size(), 3, 2, 46, 0);
  // Old fused HC layout that a Talus dense overlay (unfused down/inject) must replace.
  const uint32_t t_mhc_fused = add("blk.2.hc_attn_down_inject.weight",
                                   arcjet::ArcjetDType::W8_XE, arcjet::ArcjetLayout::XE_VNNI4, 2,
                                   32, {36, 256, 0, 0}, w8_36x256.size(), 3, 2, 11, 0);

  uint32_t t_mg = 0, t_mu = 0, t_md = 0;
  std::vector<uint8_t> gate_bytes, up_bytes, down_bytes;
  if (with_mtp_experts) {
    const uint64_t E = 2;
    auto w4g = make_w4(32, 64, 0.5f);
    auto w4d = make_w4(64, 32, 0.5f);
    gate_bytes = w4g;
    gate_bytes.insert(gate_bytes.end(), w4g.begin(), w4g.end());
    up_bytes = w4g;
    up_bytes.insert(up_bytes.end(), w4g.begin(), w4g.end());
    down_bytes = w4d;
    down_bytes.insert(down_bytes.end(), w4d.begin(), w4d.end());
    t_mg = add("blk.2.ffn_gate_exps.weight", arcjet::ArcjetDType::W4_XE,
               arcjet::ArcjetLayout::XE_SG8_NIBBLE, 3, 32, {E, 32, 64, 0}, gate_bytes.size(), 3, 2,
               100, 3);
    t_mu = add("blk.2.ffn_up_exps.weight", arcjet::ArcjetDType::W4_XE,
               arcjet::ArcjetLayout::XE_SG8_NIBBLE, 3, 32, {E, 32, 64, 0}, up_bytes.size(), 3, 2,
               101, 3);
    t_md = add("blk.2.ffn_down_exps.weight", arcjet::ArcjetDType::W4_XE,
               arcjet::ArcjetLayout::XE_SG8_NIBBLE, 3, 32, {E, 64, 32, 0}, down_bytes.size(), 3, 2,
               102, 3);
  }

  ASSERT_TRUE(w.begin_arenas().ok());
  ASSERT_TRUE(w.write_tensor(t_emb, w8_64.data(), w8_64.size()).ok());
  ASSERT_TRUE(w.write_tensor(t_out, w8_64.data(), w8_64.size()).ok());
  ASSERT_TRUE(w.write_tensor(t_b0q, w8_64.data(), w8_64.size()).ok());
  ASSERT_TRUE(w.write_tensor(t_b0r, f32_router.data(), f32_router.size() * 4).ok());
  ASSERT_TRUE(w.write_tensor(t_b0hc, w8_36x256.data(), w8_36x256.size()).ok());
  ASSERT_TRUE(w.write_tensor(t_b1q, w8_64.data(), w8_64.size()).ok());
  ASSERT_TRUE(w.write_tensor(t_men, f32_64.data(), f32_64.size() * 4).ok());
  ASSERT_TRUE(w.write_tensor(t_meh, w8_128.data(), w8_128.size()).ok());
  ASSERT_TRUE(w.write_tensor(t_mq, w8_64.data(), w8_64.size()).ok());
  ASSERT_TRUE(w.write_tensor(t_miq, w8_512x64.data(), w8_512x64.size()).ok());
  ASSERT_TRUE(w.write_tensor(t_mik, w8_128x64.data(), w8_128x64.size()).ok());
  ASSERT_TRUE(w.write_tensor(t_mhc_fused, w8_36x256.data(), w8_36x256.size()).ok());
  if (with_mtp_experts) {
    ASSERT_TRUE(w.write_tensor(t_mg, gate_bytes.data(), gate_bytes.size()).ok());
    ASSERT_TRUE(w.write_tensor(t_mu, up_bytes.data(), up_bytes.size()).ok());
    ASSERT_TRUE(w.write_tensor(t_md, down_bytes.data(), down_bytes.size()).ok());
  }
  ASSERT_TRUE(w.finalize().ok());
}

// Builds a Talus dense.bin + dense.txt fixture for the synthetic test dimensions.
void build_talus_fixture(const fs::path& dir) {
  fs::create_directories(dir);
  struct Entry {
    std::string name, kind;
    uint64_t rows, cols;
    std::vector<uint8_t> raw;
  };
  std::vector<Entry> entries;
  entries.push_back({"fc_embedding.weight", "q8_0", 64, 64, encode_q8_0_const(64, 64, 2.0f)});
  entries.push_back({"fc_hidden.weight", "q8_0", 64, 64, encode_q8_0_const(64, 64, -1.0f)});
  entries.push_back({"hyper_connection_mixer.hc_norm.weight", "f32", 1, 256,
                     floats_to_bytes(std::vector<float>(256, 6.5f))});
  entries.push_back({"attn_hyper_connection.hc_norm.weight", "f32", 1, 256,
                     floats_to_bytes(std::vector<float>(256, 7.5f))});
  entries.push_back({"attn_hyper_connection.block_inject_weight.weight", "bf16", 4, 256,
                     f32_to_bf16_bytes(std::vector<float>(4 * 256, 0.25f))});
  entries.push_back({"attn_hyper_connection.input_mix_weight_down.weight", "bf16", 32, 256,
                     f32_to_bf16_bytes(std::vector<float>(32 * 256, 0.25f))});
  entries.push_back({"attn_hyper_connection.input_mix_weight_up.weight", "bf16", 256, 32,
                     f32_to_bf16_bytes(std::vector<float>(256 * 32, 0.125f))});
  {
    std::vector<uint8_t> qk(640 * (64 / 32) * 34, 0);
    // 640 rows of 64 q8_0: first 512 rows = 2, last 128 rows = 3 (real Qwen4 q512/k128 split).
    const uint16_t one_h = arcjet::pack::f32_to_fp16(1.0f);
    size_t off = 0;
    for (uint64_t r = 0; r < 640; ++r) {
      const int8_t q = r < 512 ? 2 : 3;
      for (int b = 0; b < 2; ++b) {
        std::memcpy(qk.data() + off, &one_h, 2);
        off += 2;
        std::memset(qk.data() + off, static_cast<int>(q), 32);
        off += 32;
      }
    }
    entries.push_back({"self_attn.indexer.index_qk_proj.weight", "q8_0", 640, 64, qk});
  }
  entries.push_back({"self_attn.indexer.k_layernorm.weight", "f32", 1, 64,
                     floats_to_bytes(std::vector<float>(64, 3.5f))});
  entries.push_back({"self_attn.indexer.q_layernorm.weight", "f32", 1, 64,
                     floats_to_bytes(std::vector<float>(64, 2.5f))});
  entries.push_back({"self_attn.q_proj.weight", "q8_0", 64, 64, encode_q8_0_const(64, 64, 1.0f)});
  entries.push_back(
      {"mlp.shared_expert_gate.weight", "bf16", 1, 64, f32_to_bf16_bytes(std::vector<float>(64, 0.25f))});
  entries.push_back({"pre_fc_norm_embedding.weight", "f32", 1, 64,
                     floats_to_bytes(std::vector<float>(64, 3.0f))});
  entries.push_back({"pre_fc_norm_hidden.weight", "f32", 1, 256,
                     floats_to_bytes(std::vector<float>(256, 4.0f))});

  std::vector<uint8_t> bin;
  std::ostringstream manifest;
  for (const auto& e : entries) {
    while ((bin.size() % 256) != 0) bin.push_back(0);
    const uint64_t off = bin.size();
    bin.insert(bin.end(), e.raw.begin(), e.raw.end());
    manifest << e.name << " " << e.kind << " " << e.rows << " " << e.cols << " " << off << " "
             << e.raw.size() << "\n";
  }
  {
    std::ofstream bf(dir / "dense.bin", std::ios::binary);
    bf.write(reinterpret_cast<const char*>(bin.data()), static_cast<std::streamsize>(bin.size()));
  }
  {
    std::ofstream mf(dir / "dense.txt");
    mf << manifest.str();
  }
}

std::vector<float> dequant_tensor(const arcjet::pack::ArcjetReader& rd, const std::string& name,
                                  uint64_t rows, uint64_t cols, bool has_zp = false) {
  const auto* td = rd.find_tensor(name);
  if (!td) return {};
  std::vector<uint8_t> raw(static_cast<size_t>(td->byte_size));
  if (!rd.read_tensor(name, raw.data(), raw.size()).ok()) return {};
  std::vector<float> out;
  auto r = arcjet::pack::dequant_xe_to_f32(static_cast<arcjet::ArcjetDType>(td->dtype),
                                           td->quant_group_size, rows, cols, raw.data(), out,
                                           has_zp);
  if (!r.ok()) return {};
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

// Writes a tiny single-shard F32 GGUF with 1D tensors for MTP norm-folding tests.
void write_f32_gguf_1d(const fs::path& path, uint32_t block_count,
                       const std::vector<std::pair<std::string, std::vector<float>>>& tensors) {
  std::vector<uint8_t> out;
  out.insert(out.end(), {'G', 'G', 'U', 'F'});
  write_u32(out, 3);
  write_u64(out, tensors.size());
  write_u64(out, 7);
  write_kv_str(out, "general.architecture", "qwen4exp");
  write_kv_u32(out, "qwen4exp.block_count", block_count);
  write_kv_u32(out, "qwen4exp.embedding_length", 64);
  write_kv_u32(out, "qwen4exp.vocab_size", 64);
  write_kv_u32(out, "qwen4exp.expert_count", 2);
  write_kv_u32(out, "qwen4exp.expert_feed_forward_length", 32);
  write_kv_u32(out, "qwen4exp.expert_shared_feed_forward_length", 32);
  uint64_t offset = 0;
  for (const auto& [name, vals] : tensors) {
    write_gguf_str(out, name);
    write_u32(out, 1);
    write_u64(out, vals.size());
    write_u32(out, 0);  // F32
    write_u64(out, offset);
    offset += vals.size() * 4;
  }
  while (out.size() % 32 != 0) out.push_back(0);
  for (const auto& [name, vals] : tensors) {
    (void)name;
    const auto bytes = floats_to_bytes(vals);
    out.insert(out.end(), bytes.begin(), bytes.end());
  }
  std::ofstream fs(path, std::ios::binary);
  fs.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
}

// Encodes Q8_0 rows where the first \`first_rows\` rows hold \`v1\` and remaining rows \`v2\`.
std::vector<uint8_t> encode_q8_0_split(uint64_t rows, uint64_t cols, uint64_t first_rows,
                                       float v1, float v2) {
  if (cols % 32 != 0) return {};
  const uint16_t one_h = arcjet::pack::f32_to_fp16(1.0f);
  std::vector<uint8_t> out(static_cast<size_t>(rows * (cols / 32) * 34), 0);
  size_t off = 0;
  for (uint64_t r = 0; r < rows; ++r) {
    const int8_t q = static_cast<int8_t>(std::lrintf(r < first_rows ? v1 : v2));
    for (uint64_t b = 0; b < cols / 32; ++b) {
      std::memcpy(out.data() + off, &one_h, 2);
      off += 2;
      std::memset(out.data() + off, static_cast<int>(q), 32);
      off += 32;
    }
  }
  return out;
}
}  // namespace

ARCJET_TEST(talus_builtin_qwen4_draft_head_layout_is_exact_69106688_bytes) {
  const auto& layout = arcjet::pack::talus_qwen4_draft_head_layout();
  ASSERT_EQ(layout.size(), 29u);
  uint64_t end = 0;
  bool found_q = false, found_fc = false, found_hnorm = false;
  for (const auto& e : layout) {
    ASSERT_EQ(e.offset % 256u, 0u);
    ASSERT_TRUE(e.size > 0);
    ASSERT_TRUE(e.offset + e.size > e.offset);
    end = std::max(end, e.offset + e.size);
    if (e.name == "self_attn.q_proj.weight") {
      found_q = true;
      ASSERT_EQ(e.kind, std::string("q8_0"));
      ASSERT_EQ(e.rows, 8192u);
      ASSERT_EQ(e.cols, 2048u);
    }
    if (e.name == "fc_embedding.weight") {
      found_fc = true;
      ASSERT_EQ(e.rows, 2048u);
      ASSERT_EQ(e.cols, 2048u);
    }
    if (e.name == "pre_fc_norm_hidden.weight") {
      found_hnorm = true;
      ASSERT_EQ(e.kind, std::string("f32"));
      ASSERT_EQ(e.rows, 1u);
      ASSERT_EQ(e.cols, 8192u);
    }
  }
  ASSERT_TRUE(found_q && found_fc && found_hnorm);
  ASSERT_EQ(end, 69106688u);
  ASSERT_EQ(arcjet::pack::talus_qwen4_draft_head_bytes(), 69106688u);
}

ARCJET_TEST(patch_mtp_talus_dense_overlay_preserves_routed_experts_and_backbone) {
  const auto dir = temp_dir("mtp_talus");
  const auto base_path = dir / "base.arcjet";
  const auto patched_path = dir / "patched.arcjet";
  const auto talus_dir = dir / "talus_rt";
  build_base_arcjet(base_path, /*with_mtp_experts=*/true);
  build_talus_fixture(talus_dir);

  arcjet::pack::ArcjetReader base_rd;
  ASSERT_TRUE(base_rd.open(base_path.string()).ok());
  ASSERT_TRUE(base_rd.verify_payloads(true).ok());
  const auto* base_gate = base_rd.find_tensor("blk.2.ffn_gate_exps.weight");
  const auto* base_up = base_rd.find_tensor("blk.2.ffn_up_exps.weight");
  const auto* base_down = base_rd.find_tensor("blk.2.ffn_down_exps.weight");
  ASSERT_TRUE(base_gate && base_up && base_down);
  std::vector<uint8_t> base_gate_raw(static_cast<size_t>(base_gate->byte_size));
  ASSERT_TRUE(base_rd.read_tensor("blk.2.ffn_gate_exps.weight", base_gate_raw.data(),
                                  base_gate_raw.size())
                  .ok());

  arcjet::pack::PatchMtpOptions opts;
  opts.existing_arcjet_path = base_path.string();
  opts.mtp_source_path = talus_dir.string();
  opts.output_arcjet_path = patched_path.string();
  std::ostringstream log;
  auto pres = arcjet::pack::patch_mtp_checkpoint(opts, log);
  if (!pres.ok()) std::fprintf(stderr, "talus patch failed: %s\n", pres.message().c_str());
  ASSERT_TRUE(pres.ok());

  arcjet::pack::ArcjetReader rd;
  ASSERT_TRUE(rd.open(patched_path.string()).ok());
  ASSERT_TRUE(rd.verify_payloads(true).ok());

  // All backbone/global arenas remain byte-identical.
  for (size_t i = 0; i < base_rd.arenas().size(); ++i) {
    const auto& ba = base_rd.arenas()[i];
    if (ba.layer_start < 2) {
      const auto& pa = rd.arenas()[i];
      ASSERT_EQ(pa.byte_size, ba.byte_size);
      ASSERT_EQ(pa.crc32c, ba.crc32c);
      ASSERT_TRUE(read_file_slice(base_path, ba.file_offset, ba.byte_size) ==
                  read_file_slice(patched_path, pa.file_offset, pa.byte_size));
    }
  }

  // Routed MTP experts were omitted by the dense overlay, so they are preserved verbatim.
  const auto* gate = rd.find_tensor("blk.2.ffn_gate_exps.weight");
  ASSERT_TRUE(gate != nullptr);
  ASSERT_EQ(gate->byte_size, base_gate->byte_size);
  ASSERT_EQ(gate->shape[0], base_gate->shape[0]);
  ASSERT_EQ(gate->shape[1], base_gate->shape[1]);
  ASSERT_EQ(gate->shape[2], base_gate->shape[2]);
  ASSERT_EQ(gate->crc32c, base_gate->crc32c);
  std::vector<uint8_t> gate_raw(static_cast<size_t>(gate->byte_size));
  ASSERT_TRUE(rd.read_tensor("blk.2.ffn_gate_exps.weight", gate_raw.data(), gate_raw.size()).ok());
  ASSERT_TRUE(gate_raw == base_gate_raw);
  ASSERT_TRUE(rd.find_tensor("blk.2.ffn_up_exps.weight") != nullptr);
  ASSERT_TRUE(rd.find_tensor("blk.2.ffn_down_exps.weight") != nullptr);

  // Talus unfused down + inject are fused into hc_attn_down_inject so fused HC draft kernels stay active.
  ASSERT_TRUE(rd.find_tensor("blk.2.hc_attn_down.weight") == nullptr);
  ASSERT_TRUE(rd.find_tensor("blk.2.hc_attn_inject.weight") == nullptr);
  const auto* hc_di = rd.find_tensor("blk.2.hc_attn_down_inject.weight");
  const auto* hc_up = rd.find_tensor("blk.2.hc_attn_up.weight");
  ASSERT_TRUE(hc_di && hc_up);
  ASSERT_EQ(hc_di->shape[0], 36u);
  ASSERT_EQ(hc_di->shape[1], 256u);
  {
    auto di = dequant_tensor(rd, "blk.2.hc_attn_down_inject.weight", 36, 256);
    ASSERT_TRUE(!di.empty());
    ASSERT_NEAR(di[0], 0.25f, 0.05f);
    ASSERT_NEAR(di[32 * 256], 0.25f, 0.05f);
    auto u = dequant_tensor(rd, "blk.2.hc_attn_up.weight", 256, 32);
    ASSERT_TRUE(!u.empty());
    ASSERT_NEAR(u[0], 0.125f, 0.05f);
  }
  // Talus f32 norms come from GGUF (already folded): no extra 1+w.
  std::vector<float> hc_norm(256, 0.0f);
  ASSERT_TRUE(rd.read_tensor("blk.2.hc_attn_norm.weight", hc_norm.data(), hc_norm.size() * 4).ok());
  ASSERT_NEAR(hc_norm[0], 7.5f, 1e-5f);
  std::vector<float> head_norm(256, 0.0f);
  ASSERT_TRUE(
      rd.read_tensor("blk.2.nextn.hc_head_norm.weight", head_norm.data(), head_norm.size() * 4).ok());
  ASSERT_NEAR(head_norm[0], 6.5f, 1e-5f);
  std::vector<float> enorm(64, 0.0f);
  ASSERT_TRUE(rd.read_tensor("blk.2.nextn.enorm.weight", enorm.data(), enorm.size() * 4).ok());
  ASSERT_NEAR(enorm[0], 3.0f, 1e-5f);
  std::vector<float> hnorm(256, 0.0f);
  ASSERT_TRUE(rd.read_tensor("blk.2.nextn.hnorm.weight", hnorm.data(), hnorm.size() * 4).ok());
  ASSERT_NEAR(hnorm[0], 4.0f, 1e-5f);
  std::vector<float> shexp(64, 0.0f);
  ASSERT_TRUE(rd.read_tensor("blk.2.ffn_gate_inp_shexp.weight", shexp.data(), shexp.size() * 4).ok());
  ASSERT_NEAR(shexp[0], 0.25f, 1e-5f);

  // fc_embedding + fc_hidden combined column-wise into eh_proj [H, 2H].
  {
    auto eh = dequant_tensor(rd, "blk.2.nextn.eh_proj.weight", 64, 128);
    ASSERT_TRUE(!eh.empty());
    ASSERT_NEAR(eh[0], 2.0f, 0.05f);
    ASSERT_NEAR(eh[64], -1.0f, 0.05f);
  }
  // Fused index_qk_proj split into q (existing desc rows 512) then k (128).
  {
    auto q = dequant_tensor(rd, "blk.2.indexer.q_proj.weight", 512, 64);
    auto k = dequant_tensor(rd, "blk.2.indexer.k_proj.weight", 128, 64);
    ASSERT_TRUE(!q.empty() && !k.empty());
    ASSERT_NEAR(q[0], 2.0f, 0.05f);
    ASSERT_NEAR(k[0], 3.0f, 0.05f);
  }
  // Talus f32 layernorm values are GGUF-derived (already 1+w): no extra fold.
  {
    std::vector<float> qn(64, 0.0f), kn(64, 0.0f);
    ASSERT_TRUE(rd.read_tensor("blk.2.indexer.q_norm.weight", qn.data(), qn.size() * 4).ok());
    ASSERT_TRUE(rd.read_tensor("blk.2.indexer.k_norm.weight", kn.data(), kn.size() * 4).ok());
    ASSERT_NEAR(qn[0], 2.5f, 1e-5f);
    ASSERT_NEAR(kn[0], 3.5f, 1e-5f);
  }
  {
    auto aq = dequant_tensor(rd, "blk.2.attn_q.weight", 64, 64);
    ASSERT_TRUE(!aq.empty());
    ASSERT_NEAR(aq[0], 1.0f, 0.05f);
  }

  // Standalone headerless dense.bin path is recognized: built-in layout requires real shapes and
  // therefore rejects our small synthetic base with an argument/shape error (not "unknown format").
  {
    const auto raw_bin = dir / "qwen4-35b-a3b-mtp-draft-head.bin";
    std::ofstream bf(raw_bin, std::ios::binary);
    bf.seekp(69106688 - 1);
    bf.put('\0');
  }
  arcjet::pack::PatchMtpOptions raw_opts;
  raw_opts.existing_arcjet_path = base_path.string();
  raw_opts.mtp_source_path = (dir / "qwen4-35b-a3b-mtp-draft-head.bin").string();
  raw_opts.output_arcjet_path = (dir / "raw_out.arcjet").string();
  auto raw_res = arcjet::pack::patch_mtp_checkpoint(raw_opts, log);
  ASSERT_TRUE(!raw_res.ok());
  ASSERT_EQ(static_cast<int>(raw_res.error()),
            static_cast<int>(arcjet::ErrorCode::INVALID_ARGUMENT));
}

ARCJET_TEST(patch_mtp_blend_two_heads_fp32_linear_and_preserves_backbone) {
  const auto dir = temp_dir("mtp_blend");
  const auto base_path = dir / "base.arcjet";
  build_base_arcjet(base_path, /*with_mtp_experts=*/true);
  arcjet::pack::ArcjetReader base_rd;
  ASSERT_TRUE(base_rd.open(base_path.string()).ok());
  const auto* base_gate = base_rd.find_tensor("blk.2.ffn_gate_exps.weight");
  ASSERT_TRUE(base_gate != nullptr);
  std::vector<uint8_t> base_gate_raw(static_cast<size_t>(base_gate->byte_size));
  ASSERT_TRUE(base_rd.read_tensor("blk.2.ffn_gate_exps.weight", base_gate_raw.data(),
                                  base_gate_raw.size())
                  .ok());

  auto make_source = [&](const fs::path& sdir, float enorm, float qval, float emb, float hid,
                         float head_norm, bool include_fc_hidden = true) {
    fs::create_directories(sdir);
    {
      std::ofstream cf(sdir / "config.json");
      cf << R"({"text_config":{"num_hidden_layers":2,"hidden_size":64,"vocab_size":64,"full_attention_interval":1,"hc_count":4,"hc_lowrank":32,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":32,"num_experts":2,"num_experts_per_tok":1,"moe_intermediate_size":32,"shared_expert_intermediate_size":32,"mtp_num_hidden_layers":1}})";
    }
    std::vector<StTensorWrite> ts;
    ts.push_back({"mtp.pre_fc_norm_embedding.weight", "F32", {64},
                  floats_to_bytes(std::vector<float>(64, enorm))});
    ts.push_back({"mtp.layers.0.self_attn.q_proj.weight", "F32", {64, 64},
                  floats_to_bytes(std::vector<float>(64 * 64, qval))});
    ts.push_back({"mtp.fc_embedding.weight", "F32", {64, 64},
                  floats_to_bytes(std::vector<float>(64 * 64, emb))});
    if (include_fc_hidden) {
      ts.push_back({"mtp.fc_hidden.weight", "F32", {64, 64},
                    floats_to_bytes(std::vector<float>(64 * 64, hid))});
    }
    ts.push_back({"mtp.hyper_connection_mixer.hc_norm.weight", "F32", {256},
                  floats_to_bytes(std::vector<float>(256, head_norm))});
    write_safetensors_file(sdir / "model.safetensors", ts);
  };
  const auto src_a = dir / "head_a";
  const auto src_b = dir / "head_b";
  const auto src_bad = dir / "head_bad";
  make_source(src_a, 2.0f, 1.0f, 0.5f, -0.5f, 0.5f);
  make_source(src_b, 6.0f, 3.0f, 1.5f, -1.5f, 1.5f);
  make_source(src_bad, 6.0f, 3.0f, 1.5f, -1.5f, 1.5f, /*include_fc_hidden=*/false);

  auto run_blend = [&](const fs::path& out, const fs::path& bsrc, double alpha,
                       bool expr_alpha, bool expect_ok) {
    arcjet::pack::PatchMtpOptions opts;
    opts.existing_arcjet_path = base_path.string();
    opts.mtp_source_path = src_a.string();
    opts.mtp_source_b_path = bsrc.string();
    opts.mtp_blend_alpha = alpha;
    opts.mtp_blend_alpha_explicit = expr_alpha;
    opts.output_arcjet_path = out.string();
    std::ostringstream log;
    auto res = arcjet::pack::patch_mtp_checkpoint(opts, log);
    ASSERT_EQ(res.ok(), expect_ok);
    return res;
  };

  const auto out = dir / "blended.arcjet";
  auto res = run_blend(out, src_b, 0.25, true, true);
  if (!res.ok()) std::fprintf(stderr, "blend failed: %s\n", res.message().c_str());

  arcjet::pack::ArcjetReader rd;
  ASSERT_TRUE(rd.open(out.string()).ok());
  ASSERT_TRUE(rd.verify_payloads(true).ok());
  for (size_t i = 0; i < base_rd.arenas().size(); ++i) {
    const auto& ba = base_rd.arenas()[i];
    if (ba.layer_start < 2) {
      ASSERT_EQ(rd.arenas()[i].crc32c, ba.crc32c);
    }
  }
  // Routed experts omitted by both sources stay byte-identical.
  const auto* gate = rd.find_tensor("blk.2.ffn_gate_exps.weight");
  ASSERT_TRUE(gate != nullptr);
  ASSERT_EQ(gate->crc32c, base_gate->crc32c);
  std::vector<uint8_t> gate_raw(static_cast<size_t>(gate->byte_size));
  ASSERT_TRUE(rd.read_tensor("blk.2.ffn_gate_exps.weight", gate_raw.data(), gate_raw.size()).ok());
  ASSERT_TRUE(gate_raw == base_gate_raw);

  // Cold-review blend convention: alpha*A + (1-alpha)*B; HF nextn.enorm gets 1+w fold.
  const auto expect_enorm = 0.25 * (2.0 + 1.0) + (1.0 - 0.25) * (6.0 + 1.0);
  const auto expect_q = 0.25 * 1.0 + (1.0 - 0.25) * 3.0;
  const auto expect_emb = 0.25 * 0.5 + (1.0 - 0.25) * 1.5;
  const auto expect_hid = 0.25 * -0.5 + (1.0 - 0.25) * -1.5;
  // HF safetensors zero-centered hc_head_norm gets the 1+w fold before blending.
  const auto expect_head_norm = 0.25 * (0.5 + 1.0) + (1.0 - 0.25) * (1.5 + 1.0);
  std::vector<float> enorm(64, 0.0f);
  ASSERT_TRUE(rd.read_tensor("blk.2.nextn.enorm.weight", enorm.data(), enorm.size() * 4).ok());
  ASSERT_NEAR(enorm[0], expect_enorm, 1e-5f);
  auto aq = dequant_tensor(rd, "blk.2.attn_q.weight", 64, 64);
  ASSERT_TRUE(!aq.empty());
  ASSERT_NEAR(aq[0], expect_q, 0.05f);
  auto eh = dequant_tensor(rd, "blk.2.nextn.eh_proj.weight", 64, 128);
  ASSERT_TRUE(!eh.empty());
  ASSERT_NEAR(eh[0], expect_emb, 0.05f);
  ASSERT_NEAR(eh[64], expect_hid, 0.05f);
  std::vector<float> hc_head_norm(256, 0.0f);
  ASSERT_TRUE(rd.read_tensor("blk.2.nextn.hc_head_norm.weight", hc_head_norm.data(),
                             hc_head_norm.size() * 4)
                  .ok());
  ASSERT_NEAR(hc_head_norm[0], expect_head_norm, 1e-5f);

  // alpha = 0 and alpha = 1 select each head exactly (enorm probe).
  for (double alpha : {0.0, 1.0}) {
    const auto o = dir / (alpha == 0.0 ? "blend0.arcjet" : "blend1.arcjet");
    auto ar = run_blend(o, src_b, alpha, true, true);
    ASSERT_TRUE(ar.ok());
    arcjet::pack::ArcjetReader r2;
    ASSERT_TRUE(r2.open(o.string()).ok());
    std::vector<float> en(64, 0.0f);
    ASSERT_TRUE(r2.read_tensor("blk.2.nextn.enorm.weight", en.data(), en.size() * 4).ok());
    ASSERT_NEAR(en[0], alpha == 0.0 ? 7.0f : 3.0f, 1e-5f);
  }

  // Invalid alpha values and mismatched source B tensor sets fail cleanly.
  run_blend(dir / "bad_alpha_hi.arcjet", src_b, 1.5, true, false);
  run_blend(dir / "bad_alpha_lo.arcjet", src_b, -0.1, true, false);
  run_blend(dir / "bad_alpha_nan.arcjet", src_b, std::numeric_limits<double>::quiet_NaN(), true,
            false);
  auto mismatch = run_blend(dir / "bad_source_b.arcjet", src_bad, 0.5, true, false);
  ASSERT_TRUE(!mismatch.ok());
}


ARCJET_TEST(patch_mtp_norm_folding_hf_safetensors_vs_gguf_vs_talus) {
  const auto dir = temp_dir("mtp_norm_folding");
  const auto base_path = dir / "base.arcjet";
  build_base_arcjet(base_path, /*with_mtp_experts=*/true);

  // HF safetensors MTP source: zero-centered norms must get 1+w fold.
  const auto hf_dir = dir / "hf_src";
  fs::create_directories(hf_dir);
  {
    std::ofstream cf(hf_dir / "config.json");
    cf << R"({"text_config":{"num_hidden_layers":2,"hidden_size":64,"vocab_size":64,"full_attention_interval":1,"hc_count":4,"hc_lowrank":32,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":32,"num_experts":2,"num_experts_per_tok":1,"moe_intermediate_size":32,"shared_expert_intermediate_size":32,"mtp_num_hidden_layers":1}})";
    std::vector<StTensorWrite> ts;
    ts.push_back({"mtp.pre_fc_norm_embedding.weight", "F32", {64},
                  floats_to_bytes(std::vector<float>(64, 0.0f))});
    ts.push_back({"mtp.pre_fc_norm_hidden.weight", "F32", {256},
                  floats_to_bytes(std::vector<float>(256, 0.5f))});
    ts.push_back({"mtp.layers.0.self_attn.indexer.q_norm.weight", "F32", {64},
                  floats_to_bytes(std::vector<float>(64, 0.25f))});
    ts.push_back({"mtp.layers.0.self_attn.indexer.k_norm.weight", "F32", {64},
                  floats_to_bytes(std::vector<float>(64, 0.75f))});
    write_safetensors_file(hf_dir / "model.safetensors", ts);
  }
  arcjet::pack::PatchMtpOptions hf_opts;
  hf_opts.existing_arcjet_path = base_path.string();
  hf_opts.mtp_source_path = hf_dir.string();
  hf_opts.output_arcjet_path = (dir / "hf_out.arcjet").string();
  std::ostringstream log;
  auto hf_res = arcjet::pack::patch_mtp_checkpoint(hf_opts, log);
  if (!hf_res.ok()) std::fprintf(stderr, "hf norm patch failed: %s\n", hf_res.message().c_str());
  ASSERT_TRUE(hf_res.ok());
  {
    arcjet::pack::ArcjetReader rd;
    ASSERT_TRUE(rd.open(hf_opts.output_arcjet_path).ok());
    std::vector<float> enorm(64, 0.0f), hnorm(256, 0.0f), qn(64, 0.0f), kn(64, 0.0f);
    ASSERT_TRUE(rd.read_tensor("blk.2.nextn.enorm.weight", enorm.data(), enorm.size() * 4).ok());
    ASSERT_TRUE(rd.read_tensor("blk.2.nextn.hnorm.weight", hnorm.data(), hnorm.size() * 4).ok());
    ASSERT_TRUE(rd.read_tensor("blk.2.indexer.q_norm.weight", qn.data(), qn.size() * 4).ok());
    ASSERT_TRUE(rd.read_tensor("blk.2.indexer.k_norm.weight", kn.data(), kn.size() * 4).ok());
    ASSERT_NEAR(enorm[0], 1.0f, 1e-5f);
    ASSERT_NEAR(hnorm[0], 1.5f, 1e-5f);
    ASSERT_NEAR(qn[0], 1.25f, 1e-5f);
    ASSERT_NEAR(kn[0], 1.75f, 1e-5f);
  }

  // GGUF MTP source: values already contain 1+w and must NOT be folded again.
  const auto gguf_path = dir / "gguf_src.gguf";
  write_f32_gguf_1d(gguf_path, 2,
                    {{"blk.2.nextn.enorm.weight", std::vector<float>(64, 7.5f)},
                     {"blk.2.nextn.hnorm.weight", std::vector<float>(256, 4.0f)},
                     {"blk.2.indexer.q_norm.weight", std::vector<float>(64, 2.0f)},
                     {"blk.2.indexer.k_norm.weight", std::vector<float>(64, 3.0f)}});
  arcjet::pack::PatchMtpOptions gguf_opts;
  gguf_opts.existing_arcjet_path = base_path.string();
  gguf_opts.mtp_source_path = gguf_path.string();
  gguf_opts.output_arcjet_path = (dir / "gguf_out.arcjet").string();
  auto gguf_res = arcjet::pack::patch_mtp_checkpoint(gguf_opts, log);
  if (!gguf_res.ok()) std::fprintf(stderr, "gguf norm patch failed: %s\n", gguf_res.message().c_str());
  ASSERT_TRUE(gguf_res.ok());
  {
    arcjet::pack::ArcjetReader rd;
    ASSERT_TRUE(rd.open(gguf_opts.output_arcjet_path).ok());
    std::vector<float> enorm(64, 0.0f), hnorm(256, 0.0f), qn(64, 0.0f), kn(64, 0.0f);
    ASSERT_TRUE(rd.read_tensor("blk.2.nextn.enorm.weight", enorm.data(), enorm.size() * 4).ok());
    ASSERT_TRUE(rd.read_tensor("blk.2.nextn.hnorm.weight", hnorm.data(), hnorm.size() * 4).ok());
    ASSERT_TRUE(rd.read_tensor("blk.2.indexer.q_norm.weight", qn.data(), qn.size() * 4).ok());
    ASSERT_TRUE(rd.read_tensor("blk.2.indexer.k_norm.weight", kn.data(), kn.size() * 4).ok());
    ASSERT_NEAR(enorm[0], 7.5f, 1e-5f);
    ASSERT_NEAR(hnorm[0], 4.0f, 1e-5f);
    ASSERT_NEAR(qn[0], 2.0f, 1e-5f);
    ASSERT_NEAR(kn[0], 3.0f, 1e-5f);
  }
  // Talus .bin no-fold is covered by patch_mtp_talus_dense_overlay... (enorm 3.0, hnorm 4.0,
  // q_layernorm 2.5, k_layernorm 3.5 all read back unchanged).
}

ARCJET_TEST(patch_mtp_blend_dense29_talus_with_full32_safetensors_uses_base_experts) {
  const auto dir = temp_dir("mtp_blend_29_32");
  const auto base_path = dir / "base.arcjet";
  build_base_arcjet(base_path, /*with_mtp_experts=*/true);
  arcjet::pack::ArcjetReader base_rd;
  ASSERT_TRUE(base_rd.open(base_path.string()).ok());
  const auto* base_gate = base_rd.find_tensor("blk.2.ffn_gate_exps.weight");
  ASSERT_TRUE(base_gate != nullptr);
  std::vector<uint8_t> base_gate_raw(static_cast<size_t>(base_gate->byte_size));
  ASSERT_TRUE(base_rd.read_tensor("blk.2.ffn_gate_exps.weight", base_gate_raw.data(),
                                  base_gate_raw.size())
                  .ok());
  std::vector<float> base_gate_deq;
  const uint64_t base_exp_bytes = base_gate->byte_size / 2;
  ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 32, 32, 64,
                                              base_gate_raw.data(), base_gate_deq)
                  .ok());
  (void)base_exp_bytes;
  const double base_gate0 = base_gate_deq[0];

  // Full 29-tensor Talus dense.bin fixture (synthetic geometry).
  struct TalusEntry {
    std::string name, kind;
    uint64_t rows, cols;
    std::vector<uint8_t> raw;
  };
  const auto talus_dir = dir / "talus_full29";
  fs::create_directories(talus_dir);
  std::vector<TalusEntry> te;
  auto add_const = [&](const std::string& name, const std::string& kind, uint64_t rows,
                       uint64_t cols, float v) {
    std::vector<uint8_t> raw;
    if (kind == "f32") raw = floats_to_bytes(std::vector<float>(static_cast<size_t>(rows * cols), v));
    else if (kind == "bf16") raw = f32_to_bf16_bytes(std::vector<float>(static_cast<size_t>(rows * cols), v));
    else if (kind == "q8_0") raw = encode_q8_0_const(rows, cols, v);
    te.push_back({name, kind, rows, cols, raw});
  };
  add_const("fc_embedding.weight", "q8_0", 64, 64, 2.0f);
  add_const("fc_hidden.weight", "q8_0", 64, 64, -1.0f);
  add_const("hyper_connection_mixer.hc_norm.weight", "f32", 1, 256, 6.5f);
  add_const("hyper_connection_mixer.input_mix_weight_down.weight", "bf16", 32, 256, 0.25f);
  add_const("hyper_connection_mixer.input_mix_weight_up.weight", "bf16", 256, 32, 0.125f);
  add_const("attn_hyper_connection.block_inject_weight.weight", "bf16", 4, 256, 0.25f);
  add_const("attn_hyper_connection.hc_norm.weight", "f32", 1, 256, 7.5f);
  add_const("attn_hyper_connection.input_mix_weight_down.weight", "bf16", 32, 256, 0.25f);
  add_const("attn_hyper_connection.input_mix_weight_up.weight", "bf16", 256, 32, 0.125f);
  add_const("mlp_hyper_connection.block_inject_weight.weight", "bf16", 4, 256, 0.25f);
  add_const("mlp_hyper_connection.hc_norm.weight", "f32", 1, 256, 8.5f);
  add_const("mlp_hyper_connection.input_mix_weight_down.weight", "bf16", 32, 256, 0.25f);
  add_const("mlp_hyper_connection.input_mix_weight_up.weight", "bf16", 256, 32, 0.125f);
  add_const("mlp.gate.weight", "bf16", 2, 64, 0.5f);
  add_const("mlp.shared_expert.down_proj.weight", "q8_0", 64, 32, 1.0f);
  add_const("mlp.shared_expert.gate_proj.weight", "q8_0", 32, 64, 1.0f);
  add_const("mlp.shared_expert.up_proj.weight", "q8_0", 32, 64, 1.0f);
  add_const("mlp.shared_expert_gate.weight", "bf16", 1, 64, 0.25f);
  te.push_back({"self_attn.indexer.index_qk_proj.weight", "q8_0", 640, 64,
                encode_q8_0_split(640, 64, 512, 2.0f, 3.0f)});
  add_const("self_attn.indexer.k_layernorm.weight", "f32", 1, 64, 3.5f);
  add_const("self_attn.indexer.q_layernorm.weight", "f32", 1, 64, 2.5f);
  add_const("self_attn.k_norm.weight", "f32", 1, 32, 0.5f);
  add_const("self_attn.k_proj.weight", "q8_0", 32, 64, 1.0f);
  add_const("self_attn.o_proj.weight", "q8_0", 64, 64, 1.0f);
  add_const("self_attn.q_norm.weight", "f32", 1, 32, 0.25f);
  add_const("self_attn.q_proj.weight", "q8_0", 64, 64, 1.0f);
  add_const("self_attn.v_proj.weight", "q8_0", 32, 64, 1.0f);
  add_const("pre_fc_norm_embedding.weight", "f32", 1, 64, 3.0f);
  add_const("pre_fc_norm_hidden.weight", "f32", 1, 256, 4.0f);
  ASSERT_EQ(te.size(), 29u);
  {
    std::vector<uint8_t> bin;
    std::ostringstream manifest;
    for (const auto& e : te) {
      while ((bin.size() % 256) != 0) bin.push_back(0);
      const uint64_t off = bin.size();
      bin.insert(bin.end(), e.raw.begin(), e.raw.end());
      manifest << e.name << " " << e.kind << " " << e.rows << " " << e.cols << " " << off << " "
               << e.raw.size() << "\n";
    }
    std::ofstream bf(talus_dir / "dense.bin", std::ios::binary);
    bf.write(reinterpret_cast<const char*>(bin.data()), static_cast<std::streamsize>(bin.size()));
    std::ofstream mf(talus_dir / "dense.txt");
    mf << manifest.str();
  }

  // Full 32-canonical-tensor HF safetensors MTP source (29 dense + fused gate_up_proj + 3D down).
  const auto full_dir = dir / "full32_st";
  fs::create_directories(full_dir);
  {
    std::ofstream cf(full_dir / "config.json");
    cf << R"({"text_config":{"num_hidden_layers":2,"hidden_size":64,"vocab_size":64,"full_attention_interval":1,"hc_count":4,"hc_lowrank":32,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":32,"num_experts":2,"num_experts_per_tok":1,"moe_intermediate_size":32,"shared_expert_intermediate_size":32,"mtp_num_hidden_layers":1}})";
    std::vector<StTensorWrite> ts;
    auto add_b = [&](const std::string& nm, const std::vector<uint64_t>& shape, float v) {
      uint64_t n = 1;
      for (uint64_t d : shape) n *= d;
      ts.push_back({nm, "F32", shape,
                    floats_to_bytes(std::vector<float>(static_cast<size_t>(n), v))});
    };
    add_b("mtp.fc_embedding.weight", {64, 64}, 0.5f);
    add_b("mtp.fc_hidden.weight", {64, 64}, 0.25f);
    add_b("mtp.hyper_connection_mixer.hc_norm.weight", {256}, 0.0f);
    add_b("mtp.hyper_connection_mixer.input_mix_weight_down.weight", {32, 256}, 0.5f);
    add_b("mtp.hyper_connection_mixer.input_mix_weight_up.weight", {256, 32}, 0.5f);
    add_b("mtp.layers.0.attn_hyper_connection.block_inject_weight.weight", {4, 256}, 0.5f);
    add_b("mtp.layers.0.attn_hyper_connection.hc_norm.weight", {256}, 0.0f);
    add_b("mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight", {32, 256}, 0.5f);
    add_b("mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight", {256, 32}, 0.5f);
    add_b("mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight", {4, 256}, 0.5f);
    add_b("mtp.layers.0.mlp_hyper_connection.hc_norm.weight", {256}, 0.0f);
    add_b("mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight", {32, 256}, 0.5f);
    add_b("mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight", {256, 32}, 0.5f);
    add_b("mtp.layers.0.mlp.gate.weight", {2, 64}, 0.0f);
    add_b("mtp.layers.0.mlp.shared_expert.down_proj.weight", {64, 32}, 0.5f);
    add_b("mtp.layers.0.mlp.shared_expert.gate_proj.weight", {32, 64}, 0.5f);
    add_b("mtp.layers.0.mlp.shared_expert.up_proj.weight", {32, 64}, 0.5f);
    add_b("mtp.layers.0.mlp.shared_expert_gate.weight", {1, 64}, 0.5f);
    {
      std::vector<float> iq(static_cast<size_t>(640 * 64), 4.0f);
      std::fill(iq.begin() + 512 * 64, iq.end(), 6.0f);
      ts.push_back({"mtp.layers.0.self_attn.indexer.index_qk_proj.weight", "F32", {640, 64},
                    floats_to_bytes(iq)});
    }
    add_b("mtp.layers.0.self_attn.indexer.k_layernorm.weight", {64}, 0.5f);
    add_b("mtp.layers.0.self_attn.indexer.q_layernorm.weight", {64}, 1.5f);
    add_b("mtp.layers.0.self_attn.k_norm.weight", {32}, 0.5f);
    add_b("mtp.layers.0.self_attn.k_proj.weight", {32, 64}, 0.75f);
    add_b("mtp.layers.0.self_attn.o_proj.weight", {64, 64}, 0.75f);
    add_b("mtp.layers.0.self_attn.q_norm.weight", {32}, 0.25f);
    add_b("mtp.layers.0.self_attn.q_proj.weight", {64, 64}, 2.0f);
    add_b("mtp.layers.0.self_attn.v_proj.weight", {32, 64}, 0.75f);
    add_b("mtp.pre_fc_norm_embedding.weight", {64}, 5.0f);
    add_b("mtp.pre_fc_norm_hidden.weight", {256}, 4.0f);
    add_b("mtp.layers.0.mlp.experts.gate_up_proj", {2, 64, 64}, 3.0f);
    add_b("mtp.layers.0.mlp.experts.down_proj", {2, 64, 32}, 3.0f);
    write_safetensors_file(full_dir / "model.safetensors", ts);
  }

  auto run_patch = [&](const fs::path& out, const fs::path& src_a, const fs::path& src_b,
                       double alpha) {
    arcjet::pack::PatchMtpOptions opts;
    opts.existing_arcjet_path = base_path.string();
    opts.mtp_source_path = src_a.string();
    opts.mtp_source_b_path = src_b.string();
    opts.mtp_blend_alpha = alpha;
    opts.mtp_blend_alpha_explicit = true;
    opts.output_arcjet_path = out.string();
    std::ostringstream log;
    auto res = arcjet::pack::patch_mtp_checkpoint(opts, log);
    if (!res.ok()) std::fprintf(stderr, "29/32 blend failed: %s\n", res.message().c_str());
    return res;
  };
  auto patched_gate_sample = [&](const fs::path& p) -> double {
    arcjet::pack::ArcjetReader rd;
    if (!rd.open(p.string()).ok()) return -999.0;
    const auto* td = rd.find_tensor("blk.2.ffn_gate_exps.weight");
    if (!td) return -998.0;
    std::vector<uint8_t> raw(static_cast<size_t>(td->byte_size));
    if (!rd.read_tensor("blk.2.ffn_gate_exps.weight", raw.data(), raw.size()).ok()) return -997.0;
    std::vector<float> deq;
    if (!arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 32, 32, 64, raw.data(), deq).ok()) {
      return -996.0;
    }
    return deq[0];
  };

  // A = dense-only Talus (29 canonical tensors), B = full safetensors (32 canonical tensors).
  const auto out_mix = dir / "mix_A_talus_B_st.arcjet";
  auto mix = run_patch(out_mix, talus_dir, full_dir, 0.25);
  ASSERT_TRUE(mix.ok());
  {
    arcjet::pack::ArcjetReader rd;
    ASSERT_TRUE(rd.open(out_mix.string()).ok());
    ASSERT_TRUE(rd.verify_payloads(true).ok());
    for (size_t i = 0; i < base_rd.arenas().size(); ++i) {
      if (base_rd.arenas()[i].layer_start < 2) {
        ASSERT_EQ(rd.arenas()[i].crc32c, base_rd.arenas()[i].crc32c);
      }
    }
    std::vector<float> enorm(64, 0.0f), hnorm(256, 0.0f);
    ASSERT_TRUE(rd.read_tensor("blk.2.nextn.enorm.weight", enorm.data(), enorm.size() * 4).ok());
    ASSERT_TRUE(rd.read_tensor("blk.2.nextn.hnorm.weight", hnorm.data(), hnorm.size() * 4).ok());
    ASSERT_NEAR(enorm[0], 0.25 * 3.0 + 0.75 * 6.0, 1e-5f);  // B HF 5.0 folds to 6.0
    ASSERT_NEAR(hnorm[0], 0.25 * 4.0 + 0.75 * 5.0, 1e-5f);  // B HF 4.0 folds to 5.0
    auto aq = dequant_tensor(rd, "blk.2.attn_q.weight", 64, 64);
    ASSERT_TRUE(!aq.empty());
    ASSERT_NEAR(aq[0], 0.25 * 1.0 + 0.75 * 2.0, 0.05f);
  }
  ASSERT_NEAR(patched_gate_sample(out_mix), 0.25 * base_gate0 + 0.75 * 3.0, 0.15);

  // alpha = 0 -> full active source B (experts from B, not base).
  const auto out_a0 = dir / "mix_alpha0.arcjet";
  ASSERT_TRUE(run_patch(out_a0, talus_dir, full_dir, 0.0).ok());
  {
    arcjet::pack::ArcjetReader rd;
    ASSERT_TRUE(rd.open(out_a0.string()).ok());
    std::vector<float> enorm(64, 0.0f);
    ASSERT_TRUE(rd.read_tensor("blk.2.nextn.enorm.weight", enorm.data(), enorm.size() * 4).ok());
    ASSERT_NEAR(enorm[0], 6.0f, 1e-5f);
    auto aq = dequant_tensor(rd, "blk.2.attn_q.weight", 64, 64);
    ASSERT_TRUE(!aq.empty());
    ASSERT_NEAR(aq[0], 2.0f, 0.05f);
  }
  ASSERT_NEAR(patched_gate_sample(out_a0), 3.0, 0.15);

  // alpha = 1 -> dense-only A active; routed experts fall back to base bytes verbatim.
  const auto out_a1 = dir / "mix_alpha1.arcjet";
  ASSERT_TRUE(run_patch(out_a1, talus_dir, full_dir, 1.0).ok());
  {
    arcjet::pack::ArcjetReader rd;
    ASSERT_TRUE(rd.open(out_a1.string()).ok());
    std::vector<float> enorm(64, 0.0f);
    ASSERT_TRUE(rd.read_tensor("blk.2.nextn.enorm.weight", enorm.data(), enorm.size() * 4).ok());
    ASSERT_NEAR(enorm[0], 3.0f, 1e-5f);
    auto aq = dequant_tensor(rd, "blk.2.attn_q.weight", 64, 64);
    ASSERT_TRUE(!aq.empty());
    ASSERT_NEAR(aq[0], 1.0f, 0.05f);
    const auto* gate = rd.find_tensor("blk.2.ffn_gate_exps.weight");
    ASSERT_TRUE(gate != nullptr);
    ASSERT_EQ(gate->crc32c, base_gate->crc32c);
    std::vector<uint8_t> raw(static_cast<size_t>(gate->byte_size));
    ASSERT_TRUE(rd.read_tensor("blk.2.ffn_gate_exps.weight", raw.data(), raw.size()).ok());
    ASSERT_TRUE(raw == base_gate_raw);
  }

  // Swapped: A = full safetensors, B = dense-only Talus -> experts (1-alpha)*base + alpha*A.
  const auto out_swap = dir / "mix_A_st_B_talus.arcjet";
  auto swap = run_patch(out_swap, full_dir, talus_dir, 0.25);
  ASSERT_TRUE(swap.ok());
  {
    arcjet::pack::ArcjetReader rd;
    ASSERT_TRUE(rd.open(out_swap.string()).ok());
    ASSERT_TRUE(rd.verify_payloads(true).ok());
    std::vector<float> enorm(64, 0.0f), hnorm(256, 0.0f);
    ASSERT_TRUE(rd.read_tensor("blk.2.nextn.enorm.weight", enorm.data(), enorm.size() * 4).ok());
    ASSERT_TRUE(rd.read_tensor("blk.2.nextn.hnorm.weight", hnorm.data(), hnorm.size() * 4).ok());
    ASSERT_NEAR(enorm[0], 0.25 * 6.0 + 0.75 * 3.0, 1e-5f);
    ASSERT_NEAR(hnorm[0], 0.25 * 5.0 + 0.75 * 4.0, 1e-5f);
    auto aq = dequant_tensor(rd, "blk.2.attn_q.weight", 64, 64);
    ASSERT_TRUE(!aq.empty());
    ASSERT_NEAR(aq[0], 0.25 * 2.0 + 0.75 * 1.0, 0.05f);
  }
  ASSERT_NEAR(patched_gate_sample(out_swap), 0.75 * base_gate0 + 0.25 * 3.0, 0.15);
}


ARCJET_TEST(talus_manifest_overflow_and_malformed_entries_rejected) {
  // rows * 4ULL overflow must fail cleanly (no division-by-zero/crash).
  auto r1 = arcjet::pack::parse_talus_dense_manifest(
      "huge f32 4611686018427387904 16 0 16\n", 1024);
  ASSERT_TRUE(!r1.ok());
  ASSERT_EQ(static_cast<int>(r1.error()),
            static_cast<int>(arcjet::ErrorCode::CORRUPT_FORMAT));
  // q8_0 rows * per_row overflow.
  auto r2 = arcjet::pack::parse_talus_dense_manifest(
      "hugeq8 q8_0 1844674407370955161 32 0 34\n", 1024);
  ASSERT_TRUE(!r2.ok());
  // Malformed short line and bad kind.
  ASSERT_TRUE(!arcjet::pack::parse_talus_dense_manifest("bad f32 1\n", 64).ok());
  ASSERT_TRUE(!arcjet::pack::parse_talus_dense_manifest("bad kind 1 4 0 4\n", 64).ok());
}

ARCJET_TEST(patch_mtp_safetensors_fuses_hc_down_inject_preserving_tensor_count) {
  const auto dir = temp_dir("mtp_st_hc_fuse");
  const auto base_path = dir / "base.arcjet";
  const auto patched_path = dir / "patched.arcjet";
  const auto st_path = dir / "mtp_head.safetensors";
  build_base_arcjet(base_path, /*with_mtp_experts=*/true);

  arcjet::pack::ArcjetReader base_rd;
  ASSERT_TRUE(base_rd.open(base_path.string()).ok());
  const size_t base_tensor_count = base_rd.tensors().size();

  // Write HF safetensors MTP head with distinct unfused down (0.5) and inject (-0.25) rows.
  std::vector<StTensorWrite> ts;
  ts.push_back({"mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight", "F32", {32, 256},
                floats_to_bytes(std::vector<float>(32 * 256, 0.5f))});
  ts.push_back({"mtp.layers.0.attn_hyper_connection.block_inject_weight.weight", "F32", {4, 256},
                floats_to_bytes(std::vector<float>(4 * 256, -0.25f))});
  write_safetensors_file(st_path, ts);

  arcjet::pack::PatchMtpOptions opts;
  opts.existing_arcjet_path = base_path.string();
  opts.mtp_source_path = st_path.string();
  opts.output_arcjet_path = patched_path.string();
  std::ostringstream log;
  auto rep = arcjet::pack::patch_mtp_checkpoint(opts, log);
  if (!rep.ok()) std::fprintf(stderr, "patch_mtp_hc_fuse failed: %s\n", rep.message().c_str());
  ASSERT_TRUE(rep.ok());

  arcjet::pack::ArcjetReader rd;
  ASSERT_TRUE(rd.open(patched_path.string()).ok());
  ASSERT_TRUE(rd.verify_payloads(true).ok());
  ASSERT_EQ(rd.tensors().size(), base_tensor_count);
  ASSERT_TRUE(rd.find_tensor("blk.2.hc_attn_down.weight") == nullptr);
  ASSERT_TRUE(rd.find_tensor("blk.2.hc_attn_inject.weight") == nullptr);
  const auto* hc_di = rd.find_tensor("blk.2.hc_attn_down_inject.weight");
  ASSERT_TRUE(hc_di != nullptr);
  ASSERT_EQ(hc_di->shape[0], 36u);
  ASSERT_EQ(hc_di->shape[1], 256u);
  auto di = dequant_tensor(rd, "blk.2.hc_attn_down_inject.weight", 36, 256);
  ASSERT_TRUE(!di.empty());
  ASSERT_NEAR(di[0], 0.5f, 0.05f);
  ASSERT_NEAR(di[31 * 256], 0.5f, 0.05f);
  ASSERT_NEAR(di[32 * 256], -0.25f, 0.05f);
  ASSERT_NEAR(di[35 * 256], -0.25f, 0.05f);
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
