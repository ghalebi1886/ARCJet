#include "arcjet/checksum.h"
#include "arcjet/dflash2_pack.h"
#include "arcjet/format_io.h"
#include "arcjet/repack_xe.h"
#include "arcjet/safetensors_reader.h"
#include "test_harness.h"

#include <fcntl.h>
#include <unistd.h>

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
  auto dir = fs::temp_directory_path() / "arcjet_v16_dflash2_tests" / sub;
  fs::remove_all(dir);
  fs::create_directories(dir);
  return dir;
}

struct Expected {
  std::string name;
  std::vector<uint64_t> shape;
};

std::vector<Expected> expected_dflash2_tensors() {
  const uint64_t H = 2048, FF = 6144, V = 248320, R = 256;
  const uint64_t Q = 16 * 128, KV = 2 * 128;
  std::vector<Expected> out;
  out.push_back({"candidate_selector.hidden_projection.weight", {R, H}});
  out.push_back({"candidate_selector.predecessor_codebook", {V, R}});
  out.push_back({"candidate_selector.successor_codebook", {V, R}});
  out.push_back({"fc.weight", {H, 5 * H}});
  out.push_back({"hidden_norm.weight", {H}});
  for (uint64_t l = 0; l < 5; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    out.push_back({p + "attention_conv.base_kernel", {2, 2, H}});
    out.push_back({p + "attention_conv.kernel_projection.weight", {512, H}});
    out.push_back({p + "input_layernorm.weight", {H}});
    out.push_back({p + "mlp.down_proj.weight", {H, FF}});
    out.push_back({p + "mlp.gate_proj.weight", {FF, H}});
    out.push_back({p + "mlp.up_proj.weight", {FF, H}});
    out.push_back({p + "mlp_conv.base_kernel", {2, 2, H}});
    out.push_back({p + "mlp_conv.kernel_projection.weight", {512, H}});
    out.push_back({p + "post_attention_layernorm.weight", {H}});
    out.push_back({p + "self_attn.k_norm.weight", {128}});
    out.push_back({p + "self_attn.k_proj.weight", {KV, H}});
    out.push_back({p + "self_attn.o_proj.weight", {H, Q}});
    out.push_back({p + "self_attn.q_norm.weight", {128}});
    out.push_back({p + "self_attn.q_proj.weight", {Q, H}});
    out.push_back({p + "self_attn.v_proj.weight", {KV, H}});
  }
  out.push_back({"norm.weight", {H}});
  return out;
}

std::vector<uint8_t> bf16_pattern(size_t count, float v) {
  std::vector<uint8_t> out(count * 2);
  uint32_t u = 0;
  std::memcpy(&u, &v, 4);
  const uint16_t b = static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
  for (size_t i = 0; i < count; ++i) std::memcpy(out.data() + i * 2, &b, 2);
  return out;
}

struct Entry {
  std::string name;
  std::vector<uint64_t> shape;
  uint64_t offset = 0;
  uint64_t bytes = 0;
};

std::vector<Entry> write_sparse_dflash2_safetensors(const fs::path& path) {
  const auto expected = expected_dflash2_tensors();
  std::vector<Entry> entries;
  uint64_t off = 0;
  for (const auto& e : expected) {
    uint64_t n = 1;
    for (uint64_t d : e.shape) n *= d;
    entries.push_back({e.name, e.shape, off, n * 2});
    off += n * 2;
  }
  ASSERT_EQ(off, 790317568u);

  std::ostringstream hdr;
  hdr << "{";
  for (size_t i = 0; i < entries.size(); ++i) {
    const auto& e = entries[i];
    if (i) hdr << ",";
    hdr << "\"" << e.name << "\":{\"dtype\":\"BF16\",\"shape\":[";
    for (size_t d = 0; d < e.shape.size(); ++d) {
      if (d) hdr << ",";
      hdr << e.shape[d];
    }
    hdr << "],\"data_offsets\":[" << e.offset << "," << (e.offset + e.bytes) << "]}";
  }
  hdr << "}";
  std::string hstr = hdr.str();
  while ((hstr.size() % 8) != 0) hstr.push_back(' ');
  const uint64_t hlen = hstr.size();
  const uint64_t data_base = 8 + hlen;
  const uint64_t total_size = data_base + off;

  const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
  ASSERT_TRUE(fd >= 0);
  ASSERT_TRUE(::ftruncate(fd, static_cast<off_t>(total_size)) == 0);
  ASSERT_TRUE(::pwrite(fd, &hlen, 8, 0) == 8);
  ASSERT_TRUE(::pwrite(fd, hstr.data(), static_cast<size_t>(hlen), 8) ==
              static_cast<ssize_t>(hlen));

  auto patch_bf16 = [&](const std::string& name, size_t count, float v) {
    for (const auto& e : entries) {
      if (e.name == name) {
        const auto bytes = bf16_pattern(count, v);
        ASSERT_TRUE(::pwrite(fd, bytes.data(), bytes.size(),
                             static_cast<off_t>(data_base + e.offset)) ==
                    static_cast<ssize_t>(bytes.size()));
        return;
      }
    }
    ASSERT_TRUE(false);
  };
  patch_bf16("hidden_norm.weight", 2048, 0.5f);
  patch_bf16("norm.weight", 2048, 0.25f);
  patch_bf16("layers.0.attention_conv.base_kernel", 2 * 2 * 2048, 0.25f);
  patch_bf16("layers.0.self_attn.q_proj.weight", 2048, 1.0f);
  patch_bf16("candidate_selector.hidden_projection.weight", 2048, 0.5f);
  patch_bf16("fc.weight", 10240, 0.5f);
  ::close(fd);
  return entries;
}


struct Dflash2DirSnap {
  arcjet::ArcjetDflash2Header header{};
  arcjet::ArcjetDflash2Config config{};
  std::vector<arcjet::ArcjetArenaDesc> arenas;
  std::vector<arcjet::ArcjetTensorDesc> tensors;
};

Dflash2DirSnap read_dflash2_dir(const fs::path& path) {
  Dflash2DirSnap s;
  std::ifstream ifs(path, std::ios::binary);
  ifs.read(reinterpret_cast<char*>(&s.header), sizeof(s.header));
  ifs.read(reinterpret_cast<char*>(&s.config), sizeof(s.config));
  s.arenas.resize(s.header.arena_count);
  s.tensors.resize(s.header.tensor_count);
  ifs.read(reinterpret_cast<char*>(s.arenas.data()),
           static_cast<std::streamsize>(s.arenas.size() * sizeof(arcjet::ArcjetArenaDesc)));
  ifs.read(reinterpret_cast<char*>(s.tensors.data()),
           static_cast<std::streamsize>(s.tensors.size() * sizeof(arcjet::ArcjetTensorDesc)));
  return s;
}

void write_dflash2_dir(const fs::path& path, Dflash2DirSnap s, bool refresh_crc) {
  if (refresh_crc) {
    uint32_t dir_crc = arcjet::pack::crc32c(&s.config, sizeof(s.config), 0);
    dir_crc = arcjet::pack::crc32c(s.arenas.data(),
                                   s.arenas.size() * sizeof(arcjet::ArcjetArenaDesc), dir_crc);
    dir_crc = arcjet::pack::crc32c(s.tensors.data(),
                                   s.tensors.size() * sizeof(arcjet::ArcjetTensorDesc), dir_crc);
    s.header.directory_crc32c = dir_crc;
    s.header.header_crc32c = arcjet::pack::crc32c(
        &s.header, offsetof(arcjet::ArcjetDflash2Header, header_crc32c), 0);
  }
  std::fstream fs(path, std::ios::in | std::ios::out | std::ios::binary);
  fs.seekp(0);
  fs.write(reinterpret_cast<const char*>(&s.header), sizeof(s.header));
  fs.write(reinterpret_cast<const char*>(&s.config), sizeof(s.config));
  fs.write(reinterpret_cast<const char*>(s.arenas.data()),
           static_cast<std::streamsize>(s.arenas.size() * sizeof(arcjet::ArcjetArenaDesc)));
  fs.write(reinterpret_cast<const char*>(s.tensors.data()),
           static_cast<std::streamsize>(s.tensors.size() * sizeof(arcjet::ArcjetTensorDesc)));
  fs.flush();
}

int run_cmd(const std::string& cmd, const fs::path& log_path) {
  const std::string full = cmd + " > '" + log_path.string() + "' 2>&1";
  const int rc = std::system(full.c_str());
  return rc;
}

std::string slurp(const fs::path& p) {
  std::ifstream ifs(p);
  return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
}

}  // namespace

ARCJET_TEST(pack_dflash2_81_tensor_bf16_checkpoint_to_verified_container) {
  const auto dir = temp_dir("pack_dflash2");
  const auto st_path = dir / "model.safetensors";
  const auto out_path = dir / "qwen4-35b-a3b-dflash2.arcjet-dflash2";
  const auto entries = write_sparse_dflash2_safetensors(st_path);
  ASSERT_EQ(entries.size(), 81u);

  arcjet::pack::Dflash2PackOptions opts;
  opts.input_path = st_path.string();
  opts.output_path = out_path.string();
  std::ostringstream log;
  auto res = arcjet::pack::pack_dflash2_checkpoint(opts, log);
  if (!res.ok()) std::fprintf(stderr, "dflash2 pack failed: %s\n", res.message().c_str());
  ASSERT_TRUE(res.ok());
  const auto& rep = res.value();
  ASSERT_EQ(rep.tensor_count, 81u);
  ASSERT_TRUE(rep.arena_count >= 1u);
  ASSERT_EQ(rep.container_bytes, fs::file_size(out_path));

  arcjet::pack::ArcjetDflash2Reader rd;
  ASSERT_TRUE(rd.open(out_path.string()).ok());
  ASSERT_TRUE(rd.verify_payloads(true).ok());
  ASSERT_EQ(rd.tensors().size(), 81u);
  const auto& cfg = rd.config();
  ASSERT_EQ(cfg.num_hidden_layers, 5u);
  ASSERT_EQ(cfg.hidden_size, 2048u);
  ASSERT_EQ(cfg.intermediate_size, 6144u);
  ASSERT_EQ(cfg.vocab_size, 248320u);
  ASSERT_EQ(cfg.selector_rank, 256u);
  ASSERT_EQ(cfg.target_layer_ids[0], 19u);
  ASSERT_EQ(cfg.target_layer_ids[4], 35u);

  // 2 MiB aligned arenas within 2 GiB.
  for (const auto& a : rd.arenas()) {
    ASSERT_EQ(a.file_offset % arcjet::kArcjetArenaAlignment, 0u);
    ASSERT_TRUE(a.byte_size <= arcjet::kArcjetMaxArenaBytes);
  }

  // Encoding policy: W4_XE g32 linear projections, W8_XE g32 codebooks/small projections,
  // FP32 norms and conv base kernels.
  const auto* fc = rd.find_tensor("fc.weight");
  ASSERT_TRUE(fc != nullptr);
  ASSERT_EQ(fc->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::W4_XE));
  ASSERT_EQ(fc->layout, static_cast<uint16_t>(arcjet::ArcjetLayout::XE_SG8_NIBBLE));
  ASSERT_EQ(fc->quant_group_size, 32u);
  ASSERT_EQ(fc->byte_size,
            arcjet::pack::xe_packed_matrix_bytes(arcjet::ArcjetDType::W4_XE, 2048, 10240, 32, 1));

  const char* w4_names[] = {"layers.0.self_attn.q_proj.weight", "layers.4.mlp.down_proj.weight",
                            "layers.2.attention_conv.kernel_projection.weight"};
  for (const char* nm : w4_names) {
    const auto* td = rd.find_tensor(nm);
    ASSERT_TRUE(td != nullptr);
    ASSERT_EQ(td->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::W4_XE));
    ASSERT_EQ(td->quant_group_size, 32u);
  }
  const auto* pred = rd.find_tensor("candidate_selector.predecessor_codebook");
  ASSERT_TRUE(pred != nullptr);
  ASSERT_EQ(pred->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::W8_XE));
  ASSERT_EQ(pred->quant_group_size, 32u);
  ASSERT_EQ(pred->byte_size,
            arcjet::pack::xe_packed_matrix_bytes(arcjet::ArcjetDType::W8_XE, 248320, 256, 32, 1));
  const auto* sel = rd.find_tensor("candidate_selector.hidden_projection.weight");
  ASSERT_TRUE(sel != nullptr);
  ASSERT_EQ(sel->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::W8_XE));
  ASSERT_EQ(sel->quant_group_size, 32u);

  const auto* hn = rd.find_tensor("hidden_norm.weight");
  ASSERT_TRUE(hn != nullptr);
  ASSERT_EQ(hn->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::FP32));
  std::vector<float> hn_vals(2048, 0.0f);
  ASSERT_TRUE(rd.read_tensor("hidden_norm.weight", hn_vals.data(), hn_vals.size() * 4).ok());
  ASSERT_NEAR(hn_vals[0], 0.5f, 1e-6f);
  const auto* conv = rd.find_tensor("layers.0.attention_conv.base_kernel");
  ASSERT_TRUE(conv != nullptr);
  ASSERT_EQ(conv->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::FP32));
  std::vector<float> conv_vals(8192, 0.0f);
  ASSERT_TRUE(
      rd.read_tensor("layers.0.attention_conv.base_kernel", conv_vals.data(), conv_vals.size() * 4)
          .ok());
  ASSERT_NEAR(conv_vals[0], 0.25f, 1e-6f);

  // Round-trip dequant of patched nonzero rows.
  {
    std::vector<uint8_t> raw(static_cast<size_t>(fc->byte_size));
    ASSERT_TRUE(rd.read_tensor("fc.weight", raw.data(), raw.size()).ok());
    std::vector<float> deq;
    ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 32, 2048, 10240,
                                                raw.data(), deq)
                    .ok());
    ASSERT_NEAR(deq[0], 0.5f, 0.12f);
    const auto* q = rd.find_tensor("layers.0.self_attn.q_proj.weight");
    ASSERT_TRUE(q != nullptr);
    std::vector<uint8_t> qraw(static_cast<size_t>(q->byte_size));
    ASSERT_TRUE(rd.read_tensor("layers.0.self_attn.q_proj.weight", qraw.data(), qraw.size()).ok());
    std::vector<float> qdeq;
    ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 32, 2048, 2048,
                                                qraw.data(), qdeq)
                    .ok());
    ASSERT_NEAR(qdeq[0], 1.0f, 0.15f);
  }

  // Reader hardening: unterminated tensor name and unaligned arena_offset are rejected.
  {
    const Dflash2DirSnap orig = read_dflash2_dir(out_path);
    auto idx_of = [&](const Dflash2DirSnap& s, const std::string& nm) -> size_t {
      for (size_t i = 0; i < s.tensors.size(); ++i) {
        if (nm == s.tensors[i].name) return i;
      }
      return s.tensors.size();
    };
    // 1. Unterminated name (no NUL in name[64]).
    {
      Dflash2DirSnap s = orig;
      const size_t i = idx_of(s, "fc.weight");
      ASSERT_TRUE(i < s.tensors.size());
      std::memset(s.tensors[i].name, 'A', sizeof(s.tensors[i].name));
      write_dflash2_dir(out_path, s, true);
      arcjet::pack::ArcjetDflash2Reader bad;
      auto r = bad.open(out_path.string());
      ASSERT_TRUE(!r.ok());
      ASSERT_EQ(static_cast<int>(r.error()), static_cast<int>(arcjet::ErrorCode::CORRUPT_FORMAT));
      write_dflash2_dir(out_path, orig, false);
    }
    // 2. ROW_MAJOR FP32 tensor arena_offset not 64-byte aligned.
    {
      Dflash2DirSnap s = orig;
      const size_t i = idx_of(s, "hidden_norm.weight");
      ASSERT_TRUE(i < s.tensors.size());
      s.tensors[i].arena_offset += 1;
      write_dflash2_dir(out_path, s, true);
      arcjet::pack::ArcjetDflash2Reader bad;
      auto r = bad.open(out_path.string());
      ASSERT_TRUE(!r.ok());
      ASSERT_EQ(static_cast<int>(r.error()), static_cast<int>(arcjet::ErrorCode::CORRUPT_FORMAT));
      write_dflash2_dir(out_path, orig, false);
    }
    // 3. W4_XE tensor arena_offset 64-byte aligned but not 256-byte aligned.
    {
      Dflash2DirSnap s = orig;
      const size_t i = idx_of(s, "fc.weight");
      ASSERT_TRUE(i < s.tensors.size());
      s.tensors[i].arena_offset += 64;
      write_dflash2_dir(out_path, s, true);
      arcjet::pack::ArcjetDflash2Reader bad;
      auto r = bad.open(out_path.string());
      ASSERT_TRUE(!r.ok());
      ASSERT_EQ(static_cast<int>(r.error()), static_cast<int>(arcjet::ErrorCode::CORRUPT_FORMAT));
      write_dflash2_dir(out_path, orig, false);
    }
    arcjet::pack::ArcjetDflash2Reader ok;
    ASSERT_TRUE(ok.open(out_path.string()).ok());
    ASSERT_TRUE(ok.verify_payloads(true).ok());
  }

  // Corruption detection: flipping a payload byte breaks arena CRC32C and payload SHA-256.
  {
    const auto& arena = rd.arenas()[0];
    std::fstream f(out_path, std::ios::in | std::ios::out | std::ios::binary);
    const uint64_t pos = arena.file_offset + arena.byte_size - 1;
    f.seekg(static_cast<std::streamoff>(pos));
    char orig = 0;
    f.read(&orig, 1);
    const char flipped = static_cast<char>(orig ^ 0x5A);
    f.seekp(static_cast<std::streamoff>(pos));
    f.write(&flipped, 1);
    f.flush();
    f.close();

    arcjet::pack::ArcjetDflash2Reader bad;
    ASSERT_TRUE(bad.open(out_path.string()).ok());
    auto vr = bad.verify_payloads(true);
    ASSERT_TRUE(!vr.ok());
    ASSERT_EQ(static_cast<int>(vr.error()),
              static_cast<int>(arcjet::ErrorCode::CHECKSUM_MISMATCH));

    std::fstream g(out_path, std::ios::in | std::ios::out | std::ios::binary);
    g.seekp(static_cast<std::streamoff>(pos));
    g.write(&orig, 1);
    g.flush();
    g.close();
    ASSERT_TRUE(rd.verify_payloads(true).ok());
  }

  // CLI verify/inspect accept .arcjet-dflash2 containers.
  {
    const fs::path clog = dir / "cli_verify.log";
    const std::string bin = ARCJET_PACK_BIN;
    ASSERT_EQ(run_cmd("'" + bin + "' verify '" + out_path.string() + "'", clog), 0);
    const std::string out = slurp(clog);
    ASSERT_TRUE(out.find("PASS:") != std::string::npos);
    ASSERT_TRUE(out.find("dflash2") != std::string::npos);
  }
  {
    const fs::path clog = dir / "cli_inspect.log";
    const std::string bin = ARCJET_PACK_BIN;
    ASSERT_EQ(run_cmd("'" + bin + "' inspect '" + out_path.string() + "'", clog), 0);
    const std::string out = slurp(clog);
    ASSERT_TRUE(out.find("dflash2") != std::string::npos);
    ASSERT_TRUE(out.find("fc.weight") != std::string::npos);
  }
  // CLI accepts both --pack-dflash2 and pack-dflash2 subcommand forms (error path is clean).
  {
    const fs::path clog = dir / "cli_missing.log";
    const std::string bin = ARCJET_PACK_BIN;
    const std::string missing = (dir / "does_not_exist").string();
    ASSERT_TRUE(run_cmd("'" + bin + "' --pack-dflash2 '" + missing + "' -o '" +
                            (dir / "o1.arcjet-dflash2").string() + "'", clog) != 0);
    ASSERT_TRUE(slurp(clog).find("Unknown subcommand") == std::string::npos);
    ASSERT_TRUE(run_cmd("'" + bin + "' pack-dflash2 '" + missing + "' -o '" +
                            (dir / "o2.arcjet-dflash2").string() + "'", clog) != 0);
    ASSERT_TRUE(slurp(clog).find("Unknown subcommand") == std::string::npos);
    ASSERT_TRUE(run_cmd("'" + bin + "' pack '" + missing + "' -o '" + dir.string() +
                            "' --pack-dflash2", clog) != 0);
    ASSERT_TRUE(slurp(clog).find("Unknown pack option") == std::string::npos);
    ASSERT_TRUE(run_cmd("'" + bin + "' --pack-dflash2 '" + missing + "' -o '" +
                            (dir / "o3.arcjet-dflash2").string() +
                            "' --dflash2-codebook-quant w4", clog) != 0);
    ASSERT_TRUE(slurp(clog).find("Unknown pack-dflash2 option") == std::string::npos);
    ASSERT_TRUE(run_cmd("'" + bin + "' --pack-dflash2 '" + missing + "' -o '" +
                            (dir / "o4.arcjet-dflash2").string() +
                            "' --dflash2-codebook-quant bogus", clog) != 0);
  }
}

ARCJET_TEST(pack_dflash2_w4_codebook_quant_packs_under_250_mib) {
  const auto dir = temp_dir("pack_dflash2_w4");
  const auto st_path = dir / "model.safetensors";
  const auto out_path = dir / "qwen4-35b-a3b-dflash2-w4.arcjet-dflash2";
  const auto entries = write_sparse_dflash2_safetensors(st_path);
  ASSERT_EQ(entries.size(), 81u);

  arcjet::pack::Dflash2PackOptions opts;
  opts.input_path = st_path.string();
  opts.output_path = out_path.string();
  opts.codebook_quant = arcjet::pack::Dflash2CodebookQuant::W4_XE;
  std::ostringstream log;
  auto res = arcjet::pack::pack_dflash2_checkpoint(opts, log);
  if (!res.ok()) std::fprintf(stderr, "dflash2 w4 pack failed: %s\n", res.message().c_str());
  ASSERT_TRUE(res.ok());
  ASSERT_TRUE(res.value().container_bytes <= 250ULL * 1024ULL * 1024ULL);
  arcjet::pack::ArcjetDflash2Reader rd;
  ASSERT_TRUE(rd.open(out_path.string()).ok());
  ASSERT_TRUE(rd.verify_payloads(true).ok());
  const auto* pred = rd.find_tensor("candidate_selector.predecessor_codebook");
  const auto* succ = rd.find_tensor("candidate_selector.successor_codebook");
  ASSERT_TRUE(pred != nullptr && succ != nullptr);
  ASSERT_EQ(pred->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::W4_XE));
  ASSERT_EQ(succ->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::W4_XE));
  ASSERT_EQ(pred->quant_group_size, 32u);
  ASSERT_EQ(pred->byte_size,
            arcjet::pack::xe_packed_matrix_bytes(arcjet::ArcjetDType::W4_XE, 248320, 256, 32, 1));
  const auto* fp32_norm = rd.find_tensor("hidden_norm.weight");
  ASSERT_TRUE(fp32_norm != nullptr);
  ASSERT_EQ(fp32_norm->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::FP32));
  const auto* sel = rd.find_tensor("candidate_selector.hidden_projection.weight");
  ASSERT_TRUE(sel != nullptr);
  ASSERT_EQ(sel->dtype, static_cast<uint16_t>(arcjet::ArcjetDType::W8_XE));
}

ARCJET_TEST(pack_dflash2_rejects_wrong_manifest) {
  const auto dir = temp_dir("pack_dflash2_bad");
  const auto bad_dir = dir / "bad";
  fs::create_directories(bad_dir);
  {
    std::ofstream cf(bad_dir / "config.json");
    cf << R"({"text_config":{"num_hidden_layers":1}})" ;
  }
  std::ostringstream hdr;
  hdr << "{\"fc.weight\":{\"dtype\":\"BF16\",\"shape\":[2,4],\"data_offsets\":[0,16]}}";
  std::string hs = hdr.str();
  while ((hs.size() % 8) != 0) hs.push_back(' ');
  {
    std::ofstream ofs(bad_dir / "model.safetensors", std::ios::binary);
    const uint64_t hl = hs.size();
    ofs.write(reinterpret_cast<const char*>(&hl), 8);
    ofs.write(hs.data(), static_cast<std::streamsize>(hs.size()));
    std::vector<uint8_t> zeros(16, 0);
    ofs.write(reinterpret_cast<const char*>(zeros.data()), 16);
  }

  arcjet::pack::Dflash2PackOptions opts;
  opts.input_path = bad_dir.string();
  opts.output_path = (dir / "bad.arcjet-dflash2").string();
  std::ostringstream log;
  auto res = arcjet::pack::pack_dflash2_checkpoint(opts, log);
  ASSERT_TRUE(!res.ok());
  ASSERT_EQ(static_cast<int>(res.error()),
            static_cast<int>(arcjet::ErrorCode::INVALID_ARGUMENT));
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
