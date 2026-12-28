#include "arcjet/format_io.h"
#include "test_harness.h"

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#ifndef ARCJET_PACK_BIN
#error "ARCJET_PACK_BIN must be defined"
#endif

#ifndef ARCJET_SOURCE_DIR
#error "ARCJET_SOURCE_DIR must be defined"
#endif

namespace {

std::filesystem::path temp_dir(const char* sub) {
  auto dir = std::filesystem::temp_directory_path() / "arcjet_t02_tests" / sub;
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  return dir;
}

void write_u32(std::vector<uint8_t>& buf, uint32_t v) {
  for (int i = 0; i < 4; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFF));
}
void write_u64(std::vector<uint8_t>& buf, uint64_t v) {
  for (int i = 0; i < 8; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFF));
}
void write_str(std::vector<uint8_t>& buf, const std::string& s) {
  write_u64(buf, s.size());
  buf.insert(buf.end(), s.begin(), s.end());
}

}  // namespace

ARCJET_TEST(cli_inspect_pack_verify_roundtrip) {
  const auto dir = temp_dir("cli_e2e");
  const auto gguf_path = dir / "mini-cli.gguf";
  const auto out_dir = dir / "out";

  {
    std::vector<uint8_t> out;
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    write_u32(out, 3);
    write_u64(out, 2);  // tensors
    write_u64(out, 2);  // kvs
    write_str(out, "general.architecture");
    write_u32(out, 8);
    write_str(out, "qwen4exp");
    write_str(out, "qwen4exp.block_count");
    write_u32(out, 4);
    write_u32(out, 2);

    write_str(out, "blk.0.ssm_a");
    write_u32(out, 1);
    write_u64(out, 4);
    write_u32(out, 0);  // F32
    write_u64(out, 0);

    write_str(out, "per_layer_token_embd.weight");
    write_u32(out, 2);
    write_u64(out, 128);
    write_u64(out, 2);
    write_u32(out, 20);  // IQ4_NL
    write_u64(out, 32);

    while (out.size() % 32 != 0) out.push_back(0);
    const size_t base = out.size();
    out.resize(base + 32 + 2 * 72, 0);
    float f = -0.5f;
    std::memcpy(out.data() + base, &f, 4);

    std::ofstream fs(gguf_path, std::ios::binary);
    fs.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
  }

  const std::string bin = ARCJET_PACK_BIN;
  const std::string cmd_inspect =
      "\"" + bin + "\" --inspect \"" + gguf_path.string() + "\" > \"" + (dir / "inspect.txt").string() + "\"";
  ASSERT_EQ(std::system(cmd_inspect.c_str()), 0);

  const std::string cmd_pack =
      "\"" + bin + "\" pack \"" + gguf_path.string() + "\" -o \"" + out_dir.string() +
      "\" --stem test-cli --profile preserve-gguf";
  ASSERT_EQ(std::system(cmd_pack.c_str()), 0);

  const auto arcjet_file = out_dir / "test-cli.arcjet";
  const auto engram_file = out_dir / "test-cli.arcjet-engram";
  ASSERT_TRUE(std::filesystem::exists(arcjet_file));
  ASSERT_TRUE(std::filesystem::exists(engram_file));

  const std::string cmd_verify =
      "\"" + bin + "\" verify \"" + arcjet_file.string() + "\" --engram \"" + engram_file.string() + "\"";
  ASSERT_EQ(std::system(cmd_verify.c_str()), 0);

  const std::string cmd_inspect_out =
      "\"" + bin + "\" inspect \"" + arcjet_file.string() + "\" > \"" + (dir / "inspect_arcjet.txt").string() + "\"";
  ASSERT_EQ(std::system(cmd_inspect_out.c_str()), 0);

  // Verify new containers carry kLocalityOrdered | kMoeExpertInterleaved flags
  {
    arcjet::pack::ArcjetReader rd;
    ASSERT_TRUE(rd.open(arcjet_file.string()).ok());
    ASSERT_TRUE((rd.header().flags & arcjet::header_flags::kLocalityOrdered) != 0);
    ASSERT_TRUE((rd.header().flags & arcjet::header_flags::kMoeExpertInterleaved) != 0);
  }

  // Test lossless .arcjet -> .arcjet locality repack from a legacy container (flags = 0)
  const auto legacy_file = dir / "legacy.arcjet";
  {
    arcjet::pack::ArcjetWriter lw;
    arcjet::ArcjetModelConfig cfg{};
    cfg.num_hidden_layers = 1;
    cfg.num_experts = 4;
    std::array<uint8_t, 32> sha{};
    ASSERT_TRUE(lw.open(legacy_file.string(), cfg, 0, sha).ok());
    auto t_g = lw.add_tensor_plan(
        {"blk.0.ffn_gate_exps.weight", arcjet::ArcjetDType::W4_XE,
         arcjet::ArcjetLayout::XE_SG8_NIBBLE, 3, 32, {4, 16, 64, 0}, 2048, 0, 1});
    auto t_u = lw.add_tensor_plan(
        {"blk.0.ffn_up_exps.weight", arcjet::ArcjetDType::W4_XE,
         arcjet::ArcjetLayout::XE_SG8_NIBBLE, 3, 32, {4, 16, 64, 0}, 2048, 0, 1});
    auto t_d = lw.add_tensor_plan(
        {"blk.0.ffn_down_exps.weight", arcjet::ArcjetDType::W4_XE,
         arcjet::ArcjetLayout::XE_SG8_NIBBLE, 3, 32, {4, 64, 16, 0}, 2048, 0, 1});
    ASSERT_TRUE(t_g.ok() && t_u.ok() && t_d.ok());
    ASSERT_TRUE(lw.begin_arenas().ok());
    std::vector<uint8_t> dg(2048), du(2048), dd(2048);
    for (size_t i = 0; i < 2048; ++i) {
      dg[i] = static_cast<uint8_t>((i + 1) & 0xFF);
      du[i] = static_cast<uint8_t>((i + 7) & 0xFF);
      dd[i] = static_cast<uint8_t>((i + 19) & 0xFF);
    }
    ASSERT_TRUE(lw.write_tensor(t_g.value(), dg.data(), dg.size()).ok());
    ASSERT_TRUE(lw.write_tensor(t_u.value(), du.data(), du.size()).ok());
    ASSERT_TRUE(lw.write_tensor(t_d.value(), dd.data(), dd.size()).ok());
    ASSERT_TRUE(lw.finalize().ok());
  }

  const auto repack_dir = dir / "repack_out";
  const std::string cmd_repack =
      "\"" + bin + "\" pack \"" + legacy_file.string() + "\" -o \"" + repack_dir.string() +
      "\" --stem repacked-loc --no-engram";
  ASSERT_EQ(std::system(cmd_repack.c_str()), 0);
  const auto repacked_file = repack_dir / "repacked-loc.arcjet";
  ASSERT_TRUE(std::filesystem::exists(repacked_file));

  arcjet::pack::ArcjetReader rd_old, rd_new;
  ASSERT_TRUE(rd_old.open(legacy_file.string()).ok());
  ASSERT_TRUE(rd_new.open(repacked_file.string()).ok());
  ASSERT_TRUE(rd_new.verify_payloads(true).ok());
  ASSERT_TRUE((rd_new.header().flags & arcjet::header_flags::kLocalityOrdered) != 0);
  ASSERT_TRUE((rd_new.header().flags & arcjet::header_flags::kMoeExpertInterleaved) != 0);
  for (const char* nm : {"blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight"}) {
    std::vector<uint8_t> a(2048), b(2048);
    ASSERT_TRUE(rd_old.read_tensor(nm, a.data(), a.size()).ok());
    ASSERT_TRUE(rd_new.read_tensor(nm, b.data(), b.size()).ok());
    ASSERT_TRUE(a == b);
    const auto* td = rd_new.find_tensor(nm);
    ASSERT_TRUE(td != nullptr);
    ASSERT_EQ(td->shape[3], 1536ULL);  // 3 * 512B contiguous per expert
  }
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
