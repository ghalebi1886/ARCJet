#include "arcjet/checksum.h"
#include "arcjet/format_io.h"
#include "test_harness.h"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

namespace {

std::filesystem::path temp_path(const char* name) {
  auto dir = std::filesystem::temp_directory_path() / "arcjet_t02_tests";
  std::filesystem::create_directories(dir);
  return dir / name;
}

void flip_byte_at(const std::filesystem::path& path, std::uint64_t offset) {
  std::fstream fs(path, std::ios::in | std::ios::out | std::ios::binary);
  ASSERT_TRUE(fs.is_open());
  fs.seekg(static_cast<std::streamoff>(offset));
  char b = 0;
  fs.read(&b, 1);
  ASSERT_TRUE(fs.good());
  b ^= static_cast<char>(0x5A);
  fs.seekp(static_cast<std::streamoff>(offset));
  fs.write(&b, 1);
  fs.flush();
}

}  // namespace

ARCJET_TEST(crc32c_and_sha256_known_vectors) {
  // Castagnoli CRC32C of "123456789" is 0xE3069283.
  const char* vec = "123456789";
  ASSERT_EQ(arcjet::pack::crc32c(vec, 9), 0xE3069283u);
  ASSERT_EQ(arcjet::pack::crc32c("", 0), 0x00000000u);

  // Incremental CRC32C must match one-shot.
  uint32_t c = arcjet::pack::crc32c(vec, 4);
  c = arcjet::pack::crc32c(vec + 4, 5, c);
  ASSERT_EQ(c, 0xE3069283u);

  // NIST SHA-256("abc") = ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad
  const auto abc_hash = arcjet::pack::Sha256::hash("abc", 3);
  const std::array<uint8_t, 32> expected_abc = {
      0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40,
      0xde, 0x5d, 0xae, 0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17,
      0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61, 0xf2, 0x00, 0x15, 0xad};
  ASSERT_TRUE(abc_hash == expected_abc);
}

ARCJET_TEST(arcjet_roundtrip_alignment_and_arena_splitting) {
  const auto out = temp_path("test_split.arcjet");
  std::filesystem::remove(out);

  // Configure 4 MiB max arena size to verify multi-arena splitting deterministically.
  constexpr uint64_t kTestMaxArena = 4ULL * 1024 * 1024;
  arcjet::pack::ArcjetWriter writer(kTestMaxArena);

  arcjet::ArcjetModelConfig cfg{};
  std::array<uint8_t, 32> src_sha{};
  src_sha[0] = 0x42;
  const std::vector<uint8_t> kv = {'{', '"', 'v', '"', ':', '1', '}'};
  auto res = writer.open(out.string(), cfg, arcjet::header_flags::kHasMtp, src_sha, kv);
  ASSERT_TRUE(res.ok());

  // Arena 0 tensor: 1 MiB
  const uint64_t sz1 = 1ULL * 1024 * 1024;
  // Backbone layer 0 tensor: 2.5 MiB
  const uint64_t sz2 = 2560ULL * 1024;
  // Backbone layer 1 tensor: 2.5 MiB (exceeds 4 MiB if combined with layer 0 -> must split!)
  const uint64_t sz3 = 2560ULL * 1024;
  // MTP tensor: 128 KiB (must go into final dedicated MTP arena)
  const uint64_t sz4 = 128ULL * 1024;

  auto t0 = writer.add_tensor_plan(
      {"token_embd.weight", arcjet::ArcjetDType::FP16_XE, arcjet::ArcjetLayout::XE_VNNI2,
       2, 0, {64, 8192, 0, 0}, sz1, 0, 0});
  auto t1 = writer.add_tensor_plan(
      {"blk.0.attn_q.weight", arcjet::ArcjetDType::W8_XE, arcjet::ArcjetLayout::XE_VNNI4,
       2, 32, {64, 40960, 0, 0}, sz2, 0, 1});
  auto t2 = writer.add_tensor_plan(
      {"blk.1.attn_q.weight", arcjet::ArcjetDType::W4_XE, arcjet::ArcjetLayout::XE_SG8_NIBBLE,
       2, 32, {64, 40960, 0, 0}, sz3, 1, 1});
  auto t3 = writer.add_tensor_plan(
      {"blk.40.nextn.eh_proj.weight", arcjet::ArcjetDType::FP32, arcjet::ArcjetLayout::ROW_MAJOR,
       2, 0, {64, 512, 0, 0}, sz4, 40, 2});
  ASSERT_TRUE(t0.ok() && t1.ok() && t2.ok() && t3.ok());
  ASSERT_TRUE(writer.begin_arenas().ok());

  std::vector<uint8_t> d0(sz1, 0x11);
  std::vector<uint8_t> d1(sz2, 0x22);
  std::vector<uint8_t> d2(sz3, 0x33);
  std::vector<uint8_t> d3(sz4, 0x44);
  for (size_t i = 0; i < d1.size(); ++i) d1[i] = static_cast<uint8_t>((i * 13) & 0xFF);

  ASSERT_TRUE(writer.write_tensor(t0.value(), d0.data(), d0.size()).ok());
  ASSERT_TRUE(writer.write_tensor(t1.value(), d1.data(), d1.size()).ok());
  ASSERT_TRUE(writer.write_tensor(t2.value(), d2.data(), d2.size()).ok());
  ASSERT_TRUE(writer.write_tensor(t3.value(), d3.data(), d3.size()).ok());
  ASSERT_TRUE(writer.finalize().ok());

  // Verify with ArcjetReader
  arcjet::pack::ArcjetReader reader;
  ASSERT_TRUE(reader.open(out.string()).ok());
  ASSERT_TRUE(reader.verify_payloads(true).ok());
  ASSERT_EQ(reader.arenas().size(), 4u);
  ASSERT_EQ(reader.tensors().size(), 4u);
  ASSERT_TRUE(reader.metadata_kv() == kv);

  for (const auto& arena : reader.arenas()) {
    ASSERT_EQ(arena.file_offset % arcjet::kArcjetArenaAlignment, 0ULL);
    ASSERT_TRUE(arena.byte_size <= kTestMaxArena);
  }
  for (const auto& t : reader.tensors()) {
    ASSERT_EQ(t.arena_offset % arcjet::kArcjetTensorAlignment, 0ULL);
    if (t.layout != static_cast<uint16_t>(arcjet::ArcjetLayout::ROW_MAJOR)) {
      ASSERT_EQ(t.arena_offset % arcjet::kArcjetXmxTensorAlignment, 0ULL);
    }
  }

  std::vector<uint8_t> read_d1(sz2);
  ASSERT_TRUE(reader.read_tensor("blk.0.attn_q.weight", read_d1.data(), read_d1.size()).ok());
  ASSERT_TRUE(read_d1 == d1);
}

ARCJET_TEST(arcjet_detects_corrupted_header_directory_and_payload) {
  const auto out = temp_path("test_corrupt.arcjet");
  std::filesystem::remove(out);

  {
    arcjet::pack::ArcjetWriter writer;
    arcjet::ArcjetModelConfig cfg{};
    std::array<uint8_t, 32> src_sha{};
    ASSERT_TRUE(writer.open(out.string(), cfg, 0, src_sha).ok());
    auto tid = writer.add_tensor_plan(
        {"blk.0.ssm_a", arcjet::ArcjetDType::FP32, arcjet::ArcjetLayout::ROW_MAJOR,
         1, 0, {32, 0, 0, 0}, 128, 0, 1});
    ASSERT_TRUE(tid.ok());
    ASSERT_TRUE(writer.begin_arenas().ok());
    std::vector<uint8_t> payload(128, 0x55);
    ASSERT_TRUE(writer.write_tensor(tid.value(), payload.data(), payload.size()).ok());
    ASSERT_TRUE(writer.finalize().ok());
  }

  // 1. Corrupt payload byte -> verify_payloads must fail with CHECKSUM_MISMATCH
  const auto payload_copy = temp_path("test_corrupt_payload.arcjet");
  std::filesystem::copy_file(out, payload_copy, std::filesystem::copy_options::overwrite_existing);
  uint64_t arena0_off = 0;
  {
    arcjet::pack::ArcjetReader r;
    ASSERT_TRUE(r.open(payload_copy.string()).ok());
    arena0_off = r.arenas()[0].file_offset;
  }
  flip_byte_at(payload_copy, arena0_off + 17);
  {
    arcjet::pack::ArcjetReader r;
    ASSERT_TRUE(r.open(payload_copy.string()).ok());
    auto vres = r.verify_payloads(true);
    ASSERT_TRUE(!vres.ok());
    ASSERT_EQ(static_cast<int>(vres.error()),
              static_cast<int>(arcjet::ErrorCode::CHECKSUM_MISMATCH));
  }

  // 2. Corrupt directory byte (ArcjetModelConfig at offset 256) -> open must fail
  const auto dir_copy = temp_path("test_corrupt_dir.arcjet");
  std::filesystem::copy_file(out, dir_copy, std::filesystem::copy_options::overwrite_existing);
  flip_byte_at(dir_copy, sizeof(arcjet::ArcjetHeader) + 8);
  {
    arcjet::pack::ArcjetReader r;
    auto ores = r.open(dir_copy.string());
    ASSERT_TRUE(!ores.ok());
    ASSERT_EQ(static_cast<int>(ores.error()),
              static_cast<int>(arcjet::ErrorCode::CHECKSUM_MISMATCH));
  }

  // 3. Corrupt header byte (flags at offset 16) -> open must fail
  const auto hdr_copy = temp_path("test_corrupt_hdr.arcjet");
  std::filesystem::copy_file(out, hdr_copy, std::filesystem::copy_options::overwrite_existing);
  flip_byte_at(hdr_copy, 16);
  {
    arcjet::pack::ArcjetReader r;
    auto ores = r.open(hdr_copy.string());
    ASSERT_TRUE(!ores.ok());
    ASSERT_EQ(static_cast<int>(ores.error()),
              static_cast<int>(arcjet::ErrorCode::CHECKSUM_MISMATCH));
  }
}

ARCJET_TEST(engram_roundtrip_and_corruption_detection) {
  const auto out = temp_path("test_mini.arcjet-engram");
  std::filesystem::remove(out);

  arcjet::ArcjetEngramHeader hdr{};
  hdr.row_dtype = static_cast<uint32_t>(arcjet::ArcjetDType::IQ4_NL);
  hdr.num_rows = 16;
  hdr.row_dim = 128;
  hdr.row_byte_stride = 72;
  hdr.ple_layer_id = 1;
  hdr.ple_layer_multipliers[0] = 23703573157769ULL;
  hdr.ple_layer_multipliers[1] = 20109073645365ULL;
  hdr.ple_layer_multipliers[2] = 8052911324071ULL;
  hdr.ple_head_offsets[0] = 0;
  hdr.ple_head_vocab_sizes[0] = 10000019ULL;

  std::vector<uint8_t> rows(16 * 72);
  for (size_t i = 0; i < rows.size(); ++i) {
    rows[i] = static_cast<uint8_t>((i * 7 + 3) & 0xFF);
  }

  {
    arcjet::pack::EngramWriter ew;
    ASSERT_TRUE(ew.open(out.string(), hdr).ok());
    ASSERT_TRUE(ew.write_rows(rows.data(), 6).ok());
    ASSERT_TRUE(ew.write_rows(rows.data() + 6 * 72, 10).ok());
    ASSERT_TRUE(ew.finalize().ok());
  }

  {
    arcjet::pack::EngramReader er;
    ASSERT_TRUE(er.open(out.string()).ok());
    ASSERT_TRUE(er.verify_data_sha256().ok());
    ASSERT_EQ(er.header().num_rows, 16ULL);
    ASSERT_EQ(er.header().row_byte_stride, 72u);
    ASSERT_EQ(er.header().ple_layer_multipliers[0], 23703573157769ULL);
    ASSERT_EQ(er.header().ple_head_vocab_sizes[0], 10000019ULL);

    std::vector<uint8_t> sub(4 * 72);
    ASSERT_TRUE(er.read_rows(5, 4, sub.data(), sub.size()).ok());
    ASSERT_EQ(std::memcmp(sub.data(), rows.data() + 5 * 72, sub.size()), 0);
  }

  // Corrupt payload byte at 2 MiB + 100 -> verify_data_sha256 must fail
  flip_byte_at(out, arcjet::kArcjetArenaAlignment + 100);
  {
    arcjet::pack::EngramReader er;
    ASSERT_TRUE(er.open(out.string()).ok());
    auto vres = er.verify_data_sha256();
    ASSERT_TRUE(!vres.ok());
    ASSERT_EQ(static_cast<int>(vres.error()),
              static_cast<int>(arcjet::ErrorCode::CHECKSUM_MISMATCH));
  }
}

ARCJET_TEST(engram_rejects_uint64_overflow_num_rows) {
  const auto out = temp_path("test_overflow.arcjet-engram");
  std::filesystem::remove(out);

  arcjet::ArcjetEngramHeader hdr{};
  hdr.row_dtype = static_cast<uint32_t>(arcjet::ArcjetDType::IQ4_NL);
  hdr.num_rows = 1;
  hdr.row_dim = 128;
  hdr.row_byte_stride = 72;
  {
    arcjet::pack::EngramWriter ew;
    ASSERT_TRUE(ew.open(out.string(), hdr).ok());
    std::vector<uint8_t> row(72, 0x11);
    ASSERT_TRUE(ew.write_rows(row.data(), 1).ok());
    ASSERT_TRUE(ew.finalize().ok());
  }

  // Forge num_rows so num_rows * 72 wraps around uint64_t to a small number, recompute header CRC.
  {
    std::fstream fs(out, std::ios::in | std::ios::out | std::ios::binary);
    ASSERT_TRUE(fs.is_open());
    arcjet::ArcjetEngramHeader forged{};
    fs.read(reinterpret_cast<char*>(&forged), sizeof(forged));
    forged.num_rows = (UINT64_MAX / 72ULL) + 1ULL;
    forged.header_crc32c =
        arcjet::pack::crc32c(&forged, offsetof(arcjet::ArcjetEngramHeader, header_crc32c), 0);
    fs.seekp(0);
    fs.write(reinterpret_cast<const char*>(&forged), sizeof(forged));
    fs.flush();
  }

  arcjet::pack::EngramReader er;
  auto res = er.open(out.string());
  ASSERT_TRUE(!res.ok());
  ASSERT_EQ(static_cast<int>(res.error()),
            static_cast<int>(arcjet::ErrorCode::CORRUPT_FORMAT));
}

ARCJET_TEST(arcjet_locality_ordering_and_interleaved_moe_roundtrip) {
  const auto out = temp_path("test_locality_interleaved.arcjet");
  std::filesystem::remove(out);

  constexpr uint64_t kTestMaxArena = 4ULL * 1024 * 1024;
  arcjet::pack::ArcjetWriter writer(kTestMaxArena);

  arcjet::ArcjetModelConfig cfg{};
  cfg.num_hidden_layers = 2;
  cfg.num_experts = 4;
  std::array<uint8_t, 32> src_sha{};
  src_sha[0] = 0x77;

  const uint32_t flags =
      arcjet::header_flags::kLocalityOrdered | arcjet::header_flags::kMoeExpertInterleaved;
  ASSERT_TRUE(writer.open(out.string(), cfg, flags, src_sha).ok());

  // Arena 0: global weight
  arcjet::pack::PlannedTensorInput p_emb{};
  p_emb.name = "token_embd.weight";
  p_emb.dtype = arcjet::ArcjetDType::W8_XE;
  p_emb.layout = arcjet::ArcjetLayout::XE_VNNI4;
  p_emb.ndim = 2;
  p_emb.quant_group_size = 32;
  p_emb.shape = {32, 64, 0, 0};
  p_emb.byte_size = 4096;
  p_emb.layer_idx = 0;
  p_emb.group_kind = 0;
  p_emb.exec_order = 0;

  // Dense-hot layer 0 registered out of execution order (up before down_inject!)
  // Writer must sort by (group_kind=1, layer_idx, exec_order).
  arcjet::pack::PlannedTensorInput p_hc_up{};
  p_hc_up.name = "blk.0.hc_attn_up.weight";
  p_hc_up.dtype = arcjet::ArcjetDType::W8_XE;
  p_hc_up.layout = arcjet::ArcjetLayout::XE_VNNI4;
  p_hc_up.ndim = 2;
  p_hc_up.quant_group_size = 32;
  p_hc_up.shape = {32, 64, 0, 0};
  p_hc_up.byte_size = 2048;
  p_hc_up.layer_idx = 0;
  p_hc_up.group_kind = 1;
  p_hc_up.exec_order = 20;

  arcjet::pack::PlannedTensorInput p_hc_down{};
  p_hc_down.name = "blk.0.hc_attn_down_inject.weight";
  p_hc_down.dtype = arcjet::ArcjetDType::W8_XE;
  p_hc_down.layout = arcjet::ArcjetLayout::XE_VNNI4;
  p_hc_down.ndim = 2;
  p_hc_down.quant_group_size = 32;
  p_hc_down.shape = {32, 64, 0, 0};
  p_hc_down.byte_size = 2048;
  p_hc_down.layer_idx = 0;
  p_hc_down.group_kind = 1;
  p_hc_down.exec_order = 10;

  // Routed MoE layer 0: 4 experts interleaved [gate_e, up_e, down_e] in group_kind=2
  constexpr uint64_t kE = 4;
  constexpr uint64_t kGateExp = 512;
  constexpr uint64_t kUpExp = 512;
  constexpr uint64_t kDownExp = 768;  // intentionally different size to test mixed quant!
  constexpr uint64_t kExpectedStride = kGateExp + kUpExp + kDownExp;  // 1792 (256B aligned)

  arcjet::pack::PlannedTensorInput p_gate{};
  p_gate.name = "blk.0.ffn_gate_exps.weight";
  p_gate.dtype = arcjet::ArcjetDType::W4_XE;
  p_gate.layout = arcjet::ArcjetLayout::XE_SG8_NIBBLE;
  p_gate.ndim = 3;
  p_gate.quant_group_size = 32;
  p_gate.shape = {kE, 16, 64, 0};
  p_gate.byte_size = kE * kGateExp;
  p_gate.layer_idx = 0;
  p_gate.group_kind = 2;
  p_gate.exec_order = 0;
  p_gate.interleave_group = 1;

  arcjet::pack::PlannedTensorInput p_up = p_gate;
  p_up.name = "blk.0.ffn_up_exps.weight";
  p_up.byte_size = kE * kUpExp;
  p_up.exec_order = 1;

  arcjet::pack::PlannedTensorInput p_down = p_gate;
  p_down.name = "blk.0.ffn_down_exps.weight";
  p_down.dtype = arcjet::ArcjetDType::Q6_K_XE;
  p_down.shape = {kE, 64, 16, 0};
  p_down.byte_size = kE * kDownExp;
  p_down.exec_order = 2;

  auto t_emb = writer.add_tensor_plan(p_emb);
  auto t_up_hc = writer.add_tensor_plan(p_hc_up);
  auto t_down_hc = writer.add_tensor_plan(p_hc_down);
  auto t_gate = writer.add_tensor_plan(p_gate);
  auto t_up = writer.add_tensor_plan(p_up);
  auto t_down = writer.add_tensor_plan(p_down);
  ASSERT_TRUE(t_emb.ok() && t_up_hc.ok() && t_down_hc.ok() && t_gate.ok() && t_up.ok() && t_down.ok());
  ASSERT_TRUE(writer.begin_arenas().ok());

  std::vector<uint8_t> d_emb(4096, 0x11);
  std::vector<uint8_t> d_hc_up(2048, 0x22);
  std::vector<uint8_t> d_hc_down(2048, 0x33);
  std::vector<uint8_t> d_gate(kE * kGateExp);
  std::vector<uint8_t> d_up(kE * kUpExp);
  std::vector<uint8_t> d_down(kE * kDownExp);
  for (size_t i = 0; i < d_gate.size(); ++i) d_gate[i] = static_cast<uint8_t>((i * 3 + 1) & 0xFF);
  for (size_t i = 0; i < d_up.size(); ++i) d_up[i] = static_cast<uint8_t>((i * 5 + 7) & 0xFF);
  for (size_t i = 0; i < d_down.size(); ++i) d_down[i] = static_cast<uint8_t>((i * 11 + 13) & 0xFF);

  ASSERT_TRUE(writer.write_tensor(t_emb.value(), d_emb.data(), d_emb.size()).ok());
  ASSERT_TRUE(writer.write_tensor(t_up_hc.value(), d_hc_up.data(), d_hc_up.size()).ok());
  ASSERT_TRUE(writer.write_tensor(t_down_hc.value(), d_hc_down.data(), d_hc_down.size()).ok());
  // Write MoE tensors chunk-by-chunk (1 expert at a time) just like arcjet-pack streaming
  for (uint64_t e = 0; e < kE; ++e) {
    ASSERT_TRUE(writer.write_tensor_chunk(t_gate.value(), d_gate.data() + e * kGateExp, kGateExp).ok());
    ASSERT_TRUE(writer.write_tensor_chunk(t_up.value(), d_up.data() + e * kUpExp, kUpExp).ok());
    ASSERT_TRUE(writer.write_tensor_chunk(t_down.value(), d_down.data() + e * kDownExp, kDownExp).ok());
  }
  ASSERT_TRUE(writer.finish_tensor(t_gate.value()).ok());
  ASSERT_TRUE(writer.finish_tensor(t_up.value()).ok());
  ASSERT_TRUE(writer.finish_tensor(t_down.value()).ok());
  ASSERT_TRUE(writer.finalize().ok());

  arcjet::pack::ArcjetReader reader;
  ASSERT_TRUE(reader.open(out.string()).ok());
  ASSERT_TRUE((reader.header().flags & arcjet::header_flags::kLocalityOrdered) != 0);
  ASSERT_TRUE((reader.header().flags & arcjet::header_flags::kMoeExpertInterleaved) != 0);
  ASSERT_TRUE(reader.verify_payloads(true).ok());

  // Dense-hot tensors must be sorted by exec_order inside arena 1
  const auto* td_hc_down = reader.find_tensor("blk.0.hc_attn_down_inject.weight");
  const auto* td_hc_up = reader.find_tensor("blk.0.hc_attn_up.weight");
  ASSERT_TRUE(td_hc_down != nullptr && td_hc_up != nullptr);
  ASSERT_EQ(td_hc_down->arena_id, 1u);
  ASSERT_EQ(td_hc_up->arena_id, 1u);
  ASSERT_TRUE(td_hc_down->arena_offset < td_hc_up->arena_offset);

  // Interleaved MoE tensors must share arena 2, exact joint stride in shape[3], and contiguous sub-offsets
  const auto* td_gate = reader.find_tensor("blk.0.ffn_gate_exps.weight");
  const auto* td_up = reader.find_tensor("blk.0.ffn_up_exps.weight");
  const auto* td_down = reader.find_tensor("blk.0.ffn_down_exps.weight");
  ASSERT_TRUE(td_gate != nullptr && td_up != nullptr && td_down != nullptr);
  ASSERT_EQ(td_gate->arena_id, 2u);
  ASSERT_EQ(td_up->arena_id, 2u);
  ASSERT_EQ(td_down->arena_id, 2u);
  ASSERT_EQ(td_gate->shape[3], kExpectedStride);
  ASSERT_EQ(td_up->shape[3], kExpectedStride);
  ASSERT_EQ(td_down->shape[3], kExpectedStride);
  ASSERT_EQ(td_up->arena_offset - td_gate->arena_offset, kGateExp);
  ASSERT_EQ(td_down->arena_offset - td_up->arena_offset, kUpExp);

  // Logical read_tensor() must reconstruct exact de-interleaved bytes!
  std::vector<uint8_t> r_gate(d_gate.size()), r_up(d_up.size()), r_down(d_down.size());
  ASSERT_TRUE(reader.read_tensor("blk.0.ffn_gate_exps.weight", r_gate.data(), r_gate.size()).ok());
  ASSERT_TRUE(reader.read_tensor("blk.0.ffn_up_exps.weight", r_up.data(), r_up.size()).ok());
  ASSERT_TRUE(reader.read_tensor("blk.0.ffn_down_exps.weight", r_down.data(), r_down.size()).ok());
  ASSERT_TRUE(r_gate == d_gate);
  ASSERT_TRUE(r_up == d_up);
  ASSERT_TRUE(r_down == d_down);
}

ARCJET_TEST(arcjet_rejects_mismatched_interleaved_metadata) {
  const auto out = temp_path("test_bad_interleave.arcjet");
  std::filesystem::remove(out);

  {
    arcjet::pack::ArcjetWriter writer;
    arcjet::ArcjetModelConfig cfg{};
    std::array<uint8_t, 32> src_sha{};
    ASSERT_TRUE(writer.open(out.string(), cfg,
                            arcjet::header_flags::kLocalityOrdered |
                                arcjet::header_flags::kMoeExpertInterleaved,
                            src_sha)
                    .ok());
    arcjet::pack::PlannedTensorInput p{};
    p.name = "blk.0.ffn_gate_exps.weight";
    p.dtype = arcjet::ArcjetDType::W4_XE;
    p.layout = arcjet::ArcjetLayout::XE_SG8_NIBBLE;
    p.ndim = 3;
    p.quant_group_size = 32;
    p.shape = {2, 16, 64, 0};
    p.byte_size = 1024;
    p.layer_idx = 0;
    p.group_kind = 2;
    p.interleave_group = 1;
    auto t0 = writer.add_tensor_plan(p);
    p.name = "blk.0.ffn_up_exps.weight";
    p.exec_order = 1;
    auto t1 = writer.add_tensor_plan(p);
    ASSERT_TRUE(t0.ok() && t1.ok());
    ASSERT_TRUE(writer.begin_arenas().ok());
    std::vector<uint8_t> d(1024, 0xAA);
    ASSERT_TRUE(writer.write_tensor(t0.value(), d.data(), d.size()).ok());
    ASSERT_TRUE(writer.write_tensor(t1.value(), d.data(), d.size()).ok());
    ASSERT_TRUE(writer.finalize().ok());
  }

  // Strip kMoeExpertInterleaved flag from header while shape[3] stride remains non-zero ->
  // recompute header CRC -> ArcjetReader::open MUST reject with CORRUPT_FORMAT!
  {
    std::fstream fs(out, std::ios::in | std::ios::out | std::ios::binary);
    ASSERT_TRUE(fs.is_open());
    arcjet::ArcjetHeader hdr{};
    fs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    hdr.flags &= ~arcjet::header_flags::kMoeExpertInterleaved;
    hdr.header_crc32c =
        arcjet::pack::crc32c(&hdr, offsetof(arcjet::ArcjetHeader, header_crc32c), 0);
    fs.seekp(0);
    fs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    fs.flush();
  }

  arcjet::pack::ArcjetReader reader;
  auto res = reader.open(out.string());
  ASSERT_TRUE(!res.ok());
  ASSERT_EQ(static_cast<int>(res.error()), static_cast<int>(arcjet::ErrorCode::CORRUPT_FORMAT));
}

ARCJET_TEST(arcjet_writer_deterministic_name_tiebreak_and_sequential_verify) {
  const auto out_a = temp_path("test_tiebreak_a.arcjet");
  const auto out_b = temp_path("test_tiebreak_b.arcjet");
  std::filesystem::remove(out_a);
  std::filesystem::remove(out_b);

  auto write_variant = [&](const std::filesystem::path& path, bool reverse_ties) {
    arcjet::pack::ArcjetWriter writer(16ULL * 1024 * 1024);
    arcjet::ArcjetModelConfig cfg{};
    cfg.num_hidden_layers = 1;
    cfg.num_experts = 70;
    std::array<uint8_t, 32> sha{};
    sha[0] = reverse_ties ? 0x22 : 0x11;
    const uint32_t flags =
        arcjet::header_flags::kLocalityOrdered | arcjet::header_flags::kMoeExpertInterleaved;
    ASSERT_TRUE(writer.open(path.string(), cfg, flags, sha).ok());

    arcjet::pack::PlannedTensorInput p_alpha{};
    p_alpha.name = "blk.0.aux_alpha.weight";
    p_alpha.dtype = arcjet::ArcjetDType::W8_XE;
    p_alpha.layout = arcjet::ArcjetLayout::XE_VNNI4;
    p_alpha.ndim = 2;
    p_alpha.quant_group_size = 32;
    p_alpha.shape = {8, 32, 0, 0};
    p_alpha.byte_size = 256;
    p_alpha.layer_idx = 0;
    p_alpha.group_kind = 1;
    p_alpha.exec_order = 90;

    arcjet::pack::PlannedTensorInput p_beta = p_alpha;
    p_beta.name = "blk.0.aux_beta.weight";
    p_beta.shape = {16, 32, 0, 0};
    p_beta.byte_size = 512;

    constexpr uint64_t kE = 70;
    constexpr uint64_t kGateExp = 512;
    constexpr uint64_t kUpExp = 512;
    constexpr uint64_t kDownExp = 768;

    arcjet::pack::PlannedTensorInput p_gate{};
    p_gate.name = "blk.0.ffn_gate_exps.weight";
    p_gate.dtype = arcjet::ArcjetDType::W4_XE;
    p_gate.layout = arcjet::ArcjetLayout::XE_SG8_NIBBLE;
    p_gate.ndim = 3;
    p_gate.quant_group_size = 32;
    p_gate.shape = {kE, 16, 64, 0};
    p_gate.byte_size = kE * kGateExp;
    p_gate.layer_idx = 0;
    p_gate.group_kind = 2;
    p_gate.exec_order = 100;
    p_gate.interleave_group = 1;

    arcjet::pack::PlannedTensorInput p_up = p_gate;
    p_up.name = "blk.0.ffn_up_exps.weight";
    p_up.byte_size = kE * kUpExp;
    p_up.exec_order = 101;

    arcjet::pack::PlannedTensorInput p_down = p_gate;
    p_down.name = "blk.0.ffn_down_exps.weight";
    p_down.shape = {kE, 64, 16, 0};
    p_down.byte_size = kE * kDownExp;
    p_down.exec_order = 102;

    uint32_t t_alpha = 0, t_beta = 0;
    if (!reverse_ties) {
      t_alpha = writer.add_tensor_plan(p_alpha).value();
      t_beta = writer.add_tensor_plan(p_beta).value();
    } else {
      t_beta = writer.add_tensor_plan(p_beta).value();
      t_alpha = writer.add_tensor_plan(p_alpha).value();
    }
    const uint32_t t_down = writer.add_tensor_plan(p_down).value();
    const uint32_t t_gate = writer.add_tensor_plan(p_gate).value();
    const uint32_t t_up = writer.add_tensor_plan(p_up).value();

    ASSERT_TRUE(writer.begin_arenas().ok());

    std::vector<uint8_t> d_alpha(256, reverse_ties ? 0xA2 : 0xA1);
    std::vector<uint8_t> d_beta(512, reverse_ties ? 0xB2 : 0xB1);
    ASSERT_TRUE(writer.write_tensor(t_alpha, d_alpha.data(), d_alpha.size()).ok());
    ASSERT_TRUE(writer.write_tensor(t_beta, d_beta.data(), d_beta.size()).ok());

    std::vector<uint8_t> d_gate(kE * kGateExp), d_up(kE * kUpExp), d_down(kE * kDownExp);
    for (size_t i = 0; i < d_gate.size(); ++i) d_gate[i] = static_cast<uint8_t>((i * 7 + 3) & 0xFF);
    for (size_t i = 0; i < d_up.size(); ++i) d_up[i] = static_cast<uint8_t>((i * 11 + 5) & 0xFF);
    for (size_t i = 0; i < d_down.size(); ++i) d_down[i] = static_cast<uint8_t>((i * 13 + 9) & 0xFF);

    for (uint64_t e = 0; e < kE; ++e) {
      ASSERT_TRUE(writer.write_tensor_chunk(t_gate, d_gate.data() + e * kGateExp, kGateExp).ok());
      ASSERT_TRUE(writer.write_tensor_chunk(t_up, d_up.data() + e * kUpExp, kUpExp).ok());
      ASSERT_TRUE(writer.write_tensor_chunk(t_down, d_down.data() + e * kDownExp, kDownExp).ok());
    }
    ASSERT_TRUE(writer.finish_tensor(t_gate).ok());
    ASSERT_TRUE(writer.finish_tensor(t_up).ok());
    ASSERT_TRUE(writer.finish_tensor(t_down).ok());
    ASSERT_TRUE(writer.finalize().ok());
  };

  write_variant(out_a, false);
  write_variant(out_b, true);

  arcjet::pack::ArcjetReader ra, rb;
  ASSERT_TRUE(ra.open(out_a.string()).ok());
  ASSERT_TRUE(rb.open(out_b.string()).ok());
  ASSERT_TRUE(ra.verify_payloads(true).ok());
  ASSERT_TRUE(rb.verify_payloads(true).ok());

  ASSERT_EQ(ra.arenas().size(), rb.arenas().size());
  for (size_t i = 0; i < ra.arenas().size(); ++i) {
    ASSERT_EQ(ra.arenas()[i].byte_size, rb.arenas()[i].byte_size);
    ASSERT_EQ(ra.arenas()[i].layer_start, rb.arenas()[i].layer_start);
    ASSERT_EQ(ra.arenas()[i].layer_end, rb.arenas()[i].layer_end);
  }

  for (const char* nm : {"blk.0.aux_alpha.weight", "blk.0.aux_beta.weight",
                         "blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight",
                         "blk.0.ffn_down_exps.weight"}) {
    const auto* ta = ra.find_tensor(nm);
    const auto* tb = rb.find_tensor(nm);
    ASSERT_TRUE(ta != nullptr && tb != nullptr);
    ASSERT_EQ(ta->arena_id, tb->arena_id);
    ASSERT_EQ(ta->arena_offset, tb->arena_offset);
    ASSERT_EQ(ta->byte_size, tb->byte_size);
    ASSERT_EQ(ta->shape[3], tb->shape[3]);
  }

  // Verify single-pass interleaved CRC catches corruption at expert 0, expert 33, and expert 69
  // even if the arena CRC32C and payload SHA-256 were forged to match!
  for (uint64_t target_e : {0ULL, 33ULL, 69ULL}) {
    const auto corrupt_p =
        temp_path(("test_corrupt_exp_" + std::to_string(target_e) + ".arcjet").c_str());
    std::filesystem::copy_file(out_a, corrupt_p, std::filesystem::copy_options::overwrite_existing);
    {
      arcjet::pack::ArcjetReader r0;
      ASSERT_TRUE(r0.open(corrupt_p.string()).ok());
      const auto* td_up = r0.find_tensor("blk.0.ffn_up_exps.weight");
      ASSERT_TRUE(td_up != nullptr);
      const uint64_t flip_off =
          r0.arenas()[td_up->arena_id].file_offset + td_up->arena_offset + target_e * td_up->shape[3] + 19;
      flip_byte_at(corrupt_p, flip_off);

      // Recompute arena CRC32C, payload SHA-256, directory CRC, and header CRC so ONLY per-tensor
      // CRC32C in verify_payloads(true) catches the flipped expert byte!
      auto arenas = r0.arenas();
      auto tensors = r0.tensors();
      auto cfg = r0.config();
      auto hdr = r0.header();

      std::ifstream ifs(corrupt_p, std::ios::binary);
      arcjet::pack::Sha256 psha;
      for (auto& ar : arenas) {
        std::vector<uint8_t> abuf(static_cast<size_t>(ar.byte_size));
        ifs.seekg(static_cast<std::streamoff>(ar.file_offset));
        ifs.read(reinterpret_cast<char*>(abuf.data()), static_cast<std::streamsize>(abuf.size()));
        ar.crc32c = arcjet::pack::crc32c(abuf.data(), abuf.size(), 0);
        psha.update(abuf.data(), abuf.size());
      }
      ifs.close();
      const auto digest = psha.finish();
      std::memcpy(hdr.payload_sha256, digest.data(), 32);
      uint32_t dcrc = arcjet::pack::crc32c(&cfg, sizeof(cfg), 0);
      dcrc = arcjet::pack::crc32c(arenas.data(), arenas.size() * sizeof(arcjet::ArcjetArenaDesc), dcrc);
      dcrc = arcjet::pack::crc32c(tensors.data(), tensors.size() * sizeof(arcjet::ArcjetTensorDesc), dcrc);
      hdr.directory_crc32c = dcrc;
      hdr.header_crc32c =
          arcjet::pack::crc32c(&hdr, offsetof(arcjet::ArcjetHeader, header_crc32c), 0);

      std::fstream fs(corrupt_p, std::ios::in | std::ios::out | std::ios::binary);
      fs.seekp(0);
      fs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
      fs.seekp(static_cast<std::streamoff>(hdr.arena_table_offset));
      fs.write(reinterpret_cast<const char*>(arenas.data()),
               static_cast<std::streamsize>(arenas.size() * sizeof(arcjet::ArcjetArenaDesc)));
      fs.flush();
    }

    arcjet::pack::ArcjetReader rc;
    ASSERT_TRUE(rc.open(corrupt_p.string()).ok());
    ASSERT_TRUE(rc.verify_payloads(false).ok());  // Arena & SHA-256 pass
    const auto vres = rc.verify_payloads(true);   // Per-tensor sequential pass MUST catch it!
    ASSERT_TRUE(!vres.ok());
    ASSERT_EQ(static_cast<int>(vres.error()),
              static_cast<int>(arcjet::ErrorCode::CHECKSUM_MISMATCH));
  }
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
