#include "test_harness.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <vector>

#include "arcjet/cpu_ops.h"
#include "arcjet/engram_prefetch.h"
#include "arcjet/format.h"
#include "arcjet/format_io.h"
#include "ze_arena.h"

namespace {

std::vector<uint8_t> make_iq4_nl_row(size_t row_dim, uint32_t seed) {
  const size_t nblk = row_dim / 32;
  std::vector<uint8_t> row(nblk * 18, 0);
  uint32_t s = seed * 2654435761u + 17u;
  for (size_t b = 0; b < nblk; ++b) {
    uint8_t* blk = row.data() + b * 18;
    const float scale = 0.01f * (1.0f + static_cast<float>((seed + b) % 7));
    const uint16_t d = arcjet::cpu::fp32_to_fp16(scale);
    blk[0] = static_cast<uint8_t>(d & 0xFFu);
    blk[1] = static_cast<uint8_t>(d >> 8);
    for (size_t j = 0; j < 16; ++j) {
      s = s * 1664525u + 1013904223u;
      blk[2 + j] = static_cast<uint8_t>((s >> 16) & 0xFFu);
    }
  }
  return row;
}

}  // namespace

ARCJET_TEST(arena_budget_and_headroom_guards) {
  // Enforce <= 2 GiB single arena cap (ADR-0001/0002)
  ASSERT_TRUE(arcjet::runtime::validate_arena_request_bytes(arcjet::kArcjetMaxArenaBytes).ok());
  ASSERT_TRUE(!arcjet::runtime::validate_arena_request_bytes(arcjet::kArcjetMaxArenaBytes + 1).ok());
  ASSERT_TRUE(!arcjet::runtime::validate_arena_request_bytes(0).ok());

  // Enforce < 16 MiB cumulative USM_Host handoff cap (ADR-0003)
  constexpr uint64_t kMaxHost = 16ULL * 1024 * 1024;
  ASSERT_TRUE(arcjet::runtime::validate_host_handoff_bytes(0, 4ULL * 1024 * 1024).ok());
  ASSERT_TRUE(!arcjet::runtime::validate_host_handoff_bytes(12ULL * 1024 * 1024, 5ULL * 1024 * 1024).ok());
  ASSERT_TRUE(!arcjet::runtime::validate_host_handoff_bytes(0, kMaxHost + 1).ok());

  // Enforce >= 6 GiB MemAvailable headroom guard (ADR-0003)
  constexpr uint64_t kGiB = 1024ULL * 1024 * 1024;
  ASSERT_TRUE(arcjet::runtime::validate_mem_headroom(40 * kGiB, 30 * kGiB, 6 * kGiB).ok());
  ASSERT_TRUE(!arcjet::runtime::validate_mem_headroom(40 * kGiB, 35 * kGiB, 6 * kGiB).ok());
  ASSERT_TRUE(!arcjet::runtime::validate_mem_headroom(5 * kGiB, 1 * kGiB, 6 * kGiB).ok());
}

ARCJET_TEST(engram_prefetcher_mmap_and_pin_parity) {
  namespace fs = std::filesystem;
  const fs::path tmp_path = fs::temp_directory_path() / "arcjet_t05_test_engram.arcjet-engram";

  constexpr uint64_t kNumRows = 1024;
  constexpr uint32_t kRowDim = 128;
  constexpr uint32_t kRowStride = (kRowDim / 32) * 18;  // 72 B for IQ4_NL

  arcjet::ArcjetEngramHeader hdr{};
  hdr.row_dtype = static_cast<uint32_t>(arcjet::ArcjetDType::IQ4_NL);
  hdr.num_rows = kNumRows;
  hdr.row_dim = kRowDim;
  hdr.row_byte_stride = kRowStride;
  hdr.ple_layer_id = 1;
  hdr.ple_ngram_size = 3;
  hdr.ple_heads_per_ngram = 8;
  hdr.ple_eos_token_id = 248044;
  hdr.ple_image_token_id = 248056;
  hdr.ple_layer_multipliers[0] = 23703573157769ULL;
  hdr.ple_layer_multipliers[1] = 20109073645365ULL;
  hdr.ple_layer_multipliers[2] = 8052911324071ULL;
  for (uint32_t h = 0; h < 16; ++h) {
    hdr.ple_head_vocab_sizes[h] = 61;
    hdr.ple_head_offsets[h] = static_cast<uint64_t>(h) * 61ULL;
  }

  std::vector<uint8_t> table(kNumRows * kRowStride);
  for (uint64_t r = 0; r < kNumRows; ++r) {
    auto row = make_iq4_nl_row(kRowDim, static_cast<uint32_t>(r));
    std::memcpy(table.data() + r * kRowStride, row.data(), kRowStride);
  }

  {
    arcjet::pack::EngramWriter ew;
    auto r = ew.open(tmp_path.string(), hdr);
    ASSERT_TRUE(r.ok());
    r = ew.write_rows(table.data(), kNumRows);
    ASSERT_TRUE(r.ok());
    r = ew.finalize();
    ASSERT_TRUE(r.ok());
  }

  const std::vector<uint32_t> tokens = {760, 6511, 248044, 9338, 369};
  const size_t T = tokens.size();
  const size_t total_heads = 16;
  const size_t embed_dim = total_heads * kRowDim;

  std::vector<float> ref_emb(T * embed_dim, 0.0f);
  for (size_t t = 0; t < T; ++t) {
    uint32_t ctx[3] = {};
    uint64_t row_ids[16] = {};
    arcjet::cpu::engram_build_context(tokens.data(), t, hdr.ple_eos_token_id, ctx, 3);
    arcjet::cpu::engram_hash_heads(ctx, hdr.ple_layer_multipliers, hdr.ple_head_vocab_sizes,
                                   hdr.ple_head_offsets, row_ids, 3, 8);
    ASSERT_TRUE(arcjet::cpu::engram_gather_rows(arcjet::ArcjetDType::IQ4_NL, table.data(),
                                                kRowStride, kRowDim, row_ids, total_heads,
                                                ref_emb.data() + t * embed_dim));
  }

  for (bool pin_ram : {false, true}) {
    arcjet::runtime::EngramPrefetcher pf;
    arcjet::runtime::EngramOpenOptions opts{};
    opts.engram_path = tmp_path.string();
    opts.pin_in_ram = pin_ram;
    opts.min_host_headroom_bytes = 0;  // tiny test file
    auto r = pf.open(opts);
    ASSERT_TRUE(r.ok());
    ASSERT_EQ(pf.header().ple_layer_id, 1u);
    ASSERT_EQ(pf.embed_dim(), embed_dim);

    std::vector<float> got(T * embed_dim, -999.0f);
    r = pf.prefetch_async(tokens.data(), 0, T, got.data());
    ASSERT_TRUE(r.ok());
    r = pf.wait_ready();
    ASSERT_TRUE(r.ok());

    for (size_t i = 0; i < ref_emb.size(); ++i) {
      ASSERT_NEAR(got[i], ref_emb[i], 1e-6);
    }
    pf.close();
  }

  std::error_code ec;
  fs::remove(tmp_path, ec);
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
