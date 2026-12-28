#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <random>
#include <vector>

#include "arcjet/cpu_ops.h"
#include "arcjet/engram_prefetch.h"
#include "arcjet/format_io.h"
#include "engram_dequant.h"
#include "test_harness.h"

namespace {

uint16_t f32_to_f16(float f) noexcept {
  uint32_t bits = 0;
  std::memcpy(&bits, &f, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
  const uint32_t mant = bits & 0x7FFFFFu;
  if (exp <= 0) return static_cast<uint16_t>(sign);
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

void write_u16(uint8_t* p, uint16_t v) noexcept {
  p[0] = static_cast<uint8_t>(v & 0xFFu);
  p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

void write_u32(uint8_t* p, uint32_t v) noexcept {
  p[0] = static_cast<uint8_t>(v & 0xFFu);
  p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
  p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
  p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

uint32_t row_stride_for(arcjet::ArcjetDType dtype, uint32_t row_dim) noexcept {
  const uint32_t nb = row_dim / 32;
  switch (dtype) {
    case arcjet::ArcjetDType::IQ4_NL:
    case arcjet::ArcjetDType::W4_ROW128:
      return nb * 18;
    case arcjet::ArcjetDType::Q5_1:
      return nb * 24;
    case arcjet::ArcjetDType::Q8_0:
      return nb * 34;
    default:
      return 0;
  }
}

void fill_random_engram_table(arcjet::ArcjetDType dtype, uint64_t num_rows, uint32_t row_dim,
                              uint32_t stride, std::mt19937_64& rng,
                              std::vector<uint8_t>& out) {
  out.assign(static_cast<size_t>(num_rows) * stride, 0);
  std::uniform_real_distribution<float> scale_dist(-0.25f, 0.25f);
  std::uniform_int_distribution<uint32_t> byte_dist(0, 255);
  std::uniform_int_distribution<uint32_t> u32_dist(0, 0xFFFFFFFFu);

  const uint32_t nb = row_dim / 32;
  for (uint64_t r = 0; r < num_rows; ++r) {
    uint8_t* row = out.data() + r * stride;
    for (uint32_t b = 0; b < nb; ++b) {
      float d_f = scale_dist(rng);
      if (std::fabs(d_f) < 1e-4f) d_f = 0.05f;
      const uint16_t d = f32_to_f16(d_f);
      if (dtype == arcjet::ArcjetDType::IQ4_NL || dtype == arcjet::ArcjetDType::W4_ROW128) {
        uint8_t* blk = row + b * 18;
        write_u16(blk, d);
        for (int j = 0; j < 16; ++j) blk[2 + j] = static_cast<uint8_t>(byte_dist(rng));
      } else if (dtype == arcjet::ArcjetDType::Q5_1) {
        uint8_t* blk = row + b * 24;
        write_u16(blk, d);
        write_u16(blk + 2, f32_to_f16(scale_dist(rng)));
        write_u32(blk + 4, u32_dist(rng));
        for (int j = 0; j < 16; ++j) blk[8 + j] = static_cast<uint8_t>(byte_dist(rng));
      } else if (dtype == arcjet::ArcjetDType::Q8_0) {
        uint8_t* blk = row + b * 34;
        write_u16(blk, d);
        for (int j = 0; j < 32; ++j) blk[2 + j] = static_cast<uint8_t>(byte_dist(rng));
      }
    }
  }
}

void verify_dtype_parity(arcjet::ArcjetDType dtype, const char* tag) {
  namespace fs = std::filesystem;
  const fs::path tmp_path =
      fs::temp_directory_path() / (std::string("arcjet_t11_dequant_") + tag + ".arcjet-engram");

  constexpr uint64_t kNumRows = 2048;
  constexpr uint32_t kRowDim = 128;
  const uint32_t kStride = row_stride_for(dtype, kRowDim);

  std::mt19937_64 rng(0x1122334455667788ULL ^ static_cast<uint64_t>(dtype));
  std::vector<uint8_t> table;
  fill_random_engram_table(dtype, kNumRows, kRowDim, kStride, rng, table);

  // 1. Direct row-by-row dequant parity against T04 cpu_ops::dequant_engram_row
  std::vector<float> ref_row(kRowDim);
  std::vector<float> fast_row(kRowDim);
  for (uint64_t r = 0; r < kNumRows; ++r) {
    const uint8_t* src = table.data() + r * kStride;
    ASSERT_TRUE(arcjet::cpu::dequant_engram_row(dtype, src, ref_row.data(), kRowDim));
    ASSERT_TRUE(arcjet::runtime::engram_dequant_row(dtype, src, fast_row.data(), kRowDim));
    for (uint32_t i = 0; i < kRowDim; ++i) {
      ASSERT_NEAR(fast_row[i], ref_row[i], 1e-6);
    }
  }

  // 2. Full EngramPrefetcher parity across T = 1, 5, 512 (with EOS = 248044 resets)
  arcjet::ArcjetEngramHeader hdr{};
  hdr.row_dtype = static_cast<uint32_t>(dtype);
  hdr.num_rows = kNumRows;
  hdr.row_dim = kRowDim;
  hdr.row_byte_stride = kStride;
  hdr.ple_layer_id = 1;
  hdr.ple_ngram_size = 3;
  hdr.ple_heads_per_ngram = 8;
  hdr.ple_eos_token_id = arcjet::Qwen4Config::eos_token_id;
  hdr.ple_image_token_id = arcjet::Qwen4Config::image_token_id;
  hdr.ple_layer_multipliers[0] = 23703573157769ULL;
  hdr.ple_layer_multipliers[1] = 20109073645365ULL;
  hdr.ple_layer_multipliers[2] = 8052911324071ULL;
  for (uint32_t h = 0; h < 16; ++h) {
    hdr.ple_head_vocab_sizes[h] = 127;
    hdr.ple_head_offsets[h] = static_cast<uint64_t>(h) * 127ULL;
  }

  {
    arcjet::pack::EngramWriter ew;
    ASSERT_TRUE(ew.open(tmp_path.string(), hdr).ok());
    ASSERT_TRUE(ew.write_rows(table.data(), kNumRows).ok());
    ASSERT_TRUE(ew.finalize().ok());
  }

  constexpr size_t kTotalToks = 1000;
  std::uniform_int_distribution<uint32_t> tok_dist(0, arcjet::Qwen4Config::vocab_size - 1);
  std::vector<uint32_t> tokens(kTotalToks);
  for (size_t i = 0; i < kTotalToks; ++i) {
    tokens[i] = (i % 17 == 5) ? arcjet::Qwen4Config::eos_token_id : tok_dist(rng);
  }

  constexpr size_t kEmbedDim = 16 * kRowDim;
  std::vector<float> ref_all(kTotalToks * kEmbedDim, 0.0f);
  for (size_t t = 0; t < kTotalToks; ++t) {
    uint32_t ctx[3] = {};
    uint64_t row_ids[16] = {};
    arcjet::cpu::engram_build_context(tokens.data(), t, hdr.ple_eos_token_id, ctx, 3);
    arcjet::cpu::engram_hash_heads(ctx, hdr.ple_layer_multipliers, hdr.ple_head_vocab_sizes,
                                   hdr.ple_head_offsets, row_ids, 3, 8);
    ASSERT_TRUE(arcjet::cpu::engram_gather_rows(dtype, table.data(), kStride, kRowDim, row_ids, 16,
                                                ref_all.data() + t * kEmbedDim));
  }

  for (int mode = 0; mode < 3; ++mode) {
    arcjet::runtime::EngramPrefetcher pf;
    arcjet::runtime::EngramOpenOptions opts{};
    opts.engram_path = tmp_path.string();
    opts.pin_in_ram = (mode == 1);
    opts.direct_io = (mode == 2);
    opts.row_cache_bytes = 64ULL * 1024ULL;
    opts.min_host_headroom_bytes = 0;
    ASSERT_TRUE(pf.open(opts).ok());

    const size_t batches[] = {1, 5, 512};
    size_t pos = 0;
    for (size_t b_idx = 0; pos < kTotalToks; ++b_idx) {
      const size_t T = std::min(batches[b_idx % 3], kTotalToks - pos);
      std::vector<float> got(T * kEmbedDim, -777.0f);
      ASSERT_TRUE(pf.prefetch_async(tokens.data(), pos, T, got.data()).ok());
      ASSERT_TRUE(pf.wait_ready().ok());
      for (size_t i = 0; i < T * kEmbedDim; ++i) {
        if (mode == 2) {
          ASSERT_EQ(got[i], ref_all[pos * kEmbedDim + i]);
        } else {
          ASSERT_NEAR(got[i], ref_all[pos * kEmbedDim + i], 1e-6);
        }
      }
      pos += T;
    }
    pf.close();
  }

  std::error_code ec;
  fs::remove(tmp_path, ec);
}

}  // namespace

ARCJET_TEST(engram_dequant_parity_iq4_nl) {
  verify_dtype_parity(arcjet::ArcjetDType::IQ4_NL, "iq4nl");
}

ARCJET_TEST(engram_dequant_parity_q5_1) {
  verify_dtype_parity(arcjet::ArcjetDType::Q5_1, "q51");
}

ARCJET_TEST(engram_dequant_parity_q8_0) {
  verify_dtype_parity(arcjet::ArcjetDType::Q8_0, "q80");
}

ARCJET_TEST(engram_dequant_parity_w4_row128) {
  verify_dtype_parity(arcjet::ArcjetDType::W4_ROW128, "w4row128");
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
