#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "arcjet/cpu_ops.h"
#include "arcjet/engram_prefetch.h"
#include "arcjet/format_io.h"
#include "engram_guard.h"
#include "test_harness.h"

namespace arcjet::runtime {
std::vector<int> parse_cpu_range_list(std::string_view list_str);
std::vector<int> parse_skymont_ecore_cpus(std::string_view atom_cpus_str,
                                          std::string_view l3_shared_str);
int parse_engram_pin_mode_code(const char* env_val, bool* is_valid_out = nullptr) noexcept;
}  // namespace arcjet::runtime

namespace {

std::filesystem::path create_test_engram_file(const char* name, uint64_t num_rows) {
  namespace fs = std::filesystem;
  const fs::path path = fs::temp_directory_path() / name;

  constexpr uint32_t kRowDim = 128;
  constexpr uint32_t kStride = (kRowDim / 32) * 18;  // IQ4_NL

  arcjet::ArcjetEngramHeader hdr{};
  hdr.row_dtype = static_cast<uint32_t>(arcjet::ArcjetDType::IQ4_NL);
  hdr.num_rows = num_rows;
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
    hdr.ple_head_vocab_sizes[h] = 61;
    hdr.ple_head_offsets[h] = static_cast<uint64_t>(h) * 61ULL;
  }

  std::vector<uint8_t> table(num_rows * kStride, 0);
  for (uint64_t r = 0; r < num_rows; ++r) {
    for (uint32_t b = 0; b < kRowDim / 32; ++b) {
      uint8_t* blk = table.data() + r * kStride + b * 18;
      blk[0] = 0x00;
      blk[1] = 0x38;  // 0.5 in FP16
      for (int j = 0; j < 16; ++j) {
        blk[2 + j] = static_cast<uint8_t>((r + b + j) & 0xFFu);
      }
    }
  }

  arcjet::pack::EngramWriter ew;
  ASSERT_TRUE(ew.open(path.string(), hdr).ok());
  ASSERT_TRUE(ew.write_rows(table.data(), num_rows).ok());
  ASSERT_TRUE(ew.finalize().ok());
  return path;
}

}  // namespace

ARCJET_TEST(engram_hdd_guard_rejects_rotational_mmap) {
  // Policy unit checks (works on both macOS and Linux)
  ASSERT_TRUE(!arcjet::runtime::validate_engram_mount_policy(
                   "/mnt/hdd/models/qwen4.arcjet-engram", "/mnt/hdd", true, false)
                   .ok());
  ASSERT_TRUE(!arcjet::runtime::validate_engram_mount_policy(
                   "/data/models/qwen4.arcjet-engram", "/data", true, false)
                   .ok());
  ASSERT_TRUE(arcjet::runtime::validate_engram_mount_policy(
                  "/data/models/qwen4.arcjet-engram", "/data", false, false)
                  .ok());
  ASSERT_TRUE(arcjet::runtime::validate_engram_mount_policy(
                  "/mnt/hdd/models/qwen4.arcjet-engram", "/mnt/hdd", true, true)
                  .ok());

  // End-to-end EngramPrefetcher::open() fails cleanly on missing path
  arcjet::runtime::EngramPrefetcher pf;
  arcjet::runtime::EngramOpenOptions opts{};
  opts.engram_path = "/nonexistent/models/missing.arcjet-engram";
  opts.pin_in_ram = false;
  auto r = pf.open(opts);
  ASSERT_TRUE(!r.ok());
}

ARCJET_TEST(engram_async_spsc_overlap_10k_stress) {
  namespace fs = std::filesystem;
  const fs::path path = create_test_engram_file("arcjet_t11_stress.arcjet-engram", 1024);

  std::vector<uint32_t> tokens(1024);
  for (size_t i = 0; i < tokens.size(); ++i) {
    tokens[i] = static_cast<uint32_t>((i * 37 + 11) % 248000);
  }

  for (bool pin_ram : {false, true}) {
    arcjet::runtime::EngramPrefetcher pf;
    arcjet::runtime::EngramOpenOptions opts{};
    opts.engram_path = path.string();
    opts.pin_in_ram = pin_ram;
    opts.min_host_headroom_bytes = 0;
    ASSERT_TRUE(pf.open(opts).ok());

    const size_t edim = pf.embed_dim();
    std::vector<float> ref(edim, 0.0f);
    std::vector<float> got(edim, 0.0f);

    size_t zero_stall_count = 0;
    constexpr size_t kIters = 10000;
    for (size_t it = 0; it < kIters; ++it) {
      const size_t pos = it % tokens.size();
      ASSERT_TRUE(pf.gather_sync(tokens.data(), pos, 1, ref.data()).ok());
      std::fill(got.begin(), got.end(), -999.0f);

      ASSERT_TRUE(pf.prefetch_async(tokens.data(), pos, 1, got.data()).ok());
      // Simulate GPU embedding + layers 0..1 window (~200 us in fast stress test)
      std::this_thread::sleep_for(std::chrono::microseconds(200));

      const auto t0 = std::chrono::steady_clock::now();
      ASSERT_TRUE(pf.wait_ready().ok());
      const auto wait_us =
          std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0)
              .count();
      if (wait_us <= 50) ++zero_stall_count;

      for (size_t i = 0; i < edim; ++i) {
        ASSERT_NEAR(got[i], ref[i], 1e-6);
      }
    }
    // >= 99% overlap
    ASSERT_TRUE(zero_stall_count >= (kIters * 99) / 100);
    pf.close();
  }

  std::error_code ec;
  fs::remove(path, ec);
}

namespace {

struct ScopedEnv {
  std::string name;
  bool had = false;
  std::string old_v;
  ScopedEnv(const char* k, const char* v) : name(k) {
    if (const char* cur = std::getenv(k)) {
      had = true;
      old_v = cur;
    }
    if (v != nullptr) {
      ::setenv(k, v, 1);
    } else {
      ::unsetenv(k);
    }
  }
  ~ScopedEnv() {
    if (had) {
      ::setenv(name.c_str(), old_v.c_str(), 1);
    } else {
      ::unsetenv(name.c_str());
    }
  }
};

uint16_t t37_f32_to_f16(float f) noexcept {
  uint32_t bits = 0;
  std::memcpy(&bits, &f, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
  const uint32_t mant = bits & 0x7FFFFFu;
  if (exp <= 0) return static_cast<uint16_t>(sign);
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

uint32_t t37_row_stride_for(arcjet::ArcjetDType dtype, uint32_t row_dim) noexcept {
  const uint32_t nb = row_dim / 32u;
  switch (dtype) {
    case arcjet::ArcjetDType::IQ4_NL:
    case arcjet::ArcjetDType::W4_ROW128:
      return nb * 18u;  // 72 B/row (straddles 4 KiB boundaries!)
    case arcjet::ArcjetDType::Q5_1:
      return nb * 24u;  // 96 B/row (straddles 4 KiB boundaries!)
    case arcjet::ArcjetDType::Q8_0:
      return nb * 34u;  // 136 B/row (straddles 4 KiB boundaries!)
    default:
      return 0u;
  }
}

std::filesystem::path create_typed_test_engram(const std::string& name, arcjet::ArcjetDType dtype,
                                               uint64_t num_rows, std::vector<uint8_t>* raw_out,
                                               arcjet::ArcjetEngramHeader* hdr_out) {
  namespace fs = std::filesystem;
  const fs::path path = fs::temp_directory_path() / name;
  constexpr uint32_t kRowDim = 128u;
  const uint32_t kStride = t37_row_stride_for(dtype, kRowDim);
  const uint32_t nb = kRowDim / 32u;

  std::mt19937_64 rng(0x37373737ULL ^ static_cast<uint64_t>(dtype));
  std::uniform_real_distribution<float> sdist(-0.3f, 0.3f);
  std::uniform_int_distribution<uint32_t> bdist(0, 255);
  std::uniform_int_distribution<uint32_t> udist(0, 0xFFFFFFFFu);

  raw_out->assign(static_cast<size_t>(num_rows) * kStride, 0u);
  for (uint64_t r = 0; r < num_rows; ++r) {
    uint8_t* row = raw_out->data() + r * kStride;
    for (uint32_t b = 0; b < nb; ++b) {
      float df = sdist(rng);
      if (std::fabs(df) < 1e-4f) df = 0.0625f;
      const uint16_t d16 = t37_f32_to_f16(df);
      if (dtype == arcjet::ArcjetDType::IQ4_NL || dtype == arcjet::ArcjetDType::W4_ROW128) {
        uint8_t* blk = row + b * 18u;
        blk[0] = static_cast<uint8_t>(d16 & 0xFFu);
        blk[1] = static_cast<uint8_t>(d16 >> 8);
        for (uint32_t j = 0; j < 16u; ++j) blk[2u + j] = static_cast<uint8_t>(bdist(rng));
      } else if (dtype == arcjet::ArcjetDType::Q5_1) {
        uint8_t* blk = row + b * 24u;
        const uint16_t m16 = t37_f32_to_f16(sdist(rng));
        const uint32_t qh = udist(rng);
        blk[0] = static_cast<uint8_t>(d16 & 0xFFu);
        blk[1] = static_cast<uint8_t>(d16 >> 8);
        blk[2] = static_cast<uint8_t>(m16 & 0xFFu);
        blk[3] = static_cast<uint8_t>(m16 >> 8);
        std::memcpy(blk + 4u, &qh, 4u);
        for (uint32_t j = 0; j < 16u; ++j) blk[8u + j] = static_cast<uint8_t>(bdist(rng));
      } else if (dtype == arcjet::ArcjetDType::Q8_0) {
        uint8_t* blk = row + b * 34u;
        blk[0] = static_cast<uint8_t>(d16 & 0xFFu);
        blk[1] = static_cast<uint8_t>(d16 >> 8);
        for (uint32_t j = 0; j < 32u; ++j) blk[2u + j] = static_cast<uint8_t>(bdist(rng));
      }
    }
  }

  arcjet::ArcjetEngramHeader hdr{};
  hdr.row_dtype = static_cast<uint32_t>(dtype);
  hdr.num_rows = num_rows;
  hdr.row_dim = kRowDim;
  hdr.row_byte_stride = kStride;
  hdr.ple_layer_id = 2;
  hdr.ple_ngram_size = 3;
  hdr.ple_heads_per_ngram = 8;
  hdr.ple_eos_token_id = arcjet::Qwen4Config::eos_token_id;
  hdr.ple_image_token_id = arcjet::Qwen4Config::image_token_id;
  hdr.ple_layer_multipliers[0] = 23703573157769ULL;
  hdr.ple_layer_multipliers[1] = 20109073645365ULL;
  hdr.ple_layer_multipliers[2] = 8052911324071ULL;
  const uint64_t per_head = num_rows / 16ULL;
  for (uint32_t h = 0; h < 16u; ++h) {
    hdr.ple_head_offsets[h] = static_cast<uint64_t>(h) * per_head;
    hdr.ple_head_vocab_sizes[h] = (h == 15u) ? (num_rows - hdr.ple_head_offsets[h]) : per_head;
  }
  *hdr_out = hdr;

  arcjet::pack::EngramWriter ew;
  if (!ew.open(path.string(), hdr).ok() || !ew.write_rows(raw_out->data(), num_rows).ok() ||
      !ew.finalize().ok()) {
    return {};
  }
  return path;
}

}  // namespace

ARCJET_TEST(engram_t37_direct_io_bit_exact_parity_small_cache_eviction_and_span_coalescing) {
  namespace fs = std::filesystem;
  const arcjet::ArcjetDType dtypes[] = {
      arcjet::ArcjetDType::IQ4_NL,
      arcjet::ArcjetDType::W4_ROW128,
      arcjet::ArcjetDType::Q5_1,
      arcjet::ArcjetDType::Q8_0,
  };

  for (arcjet::ArcjetDType dtype : dtypes) {
    // 2053 rows ensures file_size % 4096 != 0 (non-4K EOF tail) AND plenty of 4 KiB-straddling rows
    // AND table bytes (~148..279 KiB) > 64 KiB small row cache so real evictions + hits occur!
    constexpr uint64_t kNumRows = 2053ULL;
    std::vector<uint8_t> table;
    arcjet::ArcjetEngramHeader hdr{};
    const fs::path path = create_typed_test_engram(
        "arcjet_t37_direct_" + std::to_string(static_cast<int>(dtype)) + ".arcjet-engram", dtype,
        kNumRows, &table, &hdr);
    ASSERT_TRUE(!path.empty());
    ASSERT_TRUE((fs::file_size(path) % 4096ULL) != 0ULL);

    constexpr size_t kTotalToks = 640u;
    std::mt19937_64 rng(0xBEEF0037ULL);
    std::uniform_int_distribution<uint32_t> tdist(0u, 50000u);
    std::vector<uint32_t> tokens(kTotalToks);
    for (size_t i = 0; i < kTotalToks; ++i) {
      // Periodic repeated n-grams + EOS resets to exercise cache hits & EOS context truncation.
      if (i % 29u == 7u) {
        tokens[i] = arcjet::Qwen4Config::eos_token_id;
      } else if (i >= 32u && (i % 8u) < 3u) {
        tokens[i] = tokens[i - 32u];
      } else {
        tokens[i] = tdist(rng);
      }
    }

    arcjet::runtime::EngramPrefetcher pf_mmap, pf_pin, pf_direct;
    {
      arcjet::runtime::EngramOpenOptions o{};
      o.engram_path = path.string();
      o.min_host_headroom_bytes = 0;
      ASSERT_TRUE(pf_mmap.open(o).ok());
      ASSERT_TRUE(!pf_mmap.is_direct_io() && !pf_mmap.is_pinned_ram());
    }
    {
      arcjet::runtime::EngramOpenOptions o{};
      o.engram_path = path.string();
      o.pin_in_ram = true;
      o.min_host_headroom_bytes = 0;
      ASSERT_TRUE(pf_pin.open(o).ok());
      ASSERT_TRUE(pf_pin.is_pinned_ram() && !pf_pin.is_direct_io());
    }
    {
      arcjet::runtime::EngramOpenOptions o{};
      o.engram_path = path.string();
      o.direct_io = true;
      o.row_cache_bytes = 64ULL * 1024ULL;  // 64 KiB small cache forcing evictions + hits!
      o.min_host_headroom_bytes = 0;
      ASSERT_TRUE(pf_direct.open(o).ok());
      ASSERT_TRUE(pf_direct.is_direct_io() && !pf_direct.is_pinned_ram());
    }

    const size_t edim = pf_direct.embed_dim();
    ASSERT_EQ(edim, size_t(2048));
    std::vector<float> out_mmap(kTotalToks * edim, -1.0f);
    std::vector<float> out_pin(kTotalToks * edim, -2.0f);
    std::vector<float> out_direct(kTotalToks * edim, -3.0f);

    ASSERT_TRUE(pf_mmap.gather_sync(tokens.data(), 0, kTotalToks, out_mmap.data()).ok());
    ASSERT_TRUE(pf_pin.gather_sync(tokens.data(), 0, kTotalToks, out_pin.data()).ok());

    // Step 1: large prefill chunk T = 512 (exercises 4 KiB page dedupe + ascending span coalescing
    // + 16-worker parallel pread + 64 KiB CLOCK cache evictions).
    ASSERT_TRUE(pf_direct.prefetch_async(tokens.data(), 0, 512u, out_direct.data()).ok());
    ASSERT_TRUE(pf_direct.wait_ready().ok());
    ASSERT_TRUE(pf_direct.direct_blocks_read() > 0u);
    ASSERT_TRUE(pf_direct.direct_pread_calls() > 0u);
    ASSERT_TRUE(pf_direct.direct_pread_calls() < pf_direct.direct_blocks_read());  // coalesced!
    ASSERT_TRUE(pf_direct.cache_evictions() > 0u);  // 64 KiB cache forced real evictions!
    ASSERT_TRUE(pf_direct.cache_hits() > 0u);

    // Step 2: MTP verify batches (T = 5) from 512..632.
    for (size_t pos = 512u; pos < 632u; pos += 5u) {
      ASSERT_TRUE(
          pf_direct.prefetch_async(tokens.data(), pos, 5u, out_direct.data() + pos * edim).ok());
      ASSERT_TRUE(pf_direct.wait_ready().ok());
    }

    // Step 3: Multi-agent pipelined decode (4 back-to-back T=1 prefetch_async before one wait_ready)
    // and single-token T=1 decode for 632..640.
    for (size_t pos = 632u; pos < 636u; ++pos) {
      ASSERT_TRUE(
          pf_direct.prefetch_async(tokens.data(), pos, 1u, out_direct.data() + pos * edim).ok());
    }
    ASSERT_TRUE(pf_direct.wait_ready().ok());
    for (size_t pos = 636u; pos < 640u; ++pos) {
      ASSERT_TRUE(
          pf_direct.gather_sync(tokens.data(), pos, 1u, out_direct.data() + pos * edim).ok());
    }

    // Immediate repeat of the last T=1 step MUST hit 16/16 in the row cache with 0 disk reads!
    const uint64_t hits_before = pf_direct.cache_hits();
    const uint64_t blks_before = pf_direct.direct_blocks_read();
    std::vector<float> repeat_tok(edim, -9.0f);
    ASSERT_TRUE(pf_direct.gather_sync(tokens.data(), 639u, 1u, repeat_tok.data()).ok());
    ASSERT_EQ(pf_direct.cache_hits() - hits_before, uint64_t(16));
    ASSERT_EQ(pf_direct.direct_blocks_read(), blks_before);

    // BIT-EXACT (0.0f max diff AND bit-for-bit binary equality) vs mmap and pin_in_ram!
    for (size_t i = 0; i < kTotalToks * edim; ++i) {
      ASSERT_EQ(out_direct[i], out_mmap[i]);
      ASSERT_EQ(out_direct[i], out_pin[i]);
    }
    ASSERT_EQ(std::memcmp(out_direct.data(), out_mmap.data(), out_direct.size() * sizeof(float)), 0);
    ASSERT_EQ(std::memcmp(out_direct.data(), out_pin.data(), out_pin.size() * sizeof(float)), 0);
    ASSERT_EQ(std::memcmp(repeat_tok.data(), out_mmap.data() + 639u * edim, edim * sizeof(float)),
              0);

    pf_direct.close();
    pf_pin.close();
    pf_mmap.close();
    std::error_code ec;
    fs::remove(path, ec);
  }
}

ARCJET_TEST(engram_t37_warm_ahead_async_prepopulates_cache_and_survives_caller_buffer_free) {
  namespace fs = std::filesystem;
  std::vector<uint8_t> table;
  arcjet::ArcjetEngramHeader hdr{};
  const fs::path path = create_typed_test_engram("arcjet_t37_warmahead.arcjet-engram",
                                                 arcjet::ArcjetDType::IQ4_NL, 2048ULL, &table, &hdr);
  ASSERT_TRUE(!path.empty());

  std::vector<uint32_t> tokens(512u);
  for (size_t i = 0; i < tokens.size(); ++i) tokens[i] = static_cast<uint32_t>(i * 97u + 13u);

  arcjet::runtime::EngramPrefetcher pf_ref, pf_direct;
  {
    arcjet::runtime::EngramOpenOptions o{};
    o.engram_path = path.string();
    o.pin_in_ram = true;
    o.min_host_headroom_bytes = 0;
    ASSERT_TRUE(pf_ref.open(o).ok());
  }
  {
    arcjet::runtime::EngramOpenOptions o{};
    o.engram_path = path.string();
    o.direct_io = true;
    o.row_cache_bytes = 4ULL * 1024 * 1024;  // 4 MiB cache (>2 MiB THP path; holds entire table)
    o.min_host_headroom_bytes = 0;
    ASSERT_TRUE(pf_direct.open(o).ok());
  }

  // Call warm_ahead_async with a transient buffer that is immediately overwritten & freed!
  {
    std::vector<uint32_t> transient_copy = tokens;
    ASSERT_TRUE(pf_direct.warm_ahead_async(transient_copy.data(), 128u, 256u).ok());
    std::fill(transient_copy.begin(), transient_copy.end(), 0xDEADBEEFu);
  }
  ASSERT_TRUE(pf_direct.wait_warm_ahead().ok());
  const uint64_t blks_after_warm = pf_direct.direct_blocks_read();
  ASSERT_TRUE(blks_after_warm > 0u);

  // Subsequent prefetch_async for [128 .. 384) must hit 100% in the warmed sharded row cache!
  const size_t edim = pf_direct.embed_dim();
  std::vector<float> got(256u * edim, -5.0f);
  std::vector<float> ref(256u * edim, -6.0f);
  ASSERT_TRUE(pf_ref.gather_sync(tokens.data(), 128u, 256u, ref.data()).ok());

  const uint64_t misses_before = pf_direct.cache_misses();
  ASSERT_TRUE(pf_direct.prefetch_async(tokens.data(), 128u, 256u, got.data()).ok());
  ASSERT_TRUE(pf_direct.wait_ready().ok());
  ASSERT_EQ(pf_direct.cache_misses(), misses_before);
  ASSERT_EQ(pf_direct.direct_blocks_read(), blks_after_warm);
  ASSERT_EQ(std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)), 0);

  // Concurrent warm_ahead_async + immediate prefetch_async + immediate close() without deadlock.
  std::vector<float> chunk0(64u * edim, 0.0f);
  ASSERT_TRUE(pf_direct.warm_ahead_async(tokens.data(), 384u, 128u).ok());
  ASSERT_TRUE(pf_direct.prefetch_async(tokens.data(), 0u, 64u, chunk0.data()).ok());
  pf_direct.close();
  ASSERT_TRUE(!pf_direct.is_open());

  pf_ref.close();
  std::error_code ec;
  fs::remove(path, ec);
}

ARCJET_TEST(engram_t37_direct_io_guards_precedence_and_env_controls) {
  namespace fs = std::filesystem;
  // 1. Missing Engram file fails cleanly under direct_io = true!
  {
    arcjet::runtime::EngramPrefetcher pf;
    arcjet::runtime::EngramOpenOptions opts{};
    opts.engram_path = "/nonexistent/models/missing.arcjet-engram";
    opts.direct_io = true;
    auto r = pf.open(opts);
    ASSERT_TRUE(!r.ok());
  }

  const fs::path path = create_test_engram_file("arcjet_t37_env_guard.arcjet-engram", 1024);

  // 2. pin_in_ram = true takes precedence over direct_io = true and ARCJET_ENGRAM_DIRECT_IO=1.
  {
    ScopedEnv e1("ARCJET_ENGRAM_DIRECT_IO", "1");
    arcjet::runtime::EngramPrefetcher pf;
    arcjet::runtime::EngramOpenOptions opts{};
    opts.engram_path = path.string();
    opts.pin_in_ram = true;
    opts.direct_io = true;
    opts.min_host_headroom_bytes = 0;
    ASSERT_TRUE(pf.open(opts).ok());
    ASSERT_TRUE(pf.is_pinned_ram());
    ASSERT_TRUE(!pf.is_direct_io());
    pf.close();
  }

  // 3. ARCJET_ENGRAM_DIRECT_IO=1 and ARCJET_ENGRAM_MODE=direct|stream enable direct_io;
  // ARCJET_ENGRAM_DIRECT_IO=0 disables it cleanly.
  {
    ScopedEnv e1("ARCJET_ENGRAM_DIRECT_IO", "true");
    arcjet::runtime::EngramPrefetcher pf;
    arcjet::runtime::EngramOpenOptions opts{};
    opts.engram_path = path.string();
    opts.min_host_headroom_bytes = 0;
    ASSERT_TRUE(pf.open(opts).ok());
    ASSERT_TRUE(pf.is_direct_io());
    pf.close();
  }
  {
    ScopedEnv e_mode("ARCJET_ENGRAM_MODE", "direct");
    ScopedEnv e_dio("ARCJET_ENGRAM_DIRECT_IO", nullptr);
    arcjet::runtime::EngramPrefetcher pf;
    arcjet::runtime::EngramOpenOptions opts{};
    opts.engram_path = path.string();
    opts.min_host_headroom_bytes = 0;
    ASSERT_TRUE(pf.open(opts).ok());
    ASSERT_TRUE(pf.is_direct_io());
    pf.close();
  }
  {
    ScopedEnv e_dio("ARCJET_ENGRAM_DIRECT_IO", "off");
    arcjet::runtime::EngramPrefetcher pf;
    arcjet::runtime::EngramOpenOptions opts{};
    opts.engram_path = path.string();
    opts.direct_io = true;  // overridden by explicit operator kill-switch = off
    opts.min_host_headroom_bytes = 0;
    ASSERT_TRUE(pf.open(opts).ok());
    ASSERT_TRUE(!pf.is_direct_io());
    pf.close();
  }

  std::error_code ec;
  fs::remove(path, ec);
}

ARCJET_TEST(engram_t37_multi_wave_exact_once_4k_page_deduplication) {
  namespace fs = std::filesystem;
  // 66,000 Q8_0 rows x 136 B = ~8.98 MiB (> 8 MiB = 2048 x 4 KiB staging buffer), forcing
  // multi-wave execution across > 2,190 4 KiB blocks with straddling 136B rows at wave boundaries!
  constexpr uint64_t kNumRows = 66000ULL;
  std::vector<uint8_t> table;
  arcjet::ArcjetEngramHeader hdr{};
  const fs::path path = create_typed_test_engram(
      "arcjet_t37_multiwave_q8.arcjet-engram", arcjet::ArcjetDType::Q8_0, kNumRows, &table, &hdr);
  ASSERT_TRUE(!path.empty());

  constexpr size_t kT = 3072u;
  std::mt19937_64 rng(0x51500037ULL);
  std::uniform_int_distribution<uint32_t> tdist(0u, 200000u);
  std::vector<uint32_t> tokens(kT);
  for (size_t i = 0; i < kT; ++i) tokens[i] = tdist(rng);

  // Compute exact mathematical count of unique 4 KiB file blocks touched by this T=3072 batch.
  std::vector<uint64_t> expected_blocks;
  expected_blocks.reserve(kT * 16u * 2u);
  for (size_t t = 0; t < kT; ++t) {
    uint32_t ctx[3] = {};
    uint64_t rids[16] = {};
    arcjet::cpu::engram_build_context(tokens.data(), t, hdr.ple_eos_token_id, ctx, 3);
    arcjet::cpu::engram_hash_heads(ctx, hdr.ple_layer_multipliers, hdr.ple_head_vocab_sizes,
                                   hdr.ple_head_offsets, rids, 3, 8);
    for (uint64_t rid : rids) {
      const uint64_t boff = hdr.data_offset + rid * static_cast<uint64_t>(hdr.row_byte_stride);
      const uint64_t b0 = boff / 4096ULL;
      const uint64_t b1 = (boff + hdr.row_byte_stride - 1ULL) / 4096ULL;
      expected_blocks.push_back(b0);
      if (b1 != b0) expected_blocks.push_back(b1);
    }
  }
  std::sort(expected_blocks.begin(), expected_blocks.end());
  expected_blocks.erase(std::unique(expected_blocks.begin(), expected_blocks.end()),
                        expected_blocks.end());
  ASSERT_TRUE(expected_blocks.size() > 2048u);  // guarantees >1 2048-block wave!

  arcjet::runtime::EngramPrefetcher pf_pin, pf_direct;
  {
    arcjet::runtime::EngramOpenOptions o{};
    o.engram_path = path.string();
    o.pin_in_ram = true;
    o.min_host_headroom_bytes = 0;
    ASSERT_TRUE(pf_pin.open(o).ok());
  }
  {
    arcjet::runtime::EngramOpenOptions o{};
    o.engram_path = path.string();
    o.direct_io = true;
    o.row_cache_bytes = 0ULL;  // 0 cache so 100% of rows go through wave block deduplication!
    o.min_host_headroom_bytes = 0;
    ASSERT_TRUE(pf_direct.open(o).ok());
  }

  const size_t edim = pf_direct.embed_dim();
  std::vector<float> ref(kT * edim, -1.0f);
  std::vector<float> got(kT * edim, -2.0f);
  ASSERT_TRUE(pf_pin.gather_sync(tokens.data(), 0u, kT, ref.data()).ok());
  ASSERT_TRUE(pf_direct.gather_sync(tokens.data(), 0u, kT, got.data()).ok());

  // Every needed 4 KiB page was read AT MOST ONCE across wave boundaries, and output is bit-exact!
  ASSERT_EQ(pf_direct.direct_blocks_read(), static_cast<uint64_t>(expected_blocks.size()));
  ASSERT_EQ(std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)), 0);

  pf_direct.close();
  pf_pin.close();
  std::error_code ec;
  fs::remove(path, ec);
}

ARCJET_TEST(engram_graceful_shutdown_while_inflight) {
  namespace fs = std::filesystem;
  const fs::path path = create_test_engram_file("arcjet_t11_shutdown.arcjet-engram", 1024);
  const std::vector<uint32_t> tokens = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120};
  std::vector<float> out(5 * 2048, 0.0f);

  for (int cycle = 0; cycle < 18; ++cycle) {
    arcjet::runtime::EngramPrefetcher pf;
    arcjet::runtime::EngramOpenOptions opts{};
    opts.engram_path = path.string();
    opts.pin_in_ram = (cycle % 3 == 1);
    opts.direct_io = (cycle % 3 == 2);
    opts.row_cache_bytes = 64ULL * 1024ULL;
    opts.min_host_headroom_bytes = 0;
    ASSERT_TRUE(pf.open(opts).ok());
    if (opts.direct_io) {
      ASSERT_TRUE(pf.warm_ahead_async(tokens.data(), 5, 7).ok());
    }
    ASSERT_TRUE(pf.prefetch_async(tokens.data(), 0, 5, out.data()).ok());
    // Intentionally close without calling wait_ready() first — must join cleanly
    pf.close();
    ASSERT_TRUE(!pf.is_open());
  }

  std::error_code ec;
  fs::remove(path, ec);
}

ARCJET_TEST(t47_engram_cache_mib_parsing_clamping_and_direct_reader_parity) {
  namespace fs = std::filesystem;
  using arcjet::runtime::EngramOpenOptions;
  using arcjet::runtime::EngramPrefetcher;
  using arcjet::runtime::resolve_engram_cache_bytes;

  constexpr uint64_t kMiB = 1024ULL * 1024ULL;
  bool valid = false;

  // Unset/empty env preserves caller's opts.row_cache_bytes.
  ASSERT_EQ(resolve_engram_cache_bytes(256ULL * kMiB, nullptr, &valid), 256ULL * kMiB);
  ASSERT_TRUE(valid);
  ASSERT_EQ(resolve_engram_cache_bytes(128ULL * kMiB, "", &valid), 128ULL * kMiB);
  ASSERT_TRUE(valid);

  // Clamping to [64, 1024] MiB.
  ASSERT_EQ(resolve_engram_cache_bytes(256ULL * kMiB, "16", &valid), 64ULL * kMiB);
  ASSERT_TRUE(valid);
  ASSERT_EQ(resolve_engram_cache_bytes(256ULL * kMiB, "512", &valid), 512ULL * kMiB);
  ASSERT_TRUE(valid);
  ASSERT_EQ(resolve_engram_cache_bytes(256ULL * kMiB, "4096", &valid), 1024ULL * kMiB);
  ASSERT_TRUE(valid);

  // Invalid strings fall back to opts_row_cache_bytes and flag invalid.
  ASSERT_EQ(resolve_engram_cache_bytes(256ULL * kMiB, "abc", &valid), 256ULL * kMiB);
  ASSERT_TRUE(!valid);
  ASSERT_EQ(resolve_engram_cache_bytes(256ULL * kMiB, "-10", &valid), 256ULL * kMiB);
  ASSERT_TRUE(!valid);

  // End-to-end: ARCJET_ENGRAM_CACHE_MIB=64 sets row_cache_budget_bytes() and direct-IO matches mmap bit-exact.
  const fs::path path = create_test_engram_file("arcjet_t47_engram_cache_mib.arcjet-engram", 1024);
  std::vector<uint32_t> tokens(64);
  for (size_t i = 0; i < tokens.size(); ++i) tokens[i] = static_cast<uint32_t>(100 + i * 3);

  EngramPrefetcher pf_mmap;
  {
    EngramOpenOptions opts{};
    opts.engram_path = path.string();
    opts.min_host_headroom_bytes = 0;
    ASSERT_TRUE(pf_mmap.open(opts).ok());
  }

  ::setenv("ARCJET_ENGRAM_CACHE_MIB", "64", 1);
  EngramPrefetcher pf_direct;
  {
    EngramOpenOptions opts{};
    opts.engram_path = path.string();
    opts.direct_io = true;
    opts.min_host_headroom_bytes = 0;
    ASSERT_TRUE(pf_direct.open(opts).ok());
  }
  ::unsetenv("ARCJET_ENGRAM_CACHE_MIB");

  ASSERT_EQ(pf_direct.row_cache_budget_bytes(), 64ULL * kMiB);
#if !defined(__linux__)
  ASSERT_TRUE(!pf_direct.is_io_uring_active());
#endif

  const size_t edim = pf_direct.embed_dim();
  std::vector<float> ref(64 * edim, 0.0f);
  std::vector<float> got(64 * edim, -1.0f);
  ASSERT_TRUE(pf_mmap.gather_sync(tokens.data(), 0, 64, ref.data()).ok());
  ASSERT_TRUE(pf_direct.gather_sync(tokens.data(), 0, 64, got.data()).ok());
  ASSERT_EQ(std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)), 0);

  pf_direct.close();
  pf_mmap.close();
  std::error_code ec;
  fs::remove(path, ec);
}

ARCJET_TEST(v21_t41_skymont_ecore_topology_parser_and_pin_mode_env) {
  namespace fs = std::filesystem;
  using arcjet::runtime::EngramOpenOptions;
  using arcjet::runtime::EngramPrefetcher;
  using arcjet::runtime::parse_engram_pin_mode_code;
  using arcjet::runtime::parse_skymont_ecore_cpus;

  // 1. Exact Core Ultra 7 255H topology (Arrow Lake-P):
  //    cpu0..5 = Lion Cove P-cores, cpu6..13 = Skymont E-cores (on 24 MiB L3 ring),
  //    cpu14..15 = Crestmont SoC LPE-cores (NO L3!).
  //    cpu_atom="6-15" intersected with index3/shared_cpu_list="0-13" -> exact {6..13}.
  {
    const auto ecores = parse_skymont_ecore_cpus("6-15\n", "0-13\n");
    const std::vector<int> expected = {6, 7, 8, 9, 10, 11, 12, 13};
    ASSERT_EQ(ecores.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
      ASSERT_EQ(ecores[i], expected[i]);
    }
  }

  // 2. Joined multi-core L3 shared_cpu_list lines + unsorted/duplicate ranges.
  {
    const auto ecores = parse_skymont_ecore_cpus("12-15, 6-9", "0-7\n10-13,0-7\n");
    const std::vector<int> expected = {6, 7, 12, 13};
    ASSERT_EQ(ecores.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
      ASSERT_EQ(ecores[i], expected[i]);
    }
  }

  // 3. Non-hybrid / macOS fallback when cpu_atom is absent, and off-L3-only exclusion.
  ASSERT_TRUE(parse_skymont_ecore_cpus("", "0-15").empty());
  ASSERT_TRUE(parse_skymont_ecore_cpus("14-15", "0-13").empty());
  {
    // If sysfs cache index3 is unmounted/empty, preserves valid atom list cleanly.
    const auto atom_only = parse_skymont_ecore_cpus("6-9,invalid,-2,99999", "");
    const std::vector<int> expected = {6, 7, 8, 9};
    ASSERT_EQ(atom_only.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
      ASSERT_EQ(atom_only[i], expected[i]);
    }
  }

  // 4. ARCJET_ENGRAM_PIN_MODE=ecore|pcore|none parser (default ecore == 0).
  bool valid = false;
  ASSERT_EQ(parse_engram_pin_mode_code(nullptr, &valid), 0);
  ASSERT_TRUE(valid);
  ASSERT_EQ(parse_engram_pin_mode_code("", &valid), 0);
  ASSERT_TRUE(valid);
  ASSERT_EQ(parse_engram_pin_mode_code("ecore", &valid), 0);
  ASSERT_TRUE(valid);
  ASSERT_EQ(parse_engram_pin_mode_code("ECORE", &valid), 0);
  ASSERT_TRUE(valid);
  ASSERT_EQ(parse_engram_pin_mode_code("pcore", &valid), 1);
  ASSERT_TRUE(valid);
  ASSERT_EQ(parse_engram_pin_mode_code("PCore", &valid), 1);
  ASSERT_TRUE(valid);
  ASSERT_EQ(parse_engram_pin_mode_code("none", &valid), 2);
  ASSERT_TRUE(valid);
  ASSERT_EQ(parse_engram_pin_mode_code("OFF", &valid), 2);
  ASSERT_TRUE(valid);
  ASSERT_EQ(parse_engram_pin_mode_code("bogus_mode", &valid), 0);
  ASSERT_TRUE(!valid);

  // 5. End-to-end gather parity across ecore, pcore, and none pin modes.
  const fs::path path = create_test_engram_file("arcjet_v21_pin_modes.arcjet-engram", 1024);
  const std::vector<uint32_t> tokens = {7, 19, 42, 108, 511, 1023, 2047, 4095};
  std::vector<float> ref_out;
  for (const char* mode : {"ecore", "pcore", "none"}) {
    ScopedEnv pin_env("ARCJET_ENGRAM_PIN_MODE", mode);
    EngramPrefetcher pf;
    EngramOpenOptions opts{};
    opts.engram_path = path.string();
    opts.min_host_headroom_bytes = 0;
    ASSERT_TRUE(pf.open(opts).ok());
    std::vector<float> got(tokens.size() * pf.embed_dim(), -1.0f);
    ASSERT_TRUE(pf.gather_sync(tokens.data(), 0u, tokens.size(), got.data()).ok());
    if (ref_out.empty()) {
      ref_out = got;
    } else {
      ASSERT_EQ(std::memcmp(ref_out.data(), got.data(), got.size() * sizeof(float)), 0);
    }
    pf.close();
  }
  std::error_code ec;
  fs::remove(path, ec);
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
