#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

#include "arcjet/engram_prefetch.h"
#include "arcjet/format_io.h"

namespace {

std::filesystem::path create_bench_file(const std::filesystem::path& path, uint64_t num_rows) {
  constexpr uint32_t kRowDim = 128;
  constexpr uint32_t kStride = (kRowDim / 32) * 18;  // IQ4_NL = 72 B/row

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
    hdr.ple_head_vocab_sizes[h] = num_rows / 16;
    hdr.ple_head_offsets[h] = static_cast<uint64_t>(h) * (num_rows / 16);
  }

  arcjet::pack::EngramWriter ew;
  auto r = ew.open(path.string(), hdr);
  if (!r.ok()) {
    std::fprintf(stderr, "Failed to open %s: %s\n", path.c_str(), r.message().c_str());
    std::exit(1);
  }

  constexpr uint64_t kChunkRows = 65536;
  std::vector<uint8_t> chunk(kChunkRows * kStride, 0x3C);
  uint64_t rem = num_rows;
  while (rem > 0) {
    const uint64_t n = std::min(rem, kChunkRows);
    r = ew.write_rows(chunk.data(), n);
    if (!r.ok()) {
      std::fprintf(stderr, "write_rows failed: %s\n", r.message().c_str());
      std::exit(1);
    }
    rem -= n;
  }
  r = ew.finalize();
  if (!r.ok()) {
    std::fprintf(stderr, "finalize failed: %s\n", r.message().c_str());
    std::exit(1);
  }
  return path;
}

void drop_page_cache(const std::filesystem::path& path) {
#if defined(__linux__)
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd >= 0) {
    ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    ::close(fd);
  }
#else
  (void)path;
#endif
}

}  // namespace

int main(int argc, char** argv) {
  std::string path_arg;
  bool pin_ram = false;
  bool direct_io = false;
  uint64_t cache_mib = 256;
  size_t iters = 200;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--engram" && i + 1 < argc) {
      path_arg = argv[++i];
    } else if (a == "--pin") {
      pin_ram = true;
    } else if (a == "--direct") {
      direct_io = true;
    } else if (a == "--cache-mib" && i + 1 < argc) {
      cache_mib = static_cast<uint64_t>(std::strtoull(argv[++i], nullptr, 10));
    } else if (a == "--iters" && i + 1 < argc) {
      iters = static_cast<size_t>(std::strtoull(argv[++i], nullptr, 10));
    }
  }

  bool created_temp = false;
  std::filesystem::path path = path_arg;
  if (path.empty()) {
    created_temp = true;
    path = std::filesystem::temp_directory_path() / "arcjet_t11_nvme_bench.arcjet-engram";
    // ~144 MiB synthetic table (2M rows * 72 B) so random 4 KiB pages span many OS pages
    create_bench_file(path, 2ULL * 1024 * 1024);
  }

  arcjet::runtime::EngramPrefetcher pf;
  arcjet::runtime::EngramOpenOptions opts{};
  opts.engram_path = path.string();
  opts.pin_in_ram = pin_ram;
  opts.direct_io = direct_io;
  opts.row_cache_bytes = cache_mib * 1024ULL * 1024ULL;
  opts.min_host_headroom_bytes = 0;

  auto r = pf.open(opts);
  if (!r.ok()) {
    std::fprintf(stderr, "EngramPrefetcher::open failed: %s\n", r.message().c_str());
    if (created_temp) std::filesystem::remove(path);
    return 1;
  }

  std::vector<uint32_t> tokens(iters + 16);
  for (size_t i = 0; i < tokens.size(); ++i) {
    tokens[i] = static_cast<uint32_t>((i * 2654435761ULL + 17) % 248000);
  }
  std::vector<float> dst(pf.embed_dim(), 0.0f);

  // 1. Measure raw gather_sync latency (cold page cache if mmap)
  std::vector<double> gather_us;
  gather_us.reserve(iters);
  for (size_t i = 0; i < iters; ++i) {
    if (!pin_ram) drop_page_cache(path);
    const auto t0 = std::chrono::steady_clock::now();
    r = pf.gather_sync(tokens.data(), i + 3, 1, dst.data());
    const auto t1 = std::chrono::steady_clock::now();
    if (!r.ok()) {
      std::fprintf(stderr, "gather_sync failed: %s\n", r.message().c_str());
      return 1;
    }
    gather_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
  }

  // 2. Measure async overlap behind simulated 1.1 ms GPU embedding + layers 0..1
  std::vector<double> wait_stall_us;
  wait_stall_us.reserve(iters);
  for (size_t i = 0; i < iters; ++i) {
    if (!pin_ram) drop_page_cache(path);
    r = pf.prefetch_async(tokens.data(), i + 3, 1, dst.data());
    if (!r.ok()) {
      std::fprintf(stderr, "prefetch_async failed: %s\n", r.message().c_str());
      return 1;
    }
    std::this_thread::sleep_for(std::chrono::microseconds(1100));
    const auto t0 = std::chrono::steady_clock::now();
    r = pf.wait_ready();
    const auto t1 = std::chrono::steady_clock::now();
    if (!r.ok()) {
      std::fprintf(stderr, "wait_ready failed: %s\n", r.message().c_str());
      return 1;
    }
    wait_stall_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
  }

  std::sort(gather_us.begin(), gather_us.end());
  std::sort(wait_stall_us.begin(), wait_stall_us.end());
  const double g_p50 = gather_us[gather_us.size() / 2];
  const double g_p99 = gather_us[(gather_us.size() * 99) / 100];
  const double w_p50 = wait_stall_us[wait_stall_us.size() / 2];
  const double w_p99 = wait_stall_us[(wait_stall_us.size() * 99) / 100];

  std::printf("engram_bench path=%s mode=%s iters=%zu\n", path.c_str(),
              pf.is_pinned_ram() ? "ram_pinned" : (pf.is_direct_io() ? "direct_io" : "mmap"),
              iters);
  std::printf("  16-row gather_sync: p50=%.2f us, p99=%.2f us\n", g_p50, g_p99);
  std::printf("  Layer-2 wait_ready stall (behind 1100 us GPU window): p50=%.2f us, p99=%.2f us\n",
              w_p50, w_p99);

  pf.close();
  if (created_temp) {
    std::error_code ec;
    std::filesystem::remove(path, ec);
  }
  return 0;
}
