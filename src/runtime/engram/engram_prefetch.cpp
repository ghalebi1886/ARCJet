#include "arcjet/engram_prefetch.h"

#include <fcntl.h>
#include <pthread.h>
#if defined(__linux__)
#include <sched.h>
#endif
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include "../kvdisk/io_uring_reader.h"
#include "engram_dequant.h"
#include "engram_guard.h"
#include "engram_row_cache.h"
#include "ze_arena.h"

namespace arcjet::runtime {

namespace {

constexpr size_t kDirectPageBytes = 4096u;
constexpr size_t kMaxDirectRowStride = 4096u;
constexpr size_t kDirectStageBlocks = 2048u;        // 8 MiB pre-allocated 4K-aligned wave buffer
constexpr size_t kDirectWarmWaveBlocks = 128u;      // 512 KiB preemptible lookahead wave
constexpr uint32_t kMaxCoalescedSpanBlocks = 16u;   // 64 KiB max span -> high QD across 16 workers
constexpr size_t kPreallocBatchItems = 4096u * 16u; // Zero steady-state allocs up to T=4096

inline void cpu_pause() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
  _mm_pause();
#elif defined(__aarch64__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  std::this_thread::yield();
#endif
}

bool ascii_iequals(std::string_view a, std::string_view b) noexcept {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    const unsigned char ca = static_cast<unsigned char>(a[i]);
    const unsigned char cb = static_cast<unsigned char>(b[i]);
    const char la =
        (ca >= 'A' && ca <= 'Z') ? static_cast<char>(ca + ('a' - 'A')) : static_cast<char>(ca);
    const char lb =
        (cb >= 'A' && cb <= 'Z') ? static_cast<char>(cb + ('a' - 'A')) : static_cast<char>(cb);
    if (la != lb) return false;
  }
  return true;
}

void warn_invalid_env_once(const char* name, const char* val, const char* expected,
                           const char* fallback) noexcept {
  static std::mutex warn_mu;
  static std::vector<std::string> seen;
  const std::string key = std::string(name) + "=" + (val ? val : "");
  {
    std::lock_guard<std::mutex> lk(warn_mu);
    if (std::find(seen.begin(), seen.end(), key) != seen.end()) return;
    if (seen.size() < 32u) seen.push_back(key);
  }
  std::fprintf(stderr, "[arcjet-engram] WARNING: invalid %s='%s' (expected %s); using %s\n", name,
               val ? val : "", expected, fallback);
}

bool resolve_direct_io_option(const EngramOpenOptions& opts) noexcept {
  if (opts.pin_in_ram) return false;
  bool use_direct = opts.direct_io;

  if (const char* mode_env = std::getenv("ARCJET_ENGRAM_MODE")) {
    if (mode_env[0] != '\0') {
      const std::string_view m(mode_env);
      if (ascii_iequals(m, "direct") || ascii_iequals(m, "stream")) {
        use_direct = true;
      } else if (ascii_iequals(m, "mmap") || ascii_iequals(m, "pin")) {
        // Explicit opts.direct_io kept when container default ARCJET_ENGRAM_MODE=mmap is set.
      } else {
        warn_invalid_env_once("ARCJET_ENGRAM_MODE", mode_env, "mmap|pin|direct|stream",
                              use_direct ? "direct" : "mmap");
      }
    }
  }

  if (const char* dio_env = std::getenv("ARCJET_ENGRAM_DIRECT_IO")) {
    if (dio_env[0] != '\0') {
      const std::string_view v(dio_env);
      if (v == "1" || ascii_iequals(v, "true") || ascii_iequals(v, "on")) {
        use_direct = true;
      } else if (v == "0" || ascii_iequals(v, "false") || ascii_iequals(v, "off")) {
        use_direct = false;
      } else {
        warn_invalid_env_once("ARCJET_ENGRAM_DIRECT_IO", dio_env, "1/true/on or 0/false/off",
                              use_direct ? "true" : "false");
      }
    }
  }
  return use_direct;
}

uint32_t local_crc32c(const void* data, size_t len) noexcept {
  const auto* bytes = static_cast<const uint8_t*>(data);
  uint32_t crc = 0xFFFFFFFFu;
  for (size_t i = 0; i < len; ++i) {
    crc ^= bytes[i];
    for (int bit = 0; bit < 8; ++bit) {
      const uint32_t mask = static_cast<uint32_t>(-static_cast<int32_t>(crc & 1u));
      crc = (crc >> 1) ^ (0x82F63B78u & mask);
    }
  }
  return ~crc;
}

bool min_row_bytes_for_dtype(ArcjetDType dtype, uint32_t row_dim, size_t* min_bytes_out) noexcept {
  switch (dtype) {
    case ArcjetDType::FP32:
      *min_bytes_out = static_cast<size_t>(row_dim) * 4u;
      return true;
    case ArcjetDType::FP16_XE:
      *min_bytes_out = static_cast<size_t>(row_dim) * 2u;
      return true;
    case ArcjetDType::Q8_0:
      if (row_dim % 32u != 0u) return false;
      *min_bytes_out = static_cast<size_t>(row_dim / 32u) * 34u;
      return true;
    case ArcjetDType::Q5_1:
      if (row_dim % 32u != 0u) return false;
      *min_bytes_out = static_cast<size_t>(row_dim / 32u) * 24u;
      return true;
    case ArcjetDType::IQ4_NL:
    case ArcjetDType::W4_ROW128:
      if (row_dim % 32u != 0u) return false;
      *min_bytes_out = static_cast<size_t>(row_dim / 32u) * 18u;
      return true;
    default:
      return false;
  }
}

Result<void> hash_tokens_to_rows(const ArcjetEngramHeader& header,
                                 const uint32_t* token_history,
                                 size_t pos0,
                                 size_t T,
                                 uint64_t* row_ids) noexcept {
  const uint32_t ng = header.ple_ngram_size;
  const uint32_t hpng = header.ple_heads_per_ngram;
  const uint32_t n_heads = (ng - 1u) * hpng;
  uint32_t ctx[8] = {};

  for (size_t t = 0; t < T; ++t) {
    const size_t pos = pos0 + t;
    ctx[0] = token_history[pos];
    bool hit_eos = false;
    for (uint32_t j = 1; j < ng; ++j) {
      if (hit_eos || pos < j || token_history[pos - j] == header.ple_eos_token_id) {
        ctx[j] = header.ple_eos_token_id;
        hit_eos = true;
      } else {
        ctx[j] = token_history[pos - j];
      }
    }

    for (uint32_t n = 2; n <= ng; ++n) {
      uint64_t mixed = 0;
      for (uint32_t j = 0; j < n; ++j) {
        mixed ^= static_cast<uint64_t>(ctx[j]) * header.ple_layer_multipliers[j];
      }
      const uint32_t base_h = (n - 2u) * hpng;
      for (uint32_t hl = 0; hl < hpng; ++hl) {
        const uint32_t h = base_h + hl;
        const uint64_t vocab = header.ple_head_vocab_sizes[h];
        if (vocab == 0) {
          return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "Zero ple_head_vocab_size");
        }
        const uint64_t rem = mixed % vocab;
        if (header.ple_head_offsets[h] >= header.num_rows ||
            rem >= header.num_rows - header.ple_head_offsets[h]) {
          return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "Engram row_id out of bounds");
        }
        row_ids[t * n_heads + h] = rem + header.ple_head_offsets[h];
      }
    }
  }
  return Result<void>::Ok();
}

}  // namespace

// Pure, host-testable Linux CPU list & Skymont E-core topology helpers (v21-T4.1).
std::vector<int> parse_cpu_range_list(std::string_view list_str);
std::vector<int> parse_skymont_ecore_cpus(std::string_view atom_cpus_str,
                                          std::string_view l3_shared_str);
int parse_engram_pin_mode_code(const char* env_val, bool* is_valid_out = nullptr) noexcept;

std::vector<int> parse_cpu_range_list(std::string_view list_str) {
  std::vector<int> cpus;
  size_t pos = 0u;
  while (pos < list_str.size()) {
    while (pos < list_str.size() &&
           (list_str[pos] == ' ' || list_str[pos] == '\t' || list_str[pos] == '\r' ||
            list_str[pos] == '\n' || list_str[pos] == ',' || list_str[pos] == ';')) {
      ++pos;
    }
    if (pos >= list_str.size()) break;
    size_t end = pos;
    while (end < list_str.size() && list_str[end] != ',' && list_str[end] != ';' &&
           list_str[end] != '\n' && list_str[end] != '\r') {
      ++end;
    }
    std::string_view tok = list_str.substr(pos, end - pos);
    while (!tok.empty() && (tok.back() == ' ' || tok.back() == '\t')) {
      tok.remove_suffix(1u);
    }
    pos = end;
    if (tok.empty()) continue;

    const size_t dash = tok.find('-');
    if (dash == std::string_view::npos) {
      int c = -1;
      const auto [ptr, ec] = std::from_chars(tok.data(), tok.data() + tok.size(), c);
      if (ec == std::errc() && ptr == tok.data() + tok.size() && c >= 0 && c < 4096) {
        cpus.push_back(c);
      }
    } else {
      const std::string_view lhs = tok.substr(0u, dash);
      const std::string_view rhs = tok.substr(dash + 1u);
      int a = -1;
      int b = -1;
      const auto [p1, ec1] = std::from_chars(lhs.data(), lhs.data() + lhs.size(), a);
      const auto [p2, ec2] = std::from_chars(rhs.data(), rhs.data() + rhs.size(), b);
      if (ec1 == std::errc() && p1 == lhs.data() + lhs.size() && ec2 == std::errc() &&
          p2 == rhs.data() + rhs.size() && a >= 0 && b >= a && b < 4096) {
        for (int c = a; c <= b; ++c) cpus.push_back(c);
      }
    }
  }
  std::sort(cpus.begin(), cpus.end());
  cpus.erase(std::unique(cpus.begin(), cpus.end()), cpus.end());
  return cpus;
}

std::vector<int> parse_skymont_ecore_cpus(std::string_view atom_cpus_str,
                                          std::string_view l3_shared_str) {
  const std::vector<int> atom = parse_cpu_range_list(atom_cpus_str);
  if (atom.empty()) return {};
  const std::vector<int> l3 = parse_cpu_range_list(l3_shared_str);
  if (l3.empty()) {
    return atom;
  }
  std::vector<int> ecores;
  ecores.reserve(atom.size());
  for (int c : atom) {
    if (std::binary_search(l3.begin(), l3.end(), c)) {
      ecores.push_back(c);
    }
  }
  return ecores;
}

namespace {

enum class EngramPinMode : uint8_t {
  ECore = 0u,  // Default: Skymont E-cores (cpu6..13 on 255H), keeping Lion Cove P-cores in C6
  PCore = 1u,  // Opt-in legacy P-core pinning (cpu0..5 on 255H)
  None = 2u,   // Unpinned OS scheduling
};

EngramPinMode resolve_engram_pin_mode(const char* env_val, bool* is_valid_out = nullptr) noexcept {
  if (is_valid_out) *is_valid_out = true;
  if (!env_val || env_val[0] == '\0') return EngramPinMode::ECore;
  std::string_view sv(env_val);
  while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t')) sv.remove_prefix(1u);
  while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' ||
                         sv.back() == '\n')) {
    sv.remove_suffix(1u);
  }
  if (sv.empty() || ascii_iequals(sv, "ecore")) return EngramPinMode::ECore;
  if (ascii_iequals(sv, "pcore")) return EngramPinMode::PCore;
  if (ascii_iequals(sv, "none") || ascii_iequals(sv, "off")) return EngramPinMode::None;
  if (is_valid_out) *is_valid_out = false;
  warn_invalid_env_once("ARCJET_ENGRAM_PIN_MODE", env_val, "ecore|pcore|none", "ecore");
  return EngramPinMode::ECore;
}

}  // namespace

int parse_engram_pin_mode_code(const char* env_val, bool* is_valid_out) noexcept {
  return static_cast<int>(resolve_engram_pin_mode(env_val, is_valid_out));
}

namespace {

#if defined(__linux__)
std::string read_sysfs_line(const std::string& path) {
  std::ifstream f(path);
  std::string line;
  if (f.is_open() && std::getline(f, line)) return line;
  return {};
}

std::string collect_sysfs_l3_shared_cpu_lists() {
  std::string combined;
  std::vector<int> scan_cpus = parse_cpu_range_list(read_sysfs_line("/sys/devices/system/cpu/present"));
  if (scan_cpus.empty()) {
    const unsigned hw = std::max(16u, std::thread::hardware_concurrency());
    for (unsigned i = 0u; i < std::min(hw, 256u); ++i) scan_cpus.push_back(static_cast<int>(i));
  }
  for (int c : scan_cpus) {
    const std::string line = read_sysfs_line(
        "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/cache/index3/shared_cpu_list");
    if (!line.empty()) {
      if (!combined.empty()) combined.push_back(',');
      combined.append(line);
    }
  }
  return combined;
}

std::vector<int> filter_by_process_affinity(const std::vector<int>& candidates) {
  if (candidates.empty()) return {};
  cpu_set_t mask;
  CPU_ZERO(&mask);
  if (::sched_getaffinity(0, sizeof(mask), &mask) != 0) return candidates;
  std::vector<int> filtered;
  filtered.reserve(candidates.size());
  for (int c : candidates) {
    if (c >= 0 && c < CPU_SETSIZE && CPU_ISSET(c, &mask)) {
      filtered.push_back(c);
    }
  }
  return filtered.empty() ? candidates : filtered;
}

std::vector<int> fallback_non_lpe_cpus(const std::string& l3_str) {
  std::vector<int> l3 = parse_cpu_range_list(l3_str);
  if (!l3.empty()) return filter_by_process_affinity(l3);

  std::vector<int> core = parse_cpu_range_list(read_sysfs_line("/sys/devices/cpu_core/cpus"));
  if (!core.empty()) return filter_by_process_affinity(core);

  const std::vector<int> lpe = parse_cpu_range_list(read_sysfs_line("/sys/devices/cpu_lowpower/cpus"));
  const unsigned hw = std::thread::hardware_concurrency();
  const unsigned n = hw > 0u ? hw : 4u;
  std::vector<int> all;
  for (unsigned c = 0u; c < n; ++c) {
    const int ci = static_cast<int>(c);
    if (!std::binary_search(lpe.begin(), lpe.end(), ci)) all.push_back(ci);
  }
  if (all.empty()) {
    for (unsigned c = 0u; c < n; ++c) all.push_back(static_cast<int>(c));
  }
  return filter_by_process_affinity(all);
}

std::vector<int> detect_skymont_ecore_cpus() {
  const std::string atom_str = read_sysfs_line("/sys/devices/cpu_atom/cpus");
  const std::string l3_str = collect_sysfs_l3_shared_cpu_lists();
  if (!atom_str.empty()) {
    std::vector<int> ecores = parse_skymont_ecore_cpus(atom_str, l3_str);
    if (l3_str.empty()) {
      const std::vector<int> lpe =
          parse_cpu_range_list(read_sysfs_line("/sys/devices/cpu_lowpower/cpus"));
      if (!lpe.empty()) {
        std::vector<int> non_lpe;
        for (int c : ecores) {
          if (!std::binary_search(lpe.begin(), lpe.end(), c)) non_lpe.push_back(c);
        }
        ecores = std::move(non_lpe);
      }
    }
    if (!ecores.empty()) return filter_by_process_affinity(ecores);
  }
  return fallback_non_lpe_cpus(l3_str);
}

std::vector<int> detect_p_core_cpus() {
  const std::string core_str = read_sysfs_line("/sys/devices/cpu_core/cpus");
  if (!core_str.empty()) {
    std::vector<int> pcores = parse_cpu_range_list(core_str);
    if (!pcores.empty()) return filter_by_process_affinity(pcores);
  }
  return fallback_non_lpe_cpus(collect_sysfs_l3_shared_cpu_lists());
}

void pin_current_thread_to_cpu(int cpu_id) noexcept {
  if (cpu_id < 0 || cpu_id >= CPU_SETSIZE) return;
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu_id, &set);
  (void)::pthread_setaffinity_np(::pthread_self(), sizeof(set), &set);
}
#elif defined(__APPLE__)
std::vector<int> detect_skymont_ecore_cpus() {
  return {0, 1, 2, 3};
}
std::vector<int> detect_p_core_cpus() {
  return {0, 1, 2, 3};
}
void pin_current_thread_to_cpu(int cpu_id) noexcept {
  if (cpu_id < 0) return;
  (void)::pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
}
#else
std::vector<int> detect_skymont_ecore_cpus() {
  return {0, 1, 2, 3};
}
std::vector<int> detect_p_core_cpus() {
  return {0, 1, 2, 3};
}
void pin_current_thread_to_cpu(int) noexcept {}
#endif

// Compute bounded OS page-cache advice bytes for an mmap'd Engram table at load time.
// Strictly respects ADR-0003 `min_host_headroom_bytes` (>= 6 GiB) so large 11-22 GiB
// Engram files never blow host RAM headroom or stall container startup.
uint64_t compute_engram_startup_advise_bytes(uint64_t file_size,
                                             uint64_t mem_available_bytes,
                                             uint64_t min_headroom_bytes,
                                             uint64_t max_cap_bytes) noexcept {
  if (file_size == 0 || max_cap_bytes == 0) return 0;
  if (mem_available_bytes > 0 && min_headroom_bytes > 0) {
    if (mem_available_bytes <= min_headroom_bytes) {
      return 0;
    }
    const uint64_t surplus = mem_available_bytes - min_headroom_bytes;
    const uint64_t safe_budget = surplus / 4ULL;
    return std::min({file_size, max_cap_bytes, safe_budget});
  }
  return std::min(file_size, max_cap_bytes);
}

uint64_t query_engram_advise_cap_bytes() noexcept {
  constexpr uint64_t kDefaultCapBytes = 256ULL * 1024 * 1024;
  const char* env = std::getenv("ARCJET_ENGRAM_ADVISE_MIB");
  if (!env || env[0] == '\0') return kDefaultCapBytes;
  const std::string_view sv(env);
  uint64_t mib = 0;
  const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), mib);
  if (ec != std::errc() || ptr != sv.data() + sv.size()) return kDefaultCapBytes;
  if (mib == 0ULL) return 0ULL;
  constexpr uint64_t kMaxMib = 4096ULL;
  return std::min<uint64_t>(mib, kMaxMib) * 1024ULL * 1024ULL;
}

struct AlignedIoArena {
  uint8_t* ptr = nullptr;
  size_t bytes = 0u;
  ~AlignedIoArena() { reset(); }
  bool allocate(size_t n) noexcept {
    reset();
    if (n == 0u) return true;
    void* raw = nullptr;
    if (::posix_memalign(&raw, kDirectPageBytes, n) != 0) return false;
    ptr = static_cast<uint8_t*>(raw);
    bytes = n;
    return true;
  }
  void reset() noexcept {
    std::free(ptr);
    ptr = nullptr;
    bytes = 0u;
  }
};

}  // namespace

struct EngramPrefetcher::Impl {
  static constexpr size_t kRingCap = 64;
  static constexpr size_t kRingMask = kRingCap - 1;
  static constexpr size_t kMmapHelpers = 3;    // 1 coordinator + 3 helpers = 4 Skymont E-core threads
  static constexpr size_t kDirectHelpers = 15; // 1 coordinator + 15 helpers = 16 pread threads (QD=16)

  enum class PoolMode : uint8_t {
    MmapOrPinnedDequant = 0,
    DirectProbeHits = 1,
    DirectPreadSpans = 2,
    DirectPopulateAndDequant = 3,
  };

  struct PrefetchJob {
    uint64_t seq = 0;
    const uint32_t* token_history = nullptr;
    size_t pos0 = 0;
    size_t T = 0;
    float* dst_host_f32 = nullptr;
  };

  struct MissRef {
    uint64_t row_id = 0;
    uint32_t item_idx = 0;
  };

  struct UniqueMissGroup {
    uint64_t row_id = 0;
    uint32_t miss_begin = 0;
    uint32_t miss_end = 0;
    uint32_t stage_blk_idx = 0;
    uint16_t byte_in_blk = 0;
  };

  struct IoSpan {
    uint64_t first_blk = 0;
    uint32_t num_blks = 0;
    uint32_t stage_blk_off = 0;
  };

  struct PoolWork {
    PoolMode mode = PoolMode::MmapOrPinnedDequant;
    const uint64_t* row_ids = nullptr;
    float* dst = nullptr;
    size_t total_items = 0;
    uint32_t row_dim = 0;
    size_t stride = 0;
    ArcjetDType dtype = ArcjetDType::IQ4_NL;
    size_t chunk_size = 1;
  };

  bool is_open = false;
  bool pinned_ram = false;
  bool direct_io = false;
  bool using_o_direct_fd = false;
  ArcjetEngramHeader header{};
  int fd = -1;         // buffered O_RDONLY fd (also EOF tail fallback for O_DIRECT)
  int direct_fd = -1;  // O_DIRECT fd on Linux when supported by filesystem
  uint64_t file_size_bytes = 0;
  void* map_ptr = nullptr;
  size_t map_size = 0;
  void* ram_buf = nullptr;
  size_t ram_buf_size = 0;
  const uint8_t* table_data = nullptr;
  size_t page_size = 4096;

  // Direct-IO sharded row cache + pre-allocated wave workspace (zero steady-state allocations)
  EngramShardedRowCache row_cache;
  uint64_t effective_row_cache_bytes = 0;
  AlignedIoArena io_stage;
  IoUringReader uring_reader;
  std::vector<IoUringReader::ReadReq> uring_reqs;
  std::vector<uint8_t> hit_flags;
  std::vector<MissRef> miss_items;
  std::vector<UniqueMissGroup> miss_groups;
  std::vector<uint64_t> wave_blocks;
  std::vector<IoSpan> io_spans;
  alignas(64) std::atomic<bool> pread_failed{false};

  // Telemetry counters
  alignas(64) std::atomic<uint64_t> stat_cache_hits{0};
  alignas(64) std::atomic<uint64_t> stat_cache_misses{0};
  alignas(64) std::atomic<uint64_t> stat_blocks_read{0};
  alignas(64) std::atomic<uint64_t> stat_pread_calls{0};

  // SPSC Ring Buffer (producer = caller thread, consumer = coordinator thread)
  struct SlotStatus {
    ErrorCode code = ErrorCode::OK;
    std::string msg;
  };
  std::array<PrefetchJob, kRingCap> ring{};
  std::array<SlotStatus, kRingCap> slot_status{};
  alignas(64) std::atomic<size_t> head{0};
  alignas(64) std::atomic<size_t> tail{0};

  uint64_t submitted_seq = 0;
  uint64_t checked_seq = 0;
  alignas(64) std::atomic<uint64_t> completed_seq{0};
  alignas(64) std::atomic<bool> coord_sleeping{false};
  alignas(64) std::atomic<bool> waiter_sleeping{false};
  alignas(64) std::atomic<uint64_t> wake_seq{0};
  alignas(64) std::atomic<bool> stop_flag{false};
  alignas(64) std::atomic<bool> helper_stop_flag{false};

  // Non-blocking warm_ahead_async state (strictly lower priority than SPSC ring)
  std::mutex warm_mu;
  std::condition_variable warm_done_cv;
  std::vector<uint64_t> warm_pending_rows;
  uint64_t warm_req_seq = 0;
  uint64_t warm_done_seq = 0;
  alignas(64) std::atomic<bool> warm_pending{false};
  std::vector<uint64_t> coord_warm_rows;

  // Helper pool state (driven only by coordinator thread)
  PoolWork pool_work{};
  alignas(64) std::atomic<uint64_t> pool_epoch{0};
  alignas(64) std::atomic<size_t> pool_next_idx{0};
  alignas(64) std::atomic<size_t> pool_done_count{0};

  std::vector<uint64_t> coord_row_ids;
  std::thread coord_thread;
  std::array<std::thread, kDirectHelpers> helper_threads;
  size_t active_helpers = kMmapHelpers;
  bool threads_running = false;

  void reset_telemetry() noexcept {
    stat_cache_hits.store(0u, std::memory_order_relaxed);
    stat_cache_misses.store(0u, std::memory_order_relaxed);
    stat_blocks_read.store(0u, std::memory_order_relaxed);
    stat_pread_calls.store(0u, std::memory_order_relaxed);
  }

  void start_threads() {
    if (threads_running) return;
    stop_flag.store(false, std::memory_order_relaxed);
    helper_stop_flag.store(false, std::memory_order_relaxed);
    head.store(0, std::memory_order_relaxed);
    tail.store(0, std::memory_order_relaxed);
    submitted_seq = 0;
    checked_seq = 0;
    completed_seq.store(0, std::memory_order_relaxed);
    coord_sleeping.store(false, std::memory_order_relaxed);
    waiter_sleeping.store(false, std::memory_order_relaxed);
    wake_seq.store(0, std::memory_order_relaxed);
    pool_epoch.store(0, std::memory_order_relaxed);
    warm_pending.store(false, std::memory_order_relaxed);
    {
      std::lock_guard<std::mutex> lk(warm_mu);
      warm_pending_rows.clear();
      warm_req_seq = 0;
      warm_done_seq = 0;
    }

    active_helpers = (direct_io && !uring_reader.is_ready()) ? kDirectHelpers : kMmapHelpers;
    const EngramPinMode pin_mode = resolve_engram_pin_mode(std::getenv("ARCJET_ENGRAM_PIN_MODE"));
    const std::vector<int> cpus =
        (pin_mode == EngramPinMode::None)
            ? std::vector<int>{}
            : (pin_mode == EngramPinMode::PCore ? detect_p_core_cpus()
                                                : detect_skymont_ecore_cpus());
    // Pin 1:1 to selected cores (default Skymont E-cores cpu6..9 on 255H) whenever we are not
    // oversubscribing 16 blocking pread workers onto fewer cores.
    const bool pin_workers =
        (pin_mode != EngramPinMode::None) && !cpus.empty() &&
        (!direct_io || (active_helpers + 1u <= cpus.size()));
    for (size_t i = 0; i < active_helpers; ++i) {
      const int cpu = pin_workers ? cpus[(i + 1) % cpus.size()] : -1;
      helper_threads[i] = std::thread([this, cpu]() { helper_loop(cpu); });
    }
    const int coord_cpu = pin_workers ? cpus[0] : -1;
    coord_thread = std::thread([this, coord_cpu]() { coord_loop(coord_cpu); });
    threads_running = true;
  }

  void stop_threads() noexcept {
    if (!threads_running) return;
    // Stage 1: stop and join coordinator FIRST while helpers stay alive to finish any in-flight
    // run_on_pool() epoch without deadlock.
    stop_flag.store(true, std::memory_order_release);
    wake_seq.fetch_add(1, std::memory_order_release);
    wake_seq.notify_all();
    warm_done_cv.notify_all();
    if (coord_thread.joinable()) coord_thread.join();

    // Stage 2: coordinator is joined and will never start another pool epoch; stop helpers cleanly.
    helper_stop_flag.store(true, std::memory_order_release);
    pool_epoch.fetch_add(1, std::memory_order_release);
    pool_epoch.notify_all();
    for (size_t i = 0; i < active_helpers; ++i) {
      if (helper_threads[i].joinable()) helper_threads[i].join();
    }
    threads_running = false;
  }

  bool pread_direct_span(uint64_t aligned_off, size_t aligned_len, uint8_t* aligned_dst) noexcept {
    if (aligned_off >= file_size_bytes || aligned_len == 0u) return false;
    const size_t expected =
        static_cast<size_t>(std::min<uint64_t>(aligned_len, file_size_bytes - aligned_off));
    size_t done = 0u;

    if (using_o_direct_fd && direct_fd >= 0) {
      while (done < expected && ((done & (kDirectPageBytes - 1u)) == 0u)) {
        const ssize_t n = ::pread(direct_fd, aligned_dst + done, aligned_len - done,
                                  static_cast<off_t>(aligned_off + done));
        if (n > 0) {
          done += static_cast<size_t>(n);
          if (done >= expected) return true;
        } else if (n == 0) {
          break;
        } else {
          if (errno == EINTR) continue;
          // Fall through to buffered_fd on EINVAL / EOPNOTSUPP (e.g. non-4K EOF tail).
          break;
        }
      }
    }

    while (done < expected) {
      const ssize_t n = ::pread(fd, aligned_dst + done, expected - done,
                                static_cast<off_t>(aligned_off + done));
      if (n > 0) {
        done += static_cast<size_t>(n);
      } else if (n < 0 && errno == EINTR) {
        continue;
      } else {
        return false;
      }
    }

#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
    if (!using_o_direct_fd && fd >= 0) {
      (void)::posix_fadvise(fd, static_cast<off_t>(aligned_off), static_cast<off_t>(expected),
                            POSIX_FADV_DONTNEED);
    }
#endif
    return true;
  }

  void process_pool_items(const PoolWork& w) noexcept {
    switch (w.mode) {
      case PoolMode::MmapOrPinnedDequant: {
        while (true) {
          const size_t start = pool_next_idx.fetch_add(w.chunk_size, std::memory_order_relaxed);
          if (start >= w.total_items) break;
          const size_t end = std::min(start + w.chunk_size, w.total_items);
          for (size_t idx = start; idx < end; ++idx) {
            const uint8_t* row_ptr = table_data + w.row_ids[idx] * w.stride;
            float* out_ptr = w.dst + idx * w.row_dim;
            engram_dequant_row(w.dtype, row_ptr, out_ptr, w.row_dim);
          }
        }
        break;
      }
      case PoolMode::DirectProbeHits: {
        alignas(64) uint8_t row_buf[kMaxDirectRowStride];
        uint64_t local_hits = 0u;
        while (true) {
          const size_t start = pool_next_idx.fetch_add(w.chunk_size, std::memory_order_relaxed);
          if (start >= w.total_items) break;
          const size_t end = std::min(start + w.chunk_size, w.total_items);
          for (size_t idx = start; idx < end; ++idx) {
            if (row_cache.lookup_and_copy(w.row_ids[idx], row_buf)) {
              hit_flags[idx] = 1u;
              ++local_hits;
              if (w.dst != nullptr) {
                engram_dequant_row(w.dtype, row_buf, w.dst + idx * w.row_dim, w.row_dim);
              }
            } else {
              hit_flags[idx] = 0u;
            }
          }
        }
        if (w.dst != nullptr && local_hits > 0u) {
          stat_cache_hits.fetch_add(local_hits, std::memory_order_relaxed);
        }
        break;
      }
      case PoolMode::DirectPreadSpans: {
        while (true) {
          const size_t s_idx = pool_next_idx.fetch_add(1u, std::memory_order_relaxed);
          if (s_idx >= io_spans.size()) break;
          if (pread_failed.load(std::memory_order_relaxed)) break;
          const IoSpan& sp = io_spans[s_idx];
          const uint64_t byte_off = sp.first_blk * kDirectPageBytes;
          const size_t byte_len = static_cast<size_t>(sp.num_blks) * kDirectPageBytes;
          uint8_t* dst_ptr =
              io_stage.ptr + static_cast<size_t>(sp.stage_blk_off) * kDirectPageBytes;
          if (!pread_direct_span(byte_off, byte_len, dst_ptr)) {
            pread_failed.store(true, std::memory_order_release);
            break;
          }
        }
        break;
      }
      case PoolMode::DirectPopulateAndDequant: {
        while (true) {
          const size_t start = pool_next_idx.fetch_add(w.chunk_size, std::memory_order_relaxed);
          if (start >= miss_groups.size()) break;
          const size_t end = std::min(start + w.chunk_size, miss_groups.size());
          for (size_t g_idx = start; g_idx < end; ++g_idx) {
            const UniqueMissGroup& g = miss_groups[g_idx];
            const uint8_t* raw_row =
                io_stage.ptr + static_cast<size_t>(g.stage_blk_idx) * kDirectPageBytes +
                g.byte_in_blk;
            row_cache.insert(g.row_id, raw_row);
            if (w.dst != nullptr) {
              const size_t first_item = miss_items[g.miss_begin].item_idx;
              float* first_out = w.dst + first_item * w.row_dim;
              engram_dequant_row(w.dtype, raw_row, first_out, w.row_dim);
              for (uint32_t m = g.miss_begin + 1u; m < g.miss_end; ++m) {
                float* dup_out = w.dst + static_cast<size_t>(miss_items[m].item_idx) * w.row_dim;
                std::memcpy(dup_out, first_out, static_cast<size_t>(w.row_dim) * sizeof(float));
              }
            }
          }
        }
        break;
      }
    }
  }

  void run_on_pool(PoolMode mode, const uint64_t* row_ids, float* dst, size_t total_items,
                   uint32_t row_dim, size_t stride, ArcjetDType dtype, size_t chunk_size) noexcept {
    pool_work.mode = mode;
    pool_work.row_ids = row_ids;
    pool_work.dst = dst;
    pool_work.total_items = total_items;
    pool_work.row_dim = row_dim;
    pool_work.stride = stride;
    pool_work.dtype = dtype;
    pool_work.chunk_size = std::max<size_t>(1u, chunk_size);

    pool_next_idx.store(0u, std::memory_order_relaxed);
    pool_done_count.store(0u, std::memory_order_relaxed);
    if (active_helpers > 0u) {
      pool_epoch.fetch_add(1u, std::memory_order_release);
      pool_epoch.notify_all();
    }

    process_pool_items(pool_work);

    uint32_t spins = 0u;
    while (true) {
      const size_t done = pool_done_count.load(std::memory_order_acquire);
      if (done >= active_helpers) break;
      if (spins < 256u) {
        cpu_pause();
        ++spins;
      } else {
        pool_done_count.wait(done, std::memory_order_acquire);
      }
    }
  }

  void helper_loop(int cpu_id) noexcept {
    pin_current_thread_to_cpu(cpu_id);
    uint64_t seen_epoch = 0;
    while (!helper_stop_flag.load(std::memory_order_acquire)) {
      uint64_t cur = pool_epoch.load(std::memory_order_acquire);
      if (cur == seen_epoch) {
        pool_epoch.wait(seen_epoch, std::memory_order_acquire);
        continue;
      }
      seen_epoch = cur;
      if (helper_stop_flag.load(std::memory_order_acquire)) break;
      process_pool_items(pool_work);
      if (pool_done_count.fetch_add(1u, std::memory_order_release) + 1u >= active_helpers) {
        pool_done_count.notify_all();
      }
    }
  }

  Result<void> execute_direct_batch(const uint64_t* row_ids, size_t total_items, float* dst,
                                    size_t max_wave_blocks) noexcept {
    const uint32_t row_dim = header.row_dim;
    const size_t stride = header.row_byte_stride;
    const auto dtype = static_cast<ArcjetDType>(header.row_dtype);

    miss_items.clear();
    if (miss_items.capacity() < total_items) miss_items.reserve(total_items);

    // Phase 1: Probe 64-shard CLOCK row cache (and dequantize hits immediately).
    if (total_items <= 64u) {
      alignas(64) uint8_t row_buf[kMaxDirectRowStride];
      uint64_t hits = 0u;
      for (size_t i = 0; i < total_items; ++i) {
        if (row_cache.lookup_and_copy(row_ids[i], row_buf)) {
          ++hits;
          if (dst != nullptr) {
            engram_dequant_row(dtype, row_buf, dst + i * row_dim, row_dim);
          }
        } else {
          miss_items.push_back(MissRef{row_ids[i], static_cast<uint32_t>(i)});
        }
      }
      if (dst != nullptr && hits > 0u) {
        stat_cache_hits.fetch_add(hits, std::memory_order_relaxed);
      }
    } else {
      if (hit_flags.size() < total_items) hit_flags.resize(total_items);
      const size_t chunk = std::max<size_t>(16u, total_items / ((active_helpers + 1u) * 2u));
      run_on_pool(PoolMode::DirectProbeHits, row_ids, dst, total_items, row_dim, stride, dtype,
                  chunk);
      for (size_t i = 0; i < total_items; ++i) {
        if (hit_flags[i] == 0u) {
          miss_items.push_back(MissRef{row_ids[i], static_cast<uint32_t>(i)});
        }
      }
    }

    if (miss_items.empty()) return Result<void>::Ok();

    // Phase 2: Sort misses ascending by row_id (== ascending file offset).
    std::sort(miss_items.begin(), miss_items.end(),
              [](const MissRef& a, const MissRef& b) { return a.row_id < b.row_id; });

    // Count unique row misses vs intra-batch coalesced duplicate hits on foreground gathers.
    if (dst != nullptr) {
      uint64_t unique_misses = 0u;
      for (size_t i = 0; i < miss_items.size();) {
        ++unique_misses;
        const uint64_t rid = miss_items[i].row_id;
        ++i;
        while (i < miss_items.size() && miss_items[i].row_id == rid) ++i;
      }
      const uint64_t intra_batch_hits = miss_items.size() - unique_misses;
      stat_cache_misses.fetch_add(unique_misses, std::memory_order_relaxed);
      if (intra_batch_hits > 0u) {
        stat_cache_hits.fetch_add(intra_batch_hits, std::memory_order_relaxed);
      }
    }

    // Phase 3: Process unique missing rows in bounded 4 KiB-deduplicated waves.
    // Carry over the trailing 4 KiB block across wave boundaries whenever the next wave's first
    // missing row starts in that block, guaranteeing every 4 KiB page is read AT MOST ONCE per batch.
    const size_t wave_blk_cap = std::min<size_t>(max_wave_blocks, kDirectStageBlocks);
    size_t cursor = 0u;
    bool has_carried_blk = false;
    uint64_t carried_blk_id = 0u;
    while (cursor < miss_items.size()) {
      miss_groups.clear();
      wave_blocks.clear();
      io_spans.clear();

      size_t io_start_blk_idx = 0u;
      if (has_carried_blk) {
        wave_blocks.push_back(carried_blk_id);
        io_start_blk_idx = 1u;
        has_carried_blk = false;
      }

      while (cursor < miss_items.size()) {
        const uint64_t rid = miss_items[cursor].row_id;
        size_t grp_end = cursor + 1u;
        while (grp_end < miss_items.size() && miss_items[grp_end].row_id == rid) {
          ++grp_end;
        }

        const uint64_t byte_off = header.data_offset + rid * static_cast<uint64_t>(stride);
        const uint64_t first_blk = byte_off / kDirectPageBytes;
        const uint64_t last_blk = (byte_off + stride - 1u) / kDirectPageBytes;

        size_t new_blks_needed = 0u;
        for (uint64_t b = first_blk; b <= last_blk; ++b) {
          if (wave_blocks.empty() || b > wave_blocks.back()) ++new_blks_needed;
        }
        if (!miss_groups.empty() && wave_blocks.size() + new_blks_needed > wave_blk_cap) {
          break;
        }

        uint32_t first_stage_idx = 0u;
        for (uint64_t b = first_blk; b <= last_blk; ++b) {
          if (wave_blocks.empty() || b > wave_blocks.back()) {
            if (b == first_blk) first_stage_idx = static_cast<uint32_t>(wave_blocks.size());
            wave_blocks.push_back(b);
          } else if (b == first_blk) {
            first_stage_idx = static_cast<uint32_t>(wave_blocks.size() - 1u);
          }
        }

        miss_groups.push_back(UniqueMissGroup{
            rid,
            static_cast<uint32_t>(cursor),
            static_cast<uint32_t>(grp_end),
            first_stage_idx,
            static_cast<uint16_t>(byte_off & (kDirectPageBytes - 1u)),
        });
        cursor = grp_end;
      }

      if (miss_groups.empty()) break;

      // Coalesce newly needed 4 KiB blocks [io_start_blk_idx .. wave_blocks.size()) into ascending
      // IoSpans (<= 64 KiB each for QD=16 fan-out), skipping slot 0 when carried from prior wave.
      size_t blk_i = io_start_blk_idx;
      while (blk_i < wave_blocks.size()) {
        const uint64_t start_blk = wave_blocks[blk_i];
        uint32_t count = 1u;
        while (blk_i + count < wave_blocks.size() && count < kMaxCoalescedSpanBlocks &&
               wave_blocks[blk_i + count] == start_blk + count) {
          ++count;
        }
        io_spans.push_back(IoSpan{start_blk, count, static_cast<uint32_t>(blk_i)});
        blk_i += count;
      }

      const size_t new_blocks_read = wave_blocks.size() - io_start_blk_idx;
      if (new_blocks_read > 0u) {
        stat_blocks_read.fetch_add(new_blocks_read, std::memory_order_relaxed);
      }
      if (!io_spans.empty()) {
        stat_pread_calls.fetch_add(io_spans.size(), std::memory_order_relaxed);
        pread_failed.store(false, std::memory_order_relaxed);
        bool uring_done = false;
        if (uring_reader.is_ready()) {
          uring_reqs.clear();
          const int read_fd = (using_o_direct_fd && direct_fd >= 0) ? direct_fd : fd;
          bool eof_tail_ok = true;
          for (const IoSpan& sp : io_spans) {
            const uint64_t off = sp.first_blk * kDirectPageBytes;
            const uint64_t len = static_cast<uint64_t>(sp.num_blks) * kDirectPageBytes;
            uint8_t* dst_ptr =
                io_stage.ptr + static_cast<size_t>(sp.stage_blk_off) * kDirectPageBytes;
            if (off + len <= file_size_bytes) {
              uring_reqs.push_back(IoUringReader::ReadReq{
                  read_fd, off, dst_ptr, static_cast<uint32_t>(len), 0u,
                  uring_reader.has_registered_buffers()});
            } else if (!pread_direct_span(off, static_cast<size_t>(len), dst_ptr)) {
              eof_tail_ok = false;
              break;
            }
          }
          if (eof_tail_ok &&
              (uring_reqs.empty() ||
               uring_reader.submit_and_wait_reads(uring_reqs.data(), uring_reqs.size()))) {
            uring_done = true;
          }
        }
        if (!uring_done) {
          if (io_spans.size() == 1u) {
            const IoSpan& sp = io_spans[0];
            uint8_t* dst_ptr =
                io_stage.ptr + static_cast<size_t>(sp.stage_blk_off) * kDirectPageBytes;
            if (!pread_direct_span(sp.first_blk * kDirectPageBytes,
                                   static_cast<size_t>(sp.num_blks) * kDirectPageBytes, dst_ptr)) {
              return Result<void>::Err(ErrorCode::IO_ERROR, "Engram direct_io pread failed");
            }
          } else {
            run_on_pool(PoolMode::DirectPreadSpans, nullptr, nullptr, io_spans.size(), row_dim,
                        stride, dtype, 1u);
            if (pread_failed.load(std::memory_order_acquire)) {
              return Result<void>::Err(ErrorCode::IO_ERROR, "Engram direct_io parallel pread failed");
            }
          }
        }
      }

      // Populate sharded row cache + dequantize into dst.
      if (miss_groups.size() <= 32u) {
        for (const UniqueMissGroup& g : miss_groups) {
          const uint8_t* raw_row =
              io_stage.ptr + static_cast<size_t>(g.stage_blk_idx) * kDirectPageBytes +
              g.byte_in_blk;
          row_cache.insert(g.row_id, raw_row);
          if (dst != nullptr) {
            const size_t first_item = miss_items[g.miss_begin].item_idx;
            float* first_out = dst + first_item * row_dim;
            engram_dequant_row(dtype, raw_row, first_out, row_dim);
            for (uint32_t m = g.miss_begin + 1u; m < g.miss_end; ++m) {
              float* dup_out = dst + static_cast<size_t>(miss_items[m].item_idx) * row_dim;
              std::memcpy(dup_out, first_out, static_cast<size_t>(row_dim) * sizeof(float));
            }
          }
        }
      } else {
        const size_t chunk =
            std::max<size_t>(4u, miss_groups.size() / ((active_helpers + 1u) * 2u));
        run_on_pool(PoolMode::DirectPopulateAndDequant, nullptr, dst, miss_groups.size(), row_dim,
                    stride, dtype, chunk);
      }

      // If the next wave's first missing row shares our final 4 KiB page, carry it to slot 0!
      if (cursor < miss_items.size() && !wave_blocks.empty()) {
        const uint64_t next_byte_off =
            header.data_offset + miss_items[cursor].row_id * static_cast<uint64_t>(stride);
        const uint64_t next_first_blk = next_byte_off / kDirectPageBytes;
        if (next_first_blk == wave_blocks.back()) {
          const size_t last_slot = wave_blocks.size() - 1u;
          if (last_slot > 0u) {
            std::memmove(io_stage.ptr, io_stage.ptr + last_slot * kDirectPageBytes,
                         kDirectPageBytes);
          }
          has_carried_blk = true;
          carried_blk_id = next_first_blk;
        }
      }
    }

    return Result<void>::Ok();
  }

  Result<void> execute_job(const PrefetchJob& job) noexcept {
    if (job.T == 0) return Result<void>::Ok();

    const uint32_t ng = header.ple_ngram_size;
    const uint32_t hpng = header.ple_heads_per_ngram;
    const uint32_t n_heads = (ng - 1u) * hpng;
    const uint32_t row_dim = header.row_dim;
    const size_t stride = header.row_byte_stride;
    const auto dtype = static_cast<ArcjetDType>(header.row_dtype);
    const size_t total_items = job.T * static_cast<size_t>(n_heads);

    uint64_t stack_rows[32];
    uint64_t* row_ids = stack_rows;
    if (total_items > 32) {
      if (coord_row_ids.size() < total_items) coord_row_ids.resize(total_items);
      row_ids = coord_row_ids.data();
    }

    auto hr = hash_tokens_to_rows(header, job.token_history, job.pos0, job.T, row_ids);
    if (!hr.ok()) return hr;

    if (direct_io) {
      return execute_direct_batch(row_ids, total_items, job.dst_host_f32, kDirectStageBlocks);
    }

    // Issue parallel MADV_WILLNEED readahead when backed by NVMe mmap
    if (!pinned_ram) {
      const uintptr_t pmask = ~(static_cast<uintptr_t>(page_size) - 1u);
      uintptr_t prev_start = 0u;
      uintptr_t prev_end = 0u;
      for (size_t i = 0; i < total_items; ++i) {
        const uint8_t* row_ptr = table_data + row_ids[i] * stride;
        const uintptr_t start_addr = reinterpret_cast<uintptr_t>(row_ptr) & pmask;
        const uintptr_t end_addr =
            (reinterpret_cast<uintptr_t>(row_ptr + stride - 1) & pmask) + page_size;
        if (start_addr == prev_start && end_addr == prev_end) continue;
        prev_start = start_addr;
        prev_end = end_addr;
        ::madvise(reinterpret_cast<void*>(start_addr), end_addr - start_addr, MADV_WILLNEED);
      }
    }

    // Fast path for single-token / MTP decode (<= 32 rows; MADV_WILLNEED already queued async IO)
    if (total_items <= 32) {
      for (size_t i = 0; i < total_items; ++i) {
        const uint8_t* row_ptr = table_data + row_ids[i] * stride;
        engram_dequant_row(dtype, row_ptr, job.dst_host_f32 + i * row_dim, row_dim);
      }
      return Result<void>::Ok();
    }

    // Fan out across coordinator + helper P-core threads for parallel NVMe page-ins & dequant
    const size_t chunk = std::max<size_t>(1u, total_items / ((active_helpers + 1u) * 2u));
    run_on_pool(PoolMode::MmapOrPinnedDequant, row_ids, job.dst_host_f32, total_items, row_dim,
                stride, dtype, chunk);
    return Result<void>::Ok();
  }

  void drain_spsc_ring() noexcept {
    while (!stop_flag.load(std::memory_order_acquire)) {
      const size_t t = tail.load(std::memory_order_relaxed);
      if (head.load(std::memory_order_acquire) == t) break;
      const PrefetchJob job = ring[t & kRingMask];
      tail.store(t + 1, std::memory_order_release);

      Result<void> res = execute_job(job);
      slot_status[job.seq & kRingMask] =
          res.ok() ? SlotStatus{ErrorCode::OK, {}} : SlotStatus{res.error(), res.message()};
      completed_seq.store(job.seq, std::memory_order_release);
      std::atomic_thread_fence(std::memory_order_seq_cst);
      if (waiter_sleeping.load(std::memory_order_acquire)) {
        completed_seq.notify_all();
      }
    }
  }

  void execute_pending_warm_ahead() noexcept {
    uint64_t seq = 0u;
    coord_warm_rows.clear();
    {
      std::lock_guard<std::mutex> lk(warm_mu);
      if (warm_pending_rows.empty()) {
        warm_pending.store(false, std::memory_order_release);
        warm_done_seq = warm_req_seq;
        warm_done_cv.notify_all();
        return;
      }
      seq = warm_req_seq;
      coord_warm_rows.swap(warm_pending_rows);
      warm_pending.store(false, std::memory_order_release);
    }

    if (direct_io && !coord_warm_rows.empty()) {
      // Slice warm-ahead into non-reentrant 512-row (~32-token) batches so urgent SPSC ring jobs
      // can preempt cleanly between slices without aliasing execute_direct_batch workspace vectors.
      constexpr size_t kWarmSliceRows = 512u;
      for (size_t off = 0u; off < coord_warm_rows.size(); off += kWarmSliceRows) {
        if (stop_flag.load(std::memory_order_acquire) ||
            warm_pending.load(std::memory_order_acquire)) {
          break;
        }
        drain_spsc_ring();
        if (stop_flag.load(std::memory_order_acquire)) break;
        const size_t n = std::min<size_t>(kWarmSliceRows, coord_warm_rows.size() - off);
        (void)execute_direct_batch(coord_warm_rows.data() + off, n, /*dst=*/nullptr,
                                   kDirectWarmWaveBlocks);
      }
    } else if (!pinned_ram && table_data != nullptr) {
      const size_t stride = header.row_byte_stride;
      const uintptr_t pmask = ~(static_cast<uintptr_t>(page_size) - 1u);
      for (size_t i = 0; i < coord_warm_rows.size(); ++i) {
        if ((i & 255u) == 0u) {
          if (stop_flag.load(std::memory_order_acquire)) break;
          drain_spsc_ring();
        }
        const uint8_t* row_ptr = table_data + coord_warm_rows[i] * stride;
        const uintptr_t start_addr = reinterpret_cast<uintptr_t>(row_ptr) & pmask;
        const uintptr_t end_addr =
            (reinterpret_cast<uintptr_t>(row_ptr + stride - 1) & pmask) + page_size;
        ::madvise(reinterpret_cast<void*>(start_addr), end_addr - start_addr, MADV_WILLNEED);
      }
    }

    {
      std::lock_guard<std::mutex> lk(warm_mu);
      if (seq > warm_done_seq) warm_done_seq = seq;
    }
    warm_done_cv.notify_all();
  }

  void coord_loop(int cpu_id) noexcept {
    pin_current_thread_to_cpu(cpu_id);
    while (!stop_flag.load(std::memory_order_acquire)) {
      const size_t t = tail.load(std::memory_order_relaxed);
      bool has_ring = (head.load(std::memory_order_acquire) != t);
      bool has_warm = warm_pending.load(std::memory_order_acquire);

      if (!has_ring && !has_warm) {
        for (int spin = 0; spin < 2048; ++spin) {
          cpu_pause();
          if (head.load(std::memory_order_acquire) != t ||
              warm_pending.load(std::memory_order_acquire) ||
              stop_flag.load(std::memory_order_acquire)) {
            has_ring = (head.load(std::memory_order_acquire) != t);
            has_warm = warm_pending.load(std::memory_order_acquire);
            break;
          }
        }
      }

      if (!has_ring && !has_warm) {
        if (stop_flag.load(std::memory_order_acquire)) break;
        const uint64_t obs = wake_seq.load(std::memory_order_acquire);
        coord_sleeping.store(true, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (head.load(std::memory_order_acquire) == t &&
            !warm_pending.load(std::memory_order_acquire) &&
            !stop_flag.load(std::memory_order_acquire)) {
          wake_seq.wait(obs, std::memory_order_acquire);
        }
        coord_sleeping.store(false, std::memory_order_relaxed);
        continue;
      }

      if (has_ring) {
        drain_spsc_ring();
      } else if (has_warm) {
        execute_pending_warm_ahead();
      }
    }
    warm_done_cv.notify_all();
  }
};

EngramPrefetcher::EngramPrefetcher() : impl_(std::make_unique<Impl>()) {}

EngramPrefetcher::~EngramPrefetcher() {
  close();
}

bool EngramPrefetcher::is_open() const noexcept {
  return impl_->is_open;
}

const ArcjetEngramHeader& EngramPrefetcher::header() const noexcept {
  return impl_->header;
}

uint32_t EngramPrefetcher::total_heads() const noexcept {
  if (!impl_->is_open || impl_->header.ple_ngram_size < 2) return 0;
  return (impl_->header.ple_ngram_size - 1u) * impl_->header.ple_heads_per_ngram;
}

uint32_t EngramPrefetcher::embed_dim() const noexcept {
  return total_heads() * impl_->header.row_dim;
}

uint64_t resolve_engram_cache_bytes(uint64_t opts_row_cache_bytes,
                                    const char* env_val,
                                    bool* is_valid_out) noexcept {
  if (is_valid_out) *is_valid_out = true;
  if (env_val == nullptr || env_val[0] == '\0') {
    return opts_row_cache_bytes;
  }
  const std::string_view sv(env_val);
  uint64_t mib = 0;
  const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), mib);
  if (ec != std::errc() || ptr != sv.data() + sv.size()) {
    if (is_valid_out) *is_valid_out = false;
    return opts_row_cache_bytes;
  }
  constexpr uint64_t kMinMib = 64ULL;
  constexpr uint64_t kMaxMib = 1024ULL;
  const uint64_t clamped = std::clamp<uint64_t>(mib, kMinMib, kMaxMib);
  return clamped * 1024ULL * 1024ULL;
}

bool EngramPrefetcher::is_pinned_ram() const noexcept {
  return impl_->pinned_ram;
}

bool EngramPrefetcher::is_direct_io() const noexcept {
  return impl_->direct_io;
}

bool EngramPrefetcher::is_io_uring_active() const noexcept {
  return impl_->direct_io && impl_->uring_reader.is_ready();
}

uint64_t EngramPrefetcher::row_cache_budget_bytes() const noexcept {
  return impl_->effective_row_cache_bytes;
}

uint64_t EngramPrefetcher::cache_hits() const noexcept {
  return impl_->stat_cache_hits.load(std::memory_order_relaxed);
}

uint64_t EngramPrefetcher::cache_misses() const noexcept {
  return impl_->stat_cache_misses.load(std::memory_order_relaxed);
}

uint64_t EngramPrefetcher::cache_evictions() const noexcept {
  return impl_->row_cache.total_evictions();
}

uint64_t EngramPrefetcher::direct_blocks_read() const noexcept {
  return impl_->stat_blocks_read.load(std::memory_order_relaxed);
}

uint64_t EngramPrefetcher::direct_pread_calls() const noexcept {
  return impl_->stat_pread_calls.load(std::memory_order_relaxed);
}

Result<void> EngramPrefetcher::open(const EngramOpenOptions& opts) {
  close();
  if (opts.engram_path.empty()) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "Empty engram_path");
  }

  // Enforce storage policy: never mmap or direct-stream Engram tables from rotational HDDs
  if (!opts.pin_in_ram) {
    auto guard = check_engram_storage_path(opts.engram_path, false);
    if (!guard.ok()) return guard;
  }

  const int fd = ::open(opts.engram_path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    return Result<void>::Err(ErrorCode::IO_ERROR,
                             "Failed to open engram file: " + opts.engram_path);
  }

  struct stat st{};
  if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(ArcjetEngramHeader))) {
    ::close(fd);
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                             "Engram file too small: " + opts.engram_path);
  }
  const size_t file_size = static_cast<size_t>(st.st_size);

  ArcjetEngramHeader hdr{};
  if (::pread(fd, &hdr, sizeof(hdr), 0) != static_cast<ssize_t>(sizeof(hdr))) {
    ::close(fd);
    return Result<void>::Err(ErrorCode::IO_ERROR, "Failed to read ArcjetEngramHeader");
  }

  static constexpr char kMagic[8] = {'A', 'R', 'C', 'E', '\0', '\0', '\0', '\1'};
  if (std::memcmp(hdr.magic, kMagic, 8) != 0) {
    ::close(fd);
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "Invalid .arcjet-engram magic");
  }
  if (hdr.format_version != kArcjetFormatVersion) {
    ::close(fd);
    return Result<void>::Err(ErrorCode::UNSUPPORTED, "Unsupported .arcjet-engram version");
  }
  const uint32_t calc_crc = local_crc32c(&hdr, offsetof(ArcjetEngramHeader, header_crc32c));
  if (calc_crc != hdr.header_crc32c) {
    ::close(fd);
    return Result<void>::Err(ErrorCode::CHECKSUM_MISMATCH,
                             ".arcjet-engram header CRC32C mismatch");
  }

  if (hdr.ple_ngram_size < 2 || hdr.ple_ngram_size > 8 || hdr.ple_heads_per_ngram == 0 ||
      hdr.ple_heads_per_ngram > 32 || hdr.num_rows == 0 || hdr.row_dim == 0 ||
      hdr.row_dim > (1u << 20) || hdr.row_byte_stride == 0) {
    ::close(fd);
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "Invalid .arcjet-engram dimensions");
  }
  size_t min_stride = 0u;
  if (!min_row_bytes_for_dtype(static_cast<ArcjetDType>(hdr.row_dtype), hdr.row_dim, &min_stride)) {
    ::close(fd);
    return Result<void>::Err(ErrorCode::UNSUPPORTED, "Unsupported .arcjet-engram row_dtype/dim");
  }
  if (hdr.row_byte_stride < min_stride) {
    ::close(fd);
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                             "Invalid .arcjet-engram row_byte_stride < dtype minimum");
  }

  const uint32_t n_heads = (hdr.ple_ngram_size - 1u) * hdr.ple_heads_per_ngram;
  if (n_heads == 0 || n_heads > 32) {
    ::close(fd);
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "Invalid .arcjet-engram head count");
  }
  for (uint32_t h = 0; h < n_heads; ++h) {
    if (hdr.ple_head_vocab_sizes[h] == 0u || hdr.ple_head_offsets[h] >= hdr.num_rows ||
        hdr.ple_head_vocab_sizes[h] > hdr.num_rows - hdr.ple_head_offsets[h]) {
      ::close(fd);
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                               "Invalid .arcjet-engram head offset/vocab bounds");
    }
  }
  if (hdr.num_rows >
      (std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(hdr.row_byte_stride))) {
    ::close(fd);
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, ".arcjet-engram table size overflow");
  }
  const uint64_t table_bytes = hdr.num_rows * static_cast<uint64_t>(hdr.row_byte_stride);
  if (hdr.data_offset > file_size || table_bytes > file_size - hdr.data_offset) {
    ::close(fd);
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, ".arcjet-engram payload truncated");
  }

  const long ps = ::sysconf(_SC_PAGESIZE);
  impl_->page_size = (ps > 0) ? static_cast<size_t>(ps) : 4096u;
  impl_->header = hdr;
  impl_->file_size_bytes = static_cast<uint64_t>(file_size);
  impl_->pinned_ram = false;
  impl_->direct_io = false;
  impl_->using_o_direct_fd = false;
  impl_->reset_telemetry();

  const bool use_direct = resolve_direct_io_option(opts);

  if (opts.pin_in_ram) {
    const uint64_t avail = query_host_mem_available_bytes();
    if (avail > 0) {
      auto hr = validate_mem_headroom(avail, table_bytes, opts.min_host_headroom_bytes);
      if (!hr.ok()) {
        ::close(fd);
        return hr;
      }
    }
    void* ram = ::mmap(nullptr, static_cast<size_t>(table_bytes), PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ram == MAP_FAILED) {
      ::close(fd);
      return Result<void>::Err(ErrorCode::OUT_OF_MEMORY, "Failed to allocate RAM-pinned engram");
    }
#ifdef MADV_HUGEPAGE
    ::madvise(ram, static_cast<size_t>(table_bytes), MADV_HUGEPAGE);
#endif
    // Stream file into 2 MiB THP RAM buffer via pread (works cleanly from any storage tier)
    size_t done = 0;
    auto* dst = static_cast<uint8_t*>(ram);
    while (done < static_cast<size_t>(table_bytes)) {
      const size_t chunk =
          std::min<size_t>(static_cast<size_t>(table_bytes) - done, 16ULL * 1024 * 1024);
      const ssize_t nread =
          ::pread(fd, dst + done, chunk, static_cast<off_t>(hdr.data_offset + done));
      if (nread <= 0) {
        if (nread < 0 && errno == EINTR) continue;
        ::munmap(ram, static_cast<size_t>(table_bytes));
        ::close(fd);
        return Result<void>::Err(ErrorCode::IO_ERROR, "Failed reading engram into pinned RAM");
      }
      done += static_cast<size_t>(nread);
    }
    ::close(fd);
    impl_->fd = -1;
    impl_->ram_buf = ram;
    impl_->ram_buf_size = static_cast<size_t>(table_bytes);
    impl_->table_data = static_cast<const uint8_t*>(ram);
    impl_->pinned_ram = true;
  } else if (use_direct) {
    if (hdr.row_byte_stride > kMaxDirectRowStride) {
      ::close(fd);
      return Result<void>::Err(ErrorCode::UNSUPPORTED,
                               "Engram row_byte_stride exceeds 4096B direct_io limit");
    }
    const char* cache_env = std::getenv("ARCJET_ENGRAM_CACHE_MIB");
    bool cache_env_valid = true;
    const uint64_t effective_cache_bytes =
        resolve_engram_cache_bytes(opts.row_cache_bytes, cache_env, &cache_env_valid);
    if (!cache_env_valid && cache_env != nullptr) {
      warn_invalid_env_once("ARCJET_ENGRAM_CACHE_MIB", cache_env, "integer in [64, 1024] MiB",
                            "default row_cache_bytes");
    }
    if (effective_cache_bytes > (1ULL << 40)) {
      ::close(fd);
      return Result<void>::Err(ErrorCode::OUT_OF_MEMORY, "Engram row_cache_bytes exceeds limit");
    }

    const uint64_t stage_bytes = kDirectStageBlocks * kDirectPageBytes;
    const uint64_t cache_total_bytes =
        EngramShardedRowCache::estimate_total_bytes(effective_cache_bytes, hdr.row_byte_stride);
    const uint64_t needed_host_bytes = cache_total_bytes + stage_bytes;
    const uint64_t avail = query_host_mem_available_bytes();
    if (avail > 0 && opts.min_host_headroom_bytes > 0) {
      auto hr = validate_mem_headroom(avail, needed_host_bytes, opts.min_host_headroom_bytes);
      if (!hr.ok()) {
        ::close(fd);
        return hr;
      }
    }

    if (!impl_->io_stage.allocate(static_cast<size_t>(stage_bytes)) ||
        !impl_->row_cache.init(effective_cache_bytes, hdr.row_byte_stride, impl_->page_size)) {
      impl_->io_stage.reset();
      impl_->row_cache.reset();
      ::close(fd);
      return Result<void>::Err(ErrorCode::OUT_OF_MEMORY,
                               "Failed to allocate Engram direct_io row cache / staging");
    }
    impl_->effective_row_cache_bytes = effective_cache_bytes;
    impl_->uring_reqs.reserve(kDirectStageBlocks);
    if (impl_->uring_reader.init(64u)) {
      (void)impl_->uring_reader.register_buffer(impl_->io_stage.ptr,
                                                static_cast<size_t>(stage_bytes));
    }

    // Pre-reserve all batch vectors up front so steady-state decode/prefill performs 0 heap allocs.
    impl_->coord_row_ids.reserve(kPreallocBatchItems);
    impl_->hit_flags.resize(kPreallocBatchItems, 0u);
    impl_->miss_items.reserve(kPreallocBatchItems);
    impl_->miss_groups.reserve(kDirectStageBlocks * 4u);
    impl_->wave_blocks.reserve(kDirectStageBlocks);
    impl_->io_spans.reserve(kDirectStageBlocks);
    impl_->warm_pending_rows.reserve(kPreallocBatchItems);
    impl_->coord_warm_rows.reserve(kPreallocBatchItems);

    int dfd = -1;
    bool o_direct_ok = false;
#if defined(__linux__) && defined(O_DIRECT)
    dfd = ::open(opts.engram_path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
    if (dfd >= 0) {
      // Probe one 4 KiB aligned pread: tmpfs may succeed at open(O_DIRECT) but fail pread(EINVAL).
      const ssize_t probe = ::pread(dfd, impl_->io_stage.ptr, kDirectPageBytes, 0);
      if (probe > 0) {
        o_direct_ok = true;
      } else {
        ::close(dfd);
        dfd = -1;
      }
    }
#endif
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
    if (!o_direct_ok) {
      (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    }
#endif

    impl_->fd = fd;
    impl_->direct_fd = dfd;
    impl_->using_o_direct_fd = o_direct_ok;
    impl_->direct_io = true;
    impl_->table_data = nullptr;  // ZERO file-backed mmap!
  } else {
    void* mapped = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped == MAP_FAILED) {
      ::close(fd);
      return Result<void>::Err(ErrorCode::IO_ERROR, "mmap failed on .arcjet-engram");
    }
    ::madvise(mapped, file_size, MADV_RANDOM);
#if defined(__linux__) && defined(POSIX_FADV_RANDOM)
    (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
#endif

    // Bounded async page-cache warmup at load time respecting ADR-0003 headroom.
    const uint64_t advise_cap = query_engram_advise_cap_bytes();
    const uint64_t avail_bytes = query_host_mem_available_bytes();
    const uint64_t advise_budget = compute_engram_startup_advise_bytes(
        static_cast<uint64_t>(file_size), avail_bytes, opts.min_host_headroom_bytes, advise_cap);

    auto advise_range = [&](uint64_t off, uint64_t len) noexcept {
      if (len == 0 || off >= static_cast<uint64_t>(file_size)) return;
      const uint64_t ps_u64 = static_cast<uint64_t>(impl_->page_size);
      const uint64_t clamped_len = std::min<uint64_t>(len, static_cast<uint64_t>(file_size) - off);
      const uint64_t aligned_off = (off / ps_u64) * ps_u64;
      const uint64_t end = off + clamped_len;
      const uint64_t aligned_end =
          std::min<uint64_t>(static_cast<uint64_t>(file_size),
                             ((end + ps_u64 - 1ULL) / ps_u64) * ps_u64);
      if (aligned_end <= aligned_off) return;
      const uint64_t aligned_len = aligned_end - aligned_off;
#if defined(__linux__) && defined(POSIX_FADV_WILLNEED)
      (void)::posix_fadvise(fd, static_cast<off_t>(aligned_off), static_cast<off_t>(aligned_len),
                            POSIX_FADV_WILLNEED);
#endif
      (void)::madvise(static_cast<uint8_t*>(mapped) + aligned_off,
                      static_cast<size_t>(aligned_len), MADV_WILLNEED);
    };

    if (advise_budget > 0) {
      if (advise_budget >= static_cast<uint64_t>(file_size)) {
        advise_range(0, static_cast<uint64_t>(file_size));
      } else {
        const uint64_t hdr_bytes = std::min<uint64_t>(hdr.data_offset, advise_budget);
        if (hdr_bytes > 0) advise_range(0, hdr_bytes);
        const uint64_t rem = advise_budget - hdr_bytes;
        const uint64_t per_head = rem / static_cast<uint64_t>(n_heads);
        if (per_head > 0) {
          for (uint32_t h = 0; h < n_heads; ++h) {
            if (hdr.ple_head_offsets[h] >= hdr.num_rows) continue;
            const uint64_t max_rows_here = hdr.num_rows - hdr.ple_head_offsets[h];
            const uint64_t head_rows =
                std::min<uint64_t>(hdr.ple_head_vocab_sizes[h], max_rows_here);
            if (head_rows == 0) continue;
            const uint64_t head_off =
                hdr.data_offset +
                hdr.ple_head_offsets[h] * static_cast<uint64_t>(hdr.row_byte_stride);
            const uint64_t head_span = head_rows * static_cast<uint64_t>(hdr.row_byte_stride);
            advise_range(head_off, std::min<uint64_t>(per_head, head_span));
          }
        }
      }
    }

    impl_->fd = fd;
    impl_->map_ptr = mapped;
    impl_->map_size = file_size;
    impl_->table_data = static_cast<const uint8_t*>(mapped) + hdr.data_offset;
  }

  impl_->start_threads();
  impl_->is_open = true;
  return Result<void>::Ok();
}

void EngramPrefetcher::close() noexcept {
  if (!impl_) return;
  if (impl_->threads_running) {
    (void)wait_ready();
    impl_->stop_threads();
  }
  impl_->uring_reader.close();
  impl_->row_cache.reset();
  impl_->effective_row_cache_bytes = 0;
  impl_->io_stage.reset();
  if (impl_->ram_buf) {
    ::munmap(impl_->ram_buf, impl_->ram_buf_size);
    impl_->ram_buf = nullptr;
    impl_->ram_buf_size = 0;
  }
  if (impl_->map_ptr) {
    ::munmap(impl_->map_ptr, impl_->map_size);
    impl_->map_ptr = nullptr;
    impl_->map_size = 0;
  }
  if (impl_->direct_fd >= 0) {
    ::close(impl_->direct_fd);
    impl_->direct_fd = -1;
  }
  if (impl_->fd >= 0) {
    ::close(impl_->fd);
    impl_->fd = -1;
  }
  impl_->table_data = nullptr;
  impl_->is_open = false;
  impl_->pinned_ram = false;
  impl_->direct_io = false;
  impl_->using_o_direct_fd = false;
}

Result<void> EngramPrefetcher::prefetch_async(const uint32_t* token_history,
                                              size_t pos0,
                                              size_t T,
                                              float* dst_host_f32) {
  if (!impl_->is_open || (!impl_->direct_io && !impl_->table_data)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "EngramPrefetcher not open");
  }
  if (T > 0 && (!token_history || !dst_host_f32)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "Null buffer in Engram prefetch");
  }
  const uint32_t n_heads = total_heads();
  if (pos0 + T < pos0 || (n_heads > 0u && T > std::numeric_limits<size_t>::max() / n_heads)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "Engram prefetch batch size overflow");
  }

  const size_t h = impl_->head.load(std::memory_order_relaxed);
  while (h - impl_->tail.load(std::memory_order_acquire) >= Impl::kRingCap) {
    cpu_pause();
  }

  const uint64_t seq = ++impl_->submitted_seq;
  impl_->ring[h & Impl::kRingMask] = Impl::PrefetchJob{seq, token_history, pos0, T, dst_host_f32};
  impl_->head.store(h + 1, std::memory_order_release);
  std::atomic_thread_fence(std::memory_order_seq_cst);

  if (impl_->coord_sleeping.load(std::memory_order_acquire)) {
    impl_->wake_seq.fetch_add(1, std::memory_order_release);
    impl_->wake_seq.notify_one();
  }
  return Result<void>::Ok();
}

Result<void> EngramPrefetcher::warm_ahead_async(const uint32_t* token_history,
                                                size_t pos0,
                                                size_t T) {
  if (!impl_->is_open || (!impl_->direct_io && !impl_->table_data)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "EngramPrefetcher not open");
  }
  if (T > 0 && !token_history) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "Null token_history in warm_ahead_async");
  }
  if (T == 0 || impl_->pinned_ram) {
    return Result<void>::Ok();
  }

  const uint32_t n_heads = total_heads();
  if (pos0 + T < pos0 || n_heads == 0u || T > std::numeric_limits<size_t>::max() / n_heads) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "Engram warm_ahead batch size overflow");
  }
  const size_t total_items = T * static_cast<size_t>(n_heads);

  {
    std::lock_guard<std::mutex> lk(impl_->warm_mu);
    // Hash directly into pre-reserved warm_pending_rows (swapped with coord_warm_rows) for
    // zero steady-state heap allocations when T <= 4096.
    impl_->warm_pending_rows.resize(total_items);
    auto hr = hash_tokens_to_rows(impl_->header, token_history, pos0, T,
                                  impl_->warm_pending_rows.data());
    if (!hr.ok()) {
      impl_->warm_pending_rows.clear();
      return hr;
    }
    ++impl_->warm_req_seq;
    impl_->warm_pending.store(true, std::memory_order_release);
  }
  std::atomic_thread_fence(std::memory_order_seq_cst);
  if (impl_->coord_sleeping.load(std::memory_order_acquire)) {
    impl_->wake_seq.fetch_add(1, std::memory_order_release);
    impl_->wake_seq.notify_one();
  }
  return Result<void>::Ok();
}

Result<void> EngramPrefetcher::wait_warm_ahead() {
  if (!impl_->is_open) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "EngramPrefetcher not open");
  }
  std::unique_lock<std::mutex> lk(impl_->warm_mu);
  const uint64_t target = impl_->warm_req_seq;
  impl_->warm_done_cv.wait(lk, [&] {
    return impl_->warm_done_seq >= target || impl_->stop_flag.load(std::memory_order_acquire);
  });
  return Result<void>::Ok();
}

Result<void> EngramPrefetcher::wait_ready() {
  if (!impl_->is_open) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "EngramPrefetcher not open");
  }
  const uint64_t target = impl_->submitted_seq;
  if (target == 0) return Result<void>::Ok();

  while (impl_->completed_seq.load(std::memory_order_acquire) < target) {
    for (int spin = 0; spin < 2048; ++spin) {
      if (impl_->completed_seq.load(std::memory_order_acquire) >= target) break;
      cpu_pause();
    }
    const uint64_t cur = impl_->completed_seq.load(std::memory_order_acquire);
    if (cur >= target) break;
    impl_->waiter_sleeping.store(true, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (impl_->completed_seq.load(std::memory_order_acquire) < target) {
      impl_->completed_seq.wait(cur, std::memory_order_acquire);
    }
    impl_->waiter_sleeping.store(false, std::memory_order_relaxed);
  }

  const uint64_t start = std::max(impl_->checked_seq + 1u,
                                  (target > Impl::kRingCap) ? (target - Impl::kRingCap + 1u) : 1u);
  impl_->checked_seq = target;
  for (uint64_t s = start; s <= target; ++s) {
    const auto& st = impl_->slot_status[s & Impl::kRingMask];
    if (st.code != ErrorCode::OK) {
      return Result<void>::Err(st.code, st.msg);
    }
  }
  return Result<void>::Ok();
}

Result<void> EngramPrefetcher::gather_sync(const uint32_t* token_history,
                                           size_t pos0,
                                           size_t T,
                                           float* dst_host_f32) {
  auto r = prefetch_async(token_history, pos0, T, dst_host_f32);
  if (!r.ok()) return r;
  return wait_ready();
}

}  // namespace arcjet::runtime
