#include "xe_two_level_head.h"
#include "xe_launch_util.h"
#include "ze_arena.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#elif defined(__APPLE__)
#include <pthread.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>
#include <immintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

namespace arcjet::xe::gemv {

namespace {

#ifdef ARCJET_ENABLE_GPU
constexpr const char* kTwoLevelModuleName = "xe_screened_lm_head";
#endif

constexpr uint32_t kRowBlock = 64u;
constexpr uint32_t kTileK = 128u;

inline bool iequals_ascii(const char* a, const char* b) noexcept {
  while (*a != '\0' && *b != '\0') {
    if (std::tolower(static_cast<unsigned char>(*a)) !=
        std::tolower(static_cast<unsigned char>(*b))) {
      return false;
    }
    ++a;
    ++b;
  }
  return *a == '\0' && *b == '\0';
}

inline uint32_t pad_rows_64(uint32_t r) noexcept { return (r + kRowBlock - 1u) & ~(kRowBlock - 1u); }
inline uint32_t pad_k_128(uint32_t k) noexcept { return (k + kTileK - 1u) & ~(kTileK - 1u); }

inline bool checked_mul(uint64_t a, uint64_t b, uint64_t& out) noexcept {
  if (a != 0ULL && b > std::numeric_limits<uint64_t>::max() / a) return false;
  out = a * b;
  return true;
}

inline bool checked_add(uint64_t a, uint64_t b, uint64_t& out) noexcept {
  if (b > std::numeric_limits<uint64_t>::max() - a) return false;
  out = a + b;
  return true;
}

inline bool checked_align(uint64_t& cur, uint64_t bytes, uint64_t align) noexcept {
  constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
  if (bytes > kMax - (align - 1ULL)) return false;
  const uint64_t aligned = (bytes + (align - 1ULL)) & ~(align - 1ULL);
  if (aligned > kMax - cur) return false;
  cur += aligned;
  return true;
}

inline bool validate_gs(uint16_t group_size, uint32_t& gs_out, uint32_t& gs_shift_out) noexcept {
  const uint32_t gs = (group_size == 0u) ? 32u : static_cast<uint32_t>(group_size);
  if (gs == 32u) {
    gs_out = 32u;
    gs_shift_out = 0u;
    return true;
  }
  if (gs == 128u) {
    gs_out = 128u;
    gs_shift_out = 2u;
    return true;
  }
  return false;
}

inline bool effective_src_gs(const QuantMatrixView& w,
                             uint32_t& gs_out,
                             uint32_t& gs_shift_out) noexcept {
  if (w.dtype == ArcjetDType::Q8_0_XE) {
    gs_out = 32u;
    gs_shift_out = 0u;
    return true;
  }
  if (w.dtype != ArcjetDType::W8_XE && w.dtype != ArcjetDType::W4_XE) return false;
  return validate_gs(w.group_size, gs_out, gs_shift_out);
}

inline float fp16_bits_to_f32(uint16_t h) noexcept {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp_bits = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  uint32_t bits = 0u;
  if (exp_bits == 0u) {
    if (mant == 0u) {
      bits = sign;
    } else {
      uint32_t m = mant;
      uint32_t e = 127u - 15u + 1u;
      while ((m & 0x0400u) == 0u) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      bits = sign | (e << 23) | (m << 13);
    }
  } else if (exp_bits == 31u) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp_bits + (127u - 15u)) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

inline uint16_t f32_to_fp16_bits(float f) noexcept {
  uint32_t x = 0u;
  std::memcpy(&x, &f, sizeof(x));
  const uint32_t sign = (x >> 16) & 0x8000u;
  const uint32_t exp_raw = (x >> 23) & 0xFFu;
  const uint32_t mant = x & 0x007FFFFFu;
  if (exp_raw == 255u) {
    return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
  }
  const int32_t exp = static_cast<int32_t>(exp_raw) - 127 + 15;
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    const uint32_t full_m = mant | 0x00800000u;
    const uint32_t shift = static_cast<uint32_t>(14 - exp);
    const uint32_t round_bit = 1u << (shift - 1u);
    const uint32_t sub = (full_m + round_bit) >> shift;
    return static_cast<uint16_t>(sign | (sub & 0x03FFu));
  }
  const uint32_t rounded = mant + 0x00000FFFu + ((mant >> 13) & 1u);
  if (rounded & 0x00800000u) {
    const int32_t e2 = exp + 1;
    if (e2 >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e2) << 10));
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) |
                               ((rounded >> 13) & 0x03FFu));
}

inline void cpu_spin_pause() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
  _mm_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
  __asm__ volatile("yield" ::: "memory");
#endif
}

// Advise Linux Transparent HugePages (2 MiB THP) on multi-MiB backing buffers without adding a
// single byte to host memory usage. Aligns inward to OS page boundaries so non-page-aligned
// glibc malloc chunk headers never cause madvise(EINVAL).
inline void advise_hugepage_range(const void* ptr, size_t bytes) noexcept {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
  if (ptr == nullptr || bytes < (2u << 20)) return;
  const long ps = ::sysconf(_SC_PAGESIZE);
  const uintptr_t page_sz = (ps > 0) ? static_cast<uintptr_t>(ps) : 4096u;
  const uintptr_t raw_beg = reinterpret_cast<uintptr_t>(ptr);
  if (bytes > std::numeric_limits<uintptr_t>::max() - raw_beg) return;
  const uintptr_t raw_end = raw_beg + bytes;
  const uintptr_t aligned_beg = (raw_beg + page_sz - 1u) & ~(page_sz - 1u);
  const uintptr_t aligned_end = raw_end & ~(page_sz - 1u);
  if (aligned_end > aligned_beg && (aligned_end - aligned_beg) >= (2u << 20)) {
    (void)::madvise(reinterpret_cast<void*>(aligned_beg),
                    static_cast<size_t>(aligned_end - aligned_beg), MADV_HUGEPAGE);
  }
#else
  (void)ptr;
  (void)bytes;
#endif
}

template <typename T>
inline void assign_hugepage_vec(std::vector<T>& vec, size_t count, T init_val) {
  vec.clear();
  if (count == 0u) return;
  vec.reserve(count);
  advise_hugepage_range(vec.data(), vec.capacity() * sizeof(T));
  vec.assign(count, init_val);
}

// ----------------------------------------------------------------------------
// Runtime x86_64 AVX2 / FMA / F16C / AVX-VNNI capability probe
// ----------------------------------------------------------------------------
#if defined(__x86_64__) || defined(_M_X64)
#if defined(__AVXVNNI__) || (defined(__clang__) && __clang_major__ >= 12) || \
    (defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 11)
#define ARCJET_TWO_LEVEL_HAS_AVXVNNI_TARGET 1
#endif

struct X86Caps {
  bool avx2_fma_f16c = false;
  bool avx_vnni = false;
};

X86Caps probe_x86_caps() noexcept {
  X86Caps c{};
  unsigned a = 0u, b = 0u, cc = 0u, d = 0u;
  if (!__get_cpuid(1, &a, &b, &cc, &d)) return c;
  const bool osxsave = (cc & (1u << 27)) != 0u;
  const bool avx = (cc & (1u << 28)) != 0u;
  const bool fma = (cc & (1u << 12)) != 0u;
  const bool f16c = (cc & (1u << 29)) != 0u;
  if (!osxsave || !avx || !fma || !f16c) return c;
  unsigned xlo = 0u, xhi = 0u;
  __asm__ volatile("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0));
  const bool ymm_ok = (xlo & 6u) == 6u;
  if (!ymm_ok || __get_cpuid_max(0, nullptr) < 7) return c;
  __cpuid_count(7, 0, a, b, cc, d);
  c.avx2_fma_f16c = (b & (1u << 5)) != 0u;
#if defined(ARCJET_TWO_LEVEL_HAS_AVXVNNI_TARGET)
  if (c.avx2_fma_f16c && a >= 1u) {
    unsigned a1 = 0u, b1 = 0u, c1 = 0u, d1 = 0u;
    __cpuid_count(7, 1, a1, b1, c1, d1);
    c.avx_vnni = (a1 & (1u << 4)) != 0u;
  }
#endif
  return c;
}

const X86Caps& cached_x86_caps() noexcept {
  static const X86Caps kCaps = probe_x86_caps();
  return kCaps;
}

bool host_has_avx2_fma_f16c() noexcept { return cached_x86_caps().avx2_fma_f16c; }
bool host_has_avx_vnni() noexcept { return cached_x86_caps().avx_vnni; }
#else
bool host_has_avx2_fma_f16c() noexcept { return false; }
bool host_has_avx_vnni() noexcept { return false; }
#endif

// ----------------------------------------------------------------------------
// Linux sysfs CPU list parsing & ring-core pinning (strictly excluding LPE)
// ----------------------------------------------------------------------------
#if defined(__linux__)
std::vector<int> parse_cpu_list_file(const char* path) {
  std::vector<int> cpus;
  std::ifstream f(path);
  std::string line;
  if (!f.is_open() || !std::getline(f, line)) return cpus;
  std::stringstream ss(line);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    if (tok.empty()) continue;
    const auto dash = tok.find('-');
    try {
      if (dash == std::string::npos) {
        cpus.push_back(std::stoi(tok));
      } else {
        const int a = std::stoi(tok.substr(0, dash));
        const int b = std::stoi(tok.substr(dash + 1));
        for (int c = a; c <= b; ++c) cpus.push_back(c);
      }
    } catch (...) {
      // Ignore malformed tokens gracefully.
    }
  }
  return cpus;
}

std::vector<int> read_l3_shared_cpus(int cpu_id) {
  for (int idx = 0; idx < 8; ++idx) {
    const std::string lvl_path =
        "/sys/devices/system/cpu/cpu" + std::to_string(cpu_id) + "/cache/index" +
        std::to_string(idx) + "/level";
    std::ifstream lf(lvl_path);
    int level = 0;
    if (lf.is_open() && (lf >> level) && level == 3) {
      const std::string shared_path =
          "/sys/devices/system/cpu/cpu" + std::to_string(cpu_id) + "/cache/index" +
          std::to_string(idx) + "/shared_cpu_list";
      return parse_cpu_list_file(shared_path.c_str());
    }
  }
  return {};
}

void pin_current_thread_to_cpu(int cpu_id) noexcept {
  if (cpu_id < 0) return;
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu_id, &set);
  (void)::pthread_setaffinity_np(::pthread_self(), sizeof(set), &set);
}
#elif defined(__APPLE__)
void pin_current_thread_to_cpu(int) noexcept {
  (void)::pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
}
#else
void pin_current_thread_to_cpu(int) noexcept {}
#endif

// ----------------------------------------------------------------------------
// Lock-free spin-wait RingCorePool (zero steady-state allocations!)
// Spawns & pins ALL `num_workers_` dedicated workers strictly onto ring cores
// `cpus_[0 .. num_workers_-1]` (ADR-0007: caller thread affinity is NEVER
// mutated and hot work NEVER runs on an unpinned off-L3 cpu14-15 LPE core).
// ----------------------------------------------------------------------------
class RingCorePool {
 public:
  using TaskFn = void (*)(void* ctx, uint32_t task_idx, uint32_t worker_idx);

  class ScopedSession {
   public:
    explicit ScopedSession(const RingCorePool& pool) noexcept
        : pool_(const_cast<RingCorePool&>(pool)) {
      pool_.begin_session();
    }
    ~ScopedSession() noexcept { pool_.end_session(); }
    ScopedSession(const ScopedSession&) = delete;
    ScopedSession& operator=(const ScopedSession&) = delete;

   private:
    RingCorePool& pool_;
  };

  RingCorePool() = default;
  ~RingCorePool() { shutdown(); }

  RingCorePool(const RingCorePool&) = delete;
  RingCorePool& operator=(const RingCorePool&) = delete;

  void begin_session() noexcept { stay_awake_.store(true, std::memory_order_relaxed); }
  void end_session() noexcept { stay_awake_.store(false, std::memory_order_relaxed); }

  void init(const std::vector<int>& cpus) {
    shutdown();
    cpus_ = cpus;
    if (cpus_.empty()) cpus_.push_back(0);
    num_workers_ = static_cast<uint32_t>(cpus_.size());
    stop_.store(false, std::memory_order_release);
    stay_awake_.store(false, std::memory_order_relaxed);
    epoch_.store(0u, std::memory_order_release);
    for (uint32_t s = 0u; s < kNumSlots; ++s) {
      slots_[s].fn.store(nullptr, std::memory_order_relaxed);
      slots_[s].ctx.store(nullptr, std::memory_order_relaxed);
      slots_[s].total_tasks.store(0u, std::memory_order_relaxed);
      slots_[s].active_workers.store(0u, std::memory_order_relaxed);
      slots_[s].tagged_next.store(0ULL, std::memory_order_relaxed);
      slots_[s].done_tasks.store(0u, std::memory_order_relaxed);
    }

    workers_.reserve(num_workers_);
    for (uint32_t w = 0u; w < num_workers_; ++w) {
      const int cpu_id = cpus_[w];
      workers_.emplace_back([this, w, cpu_id]() { worker_loop(w, cpu_id); });
    }
  }

  void shutdown() noexcept {
    if (!workers_.empty()) {
#if defined(__linux__)
      stop_.store(true, std::memory_order_release);
      stay_awake_.store(false, std::memory_order_relaxed);
      epoch_.fetch_add(1u, std::memory_order_seq_cst);
      (void)::syscall(SYS_futex, reinterpret_cast<uint32_t*>(&epoch_), FUTEX_WAKE_PRIVATE,
                      std::numeric_limits<int>::max(), nullptr, nullptr, 0);
#else
      {
        std::lock_guard<std::mutex> lk(mu_);
        stop_.store(true, std::memory_order_release);
        stay_awake_.store(false, std::memory_order_relaxed);
        epoch_.fetch_add(1u, std::memory_order_seq_cst);
      }
      cv_.notify_all();
#endif
      for (auto& t : workers_) {
        if (t.joinable()) t.join();
      }
      workers_.clear();
    }
    num_workers_ = 0u;
  }

  uint32_t size() const noexcept { return (num_workers_ > 0u) ? num_workers_ : 1u; }
  const std::vector<int>& pinned_cpus() const noexcept { return cpus_; }

  void run(uint32_t num_tasks, TaskFn fn, void* ctx) noexcept {
    if (num_tasks == 0u || fn == nullptr) return;
    if (workers_.empty()) {
      for (uint32_t t = 0u; t < num_tasks; ++t) fn(ctx, t, 0u);
      return;
    }

    const uint32_t prev_epoch = epoch_.load(std::memory_order_relaxed);
    const uint32_t pub_epoch = (prev_epoch + 1u == 0u) ? 1u : (prev_epoch + 1u);
    EpochSlot& slot = slots_[pub_epoch & kSlotMask];

#if defined(__linux__)
    // On hybrid Arrow Lake (6P cpu0..5 + 8E cpu6..13), keep low-task stages (M <= 6) on the 6
    // leading P-cores while still keeping spare P-cores eligible to rescue any IRQ-interrupted core.
    const uint32_t active_w =
        std::min<uint32_t>(num_workers_, std::max<uint32_t>(num_tasks, 6u));
#else
    const uint32_t active_w = num_workers_;
#endif

    slot.fn.store(fn, std::memory_order_relaxed);
    slot.ctx.store(ctx, std::memory_order_relaxed);
    slot.total_tasks.store(num_tasks, std::memory_order_relaxed);
    slot.active_workers.store(active_w, std::memory_order_relaxed);
    slot.done_tasks.store(0u, std::memory_order_relaxed);
    slot.tagged_next.store(static_cast<uint64_t>(pub_epoch) << 32, std::memory_order_release);

    // seq_cst StoreLoad pair with worker_loop's sleeping_workers_.fetch_add(1, seq_cst) +
    // epoch_.load(seq_cst) guarantees zero lost wakeups on both x86_64 and ARM64.
    epoch_.store(pub_epoch, std::memory_order_seq_cst);
    if (sleeping_workers_.load(std::memory_order_seq_cst) > 0u) {
#if defined(__linux__)
      (void)::syscall(SYS_futex, reinterpret_cast<uint32_t*>(&epoch_), FUTEX_WAKE_PRIVATE,
                      std::numeric_limits<int>::max(), nullptr, nullptr, 0);
#else
      std::lock_guard<std::mutex> lk(mu_);
      cv_.notify_all();
#endif
    }

    // Wait ONLY for the `num_tasks` work items to finish (never stalls waiting for idle E-cores
    // or OS-preempted threads that claimed 0 tasks; yields after bounded spin under heavy host
    // oversubscription such as parallel ctest -j8 so a preempted worker gets CPU immediately).
    uint32_t wait_spins = 0u;
    while (slot.done_tasks.load(std::memory_order_acquire) != num_tasks) {
      if (++wait_spins <= 4096u) {
        cpu_spin_pause();
      } else {
        std::this_thread::yield();
      }
    }
  }

 private:
  static constexpr uint32_t kNumSlots = 256u;
  static constexpr uint32_t kSlotMask = kNumSlots - 1u;

  struct alignas(64) EpochSlot {
    std::atomic<uint64_t> tagged_next{0ULL};
    std::atomic<uint32_t> done_tasks{0u};
    std::atomic<uint32_t> total_tasks{0u};
    std::atomic<uint32_t> active_workers{0u};
    std::atomic<TaskFn> fn{nullptr};
    std::atomic<void*> ctx{nullptr};
  };

  // Inside an active ScopedSession (`stay_awake_ == true`), workers use a bounded spin window
  // (~60 us on x86_64, ~4 us on ARM64) that easily bridges <10 us inter-stage gaps with zero futex
  // syscalls while still yielding/parking under heavy OS oversubscription (zero live-lock!).
  // Outside ScopedSession (`stay_awake_ == false`), workers park within ~3.5 us so CPU threads
  // never burn package TDP or contend with GPU commit_and_rollback / draft dispatches.
#if defined(__x86_64__) || defined(_M_X64)
  static constexpr uint32_t kInSessionSpin = 4096u;
  static constexpr uint32_t kPostSessionSpin = 256u;
#else
  static constexpr uint32_t kInSessionSpin = 16384u;
  static constexpr uint32_t kPostSessionSpin = 1024u;
#endif

  void worker_loop(uint32_t worker_idx, int cpu_id) noexcept {
    static_assert(sizeof(std::atomic<uint32_t>) == sizeof(uint32_t),
                  "std::atomic<uint32_t> must match 32-bit futex word");
    pin_current_thread_to_cpu(cpu_id);
    uint32_t seen_epoch = 0u;
    for (;;) {
      uint32_t cur_epoch = epoch_.load(std::memory_order_acquire);
      if (cur_epoch == seen_epoch) {
        uint32_t spins = 0u;
        for (;;) {
          const uint32_t spin_cap =
              stay_awake_.load(std::memory_order_relaxed) ? kInSessionSpin : kPostSessionSpin;
          if (spins >= spin_cap) break;
          ++spins;
          cpu_spin_pause();
          cur_epoch = epoch_.load(std::memory_order_acquire);
          if (cur_epoch != seen_epoch) break;
        }
        if (cur_epoch == seen_epoch) {
#if defined(__linux__)
          sleeping_workers_.fetch_add(1u, std::memory_order_seq_cst);
          while (!stop_.load(std::memory_order_acquire)) {
            cur_epoch = epoch_.load(std::memory_order_seq_cst);
            if (cur_epoch != seen_epoch) break;
            (void)::syscall(SYS_futex, reinterpret_cast<uint32_t*>(&epoch_), FUTEX_WAIT_PRIVATE,
                            seen_epoch, nullptr, nullptr, 0);
          }
          sleeping_workers_.fetch_sub(1u, std::memory_order_seq_cst);
          cur_epoch = epoch_.load(std::memory_order_acquire);
#else
          sleeping_workers_.fetch_add(1u, std::memory_order_seq_cst);
          {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&]() {
              return stop_.load(std::memory_order_acquire) ||
                     epoch_.load(std::memory_order_seq_cst) != seen_epoch;
            });
          }
          sleeping_workers_.fetch_sub(1u, std::memory_order_seq_cst);
          cur_epoch = epoch_.load(std::memory_order_acquire);
#endif
        }
      }
      if (stop_.load(std::memory_order_acquire)) break;
      seen_epoch = cur_epoch;

      EpochSlot& slot = slots_[cur_epoch & kSlotMask];
      uint64_t st = slot.tagged_next.load(std::memory_order_acquire);
      if ((st >> 32) != cur_epoch) continue;

      const uint32_t active_lim = slot.active_workers.load(std::memory_order_relaxed);
      if (worker_idx >= active_lim) continue;

      const uint32_t total = slot.total_tasks.load(std::memory_order_relaxed);
      TaskFn fn = slot.fn.load(std::memory_order_relaxed);
      void* ctx = slot.ctx.load(std::memory_order_relaxed);
      uint32_t my_done = 0u;
      for (;;) {
        if ((st >> 32) != cur_epoch) break;
        const uint32_t idx = static_cast<uint32_t>(st);
        if (idx >= total) break;
        if (slot.tagged_next.compare_exchange_weak(
                st, st + 1ULL, std::memory_order_acq_rel, std::memory_order_acquire)) {
          fn(ctx, idx, worker_idx);
          ++my_done;
        }
      }
      if (my_done > 0u) {
        slot.done_tasks.fetch_add(my_done, std::memory_order_release);
      }
    }
  }

  std::vector<int> cpus_;
  std::vector<std::thread> workers_;
  uint32_t num_workers_ = 1u;

  alignas(64) std::atomic<uint32_t> epoch_{0u};
  alignas(64) std::atomic<uint32_t> sleeping_workers_{0u};
  alignas(64) std::atomic<bool> stay_awake_{false};
  alignas(64) std::atomic<bool> stop_{false};
  EpochSlot slots_[kNumSlots];

#if !defined(__linux__)
  std::mutex mu_;
  std::condition_variable cv_;
#endif
};

// ----------------------------------------------------------------------------
// Source matrix exact row dequantization & Stage-3 exact row dot (W8_XE / W4_XE)
// ----------------------------------------------------------------------------
void dequant_w8_xe_row(const uint8_t* w8_data,
                       uint32_t row,
                       uint32_t V,
                       uint32_t H,
                       uint32_t gs_shift,
                       float* out_row) noexcept {
  const uint32_t gs = 32u << gs_shift;
  const uint32_t nb_cnt = (V + 7u) >> 3;
  const uint32_t nb = row >> 3;
  const uint32_t lane = row & 7u;
  const uint32_t k_pad = (H + gs - 1u) & ~(gs - 1u);
  const uint32_t kb32 = k_pad >> 5;
  const uint32_t num_kg = kb32 >> gs_shift;

  const auto* p1_nb =
      reinterpret_cast<const uint32_t*>(w8_data) + static_cast<size_t>(nb) * kb32 * 64u;
  const auto* p2_nb =
      reinterpret_cast<const uint16_t*>(w8_data + static_cast<size_t>(nb_cnt) * kb32 * 256u) +
      static_cast<size_t>(nb) * num_kg * 8u + lane;

  for (uint32_t kb = 0u; kb < kb32; ++kb) {
    const float sc = fp16_bits_to_f32(p2_nb[(kb >> gs_shift) * 8u]);
    for (uint32_t u = 0u; u < 8u; ++u) {
      const uint32_t w = p1_nb[kb * 64u + u * 8u + lane];
      const uint32_t k0 = kb * 32u + u * 4u;
      for (uint32_t b = 0u; b < 4u; ++b) {
        if (k0 + b < H) {
          out_row[k0 + b] = sc * static_cast<float>(static_cast<int8_t>((w >> (b * 8u)) & 0xFFu));
        }
      }
    }
  }
}

void dequant_w4_xe_row(const uint8_t* w4_data,
                       uint32_t row,
                       uint32_t V,
                       uint32_t H,
                       uint32_t gs_shift,
                       bool has_zp,
                       float* out_row) noexcept {
  const uint32_t gs = 32u << gs_shift;
  const uint32_t nb_cnt = (V + 7u) >> 3;
  const uint32_t nb = row >> 3;
  const uint32_t lane = row & 7u;
  const uint32_t k_pad = (H + gs - 1u) & ~(gs - 1u);
  const uint32_t kb32 = k_pad >> 5;
  const uint32_t num_kg = kb32 >> gs_shift;
  const size_t p1_bytes = static_cast<size_t>(nb_cnt) * kb32 * 128u;
  const size_t p2_bytes = static_cast<size_t>(nb_cnt) * num_kg * 16u;

  const auto* p1_nb =
      reinterpret_cast<const uint32_t*>(w4_data) + static_cast<size_t>(nb) * kb32 * 32u;
  const auto* p2_nb =
      reinterpret_cast<const uint16_t*>(w4_data + p1_bytes) + static_cast<size_t>(nb) * num_kg * 8u +
      lane;
  const auto* p3_nb = reinterpret_cast<const uint16_t*>(w4_data + p1_bytes + p2_bytes) +
                      static_cast<size_t>(nb) * num_kg * 8u + lane;

  for (uint32_t kb = 0u; kb < kb32; ++kb) {
    const uint32_t kg = kb >> gs_shift;
    const float sc = fp16_bits_to_f32(p2_nb[kg * 8u]);
    const float zp = has_zp ? fp16_bits_to_f32(p3_nb[kg * 8u]) : 0.0f;
    for (uint32_t u = 0u; u < 4u; ++u) {
      const uint32_t w = p1_nb[kb * 32u + u * 8u + lane];
      const uint32_t k0 = kb * 32u + u * 8u;
      for (uint32_t nib = 0u; nib < 8u; ++nib) {
        if (k0 + nib < H) {
          const float q = static_cast<float>((w >> (nib * 4u)) & 0xFu);
          out_row[k0 + nib] = has_zp ? (sc * q - zp) : (sc * (q - 8.0f));
        }
      }
    }
  }
}

// Shared-row multi-token exact Stage-3 W8_XE dot (reads W8_XE row ONCE across all `c` tokens!).
// Explicit `std::fma` in the 4-term group sum guarantees 0.0f bit-exact parity with AVX2 FMA
// across baseline x86_64, `-march=x86-64-v3`, and ARM64.
void exact_w8_xe_row_dots_scalar(const uint8_t* w8_data,
                                 const float* const* x_ptrs,
                                 uint32_t c,
                                 uint32_t row,
                                 uint32_t V,
                                 uint32_t H,
                                 uint32_t gs_shift,
                                 float* out_dots) noexcept {
  const uint32_t gs = 32u << gs_shift;
  const uint32_t nb_cnt = (V + 7u) >> 3;
  const uint32_t nb = row >> 3;
  const uint32_t lane = row & 7u;
  const uint32_t k_pad = (H + gs - 1u) & ~(gs - 1u);
  const uint32_t kb32 = k_pad >> 5;
  const uint32_t num_kg = kb32 >> gs_shift;

  const auto* p1_nb =
      reinterpret_cast<const uint32_t*>(w8_data) + static_cast<size_t>(nb) * kb32 * 64u;
  const auto* p2_nb =
      reinterpret_cast<const uint16_t*>(w8_data + static_cast<size_t>(nb_cnt) * kb32 * 256u) +
      static_cast<size_t>(nb) * num_kg * 8u + lane;

  float acc[kTwoLevelMaxM] = {};
  const uint32_t full_kb32 = H >> 5;
  for (uint32_t kb = 0u; kb < full_kb32; ++kb) {
    const float sc = fp16_bits_to_f32(p2_nb[(kb >> gs_shift) * 8u]);
    float s[kTwoLevelMaxM] = {};
    const uint32_t* p1_kb = p1_nb + static_cast<size_t>(kb) * 64u + lane;
    for (uint32_t u = 0u; u < 8u; ++u) {
      const uint32_t w = p1_kb[u * 8u];
      const float w0 = static_cast<float>(static_cast<int8_t>(w & 0xFFu));
      const float w1 = static_cast<float>(static_cast<int8_t>((w >> 8) & 0xFFu));
      const float w2 = static_cast<float>(static_cast<int8_t>((w >> 16) & 0xFFu));
      const float w3 = static_cast<float>(static_cast<int8_t>((w >> 24) & 0xFFu));
      const uint32_t k0 = kb * 32u + u * 4u;
      for (uint32_t j = 0u; j < c; ++j) {
        const float* x = x_ptrs[j] + k0;
        const float d = std::fma(w3, x[3], std::fma(w2, x[2], std::fma(w1, x[1], w0 * x[0])));
        s[j] += d;
      }
    }
    for (uint32_t j = 0u; j < c; ++j) {
      acc[j] = std::fma(sc, s[j], acc[j]);
    }
  }
  if ((H & 31u) != 0u) {
    const uint32_t kb = full_kb32;
    const float sc = fp16_bits_to_f32(p2_nb[(kb >> gs_shift) * 8u]);
    float s[kTwoLevelMaxM] = {};
    const uint32_t* p1_kb = p1_nb + static_cast<size_t>(kb) * 64u + lane;
    for (uint32_t u = 0u; u < 8u; ++u) {
      const uint32_t w = p1_kb[u * 8u];
      const uint32_t k0 = kb * 32u + u * 4u;
      for (uint32_t b = 0u; b < 4u; ++b) {
        if (k0 + b < H) {
          const float wb = static_cast<float>(static_cast<int8_t>((w >> (b * 8u)) & 0xFFu));
          for (uint32_t j = 0u; j < c; ++j) {
            s[j] = std::fma(wb, x_ptrs[j][k0 + b], s[j]);
          }
        }
      }
    }
    for (uint32_t j = 0u; j < c; ++j) {
      acc[j] = std::fma(sc, s[j], acc[j]);
    }
  }
  for (uint32_t j = 0u; j < c; ++j) out_dots[j] = acc[j];
}

// Shared-row multi-token exact Stage-3 W4_XE dot (reads W4_XE row ONCE across all `c` tokens!).
void exact_w4_xe_row_dots_scalar(const uint8_t* w4_data,
                                 const float* const* x_ptrs,
                                 uint32_t c,
                                 uint32_t row,
                                 uint32_t V,
                                 uint32_t H,
                                 uint32_t gs_shift,
                                 bool has_zp,
                                 float* out_dots) noexcept {
  const uint32_t gs = 32u << gs_shift;
  const uint32_t nb_cnt = (V + 7u) >> 3;
  const uint32_t nb = row >> 3;
  const uint32_t lane = row & 7u;
  const uint32_t k_pad = (H + gs - 1u) & ~(gs - 1u);
  const uint32_t kb32 = k_pad >> 5;
  const uint32_t num_kg = kb32 >> gs_shift;
  const size_t p1_bytes = static_cast<size_t>(nb_cnt) * kb32 * 128u;
  const size_t p2_bytes = static_cast<size_t>(nb_cnt) * num_kg * 16u;

  const auto* p1_nb =
      reinterpret_cast<const uint32_t*>(w4_data) + static_cast<size_t>(nb) * kb32 * 32u;
  const auto* p2_nb =
      reinterpret_cast<const uint16_t*>(w4_data + p1_bytes) + static_cast<size_t>(nb) * num_kg * 8u +
      lane;
  const auto* p3_nb = reinterpret_cast<const uint16_t*>(w4_data + p1_bytes + p2_bytes) +
                      static_cast<size_t>(nb) * num_kg * 8u + lane;

  float acc[kTwoLevelMaxM] = {};
  for (uint32_t kb = 0u; kb < kb32; ++kb) {
    const uint32_t kg = kb >> gs_shift;
    const float sc = fp16_bits_to_f32(p2_nb[kg * 8u]);
    const float zp = has_zp ? fp16_bits_to_f32(p3_nb[kg * 8u]) : 0.0f;
    float qx[kTwoLevelMaxM] = {};
    float sx[kTwoLevelMaxM] = {};
    const uint32_t* p1_kb = p1_nb + static_cast<size_t>(kb) * 32u + lane;
    for (uint32_t u = 0u; u < 4u; ++u) {
      const uint32_t w = p1_kb[u * 8u];
      const uint32_t k0 = kb * 32u + u * 8u;
      for (uint32_t nib = 0u; nib < 8u; ++nib) {
        const uint32_t k = k0 + nib;
        if (k < H) {
          const float q = static_cast<float>((w >> (nib * 4u)) & 0xFu);
          for (uint32_t j = 0u; j < c; ++j) {
            const float xv = x_ptrs[j][k];
            qx[j] = std::fma(q, xv, qx[j]);
            sx[j] += xv;
          }
        }
      }
    }
    if (has_zp) {
      for (uint32_t j = 0u; j < c; ++j) {
        acc[j] = std::fma(sc, qx[j], std::fma(-zp, sx[j], acc[j]));
      }
    } else {
      for (uint32_t j = 0u; j < c; ++j) {
        acc[j] = std::fma(sc, std::fma(-8.0f, sx[j], qx[j]), acc[j]);
      }
    }
  }
  for (uint32_t j = 0u; j < c; ++j) out_dots[j] = acc[j];
}

// ----------------------------------------------------------------------------
// Portable Scalar T-MAC LUT8 & Stage-1 / Stage-2 Kernels (Exact Reference)
// ----------------------------------------------------------------------------
void build_luts_scalar(const int8_t* q, uint32_t H_pad, int8_t* lut) noexcept {
  const uint32_t groups = H_pad >> 2;
  for (uint32_t g = 0u; g < groups; ++g) {
    const int a0 = q[4u * g + 0u];
    const int a1 = q[4u * g + 1u];
    const int a2 = q[4u * g + 2u];
    const int a3 = q[4u * g + 3u];
    int sub[16];
    sub[0] = 0;
    sub[1] = a0;
    sub[2] = a1;
    sub[3] = a0 + a1;
    sub[4] = a2;
    sub[5] = a2 + a0;
    sub[6] = a2 + a1;
    sub[7] = a2 + sub[3];
    for (uint32_t p = 8u; p < 16u; ++p) sub[p] = sub[p - 8u] + a3;
    const int total = sub[15];
    int8_t* dst = lut + static_cast<size_t>(g) * 32u;
    for (uint32_t p = 0u; p < 16u; ++p) {
      const int t = sub[p] + sub[p] - total;
      const uint16_t u = static_cast<uint16_t>(static_cast<int16_t>(t));
      dst[p] = static_cast<int8_t>(u & 0xFFu);
      dst[16u + p] = static_cast<int8_t>(u >> 8);
    }
  }
}

// Single-pass 64-row scalar T-MAC kernel: reads each 64B weight cacheline ONCE sequentially across
// all M hidden vectors (`p` outer, contiguous `i = 0..nr_rb-1` inner -> 64x better L1 reuse!).
void tmac_rb_scalar(const uint8_t* wb,
                    uint32_t nr_rb,
                    uint32_t H_pad,
                    const int8_t* luts,
                    uint32_t M,
                    int32_t acc[][64]) noexcept {
  const uint32_t pairs = H_pad >> 3;
  const size_t lut_tok = static_cast<size_t>(H_pad >> 2) * 32u;
  std::memset(acc, 0, static_cast<size_t>(M) * 64u * sizeof(int32_t));
  int16_t lut0[4][16];
  int16_t lut1[4][16];
  auto unpack_pair = [](const int8_t* g0, int16_t dst0[16], int16_t dst1[16]) noexcept {
    const int8_t* g1 = g0 + 32u;
    for (uint32_t k = 0u; k < 16u; ++k) {
      const uint16_t u0 = static_cast<uint16_t>(
          static_cast<uint8_t>(g0[k]) |
          (static_cast<uint16_t>(static_cast<uint8_t>(g0[16u + k])) << 8));
      const uint16_t u1 = static_cast<uint16_t>(
          static_cast<uint8_t>(g1[k]) |
          (static_cast<uint16_t>(static_cast<uint8_t>(g1[16u + k])) << 8));
      dst0[k] = static_cast<int16_t>(u0);
      dst1[k] = static_cast<int16_t>(u1);
    }
  };
  for (uint32_t p = 0u; p < pairs; ++p) {
    const uint8_t* wp = wb + static_cast<size_t>(p) * kRowBlock;
    const size_t loff = static_cast<size_t>(2u * p) * 32u;
    uint32_t t = 0u;
    for (; t + 4u <= M; t += 4u) {
      for (uint32_t j = 0u; j < 4u; ++j) {
        unpack_pair(luts + static_cast<size_t>(t + j) * lut_tok + loff, lut0[j], lut1[j]);
      }
      int32_t* at0 = acc[t + 0u];
      int32_t* at1 = acc[t + 1u];
      int32_t* at2 = acc[t + 2u];
      int32_t* at3 = acc[t + 3u];
      for (uint32_t i = 0u; i < nr_rb; ++i) {
        const uint8_t b = wp[i];
        const uint32_t lo = b & 0x0Fu;
        const uint32_t hi = b >> 4;
        at0[i] += static_cast<int32_t>(lut0[0][lo]) + static_cast<int32_t>(lut1[0][hi]);
        at1[i] += static_cast<int32_t>(lut0[1][lo]) + static_cast<int32_t>(lut1[1][hi]);
        at2[i] += static_cast<int32_t>(lut0[2][lo]) + static_cast<int32_t>(lut1[2][hi]);
        at3[i] += static_cast<int32_t>(lut0[3][lo]) + static_cast<int32_t>(lut1[3][hi]);
      }
    }
    for (; t < M; ++t) {
      unpack_pair(luts + static_cast<size_t>(t) * lut_tok + loff, lut0[0], lut1[0]);
      int32_t* at = acc[t];
      for (uint32_t i = 0u; i < nr_rb; ++i) {
        const uint8_t b = wp[i];
        at[i] += static_cast<int32_t>(lut0[0][b & 0x0Fu]) + static_cast<int32_t>(lut1[0][b >> 4]);
      }
    }
  }
}

inline uint32_t hist_bin_from_score(float v, float hi, float inv) noexcept {
  if (std::isnan(v)) return kTwoLevelHistBins - 1u;
  const float bf = (hi - v) * inv;
  if (std::isnan(bf)) return kTwoLevelHistBins - 1u;
  if (bf <= 0.0f) return 0u;
  constexpr float kMaxBinF = static_cast<float>(kTwoLevelHistBins - 1u);
  if (bf >= kMaxBinF) return kTwoLevelHistBins - 1u;
  return static_cast<uint32_t>(bf);
}

void stage1_score_hist_scalar(const int32_t* dt,
                              uint32_t nr,
                              const uint32_t* h1_out,
                              const float* h1_alpha,
                              float xs,
                              const float (*out_lut)[16],
                              float hi,
                              float inv,
                              float* scores_out,
                              uint32_t* lhist,
                              float& mn_io,
                              float& mx_io) noexcept {
  float mn = mn_io;
  float mx = mx_io;
  for (uint32_t i = 0u; i < nr; ++i) {
    const uint32_t ob = h1_out[i];
    const float od =
        ((out_lut[0][ob & 15u] + out_lut[1][(ob >> 4) & 15u]) +
         (out_lut[2][(ob >> 8) & 15u] + out_lut[3][(ob >> 12) & 15u])) +
        ((out_lut[4][(ob >> 16) & 15u] + out_lut[5][(ob >> 20) & 15u]) +
         (out_lut[6][(ob >> 24) & 15u] + out_lut[7][(ob >> 28) & 15u]));
    // Explicit single-rounding IEEE-754 FMA matches `_mm256_fmadd_ps` under all -march levels.
    const float v = std::fma(static_cast<float>(dt[i]), xs, od) * h1_alpha[i];
    scores_out[i] = v;
    if (v < mn) mn = v;
    if (v > mx) mx = v;
    if (lhist != nullptr) {
      lhist[hist_bin_from_score(v, hi, inv)]++;
    }
  }
  mn_io = mn;
  mx_io = mx;
}

float stage2_one_row_scalar(const uint8_t* h2_q,
                            const uint16_t* h2_sm,
                            const int8_t* h2_out_w,
                            const float* h2_out_scale,
                            uint32_t row,
                            uint32_t ng,
                            uint32_t hq,
                            uint32_t top_outl,
                            const int8_t* xq,
                            const float* xg,
                            float xs,
                            const int16_t* xo,
                            float xos) noexcept {
  const uint8_t* p = h2_q + static_cast<size_t>(row) * hq;
  const uint16_t* sm = h2_sm + static_cast<size_t>(row) * (2u * ng);
  float acc = 0.0f;
  for (uint32_t g = 0u; g < ng; ++g) {
    const uint8_t* pg = p + static_cast<size_t>(g) * 32u;
    const int8_t* xx = xq + static_cast<size_t>(g) * 128u;
    int32_t dot_g = 0;
    for (uint32_t jj = 0u; jj < 32u; ++jj) {
      const uint8_t qb = pg[jj];
      dot_g += static_cast<int32_t>(qb & 3u) * static_cast<int32_t>(xx[jj + 0u]);
      dot_g += static_cast<int32_t>((qb >> 2) & 3u) * static_cast<int32_t>(xx[jj + 32u]);
      dot_g += static_cast<int32_t>((qb >> 4) & 3u) * static_cast<int32_t>(xx[jj + 64u]);
      dot_g += static_cast<int32_t>((qb >> 6) & 3u) * static_cast<int32_t>(xx[jj + 96u]);
    }
    const float sc = fp16_bits_to_f32(sm[g]);
    const float mn = fp16_bits_to_f32(sm[ng + g]);
    acc = std::fma(sc, static_cast<float>(dot_g), std::fma(mn, xg[g], acc));
  }
  int32_t outl_dot = 0;
  if (top_outl > 0u) {
    const int8_t* ow = h2_out_w + static_cast<size_t>(row) * top_outl;
    for (uint32_t k = 0u; k < top_outl; ++k) {
      outl_dot += static_cast<int32_t>(ow[k]) * static_cast<int32_t>(xo[k]);
    }
  }
  const float os = (top_outl > 0u) ? h2_out_scale[row] : 0.0f;
  return std::fma(xos * os, static_cast<float>(outl_dot), acc * xs);
}

// Multi-token shared-row Stage-2 scalar kernel: loads h2_q/h2_sm/h2_out_w ONCE for all `c` tokens!
void stage2_multi_row_scalar(const uint8_t* h2_q,
                             const uint16_t* h2_sm,
                             const int8_t* h2_out_w,
                             const float* h2_out_scale,
                             uint32_t row,
                             uint32_t ng,
                             uint32_t hq,
                             uint32_t top_outl,
                             uint32_t H_pad,
                             const int8_t* sx_xq,
                             const float* sx_xg,
                             const float* sx_xs,
                             const int16_t* sx_xo,
                             const float* sx_xos,
                             const uint8_t* toks,
                             uint32_t c,
                             float* out_scores) noexcept {
  const uint8_t* p = h2_q + static_cast<size_t>(row) * hq;
  const uint16_t* sm = h2_sm + static_cast<size_t>(row) * (2u * ng);
  float acc[kTwoLevelMaxM] = {};
  for (uint32_t g = 0u; g < ng; ++g) {
    const uint8_t* pg = p + static_cast<size_t>(g) * 32u;
    const float sc = fp16_bits_to_f32(sm[g]);
    const float mn = fp16_bits_to_f32(sm[ng + g]);
    for (uint32_t j = 0u; j < c; ++j) {
      const uint32_t t = toks[j];
      const int8_t* xx = sx_xq + static_cast<size_t>(t) * H_pad + static_cast<size_t>(g) * 128u;
      int32_t dot_g = 0;
      for (uint32_t jj = 0u; jj < 32u; ++jj) {
        const uint8_t qb = pg[jj];
        dot_g += static_cast<int32_t>(qb & 3u) * static_cast<int32_t>(xx[jj + 0u]);
        dot_g += static_cast<int32_t>((qb >> 2) & 3u) * static_cast<int32_t>(xx[jj + 32u]);
        dot_g += static_cast<int32_t>((qb >> 4) & 3u) * static_cast<int32_t>(xx[jj + 64u]);
        dot_g += static_cast<int32_t>((qb >> 6) & 3u) * static_cast<int32_t>(xx[jj + 96u]);
      }
      const float xg_val = sx_xg[static_cast<size_t>(t) * ng + g];
      acc[j] = std::fma(sc, static_cast<float>(dot_g), std::fma(mn, xg_val, acc[j]));
    }
  }
  const float os = (top_outl > 0u) ? h2_out_scale[row] : 0.0f;
  const int8_t* ow = (top_outl > 0u) ? (h2_out_w + static_cast<size_t>(row) * top_outl) : nullptr;
  for (uint32_t j = 0u; j < c; ++j) {
    const uint32_t t = toks[j];
    int32_t outl_dot = 0;
    if (top_outl > 0u) {
      const int16_t* xo = sx_xo + static_cast<size_t>(t) * 32u;
      for (uint32_t k = 0u; k < top_outl; ++k) {
        outl_dot += static_cast<int32_t>(ow[k]) * static_cast<int32_t>(xo[k]);
      }
    }
    out_scores[j] = std::fma(sx_xos[t] * os, static_cast<float>(outl_dot), acc[j] * sx_xs[t]);
  }
}

#if defined(__aarch64__) || defined(_M_ARM64)
// ----------------------------------------------------------------------------
// ARM64 NEON (`vqtbl1q_s8`) Stage-1 T-MAC LUT8 Kernel (0.0f bit-exact vs scalar!)
// Shares each 16-row weight load + nibble unpack across 4 tokens simultaneously.
// ----------------------------------------------------------------------------
inline void neon_tmac_group(int16x8_t& accL,
                            int16x8_t& accH,
                            const int8_t* g_lut,
                            uint8x16_t idx) noexcept {
  const int8x16_t lo = vqtbl1q_s8(vld1q_s8(g_lut), idx);
  const int8x16_t hi = vqtbl1q_s8(vld1q_s8(g_lut + 16), idx);
  accL = vaddq_s16(accL, vreinterpretq_s16_s8(vzip1q_s8(lo, hi)));
  accH = vaddq_s16(accH, vreinterpretq_s16_s8(vzip2q_s8(lo, hi)));
}

template <bool FirstTile>
inline void neon_widen_store16(int32_t* dst, int16x8_t aL, int16x8_t aH) noexcept {
  const int32x4_t w0 = vmovl_s16(vget_low_s16(aL));
  const int32x4_t w1 = vmovl_high_s16(aL);
  const int32x4_t w2 = vmovl_s16(vget_low_s16(aH));
  const int32x4_t w3 = vmovl_high_s16(aH);
  if constexpr (FirstTile) {
    vst1q_s32(dst + 0, w0);
    vst1q_s32(dst + 4, w1);
    vst1q_s32(dst + 8, w2);
    vst1q_s32(dst + 12, w3);
  } else {
    vst1q_s32(dst + 0, vaddq_s32(vld1q_s32(dst + 0), w0));
    vst1q_s32(dst + 4, vaddq_s32(vld1q_s32(dst + 4), w1));
    vst1q_s32(dst + 8, vaddq_s32(vld1q_s32(dst + 8), w2));
    vst1q_s32(dst + 12, vaddq_s32(vld1q_s32(dst + 12), w3));
  }
}

template <bool FirstTile>
inline void tmac_tile_q16_4tok_neon(const uint8_t* wp_q,
                                    const int8_t* L0,
                                    const int8_t* L1,
                                    const int8_t* L2,
                                    const int8_t* L3,
                                    int32_t* d0,
                                    int32_t* d1,
                                    int32_t* d2,
                                    int32_t* d3) noexcept {
  int16x8_t a0l = vdupq_n_s16(0), a0h = a0l;
  int16x8_t a1l = a0l, a1h = a0l;
  int16x8_t a2l = a0l, a2h = a0l;
  int16x8_t a3l = a0l, a3h = a0l;
  const uint8x16_t m0f = vdupq_n_u8(0x0F);
  for (int p = 0; p < 16; ++p, wp_q += 64, L0 += 64, L1 += 64, L2 += 64, L3 += 64) {
    const uint8x16_t w = vld1q_u8(wp_q);
    const uint8x16_t idx_lo = vandq_u8(w, m0f);
    const uint8x16_t idx_hi = vshrq_n_u8(w, 4);
    neon_tmac_group(a0l, a0h, L0 + 0, idx_lo);
    neon_tmac_group(a1l, a1h, L1 + 0, idx_lo);
    neon_tmac_group(a2l, a2h, L2 + 0, idx_lo);
    neon_tmac_group(a3l, a3h, L3 + 0, idx_lo);
    neon_tmac_group(a0l, a0h, L0 + 32, idx_hi);
    neon_tmac_group(a1l, a1h, L1 + 32, idx_hi);
    neon_tmac_group(a2l, a2h, L2 + 32, idx_hi);
    neon_tmac_group(a3l, a3h, L3 + 32, idx_hi);
  }
  neon_widen_store16<FirstTile>(d0, a0l, a0h);
  neon_widen_store16<FirstTile>(d1, a1l, a1h);
  neon_widen_store16<FirstTile>(d2, a2l, a2h);
  neon_widen_store16<FirstTile>(d3, a3l, a3h);
}

template <bool FirstTile>
inline void tmac_tile_q16_1tok_neon(const uint8_t* wp_q,
                                    const int8_t* L0,
                                    int32_t* d0) noexcept {
  int16x8_t a0l = vdupq_n_s16(0), a0h = a0l;
  const uint8x16_t m0f = vdupq_n_u8(0x0F);
  for (int p = 0; p < 16; ++p, wp_q += 64, L0 += 64) {
    const uint8x16_t w = vld1q_u8(wp_q);
    neon_tmac_group(a0l, a0h, L0 + 0, vandq_u8(w, m0f));
    neon_tmac_group(a0l, a0h, L0 + 32, vshrq_n_u8(w, 4));
  }
  neon_widen_store16<FirstTile>(d0, a0l, a0h);
}

__attribute__((noinline))
void tmac_rb_neon(const uint8_t* wb,
                  uint32_t H_pad,
                  const int8_t* luts,
                  uint32_t M,
                  int32_t acc[][64]) noexcept {
  const uint32_t ntile = H_pad / kTileK;
  const size_t lut_tok = static_cast<size_t>(H_pad >> 2) * 32u;
  auto run_tile = [&]<bool FirstTile>(const uint8_t* wp0, size_t tile_loff) noexcept {
    for (uint32_t q = 0u; q < 64u; q += 16u) {
      uint32_t t0 = 0u;
      for (; t0 + 4u <= M; t0 += 4u) {
        const int8_t* L0 = luts + static_cast<size_t>(t0) * lut_tok + tile_loff;
        const int8_t* L1 = L0 + lut_tok;
        const int8_t* L2 = L1 + lut_tok;
        const int8_t* L3 = L2 + lut_tok;
        tmac_tile_q16_4tok_neon<FirstTile>(wp0 + q, L0, L1, L2, L3, acc[t0 + 0u] + q,
                                           acc[t0 + 1u] + q, acc[t0 + 2u] + q, acc[t0 + 3u] + q);
      }
      for (; t0 < M; ++t0) {
        const int8_t* L0 = luts + static_cast<size_t>(t0) * lut_tok + tile_loff;
        tmac_tile_q16_1tok_neon<FirstTile>(wp0 + q, L0, acc[t0] + q);
      }
    }
  };
  run_tile.template operator()<true>(wb, 0u);
  for (uint32_t tile = 1u; tile < ntile; ++tile) {
    run_tile.template operator()<false>(wb + static_cast<size_t>(tile) * 1024u,
                                        static_cast<size_t>(tile) * 32u * 32u);
  }
}
#endif  // defined(__aarch64__) || defined(_M_ARM64)

// ----------------------------------------------------------------------------
// x86_64 AVX2 / AVX-VNNI T-MAC LUT8 (`vpshufb`) + Stage-1 / Stage-2 / Stage-3 Kernels
// Compiled via function-level target attributes -> bit-exact (`0.0f` diff) vs scalar!
// ----------------------------------------------------------------------------
#if defined(__x86_64__) || defined(_M_X64)

constexpr uint32_t kTileGroups = 32u;

__attribute__((target("avx2,fma,f16c")))
void build_luts_avx2(const int8_t* q, uint32_t H_pad, int8_t* lut) noexcept {
  alignas(32) static const int16_t kS[4][16] = {
      {-1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1},
      {-1, -1, 1, 1, -1, -1, 1, 1, -1, -1, 1, 1, -1, -1, 1, 1},
      {-1, -1, -1, -1, 1, 1, 1, 1, -1, -1, -1, -1, 1, 1, 1, 1},
      {-1, -1, -1, -1, -1, -1, -1, -1, 1, 1, 1, 1, 1, 1, 1, 1},
  };
  const __m256i s0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kS[0]));
  const __m256i s1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kS[1]));
  const __m256i s2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kS[2]));
  const __m256i s3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kS[3]));
  const __m256i shuf = _mm256_setr_epi8(
      0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
      0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
  const uint32_t groups = H_pad >> 2;
  for (uint32_t g = 0u; g < groups; ++g) {
    __m256i t = _mm256_mullo_epi16(s0, _mm256_set1_epi16(q[4u * g + 0u]));
    t = _mm256_add_epi16(t, _mm256_mullo_epi16(s1, _mm256_set1_epi16(q[4u * g + 1u])));
    t = _mm256_add_epi16(t, _mm256_mullo_epi16(s2, _mm256_set1_epi16(q[4u * g + 2u])));
    t = _mm256_add_epi16(t, _mm256_mullo_epi16(s3, _mm256_set1_epi16(q[4u * g + 3u])));
    t = _mm256_shuffle_epi8(t, shuf);
    t = _mm256_permute4x64_epi64(t, 0xD8);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(lut + static_cast<size_t>(g) * 32u), t);
  }
}

__attribute__((target("avx2,fma,f16c")))
inline void avx2_tmac_group(__m256i& accL,
                            __m256i& accH,
                            __m256i tlo,
                            __m256i thi,
                            __m256i idx) noexcept {
  const __m256i lo = _mm256_shuffle_epi8(tlo, idx);
  const __m256i hi = _mm256_shuffle_epi8(thi, idx);
  accL = _mm256_add_epi16(accL, _mm256_unpacklo_epi8(lo, hi));
  accH = _mm256_add_epi16(accH, _mm256_unpackhi_epi8(lo, hi));
}

// Direct linear-row-order widen-store/add: writes low 128-bit lane to dst[0..7] and high 128-bit
// lane to dst[16..23], eliminating the post-tile 64*M scalar scatter transpose completely!
template <bool FirstTile>
__attribute__((target("avx2,fma,f16c")))
inline void avx2_widen_strided16(int32_t* dst, __m256i a) noexcept {
  const __m256i w0 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a));
  const __m256i w1 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(a, 1));
  if constexpr (FirstTile) {
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst), w0);
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 16), w1);
  } else {
    _mm256_store_si256(
        reinterpret_cast<__m256i*>(dst),
        _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(dst)), w0));
    _mm256_store_si256(
        reinterpret_cast<__m256i*>(dst + 16),
        _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(dst + 16)), w1));
  }
}

// Single-pass full-64-row 1-token AVX2 T-MAC tile (128 cols x 64 rows, zero LUT reload).
template <bool FirstTile>
__attribute__((target("avx2,fma,f16c")))
inline void tmac_tile_full64_1tok_avx2(const uint8_t* wp,
                                       const int8_t* L,
                                       int32_t* acc) noexcept {
  __m256i a0l = _mm256_setzero_si256(), a0h = a0l, a1l = a0l, a1h = a0l;
  const __m256i m0f = _mm256_set1_epi8(0x0F);
  for (int p = 0; p < 16; ++p, wp += 64, L += 64) {
    const __m256i t0l =
        _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(L)));
    const __m256i t0h =
        _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(L + 16)));
    const __m256i t1l =
        _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(L + 32)));
    const __m256i t1h =
        _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(L + 48)));
    const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp));
    avx2_tmac_group(a0l, a0h, t0l, t0h, _mm256_and_si256(w0, m0f));
    avx2_tmac_group(a0l, a0h, t1l, t1h, _mm256_and_si256(_mm256_srli_epi16(w0, 4), m0f));
    const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + 32));
    avx2_tmac_group(a1l, a1h, t0l, t0h, _mm256_and_si256(w1, m0f));
    avx2_tmac_group(a1l, a1h, t1l, t1h, _mm256_and_si256(_mm256_srli_epi16(w1, 4), m0f));
  }
  avx2_widen_strided16<FirstTile>(acc + 0, a0l);
  avx2_widen_strided16<FirstTile>(acc + 8, a0h);
  avx2_widen_strided16<FirstTile>(acc + 32, a1l);
  avx2_widen_strided16<FirstTile>(acc + 40, a1h);
}

// Zero-spill half-32-row 2-token AVX2 T-MAC tile: processes 32 rows x 2 tokens per pass (`10`
// live YMMs <= 16 YMMs -> ZERO stack spills under both baseline x86_64 and `-march=x86-64-v3`!).
template <bool FirstTile>
__attribute__((target("avx2,fma,f16c")))
inline void tmac_tile_half32_2tok_avx2(const uint8_t* wp_half,
                                       const int8_t* L0,
                                       const int8_t* L1,
                                       int32_t* acc0_half,
                                       int32_t* acc1_half) noexcept {
  __m256i a0l = _mm256_setzero_si256(), a0h = a0l;
  __m256i a1l = a0l, a1h = a0l;
  const __m256i m0f = _mm256_set1_epi8(0x0F);
  for (int p = 0; p < 16; ++p, wp_half += 64, L0 += 64, L1 += 64) {
    const __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp_half));
    const __m256i idx_lo = _mm256_and_si256(w, m0f);
    const __m256i idx_hi = _mm256_and_si256(_mm256_srli_epi16(w, 4), m0f);
    avx2_tmac_group(
        a0l, a0h,
        _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(L0))),
        _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(L0 + 16))),
        idx_lo);
    avx2_tmac_group(
        a1l, a1h,
        _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(L1))),
        _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(L1 + 16))),
        idx_lo);
    avx2_tmac_group(
        a0l, a0h,
        _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(L0 + 32))),
        _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(L0 + 48))),
        idx_hi);
    avx2_tmac_group(
        a1l, a1h,
        _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(L1 + 32))),
        _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(L1 + 48))),
        idx_hi);
  }
  avx2_widen_strided16<FirstTile>(acc0_half + 0, a0l);
  avx2_widen_strided16<FirstTile>(acc0_half + 8, a0h);
  avx2_widen_strided16<FirstTile>(acc1_half + 0, a1l);
  avx2_widen_strided16<FirstTile>(acc1_half + 8, a1h);
}

// Zero-spill half-32-row 4-token AVX2 T-MAC tile (M >= 4 hot path: M = 4, 8, 12, 16):
// Loads ONE 32B weight half-line and unpacks nibbles ONCE across 4 tokens simultaneously!
// Peak live YMMs = 8 accumulators + 1 mask + 2 nibble indices + 3 LUT/unpack temps = 14 <= 16 YMMs
// (ZERO stack spills, 50% fewer weight vector loads, 75% fewer shift/mask ops!).
template <bool FirstTile>
__attribute__((target("avx2,fma,f16c")))
inline void tmac_tile_half32_4tok_avx2(const uint8_t* wp_half,
                                       const int8_t* L0,
                                       const int8_t* L1,
                                       const int8_t* L2,
                                       const int8_t* L3,
                                       int32_t* acc0_half,
                                       int32_t* acc1_half,
                                       int32_t* acc2_half,
                                       int32_t* acc3_half) noexcept {
  __m256i a0l = _mm256_setzero_si256(), a0h = a0l;
  __m256i a1l = a0l, a1h = a0l;
  __m256i a2l = a0l, a2h = a0l;
  __m256i a3l = a0l, a3h = a0l;
  const __m256i m0f = _mm256_set1_epi8(0x0F);
  for (int p = 0; p < 16; ++p, wp_half += 64, L0 += 64, L1 += 64, L2 += 64, L3 += 64) {
    const __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp_half));
    const __m256i idx_lo = _mm256_and_si256(w, m0f);
    const __m256i idx_hi = _mm256_and_si256(_mm256_srli_epi16(w, 4), m0f);

    avx2_tmac_group(
        a0l, a0h,
        _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(L0))),
        _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(L0 + 16))),
        idx_lo);
    avx2_tmac_group(
        a1l, a1h,
        _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(L1))),
        _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(L1 + 16))),
        idx_lo);
    avx2_tmac_group(
        a2l, a2h,
        _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(L2))),
        _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(L2 + 16))),
        idx_lo);
    avx2_tmac_group(
        a3l, a3h,
        _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(L3))),
        _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(L3 + 16))),
        idx_lo);

    avx2_tmac_group(
        a0l, a0h,
        _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(L0 + 32))),
        _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(L0 + 48))),
        idx_hi);
    avx2_tmac_group(
        a1l, a1h,
        _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(L1 + 32))),
        _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(L1 + 48))),
        idx_hi);
    avx2_tmac_group(
        a2l, a2h,
        _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(L2 + 32))),
        _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(L2 + 48))),
        idx_hi);
    avx2_tmac_group(
        a3l, a3h,
        _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(L3 + 32))),
        _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(L3 + 48))),
        idx_hi);
  }
  avx2_widen_strided16<FirstTile>(acc0_half + 0, a0l);
  avx2_widen_strided16<FirstTile>(acc0_half + 8, a0h);
  avx2_widen_strided16<FirstTile>(acc1_half + 0, a1l);
  avx2_widen_strided16<FirstTile>(acc1_half + 8, a1h);
  avx2_widen_strided16<FirstTile>(acc2_half + 0, a2l);
  avx2_widen_strided16<FirstTile>(acc2_half + 8, a2h);
  avx2_widen_strided16<FirstTile>(acc3_half + 0, a3l);
  avx2_widen_strided16<FirstTile>(acc3_half + 8, a3h);
}

// Compute exact Stage-1 integer dots for ONE 64-row block `rb` across all `M` tokens in linear
// row order `acc[0..M-1][0..63]` (reads each 1 KB H1 tile from DRAM ONCE across all M tokens!).
// Marked `noinline` so `-DARCJET_X86_V3=ON` (`-march=x86-64-v3`) never merges `tmac_rb_avx2`
// and `stage1_score_hist_avx2` into `s1_fn`'s outer stack frame (guarantees 0 YMM spills!).
__attribute__((noinline, target("avx2,fma,f16c")))
void tmac_rb_avx2(const uint8_t* wb,
                  uint32_t H_pad,
                  const int8_t* luts,
                  uint32_t M,
                  int32_t acc[][64]) noexcept {
  const uint32_t ntile = H_pad / kTileK;
  const size_t lut_tok = static_cast<size_t>(H_pad >> 2) * 32u;

  // Tile 0 overwrites acc directly (no memset or load-add needed!).
  {
    const uint8_t* wp0 = wb;
    if (ntile > 1u) {
      for (uint32_t off = 0u; off < 1024u; off += 256u) {
        _mm_prefetch(reinterpret_cast<const char*>(wp0 + 1024u + off), _MM_HINT_T0);
      }
    }
    uint32_t t0 = 0u;
    for (; t0 + 4u <= M; t0 += 4u) {
      const int8_t* L0 = luts + static_cast<size_t>(t0) * lut_tok;
      const int8_t* L1 = L0 + lut_tok;
      const int8_t* L2 = L1 + lut_tok;
      const int8_t* L3 = L2 + lut_tok;
      tmac_tile_half32_4tok_avx2<true>(wp0 + 0u, L0, L1, L2, L3, acc[t0 + 0u] + 0, acc[t0 + 1u] + 0,
                                       acc[t0 + 2u] + 0, acc[t0 + 3u] + 0);
      tmac_tile_half32_4tok_avx2<true>(wp0 + 32u, L0, L1, L2, L3, acc[t0 + 0u] + 32,
                                       acc[t0 + 1u] + 32, acc[t0 + 2u] + 32, acc[t0 + 3u] + 32);
    }
    for (; t0 + 2u <= M; t0 += 2u) {
      const int8_t* L0 = luts + static_cast<size_t>(t0) * lut_tok;
      const int8_t* L1 = L0 + lut_tok;
      tmac_tile_half32_2tok_avx2<true>(wp0 + 0u, L0, L1, acc[t0] + 0, acc[t0 + 1u] + 0);
      tmac_tile_half32_2tok_avx2<true>(wp0 + 32u, L0, L1, acc[t0] + 32, acc[t0 + 1u] + 32);
    }
    if (t0 < M) {
      const int8_t* L0 = luts + static_cast<size_t>(t0) * lut_tok;
      tmac_tile_full64_1tok_avx2<true>(wp0, L0, acc[t0]);
    }
  }
  for (uint32_t tile = 1u; tile < ntile; ++tile) {
    const uint8_t* wp0 = wb + static_cast<size_t>(tile) * 16u * 64u;
    const size_t tile_loff = static_cast<size_t>(tile) * kTileGroups * 32u;
    if (tile + 1u < ntile) {
      for (uint32_t off = 0u; off < 1024u; off += 256u) {
        _mm_prefetch(reinterpret_cast<const char*>(wp0 + 1024u + off), _MM_HINT_T0);
      }
    }
    uint32_t t0 = 0u;
    for (; t0 + 4u <= M; t0 += 4u) {
      const int8_t* L0 = luts + static_cast<size_t>(t0) * lut_tok + tile_loff;
      const int8_t* L1 = L0 + lut_tok;
      const int8_t* L2 = L1 + lut_tok;
      const int8_t* L3 = L2 + lut_tok;
      tmac_tile_half32_4tok_avx2<false>(wp0 + 0u, L0, L1, L2, L3, acc[t0 + 0u] + 0,
                                        acc[t0 + 1u] + 0, acc[t0 + 2u] + 0, acc[t0 + 3u] + 0);
      tmac_tile_half32_4tok_avx2<false>(wp0 + 32u, L0, L1, L2, L3, acc[t0 + 0u] + 32,
                                        acc[t0 + 1u] + 32, acc[t0 + 2u] + 32, acc[t0 + 3u] + 32);
    }
    for (; t0 + 2u <= M; t0 += 2u) {
      const int8_t* L0 = luts + static_cast<size_t>(t0) * lut_tok + tile_loff;
      const int8_t* L1 = L0 + lut_tok;
      tmac_tile_half32_2tok_avx2<false>(wp0 + 0u, L0, L1, acc[t0] + 0, acc[t0 + 1u] + 0);
      tmac_tile_half32_2tok_avx2<false>(wp0 + 32u, L0, L1, acc[t0] + 32, acc[t0 + 1u] + 32);
    }
    if (t0 < M) {
      const int8_t* L0 = luts + static_cast<size_t>(t0) * lut_tok + tile_loff;
      tmac_tile_full64_1tok_avx2<false>(wp0, L0, acc[t0]);
    }
  }
}

// Vectorized Stage-0 INT8 non-outlier quantization + per-128-col signed sums `xg` (0.0f bit-exact
// vs `std::nearbyint` + scalar sum, eliminating 2,048*M libm calls per step).
__attribute__((target("avx2,fma,f16c")))
void quantize_xq_xg_avx2(const float* xt,
                         const uint8_t* is_outlier,
                         uint32_t H,
                         uint32_t H_pad,
                         uint32_t ng,
                         float mx,
                         float inv_xs,
                         int8_t* xq,
                         float* xg) noexcept {
  if (!(mx > 0.0f)) {
    std::memset(xq, 0, H_pad);
    for (uint32_t g = 0u; g < ng; ++g) xg[g] = 0.0f;
    return;
  }
  const __m256 vzero_f = _mm256_setzero_ps();
  const __m256 vinv_xs = _mm256_set1_ps(inv_xs);
  const __m256 vmin_q = _mm256_set1_ps(-127.0f);
  const __m256 vmax_q = _mm256_set1_ps(127.0f);
  const __m256i vzero_i = _mm256_setzero_si256();
  uint32_t i = 0u;
  for (; i + 16u <= H; i += 16u) {
    uint64_t o_lo = 0ULL, o_hi = 0ULL;
    std::memcpy(&o_lo, is_outlier + i, sizeof(o_lo));
    std::memcpy(&o_hi, is_outlier + i + 8u, sizeof(o_hi));
    const __m256 m_out0 = _mm256_castsi256_ps(_mm256_cmpeq_epi32(
        _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(static_cast<int64_t>(o_lo))), vzero_i));
    const __m256 m_out1 = _mm256_castsi256_ps(_mm256_cmpeq_epi32(
        _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(static_cast<int64_t>(o_hi))), vzero_i));

    const __m256 vx0 = _mm256_loadu_ps(xt + i);
    const __m256 vx1 = _mm256_loadu_ps(xt + i + 8u);
    const __m256 m_fin0 = _mm256_cmp_ps(_mm256_sub_ps(vx0, vx0), vzero_f, _CMP_EQ_OQ);
    const __m256 m_fin1 = _mm256_cmp_ps(_mm256_sub_ps(vx1, vx1), vzero_f, _CMP_EQ_OQ);
    const __m256 v0 = _mm256_and_ps(vx0, _mm256_and_ps(m_out0, m_fin0));
    const __m256 v1 = _mm256_and_ps(vx1, _mm256_and_ps(m_out1, m_fin1));

    __m256 qf0 = _mm256_round_ps(_mm256_mul_ps(v0, vinv_xs),
                                 _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 qf1 = _mm256_round_ps(_mm256_mul_ps(v1, vinv_xs),
                                 _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    qf0 = _mm256_min_ps(_mm256_max_ps(qf0, vmin_q), vmax_q);
    qf1 = _mm256_min_ps(_mm256_max_ps(qf1, vmin_q), vmax_q);

    const __m256i qi0 = _mm256_cvttps_epi32(qf0);
    const __m256i qi1 = _mm256_cvttps_epi32(qf1);
    const __m256i q16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(qi0, qi1), 0xD8);
    const __m128i q8 =
        _mm_packs_epi16(_mm256_castsi256_si128(q16), _mm256_extracti128_si256(q16, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(xq + i), q8);
  }
  for (; i < H; ++i) {
    if (is_outlier[i] != 0u || !std::isfinite(xt[i])) {
      xq[i] = 0;
    } else {
      const float qf = std::clamp(std::nearbyint(xt[i] * inv_xs), -127.0f, 127.0f);
      xq[i] = static_cast<int8_t>(static_cast<int>(qf));
    }
  }
  if (H < H_pad) std::memset(xq + H, 0, H_pad - H);

  const __m256i vbias = _mm256_set1_epi8(static_cast<char>(0x80));
  for (uint32_t g = 0u; g < ng; ++g) {
    const int8_t* xqg = xq + static_cast<size_t>(g) * 128u;
    __m256i s = _mm256_sad_epu8(
        _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xqg + 0u)), vbias),
        vzero_i);
    s = _mm256_add_epi64(
        s, _mm256_sad_epu8(
               _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xqg + 32u)),
                                vbias),
               vzero_i));
    s = _mm256_add_epi64(
        s, _mm256_sad_epu8(
               _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xqg + 64u)),
                                vbias),
               vzero_i));
    s = _mm256_add_epi64(
        s, _mm256_sad_epu8(
               _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xqg + 96u)),
                                vbias),
               vzero_i));
    const __m128i s128 =
        _mm_add_epi64(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
    const int64_t sum_u = _mm_cvtsi128_si64(s128) + _mm_extract_epi64(s128, 1);
    xg[g] = static_cast<float>(static_cast<int32_t>(sum_u - 16384));
  }
}

// AVX2 + F16C fast row dequantization & H1/H2 table builder helpers (bit-exact vs scalar!).
__attribute__((noinline, target("avx2,fma,f16c")))
void dequant_w8_xe_row_avx2(const uint8_t* w8_data,
                            uint32_t row,
                            uint32_t V,
                            uint32_t H,
                            uint32_t gs_shift,
                            float* out_row) noexcept {
  const uint32_t gs = 32u << gs_shift;
  const uint32_t nb_cnt = (V + 7u) >> 3;
  const uint32_t nb = row >> 3;
  const uint32_t lane = row & 7u;
  const uint32_t k_pad = (H + gs - 1u) & ~(gs - 1u);
  const uint32_t kb32 = k_pad >> 5;
  const uint32_t num_kg = kb32 >> gs_shift;

  const auto* p1_nb =
      reinterpret_cast<const uint32_t*>(w8_data) + static_cast<size_t>(nb) * kb32 * 64u;
  const auto* p2_nb =
      reinterpret_cast<const uint16_t*>(w8_data + static_cast<size_t>(nb_cnt) * kb32 * 256u) +
      static_cast<size_t>(nb) * num_kg * 8u + lane;

  const uint32_t full_kb32 = H >> 5;
  for (uint32_t kb = 0u; kb < full_kb32; ++kb) {
    const __m256 vsc = _mm256_set1_ps(_cvtsh_ss(p2_nb[(kb >> gs_shift) * 8u]));
    const uint32_t* p1_kb = p1_nb + static_cast<size_t>(kb) * 64u + lane;
    const __m128i w_lo = _mm_setr_epi32(static_cast<int>(p1_kb[0u]), static_cast<int>(p1_kb[8u]),
                                        static_cast<int>(p1_kb[16u]), static_cast<int>(p1_kb[24u]));
    const __m128i w_hi = _mm_setr_epi32(static_cast<int>(p1_kb[32u]), static_cast<int>(p1_kb[40u]),
                                        static_cast<int>(p1_kb[48u]), static_cast<int>(p1_kb[56u]));
    float* dst = out_row + static_cast<size_t>(kb) * 32u;
    _mm256_storeu_ps(dst + 0u, _mm256_mul_ps(vsc, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w_lo))));
    _mm256_storeu_ps(
        dst + 8u,
        _mm256_mul_ps(vsc, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w_lo, 8)))));
    _mm256_storeu_ps(dst + 16u,
                     _mm256_mul_ps(vsc, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w_hi))));
    _mm256_storeu_ps(
        dst + 24u,
        _mm256_mul_ps(vsc, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w_hi, 8)))));
  }
  if ((H & 31u) != 0u) {
    const uint32_t kb = full_kb32;
    const float sc = _cvtsh_ss(p2_nb[(kb >> gs_shift) * 8u]);
    for (uint32_t u = 0u; u < 8u; ++u) {
      const uint32_t w = p1_nb[kb * 64u + u * 8u + lane];
      const uint32_t k0 = kb * 32u + u * 4u;
      for (uint32_t b = 0u; b < 4u; ++b) {
        if (k0 + b < H) {
          out_row[k0 + b] = sc * static_cast<float>(static_cast<int8_t>((w >> (b * 8u)) & 0xFFu));
        }
      }
    }
  }
}

__attribute__((target("avx2,fma,f16c")))
void pack_h1_row_avx2(const float* w_row,
                      uint32_t H_pad,
                      uint8_t* lut_blk,
                      uint32_t ri,
                      bool build_gpu_plane,
                      uint32_t* g_dst) noexcept {
  const uint32_t kb32 = H_pad >> 5;
  const __m256 vzero = _mm256_setzero_ps();
  for (uint32_t kb = 0u; kb < kb32; ++kb) {
    const float* wp = w_row + static_cast<size_t>(kb) * 32u;
    const uint32_t b0 = static_cast<uint32_t>(
        _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(wp + 0u), vzero, _CMP_GE_OQ)));
    const uint32_t b1 = static_cast<uint32_t>(
        _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(wp + 8u), vzero, _CMP_GE_OQ)));
    const uint32_t b2 = static_cast<uint32_t>(
        _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(wp + 16u), vzero, _CMP_GE_OQ)));
    const uint32_t b3 = static_cast<uint32_t>(
        _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(wp + 24u), vzero, _CMP_GE_OQ)));
    const size_t p_base = static_cast<size_t>(kb) * 4u;
    lut_blk[(p_base + 0u) * kRowBlock + ri] = static_cast<uint8_t>(b0);
    lut_blk[(p_base + 1u) * kRowBlock + ri] = static_cast<uint8_t>(b1);
    lut_blk[(p_base + 2u) * kRowBlock + ri] = static_cast<uint8_t>(b2);
    lut_blk[(p_base + 3u) * kRowBlock + ri] = static_cast<uint8_t>(b3);
    if (build_gpu_plane) {
      g_dst[static_cast<size_t>(kb) * 8u] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
  }
}

__attribute__((noinline, target("avx2,fma,f16c")))
void als_quantize_group_avx2(const float* wg_act,
                             const double* wg_act_d,
                             int n,
                             float lo,
                             float hi,
                             float mean,
                             float sd,
                             double sw,
                             uint16_t& best_hs_out,
                             uint16_t& best_hm_out,
                             uint8_t* bq_act_out) noexcept {
  const __m256 vzero_f = _mm256_setzero_ps();
  const __m256 vthree_f = _mm256_set1_ps(3.0f);
  const uint32_t n_vec = (static_cast<uint32_t>(n) + 7u) & ~7u;
  alignas(32) int32_t qq_buf[128];

  double best_err = std::numeric_limits<double>::infinity();
  uint16_t best_hs = 0u;
  uint16_t best_hm = 0u;

  for (int start = 0; start < 2; ++start) {
    float m_cur = (start == 0) ? lo : std::max(lo, mean - 1.5f * sd);
    float sc_cur = (start == 0) ? ((hi - lo) / 3.0f)
                                : ((std::min(hi, mean + 1.5f * sd) - m_cur) / 3.0f);
    for (int it = 0; it < 6 && sc_cur > 1e-12f; ++it) {
      const __m256 vm = _mm256_set1_ps(m_cur);
      const __m256 vinv_sc = _mm256_set1_ps(1.0f / sc_cur);
      for (uint32_t i = 0u; i < n_vec; i += 8u) {
        const __m256 vw = _mm256_load_ps(wg_act + i);
        __m256 vqf = _mm256_round_ps(_mm256_mul_ps(_mm256_sub_ps(vw, vm), vinv_sc),
                                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        vqf = _mm256_min_ps(_mm256_max_ps(vqf, vzero_f), vthree_f);
        _mm256_store_si256(reinterpret_cast<__m256i*>(qq_buf + i), _mm256_cvttps_epi32(vqf));
      }
      int32_t sq_i = 0;
      int32_t sqq_i = 0;
      double sqw = 0.0;
      for (int j = 0; j < n; ++j) {
        const int32_t q = qq_buf[j];
        sq_i += q;
        sqq_i += q * q;
        sqw += static_cast<double>(q) * wg_act_d[j];
      }
      const double sq = static_cast<double>(sq_i);
      const double sqq = static_cast<double>(sqq_i);
      const double det = static_cast<double>(n) * sqq - sq * sq;
      if (det <= 1e-12) break;
      const double s2 = (static_cast<double>(n) * sqw - sq * sw) / det;
      if (s2 <= 1e-12) break;
      sc_cur = static_cast<float>(s2);
      m_cur = static_cast<float>((sw - s2 * sq) / static_cast<double>(n));
    }
    if (!(sc_cur > 0.0f)) {
      sc_cur = 0.0f;
      m_cur = mean;
    }
    const uint16_t hs = f32_to_fp16_bits(sc_cur);
    const uint16_t hm = f32_to_fp16_bits(m_cur);
    const float scr = _cvtsh_ss(hs);
    const float mr = _cvtsh_ss(hm);
    if (scr > 1e-12f) {
      const __m256 vmr = _mm256_set1_ps(mr);
      const __m256 vinv_scr = _mm256_set1_ps(1.0f / scr);
      for (uint32_t i = 0u; i < n_vec; i += 8u) {
        const __m256 vw = _mm256_load_ps(wg_act + i);
        __m256 vqf = _mm256_round_ps(_mm256_mul_ps(_mm256_sub_ps(vw, vmr), vinv_scr),
                                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        vqf = _mm256_min_ps(_mm256_max_ps(vqf, vzero_f), vthree_f);
        _mm256_store_si256(reinterpret_cast<__m256i*>(qq_buf + i), _mm256_cvttps_epi32(vqf));
      }
    } else {
      std::memset(qq_buf, 0, static_cast<size_t>(n) * sizeof(int32_t));
    }
    const double mr_d = static_cast<double>(mr);
    const double scr_d = static_cast<double>(scr);
    double err = 0.0;
    for (int j = 0; j < n; ++j) {
      const double d = wg_act_d[j] - (mr_d + scr_d * static_cast<double>(qq_buf[j]));
      err += d * d;
    }
    if (err < best_err) {
      best_err = err;
      best_hs = hs;
      best_hm = hm;
      for (int j = 0; j < n; ++j) bq_act_out[j] = static_cast<uint8_t>(qq_buf[j]);
    }
  }
  best_hs_out = best_hs;
  best_hm_out = best_hm;
}

__attribute__((target("avx2,fma")))
inline __m256 stage1_out_lookup_avx2(__m256i cur, const float* tbl8, __m256 vsignbit) noexcept {
  const __m256i m = _mm256_srai_epi32(_mm256_slli_epi32(cur, 28), 31);
  const __m256i idx = _mm256_xor_si256(cur, m);
  const __m256 val = _mm256_permutevar8x32_ps(_mm256_load_ps(tbl8), idx);
  return _mm256_xor_ps(val, _mm256_and_ps(_mm256_castsi256_ps(m), vsignbit));
}

// Explicit `_mm256_fmadd_ps` matches `std::fma` in `stage1_score_hist_scalar` (0.0f bit-exact
// under both baseline x86_64 and `-march=x86-64-v3`). Loads `out_lut[g]` directly (64B-aligned,
// zero per-call `tbl8` memcpy!).
template <bool BuildHist>
__attribute__((noinline, target("avx2,fma")))
void stage1_score_hist_avx2(const int32_t* dt,
                            uint32_t nr,
                            const uint32_t* h1_out,
                            const float* h1_alpha,
                            float xs,
                            const float (*out_lut)[16],
                            float hi,
                            float inv,
                            float* scores_out,
                            uint32_t* lhist,
                            float& mn_io,
                            float& mx_io) noexcept {
  const __m256 vsignbit = _mm256_castsi256_ps(_mm256_set1_epi32(static_cast<int>(0x80000000u)));
  const __m256 vxs = _mm256_set1_ps(xs);
  if constexpr (!BuildHist) {
    (void)hi;
    (void)inv;
    (void)lhist;
  }
  float mn = mn_io;
  float mx = mx_io;
  __m256 vmn = _mm256_set1_ps(mn);
  __m256 vmx = _mm256_set1_ps(mx);
  uint32_t i = 0u;
  for (; i + 8u <= nr; i += 8u) {
    __m256i cur = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(h1_out + i));
    const __m256 v0 = stage1_out_lookup_avx2(cur, out_lut[0], vsignbit); cur = _mm256_srli_epi32(cur, 4);
    const __m256 v1 = stage1_out_lookup_avx2(cur, out_lut[1], vsignbit); cur = _mm256_srli_epi32(cur, 4);
    const __m256 s01 = _mm256_add_ps(v0, v1);
    const __m256 v2 = stage1_out_lookup_avx2(cur, out_lut[2], vsignbit); cur = _mm256_srli_epi32(cur, 4);
    const __m256 v3 = stage1_out_lookup_avx2(cur, out_lut[3], vsignbit); cur = _mm256_srli_epi32(cur, 4);
    const __m256 s0123 = _mm256_add_ps(s01, _mm256_add_ps(v2, v3));
    const __m256 v4 = stage1_out_lookup_avx2(cur, out_lut[4], vsignbit); cur = _mm256_srli_epi32(cur, 4);
    const __m256 v5 = stage1_out_lookup_avx2(cur, out_lut[5], vsignbit); cur = _mm256_srli_epi32(cur, 4);
    const __m256 s45 = _mm256_add_ps(v4, v5);
    const __m256 v6 = stage1_out_lookup_avx2(cur, out_lut[6], vsignbit); cur = _mm256_srli_epi32(cur, 4);
    const __m256 v7 = stage1_out_lookup_avx2(cur, out_lut[7], vsignbit);
    const __m256 od = _mm256_add_ps(s0123, _mm256_add_ps(s45, _mm256_add_ps(v6, v7)));
    const __m256 dtf = _mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(dt + i)));
    const __m256 raw = _mm256_fmadd_ps(dtf, vxs, od);
    const __m256 vv = _mm256_mul_ps(raw, _mm256_loadu_ps(h1_alpha + i));
    _mm256_storeu_ps(scores_out + i, vv);
    const __m256 vnan = _mm256_cmp_ps(vv, vv, _CMP_UNORD_Q);
    vmn = _mm256_blendv_ps(_mm256_min_ps(vmn, vv), vmn, vnan);
    vmx = _mm256_blendv_ps(_mm256_max_ps(vmx, vv), vmx, vnan);
    if constexpr (BuildHist) {
      const __m256 vhi = _mm256_set1_ps(hi);
      const __m256 vinv = _mm256_set1_ps(inv);
      const __m256 vzerof = _mm256_setzero_ps();
      const __m256 vmaxbf = _mm256_set1_ps(static_cast<float>(kTwoLevelHistBins - 1u));
      const __m256 vbf_raw = _mm256_mul_ps(_mm256_sub_ps(vhi, vv), vinv);
      const __m256 vbf_bad = _mm256_or_ps(vnan, _mm256_cmp_ps(vbf_raw, vbf_raw, _CMP_UNORD_Q));
      const __m256 vbf_clamped = _mm256_min_ps(_mm256_max_ps(vbf_raw, vzerof), vmaxbf);
      const __m256 vbf = _mm256_blendv_ps(vbf_clamped, vmaxbf, vbf_bad);
      const __m256i vb = _mm256_cvttps_epi32(vbf);
      alignas(32) int32_t bb[8];
      _mm256_store_si256(reinterpret_cast<__m256i*>(bb), vb);
      for (int k = 0; k < 8; ++k) lhist[static_cast<uint32_t>(bb[k])]++;
    }
  }
  alignas(32) float mn8[8], mx8[8];
  _mm256_store_ps(mn8, vmn);
  _mm256_store_ps(mx8, vmx);
  for (int k = 0; k < 8; ++k) {
    if (mn8[k] < mn) mn = mn8[k];
    if (mx8[k] > mx) mx = mx8[k];
  }
  if (i < nr) {
    stage1_score_hist_scalar(dt + i, nr - i, h1_out + i, h1_alpha + i, xs, out_lut, hi, inv,
                             scores_out + i, BuildHist ? lhist : nullptr, mn, mx);
  }
  mn_io = mn;
  mx_io = mx;
}

__attribute__((target("avx2")))
void merge_hist_add_avx2(uint32_t* dst, const uint32_t* src) noexcept {
  for (uint32_t b = 0u; b < kTwoLevelHistBins; b += 8u) {
    const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + b));
    const __m256i s = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + b));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + b), _mm256_add_epi32(a, s));
  }
}

__attribute__((target("avx2")))
void build_hist_fallback_avx2(const float* sc,
                              uint32_t V,
                              float mx,
                              float inv,
                              uint32_t* ghist) noexcept {
  const __m256 vmx = _mm256_set1_ps(mx);
  const __m256 vinv = _mm256_set1_ps(inv);
  const __m256 vzerof = _mm256_setzero_ps();
  const __m256 vmaxbf = _mm256_set1_ps(static_cast<float>(kTwoLevelHistBins - 1u));
  uint32_t v = 0u;
  for (; v + 8u <= V; v += 8u) {
    const __m256 vv = _mm256_loadu_ps(sc + v);
    const __m256 vnan = _mm256_cmp_ps(vv, vv, _CMP_UNORD_Q);
    const __m256 vbf_raw = _mm256_mul_ps(_mm256_sub_ps(vmx, vv), vinv);
    const __m256 vbf_bad = _mm256_or_ps(vnan, _mm256_cmp_ps(vbf_raw, vbf_raw, _CMP_UNORD_Q));
    const __m256 vbf_clamped = _mm256_min_ps(_mm256_max_ps(vbf_raw, vzerof), vmaxbf);
    const __m256 vbf = _mm256_blendv_ps(vbf_clamped, vmaxbf, vbf_bad);
    const __m256i vb = _mm256_cvttps_epi32(vbf);
    alignas(32) int32_t bb[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(bb), vb);
    for (int k = 0; k < 8; ++k) ghist[static_cast<uint32_t>(bb[k])]++;
  }
  for (; v < V; ++v) {
    ghist[hist_bin_from_score(sc[v], mx, inv)]++;
  }
}

// Vectorized Stage-1b candidate collector: skips 8-vocab chunks with 0 hits via `_mm256_movemask_ps`
// (~98.3% skipped in 3 AVX2 ops!), guaranteed 100% bit-exact ascending output vs scalar!
__attribute__((target("avx2")))
uint32_t collect_s1_cands_avx2(const float* sc_t,
                               uint32_t V,
                               float mx,
                               float inv,
                               uint32_t cb,
                               uint32_t rem_eq,
                               bool take_all_in_cb,
                               uint32_t forced_id,
                               uint32_t cap,
                               uint32_t* dst) noexcept {
  uint32_t cnt = 0u;
  bool forced_seen = (forced_id == kTwoLevelInvalidTokenId);
  if (cb < kTwoLevelHistBins - 1u) {
    const __m256 vmx = _mm256_set1_ps(mx);
    const __m256 vinv = _mm256_set1_ps(inv);
    const __m256 vcut_hi = _mm256_set1_ps(static_cast<float>(cb + 1u));
    uint32_t v = 0u;
    if (take_all_in_cb) {
      for (; v + 8u <= V; v += 8u) {
        const __m256 vv = _mm256_loadu_ps(sc_t + v);
        const __m256 vbf = _mm256_mul_ps(_mm256_sub_ps(vmx, vv), vinv);
        uint32_t mask =
            static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(vbf, vcut_hi, _CMP_LT_OQ)));
        if (forced_id >= v && forced_id < v + 8u) {
          mask |= (1u << (forced_id - v));
        }
        while (mask != 0u) {
          const uint32_t lane = static_cast<uint32_t>(__builtin_ctz(mask));
          mask &= mask - 1u;
          const uint32_t idx = v + lane;
          if (cnt < cap) {
            dst[cnt++] = idx;
            if (idx == forced_id) forced_seen = true;
          }
        }
      }
    } else {
      for (; v + 8u <= V; v += 8u) {
        const __m256 vv = _mm256_loadu_ps(sc_t + v);
        const __m256 vbf = _mm256_mul_ps(_mm256_sub_ps(vmx, vv), vinv);
        uint32_t mask =
            static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(vbf, vcut_hi, _CMP_LT_OQ)));
        if (forced_id >= v && forced_id < v + 8u) {
          mask |= (1u << (forced_id - v));
        }
        while (mask != 0u) {
          const uint32_t lane = static_cast<uint32_t>(__builtin_ctz(mask));
          mask &= mask - 1u;
          const uint32_t idx = v + lane;
          const uint32_t b = hist_bin_from_score(sc_t[idx], mx, inv);
          bool take = false;
          if (idx == forced_id) {
            take = true;
          } else if (b < cb) {
            take = true;
          } else if (b == cb && rem_eq > 0u) {
            take = true;
            --rem_eq;
          }
          if (take && cnt < cap) {
            dst[cnt++] = idx;
            if (idx == forced_id) forced_seen = true;
          }
        }
      }
    }
    for (; v < V; ++v) {
      const uint32_t b = hist_bin_from_score(sc_t[v], mx, inv);
      bool take = false;
      if (v == forced_id) {
        take = true;
      } else if (b < cb) {
        take = true;
      } else if (b == cb && rem_eq > 0u) {
        take = true;
        --rem_eq;
      }
      if (take && cnt < cap) {
        dst[cnt++] = v;
        if (v == forced_id) forced_seen = true;
      }
    }
  } else {
    for (uint32_t v = 0u; v < V; ++v) {
      const uint32_t b = hist_bin_from_score(sc_t[v], mx, inv);
      bool take = false;
      if (v == forced_id) {
        take = true;
      } else if (b < cb) {
        take = true;
      } else if (b == cb && rem_eq > 0u) {
        take = true;
        --rem_eq;
      }
      if (take && cnt < cap) {
        dst[cnt++] = v;
        if (v == forced_id) forced_seen = true;
      }
    }
  }
  if (!forced_seen && cap > 0u) {
    if (cnt < cap) {
      dst[cnt++] = forced_id;
    } else {
      dst[cap - 1u] = forced_id;
    }
  }
  return cnt;
}

__attribute__((target("avx2,fma,f16c")))
inline int32_t hsum_epi32_avx2(__m256i v) noexcept {
  __m128i lo = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
  lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0x4E));
  lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0xB1));
  return _mm_cvtsi128_si32(lo);
}

__attribute__((target("avx2,fma,f16c")))
inline void prefetch_stage2_row(const uint8_t* h2_q,
                                const uint16_t* h2_sm,
                                const int8_t* h2_out_w,
                                uint32_t hq,
                                uint32_t ng,
                                uint32_t top_outl,
                                uint32_t row) noexcept {
  const uint8_t* pn = h2_q + static_cast<size_t>(row) * hq;
  for (uint32_t off = 0u; off < hq; off += 64u) {
    _mm_prefetch(reinterpret_cast<const char*>(pn + off), _MM_HINT_T0);
  }
  _mm_prefetch(reinterpret_cast<const char*>(h2_sm + static_cast<size_t>(row) * 2u * ng),
               _MM_HINT_T0);
  if (top_outl > 0u) {
    _mm_prefetch(reinterpret_cast<const char*>(h2_out_w + static_cast<size_t>(row) * top_outl),
                 _MM_HINT_T0);
  }
}

// Exact integer per-group dot + identical FP32 accumulation -> 0.0f bit-exact vs scalar!
__attribute__((noinline, target("avx2,fma,f16c")))
float stage2_one_row_avx2(const uint8_t* h2_q,
                          const uint16_t* h2_sm,
                          const int8_t* h2_out_w,
                          const float* h2_out_scale,
                          uint32_t row,
                          uint32_t ng,
                          uint32_t hq,
                          uint32_t top_outl,
                          const int8_t* xq,
                          const float* xg,
                          float xs,
                          const int16_t* xo,
                          float xos) noexcept {
  const __m256i m3 = _mm256_set1_epi8(3);
  const __m256i ones = _mm256_set1_epi16(1);
  const uint8_t* p = h2_q + static_cast<size_t>(row) * hq;
  const uint16_t* sm = h2_sm + static_cast<size_t>(row) * (2u * ng);
  float acc = 0.0f;
  for (uint32_t g = 0u; g < ng; ++g) {
    const __m256i w =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + static_cast<size_t>(g) * 32u));
    const int8_t* xx = xq + static_cast<size_t>(g) * 128u;
    __m256i t = _mm256_maddubs_epi16(_mm256_and_si256(w, m3),
                                     _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xx)));
    t = _mm256_add_epi16(
        t, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(w, 2), m3),
                                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xx + 32))));
    t = _mm256_add_epi16(
        t, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(w, 4), m3),
                                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xx + 64))));
    t = _mm256_add_epi16(
        t, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(w, 6), m3),
                                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xx + 96))));
    const int32_t dot_g = hsum_epi32_avx2(_mm256_madd_epi16(t, ones));
    const float sc = _cvtsh_ss(sm[g]);
    const float mn = _cvtsh_ss(sm[ng + g]);
    acc = std::fma(sc, static_cast<float>(dot_g), std::fma(mn, xg[g], acc));
  }
  int32_t outl_dot = 0;
  if (top_outl > 0u) {
    const int8_t* ow = h2_out_w + static_cast<size_t>(row) * top_outl;
    uint32_t k = 0u;
    __m256i io = _mm256_setzero_si256();
    for (; k + 16u <= top_outl; k += 16u) {
      io = _mm256_add_epi32(
          io, _mm256_madd_epi16(
                  _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ow + k))),
                  _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo + k))));
    }
    outl_dot = hsum_epi32_avx2(io);
    for (; k < top_outl; ++k) {
      outl_dot += static_cast<int32_t>(ow[k]) * static_cast<int32_t>(xo[k]);
    }
  }
  const float os = (top_outl > 0u) ? h2_out_scale[row] : 0.0f;
  return std::fma(xos * os, static_cast<float>(outl_dot), acc * xs);
}

// Multi-token shared-row Stage-2 AVX2 kernel: loads & unpacks h2_q/h2_sm/h2_out_w ONCE for all
// `c` tokens sharing `row` -> 0.0f bit-exact vs scalar!
__attribute__((noinline, target("avx2,fma,f16c")))
void stage2_multi_row_avx2(const uint8_t* h2_q,
                           const uint16_t* h2_sm,
                           const int8_t* h2_out_w,
                           const float* h2_out_scale,
                           uint32_t row,
                           uint32_t ng,
                           uint32_t hq,
                           uint32_t top_outl,
                           uint32_t H_pad,
                           const int8_t* sx_xq,
                           const float* sx_xg,
                           const float* sx_xs,
                           const int16_t* sx_xo,
                           const float* sx_xos,
                           const uint8_t* toks,
                           uint32_t c,
                           float* out_scores) noexcept {
  const __m256i m3 = _mm256_set1_epi8(3);
  const __m256i ones = _mm256_set1_epi16(1);
  const uint8_t* p = h2_q + static_cast<size_t>(row) * hq;
  const uint16_t* sm = h2_sm + static_cast<size_t>(row) * (2u * ng);
  float acc[kTwoLevelMaxM] = {};
  for (uint32_t g = 0u; g < ng; ++g) {
    const __m256i w =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + static_cast<size_t>(g) * 32u));
    const __m256i w0 = _mm256_and_si256(w, m3);
    const __m256i w1 = _mm256_and_si256(_mm256_srli_epi16(w, 2), m3);
    const __m256i w2 = _mm256_and_si256(_mm256_srli_epi16(w, 4), m3);
    const __m256i w3 = _mm256_and_si256(_mm256_srli_epi16(w, 6), m3);
    const float sc = _cvtsh_ss(sm[g]);
    const float mn = _cvtsh_ss(sm[ng + g]);
    for (uint32_t j = 0u; j < c; ++j) {
      const uint32_t t = toks[j];
      const int8_t* xx = sx_xq + static_cast<size_t>(t) * H_pad + static_cast<size_t>(g) * 128u;
      __m256i td = _mm256_maddubs_epi16(w0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xx)));
      td = _mm256_add_epi16(
          td, _mm256_maddubs_epi16(w1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xx + 32))));
      td = _mm256_add_epi16(
          td, _mm256_maddubs_epi16(w2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xx + 64))));
      td = _mm256_add_epi16(
          td, _mm256_maddubs_epi16(w3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xx + 96))));
      const int32_t dot_g = hsum_epi32_avx2(_mm256_madd_epi16(td, ones));
      const float xg_val = sx_xg[static_cast<size_t>(t) * ng + g];
      acc[j] = std::fma(sc, static_cast<float>(dot_g), std::fma(mn, xg_val, acc[j]));
    }
  }
  const float os = (top_outl > 0u) ? h2_out_scale[row] : 0.0f;
  const int8_t* ow = (top_outl > 0u) ? (h2_out_w + static_cast<size_t>(row) * top_outl) : nullptr;
  __m256i ow0 = _mm256_setzero_si256();
  __m256i ow1 = _mm256_setzero_si256();
  if (top_outl >= 16u) {
    ow0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ow)));
  }
  if (top_outl >= 32u) {
    ow1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ow + 16)));
  }
  for (uint32_t j = 0u; j < c; ++j) {
    const uint32_t t = toks[j];
    int32_t outl_dot = 0;
    if (top_outl > 0u) {
      const int16_t* xo = sx_xo + static_cast<size_t>(t) * 32u;
      uint32_t k = 0u;
      __m256i io = _mm256_setzero_si256();
      if (top_outl >= 16u) {
        io = _mm256_madd_epi16(ow0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo)));
        k = 16u;
      }
      if (top_outl >= 32u) {
        io = _mm256_add_epi32(
            io, _mm256_madd_epi16(ow1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo + 16))));
        k = 32u;
      }
      outl_dot = hsum_epi32_avx2(io);
      for (; k < top_outl; ++k) {
        outl_dot += static_cast<int32_t>(ow[k]) * static_cast<int32_t>(xo[k]);
      }
    }
    out_scores[j] = std::fma(sx_xos[t] * os, static_cast<float>(outl_dot), acc[j] * sx_xs[t]);
  }
}

#if defined(ARCJET_TWO_LEVEL_HAS_AVXVNNI_TARGET)
__attribute__((target("avx2,avxvnni,fma,f16c")))
inline int32_t hsum_epi32_avxvnni(__m256i v) noexcept {
  __m128i lo = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
  lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0x4E));
  lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0xB1));
  return _mm_cvtsi128_si32(lo);
}

// Hardware AVX-VNNI (`vpdpbusd`) Stage-2 single-row kernel (bit-exact `0.0f` diff vs scalar!).
__attribute__((noinline, target("avx2,avxvnni,fma,f16c")))
float stage2_one_row_avxvnni(const uint8_t* h2_q,
                             const uint16_t* h2_sm,
                             const int8_t* h2_out_w,
                             const float* h2_out_scale,
                             uint32_t row,
                             uint32_t ng,
                             uint32_t hq,
                             uint32_t top_outl,
                             const int8_t* xq,
                             const float* xg,
                             float xs,
                             const int16_t* xo,
                             float xos) noexcept {
  const __m256i m3 = _mm256_set1_epi8(3);
  const uint8_t* p = h2_q + static_cast<size_t>(row) * hq;
  const uint16_t* sm = h2_sm + static_cast<size_t>(row) * (2u * ng);
  float acc = 0.0f;
  for (uint32_t g = 0u; g < ng; ++g) {
    const __m256i w =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + static_cast<size_t>(g) * 32u));
    const int8_t* xx = xq + static_cast<size_t>(g) * 128u;
    __m256i vdot0 = _mm256_dpbusd_avx_epi32(
        _mm256_setzero_si256(), _mm256_and_si256(w, m3),
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xx)));
    __m256i vdot1 = _mm256_dpbusd_avx_epi32(
        _mm256_setzero_si256(), _mm256_and_si256(_mm256_srli_epi16(w, 2), m3),
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xx + 32)));
    vdot0 = _mm256_dpbusd_avx_epi32(
        vdot0, _mm256_and_si256(_mm256_srli_epi16(w, 4), m3),
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xx + 64)));
    vdot1 = _mm256_dpbusd_avx_epi32(
        vdot1, _mm256_and_si256(_mm256_srli_epi16(w, 6), m3),
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xx + 96)));
    const int32_t dot_g = hsum_epi32_avxvnni(_mm256_add_epi32(vdot0, vdot1));
    const float sc = _cvtsh_ss(sm[g]);
    const float mn = _cvtsh_ss(sm[ng + g]);
    acc = std::fma(sc, static_cast<float>(dot_g), std::fma(mn, xg[g], acc));
  }
  int32_t outl_dot = 0;
  if (top_outl > 0u) {
    const int8_t* ow = h2_out_w + static_cast<size_t>(row) * top_outl;
    uint32_t k = 0u;
    __m256i io = _mm256_setzero_si256();
    for (; k + 16u <= top_outl; k += 16u) {
      io = _mm256_add_epi32(
          io, _mm256_madd_epi16(
                  _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ow + k))),
                  _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo + k))));
    }
    outl_dot = hsum_epi32_avxvnni(io);
    for (; k < top_outl; ++k) {
      outl_dot += static_cast<int32_t>(ow[k]) * static_cast<int32_t>(xo[k]);
    }
  }
  const float os = (top_outl > 0u) ? h2_out_scale[row] : 0.0f;
  return std::fma(xos * os, static_cast<float>(outl_dot), acc * xs);
}

// Hardware AVX-VNNI (`vpdpbusd`) multi-token shared-row Stage-2 kernel (0.0f bit-exact!).
__attribute__((noinline, target("avx2,avxvnni,fma,f16c")))
void stage2_multi_row_avxvnni(const uint8_t* h2_q,
                              const uint16_t* h2_sm,
                              const int8_t* h2_out_w,
                              const float* h2_out_scale,
                              uint32_t row,
                              uint32_t ng,
                              uint32_t hq,
                              uint32_t top_outl,
                              uint32_t H_pad,
                              const int8_t* sx_xq,
                              const float* sx_xg,
                              const float* sx_xs,
                              const int16_t* sx_xo,
                              const float* sx_xos,
                              const uint8_t* toks,
                              uint32_t c,
                              float* out_scores) noexcept {
  const __m256i m3 = _mm256_set1_epi8(3);
  const uint8_t* p = h2_q + static_cast<size_t>(row) * hq;
  const uint16_t* sm = h2_sm + static_cast<size_t>(row) * (2u * ng);
  float acc[kTwoLevelMaxM] = {};
  for (uint32_t g = 0u; g < ng; ++g) {
    const __m256i w =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + static_cast<size_t>(g) * 32u));
    const __m256i w0 = _mm256_and_si256(w, m3);
    const __m256i w1 = _mm256_and_si256(_mm256_srli_epi16(w, 2), m3);
    const __m256i w2 = _mm256_and_si256(_mm256_srli_epi16(w, 4), m3);
    const __m256i w3 = _mm256_and_si256(_mm256_srli_epi16(w, 6), m3);
    const float sc = _cvtsh_ss(sm[g]);
    const float mn = _cvtsh_ss(sm[ng + g]);
    for (uint32_t j = 0u; j < c; ++j) {
      const uint32_t t = toks[j];
      const int8_t* xx = sx_xq + static_cast<size_t>(t) * H_pad + static_cast<size_t>(g) * 128u;
      __m256i vdot0 = _mm256_dpbusd_avx_epi32(
          _mm256_setzero_si256(), w0,
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xx)));
      __m256i vdot1 = _mm256_dpbusd_avx_epi32(
          _mm256_setzero_si256(), w1,
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xx + 32)));
      vdot0 = _mm256_dpbusd_avx_epi32(
          vdot0, w2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xx + 64)));
      vdot1 = _mm256_dpbusd_avx_epi32(
          vdot1, w3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xx + 96)));
      const int32_t dot_g = hsum_epi32_avxvnni(_mm256_add_epi32(vdot0, vdot1));
      const float xg_val = sx_xg[static_cast<size_t>(t) * ng + g];
      acc[j] = std::fma(sc, static_cast<float>(dot_g), std::fma(mn, xg_val, acc[j]));
    }
  }
  const float os = (top_outl > 0u) ? h2_out_scale[row] : 0.0f;
  const int8_t* ow = (top_outl > 0u) ? (h2_out_w + static_cast<size_t>(row) * top_outl) : nullptr;
  __m256i ow0 = _mm256_setzero_si256();
  __m256i ow1 = _mm256_setzero_si256();
  if (top_outl >= 16u) {
    ow0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ow)));
  }
  if (top_outl >= 32u) {
    ow1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ow + 16)));
  }
  for (uint32_t j = 0u; j < c; ++j) {
    const uint32_t t = toks[j];
    int32_t outl_dot = 0;
    if (top_outl > 0u) {
      const int16_t* xo = sx_xo + static_cast<size_t>(t) * 32u;
      uint32_t k = 0u;
      __m256i io = _mm256_setzero_si256();
      if (top_outl >= 16u) {
        io = _mm256_madd_epi16(ow0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo)));
        k = 16u;
      }
      if (top_outl >= 32u) {
        io = _mm256_add_epi32(
            io, _mm256_madd_epi16(ow1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo + 16))));
        k = 32u;
      }
      outl_dot = hsum_epi32_avxvnni(io);
      for (; k < top_outl; ++k) {
        outl_dot += static_cast<int32_t>(ow[k]) * static_cast<int32_t>(xo[k]);
      }
    }
    out_scores[j] = std::fma(sx_xos[t] * os, static_cast<float>(outl_dot), acc[j] * sx_xs[t]);
  }
}
#endif  // defined(ARCJET_TWO_LEVEL_HAS_AVXVNNI_TARGET)

// Bit-exact AVX2 + FMA + F16C multi-token Stage-3 exact W8_XE dot product!
// Uses pre-transposed `x_trans_ptrs` (`[kb][4][8]`) and hardware `_cvtsh_ss` + software prefetching,
// reusing dequantized weights `w0..w3` across ALL `c` tokens sharing `row` (0.0f diff vs scalar!).
__attribute__((target("avx2,fma,f16c")))
void exact_w8_xe_row_dots_avx2(const uint8_t* w8_data,
                               const float* const* x_raw_ptrs,
                               const float* const* x_trans_ptrs,
                               uint32_t c,
                               uint32_t row,
                               uint32_t V,
                               uint32_t H,
                               uint32_t gs_shift,
                               float* out_dots) noexcept {
  const uint32_t gs = 32u << gs_shift;
  const uint32_t nb_cnt = (V + 7u) >> 3;
  const uint32_t nb = row >> 3;
  const uint32_t lane = row & 7u;
  const uint32_t k_pad = (H + gs - 1u) & ~(gs - 1u);
  const uint32_t kb32 = k_pad >> 5;
  const uint32_t num_kg = kb32 >> gs_shift;

  const auto* p1_nb =
      reinterpret_cast<const uint32_t*>(w8_data) + static_cast<size_t>(nb) * kb32 * 64u;
  const auto* p2_nb =
      reinterpret_cast<const uint16_t*>(w8_data + static_cast<size_t>(nb_cnt) * kb32 * 256u) +
      static_cast<size_t>(nb) * num_kg * 8u + lane;

  float acc[kTwoLevelMaxM] = {};
  const uint32_t full_kb32 = H >> 5;
  for (uint32_t kb = 0u; kb < full_kb32; ++kb) {
    if (kb + 2u < full_kb32) {
      const uint32_t* pf = p1_nb + static_cast<size_t>(kb + 2u) * 64u + lane;
      _mm_prefetch(reinterpret_cast<const char*>(pf + 0u), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(pf + 16u), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(pf + 32u), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(pf + 48u), _MM_HINT_T0);
    }
    const float sc = _cvtsh_ss(p2_nb[(kb >> gs_shift) * 8u]);
    const uint32_t* p1_kb = p1_nb + static_cast<size_t>(kb) * 64u + lane;
    const __m256i wv = _mm256_setr_epi32(
        static_cast<int>(p1_kb[0u]), static_cast<int>(p1_kb[8u]),
        static_cast<int>(p1_kb[16u]), static_cast<int>(p1_kb[24u]),
        static_cast<int>(p1_kb[32u]), static_cast<int>(p1_kb[40u]),
        static_cast<int>(p1_kb[48u]), static_cast<int>(p1_kb[56u]));
    const __m256 w0 = _mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(wv, 24), 24));
    const __m256 w1 = _mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(wv, 16), 24));
    const __m256 w2 = _mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(wv, 8), 24));
    const __m256 w3 = _mm256_cvtepi32_ps(_mm256_srai_epi32(wv, 24));
    const size_t xoff = static_cast<size_t>(kb) * 32u;
    alignas(32) float d8[8];
    for (uint32_t j = 0u; j < c; ++j) {
      const float* xt = x_trans_ptrs[j] + xoff;
      __m256 d = _mm256_mul_ps(w0, _mm256_loadu_ps(xt + 0u));
      d = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xt + 8u), d);
      d = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xt + 16u), d);
      d = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xt + 24u), d);
      _mm256_store_ps(d8, d);
      const float s =
          ((((((d8[0] + d8[1]) + d8[2]) + d8[3]) + d8[4]) + d8[5]) + d8[6]) + d8[7];
      acc[j] = std::fma(sc, s, acc[j]);
    }
  }
  if ((H & 31u) != 0u) {
    const uint32_t kb = full_kb32;
    const float sc = _cvtsh_ss(p2_nb[(kb >> gs_shift) * 8u]);
    float s[kTwoLevelMaxM] = {};
    const uint32_t* p1_kb = p1_nb + static_cast<size_t>(kb) * 64u + lane;
    for (uint32_t u = 0u; u < 8u; ++u) {
      const uint32_t w = p1_kb[u * 8u];
      const uint32_t k0 = kb * 32u + u * 4u;
      for (uint32_t b = 0u; b < 4u; ++b) {
        if (k0 + b < H) {
          const float wb = static_cast<float>(static_cast<int8_t>((w >> (b * 8u)) & 0xFFu));
          for (uint32_t j = 0u; j < c; ++j) {
            s[j] = std::fma(wb, x_raw_ptrs[j][k0 + b], s[j]);
          }
        }
      }
    }
    for (uint32_t j = 0u; j < c; ++j) {
      acc[j] = std::fma(sc, s[j], acc[j]);
    }
  }
  for (uint32_t j = 0u; j < c; ++j) out_dots[j] = acc[j];
}

// Hardware F16C + software-prefetched shared-row Stage-3 exact W4_XE dot (0.0f bit-exact!).
__attribute__((target("avx2,fma,f16c")))
void exact_w4_xe_row_dots_avx2(const uint8_t* w4_data,
                               const float* const* x_ptrs,
                               uint32_t c,
                               uint32_t row,
                               uint32_t V,
                               uint32_t H,
                               uint32_t gs_shift,
                               bool has_zp,
                               float* out_dots) noexcept {
  const uint32_t gs = 32u << gs_shift;
  const uint32_t nb_cnt = (V + 7u) >> 3;
  const uint32_t nb = row >> 3;
  const uint32_t lane = row & 7u;
  const uint32_t k_pad = (H + gs - 1u) & ~(gs - 1u);
  const uint32_t kb32 = k_pad >> 5;
  const uint32_t num_kg = kb32 >> gs_shift;
  const size_t p1_bytes = static_cast<size_t>(nb_cnt) * kb32 * 128u;
  const size_t p2_bytes = static_cast<size_t>(nb_cnt) * num_kg * 16u;

  const auto* p1_nb =
      reinterpret_cast<const uint32_t*>(w4_data) + static_cast<size_t>(nb) * kb32 * 32u;
  const auto* p2_nb =
      reinterpret_cast<const uint16_t*>(w4_data + p1_bytes) + static_cast<size_t>(nb) * num_kg * 8u +
      lane;
  const auto* p3_nb = reinterpret_cast<const uint16_t*>(w4_data + p1_bytes + p2_bytes) +
                      static_cast<size_t>(nb) * num_kg * 8u + lane;

  float acc[kTwoLevelMaxM] = {};
  for (uint32_t kb = 0u; kb < kb32; ++kb) {
    if (kb + 2u < kb32) {
      const uint32_t* pf = p1_nb + static_cast<size_t>(kb + 2u) * 32u + lane;
      _mm_prefetch(reinterpret_cast<const char*>(pf + 0u), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(pf + 16u), _MM_HINT_T0);
    }
    const uint32_t kg = kb >> gs_shift;
    const float sc = _cvtsh_ss(p2_nb[kg * 8u]);
    const float zp = has_zp ? _cvtsh_ss(p3_nb[kg * 8u]) : 0.0f;
    float qx[kTwoLevelMaxM] = {};
    float sx[kTwoLevelMaxM] = {};
    const uint32_t* p1_kb = p1_nb + static_cast<size_t>(kb) * 32u + lane;
    for (uint32_t u = 0u; u < 4u; ++u) {
      const uint32_t w = p1_kb[u * 8u];
      const uint32_t k0 = kb * 32u + u * 8u;
      for (uint32_t nib = 0u; nib < 8u; ++nib) {
        const uint32_t k = k0 + nib;
        if (k < H) {
          const float q = static_cast<float>((w >> (nib * 4u)) & 0xFu);
          for (uint32_t j = 0u; j < c; ++j) {
            const float xv = x_ptrs[j][k];
            qx[j] = std::fma(q, xv, qx[j]);
            sx[j] += xv;
          }
        }
      }
    }
    if (has_zp) {
      for (uint32_t j = 0u; j < c; ++j) {
        acc[j] = std::fma(sc, qx[j], std::fma(-zp, sx[j], acc[j]));
      }
    } else {
      for (uint32_t j = 0u; j < c; ++j) {
        acc[j] = std::fma(sc, std::fma(-8.0f, sx[j], qx[j]), acc[j]);
      }
    }
  }
  for (uint32_t j = 0u; j < c; ++j) out_dots[j] = acc[j];
}

__attribute__((target("avx2,fma,f16c")))
inline void prefetch_exact_xe_row_head(const uint8_t* src_data,
                                       ArcjetDType dtype,
                                       uint32_t row,
                                       uint32_t V,
                                       uint32_t H,
                                       uint32_t gs_shift) noexcept {
  const uint32_t gs = 32u << gs_shift;
  const uint32_t nb_cnt = (V + 7u) >> 3;
  const uint32_t nb = row >> 3;
  const uint32_t lane = row & 7u;
  const uint32_t k_pad = (H + gs - 1u) & ~(gs - 1u);
  const uint32_t kb32 = k_pad >> 5;
  const uint32_t num_kg = kb32 >> gs_shift;
  if (dtype == ArcjetDType::W4_XE) {
    const auto* p1_nb =
        reinterpret_cast<const uint32_t*>(src_data) + static_cast<size_t>(nb) * kb32 * 32u + lane;
    const auto* p2_nb = reinterpret_cast<const uint16_t*>(src_data + static_cast<size_t>(nb_cnt) *
                                                                         kb32 * 128u) +
                        static_cast<size_t>(nb) * num_kg * 8u + lane;
    _mm_prefetch(reinterpret_cast<const char*>(p1_nb + 0u), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(p1_nb + 16u), _MM_HINT_T0);
    if (kb32 > 1u) {
      _mm_prefetch(reinterpret_cast<const char*>(p1_nb + 32u), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(p1_nb + 48u), _MM_HINT_T0);
    }
    _mm_prefetch(reinterpret_cast<const char*>(p2_nb), _MM_HINT_T0);
  } else {
    const auto* p1_nb =
        reinterpret_cast<const uint32_t*>(src_data) + static_cast<size_t>(nb) * kb32 * 64u + lane;
    const auto* p2_nb = reinterpret_cast<const uint16_t*>(src_data + static_cast<size_t>(nb_cnt) *
                                                                         kb32 * 256u) +
                        static_cast<size_t>(nb) * num_kg * 8u + lane;
    _mm_prefetch(reinterpret_cast<const char*>(p1_nb + 0u), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(p1_nb + 16u), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(p1_nb + 32u), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(p1_nb + 48u), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(p2_nb), _MM_HINT_T0);
  }
}

#endif  // defined(__x86_64__) || defined(_M_X64)

// ----------------------------------------------------------------------------
// GPU Device Arena & Scratch Layout Computation (Overflow-Safe, <= 2 GiB cap)
// ----------------------------------------------------------------------------
struct TwoLevelDeviceLayout {
  uint64_t off_h1_bits = 0ULL, bytes_h1_bits = 0ULL;
  uint64_t off_h1_out = 0ULL, bytes_h1_out = 0ULL;
  uint64_t off_h1_alpha = 0ULL, bytes_h1_alpha = 0ULL;
  uint64_t off_h2_q = 0ULL, bytes_h2_q = 0ULL;
  uint64_t off_h2_sm = 0ULL, bytes_h2_sm = 0ULL;
  uint64_t off_h2_out_w = 0ULL, bytes_h2_out_w = 0ULL;
  uint64_t off_h2_out_scale = 0ULL, bytes_h2_out_scale = 0ULL;
  uint64_t off_ocols = 0ULL, bytes_ocols = 0ULL;
  uint64_t off_subset = 0ULL, bytes_subset = 0ULL;
  uint64_t total_bytes = 0ULL;
};

bool compute_two_level_device_layout(const TwoLevelHeadPackedHost& packed,
                                     TwoLevelDeviceLayout& lay) noexcept {
  if (packed.V == 0u || packed.H == 0u || packed.H_pad == 0u || packed.num_groups_128 == 0u ||
      packed.top_outl > kTwoLevelMaxOutliers) {
    return false;
  }
  if (packed.h1_gpu_bits.empty() || packed.h1_out_masks.size() != packed.V ||
      packed.h1_alpha.size() != packed.V || packed.h2_q.empty() || packed.h2_sm.empty() ||
      packed.h2_out_scale.size() != packed.V) {
    return false;
  }
  if (packed.top_outl > 0u &&
      (packed.outlier_cols.size() != packed.top_outl ||
       packed.h2_out_w.size() != static_cast<size_t>(packed.V) * packed.top_outl)) {
    return false;
  }
  if (!packed.subset_ids.empty() && packed.subset_ids.size() != packed.V) {
    return false;
  }

  if (!checked_mul(packed.h1_gpu_bits.size(), sizeof(uint32_t), lay.bytes_h1_bits) ||
      !checked_mul(packed.h1_out_masks.size(), sizeof(uint32_t), lay.bytes_h1_out) ||
      !checked_mul(packed.h1_alpha.size(), sizeof(float), lay.bytes_h1_alpha) ||
      !checked_mul(packed.h2_q.size(), sizeof(uint8_t), lay.bytes_h2_q) ||
      !checked_mul(packed.h2_sm.size(), sizeof(uint16_t), lay.bytes_h2_sm) ||
      !checked_mul(packed.h2_out_w.size(), sizeof(int8_t), lay.bytes_h2_out_w) ||
      !checked_mul(packed.h2_out_scale.size(), sizeof(float), lay.bytes_h2_out_scale) ||
      !checked_mul(packed.outlier_cols.size(), sizeof(uint32_t), lay.bytes_ocols) ||
      !checked_mul(packed.subset_ids.size(), sizeof(uint32_t), lay.bytes_subset)) {
    return false;
  }

  uint64_t cur = 0ULL;
  lay.off_h1_bits = cur;
  if (!checked_align(cur, lay.bytes_h1_bits, 256ULL)) return false;
  lay.off_h1_out = cur;
  if (!checked_align(cur, lay.bytes_h1_out, 256ULL)) return false;
  lay.off_h1_alpha = cur;
  if (!checked_align(cur, lay.bytes_h1_alpha, 256ULL)) return false;
  lay.off_h2_q = cur;
  if (!checked_align(cur, lay.bytes_h2_q, 256ULL)) return false;
  lay.off_h2_sm = cur;
  if (!checked_align(cur, lay.bytes_h2_sm, 256ULL)) return false;
  lay.off_h2_out_w = cur;
  if (lay.bytes_h2_out_w > 0ULL && !checked_align(cur, lay.bytes_h2_out_w, 256ULL)) return false;
  lay.off_h2_out_scale = cur;
  if (!checked_align(cur, lay.bytes_h2_out_scale, 256ULL)) return false;
  lay.off_ocols = cur;
  if (lay.bytes_ocols > 0ULL && !checked_align(cur, lay.bytes_ocols, 256ULL)) return false;
  lay.off_subset = cur;
  if (lay.bytes_subset > 0ULL && !checked_align(cur, lay.bytes_subset, 256ULL)) return false;

  if (cur > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) return false;
  if (!runtime::validate_arena_request_bytes(cur).ok()) return false;
  lay.total_bytes = cur;
  return true;
}

struct TwoLevelGpuScratchLayout {
  uint64_t off_x_q = 0ULL, off_x_s = 0ULL, off_x_g = 0ULL, off_x_o = 0ULL, off_x_os = 0ULL;
  uint64_t off_lut_i16 = 0ULL, off_out_lut = 0ULL;
  uint64_t off_s1_scores = 0ULL, off_s1_minmax = 0ULL, off_s1_hist = 0ULL;
  uint64_t off_s1_cut_bin = 0ULL, off_s1_eq_budget = 0ULL, off_s1_eq_used = 0ULL;
  uint64_t off_s1_cand_ids = 0ULL, off_s1_count = 0ULL, off_s2_scores = 0ULL;
  uint64_t off_topk_val = 0ULL, off_topk_id = 0ULL;
  uint64_t off_cand_ids = 0ULL, off_cand_logits = 0ULL;
  uint64_t total_bytes = 0ULL;
};

bool compute_two_level_gpu_scratch_layout(uint32_t V,
                                          uint32_t H,
                                          uint32_t max_m,
                                          uint32_t max_k1_cap,
                                          uint32_t max_k2,
                                          TwoLevelGpuScratchLayout& lay) noexcept {
  if (V == 0u || H == 0u || max_m == 0u || max_m > kTwoLevelGpuMaxM || max_k1_cap == 0u ||
      max_k2 == 0u || max_k2 > kTwoLevelMaxK2) {
    return false;
  }
  const uint64_t h_pad = (static_cast<uint64_t>(H) + 127ULL) & ~127ULL;
  const uint64_t ng = h_pad >> 7;
  const uint64_t ngrp4 = h_pad >> 2;

  uint64_t b_xq = 0ULL, b_xs = 0ULL, b_xg = 0ULL, b_xo = 0ULL;
  uint64_t b_lut = 0ULL, b_olut = 0ULL, b_s1 = 0ULL, b_mm = 0ULL, b_hist = 0ULL;
  uint64_t b_m_u32 = 0ULL, b_cand = 0ULL, b_topk = 0ULL, b_k2_out = 0ULL;

  if (!checked_mul(max_m, h_pad, b_xq) ||
      !checked_mul(max_m, sizeof(float), b_xs) ||
      !checked_mul(max_m, ng, b_xg) || !checked_mul(b_xg, sizeof(float), b_xg) ||
      !checked_mul(max_m, 32ULL * sizeof(int16_t), b_xo) ||
      !checked_mul(max_m, ngrp4, b_lut) || !checked_mul(b_lut, 16ULL * sizeof(int16_t), b_lut) ||
      !checked_mul(max_m, 128ULL * sizeof(float), b_olut) ||
      !checked_mul(max_m, V, b_s1) || !checked_mul(b_s1, sizeof(float), b_s1) ||
      !checked_mul(max_m, 2ULL * sizeof(uint32_t), b_mm) ||
      !checked_mul(max_m, static_cast<uint64_t>(kTwoLevelHistBins) * sizeof(uint32_t), b_hist) ||
      !checked_mul(max_m, sizeof(uint32_t), b_m_u32) ||
      !checked_mul(max_m, max_k1_cap, b_cand) || !checked_mul(b_cand, sizeof(uint32_t), b_cand) ||
      !checked_mul(max_m, static_cast<uint64_t>(kTwoLevelTopKGroups) * max_k2, b_topk) ||
      !checked_mul(b_topk, sizeof(float), b_topk) ||
      !checked_mul(max_m, max_k2, b_k2_out) ||
      !checked_mul(b_k2_out, sizeof(uint32_t), b_k2_out)) {
    return false;
  }

  uint64_t cur = 0ULL;
  lay.off_x_q = cur;          if (!checked_align(cur, b_xq, 64ULL)) return false;
  lay.off_x_s = cur;          if (!checked_align(cur, b_xs, 64ULL)) return false;
  lay.off_x_g = cur;          if (!checked_align(cur, b_xg, 64ULL)) return false;
  lay.off_x_o = cur;          if (!checked_align(cur, b_xo, 64ULL)) return false;
  lay.off_x_os = cur;         if (!checked_align(cur, b_xs, 64ULL)) return false;
  lay.off_lut_i16 = cur;      if (!checked_align(cur, b_lut, 64ULL)) return false;
  lay.off_out_lut = cur;      if (!checked_align(cur, b_olut, 64ULL)) return false;
  lay.off_s1_scores = cur;    if (!checked_align(cur, b_s1, 64ULL)) return false;
  lay.off_s1_minmax = cur;    if (!checked_align(cur, b_mm, 64ULL)) return false;
  lay.off_s1_hist = cur;      if (!checked_align(cur, b_hist, 64ULL)) return false;
  lay.off_s1_cut_bin = cur;   if (!checked_align(cur, b_m_u32, 64ULL)) return false;
  lay.off_s1_eq_budget = cur; if (!checked_align(cur, b_m_u32, 64ULL)) return false;
  lay.off_s1_eq_used = cur;   if (!checked_align(cur, b_m_u32, 64ULL)) return false;
  lay.off_s1_cand_ids = cur;  if (!checked_align(cur, b_cand, 64ULL)) return false;
  lay.off_s1_count = cur;     if (!checked_align(cur, b_m_u32, 64ULL)) return false;
  lay.off_s2_scores = cur;    if (!checked_align(cur, b_cand, 64ULL)) return false;
  lay.off_topk_val = cur;     if (!checked_align(cur, b_topk, 64ULL)) return false;
  lay.off_topk_id = cur;      if (!checked_align(cur, b_topk, 64ULL)) return false;
  lay.off_cand_ids = cur;     if (!checked_align(cur, b_k2_out, 64ULL)) return false;
  lay.off_cand_logits = cur;  if (!checked_align(cur, b_k2_out, 64ULL)) return false;

  if (cur > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) return false;
  if (!runtime::validate_arena_request_bytes(cur).ok()) return false;
  lay.total_bytes = cur;
  return true;
}

}  // namespace

// ============================================================================
// Public Env Selector, Ring-Core Detection & Empirical Calibration
// ============================================================================
TwoLevelHeadBackend lm_head_two_level_backend(TwoLevelHeadBackend default_backend) noexcept {
  const char* v = std::getenv("ARCJET_LM_HEAD_2LVL");
  if (v == nullptr || v[0] == '\0') return default_backend;
  if (iequals_ascii(v, "0") || iequals_ascii(v, "false") || iequals_ascii(v, "off") ||
      iequals_ascii(v, "disabled")) {
    return TwoLevelHeadBackend::Disabled;
  }
  if (iequals_ascii(v, "1") || iequals_ascii(v, "true") || iequals_ascii(v, "on") ||
      iequals_ascii(v, "auto")) {
    return TwoLevelHeadBackend::Auto;
  }
  if (iequals_ascii(v, "cpu") || iequals_ascii(v, "cpu_tmac") || iequals_ascii(v, "tmac")) {
    return TwoLevelHeadBackend::CpuTmac;
  }
  if (iequals_ascii(v, "gpu") || iequals_ascii(v, "gpu_xe") || iequals_ascii(v, "xe")) {
    return TwoLevelHeadBackend::GpuXe;
  }
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr,
                 "[arcjet] warning: unrecognized ARCJET_LM_HEAD_2LVL='%s' "
                 "(expected 1/auto/cpu/gpu/0); using default\n",
                 v);
  }
  return default_backend;
}

TwoLevelHeadBackend resolve_two_level_backend(TwoLevelHeadBackend requested,
                                              bool cpu_ready,
                                              bool gpu_ready) noexcept {
  switch (requested) {
    case TwoLevelHeadBackend::Disabled:
      return TwoLevelHeadBackend::Disabled;
    case TwoLevelHeadBackend::CpuTmac:
      return cpu_ready ? TwoLevelHeadBackend::CpuTmac : TwoLevelHeadBackend::Disabled;
    case TwoLevelHeadBackend::GpuXe:
      return gpu_ready ? TwoLevelHeadBackend::GpuXe : TwoLevelHeadBackend::Disabled;
    case TwoLevelHeadBackend::Auto:
      if (cpu_ready) return TwoLevelHeadBackend::CpuTmac;
      if (gpu_ready) return TwoLevelHeadBackend::GpuXe;
      return TwoLevelHeadBackend::Disabled;
  }
  return TwoLevelHeadBackend::Disabled;
}

bool two_level_head_host_has_avx2() noexcept { return host_has_avx2_fma_f16c(); }

TwoLevelHeadBackend plan_two_level_load_backend(TwoLevelHeadBackend requested,
                                                bool host_has_avx2,
                                                bool gpu_available) noexcept {
  switch (requested) {
    case TwoLevelHeadBackend::Disabled:
      return TwoLevelHeadBackend::Disabled;
    case TwoLevelHeadBackend::CpuTmac:
      return TwoLevelHeadBackend::CpuTmac;
    case TwoLevelHeadBackend::GpuXe:
      return TwoLevelHeadBackend::GpuXe;
    case TwoLevelHeadBackend::Auto:
      if (host_has_avx2 || !gpu_available) return TwoLevelHeadBackend::CpuTmac;
      return TwoLevelHeadBackend::GpuXe;
  }
  return TwoLevelHeadBackend::Disabled;
}

std::vector<int> select_ring_core_cpus(const std::vector<int>& p_cpus,
                                       const std::vector<int>& atom_cpus,
                                       const std::vector<int>& l3_shared_cpus) {
  std::vector<int> out = p_cpus;
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());

  if (out.empty() && !l3_shared_cpus.empty()) {
    // When hybrid PMU sysfs (/sys/devices/cpu_core/cpus) is absent, use cpu0's L3-shared ring
    // list directly so off-L3 SoC LPE cores (e.g. cpu14-15) are still strictly excluded!
    out = l3_shared_cpus;
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
  }

  if (!atom_cpus.empty()) {
    std::vector<int> atoms = atom_cpus;
    std::sort(atoms.begin(), atoms.end());
    atoms.erase(std::unique(atoms.begin(), atoms.end()), atoms.end());

    if (!l3_shared_cpus.empty()) {
      // Strictly keep ONLY atom E-cores that share the ring L3 cache with P-cores
      // (excludes L3-less SoC LPE cores such as cpu14-15 on Arrow Lake).
      std::vector<int> l3 = l3_shared_cpus;
      std::sort(l3.begin(), l3.end());
      for (int c : atoms) {
        if (std::binary_search(l3.begin(), l3.end(), c) &&
            !std::binary_search(out.begin(), out.end(), c)) {
          out.push_back(c);
        }
      }
    } else {
      // Container fallback when sysfs L3 topology is hidden: on Arrow Lake-H (6P + 8E + 2LPE
      // = 10 atom CPUs at 6..15), explicitly drop the trailing 2 SoC LPE cores (cpu14-15).
      const size_t keep_atoms =
          (out.size() == 6u && atoms.size() == 10u) ? 8u : atoms.size();
      for (size_t i = 0u; i < keep_atoms; ++i) {
        if (!std::binary_search(out.begin(), out.end(), atoms[i])) {
          out.push_back(atoms[i]);
        }
      }
    }
  }
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
}

std::vector<int> detect_ring_core_cpus() {
#if defined(__linux__)
  const auto p_cpus = parse_cpu_list_file("/sys/devices/cpu_core/cpus");
  const auto atom_cpus = parse_cpu_list_file("/sys/devices/cpu_atom/cpus");
  const int l3_probe_cpu = p_cpus.empty() ? 0 : p_cpus.front();
  const auto l3_shared = read_l3_shared_cpus(l3_probe_cpu);
  auto ring = select_ring_core_cpus(p_cpus, atom_cpus, l3_shared);
  if (!ring.empty()) return ring;
  const unsigned hw = std::thread::hardware_concurrency();
  const unsigned n = (hw > 0u) ? hw : 4u;
  std::vector<int> fallback;
  fallback.reserve(n);
  for (unsigned c = 0u; c < n; ++c) fallback.push_back(static_cast<int>(c));
  return fallback;
#else
  const unsigned hw = std::thread::hardware_concurrency();
  const unsigned n = std::min<unsigned>((hw > 0u) ? hw : 4u, 8u);
  std::vector<int> cpus;
  cpus.reserve(n);
  for (unsigned c = 0u; c < n; ++c) cpus.push_back(static_cast<int>(c));
  return cpus;
#endif
}

Result<std::vector<uint32_t>> calibrate_outlier_channels(const float* h_samples,
                                                         uint32_t num_samples,
                                                         uint32_t H,
                                                         uint32_t top_outl) {
  if (h_samples == nullptr || num_samples == 0u || H == 0u || top_outl > kTwoLevelMaxOutliers ||
      top_outl > H) {
    return Result<std::vector<uint32_t>>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "calibrate_outlier_channels: invalid sample pointer, dimensions, or top_outl");
  }
  if (top_outl == 0u) {
    return Result<std::vector<uint32_t>>::Ok({});
  }
  std::vector<double> sum_sq(H, 0.0);
  for (uint32_t s = 0u; s < num_samples; ++s) {
    const float* row = h_samples + static_cast<size_t>(s) * H;
    for (uint32_t c = 0u; c < H; ++c) {
      const double v = static_cast<double>(row[c]);
      if (std::isfinite(v)) sum_sq[c] += v * v;
    }
  }
  std::vector<uint32_t> ord(H);
  std::iota(ord.begin(), ord.end(), 0u);
  std::partial_sort(ord.begin(), ord.begin() + static_cast<std::ptrdiff_t>(top_outl), ord.end(),
                    [&](uint32_t a, uint32_t b) {
                      return (sum_sq[a] != sum_sq[b]) ? (sum_sq[a] > sum_sq[b]) : (a < b);
                    });
  ord.resize(top_outl);
  std::sort(ord.begin(), ord.end());
  return Result<std::vector<uint32_t>>::Ok(std::move(ord));
}

// ============================================================================
// TwoLevelScreenedHead::Impl (Zero-Allocation Steady-State CPU T-MAC Engine)
// ============================================================================
struct TwoLevelScreenedHead::Impl {
  // 128B-aligned (256B = 4 cachelines) per-worker Stage-1 state eliminates MESI & spatial-prefetcher
  // false sharing across Arrow Lake P-core (cpu0..5) and E-core (cpu6..13) clusters!
  struct alignas(128) WorkerS1State {
    float tmin[kTwoLevelMaxM] = {};
    float tmax[kTwoLevelMaxM] = {};
    uint32_t active = 0u;
    uint32_t pad[31] = {};
  };
  static_assert(sizeof(WorkerS1State) == 256u, "WorkerS1State must isolate worker cachelines");

  bool initialized = false;
  bool h1_built = false;
  TwoLevelHeadConfig cfg{};
  TwoLevelHeadPackedHost packed{};
  const uint8_t* src_data = nullptr;
  ArcjetDType src_dtype = ArcjetDType::W8_XE;
  uint32_t src_gs = 32u;
  uint32_t src_gs_shift = 0u;
  bool src_has_zp = false;
  uint64_t total_host_bytes = 0ULL;
  uint32_t s1_cand_cap = 0u;
  std::vector<uint8_t> is_outlier;  // [H]
  RingCorePool pool;
  mutable std::mutex run_mu;  // serializes shared persistent scratchpad across concurrent callers

  struct S3RowGroup {
    uint32_t row_id = 0u;
    uint32_t start = 0u;
    uint32_t count = 0u;
  };

  // Persistent pre-allocated CPU scratchpad (zero heap allocations during score_cpu_tmac!).
  mutable std::vector<int8_t> sx_xq;                        // [max_m, H_pad]
  mutable std::vector<float> sx_xs;                         // [max_m]
  mutable std::vector<float> sx_xn;                         // [max_m]
  mutable std::vector<float> sx_xg;                         // [max_m, NG]
  mutable std::vector<int16_t> sx_xo;                       // [max_m, 32]
  mutable std::vector<float> sx_xof;                        // [max_m, 32]
  mutable std::vector<float> sx_xos;                        // [max_m]
  mutable std::vector<int8_t> sx_luts;                      // [max_m, (H_pad / 4) * 32]
  mutable std::vector<float> sx_x_trans;                    // [max_m, H_pad] (Stage-3 W8_XE AVX2)
  mutable std::vector<float> s1_scores;                     // [max_m, V]
  mutable std::vector<uint32_t> s1_lhist;                   // [max_workers * max_m * 2048]
  mutable std::vector<WorkerS1State> s1_wstate;             // [max_workers] (256B/worker, 0 sharing)
  mutable std::vector<uint32_t> s1_cand_ids;                // [max_m, s1_cand_cap]
  mutable std::vector<uint32_t> s1_cand_counts;             // [max_m]
  mutable std::vector<float> s2_scores;                     // [max_m, s1_cand_cap]
  mutable std::vector<std::pair<float, uint32_t>> s2_pairs; // [max_m, s1_cand_cap]
  mutable std::vector<uint32_t> s3_row_ids;                 // [max_m, max_k2]
  mutable std::vector<uint32_t> s3_kk2;                     // [max_m]
  mutable std::vector<uint64_t> s3_keys;                    // [max_m * max_k2]
  mutable std::vector<S3RowGroup> s3_groups;                // [max_m * max_k2]
  mutable std::vector<TwoLevelHeadCandidate> s3_sorted;     // [max_m, max_k2]

  Result<void> build_common(const uint8_t* data,
                            ArcjetDType dtype,
                            uint16_t group_size,
                            bool has_zp,
                            const TwoLevelHeadConfig& c,
                            const uint32_t* outlier_cols,
                            uint32_t num_outlier_cols,
                            const float* channel_importance,
                            const uint32_t* subset_ids,
                            uint32_t num_subset_ids);

  Result<void> rebuild_tables_for_outliers(const std::vector<uint32_t>& ocols,
                                           bool force_scalar = false);

  void prep_tokens(const float* X,
                   uint32_t M,
                   bool use_avx2,
                   float out_lut[kTwoLevelMaxM][8][16],
                   float* hi_est_out = nullptr,
                   float* inv_est_out = nullptr) const noexcept;

  void run_stage1(const float* X,
                  uint32_t M,
                  bool use_avx2,
                  float out_lut[kTwoLevelMaxM][8][16],
                  float* scores_dst,
                  bool build_hist,
                  float hi_est[kTwoLevelMaxM],
                  float inv_est[kTwoLevelMaxM],
                  bool force_scalar = false) const noexcept;
};

Result<void> TwoLevelScreenedHead::Impl::build_common(const uint8_t* data,
                                                      ArcjetDType dtype,
                                                      uint16_t group_size,
                                                      bool has_zp,
                                                      const TwoLevelHeadConfig& c,
                                                      const uint32_t* outlier_cols,
                                                      uint32_t num_outlier_cols,
                                                      const float* channel_importance,
                                                      const uint32_t* subset_ids,
                                                      uint32_t num_subset_ids) {
  std::lock_guard<std::mutex> lk(run_mu);
  initialized = false;
  h1_built = false;
  if (data == nullptr || c.V == 0u || c.H == 0u || c.top_outl > kTwoLevelMaxOutliers ||
      c.top_outl > c.H || c.max_m == 0u || c.max_m > kTwoLevelMaxM || c.max_k2 == 0u ||
      c.max_k2 > kTwoLevelMaxK2) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "TwoLevelScreenedHead: invalid matrix pointer or config dimensions");
  }
  uint32_t gs = 0u, gs_shift = 0u;
  if (!validate_gs(group_size, gs, gs_shift)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "TwoLevelScreenedHead: group_size must be 32 or 128");
  }
  if (num_subset_ids != 0u && (subset_ids == nullptr || num_subset_ids != c.V)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "TwoLevelScreenedHead: subset_ids length must equal V");
  }
  if (num_outlier_cols != 0u && (outlier_cols == nullptr || num_outlier_cols != c.top_outl)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "TwoLevelScreenedHead: outlier_cols length must equal top_outl");
  }

  // Validate explicit outlier_cols if given (unique & < H).
  std::vector<uint32_t> chosen_outliers;
  if (num_outlier_cols > 0u) {
    chosen_outliers.assign(outlier_cols, outlier_cols + num_outlier_cols);
    std::sort(chosen_outliers.begin(), chosen_outliers.end());
    for (uint32_t i = 0u; i < num_outlier_cols; ++i) {
      if (chosen_outliers[i] >= c.H) {
        return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                                 "TwoLevelScreenedHead: outlier_col out of bounds");
      }
      if (i > 0u && chosen_outliers[i] == chosen_outliers[i - 1u]) {
        return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                                 "TwoLevelScreenedHead: duplicate outlier_col");
      }
    }
  }

  // Determine worker CPU pinning (6P+8E ring cores excluding LPE cores) before exact scratch budget.
  std::vector<int> cpus = detect_ring_core_cpus();
  if (c.num_threads > 0u && c.num_threads < cpus.size()) {
    cpus.resize(c.num_threads);
  }
  const uint64_t planned_nw = std::max<uint64_t>(1ULL, cpus.size());

  // Compute total host memory budget & enforce ADR-0003 >= 6 GiB headroom guard BEFORE allocating!
  const uint64_t v_pad64 = pad_rows_64(c.V);
  const uint64_t h_pad128 = pad_k_128(c.H);
  const uint64_t nb_cnt = (static_cast<uint64_t>(c.V) + 7ULL) >> 3;
  const uint64_t ng = h_pad128 >> 7;
  const uint64_t kb32 = h_pad128 >> 5;
  const uint64_t k1_cap =
      std::min<uint64_t>(c.V, std::max<uint64_t>(c.K1, 1ULL) + kTwoLevelS1Slack);

  uint64_t b_h1_cpu = 0ULL, b_h1_gpu = 0ULL, b_h1_meta = 0ULL;
  uint64_t b_h2_q = 0ULL, b_h2_sm = 0ULL, b_h2_ow = 0ULL, b_h2_os = 0ULL;
  uint64_t b_lhist = 0ULL, b_scratch = 0ULL, total_bytes = 0ULL;

  const uint64_t per_m_scratch =
      h_pad128 + h_pad128 * sizeof(float) + (h_pad128 >> 2) * 32ULL + ng * sizeof(float) +
      static_cast<uint64_t>(c.V) * sizeof(float) +
      k1_cap * (sizeof(uint32_t) + sizeof(float) + sizeof(std::pair<float, uint32_t>)) +
      static_cast<uint64_t>(c.max_k2) *
          (sizeof(uint32_t) + sizeof(uint64_t) + sizeof(S3RowGroup) +
           sizeof(TwoLevelHeadCandidate));

  if (!checked_mul(v_pad64 / kRowBlock, (h_pad128 >> 3) * kRowBlock, b_h1_cpu) ||
      !checked_mul(nb_cnt, kb32 * 8ULL * sizeof(uint32_t), b_h1_gpu) ||
      !checked_mul(c.V, sizeof(uint32_t) + sizeof(float), b_h1_meta) ||
      !checked_mul(c.V, h_pad128 >> 2, b_h2_q) ||
      !checked_mul(c.V, 2ULL * ng * sizeof(uint16_t), b_h2_sm) ||
      !checked_mul(c.V, c.top_outl, b_h2_ow) ||
      !checked_mul(c.V, sizeof(float), b_h2_os) ||
      !checked_mul(planned_nw,
                   static_cast<uint64_t>(c.max_m) * kTwoLevelHistBins * sizeof(uint32_t) +
                       sizeof(WorkerS1State),
                   b_lhist) ||
      !checked_mul(c.max_m, per_m_scratch, b_scratch)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "TwoLevelScreenedHead: host allocation size overflow");
  }
  if (!c.build_gpu_plane) b_h1_gpu = 0ULL;
  if (!checked_add(b_h1_cpu, b_h1_gpu, total_bytes) ||
      !checked_add(total_bytes, b_h1_meta, total_bytes) ||
      !checked_add(total_bytes, b_h2_q, total_bytes) ||
      !checked_add(total_bytes, b_h2_sm, total_bytes) ||
      !checked_add(total_bytes, b_h2_ow, total_bytes) ||
      !checked_add(total_bytes, b_h2_os, total_bytes) ||
      !checked_add(total_bytes, b_lhist, total_bytes) ||
      !checked_add(total_bytes, b_scratch, total_bytes)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "TwoLevelScreenedHead: host total byte overflow");
  }

  const uint64_t mem_avail = (c.mem_available_override_bytes > 0ULL)
                                 ? c.mem_available_override_bytes
                                 : runtime::query_host_mem_available_bytes();
  if (mem_avail != 0ULL) {
    auto hr = runtime::validate_mem_headroom(mem_avail, total_bytes, c.min_host_headroom_bytes);
    if (!hr.ok()) return hr;
  }

  pool.init(cpus);

  cfg = c;
  src_data = data;
  src_dtype = dtype;
  src_gs = gs;
  src_gs_shift = gs_shift;
  src_has_zp = has_zp;
  s1_cand_cap = static_cast<uint32_t>(k1_cap);
  total_host_bytes = total_bytes;

  packed = TwoLevelHeadPackedHost{};
  packed.V = c.V;
  packed.H = c.H;
  packed.H_pad = static_cast<uint32_t>(h_pad128);
  packed.num_groups_128 = static_cast<uint32_t>(ng);
  packed.top_outl = c.top_outl;
  if (num_subset_ids > 0u) {
    packed.subset_ids.assign(subset_ids, subset_ids + num_subset_ids);
  }

  // Choose default outlier channels when caller did not provide explicit indices.
  if (chosen_outliers.empty() && c.top_outl > 0u) {
    std::vector<double> col_score(c.H, 0.0);
    if (channel_importance != nullptr) {
      for (uint32_t k = 0u; k < c.H; ++k) {
        col_score[k] = std::fabs(static_cast<double>(channel_importance[k]));
      }
    } else {
      // Sample up to 256 rows evenly across V to score per-column weight RMS.
      const uint32_t sample_rows = std::min<uint32_t>(c.V, 256u);
      const uint32_t step = std::max<uint32_t>(1u, c.V / sample_rows);
      std::vector<float> tmp_row(c.H, 0.0f);
      for (uint32_t r = 0u; r < c.V; r += step) {
        if (dtype == ArcjetDType::W4_XE) {
          dequant_w4_xe_row(data, r, c.V, c.H, gs_shift, has_zp, tmp_row.data());
        } else {
          dequant_w8_xe_row(data, r, c.V, c.H, gs_shift, tmp_row.data());
        }
        for (uint32_t k = 0u; k < c.H; ++k) {
          const double v = static_cast<double>(tmp_row[k]);
          col_score[k] += v * v;
        }
      }
    }
    std::vector<uint32_t> ord(c.H);
    std::iota(ord.begin(), ord.end(), 0u);
    std::partial_sort(ord.begin(), ord.begin() + static_cast<std::ptrdiff_t>(c.top_outl), ord.end(),
                      [&](uint32_t a, uint32_t b) {
                        return (col_score[a] != col_score[b]) ? (col_score[a] > col_score[b])
                                                              : (a < b);
                      });
    chosen_outliers.assign(ord.begin(), ord.begin() + static_cast<std::ptrdiff_t>(c.top_outl));
    std::sort(chosen_outliers.begin(), chosen_outliers.end());
  }

  // Advise 2 MiB Transparent HugePages on borrowed exact Stage-3 weight matrix (`src_data`)
  // and allocate persistent Stage-1 / Stage-2 tables with THP backing BEFORE first-touch faults!
  {
    const uint64_t src_k_pad = (static_cast<uint64_t>(c.H) + gs - 1ULL) & ~(static_cast<uint64_t>(gs) - 1ULL);
    const uint64_t src_kb32 = src_k_pad >> 5;
    const uint64_t src_num_kg = src_kb32 >> gs_shift;
    uint64_t src_p1 = 0ULL, src_p2 = 0ULL, src_tot = 0ULL;
    const uint64_t p1_blk_bytes = (dtype == ArcjetDType::W4_XE) ? 128ULL : 256ULL;
    if (checked_mul(nb_cnt * src_kb32, p1_blk_bytes, src_p1) &&
        checked_mul(nb_cnt * src_num_kg, 16ULL, src_p2) &&
        checked_add(src_p1, src_p2, src_tot)) {
      if (dtype == ArcjetDType::W4_XE && has_zp) {
        (void)checked_add(src_tot, src_p2, src_tot);
      }
      advise_hugepage_range(data, static_cast<size_t>(src_tot));
    }
  }

  assign_hugepage_vec(packed.h1_lut_cpu, static_cast<size_t>(b_h1_cpu), static_cast<uint8_t>(0u));
  if (c.build_gpu_plane) {
    assign_hugepage_vec(packed.h1_gpu_bits, static_cast<size_t>(nb_cnt * kb32 * 8ULL), 0u);
  }
  assign_hugepage_vec(packed.h1_out_masks, c.V, 0u);
  assign_hugepage_vec(packed.h1_alpha, c.V, 0.0f);
  assign_hugepage_vec(packed.h2_q, static_cast<size_t>(b_h2_q), static_cast<uint8_t>(0u));
  assign_hugepage_vec(packed.h2_sm, static_cast<size_t>(c.V) * 2u * packed.num_groups_128,
                      static_cast<uint16_t>(0u));
  assign_hugepage_vec(packed.h2_out_w, static_cast<size_t>(c.V) * c.top_outl,
                      static_cast<int8_t>(0));
  assign_hugepage_vec(packed.h2_out_scale, c.V, 0.0f);

  // Allocate persistent CPU decode scratchpad (zero steady-state allocations!).
  const uint32_t nw = pool.size();
  const uint32_t max_m = c.max_m;
  sx_xq.assign(static_cast<size_t>(max_m) * packed.H_pad, 0);
  sx_xs.assign(max_m, 1.0f);
  sx_xn.assign(max_m, 0.0f);
  sx_xg.assign(static_cast<size_t>(max_m) * packed.num_groups_128, 0.0f);
  sx_xo.assign(static_cast<size_t>(max_m) * 32u, 0);
  sx_xof.assign(static_cast<size_t>(max_m) * 32u, 0.0f);
  sx_xos.assign(max_m, 1.0f);
  sx_luts.assign(static_cast<size_t>(max_m) * (packed.H_pad >> 2) * 32u, 0);
  sx_x_trans.assign(static_cast<size_t>(max_m) * packed.H_pad, 0.0f);
  assign_hugepage_vec(s1_scores, static_cast<size_t>(max_m) * c.V, 0.0f);
  s1_lhist.assign(static_cast<size_t>(nw) * max_m * kTwoLevelHistBins, 0u);
  s1_wstate.assign(nw, WorkerS1State{});
  s1_cand_ids.assign(static_cast<size_t>(max_m) * s1_cand_cap, 0u);
  s1_cand_counts.assign(max_m, 0u);
  s2_scores.assign(static_cast<size_t>(max_m) * s1_cand_cap, 0.0f);
  s2_pairs.assign(static_cast<size_t>(max_m) * s1_cand_cap, {0.0f, 0u});
  s3_row_ids.assign(static_cast<size_t>(max_m) * c.max_k2, 0u);
  s3_kk2.assign(max_m, 0u);
  s3_keys.assign(static_cast<size_t>(max_m) * c.max_k2, 0ULL);
  s3_groups.assign(static_cast<size_t>(max_m) * c.max_k2, S3RowGroup{});
  s3_sorted.assign(static_cast<size_t>(max_m) * c.max_k2, TwoLevelHeadCandidate{});

  auto rres = rebuild_tables_for_outliers(chosen_outliers);
  if (!rres.ok()) return rres;
  h1_built = true;
  initialized = true;
  return Result<void>::Ok();
}

Result<void> TwoLevelScreenedHead::Impl::rebuild_tables_for_outliers(
    const std::vector<uint32_t>& ocols,
    bool force_scalar) {
  // H1 weight sign tables (`h1_lut_cpu`, `h1_gpu_bits`) and `h1_alpha` / `h1_alpha_mean` depend
  // ONLY on raw matrix weights, NEVER on `outlier_cols`! Skipping them during `recalibrate_outliers`
  // avoids 128 MB of zeroing + scattered RMW writes while keeping H1 100% bit-identical.
  const bool build_h1 = !h1_built;
  const bool use_avx2 = !force_scalar && host_has_avx2_fma_f16c();
  (void)use_avx2;

  packed.outlier_cols = ocols;
  is_outlier.assign(packed.H, 0u);
  for (uint32_t c : ocols) is_outlier[c] = 1u;

  if (build_h1) {
    std::fill(packed.h1_lut_cpu.begin(), packed.h1_lut_cpu.end(), static_cast<uint8_t>(0u));
    if (cfg.build_gpu_plane) {
      std::fill(packed.h1_gpu_bits.begin(), packed.h1_gpu_bits.end(), 0u);
    }
  }

  struct BuildCtx {
    Impl* self;
    bool build_h1;
    bool use_avx2;
  };
  const uint32_t nblk = (packed.V + 63u) / 64u;
  BuildCtx bctx{this, build_h1, use_avx2};

  auto build_chunk = [](void* raw, uint32_t blk, uint32_t) {
    auto* ctx = static_cast<BuildCtx*>(raw);
    Impl* self = ctx->self;
    const uint32_t V = self->packed.V;
    const uint32_t H = self->packed.H;
    const uint32_t H_pad = self->packed.H_pad;
    const uint32_t ng = self->packed.num_groups_128;
    const uint32_t hq = H_pad >> 2;
    const uint32_t pairs = H_pad >> 3;
    const uint32_t kb32 = H_pad >> 5;
    const uint32_t K = self->packed.top_outl;
    const uint32_t r0 = blk * 64u;
    const uint32_t r1 = std::min<uint32_t>(V, r0 + 64u);

    std::vector<float> w_row(H_pad, 0.0f);
    alignas(32) float wg_act[128];
    alignas(32) double wg_act_d[128];
    uint8_t act_pos[128];
    uint8_t bq[128];
    uint8_t q_tmp[128];

    for (uint32_t r = r0; r < r1; ++r) {
      if (self->src_dtype == ArcjetDType::W4_XE) {
        dequant_w4_xe_row(self->src_data, r, V, H, self->src_gs_shift, self->src_has_zp,
                          w_row.data());
      } else {
#if defined(__x86_64__) || defined(_M_X64)
        if (ctx->use_avx2) {
          dequant_w8_xe_row_avx2(self->src_data, r, V, H, self->src_gs_shift, w_row.data());
        } else
#endif
        {
          dequant_w8_xe_row(self->src_data, r, V, H, self->src_gs_shift, w_row.data());
        }
      }
      for (uint32_t k = H; k < H_pad; ++k) w_row[k] = 0.0f;

      // Stage 1: outlier sign mask always updated; invariant `h1_alpha`, `h1_lut_cpu`, and
      // `h1_gpu_bits` built ONCE on initial load (`build_h1 == true`).
      uint32_t ob = 0u;
      for (uint32_t j = 0u; j < K; ++j) {
        if (w_row[self->packed.outlier_cols[j]] >= 0.0f) ob |= (1u << j);
      }
      self->packed.h1_out_masks[r] = ob;

      if (ctx->build_h1) {
        double sum_abs = 0.0;
        for (uint32_t k = 0u; k < H; ++k) sum_abs += std::fabs(static_cast<double>(w_row[k]));
        self->packed.h1_alpha[r] = static_cast<float>(sum_abs / static_cast<double>(H));

        const uint32_t rb = r / kRowBlock;
        const uint32_t ri = r & (kRowBlock - 1u);
        uint8_t* lut_blk =
            self->packed.h1_lut_cpu.data() + static_cast<size_t>(rb) * pairs * kRowBlock;
        uint32_t* g_dst = self->cfg.build_gpu_plane
                              ? (self->packed.h1_gpu_bits.data() +
                                 static_cast<size_t>(r >> 3) * kb32 * 8u + (r & 7u))
                              : nullptr;
#if defined(__x86_64__) || defined(_M_X64)
        if (ctx->use_avx2) {
          pack_h1_row_avx2(w_row.data(), H_pad, lut_blk, ri, self->cfg.build_gpu_plane, g_dst);
        } else
#endif
        {
          for (uint32_t p = 0u; p < pairs; ++p) {
            const float* wp = w_row.data() + static_cast<size_t>(p) * 8u;
            uint8_t b = 0u;
            b |= static_cast<uint8_t>((wp[0] >= 0.0f) << 0);
            b |= static_cast<uint8_t>((wp[1] >= 0.0f) << 1);
            b |= static_cast<uint8_t>((wp[2] >= 0.0f) << 2);
            b |= static_cast<uint8_t>((wp[3] >= 0.0f) << 3);
            b |= static_cast<uint8_t>((wp[4] >= 0.0f) << 4);
            b |= static_cast<uint8_t>((wp[5] >= 0.0f) << 5);
            b |= static_cast<uint8_t>((wp[6] >= 0.0f) << 6);
            b |= static_cast<uint8_t>((wp[7] >= 0.0f) << 7);
            lut_blk[static_cast<size_t>(p) * kRowBlock + ri] = b;
          }
          if (self->cfg.build_gpu_plane) {
            for (uint32_t kb = 0u; kb < kb32; ++kb) {
              uint32_t word = 0u;
              const float* wp = w_row.data() + static_cast<size_t>(kb) * 32u;
              for (uint32_t bit = 0u; bit < 32u; ++bit) {
                if (wp[bit] >= 0.0f) word |= (1u << bit);
              }
              g_dst[static_cast<size_t>(kb) * 8u] = word;
            }
          }
        }
      }

      // Stage 2: exact per-row INT8 weights on outlier channels.
      if (K > 0u) {
        float amax_o = 0.0f;
        for (uint32_t j = 0u; j < K; ++j) {
          amax_o = std::max(amax_o, std::fabs(w_row[self->packed.outlier_cols[j]]));
        }
        const float out_sc = (amax_o > 0.0f) ? (amax_o / 127.0f) : 0.0f;
        const float inv_out_sc = (amax_o > 0.0f) ? (127.0f / amax_o) : 0.0f;
        self->packed.h2_out_scale[r] = out_sc;
        int8_t* ow = self->packed.h2_out_w.data() + static_cast<size_t>(r) * K;
        for (uint32_t j = 0u; j < K; ++j) {
          const float v = w_row[self->packed.outlier_cols[j]];
          const float qf =
              (out_sc > 0.0f) ? std::clamp(std::nearbyint(v * inv_out_sc), -127.0f, 127.0f) : 0.0f;
          ow[j] = static_cast<int8_t>(static_cast<int>(qf));
        }
      } else {
        self->packed.h2_out_scale[r] = 0.0f;
      }

      // Stage 2: 2-bit asymmetric g128 quantization (2-start ALS + Veltra bias_fix).
      uint8_t* o = self->packed.h2_q.data() + static_cast<size_t>(r) * hq;
      uint16_t* sm = self->packed.h2_sm.data() + static_cast<size_t>(r) * (2u * ng);
      for (uint32_t g = 0u; g < ng; ++g) {
        const uint32_t k_base = g * 128u;
        float lo = std::numeric_limits<float>::infinity();
        float hi = -std::numeric_limits<float>::infinity();
        double mean_d = 0.0;
        int n = 0;
        for (uint32_t i = 0u; i < 128u; ++i) {
          const uint32_t k = k_base + i;
          if (k < H && self->is_outlier[k] == 0u) {
            const float v = w_row[k];
            if (v < lo) lo = v;
            if (v > hi) hi = v;
            const double vd = static_cast<double>(v);
            mean_d += vd;
            wg_act[n] = v;
            wg_act_d[n] = vd;
            act_pos[n] = static_cast<uint8_t>(i);
            ++n;
          }
        }
        std::memset(bq, 0, sizeof(bq));
        if (n == 0) {
          sm[g] = 0u;
          sm[ng + g] = 0u;
          std::memset(o + static_cast<size_t>(g) * 32u, 0, 32u);
          continue;
        }
        for (int pad_i = n; (pad_i & 7) != 0; ++pad_i) {
          wg_act[pad_i] = 0.0f;
        }
        const float mean = static_cast<float>(mean_d / static_cast<double>(n));
        const double mean_as_d = static_cast<double>(mean);
        double var_d = 0.0;
        for (int j = 0; j < n; ++j) {
          const double d = wg_act_d[j] - mean_as_d;
          var_d += d * d;
        }
        const float sd = static_cast<float>(std::sqrt(var_d / static_cast<double>(n)));

        uint16_t best_hs = 0u;
        uint16_t best_hm = 0u;
#if defined(__x86_64__) || defined(_M_X64)
        if (ctx->use_avx2) {
          als_quantize_group_avx2(wg_act, wg_act_d, n, lo, hi, mean, sd, mean_d, best_hs, best_hm,
                                  q_tmp);
          for (int j = 0; j < n; ++j) bq[act_pos[j]] = q_tmp[j];
        } else
#endif
        {
          double best_err = std::numeric_limits<double>::infinity();
          for (int start = 0; start < 2; ++start) {
            float m_cur = (start == 0) ? lo : std::max(lo, mean - 1.5f * sd);
            float sc_cur = (start == 0) ? ((hi - lo) / 3.0f)
                                        : ((std::min(hi, mean + 1.5f * sd) - m_cur) / 3.0f);
            for (int it = 0; it < 6 && sc_cur > 1e-12f; ++it) {
              int32_t sq_i = 0;
              int32_t sqq_i = 0;
              double sqw = 0.0;
              const float inv_sc = 1.0f / sc_cur;
              for (int j = 0; j < n; ++j) {
                const float qf =
                    std::clamp(std::nearbyint((wg_act[j] - m_cur) * inv_sc), 0.0f, 3.0f);
                const int32_t qq = static_cast<int32_t>(qf);
                sq_i += qq;
                sqq_i += qq * qq;
                sqw += static_cast<double>(qq) * wg_act_d[j];
              }
              const double sq = static_cast<double>(sq_i);
              const double sqq = static_cast<double>(sqq_i);
              const double det = static_cast<double>(n) * sqq - sq * sq;
              if (det <= 1e-12) break;
              const double s2 = (static_cast<double>(n) * sqw - sq * mean_d) / det;
              if (s2 <= 1e-12) break;
              sc_cur = static_cast<float>(s2);
              m_cur = static_cast<float>((mean_d - s2 * sq) / static_cast<double>(n));
            }
            if (!(sc_cur > 0.0f)) {
              sc_cur = 0.0f;
              m_cur = mean;
            }
            const uint16_t hs = f32_to_fp16_bits(sc_cur);
            const uint16_t hm = f32_to_fp16_bits(m_cur);
            const float scr = fp16_bits_to_f32(hs);
            const float mr = fp16_bits_to_f32(hm);
            const float inv_scr = (scr > 1e-12f) ? (1.0f / scr) : 0.0f;
            const double mr_d = static_cast<double>(mr);
            const double scr_d = static_cast<double>(scr);
            double err = 0.0;
            for (int j = 0; j < n; ++j) {
              const int32_t qq =
                  (inv_scr > 0.0f)
                      ? static_cast<int32_t>(
                            std::clamp(std::nearbyint((wg_act[j] - mr) * inv_scr), 0.0f, 3.0f))
                      : 0;
              q_tmp[j] = static_cast<uint8_t>(qq);
              const double d = wg_act_d[j] - (mr_d + scr_d * static_cast<double>(qq));
              err += d * d;
            }
            if (err < best_err) {
              best_err = err;
              best_hs = hs;
              best_hm = hm;
              std::memset(bq, 0, sizeof(bq));
              for (int j = 0; j < n; ++j) bq[act_pos[j]] = q_tmp[j];
            }
          }
        }
        sm[g] = best_hs;
        sm[ng + g] = best_hm;
        for (uint32_t jj = 0u; jj < 32u; ++jj) {
          o[static_cast<size_t>(g) * 32u + jj] =
              static_cast<uint8_t>(bq[jj] | (bq[jj + 32u] << 2) | (bq[jj + 64u] << 4) |
                                   (bq[jj + 96u] << 6));
        }
      }

      // Veltra bias_fix: rescale 2-bit grid by c = |w|^2 / (w . w_hat) to stay unbiased on top rows.
      double dww = 0.0, dwh = 0.0;
      for (uint32_t g = 0u; g < ng; ++g) {
        const float sc = fp16_bits_to_f32(sm[g]);
        const float mn = fp16_bits_to_f32(sm[ng + g]);
        const uint8_t* og = o + static_cast<size_t>(g) * 32u;
        for (uint32_t i = 0u; i < 128u; ++i) {
          const uint32_t k = g * 128u + i;
          if (k < H && self->is_outlier[k] == 0u) {
            const uint32_t code = (og[i & 31u] >> (2u * (i >> 5))) & 3u;
            const double v = static_cast<double>(w_row[k]);
            const double wh = static_cast<double>(mn) + static_cast<double>(sc) * code;
            dww += v * v;
            dwh += v * wh;
          }
        }
      }
      if (dwh > 1e-12) {
        const double c_raw = dww / dwh;
        if (std::isfinite(c_raw) && c_raw > 0.5 && c_raw < 2.5) {
          for (uint32_t g = 0u; g < ng; ++g) {
            sm[g] = f32_to_fp16_bits(static_cast<float>(fp16_bits_to_f32(sm[g]) * c_raw));
            sm[ng + g] =
                f32_to_fp16_bits(static_cast<float>(fp16_bits_to_f32(sm[ng + g]) * c_raw));
          }
        }
      }
    }
  };

  {
    RingCorePool::ScopedSession session(pool);
    pool.run(nblk, build_chunk, &bctx);
  }

  if (build_h1) {
    double sa_sum = 0.0;
    for (uint32_t r = 0u; r < packed.V; ++r) sa_sum += static_cast<double>(packed.h1_alpha[r]);
    packed.h1_alpha_mean =
        (packed.V > 0u) ? static_cast<float>(sa_sum / static_cast<double>(packed.V)) : 0.0f;
  }
  return Result<void>::Ok();
}

void TwoLevelScreenedHead::Impl::prep_tokens(const float* X,
                                             uint32_t M,
                                             bool use_avx2,
                                             float out_lut[kTwoLevelMaxM][8][16],
                                             float* hi_est_out,
                                             float* inv_est_out) const noexcept {
  struct PrepCtx {
    const Impl* self;
    const float* X;
    bool use_avx2;
    float (*out_lut)[8][16];
    float* hi_est_out;
    float* inv_est_out;
  };
  PrepCtx pctx{this, X, use_avx2, out_lut, hi_est_out, inv_est_out};

  auto prep_fn = [](void* raw, uint32_t t, uint32_t) {
    auto* ctx = static_cast<PrepCtx*>(raw);
    const Impl* self = ctx->self;
    const uint32_t H = self->packed.H;
    const uint32_t H_pad = self->packed.H_pad;
    const uint32_t ng = self->packed.num_groups_128;
    const uint32_t K = self->packed.top_outl;
    const float* xt = ctx->X + static_cast<size_t>(t) * H;
    int8_t* xq = self->sx_xq.data() + static_cast<size_t>(t) * H_pad;
    float* xg = self->sx_xg.data() + static_cast<size_t>(t) * ng;
    int16_t* xo = self->sx_xo.data() + static_cast<size_t>(t) * 32u;
    float* xof = self->sx_xof.data() + static_cast<size_t>(t) * 32u;

    float mo = 0.0f;
    for (uint32_t k = 0u; k < K; ++k) {
      const float v = xt[self->packed.outlier_cols[k]];
      xof[k] = v;
      if (std::isfinite(v)) mo = std::max(mo, std::fabs(v));
    }
    for (uint32_t k = K; k < 32u; ++k) {
      xof[k] = 0.0f;
      xo[k] = 0;
    }
    const float xos = (mo > 0.0f) ? (mo / 32767.0f) : 1.0f;
    const float inv_xos = (mo > 0.0f) ? (32767.0f / mo) : 0.0f;
    self->sx_xos[t] = xos;
    for (uint32_t k = 0u; k < K; ++k) {
      const float qf = (mo > 0.0f && std::isfinite(xof[k]))
                           ? std::clamp(std::nearbyint(xof[k] * inv_xos), -32767.0f, 32767.0f)
                           : 0.0f;
      xo[k] = static_cast<int16_t>(static_cast<int>(qf));
    }

    float mx = 0.0f;
    double ss = 0.0;
    for (uint32_t i = 0u; i < H; ++i) {
      if (self->is_outlier[i] == 0u) {
        const float v = xt[i];
        if (std::isfinite(v)) {
          mx = std::max(mx, std::fabs(v));
          ss += static_cast<double>(v) * static_cast<double>(v);
        }
      }
    }
    const float xs = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;
    const float inv_xs = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    self->sx_xs[t] = xs;
    self->sx_xn[t] = static_cast<float>(std::sqrt(ss));

#if defined(__x86_64__) || defined(_M_X64)
    if (ctx->use_avx2) {
      quantize_xq_xg_avx2(xt, self->is_outlier.data(), H, H_pad, ng, mx, inv_xs, xq, xg);
    } else
#endif
    {
      for (uint32_t i = 0u; i < H; ++i) {
        if (self->is_outlier[i] != 0u || mx <= 0.0f || !std::isfinite(xt[i])) {
          xq[i] = 0;
        } else {
          const float qf = std::clamp(std::nearbyint(xt[i] * inv_xs), -127.0f, 127.0f);
          xq[i] = static_cast<int8_t>(static_cast<int>(qf));
        }
      }
      for (uint32_t i = H; i < H_pad; ++i) xq[i] = 0;

      for (uint32_t g = 0u; g < ng; ++g) {
        int32_t s = 0;
        const int8_t* xqg = xq + static_cast<size_t>(g) * 128u;
        for (uint32_t i = 0u; i < 128u; ++i) s += xqg[i];
        xg[g] = static_cast<float>(s);
      }
    }

    if (ctx->hi_est_out != nullptr && ctx->inv_est_out != nullptr) {
      const float alpha_mean =
          (self->packed.h1_alpha_mean > 0.0f) ? self->packed.h1_alpha_mean : 1.0f;
      double ss_all = static_cast<double>(self->sx_xn[t]) * static_cast<double>(self->sx_xn[t]);
      for (uint32_t k = 0u; k < K; ++k) {
        if (std::isfinite(xof[k])) {
          ss_all += static_cast<double>(xof[k]) * static_cast<double>(xof[k]);
        }
      }
      const float norm_all = std::isfinite(ss_all) ? static_cast<float>(std::sqrt(ss_all)) : 1.0f;
      const float sig = std::clamp(norm_all * alpha_mean, 1e-6f, 1e12f);
      const float hi_val = 16.0f * sig;
      const float lo_val = -8.0f * sig;
      ctx->hi_est_out[t] = hi_val;
      ctx->inv_est_out[t] = static_cast<float>(kTwoLevelHistBins - 1u) / (hi_val - lo_val);
    }

    const size_t lut_tok = static_cast<size_t>(H_pad >> 2) * 32u;
    int8_t* lut_t = self->sx_luts.data() + static_cast<size_t>(t) * lut_tok;
#if defined(__x86_64__) || defined(_M_X64)
    if (ctx->use_avx2) {
      build_luts_avx2(xq, H_pad, lut_t);
    } else
#endif
    {
      build_luts_scalar(xq, H_pad, lut_t);
    }

    for (uint32_t g = 0u; g < 8u; ++g) {
      for (uint32_t mask = 0u; mask < 16u; ++mask) {
        float s = 0.0f;
        for (uint32_t j = 0u; j < 4u; ++j) {
          const uint32_t k = 4u * g + j;
          if (k < K) {
            s += (((mask >> j) & 1u) != 0u) ? xof[k] : -xof[k];
          }
        }
        ctx->out_lut[t][g][mask] = s;
      }
    }

#if defined(__x86_64__) || defined(_M_X64)
    // Pre-transpose X into `[full_kb32][4][8]` for zero-shuffle bit-exact AVX2 Stage-3 W8_XE dots.
    if (ctx->use_avx2 && self->src_dtype != ArcjetDType::W4_XE) {
      float* x_tr = self->sx_x_trans.data() + static_cast<size_t>(t) * H_pad;
      const uint32_t full_kb32 = H >> 5;
      for (uint32_t kb = 0u; kb < full_kb32; ++kb) {
        const float* src_kb = xt + static_cast<size_t>(kb) * 32u;
        float* dst_kb = x_tr + static_cast<size_t>(kb) * 32u;
        for (uint32_t u = 0u; u < 8u; ++u) {
          dst_kb[0u + u] = src_kb[u * 4u + 0u];
          dst_kb[8u + u] = src_kb[u * 4u + 1u];
          dst_kb[16u + u] = src_kb[u * 4u + 2u];
          dst_kb[24u + u] = src_kb[u * 4u + 3u];
        }
      }
    }
#endif
  };

  const_cast<RingCorePool&>(pool).run(M, prep_fn, &pctx);
}

void TwoLevelScreenedHead::Impl::run_stage1(const float* X,
                                            uint32_t M,
                                            bool use_avx2,
                                            float out_lut[kTwoLevelMaxM][8][16],
                                            float* scores_dst,
                                            bool build_hist,
                                            float hi_est[kTwoLevelMaxM],
                                            float inv_est[kTwoLevelMaxM],
                                            bool force_scalar) const noexcept {
  (void)X;
  (void)force_scalar;
  const uint32_t V = packed.V;
  const uint32_t nw = std::max<uint32_t>(1u, pool.size());
  const uint32_t nrb_total = (V + kRowBlock - 1u) / kRowBlock;
  // Fine-grained dynamic work-stealing tiles (`<= 4` 64-row blocks = 256 rows = 64 KB of H1/task)
  // fit in P-core & E-core L2 while halving heterogeneous 6P + 8E straggler tail latency!
  const uint32_t task_rbs =
      std::clamp<uint32_t>(nrb_total / std::max<uint32_t>(1u, nw * 8u), 1u, 4u);
  const uint32_t ntask = (nrb_total + task_rbs - 1u) / task_rbs;

  for (uint32_t w = 0u; w < nw; ++w) {
    s1_wstate[w].active = 0u;
  }

  struct S1Ctx {
    const Impl* self;
    uint32_t M;
    uint32_t nrb_total;
    uint32_t task_rbs;
    bool use_avx2;
    bool force_scalar;
    bool build_hist;
    float (*out_lut)[8][16];
    float* scores_dst;
    const float* hi_est;
    const float* inv_est;
  };
  S1Ctx s1ctx{this, M, nrb_total, task_rbs, use_avx2, force_scalar, build_hist, out_lut,
              scores_dst, hi_est, inv_est};

  auto s1_fn = [](void* raw, uint32_t ti, uint32_t worker_idx) {
    auto* ctx = static_cast<S1Ctx*>(raw);
    const Impl* self = ctx->self;
    const uint32_t V = self->packed.V;
    const uint32_t H_pad = self->packed.H_pad;
    const uint32_t M_loc = ctx->M;
    const size_t blk_lut_stride = static_cast<size_t>(H_pad >> 3) * kRowBlock;
    WorkerS1State& ws = self->s1_wstate[worker_idx];

    float lmn[kTwoLevelMaxM];
    float lmx[kTwoLevelMaxM];
    if (ws.active == 0u) {
      ws.active = 1u;
      if (ctx->build_hist) {
        std::memset(
            self->s1_lhist.data() + static_cast<size_t>(worker_idx) * M_loc * kTwoLevelHistBins, 0,
            static_cast<size_t>(M_loc) * kTwoLevelHistBins * sizeof(uint32_t));
      }
      for (uint32_t t = 0u; t < M_loc; ++t) {
        lmn[t] = std::numeric_limits<float>::infinity();
        lmx[t] = -std::numeric_limits<float>::infinity();
      }
    } else {
      for (uint32_t t = 0u; t < M_loc; ++t) {
        lmn[t] = ws.tmin[t];
        lmx[t] = ws.tmax[t];
      }
    }

    const uint32_t rb0 = ti * ctx->task_rbs;
    const uint32_t rb1 = std::min<uint32_t>(ctx->nrb_total, rb0 + ctx->task_rbs);
    alignas(64) int32_t acc[kTwoLevelMaxM][64];

    for (uint32_t rb = rb0; rb < rb1; ++rb) {
      const uint32_t r0 = rb * kRowBlock;
      const uint32_t nr_rb = std::min<uint32_t>(kRowBlock, V - r0);
      const uint8_t* wb = self->packed.h1_lut_cpu.data() + static_cast<size_t>(rb) * blk_lut_stride;

#if defined(__x86_64__) || defined(_M_X64)
      if (ctx->use_avx2) {
        tmac_rb_avx2(wb, H_pad, self->sx_luts.data(), M_loc, acc);
      } else
#elif defined(__aarch64__) || defined(_M_ARM64)
      if (!ctx->force_scalar) {
        tmac_rb_neon(wb, H_pad, self->sx_luts.data(), M_loc, acc);
      } else
#endif
      {
        tmac_rb_scalar(wb, nr_rb, H_pad, self->sx_luts.data(), M_loc, acc);
      }

      for (uint32_t t = 0u; t < M_loc; ++t) {
        uint32_t* lh = ctx->build_hist
                           ? (self->s1_lhist.data() +
                              (static_cast<size_t>(worker_idx) * M_loc + t) * kTwoLevelHistBins)
                           : nullptr;
#if defined(__x86_64__) || defined(_M_X64)
        if (ctx->use_avx2) {
          if (ctx->build_hist) {
            stage1_score_hist_avx2<true>(acc[t], nr_rb, self->packed.h1_out_masks.data() + r0,
                                         self->packed.h1_alpha.data() + r0, self->sx_xs[t],
                                         ctx->out_lut[t], ctx->hi_est[t], ctx->inv_est[t],
                                         ctx->scores_dst + static_cast<size_t>(t) * V + r0, lh,
                                         lmn[t], lmx[t]);
          } else {
            stage1_score_hist_avx2<false>(acc[t], nr_rb, self->packed.h1_out_masks.data() + r0,
                                          self->packed.h1_alpha.data() + r0, self->sx_xs[t],
                                          ctx->out_lut[t], ctx->hi_est[t], ctx->inv_est[t],
                                          ctx->scores_dst + static_cast<size_t>(t) * V + r0,
                                          nullptr, lmn[t], lmx[t]);
          }
        } else
#endif
        {
          stage1_score_hist_scalar(acc[t], nr_rb, self->packed.h1_out_masks.data() + r0,
                                   self->packed.h1_alpha.data() + r0, self->sx_xs[t],
                                   ctx->out_lut[t], ctx->hi_est[t], ctx->inv_est[t],
                                   ctx->scores_dst + static_cast<size_t>(t) * V + r0, lh, lmn[t],
                                   lmx[t]);
        }
      }
    }

    for (uint32_t t = 0u; t < M_loc; ++t) {
      ws.tmin[t] = lmn[t];
      ws.tmax[t] = lmx[t];
    }
  };

  const_cast<RingCorePool&>(pool).run(ntask, s1_fn, &s1ctx);
}

// ============================================================================
// TwoLevelScreenedHead Public Methods
// ============================================================================
TwoLevelScreenedHead::TwoLevelScreenedHead() : impl_(std::make_unique<Impl>()) {}
TwoLevelScreenedHead::~TwoLevelScreenedHead() = default;

Result<void> TwoLevelScreenedHead::build_from_w8_xe(const uint8_t* w8_xe_host_data,
                                                    uint16_t group_size,
                                                    const TwoLevelHeadConfig& cfg,
                                                    const uint32_t* outlier_cols,
                                                    uint32_t num_outlier_cols,
                                                    const float* channel_importance,
                                                    const uint32_t* subset_ids,
                                                    uint32_t num_subset_ids) {
  return impl_->build_common(w8_xe_host_data, ArcjetDType::W8_XE, group_size, false, cfg,
                             outlier_cols, num_outlier_cols, channel_importance, subset_ids,
                             num_subset_ids);
}

Result<void> TwoLevelScreenedHead::build_from_w4_xe(const uint8_t* w4_xe_host_data,
                                                    uint16_t group_size,
                                                    bool has_zero_point,
                                                    const TwoLevelHeadConfig& cfg,
                                                    const uint32_t* outlier_cols,
                                                    uint32_t num_outlier_cols,
                                                    const float* channel_importance,
                                                    const uint32_t* subset_ids,
                                                    uint32_t num_subset_ids) {
  return impl_->build_common(w4_xe_host_data, ArcjetDType::W4_XE, group_size, has_zero_point, cfg,
                             outlier_cols, num_outlier_cols, channel_importance, subset_ids,
                             num_subset_ids);
}

Result<void> TwoLevelScreenedHead::recalibrate_outliers(const uint32_t* new_outlier_cols,
                                                        uint32_t num_outlier_cols) {
  std::lock_guard<std::mutex> lk(impl_->run_mu);
  if (!impl_->initialized || impl_->src_data == nullptr) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "recalibrate_outliers: head not initialized");
  }
  if (num_outlier_cols != impl_->packed.top_outl ||
      (num_outlier_cols > 0u && new_outlier_cols == nullptr)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "recalibrate_outliers: num_outlier_cols must match configured top_outl");
  }
  std::vector<uint32_t> ocols(new_outlier_cols, new_outlier_cols + num_outlier_cols);
  std::sort(ocols.begin(), ocols.end());
  for (uint32_t i = 0u; i < num_outlier_cols; ++i) {
    if (ocols[i] >= impl_->packed.H) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "recalibrate_outliers: outlier column out of bounds");
    }
    if (i > 0u && ocols[i] == ocols[i - 1u]) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "recalibrate_outliers: duplicate outlier column");
    }
  }
  if (impl_->h1_built && ocols == impl_->packed.outlier_cols) {
    return Result<void>::Ok();
  }
  return impl_->rebuild_tables_for_outliers(ocols);
}

Result<void> TwoLevelScreenedHead::debug_stage1_scores(const float* X,
                                                       uint32_t M,
                                                       float* scores_out,
                                                       bool force_scalar) const {
  std::lock_guard<std::mutex> lk(impl_->run_mu);
  if (!impl_->initialized) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "debug_stage1_scores: not initialized");
  }
  if (M == 0u) return Result<void>::Ok();
  if (X == nullptr || scores_out == nullptr || M > impl_->cfg.max_m) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "debug_stage1_scores: invalid X, scores_out, or M > max_m");
  }
  RingCorePool::ScopedSession session(impl_->pool);
  const bool use_avx2 = !force_scalar && host_has_avx2_fma_f16c();
  alignas(64) float out_lut[kTwoLevelMaxM][8][16];
  float hi_est[kTwoLevelMaxM] = {};
  float inv_est[kTwoLevelMaxM] = {};
  impl_->prep_tokens(X, M, use_avx2, out_lut);
  impl_->run_stage1(X, M, use_avx2, out_lut, scores_out, /*build_hist=*/false, hi_est, inv_est,
                    force_scalar);
  return Result<void>::Ok();
}

Result<void> TwoLevelScreenedHead::score_cpu_tmac(const float* X,
                                                  uint32_t M,
                                                  TwoLevelHeadCpuOutput& out,
                                                  const TwoLevelHeadRunOptions& opts) const {
  std::lock_guard<std::mutex> lk(impl_->run_mu);
  if (!impl_->initialized) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "score_cpu_tmac: TwoLevelScreenedHead not initialized");
  }
  if (M == 0u) return Result<void>::Ok();
  if (X == nullptr || M > impl_->cfg.max_m) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "score_cpu_tmac: null X or M exceeds configured max_m");
  }

  const uint32_t V = impl_->packed.V;
  const uint32_t k1_req = (opts.k1_override > 0u) ? opts.k1_override : impl_->cfg.K1;
  const uint32_t k1_eff =
      std::max<uint32_t>(1u, std::min<uint32_t>({k1_req, V, impl_->s1_cand_cap}));
  const uint32_t k2_req = (opts.k2_override > 0u) ? opts.k2_override : impl_->cfg.K2;
  const uint32_t k2_eff =
      std::max<uint32_t>(1u, std::min<uint32_t>({k2_req, k1_eff, impl_->cfg.max_k2}));

  if (out.topk != nullptr && out.topk_stride < k2_eff) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "score_cpu_tmac: out.topk_stride < effective K2");
  }
  if (out.full_logits_scatter != nullptr && out.scatter_vocab_stride == 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "score_cpu_tmac: scatter_vocab_stride must be > 0");
  }

  RingCorePool::ScopedSession session(impl_->pool);
  const bool use_avx2 = !opts.force_scalar && host_has_avx2_fma_f16c();
  const bool use_avx_vnni = use_avx2 && host_has_avx_vnni();
  (void)use_avx_vnni;
  alignas(64) float out_lut[kTwoLevelMaxM][8][16];
  float hi_est[kTwoLevelMaxM];
  float inv_est[kTwoLevelMaxM];

  // Stage 0: Prepare per-token quantized activations + 4-bit T-MAC LUTs + outlier LUTs + hist range.
  impl_->prep_tokens(X, M, use_avx2, out_lut, hi_est, inv_est);

  // Stage 1: Single shared dynamic-tiled scan of 1-bit T-MAC LUT8 weights across all M tokens.
  impl_->run_stage1(X, M, use_avx2, out_lut, impl_->s1_scores.data(), /*build_hist=*/true, hi_est,
                    inv_est, opts.force_scalar);

  // Stage 1b: Fused parallel per-token histogram merge + AVX2 movemask candidate collection
  // (runs strictly on P-cores when M <= 6, zero main-thread serial merge, zero alloc!).
  const uint32_t nw = std::max<uint32_t>(1u, impl_->pool.size());
  struct MergeCollectCtx {
    const Impl* self;
    uint32_t M;
    uint32_t nw;
    uint32_t k1_eff;
    bool use_avx2;
    const float* hi_est;
    const float* inv_est;
    const uint32_t* forced_row_ids;
  };
  MergeCollectCtx mcctx{impl_.get(), M, nw, k1_eff, use_avx2, hi_est, inv_est, opts.forced_row_ids};
  auto merge_collect_fn = [](void* raw, uint32_t t, uint32_t) {
    auto* ctx = static_cast<MergeCollectCtx*>(raw);
    const Impl* self = ctx->self;
    const uint32_t V = self->packed.V;
    const uint32_t cap = self->s1_cand_cap;
    const uint32_t M_loc = ctx->M;
    const uint32_t k1 = ctx->k1_eff;
    const float* sc_t = self->s1_scores.data() + static_cast<size_t>(t) * V;
    uint32_t* dst = self->s1_cand_ids.data() + static_cast<size_t>(t) * cap;

    alignas(32) uint32_t ghist[kTwoLevelHistBins] = {};
    for (uint32_t w = 0u; w < ctx->nw; ++w) {
      if (self->s1_wstate[w].active == 0u) continue;
      const uint32_t* h =
          self->s1_lhist.data() + (static_cast<size_t>(w) * M_loc + t) * kTwoLevelHistBins;
#if defined(__x86_64__) || defined(_M_X64)
      if (ctx->use_avx2) {
        merge_hist_add_avx2(ghist, h);
      } else
#endif
      {
        for (uint32_t b = 0u; b < kTwoLevelHistBins; ++b) ghist[b] += h[b];
      }
    }

    uint32_t c = 0u;
    uint32_t tot_before = 0u;
    for (; c < kTwoLevelHistBins - 1u; ++c) {
      if (tot_before + ghist[c] >= k1) break;
      tot_before += ghist[c];
    }
    const uint32_t tot_with_c = tot_before + ghist[c];
    const uint32_t fast_cap = std::min<uint32_t>(cap, k1 + kTwoLevelS1Slack);

    float mx_use = ctx->hi_est[t];
    float inv_use = ctx->inv_est[t];
    uint32_t cb = c;
    uint32_t rem_eq = ghist[c];
    bool take_all_in_cb = true;

    if (!(c > 0u && c < kTwoLevelHistBins - 1u && tot_with_c >= k1 && tot_with_c <= fast_cap)) {
      float mn = std::numeric_limits<float>::infinity();
      float mx = -std::numeric_limits<float>::infinity();
      for (uint32_t w = 0u; w < ctx->nw; ++w) {
        const auto& ws = self->s1_wstate[w];
        if (ws.active == 0u) continue;
        mn = std::min(mn, ws.tmin[t]);
        mx = std::max(mx, ws.tmax[t]);
      }
      mx_use = std::isfinite(mx) ? mx : 0.0f;
      inv_use = (std::isfinite(mx) && std::isfinite(mn) && mx > mn)
                    ? (static_cast<float>(kTwoLevelHistBins - 1u) / (mx - mn))
                    : 0.0f;
      std::memset(ghist, 0, sizeof(ghist));
#if defined(__x86_64__) || defined(_M_X64)
      if (ctx->use_avx2) {
        build_hist_fallback_avx2(sc_t, V, mx_use, inv_use, ghist);
      } else
#endif
      {
        for (uint32_t v = 0u; v < V; ++v) {
          ghist[hist_bin_from_score(sc_t[v], mx_use, inv_use)]++;
        }
      }
      tot_before = 0u;
      c = 0u;
      for (; c < kTwoLevelHistBins - 1u; ++c) {
        if (tot_before + ghist[c] >= k1) break;
        tot_before += ghist[c];
      }
      cb = c;
      if (tot_before + ghist[c] <= fast_cap) {
        rem_eq = ghist[c];
        take_all_in_cb = true;
      } else {
        rem_eq = (k1 > tot_before) ? (k1 - tot_before) : 0u;
        take_all_in_cb = false;
      }
    }

    const uint32_t forced_id =
        (ctx->forced_row_ids != nullptr && ctx->forced_row_ids[t] < V) ? ctx->forced_row_ids[t]
                                                                       : kTwoLevelInvalidTokenId;

#if defined(__x86_64__) || defined(_M_X64)
    if (ctx->use_avx2) {
      self->s1_cand_counts[t] = collect_s1_cands_avx2(sc_t, V, mx_use, inv_use, cb, rem_eq,
                                                      take_all_in_cb, forced_id, cap, dst);
      return;
    }
#endif
    (void)take_all_in_cb;
    uint32_t cnt = 0u;
    bool forced_seen = (forced_id == kTwoLevelInvalidTokenId);
    for (uint32_t v = 0u; v < V; ++v) {
      const uint32_t b = hist_bin_from_score(sc_t[v], mx_use, inv_use);
      bool take = false;
      if (v == forced_id) {
        take = true;
      } else if (b < cb) {
        take = true;
      } else if (b == cb && rem_eq > 0u) {
        take = true;
        --rem_eq;
      }
      if (take && cnt < cap) {
        dst[cnt++] = v;
        if (v == forced_id) forced_seen = true;
      }
    }
    if (!forced_seen && cap > 0u) {
      if (cnt < cap) {
        dst[cnt++] = forced_id;
      } else {
        dst[cap - 1u] = forced_id;
      }
    }
    self->s1_cand_counts[t] = cnt;
  };
  const_cast<RingCorePool&>(impl_->pool).run(M, merge_collect_fn, &mcctx);

  // Stage 2: Sparse 2-bit asymmetric g128 + exact INT8 outlier rescore on Stage-1 survivors.
  // - M == 1: fine-grained 64-row chunks across all ring cores (AVX-VNNI / AVX2 / scalar).
  // - M > 1: vocab-bucketed cross-token deduplication shares every surviving row's 612B DRAM load
  //   and 2-bit unpack across all tokens in the batch that selected that row!
  if (M == 1u) {
    static constexpr uint32_t kS2Block1 = 64u;
    const uint32_t nblk_s2 = (impl_->s1_cand_counts[0] + kS2Block1 - 1u) / kS2Block1;
    struct S2M1Ctx {
      const Impl* self;
      bool use_avx2;
      bool use_avx_vnni;
    };
    S2M1Ctx s2m1{impl_.get(), use_avx2, use_avx_vnni};
    auto s2_m1_fn = [](void* raw, uint32_t blk, uint32_t) {
      auto* ctx = static_cast<S2M1Ctx*>(raw);
      const Impl* self = ctx->self;
      const uint32_t off = blk * kS2Block1;
      const uint32_t m_cnt = self->s1_cand_counts[0];
      if (off >= m_cnt) return;
      const uint32_t n = std::min<uint32_t>(kS2Block1, m_cnt - off);
      const uint32_t ng = self->packed.num_groups_128;
      const uint32_t hq = self->packed.H_pad >> 2;
      const uint32_t K = self->packed.top_outl;
      const uint32_t* ids = self->s1_cand_ids.data() + off;
      float* dst = self->s2_scores.data() + off;
      const int8_t* xq = self->sx_xq.data();
      const float* xg = self->sx_xg.data();
      const float xs = self->sx_xs[0];
      const int16_t* xo = self->sx_xo.data();
      const float xos = self->sx_xos[0];
      const uint8_t* h2_q = self->packed.h2_q.data();
      const uint16_t* h2_sm = self->packed.h2_sm.data();
      const int8_t* h2_ow = self->packed.h2_out_w.data();
      const float* h2_os = self->packed.h2_out_scale.data();

#if defined(__x86_64__) || defined(_M_X64)
#if defined(ARCJET_TWO_LEVEL_HAS_AVXVNNI_TARGET)
      if (ctx->use_avx_vnni) {
        for (uint32_t i = 0u; i < n; ++i) {
          if (i + 4u < n) prefetch_stage2_row(h2_q, h2_sm, h2_ow, hq, ng, K, ids[i + 4u]);
          dst[i] = stage2_one_row_avxvnni(h2_q, h2_sm, h2_ow, h2_os, ids[i], ng, hq, K, xq, xg, xs,
                                          xo, xos);
        }
        return;
      }
#endif
      if (ctx->use_avx2) {
        for (uint32_t i = 0u; i < n; ++i) {
          if (i + 4u < n) prefetch_stage2_row(h2_q, h2_sm, h2_ow, hq, ng, K, ids[i + 4u]);
          dst[i] = stage2_one_row_avx2(h2_q, h2_sm, h2_ow, h2_os, ids[i], ng, hq, K, xq, xg, xs, xo,
                                       xos);
        }
        return;
      }
#endif
      for (uint32_t i = 0u; i < n; ++i) {
        dst[i] = stage2_one_row_scalar(h2_q, h2_sm, h2_ow, h2_os, ids[i], ng, hq, K, xq, xg, xs, xo,
                                       xos);
      }
    };
    const_cast<RingCorePool&>(impl_->pool).run(nblk_s2, s2_m1_fn, &s2m1);
  } else {
    static constexpr uint32_t kS2BucketMax = 1024u;
    const uint32_t bucket_rows = std::clamp<uint32_t>(
        ((V / std::max<uint32_t>(1u, nw * 6u)) + 15u) & ~15u, 64u, kS2BucketMax);
    const uint32_t nbuckets = (V + bucket_rows - 1u) / bucket_rows;

    struct S2BucketCtx {
      const Impl* self;
      uint32_t M;
      uint32_t bucket_rows;
      bool use_avx2;
      bool use_avx_vnni;
    };
    S2BucketCtx sbctx{impl_.get(), M, bucket_rows, use_avx2, use_avx_vnni};
    auto s2_bucket_fn = [](void* raw, uint32_t bidx, uint32_t) {
      auto* ctx = static_cast<S2BucketCtx*>(raw);
      const Impl* self = ctx->self;
      const uint32_t V = self->packed.V;
      const uint32_t M_loc = ctx->M;
      const uint32_t cap = self->s1_cand_cap;
      const uint32_t v0 = bidx * ctx->bucket_rows;
      const uint32_t v1 = std::min<uint32_t>(V, v0 + ctx->bucket_rows);
      const uint32_t len = v1 - v0;

      alignas(32) uint16_t mask_buf[kS2BucketMax];
      std::memset(mask_buf, 0, static_cast<size_t>(len) * sizeof(uint16_t));

      uint32_t pos_cur[kTwoLevelMaxM];
      bool any_hit = false;
      for (uint32_t t = 0u; t < M_loc; ++t) {
        const uint32_t* ids = self->s1_cand_ids.data() + static_cast<size_t>(t) * cap;
        const uint32_t cnt = self->s1_cand_counts[t];
        const uint32_t* it = std::lower_bound(ids, ids + cnt, v0);
        const uint32_t start = static_cast<uint32_t>(it - ids);
        pos_cur[t] = start;
        const uint16_t bit = static_cast<uint16_t>(1u << t);
        for (uint32_t idx = start; idx < cnt && ids[idx] < v1; ++idx) {
          mask_buf[ids[idx] - v0] |= bit;
          any_hit = true;
        }
      }
      if (!any_hit) return;

      uint16_t active_offs[kS2BucketMax];
      uint16_t active_masks[kS2BucketMax];
      uint32_t nu = 0u;
      uint32_t i = 0u;
      for (; i + 4u <= len; i += 4u) {
        uint64_t w4 = 0ULL;
        std::memcpy(&w4, mask_buf + i, sizeof(w4));
        if (w4 == 0ULL) continue;
        for (uint32_t k = 0u; k < 4u; ++k) {
          const uint16_t m = mask_buf[i + k];
          if (m != 0u) {
            active_offs[nu] = static_cast<uint16_t>(i + k);
            active_masks[nu] = m;
            ++nu;
          }
        }
      }
      for (; i < len; ++i) {
        if (mask_buf[i] != 0u) {
          active_offs[nu] = static_cast<uint16_t>(i);
          active_masks[nu] = mask_buf[i];
          ++nu;
        }
      }

      const uint32_t ng = self->packed.num_groups_128;
      const uint32_t H_pad = self->packed.H_pad;
      const uint32_t hq = H_pad >> 2;
      const uint32_t K = self->packed.top_outl;
      const uint8_t* h2_q = self->packed.h2_q.data();
      const uint16_t* h2_sm = self->packed.h2_sm.data();
      const int8_t* h2_ow = self->packed.h2_out_w.data();
      const float* h2_os = self->packed.h2_out_scale.data();
      const int8_t* sx_xq = self->sx_xq.data();
      const float* sx_xg = self->sx_xg.data();
      const float* sx_xs = self->sx_xs.data();
      const int16_t* sx_xo = self->sx_xo.data();
      const float* sx_xos = self->sx_xos.data();

      uint8_t toks[kTwoLevelMaxM];
      float scores[kTwoLevelMaxM];

      for (uint32_t u = 0u; u < nu; ++u) {
#if defined(__x86_64__) || defined(_M_X64)
        if (ctx->use_avx2 && u + 4u < nu) {
          prefetch_stage2_row(h2_q, h2_sm, h2_ow, hq, ng, K, v0 + active_offs[u + 4u]);
        }
#endif
        const uint32_t r = v0 + active_offs[u];
        uint32_t mb = active_masks[u];
        if ((mb & (mb - 1u)) == 0u) {
          const uint32_t t = static_cast<uint32_t>(__builtin_ctz(mb));
          float sc_val = 0.0f;
          const int8_t* xq = sx_xq + static_cast<size_t>(t) * H_pad;
          const float* xg = sx_xg + static_cast<size_t>(t) * ng;
          const int16_t* xo = sx_xo + static_cast<size_t>(t) * 32u;
#if defined(__x86_64__) || defined(_M_X64)
#if defined(ARCJET_TWO_LEVEL_HAS_AVXVNNI_TARGET)
          if (ctx->use_avx_vnni) {
            sc_val = stage2_one_row_avxvnni(h2_q, h2_sm, h2_ow, h2_os, r, ng, hq, K, xq, xg,
                                            sx_xs[t], xo, sx_xos[t]);
          } else
#endif
              if (ctx->use_avx2) {
            sc_val = stage2_one_row_avx2(h2_q, h2_sm, h2_ow, h2_os, r, ng, hq, K, xq, xg, sx_xs[t],
                                         xo, sx_xos[t]);
          } else
#endif
          {
            sc_val = stage2_one_row_scalar(h2_q, h2_sm, h2_ow, h2_os, r, ng, hq, K, xq, xg,
                                           sx_xs[t], xo, sx_xos[t]);
          }
          self->s2_scores[static_cast<size_t>(t) * cap + pos_cur[t]++] = sc_val;
        } else {
          uint32_t c = 0u;
          while (mb != 0u && c < kTwoLevelMaxM) {
            const uint32_t t = static_cast<uint32_t>(__builtin_ctz(mb));
            mb &= mb - 1u;
            toks[c++] = static_cast<uint8_t>(t);
          }
#if defined(__x86_64__) || defined(_M_X64)
#if defined(ARCJET_TWO_LEVEL_HAS_AVXVNNI_TARGET)
          if (ctx->use_avx_vnni) {
            stage2_multi_row_avxvnni(h2_q, h2_sm, h2_ow, h2_os, r, ng, hq, K, H_pad, sx_xq, sx_xg,
                                     sx_xs, sx_xo, sx_xos, toks, c, scores);
          } else
#endif
              if (ctx->use_avx2) {
            stage2_multi_row_avx2(h2_q, h2_sm, h2_ow, h2_os, r, ng, hq, K, H_pad, sx_xq, sx_xg,
                                  sx_xs, sx_xo, sx_xos, toks, c, scores);
          } else
#endif
          {
            stage2_multi_row_scalar(h2_q, h2_sm, h2_ow, h2_os, r, ng, hq, K, H_pad, sx_xq, sx_xg,
                                    sx_xs, sx_xo, sx_xos, toks, c, scores);
          }
          for (uint32_t j = 0u; j < c; ++j) {
            const uint32_t t = toks[j];
            self->s2_scores[static_cast<size_t>(t) * cap + pos_cur[t]++] = scores[j];
          }
        }
      }
    };
    const_cast<RingCorePool&>(impl_->pool).run(nbuckets, s2_bucket_fn, &sbctx);
  }

  // Stage 2b: Parallel top-K2 selection per token + deterministic lowest-Stage-2 forced eviction!
  struct S2SelectCtx {
    const Impl* self;
    uint32_t k2_eff;
    const uint32_t* forced_row_ids;
  };
  S2SelectCtx selctx{impl_.get(), k2_eff, opts.forced_row_ids};
  auto s2_select_fn = [](void* raw, uint32_t t, uint32_t) {
    auto* ctx = static_cast<S2SelectCtx*>(raw);
    const Impl* self = ctx->self;
    const uint32_t V = self->packed.V;
    const uint32_t cap = self->s1_cand_cap;
    const uint32_t m_cnt = self->s1_cand_counts[t];
    const uint32_t kk2 = std::min<uint32_t>(ctx->k2_eff, m_cnt);
    self->s3_kk2[t] = kk2;

    const uint32_t* ids = self->s1_cand_ids.data() + static_cast<size_t>(t) * cap;
    const float* s2 = self->s2_scores.data() + static_cast<size_t>(t) * cap;
    auto* pairs = self->s2_pairs.data() + static_cast<size_t>(t) * cap;
    for (uint32_t i = 0u; i < m_cnt; ++i) {
      pairs[i] = {s2[i], ids[i]};
    }
    auto pair_better = [](const std::pair<float, uint32_t>& a,
                          const std::pair<float, uint32_t>& b) noexcept {
      const bool a_nan = std::isnan(a.first);
      const bool b_nan = std::isnan(b.first);
      if (a_nan != b_nan) return !a_nan;
      return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    };
    if (kk2 < m_cnt) {
      std::nth_element(pairs, pairs + kk2, pairs + m_cnt, pair_better);
    }

    uint32_t* row_ids = self->s3_row_ids.data() + static_cast<size_t>(t) * self->cfg.max_k2;
    for (uint32_t i = 0u; i < kk2; ++i) row_ids[i] = pairs[i].second;

    if (ctx->forced_row_ids != nullptr && ctx->forced_row_ids[t] < V && kk2 > 0u) {
      const uint32_t fid = ctx->forced_row_ids[t];
      bool found = false;
      uint32_t worst_i = 0u;
      for (uint32_t i = 0u; i < kk2; ++i) {
        if (row_ids[i] == fid) {
          found = true;
          break;
        }
        if (i > 0u && pair_better(pairs[worst_i], pairs[i])) {
          worst_i = i;
        }
      }
      if (!found) {
        row_ids[worst_i] = fid;
      }
    }
  };
  const_cast<RingCorePool&>(impl_->pool).run(M, s2_select_fn, &selctx);

  // Stage 3a: Build row-sorted cross-token worklist (deduplicates identical candidate row_ids
  // across all M tokens AND groups rows in the same 8-row W8_XE/W4_XE block for L2 reuse!).
  uint32_t total_s3 = 0u;
  uint64_t* keys = impl_->s3_keys.data();
  for (uint32_t t = 0u; t < M; ++t) {
    const uint32_t kk2 = impl_->s3_kk2[t];
    const uint32_t* row_ids = impl_->s3_row_ids.data() + static_cast<size_t>(t) * impl_->cfg.max_k2;
    for (uint32_t i = 0u; i < kk2; ++i) {
      keys[total_s3++] = (static_cast<uint64_t>(row_ids[i]) << 16u) |
                         (static_cast<uint64_t>(t) << 8u) | static_cast<uint64_t>(i);
    }
  }
  std::sort(keys, keys + total_s3);

  uint32_t num_groups = 0u;
  Impl::S3RowGroup* groups = impl_->s3_groups.data();
  for (uint32_t idx = 0u; idx < total_s3;) {
    const uint32_t r = static_cast<uint32_t>(keys[idx] >> 16u);
    const uint32_t start = idx;
    ++idx;
    while (idx < total_s3 && static_cast<uint32_t>(keys[idx] >> 16u) == r) ++idx;
    groups[num_groups++] = {r, start, idx - start};
  }

  // Stage 3b: Parallel exact W8_XE / W4_XE dot products across ALL ring cores (even for M = 1!).
  if (num_groups > 0u) {
    const uint32_t task_groups =
        std::clamp<uint32_t>((num_groups + nw * 2u - 1u) / (nw * 2u), 1u, 8u);
    const uint32_t num_s3_tasks = (num_groups + task_groups - 1u) / task_groups;
    struct S3DotCtx {
      const Impl* self;
      const float* X;
      uint32_t num_groups;
      uint32_t task_groups;
      bool use_avx2;
    };
    S3DotCtx sdctx{impl_.get(), X, num_groups, task_groups, use_avx2};
    auto s3_dot_fn = [](void* raw, uint32_t ti, uint32_t) {
      auto* ctx = static_cast<S3DotCtx*>(raw);
      const Impl* self = ctx->self;
      const uint32_t V = self->packed.V;
      const uint32_t H = self->packed.H;
      const uint32_t H_pad = self->packed.H_pad;
      const uint32_t max_k2 = self->cfg.max_k2;
      const bool has_subset = !self->packed.subset_ids.empty();
      const uint64_t* karr = self->s3_keys.data();
      const Impl::S3RowGroup* garr = self->s3_groups.data();

      const uint32_t g0 = ti * ctx->task_groups;
      const uint32_t g1 = std::min<uint32_t>(ctx->num_groups, g0 + ctx->task_groups);

      const float* x_raw[kTwoLevelMaxM];
      const float* x_tr[kTwoLevelMaxM];
      uint8_t toks[kTwoLevelMaxM];
      uint8_t slots[kTwoLevelMaxM];
      float dots[kTwoLevelMaxM];

      for (uint32_t g = g0; g < g1; ++g) {
#if defined(__x86_64__) || defined(_M_X64)
        if (ctx->use_avx2 && g + 1u < g1) {
          prefetch_exact_xe_row_head(self->src_data, self->src_dtype, garr[g + 1u].row_id, V, H,
                                     self->src_gs_shift);
        }
#endif
        const auto& grp = garr[g];
        const uint32_t r = grp.row_id;
        const uint32_t tok_id = has_subset ? self->packed.subset_ids[r] : r;
        for (uint32_t off = 0u; off < grp.count; off += kTwoLevelMaxM) {
          const uint32_t c = std::min<uint32_t>(kTwoLevelMaxM, grp.count - off);
          for (uint32_t j = 0u; j < c; ++j) {
            const uint64_t k = karr[grp.start + off + j];
            const uint32_t t = static_cast<uint32_t>((k >> 8u) & 0xFFu);
            toks[j] = static_cast<uint8_t>(t);
            slots[j] = static_cast<uint8_t>(k & 0xFFu);
            x_raw[j] = ctx->X + static_cast<size_t>(t) * H;
            x_tr[j] = self->sx_x_trans.data() + static_cast<size_t>(t) * H_pad;
          }
          (void)x_tr;
          if (self->src_dtype == ArcjetDType::W4_XE) {
#if defined(__x86_64__) || defined(_M_X64)
            if (ctx->use_avx2) {
              exact_w4_xe_row_dots_avx2(self->src_data, x_raw, c, r, V, H, self->src_gs_shift,
                                        self->src_has_zp, dots);
            } else
#endif
            {
              exact_w4_xe_row_dots_scalar(self->src_data, x_raw, c, r, V, H, self->src_gs_shift,
                                          self->src_has_zp, dots);
            }
          } else {
#if defined(__x86_64__) || defined(_M_X64)
            if (ctx->use_avx2) {
              exact_w8_xe_row_dots_avx2(self->src_data, x_raw, x_tr, c, r, V, H,
                                        self->src_gs_shift, dots);
            } else
#endif
            {
              exact_w8_xe_row_dots_scalar(self->src_data, x_raw, c, r, V, H, self->src_gs_shift,
                                          dots);
            }
          }
          for (uint32_t j = 0u; j < c; ++j) {
            self->s3_sorted[static_cast<size_t>(toks[j]) * max_k2 + slots[j]] = {tok_id, dots[j]};
          }
        }
      }
    };
    const_cast<RingCorePool&>(impl_->pool).run(num_s3_tasks, s3_dot_fn, &sdctx);
  }

  // Stage 3c: Sort exact K2 candidates descending and write caller output buffers (zero alloc!).
  struct S3FinCtx {
    const Impl* self;
    TwoLevelHeadCpuOutput* out;
  };
  S3FinCtx sfctx{impl_.get(), &out};
  auto s3_fin_fn = [](void* raw, uint32_t t, uint32_t) {
    auto* ctx = static_cast<S3FinCtx*>(raw);
    const Impl* self = ctx->self;
    const uint32_t kk2 = self->s3_kk2[t];
    TwoLevelHeadCandidate* sorted =
        self->s3_sorted.data() + static_cast<size_t>(t) * self->cfg.max_k2;

    std::sort(sorted, sorted + kk2,
              [](const TwoLevelHeadCandidate& a, const TwoLevelHeadCandidate& b) {
                const bool a_nan = std::isnan(a.logit);
                const bool b_nan = std::isnan(b.logit);
                if (a_nan != b_nan) return !a_nan;
                return (a.logit != b.logit) ? (a.logit > b.logit) : (a.token_id < b.token_id);
              });

    if (ctx->out->argmax_ids != nullptr) {
      ctx->out->argmax_ids[t] = (kk2 > 0u) ? sorted[0].token_id : kTwoLevelInvalidTokenId;
    }
    if (ctx->out->argmax_logits != nullptr) {
      ctx->out->argmax_logits[t] =
          (kk2 > 0u) ? sorted[0].logit : -std::numeric_limits<float>::infinity();
    }
    if (ctx->out->topk_counts != nullptr) {
      ctx->out->topk_counts[t] = kk2;
    }
    if (ctx->out->topk != nullptr) {
      TwoLevelHeadCandidate* dst =
          ctx->out->topk + static_cast<size_t>(t) * ctx->out->topk_stride;
      for (uint32_t i = 0u; i < kk2; ++i) dst[i] = sorted[i];
      for (uint32_t i = kk2; i < ctx->out->topk_stride; ++i) {
        dst[i] = {kTwoLevelInvalidTokenId, -std::numeric_limits<float>::infinity()};
      }
    }
    if (ctx->out->full_logits_scatter != nullptr) {
      const uint32_t stride = ctx->out->scatter_vocab_stride;
      float* sc = ctx->out->full_logits_scatter + static_cast<size_t>(t) * stride;
      const float neg_inf = -std::numeric_limits<float>::infinity();
      for (uint32_t v = 0u; v < stride; ++v) sc[v] = neg_inf;
      for (uint32_t i = 0u; i < kk2; ++i) {
        if (sorted[i].token_id < stride) {
          sc[sorted[i].token_id] = sorted[i].logit;
        }
      }
    }
  };
  // Bypass 14-core thread-pool barrier when sorting <= 16 x 128 in-L1 candidates without scatter!
  if (out.full_logits_scatter == nullptr) {
    for (uint32_t t = 0u; t < M; ++t) {
      s3_fin_fn(&sfctx, t, 0u);
    }
  } else {
    const_cast<RingCorePool&>(impl_->pool).run(M, s3_fin_fn, &sfctx);
  }

  return Result<void>::Ok();
}

bool TwoLevelScreenedHead::is_initialized() const noexcept { return impl_->initialized; }
const TwoLevelHeadConfig& TwoLevelScreenedHead::config() const noexcept { return impl_->cfg; }
const TwoLevelHeadPackedHost& TwoLevelScreenedHead::packed_host() const noexcept {
  return impl_->packed;
}
ArcjetDType TwoLevelScreenedHead::source_dtype() const noexcept { return impl_->src_dtype; }
uint16_t TwoLevelScreenedHead::source_group_size() const noexcept {
  return static_cast<uint16_t>(impl_->src_gs);
}
bool TwoLevelScreenedHead::source_has_zero_point() const noexcept { return impl_->src_has_zp; }
uint32_t TwoLevelScreenedHead::num_worker_threads() const noexcept { return impl_->pool.size(); }
const std::vector<int>& TwoLevelScreenedHead::pinned_cpus() const noexcept {
  return impl_->pool.pinned_cpus();
}
uint64_t TwoLevelScreenedHead::total_host_bytes() const noexcept { return impl_->total_host_bytes; }
bool TwoLevelScreenedHead::cpu_avx2_available() const noexcept { return host_has_avx2_fma_f16c(); }
bool TwoLevelScreenedHead::cpu_avx_vnni_available() const noexcept { return host_has_avx_vnni(); }

// ============================================================================
// GPU Xe `USM_Device` Sidecar Upload, Scratchpad & Dispatcher (`M = 1..8`)
// ============================================================================
size_t two_level_head_packed_device_bytes(const TwoLevelHeadPackedHost& packed) noexcept {
  TwoLevelDeviceLayout lay{};
  if (!compute_two_level_device_layout(packed, lay)) return 0u;
  return static_cast<size_t>(lay.total_bytes);
}

Result<void> upload_two_level_head_to_device(runtime::ZeArenaAllocator* alloc,
                                             const TwoLevelHeadPackedHost& packed,
                                             const QuantMatrixView& w_full,
                                             TwoLevelHeadDeviceBuffer& out) {
  out = TwoLevelHeadDeviceBuffer{};
  TwoLevelDeviceLayout lay{};
  if (!compute_two_level_device_layout(packed, lay)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "upload_two_level_head_to_device: invalid or oversized packed host");
  }
  uint32_t w_gs = 0u, w_gs_shift = 0u;
  if (!effective_src_gs(w_full, w_gs, w_gs_shift) || w_full.rows != packed.V ||
      w_full.cols != packed.H) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "upload_two_level_head_to_device: w_full shape/dtype mismatch");
  }
  if (alloc == nullptr) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "upload_two_level_head_to_device: null ZeArenaAllocator");
  }

  auto ares = alloc->alloc_device_arena(lay.total_bytes, /*zero_fill=*/false);
  if (!ares.ok()) return Result<void>::Err(ares.error(), ares.message());
  void* arena = ares.value();
  auto* base = static_cast<uint8_t*>(arena);
  auto cleanup = [&]() noexcept { alloc->free_device_arena(arena); };

  auto upload_part = [&](uint64_t off, const void* src, uint64_t bytes) -> Result<void> {
    if (bytes == 0ULL) return Result<void>::Ok();
    return alloc->upload_to_device(base + off, src, static_cast<size_t>(bytes));
  };

  Result<void> r = upload_part(lay.off_h1_bits, packed.h1_gpu_bits.data(), lay.bytes_h1_bits);
  if (r.ok()) r = upload_part(lay.off_h1_out, packed.h1_out_masks.data(), lay.bytes_h1_out);
  if (r.ok()) r = upload_part(lay.off_h1_alpha, packed.h1_alpha.data(), lay.bytes_h1_alpha);
  if (r.ok()) r = upload_part(lay.off_h2_q, packed.h2_q.data(), lay.bytes_h2_q);
  if (r.ok()) r = upload_part(lay.off_h2_sm, packed.h2_sm.data(), lay.bytes_h2_sm);
  if (r.ok()) r = upload_part(lay.off_h2_out_w, packed.h2_out_w.data(), lay.bytes_h2_out_w);
  if (r.ok()) {
    r = upload_part(lay.off_h2_out_scale, packed.h2_out_scale.data(), lay.bytes_h2_out_scale);
  }
  if (r.ok()) r = upload_part(lay.off_ocols, packed.outlier_cols.data(), lay.bytes_ocols);
  if (r.ok()) r = upload_part(lay.off_subset, packed.subset_ids.data(), lay.bytes_subset);
  if (!r.ok()) {
    cleanup();
    return r;
  }
  alloc->record_arena_upload_complete(arena);

  out.arena_buf = arena;
  out.arena_bytes = static_cast<size_t>(lay.total_bytes);
  out.view.h1_gpu_bits_dev = reinterpret_cast<const uint32_t*>(base + lay.off_h1_bits);
  out.view.h1_out_masks_dev = reinterpret_cast<const uint32_t*>(base + lay.off_h1_out);
  out.view.h1_alpha_dev = reinterpret_cast<const float*>(base + lay.off_h1_alpha);
  out.view.h2_q_dev = base + lay.off_h2_q;
  out.view.h2_sm_dev = reinterpret_cast<const uint16_t*>(base + lay.off_h2_sm);
  out.view.h2_out_w_dev =
      (lay.bytes_h2_out_w > 0ULL) ? reinterpret_cast<const int8_t*>(base + lay.off_h2_out_w)
                                  : nullptr;
  out.view.h2_out_scale_dev = reinterpret_cast<const float*>(base + lay.off_h2_out_scale);
  out.view.outlier_cols_dev =
      (lay.bytes_ocols > 0ULL) ? reinterpret_cast<const uint32_t*>(base + lay.off_ocols) : nullptr;
  out.view.subset_ids_dev =
      (lay.bytes_subset > 0ULL) ? reinterpret_cast<const uint32_t*>(base + lay.off_subset)
                                : nullptr;
  out.view.w_full = w_full;
  out.view.V = packed.V;
  out.view.H = packed.H;
  out.view.H_pad = packed.H_pad;
  out.view.num_groups_128 = packed.num_groups_128;
  out.view.top_outl = packed.top_outl;
  out.view.h1_alpha_mean = packed.h1_alpha_mean;
  return Result<void>::Ok();
}

void free_two_level_head_device_buffer(runtime::ZeArenaAllocator* alloc,
                                       TwoLevelHeadDeviceBuffer& buf) noexcept {
  if (alloc != nullptr && buf.arena_buf != nullptr) {
    alloc->free_device_arena(buf.arena_buf);
  }
  buf = TwoLevelHeadDeviceBuffer{};
}

size_t two_level_head_gpu_scratch_bytes(uint32_t V,
                                        uint32_t H,
                                        uint32_t max_m,
                                        uint32_t max_k1_cap,
                                        uint32_t max_k2) noexcept {
  TwoLevelGpuScratchLayout lay{};
  if (!compute_two_level_gpu_scratch_layout(V, H, max_m, max_k1_cap, max_k2, lay)) return 0u;
  return static_cast<size_t>(lay.total_bytes);
}

Result<void> alloc_two_level_head_gpu_scratch(runtime::ZeArenaAllocator* alloc,
                                              uint32_t V,
                                              uint32_t H,
                                              uint32_t max_m,
                                              uint32_t max_k1_cap,
                                              uint32_t max_k2,
                                              TwoLevelHeadGpuScratch& scratch) {
  scratch = TwoLevelHeadGpuScratch{};
  TwoLevelGpuScratchLayout lay{};
  if (!compute_two_level_gpu_scratch_layout(V, H, max_m, max_k1_cap, max_k2, lay)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "alloc_two_level_head_gpu_scratch: invalid dimensions");
  }
  if (alloc == nullptr) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "alloc_two_level_head_gpu_scratch: null ZeArenaAllocator");
  }
  auto ares = alloc->alloc_device_arena(lay.total_bytes, /*zero_fill=*/true);
  if (!ares.ok()) return Result<void>::Err(ares.error(), ares.message());
  auto* base = static_cast<uint8_t*>(ares.value());

  scratch.device_buf = ares.value();
  scratch.device_bytes = static_cast<size_t>(lay.total_bytes);
  scratch.max_rows = V;
  scratch.max_cols = H;
  scratch.max_m = max_m;
  scratch.max_k1_cap = max_k1_cap;
  scratch.max_k2 = max_k2;
  scratch.x_q_dev = reinterpret_cast<int8_t*>(base + lay.off_x_q);
  scratch.x_s_dev = reinterpret_cast<float*>(base + lay.off_x_s);
  scratch.x_g_dev = reinterpret_cast<float*>(base + lay.off_x_g);
  scratch.x_o_dev = reinterpret_cast<int16_t*>(base + lay.off_x_o);
  scratch.x_os_dev = reinterpret_cast<float*>(base + lay.off_x_os);
  scratch.lut_i16_dev = reinterpret_cast<int16_t*>(base + lay.off_lut_i16);
  scratch.out_lut_dev = reinterpret_cast<float*>(base + lay.off_out_lut);
  scratch.s1_scores_dev = reinterpret_cast<float*>(base + lay.off_s1_scores);
  scratch.s1_minmax_dev = reinterpret_cast<uint32_t*>(base + lay.off_s1_minmax);
  scratch.s1_hist_dev = reinterpret_cast<uint32_t*>(base + lay.off_s1_hist);
  scratch.s1_cut_bin_dev = reinterpret_cast<uint32_t*>(base + lay.off_s1_cut_bin);
  scratch.s1_eq_budget_dev = reinterpret_cast<uint32_t*>(base + lay.off_s1_eq_budget);
  scratch.s1_eq_used_dev = reinterpret_cast<uint32_t*>(base + lay.off_s1_eq_used);
  scratch.s1_cand_ids_dev = reinterpret_cast<uint32_t*>(base + lay.off_s1_cand_ids);
  scratch.s1_count_dev = reinterpret_cast<uint32_t*>(base + lay.off_s1_count);
  scratch.s2_scores_dev = reinterpret_cast<float*>(base + lay.off_s2_scores);
  scratch.topk_part_val_dev = reinterpret_cast<float*>(base + lay.off_topk_val);
  scratch.topk_part_id_dev = reinterpret_cast<uint32_t*>(base + lay.off_topk_id);
  scratch.cand_ids_dev = reinterpret_cast<uint32_t*>(base + lay.off_cand_ids);
  scratch.cand_logits_dev = reinterpret_cast<float*>(base + lay.off_cand_logits);
  return Result<void>::Ok();
}

void free_two_level_head_gpu_scratch(runtime::ZeArenaAllocator* alloc,
                                     TwoLevelHeadGpuScratch& scratch) noexcept {
  if (alloc != nullptr && scratch.device_buf != nullptr) {
    alloc->free_device_arena(scratch.device_buf);
  }
  scratch = TwoLevelHeadGpuScratch{};
}

namespace {
inline const char* two_level_stage1_bm_kernel_name(uint32_t chunk) noexcept {
  switch (chunk) {
    case 1u: return "lm_head_2lvl_stage1_bm1_kernel";
    case 2u: return "lm_head_2lvl_stage1_bm2_kernel";
    case 3u: return "lm_head_2lvl_stage1_bm3_kernel";
    case 4u: return "lm_head_2lvl_stage1_bm4_kernel";
    case 5u: return "lm_head_2lvl_stage1_bm5_kernel";
    case 6u: return "lm_head_2lvl_stage1_bm6_kernel";
    case 7u: return "lm_head_2lvl_stage1_bm7_kernel";
    default: return "lm_head_2lvl_stage1_bm8_kernel";
  }
}
}  // namespace

bool plan_two_level_gpu_dispatch(uint32_t V,
                                 uint32_t M,
                                 uint32_t K1,
                                 uint32_t K2,
                                 uint32_t scratch_max_m,
                                 uint32_t scratch_max_k1_cap,
                                 uint32_t scratch_max_k2,
                                 TwoLevelGpuDispatchPlan& plan) noexcept {
  plan = TwoLevelGpuDispatchPlan{};
  if (V == 0u || M == 0u || M > kTwoLevelGpuMaxM || M > scratch_max_m || K2 == 0u ||
      scratch_max_k1_cap == 0u || scratch_max_k2 == 0u) {
    return false;
  }
  const uint32_t max_k1_cap = std::min<uint32_t>(V, scratch_max_k1_cap);
  const uint32_t k1_eff = std::max<uint32_t>(1u, std::min<uint32_t>({K1, V, max_k1_cap}));
  const uint32_t k2_eff =
      std::max<uint32_t>(1u, std::min<uint32_t>({K2, k1_eff, scratch_max_k2, kTwoLevelMaxK2}));
  const uint32_t nb_cnt = (V + 7u) >> 3;
  const uint32_t total_wg64 = (nb_cnt + 7u) >> 3;

  plan.M = M;
  plan.k1_eff = k1_eff;
  plan.k2_eff = k2_eff;
  plan.max_k1_cap = max_k1_cap;
  plan.gx_s1 = std::max<uint32_t>(1u, (total_wg64 + 3u) >> 2);
  plan.gx_hist = std::min<uint32_t>(64u, std::max<uint32_t>(1u, (V + 255u) / 256u));
  plan.gx_s2 = std::min<uint32_t>(128u, std::max<uint32_t>(1u, (max_k1_cap + 7u) / 8u));
  plan.topk_groups = std::min<uint32_t>(
      kTwoLevelTopKGroups, std::max<uint32_t>(1u, (max_k1_cap + 127u) / 128u));
  plan.gx_s3 = std::max<uint32_t>(1u, (k2_eff + 7u) / 8u);

  uint32_t num_slices = 0u;
  for (uint32_t row_off = 0u; row_off < M; row_off += kTwoLevelGpuStage1MaxChunk) {
    const uint32_t chunk = std::min<uint32_t>(kTwoLevelGpuStage1MaxChunk, M - row_off);
    plan.stage1_slices[num_slices++] = {row_off, chunk, two_level_stage1_bm_kernel_name(chunk)};
  }
  plan.num_stage1_slices = num_slices;
  return true;
}

Result<void> lm_head_two_level_gpu_f32(const XeExecContext& exec,
                                       const TwoLevelHeadMatrixView& view,
                                       const float* X_dev,
                                       uint32_t M,
                                       uint32_t K1,
                                       uint32_t K2,
                                       const TwoLevelHeadGpuScratch& scratch,
                                       uint32_t* cand_ids_out_dev,
                                       float* cand_logits_out_dev,
                                       uint32_t* argmax_out_dev,
                                       const uint32_t* forced_row_ids_dev,
                                       float* scatter_logits_out_dev,
                                       uint32_t scatter_vocab_stride) {
  if (M == 0u) return Result<void>::Ok();
  if (M > kTwoLevelGpuMaxM || K2 == 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "lm_head_two_level_gpu_f32: M must be in 1..16 and K2 > 0");
  }
  uint32_t w_gs = 0u, w_gs_shift = 0u;
  if (!effective_src_gs(view.w_full, w_gs, w_gs_shift)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "lm_head_two_level_gpu_f32: unsupported w_full dtype/group_size");
  }
#ifndef ARCJET_ENABLE_GPU
  (void)exec;
  (void)view;
  (void)X_dev;
  (void)K1;
  (void)scratch;
  (void)cand_ids_out_dev;
  (void)cand_logits_out_dev;
  (void)argmax_out_dev;
  (void)forced_row_ids_dev;
  (void)scatter_logits_out_dev;
  (void)scatter_vocab_stride;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  uint32_t* eff_cand_ids_dev =
      (cand_ids_out_dev != nullptr) ? cand_ids_out_dev : scratch.cand_ids_dev;
  float* eff_cand_logits_dev =
      (cand_logits_out_dev != nullptr) ? cand_logits_out_dev : scratch.cand_logits_dev;
  TwoLevelGpuDispatchPlan plan{};
  if (!exec.modules || !view.h1_gpu_bits_dev || !view.h1_out_masks_dev || !view.h1_alpha_dev ||
      !view.h2_q_dev || !view.h2_sm_dev || !view.h2_out_scale_dev || !view.w_full.data ||
      !X_dev || !eff_cand_ids_dev || !eff_cand_logits_dev || view.V == 0u || view.H == 0u ||
      view.H_pad < view.H || (view.H_pad & 127u) != 0u ||
      view.num_groups_128 != (view.H_pad >> 7) || view.top_outl > kTwoLevelMaxOutliers ||
      (view.top_outl > 0u && (!view.h2_out_w_dev || !view.outlier_cols_dev)) ||
      view.w_full.rows != view.V || view.w_full.cols != view.H || scratch.device_buf == nullptr ||
      scratch.max_rows < view.V || scratch.max_cols < view.H ||
      !plan_two_level_gpu_dispatch(view.V, M, K1, K2, scratch.max_m, scratch.max_k1_cap,
                                   scratch.max_k2, plan)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "lm_head_two_level_gpu_f32: invalid arguments or scratch too small");
  }

  // CODING_STANDARDS §2.3: force auto_barrier = true on ALL intermediate launches,
  // honoring caller's exec.auto_barrier ONLY on the final launch.
  XeExecContext internal_exec = exec;
  internal_exec.auto_barrier = true;

  const uint32_t V = view.V;
  const uint32_t H = view.H;
  const uint32_t H_pad = view.H_pad;
  const uint32_t ng = view.num_groups_128;
  const uint32_t ngrp4 = H_pad >> 2;
  const uint32_t max_k1_cap = plan.max_k1_cap;
  const uint32_t k1_eff = plan.k1_eff;
  const uint32_t k2_eff = plan.k2_eff;
  const uint32_t gx_s1 = plan.gx_s1;
  const uint32_t gx_hist = plan.gx_hist;

  // Stage 0: Prep X + LUT16 + outlier LUT + clear hist/minmax/counters
  {
    auto kr = exec.modules->get_kernel(kTwoLevelModuleName, "lm_head_2lvl_prep_x_kernel");
    if (!kr.ok()) return Result<void>::Err(kr.error(), kr.message());
    ze_kernel_handle_t k = kr.value();
    uint32_t a = 0u;
    auto r = detail::set_arg(k, a++, X_dev);
    if (r.ok()) r = detail::set_arg(k, a++, view.outlier_cols_dev);
    if (r.ok()) r = detail::set_arg(k, a++, scratch.x_q_dev);
    if (r.ok()) r = detail::set_arg(k, a++, scratch.x_s_dev);
    if (r.ok()) r = detail::set_arg(k, a++, scratch.x_g_dev);
    if (r.ok()) r = detail::set_arg(k, a++, scratch.x_o_dev);
    if (r.ok()) r = detail::set_arg(k, a++, scratch.x_os_dev);
    if (r.ok()) r = detail::set_arg(k, a++, scratch.lut_i16_dev);
    if (r.ok()) r = detail::set_arg(k, a++, scratch.out_lut_dev);
    if (r.ok()) r = detail::set_arg(k, a++, scratch.s1_minmax_dev);
    if (r.ok()) r = detail::set_arg(k, a++, scratch.s1_hist_dev);
    if (r.ok()) r = detail::set_arg(k, a++, scratch.s1_eq_used_dev);
    if (r.ok()) r = detail::set_arg(k, a++, scratch.s1_count_dev);
    if (r.ok()) r = detail::set_arg(k, a++, M);
    if (r.ok()) r = detail::set_arg(k, a++, H);
    if (r.ok()) r = detail::set_arg(k, a++, H_pad);
    if (r.ok()) r = detail::set_arg(k, a++, view.top_outl);
    if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, k, 1u, 64u, M, 1u);
    if (!r.ok()) return r;
  }

  // Stage 1: Exact 4-stripe dp4a 1-bit + 32-outlier LUT8 scan in <= 8-row slices
  // (1 slice for M = 1..8, 2 slices for M = 9..16; zero GRF spills on arl-h).
  for (uint32_t si = 0u; si < plan.num_stage1_slices; ++si) {
    const TwoLevelGpuStage1Slice& sl = plan.stage1_slices[si];
    auto kr = exec.modules->get_kernel(kTwoLevelModuleName, sl.kernel_name);
    if (!kr.ok()) return Result<void>::Err(kr.error(), kr.message());
    ze_kernel_handle_t k = kr.value();
    const int16_t* lut_ptr =
        scratch.lut_i16_dev + static_cast<size_t>(sl.row_offset) * ngrp4 * 16u;
    const float* olut_ptr = scratch.out_lut_dev + static_cast<size_t>(sl.row_offset) * 128u;
    const float* xs_ptr = scratch.x_s_dev + sl.row_offset;
    float* s1_ptr = scratch.s1_scores_dev + static_cast<size_t>(sl.row_offset) * V;
    uint32_t* mm_ptr = scratch.s1_minmax_dev + static_cast<size_t>(sl.row_offset) * 2u;
    uint32_t a = 0u;
    auto r = detail::set_arg(k, a++, view.h1_gpu_bits_dev);
    if (r.ok()) r = detail::set_arg(k, a++, view.h1_out_masks_dev);
    if (r.ok()) r = detail::set_arg(k, a++, view.h1_alpha_dev);
    if (r.ok()) r = detail::set_arg(k, a++, lut_ptr);
    if (r.ok()) r = detail::set_arg(k, a++, olut_ptr);
    if (r.ok()) r = detail::set_arg(k, a++, xs_ptr);
    if (r.ok()) r = detail::set_arg(k, a++, s1_ptr);
    if (r.ok()) r = detail::set_arg(k, a++, mm_ptr);
    if (r.ok()) r = detail::set_arg(k, a++, sl.row_count);
    if (r.ok()) r = detail::set_arg(k, a++, V);
    if (r.ok()) r = detail::set_arg(k, a++, H_pad);
    if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, k, gx_s1, 64u, 1u, 1u);
    if (!r.ok()) return r;
  }

  // Stage 1b: 2,048-bin SLM histogram
  {
    auto kr = exec.modules->get_kernel(kTwoLevelModuleName, "lm_head_2lvl_hist_kernel");
    if (!kr.ok()) return Result<void>::Err(kr.error(), kr.message());
    ze_kernel_handle_t k = kr.value();
    uint32_t a = 0u;
    auto r = detail::set_arg(k, a++, scratch.s1_scores_dev);
    if (r.ok()) r = detail::set_arg(k, a++, scratch.s1_minmax_dev);
    if (r.ok()) r = detail::set_arg(k, a++, scratch.s1_hist_dev);
    if (r.ok()) r = detail::set_arg(k, a++, V);
    if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, k, gx_hist, 64u, M, 1u);
    if (!r.ok()) return r;
  }

  // Stage 1c: Cutoff bin, tie-safe budget & forced_row_ids slot-0 pre-seed
  {
    auto kr = exec.modules->get_kernel(kTwoLevelModuleName, "lm_head_2lvl_hist_cutoff_kernel");
    if (!kr.ok()) return Result<void>::Err(kr.error(), kr.message());
    ze_kernel_handle_t k = kr.value();
    uint32_t a = 0u;
    auto r = detail::set_arg(k, a++, scratch.s1_hist_dev);
    if (r.ok()) r = detail::set_arg(k, a++, scratch.s1_cut_bin_dev);
    if (r.ok()) r = detail::set_arg(k, a++, scratch.s1_eq_budget_dev);
    if (r.ok()) r = detail::set_arg(k, a++, forced_row_ids_dev);
    if (r.ok()) r = detail::set_arg(k, a++, scratch.s1_cand_ids_dev);
    if (r.ok()) r = detail::set_arg(k, a++, scratch.s1_count_dev);
    if (r.ok()) r = detail::set_arg(k, a++, V);
    if (r.ok()) r = detail::set_arg(k, a++, k1_eff);
    if (r.ok()) r = detail::set_arg(k, a++, max_k1_cap);
    if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, k, 1u, 64u, M, 1u);
    if (!r.ok()) return r;
  }

  // Stage 1d: Compact surviving row IDs
  {
    auto kr = exec.modules->get_kernel(kTwoLevelModuleName, "lm_head_2lvl_collect_s1_kernel");
    if (!kr.ok()) return Result<void>::Err(kr.error(), kr.message());
    ze_kernel_handle_t k = kr.value();
    uint32_t a = 0u;
    auto r = detail::set_arg(k, a++, scratch.s1_scores_dev);
    if (r.ok()) r = detail::set_arg(k, a++, scratch.s1_minmax_dev);
    if (r.ok()) r = detail::set_arg(k, a++, scratch.s1_cut_bin_dev);
    if (r.ok()) r = detail::set_arg(k, a++, scratch.s1_eq_budget_dev);
    if (r.ok()) r = detail::set_arg(k, a++, scratch.s1_eq_used_dev);
    if (r.ok()) r = detail::set_arg(k, a++, forced_row_ids_dev);
    if (r.ok()) r = detail::set_arg(k, a++, scratch.s1_cand_ids_dev);
    if (r.ok()) r = detail::set_arg(k, a++, scratch.s1_count_dev);
    if (r.ok()) r = detail::set_arg(k, a++, V);
    if (r.ok()) r = detail::set_arg(k, a++, max_k1_cap);
    if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, k, gx_hist, 64u, M, 1u);
    if (!r.ok()) return r;
  }

  // Stage 2: Sparse 2-bit asymmetric g128 + INT8 outlier rescore
  {
    auto kr = exec.modules->get_kernel(kTwoLevelModuleName, "lm_head_2lvl_stage2_kernel");
    if (!kr.ok()) return Result<void>::Err(kr.error(), kr.message());
    ze_kernel_handle_t k = kr.value();
    const auto* h2_q_u32 = reinterpret_cast<const uint32_t*>(view.h2_q_dev);
    uint32_t a = 0u;
    auto r = detail::set_arg(k, a++, h2_q_u32);
    if (r.ok()) r = detail::set_arg(k, a++, view.h2_sm_dev);
    if (r.ok()) r = detail::set_arg(k, a++, view.h2_out_w_dev);
    if (r.ok()) r = detail::set_arg(k, a++, view.h2_out_scale_dev);
    if (r.ok()) r = detail::set_arg(k, a++, scratch.x_q_dev);
    if (r.ok()) r = detail::set_arg(k, a++, scratch.x_g_dev);
    if (r.ok()) r = detail::set_arg(k, a++, scratch.x_s_dev);
    if (r.ok()) r = detail::set_arg(k, a++, scratch.x_o_dev);
    if (r.ok()) r = detail::set_arg(k, a++, scratch.x_os_dev);
    if (r.ok()) r = detail::set_arg(k, a++, scratch.s1_cand_ids_dev);
    if (r.ok()) r = detail::set_arg(k, a++, scratch.s1_count_dev);
    if (r.ok()) r = detail::set_arg(k, a++, scratch.s2_scores_dev);
    if (r.ok()) r = detail::set_arg(k, a++, H_pad);
    if (r.ok()) r = detail::set_arg(k, a++, ng);
    if (r.ok()) r = detail::set_arg(k, a++, view.top_outl);
    if (r.ok()) r = detail::set_arg(k, a++, max_k1_cap);
    if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, k, plan.gx_s2, 64u, M, 1u);
    if (!r.ok()) return r;
  }

  // Stage 2b: Batched GPU Top-K2 (1 <= K2 <= 128)
  const uint32_t topk_groups = plan.topk_groups;
  {
    auto kr = exec.modules->get_kernel(kTwoLevelModuleName, "lm_head_2lvl_topk_s2_stage1_kernel");
    if (!kr.ok()) return Result<void>::Err(kr.error(), kr.message());
    ze_kernel_handle_t k = kr.value();
    uint32_t a = 0u;
    auto r = detail::set_arg(k, a++, scratch.s2_scores_dev);
    if (r.ok()) r = detail::set_arg(k, a++, scratch.s1_cand_ids_dev);
    if (r.ok()) r = detail::set_arg(k, a++, scratch.s1_count_dev);
    if (r.ok()) r = detail::set_arg(k, a++, max_k1_cap);
    if (r.ok()) r = detail::set_arg(k, a++, k2_eff);
    if (r.ok()) r = detail::set_arg(k, a++, scratch.topk_part_val_dev);
    if (r.ok()) r = detail::set_arg(k, a++, scratch.topk_part_id_dev);
    if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, k, topk_groups, 128u, M, 1u);
    if (!r.ok()) return r;
  }
  {
    auto kr = exec.modules->get_kernel(kTwoLevelModuleName, "lm_head_2lvl_topk_s2_stage2_kernel");
    if (!kr.ok()) return Result<void>::Err(kr.error(), kr.message());
    ze_kernel_handle_t k = kr.value();
    uint32_t a = 0u;
    auto r = detail::set_arg(k, a++, scratch.topk_part_val_dev);
    if (r.ok()) r = detail::set_arg(k, a++, scratch.topk_part_id_dev);
    if (r.ok()) r = detail::set_arg(k, a++, topk_groups);
    if (r.ok()) r = detail::set_arg(k, a++, k2_eff);
    if (r.ok()) r = detail::set_arg(k, a++, V);
    if (r.ok()) r = detail::set_arg(k, a++, forced_row_ids_dev);
    if (r.ok()) r = detail::set_arg(k, a++, eff_cand_ids_dev);
    if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, k, 1u, 128u, M, 1u);
    if (!r.ok()) return r;
  }

  // Stage 3: Exact W8_XE or W4_XE gather-dot on K2 survivors
  const uint32_t gx_s3 = plan.gx_s3;
  if (view.w_full.dtype == ArcjetDType::W4_XE) {
    auto kr = exec.modules->get_kernel(kTwoLevelModuleName, "lm_head_w4_gather_dot_kernel");
    if (!kr.ok()) return Result<void>::Err(kr.error(), kr.message());
    ze_kernel_handle_t k = kr.value();
    const uint32_t has_zp = view.w_full.has_zero_point ? 1u : 0u;
    uint32_t a = 0u;
    auto r = detail::set_arg(k, a++, view.w_full.data);
    if (r.ok()) r = detail::set_arg(k, a++, X_dev);
    if (r.ok()) r = detail::set_arg(k, a++, eff_cand_ids_dev);
    if (r.ok()) r = detail::set_arg(k, a++, eff_cand_logits_dev);
    if (r.ok()) r = detail::set_arg(k, a++, V);
    if (r.ok()) r = detail::set_arg(k, a++, H);
    if (r.ok()) r = detail::set_arg(k, a++, w_gs_shift);
    if (r.ok()) r = detail::set_arg(k, a++, has_zp);
    if (r.ok()) r = detail::set_arg(k, a++, k2_eff);
    if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, k, gx_s3, 64u, M, 1u);
    if (!r.ok()) return r;
  } else {
    auto kr = exec.modules->get_kernel(kTwoLevelModuleName, "lm_head_w8_gather_dot_kernel");
    if (!kr.ok()) return Result<void>::Err(kr.error(), kr.message());
    ze_kernel_handle_t k = kr.value();
    const uint32_t* null_u = nullptr;
    const uint32_t scatter = 0u;
    uint32_t a = 0u;
    auto r = detail::set_arg(k, a++, view.w_full.data);
    if (r.ok()) r = detail::set_arg(k, a++, X_dev);
    if (r.ok()) r = detail::set_arg(k, a++, eff_cand_ids_dev);
    if (r.ok()) r = detail::set_arg(k, a++, null_u);
    if (r.ok()) r = detail::set_arg(k, a++, null_u);
    if (r.ok()) r = detail::set_arg(k, a++, eff_cand_logits_dev);
    if (r.ok()) r = detail::set_arg(k, a++, V);
    if (r.ok()) r = detail::set_arg(k, a++, H);
    if (r.ok()) r = detail::set_arg(k, a++, w_gs_shift);
    if (r.ok()) r = detail::set_arg(k, a++, k2_eff);
    if (r.ok()) r = detail::set_arg(k, a++, scatter);
    if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, k, gx_s3, 64u, M, 1u);
    if (!r.ok()) return r;
  }

  // Optional scatter init (-INFINITY across [M, scatter_stride])
  const uint32_t eff_stride =
      (scatter_logits_out_dev != nullptr)
          ? ((scatter_vocab_stride > 0u) ? scatter_vocab_stride : V)
          : 0u;
  if (scatter_logits_out_dev != nullptr) {
    auto kr = exec.modules->get_kernel(kTwoLevelModuleName, "lm_head_proxy3_scatter_init_kernel");
    if (!kr.ok()) return Result<void>::Err(kr.error(), kr.message());
    ze_kernel_handle_t k = kr.value();
    uint32_t a = 0u;
    auto r = detail::set_arg(k, a++, scatter_logits_out_dev);
    if (r.ok()) r = detail::set_arg(k, a++, eff_stride);
    if (!r.ok()) return r;
    const uint32_t gx_init =
        std::min<uint32_t>(128u, std::max<uint32_t>(1u, (eff_stride + 255u) / 256u));
    r = detail::launch_1d(internal_exec, k, gx_init, 64u, M, 1u);
    if (!r.ok()) return r;
  }

  // Final stage: Sort exact K2 candidates descending, remap subset_ids, write argmax & scatter.
  {
    auto kr = exec.modules->get_kernel(kTwoLevelModuleName, "lm_head_2lvl_finalize_kernel");
    if (!kr.ok()) return Result<void>::Err(kr.error(), kr.message());
    ze_kernel_handle_t k = kr.value();
    uint32_t a = 0u;
    auto r = detail::set_arg(k, a++, eff_cand_ids_dev);
    if (r.ok()) r = detail::set_arg(k, a++, eff_cand_logits_dev);
    if (r.ok()) r = detail::set_arg(k, a++, view.subset_ids_dev);
    if (r.ok()) r = detail::set_arg(k, a++, argmax_out_dev);
    if (r.ok()) r = detail::set_arg(k, a++, scatter_logits_out_dev);
    if (r.ok()) r = detail::set_arg(k, a++, k2_eff);
    if (r.ok()) r = detail::set_arg(k, a++, V);
    if (r.ok()) r = detail::set_arg(k, a++, eff_stride);
    if (!r.ok()) return r;
    return detail::launch_1d(exec, k, 1u, 128u, M, 1u);
  }
#endif
}

Result<void> two_level_head_gpu_screen_and_refine(const XeExecContext& exec,
                                                  const TwoLevelHeadMatrixView& view,
                                                  const float* X_dev,
                                                  uint32_t M,
                                                  uint32_t K1,
                                                  uint32_t K2,
                                                  const TwoLevelHeadGpuScratch& scratch,
                                                  const TwoLevelHeadGpuOutput& out,
                                                  const uint32_t* forced_row_ids_dev) {
  if (M == 0u) return Result<void>::Ok();
  if (M > kTwoLevelGpuMaxM || K2 == 0u ||
      (out.argmax_ids_dev == nullptr && out.cand_ids_dev == nullptr &&
       out.cand_logits_dev == nullptr && out.scatter_logits_dev == nullptr)) {
    return Result<void>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "two_level_head_gpu_screen_and_refine: M must be in 1..16, K2 > 0, and >= 1 output set");
  }
  uint32_t w_gs = 0u, w_gs_shift = 0u;
  if (!effective_src_gs(view.w_full, w_gs, w_gs_shift)) {
    return Result<void>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "two_level_head_gpu_screen_and_refine: unsupported w_full dtype/group_size");
  }
  (void)w_gs;
  (void)w_gs_shift;
#ifndef ARCJET_ENABLE_GPU
  (void)exec;
  (void)view;
  (void)X_dev;
  (void)K1;
  (void)scratch;
  (void)out;
  (void)forced_row_ids_dev;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (scratch.device_buf == nullptr || scratch.max_m == 0u || scratch.max_k1_cap == 0u ||
      scratch.max_k2 == 0u || view.V == 0u || view.H == 0u || X_dev == nullptr) {
    return Result<void>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "two_level_head_gpu_screen_and_refine: invalid scratch, view, or X_dev");
  }
  if (M <= scratch.max_m) {
    return lm_head_two_level_gpu_f32(exec, view, X_dev, M, K1, K2, scratch, out.cand_ids_dev,
                                     out.cand_logits_dev, out.argmax_ids_dev, forced_row_ids_dev,
                                     out.scatter_logits_dev, out.scatter_vocab_stride);
  }

  // Graceful multi-wave fallback when caller holds a smaller scratchpad (e.g., max_m = 8, M = 12).
  // Forces auto_barrier = true between waves and honors caller's exec.auto_barrier on the last.
  const uint32_t max_k1_cap = std::min<uint32_t>(view.V, scratch.max_k1_cap);
  const uint32_t k1_eff = std::max<uint32_t>(1u, std::min<uint32_t>({K1, view.V, max_k1_cap}));
  const uint32_t k2_eff =
      std::max<uint32_t>(1u, std::min<uint32_t>({K2, k1_eff, scratch.max_k2, kTwoLevelMaxK2}));
  const uint32_t eff_stride =
      (out.scatter_logits_dev != nullptr)
          ? ((out.scatter_vocab_stride > 0u) ? out.scatter_vocab_stride : view.V)
          : 0u;

  XeExecContext internal_exec = exec;
  internal_exec.auto_barrier = true;
  for (uint32_t row_off = 0u; row_off < M; row_off += scratch.max_m) {
    const uint32_t chunk = std::min<uint32_t>(scratch.max_m, M - row_off);
    const bool last = (row_off + chunk >= M);
    uint32_t* cid_ptr =
        (out.cand_ids_dev != nullptr)
            ? (out.cand_ids_dev + static_cast<size_t>(row_off) * k2_eff)
            : nullptr;
    float* clg_ptr =
        (out.cand_logits_dev != nullptr)
            ? (out.cand_logits_dev + static_cast<size_t>(row_off) * k2_eff)
            : nullptr;
    uint32_t* arg_ptr =
        (out.argmax_ids_dev != nullptr) ? (out.argmax_ids_dev + row_off) : nullptr;
    const uint32_t* frc_ptr =
        (forced_row_ids_dev != nullptr) ? (forced_row_ids_dev + row_off) : nullptr;
    float* sc_ptr =
        (out.scatter_logits_dev != nullptr)
            ? (out.scatter_logits_dev + static_cast<size_t>(row_off) * eff_stride)
            : nullptr;
    auto r = lm_head_two_level_gpu_f32(
        last ? exec : internal_exec, view, X_dev + static_cast<size_t>(row_off) * view.H, chunk,
        K1, K2, scratch, cid_ptr, clg_ptr, arg_ptr, frc_ptr, sc_ptr, out.scatter_vocab_stride);
    if (!r.ok()) return r;
  }
  return Result<void>::Ok();
#endif
}

}  // namespace arcjet::xe::gemv
