#include "eagle3_cpu_drafter.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>
#include <immintrin.h>
#define ARCJET_E3_X86 1
#endif

namespace arcjet::models::qwen4 {

namespace {

constexpr size_t kNibTileBytes = 64u * 64u;
constexpr uint32_t kSplitKChunk = 256u;
constexpr uint32_t kMaxSplitKChunks = 32u;

inline void cpu_relax() noexcept {
#if defined(ARCJET_E3_X86)
  _mm_pause();
#elif defined(__aarch64__)
  __asm__ volatile("yield" ::: "memory");
#else
  std::this_thread::yield();
#endif
}

inline void pin_current_thread_to_cpu(int cpu) noexcept {
#if defined(__linux__)
  if (cpu < 0 || cpu >= CPU_SETSIZE) return;
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  (void)::pthread_setaffinity_np(::pthread_self(), sizeof(set), &set);
#else
  (void)cpu;
#endif
}

inline void pin_current_thread_to_cpus(const std::vector<int>& cpus) noexcept {
#if defined(__linux__)
  if (cpus.empty()) return;
  cpu_set_t set;
  CPU_ZERO(&set);
  bool any = false;
  for (int cpu : cpus) {
    if (cpu >= 0 && cpu < CPU_SETSIZE) {
      CPU_SET(cpu, &set);
      any = true;
    }
  }
  if (any) {
    (void)::pthread_setaffinity_np(::pthread_self(), sizeof(set), &set);
  }
#else
  (void)cpus;
#endif
}

std::string read_small_file(const std::string& path) {
  std::ifstream f(path);
  if (!f) return {};
  std::ostringstream ss;
  ss << f.rdbuf();
  std::string s = ss.str();
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
  return s;
}

std::vector<int> parse_linux_cpu_list(const std::string& s) {
  std::vector<int> out;
  size_t i = 0u;
  while (i < s.size()) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == ',')) ++i;
    if (i >= s.size()) break;
    char* end = nullptr;
    const long a = std::strtol(s.c_str() + i, &end, 10);
    if (end == s.c_str() + i || a < 0) break;
    long b = a;
    i = static_cast<size_t>(end - s.c_str());
    if (i < s.size() && s[i] == '-') {
      b = std::strtol(s.c_str() + i + 1u, &end, 10);
      if (end == s.c_str() + i + 1u || b < a) break;
      i = static_cast<size_t>(end - s.c_str());
    }
    const long hi = std::min(b, a + 4095L);
    for (long c = a; c <= hi && c < 65536L; ++c) {
      out.push_back(static_cast<int>(c));
    }
    if (i < s.size() && s[i] == ',') ++i;
  }
  return out;
}

// ============================================================================
// Runtime x86_64 CPUID + XGETBV detection
// ============================================================================
#if defined(ARCJET_E3_X86)
struct X86E3Caps {
  bool avx2 = false;
  bool avx_vnni = false;
};

X86E3Caps probe_x86_e3_caps() noexcept {
  X86E3Caps caps{};
  unsigned a = 0, b = 0, c = 0, d = 0;
  if (!__get_cpuid(1, &a, &b, &c, &d)) return caps;
  const bool osxsave = (c & (1u << 27u)) != 0u;
  const bool avx = (c & (1u << 28u)) != 0u;
  const bool fma = (c & (1u << 12u)) != 0u;
  const bool f16c = (c & (1u << 29u)) != 0u;
  if (!osxsave || !avx || !fma || !f16c) return caps;

  unsigned xlo = 0, xhi = 0;
  __asm__ volatile("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0));
  if ((xlo & 6u) != 6u) return caps;  // OS must save YMM state

  const unsigned max_leaf = __get_cpuid_max(0, nullptr);
  if (max_leaf < 7u) return caps;

  unsigned a7 = 0, b7 = 0, c7 = 0, d7 = 0;
  __cpuid_count(7, 0, a7, b7, c7, d7);
  caps.avx2 = (b7 & (1u << 5u)) != 0u;
  if (caps.avx2 && a7 >= 1u) {
    unsigned a71 = 0, b71 = 0, c71 = 0, d71 = 0;
    __cpuid_count(7, 1, a71, b71, c71, d71);
    // CPUID.(EAX=07H, ECX=01H):EAX[bit 4] = VEX 256-bit AVX-VNNI
    caps.avx_vnni = (a71 & (1u << 4u)) != 0u;
  }
  return caps;
}

const X86E3Caps& x86_e3_caps() noexcept {
  static const X86E3Caps c = probe_x86_e3_caps();
  return c;
}
#endif

// ============================================================================
// Lock-free 64-byte-padded spin-wait thread pool (`APEX_POOLPAD` always ON)
// ============================================================================
// Never pins the caller thread (preventing caller/async_thread affinity traps):
// spawns `n_` dedicated workers pinned strictly to `pin_cpus_` (ring cores only,
// excluding off-L3 LPE cores). Hot path `run_ref()` takes ZERO `std::mutex` locks
// (pure atomic Dekker protocol: mutex/cv is only touched when `sleepers_ > 0`).
class Eagle3SpinPool {
 public:
  Eagle3SpinPool(uint32_t n_threads, std::vector<int> pin_cpus)
      : n_(std::max(1u, n_threads)), pin_cpus_(std::move(pin_cpus)) {
    const bool spawn_workers = (n_ > 1u || !pin_cpus_.empty());
    if (spawn_workers) {
      workers_.reserve(static_cast<size_t>(n_));
      for (uint32_t i = 0u; i < n_; ++i) {
        workers_.emplace_back([this, i] {
          if (!pin_cpus_.empty()) {
            pin_current_thread_to_cpu(pin_cpus_[static_cast<size_t>(i) % pin_cpus_.size()]);
          }
          worker_loop();
        });
      }
    }
  }

  ~Eagle3SpinPool() {
    stop_.store(true, std::memory_order_seq_cst);
    {
      std::lock_guard<std::mutex> lk(mu_);
      epoch_.v.fetch_add(1ULL, std::memory_order_seq_cst);
    }
    cv_.notify_all();
    for (auto& t : workers_) {
      if (t.joinable()) t.join();
    }
  }

  Eagle3SpinPool(const Eagle3SpinPool&) = delete;
  Eagle3SpinPool& operator=(const Eagle3SpinPool&) = delete;

  uint32_t size() const noexcept { return n_; }

  template <typename F>
  void run(uint32_t n_tasks, F&& fn) noexcept {
    if (n_tasks == 0u) return;
    if (workers_.empty() || (n_tasks == 1u && pin_cpus_.empty())) {
      for (uint32_t i = 0u; i < n_tasks; ++i) fn(i);
      return;
    }
    for (uint32_t base = 0u; base < n_tasks; base += 0xFFFFu) {
      const uint32_t batch = std::min<uint32_t>(0xFFFFu, n_tasks - base);
      auto shifted = [&](uint32_t local_idx) noexcept { fn(base + local_idx); };
      using ShiftedFn = decltype(shifted);
      FnRef ref{&shifted, [](const void* obj, uint32_t idx) noexcept {
                  (*static_cast<const ShiftedFn*>(obj))(idx);
                }};
      run_ref(batch, ref);
    }
  }

 private:
  struct FnRef {
    const void* obj;
    void (*call)(const void*, uint32_t) noexcept;
  };

  struct alignas(64) PadU64 {
    std::atomic<uint64_t> v{0ULL};
  };
  struct alignas(64) PadI32 {
    std::atomic<int32_t> v{0};
  };
  struct alignas(64) PadPtr {
    std::atomic<const FnRef*> v{nullptr};
  };
  struct alignas(64) PadBool {
    std::atomic<bool> v{false};
  };

  void run_ref(uint32_t n_tasks, const FnRef& ref) noexcept {
    // Lock-free atomic spinlock serializes any concurrent caller (e.g. async fc.q8 overlap).
    while (in_run_.v.exchange(true, std::memory_order_acquire)) {
      cpu_relax();
    }
    if (++run_id_ == 0u) run_id_ = 1u;
    const uint32_t id = run_id_;
    fn_.v.store(&ref, std::memory_order_relaxed);
    done_.v.store(0, std::memory_order_relaxed);
    word_.v.store((static_cast<uint64_t>(id) << 32u) | (static_cast<uint64_t>(n_tasks) << 16u),
                  std::memory_order_release);
    // Dekker StoreLoad fence: publish epoch_ (seq_cst), then read sleepers_ (seq_cst).
    // When workers are spinning hot (`sleepers_ == 0`), ZERO mutexes or syscalls occur!
    epoch_.v.store(static_cast<uint64_t>(id), std::memory_order_seq_cst);
    if (sleepers_.v.load(std::memory_order_seq_cst) > 0) {
      {
        std::lock_guard<std::mutex> lk(mu_);
      }
      cv_.notify_all();
    }
    int spins = 0;
    while (done_.v.load(std::memory_order_acquire) < static_cast<int32_t>(n_tasks)) {
      if (++spins < 50000) {
        cpu_relax();
      } else {
        std::this_thread::yield();
      }
    }
    in_run_.v.store(false, std::memory_order_release);
  }

  void drain(uint32_t id) noexcept {
    for (;;) {
      uint64_t v = word_.v.load(std::memory_order_acquire);
      if (static_cast<uint32_t>(v >> 32u) != id) return;
      const uint32_t total = static_cast<uint32_t>((v >> 16u) & 0xFFFFu);
      const uint32_t cnt = static_cast<uint32_t>(v & 0xFFFFu);
      if (cnt >= total) return;
      if (!word_.v.compare_exchange_weak(v, v + 1ULL, std::memory_order_acq_rel,
                                         std::memory_order_relaxed)) {
        continue;
      }
      const FnRef* r = fn_.v.load(std::memory_order_relaxed);
      r->call(r->obj, cnt);
      done_.v.fetch_add(1, std::memory_order_release);
    }
  }

  void worker_loop() noexcept {
    uint64_t seen = 0ULL;
    for (;;) {
      int spins = 0;
      while (epoch_.v.load(std::memory_order_acquire) == seen &&
             !stop_.load(std::memory_order_relaxed)) {
        ++spins;
        if (spins < 80000) {
          cpu_relax();
          continue;
        }
        if (spins < 82000) {
          std::this_thread::yield();
          continue;
        }
        std::unique_lock<std::mutex> lk(mu_);
        sleepers_.v.fetch_add(1, std::memory_order_seq_cst);
        cv_.wait(lk, [&] {
          return epoch_.v.load(std::memory_order_seq_cst) != seen ||
                 stop_.load(std::memory_order_seq_cst);
        });
        sleepers_.v.fetch_sub(1, std::memory_order_relaxed);
      }
      if (stop_.load(std::memory_order_acquire)) return;
      const uint64_t cur = epoch_.v.load(std::memory_order_acquire);
      if (cur == seen) continue;
      seen = cur;
      drain(static_cast<uint32_t>(cur));
    }
  }

  uint32_t n_ = 1u;
  std::vector<int> pin_cpus_;
  PadU64 epoch_{};
  PadI32 sleepers_{};
  PadU64 word_{};
  PadPtr fn_{};
  PadI32 done_{};
  PadBool in_run_{};
  std::mutex mu_;
  std::condition_variable cv_;
  std::atomic<bool> stop_{false};
  uint32_t run_id_ = 0u;
  std::vector<std::thread> workers_;
};

// ============================================================================
// Portable & x86_64 bit-exact quantization, Q8, N4, RMSNorm, SiLU, RoPE kernels
// ============================================================================

inline float quant_tile128_i8(const float* x, int8_t* q, int32_t* out_sum) noexcept {
  float amax = 0.0f;
  for (uint32_t i = 0u; i < 128u; ++i) {
    amax = std::max(amax, std::fabs(x[i]));
  }
  const float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
  const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  int32_t sum = 0;
  for (uint32_t i = 0u; i < 128u; ++i) {
    float v = std::nearbyint(x[i] * inv);
    if (v > 127.0f) v = 127.0f;
    if (v < -127.0f) v = -127.0f;
    const int8_t qi = static_cast<int8_t>(v);
    q[i] = qi;
    sum += static_cast<int32_t>(qi);
  }
  *out_sum = sum;
  return scale;
}

inline int32_t q8_dot128_scalar(const int8_t* w, const int8_t* a) noexcept {
  int32_t z = 0;
  for (uint32_t i = 0u; i < 128u; ++i) {
    z += static_cast<int32_t>(w[i]) * static_cast<int32_t>(a[i]);
  }
  return z;
}

#if defined(ARCJET_E3_X86)
__attribute__((target("avx2")))
int32_t q8_dot128_avx2(const int8_t* w, const int8_t* a) noexcept {
  __m256i acc = _mm256_setzero_si256();
  const __m256i one = _mm256_set1_epi16(1);
  for (int i = 0; i < 128; i += 32) {
    const __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i));
    const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
    const __m256i p = _mm256_maddubs_epi16(_mm256_sign_epi8(wv, wv), _mm256_sign_epi8(av, wv));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p, one));
  }
  __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
  return _mm_cvtsi128_si32(s);
}

__attribute__((target("avx2,avxvnni")))
int32_t q8_dot128_avxvnni(const int8_t* w, const int8_t* a) noexcept {
  __m256i acc = _mm256_setzero_si256();
  for (int i = 0; i < 128; i += 32) {
    const __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i));
    const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
    acc = _mm256_dpbusd_avx_epi32(acc, _mm256_sign_epi8(wv, wv), _mm256_sign_epi8(av, wv));
  }
  __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
  return _mm_cvtsi128_si32(s);
}

__attribute__((target("avx2,fma")))
inline __m256i red8_epi32_avx2(const __m256i* s) noexcept {
  const __m256i u01 =
      _mm256_add_epi32(_mm256_unpacklo_epi32(s[0], s[1]), _mm256_unpackhi_epi32(s[0], s[1]));
  const __m256i u23 =
      _mm256_add_epi32(_mm256_unpacklo_epi32(s[2], s[3]), _mm256_unpackhi_epi32(s[2], s[3]));
  const __m256i u45 =
      _mm256_add_epi32(_mm256_unpacklo_epi32(s[4], s[5]), _mm256_unpackhi_epi32(s[4], s[5]));
  const __m256i u67 =
      _mm256_add_epi32(_mm256_unpacklo_epi32(s[6], s[7]), _mm256_unpackhi_epi32(s[6], s[7]));
  const __m256i a = _mm256_add_epi32(_mm256_unpacklo_epi64(u01, u23), _mm256_unpackhi_epi64(u01, u23));
  const __m256i b = _mm256_add_epi32(_mm256_unpacklo_epi64(u45, u67), _mm256_unpackhi_epi64(u45, u67));
  return _mm256_add_epi32(_mm256_permute2x128_si256(a, b, 0x20),
                          _mm256_permute2x128_si256(a, b, 0x31));
}

__attribute__((target("avx2,avxvnni,fma")))
inline __m256i red8_epi32_avxvnni(const __m256i* s) noexcept {
  const __m256i u01 =
      _mm256_add_epi32(_mm256_unpacklo_epi32(s[0], s[1]), _mm256_unpackhi_epi32(s[0], s[1]));
  const __m256i u23 =
      _mm256_add_epi32(_mm256_unpacklo_epi32(s[2], s[3]), _mm256_unpackhi_epi32(s[2], s[3]));
  const __m256i u45 =
      _mm256_add_epi32(_mm256_unpacklo_epi32(s[4], s[5]), _mm256_unpackhi_epi32(s[4], s[5]));
  const __m256i u67 =
      _mm256_add_epi32(_mm256_unpacklo_epi32(s[6], s[7]), _mm256_unpackhi_epi32(s[6], s[7]));
  const __m256i a = _mm256_add_epi32(_mm256_unpacklo_epi64(u01, u23), _mm256_unpackhi_epi64(u01, u23));
  const __m256i b = _mm256_add_epi32(_mm256_unpacklo_epi64(u45, u67), _mm256_unpackhi_epi64(u45, u67));
  return _mm256_add_epi32(_mm256_permute2x128_si256(a, b, 0x20),
                          _mm256_permute2x128_si256(a, b, 0x31));
}

__attribute__((target("avx2,fma")))
void n4_gemm_avx2(const uint8_t* w,
                  const float* gs,
                  uint32_t nt,
                  const int8_t* q,
                  size_t q_stride,
                  const int32_t* A,
                  const float* ss,
                  uint32_t E,
                  float* yE,
                  size_t y_stride,
                  uint32_t rb0,
                  uint32_t rb1) noexcept {
  const __m256i m0f = _mm256_set1_epi8(15);
  const __m256i ones = _mm256_set1_epi16(1);
  alignas(32) float acc[Eagle3CpuDrafter::kBatch][8][8];

  for (uint32_t rb = rb0; rb < rb1; ++rb) {
    const uint8_t* wb = w + static_cast<size_t>(rb) * nt * kNibTileBytes;
    const float* gb = gs + static_cast<size_t>(rb) * nt * 64u;
    for (uint32_t e0 = 0u; e0 < E; e0 += Eagle3CpuDrafter::kBatch) {
      const uint32_t tg = std::min(Eagle3CpuDrafter::kBatch, E - e0);
      std::memset(acc, 0, static_cast<size_t>(tg) * 64u * sizeof(float));
      for (uint32_t t = 0u; t < nt; ++t) {
        const uint8_t* wt = wb + static_cast<size_t>(t) * kNibTileBytes;
        const float* g = gb + static_cast<size_t>(t) * 64u;
        for (uint32_t rg = 0u; rg < 8u; ++rg) {
          __m256i s[Eagle3CpuDrafter::kBatch][8];
          for (uint32_t j = 0u; j < 8u; ++j) {
            const uint8_t* wr = wt + static_cast<size_t>(rg * 8u + j) * 64u;
            const __m256i wx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr));
            const __m256i wy = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr + 32u));
            const __m256i lx = _mm256_and_si256(wx, m0f);
            const __m256i ly = _mm256_and_si256(wy, m0f);
            const __m256i hx = _mm256_and_si256(_mm256_srli_epi16(wx, 4), m0f);
            const __m256i hy = _mm256_and_si256(_mm256_srli_epi16(wy, 4), m0f);
            for (uint32_t k = 0u; k < tg; ++k) {
              const int8_t* ap = q + static_cast<size_t>(e0 + k) * q_stride + static_cast<size_t>(t) * 128u;
              const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap));
              const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap + 32u));
              const __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap + 64u));
              const __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap + 96u));
              const __m256i p = _mm256_add_epi16(
                  _mm256_add_epi16(_mm256_maddubs_epi16(lx, a0), _mm256_maddubs_epi16(ly, a1)),
                  _mm256_add_epi16(_mm256_maddubs_epi16(hx, a2), _mm256_maddubs_epi16(hy, a3)));
              s[k][j] = _mm256_madd_epi16(p, ones);
            }
          }
          const __m256 gv0 = _mm256_loadu_ps(g + rg * 8u);
          for (uint32_t k = 0u; k < tg; ++k) {
            const int32_t a15 = 15 * A[static_cast<size_t>(e0 + k) * nt + t];
            const __m256i z =
                _mm256_sub_epi32(_mm256_slli_epi32(red8_epi32_avx2(s[k]), 1), _mm256_set1_epi32(a15));
            const __m256 gv = _mm256_mul_ps(gv0, _mm256_set1_ps(ss[static_cast<size_t>(e0 + k) * nt + t]));
            _mm256_store_ps(acc[k][rg],
                            _mm256_fmadd_ps(_mm256_cvtepi32_ps(z), gv, _mm256_load_ps(acc[k][rg])));
          }
        }
      }
      for (uint32_t k = 0u; k < tg; ++k) {
        std::memcpy(yE + static_cast<size_t>(e0 + k) * y_stride + static_cast<size_t>(rb) * 64u,
                    acc[k], 64u * sizeof(float));
      }
    }
  }
}

__attribute__((target("avx2,avxvnni,fma")))
void n4_gemm_avxvnni(const uint8_t* w,
                     const float* gs,
                     uint32_t nt,
                     const int8_t* q,
                     size_t q_stride,
                     const int32_t* A,
                     const float* ss,
                     uint32_t E,
                     float* yE,
                     size_t y_stride,
                     uint32_t rb0,
                     uint32_t rb1) noexcept {
  const __m256i m0f = _mm256_set1_epi8(15);
  alignas(32) float acc[Eagle3CpuDrafter::kBatch][8][8];

  for (uint32_t rb = rb0; rb < rb1; ++rb) {
    const uint8_t* wb = w + static_cast<size_t>(rb) * nt * kNibTileBytes;
    const float* gb = gs + static_cast<size_t>(rb) * nt * 64u;
    for (uint32_t e0 = 0u; e0 < E; e0 += Eagle3CpuDrafter::kBatch) {
      const uint32_t tg = std::min(Eagle3CpuDrafter::kBatch, E - e0);
      std::memset(acc, 0, static_cast<size_t>(tg) * 64u * sizeof(float));
      for (uint32_t t = 0u; t < nt; ++t) {
        const uint8_t* wt = wb + static_cast<size_t>(t) * kNibTileBytes;
        const float* g = gb + static_cast<size_t>(t) * 64u;
        for (uint32_t rg = 0u; rg < 8u; ++rg) {
          __m256i s[Eagle3CpuDrafter::kBatch][8];
          for (uint32_t j = 0u; j < 8u; ++j) {
            const uint8_t* wr = wt + static_cast<size_t>(rg * 8u + j) * 64u;
            const __m256i wx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr));
            const __m256i wy = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr + 32u));
            const __m256i lx = _mm256_and_si256(wx, m0f);
            const __m256i ly = _mm256_and_si256(wy, m0f);
            const __m256i hx = _mm256_and_si256(_mm256_srli_epi16(wx, 4), m0f);
            const __m256i hy = _mm256_and_si256(_mm256_srli_epi16(wy, 4), m0f);
            for (uint32_t k = 0u; k < tg; ++k) {
              const int8_t* ap = q + static_cast<size_t>(e0 + k) * q_stride + static_cast<size_t>(t) * 128u;
              const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap));
              const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap + 32u));
              const __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap + 64u));
              const __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap + 96u));
              __m256i d = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), lx, a0);
              d = _mm256_dpbusd_avx_epi32(d, ly, a1);
              d = _mm256_dpbusd_avx_epi32(d, hx, a2);
              s[k][j] = _mm256_dpbusd_avx_epi32(d, hy, a3);
            }
          }
          const __m256 gv0 = _mm256_loadu_ps(g + rg * 8u);
          for (uint32_t k = 0u; k < tg; ++k) {
            const int32_t a15 = 15 * A[static_cast<size_t>(e0 + k) * nt + t];
            const __m256i z =
                _mm256_sub_epi32(_mm256_slli_epi32(red8_epi32_avxvnni(s[k]), 1), _mm256_set1_epi32(a15));
            const __m256 gv = _mm256_mul_ps(gv0, _mm256_set1_ps(ss[static_cast<size_t>(e0 + k) * nt + t]));
            _mm256_store_ps(acc[k][rg],
                            _mm256_fmadd_ps(_mm256_cvtepi32_ps(z), gv, _mm256_load_ps(acc[k][rg])));
          }
        }
      }
      for (uint32_t k = 0u; k < tg; ++k) {
        std::memcpy(yE + static_cast<size_t>(e0 + k) * y_stride + static_cast<size_t>(rb) * 64u,
                    acc[k], 64u * sizeof(float));
      }
    }
  }
}
#endif  // ARCJET_E3_X86

void n4_gemm_scalar(const uint8_t* w,
                    const float* gs,
                    uint32_t nt,
                    const int8_t* q,
                    size_t q_stride,
                    const int32_t* A,
                    const float* ss,
                    uint32_t E,
                    float* yE,
                    size_t y_stride,
                    uint32_t rb0,
                    uint32_t rb1) noexcept {
  for (uint32_t rb = rb0; rb < rb1; ++rb) {
    const uint8_t* wb = w + static_cast<size_t>(rb) * nt * kNibTileBytes;
    const float* gb = gs + static_cast<size_t>(rb) * nt * 64u;
    for (uint32_t e = 0u; e < E; ++e) {
      const int8_t* qe = q + static_cast<size_t>(e) * q_stride;
      for (uint32_t r = 0u; r < 64u; ++r) {
        float acc = 0.0f;
        for (uint32_t t = 0u; t < nt; ++t) {
          const uint8_t* wr = wb + static_cast<size_t>(t) * kNibTileBytes + static_cast<size_t>(r) * 64u;
          int32_t s = 0;
          for (uint32_t i = 0u; i < 64u; ++i) {
            s += static_cast<int32_t>(wr[i] & 15u) * static_cast<int32_t>(qe[t * 128u + i]) +
                 static_cast<int32_t>(wr[i] >> 4u) * static_cast<int32_t>(qe[t * 128u + 64u + i]);
          }
          const int32_t z = 2 * s - 15 * A[static_cast<size_t>(e) * nt + t];
          const float g = gb[static_cast<size_t>(t) * 64u + r] * ss[static_cast<size_t>(e) * nt + t];
          acc = std::fmaf(static_cast<float>(z), g, acc);
        }
        yE[static_cast<size_t>(e) * y_stride + static_cast<size_t>(rb) * 64u + r] = acc;
      }
    }
  }
}

/// Plain FP32 RMSNorm (NO Gemma +1.0 offset).
void rmsnorm_plain(const float* x, const float* w, uint32_t n, float eps, float* out) noexcept {
  float ss = 0.0f;
  for (uint32_t i = 0u; i < n; ++i) ss += x[i] * x[i];
  const float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
  for (uint32_t i = 0u; i < n; ++i) out[i] = x[i] * inv * w[i];
}

void silu_mul_f32(const float* gate, const float* up, uint32_t n, float* out) noexcept {
  for (uint32_t i = 0u; i < n; ++i) {
    const float g = gate[i];
    out[i] = (g / (1.0f + std::exp(-g))) * up[i];
  }
}

void rope_neox_inplace(float* v,
                       uint32_t hd,
                       const float* cs,
                       const float* sn) noexcept {
  const uint32_t half = hd / 2u;
  for (uint32_t i = 0u; i < half; ++i) {
    const float a = v[i];
    const float b = v[i + half];
    v[i] = a * cs[i] - b * sn[i];
    v[i + half] = b * cs[i] + a * sn[i];
  }
}

// ============================================================================
// Portable + AVX2/AVX-VNNI 1-bit FastScan `DraftScreen` (zero hot-path allocs)
// ============================================================================
class Eagle3DraftScreen {
 public:
  static constexpr uint32_t kMaxTiles = 32u;
  static constexpr uint32_t kBlk = 32u;
  static constexpr uint32_t kCellBytes = 576u;  // 512 B sign codes + 32 x FP16 scales
  static constexpr uint32_t kHistBins = 2048u;

  bool ready() const noexcept { return rows_ > 0u; }
  size_t bytes() const noexcept {
    return static_cast<size_t>(nblk_) * static_cast<size_t>(tiles_) * kCellBytes;
  }

  bool build(const uint8_t* w, const float* gs, uint32_t rows_pad, uint32_t cols) {
    if (!w || !gs || cols == 0u || (cols % 128u) != 0u || (cols / 128u) > kMaxTiles ||
        rows_pad == 0u || (rows_pad % 64u) != 0u) {
      return false;
    }
    tiles_ = cols / 128u;
    rows_ = rows_pad;
    nblk_ = rows_pad / kBlk;
    w_ = w;
    gs_ = gs;

    store_.assign(bytes() + 64u, 0u);
    const uintptr_t aligned = (reinterpret_cast<uintptr_t>(store_.data()) + 63u) & ~uintptr_t{63u};
    d_ = reinterpret_cast<uint8_t*>(aligned);

    for (uint32_t r = 0u; r < rows_; ++r) {
      for (uint32_t t = 0u; t < tiles_; ++t) {
        const size_t blk64 = static_cast<size_t>(r / 64u) * tiles_ + t;
        const uint8_t* wr = w_ + blk64 * kNibTileBytes + static_cast<size_t>(r % 64u) * 64u;
        const float unit = 2.0f * gs_[blk64 * 64u + (r % 64u)];
        float val[128];
        float sum = 0.0f;
        for (uint32_t i = 0u; i < 64u; ++i) {
          val[i] = (static_cast<float>(wr[i] & 15u) - 7.5f) * unit;
          val[64u + i] = (static_cast<float>(wr[i] >> 4u) - 7.5f) * unit;
        }
        for (uint32_t c = 0u; c < 128u; ++c) sum += std::fabs(val[c]);

        uint8_t* cell = d_ + (static_cast<size_t>(r / kBlk) * tiles_ + t) * kCellBytes;
        const uint32_t k = r % kBlk;
        for (uint32_t g = 0u; g < 32u; ++g) {
          uint8_t code = 0u;
          for (uint32_t i = 0u; i < 4u; ++i) {
            if (val[4u * g + i] >= 0.0f) code |= static_cast<uint8_t>(1u << i);
          }
          cell[g * 16u + (k & 15u)] |= static_cast<uint8_t>(code << (k < 16u ? 0u : 4u));
        }
        uint16_t* sc_ptr = reinterpret_cast<uint16_t*>(cell + 512u);
        sc_ptr[k] = eagle3_f32_to_f16(sum / 128.0f);
      }
    }

    score_.assign(static_cast<size_t>(rows_) + 8u, 0.0f);
    bin_.assign(static_cast<size_t>(rows_) + 8u, 0);
    hist_.assign(kHistBins, 0u);
    cand_.reserve(rows_);
    return true;
  }

  void screen(Eagle3SpinPool& pool, Eagle3Isa isa, const float* x) noexcept {
    make_luts(x);
    const uint32_t chunk = 21u;
    const uint32_t nt = (nblk_ + chunk - 1u) / chunk;
    pool.run(nt, [&](uint32_t i) noexcept {
      const uint32_t b0 = i * chunk;
      const uint32_t b1 = std::min(nblk_, b0 + chunk);
#if defined(ARCJET_E3_X86)
      if (isa == Eagle3Isa::kAvx2 || isa == Eagle3Isa::kAvxVnni) {
        score_blocks_avx2(b0, b1);
        return;
      }
#else
      (void)isa;
#endif
      score_blocks_scalar(b0, b1);
    });
  }

  // Zero-allocation top-N selection via 2048-bin histogram into pre-reserved `cand_`.
  uint32_t select(uint32_t top_n, uint32_t valid_rows) noexcept {
    const uint32_t n = std::min(valid_rows, rows_);
    cand_.clear();
    if (n == 0u) return 0u;
    const float* s = score_.data();
    float mx = -1e30f;
    float mn = 1e30f;
    for (uint32_t i = 0u; i < n; ++i) {
      const float v = std::isfinite(s[i]) ? s[i] : -1e30f;
      if (v > mx) mx = v;
      if (v < mn) mn = v;
    }
    const float inv = static_cast<float>(kHistBins - 1u) / std::max(mx - mn, 1e-20f);
    std::memset(hist_.data(), 0, kHistBins * sizeof(uint32_t));
    for (uint32_t i = 0u; i < n; ++i) {
      const float v = std::isfinite(s[i]) ? s[i] : mn;
      int b = static_cast<int>((mx - v) * inv);
      if (b < 0) b = 0;
      if (b >= static_cast<int>(kHistBins)) b = static_cast<int>(kHistBins - 1u);
      bin_[i] = b;
      ++hist_[static_cast<size_t>(b)];
    }
    int cut = 0;
    uint32_t tot = 0u;
    for (; cut < static_cast<int>(kHistBins) - 1; ++cut) {
      tot += hist_[static_cast<size_t>(cut)];
      if (tot >= top_n) break;
    }
    for (uint32_t i = 0u; i < n; ++i) {
      if (bin_[i] <= cut) cand_.push_back(static_cast<int32_t>(i));
    }
    return static_cast<uint32_t>(cand_.size());
  }

  const int32_t* candidates() const noexcept { return cand_.data(); }

  void rerank(Eagle3SpinPool& pool,
              Eagle3Isa isa,
              const int32_t* cand,
              uint32_t n,
              const int8_t* q8,
              const int32_t* A,
              const float* ss,
              float* out) const noexcept {
    if (n == 0u) return;
    const uint32_t per = 32u;
    const uint32_t nt = (n + per - 1u) / per;
    pool.run(nt, [&](uint32_t i) noexcept {
      const uint32_t a = i * per;
      const uint32_t b = std::min(n, a + per);
#if defined(ARCJET_E3_X86)
      if (isa == Eagle3Isa::kAvxVnni) {
        rerank_range_avxvnni(cand, a, b, q8, A, ss, out);
        return;
      }
      if (isa == Eagle3Isa::kAvx2) {
        rerank_range_avx2(cand, a, b, q8, A, ss, out);
        return;
      }
#else
      (void)isa;
#endif
      rerank_range_scalar(cand, a, b, q8, A, ss, out);
    });
  }

 private:
  void make_luts(const float* x) noexcept {
    for (uint32_t t = 0u; t < tiles_; ++t) {
      float amax = 0.0f;
      for (uint32_t c = 0u; c < 128u; ++c) amax = std::max(amax, std::fabs(x[t * 128u + c]));
      const float inv = (amax > 0.0f) ? (31.0f / amax) : 0.0f;
      qs_[t] = (amax > 0.0f) ? (amax / 31.0f) : 1.0f;
      int q6[128];
      for (uint32_t c = 0u; c < 128u; ++c) {
        q6[c] = std::clamp(static_cast<int>(std::lrint(x[t * 128u + c] * inv)), -31, 31);
      }
      for (uint32_t g = 0u; g < 32u; ++g) {
        uint8_t* L = lut_ + (static_cast<size_t>(t) * 32u + g) * 16u;
        const int a = q6[4u * g];
        const int b = q6[4u * g + 1u];
        const int c = q6[4u * g + 2u];
        const int d = q6[4u * g + 3u];
        const int qv[4] = {a, b, c, d};
        int e[16];
        e[0] = 124 - a - b - c - d;
        for (int i = 1; i < 16; ++i) {
          e[i] = e[i & (i - 1)] + 2 * qv[__builtin_ctz(static_cast<unsigned>(i))];
        }
        for (int i = 0; i < 16; ++i) L[i] = static_cast<uint8_t>(e[i]);
      }
    }
  }

  void score_blocks_scalar(uint32_t b0, uint32_t b1) noexcept {
    for (uint32_t b = b0; b < b1; ++b) {
      float acc[kBlk]{};
      const uint8_t* base = d_ + static_cast<size_t>(b) * tiles_ * kCellBytes;
      for (uint32_t t = 0u; t < tiles_; ++t) {
        const uint8_t* cell = base + static_cast<size_t>(t) * kCellBytes;
        const uint8_t* L = lut_ + static_cast<size_t>(t) * 512u;
        const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(cell + 512u);
        int32_t sum[kBlk]{};
        for (uint32_t g = 0u; g < 32u; ++g) {
          const uint8_t* Lg = L + static_cast<size_t>(g) * 16u;
          const uint8_t* cg = cell + static_cast<size_t>(g) * 16u;
          for (uint32_t k = 0u; k < 16u; ++k) {
            sum[k] += static_cast<int32_t>(Lg[cg[k] & 0xFu]);
            sum[16u + k] += static_cast<int32_t>(Lg[cg[k] >> 4u]);
          }
        }
        const float st = qs_[t];
        for (uint32_t k = 0u; k < kBlk; ++k) {
          const int32_t z = sum[k] - 32 * 124;
          const float sc = eagle3_f16_to_f32(sc16[k]) * st;
          acc[k] = std::fmaf(static_cast<float>(z), sc, acc[k]);
        }
      }
      std::memcpy(&score_[static_cast<size_t>(b) * kBlk], acc, kBlk * sizeof(float));
    }
  }

#if defined(ARCJET_E3_X86)
  __attribute__((target("avx2,fma,f16c")))
  void score_blocks_avx2(uint32_t b0, uint32_t b1) noexcept {
    const __m256i m0f = _mm256_set1_epi8(15);
    const __m128i off = _mm_set1_epi16(32 * 124);
    for (uint32_t b = b0; b < b1; ++b) {
      __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(),
                       _mm256_setzero_ps()};
      const uint8_t* base = d_ + static_cast<size_t>(b) * tiles_ * kCellBytes;
      for (uint32_t t = 0u; t < tiles_; ++t) {
        const uint8_t* cell = base + static_cast<size_t>(t) * kCellBytes;
        const uint8_t* L = lut_ + static_cast<size_t>(t) * 512u;
        __m256i la = _mm256_setzero_si256(), lb = _mm256_setzero_si256();
        __m256i ha = _mm256_setzero_si256(), hb = _mm256_setzero_si256();
        for (int p = 0; p < 16; ++p) {
          const __m256i code = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cell + p * 32));
          const __m256i lut = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(L + p * 32));
          const __m256i rl = _mm256_shuffle_epi8(lut, _mm256_and_si256(code, m0f));
          const __m256i rh =
              _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(code, 4), m0f));
          la = _mm256_add_epi16(la, rl);
          lb = _mm256_add_epi16(lb, _mm256_srli_epi16(rl, 8));
          ha = _mm256_add_epi16(ha, rh);
          hb = _mm256_add_epi16(hb, _mm256_srli_epi16(rh, 8));
        }
        const __m256 st = _mm256_set1_ps(qs_[t]);
        const __m256i ev[2] = {_mm256_sub_epi16(la, _mm256_slli_epi16(lb, 8)),
                               _mm256_sub_epi16(ha, _mm256_slli_epi16(hb, 8))};
        const __m256i od[2] = {lb, hb};
        for (int h = 0; h < 2; ++h) {
          const __m128i e =
              _mm_add_epi16(_mm256_castsi256_si128(ev[h]), _mm256_extracti128_si256(ev[h], 1));
          const __m128i o =
              _mm_add_epi16(_mm256_castsi256_si128(od[h]), _mm256_extracti128_si256(od[h], 1));
          const __m128i z0 = _mm_sub_epi16(_mm_unpacklo_epi16(e, o), off);
          const __m128i z1 = _mm_sub_epi16(_mm_unpackhi_epi16(e, o), off);
          const __m256 s0 = _mm256_mul_ps(
              _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(cell + 512 + h * 32))),
              st);
          const __m256 s1 = _mm256_mul_ps(
              _mm256_cvtph_ps(
                  _mm_load_si128(reinterpret_cast<const __m128i*>(cell + 512 + h * 32 + 16))),
              st);
          acc[2 * h] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(z0)), s0, acc[2 * h]);
          acc[2 * h + 1] =
              _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(z1)), s1, acc[2 * h + 1]);
        }
      }
      for (int i = 0; i < 4; ++i) {
        _mm256_storeu_ps(&score_[static_cast<size_t>(b) * kBlk + static_cast<size_t>(i * 8)], acc[i]);
      }
    }
  }

  __attribute__((target("avx2,fma")))
  void rerank_range_avx2(const int32_t* cand,
                         uint32_t a,
                         uint32_t b,
                         const int8_t* q8,
                         const int32_t* A,
                         const float* ss,
                         float* out) const noexcept {
    const __m256i m0f = _mm256_set1_epi8(15);
    const __m256i ones = _mm256_set1_epi16(1);
    for (uint32_t g0 = a; g0 < b; g0 += 8u) {
      int32_t r[8];
      for (uint32_t j = 0u; j < 8u; ++j) r[j] = cand[std::min(g0 + j, b - 1u)];
      __m256 acc = _mm256_setzero_ps();
      for (uint32_t t = 0u; t < tiles_; ++t) {
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8 + t * 128u));
        const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8 + t * 128u + 32u));
        const __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8 + t * 128u + 64u));
        const __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8 + t * 128u + 96u));
        __m256i s[8];
        float g[8];
        for (uint32_t j = 0u; j < 8u; ++j) {
          const size_t blk = static_cast<size_t>(r[j] / 64) * tiles_ + t;
          const uint8_t* wr = w_ + blk * kNibTileBytes + static_cast<size_t>(r[j] % 64) * 64u;
          g[j] = gs_[blk * 64u + static_cast<size_t>(r[j] % 64)] * ss[t];
          const __m256i wx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr));
          const __m256i wy = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr + 32u));
          const __m256i lx = _mm256_and_si256(wx, m0f);
          const __m256i ly = _mm256_and_si256(wy, m0f);
          const __m256i hx = _mm256_and_si256(_mm256_srli_epi16(wx, 4), m0f);
          const __m256i hy = _mm256_and_si256(_mm256_srli_epi16(wy, 4), m0f);
          const __m256i p = _mm256_add_epi16(
              _mm256_add_epi16(_mm256_maddubs_epi16(lx, a0), _mm256_maddubs_epi16(ly, a1)),
              _mm256_add_epi16(_mm256_maddubs_epi16(hx, a2), _mm256_maddubs_epi16(hy, a3)));
          s[j] = _mm256_madd_epi16(p, ones);
        }
        const __m256i z =
            _mm256_sub_epi32(_mm256_slli_epi32(red8_epi32_avx2(s), 1), _mm256_set1_epi32(15 * A[t]));
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(z), _mm256_loadu_ps(g), acc);
      }
      float v[8];
      _mm256_storeu_ps(v, acc);
      for (uint32_t j = 0u; j < 8u && g0 + j < b; ++j) out[g0 + j] = v[j];
    }
  }

  __attribute__((target("avx2,avxvnni,fma")))
  void rerank_range_avxvnni(const int32_t* cand,
                            uint32_t a,
                            uint32_t b,
                            const int8_t* q8,
                            const int32_t* A,
                            const float* ss,
                            float* out) const noexcept {
    const __m256i m0f = _mm256_set1_epi8(15);
    for (uint32_t g0 = a; g0 < b; g0 += 8u) {
      int32_t r[8];
      for (uint32_t j = 0u; j < 8u; ++j) r[j] = cand[std::min(g0 + j, b - 1u)];
      __m256 acc = _mm256_setzero_ps();
      for (uint32_t t = 0u; t < tiles_; ++t) {
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8 + t * 128u));
        const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8 + t * 128u + 32u));
        const __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8 + t * 128u + 64u));
        const __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8 + t * 128u + 96u));
        __m256i s[8];
        float g[8];
        for (uint32_t j = 0u; j < 8u; ++j) {
          const size_t blk = static_cast<size_t>(r[j] / 64) * tiles_ + t;
          const uint8_t* wr = w_ + blk * kNibTileBytes + static_cast<size_t>(r[j] % 64) * 64u;
          g[j] = gs_[blk * 64u + static_cast<size_t>(r[j] % 64)] * ss[t];
          const __m256i wx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr));
          const __m256i wy = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr + 32u));
          const __m256i lx = _mm256_and_si256(wx, m0f);
          const __m256i ly = _mm256_and_si256(wy, m0f);
          const __m256i hx = _mm256_and_si256(_mm256_srli_epi16(wx, 4), m0f);
          const __m256i hy = _mm256_and_si256(_mm256_srli_epi16(wy, 4), m0f);
          __m256i d = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), lx, a0);
          d = _mm256_dpbusd_avx_epi32(d, ly, a1);
          d = _mm256_dpbusd_avx_epi32(d, hx, a2);
          s[j] = _mm256_dpbusd_avx_epi32(d, hy, a3);
        }
        const __m256i z =
            _mm256_sub_epi32(_mm256_slli_epi32(red8_epi32_avxvnni(s), 1), _mm256_set1_epi32(15 * A[t]));
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(z), _mm256_loadu_ps(g), acc);
      }
      float v[8];
      _mm256_storeu_ps(v, acc);
      for (uint32_t j = 0u; j < 8u && g0 + j < b; ++j) out[g0 + j] = v[j];
    }
  }
#endif

  void rerank_range_scalar(const int32_t* cand,
                           uint32_t a,
                           uint32_t b,
                           const int8_t* q8,
                           const int32_t* A,
                           const float* ss,
                           float* out) const noexcept {
    for (uint32_t idx = a; idx < b; ++idx) {
      const uint32_t r = static_cast<uint32_t>(cand[idx]);
      float acc = 0.0f;
      for (uint32_t t = 0u; t < tiles_; ++t) {
        const size_t blk = static_cast<size_t>(r / 64u) * tiles_ + t;
        const uint8_t* wr = w_ + blk * kNibTileBytes + static_cast<size_t>(r % 64u) * 64u;
        const int8_t* qt = q8 + static_cast<size_t>(t) * 128u;
        int32_t s = 0;
        for (uint32_t i = 0u; i < 64u; ++i) {
          s += static_cast<int32_t>(wr[i] & 15u) * static_cast<int32_t>(qt[i]) +
               static_cast<int32_t>(wr[i] >> 4u) * static_cast<int32_t>(qt[64u + i]);
        }
        const int32_t z = 2 * s - 15 * A[t];
        acc = std::fmaf(static_cast<float>(z), gs_[blk * 64u + (r % 64u)] * ss[t], acc);
      }
      out[idx] = acc;
    }
  }

  uint32_t rows_ = 0u;
  uint32_t nblk_ = 0u;
  uint32_t tiles_ = 0u;
  const uint8_t* w_ = nullptr;
  const float* gs_ = nullptr;
  std::vector<uint8_t> store_;
  uint8_t* d_ = nullptr;
  alignas(32) uint8_t lut_[kMaxTiles * 32u * 16u]{};
  float qs_[kMaxTiles]{};
  std::vector<float> score_;
  std::vector<int32_t> bin_;
  std::vector<uint32_t> hist_;
  std::vector<int32_t> cand_;
};

// ============================================================================
// Per-group INT8 + FP16 scale KV quantize / dot / axpy helpers
// ============================================================================
inline void quant_kv_row_i8(const float* src,
                            uint32_t nkv,
                            uint32_t hd,
                            uint32_t gsz,
                            int8_t* dst_q,
                            uint16_t* dst_sc16) noexcept {
  const uint32_t ng_per_head = hd / gsz;
  for (uint32_t kh = 0u; kh < nkv; ++kh) {
    const float* sh = src + static_cast<size_t>(kh) * hd;
    int8_t* qh = dst_q + static_cast<size_t>(kh) * hd;
    uint16_t* sch = dst_sc16 + static_cast<size_t>(kh) * ng_per_head;
    for (uint32_t g = 0u; g < ng_per_head; ++g) {
      const float* sg = sh + static_cast<size_t>(g) * gsz;
      int8_t* qg = qh + static_cast<size_t>(g) * gsz;
      float amax = 0.0f;
      for (uint32_t i = 0u; i < gsz; ++i) amax = std::max(amax, std::fabs(sg[i]));
      const uint16_t sc16 = eagle3_f32_to_f16((amax > 0.0f) ? (amax / 127.0f) : 1.0f);
      sch[g] = sc16;
      const float sc = eagle3_f16_to_f32(sc16);
      const float inv = (amax > 0.0f && sc > 0.0f) ? (1.0f / sc) : 0.0f;
      for (uint32_t i = 0u; i < gsz; ++i) {
        float v = std::nearbyint(sg[i] * inv);
        if (v > 127.0f) v = 127.0f;
        if (v < -127.0f) v = -127.0f;
        qg[i] = static_cast<int8_t>(v);
      }
    }
  }
}

inline float dot_f32_i8_grouped_scalar(const float* q,
                                       const int8_t* k_i8,
                                       const uint16_t* k_sc16,
                                       uint32_t hd,
                                       uint32_t gsz) noexcept {
  const uint32_t ng = hd / gsz;
  if ((gsz % 8u) == 0u) {
    // 8-lane tree reduction matches `dot_f32_i8_grouped_avx2` bit-for-bit (`0.000` diff)!
    float total[8]{};
    for (uint32_t g = 0u; g < ng; ++g) {
      const float sc = eagle3_f16_to_f32(k_sc16[g]);
      const float* qg = q + static_cast<size_t>(g) * gsz;
      const int8_t* kg = k_i8 + static_cast<size_t>(g) * gsz;
      float acc[8]{};
      for (uint32_t i = 0u; i < gsz; i += 8u) {
        for (uint32_t l = 0u; l < 8u; ++l) {
          acc[l] = std::fmaf(qg[i + l], static_cast<float>(kg[i + l]), acc[l]);
        }
      }
      for (uint32_t l = 0u; l < 8u; ++l) {
        total[l] = std::fmaf(acc[l], sc, total[l]);
      }
    }
    const float s0 = total[0] + total[4];
    const float s1 = total[1] + total[5];
    const float s2 = total[2] + total[6];
    const float s3 = total[3] + total[7];
    return (s0 + s2) + (s1 + s3);
  }
  float total = 0.0f;
  for (uint32_t g = 0u; g < ng; ++g) {
    const float sc = eagle3_f16_to_f32(k_sc16[g]);
    const float* qg = q + static_cast<size_t>(g) * gsz;
    const int8_t* kg = k_i8 + static_cast<size_t>(g) * gsz;
    float s = 0.0f;
    for (uint32_t i = 0u; i < gsz; ++i) {
      s = std::fmaf(qg[i], static_cast<float>(kg[i]), s);
    }
    total = std::fmaf(s, sc, total);
  }
  return total;
}

inline void axpy_f32_i8_grouped_scalar(float* acc,
                                       float weight,
                                       const int8_t* v_i8,
                                       const uint16_t* v_sc16,
                                       uint32_t hd,
                                       uint32_t gsz) noexcept {
  const uint32_t ng = hd / gsz;
  for (uint32_t g = 0u; g < ng; ++g) {
    const float wsc = weight * eagle3_f16_to_f32(v_sc16[g]);
    float* ag = acc + static_cast<size_t>(g) * gsz;
    const int8_t* vg = v_i8 + static_cast<size_t>(g) * gsz;
    for (uint32_t i = 0u; i < gsz; ++i) {
      ag[i] = std::fmaf(wsc, static_cast<float>(vg[i]), ag[i]);
    }
  }
}

#if defined(ARCJET_E3_X86)
__attribute__((target("avx2,fma,f16c")))
float dot_f32_i8_grouped_avx2(const float* q,
                              const int8_t* k_i8,
                              const uint16_t* k_sc16,
                              uint32_t hd,
                              uint32_t gsz) noexcept {
  const uint32_t ng = hd / gsz;
  __m256 total_v = _mm256_setzero_ps();
  for (uint32_t g = 0u; g < ng; ++g) {
    const __m128i h16 = _mm_cvtsi32_si128(static_cast<int>(k_sc16[g]));
    const float sc = _mm_cvtss_f32(_mm_cvtph_ps(h16));
    const __m256 sc_v = _mm256_set1_ps(sc);
    const float* qg = q + static_cast<size_t>(g) * gsz;
    const int8_t* kg = k_i8 + static_cast<size_t>(g) * gsz;
    __m256 acc = _mm256_setzero_ps();
    for (uint32_t i = 0u; i < gsz; i += 8u) {
      const __m128i k8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(kg + i));
      const __m256 kf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(k8));
      const __m256 qf = _mm256_loadu_ps(qg + i);
      acc = _mm256_fmadd_ps(qf, kf, acc);
    }
    total_v = _mm256_fmadd_ps(acc, sc_v, total_v);
  }
  const __m128 lo = _mm256_castps256_ps128(total_v);
  const __m128 hi = _mm256_extractf128_ps(total_v, 1);
  __m128 sum = _mm_add_ps(lo, hi);
  sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
  sum = _mm_add_ss(sum, _mm_shuffle_ps(sum, sum, 1));
  return _mm_cvtss_f32(sum);
}

__attribute__((target("avx2,fma,f16c")))
void axpy_f32_i8_grouped_avx2(float* acc,
                              float weight,
                              const int8_t* v_i8,
                              const uint16_t* v_sc16,
                              uint32_t hd,
                              uint32_t gsz) noexcept {
  const uint32_t ng = hd / gsz;
  for (uint32_t g = 0u; g < ng; ++g) {
    const __m128i h16 = _mm_cvtsi32_si128(static_cast<int>(v_sc16[g]));
    const float wsc = weight * _mm_cvtss_f32(_mm_cvtph_ps(h16));
    const __m256 wsc_v = _mm256_set1_ps(wsc);
    float* ag = acc + static_cast<size_t>(g) * gsz;
    const int8_t* vg = v_i8 + static_cast<size_t>(g) * gsz;
    for (uint32_t i = 0u; i < gsz; i += 8u) {
      const __m128i v8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(vg + i));
      const __m256 vf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v8));
      const __m256 af = _mm256_loadu_ps(ag + i);
      _mm256_storeu_ps(ag + i, _mm256_fmadd_ps(wsc_v, vf, af));
    }
  }
}
#endif

inline float dot_f32_i8_grouped(Eagle3Isa isa,
                                const float* q,
                                const int8_t* k_i8,
                                const uint16_t* k_sc16,
                                uint32_t hd,
                                uint32_t gsz) noexcept {
#if defined(ARCJET_E3_X86)
  if ((isa == Eagle3Isa::kAvx2 || isa == Eagle3Isa::kAvxVnni) && (gsz % 8u) == 0u) {
    return dot_f32_i8_grouped_avx2(q, k_i8, k_sc16, hd, gsz);
  }
#else
  (void)isa;
#endif
  return dot_f32_i8_grouped_scalar(q, k_i8, k_sc16, hd, gsz);
}

inline void axpy_f32_i8_grouped(Eagle3Isa isa,
                                float* acc,
                                float weight,
                                const int8_t* v_i8,
                                const uint16_t* v_sc16,
                                uint32_t hd,
                                uint32_t gsz) noexcept {
#if defined(ARCJET_E3_X86)
  if ((isa == Eagle3Isa::kAvx2 || isa == Eagle3Isa::kAvxVnni) && (gsz % 8u) == 0u) {
    axpy_f32_i8_grouped_avx2(acc, weight, v_i8, v_sc16, hd, gsz);
    return;
  }
#else
  (void)isa;
#endif
  axpy_f32_i8_grouped_scalar(acc, weight, v_i8, v_sc16, hd, gsz);
}

inline uint32_t sample_categorical_cdf(const uint32_t* ids,
                                       const double* weights,
                                       uint32_t cnt,
                                       double total_mass,
                                       double u01) noexcept {
  const double target = u01 * total_mass;
  double acc = 0.0;
  uint32_t last_nonzero = 0u;
  for (uint32_t i = 0u; i < cnt; ++i) {
    if (weights[i] > 0.0) {
      last_nonzero = i;
      acc += weights[i];
      if (target < acc) return ids[i];
    }
  }
  return ids[last_nonzero];
}

uint32_t sample_top2_sparse_wor(const uint32_t* raw_ids,
                                const float* raw_probs,
                                uint32_t raw_cnt,
                                uint32_t max_draws,
                                uint64_t seed64,
                                uint32_t seq_pos,
                                uint32_t subseq_base,
                                xe::gemv::TokenSelectTopKOutput& out_tk,
                                uint32_t out_toks[2],
                                float out_probs[2]) noexcept {
  out_tk.header.count = 0u;
  out_tk.header.total_valid = 0u;
  if (raw_cnt == 0u || max_draws == 0u) return 0u;

  uint32_t ids[xe::gemv::kTokenSelectMaxTopK]{};
  double probs[xe::gemv::kTokenSelectMaxTopK]{};
  uint32_t w = 0u;
  double sum = 0.0;
  const uint32_t lim = std::min<uint32_t>(raw_cnt, xe::gemv::kTokenSelectMaxTopK);
  for (uint32_t i = 0u; i < lim; ++i) {
    const double pv = static_cast<double>(raw_probs[i]);
    if (!(pv > 0.0) || !std::isfinite(pv)) continue;
    bool merged = false;
    for (uint32_t k = 0u; k < w; ++k) {
      if (ids[k] == raw_ids[i]) {
        probs[k] += pv;
        merged = true;
        break;
      }
    }
    if (!merged && w < xe::gemv::kTokenSelectMaxTopK) {
      ids[w] = raw_ids[i];
      probs[w] = pv;
      ++w;
    }
    sum += pv;
  }
  if (w == 0u || !(sum > 0.0)) return 0u;

  for (uint32_t i = 0u; i < w; ++i) {
    probs[i] /= sum;
    out_tk.candidates[i].id = ids[i];
    out_tk.candidates[i].logit = static_cast<float>(probs[i]);
  }
  out_tk.header.count = w;
  out_tk.header.total_valid = w;

  const uint32_t seed_lo = static_cast<uint32_t>(seed64);
  const uint32_t seed_hi = static_cast<uint32_t>(seed64 >> 32u);
  const double u1 = static_cast<double>(xe::gemv::philox_uniform_01(
      xe::gemv::philox4x32_10(seed_lo, seed_hi, seq_pos, subseq_base, 0u, 0u).v[0]));
  const uint32_t tok1 = sample_categorical_cdf(ids, probs, w, 1.0, u1);

  double q1_tok1 = 0.0;
  double q2_w[xe::gemv::kTokenSelectMaxTopK]{};
  for (uint32_t i = 0u; i < w; ++i) {
    if (ids[i] == tok1) {
      q1_tok1 = probs[i];
      q2_w[i] = 0.0;
    } else {
      q2_w[i] = probs[i];
    }
  }
  out_toks[0] = tok1;
  out_probs[0] = static_cast<float>(q1_tok1);
  uint32_t n_drawn = 1u;

  const double rem_mass = 1.0 - q1_tok1;
  if (max_draws >= 2u && w >= 2u && rem_mass > 1e-12) {
    const double u2 = static_cast<double>(xe::gemv::philox_uniform_01(
        xe::gemv::philox4x32_10(seed_lo, seed_hi, seq_pos, subseq_base + 1u, 0u, 0u).v[0]));
    const uint32_t tok2 = sample_categorical_cdf(ids, q2_w, w, rem_mass, u2);
    if (tok2 != tok1) {
      double q2_tok2 = 0.0;
      for (uint32_t i = 0u; i < w; ++i) {
        if (ids[i] == tok2) {
          q2_tok2 = probs[i] / rem_mass;
          break;
        }
      }
      out_toks[1] = tok2;
      out_probs[1] = static_cast<float>(q2_tok2);
      n_drawn = 2u;
    }
  }
  return n_drawn;
}

inline float dot_f32_f32(const float* a, const float* b, uint32_t hd) noexcept {
  float s = 0.0f;
  for (uint32_t i = 0u; i < hd; ++i) s = std::fmaf(a[i], b[i], s);
  return s;
}

inline void axpy_f32_f32(float* acc, float w, const float* v, uint32_t hd) noexcept {
  for (uint32_t i = 0u; i < hd; ++i) acc[i] = std::fmaf(w, v[i], acc[i]);
}

}  // namespace

// ============================================================================
// Free helpers
// ============================================================================

Eagle3Isa detect_best_eagle3_isa() noexcept {
#if defined(ARCJET_E3_X86)
  const X86E3Caps& caps = x86_e3_caps();
  if (caps.avx_vnni) return Eagle3Isa::kAvxVnni;
  if (caps.avx2) return Eagle3Isa::kAvx2;
#endif
  return Eagle3Isa::kScalar;
}

bool eagle3_isa_available(Eagle3Isa isa) noexcept {
  switch (isa) {
    case Eagle3Isa::kAuto:
    case Eagle3Isa::kScalar:
      return true;
#if defined(ARCJET_E3_X86)
    case Eagle3Isa::kAvx2:
      return x86_e3_caps().avx2;
    case Eagle3Isa::kAvxVnni:
      return x86_e3_caps().avx_vnni;
#else
    case Eagle3Isa::kAvx2:
    case Eagle3Isa::kAvxVnni:
      return false;
#endif
  }
  return false;
}

const char* eagle3_isa_name(Eagle3Isa isa) noexcept {
  switch (isa) {
    case Eagle3Isa::kAuto:
      return "auto";
    case Eagle3Isa::kScalar:
      return "scalar";
    case Eagle3Isa::kAvx2:
      return "avx2";
    case Eagle3Isa::kAvxVnni:
      return "avxvnni";
  }
  return "unknown";
}

uint32_t parse_eagle3_kv_window_env(const char* env_value, uint32_t default_recent) noexcept {
  if (!env_value || env_value[0] == '\0') return default_recent;
  char* end = nullptr;
  const unsigned long v = std::strtoul(env_value, &end, 10);
  if (end == env_value || *end != '\0') return default_recent;
  if (v < 256UL || v > 65536UL) return default_recent;
  return static_cast<uint32_t>(v);
}

std::vector<int> resolve_ring_core_cpus(const std::string& sys_root,
                                        Eagle3PinPolicy policy,
                                        const std::vector<int>* allowed_cpus) {
  if (policy == Eagle3PinPolicy::kUnpinned) return {};

  auto is_allowed = [&](int c) noexcept -> bool {
    if (!allowed_cpus || allowed_cpus->empty()) return true;
    return std::find(allowed_cpus->begin(), allowed_cpus->end(), c) != allowed_cpus->end();
  };

  const std::vector<int> raw_p =
      parse_linux_cpu_list(read_small_file(sys_root + "/devices/cpu_core/cpus"));
  const std::vector<int> raw_e =
      parse_linux_cpu_list(read_small_file(sys_root + "/devices/cpu_atom/cpus"));
  const std::vector<int> raw_lpe =
      parse_linux_cpu_list(read_small_file(sys_root + "/devices/cpu_lowpower/cpus"));

  // Collect all CPUs that share an L3 cache with at least one P-core (on Arrow Lake-P 255H,
  // cpu0-5 P-cores and cpu6-13 E-cores share L3 `0-13`, while cpu14-15 LPE cores have NO L3!).
  std::vector<int> p_l3_members;
  for (int pc : raw_p) {
    const std::string cpu_dir = sys_root + "/devices/system/cpu/cpu" + std::to_string(pc) + "/cache/";
    for (int idx = 0; idx < 10; ++idx) {
      const std::string b = cpu_dir + "index" + std::to_string(idx) + "/";
      const std::string level = read_small_file(b + "level");
      if (level != "3") continue;
      if (read_small_file(b + "type") == "Instruction") continue;
      const std::vector<int> shared = parse_linux_cpu_list(read_small_file(b + "shared_cpu_list"));
      for (int sc : shared) {
        if (std::find(p_l3_members.begin(), p_l3_members.end(), sc) == p_l3_members.end()) {
          p_l3_members.push_back(sc);
        }
      }
      break;
    }
  }

  auto cpu_has_l3 = [&](int c) -> bool {
    if (!p_l3_members.empty()) {
      return std::find(p_l3_members.begin(), p_l3_members.end(), c) != p_l3_members.end();
    }
    const std::string cpu_dir = sys_root + "/devices/system/cpu/cpu" + std::to_string(c) + "/cache/";
    for (int idx = 0; idx < 10; ++idx) {
      const std::string b = cpu_dir + "index" + std::to_string(idx) + "/";
      if (read_small_file(b + "level") == "3" && read_small_file(b + "type") != "Instruction") {
        return true;
      }
    }
    return false;
  };

  std::vector<int> out;
  auto push_unique = [&](int c) {
    if (!is_allowed(c)) return;
    if (std::find(out.begin(), out.end(), c) == out.end()) out.push_back(c);
  };

  if (!raw_p.empty()) {
    for (int c : raw_p) push_unique(c);
    if (policy == Eagle3PinPolicy::kRingPE) {
      for (int c : raw_e) {
        if (std::find(raw_lpe.begin(), raw_lpe.end(), c) != raw_lpe.end()) continue;
        // Strictly include only E-cores on the L3 ring; NEVER include off-L3 LPE cores!
        if (cpu_has_l3(c)) push_unique(c);
      }
    }
    return out;
  }

  // Fallback 1: L3 shared_cpu_list on cpu0 (excludes off-L3 SoC LPE cores even if cpu_core/cpus
  // is absent on an older Linux kernel).
  {
    const std::string cpu0_dir = sys_root + "/devices/system/cpu/cpu0/cache/";
    for (int idx = 0; idx < 10; ++idx) {
      const std::string b = cpu0_dir + "index" + std::to_string(idx) + "/";
      if (read_small_file(b + "level") != "3") continue;
      if (read_small_file(b + "type") == "Instruction") continue;
      const std::vector<int> shared = parse_linux_cpu_list(read_small_file(b + "shared_cpu_list"));
      for (int c : shared) {
        if (std::find(raw_lpe.begin(), raw_lpe.end(), c) != raw_lpe.end()) continue;
        push_unique(c);
      }
      if (!out.empty()) return out;
      break;
    }
  }

  // Fallback 2: non-hybrid online CPUs filtered by allowed mask.
  const std::vector<int> online =
      parse_linux_cpu_list(read_small_file(sys_root + "/devices/system/cpu/online"));
  for (int c : online) {
    if (std::find(raw_lpe.begin(), raw_lpe.end(), c) != raw_lpe.end()) continue;
    push_unique(c);
  }
  return out;
}

void compute_backbone_aux_tap(const float* hc_l1,
                              const float* hc_l19,
                              const float* hc_l37,
                              uint32_t hidden_size,
                              float* out_aux_3h) noexcept {
  if (!hc_l1 || !hc_l19 || !hc_l37 || !out_aux_3h || hidden_size == 0u) return;
  const float* taps[3] = {hc_l1, hc_l19, hc_l37};
  for (uint32_t a = 0u; a < 3u; ++a) {
    const float* s0 = taps[a];
    const float* s1 = s0 + hidden_size;
    const float* s2 = s1 + hidden_size;
    const float* s3 = s2 + hidden_size;
    float* dst = out_aux_3h + static_cast<size_t>(a) * hidden_size;
    for (uint32_t i = 0u; i < hidden_size; ++i) {
      dst[i] = 0.25f * (s0[i] + s1[i] + s2[i] + s3[i]);
    }
  }
}

uint16_t eagle3_f32_to_f16(float x) noexcept {
  uint32_t bits = 0u;
  std::memcpy(&bits, &x, 4u);
  const uint32_t sign = (bits >> 16u) & 0x8000u;
  const uint32_t exp = (bits >> 23u) & 0xFFu;
  const uint32_t mant = bits & 0x7FFFFFu;

  if (exp == 255u) {
    if (mant == 0u) return static_cast<uint16_t>(sign | 0x7C00u);  // Inf
    return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13u));  // NaN
  }
  const int32_t unbiased = static_cast<int32_t>(exp) - 127;
  if (unbiased > 15) {
    return static_cast<uint16_t>(sign | 0x7C00u);  // Overflow -> Inf
  }
  if (unbiased < -24) {
    return static_cast<uint16_t>(sign);  // Underflow -> +/-0
  }
  if (unbiased < -14) {
    // Subnormal binary16 with round-to-nearest-even
    const uint32_t full_m = mant | 0x800000u;
    const uint32_t shift = static_cast<uint32_t>(-14 - unbiased) + 13u;
    uint32_t sub = full_m >> shift;
    const uint32_t rem = full_m & ((1u << shift) - 1u);
    const uint32_t half = 1u << (shift - 1u);
    if (rem > half || (rem == half && (sub & 1u) != 0u)) ++sub;
    return static_cast<uint16_t>(sign | sub);
  }

  uint32_t h_exp = static_cast<uint32_t>(unbiased + 15);
  uint32_t h_mant = mant >> 13u;
  const uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u) != 0u)) {
    ++h_mant;
    if (h_mant == 0x400u) {
      h_mant = 0u;
      ++h_exp;
      if (h_exp >= 31u) return static_cast<uint16_t>(sign | 0x7C00u);
    }
  }
  return static_cast<uint16_t>(sign | (h_exp << 10u) | h_mant);
}

float eagle3_f16_to_f32(uint16_t h) noexcept {
  const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16u;
  uint32_t e = (h >> 10u) & 31u;
  uint32_t m = h & 1023u;
  uint32_t o = 0u;
  if (e == 0u) {
    if (m == 0u) {
      o = s;
    } else {
      int sh = 0;
      while ((m & 1024u) == 0u) {
        m <<= 1u;
        ++sh;
      }
      m &= 1023u;
      o = s | (static_cast<uint32_t>(113 - sh) << 23u) | (m << 13u);
    }
  } else if (e == 31u) {
    o = s | 0x7F800000u | (m << 13u);
  } else {
    o = s | ((e + 112u) << 23u) | (m << 13u);
  }
  float f = 0.0f;
  std::memcpy(&f, &o, 4u);
  return f;
}

// ============================================================================
// Eagle3CpuDrafter::Impl
// ============================================================================
struct Eagle3CpuDrafter::Impl {
  struct Mat {
    uint32_t rows = 0u;
    uint32_t rpad = 0u;
    uint32_t cols = 0u;
    const uint8_t* w = nullptr;
    const float* gs = nullptr;
    bool q8 = false;
  };

  struct Act {
    uint32_t ntile = 0u;
    std::vector<int8_t> q;
    std::vector<int32_t> A;
    std::vector<float> ss;
  };

  struct Job {
    const Mat* m = nullptr;
    const Act* a = nullptr;
    float* y = nullptr;
  };

  struct Task {
    uint32_t job = 0u;
    uint32_t r0 = 0u;
    uint32_t r1 = 0u;
  };

  struct RopeTable {
    uint32_t hd = 0u;
    std::vector<double> inv_freq;
    std::vector<float> cos_cache;
    std::vector<float> sin_cache;
  };

  struct LayerState {
    uint32_t NH = 0u;
    uint32_t NKV = 0u;
    uint32_t HD = 0u;
    uint32_t QD = 0u;
    uint32_t KVD = 0u;
    uint32_t I = 0u;
    uint32_t cin = 0u;
    uint32_t rope_idx = 0u;
    uint32_t kv_gsz = 32u;
    uint32_t kv_ng = 1u;

    Mat q, k, v, o, gate, up, down;
    const float* ln_in = nullptr;
    const float* ln_post = nullptr;

    // Windowed INT8 KV storage ([kv_cap][KVD] + [kv_cap][NKV * kv_ng])
    std::vector<int8_t> k_i8;
    std::vector<int8_t> v_i8;
    std::vector<uint16_t> k_sc16;
    std::vector<uint16_t> v_sc16;

    // Optional FP32 reference KV storage ([kv_cap][KVD])
    std::vector<float> k_fp32;
    std::vector<float> v_fp32;

    // Draft ancestor chain KV (pre-allocated for up to kDraftTreeMaxNodes = 16 entries)
    std::vector<float> ck;
    std::vector<float> cv;
    uint32_t chain_len = 0u;

    // High-water mark of the oldest surviving non-sink logical position in the sliding KV ring.
    // Never shrinks on rewind(), preventing post-wrap rewind() from reading discarded future KV.
    uint32_t kv_min_recent_pos = 0u;
  };

  struct TreeNodeBuf {
    int32_t parent = -1;
    uint32_t depth = 0u;
    std::vector<float> h2;
    std::array<std::vector<float>, Eagle3HeaderInfo::kMaxLayers> k;
    std::array<std::vector<float>, Eagle3HeaderInfo::kMaxLayers> v;
  };

  struct StopHead {
    uint32_t hid = 0u;
    uint32_t k = 4u;
    std::vector<float> w1;
    std::vector<float> b1;
    std::vector<float> w2;
    float b2 = 0.0f;
    bool ok = false;
  };

  struct ScanRes {
    float best = -3e38f;
    float sec = -3e38f;
    float m = -3e38f;
    float z = 0.0f;
    int32_t bi = -1;
    int32_t si = -1;
  };

  // Weight storage (2 MiB THP mmap on Linux, 64B-aligned vector on macOS)
  void* mmap_ptr = nullptr;
  size_t mmap_sz = 0u;
  std::vector<uint8_t> store_vec;
  uint8_t* store_base = nullptr;

  Eagle3HostCallbacks host{};
  std::unique_ptr<Eagle3SpinPool> pool;

  Mat fc{};
  Mat lm{};
  Mat lm_a{};
  std::array<LayerState, Eagle3HeaderInfo::kMaxLayers> layers{};
  std::vector<RopeTable> ropes;
  std::unordered_map<std::string, const Mat*> mats_by_name;
  const float* ln_hid = nullptr;
  const float* ln_out = nullptr;
  const uint32_t* d2t_u32 = nullptr;
  std::vector<std::pair<uint32_t, uint32_t>> d2t_sorted;  // (target_id, draft_idx)
  StopHead stop{};

  Eagle3DraftScreen screen;
  uint32_t screen_top_n = 0u;
  bool last_screened = false;
  uint32_t last_screen_cnt = 0u;
  float last_mx = 0.0f;
  double last_z = 1.0;
  float last_p = 0.0f;
  float last_margin = 0.0f;
  std::vector<float> screen_out;

  // Sequence state & bounded G_ ring (FP16 for low memory)
  uint32_t aux_base = 0u;
  uint32_t aux_head_row = 0u;
  uint32_t aux_count_rows = 0u;
  uint32_t aux_cap_rows = 0u;
  std::vector<float> aux_buf;
  std::vector<uint16_t> g_ring_f16;
  std::vector<float> carry_g;
  int32_t carry_pos = -1;
  uint32_t depth = 0u;

  // Pre-allocated scratch buffers (zero steady-state heap allocations!)
  std::vector<float> emb;
  std::vector<float> g;
  std::vector<float> x;
  std::vector<float> hin;
  std::vector<float> nxt;
  std::vector<float> qo;
  std::vector<float> ko;
  std::vector<float> vo;
  std::vector<float> att;
  std::vector<float> h1;
  std::vector<float> mi;
  std::vector<float> gu;
  std::vector<float> act_ffn;
  std::vector<float> dn;
  std::vector<float> lra;
  std::vector<float> stop_f;
  std::vector<Task> tasks;
  std::vector<ScanRes> scan;
  Act ax{};
  Act ax2{};

  // Pre-allocated Split-K online-softmax merge buffers
  std::vector<float> split_m;
  std::vector<float> split_l;
  std::vector<float> split_acc;

  // Pre-allocated fixed-size draft tree node pool (16 nodes)
  std::array<TreeNodeBuf, kDraftTreeMaxNodes> tree_nodes{};
  uint32_t tree_node_count = 0u;

  // Persistent async fc.q8 overlap worker (zero per-call thread/heap allocs)
  std::vector<int> async_pin_cpus;
  std::mutex async_mu;
  std::condition_variable async_cv;
  std::condition_variable async_done_cv;
  std::thread async_thread;
  bool async_stop = false;
  bool async_in_flight = false;
  uint64_t async_req_epoch = 0ULL;
  uint32_t async_req_count = 0u;
  uint32_t async_base_pos = 0u;
  uint32_t async_valid_count = 0u;
  bool async_valid = false;
  Eagle3Isa async_isa = Eagle3Isa::kScalar;
  uint32_t async_hidden = 0u;
  uint32_t async_d_draft = 0u;
  std::vector<float> async_in;
  std::vector<float> async_out;
  Act async_ax{};

  ~Impl() {
    stop_async_worker();
    free_store();
  }

  void free_store() noexcept {
#if defined(__linux__)
    if (mmap_ptr != nullptr) {
      ::munmap(mmap_ptr, mmap_sz);
      mmap_ptr = nullptr;
      mmap_sz = 0u;
    }
#endif
    store_vec.clear();
    store_base = nullptr;
  }

  uint8_t* alloc_store(size_t bytes) {
    free_store();
#if defined(__linux__)
    const size_t align = 2ULL << 20u;
    const size_t map_sz = ((bytes + 64u + align - 1u) / align) * align;
    void* p = ::mmap(nullptr, map_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p != MAP_FAILED) {
      ::madvise(p, map_sz, MADV_HUGEPAGE);
      mmap_ptr = p;
      mmap_sz = map_sz;
      store_base = static_cast<uint8_t*>(p);
      return store_base;
    }
#endif
    store_vec.resize(bytes + 64u);
    const uintptr_t aligned =
        (reinterpret_cast<uintptr_t>(store_vec.data()) + 63u) & ~uintptr_t{63u};
    store_base = reinterpret_cast<uint8_t*>(aligned);
    return store_base;
  }

  void start_async_worker() {
    stop_async_worker();
    async_stop = false;
    async_in_flight = false;
    async_req_epoch = 0ULL;
    async_valid = false;
    async_valid_count = 0u;
    async_thread = std::thread([this] { async_loop(); });
  }

  void stop_async_worker() noexcept {
    if (async_thread.joinable()) {
      {
        std::lock_guard<std::mutex> lk(async_mu);
        async_stop = true;
      }
      async_cv.notify_all();
      async_thread.join();
    }
  }

  void quant_into(const float* src, uint32_t cols, uint32_t E, Act& dst) noexcept {
    const uint32_t nt = cols / 128u;
    dst.ntile = nt;
    for (uint32_t e = 0u; e < E; ++e) {
      for (uint32_t t = 0u; t < nt; ++t) {
        int8_t* qt = dst.q.data() + static_cast<size_t>(e) * cols + static_cast<size_t>(t) * 128u;
        int32_t sum = 0;
        dst.ss[static_cast<size_t>(e) * nt + t] =
            quant_tile128_i8(src + static_cast<size_t>(e) * cols + static_cast<size_t>(t) * 128u,
                             qt, &sum);
        dst.A[static_cast<size_t>(e) * nt + t] = sum;
      }
    }
  }

  void q8_rows(Eagle3Isa isa,
               const Mat& M,
               const Act& a,
               uint32_t E,
               float* y,
               uint32_t r0,
               uint32_t r1) const noexcept {
    const uint32_t nt = M.cols / 128u;
    const int8_t* W = reinterpret_cast<const int8_t*>(M.w);
    const uint32_t row_end = std::min(r1 * 64u, M.rpad);
    for (uint32_t r = r0 * 64u; r < row_end; ++r) {
      const int8_t* wr = W + static_cast<size_t>(r) * M.cols;
      const float* gr = M.gs + static_cast<size_t>(r) * nt;
      for (uint32_t e = 0u; e < E; ++e) {
        const int8_t* qa = a.q.data() + static_cast<size_t>(e) * M.cols;
        float acc = 0.0f;
        for (uint32_t t = 0u; t < nt; ++t) {
          int32_t z = 0;
#if defined(ARCJET_E3_X86)
          if (isa == Eagle3Isa::kAvxVnni) {
            z = q8_dot128_avxvnni(wr + static_cast<size_t>(t) * 128u,
                                  qa + static_cast<size_t>(t) * 128u);
          } else if (isa == Eagle3Isa::kAvx2) {
            z = q8_dot128_avx2(wr + static_cast<size_t>(t) * 128u,
                               qa + static_cast<size_t>(t) * 128u);
          } else {
            z = q8_dot128_scalar(wr + static_cast<size_t>(t) * 128u,
                                 qa + static_cast<size_t>(t) * 128u);
          }
#else
          (void)isa;
          z = q8_dot128_scalar(wr + static_cast<size_t>(t) * 128u,
                               qa + static_cast<size_t>(t) * 128u);
#endif
          acc = std::fmaf(static_cast<float>(z),
                          gr[t] * a.ss[static_cast<size_t>(e) * nt + t], acc);
        }
        y[static_cast<size_t>(e) * M.rpad + r] = acc;
      }
    }
  }

  void mat_gemm(Eagle3Isa isa,
                const Mat& M,
                const Act& a,
                uint32_t E,
                float* y,
                uint32_t r0,
                uint32_t r1) const noexcept {
    if (M.q8) {
      q8_rows(isa, M, a, E, y, r0, r1);
      return;
    }
    const uint32_t nt = M.cols / 128u;
#if defined(ARCJET_E3_X86)
    if (isa == Eagle3Isa::kAvxVnni) {
      n4_gemm_avxvnni(M.w, M.gs, nt, a.q.data(), M.cols, a.A.data(), a.ss.data(), E, y, M.rpad,
                      r0, r1);
      return;
    }
    if (isa == Eagle3Isa::kAvx2) {
      n4_gemm_avx2(M.w, M.gs, nt, a.q.data(), M.cols, a.A.data(), a.ss.data(), E, y, M.rpad, r0,
                   r1);
      return;
    }
#endif
    n4_gemm_scalar(M.w, M.gs, nt, a.q.data(), M.cols, a.A.data(), a.ss.data(), E, y, M.rpad, r0,
                   r1);
  }

  void gemm(Eagle3Isa isa, const Job* js, uint32_t nj, uint32_t E) noexcept {
    tasks.clear();
    for (uint32_t j = 0u; j < nj; ++j) {
      const uint32_t nrb = js[j].m->rpad / 64u;
      const uint32_t chunk =
          std::max<uint32_t>(1u, static_cast<uint32_t>((192u * 1024u) / (32u * js[j].m->cols)));
      for (uint32_t r = 0u; r < nrb; r += chunk) {
        tasks.push_back({j, r, std::min(nrb, r + chunk)});
      }
    }
    pool->run(static_cast<uint32_t>(tasks.size()), [&](uint32_t i) noexcept {
      const Task& t = tasks[i];
      const Job& J = js[t.job];
      mat_gemm(isa, *J.m, *J.a, E, J.y, t.r0, t.r1);
    });
  }

  void async_loop() noexcept {
    // Pin ONLY this dedicated async worker to the P-core ring mask (never caller, never cpu14-15).
    if (!async_pin_cpus.empty()) {
      pin_current_thread_to_cpus(async_pin_cpus);
    }
    uint64_t seen = 0ULL;
    for (;;) {
      uint32_t cnt = 0u;
      Eagle3Isa isa = Eagle3Isa::kScalar;
      {
        std::unique_lock<std::mutex> lk(async_mu);
        async_cv.wait(lk, [&] { return async_stop || async_req_epoch != seen; });
        if (async_stop) return;
        seen = async_req_epoch;
        cnt = async_req_count;
        isa = async_isa;
      }

      if (cnt > 0u && fc.w != nullptr) {
        quant_into(async_in.data(), 3u * async_hidden, cnt, async_ax);
        const uint32_t nrb = fc.rpad / 64u;
        const uint32_t chunk =
            std::max<uint32_t>(1u, static_cast<uint32_t>((192u * 1024u) / (32u * fc.cols)));
        const uint32_t ntasks = (nrb + chunk - 1u) / chunk;
        pool->run(ntasks, [&](uint32_t t_idx) noexcept {
          const uint32_t r0 = t_idx * chunk;
          const uint32_t r1 = std::min(nrb, r0 + chunk);
          mat_gemm(isa, fc, async_ax, cnt, async_out.data(), r0, r1);
        });
      }

      {
        std::lock_guard<std::mutex> lk(async_mu);
        async_valid_count = cnt;
        async_valid = (cnt > 0u);
        async_in_flight = false;
      }
      async_done_cv.notify_all();
    }
  }

  void lookup_embed(uint32_t token_id, uint32_t H, float* dst) const noexcept {
    if (host.embed_fn != nullptr) {
      host.embed_fn(host.embed_user_data, token_id, dst);
    } else if (host.embed_cb) {
      host.embed_cb(token_id, dst);
    } else {
      std::memset(dst, 0, static_cast<size_t>(H) * sizeof(float));
    }
  }

  void apply_rope(const LayerState& ly, float* v, uint32_t heads, uint32_t pos) const noexcept {
    const RopeTable& rt = ropes[ly.rope_idx];
    const uint32_t half = ly.HD / 2u;
    if (pos < kRopeCachePositions) {
      const float* cs = rt.cos_cache.data() + static_cast<size_t>(pos) * half;
      const float* sn = rt.sin_cache.data() + static_cast<size_t>(pos) * half;
      for (uint32_t h = 0u; h < heads; ++h) {
        rope_neox_inplace(v + static_cast<size_t>(h) * ly.HD, ly.HD, cs, sn);
      }
      return;
    }
    // Exact double-angle RoPE for arbitrarily large contexts (200K-1M+ tokens), stack-only.
    float cs[256];
    float sn[256];
    for (uint32_t i = 0u; i < half; ++i) {
      const double ang = static_cast<double>(pos) * rt.inv_freq[i];
      cs[i] = static_cast<float>(std::cos(ang));
      sn[i] = static_cast<float>(std::sin(ang));
    }
    for (uint32_t h = 0u; h < heads; ++h) {
      rope_neox_inplace(v + static_cast<size_t>(h) * ly.HD, ly.HD, cs, sn);
    }
  }

  uint32_t kv_phys_slot(uint32_t logical_pos, uint32_t sink, uint32_t recent) const noexcept {
    if (logical_pos < sink) return logical_pos;
    return sink + ((logical_pos - sink) % recent);
  }

  void write_kv_slot(LayerState& ly,
                     uint32_t logical_pos,
                     const float* k_row,
                     const float* v_row,
                     const Eagle3Config& cfg) noexcept {
    const uint32_t slot = kv_phys_slot(logical_pos, cfg.kv_sink_tokens, cfg.kv_recent_tokens);
    if (cfg.kv_mode == Eagle3KvMode::kInt8Windowed) {
      quant_kv_row_i8(k_row, ly.NKV, ly.HD, ly.kv_gsz,
                      ly.k_i8.data() + static_cast<size_t>(slot) * ly.KVD,
                      ly.k_sc16.data() + static_cast<size_t>(slot) * ly.NKV * ly.kv_ng);
      quant_kv_row_i8(v_row, ly.NKV, ly.HD, ly.kv_gsz,
                      ly.v_i8.data() + static_cast<size_t>(slot) * ly.KVD,
                      ly.v_sc16.data() + static_cast<size_t>(slot) * ly.NKV * ly.kv_ng);
    } else {
      std::memcpy(ly.k_fp32.data() + static_cast<size_t>(slot) * ly.KVD, k_row,
                  static_cast<size_t>(ly.KVD) * sizeof(float));
      std::memcpy(ly.v_fp32.data() + static_cast<size_t>(slot) * ly.KVD, v_row,
                  static_cast<size_t>(ly.KVD) * sizeof(float));
    }
  }

  // Multi-thread Split-K online-softmax attention over windowed real KV `[0, mr)` + `mc` chain.
  void attend(const LayerState& ly,
              const float* q,
              float* out,
              uint32_t mr,
              uint32_t mc,
              const Eagle3Config& cfg,
              uint32_t kv_cap,
              Eagle3Isa isa) noexcept {
    const uint32_t NH = ly.NH;
    const uint32_t NKV = ly.NKV;
    const uint32_t HD = ly.HD;
    const uint32_t gpk = NH / NKV;
    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
    const uint32_t sink = cfg.kv_sink_tokens;
    const uint32_t recent = cfg.kv_recent_tokens;
    const uint32_t n_sink = std::min(mr, sink);
    const uint32_t recent_lo =
        (mr <= sink)
            ? mr
            : std::max({sink, ly.kv_min_recent_pos, (mr > kv_cap) ? (mr - recent) : sink});
    const uint32_t n_recent = (mr > recent_lo) ? (mr - recent_lo) : 0u;
    const uint32_t n_real = n_sink + n_recent;
    const bool i8_mode = (cfg.kv_mode == Eagle3KvMode::kInt8Windowed);

    auto slot_of = [&](uint32_t j) noexcept -> uint32_t {
      if (j < n_sink) return j;
      const uint32_t logical_pos = recent_lo + (j - n_sink);
      return sink + ((logical_pos - sink) % recent);
    };

    uint32_t n_splits = 0u;
    if (n_real > 0u) {
      n_splits = std::clamp<uint32_t>((n_real + kSplitKChunk - 1u) / kSplitKChunk, 1u,
                                      kMaxSplitKChunks);
      if (pool->size() <= 1u) n_splits = 1u;
    }

    if (n_splits > 0u) {
      const uint32_t total_tasks = NKV * n_splits;
      const uint32_t chunk_len = (n_real + n_splits - 1u) / n_splits;

      pool->run(total_tasks, [&](uint32_t task) noexcept {
        const uint32_t kh = task / n_splits;
        const uint32_t sp = task % n_splits;
        const uint32_t j0 = sp * chunk_len;
        const uint32_t j1 = std::min(n_real, j0 + chunk_len);
        const uint32_t h0 = kh * gpk;

        for (uint32_t g = 0u; g < gpk; ++g) {
          const uint32_t h = h0 + g;
          const size_t pidx = static_cast<size_t>(h) * n_splits + sp;
          split_m[pidx] = -1e30f;
          split_l[pidx] = 0.0f;
          std::memset(split_acc.data() + pidx * HD, 0, static_cast<size_t>(HD) * sizeof(float));
        }
        if (j0 >= j1) return;

        for (uint32_t j = j0; j < j1; ++j) {
          const uint32_t phys = slot_of(j);
          const int8_t* k8 = i8_mode
                                 ? (ly.k_i8.data() + static_cast<size_t>(phys) * ly.KVD +
                                    static_cast<size_t>(kh) * HD)
                                 : nullptr;
          const uint16_t* ksc =
              i8_mode ? (ly.k_sc16.data() + static_cast<size_t>(phys) * NKV * ly.kv_ng +
                         static_cast<size_t>(kh) * ly.kv_ng)
                      : nullptr;
          const int8_t* v8 = i8_mode
                                 ? (ly.v_i8.data() + static_cast<size_t>(phys) * ly.KVD +
                                    static_cast<size_t>(kh) * HD)
                                 : nullptr;
          const uint16_t* vsc =
              i8_mode ? (ly.v_sc16.data() + static_cast<size_t>(phys) * NKV * ly.kv_ng +
                         static_cast<size_t>(kh) * ly.kv_ng)
                      : nullptr;
          const float* kf =
              !i8_mode ? (ly.k_fp32.data() + static_cast<size_t>(phys) * ly.KVD +
                          static_cast<size_t>(kh) * HD)
                       : nullptr;
          const float* vf =
              !i8_mode ? (ly.v_fp32.data() + static_cast<size_t>(phys) * ly.KVD +
                          static_cast<size_t>(kh) * HD)
                       : nullptr;

          for (uint32_t g = 0u; g < gpk; ++g) {
            const uint32_t h = h0 + g;
            const size_t pidx = static_cast<size_t>(h) * n_splits + sp;
            const float* qh = q + static_cast<size_t>(h) * HD;
            const float s =
                (i8_mode ? dot_f32_i8_grouped(isa, qh, k8, ksc, HD, ly.kv_gsz)
                         : dot_f32_f32(qh, kf, HD)) *
                scale;
            float* acc_h = split_acc.data() + pidx * HD;
            const float old_m = split_m[pidx];
            if (s > old_m) {
              const float alpha = (split_l[pidx] > 0.0f) ? std::exp(old_m - s) : 0.0f;
              for (uint32_t d = 0u; d < HD; ++d) acc_h[d] *= alpha;
              split_l[pidx] = split_l[pidx] * alpha + 1.0f;
              split_m[pidx] = s;
              if (i8_mode) {
                axpy_f32_i8_grouped(isa, acc_h, 1.0f, v8, vsc, HD, ly.kv_gsz);
              } else {
                axpy_f32_f32(acc_h, 1.0f, vf, HD);
              }
            } else {
              const float diff = s - old_m;
              if (diff > -18.0f) {
                const float w = std::exp(diff);
                split_l[pidx] += w;
                if (i8_mode) {
                  axpy_f32_i8_grouped(isa, acc_h, w, v8, vsc, HD, ly.kv_gsz);
                } else {
                  axpy_f32_f32(acc_h, w, vf, HD);
                }
              }
            }
          }
        }
      });
    }

    // Merge Split-K partials + `mc` FP32 draft ancestor chain slots per query head.
    for (uint32_t h = 0u; h < NH; ++h) {
      const uint32_t kh = h / gpk;
      const float* qh = q + static_cast<size_t>(h) * HD;
      float* oh = out + static_cast<size_t>(h) * HD;
      std::memset(oh, 0, static_cast<size_t>(HD) * sizeof(float));

      float m_max = -1e30f;
      for (uint32_t sp = 0u; sp < n_splits; ++sp) {
        const size_t pidx = static_cast<size_t>(h) * n_splits + sp;
        if (split_l[pidx] > 0.0f && split_m[pidx] > m_max) m_max = split_m[pidx];
      }
      float chain_scores[kDraftTreeMaxNodes]{};
      for (uint32_t c = 0u; c < mc; ++c) {
        const float* kc =
            ly.ck.data() + static_cast<size_t>(c) * ly.KVD + static_cast<size_t>(kh) * HD;
        const float s = dot_f32_f32(qh, kc, HD) * scale;
        chain_scores[c] = s;
        if (s > m_max) m_max = s;
      }

      double l_tot = 0.0;
      for (uint32_t sp = 0u; sp < n_splits; ++sp) {
        const size_t pidx = static_cast<size_t>(h) * n_splits + sp;
        if (!(split_l[pidx] > 0.0f)) continue;
        const float w = (split_m[pidx] == m_max) ? 1.0f : std::exp(split_m[pidx] - m_max);
        if (w == 0.0f) continue;
        l_tot += static_cast<double>(w) * static_cast<double>(split_l[pidx]);
        axpy_f32_f32(oh, w, split_acc.data() + pidx * HD, HD);
      }
      for (uint32_t c = 0u; c < mc; ++c) {
        const float diff = chain_scores[c] - m_max;
        if (diff <= -18.0f) continue;
        const float w = std::exp(diff);
        l_tot += static_cast<double>(w);
        const float* vc =
            ly.cv.data() + static_cast<size_t>(c) * ly.KVD + static_cast<size_t>(kh) * HD;
        axpy_f32_f32(oh, w, vc, HD);
      }

      const float inv_l = (l_tot > 0.0) ? static_cast<float>(1.0 / l_tot) : 0.0f;
      for (uint32_t d = 0u; d < HD; ++d) oh[d] *= inv_l;
    }
  }

  void body(Eagle3Isa isa,
            LayerState& ly,
            const float* att_in,
            const float* hin_in,
            uint32_t E,
            uint32_t d_draft,
            float eps,
            float* out_e_d) noexcept {
    quant_into(att_in, ly.QD, E, ax);
    {
      const Job j{&ly.o, &ax, h1.data()};
      gemm(isa, &j, 1u, E);
    }
    const uint32_t ro = ly.o.rpad;
    for (uint32_t e = 0u; e < E; ++e) {
      float* h1e = h1.data() + static_cast<size_t>(e) * ro;
      for (uint32_t i = 0u; i < d_draft; ++i) h1e[i] += hin_in[static_cast<size_t>(e) * d_draft + i];
      rmsnorm_plain(h1e, ly.ln_post, d_draft, eps, mi.data() + static_cast<size_t>(e) * d_draft);
    }
    quant_into(mi.data(), d_draft, E, ax);
    const uint32_t rg = ly.gate.rpad;
    {
      const Job js[2] = {{&ly.gate, &ax, gu.data()},
                         {&ly.up, &ax, gu.data() + static_cast<size_t>(E) * rg}};
      gemm(isa, js, 2u, E);
    }
    for (uint32_t e = 0u; e < E; ++e) {
      silu_mul_f32(gu.data() + static_cast<size_t>(e) * rg,
                   gu.data() + static_cast<size_t>(E) * rg + static_cast<size_t>(e) * rg, ly.I,
                   act_ffn.data() + static_cast<size_t>(e) * ly.I);
    }
    quant_into(act_ffn.data(), ly.I, E, ax);
    const uint32_t rd = ly.down.rpad;
    {
      const Job j{&ly.down, &ax, dn.data()};
      gemm(isa, &j, 1u, E);
    }
    for (uint32_t e = 0u; e < E; ++e) {
      for (uint32_t i = 0u; i < d_draft; ++i) {
        out_e_d[static_cast<size_t>(e) * d_draft + i] =
            dn[static_cast<size_t>(e) * rd + i] + h1[static_cast<size_t>(e) * ro + i];
      }
    }
  }

  float eval_stop_prob(uint32_t step, uint32_t d_draft) noexcept {
    if (!stop.ok) return 1.0f;
    const uint32_t in_dim = d_draft + stop.k + 2u;
    std::memset(stop_f.data(), 0, static_cast<size_t>(in_dim) * sizeof(float));
    std::memcpy(stop_f.data(), mi.data(), static_cast<size_t>(d_draft) * sizeof(float));
    stop_f[d_draft + std::min(step, stop.k - 1u)] = 1.0f;
    stop_f[d_draft + stop.k] = last_p;
    stop_f[d_draft + stop.k + 1u] = last_margin / 10.0f;
    float o = stop.b2;
    for (uint32_t h = 0u; h < stop.hid; ++h) {
      const float* w = stop.w1.data() + static_cast<size_t>(h) * in_dim;
      float z = stop.b1[h];
      for (uint32_t i = 0u; i < in_dim; ++i) z = std::fmaf(w[i], stop_f[i], z);
      o += (z / (1.0f + std::exp(-z))) * stop.w2[h];
    }
    return 1.0f / (1.0f + std::exp(-o));
  }

  Result<void> run_pairs(const Eagle3CpuDrafter& self,
                         const uint32_t* ctx_tokens,
                         uint32_t ctx_len,
                         uint32_t j0,
                         uint32_t E,
                         bool with_q,
                         uint32_t& real_pos,
                         uint64_t& async_fc_reuses,
                         std::vector<float>& h2) noexcept {
    const auto& hdr = self.header();
    const auto& cfg = self.config();
    const Eagle3Isa isa = self.active_isa();
    const uint32_t H = hdr.hidden_size;
    const uint32_t d = hdr.d_draft;
    const uint32_t A = 3u * H;

    if (j0 + E >= ctx_len) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "ctx_tokens too short for pairs");
    }

    if (static_cast<int32_t>(j0) == carry_pos) {
      if (E != 1u) {
        return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "carried pair must run with E == 1");
      }
      std::memcpy(g.data(), carry_g.data(), static_cast<size_t>(d) * sizeof(float));
      carry_pos = -1;
    } else if (async_valid && j0 >= async_base_pos && j0 + E <= async_base_pos + async_valid_count) {
      const uint32_t off = j0 - async_base_pos;
      std::memcpy(g.data(), async_out.data() + static_cast<size_t>(off) * d,
                  static_cast<size_t>(E) * d * sizeof(float));
      async_fc_reuses += E;
    } else {
      if (j0 < aux_base || j0 + E > aux_base + aux_count_rows) {
        return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "aux rows unavailable for pairs");
      }
      const uint32_t row_off = aux_head_row + (j0 - aux_base);
      const float* aux_ptr = aux_buf.data() + static_cast<size_t>(row_off) * A;
      quant_into(aux_ptr, A, E, ax);
      const Job j{&fc, &ax, g.data()};
      gemm(isa, &j, 1u, E);
    }

    for (uint32_t e = 0u; e < E; ++e) {
      const uint32_t slot = kv_phys_slot(j0 + e, cfg.kv_sink_tokens, cfg.kv_recent_tokens);
      uint16_t* dst = g_ring_f16.data() + static_cast<size_t>(slot) * d;
      const float* src = g.data() + static_cast<size_t>(e) * d;
      for (uint32_t i = 0u; i < d; ++i) dst[i] = eagle3_f32_to_f16(src[i]);
    }

    const uint32_t cin0 = H + d;
    for (uint32_t e = 0u; e < E; ++e) {
      lookup_embed(ctx_tokens[j0 + e + 1u], H, emb.data());
      rmsnorm_plain(emb.data(), layers[0].ln_in, H, hdr.eps, x.data() + static_cast<size_t>(e) * cin0);
      rmsnorm_plain(g.data() + static_cast<size_t>(e) * d, ln_hid, d, hdr.eps,
                    x.data() + static_cast<size_t>(e) * cin0 + H);
    }
    std::memcpy(hin.data(), g.data(), static_cast<size_t>(E) * d * sizeof(float));
    for (uint32_t l = 0u; l < hdr.n_layers; ++l) layers[l].chain_len = 0u;

    for (uint32_t l = 0u; l < hdr.n_layers; ++l) {
      auto& ly = layers[l];
      const bool is_last = (l + 1u == hdr.n_layers);
      if (l > 0u) {
        for (uint32_t e = 0u; e < E; ++e) {
          rmsnorm_plain(hin.data() + static_cast<size_t>(e) * d, ly.ln_in, d, hdr.eps,
                        x.data() + static_cast<size_t>(e) * d);
        }
      }
      quant_into(x.data(), ly.cin, E, ax);
      const bool need_q = !is_last || with_q;
      const Job js[3] = {
          {&ly.k, &ax, ko.data()},
          {&ly.v, &ax, vo.data()},
          {&ly.q, &ax, qo.data()},
      };
      gemm(isa, js, need_q ? 3u : 2u, E);

      const uint32_t kv_cap = self.kv_capacity();
      if (!is_last) {
        // Strict per-token write -> attend order so post-wrap batches (`j0 + E > kv_cap`)
        // NEVER overwrite ring slots before earlier tokens in the batch attend to them!
        for (uint32_t e = 0u; e < E; ++e) {
          const uint32_t pos_e = j0 + e;
          float* ke = ko.data() + static_cast<size_t>(e) * ly.KVD;
          const float* ve = vo.data() + static_cast<size_t>(e) * ly.KVD;
          apply_rope(ly, ke, ly.NKV, pos_e);
          write_kv_slot(ly, pos_e, ke, ve, cfg);
          if (pos_e + 1u > kv_cap) {
            ly.kv_min_recent_pos =
                std::max(ly.kv_min_recent_pos, pos_e + 1u - cfg.kv_recent_tokens);
          }
          float* qe = qo.data() + static_cast<size_t>(e) * ly.QD;
          apply_rope(ly, qe, ly.NH, pos_e);
          attend(ly, qe, att.data() + static_cast<size_t>(e) * ly.QD, pos_e + 1u, 0u, cfg, kv_cap,
                 isa);
        }
        body(isa, ly, att.data(), hin.data(), E, d, hdr.eps, nxt.data());
        std::memcpy(hin.data(), nxt.data(), static_cast<size_t>(E) * d * sizeof(float));
      } else {
        for (uint32_t e = 0u; e < E; ++e) {
          const uint32_t pos_e = j0 + e;
          float* ke = ko.data() + static_cast<size_t>(e) * ly.KVD;
          const float* ve = vo.data() + static_cast<size_t>(e) * ly.KVD;
          apply_rope(ly, ke, ly.NKV, pos_e);
          write_kv_slot(ly, pos_e, ke, ve, cfg);
          if (pos_e + 1u > kv_cap) {
            ly.kv_min_recent_pos =
                std::max(ly.kv_min_recent_pos, pos_e + 1u - cfg.kv_recent_tokens);
          }
        }
        real_pos = j0 + E;
        if (with_q) {
          float* ql = qo.data() + static_cast<size_t>(E - 1u) * ly.QD;
          apply_rope(ly, ql, ly.NH, j0 + E - 1u);
          attend(ly, ql, att.data(), real_pos, 0u, cfg, kv_cap, isa);
          body(isa, ly, att.data(), hin.data() + static_cast<size_t>(E - 1u) * d, 1u, d, hdr.eps,
               h2.data());
        }
      }
    }
    return Result<void>::Ok();
  }

  void drop_consumed_aux(uint32_t real_pos) noexcept {
    if (real_pos <= aux_base) return;
    const uint32_t used = std::min(real_pos - aux_base, aux_count_rows);
    if (used == 0u) return;
    aux_head_row += used;
    aux_count_rows -= used;
    aux_base += used;
    if (aux_count_rows == 0u) aux_head_row = 0u;
  }

  uint32_t eval_head_and_softmax(const Eagle3CpuDrafter& self,
                                 const std::vector<float>& h2,
                                 std::vector<float>& lg,
                                 float* out_p) noexcept {
    const auto& hdr = self.header();
    const Eagle3Isa isa = self.active_isa();
    const uint32_t d = hdr.d_draft;
    const uint32_t V = hdr.vocab_size;

    rmsnorm_plain(h2.data(), ln_out, d, hdr.eps, mi.data());
    quant_into(mi.data(), d, 1u, ax);

    if (screen_top_n > 0u && screen.ready() && hdr.head_kind == 0u && !lm.q8) {
      screen.screen(*pool, isa, mi.data());
      const uint32_t n = screen.select(screen_top_n, V);
      const int32_t* cands = screen.candidates();
      float* out = screen_out.data();
      screen.rerank(*pool, isa, cands, n, ax.q.data(), ax.A.data(), ax.ss.data(), out);

      uint32_t bi = 0u;
      for (uint32_t i = 1u; i < n; ++i) {
        if (std::isfinite(out[i]) && (!std::isfinite(out[bi]) || out[i] > out[bi])) bi = i;
      }
      uint32_t si = (bi == 0u) ? std::min(1u, n > 0u ? n - 1u : 0u) : 0u;
      for (uint32_t i = 0u; i < n; ++i) {
        if (i != bi && std::isfinite(out[i]) && (!std::isfinite(out[si]) || out[i] > out[si])) {
          si = i;
        }
      }
      const float mx = (n > 0u && std::isfinite(out[bi])) ? out[bi] : 0.0f;
      double z = 0.0;
      for (uint32_t i = 0u; i < n; ++i) {
        if (!std::isfinite(out[i])) continue;
        const float diff = out[i] - mx;
        if (diff > -18.0f) z += std::exp(static_cast<double>(diff));
      }
      if (!(z > 0.0)) z = 1.0;

      last_screened = true;
      last_screen_cnt = n;
      last_mx = mx;
      last_z = z;
      last_p = static_cast<float>(1.0 / z);
      last_margin = (n > 1u) ? (mx - out[si]) : 0.0f;
      if (out_p) *out_p = last_p;
      return (n > 0u) ? static_cast<uint32_t>(cands[bi]) : 0u;
    }

    const Act* act_ptr = &ax;
    if (hdr.head_kind == 1u) {
      const Job ja{&lm_a, &ax, lra.data()};
      gemm(isa, &ja, 1u, 1u);
      quant_into(lra.data(), hdr.head_rank, 1u, ax2);
      act_ptr = &ax2;
    }
    const Job jl{&lm, act_ptr, lg.data()};
    gemm(isa, &jl, 1u, 1u);

    uint32_t bi = 0u;
    for (uint32_t i = 1u; i < V; ++i) {
      if (std::isfinite(lg[i]) && (!std::isfinite(lg[bi]) || lg[i] > lg[bi])) bi = i;
    }
    uint32_t si = (bi == 0u) ? std::min(1u, V > 0u ? V - 1u : 0u) : 0u;
    for (uint32_t i = 0u; i < V; ++i) {
      if (i != bi && std::isfinite(lg[i]) && (!std::isfinite(lg[si]) || lg[i] > lg[si])) si = i;
    }
    const float mx = std::isfinite(lg[bi]) ? lg[bi] : 0.0f;
    double z = 0.0;
    for (uint32_t i = 0u; i < V; ++i) {
      if (!std::isfinite(lg[i])) continue;
      const float diff = lg[i] - mx;
      if (diff > -18.0f) z += std::exp(static_cast<double>(diff));
    }
    if (!(z > 0.0)) z = 1.0;

    last_screened = false;
    last_screen_cnt = 0u;
    last_mx = mx;
    last_z = z;
    last_p = static_cast<float>(1.0 / z);
    last_margin = (V > 1u) ? (mx - lg[si]) : 0.0f;
    if (out_p) *out_p = last_p;
    return bi;
  }

  uint32_t extract_top_k(const Eagle3CpuDrafter& self,
                         const std::vector<float>& lg,
                         uint32_t k,
                         uint32_t* out_ids,
                         float* out_probs) const noexcept {
    const uint32_t kk = std::clamp(k, 1u, 8u);
    int32_t bi[8];
    float bv[8];
    for (uint32_t i = 0u; i < kk; ++i) {
      bi[i] = -1;
      bv[i] = -3e38f;
    }
    auto offer = [&](float v, int32_t idx) noexcept {
      if (!std::isfinite(v) || v <= bv[kk - 1u]) return;
      uint32_t p = kk - 1u;
      while (p > 0u && v > bv[p - 1u]) {
        bv[p] = bv[p - 1u];
        bi[p] = bi[p - 1u];
        --p;
      }
      bv[p] = v;
      bi[p] = idx;
    };

    if (last_screened) {
      const int32_t* cands = screen.candidates();
      for (uint32_t i = 0u; i < last_screen_cnt; ++i) {
        offer(screen_out[i], cands[i]);
      }
    } else {
      const uint32_t V = self.header().vocab_size;
      for (uint32_t i = 0u; i < V; ++i) {
        offer(lg[i], static_cast<int32_t>(i));
      }
    }

    uint32_t cnt = 0u;
    for (uint32_t i = 0u; i < kk && bi[i] >= 0; ++i) {
      if (out_ids) out_ids[cnt] = self.map_draft_to_target(static_cast<uint32_t>(bi[i]));
      if (out_probs) {
        out_probs[cnt] = static_cast<float>(
            std::exp(static_cast<double>(bv[i]) - static_cast<double>(last_mx)) / last_z);
      }
      ++cnt;
    }
    return cnt;
  }
};

// ============================================================================
// Eagle3CpuDrafter lifecycle & overflow-safe E3L4 v2 loader
// ============================================================================

Eagle3CpuDrafter::Eagle3CpuDrafter() : impl_(std::make_unique<Impl>()) {}

Eagle3CpuDrafter::~Eagle3CpuDrafter() {
  (void)wait_fc();
  if (impl_) impl_->stop_async_worker();
}

Result<void> Eagle3CpuDrafter::load(const std::string& path,
                                    const Eagle3HostCallbacks& host,
                                    const Eagle3Config& cfg) {
  std::FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) {
    return Result<void>::Err(ErrorCode::IO_ERROR, "cannot open .e3 file: " + path);
  }
  if (std::fseek(f, 0, SEEK_END) != 0) {
    std::fclose(f);
    return Result<void>::Err(ErrorCode::IO_ERROR, "fseek failed on .e3 file: " + path);
  }
  const long raw_sz = std::ftell(f);
  if (raw_sz <= 0 || static_cast<uint64_t>(raw_sz) > kMaxFileBytes) {
    std::fclose(f);
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                             "invalid .e3 file size: " + std::to_string(raw_sz));
  }
  std::fseek(f, 0, SEEK_SET);
  std::vector<uint8_t> buf(static_cast<size_t>(raw_sz));
  if (std::fread(buf.data(), 1u, buf.size(), f) != buf.size()) {
    std::fclose(f);
    return Result<void>::Err(ErrorCode::IO_ERROR, "short read on .e3 file: " + path);
  }
  std::fclose(f);
  return load_from_memory(buf.data(), buf.size(), host, cfg);
}

Result<void> Eagle3CpuDrafter::load_from_memory(const uint8_t* data,
                                                size_t size,
                                                const Eagle3HostCallbacks& host,
                                                const Eagle3Config& cfg) {
  loaded_ = false;
  (void)wait_fc();
  impl_->stop_async_worker();

  if (!data || size < 16u || static_cast<uint64_t>(size) > kMaxFileBytes) {
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "E3L4 buffer missing or invalid size");
  }
  if (std::memcmp(data, "E3L4", 4u) != 0) {
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "bad E3L4 magic");
  }

  uint32_t n_entries = 0u;
  std::memcpy(&n_entries, data + 4u, 4u);
  if (n_entries == 0u || n_entries > 512u) {
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "invalid E3L4 entry count");
  }

  uint32_t h[32]{};
  std::memcpy(h, data + 8u, 8u);  // h[0] = version, h[1] = hdr_u32
  if (h[0] != 2u || h[1] < 16u || h[1] > 32u) {
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "unsupported E3L4 header version/size");
  }
  const uint64_t hdr_bytes = static_cast<uint64_t>(h[1]) * 4ULL;
  if (8ULL + hdr_bytes > static_cast<uint64_t>(size)) {
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "truncated E3L4 header");
  }
  std::memcpy(h, data + 8u, static_cast<size_t>(hdr_bytes));

  Eagle3HeaderInfo info{};
  info.version = h[0];
  info.hdr_u32 = h[1];
  info.n_entries = n_entries;
  info.hidden_size = h[2];
  info.d_draft = h[3];
  info.n_layers = h[4];
  info.aux_layers_1based = {h[5], h[6], h[7]};
  info.vocab_size = h[8];
  info.head_kind = h[9];
  info.head_rank = h[10];
  info.flags = h[11];
  info.has_d2t = (info.flags & 1u) != 0u;
  info.has_stop_head = (info.flags & 2u) != 0u;
  info.stop_hid = info.has_stop_head ? h[12] : 0u;
  info.stop_k = info.has_stop_head ? h[13] : 0u;
  std::memcpy(&info.rope_theta, &h[14], 4u);
  std::memcpy(&info.eps, &h[15], 4u);

  if (info.hidden_size == 0u || (info.hidden_size % 128u) != 0u || info.hidden_size > 32768u) {
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "invalid E3L4 hidden_size");
  }
  if (host.expected_hidden_size != 0u && info.hidden_size != host.expected_hidden_size) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "E3L4 hidden_size mismatch with host");
  }
  if (info.d_draft == 0u || (info.d_draft % 128u) != 0u || info.d_draft > 16384u) {
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "invalid E3L4 d_draft");
  }
  if (info.n_layers == 0u || info.n_layers > Eagle3HeaderInfo::kMaxLayers ||
      info.hdr_u32 < 16u + 4u * info.n_layers) {
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "invalid E3L4 n_layers");
  }
  if (info.vocab_size == 0u || info.vocab_size > 1048576u) {
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "invalid E3L4 vocab_size");
  }
  if (info.head_kind > 1u) {
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "invalid E3L4 head_kind");
  }
  if (info.head_kind == 0u) {
    info.head_rank = 0u;  // Force 0 so malformed h[10] cannot inflate scratch allocations
  } else if (info.head_rank == 0u || info.head_rank > 16384u || (info.head_rank % 128u) != 0u) {
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "invalid E3L4 head_rank");
  }
  if (!std::isfinite(info.rope_theta) || !(info.rope_theta > 0.0f) || !std::isfinite(info.eps) ||
      !(info.eps > 0.0f)) {
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "invalid E3L4 rope_theta/eps");
  }
  if (info.has_stop_head &&
      (info.stop_hid == 0u || info.stop_hid > 1024u || info.stop_k == 0u || info.stop_k > 32u)) {
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "invalid E3L4 stop_head dimensions");
  }

  for (uint32_t l = 0u; l < info.n_layers; ++l) {
    auto& ly = info.layers[l];
    ly.num_heads = h[16u + 4u * l + 0u];
    ly.num_kv_heads = h[16u + 4u * l + 1u];
    ly.head_dim = h[16u + 4u * l + 2u];
    ly.intermediate_size = h[16u + 4u * l + 3u];
    if (ly.num_heads == 0u || ly.num_kv_heads == 0u || (ly.num_heads % ly.num_kv_heads) != 0u ||
        ly.head_dim == 0u || (ly.head_dim % 2u) != 0u || ly.head_dim > 512u ||
        ly.intermediate_size == 0u || ly.intermediate_size > 65536u ||
        (ly.intermediate_size % 128u) != 0u) {
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "invalid E3L4 layer geometry");
    }
    const uint64_t qd64 = static_cast<uint64_t>(ly.num_heads) * ly.head_dim;
    const uint64_t kvd64 = static_cast<uint64_t>(ly.num_kv_heads) * ly.head_dim;
    if (qd64 == 0ULL || qd64 > 65536ULL || (qd64 % 128ULL) != 0ULL || kvd64 == 0ULL ||
        kvd64 > 65536ULL || (kvd64 % 64ULL) != 0ULL) {
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "invalid E3L4 QD/KVD alignment");
    }
  }

  // Overflow-safe entry table parsing.
  struct DiskEnt {
    char name[64];
    uint32_t type;
    uint32_t rows;
    uint32_t cols;
    uint32_t pad;
    uint64_t off;
    uint64_t bytes;
  };
  static_assert(sizeof(DiskEnt) == 96u);

  const uint64_t table_off = 8ULL + hdr_bytes;
  const uint64_t table_bytes = static_cast<uint64_t>(n_entries) * sizeof(DiskEnt);
  if (table_off > static_cast<uint64_t>(size) ||
      table_bytes > static_cast<uint64_t>(size) - table_off) {
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "truncated E3L4 entry table");
  }
  const uint64_t data_min_off = table_off + table_bytes;

  std::vector<DiskEnt> ents(n_entries);
  std::memcpy(ents.data(), data + table_off, static_cast<size_t>(table_bytes));

  std::unordered_map<std::string, const DiskEnt*> by_name;
  by_name.reserve(static_cast<size_t>(n_entries) * 2u);
  uint64_t max_end = data_min_off;
  for (uint32_t i = 0u; i < n_entries; ++i) {
    const DiskEnt& e = ents[i];
    const size_t nlen = strnlen(e.name, sizeof(e.name));
    if (nlen == 0u) {
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "empty E3L4 entry name");
    }
    const std::string key(e.name, nlen);
    if (by_name.count(key) != 0u) {
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "duplicate E3L4 entry: " + key);
    }
    if (e.off < data_min_off) {
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                               "E3L4 entry overlaps header/table: " + key);
    }
    // Strictly overflow-safe range check (`e.off + e.bytes` cannot wraparound uint64_t).
    if (e.bytes > static_cast<uint64_t>(size) ||
        e.off > static_cast<uint64_t>(size) - e.bytes) {
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                               "E3L4 entry out of bounds or overflow: " + key);
    }
    max_end = std::max(max_end, e.off + e.bytes);
    by_name.emplace(key, &e);
  }

  // Copy into aligned / THP weight store so all typed pointers stay validly aligned.
  uint8_t* base = impl_->alloc_store(static_cast<size_t>(max_end));
  if (!base) {
    return Result<void>::Err(ErrorCode::OUT_OF_MEMORY, "failed to allocate E3L4 weight store");
  }
  std::memcpy(base, data, static_cast<size_t>(max_end));
  store_bytes_ = static_cast<size_t>(max_end);

  std::string err_msg;
  auto load_mat = [&](const std::string& name, uint32_t rows, uint32_t cols,
                      bool require_rows_mult64) -> Impl::Mat {
    Impl::Mat m{};
    if (!err_msg.empty()) return m;
    if (cols == 0u || (cols % 128u) != 0u || (require_rows_mult64 && (rows % 64u) != 0u)) {
      err_msg = "invalid matrix shape: " + name;
      return m;
    }
    const uint64_t rpad = ((static_cast<uint64_t>(rows) + 63ULL) / 64ULL) * 64ULL;
    const uint64_t nt = static_cast<uint64_t>(cols) / 128ULL;

    auto it_q8 = by_name.find(name + ".q8");
    if (it_q8 != by_name.end()) {
      auto it_gs = by_name.find(name + ".gs");
      if (it_gs == by_name.end()) {
        err_msg = "missing .gs for " + name + ".q8";
        return m;
      }
      const DiskEnt* ew = it_q8->second;
      const DiskEnt* eg = it_gs->second;
      if (ew->rows != rows || ew->cols != cols || eg->rows != rows || eg->cols != cols ||
          ew->bytes != rpad * static_cast<uint64_t>(cols) || eg->bytes != rpad * nt * 4ULL ||
          (eg->off % 4ULL) != 0ULL) {
        err_msg = "wrong shape/bytes/alignment for " + name + ".q8";
        return m;
      }
      m.rows = rows;
      m.rpad = static_cast<uint32_t>(rpad);
      m.cols = cols;
      m.q8 = true;
      m.w = base + ew->off;
      m.gs = reinterpret_cast<const float*>(base + eg->off);
      return m;
    }

    auto it_n4 = by_name.find(name + ".n4");
    auto it_gs = by_name.find(name + ".gs");
    if (it_n4 == by_name.end() || it_gs == by_name.end()) {
      err_msg = "missing .n4/.gs for " + name;
      return m;
    }
    const DiskEnt* ew = it_n4->second;
    const DiskEnt* eg = it_gs->second;
    if (ew->rows != rows || ew->cols != cols || eg->rows != rows || eg->cols != cols ||
        ew->bytes != (rpad * static_cast<uint64_t>(cols)) / 2ULL || eg->bytes != rpad * nt * 4ULL ||
        (eg->off % 4ULL) != 0ULL) {
      err_msg = "wrong shape/bytes/alignment for " + name + ".n4";
      return m;
    }
    m.rows = rows;
    m.rpad = static_cast<uint32_t>(rpad);
    m.cols = cols;
    m.q8 = false;
    m.w = base + ew->off;
    m.gs = reinterpret_cast<const float*>(base + eg->off);
    return m;
  };

  auto load_f32_vec = [&](const std::string& name, uint32_t count) -> const float* {
    if (!err_msg.empty()) return nullptr;
    auto it = by_name.find(name);
    if (it == by_name.end()) {
      err_msg = "missing vector: " + name;
      return nullptr;
    }
    const DiskEnt* e = it->second;
    if (e->bytes != static_cast<uint64_t>(count) * 4ULL || (e->off % 4ULL) != 0ULL) {
      err_msg = "wrong size/alignment for vector: " + name;
      return nullptr;
    }
    return reinterpret_cast<const float*>(base + e->off);
  };

  impl_->mats_by_name.clear();
  impl_->fc = load_mat("fc", info.d_draft, 3u * info.hidden_size, /*require_rows_mult64=*/true);
  impl_->mats_by_name["fc"] = &impl_->fc;

  uint32_t max_qd = 0u;
  uint32_t max_kvd = 0u;
  uint32_t max_i = 0u;
  uint32_t max_i_rpad = 0u;
  uint32_t max_nh = 0u;
  uint32_t max_hd = 0u;

  for (uint32_t l = 0u; l < info.n_layers && err_msg.empty(); ++l) {
    Impl::LayerState& ly = impl_->layers[l];
    ly.NH = info.layers[l].num_heads;
    ly.NKV = info.layers[l].num_kv_heads;
    ly.HD = info.layers[l].head_dim;
    ly.I = info.layers[l].intermediate_size;
    ly.QD = ly.NH * ly.HD;
    ly.KVD = ly.NKV * ly.HD;
    ly.cin = (l == 0u) ? (info.hidden_size + info.d_draft) : info.d_draft;
    ly.kv_gsz = ((ly.HD % kKvGroupSize) == 0u) ? kKvGroupSize : ly.HD;
    ly.kv_ng = ly.HD / ly.kv_gsz;

    const std::string pfx = "L" + std::to_string(l) + ".";
    ly.q = load_mat(pfx + "q", ly.QD, ly.cin, true);
    ly.k = load_mat(pfx + "k", ly.KVD, ly.cin, true);
    ly.v = load_mat(pfx + "v", ly.KVD, ly.cin, true);
    ly.o = load_mat(pfx + "o", info.d_draft, ly.QD, true);
    ly.gate = load_mat(pfx + "gate", ly.I, info.d_draft, true);
    ly.up = load_mat(pfx + "up", ly.I, info.d_draft, true);
    ly.down = load_mat(pfx + "down", info.d_draft, ly.I, true);

    impl_->mats_by_name[pfx + "q"] = &ly.q;
    impl_->mats_by_name[pfx + "k"] = &ly.k;
    impl_->mats_by_name[pfx + "v"] = &ly.v;
    impl_->mats_by_name[pfx + "o"] = &ly.o;
    impl_->mats_by_name[pfx + "gate"] = &ly.gate;
    impl_->mats_by_name[pfx + "up"] = &ly.up;
    impl_->mats_by_name[pfx + "down"] = &ly.down;

    if (l == 0u) {
      ly.ln_in = load_f32_vec("L0.input_layernorm", info.hidden_size);
      impl_->ln_hid = load_f32_vec("L0.hidden_norm", info.d_draft);
    } else {
      ly.ln_in = load_f32_vec(pfx + "input_layernorm", info.d_draft);
    }
    ly.ln_post = load_f32_vec(pfx + "post_attention_layernorm", info.d_draft);

    max_qd = std::max(max_qd, ly.QD);
    max_kvd = std::max(max_kvd, ly.KVD);
    max_i = std::max(max_i, ly.I);
    max_i_rpad = std::max(max_i_rpad, ly.gate.rpad);
    max_nh = std::max(max_nh, ly.NH);
    max_hd = std::max(max_hd, ly.HD);
  }

  if (info.head_kind == 0u) {
    impl_->lm = load_mat("lm_head", info.vocab_size, info.d_draft, /*require_rows_mult64=*/false);
    impl_->mats_by_name["lm_head"] = &impl_->lm;
  } else {
    impl_->lm_a = load_mat("lm_a", info.head_rank, info.d_draft, true);
    impl_->lm = load_mat("lm_b", info.vocab_size, info.head_rank, false);
    impl_->mats_by_name["lm_a"] = &impl_->lm_a;
    impl_->mats_by_name["lm_b"] = &impl_->lm;
  }
  impl_->ln_out = load_f32_vec("norm", info.d_draft);

  impl_->d2t_u32 = nullptr;
  impl_->d2t_sorted.clear();
  if (info.has_d2t && err_msg.empty()) {
    auto it = by_name.find("d2t");
    if (it == by_name.end() ||
        it->second->bytes != static_cast<uint64_t>(info.vocab_size) * 4ULL ||
        (it->second->off % 4ULL) != 0ULL) {
      err_msg = "missing or invalid d2t table";
    } else {
      impl_->d2t_u32 = reinterpret_cast<const uint32_t*>(base + it->second->off);
      impl_->d2t_sorted.resize(info.vocab_size);
      for (uint32_t i = 0u; i < info.vocab_size; ++i) {
        impl_->d2t_sorted[i] = {impl_->d2t_u32[i], i};
      }
      std::sort(impl_->d2t_sorted.begin(), impl_->d2t_sorted.end(),
                [](const auto& a, const auto& b) { return a.first < b.first; });
    }
  }

  impl_->stop = Impl::StopHead{};
  stop_ok_ = false;
  if (info.has_stop_head && err_msg.empty()) {
    auto it = by_name.find("stop_head");
    const uint64_t in_dim = static_cast<uint64_t>(info.d_draft) + info.stop_k + 2ULL;
    const uint64_t exp_elems =
        static_cast<uint64_t>(info.stop_hid) * in_dim + 2ULL * info.stop_hid + 1ULL;
    if (it == by_name.end() || it->second->bytes != exp_elems * 2ULL ||
        (it->second->off % 2ULL) != 0ULL) {
      err_msg = "missing or invalid stop_head tensor";
    } else {
      const uint16_t* p = reinterpret_cast<const uint16_t*>(base + it->second->off);
      impl_->stop.hid = info.stop_hid;
      impl_->stop.k = info.stop_k;
      impl_->stop.w1.resize(static_cast<size_t>(info.stop_hid) * static_cast<size_t>(in_dim));
      impl_->stop.b1.resize(info.stop_hid);
      impl_->stop.w2.resize(info.stop_hid);
      size_t o = 0u;
      for (float& v : impl_->stop.w1) v = eagle3_f16_to_f32(p[o++]);
      for (float& v : impl_->stop.b1) v = eagle3_f16_to_f32(p[o++]);
      for (float& v : impl_->stop.w2) v = eagle3_f16_to_f32(p[o++]);
      impl_->stop.b2 = eagle3_f16_to_f32(p[o++]);
      impl_->stop.ok = true;
      stop_ok_ = true;
    }
  }

  if (!err_msg.empty()) {
    impl_->free_store();
    store_bytes_ = 0u;
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, err_msg);
  }

  // Resolve active ISA.
  Eagle3Isa chosen_isa = (cfg.isa == Eagle3Isa::kAuto) ? detect_best_eagle3_isa() : cfg.isa;
  if (!eagle3_isa_available(chosen_isa)) chosen_isa = detect_best_eagle3_isa();
  active_isa_ = chosen_isa;

  // Resolve on-ring CPUs (excluding cpu14-15 LPE on Arrow Lake-P 255H) and initialize pool.
  if (cfg.kv_sink_tokens > 4096u || cfg.kv_recent_tokens > 65536u) {
    impl_->free_store();
    store_bytes_ = 0u;
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "E3L4 KV window config out of bounds");
  }
  cfg_ = cfg;
  if (cfg_.kv_recent_tokens < 4u) cfg_.kv_recent_tokens = 4u;
  kv_cap_ = cfg_.kv_sink_tokens + cfg_.kv_recent_tokens;

  pinned_cpus_.clear();
  impl_->async_pin_cpus.clear();
  if (cfg_.pin_policy != Eagle3PinPolicy::kUnpinned) {
    std::vector<int> allowed;
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (::sched_getaffinity(0, sizeof(set), &set) == 0) {
      for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (CPU_ISSET(c, &set)) allowed.push_back(c);
      }
    }
#endif
    const std::vector<int>* allowed_ptr = allowed.empty() ? nullptr : &allowed;
    pinned_cpus_ = resolve_ring_core_cpus("/sys", cfg_.pin_policy, allowed_ptr);
    impl_->async_pin_cpus = resolve_ring_core_cpus("/sys", Eagle3PinPolicy::kPOnly, allowed_ptr);
    if (impl_->async_pin_cpus.empty()) impl_->async_pin_cpus = pinned_cpus_;
  }

  uint32_t n_threads = cfg_.num_threads;
  if (n_threads == 0u) {
    if (!pinned_cpus_.empty()) {
      n_threads = static_cast<uint32_t>(pinned_cpus_.size());
    } else {
      n_threads = std::max(1u, std::min(14u, std::thread::hardware_concurrency()));
    }
  }
  impl_->pool = std::make_unique<Eagle3SpinPool>(n_threads, pinned_cpus_);

  // Precompute RoPE tables (cos/sin cache for [0..4095], exact double inv_freq for >= 4096).
  impl_->ropes.clear();
  for (uint32_t l = 0u; l < info.n_layers; ++l) {
    const uint32_t hd = impl_->layers[l].HD;
    int found = -1;
    for (size_t r = 0u; r < impl_->ropes.size(); ++r) {
      if (impl_->ropes[r].hd == hd) {
        found = static_cast<int>(r);
        break;
      }
    }
    if (found < 0) {
      Impl::RopeTable rt;
      rt.hd = hd;
      const uint32_t half = hd / 2u;
      rt.inv_freq.resize(half);
      rt.cos_cache.resize(static_cast<size_t>(kRopeCachePositions) * half);
      rt.sin_cache.resize(static_cast<size_t>(kRopeCachePositions) * half);
      for (uint32_t i = 0u; i < half; ++i) {
        const double inv =
            1.0 / std::pow(static_cast<double>(info.rope_theta),
                           static_cast<double>(2u * i) / static_cast<double>(hd));
        rt.inv_freq[i] = inv;
        for (uint32_t p = 0u; p < kRopeCachePositions; ++p) {
          const double ang = static_cast<double>(p) * inv;
          rt.cos_cache[static_cast<size_t>(p) * half + i] = static_cast<float>(std::cos(ang));
          rt.sin_cache[static_cast<size_t>(p) * half + i] = static_cast<float>(std::sin(ang));
        }
      }
      impl_->ropes.push_back(std::move(rt));
      found = static_cast<int>(impl_->ropes.size() - 1u);
    }
    impl_->layers[l].rope_idx = static_cast<uint32_t>(found);
  }

  // Pre-allocate bounded KV cache + chain buffers + G_ ring (ZERO steady-state allocs!).
  for (uint32_t l = 0u; l < info.n_layers; ++l) {
    Impl::LayerState& ly = impl_->layers[l];
    ly.k_i8.clear();
    ly.v_i8.clear();
    ly.k_sc16.clear();
    ly.v_sc16.clear();
    ly.k_fp32.clear();
    ly.v_fp32.clear();
    if (cfg_.kv_mode == Eagle3KvMode::kInt8Windowed) {
      ly.k_i8.assign(static_cast<size_t>(kv_cap_) * ly.KVD, 0);
      ly.v_i8.assign(static_cast<size_t>(kv_cap_) * ly.KVD, 0);
      ly.k_sc16.assign(static_cast<size_t>(kv_cap_) * ly.NKV * ly.kv_ng, 0u);
      ly.v_sc16.assign(static_cast<size_t>(kv_cap_) * ly.NKV * ly.kv_ng, 0u);
    } else {
      ly.k_fp32.assign(static_cast<size_t>(kv_cap_) * ly.KVD, 0.0f);
      ly.v_fp32.assign(static_cast<size_t>(kv_cap_) * ly.KVD, 0.0f);
    }
    ly.ck.assign(static_cast<size_t>(kDraftTreeMaxNodes) * ly.KVD, 0.0f);
    ly.cv.assign(static_cast<size_t>(kDraftTreeMaxNodes) * ly.KVD, 0.0f);
    ly.chain_len = 0u;
    ly.kv_min_recent_pos = cfg_.kv_sink_tokens;
  }

  // Pre-allocate ALL hot-path scratch buffers once!
  const uint32_t max_act_cols =
      std::max({3u * info.hidden_size, info.hidden_size + info.d_draft, max_qd, max_i,
                info.head_rank});
  const uint32_t max_nt = max_act_cols / 128u;
  impl_->ax.q.assign(static_cast<size_t>(kBatch) * max_act_cols + 64u, 0);
  impl_->ax.A.assign(static_cast<size_t>(kBatch) * max_nt, 0);
  impl_->ax.ss.assign(static_cast<size_t>(kBatch) * max_nt, 0.0f);
  impl_->ax2.q.assign(static_cast<size_t>(max_act_cols) + 64u, 0);
  impl_->ax2.A.assign(max_nt, 0);
  impl_->ax2.ss.assign(max_nt, 0.0f);

  impl_->emb.assign(info.hidden_size, 0.0f);
  impl_->g.assign(static_cast<size_t>(kBatch) * info.d_draft, 0.0f);
  impl_->x.assign(static_cast<size_t>(kBatch) * (info.hidden_size + info.d_draft), 0.0f);
  impl_->hin.assign(static_cast<size_t>(kBatch) * info.d_draft, 0.0f);
  impl_->nxt.assign(static_cast<size_t>(kBatch) * info.d_draft, 0.0f);
  impl_->qo.assign(static_cast<size_t>(kBatch) * max_qd, 0.0f);
  impl_->ko.assign(static_cast<size_t>(kBatch) * max_kvd, 0.0f);
  impl_->vo.assign(static_cast<size_t>(kBatch) * max_kvd, 0.0f);
  impl_->att.assign(static_cast<size_t>(kBatch) * max_qd, 0.0f);
  impl_->h1.assign(static_cast<size_t>(kBatch) * info.d_draft, 0.0f);
  h2_.assign(info.d_draft, 0.0f);
  impl_->mi.assign(static_cast<size_t>(kBatch) * info.d_draft, 0.0f);
  impl_->gu.assign(static_cast<size_t>(kBatch) * 2u * max_i_rpad, 0.0f);
  impl_->act_ffn.assign(static_cast<size_t>(kBatch) * max_i, 0.0f);
  impl_->dn.assign(static_cast<size_t>(kBatch) * info.d_draft, 0.0f);
  impl_->lra.assign(info.head_rank > 0u ? info.head_rank : 64u, 0.0f);
  lg_.assign(impl_->lm.rpad, 0.0f);
  impl_->stop_f.assign(info.d_draft + std::max(4u, info.stop_k) + 4u, 0.0f);
  auto mat_task_count = [](const Impl::Mat& m) noexcept -> uint32_t {
    if (m.rpad == 0u || m.cols == 0u) return 0u;
    const uint32_t nrb = m.rpad / 64u;
    const uint32_t chunk =
        std::max<uint32_t>(1u, static_cast<uint32_t>((192u * 1024u) / (32u * m.cols)));
    return (nrb + chunk - 1u) / chunk;
  };
  uint32_t max_gemm_tasks = std::max<uint32_t>(1024u, mat_task_count(impl_->fc));
  for (uint32_t l = 0u; l < info.n_layers; ++l) {
    const auto& ly = impl_->layers[l];
    max_gemm_tasks = std::max(max_gemm_tasks,
                              mat_task_count(ly.k) + mat_task_count(ly.v) + mat_task_count(ly.q));
    max_gemm_tasks = std::max(max_gemm_tasks, mat_task_count(ly.o));
    max_gemm_tasks = std::max(max_gemm_tasks, mat_task_count(ly.gate) + mat_task_count(ly.up));
    max_gemm_tasks = std::max(max_gemm_tasks, mat_task_count(ly.down));
  }
  max_gemm_tasks = std::max(max_gemm_tasks, mat_task_count(impl_->lm_a));
  max_gemm_tasks = std::max(max_gemm_tasks, mat_task_count(impl_->lm));
  impl_->tasks.reserve(max_gemm_tasks);
  impl_->scan.assign(max_gemm_tasks, Impl::ScanRes{});

  impl_->split_m.assign(static_cast<size_t>(max_nh) * kMaxSplitKChunks, -1e30f);
  impl_->split_l.assign(static_cast<size_t>(max_nh) * kMaxSplitKChunks, 0.0f);
  impl_->split_acc.assign(static_cast<size_t>(max_nh) * kMaxSplitKChunks * max_hd, 0.0f);

  for (auto& nd : impl_->tree_nodes) {
    nd.parent = -1;
    nd.depth = 0u;
    nd.h2.assign(info.d_draft, 0.0f);
    for (uint32_t l = 0u; l < info.n_layers; ++l) {
      nd.k[l].assign(impl_->layers[l].KVD, 0.0f);
      nd.v[l].assign(impl_->layers[l].KVD, 0.0f);
    }
  }
  impl_->tree_node_count = 0u;

  impl_->aux_cap_rows = 2048u;
  impl_->aux_buf.assign(static_cast<size_t>(impl_->aux_cap_rows) * 3u * info.hidden_size, 0.0f);
  impl_->aux_base = 0u;
  impl_->aux_head_row = 0u;
  impl_->aux_count_rows = 0u;
  impl_->g_ring_f16.assign(static_cast<size_t>(kv_cap_) * info.d_draft, 0u);
  impl_->carry_g.assign(info.d_draft, 0.0f);
  impl_->carry_pos = -1;

  // Pre-allocate DraftScreen if dense .n4 lm_head.
  impl_->screen_top_n = 0u;
  if (info.head_kind == 0u && !impl_->lm.q8) {
    if (impl_->screen.build(impl_->lm.w, impl_->lm.gs, impl_->lm.rpad, impl_->lm.cols)) {
      impl_->screen_top_n = cfg_.screen_top_n;
      impl_->screen_out.assign(static_cast<size_t>(impl_->lm.rpad) + 8u, 0.0f);
    }
  }

  // Pre-allocate async fc.q8 staging buffers and start persistent async dispatcher.
  impl_->async_hidden = info.hidden_size;
  impl_->async_d_draft = info.d_draft;
  impl_->async_in.assign(static_cast<size_t>(kMaxAsyncFcRows) * 3u * info.hidden_size, 0.0f);
  impl_->async_out.assign(static_cast<size_t>(kMaxAsyncFcRows) * info.d_draft, 0.0f);
  const uint32_t fc_nt = (3u * info.hidden_size) / 128u;
  impl_->async_ax.q.assign(static_cast<size_t>(kMaxAsyncFcRows) * 3u * info.hidden_size + 64u, 0);
  impl_->async_ax.A.assign(static_cast<size_t>(kMaxAsyncFcRows) * fc_nt, 0);
  impl_->async_ax.ss.assign(static_cast<size_t>(kMaxAsyncFcRows) * fc_nt, 0.0f);
  impl_->start_async_worker();

  impl_->host = host;
  hdr_ = info;
  real_pos_ = 0u;
  root_head_evals_ = 0ULL;
  async_fc_reuses_ = 0ULL;
  loaded_ = true;
  return Result<void>::Ok();
}

bool Eagle3CpuDrafter::set_isa_for_test(Eagle3Isa isa) noexcept {
  if (!loaded_) return false;
  if (isa == Eagle3Isa::kAuto) isa = detect_best_eagle3_isa();
  if (!eagle3_isa_available(isa)) return false;
  (void)wait_fc();
  active_isa_ = isa;
  return true;
}

void Eagle3CpuDrafter::set_screen_top_n(uint32_t top_n) noexcept {
  cfg_.screen_top_n = top_n;
  if (impl_ && impl_->screen.ready()) {
    impl_->screen_top_n = top_n;
  }
}

size_t Eagle3CpuDrafter::screen_bytes() const noexcept {
  return (impl_ && impl_->screen.ready()) ? impl_->screen.bytes() : 0u;
}

size_t Eagle3CpuDrafter::kv_memory_bytes() const noexcept {
  if (!loaded_ || !impl_) return 0u;
  size_t total = 0u;
  for (uint32_t l = 0u; l < hdr_.n_layers; ++l) {
    const auto& ly = impl_->layers[l];
    total += ly.k_i8.capacity() * sizeof(int8_t);
    total += ly.v_i8.capacity() * sizeof(int8_t);
    total += ly.k_sc16.capacity() * sizeof(uint16_t);
    total += ly.v_sc16.capacity() * sizeof(uint16_t);
    total += ly.k_fp32.capacity() * sizeof(float);
    total += ly.v_fp32.capacity() * sizeof(float);
  }
  return total;
}

uint32_t Eagle3CpuDrafter::kv_valid_real_slots() const noexcept {
  if (!loaded_ || !impl_ || hdr_.n_layers == 0u) return 0u;
  const uint32_t mr = real_pos_;
  const uint32_t sink = cfg_.kv_sink_tokens;
  const uint32_t recent = cfg_.kv_recent_tokens;
  const uint32_t n_sink = std::min(mr, sink);
  const uint32_t min_rec = impl_->layers[0].kv_min_recent_pos;
  const uint32_t recent_lo =
      (mr <= sink) ? mr : std::max({sink, min_rec, (mr > kv_cap_) ? (mr - recent) : sink});
  const uint32_t n_recent = (mr > recent_lo) ? (mr - recent_lo) : 0u;
  return n_sink + n_recent;
}

uint32_t Eagle3CpuDrafter::aux_positions() const noexcept {
  return (loaded_ && impl_) ? (impl_->aux_base + impl_->aux_count_rows) : 0u;
}

uint32_t Eagle3CpuDrafter::map_draft_to_target(uint32_t draft_idx) const noexcept {
  if (!loaded_ || draft_idx >= hdr_.vocab_size) return draft_idx;
  return (impl_->d2t_u32 != nullptr) ? impl_->d2t_u32[draft_idx] : draft_idx;
}

bool Eagle3CpuDrafter::in_draft_vocab(uint32_t target_id) const noexcept {
  if (!loaded_) return false;
  if (impl_->d2t_u32 == nullptr) return target_id < hdr_.vocab_size;
  auto it = std::lower_bound(
      impl_->d2t_sorted.begin(), impl_->d2t_sorted.end(), target_id,
      [](const std::pair<uint32_t, uint32_t>& a, uint32_t tid) { return a.first < tid; });
  return it != impl_->d2t_sorted.end() && it->first == target_id;
}

void Eagle3CpuDrafter::reset() noexcept {
  if (!loaded_ || !impl_) return;
  (void)wait_fc();
  real_pos_ = 0u;
  impl_->aux_base = 0u;
  impl_->aux_head_row = 0u;
  impl_->aux_count_rows = 0u;
  impl_->carry_pos = -1;
  impl_->depth = 0u;
  impl_->tree_node_count = 0u;
  impl_->async_valid = false;
  impl_->async_valid_count = 0u;
  for (uint32_t l = 0u; l < hdr_.n_layers; ++l) {
    impl_->layers[l].chain_len = 0u;
    impl_->layers[l].kv_min_recent_pos = cfg_.kv_sink_tokens;
  }
}

Result<void> Eagle3CpuDrafter::rewind(uint32_t reuse_pos) noexcept {
  if (!loaded_ || !impl_) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "drafter not loaded");
  }
  (void)wait_fc();
  impl_->async_valid = false;
  impl_->async_valid_count = 0u;

  if (reuse_pos == 0u) {
    reset();
    return Result<void>::Ok();
  }
  if (reuse_pos > aux_positions()) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "rewind beyond available aux positions");
  }
  const uint32_t min_rec = impl_->layers[0].kv_min_recent_pos;
  if (min_rec > cfg_.kv_sink_tokens && (reuse_pos - 1u) < min_rec) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "rewind position evicted from sliding KV window");
  }

  if (real_pos_ >= reuse_pos) {
    const uint32_t carry_idx = reuse_pos - 1u;
    const uint32_t slot = impl_->kv_phys_slot(carry_idx, cfg_.kv_sink_tokens, cfg_.kv_recent_tokens);
    const uint16_t* gsrc = impl_->g_ring_f16.data() + static_cast<size_t>(slot) * hdr_.d_draft;
    for (uint32_t i = 0u; i < hdr_.d_draft; ++i) {
      impl_->carry_g[i] = eagle3_f16_to_f32(gsrc[i]);
    }
    impl_->carry_pos = static_cast<int32_t>(carry_idx);
    real_pos_ = carry_idx;
    impl_->aux_base = reuse_pos;
    impl_->aux_head_row = 0u;
    impl_->aux_count_rows = 0u;
  } else {
    impl_->aux_count_rows = reuse_pos - impl_->aux_base;
  }
  impl_->depth = 0u;
  impl_->tree_node_count = 0u;
  for (uint32_t l = 0u; l < hdr_.n_layers; ++l) impl_->layers[l].chain_len = 0u;
  return Result<void>::Ok();
}

Result<void> Eagle3CpuDrafter::push_aux(const float* aux_rows_3h, uint32_t count) {
  if (!loaded_ || !impl_) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "drafter not loaded");
  }
  if (count == 0u) return Result<void>::Ok();
  if (!aux_rows_3h) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "null aux_rows_3h");
  }
  const size_t row_stride = static_cast<size_t>(3u) * hdr_.hidden_size;

  // Compact consumed prefix before considering growth so decode steps NEVER allocate!
  if (impl_->aux_head_row > 0u &&
      impl_->aux_head_row + impl_->aux_count_rows + count > impl_->aux_cap_rows) {
    if (impl_->aux_count_rows > 0u) {
      std::memmove(impl_->aux_buf.data(),
                   impl_->aux_buf.data() + static_cast<size_t>(impl_->aux_head_row) * row_stride,
                   static_cast<size_t>(impl_->aux_count_rows) * row_stride * sizeof(float));
    }
    impl_->aux_head_row = 0u;
  }
  if (impl_->aux_count_rows + count > impl_->aux_cap_rows) {
    const uint32_t new_cap = std::max(impl_->aux_cap_rows * 2u, impl_->aux_count_rows + count);
    impl_->aux_buf.resize(static_cast<size_t>(new_cap) * row_stride);
    impl_->aux_cap_rows = new_cap;
  }
  std::memcpy(
      impl_->aux_buf.data() +
          static_cast<size_t>(impl_->aux_head_row + impl_->aux_count_rows) * row_stride,
      aux_rows_3h, static_cast<size_t>(count) * row_stride * sizeof(float));
  impl_->aux_count_rows += count;
  return Result<void>::Ok();
}

Result<void> Eagle3CpuDrafter::submit_fc_async(const float* aux_rows_3h,
                                               uint32_t count,
                                               uint32_t base_pos) noexcept {
  if (!loaded_ || !impl_) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "drafter not loaded");
  }
  if (!aux_rows_3h || count == 0u || count > kMaxAsyncFcRows) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "invalid async fc.q8 count/pointer");
  }
  (void)wait_fc();
  const size_t nfloats = static_cast<size_t>(count) * 3u * hdr_.hidden_size;
  std::memcpy(impl_->async_in.data(), aux_rows_3h, nfloats * sizeof(float));
  {
    std::lock_guard<std::mutex> lk(impl_->async_mu);
    impl_->async_base_pos = base_pos;
    impl_->async_req_count = count;
    impl_->async_valid = false;
    impl_->async_valid_count = 0u;
    impl_->async_isa = active_isa_;
    impl_->async_in_flight = true;
    ++impl_->async_req_epoch;
  }
  impl_->async_cv.notify_one();
  return Result<void>::Ok();
}

Result<void> Eagle3CpuDrafter::wait_fc() noexcept {
  if (!impl_) return Result<void>::Ok();
  std::unique_lock<std::mutex> lk(impl_->async_mu);
  impl_->async_done_cv.wait(lk, [&] { return !impl_->async_in_flight; });
  return Result<void>::Ok();
}

bool Eagle3CpuDrafter::has_pending_async_fc() const noexcept {
  if (!impl_) return false;
  std::lock_guard<std::mutex> lk(impl_->async_mu);
  return impl_->async_in_flight;
}

Result<void> Eagle3CpuDrafter::catch_up(const uint32_t* ctx_tokens,
                                        uint32_t ctx_len,
                                        uint32_t upto_pos) noexcept {
  if (!loaded_ || !impl_) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "drafter not loaded");
  }
  if (!ctx_tokens || ctx_len == 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "invalid ctx_tokens");
  }
  (void)wait_fc();
  while (real_pos_ < upto_pos) {
    uint32_t E = (static_cast<int32_t>(real_pos_) == impl_->carry_pos)
                     ? 1u
                     : std::min(kBatch, upto_pos - real_pos_);
    // Split batch at async_fc boundary so partial async precomputations are always reused!
    if (impl_->async_valid && E > 1u) {
      const uint32_t async_end = impl_->async_base_pos + impl_->async_valid_count;
      if (real_pos_ < impl_->async_base_pos && real_pos_ + E > impl_->async_base_pos) {
        E = impl_->async_base_pos - real_pos_;
      } else if (real_pos_ >= impl_->async_base_pos && real_pos_ < async_end &&
                 real_pos_ + E > async_end) {
        E = async_end - real_pos_;
      }
    }
    auto r = impl_->run_pairs(*this, ctx_tokens, ctx_len, real_pos_, E, /*with_q=*/false, real_pos_,
                              async_fc_reuses_, h2_);
    if (!r.ok()) return r;
  }
  impl_->drop_consumed_aux(real_pos_);
  return Result<void>::Ok();
}

Result<uint32_t> Eagle3CpuDrafter::draft_first(const uint32_t* ctx_tokens,
                                               uint32_t ctx_len,
                                               float* out_prob) noexcept {
  if (!loaded_ || !impl_) {
    return Result<uint32_t>::Err(ErrorCode::INVALID_ARGUMENT, "drafter not loaded");
  }
  if (!ctx_tokens || ctx_len < 2u) {
    return Result<uint32_t>::Err(ErrorCode::INVALID_ARGUMENT, "ctx_len must be >= 2");
  }
  const uint32_t m = ctx_len - 1u;
  if (aux_positions() != m) {
    return Result<uint32_t>::Err(ErrorCode::INVALID_ARGUMENT, "aux positions out of sync with ctx");
  }
  if (real_pos_ > m - 1u) {
    return Result<uint32_t>::Err(ErrorCode::INVALID_ARGUMENT, "drafter real_pos ahead of target");
  }
  auto rc = catch_up(ctx_tokens, ctx_len, m - 1u);
  if (!rc.ok()) return Result<uint32_t>::Err(rc.error(), rc.message());

  auto rp = impl_->run_pairs(*this, ctx_tokens, ctx_len, m - 1u, 1u, /*with_q=*/true, real_pos_,
                             async_fc_reuses_, h2_);
  if (!rp.ok()) return Result<uint32_t>::Err(rp.error(), rp.message());
  impl_->drop_consumed_aux(real_pos_);

  for (uint32_t l = 0u; l < hdr_.n_layers; ++l) impl_->layers[l].chain_len = 0u;
  impl_->depth = 0u;
  const uint32_t best_draft = impl_->eval_head_and_softmax(*this, h2_, lg_, out_prob);
  return Result<uint32_t>::Ok(map_draft_to_target(best_draft));
}

Result<uint32_t> Eagle3CpuDrafter::draft_next(uint32_t prev_token, float* out_prob) noexcept {
  if (!loaded_ || !impl_) {
    return Result<uint32_t>::Err(ErrorCode::INVALID_ARGUMENT, "drafter not loaded");
  }
  if (impl_->depth + 1u >= kDraftTreeMaxNodes) {
    return Result<uint32_t>::Err(ErrorCode::INVALID_ARGUMENT, "draft chain depth exceeds limit");
  }
  (void)wait_fc();
  const uint32_t pos = real_pos_ + impl_->depth;
  const uint32_t H = hdr_.hidden_size;
  const uint32_t d = hdr_.d_draft;

  impl_->lookup_embed(prev_token, H, impl_->emb.data());
  rmsnorm_plain(impl_->emb.data(), impl_->layers[0].ln_in, H, hdr_.eps, impl_->x.data());
  rmsnorm_plain(h2_.data(), impl_->ln_hid, d, hdr_.eps, impl_->x.data() + H);
  std::memcpy(impl_->hin.data(), h2_.data(), static_cast<size_t>(d) * sizeof(float));

  for (uint32_t l = 0u; l < hdr_.n_layers; ++l) {
    auto& ly = impl_->layers[l];
    if (l > 0u) {
      rmsnorm_plain(impl_->hin.data(), ly.ln_in, d, hdr_.eps, impl_->x.data());
    }
    impl_->quant_into(impl_->x.data(), ly.cin, 1u, impl_->ax);
    const Impl::Job js[3] = {
        {&ly.q, &impl_->ax, impl_->qo.data()},
        {&ly.k, &impl_->ax, impl_->ko.data()},
        {&ly.v, &impl_->ax, impl_->vo.data()},
    };
    impl_->gemm(active_isa_, js, 3u, 1u);
    impl_->apply_rope(ly, impl_->qo.data(), ly.NH, pos);
    impl_->apply_rope(ly, impl_->ko.data(), ly.NKV, pos);

    const uint32_t c_idx = ly.chain_len++;
    std::memcpy(ly.ck.data() + static_cast<size_t>(c_idx) * ly.KVD, impl_->ko.data(),
                static_cast<size_t>(ly.KVD) * sizeof(float));
    std::memcpy(ly.cv.data() + static_cast<size_t>(c_idx) * ly.KVD, impl_->vo.data(),
                static_cast<size_t>(ly.KVD) * sizeof(float));

    impl_->attend(ly, impl_->qo.data(), impl_->att.data(), real_pos_, ly.chain_len, cfg_, kv_cap_,
                  active_isa_);
    impl_->body(active_isa_, ly, impl_->att.data(), impl_->hin.data(), 1u, d, hdr_.eps, h2_.data());
    std::memcpy(impl_->hin.data(), h2_.data(), static_cast<size_t>(d) * sizeof(float));
  }

  ++impl_->depth;
  const uint32_t best_draft = impl_->eval_head_and_softmax(*this, h2_, lg_, out_prob);
  return Result<uint32_t>::Ok(map_draft_to_target(best_draft));
}

Result<void> Eagle3CpuDrafter::tree_begin(const uint32_t* ctx_tokens,
                                          uint32_t ctx_len,
                                          bool run_head,
                                          uint32_t top_k,
                                          uint32_t* out_ids,
                                          float* out_probs,
                                          uint32_t* out_count,
                                          float* out_stop_p) noexcept {
  if (!loaded_ || !impl_) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "drafter not loaded");
  }
  if (!ctx_tokens || ctx_len < 2u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "ctx_len must be >= 2");
  }
  const uint32_t m = ctx_len - 1u;
  if (aux_positions() != m) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "aux positions out of sync with ctx");
  }
  if (real_pos_ > m - 1u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "drafter real_pos ahead of target");
  }

  auto rc = catch_up(ctx_tokens, ctx_len, m - 1u);
  if (!rc.ok()) return rc;
  auto rp = impl_->run_pairs(*this, ctx_tokens, ctx_len, m - 1u, 1u, /*with_q=*/true, real_pos_,
                             async_fc_reuses_, h2_);
  if (!rp.ok()) return rp;
  impl_->drop_consumed_aux(real_pos_);
  for (uint32_t l = 0u; l < hdr_.n_layers; ++l) impl_->layers[l].chain_len = 0u;
  impl_->depth = 0u;

  impl_->tree_node_count = 1u;
  auto& root = impl_->tree_nodes[0];
  root.parent = -1;
  root.depth = 0u;
  std::memcpy(root.h2.data(), h2_.data(), static_cast<size_t>(hdr_.d_draft) * sizeof(float));

  if (out_count) *out_count = 0u;
  if (out_stop_p) *out_stop_p = 1.0f;

  if (run_head) {
    ++root_head_evals_;
    float p0 = 0.0f;
    (void)impl_->eval_head_and_softmax(*this, h2_, lg_, &p0);
    const uint32_t cnt = impl_->extract_top_k(*this, lg_, top_k, out_ids, out_probs);
    if (out_count) *out_count = cnt;
    if (out_stop_p) *out_stop_p = impl_->eval_stop_prob(0u, hdr_.d_draft);
  }
  return Result<void>::Ok();
}

Result<uint32_t> Eagle3CpuDrafter::tree_expand(uint32_t parent_idx,
                                               uint32_t token_id,
                                               uint32_t top_k,
                                               uint32_t* out_ids,
                                               float* out_probs,
                                               uint32_t* out_count,
                                               float* out_stop_p) noexcept {
  if (!loaded_ || !impl_) {
    return Result<uint32_t>::Err(ErrorCode::INVALID_ARGUMENT, "drafter not loaded");
  }
  if (parent_idx >= impl_->tree_node_count || impl_->tree_node_count >= kDraftTreeMaxNodes) {
    return Result<uint32_t>::Err(ErrorCode::INVALID_ARGUMENT, "invalid parent_idx or tree full");
  }
  (void)wait_fc();

  const auto& par = impl_->tree_nodes[parent_idx];
  const uint32_t par_depth = par.depth;
  const uint32_t pos = real_pos_ + par_depth;
  const uint32_t H = hdr_.hidden_size;
  const uint32_t d = hdr_.d_draft;

  // Walk exact ancestor chain (strict causal masking: siblings are NEVER included!).
  uint32_t anc[kDraftTreeMaxNodes]{};
  uint32_t nanc = 0u;
  for (int32_t a = static_cast<int32_t>(parent_idx); a > 0 && nanc < kDraftTreeMaxNodes - 1u;
       a = impl_->tree_nodes[static_cast<uint32_t>(a)].parent) {
    anc[nanc++] = static_cast<uint32_t>(a);
  }

  impl_->lookup_embed(token_id, H, impl_->emb.data());
  rmsnorm_plain(impl_->emb.data(), impl_->layers[0].ln_in, H, hdr_.eps, impl_->x.data());
  rmsnorm_plain(par.h2.data(), impl_->ln_hid, d, hdr_.eps, impl_->x.data() + H);
  std::memcpy(impl_->hin.data(), par.h2.data(), static_cast<size_t>(d) * sizeof(float));

  const uint32_t new_idx = impl_->tree_node_count++;
  auto& nd = impl_->tree_nodes[new_idx];
  nd.parent = static_cast<int32_t>(parent_idx);
  nd.depth = par_depth + 1u;

  for (uint32_t l = 0u; l < hdr_.n_layers; ++l) {
    auto& ly = impl_->layers[l];
    if (l > 0u) {
      rmsnorm_plain(impl_->hin.data(), ly.ln_in, d, hdr_.eps, impl_->x.data());
    }
    impl_->quant_into(impl_->x.data(), ly.cin, 1u, impl_->ax);
    const Impl::Job js[3] = {
        {&ly.q, &impl_->ax, impl_->qo.data()},
        {&ly.k, &impl_->ax, impl_->ko.data()},
        {&ly.v, &impl_->ax, impl_->vo.data()},
    };
    impl_->gemm(active_isa_, js, 3u, 1u);
    impl_->apply_rope(ly, impl_->qo.data(), ly.NH, pos);
    impl_->apply_rope(ly, impl_->ko.data(), ly.NKV, pos);

    std::memcpy(nd.k[l].data(), impl_->ko.data(), static_cast<size_t>(ly.KVD) * sizeof(float));
    std::memcpy(nd.v[l].data(), impl_->vo.data(), static_cast<size_t>(ly.KVD) * sizeof(float));

    // Populate causal ancestor chain KV in chronological order (oldest ancestor -> self).
    uint32_t clen = 0u;
    for (uint32_t i = nanc; i > 0u; --i) {
      const auto& an = impl_->tree_nodes[anc[i - 1u]];
      std::memcpy(ly.ck.data() + static_cast<size_t>(clen) * ly.KVD, an.k[l].data(),
                  static_cast<size_t>(ly.KVD) * sizeof(float));
      std::memcpy(ly.cv.data() + static_cast<size_t>(clen) * ly.KVD, an.v[l].data(),
                  static_cast<size_t>(ly.KVD) * sizeof(float));
      ++clen;
    }
    std::memcpy(ly.ck.data() + static_cast<size_t>(clen) * ly.KVD, nd.k[l].data(),
                static_cast<size_t>(ly.KVD) * sizeof(float));
    std::memcpy(ly.cv.data() + static_cast<size_t>(clen) * ly.KVD, nd.v[l].data(),
                static_cast<size_t>(ly.KVD) * sizeof(float));
    ++clen;
    ly.chain_len = clen;

    impl_->attend(ly, impl_->qo.data(), impl_->att.data(), real_pos_, clen, cfg_, kv_cap_,
                  active_isa_);
    impl_->body(active_isa_, ly, impl_->att.data(), impl_->hin.data(), 1u, d, hdr_.eps, h2_.data());
    std::memcpy(impl_->hin.data(), h2_.data(), static_cast<size_t>(d) * sizeof(float));
  }

  std::memcpy(nd.h2.data(), h2_.data(), static_cast<size_t>(d) * sizeof(float));

  float p0 = 0.0f;
  (void)impl_->eval_head_and_softmax(*this, h2_, lg_, &p0);
  const uint32_t cnt = impl_->extract_top_k(*this, lg_, top_k, out_ids, out_probs);
  if (out_count) *out_count = cnt;
  if (out_stop_p) *out_stop_p = impl_->eval_stop_prob(par_depth + 1u, hdr_.d_draft);
  return Result<uint32_t>::Ok(new_idx);
}

Result<void> Eagle3CpuDrafter::propose_tree(const uint32_t* ctx_tokens,
                                            uint32_t ctx_len,
                                            const MtpRootCandidates* mtp_root,
                                            uint32_t max_draft_tokens,
                                            DraftTreeProposal& out) noexcept {
  if (!loaded_ || !impl_) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "drafter not loaded");
  }
  if (!ctx_tokens || ctx_len < 2u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "ctx_len must be >= 2");
  }

  out.reset_with_root(ctx_tokens[ctx_len - 1u]);
  const Q4TreeConfig& tc = cfg_.tree;
  const uint32_t k_lim =
      std::min({tc.kmax, max_draft_tokens, kDraftTreeMaxNodes - 1u});
  if (k_lim == 0u) return Result<void>::Ok();

  const bool has_mtp = (mtp_root != nullptr && mtp_root->valid && mtp_root->count > 0u);
  const bool fast_root = has_mtp && (mtp_root->probs[0] >= tc.fast_root_thresh);
  const uint32_t root_topk = tc.sampled_mode ? 8u : 3u;
  const uint32_t child_topk = tc.sampled_mode ? 8u : 2u;

  uint32_t e_ids[8]{};
  float e_p[8]{};
  uint32_t e_cnt = 0u;
  float e_sp = 1.0f;
  auto rb = tree_begin(ctx_tokens, ctx_len, /*run_head=*/!fast_root, root_topk, e_ids, e_p, &e_cnt,
                       &e_sp);
  if (!rb.ok()) return rb;

  struct QNode {
    float reach = 0.0f;
    uint32_t tidx = 0u;
    uint32_t e3_idx = 0u;
    uint32_t tok = 0u;
    uint32_t depth = 0u;
  };
  std::array<QNode, kDraftTreeMaxNodes> pq{};
  uint32_t pq_len = 0u;

  // Deterministic mode MUST leave `node_has_neural_draft[u] = false` so
  // `verify_tree_stochastic_multicandidate` treats deterministic top-k nodes as exact point-mass
  // deltas (`TV == 0.0`). Only `sampled_mode == true` sets `node_has_neural_draft[u] = true` after
  // drawing children without replacement from the exact normalized `node_draft_probs[u]` via Philox!
  auto populate_det_dist = [&](uint32_t node_idx, const uint32_t* ids, const float* probs,
                               uint32_t cnt) noexcept {
    auto& tk = out.node_draft_probs[node_idx];
    tk.header.count = 0u;
    tk.header.total_valid = 0u;
    const uint32_t n = std::min<uint32_t>(cnt, xe::gemv::kTokenSelectMaxTopK);
    uint32_t w = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
      if (std::isfinite(probs[i]) && probs[i] > 0.0f) {
        tk.candidates[w].id = ids[i];
        tk.candidates[w].logit = probs[i];
        ++w;
      }
    }
    tk.header.count = w;
    tk.header.total_valid = w;
    out.node_has_neural_draft[node_idx] = false;
  };

  if (fast_root) {
    out.fast_root_used = true;
    const uint32_t mtp_n = std::min<uint32_t>(mtp_root->count, 3u);
    if (!tc.sampled_mode) {
      populate_det_dist(0u, mtp_root->ids.data(), mtp_root->probs.data(), mtp_n);
      const int tidx = out.add_node(0u, mtp_root->ids[0], mtp_root->probs[0], mtp_root->probs[0],
                                    DraftNodeSource::kMtpPrimary, false);
      if (tidx > 0 && pq_len < kDraftTreeMaxNodes) {
        pq[pq_len++] = {mtp_root->probs[0], static_cast<uint32_t>(tidx), 0u, mtp_root->ids[0], 1u};
      }
    } else {
      uint32_t d_toks[2]{};
      float d_ps[2]{};
      const uint32_t want = std::min<uint32_t>(1u, k_lim);
      const uint32_t nd = sample_top2_sparse_wor(
          mtp_root->ids.data(), mtp_root->probs.data(), mtp_n, want, tc.sample_seed, tc.sample_pos0,
          0x51u, out.node_draft_probs[0], d_toks, d_ps);
      uint32_t added_root = 0u;
      for (uint32_t i = 0u; i < nd; ++i) {
        const DraftNodeSource src =
            (i == 0u) ? DraftNodeSource::kMtpPrimary : DraftNodeSource::kEagleSecondary;
        const int tidx = out.add_node(0u, d_toks[i], d_ps[i], d_ps[i], src, false);
        if (tidx > 0 && pq_len < kDraftTreeMaxNodes) {
          pq[pq_len++] = {d_ps[i], static_cast<uint32_t>(tidx), 0u, d_toks[i], 1u};
          ++added_root;
        }
      }
      out.node_has_neural_draft[0] = (added_root > 0u);
    }
  } else {
    struct RCand {
      uint32_t tok = 0u;
      float p = 0.0f;
      bool from_mtp = false;
    };
    RCand rcands[16]{};  // Sized >= 16 (_S_threshold) so GCC 13 -O3 -Werror never emits -Warray-bounds in std::sort
    uint32_t rcnt = 0u;

    if (has_mtp) {
      const uint32_t mn = std::min<uint32_t>(mtp_root->count, 3u);
      for (uint32_t i = 0u; i < mn; ++i) {
        rcands[rcnt++] = {mtp_root->ids[i], tc.w_mtp * mtp_root->probs[i], true};
      }
    }

    for (uint32_t i = 0u; i < e_cnt; ++i) {
      bool merged = false;
      for (uint32_t k = 0u; k < rcnt; ++k) {
        if (rcands[k].tok == e_ids[i]) {
          const float pm = rcands[k].p / std::max(0.01f, tc.w_mtp);
          const float pe = e_p[i];
          if (tc.agree_mode) {
            rcands[k].p = std::min(0.98f, std::max(pm, pe) + tc.agree_boost * std::min(pm, pe));
          } else {
            rcands[k].p = 1.0f - (1.0f - pm) * (1.0f - pe);
          }
          merged = true;
          break;
        }
      }
      if (!merged && rcnt < 12u) {
        const float weight = has_mtp ? tc.w_e3 : 1.0f;
        rcands[rcnt++] = {e_ids[i], weight * e_p[i], false};
      }
    }

    std::sort(rcands, rcands + rcnt, [](const RCand& a, const RCand& b) {
      if (a.p != b.p) return a.p > b.p;
      return a.tok < b.tok;
    });

    uint32_t dist_ids[12]{};
    float dist_ps[12]{};
    for (uint32_t i = 0u; i < rcnt; ++i) {
      dist_ids[i] = rcands[i].tok;
      dist_ps[i] = rcands[i].p;
    }

    if (!tc.sampled_mode) {
      populate_det_dist(0u, dist_ids, dist_ps, rcnt);
      const uint32_t root_cap = std::min({tc.rbr, k_lim, 4u});
      uint32_t added_root = 0u;
      for (uint32_t i = 0u; i < rcnt && added_root < root_cap; ++i) {
        if (rcands[i].p < tc.root_thresh) break;
        const DraftNodeSource src =
            (added_root == 0u) ? (rcands[i].from_mtp ? DraftNodeSource::kMtpPrimary
                                                     : DraftNodeSource::kEaglePrimary)
                               : DraftNodeSource::kEagleSecondary;
        const int tidx = out.add_node(0u, rcands[i].tok, rcands[i].p, rcands[i].p, src, false);
        if (tidx > 0 && pq_len < kDraftTreeMaxNodes) {
          pq[pq_len++] = {rcands[i].p, static_cast<uint32_t>(tidx), 0u, rcands[i].tok, 1u};
          ++added_root;
        }
      }
    } else {
      uint32_t d_toks[2]{};
      float d_ps[2]{};
      const uint32_t want = std::min({tc.rbr, k_lim, 2u});
      const uint32_t nd = sample_top2_sparse_wor(dist_ids, dist_ps, rcnt, want, tc.sample_seed,
                                                 tc.sample_pos0, 0x51u, out.node_draft_probs[0],
                                                 d_toks, d_ps);
      uint32_t added_root = 0u;
      for (uint32_t i = 0u; i < nd; ++i) {
        const DraftNodeSource src =
            (i == 0u) ? (has_mtp ? DraftNodeSource::kMtpPrimary : DraftNodeSource::kEaglePrimary)
                      : DraftNodeSource::kEagleSecondary;
        const int tidx = out.add_node(0u, d_toks[i], d_ps[i], d_ps[i], src, false);
        if (tidx > 0 && pq_len < kDraftTreeMaxNodes) {
          pq[pq_len++] = {d_ps[i], static_cast<uint32_t>(tidx), 0u, d_toks[i], 1u};
          ++added_root;
        }
      }
      out.node_has_neural_draft[0] = (added_root > 0u);
    }
  }

  // Best-first priority-queue expansion up to `k_lim` draft nodes (M = 1 + k_lim).
  while ((out.active_b - 1u) < k_lim && pq_len > 0u) {
    uint32_t best_i = 0u;
    for (uint32_t i = 1u; i < pq_len; ++i) {
      if (pq[i].reach > pq[best_i].reach ||
          (pq[i].reach == pq[best_i].reach && pq[i].tidx < pq[best_i].tidx)) {
        best_i = i;
      }
    }
    const QNode u = pq[best_i];
    pq[best_i] = pq[--pq_len];
    if (u.depth >= tc.max_depth) continue;

    uint32_t c_ids[8]{};
    float c_p[8]{};
    uint32_t c_cnt = 0u;
    float c_sp = 1.0f;
    auto re = tree_expand(u.e3_idx, u.tok, child_topk, c_ids, c_p, &c_cnt, &c_sp);
    if (!re.ok()) break;
    const uint32_t e3_nd = re.value();

    if (!tc.sampled_mode) {
      populate_det_dist(u.tidx, c_ids, c_p, c_cnt);

      if (c_cnt >= 1u) {
        const float p0_eff = (tc.use_stop_head && stop_ok_) ? c_sp : c_p[0];
        const float rp0 = u.reach * p0_eff;
        if (rp0 >= tc.child_thresh && (out.active_b - 1u) < k_lim) {
          const int tidx = out.add_node(u.tidx, c_ids[0], p0_eff, rp0,
                                        DraftNodeSource::kEaglePrimary, false);
          if (tidx > 0 && pq_len < kDraftTreeMaxNodes) {
            pq[pq_len++] = {rp0, static_cast<uint32_t>(tidx), e3_nd, c_ids[0], u.depth + 1u};
          }
        }
      }
      if (c_cnt >= 2u && c_ids[1] != c_ids[0]) {
        const float p1_eff =
            (tc.use_stop_head && stop_ok_) ? (c_p[1] * (c_sp / std::max(0.05f, c_p[0]))) : c_p[1];
        const float rp1 = u.reach * p1_eff;
        if (c_p[1] >= tc.sib_min_prob && rp1 >= tc.child_thresh * tc.sib_ratio &&
            (out.active_b - 1u) < k_lim) {
          const int tidx = out.add_node(u.tidx, c_ids[1], p1_eff, rp1,
                                        DraftNodeSource::kEagleSecondary, false);
          if (tidx > 0 && pq_len < kDraftTreeMaxNodes) {
            pq[pq_len++] = {rp1, static_cast<uint32_t>(tidx), e3_nd, c_ids[1], u.depth + 1u};
          }
        }
      }
    } else {
      const uint32_t rem = k_lim - (out.active_b - 1u);
      const float p0_eff = (tc.use_stop_head && stop_ok_) ? c_sp : ((c_cnt >= 1u) ? c_p[0] : 0.0f);
      const float p1_eff =
          (tc.use_stop_head && stop_ok_)
              ? ((c_cnt >= 2u) ? (c_p[1] * (c_sp / std::max(0.05f, c_p[0]))) : 0.0f)
              : ((c_cnt >= 2u) ? c_p[1] : 0.0f);
      uint32_t want = 0u;
      if (rem >= 1u && c_cnt >= 1u && u.reach * p0_eff >= tc.child_thresh) want = 1u;
      if (want == 1u && rem >= 2u && c_cnt >= 2u && c_p[1] >= tc.sib_min_prob &&
          u.reach * p1_eff >= tc.child_thresh * tc.sib_ratio) {
        want = 2u;
      }
      if (want > 0u) {
        uint32_t d_toks[2]{};
        float d_ps[2]{};
        const uint32_t subseq = 0x51u + u.tidx * 4u;
        const uint32_t nd = sample_top2_sparse_wor(c_ids, c_p, c_cnt, want, tc.sample_seed,
                                                   tc.sample_pos0 + u.depth, subseq,
                                                   out.node_draft_probs[u.tidx], d_toks, d_ps);
        uint32_t added = 0u;
        for (uint32_t i = 0u; i < nd && (out.active_b - 1u) < k_lim; ++i) {
          const DraftNodeSource src =
              (i == 0u) ? DraftNodeSource::kEaglePrimary : DraftNodeSource::kEagleSecondary;
          const float rp = u.reach * d_ps[i];
          const int tidx = out.add_node(u.tidx, d_toks[i], d_ps[i], rp, src, false);
          if (tidx > 0 && pq_len < kDraftTreeMaxNodes) {
            pq[pq_len++] = {rp, static_cast<uint32_t>(tidx), e3_nd, d_toks[i], u.depth + 1u};
            ++added;
          }
        }
        out.node_has_neural_draft[u.tidx] = (added > 0u);
      } else {
        out.node_has_neural_draft[u.tidx] = false;
      }
    }
  }

  out.finalize_topology();
  return Result<void>::Ok();
}

Result<uint32_t> Eagle3CpuDrafter::test_matvec(const std::string& tensor_base_name,
                                               const float* x,
                                               float* y_out) noexcept {
  if (!loaded_ || !impl_ || !x || !y_out) {
    return Result<uint32_t>::Err(ErrorCode::INVALID_ARGUMENT, "invalid test_matvec call");
  }
  auto it = impl_->mats_by_name.find(tensor_base_name);
  if (it == impl_->mats_by_name.end() || it->second == nullptr) {
    return Result<uint32_t>::Err(ErrorCode::INVALID_ARGUMENT,
                                 "unknown tensor: " + tensor_base_name);
  }
  (void)wait_fc();
  const Impl::Mat& M = *it->second;
  impl_->quant_into(x, M.cols, 1u, impl_->ax);
  std::vector<float> tmp(M.rpad, 0.0f);
  const Impl::Job j{&M, &impl_->ax, tmp.data()};
  impl_->gemm(active_isa_, &j, 1u, 1u);
  std::memcpy(y_out, tmp.data(), static_cast<size_t>(M.rows) * sizeof(float));
  return Result<uint32_t>::Ok(M.rows);
}

Result<void> Eagle3CpuDrafter::test_screen_head(const float* x_d,
                                                uint32_t top_n,
                                                uint32_t* out_best_idx,
                                                float* out_best_logit) noexcept {
  if (!loaded_ || !impl_ || !x_d || !impl_->screen.ready()) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "DraftScreen unavailable");
  }
  (void)wait_fc();
  impl_->quant_into(x_d, hdr_.d_draft, 1u, impl_->ax);
  impl_->screen.screen(*impl_->pool, active_isa_, x_d);
  const uint32_t n = impl_->screen.select(top_n, hdr_.vocab_size);
  if (n == 0u) {
    return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "DraftScreen selected 0 rows");
  }
  const int32_t* cands = impl_->screen.candidates();
  impl_->screen.rerank(*impl_->pool, active_isa_, cands, n, impl_->ax.q.data(), impl_->ax.A.data(),
                       impl_->ax.ss.data(), impl_->screen_out.data());
  uint32_t bi = 0u;
  for (uint32_t i = 1u; i < n; ++i) {
    if (impl_->screen_out[i] > impl_->screen_out[bi]) bi = i;
  }
  if (out_best_idx) *out_best_idx = static_cast<uint32_t>(cands[bi]);
  if (out_best_logit) *out_best_logit = impl_->screen_out[bi];
  return Result<void>::Ok();
}

}  // namespace arcjet::models::qwen4
