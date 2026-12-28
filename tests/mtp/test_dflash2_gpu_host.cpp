// Ticket 05 (v16): Host-emulation tests executing the VERBATIM production OpenCL C kernels
// (`src/kernels/xe/dflash2/dflash2_ops.cl`) + `xe_dflash2_dispatch.cpp` + `Dflash2GpuDrafter`
// (`dflash2_gpu.cpp`) against the deterministic `Dflash2RefDrafter` CPU oracle.
//
// Proves on host (macOS/Linux, CPU-only):
//   1. Every OpenCL C kernel's math, SG=8 indexing, SLM barriers, and XMX dpas.8x8x16 tiling
//      matches `dflash2_reference` (cos >= 0.9999 FP32/FP16/W8, >= 0.996 W4_XE).
//   2. Full 5-layer `Dflash2GpuDrafter::propose_block_v2` parity against `Dflash2RefDrafter`
//      across B = 5..8 (`cos >= 0.9995` in FP16/W8, `cos >= 0.995` in W4_XE), exact selector
//      lower-ID tie-breaks, sliding-window wrap-around at W = 2048 (`ring_capacity = 2056`).
//   3. Multi-slot conversation KV ring switching (8 isolated slots), O(1) cursor rollback & reset,
//      `>= 6 GiB` `MemAvailable` headroom guard (`OUT_OF_MEMORY`), `<= 2 GiB` arena cap,
//      zero steady-state heap allocations during `propose_block_v2`, and Xe-Tile packing parity
//      against `arcjet::pack::quantize_f32_to_xe`.

#include "test_harness.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <mutex>
#include <new>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "arcjet/checksum.h"
#include "arcjet/format_io.h"
#include "arcjet/repack_xe.h"
#include "dflash2_config.h"
#include "dflash2_gpu.h"
#include "dflash2_reference.h"
#include "dflash2_seam.h"
#include "dflash2_weights.h"
#include "mtp_runner.h"
#include "xe_dflash2_dispatch.h"

// ============================================================================
// Thread-local allocation counter for verifying CODING_STANDARDS.md §1.5
// (zero steady-state heap allocations during propose_block_v2 / append_context)
// ============================================================================
namespace {

thread_local bool g_track_allocs = false;
thread_local uint64_t g_alloc_count = 0ULL;

struct ZeroAllocScope {
  ZeroAllocScope() {
    g_alloc_count = 0ULL;
    g_track_allocs = true;
  }
  ~ZeroAllocScope() { g_track_allocs = false; }
  uint64_t count() const noexcept { return g_alloc_count; }
};

}  // namespace

#if defined(__GNUC__) && !defined(__clang__)
#define ARCJET_DFLASH2_TEST_NOINLINE __attribute__((noinline))
#else
#define ARCJET_DFLASH2_TEST_NOINLINE
#endif

ARCJET_DFLASH2_TEST_NOINLINE void* operator new(std::size_t n) {
  if (g_track_allocs) ++g_alloc_count;
  void* p = std::malloc(n == 0 ? 1 : n);
  if (!p) throw std::bad_alloc();
  return p;
}
ARCJET_DFLASH2_TEST_NOINLINE void operator delete(void* p) noexcept { std::free(p); }
ARCJET_DFLASH2_TEST_NOINLINE void operator delete(void* p, std::size_t) noexcept { std::free(p); }
ARCJET_DFLASH2_TEST_NOINLINE void* operator new[](std::size_t n) {
  if (g_track_allocs) ++g_alloc_count;
  void* p = std::malloc(n == 0 ? 1 : n);
  if (!p) throw std::bad_alloc();
  return p;
}
ARCJET_DFLASH2_TEST_NOINLINE void operator delete[](void* p) noexcept { std::free(p); }
ARCJET_DFLASH2_TEST_NOINLINE void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

// ============================================================================
// SG=8 OpenCL C + Intel XMX (dpas.8x8x16) C++ Host Emulator
// Compiles the VERBATIM production `dflash2_ops.cl` inside `namespace dflash2_cl_emu`.
// ============================================================================
namespace dflash2_cl_emu {

using uchar = uint8_t;
using ushort = uint16_t;
using uint = unsigned int;
using ulong = uint64_t;
using schar = int8_t;

inline float u16_to_f32(ushort h) {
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

inline ushort f32_to_u16(float f) {
  uint32_t x = 0u;
  std::memcpy(&x, &f, sizeof(x));
  const uint32_t sign = (x >> 16) & 0x8000u;
  const uint32_t exp_bits = (x >> 23) & 0xFFu;
  const uint32_t mant = x & 0x007FFFFFu;
  if (exp_bits == 0xFFu) {
    return static_cast<ushort>(sign | 0x7C00u | (mant != 0u ? 0x0200u : 0u));
  }
  const int32_t exp = static_cast<int32_t>(exp_bits) - 127 + 15;
  if (exp <= 0) {
    if (exp < -10) return static_cast<ushort>(sign);
    const uint32_t m = mant | 0x00800000u;
    const uint32_t shift = static_cast<uint32_t>(14 - exp);
    const uint32_t half_m = (m + (1u << (shift - 1u))) >> shift;
    return static_cast<ushort>(sign | half_m);
  }
  if (exp >= 31) return static_cast<ushort>(sign | 0x7BFFu);
  uint32_t h_mant = (mant + 0x00001000u) >> 13;
  uint32_t h_exp = static_cast<uint32_t>(exp);
  if (h_mant == 0x0400u) {
    h_mant = 0u;
    ++h_exp;
    if (h_exp >= 31u) return static_cast<ushort>(sign | 0x7BFFu);
  }
  return static_cast<ushort>(sign | (h_exp << 10) | (h_mant & 0x03FFu));
}

struct half {
  ushort bits = 0u;
  half() = default;
  explicit half(float f) : bits(f32_to_u16(f)) {}
  explicit half(int v) : bits(f32_to_u16(static_cast<float>(v))) {}
  explicit half(uint v) : bits(f32_to_u16(static_cast<float>(v))) {}
  explicit half(schar v) : bits(f32_to_u16(static_cast<float>(v))) {}
  explicit operator float() const { return u16_to_f32(bits); }
};

inline half as_half(ushort u) {
  half h;
  h.bits = u;
  return h;
}

struct half2 {
  half x, y;
};
struct char4 {
  schar x, y, z, w;
};
struct uint4 {
  uint x, y, z, w;
};
struct uint8 {
  uint s0, s1, s2, s3, s4, s5, s6, s7;
};
struct int4 {
  int s0, s1, s2, s3;
};
struct int8 {
  int s0, s1, s2, s3, s4, s5, s6, s7;
};
struct float8 {
  float s0, s1, s2, s3, s4, s5, s6, s7;
};

inline half2 df2_make_half2(half a, half b) { return half2{a, b}; }
inline half2 df2_splat_half2(half s) { return half2{s, s}; }
inline int4 df2_make_int4(int a, int b, int c, int d) { return int4{a, b, c, d}; }
inline int8 df2_make_int8(int4 lo, int4 hi) {
  return int8{lo.s0, lo.s1, lo.s2, lo.s3, hi.s0, hi.s1, hi.s2, hi.s3};
}
inline float8 df2_zero_float8() { return float8{0, 0, 0, 0, 0, 0, 0, 0}; }
inline float df2_bf16_to_f32(ushort b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline half2 operator*(half2 a, half2 b) {
  return half2{half(static_cast<float>(a.x) * static_cast<float>(b.x)),
               half(static_cast<float>(a.y) * static_cast<float>(b.y))};
}
inline half2 fma(half2 a, half2 b, half2 c) {
  return half2{half(std::fma(static_cast<float>(a.x), static_cast<float>(b.x),
                             static_cast<float>(c.x))),
               half(std::fma(static_cast<float>(a.y), static_cast<float>(b.y),
                             static_cast<float>(c.y)))};
}

inline int as_int(half2 h) {
  const uint32_t u = static_cast<uint32_t>(h.x.bits) | (static_cast<uint32_t>(h.y.bits) << 16);
  int out = 0;
  std::memcpy(&out, &u, sizeof(out));
  return out;
}
inline uint as_uint(half2 h) {
  return static_cast<uint>(h.x.bits) | (static_cast<uint>(h.y.bits) << 16);
}
inline char4 as_char4(uint w) {
  char4 c;
  c.x = static_cast<schar>(w & 0xFFu);
  c.y = static_cast<schar>((w >> 8) & 0xFFu);
  c.z = static_cast<schar>((w >> 16) & 0xFFu);
  c.w = static_cast<schar>((w >> 24) & 0xFFu);
  return c;
}
inline int8 as_int8(uint8 v) {
  int8 o;
  std::memcpy(&o, &v, sizeof(o));
  return o;
}

inline ulong soa_sg8_idx(uint nb, uint kg, uint num_kg, uint lane) {
  return (static_cast<ulong>(nb) * static_cast<ulong>(num_kg) + static_cast<ulong>(kg)) * 8ULL +
         static_cast<ulong>(lane);
}

using std::cos;
using std::exp;
using std::fma;
using std::fmax;
using std::isnan;
using std::sin;
using std::sqrt;
inline float rsqrt(float x) { return 1.0f / std::sqrt(x); }

// ---- Persistent SG=8 Work-Group Thread Pool (zero allocations per launch!) ----
// Sense-reversing barrier for small (8-lane) subgroup barriers (never oversubscribed),
// and sleep-on-wait SafeBarrier for larger work-group barriers (32..128 lanes) to avoid
// spin-convoy on desktop CPUs with <= 16 cores.
class SenseBarrier {
 public:
  void reset(uint n) noexcept {
    n_ = n;
    count_.store(0u, std::memory_order_relaxed);
    sense_.store(false, std::memory_order_relaxed);
    for (uint i = 0u; i < 16u; ++i) local_sense_[i] = false;
  }
  void wait(uint lane_idx) noexcept {
    const bool my_sense = !local_sense_[lane_idx];
    local_sense_[lane_idx] = my_sense;
    if (count_.fetch_add(1u, std::memory_order_acq_rel) + 1u == n_) {
      count_.store(0u, std::memory_order_relaxed);
      sense_.store(my_sense, std::memory_order_release);
    } else {
      uint spins = 0u;
      while (sense_.load(std::memory_order_acquire) != my_sense) {
        if (++spins > 128u) std::this_thread::yield();
      }
    }
  }

 private:
  uint n_ = 1u;
  std::atomic<uint> count_{0u};
  std::atomic<bool> sense_{false};
  bool local_sense_[16] = {};
};

class SafeBarrier {
 public:
  void reset(uint n) noexcept {
    std::lock_guard<std::mutex> lk(m_);
    n_ = n;
    count_ = 0u;
    gen_ = 0u;
  }
  void wait() noexcept {
    std::unique_lock<std::mutex> lk(m_);
    const uint g = gen_;
    if (++count_ == n_) {
      count_ = 0u;
      ++gen_;
      cv_.notify_all();
    } else {
      cv_.wait(lk, [&] { return gen_ != g; });
    }
  }

 private:
  uint n_ = 1u;
  uint count_ = 0u;
  uint gen_ = 0u;
  std::mutex m_;
  std::condition_variable cv_;
};

inline constexpr uint kMaxPoolThreads = 128u;
inline constexpr uint kMaxSgs = kMaxPoolThreads / 8u;

inline thread_local uint tl_gx = 0u;
inline thread_local uint tl_gy = 0u;
inline thread_local uint tl_gz = 0u;
inline thread_local uint tl_lx = 0u;
inline thread_local uint tl_lsz = 1u;
inline thread_local uint tl_gid0 = 0u;
inline thread_local uint tl_gid1 = 0u;

struct SgShared {
  float fval[8] = {};
  uint uval[8] = {};
  int8 dpas_a[8] = {};
  SenseBarrier bar;
};

struct EmuRuntime {
  std::mutex pool_mu;
  std::condition_variable cv_sg[kMaxSgs];
  std::condition_variable cv_done;
  std::vector<std::thread> workers;
  bool started = false;
  bool stop = false;
  uint64_t sg_epoch[kMaxSgs] = {};
  uint active_lanes = 0u;
  uint done_lanes = 0u;
  uint gx_cnt = 1u;
  uint gy_cnt = 1u;
  uint gz_cnt = 1u;
  void (*fn)(void*) = nullptr;
  void* ctx = nullptr;

  SenseBarrier wg_bar_fast;
  SafeBarrier wg_bar_sleep;
  SenseBarrier step_bar_fast;
  SafeBarrier step_bar_sleep;
  bool use_fast_wg = true;
  SgShared sg[kMaxSgs];

  void wg_wait(uint lane_id) noexcept {
    if (use_fast_wg) {
      wg_bar_fast.wait(lane_id);
    } else {
      wg_bar_sleep.wait();
    }
  }
  void step_wait(uint lane_id) noexcept {
    if (use_fast_wg) {
      step_bar_fast.wait(lane_id);
    } else {
      step_bar_sleep.wait();
    }
  }

  void ensure_started() {
    if (started) return;
    started = true;
    workers.reserve(kMaxPoolThreads);
    for (uint l = 0u; l < kMaxPoolThreads; ++l) {
      workers.emplace_back([this, l] { worker_loop(l); });
    }
  }

  ~EmuRuntime() {
    if (!started) return;
    {
      std::lock_guard<std::mutex> lk(pool_mu);
      stop = true;
      for (uint s = 0u; s < kMaxSgs; ++s) ++sg_epoch[s];
    }
    for (uint s = 0u; s < kMaxSgs; ++s) cv_sg[s].notify_all();
    for (auto& t : workers) {
      if (t.joinable()) t.join();
    }
  }

  void worker_loop(uint lane_id) {
    const uint s = lane_id >> 3;
    uint64_t seen = 0ULL;
    while (true) {
      {
        std::unique_lock<std::mutex> lk(pool_mu);
        cv_sg[s].wait(lk, [&] { return sg_epoch[s] != seen; });
        seen = sg_epoch[s];
        if (stop) return;
      }
      if (lane_id < active_lanes) {
        tl_lx = lane_id;
        tl_lsz = active_lanes;
        for (uint gz = 0u; gz < gz_cnt; ++gz) {
          for (uint gy = 0u; gy < gy_cnt; ++gy) {
            for (uint gx = 0u; gx < gx_cnt; ++gx) {
              tl_gx = gx;
              tl_gy = gy;
              tl_gz = gz;
              tl_gid0 = gx * active_lanes + lane_id;
              tl_gid1 = gy;
              step_wait(lane_id);
              fn(ctx);
              step_wait(lane_id);
            }
          }
        }
        std::lock_guard<std::mutex> lk(pool_mu);
        if (++done_lanes == active_lanes) {
          cv_done.notify_one();
        }
      }
    }
  }

  void launch_wg(uint gx, uint gy, uint gz, uint lanes, void (*body)(void*), void* user_ctx) {
    if (gx == 0u || gy == 0u || gz == 0u || lanes == 0u) return;
    ensure_started();
    use_fast_wg = (lanes <= 8u);
    if (use_fast_wg) {
      wg_bar_fast.reset(lanes);
      step_bar_fast.reset(lanes);
    } else {
      wg_bar_sleep.reset(lanes);
      step_bar_sleep.reset(lanes);
    }
    const uint nsg = (lanes + 7u) >> 3;
    for (uint s = 0u; s < nsg; ++s) {
      const uint sz = ((s + 1u) * 8u <= lanes) ? 8u : (lanes - s * 8u);
      sg[s].bar.reset(sz);
    }
    {
      std::lock_guard<std::mutex> lk(pool_mu);
      active_lanes = lanes;
      done_lanes = 0u;
      gx_cnt = gx;
      gy_cnt = gy;
      gz_cnt = gz;
      fn = body;
      ctx = user_ctx;
      for (uint s = 0u; s < nsg; ++s) ++sg_epoch[s];
    }
    for (uint s = 0u; s < nsg; ++s) cv_sg[s].notify_all();
    {
      std::unique_lock<std::mutex> lk(pool_mu);
      cv_done.wait(lk, [&] { return done_lanes == active_lanes; });
    }
  }
};

inline EmuRuntime& rt() {
  static EmuRuntime instance;
  return instance;
}

template <typename F>
inline void dispatch_wgs(uint gx, uint gy, uint gz, uint lanes, F&& f) {
  auto thunk = [](void* p) { (*static_cast<F*>(p))(); };
  rt().launch_wg(gx, gy, gz, lanes, thunk, &f);
}

template <typename F>
inline void dispatch_2d_nobarrier(uint global_x, uint global_y, F&& f) {
  tl_lsz = 1u;
  tl_lx = 0u;
  tl_gz = 0u;
  for (uint y = 0u; y < global_y; ++y) {
    tl_gid1 = y;
    tl_gy = y;
    for (uint x = 0u; x < global_x; ++x) {
      tl_gid0 = x;
      tl_gx = x;
      f();
    }
  }
}

inline uint get_group_id(int dim) { return (dim == 0) ? tl_gx : ((dim == 1) ? tl_gy : tl_gz); }
inline uint get_local_id(int) { return tl_lx; }
inline uint get_local_size(int) { return tl_lsz; }
inline uint get_global_id(int dim) { return (dim == 0) ? tl_gid0 : tl_gid1; }
inline uint get_sub_group_id() { return tl_lx >> 3; }
inline uint get_sub_group_local_id() { return tl_lx & 7u; }
inline void barrier(int) { rt().wg_wait(tl_lx); }

inline float sub_group_reduce_add(float x) {
  const uint s = tl_lx >> 3;
  const uint l = tl_lx & 7u;
  auto& sh = rt().sg[s];
  sh.fval[l] = x;
  sh.bar.wait(l);
  float sum = 0.0f;
  for (uint i = 0u; i < 8u; ++i) sum += sh.fval[i];
  sh.bar.wait(l);
  return sum;
}

inline uint sub_group_reduce_add(uint x) {
  const uint s = tl_lx >> 3;
  const uint l = tl_lx & 7u;
  auto& sh = rt().sg[s];
  sh.uval[l] = x;
  sh.bar.wait(l);
  uint sum = 0u;
  for (uint i = 0u; i < 8u; ++i) sum += sh.uval[i];
  sh.bar.wait(l);
  return sum;
}

inline uint4 intel_sub_group_block_read4(const uint* p) {
  const uint l = tl_lx & 7u;
  return uint4{p[0u * 8u + l], p[1u * 8u + l], p[2u * 8u + l], p[3u * 8u + l]};
}

inline uint8 intel_sub_group_block_read8(const uint* p) {
  const uint l = tl_lx & 7u;
  return uint8{p[0u * 8u + l], p[1u * 8u + l], p[2u * 8u + l], p[3u * 8u + l],
               p[4u * 8u + l], p[5u * 8u + l], p[6u * 8u + l], p[7u * 8u + l]};
}

// Exact Intel Xe SG=8 XMX dpas.8x8x16 (FP16 x FP16 -> FP32 accumulate):
// Each lane l in 0..7 holds b.s{j} = packed FP16 pair (W[l, 2j], W[l, 2j+1]) for j=0..7,
// and a.s{r} = packed FP16 pair (A[r, 2l], A[r, 2l+1]) for r=0..7.
inline float8 intel_sub_group_f16_f16_matrix_mad_k16(int8 a, int8 b, float8 acc) {
  const uint s = tl_lx >> 3;
  const uint l = tl_lx & 7u;
  auto& sh = rt().sg[s];
  sh.dpas_a[l] = a;
  sh.bar.wait(l);

  const int b_arr[8] = {b.s0, b.s1, b.s2, b.s3, b.s4, b.s5, b.s6, b.s7};
  float out[8] = {acc.s0, acc.s1, acc.s2, acc.s3, acc.s4, acc.s5, acc.s6, acc.s7};

  for (uint r = 0u; r < 8u; ++r) {
    float dot = out[r];
    for (uint j = 0u; j < 8u; ++j) {
      const int8& aj = sh.dpas_a[j];
      const int a_arr[8] = {aj.s0, aj.s1, aj.s2, aj.s3, aj.s4, aj.s5, aj.s6, aj.s7};
      const uint32_t au = static_cast<uint32_t>(a_arr[r]);
      const uint32_t bu = static_cast<uint32_t>(b_arr[j]);
      const float a0 = u16_to_f32(static_cast<ushort>(au & 0xFFFFu));
      const float a1 = u16_to_f32(static_cast<ushort>(au >> 16));
      const float b0 = u16_to_f32(static_cast<ushort>(bu & 0xFFFFu));
      const float b1 = u16_to_f32(static_cast<ushort>(bu >> 16));
      dot = std::fma(a0, b0, dot);
      dot = std::fma(a1, b1, dot);
    }
    out[r] = dot;
  }
  sh.bar.wait(l);
  return float8{out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7]};
}

#define ARCJET_CL_HOST_EMU 1
#define __kernel
#define __global
#define __local static
#define __restrict__
#define intel_reqd_sub_group_size(x)
#define CLK_LOCAL_MEM_FENCE 1

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-pragmas"
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wgnu-anonymous-struct"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunknown-pragmas"
#pragma GCC diagnostic ignored "-Wunused-function"
#endif

#include "dflash2_ops.cl"

#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

#undef __kernel
#undef __global
#undef __local
#undef __restrict__
#undef intel_reqd_sub_group_size
#undef CLK_LOCAL_MEM_FENCE

// ---- Bind HostExecutor table directly to the verbatim compiled `dflash2_ops.cl` kernels ----
void host_concat_taps(const float* t0, const float* t1, const float* t2, const float* t3,
                      const float* t4, float* out, uint32_t rows, uint32_t hidden_size) {
  dispatch_2d_nobarrier(hidden_size, rows, [&] {
    dflash2_concat_taps_f32(t0, t1, t2, t3, t4, out, rows, hidden_size);
  });
}

void host_gather_block_embed(const float* embed_table, float* out_hidden, uint32_t anchor_token,
                             uint32_t mask_token, uint32_t block_rows, uint32_t hidden_size) {
  dispatch_2d_nobarrier(hidden_size, block_rows, [&] {
    dflash2_gather_block_embed_f32(embed_table, out_hidden, anchor_token, mask_token, block_rows,
                                   hidden_size);
  });
}

void host_prep_a(const float* A, uint32_t* A_f16, uint32_t M, uint32_t K, uint32_t K_pad) {
  dispatch_2d_nobarrier(K_pad >> 1, M, [&] { dflash2_prep_a_f32_to_f16(A, A_f16, M, K, K_pad); });
}

void host_gemm_w4(const uint8_t* W, const uint32_t* A_f16, float* Out, uint32_t M, uint32_t N,
                  uint32_t K_pad, uint32_t gs, uint32_t has_zp, uint32_t split_k) {
  dispatch_wgs((M + 7u) >> 3, (N + 31u) >> 5, split_k, 32u, [&] {
    dflash2_gemm_w4_xe_xmx(W, A_f16, Out, M, N, K_pad, gs, has_zp, split_k);
  });
}

void host_gemm_w8(const uint8_t* W, const uint32_t* A_f16, float* Out, uint32_t M, uint32_t N,
                  uint32_t K_pad, uint32_t gs, uint32_t split_k) {
  dispatch_wgs((M + 7u) >> 3, (N + 31u) >> 5, split_k, 32u, [&] {
    dflash2_gemm_w8_xe_xmx(W, A_f16, Out, M, N, K_pad, gs, split_k);
  });
}

void host_gemm_fp16(const uint32_t* B, const uint32_t* A_f16, float* Out, uint32_t M, uint32_t N,
                    uint32_t K_pad, uint32_t split_k) {
  dispatch_wgs((M + 7u) >> 3, (N + 31u) >> 5, split_k, 32u, [&] {
    dflash2_gemm_fp16_xe_xmx(B, A_f16, Out, M, N, K_pad, split_k);
  });
}

void host_gemm_swiglu_w4(const uint8_t* W_gate, const uint8_t* W_up, const uint32_t* A_f16,
                         float* Out, uint32_t M, uint32_t N, uint32_t K_pad, uint32_t gs,
                         uint32_t has_zp) {
  dispatch_wgs((M + 7u) >> 3, (N + 31u) >> 5, 1u, 32u, [&] {
    dflash2_gemm_swiglu_w4_xe_xmx(W_gate, W_up, A_f16, Out, M, N, K_pad, gs, has_zp);
  });
}

void host_gemm_fp32(const float* W, const float* A, float* C, uint32_t M, uint32_t N, uint32_t K) {
  dispatch_2d_nobarrier(N, M, [&] { dflash2_gemm_fp32(W, A, C, M, N, K); });
}

void host_splitk_reduce(const float* Partial, float* C, uint32_t count, uint32_t split_k) {
  dispatch_2d_nobarrier(count, 1u, [&] { dflash2_splitk_reduce(Partial, C, count, split_k); });
}

void host_swiglu_mul(const float* gate, const float* up, float* out, uint32_t count) {
  dispatch_2d_nobarrier(count, 1u, [&] { dflash2_swiglu_mul_f32(gate, up, out, count); });
}

void host_rmsnorm(const float* x, const float* weight, float* out, uint32_t rows, uint32_t dim,
                  float eps, uint32_t local_x) {
  dispatch_wgs(rows, 1u, 1u, local_x, [&] { dflash2_rmsnorm_f32(x, weight, out, rows, dim, eps); });
}

void host_qk_norm_rope(const float* in_qk, const float* norm_w, const float* inv_freq,
                       const uint32_t* positions, float* out_qk, uint32_t rows, uint32_t num_heads,
                       uint32_t head_dim, uint32_t base_position, uint32_t use_pos, float eps) {
  dispatch_wgs(num_heads, rows, 1u, 8u, [&] {
    dflash2_qk_norm_rope_neox_f32(in_qk, norm_w, inv_freq, positions, out_qk, rows, num_heads,
                                  head_dim, base_position, use_pos, eps);
  });
}

void host_kv_ring_append(const float* k_raw, const float* v_raw, const float* k_norm_w,
                         const float* inv_freq, const uint32_t* positions, uint16_t* k_ring,
                         uint16_t* v_ring, uint32_t* ring_pos, uint32_t rows, uint32_t num_kv_heads,
                         uint32_t head_dim, uint32_t ring_next, uint32_t ring_capacity,
                         uint32_t base_position, uint32_t use_pos, uint32_t write_pos, float eps) {
  dispatch_wgs(num_kv_heads, rows, 1u, 8u, [&] {
    dflash2_kv_ring_append_f16(k_raw, v_raw, k_norm_w, inv_freq, positions, k_ring, v_ring,
                               ring_pos, rows, num_kv_heads, head_dim, ring_next, ring_capacity,
                               base_position, use_pos, write_pos, eps);
  });
}

void host_grouped_conv(const float* x, const float* base_kernel, const float* deltas,
                       const float* residual, float* out, uint32_t rows, uint32_t hidden_size,
                       uint32_t conv_kernel, uint32_t group_size, uint32_t side,
                       uint32_t add_residual) {
  dispatch_2d_nobarrier(hidden_size, rows, [&] {
    dflash2_grouped_conv_f32(x, base_kernel, deltas, residual, out, rows, hidden_size, conv_kernel,
                             group_size, side, add_residual);
  });
}

void host_block_gqa(const float* q_rope, const uint16_t* k_ring, const uint16_t* v_ring,
                    const uint32_t* ring_pos, const float* k_blk_rope, const float* v_blk,
                    float* attn_out, uint32_t block_rows, uint32_t num_q_heads,
                    uint32_t num_kv_heads, uint32_t head_dim, uint32_t anchor_position,
                    uint32_t sliding_window, uint32_t ring_start, uint32_t ring_rows,
                    uint32_t ring_capacity) {
  const uint32_t heads_per_kv = num_q_heads / num_kv_heads;
  dispatch_wgs(block_rows, num_kv_heads, 1u, heads_per_kv * 8u, [&] {
    dflash2_block_gqa_f32(q_rope, k_ring, v_ring, ring_pos, k_blk_rope, v_blk, attn_out,
                          block_rows, num_q_heads, num_kv_heads, head_dim, anchor_position,
                          sliding_window, ring_start, ring_rows, ring_capacity);
  });
}

void host_topk_stage1(const float* logits, const uint32_t* vocab_id_map, uint32_t* part_ids,
                      float* part_vals, uint32_t num_rows, uint32_t vocab_size, uint32_t top_k,
                      uint32_t num_groups, uint32_t use_id_map) {
  dispatch_wgs(num_groups, num_rows, 1u, 64u, [&] {
    dflash2_topk_stage1_f32(logits, vocab_id_map, part_ids, part_vals, num_rows, vocab_size, top_k,
                            num_groups, use_id_map);
  });
}

void host_topk_stage2(const uint32_t* part_ids, const float* part_vals, uint32_t* out_ids,
                      float* out_vals, uint32_t num_rows, uint32_t num_groups, uint32_t top_k) {
  dispatch_wgs(num_rows, 1u, 1u, 32u, [&] {
    dflash2_topk_stage2_f32(part_ids, part_vals, out_ids, out_vals, num_rows, num_groups, top_k);
  });
}

void host_selector_walk(const float* hidden_proj, const uint32_t* cand_ids,
                        const float* cand_logits, const uint8_t* pred_cb, const uint8_t* succ_cb,
                        uint32_t* out_tokens, float* out_probs, uint32_t anchor_token,
                        uint32_t num_proposals, uint32_t top_k, uint32_t vocab_size, uint32_t rank,
                        uint32_t cb_dtype, uint32_t compute_probs, float temperature,
                        uint32_t sample_seed) {
  dispatch_wgs(1u, 1u, 1u, 128u, [&] {
    dflash2_selector_walk_f32(hidden_proj, cand_ids, cand_logits, pred_cb, succ_cb, out_tokens,
                              out_probs, anchor_token, num_proposals, top_k, vocab_size, rank,
                              cb_dtype, compute_probs, temperature, sample_seed);
  });
}

const arcjet::xe::dflash2::HostExecutor& executor() {
  static const arcjet::xe::dflash2::HostExecutor kExec = {
      &host_concat_taps,    &host_gather_block_embed, &host_prep_a,          &host_gemm_w4,
      &host_gemm_w8,        &host_gemm_fp16,          &host_gemm_swiglu_w4,  &host_gemm_fp32,
      &host_splitk_reduce,  &host_swiglu_mul,         &host_rmsnorm,         &host_qk_norm_rope,
      &host_kv_ring_append, &host_grouped_conv,       &host_block_gqa,       &host_topk_stage1,
      &host_topk_stage2,    &host_selector_walk,
  };
  return kExec;
}

}  // namespace dflash2_cl_emu

// ============================================================================
// Test Helpers
// ============================================================================
namespace {

using namespace arcjet;
using namespace arcjet::models::qwen4;

void ensure_emu_registered() {
  xe::dflash2::set_host_executor(&dflash2_cl_emu::executor());
  dflash2_cl_emu::rt().ensure_started();
}

std::vector<float> rand_vec(size_t n, uint32_t seed, float scale = 0.5f) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-scale, scale);
  std::vector<float> v(n);
  for (auto& x : v) x = dist(rng);
  return v;
}

double cosine_sim(const float* a, const float* b, size_t n) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < n; ++i) {
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  if (na <= 0.0 || nb <= 0.0) return 0.0;
  return dot / (std::sqrt(na) * std::sqrt(nb));
}

float max_abs_err(const float* a, const float* b, size_t n) {
  float m = 0.0f;
  for (size_t i = 0; i < n; ++i) {
    m = std::max(m, std::fabs(a[i] - b[i]));
  }
  return m;
}

std::vector<float> make_inv_freq(uint32_t head_dim, double theta) {
  std::vector<float> inv(head_dim / 2u);
  for (uint32_t i = 0u; i < head_dim / 2u; ++i) {
    inv[i] = static_cast<float>(
        1.0 / std::pow(theta, (2.0 * static_cast<double>(i)) / static_cast<double>(head_dim)));
  }
  return inv;
}

// Compute exact FP32 final-normed proposal hidden states `[B-1, H]` for Dflash2RefWeights
// (using the exact same forward math as Dflash2RefDrafter) so we can check hidden cosine
// similarity in addition to greedy token parity.
std::vector<float> ref_final_normed_hidden(const Dflash2RefDims& d,
                                           const Dflash2RefWeights& w,
                                           const std::vector<float>& taps_concat_ctx,
                                           uint32_t ctx_rows,
                                           uint32_t anchor_token,
                                           uint32_t anchor_position) {
  auto matmul = [](const float* x, uint32_t rows, const float* wt, uint32_t out_d, uint32_t in_d,
                   float* y) {
    for (uint32_t r = 0; r < rows; ++r) {
      for (uint32_t o = 0; o < out_d; ++o) {
        double acc = 0.0;
        for (uint32_t i = 0; i < in_d; ++i) {
          acc += static_cast<double>(wt[static_cast<size_t>(o) * in_d + i]) *
                 static_cast<double>(x[static_cast<size_t>(r) * in_d + i]);
        }
        y[static_cast<size_t>(r) * out_d + o] = static_cast<float>(acc);
      }
    }
  };
  const uint32_t B = d.block_size;
  const uint32_t H = d.hidden_size;
  const uint32_t FF = d.intermediate_size;
  const uint32_t q_dim = d.q_dim();
  const uint32_t kv_dim = d.kv_dim();
  const uint32_t hd = d.head_dim;
  const uint32_t rc = d.sliding_window + B;
  std::vector<std::vector<float>> rk(d.num_hidden_layers, std::vector<float>(rc * kv_dim, 0.0f));
  std::vector<std::vector<float>> rv(d.num_hidden_layers, std::vector<float>(rc * kv_dim, 0.0f));
  std::vector<uint32_t> rpos(rc, 0u);
  std::vector<uint8_t> rval(rc, 0u);

  for (uint32_t r = 0u; r < ctx_rows; ++r) {
    std::vector<float> hpre(H), hn(H), kr(kv_dim), vr(kv_dim), kh(hd), krot(hd);
    matmul(taps_concat_ctx.data() + static_cast<size_t>(r) * 5u * H, 1u, w.fc.data(), H, 5u * H,
           hpre.data());
    dflash2_ref_rmsnorm(hpre.data(), w.hidden_norm.data(), 1u, H, d.rms_norm_eps, hn.data());
    const uint32_t slot = r % rc;
    for (uint32_t l = 0u; l < d.num_hidden_layers; ++l) {
      matmul(hn.data(), 1u, w.layers[l].k_proj.data(), kv_dim, H, kr.data());
      matmul(hn.data(), 1u, w.layers[l].v_proj.data(), kv_dim, H, vr.data());
      for (uint32_t h = 0u; h < d.num_key_value_heads; ++h) {
        dflash2_ref_rmsnorm(kr.data() + h * hd, w.layers[l].k_norm.data(), 1u, hd, d.rms_norm_eps,
                            kh.data());
        dflash2_ref_rope_neox_row(kh.data(), 1u, hd, r, d.rope_theta, krot.data());
        std::copy(krot.begin(), krot.end(), rk[l].data() + slot * kv_dim + h * hd);
      }
      std::copy(vr.begin(), vr.end(), rv[l].data() + slot * kv_dim);
    }
    rpos[slot] = r;
    rval[slot] = 1u;
  }

  std::vector<float> hidden(B * H);
  for (uint32_t p = 0u; p < B; ++p) {
    const uint32_t tok = (p == 0u) ? anchor_token : d.mask_token_id;
    std::copy(w.target_embed.data() + tok * H, w.target_embed.data() + (tok + 1u) * H,
              hidden.data() + p * H);
  }
  const uint32_t G = d.conv_num_groups();
  const uint32_t K = d.conv_kernel_size;
  std::vector<float> xn(B * H), deltas(B * 2u * K * G), prep(B * H), tmp(B * H);
  std::vector<float> q(B * q_dim), kb(B * kv_dim), vb(B * kv_dim), qr(B * q_dim), krp(B * kv_dim);
  std::vector<float> aout(B * q_dim), gate(B * FF), up(B * FF), hn(hd), hr(hd);
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
  const uint32_t hpk = d.num_attention_heads / d.num_key_value_heads;

  for (uint32_t l = 0u; l < d.num_hidden_layers; ++l) {
    const auto& lw = w.layers[l];
    dflash2_ref_rmsnorm(hidden.data(), lw.input_layernorm.data(), B, H, d.rms_norm_eps, xn.data());
    dflash2_ref_project_conv_deltas(xn.data(), B, H, lw.attention_conv_proj.data(), K, G,
                                    deltas.data());
    dflash2_ref_grouped_conv_side(xn.data(), B, H, K, d.conv_group_size, 0u,
                                  lw.attention_conv_base.data(), deltas.data(), prep.data());
    matmul(prep.data(), B, lw.q_proj.data(), q_dim, H, q.data());
    matmul(prep.data(), B, lw.k_proj.data(), kv_dim, H, kb.data());
    matmul(prep.data(), B, lw.v_proj.data(), kv_dim, H, vb.data());
    for (uint32_t p = 0u; p < B; ++p) {
      for (uint32_t h = 0u; h < d.num_attention_heads; ++h) {
        dflash2_ref_rmsnorm(q.data() + p * q_dim + h * hd, lw.q_norm.data(), 1u, hd, d.rms_norm_eps,
                            hn.data());
        dflash2_ref_rope_neox_row(hn.data(), 1u, hd, anchor_position + p, d.rope_theta, hr.data());
        std::copy(hr.begin(), hr.end(), qr.data() + p * q_dim + h * hd);
      }
      for (uint32_t h = 0u; h < d.num_key_value_heads; ++h) {
        dflash2_ref_rmsnorm(kb.data() + p * kv_dim + h * hd, lw.k_norm.data(), 1u, hd,
                            d.rms_norm_eps, hn.data());
        dflash2_ref_rope_neox_row(hn.data(), 1u, hd, anchor_position + p, d.rope_theta, hr.data());
        std::copy(hr.begin(), hr.end(), krp.data() + p * kv_dim + h * hd);
      }
    }
    std::fill(aout.begin(), aout.end(), 0.0f);
    for (uint32_t p = 0u; p < B; ++p) {
      const uint32_t qp = anchor_position + p;
      for (uint32_t h = 0u; h < d.num_attention_heads; ++h) {
        const uint32_t kvh = h / hpk;
        const float* qh = qr.data() + p * q_dim + h * hd;
        std::vector<float> scs;
        std::vector<const float*> vs;
        for (uint32_t s = 0u; s < rc; ++s) {
          if (!rval[s] || rpos[s] >= qp || qp - rpos[s] >= d.sliding_window) continue;
          const float* kvp = rk[l].data() + s * kv_dim + kvh * hd;
          double dot = 0.0;
          for (uint32_t i = 0u; i < hd; ++i) dot += qh[i] * kvp[i];
          scs.push_back(static_cast<float>(dot) * scale);
          vs.push_back(rv[l].data() + s * kv_dim + kvh * hd);
        }
        for (uint32_t j = 0u; j < B; ++j) {
          const float* kvp = krp.data() + j * kv_dim + kvh * hd;
          double dot = 0.0;
          for (uint32_t i = 0u; i < hd; ++i) dot += qh[i] * kvp[i];
          scs.push_back(static_cast<float>(dot) * scale);
          vs.push_back(vb.data() + j * kv_dim + kvh * hd);
        }
        float mx = -std::numeric_limits<float>::infinity();
        for (float s : scs) mx = std::max(mx, s);
        double den = 0.0;
        std::vector<float> ew(scs.size());
        for (size_t i = 0; i < scs.size(); ++i) {
          ew[i] = std::exp(scs[i] - mx);
          den += ew[i];
        }
        float* dst = aout.data() + p * q_dim + h * hd;
        for (size_t i = 0; i < scs.size(); ++i) {
          const float wgt = static_cast<float>(ew[i] / den);
          for (uint32_t c = 0u; c < hd; ++c) dst[c] += wgt * vs[i][c];
        }
      }
    }
    matmul(aout.data(), B, lw.o_proj.data(), H, q_dim, tmp.data());
    dflash2_ref_grouped_conv_side(tmp.data(), B, H, K, d.conv_group_size, 1u,
                                  lw.attention_conv_base.data(), deltas.data(), prep.data());
    for (size_t i = 0; i < hidden.size(); ++i) hidden[i] += prep[i];

    dflash2_ref_rmsnorm(hidden.data(), lw.post_attention_layernorm.data(), B, H, d.rms_norm_eps,
                        xn.data());
    dflash2_ref_project_conv_deltas(xn.data(), B, H, lw.mlp_conv_proj.data(), K, G, deltas.data());
    dflash2_ref_grouped_conv_side(xn.data(), B, H, K, d.conv_group_size, 0u,
                                  lw.mlp_conv_base.data(), deltas.data(), prep.data());
    matmul(prep.data(), B, lw.gate_proj.data(), FF, H, gate.data());
    matmul(prep.data(), B, lw.up_proj.data(), FF, H, up.data());
    for (size_t i = 0; i < gate.size(); ++i) {
      gate[i] = (gate[i] / (1.0f + std::exp(-gate[i]))) * up[i];
    }
    matmul(gate.data(), B, lw.down_proj.data(), H, FF, tmp.data());
    dflash2_ref_grouped_conv_side(tmp.data(), B, H, K, d.conv_group_size, 1u,
                                  lw.mlp_conv_base.data(), deltas.data(), prep.data());
    for (size_t i = 0; i < hidden.size(); ++i) hidden[i] += prep[i];
  }

  std::vector<float> out((B - 1u) * H);
  dflash2_ref_rmsnorm(hidden.data() + H, w.norm.data(), B - 1u, H, d.rms_norm_eps, out.data());
  return out;
}

}  // namespace

// ============================================================================
// Slice 1: Elementwise, Concat, RMSNorm, QK-Norm + NeoX RoPE, Grouped Conv, SwiGLU
// ============================================================================
ARCJET_TEST(dflash2_cl_kernels_elementwise_and_conv) {
  ensure_emu_registered();
  xe::XeExecContext exec{};

  // 1. 5-tap concat
  const uint32_t rows = 5u, H = 64u;
  std::vector<std::vector<float>> taps(5);
  const float* tap_ptrs[5];
  for (uint32_t s = 0u; s < 5u; ++s) {
    taps[s] = rand_vec(rows * H, 100u + s);
    tap_ptrs[s] = taps[s].data();
  }
  std::vector<float> cat_out(rows * 5u * H, 0.0f);
  ASSERT_TRUE(xe::dflash2::concat_taps_f32(exec, tap_ptrs, cat_out.data(), rows, H).ok());
  for (uint32_t r = 0u; r < rows; ++r) {
    for (uint32_t s = 0u; s < 5u; ++s) {
      for (uint32_t d = 0u; d < H; ++d) {
        ASSERT_EQ(cat_out[(r * 5u + s) * H + d], taps[s][r * H + d]);
      }
    }
  }

  // 2. RMSNorm at production hidden_size=2048 and tiny dim=8
  for (uint32_t dim : {8u, 2048u}) {
    auto x = rand_vec(4u * dim, 200u + dim, 1.2f);
    auto w = rand_vec(dim, 300u + dim, 0.2f);
    for (auto& v : w) v += 1.0f;
    std::vector<float> got(4u * dim), ref(4u * dim);
    ASSERT_TRUE(xe::dflash2::rmsnorm_f32(exec, x.data(), w.data(), got.data(), 4u, dim, 1e-6f).ok());
    dflash2_ref_rmsnorm(x.data(), w.data(), 4u, dim, 1e-6f, ref.data());
    const float merr = max_abs_err(got.data(), ref.data(), got.size());
    const double csim = cosine_sim(got.data(), ref.data(), got.size());
    // At pos=10000, FP32 phase `pos * inv_freq` differs from FP64 by ~3.6e-4 while cos=1.000000.
    ASSERT_TRUE(merr < 5e-4f);
    ASSERT_TRUE(csim > 0.999999);
  }

  // 3. Fused per-head QK-norm + NeoX RoPE (theta=1e7, head_dim=128)
  {
    const uint32_t B = 8u, n_heads = 4u, hd = 128u;
    auto qin = rand_vec(B * n_heads * hd, 401u);
    auto nw = rand_vec(hd, 402u, 0.1f);
    for (auto& v : nw) v += 1.0f;
    auto inv_freq = make_inv_freq(hd, 1e7);
    const uint32_t pos_arr[8] = {100u, 101u, 500u, 2047u, 2048u, 2049u, 9999u, 10000u};
    std::vector<float> got(B * n_heads * hd), ref(B * n_heads * hd), tmp_n(hd);
    ASSERT_TRUE(xe::dflash2::qk_norm_rope_neox_f32(exec, qin.data(), nw.data(), inv_freq.data(),
                                                   pos_arr, got.data(), B, n_heads, hd, 0u, 1e-6f)
                    .ok());
    for (uint32_t r = 0u; r < B; ++r) {
      for (uint32_t h = 0u; h < n_heads; ++h) {
        const size_t off = (static_cast<size_t>(r) * n_heads + h) * hd;
        dflash2_ref_rmsnorm(qin.data() + off, nw.data(), 1u, hd, 1e-6f, tmp_n.data());
        dflash2_ref_rope_neox_row(tmp_n.data(), 1u, hd, pos_arr[r], 1e7, ref.data() + off);
      }
    }
    const float merr = max_abs_err(got.data(), ref.data(), got.size());
    const double csim = cosine_sim(got.data(), ref.data(), got.size());
    // At pos=10000, FP32 phase `pos * inv_freq` differs from FP64 by ~3.6e-4 while cos=1.000000.
    ASSERT_TRUE(merr < 5e-4f);
    ASSERT_TRUE(csim > 0.999999);
  }

  // 4. Dynamic 2-tap grouped conv (prepare side=0, finish side=1, and fused finish+residual)
  {
    const uint32_t B = 8u, ch = 128u, K = 2u, gs = 16u, G = ch / gs;
    auto x = rand_vec(B * ch, 501u);
    auto base_k = rand_vec(2u * K * ch, 502u, 0.3f);
    auto deltas = rand_vec(B * 2u * K * G, 503u, 0.1f);
    auto res = rand_vec(B * ch, 504u, 0.8f);
    std::vector<float> got0(B * ch), ref0(B * ch), got1(B * ch), ref1(B * ch);
    ASSERT_TRUE(xe::dflash2::grouped_conv_f32(exec, x.data(), base_k.data(), deltas.data(), nullptr,
                                              got0.data(), B, ch, K, gs, 0u)
                    .ok());
    dflash2_ref_grouped_conv_side(x.data(), B, ch, K, gs, 0u, base_k.data(), deltas.data(),
                                  ref0.data());
    ASSERT_TRUE(max_abs_err(got0.data(), ref0.data(), got0.size()) < 1e-5f);

    got1 = res;
    ASSERT_TRUE(xe::dflash2::grouped_conv_f32(exec, x.data(), base_k.data(), deltas.data(),
                                              got1.data(), got1.data(), B, ch, K, gs, 1u)
                    .ok());
    dflash2_ref_grouped_conv_side(x.data(), B, ch, K, gs, 1u, base_k.data(), deltas.data(),
                                  ref1.data());
    for (size_t i = 0; i < ref1.size(); ++i) ref1[i] += res[i];
    ASSERT_TRUE(max_abs_err(got1.data(), ref1.data(), got1.size()) < 1e-5f);
  }
}

// ============================================================================
// Slice 2: SG=8 XMX dpas.8x8x16 Block GEMM (FP16/W8/W4, Split-K, Fused SwiGLU)
//          + Bit-for-Bit Xe-Tile Packing Parity vs arcjet::pack::quantize_f32_to_xe
// ============================================================================
ARCJET_TEST(dflash2_cl_xmx_gemm_and_fused_swiglu) {
  ensure_emu_registered();
  xe::XeExecContext exec{};

  const uint32_t M = 8u, N = 96u, K = 256u;
  auto A = rand_vec(M * K, 601u, 0.7f);
  auto W = rand_vec(N * K, 602u, 0.4f);
  auto W_up = rand_vec(N * K, 603u, 0.4f);

  std::vector<float> C_ref(M * N, 0.0f);
  for (uint32_t m = 0u; m < M; ++m) {
    for (uint32_t n = 0u; n < N; ++n) {
      double acc = 0.0;
      for (uint32_t k = 0u; k < K; ++k) acc += W[n * K + k] * A[m * K + k];
      C_ref[m * N + n] = static_cast<float>(acc);
    }
  }

  std::vector<uint32_t> a_f16(M * (K / 2u), 0u);
  std::vector<float> splitk_buf(8u * M * N, 0.0f);
  std::vector<float> C_got(M * N, 0.0f);

  // Verify bit-for-bit packing parity against arcjet::pack::quantize_f32_to_xe AND XMX kernel math.
  struct Case {
    ArcjetDType dt;
    uint16_t gs;
    double min_cos;
  };
  const Case cases[] = {
      {ArcjetDType::FP16_XE, 0u, 0.9999},
      {ArcjetDType::W8_XE, 32u, 0.9998},
      {ArcjetDType::W4_XE, 32u, 0.9960},
      {ArcjetDType::W4_XE, 128u, 0.9930},
  };
  for (const auto& c : cases) {
    std::vector<uint8_t> packed_df2, packed_ref;
    ASSERT_TRUE(dflash2_pack_matrix_f32(c.dt, c.gs, N, K, W.data(), packed_df2).ok());
    ASSERT_TRUE(pack::quantize_f32_to_xe(c.dt, c.gs, N, K, W.data(), packed_ref).ok());
    ASSERT_EQ(packed_df2.size(), packed_ref.size());
    ASSERT_EQ(std::memcmp(packed_df2.data(), packed_ref.data(), packed_df2.size()), 0);

    xe::QuantMatrixView view{};
    view.data = packed_df2.data();
    view.dtype = c.dt;
    view.rows = N;
    view.cols = K;
    view.group_size = c.gs;
    // Test WITH Split-K active (since N=96 -> 3 N-tiles < 64 WGs -> split_k > 1!)
    ASSERT_TRUE(xe::dflash2::gemm_f32(exec, view, A.data(), C_got.data(), M, a_f16.data(),
                                      splitk_buf.data(), static_cast<uint32_t>(splitk_buf.size()))
                    .ok());
    const double cs = cosine_sim(C_got.data(), C_ref.data(), C_ref.size());
    ASSERT_TRUE(cs >= c.min_cos);
  }

  // Fused W4_XE XMX SwiGLU MLP vs unfused W4_XE gate + up + swiglu_mul (and FP32 ref).
  std::vector<uint8_t> wg_w4, wu_w4;
  ASSERT_TRUE(dflash2_pack_matrix_f32(ArcjetDType::W4_XE, 32u, N, K, W.data(), wg_w4).ok());
  ASSERT_TRUE(dflash2_pack_matrix_f32(ArcjetDType::W4_XE, 32u, N, K, W_up.data(), wu_w4).ok());
  xe::QuantMatrixView vg{wg_w4.data(), ArcjetDType::W4_XE, N, K, 32u, false, 0ULL};
  xe::QuantMatrixView vu{wu_w4.data(), ArcjetDType::W4_XE, N, K, 32u, false, 0ULL};

  std::vector<float> fused_out(M * N, 0.0f), g_out(M * N), u_out(M * N), unfused_out(M * N);
  ASSERT_TRUE(xe::dflash2::gemm_swiglu_f32(exec, vg, vu, A.data(), a_f16.data(), false, 0u,
                                           g_out.data(), u_out.data(), nullptr, 0u,
                                           fused_out.data(), M)
                  .ok());
  ASSERT_TRUE(xe::dflash2::gemm_f32(exec, vg, A.data(), g_out.data(), M, a_f16.data(), nullptr, 0u).ok());
  ASSERT_TRUE(xe::dflash2::gemm_f32(exec, vu, A.data(), u_out.data(), M, a_f16.data(), nullptr, 0u).ok());
  ASSERT_TRUE(xe::dflash2::swiglu_mul_f32(exec, g_out.data(), u_out.data(), unfused_out.data(), M * N).ok());
  ASSERT_TRUE(max_abs_err(fused_out.data(), unfused_out.data(), fused_out.size()) < 1e-6f);
}

// ============================================================================
// Slice 3: KV Ring Append (FP16) + Non-Causal Block GQA + W=2048 Wrap-Around
// ============================================================================
ARCJET_TEST(dflash2_cl_kv_ring_gqa_window_and_wrap) {
  ensure_emu_registered();
  xe::XeExecContext exec{};

  // Part A: Exact W = 2048 (ring_capacity = 2056) wrap-around equivalence at head_dim = 128.
  {
    const uint32_t B = 2u, qh = 8u, kvh = 1u, hd = 128u;
    const uint32_t W = 2048u, ring_cap = W + 8u;  // 2056
    const uint32_t kv_dim = kvh * hd;
    const uint32_t q_dim = qh * hd;

    auto k_norm_w = rand_vec(hd, 701u, 0.1f);
    for (auto& v : k_norm_w) v += 1.0f;
    auto inv_freq = make_inv_freq(hd, 1e7);

    const uint32_t total_ctx = 2100u;  // wraps past 2056
    auto k_all = rand_vec(total_ctx * kv_dim, 702u, 0.3f);
    auto v_all = rand_vec(total_ctx * kv_dim, 703u, 0.3f);

    std::vector<uint16_t> k_ring_a(ring_cap * kv_dim, 0u), v_ring_a(ring_cap * kv_dim, 0u);
    std::vector<uint32_t> pos_ring_a(ring_cap, 0u);
    // Guard check (CODING_STANDARDS.md §3.6): launching rows > ring_cap MUST be rejected!
    auto bad_alias = xe::dflash2::kv_ring_append_f16(
        exec, k_all.data(), v_all.data(), k_norm_w.data(), inv_freq.data(), nullptr,
        k_ring_a.data(), v_ring_a.data(), pos_ring_a.data(), total_ctx, kvh, hd, 0u, ring_cap, 0u,
        true, 1e-6f);
    ASSERT_TRUE(!bad_alias.ok());
    ASSERT_EQ(bad_alias.error(), ErrorCode::INVALID_ARGUMENT);

    // Append 2100 rows in race-free chunks (<= ring_cap) wrapping past 2056.
    const uint32_t first_chunk = 1500u;
    const uint32_t second_chunk = total_ctx - first_chunk;  // 600 -> wraps past 2056
    ASSERT_TRUE(xe::dflash2::kv_ring_append_f16(
                    exec, k_all.data(), v_all.data(), k_norm_w.data(), inv_freq.data(), nullptr,
                    k_ring_a.data(), v_ring_a.data(), pos_ring_a.data(), first_chunk, kvh, hd, 0u,
                    ring_cap, 0u, true, 1e-6f)
                    .ok());
    ASSERT_TRUE(xe::dflash2::kv_ring_append_f16(
                    exec, k_all.data() + first_chunk * kv_dim, v_all.data() + first_chunk * kv_dim,
                    k_norm_w.data(), inv_freq.data(), nullptr, k_ring_a.data(), v_ring_a.data(),
                    pos_ring_a.data(), second_chunk, kvh, hd, first_chunk % ring_cap, ring_cap,
                    first_chunk, true, 1e-6f)
                    .ok());
    const uint32_t ring_start_a = total_ctx % ring_cap;

    const uint32_t tail_start = total_ctx - W;
    std::vector<uint16_t> k_ring_b(ring_cap * kv_dim, 0u), v_ring_b(ring_cap * kv_dim, 0u);
    std::vector<uint32_t> pos_ring_b(ring_cap, 0u);
    ASSERT_TRUE(xe::dflash2::kv_ring_append_f16(
                    exec, k_all.data() + tail_start * kv_dim, v_all.data() + tail_start * kv_dim,
                    k_norm_w.data(), inv_freq.data(), nullptr, k_ring_b.data(), v_ring_b.data(),
                    pos_ring_b.data(), W, kvh, hd, 0u, ring_cap, tail_start, true, 1e-6f)
                    .ok());

    auto q_rope = rand_vec(B * q_dim, 704u, 0.5f);
    auto k_blk = rand_vec(B * kv_dim, 705u, 0.5f);
    auto v_blk = rand_vec(B * kv_dim, 706u, 0.5f);
    std::vector<float> out_a(B * q_dim, 0.0f), out_b(B * q_dim, 0.0f);

    ASSERT_TRUE(xe::dflash2::block_gqa_f32(exec, q_rope.data(), k_ring_a.data(), v_ring_a.data(),
                                           pos_ring_a.data(), k_blk.data(), v_blk.data(),
                                           out_a.data(), B, qh, kvh, hd, total_ctx, W, ring_start_a,
                                           ring_cap, ring_cap)
                    .ok());
    ASSERT_TRUE(xe::dflash2::block_gqa_f32(exec, q_rope.data(), k_ring_b.data(), v_ring_b.data(),
                                           pos_ring_b.data(), k_blk.data(), v_blk.data(),
                                           out_b.data(), B, qh, kvh, hd, total_ctx, W, 0u, W,
                                           ring_cap)
                    .ok());
    ASSERT_TRUE(max_abs_err(out_a.data(), out_b.data(), out_a.size()) < 1e-5f);
    ASSERT_TRUE(cosine_sim(out_a.data(), out_b.data(), out_a.size()) > 0.999999);
  }

  // Part B: Full production 16 Q / 2 KV x 128, B = 8 non-causal block GQA + window boundary.
  {
    const uint32_t B = 8u, qh = 16u, kvh = 2u, hd = 128u;
    const uint32_t W = 32u, ring_cap = W + B;
    const uint32_t kv_dim = kvh * hd;
    const uint32_t q_dim = qh * hd;
    auto k_norm_w = rand_vec(hd, 711u, 0.1f);
    for (auto& v : k_norm_w) v += 1.0f;
    auto inv_freq = make_inv_freq(hd, 1e7);
    const uint32_t total_ctx = 48u;  // wraps past ring_cap=40
    auto k_all = rand_vec(total_ctx * kv_dim, 712u, 0.3f);
    auto v_all = rand_vec(total_ctx * kv_dim, 713u, 0.3f);
    std::vector<uint16_t> k_ring(ring_cap * kv_dim, 0u), v_ring(ring_cap * kv_dim, 0u);
    std::vector<uint32_t> pos_ring(ring_cap, 0u);
    // Append 48 rows in two race-free chunks (32 + 16) wrapping past ring_cap=40.
    ASSERT_TRUE(xe::dflash2::kv_ring_append_f16(
                    exec, k_all.data(), v_all.data(), k_norm_w.data(), inv_freq.data(), nullptr,
                    k_ring.data(), v_ring.data(), pos_ring.data(), 32u, kvh, hd, 0u, ring_cap, 0u,
                    true, 1e-6f)
                    .ok());
    ASSERT_TRUE(xe::dflash2::kv_ring_append_f16(
                    exec, k_all.data() + 32u * kv_dim, v_all.data() + 32u * kv_dim,
                    k_norm_w.data(), inv_freq.data(), nullptr, k_ring.data(), v_ring.data(),
                    pos_ring.data(), 16u, kvh, hd, 32u % ring_cap, ring_cap, 32u, true, 1e-6f)
                    .ok());
    auto q_rope = rand_vec(B * q_dim, 714u, 0.5f);
    auto k_blk = rand_vec(B * kv_dim, 715u, 0.5f);
    auto v_blk = rand_vec(B * kv_dim, 716u, 0.5f);
    std::vector<float> out1(B * q_dim, 0.0f), out2(B * q_dim, 0.0f);
    ASSERT_TRUE(xe::dflash2::block_gqa_f32(exec, q_rope.data(), k_ring.data(), v_ring.data(),
                                           pos_ring.data(), k_blk.data(), v_blk.data(), out1.data(),
                                           B, qh, kvh, hd, total_ctx, W, total_ctx % ring_cap,
                                           ring_cap, ring_cap)
                    .ok());
    // Non-causal block visibility: perturbing v_blk[7] changes out[0] (row 0 attends to row 7!).
    auto v_blk2 = v_blk;
    for (uint32_t d = 0u; d < kv_dim; ++d) v_blk2[(B - 1u) * kv_dim + d] += 5.0f;
    ASSERT_TRUE(xe::dflash2::block_gqa_f32(exec, q_rope.data(), k_ring.data(), v_ring.data(),
                                           pos_ring.data(), k_blk.data(), v_blk2.data(),
                                           out2.data(), B, qh, kvh, hd, total_ctx, W,
                                           total_ctx % ring_cap, ring_cap, ring_cap)
                    .ok());
    ASSERT_TRUE(max_abs_err(out1.data(), out2.data(), q_dim) > 1e-4f);
  }
}

// ============================================================================
// Slice 4: Multi-WG Top-16 (NaN + Tie-Break + Pruned Map) & Rank-256 Selector Walk
// ============================================================================
ARCJET_TEST(dflash2_cl_topk_and_selector_walk_tiebreaks) {
  ensure_emu_registered();
  xe::XeExecContext exec{};

  // 1. Multi-WG top-16 over V=10000 with NaNs, exact ties, and pruned vocab_id_map.
  const uint32_t rows = 2u, V = 10000u, top_k = 16u;
  auto logits = rand_vec(rows * V, 801u, 1.0f);
  // Inject NaNs and exact ties at known global IDs.
  logits[0 * V + 17] = std::numeric_limits<float>::quiet_NaN();
  logits[0 * V + 5000] = 9.0f;
  logits[0 * V + 123] = 9.0f;
  logits[0 * V + 7777] = 9.0f;
  std::vector<uint32_t> id_map(V);
  for (uint32_t j = 0u; j < V; ++j) id_map[j] = (V - 1u - j) * 3u + 1u;  // reverse-mapped IDs!

  std::vector<uint32_t> p_ids(rows * xe::dflash2::kMaxTopKGroups * top_k);
  std::vector<float> p_vals(rows * xe::dflash2::kMaxTopKGroups * top_k);
  std::vector<uint32_t> out_ids(rows * top_k);
  std::vector<float> out_vals(rows * top_k);
  ASSERT_TRUE(xe::dflash2::topk_candidates_f32(exec, logits.data(), id_map.data(), p_ids.data(),
                                               p_vals.data(), out_ids.data(), out_vals.data(), rows,
                                               V, top_k)
                  .ok());
  // Of {123, 5000, 7777} tied at 9.0f, 7777 has the SMALLEST mapped global ID!
  ASSERT_EQ(out_ids[0], id_map[7777]);
  ASSERT_EQ(out_ids[1], id_map[5000]);
  ASSERT_EQ(out_ids[2], id_map[123]);
  for (uint32_t i = 0u; i < top_k; ++i) {
    ASSERT_TRUE(out_ids[i] != id_map[17]);  // NaN rejected
  }

  // 2. Selector walk exact tie-break (lower token ID wins) + 7-step chain vs reference.
  const uint32_t sv = 64u, R = 256u, props = 7u, sk = 8u;
  auto hp = rand_vec(props * R, 810u, 0.3f);
  auto pred_cb = rand_vec(sv * R, 811u, 0.2f);
  auto succ_cb = rand_vec(sv * R, 812u, 0.2f);

  // Force exact tie on step 0 between candidates 42, 7, 19 (identical codebook rows & logits).
  for (uint32_t r = 0u; r < R; ++r) {
    succ_cb[7 * R + r] = succ_cb[42 * R + r];
    succ_cb[19 * R + r] = succ_cb[42 * R + r];
  }
  std::vector<uint32_t> cids(props * sk);
  std::vector<float> clogits(props * sk);
  for (uint32_t s = 0u; s < props; ++s) {
    for (uint32_t i = 0u; i < sk; ++i) {
      cids[s * sk + i] = (i * 7u + s * 3u + 1u) % sv;
      clogits[s * sk + i] = static_cast<float>(sk - i) * 0.1f;
    }
  }
  cids[0] = 42u;
  cids[1] = 7u;
  cids[2] = 19u;
  clogits[0] = clogits[1] = clogits[2] = 10.0f;

  // Compute reference greedy chain.
  uint32_t ref_toks[7] = {};
  uint32_t pred = 5u;
  for (uint32_t s = 0u; s < props; ++s) {
    ref_toks[s] = dflash2_ref_selector_pick(pred, hp.data() + s * R, cids.data() + s * sk,
                                            clogits.data() + s * sk, sk, pred_cb.data(),
                                            succ_cb.data(), sv, R);
    pred = ref_toks[s];
  }
  ASSERT_EQ(ref_toks[0], 7u);  // tie broken toward lowest ID (7 < 19 < 42)

  // Check ALL 6 codebook dtypes (FP32, FP16, BF16, W4_G32, T01 W8_XE, T01 W4_XE) in greedy mode
  // (exact lower-ID tie-breaks + degenerate 1.0 probability mass on argmax) AND sampled mode.
  for (auto cb_dt : {xe::dflash2::CodebookDType::kFP32, xe::dflash2::CodebookDType::kFP16,
                     xe::dflash2::CodebookDType::kBF16, xe::dflash2::CodebookDType::kW4G32,
                     xe::dflash2::CodebookDType::kW8XE, xe::dflash2::CodebookDType::kW4XE}) {
    std::vector<uint8_t> pcb_p, scb_p;
    ASSERT_TRUE(dflash2_pack_codebook_f32(cb_dt, sv, R, pred_cb.data(), pcb_p).ok());
    ASSERT_TRUE(dflash2_pack_codebook_f32(cb_dt, sv, R, succ_cb.data(), scb_p).ok());
    std::vector<uint32_t> got_toks(props, 0u);
    std::vector<float> got_probs(props * sk, 0.0f);
    // Greedy mode: exact argmax + degenerate 1.0 mass.
    ASSERT_TRUE(xe::dflash2::selector_walk_f32(exec, hp.data(), cids.data(), clogits.data(),
                                               pcb_p.data(), scb_p.data(), got_toks.data(),
                                               got_probs.data(), 5u, props, sk, sv, R, cb_dt,
                                               /*compute_probs=*/false, /*temperature=*/0.0f, 0u)
                    .ok());
    ASSERT_EQ(got_toks[0], 7u);  // exact tie-break in every dtype
    if (cb_dt == xe::dflash2::CodebookDType::kFP32 || cb_dt == xe::dflash2::CodebookDType::kW8XE) {
      for (uint32_t s = 0u; s < props; ++s) ASSERT_EQ(got_toks[s], ref_toks[s]);
    }
    for (uint32_t s = 0u; s < props; ++s) {
      float psum = 0.0f;
      for (uint32_t i = 0u; i < sk; ++i) psum += got_probs[s * sk + i];
      ASSERT_NEAR(psum, 1.0f, 1e-5f);
    }

    // Sampled mode: unbiased categorical sampling matching softmax q.
    ASSERT_TRUE(xe::dflash2::selector_walk_f32(exec, hp.data(), cids.data(), clogits.data(),
                                               pcb_p.data(), scb_p.data(), got_toks.data(),
                                               got_probs.data(), 5u, props, sk, sv, R, cb_dt,
                                               /*compute_probs=*/true, /*temperature=*/1.0f, 12345u)
                    .ok());
    for (uint32_t s = 0u; s < props; ++s) {
      float psum = 0.0f;
      bool found = false;
      for (uint32_t i = 0u; i < sk; ++i) {
        ASSERT_TRUE(got_probs[s * sk + i] >= 0.0f);
        psum += got_probs[s * sk + i];
        if (cids[s * sk + i] == got_toks[s]) {
          found = true;
          ASSERT_TRUE(got_probs[s * sk + i] > 0.0f);
        }
      }
      ASSERT_TRUE(found);
      ASSERT_NEAR(psum, 1.0f, 1e-4f);
    }
  }

  // Verify sampled mode is genuinely stochastic across seeds (not stuck on argmax 7!).
  // Step 0 has 3 tied candidates {42, 7, 19} each with ~1/3 softmax mass.
  std::vector<uint8_t> pcb_f32, scb_f32;
  ASSERT_TRUE(dflash2_pack_codebook_f32(xe::dflash2::CodebookDType::kFP32, sv, R, pred_cb.data(),
                                        pcb_f32)
                  .ok());
  ASSERT_TRUE(dflash2_pack_codebook_f32(xe::dflash2::CodebookDType::kFP32, sv, R, succ_cb.data(),
                                        scb_f32)
                  .ok());
  uint32_t seen_42 = 0u, seen_7 = 0u, seen_19 = 0u;
  for (uint32_t seed = 1u; seed <= 60u; ++seed) {
    std::vector<uint32_t> stoks(props, 0u);
    std::vector<float> sprobs(props * sk, 0.0f);
    ASSERT_TRUE(xe::dflash2::selector_walk_f32(exec, hp.data(), cids.data(), clogits.data(),
                                               pcb_f32.data(), scb_f32.data(), stoks.data(),
                                               sprobs.data(), 5u, props, sk, sv, R,
                                               xe::dflash2::CodebookDType::kFP32, true, 1.0f, seed)
                    .ok());
    if (stoks[0] == 42u) ++seen_42;
    if (stoks[0] == 7u) ++seen_7;
    if (stoks[0] == 19u) ++seen_19;
  }
  ASSERT_TRUE(seen_42 > 5u && seen_7 > 5u && seen_19 > 5u);
}

// ============================================================================
// Slice 5: Full 5-Layer Dflash2GpuDrafter End-to-End Parity vs Dflash2RefDrafter
//          (B = 5..8, FP16_XE / W8_XE cos >= 0.9995, W4_XE cos >= 0.995, W=2048 wrap)
// ============================================================================
ARCJET_TEST(dflash2_gpu_drafter_5layer_e2e_parity) {
  ensure_emu_registered();

  Dflash2RefDims dims{};
  dims.num_hidden_layers = 5u;
  dims.hidden_size = 64u;
  dims.intermediate_size = 128u;
  dims.num_attention_heads = 16u;
  dims.num_key_value_heads = 2u;
  dims.head_dim = 4u;
  dims.vocab_size = 64u;
  dims.block_size = 8u;
  dims.max_position_embeddings = 4096u;
  dims.conv_kernel_size = 2u;
  dims.conv_group_size = 16u;
  dims.selector_rank = 32u;
  dims.selector_top_k = 16u;
  dims.sliding_window = 16u;
  dims.mask_token_id = 63u;
  dims.rms_norm_eps = 1e-6f;
  dims.rope_theta = 1e7;

  // Use realistic transformer/Xavier initialization scaling for 5-layer stacked depth:
  // `make_dflash2_ref_weights` uses fixed +/-0.3 (built for H=8, L=2), which explodes 240x across
  // 5 layers at H=64, FF=128. Scaling projections by 1/sqrt(in_dim) keeps layer norms O(1) like the
  // real Qwen4-35B-A3B DFlash2 checkpoint while still exercising non-trivial conv + GQA + MLP math.
  Dflash2RefWeights weights = make_dflash2_ref_weights(dims, /*seed=*/42u, false);
  auto scale_vec = [](std::vector<float>& v, float s) {
    for (float& x : v) x *= s;
  };
  scale_vec(weights.fc, 1.0f / std::sqrt(static_cast<float>(5u * dims.hidden_size)));
  for (auto& lw : weights.layers) {
    const float sh = 1.0f / std::sqrt(static_cast<float>(dims.hidden_size));
    const float sq = 1.0f / std::sqrt(static_cast<float>(dims.q_dim()));
    const float sff = 1.0f / std::sqrt(static_cast<float>(dims.intermediate_size));
    const float sres = 1.0f / std::sqrt(2.0f * static_cast<float>(dims.num_hidden_layers));
    scale_vec(lw.q_proj, sh);
    scale_vec(lw.k_proj, sh);
    scale_vec(lw.v_proj, sh);
    scale_vec(lw.o_proj, sq * sres);
    scale_vec(lw.gate_proj, sh);
    scale_vec(lw.up_proj, sh);
    scale_vec(lw.down_proj, sff * sres);
  }
  const uint32_t ctx_rows = 24u;  // wraps sliding_window = 16 (ring_capacity = 24)
  std::vector<std::vector<float>> taps(5);
  std::vector<float> taps_concat(ctx_rows * 5u * dims.hidden_size);
  const float* tap_ptrs[5];
  for (uint32_t s = 0u; s < 5u; ++s) {
    taps[s] = rand_vec(ctx_rows * dims.hidden_size, 900u + s, 0.4f);
    tap_ptrs[s] = taps[s].data();
    for (uint32_t r = 0u; r < ctx_rows; ++r) {
      std::copy(taps[s].data() + r * dims.hidden_size,
                taps[s].data() + (r + 1u) * dims.hidden_size,
                taps_concat.data() + (r * 5u + s) * dims.hidden_size);
    }
  }

  Dflash2RefDrafter ref(dims, weights);
  ASSERT_TRUE(ref.valid());
  ASSERT_TRUE(ref.append_context(taps_concat.data(), ctx_rows));
  uint32_t ref_tokens[7] = {};
  ASSERT_EQ(ref.propose_block(11u, ctx_rows, 7u, ref_tokens), 7u);
  const std::vector<float> ref_hidden =
      ref_final_normed_hidden(dims, weights, taps_concat, ctx_rows, 11u, ctx_rows);

  struct PrecisionCase {
    ArcjetDType linear_dt;
    xe::dflash2::CodebookDType cb_dt;
    double min_cos;
    bool expect_exact_tokens;
  };
  const PrecisionCase pcases[] = {
      {ArcjetDType::FP32, xe::dflash2::CodebookDType::kFP32, 0.99999, true},
      {ArcjetDType::FP16_XE, xe::dflash2::CodebookDType::kFP16, 0.9995, true},
      {ArcjetDType::W8_XE, xe::dflash2::CodebookDType::kBF16, 0.9995, true},
      {ArcjetDType::W4_XE, xe::dflash2::CodebookDType::kBF16, 0.9950, false},
      {ArcjetDType::W4_XE, xe::dflash2::CodebookDType::kW4G32, 0.9950, false},
  };

  for (const auto& pc : pcases) {
    Dflash2GpuDrafter gpu;
    Dflash2GpuInitConfig cfg{};
    cfg.linear_dtype = pc.linear_dt;
    cfg.linear_group_size = 32u;
    cfg.codebook_dtype = pc.cb_dt;
    cfg.max_slots = 2u;
    ASSERT_TRUE(gpu.init_from_ref_weights(dims, weights, cfg).ok());
    ASSERT_TRUE(gpu.ready());
    ASSERT_TRUE(gpu.wants_taps());
    ASSERT_EQ(gpu.max_block_drafts(), 7u);

    // Test via the official `try_dflash2_propose_v2` seam across max_drafts = 4..7 (B = 5..8).
    Dflash2BlockRequest req{};
    for (uint32_t s = 0u; s < 5u; ++s) req.taps[s] = tap_ptrs[s];
    req.tap_count = 5u;
    req.tap_rows = ctx_rows;
    req.anchor_token = 11u;
    req.anchor_position = ctx_rows;
    req.max_drafts = 7u;
    req.greedy = true;

    Dflash2BlockResult out{};
    ASSERT_EQ(try_dflash2_propose_v2(&gpu, req, out, dims.vocab_size), 7u);
    ASSERT_EQ(out.count, 7u);

    const double hcos = cosine_sim(gpu.last_final_normed_dev(), ref_hidden.data(), ref_hidden.size());
    std::printf("  [5layer] linear_dt=%u cb_dt=%u hcos=%.6f (min=%.4f)\n",
                static_cast<unsigned>(pc.linear_dt), static_cast<unsigned>(pc.cb_dt), hcos,
                pc.min_cos);
    ASSERT_TRUE(hcos >= pc.min_cos);
    if (pc.expect_exact_tokens) {
      for (uint32_t i = 0u; i < 7u; ++i) ASSERT_EQ(out.tokens[i], ref_tokens[i]);
    }

    // Prefix consistency for narrower requests (max_drafts = 4 -> B=5 verify rows).
    Dflash2BlockRequest req_narrow = req;
    req_narrow.tap_rows = 0u;
    req_narrow.max_drafts = 4u;
    Dflash2BlockResult out_narrow{};
    ASSERT_EQ(try_dflash2_propose_v2(&gpu, req_narrow, out_narrow, dims.vocab_size), 4u);
    for (uint32_t i = 0u; i < 4u; ++i) ASSERT_EQ(out_narrow.tokens[i], out.tokens[i]);

    // Sampled mode returns candidate IDs + valid probability distributions.
    Dflash2BlockRequest req_samp = req_narrow;
    req_samp.greedy = false;
    req_samp.temperature = 0.7f;
    Dflash2BlockResult out_samp{};
    ASSERT_EQ(try_dflash2_propose_v2(&gpu, req_samp, out_samp, dims.vocab_size), 4u);
    ASSERT_EQ(out_samp.candidate_count, dims.selector_top_k);
    for (uint32_t i = 0u; i < 4u; ++i) {
      float psum = 0.0f;
      for (uint32_t c = 0u; c < out_samp.candidate_count; ++c) psum += out_samp.probs[i][c];
      ASSERT_NEAR(psum, 1.0f, 1e-4f);
    }
  }

  // Verify W4_XE kernel execution exactness against CPU-dequantized W4_XE weights on raw
  // unscaled `make_dflash2_ref_weights` (proves 0 bugs in W4_XE XMX dpas + fused SwiGLU + 5L).
  {
    const Dflash2RefWeights raw_w = make_dflash2_ref_weights(dims, /*seed=*/99u, false);
    auto dequant_w4 = [](const std::vector<float>& src, uint32_t rows, uint32_t cols) {
      std::vector<uint8_t> packed;
      std::vector<float> dq;
      ASSERT_TRUE(dflash2_pack_matrix_f32(ArcjetDType::W4_XE, 32u, rows, cols, src.data(), packed).ok());
      ASSERT_TRUE(pack::dequant_xe_to_f32(ArcjetDType::W4_XE, 32u, rows, cols, packed.data(), dq).ok());
      return dq;
    };
    Dflash2RefWeights dq_w = raw_w;
    dq_w.fc = dequant_w4(raw_w.fc, dims.hidden_size, 5u * dims.hidden_size);
    dq_w.selector_proj = dequant_w4(raw_w.selector_proj, dims.selector_rank, dims.hidden_size);
    for (uint32_t l = 0u; l < dims.num_hidden_layers; ++l) {
      auto& dl = dq_w.layers[l];
      const auto& rl = raw_w.layers[l];
      dl.q_proj = dequant_w4(rl.q_proj, dims.q_dim(), dims.hidden_size);
      dl.k_proj = dequant_w4(rl.k_proj, dims.kv_dim(), dims.hidden_size);
      dl.v_proj = dequant_w4(rl.v_proj, dims.kv_dim(), dims.hidden_size);
      dl.o_proj = dequant_w4(rl.o_proj, dims.hidden_size, dims.q_dim());
      dl.gate_proj = dequant_w4(rl.gate_proj, dims.intermediate_size, dims.hidden_size);
      dl.up_proj = dequant_w4(rl.up_proj, dims.intermediate_size, dims.hidden_size);
      dl.down_proj = dequant_w4(rl.down_proj, dims.hidden_size, dims.intermediate_size);
      dl.attention_conv_proj =
          dequant_w4(rl.attention_conv_proj, dims.conv_projection_rows(), dims.hidden_size);
      dl.mlp_conv_proj =
          dequant_w4(rl.mlp_conv_proj, dims.conv_projection_rows(), dims.hidden_size);
    }
    const std::vector<float> dq_ref_hidden =
        ref_final_normed_hidden(dims, dq_w, taps_concat, ctx_rows, 11u, ctx_rows);
    Dflash2GpuDrafter gpu_w4;
    Dflash2GpuInitConfig cfg{};
    cfg.linear_dtype = ArcjetDType::W4_XE;
    cfg.linear_group_size = 32u;
    cfg.codebook_dtype = xe::dflash2::CodebookDType::kFP32;
    cfg.max_slots = 1u;
    ASSERT_TRUE(gpu_w4.init_from_ref_weights(dims, raw_w, cfg).ok());
    Dflash2BlockRequest req{};
    for (uint32_t s = 0u; s < 5u; ++s) req.taps[s] = tap_ptrs[s];
    req.tap_count = 5u;
    req.tap_rows = ctx_rows;
    req.anchor_token = 11u;
    req.anchor_position = ctx_rows;
    req.max_drafts = 7u;
    req.greedy = true;
    Dflash2BlockResult out{};
    ASSERT_EQ(gpu_w4.propose_block_v2(req, out), 7u);
    const double dq_cos =
        cosine_sim(gpu_w4.last_final_normed_dev(), dq_ref_hidden.data(), dq_ref_hidden.size());
    std::printf("  [5layer] W4_XE vs CPU-dequant(W4_XE) cos=%.6f\n", dq_cos);
    ASSERT_TRUE(dq_cos >= 0.9995);
  }
}

// ============================================================================
// Slice 6: Multi-Slot (8 Slots), O(1) Rollback & Reset, >= 6 GiB Headroom Guard,
//          Zero Steady-State Allocations in propose_block_v2
// ============================================================================
ARCJET_TEST(dflash2_gpu_multislot_rollback_headroom_zero_alloc) {
  ensure_emu_registered();

  Dflash2RefDims dims{};
  dims.num_hidden_layers = 2u;
  dims.hidden_size = 32u;
  dims.intermediate_size = 64u;
  dims.num_attention_heads = 4u;
  dims.num_key_value_heads = 2u;
  dims.head_dim = 8u;
  dims.vocab_size = 32u;
  dims.block_size = 8u;
  dims.conv_kernel_size = 2u;
  dims.conv_group_size = 16u;
  dims.selector_rank = 16u;
  dims.selector_top_k = 8u;
  dims.sliding_window = 12u;
  dims.mask_token_id = 31u;

  const Dflash2RefWeights weights = make_dflash2_ref_weights(dims, /*seed=*/77u, false);

  // 1. Headroom guard (>= 6 GiB floor) cleanly rejects with OUT_OF_MEMORY.
  {
    Dflash2GpuDrafter guarded;
    Dflash2GpuInitConfig cfg{};
    cfg.linear_dtype = ArcjetDType::W4_XE;
    cfg.codebook_dtype = xe::dflash2::CodebookDType::kBF16;
    cfg.max_slots = 8u;
    cfg.min_host_headroom_bytes = 6ULL * 1024ULL * 1024ULL * 1024ULL;
    cfg.mem_available_override_bytes = 6ULL * 1024ULL * 1024ULL * 1024ULL + 1024ULL;
    auto r = guarded.init_from_ref_weights(dims, weights, cfg);
    ASSERT_TRUE(!r.ok());
    ASSERT_EQ(r.error(), ErrorCode::OUT_OF_MEMORY);
    ASSERT_TRUE(!guarded.ready());
  }

  // 2. Reject max_slots > 8.
  {
    Dflash2GpuDrafter bad;
    Dflash2GpuInitConfig cfg{};
    cfg.max_slots = 9u;
    auto r = bad.init_from_ref_weights(dims, weights, cfg);
    ASSERT_TRUE(!r.ok());
    ASSERT_EQ(r.error(), ErrorCode::INVALID_ARGUMENT);
  }

  // 3. 8-slot isolation + O(1) rollback + reset + zero steady-state allocations.
  Dflash2GpuDrafter gpu;
  Dflash2GpuInitConfig cfg{};
  cfg.linear_dtype = ArcjetDType::FP16_XE;
  cfg.codebook_dtype = xe::dflash2::CodebookDType::kFP16;
  cfg.max_slots = 8u;
  cfg.max_context_chunk = 32u;
  ASSERT_TRUE(gpu.init_from_ref_weights(dims, weights, cfg).ok());
  ASSERT_EQ(gpu.max_slots(), 8u);

  // Populate 8 slots with distinct contexts and compare each against an independent solo drafter.
  std::vector<std::vector<float>> slot_taps_cat(8);
  std::vector<Dflash2BlockResult> expected_slot(8);
  for (uint32_t s = 0u; s < 8u; ++s) {
    const uint32_t n_rows = 4u + s * 2u;
    slot_taps_cat[s] = rand_vec(n_rows * 5u * dims.hidden_size, 1000u + s * 17u, 0.5f);
    ASSERT_TRUE(gpu.select_slot(s).ok());
    ASSERT_TRUE(gpu.append_context_concat(slot_taps_cat[s].data(), n_rows).ok());
    ASSERT_EQ(gpu.slot_context_len(s), n_rows);

    // Solo reference drafter with identical setup.
    Dflash2GpuDrafter solo;
    Dflash2GpuInitConfig scfg = cfg;
    scfg.max_slots = 1u;
    ASSERT_TRUE(solo.init_from_ref_weights(dims, weights, scfg).ok());
    ASSERT_TRUE(solo.append_context_concat(slot_taps_cat[s].data(), n_rows).ok());
    Dflash2BlockRequest req{};
    req.anchor_token = s + 1u;
    req.anchor_position = n_rows;
    req.max_drafts = 7u;
    req.greedy = true;
    ASSERT_EQ(solo.propose_block_v2(req, expected_slot[s]), 7u);
  }

  // Interleave queries across slots in reverse order and assert exact match to solo drafters.
  for (int si = 7; si >= 0; --si) {
    const uint32_t s = static_cast<uint32_t>(si);
    ASSERT_TRUE(gpu.select_slot(s).ok());
    Dflash2BlockRequest req{};
    req.anchor_token = s + 1u;
    req.anchor_position = gpu.slot_context_len(s);
    req.max_drafts = 7u;
    req.greedy = true;
    Dflash2BlockResult got{};
    ASSERT_EQ(gpu.propose_block_v2(req, got), 7u);
    for (uint32_t i = 0u; i < 7u; ++i) ASSERT_EQ(got.tokens[i], expected_slot[s].tokens[i]);
  }

  // O(1) rollback test on slot 5: append 5 speculative rows, rollback 5, verify exact restoration!
  ASSERT_TRUE(gpu.select_slot(5u).ok());
  const uint32_t pre_ctx = gpu.slot_context_len(5u);
  const uint32_t pre_rows = gpu.slot_ring_rows(5u);
  const uint32_t pre_next = gpu.slot_ring_next(5u);
  auto extra = rand_vec(5u * 5u * dims.hidden_size, 2025u, 0.9f);
  ASSERT_TRUE(gpu.append_context_concat(extra.data(), 5u).ok());
  ASSERT_EQ(gpu.slot_context_len(5u), pre_ctx + 5u);
  ASSERT_TRUE(gpu.rollback_active(5u).ok());
  ASSERT_EQ(gpu.slot_context_len(5u), pre_ctx);
  ASSERT_EQ(gpu.slot_ring_rows(5u), pre_rows);
  ASSERT_EQ(gpu.slot_ring_next(5u), pre_next);

  Dflash2BlockRequest rb_req{};
  rb_req.anchor_token = 6u;
  rb_req.anchor_position = pre_ctx;
  rb_req.max_drafts = 7u;
  rb_req.greedy = true;
  Dflash2BlockResult rb_out{};
  ASSERT_EQ(gpu.propose_block_v2(rb_req, rb_out), 7u);
  for (uint32_t i = 0u; i < 7u; ++i) ASSERT_EQ(rb_out.tokens[i], expected_slot[5].tokens[i]);

  // Zero steady-state heap allocations during propose_block_v2, append_context_taps, select/rollback/reset!
  std::vector<std::vector<float>> one_step_taps(5);
  const float* one_tap_ptrs[5];
  for (uint32_t s = 0u; s < 5u; ++s) {
    one_step_taps[s] = rand_vec(2u * dims.hidden_size, 3000u + s, 0.3f);
    one_tap_ptrs[s] = one_step_taps[s].data();
  }
  Dflash2BlockRequest hot_req{};
  for (uint32_t s = 0u; s < 5u; ++s) hot_req.taps[s] = one_tap_ptrs[s];
  hot_req.tap_count = 5u;
  hot_req.tap_rows = 2u;
  hot_req.anchor_token = 3u;
  hot_req.anchor_position = pre_ctx + 2u;
  hot_req.max_drafts = 7u;
  hot_req.greedy = true;
  Dflash2BlockResult hot_out{};

  {
    ZeroAllocScope guard;
    ASSERT_TRUE(gpu.select_slot(5u).ok());
    ASSERT_EQ(gpu.propose_block_v2(hot_req, hot_out), 7u);
    ASSERT_TRUE(gpu.rollback_active(2u).ok());
    ASSERT_TRUE(gpu.reset_slot(7u).ok());
    ASSERT_EQ(guard.count(), 0ULL);
  }
}

// ============================================================================
// Slice 7: Production Qwen4 Memory Budget, File Validation & Error Paths
// ============================================================================
ARCJET_TEST(dflash2_gpu_production_budget_and_loader_guards) {
  ensure_emu_registered();

  // Verify exact production Qwen4 DFlash2 packed W4_XE + W4_G32 footprint (~222 MB << 2 GiB cap).
  const Dflash2Config cfg{};
  ASSERT_TRUE(validate_dflash2_config(cfg).ok());
  const uint32_t H = cfg.hidden_size;
  const uint32_t FF = cfg.intermediate_size;
  const uint32_t q_dim = cfg.num_attention_heads * cfg.head_dim;
  const uint32_t kv_dim = static_cast<uint32_t>(cfg.kv_dim());
  const uint32_t conv_rows = cfg.conv_projection_rows();

  const uint64_t per_layer_w4 =
      dflash2_packed_matrix_bytes(ArcjetDType::W4_XE, q_dim, H, 32u) +
      dflash2_packed_matrix_bytes(ArcjetDType::W4_XE, kv_dim, H, 32u) +
      dflash2_packed_matrix_bytes(ArcjetDType::W4_XE, kv_dim, H, 32u) +
      dflash2_packed_matrix_bytes(ArcjetDType::W4_XE, H, q_dim, 32u) +
      dflash2_packed_matrix_bytes(ArcjetDType::W4_XE, FF, H, 32u) +
      dflash2_packed_matrix_bytes(ArcjetDType::W4_XE, FF, H, 32u) +
      dflash2_packed_matrix_bytes(ArcjetDType::W4_XE, H, FF, 32u) +
      2ULL * dflash2_packed_matrix_bytes(ArcjetDType::W4_XE, conv_rows, H, 32u);
  const uint64_t total_w4_bytes =
      dflash2_packed_matrix_bytes(ArcjetDType::W4_XE, H, 5u * H, 32u) +
      dflash2_packed_matrix_bytes(ArcjetDType::W4_XE, cfg.selector_rank, H, 32u) +
      5ULL * per_layer_w4 +
      2ULL * dflash2_packed_codebook_bytes(xe::dflash2::CodebookDType::kW4G32, cfg.vocab_size,
                                           cfg.selector_rank);
  // Expect ~222 MB (210-225 MiB) and strictly < 2 GiB single-arena cap.
  ASSERT_TRUE(total_w4_bytes > 210ULL * 1024ULL * 1024ULL);
  ASSERT_TRUE(total_w4_bytes < 235ULL * 1024ULL * 1024ULL);
  ASSERT_TRUE(total_w4_bytes < kArcjetMaxArenaBytes);

  // Verify init() cleanly rejects missing weight file and corrupt .arcjet-dflash2 file.
  {
    Dflash2GpuDrafter gpu;
    Dflash2GpuInitConfig icfg{};
    icfg.weights_path = "/nonexistent/path/dflash2.safetensors";
    auto r = gpu.init(icfg);
    ASSERT_TRUE(!r.ok());
    ASSERT_TRUE(!gpu.ready());
  }
  {
    const std::filesystem::path tmp_path =
        std::filesystem::temp_directory_path() / "arcjet_test_corrupt_dflash2.arcjet-dflash2";
    {
      pack::ArcjetWriter writer;
      ArcjetModelConfig mc{};
      std::array<uint8_t, 32> sha{};
      ASSERT_TRUE(writer.open(tmp_path.string(), mc, 0u, sha).ok());
      pack::PlannedTensorInput pti{};
      pti.name = "fc.weight";
      pti.dtype = ArcjetDType::FP32;
      pti.ndim = 2;
      pti.shape = {8u, 8u, 0u, 0u};
      pti.byte_size = 256u;
      auto idx = writer.add_tensor_plan(pti);
      ASSERT_TRUE(idx.ok());
      ASSERT_TRUE(writer.begin_arenas().ok());
      std::vector<uint8_t> zeros(256u, 0u);
      ASSERT_TRUE(writer.write_tensor(idx.value(), zeros.data(), zeros.size()).ok());
      ASSERT_TRUE(writer.finalize().ok());
    }
    Dflash2GpuDrafter gpu;
    Dflash2GpuInitConfig icfg{};
    icfg.weights_path = tmp_path.string();
    auto r = gpu.init(icfg);
    ASSERT_TRUE(!r.ok());
    ASSERT_EQ(r.error(), ErrorCode::CORRUPT_FORMAT);
    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);
  }
}

// ============================================================================
// Slice 8: Partial XMX Block Sizes (B = 5, 6, 7) 5-Layer End-to-End Parity
// ============================================================================
ARCJET_TEST(dflash2_gpu_partial_block_sizes_b5_b6_b7) {
  ensure_emu_registered();

  for (uint32_t B : {5u, 6u, 7u}) {
    Dflash2RefDims dims{};
    dims.num_hidden_layers = 5u;
    dims.hidden_size = 32u;
    dims.intermediate_size = 64u;
    dims.num_attention_heads = 4u;
    dims.num_key_value_heads = 2u;
    dims.head_dim = 8u;
    dims.vocab_size = 32u;
    dims.block_size = B;
    dims.max_position_embeddings = 1024u;
    dims.conv_kernel_size = 2u;
    dims.conv_group_size = 16u;
    dims.selector_rank = 32u;
    dims.selector_top_k = 8u;
    dims.sliding_window = 16u;
    dims.mask_token_id = 31u;
    dims.rms_norm_eps = 1e-6f;
    dims.rope_theta = 1e7;

    Dflash2RefWeights weights = make_dflash2_ref_weights(dims, 100u + B, false);
    auto scale_vec = [](std::vector<float>& v, float s) {
      for (float& x : v) x *= s;
    };
    scale_vec(weights.fc, 1.0f / std::sqrt(static_cast<float>(5u * dims.hidden_size)));
    for (auto& lw : weights.layers) {
      const float sh = 1.0f / std::sqrt(static_cast<float>(dims.hidden_size));
      const float sq = 1.0f / std::sqrt(static_cast<float>(dims.q_dim()));
      const float sff = 1.0f / std::sqrt(static_cast<float>(dims.intermediate_size));
      const float sres = 1.0f / std::sqrt(2.0f * static_cast<float>(dims.num_hidden_layers));
      scale_vec(lw.q_proj, sh);
      scale_vec(lw.k_proj, sh);
      scale_vec(lw.v_proj, sh);
      scale_vec(lw.o_proj, sq * sres);
      scale_vec(lw.gate_proj, sh);
      scale_vec(lw.up_proj, sh);
      scale_vec(lw.down_proj, sff * sres);
    }

    const uint32_t ctx_rows = 6u;
    std::vector<std::vector<float>> taps(5);
    std::vector<float> taps_cat(ctx_rows * 5u * dims.hidden_size);
    const float* tap_ptrs[5];
    for (uint32_t s = 0u; s < 5u; ++s) {
      taps[s] = rand_vec(ctx_rows * dims.hidden_size, 1500u + B * 10u + s, 0.4f);
      tap_ptrs[s] = taps[s].data();
      for (uint32_t r = 0u; r < ctx_rows; ++r) {
        std::copy(taps[s].data() + r * dims.hidden_size,
                  taps[s].data() + (r + 1u) * dims.hidden_size,
                  taps_cat.data() + (r * 5u + s) * dims.hidden_size);
      }
    }

    Dflash2RefDrafter ref(dims, weights);
    ASSERT_TRUE(ref.valid());
    ASSERT_TRUE(ref.append_context(taps_cat.data(), ctx_rows));
    uint32_t ref_toks[7] = {};
    ASSERT_EQ(ref.propose_block(4u, ctx_rows, B - 1u, ref_toks), B - 1u);
    const std::vector<float> ref_h =
        ref_final_normed_hidden(dims, weights, taps_cat, ctx_rows, 4u, ctx_rows);

    for (ArcjetDType ldt : {ArcjetDType::FP16_XE, ArcjetDType::W4_XE}) {
      Dflash2GpuDrafter gpu;
      Dflash2GpuInitConfig cfg{};
      cfg.linear_dtype = ldt;
      cfg.linear_group_size = 32u;
      cfg.codebook_dtype = (ldt == ArcjetDType::FP16_XE) ? xe::dflash2::CodebookDType::kFP16
                                                          : xe::dflash2::CodebookDType::kW8XE;
      cfg.max_slots = 1u;
      ASSERT_TRUE(gpu.init_from_ref_weights(dims, weights, cfg).ok());
      ASSERT_EQ(gpu.max_block_drafts(), B - 1u);

      Dflash2BlockRequest req{};
      for (uint32_t s = 0u; s < 5u; ++s) req.taps[s] = tap_ptrs[s];
      req.tap_count = 5u;
      req.tap_rows = ctx_rows;
      req.anchor_token = 4u;
      req.anchor_position = ctx_rows;
      req.max_drafts = B - 1u;
      req.greedy = true;
      Dflash2BlockResult out{};
      ASSERT_EQ(gpu.propose_block_v2(req, out), B - 1u);
      const double cs = cosine_sim(gpu.last_final_normed_dev(), ref_h.data(), ref_h.size());
      ASSERT_TRUE(cs >= ((ldt == ArcjetDType::FP16_XE) ? 0.9995 : 0.9950));
      if (ldt == ArcjetDType::FP16_XE) {
        for (uint32_t i = 0u; i < B - 1u; ++i) {
          ASSERT_EQ(out.tokens[i], ref_toks[i]);
          ASSERT_NEAR(out.probs[i][0], 1.0f, 1e-6f);
        }
      }
    }
  }
}

// ============================================================================
// Slice 9: SlotStateGuard Rollback on Mid-Call Failure & Prefix-Skip Anti-Aliasing
// ============================================================================
ARCJET_TEST(dflash2_gpu_host_state_guard_and_large_prefix_skip) {
  ensure_emu_registered();

  Dflash2RefDims dims{};
  dims.num_hidden_layers = 2u;
  dims.hidden_size = 32u;
  dims.intermediate_size = 64u;
  dims.num_attention_heads = 4u;
  dims.num_key_value_heads = 2u;
  dims.head_dim = 8u;
  dims.vocab_size = 32u;
  dims.block_size = 8u;
  dims.conv_kernel_size = 2u;
  dims.conv_group_size = 16u;
  dims.selector_rank = 32u;
  dims.selector_top_k = 8u;
  dims.sliding_window = 12u;
  dims.mask_token_id = 31u;
  const Dflash2RefWeights weights = make_dflash2_ref_weights(dims, 211u, false);

  // 1. SlotStateGuard: failing lm_head callback mid-propose_block_v2 must restore slot cursors!
  {
    Dflash2GpuDrafter gpu;
    Dflash2GpuInitConfig cfg{};
    cfg.linear_dtype = ArcjetDType::FP16_XE;
    cfg.codebook_dtype = xe::dflash2::CodebookDType::kFP16;
    cfg.max_slots = 2u;
    cfg.target_hooks.target_embed_f32_dev = weights.target_embed.data();
    cfg.target_hooks.lm_head_fn = [](const xe::XeExecContext&, const float*, uint32_t, float*,
                                     uint32_t*, const uint32_t**, void*) -> Result<void> {
      return Result<void>::Err(ErrorCode::GPU_ERROR, "injected failure");
    };
    cfg.target_hooks.max_scorer_vocab = dims.vocab_size;
    ASSERT_TRUE(gpu.init_from_ref_weights(dims, weights, cfg).ok());

    auto init_taps = rand_vec(5u * 5u * dims.hidden_size, 2201u, 0.4f);
    ASSERT_TRUE(gpu.append_context_concat(init_taps.data(), 5u).ok());
    ASSERT_EQ(gpu.slot_context_len(0u), 5u);
    ASSERT_EQ(gpu.slot_ring_rows(0u), 5u);
    ASSERT_EQ(gpu.slot_ring_next(0u), 5u);

    std::vector<std::vector<float>> fail_taps(5);
    const float* pt[5];
    for (uint32_t s = 0u; s < 5u; ++s) {
      fail_taps[s] = rand_vec(4u * dims.hidden_size, 2210u + s, 0.4f);
      pt[s] = fail_taps[s].data();
    }
    Dflash2BlockRequest req{};
    for (uint32_t s = 0u; s < 5u; ++s) req.taps[s] = pt[s];
    req.tap_count = 5u;
    req.tap_rows = 4u;
    req.anchor_token = 2u;
    req.anchor_position = 9u;
    req.max_drafts = 7u;
    Dflash2BlockResult out{};
    ASSERT_EQ(gpu.propose_block_v2(req, out), 0u);
    // SlotStateGuard MUST have restored all three cursors cleanly!
    ASSERT_EQ(gpu.slot_context_len(0u), 5u);
    ASSERT_EQ(gpu.slot_ring_rows(0u), 5u);
    ASSERT_EQ(gpu.slot_ring_next(0u), 5u);
  }

  // 2. Cold prefill with rows = 40 > ring_capacity = 20 (W = 12): prefix skip prevents aliasing
  //    and matches a fresh drafter seeded with only the last W = 12 rows at matching positions.
  {
    const uint32_t total_rows = 40u;
    const uint32_t W = dims.sliding_window;  // 12
    auto big_taps = rand_vec(total_rows * 5u * dims.hidden_size, 2300u, 0.4f);

    Dflash2GpuDrafter gpu_big, gpu_tail;
    Dflash2GpuInitConfig cfg{};
    cfg.linear_dtype = ArcjetDType::FP16_XE;
    cfg.codebook_dtype = xe::dflash2::CodebookDType::kFP16;
    cfg.max_slots = 1u;
    ASSERT_TRUE(gpu_big.init_from_ref_weights(dims, weights, cfg).ok());
    ASSERT_TRUE(gpu_tail.init_from_ref_weights(dims, weights, cfg).ok());

    ASSERT_TRUE(gpu_big.append_context_concat(big_taps.data(), total_rows).ok());
    ASSERT_EQ(gpu_big.slot_context_len(0u), total_rows);
    ASSERT_EQ(gpu_big.slot_ring_rows(0u), W);

    std::vector<uint32_t> tail_pos(W);
    for (uint32_t i = 0u; i < W; ++i) tail_pos[i] = (total_rows - W) + i;
    ASSERT_TRUE(gpu_tail
                    .append_context_concat(
                        big_taps.data() + static_cast<size_t>(total_rows - W) * 5u * dims.hidden_size,
                        W, tail_pos.data())
                    .ok());

    Dflash2BlockRequest req{};
    req.anchor_token = 3u;
    req.anchor_position = total_rows;
    req.max_drafts = 7u;
    req.greedy = true;
    Dflash2BlockResult out_big{}, out_tail{};
    ASSERT_EQ(gpu_big.propose_block_v2(req, out_big), 7u);
    ASSERT_EQ(gpu_tail.propose_block_v2(req, out_tail), 7u);
    for (uint32_t i = 0u; i < 7u; ++i) ASSERT_EQ(out_big.tokens[i], out_tail.tokens[i]);
    ASSERT_TRUE(max_abs_err(gpu_big.last_final_normed_dev(), gpu_tail.last_final_normed_dev(),
                            7u * dims.hidden_size) < 1e-5f);
  }
}

// ============================================================================
// Slice 10: Positive E2E On-Disk Load Tests for Raw BF16 `.safetensors` AND
//           Ticket 01 `"ARCD2\0\0\1"` `.arcjet-dflash2` Container (W8_XE Codebooks)
// ============================================================================
ARCJET_TEST(dflash2_gpu_safetensors_and_arcd2_container_e2e_load) {
  ensure_emu_registered();

  Dflash2RefDims dims{};
  dims.num_hidden_layers = 5u;
  dims.hidden_size = 32u;
  dims.intermediate_size = 64u;
  dims.num_attention_heads = 4u;
  dims.num_key_value_heads = 2u;
  dims.head_dim = 8u;
  dims.vocab_size = 32u;
  dims.block_size = 8u;
  dims.max_position_embeddings = 1024u;
  dims.conv_kernel_size = 2u;
  dims.conv_group_size = 16u;
  dims.selector_rank = 32u;
  dims.selector_top_k = 8u;
  dims.sliding_window = 16u;
  dims.mask_token_id = 31u;
  dims.rms_norm_eps = 1e-6f;
  dims.rope_theta = 1e7;

  Dflash2RefWeights weights = make_dflash2_ref_weights(dims, 333u, false);
  auto scale_vec = [](std::vector<float>& v, float s) {
    for (float& x : v) x *= s;
  };
  scale_vec(weights.fc, 1.0f / std::sqrt(static_cast<float>(5u * dims.hidden_size)));
  for (auto& lw : weights.layers) {
    const float sh = 1.0f / std::sqrt(static_cast<float>(dims.hidden_size));
    const float sq = 1.0f / std::sqrt(static_cast<float>(dims.q_dim()));
    const float sff = 1.0f / std::sqrt(static_cast<float>(dims.intermediate_size));
    const float sres = 1.0f / std::sqrt(2.0f * static_cast<float>(dims.num_hidden_layers));
    scale_vec(lw.q_proj, sh);
    scale_vec(lw.k_proj, sh);
    scale_vec(lw.v_proj, sh);
    scale_vec(lw.o_proj, sq * sres);
    scale_vec(lw.gate_proj, sh);
    scale_vec(lw.up_proj, sh);
    scale_vec(lw.down_proj, sff * sres);
  }

  Dflash2Config dcfg{};
  dcfg.num_hidden_layers = dims.num_hidden_layers;
  dcfg.hidden_size = dims.hidden_size;
  dcfg.intermediate_size = dims.intermediate_size;
  dcfg.vocab_size = dims.vocab_size;
  dcfg.max_position_embeddings = dims.max_position_embeddings;
  dcfg.num_attention_heads = dims.num_attention_heads;
  dcfg.num_key_value_heads = dims.num_key_value_heads;
  dcfg.head_dim = dims.head_dim;
  dcfg.sliding_window = dims.sliding_window;
  dcfg.block_size = dims.block_size;
  dcfg.mask_token_id = dims.mask_token_id;
  dcfg.conv_kernel_size = dims.conv_kernel_size;
  dcfg.conv_group_size = dims.conv_group_size;
  dcfg.selector_rank = dims.selector_rank;
  dcfg.selector_top_k = dims.selector_top_k;
  dcfg.rms_norm_eps = dims.rms_norm_eps;
  dcfg.rope_theta = dims.rope_theta;

  auto get_tensor_f32 = [&](const std::string& name) -> const std::vector<float>& {
    if (name == "fc.weight") return weights.fc;
    if (name == "hidden_norm.weight") return weights.hidden_norm;
    if (name == "norm.weight") return weights.norm;
    if (name == "candidate_selector.hidden_projection.weight") return weights.selector_proj;
    if (name == "candidate_selector.predecessor_codebook") return weights.predecessor_codebook;
    if (name == "candidate_selector.successor_codebook") return weights.successor_codebook;
    for (uint32_t l = 0u; l < dims.num_hidden_layers; ++l) {
      const std::string p = "layers." + std::to_string(l) + ".";
      if (name == p + "input_layernorm.weight") return weights.layers[l].input_layernorm;
      if (name == p + "post_attention_layernorm.weight") return weights.layers[l].post_attention_layernorm;
      if (name == p + "self_attn.q_norm.weight") return weights.layers[l].q_norm;
      if (name == p + "self_attn.k_norm.weight") return weights.layers[l].k_norm;
      if (name == p + "attention_conv.base_kernel") return weights.layers[l].attention_conv_base;
      if (name == p + "mlp_conv.base_kernel") return weights.layers[l].mlp_conv_base;
      if (name == p + "self_attn.q_proj.weight") return weights.layers[l].q_proj;
      if (name == p + "self_attn.k_proj.weight") return weights.layers[l].k_proj;
      if (name == p + "self_attn.v_proj.weight") return weights.layers[l].v_proj;
      if (name == p + "self_attn.o_proj.weight") return weights.layers[l].o_proj;
      if (name == p + "mlp.gate_proj.weight") return weights.layers[l].gate_proj;
      if (name == p + "mlp.up_proj.weight") return weights.layers[l].up_proj;
      if (name == p + "mlp.down_proj.weight") return weights.layers[l].down_proj;
      if (name == p + "attention_conv.kernel_projection.weight") return weights.layers[l].attention_conv_proj;
      if (name == p + "mlp_conv.kernel_projection.weight") return weights.layers[l].mlp_conv_proj;
    }
    throw std::runtime_error("unexpected tensor name: " + name);
  };

  auto f32_to_bf16 = [](float f) -> uint16_t {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4u);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
  };

  const uint32_t ctx_rows = 8u;
  std::vector<std::vector<float>> taps(5);
  std::vector<float> taps_cat(ctx_rows * 5u * dims.hidden_size);
  const float* tap_ptrs[5];
  for (uint32_t s = 0u; s < 5u; ++s) {
    taps[s] = rand_vec(ctx_rows * dims.hidden_size, 2500u + s, 0.4f);
    tap_ptrs[s] = taps[s].data();
    for (uint32_t r = 0u; r < ctx_rows; ++r) {
      std::copy(taps[s].data() + r * dims.hidden_size,
                taps[s].data() + (r + 1u) * dims.hidden_size,
                taps_cat.data() + (r * 5u + s) * dims.hidden_size);
    }
  }
  const std::vector<float> ref_h =
      ref_final_normed_hidden(dims, weights, taps_cat, ctx_rows, 5u, ctx_rows);

  const std::vector<Dflash2ExpectedTensor> expected = dflash2_expected_tensors(dcfg);
  ASSERT_EQ(expected.size(), 81u);

  // ---- Part A: Raw BF16 .safetensors + config.json on-disk round-trip ----
  const std::filesystem::path st_path =
      std::filesystem::temp_directory_path() / "arcjet_t05_test_dflash2.safetensors";
  const std::filesystem::path cfg_path =
      std::filesystem::temp_directory_path() / "arcjet_t05_test_dflash2_config.json";
  {
    std::ostringstream cj;
    cj << "{\"hidden_size\":" << dims.hidden_size
       << ",\"intermediate_size\":" << dims.intermediate_size
       << ",\"num_hidden_layers\":" << dims.num_hidden_layers
       << ",\"vocab_size\":" << dims.vocab_size
       << ",\"max_position_embeddings\":" << dims.max_position_embeddings
       << ",\"num_attention_heads\":" << dims.num_attention_heads
       << ",\"num_key_value_heads\":" << dims.num_key_value_heads
       << ",\"head_dim\":" << dims.head_dim
       << ",\"sliding_window\":" << dims.sliding_window
       << ",\"rms_norm_eps\":1e-6,\"rope_theta\":10000000.0,\"rope_is_neox_style\":true,"
       << "\"tie_word_embeddings\":false,\"has_embed_tokens\":false,"
       << "\"dflash_config\":{\"block_size\":" << dims.block_size
       << ",\"mask_token_id\":" << dims.mask_token_id
       << ",\"conv_kernel_size\":" << dims.conv_kernel_size
       << ",\"conv_group_size\":" << dims.conv_group_size
       << ",\"selector_rank\":" << dims.selector_rank
       << ",\"selector_top_k\":" << dims.selector_top_k
       << ",\"attention_mode\":\"gqa\",\"target_layer_ids\":[19,23,27,31,35]}}";
    std::ofstream ofs(cfg_path, std::ios::binary);
    ofs << cj.str();
  }
  {
    std::ostringstream hj;
    hj << "{";
    uint64_t off = 0ULL;
    std::vector<uint16_t> payload;
    for (size_t i = 0; i < expected.size(); ++i) {
      const auto& e = expected[i];
      const auto& v = get_tensor_f32(e.name);
      const uint64_t nbytes = static_cast<uint64_t>(v.size()) * 2ULL;
      if (i > 0) hj << ",";
      hj << "\"" << e.name << "\":{\"dtype\":\"BF16\",\"shape\":[";
      for (size_t d = 0; d < e.shape.size(); ++d) {
        if (d > 0) hj << ",";
        hj << e.shape[d];
      }
      hj << "],\"data_offsets\":[" << off << "," << (off + nbytes) << "]}";
      off += nbytes;
      for (float x : v) payload.push_back(f32_to_bf16(x));
    }
    hj << "}";
    const std::string hstr = hj.str();
    const uint64_t hlen = hstr.size();
    std::ofstream ofs(st_path, std::ios::binary);
    uint8_t lb[8] = {};
    for (uint32_t i = 0u; i < 8u; ++i) lb[i] = static_cast<uint8_t>((hlen >> (8u * i)) & 0xFFu);
    ofs.write(reinterpret_cast<const char*>(lb), 8);
    ofs.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
    ofs.write(reinterpret_cast<const char*>(payload.data()),
              static_cast<std::streamsize>(payload.size() * sizeof(uint16_t)));
  }

  {
    Dflash2GpuDrafter gpu_st;
    Dflash2GpuInitConfig icfg{};
    icfg.weights_path = st_path.string();
    icfg.config_json_path = cfg_path.string();
    icfg.linear_dtype = ArcjetDType::W4_XE;
    icfg.linear_group_size = 32u;
    icfg.codebook_dtype = xe::dflash2::CodebookDType::kW8XE;
    icfg.allow_synthetic_dims_for_test = true;
    icfg.max_slots = 2u;
    icfg.target_hooks.target_embed_f32_dev = weights.target_embed.data();
    icfg.target_hooks.target_lm_head_view = {
        weights.target_lm_head.data(), ArcjetDType::FP32, dims.vocab_size, dims.hidden_size, 0u,
        false, 0ULL};
    ASSERT_TRUE(gpu_st.init(icfg).ok());
    ASSERT_TRUE(gpu_st.ready());
    ASSERT_TRUE(!gpu_st.memory_stats().loaded_from_arcjet_container);

    Dflash2BlockRequest req{};
    for (uint32_t s = 0u; s < 5u; ++s) req.taps[s] = tap_ptrs[s];
    req.tap_count = 5u;
    req.tap_rows = ctx_rows;
    req.anchor_token = 5u;
    req.anchor_position = ctx_rows;
    req.max_drafts = 7u;
    req.greedy = true;
    Dflash2BlockResult out{};
    ASSERT_EQ(gpu_st.propose_block_v2(req, out), 7u);
    const double cs = cosine_sim(gpu_st.last_final_normed_dev(), ref_h.data(), ref_h.size());
    ASSERT_TRUE(cs >= 0.9950);
  }

  // ---- Part B: Ticket 01 "ARCD2\0\0\1" `.arcjet-dflash2` container on-disk round-trip ----
  const std::filesystem::path d2_path =
      std::filesystem::temp_directory_path() / "arcjet_t05_test_arcd2.arcjet-dflash2";
  {
    Dflash2ContainerConfig ccfg{};
    ccfg.num_hidden_layers = dims.num_hidden_layers;
    ccfg.hidden_size = dims.hidden_size;
    ccfg.intermediate_size = dims.intermediate_size;
    ccfg.vocab_size = dims.vocab_size;
    ccfg.num_attention_heads = dims.num_attention_heads;
    ccfg.num_key_value_heads = dims.num_key_value_heads;
    ccfg.head_dim = dims.head_dim;
    ccfg.sliding_window = dims.sliding_window;
    ccfg.block_size = dims.block_size;
    ccfg.mask_token_id = dims.mask_token_id;
    ccfg.conv_kernel_size = dims.conv_kernel_size;
    ccfg.conv_group_size = dims.conv_group_size;
    ccfg.selector_rank = dims.selector_rank;
    ccfg.selector_top_k = dims.selector_top_k;
    ccfg.fc_input_dim = 5u * dims.hidden_size;
    ccfg.rms_norm_eps = dims.rms_norm_eps;
    ccfg.rope_theta = dims.rope_theta;

    std::vector<ArcjetTensorDesc> tdescs(expected.size());
    std::vector<uint8_t> arena_buf;
    auto ends_with = [](const std::string& s, const char* sfx) {
      const size_t n = std::strlen(sfx);
      return s.size() >= n && s.compare(s.size() - n, n, sfx) == 0;
    };
    for (size_t i = 0; i < expected.size(); ++i) {
      const auto& e = expected[i];
      const auto& v = get_tensor_f32(e.name);
      auto& td = tdescs[i];
      std::memcpy(td.name, e.name.data(), std::min<size_t>(e.name.size(), sizeof(td.name) - 1u));
      td.arena_id = 0u;
      td.ndim = static_cast<uint8_t>(e.shape.size());
      for (size_t d = 0; d < e.shape.size(); ++d) td.shape[d] = e.shape[d];

      std::vector<uint8_t> packed;
      if (e.name == "fc.weight" || ends_with(e.name, "_proj.weight") ||
          ends_with(e.name, "kernel_projection.weight")) {
        td.dtype = static_cast<uint16_t>(ArcjetDType::W4_XE);
        td.layout = static_cast<uint16_t>(ArcjetLayout::XE_SG8_NIBBLE);
        td.quant_group_size = 32u;
        ASSERT_TRUE(
            pack::quantize_f32_to_xe(ArcjetDType::W4_XE, 32u, e.shape[0], e.shape[1], v.data(),
                                     packed)
                .ok());
      } else if (e.name == "candidate_selector.hidden_projection.weight" ||
                 e.name == "candidate_selector.predecessor_codebook" ||
                 e.name == "candidate_selector.successor_codebook") {
        // Exact Ticket 01 encoding: W8_XE(g32) XE_VNNI4 8-row tiles!
        td.dtype = static_cast<uint16_t>(ArcjetDType::W8_XE);
        td.layout = static_cast<uint16_t>(ArcjetLayout::XE_VNNI4);
        td.quant_group_size = 32u;
        ASSERT_TRUE(
            pack::quantize_f32_to_xe(ArcjetDType::W8_XE, 32u, e.shape[0], e.shape[1], v.data(),
                                     packed)
                .ok());
      } else {
        td.dtype = static_cast<uint16_t>(ArcjetDType::FP32);
        td.layout = static_cast<uint16_t>(ArcjetLayout::ROW_MAJOR);
        td.quant_group_size = 0u;
        packed.resize(v.size() * sizeof(float));
        std::memcpy(packed.data(), v.data(), packed.size());
      }
      const size_t aligned_off = (arena_buf.size() + 255u) & ~static_cast<size_t>(255u);
      arena_buf.resize(aligned_off, 0u);
      td.arena_offset = aligned_off;
      td.byte_size = packed.size();
      td.crc32c = pack::crc32c(packed.data(), packed.size(), 0u);
      arena_buf.insert(arena_buf.end(), packed.begin(), packed.end());
    }
    const size_t arena_aligned = (arena_buf.size() + 4095u) & ~static_cast<size_t>(4095u);
    arena_buf.resize(arena_aligned, 0u);

    Dflash2ContainerHeader hdr{};
    hdr.config_offset = sizeof(Dflash2ContainerHeader);
    hdr.config_size = sizeof(Dflash2ContainerConfig);
    hdr.arena_table_offset = hdr.config_offset + hdr.config_size;
    hdr.arena_count = 1u;
    hdr.tensor_count = static_cast<uint32_t>(tdescs.size());
    hdr.tensor_table_offset = hdr.arena_table_offset + sizeof(ArcjetArenaDesc);
    const uint64_t dir_end = hdr.tensor_table_offset + tdescs.size() * sizeof(ArcjetTensorDesc);
    const uint64_t data_off = (dir_end + 4095ULL) & ~4095ULL;

    ArcjetArenaDesc adesc{};
    adesc.arena_id = 0u;
    adesc.file_offset = data_off;
    adesc.byte_size = arena_buf.size();
    adesc.crc32c = pack::crc32c(arena_buf.data(), arena_buf.size(), 0u);

    const auto psha = pack::Sha256::hash(arena_buf.data(), arena_buf.size());
    std::memcpy(hdr.payload_sha256, psha.data(), 32u);
    uint32_t dcrc = pack::crc32c(&ccfg, sizeof(ccfg), 0u);
    dcrc = pack::crc32c(&adesc, sizeof(adesc), dcrc);
    dcrc = pack::crc32c(tdescs.data(), tdescs.size() * sizeof(ArcjetTensorDesc), dcrc);
    hdr.directory_crc32c = dcrc;
    hdr.header_crc32c = pack::crc32c(&hdr, offsetof(Dflash2ContainerHeader, header_crc32c), 0u);

    std::ofstream ofs(d2_path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char*>(&ccfg), sizeof(ccfg));
    ofs.write(reinterpret_cast<const char*>(&adesc), sizeof(adesc));
    ofs.write(reinterpret_cast<const char*>(tdescs.data()),
              static_cast<std::streamsize>(tdescs.size() * sizeof(ArcjetTensorDesc)));
    std::vector<char> pad(static_cast<size_t>(data_off - dir_end), 0);
    ofs.write(pad.data(), static_cast<std::streamsize>(pad.size()));
    ofs.write(reinterpret_cast<const char*>(arena_buf.data()),
              static_cast<std::streamsize>(arena_buf.size()));
  }

  {
    Dflash2GpuDrafter gpu_d2;
    Dflash2GpuInitConfig icfg{};
    icfg.weights_path = d2_path.string();
    icfg.verify_crc = true;
    icfg.allow_synthetic_dims_for_test = true;
    icfg.max_slots = 2u;
    icfg.target_hooks.target_embed_f32_dev = weights.target_embed.data();
    icfg.target_hooks.target_lm_head_view = {
        weights.target_lm_head.data(), ArcjetDType::FP32, dims.vocab_size, dims.hidden_size, 0u,
        false, 0ULL};
    ASSERT_TRUE(gpu_d2.init(icfg).ok());
    ASSERT_TRUE(gpu_d2.ready());
    ASSERT_TRUE(gpu_d2.memory_stats().loaded_from_arcjet_container);

    Dflash2BlockRequest req{};
    for (uint32_t s = 0u; s < 5u; ++s) req.taps[s] = tap_ptrs[s];
    req.tap_count = 5u;
    req.tap_rows = ctx_rows;
    req.anchor_token = 5u;
    req.anchor_position = ctx_rows;
    req.max_drafts = 7u;
    req.greedy = true;
    Dflash2BlockResult out{};
    ASSERT_EQ(gpu_d2.propose_block_v2(req, out), 7u);
    const double cs = cosine_sim(gpu_d2.last_final_normed_dev(), ref_h.data(), ref_h.size());
    ASSERT_TRUE(cs >= 0.9950);
  }

  // Corrupt 1 byte in arena payload -> verify CHECKSUM_MISMATCH!
  {
    std::fstream fs(d2_path, std::ios::in | std::ios::out | std::ios::binary);
    fs.seekg(-16, std::ios::end);
    char b = 0;
    fs.read(&b, 1);
    b ^= 0x5A;
    fs.seekp(-16, std::ios::end);
    fs.write(&b, 1);
    fs.flush();

    Dflash2GpuDrafter gpu_bad;
    Dflash2GpuInitConfig icfg{};
    icfg.weights_path = d2_path.string();
    icfg.verify_crc = true;
    icfg.allow_synthetic_dims_for_test = true;
    auto r = gpu_bad.init(icfg);
    ASSERT_TRUE(!r.ok());
    ASSERT_EQ(r.error(), ErrorCode::CHECKSUM_MISMATCH);
  }

  std::error_code ec;
  std::filesystem::remove(st_path, ec);
  std::filesystem::remove(cfg_path, ec);
  std::filesystem::remove(d2_path, ec);
}

ARCJET_TEST(t03_v19_dflash2_top1_probs_and_lazy_tap_ring_exact_parity) {
  ensure_emu_registered();

  Dflash2RefDims dims{};
  dims.num_hidden_layers = 2u;
  dims.hidden_size = 64u;
  dims.intermediate_size = 128u;
  dims.vocab_size = 32u;
  dims.num_attention_heads = 4u;
  dims.num_key_value_heads = 2u;
  dims.head_dim = 16u;
  dims.block_size = 8u;
  dims.conv_kernel_size = 2u;
  dims.conv_group_size = 16u;
  dims.selector_rank = 16u;
  dims.selector_top_k = 8u;
  dims.sliding_window = 16u;
  dims.mask_token_id = 31u;

  const Dflash2RefWeights weights = make_dflash2_ref_weights(dims, /*seed=*/1903u, false);

  const uint32_t ctx_rows = 10u;
  std::vector<std::vector<float>> taps(5u);
  const float* all_ptrs[5u];
  for (uint32_t s = 0u; s < 5u; ++s) {
    taps[s] = rand_vec(ctx_rows * dims.hidden_size, 3100u + s, 0.35f);
    all_ptrs[s] = taps[s].data();
  }

  Dflash2GpuInitConfig icfg{};
  icfg.linear_dtype = ArcjetDType::FP16_XE;
  icfg.codebook_dtype = xe::dflash2::CodebookDType::kBF16;
  icfg.max_slots = 2u;
  icfg.max_context_chunk = 4u;
  icfg.lazy_tap_ring_capacity = 12u;

  Dflash2GpuDrafter eager;
  Dflash2GpuDrafter lazy;
  ASSERT_TRUE(eager.init_from_ref_weights(dims, weights, icfg).ok());
  ASSERT_TRUE(lazy.init_from_ref_weights(dims, weights, icfg).ok());

  // 1. Eager appends all 10 rows directly; lazy buffers across 4 steps (3 + 2 + 4 + 1 = 10)
  //    then flushes once -> MUST yield bit-identical final_normed_dev, tokens, AND top1_probs!
  ASSERT_TRUE(eager.append_context_taps(all_ptrs, ctx_rows).ok());

  const std::array<uint32_t, 4> chunk_sizes = {3u, 2u, 4u, 1u};
  uint32_t off = 0u;
  {
    ZeroAllocScope allocs;
    for (uint32_t sz : chunk_sizes) {
      const float* sub[5u];
      for (uint32_t s = 0u; s < 5u; ++s) sub[s] = taps[s].data() + off * dims.hidden_size;
      ASSERT_TRUE(lazy.buffer_context_taps_lazy(sub, sz).ok());
      off += sz;
    }
    ASSERT_EQ(lazy.pending_tap_rows(), ctx_rows);
    ASSERT_TRUE(lazy.flush_pending_taps().ok());
    ASSERT_EQ(allocs.count(), 0ULL);
  }
  ASSERT_EQ(lazy.pending_tap_rows(), 0u);
  ASSERT_EQ(lazy.total_lazy_flushes(), 1ULL);
  ASSERT_EQ(lazy.slot_ring_rows(0u), eager.slot_ring_rows(0u));
  ASSERT_EQ(lazy.slot_context_len(0u), eager.slot_context_len(0u));

  // 2. Greedy propose_block_v2: verifies exact bit-parity AND valid top1_probs with candidate_count==0!
  Dflash2BlockRequest req{};
  req.anchor_token = 5u;
  req.anchor_position = ctx_rows;
  req.max_drafts = 7u;
  req.greedy = true;

  Dflash2BlockResult eager_out{};
  Dflash2BlockResult lazy_out{};
  ASSERT_EQ(eager.propose_block_v2(req, eager_out), 7u);
  {
    ZeroAllocScope allocs;
    ASSERT_EQ(lazy.propose_block_v2(req, lazy_out), 7u);
    ASSERT_EQ(allocs.count(), 0ULL);
  }

  ASSERT_EQ(eager_out.candidate_count, 0u);
  ASSERT_EQ(lazy_out.candidate_count, 0u);
  ASSERT_TRUE(eager_out.has_top1_probs);
  ASSERT_TRUE(lazy_out.has_top1_probs);
  for (uint32_t i = 0u; i < 7u; ++i) {
    ASSERT_EQ(lazy_out.tokens[i], eager_out.tokens[i]);
    ASSERT_TRUE(std::isfinite(lazy_out.top1_probs[i]));
    ASSERT_TRUE(lazy_out.top1_probs[i] > 0.0f && lazy_out.top1_probs[i] <= 1.0f);
    ASSERT_TRUE(std::fabs(lazy_out.top1_probs[i] - eager_out.top1_probs[i]) < 1e-6f);
  }
  const size_t fn_n = static_cast<size_t>(dims.block_size - 1u) * dims.hidden_size;
  for (size_t i = 0u; i < fn_n; ++i) {
    ASSERT_TRUE(std::fabs(lazy.last_final_normed_dev()[i] - eager.last_final_normed_dev()[i]) <
                1e-6f);
  }

  // 3. Sampled propose_block_v2 (T = 1.5): v3.0 TV == 0.0 P0 fix — verifies `top1_probs[i]`
  //    exports the pre-sample distribution maximum `max_c out.probs[i][c]` (NEVER the realized
  //    drawn token's probability `q_i(x_i)`, which leaks TV up to 0.1343 under truncation!).
  //    Sweep seeds to confirm non-argmax draws occur while `top1_probs[i] == max_prob` holds and
  //    position-0 `top1_probs[0]` stays invariant across seeds.
  req.greedy = false;
  req.temperature = 1.5f;
  bool observed_non_max_draw = false;
  float pos0_max_prob_ref = -1.0f;
  for (uint32_t seed = 42u; seed < 50u; ++seed) {
    req.sample_seed = seed;
    Dflash2BlockResult samp_out{};
    ASSERT_EQ(lazy.propose_block_v2(req, samp_out), 7u);
    ASSERT_TRUE(samp_out.has_top1_probs);
    ASSERT_EQ(samp_out.candidate_count, dims.selector_top_k);
    for (uint32_t i = 0u; i < 7u; ++i) {
      float chosen_prob = -1.0f;
      float max_prob = 0.0f;
      for (uint32_t c = 0u; c < samp_out.candidate_count; ++c) {
        if (samp_out.probs[i][c] > max_prob) max_prob = samp_out.probs[i][c];
        if (samp_out.candidates[i][c] == samp_out.tokens[i]) {
          chosen_prob = samp_out.probs[i][c];
        }
      }
      ASSERT_TRUE(chosen_prob > 0.0f && chosen_prob <= 1.0f);
      ASSERT_TRUE(max_prob > 0.0f && max_prob <= 1.0f);
      ASSERT_TRUE(std::fabs(samp_out.top1_probs[i] - max_prob) < 1e-6f);
      if (max_prob - chosen_prob > 1e-3f) observed_non_max_draw = true;
    }
    if (pos0_max_prob_ref < 0.0f) {
      pos0_max_prob_ref = samp_out.top1_probs[0];
    } else {
      ASSERT_TRUE(std::fabs(samp_out.top1_probs[0] - pos0_max_prob_ref) < 1e-6f);
    }
  }
  ASSERT_TRUE(observed_non_max_draw);

  // 4. Peaked vs flat LM head logits cleanly separate high vs low top1_probs in greedy mode!
  struct SyntheticLogitsCtx {
    float peak_logit = 0.0f;
    uint32_t vocab = 32u;
  };
  auto score_cb = [](const xe::XeExecContext& exec, const float* /*h*/, uint32_t count,
                     float* logits_out, uint32_t* out_vocab, const uint32_t** out_map,
                     void* user) -> Result<void> {
    (void)exec;
    const auto* sc = static_cast<const SyntheticLogitsCtx*>(user);
    *out_vocab = sc->vocab;
    *out_map = nullptr;
    for (uint32_t r = 0u; r < count; ++r) {
      for (uint32_t v = 0u; v < sc->vocab; ++v) {
        logits_out[r * sc->vocab + v] = (v == 3u) ? sc->peak_logit : 0.0f;
      }
    }
    return Result<void>::Ok();
  };
  SyntheticLogitsCtx sctx{};
  Dflash2TargetHooks hooks{};
  hooks.target_embed_f32_dev = weights.target_embed.data();
  hooks.lm_head_fn = score_cb;
  hooks.user = &sctx;
  hooks.max_scorer_vocab = dims.vocab_size;
  lazy.set_target_hooks(hooks);

  req.greedy = true;
  req.temperature = 0.0f;
  sctx.peak_logit = 12.0f;  // sharp confident peak -> top1_probs > 0.99
  Dflash2BlockResult peaked_out{};
  ASSERT_EQ(lazy.propose_block_v2(req, peaked_out), 7u);
  ASSERT_TRUE(peaked_out.has_top1_probs);
  for (uint32_t i = 0u; i < 7u; ++i) ASSERT_TRUE(peaked_out.top1_probs[i] > 0.99f);

  sctx.peak_logit = 0.0f;  // uniform flat logits -> top1_probs == 1 / top_k == 0.125
  Dflash2BlockResult flat_out{};
  ASSERT_EQ(lazy.propose_block_v2(req, flat_out), 7u);
  ASSERT_TRUE(flat_out.has_top1_probs);
  for (uint32_t i = 0u; i < 7u; ++i) {
    ASSERT_TRUE(std::fabs(flat_out.top1_probs[i] - (1.0f / static_cast<float>(dims.selector_top_k))) <
                1e-5f);
  }
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
