#pragma once

// Fast OpenCL-C-as-C++ shim for the vision kernels (tests only).
//
// Same types and the same dpas arithmetic as tests/xe_seq/cl_xmx_cpu_shim.h, but
//   * kernels without subgroup operations run in a barrier-free parallel-for over work-items, and
//   * a dpas work-group (`subgroups` subgroups of 8 lanes, as in
//     cl_xmx::launch_nd3(gx, gy, 1, subgroups * 8, 8, ...)) is emulated without barriers: each subgroup runs
//     its 8 lane bodies once to record the dpas A operands of every lane, then runs them a second
//     time, where each dpas call is evaluated from the recorded A operands of all 8 lanes, the B
//     operand the kernel passes in and the accumulator the kernel passes in. Because the second
//     pass carries the real accumulator from call to call, nothing here needs to know how the
//     kernel chains its accumulators, and a B operand may itself be the result of an earlier
//     dpas (the attention probabilities).
// That makes the dpas path affordable at production shapes (hundreds of tokens, 27 blocks).
// test_vision_dpas_shapes' fast_shim_matches_repo_shim_bitwise checks that both emulations agree
// bit for bit on the same kernel text.

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

namespace cl_fast {

// ---- FP16 <-> FP32 (identical to cl_xmx_detail::f32_to_f16_rne / f16_to_f32_exact) -----------
inline float f16_to_f32(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  uint32_t out = 0;
  if (exp == 0) {
    if (mant == 0) {
      out = sign;
    } else {
      int e = -14;
      uint32_t m = mant;
      while ((m & 0x0400u) == 0u) {
        m <<= 1;
        --e;
      }
      out = sign | (static_cast<uint32_t>(e + 127) << 23) | ((m & 0x03FFu) << 13);
    }
  } else if (exp == 31) {
    out = sign | 0x7F800000u | (mant << 13);
  } else {
    out = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &out, sizeof(f));
  return f;
}

inline uint16_t f32_to_f16(float f) {
  uint32_t x;
  std::memcpy(&x, &f, sizeof(x));
  const uint32_t sign = (x >> 16) & 0x8000u;
  const uint32_t abs_x = x & 0x7FFFFFFFu;
  if (abs_x >= 0x7F800000u) return static_cast<uint16_t>(sign | ((abs_x > 0x7F800000u) ? 0x7E00u : 0x7C00u));
  if (abs_x < 0x33000000u) return static_cast<uint16_t>(sign);
  int exp = static_cast<int>((abs_x >> 23) & 0xFFu) - 127 + 15;
  const uint32_t mant = (abs_x & 0x007FFFFFu) | 0x00800000u;
  if (exp <= 0) {
    const int shift = 14 - exp;
    if (shift > 24) return static_cast<uint16_t>(sign);
    const uint32_t half_bit = 1u << (shift - 1);
    const uint32_t q = mant >> shift;
    const uint32_t rem = mant & ((1u << shift) - 1u);
    const uint32_t up = (rem > half_bit || (rem == half_bit && (q & 1u) != 0u)) ? 1u : 0u;
    return static_cast<uint16_t>(sign | (q + up));
  }
  const uint32_t q = (mant >> 13) & 0x3FFu;
  const uint32_t rem = mant & 0x1FFFu;
  const uint32_t up = (rem > 0x1000u || (rem == 0x1000u && (q & 1u) != 0u)) ? 1u : 0u;
  uint32_t h = (static_cast<uint32_t>(exp) << 10) + q + up;
  if (h >= 0x7C00u) h = 0x7C00u;
  return static_cast<uint16_t>(sign | h);
}

// 65536-entry table of f16_to_f32, filled from that function so the two agree by construction.
struct HalfTable {
  float v[65536];
  HalfTable() {
    for (uint32_t h = 0; h < 65536u; ++h) v[h] = f16_to_f32(static_cast<uint16_t>(h));
  }
};
inline const HalfTable& half_table() {
  static const HalfTable table;
  return table;
}

// ---- OpenCL scalar / vector types used by the kernels ----------------------------------------
struct half {
  uint16_t bits;
  half() = default;
  half(float f) : bits(f32_to_f16(f)) {}
  half(double d) : bits(f32_to_f16(static_cast<float>(d))) {}
  half(int i) : bits(f32_to_f16(static_cast<float>(i))) {}
  half(unsigned u) : bits(f32_to_f16(static_cast<float>(u))) {}
  operator float() const { return f16_to_f32(bits); }
};

struct uint8 {
  uint32_t s0, s1, s2, s3, s4, s5, s6, s7;
  uint8() = default;
  uint8(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t a4, uint32_t a5, uint32_t a6,
        uint32_t a7)
      : s0(a0), s1(a1), s2(a2), s3(a3), s4(a4), s5(a5), s6(a6), s7(a7) {}
};

struct int8 {
  int32_t s0, s1, s2, s3, s4, s5, s6, s7;
  int8() = default;
  int8(int32_t a0, int32_t a1, int32_t a2, int32_t a3, int32_t a4, int32_t a5, int32_t a6, int32_t a7)
      : s0(a0), s1(a1), s2(a2), s3(a3), s4(a4), s5(a5), s6(a6), s7(a7) {}
};

struct float8 {
  float s0, s1, s2, s3, s4, s5, s6, s7;
  float8() = default;
  explicit float8(float s) : s0(s), s1(s), s2(s), s3(s), s4(s), s5(s), s6(s), s7(s) {}
  float8(float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7)
      : s0(a0), s1(a1), s2(a2), s3(a3), s4(a4), s5(a5), s6(a6), s7(a7) {}
};

inline int8 as_int8(uint8 u) {
  int8 d;
  std::memcpy(&d, &u, sizeof(d));
  return d;
}

inline float8 operator+(float8 a, float8 b) {
  return float8(a.s0 + b.s0, a.s1 + b.s1, a.s2 + b.s2, a.s3 + b.s3, a.s4 + b.s4, a.s5 + b.s5,
                a.s6 + b.s6, a.s7 + b.s7);
}
inline float8 operator*(float8 a, float8 b) {
  return float8(a.s0 * b.s0, a.s1 * b.s1, a.s2 * b.s2, a.s3 * b.s3, a.s4 * b.s4, a.s5 * b.s5,
                a.s6 * b.s6, a.s7 * b.s7);
}

inline uint16_t as_ushort(half h) { return h.bits; }

inline float8 vload8(size_t off, const float* p) {
  p += off * 8;
  return float8(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]);
}

// ---- work-item identity ----------------------------------------------------------------------
struct Ids {
  uint32_t gx = 0, gy = 0, gz = 0, lid = 0, lsz = 1, sg_sz = 8;
};
inline thread_local Ids tl;

inline uint32_t get_group_id(int dim) { return dim == 0 ? tl.gx : (dim == 1 ? tl.gy : tl.gz); }
inline uint32_t get_global_id(int dim) {
  return dim == 0 ? tl.gx * tl.lsz + tl.lid : (dim == 1 ? tl.gy : tl.gz);
}
inline uint32_t get_local_id(int) { return tl.lid; }
inline uint32_t get_sub_group_id() { return tl.lid / tl.sg_sz; }
inline uint32_t get_sub_group_local_id() { return tl.lid % tl.sg_sz; }
inline uint32_t get_num_sub_groups() { return tl.lsz / tl.sg_sz; }

// Block reads: component i of lane L is p[i * subgroup size + L].
inline uint32_t intel_sub_group_block_read(const uint32_t* p) { return p[get_sub_group_local_id()]; }
inline uint8 intel_sub_group_block_read8(const uint32_t* p) {
  const uint32_t n = tl.sg_sz;
  p += get_sub_group_local_id();
  return uint8(p[0], p[n], p[2 * n], p[3 * n], p[4 * n], p[5 * n], p[6 * n], p[7 * n]);
}

// ---- subgroup state for the dpas launch ------------------------------------------------------
constexpr uint32_t kLanes = 8;

enum : int { kModeNone = 0, kModeRecord = 1, kModeReplay = 2 };

struct DpasCall {
  int32_t a[8];
};

struct SubgroupLog {
  std::vector<DpasCall> calls[kLanes];  // per lane, in call order
  // A operands of every call as floats, converted once for all lanes:
  //   av[(j * 64 + u * 8 + m) * 2 + {0,1}]  A of lane u, component m
  std::vector<float> av;
  size_t n = 0;
  void clear() {
    for (uint32_t l = 0; l < kLanes; ++l) calls[l].clear();
    av.clear();
    n = 0;
  }
};

inline thread_local SubgroupLog tl_log;
inline thread_local int tl_mode = kModeNone;
inline thread_local uint32_t tl_cursor = 0;

// Intel Xe SIMD8 XMX dpas.8x8x16 (FP16 x FP16 -> FP32). In record mode the operands are logged and
// acc comes back unchanged; in replay mode the call is evaluated from the logged A operands of all
// 8 lanes, the B operand of this lane and the accumulator the kernel passes in.
inline float8 intel_sub_group_f16_f16_matrix_mad_k16(int8 a, int8 b, float8 acc) {
  const uint32_t lane = get_sub_group_local_id();
  if (tl_mode == kModeRecord) {
    DpasCall call;
    call.a[0] = a.s0;
    call.a[1] = a.s1;
    call.a[2] = a.s2;
    call.a[3] = a.s3;
    call.a[4] = a.s4;
    call.a[5] = a.s5;
    call.a[6] = a.s6;
    call.a[7] = a.s7;
    tl_log.calls[lane].push_back(call);
    return acc;
  }
  if (tl_mode != kModeReplay) throw std::logic_error("cl_fast: dpas outside launch_subgroups");
  const size_t j = tl_cursor++;
  if (j >= tl_log.n) throw std::logic_error("cl_fast: dpas replay overrun");
  const DpasCall& self = tl_log.calls[lane][j];
  const int32_t avec[8] = {a.s0, a.s1, a.s2, a.s3, a.s4, a.s5, a.s6, a.s7};
  if (std::memcmp(self.a, avec, sizeof(avec)) != 0) {
    throw std::logic_error("cl_fast: dpas A operands differ between the record and the replay pass");
  }
  // The A operands of all 8 lanes come from memory and are the same in both passes. The B operand
  // is the one the kernel passes in right now: it may be the result of an earlier dpas (the
  // attention probabilities), which the record pass cannot see.
  const float* table = half_table().v;
  const int32_t bvec[8] = {b.s0, b.s1, b.s2, b.s3, b.s4, b.s5, b.s6, b.s7};
  float bf[16];
  for (uint32_t u = 0; u < 8u; ++u) {
    const uint32_t bw = static_cast<uint32_t>(bvec[u]);
    bf[u * 2u] = table[bw & 0xFFFFu];
    bf[u * 2u + 1u] = table[bw >> 16];
  }
  const float* av = tl_log.av.data() + j * 128u;
  float c[8] = {acc.s0, acc.s1, acc.s2, acc.s3, acc.s4, acc.s5, acc.s6, acc.s7};
  for (uint32_t m = 0; m < 8u; ++m) {
    for (uint32_t u = 0; u < 8u; ++u) {
      const float a0 = av[(u * 8u + m) * 2u];
      const float a1 = av[(u * 8u + m) * 2u + 1u];
      c[m] += a0 * bf[u * 2u] + a1 * bf[u * 2u + 1u];
    }
  }
  return float8(c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]);
}

// Convert the recorded operands of one subgroup to floats once, for all lanes.
inline void prepare_subgroup() {
  const size_t n = tl_log.calls[0].size();
  for (uint32_t l = 1; l < kLanes; ++l) {
    if (tl_log.calls[l].size() != n) throw std::logic_error("cl_fast: lanes disagree on dpas calls");
  }
  tl_log.n = n;
  tl_log.av.resize(n * 128u);
  const float* table = half_table().v;
  for (size_t j = 0; j < n; ++j) {
    for (uint32_t l = 0; l < kLanes; ++l) {
      const int32_t* a = tl_log.calls[l][j].a;
      for (uint32_t i = 0; i < 8u; ++i) {
        const uint32_t aw = static_cast<uint32_t>(a[i]);
        float* da = tl_log.av.data() + (j * 64u + l * 8u + i) * 2u;
        da[0] = table[aw & 0xFFFFu];
        da[1] = table[aw >> 16];
      }
    }
  }
}

// ---- launches ---------------------------------------------------------------------------------
// Independent work-items: (gz, gy, gx * lsz) of them, split over `threads` threads, no barriers.
template <class F>
void launch_flat(uint32_t gx, uint32_t gy, uint32_t gz, uint32_t lsz, uint32_t threads, F&& body) {
  const size_t per = static_cast<size_t>(gx) * lsz;
  const size_t total = static_cast<size_t>(gz) * gy * per;
  if (total == 0) return;
  const auto run = [&](size_t begin, size_t end) {
    for (size_t i = begin; i < end; ++i) {
      const size_t z = i / (static_cast<size_t>(gy) * per);
      const size_t rem = i % (static_cast<size_t>(gy) * per);
      const size_t y = rem / per;
      const size_t x = rem % per;
      tl.gz = static_cast<uint32_t>(z);
      tl.gy = static_cast<uint32_t>(y);
      tl.gx = static_cast<uint32_t>(x / lsz);
      tl.lid = static_cast<uint32_t>(x % lsz);
      tl.lsz = lsz;
      body();
    }
  };
  const size_t t = threads <= 1 ? 1 : (total < threads ? total : threads);
  if (t <= 1) {
    run(0, total);
    return;
  }
  const size_t chunk = (total + t - 1) / t;
  std::vector<std::thread> pool;
  for (size_t k = 1; k < t; ++k) {
    const size_t b = k * chunk;
    if (b >= total) break;
    pool.emplace_back(run, b, total < b + chunk ? total : b + chunk);
  }
  run(0, total < chunk ? total : chunk);
  for (std::thread& th : pool) th.join();
}

// dpas kernels: work-groups of `subgroups` subgroups of 8 lanes, group(0) = x, group(1) = y.
// Each subgroup is recorded and replayed on one thread; work-groups are handed out through an
// atomic counter to `threads` threads.
template <class F>
void launch_subgroups(uint32_t gx, uint32_t gy, uint32_t subgroups, uint32_t threads, F&& body) {
  const size_t groups = static_cast<size_t>(gx) * gy;
  if (groups == 0) return;
  std::atomic<size_t> next{0};
  const auto work = [&] {
    SubgroupLog& log = tl_log;
    for (;;) {
      const size_t g = next.fetch_add(1u, std::memory_order_relaxed);
      if (g >= groups) break;
      tl.gx = static_cast<uint32_t>(g % gx);
      tl.gy = static_cast<uint32_t>(g / gx);
      tl.gz = 0;
      tl.lsz = kLanes * subgroups;
      tl.sg_sz = kLanes;
      for (uint32_t sg = 0; sg < subgroups; ++sg) {
        log.clear();
        tl_mode = kModeRecord;
        for (uint32_t lane = 0; lane < kLanes; ++lane) {
          tl.lid = sg * kLanes + lane;
          body();
        }
        prepare_subgroup();
        tl_mode = kModeReplay;
        for (uint32_t lane = 0; lane < kLanes; ++lane) {
          tl.lid = sg * kLanes + lane;
          tl_cursor = 0;
          body();
        }
      }
    }
    tl_mode = kModeNone;
  };
  const size_t t = threads <= 1 ? 1 : (groups < threads ? groups : threads);
  std::vector<std::thread> pool;
  for (size_t k = 1; k < t; ++k) pool.emplace_back(work);
  work();
  for (std::thread& th : pool) th.join();
}

}  // namespace cl_fast
