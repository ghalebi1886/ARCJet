#pragma once

// Tiny OpenCL-C-as-C++ shim (tests only).
//
// Purpose: compile the REAL kernel text of selected `.cl` kernels as C++ and run them on the host,
// one work-group at a time with one std::thread per lane, so that indexing, __local sharing and
// sub_group_barrier() ordering of the production source are exercised without a GPU. It supports
// exactly the OpenCL C subset those kernels use (float4 arithmetic, fma, exp, rsqrt, work-item
// ids, local arrays, sub-group barriers) -- anything else fails to compile on purpose.
//
// What it does NOT prove: anything about ocloc / IGC code generation (register allocation,
// spills, contraction decisions, exp()/rsqrt() accuracy on Xe). Those need the NAS GPU run. It
// evaluates every operation with plain IEEE-754 binary32 semantics (std::fma, no contraction), which
// is the semantics the bitwise-equality argument between the kernels relies on.

#include <condition_variable>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

using uchar = uint8_t;
using ushort = uint16_t;
using uint = unsigned int;
using ulong = unsigned long;

struct float4 {
  float x, y, z, w;
  float4() = default;
  float4(float s) : x(s), y(s), z(s), w(s) {}
  float4(float a, float b, float c, float d) : x(a), y(b), z(c), w(d) {}
};
inline float4 operator*(float4 a, float4 b) { return {a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w}; }
inline float4 operator*(float4 a, float b) { return a * float4(b); }
inline float4 operator*(float a, float4 b) { return float4(a) * b; }
inline float4 operator-(float4 a, float4 b) { return {a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w}; }
inline float4 fma(float4 a, float4 b, float4 c) {
  return {std::fma(a.x, b.x, c.x), std::fma(a.y, b.y, c.y), std::fma(a.z, b.z, c.z),
          std::fma(a.w, b.w, c.w)};
}
inline float4 vload4(size_t offset, const float* p) {
  const float* s = p + offset * 4u;
  return {s[0], s[1], s[2], s[3]};
}
using std::fabs;
using std::fma;
using std::fmax;
using std::exp;
using std::sqrt;
inline float rsqrt(float x) { return 1.0f / std::sqrt(x); }
inline uint popcount(uint x) { return static_cast<uint>(__builtin_popcount(x)); }

#define __kernel
#define __global
#define __local static
#define intel_reqd_sub_group_size(x)
#define CLK_LOCAL_MEM_FENCE 1

namespace cl_cpu {

inline thread_local uint tl_wg = 0;
inline thread_local uint tl_lane = 0;
inline thread_local uint tl_gid = 0;

class Barrier {
 public:
  explicit Barrier(uint n) : n_(n) {}
  void wait() {
    std::unique_lock<std::mutex> lk(m_);
    const uint gen = gen_;
    if (++count_ == n_) {
      count_ = 0;
      ++gen_;
      cv_.notify_all();
    } else {
      cv_.wait(lk, [&] { return gen != gen_; });
    }
  }

 private:
  uint n_;
  uint count_ = 0;
  uint gen_ = 0;
  std::mutex m_;
  std::condition_variable cv_;
};

inline Barrier* g_barrier = nullptr;
inline uint g_lanes = 16;
inline std::mutex g_sg_mu;
inline float g_sg_vals[16][16] = {};
inline Barrier* g_sg_barriers[16] = {};

/// Run `body()` once per lane of every work-group (`lanes` threads per group, barrier-synchronised).
/// Spawns `lanes` threads once and steps across `wg = 0..num_wgs-1` with a group barrier between WGs.
template <typename F>
void launch_work_groups(uint num_wgs, uint lanes, F&& body) {
  if (num_wgs == 0u || lanes == 0u) return;
  const uint num_sgs = (lanes + 15u) / 16u;
  Barrier barrier(lanes);
  Barrier step_sync(lanes);
  std::vector<Barrier*> sg_bars;
  sg_bars.reserve(num_sgs);
  for (uint s = 0; s < num_sgs; ++s) {
    const uint sg_sz = ((s + 1u) * 16u <= lanes) ? 16u : (lanes - s * 16u);
    sg_bars.push_back(new Barrier(sg_sz));
    g_sg_barriers[s] = sg_bars.back();
  }
  g_barrier = &barrier;
  g_lanes = lanes;
  std::vector<std::thread> threads;
  threads.reserve(lanes);
  for (uint l = 0; l < lanes; ++l) {
    threads.emplace_back([&, l] {
      tl_lane = l;
      for (uint wg = 0; wg < num_wgs; ++wg) {
        tl_wg = wg;
        step_sync.wait();
        body();
        step_sync.wait();
      }
    });
  }
  for (auto& t : threads) t.join();
  for (Barrier* b : sg_bars) delete b;
  for (uint s = 0; s < num_sgs; ++s) g_sg_barriers[s] = nullptr;
  g_barrier = nullptr;
}

/// 1-D NDRange without barriers: `body()` once per global id, sequentially.
template <typename F>
void launch_global_ids(uint total, F&& body) {
  for (uint g = 0; g < total; ++g) {
    tl_gid = g;
    body();
  }
}

}  // namespace cl_cpu

inline uint get_group_id(int) { return cl_cpu::tl_wg; }
inline uint get_local_id(int) { return cl_cpu::tl_lane; }
inline uint get_global_id(int) { return cl_cpu::tl_gid; }
inline uint get_sub_group_id() { return cl_cpu::tl_lane >> 4; }
inline uint get_sub_group_local_id() { return cl_cpu::tl_lane & 15u; }
inline void barrier(int) { cl_cpu::g_barrier->wait(); }
inline void sub_group_barrier(int) {
  const uint sg = cl_cpu::tl_lane >> 4;
  if (cl_cpu::g_sg_barriers[sg] != nullptr) {
    cl_cpu::g_sg_barriers[sg]->wait();
  } else {
    cl_cpu::g_barrier->wait();
  }
}
inline float sub_group_reduce_add(float x) {
  const uint sg = cl_cpu::tl_lane >> 4;
  const uint lid = cl_cpu::tl_lane & 15u;
  const uint sg_sz = ((sg + 1u) * 16u <= cl_cpu::g_lanes) ? 16u : (cl_cpu::g_lanes - sg * 16u);
  cl_cpu::g_sg_vals[sg][lid] = x;
  cl_cpu::g_sg_barriers[sg]->wait();
  float sum = 0.0f;
  for (uint i = 0; i < sg_sz; ++i) sum += cl_cpu::g_sg_vals[sg][i];
  cl_cpu::g_sg_barriers[sg]->wait();
  return sum;
}
