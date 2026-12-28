// v4.0: xe_w6_decode.cl on CPU threads against an FP64 reference and, bit for bit, against the kernels it replaces;
// plus the kernel choice per M. test_gpu.cpp repeats this on the compiled binaries, there also hc_up against the older kernel.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>

#include "cl_xmx_cpu_shim.h"
#include "reference.h"
#include "xe_mtp_dispatch.h"
#include "xe_w6_decode.h"

#if defined(__GNUC__)
#pragma GCC diagnostic ignored "-Wunused-parameter"
#endif

namespace w6_emu {
#define __restrict__
#define reqd_work_group_size(x, y, z)

inline float dot(float4 a, float4 b) {
  return std::fma(a.x, b.x, std::fma(a.y, b.y, std::fma(a.z, b.z, a.w * b.w)));
}
using ::convert_float4;
inline float4 convert_float4(char4 c) { return float4(float(c.x), float(c.y), float(c.z), float(c.w)); }
inline float u16_to_f32(ushort h) { return static_cast<float>(as_half(h)); }
inline float mtp_sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float exp(float x) { return std::exp(x); }
inline float decode_w6_scale(ushort sw, uint has_zp) {
  return u16_to_f32(has_zp ? static_cast<ushort>((sw & 0x03FFu) << 5) : sw);
}
inline int decode_w6_zs(ushort sw, uint has_zp) { return has_zp ? (static_cast<int>(sw >> 10) - 32) : 0; }
inline ushort intel_sub_group_block_read_us(const ushort* p) { return p[get_sub_group_local_id()]; }
#include "xe_mtp_v18_macros.h"
inline int8 unpack_w6_xe_k32(uint4 lo, uint2 hi) {
  uint8 w;
  MTP_V18_UNPACK_W6_K32(lo, hi, w);
  return as_int8(w);
}
inline float4 w6d_bcast(float4 v, uint src) {
  return float4(sub_group_broadcast(v.x, src), sub_group_broadcast(v.y, src), sub_group_broadcast(v.z, src),
                sub_group_broadcast(v.w, src));
}
#define W6D_LOAD_X32(P, LANE) vload4((LANE), (P))
#define W6D_BCAST_F4(V, SRC_LANE) w6d_bcast((V), (SRC_LANE))

#include "w6_old.inc"
#include "xe_w6_decode.inc"
}  // namespace w6_emu

namespace {

namespace mtp = arcjet::xe::mtp;
using namespace w6_ref;

using W6Fn = void (*)(const uchar*, const float*, float*, uint, uint, uint, uint, uint, uint);
using HcFn = void (*)(const uchar*, const float*, const float*, float*, uint, uint, uint, uint, uint, uint, uint);

template <class Fn>
struct Named {
  const char* name;
  Fn fn;
};

#define W6_ENTRY(M) {"w6_decode_pair_m" #M, w6_emu::w6_decode_pair_m##M}, {"w6_decode_split_m" #M, w6_emu::w6_decode_split_m##M}
const Named<W6Fn> kW6[] = {W6_ENTRY(2), W6_ENTRY(3), W6_ENTRY(4), W6_ENTRY(5), W6_ENTRY(6), W6_ENTRY(7), W6_ENTRY(8)};
const Named<HcFn> kHc[] = {{"hc_up_decode_w8_m2", w6_emu::hc_up_decode_w8_m2},
                           {"hc_up_decode_w8_m3", w6_emu::hc_up_decode_w8_m3},
                           {"hc_up_decode_w8_m4", w6_emu::hc_up_decode_w8_m4}};

template <class Fn, size_t C>
Fn find(const Named<Fn> (&table)[C], const std::string* name) {
  if (name != nullptr) {
    for (const auto& e : table) {
      if (*name == e.name) return e.fn;
    }
  }
  return nullptr;
}

constexpr float kGuard = -12345.0f;

struct W6Runs {
  std::vector<float> fast, old;
};

W6Runs run_w6(const Matrix& w, const std::vector<float>& a, uint32_t M) {
  const auto geo = mtp::small_m_verify_geometry(w.view);
  const W6Fn fn = find(kW6, mtp::w6_decode_kernel_name(w.view, M, geo.k_par));
  ASSERT_TRUE(fn != nullptr);
  const uint32_t N = w.view.rows, K = w.view.cols;
  W6Runs r;
  r.fast.assign(size_t{M} * N + 16u, kGuard);
  r.old = r.fast;
  cl_xmx::launch_nd(geo.groups_x, 1u, geo.local_x, 8u,
                    [&] { fn(w.bytes.data(), a.data(), r.fast.data(), M, N, K, 0u, 1u, geo.k_par); });
  cl_xmx::launch_nd(geo.groups_x, 1u, geo.local_x, 8u, [&] {
    (M <= 4u ? w6_emu::mtp_small_m_matmul_w6_xe_m4_v18 : w6_emu::mtp_small_m_matmul_w6_xe_v18)(
        w.bytes.data(), a.data(), r.old.data(), M, N, K, 0u, 1u, geo.k_par);
  });
  return r;
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

}  // namespace

ARCJET_TEST(selection_per_m) {
  QuantMatrixView w6{};
  w6.dtype = ArcjetDType::W6_XE;
  w6.rows = 8192u;
  w6.cols = 2048u;
  w6.group_size = 32u;
  w6.has_zero_point = true;
  for (uint32_t M = 0u; M <= 17u; ++M) {
    const std::string* pair = mtp::w6_decode_kernel_name(w6, M, 1u);
    const std::string* split = mtp::w6_decode_kernel_name(w6, M, 4u);
    ASSERT_EQ(pair != nullptr, M >= 2u && M <= 8u);
    ASSERT_EQ(split != nullptr, M >= 2u && M <= 8u);
    if (pair != nullptr) {
      ASSERT_TRUE(*pair == "w6_decode_pair_m" + std::to_string(M));
      ASSERT_TRUE(*split == "w6_decode_split_m" + std::to_string(M));
    }
  }
  // Small matrices (K split 8 ways or more) change kernels only above 4 rows; k_par > 16 exceeds SLM red[16*8*M].
  for (uint32_t M = 2u; M <= 8u; ++M) {
    ASSERT_EQ(mtp::w6_decode_kernel_name(w6, M, 8u) != nullptr, M >= 5u);
    ASSERT_EQ(mtp::w6_decode_kernel_name(w6, M, 16u) != nullptr, M >= 5u);
    ASSERT_TRUE(mtp::w6_decode_kernel_name(w6, M, 17u) == nullptr);
  }
  auto refused = [&](auto change) {
    QuantMatrixView v = w6;
    change(v);
    return mtp::w6_decode_kernel_name(v, 4u, 1u) == nullptr;
  };
  ASSERT_TRUE(refused([](auto& v) { v.dtype = ArcjetDType::W5_XE; }));
  ASSERT_TRUE(refused([](auto& v) { v.dtype = ArcjetDType::W8_XE; }));
  ASSERT_TRUE(refused([](auto& v) { v.group_size = 64u; }));
  ASSERT_TRUE(refused([](auto& v) { v.group_size = 0u; }));  // W6 without a group size means 64
  ASSERT_TRUE(refused([](auto& v) { v.has_zero_point = false; }));
  ASSERT_TRUE(refused([](auto& v) { v.cols = 2040u; }));
  // An odd number of weight groups cannot be read in pairs.
  w6.cols = 96u;
  ASSERT_TRUE(*mtp::w6_decode_kernel_name(w6, 4u, 1u) == "w6_decode_split_m4");

  QuantMatrixView up{};
  up.dtype = ArcjetDType::W8_XE;
  up.rows = 8192u;
  up.cols = 256u;
  up.group_size = 32u;
  for (uint32_t M = 0u; M <= 17u; ++M) {
    const std::string* k = mtp::hc_up_decode_kernel_name(up, M, 4u, 2048u);
    ASSERT_EQ(k != nullptr, M >= 2u && M <= 4u);
    if (k != nullptr) ASSERT_TRUE(*k == "hc_up_decode_w8_m" + std::to_string(M));
  }
  ASSERT_TRUE(mtp::hc_up_decode_kernel_name(up, 4u, 2u, 4096u) == nullptr);
  up.rows = 2048u;  // the older kernel splits K here
  ASSERT_TRUE(mtp::hc_up_decode_kernel_name(up, 4u, 4u, 512u) == nullptr);
  up.rows = 8192u;
  up.dtype = ArcjetDType::W6_XE;
  ASSERT_TRUE(mtp::hc_up_decode_kernel_name(up, 4u, 4u, 2048u) == nullptr);

  // A missing module sends everything back to the older kernels.
  w6.cols = 2048u;
  ASSERT_TRUE(mtp::select_w6_decode_kernel(w6, 4u, 1u) != nullptr);
  mtp::set_w6_decode_module_ready(false);
  ASSERT_TRUE(mtp::select_w6_decode_kernel(w6, 4u, 1u) == nullptr);
  mtp::set_w6_decode_module_ready(true);
}

ARCJET_TEST(w6_matches_cpu_and_old) {
  // Row tails (N not a multiple of 8, a last work-group that is only partly filled), odd group counts, K split 1..16 ways.
  const struct { uint32_t N, K; } shapes[] = {{8u, 64u}, {13u, 96u}, {61u, 512u}, {130u, 256u}, {259u, 128u}, {1003u, 32u}, {515u, 64u}};
  uint32_t splits = 0u;
  for (const auto& s : shapes) {
    const Matrix w = pack(ArcjetDType::W6_XE, s.N, s.K, 7u * s.N + s.K);
    splits |= mtp::small_m_verify_geometry(w.view).k_par;
    for (uint32_t M = 2u; M <= 8u; ++M) {
      const auto a = random_f32(size_t{M} * s.K, 100u * M + s.K, 2.0f);
      const W6Runs r = run_w6(w, a, M);
      ASSERT_TRUE(same_bits(r.fast, r.old));
      ASSERT_TRUE(rel_rms(matmul(w, a, M), r.fast.data()) < 2e-6);
      for (size_t i = size_t{M} * s.N; i < r.fast.size(); ++i) ASSERT_EQ(r.fast[i], kGuard);
    }
  }
  ASSERT_TRUE((splits & 1u) != 0u && splits > 1u);  // both kernels ran
}

ARCJET_TEST(hc_up_matches_cpu) {
  const struct { uint32_t D, K; } shapes[] = {{1024u, 32u}, {1040u, 64u}};
  for (const auto& s : shapes) {
    const Matrix w = pack(ArcjetDType::W8_XE, 4u * s.D, s.K, s.D + s.K);
    for (uint32_t M = 2u; M <= 4u; ++M) {
      const HcFn fn = find(kHc, mtp::hc_up_decode_kernel_name(w.view, M, 4u, s.D));
      ASSERT_TRUE(fn != nullptr);
      const auto lo = random_f32(size_t{M} * s.K, M, 3.0f), xn = random_f32(size_t{M} * 4u * s.D, M + 9u, 1.5f);
      std::vector<float> fast(size_t{M} * s.D + 16u, kGuard);
      cl_xmx::launch_nd(s.D / 16u, 1u, 64u, 8u,
                        [&] { fn(w.bytes.data(), lo.data(), xn.data(), fast.data(), M, s.D, s.K, 0u, 0u, 4u, 1u); });
      ASSERT_TRUE(rel_rms(hc_up(w, lo, xn, M), fast.data()) < 2e-6);
      for (size_t i = size_t{M} * s.D; i < fast.size(); ++i) ASSERT_EQ(fast[i], kGuard);
    }
  }
}

ARCJET_TEST(non_finite_inputs) {
  // A NaN or Inf in one row must show up in that row and nowhere else.
  const Matrix w = pack(ArcjetDType::W6_XE, 40u, 128u, 3u);
  for (const float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
    auto a = random_f32(size_t{4} * 128u, 5u, 1.0f);
    a[2u * 128u + 77u] = bad;
    const W6Runs r = run_w6(w, a, 4u);
    for (uint32_t m = 0; m < 4u; ++m) {
      for (uint32_t n = 0; n < 40u; ++n) {
        ASSERT_EQ(std::isfinite(r.fast[m * 40u + n]), std::isfinite(r.old[m * 40u + n]));
        if (m != 2u) ASSERT_TRUE(std::isfinite(r.fast[m * 40u + n]));
      }
    }
  }
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
