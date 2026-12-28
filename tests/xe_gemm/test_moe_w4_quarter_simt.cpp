// v3.0 W1-2: Host TDD tests + 512-thread CPU emulation of production `xe_moe_w4_fused.cl`
// against an independent FP64 reference computed from `arcjet::pack::dequant_xe_to_f32` on
// live planar W4_XE(g32) weights (symmetric gate/up, asymmetric down), M = 1..7, cnt = 1..7,
// full inter = 512 and hetero partial i_active = 320, NaN/Inf/outliers, and 0-atomic determinism.
#include "test_harness.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <new>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "arcjet/repack_xe.h"
#include "cl_xmx_cpu_shim.h"
#include "xe_moe_w4_dpas.h"
#include "xe_moe_w4_fused.h"
#include "xe_mtp_dispatch.h"

#define restrict
#define reqd_work_group_size(x, y, z)
#define OPT_LOAD_U32(p) (*(p))
#define OPT_LOAD_F32(p) (*(p))

namespace moe_fused_emu {

using std::isfinite;

inline uint atomic_xchg(volatile uint* p, uint val) {
  std::atomic_ref<uint> ref(*const_cast<uint*>(p));
  return ref.exchange(val, std::memory_order_relaxed);
}

struct ushort4 {
  ushort s0, s1, s2, s3;
};

using ::as_half2;
inline half2 as_half2(ushort2 u) { return {as_half(u.x), as_half(u.y)}; }

inline half4 as_half4(ushort4 u) {
  return {as_half(u.s0), as_half(u.s1), as_half(u.s2), as_half(u.s3)};
}

inline ushort4 intel_sub_group_block_read_us4(const ushort* p) {
  const uint sg_sz = cl_xmx::g_wg->sg_sz;
  const uint ln = get_sub_group_local_id();
  return {p[0u * sg_sz + ln], p[1u * sg_sz + ln], p[2u * sg_sz + ln], p[3u * sg_sz + ln]};
}

inline float convert_float(int32_t v) { return static_cast<float>(v); }
inline float convert_float(uint32_t v) { return static_cast<float>(v); }

inline int32_t dot_4x8packed_ss_int(uint32_t a, uint32_t b) {
  int32_t sum = 0;
  for (uint i = 0u; i < 4u; ++i) {
    const int32_t ai = static_cast<int8_t>((a >> (i * 8u)) & 0xFFu);
    const int32_t bi = static_cast<int8_t>((b >> (i * 8u)) & 0xFFu);
    sum += ai * bi;
  }
  return sum;
}

#include "eu_build_v18.inc"
#include "xe_moe_w4_fused.inc"

}  // namespace moe_fused_emu

using arcjet::ArcjetDType;
using arcjet::xe::QuantMatrixView;
namespace mtp = arcjet::xe::mtp;

namespace {

std::atomic<uint64_t> g_alloc_count{0};
thread_local bool g_count_allocs = false;

struct ScopedAllocCounter {
  ScopedAllocCounter() noexcept {
    g_alloc_count.store(0u, std::memory_order_relaxed);
    g_count_allocs = true;
  }
  ~ScopedAllocCounter() noexcept { g_count_allocs = false; }
  uint64_t count() const noexcept { return g_alloc_count.load(std::memory_order_relaxed); }
};

constexpr uint32_t kD = 2048u;
constexpr uint32_t kI = 512u;
constexpr uint64_t kGuBytes = 589824u;
constexpr uint64_t kDnBytes = 655360u;
constexpr uint64_t kPad = 4096u;

template <class T>
struct Aligned {
  std::vector<uint8_t> raw;
  T* p = nullptr;
  explicit Aligned(size_t n, uint8_t fill = 0u) : raw(n * sizeof(T) + 64u, fill) {
    p = reinterpret_cast<T*>((reinterpret_cast<uintptr_t>(raw.data()) + 63u) & ~uintptr_t{63u});
  }
};

QuantMatrixView make_view(const void* p, uint32_t r, uint32_t k, bool zp, uint64_t stride) {
  QuantMatrixView v{};
  v.data = p;
  v.dtype = ArcjetDType::W4_XE;
  v.rows = r;
  v.cols = k;
  v.group_size = 32u;
  v.has_zero_point = zp;
  v.expert_stride_bytes = stride;
  return v;
}

struct Experts {
  uint32_t n;
  uint32_t inter;
  uint64_t gu_bytes;
  uint64_t dn_bytes;
  uint64_t gu_stride;
  uint64_t up_stride;
  uint64_t dn_stride;
  Aligned<uint8_t> g, u, d;
  std::vector<std::vector<float>> rg, ru, rd;
  explicit Experts(uint32_t count, uint32_t seed, uint32_t inter_rows = kI)
      : n(count),
        inter(inter_rows),
        gu_bytes(uint64_t{inter_rows} * 1152ULL),
        dn_bytes(uint64_t{inter_rows} * 1280ULL),
        gu_stride(gu_bytes + kPad),
        up_stride(gu_stride + kPad),
        dn_stride(dn_bytes + kPad),
        g(count * gu_stride, 0xA5),
        u(count * up_stride, 0x5A),
        d(count * dn_stride, 0xC3) {
    std::mt19937 rng(seed);
    for (uint32_t e = 0u; e < n; ++e) {
      rg.push_back(pack_one(rng, g.p + e * gu_stride, inter, kD, false, gu_bytes));
      ru.push_back(pack_one(rng, u.p + e * up_stride, inter, kD, false, gu_bytes));
      rd.push_back(pack_one(rng, d.p + e * dn_stride, kD, inter, true, dn_bytes));
    }
  }

  static std::vector<float> pack_one(std::mt19937& rng,
                                     uint8_t* dst,
                                     uint32_t rows,
                                     uint32_t cols,
                                     bool asym,
                                     uint64_t expected_bytes) {
    std::uniform_real_distribution<float> ud(-0.04f, 0.04f);
    std::vector<float> w(size_t(rows) * cols);
    const float bias = asym ? 0.005f : 0.0f;
    for (auto& v : w) v = ud(rng) + bias;
    std::vector<uint8_t> pk;
    arcjet::pack::QuantizeOptions q{};
    q.asymmetric_w4 = asym;
    ASSERT_TRUE(
        arcjet::pack::quantize_f32_to_xe(ArcjetDType::W4_XE, 32, rows, cols, w.data(), pk, q).ok());
    ASSERT_EQ(pk.size(), size_t(expected_bytes));
    std::copy(pk.begin(), pk.end(), dst);
    std::vector<float> decoded;
    ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(ArcjetDType::W4_XE, 32, rows, cols, pk.data(),
                                                decoded, asym)
                    .ok());
    return decoded;
  }
};

std::vector<float> make_rows(uint32_t M, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> ud(-1.5f, 1.5f);
  std::vector<float> x(size_t(M) * kD);
  for (auto& v : x) v = ud(rng);
  return x;
}

/// Independent FP64 reference over decoded W4_XE weights for active channels [0, inter_active).
std::vector<double> ref_expert_pair(const Experts& E,
                                    uint32_t e,
                                    const float* x,
                                    uint32_t inter_active) {
  std::vector<double> h(inter_active, 0.0);
  std::vector<double> y(kD, 0.0);
  for (uint32_t i = 0u; i < inter_active; ++i) {
    double g_sum = 0.0;
    double u_sum = 0.0;
    for (uint32_t k = 0u; k < kD; ++k) {
      const double xk = static_cast<double>(x[k]);
      g_sum += static_cast<double>(E.rg[e][size_t(i) * kD + k]) * xk;
      u_sum += static_cast<double>(E.ru[e][size_t(i) * kD + k]) * xk;
    }
    h[i] = (g_sum / (1.0 + std::exp(-g_sum))) * u_sum;
  }
  for (uint32_t r = 0u; r < kD; ++r) {
    double acc = 0.0;
    for (uint32_t i = 0u; i < inter_active; ++i) {
      acc += static_cast<double>(E.rd[e][size_t(r) * E.inter + i]) * h[i];
    }
    y[r] = acc;
  }
  return y;
}

std::vector<double> ref_full_union(const Experts& E,
                                   const uint32_t* expert_ids,
                                   const float* expert_weights,
                                   uint32_t M,
                                   uint32_t top_k,
                                   const float* x,
                                   uint32_t i_active = 0u,
                                   const uint32_t* drop_mask = nullptr) {
  const uint32_t eff_ia = (i_active == 0u) ? E.inter : i_active;
  std::map<std::pair<uint32_t, uint32_t>, std::vector<double>> cache;
  std::vector<double> y_out(size_t(M) * kD, 0.0);
  for (uint32_t t = 0u; t < M; ++t) {
    for (uint32_t s = 0u; s < top_k; ++s) {
      const uint32_t idx = t * top_k + s;
      if (drop_mask != nullptr && drop_mask[idx] != 0u) continue;
      const uint32_t e = expert_ids[idx];
      const double w = static_cast<double>(expert_weights[idx]);
      auto it = cache.find({e, t});
      if (it == cache.end()) {
        it = cache.emplace(std::make_pair(e, t), ref_expert_pair(E, e, x + size_t(t) * kD, eff_ia))
                 .first;
      }
      for (uint32_t d = 0u; d < kD; ++d) {
        y_out[size_t(t) * kD + d] += w * it->second[d];
      }
    }
  }
  return y_out;
}

double rel_l2_err(const float* got, const double* ref, size_t n) {
  double err2 = 0.0;
  double ref2 = 0.0;
  for (size_t i = 0u; i < n; ++i) {
    const double diff = static_cast<double>(got[i]) - ref[i];
    err2 += diff * diff;
    ref2 += ref[i] * ref[i];
  }
  const double r = std::sqrt(err2 / std::max(ref2, 1.0e-60));
  return std::isfinite(r) ? r : std::numeric_limits<double>::infinity();
}

/// Runs the full 4-stage production kernel pipeline (`mtp_moe_build_expert_union_v18_kernel` ->
/// `moe_w4_fused_prep_x` -> `moe_w4_fused_build_tasks` -> `moe_w4_quarter_simt_dp4a` ->
/// `moe_w4_fused_reduce`) inside a garbage-filled `ExpertUnionScratch` buffer.
std::vector<float> run_fused_pipeline(const Experts& E,
                                      const std::vector<uint32_t>& expert_ids,
                                      const std::vector<float>& expert_weights,
                                      uint32_t M,
                                      uint32_t top_k,
                                      const std::vector<float>& x,
                                      uint32_t i_active = 0u,
                                      const uint32_t* drop_mask = nullptr,
                                      uint32_t budget = 0u,
                                      bool use_budgeted_weights = false,
                                      std::vector<float>* budgeted_weights_out = nullptr) {
  const uint32_t eff_inter = (i_active == 0u) ? E.inter : i_active;
  const uint64_t sc_bytes = mtp::expert_union_scratch_bytes(M, top_k, E.n, kD, E.inter);
  Aligned<uint8_t> sc_buf(static_cast<size_t>(sc_bytes), 0xCD);
  mtp::ExpertUnionScratch sc{};
  mtp::bind_expert_union_scratch(sc_buf.p, M, top_k, E.n, kD, E.inter, sc);
  if (!use_budgeted_weights) {
    sc.budgeted_weights_dev = nullptr;
  }

  const bool budgeted = (budget > 0u && sc.budgeted_weights_dev != nullptr);
  const mtp::MoeW4FusedSimtBuffers b =
      mtp::moe_w4_fused_simt_buffers(sc.mid_buf_dev, M, top_k, eff_inter);
  const uint32_t pairs = M * top_k;
  const uint32_t launch_tasks =
      mtp::moe_w4_fused_launch_tasks(M, top_k, E.n, budget, budgeted, eff_inter);

  Aligned<float> x_al(size_t(M) * kD);
  std::copy(x.begin(), x.end(), x_al.p);
  Aligned<float> y_al(size_t(M) * kD, 0xFE);

  cl_xmx::launch_nd(1u, M, 256u, 8u, [&] {
    moe_fused_emu::moe_w4_fused_prep_x(x_al.p, b.x_i8, b.x_scale);
  });

  if (budgeted) {
    cl_xmx::launch_nd(1u, 1u, 256u, 8u, [&] {
      moe_fused_emu::mtp_expert_union_build_budgeted_kernel(
          expert_ids.data(), expert_weights.data(), nullptr, M, top_k, E.n, budget,
          sc.unique_expert_ids_dev, sc.unique_pair_offsets_dev, sc.unique_pair_counts_dev,
          sc.sorted_token_ids_dev, sc.inv_pair_pos_dev, sc.budgeted_weights_dev,
          sc.num_unique_dev);
    });
    if (budgeted_weights_out != nullptr) {
      budgeted_weights_out->assign(sc.budgeted_weights_dev, sc.budgeted_weights_dev + pairs);
    }
  } else {
    cl_xmx::launch_nd(1u, 1u, 256u, 8u, [&] {
      moe_fused_emu::mtp_moe_build_expert_union_v18_kernel(
          expert_ids.data(), M, top_k, E.n, sc.unique_expert_ids_dev, sc.unique_pair_offsets_dev,
          sc.unique_pair_counts_dev, sc.sorted_token_ids_dev, sc.inv_pair_pos_dev,
          sc.num_unique_dev);
    });
  }

  if (drop_mask != nullptr) {
    for (uint32_t idx = 0u; idx < pairs; ++idx) {
      if (drop_mask[idx] != 0u) sc.inv_pair_pos_dev[idx] = 0xFFFFFFFFu;
    }
  }

  cl_xmx::launch_nd(1u, 1u, 256u, 8u, [&] {
    moe_fused_emu::moe_w4_fused_build_tasks(
        sc.unique_expert_ids_dev, sc.unique_pair_offsets_dev, sc.unique_pair_counts_dev,
        sc.sorted_token_ids_dev, sc.num_unique_dev, b.num_parts,
        reinterpret_cast<uint4*>(b.tasks), b.ntask);
  });
  ASSERT_TRUE(b.ntask[0] <= launch_tasks);
  ASSERT_TRUE(launch_tasks <= b.max_tasks);

  cl_xmx::launch_nd(launch_tasks, 1u, 512u, 8u, [&] {
    moe_fused_emu::moe_w4_quarter_simt_dp4a(
        E.g.p, E.u.p, E.d.p, E.gu_stride, E.up_stride, E.dn_stride,
        reinterpret_cast<const uint4*>(b.tasks), b.ntask, b.x_i8, b.x_scale, sc.exp_out_buf_dev,
        E.inter, eff_inter);
  });

  const float* reduce_w = budgeted ? sc.budgeted_weights_dev : expert_weights.data();
  cl_xmx::launch_nd((kD >> 2) / 64u, M, 64u, 8u, [&] {
    moe_fused_emu::moe_w4_fused_reduce(sc.exp_out_buf_dev, reduce_w,
                                       sc.inv_pair_pos_dev, y_al.p, M, top_k, b.num_parts);
  });

  return {y_al.p, y_al.p + size_t(M) * kD};
}

int run_switch_subtest(const std::string& mode) {
  alignas(64) uint8_t dummy[64] = {};
  const auto g = make_view(dummy, kI, kD, false, kGuBytes);
  const auto u = make_view(dummy, kI, kD, false, kGuBytes);
  const auto d = make_view(dummy, kD, kI, true, kDnBytes);

  if (mode == "fused_off") {
    ::setenv("ARCJET_MOE_W4_FUSED_SIMT", "0", 1);
    ::unsetenv("ARCJET_MOE_W4_DPAS");
    ::unsetenv("ARCJET_MOE_W4_DPAS_MIN_M");
    const bool first = mtp::moe_w4_fused_simt_enabled();
    ::setenv("ARCJET_MOE_W4_FUSED_SIMT", "1", 1);
    const bool after_flip = mtp::moe_w4_fused_simt_enabled();
    if (first || after_flip) return 1;
    if (mtp::select_moe_w4_route_v30(g, u, d, 4u, 8u, 0u) != mtp::MoeW4RouteV30::kFallbackSimtV4) {
      return 1;
    }
    if (mtp::select_moe_w4_route_v30(g, u, d, 8u, 8u, 0u) != mtp::MoeW4RouteV30::kXmxDpas) {
      return 1;
    }
    if (mtp::moe_w4_fused_simt_load_summary(g, u, d, 8u).find("OFF") == std::string::npos) {
      return 1;
    }
    return 0;
  }
  if (mode == "fused_junk") {
    ::setenv("ARCJET_MOE_W4_FUSED_SIMT", "maybe", 1);
    if (mtp::moe_w4_fused_simt_enabled()) return 1;
    if (mtp::moe_w4_fused_simt_load_summary(g, u, d, 8u).find("unrecognized") ==
        std::string::npos) {
      return 1;
    }
    return 0;
  }
  if (mode == "dpas_min_m_4") {
    ::unsetenv("ARCJET_MOE_W4_FUSED_SIMT");
    ::unsetenv("ARCJET_MOE_W4_DPAS");
    ::setenv("ARCJET_MOE_W4_DPAS_MIN_M", "4", 1);
    if (mtp::moe_w4_dpas_min_m() != 4u) return 1;
    ::setenv("ARCJET_MOE_W4_DPAS_MIN_M", "12", 1);
    if (mtp::moe_w4_dpas_min_m() != 4u) return 1;  // process-lifetime cached
    if (mtp::select_moe_w4_route_v30(g, u, d, 3u, 8u, 0u) != mtp::MoeW4RouteV30::kFusedQuarterSimt)
      return 1;
    if (mtp::select_moe_w4_route_v30(g, u, d, 4u, 8u, 0u) != mtp::MoeW4RouteV30::kXmxDpas) return 1;
    if (mtp::moe_w4_dpas_load_summary(g, u, d, 8u).find("ON for M=4..16") == std::string::npos)
      return 1;
    if (mtp::moe_w4_dpas_load_summary(g, u, d, 2u).find("over M=4..16") == std::string::npos)
      return 1;
    return 0;
  }
  if (mode == "dpas_min_m_bad") {
    ::setenv("ARCJET_MOE_W4_DPAS_MIN_M", "99", 1);
    if (mtp::moe_w4_dpas_min_m() != 8u) return 1;
    return 0;
  }
  if (mode == "dpas_min_m_ws") {
    ::setenv("ARCJET_MOE_W4_DPAS_MIN_M", " 4", 1);
    if (mtp::moe_w4_dpas_min_m() != 8u) return 1;
    return 0;
  }
  if (mode == "dpas_min_m_plus") {
    ::setenv("ARCJET_MOE_W4_DPAS_MIN_M", "+4", 1);
    if (mtp::moe_w4_dpas_min_m() != 8u) return 1;
    return 0;
  }
  if (mode == "dpas_min_m_minus") {
    ::setenv("ARCJET_MOE_W4_DPAS_MIN_M", "-4", 1);
    if (mtp::moe_w4_dpas_min_m() != 8u) return 1;
    return 0;
  }
  return 2;
}

}  // namespace

__attribute__((noinline)) void* operator new(std::size_t sz) {
  if (g_count_allocs) g_alloc_count.fetch_add(1u, std::memory_order_relaxed);
  void* p = std::malloc(sz == 0u ? 1u : sz);
  if (!p) throw std::bad_alloc();
  return p;
}
__attribute__((noinline)) void operator delete(void* p) noexcept { std::free(p); }
__attribute__((noinline)) void operator delete(void* p, std::size_t) noexcept { std::free(p); }

ARCJET_TEST(route_selection_m1_to_7_simt_and_m8_to_16_dpas) {
  alignas(64) uint8_t dummy[64] = {};
  const auto g = make_view(dummy, kI, kD, false, kGuBytes);
  const auto u = make_view(dummy, kI, kD, false, kGuBytes);
  const auto d = make_view(dummy, kD, kI, true, kDnBytes);

  ASSERT_EQ(mtp::kMoeW4DpasMinM, 8u);
  ASSERT_EQ(mtp::moe_w4_dpas_min_m(), 8u);
  ASSERT_TRUE(mtp::moe_w4_fused_simt_enabled());
  ASSERT_TRUE(mtp::moe_w4_dpas_enabled());
  ASSERT_TRUE(mtp::moe_w4_fused_simt_load_summary(g, u, d, 8u).find("ON for M=1..7") !=
              std::string::npos);

  for (uint32_t M = 1u; M <= 7u; ++M) {
    ASSERT_TRUE(mtp::moe_w4_fused_simt_supported(g, u, d, M, 8u, 0u));
    ASSERT_TRUE(mtp::moe_w4_fused_simt_supported(g, u, d, M, 8u, 512u));
    ASSERT_TRUE(mtp::moe_w4_fused_simt_supported(g, u, d, M, 8u, 320u));
    ASSERT_TRUE(mtp::moe_w4_fused_simt_selected(g, u, d, M, 8u, 0u));
    ASSERT_TRUE(!mtp::moe_w4_dpas_selected(g, u, d, M, 8u, 0u));
    ASSERT_EQ(static_cast<int>(mtp::select_moe_w4_route_v30(g, u, d, M, 8u, 0u)),
              static_cast<int>(mtp::MoeW4RouteV30::kFusedQuarterSimt));
    ASSERT_EQ(static_cast<int>(mtp::select_moe_w4_route_v30(g, u, d, M, 8u, 320u)),
              static_cast<int>(mtp::MoeW4RouteV30::kFusedQuarterSimt));
  }

  for (uint32_t M = 8u; M <= 16u; ++M) {
    ASSERT_TRUE(!mtp::moe_w4_fused_simt_supported(g, u, d, M, 8u, 0u));
    ASSERT_TRUE(mtp::moe_w4_dpas_selected(g, u, d, M, 8u, 0u));
    ASSERT_EQ(static_cast<int>(mtp::select_moe_w4_route_v30(g, u, d, M, 8u, 0u)),
              static_cast<int>(mtp::MoeW4RouteV30::kXmxDpas));
    ASSERT_EQ(static_cast<int>(mtp::select_moe_w4_route_v30(g, u, d, M, 8u, 320u)),
              static_cast<int>(mtp::MoeW4RouteV30::kFallbackSimtV4));
  }

  ASSERT_TRUE(!mtp::moe_w4_fused_simt_supported(g, u, d, 0u, 8u, 0u));
  ASSERT_TRUE(!mtp::moe_w4_fused_simt_supported(g, u, d, 4u, 0u, 0u));
  ASSERT_TRUE(!mtp::moe_w4_fused_simt_supported(g, u, d, 4u, 513u, 0u));
  ASSERT_TRUE(!mtp::moe_w4_fused_simt_supported(g, u, d, 4u, 100000000u, 0u));
  ASSERT_TRUE(!mtp::moe_w4_fused_simt_supported(g, u, d, 4u, 8u, 300u));
  ASSERT_TRUE(!mtp::moe_w4_fused_simt_supported(g, u, d, 4u, 8u, 576u));

  // Module availability fallback when xe_moe_w4_fused_arl-h.bin is absent:
  ASSERT_TRUE(mtp::moe_w4_fused_simt_module_ready());
  mtp::set_moe_w4_fused_simt_module_ready(false);
  ASSERT_TRUE(!mtp::moe_w4_fused_simt_module_ready());
  ASSERT_TRUE(!mtp::moe_w4_fused_simt_selected(g, u, d, 4u, 8u, 0u));
  ASSERT_EQ(static_cast<int>(mtp::select_moe_w4_route_v30(g, u, d, 4u, 8u, 0u)),
            static_cast<int>(mtp::MoeW4RouteV30::kFallbackSimtV4));
  mtp::set_moe_w4_fused_simt_module_ready(true);
  ASSERT_TRUE(mtp::moe_w4_fused_simt_selected(g, u, d, 4u, 8u, 0u));
  auto g0 = g;
  g0.group_size = 0u;
  auto d0 = d;
  d0.group_size = 0u;
  ASSERT_TRUE(mtp::moe_w4_fused_simt_supported(g0, u, d0, 4u, 8u, 0u));

  auto bad_zp_g = g;
  bad_zp_g.has_zero_point = true;
  ASSERT_TRUE(!mtp::moe_w4_fused_simt_supported(bad_zp_g, u, d, 4u, 8u, 0u));
  auto bad_sym_d = d;
  bad_sym_d.has_zero_point = false;
  ASSERT_TRUE(!mtp::moe_w4_fused_simt_supported(g, u, bad_sym_d, 4u, 8u, 0u));
  auto bad_gs = g;
  bad_gs.group_size = 128u;
  ASSERT_TRUE(!mtp::moe_w4_fused_simt_supported(bad_gs, u, d, 4u, 8u, 0u));
  auto unaligned = make_view(dummy + 4u, kI, kD, false, kGuBytes);
  ASSERT_TRUE(!mtp::moe_w4_fused_simt_supported(unaligned, u, d, 4u, 8u, 0u));
  auto bad_stride = g;
  bad_stride.expert_stride_bytes = kGuBytes + 32u;
  ASSERT_TRUE(!mtp::moe_w4_fused_simt_supported(bad_stride, u, d, 4u, 8u, 0u));
}

ARCJET_TEST(scratch_carving_zero_alloc_and_partial_sum_bounds) {
  alignas(64) uint8_t dummy[64] = {};
  const auto g = make_view(dummy, kI, kD, false, kGuBytes);
  const auto u = make_view(dummy, kI, kD, false, kGuBytes);
  const auto d = make_view(dummy, kD, kI, true, kDnBytes);

  for (uint32_t M = 1u; M <= 7u; ++M) {
    for (uint32_t ia : {0u, 512u, 320u}) {
      const uint32_t eff_ia = (ia == 0u) ? kI : ia;
      const uint32_t want_parts = (eff_ia == 320u) ? 3u : 4u;
      const uint64_t total_sc = mtp::expert_union_scratch_bytes(M, 8u, 256u, kD, kI);
      std::vector<uint8_t> raw(static_cast<size_t>(total_sc) + 64u, 0u);
      auto* base =
          reinterpret_cast<void*>((reinterpret_cast<uintptr_t>(raw.data()) + 63u) & ~uintptr_t{63u});

      mtp::ExpertUnionScratch sc{};
      {
        ScopedAllocCounter alloc_guard;
        mtp::bind_expert_union_scratch(base, M, 8u, 256u, kD, kI, sc);
        const auto b = mtp::moe_w4_fused_simt_buffers(sc.mid_buf_dev, M, 8u, ia);
        const auto r = mtp::select_moe_w4_route_v30(g, u, d, M, 8u, ia);
        ASSERT_EQ(alloc_guard.count(), 0ULL);
        ASSERT_EQ(static_cast<int>(r), static_cast<int>(mtp::MoeW4RouteV30::kFusedQuarterSimt));
        ASSERT_EQ(b.num_parts, want_parts);
        ASSERT_EQ(b.max_tasks, want_parts * M * 8u);
        ASSERT_EQ(b.bytes, mtp::moe_w4_fused_mid_scratch_bytes(M, 8u, ia));
        ASSERT_TRUE(b.bytes <= uint64_t{M} * 8u * eff_ia * sizeof(float));

        const uintptr_t mid_addr = reinterpret_cast<uintptr_t>(sc.mid_buf_dev);
        struct Span {
          uintptr_t lo;
          uintptr_t hi;
        };
        std::array<Span, 4> spans = {{
            {reinterpret_cast<uintptr_t>(b.tasks),
             reinterpret_cast<uintptr_t>(b.tasks) + uint64_t{b.max_tasks} * 16ULL},
            {reinterpret_cast<uintptr_t>(b.ntask),
             reinterpret_cast<uintptr_t>(b.ntask) + sizeof(uint32_t)},
            {reinterpret_cast<uintptr_t>(b.x_i8),
             reinterpret_cast<uintptr_t>(b.x_i8) + uint64_t{M} * kD},
            {reinterpret_cast<uintptr_t>(b.x_scale),
             reinterpret_cast<uintptr_t>(b.x_scale) + uint64_t{M} * 64ULL * sizeof(float)},
        }};
        for (const auto& sp : spans) {
          ASSERT_EQ(sp.lo & 63u, 0u);
          ASSERT_TRUE(sp.lo >= mid_addr);
          ASSERT_TRUE(sp.hi <= mid_addr + b.bytes);
        }
        std::sort(spans.begin(), spans.end(),
                  [](const Span& a, const Span& c) { return a.lo < c.lo; });
        for (size_t i = 1u; i < spans.size(); ++i) {
          ASSERT_TRUE(spans[i - 1u].hi <= spans[i].lo);
        }

        const uintptr_t exp_lo = reinterpret_cast<uintptr_t>(sc.exp_out_buf_dev);
        const uintptr_t next_lo = reinterpret_cast<uintptr_t>(sc.budgeted_weights_dev);
        const uint64_t needed_exp_bytes =
            uint64_t{b.num_parts} * uint64_t{M} * 8ULL * kD * sizeof(float);
        ASSERT_TRUE(exp_lo + needed_exp_bytes <= next_lo);
      }
    }
  }
}

ARCJET_TEST(multiplicity_1_to_7_planar_w4_xe_fp64_parity) {
  // M = 7, top_k = 8 (56 pairs): exercise every expert multiplicity cnt = 1, 2, 3, 4, 5, 6, 7
  // (1+2+3+4+5+6+7 = 28 pairs on experts 0..6, plus 28 singletons/pairs across experts 7..15)
  // in ONE launch, verifying multi-chunk (cnt = 5..7 -> 4+r) task splitting and planar p1/p2/p3!
  const Experts E(16u, 101u);
  constexpr uint32_t M = 7u;
  constexpr uint32_t K = 8u;
  const auto x = make_rows(M, 202u);

  std::vector<std::vector<uint32_t>> per_tok_exps(M);
  // Assign expert c-1 to the first c tokens for c = 1..7 (distinct experts per token guaranteed).
  for (uint32_t c = 1u; c <= 7u; ++c) {
    const uint32_t exp_id = c - 1u;
    for (uint32_t i = 0u; i < c; ++i) {
      const uint32_t tok = (i * 3u + c) % M;
      per_tok_exps[tok].push_back(exp_id);
    }
  }
  for (uint32_t t = 0u; t < M; ++t) {
    uint32_t next_e = 7u + t;
    while (per_tok_exps[t].size() < K) {
      per_tok_exps[t].push_back(next_e % 16u);
      ++next_e;
    }
  }

  std::vector<uint32_t> eids(M * K);
  std::vector<float> ewts(M * K);
  for (uint32_t t = 0u; t < M; ++t) {
    float wsum = 0.0f;
    for (uint32_t s = 0u; s < K; ++s) {
      eids[t * K + s] = per_tok_exps[t][s];
      ewts[t * K + s] = 1.0f / static_cast<float>(s + 1u);
      wsum += ewts[t * K + s];
    }
    for (uint32_t s = 0u; s < K; ++s) ewts[t * K + s] /= wsum;
  }

  const auto got = run_fused_pipeline(E, eids, ewts, M, K, x, 0u);
  const auto ref = ref_full_union(E, eids.data(), ewts.data(), M, K, x.data(), 0u);
  double worst = 0.0;
  for (uint32_t t = 0u; t < M; ++t) {
    worst = std::max(worst, rel_l2_err(&got[size_t(t) * kD], &ref[size_t(t) * kD], kD));
  }
  std::printf("  worst row rel_l2_err across cnt = 1..7: %.2e\n", worst);
  ASSERT_TRUE(worst < 6.0e-3);
}

ARCJET_TEST(every_m_1_to_7_routing_and_budgeted_drop_parity) {
  const Experts E(12u, 303u);
  const auto x_all = make_rows(7u, 404u);
  double worst = 0.0;

  for (uint32_t M = 1u; M <= 7u; ++M) {
    constexpr uint32_t K = 4u;
    const std::vector<float> xm(x_all.begin(), x_all.begin() + size_t(M) * kD);

    // Pattern A: all tokens share the exact same K experts (cnt = M on every active expert).
    {
      std::vector<uint32_t> eids(M * K);
      std::vector<float> ewts(M * K);
      for (uint32_t t = 0u; t < M; ++t) {
        for (uint32_t s = 0u; s < K; ++s) {
          eids[t * K + s] = s * 2u + 1u;
          ewts[t * K + s] = 0.25f;
        }
      }
      const auto got = run_fused_pipeline(E, eids, ewts, M, K, xm, 512u);
      const auto ref = ref_full_union(E, eids.data(), ewts.data(), M, K, xm.data(), 512u);
      worst = std::max(worst, rel_l2_err(got.data(), ref.data(), size_t(M) * kD));
    }

    // Pattern B: scattered experts + budgeted inv_pair_pos == 0xFFFFFFFFu dropped slots.
    {
      std::vector<uint32_t> eids(M * K);
      std::vector<float> ewts(M * K);
      std::vector<uint32_t> drop(M * K, 0u);
      for (uint32_t t = 0u; t < M; ++t) {
        for (uint32_t s = 0u; s < K; ++s) {
          eids[t * K + s] = (t * 3u + s * 5u) % E.n;
          ewts[t * K + s] = 0.1f * static_cast<float>(s + 1u);
          if (t > 0u && s == K - 1u) drop[t * K + s] = 1u;
        }
      }
      const auto got = run_fused_pipeline(E, eids, ewts, M, K, xm, 0u, drop.data());
      const auto ref =
          ref_full_union(E, eids.data(), ewts.data(), M, K, xm.data(), 0u, drop.data());
      worst = std::max(worst, rel_l2_err(got.data(), ref.data(), size_t(M) * kD));
    }
  }
  std::printf("  worst rel_l2_err across M = 1..7 & budgeted drops: %.2e\n", worst);
  ASSERT_TRUE(worst < 6.0e-3);
}

ARCJET_TEST(hetero_partial_i_active_320_parity) {
  // Verify hetero GPU slice i_active = 320 (2 full 128-unit parts + 1 half 64-unit part = 3 parts)
  // evaluates strictly channels [0, 320) and ignores channels [320, 512) even when [320, 512)
  // contains huge weights!
  Experts E(4u, 505u);
  constexpr uint32_t M = 5u;
  constexpr uint32_t K = 2u;
  const auto x = make_rows(M, 606u);

  std::vector<uint32_t> eids(M * K);
  std::vector<float> ewts(M * K);
  for (uint32_t t = 0u; t < M; ++t) {
    eids[t * K + 0u] = t % 3u;
    eids[t * K + 1u] = 3u;  // cnt = 5 on expert 3 with i_active = 320!
    ewts[t * K + 0u] = 0.6f;
    ewts[t * K + 1u] = 0.4f;
  }

  const auto got_320 = run_fused_pipeline(E, eids, ewts, M, K, x, 320u);
  const auto ref_320 = ref_full_union(E, eids.data(), ewts.data(), M, K, x.data(), 320u);
  const auto ref_512 = ref_full_union(E, eids.data(), ewts.data(), M, K, x.data(), 512u);

  const double err_vs_320 = rel_l2_err(got_320.data(), ref_320.data(), size_t(M) * kD);
  const double err_vs_512 = rel_l2_err(got_320.data(), ref_512.data(), size_t(M) * kD);
  std::printf("  i_active=320 err vs 320-ref: %.2e (vs 512-ref: %.2e)\n", err_vs_320, err_vs_512);
  ASSERT_TRUE(err_vs_320 < 6.0e-3);
  ASSERT_TRUE(err_vs_512 > 0.1);  // confirms [320, 512) was genuinely excluded
}

ARCJET_TEST(hetero_compact_320_view_parity) {
  // Live zero-duplication hetero (weights.cpp:3482-3486) passes compact 320-wide W4_XE(g32) views:
  // gate/up = 320x2048 (p1=327680 B, p2=40960 B, min_stride=368640 B),
  // down    = 2048x320 (p1=327680 B, p2=40960 B, p3=40960 B, min_stride=409600 B, kb32=10).
  const Experts E320(6u, 616u, 320u);
  const auto g320 = make_view(E320.g.p, 320u, kD, false, E320.gu_stride);
  const auto u320 = make_view(E320.u.p, 320u, kD, false, E320.up_stride);
  const auto d320 = make_view(E320.d.p, kD, 320u, true, E320.dn_stride);

  for (uint32_t M = 1u; M <= 7u; ++M) {
    ASSERT_TRUE(mtp::moe_w4_fused_simt_supported(g320, u320, d320, M, 8u, 320u));
    ASSERT_TRUE(mtp::moe_w4_fused_simt_supported(g320, u320, d320, M, 8u, 0u));
    ASSERT_TRUE(mtp::moe_w4_fused_simt_selected(g320, u320, d320, M, 8u, 320u));
    ASSERT_TRUE(mtp::moe_w4_fused_simt_selected(g320, u320, d320, M, 8u, 0u));
  }
  ASSERT_TRUE(!mtp::moe_w4_fused_simt_supported(g320, u320, d320, 4u, 8u, 512u));

  constexpr uint32_t M = 6u;
  constexpr uint32_t K = 4u;
  const auto x = make_rows(M, 626u);
  std::vector<uint32_t> eids(M * K);
  std::vector<float> ewts(M * K);
  for (uint32_t t = 0u; t < M; ++t) {
    for (uint32_t s = 0u; s < K; ++s) {
      eids[t * K + s] = (t * 2u + s) % E320.n;
      ewts[t * K + s] = 0.25f;
    }
  }
  const auto got_ia320 = run_fused_pipeline(E320, eids, ewts, M, K, x, 320u);
  const auto got_ia0 = run_fused_pipeline(E320, eids, ewts, M, K, x, 0u);
  const auto ref = ref_full_union(E320, eids.data(), ewts.data(), M, K, x.data(), 320u);
  ASSERT_EQ(std::memcmp(got_ia320.data(), got_ia0.data(), got_ia320.size() * sizeof(float)), 0);
  const double err = rel_l2_err(got_ia320.data(), ref.data(), size_t(M) * kD);
  std::printf("  compact 320x2048/2048x320 view rel_l2_err: %.2e\n", err);
  ASSERT_TRUE(err < 6.0e-3);
}

ARCJET_TEST(launch_tasks_unbudgeted_root_pinning_and_duplicate_ids) {
  // 1. budgeted == false (budgeted_weights_dev == nullptr) + budget > 0:
  //    moe_build_expert_union runs unbudgeted (all 20 unique experts kept), so launch_tasks MUST
  //    NOT cap max_u by budget=2!
  {
    const Experts E(24u, 910u);
    constexpr uint32_t M = 4u;
    constexpr uint32_t K = 8u;
    const auto x = make_rows(M, 911u);
    std::vector<uint32_t> eids(M * K);
    std::vector<float> ewts(M * K, 0.125f);
    for (uint32_t idx = 0u; idx < M * K; ++idx) {
      eids[idx] = idx % 20u;  // 20 unique experts active
    }
    const auto got = run_fused_pipeline(E, eids, ewts, M, K, x, /*i_active=*/0u,
                                        /*drop_mask=*/nullptr, /*budget=*/2u,
                                        /*use_budgeted_weights=*/false);
    const auto ref = ref_full_union(E, eids.data(), ewts.data(), M, K, x.data(), 0u);
    const double err = rel_l2_err(got.data(), ref.data(), size_t(M) * kD);
    std::printf("  unbudgeted with budget=2 rel_l2_err: %.2e\n", err);
    ASSERT_TRUE(err < 6.0e-3);
  }

  // 2. budgeted == true + budget < top_k root-row pinning:
  //    Row 0 selects 8 distinct experts (0..7); budget = 2 < top_k = 8.
  //    mtp_expert_union_build_budgeted_kernel pins ALL 8 root experts (num_unique = 8, ntask = 32),
  //    and drops non-root experts 8..15 on rows 1..3 while re-normalizing surviving weights!
  {
    const Experts E(16u, 912u);
    constexpr uint32_t M = 4u;
    constexpr uint32_t K = 8u;
    const auto x = make_rows(M, 913u);
    std::vector<uint32_t> eids(M * K);
    std::vector<float> ewts(M * K, 0.125f);
    for (uint32_t s = 0u; s < K; ++s) {
      eids[0u * K + s] = s;  // root row pins experts 0..7
    }
    for (uint32_t t = 1u; t < M; ++t) {
      for (uint32_t s = 0u; s < K; ++s) {
        // First 2 slots hit pinned root experts 0, 1; remaining 6 slots hit non-root 8..13 (pruned!)
        eids[t * K + s] = (s < 2u) ? s : (6u + s);
      }
    }
    std::vector<float> bud_w;
    const auto got = run_fused_pipeline(E, eids, ewts, M, K, x, /*i_active=*/0u,
                                        /*drop_mask=*/nullptr, /*budget=*/2u,
                                        /*use_budgeted_weights=*/true, &bud_w);
    std::vector<uint32_t> drop(M * K, 0u);
    for (uint32_t t = 1u; t < M; ++t) {
      for (uint32_t s = 2u; s < K; ++s) drop[t * K + s] = 1u;
    }
    const auto ref =
        ref_full_union(E, eids.data(), bud_w.data(), M, K, x.data(), 0u, drop.data());
    const double err = rel_l2_err(got.data(), ref.data(), size_t(M) * kD);
    std::printf("  budgeted root-row pinning (budget=2 < top_k=8) rel_l2_err: %.2e\n", err);
    ASSERT_TRUE(err < 6.0e-3);
  }

  // 3. Duplicate expert IDs / top_k > num_experts:
  //    M = 4, top_k = 8, num_experts = 2, all 32 pairs routed to expert 0 -> pcnt[0] = 32 -> 8
  //    chunks = 32 quarter-tasks even though M <= 4 and max_u <= 2!
  {
    const Experts E(2u, 914u);
    constexpr uint32_t M = 4u;
    constexpr uint32_t K = 8u;
    const auto x = make_rows(M, 915u);
    const std::vector<uint32_t> eids(M * K, 0u);
    const std::vector<float> ewts(M * K, 0.125f);
    const auto got = run_fused_pipeline(E, eids, ewts, M, K, x);
    const auto ref = ref_full_union(E, eids.data(), ewts.data(), M, K, x.data(), 0u);
    const double err = rel_l2_err(got.data(), ref.data(), size_t(M) * kD);
    std::printf("  duplicate expert IDs (pcnt=32 > M=4) rel_l2_err: %.2e\n", err);
    ASSERT_TRUE(err < 6.0e-3);
  }
}

ARCJET_TEST(zero_nan_inf_outliers_and_zero_atomic_determinism) {
  const Experts E(2u, 707u);
  constexpr uint32_t M = 7u;
  constexpr uint32_t K = 2u;
  auto x = make_rows(M, 808u);

  std::vector<uint32_t> eids(M * K);
  std::vector<float> ewts(M * K);
  for (uint32_t t = 0u; t < M; ++t) {
    eids[t * K + 0u] = 0u;
    eids[t * K + 1u] = 1u;
    ewts[t * K + 0u] = 0.7f;
    ewts[t * K + 1u] = 0.3f;
  }

  const auto clean1 = run_fused_pipeline(E, eids, ewts, M, K, x);
  const auto clean2 = run_fused_pipeline(E, eids, ewts, M, K, x);
  // Zero atomics -> repeated 512-thread runs MUST be 100% bit-identical!
  ASSERT_EQ(std::memcmp(clean1.data(), clean2.data(), clean1.size() * sizeof(float)), 0);

  auto bad = x;
  std::fill_n(&bad[1u * kD], kD, 0.0f);                           // row 1: all zero
  bad[2u * kD + 77u] = std::numeric_limits<float>::quiet_NaN();   // row 2: single NaN
  bad[3u * kD + 2047u] = -std::numeric_limits<float>::infinity(); // row 3: single -Inf
  for (uint32_t k = 0u; k < kD; ++k) {
    bad[4u * kD + k] *= 1.0e12f;                                  // row 4: huge finite
    bad[5u * kD + k] *= 1.0e-12f;                                 // row 5: tiny finite
  }
  bad[6u * kD + 9u] = 1000.0f;                                    // row 6: 1000-sigma outlier

  const auto out = run_fused_pipeline(E, eids, ewts, M, K, bad);
  const auto ref = ref_full_union(E, eids.data(), ewts.data(), M, K, bad.data());

  for (uint32_t d = 0u; d < kD; ++d) {
    // Row 0 shares the exact same KM=4 task chunk with rows 1, 2 (NaN), 3 (-Inf) and stays bit-identical!
    ASSERT_EQ(out[0u * kD + d], clean1[0u * kD + d]);
    ASSERT_EQ(out[1u * kD + d], 0.0f);
    ASSERT_TRUE(std::isnan(out[2u * kD + d]));
    ASSERT_TRUE(std::isnan(out[3u * kD + d]));
  }
  ASSERT_TRUE(rel_l2_err(&out[4u * kD], &ref[4u * kD], kD) < 6.0e-3);
  ASSERT_TRUE(rel_l2_err(&out[5u * kD], &ref[5u * kD], kD) < 6.0e-3);
  const double outlier_err = rel_l2_err(&out[6u * kD], &ref[6u * kD], kD);
  std::printf("  1000-sigma outlier row rel_l2_err: %.2e\n", outlier_err);
  ASSERT_TRUE(outlier_err < 6.0e-3);
}

int main(int argc, char** argv) {
  if (argc == 3 && std::strcmp(argv[1], "--switch-check") == 0) {
    return run_switch_subtest(argv[2]);
  }
  return arcjet_test::run_all(argc, argv);
}
