// T06: runs the production text of xe_moe_w4_dpas.cl on CPU threads against an FP64 reference computed
// from the packer's own W4_XE decoder, for every expert multiplicity 1..16 and M = 2..16.
#include "test_harness.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <map>
#include <random>
#include <vector>

#include "arcjet/repack_xe.h"
#include "cl_emu_types.h"
#include "xe_moe_w4_dpas.h"

using arcjet::ArcjetDType;
using arcjet::xe::QuantMatrixView;
namespace mtp = arcjet::xe::mtp;

namespace {
constexpr uint32_t D = 2048u, I = 512u;
constexpr uint64_t kPad = 4096u;  // extra bytes after every expert, filled with garbage
constexpr uint64_t kGuStride = 589824u + kPad, kUpStride = kGuStride + kPad, kDnStride = 655360u + kPad;

template <class T> struct Aligned {  // 64-byte aligned, like USM allocations
  std::vector<uint8_t> raw;
  T* p = nullptr;
  explicit Aligned(size_t n, uint8_t fill = 0u) : raw(n * sizeof(T) + 64u, fill) {
    p = reinterpret_cast<T*>((reinterpret_cast<uintptr_t>(raw.data()) + 63u) & ~uintptr_t{63u});
  }
};

struct Experts {
  uint32_t n;
  Aligned<uint8_t> g, u, d;
  std::vector<std::vector<float>> rg, ru, rd;  // decoded by the packer's reference decoder
  explicit Experts(uint32_t count, uint32_t seed)
      : n(count), g(count * kGuStride, 0xA5), u(count * kUpStride, 0xA5), d(count * kDnStride, 0xA5) {
    std::mt19937 rng(seed);
    for (uint32_t e = 0; e < n; ++e) {
      rg.push_back(one(rng, g.p + e * kGuStride, I, D, false));
      ru.push_back(one(rng, u.p + e * kUpStride, I, D, false));
      rd.push_back(one(rng, d.p + e * kDnStride, D, I, true));
    }
  }
  static std::vector<float> one(std::mt19937& rng, uint8_t* dst, uint32_t rows, uint32_t cols, bool asym) {
    std::normal_distribution<float> nd(asym ? 0.004f : 0.0f, 0.02f);
    std::vector<float> w(size_t(rows) * cols), out;
    for (auto& v : w) v = nd(rng);
    std::vector<uint8_t> pk;
    arcjet::pack::QuantizeOptions q;
    q.asymmetric_w4 = asym;
    ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(ArcjetDType::W4_XE, 32, rows, cols, w.data(), pk, q).ok());
    ASSERT_EQ(pk.size(), size_t(asym ? 655360u : 589824u));
    std::copy(pk.begin(), pk.end(), dst);
    ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(ArcjetDType::W4_XE, 32, rows, cols, pk.data(), out, asym).ok());
    return out;
  }
};

struct Case {
  uint32_t M = 0;
  std::vector<uint32_t> uniq, off, cnt, tok;  // expert-union tables
};

/// Per-pair outputs [pairs][2048] of the kernels under test.
std::vector<float> run(const Experts& E, const Case& c, const std::vector<float>& x) {
  const uint32_t pairs = uint32_t(c.tok.size()), nu = uint32_t(c.uniq.size());
  Aligned<float> xa(size_t(c.M) * D), out(size_t(pairs) * D);
  std::copy(x.begin(), x.end(), xa.p);
  // Same carving as the engine, inside a buffer of the engine's size; garbage-filled to catch reads of unwritten data.
  const uint32_t rows = std::max(c.M, (pairs + 7u) / 8u);
  Aligned<float> mid(size_t(rows) * 8u * I, 0xCD);
  const auto b = mtp::moe_w4_dpas_buffers(mid.p, rows, 8u);
  ASSERT_TRUE(b.bytes <= size_t(rows) * 8u * I * 4u);
  cl_xmx::launch_nd(1u, c.M, 256u, 8u, [&] { moe_emu::moe_w4_dpas_prep_x(xa.p, b.x_a, b.x_q); });
  // One launch row past the table on purpose: the kernels must return early there.
  cl_xmx::launch_nd(8u, nu + 1u, 128u, 8u, [&] {
    moe_emu::moe_w4_dpas_gate_up(E.g.p, E.u.p, kGuStride, kUpStride, c.uniq.data(), c.off.data(), c.cnt.data(),
                                 c.tok.data(), &nu, b.x_a, b.x_q, b.h_a, b.h_q, b.h_sum);
  });
  cl_xmx::launch_nd(32u, nu + 1u, 64u, 8u, [&] {
    moe_emu::moe_w4_dpas_down_asym(E.d.p, kDnStride, c.uniq.data(), c.off.data(), c.cnt.data(), &nu, b.h_a, b.h_q,
                                   b.h_sum, out.p);
  });
  return {out.p, out.p + size_t(pairs) * D};
}

std::vector<double> reference(const Experts& E, uint32_t e, const float* x) {
  std::vector<double> h(I), y(D);
  for (uint32_t i = 0; i < I; ++i) {
    double g = 0, u = 0;
    for (uint32_t k = 0; k < D; ++k) { g += double(E.rg[e][i * D + k]) * x[k]; u += double(E.ru[e][i * D + k]) * x[k]; }
    h[i] = g / (1.0 + std::exp(-g)) * u;
  }
  for (uint32_t n = 0; n < D; ++n)
    for (uint32_t i = 0; i < I; ++i) y[n] += double(E.rd[e][n * I + i]) * h[i];
  return y;
}

double rel_err(const float* a, const std::vector<double>& b) {
  double e = 0, s = 0;
  for (size_t i = 0; i < b.size(); ++i) { e += (a[i] - b[i]) * (a[i] - b[i]); s += b[i] * b[i]; }
  const double r = std::sqrt(e / s);
  return std::isfinite(r) ? r : std::numeric_limits<double>::infinity();  // std::max() would drop a NaN
}

std::vector<float> rows(uint32_t M, uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> x(size_t(M) * D);
  for (auto& v : x) v = nd(rng);
  return x;
}

double worst(const Experts& E, const Case& c, const std::vector<float>& x, const std::vector<float>& out) {
  double w = 0;
  for (size_t u = 0; u < c.uniq.size(); ++u)
    for (uint32_t j = 0; j < c.cnt[u]; ++j) {
      const uint32_t p = c.off[u] + j;
      w = std::max(w, rel_err(&out[size_t(p) * D], reference(E, c.uniq[u], &x[size_t(c.tok[p]) * D])));
    }
  return w;
}

double worst_cached(const Experts& E, const Case& c, const std::vector<float>& x,
                   const std::vector<float>& out,
                   std::map<std::pair<uint32_t, uint32_t>, std::vector<double>>& cache) {
  double w = 0;
  for (size_t u = 0; u < c.uniq.size(); ++u)
    for (uint32_t j = 0; j < c.cnt[u]; ++j) {
      const uint32_t p = c.off[u] + j;
      const std::pair<uint32_t, uint32_t> key{c.uniq[u], c.tok[p]};
      auto it = cache.find(key);
      if (it == cache.end()) {
        it = cache.emplace(key, reference(E, key.first, &x[size_t(key.second) * D])).first;
      }
      w = std::max(w, rel_err(&out[size_t(p) * D], it->second));
    }
  return w;
}

Case one_expert_all_tokens(uint32_t M) {
  Case c;
  c.M = M;
  c.uniq = {1u}; c.off = {0u}; c.cnt = {M};
  for (uint32_t t = 0; t < M; ++t) c.tok.push_back(t);
  return c;
}
QuantMatrixView view(const void* p, uint32_t r, uint32_t k, bool zp, uint64_t stride) {
  QuantMatrixView v;
  v.data = p; v.dtype = ArcjetDType::W4_XE; v.rows = r; v.cols = k; v.group_size = 32; v.has_zero_point = zp;
  v.expert_stride_bytes = stride;
  return v;
}
}  // namespace

ARCJET_TEST(multiplicity_1_to_16_padded_experts) {
  const Experts E(3u, 1u);
  Case c;
  c.M = 16u;
  for (uint32_t m = 1u; m <= 16u; ++m) {
    c.uniq.push_back(m % 3u); c.off.push_back(uint32_t(c.tok.size())); c.cnt.push_back(m);
    for (uint32_t j = 0; j < m; ++j) c.tok.push_back((j * 5u + m) % 16u);  // tokens in no special order
  }
  const auto x = rows(16u, 2u);
  const double w = worst(E, c, x, run(E, c, x));
  std::printf("  worst pair error, multiplicity 1..16: %.2e\n", w);
  ASSERT_TRUE(w < 2e-4);
}

ARCJET_TEST(m_2_to_16_first_middle_last_row) {
  const Experts E(2u, 3u);
  double w = 0;
  for (uint32_t M = 2u; M <= 16u; ++M) {
    Case c;
    c.M = M;
    c.uniq = {M % 2u}; c.off = {0u}; c.cnt = {M == 2u ? 2u : 3u};
    c.tok = (M == 2u) ? std::vector<uint32_t>{0u, 1u} : std::vector<uint32_t>{M - 1u, 0u, M / 2u};
    const auto x = rows(M, 100u + M);
    w = std::max(w, worst(E, c, x, run(E, c, x)));
  }
  std::printf("  worst pair error, M 2..16: %.2e\n", w);
  ASSERT_TRUE(w < 2e-4);
}

ARCJET_TEST(zero_nan_inf_and_extreme_rows) {
  const Experts E(2u, 5u);
  Case c = one_expert_all_tokens(8u);
  auto x = rows(8u, 6u);
  const auto clean = run(E, c, x);
  auto bad = x;
  const float inf = std::numeric_limits<float>::infinity();
  std::fill_n(&bad[1u * D], D, 0.0f);                                  // row 1: all zero
  bad[2u * D + 77u] = std::numeric_limits<float>::quiet_NaN();         // row 2: one NaN
  bad[3u * D + 2047u] = -inf;                                          // row 3: one Inf
  for (uint32_t k = 0; k < D; ++k) { bad[4u * D + k] *= 1e12f; bad[5u * D + k] *= 1e-12f; }  // rows 4, 5: huge, tiny
  bad[6u * D + 9u] = 1000.0f;                                          // row 6: one 1000-sigma outlier
  const auto out = run(E, c, bad);
  for (uint32_t n = 0; n < D; ++n) {
    ASSERT_EQ(out[0u * D + n], clean[0u * D + n]);  // neighbours of a bad row are bit-identical
    ASSERT_EQ(out[7u * D + n], clean[7u * D + n]);
    ASSERT_EQ(out[1u * D + n], 0.0f);
    ASSERT_TRUE(std::isnan(out[2u * D + n]));
    ASSERT_TRUE(std::isnan(out[3u * D + n]));
  }
  ASSERT_TRUE(rel_err(&out[4u * D], reference(E, 1u, &bad[4u * D])) < 2e-4);
  ASSERT_TRUE(rel_err(&out[5u * D], reference(E, 1u, &bad[5u * D])) < 2e-4);
  const double o = rel_err(&out[6u * D], reference(E, 1u, &bad[6u * D]));
  std::printf("  error with one 1000-sigma outlier in the row: %.2e\n", o);
  ASSERT_TRUE(o < 2e-3);
}

ARCJET_TEST(every_m_routing_patterns) {
  const Experts E(16u, 11u);  // enough experts for all-different routing at M = 16
  const auto x = rows(16u, 12u);
  std::map<std::pair<uint32_t, uint32_t>, std::vector<double>> cache;
  double w = 0;
  for (uint32_t M = 2u; M <= 16u; ++M) {
    const std::vector<float> xm(x.begin(), x.begin() + size_t(M) * D);
    {  // All-different experts: row r -> expert r.
      Case c;
      c.M = M;
      for (uint32_t r = 0; r < M; ++r) {
        c.uniq.push_back(r); c.off.push_back(r); c.cnt.push_back(1u); c.tok.push_back(r);
      }
      w = std::max(w, worst_cached(E, c, x, run(E, c, xm), cache));
    }
    {  // One expert used by every row.
      Case c = one_expert_all_tokens(M);
      w = std::max(w, worst_cached(E, c, x, run(E, c, xm), cache));
    }
    {  // Repeated experts: expert 0 serves M-1 rows and expert 1 serves the last (for M = 2,
      // both experts serve both rows so repeated multiplicity is exercised at the smallest M too).
      Case c;
      c.M = M;
      if (M == 2u) {
        c.uniq = {0u, 1u}; c.off = {0u, 2u}; c.cnt = {2u, 2u};
        c.tok = {0u, 1u, 0u, 1u};
      } else {
        c.uniq = {0u, 1u}; c.off = {0u, M - 1u}; c.cnt = {M - 1u, 1u};
        for (uint32_t r = 0; r < M; ++r) c.tok.push_back(r);
      }
      w = std::max(w, worst_cached(E, c, x, run(E, c, xm), cache));
    }
  }
  std::printf("  worst pair error, M 2..16 all routing patterns: %.2e\n", w);
  ASSERT_TRUE(w < 2e-4);
}

ARCJET_TEST(only_the_intended_shapes_are_taken) {
  Aligned<uint8_t> w(64);
  const auto g = view(w.p, I, D, false, kGuStride), d = view(w.p, D, I, true, kDnStride);
  auto no = [&](QuantMatrixView a, QuantMatrixView b, QuantMatrixView c, uint32_t M, uint32_t k, uint32_t ia) {
    ASSERT_TRUE(!mtp::moe_w4_dpas_supported(a, b, c, M, k, ia));
  };
  // Every M in 2..16 is selected; M = 0, 1 and > 16 keep today's kernels.
  for (uint32_t M = 2u; M <= 16u; ++M) ASSERT_TRUE(mtp::moe_w4_dpas_supported(g, g, d, M, 8u, 0u));
  ASSERT_TRUE(mtp::moe_w4_dpas_supported(g, g, d, 4u, 8u, I));
  no(g, g, d, 0u, 8u, 0u);
  no(g, g, d, 1u, 8u, 0u);     // M = 1 stays on today's kernels
  for (uint32_t M : {17u, 18u, 32u, 64u}) no(g, g, d, M, 8u, 0u);
  no(g, g, d, 4u, 0u, 0u);     // top_k must be positive
  no(g, g, d, 4u, 2u, 0u);     // the packed x would not fit in the h buffer
  no(g, g, d, 4u, 4u, 0u);     // same, below the minimum top_k that fits
  ASSERT_TRUE(mtp::moe_w4_dpas_supported(g, g, d, 4u, 5u, 0u));
  no(g, g, d, 4u, 8u, 1u);
  no(g, g, d, 4u, 8u, 320u);   // partial width
  no(g, g, d, 4u, 8u, 513u);
  // Group size 0 means the default 32 and is accepted for W4_XE.
  auto t = g; t.group_size = 0u;
  ASSERT_TRUE(mtp::moe_w4_dpas_supported(t, t, d, 4u, 8u, 0u));
  auto td = d; td.group_size = 0u;
  ASSERT_TRUE(mtp::moe_w4_dpas_supported(g, g, td, 4u, 8u, 0u));
  // W4_XE gate/up must be symmetric and down asymmetric, all g32.
  t = g; t.group_size = 128; no(t, g, d, 4u, 8u, 0u); no(g, t, d, 4u, 8u, 0u);
  t = g; t.group_size = 64; no(t, g, d, 4u, 8u, 0u); no(g, t, d, 4u, 8u, 0u);
  t = g; t.group_size = 16; no(t, g, d, 4u, 8u, 0u);
  t = g; t.has_zero_point = true; no(t, g, d, 4u, 8u, 0u); no(g, t, d, 4u, 8u, 0u);
  t = d; t.group_size = 128; no(g, g, t, 4u, 8u, 0u);
  t = d; t.group_size = 64; no(g, g, t, 4u, 8u, 0u);
  t = d; t.has_zero_point = false; no(g, g, t, 4u, 8u, 0u);  // symmetric down
  // Other pack formats keep today's kernels.
  auto fmt = [&](ArcjetDType dt, uint32_t gs, bool gzp, bool dzp) {
    auto a = view(w.p, I, D, gzp, kGuStride); a.dtype = dt; a.group_size = gs;
    auto b = a;
    auto c = view(w.p, D, I, dzp, kDnStride); c.dtype = dt; c.group_size = gs;
    return std::array<QuantMatrixView, 3>{a, b, c};
  };
  for (auto dt : {ArcjetDType::FP32, ArcjetDType::FP16_XE, ArcjetDType::W8_XE, ArcjetDType::Q8_0_XE,
                  ArcjetDType::IQ4_XS_XE, ArcjetDType::Q4_K_XE, ArcjetDType::Q5_K_XE, ArcjetDType::Q6_K_XE}) {
    for (bool zp : {false, true}) {
      const auto p = fmt(dt, dt == ArcjetDType::IQ4_XS_XE ? 256u : 32u, zp, zp);
      no(p[0], p[1], p[2], 4u, 8u, 0u);
    }
  }
  // Mixed formats: only all three W4_XE(g32) with symmetric gate/up and asymmetric down qualify.
  auto w8 = g; w8.dtype = ArcjetDType::W8_XE;
  auto iq4 = d; iq4.dtype = ArcjetDType::IQ4_XS_XE; iq4.group_size = 256u; iq4.has_zero_point = false;
  no(w8, g, d, 4u, 8u, 0u); no(g, w8, d, 4u, 8u, 0u); no(g, g, iq4, 4u, 8u, 0u);
  // Shapes, strides, alignment and null pointers.
  t = g; t.rows = 256u; no(t, g, d, 4u, 8u, 0u);
  t = g; t.cols = 1024u; no(t, g, d, 4u, 8u, 0u);
  t = g; t.data = nullptr; no(t, g, d, 4u, 8u, 0u);
  auto unaligned = view(w.p + 1u, I, D, false, kGuStride); no(unaligned, g, d, 4u, 8u, 0u);
  t = g; t.expert_stride_bytes = 589824u - 64u; no(t, g, d, 4u, 8u, 0u);
  t = g; t.expert_stride_bytes = kGuStride + 1u; no(t, g, d, 4u, 8u, 0u);  // not 64-byte aligned
  t = d; t.rows = 1024u; no(g, g, t, 4u, 8u, 0u);
  t = d; t.cols = 256u; no(g, g, t, 4u, 8u, 0u);
  t = d; t.expert_stride_bytes = 655360u - 64u; no(g, g, t, 4u, 8u, 0u);
  t = d; t.expert_stride_bytes = kDnStride + 1u; no(g, g, t, 4u, 8u, 0u);
  t = d; t.data = nullptr; no(g, g, t, 4u, 8u, 0u);
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
