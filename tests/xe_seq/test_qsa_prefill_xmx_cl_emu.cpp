// Host emulation of `qsa_prefill_gqa8_xmx_q8g32_kernel` against the production SIMD prefill attention.

#include "test_harness.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "arcjet/cpu_ops.h"
#include "cl_xmx_cpu_shim.h"

// Helpers defined at top of qsa_fused.cl used by the extracted kernels:
inline float sigmoid_f(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float u16_to_f32(ushort h) { return (float)as_half(h); }
inline ushort f32_to_u16(float f) { return as_ushort((half)f); }
inline uint float_to_sortable_u32(float f) {
  const uint bits = as_uint(f + 0.0f);
  return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

#include "qsa_t39_kernels.inc"


#define restrict
#define QX_CPU_EMULATION
#define QX_LANE(V, P, J) ((void)(V), (P)[(J)])
#define reqd_work_group_size(x, y, z)
inline half4 convert_half4(uchar4 v) { return {half(float(v.x)), half(float(v.y)), half(float(v.z)), half(float(v.w))}; }
inline half2 convert_half2(float2 v) { return {half(v.x), half(v.y)}; }
inline half4 operator*(half4 a, half b) {
  const float f = float(b);
  return {half(float(a.x) * f), half(float(a.y) * f), half(float(a.z) * f), half(float(a.w) * f)};
}
inline float8 as_float8(uint8 v) {
  return {as_float(v.s0), as_float(v.s1), as_float(v.s2), as_float(v.s3),
          as_float(v.s4), as_float(v.s5), as_float(v.s6), as_float(v.s7)};
}
inline int32_t sub_group_broadcast(int32_t v, uint lane) {
  return static_cast<int32_t>(sub_group_broadcast(static_cast<uint>(v), lane));
}
inline uchar4 intel_sub_group_block_read_uc4(const uchar* p) {
  const uint l = get_sub_group_local_id();
  return {p[l], p[8u + l], p[16u + l], p[24u + l]};
}
inline float4 operator-(float4 a) { return {-a.x, -a.y, -a.z, -a.w}; }
inline float4 exp(float4 a) { return {std::exp(a.x), std::exp(a.y), std::exp(a.z), std::exp(a.w)}; }
// The matrix unit with and without subnormal FP16 inputs: the result may not depend on it.
bool g_flush_subnormals = false;
inline int8 flush_f16(int8 v) {
  int32_t* w = &v.s0;
  for (int i = 0; i < 8; ++i) {
    uint32_t u = static_cast<uint32_t>(w[i]);
    if ((u & 0x7C00u) == 0u) u &= ~0x3FFu;
    if ((u & 0x7C000000u) == 0u) u &= ~0x3FF0000u;
    w[i] = static_cast<int32_t>(u);
  }
  return v;
}
inline float8 qx_mad(int8 a, int8 b, float8 acc) {
  if (g_flush_subnormals) return intel_sub_group_f16_f16_matrix_mad_k16(flush_f16(a), flush_f16(b), acc);
  return intel_sub_group_f16_f16_matrix_mad_k16(a, b, acc);
}
#define intel_sub_group_f16_f16_matrix_mad_k16 qx_mad
#include "qsa_prefill_xmx.inc"
#undef intel_sub_group_f16_f16_matrix_mad_k16
#undef restrict

namespace {

std::vector<float> rand_f32(size_t n, uint32_t seed, float lo = -0.45f, float hi = 0.45f) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<float> v(n);
  for (auto& x : v) x = dist(rng);
  return v;
}

void quantize_kv_q8g32(const std::vector<float>& src, uint32_t rows, uint32_t num_kv_heads,
                       uint32_t head_dim, std::vector<uint8_t>& dst) {
  const uint32_t num_groups = head_dim / 32u;
  const uint32_t head_bytes = head_dim + num_groups * 4u;
  dst.assign(static_cast<size_t>(rows) * num_kv_heads * head_bytes, 0u);
  for (uint32_t r = 0; r < rows; ++r) {
    for (uint32_t h = 0; h < num_kv_heads; ++h) {
      const float* sh = src.data() + (static_cast<size_t>(r) * num_kv_heads + h) * head_dim;
      uint8_t* dh = dst.data() + (static_cast<size_t>(r) * num_kv_heads + h) * head_bytes;
      uint16_t* sm = reinterpret_cast<uint16_t*>(dh + head_dim);
      for (uint32_t g = 0; g < num_groups; ++g) {
        float gmin = sh[g * 32u];
        float gmax = gmin;
        for (uint32_t i = 1; i < 32u; ++i) {
          gmin = std::fmin(gmin, sh[g * 32u + i]);
          gmax = std::fmax(gmax, sh[g * 32u + i]);
        }
        const uint16_t h_sc = cl_xmx_detail::f32_to_f16_rne((gmax - gmin) / 255.0f);
        const uint16_t h_mn = cl_xmx_detail::f32_to_f16_rne(gmin);
        const float f_sc = cl_xmx_detail::f16_to_f32_exact(h_sc);
        const float f_mn = cl_xmx_detail::f16_to_f32_exact(h_mn);
        const float inv = (f_sc > 0.0f) ? (1.0f / f_sc) : 0.0f;
        sm[g * 2u + 0u] = h_sc;
        sm[g * 2u + 1u] = h_mn;
        for (uint32_t i = 0; i < 32u; ++i) {
          float q = std::rint((sh[g * 32u + i] - f_mn) * inv);
          q = std::clamp(q, 0.0f, 255.0f);
          dh[g * 32u + i] = static_cast<uint8_t>(q);
        }
      }
    }
  }
}


}  // namespace

ARCJET_TEST(qsa_prefill_xmx_matches_simd_kernel) {
  constexpr uint32_t HQ = 16, HKV = 2, HD = 256, QDIM = HQ * HD;
  struct Case {
    uint32_t pos0, T, max_blocks, compact;
    float spread;  // query size: large values give a peaked softmax and a moving maximum
  };
  // Dense: first token, chunk edges at 256 and 512, several chunks. Sparse: open tail of 0..3 tokens,
  // selections that point past the last complete block.
  const Case cases[] = {{0u, 5u, 512u, 0u, 0.3f}, {253u, 5u, 512u, 0u, 4.0f}, {700u, 2u, 512u, 0u, 1.0f},
                        {900u, 6u, 100u, 1u, 0.3f}, {1300u, 3u, 40u, 1u, 4.0f}};
  for (const Case& c : cases) {
    const uint32_t len = c.pos0 + c.T;
    const auto q = rand_f32(size_t(c.T) * QDIM, 11u + c.pos0, -c.spread, c.spread);
    const auto g = rand_f32(size_t(c.T) * QDIM, 12u + c.pos0, -2.0f, 2.0f);
    std::vector<uint8_t> k8, v8;
    quantize_kv_q8g32(rand_f32(size_t(len) * HKV * HD, 13u + c.pos0), len, HKV, HD, k8);
    quantize_kv_q8g32(rand_f32(size_t(len) * HKV * HD, 14u + c.pos0), len, HKV, HD, v8);
    std::vector<uint32_t> sel(size_t(c.T) * c.max_blocks), cnt(c.T);
    std::mt19937 rng(15u + c.pos0);
    for (uint32_t t = 0u; t < c.T; ++t) {
      cnt[t] = c.max_blocks - t;
      for (uint32_t b = 0u; b < c.max_blocks; ++b) {
        sel[size_t(t) * c.max_blocks + b] = (b % 17u == 5u) ? 100000u : rng() % ((c.pos0 + t + 1u) / 4u + 1u);
      }
    }
    const size_t n = size_t(c.T) * QDIM;
    std::vector<float> pre_a(n), gat_a(n), pre_b(n + 8u), gat_b(n + 8u);
    cl_xmx::launch_nd(c.T * HKV, 1u, 128u, 16u, [&] {
      qsa_flash_prefill_gqa_compact_q8g32_kernel(q.data(), g.data(), k8.data(), v8.data(), sel.data(),
                                                 cnt.data(), pre_a.data(), gat_a.data(), c.pos0, c.T,
                                                 HQ, HKV, HD, 4u, c.max_blocks, c.compact);
    });
    cl_xmx::launch_nd(c.T * HKV, 1u, 256u, 8u, [&] {
      qsa_prefill_gqa8_xmx_q8g32_kernel(q.data(), g.data(), k8.data(), v8.data(), sel.data(), cnt.data(),
                                        pre_b.data(), gat_b.data(), c.pos0, c.T, HKV, c.max_blocks,
                                        c.compact);
    });
    double worst = 0.0;
    for (uint32_t r = 0u; r < c.T * HQ; ++r) {
      double e = 0.0, s = 0.0, eg = 0.0, sg = 0.0;
      for (uint32_t i = 0u; i < HD; ++i) {
        const size_t o = size_t(r) * HD + i;
        e += std::pow(double(pre_a[o]) - pre_b[o], 2);
        s += std::pow(double(pre_a[o]), 2);
        eg += std::pow(double(gat_a[o]) - gat_b[o], 2);
        sg += std::pow(double(gat_a[o]), 2);
      }
      worst = std::max({worst, std::sqrt(e / s), std::sqrt(eg / sg)});
    }
    std::printf("pos0=%u T=%u compact=%u: worst head error %.2e\n", c.pos0, c.T, c.compact, worst);
    ASSERT_TRUE(worst < 5.0e-4);
    for (size_t i = n; i < n + 8u; ++i) ASSERT_EQ(gat_b[i], 0.0f);
  }
}

// Both kernels against a double-precision softmax over the same cache codes, for one token far into the
// text. The old kernel works in FP32 throughout; the new one must not add an error of its own that is
// visible next to the 8-bit cache (about 4e-3), whatever the size of the values.
ARCJET_TEST(qsa_prefill_xmx_error_against_double) {
  constexpr uint32_t HQ = 16, HKV = 2, HD = 256, QDIM = HQ * HD;
  struct Case {
    uint32_t pos0;
    float spread, vmid, vhalf;  // query size; values are vmid +- vhalf
  };
  const Case cases[] = {{2000u, 0.3f, 0.0f, 0.45f},  {2000u, 0.3f, 0.0f, 0.1f},     {2000u, 0.3f, 0.0f, 0.03f},
                        {2000u, 0.3f, 0.0f, 0.01f},  {2000u, 2.0f, 0.0f, 0.01f},    {2000u, 0.3f, 0.0f, 0.0001f},  {4000u, 0.3f, 0.0f, 0.01f},
                        {4003u, 4.0f, 0.0f, 0.1f},   {2000u, 0.3f, 3.0f, 0.1f},     {2000u, 0.3f, 0.0f, 100.0f},
                        {2000u, 0.3f, 0.0f, 60000.0f}, {300u, 4.0f, 0.0f, 65000.0f}};
  double worst_new = 0.0;
  for (const Case& c : cases) {
    const uint32_t len = c.pos0 + 1u;
    const auto q = rand_f32(QDIM, 21u + c.pos0, -c.spread, c.spread);
    const auto g = rand_f32(QDIM, 22u + c.pos0, -2.0f, 2.0f);
    std::vector<uint8_t> k8, v8;
    quantize_kv_q8g32(rand_f32(size_t(len) * HKV * HD, 23u + c.pos0), len, HKV, HD, k8);
    quantize_kv_q8g32(rand_f32(size_t(len) * HKV * HD, 24u + c.pos0, c.vmid - c.vhalf, c.vmid + c.vhalf), len, HKV, HD, v8);
    const auto decode = [&](const std::vector<uint8_t>& b, uint32_t r, uint32_t h, uint32_t i) {
      const uint8_t* row = b.data() + (size_t(r) * HKV + h) * 288u;
      uint16_t m[2];
      std::memcpy(m, row + 256u + size_t(i / 32u) * 4u, 4u);
      return double(cl_xmx_detail::f16_to_f32_exact(m[0])) * row[i] + double(cl_xmx_detail::f16_to_f32_exact(m[1]));
    };
    std::vector<uint32_t> sel(1u), cnt(1u);
    std::vector<float> pre_a(QDIM), gat_a(QDIM), pre_b(QDIM), gat_b(QDIM), pre_c(QDIM);
    cl_xmx::launch_nd(HKV, 1u, 128u, 16u, [&] {
      qsa_flash_prefill_gqa_compact_q8g32_kernel(q.data(), g.data(), k8.data(), v8.data(), sel.data(), cnt.data(),
                                                 pre_a.data(), gat_a.data(), c.pos0, 1u, HQ, HKV, HD, 4u, 1u, 0u);
    });
    cl_xmx::launch_nd(HKV, 1u, 256u, 8u, [&] {
      qsa_prefill_gqa8_xmx_q8g32_kernel(q.data(), g.data(), k8.data(), v8.data(), sel.data(), cnt.data(), pre_b.data(),
                                        gat_b.data(), c.pos0, 1u, HKV, 1u, 0u);
    });
    g_flush_subnormals = true;
    cl_xmx::launch_nd(HKV, 1u, 256u, 8u, [&] {
      qsa_prefill_gqa8_xmx_q8g32_kernel(q.data(), g.data(), k8.data(), v8.data(), sel.data(), cnt.data(), pre_c.data(),
                                        gat_b.data(), c.pos0, 1u, HKV, 1u, 0u);
    });
    g_flush_subnormals = false;
    double ea = 0.0, eb = 0.0, ec = 0.0;
    for (uint32_t h = 0u; h < HQ; ++h) {
      const float* qh = q.data() + size_t(h) * HD;
      std::vector<double> w(len), ref(HD);
      double mx = -1e300, l = 0.0, e_old = 0.0, e_new = 0.0, e_ftz = 0.0, n = 0.0;
      for (uint32_t r = 0u; r < len; ++r) {
        for (uint32_t i = 0u; i < HD; ++i) w[r] += qh[i] * decode(k8, r, h / 8u, i) / 16.0;
        mx = std::max(mx, w[r]);
      }
      for (double& x : w) l += (x = std::exp(x - mx));
      for (uint32_t r = 0u; r < len; ++r) {
        for (uint32_t i = 0u; i < HD; ++i) ref[i] += w[r] / l * decode(v8, r, h / 8u, i);
      }
      for (uint32_t i = 0u; i < HD; ++i) {
        const size_t o = size_t(h) * HD + i;
        e_old += std::pow(pre_a[o] - ref[i], 2);
        e_new += std::pow(pre_b[o] - ref[i], 2);
        e_ftz += std::pow(pre_c[o] - ref[i], 2);
        n += ref[i] * ref[i];
      }
      ea = std::max(ea, std::sqrt(e_old / n));
      eb = std::max(eb, std::sqrt(e_new / n));
      ec = std::max(ec, std::sqrt(e_ftz / n));
    }
    std::printf("positions=%u q=%g values=%g+-%g: old %.1e, new %.1e, flushing %.1e\n", len, double(c.spread), double(c.vmid), double(c.vhalf), ea, eb, ec);
    worst_new = std::max({worst_new, std::isfinite(eb) ? eb : 1e9, std::isfinite(ec) ? ec : 1e9});
  }
  ASSERT_TRUE(worst_new < 2.0e-4);
}

// Tail positions with p == QX_INVALID must not read position 0's (BOS sink) scale/offset into y2/e2.
ARCJET_TEST(qsa_prefill_xmx_bos_sink_does_not_corrupt_small_tail) {
  constexpr uint32_t HQ = 16, HKV = 2, HD = 256, QDIM = HQ * HD;
  constexpr uint32_t pos0 = 2000u, len = pos0 + 1u;  // tail chunk has 1 valid + 15 QX_INVALID lanes
  const auto q = rand_f32(QDIM, 301u, -0.3f, 0.3f);
  const auto g = rand_f32(QDIM, 302u, -1.0f, 1.0f);
  auto kf = rand_f32(size_t(len) * HKV * HD, 303u, -0.5f, 0.5f);
  auto vf = rand_f32(size_t(len) * HKV * HD, 304u, -1.0e-4f, 1.0e-4f);
  // Make position 0 a large BOS value sink (~60,000) while keeping its key strongly anti-aligned so w[0] ~ 0.
  for (uint32_t h = 0u; h < HKV; ++h) {
    for (uint32_t i = 0u; i < HD; ++i) {
      vf[(size_t(0u) * HKV + h) * HD + i] = ((i & 1u) ? 60000.0f : -60000.0f);
      kf[(size_t(0u) * HKV + h) * HD + i] = (q[size_t(h * 8u) * HD + i] >= 0.0f) ? -6.0f : 6.0f;
    }
    // Strongly favor position pos0 (the single valid slot in the partial 16-position tail tile).
    for (uint32_t i = 0u; i < HD; ++i) {
      kf[(size_t(pos0) * HKV + h) * HD + i] = (q[size_t(h * 8u) * HD + i] >= 0.0f) ? 6.0f : -6.0f;
    }
  }
  std::vector<uint8_t> k8, v8;
  quantize_kv_q8g32(kf, len, HKV, HD, k8);
  quantize_kv_q8g32(vf, len, HKV, HD, v8);
  const auto decode = [&](const std::vector<uint8_t>& b, uint32_t r, uint32_t h, uint32_t i) {
    const uint8_t* row = b.data() + (size_t(r) * HKV + h) * 288u;
    uint16_t m[2];
    std::memcpy(m, row + 256u + size_t(i / 32u) * 4u, 4u);
    return double(cl_xmx_detail::f16_to_f32_exact(m[0])) * row[i] + double(cl_xmx_detail::f16_to_f32_exact(m[1]));
  };
  std::vector<uint32_t> sel(1u), cnt(1u);
  std::vector<float> pre(QDIM), gat(QDIM);
  g_flush_subnormals = true;
  cl_xmx::launch_nd(HKV, 1u, 256u, 8u, [&] {
    qsa_prefill_gqa8_xmx_q8g32_kernel(q.data(), g.data(), k8.data(), v8.data(), sel.data(), cnt.data(), pre.data(),
                                      gat.data(), pos0, 1u, HKV, 1u, 0u);
  });
  g_flush_subnormals = false;
  double worst = 0.0;
  for (uint32_t h = 0u; h < HQ; h += 8u) {  // check head 0 of each KV group (focused on pos0)
    const float* qh = q.data() + size_t(h) * HD;
    std::vector<double> w(len), ref(HD);
    double mx = -1e300, l = 0.0, e = 0.0, n = 0.0;
    for (uint32_t r = 0u; r < len; ++r) {
      for (uint32_t i = 0u; i < HD; ++i) w[r] += qh[i] * decode(k8, r, h / 8u, i) / 16.0;
      mx = std::max(mx, w[r]);
    }
    for (double& x : w) l += (x = std::exp(x - mx));
    for (uint32_t r = 0u; r < len; ++r) {
      for (uint32_t i = 0u; i < HD; ++i) ref[i] += w[r] / l * decode(v8, r, h / 8u, i);
    }
    for (uint32_t i = 0u; i < HD; ++i) {
      e += std::pow(pre[size_t(h) * HD + i] - ref[i], 2);
      n += ref[i] * ref[i];
    }
    worst = std::max(worst, std::sqrt(e / n));
  }
  std::printf("bos_sink_small_tail worst=%.2e\n", worst);
  ASSERT_TRUE(std::isfinite(worst) && worst < 5.0e-4);
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
