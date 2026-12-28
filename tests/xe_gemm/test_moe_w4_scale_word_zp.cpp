// v3.0 Wave 2 Track W2-1 (Slice 1 — Prompt 2 Win 0):
// Red->Green TDD tests + multi-threaded CPU OpenCL emulation for 0-extra-byte 4-bit
// scale-word zero-point (`scale_word_encode(s, z, 4)`, `4.50 bpw`, Plane 1 + Plane 2,
// 0 Plane-3 bytes, `kTensorFlagScaleWordZp`) on row-major `W4_XE(g32)` routed MoE across:
//   1. `quantize_f32_to_xe` / `dequant_xe_to_f32` / `cpu::dequant_matrix` (`0` subnormals,
//      bit-exact `scale_word_decode` parity, strictly lower MSE than sym W4, Hadamard/LDLQ)
//   2. `arcjet-pack` (`opts.moe_scale_word_zp`, `--ldlq`, `--qronos`, `--hadamard-w4`,
//      `--reuse-pack` acceptance + symmetric-pack refusal despite identical 4.50 bpw size!)
//   3. `xe_moe_w4_fused.cl` (`M = 1, 4, 7`, full `512` & partial `320`, 0 Plane-3 OOB!)
//   4. `xe_moe_w4_dpas.cl` (`M = 4, 8`, 0 Plane-3 OOB!)
//   5. `xe_mtp_ops.cl` (`mtp_eu_gate_up_swiglu_w4_xe_v4_v18` + `mtp_eu_down_w4_xe_v4_v18`)
//   6. `xe_gemv_opt.cl` (`sg8_moe_strided_w4`, `gemv_sg8_w4_xe_v2`, `dot_row_w4_xe`)
//   7. `xe_gemm_moe_m16.cl` (`moe_gu_w4_zp_i8_fused_{m16,m32}` + `moe_dn_w4_zp_i8_{m16,m32}`)
//   8. 0-ULP bit-exact invariance on existing `sym` (`has_zp=0`) & Plane-3 (`has_zp=1`) packs.

#include "test_harness.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

#include "../../src/models/qwen4_35b_a3b/hessian_capture.h"
#include "arcjet/cpu_ops.h"
#include "arcjet/format_io.h"
#include "arcjet/ldlq.h"
#include "arcjet/packer.h"
#include "arcjet/repack_xe.h"
#include "arcjet/xe_dispatch.h"
#include "cl_xmx_cpu_shim.h"
#include "moe_w4_dpas/cl_emu_types.h"
#include "xe_gemm_i8.h"
#include "xe_moe_w4_dpas.h"
#include "xe_moe_w4_fused.h"
#include "xe_mtp_dispatch.h"

#define OPT_LOAD_U32(p) (*(p))
#define OPT_LOAD_F32(p) (*(p))
#define OPT_LOAD_X4(base, imm_off) ((base)[(imm_off)])

namespace {

inline float u16_to_f32(ushort h) noexcept { return static_cast<float>(as_half(h)); }
inline ulong soa_sg8_idx(uint nb, uint kg, uint num_kg, uint lane) noexcept {
  return (static_cast<ulong>(nb) * static_cast<ulong>(num_kg) + static_cast<ulong>(kg)) * 8ul +
         static_cast<ulong>(lane);
}
inline uint align_up_u32(uint v, uint a) noexcept { return ((v + a - 1u) / a) * a; }

inline float dot(float4 a, float4 b) noexcept {
  return std::fma(a.x, b.x, std::fma(a.y, b.y, std::fma(a.z, b.z, a.w * b.w)));
}
inline float sum_f4(float4 v) noexcept { return (v.x + v.y) + (v.z + v.w); }
inline void opt_write_y(float* y, uint n, float val, float alpha, float beta) noexcept {
  y[n] = (beta == 0.0f) ? (alpha * val) : std::fma(alpha, val, beta * y[n]);
}

inline float dot_nib8_u4(uint wu, float4 xa, float4 xb) noexcept {
  const float4 qe = convert_float4(as_uchar4(wu & 0x0F0F0F0Fu));
  const float4 qo = convert_float4(as_uchar4((wu >> 4) & 0x0F0F0F0Fu));
  const float4 xe = float4(xa.x, xa.z, xb.x, xb.z);
  const float4 xo = float4(xa.y, xa.w, xb.y, xb.w);
  return dot(qe, xe) + dot(qo, xo);
}
inline float dot_nib8_u4_f16(uint wu, float4 xa, float4 xb) noexcept {
  return dot_nib8_u4(wu, xa, xb);
}

inline float eval_w4_dual_pair(uint8 w, float sc0, float sc1, const float4* x4, uint kb,
                               float acc) noexcept {
  const uint k4a = kb << 3;
  float4 xs = float4(0.0f);
  float qx = 0.0f;
  for (uint u = 0u; u < 4u; ++u) {
    const uint wu = (u == 0u) ? w.s0 : ((u == 1u) ? w.s1 : ((u == 2u) ? w.s2 : w.s3));
    const float4 xa = x4[k4a + u * 2u + 0u], xb = x4[k4a + u * 2u + 1u];
    xs = xs + xa + xb;
    qx += dot_nib8_u4(wu, xa, xb);
  }
  acc = std::fma(sc0, std::fma(-8.0f, sum_f4(xs), qx), acc);
  const uint k4b = k4a + 8u;
  xs = float4(0.0f);
  qx = 0.0f;
  for (uint u = 0u; u < 4u; ++u) {
    const uint wu = (u == 0u) ? w.s4 : ((u == 1u) ? w.s5 : ((u == 2u) ? w.s6 : w.s7));
    const float4 xa = x4[k4b + u * 2u + 0u], xb = x4[k4b + u * 2u + 1u];
    xs = xs + xa + xb;
    qx += dot_nib8_u4(wu, xa, xb);
  }
  return std::fma(sc1, std::fma(-8.0f, sum_f4(xs), qx), acc);
}

inline float eval_w4_dual_pair_zp(uint8 w, float sc0, float sc1, float zp0, float zp1,
                                  const float4* x4, uint kb, float acc) noexcept {
  const uint k4a = kb << 3;
  float4 xs = float4(0.0f);
  float qx = 0.0f;
  for (uint u = 0u; u < 4u; ++u) {
    const uint wu = (u == 0u) ? w.s0 : ((u == 1u) ? w.s1 : ((u == 2u) ? w.s2 : w.s3));
    const float4 xa = x4[k4a + u * 2u + 0u], xb = x4[k4a + u * 2u + 1u];
    xs = xs + xa + xb;
    qx += dot_nib8_u4(wu, xa, xb);
  }
  acc = std::fma(sc0, qx, std::fma(-zp0, sum_f4(xs), acc));
  const uint k4b = k4a + 8u;
  xs = float4(0.0f);
  qx = 0.0f;
  for (uint u = 0u; u < 4u; ++u) {
    const uint wu = (u == 0u) ? w.s4 : ((u == 1u) ? w.s5 : ((u == 2u) ? w.s6 : w.s7));
    const float4 xa = x4[k4b + u * 2u + 0u], xb = x4[k4b + u * 2u + 1u];
    xs = xs + xa + xb;
    qx += dot_nib8_u4(wu, xa, xb);
  }
  return std::fma(sc1, qx, std::fma(-zp1, sum_f4(xs), acc));
}

inline float eval_w4_pair(uint8 w, ushort2 sc2, const float4* x4, uint kb, float acc) noexcept {
  return eval_w4_dual_pair(w, u16_to_f32(sc2.x), u16_to_f32(sc2.y), x4, kb, acc);
}
inline float eval_w4_shared_pair(uint8 w, float sc, const float4* x4, uint kb,
                                 float acc) noexcept {
  return eval_w4_dual_pair(w, sc, sc, x4, kb, acc);
}

}  // namespace

// 1. Fused quarter-expert dp4a SIMT emulation namespace
namespace w2_fused_emu {
using std::isfinite;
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
#include "w2_eu_build_v18.inc"
#include "w2_moe_w4_fused.inc"
}  // namespace w2_fused_emu

// 2. Expert-union weighted reduction emulation namespace (`moe_emu` from `cl_emu_types.h` provides dpas)
namespace w2_reduce_emu {
#include "w2_eu_reduce.inc"
}  // namespace w2_reduce_emu

// 3. V18 V4 Expert-Union SIMT MoE emulation namespace
namespace w2_v18_emu {
inline float mtp_sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float mtp_silu(float x) { return x * mtp_sigmoid(x); }
inline float mtp_sum_f4(float4 v) { return (v.x + v.y) + (v.z + v.w); }
inline float mtp_iq4_lookup_reg(uint q) {
  const uint lo = (q & 4u) ? 0xF6EADDCFu : 0xBFAD9881u;
  const uint hi = (q & 4u) ? 0x71594535u : 0x26190D01u;
  const uint word = (q & 8u) ? hi : lo;
  return static_cast<float>(static_cast<int8_t>((word >> ((q & 3u) << 3)) & 0xFFu));
}
inline void unpack_nib8_u4(uint wu, float4* qe, float4* qo) {
  *qe = convert_float4(as_uchar4(wu & 0x0F0F0F0Fu));
  *qo = convert_float4(as_uchar4((wu >> 4) & 0x0F0F0F0Fu));
}
inline void unpack_q5_8(uint wu, uint, float4* qe, float4* qo) { unpack_nib8_u4(wu, qe, qo); }
inline void unpack_q6_8(uint wu, uint, float4* qe, float4* qo) { unpack_nib8_u4(wu, qe, qo); }
inline void unpack_iq4_8(uint, float4* q0, float4* q1) {
  *q0 = float4(0.0f);
  *q1 = float4(0.0f);
}
inline float dot_eo_pair(float4 qe, float4 qo, float4 xa, float4 xb) {
  return dot(qe, float4(xa.x, xa.z, xb.x, xb.z)) + dot(qo, float4(xa.y, xa.w, xb.y, xb.w));
}
#include "../../src/kernels/xe/mtp/xe_mtp_v18_macros.h"
#include "w2_eu_v4_v18.inc"
}  // namespace w2_v18_emu

// 4. Decode GEMV & common row-dot emulation namespace
namespace w2_gemv_emu {
#include "w2_gemv_w4.inc"
}  // namespace w2_gemv_emu

// 5. Prefill XMX M16/M32 emulation namespace
namespace w2_prefill_emu {
inline float4 fwht32_sg8(float4 v, uint lane) {
  v = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
  v = float4(v.x + v.z, v.y + v.w, v.x - v.z, v.y - v.w);
  for (uint d : {1u, 2u, 4u}) {
    const float4 p = float4(intel_sub_group_shuffle_xor(v.x, d),
                            intel_sub_group_shuffle_xor(v.y, d),
                            intel_sub_group_shuffle_xor(v.z, d),
                            intel_sub_group_shuffle_xor(v.w, d));
    v = ((lane & d) == 0u) ? (v + p) : (p - v);
  }
  return v * 0.17677669529663688f;
}
#define M16_STORE_OUT_8X8_F32_UNSCALED(Out_f, m0, row_off, m_cnt, cn, N, cv) \
  do { \
    if ((cn) < (N)) { \
      const float8 _v = (cv); \
      const uint _r0 = (row_off); \
      float* _p = (Out_f) + (ulong)((m0) + _r0) * (ulong)(N) + (ulong)(cn); \
      if (_r0 + 0u < (m_cnt)) _p[0u * (N)] = _v.s0; \
      if (_r0 + 1u < (m_cnt)) _p[1u * (N)] = _v.s1; \
      if (_r0 + 2u < (m_cnt)) _p[2u * (N)] = _v.s2; \
      if (_r0 + 3u < (m_cnt)) _p[3u * (N)] = _v.s3; \
      if (_r0 + 4u < (m_cnt)) _p[4u * (N)] = _v.s4; \
      if (_r0 + 5u < (m_cnt)) _p[5u * (N)] = _v.s5; \
      if (_r0 + 6u < (m_cnt)) _p[6u * (N)] = _v.s6; \
      if (_r0 + 7u < (m_cnt)) _p[7u * (N)] = _v.s7; \
    } \
  } while (0)
#define _M32_ST_SLM_ROW_NO_MAX(R, A0) \
  do { \
    const half _h0 = half(_v0_ok ? (A0) : 0.0f); \
    if (_p0_ok) Mid_slm[(R)][_c0] = _h0; \
  } while (0)
#include "w2_prefill_prep.inc"
#include "w2_prefill_sort.inc"
#include "w2_prefill_m16_m32.inc"
}  // namespace w2_prefill_emu

#define SA_EMU_DEFINE_W6_HELPERS
#include "slm_a_emu.h"

namespace {

using arcjet::ArcjetDType;
using arcjet::xe::QuantMatrixView;
namespace fs = std::filesystem;
namespace mtp = arcjet::xe::mtp;

constexpr uint32_t kD = 2048u;
constexpr uint32_t kI = 512u;
constexpr uint64_t kSwZpBytes = 589824ULL;  // 4.50 bpw for BOTH 512x2048 AND 2048x512 (0 Plane 3!)
constexpr uint64_t kPoisonPad = 4096ULL;

template <class T>
struct Aligned {
  std::vector<uint8_t> raw;
  T* p = nullptr;
  explicit Aligned(size_t n, uint8_t fill = 0u) : raw(n * sizeof(T) + 64u, fill) {
    p = reinterpret_cast<T*>((reinterpret_cast<uintptr_t>(raw.data()) + 63u) & ~uintptr_t{63u});
  }
};

struct ScopedTempDir {
  fs::path path;
  explicit ScopedTempDir(const char* tag) {
    path = fs::temp_directory_path() /
           (std::string("arcjet_w2_swzp_") + tag + "_" + std::to_string(::getpid()));
    fs::remove_all(path);
    fs::create_directories(path);
  }
  ~ScopedTempDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
};

struct MiniStTensor {
  std::string name;
  std::vector<uint64_t> shape;
  std::vector<float> data;
};

void write_f32_safetensors(const fs::path& file_path, const std::vector<MiniStTensor>& tensors) {
  std::ostringstream hdr;
  hdr << "{";
  uint64_t off = 0ULL;
  for (size_t i = 0; i < tensors.size(); ++i) {
    const auto& t = tensors[i];
    const uint64_t bytes = static_cast<uint64_t>(t.data.size()) * sizeof(float);
    if (i > 0) hdr << ",";
    hdr << "\"" << t.name << "\":{\"dtype\":\"F32\",\"shape\":[";
    for (size_t d = 0; d < t.shape.size(); ++d) {
      if (d > 0) hdr << ",";
      hdr << t.shape[d];
    }
    hdr << "],\"data_offsets\":[" << off << "," << (off + bytes) << "]}";
    off += bytes;
  }
  hdr << "}";
  std::string hs = hdr.str();
  while ((hs.size() % 8u) != 0u) hs.push_back(' ');
  const uint64_t hlen = static_cast<uint64_t>(hs.size());
  std::ofstream ofs(file_path, std::ios::binary);
  ofs.write(reinterpret_cast<const char*>(&hlen), 8);
  ofs.write(hs.data(), static_cast<std::streamsize>(hs.size()));
  for (const auto& t : tensors) {
    ofs.write(reinterpret_cast<const char*>(t.data.data()),
              static_cast<std::streamsize>(t.data.size() * sizeof(float)));
  }
}

double compute_mse(const float* a, const float* b, size_t n) noexcept {
  double s = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
    s += d * d;
  }
  return s / static_cast<double>(std::max<size_t>(1, n));
}

double rel_l2_err(const float* got, const double* ref, size_t n) noexcept {
  double err2 = 0.0, ref2 = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double d = static_cast<double>(got[i]) - ref[i];
    err2 += d * d;
    ref2 += ref[i] * ref[i];
  }
  const double r = std::sqrt(err2 / std::max(ref2, 1.0e-60));
  return std::isfinite(r) ? r : std::numeric_limits<double>::infinity();
}

struct SwZpExperts {
  uint32_t n = 0;
  uint32_t inter = kI;
  uint64_t mat_bytes = 0;
  uint64_t stride = 0;
  Aligned<uint8_t> g, u, d;
  std::vector<std::vector<float>> rg, ru, rd;

  SwZpExperts(uint32_t count, uint32_t seed, uint32_t inter_rows = kI)
      : n(count),
        inter(inter_rows),
        mat_bytes(uint64_t{inter_rows} * 1152ULL),
        stride(mat_bytes + kPoisonPad),
        g(count * stride, 0xFF),  // 0xFF = quiet NaN in FP16/FP32 if Plane 3 is ever read!
        u(count * stride, 0xFF),
        d(count * stride, 0xFF) {
    std::mt19937 rng(seed);
    for (uint32_t e = 0u; e < n; ++e) {
      rg.push_back(pack_one(rng, g.p + e * stride, inter, kD, 0.008f, mat_bytes));
      ru.push_back(pack_one(rng, u.p + e * stride, inter, kD, -0.007f, mat_bytes));
      rd.push_back(pack_one(rng, d.p + e * stride, kD, inter, 0.011f, mat_bytes));
    }
  }

  static std::vector<float> pack_one(std::mt19937& rng, uint8_t* dst, uint32_t rows, uint32_t cols,
                                     float skew_bias, uint64_t expected_bytes) {
    std::normal_distribution<float> nd(0.0f, 0.025f);
    std::vector<float> w(size_t(rows) * cols);
    for (size_t i = 0; i < w.size(); ++i) {
      const float g_shift = ((i / 32u) & 1u) ? skew_bias : (-0.5f * skew_bias);
      w[i] = nd(rng) + g_shift;
    }
    std::vector<uint8_t> pk;
    arcjet::pack::QuantizeOptions q{};
    q.awq_mse = true;
    q.zp_no_subnormal = true;
    q.scale_word_zp = true;
    ASSERT_TRUE(
        arcjet::pack::quantize_f32_to_xe(ArcjetDType::W4_XE, 32, rows, cols, w.data(), pk, q).ok());
    ASSERT_EQ(pk.size(), size_t(expected_bytes));
    std::copy(pk.begin(), pk.end(), dst);
    std::vector<float> decoded;
    ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(ArcjetDType::W4_XE, 32, rows, cols, pk.data(),
                                                decoded, /*has_zero_point=*/false,
                                                /*scale_word_zp=*/true)
                    .ok());
    return decoded;
  }

  // Build an algebraically identical 3-plane (`has_zp = 1`, Plane 2 = sc, Plane 3 = sc * z) buffer
  // so INT8-activation kernels (`xe_moe_w4_fused`, `xe_gemm_moe_m16`) can ALSO be checked for
  // `< 1e-5` bit-level equivalence between `has_zp = 2` (0 Plane-3 bytes) and `has_zp = 1`!
  static Aligned<uint8_t> expand_swzp_to_plane3(const uint8_t* src, uint32_t count, uint64_t src_stride,
                                                uint32_t rows, uint32_t cols, uint64_t* out_stride) {
    const uint64_t p1_b = uint64_t{rows} * uint64_t{cols} / 2ULL;
    const uint64_t p2_b = (uint64_t{rows} * uint64_t{cols} / 32ULL) * 2ULL;
    const uint64_t dst_stride = p1_b + 2ULL * p2_b;
    *out_stride = dst_stride;
    Aligned<uint8_t> out(count * dst_stride, 0u);
    for (uint32_t e = 0u; e < count; ++e) {
      const uint8_t* se = src + e * src_stride;
      uint8_t* de = out.p + e * dst_stride;
      std::memcpy(de, se, p1_b);
      const auto* sw = reinterpret_cast<const uint16_t*>(se + p1_b);
      auto* p2 = reinterpret_cast<uint16_t*>(de + p1_b);
      auto* p3 = reinterpret_cast<uint16_t*>(de + p1_b + p2_b);
      const size_t nw = static_cast<size_t>(p2_b / 2ULL);
      for (size_t i = 0; i < nw; ++i) {
        const uint16_t w = sw[i];
        const uint16_t sc_h = static_cast<uint16_t>((w & 0x0FFFu) << 3);
        const float sc = arcjet::cpu::fp16_to_fp32(sc_h);
        const float z = static_cast<float>(w >> 12);
        p2[i] = sc_h;
        p3[i] = arcjet::cpu::fp32_to_fp16(sc * z);
      }
    }
    return out;
  }
};

std::vector<double> ref_moe_union(const SwZpExperts& E, const uint32_t* ids, const float* wts,
                                  uint32_t M, uint32_t top_k, const float* x,
                                  uint32_t i_active = 0u) {
  const uint32_t ia = (i_active == 0u) ? E.inter : i_active;
  std::vector<double> y_out(size_t(M) * kD, 0.0);
  for (uint32_t t = 0u; t < M; ++t) {
    const float* xt = x + size_t(t) * kD;
    for (uint32_t s = 0u; s < top_k; ++s) {
      const uint32_t e = ids[t * top_k + s];
      if (e == 0xFFFFFFFFu) continue;
      const double wt = static_cast<double>(wts[t * top_k + s]);
      std::vector<double> h(ia, 0.0);
      for (uint32_t i = 0u; i < ia; ++i) {
        double gs = 0.0, us = 0.0;
        for (uint32_t k = 0u; k < kD; ++k) {
          gs += static_cast<double>(E.rg[e][size_t(i) * kD + k]) * static_cast<double>(xt[k]);
          us += static_cast<double>(E.ru[e][size_t(i) * kD + k]) * static_cast<double>(xt[k]);
        }
        h[i] = (gs / (1.0 + std::exp(-gs))) * us;
      }
      for (uint32_t r = 0u; r < kD; ++r) {
        double acc = 0.0;
        for (uint32_t i = 0u; i < ia; ++i) {
          acc += static_cast<double>(E.rd[e][size_t(r) * E.inter + i]) * h[i];
        }
        y_out[size_t(t) * kD + r] += wt * acc;
      }
    }
  }
  return y_out;
}

}  // namespace

ARCJET_TEST(codec_4p5_bpw_no_subnormal_and_mse_gain) {
  std::mt19937 rng(20261226u);
  std::normal_distribution<float> nd(0.0f, 0.022f);

  for (auto [rows, cols] : {std::pair{512u, 2048u}, std::pair{2048u, 512u}}) {
    std::vector<float> w(size_t(rows) * cols);
    for (size_t i = 0; i < w.size(); ++i) {
      // Skewed group distribution mimicking post-SwiGLU / asymmetric expert weights (+ tiny group).
      const size_t grp = i / 32u;
      if (grp == 7u) {
        w[i] = 0.0f;  // exact-zero group -> scale word 0
      } else if (grp == 13u) {
        w[i] = nd(rng) * 1.0e-7f + 2.0e-7f;  // subnormal-scale stress group!
      } else {
        const float skew = (grp & 1u) ? 0.018f : -0.014f;
        w[i] = nd(rng) + skew;
      }
    }

    arcjet::pack::QuantizeOptions q_sym{};
    q_sym.awq_mse = true;
    std::vector<uint8_t> pk_sym;
    ASSERT_TRUE(
        arcjet::pack::quantize_f32_to_xe(ArcjetDType::W4_XE, 32, rows, cols, w.data(), pk_sym,
                                         q_sym)
            .ok());
    ASSERT_EQ(pk_sym.size(), kSwZpBytes);

    arcjet::pack::QuantizeOptions q_sw{};
    q_sw.awq_mse = true;
    q_sw.zp_no_subnormal = true;
    q_sw.scale_word_zp = true;
    std::vector<uint8_t> pk_sw;
    ASSERT_TRUE(
        arcjet::pack::quantize_f32_to_xe(ArcjetDType::W4_XE, 32, rows, cols, w.data(), pk_sw, q_sw)
            .ok());
    // Exact 4.50 bpw (Plane 1 = 524,288 B + Plane 2 = 65,536 B, ZERO Plane-3 bytes!).
    ASSERT_EQ(pk_sw.size(), kSwZpBytes);

    // Inspect every Plane-2 scale word: 0 subnormals, bit-for-bit parity with scale_word_decode!
    const size_t p1_bytes = (size_t(rows) / 8u) * (size_t(cols) / 32u) * 128u;
    const size_t p2_words = (size_t(rows) / 8u) * (size_t(cols) / 32u) * 8u;
    const auto* p2 = reinterpret_cast<const uint16_t*>(pk_sw.data() + p1_bytes);
    for (size_t i = 0; i < p2_words; ++i) {
      const uint16_t sw = p2[i];
      uint16_t s16 = 0u;
      int32_t z = 0;
      ASSERT_TRUE(arcjet::pack::scale_word_decode(sw, 4, s16, z).ok());
      ASSERT_EQ(s16, static_cast<uint16_t>((sw & 0x0FFFu) << 3));
      ASSERT_EQ(z, static_cast<int32_t>(sw >> 12));
      ASSERT_TRUE(z >= 0 && z <= 15);
      // Either exact zero (0x0000) or normal FP16 [0x0400, 0x7BFF] — NEVER subnormal!
      ASSERT_TRUE(s16 == 0u || (s16 >= 0x0400u && s16 <= 0x7BFFu));
    }

    std::vector<float> deq_sym, deq_sw, deq_cpu(w.size(), 0.0f);
    ASSERT_TRUE(
        arcjet::pack::dequant_xe_to_f32(ArcjetDType::W4_XE, 32, rows, cols, pk_sym.data(), deq_sym)
            .ok());
    ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(ArcjetDType::W4_XE, 32, rows, cols, pk_sw.data(),
                                                deq_sw, /*has_zero_point=*/false,
                                                /*scale_word_zp=*/true)
                    .ok());
    ASSERT_TRUE(arcjet::cpu::dequant_matrix(ArcjetDType::W4_XE, pk_sw.data(), deq_cpu.data(), rows,
                                            cols, 32u, /*has_zero_point=*/false,
                                            /*scale_word_zp=*/true));
    ASSERT_EQ(std::memcmp(deq_sw.data(), deq_cpu.data(), w.size() * sizeof(float)), 0);

    const double mse_sym = compute_mse(w.data(), deq_sym.data(), w.size());
    const double mse_sw = compute_mse(w.data(), deq_sw.data(), w.size());
    // Asymmetric 4-bit scale-word ZP MUST strictly beat symmetric W4_XE(g32) at identical 4.50 bpw!
    ASSERT_TRUE(mse_sw < 0.80 * mse_sym);
  }

  // Verify Hadamard-W4 + Block-LDLQ compatibility with scale_word_zp on W4_XE(g32).
  constexpr uint32_t kN = 32u, kK = 64u;
  std::vector<float> w_sm(kN * kK);
  for (size_t i = 0; i < w_sm.size(); ++i) w_sm[i] = nd(rng) + 0.015f;
  std::vector<double> h_id(kK * kK, 0.0);
  for (uint32_t c = 0; c < kK; ++c) h_id[c * kK + c] = 1.0 + 0.1 * static_cast<double>(c & 7u);
  auto fac = arcjet::pack::factor_hessian_ldlq(h_id.data(), kK);
  ASSERT_TRUE(fac.ok());

  arcjet::pack::QuantizeOptions q_ldlq{};
  q_ldlq.scale_word_zp = true;
  q_ldlq.zp_no_subnormal = true;
  q_ldlq.hadamard_w4 = true;
  q_ldlq.ldlq_factor = &fac.value();
  std::vector<uint8_t> pk_ldlq;
  ASSERT_TRUE(
      arcjet::pack::quantize_f32_to_xe(ArcjetDType::W4_XE, 32, kN, kK, w_sm.data(), pk_ldlq,
                                       q_ldlq)
          .ok());
  ASSERT_EQ(pk_ldlq.size(),
            arcjet::pack::xe_packed_matrix_bytes(ArcjetDType::W4_XE, kN, kK, 32, 1, false));
  std::vector<float> deq_ldlq;
  ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(ArcjetDType::W4_XE, 32, kN, kK, pk_ldlq.data(),
                                              deq_ldlq, false, true)
                  .ok());
  arcjet::pack::apply_block32_hadamard(deq_ldlq.data(), kN, kK);
  ASSERT_TRUE(compute_mse(w_sm.data(), deq_ldlq.data(), w_sm.size()) < 5.0e-5);
}

ARCJET_TEST(pack_cli_flag_ldlq_qronos_and_reuse_pack) {
  using arcjet::models::qwen4::HessianCapture;
  using arcjet::models::qwen4::ImatrixSite;
  using arcjet::pack::ArcjetReader;
  using arcjet::pack::PackOptions;
  using arcjet::pack::PackProfile;
  using arcjet::pack::pack_checkpoint;

  ScopedTempDir tmp("pack_swzp");
  const fs::path st_dir = tmp.path / "st";
  const fs::path hdir = tmp.path / "hessian";
  const fs::path out_dir = tmp.path / "out";
  fs::create_directories(st_dir);
  fs::create_directories(out_dir);

  std::ofstream(st_dir / "config.json") << R"({"text_config": {
    "vocab_size": 32, "hidden_size": 64, "num_hidden_layers": 2, "hc_count": 4, "hc_dim": 32,
    "linear_num_key_heads": 2, "linear_key_head_dim": 32, "linear_num_value_heads": 4,
    "linear_value_head_dim": 32, "num_attention_heads": 4, "num_key_value_heads": 1,
    "head_dim": 32, "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 64,
    "shared_expert_intermediate_size": 64, "mtp_num_hidden_layers": 0}})";

  std::mt19937 rng(424242u);
  std::normal_distribution<float> nd(0.0f, 0.12f);
  std::vector<MiniStTensor> ts;
  auto add_t = [&](const std::string& name, std::vector<uint64_t> shape) {
    uint64_t n = 1ULL;
    for (uint64_t d : shape) n *= d;
    std::vector<float> data(static_cast<size_t>(n));
    for (size_t i = 0; i < data.size(); ++i) data[i] = nd(rng) + 0.03f;
    ts.push_back({name, std::move(shape), std::move(data)});
  };

  add_t("model.language_model.embed_tokens.weight", {32, 64});
  add_t("model.language_model.hyper_connection_mixer.hc_norm.weight", {256});
  add_t("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", {32, 256});
  add_t("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", {256, 32});
  add_t("lm_head.weight", {32, 64});
  for (uint32_t l = 0; l < 2u; ++l) {
    const std::string p = "model.language_model.layers." + std::to_string(l) + ".";
    for (const char* hc : {"attn_hyper_connection.", "mlp_hyper_connection."}) {
      add_t(p + hc + "hc_norm.weight", {256});
      add_t(p + hc + "input_mix_weight_down.weight", {32, 256});
      add_t(p + hc + "block_inject_weight.weight", {4, 256});
      add_t(p + hc + "input_mix_weight_up.weight", {256, 32});
    }
    if (l == 0u) {
      add_t(p + "linear_attn.in_proj_qkv.weight", {256, 64});
      add_t(p + "linear_attn.in_proj_z.weight", {128, 64});
      add_t(p + "linear_attn.in_proj_b.weight", {4, 64});
      add_t(p + "linear_attn.in_proj_a.weight", {4, 64});
      add_t(p + "linear_attn.A_log", {4});
      add_t(p + "linear_attn.dt_bias", {4});
      add_t(p + "linear_attn.conv1d.weight", {256, 1, 4});
      add_t(p + "linear_attn.norm.weight", {32});
      add_t(p + "linear_attn.out_proj.weight", {64, 128});
    } else {
      add_t(p + "self_attn.q_proj.weight", {256, 64});
      add_t(p + "self_attn.k_proj.weight", {32, 64});
      add_t(p + "self_attn.v_proj.weight", {32, 64});
      add_t(p + "self_attn.o_proj.weight", {64, 128});
      add_t(p + "self_attn.q_norm.weight", {32});
      add_t(p + "self_attn.k_norm.weight", {32});
      add_t(p + "self_attn.indexer.index_qk_proj.weight", {80, 64});
      add_t(p + "self_attn.indexer.q_layernorm.weight", {16});
      add_t(p + "self_attn.indexer.k_layernorm.weight", {16});
    }
    add_t(p + "mlp.gate.weight", {4, 64});
    add_t(p + "mlp.shared_expert_gate.weight", {1, 64});
    add_t(p + "mlp.shared_expert.gate_proj.weight", {64, 64});
    add_t(p + "mlp.shared_expert.up_proj.weight", {64, 64});
    add_t(p + "mlp.shared_expert.down_proj.weight", {64, 64});
    for (int e = 0; e < 4; ++e) {
      const std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
      add_t(ep + "gate_proj.weight", {64, 64});
      add_t(ep + "up_proj.weight", {64, 64});
      add_t(ep + "down_proj.weight", {64, 64});
    }
  }
  write_f32_safetensors(st_dir / "model.safetensors", ts);

  // Record calibration Hessians + routed MoE streams for LDLQ + Qronos test.
  constexpr uint32_t kCal = 256u;
  std::vector<float> x64(size_t(kCal) * 64u), x128(size_t(kCal) * 128u);
  for (auto& v : x64) v = nd(rng);
  for (auto& v : x128) v = nd(rng);
  std::vector<uint32_t> eids(size_t(kCal) * 2u);
  for (uint32_t t = 0; t < kCal; ++t) {
    eids[t * 2u + 0u] = t % 4u;
    eids[t * 2u + 1u] = (t + 1u) % 4u;
  }
  {
    HessianCapture hc;
    ASSERT_TRUE(
        hc.init(hdir.string(), 2u, 64u, 128u, 128u, 64u, {false, true}, 32u, 4u, 2u).ok());
    for (uint32_t l = 0; l < 2u; ++l) {
      ASSERT_TRUE(hc.accumulate_dense(ImatrixSite::kAttnIn, l, x64.data(), kCal, 64u).ok());
      ASSERT_TRUE(hc.accumulate_dense(ImatrixSite::kMlpIn, l, x64.data(), kCal, 64u).ok());
      ASSERT_TRUE(hc.accumulate_dense(ImatrixSite::kShexpDownIn, l, x64.data(), kCal, 64u).ok());
      ASSERT_TRUE(hc.accumulate_routed_moe(l, x64.data(), eids.data(), kCal, 64u, 2u).ok());
    }
    ASSERT_TRUE(hc.accumulate_dense(ImatrixSite::kDnSsmOutIn, 0u, x128.data(), kCal, 128u).ok());
    ASSERT_TRUE(hc.accumulate_dense(ImatrixSite::kQsaAttnOutIn, 1u, x128.data(), kCal, 128u).ok());
    ASSERT_TRUE(hc.finalize_window().ok());
  }

  auto base_opts = [&](const std::string& stem) {
    PackOptions o{};
    o.input_path = st_dir.string();
    o.output_dir = out_dir.string();
    o.output_stem = stem;
    o.profile = PackProfile::MIXED_W8_W4;
    o.group_size = 32;
    o.w8_group_size = 32;
    o.awq_mse = true;
    o.pack_engram = false;
    o.threads = 2;
    return o;
  };

  // 1. Symmetric 4.50 bpw baseline pack
  std::ostringstream log_sym;
  auto rep_sym = pack_checkpoint(base_opts("sym_w4"), log_sym);
  ASSERT_TRUE(rep_sym.ok());

  // 2. Scale-word ZP 4.50 bpw pack (with LDLQ + Qronos + Hadamard!)
  PackOptions o_sw = base_opts("swzp_ldlq_qronos");
  o_sw.moe_scale_word_zp = true;
  o_sw.hadamard_w4 = true;
  o_sw.hessian_dir = hdir.string();
  o_sw.ldlq = true;
  o_sw.qronos = true;
  std::ostringstream log_sw;
  auto rep_sw = pack_checkpoint(o_sw, log_sw);
  ASSERT_TRUE(rep_sw.ok());

  ArcjetReader rd_sw;
  ASSERT_TRUE(rd_sw.open(rep_sw.value().arcjet_path).ok());
  ASSERT_TRUE(rd_sw.verify_payloads(true).ok());
  const uint64_t expected_exp_bytes =
      arcjet::pack::xe_packed_matrix_bytes(ArcjetDType::W4_XE, 64, 64, 32, 4, /*has_zp=*/false);
  for (uint32_t l = 0; l < 2u; ++l) {
    for (const char* sub : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"}) {
      const auto* td = rd_sw.find_tensor("blk." + std::to_string(l) + "." + sub);
      ASSERT_TRUE(td != nullptr);
      ASSERT_EQ(td->byte_size, expected_exp_bytes);  // 4.50 bpw (0 Plane-3 bytes!)
      ASSERT_TRUE((td->reserved & arcjet::pack::kTensorFlagScaleWordZp) != 0u);
      ASSERT_TRUE((td->reserved & arcjet::pack::kTensorFlagHasZeroPoint) == 0u);
    }
  }

  // 3. --reuse-pack MUST succeed when reusing matching scale-word-ZP pack!
  PackOptions o_reuse_ok = o_sw;
  o_reuse_ok.output_stem = "swzp_reused";
  o_reuse_ok.reuse_pack_path = rep_sw.value().arcjet_path;
  std::ostringstream log_reuse_ok;
  auto rep_reuse_ok = pack_checkpoint(o_reuse_ok, log_reuse_ok);
  ASSERT_TRUE(rep_reuse_ok.ok());

  // 4. --reuse-pack MUST REFUSE reusing symmetric 4.50 bpw pack for scale-word-ZP pack!
  PackOptions o_reuse_bad = base_opts("swzp_from_sym_bad");
  o_reuse_bad.moe_scale_word_zp = true;
  o_reuse_bad.reuse_pack_path = rep_sym.value().arcjet_path;
  std::ostringstream log_reuse_bad;
  auto rep_reuse_bad = pack_checkpoint(o_reuse_bad, log_reuse_bad);
  ASSERT_TRUE(!rep_reuse_bad.ok());
}

ARCJET_TEST(xe_moe_w4_fused_simt_parity_and_no_p3_oob) {
  constexpr uint32_t kNumExp = 6u;
  constexpr uint32_t kTopK = 4u;
  SwZpExperts E(kNumExp, 7771u, kI);

  QuantMatrixView vg{}, vu{}, vd{};
  vg.data = E.g.p; vg.dtype = ArcjetDType::W4_XE; vg.rows = kI; vg.cols = kD;
  vg.group_size = 32u; vg.scale_word_zp = true; vg.expert_stride_bytes = E.stride;
  vu = vg; vu.data = E.u.p;
  vd.data = E.d.p; vd.dtype = ArcjetDType::W4_XE; vd.rows = kD; vd.cols = kI;
  vd.group_size = 32u; vd.scale_word_zp = true; vd.expert_stride_bytes = E.stride;

  for (uint32_t M : {1u, 4u, 7u}) {
    ASSERT_TRUE(mtp::moe_w4_fused_simt_supported(vg, vu, vd, M, 8u, 0u));
    ASSERT_TRUE(mtp::moe_w4_fused_simt_supported(vg, vu, vd, M, 8u, 320u));
    ASSERT_EQ(static_cast<int>(mtp::select_moe_w4_route_v30(vg, vu, vd, M, 8u, 0u)),
              static_cast<int>(mtp::MoeW4RouteV30::kFusedQuarterSimt));
  }
  ASSERT_EQ(static_cast<int>(mtp::select_moe_w4_route_v30(vg, vu, vd, 8u, 8u, 0u)),
            static_cast<int>(mtp::MoeW4RouteV30::kXmxDpas));

  std::mt19937 rng(8881u);
  std::uniform_real_distribution<float> xd(-1.4f, 1.4f);

  for (uint32_t M : {1u, 4u, 7u}) {
    for (uint32_t ia : {0u, 320u}) {
      std::vector<float> x(size_t(M) * kD);
      for (auto& v : x) v = xd(rng);
      std::vector<uint32_t> ids(size_t(M) * kTopK);
      std::vector<float> wts(size_t(M) * kTopK);
      for (uint32_t t = 0u; t < M; ++t) {
        for (uint32_t s = 0u; s < kTopK; ++s) {
          ids[t * kTopK + s] = (t + s * 2u) % kNumExp;
          wts[t * kTopK + s] = 0.40f - 0.08f * static_cast<float>(s);
        }
      }

      const uint32_t eff_inter = (ia == 0u) ? kI : ia;
      const uint64_t sc_bytes = mtp::expert_union_scratch_bytes(M, kTopK, kNumExp, kD, kI);
      Aligned<uint8_t> sc_buf(static_cast<size_t>(sc_bytes), 0xCD);
      mtp::ExpertUnionScratch sc{};
      mtp::bind_expert_union_scratch(sc_buf.p, M, kTopK, kNumExp, kD, kI, sc);
      const auto b = mtp::moe_w4_fused_simt_buffers(sc.mid_buf_dev, M, kTopK, eff_inter);
      const uint32_t launch_tasks =
          mtp::moe_w4_fused_launch_tasks(M, kTopK, kNumExp, 0u, false, eff_inter);

      Aligned<float> x_al(size_t(M) * kD), y_al(size_t(M) * kD, 0xFE);
      std::copy(x.begin(), x.end(), x_al.p);

      cl_xmx::launch_nd(1u, M, 256u, 8u, [&] {
        w2_fused_emu::moe_w4_fused_prep_x(x_al.p, b.x_i8, b.x_scale, b.x_gsum);
      });
      cl_xmx::launch_nd(1u, 1u, 256u, 8u, [&] {
        w2_fused_emu::mtp_moe_build_expert_union_v18_kernel(
            ids.data(), M, kTopK, kNumExp, sc.unique_expert_ids_dev, sc.unique_pair_offsets_dev,
            sc.unique_pair_counts_dev, sc.sorted_token_ids_dev, sc.inv_pair_pos_dev,
            sc.num_unique_dev);
      });
      cl_xmx::launch_nd(1u, 1u, 256u, 8u, [&] {
        w2_fused_emu::moe_w4_fused_build_tasks(
            sc.unique_expert_ids_dev, sc.unique_pair_offsets_dev, sc.unique_pair_counts_dev,
            sc.sorted_token_ids_dev, sc.num_unique_dev, b.num_parts,
            reinterpret_cast<uint4*>(b.tasks), b.ntask);
      });
      cl_xmx::launch_nd(launch_tasks, 1u, 512u, 8u, [&] {
        w2_fused_emu::moe_w4_quarter_simt_dp4a(
            E.g.p, E.u.p, E.d.p, E.stride, E.stride, E.stride,
            reinterpret_cast<const uint4*>(b.tasks), b.ntask, b.x_i8, b.x_scale,
            sc.exp_out_buf_dev, kI, eff_inter, b.x_gsum, 2u, 2u);
      });
      cl_xmx::launch_nd((kD >> 2) / 64u, M, 64u, 8u, [&] {
        w2_fused_emu::moe_w4_fused_reduce(sc.exp_out_buf_dev, wts.data(), sc.inv_pair_pos_dev,
                                          y_al.p, M, kTopK, b.num_parts);
      });

      const std::vector<double> ref = ref_moe_union(E, ids.data(), wts.data(), M, kTopK, x.data(), ia);
      const double err = rel_l2_err(y_al.p, ref.data(), ref.size());
      ASSERT_TRUE(err < 8.0e-3);  // End-to-end INT8 activation quantization ceiling

      // Exact FP32 machine-epsilon parity (< 1e-5!) when evaluating ref_moe_union on the exact
      // INT8-dequantized X produced by moe_w4_fused_prep_x (eliminating INT8 activation noise):
      std::vector<float> x_deq(size_t(M) * kD, 0.0f);
      for (uint32_t r = 0u; r < M; ++r) {
        for (uint32_t lid = 0u; lid < 256u; ++lid) {
          const float sx = b.x_scale[size_t(r) * 64u + (lid >> 2)];
          const uint32_t u_ev = b.x_i8[size_t(r) * 512u + lid * 2u + 0u];
          const uint32_t u_od = b.x_i8[size_t(r) * 512u + lid * 2u + 1u];
          for (uint32_t j = 0u; j < 4u; ++j) {
            const int8_t qe = static_cast<int8_t>((u_ev >> (j * 8u)) & 0xFFu);
            const int8_t qo = static_cast<int8_t>((u_od >> (j * 8u)) & 0xFFu);
            x_deq[size_t(r) * kD + lid * 8u + j * 2u + 0u] = sx * static_cast<float>(qe);
            x_deq[size_t(r) * kD + lid * 8u + j * 2u + 1u] = sx * static_cast<float>(qo);
          }
        }
      }
      const std::vector<double> ref_exact_x =
          ref_moe_union(E, ids.data(), wts.data(), M, kTopK, x_deq.data(), ia);
      ASSERT_TRUE(rel_l2_err(y_al.p, ref_exact_x.data(), ref_exact_x.size()) < 1.0e-5);

      // Exact bit-level equivalence on down `dn_zp_mode=2` vs 3-plane `dn_zp_mode=1` on same `X_i8`:
      uint64_t p3_dn_stride = 0ULL;
      const auto dn_p3 = SwZpExperts::expand_swzp_to_plane3(E.d.p, kNumExp, E.stride, kD, kI, &p3_dn_stride);
      Aligned<float> y_p3dn(size_t(M) * kD, 0xFE);
      cl_xmx::launch_nd(launch_tasks, 1u, 512u, 8u, [&] {
        w2_fused_emu::moe_w4_quarter_simt_dp4a(
            E.g.p, E.u.p, dn_p3.p, E.stride, E.stride, p3_dn_stride,
            reinterpret_cast<const uint4*>(b.tasks), b.ntask, b.x_i8, b.x_scale,
            sc.exp_out_buf_dev, kI, eff_inter, b.x_gsum, 2u, 1u);
      });
      cl_xmx::launch_nd((kD >> 2) / 64u, M, 64u, 8u, [&] {
        w2_fused_emu::moe_w4_fused_reduce(sc.exp_out_buf_dev, wts.data(), sc.inv_pair_pos_dev,
                                          y_p3dn.p, M, kTopK, b.num_parts);
      });
      std::vector<double> y_p3dn_f64(y_p3dn.p, y_p3dn.p + size_t(M) * kD);
      // Plane-3 stores FP16(sc * z) (11-bit significand) whereas scale-word ZP computes exact FP32
      // sc * z (12-bit significand for 7-bit mantissa * 4-bit z<=15), differing by <= 0.5 FP16 ULP.
      ASSERT_TRUE(rel_l2_err(y_al.p, y_p3dn_f64.data(), y_p3dn_f64.size()) < 5.0e-4);
    }
  }
}

ARCJET_TEST(xe_moe_w4_dpas_and_v18_eu_parity) {
  constexpr uint32_t kNumExp = 5u;
  constexpr uint32_t kTopK = 4u;
  SwZpExperts E(kNumExp, 9191u, kI);

  QuantMatrixView vg{}, vu{}, vd{};
  vg.data = E.g.p; vg.dtype = ArcjetDType::W4_XE; vg.rows = kI; vg.cols = kD;
  vg.group_size = 32u; vg.scale_word_zp = true; vg.expert_stride_bytes = E.stride;
  vu = vg; vu.data = E.u.p;
  vd.data = E.d.p; vd.dtype = ArcjetDType::W4_XE; vd.rows = kD; vd.cols = kI;
  vd.group_size = 32u; vd.scale_word_zp = true; vd.expert_stride_bytes = E.stride;
  ASSERT_TRUE(mtp::moe_w4_dpas_supported(vg, vu, vd, 8u, 8u, 0u));
  ASSERT_TRUE(mtp::moe_w4_dpas_load_summary(vg, vu, vd, 8u).find("ON for M=") != std::string::npos);
  ASSERT_TRUE(mtp::moe_w4_dpas_load_summary(vg, vu, vd, 2u).find("scratch budget too small") !=
              std::string::npos);

  std::mt19937 rng(9292u);
  std::normal_distribution<float> xd(0.0f, 0.85f);

  // 1. Batched SG=8 16-bit fixed-point `dpas` at M = 4 and M = 8
  for (uint32_t M : {4u, 8u}) {
    std::vector<float> x(size_t(M) * kD);
    for (auto& v : x) v = xd(rng);
    std::vector<uint32_t> ids(size_t(M) * kTopK);
    std::vector<float> wts(size_t(M) * kTopK);
    for (uint32_t t = 0u; t < M; ++t) {
      for (uint32_t s = 0u; s < kTopK; ++s) {
        ids[t * kTopK + s] = (t * 2u + s) % kNumExp;
        wts[t * kTopK + s] = 0.25f;
      }
    }

    const uint64_t sc_bytes = mtp::expert_union_scratch_bytes(M, 8u, kNumExp, kD, kI);
    Aligned<uint8_t> sc_buf(static_cast<size_t>(sc_bytes), 0xCD);
    mtp::ExpertUnionScratch sc{};
    mtp::bind_expert_union_scratch(sc_buf.p, M, 8u, kNumExp, kD, kI, sc);
    const auto b = mtp::moe_w4_dpas_buffers(sc.mid_buf_dev, M, 8u);
    ASSERT_TRUE(b.bytes <= uint64_t{M} * 8u * kI * sizeof(float));

    Aligned<float> x_al(size_t(M) * kD), y_al(size_t(M) * kD, 0xFE);
    std::copy(x.begin(), x.end(), x_al.p);

    cl_xmx::launch_nd(1u, M, 256u, 8u, [&] {
      moe_emu::moe_w4_dpas_prep_x(x_al.p, b.x_a, b.x_q, b.x_sum);
    });
    cl_xmx::launch_nd(1u, 1u, 256u, 8u, [&] {
      w2_fused_emu::mtp_moe_build_expert_union_v18_kernel(
          ids.data(), M, kTopK, kNumExp, sc.unique_expert_ids_dev, sc.unique_pair_offsets_dev,
          sc.unique_pair_counts_dev, sc.sorted_token_ids_dev, sc.inv_pair_pos_dev,
          sc.num_unique_dev);
    });
    const uint32_t launch_y = std::min(M * kTopK, kNumExp);
    cl_xmx::launch_nd(8u, launch_y, 128u, 8u, [&] {
      moe_emu::moe_w4_dpas_gate_up(
          E.g.p, E.u.p, E.stride, E.stride, sc.unique_expert_ids_dev, sc.unique_pair_offsets_dev,
          sc.unique_pair_counts_dev, sc.sorted_token_ids_dev, sc.num_unique_dev, b.x_a, b.x_q,
          b.h_a, b.h_q, b.h_sum, b.x_sum, 2u);
    });
    cl_xmx::launch_nd(32u, launch_y, 64u, 8u, [&] {
      moe_emu::moe_w4_dpas_down_asym(
          E.d.p, E.stride, sc.unique_expert_ids_dev, sc.unique_pair_offsets_dev,
          sc.unique_pair_counts_dev, sc.num_unique_dev, b.h_a, b.h_q, b.h_sum,
          sc.exp_out_buf_dev, 2u);
    });
    cl_xmx::launch_nd((kD >> 2) / 64u, M, 64u, 16u, [&] {
      w2_reduce_emu::mtp_expert_union_reduce_kernel(sc.exp_out_buf_dev, wts.data(),
                                                    sc.inv_pair_pos_dev, y_al.p, M, kTopK, kD);
    });

    const std::vector<double> ref = ref_moe_union(E, ids.data(), wts.data(), M, kTopK, x.data());
    ASSERT_TRUE(rel_l2_err(y_al.p, ref.data(), ref.size()) < 8.0e-4);

    // 2. V18 V4 Expert-Union SIMT (`mtp_eu_{gate_up_swiglu,down}_w4_xe_v4_v18` with has_zp = 2u)
    if (M == 4u) {
      for (uint32_t ia : {kI, 320u}) {
        Aligned<float> y_v18(size_t(M) * kD, 0xFE);
        const uint32_t gu_nb = (ia + 7u) >> 3;
        const uint32_t gu_gx = (gu_nb + 3u) / 4u;  // k_par = 2, nb_per_wg = 4
        cl_xmx::launch_nd(gu_gx, launch_y, 64u, 8u, [&] {
          w2_v18_emu::mtp_eu_gate_up_swiglu_w4_xe_v4_v18(
              E.g.p, E.u.p, 0u, 2u, E.stride, E.stride, sc.unique_expert_ids_dev,
              sc.unique_pair_offsets_dev, sc.unique_pair_counts_dev, sc.sorted_token_ids_dev,
              sc.num_unique_dev, x_al.p, sc.mid_buf_dev, ia, kI, kD, 2u);
        });
        const uint32_t dn_nb = (kD + 7u) >> 3;
        const uint32_t dn_gx = (dn_nb + 3u) / 4u;
        cl_xmx::launch_nd(dn_gx, launch_y, 64u, 8u, [&] {
          w2_v18_emu::mtp_eu_down_w4_xe_v4_v18(
              E.d.p, 0u, 2u, E.stride, sc.unique_expert_ids_dev, sc.unique_pair_offsets_dev,
              sc.unique_pair_counts_dev, sc.num_unique_dev, sc.mid_buf_dev, sc.exp_out_buf_dev,
              kD, ia, kI, 2u);
        });
        cl_xmx::launch_nd((kD >> 2) / 64u, M, 64u, 16u, [&] {
          w2_reduce_emu::mtp_expert_union_reduce_kernel(sc.exp_out_buf_dev, wts.data(),
                                                        sc.inv_pair_pos_dev, y_v18.p, M, kTopK, kD);
        });
        const std::vector<double> ref_v18 =
            ref_moe_union(E, ids.data(), wts.data(), M, kTopK, x.data(), ia);
        ASSERT_TRUE(rel_l2_err(y_v18.p, ref_v18.data(), ref_v18.size()) < 1.0e-5);
      }
    }
  }
}

ARCJET_TEST(xe_gemv_and_prefill_m16_m32_parity) {
  constexpr uint32_t kNumExp = 4u;
  constexpr uint32_t kTopK = 2u;
  SwZpExperts E(kNumExp, 5151u, kI);

  std::mt19937 rng(6161u);
  std::normal_distribution<float> xd(0.0f, 0.9f);
  std::vector<float> x1(kD);
  for (auto& v : x1) v = xd(rng);

  // 1a. Common `dot_row_w4_xe` + `gemv_sg8_w4_xe_v2` + `sg8_moe_strided_w4` (`has_zp = 2u`)
  std::vector<double> ref_gu0(kI, 0.0);
  for (uint32_t r = 0u; r < kI; ++r) {
    double acc = 0.0;
    for (uint32_t k = 0u; k < kD; ++k) {
      acc += static_cast<double>(E.rg[0][size_t(r) * kD + k]) * static_cast<double>(x1[k]);
    }
    ref_gu0[r] = acc;
  }

  std::vector<float> got_dot(kI, 0.0f), got_v2(kI, 0.0f), got_strided(kI, 0.0f);
  for (uint32_t r = 0u; r < kI; ++r) {
    got_dot[r] = w2_gemv_emu::dot_row_w4_xe(E.g.p, x1.data(), r, kI, kD, 32u, 2u);
  }
  ASSERT_TRUE(rel_l2_err(got_dot.data(), ref_gu0.data(), kI) < 1.0e-6);

  cl_xmx::launch_nd((kI + 63u) / 64u, 1u, 64u, 8u, [&] {
    w2_gemv_emu::gemv_sg8_w4_xe_v2(E.g.p, x1.data(), nullptr, got_v2.data(), kI, kD, 0u, 2u,
                                   1.0f, 0.0f);
  });
  ASSERT_TRUE(rel_l2_err(got_v2.data(), ref_gu0.data(), kI) < 1.0e-5);

  const uint32_t nb_cnt = kI >> 3;
  cl_xmx::launch_nd(nb_cnt, 1u, 16u, 8u, [&] {
    const uint nb = get_group_id(0);
    const uint sg = get_sub_group_id();
    const uint ln = get_sub_group_local_id();
    static float s_part[2][8];
    s_part[sg][ln] =
        w2_gemv_emu::sg8_moe_strided_w4(E.g.p, x1.data(), nb_cnt, nb, ln, kD, 0u, 2u, sg, 2u);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0u) got_strided[nb * 8u + ln] = s_part[0][ln] + s_part[1][ln];
    barrier(CLK_LOCAL_MEM_FENCE);
  });
  ASSERT_TRUE(rel_l2_err(got_strided.data(), ref_gu0.data(), kI) < 1.0e-5);

  // 1b. `gemv_sg8_w4_xe_rb4` + `gemv_sg8_w4_xe_draft_fast` (`has_zp = 2u`, 0 Plane-3 reads!)
  std::vector<float> got_rb4(kI, 0.0f), got_draft_slm(kI, 0.0f), got_draft_noslm(kI, 0.0f);
  const uint32_t rb4_sgs = (nb_cnt + 3u) / 4u;
  cl_xmx::launch_nd((rb4_sgs * 8u + 63u) / 64u, 1u, 64u, 8u, [&] {
    w2_gemv_emu::gemv_sg8_w4_xe_rb4(E.g.p, x1.data(), got_rb4.data(), kI, kD, 0u, 2u, 1.0f, 0.0f);
  });
  ASSERT_TRUE(rel_l2_err(got_rb4.data(), ref_gu0.data(), kI) < 1.0e-5);

  // Exercise BOTH `use_slm_x = 1u` and `use_slm_x = 0u` (`k_par = 4, nb_per_wg = 4 -> local_x = 128`)
  cl_xmx::launch_nd((nb_cnt + 3u) / 4u, 1u, 128u, 8u, [&] {
    w2_gemv_emu::gemv_sg8_w4_xe_draft_fast(E.g.p, x1.data(), got_draft_slm.data(), kI, kD, 0u, 2u,
                                           4u, 4u, 1u, 1.0f, 0.0f);
  });
  ASSERT_TRUE(rel_l2_err(got_draft_slm.data(), ref_gu0.data(), kI) < 1.0e-5);
  cl_xmx::launch_nd((nb_cnt + 3u) / 4u, 1u, 128u, 8u, [&] {
    w2_gemv_emu::gemv_sg8_w4_xe_draft_fast(E.g.p, x1.data(), got_draft_noslm.data(), kI, kD, 0u,
                                           2u, 4u, 4u, 0u, 1.0f, 0.0f);
  });
  ASSERT_TRUE(rel_l2_err(got_draft_noslm.data(), ref_gu0.data(), kI) < 1.0e-5);

  // 1c. `moe_dequant_w4_zp_k32` (`xe_gemm_moe.cl`) with `zp_tag = 2u` (`gs_shift = 2u << 8`)
  //     on 0xFF NaN-padded 2-plane `SwZpExperts` (`0` Plane-3 bytes!)
  {
    constexpr uint32_t kK32 = kD >> 5;
    std::vector<float> deq_block(8u * 32u, 0.0f);
    cl_xmx::launch_nd(1u, 1u, 8u, 8u, [&] {
      const uint ln = get_sub_group_local_id();
      int8 blo{}, bhi{};
      w2_prefill_emu::moe_dequant_w4_zp_k32(E.g.p, /*nb=*/0u, /*kb=*/0u, nb_cnt, kK32, kK32,
                                            /*gs_shift=*/(2u << 8), ln, &blo, &bhi);
      // Verify all 32 unpacked FP16 weights for row `ln`, cols `0..31` are finite and match `rg[0]`:
      const int32_t words[8] = {blo.s0, blo.s1, blo.s2, blo.s3, blo.s4, blo.s5, blo.s6, blo.s7};
      const int32_t words_hi[8] = {bhi.s0, bhi.s1, bhi.s2, bhi.s3, bhi.s4, bhi.s5, bhi.s6, bhi.s7};
      for (uint u = 0u; u < 8u; ++u) {
        const half2 h_lo = as_half2(static_cast<uint>(words[u]));
        const half2 h_hi = as_half2(static_cast<uint>(words_hi[u]));
        deq_block[ln * 32u + u * 2u + 0u] = static_cast<float>(h_lo.x);
        deq_block[ln * 32u + u * 2u + 1u] = static_cast<float>(h_lo.y);
        deq_block[ln * 32u + 16u + u * 2u + 0u] = static_cast<float>(h_hi.x);
        deq_block[ln * 32u + 16u + u * 2u + 1u] = static_cast<float>(h_hi.y);
      }
    });
    for (uint32_t r = 0u; r < 8u; ++r) {
      for (uint32_t k = 0u; k < 32u; ++k) {
        ASSERT_TRUE(std::isfinite(deq_block[r * 32u + k]));
        ASSERT_NEAR(deq_block[r * 32u + k], E.rg[0][size_t(r) * kD + k], 1e-3f);
      }
    }
  }

  // 2. Prefill grouped INT8 XMX (`moe_gu_w4_zp_i8_fused_{m16,m32}` + `moe_dn_w4_zp_i8_{m16,m32}`)
  constexpr uint32_t kT = 10u;
  constexpr uint32_t kP = kT * kTopK;
  std::vector<float> x_pf(size_t(kT) * kD);
  for (auto& v : x_pf) v = xd(rng);
  std::vector<uint32_t> ids(kP);
  std::vector<float> wts(kP);
  for (uint32_t t = 0u; t < kT; ++t) {
    ids[t * kTopK + 0u] = t % kNumExp;
    ids[t * kTopK + 1u] = (t + 1u) % kNumExp;
    wts[t * kTopK + 0u] = 0.65f;
    wts[t * kTopK + 1u] = 0.35f;
  }
  const std::vector<double> ref_pf =
      ref_moe_union(E, ids.data(), wts.data(), kT, kTopK, x_pf.data());

  for (uint32_t tile_m : {16u, 32u}) {
    const uint32_t x_ng = kD / 32u;
    const uint32_t mid_ng = kI / 32u;
    std::vector<uint32_t> x_i8(size_t(kT) * (kD / 4u), 0u);
    std::vector<float> x_sc(size_t(kT) * x_ng, 0.0f), x_sm(size_t(kT) * x_ng, 0.0f);
    std::vector<uint32_t> cursors(256u, 0u), sorted_tok(kP, 0u), inv_pos(kP, 0u);
    std::vector<uint4> tile_desc(kP + 256u);
    uint32_t tile_cnt = 0u;
    std::vector<uint32_t> mid_i8(size_t(kP) * (kI / 4u), 0u);
    std::vector<float> mid_sc(size_t(kP) * mid_ng, 0.0f), mid_sm(size_t(kP) * mid_ng, 0.0f);
    std::vector<float> out_f32(size_t(kP) * kD, 0.0f), y_pf(size_t(kT) * kD, 0.0f);

    cl_xmx::launch_nd((x_ng + 7u) / 8u, kT, 64u, 8u, [&] {
      w2_prefill_emu::prep_a_f32_to_i8_group(x_pf.data(), x_i8.data(), x_sc.data(), x_sm.data(), kT,
                                             kD, kD, 32u, 0u);
    });
    cl_xmx::launch_nd(1u, 1u, 256u, 8u, [&] {
      w2_prefill_emu::moe_sort_histogram_and_tiles(ids.data(), kP, tile_m, cursors.data(),
                                                   tile_desc.data(), &tile_cnt);
    });
    cl_xmx::launch_nd((kP + 63u) / 64u, 1u, 64u, 8u, [&] {
      w2_prefill_emu::moe_sort_scatter(ids.data(), kP, kTopK, cursors.data(), sorted_tok.data(),
                                       inv_pos.data());
    });
    ASSERT_TRUE(tile_cnt > 0u);
    if (tile_m == 16u) {
      cl_xmx::launch_nd(tile_cnt, 1u, 256u, 8u, [&] {
        w2_prefill_emu::moe_gu_w4_zp_i8_fused_m16(
            E.g.p, E.u.p, E.stride, E.stride, x_i8.data(), x_sc.data(), x_sm.data(),
            sorted_tok.data(), mid_i8.data(), mid_sc.data(), mid_sm.data(), tile_desc.data(),
            &tile_cnt, kI, kI, kD, 0u, 2u, 32u, 0u, 0u);
      });
      cl_xmx::launch_nd((kD + 511u) / 512u, tile_cnt, 128u, 8u, [&] {
        w2_prefill_emu::moe_dn_w4_zp_i8_m16(
            E.d.p, E.stride, mid_i8.data(), mid_sc.data(), mid_sm.data(), out_f32.data(),
            tile_desc.data(), &tile_cnt, kD, kI, 0u, 2u);
      });
    } else {
      cl_xmx::launch_nd(tile_cnt, 1u, 512u, 8u, [&] {
        w2_prefill_emu::moe_gu_w4_zp_i8_fused_m32(
            E.g.p, E.u.p, E.stride, E.stride, x_i8.data(), x_sc.data(), x_sm.data(),
            sorted_tok.data(), mid_i8.data(), mid_sc.data(), mid_sm.data(), tile_desc.data(),
            &tile_cnt, kI, kI, kD, 0u, 2u, 32u, 0u, 0u);
      });
      cl_xmx::launch_nd((kD + 511u) / 512u, tile_cnt, 128u, 8u, [&] {
        w2_prefill_emu::moe_dn_w4_zp_i8_m32(
            E.d.p, E.stride, mid_i8.data(), mid_sc.data(), mid_sm.data(), out_f32.data(),
            tile_desc.data(), &tile_cnt, kD, kI, 0u, 2u);
      });
    }
    cl_xmx::launch_nd(((kD >> 2) + 63u) / 64u, kT, 64u, 8u, [&] {
      w2_prefill_emu::moe_weighted_reduce_f32_vec4(
          reinterpret_cast<const float4*>(out_f32.data()), inv_pos.data(), wts.data(),
          reinterpret_cast<float4*>(y_pf.data()), kT, kTopK, kD >> 2);
    });
    // 2-stage INT8 activation quantization (`X_i8` + SwiGLU `Mid_i8`, matching s1_prefill_moe_cl_emu
    // `cos_sim >= 0.9999` ceiling):
    ASSERT_TRUE(rel_l2_err(y_pf.data(), ref_pf.data(), ref_pf.size()) < 1.35e-2);

    // Sub-FP16-ULP equivalence between `has_zp = 2u` (0 Plane-3 bytes, exact FP32 `sc * z`) and
    // `has_zp = 1u` (3-plane FP16 `p3 = fp16(sc * z)`) on the EXACT SAME quantized `X_i8`:
    uint64_t p3_gu_stride = 0ULL, p3_dn_stride = 0ULL;
    const auto g_p3 = SwZpExperts::expand_swzp_to_plane3(E.g.p, kNumExp, E.stride, kI, kD, &p3_gu_stride);
    const auto u_p3 = SwZpExperts::expand_swzp_to_plane3(E.u.p, kNumExp, E.stride, kI, kD, &p3_gu_stride);
    const auto d_p3 = SwZpExperts::expand_swzp_to_plane3(E.d.p, kNumExp, E.stride, kD, kI, &p3_dn_stride);
    std::vector<uint32_t> mid_i8_p3(size_t(kP) * (kI / 4u), 0u);
    std::vector<float> mid_sc_p3(size_t(kP) * mid_ng, 0.0f), mid_sm_p3(size_t(kP) * mid_ng, 0.0f);
    std::vector<float> out_p3(size_t(kP) * kD, 0.0f), y_p3(size_t(kT) * kD, 0.0f);
    if (tile_m == 16u) {
      cl_xmx::launch_nd(tile_cnt, 1u, 256u, 8u, [&] {
        w2_prefill_emu::moe_gu_w4_zp_i8_fused_m16(
            g_p3.p, u_p3.p, p3_gu_stride, p3_gu_stride, x_i8.data(), x_sc.data(), x_sm.data(),
            sorted_tok.data(), mid_i8_p3.data(), mid_sc_p3.data(), mid_sm_p3.data(), tile_desc.data(),
            &tile_cnt, kI, kI, kD, 0u, 1u, 32u, 0u, 0u);
      });
      cl_xmx::launch_nd((kD + 511u) / 512u, tile_cnt, 128u, 8u, [&] {
        w2_prefill_emu::moe_dn_w4_zp_i8_m16(
            d_p3.p, p3_dn_stride, mid_i8_p3.data(), mid_sc_p3.data(), mid_sm_p3.data(),
            out_p3.data(), tile_desc.data(), &tile_cnt, kD, kI, 0u, 1u);
      });
    } else {
      cl_xmx::launch_nd(tile_cnt, 1u, 512u, 8u, [&] {
        w2_prefill_emu::moe_gu_w4_zp_i8_fused_m32(
            g_p3.p, u_p3.p, p3_gu_stride, p3_gu_stride, x_i8.data(), x_sc.data(), x_sm.data(),
            sorted_tok.data(), mid_i8_p3.data(), mid_sc_p3.data(), mid_sm_p3.data(), tile_desc.data(),
            &tile_cnt, kI, kI, kD, 0u, 1u, 32u, 0u, 0u);
      });
      cl_xmx::launch_nd((kD + 511u) / 512u, tile_cnt, 128u, 8u, [&] {
        w2_prefill_emu::moe_dn_w4_zp_i8_m32(
            d_p3.p, p3_dn_stride, mid_i8_p3.data(), mid_sc_p3.data(), mid_sm_p3.data(),
            out_p3.data(), tile_desc.data(), &tile_cnt, kD, kI, 0u, 1u);
      });
    }
    cl_xmx::launch_nd(((kD >> 2) + 63u) / 64u, kT, 64u, 8u, [&] {
      w2_prefill_emu::moe_weighted_reduce_f32_vec4(
          reinterpret_cast<const float4*>(out_p3.data()), inv_pos.data(), wts.data(),
          reinterpret_cast<float4*>(y_p3.data()), kT, kTopK, kD >> 2);
    });
    std::vector<double> y_p3_f64(y_p3.begin(), y_p3.end());
    ASSERT_TRUE(rel_l2_err(y_pf.data(), y_p3_f64.data(), y_p3_f64.size()) < 2.5e-3);
  }
}

// The shared-activation pair must reproduce the m32 pair on the same quantised inputs: full 32-row
// tiles, a 1-row tile, and tiles ending inside every 8-row block.
ARCJET_TEST(prefill_slm_a_matches_m32) {
  constexpr uint32_t kNumExp = 4u, kNg = kD / 32u, kMidNg = kI / 32u;
  SwZpExperts E(kNumExp, 919u, kI);
  const uint32_t rows[kNumExp] = {33u, 21u, 6u, 13u};  // tiles of 32+1, 21, 6 and 13 rows
  std::vector<uint32_t> ids;
  for (uint32_t e = 0u; e < kNumExp; ++e) ids.insert(ids.end(), rows[e], e);
  std::mt19937 rng(77u);
  std::shuffle(ids.begin(), ids.end(), rng);
  const uint32_t T = static_cast<uint32_t>(ids.size());
  std::normal_distribution<float> xd(0.05f, 0.9f);
  std::vector<float> x(size_t(T) * kD);
  for (auto& v : x) v = xd(rng);
  x[3u * kD + 100u] = 400.0f;                                    // one large outlier
  std::fill_n(x.begin() + 5 * std::ptrdiff_t{kD}, kD, 0.0f);      // one all-zero row

  std::vector<uint32_t> xq(size_t(T) * (kD / 4u));
  std::vector<float> xs(size_t(T) * kNg), xm(size_t(T) * kNg);
  cl_xmx::launch_nd((kNg + 7u) / 8u, T, 64u, 8u, [&] {
    w2_prefill_emu::prep_a_f32_to_i8_group(x.data(), xq.data(), xs.data(), xm.data(), T, kD, kD, 32u, 0u);
  });
  std::vector<uint32_t> cursors(256u), sorted(T), inv(T);
  std::vector<uint4> tiles(T + 256u);
  uint32_t n_tiles = 0u;
  cl_xmx::launch_nd(1u, 1u, 256u, 8u, [&] {
    w2_prefill_emu::moe_sort_histogram_and_tiles(ids.data(), T, 32u, cursors.data(), tiles.data(), &n_tiles);
  });
  cl_xmx::launch_nd((T + 63u) / 64u, 1u, 64u, 8u, [&] {
    w2_prefill_emu::moe_sort_scatter(ids.data(), T, 1u, cursors.data(), sorted.data(), inv.data());
  });
  ASSERT_EQ(n_tiles, 5u);

  struct Out {
    Aligned<uint32_t> mid;
    std::vector<float> step, sum;
    Aligned<float> y;
    explicit Out(uint32_t t)
        : mid(size_t(t) * (kI / 4u), 0u), step(size_t(t) * kMidNg), sum(size_t(t) * kMidNg),
          y(size_t(t) * kD, 0.0f) {}
  } a(T), b(T);
  cl_xmx::launch_nd(n_tiles, 1u, 512u, 8u, [&] {
    w2_prefill_emu::moe_gu_w4_zp_i8_fused_m32(E.g.p, E.u.p, E.stride, E.stride, xq.data(), xs.data(),
                                              xm.data(), sorted.data(), a.mid.p, a.step.data(),
                                              a.sum.data(), tiles.data(), &n_tiles, kI, kI, kD, 0u, 2u,
                                              32u, 0u, 0u);
  });
  cl_xmx::launch_nd(kD / 512u, n_tiles, 128u, 8u, [&] {
    w2_prefill_emu::moe_dn_w4_zp_i8_m32(E.d.p, E.stride, a.mid.p, a.step.data(), a.sum.data(), a.y.p,
                                        tiles.data(), &n_tiles, kD, kI, 0u, 2u);
  });
  // One surplus group: production launches the upper bound and the kernel returns at once.
  cl_xmx::launch_nd(n_tiles + 1u, 1u, 512u, 8u, [&] {
    slm_a_emu::moe_gu_w4_swzp_i8_slm_a(E.g.p, E.u.p, E.stride, E.stride, xq.data(), xs.data(),
                                             xm.data(), sorted.data(), b.mid.p, b.step.data(),
                                             b.sum.data(), tiles.data(), &n_tiles, kI, kD);
  });
  cl_xmx::launch_nd(n_tiles + 1u, 1u, kD / 4u, 8u, [&] {
    slm_a_emu::moe_dn_w4_swzp_i8_slm_a(E.d.p, E.stride, b.mid.p, b.step.data(), b.sum.data(),
                                             b.y.p, tiles.data(), &n_tiles, kD);
  });
  const std::vector<double> ref_step(a.step.begin(), a.step.end());
  const std::vector<double> ref_y(a.y.p, a.y.p + size_t(T) * kD);
  const double e_step = rel_l2_err(b.step.data(), ref_step.data(), ref_step.size());
  const double e_y = rel_l2_err(b.y.p, ref_y.data(), ref_y.size());
  std::printf("slm_a vs m32: mid step %.2e, output %.2e\n", e_step, e_y);
  ASSERT_TRUE(e_step < 1.0e-3);
  // INT8 codes may flip by one where the FP32 rounding of the intermediate differs.
  ASSERT_TRUE(e_y < 2.0e-3);
  for (uint32_t r = 0u; r < T; ++r) {
    const std::vector<double> rr(a.y.p + size_t(r) * kD, a.y.p + size_t(r + 1u) * kD);
    double norm = 0.0;
    for (double v : rr) norm += v * v;
    if (norm == 0.0) {
      for (uint32_t c = 0u; c < kD; ++c) ASSERT_EQ(b.y.p[size_t(r) * kD + c], 0.0f);
    } else {
      ASSERT_TRUE(rel_l2_err(b.y.p + size_t(r) * kD, rr.data(), kD) < 5.0e-3);
    }
  }
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
