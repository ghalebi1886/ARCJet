#include "test_harness.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "arcjet/cpu_ops.h"
#include "arcjet/format.h"
#include "arcjet/repack_xe.h"
#include "arcjet/xe_decode_v14.h"
#include "arcjet/xe_dispatch.h"
#include "xe_mtp_dispatch.h"
#include "xe_token_select.h"

#include "cl_cpu_shim.h"

namespace {

inline float fp16_to_f32_host(uint16_t h) noexcept {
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

inline uint16_t f32_to_fp16_host(float f) noexcept {
  uint32_t x = 0u;
  std::memcpy(&x, &f, sizeof(x));
  const uint32_t sign = (x >> 16) & 0x8000u;
  const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = x & 0x007FFFFFu;
  if (exp <= 0) {
    return static_cast<uint16_t>(sign);
  }
  if (exp >= 31) {
    return static_cast<uint16_t>(sign | 0x7C00u);
  }
  const uint32_t h_mant = (mant + 0x00001000u) >> 13;
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (h_mant & 0x03FFu));
}

std::string read_text_file(const std::string& path) {
  std::ifstream ifs(path);
  std::ostringstream oss;
  oss << ifs.rdbuf();
  return oss.str();
}

bool contains_identifier_token(const std::string& text, const std::string& ident) {
  const size_t n = ident.size();
  if (n == 0u) return false;
  auto is_ident_char = [](char c) noexcept {
    const unsigned char u = static_cast<unsigned char>(c);
    return std::isalnum(u) != 0 || c == '_';
  };
  size_t pos = 0u;
  while ((pos = text.find(ident, pos)) != std::string::npos) {
    const bool left_ok = (pos == 0u) || !is_ident_char(text[pos - 1u]);
    const bool right_ok = (pos + n >= text.size()) || !is_ident_char(text[pos + n]);
    if (left_ok && right_ok) return true;
    pos += n;
  }
  return false;
}

std::vector<std::string> parse_sg8_macro_expanded_kernels(const std::string& cl_text) {
  static const char* kMacroNames[] = {
      "DEFINE_MTP_SG8_KERNELS(",
      "DEFINE_MTP_SG8_KERNELS_IMPL(",
  };
  static const char* kPrefixes[] = {
      "mtp_small_m_matmul_",
      "mtp_small_m_matmul_wide_",
      "mtp_eu_gate_up_swiglu_",
      "mtp_eu_down_",
      "mtp_hc_down_silu_split_",
      "mtp_hc_up_mix_collapse_",
  };
  std::vector<std::string> expanded;
  std::istringstream lines(cl_text);
  std::string line;
  bool in_pp_continuation = false;
  while (std::getline(lines, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    const bool ends_with_backslash = !line.empty() && line.back() == '\\';
    if (in_pp_continuation) {
      in_pp_continuation = ends_with_backslash;
      continue;
    }
    size_t start = 0u;
    while (start < line.size() && std::isspace(static_cast<unsigned char>(line[start])) != 0) {
      ++start;
    }
    if (start >= line.size() ||
        (start + 1u < line.size() && line[start] == '/' && line[start + 1u] == '/')) {
      continue;
    }
    if (line[start] == '#') {
      in_pp_continuation = ends_with_backslash;
      continue;
    }
    for (const char* mname : kMacroNames) {
      const size_t mlen = std::strlen(mname);
      if (line.compare(start, mlen, mname) == 0) {
        size_t tag_b = start + mlen;
        while (tag_b < line.size() && std::isspace(static_cast<unsigned char>(line[tag_b])) != 0) {
          ++tag_b;
        }
        size_t tag_e = tag_b;
        while (tag_e < line.size() &&
               (std::isalnum(static_cast<unsigned char>(line[tag_e])) != 0 ||
                line[tag_e] == '_')) {
          ++tag_e;
        }
        if (tag_e > tag_b) {
          const std::string tag = line.substr(tag_b, tag_e - tag_b);
          for (const char* pfx : kPrefixes) {
            expanded.push_back(std::string(pfx) + tag);
          }
        }
      }
    }
  }
  return expanded;
}

}  // namespace

// ============================================================================
// 1. CPU-emulation namespace for `deltanet_tape.cl`
// ============================================================================
namespace t48_dn_tape_emu {

inline std::atomic<uint64_t> g_state_float_reads{0};
inline std::atomic<uint64_t> g_state_float_writes{0};
inline thread_local uint tl_wg_y = 0;

inline uint get_group_id(int dim) { return (dim == 1) ? tl_wg_y : cl_cpu::tl_wg; }

struct TrackedFloatElem {
  float* p;
  operator float() const noexcept {
    g_state_float_reads.fetch_add(1, std::memory_order_relaxed);
    return *p;
  }
  TrackedFloatElem& operator=(float v) noexcept {
    g_state_float_writes.fetch_add(1, std::memory_order_relaxed);
    *p = v;
    return *this;
  }
};

struct TrackedFloat4Elem {
  float4* p;
  operator float4() const noexcept {
    g_state_float_reads.fetch_add(4, std::memory_order_relaxed);
    return *p;
  }
  TrackedFloat4Elem& operator=(float4 v) noexcept {
    g_state_float_writes.fetch_add(4, std::memory_order_relaxed);
    *p = v;
    return *this;
  }
};

struct TrackedFloat4Ptr {
  float4* base = nullptr;
  TrackedFloat4Ptr() = default;
  explicit TrackedFloat4Ptr(float4* b) : base(b) {}
  TrackedFloat4Ptr operator+(ulong off) const noexcept { return TrackedFloat4Ptr(base + off); }
  TrackedFloat4Elem operator[](ulong idx) const noexcept { return TrackedFloat4Elem{base + idx}; }
};

struct TrackedFloatPtr {
  float* base = nullptr;
  TrackedFloatPtr() = default;
  explicit TrackedFloatPtr(float* b) : base(b) {}
  explicit TrackedFloatPtr(TrackedFloat4Ptr p4) : base(&p4.base->x) {}
  TrackedFloatPtr operator+(ulong off) const noexcept { return TrackedFloatPtr(base + off); }
  TrackedFloatElem operator[](ulong idx) const noexcept { return TrackedFloatElem{base + idx}; }
};

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-pragmas"
#endif
#include "dn_tape_tracked.inc"
#if defined(__clang__)
#pragma clang diagnostic pop
#endif

}  // namespace t48_dn_tape_emu

// ============================================================================
// 2. CPU-emulation namespace for `mtp_eu_v4` + `MoE-Spec` budgeted union
// ============================================================================
namespace t48_mtp_emu {

using uchar = uint8_t;
using ushort = uint16_t;

struct uchar4 {
  uchar x, y, z, w;
};
struct ushort2 {
  ushort s0, s1;
};
struct uint4 {
  uint s0, s1, s2, s3;
};
struct uint8 {
  uint s0, s1, s2, s3, s4, s5, s6, s7;
};

inline std::atomic<uint64_t> g_mid_out_reads{0};
inline std::atomic<uint64_t> g_mid_out_writes{0};
// Ticket 04 (v15): counts every sub-group weight-stream block_read call (gate/up/down) so the
// host test can prove an M=5 expert is streamed ONCE (cnt=5 single pass) vs the legacy 4+1 split.
inline std::atomic<uint64_t> g_weight_stream_reads{0};
inline thread_local uint tl_wg_y = 0;
inline thread_local uint tl_local_size = 64;
inline thread_local uint tl_global_id_0 = 0;
inline thread_local uint tl_global_id_1 = 0;

inline uint get_group_id(int dim) noexcept { return (dim == 1) ? tl_wg_y : cl_cpu::tl_wg; }
inline uint get_local_id(int) noexcept { return cl_cpu::tl_lane; }
inline uint get_local_size(int) noexcept { return tl_local_size; }
inline uint get_global_id(int dim) noexcept {
  return (dim == 1) ? tl_global_id_1 : tl_global_id_0;
}
inline uint get_sub_group_id() noexcept { return cl_cpu::tl_lane >> 3; }
inline uint get_sub_group_local_id() noexcept { return cl_cpu::tl_lane & 7u; }
inline void barrier(int) { cl_cpu::g_barrier->wait(); }

inline uint min(uint a, uint b) noexcept { return (a < b) ? a : b; }

inline uint atomic_inc(uint* p) noexcept {
  return std::atomic_ref<uint>(*p).fetch_add(1u, std::memory_order_relaxed);
}
inline uint atomic_xchg(uint* p, uint v) noexcept {
  return std::atomic_ref<uint>(*p).exchange(v, std::memory_order_relaxed);
}
inline bool isfinite(float x) noexcept { return std::isfinite(x); }

inline float4 operator+(float4 a, float4 b) noexcept {
  return {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w};
}
inline float4& operator+=(float4& a, const float4& b) noexcept {
  a.x += b.x;
  a.y += b.y;
  a.z += b.z;
  a.w += b.w;
  return a;
}

inline float dot(float4 a, float4 b) noexcept {
  return (a.x * b.x + a.y * b.y) + (a.z * b.z + a.w * b.w);
}

inline float4 vload4(ulong off, const float* p) noexcept {
  const float* q = p + off * 4ul;
  return {q[0], q[1], q[2], q[3]};
}

inline void vstore4(float4 v, ulong off, float* p) noexcept {
  float* q = p + off * 4ul;
  q[0] = v.x;
  q[1] = v.y;
  q[2] = v.z;
  q[3] = v.w;
}

inline float mtp_sigmoid(float x) noexcept { return 1.0f / (1.0f + std::exp(-x)); }
inline float mtp_silu(float x) noexcept { return x * mtp_sigmoid(x); }
inline float mtp_sum_f4(float4 v) noexcept { return (v.x + v.y) + (v.z + v.w); }
inline float u16_to_f32(ushort h) noexcept { return fp16_to_f32_host(h); }
inline float decode_w4_sw_scale(ushort sw) noexcept {
  return u16_to_f32(static_cast<ushort>((sw & 0x0FFFu) << 3));
}
inline float decode_w4_sw_zero(ushort sw) noexcept {
  return static_cast<float>(sw >> 12);
}
inline void decode_w4_scale_and_zp(ushort sw,
                                   const ushort* p3_ptr,
                                   ulong p3_idx,
                                   uint has_zp,
                                   float* sc_out,
                                   float* zp_out) noexcept {
  if (has_zp == 2u) {
    const float sc = decode_w4_sw_scale(sw);
    *sc_out = sc;
    *zp_out = sc * decode_w4_sw_zero(sw);
  } else {
    const float sc = u16_to_f32(sw);
    *sc_out = sc;
    *zp_out = (has_zp != 0u) ? u16_to_f32(p3_ptr[p3_idx]) : 0.0f;
  }
}

inline uchar4 as_uchar4(uint u) noexcept {
  return {static_cast<uchar>(u & 0xFFu), static_cast<uchar>((u >> 8) & 0xFFu),
          static_cast<uchar>((u >> 16) & 0xFFu), static_cast<uchar>((u >> 24) & 0xFFu)};
}
inline float4 convert_float4(uchar4 v) noexcept {
  return {static_cast<float>(v.x), static_cast<float>(v.y), static_cast<float>(v.z),
          static_cast<float>(v.w)};
}

inline float4 OPT_LOAD_X4(const float* base_f, int imm_off) noexcept {
  const float* q = base_f + static_cast<ptrdiff_t>(imm_off) * 4;
  return {q[0], q[1], q[2], q[3]};
}
inline float4 OPT_LOAD_X4(const float4* base_f4, int imm_off) noexcept {
  return base_f4[imm_off];
}
inline float OPT_LOAD_F32(const float* p) noexcept { return *p; }
inline uint OPT_LOAD_U32(const uint* p) noexcept { return *p; }

inline ushort2 intel_sub_group_block_read_us2(const ushort* base) noexcept {
  g_weight_stream_reads.fetch_add(1, std::memory_order_relaxed);
  const uint lane = get_sub_group_local_id();
  return {base[0u * 8u + lane], base[1u * 8u + lane]};
}
inline uint4 intel_sub_group_block_read4(const uint* base) noexcept {
  g_weight_stream_reads.fetch_add(1, std::memory_order_relaxed);
  const uint lane = get_sub_group_local_id();
  return {base[0u * 8u + lane], base[1u * 8u + lane], base[2u * 8u + lane], base[3u * 8u + lane]};
}
inline uint8 intel_sub_group_block_read8(const uint* base) noexcept {
  g_weight_stream_reads.fetch_add(1, std::memory_order_relaxed);
  const uint lane = get_sub_group_local_id();
  return {base[0u * 8u + lane], base[1u * 8u + lane], base[2u * 8u + lane], base[3u * 8u + lane],
          base[4u * 8u + lane], base[5u * 8u + lane], base[6u * 8u + lane], base[7u * 8u + lane]};
}

inline void unpack_nib8_u4(uint wu, float4* qe, float4* qo) noexcept {
  *qe = convert_float4(as_uchar4(wu & 0x0F0F0F0Fu));
  *qo = convert_float4(as_uchar4((wu >> 4) & 0x0F0F0F0Fu));
}

struct TrackedMidOutElem {
  float* p;
  operator float() const noexcept {
    g_mid_out_reads.fetch_add(1, std::memory_order_relaxed);
    return *p;
  }
  TrackedMidOutElem& operator=(float v) noexcept {
    g_mid_out_writes.fetch_add(1, std::memory_order_relaxed);
    *p = v;
    return *this;
  }
};

struct TrackedMidOutPtr {
  float* base = nullptr;
  TrackedMidOutPtr() = default;
  explicit TrackedMidOutPtr(float* b) : base(b) {}
  TrackedMidOutElem operator[](ulong idx) const noexcept { return TrackedMidOutElem{base + idx}; }
};

#define __restrict__
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-pragmas"
#endif
#include "mtp_v4_tracked.inc"
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
#undef __restrict__

// Ticket 05: MTP v2 strided + W4 range helpers (g32 + g128 paired paths).
// BM=1 instantiations only consume q0/s0; silence unused-slot warnings in emu.
#define __restrict__
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-pragmas"
#pragma clang diagnostic ignored "-Wunused-variable"
#endif
#include "mtp_v2_t05.inc"
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
#undef __restrict__

// Ticket 12: dedicated W4_XE g128 kernels split out of the shared g32 kernels.
#define __restrict__
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-pragmas"
#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-function"
#endif
#include "mtp_g128.inc"
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
#undef __restrict__

}  // namespace t48_mtp_emu

// ============================================================================
// 3. CPU-emulation namespace for `W4_XE` v2 / `dp4a` / `HI4/LO4` `lm_head`
// ============================================================================
namespace t48_gemv_emu {

using uchar = uint8_t;
using ushort = uint16_t;
using schar = int8_t;

struct uchar4 {
  uchar x, y, z, w;
};
struct char4 {
  schar x, y, z, w;
};
struct ushort8 {
  ushort s0, s1, s2, s3, s4, s5, s6, s7;
};
struct ushort2 {
  ushort s0, s1;
};
struct uint4 {
  uint s0, s1, s2, s3;
};
struct uint8 {
  uint s0, s1, s2, s3, s4, s5, s6, s7;
};
struct half4 {
  float x, y, z, w;
};

inline thread_local uint tl_wg_y = 0;
inline thread_local uint tl_local_size = 64;
inline thread_local uint tl_global_id_0 = 0;
inline thread_local uint tl_num_groups = 1;
inline thread_local uint tl_sg_size = 8;

inline uint get_group_id(int dim) noexcept { return (dim == 1) ? tl_wg_y : cl_cpu::tl_wg; }
inline uint get_num_groups(int) noexcept { return tl_num_groups; }
inline uint get_local_id(int) noexcept { return cl_cpu::tl_lane; }
inline uint get_local_size(int) noexcept { return tl_local_size; }
inline uint get_global_id(int) noexcept { return tl_global_id_0; }
inline uint get_sub_group_id() noexcept {
  return (tl_sg_size == 16u) ? (cl_cpu::tl_lane >> 4) : (cl_cpu::tl_lane >> 3);
}
inline uint get_sub_group_local_id() noexcept {
  return (tl_sg_size == 16u) ? (cl_cpu::tl_lane & 15u) : (cl_cpu::tl_lane & 7u);
}
inline void barrier(int) { cl_cpu::g_barrier->wait(); }

inline float g_sg16_f[16]{};
inline uint g_sg16_u[16]{};
inline float sub_group_reduce_max(float v) {
  const uint l = get_sub_group_local_id();
  g_sg16_f[l] = v;
  cl_cpu::g_barrier->wait();
  float m = g_sg16_f[0];
  for (uint i = 1u; i < 16u; ++i) m = std::fmax(m, g_sg16_f[i]);
  cl_cpu::g_barrier->wait();
  return m;
}
inline uint intel_sub_group_shuffle_down(uint cur, uint /*next*/, uint delta) {
  const uint l = get_sub_group_local_id();
  g_sg16_u[l] = cur;
  cl_cpu::g_barrier->wait();
  const uint res = (l + delta < 16u) ? g_sg16_u[l + delta] : cur;
  cl_cpu::g_barrier->wait();
  return res;
}
inline bool isfinite(float x) noexcept { return std::isfinite(x); }

inline uint min(uint a, uint b) noexcept { return (a < b) ? a : b; }
inline float fabs(float x) noexcept { return std::fabs(x); }
inline float fmax(float a, float b) noexcept { return std::fmax(a, b); }

inline float4 operator+(float4 a, float4 b) noexcept {
  return {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w};
}
inline float4& operator+=(float4& a, const float4& b) noexcept {
  a.x += b.x;
  a.y += b.y;
  a.z += b.z;
  a.w += b.w;
  return a;
}
inline float dot(float4 a, float4 b) noexcept {
  return (a.x * b.x + a.y * b.y) + (a.z * b.z + a.w * b.w);
}
inline float sum_f4(float4 v) noexcept { return (v.x + v.y) + (v.z + v.w); }
inline float u16_to_f32(ushort h) noexcept { return fp16_to_f32_host(h); }
inline float decode_w4_sw_scale(ushort sw) noexcept {
  return u16_to_f32(static_cast<ushort>((sw & 0x0FFFu) << 3));
}
inline float decode_w4_sw_zero(ushort sw) noexcept {
  return static_cast<float>(sw >> 12);
}
inline void decode_w4_scale_and_zp(ushort sw,
                                   const ushort* p3_ptr,
                                   ulong p3_idx,
                                   uint has_zp,
                                   float* sc_out,
                                   float* zp_out) noexcept {
  if (has_zp == 2u) {
    const float sc = decode_w4_sw_scale(sw);
    *sc_out = sc;
    *zp_out = sc * decode_w4_sw_zero(sw);
  } else {
    const float sc = u16_to_f32(sw);
    *sc_out = sc;
    *zp_out = (has_zp != 0u) ? u16_to_f32(p3_ptr[p3_idx]) : 0.0f;
  }
}
inline float round_f16(float f) noexcept { return fp16_to_f32_host(f32_to_fp16_host(f)); }

inline half4 convert_half4(float4 v) noexcept {
  return {round_f16(v.x), round_f16(v.y), round_f16(v.z), round_f16(v.w)};
}
inline half4 convert_half4(uchar4 v) noexcept {
  return {static_cast<float>(v.x), static_cast<float>(v.y), static_cast<float>(v.z),
          static_cast<float>(v.w)};
}
inline float dot_h4_f32(half4 a, float4 b) noexcept {
  return (a.x * b.x + a.y * b.y) + (a.z * b.z + a.w * b.w);
}

inline uchar4 as_uchar4(uint u) noexcept {
  return {static_cast<uchar>(u & 0xFFu), static_cast<uchar>((u >> 8) & 0xFFu),
          static_cast<uchar>((u >> 16) & 0xFFu), static_cast<uchar>((u >> 24) & 0xFFu)};
}
inline char4 as_char4(uint u) noexcept {
  return {static_cast<schar>(u & 0xFFu), static_cast<schar>((u >> 8) & 0xFFu),
          static_cast<schar>((u >> 16) & 0xFFu), static_cast<schar>((u >> 24) & 0xFFu)};
}
inline float4 convert_float4(uchar4 v) noexcept {
  return {static_cast<float>(v.x), static_cast<float>(v.y), static_cast<float>(v.z),
          static_cast<float>(v.w)};
}
inline float4 convert_float4(char4 v) noexcept {
  return {static_cast<float>(v.x), static_cast<float>(v.y), static_cast<float>(v.z),
          static_cast<float>(v.w)};
}
inline float dot_nib8_u4(uint wu, float4 xa, float4 xb) noexcept {
  const float4 q_even = convert_float4(as_uchar4(wu & 0x0F0F0F0Fu));
  const float4 q_odd = convert_float4(as_uchar4((wu >> 4) & 0x0F0F0F0Fu));
  const float4 x_even = {xa.x, xa.z, xb.x, xb.z};
  const float4 x_odd = {xa.y, xa.w, xb.y, xb.w};
  return dot(q_even, x_even) + dot(q_odd, x_odd);
}
inline int dp4a_ss_i32(uint a, uint b, int acc) noexcept {
  int sum = acc;
  for (uint i = 0u; i < 4u; ++i) {
    const int8_t sa = static_cast<int8_t>((a >> (i * 8u)) & 0xFFu);
    const int8_t sb = static_cast<int8_t>((b >> (i * 8u)) & 0xFFu);
    sum += static_cast<int>(sa) * static_cast<int>(sb);
  }
  return sum;
}

inline float4 OPT_LOAD_X4(const float4* base_f4, int imm_off) noexcept {
  return base_f4[imm_off];
}
inline float OPT_LOAD_F32(const float* p) noexcept { return *p; }
inline uint OPT_LOAD_U32(const uint* p) noexcept { return *p; }

inline ushort2 intel_sub_group_block_read_us2(const ushort* base) noexcept {
  const uint lane = get_sub_group_local_id();
  return {base[0u * 8u + lane], base[1u * 8u + lane]};
}
inline uint4 intel_sub_group_block_read4(const uint* base) noexcept {
  const uint lane = get_sub_group_local_id();
  return {base[0u * 8u + lane], base[1u * 8u + lane], base[2u * 8u + lane], base[3u * 8u + lane]};
}
inline uint8 intel_sub_group_block_read8(const uint* base) noexcept {
  const uint lane = get_sub_group_local_id();
  return {base[0u * 8u + lane], base[1u * 8u + lane], base[2u * 8u + lane], base[3u * 8u + lane],
          base[4u * 8u + lane], base[5u * 8u + lane], base[6u * 8u + lane], base[7u * 8u + lane]};
}
inline ushort8 intel_sub_group_block_read_us8(const ushort* base) noexcept {
  const uint lane = get_sub_group_local_id();
  return {base[0u * 8u + lane], base[1u * 8u + lane], base[2u * 8u + lane], base[3u * 8u + lane],
          base[4u * 8u + lane], base[5u * 8u + lane], base[6u * 8u + lane], base[7u * 8u + lane]};
}
inline void opt_write_y(float* y, uint n, float val, float alpha, float beta) noexcept {
  if (beta == 0.0f) {
    y[n] = alpha * val;
  } else {
    y[n] = std::fma(alpha, val, beta * y[n]);
  }
}

#define __restrict__
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-pragmas"
#endif
#include "gemv_v14.inc"
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
#undef __restrict__

// Ticket 05: MoE strided + tall rb4 generic W4_XE kernels (g32 + g128 paths).
#define __restrict__
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-pragmas"
#endif
#include "gemv_t05.inc"
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
#undef __restrict__

// Ticket 14: W4_XE HC 8-kb fast-path helper. The test namespace stubs the non-W4 dispatch
// branches (only dtype 4 = W4_XE is exercised here) so the production sg8_hc_range_any body
// and its production sg8_range_w4 fallback compile and run unchanged.
inline float sg8_range_any(const uchar* W, const float* x, uint dtype, uint nb_cnt, uint nb,
                           uint lane, uint K, uint gs_shift, uint has_zp, uint kb_lo, uint kb_hi) noexcept {
  if (dtype == 4u) {
    return sg8_range_w4(W, x, nb_cnt, nb, lane, K, gs_shift, has_zp, kb_lo, kb_hi);
  }
  return 0.0f;
}

#define __restrict__
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-pragmas"
#endif
#include "hc_w4.inc"
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
#undef __restrict__

}  // namespace t48_gemv_emu

// ============================================================================
// 4. CPU-emulation namespace for FlashInfer GPU Dual-Pivot OpenCL C kernels
// ============================================================================
namespace t48_pivot_emu {

inline constexpr uint ST_NEED_GUMBEL = 15u;

struct uint2 {
  uint x, y;
};
struct uint4 {
  uint x, y, z, w;
};

inline thread_local uint tl_num_groups = 1;
inline thread_local uint tl_global_id_0 = 0;

inline uint get_group_id(int) noexcept { return cl_cpu::tl_wg; }
inline uint get_num_groups(int) noexcept { return tl_num_groups; }
inline uint get_local_id(int) noexcept { return cl_cpu::tl_lane; }
inline uint get_global_id(int) noexcept { return tl_global_id_0; }
inline uint get_sub_group_id() noexcept { return cl_cpu::tl_lane >> 4; }
inline uint get_sub_group_local_id() noexcept { return cl_cpu::tl_lane & 15u; }
inline void barrier(int) { cl_cpu::g_barrier->wait(); }

inline float as_float(uint u) noexcept {
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}
inline uint as_uint(float f) noexcept {
  uint u = 0u;
  std::memcpy(&u, &f, sizeof(u));
  return u;
}
inline float log(float x) noexcept { return std::log(x); }
inline bool is_unmasked_idx(const uint* vocab_map, uint idx) noexcept {
  return (vocab_map == nullptr) || (vocab_map[idx] != 0xFFFFFFFFu);
}
inline bool is_valid_sampled_f32(float v) noexcept {
  return !std::isnan(v) && v > -std::numeric_limits<float>::infinity();
}
inline bool cand_is_better(float av, uint ai, uint af, float bv, uint bi, uint bf) noexcept {
  if (af == 0u) return false;
  if (bf == 0u) return true;
  if (av != bv) return av > bv;
  return ai < bi;
}
inline uint4 philox4x32_10(uint2 key, uint4 ctr) noexcept {
  const auto out =
      arcjet::xe::gemv::philox4x32_10(key.x, key.y, ctr.x, ctr.y, ctr.z, ctr.w);
  return {out.v[0], out.v[1], out.v[2], out.v[3]};
}
inline float philox_uniform_01(uint r) noexcept {
  return arcjet::xe::gemv::philox_uniform_01(r);
}

// Per-WG subgroup scratch + per-subgroup 16-lane barriers (distinct from WG barrier!)
inline float g_shuf_f[16][16]{};
inline uint g_shuf_u[16][16]{};
inline cl_cpu::Barrier* g_sg_bars[16]{};

inline float intel_sub_group_shuffle_xor(float v, uint mask) {
  const uint sg = get_sub_group_id();
  const uint l = get_sub_group_local_id();
  g_shuf_f[sg][l] = v;
  g_sg_bars[sg]->wait();
  const float r = g_shuf_f[sg][l ^ mask];
  g_sg_bars[sg]->wait();
  return r;
}
inline uint intel_sub_group_shuffle_xor(uint v, uint mask) {
  const uint sg = get_sub_group_id();
  const uint l = get_sub_group_local_id();
  g_shuf_u[sg][l] = v;
  g_sg_bars[sg]->wait();
  const uint r = g_shuf_u[sg][l ^ mask];
  g_sg_bars[sg]->wait();
  return r;
}
inline float sub_group_reduce_add(float v) {
  const uint sg = get_sub_group_id();
  const uint l = get_sub_group_local_id();
  g_shuf_f[sg][l] = v;
  g_sg_bars[sg]->wait();
  float s = 0.0f;
  for (uint i = 0u; i < 16u; ++i) s += g_shuf_f[sg][i];
  g_sg_bars[sg]->wait();
  return s;
}

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-pragmas"
#endif
#include "token_select_pivot.inc"
#if defined(__clang__)
#pragma clang diagnostic pop
#endif

}  // namespace t48_pivot_emu

// ============================================================================
// Tests
// ============================================================================

ARCJET_TEST(t48_xe_mtp_aot_l3_bypass_and_env_toggles) {
  const std::string cmake_src =
      read_text_file(std::string(ARCJET_SOURCE_DIR) + "/src/kernels/xe/mtp/CMakeLists.txt");
  // Scoped STREAM_BYPASS_L2 ON: ONLY xe_moe_w4_fused_aot (NOT xe_mtp_aot with xe_mtp_ops /
  // xe_moe_w4_dpas / xe_dense_w8_dpas which reuse activations in L2!).
  const size_t mtp_aot_pos = cmake_src.find("TARGET xe_mtp_aot");
  const size_t fused_aot_pos = cmake_src.find("TARGET xe_moe_w4_fused_aot");
  ASSERT_TRUE(mtp_aot_pos != std::string::npos && fused_aot_pos != std::string::npos);
  const size_t bypass_pos = cmake_src.find("STREAM_BYPASS_L2 ON");
  ASSERT_TRUE(bypass_pos != std::string::npos);
  ASSERT_TRUE(cmake_src.find("STREAM_BYPASS_L2 ON", bypass_pos + 19u) == std::string::npos);
  if (mtp_aot_pos < fused_aot_pos) {
    ASSERT_TRUE(bypass_pos > fused_aot_pos);
  } else {
    ASSERT_TRUE(bypass_pos > fused_aot_pos && bypass_pos < mtp_aot_pos);
  }
  ASSERT_TRUE(cmake_src.find("INTERNAL_OPTIONS \"-cl-store-cache-default=2\"") !=
              std::string::npos);
  ASSERT_TRUE(cmake_src.find("-cl-load-cache-default=5") == std::string::npos);

  const std::string dflash2_cmake =
      read_text_file(std::string(ARCJET_SOURCE_DIR) + "/src/kernels/xe/dflash2/CMakeLists.txt");
  ASSERT_TRUE(dflash2_cmake.find("STREAM_BYPASS_L2") == std::string::npos);
  ASSERT_TRUE(dflash2_cmake.find("INTERNAL_OPTIONS \"-cl-store-cache-default=2\"") !=
              std::string::npos);
  ASSERT_TRUE(dflash2_cmake.find("-cl-load-cache-default=5") == std::string::npos);

  const std::string gemm_cmake =
      read_text_file(std::string(ARCJET_SOURCE_DIR) + "/src/kernels/xe/gemm/CMakeLists.txt");
  ASSERT_TRUE(gemm_cmake.find("-cl-load-cache-default=5") == std::string::npos);

  const std::string mtp_cl =
      read_text_file(std::string(ARCJET_SOURCE_DIR) + "/src/kernels/xe/mtp/xe_mtp_ops.cl");
  ASSERT_TRUE(mtp_cl.find("LSC_LDCC_L1C_L3C") != std::string::npos);
  ASSERT_TRUE(mtp_cl.find("mtp_eu_gate_up_swiglu_w4_xe_v4") != std::string::npos);
  ASSERT_TRUE(mtp_cl.find("mtp_eu_down_w4_xe_v4") != std::string::npos);

  // Ticket 11 (v15): V4 must stay BM<=4 (no m_chunk arg / BM=5 loops) to compile spill-free.
  const size_t v4_begin = mtp_cl.find("// BEGIN_T48_MTP_EU_V4");
  const size_t v4_end = mtp_cl.find("// END_T48_MTP_EU_V4");
  ASSERT_TRUE(v4_begin != std::string::npos && v4_end != std::string::npos && v4_begin < v4_end);
  const std::string v4_section = mtp_cl.substr(v4_begin, v4_end - v4_begin);
  ASSERT_TRUE(v4_section.find("m_chunk") == std::string::npos);
  ASSERT_TRUE(v4_section.find("MTP_V4_ACC_5") == std::string::npos);
  ASSERT_TRUE(v4_section.find("MTP_V4_GU_NOZP_LOOP(5)") == std::string::npos);
  ASSERT_TRUE(v4_section.find("MTP_V4_GU_NOZP_SHARED_LOOP(5)") == std::string::npos);

  // Env toggle defaults
  unsetenv("ARCJET_MTP_EU_V4");
  unsetenv("ARCJET_MTP_EU_M5_SINGLE");
  unsetenv("ARCJET_W4_OPT_V2");
  unsetenv("ARCJET_W4_DP4A");
  unsetenv("ARCJET_LM_HEAD_HI4");
  unsetenv("ARCJET_TOKEN_SELECT_DUAL_PIVOT");
  unsetenv("ARCJET_MOE_SPEC_BUDGET");
  ASSERT_TRUE(arcjet::xe::mtp::moe_eu_v4_enabled());
  ASSERT_TRUE(arcjet::xe::mtp::moe_eu_m5_single_enabled());
  setenv("ARCJET_MTP_EU_M5_SINGLE", "0", 1);
  ASSERT_TRUE(!arcjet::xe::mtp::moe_eu_m5_single_enabled());
  unsetenv("ARCJET_MTP_EU_M5_SINGLE");
  ASSERT_TRUE(arcjet::xe::gemv::w4_opt_v2_enabled());
  ASSERT_TRUE(!arcjet::xe::gemv::w4_dp4a_enabled());
  ASSERT_TRUE(!arcjet::xe::gemv::lm_head_hi4_enabled());
  ASSERT_TRUE(arcjet::xe::gemv::token_select_dual_pivot_enabled());
  ASSERT_EQ(arcjet::xe::mtp::moe_spec_budget_from_env(), 0u);
}

ARCJET_TEST(t11_mtp_eu_m5_routes_to_v4) {
  // Defaults: V4 enabled, V3 enabled, V2 opt-in, M5 single-pass enabled.
  // Ticket 02: M=5 routes to the spill-free BM<=4 V4 kernel (internal 4+1 chunks), not V3.
  auto def = arcjet::xe::mtp::moe_eu_select_w4_route(5u, true, false, true, true);
  ASSERT_TRUE(def.use_v4);
  ASSERT_TRUE(!def.use_v3);
  ASSERT_TRUE(!def.use_v2);
  ASSERT_EQ(def.m_chunk, 5u);

  // M=1..4 keep using V4 with the same m_chunk setting.
  for (uint32_t M = 1u; M <= 4u; ++M) {
    auto m = arcjet::xe::mtp::moe_eu_select_w4_route(M, true, false, true, true);
    ASSERT_TRUE(m.use_v4);
    ASSERT_TRUE(!m.use_v3);
    ASSERT_EQ(m.m_chunk, 5u);
  }

  // ARCJET_MTP_EU_M5_SINGLE=0 fallback: legacy 4+1 split stays on V4.
  auto legacy = arcjet::xe::mtp::moe_eu_select_w4_route(5u, true, false, true, false);
  ASSERT_TRUE(legacy.use_v4);
  ASSERT_TRUE(!legacy.use_v3);
  ASSERT_EQ(legacy.m_chunk, 4u);

  // ARCJET_MTP_EU_V4=0 fallback: V3 handles M=5 single-pass.
  auto v3fb = arcjet::xe::mtp::moe_eu_select_w4_route(5u, false, false, true, true);
  ASSERT_TRUE(!v3fb.use_v4);
  ASSERT_TRUE(v3fb.use_v3);
  ASSERT_EQ(v3fb.m_chunk, 5u);

  // V3 disabled while V4 enabled: M=5 still uses V4 (no V3 dependency).
  auto v3off = arcjet::xe::mtp::moe_eu_select_w4_route(5u, true, false, false, true);
  ASSERT_TRUE(v3off.use_v4);
  ASSERT_TRUE(!v3off.use_v3 && !v3off.use_v2);
  ASSERT_EQ(v3off.m_chunk, 5u);

  // Legacy V2 W4_XE kernels were removed in v2.0 spill cleanup: when V4 is disabled and V3 is
  // enabled, v2_enabled=true routes cleanly to V3; when both V4 and V3 are disabled, all W4 SIMT
  // routes stay false so dispatch returns an explicit UNSUPPORTED error instead of missing-kernel.
  auto v2_to_v3 = arcjet::xe::mtp::moe_eu_select_w4_route(4u, false, true, true, true);
  ASSERT_TRUE(!v2_to_v3.use_v4 && v2_to_v3.use_v3 && !v2_to_v3.use_v2);
  ASSERT_EQ(v2_to_v3.m_chunk, 5u);

  auto all_off = arcjet::xe::mtp::moe_eu_select_w4_route(4u, false, true, false, true);
  ASSERT_TRUE(!all_off.use_v4 && !all_off.use_v3 && !all_off.use_v2);
  ASSERT_EQ(all_off.m_chunk, 5u);
}

ARCJET_TEST(t48_mtp_eu_v4_parity_bm1_to_bm5) {
  constexpr uint32_t kNumExperts = 4;
  constexpr uint32_t kHidden = 128;
  constexpr uint32_t kInter = 64;
  constexpr uint32_t kTopK = 2;

  std::mt19937 rng(4801);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

  std::vector<float> wg_fp32(kNumExperts * kInter * kHidden);
  std::vector<float> wu_fp32(kNumExperts * kInter * kHidden);
  std::vector<float> wd_fp32(kNumExperts * kHidden * kInter);
  for (auto& v : wg_fp32) v = dist(rng);
  for (auto& v : wu_fp32) v = dist(rng);
  for (auto& v : wd_fp32) v = dist(rng);

  const uint64_t g_stride =
      arcjet::pack::xe_packed_matrix_bytes(arcjet::ArcjetDType::W4_XE, kInter, kHidden, 32u);
  const uint64_t d_stride =
      arcjet::pack::xe_packed_matrix_bytes(arcjet::ArcjetDType::W4_XE, kHidden, kInter, 32u);
  std::vector<uint8_t> wg_pack(kNumExperts * g_stride);
  std::vector<uint8_t> wu_pack(kNumExperts * g_stride);
  std::vector<uint8_t> wd_pack(kNumExperts * d_stride);
  std::vector<float> wg_deq(kNumExperts * kInter * kHidden);
  std::vector<float> wu_deq(kNumExperts * kInter * kHidden);
  std::vector<float> wd_deq(kNumExperts * kHidden * kInter);

  for (uint32_t e = 0; e < kNumExperts; ++e) {
    std::vector<uint8_t> tmp_p;
    std::vector<float> tmp_d;
    ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W4_XE, 32u, kInter, kHidden,
                                                 wg_fp32.data() + e * kInter * kHidden, tmp_p)
                    .ok());
    std::memcpy(wg_pack.data() + e * g_stride, tmp_p.data(), g_stride);
    ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 32u, kInter, kHidden,
                                                tmp_p.data(), tmp_d)
                    .ok());
    std::memcpy(wg_deq.data() + e * kInter * kHidden, tmp_d.data(), kInter * kHidden * sizeof(float));

    ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W4_XE, 32u, kInter, kHidden,
                                                 wu_fp32.data() + e * kInter * kHidden, tmp_p)
                    .ok());
    std::memcpy(wu_pack.data() + e * g_stride, tmp_p.data(), g_stride);
    ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 32u, kInter, kHidden,
                                                tmp_p.data(), tmp_d)
                    .ok());
    std::memcpy(wu_deq.data() + e * kInter * kHidden, tmp_d.data(), kInter * kHidden * sizeof(float));

    ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W4_XE, 32u, kHidden, kInter,
                                                 wd_fp32.data() + e * kHidden * kInter, tmp_p)
                    .ok());
    std::memcpy(wd_pack.data() + e * d_stride, tmp_p.data(), d_stride);
    ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 32u, kHidden, kInter,
                                                tmp_p.data(), tmp_d)
                    .ok());
    std::memcpy(wd_deq.data() + e * kHidden * kInter, tmp_d.data(), kHidden * kInter * sizeof(float));
  }

  // Test BM = 1..5 tokens sharing expert 0. Ticket 02: V4's internal 4-row chunk loop covers
  // M=5 as a 4+1 pair without a BM=5 kernel specialization.
  uint64_t weight_reads_bm1 = 0;
  for (uint32_t bm = 1; bm <= 5; ++bm) {
    std::vector<float> X(bm * kHidden);
    for (auto& v : X) v = dist(rng);

    std::vector<uint32_t> uniq_e = {0u};
    std::vector<uint32_t> uniq_off = {0u};
    std::vector<uint32_t> uniq_cnt = {bm};
    std::vector<uint32_t> sorted_tok(bm);
    std::iota(sorted_tok.begin(), sorted_tok.end(), 0u);
    uint32_t num_uniq = 1u;

    std::vector<float> mid(bm * kInter, 0.0f);
    std::vector<float> exp_out(bm * kHidden, 0.0f);

    t48_mtp_emu::g_mid_out_reads.store(0);
    t48_mtp_emu::g_mid_out_writes.store(0);
    t48_mtp_emu::g_weight_stream_reads.store(0);

    // Launch mtp_eu_gate_up_swiglu_w4_xe_v4 with k_par = 2, local_x = 64 (8 SGs -> 4 nb/WG)
    const uint32_t gu_nb_cnt = (kInter + 7u) >> 3;
    const uint32_t gu_gx = (gu_nb_cnt + 3u) / 4u;
    for (uint32_t gx = 0; gx < gu_gx; ++gx) {
      cl_cpu::Barrier bar(64);
      cl_cpu::g_barrier = &bar;
      std::vector<std::thread> ths;
      ths.reserve(64);
      for (uint32_t l = 0; l < 64; ++l) {
        ths.emplace_back([&, gx, l]() {
          cl_cpu::tl_wg = gx;
          cl_cpu::tl_lane = l;
          t48_mtp_emu::tl_wg_y = 0u;
          t48_mtp_emu::tl_local_size = 64u;
          t48_mtp_emu::mtp_eu_gate_up_swiglu_w4_xe_v4(
              wg_pack.data(), wu_pack.data(), 0u, 0u, g_stride, g_stride, uniq_e.data(),
              uniq_off.data(), uniq_cnt.data(), sorted_tok.data(), &num_uniq, X.data(),
              t48_mtp_emu::TrackedMidOutPtr(mid.data()), kInter, kHidden, 2u);
        });
      }
      for (auto& t : ths) t.join();
    }

    ASSERT_EQ(t48_mtp_emu::g_mid_out_reads.load(), 0ULL);
    ASSERT_EQ(t48_mtp_emu::g_mid_out_writes.load(), static_cast<uint64_t>(bm * kInter));

    // Launch mtp_eu_down_w4_xe_v4 with k_par = 2, local_x = 64
    const uint32_t dn_nb_cnt = (kHidden + 7u) >> 3;
    const uint32_t dn_gx = (dn_nb_cnt + 3u) / 4u;
    for (uint32_t gx = 0; gx < dn_gx; ++gx) {
      cl_cpu::Barrier bar(64);
      cl_cpu::g_barrier = &bar;
      std::vector<std::thread> ths;
      ths.reserve(64);
      for (uint32_t l = 0; l < 64; ++l) {
        ths.emplace_back([&, gx, l]() {
          cl_cpu::tl_wg = gx;
          cl_cpu::tl_lane = l;
          t48_mtp_emu::tl_wg_y = 0u;
          t48_mtp_emu::tl_local_size = 64u;
          t48_mtp_emu::mtp_eu_down_w4_xe_v4(wd_pack.data(), 0u, 0u, d_stride, uniq_e.data(),
                                            uniq_off.data(), uniq_cnt.data(), &num_uniq, mid.data(),
                                            exp_out.data(), kHidden, kInter, 2u);
        });
      }
      for (auto& t : ths) t.join();
    }
    const uint64_t wreads = t48_mtp_emu::g_weight_stream_reads.load();
    if (bm == 1u) {
      weight_reads_bm1 = wreads;
    } else if (bm <= 4u) {
      ASSERT_EQ(wreads, weight_reads_bm1);
    } else {
      ASSERT_EQ(wreads, 2u * weight_reads_bm1);
    }

    // Reference check
    float max_err = 0.0f;
    for (uint32_t t = 0; t < bm; ++t) {
      std::vector<float> ref_mid(kInter, 0.0f);
      for (uint32_t r = 0; r < kInter; ++r) {
        float g = 0.0f, u = 0.0f;
        for (uint32_t k = 0; k < kHidden; ++k) {
          g += wg_deq[r * kHidden + k] * X[t * kHidden + k];
          u += wu_deq[r * kHidden + k] * X[t * kHidden + k];
        }
        ref_mid[r] = (g / (1.0f + std::exp(-g))) * u;
      }
      for (uint32_t r = 0; r < kHidden; ++r) {
        float acc = 0.0f;
        for (uint32_t k = 0; k < kInter; ++k) {
          acc += wd_deq[r * kInter + k] * ref_mid[k];
        }
        max_err = std::max(max_err, std::fabs(exp_out[t * kHidden + r] - acc));
      }
    }
    ASSERT_TRUE(max_err <= 1e-4f);

  }
  (void)kTopK;
}

// Ticket 02 (v17) Cold Review 1 -- Spec: `t48_mtp_eu_v4_parity_bm1_to_bm5` above routes EVERY
// row to expert 0, so it never exercises the expert-union plan production MoE actually builds.
// This test drives the real plans through the SAME V4 kernels:
//   * fully DISJOINT experts (row i -> expert i, num_unique == M),
//   * PARTIALLY SHARED experts (num_unique < M), and
//   * one M=5 launch that straddles V4's internal 4+1 chunk boundary while mixing per-expert pair
//     counts total_cnt = 1..5 (expert 0 has 5 pairs -> two chunks; experts 1..4 have 1..4 pairs).
// It also pins the expert-union weight-read contract: weights are streamed once per 4-pair chunk
// per unique expert, independent of how many tokens share that expert -- which is exactly what a
// software-prefetch rewrite of the K-group loop must NOT change.
ARCJET_TEST(t48_mtp_eu_v4_parity_disjoint_and_mixed_experts) {
  constexpr uint32_t kNumExperts = 5;
  constexpr uint32_t kHidden = 128;
  constexpr uint32_t kInter = 64;
  constexpr uint32_t kKPar = 2;
  constexpr uint32_t kLocalX = 64;

  std::mt19937 rng(4811);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

  const size_t gu_elems = static_cast<size_t>(kInter) * kHidden;
  const size_t dn_elems = static_cast<size_t>(kHidden) * kInter;
  std::vector<float> wg_fp32(kNumExperts * gu_elems);
  std::vector<float> wu_fp32(kNumExperts * gu_elems);
  std::vector<float> wd_fp32(kNumExperts * dn_elems);
  for (auto& v : wg_fp32) v = dist(rng);
  for (auto& v : wu_fp32) v = dist(rng);
  for (auto& v : wd_fp32) v = dist(rng);

  const uint64_t g_stride =
      arcjet::pack::xe_packed_matrix_bytes(arcjet::ArcjetDType::W4_XE, kInter, kHidden, 32u);
  const uint64_t d_stride =
      arcjet::pack::xe_packed_matrix_bytes(arcjet::ArcjetDType::W4_XE, kHidden, kInter, 32u);
  std::vector<uint8_t> wg_pack(kNumExperts * g_stride);
  std::vector<uint8_t> wu_pack(kNumExperts * g_stride);
  std::vector<uint8_t> wd_pack(kNumExperts * d_stride);
  std::vector<float> wg_deq(kNumExperts * gu_elems);
  std::vector<float> wu_deq(kNumExperts * gu_elems);
  std::vector<float> wd_deq(kNumExperts * dn_elems);

  for (uint32_t e = 0; e < kNumExperts; ++e) {
    std::vector<uint8_t> tmp_p;
    std::vector<float> tmp_d;
    ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W4_XE, 32u, kInter, kHidden,
                                                 wg_fp32.data() + e * gu_elems, tmp_p)
                    .ok());
    std::memcpy(wg_pack.data() + e * g_stride, tmp_p.data(), g_stride);
    ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 32u, kInter, kHidden,
                                                tmp_p.data(), tmp_d)
                    .ok());
    std::memcpy(wg_deq.data() + e * gu_elems, tmp_d.data(), gu_elems * sizeof(float));

    ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W4_XE, 32u, kInter, kHidden,
                                                 wu_fp32.data() + e * gu_elems, tmp_p)
                    .ok());
    std::memcpy(wu_pack.data() + e * g_stride, tmp_p.data(), g_stride);
    ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 32u, kInter, kHidden,
                                                tmp_p.data(), tmp_d)
                    .ok());
    std::memcpy(wu_deq.data() + e * gu_elems, tmp_d.data(), gu_elems * sizeof(float));

    ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W4_XE, 32u, kHidden, kInter,
                                                 wd_fp32.data() + e * dn_elems, tmp_p)
                    .ok());
    std::memcpy(wd_pack.data() + e * d_stride, tmp_p.data(), d_stride);
    ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 32u, kHidden, kInter,
                                                tmp_p.data(), tmp_d)
                    .ok());
    std::memcpy(wd_deq.data() + e * dn_elems, tmp_d.data(), dn_elems * sizeof(float));
  }

  struct Pair {
    uint32_t token;
    uint32_t expert;
  };
  struct Plan {
    std::string name;
    uint32_t M;
    std::vector<Pair> pairs;
  };

  std::vector<Plan> plans;
  // (a) fully disjoint experts: row i -> expert i.
  for (uint32_t M = 1; M <= 5; ++M) {
    Plan p;
    p.name = "disjoint_m" + std::to_string(M);
    p.M = M;
    for (uint32_t i = 0; i < M; ++i) p.pairs.push_back(Pair{i, i});
    plans.push_back(p);
  }
  // (b) partially shared experts: num_unique < M.
  {
    const uint32_t shared[5] = {0u, 0u, 1u, 1u, 2u};
    for (uint32_t M = 2; M <= 5; ++M) {
      Plan p;
      p.name = "partial_m" + std::to_string(M);
      p.M = M;
      for (uint32_t i = 0; i < M; ++i) p.pairs.push_back(Pair{i, shared[i]});
      plans.push_back(p);
    }
  }
  // (c) M=5 straddling the 4+1 chunk boundary with mixed total_cnt = 1..5 in ONE launch.
  {
    Plan p;
    p.name = "m5_mixed_cnt_1_to_5";
    p.M = 5;
    for (uint32_t t = 0; t < 5; ++t) p.pairs.push_back(Pair{t, 0u});  // cnt=5 -> 4+1 chunks
    p.pairs.push_back(Pair{0u, 1u});                                  // cnt=1
    p.pairs.push_back(Pair{1u, 2u});
    p.pairs.push_back(Pair{2u, 2u});                                  // cnt=2
    p.pairs.push_back(Pair{3u, 3u});
    p.pairs.push_back(Pair{4u, 3u});
    p.pairs.push_back(Pair{0u, 3u});                                  // cnt=3
    p.pairs.push_back(Pair{4u, 4u});
    p.pairs.push_back(Pair{1u, 4u});
    p.pairs.push_back(Pair{2u, 4u});
    p.pairs.push_back(Pair{3u, 4u});                                  // cnt=4
    plans.push_back(p);
  }

  bool cnt_seen[6] = {false, false, false, false, false, false};
  uint64_t reads_per_chunk = 0;

  for (size_t pi = 0; pi < plans.size(); ++pi) {
    const Plan& plan = plans[pi];
    const uint32_t P = static_cast<uint32_t>(plan.pairs.size());

    // Build the expert-union plan exactly like the production builder: pairs grouped by expert.
    std::vector<Pair> sorted = plan.pairs;
    std::stable_sort(sorted.begin(), sorted.end(),
                     [](const Pair& a, const Pair& b) { return a.expert < b.expert; });
    std::vector<uint32_t> uniq_e, uniq_off, uniq_cnt, sorted_tok;
    for (const Pair& pr : sorted) {
      if (uniq_e.empty() || uniq_e.back() != pr.expert) {
        uniq_e.push_back(pr.expert);
        uniq_off.push_back(static_cast<uint32_t>(sorted_tok.size()));
        uniq_cnt.push_back(0u);
      }
      uniq_cnt.back() += 1u;
      sorted_tok.push_back(pr.token);
    }
    const uint32_t num_uniq = static_cast<uint32_t>(uniq_e.size());
    ASSERT_TRUE(num_uniq >= 1u && num_uniq <= kNumExperts);

    uint32_t expected_chunks = 0;
    for (uint32_t c : uniq_cnt) {
      ASSERT_TRUE(c >= 1u && c <= 5u);
      cnt_seen[c] = true;
      expected_chunks += (c + 3u) / 4u;
    }
    if (plan.name.rfind("disjoint", 0) == 0) {
      ASSERT_EQ(num_uniq, plan.M);
    } else if (plan.name.rfind("partial", 0) == 0) {
      ASSERT_TRUE(num_uniq < plan.M);
    } else {
      // The mixed M=5 plan must carry total_cnt = 1,2,3,4,5 simultaneously.
      ASSERT_EQ(num_uniq, 5u);
      ASSERT_EQ(uniq_cnt[0], 5u);
    }

    std::vector<float> X(static_cast<size_t>(plan.M) * kHidden);
    for (auto& v : X) v = dist(rng);

    std::vector<float> mid(static_cast<size_t>(P) * kInter, 0.0f);
    std::vector<float> exp_out(static_cast<size_t>(P) * kHidden, 0.0f);

    t48_mtp_emu::g_mid_out_reads.store(0);
    t48_mtp_emu::g_mid_out_writes.store(0);
    t48_mtp_emu::g_weight_stream_reads.store(0);

    const uint32_t gu_nb_cnt = (kInter + 7u) >> 3;
    const uint32_t nb_per_wg = (kLocalX >> 3) / kKPar;
    const uint32_t gu_gx = (gu_nb_cnt + nb_per_wg - 1u) / nb_per_wg;
    for (uint32_t u = 0; u < num_uniq; ++u) {
      for (uint32_t gx = 0; gx < gu_gx; ++gx) {
        cl_cpu::Barrier bar(kLocalX);
        cl_cpu::g_barrier = &bar;
        std::vector<std::thread> ths;
        ths.reserve(kLocalX);
        for (uint32_t l = 0; l < kLocalX; ++l) {
          ths.emplace_back([&, u, gx, l]() {
            cl_cpu::tl_wg = gx;
            cl_cpu::tl_lane = l;
            t48_mtp_emu::tl_wg_y = u;
            t48_mtp_emu::tl_local_size = kLocalX;
            t48_mtp_emu::mtp_eu_gate_up_swiglu_w4_xe_v4(
                wg_pack.data(), wu_pack.data(), 0u, 0u, g_stride, g_stride, uniq_e.data(),
                uniq_off.data(), uniq_cnt.data(), sorted_tok.data(), &num_uniq, X.data(),
                t48_mtp_emu::TrackedMidOutPtr(mid.data()), kInter, kHidden, kKPar);
          });
        }
        for (auto& t : ths) t.join();
      }
    }

    ASSERT_EQ(t48_mtp_emu::g_mid_out_reads.load(), 0ULL);
    ASSERT_EQ(t48_mtp_emu::g_mid_out_writes.load(), static_cast<uint64_t>(P) * kInter);

    const uint32_t dn_nb_cnt = (kHidden + 7u) >> 3;
    const uint32_t dn_gx = (dn_nb_cnt + nb_per_wg - 1u) / nb_per_wg;
    for (uint32_t u = 0; u < num_uniq; ++u) {
      for (uint32_t gx = 0; gx < dn_gx; ++gx) {
        cl_cpu::Barrier bar(kLocalX);
        cl_cpu::g_barrier = &bar;
        std::vector<std::thread> ths;
        ths.reserve(kLocalX);
        for (uint32_t l = 0; l < kLocalX; ++l) {
          ths.emplace_back([&, u, gx, l]() {
            cl_cpu::tl_wg = gx;
            cl_cpu::tl_lane = l;
            t48_mtp_emu::tl_wg_y = u;
            t48_mtp_emu::tl_local_size = kLocalX;
            t48_mtp_emu::mtp_eu_down_w4_xe_v4(wd_pack.data(), 0u, 0u, d_stride, uniq_e.data(),
                                              uniq_off.data(), uniq_cnt.data(), &num_uniq,
                                              mid.data(), exp_out.data(), kHidden, kInter, kKPar);
          });
        }
        for (auto& t : ths) t.join();
      }
    }

    // Expert-union weight-read contract: one stream per 4-pair chunk per unique expert.
    const uint64_t wreads = t48_mtp_emu::g_weight_stream_reads.load();
    if (pi == 0) {
      reads_per_chunk = wreads;
      ASSERT_TRUE(reads_per_chunk > 0ULL);
    }
    ASSERT_EQ(wreads, reads_per_chunk * expected_chunks);

    // CPU FP32 reference over the dequantized weights.
    float max_err = 0.0f;
    for (uint32_t p = 0; p < P; ++p) {
      const uint32_t t = sorted_tok[p];
      uint32_t owner = uniq_e[0];
      for (uint32_t u = 0; u < num_uniq; ++u) {
        if (p >= uniq_off[u] && p < uniq_off[u] + uniq_cnt[u]) owner = uniq_e[u];
      }
      std::vector<float> ref_mid(kInter, 0.0f);
      for (uint32_t r = 0; r < kInter; ++r) {
        float g = 0.0f, u = 0.0f;
        for (uint32_t k = 0; k < kHidden; ++k) {
          g += wg_deq[owner * gu_elems + r * kHidden + k] * X[t * kHidden + k];
          u += wu_deq[owner * gu_elems + r * kHidden + k] * X[t * kHidden + k];
        }
        ref_mid[r] = (g / (1.0f + std::exp(-g))) * u;
        ASSERT_TRUE(std::isfinite(mid[static_cast<size_t>(p) * kInter + r]));
        max_err = std::max(max_err,
                           std::fabs(mid[static_cast<size_t>(p) * kInter + r] - ref_mid[r]));
      }
      for (uint32_t r = 0; r < kHidden; ++r) {
        float acc = 0.0f;
        for (uint32_t k = 0; k < kInter; ++k) {
          acc += wd_deq[owner * dn_elems + r * kInter + k] * ref_mid[k];
        }
        const float got = exp_out[static_cast<size_t>(p) * kHidden + r];
        ASSERT_TRUE(std::isfinite(got));
        max_err = std::max(max_err, std::fabs(got - acc));
      }
    }
    if (max_err > 1e-4f) {
      std::ostringstream oss;
      oss << "plan=" << plan.name << " M=" << plan.M << " pairs=" << P
          << " num_unique=" << num_uniq << " max_err=" << max_err;
      ::arcjet_test::fail(__FILE__, __LINE__, oss.str());
    }
  }

  // Every per-expert pair count 1..5 must have been exercised.
  for (uint32_t c = 1; c <= 5; ++c) {
    ASSERT_TRUE(cnt_seen[c]);
  }
}

ARCJET_TEST(t48_w4_v2_and_dp4a_parity) {
  constexpr uint32_t N = 64;
  constexpr uint32_t K = 256;
  std::mt19937 rng(4802);
  std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

  std::vector<float> W_f32(N * K);
  std::vector<float> x(K);
  for (auto& v : W_f32) v = dist(rng);
  for (auto& v : x) v = dist(rng);

  std::vector<uint8_t> W_pack;
  std::vector<float> W_deq;
  ASSERT_TRUE(
      arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W4_XE, 32u, N, K, W_f32.data(), W_pack)
          .ok());
  ASSERT_TRUE(
      arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 32u, N, K, W_pack.data(), W_deq)
          .ok());

  std::vector<float> y_ref(N, 0.0f);
  for (uint32_t r = 0; r < N; ++r) {
    float s = 0.0f;
    for (uint32_t k = 0; k < K; ++k) s += W_deq[r * K + k] * x[k];
    y_ref[r] = s;
  }

  // 1. precompute_x_sum_g32_kernel
  const uint32_t kb32 = K / 32u;
  std::vector<float> x_sum(kb32, 0.0f);
  for (uint32_t g = 0; g < kb32; ++g) {
    t48_gemv_emu::tl_global_id_0 = g;
    t48_gemv_emu::precompute_x_sum_g32_kernel(x.data(), x_sum.data(), K);
  }
  for (uint32_t kb = 0; kb < kb32; ++kb) {
    float s = 0.0f;
    for (uint32_t i = 0; i < 32u; ++i) s += x[kb * 32u + i];
    ASSERT_TRUE(std::fabs(x_sum[kb] - s) < 1e-5f);
  }

  // 2. gemv_sg8_w4_xe_v2 (block_read8 + FP16 dot + precomputed x_sum)
  std::vector<float> y_v2(N, 0.0f);
  const uint32_t nb_cnt = N / 8u;
  for (uint32_t nb = 0; nb < nb_cnt; ++nb) {
    for (uint32_t lane = 0; lane < 8u; ++lane) {
      cl_cpu::tl_wg = nb;
      cl_cpu::tl_lane = lane;
      t48_gemv_emu::tl_wg_y = 0u;
      t48_gemv_emu::tl_local_size = 8u;
      t48_gemv_emu::tl_global_id_0 = nb * 8u + lane;
      t48_gemv_emu::gemv_sg8_w4_xe_v2(W_pack.data(), x.data(), x_sum.data(), y_v2.data(), N, K,
                                      0u, 0u, 1.0f, 0.0f);
    }
  }
  double dot_v2 = 0.0, n_ref = 0.0, n_v2 = 0.0;
  for (uint32_t r = 0; r < N; ++r) {
    dot_v2 += static_cast<double>(y_ref[r]) * y_v2[r];
    n_ref += static_cast<double>(y_ref[r]) * y_ref[r];
    n_v2 += static_cast<double>(y_v2[r]) * y_v2[r];
  }
  const double cos_v2 = dot_v2 / (std::sqrt(n_ref) * std::sqrt(n_v2));
  ASSERT_TRUE(cos_v2 >= 0.9999);

  // 3. Opt-in dp4a Q8_1-activation W4 GEMV (SG=16 cooperative quantizer, 16 lanes per kb!)
  std::vector<uint32_t> x_q8_words(kb32 * 8u, 0u);
  std::vector<float> x_q8_scale(kb32, 0.0f);
  for (uint32_t kb = 0; kb < kb32; ++kb) {
    cl_cpu::Barrier bar(16);
    cl_cpu::g_barrier = &bar;
    std::vector<std::thread> ths;
    ths.reserve(16);
    for (uint32_t l = 0; l < 16u; ++l) {
      ths.emplace_back([&, kb, l]() {
        cl_cpu::tl_wg = kb;
        cl_cpu::tl_lane = l;
        t48_gemv_emu::tl_sg_size = 16u;
        t48_gemv_emu::tl_local_size = 16u;
        t48_gemv_emu::tl_global_id_0 = kb * 16u + l;
        t48_gemv_emu::quantize_x_q8_1_g32_kernel(x.data(), x_q8_words.data(), x_q8_scale.data(), K);
      });
    }
    for (auto& th : ths) th.join();
  }
  t48_gemv_emu::tl_sg_size = 8u;
  std::vector<float> y_dp4a(N, 0.0f);
  for (uint32_t nb = 0; nb < nb_cnt; ++nb) {
    for (uint32_t lane = 0; lane < 8u; ++lane) {
      cl_cpu::tl_wg = nb;
      cl_cpu::tl_lane = lane;
      t48_gemv_emu::tl_wg_y = 0u;
      t48_gemv_emu::tl_local_size = 8u;
      t48_gemv_emu::tl_global_id_0 = nb * 8u + lane;
      t48_gemv_emu::gemv_sg8_w4_xe_dp4a(W_pack.data(), x_q8_words.data(), x_q8_scale.data(),
                                        y_dp4a.data(), N, K, 0u, 1.0f, 0.0f);
    }
  }
  double dot_dp = 0.0, n_dp = 0.0;
  for (uint32_t r = 0; r < N; ++r) {
    dot_dp += static_cast<double>(y_ref[r]) * y_dp4a[r];
    n_dp += static_cast<double>(y_dp4a[r]) * y_dp4a[r];
  }
  const double cos_dp = dot_dp / (std::sqrt(n_ref) * std::sqrt(n_dp));
  ASSERT_TRUE(cos_dp >= 0.998);

  // 4. Regression check: large activation |x| = 2500.0f (>= 1092) must NOT overflow half4 dot!
  std::vector<float> x_big(K, 2500.0f);
  std::vector<float> y_big(N, 0.0f);
  for (uint32_t nb = 0; nb < nb_cnt; ++nb) {
    for (uint32_t lane = 0; lane < 8u; ++lane) {
      cl_cpu::tl_wg = nb;
      cl_cpu::tl_lane = lane;
      t48_gemv_emu::tl_wg_y = 0u;
      t48_gemv_emu::tl_local_size = 8u;
      t48_gemv_emu::tl_global_id_0 = nb * 8u + lane;
      t48_gemv_emu::gemv_sg8_w4_xe_v2(W_pack.data(), x_big.data(), nullptr, y_big.data(), N, K,
                                      0u, 0u, 1.0f, 0.0f);
    }
  }
  for (uint32_t r = 0; r < N; ++r) {
    ASSERT_TRUE(std::isfinite(y_big[r]));
  }
}

ARCJET_TEST(t48_deltanet_tape_one_pass_and_parity) {
  constexpr uint32_t kNumKHeads = 2;
  constexpr uint32_t kHeadKDim = 128;
  constexpr uint32_t kNumVHeads = 2;
  constexpr uint32_t kHeadVDim = 128;
  constexpr uint32_t kHeadVDim4 = kHeadVDim / 4u;
  constexpr uint32_t kTilesPerHead = kHeadVDim4 >> 4;  // 2

  std::mt19937 rng(4803);
  std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

  for (uint32_t T : {1u, 2u, 4u, 5u}) {
    std::vector<float> q(T * kNumKHeads * kHeadKDim);
    std::vector<float> k(T * kNumKHeads * kHeadKDim);
    std::vector<float> v(T * kNumVHeads * kHeadVDim);
    std::vector<float> g_d(T * kNumVHeads);
    std::vector<float> beta(T * kNumVHeads);
    std::vector<float> S_init(kNumVHeads * kHeadKDim * kHeadVDim);

    for (auto& x : q) x = dist(rng);
    for (auto& x : k) x = dist(rng);
    for (auto& x : v) x = dist(rng);
    for (auto& x : g_d) x = -std::fabs(dist(rng)) - 0.05f;
    for (auto& x : beta) x = 0.1f + std::fabs(dist(rng));
    for (auto& x : S_init) x = dist(rng);

    // CPU reference
    std::vector<float> S_ref = S_init;
    std::vector<float> out_ref(T * kNumVHeads * kHeadVDim, 0.0f);
    std::vector<float> delta_ref(T * kNumVHeads * kHeadVDim, 0.0f);
    std::vector<float> decay_ref(T * kNumVHeads, 0.0f);
    const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadVDim));
    for (uint32_t t = 0; t < T; ++t) {
      for (uint32_t hv = 0; hv < kNumVHeads; ++hv) {
        const uint32_t hk = hv % kNumKHeads;
        const float decay = std::exp(g_d[t * kNumVHeads + hv]);
        const float b = beta[t * kNumVHeads + hv];
        decay_ref[t * kNumVHeads + hv] = decay;
        float* S_h = S_ref.data() + hv * kHeadKDim * kHeadVDim;
        const float* qh = q.data() + t * kNumKHeads * kHeadKDim + hk * kHeadKDim;
        const float* kh = k.data() + t * kNumKHeads * kHeadKDim + hk * kHeadKDim;
        for (uint32_t dv = 0; dv < kHeadVDim; ++dv) {
          float sk = 0.0f;
          for (uint32_t dk = 0; dk < kHeadKDim; ++dk) {
            sk = std::fma(S_h[dk * kHeadVDim + dv], kh[dk], sk);
          }
          const float vv = v[t * kNumVHeads * kHeadVDim + hv * kHeadVDim + dv];
          const float dl = (vv - sk * decay) * b;
          delta_ref[t * kNumVHeads * kHeadVDim + hv * kHeadVDim + dv] = dl;
          float sq = 0.0f;
          for (uint32_t dk = 0; dk < kHeadKDim; ++dk) {
            const float sn = std::fma(kh[dk], dl, S_h[dk * kHeadVDim + dv] * decay);
            S_h[dk * kHeadVDim + dv] = sn;
            sq = std::fma(sn, qh[dk], sq);
          }
          out_ref[t * kNumVHeads * kHeadVDim + hv * kHeadVDim + dv] = sq * scale;
        }
      }
    }

    // Run emulated deltanet_recurrent_pingpong_f4_kernel (swap = 0: read A, write B)
    std::vector<float> S_a = S_init;
    std::vector<float> S_b(S_init.size(), -999.0f);
    std::vector<float> out(out_ref.size(), 0.0f);
    std::vector<float> tape_delta(delta_ref.size(), 0.0f);
    std::vector<float> tape_decay(decay_ref.size(), 0.0f);

    t48_dn_tape_emu::g_state_float_reads.store(0);
    t48_dn_tape_emu::g_state_float_writes.store(0);

    const uint32_t total_wgs = kNumVHeads * kTilesPerHead;
    for (uint32_t wg = 0; wg < total_wgs; ++wg) {
      cl_cpu::Barrier bar(16);
      cl_cpu::g_barrier = &bar;
      std::vector<std::thread> ths;
      ths.reserve(16);
      for (uint32_t lane = 0; lane < 16; ++lane) {
        ths.emplace_back([&, wg, lane]() {
          cl_cpu::tl_wg = wg;
          cl_cpu::tl_lane = lane;
          t48_dn_tape_emu::tl_wg_y = 0u;
          t48_dn_tape_emu::deltanet_recurrent_pingpong_f4_kernel(
              q.data(), k.data(), reinterpret_cast<const float4*>(v.data()), g_d.data(),
              beta.data(), t48_dn_tape_emu::TrackedFloat4Ptr(reinterpret_cast<float4*>(S_a.data())),
              t48_dn_tape_emu::TrackedFloat4Ptr(reinterpret_cast<float4*>(S_b.data())), 0u,
              reinterpret_cast<float4*>(out.data()), T, kNumKHeads, kHeadKDim, kNumVHeads,
              kHeadVDim4, reinterpret_cast<float4*>(tape_delta.data()), tape_decay.data());
        });
      }
      for (auto& th : ths) th.join();
    }

    // v15 T02: the tape kernel uses the v1.1 multi-pass float4 loop for all T (2 reads + 1 write
    // of S per token); still 0-ULP parity on S_dst/out/tape and S_pre is never written.
    const uint64_t expected_elems = static_cast<uint64_t>(kNumVHeads) * kHeadKDim * kHeadVDim;
    ASSERT_EQ(t48_dn_tape_emu::g_state_float_reads.load(), expected_elems * 2u * T);
    ASSERT_EQ(t48_dn_tape_emu::g_state_float_writes.load(), expected_elems * T);

    // Pre-verify buffer S_a must be untouched!
    for (size_t i = 0; i < S_init.size(); ++i) {
      ASSERT_EQ(S_a[i], S_init[i]);
    }
    // Exact parity on S_dst, out, tape_delta, tape_decay
    float max_err = 0.0f;
    for (size_t i = 0; i < S_ref.size(); ++i) {
      max_err = std::max(max_err, std::fabs(S_b[i] - S_ref[i]));
    }
    for (size_t i = 0; i < out_ref.size(); ++i) {
      max_err = std::max(max_err, std::fabs(out[i] - out_ref[i]));
    }
    for (size_t i = 0; i < delta_ref.size(); ++i) {
      max_err = std::max(max_err, std::fabs(tape_delta[i] - delta_ref[i]));
    }
    for (size_t i = 0; i < decay_ref.size(); ++i) {
      max_err = std::max(max_err, std::fabs(tape_decay[i] - decay_ref[i]));
    }
    ASSERT_TRUE(max_err <= 1e-5f);
  }
}

ARCJET_TEST(t48_token_select_min_p_and_dual_pivot_tv_zero) {
  // 1. Test min_p filtering on small vocab: top0=0.0 (w=1.0), tok1=-1.0 (w=0.368), tok2=-4.0 (w=0.018)
  const float small_logits[3] = {0.0f, -1.0f, -4.0f};
  for (uint32_t pos = 0; pos < 100u; ++pos) {
    const uint32_t tok = arcjet::xe::gemv::token_select_sample_cpu_ref(
        small_logits, 3u, 1.0f, 0u, 1.0f, 12345ULL, pos, 0u, nullptr, nullptr, /*min_p=*/0.1f);
    // tok2 has w=0.0183 < 0.1 * 1.0 -> MUST NEVER be sampled!
    ASSERT_TRUE(tok == 0u || tok == 1u);
  }

  // 2. Test wide-vocab Dual-Pivot top_p + min_p (V=2048, top-256 does NOT cover top_p=0.90!)
  constexpr uint32_t V = 2048;
  std::vector<float> logits(V);
  // First 512 tokens have descending logits near 0.0 (so 512 tokens form ~90% of mass);
  // remaining 1536 tokens form tail.
  for (uint32_t i = 0; i < 512u; ++i) {
    logits[i] = -0.001f * static_cast<float>(i);
  }
  for (uint32_t i = 512u; i < V; ++i) {
    logits[i] = -2.2f - 0.001f * static_cast<float>(i - 512u);
  }

  const float top_p = 0.85f;
  const float min_p = 0.05f;
  // Exact sorted reference distribution
  const float max_l = logits[0];
  std::vector<std::pair<float, uint32_t>> sorted;
  sorted.reserve(V);
  double z_minp = 0.0;
  for (uint32_t i = 0; i < V; ++i) {
    const float w = std::exp(logits[i] - max_l);
    if (w >= min_p) {
      sorted.push_back({w, i});
      z_minp += static_cast<double>(w);
    }
  }
  std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) {
    if (a.first != b.first) return a.first > b.first;
    return a.second < b.second;
  });
  double cum = 0.0;
  std::vector<double> ref_prob(V, 0.0);
  double nuc_sum = 0.0;
  uint32_t nuc_size = 0u;
  for (const auto& [w, id] : sorted) {
    cum += static_cast<double>(w);
    nuc_sum += static_cast<double>(w);
    ++nuc_size;
    if (cum >= static_cast<double>(top_p) * z_minp) break;
  }
  ASSERT_TRUE(nuc_size > 256u);  // Confirms wide-vocab dual-pivot path is exercised!
  for (uint32_t i = 0; i < nuc_size; ++i) {
    ref_prob[sorted[i].second] = static_cast<double>(sorted[i].first) / nuc_sum;
  }

  constexpr uint32_t kSamples = 16000u;
  std::vector<uint32_t> hist(V, 0u);
  for (uint32_t s = 0; s < kSamples; ++s) {
    const uint32_t tok = arcjet::xe::gemv::token_select_sample_cpu_ref(
        logits.data(), V, 1.0f, /*top_k=*/0u, top_p, 0xCAFEBABEULL, s, 0u, nullptr, nullptr, min_p,
        /*use_dual_pivot=*/true);
    ASSERT_TRUE(tok < V);
    ASSERT_TRUE(ref_prob[tok] > 0.0);  // ZERO illegal draws outside exact (top_p, min_p) nucleus!
    hist[tok]++;
  }

  // Verify empirical distribution matches exact reference (unbiased TV == 0.0)
  double l1 = 0.0;
  for (uint32_t i = 0; i < V; ++i) {
    const double emp = static_cast<double>(hist[i]) / static_cast<double>(kSamples);
    l1 += std::fabs(emp - ref_prob[i]);
  }
  const double tv = 0.5 * l1;
  ASSERT_TRUE(tv < 0.09);  // For 400+ categories & 16k samples, E[TV] ~ 0.063

  // 3. Tied-uniform distribution TV == 0.0 regression test (V = 1000 all identical, top_p = 0.5)!
  // Exact nucleus = tokens 0..499 uniformly (p = 0.002 each). Token 0 MUST NOT receive ~50% mass!
  constexpr uint32_t kTieV = 1000u;
  constexpr uint32_t kTieSamples = 10000u;
  std::vector<float> tie_logits(kTieV, 0.0f);
  std::vector<uint32_t> tie_hist(kTieV, 0u);
  for (uint32_t s = 0; s < kTieSamples; ++s) {
    const uint32_t tok = arcjet::xe::gemv::token_select_sample_cpu_ref(
        tie_logits.data(), kTieV, 1.0f, 0u, 0.5f, 0x13579BDFULL, s, 0u, nullptr, nullptr, 0.0f,
        /*use_dual_pivot=*/true);
    ASSERT_TRUE(tok < 500u);  // ZERO draws >= 500!
    tie_hist[tok]++;
  }
  // Verify token 0 did not collapse (expected ~20 draws out of 10,000, definitely < 60)
  ASSERT_TRUE(tie_hist[0] < 60u);
  double tie_l1 = 0.0;
  for (uint32_t i = 0; i < 500u; ++i) {
    const double emp = static_cast<double>(tie_hist[i]) / static_cast<double>(kTieSamples);
    tie_l1 += std::fabs(emp - (1.0 / 500.0));
  }
  ASSERT_TRUE(0.5 * tie_l1 < 0.12);

  // 4. Bit-exact parity between emulated GPU Dual-Pivot OpenCL C kernels and CPU ref on tied V=1000!
  for (uint32_t s = 0; s < 16u; ++s) {
    const uint64_t seed64 = 0x13579BDFULL;
    const uint32_t seed_lo = static_cast<uint32_t>(seed64);
    const uint32_t seed_hi = static_cast<uint32_t>(seed64 >> 32u);
    const uint32_t cpu_tok = arcjet::xe::gemv::token_select_sample_cpu_ref(
        tie_logits.data(), kTieV, 1.0f, 0u, 0.5f, seed64, s, 0u, nullptr, nullptr, 0.0f, true);

    uint32_t radix_state[16]{};
    radix_state[t48_pivot_emu::ST_NEED_GUMBEL] = 1u;
    uint32_t pivot_state[16]{};
    uint32_t topk_u32[8]{};
    topk_u32[2] = t48_pivot_emu::as_uint(static_cast<float>(kTieV));
    topk_u32[3] = t48_pivot_emu::as_uint(0.0f);
    topk_u32[4] = t48_pivot_emu::as_uint(0.0f);
    topk_u32[5] = 0u;
    float part_val[4]{};
    uint32_t part_id[4]{};
    uint32_t part_valid[4]{};
    float pivot_part_sums[16]{};
    uint32_t gpu_tok = 0xFFFFFFFFu;
    const uint32_t inv_t_bits = t48_pivot_emu::as_uint(1.0f);
    const uint32_t top_p_bits = t48_pivot_emu::as_uint(0.5f);
    const uint32_t min_p_bits = t48_pivot_emu::as_uint(0.0f);
    constexpr uint32_t kNg = 4u;

    t48_pivot_emu::tl_global_id_0 = 0u;
    t48_pivot_emu::token_select_pivot_init_kernel(radix_state, pivot_state, topk_u32, min_p_bits);

    auto run_wg = [](uint32_t n_threads, auto&& fn) {
      cl_cpu::Barrier wg_bar(n_threads);
      cl_cpu::g_barrier = &wg_bar;
      std::vector<std::unique_ptr<cl_cpu::Barrier>> sg_bars;
      const uint32_t n_sgs = n_threads / 16u;
      sg_bars.reserve(n_sgs);
      for (uint32_t sg = 0u; sg < n_sgs; ++sg) {
        sg_bars.push_back(std::make_unique<cl_cpu::Barrier>(16u));
        t48_pivot_emu::g_sg_bars[sg] = sg_bars.back().get();
      }
      std::vector<std::thread> ths;
      ths.reserve(n_threads);
      for (uint32_t l = 0u; l < n_threads; ++l) {
        ths.emplace_back([&, l]() { fn(l); });
      }
      for (auto& th : ths) th.join();
    };

    for (uint32_t rnd = 0u; rnd < 16u; ++rnd) {
      if (pivot_state[PS_DONE] != 0u) break;
      for (uint32_t wg = 0u; wg < kNg; ++wg) {
        run_wg(256u, [&](uint32_t l) {
          cl_cpu::tl_wg = wg;
          cl_cpu::tl_lane = l;
          t48_pivot_emu::tl_num_groups = kNg;
          t48_pivot_emu::token_select_pivot_draw_stage1(
              tie_logits.data(), kTieV, nullptr, topk_u32, pivot_state, inv_t_bits, min_p_bits,
              seed_lo, seed_hi, s, 0u, rnd, part_val, part_id, part_valid, pivot_part_sums);
        });
      }
      run_wg(128u, [&](uint32_t l) {
        cl_cpu::tl_wg = 0u;
        cl_cpu::tl_lane = l;
        t48_pivot_emu::token_select_pivot_draw_stage2(
            tie_logits.data(), topk_u32, pivot_state, inv_t_bits, top_p_bits, min_p_bits, rnd,
            part_val, part_id, part_valid, pivot_part_sums, kNg, &gpu_tok);
      });
      for (uint32_t wg = 0u; wg < kNg; ++wg) {
        run_wg(256u, [&](uint32_t l) {
          cl_cpu::tl_wg = wg;
          cl_cpu::tl_lane = l;
          t48_pivot_emu::tl_num_groups = kNg;
          t48_pivot_emu::token_select_pivot_check_stage1(tie_logits.data(), kTieV, nullptr,
                                                         topk_u32, pivot_state, inv_t_bits,
                                                         min_p_bits, pivot_part_sums);
        });
      }
      run_wg(128u, [&](uint32_t l) {
        cl_cpu::tl_wg = 0u;
        cl_cpu::tl_lane = l;
        t48_pivot_emu::token_select_pivot_check_stage2(
            topk_u32, pivot_state, top_p_bits, pivot_part_sums, kNg, (rnd == 15u) ? 1u : 0u,
            &gpu_tok);
      });
    }
    ASSERT_EQ(gpu_tok, cpu_tok);
  }
}

ARCJET_TEST(t48_hi4_lo4_lm_head_bit_exact) {
  constexpr uint32_t V = 1024;
  constexpr uint32_t K = 256;
  std::mt19937 rng(4805);
  std::uniform_real_distribution<float> dist(-0.6f, 0.6f);

  std::vector<float> W_f32(V * K);
  for (auto& v : W_f32) v = dist(rng);
  // Make a few rows strongly peaked to simulate realistic lm_head logits
  for (uint32_t r : {7u, 113u, 509u, 991u}) {
    for (uint32_t k = 0; k < K; ++k) W_f32[r * K + k] *= 4.0f;
  }

  std::vector<uint8_t> W8_pack;
  std::vector<float> W8_deq;
  ASSERT_TRUE(
      arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W8_XE, 32u, V, K, W_f32.data(), W8_pack)
          .ok());
  ASSERT_TRUE(
      arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W8_XE, 32u, V, K, W8_pack.data(), W8_deq)
          .ok());

  // Pack W8_XE -> HI4 + LO4 + scales + row_res_l2
  arcjet::xe::gemv::Hi4Lo4PackedHost packed{};
  ASSERT_TRUE(arcjet::xe::gemv::pack_w8_to_hi4_lo4(W8_pack.data(), V, K, 32u, packed));
  ASSERT_EQ(packed.row_res_l2.size(), V);

  std::vector<float> x(K);
  for (auto& v : x) v = dist(rng);
  // Align x with row 113 to create realistic sharp top-K
  for (uint32_t k = 0; k < K; ++k) x[k] += 0.5f * W8_deq[113u * K + k];

  float x_norm_sq = 0.0f;
  for (float v : x) x_norm_sq += v * v;
  const float x_norm = std::sqrt(x_norm_sq);

  // Reference exact W8_XE logits
  std::vector<float> ref_logits(V, 0.0f);
  for (uint32_t r = 0; r < V; ++r) {
    float s = 0.0f;
    for (uint32_t k = 0; k < K; ++k) s += W8_deq[r * K + k] * x[k];
    ref_logits[r] = s;
  }

  // Pass 1: lm_head_hi4_bound_kernel
  std::vector<float> z_hi(V, 0.0f);
  std::vector<float> z_lb(V, 0.0f);
  std::vector<float> z_ub(V, 0.0f);
  const uint32_t nb_cnt = (V + 7u) >> 3;
  for (uint32_t nb = 0; nb < nb_cnt; ++nb) {
    for (uint32_t lane = 0; lane < 8u; ++lane) {
      cl_cpu::tl_wg = nb;
      cl_cpu::tl_lane = lane;
      t48_gemv_emu::tl_wg_y = 0u;
      t48_gemv_emu::tl_local_size = 8u;
      t48_gemv_emu::tl_global_id_0 = nb * 8u + lane;
      t48_gemv_emu::lm_head_hi4_bound_kernel(packed.hi4_p1.data(), packed.p2_scales.data(),
                                             packed.row_res_l2.data(), x.data(), x_norm,
                                             z_hi.data(), z_lb.data(), z_ub.data(), V, K, 0u);
    }
  }

  // Verify Cauchy-Schwarz bound holds for EVERY row!
  for (uint32_t r = 0; r < V; ++r) {
    ASSERT_TRUE(z_lb[r] <= ref_logits[r] + 1e-4f);
    ASSERT_TRUE(ref_logits[r] <= z_ub[r] + 1e-4f);
  }

  // Test exact top-1 and top-16 match + pruning ratio
  for (uint32_t top_k : {1u, 16u, 64u}) {
    std::vector<float> lb_sorted = z_lb;
    std::nth_element(lb_sorted.begin(), lb_sorted.begin() + (top_k - 1u), lb_sorted.end(),
                     std::greater<float>());
    const float z_cutoff = lb_sorted[top_k - 1u];

    std::vector<float> logits_out(V, 0.0f);
    uint32_t survivors = 0u;
    for (uint32_t r = 0; r < V; ++r) {
      if (z_ub[r] >= z_cutoff) ++survivors;
    }

    for (uint32_t nb = 0; nb < nb_cnt; ++nb) {
      for (uint32_t lane = 0; lane < 8u; ++lane) {
        cl_cpu::tl_wg = nb;
        cl_cpu::tl_lane = lane;
        t48_gemv_emu::tl_wg_y = 0u;
        t48_gemv_emu::tl_local_size = 8u;
        t48_gemv_emu::tl_global_id_0 = nb * 8u + lane;
        t48_gemv_emu::lm_head_lo4_refine_kernel(packed.lo4_p1.data(), packed.p2_scales.data(),
                                                x.data(), z_hi.data(), z_ub.data(), z_cutoff,
                                                logits_out.data(), V, K, 0u);
      }
    }

    // Compare exact top-K IDs and logits
    std::vector<uint32_t> ref_idx(V), out_idx(V);
    std::iota(ref_idx.begin(), ref_idx.end(), 0u);
    std::iota(out_idx.begin(), out_idx.end(), 0u);
    auto cmp_ref = [&](uint32_t a, uint32_t b) {
      return (ref_logits[a] != ref_logits[b]) ? (ref_logits[a] > ref_logits[b]) : (a < b);
    };
    auto cmp_out = [&](uint32_t a, uint32_t b) {
      return (logits_out[a] != logits_out[b]) ? (logits_out[a] > logits_out[b]) : (a < b);
    };
    std::partial_sort(ref_idx.begin(), ref_idx.begin() + top_k, ref_idx.end(), cmp_ref);
    std::partial_sort(out_idx.begin(), out_idx.begin() + top_k, out_idx.end(), cmp_out);

    for (uint32_t i = 0; i < top_k; ++i) {
      ASSERT_EQ(out_idx[i], ref_idx[i]);
      ASSERT_TRUE(std::fabs(logits_out[out_idx[i]] - ref_logits[ref_idx[i]]) <= 1e-4f);
    }
    if (top_k == 1u) {
      ASSERT_TRUE(survivors < V / 4u);  // Significant pruning proven!
    }
  }

  // Negative/NaN x_norm must be rejected with INVALID_ARGUMENT
  arcjet::xe::XeExecContext dummy_exec{};
  arcjet::xe::gemv::Hi4Lo4MatrixView dummy_view{};
  ASSERT_TRUE(!arcjet::xe::gemv::lm_head_hi4_bound(dummy_exec, dummy_view, nullptr, -1.0f,
                                                   nullptr, nullptr, nullptr)
                   .ok());
  ASSERT_TRUE(!arcjet::xe::gemv::lm_head_hi4_bound(dummy_exec, dummy_view, nullptr,
                                                   std::numeric_limits<float>::quiet_NaN(),
                                                   nullptr, nullptr, nullptr)
                   .ok());
}

ARCJET_TEST(t48_moe_spec_budget_root_invariance_and_cap) {
  constexpr uint32_t M = 4;
  constexpr uint32_t kTopK = 8;
  constexpr uint32_t kNumExperts = 64;
  constexpr uint32_t kHidden = 32;
  constexpr uint32_t kPairs = M * kTopK;

  // Row 0 uses experts 0..7; Rows 1..3 use disjoint experts 8..31 (32 total unique!)
  std::vector<uint32_t> expert_ids(kPairs);
  std::vector<float> expert_weights_in(kPairs);
  for (uint32_t t = 0; t < M; ++t) {
    float sum = 0.0f;
    for (uint32_t k = 0; k < kTopK; ++k) {
      expert_ids[t * kTopK + k] = t * kTopK + k;
      expert_weights_in[t * kTopK + k] = 1.0f / static_cast<float>(k + 1u);
      sum += expert_weights_in[t * kTopK + k];
    }
    for (uint32_t k = 0; k < kTopK; ++k) expert_weights_in[t * kTopK + k] /= sum;
  }
  const float row_weights[M] = {1.0f, 0.7f, 0.4f, 0.2f};

  for (uint32_t budget : {0u, 8u, 14u, 20u}) {
    std::vector<uint32_t> uniq_e(kPairs, 0u);
    std::vector<uint32_t> uniq_off(kPairs, 0u);
    std::vector<uint32_t> uniq_cnt(kPairs, 0u);
    std::vector<uint32_t> sorted_tok(kPairs, 0u);
    std::vector<uint32_t> inv_pos(kPairs, 0u);
    std::vector<float> expert_weights_out(kPairs, 0.0f);
    uint32_t num_uniq = 0u;

    cl_cpu::Barrier bar(256);
    cl_cpu::g_barrier = &bar;
    std::vector<std::thread> ths;
    ths.reserve(256);
    for (uint32_t l = 0; l < 256; ++l) {
      ths.emplace_back([&, l]() {
        cl_cpu::tl_wg = 0u;
        cl_cpu::tl_lane = l;
        t48_mtp_emu::tl_local_size = 256u;
        t48_mtp_emu::mtp_expert_union_build_budgeted_kernel(
            expert_ids.data(), expert_weights_in.data(), row_weights, M, kTopK, kNumExperts,
            budget, uniq_e.data(), uniq_off.data(), uniq_cnt.data(), sorted_tok.data(),
            inv_pos.data(), expert_weights_out.data(), &num_uniq);
      });
    }
    for (auto& t : ths) t.join();

    if (budget == 0u) {
      ASSERT_EQ(num_uniq, 32u);
    } else {
      ASSERT_TRUE(num_uniq <= std::max(8u, budget));
      ASSERT_EQ(num_uniq, std::max(8u, budget));
    }

    // Root row 0 MUST keep 100% of its exact top-8 experts & exact weights!
    for (uint32_t k = 0; k < kTopK; ++k) {
      ASSERT_TRUE(inv_pos[k] != 0xFFFFFFFFu);
      ASSERT_EQ(expert_weights_out[k], expert_weights_in[k]);
    }

    // Speculative rows t >= 1: surviving weights must re-normalize to 1.0 (or 0.0 if all dropped)
    for (uint32_t t = 1; t < M; ++t) {
      float sum_kept = 0.0f;
      uint32_t kept = 0u;
      for (uint32_t k = 0; k < kTopK; ++k) {
        const uint32_t p = t * kTopK + k;
        if (inv_pos[p] == 0xFFFFFFFFu) {
          ASSERT_EQ(expert_weights_out[p], 0.0f);
        } else {
          sum_kept += expert_weights_out[p];
          ++kept;
        }
      }
      if (kept > 0u) {
        ASSERT_TRUE(std::fabs(sum_kept - 1.0f) < 1e-5f);
      }
    }

    // Verify mtp_expert_union_reduce_kernel safely ignores inv_pair_pos == 0xFFFFFFFFu
    // and produces exact 0.0 error on root row 0!
    std::vector<float> exp_out(kPairs * kHidden, 0.0f);
    for (uint32_t u = 0; u < num_uniq; ++u) {
      const uint32_t e = uniq_e[u];
      const uint32_t off = uniq_off[u];
      const uint32_t cnt = uniq_cnt[u];
      for (uint32_t j = 0; j < cnt; ++j) {
        for (uint32_t d = 0; d < kHidden; ++d) {
          exp_out[(off + j) * kHidden + d] = static_cast<float>(e + 1u) * 0.1f + 0.01f * d;
        }
      }
    }
    std::vector<float> y_out(M * kHidden, -1.0f);
    for (uint32_t t = 0; t < M; ++t) {
      for (uint32_t d4 = 0; d4 < kHidden / 4u; ++d4) {
        t48_mtp_emu::tl_global_id_0 = d4;
        t48_mtp_emu::tl_global_id_1 = t;
        t48_mtp_emu::mtp_expert_union_reduce_kernel(exp_out.data(), expert_weights_out.data(),
                                                    inv_pos.data(), y_out.data(), M, kTopK,
                                                    kHidden);
      }
    }
    // Check root row 0 exact match
    for (uint32_t d = 0; d < kHidden; ++d) {
      float ref0 = 0.0f;
      for (uint32_t k = 0; k < kTopK; ++k) {
        ref0 = std::fma(expert_weights_in[k], static_cast<float>(k + 1u) * 0.1f + 0.01f * d, ref0);
      }
      ASSERT_EQ(y_out[d], ref0);
    }
  }
}


// Ticket 05 (v15): W4_XE g128 (gs_shift=2) paired fast paths vs dequantized reference,
// plus g32 (gs_shift=0) no-regression checks on the same kernels.
ARCJET_TEST(t05_w4_g128_gemv_fastpaths_parity) {
  constexpr uint32_t N = 64;
  constexpr uint32_t K = 256;
  constexpr uint32_t kKb32 = K / 32u;
  constexpr uint32_t kNb = N / 8u;
  std::mt19937 rng(5001);
  std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

  std::vector<float> W_f32(N * K);
  std::vector<float> x(K);
  for (auto& v : W_f32) v = dist(rng);
  for (auto& v : x) v = dist(rng);
  // Strong per-128-group magnitude contrast catches any wrong p2 scale-group index.
  for (uint32_t r = 0; r < N; ++r) {
    for (uint32_t k = 0; k < K; ++k) {
      W_f32[r * K + k] *= (k < 128u) ? 0.12f : 0.9f;
    }
  }

  arcjet::pack::QuantizeOptions awq;
  awq.awq_mse = true;
  std::vector<uint8_t> W128, W32;
  std::vector<float> W128_deq, W32_deq;
  ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W4_XE, 128u, N, K,
                                               W_f32.data(), W128, awq)
                  .ok());
  ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 128u, N, K,
                                              W128.data(), W128_deq)
                  .ok());
  ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W4_XE, 32u, N, K,
                                               W_f32.data(), W32)
                  .ok());
  ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 32u, N, K,
                                              W32.data(), W32_deq)
                  .ok());

  auto ref_matvec = [&](const std::vector<float>& Wd) {
    std::vector<float> y(N, 0.0f);
    for (uint32_t r = 0; r < N; ++r) {
      float s = 0.0f;
      for (uint32_t k = 0; k < K; ++k) s += Wd[r * K + k] * x[k];
      y[r] = s;
    }
    return y;
  };
  auto cosine = [&](const std::vector<float>& a, const std::vector<float>& b) {
    double dot_ab = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
      dot_ab += static_cast<double>(a[i]) * b[i];
      na += static_cast<double>(a[i]) * a[i];
      nb += static_cast<double>(b[i]) * b[i];
    }
    return dot_ab / (std::sqrt(na) * std::sqrt(nb));
  };
  const std::vector<float> y_ref128 = ref_matvec(W128_deq);
  const std::vector<float> y_ref32 = ref_matvec(W32_deq);
  // Dedicated 24-row (nb_cnt=3) g128 pack for partial row-block-group tests.
  std::vector<uint8_t> W128_24;
  std::vector<float> W128_24_deq;
  ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W4_XE, 128u, 24u, K,
                                               W_f32.data(), W128_24)
                  .ok());
  ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 128u, 24u, K,
                                              W128_24.data(), W128_24_deq)
                  .ok());
  std::vector<float> y_ref128_24(24u, 0.0f);
  for (uint32_t r = 0; r < 24u; ++r) {
    float s = 0.0f;
    for (uint32_t k = 0; k < K; ++k) s += W128_24_deq[r * K + k] * x[k];
    y_ref128_24[r] = s;
  }

  // Per-32-block x sums (shared by both group sizes).
  std::vector<float> x_sum(kKb32, 0.0f);
  for (uint32_t g = 0; g < kKb32; ++g) {
    t48_gemv_emu::tl_global_id_0 = g;
    t48_gemv_emu::precompute_x_sum_g32_kernel(x.data(), x_sum.data(), K);
  }

  // 1. gemv_sg8_w4_xe_v2 (block_read8 shared-scale pairs for g128; g32 pair path unchanged).
  auto run_v2 = [&](const std::vector<uint8_t>& Wp, uint32_t gs_shift, bool use_xsum) {
    std::vector<float> y(N, 0.0f);
    for (uint32_t nb = 0; nb < kNb; ++nb) {
      for (uint32_t lane = 0; lane < 8u; ++lane) {
        cl_cpu::tl_wg = nb;
        cl_cpu::tl_lane = lane;
        t48_gemv_emu::tl_wg_y = 0u;
        t48_gemv_emu::tl_local_size = 8u;
        t48_gemv_emu::tl_sg_size = 8u;
        t48_gemv_emu::tl_global_id_0 = nb * 8u + lane;
        t48_gemv_emu::gemv_sg8_w4_xe_v2(Wp.data(), x.data(),
                                        use_xsum ? x_sum.data() : nullptr, y.data(), N, K,
                                        gs_shift, 0u, 1.0f, 0.0f);
      }
    }
    return y;
  };
  const auto y_v2_128_sum = run_v2(W128, 2u, true);
  ASSERT_TRUE(cosine(y_v2_128_sum, y_ref128) >= 0.9999);
  const auto y_v2_128_nosum = run_v2(W128, 2u, false);
  ASSERT_TRUE(cosine(y_v2_128_nosum, y_ref128) >= 0.9999);
  const auto y_v2_32_sum = run_v2(W32, 0u, true);
  ASSERT_TRUE(cosine(y_v2_32_sum, y_ref32) >= 0.9999);

  // Large activation |x| = 2500 must stay finite on the g128 paired path (FP16 dot guard).
  {
    std::vector<float> x_big(K, 2500.0f);
    std::vector<float> y_big(N, 0.0f);
    for (uint32_t nb = 0; nb < kNb; ++nb) {
      for (uint32_t lane = 0; lane < 8u; ++lane) {
        cl_cpu::tl_wg = nb;
        cl_cpu::tl_lane = lane;
        t48_gemv_emu::tl_wg_y = 0u;
        t48_gemv_emu::tl_local_size = 8u;
        t48_gemv_emu::tl_sg_size = 8u;
        t48_gemv_emu::tl_global_id_0 = nb * 8u + lane;
        t48_gemv_emu::gemv_sg8_w4_xe_v2(W128.data(), x_big.data(), nullptr, y_big.data(), N, K,
                                        2u, 0u, 1.0f, 0.0f);
      }
    }
    for (uint32_t r = 0; r < N; ++r) ASSERT_TRUE(std::isfinite(y_big[r]));
  }

  // 2. gemv_sg8_kpar_w4_xe_v2 (k_par=2, 2 SGs = 16 lanes per nb).
  auto run_kpar = [&](const std::vector<uint8_t>& Wp, uint32_t gs_shift) {
    std::vector<float> y(N, 0.0f);
    for (uint32_t nb = 0; nb < kNb; ++nb) {
      cl_cpu::Barrier bar(16);
      cl_cpu::g_barrier = &bar;
      std::vector<std::thread> ths;
      ths.reserve(16);
      for (uint32_t l = 0; l < 16u; ++l) {
        ths.emplace_back([&, nb, l]() {
          cl_cpu::tl_wg = nb;
          cl_cpu::tl_lane = l;
          t48_gemv_emu::tl_wg_y = 0u;
          t48_gemv_emu::tl_local_size = 16u;
          t48_gemv_emu::tl_sg_size = 8u;
          t48_gemv_emu::tl_global_id_0 = nb * 16u + l;
          t48_gemv_emu::gemv_sg8_kpar_w4_xe_v2(Wp.data(), x.data(), y.data(), N, K,
                                               gs_shift, 0u, 2u, 1.0f, 0.0f);
        });
      }
      for (auto& t : ths) t.join();
    }
    cl_cpu::g_barrier = nullptr;
    return y;
  };
  ASSERT_TRUE(cosine(run_kpar(W128, 2u), y_ref128) >= 0.9999);
  ASSERT_TRUE(cosine(run_kpar(W32, 0u), y_ref32) >= 0.9999);

  // 3. gemv_sg8_w4_xe_rb4_v2 (4 row-blocks per SG, g128 shared-scale pair branch).
  auto run_rb4_v2 = [&](const std::vector<uint8_t>& Wp, uint32_t gs_shift, uint32_t rows) {
    std::vector<float> y(rows, 0.0f);
    const uint32_t nb_cnt = rows / 8u;
    const uint32_t n_wg = (nb_cnt + 3u) / 4u;
    for (uint32_t wg = 0; wg < n_wg; ++wg) {
      for (uint32_t lane = 0; lane < 8u; ++lane) {
        cl_cpu::tl_wg = wg;
        cl_cpu::tl_lane = lane;
        t48_gemv_emu::tl_wg_y = 0u;
        t48_gemv_emu::tl_local_size = 8u;
        t48_gemv_emu::tl_sg_size = 8u;
        t48_gemv_emu::tl_global_id_0 = wg * 8u + lane;
        t48_gemv_emu::gemv_sg8_w4_xe_rb4_v2(Wp.data(), x.data(), y.data(), rows, K,
                                            gs_shift, 0u, 1.0f, 0.0f);
      }
    }
    return y;
  };
  ASSERT_TRUE(cosine(run_rb4_v2(W128, 2u, N), y_ref128) >= 0.9999);
  ASSERT_TRUE(cosine(run_rb4_v2(W32, 0u, N), y_ref32) >= 0.9999);
  // Partial last row-block group (nb_cnt=3) exercises clamped row-block pointers.
  {
    const uint32_t rows = 24u;
    std::vector<float> y(rows, 0.0f);
    for (uint32_t lane = 0; lane < 8u; ++lane) {
      cl_cpu::tl_wg = 0u;
      cl_cpu::tl_lane = lane;
      t48_gemv_emu::tl_wg_y = 0u;
      t48_gemv_emu::tl_local_size = 8u;
      t48_gemv_emu::tl_sg_size = 8u;
      t48_gemv_emu::tl_global_id_0 = lane;
      t48_gemv_emu::gemv_sg8_w4_xe_rb4_v2(W128_24.data(), x.data(), y.data(), rows, K,
                                          2u, 0u, 1.0f, 0.0f);
    }
    ASSERT_TRUE(cosine(y, y_ref128_24) >= 0.9999);
  }

  // 4. gemv_sg8_w4_xe_rb4 (generic read4 kernel + new g128 paired read8 branch).
  auto run_rb4 = [&](const std::vector<uint8_t>& Wp, uint32_t gs_shift, uint32_t rows) {
    std::vector<float> y(rows, 0.0f);
    const uint32_t nb_cnt = rows / 8u;
    const uint32_t n_wg = (nb_cnt + 3u) / 4u;
    for (uint32_t wg = 0; wg < n_wg; ++wg) {
      for (uint32_t lane = 0; lane < 8u; ++lane) {
        cl_cpu::tl_wg = wg;
        cl_cpu::tl_lane = lane;
        t48_gemv_emu::tl_wg_y = 0u;
        t48_gemv_emu::tl_local_size = 8u;
        t48_gemv_emu::tl_sg_size = 8u;
        t48_gemv_emu::tl_global_id_0 = wg * 8u + lane;
        t48_gemv_emu::gemv_sg8_w4_xe_rb4(Wp.data(), x.data(), y.data(), rows, K,
                                         gs_shift, 0u, 1.0f, 0.0f);
      }
    }
    return y;
  };
  ASSERT_TRUE(cosine(run_rb4(W128, 2u, N), y_ref128) >= 0.9999);
  ASSERT_TRUE(cosine(run_rb4(W32, 0u, N), y_ref32) >= 0.9999);
  {
    const uint32_t rows = 24u;
    std::vector<float> y(rows, 0.0f);
    for (uint32_t lane = 0; lane < 8u; ++lane) {
      cl_cpu::tl_wg = 0u;
      cl_cpu::tl_lane = lane;
      t48_gemv_emu::tl_wg_y = 0u;
      t48_gemv_emu::tl_local_size = 8u;
      t48_gemv_emu::tl_sg_size = 8u;
      t48_gemv_emu::tl_global_id_0 = lane;
      t48_gemv_emu::gemv_sg8_w4_xe_rb4(W128_24.data(), x.data(), y.data(), rows, K,
                                       2u, 0u, 1.0f, 0.0f);
    }
    ASSERT_TRUE(cosine(y, y_ref128_24) >= 0.9999);
  }

  // 5. sg8_moe_strided_w4 (g128 double-buffered shared-scale pair path, k_par=1 and 2).
  auto run_moe_strided = [&](const std::vector<uint8_t>& Wp, uint32_t gs_shift, uint32_t k_par) {
    std::vector<float> y(N, 0.0f);
    for (uint32_t nb = 0; nb < kNb; ++nb) {
      for (uint32_t lane = 0; lane < 8u; ++lane) {
        cl_cpu::tl_wg = nb;
        cl_cpu::tl_lane = lane;
        t48_gemv_emu::tl_sg_size = 8u;
        float acc = 0.0f;
        for (uint32_t ks = 0; ks < k_par; ++ks) {
          acc += t48_gemv_emu::sg8_moe_strided_w4(Wp.data(), x.data(), kNb, nb, lane, K,
                                                  gs_shift, 0u, ks, k_par);
        }
        y[nb * 8u + lane] = acc;
      }
    }
    return y;
  };
  ASSERT_TRUE(cosine(run_moe_strided(W128, 2u, 1u), y_ref128) >= 0.9999);
  ASSERT_TRUE(cosine(run_moe_strided(W128, 2u, 2u), y_ref128) >= 0.9999);
  ASSERT_TRUE(cosine(run_moe_strided(W32, 0u, 1u), y_ref32) >= 0.9999);
  ASSERT_TRUE(cosine(run_moe_strided(W32, 0u, 2u), y_ref32) >= 0.9999);

  // 6. gemv_sg8_w4_xe_dp4a (g128 shared-scale pair branch; opt-in Q8_1 activations).
  std::vector<uint32_t> x_q8_words(kKb32 * 8u, 0u);
  std::vector<float> x_q8_scale(kKb32, 0.0f);
  for (uint32_t kb = 0; kb < kKb32; ++kb) {
    cl_cpu::Barrier bar(16);
    cl_cpu::g_barrier = &bar;
    std::vector<std::thread> ths;
    ths.reserve(16);
    for (uint32_t l = 0; l < 16u; ++l) {
      ths.emplace_back([&, kb, l]() {
        cl_cpu::tl_wg = kb;
        cl_cpu::tl_lane = l;
        t48_gemv_emu::tl_sg_size = 16u;
        t48_gemv_emu::tl_local_size = 16u;
        t48_gemv_emu::tl_global_id_0 = kb * 16u + l;
        t48_gemv_emu::quantize_x_q8_1_g32_kernel(x.data(), x_q8_words.data(),
                                                 x_q8_scale.data(), K);
      });
    }
    for (auto& th : ths) th.join();
  }
  cl_cpu::g_barrier = nullptr;
  t48_gemv_emu::tl_sg_size = 8u;
  auto run_dp4a = [&](const std::vector<uint8_t>& Wp, uint32_t gs_shift) {
    std::vector<float> y(N, 0.0f);
    for (uint32_t nb = 0; nb < kNb; ++nb) {
      for (uint32_t lane = 0; lane < 8u; ++lane) {
        cl_cpu::tl_wg = nb;
        cl_cpu::tl_lane = lane;
        t48_gemv_emu::tl_wg_y = 0u;
        t48_gemv_emu::tl_local_size = 8u;
        t48_gemv_emu::tl_sg_size = 8u;
        t48_gemv_emu::tl_global_id_0 = nb * 8u + lane;
        t48_gemv_emu::gemv_sg8_w4_xe_dp4a(Wp.data(), x_q8_words.data(), x_q8_scale.data(),
                                          y.data(), N, K, gs_shift, 1.0f, 0.0f);
      }
    }
    return y;
  };
  ASSERT_TRUE(cosine(run_dp4a(W128, 2u), y_ref128) >= 0.998);
  ASSERT_TRUE(cosine(run_dp4a(W32, 0u), y_ref32) >= 0.998);
}


// Ticket 05 (v15): MTP expert-union v4 kernels on W4_XE g128 weights (gs_shift=2, has_zp=0),
// exercising the shared-scale paired block_read8 fast path for BM=1..4 (Ticket 11: V4 is BM<=4;
// M=5 single-pass g128 parity is covered by the V3 kernel in test_xe_gemv_host.cpp).
ARCJET_TEST(t05_mtp_eu_v4_g128_parity_bm1_to_bm4) {
  constexpr uint32_t kNumExperts = 2;
  constexpr uint32_t kHidden = 256;
  constexpr uint32_t kInter = 256;
  std::mt19937 rng(5002);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

  std::vector<float> wg_fp32(kNumExperts * kInter * kHidden);
  std::vector<float> wu_fp32(kNumExperts * kInter * kHidden);
  std::vector<float> wd_fp32(kNumExperts * kHidden * kInter);
  // Per-128-group magnitude variation catches any wrong p2 scale-group index (both gate/up
  // and down have two 128-wide groups with kInter=kHidden=256).
  for (uint32_t e = 0; e < kNumExperts; ++e) {
    for (uint32_t r = 0; r < kInter; ++r) {
      for (uint32_t k = 0; k < kHidden; ++k) {
        const uint32_t kg = k / 128u;
        wg_fp32[(e * kInter + r) * kHidden + k] =
            dist(rng) * (0.1f + 0.45f * static_cast<float>((kg + r) % 3u));
        wu_fp32[(e * kInter + r) * kHidden + k] =
            dist(rng) * (0.1f + 0.45f * static_cast<float>((kg + r + 1u) % 3u));
      }
    }
    for (uint32_t r = 0; r < kHidden; ++r) {
      for (uint32_t k = 0; k < kInter; ++k) {
        const uint32_t kg = k / 128u;
        wd_fp32[(e * kHidden + r) * kInter + k] =
            dist(rng) * (0.1f + 0.45f * static_cast<float>((kg + r + 2u) % 3u));
      }
    }
  }

  const uint64_t g_stride =
      arcjet::pack::xe_packed_matrix_bytes(arcjet::ArcjetDType::W4_XE, kInter, kHidden, 128u);
  const uint64_t d_stride =
      arcjet::pack::xe_packed_matrix_bytes(arcjet::ArcjetDType::W4_XE, kHidden, kInter, 128u);
  std::vector<uint8_t> wg_pack(kNumExperts * g_stride);
  std::vector<uint8_t> wu_pack(kNumExperts * g_stride);
  std::vector<uint8_t> wd_pack(kNumExperts * d_stride);
  std::vector<float> wg_deq(kNumExperts * kInter * kHidden);
  std::vector<float> wu_deq(kNumExperts * kInter * kHidden);
  std::vector<float> wd_deq(kNumExperts * kHidden * kInter);
  for (uint32_t e = 0; e < kNumExperts; ++e) {
    std::vector<uint8_t> tmp_p;
    std::vector<float> tmp_d;
    ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W4_XE, 128u, kInter, kHidden,
                                                 wg_fp32.data() + e * kInter * kHidden, tmp_p)
                    .ok());
    std::memcpy(wg_pack.data() + e * g_stride, tmp_p.data(), g_stride);
    ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 128u, kInter, kHidden,
                                                tmp_p.data(), tmp_d)
                    .ok());
    std::memcpy(wg_deq.data() + e * kInter * kHidden, tmp_d.data(),
                kInter * kHidden * sizeof(float));
    ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W4_XE, 128u, kInter, kHidden,
                                                 wu_fp32.data() + e * kInter * kHidden, tmp_p)
                    .ok());
    std::memcpy(wu_pack.data() + e * g_stride, tmp_p.data(), g_stride);
    ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 128u, kInter, kHidden,
                                                tmp_p.data(), tmp_d)
                    .ok());
    std::memcpy(wu_deq.data() + e * kInter * kHidden, tmp_d.data(),
                kInter * kHidden * sizeof(float));
    ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W4_XE, 128u, kHidden, kInter,
                                                 wd_fp32.data() + e * kHidden * kInter, tmp_p)
                    .ok());
    std::memcpy(wd_pack.data() + e * d_stride, tmp_p.data(), d_stride);
    ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, 128u, kHidden, kInter,
                                                tmp_p.data(), tmp_d)
                    .ok());
    std::memcpy(wd_deq.data() + e * kHidden * kInter, tmp_d.data(),
                kHidden * kInter * sizeof(float));
  }

  uint64_t weight_reads_bm1 = 0;
  for (uint32_t bm = 1; bm <= 4; ++bm) {
    std::vector<float> X(bm * kHidden);
    for (auto& v : X) v = dist(rng);
    std::vector<uint32_t> uniq_e = {0u};
    std::vector<uint32_t> uniq_off = {0u};
    std::vector<uint32_t> uniq_cnt = {bm};
    std::vector<uint32_t> sorted_tok(bm);
    std::iota(sorted_tok.begin(), sorted_tok.end(), 0u);
    uint32_t num_uniq = 1u;
    std::vector<float> mid(bm * kInter, 0.0f);
    std::vector<float> exp_out(bm * kHidden, 0.0f);

    t48_mtp_emu::g_mid_out_reads.store(0);
    t48_mtp_emu::g_mid_out_writes.store(0);
    t48_mtp_emu::g_weight_stream_reads.store(0);
    const uint32_t gu_nb_cnt = (kInter + 7u) >> 3;
    const uint32_t gu_gx = (gu_nb_cnt + 3u) / 4u;
    for (uint32_t gx = 0; gx < gu_gx; ++gx) {
      cl_cpu::Barrier bar(64);
      cl_cpu::g_barrier = &bar;
      std::vector<std::thread> ths;
      ths.reserve(64);
      for (uint32_t l = 0; l < 64u; ++l) {
        ths.emplace_back([&, gx, l]() {
          cl_cpu::tl_wg = gx;
          cl_cpu::tl_lane = l;
          t48_mtp_emu::tl_wg_y = 0u;
          t48_mtp_emu::tl_local_size = 64u;
          t48_mtp_emu::mtp_eu_gate_up_swiglu_w4_xe_v4_g128(
              wg_pack.data(), wu_pack.data(), 2u, 0u, g_stride, g_stride, uniq_e.data(),
              uniq_off.data(), uniq_cnt.data(), sorted_tok.data(), &num_uniq, X.data(),
              t48_mtp_emu::TrackedMidOutPtr(mid.data()), kInter, kHidden, 2u);
        });
      }
      for (auto& t : ths) t.join();
    }
    ASSERT_EQ(t48_mtp_emu::g_mid_out_reads.load(), 0ULL);
    ASSERT_EQ(t48_mtp_emu::g_mid_out_writes.load(), static_cast<uint64_t>(bm * kInter));

    const uint32_t dn_nb_cnt = (kHidden + 7u) >> 3;
    const uint32_t dn_gx = (dn_nb_cnt + 3u) / 4u;
    for (uint32_t gx = 0; gx < dn_gx; ++gx) {
      cl_cpu::Barrier bar(64);
      cl_cpu::g_barrier = &bar;
      std::vector<std::thread> ths;
      ths.reserve(64);
      for (uint32_t l = 0; l < 64u; ++l) {
        ths.emplace_back([&, gx, l]() {
          cl_cpu::tl_wg = gx;
          cl_cpu::tl_lane = l;
          t48_mtp_emu::tl_wg_y = 0u;
          t48_mtp_emu::tl_local_size = 64u;
          t48_mtp_emu::mtp_eu_down_w4_xe_v4_g128(
              wd_pack.data(), 2u, 0u, d_stride, uniq_e.data(), uniq_off.data(),
              uniq_cnt.data(), &num_uniq, mid.data(), exp_out.data(), kHidden, kInter, 2u);
        });
      }
      for (auto& t : ths) t.join();
    }
    const uint64_t wreads = t48_mtp_emu::g_weight_stream_reads.load();
    if (bm == 1u) {
      weight_reads_bm1 = wreads;
    } else {
      ASSERT_EQ(wreads, weight_reads_bm1);
    }

    float max_err = 0.0f;
    for (uint32_t t = 0; t < bm; ++t) {
      std::vector<float> ref_mid(kInter, 0.0f);
      for (uint32_t r = 0; r < kInter; ++r) {
        float g = 0.0f, u = 0.0f;
        for (uint32_t k = 0; k < kHidden; ++k) {
          g += wg_deq[r * kHidden + k] * X[t * kHidden + k];
          u += wu_deq[r * kHidden + k] * X[t * kHidden + k];
        }
        ref_mid[r] = (g / (1.0f + std::exp(-g))) * u;
      }
      for (uint32_t r = 0; r < kHidden; ++r) {
        float acc = 0.0f;
        for (uint32_t k = 0; k < kInter; ++k) acc += wd_deq[r * kInter + k] * ref_mid[k];
        max_err = std::max(max_err, std::fabs(exp_out[t * kHidden + r] - acc));
      }
    }
    ASSERT_TRUE(max_err <= 1e-4f);
  }
}

// Ticket 05 (v15): MTP v2 strided helper (mtp_v2_w4_strided) on W4_XE g128 (gs_shift=2)
// and g32 (gs_shift=0), covering cnt=1..4, k_par=1/2, odd full-kb tails and partial last
// 32-block tails.
ARCJET_TEST(t05_mtp_v2_w4_strided_g128_and_g32_parity) {
  struct Case {
    uint32_t N;
    uint32_t K;
    uint16_t gs;
    uint32_t gs_shift;
  };
  const Case cases[] = {
      {64u, 256u, 128u, 2u},
      {40u, 160u, 128u, 2u},  // full_kb32=5 -> pair_end=4 + one tail block
      {64u, 300u, 128u, 2u},  // partial final 32-block tail (k=288..299)
      {64u, 302u, 128u, 2u},  // non-multiple-of-4 K -> generic DEFINE_MTP_STRIDED_W4_BM g128
      {64u, 256u, 32u, 0u},   // g32 regression
  };
  std::mt19937 rng(5003);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  for (const auto& tc : cases) {
    const uint32_t nb_cnt = (tc.N + 7u) / 8u;
    ASSERT_EQ(tc.N % 8u, 0u);
    std::vector<float> W_f32(static_cast<size_t>(tc.N) * tc.K);
    for (uint32_t r = 0; r < tc.N; ++r) {
      for (uint32_t k = 0; k < tc.K; ++k) {
        const uint32_t kg = k / 128u;
        // Strong per-128-group magnitude contrast catches wrong p2 scale-group indexing.
        const float mag = 0.1f + 0.45f * static_cast<float>((kg + r) % 3u);
        W_f32[static_cast<size_t>(r) * tc.K + k] = dist(rng) * mag;
      }
    }
    arcjet::pack::QuantizeOptions qopts;
    qopts.awq_mse = (tc.gs == 128u);
    std::vector<uint8_t> Wp;
    ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W4_XE, tc.gs, tc.N,
                                                 tc.K, W_f32.data(), Wp, qopts)
                    .ok());
    std::vector<float> W_deq(static_cast<size_t>(tc.N) * tc.K);
    ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, tc.gs, tc.N,
                                                tc.K, Wp.data(), W_deq)
                    .ok());

    for (uint32_t cnt = 1u; cnt <= 4u; ++cnt) {
      // Always reserve room for 4 token rows so the alignment check's unused o_j pointers
      // stay in-bounds; Xp is aligned to 16B as required by the fast path.
      std::vector<float> X_store(static_cast<size_t>(4u) * tc.K + 4u, 0.0f);
      float* Xp = X_store.data();
      const uintptr_t mis = reinterpret_cast<uintptr_t>(Xp) & 15u;
      if (mis != 0u) Xp += (16u - mis) / 4u;
      for (size_t i = 0; i < static_cast<size_t>(4u) * tc.K; ++i) Xp[i] = dist(rng);

      std::vector<float> ref(static_cast<size_t>(cnt) * tc.N, 0.0f);
      for (uint32_t c = 0; c < cnt; ++c) {
        for (uint32_t r = 0; r < tc.N; ++r) {
          float s = 0.0f;
          for (uint32_t k = 0; k < tc.K; ++k) {
            s += W_deq[static_cast<size_t>(r) * tc.K + k] * Xp[static_cast<size_t>(c) * tc.K + k];
          }
          ref[static_cast<size_t>(c) * tc.N + r] = s;
        }
      }
      const uint32_t o[4] = {0u * tc.K, 1u * tc.K, 2u * tc.K, 3u * tc.K};
      const uint32_t kpars[2] = {1u, 2u};
      const bool is_g128 = (tc.gs_shift != 0u);
      auto run_strided = [&](bool use_g128, uint32_t k_par) {
        std::vector<float> y(static_cast<size_t>(cnt) * tc.N, 0.0f);
        for (uint32_t nb = 0; nb < nb_cnt; ++nb) {
          for (uint32_t lane = 0; lane < 8u; ++lane) {
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t ks = 0; ks < k_par; ++ks) {
              cl_cpu::tl_lane = lane;
              t48_mtp_emu::tl_local_size = 8u;
              float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
              if (use_g128) {
                t48_mtp_emu::mtp_v2_g128_w4_strided(
                    Wp.data(), Xp, o[0], o[1], o[2], o[3], cnt, nb_cnt, nb, lane, tc.K,
                    tc.gs_shift, 0u, ks, k_par, &a0, &a1, &a2, &a3);
              } else {
                t48_mtp_emu::mtp_v2_w4_strided(
                    Wp.data(), Xp, o[0], o[1], o[2], o[3], cnt, nb_cnt, nb, lane, tc.K,
                    tc.gs_shift, 0u, ks, k_par, &a0, &a1, &a2, &a3);
              }
              acc[0] += a0;
              acc[1] += a1;
              acc[2] += a2;
              acc[3] += a3;
            }
            const uint32_t row = nb * 8u + lane;
            for (uint32_t c = 0; c < cnt; ++c) {
              y[static_cast<size_t>(c) * tc.N + row] = acc[c];
            }
          }
        }
        return y;
      };
      auto check_against_ref = [&](const std::vector<float>& y) {
        double dot_ab = 0.0, na = 0.0, nb2 = 0.0;
        float max_err = 0.0f, max_ref = 1.0f;
        for (size_t i = 0; i < y.size(); ++i) {
          dot_ab += static_cast<double>(y[i]) * ref[i];
          na += static_cast<double>(y[i]) * y[i];
          nb2 += static_cast<double>(ref[i]) * ref[i];
          max_err = std::max(max_err, std::fabs(y[i] - ref[i]));
          max_ref = std::max(max_ref, std::fabs(ref[i]));
        }
        const double cos = dot_ab / (std::sqrt(na) * std::sqrt(nb2));
        ASSERT_TRUE(cos >= 0.99999);
        ASSERT_TRUE(max_err <= 2e-4f * max_ref);
      };
      for (uint32_t k_par : kpars) {
        // Host dispatch selects the dedicated g128 helper when gs_shift != 0; g32 keeps the
        // original helper (Ticket 12).
        const std::vector<float> y = run_strided(is_g128, k_par);
        check_against_ref(y);
        if (is_g128) {
          // The original generic g128 fallback still produces matching results (safety net).
          const std::vector<float> y_legacy = run_strided(false, k_par);
          check_against_ref(y_legacy);
        }
      }
    }
  }
}

// Ticket 12 (v15): host dispatch helper selects dedicated `_g128` kernel entry points only for
// W4_XE with group_size >= 64 (gs_shift != 0) and no zero-point; g32 (and has_zp / non-W4) stay on
// the shared g32 kernels. Also guards that every split entry point exists in the CL source.
ARCJET_TEST(t12_w4_g128_kernel_selection_and_entry_points) {
  using arcjet::ArcjetDType;
  using arcjet::xe::QuantMatrixView;
  QuantMatrixView W{};
  W.dtype = ArcjetDType::W4_XE;
  W.rows = 64u;
  W.cols = 256u;
  W.group_size = 32u;
  W.has_zero_point = false;
  ASSERT_TRUE(!arcjet::xe::mtp::w4_g128_kernels_selected(W));
  W.group_size = 0u;  // treated as default g32
  ASSERT_TRUE(!arcjet::xe::mtp::w4_g128_kernels_selected(W));
  W.group_size = 64u;
  ASSERT_TRUE(arcjet::xe::mtp::w4_g128_kernels_selected(W));
  W.group_size = 128u;
  ASSERT_TRUE(arcjet::xe::mtp::w4_g128_kernels_selected(W));
  W.has_zero_point = true;
  ASSERT_TRUE(!arcjet::xe::mtp::w4_g128_kernels_selected(W));
  W.has_zero_point = false;
  W.dtype = ArcjetDType::W8_XE;
  ASSERT_TRUE(!arcjet::xe::mtp::w4_g128_kernels_selected(W));
  W.dtype = ArcjetDType::FP32;
  ASSERT_TRUE(!arcjet::xe::mtp::w4_g128_kernels_selected(W));
  W.dtype = ArcjetDType::W4_XE;
  W.group_size = 256u;
  ASSERT_TRUE(arcjet::xe::mtp::w4_g128_kernels_selected(W));

  const std::string mtp_cl =
      read_text_file(std::string(ARCJET_SOURCE_DIR) + "/src/kernels/xe/mtp/xe_mtp_ops.cl");
  for (const char* sym : {"mtp_g128_sg8_strided_dispatch_dt",
                          "mtp_g128_strided_w4_m",
                          "mtp_v2_g128_w4_strided",
                          "mtp_eu_gate_up_swiglu_w4_xe_v3_g128",
                          "mtp_eu_down_w4_xe_v3_g128",
                          "mtp_eu_gate_up_swiglu_w4_xe_v4_g128",
                          "mtp_eu_down_w4_xe_v4_g128"}) {
    ASSERT_TRUE(mtp_cl.find(sym) != std::string::npos);
  }
  const std::string disp_cpp = read_text_file(
      std::string(ARCJET_SOURCE_DIR) + "/src/kernels/xe/mtp/xe_mtp_dispatch.cpp");
  ASSERT_TRUE(disp_cpp.find("w4_g128_kernels_selected") != std::string::npos);
  ASSERT_TRUE(disp_cpp.find("mtp_eu_gate_up_swiglu_w4_xe_v3_g128") != std::string::npos);
  ASSERT_TRUE(disp_cpp.find("mtp_eu_gate_up_swiglu_w4_xe_v4_g128") != std::string::npos);
}

// v2.0 spill-allowlist cleanup regression gate: all 16 unreachable pre-v1.8 W4 MTP kernels
// (8 V1/V2 expert-union, 4 V1 hyper-connection, 4 V1 small-M matmul across g32 + g128) must
// remain absent from xe_mtp_ops.cl (both direct definitions and DEFINE_MTP_SG8_KERNELS* macro
// expansions) and from xe_mtp_dispatch.{h,cpp}, while shared SG8 macros for active dtypes and
// active W4 V3/V4/v18 kernels remain intact.
ARCJET_TEST(v20_deleted_16_w4_mtp_kernels_remain_absent) {
  static const char* kDeleted16[] = {
      // 8 old W4 expert-union SIMT kernels
      "mtp_eu_gate_up_swiglu_w4_xe",
      "mtp_eu_down_w4_xe",
      "mtp_eu_gate_up_swiglu_w4_xe_v2",
      "mtp_eu_down_w4_xe_v2",
      "mtp_eu_gate_up_swiglu_w4_xe_g128",
      "mtp_eu_down_w4_xe_g128",
      "mtp_eu_gate_up_swiglu_w4_xe_v2_g128",
      "mtp_eu_down_w4_xe_v2_g128",
      // 4 old W4 hyper-connection kernels
      "mtp_hc_down_silu_split_w4_xe",
      "mtp_hc_up_mix_collapse_w4_xe",
      "mtp_hc_down_silu_split_w4_xe_g128",
      "mtp_hc_up_mix_collapse_w4_xe_g128",
      // 4 old W4 small-M matmul kernels
      "mtp_small_m_matmul_w4_xe",
      "mtp_small_m_matmul_wide_w4_xe",
      "mtp_small_m_matmul_w4_xe_g128",
      "mtp_small_m_matmul_wide_w4_xe_g128",
  };

  const std::string mtp_cl =
      read_text_file(std::string(ARCJET_SOURCE_DIR) + "/src/kernels/xe/mtp/xe_mtp_ops.cl");
  const std::string disp_cpp =
      read_text_file(std::string(ARCJET_SOURCE_DIR) + "/src/kernels/xe/mtp/xe_mtp_dispatch.cpp");
  const std::string disp_h =
      read_text_file(std::string(ARCJET_SOURCE_DIR) + "/src/kernels/xe/mtp/xe_mtp_dispatch.h");
  ASSERT_TRUE(!mtp_cl.empty() && !disp_cpp.empty() && !disp_h.empty());

  const std::vector<std::string> macro_kernels = parse_sg8_macro_expanded_kernels(mtp_cl);
  for (const char* dead : kDeleted16) {
    ASSERT_TRUE(!contains_identifier_token(mtp_cl, dead));
    ASSERT_TRUE(!contains_identifier_token(disp_cpp, dead));
    ASSERT_TRUE(!contains_identifier_token(disp_h, dead));
    for (const std::string& mk : macro_kernels) {
      ASSERT_TRUE(mk != dead);
    }
  }

  // Active non-W4 SG8 macro instantiations must stay intact (6 dtypes * 6 kernels = 36).
  ASSERT_EQ(macro_kernels.size(), 36u);
  for (const char* live_tag :
       {"fp16_xe", "w8_xe", "iq4_xs_xe", "q4_k_xe", "q5_k_xe", "q6_k_xe"}) {
    ASSERT_TRUE(std::find(macro_kernels.begin(), macro_kernels.end(),
                          std::string("mtp_eu_gate_up_swiglu_") + live_tag) !=
                macro_kernels.end());
    ASSERT_TRUE(std::find(macro_kernels.begin(), macro_kernels.end(),
                          std::string("mtp_hc_up_mix_collapse_") + live_tag) !=
                macro_kernels.end());
  }
  for (const char* live_w4 : {"mtp_small_m_matmul_w4_xe_m4_v18",
                              "mtp_small_m_matmul_w4_xe_v18",
                              "mtp_small_m_matmul_wide_w4_xe_v18",
                              "mtp_eu_gate_up_swiglu_w4_xe_v3",
                              "mtp_eu_down_w4_xe_v3",
                              "mtp_eu_gate_up_swiglu_w4_xe_v4",
                              "mtp_eu_down_w4_xe_v4",
                              "mtp_eu_gate_up_swiglu_w4_xe_v4_v18",
                              "mtp_eu_down_w4_xe_v4_v18"}) {
    ASSERT_TRUE(contains_identifier_token(mtp_cl, live_w4));
  }
}

// Ticket 14: W4_XE range + HC 8-kb fast paths (paired 256B block_read8 + us2/us8 scales),
// covering g32 + g128 (gs_shift 0/2), partial K, and has_zp=0/1. The reference below is the
// pre-T14 per-kb block_read4 formula; parity is asserted bitwise (same FP ops/order).
ARCJET_TEST(t14_w4_range_and_hc_fastpaths_parity) {
  using t48_gemv_emu::dot_nib8_u4;

  auto make_x = [](uint32_t K, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
    std::vector<float> x(K);
    for (auto& v : x) v = dist(rng);
    return x;
  };

  struct PackedW4 {
    std::vector<uint8_t> bytes;
    std::vector<float> deq;
  };
  auto make_w4 = [](uint32_t N, uint32_t K, uint32_t gs, bool has_zp, uint32_t seed) {
    const uint32_t ng = (K + gs - 1u) / gs;
    std::mt19937 rng(seed);
    std::vector<uint8_t> q4(static_cast<size_t>(N) * K);
    std::vector<uint16_t> sc(static_cast<size_t>(N) * ng);
    std::vector<uint16_t> zp(static_cast<size_t>(N) * ng);
    for (auto& v : q4) v = static_cast<uint8_t>(rng() & 0x0Fu);
    for (uint32_t r = 0; r < N; ++r) {
      for (uint32_t g = 0; g < ng; ++g) {
        const float fam = ((g & 1u) == 0u) ? 0.0025f : 0.012f;
        sc[static_cast<size_t>(r) * ng + g] =
            f32_to_fp16_host(fam * (1.0f + 0.25f * static_cast<float>(rng() % 4u)));
        zp[static_cast<size_t>(r) * ng + g] =
            f32_to_fp16_host(0.02f * (1.0f + 0.5f * static_cast<float>(rng() % 3u)));
      }
    }
    PackedW4 out;
    out.bytes.resize(arcjet::cpu::w4_xe_bytes(N, K, gs, has_zp));
    arcjet::cpu::pack_w4_xe(q4.data(), sc.data(), has_zp ? zp.data() : nullptr,
                            out.bytes.data(), N, K, gs);
    out.deq.resize(static_cast<size_t>(N) * K);
    const bool ok = arcjet::cpu::dequant_matrix(arcjet::ArcjetDType::W4_XE, out.bytes.data(),
                                                out.deq.data(), N, K, gs, has_zp);
    ASSERT_TRUE(ok);
    return out;
  };

  auto load_x4 = [](const std::vector<float>& x, uint32_t idx) {
    const uint32_t base = idx * 4u;
    return float4{x[base], x[base + 1u], x[base + 2u], x[base + 3u]};
  };

  auto ref_range = [&](const std::vector<uint8_t>& W, const std::vector<float>& x, uint32_t nb_cnt,
                       uint32_t nb, uint32_t lane, uint32_t K, uint32_t gs_shift, bool has_zp,
                       uint32_t kb_lo, uint32_t kb_hi) {
    const uint32_t gs = 32u << gs_shift;
    const uint32_t k_pad = (K + gs - 1u) & ~(gs - 1u);
    const uint32_t kb32 = k_pad >> 5;
    const uint32_t num_kg = kb32 >> gs_shift;
    const uint64_t p1_bytes = static_cast<uint64_t>(nb_cnt) * kb32 * 128ull;
    const uint64_t p2_bytes = static_cast<uint64_t>(nb_cnt) * num_kg * 16ull;
    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(W.data()) +
                         static_cast<uint64_t>(nb) * kb32 * 32ull;
    const uint16_t* p2 = reinterpret_cast<const uint16_t*>(W.data() + p1_bytes) +
                         static_cast<uint64_t>(nb) * num_kg * 8ull + lane;
    const uint16_t* p3 = reinterpret_cast<const uint16_t*>(W.data() + p1_bytes + p2_bytes) +
                         static_cast<uint64_t>(nb) * num_kg * 8ull + lane;
    const uint32_t full_kb32 = K >> 5;
    const uint32_t kb_fast_end = std::min(kb_hi, full_kb32);
    float acc = 0.0f;
    auto load4 = [&](uint32_t kb, uint32_t w[4]) {
      for (uint32_t s = 0; s < 4u; ++s) {
        w[s] = p1[static_cast<uint64_t>(kb) * 32ull + s * 8ull + lane];
      }
    };
    for (uint32_t kb = kb_lo; kb < kb_fast_end; ++kb) {
      const float sc = fp16_to_f32_host(p2[(kb >> gs_shift) * 8u]);
      const float zp = has_zp ? fp16_to_f32_host(p3[(kb >> gs_shift) * 8u]) : 0.0f;
      uint32_t w[4];
      load4(kb, w);
      const uint32_t k4 = kb << 3;
      float4 xsum{0.0f, 0.0f, 0.0f, 0.0f};
      float qx = 0.0f;
      for (uint32_t u = 0; u < 4u; ++u) {
        const float4 xa = load_x4(x, k4 + u * 2u);
        const float4 xb = load_x4(x, k4 + u * 2u + 1u);
        xsum.x = xsum.x + (xa.x + xb.x);
        xsum.y = xsum.y + (xa.y + xb.y);
        xsum.z = xsum.z + (xa.z + xb.z);
        xsum.w = xsum.w + (xa.w + xb.w);
        qx = qx + dot_nib8_u4(w[u], xa, xb);
      }
      const float sx = (xsum.x + xsum.y) + (xsum.z + xsum.w);
      if (has_zp) {
        acc = std::fma(sc, qx, std::fma(-zp, sx, acc));
      } else {
        acc = std::fma(sc, std::fma(-8.0f, sx, qx), acc);
      }
    }
    if (kb_hi > full_kb32 && full_kb32 >= kb_lo) {
      const uint32_t kb = full_kb32;
      const uint32_t kg8 = (kb >> gs_shift) * 8u;
      const float sc = fp16_to_f32_host(p2[kg8]);
      const float zp = has_zp ? fp16_to_f32_host(p3[kg8]) : 0.0f;
      uint32_t w[4];
      load4(kb, w);
      float qx = 0.0f;
      float sx = 0.0f;
      for (uint32_t u = 0u; u < 4u; ++u) {
        const uint32_t k0 = kb * 32u + u * 8u;
        for (uint32_t nib = 0u; nib < 8u; ++nib) {
          if (k0 + nib < K) {
            const float xv = x[k0 + nib];
            qx = std::fma(static_cast<float>((w[u] >> (nib * 4u)) & 0xFu), xv, qx);
            sx += xv;
          }
        }
      }
      if (has_zp) {
        acc = std::fma(sc, qx, std::fma(-zp, sx, acc));
      } else {
        acc = std::fma(sc, std::fma(-8.0f, sx, qx), acc);
      }
    }
    return acc;
  };

  auto call_range = [&](bool use_hc, const PackedW4& P, const std::vector<float>& x, uint32_t N,
                        uint32_t K, uint32_t gs, bool has_zp, uint32_t nb, uint32_t lane,
                        uint32_t kb_lo, uint32_t kb_hi) {
    const uint32_t nb_cnt = (N + 7u) >> 3;
    const uint32_t gs_shift = (gs <= 32u) ? 0u : ((gs == 64u) ? 1u : 2u);
    cl_cpu::tl_wg = nb;
    cl_cpu::tl_lane = lane;
    t48_gemv_emu::tl_wg_y = 0u;
    t48_gemv_emu::tl_local_size = 256u;
    t48_gemv_emu::tl_sg_size = 8u;
    t48_gemv_emu::tl_global_id_0 = nb * 8u + lane;
    const float got =
        use_hc ? t48_gemv_emu::sg8_hc_range_any(P.bytes.data(), x.data(), 4u, nb_cnt, nb, lane, K,
                                                gs_shift, has_zp ? 1u : 0u, kb_lo, kb_hi)
               : t48_gemv_emu::sg8_range_w4(P.bytes.data(), x.data(), nb_cnt, nb, lane, K,
                                            gs_shift, has_zp ? 1u : 0u, kb_lo, kb_hi);
    const float exp = ref_range(P.bytes, x, nb_cnt, nb, lane, K, gs_shift, has_zp, kb_lo, kb_hi);
    ASSERT_TRUE(std::memcmp(&got, &exp, sizeof(float)) == 0);
    return got;
  };

  auto check_ranges = [&](uint32_t N, uint32_t K, uint32_t gs, bool has_zp, uint32_t seed,
                          const std::vector<std::pair<uint32_t, uint32_t>>& ranges) {
    const PackedW4 P = make_w4(N, K, gs, has_zp, seed);
    const std::vector<float> x = make_x(K, seed + 7u);
    const uint32_t nb_cnt = (N + 7u) >> 3;
    for (uint32_t nb = 0; nb < nb_cnt; ++nb) {
      for (uint32_t lane = 0; lane < 8u; ++lane) {
        for (const auto& rg : ranges) {
          call_range(false, P, x, N, K, gs, has_zp, nb, lane, rg.first, rg.second);
          call_range(true, P, x, N, K, gs, has_zp, nb, lane, rg.first, rg.second);
        }
      }
    }
    // Full-range matvec sanity vs CPU dequantized reference.
    const uint32_t active_kb = (K + 31u) >> 5;
    std::vector<float> y(N, 0.0f);
    for (uint32_t nb = 0; nb < nb_cnt; ++nb) {
      for (uint32_t lane = 0; lane < 8u; ++lane) {
        const float v = call_range(false, P, x, N, K, gs, has_zp, nb, lane, 0u, active_kb);
        if (nb * 8u + lane < N) y[nb * 8u + lane] = v;
      }
    }
    double dot_ab = 0.0, na = 0.0, nb2 = 0.0;
    for (uint32_t r = 0; r < N; ++r) {
      float ref = 0.0f;
      for (uint32_t k = 0; k < K; ++k) ref += P.deq[static_cast<size_t>(r) * K + k] * x[k];
      dot_ab += static_cast<double>(y[r]) * ref;
      na += static_cast<double>(y[r]) * y[r];
      nb2 += static_cast<double>(ref) * ref;
    }
    const double cos = dot_ab / (std::sqrt(na) * std::sqrt(nb2));
    ASSERT_TRUE(cos >= 0.9999);
  };

  const std::vector<std::pair<uint32_t, uint32_t>> ranges_256 = {
      {0u, 8u}, {2u, 8u}, {0u, 5u}, {3u, 7u}, {4u, 8u}};
  // g32 + g128, no-zp + has_zp; every 8-kb range also exercises sg8_hc_range_any.
  check_ranges(64u, 256u, 32u, false, 14001u, ranges_256);
  check_ranges(64u, 256u, 128u, false, 14002u, ranges_256);
  check_ranges(64u, 256u, 32u, true, 14003u, ranges_256);
  check_ranges(64u, 256u, 128u, true, 14004u, ranges_256);
  // Real HC chunk shape: K=8192, kb chunks at nonzero offsets.
  check_ranges(24u, 8192u, 32u, false, 14005u, {{0u, 8u}, {8u, 16u}, {120u, 128u}});
  check_ranges(24u, 8192u, 128u, false, 14006u, {{0u, 8u}, {8u, 16u}});
  check_ranges(24u, 8192u, 32u, true, 14007u, {{8u, 16u}});
  // Partial K: K % 32 != 0 (tail kb) and K % 128 != 0 (tail group).
  check_ranges(24u, 100u, 32u, false, 14008u, {{0u, 4u}, {0u, 3u}, {1u, 4u}});
  check_ranges(24u, 260u, 32u, false, 14009u, {{0u, 9u}, {0u, 8u}, {8u, 9u}});
  check_ranges(24u, 300u, 128u, false, 14010u, {{0u, 10u}, {0u, 8u}, {4u, 9u}});
  check_ranges(24u, 100u, 32u, true, 14011u, {{0u, 4u}, {1u, 4u}});
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
