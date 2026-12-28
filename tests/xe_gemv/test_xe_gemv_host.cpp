#include "test_harness.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

#include "arcjet/cpu_ops.h"
#include "arcjet/format.h"
#include "arcjet/repack_xe.h"
#include "arcjet/xe_dispatch.h"
#include "xe_mtp_dispatch.h"
#include "xe_token_select.h"
#include "ze_arena.h"

#include "cl_cpu_shim.h"

namespace t38_dn_emu {

inline std::atomic<uint64_t> g_state_float_reads{0};
inline std::atomic<uint64_t> g_state_float_writes{0};
inline thread_local uint tl_wg_y = 0;

inline uint get_group_id(int dim) {
  return (dim == 1) ? tl_wg_y : cl_cpu::tl_wg;
}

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
#include "dn_recurrent_tracked.inc"
#if defined(__clang__)
#pragma clang diagnostic pop
#endif

}  // namespace t38_dn_emu

namespace t38_mtp_emu {

using uchar = uint8_t;
using ushort = uint16_t;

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
// Ticket 11 (v15): counts every sub-group weight-stream block_read call so the host test can
// prove M=5 is streamed ONCE with V3 m_chunk=5 vs twice with the legacy m_chunk=4 4+1 split.
inline std::atomic<uint64_t> g_weight_stream_reads{0};
inline thread_local uint tl_wg_y = 0;
inline thread_local uint tl_local_size = 64;

inline uint get_group_id(int dim) noexcept {
  return (dim == 1) ? tl_wg_y : cl_cpu::tl_wg;
}
inline uint get_local_id(int) noexcept { return cl_cpu::tl_lane; }
inline uint get_local_size(int) noexcept { return tl_local_size; }
inline uint get_sub_group_id() noexcept { return cl_cpu::tl_lane >> 3; }
inline uint get_sub_group_local_id() noexcept { return cl_cpu::tl_lane & 7u; }
inline void barrier(int) { cl_cpu::g_barrier->wait(); }

inline uint min(uint a, uint b) noexcept { return (a < b) ? a : b; }

inline uint atomic_inc(uint* p) noexcept {
  return std::atomic_ref<uint>(*p).fetch_add(1u, std::memory_order_relaxed);
}

inline float4 operator+(float4 a, float4 b) noexcept {
  return {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w};
}

inline float dot(float4 a, float4 b) noexcept {
  return (a.x * b.x + a.y * b.y) + (a.z * b.z + a.w * b.w);
}

inline float4 vload4(ulong off, const float* p) noexcept {
  const float* q = p + off * 4ul;
  return {q[0], q[1], q[2], q[3]};
}

inline float mtp_sigmoid(float x) noexcept { return 1.0f / (1.0f + std::exp(-x)); }
inline float mtp_silu(float x) noexcept { return x * mtp_sigmoid(x); }
inline float mtp_sum_f4(float4 v) noexcept { return (v.x + v.y) + (v.z + v.w); }

inline float u16_to_f32(ushort h) noexcept {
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

inline void unpack_nib8_u4(uint wu, float4* qe, float4* qo) noexcept {
  qe->x = static_cast<float>(wu & 0xFu);
  qe->y = static_cast<float>((wu >> 8) & 0xFu);
  qe->z = static_cast<float>((wu >> 16) & 0xFu);
  qe->w = static_cast<float>((wu >> 24) & 0xFu);
  qo->x = static_cast<float>((wu >> 4) & 0xFu);
  qo->y = static_cast<float>((wu >> 12) & 0xFu);
  qo->z = static_cast<float>((wu >> 20) & 0xFu);
  qo->w = static_cast<float>((wu >> 28) & 0xFu);
}

inline ushort2 intel_sub_group_block_read_us2(const ushort* p) noexcept {
  g_weight_stream_reads.fetch_add(1, std::memory_order_relaxed);
  const uint l = get_sub_group_local_id();
  return {p[0u * 8u + l], p[1u * 8u + l]};
}

inline uint4 intel_sub_group_block_read4(const uint* p) noexcept {
  g_weight_stream_reads.fetch_add(1, std::memory_order_relaxed);
  const uint l = get_sub_group_local_id();
  return {p[0u * 8u + l], p[1u * 8u + l], p[2u * 8u + l], p[3u * 8u + l]};
}

inline uint8 intel_sub_group_block_read8(const uint* p) noexcept {
  g_weight_stream_reads.fetch_add(1, std::memory_order_relaxed);
  const uint l = get_sub_group_local_id();
  return {p[0u * 8u + l], p[1u * 8u + l], p[2u * 8u + l], p[3u * 8u + l],
          p[4u * 8u + l], p[5u * 8u + l], p[6u * 8u + l], p[7u * 8u + l]};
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

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-pragmas"
#endif
#include "mtp_v3_tracked.inc"
#if defined(__clang__)
#pragma clang diagnostic pop
#endif

}  // namespace t38_mtp_emu

ARCJET_TEST(xe_gemv_null_exec_rejected) {
  arcjet::xe::XeExecContext empty_exec{};
  auto r = arcjet::xe::gemv::init(empty_exec);
  ASSERT_TRUE(!r.ok());

  arcjet::xe::QuantMatrixView view{};
  auto r2 = arcjet::xe::gemv::matvec_f32(empty_exec, view, nullptr, nullptr);
  ASSERT_TRUE(!r2.ok());

  auto r3 = arcjet::xe::gemv::moe_swiglu_decode(empty_exec, view, view, view, nullptr, nullptr, 8,
                                                nullptr, nullptr, nullptr, nullptr, nullptr);
  ASSERT_TRUE(!r3.ok());
}

ARCJET_TEST(xe_token_select_host_contract) {
  using namespace arcjet::xe::gemv;
  ASSERT_EQ(sizeof(TokenSelectGreedyResult), size_t(8));
  ASSERT_EQ(sizeof(TokenSelectCandidate), size_t(8));
  ASSERT_EQ(sizeof(TokenSelectTopKHeader), size_t(16));
  ASSERT_EQ(token_select_topk_copy_bytes(20u), size_t(176));
  ASSERT_EQ(token_select_topk_copy_bytes(40u), size_t(336));
  ASSERT_EQ(token_select_topk_copy_bytes(256u), size_t(2064));
  ASSERT_EQ(token_select_topk_copy_bytes(512u), size_t(2064));

  arcjet::xe::XeExecContext empty_exec{};
  TokenSelectScratch scratch{};
  ASSERT_TRUE(!token_select_init(empty_exec).ok());
  ASSERT_TRUE(!token_select_alloc_scratch(nullptr, scratch).ok());
  ASSERT_TRUE(!token_select_argmax(empty_exec, nullptr, 0u, scratch).ok());
  ASSERT_TRUE(!token_select_topk(empty_exec, nullptr, 0u, 40u, scratch).ok());
  ASSERT_TRUE(!token_select_topk(empty_exec, nullptr, 248320u, 0u, scratch).ok());
  ASSERT_TRUE(!token_select_topk(empty_exec, nullptr, 248320u, 257u, scratch).ok());
  token_select_free_scratch(nullptr, scratch);
}

ARCJET_TEST(xe_gemv_layout_byte_sizes) {
  // Verify exact Qwen4-35B-A3B decode matrix byte footprints (ADR-0002).
  ASSERT_EQ(arcjet::cpu::w8_xe_bytes(2048, 2048, 32), 4456448ULL);
  ASSERT_EQ(arcjet::cpu::w4_xe_bytes(2048, 2048, 32, false), 2359296ULL);
  ASSERT_EQ(arcjet::cpu::iq4_xs_xe_bytes(2048, 2048), 2260992ULL);
  ASSERT_EQ(arcjet::cpu::q4_k_xe_bytes(2048, 2048), 2424832ULL);
  ASSERT_EQ(arcjet::cpu::q5_k_xe_bytes(2048, 2048), 2949120ULL);
  ASSERT_EQ(arcjet::cpu::q6_k_xe_bytes(2048, 2048), 3440640ULL);
  ASSERT_EQ(arcjet::cpu::fp16_xe_bytes(2048, 2048), 8388608ULL);
}

ARCJET_TEST(t38_ze_arena_hugepage_telemetry_and_skip_zero_contract) {
  using namespace arcjet::runtime;
  ZeArenaAllocator alloc;
  ASSERT_EQ(alloc.total_device_bytes(), 0ULL);
  ASSERT_EQ(alloc.total_shmem_huge_bytes(), 0ULL);
  ASSERT_TRUE(std::fabs(alloc.hugepage_coverage_ratio() - 0.0) <= 1e-12);

  // Both zero_fill=true (default) and zero_fill=false are accepted by signature and fail cleanly
  // when ZeContext is uninitialized / GPU backend is disabled on macOS host builds.
  ASSERT_TRUE(!alloc.alloc_device_arena(kGpuPageSize2M).ok());
  ASSERT_TRUE(!alloc.alloc_device_arena(kGpuPageSize2M, /*zero_fill=*/false).ok());
  ASSERT_TRUE(!alloc.alloc_device_arena(kGpuPageSize2M, /*zero_fill=*/true).ok());

  // >= 2 MiB requests query >= 2 MiB page granularity and round up cleanly within ADR-0002's 2 GiB cap.
  ASSERT_EQ(alloc.query_largest_device_page_size(2100000ULL), kGpuPageSize2M);
  ASSERT_EQ(round_up_arena_size_for_page(2100000ULL, kGpuPageSize2M), 2ULL * kGpuPageSize2M);
  ASSERT_EQ(round_up_arena_size_for_page(arcjet::kArcjetMaxArenaBytes - 1ULL, kGpuPageSize2M),
            arcjet::kArcjetMaxArenaBytes);

  // Verify exact hugepage_coverage_ratio math across empty, fragmented (Deploy #9 ~20.6%), full, and noisy-host cases.
  std::vector<ArenaPageInfo> arenas;
  ASSERT_TRUE(std::fabs(compute_hugepage_coverage_ratio(arenas) - 0.0) <= 1e-12);

  ArenaPageInfo a0{};
  a0.mapped_bytes = 4ULL * 1024 * 1024 * 1024;
  a0.shmem_huge_delta_bytes = 4ULL * 1024 * 1024 * 1024;
  ArenaPageInfo a1{};
  a1.mapped_bytes = 16ULL * 1024 * 1024 * 1024;
  a1.shmem_huge_delta_bytes = 0ULL;
  arenas.push_back(a0);
  arenas.push_back(a1);
  ASSERT_TRUE(std::fabs(compute_hugepage_coverage_ratio(arenas) - 0.20) <= 1e-12);

  arenas[1].shmem_huge_delta_bytes = 16ULL * 1024 * 1024 * 1024;
  ASSERT_TRUE(std::fabs(compute_hugepage_coverage_ratio(arenas) - 1.0) <= 1e-12);

  // Concurrent unrelated host ShmemHugePages growth clamps ratio cleanly to 1.0.
  arenas[1].shmem_huge_delta_bytes = 17ULL * 1024 * 1024 * 1024;
  ASSERT_TRUE(std::fabs(compute_hugepage_coverage_ratio(arenas) - 1.0) <= 1e-12);
}

ARCJET_TEST(t38_ocloc_internal_options_and_gemv_l3_bypass) {
  namespace fs = std::filesystem;
  const fs::path tmp_dir =
      fs::temp_directory_path() / ("arcjet_t38_ocloc_test_" + std::to_string(::getpid()));
  fs::remove_all(tmp_dir);
  fs::create_directories(tmp_dir);

  struct Cleanup {
    fs::path p;
    ~Cleanup() {
      std::error_code ec;
      fs::remove_all(p, ec);
    }
  } cleanup{tmp_dir};

  // Fake ocloc records each argv token wrapped in [token] on one line per invocation and creates <output>.bin.
  const fs::path fake_ocloc = tmp_dir / "fake_ocloc.sh";
  const fs::path argv_log = tmp_dir / "ocloc_argv.log";
  {
    std::ofstream ofs(fake_ocloc);
    ofs << "#!/usr/bin/env bash\n"
        << "set -euo pipefail\n"
        << "line=\"\"\n"
        << "out_prefix=\"\"\n"
        << "prev=\"\"\n"
        << "for arg in \"$@\"; do\n"
        << "  line+=\"[${arg}]\"\n"
        << "  if [[ \"${prev}\" == \"-output\" ]]; then out_prefix=\"${arg}\"; fi\n"
        << "  prev=\"${arg}\"\n"
        << "done\n"
        << "printf '%s\\n' \"${line}\" >> \"" << argv_log.string() << "\"\n"
        << "printf 'BIN' > \"${out_prefix}.bin\"\n";
  }
  fs::permissions(fake_ocloc,
                  fs::perms::owner_read | fs::perms::owner_write | fs::perms::owner_exec,
                  fs::perm_options::replace);

  {
    std::ofstream cl1(tmp_dir / "k_with.cl");
    cl1 << "__kernel void k1(__global float* p) { p[0] = 1.0f; }\n";
    std::ofstream cl2(tmp_dir / "k_without.cl");
    cl2 << "__kernel void k2(__global float* p) { p[0] = 2.0f; }\n";
    std::ofstream cl3(tmp_dir / "k_pre_igc.cl");
    cl3 << "__kernel void k3(__global float* p) { p[0] = 3.0f; }\n";
  }

  // Exercise the real cmake/ArcjetOcloc.cmake function with STREAM_BYPASS_L2 + INTERNAL_OPTIONS,
  // without STREAM_BYPASS_L2, and with pre-existing LscLoadCacheControlOverride=5 (no duplicate -igc_opts).
  {
    std::ofstream cm(tmp_dir / "CMakeLists.txt");
    cm << "cmake_minimum_required(VERSION 3.20)\n"
       << "project(t38_ocloc_check LANGUAGES NONE)\n"
       << "set(ARCJET_ENABLE_GPU ON)\n"
       << "set(ARCJET_OCLOC_EXECUTABLE \"" << fake_ocloc.string() << "\")\n"
       << "set(ARCJET_OCLOC_DEVICE \"arl-h\")\n"
       << "include(\"" << ARCJET_SOURCE_DIR << "/cmake/ArcjetOcloc.cmake\")\n"
       << "arcjet_compile_cl_aot(\n"
       << "  TARGET aot_with_internal\n"
       << "  OPTIONS \"-cl-mad-enable\"\n"
       << "  STREAM_BYPASS_L2 ON\n"
       << "  INTERNAL_OPTIONS \"-cl-store-cache-default=2\"\n"
       << "  SOURCES \"${CMAKE_CURRENT_SOURCE_DIR}/k_with.cl\"\n"
       << ")\n"
       << "arcjet_compile_cl_aot(\n"
       << "  TARGET aot_without_internal\n"
       << "  OPTIONS \"-cl-mad-enable\"\n"
       << "  SOURCES \"${CMAKE_CURRENT_SOURCE_DIR}/k_without.cl\"\n"
       << ")\n"
       << "arcjet_compile_cl_aot(\n"
       << "  TARGET aot_pre_igc\n"
       << "  OPTIONS \"-cl-mad-enable -igc_opts 'LscLoadCacheControlOverride=5'\"\n"
       << "  STREAM_BYPASS_L2 ON\n"
       << "  SOURCES \"${CMAKE_CURRENT_SOURCE_DIR}/k_pre_igc.cl\"\n"
       << ")\n";
  }

  const fs::path bdir = tmp_dir / "build";
  const std::string cfg_cmd = std::string("\"") + ARCJET_CMAKE_COMMAND + "\" -S \"" +
                              tmp_dir.string() + "\" -B \"" + bdir.string() + "\" >/dev/null 2>&1";
  const std::string bld_cmd =
      std::string("\"") + ARCJET_CMAKE_COMMAND + "\" --build \"" + bdir.string() + "\" >/dev/null 2>&1";
  ASSERT_EQ(std::system(cfg_cmd.c_str()), 0);
  ASSERT_EQ(std::system(bld_cmd.c_str()), 0);

  std::ifstream ifs(argv_log);
  ASSERT_TRUE(ifs.is_open());
  std::string line;
  std::string with_line, without_line, pre_igc_line;
  while (std::getline(ifs, line)) {
    if (line.find("k_with.cl") != std::string::npos) with_line = line;
    if (line.find("k_without.cl") != std::string::npos) without_line = line;
    if (line.find("k_pre_igc.cl") != std::string::npos) pre_igc_line = line;
  }
  ASSERT_TRUE(!with_line.empty());
  ASSERT_TRUE(!without_line.empty());
  ASSERT_TRUE(!pre_igc_line.empty());
  // STREAM_BYPASS_L2 ON injects -igc_opts 'LscLoadCacheControlOverride=5' inside -options,
  // while INTERNAL_OPTIONS keeps exact single-token quoting for -cl-store-cache-default=2:
  ASSERT_TRUE(with_line.find("[-options][-cl-std=CL3.0 -cl-mad-enable -igc_opts 'LscLoadCacheControlOverride=5']") !=
              std::string::npos);
  ASSERT_TRUE(with_line.find("[-internal_options][-cl-store-cache-default=2]") !=
              std::string::npos);
  // Target without STREAM_BYPASS_L2 or INTERNAL_OPTIONS must NOT pass either:
  ASSERT_TRUE(without_line.find("LscLoadCacheControlOverride") == std::string::npos);
  ASSERT_TRUE(without_line.find("-internal_options") == std::string::npos);
  // Duplicate -igc_opts guard: pre-existing LscLoadCacheControlOverride=5 is NOT duplicated,
  // and conflicting -igc_opts fails CMake configure cleanly:
  {
    const size_t first_igc = pre_igc_line.find("-igc_opts");
    ASSERT_TRUE(first_igc != std::string::npos);
    ASSERT_TRUE(pre_igc_line.find("-igc_opts", first_igc + 9u) == std::string::npos);

    const fs::path conflict_dir = tmp_dir / "conflict_src";
    const fs::path conflict_bdir = tmp_dir / "conflict_build";
    fs::create_directories(conflict_dir);
    {
      std::ofstream clc(conflict_dir / "k_conflict.cl");
      clc << "__kernel void kc(__global float* p) { p[0] = 0.0f; }\n";
      std::ofstream cmc(conflict_dir / "CMakeLists.txt");
      cmc << "cmake_minimum_required(VERSION 3.20)\n"
          << "project(conflict_ocloc LANGUAGES NONE)\n"
          << "set(ARCJET_ENABLE_GPU ON)\n"
          << "set(ARCJET_OCLOC_EXECUTABLE \"" << fake_ocloc.string() << "\")\n"
          << "set(ARCJET_OCLOC_DEVICE \"arl-h\")\n"
          << "include(\"" << ARCJET_SOURCE_DIR << "/cmake/ArcjetOcloc.cmake\")\n"
          << "arcjet_compile_cl_aot(\n"
          << "  TARGET aot_conflict\n"
          << "  OPTIONS \"-igc_opts 'SomeOtherOption=1'\"\n"
          << "  STREAM_BYPASS_L2 ON\n"
          << "  SOURCES \"${CMAKE_CURRENT_SOURCE_DIR}/k_conflict.cl\"\n"
          << ")\n";
    }
    const std::string bad_cfg = std::string("\"") + ARCJET_CMAKE_COMMAND + "\" -S \"" +
                                conflict_dir.string() + "\" -B \"" + conflict_bdir.string() +
                                "\" >/dev/null 2>&1";
    ASSERT_TRUE(std::system(bad_cfg.c_str()) != 0);
  }

  // Also verify src/kernels/xe/gemv/CMakeLists.txt wires STREAM_BYPASS_L2 ON ONLY on streaming
  // LSC_LDCC_L1C_L3C-instrumented targets (xe_gemv_aot + xe_screened_lm_head_aot, NOT
  // xe_gemv_naive_aot or xe_token_select_aot) and has zero dead -cl-load-cache-default=5.
  {
    std::ifstream gcm(std::string(ARCJET_SOURCE_DIR) + "/src/kernels/xe/gemv/CMakeLists.txt");
    ASSERT_TRUE(gcm.is_open());
    std::ostringstream ss;
    ss << gcm.rdbuf();
    const std::string txt = ss.str();
    ASSERT_TRUE(txt.find("TARGET xe_gemv_naive_aot") != std::string::npos);
    const size_t bp1 = txt.find("STREAM_BYPASS_L2 ON");
    ASSERT_TRUE(bp1 != std::string::npos);
    const size_t bp2 = txt.find("STREAM_BYPASS_L2 ON", bp1 + 19u);
    ASSERT_TRUE(bp2 != std::string::npos);
    ASSERT_TRUE(txt.find("STREAM_BYPASS_L2 ON", bp2 + 19u) == std::string::npos);
    ASSERT_TRUE(txt.find("INTERNAL_OPTIONS \"-cl-store-cache-default=2\"") != std::string::npos);
    ASSERT_TRUE(txt.find("-cl-load-cache-default=5") == std::string::npos);
  }
  {
    std::ifstream gcl(std::string(ARCJET_SOURCE_DIR) + "/src/kernels/xe/gemv/xe_gemv_opt.cl");
    ASSERT_TRUE(gcl.is_open());
    std::ostringstream ss;
    ss << gcl.rdbuf();
    const std::string cl_txt = ss.str();
    ASSERT_TRUE(cl_txt.find("__builtin_IB_lsc_load_global_uint4") != std::string::npos);
    ASSERT_TRUE(cl_txt.find("LSC_LDCC_L1C_L3C") != std::string::npos);
  }
}

namespace {

// Independent 0-ULP IEEE-754 binary32 sequential FMA reference matching deltanet_tape.cl
void cpu_deltanet_f4_exact_ref(const float* q,
                               const float* k,
                               const float* v,
                               const float* gd,
                               const float* beta,
                               float* state,
                               float* out,
                               uint32_t T,
                               uint32_t HK,
                               uint32_t DK,
                               uint32_t HV,
                               uint32_t DV) {
  const uint32_t k_dim = HK * DK;
  const uint32_t v_dim = HV * DV;
  const float scale = 1.0f / std::sqrt(static_cast<float>(DV));
  for (uint32_t hv = 0; hv < HV; ++hv) {
    const uint32_t hk = hv % HK;
    float* S = state + static_cast<size_t>(hv) * DK * DV;
    for (uint32_t t = 0; t < T; ++t) {
      const float* qh = q + static_cast<size_t>(t) * k_dim + hk * DK;
      const float* kh = k + static_cast<size_t>(t) * k_dim + hk * DK;
      const float decay = std::exp(gd[static_cast<size_t>(t) * HV + hv]);
      const float b_val = beta[static_cast<size_t>(t) * HV + hv];
      for (uint32_t dv = 0; dv < DV; ++dv) {
        const float v_val = v[static_cast<size_t>(t) * v_dim + hv * DV + dv];
        float sk_raw = 0.0f;
        for (uint32_t dk = 0; dk < DK; ++dk) {
          sk_raw = std::fma(S[static_cast<size_t>(dk) * DV + dv], kh[dk], sk_raw);
        }
        const float delta = (v_val - sk_raw * decay) * b_val;
        float sq = 0.0f;
        for (uint32_t dk = 0; dk < DK; ++dk) {
          const float sv = std::fma(kh[dk], delta, S[static_cast<size_t>(dk) * DV + dv] * decay);
          S[static_cast<size_t>(dk) * DV + dv] = sv;
          sq = std::fma(sv, qh[dk], sq);
        }
        out[static_cast<size_t>(t) * v_dim + hv * DV + dv] = sq * scale;
      }
    }
  }
}

}  // namespace

ARCJET_TEST(t38_deltanet_recurrent_single_dram_read_and_zero_ulp) {
  std::mt19937 rng(38001u);
  auto make_vec = [&](size_t n, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v) x = dist(rng);
    return v;
  };

  // 1. Production DK=128 path across T=1 (solo decode) and T=4 (MTP verify/replay),
  //    for both DV=128 (2 tiles/head) and DV=64 (1 tile/head):
  //    T=1 uses the single-DRAM-read resident-S fast path (1 read + 1 write of S); T>1 uses the
  //    v1.1 multi-pass float4 loop (v15 T02: faster at M=4 verify than the scalarized resident-S
  //    path, which stays decode-only), i.e. 2 reads + 1 write of S per token. 0 ULP diff for all T.
  for (uint32_t DV : {128u, 64u}) {
    constexpr uint32_t HK = 2u, DK = 128u, HV = 4u;
    const uint32_t wgs = HV * ((DV / 4u) >> 4);
    const size_t state_floats = static_cast<size_t>(HV) * DK * DV;
    for (uint32_t T : {1u, 4u}) {
      const auto q = make_vec(static_cast<size_t>(T) * HK * DK, -0.4f, 0.4f);
      const auto k = make_vec(static_cast<size_t>(T) * HK * DK, -0.4f, 0.4f);
      const auto v = make_vec(static_cast<size_t>(T) * HV * DV, -0.8f, 0.8f);
      const auto gd = make_vec(static_cast<size_t>(T) * HV, -0.7f, -0.02f);
      const auto beta = make_vec(static_cast<size_t>(T) * HV, 0.05f, 0.95f);
      const auto s0 = make_vec(state_floats, -0.6f, 0.6f);

      std::vector<float> s_ref = s0;
      std::vector<float> out_ref(static_cast<size_t>(T) * HV * DV, 0.0f);
      cpu_deltanet_f4_exact_ref(q.data(), k.data(), v.data(), gd.data(), beta.data(), s_ref.data(),
                                out_ref.data(), T, HK, DK, HV, DV);

      std::vector<float> s_ker = s0;
      std::vector<float> out_ker(static_cast<size_t>(T) * HV * DV, 0.0f);
      t38_dn_emu::g_state_float_reads.store(0, std::memory_order_relaxed);
      t38_dn_emu::g_state_float_writes.store(0, std::memory_order_relaxed);

      cl_cpu::launch_work_groups(wgs, 16u, [&] {
        t38_dn_emu::deltanet_recurrent_f4_kernel(
            q.data(), k.data(), reinterpret_cast<const float4*>(v.data()), gd.data(), beta.data(),
            t38_dn_emu::TrackedFloat4Ptr(reinterpret_cast<float4*>(s_ker.data())),
            reinterpret_cast<float4*>(out_ker.data()), T, HK, DK, HV, DV / 4u);
      });

      // Exact 0-ULP bitwise parity:
      ASSERT_EQ(std::memcmp(out_ker.data(), out_ref.data(), out_ref.size() * sizeof(float)), 0);
      ASSERT_EQ(std::memcmp(s_ker.data(), s_ref.data(), s_ref.size() * sizeof(float)), 0);

      // v15 T02: T=1 fast path = 1 read + 1 write of S; T>1 multi-pass float4 loop = 2 reads +
      // 1 write of S per token.
      const uint64_t exp_reads = (T == 1u)
                                     ? static_cast<uint64_t>(state_floats)
                                     : static_cast<uint64_t>(2u * T) * state_floats;
      const uint64_t exp_writes = static_cast<uint64_t>(T) * state_floats;
      ASSERT_EQ(t38_dn_emu::g_state_float_reads.load(), exp_reads);
      ASSERT_EQ(t38_dn_emu::g_state_float_writes.load(), exp_writes);
    }
  }

  // 2. Batched kernel (M=3 independent sequences, DK=128, DV=128):
  //    MUST read each sequence's S ONCE and write ONCE, with 0-ULP bitwise parity!
  {
    constexpr uint32_t M = 3u, HK = 2u, DK = 128u, HV = 4u, DV = 128u;
    const uint32_t wgs_x = HV * ((DV / 4u) >> 4);
    const size_t state_floats = static_cast<size_t>(HV) * DK * DV;
    const auto q = make_vec(static_cast<size_t>(M) * HK * DK, -0.4f, 0.4f);
    const auto k = make_vec(static_cast<size_t>(M) * HK * DK, -0.4f, 0.4f);
    const auto v = make_vec(static_cast<size_t>(M) * HV * DV, -0.8f, 0.8f);
    const auto gd = make_vec(static_cast<size_t>(M) * HV, -0.7f, -0.02f);
    const auto beta = make_vec(static_cast<size_t>(M) * HV, 0.05f, 0.95f);

    std::vector<float> s_ref[4], s_ker[4];
    for (uint32_t r = 0; r < 4u; ++r) {
      s_ref[r] = make_vec(state_floats, -0.5f, 0.5f);
      s_ker[r] = s_ref[r];
    }
    std::vector<float> out_ref(static_cast<size_t>(M) * HV * DV, 0.0f);
    for (uint32_t r = 0; r < M; ++r) {
      cpu_deltanet_f4_exact_ref(q.data() + r * HK * DK, k.data() + r * HK * DK,
                                v.data() + r * HV * DV, gd.data() + r * HV, beta.data() + r * HV,
                                s_ref[r].data(), out_ref.data() + r * HV * DV, 1u, HK, DK, HV, DV);
    }

    std::vector<float> out_ker(static_cast<size_t>(M) * HV * DV, 0.0f);
    t38_dn_emu::g_state_float_reads.store(0, std::memory_order_relaxed);
    t38_dn_emu::g_state_float_writes.store(0, std::memory_order_relaxed);

    for (uint32_t row = 0; row < M; ++row) {
      cl_cpu::launch_work_groups(wgs_x, 16u, [&] {
        t38_dn_emu::tl_wg_y = row;
        t38_dn_emu::deltanet_recurrent_batched_f4_kernel(
            q.data(), k.data(), reinterpret_cast<const float4*>(v.data()), gd.data(), beta.data(),
            t38_dn_emu::TrackedFloat4Ptr(reinterpret_cast<float4*>(s_ker[0].data())),
            t38_dn_emu::TrackedFloat4Ptr(reinterpret_cast<float4*>(s_ker[1].data())),
            t38_dn_emu::TrackedFloat4Ptr(reinterpret_cast<float4*>(s_ker[2].data())),
            t38_dn_emu::TrackedFloat4Ptr(reinterpret_cast<float4*>(s_ker[3].data())),
            reinterpret_cast<float4*>(out_ker.data()), M, HK, DK, HV, DV / 4u);
      });
    }

    ASSERT_EQ(std::memcmp(out_ker.data(), out_ref.data(), out_ref.size() * sizeof(float)), 0);
    for (uint32_t r = 0; r < M; ++r) {
      ASSERT_EQ(std::memcmp(s_ker[r].data(), s_ref[r].data(), state_floats * sizeof(float)), 0);
    }
    // Unused state3 untouched when M=3:
    ASSERT_EQ(std::memcmp(s_ker[3].data(), s_ref[3].data(), state_floats * sizeof(float)), 0);
    ASSERT_EQ(t38_dn_emu::g_state_float_reads.load(), static_cast<uint64_t>(M * state_floats));
    ASSERT_EQ(t38_dn_emu::g_state_float_writes.load(), static_cast<uint64_t>(M * state_floats));
  }
}

ARCJET_TEST(t38_moe_eu_v3_env_toggle_contract) {
  const char* orig = std::getenv("ARCJET_T38_MOE_EU_V3");
  const bool had_orig = (orig != nullptr);
  const std::string saved = orig ? orig : "";

  unsetenv("ARCJET_T38_MOE_EU_V3");
  ASSERT_TRUE(arcjet::xe::mtp::moe_eu_v3_enabled());

  setenv("ARCJET_T38_MOE_EU_V3", "", 1);
  ASSERT_TRUE(arcjet::xe::mtp::moe_eu_v3_enabled());

  for (const char* on_val : {"1", "true", "TRUE", "True", "on", "ON", "On"}) {
    setenv("ARCJET_T38_MOE_EU_V3", on_val, 1);
    ASSERT_TRUE(arcjet::xe::mtp::moe_eu_v3_enabled());
  }

  for (const char* off_val : {"0", "false", "FALSE", "False", "off", "OFF", "Off"}) {
    setenv("ARCJET_T38_MOE_EU_V3", off_val, 1);
    ASSERT_TRUE(!arcjet::xe::mtp::moe_eu_v3_enabled());
  }

  // Unrecognized value defaults to enabled (true) and warns once:
  setenv("ARCJET_T38_MOE_EU_V3", "invalid_toggle_value", 1);
  ASSERT_TRUE(arcjet::xe::mtp::moe_eu_v3_enabled());

  if (had_orig) {
    setenv("ARCJET_T38_MOE_EU_V3", saved.c_str(), 1);
  } else {
    unsetenv("ARCJET_T38_MOE_EU_V3");
  }
}

ARCJET_TEST(t38_parallel_mtp_expert_union_build_deterministic) {
  auto check_case = [](const std::vector<uint32_t>& eids, uint32_t M, uint32_t top_k,
                       uint32_t num_experts) {
    const uint32_t total_pairs = M * top_k;
    ASSERT_EQ(eids.size(), static_cast<size_t>(total_pairs));

    // Exact sequential ascending-expert / ascending-pair reference:
    std::vector<uint32_t> ref_counts(num_experts, 0u);
    for (uint32_t p = 0; p < total_pairs; ++p) {
      if (eids[p] < num_experts) ++ref_counts[eids[p]];
    }
    std::vector<uint32_t> ref_ue(total_pairs, 0xDEADu);
    std::vector<uint32_t> ref_off(total_pairs, 0xDEADu);
    std::vector<uint32_t> ref_cnt(total_pairs, 0xDEADu);
    std::vector<uint32_t> ref_cursors(num_experts, 0u);
    uint32_t ref_u = 0u;
    uint32_t off = 0u;
    for (uint32_t e = 0; e < num_experts; ++e) {
      if (ref_counts[e] > 0u) {
        ref_ue[ref_u] = e;
        ref_off[ref_u] = off;
        ref_cnt[ref_u] = ref_counts[e];
        ref_cursors[e] = off;
        off += ref_counts[e];
        ++ref_u;
      }
    }
    std::vector<uint32_t> ref_tok(total_pairs, 0xDEADu);
    std::vector<uint32_t> ref_inv(total_pairs, 0xDEADu);
    for (uint32_t p = 0; p < total_pairs; ++p) {
      ref_inv[p] = 0xFFFFFFFFu;
      const uint32_t e = eids[p];
      if (e < num_experts) {
        const uint32_t pos = ref_cursors[e]++;
        ref_tok[pos] = p / top_k;
        ref_inv[p] = pos;
      }
    }

    // Run 256-thread parallel kernel:
    std::vector<uint32_t> ue(total_pairs, 0xDEADu);
    std::vector<uint32_t> uoff(total_pairs, 0xDEADu);
    std::vector<uint32_t> ucnt(total_pairs, 0xDEADu);
    std::vector<uint32_t> utok(total_pairs, 0xDEADu);
    std::vector<uint32_t> uinv(total_pairs, 0xDEADu);
    uint32_t num_u = 0xDEADu;

    cl_cpu::launch_work_groups(1u, 256u, [&] {
      t38_mtp_emu::tl_local_size = 256u;
      t38_mtp_emu::mtp_expert_union_build_kernel(eids.data(), M, top_k, num_experts, ue.data(),
                                                 uoff.data(), ucnt.data(), utok.data(), uinv.data(),
                                                 &num_u);
    });

    ASSERT_EQ(num_u, ref_u);
    for (uint32_t u = 0; u < ref_u; ++u) {
      ASSERT_EQ(ue[u], ref_ue[u]);
      ASSERT_EQ(uoff[u], ref_off[u]);
      ASSERT_EQ(ucnt[u], ref_cnt[u]);
    }
    for (uint32_t pos = 0; pos < off; ++pos) {
      ASSERT_EQ(utok[pos], ref_tok[pos]);
    }
    for (uint32_t p = 0; p < total_pairs; ++p) {
      ASSERT_EQ(uinv[p], ref_inv[p]);
    }
  };

  std::mt19937 rng(38042u);
  for (uint32_t num_experts : {16u, 256u, 512u}) {
    for (uint32_t M : {1u, 2u, 4u, 5u, 9u, 25u, 40u}) {
      constexpr uint32_t top_k = 8u;
      std::vector<uint32_t> eids(M * top_k);
      for (uint32_t p = 0; p < M * top_k; ++p) {
        if (p % 7u == 0u) {
          eids[p] = num_experts - 1u;  // highest valid expert (511 when E=512)
        } else if (p % 13u == 0u) {
          eids[p] = num_experts + 5u;  // out-of-range sentinel guard
        } else {
          eids[p] = rng() % num_experts;
        }
      }
      check_case(eids, M, top_k, num_experts);
    }
  }

  // Degenerate all-shared single expert + all out-of-range cases:
  check_case(std::vector<uint32_t>(32u, 7u), 4u, 8u, 256u);
  check_case(std::vector<uint32_t>(32u, 999u), 4u, 8u, 256u);
}

ARCJET_TEST(t38_mtp_eu_v3_single_pass_256b_cl_emu_parity) {
  struct Case {
    uint32_t E;
    uint32_t D;
    uint32_t INTER;
    uint32_t TOP_K;
    uint32_t M;
    uint16_t gs;
    bool has_zp;
  };
  const Case cases[] = {
      {16u, 2048u, 512u, 8u, 1u, 32u, false},
      {16u, 2048u, 512u, 8u, 2u, 32u, false},
      {16u, 2048u, 512u, 8u, 4u, 32u, false},
      {16u, 2048u, 512u, 8u, 5u, 32u, false},
      {16u, 256u, 256u, 4u, 5u, 32u, false},
      {16u, 256u, 256u, 4u, 9u, 32u, false},
      {16u, 256u, 256u, 4u, 4u, 128u, false},
      {16u, 256u, 256u, 4u, 5u, 128u, false},
      {16u, 256u, 256u, 4u, 4u, 32u, true},
      {16u, 96u, 96u, 4u, 2u, 32u, false},
      {16u, 300u, 100u, 4u, 3u, 32u, false},
      {16u, 302u, 102u, 4u, 3u, 32u, false},
      {16u, 520u, 256u, 4u, 2u, 32u, false},
      // Ticket 12 (v15): g128 cases exercising the dedicated V3 _g128 kernels, including
      // odd active_kb tile tail (D=160 -> active_kb=5 -> pair_end=4 + one tail block) and
      // partial final 32-block (D=300, INTER=128).
      {16u, 160u, 128u, 4u, 5u, 128u, false},
      {16u, 300u, 128u, 4u, 3u, 128u, false},
  };

  auto gs_to_shift = [](uint16_t gs) -> uint32_t {
    const uint32_t eff = (gs == 0u) ? 32u : static_cast<uint32_t>(gs);
    if (eff <= 32u) return 0u;
    uint32_t shift = 0u;
    uint32_t v = eff >> 5;
    while (v > 1u) {
      v >>= 1;
      ++shift;
    }
    return shift;
  };

  for (const auto& tc : cases) {
    std::mt19937 rng(38300u + tc.D * 5u + tc.M * 17u + tc.gs + (tc.has_zp ? 77u : 0u));
    auto rand_vec = [&](size_t n, float scale) {
      std::uniform_real_distribution<float> dist(-scale, scale);
      std::vector<float> v(n);
      for (auto& x : v) x = dist(rng);
      return v;
    };

    const auto w_gate_src = rand_vec(static_cast<size_t>(tc.E) * tc.INTER * tc.D, 0.20f);
    const auto w_up_src = rand_vec(static_cast<size_t>(tc.E) * tc.INTER * tc.D, 0.20f);
    const auto w_down_src = rand_vec(static_cast<size_t>(tc.E) * tc.D * tc.INTER, 0.20f);
    const auto x_host = rand_vec(static_cast<size_t>(tc.M) * tc.D, 0.40f);

    auto pack_exps = [&](const std::vector<float>& src, uint32_t N, uint32_t K,
                         std::vector<uint8_t>& packed_out, std::vector<float>& deq_out,
                         uint64_t& stride_out) {
      deq_out.resize(static_cast<size_t>(tc.E) * N * K);
      packed_out.clear();
      for (uint32_t e = 0; e < tc.E; ++e) {
        std::vector<uint8_t> pe;
        ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(
                        arcjet::ArcjetDType::W4_XE, tc.gs, N, K,
                        src.data() + static_cast<size_t>(e) * N * K, pe)
                        .ok());
        if (tc.has_zp) {
          const size_t nb_cnt = (N + 7u) / 8u;
          const size_t k_pad = (K + tc.gs - 1u) & ~(static_cast<size_t>(tc.gs) - 1u);
          const size_t num_kg = k_pad / tc.gs;
          const size_t p3_bytes = nb_cnt * num_kg * 16u;
          const size_t old_sz = pe.size();
          pe.resize(old_sz + p3_bytes);
          auto* zp16 = reinterpret_cast<uint16_t*>(pe.data() + old_sz);
          for (size_t i = 0; i < p3_bytes / sizeof(uint16_t); ++i) {
            zp16[i] = 0x2800u;  // FP16 0.03125
          }
        }
        ASSERT_TRUE(arcjet::cpu::dequant_matrix(
            arcjet::ArcjetDType::W4_XE, pe.data(),
            deq_out.data() + static_cast<size_t>(e) * N * K, N, K, tc.gs, tc.has_zp));
        if (e == 0) stride_out = pe.size();
        packed_out.insert(packed_out.end(), pe.begin(), pe.end());
      }
    };

    std::vector<uint8_t> wg_bytes, wu_bytes, wd_bytes;
    std::vector<float> wg_deq, wu_deq, wd_deq;
    uint64_t wg_stride = 0, wu_stride = 0, wd_stride = 0;
    pack_exps(w_gate_src, tc.INTER, tc.D, wg_bytes, wg_deq, wg_stride);
    pack_exps(w_up_src, tc.INTER, tc.D, wu_bytes, wu_deq, wu_stride);
    pack_exps(w_down_src, tc.D, tc.INTER, wd_bytes, wd_deq, wd_stride);

    const uint32_t max_pairs = tc.M * tc.TOP_K;
    std::vector<uint32_t> eids(max_pairs);
    std::vector<float> ewts(max_pairs);
    for (uint32_t t = 0; t < tc.M; ++t) {
      float sum = 0.0f;
      for (uint32_t s = 0; s < tc.TOP_K; ++s) {
        if (s == 0u) eids[t * tc.TOP_K + s] = 1u;  // hot shared expert across all M tokens!
        else if (s == 1u) eids[t * tc.TOP_K + s] = (t / 2u) % tc.E;
        else eids[t * tc.TOP_K + s] = (2u + t * 3u + s) % tc.E;
        ewts[t * tc.TOP_K + s] = 0.1f * static_cast<float>(s + 1u + t);
        sum += ewts[t * tc.TOP_K + s];
      }
      for (uint32_t s = 0; s < tc.TOP_K; ++s) ewts[t * tc.TOP_K + s] /= sum;
    }

    std::vector<float> y_ref(static_cast<size_t>(tc.M) * tc.D, 0.0f);
    for (uint32_t t = 0; t < tc.M; ++t) {
      const float* xt = x_host.data() + static_cast<size_t>(t) * tc.D;
      for (uint32_t s = 0; s < tc.TOP_K; ++s) {
        const uint32_t e = eids[t * tc.TOP_K + s];
        const float w = ewts[t * tc.TOP_K + s];
        std::vector<float> g(tc.INTER), u(tc.INTER), mid(tc.INTER), out(tc.D);
        arcjet::cpu::gemv_f32_nt(xt, wg_deq.data() + static_cast<size_t>(e) * tc.INTER * tc.D,
                                 g.data(), tc.INTER, tc.D);
        arcjet::cpu::gemv_f32_nt(xt, wu_deq.data() + static_cast<size_t>(e) * tc.INTER * tc.D,
                                 u.data(), tc.INTER, tc.D);
        for (uint32_t i = 0; i < tc.INTER; ++i) {
          mid[i] = (g[i] / (1.0f + std::exp(-g[i]))) * u[i];
        }
        arcjet::cpu::gemv_f32_nt(mid.data(),
                                 wd_deq.data() + static_cast<size_t>(e) * tc.D * tc.INTER,
                                 out.data(), tc.D, tc.INTER);
        for (uint32_t d = 0; d < tc.D; ++d) y_ref[t * tc.D + d] += w * out[d];
      }
    }

    // Stage 1: Build unique expert union table
    std::vector<uint32_t> ue(max_pairs, 0u), uoff(max_pairs, 0u), ucnt(max_pairs, 0u);
    std::vector<uint32_t> utok(max_pairs, 0u), uinv(max_pairs, 0u);
    uint32_t num_u = 0u;
    cl_cpu::launch_work_groups(1u, 256u, [&] {
      t38_mtp_emu::tl_local_size = 256u;
      t38_mtp_emu::mtp_expert_union_build_kernel(eids.data(), tc.M, tc.TOP_K, tc.E, ue.data(),
                                                 uoff.data(), ucnt.data(), utok.data(), uinv.data(),
                                                 &num_u);
    });

    // Stage 2: V3 Fused Single-Pass 256B Gate+Up+SwiGLU (local_x = 64 = 8 SGs/WG)
    std::vector<float> mid_buf(static_cast<size_t>(max_pairs) * tc.INTER, -999.0f);
    t38_mtp_emu::g_mid_out_reads.store(0, std::memory_order_relaxed);
    t38_mtp_emu::g_mid_out_writes.store(0, std::memory_order_relaxed);
    const uint32_t gs_shift = gs_to_shift(tc.gs);
    const uint32_t zp_flag = tc.has_zp ? 1u : 0u;
    // Ticket 12 (v15): host dispatch routes W4_XE group_size>=64 (gs_shift != 0, no zp) to the
    // dedicated V3 _g128 entry points; g32 / has_zp stay on the shared g32 kernels.
    const bool use_g128 = (tc.gs == 128u) && !tc.has_zp;
    {
      const uint32_t nb_cnt = (tc.INTER + 7u) >> 3;
      const uint32_t active_kb = (tc.D + 31u) >> 5;
      const uint32_t k_par = (active_kb >= 4u) ? 2u : 1u;
      const uint32_t nb_per_wg = 8u / k_par;
      const uint32_t gx = (nb_cnt + nb_per_wg - 1u) / nb_per_wg;
      for (uint32_t u_idx = 0; u_idx < max_pairs; ++u_idx) {
        cl_cpu::launch_work_groups(gx, 64u, [&] {
          t38_mtp_emu::tl_local_size = 64u;
          t38_mtp_emu::tl_wg_y = u_idx;
          if (use_g128) {
            t38_mtp_emu::mtp_eu_gate_up_swiglu_w4_xe_v3_g128(
                wg_bytes.data(), wu_bytes.data(), gs_shift, zp_flag, wg_stride, wu_stride,
                ue.data(), uoff.data(), ucnt.data(), utok.data(), &num_u, x_host.data(),
                t38_mtp_emu::TrackedMidOutPtr(mid_buf.data()), tc.INTER, tc.D, k_par, 5u);
          } else {
            t38_mtp_emu::mtp_eu_gate_up_swiglu_w4_xe_v3(
                wg_bytes.data(), wu_bytes.data(), gs_shift, zp_flag, wg_stride, wu_stride,
                ue.data(), uoff.data(), ucnt.data(), utok.data(), &num_u, x_host.data(),
                t38_mtp_emu::TrackedMidOutPtr(mid_buf.data()), tc.INTER, tc.D, k_par, 5u);
          }
        });
      }
    }

    // Verify zero global RMW reads of mid_out and exact 1x write per active pair * INTER!
    ASSERT_EQ(t38_mtp_emu::g_mid_out_reads.load(), 0ULL);
    ASSERT_EQ(t38_mtp_emu::g_mid_out_writes.load(),
              static_cast<uint64_t>(max_pairs) * static_cast<uint64_t>(tc.INTER));

    // Stage 3: V3 256B Down projection (local_x = 64 = 8 SGs/WG)
    std::vector<float> exp_out(static_cast<size_t>(max_pairs) * tc.D, 0.0f);
    {
      const uint32_t nb_cnt = (tc.D + 7u) >> 3;
      const uint32_t active_kb = (tc.INTER + 31u) >> 5;
      const uint32_t k_par = (active_kb >= 4u) ? 2u : 1u;
      const uint32_t nb_per_wg = 8u / k_par;
      const uint32_t gx = (nb_cnt + nb_per_wg - 1u) / nb_per_wg;
      for (uint32_t u_idx = 0; u_idx < max_pairs; ++u_idx) {
        cl_cpu::launch_work_groups(gx, 64u, [&] {
          t38_mtp_emu::tl_local_size = 64u;
          t38_mtp_emu::tl_wg_y = u_idx;
          if (use_g128) {
            t38_mtp_emu::mtp_eu_down_w4_xe_v3_g128(
                wd_bytes.data(), gs_shift, zp_flag, wd_stride, ue.data(), uoff.data(),
                ucnt.data(), &num_u, mid_buf.data(), exp_out.data(), tc.D, tc.INTER, k_par, 5u);
          } else {
            t38_mtp_emu::mtp_eu_down_w4_xe_v3(
                wd_bytes.data(), gs_shift, zp_flag, wd_stride, ue.data(), uoff.data(),
                ucnt.data(), &num_u, mid_buf.data(), exp_out.data(), tc.D, tc.INTER, k_par, 5u);
          }
        });
      }
    }

    // Stage 4: Weighted reduction via inv_pair_pos
    std::vector<float> y_ker(static_cast<size_t>(tc.M) * tc.D, 0.0f);
    for (uint32_t t = 0; t < tc.M; ++t) {
      for (uint32_t s = 0; s < tc.TOP_K; ++s) {
        const uint32_t p = t * tc.TOP_K + s;
        const uint32_t pos = uinv[p];
        const float w = ewts[p];
        for (uint32_t d = 0; d < tc.D; ++d) {
          y_ker[t * tc.D + d] += w * exp_out[static_cast<size_t>(pos) * tc.D + d];
        }
      }
    }

    double max_err = 0.0;
    for (size_t i = 0; i < y_ref.size(); ++i) {
      max_err = std::max(max_err, static_cast<double>(std::fabs(y_ref[i] - y_ker[i])));
    }
    ASSERT_TRUE(max_err <= 2e-5);
  }
}

// Ticket 11 (v15): M=5 single-pass dispatch targets the V3 runtime-cnt kernel (V4 is BM<=4).
// Proves the V3 expert-union kernels read an expert's weights ONCE for all 5 rows with m_chunk=5,
// read them 2x with the legacy m_chunk=4 4+1 split, and produce bit-identical outputs for g32 and
// g128; also sanity-checks numerical parity for the g128 M=5 path.
ARCJET_TEST(t11_mtp_eu_v3_m5_single_pass_weight_reads) {
  constexpr uint32_t kD = 256;
  constexpr uint32_t kInter = 256;
  constexpr uint32_t kM = 5;

  std::mt19937 rng(11011u);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

  for (uint16_t gs : {32u, 128u}) {
    const uint32_t gs_shift = (gs == 32u) ? 0u : 2u;
    // Ticket 12 (v15): gs=128 routes to the dedicated V3 _g128 kernels, g32 keeps the shared
    // g32 kernels; both prove single-pass M=5 reads weights once and legacy 4+1 split reads 2x.
    const bool use_g128 = (gs == 128u);
    std::vector<float> wg_f32(kInter * kD), wu_f32(kInter * kD), wd_f32(kD * kInter);
    for (uint32_t r = 0; r < kInter; ++r) {
      for (uint32_t k = 0; k < kD; ++k) {
        const float mag = 0.1f + 0.45f * static_cast<float>(((k / 128u) + r) % 3u);
        wg_f32[r * kD + k] = dist(rng) * mag;
        wu_f32[r * kD + k] = dist(rng) * mag * 0.8f;
      }
    }
    for (uint32_t r = 0; r < kD; ++r) {
      for (uint32_t k = 0; k < kInter; ++k) {
        const float mag = 0.1f + 0.45f * static_cast<float>(((k / 128u) + r + 1u) % 3u);
        wd_f32[r * kInter + k] = dist(rng) * mag;
      }
    }
    auto pack = [&](const std::vector<float>& src, uint32_t N, uint32_t K,
                    std::vector<uint8_t>& packed, std::vector<float>& deq) {
      arcjet::pack::QuantizeOptions qopts;
      qopts.awq_mse = (gs == 128u);
      ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W4_XE, gs, N, K,
                                                   src.data(), packed, qopts)
                      .ok());
      deq.resize(static_cast<size_t>(N) * K);
      ASSERT_TRUE(arcjet::cpu::dequant_matrix(arcjet::ArcjetDType::W4_XE, packed.data(),
                                              deq.data(), N, K, gs, false));
    };
    std::vector<uint8_t> wg_p, wu_p, wd_p;
    std::vector<float> wg_d, wu_d, wd_d;
    pack(wg_f32, kInter, kD, wg_p, wg_d);
    pack(wu_f32, kInter, kD, wu_p, wu_d);
    pack(wd_f32, kD, kInter, wd_p, wd_d);

    std::vector<float> X(static_cast<size_t>(kM) * kD);
    for (auto& v : X) v = dist(rng);
    std::vector<float> mid(static_cast<size_t>(kM) * kInter, 0.0f);
    std::vector<float> exp_out(static_cast<size_t>(kM) * kD, 0.0f);

    // Reference for all 5 rows (single expert, no routing weights).
    std::vector<float> ref_mid(static_cast<size_t>(kM) * kInter, 0.0f);
    std::vector<float> ref_out(static_cast<size_t>(kM) * kD, 0.0f);
    for (uint32_t t = 0; t < kM; ++t) {
      for (uint32_t r = 0; r < kInter; ++r) {
        float g = 0.0f, u = 0.0f;
        for (uint32_t k = 0; k < kD; ++k) {
          g += wg_d[r * kD + k] * X[t * kD + k];
          u += wu_d[r * kD + k] * X[t * kD + k];
        }
        ref_mid[t * kInter + r] = (g / (1.0f + std::exp(-g))) * u;
      }
      for (uint32_t r = 0; r < kD; ++r) {
        float acc = 0.0f;
        for (uint32_t k = 0; k < kInter; ++k) acc += wd_d[r * kInter + k] * ref_mid[t * kInter + k];
        ref_out[t * kD + r] = acc;
      }
    }

    uint64_t reads_single = 0;
    std::vector<float> single_mid, single_exp;
    for (uint32_t chunk : {5u, 4u}) {
      std::vector<uint32_t> ue = {0u};
      std::vector<uint32_t> uoff = {0u};
      std::vector<uint32_t> ucnt = {kM};
      std::vector<uint32_t> sorted_tok = {0u, 1u, 2u, 3u, 4u};
      uint32_t num_u = 1u;
      std::fill(mid.begin(), mid.end(), 0.0f);
      std::fill(exp_out.begin(), exp_out.end(), 0.0f);
      t38_mtp_emu::g_weight_stream_reads.store(0);

      const uint32_t gu_nb_cnt = (kInter + 7u) >> 3;
      const uint32_t gu_gx = (gu_nb_cnt + 3u) / 4u;
      for (uint32_t u_idx = 0; u_idx < 1u; ++u_idx) {
        cl_cpu::launch_work_groups(gu_gx, 64u, [&] {
          t38_mtp_emu::tl_local_size = 64u;
          t38_mtp_emu::tl_wg_y = u_idx;
          if (use_g128) {
            t38_mtp_emu::mtp_eu_gate_up_swiglu_w4_xe_v3_g128(
                wg_p.data(), wu_p.data(), gs_shift, 0u, wg_p.size(), wu_p.size(), ue.data(),
                uoff.data(), ucnt.data(), sorted_tok.data(), &num_u, X.data(),
                t38_mtp_emu::TrackedMidOutPtr(mid.data()), kInter, kD, 2u, chunk);
          } else {
            t38_mtp_emu::mtp_eu_gate_up_swiglu_w4_xe_v3(
                wg_p.data(), wu_p.data(), gs_shift, 0u, wg_p.size(), wu_p.size(), ue.data(),
                uoff.data(), ucnt.data(), sorted_tok.data(), &num_u, X.data(),
                t38_mtp_emu::TrackedMidOutPtr(mid.data()), kInter, kD, 2u, chunk);
          }
        });
      }
      const uint32_t dn_nb_cnt = (kD + 7u) >> 3;
      const uint32_t dn_gx = (dn_nb_cnt + 3u) / 4u;
      for (uint32_t u_idx = 0; u_idx < 1u; ++u_idx) {
        cl_cpu::launch_work_groups(dn_gx, 64u, [&] {
          t38_mtp_emu::tl_local_size = 64u;
          t38_mtp_emu::tl_wg_y = u_idx;
          if (use_g128) {
            t38_mtp_emu::mtp_eu_down_w4_xe_v3_g128(
                wd_p.data(), gs_shift, 0u, wd_p.size(), ue.data(), uoff.data(), ucnt.data(),
                &num_u, mid.data(), exp_out.data(), kD, kInter, 2u, chunk);
          } else {
            t38_mtp_emu::mtp_eu_down_w4_xe_v3(
                wd_p.data(), gs_shift, 0u, wd_p.size(), ue.data(), uoff.data(), ucnt.data(),
                &num_u, mid.data(), exp_out.data(), kD, kInter, 2u, chunk);
          }
        });
      }
      const uint64_t reads = t38_mtp_emu::g_weight_stream_reads.load();
      if (chunk == 5u) {
        reads_single = reads;
        single_mid = mid;
        single_exp = exp_out;
      } else {
        // Legacy 4+1 split streams the expert weights twice and is bit-identical.
        ASSERT_EQ(reads, 2ull * reads_single);
        ASSERT_TRUE(mid == single_mid);
        ASSERT_TRUE(exp_out == single_exp);
      }
    }

    // M=5 single-pass must be identical to a single-row (M=1) weight pass: one stream, not 2x.
    {
      std::vector<uint32_t> ue = {0u};
      std::vector<uint32_t> uoff = {0u};
      std::vector<uint32_t> ucnt = {1u};
      std::vector<uint32_t> sorted_tok = {0u};
      uint32_t num_u = 1u;
      std::vector<float> mid1(kInter, 0.0f), out1(kD, 0.0f);
      t38_mtp_emu::g_weight_stream_reads.store(0);
      const uint32_t gu_gx = ((kInter + 7u) / 8u + 3u) / 4u;
      cl_cpu::launch_work_groups(gu_gx, 64u, [&] {
        t38_mtp_emu::tl_local_size = 64u;
        t38_mtp_emu::tl_wg_y = 0u;
        if (use_g128) {
          t38_mtp_emu::mtp_eu_gate_up_swiglu_w4_xe_v3_g128(
              wg_p.data(), wu_p.data(), gs_shift, 0u, wg_p.size(), wu_p.size(), ue.data(),
              uoff.data(), ucnt.data(), sorted_tok.data(), &num_u, X.data(),
              t38_mtp_emu::TrackedMidOutPtr(mid1.data()), kInter, kD, 2u, 5u);
        } else {
          t38_mtp_emu::mtp_eu_gate_up_swiglu_w4_xe_v3(
              wg_p.data(), wu_p.data(), gs_shift, 0u, wg_p.size(), wu_p.size(), ue.data(),
              uoff.data(), ucnt.data(), sorted_tok.data(), &num_u, X.data(),
              t38_mtp_emu::TrackedMidOutPtr(mid1.data()), kInter, kD, 2u, 5u);
        }
      });
      const uint32_t dn_gx = ((kD + 7u) / 8u + 3u) / 4u;
      cl_cpu::launch_work_groups(dn_gx, 64u, [&] {
        t38_mtp_emu::tl_local_size = 64u;
        t38_mtp_emu::tl_wg_y = 0u;
        if (use_g128) {
          t38_mtp_emu::mtp_eu_down_w4_xe_v3_g128(
              wd_p.data(), gs_shift, 0u, wd_p.size(), ue.data(), uoff.data(), ucnt.data(),
              &num_u, mid1.data(), out1.data(), kD, kInter, 2u, 5u);
        } else {
          t38_mtp_emu::mtp_eu_down_w4_xe_v3(
              wd_p.data(), gs_shift, 0u, wd_p.size(), ue.data(), uoff.data(), ucnt.data(),
              &num_u, mid1.data(), out1.data(), kD, kInter, 2u, 5u);
        }
      });
      ASSERT_EQ(t38_mtp_emu::g_weight_stream_reads.load(), reads_single);
    }

    float max_err = 0.0f;
    for (size_t i = 0; i < ref_out.size(); ++i) {
      max_err = std::max(max_err, std::fabs(single_exp[i] - ref_out[i]));
    }
    ASSERT_TRUE(max_err <= 2e-4f);
  }
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
