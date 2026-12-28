#include "test_harness.h"

#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <new>
#include <string>
#include <thread>
#include <vector>

#include "arena_keeper_client.h"
#include "hugepage.h"
#include "prerecorded_cmdlist.h"
#include "ze_arena.h"
#include "ze_context.h"
#include "ze_module.h"

#ifdef ARCJET_ENABLE_GPU
#include <level_zero/ze_api.h>
#endif

// ============================================================================
// Global heap-allocation counter for zero-allocation replay verification
// ============================================================================
namespace {

thread_local bool g_track_allocs = false;
thread_local uint64_t g_alloc_count = 0;

struct ScopedAllocGuard {
  ScopedAllocGuard() {
    g_alloc_count = 0;
    g_track_allocs = true;
  }
  ~ScopedAllocGuard() { g_track_allocs = false; }
  uint64_t count() const noexcept { return g_alloc_count; }
};

}  // namespace

void* operator new(std::size_t sz) {
  if (g_track_allocs) {
    ++g_alloc_count;
  }
  void* p = std::malloc(sz == 0 ? 1 : sz);
  if (!p) throw std::bad_alloc();
  return p;
}

void operator delete(void* p) noexcept {
  std::free(p);
}

void operator delete(void* p, std::size_t) noexcept {
  std::free(p);
}

void* operator new[](std::size_t sz) {
  if (g_track_allocs) {
    ++g_alloc_count;
  }
  void* p = std::malloc(sz == 0 ? 1 : sz);
  if (!p) throw std::bad_alloc();
  return p;
}

void operator delete[](void* p) noexcept {
  std::free(p);
}

void operator delete[](void* p, std::size_t) noexcept {
  std::free(p);
}

// ============================================================================
// 1. CPU & macOS-safe Tests: 2 MiB THP Hugepage Allocator, Uniform Struct,
//    and Zero-Heap-Allocation Guard
// ============================================================================

ARCJET_TEST(hugepage_allocator_2mib_alignment_and_rw) {
  using arcjet::runtime::HugepageBuffer;
  using arcjet::runtime::kHugepageSizeBytes;

  HugepageBuffer buf;
  ASSERT_TRUE(!buf.is_allocated());

  // Zero-byte request must fail cleanly.
  auto bad = buf.allocate(0, false);
  ASSERT_TRUE(!bad.ok());
  ASSERT_EQ(bad.error(), arcjet::ErrorCode::INVALID_ARGUMENT);

  // Small allocation rounds up to 2 MiB and is 2 MiB aligned.
  auto r = buf.allocate(1024ULL * 512ULL, false);
  ASSERT_TRUE(r.ok());
  ASSERT_TRUE(buf.is_allocated());
  ASSERT_EQ(buf.size(), 1024ULL * 512ULL);
  ASSERT_EQ(buf.capacity(), kHugepageSizeBytes);
  ASSERT_EQ(reinterpret_cast<uintptr_t>(buf.data()) % kHugepageSizeBytes, 0ULL);

  // Write and verify pattern across allocated region.
  auto* bytes = static_cast<uint8_t*>(buf.data());
  for (size_t i = 0; i < buf.size(); i += 4096) {
    bytes[i] = static_cast<uint8_t>((i / 4096) & 0xFFu);
  }
  for (size_t i = 0; i < buf.size(); i += 4096) {
    ASSERT_EQ(bytes[i], static_cast<uint8_t>((i / 4096) & 0xFFu));
  }

  // Move semantics transfer ownership cleanly.
  void* orig_ptr = buf.data();
  HugepageBuffer moved(std::move(buf));
  ASSERT_TRUE(!buf.is_allocated());
  ASSERT_TRUE(moved.is_allocated());
  ASSERT_EQ(moved.data(), orig_ptr);

  // Multi-hugepage allocation with best-effort mlock (must succeed even if RLIMIT_MEMLOCK denies mlock).
  HugepageBuffer big;
  r = big.allocate(3ULL * 1024 * 1024 + 123, /*try_mlock=*/true);
  ASSERT_TRUE(r.ok());
  ASSERT_EQ(big.capacity(), 4ULL * 1024 * 1024);
  ASSERT_EQ(reinterpret_cast<uintptr_t>(big.data()) % kHugepageSizeBytes, 0ULL);
  std::memset(big.data(), 0x5A, 4096);
  ASSERT_EQ(static_cast<uint8_t*>(big.data())[4095], static_cast<uint8_t>(0x5A));
  big.release();
  ASSERT_TRUE(!big.is_allocated());
}

ARCJET_TEST(decode_step_uniform_64b_layout) {
  using arcjet::runtime::DecodeStepUniform;
  ASSERT_EQ(sizeof(DecodeStepUniform), 64ULL);
  ASSERT_EQ(alignof(DecodeStepUniform), 64ULL);

  DecodeStepUniform u{};
  u.token_id = 11751u;
  u.seq_pos = 42u;
  u.kv_len = 43u;
  u.n_pool = 10u;
  u.engram_slot = 7u;
  u.step_seq = 1u;
  ASSERT_EQ(u.token_id, 11751u);
  ASSERT_EQ(u.seq_pos, 42u);
  ASSERT_EQ(u.kv_len, 43u);
  ASSERT_EQ(u.n_pool, 10u);
  ASSERT_EQ(u.engram_slot, 7u);
}

ARCJET_TEST(zero_heap_alloc_guard_selftest) {
  {
    ScopedAllocGuard guard;
    volatile uint32_t acc = 0;
    for (uint32_t i = 0; i < 100; ++i) acc += i;
    (void)acc;
    ASSERT_EQ(guard.count(), 0ULL);
  }
  {
    ScopedAllocGuard guard;
    std::vector<int> v;
    v.push_back(42);
    ASSERT_TRUE(guard.count() >= 1ULL);
  }
}

ARCJET_TEST(hugepage_telemetry_and_adr0003_headroom_guard) {
  using arcjet::runtime::HugepageBuffer;
  using arcjet::runtime::kHugepageSizeBytes;
  using arcjet::runtime::round_up_arena_size_for_page;
  using arcjet::runtime::validate_arena_request_bytes;
  using arcjet::runtime::validate_mem_headroom;

  // Verify ADR-0003 >= 6 GiB headroom guard rejects allocations breaching the floor.
  constexpr uint64_t kGiB = 1024ULL * 1024 * 1024;
  ASSERT_TRUE(validate_mem_headroom(10 * kGiB, 3 * kGiB, 6 * kGiB).ok());
  auto bad_hr = validate_mem_headroom(10 * kGiB, 5 * kGiB, 6 * kGiB);
  ASSERT_TRUE(!bad_hr.ok());
  ASSERT_EQ(bad_hr.error(), arcjet::ErrorCode::OUT_OF_MEMORY);

  // Verify ADR-0002 <= 2 GiB cap and page-size rounding never exceeds 2 GiB.
  ASSERT_EQ(round_up_arena_size_for_page(1949251584ULL, arcjet::runtime::kGpuPageSize2M),
            1950351360ULL);
  ASSERT_EQ(round_up_arena_size_for_page(arcjet::kArcjetMaxArenaBytes, arcjet::runtime::kGpuPageSize2M),
            arcjet::kArcjetMaxArenaBytes);
  ASSERT_TRUE(!validate_arena_request_bytes(arcjet::kArcjetMaxArenaBytes + 1ULL).ok());

  // HugepageBuffer reports a verified non-zero backing page size.
  HugepageBuffer buf;
  ASSERT_TRUE(buf.allocate(4ULL * 1024 * 1024, false).ok());
  std::memset(buf.data(), 0x3C, buf.size());
  ASSERT_TRUE(buf.page_size_bytes() >= 4096ULL);
  ASSERT_EQ(reinterpret_cast<uintptr_t>(buf.data()) % kHugepageSizeBytes, 0ULL);
}

ARCJET_TEST(moe_interleaved_cuts_expected_2mib_pages_touched) {
  using arcjet::runtime::StridedSliceRegion;
  using arcjet::runtime::estimate_expected_distinct_pages;
  using arcjet::runtime::kGpuPageSize2M;

  // Model W4_XE single layer: E=256, k=8 active, 576 KiB per expert per projection (gate, up, down)
  constexpr uint32_t kE = 256;
  constexpr uint32_t kActive = 8;
  constexpr uint64_t kExpBytes = 589824ULL;  // 576 KiB
  constexpr uint64_t kBase = 0x100000000ULL;

  // Separate layout: gate[256], up[256], down[256] each 144 MiB apart
  std::vector<StridedSliceRegion> separate = {
      {kBase, kExpBytes, kExpBytes},
      {kBase + kE * kExpBytes, kExpBytes, kExpBytes},
      {kBase + 2ULL * kE * kExpBytes, kExpBytes, kExpBytes},
  };
  const double sep_pages =
      estimate_expected_distinct_pages(separate, kE, kActive, kGpuPageSize2M);

  // Interleaved layout: [gate_e, up_e, down_e] contiguous, stride = 3 * 576 KiB = 1.6875 MiB
  constexpr uint64_t kJointStride = 3ULL * kExpBytes;
  std::vector<StridedSliceRegion> interleaved = {
      {kBase, kExpBytes, kJointStride},
      {kBase + kExpBytes, kExpBytes, kJointStride},
      {kBase + 2ULL * kExpBytes, kExpBytes, kJointStride},
  };
  const double int_pages =
      estimate_expected_distinct_pages(interleaved, kE, kActive, kGpuPageSize2M);

  // Separate touches ~26 2MiB pages/layer; interleaved must cut this by > 40% (~13-14 pages/layer)
  ASSERT_TRUE(sep_pages > 22.0);
  ASSERT_TRUE(int_pages < sep_pages * 0.60);
}

#ifdef ARCJET_ENABLE_GPU

// ============================================================================
// 2. GPU Tests on Intel Arc Xe:
//    - 64-step bit-exact replay parity (USM_Host uniform & Mutable CmdList)
//    - GpuHostEvent async overlap wait hook
//    - 400 dependent kernel dispatches <= 1.2 us/dispatch
//    - Zero heap allocations during replay
// ============================================================================

namespace {

arcjet::Result<void> launch_uniform_step(ze_command_list_handle_t cl,
                                         ze_kernel_handle_t kern,
                                         const arcjet::runtime::DecodeStepUniform* u_ptr,
                                         float* state_dev,
                                         float* out_dev,
                                         uint32_t count) {
  ze_result_t rc = zeKernelSetArgumentValue(kern, 0, sizeof(u_ptr), &u_ptr);
  if (rc != ZE_RESULT_SUCCESS) return arcjet::Result<void>::Err(arcjet::ErrorCode::GPU_ERROR, "arg0");
  rc = zeKernelSetArgumentValue(kern, 1, sizeof(state_dev), &state_dev);
  if (rc != ZE_RESULT_SUCCESS) return arcjet::Result<void>::Err(arcjet::ErrorCode::GPU_ERROR, "arg1");
  rc = zeKernelSetArgumentValue(kern, 2, sizeof(out_dev), &out_dev);
  if (rc != ZE_RESULT_SUCCESS) return arcjet::Result<void>::Err(arcjet::ErrorCode::GPU_ERROR, "arg2");
  rc = zeKernelSetArgumentValue(kern, 3, sizeof(count), &count);
  if (rc != ZE_RESULT_SUCCESS) return arcjet::Result<void>::Err(arcjet::ErrorCode::GPU_ERROR, "arg3");
  rc = zeKernelSetGroupSize(kern, 64u, 1u, 1u);
  if (rc != ZE_RESULT_SUCCESS) return arcjet::Result<void>::Err(arcjet::ErrorCode::GPU_ERROR, "gs");
  ze_group_count_t gc{(count + 63u) / 64u, 1u, 1u};
  rc = zeCommandListAppendLaunchKernel(cl, kern, &gc, nullptr, 0, nullptr);
  if (rc != ZE_RESULT_SUCCESS) return arcjet::Result<void>::Err(arcjet::ErrorCode::GPU_ERROR, "launch");
  return arcjet::Result<void>::Ok();
}

arcjet::Result<void> launch_scalar_step(ze_command_list_handle_t cl,
                                        ze_kernel_handle_t kern,
                                        uint32_t token_id,
                                        uint32_t seq_pos,
                                        float* state_dev,
                                        float* out_dev,
                                        uint32_t count) {
  ze_result_t rc = zeKernelSetArgumentValue(kern, 0, sizeof(token_id), &token_id);
  if (rc != ZE_RESULT_SUCCESS) return arcjet::Result<void>::Err(arcjet::ErrorCode::GPU_ERROR, "arg0");
  rc = zeKernelSetArgumentValue(kern, 1, sizeof(seq_pos), &seq_pos);
  if (rc != ZE_RESULT_SUCCESS) return arcjet::Result<void>::Err(arcjet::ErrorCode::GPU_ERROR, "arg1");
  rc = zeKernelSetArgumentValue(kern, 2, sizeof(state_dev), &state_dev);
  if (rc != ZE_RESULT_SUCCESS) return arcjet::Result<void>::Err(arcjet::ErrorCode::GPU_ERROR, "arg2");
  rc = zeKernelSetArgumentValue(kern, 3, sizeof(out_dev), &out_dev);
  if (rc != ZE_RESULT_SUCCESS) return arcjet::Result<void>::Err(arcjet::ErrorCode::GPU_ERROR, "arg3");
  rc = zeKernelSetArgumentValue(kern, 4, sizeof(count), &count);
  if (rc != ZE_RESULT_SUCCESS) return arcjet::Result<void>::Err(arcjet::ErrorCode::GPU_ERROR, "arg4");
  rc = zeKernelSetGroupSize(kern, 64u, 1u, 1u);
  if (rc != ZE_RESULT_SUCCESS) return arcjet::Result<void>::Err(arcjet::ErrorCode::GPU_ERROR, "gs");
  ze_group_count_t gc{(count + 63u) / 64u, 1u, 1u};
  rc = zeCommandListAppendLaunchKernel(cl, kern, &gc, nullptr, 0, nullptr);
  if (rc != ZE_RESULT_SUCCESS) return arcjet::Result<void>::Err(arcjet::ErrorCode::GPU_ERROR, "launch");
  return arcjet::Result<void>::Ok();
}

}  // namespace

ARCJET_TEST(gpu_prerecorded_uniform_64_steps_bitexact_and_zero_alloc) {
  arcjet::runtime::ZeContext ctx;
  ASSERT_TRUE(ctx.init().ok());
  arcjet::runtime::ZeModuleCache mods;
  ASSERT_TRUE(mods.init(&ctx, "arl-h").ok());
  ASSERT_TRUE(arcjet::runtime::init_cmdlist_kernels(&mods).ok());
  arcjet::runtime::ZeArenaAllocator alloc;
  ASSERT_TRUE(alloc.init(&ctx, 1ULL << 30).ok());

  constexpr uint32_t kN = 1024u;
  constexpr uint32_t kSteps = 64u;
  const size_t bytes = kN * sizeof(float);

  auto s_ref = alloc.alloc_device_arena(bytes);
  auto o_ref = alloc.alloc_device_arena(bytes);
  auto s_pre = alloc.alloc_device_arena(bytes);
  auto o_pre = alloc.alloc_device_arena(bytes);
  auto u_host = alloc.alloc_host_handoff(sizeof(arcjet::runtime::DecodeStepUniform));
  auto o_host = alloc.alloc_host_handoff(bytes);
  ASSERT_TRUE(s_ref.ok() && o_ref.ok() && s_pre.ok() && o_pre.ok() && u_host.ok() && o_host.ok());

  auto* uniform = static_cast<arcjet::runtime::DecodeStepUniform*>(u_host.value());
  *uniform = arcjet::runtime::DecodeStepUniform{};
  ASSERT_TRUE(alloc.zero_device(s_ref.value(), bytes).ok());
  ASSERT_TRUE(alloc.zero_device(s_pre.value(), bytes).ok());

  auto kres = mods.get_kernel("cmdlist_sync", "cmdlist_uniform_step_kernel");
  ASSERT_TRUE(kres.ok());
  ze_kernel_handle_t kern = kres.value();

  // Build single unmodified Pre-Recorded Command List (pure uniform replay, zero rebuild!)
  arcjet::runtime::PreRecordedCmdList pre;
  ASSERT_TRUE(pre.init(&ctx, /*request_mutable=*/false).ok());
  ASSERT_TRUE(launch_uniform_step(static_cast<ze_command_list_handle_t>(pre.raw_cmd_list()), kern,
                                  uniform, static_cast<float*>(s_pre.value()),
                                  static_cast<float*>(o_pre.value()), kN)
                  .ok());
  ASSERT_TRUE(pre.append_barrier().ok());
  ASSERT_TRUE(pre.append_memcpy(o_host.value(), o_pre.value(), bytes).ok());
  ASSERT_TRUE(pre.close().ok());

  std::vector<float> ref_out(kN);
  std::vector<float> pre_out(kN);

  for (uint32_t step = 0; step < kSteps; ++step) {
    uniform->token_id = 100u + step * 7u;
    uniform->seq_pos = step;
    uniform->kv_len = step + 1u;
    uniform->n_pool = (step + 1u) / 4u;
    uniform->engram_slot = step % 9u;
    uniform->step_seq = step + 1u;

    // 1. Fresh Regular Command List execution
    ASSERT_TRUE(ctx.reset_cmd_list().ok());
    ASSERT_TRUE(launch_uniform_step(ctx.ze_primary_cmd_list(), kern, uniform,
                                    static_cast<float*>(s_ref.value()),
                                    static_cast<float*>(o_ref.value()), kN)
                    .ok());
    ASSERT_TRUE(ctx.submit_and_sync().ok());
    ASSERT_TRUE(alloc.download_from_device(ref_out.data(), o_ref.value(), bytes).ok());

    // 2. Pre-recorded replay
    ASSERT_TRUE(pre.execute_sync().ok());
    std::memcpy(pre_out.data(), o_host.value(), bytes);

    // Bit-for-bit identical across all 64 consecutive steps!
    ASSERT_EQ(std::memcmp(ref_out.data(), pre_out.data(), bytes), 0);
  }

  // 3. Steady-state zero-heap-allocation verification across 32 consecutive replays
  {
    ScopedAllocGuard guard;
    for (uint32_t s = 0; s < 32u; ++s) {
      uniform->token_id = 500u + s;
      uniform->seq_pos = kSteps + s;
      uniform->kv_len = kSteps + s + 1u;
      uniform->n_pool = (kSteps + s + 1u) / 4u;
      uniform->engram_slot = (kSteps + s) % 9u;
      uniform->step_seq = kSteps + s + 1u;
      ASSERT_TRUE(pre.execute_sync().ok());
    }
    ASSERT_EQ(guard.count(), 0ULL);
  }
}

ARCJET_TEST(gpu_mutable_cmdlist_64_steps_bitexact_and_zero_alloc) {
  arcjet::runtime::ZeContext ctx;
  ASSERT_TRUE(ctx.init().ok());
  arcjet::runtime::ZeModuleCache mods;
  ASSERT_TRUE(mods.init(&ctx, "arl-h").ok());
  ASSERT_TRUE(arcjet::runtime::init_cmdlist_kernels(&mods).ok());
  arcjet::runtime::ZeArenaAllocator alloc;
  ASSERT_TRUE(alloc.init(&ctx, 1ULL << 30).ok());

  constexpr uint32_t kN = 1024u;
  constexpr uint32_t kSteps = 64u;
  const size_t bytes = kN * sizeof(float);

  auto s_ref = alloc.alloc_device_arena(bytes);
  auto o_ref = alloc.alloc_device_arena(bytes);
  auto s_mut = alloc.alloc_device_arena(bytes);
  auto o_mut = alloc.alloc_device_arena(bytes);
  auto o_host = alloc.alloc_host_handoff(bytes);
  ASSERT_TRUE(s_ref.ok() && o_ref.ok() && s_mut.ok() && o_mut.ok() && o_host.ok());

  ASSERT_TRUE(alloc.zero_device(s_ref.value(), bytes).ok());
  ASSERT_TRUE(alloc.zero_device(s_mut.value(), bytes).ok());

  auto kres = mods.get_kernel("cmdlist_sync", "cmdlist_scalar_step_kernel");
  ASSERT_TRUE(kres.ok());
  ze_kernel_handle_t kern = kres.value();

  arcjet::runtime::PreRecordedCmdList mut;
  ASSERT_TRUE(mut.init(&ctx, /*request_mutable=*/true).ok());
  ASSERT_TRUE(mut.is_mutable());

  uint32_t patched_tok = 0u;
  uint32_t patched_pos = 0u;
  mut.reserve_mutable_patches(2);

  auto id_res = mut.next_mutable_command_id();
  ASSERT_TRUE(id_res.ok());
  const uint64_t cmd_id = id_res.value();

  ASSERT_TRUE(launch_scalar_step(static_cast<ze_command_list_handle_t>(mut.raw_cmd_list()), kern,
                                 patched_tok, patched_pos, static_cast<float*>(s_mut.value()),
                                 static_cast<float*>(o_mut.value()), kN)
                  .ok());
  ASSERT_TRUE(mut.register_mutable_u32_arg(cmd_id, 0u, &patched_tok).ok());
  ASSERT_TRUE(mut.register_mutable_u32_arg(cmd_id, 1u, &patched_pos).ok());
  ASSERT_TRUE(mut.append_barrier().ok());
  ASSERT_TRUE(mut.append_memcpy(o_host.value(), o_mut.value(), bytes).ok());
  ASSERT_TRUE(mut.close().ok());

  std::vector<float> ref_out(kN);
  std::vector<float> mut_out(kN);

  for (uint32_t step = 0; step < kSteps; ++step) {
    const uint32_t tok = 300u + step * 13u;
    const uint32_t pos = step;

    // 1. Fresh Regular Command List execution
    ASSERT_TRUE(ctx.reset_cmd_list().ok());
    ASSERT_TRUE(launch_scalar_step(ctx.ze_primary_cmd_list(), kern, tok, pos,
                                   static_cast<float*>(s_ref.value()),
                                   static_cast<float*>(o_ref.value()), kN)
                    .ok());
    ASSERT_TRUE(ctx.submit_and_sync().ok());
    ASSERT_TRUE(alloc.download_from_device(ref_out.data(), o_ref.value(), bytes).ok());

    // 2. Mutable command list scalar patch + replay
    patched_tok = tok;
    patched_pos = pos;
    ASSERT_TRUE(mut.commit_mutable_updates().ok());
    ASSERT_TRUE(mut.execute_sync().ok());
    std::memcpy(mut_out.data(), o_host.value(), bytes);

    ASSERT_EQ(std::memcmp(ref_out.data(), mut_out.data(), bytes), 0);
  }

  // 3. Steady-state zero-heap-allocation verification across 32 consecutive mutable replays
  {
    ScopedAllocGuard guard;
    for (uint32_t s = 0; s < 32u; ++s) {
      patched_tok = 900u + s;
      patched_pos = kSteps + s;
      ASSERT_TRUE(mut.commit_mutable_updates().ok());
      ASSERT_TRUE(mut.execute_sync().ok());
    }
    ASSERT_EQ(guard.count(), 0ULL);
  }
}

// Ticket 32a probe: can a mutable command list re-point a kernel's BUFFER argument (not only a u32)?
// The answer decides how ticket 32b binds a conversation slot per step (patch vs per-slot graph
// sets). Unsupported is reported, not failed; a driver that accepts the update but replays the old
// pointer (or writes both buffers) IS a failure, because the engine would then corrupt a neighbour.
ARCJET_TEST(gpu_host_event_async_overlap_hook) {
  arcjet::runtime::ZeContext ctx;
  ASSERT_TRUE(ctx.init().ok());
  arcjet::runtime::ZeModuleCache mods;
  ASSERT_TRUE(mods.init(&ctx, "arl-h").ok());
  ASSERT_TRUE(arcjet::runtime::init_cmdlist_kernels(&mods).ok());
  arcjet::runtime::ZeArenaAllocator alloc;
  ASSERT_TRUE(alloc.init(&ctx, 1ULL << 30).ok());

  constexpr uint32_t kN = 256u;
  const size_t bytes = kN * sizeof(float);
  auto dev_buf = alloc.alloc_device_arena(bytes);
  auto host_in = alloc.alloc_host_handoff(bytes);
  auto host_out = alloc.alloc_host_handoff(bytes);
  ASSERT_TRUE(dev_buf.ok() && host_in.ok() && host_out.ok());

  arcjet::runtime::GpuHostEvent ev;
  ASSERT_TRUE(ev.init(&ctx).ok());

  auto kres = mods.get_kernel("cmdlist_sync", "cmdlist_add_one_kernel");
  ASSERT_TRUE(kres.ok());
  ze_kernel_handle_t kern = kres.value();

  arcjet::runtime::PreRecordedCmdList cl;
  ASSERT_TRUE(cl.init(&ctx, /*request_mutable=*/false).ok());
  // Wait on host-signaled event (simulating async CPU Engram prefetch completion),
  // then copy USM_Host -> USM_Device, run kernel (+1.0f), copy back -> USM_Host.
  ASSERT_TRUE(cl.append_wait_event(ev).ok());
  ASSERT_TRUE(cl.append_memcpy(dev_buf.value(), host_in.value(), bytes).ok());
  ASSERT_TRUE(cl.append_barrier().ok());

  float* dev_ptr = static_cast<float*>(dev_buf.value());
  uint32_t cnt = kN;
  ASSERT_EQ(zeKernelSetArgumentValue(kern, 0, sizeof(dev_ptr), &dev_ptr), ZE_RESULT_SUCCESS);
  ASSERT_EQ(zeKernelSetArgumentValue(kern, 1, sizeof(cnt), &cnt), ZE_RESULT_SUCCESS);
  ASSERT_EQ(zeKernelSetGroupSize(kern, 64u, 1u, 1u), ZE_RESULT_SUCCESS);
  ze_group_count_t gc{(kN + 63u) / 64u, 1u, 1u};
  ASSERT_EQ(zeCommandListAppendLaunchKernel(static_cast<ze_command_list_handle_t>(cl.raw_cmd_list()),
                                            kern, &gc, nullptr, 0, nullptr),
            ZE_RESULT_SUCCESS);
  ASSERT_TRUE(cl.append_barrier().ok());
  ASSERT_TRUE(cl.append_memcpy(host_out.value(), dev_buf.value(), bytes).ok());
  ASSERT_TRUE(cl.close().ok());

  auto* in_f = static_cast<float*>(host_in.value());
  auto* out_f = static_cast<float*>(host_out.value());

  for (uint32_t step = 0; step < 16u; ++step) {
    ASSERT_TRUE(ev.reset_from_host().ok());
    ASSERT_TRUE(cl.execute_async().ok());
    // Host populates USM_Host buffer while GPU is already submitted and waiting on event.
    for (uint32_t i = 0; i < kN; ++i) {
      in_f[i] = static_cast<float>(step * 10u + i);
    }
    ASSERT_TRUE(ev.signal_from_host().ok());
    ASSERT_TRUE(cl.wait_complete().ok());

    for (uint32_t i = 0; i < kN; ++i) {
      ASSERT_NEAR(out_f[i], static_cast<float>(step * 10u + i) + 1.0f, 1e-6);
    }
  }
}

ARCJET_TEST(gpu_400_dependent_dispatches_under_1p2_us) {
  arcjet::runtime::ZeContext ctx;
  ASSERT_TRUE(ctx.init().ok());
  arcjet::runtime::ZeModuleCache mods;
  ASSERT_TRUE(mods.init(&ctx, "arl-h").ok());
  ASSERT_TRUE(arcjet::runtime::init_cmdlist_kernels(&mods).ok());
  arcjet::runtime::ZeArenaAllocator alloc;
  ASSERT_TRUE(alloc.init(&ctx, 1ULL << 30).ok());

  auto dev_val = alloc.alloc_device_arena(256);
  ASSERT_TRUE(dev_val.ok());
  ASSERT_TRUE(alloc.zero_device(dev_val.value(), 256).ok());

  auto kres = mods.get_kernel("cmdlist_sync", "cmdlist_chain_inc_kernel");
  ASSERT_TRUE(kres.ok());
  ze_kernel_handle_t kern = kres.value();

  constexpr uint32_t kDispatches = 400u;
  arcjet::runtime::PreRecordedCmdList pre;
  ASSERT_TRUE(pre.init(&ctx, /*request_mutable=*/false).ok());
  auto* cl = static_cast<ze_command_list_handle_t>(pre.raw_cmd_list());
  uint32_t* val_ptr = static_cast<uint32_t*>(dev_val.value());

  ASSERT_EQ(zeKernelSetArgumentValue(kern, 0, sizeof(val_ptr), &val_ptr), ZE_RESULT_SUCCESS);
  ASSERT_EQ(zeKernelSetGroupSize(kern, 1u, 1u, 1u), ZE_RESULT_SUCCESS);
  ze_group_count_t gc{1u, 1u, 1u};
  for (uint32_t i = 0; i < kDispatches; ++i) {
    ASSERT_EQ(zeCommandListAppendLaunchKernel(cl, kern, &gc, nullptr, 0, nullptr), ZE_RESULT_SUCCESS);
    ASSERT_TRUE(pre.append_barrier().ok());
  }
  ASSERT_TRUE(pre.close().ok());

  // Warmup
  for (int w = 0; w < 5; ++w) {
    ASSERT_TRUE(pre.execute_sync().ok());
  }

  // Timed runs (25 iterations, take median)
  std::vector<double> times_us;
  times_us.reserve(25);
  {
    ScopedAllocGuard guard;
    for (int it = 0; it < 25; ++it) {
      const auto t0 = std::chrono::steady_clock::now();
      ASSERT_TRUE(pre.execute_sync().ok());
      const auto t1 = std::chrono::steady_clock::now();
      times_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    ASSERT_EQ(guard.count(), 0ULL);
  }
  std::sort(times_us.begin(), times_us.end());
  const double med_us = times_us[times_us.size() / 2];
  const double per_dispatch_us = med_us / static_cast<double>(kDispatches);

  uint32_t final_count = 0;
  ASSERT_TRUE(alloc.download_from_device(&final_count, dev_val.value(), sizeof(uint32_t)).ok());
  ASSERT_EQ(final_count, 30u * kDispatches);

  std::printf("[BENCH] PreRecordedCmdList 400 dependent dispatches: med=%.1f us (%.3f us/dispatch)\n",
              med_us, per_dispatch_us);
  ASSERT_TRUE(per_dispatch_us <= 1.2);
}

ARCJET_TEST(gpu_arena_hugepage_telemetry_and_residency) {
  arcjet::runtime::ZeContext ctx;
  ASSERT_TRUE(ctx.init().ok());
  arcjet::runtime::ZeArenaAllocator alloc;
  ASSERT_TRUE(alloc.init(&ctx, arcjet::runtime::kDefaultMinHostHeadroomBytes).ok());

  // 16 MiB + 12345 B non-2M-multiple request must round up to 18 MiB and report >= 2 MiB page size
  constexpr uint64_t kReq = 16ULL * 1024 * 1024 + 12345ULL;
  auto ares = alloc.alloc_device_arena(kReq);
  ASSERT_TRUE(ares.ok());
  void* ptr = ares.value();
  ASSERT_EQ(reinterpret_cast<uintptr_t>(ptr) % arcjet::runtime::kGpuPageSize2M, 0ULL);

  std::vector<uint8_t> ones(static_cast<size_t>(kReq), 0x5A);
  ASSERT_TRUE(alloc.upload_to_device(ptr, ones.data(), ones.size()).ok());
  alloc.record_arena_upload_complete(ptr);

  const auto* info = alloc.get_arena_info(ptr);
  ASSERT_TRUE(info != nullptr);
  ASSERT_EQ(info->requested_bytes, kReq);
  ASSERT_EQ(info->mapped_bytes, 18ULL * 1024 * 1024);
  ASSERT_TRUE(info->page_size_bytes >= arcjet::runtime::kGpuPageSize2M);
  ASSERT_TRUE(info->resident);

  std::printf("[GPU-ARENA] req=%llu mapped=%llu page_size=%llu KiB vmem=%d resident=%d shmem_huge_delta=%llu KiB\n",
              static_cast<unsigned long long>(info->requested_bytes),
              static_cast<unsigned long long>(info->mapped_bytes),
              static_cast<unsigned long long>(info->page_size_bytes / 1024ULL),
              info->used_virtual_mem ? 1 : 0, info->resident ? 1 : 0,
              static_cast<unsigned long long>(info->shmem_huge_delta_bytes / 1024ULL));

  alloc.free_device_arena(ptr);
  ASSERT_TRUE(alloc.get_arena_info(ptr) == nullptr);
}

// Ticket 32a driver probe. Runs LAST in this process: on Intel Arc Xe a pointer-argument update
// left the next test's steady replay allocating on the host (gpu_400_dependent_dispatches failed its
// zero-alloc guard after it). The engine never issues such an update.
ARCJET_TEST(zz_gpu_mutable_pointer_arg_probe_t32a) {
  arcjet::runtime::ZeContext ctx;
  ASSERT_TRUE(ctx.init().ok());
  arcjet::runtime::ZeModuleCache mods;
  ASSERT_TRUE(mods.init(&ctx, "arl-h").ok());
  ASSERT_TRUE(arcjet::runtime::init_cmdlist_kernels(&mods).ok());
  arcjet::runtime::ZeArenaAllocator alloc;
  ASSERT_TRUE(alloc.init(&ctx, 1ULL << 30).ok());

  constexpr uint32_t kN = 1024u;
  const size_t bytes = kN * sizeof(float);
  auto s_a = alloc.alloc_device_arena(bytes);
  auto s_b = alloc.alloc_device_arena(bytes);
  auto o_a = alloc.alloc_device_arena(bytes);
  auto o_b = alloc.alloc_device_arena(bytes);
  ASSERT_TRUE(s_a.ok() && s_b.ok() && o_a.ok() && o_b.ok());
  ASSERT_TRUE(alloc.zero_device(s_a.value(), bytes).ok());
  ASSERT_TRUE(alloc.zero_device(s_b.value(), bytes).ok());
  ASSERT_TRUE(alloc.zero_device(o_a.value(), bytes).ok());
  ASSERT_TRUE(alloc.zero_device(o_b.value(), bytes).ok());

  auto kres = mods.get_kernel("cmdlist_sync", "cmdlist_scalar_step_kernel");
  ASSERT_TRUE(kres.ok());
  ze_kernel_handle_t kern = kres.value();

  arcjet::runtime::PreRecordedCmdList mut;
  ASSERT_TRUE(mut.init(&ctx, /*request_mutable=*/true).ok());
  if (!mut.is_mutable()) {
    std::printf("T32A_POINTER_ARG_PATCH=unsupported (no mutable command list)\n");
    return;
  }
  auto id_res = mut.next_mutable_command_id();
  ASSERT_TRUE(id_res.ok());
  const uint64_t cmd_id = id_res.value();
  ASSERT_TRUE(launch_scalar_step(static_cast<ze_command_list_handle_t>(mut.raw_cmd_list()), kern, 7u,
                                 3u, static_cast<float*>(s_a.value()),
                                 static_cast<float*>(o_a.value()), kN)
                  .ok());
  ASSERT_TRUE(mut.close().ok());

  // Replay once on A, then re-point state/out to B together with a u32 patch in ONE update.
  ASSERT_TRUE(mut.execute_sync().ok());
  std::vector<float> a_after_1(kN), a_after_2(kN), b_after(kN), ref(kN);
  ASSERT_TRUE(alloc.download_from_device(a_after_1.data(), o_a.value(), bytes).ok());

  void* new_state = s_b.value();
  void* new_out = o_b.value();
  uint32_t new_pos = 11u;
  ze_mutable_kernel_argument_exp_desc_t d[3]{};
  for (auto& x : d) x.stype = ZE_STRUCTURE_TYPE_MUTABLE_KERNEL_ARGUMENT_EXP_DESC;
  d[0].commandId = cmd_id; d[0].argIndex = 2u; d[0].argSize = sizeof(void*); d[0].pArgValue = &new_state;
  d[1].commandId = cmd_id; d[1].argIndex = 3u; d[1].argSize = sizeof(void*); d[1].pArgValue = &new_out;
  d[2].commandId = cmd_id; d[2].argIndex = 1u; d[2].argSize = sizeof(uint32_t); d[2].pArgValue = &new_pos;
  d[0].pNext = &d[1];
  d[1].pNext = &d[2];
  ze_mutable_commands_exp_desc_t mc{};
  mc.stype = ZE_STRUCTURE_TYPE_MUTABLE_COMMANDS_EXP_DESC;
  mc.pNext = &d[0];
  const auto cl = static_cast<ze_command_list_handle_t>(mut.raw_cmd_list());
  const auto t0 = std::chrono::steady_clock::now();
  ze_result_t rc = zeCommandListUpdateMutableCommandsExp(cl, &mc);
  if (rc == ZE_RESULT_SUCCESS) rc = zeCommandListClose(cl);
  const double patch_us =
      std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
  if (rc != ZE_RESULT_SUCCESS) {
    std::printf("T32A_POINTER_ARG_PATCH=unsupported (rc=0x%x)\n", static_cast<unsigned>(rc));
    return;
  }
  ASSERT_TRUE(mut.execute_sync().ok());
  ASSERT_TRUE(alloc.download_from_device(a_after_2.data(), o_a.value(), bytes).ok());
  ASSERT_TRUE(alloc.download_from_device(b_after.data(), o_b.value(), bytes).ok());

  // Reference: the same kernel on fresh zero state B' with pos 11 via the primary list.
  auto s_r = alloc.alloc_device_arena(bytes);
  auto o_r = alloc.alloc_device_arena(bytes);
  ASSERT_TRUE(s_r.ok() && o_r.ok());
  ASSERT_TRUE(alloc.zero_device(s_r.value(), bytes).ok());
  ASSERT_TRUE(ctx.reset_cmd_list().ok());
  ASSERT_TRUE(launch_scalar_step(ctx.ze_primary_cmd_list(), kern, 7u, 11u,
                                 static_cast<float*>(s_r.value()), static_cast<float*>(o_r.value()), kN)
                  .ok());
  ASSERT_TRUE(ctx.submit_and_sync().ok());
  ASSERT_TRUE(alloc.download_from_device(ref.data(), o_r.value(), bytes).ok());

  const bool a_untouched = std::memcmp(a_after_1.data(), a_after_2.data(), bytes) == 0;
  const bool b_right = std::memcmp(b_after.data(), ref.data(), bytes) == 0;
  // Measured on Arc Pro 140T (NEO/xe): the driver ACCEPTS
  // the update (rc = success) but the replay keeps writing the OLD buffer. Nothing in the engine patches
  // buffer pointers (ADR-0005 binds slots by re-recording), so this is reported, not failed; a driver
  // update that makes it work shows up here as "supported".
  std::printf("T32A_POINTER_ARG_PATCH=%s a_untouched=%d b_matches_reference=%d patch_us=%.1f\n",
              (a_untouched && b_right) ? "supported"
              : (!a_untouched && !b_right) ? "ignored-by-driver (accepted, old pointer replayed)"
                                           : "BROKEN (partial)",
              a_untouched ? 1 : 0, b_right ? 1 : 0, patch_us);
  ASSERT_TRUE(a_untouched == b_right);  // a half-applied update would be a new, worse failure mode
}

#endif

ARCJET_TEST(t47_ze_external_pointer_and_copy_regions_cpu_graceful) {
  using arcjet::runtime::AsyncCopyPipeline;
  using arcjet::runtime::CopyRegion;
  using arcjet::runtime::ExternalPointerGuard;
  using arcjet::runtime::ZeContext;

  ZeContext ctx;
  ASSERT_TRUE(!ctx.has_external_pointer_import());
  ASSERT_TRUE(!ctx.has_counter_based_events());

  alignas(64) uint8_t buf[4096] = {};
  ASSERT_TRUE(!ctx.import_external_pointer(buf, sizeof(buf)));
  ASSERT_TRUE(!ctx.release_imported_pointer(buf));
  ASSERT_TRUE(!ctx.import_external_pointer(nullptr, 4096));
  ASSERT_TRUE(!ctx.import_external_pointer(buf, 0));

  {
    ExternalPointerGuard guard(&ctx, buf, sizeof(buf));
    ASSERT_TRUE(!guard.is_imported());
    ExternalPointerGuard moved(std::move(guard));
    ASSERT_TRUE(!moved.is_imported());
  }

  // Empty / zero-byte copy_regions_sync must succeed gracefully even without GPU.
  ASSERT_TRUE(ctx.copy_regions_sync(nullptr, 0).ok());
  std::vector<CopyRegion> zero_regions = {{buf, buf, 0}};
  ASSERT_TRUE(ctx.copy_regions_sync(zero_regions).ok());

  // Non-empty copy_regions_sync on uninitialized / CPU-only context must return an error cleanly.
  uint8_t dst[64] = {};
  CopyRegion non_empty{dst, buf, sizeof(dst)};
  auto r_copy = ctx.copy_regions_sync(&non_empty, 1);
  ASSERT_TRUE(!r_copy.ok());

  // AsyncCopyPipeline on uninitialized / CPU-only context must fail cleanly and never crash.
  AsyncCopyPipeline pipe;
  ASSERT_TRUE(!pipe.is_initialized());
  ASSERT_TRUE(!pipe.init(&ctx).ok());
  ASSERT_TRUE(!pipe.slot_in_flight(0));
  ASSERT_TRUE(!pipe.slot_in_flight(1));
  ASSERT_TRUE(pipe.wait_all().ok());
}

ARCJET_TEST(t47_ze_hugepage_import_and_cb_events_env_defaults) {
  using arcjet::runtime::ArenaPageInfo;
  using arcjet::runtime::PreRecordedCmdList;
  using arcjet::runtime::ZeArenaAllocator;
  using arcjet::runtime::ZeContext;

  // Strict boolean env parser checks.
  bool valid = false;
  ASSERT_TRUE(ZeContext::parse_bool_env("TEST_ENV", "1", false, &valid) && valid);
  ASSERT_TRUE(ZeContext::parse_bool_env("TEST_ENV", "TRUE", false, &valid) && valid);
  ASSERT_TRUE(ZeContext::parse_bool_env("TEST_ENV", "On", false, &valid) && valid);
  ASSERT_TRUE(!ZeContext::parse_bool_env("TEST_ENV", "0", true, &valid) && valid);
  ASSERT_TRUE(!ZeContext::parse_bool_env("TEST_ENV", "false", true, &valid) && valid);
  ASSERT_TRUE(!ZeContext::parse_bool_env("TEST_ENV", "OFF", true, &valid) && valid);
  ASSERT_TRUE(!ZeContext::parse_bool_env("TEST_ENV", "maybe", false, &valid) && !valid);
  ASSERT_TRUE(ZeContext::parse_bool_env("TEST_ENV", "maybe", true, &valid) && !valid);
  ASSERT_TRUE(!ZeContext::parse_bool_env("TEST_ENV", nullptr, false, &valid) && valid);
  ASSERT_TRUE(ZeContext::parse_bool_env("TEST_ENV", "", true, &valid) && valid);

  // Default OFF for ARCJET_HUGEPAGE_IMPORT and ARCJET_CB_EVENTS.
  ::unsetenv("ARCJET_HUGEPAGE_IMPORT");
  ::unsetenv("ARCJET_CB_EVENTS");
  ASSERT_TRUE(!arcjet::runtime::arena_hugepage_import_enabled());
  ASSERT_TRUE(!ZeContext::cb_events_enabled());

  ::setenv("ARCJET_HUGEPAGE_IMPORT", "1", 1);
  ::setenv("ARCJET_CB_EVENTS", "true", 1);
  ASSERT_TRUE(arcjet::runtime::arena_hugepage_import_enabled());
  ASSERT_TRUE(ZeContext::cb_events_enabled());
  ::unsetenv("ARCJET_HUGEPAGE_IMPORT");
  ::unsetenv("ARCJET_CB_EVENTS");

  // Telemetry & 2 MiB hugetlb query must be safe on macOS / CPU-only builds.
  ZeContext ctx;
  ZeArenaAllocator alloc;
  ASSERT_TRUE(alloc.init(&ctx).ok());
  ASSERT_EQ(alloc.imported_hugepage_bytes(), 0ULL);

  // Imported hugepage arenas count toward hugepage_coverage_ratio.
  std::vector<ArenaPageInfo> arenas(2);
  arenas[0].mapped_bytes = 64ULL << 20;
  arenas[0].used_hugepage_import = true;
  arenas[0].page_size_bytes = arcjet::runtime::kGpuPageSize2M;
  arenas[1].mapped_bytes = 64ULL << 20;
  arenas[1].shmem_huge_delta_bytes = 0;
  const double cov = arcjet::runtime::compute_hugepage_coverage_ratio(arenas);
  ASSERT_TRUE(cov >= 0.49 && cov <= 0.51);

  (void)arcjet::runtime::query_host_hugetlb_2m_free_pages();

  PreRecordedCmdList cl;
  ASSERT_TRUE(!cl.uses_cb_events());
  void* cb_ev = nullptr;
  ASSERT_TRUE(!ctx.create_counter_based_event(&cb_ev, false));
  ASSERT_TRUE(cb_ev == nullptr);

  // Verify exact Level Zero Counter-Based Event ABI constants & signalScope=0 for device barriers.
  ASSERT_EQ(arcjet::runtime::kZeStructureTypeEventCounterBasedDesc, 0x0002003Au);
  ASSERT_EQ(arcjet::runtime::kZexStructureTypeCounterBasedEventDesc, 0x0003001Cu);
  ASSERT_EQ(arcjet::runtime::kZeEventCounterBasedFlagImmediate, 1u << 0);
  ASSERT_EQ(arcjet::runtime::kZeEventCounterBasedFlagNonImmediate, 1u << 1);
  ASSERT_EQ(arcjet::runtime::kZeEventCounterBasedFlagHostVisible, 1u << 2);

  const auto dev_regular = arcjet::runtime::make_cb_event_config(/*host_visible=*/false,
                                                                 /*non_immediate=*/true);
  ASSERT_EQ(dev_regular.flags, arcjet::runtime::kZeEventCounterBasedFlagNonImmediate);
  ASSERT_EQ(dev_regular.signal_scope, 0u);
  ASSERT_EQ(dev_regular.wait_scope, 0u);

  const auto host_imm = arcjet::runtime::make_cb_event_config(/*host_visible=*/true,
                                                              /*non_immediate=*/false);
  ASSERT_EQ(host_imm.flags, arcjet::runtime::kZeEventCounterBasedFlagImmediate |
                                arcjet::runtime::kZeEventCounterBasedFlagHostVisible);
  ASSERT_EQ(host_imm.signal_scope, 1u << 2);
  ASSERT_EQ(host_imm.wait_scope, 1u << 2);
}

ARCJET_TEST(t20_arena_thp_collapse_env_defaults) {
  using arcjet::runtime::ZeContext;

  // Ticket 20: opt-in user-space THP collapse hint is default OFF and strictly parsed.
  ::unsetenv("ARCJET_ARENA_THP_COLLAPSE");
  ASSERT_TRUE(!arcjet::runtime::arena_thp_collapse_enabled());

  ::setenv("ARCJET_ARENA_THP_COLLAPSE", "1", 1);
  ASSERT_TRUE(arcjet::runtime::arena_thp_collapse_enabled());
  ::setenv("ARCJET_ARENA_THP_COLLAPSE", "true", 1);
  ASSERT_TRUE(arcjet::runtime::arena_thp_collapse_enabled());
  ::setenv("ARCJET_ARENA_THP_COLLAPSE", "on", 1);
  ASSERT_TRUE(arcjet::runtime::arena_thp_collapse_enabled());
  ::setenv("ARCJET_ARENA_THP_COLLAPSE", "0", 1);
  ASSERT_TRUE(!arcjet::runtime::arena_thp_collapse_enabled());
  ::setenv("ARCJET_ARENA_THP_COLLAPSE", "false", 1);
  ASSERT_TRUE(!arcjet::runtime::arena_thp_collapse_enabled());
  ::setenv("ARCJET_ARENA_THP_COLLAPSE", "off", 1);
  ASSERT_TRUE(!arcjet::runtime::arena_thp_collapse_enabled());
  ::setenv("ARCJET_ARENA_THP_COLLAPSE", "maybe", 1);
  ASSERT_TRUE(!arcjet::runtime::arena_thp_collapse_enabled());
  ::unsetenv("ARCJET_ARENA_THP_COLLAPSE");
  ASSERT_TRUE(!arcjet::runtime::arena_thp_collapse_enabled());

  // Must not accidentally toggle the independent hugetlb-import knob.
  ASSERT_TRUE(!arcjet::runtime::arena_hugepage_import_enabled());
  ASSERT_TRUE(!ZeContext::cb_events_enabled());
}

namespace {

struct ScopedEnvVar {
  std::string key;
  bool had = false;
  std::string prev;
  ScopedEnvVar(const char* k, const char* v) : key(k) {
    if (const char* cur = std::getenv(k)) {
      had = true;
      prev = cur;
    }
    if (v != nullptr) {
      (void)::setenv(k, v, 1);
    } else {
      (void)::unsetenv(k);
    }
  }
  ~ScopedEnvVar() {
    if (had) {
      (void)::setenv(key.c_str(), prev.c_str(), 1);
    } else {
      (void)::unsetenv(key.c_str());
    }
  }
};

}  // namespace

ARCJET_TEST(v21_ze_context_safe_neo_env_toggles_and_precedence) {
  using arcjet::runtime::ZeContext;

  ScopedEnvVar g1("ARCJET_KMD_WAIT", nullptr);
  ScopedEnvVar g2("ARCJET_NEO_NO_CCS", nullptr);
  ScopedEnvVar g3("ARCJET_NEO_NO_USM_POOL", nullptr);
  ScopedEnvVar n1("NEOReadDebugKeys", nullptr);
  ScopedEnvVar n2("OverrideUseKmdWaitFunction", nullptr);
  ScopedEnvVar n3("RenderCompressedBuffersEnabled", nullptr);
  ScopedEnvVar n4("EnableDeviceUsmAllocationPool", nullptr);
  ScopedEnvVar n5("EnableDirectSubmission", nullptr);

  // 1. All toggles default OFF; apply_neo_env_toggles() mutates nothing when all are OFF.
  ASSERT_TRUE(!ZeContext::kmd_wait_enabled());
  ASSERT_TRUE(!ZeContext::neo_no_ccs_enabled());
  ASSERT_TRUE(!ZeContext::neo_no_usm_pool_enabled());
  ZeContext::apply_neo_env_toggles();
  ASSERT_TRUE(std::getenv("NEOReadDebugKeys") == nullptr);
  ASSERT_TRUE(std::getenv("OverrideUseKmdWaitFunction") == nullptr);
  ASSERT_TRUE(std::getenv("RenderCompressedBuffersEnabled") == nullptr);
  ASSERT_TRUE(std::getenv("EnableDeviceUsmAllocationPool") == nullptr);
  ASSERT_TRUE(std::getenv("EnableDirectSubmission") == nullptr);

  // 2. Enabling all three toggles sets exact NEO keys and NEVER touches EnableDirectSubmission.
  (void)::setenv("ARCJET_KMD_WAIT", "1", 1);
  (void)::setenv("ARCJET_NEO_NO_CCS", "true", 1);
  (void)::setenv("ARCJET_NEO_NO_USM_POOL", "on", 1);
  ASSERT_TRUE(ZeContext::kmd_wait_enabled());
  ASSERT_TRUE(ZeContext::neo_no_ccs_enabled());
  ASSERT_TRUE(ZeContext::neo_no_usm_pool_enabled());
  ZeContext::apply_neo_env_toggles();
  ASSERT_TRUE(std::getenv("NEOReadDebugKeys") != nullptr &&
              std::strcmp(std::getenv("NEOReadDebugKeys"), "1") == 0);
  ASSERT_TRUE(std::getenv("OverrideUseKmdWaitFunction") != nullptr &&
              std::strcmp(std::getenv("OverrideUseKmdWaitFunction"), "1") == 0);
  ASSERT_TRUE(std::getenv("RenderCompressedBuffersEnabled") != nullptr &&
              std::strcmp(std::getenv("RenderCompressedBuffersEnabled"), "0") == 0);
  ASSERT_TRUE(std::getenv("EnableDeviceUsmAllocationPool") != nullptr &&
              std::strcmp(std::getenv("EnableDeviceUsmAllocationPool"), "0") == 0);
  ASSERT_TRUE(std::getenv("EnableDirectSubmission") == nullptr);

  // 3. Explicit user env values ALWAYS win (`setenv(..., 0)` non-overwrite rule).
  (void)::setenv("NEOReadDebugKeys", "0", 1);
  (void)::setenv("OverrideUseKmdWaitFunction", "0", 1);
  (void)::setenv("RenderCompressedBuffersEnabled", "1", 1);
  (void)::setenv("EnableDeviceUsmAllocationPool", "1", 1);
  ZeContext::apply_neo_env_toggles();
  ASSERT_EQ(std::string(std::getenv("NEOReadDebugKeys")), std::string("0"));
  ASSERT_EQ(std::string(std::getenv("OverrideUseKmdWaitFunction")), std::string("0"));
  ASSERT_EQ(std::string(std::getenv("RenderCompressedBuffersEnabled")), std::string("1"));
  ASSERT_EQ(std::string(std::getenv("EnableDeviceUsmAllocationPool")), std::string("1"));
  ASSERT_TRUE(std::getenv("EnableDirectSubmission") == nullptr);
}

ARCJET_TEST(v21_buddyinfo_drm_driver_and_arena_telemetry_helpers) {
  using arcjet::runtime::arena_idle_touch_enabled;
  using arcjet::runtime::classify_drm_driver_link;
  using arcjet::runtime::detect_drm_driver;
  using arcjet::runtime::parse_buddyinfo_order9_equiv_bytes;
  using arcjet::runtime::query_arena_health_telemetry;
  using arcjet::runtime::run_active_arena_idle_touch;

  constexpr uint64_t kMiB = 1024ULL * 1024ULL;

  // 1. Healthy NAS buddyinfo sample (p4_q6_all.log: order-9 = 618, order-10 = 521 -> 3,320 MiB).
  const char* healthy_buddy =
      "Node 0, zone      DMA      0      0      0      0      0      0      0      0      1      0      0 \n"
      "Node 0, zone    DMA32    412    305    189     92     44     18      7      2      1      0      0 \n"
      "Node 0, zone   Normal  18421  12034   5412   1203    412    128     42     15      4    618    521 \n";
  ASSERT_EQ(parse_buddyinfo_order9_equiv_bytes(healthy_buddy, 4096ULL),
            (618ULL * 2ULL + 521ULL * 4ULL) * kMiB);

  // 2. Fragmented NAS buddyinfo sample (fast_run.log: order-9 = 1, order-10 = 0 -> 2 MiB).
  const char* frag_buddy =
      "Node 0, zone   Normal  95120  44210  18102   4011    512     64     11      2      0      1      0 \n";
  ASSERT_EQ(parse_buddyinfo_order9_equiv_bytes(frag_buddy, 4096ULL), 2ULL * kMiB);

  // 3. Multi-node + higher-order (order-11 = 8 MiB) + empty/malformed safety.
  const char* multi_node =
      "Node 0, zone   Normal  1 2 3 4 5 6 7 8 9 3 2 1\n"
      "Node 1, zone   Normal  0 0 0 0 0 0 0 0 0 5 0\n"
      "garbage line without zone keyword\n";
  // Node 0: 3*2M + 2*4M + 1*8M = 22 MiB; Node 1: 5*2M = 10 MiB -> 32 MiB.
  ASSERT_EQ(parse_buddyinfo_order9_equiv_bytes(multi_node, 4096ULL), 32ULL * kMiB);
  ASSERT_EQ(parse_buddyinfo_order9_equiv_bytes("", 4096ULL), 0ULL);
  ASSERT_EQ(parse_buddyinfo_order9_equiv_bytes(healthy_buddy, 0ULL), 0ULL);

  // 4. DRM driver link classifier (xe vs i915 vs unknown).
  ASSERT_EQ(classify_drm_driver_link("../../../bus/pci/drivers/xe"), std::string("xe"));
  ASSERT_EQ(classify_drm_driver_link("/sys/bus/pci/drivers/xe/\n"), std::string("xe"));
  ASSERT_EQ(classify_drm_driver_link("../../../bus/pci/drivers/i915"), std::string("i915"));
  ASSERT_EQ(classify_drm_driver_link("../../../bus/pci/drivers/amdgpu"), std::string("unknown"));
  ASSERT_EQ(classify_drm_driver_link(""), std::string("unknown"));

  const std::string host_drv = detect_drm_driver();
  ASSERT_TRUE(host_drv == "xe" || host_drv == "i915" || host_drv == "unknown");

  // 5. Idle touch toggle & telemetry snapshot safety on CPU-only host builds.
  {
    ScopedEnvVar it_env("ARCJET_IDLE_TOUCH", nullptr);
    ScopedEnvVar kp_env("ARCJET_ARENA_KEEPER_SOCK", "/tmp/fake-keeper.sock");
    ASSERT_TRUE(!arena_idle_touch_enabled());
    (void)::setenv("ARCJET_IDLE_TOUCH", "1", 1);
    ASSERT_TRUE(arena_idle_touch_enabled());

    const auto tel = query_arena_health_telemetry();
    ASSERT_TRUE(tel.keeper_enabled);
    ASSERT_TRUE(!tel.keeper_hit);
    ASSERT_EQ(tel.drm_driver, host_drv);
    ASSERT_TRUE(tel.buddy_order9_equiv_gib >= 0.0);
    ASSERT_TRUE(run_active_arena_idle_touch().ok());
  }
}

ARCJET_TEST(v21_arena_keeper_client_scm_rights_unix_socket_roundtrip) {
  namespace fs = std::filesystem;
  using namespace arcjet::runtime;

  const std::string sock_path =
      "/tmp/aj_kpr_" + std::to_string(static_cast<unsigned long>(::getpid())) + ".sock";
  (void)::unlink(sock_path.c_str());

  // Create a real backing file to pass via SCM_RIGHTS so client can verify kernel FD identity.
  const fs::path canary_path =
      fs::temp_directory_path() /
      ("arcjet_keeper_canary_" + std::to_string(static_cast<unsigned long>(::getpid())) + ".bin");
  const std::string canary_payload = "ARCJET_V21_SCM_RIGHTS_DMABUF_CANARY_PAYLOAD_2026";
  int backing_fd =
      ::open(canary_path.c_str(), O_CREAT | O_TRUNC | O_RDWR | O_CLOEXEC, 0600);
  ASSERT_TRUE(backing_fd >= 0);
  ASSERT_EQ(::write(backing_fd, canary_payload.data(), canary_payload.size()),
            static_cast<ssize_t>(canary_payload.size()));
  (void)::unlink(canary_path.c_str());

  // Unreachable socket must return UNAVAILABLE cleanly.
  auto unavail = ArenaKeeperClient::query_status(sock_path, 200u);
  ASSERT_TRUE(!unavail.ok());
  ASSERT_EQ(unavail.error(), arcjet::ErrorCode::UNAVAILABLE);

  int listen_fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
  if (listen_fd < 0) {
    ::close(backing_fd);
    ASSERT_TRUE(false);
  }
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  if (sock_path.size() >= sizeof(addr.sun_path)) {
    ::close(listen_fd);
    ::close(backing_fd);
    ASSERT_TRUE(false);
  }
  std::memcpy(addr.sun_path, sock_path.data(), sock_path.size());
  if (::bind(listen_fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0 ||
      ::listen(listen_fd, 8) != 0) {
    ::close(listen_fd);
    ::close(backing_fd);
    (void)::unlink(sock_path.c_str());
    ASSERT_TRUE(false);
  }

  // RAII guard ensures `mock_server` is always stopped & joined and FDs/socket unlinked even if an
  // `ASSERT_*` macro returns early (preventing `std::terminate()` on unjoined `std::thread`).
  struct MockServerGuard {
    std::string sock;
    int lfd = -1;
    int bfd = -1;
    std::atomic<bool> stop{false};
    std::thread worker;
    ~MockServerGuard() {
      stop.store(true, std::memory_order_release);
      if (worker.joinable()) worker.join();
      if (lfd >= 0) ::close(lfd);
      if (bfd >= 0) ::close(bfd);
      if (!sock.empty()) (void)::unlink(sock.c_str());
    }
  } guard;
  guard.sock = sock_path;
  guard.lfd = listen_fd;
  guard.bfd = backing_fd;

  guard.worker = std::thread([&guard]() {
    uint64_t pinned_bytes = 0ULL;
    uint64_t hits = 0ULL;
    uint64_t misses = 0ULL;
    std::string held_name;
    uint64_t held_size = 0ULL;

    while (!guard.stop.load(std::memory_order_acquire)) {
      pollfd pfd{};
      pfd.fd = guard.lfd;
      pfd.events = POLLIN;
      if (::poll(&pfd, 1u, 50) <= 0 || (pfd.revents & POLLIN) == 0) continue;
      const int cfd = ::accept(guard.lfd, nullptr, nullptr);
      if (cfd < 0) continue;

      ArenaKeeperRequest req{};
      if (recv_keeper_request_packet(cfd, &req, 2000u)) {
        ArenaKeeperResponse resp{};
        int attach_fd = -1;
        const std::string rname(req.name, ::strnlen(req.name, sizeof(req.name)));
        if (req.op == static_cast<uint32_t>(ArenaKeeperOp::Lease)) {
          if (rname == "oom_guard_slab") {
            resp.status = static_cast<uint32_t>(ArenaKeeperStatus::HeadroomGuard);
            std::memcpy(resp.message, "ADR-0003 headroom < 6 GiB", 25u);
          } else if (held_name.empty()) {
            held_name = rname;
            held_size = req.size_bytes;
            pinned_bytes = req.size_bytes;
            ++misses;
            resp.status = static_cast<uint32_t>(ArenaKeeperStatus::Ok);
            resp.keeper_hit = 0u;
            resp.size_bytes = held_size;
            resp.page_size_bytes = kGpuPageSize2M;
            resp.shmem_huge_bytes = held_size;
            resp.lease_hits = hits;
            resp.lease_misses = misses;
            attach_fd = guard.bfd;
          } else if (rname == held_name && req.size_bytes == held_size) {
            ++hits;
            resp.status = static_cast<uint32_t>(ArenaKeeperStatus::Ok);
            resp.keeper_hit = 1u;
            resp.size_bytes = held_size;
            resp.page_size_bytes = kGpuPageSize2M;
            resp.shmem_huge_bytes = held_size;
            resp.lease_hits = hits;
            resp.lease_misses = misses;
            attach_fd = guard.bfd;
          } else {
            resp.status = static_cast<uint32_t>(ArenaKeeperStatus::SizeMismatch);
            std::memcpy(resp.message, "size mismatch", 13u);
          }
        } else if (req.op == static_cast<uint32_t>(ArenaKeeperOp::Status)) {
          resp.status = static_cast<uint32_t>(ArenaKeeperStatus::Ok);
          resp.size_bytes = pinned_bytes;
          resp.page_size_bytes = held_name.empty() ? 0ULL : 1ULL;
          resp.shmem_huge_bytes = pinned_bytes;
          resp.lease_hits = hits;
          resp.lease_misses = misses;
          std::memcpy(resp.message, "drm=xe mock=1", 13u);
        } else if (req.op == static_cast<uint32_t>(ArenaKeeperOp::Release)) {
          resp.status = static_cast<uint32_t>(ArenaKeeperStatus::Ok);
          resp.size_bytes = pinned_bytes;
          pinned_bytes = 0ULL;
          held_name.clear();
          held_size = 0ULL;
        }
        (void)send_keeper_response_packet(cfd, resp, attach_fd, 2000u);
      }
      ::close(cfd);
    }
  });

  constexpr uint64_t kSlabBytes = 64ULL * 1024 * 1024;

  // 1. Non-2MiB-aligned request is rejected client-side before RPC.
  ASSERT_TRUE(!ArenaKeeperClient::lease_slab(sock_path, "bad_align", 4096ULL).ok());

  // 2. First LEASE allocates slab (`keeper_hit == false`) and passes live FD via SCM_RIGHTS.
  {
    auto l1 = ArenaKeeperClient::lease_slab(sock_path, "arena_67108864_0", kSlabBytes);
    ASSERT_TRUE(l1.ok());
    ASSERT_TRUE(l1.value().dmabuf_fd >= 0);
    ASSERT_TRUE(l1.value().dmabuf_fd != backing_fd);
    ASSERT_TRUE(!l1.value().keeper_hit);
    ASSERT_EQ(l1.value().size_bytes, kSlabBytes);
    ASSERT_EQ(l1.value().page_size_bytes, kGpuPageSize2M);
    ASSERT_EQ(l1.value().shmem_huge_bytes, kSlabBytes);

    char read_buf[128] = {};
    const ssize_t n = ::pread(l1.value().dmabuf_fd, read_buf, canary_payload.size(), 0);
    ASSERT_EQ(n, static_cast<ssize_t>(canary_payload.size()));
    ASSERT_EQ(std::string(read_buf, canary_payload.size()), canary_payload);
    ::close(l1.value().dmabuf_fd);
  }

  // 3. Second LEASE on same name+size hits cached slab (`keeper_hit == true`) and re-passes FD!
  {
    auto l2 = ArenaKeeperClient::lease_slab(sock_path, "arena_67108864_0", kSlabBytes);
    ASSERT_TRUE(l2.ok());
    ASSERT_TRUE(l2.value().dmabuf_fd >= 0);
    ASSERT_TRUE(l2.value().keeper_hit);
    char read_buf[128] = {};
    ASSERT_EQ(::pread(l2.value().dmabuf_fd, read_buf, canary_payload.size(), 0),
              static_cast<ssize_t>(canary_payload.size()));
    ASSERT_EQ(std::string(read_buf, canary_payload.size()), canary_payload);
    ::close(l2.value().dmabuf_fd);
  }

  // 4. Size mismatch & ADR-0003 headroom guard errors map cleanly with zero leaked FDs.
  {
    auto mismatch = ArenaKeeperClient::lease_slab(sock_path, "arena_67108864_0", 2ULL * kSlabBytes);
    ASSERT_TRUE(!mismatch.ok());
    ASSERT_EQ(mismatch.error(), arcjet::ErrorCode::INVALID_ARGUMENT);

    auto oom = ArenaKeeperClient::lease_slab(sock_path, "oom_guard_slab", kSlabBytes);
    ASSERT_TRUE(!oom.ok());
    ASSERT_EQ(oom.error(), arcjet::ErrorCode::OUT_OF_MEMORY);
  }

  // 5. STATUS and RELEASE RPCs round-trip exact counters.
  {
    auto st = ArenaKeeperClient::query_status(sock_path);
    ASSERT_TRUE(st.ok());
    ASSERT_EQ(st.value().slab_count, 1ULL);
    ASSERT_EQ(st.value().total_pinned_bytes, kSlabBytes);
    ASSERT_EQ(st.value().lease_hits, 1ULL);
    ASSERT_EQ(st.value().lease_misses, 1ULL);
    ASSERT_EQ(st.value().summary, std::string("drm=xe mock=1"));

    auto rel = ArenaKeeperClient::release_all(sock_path);
    ASSERT_TRUE(rel.ok());
    ASSERT_EQ(rel.value(), kSlabBytes);

    auto st_after = ArenaKeeperClient::query_status(sock_path);
    ASSERT_TRUE(st_after.ok());
    ASSERT_EQ(st_after.value().slab_count, 0ULL);
    ASSERT_EQ(st_after.value().total_pinned_bytes, 0ULL);
  }
}

ARCJET_TEST(v21_keeper_auto_min_size_policy_and_concurrent_idle_touch_shutdown_safety) {
  using namespace arcjet::runtime;
  constexpr uint64_t kMiB = 1024ULL * 1024ULL;

  // 1. MAJ-1: Unnamed auto-lease threshold defaults to 128 MiB (`ARCJET_ARENA_KEEPER_MIN_MIB`).
  bool valid = false;
  ASSERT_EQ(resolve_keeper_auto_min_bytes(nullptr, &valid), 128ULL * kMiB);
  ASSERT_TRUE(valid);
  ASSERT_EQ(resolve_keeper_auto_min_bytes("", &valid), 128ULL * kMiB);
  ASSERT_TRUE(valid);
  ASSERT_EQ(resolve_keeper_auto_min_bytes("256", &valid), 256ULL * kMiB);
  ASSERT_TRUE(valid);
  ASSERT_EQ(resolve_keeper_auto_min_bytes("1", &valid), 2ULL * kMiB);  // clamped to >= 2 MiB
  ASSERT_TRUE(valid);
  ASSERT_EQ(resolve_keeper_auto_min_bytes("invalid", &valid), 128ULL * kMiB);
  ASSERT_TRUE(!valid);

  // Unnamed `< 128 MiB` transient buffers (e.g. Vision/scratch) MUST skip auto-leasing,
  // whereas unnamed `>= 128 MiB` persistent weight/KV arenas and explicit named slabs lease!
  const uint64_t def_min = kDefaultKeeperAutoMinBytes;
  ASSERT_TRUE(!should_lease_from_keeper(2ULL * kMiB, nullptr, def_min));
  ASSERT_TRUE(!should_lease_from_keeper(16ULL * kMiB, nullptr, def_min));
  ASSERT_TRUE(!should_lease_from_keeper(64ULL * kMiB, "", def_min));
  ASSERT_TRUE(!should_lease_from_keeper(126ULL * kMiB, nullptr, def_min));
  ASSERT_TRUE(should_lease_from_keeper(128ULL * kMiB, nullptr, def_min));
  ASSERT_TRUE(should_lease_from_keeper(1792ULL * kMiB, nullptr, def_min));
  ASSERT_TRUE(should_lease_from_keeper(2048ULL * kMiB, nullptr, def_min));

  // Explicit named slabs can lease any 2 MiB-aligned <= 2 GiB size (including < 128 MiB).
  ASSERT_TRUE(should_lease_from_keeper(2ULL * kMiB, "named_2m_slab", def_min));
  ASSERT_TRUE(should_lease_from_keeper(64ULL * kMiB, "named_64m_slab", def_min));

  // Misaligned or > 2 GiB requests are rejected even when named.
  ASSERT_TRUE(!should_lease_from_keeper(128ULL * kMiB + 4096ULL, "bad_align", def_min));
  ASSERT_TRUE(!should_lease_from_keeper(2050ULL * kMiB, "too_large", def_min));

  // 2. CRIT-1: Hammer concurrent `init()` / `shutdown()` vs `run_active_arena_idle_touch()` vs
  //    `query_arena_health_telemetry()` to verify lock ordering (`touch_mu -> alloc_mu_ -> reg.mu`)
  //    has zero UAF, zero data races, and zero deadlocks.
  std::atomic<bool> done{false};
  std::thread churn_worker([&]() {
    ZeContext local_ctx;
    for (int i = 0; i < 300; ++i) {
      ZeArenaAllocator a1, a2;
      (void)a1.init(&local_ctx);
      (void)a2.init(&local_ctx);
      (void)a1.list_arena_infos();
      a1.shutdown();
      a2.shutdown();
    }
    done.store(true, std::memory_order_release);
  });
  std::thread touch_worker([&]() {
    while (!done.load(std::memory_order_acquire)) {
      ASSERT_TRUE(run_active_arena_idle_touch().ok());
    }
  });
  std::thread health_worker([&]() {
    while (!done.load(std::memory_order_acquire)) {
      const auto tel = query_arena_health_telemetry();
      ASSERT_TRUE(!tel.drm_driver.empty());
    }
  });
  churn_worker.join();
  touch_worker.join();
  health_worker.join();
}

namespace {

struct FaultInjectingOpsState {
  void* context_token = reinterpret_cast<void*>(static_cast<uintptr_t>(0x1000u));
  void* compute_queue_token = reinterpret_cast<void*>(static_cast<uintptr_t>(0x2000u));
  void* copy_queue_token = reinterpret_cast<void*>(static_cast<uintptr_t>(0x3000u));

  // Injectable fault return codes (`kZeResultSuccess` == no fault).
  arcjet::runtime::ZeResultCode copy_execute_rc = arcjet::runtime::kZeResultSuccess;
  arcjet::runtime::ZeResultCode copy_sync_rc = arcjet::runtime::kZeResultSuccess;
  arcjet::runtime::ZeResultCode compute_fill_rc = arcjet::runtime::kZeResultSuccess;
  arcjet::runtime::ZeResultCode compute_execute_rc = arcjet::runtime::kZeResultSuccess;
  arcjet::runtime::ZeResultCode compute_sync_rc = arcjet::runtime::kZeResultSuccess;
  arcjet::runtime::ZeResultCode alloc_device_rc = arcjet::runtime::kZeResultSuccess;

  uint64_t next_handle = 0x10000u;
  uint64_t cl_creates = 0;
  uint64_t cl_destroys = 0;
  uint64_t fence_creates = 0;
  uint64_t fence_destroys = 0;
  uint64_t copy_queue_submits = 0;
  uint64_t compute_queue_submits = 0;
  uint64_t fill_appends = 0;
  uint64_t copy_appends_on_compute = 0;
  uint64_t copy_appends_on_copy = 0;
  uint64_t ordinal_mismatches = 0;
  uint64_t fence_queue_mismatches = 0;
  uint64_t device_allocs = 0;
  uint64_t device_frees = 0;
  std::vector<uint32_t> cl_created_ordinals;
  std::vector<void*> fence_created_queues;
  std::vector<std::string> lifecycle_events;

  struct FakeCl {
    uint32_t ordinal = 0;
    struct PendingOp {
      bool is_fill = false;
      void* dst = nullptr;
      const void* src = nullptr;
      uint8_t pattern = 0;
      size_t bytes = 0;
    };
    std::vector<PendingOp> ops;
  };
  struct FakeFence {
    void* queue = nullptr;
  };
  std::unordered_map<void*, FakeCl> cls;
  std::unordered_map<void*, FakeFence> fences;

  static arcjet::runtime::ZeResultCode create_cmd_list(void* ud,
                                                       uint32_t ordinal,
                                                       void** out_cl) {
    auto* s = static_cast<FaultInjectingOpsState*>(ud);
    void* h = reinterpret_cast<void*>(static_cast<uintptr_t>(s->next_handle += 0x10u));
    s->cls[h] = FakeCl{ordinal, {}};
    ++s->cl_creates;
    s->cl_created_ordinals.push_back(ordinal);
    *out_cl = h;
    return arcjet::runtime::kZeResultSuccess;
  }
  static arcjet::runtime::ZeResultCode destroy_cmd_list(void* ud, void* cl) {
    auto* s = static_cast<FaultInjectingOpsState*>(ud);
    s->cls.erase(cl);
    ++s->cl_destroys;
    s->lifecycle_events.push_back("destroy_cl");
    return arcjet::runtime::kZeResultSuccess;
  }
  static arcjet::runtime::ZeResultCode reset_cmd_list(void* ud, void* cl) {
    auto* s = static_cast<FaultInjectingOpsState*>(ud);
    auto it = s->cls.find(cl);
    if (it == s->cls.end()) return arcjet::runtime::kZeResultErrorDeviceLost;
    it->second.ops.clear();
    return arcjet::runtime::kZeResultSuccess;
  }
  static arcjet::runtime::ZeResultCode append_memory_copy(void* ud,
                                                          void* cl,
                                                          void* dst,
                                                          const void* src,
                                                          size_t bytes) {
    auto* s = static_cast<FaultInjectingOpsState*>(ud);
    auto it = s->cls.find(cl);
    if (it == s->cls.end()) return arcjet::runtime::kZeResultErrorDeviceLost;
    if (it->second.ordinal == 0u) {
      ++s->copy_appends_on_compute;
    } else {
      ++s->copy_appends_on_copy;
    }
    it->second.ops.push_back({false, dst, src, 0u, bytes});
    return arcjet::runtime::kZeResultSuccess;
  }
  static arcjet::runtime::ZeResultCode append_memory_fill(void* ud,
                                                          void* cl,
                                                          void* dst,
                                                          const void* pattern,
                                                          size_t pattern_size,
                                                          size_t bytes) {
    auto* s = static_cast<FaultInjectingOpsState*>(ud);
    ++s->fill_appends;
    if (s->compute_fill_rc != arcjet::runtime::kZeResultSuccess) {
      return s->compute_fill_rc;
    }
    auto it = s->cls.find(cl);
    if (it == s->cls.end()) return arcjet::runtime::kZeResultErrorDeviceLost;
    const uint8_t pat = (pattern && pattern_size > 0u) ? *static_cast<const uint8_t*>(pattern) : 0u;
    it->second.ops.push_back({true, dst, nullptr, pat, bytes});
    return arcjet::runtime::kZeResultSuccess;
  }
  static arcjet::runtime::ZeResultCode close_cmd_list(void* ud, void* cl) {
    auto* s = static_cast<FaultInjectingOpsState*>(ud);
    return s->cls.count(cl) ? arcjet::runtime::kZeResultSuccess
                            : arcjet::runtime::kZeResultErrorDeviceLost;
  }
  static arcjet::runtime::ZeResultCode create_fence(void* ud, void* queue, void** out_fence) {
    auto* s = static_cast<FaultInjectingOpsState*>(ud);
    void* h = reinterpret_cast<void*>(static_cast<uintptr_t>(s->next_handle += 0x10u));
    s->fences[h] = FakeFence{queue};
    ++s->fence_creates;
    s->fence_created_queues.push_back(queue);
    *out_fence = h;
    return arcjet::runtime::kZeResultSuccess;
  }
  static arcjet::runtime::ZeResultCode destroy_fence(void* ud, void* fence) {
    auto* s = static_cast<FaultInjectingOpsState*>(ud);
    s->fences.erase(fence);
    ++s->fence_destroys;
    s->lifecycle_events.push_back("destroy_fence");
    return arcjet::runtime::kZeResultSuccess;
  }
  static arcjet::runtime::ZeResultCode reset_fence(void* ud, void* fence) {
    auto* s = static_cast<FaultInjectingOpsState*>(ud);
    return s->fences.count(fence) ? arcjet::runtime::kZeResultSuccess
                                  : arcjet::runtime::kZeResultErrorDeviceLost;
  }
  static arcjet::runtime::ZeResultCode execute_cmd_lists(void* ud,
                                                         void* queue,
                                                         void* cl,
                                                         void* fence) {
    auto* s = static_cast<FaultInjectingOpsState*>(ud);
    const bool is_compute = (queue == s->compute_queue_token);
    const uint32_t expected_ordinal = is_compute ? 0u : 1u;
    auto cl_it = s->cls.find(cl);
    if (cl_it == s->cls.end() || cl_it->second.ordinal != expected_ordinal) {
      ++s->ordinal_mismatches;
      return arcjet::runtime::kZeResultErrorUnsupportedFeature;
    }
    if (fence != nullptr) {
      auto fit = s->fences.find(fence);
      if (fit == s->fences.end() || fit->second.queue != queue) {
        ++s->fence_queue_mismatches;
        return arcjet::runtime::kZeResultErrorUnsupportedFeature;
      }
    }
    if (is_compute) {
      ++s->compute_queue_submits;
      if (s->compute_execute_rc != arcjet::runtime::kZeResultSuccess) {
        return s->compute_execute_rc;
      }
    } else {
      ++s->copy_queue_submits;
      if (s->copy_execute_rc != arcjet::runtime::kZeResultSuccess) {
        return s->copy_execute_rc;
      }
    }
    for (const auto& op : cl_it->second.ops) {
      if (op.is_fill && op.dst && op.bytes > 0u) {
        std::memset(op.dst, op.pattern, op.bytes);
      } else if (!op.is_fill && op.dst && op.src && op.bytes > 0u) {
        std::memcpy(op.dst, op.src, op.bytes);
      }
    }
    return arcjet::runtime::kZeResultSuccess;
  }
  static arcjet::runtime::ZeResultCode fence_host_sync(void* ud,
                                                       void* fence,
                                                       uint64_t /*timeout_ns*/) {
    auto* s = static_cast<FaultInjectingOpsState*>(ud);
    auto it = s->fences.find(fence);
    if (it == s->fences.end()) return arcjet::runtime::kZeResultErrorDeviceLost;
    if (it->second.queue == s->compute_queue_token) {
      return s->compute_sync_rc;
    }
    return s->copy_sync_rc;
  }
  static arcjet::runtime::ZeResultCode queue_sync(void* ud, void* queue, uint64_t /*timeout_ns*/) {
    auto* s = static_cast<FaultInjectingOpsState*>(ud);
    s->lifecycle_events.push_back(queue == s->compute_queue_token ? "sync_compute_q" : "sync_copy_q");
    return arcjet::runtime::kZeResultSuccess;
  }
  static arcjet::runtime::ZeResultCode destroy_queue(void* ud, void* queue) {
    auto* s = static_cast<FaultInjectingOpsState*>(ud);
    s->lifecycle_events.push_back(queue == s->compute_queue_token ? "destroy_compute_q"
                                                                  : "destroy_copy_q");
    return arcjet::runtime::kZeResultSuccess;
  }
  static arcjet::runtime::ZeResultCode destroy_context(void* ud, void* /*ctx*/) {
    auto* s = static_cast<FaultInjectingOpsState*>(ud);
    s->lifecycle_events.push_back("destroy_ctx");
    return arcjet::runtime::kZeResultSuccess;
  }
  static arcjet::runtime::ZeResultCode alloc_device(void* ud,
                                                    size_t /*bytes*/,
                                                    size_t /*alignment*/,
                                                    void** out_ptr) {
    auto* s = static_cast<FaultInjectingOpsState*>(ud);
    if (s->alloc_device_rc != arcjet::runtime::kZeResultSuccess) {
      if (out_ptr) *out_ptr = nullptr;
      return s->alloc_device_rc;
    }
    ++s->device_allocs;
    if (out_ptr) {
      *out_ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(s->next_handle += 0x1000u));
    }
    return arcjet::runtime::kZeResultSuccess;
  }
  static arcjet::runtime::ZeResultCode free_device(void* ud, void* /*ptr*/) {
    auto* s = static_cast<FaultInjectingOpsState*>(ud);
    ++s->device_frees;
    return arcjet::runtime::kZeResultSuccess;
  }

  static const arcjet::runtime::ZeCommandOps& ops() {
    static const arcjet::runtime::ZeCommandOps kOps = {
        &create_cmd_list,
        &destroy_cmd_list,
        &reset_cmd_list,
        &append_memory_copy,
        &append_memory_fill,
        &close_cmd_list,
        &create_fence,
        &destroy_fence,
        &reset_fence,
        &execute_cmd_lists,
        &fence_host_sync,
        &queue_sync,
        &destroy_queue,
        &destroy_context,
        &alloc_device,
        &free_device,
    };
    return kOps;
  }
};

}  // namespace

ARCJET_TEST(v30_slice1a_prefault_ccs0_hex_rc_and_handle_cleanup) {
  using namespace arcjet::runtime;
  DeviceInfo info{};
  info.name = "Fake Arc Pro 140T";
  info.compute_queue_ordinal = 0u;
  info.copy_queue_ordinal = 1u;

  // (i) With BCS0 (copy_queue) poisoned with DEVICE_LOST (0x70000001), zero_device / prefault
  //     MUST run exclusively on CCS0 (compute_queue) and succeed with 0 copy_queue submits.
  {
    FaultInjectingOpsState st;
    st.copy_execute_rc = kZeResultErrorDeviceLost;
    st.copy_sync_rc = kZeResultErrorDeviceLost;
    ZeContext ctx;
    ASSERT_TRUE(ctx.init_with_ops_for_test(info, st.context_token, st.compute_queue_token,
                                           st.copy_queue_token, &FaultInjectingOpsState::ops(), &st)
                    .ok());
    ZeArenaAllocator alloc;
    ASSERT_TRUE(alloc.init(&ctx).ok());

    std::vector<uint8_t> buf(4096u, 0xABu);
    auto r = alloc.zero_device(buf.data(), buf.size());
    ASSERT_TRUE(r.ok());
    ASSERT_EQ(st.copy_queue_submits, 0ULL);
    ASSERT_EQ(st.compute_queue_submits, 1ULL);
    for (uint8_t b : buf) {
      ASSERT_EQ(b, 0u);
    }
    alloc.shutdown();
    ctx.shutdown();
  }

  // (ii) When CCS0 prefault fence sync fails with 0x70000001, error MUST include "0x70000001",
  //      poisoned prefault CL and fence MUST be destroyed immediately, and fallback copy MUST
  //      attempt compute_queue (never BCS0).
  {
    FaultInjectingOpsState st;
    st.compute_sync_rc = kZeResultErrorDeviceLost;
    st.copy_execute_rc = kZeResultErrorDeviceLost;
    ZeContext ctx;
    ASSERT_TRUE(ctx.init_with_ops_for_test(info, st.context_token, st.compute_queue_token,
                                           st.copy_queue_token, &FaultInjectingOpsState::ops(), &st)
                    .ok());
    ZeArenaAllocator alloc;
    ASSERT_TRUE(alloc.init(&ctx).ok());

    const uint64_t destroys_cl_before = st.cl_destroys;
    const uint64_t destroys_fence_before = st.fence_destroys;
    std::vector<uint8_t> buf(4096u, 0xCDu);
    auto r = alloc.zero_device(buf.data(), buf.size());
    ASSERT_TRUE(!r.ok());
    ASSERT_EQ(r.error(), arcjet::ErrorCode::GPU_ERROR);
    ASSERT_TRUE(r.message().find("0x70000001") != std::string::npos);
    ASSERT_TRUE(st.cl_destroys > destroys_cl_before);
    ASSERT_TRUE(st.fence_destroys > destroys_fence_before);
    ASSERT_TRUE(st.copy_appends_on_compute >= 1ULL);
    ASSERT_EQ(st.copy_appends_on_copy, 0ULL);
    ASSERT_EQ(st.copy_queue_submits, 0ULL);
    alloc.shutdown();
    ctx.shutdown();
  }

  // (iii) When MemoryFill returns UNSUPPORTED_FEATURE, chunked copy fallback runs on CCS0
  //       (never BCS0) and zeroes the buffer cleanly.
  {
    FaultInjectingOpsState st;
    st.compute_fill_rc = kZeResultErrorUnsupportedFeature;
    st.copy_execute_rc = kZeResultErrorDeviceLost;
    ZeContext ctx;
    ASSERT_TRUE(ctx.init_with_ops_for_test(info, st.context_token, st.compute_queue_token,
                                           st.copy_queue_token, &FaultInjectingOpsState::ops(), &st)
                    .ok());
    ZeArenaAllocator alloc;
    ASSERT_TRUE(alloc.init(&ctx).ok());

    std::vector<uint8_t> buf(4096u, 0xEEu);
    auto r = alloc.zero_device(buf.data(), buf.size());
    ASSERT_TRUE(r.ok());
    ASSERT_EQ(st.copy_queue_submits, 0ULL);
    ASSERT_TRUE(st.copy_appends_on_compute >= 1ULL);
    for (uint8_t b : buf) {
      ASSERT_EQ(b, 0u);
    }
    alloc.shutdown();
    ctx.shutdown();
  }
}

ARCJET_TEST(v30_slice1b_copy_sync_bcs0_to_ccs0_failover_and_shutdown_drain) {
  using namespace arcjet::runtime;
  DeviceInfo info{};
  info.name = "Fake Arc Pro 140T";
  info.compute_queue_ordinal = 0u;
  info.copy_queue_ordinal = 1u;

  // 1. ARCJET_ZE_COPY_ON_COMPUTE env parser (default OFF).
  {
    const char* prev = std::getenv("ARCJET_ZE_COPY_ON_COMPUTE");
    std::string saved = prev ? prev : "";
    const bool had = (prev != nullptr);
    ::unsetenv("ARCJET_ZE_COPY_ON_COMPUTE");
    ASSERT_TRUE(!ZeContext::copy_on_compute_enabled());
    ::setenv("ARCJET_ZE_COPY_ON_COMPUTE", "1", 1);
    ASSERT_TRUE(ZeContext::copy_on_compute_enabled());
    ::setenv("ARCJET_ZE_COPY_ON_COMPUTE", "off", 1);
    ASSERT_TRUE(!ZeContext::copy_on_compute_enabled());
    if (had) {
      ::setenv("ARCJET_ZE_COPY_ON_COMPUTE", saved.c_str(), 1);
    } else {
      ::unsetenv("ARCJET_ZE_COPY_ON_COMPUTE");
    }
  }

  // 2. BCS0 fence sync failure (0x70000001) transparently demotes copy_sync -> CCS0 and retries.
  {
    FaultInjectingOpsState st;
    st.copy_sync_rc = kZeResultErrorDeviceLost;
    ZeContext ctx;
    ASSERT_TRUE(ctx.init_with_ops_for_test(info, st.context_token, st.compute_queue_token,
                                           st.copy_queue_token, &FaultInjectingOpsState::ops(), &st)
                    .ok());
    ASSERT_TRUE(!ctx.copy_demoted_to_compute());
    ASSERT_TRUE(!ctx.copy_uses_compute_queue());

    std::vector<uint8_t> src(2048u, 0x5Au);
    std::vector<uint8_t> dst(2048u, 0x00u);
    auto r1 = ctx.copy_sync(dst.data(), src.data(), src.size());
    ASSERT_TRUE(r1.ok());
    ASSERT_TRUE(ctx.copy_demoted_to_compute());
    ASSERT_TRUE(ctx.copy_uses_compute_queue());
    ASSERT_EQ(ctx.active_copy_queue_ordinal(), 0u);
    ASSERT_EQ(st.copy_queue_submits, 1ULL);
    ASSERT_EQ(st.compute_queue_submits, 1ULL);
    ASSERT_EQ(std::memcmp(dst.data(), src.data(), src.size()), 0);

    // Subsequent copy_sync and copy_regions_sync go straight to CCS0 with 0 further BCS0 submits.
    std::vector<uint8_t> dst2(1024u, 0x00u);
    std::vector<uint8_t> dst3(1024u, 0x00u);
    CopyRegion regions[2] = {
        {dst2.data(), src.data(), dst2.size()},
        {dst3.data(), src.data() + 1024u, dst3.size()},
    };
    ASSERT_TRUE(ctx.copy_regions_sync(regions, 2u).ok());
    ASSERT_EQ(st.copy_queue_submits, 1ULL);
    ASSERT_EQ(st.compute_queue_submits, 2ULL);
    ASSERT_EQ(std::memcmp(dst2.data(), src.data(), dst2.size()), 0);
    ASSERT_EQ(std::memcmp(dst3.data(), src.data() + 1024u, dst3.size()), 0);

    // Shutdown on demoted context drains compute_queue before destroying handles, and skips
    // syncing the wedged copy_queue.
    st.lifecycle_events.clear();
    ctx.shutdown();
    auto idx_of = [&](const std::string& ev) -> size_t {
      for (size_t i = 0; i < st.lifecycle_events.size(); ++i) {
        if (st.lifecycle_events[i] == ev) return i;
      }
      return std::string::npos;
    };
    const size_t sync_comp = idx_of("sync_compute_q");
    const size_t sync_copy = idx_of("sync_copy_q");
    const size_t dest_fence = idx_of("destroy_fence");
    const size_t dest_q = idx_of("destroy_compute_q");
    const size_t dest_ctx = idx_of("destroy_ctx");
    ASSERT_TRUE(sync_comp != std::string::npos);
    ASSERT_EQ(sync_copy, std::string::npos);  // wedged BCS0 must not block shutdown
    ASSERT_TRUE(dest_fence != std::string::npos && sync_comp < dest_fence);
    ASSERT_TRUE(dest_q != std::string::npos && dest_fence < dest_q);
    ASSERT_TRUE(dest_ctx != std::string::npos && dest_q < dest_ctx);
  }

  // 3. Healthy (non-demoted) shutdown drains BOTH compute_queue and copy_queue before destroy,
  //    and copy_regions_sync fails over on BCS0 execute failure too.
  {
    FaultInjectingOpsState st;
    ZeContext ctx;
    ASSERT_TRUE(ctx.init_with_ops_for_test(info, st.context_token, st.compute_queue_token,
                                           st.copy_queue_token, &FaultInjectingOpsState::ops(), &st)
                    .ok());
    st.lifecycle_events.clear();
    ctx.shutdown();
    auto idx_of = [&](const std::string& ev) -> size_t {
      for (size_t i = 0; i < st.lifecycle_events.size(); ++i) {
        if (st.lifecycle_events[i] == ev) return i;
      }
      return std::string::npos;
    };
    const size_t sync_comp = idx_of("sync_compute_q");
    const size_t sync_copy = idx_of("sync_copy_q");
    const size_t dest_fence = idx_of("destroy_fence");
    ASSERT_TRUE(sync_comp != std::string::npos && sync_copy != std::string::npos);
    ASSERT_TRUE(dest_fence != std::string::npos);
    ASSERT_TRUE(sync_comp < dest_fence && sync_copy < dest_fence);
  }

  // 4. BCS0 execute_cmd_lists failure on copy_regions_sync demotes and retries on CCS0.
  {
    FaultInjectingOpsState st;
    st.copy_execute_rc = kZeResultErrorDeviceLost;
    ZeContext ctx;
    ASSERT_TRUE(ctx.init_with_ops_for_test(info, st.context_token, st.compute_queue_token,
                                           st.copy_queue_token, &FaultInjectingOpsState::ops(), &st)
                    .ok());
    std::vector<uint8_t> s1(512u, 0x33u), d1(512u, 0x00u);
    std::vector<CopyRegion> regs = {{d1.data(), s1.data(), s1.size()}};
    ASSERT_TRUE(ctx.copy_regions_sync(regs).ok());
    ASSERT_TRUE(ctx.copy_demoted_to_compute());
    ASSERT_EQ(std::memcmp(d1.data(), s1.data(), s1.size()), 0);
    ctx.shutdown();
  }
}

ARCJET_TEST(v30_slice3a_arena_alloc_options_transient_non_keeper) {
  using namespace arcjet::runtime;
  constexpr uint64_t kMiB = 1024ULL * 1024ULL;
  const uint64_t min_auto = kDefaultKeeperAutoMinBytes;

  ArenaAllocOptions transient{};
  transient.zero_fill = false;
  transient.allow_keeper = false;
  transient.persistent = false;
  transient.slab_name = "vision_weights";

  // allow_keeper=false MUST block keeper leasing even for >= 128 MiB named slabs!
  ASSERT_TRUE(!should_lease_from_keeper(852ULL * kMiB, transient, min_auto));
  ASSERT_TRUE(!should_lease_from_keeper(256ULL * kMiB, transient, min_auto));

  ArenaAllocOptions persistent{};
  persistent.zero_fill = true;
  persistent.allow_keeper = true;
  persistent.persistent = true;
  ASSERT_TRUE(should_lease_from_keeper(256ULL * kMiB, persistent, min_auto));
  ASSERT_TRUE(!should_lease_from_keeper(64ULL * kMiB, persistent, min_auto));
}

ARCJET_TEST(v30_fix_async_copy_pipeline_bcs0_to_ccs0_failover_ordinal_and_fence_safety) {
  using namespace arcjet::runtime;
  DeviceInfo info{};
  info.name = "Fake Arc Pro 140T";
  info.compute_queue_ordinal = 0u;
  info.copy_queue_ordinal = 1u;

  // 1. AsyncCopyPipeline created while BCS0 is active; then copy_sync() fails over BCS0->CCS0.
  //    Subsequent AsyncCopyPipeline submissions MUST rebuild on CCS0 with ZERO ordinal or fence
  //    mismatches (NEVER submitting BCS0 CL + BCS0 fence onto CCS0)!
  {
    FaultInjectingOpsState st;
    ZeContext ctx;
    ASSERT_TRUE(ctx.init_with_ops_for_test(info, st.context_token, st.compute_queue_token,
                                           st.copy_queue_token, &FaultInjectingOpsState::ops(), &st)
                    .ok());
    AsyncCopyPipeline pipe;
    ASSERT_TRUE(pipe.init(&ctx).ok());
    ASSERT_TRUE(!pipe.bound_to_compute());
    ASSERT_EQ(pipe.bound_queue_ordinal(), 1u);

    std::vector<uint8_t> src0(512u, 0x11u), dst0(512u, 0u);
    CopyRegion reg0{dst0.data(), src0.data(), src0.size()};
    ASSERT_TRUE(pipe.submit_batch(0u, &reg0, 1u).ok());
    ASSERT_TRUE(pipe.wait_slot(0u).ok());
    ASSERT_EQ(std::memcmp(dst0.data(), src0.data(), src0.size()), 0);
    ASSERT_EQ(st.ordinal_mismatches, 0ULL);
    ASSERT_EQ(st.fence_queue_mismatches, 0ULL);
    ASSERT_EQ(ctx.bcs0_submits(), 1ULL);

    // Trigger BCS0->CCS0 failover via copy_sync().
    st.copy_sync_rc = kZeResultErrorDeviceLost;
    std::vector<uint8_t> s_sync(256u, 0x22u), d_sync(256u, 0u);
    ASSERT_TRUE(ctx.copy_sync(d_sync.data(), s_sync.data(), s_sync.size()).ok());
    ASSERT_TRUE(ctx.copy_demoted_to_compute());
    ASSERT_EQ(st.ordinal_mismatches, 0ULL);
    ASSERT_EQ(st.fence_queue_mismatches, 0ULL);

    // Now submit BOTH AsyncCopyPipeline slots after failover: MUST rebuild on CCS0 with 0 mismatches!
    std::vector<uint8_t> src1(512u, 0x33u), dst1(512u, 0u);
    std::vector<uint8_t> src2(512u, 0x44u), dst2(512u, 0u);
    CopyRegion reg1{dst1.data(), src1.data(), src1.size()};
    CopyRegion reg2{dst2.data(), src2.data(), src2.size()};
    ASSERT_TRUE(pipe.submit_batch(0u, &reg1, 1u).ok());
    ASSERT_TRUE(pipe.submit_batch(1u, &reg2, 1u).ok());
    ASSERT_TRUE(pipe.wait_all().ok());
    ASSERT_TRUE(pipe.bound_to_compute());
    ASSERT_EQ(pipe.bound_queue_ordinal(), 0u);
    ASSERT_EQ(st.ordinal_mismatches, 0ULL);
    ASSERT_EQ(st.fence_queue_mismatches, 0ULL);
    ASSERT_EQ(std::memcmp(dst1.data(), src1.data(), src1.size()), 0);
    ASSERT_EQ(std::memcmp(dst2.data(), src2.data(), src2.size()), 0);

    pipe.shutdown();
    ctx.shutdown();
  }

  // 2. Direct BCS0 execute failure inside AsyncCopyPipeline::submit_batch() triggers CCS0 rebuild
  //    and succeeds with 0 ordinal/fence mismatches.
  {
    FaultInjectingOpsState st;
    st.copy_execute_rc = kZeResultErrorDeviceLost;
    ZeContext ctx;
    ASSERT_TRUE(ctx.init_with_ops_for_test(info, st.context_token, st.compute_queue_token,
                                           st.copy_queue_token, &FaultInjectingOpsState::ops(), &st)
                    .ok());
    AsyncCopyPipeline pipe;
    ASSERT_TRUE(pipe.init(&ctx).ok());
    std::vector<uint8_t> src(512u, 0x7Au), dst(512u, 0u);
    CopyRegion reg{dst.data(), src.data(), src.size()};
    ASSERT_TRUE(pipe.submit_batch(0u, &reg, 1u).ok());
    ASSERT_TRUE(pipe.wait_all().ok());
    ASSERT_TRUE(ctx.copy_demoted_to_compute());
    ASSERT_TRUE(pipe.bound_to_compute());
    ASSERT_EQ(st.ordinal_mismatches, 0ULL);
    ASSERT_EQ(st.fence_queue_mismatches, 0ULL);
    ASSERT_EQ(std::memcmp(dst.data(), src.data(), src.size()), 0);
    pipe.shutdown();
    ctx.shutdown();
  }

  // 3. copy_sync_on_compute / upload_to_device_on_compute / download_from_device_on_compute
  //    MUST incur literally ZERO BCS0 submits!
  {
    FaultInjectingOpsState st;
    ZeContext ctx;
    ASSERT_TRUE(ctx.init_with_ops_for_test(info, st.context_token, st.compute_queue_token,
                                           st.copy_queue_token, &FaultInjectingOpsState::ops(), &st)
                    .ok());
    ZeArenaAllocator alloc;
    ASSERT_TRUE(alloc.init(&ctx).ok());
    std::vector<uint8_t> a(256u, 0x55u), b(256u, 0u), c(256u, 0u);
    ASSERT_TRUE(alloc.upload_to_device_on_compute(b.data(), a.data(), a.size()).ok());
    ASSERT_TRUE(alloc.download_from_device_on_compute(c.data(), b.data(), b.size()).ok());
    ASSERT_EQ(ctx.bcs0_submits(), 0ULL);
    ASSERT_EQ(ctx.ccs0_copy_submits(), 2ULL);
    ASSERT_EQ(st.copy_queue_submits, 0ULL);
    ASSERT_EQ(st.compute_queue_submits, 2ULL);
    ASSERT_EQ(std::memcmp(c.data(), a.data(), a.size()), 0);
    alloc.shutdown();
    ctx.shutdown();
  }
}

ARCJET_TEST(v30_fix_device_alloc_error_classification_device_lost_vs_oom) {
  using namespace arcjet::runtime;
  // Pure classifier check: ONLY OUT_OF_HOST_MEMORY / OUT_OF_DEVICE_MEMORY -> OUT_OF_MEMORY.
  ASSERT_EQ(classify_ze_alloc_error(kZeResultErrorOutOfHostMemory),
            arcjet::ErrorCode::OUT_OF_MEMORY);
  ASSERT_EQ(classify_ze_alloc_error(kZeResultErrorOutOfDeviceMemory),
            arcjet::ErrorCode::OUT_OF_MEMORY);
  ASSERT_EQ(classify_ze_alloc_error(kZeResultErrorDeviceLost), arcjet::ErrorCode::GPU_ERROR);
  ASSERT_EQ(classify_ze_alloc_error(kZeResultErrorUnsupportedFeature),
            arcjet::ErrorCode::GPU_ERROR);
  ASSERT_EQ(classify_ze_alloc_error(0x78000001u), arcjet::ErrorCode::GPU_ERROR);

  // End-to-end < 32 MiB allocation through ZeArenaAllocator::allocate_arena():
  // DEVICE_LOST (0x70000001) MUST return GPU_ERROR (never OUT_OF_MEMORY -> HTTP 500, NOT 503).
  DeviceInfo info{};
  info.name = "Fake Arc Pro 140T";
  info.compute_queue_ordinal = 0u;
  info.copy_queue_ordinal = 1u;

  FaultInjectingOpsState st;
  ZeContext ctx;
  ASSERT_TRUE(ctx.init_with_ops_for_test(info, st.context_token, st.compute_queue_token,
                                         st.copy_queue_token, &FaultInjectingOpsState::ops(), &st)
                  .ok());
  ZeArenaAllocator alloc;
  ASSERT_TRUE(alloc.init(&ctx).ok());

  ArenaAllocOptions vision_opts{};
  vision_opts.zero_fill = false;
  vision_opts.allow_keeper = false;
  vision_opts.persistent = false;

  st.alloc_device_rc = kZeResultErrorDeviceLost;
  auto r_lost = alloc.allocate_arena(16ULL * 1024 * 1024, vision_opts);
  ASSERT_TRUE(!r_lost.ok());
  ASSERT_EQ(r_lost.error(), arcjet::ErrorCode::GPU_ERROR);
  ASSERT_TRUE(r_lost.message().find("70000001") != std::string::npos);

  st.alloc_device_rc = kZeResultErrorOutOfDeviceMemory;
  auto r_oom_dev = alloc.allocate_arena(16ULL * 1024 * 1024, vision_opts);
  ASSERT_TRUE(!r_oom_dev.ok());
  ASSERT_EQ(r_oom_dev.error(), arcjet::ErrorCode::OUT_OF_MEMORY);

  st.alloc_device_rc = kZeResultErrorOutOfHostMemory;
  auto r_oom_host = alloc.allocate_arena(16ULL * 1024 * 1024, vision_opts);
  ASSERT_TRUE(!r_oom_host.ok());
  ASSERT_EQ(r_oom_host.error(), arcjet::ErrorCode::OUT_OF_MEMORY);

  // Successful persistent vs transient accounting + free_persistent_arenas leaves Vision intact!
  st.alloc_device_rc = kZeResultSuccess;
  auto r_vis = alloc.allocate_arena(16ULL * 1024 * 1024, vision_opts);
  ASSERT_TRUE(r_vis.ok());
  ArenaAllocOptions llm_opts{};
  llm_opts.zero_fill = false;
  llm_opts.persistent = true;
  auto r_llm = alloc.allocate_arena(8ULL * 1024 * 1024, llm_opts);
  ASSERT_TRUE(r_llm.ok());
  ASSERT_EQ(alloc.total_device_bytes(), 24ULL * 1024 * 1024);
  ASSERT_EQ(alloc.total_persistent_device_bytes(), 8ULL * 1024 * 1024);
  alloc.free_persistent_arenas();
  ASSERT_EQ(alloc.total_persistent_device_bytes(), 0ULL);
  ASSERT_EQ(alloc.total_device_bytes(), 16ULL * 1024 * 1024);  // Vision arena untouched!
  alloc.free_device_arena(r_vis.value());
  ASSERT_EQ(alloc.total_device_bytes(), 0ULL);

  alloc.shutdown();
  ctx.shutdown();
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
