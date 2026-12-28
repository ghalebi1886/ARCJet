#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "arcjet/types.h"
#include "ze_arena.h"
#include "ze_context.h"
#include "ze_module.h"

#ifdef ARCJET_ENABLE_GPU
#include <level_zero/ze_api.h>
#endif

namespace arcjet::runtime {

/// Cacheline-aligned 64-byte `USM_Host` uniform struct shared between CPU and pre-recorded
/// GPU command lists so unmodified command lists can replay verbatim with zero rebuilds.
struct alignas(64) DecodeStepUniform {
  uint32_t token_id = 0;
  uint32_t seq_pos = 0;
  uint32_t kv_len = 0;
  uint32_t n_pool = 0;
  uint32_t engram_slot = 0;
  uint32_t step_seq = 0;
  uint32_t flags = 0;
  uint32_t reserved[9] = {};
};

static_assert(sizeof(DecodeStepUniform) == 64, "DecodeStepUniform must be exactly 64 bytes");
static_assert(alignof(DecodeStepUniform) == 64, "DecodeStepUniform must be 64-byte aligned");

/// Host-signaled Level Zero event for GPU-side synchronization inside a single pre-recorded
/// command list (e.g., overlapping async CPU work with early GPU layers without splitting
/// command-list submission).
class GpuHostEvent {
 public:
  GpuHostEvent() = default;
  ~GpuHostEvent();

  GpuHostEvent(const GpuHostEvent&) = delete;
  GpuHostEvent& operator=(const GpuHostEvent&) = delete;

  Result<void> init(ZeContext* ctx);
  void shutdown() noexcept;

  Result<void> reset_from_host();
  Result<void> signal_from_host();

  bool is_initialized() const noexcept { return initialized_; }
  void* raw_event() const noexcept;

 private:
  bool initialized_ = false;
#ifdef ARCJET_ENABLE_GPU
  ze_event_pool_handle_t pool_ = nullptr;
  ze_event_handle_t event_ = nullptr;
#endif
};

/// Model-agnostic Regular / Pre-Recorded Level Zero Command List wrapper supporting:
/// 1. Pure unmodified replay (`1 x zeCommandQueueExecuteCommandLists`, ~0.97 us/dispatch).
/// 2. In-place scalar argument mutation via `ZE_experimental_mutable_command_list`
///    (`zeCommandListGetNextCommandIdExp` + `zeCommandListUpdateMutableCommandsExp`) with
///    zero heap allocations during replay.
/// 3. Automatic fallback to standard Regular Command List if mutable extension is unavailable.
/// Per ADR-0001: NEVER creates Immediate Command Lists.
class PreRecordedCmdList {
 public:
  PreRecordedCmdList() = default;
  ~PreRecordedCmdList();

  PreRecordedCmdList(const PreRecordedCmdList&) = delete;
  PreRecordedCmdList& operator=(const PreRecordedCmdList&) = delete;

  /// Create a Regular Level Zero command list and dedicated fence.
  /// If `request_mutable == true`, requests `ZE_experimental_mutable_command_list` and falls
  /// back cleanly to a standard Regular Command List if the driver reports unsupported.
  Result<void> init(ZeContext* ctx, bool request_mutable = false);
  void shutdown() noexcept;

  bool is_initialized() const noexcept { return initialized_; }
  bool is_mutable() const noexcept { return is_mutable_; }
  bool is_closed() const noexcept { return closed_; }
  bool uses_cb_events() const noexcept { return uses_cb_events_; }
  size_t mutable_patch_count() const noexcept;

  /// Opaque `ze_command_list_handle_t`.
  void* raw_cmd_list() const noexcept;

  /// Reset the command list for fresh recording and clear any registered mutable arg patches.
  Result<void> reset();

  /// Close the command list after recording is finished.
  Result<void> close();

  /// Pre-allocate storage for `count` mutable argument patches to avoid any heap allocations
  /// during recording or replay.
  void reserve_mutable_patches(size_t count);

  /// Query the unique `commandId` for the next kernel command to be appended (mutable CL only).
  Result<uint64_t> next_mutable_command_id();

  /// Register a mutable `uint32_t` scalar argument patch targeting `cmd_id` at `arg_index`.
  /// `value_ptr` must remain valid across subsequent `commit_mutable_updates()` calls.
  Result<void> register_mutable_u32_arg(uint64_t cmd_id,
                                        uint32_t arg_index,
                                        const uint32_t* value_ptr);

  /// Append a global execution/memory barrier into this command list.
  /// When `ARCJET_CB_EVENTS=1` and supported by the driver, uses a Counter-Based Event barrier
  /// helper to avoid unnecessary DC/L3 flushes between command-list stages.
  Result<void> append_barrier();

  /// Append a memory copy (`USM_Host` <-> `USM_Device` or device-to-device) into this command list.
  Result<void> append_memcpy(void* dst, const void* src, size_t bytes);

  /// Append a GPU wait on a host-signaled `GpuHostEvent` into this command list.
  Result<void> append_wait_event(const GpuHostEvent& ev);

  /// Append a Level Zero global timestamp write (`zeCommandListAppendWriteGlobalTimestamp`).
  Result<void> append_write_global_timestamp(uint64_t* dst_ptr);

  /// Apply all registered mutable argument patches in-place (`zeCommandListUpdateMutableCommandsExp`
  /// + `zeCommandListClose`). Zero heap allocations. No-op if no patches are registered.
  Result<void> commit_mutable_updates();

  /// Submit the closed command list asynchronously (`zeFenceReset` + `1 x zeCommandQueueExecuteCommandLists`).
  /// Zero heap allocations.
  Result<void> execute_async();

  /// Synchronize on the dedicated fence (`zeFenceHostSynchronize`). Zero heap allocations.
  Result<void> wait_complete();

  /// Execute and wait to completion (`execute_async` + `wait_complete`). Zero heap allocations.
  Result<void> execute_sync();

 private:
  ZeContext* ctx_ = nullptr;
  bool initialized_ = false;
  bool is_mutable_ = false;
  bool closed_ = false;
  bool uses_cb_events_ = false;

#ifdef ARCJET_ENABLE_GPU
  ze_command_list_handle_t cmd_list_ = nullptr;
  ze_fence_handle_t fence_ = nullptr;
  ze_event_handle_t cb_barrier_event_ = nullptr;
  std::vector<ze_mutable_kernel_argument_exp_desc_t> mutable_args_;
#endif
};

/// Level Zero global timestamp profiler (`zeCommandListAppendWriteGlobalTimestamp`) writing
/// into a tiny `USM_Host` buffer for sub-microsecond per-stage GPU profiling (~52 ns ticks).
class GpuTimestampProfiler {
 public:
  GpuTimestampProfiler() = default;
  ~GpuTimestampProfiler();

  GpuTimestampProfiler(const GpuTimestampProfiler&) = delete;
  GpuTimestampProfiler& operator=(const GpuTimestampProfiler&) = delete;

  Result<void> init(ZeContext* ctx, ZeArenaAllocator* allocator, uint32_t max_slots = 512);
  void shutdown() noexcept;

  bool is_initialized() const noexcept { return slots_host_ != nullptr; }
  uint32_t max_slots() const noexcept { return max_slots_; }
  double tick_ns() const noexcept { return tick_ns_; }

  uint64_t* slot_ptr(uint32_t idx) noexcept {
    return (slots_host_ && idx < max_slots_) ? (slots_host_ + idx) : nullptr;
  }

  uint64_t raw_ticks(uint32_t idx) const noexcept {
    return (slots_host_ && idx < max_slots_) ? (slots_host_[idx] & timestamp_mask_) : 0ULL;
  }

  /// Compute elapsed microseconds between two recorded timestamp slots, handling valid-bit wrap.
  double elapsed_us(uint32_t start_slot, uint32_t end_slot) const noexcept;

 private:
  ZeArenaAllocator* allocator_ = nullptr;
  uint64_t* slots_host_ = nullptr;
  uint32_t max_slots_ = 0;
  double tick_ns_ = 1.0;
  uint64_t timestamp_mask_ = UINT64_MAX;
};

/// Preload the model-agnostic AOT `cmdlist_sync` OpenCL C module into `modules`.
Result<void> init_cmdlist_kernels(ZeModuleCache* modules);

}  // namespace arcjet::runtime
