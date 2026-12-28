#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#include "arcjet/types.h"

#ifdef ARCJET_ENABLE_GPU
#include <level_zero/ze_api.h>
#endif

namespace arcjet::runtime {

/// Hardware device metadata queried from Intel Level Zero.
struct DeviceInfo {
  std::string name;
  uint32_t vendor_id = 0;
  uint32_t device_id = 0;
  uint32_t num_slices = 0;
  uint32_t num_subslices_per_slice = 0;
  uint32_t num_eus_per_subslice = 0;
  uint32_t num_threads_per_eu = 0;
  uint32_t simd_width = 0;
  uint64_t max_mem_alloc_size = 0;
  uint32_t compute_queue_ordinal = 0;
  uint32_t copy_queue_ordinal = 0;
};

/// Level Zero Counter-Based Event ABI constants (core L0 1.15+ & ZEX experimental).
inline constexpr uint32_t kZeStructureTypeEventCounterBasedDesc = 0x0002003Au;
inline constexpr uint32_t kZexStructureTypeCounterBasedEventDesc = 0x0003001Cu;
inline constexpr uint32_t kZeEventCounterBasedFlagImmediate = 1u << 0;
inline constexpr uint32_t kZeEventCounterBasedFlagNonImmediate = 1u << 1;
inline constexpr uint32_t kZeEventCounterBasedFlagHostVisible = 1u << 2;

/// Compute the Counter-Based Event descriptor flags and signalScope for a given configuration.
/// Device-only CB events use `signalScope = 0` to avoid unnecessary DC/L3 cache flushes.
struct CounterBasedEventConfig {
  uint32_t flags = 0;
  uint32_t signal_scope = 0;
  uint32_t wait_scope = 0;
};

constexpr CounterBasedEventConfig make_cb_event_config(bool host_visible,
                                                       bool non_immediate = true) noexcept {
  CounterBasedEventConfig cfg{};
  cfg.flags = (non_immediate ? kZeEventCounterBasedFlagNonImmediate
                             : kZeEventCounterBasedFlagImmediate) |
              (host_visible ? kZeEventCounterBasedFlagHostVisible : 0u);
  // ZE_EVENT_SCOPE_FLAG_HOST == 1u << 2 (0x4); 0u avoids DC/L3 flush on device-only barriers.
  cfg.signal_scope = host_visible ? (1u << 2) : 0u;
  cfg.wait_scope = host_visible ? (1u << 2) : 0u;
  return cfg;
}

/// Contiguous memory copy descriptor for batched copy_queue submissions.
struct CopyRegion {
  void* dst = nullptr;
  const void* src = nullptr;
  size_t bytes = 0;
};

/// Level Zero status code (`0` == `ZE_RESULT_SUCCESS`), usable on CPU-only host builds.
using ZeResultCode = uint32_t;
inline constexpr ZeResultCode kZeResultSuccess = 0u;
inline constexpr ZeResultCode kZeResultErrorDeviceLost = 0x70000001u;
inline constexpr ZeResultCode kZeResultErrorOutOfHostMemory = 0x70000002u;
inline constexpr ZeResultCode kZeResultErrorOutOfDeviceMemory = 0x70000003u;
inline constexpr ZeResultCode kZeResultErrorUnsupportedFeature = 0x7800000Au;
inline constexpr ZeResultCode kZeResultErrorUnsupportedSize = 0x7800000Bu;

/// Internal command-list / queue / fence ops seam for `ZeContext` and `ZeArenaAllocator`.
/// Production GPU builds bind `LevelZeroCommandOps`; host and GPU tests bind a
/// fault-injecting adapter to verify `CCS0` routing, `BCS0->CCS0` failover, hex diagnostics,
/// handle cleanup, and bounded shutdown drain deterministically.
struct ZeCommandOps {
  ZeResultCode (*create_cmd_list)(void* ud, uint32_t queue_ordinal, void** out_cl) = nullptr;
  ZeResultCode (*destroy_cmd_list)(void* ud, void* cl) = nullptr;
  ZeResultCode (*reset_cmd_list)(void* ud, void* cl) = nullptr;
  ZeResultCode (*append_memory_copy)(void* ud,
                                     void* cl,
                                     void* dst,
                                     const void* src,
                                     size_t bytes) = nullptr;
  ZeResultCode (*append_memory_fill)(void* ud,
                                     void* cl,
                                     void* dst,
                                     const void* pattern,
                                     size_t pattern_size,
                                     size_t bytes) = nullptr;
  ZeResultCode (*close_cmd_list)(void* ud, void* cl) = nullptr;
  ZeResultCode (*create_fence)(void* ud, void* queue, void** out_fence) = nullptr;
  ZeResultCode (*destroy_fence)(void* ud, void* fence) = nullptr;
  ZeResultCode (*reset_fence)(void* ud, void* fence) = nullptr;
  ZeResultCode (*execute_cmd_lists)(void* ud, void* queue, void* cl, void* fence) = nullptr;
  ZeResultCode (*fence_host_sync)(void* ud, void* fence, uint64_t timeout_ns) = nullptr;
  ZeResultCode (*queue_sync)(void* ud, void* queue, uint64_t timeout_ns) = nullptr;
  ZeResultCode (*destroy_queue)(void* ud, void* queue) = nullptr;
  ZeResultCode (*destroy_context)(void* ud, void* context) = nullptr;
  ZeResultCode (*alloc_device)(void* ud, size_t bytes, size_t alignment, void** out_ptr) = nullptr;
  ZeResultCode (*free_device)(void* ud, void* ptr) = nullptr;
};

/// Format a Level Zero call failure with exact hexadecimal `ze_result_t`.
std::string format_ze_error(const char* call, ZeResultCode rc);

/// Direct Intel Level Zero device/context/queue/regular-command-list manager.
/// Per ADR-0001: NEVER creates Immediate Command Lists.
class ZeContext {
 public:
  ZeContext() = default;
  ~ZeContext();

  ZeContext(const ZeContext&) = delete;
  ZeContext& operator=(const ZeContext&) = delete;

  /// Strict boolean env parser (`1/true/on` vs `0/false/off`, case-insensitive).
  /// Logs a one-time warning and returns `default_val` on unrecognized non-empty strings.
  static bool parse_bool_env(const char* name,
                             const char* val,
                             bool default_val,
                             bool* is_valid_out = nullptr);

  /// True when `ARCJET_CB_EVENTS` is explicitly enabled (default OFF until NAS A/B).
  static bool cb_events_enabled();

  /// Default compile-time switches for opt-in Intel NEO runtime toggles (v21-T4.1 / V21-P1).
  static constexpr bool kDefaultKmdWaitEnabled = false;
  static constexpr bool kDefaultNeoNoCcsEnabled = false;
  static constexpr bool kDefaultNeoNoUsmPoolEnabled = false;

  /// Opt-in NEO runtime toggle parsers (`ARCJET_KMD_WAIT`, `ARCJET_NEO_NO_CCS`,
  /// `ARCJET_NEO_NO_USM_POOL`, `ARCJET_ZE_COPY_ON_COMPUTE`).
  static bool kmd_wait_enabled();
  static bool neo_no_ccs_enabled();
  static bool neo_no_usm_pool_enabled();
  static bool copy_on_compute_enabled();

  /// Apply enabled Intel NEO debug environment flags via `setenv(..., /*overwrite=*/0)` before
  /// `zeInit()` so explicit operator environment settings always take precedence.
  /// NEVER sets `EnableDirectSubmission=1`. Safe to call on CPU-only host builds.
  static void apply_neo_env_toggles() noexcept;

  /// Initialize Level Zero, select Intel Arc GPU (preferring 8086:7d51), and create
  /// compute + copy queues and reusable Regular Command Lists.
  Result<void> init();

  /// Test-only seam initializer binding a custom `ZeCommandOps` adapter so host and GPU tests
  /// can inject deterministic faults into copy/prefault/shutdown paths.
  Result<void> init_with_ops_for_test(const DeviceInfo& info,
                                      void* context_handle,
                                      void* compute_queue_handle,
                                      void* copy_queue_handle,
                                      const ZeCommandOps* ops,
                                      void* ops_ud,
                                      bool force_copy_on_compute = false);

  /// Best-effort bounded synchronization of compute and non-demoted copy queues.
  /// Idempotent; called by `ZeDeviceSession::shutdown()` BEFORE freeing arenas/modules and by
  /// `ZeContext::shutdown()` BEFORE destroying handles.
  void drain_queues() noexcept;

  /// Release all Level Zero handles cleanly.
  void shutdown() noexcept;

  /// Register a callback invoked right before `zeContextDestroy(context_)` so module-level
  /// context-keyed `USM_Device` workspace caches can free their buffers while the context is
  /// still alive (eliminating both leaks and stale handle reuse across multi-context processes).
  using PreDestroyHook = void (*)(void* ze_context_handle) noexcept;
  static void register_pre_destroy_hook(PreDestroyHook hook) noexcept;

  bool is_initialized() const noexcept { return initialized_; }
  const DeviceInfo& device_info() const noexcept { return info_; }

  /// Reset the primary regular command list for recording a new batch of dispatches.
  Result<void> reset_cmd_list();

  /// Append a global memory/execution barrier to the primary regular command list.
  Result<void> append_barrier(void* cmd_list = nullptr);

  /// Close, execute on the compute queue, and synchronize the primary regular command list.
  Result<void> submit_and_sync();

  /// Execute a blocking memory copy using the active copy queue (auto-failing over `BCS0->CCS0`).
  Result<void> copy_sync(void* dst, const void* src, size_t bytes);

  /// Execute a blocking memory copy explicitly on the compute queue (`CCS0`).
  Result<void> copy_sync_on_compute(void* dst, const void* src, size_t bytes);

  /// Execute a batched blocking memory copy of `count` regions in ONE regular copy command list
  /// submission + single fence wait (eliminating per-section submit/fence stalls).
  Result<void> copy_regions_sync(const CopyRegion* regions, size_t count);
  Result<void> copy_regions_sync(const std::vector<CopyRegion>& regions);

  /// True once `copy_queue` (`BCS0`) has failed and synchronous copies were demoted to `CCS0`.
  bool copy_demoted_to_compute() const noexcept {
    return copy_demoted_to_compute_.load(std::memory_order_acquire);
  }
  bool copy_uses_compute_queue() const noexcept {
    return copy_uses_compute_queue_.load(std::memory_order_acquire);
  }
  uint32_t active_copy_queue_ordinal() const noexcept {
    return copy_uses_compute_queue_.load(std::memory_order_acquire) ? info_.compute_queue_ordinal
                                                                    : info_.copy_queue_ordinal;
  }

  /// Monotonic submission counters distinguishing dedicated `BCS0` copy-queue submits from
  /// `CCS0` compute-queue copy submits (used to verify zero-`BCS0` Vision paths).
  uint64_t bcs0_submits() const noexcept { return bcs0_submits_.load(std::memory_order_relaxed); }
  uint64_t ccs0_copy_submits() const noexcept {
    return ccs0_copy_submits_.load(std::memory_order_relaxed);
  }

  /// Internal seam accessors for `ZeArenaAllocator`.
  const ZeCommandOps* command_ops() const noexcept { return cmd_ops_; }
  void* command_ops_ud() const noexcept { return cmd_ops_ud_; }
  void* compute_queue_opaque() const noexcept { return compute_queue_opaque_; }
  void* copy_queue_opaque() const noexcept {
    return copy_uses_compute_queue_.load(std::memory_order_acquire) ? compute_queue_opaque_
                                                                    : copy_queue_opaque_;
  }

  /// Dynamically resolved `zexDriverImportExternalPointer` / `zexDriverReleaseImportedPointer`
  /// support for zero-overhead staging buffer and hugepage arena registration.
  bool has_external_pointer_import() const noexcept;
  bool import_external_pointer(void* ptr, size_t bytes) noexcept;
  bool release_imported_pointer(void* ptr) noexcept;

  /// Dynamically resolved Counter-Based Event support (`zeEventCounterBasedCreate` /
  /// `zexCounterBasedEventCreate2`). Returns false cleanly on CPU-only or older drivers.
  /// Regular command lists must pass `non_immediate = true` and `ZE_COMMAND_LIST_FLAG_IN_ORDER`.
  bool has_counter_based_events() const noexcept;
  bool create_counter_based_event(void** out_event,
                                  bool host_visible = false,
                                  bool non_immediate = true) noexcept;

  /// Opaque primary regular command list handle (`ze_command_list_handle_t`).
  void* primary_cmd_list() const noexcept;

#ifdef ARCJET_ENABLE_GPU
  ze_driver_handle_t driver() const noexcept { return driver_; }
  ze_device_handle_t device() const noexcept { return device_; }
  ze_context_handle_t context() const noexcept {
    return static_cast<ze_context_handle_t>(context_opaque_);
  }
  ze_command_queue_handle_t compute_queue() const noexcept {
    return static_cast<ze_command_queue_handle_t>(compute_queue_opaque_);
  }
  ze_command_queue_handle_t copy_queue() const noexcept {
    return static_cast<ze_command_queue_handle_t>(copy_queue_opaque());
  }
  ze_command_list_handle_t ze_primary_cmd_list() const noexcept { return compute_cmd_list_; }
  ze_command_list_handle_t ze_copy_cmd_list() const noexcept {
    return static_cast<ze_command_list_handle_t>(copy_cmd_list_opaque_);
  }
#endif

 private:
  friend class AsyncCopyPipeline;

  Result<void> copy_regions_sync_locked(const CopyRegion* regions,
                                        size_t count,
                                        bool force_compute);
  void demote_copy_to_compute_locked() noexcept;
  void record_copy_submit(bool on_compute) noexcept {
    if (on_compute) {
      ccs0_copy_submits_.fetch_add(1ULL, std::memory_order_relaxed);
    } else {
      bcs0_submits_.fetch_add(1ULL, std::memory_order_relaxed);
    }
  }

  bool initialized_ = false;
  DeviceInfo info_{};
  mutable std::mutex copy_mu_;
  std::atomic<bool> copy_uses_compute_queue_{false};
  std::atomic<bool> copy_demoted_to_compute_{false};
  std::atomic<uint64_t> bcs0_submits_{0};
  std::atomic<uint64_t> ccs0_copy_submits_{0};
  const ZeCommandOps* cmd_ops_ = nullptr;
  void* cmd_ops_ud_ = nullptr;
  void* context_opaque_ = nullptr;
  void* compute_queue_opaque_ = nullptr;
  void* copy_queue_opaque_ = nullptr;
  void* copy_cmd_list_opaque_ = nullptr;
  void* copy_fence_opaque_ = nullptr;
  void* compute_copy_cl_opaque_ = nullptr;
  void* compute_copy_fence_opaque_ = nullptr;

#ifdef ARCJET_ENABLE_GPU
  using FnImportExtPtr = ze_result_t (*)(ze_driver_handle_t, void*, size_t);
  using FnReleaseExtPtr = ze_result_t (*)(ze_driver_handle_t, void*);
  using FnCbEventCreate = ze_result_t (*)(ze_context_handle_t,
                                          ze_device_handle_t,
                                          const void*,
                                          ze_event_handle_t*);

  ze_driver_handle_t driver_ = nullptr;
  ze_device_handle_t device_ = nullptr;
  ze_command_list_handle_t compute_cmd_list_ = nullptr;
  ze_fence_handle_t compute_fence_ = nullptr;
  FnImportExtPtr fn_import_ext_ptr_ = nullptr;
  FnReleaseExtPtr fn_release_ext_ptr_ = nullptr;
  FnCbEventCreate fn_cb_event_create_ = nullptr;
  FnCbEventCreate fn_zex_cb_event_create2_ = nullptr;
#endif
};

/// RAII guard for `ZeContext::import_external_pointer` / `release_imported_pointer`.
/// Gracefully becomes a no-op when external pointer import is unsupported or on CPU-only builds.
/// Lifetime requirement: callers MUST synchronize any in-flight GPU work referencing `ptr` (e.g.,
/// call `AsyncCopyPipeline::wait_all()`) BEFORE destroying `ExternalPointerGuard`, and MUST destroy
/// `ExternalPointerGuard` BEFORE freeing the underlying host buffer.
class ExternalPointerGuard {
 public:
  ExternalPointerGuard() = default;
  ExternalPointerGuard(ZeContext* ctx, void* ptr, size_t bytes) noexcept;
  ~ExternalPointerGuard();

  ExternalPointerGuard(const ExternalPointerGuard&) = delete;
  ExternalPointerGuard& operator=(const ExternalPointerGuard&) = delete;

  ExternalPointerGuard(ExternalPointerGuard&& other) noexcept;
  ExternalPointerGuard& operator=(ExternalPointerGuard&& other) noexcept;

  void release() noexcept;
  bool is_imported() const noexcept { return imported_; }
  void* ptr() const noexcept { return ptr_; }

 private:
  ZeContext* ctx_ = nullptr;
  void* ptr_ = nullptr;
  bool imported_ = false;
};

/// Double-buffered asynchronous `copy_queue` pipeline using 2 alternating Regular Command Lists
/// and fences (ADR-0001: NEVER Immediate CLs) so H2D DMA overlaps NVMe reads.
/// Lifetime requirement: call `wait_all()` before destroying any `ExternalPointerGuard` or freeing
/// any host staging buffer referenced by an in-flight copy batch.
class AsyncCopyPipeline {
 public:
  static constexpr uint32_t kSlots = 2u;

  AsyncCopyPipeline() = default;
  ~AsyncCopyPipeline();

  AsyncCopyPipeline(const AsyncCopyPipeline&) = delete;
  AsyncCopyPipeline& operator=(const AsyncCopyPipeline&) = delete;

  Result<void> init(ZeContext* ctx);
  void shutdown() noexcept;

  bool is_initialized() const noexcept { return initialized_; }
  bool slot_in_flight(uint32_t slot) const noexcept;

  /// Submit a batch of copy regions on `slot` (`0` or `1`). If `slot` already has an in-flight
  /// submission, waits for it to finish before resetting and re-recording.
  Result<void> submit_batch(uint32_t slot, const CopyRegion* regions, size_t count);
  Result<void> submit_batch(uint32_t slot, const std::vector<CopyRegion>& regions);

  Result<void> wait_slot(uint32_t slot);
  Result<void> wait_all();

  /// Queue ordinal currently bound to this pipeline's command lists and fences (diagnostics/tests).
  uint32_t bound_queue_ordinal() const noexcept { return bound_queue_ordinal_; }
  bool bound_to_compute() const noexcept { return bound_to_compute_; }

 private:
  void destroy_handles_locked() noexcept;
  Result<void> create_handles_locked();
  Result<void> rebuild_for_compute_locked();
  Result<void> record_and_execute_locked(uint32_t slot, const CopyRegion* regions, size_t count);

  ZeContext* ctx_ = nullptr;
  bool initialized_ = false;
  bool bound_to_compute_ = false;
  uint32_t bound_queue_ordinal_ = 0u;
  void* bound_queue_opaque_ = nullptr;
  bool in_flight_[kSlots] = {false, false};
  void* cmd_lists_opaque_[kSlots] = {nullptr, nullptr};
  void* fences_opaque_[kSlots] = {nullptr, nullptr};
};

}  // namespace arcjet::runtime
