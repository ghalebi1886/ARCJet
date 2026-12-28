#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "arcjet/format.h"
#include "arcjet/types.h"
#include "pde_census_planner.h"
#include "ze_context.h"

namespace arcjet::runtime {

/// Hard cumulative limit for `USM_Host` handoff allocations per ADR-0003 (`16 MiB`).
inline constexpr uint64_t kMaxHostHandoffTotalBytes = 16ULL * 1024 * 1024;

/// Default minimum host `MemAvailable` headroom guard per ADR-0003 (`6 GiB`).
inline constexpr uint64_t kDefaultMinHostHeadroomBytes = 6ULL * 1024 * 1024 * 1024;

/// Standard GPU virtual memory page granularities.
inline constexpr uint64_t kGpuPageSize64K = 64ULL * 1024;
inline constexpr uint64_t kGpuPageSize2M = 2ULL * 1024 * 1024;
inline constexpr uint64_t kGpuPageSize1G = 1024ULL * 1024 * 1024;

/// Default minimum arena size (`128 MiB`) for unnamed automatic `arcjet-arena-keeper` leasing
/// and anti-shrinker idle touches (prevents transient Vision/scratch buffers from pinning slabs).
inline constexpr uint64_t kDefaultKeeperAutoMinBytes = 128ULL * 1024 * 1024;

/// Default interval for optional 45s idle anti-shrinker GPU arena touch (`ARCJET_IDLE_TOUCH=1`).
inline constexpr int64_t kArenaIdleTouchIntervalMs = 45000;

/// Startup `64 MiB` GPU STREAM bandwidth warning threshold (`60.0 GB/s`).
inline constexpr double kArenaStreamWarnThresholdGbps = 60.0;

/// Allocation policy options for `ZeArenaAllocator::allocate_arena`.
struct ArenaAllocOptions {
  bool zero_fill = true;
  bool allow_keeper = true;
  bool persistent = true;
  const char* slab_name = nullptr;
};

/// Verified runtime telemetry for one allocated `USM_Device` arena.
struct ArenaPageInfo {
  void* base_ptr = nullptr;
  uint64_t requested_bytes = 0;
  uint64_t mapped_bytes = 0;
  uint64_t page_size_bytes = 0;
  uint64_t shmem_huge_delta_bytes = 0;
  bool resident = false;
  bool prefaulted = false;
  bool persistent = true;
  bool used_virtual_mem = false;
  bool used_hugepage_import = false;
  bool used_keeper_dmabuf = false;
  bool keeper_hit = false;
};

/// Generic strided address range used for exact distinct-page-touch accounting.
struct StridedSliceRegion {
  uint64_t base_addr = 0;
  uint64_t slice_bytes = 0;
  uint64_t stride_bytes = 0;
};

/// Process-wide thread-safe telemetry snapshot exposed on `/health`.
struct ArenaHealthTelemetry {
  std::string drm_driver = "unknown";
  double arena_read_gbps = 0.0;
  double min_arena_read_gbps = 0.0;
  double shmem_huge_coverage_ratio = 0.0;
  double pde_2m_coverage_ratio = 0.0;
  double buddy_order9_equiv_gib = 0.0;
  bool keeper_enabled = false;
  bool keeper_hit = false;
  bool copy_demoted_to_compute = false;
  uint64_t keeper_hits = 0;
  uint64_t keeper_imports = 0;
  uint64_t total_device_bytes = 0;
  uint64_t total_shmem_huge_bytes = 0;
  uint64_t idle_touch_runs = 0;
  uint64_t vmem_segment_count = 0;
  uint64_t vmem_repaired_segments = 0;
};

/// Query current host `MemAvailable` in bytes from `/proc/meminfo` (Linux).
/// Returns 0 if unavailable (e.g., non-Linux host).
uint64_t query_host_mem_available_bytes() noexcept;

/// Query current kernel `ShmemHugePages` in bytes from `/proc/meminfo` (Linux).
/// Tracks 2 MiB shmem hugepages backing `xe` / `i915` device allocations.
uint64_t query_host_shmem_huge_bytes() noexcept;

/// Parse `/proc/buddyinfo` text and compute free `>= 2 MiB`-equivalent contiguous host RAM in
/// bytes across order-9 (`2 MiB`) and order-10+ (`4 MiB+`) buddy blocks. Pure host-testable helper.
uint64_t parse_buddyinfo_order9_equiv_bytes(std::string_view buddyinfo_text,
                                            uint64_t host_page_size_bytes = 4096ULL) noexcept;

/// Query live host `/proc/buddyinfo` free `>= 2 MiB`-equivalent bytes (0 on non-Linux).
uint64_t query_host_buddy_order9_equiv_bytes() noexcept;

/// Normalize a sysfs driver link target (e.g. `"../../../bus/pci/drivers/xe"`) to `"xe"`,
/// `"i915"`, or `"unknown"`. Pure host-testable helper.
std::string classify_drm_driver_link(std::string_view link_target);

/// Detect active Intel DRM kernel driver from `/sys/class/drm/card*/device/driver` -> `"xe"`,
/// `"i915"`, or `"unknown"`.
std::string detect_drm_driver();

/// Round an arena request up to `page_size_bytes` without exceeding ADR-0002's `2 GiB` cap.
uint64_t round_up_arena_size_for_page(uint64_t requested_bytes, uint64_t page_size_bytes) noexcept;

/// Resolve minimum arena size in bytes for unnamed automatic `arcjet-arena-keeper` leasing
/// (`ARCJET_ARENA_KEEPER_MIN_MIB`, default `128` MiB, rounded up to `2 MiB` and clamped to
/// `[2 MiB, 2048 MiB]`). Pure overload accepts `env_val` directly for host unit testing.
uint64_t resolve_keeper_auto_min_bytes(const char* env_val,
                                       bool* is_valid_out = nullptr) noexcept;
uint64_t query_keeper_auto_min_bytes() noexcept;

/// Pure policy check: returns true iff an arena allocation of `mapped_bytes` with optional
/// `slab_name` should lease from `arcjet-arena-keeper`:
/// - Named slabs (`slab_name != nullptr && slab_name[0] != '\0'`): any `2 MiB`-aligned `<= 2 GiB`.
/// - Unnamed auto-leased slabs: requires `mapped_bytes >= keeper_auto_min_bytes` (`128 MiB`
///   default) AND `2 MiB`-aligned `<= 2 GiB`, preventing transient Vision/scratch buffers from
///   pinning slabs forever in the keeper daemon.
bool should_lease_from_keeper(uint64_t mapped_bytes,
                              const char* slab_name,
                              uint64_t keeper_auto_min_bytes) noexcept;
bool should_lease_from_keeper(uint64_t mapped_bytes,
                              const ArenaAllocOptions& opts,
                              uint64_t keeper_auto_min_bytes) noexcept;

/// Compute aggregate 2 MiB hugepage coverage ratio (`[0.0, 1.0]`) across `arenas`.
/// Returns `0.0` when total mapped bytes is zero.
double compute_hugepage_coverage_ratio(const std::vector<ArenaPageInfo>& arenas) noexcept;

/// Exact expected count of distinct `page_size_bytes` pages touched when selecting `num_active`
/// distinct items uniformly without replacement out of `num_items`, where item `i` reads every
/// region `[r.base_addr + i * r.stride_bytes, +r.slice_bytes)`.
double estimate_expected_distinct_pages(const std::vector<StridedSliceRegion>& regions,
                                        uint32_t num_items,
                                        uint32_t num_active,
                                        uint64_t page_size_bytes) noexcept;

/// Query whether opt-in zero-reboot 2 MiB hugetlb arena import (`ARCJET_HUGEPAGE_IMPORT`)
/// is enabled (default OFF until NAS A/B proves gain).
bool arena_hugepage_import_enabled();

/// Legacy env parser stub retained for test compatibility (`ARCJET_ARENA_THP_COLLAPSE`, default
/// OFF). Host `madvise()` on softpinned GPU PPGTT VAs is an `ENOMEM` no-op and has been removed in
/// favor of `arcjet-arena-keeper` same-device `DMA_BUF` persistence.
bool arena_thp_collapse_enabled();

/// Query whether opt-in 45s idle anti-shrinker GPU arena touch (`ARCJET_IDLE_TOUCH`, default OFF)
/// is enabled.
bool arena_idle_touch_enabled();

/// Query thread-safe process-wide arena, driver, hugepage, buddyinfo, and keeper telemetry.
ArenaHealthTelemetry query_arena_health_telemetry();

/// Replay the pre-recorded Regular Command List idle anti-shrinker touch across active
/// `ZeArenaAllocator` persistent arenas. Serialized under `touch_mu` against `shutdown()`.
Result<uint64_t> run_active_arena_idle_touch();

/// Classify a Level Zero memory allocation/residency failure `ze_result_t`:
/// ONLY `ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY` (`0x70000002`) and
/// `ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY` (`0x70000003`) map to `ErrorCode::OUT_OF_MEMORY`;
/// all other errors (such as `0x70000001` `ZE_RESULT_ERROR_DEVICE_LOST`) map to
/// `ErrorCode::GPU_ERROR`.
ErrorCode classify_ze_alloc_error(ZeResultCode rc) noexcept;

/// Validate a single `USM_Device` arena request against ADR-0001/0002 (`1 .. 2 GiB`).
Result<void> validate_arena_request_bytes(uint64_t byte_size);

/// Validate a `USM_Host` handoff allocation against ADR-0003 (`<= 16 MiB` cumulative).
Result<void> validate_host_handoff_bytes(uint64_t current_total_bytes, uint64_t request_bytes);

/// Validate that `mem_available_bytes - request_bytes >= min_headroom_bytes` (ADR-0003).
Result<void> validate_mem_headroom(uint64_t mem_available_bytes,
                                   uint64_t request_bytes,
                                   uint64_t min_headroom_bytes);

/// `USM_Device` (`<= 2 GiB`, largest GPU page size aligned & resident) and tiny `< 16 MiB`
/// `USM_Host` arena allocator. Per ADR-0001/0003: NEVER allocates weights in `USM_Host`/`USM_Shared`.
class ZeArenaAllocator {
 public:
  ZeArenaAllocator() = default;
  ~ZeArenaAllocator();

  ZeArenaAllocator(const ZeArenaAllocator&) = delete;
  ZeArenaAllocator& operator=(const ZeArenaAllocator&) = delete;

  Result<void> init(ZeContext* ctx,
                    uint64_t min_host_headroom_bytes = kDefaultMinHostHeadroomBytes);
  bool is_initialized() const noexcept;
  void shutdown() noexcept;

  /// Pre-check whether `total_additional_bytes` fits within the live `MemAvailable` headroom guard.
  Result<void> check_host_headroom(uint64_t total_additional_bytes) const;

  /// Query the largest GPU virtual page size supported by the active device for `byte_size`.
  uint64_t query_largest_device_page_size(uint64_t byte_size) const noexcept;

  /// Allocate (or import from `arcjet-arena-keeper` when `ARCJET_ARENA_KEEPER_SOCK` is set and
  /// `opts.allow_keeper` is true) a `USM_Device` arena (`byte_size <= 2 GiB`).
  Result<void*> allocate_arena(uint64_t byte_size, const ArenaAllocOptions& opts);

  /// Allocate (or import from `arcjet-arena-keeper` when `ARCJET_ARENA_KEEPER_SOCK` is set) a
  /// `USM_Device` arena (`byte_size <= 2 GiB`). Falls back cleanly to direct
  /// `zeMemAllocDevice(BIAS_CACHED)` whenever the keeper socket is unset or unavailable.
  Result<void*> allocate_arena(uint64_t byte_size,
                               bool zero_fill = true,
                               const char* slab_name = nullptr);

  /// Allocate a `USM_Device` arena (`byte_size <= 2 GiB`). Equivalent to
  /// `allocate_arena(byte_size, zero_fill, nullptr)`.
  Result<void*> alloc_device_arena(uint64_t byte_size, bool zero_fill = true);

  /// Allocate a tiny `USM_Host` handoff buffer (cumulative total strictly `<= 16 MiB`).
  Result<void*> alloc_host_handoff(uint64_t byte_size);

  /// Snapshot `/proc/meminfo` `ShmemHugePages` delta after populating a device arena, and run the
  /// `~1.5 ms` `64 MiB` read-only GPU STREAM micro-probe on Arena 1 right after weight upload.
  void record_arena_upload_complete(void* ptr) noexcept;

  /// Run a `64 MiB` read-only D2D GPU STREAM bandwidth micro-probe (`2 * bytes / elapsed`) against
  /// `arena_ptr` using a Regular Compute Command List (zero kernel circular dependencies, zero
  /// Immediate CLs, zero writes to `arena_ptr`). Logs `[WARN]` if `< 60 GB/s`.
  Result<double> measure_arena_read_gbps(const void* arena_ptr, uint64_t arena_bytes = 0);

  /// Replay a pre-recorded Regular Compute Command List reading strided cachelines from every
  /// persistent (`>= keeper_auto_min_bytes`) device arena to keep GEM/TTM BOs hot on the LRU list.
  Result<uint64_t> run_idle_touch();

  /// Query verified page-size & residency telemetry for a live device arena (or nullptr).
  const ArenaPageInfo* get_arena_info(const void* ptr) const noexcept;

  /// Return telemetry for all currently allocated device arenas.
  std::vector<ArenaPageInfo> list_arena_infos() const;

  void free_device_arena(void* ptr) noexcept;
  void free_host_handoff(void* ptr) noexcept;
  /// Free ONLY `persistent == true` arenas and host handoff buffers (used by model-unload leak
  /// backstops so transient arenas such as an open Vision encoder on a shared session survive).
  void free_persistent_arenas() noexcept;

  /// Copy between host memory and a `USM_Device` buffer via Regular Command List.
  Result<void> upload_to_device(void* dst_dev, const void* src_host, size_t bytes);
  Result<void> download_from_device(void* dst_host, const void* src_dev, size_t bytes);
  /// Copy between host memory and a `USM_Device` buffer explicitly on `compute_queue` (`CCS0`),
  /// guaranteeing zero `BCS0` submits (used by `ZeVisionDevice`).
  Result<void> upload_to_device_on_compute(void* dst_dev, const void* src_host, size_t bytes);
  Result<void> download_from_device_on_compute(void* dst_host, const void* src_dev, size_t bytes);
  /// Device-to-device copy (synchronous). Ranges must not overlap; callers that move overlapping
  /// ranges split the copy into non-overlapping pieces (ticket 32a slot moves).
  Result<void> copy_device(void* dst_dev, const void* src_dev, size_t bytes);
  Result<void> zero_device(void* dst_dev, size_t bytes);

  /// Register NEO `26.44` closed-CL invalidation hook invoked after remapping a VMM segment and
  /// STRICTLY BEFORE `old_phys` is destroyed. Both `repair_degraded_segments()` and
  /// `run_idle_touch()` require a registered callback before destroying `old_phys` on a live arena;
  /// without one, degraded segments are reported honestly in telemetry without destroying `old_phys`.
  void set_vmem_remap_callback(VmemRemapCallback cb) noexcept;

  /// Repair degraded `32 MiB` virtual-memory segments of `arena_ptr` in-place at the exact same
  /// virtual address (preserving `PreRecordedCmdList` pointers and enforcing ADR-0003 `>= 6 GiB`
  /// headroom). Requires `set_vmem_remap_callback` before destroying `old_phys`; returns 0 with
  /// honest degraded telemetry if no callback is registered.
  Result<uint32_t> repair_degraded_segments(void* arena_ptr,
                                            const std::vector<PdeLeafKind>& observed_leaves,
                                            uint64_t mem_available_bytes_override = 0,
                                            uint64_t buddy_2m_bytes_override = 0,
                                            uint32_t max_segments_per_pass = 4u);

  /// Inject a test `PhysicalSegmentBackend` adapter (non-owning) so host unit tests can exercise
  /// `allocate_arena`, `repair_degraded_segments`, `free_device_arena`, and `/health` telemetry.
  void set_segment_backend_for_test(PhysicalSegmentBackend* backend) noexcept;

  /// Test seam for verifying partial-prefix leaf classification and multi-arena STREAM aggregation
  /// without requiring GPU hardware.
  void record_arena_bandwidth_for_test(void* arena_ptr,
                                       uint64_t probed_bytes,
                                       double measured_gbps) noexcept;

  uint64_t total_device_bytes() const noexcept;
  uint64_t total_persistent_device_bytes() const noexcept;
  uint64_t total_shmem_huge_bytes() const noexcept;
  uint64_t imported_hugepage_bytes() const noexcept;
  double hugepage_coverage_ratio() const noexcept;
  double pde_2m_coverage_ratio() const noexcept;
  double arena_read_gbps() const noexcept;
  double min_arena_read_gbps() const noexcept;
  bool keeper_hit() const noexcept;
  uint64_t keeper_hits() const noexcept;
  uint64_t keeper_imports() const noexcept;
  uint64_t idle_touch_runs() const noexcept;
  uint64_t vmem_repaired_segments() const noexcept;
  uint64_t total_host_handoff_bytes() const noexcept;
  uint64_t min_host_headroom_bytes() const noexcept;

 private:
  struct DeviceAllocEntry {
    ArenaPageInfo info{};
    std::vector<PhysicalSegmentHandle> vmem_segments;
    uint64_t vmem_segment_bytes = 0;
    std::vector<PdeLeafKind> pde_leaves;
    double last_read_gbps = 0.0;
    uint64_t shmem_before_bytes = 0;
    std::string keeper_slab_name;
    bool upload_recorded = false;
    bool used_ops_alloc = false;
  };

  // Internal helpers called with `alloc_mu_` already locked (lock hierarchy: touch_mu -> alloc_mu_ -> reg.mu).
  uint64_t total_shmem_huge_bytes_locked() const noexcept;
  uint64_t imported_hugepage_bytes_locked() const noexcept;
  uint64_t large_persistent_bytes_locked(uint64_t min_persistent_bytes) const noexcept;
  uint64_t vmem_segment_count_locked() const noexcept;
  void count_pde_regions_locked(uint64_t* out_2m, uint64_t* out_total) const noexcept;
  double hugepage_coverage_ratio_locked() const noexcept;
  double pde_2m_coverage_ratio_locked() const noexcept;
  void record_arena_bandwidth_locked(void* arena_ptr,
                                     uint64_t probed_bytes,
                                     double measured_gbps) noexcept;
  void invalidate_idle_touch_cl_locked() noexcept;
  Result<uint32_t> repair_degraded_segments_locked(void* arena_ptr,
                                                   const std::vector<PdeLeafKind>& observed_leaves,
                                                   uint64_t mem_available_bytes_override,
                                                   uint64_t buddy_2m_bytes_override,
                                                   uint32_t max_segments_per_pass);
  void publish_telemetry_snapshot_locked() noexcept;
  Result<double> measure_arena_read_gbps_locked(const void* arena_ptr, uint64_t arena_bytes);
  Result<void> gpu_fill_zero_locked(void* dst_dev, size_t bytes);
  Result<void> copy_zero_fallback_locked(void* dst_dev, size_t bytes);

  mutable std::mutex alloc_mu_;
  ZeContext* ctx_ = nullptr;
  PhysicalSegmentBackend* test_segment_backend_ = nullptr;
  VmemRemapCallback on_vmem_remapped_;
  uint64_t min_headroom_bytes_ = kDefaultMinHostHeadroomBytes;
  uint64_t total_device_bytes_ = 0;
  uint64_t total_host_bytes_ = 0;
  uint64_t keeper_import_count_ = 0;
  uint64_t keeper_hit_count_ = 0;
  uint64_t idle_touch_runs_ = 0;
  uint64_t vmem_repaired_segments_ = 0;
  uint32_t large_arena_uploads_ = 0;
  bool stream_probed_arena1_ = false;
  double arena_read_gbps_ = 0.0;
  double min_arena_read_gbps_ = 0.0;
  bool idle_touch_dirty_ = true;
  std::unordered_map<void*, DeviceAllocEntry> device_allocs_;
  std::unordered_map<void*, uint64_t> host_allocs_;
  void* prefault_cl_opaque_ = nullptr;
  void* prefault_fence_opaque_ = nullptr;
#ifdef ARCJET_ENABLE_GPU
  ze_command_list_handle_t idle_touch_cl_ = nullptr;
  ze_fence_handle_t idle_touch_fence_ = nullptr;
  void* idle_touch_sink_dev_ = nullptr;
#endif
};

}  // namespace arcjet::runtime
