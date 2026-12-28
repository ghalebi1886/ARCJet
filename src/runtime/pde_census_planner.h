#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string_view>
#include <vector>

#include "arcjet/types.h"

namespace arcjet::runtime {

/// Default `zeVirtualMemMap` physical segment granularity (`32 MiB`).
/// Restarts Linux `xe` `__ttm_pool_alloc()` order-10/9 search every `32 MiB` so a single
/// transient buddy failure demotes at most 1 segment rather than ratcheting a `2 GiB` arena.
inline constexpr uint64_t kVmemSegmentBytes = 32ULL * 1024 * 1024;
inline constexpr uint64_t kPdeRegionBytes = 2ULL * 1024 * 1024;
inline constexpr uint32_t kPdeRegionsPerSegment =
    static_cast<uint32_t>(kVmemSegmentBytes / kPdeRegionBytes);

/// Observed GPU page-table leaf size for one `2 MiB` virtual-memory region.
enum class PdeLeafKind : uint8_t {
  Unknown = 0,
  Page2M = 2,
  Page64K = 6,
  Page4K = 4,
};

/// Output of `classify_pde_latencies()` matching `probe_xe_pde_and_moe_banks.cpp` Section [1].
struct PdeCensusResult {
  double hit_ns = 0.0;
  double miss_ns = 0.0;
  double ok2_pct = 0.0;
  double ok64_pct = 0.0;
  double thresh_a = 0.0;
  double thresh_b = 0.0;
  bool usable = false;
  std::vector<PdeLeafKind> leaves;

  double pde_2m_coverage_ratio() const noexcept;
};

/// Action plan for repairing degraded `32 MiB` physical segments in-place.
struct SegmentRepairPlan {
  std::vector<uint32_t> segments_to_repair;
  uint64_t total_repair_bytes = 0;
  uint64_t degraded_2m_regions = 0;
  uint64_t total_2m_regions = 0;
  double pde_2m_coverage_ratio = 0.0;
  bool skipped_for_headroom = false;
  bool skipped_for_buddy = false;
};

/// Opaque physical memory object backing one contiguous virtual segment.
struct PhysicalSegmentHandle {
  void* handle = nullptr;
  uint64_t bytes = 0;
};

/// Pure policy check: whether `ZeArenaAllocator` should back an arena of `mapped_bytes` with
/// `32 MiB`-segmented `zeVirtualMemMap` (`ZE_PHYSICAL_MEM_FLAG_ALLOCATE_ON_DEVICE`).
/// Default ON on `xe` for `2 MiB`-aligned arenas `>= 32 MiB`, OFF on `i915` / `unknown`,
/// overridable via `ARCJET_ARENA_USE_VMEM=0|1`.
bool should_use_segmented_vmem(uint64_t mapped_bytes,
                               std::string_view drm_driver,
                               const char* env_val,
                               bool* is_valid_out = nullptr) noexcept;

/// True only when `ARCJET_ARENA_USE_VMEM` was explicitly set to a truthy value (`1/true/on`).
bool is_segmented_vmem_explicitly_forced(const char* env_val) noexcept;

/// Compute exact fraction `[0.0, 1.0]` of `Page2M` regions across `leaves`.
double compute_pde_2m_coverage_ratio(const std::vector<PdeLeafKind>& leaves) noexcept;

/// Classify per-`2 MiB`-region TLB walk cycle counts (`reg_a` = 31 × 64 KiB strides,
/// `reg_b` = 15 × 4 KiB strides) calibrated against known `2 MiB` (`cal2_a`) and forced
/// `64 KiB` (`cal64_a`) mappings.
PdeCensusResult classify_pde_latencies(const std::vector<uint32_t>& cal2_a,
                                       const std::vector<uint32_t>& cal64_a,
                                       const std::vector<uint32_t>& reg_a,
                                       const std::vector<uint32_t>& reg_b,
                                       double ns_per_cycle = 1.0) noexcept;

/// Classify `2 MiB` region leaves from per-segment measured D2D STREAM read bandwidths
/// (Arrow Lake-H `xe` silicon: `2 MiB` = `~93.8 GB/s`, `64 KiB` = `~31.3 GB/s`, `4 KiB` = `~22 GB/s`).
std::vector<PdeLeafKind> classify_segment_bandwidths(const std::vector<double>& seg_gbps,
                                                     const std::vector<uint64_t>& seg_bytes,
                                                     double ref_2m_gbps = 90.0,
                                                     double min_ok_gbps = 60.0) noexcept;

/// Plan in-place `32 MiB` segment repairs while strictly enforcing ADR-0003 `>= 6 GiB` host
/// `MemAvailable` headroom and `/proc/buddyinfo` order-9+ availability.
SegmentRepairPlan plan_segment_repairs(const std::vector<PdeLeafKind>& leaves,
                                       uint64_t segment_bytes,
                                       uint64_t mem_available_bytes,
                                       uint64_t min_headroom_bytes,
                                       uint64_t buddy_2m_bytes,
                                       uint32_t max_segments_per_pass = 4u) noexcept;

/// Internal seam for `32 MiB`-segmented virtual-memory allocation and in-place repair.
/// Two real adapters:
///   1. `LevelZeroSegmentedVmemAdapter` (production GPU: `zeVirtualMemReserve` +
///      `zePhysicalMemCreate(ZE_PHYSICAL_MEM_FLAG_ALLOCATE_ON_DEVICE)` + `zeVirtualMemMap`)
///   2. `FakeRatchetingTtmAdapter` (host/GPU unit test adapter modeling `__ttm_pool_alloc()`).
class PhysicalSegmentBackend {
 public:
  virtual ~PhysicalSegmentBackend() = default;

  virtual Result<void*> reserve_va(uint64_t total_bytes, uint64_t align_bytes) = 0;
  virtual void free_va(void* base_va, uint64_t total_bytes) noexcept = 0;
  virtual Result<PhysicalSegmentHandle> create_physical(uint64_t seg_bytes) = 0;
  virtual void destroy_physical(PhysicalSegmentHandle phys) noexcept = 0;
  virtual Result<void> map_segment(void* va_at_offset,
                                   uint64_t seg_bytes,
                                   PhysicalSegmentHandle phys) = 0;
  virtual void unmap_segment(void* va_at_offset, uint64_t seg_bytes) noexcept = 0;
  virtual Result<void> make_resident(void* va_at_offset, uint64_t seg_bytes) = 0;
  virtual void evict_resident(void* va_at_offset, uint64_t seg_bytes) noexcept = 0;
  virtual Result<void> copy_d2d(void* dst_va, const void* src_va, uint64_t bytes) = 0;
  /// Optional per-2MiB-region leaf inspection (returns empty when hardware backend requires probe).
  virtual std::vector<PdeLeafKind> inspect_leaves(void* base_va, uint64_t total_bytes) const {
    (void)base_va;
    (void)total_bytes;
    return {};
  }
};

/// Reserve one contiguous `2 MiB`-aligned VA range and back it with `segment_bytes`-sized
/// independent physical objects. Rolls back cleanly with zero leaked handles on any failure.
Result<void> allocate_segmented_vmem(PhysicalSegmentBackend& backend,
                                     uint64_t total_bytes,
                                     uint64_t segment_bytes,
                                     void** out_base_va,
                                     std::vector<PhysicalSegmentHandle>* out_segments);

/// Unmap and destroy all physical segments and release the contiguous virtual address range.
void free_segmented_vmem(PhysicalSegmentBackend& backend,
                         void* base_va,
                         uint64_t total_bytes,
                         const std::vector<PhysicalSegmentHandle>& segments,
                         bool evict_resident) noexcept;

/// Callback invoked AFTER a VMM segment is remapped and made resident at `base_va + seg_offset`
/// and STRICTLY BEFORE `old_phys` is destroyed. On Intel NEO `26.44` (pre-`compute-runtime#1077`),
/// closed `PreRecordedCmdList`s retain pointers to `old_phys` in residency containers; this hook
/// drains queues and invalidates/rebuilds closed command lists so destroying `old_phys` cannot UAF.
using VmemRemapCallback =
    std::function<Result<void>(void* base_va, uint64_t seg_offset, uint64_t seg_bytes)>;

/// Replace one degraded physical segment in-place at the EXACT same virtual address
/// (`base_va + seg_offset`), copying all live bytes via a temporary VA mapping so
/// `PreRecordedCmdList` pointers never invalidate. Enforces ADR-0003 headroom guard first, checks
/// every `map_segment` and `make_resident` status with rollback, and invokes `on_vmem_remapped`
/// (when provided) BEFORE destroying `old_phys`.
Result<void> repair_vmem_segment_inplace(PhysicalSegmentBackend& backend,
                                         void* base_va,
                                         uint64_t seg_offset,
                                         PhysicalSegmentHandle* seg_io,
                                         bool was_resident,
                                         uint64_t mem_available_bytes,
                                         uint64_t min_headroom_bytes,
                                         const VmemRemapCallback& on_vmem_remapped = {});

}  // namespace arcjet::runtime
