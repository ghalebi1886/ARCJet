#include "test_harness.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <unordered_map>
#include <vector>

#include "pde_census_planner.h"
#include "ze_arena.h"
#include "ze_context.h"
#include "ze_device_session.h"

namespace {

using namespace arcjet::runtime;

constexpr uint64_t kMiB = 1024ULL * 1024ULL;
constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;

/// Deterministic adapter simulating Linux `xe` `__ttm_pool_alloc()` page-order ratchet.
/// Each physical allocation allocates `seg_bytes / 2 MiB` regions sequentially. Once an allocation
/// hits a transient order-9 failure at `ratchet_fail_block_index`, the REMAINDER of THAT single
/// physical object ratchets down permanently to `Page64K` (never stepping back up inside the same
/// object), while the NEXT `create_physical()` call restarts its search at order-10/9 (`Page2M`)!
class FakeRatchetingTtmAdapter final : public PhysicalSegmentBackend {
 public:
  uint64_t ratchet_fail_block_index = UINT64_MAX;  // 0-based global 2 MiB block index that fails order-9 once
  bool fail_create_physical = false;
  uint64_t fail_create_after_n = UINT64_MAX;
  uint64_t fail_make_resident_after_n = UINT64_MAX;
  uint64_t fail_map_after_n = UINT64_MAX;
  uint64_t global_2m_blocks_allocated = 0;
  uint64_t physical_creates = 0;
  uint64_t physical_destroys = 0;
  uint64_t make_resident_calls = 0;
  uint64_t map_calls = 0;
  uint64_t d2d_copies = 0;
  std::vector<std::string>* event_log = nullptr;

  // For lightweight byte-payload verification without allocating 2 GiB of host RAM, each physical
  // object stores an 8-byte signature per 2 MiB page (or real byte buffer for small arenas <= 256 MiB).
  bool store_real_bytes = false;

  struct PhysObj {
    uint64_t bytes = 0;
    std::vector<PdeLeafKind> leaves;
    std::vector<uint8_t> data;  // populated when store_real_bytes == true
  };
  struct VaRange {
    uint64_t total_bytes = 0;
    struct MappedSeg {
      uint64_t offset = 0;
      uint64_t bytes = 0;
      void* phys_handle = nullptr;
      bool resident = false;
    };
    std::vector<MappedSeg> segs;
  };

  uint64_t next_va_ = 0x200000000ULL;  // 2 MiB aligned
  uint64_t next_phys_ = 0x500000ULL;
  std::unordered_map<void*, PhysObj> phys_objs_;
  std::unordered_map<void*, VaRange> va_ranges_;

  arcjet::Result<void*> reserve_va(uint64_t total_bytes, uint64_t align_bytes) override {
    if (total_bytes == 0u || align_bytes == 0u) {
      return arcjet::Result<void*>::Err(arcjet::ErrorCode::INVALID_ARGUMENT, "bad reserve_va");
    }
    const uint64_t mask = align_bytes - 1u;
    next_va_ = (next_va_ + mask) & ~mask;
    void* va = reinterpret_cast<void*>(static_cast<uintptr_t>(next_va_));
    next_va_ += ((total_bytes + kPdeRegionBytes - 1u) / kPdeRegionBytes) * kPdeRegionBytes +
                kPdeRegionBytes;
    va_ranges_[va] = VaRange{total_bytes, {}};
    return arcjet::Result<void*>::Ok(va);
  }

  void free_va(void* base_va, uint64_t /*total_bytes*/) noexcept override {
    va_ranges_.erase(base_va);
  }

  arcjet::Result<PhysicalSegmentHandle> create_physical(uint64_t seg_bytes) override {
    if (fail_create_physical || physical_creates >= fail_create_after_n) {
      return arcjet::Result<PhysicalSegmentHandle>::Err(
          arcjet::ErrorCode::GPU_ERROR,
          "zePhysicalMemCreate failed with ze_result_t=0x7800000a");
    }
    ++physical_creates;
    const uint64_t n2m = seg_bytes / kPdeRegionBytes;
    PhysObj obj;
    obj.bytes = seg_bytes;
    obj.leaves.resize(static_cast<size_t>(n2m), PdeLeafKind::Page2M);
    if (store_real_bytes) {
      obj.data.assign(static_cast<size_t>(seg_bytes), 0u);
    }
    bool ratcheted = false;
    for (uint64_t i = 0; i < n2m; ++i) {
      const uint64_t gidx = global_2m_blocks_allocated++;
      if (gidx == ratchet_fail_block_index) {
        ratcheted = true;
      }
      obj.leaves[static_cast<size_t>(i)] = ratcheted ? PdeLeafKind::Page64K : PdeLeafKind::Page2M;
    }
    void* h = reinterpret_cast<void*>(static_cast<uintptr_t>(next_phys_ += 0x100u));
    phys_objs_[h] = std::move(obj);
    return arcjet::Result<PhysicalSegmentHandle>::Ok(PhysicalSegmentHandle{h, seg_bytes});
  }

  void destroy_physical(PhysicalSegmentHandle phys) noexcept override {
    if (event_log) event_log->push_back("destroy_physical");
    if (phys.handle && phys_objs_.erase(phys.handle) > 0u) {
      ++physical_destroys;
    }
  }

  arcjet::Result<void> map_segment(void* va_at_offset,
                                   uint64_t seg_bytes,
                                   PhysicalSegmentHandle phys) override {
    if (map_calls++ >= fail_map_after_n) {
      return arcjet::Result<void>::Err(arcjet::ErrorCode::GPU_ERROR,
                                       "zeVirtualMemMap failed with ze_result_t=0x70000001");
    }
    if (!phys_objs_.count(phys.handle)) {
      return arcjet::Result<void>::Err(arcjet::ErrorCode::INVALID_ARGUMENT, "unknown phys");
    }
    VaRange* range = find_range(va_at_offset);
    if (!range) {
      return arcjet::Result<void>::Err(arcjet::ErrorCode::INVALID_ARGUMENT, "unreserved va");
    }
    const uint64_t off = reinterpret_cast<uintptr_t>(va_at_offset) - find_range_base(va_at_offset);
    range->segs.push_back({off, seg_bytes, phys.handle, false});
    return arcjet::Result<void>::Ok();
  }

  void unmap_segment(void* va_at_offset, uint64_t seg_bytes) noexcept override {
    if (event_log) event_log->push_back("unmap_segment");
    VaRange* range = find_range(va_at_offset);
    if (!range) return;
    const uint64_t off = reinterpret_cast<uintptr_t>(va_at_offset) - find_range_base(va_at_offset);
    range->segs.erase(
        std::remove_if(range->segs.begin(), range->segs.end(),
                       [&](const auto& s) { return s.offset == off && s.bytes == seg_bytes; }),
        range->segs.end());
  }

  arcjet::Result<void> make_resident(void* va_at_offset, uint64_t seg_bytes) override {
    if (make_resident_calls++ >= fail_make_resident_after_n) {
      return arcjet::Result<void>::Err(
          arcjet::ErrorCode::GPU_ERROR,
          "zeContextMakeMemoryResident failed with ze_result_t=0x70000001");
    }
    VaRange* range = find_range(va_at_offset);
    if (!range) return arcjet::Result<void>::Err(arcjet::ErrorCode::INVALID_ARGUMENT, "bad va");
    const uint64_t off = reinterpret_cast<uintptr_t>(va_at_offset) - find_range_base(va_at_offset);
    for (auto& s : range->segs) {
      if (s.offset >= off && s.offset + s.bytes <= off + seg_bytes) s.resident = true;
    }
    return arcjet::Result<void>::Ok();
  }

  void evict_resident(void* va_at_offset, uint64_t seg_bytes) noexcept override {
    if (event_log) event_log->push_back("evict_resident");
    VaRange* range = find_range(va_at_offset);
    if (!range) return;
    const uint64_t off = reinterpret_cast<uintptr_t>(va_at_offset) - find_range_base(va_at_offset);
    for (auto& s : range->segs) {
      if (s.offset >= off && s.offset + s.bytes <= off + seg_bytes) s.resident = false;
    }
  }

  arcjet::Result<void> copy_d2d(void* dst_va, const void* src_va, uint64_t bytes) override {
    ++d2d_copies;
    if (!store_real_bytes) return arcjet::Result<void>::Ok();
    uint8_t* dst = resolve_real_ptr(dst_va, bytes);
    const uint8_t* src = resolve_real_ptr(const_cast<void*>(src_va), bytes);
    if (!dst || !src) {
      return arcjet::Result<void>::Err(arcjet::ErrorCode::INVALID_ARGUMENT, "bad d2d ptr");
    }
    std::memcpy(dst, src, static_cast<size_t>(bytes));
    return arcjet::Result<void>::Ok();
  }

  std::vector<PdeLeafKind> inspect_leaves(void* base_va, uint64_t total_bytes) const override {
    auto it = va_ranges_.find(base_va);
    if (it == va_ranges_.end()) return {};
    const uint64_t n2m = total_bytes / kPdeRegionBytes;
    std::vector<PdeLeafKind> out(static_cast<size_t>(n2m), PdeLeafKind::Unknown);
    for (const auto& s : it->second.segs) {
      auto pit = phys_objs_.find(s.phys_handle);
      if (pit == phys_objs_.end()) continue;
      const uint64_t start_reg = s.offset / kPdeRegionBytes;
      for (size_t i = 0; i < pit->second.leaves.size() && start_reg + i < n2m; ++i) {
        out[static_cast<size_t>(start_reg + i)] = pit->second.leaves[i];
      }
    }
    return out;
  }

  uint8_t* resolve_real_ptr(void* va, uint64_t bytes) {
    VaRange* range = find_range(va);
    if (!range) return nullptr;
    const uint64_t off = reinterpret_cast<uintptr_t>(va) - find_range_base(va);
    for (const auto& s : range->segs) {
      if (off >= s.offset && off + bytes <= s.offset + s.bytes) {
        auto pit = phys_objs_.find(s.phys_handle);
        if (pit == phys_objs_.end() || pit->second.data.empty()) return nullptr;
        return pit->second.data.data() + (off - s.offset);
      }
    }
    return nullptr;
  }

 private:
  VaRange* find_range(void* va) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(va);
    for (auto& kv : va_ranges_) {
      const uintptr_t base = reinterpret_cast<uintptr_t>(kv.first);
      if (addr >= base && addr < base + kv.second.total_bytes) return &kv.second;
    }
    return nullptr;
  }
  uintptr_t find_range_base(void* va) const {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(va);
    for (const auto& kv : va_ranges_) {
      const uintptr_t base = reinterpret_cast<uintptr_t>(kv.first);
      if (addr >= base && addr < base + kv.second.total_bytes) return base;
    }
    return 0u;
  }
};

}  // namespace

ARCJET_TEST(v30_slice5_segmented_vmem_defeats_ttm_2gib_ratchet) {
  // Transient buddy order-9 failure at 100 MiB (50th 2 MiB block):
  // - Monolithic 2 GiB BO ratchets down and demotes 974 / 1024 (95.1%) of the buffer!
  // - 32 MiB segmented zeVirtualMemMap demotes ONLY the single affected 32 MiB segment (<= 16 / 1024)!
  constexpr uint64_t kTwoGiB = 2ULL * kGiB;

  FakeRatchetingTtmAdapter mono_backend;
  mono_backend.ratchet_fail_block_index = 50u;
  void* mono_va = nullptr;
  std::vector<PhysicalSegmentHandle> mono_segs;
  ASSERT_TRUE(allocate_segmented_vmem(mono_backend, kTwoGiB, kTwoGiB, &mono_va, &mono_segs).ok());
  const auto mono_leaves = mono_backend.inspect_leaves(mono_va, kTwoGiB);
  const double mono_cov = compute_pde_2m_coverage_ratio(mono_leaves);
  ASSERT_TRUE(mono_cov < 0.10);  // ~4.88% 2 MiB coverage (catastrophic TTM ratchet!)
  free_segmented_vmem(mono_backend, mono_va, kTwoGiB, mono_segs, true);

  FakeRatchetingTtmAdapter seg_backend;
  seg_backend.ratchet_fail_block_index = 50u;
  void* seg_va = nullptr;
  std::vector<PhysicalSegmentHandle> segs;
  ASSERT_TRUE(
      allocate_segmented_vmem(seg_backend, kTwoGiB, kVmemSegmentBytes, &seg_va, &segs).ok());
  ASSERT_EQ(segs.size(), size_t(64));
  const auto seg_leaves = seg_backend.inspect_leaves(seg_va, kTwoGiB);
  const double seg_cov = compute_pde_2m_coverage_ratio(seg_leaves);
  ASSERT_TRUE(seg_cov >= 0.98);  // >= 98.4% 2 MiB coverage (only 1 of 64 segments affected!)
  free_segmented_vmem(seg_backend, seg_va, kTwoGiB, segs, true);
  ASSERT_EQ(seg_backend.phys_objs_.size(), size_t(0));
  ASSERT_EQ(seg_backend.va_ranges_.size(), size_t(0));
}

ARCJET_TEST(v30_slice5_pde_census_classifier_and_repair_planner_adr0003) {
  // 1. Cycle-level census classification (exact probe_a algorithm: 2 MiB vs 64 KiB vs 4 KiB).
  std::vector<uint32_t> cal2_a(32u, 1300u);   // 2 MiB TLB hits (~42 ns/step * 31)
  std::vector<uint32_t> cal64_a(32u, 2200u);  // 64 KiB TLB misses (~71 ns/step * 31)
  // Regions: [2M, 2M, 64K, 4K, 2M, 64K]
  std::vector<uint32_t> reg_a = {1310u, 1295u, 2180u, 2240u, 1320u, 2190u};
  std::vector<uint32_t> reg_b = {620u, 610u, 630u, 1120u, 615u, 640u};
  const PdeCensusResult cr = classify_pde_latencies(cal2_a, cal64_a, reg_a, reg_b, 1.0);
  ASSERT_TRUE(cr.usable);
  ASSERT_NEAR(cr.ok2_pct, 100.0, 1e-6);
  ASSERT_NEAR(cr.ok64_pct, 100.0, 1e-6);
  ASSERT_EQ(cr.leaves.size(), size_t(6));
  ASSERT_EQ(static_cast<int>(cr.leaves[0]), static_cast<int>(PdeLeafKind::Page2M));
  ASSERT_EQ(static_cast<int>(cr.leaves[1]), static_cast<int>(PdeLeafKind::Page2M));
  ASSERT_EQ(static_cast<int>(cr.leaves[2]), static_cast<int>(PdeLeafKind::Page64K));
  ASSERT_EQ(static_cast<int>(cr.leaves[3]), static_cast<int>(PdeLeafKind::Page4K));
  ASSERT_EQ(static_cast<int>(cr.leaves[4]), static_cast<int>(PdeLeafKind::Page2M));
  ASSERT_EQ(static_cast<int>(cr.leaves[5]), static_cast<int>(PdeLeafKind::Page64K));
  ASSERT_NEAR(cr.pde_2m_coverage_ratio(), 0.5, 1e-6);

  // Unusable calibration (hi <= 1.15 * lo) MUST report usable == false.
  std::vector<uint32_t> flat64(32u, 1350u);
  const PdeCensusResult bad_cr = classify_pde_latencies(cal2_a, flat64, reg_a, reg_b, 1.0);
  ASSERT_TRUE(!bad_cr.usable);

  // 2. Bandwidth-based segment classifier (93.8 GB/s 2M vs 31.3 GB/s 64K vs 22 GB/s 4K).
  const auto bw_leaves = classify_segment_bandwidths(
      {93.8, 31.3, 92.5, 22.0}, {32 * kMiB, 32 * kMiB, 32 * kMiB, 32 * kMiB}, 93.8, 60.0);
  ASSERT_EQ(bw_leaves.size(), size_t(64));
  ASSERT_EQ(static_cast<int>(bw_leaves[0]), static_cast<int>(PdeLeafKind::Page2M));
  ASSERT_EQ(static_cast<int>(bw_leaves[16]), static_cast<int>(PdeLeafKind::Page64K));
  ASSERT_EQ(static_cast<int>(bw_leaves[32]), static_cast<int>(PdeLeafKind::Page2M));
  ASSERT_EQ(static_cast<int>(bw_leaves[48]), static_cast<int>(PdeLeafKind::Page4K));
  ASSERT_NEAR(compute_pde_2m_coverage_ratio(bw_leaves), 0.5, 1e-6);

  // 3. SegmentRepairPlan enforces ADR-0003 >= 6 GiB headroom and buddyinfo order-9 availability.
  const auto plan_oom = plan_segment_repairs(
      bw_leaves, kVmemSegmentBytes, 6ULL * kGiB + 16ULL * kMiB, kDefaultMinHostHeadroomBytes,
      256ULL * kMiB);
  ASSERT_TRUE(plan_oom.skipped_for_headroom);
  ASSERT_TRUE(plan_oom.segments_to_repair.empty());

  const auto plan_nobuddy = plan_segment_repairs(
      bw_leaves, kVmemSegmentBytes, 12ULL * kGiB, kDefaultMinHostHeadroomBytes, 16ULL * kMiB);
  ASSERT_TRUE(plan_nobuddy.skipped_for_buddy);
  ASSERT_TRUE(plan_nobuddy.segments_to_repair.empty());

  const auto plan_ok = plan_segment_repairs(
      bw_leaves, kVmemSegmentBytes, 12ULL * kGiB, kDefaultMinHostHeadroomBytes, 256ULL * kMiB, 4u);
  ASSERT_TRUE(!plan_ok.skipped_for_headroom);
  ASSERT_TRUE(!plan_ok.skipped_for_buddy);
  ASSERT_EQ(plan_ok.segments_to_repair.size(), size_t(2));
  ASSERT_EQ(plan_ok.segments_to_repair[0], 1u);
  ASSERT_EQ(plan_ok.segments_to_repair[1], 3u);
  ASSERT_EQ(plan_ok.total_repair_bytes, 64ULL * kMiB);

  // 4. Policy default: ON on `xe` for >= 32 MiB, OFF on `i915`, overridable via ARCJET_ARENA_USE_VMEM.
  ASSERT_TRUE(should_use_segmented_vmem(32ULL * kMiB, "xe", nullptr));
  ASSERT_TRUE(should_use_segmented_vmem(1024ULL * kMiB, "xe", ""));
  ASSERT_TRUE(!should_use_segmented_vmem(16ULL * kMiB, "xe", nullptr));  // < 32 MiB
  ASSERT_TRUE(!should_use_segmented_vmem(32ULL * kMiB, "xe", "0"));
  ASSERT_TRUE(!should_use_segmented_vmem(32ULL * kMiB, "i915", nullptr));
  ASSERT_TRUE(should_use_segmented_vmem(32ULL * kMiB, "i915", "1"));
  ASSERT_TRUE(is_segmented_vmem_explicitly_forced("1"));
  ASSERT_TRUE(!is_segmented_vmem_explicitly_forced(nullptr));
  ASSERT_TRUE(!is_segmented_vmem_explicitly_forced("0"));
}

ARCJET_TEST(v30_slice5_inplace_repair_preserves_va_and_bytes_and_updates_telemetry) {
  // End-to-end 128 MiB arena (4 x 32 MiB segments) with real byte storage:
  // Segment 1 starts degraded (64 KiB leaves); repair remaps it in-place at the EXACT same VA,
  // preserving every single byte bit-for-bit, enforcing ADR-0003, and raising pde_2m_coverage to 1.0!
  constexpr uint64_t kArenaBytes = 128ULL * kMiB;
  FakeRatchetingTtmAdapter backend;
  backend.store_real_bytes = true;
  backend.ratchet_fail_block_index = 20u;  // inside segment 1 (blocks 16..31)

  void* base_va = nullptr;
  std::vector<PhysicalSegmentHandle> segs;
  ASSERT_TRUE(
      allocate_segmented_vmem(backend, kArenaBytes, kVmemSegmentBytes, &base_va, &segs).ok());
  ASSERT_EQ(segs.size(), size_t(4));
  ASSERT_EQ(reinterpret_cast<uintptr_t>(base_va) % kPdeRegionBytes, uintptr_t(0));

  // Populate distinct deterministic canary bytes across all 4 segments.
  for (uint32_t s = 0; s < 4u; ++s) {
    uint8_t* p = backend.resolve_real_ptr(
        reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(base_va) + s * kVmemSegmentBytes),
        kVmemSegmentBytes);
    ASSERT_TRUE(p != nullptr);
    for (uint64_t off = 0; off < kVmemSegmentBytes; off += 4096u) {
      p[off] = static_cast<uint8_t>((s * 37u + (off / 4096u) * 13u + 5u) & 0xFFu);
    }
  }

  const auto leaves_before = backend.inspect_leaves(base_va, kArenaBytes);
  ASSERT_TRUE(compute_pde_2m_coverage_ratio(leaves_before) < 0.90);

  // Refused when host MemAvailable would breach ADR-0003 6 GiB headroom!
  auto refused = repair_vmem_segment_inplace(backend, base_va, kVmemSegmentBytes, &segs[1], true,
                                             6ULL * kGiB + 16ULL * kMiB,
                                             kDefaultMinHostHeadroomBytes);
  ASSERT_TRUE(!refused.ok());
  ASSERT_EQ(refused.error(), arcjet::ErrorCode::OUT_OF_MEMORY);

  // Succeeds when headroom >= 6 GiB + 32 MiB, keeping exact base_va and bit-exact contents!
  void* const saved_va = base_va;
  ASSERT_TRUE(repair_vmem_segment_inplace(backend, base_va, kVmemSegmentBytes, &segs[1], true,
                                          12ULL * kGiB, kDefaultMinHostHeadroomBytes)
                  .ok());
  ASSERT_EQ(base_va, saved_va);
  ASSERT_EQ(backend.d2d_copies, 1ULL);

  const auto leaves_after = backend.inspect_leaves(base_va, kArenaBytes);
  ASSERT_NEAR(compute_pde_2m_coverage_ratio(leaves_after), 1.0, 1e-6);

  // Verify every canary byte across all 4 segments is bit-identical after in-place remap.
  for (uint32_t s = 0; s < 4u; ++s) {
    const uint8_t* p = backend.resolve_real_ptr(
        reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(base_va) + s * kVmemSegmentBytes),
        kVmemSegmentBytes);
    ASSERT_TRUE(p != nullptr);
    for (uint64_t off = 0; off < kVmemSegmentBytes; off += 4096u) {
      const uint8_t want = static_cast<uint8_t>((s * 37u + (off / 4096u) * 13u + 5u) & 0xFFu);
      ASSERT_EQ(p[off], want);
    }
  }

  // Verify partial-allocation failure rolls back cleanly with zero leaked segments/VAs.
  FakeRatchetingTtmAdapter fail_backend;
  fail_backend.fail_create_after_n = 2u;
  void* fail_va = nullptr;
  std::vector<PhysicalSegmentHandle> fail_segs;
  ASSERT_TRUE(
      !allocate_segmented_vmem(fail_backend, kArenaBytes, kVmemSegmentBytes, &fail_va, &fail_segs)
           .ok());
  ASSERT_EQ(fail_va, nullptr);
  ASSERT_TRUE(fail_segs.empty());
  ASSERT_EQ(fail_backend.phys_objs_.size(), size_t(0));
  ASSERT_EQ(fail_backend.va_ranges_.size(), size_t(0));

  free_segmented_vmem(backend, base_va, kArenaBytes, segs, true);
  ASSERT_EQ(backend.phys_objs_.size(), size_t(0));
  ASSERT_EQ(backend.va_ranges_.size(), size_t(0));
}

ARCJET_TEST(v30_slice5_ze_arena_allocator_end_to_end_vmem_repair_and_health_telemetry) {
  constexpr uint64_t kArenaBytes = 128ULL * kMiB;
  FakeRatchetingTtmAdapter backend;
  backend.store_real_bytes = true;
  backend.ratchet_fail_block_index = 18u;  // degrades segment 1 (32..64 MiB)

  ZeContext ctx;
  ZeArenaAllocator alloc;
  ASSERT_TRUE(alloc.init(&ctx, kDefaultMinHostHeadroomBytes).ok());
  alloc.set_segment_backend_for_test(&backend);

  ArenaAllocOptions opts{};
  opts.zero_fill = false;
  opts.allow_keeper = false;
  opts.persistent = true;
  auto r = alloc.allocate_arena(kArenaBytes, opts);
  ASSERT_TRUE(r.ok());
  void* const ptr = r.value();
  ASSERT_TRUE(ptr != nullptr);
  ASSERT_TRUE(alloc.get_arena_info(ptr) != nullptr);
  ASSERT_TRUE(alloc.get_arena_info(ptr)->used_virtual_mem);
  ASSERT_TRUE(alloc.pde_2m_coverage_ratio() < 0.90);

  auto tel_before = query_arena_health_telemetry();
  ASSERT_EQ(tel_before.vmem_segment_count, 4ULL);
  ASSERT_EQ(tel_before.vmem_repaired_segments, 0ULL);
  ASSERT_TRUE(tel_before.pde_2m_coverage_ratio < 0.90);

  // ADR-0003 guard refuses repair when headroom < 6 GiB.
  auto oom_rep = alloc.repair_degraded_segments(
      ptr, {}, /*mem_available_override=*/6ULL * kGiB + 8ULL * kMiB,
      /*buddy_2m_override=*/256ULL * kMiB);
  ASSERT_TRUE(!oom_rep.ok());
  ASSERT_EQ(oom_rep.error(), arcjet::ErrorCode::OUT_OF_MEMORY);

  // NEO 26.44 closed-CL UAF guard: WITHOUT on_vmem_remapped callback registered, NEITHER
  // repair_degraded_segments NOR run_idle_touch may destroy old_phys, and telemetry MUST stay honest!
  const uint64_t destroys_before_no_cb = backend.physical_destroys;
  auto no_cb_rep = alloc.repair_degraded_segments(
      ptr, {}, /*mem_available_override=*/12ULL * kGiB,
      /*buddy_2m_override=*/256ULL * kMiB);
  ASSERT_TRUE(no_cb_rep.ok());
  ASSERT_EQ(no_cb_rep.value(), 0u);
  auto idle_no_cb = alloc.run_idle_touch();
  ASSERT_TRUE(idle_no_cb.ok());
  ASSERT_EQ(backend.physical_destroys, destroys_before_no_cb);
  ASSERT_TRUE(alloc.pde_2m_coverage_ratio() < 0.90);

  // Register NEO 26.44 on_vmem_remapped callback: verify it fires STRICTLY BEFORE destroy_physical!
  std::vector<std::string> remap_events;
  backend.event_log = &remap_events;
  alloc.set_vmem_remap_callback([&](void* base, uint64_t off, uint64_t bytes) -> arcjet::Result<void> {
    ASSERT_EQ(base, ptr);
    ASSERT_EQ(off, kVmemSegmentBytes);
    ASSERT_EQ(bytes, kVmemSegmentBytes);
    remap_events.push_back("on_vmem_remapped");
    return arcjet::Result<void>::Ok();
  });

  // With callback + sufficient headroom & buddy blocks, segment 1 repairs in-place and telemetry reaches 1.0!
  auto ok_rep = alloc.repair_degraded_segments(
      ptr, {}, /*mem_available_override=*/12ULL * kGiB,
      /*buddy_2m_override=*/256ULL * kMiB);
  ASSERT_TRUE(ok_rep.ok());
  ASSERT_EQ(ok_rep.value(), 1u);
  ASSERT_NEAR(alloc.pde_2m_coverage_ratio(), 1.0, 1e-6);
  ASSERT_EQ(alloc.vmem_repaired_segments(), 1ULL);
  // Confirm on_vmem_remapped fired BEFORE destroy_physical(old_phys)!
  size_t idx_cb = std::string::npos, idx_dest = std::string::npos;
  for (size_t i = 0; i < remap_events.size(); ++i) {
    if (remap_events[i] == "on_vmem_remapped" && idx_cb == std::string::npos) idx_cb = i;
    if (remap_events[i] == "destroy_physical" && idx_dest == std::string::npos) idx_dest = i;
  }
  ASSERT_TRUE(idx_cb != std::string::npos && idx_dest != std::string::npos);
  ASSERT_TRUE(idx_cb < idx_dest);
  backend.event_log = nullptr;

  auto tel_after = query_arena_health_telemetry();
  ASSERT_NEAR(tel_after.pde_2m_coverage_ratio, 1.0, 1e-6);
  ASSERT_EQ(tel_after.vmem_repaired_segments, 1ULL);
  ASSERT_EQ(tel_after.vmem_segment_count, 4ULL);

  alloc.free_device_arena(ptr);
  ASSERT_EQ(backend.phys_objs_.size(), size_t(0));
  ASSERT_EQ(backend.va_ranges_.size(), size_t(0));
  alloc.shutdown();
}

ARCJET_TEST(v30_fix_ze_device_session_drains_queues_before_freeing_arenas) {
  // CRIT #55/#59: ~ZeDeviceSession() MUST drain compute/copy queues BEFORE unmapping/destroying
  // allocator arenas and kernel modules!
  std::vector<std::string> events;

  struct OrderingOps {
    std::vector<std::string>* log = nullptr;
    void* ctx_h = reinterpret_cast<void*>(static_cast<uintptr_t>(0x1000u));
    void* comp_q = reinterpret_cast<void*>(static_cast<uintptr_t>(0x2000u));
    void* copy_q = reinterpret_cast<void*>(static_cast<uintptr_t>(0x3000u));
    uint64_t next_h = 0x4000u;

    static ZeResultCode create_cl(void* ud, uint32_t, void** out) {
      *out = reinterpret_cast<void*>(static_cast<uintptr_t>(static_cast<OrderingOps*>(ud)->next_h += 0x10u));
      return kZeResultSuccess;
    }
    static ZeResultCode destroy_cl(void*, void*) { return kZeResultSuccess; }
    static ZeResultCode create_fence(void* ud, void*, void** out) {
      *out = reinterpret_cast<void*>(static_cast<uintptr_t>(static_cast<OrderingOps*>(ud)->next_h += 0x10u));
      return kZeResultSuccess;
    }
    static ZeResultCode destroy_fence(void*, void*) { return kZeResultSuccess; }
    static ZeResultCode queue_sync(void* ud, void* q, uint64_t) {
      auto* s = static_cast<OrderingOps*>(ud);
      s->log->push_back(q == s->comp_q ? "sync_compute_q" : "sync_copy_q");
      return kZeResultSuccess;
    }
    static ZeResultCode destroy_queue(void* ud, void* q) {
      auto* s = static_cast<OrderingOps*>(ud);
      s->log->push_back(q == s->comp_q ? "destroy_compute_q" : "destroy_copy_q");
      return kZeResultSuccess;
    }
    static ZeResultCode destroy_ctx(void* ud, void*) {
      static_cast<OrderingOps*>(ud)->log->push_back("destroy_ctx");
      return kZeResultSuccess;
    }
  } ops_state{&events};

  ZeCommandOps ops{};
  ops.create_cmd_list = &OrderingOps::create_cl;
  ops.destroy_cmd_list = &OrderingOps::destroy_cl;
  ops.create_fence = &OrderingOps::create_fence;
  ops.destroy_fence = &OrderingOps::destroy_fence;
  ops.queue_sync = &OrderingOps::queue_sync;
  ops.destroy_queue = &OrderingOps::destroy_queue;
  ops.destroy_context = &OrderingOps::destroy_ctx;

  FakeRatchetingTtmAdapter backend;
  backend.event_log = &events;

  {
    ZeDeviceSession session;
    DeviceInfo info{};
    info.name = "Fake Arc 140T";
    info.compute_queue_ordinal = 0u;
    info.copy_queue_ordinal = 1u;
    ASSERT_TRUE(session.ctx
                    .init_with_ops_for_test(info, ops_state.ctx_h, ops_state.comp_q,
                                            ops_state.copy_q, &ops, &ops_state)
                    .ok());
    ASSERT_TRUE(session.allocator.init(&session.ctx, kDefaultMinHostHeadroomBytes).ok());
    session.allocator.set_segment_backend_for_test(&backend);
    ArenaAllocOptions opts{};
    opts.zero_fill = false;
    opts.allow_keeper = false;
    ASSERT_TRUE(session.allocator.allocate_arena(64ULL * kMiB, opts).ok());
    events.clear();
  }  // ~ZeDeviceSession() runs here!

  auto idx_of = [&](const std::string& name) -> size_t {
    for (size_t i = 0; i < events.size(); ++i) {
      if (events[i] == name) return i;
    }
    return std::string::npos;
  };
  const size_t sync_comp = idx_of("sync_compute_q");
  const size_t sync_copy = idx_of("sync_copy_q");
  const size_t evict = idx_of("evict_resident");
  const size_t unmap = idx_of("unmap_segment");
  const size_t destroy_phys = idx_of("destroy_physical");
  const size_t destroy_ctx = idx_of("destroy_ctx");
  ASSERT_TRUE(sync_comp != std::string::npos);
  ASSERT_TRUE(sync_copy != std::string::npos);
  ASSERT_TRUE(evict != std::string::npos);
  ASSERT_TRUE(unmap != std::string::npos);
  ASSERT_TRUE(destroy_phys != std::string::npos);
  ASSERT_TRUE(destroy_ctx != std::string::npos);
  // Queue drain MUST strictly precede arena eviction/unmap/free and context destroy!
  ASSERT_TRUE(sync_comp < evict);
  ASSERT_TRUE(sync_copy < evict);
  ASSERT_TRUE(sync_comp < unmap);
  ASSERT_TRUE(sync_comp < destroy_phys);
  ASSERT_TRUE(destroy_phys < destroy_ctx);
}

ARCJET_TEST(v30_fix_vmem_residency_and_remap_rollback_and_honest_pde_ratio) {
  constexpr uint64_t kArenaBytes = 64ULL * kMiB;

  // 1. allocate_arena MUST check make_resident on VMM arenas and roll back cleanly on failure!
  {
    FakeRatchetingTtmAdapter backend;
    backend.fail_make_resident_after_n = 0u;
    ZeContext ctx;
    ZeArenaAllocator alloc;
    ASSERT_TRUE(alloc.init(&ctx, kDefaultMinHostHeadroomBytes).ok());
    alloc.set_segment_backend_for_test(&backend);
    ArenaAllocOptions opts{};
    opts.zero_fill = false;
    opts.allow_keeper = false;
    auto r = alloc.allocate_arena(kArenaBytes, opts);
    ASSERT_TRUE(!r.ok());
    ASSERT_EQ(r.error(), arcjet::ErrorCode::GPU_ERROR);
    ASSERT_EQ(backend.phys_objs_.size(), size_t(0));
    ASSERT_EQ(backend.va_ranges_.size(), size_t(0));
    alloc.shutdown();
  }

  // 2. repair_vmem_segment_inplace MUST fail BEFORE copy_d2d when make_resident(tmp_va) fails,
  //    leaving old_phys untouched and resident!
  {
    FakeRatchetingTtmAdapter backend;
    void* base_va = nullptr;
    std::vector<PhysicalSegmentHandle> segs;
    ASSERT_TRUE(allocate_segmented_vmem(backend, kArenaBytes, kVmemSegmentBytes, &base_va, &segs).ok());
    ASSERT_TRUE(backend.make_resident(base_va, kArenaBytes).ok());
    const PhysicalSegmentHandle orig_seg0 = segs[0];
    backend.fail_make_resident_after_n = backend.make_resident_calls;  // fail next make_resident (tmp_va)

    auto rr = repair_vmem_segment_inplace(backend, base_va, 0ULL, &segs[0], /*was_resident=*/true,
                                          12ULL * kGiB, kDefaultMinHostHeadroomBytes);
    ASSERT_TRUE(!rr.ok());
    ASSERT_EQ(backend.d2d_copies, 0ULL);      // MUST NOT D2D-copy onto non-resident tmp_va!
    ASSERT_EQ(segs[0].handle, orig_seg0.handle);
    ASSERT_TRUE(backend.phys_objs_.count(orig_seg0.handle) == 1u);
    free_segmented_vmem(backend, base_va, kArenaBytes, segs, true);
  }

  // 3. repair_vmem_segment_inplace MUST check make_resident(target_va) BEFORE destroying old_phys
  //    and roll back target_va -> old_phys if make_resident(target_va) fails!
  {
    FakeRatchetingTtmAdapter backend;
    void* base_va = nullptr;
    std::vector<PhysicalSegmentHandle> segs;
    ASSERT_TRUE(allocate_segmented_vmem(backend, kArenaBytes, kVmemSegmentBytes, &base_va, &segs).ok());
    ASSERT_TRUE(backend.make_resident(base_va, kArenaBytes).ok());
    const PhysicalSegmentHandle orig_seg0 = segs[0];
    // Next make_resident is tmp_va (succeeds); the one AFTER that is target_va (fails!).
    backend.fail_make_resident_after_n = backend.make_resident_calls + 1u;

    auto rr = repair_vmem_segment_inplace(backend, base_va, 0ULL, &segs[0], /*was_resident=*/true,
                                          12ULL * kGiB, kDefaultMinHostHeadroomBytes);
    ASSERT_TRUE(!rr.ok());
    ASSERT_EQ(segs[0].handle, orig_seg0.handle);
    ASSERT_TRUE(backend.phys_objs_.count(orig_seg0.handle) == 1u);  // old_phys MUST NOT be destroyed!
    ASSERT_EQ(backend.phys_objs_.size(), size_t(2));                // new_phys destroyed, 2 original live
    free_segmented_vmem(backend, base_va, kArenaBytes, segs, true);
  }

  // 4. Honest pde_2m_coverage_ratio: 32 probed Page2M leaves + 992 Unknown leaves in a 2 GiB arena
  //    MUST report 32/1024 (0.03125), NEVER blindly 1.0!
  {
    std::vector<PdeLeafKind> partial(1024u, PdeLeafKind::Unknown);
    for (size_t i = 0; i < 32u; ++i) partial[i] = PdeLeafKind::Page2M;
    ASSERT_NEAR(compute_pde_2m_coverage_ratio(partial), 32.0 / 1024.0, 1e-6);
  }

  // 5. Partial 64 MiB prefix bandwidth measurement on a 2 GiB arena MUST NOT stamp all 1,024 leaves
  //    as Page2M, and multi-arena bandwidth measurements MUST aggregate honestly (never clobbering
  //    arena_read_gbps_ with only the last arena).
  {
    struct UnprobedVmemAdapter final : PhysicalSegmentBackend {
      FakeRatchetingTtmAdapter inner;
      arcjet::Result<void*> reserve_va(uint64_t b, uint64_t a) override { return inner.reserve_va(b, a); }
      void free_va(void* p, uint64_t b) noexcept override { inner.free_va(p, b); }
      arcjet::Result<PhysicalSegmentHandle> create_physical(uint64_t b) override { return inner.create_physical(b); }
      void destroy_physical(PhysicalSegmentHandle h) noexcept override { inner.destroy_physical(h); }
      arcjet::Result<void> map_segment(void* va, uint64_t b, PhysicalSegmentHandle h) override { return inner.map_segment(va, b, h); }
      void unmap_segment(void* va, uint64_t b) noexcept override { inner.unmap_segment(va, b); }
      arcjet::Result<void> make_resident(void* va, uint64_t b) override { return inner.make_resident(va, b); }
      void evict_resident(void* va, uint64_t b) noexcept override { inner.evict_resident(va, b); }
      arcjet::Result<void> copy_d2d(void* d, const void* s, uint64_t b) override { return inner.copy_d2d(d, s, b); }
      // Return empty like LevelZeroSegmentedVmemAdapter so leaves stay Unknown until measured.
      std::vector<PdeLeafKind> inspect_leaves(void*, uint64_t) const override { return {}; }
    } unprobed;

    ZeContext ctx;
    ZeArenaAllocator alloc;
    ASSERT_TRUE(alloc.init(&ctx, kDefaultMinHostHeadroomBytes).ok());
    alloc.set_segment_backend_for_test(&unprobed);

    ArenaAllocOptions opts{};
    opts.zero_fill = false;
    opts.allow_keeper = false;
    opts.persistent = true;

    auto a1 = alloc.allocate_arena(2ULL * kGiB, opts);
    ASSERT_TRUE(a1.ok());
    // Unprobed arena MUST start at 0.0 (NOT blindly 1.0!).
    ASSERT_NEAR(alloc.pde_2m_coverage_ratio(), 0.0, 1e-9);

    // 64 MiB prefix probe on a 2 GiB arena MUST only classify 32/1024 leaves!
    alloc.record_arena_bandwidth_for_test(a1.value(), 64ULL * kMiB, 92.0);
    ASSERT_NEAR(alloc.pde_2m_coverage_ratio(), 32.0 / 1024.0, 1e-6);
    ASSERT_NEAR(alloc.arena_read_gbps(), 92.0, 1e-6);
    ASSERT_NEAR(alloc.min_arena_read_gbps(), 92.0, 1e-6);

    // Probing a second degraded 2 GiB arena (32 GB/s) and third healthy 2 GiB arena (90 GB/s):
    // arena_read_gbps MUST aggregate across all three (~71.33 GB/s), NOT clobber to 90.0!
    auto a2 = alloc.allocate_arena(2ULL * kGiB, opts);
    auto a3 = alloc.allocate_arena(2ULL * kGiB, opts);
    ASSERT_TRUE(a2.ok() && a3.ok());
    alloc.record_arena_bandwidth_for_test(a2.value(), 64ULL * kMiB, 32.0);
    alloc.record_arena_bandwidth_for_test(a3.value(), 64ULL * kMiB, 90.0);
    ASSERT_NEAR(alloc.arena_read_gbps(), (92.0 + 32.0 + 90.0) / 3.0, 1e-6);
    ASSERT_NEAR(alloc.min_arena_read_gbps(), 32.0, 1e-6);
    // Only 64 of 3072 regions across the 3 arenas were verified Page2M (a1: 32, a2: 0, a3: 32).
    ASSERT_NEAR(alloc.pde_2m_coverage_ratio(), 64.0 / 3072.0, 1e-6);

    alloc.shutdown();
  }

  // 6. NEO 26.44 callback returning Err rolls back target_va -> old_phys and NEVER destroys old_phys!
  {
    FakeRatchetingTtmAdapter backend;
    backend.store_real_bytes = true;
    backend.ratchet_fail_block_index = 18u;
    ZeContext ctx;
    ZeArenaAllocator alloc;
    ASSERT_TRUE(alloc.init(&ctx, kDefaultMinHostHeadroomBytes).ok());
    alloc.set_segment_backend_for_test(&backend);

    ArenaAllocOptions opts{};
    opts.zero_fill = false;
    opts.allow_keeper = false;
    opts.persistent = true;
    auto ar = alloc.allocate_arena(128ULL * kMiB, opts);
    ASSERT_TRUE(ar.ok());

    const uint64_t phys_before = backend.phys_objs_.size();
    alloc.set_vmem_remap_callback([](void*, uint64_t, uint64_t) -> arcjet::Result<void> {
      return arcjet::Result<void>::Err(arcjet::ErrorCode::GPU_ERROR, "closed CL invalidation failed");
    });
    auto rr = alloc.repair_degraded_segments(ar.value(), {}, 12ULL * kGiB, 256ULL * kMiB);
    ASSERT_TRUE(!rr.ok());
    ASSERT_EQ(backend.phys_objs_.size(), phys_before);  // old_phys intact, new_phys destroyed!
    ASSERT_EQ(alloc.vmem_repaired_segments(), 0ULL);
    alloc.shutdown();
  }
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
