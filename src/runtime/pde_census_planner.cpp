#include "pde_census_planner.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

#include "ze_arena.h"
#include "ze_context.h"

namespace arcjet::runtime {

double PdeCensusResult::pde_2m_coverage_ratio() const noexcept {
  return compute_pde_2m_coverage_ratio(leaves);
}

bool should_use_segmented_vmem(uint64_t mapped_bytes,
                               std::string_view drm_driver,
                               const char* env_val,
                               bool* is_valid_out) noexcept {
  if (is_valid_out) *is_valid_out = true;
  if (mapped_bytes < kVmemSegmentBytes || mapped_bytes > kArcjetMaxArenaBytes ||
      (mapped_bytes % kPdeRegionBytes) != 0ULL) {
    return false;
  }
  // Proven on live Arrow Lake-H silicon (`probe_a` on Linux 6.18.15 `xe` + NEO 26.44):
  // `zeVirtualMemMap` stitched 32 MiB segments with `ZE_PHYSICAL_MEM_FLAG_ALLOCATE_ON_DEVICE`
  // hits full 93.8 GB/s (100% 2 MiB leaves, zero -14% penalty). Keep OFF by default on `i915`.
  const bool default_on = (drm_driver == "xe");
  return ZeContext::parse_bool_env("ARCJET_ARENA_USE_VMEM", env_val, default_on, is_valid_out);
}

bool is_segmented_vmem_explicitly_forced(const char* env_val) noexcept {
  if (env_val == nullptr || env_val[0] == '\0') return false;
  bool valid = false;
  const bool val = ZeContext::parse_bool_env("ARCJET_ARENA_USE_VMEM", env_val, false, &valid);
  return valid && val;
}

double compute_pde_2m_coverage_ratio(const std::vector<PdeLeafKind>& leaves) noexcept {
  if (leaves.empty()) return 0.0;
  size_t count_2m = 0;
  for (PdeLeafKind k : leaves) {
    if (k == PdeLeafKind::Page2M) ++count_2m;
  }
  return static_cast<double>(count_2m) / static_cast<double>(leaves.size());
}

PdeCensusResult classify_pde_latencies(const std::vector<uint32_t>& cal2_a,
                                       const std::vector<uint32_t>& cal64_a,
                                       const std::vector<uint32_t>& reg_a,
                                       const std::vector<uint32_t>& reg_b,
                                       double ns_per_cycle) noexcept {
  PdeCensusResult out{};
  if (cal2_a.empty() || cal64_a.empty() || reg_a.size() != reg_b.size()) {
    return out;
  }

  const uint32_t min_cal2 = *std::min_element(cal2_a.begin(), cal2_a.end());
  std::vector<uint32_t> sorted_cal64 = cal64_a;
  std::nth_element(sorted_cal64.begin(), sorted_cal64.begin() + sorted_cal64.size() / 2u,
                   sorted_cal64.end());
  const double lo = static_cast<double>(min_cal2);
  const double hi = static_cast<double>(sorted_cal64[sorted_cal64.size() / 2u]);

  const double safe_ns = (std::isfinite(ns_per_cycle) && ns_per_cycle > 0.0) ? ns_per_cycle : 1.0;
  out.hit_ns = lo * safe_ns / 31.0;
  out.miss_ns = hi * safe_ns / 31.0;
  out.thresh_a = (lo + hi) * 0.5;
  out.thresh_b = out.thresh_a * (15.0 / 31.0);

  size_t ok2 = 0;
  for (uint32_t v : cal2_a) {
    if (static_cast<double>(v) < out.thresh_a) ++ok2;
  }
  size_t ok64 = 0;
  for (uint32_t v : cal64_a) {
    if (static_cast<double>(v) >= out.thresh_a) ++ok64;
  }
  out.ok2_pct = 100.0 * static_cast<double>(ok2) / static_cast<double>(cal2_a.size());
  out.ok64_pct = 100.0 * static_cast<double>(ok64) / static_cast<double>(cal64_a.size());
  out.usable = (lo > 0.0 && hi > 1.15 * lo && out.ok64_pct > 90.0);

  out.leaves.reserve(reg_a.size());
  for (size_t i = 0; i < reg_a.size(); ++i) {
    if (static_cast<double>(reg_a[i]) < out.thresh_a) {
      out.leaves.push_back(PdeLeafKind::Page2M);
    } else if (static_cast<double>(reg_b[i]) < out.thresh_b) {
      out.leaves.push_back(PdeLeafKind::Page64K);
    } else {
      out.leaves.push_back(PdeLeafKind::Page4K);
    }
  }
  return out;
}

std::vector<PdeLeafKind> classify_segment_bandwidths(const std::vector<double>& seg_gbps,
                                                     const std::vector<uint64_t>& seg_bytes,
                                                     double ref_2m_gbps,
                                                     double min_ok_gbps) noexcept {
  std::vector<PdeLeafKind> leaves;
  if (seg_gbps.size() != seg_bytes.size()) return leaves;
  const double thresh_2m =
      std::max(min_ok_gbps, (ref_2m_gbps > 0.0) ? (0.65 * ref_2m_gbps) : min_ok_gbps);
  const double thresh_4k = (ref_2m_gbps > 0.0) ? (0.28 * ref_2m_gbps) : 25.0;

  for (size_t i = 0; i < seg_gbps.size(); ++i) {
    const uint64_t n2m = std::max<uint64_t>(1ULL, seg_bytes[i] / kPdeRegionBytes);
    PdeLeafKind kind = PdeLeafKind::Unknown;
    const double g = seg_gbps[i];
    if (std::isfinite(g) && g > 0.0) {
      if (g >= thresh_2m) {
        kind = PdeLeafKind::Page2M;
      } else if (g < thresh_4k) {
        kind = PdeLeafKind::Page4K;
      } else {
        kind = PdeLeafKind::Page64K;
      }
    }
    leaves.insert(leaves.end(), static_cast<size_t>(n2m), kind);
  }
  return leaves;
}

SegmentRepairPlan plan_segment_repairs(const std::vector<PdeLeafKind>& leaves,
                                       uint64_t segment_bytes,
                                       uint64_t mem_available_bytes,
                                       uint64_t min_headroom_bytes,
                                       uint64_t buddy_2m_bytes,
                                       uint32_t max_segments_per_pass) noexcept {
  SegmentRepairPlan plan{};
  plan.total_2m_regions = leaves.size();
  plan.pde_2m_coverage_ratio = compute_pde_2m_coverage_ratio(leaves);
  if (leaves.empty() || segment_bytes < kPdeRegionBytes ||
      (segment_bytes % kPdeRegionBytes) != 0ULL) {
    return plan;
  }

  const size_t regs_per_seg = static_cast<size_t>(segment_bytes / kPdeRegionBytes);
  std::vector<uint32_t> degraded_segs;
  for (size_t i = 0; i < leaves.size(); ++i) {
    if (leaves[i] == PdeLeafKind::Page64K || leaves[i] == PdeLeafKind::Page4K) {
      ++plan.degraded_2m_regions;
      const uint32_t seg_idx = static_cast<uint32_t>(i / regs_per_seg);
      if (degraded_segs.empty() || degraded_segs.back() != seg_idx) {
        degraded_segs.push_back(seg_idx);
      }
    }
  }
  if (degraded_segs.empty() || max_segments_per_pass == 0u) {
    return plan;
  }

  // Enforce ADR-0003 >= 6 GiB host MemAvailable headroom for at least 1 temporary segment remap.
  if (mem_available_bytes > 0ULL && min_headroom_bytes > 0ULL) {
    if (!validate_mem_headroom(mem_available_bytes, segment_bytes, min_headroom_bytes).ok()) {
      plan.skipped_for_headroom = true;
      return plan;
    }
  }

  // Require at least 1 segment's worth of order-9+ (2 MiB) host buddy blocks before attempting remap.
  if (buddy_2m_bytes < segment_bytes) {
    plan.skipped_for_buddy = true;
    return plan;
  }

  const uint64_t buddy_cap = buddy_2m_bytes / segment_bytes;
  const size_t cap = static_cast<size_t>(
      std::min<uint64_t>(degraded_segs.size(),
                         std::min<uint64_t>(max_segments_per_pass, buddy_cap)));
  plan.segments_to_repair.assign(degraded_segs.begin(),
                                 degraded_segs.begin() + static_cast<std::ptrdiff_t>(cap));
  plan.total_repair_bytes = static_cast<uint64_t>(plan.segments_to_repair.size()) * segment_bytes;
  return plan;
}

Result<void> allocate_segmented_vmem(PhysicalSegmentBackend& backend,
                                     uint64_t total_bytes,
                                     uint64_t segment_bytes,
                                     void** out_base_va,
                                     std::vector<PhysicalSegmentHandle>* out_segments) {
  if (out_base_va == nullptr || out_segments == nullptr || total_bytes == 0ULL ||
      segment_bytes == 0ULL || (total_bytes % kPdeRegionBytes) != 0ULL ||
      (segment_bytes % kPdeRegionBytes) != 0ULL) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "allocate_segmented_vmem: invalid alignment or arguments");
  }
  *out_base_va = nullptr;
  out_segments->clear();

  auto va_res = backend.reserve_va(total_bytes, kPdeRegionBytes);
  if (!va_res.ok() || va_res.value() == nullptr) {
    return Result<void>::Err(
        va_res.ok() ? ErrorCode::GPU_ERROR : va_res.error(),
        va_res.ok() ? "reserve_va returned null" : va_res.message());
  }
  void* const base_va = va_res.value();
  if ((reinterpret_cast<uintptr_t>(base_va) % kPdeRegionBytes) != 0u) {
    backend.free_va(base_va, total_bytes);
    return Result<void>::Err(ErrorCode::GPU_ERROR,
                             "zeVirtualMemReserve returned non-2MiB-aligned address");
  }

  std::vector<PhysicalSegmentHandle> segs;
  const size_t expected_count =
      static_cast<size_t>((total_bytes + segment_bytes - 1ULL) / segment_bytes);
  segs.reserve(expected_count);

  auto rollback = [&]() noexcept {
    uint64_t off = 0ULL;
    for (const auto& s : segs) {
      void* seg_va =
          reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(base_va) + static_cast<size_t>(off));
      backend.unmap_segment(seg_va, s.bytes);
      backend.destroy_physical(s);
      off += s.bytes;
    }
    backend.free_va(base_va, total_bytes);
  };

  uint64_t offset = 0ULL;
  while (offset < total_bytes) {
    const uint64_t this_seg = std::min<uint64_t>(segment_bytes, total_bytes - offset);
    auto phys_res = backend.create_physical(this_seg);
    if (!phys_res.ok() || phys_res.value().handle == nullptr) {
      rollback();
      return Result<void>::Err(
          phys_res.ok() ? ErrorCode::GPU_ERROR : phys_res.error(),
          phys_res.ok() ? "create_physical returned null" : phys_res.message());
    }
    void* seg_va = reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(base_va) +
                                           static_cast<size_t>(offset));
    auto map_res = backend.map_segment(seg_va, this_seg, phys_res.value());
    if (!map_res.ok()) {
      backend.destroy_physical(phys_res.value());
      rollback();
      return map_res;
    }
    segs.push_back(phys_res.value());
    offset += this_seg;
  }

  *out_base_va = base_va;
  *out_segments = std::move(segs);
  return Result<void>::Ok();
}

void free_segmented_vmem(PhysicalSegmentBackend& backend,
                         void* base_va,
                         uint64_t total_bytes,
                         const std::vector<PhysicalSegmentHandle>& segments,
                         bool evict_resident) noexcept {
  if (base_va == nullptr) return;
  if (evict_resident && total_bytes > 0ULL) {
    backend.evict_resident(base_va, total_bytes);
  }
  uint64_t offset = 0ULL;
  for (const auto& seg : segments) {
    void* seg_va = reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(base_va) +
                                           static_cast<size_t>(offset));
    backend.unmap_segment(seg_va, seg.bytes);
    backend.destroy_physical(seg);
    offset += seg.bytes;
  }
  backend.free_va(base_va, total_bytes);
}

Result<void> repair_vmem_segment_inplace(PhysicalSegmentBackend& backend,
                                         void* base_va,
                                         uint64_t seg_offset,
                                         PhysicalSegmentHandle* seg_io,
                                         bool was_resident,
                                         uint64_t mem_available_bytes,
                                         uint64_t min_headroom_bytes,
                                         const VmemRemapCallback& on_vmem_remapped) {
  if (base_va == nullptr || seg_io == nullptr || seg_io->handle == nullptr ||
      seg_io->bytes == 0ULL) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "repair_vmem_segment_inplace: invalid segment");
  }
  const uint64_t seg_bytes = seg_io->bytes;

  // Enforce ADR-0003 >= 6 GiB host headroom before allocating temporary replacement physical memory.
  if (mem_available_bytes > 0ULL) {
    auto hr = validate_mem_headroom(mem_available_bytes, seg_bytes, min_headroom_bytes);
    if (!hr.ok()) return hr;
  }

  // 1. Allocate replacement physical segment + temporary VA mapping for D2D copy.
  auto new_phys_res = backend.create_physical(seg_bytes);
  if (!new_phys_res.ok() || new_phys_res.value().handle == nullptr) {
    return Result<void>::Err(
        new_phys_res.ok() ? ErrorCode::GPU_ERROR : new_phys_res.error(),
        new_phys_res.ok() ? "create_physical returned null" : new_phys_res.message());
  }
  const PhysicalSegmentHandle new_phys = new_phys_res.value();

  auto tmp_va_res = backend.reserve_va(seg_bytes, kPdeRegionBytes);
  if (!tmp_va_res.ok() || tmp_va_res.value() == nullptr) {
    backend.destroy_physical(new_phys);
    return Result<void>::Err(
        tmp_va_res.ok() ? ErrorCode::GPU_ERROR : tmp_va_res.error(),
        tmp_va_res.ok() ? "reserve_va(tmp) returned null" : tmp_va_res.message());
  }
  void* const tmp_va = tmp_va_res.value();

  auto tmp_map = backend.map_segment(tmp_va, seg_bytes, new_phys);
  if (!tmp_map.ok()) {
    backend.free_va(tmp_va, seg_bytes);
    backend.destroy_physical(new_phys);
    return tmp_map;
  }
  // VMM ranges lack USM auto-residency: NEVER run copy_d2d onto a non-resident tmp_va.
  auto tmp_res = backend.make_resident(tmp_va, seg_bytes);
  if (!tmp_res.ok()) {
    backend.unmap_segment(tmp_va, seg_bytes);
    backend.free_va(tmp_va, seg_bytes);
    backend.destroy_physical(new_phys);
    return tmp_res;
  }

  // 2. Preserve 100% of live data via D2D copy from the old VA into the replacement segment.
  void* const target_va = reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(base_va) +
                                                  static_cast<size_t>(seg_offset));
  auto cp = backend.copy_d2d(tmp_va, target_va, seg_bytes);
  backend.evict_resident(tmp_va, seg_bytes);
  backend.unmap_segment(tmp_va, seg_bytes);
  backend.free_va(tmp_va, seg_bytes);
  if (!cp.ok()) {
    backend.destroy_physical(new_phys);
    return cp;
  }

  // 3. Swap mapping in-place at the EXACT same virtual address `target_va`, checking EVERY
  //    map_segment / make_resident / invalidation status BEFORE destroying `old_phys`.
  const PhysicalSegmentHandle old_phys = *seg_io;
  auto rollback_to_old = [&]() -> std::string {
    std::string rb_err;
    auto rmap = backend.map_segment(target_va, seg_bytes, old_phys);
    if (!rmap.ok()) {
      rb_err = "rollback map_segment failed: " + rmap.message();
      std::fprintf(stderr, "[arcjet-arena] ERROR: %s\n", rb_err.c_str());
    } else if (was_resident) {
      auto rres = backend.make_resident(target_va, seg_bytes);
      if (!rres.ok()) {
        rb_err = "rollback make_resident failed: " + rres.message();
        std::fprintf(stderr, "[arcjet-arena] ERROR: %s\n", rb_err.c_str());
      }
    }
    backend.destroy_physical(new_phys);
    return rb_err;
  };

  if (was_resident) {
    backend.evict_resident(target_va, seg_bytes);
  }
  backend.unmap_segment(target_va, seg_bytes);
  auto remap = backend.map_segment(target_va, seg_bytes, new_phys);
  if (!remap.ok()) {
    const std::string rb = rollback_to_old();
    return Result<void>::Err(remap.error(),
                             rb.empty() ? remap.message() : (remap.message() + "; " + rb));
  }
  if (was_resident) {
    auto target_res = backend.make_resident(target_va, seg_bytes);
    if (!target_res.ok()) {
      backend.unmap_segment(target_va, seg_bytes);
      const std::string rb = rollback_to_old();
      return Result<void>::Err(
          target_res.error(),
          rb.empty() ? target_res.message() : (target_res.message() + "; " + rb));
    }
  }
  // NEO 26.44 closed-CL UAF protection: invalidate closed command lists BEFORE freeing `old_phys`.
  if (on_vmem_remapped) {
    auto inv = on_vmem_remapped(base_va, seg_offset, seg_bytes);
    if (!inv.ok()) {
      if (was_resident) {
        backend.evict_resident(target_va, seg_bytes);
      }
      backend.unmap_segment(target_va, seg_bytes);
      const std::string rb = rollback_to_old();
      return Result<void>::Err(inv.error(),
                               rb.empty() ? inv.message() : (inv.message() + "; " + rb));
    }
  }

  backend.destroy_physical(old_phys);
  *seg_io = new_phys;
  return Result<void>::Ok();
}

}  // namespace arcjet::runtime
