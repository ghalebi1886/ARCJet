#pragma once

#include <cstddef>
#include <cstdint>

#include "arcjet/types.h"

namespace arcjet::runtime {

/// Standard 2 MiB transparent hugepage granularity (ADR-0003).
inline constexpr size_t kHugepageSizeBytes = 2ULL * 1024 * 1024;

/// 1 GiB hugetlb page granularity when pre-allocated in `/sys/kernel/mm/hugepages/hugepages-1048576kB`.
inline constexpr size_t kHugepage1GBytes = 1024ULL * 1024 * 1024;

/// Query number of currently available 1 GiB hugetlb pages from Linux sysfs (0 if unavailable).
uint64_t query_host_hugetlb_1g_free_pages() noexcept;

/// Query number of currently available 2 MiB hugetlb pages from Linux sysfs (0 if unavailable).
uint64_t query_host_hugetlb_2m_free_pages() noexcept;

/// Inspect `/proc/self/smaps` (Linux) to determine the actual kernel backing page size
/// of `[ptr, ptr + len)`. Falls back to `sysconf(_SC_PAGESIZE)` on non-Linux hosts.
size_t query_mapping_page_size_bytes(const void* ptr, size_t len) noexcept;

/// RAII hugepage-backed host memory buffer: uses 1 GiB hugetlb when available and appropriate
/// (`bytes >= 512 MiB`), falling back to 2 MiB-aligned anonymous `mmap` + `MADV_HUGEPAGE` (Linux)
/// and optional best-effort `mlock` respecting container `RLIMIT_MEMLOCK` and host RAM headroom.
class HugepageBuffer {
 public:
  HugepageBuffer() = default;
  ~HugepageBuffer();

  HugepageBuffer(const HugepageBuffer&) = delete;
  HugepageBuffer& operator=(const HugepageBuffer&) = delete;

  HugepageBuffer(HugepageBuffer&& other) noexcept;
  HugepageBuffer& operator=(HugepageBuffer&& other) noexcept;

  /// Allocate at least `bytes` with largest available hugepage alignment (1 GiB -> 2 MiB fallback).
  /// If `try_mlock` is true, attempts `mlock()` only when within `RLIMIT_MEMLOCK` and host
  /// `MemAvailable` headroom; failure to `mlock` degrades gracefully without failing allocation.
  Result<void> allocate(size_t bytes,
                        bool try_mlock = false,
                        uint64_t min_host_headroom_bytes = 6ULL * 1024 * 1024 * 1024);

  /// Release mapping cleanly (and `munlock` if locked).
  void release() noexcept;

  void* data() noexcept { return ptr_; }
  const void* data() const noexcept { return ptr_; }
  size_t size() const noexcept { return requested_bytes_; }
  size_t capacity() const noexcept { return mapped_bytes_; }
  bool is_allocated() const noexcept { return ptr_ != nullptr; }
  bool is_mlocked() const noexcept { return mlocked_; }
  bool is_thp_advised() const noexcept { return thp_advised_; }
  bool is_1g_hugepage() const noexcept { return is_1g_hugepage_; }

  /// Runtime-verified kernel backing page size in bytes (queried live via `/proc/self/smaps`).
  size_t page_size_bytes() const noexcept;

 private:
  void* ptr_ = nullptr;
  size_t requested_bytes_ = 0;
  size_t mapped_bytes_ = 0;
  bool mlocked_ = false;
  bool thp_advised_ = false;
  bool is_1g_hugepage_ = false;
};

}  // namespace arcjet::runtime
