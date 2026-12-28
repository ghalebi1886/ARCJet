#include "hugepage.h"

#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>

#include "ze_arena.h"

namespace arcjet::runtime {

namespace {

inline size_t align_up_gran(size_t bytes, size_t gran) noexcept {
  return (bytes + gran - 1ULL) & ~(gran - 1ULL);
}

inline size_t os_base_page_size() noexcept {
  const long ps = ::sysconf(_SC_PAGESIZE);
  return (ps > 0) ? static_cast<size_t>(ps) : 4096ULL;
}

#if defined(__linux__)
uint64_t read_sysfs_u64(const char* path) noexcept {
  std::ifstream ifs(path);
  if (!ifs.is_open()) return 0;
  unsigned long long v = 0;
  if (!(ifs >> v)) return 0;
  return static_cast<uint64_t>(v);
}
#endif

}  // namespace

uint64_t query_host_hugetlb_1g_free_pages() noexcept {
#if defined(__linux__)
  const uint64_t free_pg =
      read_sysfs_u64("/sys/kernel/mm/hugepages/hugepages-1048576kB/free_hugepages");
  const uint64_t overcommit =
      read_sysfs_u64("/sys/kernel/mm/hugepages/hugepages-1048576kB/nr_overcommit_hugepages");
  const uint64_t surplus =
      read_sysfs_u64("/sys/kernel/mm/hugepages/hugepages-1048576kB/surplus_hugepages");
  const uint64_t avail_overcommit = (overcommit > surplus) ? (overcommit - surplus) : 0ULL;
  return free_pg + avail_overcommit;
#else
  return 0;
#endif
}

uint64_t query_host_hugetlb_2m_free_pages() noexcept {
#if defined(__linux__)
  const uint64_t free_pg =
      read_sysfs_u64("/sys/kernel/mm/hugepages/hugepages-2048kB/free_hugepages");
  const uint64_t overcommit =
      read_sysfs_u64("/sys/kernel/mm/hugepages/hugepages-2048kB/nr_overcommit_hugepages");
  const uint64_t surplus =
      read_sysfs_u64("/sys/kernel/mm/hugepages/hugepages-2048kB/surplus_hugepages");
  const uint64_t avail_overcommit = (overcommit > surplus) ? (overcommit - surplus) : 0ULL;
  return free_pg + avail_overcommit;
#else
  return 0;
#endif
}

size_t query_mapping_page_size_bytes(const void* ptr, size_t len) noexcept {
  if (!ptr || len == 0) return 0;
#if defined(__linux__)
  const uintptr_t target = reinterpret_cast<uintptr_t>(ptr);
  std::ifstream ifs("/proc/self/smaps");
  if (!ifs.is_open()) return os_base_page_size();

  std::string line;
  bool in_vma = false;
  uint64_t kernel_page_kb = 0;
  uint64_t rss_kb = 0;
  uint64_t anon_huge_kb = 0;
  uint64_t shmem_pmd_kb = 0;
  uint64_t hugetlb_kb = 0;

  while (std::getline(ifs, line)) {
    unsigned long long lo = 0, hi = 0;
    if (line.find('-') != std::string::npos &&
        std::sscanf(line.c_str(), "%llx-%llx", &lo, &hi) == 2) {
      if (in_vma) break;
      in_vma = (target >= static_cast<uintptr_t>(lo) && target < static_cast<uintptr_t>(hi));
      continue;
    }
    if (!in_vma) continue;
    unsigned long long kb = 0;
    if (line.rfind("KernelPageSize:", 0) == 0 &&
        std::sscanf(line.c_str(), "KernelPageSize: %llu kB", &kb) == 1) {
      kernel_page_kb = kb;
    } else if (line.rfind("Rss:", 0) == 0 &&
               std::sscanf(line.c_str(), "Rss: %llu kB", &kb) == 1) {
      rss_kb = kb;
    } else if (line.rfind("AnonHugePages:", 0) == 0 &&
               std::sscanf(line.c_str(), "AnonHugePages: %llu kB", &kb) == 1) {
      anon_huge_kb = kb;
    } else if (line.rfind("ShmemPmdMapped:", 0) == 0 &&
               std::sscanf(line.c_str(), "ShmemPmdMapped: %llu kB", &kb) == 1) {
      shmem_pmd_kb = kb;
    } else if (line.rfind("Hugetlb:", 0) == 0 &&
               std::sscanf(line.c_str(), "Hugetlb: %llu kB", &kb) == 1) {
      hugetlb_kb = kb;
    }
  }
  if (!in_vma) return os_base_page_size();
  if (hugetlb_kb > 0 && kernel_page_kb > 0) {
    return static_cast<size_t>(kernel_page_kb * 1024ULL);
  }
  if (anon_huge_kb >= 2048ULL || shmem_pmd_kb >= 2048ULL ||
      (rss_kb > 0 && (anon_huge_kb + shmem_pmd_kb) * 2ULL >= rss_kb)) {
    return kHugepageSizeBytes;
  }
  if (kernel_page_kb > 0) {
    return static_cast<size_t>(kernel_page_kb * 1024ULL);
  }
  return os_base_page_size();
#else
  return os_base_page_size();
#endif
}

HugepageBuffer::~HugepageBuffer() {
  release();
}

HugepageBuffer::HugepageBuffer(HugepageBuffer&& other) noexcept
    : ptr_(other.ptr_),
      requested_bytes_(other.requested_bytes_),
      mapped_bytes_(other.mapped_bytes_),
      mlocked_(other.mlocked_),
      thp_advised_(other.thp_advised_),
      is_1g_hugepage_(other.is_1g_hugepage_) {
  other.ptr_ = nullptr;
  other.requested_bytes_ = 0;
  other.mapped_bytes_ = 0;
  other.mlocked_ = false;
  other.thp_advised_ = false;
  other.is_1g_hugepage_ = false;
}

HugepageBuffer& HugepageBuffer::operator=(HugepageBuffer&& other) noexcept {
  if (this != &other) {
    release();
    ptr_ = other.ptr_;
    requested_bytes_ = other.requested_bytes_;
    mapped_bytes_ = other.mapped_bytes_;
    mlocked_ = other.mlocked_;
    thp_advised_ = other.thp_advised_;
    is_1g_hugepage_ = other.is_1g_hugepage_;
    other.ptr_ = nullptr;
    other.requested_bytes_ = 0;
    other.mapped_bytes_ = 0;
    other.mlocked_ = false;
    other.thp_advised_ = false;
    other.is_1g_hugepage_ = false;
  }
  return *this;
}

Result<void> HugepageBuffer::allocate(size_t bytes,
                                      bool try_mlock,
                                      uint64_t min_host_headroom_bytes) {
  release();
  if (bytes == 0) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "HugepageBuffer::allocate: zero-byte request");
  }

  const uint64_t avail = query_host_mem_available_bytes();

#if defined(__linux__) && defined(MAP_HUGETLB) && defined(MAP_HUGE_1GB)
  // Attempt 1 GiB hugetlb pages first when the request is >= 512 MiB and free 1 GiB pages exist.
  if (bytes >= (kHugepage1GBytes / 2ULL) && query_host_hugetlb_1g_free_pages() > 0) {
    const size_t aligned_1g = align_up_gran(bytes, kHugepage1GBytes);
    if (aligned_1g >= bytes) {
      bool headroom_ok = true;
      if (avail > 0 && min_host_headroom_bytes > 0) {
        headroom_ok = validate_mem_headroom(avail, static_cast<uint64_t>(aligned_1g),
                                            min_host_headroom_bytes)
                          .ok();
      }
      if (headroom_ok) {
        void* p1g = ::mmap(nullptr, aligned_1g, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_HUGE_1GB, -1, 0);
        if (p1g != MAP_FAILED) {
          ptr_ = p1g;
          requested_bytes_ = bytes;
          mapped_bytes_ = aligned_1g;
          is_1g_hugepage_ = true;
          return Result<void>::Ok();
        }
      }
    }
  }
#endif

  const size_t aligned_bytes = align_up_gran(bytes, kHugepageSizeBytes);
  if (aligned_bytes < bytes) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "HugepageBuffer::allocate: size overflow");
  }

  // Enforce host MemAvailable headroom guard on Linux (ADR-0003).
  if (avail > 0 && min_host_headroom_bytes > 0) {
    auto hr = validate_mem_headroom(avail, static_cast<uint64_t>(aligned_bytes),
                                    min_host_headroom_bytes);
    if (!hr.ok()) return hr;
  }

  // Over-map by 2 MiB and trim leading/trailing slack to guarantee exact 2 MiB alignment
  // on both Linux and macOS without wasting virtual or resident pages.
  const size_t reserve_bytes = aligned_bytes + kHugepageSizeBytes;
  if (reserve_bytes < aligned_bytes) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "HugepageBuffer::allocate: reserve overflow");
  }

  void* raw = ::mmap(nullptr, reserve_bytes, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (raw == MAP_FAILED) {
    std::ostringstream oss;
    oss << "HugepageBuffer::allocate: mmap(" << reserve_bytes
        << ") failed: " << std::strerror(errno);
    return Result<void>::Err(ErrorCode::OUT_OF_MEMORY, oss.str());
  }

  const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(raw);
  const uintptr_t aligned_addr =
      (raw_addr + kHugepageSizeBytes - 1ULL) & ~(kHugepageSizeBytes - 1ULL);
  const size_t prefix = static_cast<size_t>(aligned_addr - raw_addr);
  const size_t suffix = reserve_bytes - prefix - aligned_bytes;

  if (prefix > 0) {
    (void)::munmap(raw, prefix);
  }
  if (suffix > 0) {
    (void)::munmap(reinterpret_cast<void*>(aligned_addr + aligned_bytes), suffix);
  }

  ptr_ = reinterpret_cast<void*>(aligned_addr);
  requested_bytes_ = bytes;
  mapped_bytes_ = aligned_bytes;

#ifdef MADV_HUGEPAGE
  if (::madvise(ptr_, mapped_bytes_, MADV_HUGEPAGE) == 0) {
    thp_advised_ = true;
  }
#endif

  if (try_mlock) {
    struct rlimit rl{};
    bool allowed = false;
    if (::getrlimit(RLIMIT_MEMLOCK, &rl) == 0) {
      allowed = (rl.rlim_cur == RLIM_INFINITY) ||
                (static_cast<uint64_t>(mapped_bytes_) <= static_cast<uint64_t>(rl.rlim_cur));
    }
    if (allowed) {
      if (::mlock(ptr_, mapped_bytes_) == 0) {
        mlocked_ = true;
      }
    }
  }

  return Result<void>::Ok();
}

size_t HugepageBuffer::page_size_bytes() const noexcept {
  if (!ptr_) return 0;
  if (is_1g_hugepage_) return kHugepage1GBytes;
  return query_mapping_page_size_bytes(ptr_, mapped_bytes_);
}

void HugepageBuffer::release() noexcept {
  if (ptr_ != nullptr) {
    if (mlocked_) {
      (void)::munlock(ptr_, mapped_bytes_);
    }
    (void)::munmap(ptr_, mapped_bytes_);
  }
  ptr_ = nullptr;
  requested_bytes_ = 0;
  mapped_bytes_ = 0;
  mlocked_ = false;
  thp_advised_ = false;
  is_1g_hugepage_ = false;
}

}  // namespace arcjet::runtime
