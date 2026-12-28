#pragma once

#include <sys/mman.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace arcjet::runtime {

/// Anonymous `mmap` backing buffer aligned to `2 MiB` (+ `MADV_HUGEPAGE`) when `>= 2 MiB`,
/// or OS page-aligned when `< 2 MiB` (so small unit-test caches stay exact without 2 MiB inflation).
class AnonThpBuffer {
 public:
  AnonThpBuffer() = default;
  ~AnonThpBuffer() { reset(); }

  AnonThpBuffer(const AnonThpBuffer&) = delete;
  AnonThpBuffer& operator=(const AnonThpBuffer&) = delete;

  bool allocate(size_t bytes, size_t os_page_size) noexcept {
    reset();
    if (bytes == 0u) return true;
    const size_t ps = (os_page_size > 0u) ? os_page_size : 4096u;
    constexpr size_t kHugeAlign = 2ULL * 1024ULL * 1024ULL;
    if (bytes > std::numeric_limits<size_t>::max() - 2u * kHugeAlign) return false;

    if (bytes >= kHugeAlign) {
      const size_t aligned_len = ((bytes + kHugeAlign - 1u) / kHugeAlign) * kHugeAlign;
      const size_t over_len = aligned_len + kHugeAlign;
      void* raw = ::mmap(nullptr, over_len, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      if (raw == MAP_FAILED) return false;

      const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(raw);
      const uintptr_t aligned_addr =
          ((raw_addr + kHugeAlign - 1u) / kHugeAlign) * kHugeAlign;
      const size_t prefix = static_cast<size_t>(aligned_addr - raw_addr);
      const size_t suffix = over_len - prefix - aligned_len;
      if (prefix > 0u) (void)::munmap(raw, prefix);
      if (suffix > 0u) {
        (void)::munmap(reinterpret_cast<void*>(aligned_addr + aligned_len), suffix);
      }
      ptr_ = reinterpret_cast<uint8_t*>(aligned_addr);
      mapped_bytes_ = aligned_len;
#ifdef MADV_HUGEPAGE
      (void)::madvise(ptr_, mapped_bytes_, MADV_HUGEPAGE);
#endif
      return true;
    }

    const size_t page_len = ((bytes + ps - 1u) / ps) * ps;
    void* raw = ::mmap(nullptr, page_len, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) return false;
    ptr_ = static_cast<uint8_t*>(raw);
    mapped_bytes_ = page_len;
    return true;
  }

  void reset() noexcept {
    if (ptr_ != nullptr && mapped_bytes_ > 0u) {
      (void)::munmap(ptr_, mapped_bytes_);
    }
    ptr_ = nullptr;
    mapped_bytes_ = 0u;
  }

  uint8_t* data() noexcept { return ptr_; }
  const uint8_t* data() const noexcept { return ptr_; }
  size_t mapped_bytes() const noexcept { return mapped_bytes_; }

 private:
  uint8_t* ptr_ = nullptr;
  size_t mapped_bytes_ = 0u;
};

/// Bounded 64-shard 4-way CLOCK (or 1-way direct-mapped for tiny test budgets) raw-row cache.
/// Lock-protected copy on hit guarantees concurrent evictions never tear a row mid-dequant.
class EngramShardedRowCache {
 public:
  static constexpr size_t kNumShards = 64u;
  static constexpr size_t kShardMask = kNumShards - 1u;
  static constexpr uint64_t kEmptyTag = std::numeric_limits<uint64_t>::max();

  EngramShardedRowCache() = default;
  ~EngramShardedRowCache() { reset(); }

  EngramShardedRowCache(const EngramShardedRowCache&) = delete;
  EngramShardedRowCache& operator=(const EngramShardedRowCache&) = delete;

  bool init(uint64_t budget_bytes, size_t row_stride, size_t os_page_size) {
    reset();
    if (budget_bytes == 0u || row_stride == 0u) return true;

    stride_ = row_stride;
    const uint64_t total_logical_slots =
        std::max<uint64_t>(kNumShards, budget_bytes / static_cast<uint64_t>(row_stride));
    const size_t raw_per_shard =
        std::max<size_t>(1u, static_cast<size_t>(total_logical_slots / kNumShards));
    if (raw_per_shard >= 4u) {
      ways_ = 4u;
      sets_per_shard_ = raw_per_shard / 4u;
    } else {
      ways_ = 1u;
      sets_per_shard_ = raw_per_shard;
    }
    slots_per_shard_ = sets_per_shard_ * ways_;
    shard_data_bytes_ = slots_per_shard_ * stride_;

    const size_t total_data_bytes = kNumShards * shard_data_bytes_;
    if (!arena_.allocate(total_data_bytes, os_page_size)) {
      reset();
      return false;
    }

    for (size_t s = 0; s < kNumShards; ++s) {
      shards_[s].sets.assign(sets_per_shard_, SetMeta{});
      shards_[s].evictions.store(0u, std::memory_order_relaxed);
      shards_[s].lock.clear(std::memory_order_relaxed);
    }
    enabled_ = true;
    return true;
  }

  void reset() noexcept {
    enabled_ = false;
    arena_.reset();
    for (auto& s : shards_) {
      s.sets.clear();
      s.sets.shrink_to_fit();
      s.evictions.store(0u, std::memory_order_relaxed);
      s.lock.clear(std::memory_order_relaxed);
    }
    stride_ = 0u;
    ways_ = 0u;
    sets_per_shard_ = 0u;
    slots_per_shard_ = 0u;
    shard_data_bytes_ = 0u;
  }

  bool enabled() const noexcept { return enabled_; }
  size_t mapped_bytes() const noexcept { return arena_.mapped_bytes(); }

  static uint64_t estimate_total_bytes(uint64_t budget_bytes, size_t row_stride) noexcept {
    if (budget_bytes == 0u || row_stride == 0u) return 0u;
    const uint64_t total_slots =
        std::max<uint64_t>(kNumShards, budget_bytes / static_cast<uint64_t>(row_stride));
    const uint64_t raw_per_shard = std::max<uint64_t>(1u, total_slots / kNumShards);
    const uint64_t ways = (raw_per_shard >= 4u) ? 4u : 1u;
    const uint64_t sets_per_shard = raw_per_shard / ways;
    const uint64_t slots_per_shard = sets_per_shard * ways;
    const uint64_t data_bytes = kNumShards * slots_per_shard * static_cast<uint64_t>(row_stride);
    constexpr uint64_t kHuge = 2ULL * 1024ULL * 1024ULL;
    const uint64_t mapped_data =
        (data_bytes >= kHuge) ? (((data_bytes + kHuge - 1ULL) / kHuge) * kHuge) : data_bytes;
    const uint64_t meta_bytes = kNumShards * sets_per_shard * sizeof(SetMeta);
    return mapped_data + meta_bytes;
  }

  bool lookup_and_copy(uint64_t row_id, uint8_t* dst_row) noexcept {
    if (!enabled_) return false;
    const uint64_t h = mix64(row_id);
    const size_t s_idx = static_cast<size_t>(h & kShardMask);
    const size_t set_idx = static_cast<size_t>((h >> 6) % sets_per_shard_);
    Shard& sh = shards_[s_idx];

    sh.acquire();
    SetMeta& sm = sh.sets[set_idx];
    for (size_t w = 0; w < ways_; ++w) {
      if (sm.tags[w] == row_id) {
        sm.ref_bits = static_cast<uint8_t>(sm.ref_bits | (1u << w));
        const uint8_t* src = slot_ptr(s_idx, set_idx * ways_ + w);
        std::memcpy(dst_row, src, stride_);
        sh.release();
        return true;
      }
    }
    sh.release();
    return false;
  }

  void insert(uint64_t row_id, const uint8_t* src_row) noexcept {
    if (!enabled_) return;
    const uint64_t h = mix64(row_id);
    const size_t s_idx = static_cast<size_t>(h & kShardMask);
    const size_t set_idx = static_cast<size_t>((h >> 6) % sets_per_shard_);
    Shard& sh = shards_[s_idx];

    sh.acquire();
    SetMeta& sm = sh.sets[set_idx];
    for (size_t w = 0; w < ways_; ++w) {
      if (sm.tags[w] == row_id) {
        sm.ref_bits = static_cast<uint8_t>(sm.ref_bits | (1u << w));
        sh.release();
        return;
      }
    }
    for (size_t w = 0; w < ways_; ++w) {
      if (sm.tags[w] == kEmptyTag) {
        sm.tags[w] = row_id;
        sm.ref_bits = static_cast<uint8_t>(sm.ref_bits | (1u << w));
        std::memcpy(slot_ptr(s_idx, set_idx * ways_ + w), src_row, stride_);
        sh.release();
        return;
      }
    }

    size_t victim = sm.hand;
    if (ways_ == 4u) {
      while ((sm.ref_bits & (1u << victim)) != 0u) {
        sm.ref_bits = static_cast<uint8_t>(sm.ref_bits & ~(1u << victim));
        victim = (victim + 1u) & 3u;
      }
      sm.hand = static_cast<uint8_t>((victim + 1u) & 3u);
    } else {
      victim = 0u;
    }
    sm.tags[victim] = row_id;
    sm.ref_bits = static_cast<uint8_t>(sm.ref_bits | (1u << victim));
    std::memcpy(slot_ptr(s_idx, set_idx * ways_ + victim), src_row, stride_);
    sh.evictions.fetch_add(1u, std::memory_order_relaxed);
    sh.release();
  }

  uint64_t total_evictions() const noexcept {
    uint64_t sum = 0u;
    for (const auto& s : shards_) {
      sum += s.evictions.load(std::memory_order_relaxed);
    }
    return sum;
  }

 private:
  struct SetMeta {
    std::array<uint64_t, 4> tags{kEmptyTag, kEmptyTag, kEmptyTag, kEmptyTag};
    uint8_t ref_bits = 0u;
    uint8_t hand = 0u;
  };

  struct alignas(64) Shard {
    std::atomic_flag lock{};
    std::atomic<uint64_t> evictions{0u};
    std::vector<SetMeta> sets;

    void acquire() noexcept {
      while (lock.test_and_set(std::memory_order_acquire)) {
#if defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#elif defined(__aarch64__)
        __asm__ __volatile__("yield" ::: "memory");
#endif
      }
    }
    void release() noexcept { lock.clear(std::memory_order_release); }
  };

  static inline uint64_t mix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
  }

  uint8_t* slot_ptr(size_t shard_idx, size_t slot_in_shard) noexcept {
    return arena_.data() + shard_idx * shard_data_bytes_ + slot_in_shard * stride_;
  }

  bool enabled_ = false;
  size_t stride_ = 0u;
  size_t ways_ = 0u;
  size_t sets_per_shard_ = 0u;
  size_t slots_per_shard_ = 0u;
  size_t shard_data_bytes_ = 0u;
  AnonThpBuffer arena_;
  std::array<Shard, kNumShards> shards_{};
};

}  // namespace arcjet::runtime
