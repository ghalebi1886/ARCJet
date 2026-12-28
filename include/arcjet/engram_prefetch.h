#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "arcjet/format.h"
#include "arcjet/types.h"

namespace arcjet::runtime {

/// Resolve effective direct-IO row cache size in bytes, honoring `ARCJET_ENGRAM_CACHE_MIB`
/// (clamped safely to `[64, 1024]` MiB; preserves `opts_row_cache_bytes` when unset/empty or
/// invalid).
uint64_t resolve_engram_cache_bytes(uint64_t opts_row_cache_bytes,
                                    const char* env_val,
                                    bool* is_valid_out = nullptr) noexcept;

/// Options for opening the companion `.arcjet-engram` table (ADR-0002/0003).
struct EngramOpenOptions {
  std::string engram_path;
  bool pin_in_ram = false;          // If true, copy table into 2 MiB THP RAM buffer (takes precedence)
  uint64_t min_host_headroom_bytes = 6ULL * 1024 * 1024 * 1024;
  /// Ticket 37: Low-RAM cached streaming mode. Skips `mmap` of the 11.5+ GB table (eliminating
  /// cgroup page-cache growth), opens with `O_DIRECT` (falling back cleanly to `O_RDONLY` +
  /// `POSIX_FADV_DONTNEED` on `EINVAL`), caches hot raw rows in a bounded 64-shard row cache, and
  /// batches cache misses via deduplicated, offset-sorted parallel `pread`s across 16 workers.
  bool direct_io = false;
  uint64_t row_cache_bytes = 256ULL * 1024 * 1024;
};

/// Frozen contract for Engram (PLE) n-gram hashing & table gathering
/// (src/runtime/engram/ — initial synchronous impl in T05, replaced with
/// lock-free P-core async prefetcher in T11 without changing this header).
class EngramPrefetcher {
 public:
  EngramPrefetcher();
  ~EngramPrefetcher();

  EngramPrefetcher(const EngramPrefetcher&) = delete;
  EngramPrefetcher& operator=(const EngramPrefetcher&) = delete;

  /// Open `.arcjet-engram` v1 file via `mmap` (or 2 MiB THP RAM pin if requested).
  Result<void> open(const EngramOpenOptions& opts);

  /// Release mapping / RAM buffer and stop any background worker threads.
  void close() noexcept;

  bool is_open() const noexcept;
  const ArcjetEngramHeader& header() const noexcept;
  uint32_t total_heads() const noexcept;
  uint32_t embed_dim() const noexcept;
  bool is_pinned_ram() const noexcept;
  bool is_direct_io() const noexcept;
  bool is_io_uring_active() const noexcept;
  uint64_t row_cache_budget_bytes() const noexcept;

  /// Direct-IO sharded row-cache & NVMe read telemetry (0 in `mmap` / `pin_in_ram` modes).
  uint64_t cache_hits() const noexcept;
  uint64_t cache_misses() const noexcept;
  uint64_t cache_evictions() const noexcept;
  uint64_t direct_blocks_read() const noexcept;
  uint64_t direct_pread_calls() const noexcept;

  /// Begin prefetching/gathering `[T, embed_dim()]` FP32 embeddings for token positions
  /// `[pos0 .. pos0 + T - 1]` using `token_history[0 .. pos0 + T - 1]`.
  /// Writes directly into caller-provided `dst_host_f32` (typically `USM_Host` handoff buffer).
  Result<void> prefetch_async(const uint32_t* token_history,
                              size_t pos0,
                              size_t T,
                              float* dst_host_f32);

  /// Non-blocking lookahead cache warmup for upcoming positions `[pos0 .. pos0 + T - 1]`.
  /// Synchronously hashes required row IDs (never retaining `token_history`) and populates the
  /// sharded row cache in the background at lower priority than `prefetch_async` (does not affect
  /// `wait_ready()`).
  Result<void> warm_ahead_async(const uint32_t* token_history,
                                size_t pos0,
                                size_t T);

  /// Wait for any queued `warm_ahead_async` work to finish (primarily for deterministic testing).
  Result<void> wait_warm_ahead();

  /// Wait until the in-flight `prefetch_async` call has completed writing `dst_host_f32`.
  Result<void> wait_ready();

  /// Convenience synchronous gather (equivalent to `prefetch_async` + `wait_ready`).
  Result<void> gather_sync(const uint32_t* token_history,
                           size_t pos0,
                           size_t T,
                           float* dst_host_f32);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace arcjet::runtime
