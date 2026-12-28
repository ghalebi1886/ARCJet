#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "arcjet/types.h"
#include "../../vision/vision_cache_key.h"

namespace arcjet::runtime {

/// V08 (ADR-0010 section 4): one image (or video patch) inside a cached token range, as stored
/// in the container header and mixed into the entry ids.
using PrefixDiskSpan = arcjet::vision::KeySpan;

/// On-disk prefix-cache file format version. Any layout change MUST bump this; files carrying
/// another version are never restored (always a miss). They stay on disk as "foreign" entries
/// (counted against the cap, evicted first), so an upgrade discards old entries cleanly.
///   2 -> 3: block ids bind a CRC32C payload digest.
///   3 -> 4: a job may carry trailing sections of an auxiliary layer next to the main sections
///           (a caller's side layer whose rows are only useful together with the main ones). The
///           container layout is unchanged; the bump keeps entries written before that rule from
///           being read as if they followed it.
///   4 -> 5: Checkpoint snapshot blobs may be stored compressed with 4-way Byte-Plane Shuffle +
///           self-contained fast LZ (`kOffCodec = 96`, `kOffStoredBytes = 104` in fixed header;
///           CRC32C verified over stored payload before decompression).
inline constexpr uint32_t kPrefixDiskFormatVersion = 5u;

/// Payload checksum granularity: every 1 MiB payload block carries its own CRC32C so partial
/// (prefix) reads are still fully verified.
inline constexpr uint32_t kPrefixDiskBlockBytes = 1u << 20;

/// CRC32C (Castagnoli). Hardware SSE4.2 path on x86-64 when available, slicing-by-8 otherwise.
uint32_t crc32c(const void* data, size_t len, uint32_t seed = 0u) noexcept;

/// Order-independent content hash of every regular file in `dir` (names + bytes). Used as the
/// `numerics_rev` part of a model key so any shipped kernel-binary change invalidates old entries.
/// Returns 0 if the directory cannot be read.
uint64_t hash_directory_contents(const std::string& dir);

/// Content-based identity of a (multi-GB) model/engram file: size + first 4 MiB + last 1 MiB +
/// 16 evenly spaced 64 KiB samples. A same-name, same-size file with different header or
/// sampled content gets a different identity. Returns 0 if the file cannot be read.
uint64_t hash_file_identity(const std::string& path);

/// Ticket 31: the identity of a model/engram file as it goes into the SSD cache key, so entries
/// written by one model are never restored into another (the server can switch models at run time).
/// Readable, deterministic string. A `.arcjet` pack contributes its own declared content id (the
/// payload SHA-256 its writer computed, the source model's SHA-256 prefix, the directory CRC, the
/// size); an `.arcjet-engram` its data SHA-256; both also carry `hash_file_identity` (a content
/// sample) so a file whose header does not match its bytes still gets its own identity. Neither
/// path nor mtime is part of it: moving or copying a pack keeps its cache. A file without a usable
/// declared id (not a pack, header shorter than expected, all-zero hash) falls back to
/// `raw(size, mtime, sample)`. "none" for an empty path, "unreadable" when the file cannot be read.
std::string model_file_identity(const std::string& path);

/// Hash of the kernel binaries the module loader would load: for every file name, the first
/// occurrence across `dirs` in priority order (name + bytes). Missing dirs are skipped.
uint64_t hash_kernel_binaries(const std::vector<std::string>& dirs);

/// Pure storage-policy check (testable on macOS): refuses `/overlay` container
/// overlayfs paths and rotational HDD devices (`is_rotational == true`).
/// Empty `mount_point` means "unknown" and is not rejected.
Result<void> validate_kv_cache_dir_policy(const std::string& resolved_path,
                                          const std::string& mount_point,
                                          bool is_rotational);

struct PrefixDiskCacheConfig {
  std::string dir;
  /// Identity of the producer (model id + quant + engine KV format + geometry). Entries whose
  /// key differs are never restored.
  std::string model_key;
  uint64_t cap_bytes = 50ULL * 1000 * 1000 * 1000;
  uint64_t min_free_bytes = 25ULL * 1000 * 1000 * 1000;
  /// Tokens per content-addressed KV block (must be a multiple of every section's
  /// `tokens_per_row`). Full blocks are immutable and shared across turns/conversations.
  uint32_t block_tokens = 2048u;
  /// Run writes on a background thread (`submit`). When false, `submit` writes synchronously.
  bool async_writer = true;
  /// Apply Linux mount/rotational/root-fs checks in `open()` (tests on macOS disable it).
  bool enforce_mount_policy = true;
  /// V08: token ids that make an entry written WITHOUT span information untrusted from that
  /// position on (an entry whose tokens hold a media placeholder but no span describes an image
  /// the store cannot identify). Qwen4's image and video placeholder ids; empty disables the
  /// check. Text-only entries never contain these ids, so their ids and files are unchanged.
  std::vector<uint32_t> untrusted_token_ids = {248056u, 248057u};
  /// Use `O_DIRECT` for restores on Linux (true SSD bandwidth, no page-cache pollution).
  bool direct_io = true;
  /// Compress `kKindBlock` payloads with `kPrefixDiskCodecKvPlanarLz4` (also enabled automatically
  /// when any section sets `is_fp16_plane = true` or `ARCJET_KV_BLOCK_COMPRESS=1`).
  bool compress_kv_blocks = false;
  /// Free-space probe (bytes available to unprivileged writers). Defaults to `statvfs`.
  std::function<uint64_t(const std::string&)> free_bytes_fn;
  /// Optional staging-buffer registration hooks (e.g. Level Zero `zexDriverImportExternalPointer`
  /// / `zexDriverReleaseImportedPointer`) so restore buffers avoid transient GPU `userptr` stalls.
  std::function<bool(void*, size_t)> register_staging_fn;
  std::function<void(void*)> release_staging_fn;
};

/// Row-major opaque payload section (e.g. one layer's K cache rows). Row `r` covers tokens
/// `[r * tokens_per_row, (r + 1) * tokens_per_row)`; `rows == ceil(P / tokens_per_row)`.
struct PrefixDiskSection {
  uint64_t row_bytes = 0;
  uint64_t rows = 0;
  uint32_t tokens_per_row = 1;
  /// Hint for `kPrefixDiskCodecKvPlanarLz4`: true when this section stores FP16 values
  /// (e.g., KV scales/mins or FP16 indexer keys) to enable 2-byte FP16 shuffle + LZ4.
  bool is_fp16_plane = false;
};

/// Recurrent-state snapshot valid at token position `pos` (`pos <= tokens.size()`).
struct PrefixDiskSnapshot {
  uint32_t pos = 0;
  std::vector<uint32_t> meta;
  std::vector<uint8_t> blob;
};

struct PrefixDiskWriteJob {
  std::vector<uint32_t> tokens;              // key prefix `[0, P)`
  std::vector<PrefixDiskSection> sections;   // geometry of `section_data`
  std::vector<uint8_t> section_data;         // concatenated row-major section payloads
  std::vector<PrefixDiskSnapshot> snapshots; // ascending `pos`, unique, each `<= P`
  /// V08: the images inside `tokens` (ascending `tok_begin`, non-overlapping). Empty for every
  /// text-only job, which keeps its ids and files bit-identical to the pre-V08 format. A
  /// snapshot strictly inside a span is refused: nothing may be restored inside an image.
  std::vector<PrefixDiskSpan> spans;
};

struct PrefixDiskMatch {
  bool found = false;
  uint64_t entry_id = 0;
  uint32_t pos = 0;
  uint32_t snapshot_index = 0;
  /// Number of sections every block of the matched entry's chain stores (the geometry the entry
  /// was written with). A caller that writes jobs with optional trailing sections uses it to size
  /// the `rows_per_section` vector it passes to `restore()` (which requires exactly this many).
  uint32_t sections = 0;
};

struct PrefixDiskStats {
  bool enabled = false;
  std::string dir;
  uint64_t entries = 0;          // restorable recurrent checkpoints (matching model key)
  uint64_t blocks = 0;           // KV blocks on disk (matching model key)
  uint64_t foreign_entries = 0;  // same-version peer-model files (never restored; evicted on pressure)
  uint64_t obsolete_purged = 0;  // obsolete-version files unlinked immediately on open()
  uint64_t bytes = 0;            // allocated bytes of all indexed files
  uint64_t cap_bytes = 0;
  uint64_t lookups = 0;
  uint64_t hits = 0;
  uint64_t misses = 0;
  uint64_t writes = 0;
  uint64_t write_bytes = 0;
  uint64_t writes_refused_cap = 0;
  uint64_t writes_refused_free_space = 0;
  uint64_t writes_dropped = 0;
  uint64_t write_errors = 0;
  uint64_t evictions = 0;              // LRU/cap evictions and unrestorable-checkpoint removals
  uint64_t orphan_blocks_removed = 0;  // KV blocks no checkpoint references any more (clean-up)
  uint64_t blocks_written = 0;
  uint64_t blocks_deduped = 0;
  uint64_t checkpoints_written = 0;
  uint64_t checkpoints_deduped = 0;
  uint64_t corrupt_deleted = 0;
  uint64_t restored_bytes_total = 0;
  uint64_t last_restore_bytes = 0;
  double last_restore_ms = 0.0;
  double last_restore_read_ms = 0.0;  // pread + CRC share of the last restore
  double last_restore_sink_ms = 0.0;  // caller sink (e.g. host->device upload) share
  double last_write_ms = 0.0;
  uint64_t pending_writes = 0;
};

/// Ticket 32a streamed capture: fills `dst` with `rows` rows of `section` starting at row `row_start`
/// (the section's own row geometry). Called on the writer's calling thread, one block at a time.
using PrefixDiskFetch =
    std::function<Result<void>(uint32_t section, uint64_t row_start, uint64_t rows, uint8_t* dst)>;

/// Optional preemption predicate for `write_streamed`: checked between blocks (before fetching the
/// next block) and before checkpoint writes.
using PrefixDiskAbortFn = std::function<bool()>;

struct PrefixDiskStreamResult {
  std::vector<uint64_t> block_ids;  // committed block chain (prefix if `aborted == true`)
  uint64_t blocks_fetched = 0;      // blocks whose bytes were read through `fetch`
  uint64_t blocks_written = 0;
  uint64_t blocks_deduped = 0;
  uint64_t fetched_bytes = 0;
  uint64_t peak_staging_bytes = 0;  // largest host staging buffer used (one block)
  bool aborted = false;             // true when `should_abort()` preempted capture between blocks
};

/// Receives verified restored bytes: `len` bytes of `section` starting at `byte_offset`.
using PrefixDiskSink =
    std::function<Result<void>(uint32_t section, uint64_t byte_offset, const uint8_t* data,
                               size_t len)>;

/// One verified restored section slice passed to `PrefixDiskBatchSink`.
struct PrefixDiskCopySlice {
  uint32_t section = 0;
  uint64_t byte_offset = 0;
  const uint8_t* data = nullptr;
  size_t len = 0;
};

/// Batched restore sink: receives all verified sections of one KV block in a single callback so
/// GPU callers can submit ONE batched copy command list per block instead of N serial copies.
using PrefixDiskBatchSink =
    std::function<Result<void>(const PrefixDiskCopySlice* slices, size_t count)>;

/// Persistent, checksummed, capped LRU cold tier for prefix KV + recurrent snapshots.
/// Model-agnostic: callers describe their state as opaque row-major sections + snapshots.
class PrefixDiskCache {
 public:
  PrefixDiskCache();
  ~PrefixDiskCache();

  PrefixDiskCache(const PrefixDiskCache&) = delete;
  PrefixDiskCache& operator=(const PrefixDiskCache&) = delete;

  /// Validate the directory, delete stale temp/corrupt files, and rebuild the index by scanning.
  Result<void> open(PrefixDiskCacheConfig cfg);
  /// Drain pending writes and stop the writer thread.
  void close();
  bool is_open() const noexcept;

  /// Longest restorable snapshot: highest snapshot `pos <= max_pos` (multiple of `align_mod`
  /// and of `chunk_mod`) whose entry tokens `[0,pos)` equal `tokens[0,pos)`.
  /// `chunk_mod` is an optional filter that limits restores to positions that are multiples of it
  /// (a caller's prefill chunk starts). The engine does NOT use it: `Qwen4Runner` passes only
  /// `align_mod` = 64, because Phase N of `arcjet-run --verify-ssd-cache` measured restores at
  /// 64-aligned non-chunk-start positions as bit-exact (ticket 16, run 7). It stays available
  /// for a caller that must refuse such positions, e.g. after a driver or kernel change that
  /// invalidates that measurement.
  PrefixDiskMatch find_best(const std::vector<uint32_t>& tokens, uint32_t max_pos,
                            uint32_t align_mod = 1u, uint32_t chunk_mod = 1u,
                            const std::vector<PrefixDiskSpan>& spans = {});

  /// True when an existing restorable entry already holds `tokens` with every snapshot position
  /// in `snapshot_positions` (lets callers skip redundant writes).
  bool covers(const std::vector<uint32_t>& tokens,
              const std::vector<uint32_t>& snapshot_positions,
              const std::vector<PrefixDiskSpan>& spans = {}) const;

  /// Stream the first `rows_per_section[s]` rows of every section to `sink` (every byte CRC
  /// verified before delivery) and return the matched snapshot. A checksum/format failure deletes
  /// the file and returns an error (the caller must treat it as a miss).
  Result<void> restore(const PrefixDiskMatch& match,
                       const std::vector<uint64_t>& rows_per_section,
                       const PrefixDiskSink& sink,
                       PrefixDiskSnapshot& snapshot_out);

  /// Batched variant of `restore()`: delivers all verified sections of each KV block in ONE
  /// `batch_sink` call per block so GPU callers can copy an entire 2,048-token block in one submit.
  Result<void> restore_batched(const PrefixDiskMatch& match,
                               const std::vector<uint64_t>& rows_per_section,
                               const PrefixDiskBatchSink& batch_sink,
                               PrefixDiskSnapshot& snapshot_out);

  /// Synchronous write (enforces cap + free-space guard, atomic rename, supersede).
  Result<void> write(PrefixDiskWriteJob job);
  /// Ticket 32a: synchronous write whose KV bytes are pulled block by block through `fetch` instead
  /// of `job.section_data` (which must be empty): the caller never holds the whole KV on the host.
  /// Same files, same block ids as `write` for the same bytes. `known_block_ids[k]` (optional) is the id
  /// of full block `k` that the caller knows is unchanged since it was written or restored; such
  /// blocks are not read again (if one is no longer on disk, the job is re-planned from the bytes).
  Result<void> write_streamed(PrefixDiskWriteJob job, const PrefixDiskFetch& fetch,
                              const std::vector<uint64_t>& known_block_ids,
                              PrefixDiskStreamResult* result);
  /// Ticket 37: Preemptible single-pass streamed capture. Checks `should_abort()` between blocks
  /// (before fetching the next block) and before checkpoint writes. When aborted, already-written
  /// `.ajkv` blocks stay valid and protected on disk (`result->block_ids` holds the committed
  /// prefix, `result->aborted == true`, `write_errors` unchanged), returning `ErrorCode::UNAVAILABLE`.
  Result<void> write_streamed(PrefixDiskWriteJob job, const PrefixDiskFetch& fetch,
                              const std::vector<uint64_t>& known_block_ids,
                              PrefixDiskStreamResult* result,
                              const PrefixDiskAbortFn& should_abort);
  /// Block chain (ids) of the checkpoint a match refers to; empty when unknown.
  std::vector<uint64_t> chain_of(const PrefixDiskMatch& match) const;
  /// Asynchronous write; returns false if the cache is closed. A newer job replaces an older
  /// job that has not started yet (counted in `writes_dropped`).
  bool submit(PrefixDiskWriteJob job);
  /// Block until the writer is idle and no job is pending.
  void flush();

  PrefixDiskStats stats() const;
  const PrefixDiskCacheConfig& config() const noexcept { return cfg_; }

  /// On-disk bytes of all files `job` would create on an empty cache (4 KiB padded).
  static uint64_t file_bytes_for(const PrefixDiskWriteJob& job, size_t model_key_len,
                                 uint32_t block_tokens);

 private:
  struct SectionRef {
    uint64_t row_bytes = 0;
    uint64_t tokens_per_row = 1;
    uint64_t row_start = 0;
    uint64_t rows = 0;
    uint64_t offset = 0;  // in payload
  };
  struct FileInfo {
    std::string path;
    uint64_t alloc_bytes = 0;
    int64_t last_used_ns = 0;
    int64_t last_disk_touch_ns = 0;
    uint64_t payload_offset = 0;
    uint64_t payload_bytes = 0;
    std::vector<uint32_t> crcs;
  };
  struct Block {
    uint64_t id = 0;
    uint64_t parent = 0;
    uint32_t token_start = 0;
    std::vector<uint32_t> tokens;
    std::vector<SectionRef> sections;
    /// V08: the spans intersecting this block (absolute positions) and the first placeholder in
    /// it that no span covers.
    arcjet::vision::SpanQuery vision{};
    uint32_t codec = 0;
    uint64_t stored_bytes = 0;
    uint64_t raw_payload_bytes = 0;
    FileInfo f;
  };
  struct Checkpoint {
    uint64_t id = 0;
    uint32_t pos = 0;
    std::vector<uint32_t> tokens;  // [0, pos)
    /// V08: the spans starting before `pos` and the first placeholder in `tokens` that no span
    /// covers (`kNoSpanLimit` for a text-only entry).
    arcjet::vision::SpanQuery vision{};
    std::vector<uint64_t> refs;    // block chain covering [0, pos)
    std::vector<uint32_t> meta;
    uint64_t blob_bytes = 0;       // exact uncompressed blob size
    uint64_t stored_bytes = 0;     // exact stored (raw or compressed) payload bytes before 4K pad
    uint32_t codec = 0;            // 0 = raw, 1 = ByteShuffle + LZ
    FileInfo f;                    // payload = stored recurrent blob (4 KiB padded)
  };
  struct Foreign {
    FileInfo f;
  };

  Result<void> write_locked_io(PrefixDiskWriteJob& job);
  Result<void> write_locked_io_from(PrefixDiskWriteJob& job, const void* reader,
                                    PrefixDiskStreamResult* res);
  void writer_loop();
  void ensure_restore_pool();
  void stop_restore_pool();
  void enqueue_restore_task(std::function<void()> fn);
  void scan_dir_locked();
  bool refs_present_locked(const Checkpoint& c) const;
  void evict_block_locked(uint64_t id);
  void evict_checkpoint_locked(uint64_t id);
  bool evict_one_locked(const std::vector<uint64_t>& protect_blocks,
                        const std::vector<uint64_t>& protect_ckpts,
                        uint64_t* reclaimed_bytes_out = nullptr);
  void gc_orphan_blocks_locked(const std::vector<uint64_t>& protect);
  uint64_t total_bytes_locked() const;
  uint64_t free_bytes() const;
  std::string path_for(char kind, uint64_t id) const;
  void delete_corrupt_locked(const std::string& path);

  PrefixDiskCacheConfig cfg_{};
  uint64_t model_key_hash_ = 0;
  bool open_ = false;

  mutable std::mutex mu_;
  std::condition_variable restore_cv_;
  std::vector<Block> blocks_;
  std::vector<Checkpoint> ckpts_;
  std::vector<Foreign> foreign_;
  std::unordered_set<uint64_t> preempted_block_ids_;
  PrefixDiskStats stats_{};

  std::mutex write_mu_;  // serializes file writes (writer thread vs synchronous `write`)
  mutable std::mutex qmu_;  // guards pending_/writer_busy_/stop_
  std::condition_variable cv_;
  std::condition_variable idle_cv_;
  std::optional<PrefixDiskWriteJob> pending_;
  bool writer_busy_ = false;
  /// Restores in flight: the background writer pauses between chunks so SSD reads on the TTFT
  /// path never queue behind write-back of an earlier request.
  std::atomic<int> restores_active_{0};
  bool stop_ = false;
  std::thread writer_;

  std::mutex rpool_mu_;
  std::condition_variable rpool_cv_;
  std::deque<std::function<void()>> rpool_tasks_;
  std::vector<std::thread> rpool_threads_;
  bool rpool_stop_ = false;

  struct RestoreStagingRing;
  std::mutex restore_ring_mu_;
  std::unique_ptr<RestoreStagingRing> restore_ring_;
};

}  // namespace arcjet::runtime
