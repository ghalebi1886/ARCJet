#include "prefix_disk_cache.h"

#include "arcjet/format.h"
#include "io_uring_reader.h"
#include "kv_codec.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <type_traits>

#if defined(__linux__)
#include <sys/sysmacros.h>
#endif

namespace arcjet::runtime {

namespace fs = std::filesystem;

namespace {

// ---------------------------------------------------------------------------------------------
// CRC32C (Castagnoli, reflected polynomial 0x82F63B78)
// ---------------------------------------------------------------------------------------------

struct Crc32cTables {
  std::array<std::array<uint32_t, 256>, 8> t{};
  Crc32cTables() noexcept {
    for (uint32_t i = 0; i < 256u; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) c = (c & 1u) ? ((c >> 1) ^ 0x82F63B78u) : (c >> 1);
      t[0][i] = c;
    }
    for (uint32_t i = 0; i < 256u; ++i) {
      for (size_t s = 1; s < 8; ++s) t[s][i] = (t[s - 1][i] >> 8) ^ t[0][t[s - 1][i] & 0xFFu];
    }
  }
};

const Crc32cTables& crc_tables() noexcept {
  static const Crc32cTables tables;
  return tables;
}

uint32_t crc32c_sw(uint32_t crc, const uint8_t* p, size_t n) noexcept {
  const auto& t = crc_tables().t;
  while (n >= 8u) {
    uint64_t w = 0;
    std::memcpy(&w, p, 8);
    w ^= crc;  // little-endian host (x86-64 / arm64)
    crc = t[7][w & 0xFFu] ^ t[6][(w >> 8) & 0xFFu] ^ t[5][(w >> 16) & 0xFFu] ^
          t[4][(w >> 24) & 0xFFu] ^ t[3][(w >> 32) & 0xFFu] ^ t[2][(w >> 40) & 0xFFu] ^
          t[1][(w >> 48) & 0xFFu] ^ t[0][(w >> 56) & 0xFFu];
    p += 8;
    n -= 8;
  }
  while (n-- > 0u) crc = (crc >> 8) ^ t[0][(crc ^ *p++) & 0xFFu];
  return crc;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("sse4.2"))) uint32_t crc32c_hw(uint32_t crc, const uint8_t* p,
                                                     size_t n) noexcept {
  uint64_t c = crc;
  while (n >= 8u) {
    uint64_t w = 0;
    std::memcpy(&w, p, 8);
    c = __builtin_ia32_crc32di(c, w);
    p += 8;
    n -= 8;
  }
  uint32_t c32 = static_cast<uint32_t>(c);
  while (n-- > 0u) c32 = __builtin_ia32_crc32qi(c32, *p++);
  return c32;
}

bool have_hw_crc() noexcept {
  static const bool v = __builtin_cpu_supports("sse4.2");
  return v;
}
#endif

// ---------------------------------------------------------------------------------------------
// File layout helpers
// ---------------------------------------------------------------------------------------------

constexpr char kMagic[8] = {'A', 'J', 'K', 'V', '2', '\0', '\0', '\0'};
constexpr uint64_t kAlign = 4096u;
constexpr size_t kFixedHeader = 128u;
constexpr uint32_t kMaxTokens = 16u * 1024u * 1024u;
constexpr uint32_t kMaxSections = 4096u;
constexpr uint32_t kMaxSnapshots = 64u;
constexpr uint32_t kKindBlock = 1u;
constexpr uint32_t kKindCheckpoint = 2u;
constexpr uint32_t kMaxMetaPerSnapshot = 65536u;
constexpr size_t kIoChunk = 8u * kPrefixDiskBlockBytes;
const char* const kExt = ".ajkv";

inline uint64_t align_up(uint64_t v, uint64_t a) noexcept { return (v + a - 1u) / a * a; }

bool mul_ok(uint64_t a, uint64_t b, uint64_t* out) noexcept {
  if (a != 0u && b > std::numeric_limits<uint64_t>::max() / a) return false;
  *out = a * b;
  return true;
}

bool add_ok(uint64_t a, uint64_t b, uint64_t* out) noexcept {
  if (b > std::numeric_limits<uint64_t>::max() - a) return false;
  *out = a + b;
  return true;
}

uint64_t fnv1a64(const void* data, size_t len, uint64_t h = 1469598103934665603ULL) noexcept {
  const auto* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < len; ++i) {
    h ^= p[i];
    h *= 1099511628211ULL;
  }
  return h;
}

template <typename T>
void put(std::vector<uint8_t>& buf, size_t off, T v) {
  std::memcpy(buf.data() + off, &v, sizeof(T));
}

template <typename T>
T get(const uint8_t* buf, size_t off) {
  T v{};
  std::memcpy(&v, buf + off, sizeof(T));
  return v;
}

int64_t file_time_ns(const fs::path& p) {
  std::error_code ec;
  const auto t = fs::last_write_time(p, ec);
  if (ec) return 0;
  return std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count();
}

void touch_file(const fs::path& p) {
  std::error_code ec;
  fs::last_write_time(p, fs::file_time_type::clock::now(), ec);
}

constexpr int64_t kTouchThrottleNs = 60LL * 1000LL * 1000LL * 1000LL;  // 60 s

void touch_file_throttled(const fs::path& p, int64_t* last_disk_touch_ns, int64_t now_ns) {
  if (last_disk_touch_ns != nullptr && *last_disk_touch_ns > 0 && now_ns >= *last_disk_touch_ns &&
      (now_ns - *last_disk_touch_ns) < kTouchThrottleNs) {
    return;
  }
  touch_file(p);
  if (last_disk_touch_ns != nullptr) *last_disk_touch_ns = now_ns;
}

int64_t now_file_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             fs::file_time_type::clock::now().time_since_epoch())
      .count();
}

bool has_prefix_dir(const std::string& p, const std::string& root) {
  return p == root || p.rfind(root + "/", 0) == 0;
}

bool pread_full(int fd, uint8_t* dst, size_t len, uint64_t off) {
  size_t done = 0;
  while (done < len) {
    const ssize_t n = ::pread(fd, dst + done, len - done, static_cast<off_t>(off + done));
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (n == 0) return false;
    done += static_cast<size_t>(n);
  }
  return true;
}

bool pwrite_full(int fd, const uint8_t* src, size_t len, uint64_t off) {
  size_t done = 0;
  while (done < len) {
    const ssize_t n = ::pwrite(fd, src + done, len - done, static_cast<off_t>(off + done));
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    done += static_cast<size_t>(n);
  }
  return true;
}

struct AlignedBuf {
  uint8_t* p = nullptr;
  size_t n = 0;
  AlignedBuf() = default;
  explicit AlignedBuf(size_t bytes) : n(bytes) {
    if (bytes > 0u) {
      void* raw = nullptr;
      if (posix_memalign(&raw, kAlign, align_up(bytes, kAlign)) == 0) p = static_cast<uint8_t*>(raw);
    }
  }
  ~AlignedBuf() { std::free(p); }
  AlignedBuf(const AlignedBuf&) = delete;
  AlignedBuf& operator=(const AlignedBuf&) = delete;
  AlignedBuf(AlignedBuf&& o) noexcept : p(o.p), n(o.n) {
    o.p = nullptr;
    o.n = 0;
  }
  AlignedBuf& operator=(AlignedBuf&& o) noexcept {
    if (this != &o) {
      std::free(p);
      p = o.p;
      n = o.n;
      o.p = nullptr;
      o.n = 0;
    }
    return *this;
  }
};

struct OpenFd {
  int fd = -1;
  bool is_direct = false;
  bool want_dontneed = false;
};

// Contiguous pread for 4096-aligned (dst, len, off) with automatic O_DIRECT -> buffered +
// POSIX_FADV_DONTNEED fallback on EINVAL (e.g. tmpfs or filesystems rejecting O_DIRECT).
bool pread_aligned_direct_or_fallback(OpenFd& ofd, uint8_t* dst, size_t len, uint64_t off) {
  size_t done = 0;
  bool direct = ofd.is_direct;
  (void)direct;
  while (done < len) {
    const ssize_t n = ::pread(ofd.fd, dst + done, len - done, static_cast<off_t>(off + done));
    if (n < 0) {
      if (errno == EINTR) continue;
#if defined(__linux__) && defined(O_DIRECT)
      if ((errno == EINVAL || errno == EOPNOTSUPP) && direct && done == 0u) {
        const int fl = ::fcntl(ofd.fd, F_GETFL);
        if (fl >= 0 && ::fcntl(ofd.fd, F_SETFL, fl & ~O_DIRECT) == 0) {
          direct = false;
          ofd.is_direct = false;
          continue;
        }
      }
#endif
      return false;
    }
    if (n == 0) return false;
    done += static_cast<size_t>(n);
  }
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
  if (!direct && ofd.want_dontneed && len > 0u) {
    (void)::posix_fadvise(ofd.fd, static_cast<off_t>(off), static_cast<off_t>(len),
                          POSIX_FADV_DONTNEED);
  }
#endif
  return true;
}

#if defined(__linux__)
std::string find_mount_point_linux(const std::string& resolved) {
  std::ifstream mounts("/proc/self/mounts");
  std::string line;
  std::string best;
  while (std::getline(mounts, line)) {
    std::istringstream iss(line);
    std::string src, mnt;
    if (!(iss >> src >> mnt)) continue;
    if (has_prefix_dir(resolved, mnt) || mnt == "/") {
      if (mnt.size() > best.size()) best = mnt;
    }
  }
  return best;
}

bool read_flag(const fs::path& p) {
  std::ifstream f(p);
  int v = 0;
  return (f >> v) && v == 1;
}

bool is_rotational_linux(const std::string& resolved) {
  struct stat st {};
  if (::stat(resolved.c_str(), &st) != 0) return false;
  const fs::path dev = fs::path("/sys/dev/block") /
                       (std::to_string(major(st.st_dev)) + ":" + std::to_string(minor(st.st_dev)));
  return read_flag(dev / "queue/rotational") || read_flag(dev / "../queue/rotational");
}
#endif

}  // namespace

uint32_t crc32c(const void* data, size_t len, uint32_t seed) noexcept {
  const auto* p = static_cast<const uint8_t*>(data);
  uint32_t crc = ~seed;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  if (have_hw_crc()) return ~crc32c_hw(crc, p, len);
#endif
  return ~crc32c_sw(crc, p, len);
}

Result<void> validate_kv_cache_dir_policy(const std::string& resolved_path,
                                          const std::string& mount_point,
                                          bool is_rotational) {
  if (has_prefix_dir(resolved_path, "/overlay") || has_prefix_dir(mount_point, "/overlay")) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "Refusing SSD prefix cache on /overlay filesystem (" +
                                 resolved_path + "); mount a dedicated NVMe SSD directory");
  }
  if (is_rotational) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "Refusing SSD prefix cache on a rotational (HDD) device at " +
                                 resolved_path + "; use an NVMe/SSD volume");
  }
  return Result<void>::Ok();
}


namespace {

// Fixed header field offsets (all files share one container layout).
constexpr size_t kOffVersion = 8, kOffHdrCrc = 12, kOffHdrBytes = 16, kOffPayBytes = 24,
                 kOffKeyHash = 32, kOffKind = 40, kOffKeyLen = 44, kOffId = 48, kOffParent = 56,
                 kOffTokStart = 64, kOffNTok = 68, kOffNItems = 72, kOffNMeta = 76,
                 kOffBlockBytes = 80, kOffNCrc = 84, kOffCreated = 88, kOffCodec = 96,
                 kOffStoredBytes = 104, kOffRawBytes = 112,
                 kOffNSpans = 120;  // V08: 0 for every text-only file (pre-V08 header bytes)
constexpr uint64_t kMaxCheckpointBlobBytes = 1ULL << 30;
constexpr size_t kSectionRecBytes = 40;  // 5 x u64
// V08: one span record in the variable header. This struct is the format: `append_spans` and
// `read_span` copy it whole and every size comes from `kSpanRecBytes`, so they cannot disagree.
// The digest halves are u32 pairs because a u64 would not be 8-aligned at this offset.
struct SpanRecord {
  uint32_t tok_begin, tok_len, grid_t, grid_h, grid_w;
  uint32_t digest[4];  // lo, hi
  uint32_t reserved;   // 0
};
constexpr size_t kSpanRecBytes = sizeof(SpanRecord);
static_assert(kSpanRecBytes == 40u && std::is_trivially_copyable_v<SpanRecord> &&
                  std::has_unique_object_representations_v<SpanRecord>,
              "SpanRecord is an on-disk format: 40 bytes, no padding");
constexpr uint32_t kMaxSpansPerFile = 4096u;

struct Piece {
  uint64_t off;  // payload offset
  const uint8_t* ptr;
  uint64_t len;
};

uint64_t crc_blocks_for(uint64_t payload_bytes) {
  return (payload_bytes + kPrefixDiskBlockBytes - 1u) / kPrefixDiskBlockBytes;
}

// Header size for a variable part of `var_bytes` (key + tokens + items + meta) and payload size.
uint64_t header_bytes_for(uint64_t var_bytes, uint64_t payload_bytes) {
  return align_up(kFixedHeader + var_bytes + crc_blocks_for(payload_bytes) * 4u, kAlign);
}

uint64_t var_bytes_for(size_t key_len, uint64_t n_tokens, uint64_t items_bytes, uint64_t n_meta,
                         uint64_t span_bytes = 0u) {
  return (align_up(kFixedHeader + key_len, 8u) - kFixedHeader) + n_tokens * 4u + items_bytes +
         n_meta * 4u + span_bytes;
}

// V08: spans intersecting [begin, begin + n), absolute positions, ascending.
std::vector<vision::KeySpan> spans_touching(const std::vector<vision::KeySpan>& spans,
                                            uint32_t begin, uint32_t n) {
  std::vector<vision::KeySpan> out;
  const uint64_t end = static_cast<uint64_t>(begin) + n;
  for (const auto& s : spans) {
    const uint64_t sb = s.tok_begin;
    const uint64_t se = sb + s.tok_len;
    if (se <= begin) continue;
    if (sb >= end) break;
    out.push_back(s);
  }
  return out;
}

// V08: spans starting before `pos`.
std::vector<vision::KeySpan> spans_before(const std::vector<vision::KeySpan>& spans, uint32_t pos) {
  std::vector<vision::KeySpan> out;
  for (const auto& s : spans) {
    if (s.tok_begin >= pos) break;
    out.push_back(s);
  }
  return out;
}

bool spans_well_formed(const std::vector<vision::KeySpan>& spans) {
  for (size_t i = 0; i < spans.size(); ++i) {
    if (spans[i].tok_len == 0u) return false;
    if (i > 0 && static_cast<uint64_t>(spans[i - 1].tok_begin) + spans[i - 1].tok_len >
                      spans[i].tok_begin) {
      return false;
    }
  }
  return true;
}

// True when `pos` falls strictly inside a span: nothing may be stored or restored there.
bool pos_inside_span(const std::vector<vision::KeySpan>& spans, uint32_t pos) {
  for (const auto& s : spans) {
    if (s.tok_begin >= pos) break;
    if (static_cast<uint64_t>(s.tok_begin) + s.tok_len > pos) return true;
  }
  return false;
}

void append_spans(std::vector<uint8_t>& var, const std::vector<vision::KeySpan>& spans) {
  for (const auto& s : spans) {
    SpanRecord rec{s.tok_begin, s.tok_len, s.grid_t, s.grid_h, s.grid_w, {}, 0u};
    const uint64_t digest[2] = {s.digest.lo, s.digest.hi};
    static_assert(sizeof(digest) == sizeof(rec.digest));
    std::memcpy(rec.digest, digest, sizeof(digest));
    const auto* b = reinterpret_cast<const uint8_t*>(&rec);
    var.insert(var.end(), b, b + sizeof(rec));
  }
}

vision::KeySpan read_span(const uint8_t* p) {
  SpanRecord rec{};
  std::memcpy(&rec, p, sizeof(rec));
  uint64_t digest[2] = {};
  std::memcpy(digest, rec.digest, sizeof(digest));
  return vision::KeySpan{rec.tok_begin, rec.tok_len, rec.grid_t,
                         rec.grid_h,    rec.grid_w,  vision::Digest128{digest[0], digest[1]}};
}

struct BlockPlan {
  uint64_t id = 0;
  uint64_t parent = 0;
  uint32_t start = 0;
  uint32_t n = 0;
  std::vector<uint64_t> row_start, rows, data_off;  // per section (data_off into section_data)
  uint64_t payload_bytes = 0;
  std::vector<uint64_t> pay_off;  // per section payload offset
  uint64_t file_bytes = 0;
  uint64_t payload_digest = 0;  // binds the block id to the payload bytes
};

// The id binds the payload bytes as well as the tokens: a block recomputed under different
// prefill chunk boundaries may differ from its stored twin by one bit, and deduplicating it away
// would pair the old KV rows with the new lineage's recurrent checkpoint.
uint64_t block_id_for(uint64_t parent, const uint32_t* toks, uint32_t n, uint64_t key_hash,
                      uint64_t payload_digest, const vision::KeySpan* spans = nullptr,
                      size_t n_spans = 0u) {
  uint64_t h = fnv1a64(&parent, sizeof(parent));
  h = fnv1a64(&key_hash, sizeof(key_hash), h);
  h = fnv1a64(&n, sizeof(n), h);
  h = fnv1a64(&payload_digest, sizeof(payload_digest), h);
  h = fnv1a64(toks, static_cast<size_t>(n) * 4u, h);
  // V08: a range that touches an image is a different key even with identical tokens. A
  // text-only range never reaches this, so its id is the pre-V08 value bit for bit.
  if (n_spans > 0u) {
    h = vision::mix_vision_tag(h);
    for (size_t i = 0; i < n_spans; ++i) h = vision::mix_span(h, spans[i]);
  }
  return h | 1u;  // never 0 (0 = no parent)
}

uint64_t ckpt_id_for(const uint32_t* toks, uint32_t n, uint64_t key_hash,
                     const vision::KeySpan* spans = nullptr, size_t n_spans = 0u) {
  uint64_t h = fnv1a64(&key_hash, sizeof(key_hash), 0xC0FFEEULL);
  h = fnv1a64(&n, sizeof(n), h);
  h = fnv1a64(toks, static_cast<size_t>(n) * 4u, h);
  if (n_spans > 0u) {
    h = vision::mix_vision_tag(h);
    for (size_t i = 0; i < n_spans; ++i) h = vision::mix_span(h, spans[i]);
  }
  return h | 1u;
}

constexpr const char* kVouchedBlockMissing = "SSD prefix cache: vouched block missing";

// Ticket 32a: where a block's section bytes come from. In-memory jobs point into `section_data`;
// streamed jobs fetch one block at a time into a small staging buffer. `bytes(k, s)` returns block
// `k`'s rows of section `s` (valid until the next call for another block); nullptr = fetch failed.
// `known(k)` (optional) returns a block id the caller vouches for without reading the bytes (0 = none).
struct BlockReader {
  std::function<const uint8_t*(size_t block, size_t section, uint64_t data_off, uint64_t len)> bytes;
  std::function<uint64_t(size_t block)> known;
};

// Plan the block chain for a job (no I/O). Returns false on invalid geometry.
bool plan_blocks(const PrefixDiskWriteJob& job, uint32_t block_tokens, uint64_t key_hash,
                 size_t key_len, std::vector<BlockPlan>* out, const BlockReader* reader = nullptr,
                 size_t max_blocks = static_cast<size_t>(-1)) {
  out->clear();
  const uint64_t P = job.tokens.size();
  std::vector<uint64_t> sec_base(job.sections.size(), 0);
  uint64_t base = 0;
  for (size_t s = 0; s < job.sections.size(); ++s) {
    const auto& sec = job.sections[s];
    if (sec.tokens_per_row == 0u || block_tokens % sec.tokens_per_row != 0u) return false;
    if (sec.rows != (P + sec.tokens_per_row - 1u) / sec.tokens_per_row) return false;
    sec_base[s] = base;
    uint64_t n = 0;
    if (!mul_ok(sec.row_bytes, sec.rows, &n) || !add_ok(base, n, &base)) return false;
  }
  uint64_t parent = 0;
  for (uint64_t a = 0; a < P; a += block_tokens) {
    BlockPlan bp{};
    bp.start = static_cast<uint32_t>(a);
    bp.n = static_cast<uint32_t>(std::min<uint64_t>(block_tokens, P - a));
    bp.parent = parent;
    const uint64_t b = a + bp.n;
    uint64_t pay = 0;
    for (size_t s = 0; s < job.sections.size(); ++s) {
      const auto& sec = job.sections[s];
      const uint64_t r0 = a / sec.tokens_per_row;
      const uint64_t r1 = std::min<uint64_t>((b + sec.tokens_per_row - 1u) / sec.tokens_per_row, sec.rows);
      bp.row_start.push_back(r0);
      bp.rows.push_back(r1 - r0);
      bp.data_off.push_back(sec_base[s] + r0 * sec.row_bytes);
      pay = align_up(pay, kAlign);
      bp.pay_off.push_back(pay);
      pay += (r1 - r0) * sec.row_bytes;
    }
    bp.payload_bytes = align_up(std::max<uint64_t>(pay, 1u), kAlign);
    const size_t k = out->size();
    const uint64_t known_id = (reader != nullptr && reader->known) ? reader->known(k) : 0u;
    if (k >= max_blocks) {
      // Not needed by any snapshot: geometry only (the caller drops it).
    } else if (known_id != 0u) {
      bp.id = known_id;  // caller-vouched: rows unchanged since this exact block was written/restored
    } else {
      uint64_t digest = 0x9E3779B97F4A7C15ULL;
      for (size_t s = 0; s < job.sections.size(); ++s) {
        const uint64_t len = bp.rows[s] * job.sections[s].row_bytes;
        const uint8_t* src = nullptr;
        if (reader != nullptr) {
          src = len ? reader->bytes(k, s, bp.data_off[s], len) : nullptr;
          if (len && src == nullptr) return false;
        } else {
          if (bp.data_off[s] + len > job.section_data.size()) return false;
          src = job.section_data.data() + bp.data_off[s];
        }
        const uint32_t crc = len ? crc32c(src, static_cast<size_t>(len)) : 0u;
        digest = fnv1a64(&crc, sizeof(crc), digest);
        digest = fnv1a64(&bp.row_start[s], sizeof(uint64_t), digest);
        digest = fnv1a64(&bp.rows[s], sizeof(uint64_t), digest);
      }
      bp.payload_digest = digest;
      const std::vector<vision::KeySpan> bspans = spans_touching(job.spans, bp.start, bp.n);
      bp.id = block_id_for(parent, job.tokens.data() + a, bp.n, key_hash, digest, bspans.data(),
                           bspans.size());
    }
    const std::vector<vision::KeySpan> bspans = spans_touching(job.spans, bp.start, bp.n);
    const uint64_t var = var_bytes_for(key_len, bp.n, 8u + job.sections.size() * kSectionRecBytes,
                                       0, bspans.size() * kSpanRecBytes);
    bp.file_bytes = header_bytes_for(var, bp.payload_bytes) + bp.payload_bytes;
    out->push_back(std::move(bp));
    parent = out->back().id;
  }
  return true;
}

uint64_t ckpt_file_bytes(size_t key_len, uint32_t pos, size_t n_refs, size_t n_meta,
                         size_t blob_bytes, size_t span_bytes = 0u) {
  const uint64_t pay = align_up(std::max<uint64_t>(blob_bytes, 1u), kAlign);
  const uint64_t var = var_bytes_for(key_len, pos, n_refs * 8u, n_meta, span_bytes);
  return header_bytes_for(var, pay) + pay;
}

uint64_t alloc_bytes_of(const fs::path& p, uint64_t fallback) {
  struct stat st {};
  if (::stat(p.c_str(), &st) != 0) return fallback;
  return std::max<uint64_t>(static_cast<uint64_t>(st.st_blocks) * 512u,
                            static_cast<uint64_t>(st.st_size));
}

bool fsync_dir(const std::string& dir) {
  const int dfd = ::open(dir.c_str(), O_RDONLY | O_CLOEXEC);
  if (dfd < 0) return false;
  const bool ok = ::fsync(dfd) == 0;
  ::close(dfd);
  return ok;
}

// Atomically write one container file: `var` is the variable header part (without CRC table).
// Returns empty string on success, else an error description.
std::string write_container(const std::string& dir, const std::string& final_path,
                            std::vector<uint8_t> fixed, const std::vector<uint8_t>& var,
                            const std::vector<Piece>& pieces, uint64_t payload_bytes,
                            std::vector<uint32_t>* crcs_out, const std::function<void()>& yield,
                            bool* dir_sync_failed) {
  static std::atomic<uint64_t> counter{0};
  const uint64_t n_crc = crc_blocks_for(payload_bytes);
  const uint64_t hdr_bytes = header_bytes_for(var.size(), payload_bytes);
  char tmp_name[160];
  std::snprintf(tmp_name, sizeof(tmp_name), ".%s.tmp.%ld.%llu",
                fs::path(final_path).filename().c_str(), static_cast<long>(::getpid()),
                static_cast<unsigned long long>(counter.fetch_add(1)));
  const std::string tmp = (fs::path(dir) / tmp_name).string();
  const int fd = ::open(tmp.c_str(), O_CREAT | O_WRONLY | O_TRUNC | O_CLOEXEC, 0644);
  auto fail = [&](const char* what) {
    const std::string msg = std::string(what) + ": " + std::strerror(errno);
    if (fd >= 0) ::close(fd);
    std::error_code ec;
    fs::remove(tmp, ec);
    return msg;
  };
  if (fd < 0) return fail("open");
  std::vector<uint32_t> crcs(static_cast<size_t>(n_crc), 0u);
  {
    std::vector<uint8_t> stage(std::min<uint64_t>(kIoChunk, payload_bytes));
    size_t pi = 0;
    for (uint64_t base = 0; base < payload_bytes; base += kIoChunk) {
      const uint64_t len = std::min<uint64_t>(kIoChunk, payload_bytes - base);
      std::memset(stage.data(), 0, static_cast<size_t>(len));
      while (pi < pieces.size() && pieces[pi].off + pieces[pi].len <= base) ++pi;
      for (size_t k = pi; k < pieces.size() && pieces[k].off < base + len; ++k) {
        const uint64_t lo = std::max(base, pieces[k].off);
        const uint64_t hi = std::min(base + len, pieces[k].off + pieces[k].len);
        if (hi > lo) {
          std::memcpy(stage.data() + (lo - base), pieces[k].ptr + (lo - pieces[k].off),
                      static_cast<size_t>(hi - lo));
        }
      }
      for (uint64_t b = 0; b < len; b += kPrefixDiskBlockBytes) {
        const uint64_t blen = std::min<uint64_t>(kPrefixDiskBlockBytes, len - b);
        crcs[static_cast<size_t>((base + b) / kPrefixDiskBlockBytes)] =
            crc32c(stage.data() + b, static_cast<size_t>(blen));
      }
      yield();
      if (!pwrite_full(fd, stage.data(), static_cast<size_t>(len), hdr_bytes + base)) {
        return fail("payload write");
      }
      // Flush in 64 MiB steps so write-back is steady and pausable (no giant fsync burst).
      if (((base + len) % (64ULL << 20)) == 0u && ::fsync(fd) != 0) return fail("fsync");
    }
  }
  std::vector<uint8_t> hdr(static_cast<size_t>(hdr_bytes), 0u);
  std::memcpy(hdr.data(), fixed.data(), kFixedHeader);
  std::memcpy(hdr.data() + kFixedHeader, var.data(), var.size());
  std::memcpy(hdr.data() + kFixedHeader + var.size(), crcs.data(), crcs.size() * 4u);
  put<uint64_t>(hdr, kOffHdrBytes, hdr_bytes);
  put<uint64_t>(hdr, kOffPayBytes, payload_bytes);
  put<uint32_t>(hdr, kOffBlockBytes, kPrefixDiskBlockBytes);
  put<uint32_t>(hdr, kOffNCrc, static_cast<uint32_t>(n_crc));
  put<uint32_t>(hdr, kOffHdrCrc, 0u);
  put<uint32_t>(hdr, kOffHdrCrc, crc32c(hdr.data(), hdr.size()));
  if (!pwrite_full(fd, hdr.data(), hdr.size(), 0)) return fail("header write");
  yield();
  if (::fsync(fd) != 0) return fail("fsync");
#if defined(__linux__)
  (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);  // keep NAS page cache for services
#endif
  if (::close(fd) != 0) {
    std::error_code ec;
    fs::remove(tmp, ec);
    return "close failed";
  }
  if (::rename(tmp.c_str(), final_path.c_str()) != 0) {
    const std::string msg = std::string("rename: ") + std::strerror(errno);
    std::error_code ec;
    fs::remove(tmp, ec);
    return msg;
  }
  *dir_sync_failed = !fsync_dir(dir);  // file data is durable; directory entry may not be
  *crcs_out = std::move(crcs);
  return {};
}

std::vector<uint8_t> make_fixed(uint32_t kind, uint64_t key_hash, uint32_t key_len, uint64_t id,
                                uint64_t parent, uint32_t tok_start, uint32_t n_tok,
                                uint32_t n_items, uint32_t n_meta, int64_t created,
                                uint32_t codec = kPrefixDiskCodecRaw, uint64_t stored_bytes = 0u,
                                uint64_t raw_bytes = 0u, uint32_t n_spans = 0u) {
  std::vector<uint8_t> f(kFixedHeader, 0u);
  std::memcpy(f.data(), kMagic, sizeof(kMagic));
  put<uint32_t>(f, kOffVersion, kPrefixDiskFormatVersion);
  put<uint64_t>(f, kOffKeyHash, key_hash);
  put<uint32_t>(f, kOffKind, kind);
  put<uint32_t>(f, kOffKeyLen, key_len);
  put<uint64_t>(f, kOffId, id);
  put<uint64_t>(f, kOffParent, parent);
  put<uint32_t>(f, kOffTokStart, tok_start);
  put<uint32_t>(f, kOffNTok, n_tok);
  put<uint32_t>(f, kOffNItems, n_items);
  put<uint32_t>(f, kOffNMeta, n_meta);
  put<uint64_t>(f, kOffCreated, static_cast<uint64_t>(created));
  put<uint32_t>(f, kOffCodec, codec);
  put<uint64_t>(f, kOffStoredBytes, stored_bytes);
  put<uint64_t>(f, kOffRawBytes, raw_bytes);
  put<uint32_t>(f, kOffNSpans, n_spans);
  return f;
}

void append_key_and_tokens(std::vector<uint8_t>& var, const std::string& key,
                           const uint32_t* toks, size_t n) {
  var.insert(var.end(), key.begin(), key.end());
  while ((kFixedHeader + var.size()) % 8u != 0u) var.push_back(0u);
  const auto* tb = reinterpret_cast<const uint8_t*>(toks);
  var.insert(var.end(), tb, tb + n * 4u);
}

template <typename T>
void append_pod(std::vector<uint8_t>& var, T v) {
  const auto* b = reinterpret_cast<const uint8_t*>(&v);
  var.insert(var.end(), b, b + sizeof(T));
}

}  // namespace

uint64_t hash_directory_contents(const std::string& dir) {
  std::error_code ec;
  std::vector<fs::path> files;
  for (const auto& de : fs::directory_iterator(dir, ec)) {
    if (de.is_regular_file()) files.push_back(de.path());
  }
  if (ec) return 0;
  std::sort(files.begin(), files.end());
  uint64_t h = 1469598103934665603ULL;
  std::vector<char> buf(1u << 20);
  for (const auto& p : files) {
    const std::string name = p.filename().string();
    h = fnv1a64(name.data(), name.size(), h);
    std::ifstream f(p, std::ios::binary);
    while (f) {
      f.read(buf.data(), static_cast<std::streamsize>(buf.size()));
      const auto n = f.gcount();
      if (n > 0) h = fnv1a64(buf.data(), static_cast<size_t>(n), h);
    }
  }
  return h;
}

uint64_t hash_file_identity(const std::string& path) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) return 0;
  struct stat st {};
  if (::fstat(fd, &st) != 0) {
    ::close(fd);
    return 0;
  }
  const uint64_t size = static_cast<uint64_t>(st.st_size);
  uint64_t h = fnv1a64(&size, sizeof(size));
  std::vector<uint8_t> buf(4u << 20);
  auto sample = [&](uint64_t off, uint64_t len) {
    if (off >= size) return true;
    len = std::min<uint64_t>(len, size - off);
    if (!pread_full(fd, buf.data(), static_cast<size_t>(len), off)) return false;
    h = fnv1a64(&off, sizeof(off), h);
    h = fnv1a64(buf.data(), static_cast<size_t>(len), h);
    return true;
  };
  bool ok = sample(0, 4u << 20);
  for (uint64_t i = 1; ok && i <= 16u; ++i) ok = sample(size / 17u * i, 64u << 10);
  if (ok && size > (1u << 20)) ok = sample(size - (1u << 20), 1u << 20);
  ::close(fd);
  return ok ? (h | 1u) : 0u;
}

namespace {

std::string hex_bytes(const uint8_t* p, size_t n) {
  static const char* kDigits = "0123456789abcdef";
  std::string out;
  out.reserve(n * 2);
  for (size_t i = 0; i < n; ++i) {
    out.push_back(kDigits[p[i] >> 4]);
    out.push_back(kDigits[p[i] & 0xf]);
  }
  return out;
}

bool all_zero(const uint8_t* p, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    if (p[i] != 0) return false;
  }
  return true;
}

}  // namespace

std::string model_file_identity(const std::string& path) {
  if (path.empty()) return "none";
  const uint64_t sample = hash_file_identity(path);
  if (sample == 0) return "unreadable";
  std::error_code ec;
  const uint64_t size = static_cast<uint64_t>(fs::file_size(path, ec));
  if (ec) return "unreadable";
  char sample_hex[17];
  std::snprintf(sample_hex, sizeof(sample_hex), "%016llx", static_cast<unsigned long long>(sample));

  // Header bytes (a pack header is 256 bytes, an engram header 4096).
  std::vector<uint8_t> head(sizeof(ArcjetEngramHeader), 0);
  size_t got = 0;
  {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd >= 0) {
      const size_t want = static_cast<size_t>(std::min<uint64_t>(head.size(), size));
      if (pread_full(fd, head.data(), want, 0)) got = want;
      ::close(fd);
    }
  }
  std::ostringstream id;
  if (got >= sizeof(ArcjetHeader) && std::memcmp(head.data(), "ARCJ\0\0\0\1", 8) == 0) {
    ArcjetHeader h;
    std::memcpy(&h, head.data(), sizeof(h));
    if (h.header_size == sizeof(ArcjetHeader) && !all_zero(h.payload_sha256, 32)) {
      id << "arcjet(v" << h.format_version << ",arch=" << h.arch_id << ",size=" << size
         << ",payload=" << hex_bytes(h.payload_sha256, 32)
         << ",src=" << hex_bytes(h.source_sha256, 8) << ",dir=" << std::hex << std::setfill('0')
         << std::setw(8) << h.directory_crc32c << std::dec << ",sample=" << sample_hex << ")";
      return id.str();
    }
  }
  if (got >= sizeof(ArcjetEngramHeader) && std::memcmp(head.data(), "ARCE\0\0\0\1", 8) == 0) {
    ArcjetEngramHeader h;
    std::memcpy(&h, head.data(), sizeof(h));
    if (!all_zero(h.data_sha256, 32)) {
      id << "engram(v" << h.format_version << ",size=" << size << ",rows=" << h.num_rows
         << ",dim=" << h.row_dim << ",data=" << hex_bytes(h.data_sha256, 32)
         << ",sample=" << sample_hex << ")";
      return id.str();
    }
  }
  const auto mtime = fs::last_write_time(path, ec);
  const long long mtime_ticks = ec ? 0 : static_cast<long long>(mtime.time_since_epoch().count());
  id << "raw(size=" << size << ",mtime=" << mtime_ticks << ",sample=" << sample_hex << ")";
  return id.str();
}

uint64_t hash_kernel_binaries(const std::vector<std::string>& dirs) {
  std::vector<std::string> seen;
  uint64_t h = 1469598103934665603ULL;
  std::vector<char> buf(1u << 20);
  for (const auto& d : dirs) {
    std::error_code ec;
    if (!fs::is_directory(d, ec)) continue;
    std::vector<fs::path> files;
    for (const auto& de : fs::directory_iterator(d, ec)) {
      if (de.is_regular_file()) files.push_back(de.path());
    }
    std::sort(files.begin(), files.end());
    for (const auto& p : files) {
      const std::string name = p.filename().string();
      if (std::find(seen.begin(), seen.end(), name) != seen.end()) continue;  // shadowed
      seen.push_back(name);
      h = fnv1a64(name.data(), name.size(), h);
      std::ifstream f(p, std::ios::binary);
      while (f) {
        f.read(buf.data(), static_cast<std::streamsize>(buf.size()));
        const auto n = f.gcount();
        if (n > 0) h = fnv1a64(buf.data(), static_cast<size_t>(n), h);
      }
    }
  }
  return h | 1u;
}

namespace {
// Resolve every symlink component of `p` (existing or dangling) without creating anything.
std::string resolve_symlinks_no_create(const fs::path& in) {
  fs::path p = fs::absolute(in).lexically_normal();
  for (int guard = 0; guard < 40; ++guard) {
    fs::path prefix;
    bool replaced = false;
    for (auto it = p.begin(); it != p.end(); ++it) {
      prefix /= *it;
      std::error_code ec;
      if (fs::is_symlink(fs::symlink_status(prefix, ec))) {
        fs::path target = fs::read_symlink(prefix, ec);
        if (ec) break;
        if (target.is_relative()) target = prefix.parent_path() / target;
        fs::path rest;
        for (auto jt = std::next(it); jt != p.end(); ++jt) rest /= *jt;
        p = (target / rest).lexically_normal();
        replaced = true;
        break;
      }
    }
    if (!replaced) break;
  }
  return p.string();
}
}  // namespace


bool PrefixDiskCache::is_open() const noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  return open_;
}

uint64_t PrefixDiskCache::file_bytes_for(const PrefixDiskWriteJob& job, size_t model_key_len,
                                         uint32_t block_tokens) {
  std::vector<BlockPlan> plan;
  if (block_tokens == 0u || !plan_blocks(job, block_tokens, 0u, model_key_len, &plan)) {
    return std::numeric_limits<uint64_t>::max();
  }
  if (!job.snapshots.empty()) {
    plan.resize(std::min<size_t>(plan.size(),
                                 (job.snapshots.back().pos + block_tokens - 1u) / block_tokens));
  }
  uint64_t total = 0;
  for (const auto& bp : plan) total += bp.file_bytes;
  const bool compress_on = kv_cache_compress_enabled();
  std::vector<uint8_t> comp_scratch;
  for (const auto& sn : job.snapshots) {
    const size_t n_refs = (sn.pos + block_tokens - 1u) / block_tokens;
    size_t stored = sn.blob.size();
    if (compress_on &&
        try_compress_snapshot_blob(sn.blob.data(), sn.blob.size(), &comp_scratch)) {
      stored = comp_scratch.size();
    }
    total += ckpt_file_bytes(model_key_len, sn.pos, n_refs, sn.meta.size(), stored,
                             spans_before(job.spans, sn.pos).size() * kSpanRecBytes);
  }
  return total;
}

std::string PrefixDiskCache::path_for(char kind, uint64_t id) const {
  char name[64];
  std::snprintf(name, sizeof(name), "%c-%016llx-%016llx%s", kind,
                static_cast<unsigned long long>(model_key_hash_),
                static_cast<unsigned long long>(id), kExt);
  return (fs::path(cfg_.dir) / name).string();
}

Result<void> PrefixDiskCache::open(PrefixDiskCacheConfig cfg) {
  close();
  if (cfg.dir.empty()) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "SSD prefix cache dir is empty");
  }
  if (cfg.model_key.empty()) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "SSD prefix cache model key is empty");
  }
  if (cfg.cap_bytes == 0u || cfg.block_tokens == 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "SSD prefix cache cap/block must be > 0");
  }
  // Path-prefix policy on the literal AND the symlink-resolved path before touching the
  // filesystem (never even mkdir on /overlay, including through a symlink).
  auto pre = validate_kv_cache_dir_policy(cfg.dir, "", false);
  if (!pre.ok()) return pre;
  pre = validate_kv_cache_dir_policy(resolve_symlinks_no_create(cfg.dir), "", false);
  if (!pre.ok()) return pre;
  std::error_code ec;
  fs::create_directories(cfg.dir, ec);
  if (ec) {
    return Result<void>::Err(ErrorCode::IO_ERROR,
                             "Cannot create SSD prefix cache dir " + cfg.dir + ": " + ec.message());
  }
  const std::string resolved = fs::canonical(cfg.dir, ec).string();
  if (ec) {
    return Result<void>::Err(ErrorCode::IO_ERROR, "Cannot resolve " + cfg.dir + ": " + ec.message());
  }
  std::string mount_point;
  bool rotational = false;
#if defined(__linux__)
  if (cfg.enforce_mount_policy) {
    mount_point = find_mount_point_linux(resolved);
    rotational = is_rotational_linux(resolved);
  }
#endif
  auto pol = validate_kv_cache_dir_policy(resolved, mount_point, rotational);
  if (!pol.ok()) return pol;

  {
    std::lock_guard<std::mutex> lk(mu_);
    cfg_ = std::move(cfg);
    cfg_.dir = resolved;
    model_key_hash_ = fnv1a64(cfg_.model_key.data(), cfg_.model_key.size());
    blocks_.clear();
    ckpts_.clear();
    foreign_.clear();
    preempted_block_ids_.clear();
    stats_ = PrefixDiskStats{};
    stats_.enabled = true;
    stats_.dir = cfg_.dir;
    stats_.cap_bytes = cfg_.cap_bytes;
    scan_dir_locked();
    open_ = true;
  }
  {
    std::lock_guard<std::mutex> qlk(qmu_);
    stop_ = false;
    pending_.reset();
    writer_busy_ = false;
  }
  if (cfg_.async_writer) {
    writer_ = std::thread([this] { writer_loop(); });
  }
  return Result<void>::Ok();
}

void PrefixDiskCache::ensure_restore_pool() {
  std::lock_guard<std::mutex> lk(rpool_mu_);
  if (!rpool_threads_.empty()) return;
  rpool_stop_ = false;
  const unsigned hw = std::thread::hardware_concurrency();
  const unsigned n_workers = std::clamp<unsigned>(hw > 0u ? hw / 2u : 4u, 4u, 8u);
  rpool_threads_.reserve(n_workers);
  for (unsigned i = 0; i < n_workers; ++i) {
    rpool_threads_.emplace_back([this] {
      for (;;) {
        std::function<void()> task;
        {
          std::unique_lock<std::mutex> ulk(rpool_mu_);
          rpool_cv_.wait(ulk, [this] { return rpool_stop_ || !rpool_tasks_.empty(); });
          if (rpool_tasks_.empty()) return;
          task = std::move(rpool_tasks_.front());
          rpool_tasks_.pop_front();
        }
        task();
      }
    });
  }
}

void PrefixDiskCache::stop_restore_pool() {
  std::vector<std::thread> threads;
  {
    std::lock_guard<std::mutex> lk(rpool_mu_);
    if (rpool_threads_.empty()) return;
    rpool_stop_ = true;
    threads.swap(rpool_threads_);
  }
  rpool_cv_.notify_all();
  for (auto& t : threads) {
    if (t.joinable()) t.join();
  }
  std::lock_guard<std::mutex> lk(rpool_mu_);
  rpool_tasks_.clear();
}

void PrefixDiskCache::enqueue_restore_task(std::function<void()> fn) {
  {
    std::lock_guard<std::mutex> lk(rpool_mu_);
    if (!rpool_stop_ && !rpool_threads_.empty()) {
      rpool_tasks_.push_back(std::move(fn));
      rpool_cv_.notify_one();
      return;
    }
  }
  fn();
}

struct PrefixDiskCache::RestoreStagingRing {
  struct Slot {
    AlignedBuf buf;  // Declared FIRST so it is freed LAST even if destructor runs automatically.
    std::function<void(void*)> release_fn;
    bool registered = false;
    IoUringReader uring;

    Slot() = default;
    ~Slot() { reset(); }
    Slot(const Slot&) = delete;
    Slot& operator=(const Slot&) = delete;
    Slot(Slot&&) = delete;
    Slot& operator=(Slot&&) = delete;

    void reset() noexcept {
      // Strict teardown order:
      // 1. Close io_uring (unregisters kernel fixed buffers while memory is valid).
      // 2. Release external GPU pointer registration BEFORE std::free() (prevents UAF!).
      // 3. Free aligned host buffer LAST.
      uring.close();
      if (registered && release_fn && buf.p != nullptr) {
        release_fn(buf.p);
      }
      registered = false;
      release_fn = nullptr;
      buf = AlignedBuf{};
    }

    bool ensure_size(size_t bytes,
                     const std::function<bool(void*, size_t)>& reg_fn,
                     const std::function<void(void*)>& rel_fn) {
      const size_t aligned_bytes = static_cast<size_t>(align_up(std::max<size_t>(bytes, kAlign), kAlign));
      if (buf.p != nullptr && buf.n >= aligned_bytes) {
        return true;
      }
      reset();
      buf = AlignedBuf(aligned_bytes);
      if (buf.p == nullptr) return false;
      release_fn = rel_fn;
      if (reg_fn && reg_fn(buf.p, aligned_bytes)) {
        registered = true;
      }
      if (uring.init(32u)) {
        (void)uring.register_buffer(buf.p, aligned_bytes);
      }
      return true;
    }
  };

  std::vector<std::unique_ptr<Slot>> slots;

  ~RestoreStagingRing() { reset(); }

  void reset() noexcept {
    for (auto& s : slots) {
      if (s) s->reset();
    }
    slots.clear();
  }

  bool ensure_slots(size_t count,
                    size_t min_bytes,
                    const std::function<bool(void*, size_t)>& reg_fn,
                    const std::function<void(void*)>& rel_fn) {
    while (slots.size() < count) {
      slots.push_back(std::make_unique<Slot>());
    }
    for (size_t i = 0; i < count; ++i) {
      if (!slots[i]->ensure_size(min_bytes, reg_fn, rel_fn)) {
        return false;
      }
    }
    return true;
  }
};

PrefixDiskCache::PrefixDiskCache() = default;
PrefixDiskCache::~PrefixDiskCache() { close(); }

void PrefixDiskCache::close() {
  {
    std::lock_guard<std::mutex> qlk(qmu_);
    stop_ = true;
  }
  cv_.notify_all();
  if (writer_.joinable()) writer_.join();
  {
    std::unique_lock<std::mutex> lk(mu_);
    open_ = false;
    stats_.enabled = false;
    restore_cv_.wait(lk, [this] {
      return restores_active_.load(std::memory_order_acquire) == 0;
    });
  }
  stop_restore_pool();
  {
    std::lock_guard<std::mutex> rlk(restore_ring_mu_);
    if (restore_ring_) {
      restore_ring_->reset();
      restore_ring_.reset();
    }
  }
}

void PrefixDiskCache::scan_dir_locked() {
  std::error_code ec;
  for (const auto& de : fs::directory_iterator(cfg_.dir, ec)) {
    if (!de.is_regular_file()) continue;
    const fs::path p = de.path();
    const std::string name = p.filename().string();
    if (!name.empty() && name[0] == '.' && name.find(".tmp") != std::string::npos) {
      std::error_code rec;
      fs::remove(p, rec);  // stale half-written temp file from a crash
      continue;
    }
    if (p.extension() != kExt) continue;
    auto drop = [&]() {
      std::error_code rec;
      fs::remove(p, rec);
      ++stats_.corrupt_deleted;
    };
    std::error_code sec;
    const uint64_t fsize = de.file_size(sec);
    if (sec || fsize < kFixedHeader) {
      drop();
      continue;
    }
    const int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) continue;
    std::vector<uint8_t> fixed(kFixedHeader);
    if (!pread_full(fd, fixed.data(), fixed.size(), 0) ||
        std::memcmp(fixed.data(), kMagic, sizeof(kMagic)) != 0) {
      ::close(fd);
      drop();
      continue;
    }
    FileInfo fi{};
    fi.path = p.string();
    fi.alloc_bytes = alloc_bytes_of(p, fsize);
    fi.last_used_ns = file_time_ns(p);
    fi.last_disk_touch_ns = fi.last_used_ns;
    if (get<uint32_t>(fixed.data(), kOffVersion) != kPrefixDiskFormatVersion) {
      ::close(fd);
      // Ticket 47: immediately purge obsolete-version files (e.g. dead v4) at open() so they
      // never occupy 49.97 GB or slow down startup/swap. Valid peer-model v5 files are kept below.
      std::error_code rec;
      fs::remove(p, rec);
      ++stats_.obsolete_purged;
      continue;
    }
    const uint32_t hdr_crc = get<uint32_t>(fixed.data(), kOffHdrCrc);
    const uint64_t hdr_bytes = get<uint64_t>(fixed.data(), kOffHdrBytes);
    const uint64_t pay_bytes = get<uint64_t>(fixed.data(), kOffPayBytes);
    const uint32_t kind = get<uint32_t>(fixed.data(), kOffKind);
    const uint32_t key_len = get<uint32_t>(fixed.data(), kOffKeyLen);
    const uint32_t n_tok = get<uint32_t>(fixed.data(), kOffNTok);
    const uint32_t n_items = get<uint32_t>(fixed.data(), kOffNItems);
    const uint32_t n_meta = get<uint32_t>(fixed.data(), kOffNMeta);
    const uint32_t n_crc = get<uint32_t>(fixed.data(), kOffNCrc);
    const uint32_t n_spans = get<uint32_t>(fixed.data(), kOffNSpans);
    const uint32_t* untrusted_ids = cfg_.untrusted_token_ids.data();
    const size_t n_untrusted = cfg_.untrusted_token_ids.size();
    uint64_t total = 0;
    const bool sane = hdr_bytes >= kFixedHeader && hdr_bytes <= (256ULL << 20) &&
                      hdr_bytes % kAlign == 0u && pay_bytes % kAlign == 0u &&
                      add_ok(hdr_bytes, pay_bytes, &total) && total == fsize &&
                      (kind == kKindBlock || kind == kKindCheckpoint) && n_tok > 0u &&
                      n_tok <= kMaxTokens && n_items <= kMaxSections * 4u &&
                      n_meta <= kMaxMetaPerSnapshot && n_spans <= kMaxSpansPerFile &&
                      get<uint32_t>(fixed.data(), kOffBlockBytes) == kPrefixDiskBlockBytes &&
                      n_crc == crc_blocks_for(pay_bytes) && key_len <= (1u << 20) &&
                      key_len <= hdr_bytes - kFixedHeader;
    if (!sane) {
      ::close(fd);
      drop();
      continue;
    }
    std::vector<uint8_t> hdr(static_cast<size_t>(hdr_bytes));
    const bool ok_hdr = pread_full(fd, hdr.data(), hdr.size(), 0);
    ::close(fd);
    if (!ok_hdr) {
      drop();
      continue;
    }
    put<uint32_t>(hdr, kOffHdrCrc, 0u);
    if (crc32c(hdr.data(), hdr.size()) != hdr_crc) {
      drop();
      continue;
    }
    const std::string key(reinterpret_cast<const char*>(hdr.data() + kFixedHeader), key_len);
    if (key != cfg_.model_key) {
      foreign_.push_back(Foreign{fi});
      continue;
    }
    size_t off = static_cast<size_t>(align_up(kFixedHeader + key_len, 8u));
    auto need = [&](uint64_t bytes) { return off + bytes <= hdr.size(); };
    bool ok = need(static_cast<uint64_t>(n_tok) * 4u);
    std::vector<uint32_t> toks;
    if (ok) {
      toks.resize(n_tok);
      std::memcpy(toks.data(), hdr.data() + off, static_cast<size_t>(n_tok) * 4u);
      off += static_cast<size_t>(n_tok) * 4u;
    }
    fi.payload_offset = hdr_bytes;
    fi.payload_bytes = pay_bytes;
    if (kind == kKindBlock) {
      Block b{};
      b.id = get<uint64_t>(fixed.data(), kOffId);
      b.parent = get<uint64_t>(fixed.data(), kOffParent);
      b.token_start = get<uint32_t>(fixed.data(), kOffTokStart);
      b.codec = get<uint32_t>(fixed.data(), kOffCodec);
      b.stored_bytes = get<uint64_t>(fixed.data(), kOffStoredBytes);
      b.raw_payload_bytes = get<uint64_t>(fixed.data(), kOffRawBytes);
      uint64_t logical_pay_bytes = pay_bytes;
      if (b.codec == kPrefixDiskCodecRaw) {
        b.raw_payload_bytes = pay_bytes;
        logical_pay_bytes = pay_bytes;
      } else if (b.codec == kPrefixDiskCodecKvPlanarLz4) {
        if (b.stored_bytes == 0u || b.stored_bytes > pay_bytes || b.raw_payload_bytes == 0u ||
            b.raw_payload_bytes > kMaxCheckpointBlobBytes) {
          ok = false;
        }
        logical_pay_bytes = b.raw_payload_bytes;
      } else {
        ok = false;
      }
      uint64_t payload_digest = 0u;
      ok = ok && need(8u);
      if (ok) {
        payload_digest = get<uint64_t>(hdr.data(), off);
        off += 8u;
      }
      ok = ok && need(static_cast<uint64_t>(n_items) * kSectionRecBytes);
      for (uint32_t s = 0; ok && s < n_items; ++s, off += kSectionRecBytes) {
        SectionRef sr{get<uint64_t>(hdr.data(), off), get<uint64_t>(hdr.data(), off + 8),
                      get<uint64_t>(hdr.data(), off + 16), get<uint64_t>(hdr.data(), off + 24),
                      get<uint64_t>(hdr.data(), off + 32)};
        uint64_t n = 0, end = 0, row_end = 0, max_dst = 0;
        if (!mul_ok(sr.row_bytes, sr.rows, &n) || !add_ok(sr.offset, n, &end) ||
            end > logical_pay_bytes || !add_ok(sr.row_start, sr.rows, &row_end) ||
            !mul_ok(row_end, sr.row_bytes, &max_dst)) {
          ok = false;
        }
        b.sections.push_back(sr);
      }
      // V08: span records sit between the section records and the CRC table.
      std::vector<vision::KeySpan> fspans;
      ok = ok && need(static_cast<uint64_t>(n_spans) * kSpanRecBytes);
      for (uint32_t k = 0; ok && k < n_spans; ++k, off += kSpanRecBytes) {
        fspans.push_back(read_span(hdr.data() + off));
      }
      const std::vector<vision::KeySpan> bspans = spans_touching(fspans, b.token_start, n_tok);
      // The writer stores exactly the spans that touch the block. The id does not cover any other
      // record, and one would shift the CRC table: refuse the file.
      ok = ok && spans_well_formed(fspans) && bspans.size() == fspans.size();
      ok = ok && need(static_cast<uint64_t>(n_crc) * 4u) &&
           b.id == block_id_for(b.parent, toks.data(), n_tok, model_key_hash_, payload_digest,
                                bspans.data(), bspans.size());
      if (ok) {
        fi.crcs.resize(n_crc);
        std::memcpy(fi.crcs.data(), hdr.data() + off, static_cast<size_t>(n_crc) * 4u);
        b.vision = vision::sub_span_query(toks.data(), n_tok, b.token_start, fspans.data(),
                                         fspans.size(), untrusted_ids, n_untrusted);
        b.tokens = std::move(toks);
        b.f = std::move(fi);
        blocks_.push_back(std::move(b));
      }
    } else {
      Checkpoint c{};
      c.id = get<uint64_t>(fixed.data(), kOffId);
      c.pos = n_tok;
      c.blob_bytes = get<uint64_t>(fixed.data(), kOffParent);  // exact uncompressed blob size
      c.codec = get<uint32_t>(fixed.data(), kOffCodec);
      c.stored_bytes = get<uint64_t>(fixed.data(), kOffStoredBytes);
      const bool codec_ok =
          c.blob_bytes <= kMaxCheckpointBlobBytes &&
          ((c.codec == kPrefixDiskCodecRaw && c.stored_bytes == c.blob_bytes) ||
           (c.codec == kPrefixDiskCodecByteShuffleLz && c.stored_bytes > 0u &&
            c.stored_bytes < c.blob_bytes)) &&
          align_up(std::max<uint64_t>(c.stored_bytes, 1u), kAlign) == pay_bytes;
      ok = ok && codec_ok;
      ok = ok && need(static_cast<uint64_t>(n_items) * 8u + static_cast<uint64_t>(n_meta) * 4u +
                      static_cast<uint64_t>(n_spans) * kSpanRecBytes +
                      static_cast<uint64_t>(n_crc) * 4u);
      std::vector<vision::KeySpan> cspans;
      if (ok) {
        c.refs.resize(n_items);
        std::memcpy(c.refs.data(), hdr.data() + off, static_cast<size_t>(n_items) * 8u);
        off += static_cast<size_t>(n_items) * 8u;
        c.meta.resize(n_meta);
        std::memcpy(c.meta.data(), hdr.data() + off, static_cast<size_t>(n_meta) * 4u);
        off += static_cast<size_t>(n_meta) * 4u;
        std::vector<vision::KeySpan> fspans;
        for (uint32_t k = 0; k < n_spans; ++k, off += kSpanRecBytes) {
          fspans.push_back(read_span(hdr.data() + off));
        }
        cspans = spans_before(fspans, c.pos);
        ok = spans_well_formed(fspans) && cspans.size() == fspans.size();
        if (ok) {
          fi.crcs.resize(n_crc);
          std::memcpy(fi.crcs.data(), hdr.data() + off, static_cast<size_t>(n_crc) * 4u);
        }
        ok = ok && c.id == ckpt_id_for(toks.data(), n_tok, model_key_hash_, cspans.data(),
                                       cspans.size());
      }
      if (ok) {
        c.vision = vision::make_span_query(toks.data(), n_tok, cspans, untrusted_ids, n_untrusted);
        c.tokens = std::move(toks);
        c.f = std::move(fi);
        ckpts_.push_back(std::move(c));
      }
    }
    if (!ok) drop();
  }
  // Reconcile: checkpoints whose block chain is incomplete can never be restored; blocks no
  // checkpoint references are orphans (crash between writes, evicted checkpoint) and are removed.
  for (size_t i = 0; i < ckpts_.size();) {
    if (!refs_present_locked(ckpts_[i])) {
      std::error_code rec;
      fs::remove(ckpts_[i].f.path, rec);
      ckpts_.erase(ckpts_.begin() + static_cast<ptrdiff_t>(i));
      ++stats_.evictions;
      continue;
    }
    ++i;
  }
  gc_orphan_blocks_locked({});
}

bool PrefixDiskCache::refs_present_locked(const Checkpoint& c) const {
  for (uint64_t r : c.refs) {
    if (std::none_of(blocks_.begin(), blocks_.end(), [r](const Block& b) { return b.id == r; })) {
      return false;
    }
  }
  return true;
}

uint64_t PrefixDiskCache::total_bytes_locked() const {
  uint64_t t = 0;
  for (const auto& b : blocks_) t += b.f.alloc_bytes;
  for (const auto& c : ckpts_) t += c.f.alloc_bytes;
  for (const auto& f : foreign_) t += f.f.alloc_bytes;
  return t;
}

uint64_t PrefixDiskCache::free_bytes() const {
  if (cfg_.free_bytes_fn) return cfg_.free_bytes_fn(cfg_.dir);
  struct statvfs sv {};
  if (::statvfs(cfg_.dir.c_str(), &sv) != 0) return 0;
  return static_cast<uint64_t>(sv.f_bavail) * static_cast<uint64_t>(sv.f_frsize);
}

void PrefixDiskCache::evict_checkpoint_locked(uint64_t id) {
  for (size_t i = 0; i < ckpts_.size(); ++i) {
    if (ckpts_[i].id == id) {
      std::error_code ec;
      fs::remove(ckpts_[i].f.path, ec);
      ckpts_.erase(ckpts_.begin() + static_cast<ptrdiff_t>(i));
      return;
    }
  }
}

void PrefixDiskCache::evict_block_locked(uint64_t id) {
  preempted_block_ids_.erase(id);
  for (size_t i = 0; i < blocks_.size(); ++i) {
    if (blocks_[i].id == id) {
      std::error_code ec;
      fs::remove(blocks_[i].f.path, ec);
      blocks_.erase(blocks_.begin() + static_cast<ptrdiff_t>(i));
      break;
    }
  }
  // Checkpoints depending on the block are now unrestorable.
  for (size_t i = 0; i < ckpts_.size();) {
    const auto& refs = ckpts_[i].refs;
    if (std::find(refs.begin(), refs.end(), id) != refs.end()) {
      std::error_code ec;
      fs::remove(ckpts_[i].f.path, ec);
      ckpts_.erase(ckpts_.begin() + static_cast<ptrdiff_t>(i));
      continue;
    }
    ++i;
  }
}

void PrefixDiskCache::gc_orphan_blocks_locked(const std::vector<uint64_t>& protect) {
  for (size_t i = 0; i < blocks_.size();) {
    const uint64_t id = blocks_[i].id;
    const bool used =
        std::find(protect.begin(), protect.end(), id) != protect.end() ||
        preempted_block_ids_.count(id) > 0u ||
        std::any_of(ckpts_.begin(), ckpts_.end(), [id](const Checkpoint& c) {
          return std::find(c.refs.begin(), c.refs.end(), id) != c.refs.end();
        });
    if (!used) {
      std::error_code ec;
      fs::remove(blocks_[i].f.path, ec);
      blocks_.erase(blocks_.begin() + static_cast<ptrdiff_t>(i));
      ++stats_.orphan_blocks_removed;  // clean-up, not an LRU eviction (see PrefixDiskStats)
      continue;
    }
    ++i;
  }
}

bool PrefixDiskCache::evict_one_locked(const std::vector<uint64_t>& protect_blocks,
                                       const std::vector<uint64_t>& protect_ckpts,
                                       uint64_t* reclaimed_bytes_out) {
  const uint64_t before_total = total_bytes_locked();
  if (!foreign_.empty()) {
    auto v = std::min_element(foreign_.begin(), foreign_.end(),
                              [](const Foreign& a, const Foreign& b) {
                                return a.f.last_used_ns < b.f.last_used_ns;
                              });
    std::error_code ec;
    fs::remove(v->f.path, ec);
    foreign_.erase(v);
    ++stats_.evictions;
    const uint64_t after_total = total_bytes_locked();
    if (reclaimed_bytes_out) {
      *reclaimed_bytes_out = (before_total > after_total) ? (before_total - after_total) : 0u;
    }
    return true;
  }
  int64_t best_t = std::numeric_limits<int64_t>::max();
  uint64_t best_id = 0;
  bool best_is_block = false;
  for (const auto& b : blocks_) {
    if (std::find(protect_blocks.begin(), protect_blocks.end(), b.id) != protect_blocks.end()) {
      continue;
    }
    if (b.f.last_used_ns < best_t) {
      best_t = b.f.last_used_ns;
      best_id = b.id;
      best_is_block = true;
    }
  }
  for (const auto& c : ckpts_) {
    if (std::find(protect_ckpts.begin(), protect_ckpts.end(), c.id) != protect_ckpts.end()) {
      continue;
    }
    if (c.f.last_used_ns < best_t) {
      best_t = c.f.last_used_ns;
      best_id = c.id;
      best_is_block = false;
    }
  }
  if (best_id == 0u) {
    if (reclaimed_bytes_out) *reclaimed_bytes_out = 0u;
    return false;
  }
  if (best_is_block) {
    evict_block_locked(best_id);
  } else {
    evict_checkpoint_locked(best_id);
  }
  ++stats_.evictions;
  gc_orphan_blocks_locked(protect_blocks);
  const uint64_t after_total = total_bytes_locked();
  if (reclaimed_bytes_out) {
    *reclaimed_bytes_out = (before_total > after_total) ? (before_total - after_total) : 0u;
  }
  return true;
}

void PrefixDiskCache::delete_corrupt_locked(const std::string& path) {
  for (const auto& b : blocks_) {
    if (b.f.path == path) {
      evict_block_locked(b.id);
      ++stats_.corrupt_deleted;
      return;
    }
  }
  for (const auto& c : ckpts_) {
    if (c.f.path == path) {
      evict_checkpoint_locked(c.id);
      ++stats_.corrupt_deleted;
      return;
    }
  }
  std::error_code ec;
  fs::remove(path, ec);
  ++stats_.corrupt_deleted;
}

std::vector<uint64_t> PrefixDiskCache::chain_of(const PrefixDiskMatch& match) const {
  std::lock_guard<std::mutex> lk(mu_);
  for (const auto& c : ckpts_) {
    if (c.id == match.entry_id) return c.refs;
  }
  return {};
}

PrefixDiskMatch PrefixDiskCache::find_best(const std::vector<uint32_t>& tokens, uint32_t max_pos,
                                           uint32_t align_mod, uint32_t chunk_mod,
                                           const std::vector<PrefixDiskSpan>& spans) {
  PrefixDiskMatch best{};
  std::lock_guard<std::mutex> lk(mu_);
  if (!open_) return best;
  ++stats_.lookups;
  const uint32_t mod = align_mod > 1u ? align_mod : 1u;
  const uint32_t cmod = chunk_mod > 1u ? chunk_mod : 1u;
  const uint32_t limit = std::min<uint32_t>(max_pos, static_cast<uint32_t>(tokens.size()));
  // V08: an entry is a candidate only when its images are the request's images up to its pos.
  const vision::SpanQuery req = vision::make_span_query(
      tokens.data(), tokens.size(), spans, cfg_.untrusted_token_ids.data(),
      cfg_.untrusted_token_ids.size());
  for (const auto& c : ckpts_) {
    if (c.pos > limit || (c.pos % mod) != 0u || (c.pos % cmod) != 0u ||
        (best.found && c.pos <= best.pos)) {
      continue;
    }
    if (!std::equal(c.tokens.begin(), c.tokens.end(), tokens.begin())) continue;
    if (!vision::prefix_reusable(c.vision, req, c.pos)) continue;
    if (!refs_present_locked(c)) continue;
    // Every block of one entry's chain comes from one job, so they store the same number of
    // sections (the digest folds every section); restore() re-checks it for each block.
    const uint64_t first_ref = c.refs.empty() ? 0u : c.refs.front();
    const auto first = std::find_if(blocks_.begin(), blocks_.end(),
                                    [first_ref](const Block& b) { return b.id == first_ref; });
    best = PrefixDiskMatch{};
    best.found = true;
    best.entry_id = c.id;
    best.pos = c.pos;
    best.snapshot_index = 0u;
    best.sections = first == blocks_.end() ? 0u : static_cast<uint32_t>(first->sections.size());
  }
  if (!best.found) ++stats_.misses;
  return best;
}

bool PrefixDiskCache::covers(const std::vector<uint32_t>& tokens,
                             const std::vector<uint32_t>& snapshot_positions,
                             const std::vector<PrefixDiskSpan>& spans) const {
  std::lock_guard<std::mutex> lk(mu_);
  for (uint32_t p : snapshot_positions) {
    if (p == 0u || p > tokens.size()) return false;
    const std::vector<vision::KeySpan> cspans = spans_before(spans, p);
    const uint64_t id =
        ckpt_id_for(tokens.data(), p, model_key_hash_, cspans.data(), cspans.size());
    const auto it = std::find_if(ckpts_.begin(), ckpts_.end(),
                                 [id](const Checkpoint& c) { return c.id == id; });
    if (it == ckpts_.end() || it->pos != p ||
        !std::equal(it->tokens.begin(), it->tokens.end(), tokens.begin()) ||
        !refs_present_locked(*it)) {
      return false;
    }
  }
  return true;
}

Result<void> PrefixDiskCache::restore(const PrefixDiskMatch& match,
                                      const std::vector<uint64_t>& rows_per_section,
                                      const PrefixDiskSink& sink,
                                      PrefixDiskSnapshot& snapshot_out) {
  PrefixDiskBatchSink adapter = [&](const PrefixDiskCopySlice* slices,
                                    size_t count) -> Result<void> {
    for (size_t i = 0; i < count; ++i) {
      auto r = sink(slices[i].section, slices[i].byte_offset, slices[i].data, slices[i].len);
      if (!r.ok()) return r;
    }
    return Result<void>::Ok();
  };
  return restore_batched(match, rows_per_section, adapter, snapshot_out);
}

Result<void> PrefixDiskCache::restore_batched(const PrefixDiskMatch& match,
                                              const std::vector<uint64_t>& rows_per_section,
                                              const PrefixDiskBatchSink& batch_sink,
                                              PrefixDiskSnapshot& snapshot_out) {
  const auto t0 = std::chrono::steady_clock::now();
  restores_active_.fetch_add(1, std::memory_order_acq_rel);
  struct RestoreMark {
    PrefixDiskCache* self;
    ~RestoreMark() {
      if (self->restores_active_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        std::lock_guard<std::mutex> lk(self->mu_);
        self->restore_cv_.notify_all();
      }
    }
  } restore_mark{this};
  Checkpoint ck{};
  std::vector<Block> chain;
  std::vector<OpenFd> fds;
  auto close_all = [&]() {
    for (auto& ofd : fds) {
      if (ofd.fd >= 0) ::close(ofd.fd);
    }
    fds.clear();
  };
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (!open_ || !match.found) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "SSD prefix cache: no match");
    }
    auto it = std::find_if(ckpts_.begin(), ckpts_.end(),
                           [&](const Checkpoint& c) { return c.id == match.entry_id; });
    if (it == ckpts_.end() || !refs_present_locked(*it)) {
      ++stats_.misses;
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "SSD prefix cache entry gone");
    }
    ck = *it;
    for (uint64_t r : ck.refs) {
      chain.push_back(*std::find_if(blocks_.begin(), blocks_.end(),
                                    [r](const Block& b) { return b.id == r; }));
    }
    // Open every file under the lock: later eviction (unlink) cannot pull data from under us,
    // and no lock is held during the reads themselves.
    auto open_one = [&](const std::string& path) -> OpenFd {
      OpenFd ofd{};
      ofd.want_dontneed = cfg_.direct_io;
#if defined(__linux__) && defined(O_DIRECT)
      if (cfg_.direct_io) {
        ofd.fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
        if (ofd.fd >= 0) ofd.is_direct = true;
      }
#endif
      if (ofd.fd < 0) ofd.fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
      return ofd;
    };
    fds.push_back(open_one(ck.f.path));
    for (const auto& b : chain) fds.push_back(open_one(b.f.path));
    if (std::any_of(fds.begin(), fds.end(), [](const OpenFd& ofd) { return ofd.fd < 0; })) {
      close_all();
      ++stats_.misses;
      return Result<void>::Err(ErrorCode::IO_ERROR, "SSD prefix cache open failed");
    }
  }

  auto fail_corrupt = [&](const std::string& path, const std::string& why) -> Result<void> {
    close_all();
    std::lock_guard<std::mutex> lk(mu_);
    delete_corrupt_locked(path);
    ++stats_.misses;
    return Result<void>::Err(ErrorCode::CHECKSUM_MISMATCH,
                             "SSD prefix cache file deleted (" + why + "): " + path);
  };
  // Transient I/O (EIO, short read): a miss, the file is kept (scan/next restore re-checks it).
  auto fail_io = [&](const std::string& why) -> Result<void> {
    close_all();
    std::lock_guard<std::mutex> lk(mu_);
    ++stats_.misses;
    return Result<void>::Err(ErrorCode::IO_ERROR, "SSD prefix cache read failed: " + why);
  };
  auto fail_read = [&](const Result<void>& r, const std::string& path) -> Result<void> {
    return r.error() == ErrorCode::CHECKSUM_MISMATCH ? fail_corrupt(path, r.message())
                                                     : fail_io(r.message());
  };
  auto fail_arg = [&](const char* why) -> Result<void> {
    close_all();
    std::lock_guard<std::mutex> lk(mu_);
    ++stats_.misses;
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, why);
  };

  // Structural checks against the caller's geometry and the checkpoint's tokens.
  for (size_t k = 0; k < chain.size(); ++k) {
    const auto& b = chain[k];
    if (b.sections.size() != rows_per_section.size()) return fail_arg("SSD section count mismatch");
    if (b.token_start != k * cfg_.block_tokens) return fail_arg("SSD block chain misaligned");
    const size_t n = std::min<size_t>(b.tokens.size(), ck.pos > b.token_start ? ck.pos - b.token_start : 0u);
    if (!std::equal(b.tokens.begin(), b.tokens.begin() + static_cast<ptrdiff_t>(n),
                    ck.tokens.begin() + b.token_start)) {
      return fail_arg("SSD block tokens disagree with checkpoint");
    }
  }

  // Rows requested beyond what the chain holds would leave device rows stale: refuse up front,
  // before a single byte reaches the caller's device state.
  for (uint32_t s = 0; s < rows_per_section.size(); ++s) {
    uint64_t have = 0;
    for (const auto& b : chain) {
      have = std::max<uint64_t>(have, b.sections[s].row_start + b.sections[s].rows);
    }
    if (rows_per_section[s] > have) return fail_arg("SSD rows out of range");
  }

  uint64_t bytes_read = 0;
  double read_ms = 0.0, sink_ms = 0.0;
  constexpr uint64_t B = kPrefixDiskBlockBytes;

  // Read contiguous 1 MiB-aligned range [aligned_start, aligned_start + aligned_len) of one file
  // ONCE (via io_uring READ_FIXED when available, otherwise pread) and verify all 1 MiB CRC32C
  // chunks [blk_begin, blk_end) before exposing any bytes.
  auto read_and_verify_whole = [](OpenFd& ofd, const FileInfo& fi, uint8_t* dst,
                                  uint64_t blk_begin, uint64_t blk_end,
                                  uint64_t aligned_start, uint64_t aligned_len,
                                  IoUringReader* uring, uint16_t buf_index) -> Result<void> {
    constexpr uint64_t kB = kPrefixDiskBlockBytes;
    if (aligned_len == 0u) return Result<void>::Ok();
    bool read_ok = false;
    if (uring != nullptr && uring->is_ready()) {
      std::vector<IoUringReader::ReadReq> reqs;
      const uint64_t n_reqs = (aligned_len + kB - 1u) / kB;
      reqs.reserve(static_cast<size_t>(n_reqs));
      for (uint64_t off = 0; off < aligned_len; off += kB) {
        const uint32_t len = static_cast<uint32_t>(std::min<uint64_t>(kB, aligned_len - off));
        reqs.push_back(IoUringReader::ReadReq{
            ofd.fd, fi.payload_offset + aligned_start + off, dst + off, len, buf_index,
            uring->has_registered_buffers()});
      }
      read_ok = uring->submit_and_wait_reads(reqs.data(), reqs.size());
    }
    if (!read_ok && !pread_aligned_direct_or_fallback(ofd, dst, static_cast<size_t>(aligned_len),
                                                      fi.payload_offset + aligned_start)) {
      return Result<void>::Err(ErrorCode::IO_ERROR, "short read");
    }
    for (uint64_t c = blk_begin; c < blk_end; ++c) {
      const uint64_t boff = (c - blk_begin) * kB;
      if (boff >= aligned_len) break;
      const uint64_t blen = std::min<uint64_t>(kB, aligned_len - boff);
      if (c >= fi.crcs.size() ||
          crc32c(dst + boff, static_cast<size_t>(blen)) != fi.crcs[static_cast<size_t>(c)]) {
        return Result<void>::Err(ErrorCode::CHECKSUM_MISMATCH, "block crc");
      }
    }
    return Result<void>::Ok();
  };

  // 1. Recurrent snapshot first: verified before the caller's device state is touched.
  PrefixDiskSnapshot snap{};
  snap.pos = ck.pos;
  snap.meta = ck.meta;
  {
    const uint64_t ck_pay_bytes = ck.f.payload_bytes;
    AlignedBuf ck_buf(static_cast<size_t>(ck_pay_bytes));
    if (ck_pay_bytes > 0u && !ck_buf.p) return fail_arg("SSD prefix cache staging alloc failed");
    const uint64_t ck_nblk = crc_blocks_for(ck_pay_bytes);
    const auto tr0 = std::chrono::steady_clock::now();
    auto rs = read_and_verify_whole(fds[0], ck.f, ck_buf.p, 0u, ck_nblk, 0u, ck_pay_bytes, nullptr,
                                    0u);
    const auto tr1 = std::chrono::steady_clock::now();
    read_ms += std::chrono::duration<double, std::milli>(tr1 - tr0).count();
    if (!rs.ok()) return fail_read(rs, ck.f.path);
    bytes_read += ck_pay_bytes;
    if (ck.codec == kPrefixDiskCodecByteShuffleLz) {
      if (!decompress_snapshot_blob(ck_buf.p, static_cast<size_t>(ck.stored_bytes), ck.blob_bytes,
                                    &snap.blob)) {
        return fail_corrupt(ck.f.path, "corrupt compressed snapshot");
      }
    } else if (ck.codec == kPrefixDiskCodecRaw) {
      snap.blob.resize(static_cast<size_t>(ck.blob_bytes));
      if (ck.blob_bytes > 0u) {
        std::memcpy(snap.blob.data(), ck_buf.p, static_cast<size_t>(ck.blob_bytes));
      }
    } else {
      return fail_corrupt(ck.f.path, "unknown snapshot codec");
    }
  }

  // 2. Plan whole-block contiguous payload spans [min_needed_1MiB_aligned, max_needed_1MiB_aligned)
  // for every block in the chain so each 1 MiB chunk is read at most ONCE (0% straddle over-read).
  // Compressed blocks (`kPrefixDiskCodecKvPlanarLz4`) read the full stored payload for decompression.
  struct SectionSlice {
    uint32_t section = 0;
    uint64_t dst_byte_off = 0;
    uint64_t rel_off = 0;
    size_t len = 0;
  };
  struct ActiveBlockRead {
    size_t chain_idx = 0;
    uint64_t blk_begin = 0;
    uint64_t blk_end = 0;
    uint64_t aligned_start = 0;
    uint64_t aligned_len = 0;
    std::vector<SectionSlice> slices;
  };
  std::vector<ActiveBlockRead> active_blocks;
  active_blocks.reserve(chain.size());
  uint64_t max_aligned_len = 0;
  for (size_t k = 0; k < chain.size(); ++k) {
    const auto& b = chain[k];
    ActiveBlockRead ab{};
    ab.chain_idx = k;
    uint64_t min_off = std::numeric_limits<uint64_t>::max();
    uint64_t max_off = 0;
    for (uint32_t s = 0; s < b.sections.size(); ++s) {
      const auto& sr = b.sections[s];
      const uint64_t need = rows_per_section[s];
      if (sr.row_start >= need) continue;
      const uint64_t n_rows = std::min<uint64_t>(sr.rows, need - sr.row_start);
      const uint64_t slen = n_rows * sr.row_bytes;
      if (slen == 0u) continue;
      min_off = std::min<uint64_t>(min_off, sr.offset);
      max_off = std::max<uint64_t>(max_off, sr.offset + slen);
      ab.slices.push_back(
          SectionSlice{s, sr.row_start * sr.row_bytes, sr.offset, static_cast<size_t>(slen)});
    }
    if (ab.slices.empty()) continue;
    if (b.codec == kPrefixDiskCodecKvPlanarLz4) {
      ab.blk_begin = 0u;
      ab.blk_end = crc_blocks_for(b.f.payload_bytes);
      ab.aligned_start = 0u;
      ab.aligned_len = b.f.payload_bytes;
    } else {
      ab.blk_begin = min_off / B;
      ab.blk_end = (max_off - 1u) / B + 1u;
      ab.aligned_start = ab.blk_begin * B;
      const uint64_t aligned_end = std::min<uint64_t>(ab.blk_end * B, b.f.payload_bytes);
      ab.aligned_len = aligned_end > ab.aligned_start ? (aligned_end - ab.aligned_start) : 0u;
    }
    if (ab.aligned_len == 0u) continue;
    max_aligned_len = std::max<uint64_t>(max_aligned_len, ab.aligned_len);
    active_blocks.push_back(std::move(ab));
  }

  auto deliver_block_batched = [&](const ActiveBlockRead& ab, const Block& b,
                                   const uint8_t* raw_buf,
                                   std::vector<uint8_t>* decomp_scratch) -> Result<void> {
    const uint8_t* base_ptr = raw_buf;
    uint64_t base_off = ab.aligned_start;
    if (b.codec == kPrefixDiskCodecKvPlanarLz4) {
      if (!decompress_kv_block(raw_buf, static_cast<size_t>(b.stored_bytes), b.raw_payload_bytes,
                               decomp_scratch)) {
        return Result<void>::Err(ErrorCode::CHECKSUM_MISMATCH, "corrupt compressed kv block");
      }
      base_ptr = decomp_scratch->data();
      base_off = 0u;
    }
    std::vector<PrefixDiskCopySlice> batch;
    batch.reserve(ab.slices.size());
    for (const auto& sl : ab.slices) {
      batch.push_back(
          PrefixDiskCopySlice{sl.section, sl.dst_byte_off, base_ptr + (sl.rel_off - base_off),
                              sl.len});
    }
    return batch_sink(batch.data(), batch.size());
  };

  // 3. Pipelined io_uring READ_FIXED / multi-thread prefetch across persistent registered aligned
  // staging slots (reused across blocks and restores; released cleanly BEFORE free in close()).
  if (!active_blocks.empty()) {
    std::vector<uint8_t> decomp_scratch;
    const size_t max_slots = (max_aligned_len > (64ULL << 20)) ? 2u : 4u;
    const size_t num_slots = std::min<size_t>(max_slots, active_blocks.size());

    std::unique_lock<std::mutex> ring_lk(restore_ring_mu_, std::try_to_lock);
    std::unique_ptr<RestoreStagingRing> local_ring;
    RestoreStagingRing* ring = nullptr;
    if (ring_lk.owns_lock()) {
      if (!restore_ring_) restore_ring_ = std::make_unique<RestoreStagingRing>();
      ring = restore_ring_.get();
    } else {
      local_ring = std::make_unique<RestoreStagingRing>();
      ring = local_ring.get();
    }
    if (!ring->ensure_slots(num_slots, static_cast<size_t>(max_aligned_len),
                            cfg_.register_staging_fn, cfg_.release_staging_fn)) {
      return fail_arg("SSD prefix cache staging alloc failed");
    }

    if (active_blocks.size() == 1u) {
      const auto& ab = active_blocks[0];
      const auto& b = chain[ab.chain_idx];
      RestoreStagingRing::Slot& slot_obj = *ring->slots[0];
      const auto tr0 = std::chrono::steady_clock::now();
      auto rr = read_and_verify_whole(fds[ab.chain_idx + 1], b.f, slot_obj.buf.p, ab.blk_begin,
                                      ab.blk_end, ab.aligned_start, ab.aligned_len,
                                      slot_obj.uring.is_ready() ? &slot_obj.uring : nullptr, 0u);
      const auto tr1 = std::chrono::steady_clock::now();
      read_ms += std::chrono::duration<double, std::milli>(tr1 - tr0).count();
      if (!rr.ok()) return fail_read(rr, b.f.path);
      bytes_read += ab.aligned_len;
      const auto ts0 = std::chrono::steady_clock::now();
      auto sr = deliver_block_batched(ab, b, slot_obj.buf.p, &decomp_scratch);
      sink_ms +=
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
      if (!sr.ok()) {
        if (sr.error() == ErrorCode::CHECKSUM_MISMATCH) return fail_corrupt(b.f.path, sr.message());
        close_all();
        return sr;
      }
    } else {
      ensure_restore_pool();
      struct PrefetchState {
        size_t assigned_idx = static_cast<size_t>(-1);
        bool ready = false;
        Result<void> status = Result<void>::Ok();
        uint64_t did_read = 0;
      };
      std::vector<PrefetchState> states(num_slots);

      std::mutex pipe_mu;
      std::condition_variable pipe_cv;
      std::atomic<bool> cancelled{false};
      size_t in_flight = 0;

      auto dispatch_block = [&](size_t idx) {
        {
          std::lock_guard<std::mutex> plk(pipe_mu);
          PrefetchState& st_slot = states[idx % num_slots];
          st_slot.assigned_idx = idx;
          st_slot.ready = false;
          st_slot.status = Result<void>::Ok();
          st_slot.did_read = 0;
          ++in_flight;
        }
        enqueue_restore_task([&, idx]() {
          Result<void> st = Result<void>::Ok();
          uint64_t rbytes = 0;
          if (!cancelled.load(std::memory_order_acquire)) {
            const auto& ab = active_blocks[idx];
            const auto& b = chain[ab.chain_idx];
            RestoreStagingRing::Slot& slot_obj = *ring->slots[idx % num_slots];
            st = read_and_verify_whole(fds[ab.chain_idx + 1], b.f, slot_obj.buf.p, ab.blk_begin,
                                       ab.blk_end, ab.aligned_start, ab.aligned_len,
                                       slot_obj.uring.is_ready() ? &slot_obj.uring : nullptr, 0u);
            if (st.ok()) rbytes = ab.aligned_len;
          }
          {
            std::lock_guard<std::mutex> plk(pipe_mu);
            PrefetchState& st_slot = states[idx % num_slots];
            st_slot.status = std::move(st);
            st_slot.did_read = rbytes;
            st_slot.ready = true;
            --in_flight;
          }
          pipe_cv.notify_all();
        });
      };

      auto drain_workers = [&]() {
        cancelled.store(true, std::memory_order_release);
        std::unique_lock<std::mutex> plk(pipe_mu);
        pipe_cv.wait(plk, [&] { return in_flight == 0u; });
      };

      for (size_t i = 0; i < num_slots; ++i) dispatch_block(i);

      for (size_t idx = 0; idx < active_blocks.size(); ++idx) {
        PrefetchState& st_slot = states[idx % num_slots];
        RestoreStagingRing::Slot& slot_obj = *ring->slots[idx % num_slots];
        Result<void> st = Result<void>::Ok();
        uint64_t rbytes = 0;
        const auto tw0 = std::chrono::steady_clock::now();
        {
          std::unique_lock<std::mutex> plk(pipe_mu);
          pipe_cv.wait(plk, [&] { return st_slot.assigned_idx == idx && st_slot.ready; });
          st = st_slot.status;
          rbytes = st_slot.did_read;
        }
        read_ms +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0)
                .count();
        bytes_read += rbytes;
        const auto& ab = active_blocks[idx];
        const auto& b = chain[ab.chain_idx];
        if (!st.ok()) {
          drain_workers();
          return fail_read(st, b.f.path);
        }

        const auto ts0 = std::chrono::steady_clock::now();
        auto sr = deliver_block_batched(ab, b, slot_obj.buf.p, &decomp_scratch);
        sink_ms +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0)
                .count();
        if (!sr.ok()) {
          drain_workers();
          if (sr.error() == ErrorCode::CHECKSUM_MISMATCH) {
            return fail_corrupt(b.f.path, sr.message());
          }
          close_all();
          return sr;  // device-side failure: files are fine, caller resets state
        }

        const size_t next_idx = idx + num_slots;
        if (next_idx < active_blocks.size()) {
          dispatch_block(next_idx);
        }
      }
      drain_workers();
    }
  }
  close_all();

  const double ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  std::vector<std::string> paths_to_touch;
  {
    std::lock_guard<std::mutex> lk(mu_);
    const int64_t now = now_file_ns();
    for (auto& c : ckpts_) {
      if (c.id == ck.id) {
        c.f.last_used_ns = now;
        if (c.f.last_disk_touch_ns == 0 || now < c.f.last_disk_touch_ns ||
            (now - c.f.last_disk_touch_ns) >= kTouchThrottleNs) {
          c.f.last_disk_touch_ns = now;
          paths_to_touch.push_back(c.f.path);
        }
      }
    }
    for (auto& b : blocks_) {
      if (std::find(ck.refs.begin(), ck.refs.end(), b.id) != ck.refs.end()) {
        b.f.last_used_ns = now;
        if (b.f.last_disk_touch_ns == 0 || now < b.f.last_disk_touch_ns ||
            (now - b.f.last_disk_touch_ns) >= kTouchThrottleNs) {
          b.f.last_disk_touch_ns = now;
          paths_to_touch.push_back(b.f.path);
        }
      }
    }
    ++stats_.hits;
    stats_.restored_bytes_total += bytes_read;
    stats_.last_restore_bytes = bytes_read;
    stats_.last_restore_ms = ms;
    stats_.last_restore_read_ms = read_ms;
    stats_.last_restore_sink_ms = sink_ms;
  }
  for (const auto& p : paths_to_touch) touch_file(p);
  snapshot_out = std::move(snap);
  return Result<void>::Ok();
}

Result<void> PrefixDiskCache::write(PrefixDiskWriteJob job) {
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (!open_) return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "SSD prefix cache closed");
  }
  std::lock_guard<std::mutex> wlk(write_mu_);
  return write_locked_io(job);
}

Result<void> PrefixDiskCache::write_locked_io(PrefixDiskWriteJob& job) {
  return write_locked_io_from(job, nullptr, nullptr);
}

Result<void> PrefixDiskCache::write_locked_io_from(PrefixDiskWriteJob& job, const void* reader_v,
                                                   PrefixDiskStreamResult* res) {
  const auto* reader = static_cast<const BlockReader*>(reader_v);
  const auto t0 = std::chrono::steady_clock::now();
  if (job.tokens.empty() || job.tokens.size() > kMaxTokens || job.sections.size() > kMaxSections ||
      job.snapshots.empty() || job.snapshots.size() > kMaxSnapshots) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "SSD prefix cache: invalid job shape");
  }
  uint64_t data_bytes = 0;
  for (const auto& s : job.sections) {
    uint64_t n = 0;
    if (!mul_ok(s.row_bytes, s.rows, &n) || !add_ok(data_bytes, n, &data_bytes)) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "SSD prefix cache: section overflow");
    }
  }
  if (reader == nullptr && data_bytes != job.section_data.size()) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "SSD prefix cache: section data size");
  }
  if (!spans_well_formed(job.spans)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "SSD prefix cache: malformed spans");
  }
  uint32_t prev = 0;
  for (const auto& sn : job.snapshots) {
    if (sn.pos == 0u || sn.pos <= prev || sn.pos > job.tokens.size() ||
        sn.meta.size() > kMaxMetaPerSnapshot || pos_inside_span(job.spans, sn.pos)) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "SSD prefix cache: bad snapshot pos");
    }
    prev = sn.pos;
  }
  std::vector<BlockPlan> plan;
  const uint32_t BT = cfg_.block_tokens;
  // Only blocks a snapshot depends on are kept (blocks past the deepest snapshot are not needed).
  const size_t blocks_needed = (job.snapshots.back().pos + BT - 1u) / BT;
  if (!plan_blocks(job, cfg_.block_tokens, model_key_hash_, cfg_.model_key.size(), &plan, reader,
                   blocks_needed)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "SSD prefix cache: bad section geometry");
  }
  plan.resize(blocks_needed);
  if (reader != nullptr && reader->known) {
    // A vouched id whose block is gone (evicted since) cannot be trusted blindly: re-plan reading
    // the bytes for it. Happens only after an eviction race; correctness over speed.
    std::lock_guard<std::mutex> lk(mu_);
    for (size_t k = 0; k < plan.size(); ++k) {
      if (reader->known(k) == 0u) continue;
      const BlockPlan& bp = plan[k];
      const bool present = std::any_of(blocks_.begin(), blocks_.end(), [&](const Block& b) {
        return b.id == bp.id && b.parent == bp.parent && b.token_start == bp.start &&
               b.tokens.size() == bp.n &&
               std::equal(b.tokens.begin(), b.tokens.end(), job.tokens.begin() + bp.start) &&
               arcjet::vision::same_span_query(
                   b.vision, vision::sub_span_query(job.tokens.data() + bp.start, bp.n, bp.start,
                                                    job.spans.data(), job.spans.size(),
                                                    cfg_.untrusted_token_ids.data(),
                                                    cfg_.untrusted_token_ids.size()));
      });
      if (!present) return Result<void>::Err(ErrorCode::UNSUPPORTED, kVouchedBlockMissing);
    }
  }

  // ---- Pre-encode new checkpoint snapshots (if ARCJET_KV_CACHE_COMPRESS=1 & < 0.92 * raw_size)
  // outside mu_ so exact on-disk byte sizes feed cap/free-space enforcement.
  struct EncodedSnapshot {
    uint32_t codec = kPrefixDiskCodecRaw;
    std::vector<uint8_t> compressed;
    const uint8_t* ptr = nullptr;
    uint64_t stored_bytes = 0;
  };
  std::vector<bool> block_new(plan.size(), false), ckpt_new(job.snapshots.size(), false);
  std::vector<uint64_t> ckpt_ids(job.snapshots.size());
  std::vector<EncodedSnapshot> enc_snaps(job.snapshots.size());
  const bool compress_on = kv_cache_compress_enabled();
  {
    std::vector<bool> already_have(job.snapshots.size(), false);
    {
      std::lock_guard<std::mutex> lk(mu_);
      for (size_t i = 0; i < job.snapshots.size(); ++i) {
        const std::vector<vision::KeySpan> cspans = spans_before(job.spans, job.snapshots[i].pos);
        ckpt_ids[i] = ckpt_id_for(job.tokens.data(), job.snapshots[i].pos, model_key_hash_,
                                  cspans.data(), cspans.size());
        already_have[i] = std::any_of(ckpts_.begin(), ckpts_.end(),
                                      [&](const Checkpoint& c) { return c.id == ckpt_ids[i]; });
      }
    }
    for (size_t i = 0; i < job.snapshots.size(); ++i) {
      const auto& sn = job.snapshots[i];
      EncodedSnapshot& es = enc_snaps[i];
      if (!already_have[i] && compress_on &&
          try_compress_snapshot_blob(sn.blob.data(), sn.blob.size(), &es.compressed)) {
        es.codec = kPrefixDiskCodecByteShuffleLz;
        es.ptr = es.compressed.data();
        es.stored_bytes = es.compressed.size();
      } else {
        es.codec = kPrefixDiskCodecRaw;
        es.ptr = sn.blob.data();
        es.stored_bytes = sn.blob.size();
      }
    }
  }

  // ---- Decide what is new, enforce cap + free-space floor, evict LRU.
  std::vector<uint64_t> protect;
  {
    std::lock_guard<std::mutex> lk(mu_);
    uint64_t new_bytes = 0;
    const int64_t now = now_file_ns();
    for (size_t k = 0; k < plan.size(); ++k) {
      protect.push_back(plan[k].id);
      auto it = std::find_if(blocks_.begin(), blocks_.end(),
                             [&](const Block& b) { return b.id == plan[k].id; });
      if (it == blocks_.end()) {
        block_new[k] = true;
        new_bytes += plan[k].file_bytes;
      } else {
        it->f.last_used_ns = now;
        touch_file_throttled(it->f.path, &it->f.last_disk_touch_ns, now);
      }
    }
    for (size_t i = 0; i < job.snapshots.size(); ++i) {
      const auto& sn = job.snapshots[i];
      auto it = std::find_if(ckpts_.begin(), ckpts_.end(),
                             [&](const Checkpoint& c) { return c.id == ckpt_ids[i]; });
      if (it == ckpts_.end()) {
        ckpt_new[i] = true;
        new_bytes += ckpt_file_bytes(
            cfg_.model_key.size(), sn.pos, (sn.pos + BT - 1u) / BT, sn.meta.size(),
            static_cast<size_t>(enc_snaps[i].stored_bytes),
            spans_before(job.spans, sn.pos).size() * kSpanRecBytes);
      } else {
        it->f.last_used_ns = now;
        touch_file_throttled(it->f.path, &it->f.last_disk_touch_ns, now);
      }
    }
    if (new_bytes > cfg_.cap_bytes) {
      ++stats_.writes_refused_cap;
      return Result<void>::Err(ErrorCode::OUT_OF_MEMORY, "SSD prefix cache: entry larger than cap");
    }
    // Ticket 47 deadlock fix: evict foreign_ and oldest non-protected LRU entries FIRST while
    // re-checking free_bytes(), before ever refusing with writes_refused_free_space!
    while (true) {
      const bool over_cap = (total_bytes_locked() + new_bytes > cfg_.cap_bytes);
      const uint64_t free_b = free_bytes();
      const bool under_free =
          (new_bytes > 0u && (free_b < new_bytes || free_b - new_bytes < cfg_.min_free_bytes));
      if (!over_cap && !under_free) break;
      if (!evict_one_locked(protect, ckpt_ids)) break;
    }
    const uint64_t final_free_b = free_bytes();
    if (new_bytes > 0u &&
        (final_free_b < new_bytes || final_free_b - new_bytes < cfg_.min_free_bytes)) {
      ++stats_.writes_refused_free_space;
      return Result<void>::Err(ErrorCode::OUT_OF_MEMORY,
                               "SSD prefix cache: write would leave volume under free-space floor");
    }
    if (total_bytes_locked() + new_bytes > cfg_.cap_bytes) {
      ++stats_.writes_refused_cap;
      return Result<void>::Err(ErrorCode::OUT_OF_MEMORY, "SSD prefix cache: entry larger than cap");
    }
  }

  auto io_error = [&](const std::string& what) -> Result<void> {
    std::lock_guard<std::mutex> lk(mu_);
    ++stats_.write_errors;
    return Result<void>::Err(ErrorCode::IO_ERROR, "SSD prefix cache write failed: " + what);
  };
  uint64_t written = 0;
  bool dir_sync_failed = false;
  uint64_t dir_sync_failures = 0;
  const int64_t created = now_file_ns();
  // Pause (bounded at 30 s per wait) while any restore is reading from the SSD.
  const std::function<void()> yield = [this] {
    for (int i = 0; i < 30000 && restores_active_.load(std::memory_order_acquire) > 0; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  };
  // ---- New blocks (in chain order, so a crash never leaves a checkpoint without its chain).
  for (size_t k = 0; k < plan.size(); ++k) {
    const auto& bp = plan[k];
    if (!block_new[k]) {
      std::lock_guard<std::mutex> lk(mu_);
      ++stats_.blocks_deduped;
      if (res) ++res->blocks_deduped;
      continue;
    }
    std::vector<uint8_t> var;
    append_key_and_tokens(var, cfg_.model_key, job.tokens.data() + bp.start, bp.n);
    append_pod<uint64_t>(var, bp.payload_digest);
    std::vector<Piece> pieces;
    std::vector<KvBlockSectionMeta> kv_metas;
    kv_metas.reserve(job.sections.size());
    for (size_t s = 0; s < job.sections.size(); ++s) {
      append_pod<uint64_t>(var, job.sections[s].row_bytes);
      append_pod<uint64_t>(var, job.sections[s].tokens_per_row);
      append_pod<uint64_t>(var, bp.row_start[s]);
      append_pod<uint64_t>(var, bp.rows[s]);
      append_pod<uint64_t>(var, bp.pay_off[s]);
      const uint64_t len = bp.rows[s] * job.sections[s].row_bytes;
      const uint8_t* src = nullptr;
      if (reader != nullptr) {
        src = len ? reader->bytes(k, s, bp.data_off[s], len) : nullptr;
        if (len && src == nullptr) return io_error("streamed block fetch failed");
      } else {
        src = job.section_data.data() + bp.data_off[s];
      }
      pieces.push_back({bp.pay_off[s], src, len});
      kv_metas.push_back(KvBlockSectionMeta{bp.pay_off[s], len,
                                            static_cast<uint32_t>(job.sections[s].row_bytes),
                                            job.sections[s].is_fp16_plane});
    }
    const std::vector<vision::KeySpan> bspans = spans_touching(job.spans, bp.start, bp.n);
    append_spans(var, bspans);
    uint32_t blk_codec = kPrefixDiskCodecRaw;
    uint64_t blk_stored_bytes = 0u;
    uint64_t blk_pay_bytes = bp.payload_bytes;
    std::vector<uint8_t> compressed_blk;
    const bool any_fp16 = std::any_of(job.sections.begin(), job.sections.end(),
                                      [](const PrefixDiskSection& s) { return s.is_fp16_plane; });
    const bool blk_compress_on =
        compress_on && kv_block_compress_enabled(cfg_.compress_kv_blocks || any_fp16);
    if (blk_compress_on && bp.payload_bytes >= 64u && bp.payload_bytes <= kMaxCheckpointBlobBytes) {
      std::vector<uint8_t> raw_blk(static_cast<size_t>(bp.payload_bytes), 0u);
      for (const auto& pc : pieces) {
        if (pc.len > 0u && pc.ptr != nullptr) {
          std::memcpy(raw_blk.data() + pc.off, pc.ptr, static_cast<size_t>(pc.len));
        }
      }
      if (try_compress_kv_block(raw_blk.data(), raw_blk.size(), kv_metas, &compressed_blk)) {
        blk_codec = kPrefixDiskCodecKvPlanarLz4;
        blk_stored_bytes = compressed_blk.size();
        blk_pay_bytes = align_up(std::max<uint64_t>(blk_stored_bytes, 1u), kAlign);
        pieces.clear();
        pieces.push_back({0u, compressed_blk.data(), blk_stored_bytes});
      }
    }
    auto fixed = make_fixed(kKindBlock, model_key_hash_, static_cast<uint32_t>(cfg_.model_key.size()),
                            bp.id, bp.parent, bp.start, bp.n,
                            static_cast<uint32_t>(job.sections.size()), 0u, created, blk_codec,
                            blk_stored_bytes, bp.payload_bytes,
                            static_cast<uint32_t>(bspans.size()));
    const std::string path = path_for('b', bp.id);
    std::vector<uint32_t> crcs;
    const std::string err =
        write_container(cfg_.dir, path, std::move(fixed), var, pieces, blk_pay_bytes, &crcs, yield,
                        &dir_sync_failed);
    if (!err.empty()) return io_error(err);
    const uint64_t actual_hdr_bytes = header_bytes_for(var.size(), blk_pay_bytes);
    const uint64_t actual_file_bytes = actual_hdr_bytes + blk_pay_bytes;
    Block b{};
    b.id = bp.id;
    b.parent = bp.parent;
    b.token_start = bp.start;
    b.tokens.assign(job.tokens.begin() + bp.start, job.tokens.begin() + bp.start + bp.n);
    b.vision = vision::sub_span_query(job.tokens.data() + bp.start, bp.n, bp.start,
                                      job.spans.data(), job.spans.size(),
                                      cfg_.untrusted_token_ids.data(),
                                      cfg_.untrusted_token_ids.size());
    for (size_t s = 0; s < job.sections.size(); ++s) {
      b.sections.push_back({job.sections[s].row_bytes, job.sections[s].tokens_per_row,
                            bp.row_start[s], bp.rows[s], bp.pay_off[s]});
    }
    b.codec = blk_codec;
    b.stored_bytes = blk_stored_bytes;
    b.raw_payload_bytes = bp.payload_bytes;
    b.f.path = path;
    b.f.alloc_bytes = actual_file_bytes;
    b.f.last_used_ns = file_time_ns(path);
    b.f.last_disk_touch_ns = 0;
    b.f.payload_offset = actual_hdr_bytes;
    b.f.payload_bytes = blk_pay_bytes;
    b.f.crcs = std::move(crcs);
    written += actual_file_bytes;
    dir_sync_failures += dir_sync_failed ? 1u : 0u;
    std::lock_guard<std::mutex> lk(mu_);
    blocks_.push_back(std::move(b));
    ++stats_.blocks_written;
    if (res) ++res->blocks_written;
  }
  if (res) {
    res->block_ids.clear();
    for (const auto& bp : plan) res->block_ids.push_back(bp.id);
  }
  // ---- New checkpoints.
  for (size_t i = 0; i < job.snapshots.size(); ++i) {
    const auto& sn = job.snapshots[i];
    if (!ckpt_new[i]) {
      std::lock_guard<std::mutex> lk(mu_);
      ++stats_.checkpoints_deduped;
      continue;
    }
    const size_t n_refs = (sn.pos + BT - 1u) / BT;
    std::vector<uint64_t> refs;
    for (size_t k = 0; k < n_refs; ++k) refs.push_back(plan[k].id);
    std::vector<uint8_t> var;
    append_key_and_tokens(var, cfg_.model_key, job.tokens.data(), sn.pos);
    for (uint64_t r : refs) append_pod<uint64_t>(var, r);
    for (uint32_t m : sn.meta) append_pod<uint32_t>(var, m);
    const std::vector<vision::KeySpan> cspans = spans_before(job.spans, sn.pos);
    append_spans(var, cspans);
    const EncodedSnapshot& es = enc_snaps[i];
    const uint64_t pay = align_up(std::max<uint64_t>(es.stored_bytes, 1u), kAlign);
    std::vector<Piece> pieces{{0u, es.ptr, es.stored_bytes}};
    auto fixed = make_fixed(kKindCheckpoint, model_key_hash_,
                            static_cast<uint32_t>(cfg_.model_key.size()), ckpt_ids[i],
                            static_cast<uint64_t>(sn.blob.size()), 0u,
                            sn.pos, static_cast<uint32_t>(refs.size()),
                            static_cast<uint32_t>(sn.meta.size()), created, es.codec,
                            es.stored_bytes, 0u, static_cast<uint32_t>(cspans.size()));
    const std::string path = path_for('c', ckpt_ids[i]);
    std::vector<uint32_t> crcs;
    const std::string err = write_container(cfg_.dir, path, std::move(fixed), var, pieces, pay, &crcs, yield,
                        &dir_sync_failed);
    if (!err.empty()) return io_error(err);
    Checkpoint c{};
    c.id = ckpt_ids[i];
    c.pos = sn.pos;
    c.tokens.assign(job.tokens.begin(), job.tokens.begin() + sn.pos);
    c.vision = vision::make_span_query(job.tokens.data(), sn.pos, cspans,
                                       cfg_.untrusted_token_ids.data(),
                                       cfg_.untrusted_token_ids.size());
    c.refs = std::move(refs);
    c.meta = sn.meta;
    const uint64_t fbytes =
        ckpt_file_bytes(cfg_.model_key.size(), sn.pos, c.refs.size(), sn.meta.size(),
                        static_cast<size_t>(es.stored_bytes), cspans.size() * kSpanRecBytes);
    c.f.path = path;
    c.f.alloc_bytes = fbytes;
    c.f.last_used_ns = file_time_ns(path);
    c.f.payload_offset = fbytes - pay;
    c.f.payload_bytes = pay;
    c.f.crcs = std::move(crcs);
    c.blob_bytes = sn.blob.size();
    c.stored_bytes = es.stored_bytes;
    c.codec = es.codec;
    written += fbytes;
    dir_sync_failures += dir_sync_failed ? 1u : 0u;
    std::lock_guard<std::mutex> lk(mu_);
    ckpts_.push_back(std::move(c));
    ++stats_.checkpoints_written;
  }
  const double ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  std::lock_guard<std::mutex> lk(mu_);
  ++stats_.writes;
  stats_.write_errors += dir_sync_failures;
  stats_.write_bytes += written;
  stats_.last_write_ms = ms;
  // Blocks no checkpoint references can never be restored (an earlier job whose checkpoint write
  // failed, or whose checkpoint was evicted). Reclaim them now so they cannot accumulate against
  // the cap; every block this job planned is in `protect` and every stored checkpoint is
  // consulted, so nothing restorable is removed.
  for (uint64_t bid : protect) preempted_block_ids_.erase(bid);
  gc_orphan_blocks_locked(protect);
  return Result<void>::Ok();
}

Result<void> PrefixDiskCache::write_streamed(PrefixDiskWriteJob job, const PrefixDiskFetch& fetch,
                                             const std::vector<uint64_t>& known_block_ids,
                                             PrefixDiskStreamResult* result) {
  return write_streamed(std::move(job), fetch, known_block_ids, result, PrefixDiskAbortFn{});
}

Result<void> PrefixDiskCache::write_streamed(PrefixDiskWriteJob job, const PrefixDiskFetch& fetch,
                                             const std::vector<uint64_t>& known_block_ids,
                                             PrefixDiskStreamResult* result,
                                             const PrefixDiskAbortFn& should_abort) {
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (!open_) return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "SSD prefix cache closed");
  }
  if (!job.section_data.empty()) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "write_streamed: section_data must be empty");
  }
  PrefixDiskStreamResult local;
  PrefixDiskStreamResult* res = result ? result : &local;
  *res = PrefixDiskStreamResult{};

  std::lock_guard<std::mutex> wlk(write_mu_);
  const auto t0 = std::chrono::steady_clock::now();

  if (job.tokens.empty() || job.tokens.size() > kMaxTokens || job.sections.size() > kMaxSections ||
      job.snapshots.empty() || job.snapshots.size() > kMaxSnapshots) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "SSD prefix cache: invalid job shape");
  }
  const uint64_t P = job.tokens.size();
  const uint32_t BT = cfg_.block_tokens;
  uint64_t data_bytes = 0;
  std::vector<uint64_t> sec_base(job.sections.size(), 0u);
  for (size_t s = 0; s < job.sections.size(); ++s) {
    const auto& sec = job.sections[s];
    if (sec.tokens_per_row == 0u || BT % sec.tokens_per_row != 0u ||
        sec.rows != (P + sec.tokens_per_row - 1u) / sec.tokens_per_row) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "SSD prefix cache: bad section geometry");
    }
    sec_base[s] = data_bytes;
    uint64_t n = 0;
    if (!mul_ok(sec.row_bytes, sec.rows, &n) || !add_ok(data_bytes, n, &data_bytes)) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "SSD prefix cache: section overflow");
    }
  }
  if (!spans_well_formed(job.spans)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "SSD prefix cache: malformed spans");
  }
  uint32_t prev = 0;
  for (const auto& sn : job.snapshots) {
    if (sn.pos == 0u || sn.pos <= prev || sn.pos > P || sn.meta.size() > kMaxMetaPerSnapshot ||
        pos_inside_span(job.spans, sn.pos)) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "SSD prefix cache: bad snapshot pos");
    }
    prev = sn.pos;
  }

  // Build geometry-only block plans (zero GPU/fetch I/O upfront).
  const size_t blocks_needed = (job.snapshots.back().pos + BT - 1u) / BT;
  std::vector<BlockPlan> plan;
  plan.reserve(blocks_needed);
  for (size_t k = 0; k < blocks_needed; ++k) {
    const uint64_t a = static_cast<uint64_t>(k) * BT;
    BlockPlan bp{};
    bp.start = static_cast<uint32_t>(a);
    bp.n = static_cast<uint32_t>(std::min<uint64_t>(BT, P - a));
    const uint64_t b = a + bp.n;
    uint64_t pay = 0;
    for (size_t s = 0; s < job.sections.size(); ++s) {
      const auto& sec = job.sections[s];
      const uint64_t r0 = a / sec.tokens_per_row;
      const uint64_t r1 =
          std::min<uint64_t>((b + sec.tokens_per_row - 1u) / sec.tokens_per_row, sec.rows);
      bp.row_start.push_back(r0);
      bp.rows.push_back(r1 - r0);
      bp.data_off.push_back(sec_base[s] + r0 * sec.row_bytes);
      pay = align_up(pay, kAlign);
      bp.pay_off.push_back(pay);
      pay += (r1 - r0) * sec.row_bytes;
    }
    bp.payload_bytes = align_up(std::max<uint64_t>(pay, 1u), kAlign);
    const uint64_t var =
        var_bytes_for(cfg_.model_key.size(), bp.n, 8u + job.sections.size() * kSectionRecBytes, 0,
                      spans_touching(job.spans, bp.start, bp.n).size() * kSpanRecBytes);
    bp.file_bytes = header_bytes_for(var, bp.payload_bytes) + bp.payload_bytes;
    plan.push_back(std::move(bp));
  }

  // Validate vouched block chain upfront under mu_; if any vouched block was evicted, discard
  // vouched hints and hash from bytes in a single pass.
  bool use_known = !known_block_ids.empty();
  if (use_known) {
    std::lock_guard<std::mutex> lk(mu_);
    uint64_t exp_parent = 0u;
    for (size_t k = 0; k < plan.size() && k < known_block_ids.size(); ++k) {
      if ((static_cast<uint64_t>(k) + 1u) * BT > P || known_block_ids[k] == 0u) break;
      const uint64_t kid = known_block_ids[k];
      const auto& bp = plan[k];
      const bool present = std::any_of(blocks_.begin(), blocks_.end(), [&](const Block& b) {
        return b.id == kid && b.parent == exp_parent && b.token_start == bp.start &&
               b.tokens.size() == bp.n && b.sections.size() == job.sections.size() &&
               std::equal(b.tokens.begin(), b.tokens.end(), job.tokens.begin() + bp.start) &&
               arcjet::vision::same_span_query(
                   b.vision, vision::sub_span_query(job.tokens.data() + bp.start, bp.n, bp.start,
                                                    job.spans.data(), job.spans.size(),
                                                    cfg_.untrusted_token_ids.data(),
                                                    cfg_.untrusted_token_ids.size()));
      });
      if (!present) {
        use_known = false;
        break;
      }
      exp_parent = kid;
    }
  }

  uint64_t new_bytes_committed = 0u;
  uint64_t evicted_bytes_reclaimed = 0u;
  const uint64_t initial_free_b = free_bytes();

  auto evict_until_fits_locked = [&](uint64_t need_bytes, const std::vector<uint64_t>& prot,
                                     const std::vector<uint64_t>& prot_ckpts) -> Result<void> {
    if (need_bytes > cfg_.cap_bytes) {
      ++stats_.writes_refused_cap;
      return Result<void>::Err(ErrorCode::OUT_OF_MEMORY, "SSD prefix cache: entry larger than cap");
    }
    auto current_free_b = [&]() -> uint64_t {
      const uint64_t probed_free = free_bytes();
      const uint64_t tracked_free =
          (initial_free_b + evicted_bytes_reclaimed >= new_bytes_committed)
              ? (initial_free_b + evicted_bytes_reclaimed - new_bytes_committed)
              : 0ULL;
      return std::min<uint64_t>(probed_free, tracked_free);
    };
    // Ticket 47 deadlock fix: evict foreign_ and oldest non-protected LRU entries FIRST while
    // re-checking free_bytes(), before ever refusing with writes_refused_free_space!
    while (true) {
      const bool over_cap = (total_bytes_locked() + need_bytes > cfg_.cap_bytes);
      const uint64_t free_b = current_free_b();
      const bool under_free =
          (need_bytes > 0u && (free_b < need_bytes || free_b - need_bytes < cfg_.min_free_bytes));
      if (!over_cap && !under_free) break;
      uint64_t reclaimed = 0u;
      if (!evict_one_locked(prot, prot_ckpts, &reclaimed)) break;
      evicted_bytes_reclaimed += reclaimed;
    }
    const uint64_t final_free_b = current_free_b();
    if (need_bytes > 0u &&
        (final_free_b < need_bytes || final_free_b - need_bytes < cfg_.min_free_bytes)) {
      ++stats_.writes_refused_free_space;
      return Result<void>::Err(
          ErrorCode::OUT_OF_MEMORY,
          "SSD prefix cache: write would leave volume under free-space floor");
    }
    if (total_bytes_locked() + need_bytes > cfg_.cap_bytes) {
      ++stats_.writes_refused_cap;
      return Result<void>::Err(ErrorCode::OUT_OF_MEMORY, "SSD prefix cache: entry larger than cap");
    }
    return Result<void>::Ok();
  };

  struct NonAbortFailureOrphanGuard {
    PrefixDiskCache* self = nullptr;
    bool armed = true;
    ~NonAbortFailureOrphanGuard() {
      if (armed && self != nullptr) {
        std::lock_guard<std::mutex> lk(self->mu_);
        self->gc_orphan_blocks_locked({});
      }
    }
  } orphan_guard{this, true};

  auto io_error = [&](const std::string& what) -> Result<void> {
    std::lock_guard<std::mutex> lk(mu_);
    ++stats_.write_errors;
    return Result<void>::Err(ErrorCode::IO_ERROR, "SSD prefix cache write failed: " + what);
  };

  auto mark_aborted = [&]() -> Result<void> {
    orphan_guard.armed = false;  // Keep committed partial blocks alive for resumed capture!
    res->aborted = true;
    std::lock_guard<std::mutex> lk(mu_);
    for (uint64_t bid : res->block_ids) {
      preempted_block_ids_.insert(bid);
    }
    return Result<void>::Err(ErrorCode::UNAVAILABLE,
                             "SSD prefix cache: streamed write preempted");
  };

  const std::function<void()> yield = [this] {
    for (int i = 0; i < 30000 && restores_active_.load(std::memory_order_acquire) > 0; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  };

  // Staging buffer holding at most ONE block (all sections) on host at a time.
  std::vector<uint8_t> staging;
  std::vector<uint64_t> staged_off;
  auto stage = [&](size_t k) -> Result<void> {
    const BlockPlan& bp = plan[k];
    uint64_t total = 0;
    staged_off.assign(job.sections.size(), 0u);
    for (size_t s = 0; s < job.sections.size(); ++s) {
      staged_off[s] = total;
      total += bp.rows[s] * job.sections[s].row_bytes;
    }
    if (staging.size() < total) staging.resize(static_cast<size_t>(total));
    res->peak_staging_bytes = std::max<uint64_t>(res->peak_staging_bytes, staging.size());
    for (size_t s = 0; s < job.sections.size(); ++s) {
      if (bp.rows[s] == 0u) continue;
      auto fr = fetch(static_cast<uint32_t>(s), bp.row_start[s], bp.rows[s],
                      staging.data() + staged_off[s]);
      if (!fr.ok()) return fr;
      res->fetched_bytes += bp.rows[s] * job.sections[s].row_bytes;
    }
    ++res->blocks_fetched;
    return Result<void>::Ok();
  };

  std::vector<uint64_t> ckpt_ids(job.snapshots.size());
  for (size_t i = 0; i < job.snapshots.size(); ++i) {
    const std::vector<vision::KeySpan> cspans = spans_before(job.spans, job.snapshots[i].pos);
    ckpt_ids[i] = ckpt_id_for(job.tokens.data(), job.snapshots[i].pos, model_key_hash_,
                              cspans.data(), cspans.size());
  }

  std::vector<uint64_t> protect;
  protect.reserve(plan.size());
  uint64_t parent = 0u;
  uint64_t written = 0u;
  bool dir_sync_failed = false;
  uint64_t dir_sync_failures = 0u;
  const int64_t created = now_file_ns();

  // ---- Single-pass block-by-block streaming with between-block preemption.
  for (size_t k = 0; k < plan.size(); ++k) {
    if (should_abort && should_abort()) return mark_aborted();

    BlockPlan& bp = plan[k];
    bp.parent = parent;

    const uint64_t vouched_id =
        (use_known && k < known_block_ids.size() && (static_cast<uint64_t>(k) + 1u) * BT <= P)
            ? known_block_ids[k]
            : 0u;
    if (vouched_id != 0u) {
      bool still_present = false;
      {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = std::find_if(blocks_.begin(), blocks_.end(), [&](const Block& b) {
          return b.id == vouched_id && b.parent == parent && b.token_start == bp.start &&
                 b.tokens.size() == bp.n &&
                 arcjet::vision::same_span_query(
                     b.vision, vision::sub_span_query(job.tokens.data() + bp.start, bp.n, bp.start,
                                                      job.spans.data(), job.spans.size(),
                                                      cfg_.untrusted_token_ids.data(),
                                                      cfg_.untrusted_token_ids.size()));
        });
        if (it != blocks_.end()) {
          const int64_t now_t = now_file_ns();
          it->f.last_used_ns = now_t;
          touch_file_throttled(it->f.path, &it->f.last_disk_touch_ns, now_t);
          ++stats_.blocks_deduped;
          ++res->blocks_deduped;
          still_present = true;
        }
      }
      if (still_present) {
        bp.id = vouched_id;
        protect.push_back(bp.id);
        res->block_ids.push_back(bp.id);
        parent = bp.id;
        continue;
      }
    }

    auto sr = stage(k);
    if (!sr.ok()) return sr;

    uint64_t digest = 0x9E3779B97F4A7C15ULL;
    for (size_t s = 0; s < job.sections.size(); ++s) {
      const uint64_t len = bp.rows[s] * job.sections[s].row_bytes;
      const uint8_t* src = staging.data() + staged_off[s];
      const uint32_t crc = len ? crc32c(src, static_cast<size_t>(len)) : 0u;
      digest = fnv1a64(&crc, sizeof(crc), digest);
      digest = fnv1a64(&bp.row_start[s], sizeof(uint64_t), digest);
      digest = fnv1a64(&bp.rows[s], sizeof(uint64_t), digest);
    }
    bp.payload_digest = digest;
    const std::vector<vision::KeySpan> bspans_id = spans_touching(job.spans, bp.start, bp.n);
    bp.id = block_id_for(parent, job.tokens.data() + bp.start, bp.n, model_key_hash_, digest,
                         bspans_id.data(), bspans_id.size());

    bool already_on_disk = false;
    {
      std::lock_guard<std::mutex> lk(mu_);
      protect.push_back(bp.id);
      auto it = std::find_if(blocks_.begin(), blocks_.end(),
                             [&](const Block& b) { return b.id == bp.id; });
      if (it != blocks_.end()) {
        const int64_t now_t = now_file_ns();
        it->f.last_used_ns = now_t;
        touch_file_throttled(it->f.path, &it->f.last_disk_touch_ns, now_t);
        ++stats_.blocks_deduped;
        ++res->blocks_deduped;
        already_on_disk = true;
      } else {
        if (new_bytes_committed + bp.file_bytes > cfg_.cap_bytes) {
          ++stats_.writes_refused_cap;
          return Result<void>::Err(ErrorCode::OUT_OF_MEMORY,
                                   "SSD prefix cache: entry larger than cap");
        }
        auto er = evict_until_fits_locked(bp.file_bytes, protect, ckpt_ids);
        if (!er.ok()) return er;
      }
    }

    if (!already_on_disk) {
      std::vector<uint8_t> var;
      append_key_and_tokens(var, cfg_.model_key, job.tokens.data() + bp.start, bp.n);
      append_pod<uint64_t>(var, bp.payload_digest);
      std::vector<Piece> pieces;
      std::vector<KvBlockSectionMeta> kv_metas;
      kv_metas.reserve(job.sections.size());
      for (size_t s = 0; s < job.sections.size(); ++s) {
        append_pod<uint64_t>(var, job.sections[s].row_bytes);
        append_pod<uint64_t>(var, job.sections[s].tokens_per_row);
        append_pod<uint64_t>(var, bp.row_start[s]);
        append_pod<uint64_t>(var, bp.rows[s]);
        append_pod<uint64_t>(var, bp.pay_off[s]);
        const uint64_t len = bp.rows[s] * job.sections[s].row_bytes;
        pieces.push_back({bp.pay_off[s], staging.data() + staged_off[s], len});
        kv_metas.push_back(KvBlockSectionMeta{bp.pay_off[s], len,
                                              static_cast<uint32_t>(job.sections[s].row_bytes),
                                              job.sections[s].is_fp16_plane});
      }
      const std::vector<vision::KeySpan> bspans = spans_touching(job.spans, bp.start, bp.n);
      append_spans(var, bspans);
      uint32_t blk_codec = kPrefixDiskCodecRaw;
      uint64_t blk_stored_bytes = 0u;
      uint64_t blk_pay_bytes = bp.payload_bytes;
      std::vector<uint8_t> compressed_blk;
      const bool any_fp16 = std::any_of(job.sections.begin(), job.sections.end(),
                                        [](const PrefixDiskSection& s) { return s.is_fp16_plane; });
      const bool blk_compress_on =
          kv_cache_compress_enabled() &&
          kv_block_compress_enabled(cfg_.compress_kv_blocks || any_fp16);
      if (blk_compress_on && bp.payload_bytes >= 64u && bp.payload_bytes <= kMaxCheckpointBlobBytes) {
        std::vector<uint8_t> raw_blk(static_cast<size_t>(bp.payload_bytes), 0u);
        for (const auto& pc : pieces) {
          if (pc.len > 0u && pc.ptr != nullptr) {
            std::memcpy(raw_blk.data() + pc.off, pc.ptr, static_cast<size_t>(pc.len));
          }
        }
        if (try_compress_kv_block(raw_blk.data(), raw_blk.size(), kv_metas, &compressed_blk)) {
          blk_codec = kPrefixDiskCodecKvPlanarLz4;
          blk_stored_bytes = compressed_blk.size();
          blk_pay_bytes = align_up(std::max<uint64_t>(blk_stored_bytes, 1u), kAlign);
          pieces.clear();
          pieces.push_back({0u, compressed_blk.data(), blk_stored_bytes});
        }
      }
      auto fixed =
          make_fixed(kKindBlock, model_key_hash_, static_cast<uint32_t>(cfg_.model_key.size()),
                     bp.id, bp.parent, bp.start, bp.n,
                     static_cast<uint32_t>(job.sections.size()), 0u, created, blk_codec,
                     blk_stored_bytes, bp.payload_bytes, static_cast<uint32_t>(bspans.size()));
      const std::string path = path_for('b', bp.id);
      std::vector<uint32_t> crcs;
      const std::string err = write_container(cfg_.dir, path, std::move(fixed), var, pieces,
                                              blk_pay_bytes, &crcs, yield, &dir_sync_failed);
      if (!err.empty()) return io_error(err);

      const uint64_t actual_hdr_bytes = header_bytes_for(var.size(), blk_pay_bytes);
      const uint64_t actual_file_bytes = actual_hdr_bytes + blk_pay_bytes;
      Block b{};
      b.id = bp.id;
      b.parent = bp.parent;
      b.token_start = bp.start;
      b.tokens.assign(job.tokens.begin() + bp.start, job.tokens.begin() + bp.start + bp.n);
      b.vision = vision::sub_span_query(job.tokens.data() + bp.start, bp.n, bp.start,
                                        job.spans.data(), job.spans.size(),
                                        cfg_.untrusted_token_ids.data(),
                                        cfg_.untrusted_token_ids.size());
      for (size_t s = 0; s < job.sections.size(); ++s) {
        b.sections.push_back({job.sections[s].row_bytes, job.sections[s].tokens_per_row,
                              bp.row_start[s], bp.rows[s], bp.pay_off[s]});
      }
      b.codec = blk_codec;
      b.stored_bytes = blk_stored_bytes;
      b.raw_payload_bytes = bp.payload_bytes;
      b.f.path = path;
      b.f.alloc_bytes = actual_file_bytes;
      b.f.last_used_ns = file_time_ns(path);
      b.f.last_disk_touch_ns = 0;
      b.f.payload_offset = actual_hdr_bytes;
      b.f.payload_bytes = blk_pay_bytes;
      b.f.crcs = std::move(crcs);
      new_bytes_committed += actual_file_bytes;
      written += actual_file_bytes;
      dir_sync_failures += dir_sync_failed ? 1u : 0u;
      std::lock_guard<std::mutex> lk(mu_);
      blocks_.push_back(std::move(b));
      ++stats_.blocks_written;
      ++res->blocks_written;
    }

    res->block_ids.push_back(bp.id);
    parent = bp.id;
  }

  if (should_abort && should_abort()) return mark_aborted();

  // ---- Encode and write new checkpoints now that the full block chain is committed.
  struct EncodedSnapshot {
    uint32_t codec = kPrefixDiskCodecRaw;
    std::vector<uint8_t> compressed;
    const uint8_t* ptr = nullptr;
    uint64_t stored_bytes = 0;
  };
  std::vector<EncodedSnapshot> enc_snaps(job.snapshots.size());
  std::vector<bool> ckpt_new(job.snapshots.size(), false);
  const bool compress_on = kv_cache_compress_enabled();
  {
    std::vector<bool> already_have(job.snapshots.size(), false);
    {
      std::lock_guard<std::mutex> lk(mu_);
      for (size_t i = 0; i < job.snapshots.size(); ++i) {
        already_have[i] = std::any_of(ckpts_.begin(), ckpts_.end(),
                                      [&](const Checkpoint& c) { return c.id == ckpt_ids[i]; });
      }
    }
    for (size_t i = 0; i < job.snapshots.size(); ++i) {
      const auto& sn = job.snapshots[i];
      EncodedSnapshot& es = enc_snaps[i];
      if (!already_have[i] && compress_on &&
          try_compress_snapshot_blob(sn.blob.data(), sn.blob.size(), &es.compressed)) {
        es.codec = kPrefixDiskCodecByteShuffleLz;
        es.ptr = es.compressed.data();
        es.stored_bytes = es.compressed.size();
      } else {
        es.codec = kPrefixDiskCodecRaw;
        es.ptr = sn.blob.data();
        es.stored_bytes = sn.blob.size();
      }
    }
  }
  {
    std::lock_guard<std::mutex> lk(mu_);
    uint64_t new_ckpt_bytes = 0u;
    const int64_t now = now_file_ns();
    for (size_t i = 0; i < job.snapshots.size(); ++i) {
      const auto& sn = job.snapshots[i];
      auto it = std::find_if(ckpts_.begin(), ckpts_.end(),
                             [&](const Checkpoint& c) { return c.id == ckpt_ids[i]; });
      if (it == ckpts_.end()) {
        ckpt_new[i] = true;
        new_ckpt_bytes += ckpt_file_bytes(
            cfg_.model_key.size(), sn.pos, (sn.pos + BT - 1u) / BT, sn.meta.size(),
            static_cast<size_t>(enc_snaps[i].stored_bytes),
            spans_before(job.spans, sn.pos).size() * kSpanRecBytes);
      } else {
        it->f.last_used_ns = now;
        touch_file_throttled(it->f.path, &it->f.last_disk_touch_ns, now);
      }
    }
    if (new_bytes_committed + new_ckpt_bytes > cfg_.cap_bytes) {
      ++stats_.writes_refused_cap;
      return Result<void>::Err(ErrorCode::OUT_OF_MEMORY, "SSD prefix cache: entry larger than cap");
    }
    auto er = evict_until_fits_locked(new_ckpt_bytes, protect, ckpt_ids);
    if (!er.ok()) return er;
  }

  for (size_t i = 0; i < job.snapshots.size(); ++i) {
    const auto& sn = job.snapshots[i];
    if (!ckpt_new[i]) {
      std::lock_guard<std::mutex> lk(mu_);
      ++stats_.checkpoints_deduped;
      continue;
    }
    const size_t n_refs = (sn.pos + BT - 1u) / BT;
    std::vector<uint64_t> refs;
    refs.reserve(n_refs);
    for (size_t k = 0; k < n_refs; ++k) refs.push_back(plan[k].id);
    std::vector<uint8_t> var;
    append_key_and_tokens(var, cfg_.model_key, job.tokens.data(), sn.pos);
    for (uint64_t r : refs) append_pod<uint64_t>(var, r);
    for (uint32_t m : sn.meta) append_pod<uint32_t>(var, m);
    const std::vector<vision::KeySpan> cspans = spans_before(job.spans, sn.pos);
    append_spans(var, cspans);
    const EncodedSnapshot& es = enc_snaps[i];
    const uint64_t pay = align_up(std::max<uint64_t>(es.stored_bytes, 1u), kAlign);
    std::vector<Piece> pieces{{0u, es.ptr, es.stored_bytes}};
    auto fixed = make_fixed(kKindCheckpoint, model_key_hash_,
                            static_cast<uint32_t>(cfg_.model_key.size()), ckpt_ids[i],
                            static_cast<uint64_t>(sn.blob.size()), 0u, sn.pos,
                            static_cast<uint32_t>(refs.size()),
                            static_cast<uint32_t>(sn.meta.size()), created, es.codec,
                            es.stored_bytes, 0u, static_cast<uint32_t>(cspans.size()));
    const std::string path = path_for('c', ckpt_ids[i]);
    std::vector<uint32_t> crcs;
    const std::string err = write_container(cfg_.dir, path, std::move(fixed), var, pieces, pay,
                                            &crcs, yield, &dir_sync_failed);
    if (!err.empty()) return io_error(err);
    Checkpoint c{};
    c.id = ckpt_ids[i];
    c.pos = sn.pos;
    c.tokens.assign(job.tokens.begin(), job.tokens.begin() + sn.pos);
    c.vision = vision::make_span_query(job.tokens.data(), sn.pos, cspans,
                                       cfg_.untrusted_token_ids.data(),
                                       cfg_.untrusted_token_ids.size());
    c.refs = std::move(refs);
    c.meta = sn.meta;
    const uint64_t fbytes =
        ckpt_file_bytes(cfg_.model_key.size(), sn.pos, c.refs.size(), sn.meta.size(),
                        static_cast<size_t>(es.stored_bytes), cspans.size() * kSpanRecBytes);
    c.f.path = path;
    c.f.alloc_bytes = fbytes;
    c.f.last_used_ns = file_time_ns(path);
    c.f.payload_offset = fbytes - pay;
    c.f.payload_bytes = pay;
    c.f.crcs = std::move(crcs);
    c.blob_bytes = sn.blob.size();
    c.stored_bytes = es.stored_bytes;
    c.codec = es.codec;
    written += fbytes;
    dir_sync_failures += dir_sync_failed ? 1u : 0u;
    std::lock_guard<std::mutex> lk(mu_);
    ckpts_.push_back(std::move(c));
    ++stats_.checkpoints_written;
  }

  const double ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  orphan_guard.armed = false;
  std::lock_guard<std::mutex> lk(mu_);
  for (uint64_t bid : protect) preempted_block_ids_.erase(bid);
  ++stats_.writes;
  stats_.write_errors += dir_sync_failures;
  stats_.write_bytes += written;
  stats_.last_write_ms = ms;
  gc_orphan_blocks_locked(protect);
  return Result<void>::Ok();
}

bool PrefixDiskCache::submit(PrefixDiskWriteJob job) {
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (!open_) return false;
  }
  if (!cfg_.async_writer) {
    (void)write(std::move(job));
    return true;
  }
  bool dropped = false;
  {
    std::lock_guard<std::mutex> qlk(qmu_);
    if (stop_) return false;
    dropped = pending_.has_value();
    pending_ = std::move(job);
  }
  if (dropped) {
    std::lock_guard<std::mutex> lk(mu_);
    ++stats_.writes_dropped;
  }
  cv_.notify_one();
  return true;
}

void PrefixDiskCache::flush() {
  std::unique_lock<std::mutex> qlk(qmu_);
  idle_cv_.wait(qlk, [this] { return !pending_.has_value() && !writer_busy_; });
}

void PrefixDiskCache::writer_loop() {
  for (;;) {
    PrefixDiskWriteJob job;
    {
      std::unique_lock<std::mutex> qlk(qmu_);
      cv_.wait(qlk, [this] { return stop_ || pending_.has_value(); });
      if (!pending_.has_value()) {
        idle_cv_.notify_all();
        return;  // stop requested and drained
      }
      job = std::move(*pending_);
      pending_.reset();
      writer_busy_ = true;
    }
    {
      std::lock_guard<std::mutex> wlk(write_mu_);
      auto r = write_locked_io(job);
      if (!r.ok()) {
        std::fprintf(stderr, "[arcjet-ssd-cache] write skipped: %s\n", r.message().c_str());
      }
    }
    {
      std::lock_guard<std::mutex> qlk(qmu_);
      writer_busy_ = false;
    }
    idle_cv_.notify_all();
  }
}

PrefixDiskStats PrefixDiskCache::stats() const {
  PrefixDiskStats s{};
  {
    std::lock_guard<std::mutex> lk(mu_);
    s = stats_;
    s.entries = ckpts_.size();
    s.blocks = blocks_.size();
    s.foreign_entries = foreign_.size();
    s.bytes = total_bytes_locked();
  }
  {
    std::lock_guard<std::mutex> qlk(qmu_);
    s.pending_writes = (pending_.has_value() ? 1u : 0u) + (writer_busy_ ? 1u : 0u);
  }
  return s;
}

}  // namespace arcjet::runtime
