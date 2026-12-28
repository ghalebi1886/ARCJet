#pragma once

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>
#if __has_include(<linux/io_uring.h>)
#include <linux/io_uring.h>
#if defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter) && defined(__NR_io_uring_register)
#define ARCJET_HAS_RAW_IO_URING 1
#endif
#endif
#endif

namespace arcjet::runtime {

/// Strict boolean parser for `ARCJET_IO_URING` (default ON = true).
/// Accepts case-insensitive `1/true/on` -> true, `0/false/off` -> false; logs a one-time warning
/// and returns `default_val` for unrecognized non-empty strings.
inline bool parse_io_uring_env_value(const char* val,
                                     bool default_val = true,
                                     bool* is_valid_out = nullptr) noexcept {
  if (is_valid_out) *is_valid_out = true;
  if (val == nullptr || val[0] == '\0') return default_val;
  auto ieq = [](std::string_view a, std::string_view b) noexcept -> bool {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
      const unsigned char ca = static_cast<unsigned char>(a[i]);
      const unsigned char cb = static_cast<unsigned char>(b[i]);
      const char la =
          (ca >= 'A' && ca <= 'Z') ? static_cast<char>(ca + ('a' - 'A')) : static_cast<char>(ca);
      const char lb =
          (cb >= 'A' && cb <= 'Z') ? static_cast<char>(cb + ('a' - 'A')) : static_cast<char>(cb);
      if (la != lb) return false;
    }
    return true;
  };
  const std::string_view sv(val);
  if (sv == "1" || ieq(sv, "true") || ieq(sv, "on")) return true;
  if (sv == "0" || ieq(sv, "false") || ieq(sv, "off")) return false;
  if (is_valid_out) *is_valid_out = false;
  return default_val;
}

inline bool io_uring_enabled() {
  const char* env = std::getenv("ARCJET_IO_URING");
  bool valid = true;
  const bool enabled = parse_io_uring_env_value(env, /*default_val=*/true, &valid);
  if (!valid && env != nullptr) {
    static std::mutex warn_mu;
    static std::string last_warned;
    bool should_warn = false;
    {
      std::lock_guard<std::mutex> lk(warn_mu);
      if (last_warned != env) {
        last_warned = env;
        should_warn = true;
      }
    }
    if (should_warn) {
      std::fprintf(stderr,
                   "[arcjet-io-uring] WARNING: invalid ARCJET_IO_URING='%s' "
                   "(expected 1/true/on or 0/false/off); using true\n",
                   env);
    }
  }
  return enabled;
}

/// Compute remaining unsubmitted SQEs after an `io_uring_enter` call.
/// Uses unsigned 32-bit `sq_tail - sq_head` (kernel-consumed head) and subtracts positive `rc`
/// so `EINTR`/`EAGAIN` and partial submissions (`0 < rc < prev_to_submit`) never drop SQEs or hang.
inline size_t io_uring_remaining_to_submit(uint32_t sq_tail,
                                           uint32_t sq_head,
                                           size_t prev_to_submit,
                                           long last_enter_rc) noexcept {
  const size_t ring_unsubmitted = static_cast<size_t>(static_cast<uint32_t>(sq_tail - sq_head));
  if (last_enter_rc > 0) {
    const size_t consumed = static_cast<size_t>(last_enter_rc);
    const size_t tracked = (consumed < prev_to_submit) ? (prev_to_submit - consumed) : 0u;
    return std::min(ring_unsubmitted, tracked);
  }
  return ring_unsubmitted;
}

/// Self-contained Linux `io_uring` `READ_FIXED` / `READ` batch reader using raw kernel syscalls
/// (`__NR_io_uring_setup`, `__NR_io_uring_enter`, `__NR_io_uring_register`) with zero external
/// link dependencies. Falls back cleanly (`init()` returns `false`) on macOS, older kernels,
/// or restricted containers (`EPERM`/`ENOSYS`).
class IoUringReader {
 public:
  struct ReadReq {
    int fd = -1;
    uint64_t offset = 0;
    void* buf = nullptr;
    uint32_t len = 0;
    uint16_t buf_index = 0;
    bool use_fixed = false;
  };

  IoUringReader() = default;
  ~IoUringReader() { close(); }

  IoUringReader(const IoUringReader&) = delete;
  IoUringReader& operator=(const IoUringReader&) = delete;

  bool init(uint32_t queue_depth = 32u) {
    close();
    if (!io_uring_enabled() || queue_depth == 0u) return false;
#if defined(ARCJET_HAS_RAW_IO_URING)
    uint32_t qd = 1u;
    while (qd < queue_depth && qd < 1024u) qd <<= 1u;

    struct io_uring_params params {};
    const long fd = ::syscall(__NR_io_uring_setup, qd, &params);
    if (fd < 0) {
      return false;  // EPERM / ENOSYS / ENOMEM -> caller falls back to pread
    }
    ring_fd_ = static_cast<int>(fd);
    queue_depth_ = params.sq_entries;

    const size_t sq_ring_sz =
        params.sq_off.array + static_cast<size_t>(params.sq_entries) * sizeof(uint32_t);
    const size_t cq_ring_sz =
        params.cq_off.cqes + static_cast<size_t>(params.cq_entries) * sizeof(struct io_uring_cqe);
    const bool single_mmap = (params.features & IORING_FEAT_SINGLE_MMAP) != 0u;
    sq_ring_size_ = single_mmap ? std::max(sq_ring_sz, cq_ring_sz) : sq_ring_sz;
    cq_ring_size_ = single_mmap ? sq_ring_size_ : cq_ring_sz;

    void* sq_ptr = ::mmap(nullptr, sq_ring_size_, PROT_READ | PROT_WRITE,
                          MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_SQ_RING);
    if (sq_ptr == MAP_FAILED) {
      close();
      return false;
    }
    sq_ring_ptr_ = sq_ptr;

    if (single_mmap) {
      cq_ring_ptr_ = sq_ring_ptr_;
      single_mmap_ = true;
    } else {
      void* cq_ptr = ::mmap(nullptr, cq_ring_size_, PROT_READ | PROT_WRITE,
                            MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_CQ_RING);
      if (cq_ptr == MAP_FAILED) {
        close();
        return false;
      }
      cq_ring_ptr_ = cq_ptr;
      single_mmap_ = false;
    }

    sqes_size_ = static_cast<size_t>(params.sq_entries) * sizeof(struct io_uring_sqe);
    void* sqes_ptr = ::mmap(nullptr, sqes_size_, PROT_READ | PROT_WRITE,
                            MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_SQES);
    if (sqes_ptr == MAP_FAILED) {
      close();
      return false;
    }
    sqes_ = static_cast<struct io_uring_sqe*>(sqes_ptr);

    auto* sq_base = static_cast<uint8_t*>(sq_ring_ptr_);
    auto* cq_base = static_cast<uint8_t*>(cq_ring_ptr_);
    sq_head_ = reinterpret_cast<uint32_t*>(sq_base + params.sq_off.head);
    sq_tail_ = reinterpret_cast<uint32_t*>(sq_base + params.sq_off.tail);
    sq_ring_mask_ = reinterpret_cast<uint32_t*>(sq_base + params.sq_off.ring_mask);
    sq_array_ = reinterpret_cast<uint32_t*>(sq_base + params.sq_off.array);

    cq_head_ = reinterpret_cast<uint32_t*>(cq_base + params.cq_off.head);
    cq_tail_ = reinterpret_cast<uint32_t*>(cq_base + params.cq_off.tail);
    cq_ring_mask_ = reinterpret_cast<uint32_t*>(cq_base + params.cq_off.ring_mask);
    cqes_ = reinterpret_cast<struct io_uring_cqe*>(cq_base + params.cq_off.cqes);
    return true;
#else
    (void)queue_depth;
    return false;
#endif
  }

  void close() noexcept {
#if defined(ARCJET_HAS_RAW_IO_URING)
    unregister_buffers();
    if (sqes_ != nullptr && sqes_size_ > 0u) {
      (void)::munmap(sqes_, sqes_size_);
    }
    if (!single_mmap_ && cq_ring_ptr_ != nullptr && cq_ring_size_ > 0u) {
      (void)::munmap(cq_ring_ptr_, cq_ring_size_);
    }
    if (sq_ring_ptr_ != nullptr && sq_ring_size_ > 0u) {
      (void)::munmap(sq_ring_ptr_, sq_ring_size_);
    }
    if (ring_fd_ >= 0) {
      (void)::close(ring_fd_);
    }
    ring_fd_ = -1;
    queue_depth_ = 0u;
    sq_ring_ptr_ = nullptr;
    cq_ring_ptr_ = nullptr;
    sqes_ = nullptr;
    sq_ring_size_ = 0u;
    cq_ring_size_ = 0u;
    sqes_size_ = 0u;
    single_mmap_ = false;
    sq_head_ = nullptr;
    sq_tail_ = nullptr;
    sq_ring_mask_ = nullptr;
    sq_array_ = nullptr;
    cq_head_ = nullptr;
    cq_tail_ = nullptr;
    cq_ring_mask_ = nullptr;
    cqes_ = nullptr;
#endif
    buffers_registered_ = false;
  }

  bool is_ready() const noexcept {
#if defined(ARCJET_HAS_RAW_IO_URING)
    return ring_fd_ >= 0 && sqes_ != nullptr;
#else
    return false;
#endif
  }

  bool has_registered_buffers() const noexcept { return buffers_registered_; }

  bool register_buffers(const std::vector<std::pair<void*, size_t>>& bufs) {
#if defined(ARCJET_HAS_RAW_IO_URING)
    if (!is_ready() || bufs.empty()) return false;
    unregister_buffers();
    std::vector<struct iovec> iovs(bufs.size());
    for (size_t i = 0; i < bufs.size(); ++i) {
      iovs[i].iov_base = bufs[i].first;
      iovs[i].iov_len = bufs[i].second;
    }
    const long rc = ::syscall(__NR_io_uring_register, ring_fd_, IORING_REGISTER_BUFFERS,
                              iovs.data(), static_cast<unsigned int>(iovs.size()));
    if (rc == 0) {
      buffers_registered_ = true;
      return true;
    }
    return false;
#else
    (void)bufs;
    return false;
#endif
  }

  bool register_buffer(void* ptr, size_t bytes) {
    if (ptr == nullptr || bytes == 0u) return false;
    return register_buffers({{ptr, bytes}});
  }

  void unregister_buffers() noexcept {
#if defined(ARCJET_HAS_RAW_IO_URING)
    if (buffers_registered_ && ring_fd_ >= 0) {
      (void)::syscall(__NR_io_uring_register, ring_fd_, IORING_UNREGISTER_BUFFERS, nullptr, 0u);
    }
#endif
    buffers_registered_ = false;
  }

  /// Submit and complete a batch of reads via `IORING_OP_READ_FIXED` (when registered) or
  /// `IORING_OP_READ`. Returns `true` iff every request completed with full bytes read.
  /// On any `EINVAL` / `EOPNOTSUPP` / `EIO` / short-read error, returns `false` so the caller
  /// can fall back cleanly to `pread`.
  bool submit_and_wait_reads(const ReadReq* reqs, size_t count) noexcept {
    if (count == 0u) return true;
    if (reqs == nullptr || !is_ready()) return false;
#if defined(ARCJET_HAS_RAW_IO_URING)
    const uint32_t sq_mask = *sq_ring_mask_;
    const uint32_t cq_mask = *cq_ring_mask_;

    size_t idx = 0u;
    while (idx < count) {
      const size_t batch = std::min<size_t>(count - idx, static_cast<size_t>(queue_depth_));
      uint32_t tail = __atomic_load_n(sq_tail_, __ATOMIC_RELAXED);
      for (size_t i = 0; i < batch; ++i) {
        const ReadReq& r = reqs[idx + i];
        const uint32_t slot = tail & sq_mask;
        struct io_uring_sqe& sqe = sqes_[slot];
        std::memset(&sqe, 0, sizeof(sqe));
        const bool fixed = r.use_fixed && buffers_registered_;
        sqe.opcode = static_cast<uint8_t>(fixed ? IORING_OP_READ_FIXED : IORING_OP_READ);
        sqe.fd = r.fd;
        sqe.off = r.offset;
        sqe.addr = reinterpret_cast<uint64_t>(r.buf);
        sqe.len = r.len;
        if (fixed) {
          sqe.buf_index = r.buf_index;
        }
        sqe.user_data = static_cast<uint64_t>(idx + i);
        sq_array_[slot] = slot;
        ++tail;
      }
      __atomic_store_n(sq_tail_, tail, __ATOMIC_RELEASE);

      size_t remaining = batch;
      size_t to_submit = static_cast<size_t>(
          static_cast<uint32_t>(tail - __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE)));
      bool batch_ok = true;
      while (remaining > 0u) {
        const long rc = ::syscall(__NR_io_uring_enter, ring_fd_,
                                  static_cast<unsigned int>(to_submit),
                                  static_cast<unsigned int>(remaining),
                                  IORING_ENTER_GETEVENTS, nullptr, static_cast<size_t>(0));
        if (rc < 0) {
          if (errno == EINTR || errno == EAGAIN) {
            const uint32_t cur_sq_head = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
            to_submit = io_uring_remaining_to_submit(tail, cur_sq_head, to_submit, rc);
            continue;
          }
          // Fatal enter error: tear down ring so reused instances never observe stale CQEs.
          close();
          return false;
        }
        const uint32_t cur_sq_head = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
        to_submit = io_uring_remaining_to_submit(tail, cur_sq_head, to_submit, rc);

        uint32_t head = __atomic_load_n(cq_head_, __ATOMIC_RELAXED);
        const uint32_t cq_t = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
        while (head != cq_t) {
          const struct io_uring_cqe& cqe = cqes_[head & cq_mask];
          const size_t req_i = static_cast<size_t>(cqe.user_data);
          if (cqe.res < 0 || req_i >= count || static_cast<uint32_t>(cqe.res) != reqs[req_i].len) {
            batch_ok = false;
          }
          ++head;
          if (remaining > 0u) --remaining;
        }
        __atomic_store_n(cq_head_, head, __ATOMIC_RELEASE);
      }
      if (!batch_ok) return false;
      idx += batch;
    }
    return true;
#else
    (void)reqs;
    (void)count;
    return false;
#endif
  }

 private:
  bool buffers_registered_ = false;
#if defined(ARCJET_HAS_RAW_IO_URING)
  int ring_fd_ = -1;
  uint32_t queue_depth_ = 0u;
  void* sq_ring_ptr_ = nullptr;
  void* cq_ring_ptr_ = nullptr;
  struct io_uring_sqe* sqes_ = nullptr;
  size_t sq_ring_size_ = 0u;
  size_t cq_ring_size_ = 0u;
  size_t sqes_size_ = 0u;
  bool single_mmap_ = false;
  uint32_t* sq_head_ = nullptr;
  uint32_t* sq_tail_ = nullptr;
  uint32_t* sq_ring_mask_ = nullptr;
  uint32_t* sq_array_ = nullptr;
  uint32_t* cq_head_ = nullptr;
  uint32_t* cq_tail_ = nullptr;
  uint32_t* cq_ring_mask_ = nullptr;
  struct io_uring_cqe* cqes_ = nullptr;
#endif
};

}  // namespace arcjet::runtime
