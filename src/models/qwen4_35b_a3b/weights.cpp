#include "weights.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "arcjet/checksum.h"
#include "arcjet/cpu_ops.h"
#include "arcjet/format_io.h"
#include "hugepage.h"
#include "io_uring_reader.h"

namespace arcjet::models::qwen4 {

namespace {

constexpr size_t kPageAlignBytes = 4096u;
constexpr size_t kPathBStageBytes = 32ULL * 1024 * 1024;  // 32 MiB transient aligned buffer

inline uint64_t align_up_u64(uint64_t v, uint64_t a) noexcept {
  return ((v + a - 1ULL) / a) * a;
}

uint64_t w4_expected_bytes(uint64_t N, uint64_t K, uint64_t gs, bool has_zp) noexcept {
  if (gs == 0) gs = 32;
  const uint64_t nb = align_up_u64(N, 8) / 8;
  const uint64_t kp = align_up_u64(K, gs);
  const uint64_t p1 = nb * (kp / 32) * 128;
  const uint64_t p2 = nb * (kp / gs) * 16;
  return p1 + p2 * (has_zp ? 2 : 1);
}

const char* dtype_name(ArcjetDType dt) noexcept {
  switch (dt) {
    case ArcjetDType::FP32: return "FP32";
    case ArcjetDType::FP16_XE: return "FP16_XE";
    case ArcjetDType::W8_XE: return "W8_XE";
    case ArcjetDType::Q8_0_XE: return "Q8_0_XE";
    case ArcjetDType::W4_XE: return "W4_XE";
    case ArcjetDType::IQ4_XS_XE: return "IQ4_XS_XE";
    case ArcjetDType::Q4_K_XE: return "Q4_K_XE";
    case ArcjetDType::Q5_K_XE: return "Q5_K_XE";
    case ArcjetDType::Q6_K_XE: return "Q6_K_XE";
    case ArcjetDType::W6_XE: return "W6_XE";
    case ArcjetDType::W5_XE: return "W5_XE";
    default: return "MIXED";
  }
}

bool starts_with(const std::string& s, const char* prefix) noexcept {
  const size_t n = std::strlen(prefix);
  return s.size() >= n && s.compare(0, n, prefix) == 0;
}

bool contains(const std::string& s, const char* sub) noexcept {
  return s.find(sub) != std::string::npos;
}

bool ascii_iequals(std::string_view a, std::string_view b) noexcept {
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
}

void warn_invalid_env_once(const char* name,
                           const char* val,
                           const char* expected,
                           const char* fallback) noexcept {
  static std::mutex warn_mu;
  static std::vector<std::string> seen;
  const std::string key = std::string(name) + "=" + (val ? val : "");
  {
    std::lock_guard<std::mutex> lk(warn_mu);
    if (std::find(seen.begin(), seen.end(), key) != seen.end()) return;
    if (seen.size() < 32u) seen.push_back(key);
  }
  std::fprintf(stderr, "[arcjet-weights] WARNING: invalid %s='%s' (expected %s); using %s\n", name,
               val ? val : "", expected, fallback);
}

bool parse_bool_env(const char* name, bool default_val) noexcept {
  const char* env = std::getenv(name);
  if (!env || env[0] == '\0') return default_val;
  const std::string_view v(env);
  if (v == "1" || ascii_iequals(v, "true") || ascii_iequals(v, "on")) return true;
  if (v == "0" || ascii_iequals(v, "false") || ascii_iequals(v, "off")) return false;
  warn_invalid_env_once(name, env, "1/true/on or 0/false/off", default_val ? "true" : "false");
  return default_val;
}

bool load_time_locality_enabled() noexcept {
  return parse_bool_env("ARCJET_ARENA_LOCALITY", true);
}

bool weight_direct_io_enabled() noexcept {
  return parse_bool_env("ARCJET_WEIGHTS_DIRECT_IO", true);
}

bool weight_delta_skip_enabled() noexcept {
  return parse_bool_env("ARCJET_WEIGHT_DELTA_SKIP", true);
}

bool weight_io_uring_enabled() noexcept {
  return parse_bool_env("ARCJET_WEIGHT_IO_URING", true);
}

bool kv_smooth_fold_enabled() noexcept {
  return parse_bool_env("ARCJET_KV_SMOOTH_FOLD", false);
}

size_t weight_staging_bytes() noexcept {
  constexpr size_t kDefaultMiB = 64u;
  const char* env = std::getenv("ARCJET_WEIGHT_STAGING_MIB");
  if (!env || env[0] == '\0') return kDefaultMiB * 1024ULL * 1024ULL;
  char* endp = nullptr;
  errno = 0;
  const long val = std::strtol(env, &endp, 10);
  if (errno != 0 || endp == env || (endp && *endp != '\0') || val <= 0) {
    warn_invalid_env_once("ARCJET_WEIGHT_STAGING_MIB", env, "integer 1..256", "64");
    return kDefaultMiB * 1024ULL * 1024ULL;
  }
  const long clamped = std::clamp<long>(val, 1L, 256L);
  return static_cast<size_t>(clamped) * 1024ULL * 1024ULL;
}

uint32_t weight_io_thread_count() noexcept {
  const char* env = std::getenv("ARCJET_WEIGHT_IO_THREADS");
  if (!env || env[0] == '\0') return 4u;
  char* endp = nullptr;
  errno = 0;
  const long val = std::strtol(env, &endp, 10);
  if (errno != 0 || endp == env || (endp && *endp != '\0')) {
    warn_invalid_env_once("ARCJET_WEIGHT_IO_THREADS", env, "integer 1..8", "4");
    return 4u;
  }
  const long clamped = std::clamp<long>(val, 1L, 8L);
  return static_cast<uint32_t>(clamped);
}

uint16_t classify_layer_exec_order(const std::string& sub) noexcept {
  if (sub == "nextn.enorm.weight") return 1;
  if (sub == "nextn.hnorm.weight") return 2;
  if (sub == "nextn.eh_proj.weight") return 3;
  if (sub == "hc_attn_norm.weight") return 10;
  if (sub == "hc_attn_down_inject.weight" || sub == "hc_attn_down.weight") return 11;
  if (sub == "hc_attn_inject.weight") return 12;
  if (sub == "hc_attn_up.weight") return 13;
  if (sub == "ple_norm_key.weight") return 20;
  if (sub == "ple_norm_query.weight") return 21;
  if (sub == "ple_norm_conv.weight") return 22;
  if (sub == "ple_conv1d.weight") return 23;
  if (sub == "ple_key.weight") return 24;
  if (sub == "ple_value.weight") return 25;
  if (sub == "attn_qkv_gate.weight" || sub == "attn_qkv.weight") return 30;
  if (sub == "attn_gate.weight") return 31;
  if (sub == "ssm_beta_alpha.weight" || sub == "ssm_beta.weight") return 32;
  if (sub == "ssm_alpha.weight") return 33;
  if (sub == "ssm_dt.bias") return 34;
  if (sub == "ssm_a") return 35;
  if (sub == "ssm_conv1d.weight") return 36;
  if (sub == "ssm_norm.weight") return 37;
  if (sub == "ssm_out.weight") return 38;
  if (sub == "attn_q.weight") return 40;
  if (sub == "attn_k.weight") return 41;
  if (sub == "attn_v.weight") return 42;
  if (sub == "attn_q_norm.weight") return 43;
  if (sub == "attn_k_norm.weight") return 44;
  if (sub == "indexer.q_proj.weight") return 45;
  if (sub == "indexer.k_proj.weight") return 46;
  if (sub == "indexer.q_norm.weight") return 47;
  if (sub == "indexer.k_norm.weight") return 48;
  if (sub == "attn_output.weight") return 49;
  if (sub == "hc_ffn_norm.weight") return 50;
  if (sub == "hc_ffn_down_inject.weight" || sub == "hc_ffn_down.weight") return 51;
  if (sub == "hc_ffn_inject.weight") return 52;
  if (sub == "hc_ffn_up.weight") return 53;
  if (sub == "ffn_gate_inp.weight") return 60;
  if (sub == "ffn_gate_inp_shexp.weight") return 61;
  if (sub == "ffn_gate_shexp.weight") return 62;
  if (sub == "ffn_up_shexp.weight") return 63;
  if (sub == "ffn_down_shexp.weight") return 64;
  if (sub == "nextn.hc_head_norm.weight") return 70;
  if (sub == "nextn.hc_head_down.weight") return 71;
  if (sub == "nextn.hc_head_up.weight") return 72;
  if (sub == "ffn_gate_exps.weight") return 100;
  if (sub == "ffn_up_exps.weight") return 101;
  if (sub == "ffn_down_exps.weight") return 102;
  return 90;
}

void classify_tensor_for_load(const std::string& name,
                              uint32_t num_hidden_layers,
                              uint8_t& group_kind,
                              uint16_t& layer_idx,
                              uint16_t& exec_order,
                              uint32_t& interleave_group) noexcept {
  interleave_group = 0;
  exec_order = 0;
  if (starts_with(name, "blk.")) {
    const size_t dot2 = name.find('.', 4);
    if (dot2 != std::string::npos) {
      const uint32_t lid =
          static_cast<uint32_t>(std::strtoul(name.substr(4, dot2 - 4).c_str(), nullptr, 10));
      const std::string sub = name.substr(dot2 + 1);
      layer_idx = static_cast<uint16_t>(lid);
      exec_order = classify_layer_exec_order(sub);
      const bool is_routed_exp = (sub == "ffn_gate_exps.weight" || sub == "ffn_up_exps.weight" ||
                                  sub == "ffn_down_exps.weight");
      if (is_routed_exp) interleave_group = lid + 1u;
      if (contains(name, ".nextn.") || lid >= num_hidden_layers) {
        group_kind = 3;
      } else if (is_routed_exp) {
        group_kind = 2;
      } else {
        group_kind = 1;
      }
      return;
    }
  }
  layer_idx = 0;
  group_kind = 0;
  if (name == "token_embd.weight") exec_order = 0;
  else if (contains(name, "hc_norm") || contains(name, "hc_head_norm")) exec_order = 10;
  else if (contains(name, "hc_down") || contains(name, "hc_head_down")) exec_order = 11;
  else if (contains(name, "hc_up") || contains(name, "hc_head_up")) exec_order = 12;
  else if (name == "output.weight") exec_order = 20;
  else exec_order = 30;
}

std::mutex& last_telemetry_mutex() {
  static std::mutex mu;
  return mu;
}

WeightArenaTelemetry& last_telemetry_storage() {
  static WeightArenaTelemetry tel{};
  return tel;
}

void publish_last_telemetry(const WeightArenaTelemetry& tel) {
  std::lock_guard<std::mutex> lock(last_telemetry_mutex());
  last_telemetry_storage() = tel;
}

class ZeWeightArenaBackend final : public WeightArenaBackend {
 public:
  explicit ZeWeightArenaBackend(runtime::ZeArenaAllocator* alloc,
                                runtime::ZeContext* ctx = nullptr) noexcept
      : alloc_(alloc), ctx_(ctx) {
    if (ctx_ != nullptr && ctx_->is_initialized()) {
      auto r = async_copy_.init(ctx_);
      async_copy_ready_ = r.ok();
    }
  }

  ~ZeWeightArenaBackend() override {
    if (async_copy_ready_) {
      (void)async_copy_.wait_all();
      async_copy_.shutdown();
      async_copy_ready_ = false;
    }
  }

  Result<void> check_host_headroom(uint64_t total_additional_bytes) const override {
    return alloc_->check_host_headroom(total_additional_bytes);
  }
  uint64_t query_largest_device_page_size(uint64_t byte_size) const noexcept override {
    return alloc_->query_largest_device_page_size(byte_size);
  }
  Result<void*> alloc_device_arena(uint64_t byte_size, bool zero_fill) override {
    return alloc_->alloc_device_arena(byte_size, zero_fill);
  }
  void free_device_arena(void* ptr) noexcept override { alloc_->free_device_arena(ptr); }
  Result<void> upload_to_device(void* dst_dev, const void* src_host, size_t bytes) override {
    return alloc_->upload_to_device(dst_dev, src_host, bytes);
  }
  Result<void> zero_device(void* dst_dev, size_t bytes) override {
    return alloc_->zero_device(dst_dev, bytes);
  }
  void record_arena_upload_complete(void* ptr) noexcept override {
    alloc_->record_arena_upload_complete(ptr);
  }
  const runtime::ArenaPageInfo* get_arena_info(const void* ptr) const noexcept override {
    return alloc_->get_arena_info(ptr);
  }

  runtime::ZeContext* ze_context() noexcept override { return ctx_; }
  bool import_staging_buffer(void* ptr, size_t bytes) noexcept override {
    return ctx_ != nullptr && ctx_->has_external_pointer_import() &&
           ctx_->import_external_pointer(ptr, bytes);
  }
  void release_staging_buffer(void* ptr) noexcept override {
    if (ctx_ != nullptr && ptr != nullptr) {
      (void)ctx_->release_imported_pointer(ptr);
    }
  }
  bool supports_async_copy() const noexcept override { return async_copy_ready_; }
  Result<void> submit_async_copy(uint32_t slot,
                                 void* dst_dev,
                                 const void* src_host,
                                 size_t bytes) override {
    if (async_copy_ready_) {
      const runtime::CopyRegion reg{dst_dev, src_host, bytes};
      return async_copy_.submit_batch(slot % runtime::AsyncCopyPipeline::kSlots, &reg, 1u);
    }
    return alloc_->upload_to_device(dst_dev, src_host, bytes);
  }
  Result<void> wait_async_slot(uint32_t slot) override {
    if (async_copy_ready_) {
      return async_copy_.wait_slot(slot % runtime::AsyncCopyPipeline::kSlots);
    }
    return Result<void>::Ok();
  }
  Result<void> wait_async_all() override {
    if (async_copy_ready_) {
      return async_copy_.wait_all();
    }
    return Result<void>::Ok();
  }

 private:
  runtime::ZeArenaAllocator* alloc_ = nullptr;
  runtime::ZeContext* ctx_ = nullptr;
  runtime::AsyncCopyPipeline async_copy_{};
  bool async_copy_ready_ = false;
};

struct ScopedFd {
  int fd = -1;
  ScopedFd() = default;
  explicit ScopedFd(int f) noexcept : fd(f) {}
  ~ScopedFd() { reset(); }
  ScopedFd(const ScopedFd&) = delete;
  ScopedFd& operator=(const ScopedFd&) = delete;

  int get() const noexcept { return fd; }
  void reset(int next = -1) noexcept {
    if (fd >= 0) ::close(fd);
    fd = next;
  }
};

/// 4096-aligned transient host allocation via `posix_memalign` (NEVER uses `USM_Host` handoff!).
class AlignedBuffer {
 public:
  AlignedBuffer() = default;
  ~AlignedBuffer() { release(); }
  AlignedBuffer(const AlignedBuffer&) = delete;
  AlignedBuffer& operator=(const AlignedBuffer&) = delete;

  Result<void> ensure_capacity(size_t bytes) {
    const size_t aligned_cap =
        static_cast<size_t>(align_up_u64(std::max<size_t>(bytes, kPageAlignBytes), kPageAlignBytes));
    if (cap_ >= aligned_cap && ptr_ != nullptr) {
      return Result<void>::Ok();
    }
    void* next = nullptr;
    if (::posix_memalign(&next, kPageAlignBytes, aligned_cap) != 0 || next == nullptr) {
      return Result<void>::Err(ErrorCode::OUT_OF_MEMORY,
                               "posix_memalign failed for weight staging buffer");
    }
    release();
    ptr_ = static_cast<uint8_t*>(next);
    cap_ = aligned_cap;
    return Result<void>::Ok();
  }

  uint8_t* data() noexcept { return ptr_; }
  const uint8_t* data() const noexcept { return ptr_; }
  size_t capacity() const noexcept { return cap_; }

  void release() noexcept {
    if (ptr_) {
      std::free(ptr_);
      ptr_ = nullptr;
    }
    cap_ = 0;
  }

 private:
  uint8_t* ptr_ = nullptr;
  size_t cap_ = 0;
};

void advise_dontneed(int fd, uint64_t offset, uint64_t len) noexcept {
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
  if (fd < 0 || len == 0) return;
  const uint64_t page_lo = offset & ~4095ULL;
  const uint64_t page_hi = align_up_u64(offset + len, 4096ULL);
  if (page_hi > page_lo) {
    (void)::posix_fadvise(fd, static_cast<off_t>(page_lo),
                          static_cast<off_t>(page_hi - page_lo), POSIX_FADV_DONTNEED);
  }
#else
  (void)fd;
  (void)offset;
  (void)len;
#endif
}

Result<void> pread_exact_buffered(int fd, void* dst, size_t n, uint64_t offset) {
  auto* out = static_cast<uint8_t*>(dst);
  size_t done = 0;
  while (done < n) {
    const ssize_t got =
        ::pread(fd, out + done, n - done, static_cast<off_t>(offset + done));
    if (got < 0) {
      if (errno == EINTR) continue;
      return Result<void>::Err(
          ErrorCode::IO_ERROR,
          std::string("pread failed while streaming .arcjet arena: ") + std::strerror(errno));
    }
    if (got == 0) {
      return Result<void>::Err(ErrorCode::IO_ERROR,
                               "Unexpected EOF while streaming .arcjet arena");
    }
    done += static_cast<size_t>(got);
  }
  return Result<void>::Ok();
}

Result<void> pread_aligned_chunk(int fd_direct,
                                 int fd_buffered,
                                 std::atomic<bool>& direct_ok,
                                 uint8_t* dst,
                                 size_t n,
                                 uint64_t offset) {
  if (fd_direct >= 0 && direct_ok.load(std::memory_order_relaxed)) {
    size_t done = 0;
    while (done < n) {
      if ((done % kPageAlignBytes) != 0u) {
        auto r = pread_exact_buffered(fd_buffered, dst + done, n - done, offset + done);
        if (r.ok()) advise_dontneed(fd_buffered, offset + done, n - done);
        return r;
      }
      const ssize_t got =
          ::pread(fd_direct, dst + done, n - done, static_cast<off_t>(offset + done));
      if (got < 0) {
        if (errno == EINTR) continue;
        if (errno == EINVAL || errno == EOPNOTSUPP) {
          direct_ok.store(false, std::memory_order_relaxed);
          auto r = pread_exact_buffered(fd_buffered, dst + done, n - done, offset + done);
          if (r.ok()) advise_dontneed(fd_buffered, offset, n);
          return r;
        }
        return Result<void>::Err(
            ErrorCode::IO_ERROR,
            std::string("O_DIRECT pread failed while streaming .arcjet arena: ") +
                std::strerror(errno));
      }
      if (got == 0) {
        return Result<void>::Err(ErrorCode::IO_ERROR,
                                 "Unexpected EOF during O_DIRECT .arcjet read");
      }
      done += static_cast<size_t>(got);
    }
    return Result<void>::Ok();
  }

  auto r = pread_exact_buffered(fd_buffered, dst, n, offset);
  if (r.ok()) advise_dontneed(fd_buffered, offset, n);
  return r;
}

/// Host-side byte patch applied to staging buffer BEFORE DMA upload (e.g. QSA q_norm/k_norm fold).
struct HostArenaPatch {
  uint64_t arena_offset = 0;
  std::vector<uint8_t> bytes;
};

void apply_host_patches_to_chunk(uint8_t* chunk_buf,
                                 uint64_t chunk_off,
                                 size_t chunk_bytes,
                                 const std::vector<HostArenaPatch>& patches) noexcept {
  if (patches.empty() || chunk_bytes == 0) return;
  const uint64_t chunk_end = chunk_off + chunk_bytes;
  for (const auto& p : patches) {
    const uint64_t p_start = p.arena_offset;
    const uint64_t p_end = p.arena_offset + p.bytes.size();
    const uint64_t ov_start = std::max(chunk_off, p_start);
    const uint64_t ov_end = std::min(chunk_end, p_end);
    if (ov_end > ov_start) {
      std::memcpy(chunk_buf + (ov_start - chunk_off),
                  p.bytes.data() + (ov_start - p_start),
                  static_cast<size_t>(ov_end - ov_start));
    }
  }
}

/// Double-buffered aligned staging + `ExternalPointerGuard` + `IoUringReader` (`READ_FIXED`) +
/// `AsyncCopyPipeline` H2D streamer for v1.4 fast weight load/reload.
/// Strictly obeys teardown order: `wait_async_all()` -> `io_uring.close()` -> release external
/// pointer imports -> `std::free()` staging buffers!
class DoubleBufferedStagingStreamer {
 public:
  static constexpr size_t kSlots = 2u;

  DoubleBufferedStagingStreamer() = default;
  ~DoubleBufferedStagingStreamer() { shutdown(); }

  DoubleBufferedStagingStreamer(const DoubleBufferedStagingStreamer&) = delete;
  DoubleBufferedStagingStreamer& operator=(const DoubleBufferedStagingStreamer&) = delete;

  Result<void> init(WeightArenaBackend* backend,
                    size_t slot_bytes,
                    int fd_direct,
                    int fd_buffered,
                    bool initial_direct_ok) {
    shutdown();
    backend_ = backend;
    fd_direct_ = fd_direct;
    fd_buffered_ = fd_buffered;
    direct_ok_.store(initial_direct_ok, std::memory_order_relaxed);
    slot_cap_ = static_cast<size_t>(
        align_up_u64(std::max<size_t>(slot_bytes, kPageAlignBytes), kPageAlignBytes));

    const size_t align_req =
        (slot_cap_ >= runtime::kGpuPageSize2M) ? runtime::kGpuPageSize2M : kPageAlignBytes;
    for (size_t s = 0; s < kSlots; ++s) {
      void* p = nullptr;
      if (::posix_memalign(&p, align_req, slot_cap_) != 0 || p == nullptr) {
        if (align_req != kPageAlignBytes) {
          if (::posix_memalign(&p, kPageAlignBytes, slot_cap_) != 0 || p == nullptr) {
            shutdown();
            return Result<void>::Err(ErrorCode::OUT_OF_MEMORY,
                                     "posix_memalign failed for double-buffered staging slot");
          }
        } else {
          shutdown();
          return Result<void>::Err(ErrorCode::OUT_OF_MEMORY,
                                   "posix_memalign failed for double-buffered staging slot");
        }
      }
      bufs_[s] = static_cast<uint8_t*>(p);
    }

    // Register both staging buffers via ExternalPointerGuard / backend import hook.
    runtime::ZeContext* ze_ctx = backend_ ? backend_->ze_context() : nullptr;
    for (size_t s = 0; s < kSlots; ++s) {
      if (ze_ctx != nullptr) {
        ext_guards_[s] = runtime::ExternalPointerGuard(ze_ctx, bufs_[s], slot_cap_);
      } else if (backend_ != nullptr) {
        backend_imported_[s] = backend_->import_staging_buffer(bufs_[s], slot_cap_);
      }
    }

    // Initialize Linux io_uring READ_FIXED when ARCJET_WEIGHT_IO_URING=1 (default ON).
    if (weight_io_uring_enabled()) {
      if (io_uring_.init(32u)) {
        (void)io_uring_.register_buffers({{bufs_[0], slot_cap_}, {bufs_[1], slot_cap_}});
      }
    }
    return Result<void>::Ok();
  }

  void shutdown() noexcept {
    // 1. Drain ALL in-flight async DMA copies FIRST!
    if (backend_ != nullptr) {
      (void)backend_->wait_async_all();
    }
    // 2. Unregister & close io_uring BEFORE releasing external pointers or freeing memory.
    io_uring_.close();
    // 3. Release ExternalPointerGuards / backend external pointer imports BEFORE free().
    for (size_t s = 0; s < kSlots; ++s) {
      ext_guards_[s].release();
      if (backend_imported_[s] && backend_ != nullptr && bufs_[s] != nullptr) {
        backend_->release_staging_buffer(bufs_[s]);
        backend_imported_[s] = false;
      }
    }
    // 4. Free host staging buffers LAST.
    for (size_t s = 0; s < kSlots; ++s) {
      if (bufs_[s] != nullptr) {
        std::free(bufs_[s]);
        bufs_[s] = nullptr;
      }
    }
    slot_cap_ = 0;
    backend_ = nullptr;
  }

  bool used_direct_io() const noexcept { return direct_ok_.load(std::memory_order_relaxed); }

  Result<void> stream_arena(uint64_t file_offset,
                            uint64_t byte_size,
                            uint8_t* dst_dev,
                            const std::vector<HostArenaPatch>& patches) {
    if (byte_size == 0) return Result<void>::Ok();
    const uint64_t aligned_bytes = byte_size & ~4095ULL;
    const uint64_t tail_bytes = byte_size - aligned_bytes;

    uint64_t off = 0;
    uint32_t chunk_idx = 0;
    while (off < aligned_bytes) {
      const uint32_t slot = chunk_idx & 1u;
      auto wr = backend_->wait_async_slot(slot);
      if (!wr.ok()) return wr;

      const size_t n =
          static_cast<size_t>(std::min<uint64_t>(aligned_bytes - off, slot_cap_));
      auto rr = read_slot(slot, bufs_[slot], n, file_offset + off);
      if (!rr.ok()) return rr;

      apply_host_patches_to_chunk(bufs_[slot], off, n, patches);

      auto sr = backend_->submit_async_copy(slot, dst_dev + off, bufs_[slot], n);
      if (!sr.ok()) return sr;

      off += n;
      ++chunk_idx;
    }

    if (tail_bytes > 0) {
      const uint32_t slot = chunk_idx & 1u;
      auto wr = backend_->wait_async_slot(slot);
      if (!wr.ok()) return wr;

      auto rr = pread_exact_buffered(fd_buffered_, bufs_[slot], static_cast<size_t>(tail_bytes),
                                     file_offset + aligned_bytes);
      if (!rr.ok()) return rr;
      advise_dontneed(fd_buffered_, file_offset + aligned_bytes, tail_bytes);
      apply_host_patches_to_chunk(bufs_[slot], aligned_bytes, static_cast<size_t>(tail_bytes),
                                  patches);

      auto sr = backend_->submit_async_copy(slot, dst_dev + aligned_bytes, bufs_[slot],
                                            static_cast<size_t>(tail_bytes));
      if (!sr.ok()) return sr;
    }

    return backend_->wait_async_all();
  }

 private:
  Result<void> read_slot(uint32_t slot, uint8_t* dst, size_t n, uint64_t offset) {
    if (io_uring_.is_ready()) {
      const bool use_direct = (fd_direct_ >= 0 && direct_ok_.load(std::memory_order_relaxed));
      const int fd = use_direct ? fd_direct_ : fd_buffered_;
      constexpr uint32_t kMaxIoUringReq = 16u * 1024u * 1024u;  // 16 MiB per SQE
      std::vector<runtime::IoUringReader::ReadReq> reqs;
      size_t done = 0;
      while (done < n) {
        const uint32_t take =
            static_cast<uint32_t>(std::min<size_t>(n - done, kMaxIoUringReq));
        runtime::IoUringReader::ReadReq req{};
        req.fd = fd;
        req.offset = offset + done;
        req.buf = dst + done;
        req.len = take;
        req.buf_index = static_cast<uint16_t>(slot);
        req.use_fixed = io_uring_.has_registered_buffers();
        reqs.push_back(req);
        done += take;
      }
      if (io_uring_.submit_and_wait_reads(reqs.data(), reqs.size())) {
        if (!use_direct) advise_dontneed(fd_buffered_, offset, n);
        return Result<void>::Ok();
      }
      // If io_uring failed even on buffered fd, close ring so subsequent chunks skip io_uring.
      if (!use_direct) {
        io_uring_.close();
      } else {
        // Retry once on buffered fd; if that also fails, disable io_uring permanently for this run.
        for (auto& r : reqs) r.fd = fd_buffered_;
        if (io_uring_.submit_and_wait_reads(reqs.data(), reqs.size())) {
          direct_ok_.store(false, std::memory_order_relaxed);
          advise_dontneed(fd_buffered_, offset, n);
          return Result<void>::Ok();
        }
        io_uring_.close();
      }
      // Fall through cleanly to pread
    }
    return pread_aligned_chunk(fd_direct_, fd_buffered_, direct_ok_, dst, n, offset);
  }

  WeightArenaBackend* backend_ = nullptr;
  int fd_direct_ = -1;
  int fd_buffered_ = -1;
  std::atomic<bool> direct_ok_{false};
  size_t slot_cap_ = 0;
  std::array<uint8_t*, kSlots> bufs_{nullptr, nullptr};
  std::array<runtime::ExternalPointerGuard, kSlots> ext_guards_{};
  std::array<bool, kSlots> backend_imported_{false, false};
  runtime::IoUringReader io_uring_{};
};

struct ResolvedTensorLoc {
  uint32_t dst_arena_id = 0;
  uint64_t dst_offset = 0;
  uint64_t expert_stride_bytes = 0;
};

struct DstArenaMeta {
  bool wanted = true;
  std::string role;
  uint16_t layer_start = 0;
  uint16_t layer_end = 0;
  uint64_t byte_size = 0;
  uint64_t src_file_offset = 0;  // Used by Path A
  uint32_t src_crc32c = 0;
  uint32_t layout_hash = 0;
  bool has_qsa_norms = false;
};

struct LoadPlanItem {
  size_t src_idx = 0;
  std::string name;
  uint8_t group_kind = 0;
  uint16_t layer_idx = 0;
  uint16_t exec_order = 0;
  uint32_t interleave_group = 0;
  uint64_t alignment = kArcjetTensorAlignment;
};

struct LoadUnit {
  uint8_t group_kind = 0;
  uint16_t layer_idx = 0;
  uint64_t alignment = kArcjetTensorAlignment;
  uint64_t block_bytes = 0;
  uint64_t joint_stride = 0;
  uint64_t num_experts = 0;
  uint32_t dst_arena_id = 0;
  uint64_t dst_block_off = 0;
  std::vector<size_t> item_indices;
  std::vector<uint64_t> sub_offsets;
  std::vector<uint64_t> exp_bytes;
};

}  // namespace

namespace detail {

struct WeightLoadPlan {
  bool container_locality = false;
  bool container_interleaved = false;
  bool want_repack_at_load = false;
  std::vector<DstArenaMeta> dst_arenas;
  std::vector<LoadPlanItem> items;
  std::vector<LoadUnit> units;
  std::vector<std::vector<size_t>> arena_unit_indices;
  std::unordered_map<std::string, ResolvedTensorLoc> resolved_map;
};

}  // namespace detail

namespace {

using WeightLoadPlan = detail::WeightLoadPlan;

Result<WeightLoadPlan> build_weight_load_plan(const pack::ArcjetReader& reader,
                                              bool load_mtp,
                                              bool exclude_backbone_routed_moe = false) {
  const auto& cfg = reader.config();
  const auto& src_arenas = reader.arenas();
  const auto& src_tensors = reader.tensors();
  if (src_arenas.empty()) {
    return Result<WeightLoadPlan>::Err(ErrorCode::CORRUPT_FORMAT, "No arenas in .arcjet file");
  }

  WeightLoadPlan plan{};
  plan.container_locality = (reader.header().flags & header_flags::kLocalityOrdered) != 0;
  plan.container_interleaved = (reader.header().flags & header_flags::kMoeExpertInterleaved) != 0;
  if (plan.container_interleaved && !plan.container_locality) {
    return Result<WeightLoadPlan>::Err(
        ErrorCode::CORRUPT_FORMAT,
        "Container sets kMoeExpertInterleaved without kLocalityOrdered (repack required)");
  }
  plan.want_repack_at_load =
      !plan.container_locality && !plan.container_interleaved && load_time_locality_enabled();
  if (exclude_backbone_routed_moe && !plan.want_repack_at_load) {
    std::vector<bool> has_non_moe(src_arenas.size(), false);
    std::vector<bool> has_moe(src_arenas.size(), false);
    for (const auto& t : src_tensors) {
      if (t.arena_id >= src_arenas.size()) continue;
      const std::string nm(t.name, ::strnlen(t.name, sizeof(t.name)));
      uint8_t gk = 0;
      uint16_t lid = 0, eo = 0;
      uint32_t ig = 0;
      classify_tensor_for_load(nm, cfg.num_hidden_layers, gk, lid, eo, ig);
      if (!load_mtp && gk == 3) continue;
      if (gk == 2) has_moe[t.arena_id] = true;
      else has_non_moe[t.arena_id] = true;
    }
    for (size_t i = 0; i < src_arenas.size(); ++i) {
      if (has_moe[i] && has_non_moe[i]) {
        plan.want_repack_at_load = true;
        break;
      }
    }
  }

  if (plan.container_interleaved) {
    const uint32_t max_l = load_mtp ? (cfg.num_hidden_layers + 1u) : cfg.num_hidden_layers;
    for (uint32_t l = 0; l < max_l; ++l) {
      const std::string pfx = "blk." + std::to_string(l) + ".";
      const auto* tg = reader.find_tensor(pfx + "ffn_gate_exps.weight");
      const auto* tu = reader.find_tensor(pfx + "ffn_up_exps.weight");
      const auto* td = reader.find_tensor(pfx + "ffn_down_exps.weight");
      if (!tg && !tu && !td) continue;
      if (!tg || !tu || !td) {
        return Result<WeightLoadPlan>::Err(
            ErrorCode::CORRUPT_FORMAT,
            "Incomplete interleaved MoE expert triplet at layer " + std::to_string(l) +
                " (repack required)");
      }
      if (tg->arena_id != tu->arena_id || tg->arena_id != td->arena_id || tg->shape[3] <= 1 ||
          tg->shape[3] != tu->shape[3] || tg->shape[3] != td->shape[3]) {
        return Result<WeightLoadPlan>::Err(
            ErrorCode::CORRUPT_FORMAT,
            "Mismatched interleaved MoE arena/stride metadata at layer " + std::to_string(l) +
                " (repack required)");
      }
    }
  }

  plan.resolved_map.reserve(src_tensors.size() * 2u);

  if (!plan.want_repack_at_load) {
    // Path A: Direct 1:1 arena streaming (compact to wanted arenas so load_mtp=false matches Path B).
    std::vector<bool> arena_has_dense(src_arenas.size(), false);
    std::vector<bool> arena_has_moe(src_arenas.size(), false);
    for (const auto& t : src_tensors) {
      if (t.arena_id >= src_arenas.size()) continue;
      const std::string nm(t.name, ::strnlen(t.name, sizeof(t.name)));
      uint8_t gk = 0;
      uint16_t lid = 0, eo = 0;
      uint32_t ig = 0;
      classify_tensor_for_load(nm, cfg.num_hidden_layers, gk, lid, eo, ig);
      if (gk == 1) arena_has_dense[t.arena_id] = true;
      if (gk == 2) arena_has_moe[t.arena_id] = true;
    }

    std::vector<int32_t> src_to_dst(src_arenas.size(), -1);
    plan.dst_arenas.reserve(src_arenas.size());
    for (size_t i = 0; i < src_arenas.size(); ++i) {
      const auto& ad = src_arenas[i];
      if (ad.byte_size > kArcjetMaxArenaBytes) {
        return Result<WeightLoadPlan>::Err(ErrorCode::CORRUPT_FORMAT,
                                           "Arena exceeds 2 GiB ADR-0002 limit");
      }
      const bool skip_pure_moe =
          exclude_backbone_routed_moe && arena_has_moe[i] && !arena_has_dense[i] && i != 0;
      const bool wanted =
          !skip_pure_moe && !(!load_mtp && ad.layer_start >= cfg.num_hidden_layers && ad.arena_id > 0);
      if (!wanted) continue;
      std::string role = "legacy";
      if (i == 0) role = "globals";
      else if (ad.layer_start >= cfg.num_hidden_layers) role = "mtp";
      else if (plan.container_locality && arena_has_dense[i] && !arena_has_moe[i]) role = "dense-hot";
      else if (plan.container_locality && arena_has_moe[i] && !arena_has_dense[i]) role = "moe-experts";

      src_to_dst[i] = static_cast<int32_t>(plan.dst_arenas.size());
      plan.dst_arenas.push_back(
          {true, role, ad.layer_start, ad.layer_end, ad.byte_size, ad.file_offset, ad.crc32c, 0u,
           false});
    }

    std::vector<std::vector<size_t>> dst_arena_tensors(plan.dst_arenas.size());
    for (size_t ti = 0; ti < src_tensors.size(); ++ti) {
      const auto& t = src_tensors[ti];
      if (t.arena_id >= src_to_dst.size() || src_to_dst[t.arena_id] < 0) continue;
      const uint32_t dst_aid = static_cast<uint32_t>(src_to_dst[t.arena_id]);
      const std::string nm(t.name, ::strnlen(t.name, sizeof(t.name)));
      uint64_t stride = 0;
      if (t.ndim == 3) {
        stride =
            (t.shape[3] > 1) ? t.shape[3] : ((t.shape[0] > 0) ? (t.byte_size / t.shape[0]) : 0);
      }
      plan.resolved_map[nm] = {dst_aid, t.arena_offset, stride};
      dst_arena_tensors[dst_aid].push_back(ti);
      if (nm.size() >= 18 &&
          (nm.compare(nm.size() - 18, 18, "attn_q_norm.weight") == 0 ||
           nm.compare(nm.size() - 18, 18, "attn_k_norm.weight") == 0)) {
        plan.dst_arenas[dst_aid].has_qsa_norms = true;
      }
    }
    for (size_t aid = 0; aid < plan.dst_arenas.size(); ++aid) {
      auto& tids = dst_arena_tensors[aid];
      std::sort(tids.begin(), tids.end(), [&](size_t a, size_t b) {
        if (src_tensors[a].arena_offset != src_tensors[b].arena_offset) {
          return src_tensors[a].arena_offset < src_tensors[b].arena_offset;
        }
        return std::strncmp(src_tensors[a].name, src_tensors[b].name,
                            sizeof(ArcjetTensorDesc::name)) < 0;
      });
      uint32_t lh = 0;
      for (size_t ti : tids) {
        const auto& t = src_tensors[ti];
        lh = pack::crc32c(t.name, ::strnlen(t.name, sizeof(t.name)), lh);
        const uint64_t meta[11] = {t.dtype,        t.layout,   t.ndim,        t.quant_group_size,
                                   t.reserved,     t.shape[0], t.shape[1],    t.shape[2],
                                   t.shape[3],     t.arena_offset, t.byte_size};
        lh = pack::crc32c(meta, sizeof(meta), lh);
      }
      plan.dst_arenas[aid].layout_hash = lh;
    }
    return Result<WeightLoadPlan>::Ok(std::move(plan));
  }

  // Path B: Load-time deterministic locality repacking for legacy containers.
  plan.items.reserve(src_tensors.size());
  for (size_t i = 0; i < src_tensors.size(); ++i) {
    const auto& t = src_tensors[i];
    const std::string nm(t.name, ::strnlen(t.name, sizeof(t.name)));
    uint8_t gk = 0;
    uint16_t lid = 0, eo = 0;
    uint32_t ig = 0;
    classify_tensor_for_load(nm, cfg.num_hidden_layers, gk, lid, eo, ig);
    if (!load_mtp && gk == 3) continue;
    if (exclude_backbone_routed_moe && gk == 2) continue;
    const uint64_t al = (t.layout == static_cast<uint16_t>(ArcjetLayout::ROW_MAJOR))
                            ? kArcjetTensorAlignment
                            : kArcjetXmxTensorAlignment;
    plan.items.push_back({i, nm, gk, lid, eo, (t.ndim == 3) ? ig : 0u, al});
  }

  std::stable_sort(plan.items.begin(), plan.items.end(),
                   [](const LoadPlanItem& a, const LoadPlanItem& b) {
                     if (a.group_kind != b.group_kind) return a.group_kind < b.group_kind;
                     if (a.layer_idx != b.layer_idx) return a.layer_idx < b.layer_idx;
                     if (a.interleave_group != b.interleave_group) {
                       return a.interleave_group < b.interleave_group;
                     }
                     if (a.exec_order != b.exec_order) return a.exec_order < b.exec_order;
                     return a.name < b.name;
                   });

  plan.units.reserve(plan.items.size());
  for (size_t i = 0; i < plan.items.size();) {
    const auto& it0 = plan.items[i];
    if (it0.interleave_group > 0) {
      size_t j = i;
      while (j < plan.items.size() && plan.items[j].group_kind == it0.group_kind &&
             plan.items[j].layer_idx == it0.layer_idx &&
             plan.items[j].interleave_group == it0.interleave_group) {
        ++j;
      }
      const auto& t0 = src_tensors[it0.src_idx];
      const uint64_t E = t0.shape[0];
      bool can_interleave = (j - i >= 2) && (t0.ndim == 3) && (E > 0);
      uint64_t cursor = 0;
      std::vector<uint64_t> sub_offs;
      std::vector<uint64_t> ebs;
      if (can_interleave) {
        for (size_t k = i; k < j; ++k) {
          const auto& tk = src_tensors[plan.items[k].src_idx];
          if (tk.ndim != 3 || tk.shape[0] != E || (tk.byte_size % E) != 0) {
            can_interleave = false;
            break;
          }
          const uint64_t eb = tk.byte_size / E;
          const uint64_t so = align_up_u64(cursor, kArcjetXmxTensorAlignment);
          sub_offs.push_back(so);
          ebs.push_back(eb);
          cursor = so + eb;
        }
      }
      const uint64_t jstride = align_up_u64(cursor, kArcjetXmxTensorAlignment);
      if (can_interleave && jstride > 0 && E <= kArcjetMaxArenaBytes / jstride) {
        LoadUnit u{};
        u.group_kind = it0.group_kind;
        u.layer_idx = it0.layer_idx;
        u.alignment = kArcjetXmxTensorAlignment;
        u.joint_stride = jstride;
        u.num_experts = E;
        u.block_bytes = E * jstride;
        for (size_t k = i; k < j; ++k) u.item_indices.push_back(k);
        u.sub_offsets = std::move(sub_offs);
        u.exp_bytes = std::move(ebs);
        plan.units.push_back(std::move(u));
        i = j;
        continue;
      }
    }
    LoadUnit u{};
    u.group_kind = it0.group_kind;
    u.layer_idx = it0.layer_idx;
    u.alignment = it0.alignment;
    u.block_bytes = src_tensors[it0.src_idx].byte_size;
    u.item_indices.push_back(i);
    u.sub_offsets.push_back(0);
    plan.units.push_back(std::move(u));
    ++i;
  }

  auto role_for_gk = [](uint8_t gk) -> std::string {
    switch (gk) {
      case 0: return "globals";
      case 1: return "dense-hot";
      case 2: return "moe-experts";
      case 3: return "mtp";
      default: return "other";
    }
  };

  auto start_dst_arena = [&](uint8_t gk, uint16_t layer) -> uint32_t {
    const uint32_t id = static_cast<uint32_t>(plan.dst_arenas.size());
    plan.dst_arenas.push_back({true, role_for_gk(gk), layer, layer, 0ULL, 0ULL, 0u, 0u, false});
    return id;
  };

  size_t pos = 0;
  while (pos < plan.units.size()) {
    const uint8_t gk = plan.units[pos].group_kind;
    uint64_t cursor = 0;
    uint32_t cur_aid = start_dst_arena(gk, plan.units[pos].layer_idx);
    const bool layer_grouped = (gk == 1 || gk == 2);

    while (pos < plan.units.size() && plan.units[pos].group_kind == gk) {
      if (layer_grouped) {
        const uint16_t layer = plan.units[pos].layer_idx;
        size_t end_p = pos;
        uint64_t sim = cursor;
        while (end_p < plan.units.size() && plan.units[end_p].group_kind == gk &&
               plan.units[end_p].layer_idx == layer) {
          sim = align_up_u64(sim, plan.units[end_p].alignment) + plan.units[end_p].block_bytes;
          ++end_p;
        }
        if (cursor > 0 && align_up_u64(sim, kArcjetTensorAlignment) > kArcjetMaxArenaBytes) {
          cur_aid = start_dst_arena(gk, layer);
          cursor = 0;
        }
      }
      const uint16_t cur_layer = plan.units[pos].layer_idx;
      while (pos < plan.units.size() && plan.units[pos].group_kind == gk &&
             (!layer_grouped || plan.units[pos].layer_idx == cur_layer)) {
        auto& u = plan.units[pos];
        uint64_t off = align_up_u64(cursor, u.alignment);
        uint64_t next_end = align_up_u64(off + u.block_bytes, kArcjetTensorAlignment);
        if (next_end > kArcjetMaxArenaBytes) {
          if (cursor == 0) {
            return Result<WeightLoadPlan>::Err(ErrorCode::CORRUPT_FORMAT,
                                               "Load-time unit exceeds 2 GiB ADR-0002 limit");
          }
          cur_aid = start_dst_arena(gk, u.layer_idx);
          cursor = 0;
          off = 0;
          next_end = align_up_u64(u.block_bytes, kArcjetTensorAlignment);
          if (next_end > kArcjetMaxArenaBytes) {
            return Result<WeightLoadPlan>::Err(ErrorCode::CORRUPT_FORMAT,
                                               "Load-time unit exceeds 2 GiB ADR-0002 limit");
          }
        }
        u.dst_arena_id = cur_aid;
        u.dst_block_off = off;
        plan.dst_arenas[cur_aid].layer_end =
            std::max(plan.dst_arenas[cur_aid].layer_end, u.layer_idx);
        cursor = off + u.block_bytes;
        plan.dst_arenas[cur_aid].byte_size = align_up_u64(cursor, kArcjetTensorAlignment);

        if (u.joint_stride == 0) {
          const auto& it = plan.items[u.item_indices[0]];
          const auto& st = src_tensors[it.src_idx];
          const uint64_t legacy_stride =
              (st.ndim == 3 && st.shape[0] > 0) ? (st.byte_size / st.shape[0]) : 0;
          plan.resolved_map[it.name] = {u.dst_arena_id, u.dst_block_off, legacy_stride};
        } else {
          for (size_t si = 0; si < u.item_indices.size(); ++si) {
            const auto& it = plan.items[u.item_indices[si]];
            plan.resolved_map[it.name] = {u.dst_arena_id, u.dst_block_off + u.sub_offsets[si],
                                          u.joint_stride};
          }
        }
        ++pos;
      }
    }
  }

  plan.arena_unit_indices.resize(plan.dst_arenas.size());
  for (size_t ui = 0; ui < plan.units.size(); ++ui) {
    plan.arena_unit_indices[plan.units[ui].dst_arena_id].push_back(ui);
  }
  for (size_t aid = 0; aid < plan.dst_arenas.size(); ++aid) {
    uint32_t lh = 0;
    uint32_t cc = 0;
    for (size_t ui : plan.arena_unit_indices[aid]) {
      const auto& u = plan.units[ui];
      for (size_t si = 0; si < u.item_indices.size(); ++si) {
        const auto& it = plan.items[u.item_indices[si]];
        const auto& st = src_tensors[it.src_idx];
        lh = pack::crc32c(it.name.data(), it.name.size(), lh);
        const uint64_t meta[12] = {st.dtype,
                                   st.layout,
                                   st.ndim,
                                   st.quant_group_size,
                                   st.reserved,
                                   st.shape[0],
                                   st.shape[1],
                                   st.shape[2],
                                   st.shape[3],
                                   u.dst_block_off + u.sub_offsets[si],
                                   st.byte_size,
                                   u.joint_stride};
        lh = pack::crc32c(meta, sizeof(meta), lh);
        cc = pack::crc32c(&st.crc32c, sizeof(st.crc32c), cc);
        if (it.name.size() >= 18 &&
            (it.name.compare(it.name.size() - 18, 18, "attn_q_norm.weight") == 0 ||
             it.name.compare(it.name.size() - 18, 18, "attn_k_norm.weight") == 0)) {
          plan.dst_arenas[aid].has_qsa_norms = true;
        }
      }
    }
    plan.dst_arenas[aid].layout_hash = lh;
    plan.dst_arenas[aid].src_crc32c = cc;
  }
  return Result<WeightLoadPlan>::Ok(std::move(plan));
}

struct ResolvedWeightsViews {
  uint32_t indexer_n_heads = Qwen4Config::indexer_n_heads;
  uint32_t indexer_head_dim = Qwen4Config::indexer_head_dim;
  uint32_t ple_embed_dim = Qwen4Config::ple_embed_dim;
  xe::QuantMatrixView tok_embd{};
  HcLayerWeights hc_head{};
  xe::QuantMatrixView lm_head{};
  PleLayerWeights ple{};
  std::vector<BackboneLayerWeights> layers;
  MtpLayerWeights mtp{};
  ArcjetTensorDesc lm_head_desc{};
};

/// Resolves typed pointers/views against `arena_bases` (or validates schema when `dry_run == true`
/// using synthetic non-null arena base sentinels so `can_reload_in_place` never mutates live memory).
Result<ResolvedWeightsViews> resolve_views_from_plan(const pack::ArcjetReader& reader,
                                                     const WeightLoadPlan& plan,
                                                     const std::vector<void*>& arena_bases,
                                                     bool load_mtp,
                                                     bool dry_run,
                                                     bool skip_backbone_routed_moe = false) {
  const auto& cfg = reader.config();
  if (cfg.full_attention_interval == 0) {
    return Result<ResolvedWeightsViews>::Err(ErrorCode::CORRUPT_FORMAT,
                                             "Invalid full_attention_interval == 0");
  }

  auto dev_ptr_of = [&](const ArcjetTensorDesc* td) -> const void* {
    if (!td) return nullptr;
    const std::string nm(td->name, ::strnlen(td->name, sizeof(td->name)));
    auto it = plan.resolved_map.find(nm);
    if (it == plan.resolved_map.end()) return nullptr;
    const uint32_t aid = it->second.dst_arena_id;
    if (aid >= plan.dst_arenas.size() || !plan.dst_arenas[aid].wanted) return nullptr;
    if (dry_run) {
      return reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(aid + 1u) << 40) +
             it->second.dst_offset;
    }
    if (aid >= arena_bases.size() || !arena_bases[aid]) return nullptr;
    return static_cast<const uint8_t*>(arena_bases[aid]) + it->second.dst_offset;
  };

  auto require_f32 = [&](const std::string& name, const float*& out) -> Result<void> {
    const auto* td = reader.find_tensor(name);
    if (!td) {
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "Missing required FP32 tensor: " + name);
    }
    if (static_cast<ArcjetDType>(td->dtype) != ArcjetDType::FP32) {
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "Expected FP32 dtype for: " + name);
    }
    const void* p = dev_ptr_of(td);
    if (!p) {
      return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "Arena not loaded for: " + name);
    }
    out = static_cast<const float*>(p);
    return Result<void>::Ok();
  };

  auto unpack_mat_view = [&](const ArcjetTensorDesc* td,
                             xe::QuantMatrixView& out,
                             uint32_t default_seed_id,
                             bool allow_rotation) -> Result<void> {
    xe::QuantMatrixView v{};
    v.data = dev_ptr_of(td);
    v.dtype = static_cast<ArcjetDType>(td->dtype);
    v.group_size = td->quant_group_size;
    const std::string nm(td->name, ::strnlen(td->name, sizeof(td->name)));
    if (td->ndim == 3) {
      v.rows = static_cast<uint32_t>(td->shape[1]);
      v.cols = static_cast<uint32_t>(td->shape[2]);
      auto it = plan.resolved_map.find(nm);
      if (it != plan.resolved_map.end() && it->second.expert_stride_bytes > 0) {
        v.expert_stride_bytes = it->second.expert_stride_bytes;
      } else {
        v.expert_stride_bytes = (td->shape[0] > 0) ? (td->byte_size / td->shape[0]) : 0;
      }
    } else {
      v.rows = static_cast<uint32_t>(td->shape[0]);
      v.cols = static_cast<uint32_t>(td->shape[1]);
      v.expert_stride_bytes = 0;
    }
    if (v.dtype == ArcjetDType::W4_XE) {
      const uint64_t per_mat =
          (td->ndim == 3 && td->shape[0] > 0) ? (td->byte_size / td->shape[0]) : td->byte_size;
      const uint64_t zp_sz = w4_expected_bytes(v.rows, v.cols, v.group_size, true);
      v.has_zero_point = (per_mat == zp_sz);
      v.scale_word_zp = (td->reserved & pack::kTensorFlagScaleWordZp) != 0u;
      if (v.has_zero_point && v.scale_word_zp) {
        return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                                 "Conflicting Plane-3 and scale-word ZP flags on: " + nm);
      }
      if (v.scale_word_zp) {
        const uint64_t sym_sz = w4_expected_bytes(v.rows, v.cols, v.group_size, false);
        if (per_mat != sym_sz) {
          return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                                   "Scale-word ZP W4_XE tensor size mismatch on: " + nm);
        }
      }
    } else if (v.dtype == ArcjetDType::W6_XE || v.dtype == ArcjetDType::W5_XE) {
      v.has_zero_point = (td->reserved & pack::kTensorFlagHasZeroPoint) != 0u;
    }
    if (!try_unpack_tensor_rotation_flags(td->reserved, default_seed_id, v.rotation)) {
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                               "Unknown rotation kind in ArcjetTensorDesc::reserved for: " + nm);
    }
    if (!allow_rotation && v.rotation.enabled()) {
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                               "Rotation metadata forbidden on exempt tensor: " + nm);
    }
    if (!v.data) {
      return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "Arena not loaded for: " + nm);
    }
    out = v;
    return Result<void>::Ok();
  };

  auto require_mat = [&](const std::string& name,
                         xe::QuantMatrixView& out,
                         uint32_t default_seed_id = 0u,
                         bool allow_rotation = false) -> Result<void> {
    const auto* td = reader.find_tensor(name);
    if (!td) {
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                               "Missing required matrix tensor: " + name);
    }
    return unpack_mat_view(td, out, default_seed_id, allow_rotation);
  };

  ResolvedWeightsViews out{};
  auto r = require_mat("token_embd.weight", out.tok_embd);
  if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
  r = require_mat("output.weight", out.lm_head);
  if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
  if (const auto* lm_td = reader.find_tensor("output.weight")) {
    out.lm_head_desc = *lm_td;
  }

  {
    const auto* n_td = reader.find_tensor("output_hc_norm.weight");
    if (!n_td) n_td = reader.find_tensor("hc_head_norm.weight");
    const auto* d_td = reader.find_tensor("output_hc_down.weight");
    if (!d_td) d_td = reader.find_tensor("hc_head_down.weight");
    const auto* u_td = reader.find_tensor("output_hc_up.weight");
    if (!u_td) u_td = reader.find_tensor("hc_head_up.weight");
    if (!n_td || !d_td || !u_td) {
      return Result<ResolvedWeightsViews>::Err(ErrorCode::CORRUPT_FORMAT,
                                               "Missing output_hc_{norm,down,up}.weight");
    }
    if (static_cast<ArcjetDType>(n_td->dtype) != ArcjetDType::FP32) {
      return Result<ResolvedWeightsViews>::Err(ErrorCode::CORRUPT_FORMAT,
                                               "Expected FP32 dtype for output_hc_norm.weight");
    }
    out.hc_head.w_norm = static_cast<const float*>(dev_ptr_of(n_td));
    out.hc_head.fused_down_inject = false;
    r = unpack_mat_view(d_td, out.hc_head.w_down, 0u, /*allow_rotation=*/false);
    if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
    r = unpack_mat_view(u_td, out.hc_head.w_up, 0u, /*allow_rotation=*/false);
    if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
    if (!out.hc_head.w_norm) {
      return Result<ResolvedWeightsViews>::Err(ErrorCode::INTERNAL_ERROR,
                                               "Arena not loaded for output_hc head");
    }
  }

  auto load_hc_subblock = [&](const std::string& prefix,
                              HcLayerWeights& hc,
                              uint32_t down_seed_id,
                              uint32_t up_seed_id,
                              bool allow_rotation) -> Result<void> {
    auto rc = require_f32(prefix + "_norm.weight", hc.w_norm);
    if (!rc.ok()) return rc;
    if (const auto* di = reader.find_tensor(prefix + "_down_inject.weight")) {
      hc.fused_down_inject = true;
      rc = unpack_mat_view(di, hc.w_down_inject, down_seed_id, allow_rotation);
      if (!rc.ok()) return rc;
    } else {
      hc.fused_down_inject = false;
      rc = require_mat(prefix + "_down.weight", hc.w_down, down_seed_id, allow_rotation);
      if (!rc.ok()) return rc;
      rc = require_mat(prefix + "_inject.weight", hc.w_inject, down_seed_id, allow_rotation);
      if (!rc.ok()) return rc;
    }
    return require_mat(prefix + "_up.weight", hc.w_up, up_seed_id, allow_rotation);
  };

  out.layers.resize(cfg.num_hidden_layers);
  bool found_qsa_dims = false;

  for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
    const std::string pfx = "blk." + std::to_string(l) + ".";
    auto& lw = out.layers[l];
    lw.is_qsa = ((l % cfg.full_attention_interval) == (cfg.full_attention_interval - 1u));

    const uint32_t seed_c1 = rotation_derive_seed(rotation_site_tag::kSiteC1, l);
    const uint32_t seed_c2 = rotation_derive_seed(rotation_site_tag::kSiteC2, l);
    const uint32_t seed_d_attn = rotation_derive_seed(rotation_site_tag::kSiteDAttn, l);
    const uint32_t seed_d_ffn = rotation_derive_seed(rotation_site_tag::kSiteDFfn, l);
    const uint32_t seed_a = rotation_derive_seed(rotation_site_tag::kSiteA, l);
    const uint32_t seed_b_moe = rotation_derive_seed(rotation_site_tag::kSiteBMoe, l);
    const uint32_t seed_b_sh = rotation_derive_seed(rotation_site_tag::kSiteBShared, l);
    const uint32_t seed_e = rotation_derive_seed(rotation_site_tag::kSiteE, l);

    r = load_hc_subblock(pfx + "hc_attn", lw.hc_attn, seed_c1, seed_d_attn,
                         /*allow_rotation=*/true);
    if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
    r = load_hc_subblock(pfx + "hc_ffn", lw.hc_ffn, seed_c2, seed_d_ffn,
                         /*allow_rotation=*/true);
    if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());

    if (l == cfg.ple_layer_id && reader.find_tensor(pfx + "ple_key.weight") != nullptr) {
      out.ple.present = true;
      r = require_mat(pfx + "ple_key.weight", out.ple.w_key, 0u, /*allow_rotation=*/false);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      r = require_mat(pfx + "ple_value.weight", out.ple.w_value, 0u, /*allow_rotation=*/false);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      r = require_f32(pfx + "ple_norm_key.weight", out.ple.w_norm_key);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      r = require_f32(pfx + "ple_norm_query.weight", out.ple.w_norm_query);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      r = require_f32(pfx + "ple_norm_conv.weight", out.ple.w_norm_conv);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      r = require_f32(pfx + "ple_conv1d.weight", out.ple.w_conv);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      out.ple_embed_dim = out.ple.w_value.cols;
    }

    if (lw.is_qsa) {
      auto& q = lw.qsa;
      r = require_mat(pfx + "attn_q.weight", q.wq, seed_c1, /*allow_rotation=*/true);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      r = require_mat(pfx + "attn_k.weight", q.wk, seed_c1, /*allow_rotation=*/true);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      r = require_mat(pfx + "attn_v.weight", q.wv, seed_c1, /*allow_rotation=*/true);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      r = require_mat(pfx + "attn_output.weight", q.wo, seed_e, /*allow_rotation=*/true);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      r = require_f32(pfx + "attn_q_norm.weight", q.q_norm);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      r = require_f32(pfx + "attn_k_norm.weight", q.k_norm);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      r = require_mat(pfx + "indexer.q_proj.weight", q.idx_q_proj, seed_c1,
                      /*allow_rotation=*/true);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      r = require_mat(pfx + "indexer.k_proj.weight", q.idx_k_proj, seed_c1,
                      /*allow_rotation=*/true);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      r = require_f32(pfx + "indexer.q_norm.weight", q.idx_q_norm);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      r = require_f32(pfx + "indexer.k_norm.weight", q.idx_k_norm);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());

      if (!found_qsa_dims && q.idx_k_proj.rows > 0) {
        out.indexer_head_dim = q.idx_k_proj.rows;
        out.indexer_n_heads = q.idx_q_proj.rows / q.idx_k_proj.rows;
        found_qsa_dims = true;
      }
    } else {
      auto& dn = lw.deltanet;
      if (const auto* qkvz = reader.find_tensor(pfx + "attn_qkv_gate.weight")) {
        dn.fused_qkvz = true;
        r = unpack_mat_view(qkvz, dn.w_qkvz, seed_c1, /*allow_rotation=*/true);
        if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      } else {
        dn.fused_qkvz = false;
        r = require_mat(pfx + "attn_qkv.weight", dn.w_qkv, seed_c1, /*allow_rotation=*/true);
        if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
        r = require_mat(pfx + "attn_gate.weight", dn.w_z, seed_c1, /*allow_rotation=*/true);
        if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      }

      if (const auto* ba = reader.find_tensor(pfx + "ssm_beta_alpha.weight")) {
        dn.fused_ba = true;
        r = unpack_mat_view(ba, dn.w_beta_alpha, seed_c1, /*allow_rotation=*/true);
        if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      } else {
        dn.fused_ba = false;
        r = require_mat(pfx + "ssm_beta.weight", dn.w_beta, seed_c1, /*allow_rotation=*/true);
        if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
        r = require_mat(pfx + "ssm_alpha.weight", dn.w_alpha, seed_c1, /*allow_rotation=*/true);
        if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      }

      r = require_f32(pfx + "ssm_dt.bias", dn.dt_bias);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      r = require_f32(pfx + "ssm_a", dn.ssm_a);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      r = require_f32(pfx + "ssm_conv1d.weight", dn.w_conv);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      r = require_f32(pfx + "ssm_norm.weight", dn.ssm_norm);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      if (const auto* ssm_norm_td = reader.find_tensor(pfx + "ssm_norm.weight")) {
        uint64_t shape_elems = 1ULL;
        if (ssm_norm_td->ndim == 0u || ssm_norm_td->ndim > 4u) {
          shape_elems = 0ULL;
        } else {
          for (uint8_t d = 0u; d < ssm_norm_td->ndim; ++d) {
            if (ssm_norm_td->shape[d] == 0ULL) {
              shape_elems = 0ULL;
              break;
            }
            if (shape_elems > UINT64_MAX / ssm_norm_td->shape[d]) {
              shape_elems = 0ULL;
              break;
            }
            shape_elems *= ssm_norm_td->shape[d];
          }
        }
        if ((ssm_norm_td->byte_size % sizeof(float)) != 0ULL) {
          return Result<ResolvedWeightsViews>::Err(
              ErrorCode::CORRUPT_FORMAT,
              "Unaligned byte_size on " + pfx + "ssm_norm.weight: " +
                  std::to_string(ssm_norm_td->byte_size));
        }
        const uint64_t byte_elems = ssm_norm_td->byte_size / sizeof(float);
        const uint64_t dv = cfg.deltanet_head_v_dim;
        const uint64_t v_dim = static_cast<uint64_t>(cfg.deltanet_num_v_heads) * dv;
        if (shape_elems == v_dim && byte_elems == v_dim && cfg.deltanet_num_v_heads > 1u) {
          dn.ssm_norm_untied = true;
        } else if (shape_elems == dv && byte_elems == dv) {
          dn.ssm_norm_untied = false;
        } else {
          return Result<ResolvedWeightsViews>::Err(
              ErrorCode::CORRUPT_FORMAT,
              "Unexpected ssm_norm.weight shape on " + pfx + ": shape_elems=" +
                  std::to_string(shape_elems) + ", byte_elems=" + std::to_string(byte_elems) +
                  ", expected " + std::to_string(dv) + " or " + std::to_string(v_dim));
        }
      }
      r = require_mat(pfx + "ssm_out.weight", dn.w_out, seed_a, /*allow_rotation=*/true);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
    }

    auto& moe = lw.moe;
    r = require_mat(pfx + "ffn_gate_inp.weight", moe.w_router, seed_c2, /*allow_rotation=*/true);
    if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
    if (!skip_backbone_routed_moe) {
      r = require_mat(pfx + "ffn_gate_exps.weight", moe.w_exp_gate, seed_c2,
                      /*allow_rotation=*/true);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      r = require_mat(pfx + "ffn_up_exps.weight", moe.w_exp_up, seed_c2, /*allow_rotation=*/true);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      r = require_mat(pfx + "ffn_down_exps.weight", moe.w_exp_down, seed_b_moe,
                      /*allow_rotation=*/true);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
    }
    r = require_f32(pfx + "ffn_gate_inp_shexp.weight", moe.w_sh_gate_scalar);
    if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
    r = require_mat(pfx + "ffn_gate_shexp.weight", moe.w_sh_gate, seed_c2,
                    /*allow_rotation=*/true);
    if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
    r = require_mat(pfx + "ffn_up_shexp.weight", moe.w_sh_up, seed_c2, /*allow_rotation=*/true);
    if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
    r = require_mat(pfx + "ffn_down_shexp.weight", moe.w_sh_down, seed_b_sh,
                    /*allow_rotation=*/true);
    if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());

    // Enforce Qwen4-35B-A3B per-site (RotationKind, signs_online) and coupled-site invariants
    // at load time so corrupt or mismatched .arcjet containers always fail closed.
    auto check_site = [&](const TensorRotationMeta& m, RotationKind exp_kind, bool exp_online,
                          const char* site_label) -> Result<void> {
      if (!m.enabled()) return Result<void>::Ok();
      if (m.kind != exp_kind || m.signs_online != exp_online) {
        return Result<void>::Err(
            ErrorCode::CORRUPT_FORMAT,
            "Invalid rotation kind/signs_online on " + pfx + site_label);
      }
      return Result<void>::Ok();
    };
    auto check_hc = [&](const HcLayerWeights& hc, const char* tag,
                        TensorRotationMeta& c3_out) -> Result<void> {
      if (!hc.fused_down_inject && hc.w_down.rotation != hc.w_inject.rotation) {
        return Result<void>::Err(
            ErrorCode::CORRUPT_FORMAT,
            "Mismatched rotation metadata on split " + pfx + tag + "_{down,inject}");
      }
      c3_out = hc.fused_down_inject ? hc.w_down_inject.rotation : hc.w_down.rotation;
      auto rc = check_site(c3_out, RotationKind::FWHT_2048, /*exp_online=*/false,
                           (std::string(tag) + "_down").c_str());
      if (!rc.ok()) return rc;
      return check_site(hc.w_up.rotation, RotationKind::FWHT_256, /*exp_online=*/true,
                        (std::string(tag) + "_up").c_str());
    };

    TensorRotationMeta c3_attn{};
    r = check_hc(lw.hc_attn, "hc_attn", c3_attn);
    if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
    TensorRotationMeta c3_ffn{};
    r = check_hc(lw.hc_ffn, "hc_ffn", c3_ffn);
    if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());

    if (lw.is_qsa) {
      const auto& q = lw.qsa;
      const TensorRotationMeta c1 = q.wq.rotation;
      r = check_site(c1, RotationKind::FWHT_2048, /*exp_online=*/false, "qsa(c1)");
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      if (q.wk.rotation != c1 || q.wv.rotation != c1 || q.idx_q_proj.rotation != c1 ||
          q.idx_k_proj.rotation != c1) {
        return Result<ResolvedWeightsViews>::Err(
            ErrorCode::CORRUPT_FORMAT,
            "Mismatched Site (c1) rotation metadata across QSA trunk consumers on " + pfx);
      }
      if (c3_attn.enabled() && !c1.enabled()) {
        return Result<ResolvedWeightsViews>::Err(
            ErrorCode::CORRUPT_FORMAT,
            "Site (c3) hc_attn rotation enabled without coupled Site (c1) attn trunk on " + pfx);
      }
      r = check_site(q.wo.rotation, RotationKind::FWHT_4096, /*exp_online=*/true, "attn_output(e)");
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
    } else {
      const auto& dn = lw.deltanet;
      const TensorRotationMeta c1 = dn.fused_qkvz ? dn.w_qkvz.rotation : dn.w_qkv.rotation;
      r = check_site(c1, RotationKind::FWHT_2048, /*exp_online=*/false, "deltanet(c1)");
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      if (!dn.fused_qkvz && dn.w_z.rotation != c1) {
        return Result<ResolvedWeightsViews>::Err(
            ErrorCode::CORRUPT_FORMAT,
            "Mismatched Site (c1) rotation metadata across attn_qkv/attn_gate on " + pfx);
      }
      const bool ba_matches =
          dn.fused_ba ? (dn.w_beta_alpha.rotation == c1)
                      : (dn.w_beta.rotation == c1 && dn.w_alpha.rotation == c1);
      if (!ba_matches) {
        return Result<ResolvedWeightsViews>::Err(
            ErrorCode::CORRUPT_FORMAT,
            "Mismatched Site (c1) rotation metadata on ssm_beta_alpha (Trap 4) on " + pfx);
      }
      if (c3_attn.enabled() && !c1.enabled()) {
        return Result<ResolvedWeightsViews>::Err(
            ErrorCode::CORRUPT_FORMAT,
            "Site (c3) hc_attn rotation enabled without coupled Site (c1) attn trunk on " + pfx);
      }
      r = check_site(dn.w_out.rotation, RotationKind::FWHT_4096, /*exp_online=*/false,
                     "ssm_out(a)");
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      if (dn.w_out.rotation.enabled() && !dn.ssm_norm_untied) {
        return Result<ResolvedWeightsViews>::Err(
            ErrorCode::CORRUPT_FORMAT,
            "Site (a) ssm_out rotation requires untied [4096] ssm_norm.weight (Trap 1) on " + pfx);
      }
    }

    const TensorRotationMeta c2 = moe.w_router.rotation;
    r = check_site(c2, RotationKind::FWHT_2048, /*exp_online=*/false, "ffn(c2)");
    if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
    if (moe.w_sh_gate.rotation != c2 || moe.w_sh_up.rotation != c2 ||
        (!skip_backbone_routed_moe &&
         (moe.w_exp_gate.rotation != c2 || moe.w_exp_up.rotation != c2))) {
      return Result<ResolvedWeightsViews>::Err(
          ErrorCode::CORRUPT_FORMAT,
          "Mismatched Site (c2) rotation metadata across FFN trunk consumers (Trap 5) on " + pfx);
    }
    if (c3_ffn.enabled() && !c2.enabled()) {
      return Result<ResolvedWeightsViews>::Err(
          ErrorCode::CORRUPT_FORMAT,
          "Site (c3) hc_ffn rotation enabled without coupled Site (c2) FFN trunk on " + pfx);
    }
    r = check_site(moe.w_sh_down.rotation, RotationKind::FWHT_512, /*exp_online=*/false,
                   "ffn_down_shexp(b)");
    if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
    if (!skip_backbone_routed_moe) {
      r = check_site(moe.w_exp_down.rotation, RotationKind::FWHT_512, /*exp_online=*/false,
                     "ffn_down_exps(b)");
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
    }
  }

  if (load_mtp) {
    const std::string mpfx = "blk." + std::to_string(cfg.num_hidden_layers) + ".";
    if (reader.find_tensor(mpfx + "nextn.eh_proj.weight") != nullptr) {
      out.mtp = MtpLayerWeights{};
      r = require_f32(mpfx + "nextn.enorm.weight", out.mtp.w_e_norm);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      r = require_f32(mpfx + "nextn.hnorm.weight", out.mtp.w_h_norm);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      r = require_mat(mpfx + "nextn.eh_proj.weight", out.mtp.w_eh_proj);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());

      r = load_hc_subblock(mpfx + "hc_attn", out.mtp.hc_attn, 0u, 0u, /*allow_rotation=*/false);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      r = load_hc_subblock(mpfx + "hc_ffn", out.mtp.hc_ffn, 0u, 0u, /*allow_rotation=*/false);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());

      auto& q = out.mtp.qsa;
      r = require_mat(mpfx + "attn_q.weight", q.wq);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      r = require_mat(mpfx + "attn_k.weight", q.wk);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      r = require_mat(mpfx + "attn_v.weight", q.wv);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      r = require_mat(mpfx + "attn_output.weight", q.wo);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      r = require_f32(mpfx + "attn_q_norm.weight", q.q_norm);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      r = require_f32(mpfx + "attn_k_norm.weight", q.k_norm);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      r = require_mat(mpfx + "indexer.q_proj.weight", q.idx_q_proj);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      r = require_mat(mpfx + "indexer.k_proj.weight", q.idx_k_proj);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      r = require_f32(mpfx + "indexer.q_norm.weight", q.idx_q_norm);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      r = require_f32(mpfx + "indexer.k_norm.weight", q.idx_k_norm);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());

      auto& moe = out.mtp.moe;
      r = require_mat(mpfx + "ffn_gate_inp.weight", moe.w_router);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      r = require_mat(mpfx + "ffn_gate_exps.weight", moe.w_exp_gate);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      r = require_mat(mpfx + "ffn_up_exps.weight", moe.w_exp_up);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      r = require_mat(mpfx + "ffn_down_exps.weight", moe.w_exp_down);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      r = require_f32(mpfx + "ffn_gate_inp_shexp.weight", moe.w_sh_gate_scalar);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      r = require_mat(mpfx + "ffn_gate_shexp.weight", moe.w_sh_gate);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      r = require_mat(mpfx + "ffn_up_shexp.weight", moe.w_sh_up);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      r = require_mat(mpfx + "ffn_down_shexp.weight", moe.w_sh_down);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());

      out.mtp.hc_head.fused_down_inject = false;
      r = require_f32(mpfx + "nextn.hc_head_norm.weight", out.mtp.hc_head.w_norm);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      r = require_mat(mpfx + "nextn.hc_head_down.weight", out.mtp.hc_head.w_down);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());
      r = require_mat(mpfx + "nextn.hc_head_up.weight", out.mtp.hc_head.w_up);
      if (!r.ok()) return Result<ResolvedWeightsViews>::Err(r.error(), r.message());

      out.mtp.present = true;
    }
  }

  return Result<ResolvedWeightsViews>::Ok(std::move(out));
}

bool configs_compatible_for_reload(const ArcjetModelConfig& a,
                                   const ArcjetModelConfig& b,
                                   bool load_mtp) noexcept {
  if (a.arch_id != b.arch_id || a.num_hidden_layers != b.num_hidden_layers ||
      a.hidden_size != b.hidden_size || a.vocab_size != b.vocab_size ||
      a.rms_norm_eps != b.rms_norm_eps || a.max_position_embeddings != b.max_position_embeddings ||
      a.full_attention_interval != b.full_attention_interval || a.hc_count != b.hc_count ||
      a.hc_lowrank != b.hc_lowrank || a.ple_layer_id != b.ple_layer_id ||
      a.deltanet_num_k_heads != b.deltanet_num_k_heads ||
      a.deltanet_head_k_dim != b.deltanet_head_k_dim ||
      a.deltanet_num_v_heads != b.deltanet_num_v_heads ||
      a.deltanet_head_v_dim != b.deltanet_head_v_dim ||
      a.qsa_num_attention_heads != b.qsa_num_attention_heads ||
      a.qsa_num_kv_heads != b.qsa_num_kv_heads || a.qsa_head_dim != b.qsa_head_dim ||
      a.qsa_rotary_dim != b.qsa_rotary_dim || a.qsa_rope_theta != b.qsa_rope_theta ||
      a.indexer_budget != b.indexer_budget || a.indexer_compress_ratio != b.indexer_compress_ratio ||
      a.num_experts != b.num_experts || a.num_experts_per_tok != b.num_experts_per_tok ||
      a.moe_intermediate_size != b.moe_intermediate_size ||
      a.shared_expert_intermediate_size != b.shared_expert_intermediate_size) {
    return false;
  }
  if (load_mtp && a.mtp_num_hidden_layers != b.mtp_num_hidden_layers) {
    return false;
  }
  return true;
}

bool mat_view_equal(const xe::QuantMatrixView& a, const xe::QuantMatrixView& b) noexcept {
  return a.data == b.data && a.dtype == b.dtype && a.rows == b.rows && a.cols == b.cols &&
         a.group_size == b.group_size && a.has_zero_point == b.has_zero_point &&
         a.scale_word_zp == b.scale_word_zp && a.expert_stride_bytes == b.expert_stride_bytes &&
         a.rotation == b.rotation;
}

bool hc_views_equal(const HcLayerWeights& a, const HcLayerWeights& b) noexcept {
  return a.w_norm == b.w_norm && a.fused_down_inject == b.fused_down_inject &&
         mat_view_equal(a.w_down_inject, b.w_down_inject) && mat_view_equal(a.w_down, b.w_down) &&
         mat_view_equal(a.w_inject, b.w_inject) && mat_view_equal(a.w_up, b.w_up);
}

bool dn_views_equal(const DeltaNetLayerWeights& a, const DeltaNetLayerWeights& b) noexcept {
  return a.fused_qkvz == b.fused_qkvz && mat_view_equal(a.w_qkvz, b.w_qkvz) &&
         mat_view_equal(a.w_qkv, b.w_qkv) && mat_view_equal(a.w_z, b.w_z) &&
         a.fused_ba == b.fused_ba && mat_view_equal(a.w_beta_alpha, b.w_beta_alpha) &&
         mat_view_equal(a.w_beta, b.w_beta) && mat_view_equal(a.w_alpha, b.w_alpha) &&
         a.dt_bias == b.dt_bias && a.ssm_a == b.ssm_a && a.w_conv == b.w_conv &&
         a.ssm_norm == b.ssm_norm && a.ssm_norm_untied == b.ssm_norm_untied &&
         mat_view_equal(a.w_out, b.w_out);
}

bool qsa_views_equal(const QsaLayerWeights& a, const QsaLayerWeights& b) noexcept {
  return mat_view_equal(a.wq, b.wq) && mat_view_equal(a.wk, b.wk) && mat_view_equal(a.wv, b.wv) &&
         mat_view_equal(a.wo, b.wo) && a.q_norm == b.q_norm && a.k_norm == b.k_norm &&
         mat_view_equal(a.idx_q_proj, b.idx_q_proj) && mat_view_equal(a.idx_k_proj, b.idx_k_proj) &&
         a.idx_q_norm == b.idx_q_norm && a.idx_k_norm == b.idx_k_norm;
}

bool moe_views_equal(const MoeLayerWeights& a, const MoeLayerWeights& b) noexcept {
  return mat_view_equal(a.w_router, b.w_router) && mat_view_equal(a.w_exp_gate, b.w_exp_gate) &&
         mat_view_equal(a.w_exp_up, b.w_exp_up) && mat_view_equal(a.w_exp_down, b.w_exp_down) &&
         a.w_sh_gate_scalar == b.w_sh_gate_scalar && mat_view_equal(a.w_sh_gate, b.w_sh_gate) &&
         mat_view_equal(a.w_sh_up, b.w_sh_up) && mat_view_equal(a.w_sh_down, b.w_sh_down);
}

bool ple_views_equal(const PleLayerWeights& a, const PleLayerWeights& b) noexcept {
  return a.present == b.present && mat_view_equal(a.w_key, b.w_key) &&
         mat_view_equal(a.w_value, b.w_value) && a.w_norm_key == b.w_norm_key &&
         a.w_norm_query == b.w_norm_query && a.w_norm_conv == b.w_norm_conv &&
         a.w_conv == b.w_conv;
}

bool mtp_views_equal(const MtpLayerWeights& a, const MtpLayerWeights& b) noexcept {
  return a.present == b.present && a.w_e_norm == b.w_e_norm && a.w_h_norm == b.w_h_norm &&
         mat_view_equal(a.w_eh_proj, b.w_eh_proj) && hc_views_equal(a.hc_attn, b.hc_attn) &&
         qsa_views_equal(a.qsa, b.qsa) && hc_views_equal(a.hc_ffn, b.hc_ffn) &&
         moe_views_equal(a.moe, b.moe) && hc_views_equal(a.hc_head, b.hc_head);
}

bool lm_head_desc_changed(const ArcjetTensorDesc& old_d,
                          bool had_old,
                          const ArcjetTensorDesc& new_d,
                          const xe::QuantMatrixView& old_v,
                          const xe::QuantMatrixView& new_v) noexcept {
  if (!had_old) return true;
  if (!mat_view_equal(old_v, new_v)) return true;
  if (old_d.crc32c != new_d.crc32c || old_d.dtype != new_d.dtype || old_d.layout != new_d.layout ||
      old_d.ndim != new_d.ndim || old_d.quant_group_size != new_d.quant_group_size ||
      old_d.reserved != new_d.reserved || old_d.byte_size != new_d.byte_size) {
    return true;
  }
  for (int i = 0; i < 4; ++i) {
    if (old_d.shape[i] != new_d.shape[i]) return true;
  }
  return false;
}

WeightArenaTelemetry build_arena_telemetry(const pack::ArcjetReader& reader,
                                           const WeightLoadPlan& plan,
                                           const std::vector<void*>& device_arenas,
                                           const std::vector<BackboneLayerWeights>& layers,
                                           WeightArenaBackend* backend,
                                           uint64_t shmem_total_before,
                                           uint64_t shmem_total_after,
                                           bool used_direct_io,
                                           bool loaded_in_place,
                                           uint32_t io_worker_threads,
                                           double load_wall_ms,
                                           double load_gbps) {
  const auto& cfg = reader.config();
  const auto& src_tensors = reader.tensors();

  WeightArenaTelemetry tel{};
  tel.valid = true;
  tel.container_locality_ordered = plan.container_locality;
  tel.container_moe_interleaved = plan.container_interleaved;
  tel.layout_mode =
      plan.container_locality
          ? "packed-locality"
          : (plan.want_repack_at_load ? "load-repacked-locality" : "legacy-scattered");
  tel.host_hugetlb_1g_free_pages = runtime::query_host_hugetlb_1g_free_pages();
  tel.used_direct_io = used_direct_io;
  tel.loaded_in_place = loaded_in_place;
  tel.io_worker_threads = io_worker_threads;
  tel.load_wall_ms = load_wall_ms;
  tel.load_gbps = load_gbps;

  uint64_t min_ps = std::numeric_limits<uint64_t>::max();
  uint64_t max_ps = 0;
  for (size_t i = 0; i < device_arenas.size(); ++i) {
    if (!device_arenas[i]) continue;
    const auto* ainfo = backend->get_arena_info(device_arenas[i]);
    WeightArenaEntryTelemetry ae{};
    ae.arena_index = static_cast<uint32_t>(i);
    if (i < plan.dst_arenas.size()) {
      ae.role = plan.dst_arenas[i].role;
      ae.layer_start = plan.dst_arenas[i].layer_start;
      ae.layer_end = plan.dst_arenas[i].layer_end;
      ae.requested_bytes = plan.dst_arenas[i].byte_size;
    }
    if (ainfo) {
      if (i >= plan.dst_arenas.size()) {
        ae.requested_bytes = ainfo->requested_bytes;
      }
      ae.mapped_bytes = ainfo->mapped_bytes;
      ae.page_size_bytes = ainfo->page_size_bytes;
      ae.shmem_huge_delta_bytes = ainfo->shmem_huge_delta_bytes;
      ae.resident = ainfo->resident;
      ae.used_virtual_mem = ainfo->used_virtual_mem;
    }
    if (ae.page_size_bytes > 0) {
      min_ps = std::min(min_ps, ae.page_size_bytes);
      max_ps = std::max(max_ps, ae.page_size_bytes);
    }
    tel.total_mapped_bytes += ae.mapped_bytes;
    tel.arenas.push_back(std::move(ae));
  }
  tel.total_shmem_huge_delta_bytes =
      (shmem_total_after > shmem_total_before) ? (shmem_total_after - shmem_total_before) : 0ULL;
  tel.min_arena_page_size_bytes = (min_ps == std::numeric_limits<uint64_t>::max()) ? 0 : min_ps;
  tel.max_arena_page_size_bytes = max_ps;

  uint64_t dense_lo = std::numeric_limits<uint64_t>::max();
  uint64_t dense_hi = 0;
  std::unordered_set<uint32_t> dense_arena_ids;
  for (const auto& t : src_tensors) {
    const std::string nm(t.name, ::strnlen(t.name, sizeof(t.name)));
    uint8_t gk = 0;
    uint16_t lid = 0, eo = 0;
    uint32_t ig = 0;
    classify_tensor_for_load(nm, cfg.num_hidden_layers, gk, lid, eo, ig);
    if (gk != 1) continue;
    auto it = plan.resolved_map.find(nm);
    if (it == plan.resolved_map.end() || it->second.dst_arena_id >= device_arenas.size() ||
        !device_arenas[it->second.dst_arena_id]) {
      continue;
    }
    dense_arena_ids.insert(it->second.dst_arena_id);
    const uint64_t addr =
        reinterpret_cast<uintptr_t>(device_arenas[it->second.dst_arena_id]) + it->second.dst_offset;
    dense_lo = std::min(dense_lo, addr);
    dense_hi = std::max(dense_hi, addr + t.byte_size);
  }
  tel.dense_hot_arena_count = static_cast<uint32_t>(dense_arena_ids.size());
  tel.dense_hot_va_span_bytes = (dense_hi > dense_lo) ? (dense_hi - dense_lo) : 0ULL;

  auto page_size_for_arena = [&](uint32_t aid) -> uint64_t {
    if (aid < device_arenas.size() && device_arenas[aid]) {
      if (const auto* info = backend->get_arena_info(device_arenas[aid]);
          info && info->page_size_bytes > 0) {
        return info->page_size_bytes;
      }
    }
    return runtime::kGpuPageSize2M;
  };

  auto dev_ptr_of = [&](const ArcjetTensorDesc* td) -> const void* {
    if (!td) return nullptr;
    const std::string nm(td->name, ::strnlen(td->name, sizeof(td->name)));
    auto it = plan.resolved_map.find(nm);
    if (it == plan.resolved_map.end()) return nullptr;
    const uint32_t aid = it->second.dst_arena_id;
    if (aid >= device_arenas.size() || !device_arenas[aid]) return nullptr;
    return static_cast<const uint8_t*>(device_arenas[aid]) + it->second.dst_offset;
  };

  double routed_pages_sum = 0.0;
  std::unordered_set<uint64_t> shared_router_pages;
  uint64_t moe_ps_recorded = 0;
  const uint32_t top_k = std::max<uint32_t>(cfg.num_experts_per_tok, 1u);

  for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
    const std::string pfx = "blk." + std::to_string(l) + ".";
    const auto* tg = reader.find_tensor(pfx + "ffn_gate_exps.weight");
    const auto* tu = reader.find_tensor(pfx + "ffn_up_exps.weight");
    const auto* td = reader.find_tensor(pfx + "ffn_down_exps.weight");
    if (tg && tu && td && tg->shape[0] > 0) {
      const auto it_g = plan.resolved_map.find(pfx + "ffn_gate_exps.weight");
      const uint64_t ps = (it_g != plan.resolved_map.end())
                              ? page_size_for_arena(it_g->second.dst_arena_id)
                              : runtime::kGpuPageSize2M;
      if (moe_ps_recorded == 0) moe_ps_recorded = ps;

      const uint32_t E = static_cast<uint32_t>(tg->shape[0]);
      const auto& moe = layers[l].moe;
      const uint64_t eb_g = (moe.w_exp_gate.expert_stride_bytes > 0)
                                ? std::min<uint64_t>(tg->byte_size / E, moe.w_exp_gate.expert_stride_bytes)
                                : (tg->byte_size / E);
      const uint64_t eb_u = (moe.w_exp_up.expert_stride_bytes > 0)
                                ? std::min<uint64_t>(tu->byte_size / E, moe.w_exp_up.expert_stride_bytes)
                                : (tu->byte_size / E);
      const uint64_t eb_d = (moe.w_exp_down.expert_stride_bytes > 0)
                                ? std::min<uint64_t>(td->byte_size / E, moe.w_exp_down.expert_stride_bytes)
                                : (td->byte_size / E);
      std::vector<runtime::StridedSliceRegion> regs = {
          {reinterpret_cast<uintptr_t>(moe.w_exp_gate.data), eb_g,
           moe.w_exp_gate.expert_stride_bytes},
          {reinterpret_cast<uintptr_t>(moe.w_exp_up.data), eb_u,
           moe.w_exp_up.expert_stride_bytes},
          {reinterpret_cast<uintptr_t>(moe.w_exp_down.data), eb_d,
           moe.w_exp_down.expert_stride_bytes},
      };
      routed_pages_sum += runtime::estimate_expected_distinct_pages(regs, E, top_k, ps);
    }

    const uint64_t dense_ps = (moe_ps_recorded > 0) ? moe_ps_recorded : runtime::kGpuPageSize2M;
    for (const char* suf : {"ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight",
                            "ffn_gate_shexp.weight", "ffn_up_shexp.weight",
                            "ffn_down_shexp.weight"}) {
      const std::string nm = pfx + suf;
      const auto* dt = reader.find_tensor(nm);
      const void* ptr = dev_ptr_of(dt);
      if (!dt || !ptr || dt->byte_size == 0) continue;
      const uint64_t lo = reinterpret_cast<uintptr_t>(ptr);
      const uint64_t hi = lo + dt->byte_size - 1ULL;
      for (uint64_t p = lo / dense_ps; p <= hi / dense_ps; ++p) {
        shared_router_pages.insert(p);
      }
    }
  }

  tel.moe_page_size_bytes = moe_ps_recorded;
  tel.moe_routed_pages_per_token = routed_pages_sum;
  tel.moe_shared_router_pages_per_token = static_cast<double>(shared_router_pages.size());
  tel.moe_total_pages_per_token =
      tel.moe_routed_pages_per_token + tel.moe_shared_router_pages_per_token;
  return tel;
}

struct StreamArenaSummary {
  uint32_t arenas_skipped = 0;
  uint64_t bytes_skipped = 0;
  uint64_t bytes_streamed = 0;
  bool used_direct_io = false;
  uint32_t io_threads = 1;
};

struct ArenaFingerprint {
  uint32_t crc32c = 0;
  uint64_t byte_size = 0;
  uint64_t content_offset = 0;
  uint32_t layout_hash = 0;
  bool has_qsa_norms = false;
  bool qk_smooth_folded = false;
  bool valid = false;
};

Result<std::vector<std::vector<HostArenaPatch>>> build_qk_smooth_patches(
    const pack::ArcjetReader& reader,
    const WeightLoadPlan& plan,
    bool load_mtp) {
  std::vector<std::vector<HostArenaPatch>> per_arena(plan.dst_arenas.size());
  const auto& cfg = reader.config();
  if (cfg.full_attention_interval == 0 || cfg.qsa_head_dim == 0) {
    return Result<std::vector<std::vector<HostArenaPatch>>>::Ok(std::move(per_arena));
  }

  auto fold_pair = [&](const std::string& pfx) -> Result<void> {
    const std::string qn = pfx + "attn_q_norm.weight";
    const std::string kn = pfx + "attn_k_norm.weight";
    const auto* qd = reader.find_tensor(qn);
    const auto* kd = reader.find_tensor(kn);
    if (!qd || !kd) return Result<void>::Ok();
    if (qd->byte_size != kd->byte_size || qd->byte_size != cfg.qsa_head_dim * sizeof(float)) {
      return Result<void>::Ok();
    }
    auto it_q = plan.resolved_map.find(qn);
    auto it_k = plan.resolved_map.find(kn);
    if (it_q == plan.resolved_map.end() || it_k == plan.resolved_map.end()) {
      return Result<void>::Ok();
    }
    std::vector<float> q_vec(cfg.qsa_head_dim);
    std::vector<float> k_vec(cfg.qsa_head_dim);
    auto rq = reader.read_tensor(qn, q_vec.data(), q_vec.size() * sizeof(float));
    if (!rq.ok()) return rq;
    auto rk = reader.read_tensor(kn, k_vec.data(), k_vec.size() * sizeof(float));
    if (!rk.ok()) return rk;

    std::vector<float> s(cfg.qsa_head_dim, 1.0f);
    compute_qk_smooth_factors(q_vec.data(), k_vec.data(), cfg.qsa_head_dim, s.data(),
                              cfg.qsa_rotary_dim);
    for (uint32_t j = 0; j < cfg.qsa_head_dim; ++j) {
      q_vec[j] *= s[j];
      k_vec[j] /= s[j];
    }

    HostArenaPatch pq{};
    pq.arena_offset = it_q->second.dst_offset;
    pq.bytes.resize(q_vec.size() * sizeof(float));
    std::memcpy(pq.bytes.data(), q_vec.data(), pq.bytes.size());
    per_arena[it_q->second.dst_arena_id].push_back(std::move(pq));

    HostArenaPatch pk{};
    pk.arena_offset = it_k->second.dst_offset;
    pk.bytes.resize(k_vec.size() * sizeof(float));
    std::memcpy(pk.bytes.data(), k_vec.data(), pk.bytes.size());
    per_arena[it_k->second.dst_arena_id].push_back(std::move(pk));
    return Result<void>::Ok();
  };

  for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
    if ((l % cfg.full_attention_interval) == (cfg.full_attention_interval - 1u)) {
      auto r = fold_pair("blk." + std::to_string(l) + ".");
      if (!r.ok()) return Result<std::vector<std::vector<HostArenaPatch>>>::Err(r.error(), r.message());
    }
  }
  if (load_mtp) {
    auto r = fold_pair("blk." + std::to_string(cfg.num_hidden_layers) + ".");
    if (!r.ok()) return Result<std::vector<std::vector<HostArenaPatch>>>::Err(r.error(), r.message());
  }
  return Result<std::vector<std::vector<HostArenaPatch>>>::Ok(std::move(per_arena));
}

/// Streams all planned destination arenas into `device_arenas`.
/// When `allocate_fresh == true`, allocates each arena via `alloc_device_arena(byte_size, false)`
/// after checking upfront `MemAvailable` headroom. When `allocate_fresh == false`, overwrites
/// pre-existing `device_arenas` in place with zero allocations and zero headroom rejections,
/// skipping any arena whose `(byte_size, crc32c, layout_hash)` matches the resident arena when
/// `ARCJET_WEIGHT_DELTA_SKIP` is enabled.
Result<void> stream_plan_into_arenas(const std::string& arcjet_path,
                                     const pack::ArcjetReader& reader,
                                     const WeightLoadPlan& plan,
                                     WeightArenaBackend* backend,
                                     bool allocate_fresh,
                                     bool apply_qk_smooth_fold,
                                     bool load_mtp,
                                     std::vector<void*>& device_arenas,
                                     std::vector<uint64_t>& loaded_arena_capacities,
                                     std::vector<ArenaFingerprint>& arena_fingerprints,
                                     StreamArenaSummary& summary_out) {
  summary_out = StreamArenaSummary{};
  const uint32_t req_io_threads = weight_io_thread_count();
  const bool want_direct_io = weight_direct_io_enabled();
  const bool allow_delta_skip = !allocate_fresh && weight_delta_skip_enabled();

  if (allocate_fresh) {
    uint64_t total_needed = 0;
    for (const auto& am : plan.dst_arenas) {
      if (!am.wanted) continue;
      const uint64_t ps = backend->query_largest_device_page_size(am.byte_size);
      const uint64_t mapped = (am.byte_size >= runtime::kGpuPageSize2M)
                                  ? runtime::round_up_arena_size_for_page(am.byte_size, ps)
                                  : am.byte_size;
      total_needed += mapped;
    }
    auto hr = backend->check_host_headroom(total_needed);
    if (!hr.ok()) return hr;

    device_arenas.assign(plan.dst_arenas.size(), nullptr);
    loaded_arena_capacities.assign(plan.dst_arenas.size(), 0ULL);
    arena_fingerprints.assign(plan.dst_arenas.size(), ArenaFingerprint{});
  } else {
    if (device_arenas.size() != plan.dst_arenas.size() ||
        loaded_arena_capacities.size() != plan.dst_arenas.size()) {
      return Result<void>::Err(
          ErrorCode::INTERNAL_ERROR,
          "stream_plan_into_arenas: resident arena table size mismatch on in-place reload");
    }
    for (size_t i = 0; i < plan.dst_arenas.size(); ++i) {
      const auto& am = plan.dst_arenas[i];
      if (!am.wanted) continue;
      if (device_arenas[i] == nullptr) {
        return Result<void>::Err(
            ErrorCode::INTERNAL_ERROR,
            "stream_plan_into_arenas: null resident arena pointer on in-place reload");
      }
      if (am.byte_size > loaded_arena_capacities[i]) {
        return Result<void>::Err(
            ErrorCode::UNSUPPORTED,
            "stream_plan_into_arenas: target arena exceeds resident capacity on in-place reload");
      }
    }
    if (arena_fingerprints.size() != plan.dst_arenas.size()) {
      arena_fingerprints.assign(plan.dst_arenas.size(), ArenaFingerprint{});
    }
  }

  std::vector<std::vector<HostArenaPatch>> smooth_patches(plan.dst_arenas.size());
  if (apply_qk_smooth_fold) {
    auto sp_res = build_qk_smooth_patches(reader, plan, load_mtp);
    if (!sp_res.ok()) return Result<void>::Err(sp_res.error(), sp_res.message());
    smooth_patches = std::move(sp_res.value());
  }

  auto can_skip_arena = [&](size_t i, const DstArenaMeta& am) noexcept -> bool {
    if (!allow_delta_skip || i >= arena_fingerprints.size()) return false;
    const auto& prev = arena_fingerprints[i];
    if (!prev.valid) return false;
    if (prev.byte_size != am.byte_size || prev.crc32c != am.src_crc32c ||
        prev.layout_hash != am.layout_hash) {
      return false;
    }
    if (am.has_qsa_norms && prev.qk_smooth_folded != apply_qk_smooth_fold) {
      return false;
    }
    return true;
  };

#ifdef O_CLOEXEC
  constexpr int kOpenCloexec = O_CLOEXEC;
#else
  constexpr int kOpenCloexec = 0;
#endif

  ScopedFd fd_buffered(::open(arcjet_path.c_str(), O_RDONLY | kOpenCloexec));
  if (fd_buffered.get() < 0) {
    return Result<void>::Err(ErrorCode::IO_ERROR, "Failed to open .arcjet file: " + arcjet_path);
  }
  struct stat st_buffered{};
  if (::fstat(fd_buffered.get(), &st_buffered) != 0 || !S_ISREG(st_buffered.st_mode)) {
    return Result<void>::Err(ErrorCode::IO_ERROR,
                             "fstat failed or non-regular .arcjet file: " + arcjet_path);
  }

  if (!plan.want_repack_at_load) {
    // Path A: Double-buffered aligned staging + ExternalPointerGuard + io_uring READ_FIXED +
    // AsyncCopyPipeline H2D + per-arena CRC32C delta skip.
    summary_out.io_threads = req_io_threads;

    uint64_t max_upload_arena = 0;
    for (size_t i = 0; i < plan.dst_arenas.size(); ++i) {
      const auto& am = plan.dst_arenas[i];
      if (!am.wanted || can_skip_arena(i, am)) continue;
      max_upload_arena = std::max(max_upload_arena, am.byte_size);
    }

    if (!allocate_fresh && max_upload_arena == 0) {
      // Every arena skipped via CRC32C delta skip!
      for (size_t i = 0; i < plan.dst_arenas.size(); ++i) {
        const auto& am = plan.dst_arenas[i];
        if (!am.wanted) continue;
        ++summary_out.arenas_skipped;
        summary_out.bytes_skipped += am.byte_size;
      }
      return Result<void>::Ok();
    }

    const size_t desired_slot = std::min<size_t>(
        weight_staging_bytes(),
        static_cast<size_t>(align_up_u64(std::max<uint64_t>(max_upload_arena, kPageAlignBytes),
                                         kPageAlignBytes)));

    ScopedFd fd_direct;
    bool direct_ok = false;
#ifdef O_DIRECT
    if (want_direct_io) {
      const int dfd = ::open(arcjet_path.c_str(), O_RDONLY | O_DIRECT | kOpenCloexec);
      if (dfd >= 0) {
        fd_direct.reset(dfd);
        struct stat st_direct{};
        if (::fstat(fd_direct.get(), &st_direct) != 0 ||
            st_direct.st_dev != st_buffered.st_dev ||
            st_direct.st_ino != st_buffered.st_ino) {
          fd_direct.reset();
        } else {
          AlignedBuffer probe;
          if (probe.ensure_capacity(kPageAlignBytes).ok()) {
            ssize_t prc = 0;
            do {
              prc = ::pread(fd_direct.get(), probe.data(), kPageAlignBytes, 0);
            } while (prc < 0 && errno == EINTR);
            if (prc == static_cast<ssize_t>(kPageAlignBytes)) {
              direct_ok = true;
            } else {
              fd_direct.reset();
            }
          }
        }
      }
    }
#else
    (void)want_direct_io;
    (void)st_buffered;
#endif

    DoubleBufferedStagingStreamer streamer;
    auto init_r = streamer.init(backend, desired_slot, fd_direct.get(), fd_buffered.get(), direct_ok);
    if (!init_r.ok()) return init_r;

    for (size_t i = 0; i < plan.dst_arenas.size(); ++i) {
      const auto& am = plan.dst_arenas[i];
      if (!am.wanted) continue;

      if (can_skip_arena(i, am)) {
        ++summary_out.arenas_skipped;
        summary_out.bytes_skipped += am.byte_size;
        continue;
      }

      if (allocate_fresh) {
        auto ares = backend->alloc_device_arena(am.byte_size, /*zero_fill=*/false);
        if (!ares.ok()) {
          return Result<void>::Err(ares.error(), ares.message());
        }
        device_arenas[i] = ares.value();
        loaded_arena_capacities[i] = am.byte_size;
      } else if (device_arenas[i] == nullptr || am.byte_size > loaded_arena_capacities[i]) {
        return Result<void>::Err(ErrorCode::INTERNAL_ERROR,
                                 "Invalid resident arena state during Path A in-place reload");
      }

      auto sr = streamer.stream_arena(am.src_file_offset, am.byte_size,
                                      static_cast<uint8_t*>(device_arenas[i]), smooth_patches[i]);
      if (!sr.ok()) return sr;

      if (!allocate_fresh && am.byte_size < loaded_arena_capacities[i]) {
        auto zr = backend->zero_device(static_cast<uint8_t*>(device_arenas[i]) + am.byte_size,
                                       static_cast<size_t>(loaded_arena_capacities[i] - am.byte_size));
        if (!zr.ok()) return zr;
      }

      if (allocate_fresh) {
        backend->record_arena_upload_complete(device_arenas[i]);
      }
      arena_fingerprints[i] = {am.src_crc32c, am.byte_size, am.src_file_offset, am.layout_hash,
                               am.has_qsa_norms, apply_qk_smooth_fold, true};
      summary_out.bytes_streamed += am.byte_size;
    }

    summary_out.used_direct_io = streamer.used_direct_io();
    streamer.shutdown();
    return Result<void>::Ok();
  }

  // Path B: Load-time locality repacking for legacy containers (4096-aligned posix_memalign stage,
  // zero USM_Host usage, alloc_device_arena(zero_fill=false) + explicit gap zeroing).
  summary_out.io_threads = 1u;
  summary_out.used_direct_io = false;
  const auto& src_arenas = reader.arenas();
  const auto& src_tensors = reader.tensors();

  AlignedBuffer stage_buf;
  auto sbr = stage_buf.ensure_capacity(kPathBStageBytes);
  if (!sbr.ok()) return sbr;
  std::vector<uint8_t> read_scratch;

  for (size_t aid = 0; aid < plan.dst_arenas.size(); ++aid) {
    const auto& am = plan.dst_arenas[aid];
    if (!am.wanted) continue;

    if (can_skip_arena(aid, am)) {
      ++summary_out.arenas_skipped;
      summary_out.bytes_skipped += am.byte_size;
      continue;
    }

    if (allocate_fresh) {
      auto ares = backend->alloc_device_arena(am.byte_size, /*zero_fill=*/false);
      if (!ares.ok()) {
        return Result<void>::Err(ares.error(), ares.message());
      }
      device_arenas[aid] = ares.value();
      loaded_arena_capacities[aid] = am.byte_size;
    } else if (device_arenas[aid] == nullptr || am.byte_size > loaded_arena_capacities[aid]) {
      return Result<void>::Err(ErrorCode::INTERNAL_ERROR,
                               "Invalid resident arena state during Path B in-place reload");
    }

    auto* arena_base = static_cast<uint8_t*>(device_arenas[aid]);
    uint64_t prev_end = 0;

    for (size_t ui : plan.arena_unit_indices[aid]) {
      const auto& u = plan.units[ui];
      if (u.dst_block_off > prev_end) {
        auto zr = backend->zero_device(arena_base + prev_end,
                                       static_cast<size_t>(u.dst_block_off - prev_end));
        if (!zr.ok()) return zr;
      }

      auto* dst_base = arena_base + u.dst_block_off;
      if (u.joint_stride == 0) {
        const auto& it = plan.items[u.item_indices[0]];
        const auto& st = src_tensors[it.src_idx];
        const uint64_t src_file_off = src_arenas[st.arena_id].file_offset + st.arena_offset;
        uint64_t copied = 0;
        while (copied < st.byte_size) {
          const size_t n =
              static_cast<size_t>(std::min<uint64_t>(st.byte_size - copied, kPathBStageBytes));
          auto pr = pread_exact_buffered(fd_buffered.get(), stage_buf.data(), n, src_file_off + copied);
          if (!pr.ok()) return pr;
          advise_dontneed(fd_buffered.get(), src_file_off + copied, n);
          apply_host_patches_to_chunk(stage_buf.data(), u.dst_block_off + copied, n,
                                      smooth_patches[aid]);
          auto ur = backend->upload_to_device(dst_base + copied, stage_buf.data(), n);
          if (!ur.ok()) return ur;
          copied += n;
        }
      } else {
        const uint64_t batch_e = std::max<uint64_t>(1ULL, kPathBStageBytes / u.joint_stride);
        const size_t n_sub = u.item_indices.size();
        uint64_t max_eb = 0;
        for (uint64_t eb : u.exp_bytes) max_eb = std::max(max_eb, eb);
        const size_t need_stage =
            static_cast<size_t>(std::min(batch_e, u.num_experts) * u.joint_stride);
        sbr = stage_buf.ensure_capacity(need_stage);
        if (!sbr.ok()) return sbr;
        read_scratch.resize(static_cast<size_t>(std::min(batch_e, u.num_experts) * max_eb));

        for (uint64_t e0 = 0; e0 < u.num_experts; e0 += batch_e) {
          const uint64_t take_e = std::min<uint64_t>(batch_e, u.num_experts - e0);
          const size_t upload_bytes = static_cast<size_t>(take_e * u.joint_stride);
          std::memset(stage_buf.data(), 0, upload_bytes);

          for (size_t si = 0; si < n_sub; ++si) {
            const auto& st = src_tensors[plan.items[u.item_indices[si]].src_idx];
            const uint64_t eb = u.exp_bytes[si];
            const uint64_t sub_off = u.sub_offsets[si];
            const uint64_t src_file_off =
                src_arenas[st.arena_id].file_offset + st.arena_offset + e0 * eb;
            const size_t rd_bytes = static_cast<size_t>(take_e * eb);
            auto pr = pread_exact_buffered(fd_buffered.get(), read_scratch.data(), rd_bytes,
                                           src_file_off);
            if (!pr.ok()) return pr;
            advise_dontneed(fd_buffered.get(), src_file_off, rd_bytes);
            for (uint64_t b = 0; b < take_e; ++b) {
              std::memcpy(stage_buf.data() + b * u.joint_stride + sub_off,
                          read_scratch.data() + b * eb, static_cast<size_t>(eb));
            }
          }

          auto ur =
              backend->upload_to_device(dst_base + e0 * u.joint_stride, stage_buf.data(), upload_bytes);
          if (!ur.ok()) return ur;
        }
      }

      prev_end = u.dst_block_off + u.block_bytes;
    }

    const uint64_t zero_limit = allocate_fresh ? am.byte_size : loaded_arena_capacities[aid];
    if (zero_limit > prev_end) {
      auto zr =
          backend->zero_device(arena_base + prev_end, static_cast<size_t>(zero_limit - prev_end));
      if (!zr.ok()) return zr;
    }

    if (allocate_fresh) {
      backend->record_arena_upload_complete(device_arenas[aid]);
    }
    arena_fingerprints[aid] = {am.src_crc32c, am.byte_size, am.src_file_offset, am.layout_hash,
                               am.has_qsa_norms, apply_qk_smooth_fold, true};
    summary_out.bytes_streamed += am.byte_size;
  }

  return Result<void>::Ok();
}

}  // namespace

void compute_qk_smooth_factors(const float* q_norm,
                               const float* k_norm,
                               uint32_t head_dim,
                               float* s_out,
                               uint32_t rotary_dim) noexcept {
  if (!q_norm || !k_norm || !s_out || head_dim == 0) return;
  constexpr float kEps = 1e-6f;
  constexpr float kMinScale = 0.25f;
  constexpr float kMaxScale = 4.0f;

  const uint32_t eff_rot = (rotary_dim == 0) ? head_dim : std::min(rotary_dim, head_dim);
  const uint32_t half_rot = eff_rot / 2u;

  // Enforce pair-symmetric smooth factor across NeoX RoPE pairs (j, j + rotary_dim/2).
  for (uint32_t j = 0; j < half_rot; ++j) {
    const float k_mag = std::fabs(k_norm[j]) + std::fabs(k_norm[j + half_rot]);
    const float q_mag = std::fabs(q_norm[j]) + std::fabs(q_norm[j + half_rot]);
    const float ratio = std::max(k_mag, kEps) / std::max(q_mag, kEps);
    const float s_pair = std::clamp(std::sqrt(ratio), kMinScale, kMaxScale);
    s_out[j] = s_pair;
    s_out[j + half_rot] = s_pair;
  }

  // Non-rotary dimensions use elementwise scale.
  for (uint32_t j = 2u * half_rot; j < head_dim; ++j) {
    const float ratio = std::max(std::fabs(k_norm[j]), kEps) / std::max(std::fabs(q_norm[j]), kEps);
    s_out[j] = std::clamp(std::sqrt(ratio), kMinScale, kMaxScale);
  }
}

WeightArenaTelemetry Qwen4Weights::last_loaded_arena_telemetry() {
  std::lock_guard<std::mutex> lock(last_telemetry_mutex());
  return last_telemetry_storage();
}

Qwen4Weights::~Qwen4Weights() {
  unload();
}

void Qwen4Weights::unload() noexcept {
  // v1.8 T08 (Req 5): Shut down CpuMoeWorker BEFORE resetting HeteroMailboxOwner or freeing arenas!
  if (cpu_moe_worker_) {
    cpu_moe_worker_->shutdown();
    cpu_moe_worker_.reset();
  }
  hetero_mailbox_owner_.reset();

  if (backend_) {
    for (void* ptr : hetero_gpu_moe_arenas_) {
      if (ptr) backend_->free_device_arena(ptr);
    }
    for (void* ptr : device_arenas_) {
      if (ptr) backend_->free_device_arena(ptr);
    }
    if (hi4_lo4_lm_head_arena_) {
      backend_->free_device_arena(hi4_lo4_lm_head_arena_);
    }
    if (hi6_lm_head_arena_) {
      backend_->free_device_arena(hi6_lm_head_arena_);
    }
    if (proxy3_lm_head_arena_) {
      backend_->free_device_arena(proxy3_lm_head_arena_);
    }
    if (two_level_lm_head_dev_.arena_buf) {
      backend_->free_device_arena(two_level_lm_head_dev_.arena_buf);
    }
  } else if (allocator_) {
    for (void* ptr : hetero_gpu_moe_arenas_) {
      if (ptr) allocator_->free_device_arena(ptr);
    }
    for (void* ptr : device_arenas_) {
      if (ptr) allocator_->free_device_arena(ptr);
    }
    if (hi4_lo4_lm_head_arena_) {
      allocator_->free_device_arena(hi4_lo4_lm_head_arena_);
    }
    if (hi6_lm_head_arena_) {
      allocator_->free_device_arena(hi6_lm_head_arena_);
    }
    if (proxy3_lm_head_arena_) {
      allocator_->free_device_arena(proxy3_lm_head_arena_);
    }
    if (two_level_lm_head_dev_.arena_buf) {
      allocator_->free_device_arena(two_level_lm_head_dev_.arena_buf);
    }
  }
  device_arenas_.clear();
  hetero_gpu_moe_arenas_.clear();
  hetero_moe_active_ = false;
  hetero_gpu_inter_ = 0u;
  hetero_cpu_inter_ = 0u;
  hetero_gpu_routed_bytes_ = 0ULL;
  hetero_cpu_routed_bytes_ = 0ULL;
  loaded_arena_capacities_.clear();
  loaded_arena_records_.clear();
  hi4_lo4_lm_head_arena_ = nullptr;
  hi4_lo4_lm_head_arena_cap_ = 0;
  has_hi4_lo4_lm_head_ = false;
  hi4_lo4_lm_head_ = xe::gemv::Hi4Lo4MatrixView{};
  hi6_lm_head_arena_ = nullptr;
  hi6_lm_head_arena_cap_ = 0;
  has_hi6_lm_head_ = false;
  hi6_lm_head_ = xe::gemv::Hi6MatrixView{};
  proxy3_lm_head_arena_ = nullptr;
  proxy3_lm_head_arena_cap_ = 0;
  has_proxy3_lm_head_ = false;
  proxy3_lm_head_ = xe::gemv::Proxy3MatrixView{};
  two_level_lm_head_backend_ = xe::gemv::TwoLevelHeadBackend::Disabled;
  has_two_level_lm_head_cpu_ = false;
  has_two_level_lm_head_gpu_ = false;
  two_level_lm_head_.reset();
  std::vector<uint8_t>().swap(two_level_lm_head_raw_);
  two_level_lm_head_dev_ = xe::gemv::TwoLevelHeadDeviceBuffer{};
  two_level_lm_head_arena_cap_ = 0;
  has_hadamard_w4_ = false;
  qk_smooth_folded_ = false;
  loaded_lm_head_desc_ = ArcjetTensorDesc{};
  has_loaded_lm_head_desc_ = false;
  loaded_mtp_ = false;
  config_ = ArcjetModelConfig{};
  indexer_n_heads_ = Qwen4Config::indexer_n_heads;
  indexer_head_dim_ = Qwen4Config::indexer_head_dim;
  ple_embed_dim_ = Qwen4Config::ple_embed_dim;
  dtype_summary_.clear();
  tok_embd_ = xe::QuantMatrixView{};
  hc_head_ = HcLayerWeights{};
  lm_head_ = xe::QuantMatrixView{};
  layers_.clear();
  ple_ = PleLayerWeights{};
  mtp_ = MtpLayerWeights{};
  arena_telemetry_ = WeightArenaTelemetry{};
  total_weight_bytes_ = 0;
  {
    std::lock_guard<std::mutex> lk(tok_embd_cache_mu_);
    if (tok_embd_fd_ >= 0) {
      ::close(tok_embd_fd_);
      tok_embd_fd_ = -1;
    }
    std::vector<uint32_t>().swap(tok_embd_cache_tags_);
    std::vector<float>().swap(tok_embd_cache_f32_);
    std::vector<uint8_t>().swap(tok_embd_blk_scratch_);
    std::vector<float>().swap(tok_embd_deq_scratch_);
  }
  loaded_arcjet_path_.clear();
  tok_embd_file_offset_ = 0ULL;
  tok_embd_byte_size_ = 0ULL;
  backend_ = nullptr;
  owned_backend_.reset();
  allocator_ = nullptr;
}

Result<void> Qwen4Weights::rebuild_hi4_lo4_lm_head(const pack::ArcjetReader& reader) {
  has_hi4_lo4_lm_head_ = false;
  hi4_lo4_lm_head_ = xe::gemv::Hi4Lo4MatrixView{};
  if (!xe::gemv::lm_head_hi4_enabled()) {
    if (hi4_lo4_lm_head_arena_ != nullptr && backend_ != nullptr) {
      backend_->free_device_arena(hi4_lo4_lm_head_arena_);
      hi4_lo4_lm_head_arena_ = nullptr;
      hi4_lo4_lm_head_arena_cap_ = 0;
    }
    return Result<void>::Ok();
  }
  if (lm_head_.dtype != ArcjetDType::W8_XE && lm_head_.dtype != ArcjetDType::Q8_0_XE) {
    return Result<void>::Ok();
  }
  const auto* td = reader.find_tensor("output.weight");
  if (!td || td->byte_size == 0) {
    return Result<void>::Ok();
  }

  const uint16_t gs =
      (lm_head_.dtype == ArcjetDType::Q8_0_XE || lm_head_.group_size == 0) ? 32u : lm_head_.group_size;
  if (gs == 0 || (gs % 32u) != 0u || lm_head_.rows == 0u || lm_head_.cols == 0u) {
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                             "Invalid output.weight dimensions/group_size for HI4/LO4");
  }
  const uint64_t nb_cnt = align_up_u64(lm_head_.rows, 8ULL) / 8ULL;
  const uint64_t k_pad = align_up_u64(lm_head_.cols, static_cast<uint64_t>(gs));
  const uint64_t kb32 = k_pad / 32ULL;
  const uint64_t num_kg = k_pad / static_cast<uint64_t>(gs);
  if (nb_cnt > UINT64_MAX / 256ULL || kb32 > (UINT64_MAX / 256ULL) / nb_cnt ||
      num_kg > (UINT64_MAX / 16ULL) / nb_cnt) {
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                             "Overflow computing expected W8_XE byte size for HI4/LO4");
  }
  const uint64_t p1_bytes = nb_cnt * kb32 * 256ULL;
  const uint64_t p2_bytes = nb_cnt * num_kg * 16ULL;
  if (p1_bytes > UINT64_MAX - p2_bytes || td->byte_size < p1_bytes + p2_bytes) {
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                             "Truncated output.weight buffer for HI4/LO4 pack");
  }

  std::vector<uint8_t> raw(static_cast<size_t>(td->byte_size));
  auto r = reader.read_tensor("output.weight", raw.data(), raw.size());
  if (!r.ok()) return r;

  xe::gemv::Hi4Lo4PackedHost packed{};
  if (!xe::gemv::pack_w8_to_hi4_lo4(raw.data(), lm_head_.rows, lm_head_.cols, gs, packed)) {
    return Result<void>::Err(ErrorCode::INTERNAL_ERROR,
                             "pack_w8_to_hi4_lo4 failed for output.weight");
  }

  const uint64_t hi4_bytes = packed.hi4_p1.size() * sizeof(uint32_t);
  const uint64_t lo4_bytes = packed.lo4_p1.size() * sizeof(uint32_t);
  const uint64_t sc_bytes = packed.p2_scales.size() * sizeof(uint16_t);
  const uint64_t l2_bytes = packed.row_res_l2.size() * sizeof(float);

  const uint64_t hi4_off = 0;
  const uint64_t lo4_off = align_up_u64(hi4_off + hi4_bytes, kArcjetTensorAlignment);
  const uint64_t sc_off = align_up_u64(lo4_off + lo4_bytes, kArcjetTensorAlignment);
  const uint64_t l2_off = align_up_u64(sc_off + sc_bytes, kArcjetTensorAlignment);
  const uint64_t total_bytes = align_up_u64(l2_off + l2_bytes, kArcjetTensorAlignment);

  if (hi4_lo4_lm_head_arena_ == nullptr || total_bytes > hi4_lo4_lm_head_arena_cap_) {
    if (hi4_lo4_lm_head_arena_ != nullptr) {
      backend_->free_device_arena(hi4_lo4_lm_head_arena_);
      hi4_lo4_lm_head_arena_ = nullptr;
      hi4_lo4_lm_head_arena_cap_ = 0;
    }
    auto hr = backend_->check_host_headroom(total_bytes);
    if (!hr.ok()) return hr;
    auto ares = backend_->alloc_device_arena(total_bytes, /*zero_fill=*/false);
    if (!ares.ok()) return Result<void>::Err(ares.error(), ares.message());
    hi4_lo4_lm_head_arena_ = ares.value();
    hi4_lo4_lm_head_arena_cap_ = total_bytes;
  }

  auto* base = static_cast<uint8_t*>(hi4_lo4_lm_head_arena_);
  if (!(r = backend_->upload_to_device(base + hi4_off, packed.hi4_p1.data(), hi4_bytes)).ok() ||
      !(r = backend_->upload_to_device(base + lo4_off, packed.lo4_p1.data(), lo4_bytes)).ok() ||
      !(r = backend_->upload_to_device(base + sc_off, packed.p2_scales.data(), sc_bytes)).ok() ||
      !(r = backend_->upload_to_device(base + l2_off, packed.row_res_l2.data(), l2_bytes)).ok()) {
    return r;
  }
  backend_->record_arena_upload_complete(hi4_lo4_lm_head_arena_);

  hi4_lo4_lm_head_.hi4_p1_dev = reinterpret_cast<const uint32_t*>(base + hi4_off);
  hi4_lo4_lm_head_.lo4_p1_dev = reinterpret_cast<const uint32_t*>(base + lo4_off);
  hi4_lo4_lm_head_.p2_scales_dev = reinterpret_cast<const uint16_t*>(base + sc_off);
  hi4_lo4_lm_head_.row_res_l2_dev = reinterpret_cast<const float*>(base + l2_off);
  hi4_lo4_lm_head_.rows = packed.rows;
  hi4_lo4_lm_head_.cols = packed.cols;
  hi4_lo4_lm_head_.group_size = packed.group_size;
  has_hi4_lo4_lm_head_ = true;
  return Result<void>::Ok();
}

namespace {

bool screened_sidecar_shape(uint32_t rows,
                            uint32_t cols,
                            uint16_t group_size,
                            uint64_t* nb_cnt_out,
                            uint64_t* kb32_out,
                            uint64_t* num_kg_out,
                            uint64_t* num_chunks_out) noexcept {
  if (rows == 0u || cols == 0u || (group_size != 32u && group_size != 128u)) return false;
  const uint64_t nb_cnt = (static_cast<uint64_t>(rows) + 7ULL) >> 3;
  const uint64_t k_pad =
      (static_cast<uint64_t>(cols) + group_size - 1ULL) & ~(static_cast<uint64_t>(group_size) - 1ULL);
  const uint64_t kb32 = k_pad >> 5;
  const uint64_t num_kg = k_pad / group_size;
  const uint64_t num_chunks = (static_cast<uint64_t>(cols) + 255ULL) >> 8;
  if (nb_cnt == 0ULL || kb32 == 0ULL || num_kg == 0ULL || num_chunks == 0ULL) return false;
  if (nb_cnt > UINT64_MAX / kb32 || nb_cnt * kb32 > UINT64_MAX / 48ULL) return false;
  if (nb_cnt > UINT64_MAX / num_kg || nb_cnt * num_kg > UINT64_MAX / 8ULL) return false;
  if (nb_cnt > UINT64_MAX / num_chunks || nb_cnt * num_chunks > UINT64_MAX / 8ULL) return false;
  *nb_cnt_out = nb_cnt;
  *kb32_out = kb32;
  *num_kg_out = num_kg;
  *num_chunks_out = num_chunks;
  return true;
}

bool hi6_piece_bytes(uint32_t rows,
                     uint32_t cols,
                     uint16_t group_size,
                     uint64_t* p1_out,
                     uint64_t* sc_out,
                     uint64_t* cb_out,
                     uint64_t* num_chunks_out) noexcept {
  uint64_t nb_cnt = 0, kb32 = 0, num_kg = 0, num_chunks = 0;
  if (!screened_sidecar_shape(rows, cols, group_size, &nb_cnt, &kb32, &num_kg, &num_chunks)) {
    return false;
  }
  const uint64_t p1 = nb_cnt * kb32 * 48ULL * sizeof(uint32_t);
  const uint64_t sc = nb_cnt * num_kg * 8ULL * sizeof(uint16_t);
  const uint64_t cb = nb_cnt * num_chunks * 8ULL * sizeof(float);
  if (p1 > UINT64_MAX - sc || p1 + sc > UINT64_MAX - cb) return false;
  *p1_out = p1;
  *sc_out = sc;
  *cb_out = cb;
  *num_chunks_out = num_chunks;
  return true;
}

}  // namespace

uint64_t qwen4_hi6_sidecar_device_bytes(uint32_t rows, uint32_t cols, uint16_t group_size) noexcept {
  uint64_t p1 = 0, sc = 0, cb = 0, nc = 0;
  if (!hi6_piece_bytes(rows, cols, group_size, &p1, &sc, &cb, &nc)) return 0ULL;
  const uint64_t sc_off = ((p1 + kArcjetTensorAlignment - 1ULL) / kArcjetTensorAlignment) *
                          kArcjetTensorAlignment;
  if (sc_off < p1 || sc_off > UINT64_MAX - sc) return 0ULL;
  const uint64_t cb_off = ((sc_off + sc + kArcjetTensorAlignment - 1ULL) / kArcjetTensorAlignment) *
                          kArcjetTensorAlignment;
  if (cb_off < sc_off + sc || cb_off > UINT64_MAX - cb) return 0ULL;
  const uint64_t total = ((cb_off + cb + kArcjetTensorAlignment - 1ULL) /
                          kArcjetTensorAlignment) * kArcjetTensorAlignment;
  return (total < cb_off + cb) ? 0ULL : total;
}

uint64_t qwen4_hi6_pack_peak_host_bytes(uint32_t rows, uint32_t cols, uint16_t group_size) noexcept {
  uint64_t p1 = 0, sc = 0, cb = 0, nc = 0;
  if (!hi6_piece_bytes(rows, cols, group_size, &p1, &sc, &cb, &nc)) return 0ULL;
  const uint64_t packed = p1 + sc + cb;
  const uint64_t elems = static_cast<uint64_t>(rows) * nc;
  if (elems > UINT64_MAX / sizeof(double) || elems * sizeof(double) > UINT64_MAX / 2ULL) {
    return 0ULL;
  }
  const uint64_t scratch = 2ULL * elems * sizeof(double);  // res_sq + w_sq
  if (packed > UINT64_MAX - scratch) return 0ULL;
  return packed + scratch;
}

uint64_t qwen4_proxy3_sidecar_device_bytes(uint32_t rows, uint32_t cols) noexcept {
  if (rows == 0u || cols == 0u) return 0ULL;
  const uint64_t nb_cnt = (static_cast<uint64_t>(rows) + 7ULL) >> 3;
  const uint64_t num_kg128 = (static_cast<uint64_t>(cols) + 127ULL) >> 7;
  if (nb_cnt > UINT64_MAX / num_kg128) return 0ULL;
  const uint64_t tiles = nb_cnt * num_kg128;
  if (tiles > UINT64_MAX / 384ULL || tiles * 384ULL > UINT64_MAX - tiles * 32ULL) return 0ULL;
  const uint64_t p1 = tiles * 384ULL;
  const uint64_t p2 = tiles * 32ULL;
  const uint64_t p2_off = ((p1 + kArcjetTensorAlignment - 1ULL) / kArcjetTensorAlignment) *
                          kArcjetTensorAlignment;
  if (p2_off < p1 || p2_off > UINT64_MAX - p2) return 0ULL;
  const uint64_t total = ((p2_off + p2 + kArcjetTensorAlignment - 1ULL) /
                          kArcjetTensorAlignment) * kArcjetTensorAlignment;
  return (total < p2_off + p2) ? 0ULL : total;
}

uint64_t qwen4_proxy3_pack_peak_host_bytes(uint32_t rows, uint32_t cols) noexcept {
  if (rows == 0u || cols == 0u) return 0ULL;
  const uint64_t nb_cnt = (static_cast<uint64_t>(rows) + 7ULL) >> 3;
  const uint64_t num_kg128 = (static_cast<uint64_t>(cols) + 127ULL) >> 7;
  if (nb_cnt > UINT64_MAX / num_kg128) return 0ULL;
  const uint64_t tiles = nb_cnt * num_kg128;
  if (tiles > UINT64_MAX / 416ULL) return 0ULL;  // 384 B q3 + 32 B scales per tile
  return tiles * 416ULL;
}

uint64_t qwen4_screened_lm_head_host_peak_bytes(uint32_t rows,
                                                uint32_t cols,
                                                uint16_t group_size,
                                                uint64_t raw_bytes,
                                                bool want_hi6,
                                                bool want_proxy3) noexcept {
  uint64_t extra = 0ULL;
  if (want_hi6) {
    const uint64_t hi6 = qwen4_hi6_pack_peak_host_bytes(rows, cols, group_size);
    if (hi6 == 0ULL) return 0ULL;
    extra = std::max(extra, hi6);
  }
  if (want_proxy3) {
    const uint64_t p3 = qwen4_proxy3_pack_peak_host_bytes(rows, cols);
    if (p3 == 0ULL) return 0ULL;
    extra = std::max(extra, p3);
  }
  if (raw_bytes > UINT64_MAX - extra) return 0ULL;
  return raw_bytes + extra;
}

Result<void> Qwen4Weights::rebuild_screened_lm_head(const pack::ArcjetReader& reader) {
  has_hi6_lm_head_ = false;
  hi6_lm_head_ = xe::gemv::Hi6MatrixView{};
  has_proxy3_lm_head_ = false;
  proxy3_lm_head_ = xe::gemv::Proxy3MatrixView{};

  bool want_hi6 = xe::gemv::lm_head_hi6_enabled();
  bool want_proxy3 = xe::gemv::lm_head_proxy3_enabled();
  const char* hi6_env_raw = std::getenv("ARCJET_LM_HEAD_HI6");
  const bool hi6_explicit = (hi6_env_raw != nullptr && hi6_env_raw[0] != '\0');
  // v1.8 T08: When TwoLevelScreenedHead is active by default (H >= 128 and ARCJET_LM_HEAD_2LVL != 0),
  // suppress the superseded default-on HI6 sidecar unless ARCJET_LM_HEAD_HI6 was explicitly set
  // (saves ~360 MiB USM_Device on 35B-A3B while keeping ARCJET_LM_HEAD_2LVL=0 fallback intact).
  const bool two_level_supersedes_hi6 =
      !hi6_explicit && (lm_head_.cols >= 128u) &&
      (xe::gemv::lm_head_two_level_backend(xe::gemv::TwoLevelHeadBackend::Auto) !=
       xe::gemv::TwoLevelHeadBackend::Disabled);
  if (two_level_supersedes_hi6) {
    want_hi6 = false;
  }

  if (!want_hi6 && hi6_lm_head_arena_ != nullptr && backend_ != nullptr) {
    backend_->free_device_arena(hi6_lm_head_arena_);
    hi6_lm_head_arena_ = nullptr;
    hi6_lm_head_arena_cap_ = 0;
  }
  if (!want_proxy3 && proxy3_lm_head_arena_ != nullptr && backend_ != nullptr) {
    backend_->free_device_arena(proxy3_lm_head_arena_);
    proxy3_lm_head_arena_ = nullptr;
    proxy3_lm_head_arena_cap_ = 0;
  }
  if (!want_hi6 && !want_proxy3) {
    return Result<void>::Ok();
  }
  if (lm_head_.dtype != ArcjetDType::W8_XE && lm_head_.dtype != ArcjetDType::Q8_0_XE) {
    return Result<void>::Ok();
  }
  const auto* td = reader.find_tensor("output.weight");
  if (!td || td->byte_size == 0) {
    return Result<void>::Ok();
  }

  const uint16_t gs =
      (lm_head_.dtype == ArcjetDType::Q8_0_XE || lm_head_.group_size == 0) ? 32u : lm_head_.group_size;
  if ((gs != 32u && gs != 128u) || lm_head_.rows == 0u || lm_head_.cols == 0u) {
    return Result<void>::Ok();
  }
  const uint64_t nb_cnt = align_up_u64(lm_head_.rows, 8ULL) / 8ULL;
  const uint64_t k_pad = align_up_u64(lm_head_.cols, static_cast<uint64_t>(gs));
  const uint64_t kb32 = k_pad / 32ULL;
  const uint64_t num_kg = k_pad / static_cast<uint64_t>(gs);
  if (nb_cnt > UINT64_MAX / 256ULL || kb32 > (UINT64_MAX / 256ULL) / nb_cnt ||
      num_kg > (UINT64_MAX / 16ULL) / nb_cnt) {
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                             "Overflow computing expected W8_XE byte size for Screened LM Head");
  }
  const uint64_t p1_bytes = nb_cnt * kb32 * 256ULL;
  const uint64_t p2_bytes = nb_cnt * num_kg * 16ULL;
  if (p1_bytes > UINT64_MAX - p2_bytes || td->byte_size < p1_bytes + p2_bytes) {
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                             "Truncated output.weight buffer for Screened LM Head");
  }

  // v1.6 T07 cold-review fix: check >= 6 GiB host-RAM headroom BEFORE allocating the ~1.00 GiB
  // temporary host vectors (raw W8 read + Hi6PackedHost + w_sq/res_sq) and any new GPU arena
  // (including reload_in_place() with a reused arena). Never breach the 6.0 GiB RAM floor.
  const uint32_t rows = lm_head_.rows;
  const uint32_t cols = lm_head_.cols;
  const uint64_t raw_bytes = static_cast<uint64_t>(td->byte_size);
  auto release_hi6_arena = [&]() {
    if (hi6_lm_head_arena_ != nullptr && backend_ != nullptr) {
      backend_->free_device_arena(hi6_lm_head_arena_);
    }
    hi6_lm_head_arena_ = nullptr;
    hi6_lm_head_arena_cap_ = 0;
  };
  auto release_p3_arena = [&]() {
    if (proxy3_lm_head_arena_ != nullptr && backend_ != nullptr) {
      backend_->free_device_arena(proxy3_lm_head_arena_);
    }
    proxy3_lm_head_arena_ = nullptr;
    proxy3_lm_head_arena_cap_ = 0;
  };
  auto headroom_required = [&](bool h, bool p) -> uint64_t {
    const uint64_t host_peak =
        qwen4_screened_lm_head_host_peak_bytes(rows, cols, gs, raw_bytes, h, p);
    if (host_peak == 0u) return 0u;
    uint64_t gpu = 0u;
    if (h) {
      const uint64_t dev = qwen4_hi6_sidecar_device_bytes(rows, cols, gs);
      if (dev == 0u) return 0u;
      if (hi6_lm_head_arena_ == nullptr || dev > hi6_lm_head_arena_cap_) gpu += dev;
    }
    if (p) {
      const uint64_t dev = qwen4_proxy3_sidecar_device_bytes(rows, cols);
      if (dev == 0u) return 0u;
      if (proxy3_lm_head_arena_ == nullptr || dev > proxy3_lm_head_arena_cap_) gpu += dev;
    }
    if (host_peak > UINT64_MAX - gpu) return 0u;
    return host_peak + gpu;
  };
  auto check_requested_headroom = [&](bool h, bool p) -> Result<uint64_t> {
    const uint64_t need = headroom_required(h, p);
    if (need == 0u) {
      return Result<uint64_t>::Err(ErrorCode::CORRUPT_FORMAT,
                                   "Screened LM Head host/GPU sizing overflow");
    }
    auto hr = backend_->check_host_headroom(need);
    if (!hr.ok()) return Result<uint64_t>::Err(hr.error(), hr.message());
    return Result<uint64_t>::Ok(need);
  };
  {
    auto hr = check_requested_headroom(want_hi6, want_proxy3);
    if (!hr.ok()) {
      if (want_hi6 && hi6_explicit) {
        return Result<void>::Err(hr.error(),
                                 std::string("HI6 Screened LM Head host-RAM headroom check failed: ") +
                                     hr.message());
      }
      if (want_hi6) {
        const uint64_t need = headroom_required(want_hi6, want_proxy3);
        std::fprintf(stderr,
                     "[arcjet] warning: HI6 Screened LM Head disabled: host-RAM headroom below the "
                     "6 GiB floor (need %llu MiB: %s); using unscreened W8_XE lm_head\n",
                     static_cast<unsigned long long>(need >> 20), hr.message().c_str());
        want_hi6 = false;
        release_hi6_arena();
      }
      if (want_proxy3) {
        auto hrp = check_requested_headroom(/*h=*/false, want_proxy3);
        if (!hrp.ok()) {
          std::fprintf(stderr,
                       "[arcjet] warning: Proxy3 Screened LM Head disabled: host-RAM headroom: %s\n",
                       hrp.message().c_str());
          want_proxy3 = false;
          release_p3_arena();
        }
      }
      if (!want_hi6 && !want_proxy3) return Result<void>::Ok();
    }
  }

  std::vector<uint8_t> raw(static_cast<size_t>(raw_bytes));
  auto r = reader.read_tensor("output.weight", raw.data(), raw.size());
  if (!r.ok()) return r;

  if (want_hi6) {
    xe::gemv::Hi6PackedHost packed{};
    if (!xe::gemv::pack_w8_to_hi6(raw.data(), lm_head_.rows, lm_head_.cols, gs, packed)) {
      return Result<void>::Err(ErrorCode::INTERNAL_ERROR,
                               "pack_w8_to_hi6 failed for output.weight");
    }
    const uint64_t p1_b = static_cast<uint64_t>(packed.hi6_p1.size()) * sizeof(uint32_t);
    const uint64_t sc_b = static_cast<uint64_t>(packed.p2_scales.size()) * sizeof(uint16_t);
    const uint64_t cb_b = static_cast<uint64_t>(packed.chunk_bound_f32.size()) * sizeof(float);
    const uint64_t p1_off = 0ULL;
    const uint64_t sc_off = align_up_u64(p1_off + p1_b, kArcjetTensorAlignment);
    const uint64_t cb_off = align_up_u64(sc_off + sc_b, kArcjetTensorAlignment);
    const uint64_t total_bytes = align_up_u64(cb_off + cb_b, kArcjetTensorAlignment);

    // Host packing is complete: free the ~515 MiB raw W8 buffer immediately (unless the proxy3
    // packer still needs it in the same pass).
    if (!want_proxy3) std::vector<uint8_t>().swap(raw);
    if (hi6_lm_head_arena_ == nullptr || total_bytes > hi6_lm_head_arena_cap_) {
      if (hi6_lm_head_arena_ != nullptr) {
        backend_->free_device_arena(hi6_lm_head_arena_);
        hi6_lm_head_arena_ = nullptr;
        hi6_lm_head_arena_cap_ = 0;
      }
      auto ares = backend_->alloc_device_arena(total_bytes, /*zero_fill=*/false);
      if (!ares.ok()) {
        std::fprintf(stderr,
                     "[arcjet] warning: HI6 Screened LM Head alloc failed: %s\n",
                     ares.message().c_str());
      } else {
        hi6_lm_head_arena_ = ares.value();
        hi6_lm_head_arena_cap_ = total_bytes;
      }
    }
    if (hi6_lm_head_arena_ != nullptr) {
      auto* base = static_cast<uint8_t*>(hi6_lm_head_arena_);
      if (!(r = backend_->upload_to_device(base + p1_off, packed.hi6_p1.data(), p1_b)).ok() ||
          !(r = backend_->upload_to_device(base + sc_off, packed.p2_scales.data(), sc_b)).ok() ||
          !(r = backend_->upload_to_device(base + cb_off, packed.chunk_bound_f32.data(), cb_b))
               .ok()) {
        return r;
      }
      backend_->record_arena_upload_complete(hi6_lm_head_arena_);
      hi6_lm_head_.hi6_p1_dev = reinterpret_cast<const uint32_t*>(base + p1_off);
      hi6_lm_head_.p2_scales_dev = reinterpret_cast<const uint16_t*>(base + sc_off);
      hi6_lm_head_.chunk_bound_f32_dev = reinterpret_cast<const float*>(base + cb_off);
      hi6_lm_head_.w8_full = lm_head_;
      hi6_lm_head_.rows = packed.rows;
      hi6_lm_head_.cols = packed.cols;
      hi6_lm_head_.group_size = packed.group_size;
      hi6_lm_head_.bound_chunk_cols = packed.bound_chunk_cols;
      has_hi6_lm_head_ = true;
    }
  }

  if (want_proxy3) {
    xe::gemv::Proxy3PackedHost packed{};
    if (!xe::gemv::pack_w8_to_proxy3(raw.data(), lm_head_.rows, lm_head_.cols, gs, packed)) {
      return Result<void>::Err(ErrorCode::INTERNAL_ERROR,
                               "pack_w8_to_proxy3 failed for output.weight");
    }
    std::vector<uint8_t>().swap(raw);  // free raw W8 buffer as soon as host packing completes
    const uint64_t q3_b = static_cast<uint64_t>(packed.q3_p1.size()) * sizeof(uint32_t);
    const uint64_t p2_b = static_cast<uint64_t>(packed.p2_scale_zp.size()) * sizeof(uint16_t);
    const uint64_t q3_off = 0ULL;
    const uint64_t p2_off = align_up_u64(q3_off + q3_b, kArcjetTensorAlignment);
    const uint64_t total_bytes = align_up_u64(p2_off + p2_b, kArcjetTensorAlignment);

    if (proxy3_lm_head_arena_ == nullptr || total_bytes > proxy3_lm_head_arena_cap_) {
      if (proxy3_lm_head_arena_ != nullptr) {
        backend_->free_device_arena(proxy3_lm_head_arena_);
        proxy3_lm_head_arena_ = nullptr;
        proxy3_lm_head_arena_cap_ = 0;
      }
      auto ares = backend_->alloc_device_arena(total_bytes, /*zero_fill=*/false);
      if (!ares.ok()) {
        std::fprintf(stderr,
                     "[arcjet] warning: Proxy3 Screened LM Head alloc failed: %s\n",
                     ares.message().c_str());
      } else {
        proxy3_lm_head_arena_ = ares.value();
        proxy3_lm_head_arena_cap_ = total_bytes;
      }
    }
    if (proxy3_lm_head_arena_ != nullptr) {
      auto* base = static_cast<uint8_t*>(proxy3_lm_head_arena_);
      if (!(r = backend_->upload_to_device(base + q3_off, packed.q3_p1.data(), q3_b)).ok() ||
          !(r = backend_->upload_to_device(base + p2_off, packed.p2_scale_zp.data(), p2_b)).ok()) {
        return r;
      }
      backend_->record_arena_upload_complete(proxy3_lm_head_arena_);
      proxy3_lm_head_.q3_p1_dev = reinterpret_cast<const uint32_t*>(base + q3_off);
      proxy3_lm_head_.p2_scale_zp_dev = reinterpret_cast<const uint16_t*>(base + p2_off);
      proxy3_lm_head_.w8_full = lm_head_;
      proxy3_lm_head_.rows = packed.rows;
      proxy3_lm_head_.cols = packed.cols;
      proxy3_lm_head_.group_size = packed.group_size;
      has_proxy3_lm_head_ = true;
    }
  }
  return Result<void>::Ok();
}

Result<void> Qwen4Weights::upload_two_level_packed_to_backend(
    const xe::gemv::TwoLevelHeadPackedHost& packed) {
  if (backend_ == nullptr) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "upload_two_level_packed_to_backend: null backend");
  }
  const size_t total_bytes = xe::gemv::two_level_head_packed_device_bytes(packed);
  if (total_bytes == 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "upload_two_level_packed_to_backend: invalid packed geometry");
  }
  if (two_level_lm_head_dev_.arena_buf == nullptr || total_bytes > two_level_lm_head_arena_cap_) {
    if (two_level_lm_head_dev_.arena_buf != nullptr) {
      backend_->free_device_arena(two_level_lm_head_dev_.arena_buf);
      two_level_lm_head_dev_ = xe::gemv::TwoLevelHeadDeviceBuffer{};
      two_level_lm_head_arena_cap_ = 0;
    }
    auto ares = backend_->alloc_device_arena(total_bytes, /*zero_fill=*/false);
    if (!ares.ok()) return Result<void>::Err(ares.error(), ares.message());
    two_level_lm_head_dev_.arena_buf = ares.value();
    two_level_lm_head_dev_.arena_bytes = total_bytes;
    two_level_lm_head_arena_cap_ = total_bytes;
  }

  auto* base = static_cast<uint8_t*>(two_level_lm_head_dev_.arena_buf);
  AlignedBuffer stage;
  uint64_t off = 0ULL;
  auto upload_vec = [&](const void* src, size_t bytes, uint64_t& out_off) -> Result<void> {
    out_off = off;
    if (bytes == 0u) return Result<void>::Ok();
    // Stage through a 4096B-aligned host buffer so DMA/mock backends never see unaligned host src.
    auto sr = stage.ensure_capacity(bytes);
    if (!sr.ok()) return sr;
    std::memcpy(stage.data(), src, bytes);
    auto ur = backend_->upload_to_device(base + off, stage.data(), bytes);
    if (!ur.ok()) return ur;
    off = align_up_u64(off + bytes, kArcjetTensorAlignment);
    return Result<void>::Ok();
  };

  uint64_t o_h1_bits = 0, o_h1_mask = 0, o_h1_alpha = 0;
  uint64_t o_h2_q = 0, o_h2_sm = 0, o_h2_ow = 0, o_h2_os = 0, o_outl = 0, o_sub = 0;
  Result<void> r = upload_vec(packed.h1_gpu_bits.data(),
                              packed.h1_gpu_bits.size() * sizeof(uint32_t), o_h1_bits);
  if (!r.ok()) return r;
  r = upload_vec(packed.h1_out_masks.data(), packed.h1_out_masks.size() * sizeof(uint32_t),
                 o_h1_mask);
  if (!r.ok()) return r;
  r = upload_vec(packed.h1_alpha.data(), packed.h1_alpha.size() * sizeof(float), o_h1_alpha);
  if (!r.ok()) return r;
  r = upload_vec(packed.h2_q.data(), packed.h2_q.size() * sizeof(uint8_t), o_h2_q);
  if (!r.ok()) return r;
  r = upload_vec(packed.h2_sm.data(), packed.h2_sm.size() * sizeof(uint16_t), o_h2_sm);
  if (!r.ok()) return r;
  r = upload_vec(packed.h2_out_w.data(), packed.h2_out_w.size() * sizeof(int8_t), o_h2_ow);
  if (!r.ok()) return r;
  r = upload_vec(packed.h2_out_scale.data(), packed.h2_out_scale.size() * sizeof(float), o_h2_os);
  if (!r.ok()) return r;
  r = upload_vec(packed.outlier_cols.data(), packed.outlier_cols.size() * sizeof(uint32_t), o_outl);
  if (!r.ok()) return r;
  if (!packed.subset_ids.empty()) {
    r = upload_vec(packed.subset_ids.data(), packed.subset_ids.size() * sizeof(uint32_t), o_sub);
    if (!r.ok()) return r;
  }
  backend_->record_arena_upload_complete(two_level_lm_head_dev_.arena_buf);

  auto& v = two_level_lm_head_dev_.view;
  v.h1_gpu_bits_dev = reinterpret_cast<const uint32_t*>(base + o_h1_bits);
  v.h1_out_masks_dev = reinterpret_cast<const uint32_t*>(base + o_h1_mask);
  v.h1_alpha_dev = reinterpret_cast<const float*>(base + o_h1_alpha);
  v.h2_q_dev = base + o_h2_q;
  v.h2_sm_dev = reinterpret_cast<const uint16_t*>(base + o_h2_sm);
  v.h2_out_w_dev = reinterpret_cast<const int8_t*>(base + o_h2_ow);
  v.h2_out_scale_dev = reinterpret_cast<const float*>(base + o_h2_os);
  v.outlier_cols_dev = reinterpret_cast<const uint32_t*>(base + o_outl);
  v.subset_ids_dev =
      packed.subset_ids.empty() ? nullptr : reinterpret_cast<const uint32_t*>(base + o_sub);
  v.w_full = lm_head_;
  v.V = packed.V;
  v.H = packed.H;
  v.H_pad = packed.H_pad;
  v.num_groups_128 = packed.num_groups_128;
  v.top_outl = packed.top_outl;
  v.h1_alpha_mean = packed.h1_alpha_mean;
  return Result<void>::Ok();
}

Result<void> Qwen4Weights::rebuild_two_level_lm_head(const pack::ArcjetReader& reader) {
  has_two_level_lm_head_cpu_ = false;
  has_two_level_lm_head_gpu_ = false;
  two_level_lm_head_.reset();
  std::vector<uint8_t>().swap(two_level_lm_head_raw_);

  const char* tl_env_raw = std::getenv("ARCJET_LM_HEAD_2LVL");
  const bool tl_explicit = (tl_env_raw != nullptr && tl_env_raw[0] != '\0');
  const xe::gemv::TwoLevelHeadBackend req_backend =
      xe::gemv::lm_head_two_level_backend(xe::gemv::TwoLevelHeadBackend::Auto);
  two_level_lm_head_backend_ = req_backend;

  auto release_dev = [&]() {
    if (two_level_lm_head_dev_.arena_buf != nullptr && backend_ != nullptr) {
      backend_->free_device_arena(two_level_lm_head_dev_.arena_buf);
    }
    two_level_lm_head_dev_ = xe::gemv::TwoLevelHeadDeviceBuffer{};
    two_level_lm_head_arena_cap_ = 0;
  };

  if (req_backend == xe::gemv::TwoLevelHeadBackend::Disabled) {
    release_dev();
    return Result<void>::Ok();
  }
  // When ARCJET_LM_HEAD_2LVL is unset (default Auto), honor legacy ARCJET_LM_HEAD_HI6=0 as
  // disabling default-on screened LM head sidecars (explicit ARCJET_LM_HEAD_2LVL always wins).
  if (!tl_explicit) {
    const char* hi6_env_raw = std::getenv("ARCJET_LM_HEAD_HI6");
    if (hi6_env_raw != nullptr && hi6_env_raw[0] != '\0' && !xe::gemv::lm_head_hi6_enabled()) {
      release_dev();
      return Result<void>::Ok();
    }
  }
  // Stage-2 2-bit asymmetric quantization uses 128-column groups (g128): under default Auto mode,
  // require H >= 128 (at least one full g128 group, true on all real models like Qwen4 H=2048;
  // skips tiny H=64 legacy swap-unit mock tests unless explicitly opted in).
  if (!tl_explicit && lm_head_.cols < 128u) {
    release_dev();
    return Result<void>::Ok();
  }
  if (lm_head_.dtype != ArcjetDType::W8_XE && lm_head_.dtype != ArcjetDType::Q8_0_XE) {
    release_dev();
    return Result<void>::Ok();
  }
  const auto* td = reader.find_tensor("output.weight");
  if (!td || td->byte_size == 0 || lm_head_.rows == 0u || lm_head_.cols == 0u) {
    release_dev();
    return Result<void>::Ok();
  }
  const uint16_t gs =
      (lm_head_.dtype == ArcjetDType::Q8_0_XE || lm_head_.group_size == 0u) ? 32u
                                                                            : lm_head_.group_size;
  if (gs != 32u && gs != 128u) {
    release_dev();
    return Result<void>::Ok();
  }

#ifdef ARCJET_ENABLE_GPU
  constexpr bool kGpuBuildEnabled = true;
#else
  constexpr bool kGpuBuildEnabled = false;
#endif
  // Under Auto, prefer CpuTmac on AVX2/FMA/F16C hosts (and CPU-only builds) and skip building
  // and uploading the ~240 MiB GPU TwoLevelHead device buffers (saves ~240 MiB VRAM + ~15s load).
  const xe::gemv::TwoLevelHeadBackend load_backend = xe::gemv::plan_two_level_load_backend(
      req_backend, xe::gemv::two_level_head_host_has_avx2(), kGpuBuildEnabled);
  const bool want_cpu = (load_backend == xe::gemv::TwoLevelHeadBackend::CpuTmac);
  const bool want_gpu = (load_backend == xe::gemv::TwoLevelHeadBackend::GpuXe);

  // Conservative upfront ADR-0003 headroom guard covering raw W8 + packed Stage-1/2 + GPU sidecar.
  const uint64_t est_tables =
      static_cast<uint64_t>(lm_head_.rows) * (static_cast<uint64_t>(lm_head_.cols) / 2ULL + 128ULL);
  const uint64_t est_need = static_cast<uint64_t>(td->byte_size) +
                            est_tables * (want_gpu ? 2ULL : 1ULL);
  if (!backend_->check_host_headroom(est_need).ok()) {
    std::fprintf(stderr,
                 "[arcjet] warning: TwoLevelScreenedHead disabled: ADR-0003 headroom guard "
                 "rejected ~%llu MiB; falling back to unscreened/legacy lm_head\n",
                 static_cast<unsigned long long>(est_need >> 20));
    release_dev();
    return Result<void>::Ok();
  }

  std::vector<uint8_t> raw(static_cast<size_t>(td->byte_size));
  auto r = reader.read_tensor("output.weight", raw.data(), raw.size());
  if (!r.ok()) return r;

  xe::gemv::TwoLevelHeadConfig hcfg{};
  hcfg.V = lm_head_.rows;
  hcfg.H = lm_head_.cols;
  hcfg.K1 = std::min<uint32_t>(lm_head_.rows, xe::gemv::kTwoLevelDefaultK1);
  hcfg.K2 = std::min<uint32_t>(lm_head_.rows, xe::gemv::kTwoLevelDefaultK2Greedy);
  hcfg.max_k2 = std::min<uint32_t>(lm_head_.rows, xe::gemv::kTwoLevelDefaultK2Sampled);
  hcfg.top_outl = std::min<uint32_t>(lm_head_.cols, xe::gemv::kTwoLevelMaxOutliers);
  hcfg.max_m = xe::gemv::kTwoLevelMaxM;
  hcfg.build_gpu_plane = want_gpu;
  // ADR-0003 headroom already verified above against `backend_->check_host_headroom`.
  hcfg.min_host_headroom_bytes = 0ULL;

  // Move raw into member storage first so `TwoLevelScreenedHead` borrows a stable pointer!
  two_level_lm_head_raw_ = std::move(raw);
  auto head = std::make_unique<xe::gemv::TwoLevelScreenedHead>();
  r = head->build_from_w8_xe(two_level_lm_head_raw_.data(), gs, hcfg);
  if (!r.ok()) {
    std::fprintf(stderr, "[arcjet] warning: TwoLevelScreenedHead build skipped: %s\n",
                 r.message().c_str());
    std::vector<uint8_t>().swap(two_level_lm_head_raw_);
    release_dev();
    return Result<void>::Ok();
  }

  if (want_gpu) {
    auto ur = upload_two_level_packed_to_backend(head->packed_host());
    if (ur.ok()) {
      has_two_level_lm_head_gpu_ = true;
    } else {
      std::fprintf(stderr, "[arcjet] warning: TwoLevelScreenedHead GPU upload skipped: %s\n",
                   ur.message().c_str());
      release_dev();
    }
  } else {
    release_dev();
  }

  if (want_cpu) {
    two_level_lm_head_ = std::move(head);
    has_two_level_lm_head_cpu_ = true;
  } else {
    std::vector<uint8_t>().swap(two_level_lm_head_raw_);
  }
  return Result<void>::Ok();
}

Result<void> Qwen4Weights::recalibrate_two_level_lm_head_outliers(const float* h_samples,
                                                                  uint32_t num_samples) {
  if (!has_two_level_lm_head_cpu()) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "TwoLevelScreenedHead CPU instance not initialized");
  }
  const uint32_t top_outl =
      std::min<uint32_t>(lm_head_.cols, xe::gemv::kTwoLevelMaxOutliers);
  auto cols_res =
      xe::gemv::calibrate_outlier_channels(h_samples, num_samples, lm_head_.cols, top_outl);
  if (!cols_res.ok()) {
    return Result<void>::Err(cols_res.error(), cols_res.message());
  }
  auto sorted_cols = std::move(cols_res.value());
  std::sort(sorted_cols.begin(), sorted_cols.end());
  if (two_level_lm_head_->packed_host().outlier_cols == sorted_cols) {
    return Result<void>::Ok();
  }
  auto rr = two_level_lm_head_->recalibrate_outliers(
      sorted_cols.data(), static_cast<uint32_t>(sorted_cols.size()));
  if (!rr.ok()) return rr;
  if (has_two_level_lm_head_gpu_) {
    auto ur = upload_two_level_packed_to_backend(two_level_lm_head_->packed_host());
    if (!ur.ok()) return ur;
  }
  return Result<void>::Ok();
}

Result<void> Qwen4Weights::read_tok_embd_row(uint32_t token_id, float* out_row) const {
  if (!out_row || tok_embd_.rows == 0u || tok_embd_.cols == 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "read_tok_embd_row: invalid output or unloaded weights");
  }
  const uint32_t V = tok_embd_.rows;
  const uint32_t H = tok_embd_.cols;
  if (token_id >= V) {
    std::memset(out_row, 0, static_cast<size_t>(H) * sizeof(float));
    return Result<void>::Ok();
  }
  if (loaded_arcjet_path_.empty() || tok_embd_byte_size_ == 0ULL) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "read_tok_embd_row: source .arcjet file offset unavailable");
  }

  constexpr uint32_t kCacheSlots = 2048u;
  constexpr uint32_t kCacheMask = kCacheSlots - 1u;
  const uint32_t slot = (token_id * 2654435761u) & kCacheMask;

  std::lock_guard<std::mutex> lk(tok_embd_cache_mu_);
  if (tok_embd_cache_tags_.empty()) {
    tok_embd_cache_tags_.assign(kCacheSlots, 0xFFFFFFFFu);
    tok_embd_cache_f32_.assign(static_cast<size_t>(kCacheSlots) * H, 0.0f);
  }
  if (tok_embd_cache_tags_[slot] == token_id) {
    const float* cached = tok_embd_cache_f32_.data() + static_cast<size_t>(slot) * H;
    std::memcpy(out_row, cached, static_cast<size_t>(H) * sizeof(float));
    return Result<void>::Ok();
  }
  if (tok_embd_fd_ < 0) {
#ifdef O_CLOEXEC
    tok_embd_fd_ = ::open(loaded_arcjet_path_.c_str(), O_RDONLY | O_CLOEXEC);
#else
    tok_embd_fd_ = ::open(loaded_arcjet_path_.c_str(), O_RDONLY);
#endif
    if (tok_embd_fd_ < 0) {
      return Result<void>::Err(ErrorCode::IO_ERROR,
                               "read_tok_embd_row: failed to open " + loaded_arcjet_path_);
    }
  }

  if (tok_embd_.dtype == ArcjetDType::FP32) {
    const uint64_t off = tok_embd_file_offset_ + static_cast<uint64_t>(token_id) * H * sizeof(float);
    auto r1 = pread_exact_buffered(tok_embd_fd_, out_row, static_cast<size_t>(H) * sizeof(float), off);
    if (!r1.ok()) return r1;
  } else {
    // v1.8 Review 1 fix (#13 + #16): ALL `*_XE` matrices (FP16_XE VNNI2, W8_XE g32/64/128,
    // Q8_0_XE, W4_XE sym/asym, IQ4_XS_XE, Q4_K_XE, Q5_K_XE, Q6_K_XE) are 8-row-block-major.
    // `pread` ONLY the single 8-row block `nb = token_id >> 3` per plane into pre-allocated
    // member scratch (zero steady-state heap allocs) and dequantize via bit-exact
    // `arcjet::cpu::dequant_matrix(..., N=8, K=H)`.
    const uint64_t nb_cnt = (static_cast<uint64_t>(V) + 7ULL) >> 3u;
    const uint64_t nb = static_cast<uint64_t>(token_id) >> 3u;
    const uint32_t lane = token_id & 7u;
    uint16_t eff_gs = tok_embd_.group_size;
    std::array<uint64_t, 4> plane_per_nb{};
    uint32_t n_planes = 0u;

    switch (tok_embd_.dtype) {
      case ArcjetDType::FP16_XE: {
        const uint64_t kp16 = align_up_u64(H, 16ULL);
        plane_per_nb[0] = (kp16 / 16ULL) * 256ULL;
        n_planes = 1u;
        break;
      }
      case ArcjetDType::Q8_0_XE:
      case ArcjetDType::W8_XE: {
        eff_gs = (tok_embd_.dtype == ArcjetDType::Q8_0_XE || eff_gs == 0u) ? 32u : eff_gs;
        if ((eff_gs % 32u) != 0u) {
          return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                                   "read_tok_embd_row: invalid W8_XE group_size");
        }
        const uint64_t kp = align_up_u64(H, eff_gs);
        plane_per_nb[0] = (kp / 32ULL) * 256ULL;
        plane_per_nb[1] = (kp / eff_gs) * 16ULL;
        n_planes = 2u;
        break;
      }
      case ArcjetDType::W4_XE: {
        eff_gs = (eff_gs == 0u) ? 32u : eff_gs;
        if ((eff_gs % 32u) != 0u) {
          return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                                   "read_tok_embd_row: invalid W4_XE group_size");
        }
        const uint64_t kp = align_up_u64(H, eff_gs);
        plane_per_nb[0] = (kp / 32ULL) * 128ULL;
        plane_per_nb[1] = (kp / eff_gs) * 16ULL;
        n_planes = 2u;
        if (tok_embd_.has_zero_point) {
          plane_per_nb[2] = plane_per_nb[1];
          n_planes = 3u;
        }
        break;
      }
      case ArcjetDType::IQ4_XS_XE: {
        const uint64_t kp = align_up_u64(H, 256ULL);
        plane_per_nb[0] = (kp / 32ULL) * 128ULL;
        plane_per_nb[1] = (kp / 32ULL) * 8ULL;
        plane_per_nb[2] = (kp / 256ULL) * 16ULL;
        n_planes = 3u;
        break;
      }
      case ArcjetDType::Q4_K_XE: {
        const uint64_t kp = align_up_u64(H, 256ULL);
        plane_per_nb[0] = (kp / 32ULL) * 128ULL;
        plane_per_nb[1] = (kp / 32ULL) * 16ULL;
        plane_per_nb[2] = (kp / 256ULL) * 32ULL;
        n_planes = 3u;
        break;
      }
      case ArcjetDType::Q5_K_XE: {
        const uint64_t kp = align_up_u64(H, 256ULL);
        plane_per_nb[0] = (kp / 32ULL) * 128ULL;
        plane_per_nb[1] = (kp / 32ULL) * 32ULL;
        plane_per_nb[2] = (kp / 32ULL) * 16ULL;
        plane_per_nb[3] = (kp / 256ULL) * 32ULL;
        n_planes = 4u;
        break;
      }
      case ArcjetDType::Q6_K_XE: {
        const uint64_t kp = align_up_u64(H, 256ULL);
        plane_per_nb[0] = (kp / 32ULL) * 128ULL;
        plane_per_nb[1] = (kp / 32ULL) * 64ULL;
        plane_per_nb[2] = (kp / 16ULL) * 8ULL;
        plane_per_nb[3] = (kp / 256ULL) * 16ULL;
        n_planes = 4u;
        break;
      }
      case ArcjetDType::W6_XE: {
        eff_gs = (eff_gs == 0u) ? 64u : eff_gs;
        if (eff_gs != 32u && eff_gs != 64u) {
          return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                                   "read_tok_embd_row: invalid W6_XE group_size");
        }
        const uint64_t kp = align_up_u64(H, eff_gs);
        plane_per_nb[0] = (kp / 32ULL) * 192ULL;
        plane_per_nb[1] = (kp / eff_gs) * 16ULL;
        n_planes = 2u;
        break;
      }
      case ArcjetDType::W5_XE: {
        eff_gs = (eff_gs == 0u) ? 64u : eff_gs;
        if (eff_gs != 32u && eff_gs != 64u) {
          return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                                   "read_tok_embd_row: invalid W5_XE group_size");
        }
        const uint64_t kp = align_up_u64(H, 64ULL);
        plane_per_nb[0] = (kp / 64ULL) * 320ULL;
        plane_per_nb[1] = (kp / eff_gs) * 16ULL;
        n_planes = 2u;
        break;
      }
      default:
        return Result<void>::Err(ErrorCode::UNSUPPORTED,
                                 "read_tok_embd_row: unsupported token_embd dtype");
    }

    uint64_t single_blk_bytes = 0ULL;
    for (uint32_t p = 0u; p < n_planes; ++p) single_blk_bytes += plane_per_nb[p];
    if (tok_embd_blk_scratch_.size() < static_cast<size_t>(single_blk_bytes)) {
      tok_embd_blk_scratch_.resize(static_cast<size_t>(single_blk_bytes));
    }
    if (tok_embd_deq_scratch_.size() < static_cast<size_t>(8u) * H) {
      tok_embd_deq_scratch_.resize(static_cast<size_t>(8u) * H);
    }

    uint64_t file_plane_base = tok_embd_file_offset_;
    size_t dst_off = 0u;
    for (uint32_t p = 0u; p < n_planes; ++p) {
      const uint64_t p_bytes = plane_per_nb[p];
      auto rr = pread_exact_buffered(tok_embd_fd_, tok_embd_blk_scratch_.data() + dst_off,
                                     static_cast<size_t>(p_bytes), file_plane_base + nb * p_bytes);
      if (!rr.ok()) return rr;
      file_plane_base += nb_cnt * p_bytes;
      dst_off += static_cast<size_t>(p_bytes);
    }

    if (!cpu::dequant_matrix(tok_embd_.dtype, tok_embd_blk_scratch_.data(),
                             tok_embd_deq_scratch_.data(), /*N=*/8u, H, eff_gs,
                             tok_embd_.has_zero_point)) {
      return Result<void>::Err(ErrorCode::INTERNAL_ERROR,
                               "read_tok_embd_row: cpu::dequant_matrix failed");
    }
    std::memcpy(out_row, tok_embd_deq_scratch_.data() + static_cast<size_t>(lane) * H,
                static_cast<size_t>(H) * sizeof(float));
  }

  float* dst_cache = tok_embd_cache_f32_.data() + static_cast<size_t>(slot) * H;
  std::memcpy(dst_cache, out_row, static_cast<size_t>(H) * sizeof(float));
  tok_embd_cache_tags_[slot] = token_id;
  return Result<void>::Ok();
}

Result<void> Qwen4Weights::load(const std::string& arcjet_path,
                                runtime::ZeArenaAllocator* allocator,
                                bool load_mtp,
                                runtime::ZeContext* ctx) {
  unload();
  if (!allocator) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "Qwen4Weights::load: null allocator");
  }
  auto wrapped = std::make_unique<ZeWeightArenaBackend>(allocator, ctx);
  WeightArenaBackend* raw = wrapped.get();
  auto r = load(arcjet_path, raw, load_mtp);
  if (!r.ok()) return r;
  allocator_ = allocator;
  owned_backend_ = std::move(wrapped);
  backend_ = owned_backend_.get();
  return Result<void>::Ok();
}

bool parse_hetero_moe_env(const char* raw, bool default_val) noexcept {
  if (raw == nullptr || raw[0] == '\0') return default_val;
  std::string v(raw);
  for (char& c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  if (v == "1" || v == "true" || v == "on" || v == "yes") return true;
  if (v == "0" || v == "false" || v == "off" || v == "no") return false;
  warn_invalid_env_once("ARCJET_HETERO_MOE", raw, "0|1|on|off", default_val ? "1" : "0");
  return default_val;
}

HeteroMoePlan resolve_hetero_moe_plan(const char* env_raw,
                                      ArcjetDType gate_up_dtype,
                                      ArcjetDType down_dtype,
                                      uint16_t down_group_size,
                                      uint32_t total_inter,
                                      bool host_has_avx_vnni,
                                      bool headroom_ok) noexcept {
  HeteroMoePlan plan{};
  plan.total_inter = total_inter;
  plan.gpu_inter = total_inter;
  plan.cpu_inter = 0u;
  plan.requested = parse_hetero_moe_env(env_raw, /*default_val=*/false);
  if (!plan.requested) {
    plan.disable_reason = "ARCJET_HETERO_MOE=0";
    return plan;
  }
  if (!host_has_avx_vnni) {
    plan.disable_reason = "AVX-VNNI unavailable on host CPU";
    return plan;
  }
  if (!headroom_ok) {
    plan.disable_reason = "ADR-0003 >= 6 GiB host-RAM headroom guard refused split";
    return plan;
  }
  const bool supported_gu =
      (gate_up_dtype == ArcjetDType::W4_XE || gate_up_dtype == ArcjetDType::IQ4_XS_XE);
  const bool supported_dn =
      (down_dtype == ArcjetDType::W4_XE || down_dtype == ArcjetDType::IQ4_XS_XE);
  if (!supported_gu || !supported_dn) {
    plan.disable_reason = "unsupported MoE expert dtype for CPU+GPU split";
    return plan;
  }
  const uint32_t gpu_i =
      runtime::recommended_gpu_intermediate_size(down_dtype, total_inter, down_group_size);
  if (gpu_i == 0u || gpu_i >= total_inter) {
    plan.disable_reason = "total_intermediate_size not splittable";
    return plan;
  }
  plan.enabled = true;
  plan.gpu_inter = gpu_i;
  plan.cpu_inter = total_inter - gpu_i;
  plan.isa = runtime::CpuMoeIsa::kAvxVnni;
  return plan;
}

Result<void> Qwen4Weights::load_hetero_moe_split_experts(const pack::ArcjetReader& reader,
                                                         const HeteroMoePlan& plan) {
  const uint32_t L = config_.num_hidden_layers;
  const uint32_t H = config_.hidden_size;
  const uint32_t E = config_.num_experts;
  if (L == 0u || E == 0u || !plan.enabled || plan.gpu_inter == 0u || plan.cpu_inter == 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "load_hetero_moe_split_experts: invalid hetero MoE plan");
  }
  const auto* tg0 = reader.find_tensor("blk.0.ffn_gate_exps.weight");
  const auto* td0 = reader.find_tensor("blk.0.ffn_down_exps.weight");
  if (!tg0 || !td0 || tg0->ndim != 3 || td0->ndim != 3) {
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                             "load_hetero_moe_split_experts: missing blk.0 routed expert tensors");
  }
  const auto gu_dtype = static_cast<ArcjetDType>(tg0->dtype);
  const auto dn_dtype = static_cast<ArcjetDType>(td0->dtype);
  const uint16_t gu_gs = tg0->quant_group_size;
  const uint16_t dn_gs = td0->quant_group_size;
  const bool gu_zp =
      (gu_dtype == ArcjetDType::W4_XE) &&
      ((tg0->byte_size / E) == w4_expected_bytes(plan.total_inter, H, gu_gs, true));
  const bool dn_zp =
      (dn_dtype == ArcjetDType::W4_XE) &&
      ((td0->byte_size / E) == w4_expected_bytes(H, plan.total_inter, dn_gs, true));

  auto mr = hetero_mailbox_owner_.init(allocator_);
  if (!mr.ok()) return mr;

  runtime::CpuMoeConfig ccfg{};
  ccfg.num_layers = L;
  ccfg.num_experts = E;
  ccfg.hidden_size = H;
  ccfg.total_intermediate_size = plan.total_inter;
  ccfg.gpu_intermediate_size = plan.gpu_inter;
  ccfg.shared_intermediate_size = 0u;
  ccfg.max_tokens = runtime::kHeteroMaxTokens;
  ccfg.max_top_k = std::max<uint32_t>(config_.num_experts_per_tok, 1u);
  ccfg.gate_up_dtype = gu_dtype;
  ccfg.down_dtype = dn_dtype;
  ccfg.gate_up_group_size = gu_gs;
  ccfg.down_group_size = dn_gs;
  ccfg.gate_up_has_zero_point = gu_zp;
  ccfg.down_has_zero_point = dn_zp;
  ccfg.has_shared_expert = false;
  ccfg.isa = plan.isa;
  ccfg.num_threads = hetero_test_override_ ? 2u : 0u;
  ccfg.simulated_mem_available_bytes = hetero_test_sim_mem_avail_;

  cpu_moe_worker_ = std::make_unique<runtime::CpuMoeWorker>();
  auto ir = cpu_moe_worker_->init(ccfg, hetero_mailbox_owner_.get());
  if (!ir.ok()) {
    cpu_moe_worker_.reset();
    hetero_mailbox_owner_.reset();
    return ir;
  }

  // Stream layer-by-layer (peak 1 layer host temp buffer), populating CpuMoeWorker THP slab
  // [I_gpu..I) AND packing GPU [0..I_gpu) into <= 2 GiB interleaved USM_Device arenas with
  // strict ZERO RAM duplication!
  std::vector<uint8_t> raw_g, raw_u, raw_d;
  AlignedBuffer upload_stage;

  // Estimate per-layer GPU interleaved block size from layer 0 split so arenas stay <= 2 GiB.
  uint64_t cur_arena_off = 0ULL;
  uint64_t cur_arena_cap = 0ULL;
  uint8_t* cur_arena_base = nullptr;

  hetero_gpu_routed_bytes_ = 0ULL;
  hetero_cpu_routed_bytes_ = 0ULL;

  for (uint32_t l = 0u; l < L; ++l) {
    const std::string pfx = "blk." + std::to_string(l) + ".";
    const auto* tg = reader.find_tensor(pfx + "ffn_gate_exps.weight");
    const auto* tu = reader.find_tensor(pfx + "ffn_up_exps.weight");
    const auto* td = reader.find_tensor(pfx + "ffn_down_exps.weight");
    if (!tg || !tu || !td) {
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                               "Missing routed expert tensors at layer " + std::to_string(l));
    }
    raw_g.resize(static_cast<size_t>(tg->byte_size));
    raw_u.resize(static_cast<size_t>(tu->byte_size));
    raw_d.resize(static_cast<size_t>(td->byte_size));
    auto r = reader.read_tensor(pfx + "ffn_gate_exps.weight", raw_g.data(), raw_g.size());
    if (!r.ok()) return r;
    r = reader.read_tensor(pfx + "ffn_up_exps.weight", raw_u.data(), raw_u.size());
    if (!r.ok()) return r;
    r = reader.read_tensor(pfx + "ffn_down_exps.weight", raw_d.data(), raw_d.size());
    if (!r.ok()) return r;

    runtime::PackedExpertTripletView view{};
    view.gate_data = raw_g.data();
    view.up_data = raw_u.data();
    view.down_data = raw_d.data();
    view.gate_up_dtype = static_cast<ArcjetDType>(tg->dtype);
    view.down_dtype = static_cast<ArcjetDType>(td->dtype);
    view.gate_up_group_size = tg->quant_group_size;
    view.down_group_size = td->quant_group_size;
    view.gate_up_has_zero_point = gu_zp;
    view.down_has_zero_point = dn_zp;
    view.num_experts = E;
    view.hidden_size = H;
    view.total_intermediate_size = plan.total_inter;

    r = cpu_moe_worker_->load_layer_from_packed(l, view, nullptr);
    if (!r.ok()) return r;

    auto sres = runtime::split_expert_weights_for_cpu(view, plan.gpu_inter, /*extract_gpu=*/true);
    if (!sres.ok()) return Result<void>::Err(sres.error(), sres.message());
    const auto& sp = sres.value();

    hetero_gpu_routed_bytes_ += static_cast<uint64_t>(E) *
                                (sp.gpu_gate_per_expert_bytes + sp.gpu_up_per_expert_bytes +
                                 sp.gpu_down_per_expert_bytes);
    hetero_cpu_routed_bytes_ += static_cast<uint64_t>(E) *
                                (sp.cpu_gate_per_expert_bytes + sp.cpu_up_per_expert_bytes +
                                 sp.cpu_down_per_expert_bytes);

    // Interleave [gate_e, up_e, down_e] per expert on GPU with XMX 256B alignment.
    const uint64_t off_g = 0ULL;
    const uint64_t off_u = align_up_u64(off_g + sp.gpu_gate_per_expert_bytes, kArcjetXmxTensorAlignment);
    const uint64_t off_d = align_up_u64(off_u + sp.gpu_up_per_expert_bytes, kArcjetXmxTensorAlignment);
    const uint64_t jstride = align_up_u64(off_d + sp.gpu_down_per_expert_bytes, kArcjetXmxTensorAlignment);
    const uint64_t layer_gpu_bytes = align_up_u64(static_cast<uint64_t>(E) * jstride, kArcjetTensorAlignment);

    if (cur_arena_base == nullptr || cur_arena_off + layer_gpu_bytes > cur_arena_cap) {
      if (cur_arena_base != nullptr) {
        backend_->record_arena_upload_complete(cur_arena_base);
      }
      const uint32_t rem_layers = L - l;
      const uint64_t layers_per_arena = std::max<uint64_t>(
          1ULL, std::min<uint64_t>(rem_layers, kArcjetMaxArenaBytes / std::max<uint64_t>(layer_gpu_bytes, 1ULL)));
      const uint64_t alloc_bytes = align_up_u64(layers_per_arena * layer_gpu_bytes, kArcjetTensorAlignment);
      auto ares = backend_->alloc_device_arena(alloc_bytes, /*zero_fill=*/false);
      if (!ares.ok()) return Result<void>::Err(ares.error(), ares.message());
      hetero_gpu_moe_arenas_.push_back(ares.value());
      cur_arena_base = static_cast<uint8_t*>(ares.value());
      cur_arena_cap = alloc_bytes;
      cur_arena_off = 0ULL;
    }

    auto sr = upload_stage.ensure_capacity(static_cast<size_t>(layer_gpu_bytes));
    if (!sr.ok()) return sr;
    std::memset(upload_stage.data(), 0, static_cast<size_t>(layer_gpu_bytes));
    for (uint32_t e = 0u; e < E; ++e) {
      uint8_t* dst_e = upload_stage.data() + static_cast<size_t>(e) * jstride;
      std::memcpy(dst_e + off_g, sp.gpu_gate.data() + static_cast<size_t>(e) * sp.gpu_gate_per_expert_bytes,
                  static_cast<size_t>(sp.gpu_gate_per_expert_bytes));
      std::memcpy(dst_e + off_u, sp.gpu_up.data() + static_cast<size_t>(e) * sp.gpu_up_per_expert_bytes,
                  static_cast<size_t>(sp.gpu_up_per_expert_bytes));
      std::memcpy(dst_e + off_d, sp.gpu_down.data() + static_cast<size_t>(e) * sp.gpu_down_per_expert_bytes,
                  static_cast<size_t>(sp.gpu_down_per_expert_bytes));
    }
    auto ur = backend_->upload_to_device(cur_arena_base + cur_arena_off, upload_stage.data(),
                                         static_cast<size_t>(layer_gpu_bytes));
    if (!ur.ok()) return ur;

    uint8_t* layer_dev = cur_arena_base + cur_arena_off;
    auto make_split_view = [](const void* data, uint32_t rows, uint32_t cols, ArcjetDType dt,
                              uint16_t gs, bool zp, uint64_t stride) {
      xe::QuantMatrixView mv{};
      mv.data = data;
      mv.rows = rows;
      mv.cols = cols;
      mv.dtype = dt;
      mv.group_size = gs;
      mv.has_zero_point = zp;
      mv.expert_stride_bytes = stride;
      return mv;
    };
    auto& moe = layers_[l].moe;
    moe.w_exp_gate =
        make_split_view(layer_dev + off_g, plan.gpu_inter, H, view.gate_up_dtype, gu_gs, gu_zp, jstride);
    moe.w_exp_up =
        make_split_view(layer_dev + off_u, plan.gpu_inter, H, view.gate_up_dtype, gu_gs, gu_zp, jstride);
    moe.w_exp_down =
        make_split_view(layer_dev + off_d, H, plan.gpu_inter, view.down_dtype, dn_gs, dn_zp, jstride);

    cur_arena_off += layer_gpu_bytes;
  }

  if (cur_arena_base != nullptr) {
    backend_->record_arena_upload_complete(cur_arena_base);
  }

  hetero_moe_active_ = true;
  hetero_gpu_inter_ = plan.gpu_inter;
  hetero_cpu_inter_ = plan.cpu_inter;
  std::fprintf(stderr,
               "[arcjet-hetero] ARCJET_HETERO_MOE=1 ACTIVE: I_gpu=%u / I_cpu=%u (total=%u, "
               "gpu=%.1f MiB, cpu_thp=%.1f MiB, isa=%s, threads=%u)\n",
               hetero_gpu_inter_, hetero_cpu_inter_, plan.total_inter,
               static_cast<double>(hetero_gpu_routed_bytes_) / (1024.0 * 1024.0),
               static_cast<double>(hetero_cpu_routed_bytes_) / (1024.0 * 1024.0),
               runtime::cpu_moe_isa_name(cpu_moe_worker_->active_isa()),
               cpu_moe_worker_->num_threads());
  return Result<void>::Ok();
}

Result<void> Qwen4Weights::load(const std::string& arcjet_path,
                                WeightArenaBackend* backend,
                                bool load_mtp) {
  unload();
  if (!backend) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "Qwen4Weights::load: null backend");
  }

  const auto t_start = std::chrono::steady_clock::now();
  pack::ArcjetReader reader;
  auto r = reader.open(arcjet_path);
  if (!r.ok()) return r;

  HeteroMoePlan hetero_plan{};
  if (reader.config().num_hidden_layers > 0u) {
    const auto* tg0 = reader.find_tensor("blk.0.ffn_gate_exps.weight");
    const auto* td0 = reader.find_tensor("blk.0.ffn_down_exps.weight");
    if (tg0 != nullptr && td0 != nullptr && tg0->ndim == 3 && td0->ndim == 3) {
      const bool has_vnni =
          hetero_test_override_ ? true : runtime::cpu_supports_moe_isa(runtime::CpuMoeIsa::kAvxVnni);
      const uint64_t est_routed =
          static_cast<uint64_t>(reader.config().num_hidden_layers) *
          (tg0->byte_size * 2ULL + td0->byte_size);
      const bool headroom_ok = backend->check_host_headroom(est_routed).ok();
      hetero_plan = resolve_hetero_moe_plan(
          std::getenv("ARCJET_HETERO_MOE"), static_cast<ArcjetDType>(tg0->dtype),
          static_cast<ArcjetDType>(td0->dtype), td0->quant_group_size,
          static_cast<uint32_t>(tg0->shape[1]), has_vnni, headroom_ok);
      if (hetero_test_override_ && hetero_plan.enabled) {
        hetero_plan.isa = hetero_test_isa_;
      }
      if (hetero_plan.requested && !hetero_plan.enabled) {
        std::fprintf(stderr,
                     "[arcjet-hetero] ARCJET_HETERO_MOE=1 disabled (%s); falling back to 100%% GPU\n",
                     hetero_plan.disable_reason);
      }
    }
  }

  auto plan_res =
      build_weight_load_plan(reader, load_mtp, /*exclude_backbone_routed_moe=*/hetero_plan.enabled);
  if (!plan_res.ok()) return Result<void>::Err(plan_res.error(), plan_res.message());
  const auto& plan = plan_res.value();

  // Pre-validate full Qwen4 tensor schema before allocating any USM_Device memory.
  const std::vector<void*> empty_arenas;
  auto dry_views = resolve_views_from_plan(
      reader, plan, empty_arenas, load_mtp, /*dry_run=*/true,
      /*skip_backbone_routed_moe=*/hetero_plan.enabled);
  if (!dry_views.ok()) return Result<void>::Err(dry_views.error(), dry_views.message());

  backend_ = backend;
  config_ = reader.config();
  loaded_mtp_ = load_mtp;
  has_hadamard_w4_ = (reader.header().flags & header_flags::kHadamardW4) != 0;
  const bool apply_smooth = kv_smooth_fold_enabled();

  const uint64_t shmem_total_before = runtime::query_host_shmem_huge_bytes();
  std::vector<ArenaFingerprint> fps;
  StreamArenaSummary stream_sum{};
  r = stream_plan_into_arenas(arcjet_path, reader, plan, backend_, /*allocate_fresh=*/true,
                              apply_smooth, load_mtp, device_arenas_, loaded_arena_capacities_, fps,
                              stream_sum);
  if (!r.ok()) {
    unload();
    return r;
  }
  const uint64_t shmem_total_after = runtime::query_host_shmem_huge_bytes();

  auto views_res = resolve_views_from_plan(
      reader, plan, device_arenas_, load_mtp, /*dry_run=*/false,
      /*skip_backbone_routed_moe=*/hetero_plan.enabled);
  if (!views_res.ok()) {
    unload();
    return Result<void>::Err(views_res.error(), views_res.message());
  }
  auto& views = views_res.value();

  loaded_arena_records_.resize(fps.size());
  for (size_t i = 0; i < fps.size(); ++i) {
    loaded_arena_records_[i] = {fps[i].crc32c,        fps[i].byte_size,       fps[i].content_offset,
                                fps[i].layout_hash,  fps[i].has_qsa_norms,   fps[i].qk_smooth_folded,
                                fps[i].valid};
  }
  qk_smooth_folded_ = apply_smooth;
  total_weight_bytes_ = stream_sum.bytes_streamed;
  indexer_n_heads_ = views.indexer_n_heads;
  indexer_head_dim_ = views.indexer_head_dim;
  ple_embed_dim_ = views.ple_embed_dim;
  tok_embd_ = views.tok_embd;
  hc_head_ = views.hc_head;
  lm_head_ = views.lm_head;
  ple_ = views.ple;
  layers_ = std::move(views.layers);
  mtp_ = views.mtp;
  loaded_lm_head_desc_ = views.lm_head_desc;
  has_loaded_lm_head_desc_ = true;
  loaded_arcjet_path_ = arcjet_path;
  if (const auto* te = reader.find_tensor("token_embd.weight");
      te != nullptr && te->arena_id < reader.arenas().size()) {
    tok_embd_file_offset_ = reader.arenas()[te->arena_id].file_offset + te->arena_offset;
    tok_embd_byte_size_ = te->byte_size;
  }

  if (hetero_plan.enabled) {
    r = load_hetero_moe_split_experts(reader, hetero_plan);
    if (!r.ok()) {
      unload();
      return r;
    }
    total_weight_bytes_ += hetero_gpu_routed_bytes_;
  }

  r = rebuild_hi4_lo4_lm_head(reader);
  if (!r.ok()) {
    unload();
    return r;
  }
  r = rebuild_screened_lm_head(reader);
  if (!r.ok()) {
    unload();
    return r;
  }
  r = rebuild_two_level_lm_head(reader);
  if (!r.ok()) {
    unload();
    return r;
  }

  if (!layers_.empty()) {
    dtype_summary_ = std::string(dtype_name(layers_[0].moe.w_exp_gate.dtype)) + "/" +
                     std::string(dtype_name(layers_[0].moe.w_exp_down.dtype));
  } else {
    dtype_summary_.clear();
  }

  const double wall_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
  const double load_gbps =
      (wall_ms > 0.0) ? (static_cast<double>(stream_sum.bytes_streamed) / (wall_ms * 1.0e6)) : 0.0;

  arena_telemetry_ = build_arena_telemetry(reader, plan, device_arenas_, layers_, backend_,
                                           shmem_total_before, shmem_total_after,
                                           stream_sum.used_direct_io, /*loaded_in_place=*/false,
                                           stream_sum.io_threads, wall_ms, load_gbps);
  publish_last_telemetry(arena_telemetry_);
  return Result<void>::Ok();
}

Result<void> Qwen4Weights::validate_reload_plan(const pack::ArcjetReader& reader,
                                                const detail::WeightLoadPlan& plan,
                                                bool load_mtp) const {
  if (!is_loaded()) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "can_reload_in_place requires currently loaded Qwen4Weights");
  }
  if (has_hetero_moe()) {
    return Result<void>::Err(
        ErrorCode::UNSUPPORTED,
        "can_reload_in_place is unsupported while ARCJET_HETERO_MOE split is active");
  }
  if (load_mtp != loaded_mtp_) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "can_reload_in_place: load_mtp mode differs from active model");
  }
  if (!configs_compatible_for_reload(config_, reader.config(), load_mtp)) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "can_reload_in_place: ArcjetModelConfig geometry differs");
  }

  if (plan.dst_arenas.size() != device_arenas_.size() ||
      plan.dst_arenas.size() != loaded_arena_capacities_.size()) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "can_reload_in_place: destination arena count mismatch");
  }

  for (size_t i = 0; i < plan.dst_arenas.size(); ++i) {
    const auto& am = plan.dst_arenas[i];
    const bool have_arena = (device_arenas_[i] != nullptr);
    if (am.wanted != have_arena) {
      return Result<void>::Err(ErrorCode::UNSUPPORTED,
                               "can_reload_in_place: arena presence mask mismatch");
    }
    if (am.wanted && am.byte_size > loaded_arena_capacities_[i]) {
      return Result<void>::Err(ErrorCode::UNSUPPORTED,
                               "can_reload_in_place: target arena exceeds resident capacity");
    }
  }

  const std::vector<void*> empty_arenas;
  auto dry_views = resolve_views_from_plan(reader, plan, empty_arenas, load_mtp, /*dry_run=*/true);
  if (!dry_views.ok()) {
    return Result<void>::Err(dry_views.error(), dry_views.message());
  }
  if (dry_views.value().ple.present != ple_.present ||
      dry_views.value().mtp.present != mtp_.present ||
      dry_views.value().indexer_n_heads != indexer_n_heads_ ||
      dry_views.value().indexer_head_dim != indexer_head_dim_ ||
      (ple_.present && dry_views.value().ple_embed_dim != ple_embed_dim_)) {
    return Result<void>::Err(
        ErrorCode::UNSUPPORTED,
        "can_reload_in_place: PLE/MTP/indexer geometry differs from active model");
  }

  return Result<void>::Ok();
}

Result<void> Qwen4Weights::can_reload_in_place(const std::string& arcjet_path,
                                               bool load_mtp) const {
  if (!is_loaded()) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "can_reload_in_place requires currently loaded Qwen4Weights");
  }
  if (load_mtp != loaded_mtp_) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "can_reload_in_place: load_mtp mode differs from active model");
  }

  pack::ArcjetReader reader;
  auto r = reader.open(arcjet_path);
  if (!r.ok()) return r;

  if (!configs_compatible_for_reload(config_, reader.config(), load_mtp)) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "can_reload_in_place: ArcjetModelConfig geometry differs");
  }

  auto plan_res = build_weight_load_plan(reader, load_mtp);
  if (!plan_res.ok()) {
    return Result<void>::Err(plan_res.error(), plan_res.message());
  }
  return validate_reload_plan(reader, plan_res.value(), load_mtp);
}

Result<WeightReloadReport> Qwen4Weights::reload_in_place(const std::string& arcjet_path,
                                                         bool load_mtp) {
  const auto t_start = std::chrono::steady_clock::now();
  if (!is_loaded()) {
    return Result<WeightReloadReport>::Err(
        ErrorCode::UNSUPPORTED, "reload_in_place requires currently loaded Qwen4Weights");
  }
  if (load_mtp != loaded_mtp_) {
    return Result<WeightReloadReport>::Err(
        ErrorCode::UNSUPPORTED, "reload_in_place: load_mtp mode differs from active model");
  }

  // Single directory open + single plan construction + single validation (no TOCTOU double-open).
  pack::ArcjetReader reader;
  auto r = reader.open(arcjet_path);
  if (!r.ok()) {
    return Result<WeightReloadReport>::Err(r.error(), r.message());
  }
  if (!configs_compatible_for_reload(config_, reader.config(), load_mtp)) {
    return Result<WeightReloadReport>::Err(ErrorCode::UNSUPPORTED,
                                           "reload_in_place: ArcjetModelConfig geometry differs");
  }

  auto plan_res = build_weight_load_plan(reader, load_mtp);
  if (!plan_res.ok()) {
    return Result<WeightReloadReport>::Err(plan_res.error(), plan_res.message());
  }
  const auto& plan = plan_res.value();

  auto vr = validate_reload_plan(reader, plan, load_mtp);
  if (!vr.ok()) {
    return Result<WeightReloadReport>::Err(vr.error(), vr.message());
  }

  // Overwrite resident USM_Device arenas in-place (0 free, 0 alloc, 0 check_host_headroom).
  // If any I/O or DMA failure occurs mid-stream, call unload() so partial weights are never live.
  const bool apply_smooth = kv_smooth_fold_enabled();
  std::vector<ArenaFingerprint> fps(loaded_arena_records_.size());
  for (size_t i = 0; i < loaded_arena_records_.size(); ++i) {
    fps[i] = {loaded_arena_records_[i].crc32c,        loaded_arena_records_[i].byte_size,
              loaded_arena_records_[i].content_offset, loaded_arena_records_[i].layout_hash,
              loaded_arena_records_[i].has_qsa_norms, loaded_arena_records_[i].qk_smooth_folded,
              loaded_arena_records_[i].valid};
  }
  StreamArenaSummary stream_sum{};
  r = stream_plan_into_arenas(arcjet_path, reader, plan, backend_, /*allocate_fresh=*/false,
                              apply_smooth, load_mtp, device_arenas_, loaded_arena_capacities_, fps,
                              stream_sum);
  if (!r.ok()) {
    unload();
    return Result<WeightReloadReport>::Err(r.error(), r.message());
  }

  auto views_res =
      resolve_views_from_plan(reader, plan, device_arenas_, load_mtp, /*dry_run=*/false);
  if (!views_res.ok()) {
    unload();
    return Result<WeightReloadReport>::Err(views_res.error(), views_res.message());
  }
  auto& next_views = views_res.value();

  bool views_identical =
      (config_.num_experts == reader.config().num_experts) &&
      (indexer_n_heads_ == next_views.indexer_n_heads) &&
      (indexer_head_dim_ == next_views.indexer_head_dim) &&
      (ple_embed_dim_ == next_views.ple_embed_dim) &&
      mat_view_equal(tok_embd_, next_views.tok_embd) &&
      hc_views_equal(hc_head_, next_views.hc_head) &&
      mat_view_equal(lm_head_, next_views.lm_head) &&
      ple_views_equal(ple_, next_views.ple) &&
      mtp_views_equal(mtp_, next_views.mtp) &&
      (layers_.size() == next_views.layers.size());

  if (views_identical) {
    for (size_t l = 0; l < layers_.size(); ++l) {
      const auto& a = layers_[l];
      const auto& b = next_views.layers[l];
      if (a.is_qsa != b.is_qsa || !hc_views_equal(a.hc_attn, b.hc_attn) ||
          !dn_views_equal(a.deltanet, b.deltanet) || !qsa_views_equal(a.qsa, b.qsa) ||
          !hc_views_equal(a.hc_ffn, b.hc_ffn) || !moe_views_equal(a.moe, b.moe)) {
        views_identical = false;
        break;
      }
    }
  }

  const bool lm_changed =
      lm_head_desc_changed(loaded_lm_head_desc_, has_loaded_lm_head_desc_, next_views.lm_head_desc,
                           lm_head_, next_views.lm_head);

  loaded_arena_records_.resize(fps.size());
  for (size_t i = 0; i < fps.size(); ++i) {
    loaded_arena_records_[i] = {fps[i].crc32c,        fps[i].byte_size,       fps[i].content_offset,
                                fps[i].layout_hash,  fps[i].has_qsa_norms,   fps[i].qk_smooth_folded,
                                fps[i].valid};
  }
  config_ = reader.config();
  has_hadamard_w4_ = (reader.header().flags & header_flags::kHadamardW4) != 0;
  qk_smooth_folded_ = apply_smooth;
  total_weight_bytes_ = stream_sum.bytes_streamed + stream_sum.bytes_skipped;
  indexer_n_heads_ = next_views.indexer_n_heads;
  indexer_head_dim_ = next_views.indexer_head_dim;
  ple_embed_dim_ = next_views.ple_embed_dim;
  tok_embd_ = next_views.tok_embd;
  hc_head_ = next_views.hc_head;
  lm_head_ = next_views.lm_head;
  ple_ = next_views.ple;
  layers_ = std::move(next_views.layers);
  mtp_ = next_views.mtp;
  loaded_lm_head_desc_ = next_views.lm_head_desc;
  has_loaded_lm_head_desc_ = true;
  {
    std::lock_guard<std::mutex> lk(tok_embd_cache_mu_);
    if (tok_embd_fd_ >= 0) {
      ::close(tok_embd_fd_);
      tok_embd_fd_ = -1;
    }
    std::fill(tok_embd_cache_tags_.begin(), tok_embd_cache_tags_.end(), 0xFFFFFFFFu);
  }
  loaded_arcjet_path_ = arcjet_path;
  if (const auto* te = reader.find_tensor("token_embd.weight");
      te != nullptr && te->arena_id < reader.arenas().size()) {
    tok_embd_file_offset_ = reader.arenas()[te->arena_id].file_offset + te->arena_offset;
    tok_embd_byte_size_ = te->byte_size;
  }

  if (lm_changed || (xe::gemv::lm_head_hi4_enabled() != has_hi4_lo4_lm_head_)) {
    r = rebuild_hi4_lo4_lm_head(reader);
    if (!r.ok()) {
      unload();
      return Result<WeightReloadReport>::Err(r.error(), r.message());
    }
  }
  if (lm_changed || (xe::gemv::lm_head_hi6_enabled() != has_hi6_lm_head_) ||
      (xe::gemv::lm_head_proxy3_enabled() != has_proxy3_lm_head_)) {
    r = rebuild_screened_lm_head(reader);
    if (!r.ok()) {
      unload();
      return Result<WeightReloadReport>::Err(r.error(), r.message());
    }
  }
  if (lm_changed ||
      (xe::gemv::lm_head_two_level_backend(xe::gemv::TwoLevelHeadBackend::Auto) !=
       two_level_lm_head_backend_)) {
    r = rebuild_two_level_lm_head(reader);
    if (!r.ok()) {
      unload();
      return Result<WeightReloadReport>::Err(r.error(), r.message());
    }
  }

  if (!layers_.empty()) {
    dtype_summary_ = std::string(dtype_name(layers_[0].moe.w_exp_gate.dtype)) + "/" +
                     std::string(dtype_name(layers_[0].moe.w_exp_down.dtype));
  } else {
    dtype_summary_.clear();
  }

  const double wall_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
  const double effective_gbps =
      (wall_ms > 0.0) ? (static_cast<double>(stream_sum.bytes_streamed) / (wall_ms * 1.0e6)) : 0.0;

  const uint64_t prev_shmem_delta = arena_telemetry_.total_shmem_huge_delta_bytes;
  arena_telemetry_ =
      build_arena_telemetry(reader, plan, device_arenas_, layers_, backend_, /*shmem_before=*/0,
                            /*shmem_after=*/prev_shmem_delta, stream_sum.used_direct_io,
                            /*loaded_in_place=*/true, stream_sum.io_threads, wall_ms, effective_gbps);
  publish_last_telemetry(arena_telemetry_);

  WeightReloadReport rep{};
  rep.tensor_views_identical = views_identical;
  rep.lm_head_changed = lm_changed;
  rep.used_direct_io = stream_sum.used_direct_io;
  rep.arenas_skipped = stream_sum.arenas_skipped;
  rep.bytes_skipped = stream_sum.bytes_skipped;
  rep.bytes_streamed = stream_sum.bytes_streamed;
  rep.wall_ms = wall_ms;
  rep.effective_gbps = effective_gbps;
  return Result<WeightReloadReport>::Ok(rep);
}

}  // namespace arcjet::models::qwen4
