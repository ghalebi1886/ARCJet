#include <fcntl.h>
#include <poll.h>
#include <sys/file.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "arcjet/format.h"
#include "arena_keeper_client.h"
#include "ze_arena.h"
#include "ze_context.h"

#ifdef ARCJET_ENABLE_GPU
#include <level_zero/ze_api.h>
#endif

namespace {

using namespace arcjet;
using namespace arcjet::runtime;

#ifdef ARCJET_ENABLE_GPU

volatile std::sig_atomic_t g_stop_signal = 0;

void handle_stop_signal(int) noexcept {
  g_stop_signal = 1;
}

void copy_msg_bounded(char* dst, size_t cap, std::string_view src) noexcept {
  if (!dst || cap == 0u) return;
  const size_t n = std::min(src.size(), cap - 1u);
  if (n > 0u) std::memcpy(dst, src.data(), n);
  dst[n] = '\0';
}

bool is_valid_slab_name(std::string_view name) noexcept {
  if (name.empty() || name.size() >= kArenaKeeperMaxNameLen) return false;
  for (char ch : name) {
    const unsigned char c = static_cast<unsigned char>(ch);
    if (c <= 0x20u || c >= 0x7Fu) return false;
  }
  return true;
}

void apply_keeper_default_neo_env() noexcept {
  // Safe NEO defaults for persistent 2 MiB DMA_BUF slab exporter:
  // disable CCS compression metadata and USM sub-pooling; NEVER set EnableDirectSubmission=1.
  (void)::setenv("NEOReadDebugKeys", "1", 0);
  (void)::setenv("RenderCompressedBuffersEnabled", "0", 0);
  (void)::setenv("EnableDeviceUsmAllocationPool", "0", 0);
  ZeContext::apply_neo_env_toggles();
}

#if defined(__linux__)
std::string read_first_line_trimmed(const std::string& path) {
  std::ifstream ifs(path);
  if (!ifs.is_open()) return {};
  std::string line;
  if (!std::getline(ifs, line)) return {};
  while (!line.empty() &&
         (line.back() == '\r' || line.back() == '\n' || line.back() == ' ' || line.back() == '\t')) {
    line.pop_back();
  }
  return line;
}
#endif

std::string sample_xe_gt_sysfs_summary() {
#if defined(__linux__)
  for (int card = 0; card < 8; ++card) {
    const std::string base =
        "/sys/class/drm/card" + std::to_string(card) + "/device/tile0/gt0/freq0";
    const std::string act = read_first_line_trimmed(base + "/act_freq");
    if (!act.empty()) {
      const std::string pl1 = read_first_line_trimmed(base + "/throttle/reason_pl1");
      const std::string pl2 = read_first_line_trimmed(base + "/throttle/reason_pl2");
      const std::string pl4 = read_first_line_trimmed(base + "/throttle/reason_pl4");
      const std::string therm = read_first_line_trimmed(base + "/throttle/reason_thermal");
      std::ostringstream oss;
      oss << "act_freq_mhz=" << act
          << " pl1=" << (pl1.empty() ? "?" : pl1)
          << " pl2=" << (pl2.empty() ? "?" : pl2)
          << " pl4=" << (pl4.empty() ? "?" : pl4)
          << " thermal=" << (therm.empty() ? "?" : therm);
      return oss.str();
    }
  }
#endif
  return "n/a";
}

struct PinnedSlab {
  std::string name;
  void* ptr = nullptr;
  uint64_t size_bytes = 0u;
  uint64_t page_size_bytes = 0u;
  uint64_t shmem_huge_bytes = 0u;
  int dmabuf_fd = -1;  // Owned by Level Zero allocation; released by driver inside zeMemFree!
  bool resident = false;
};

class KeeperGpuState {
 public:
  explicit KeeperGpuState(uint64_t min_headroom_bytes)
      : min_headroom_bytes_(min_headroom_bytes) {}

  ~KeeperGpuState() { shutdown(); }

  Result<void> init() {
    apply_keeper_default_neo_env();
    auto r = ctx_.init();
    if (!r.ok()) return r;
    drm_driver_ = detect_drm_driver();

    ze_command_list_desc_t cl_desc{};
    cl_desc.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
    cl_desc.commandQueueGroupOrdinal = ctx_.device_info().compute_queue_ordinal;
    ze_result_t zrc = zeCommandListCreate(ctx_.context(), ctx_.device(), &cl_desc, &fill_cl_);
    if (zrc != ZE_RESULT_SUCCESS) {
      shutdown();
      return Result<void>::Err(ErrorCode::GPU_ERROR, "zeCommandListCreate(keeper) failed");
    }

    ze_fence_desc_t fdesc{};
    fdesc.stype = ZE_STRUCTURE_TYPE_FENCE_DESC;
    zrc = zeFenceCreate(ctx_.compute_queue(), &fdesc, &fill_fence_);
    if (zrc != ZE_RESULT_SUCCESS) {
      shutdown();
      return Result<void>::Err(ErrorCode::GPU_ERROR, "zeFenceCreate(keeper) failed");
    }
    return Result<void>::Ok();
  }

  void shutdown() noexcept {
    (void)release_all();
    if (fill_fence_) {
      zeFenceDestroy(fill_fence_);
      fill_fence_ = nullptr;
    }
    if (fill_cl_) {
      zeCommandListDestroy(fill_cl_);
      fill_cl_ = nullptr;
    }
    ctx_.shutdown();
  }

  uint64_t release_all() noexcept {
    uint64_t freed = 0u;
    if (ctx_.is_initialized() && ctx_.context()) {
      for (auto& kv : slabs_) {
        PinnedSlab& s = kv.second;
        if (s.ptr != nullptr) {
          if (s.resident && ctx_.device()) {
            (void)zeContextEvictMemory(ctx_.context(), ctx_.device(), s.ptr,
                                       static_cast<size_t>(s.size_bytes));
          }
          // Per Level Zero spec, export_fd.fd is owned by the driver allocation and closed by
          // zeMemFree — never call ::close(s.dmabuf_fd) manually here.
          (void)zeMemFree(ctx_.context(), s.ptr);
          freed += s.size_bytes;
        }
      }
    }
    slabs_.clear();
    total_pinned_bytes_ = 0u;
    total_shmem_huge_bytes_ = 0u;
    return freed;
  }

  Result<void> gpu_zero_fill(void* dst_dev, uint64_t bytes) {
    if (bytes == 0u) return Result<void>::Ok();
    ze_result_t rc = zeCommandListReset(fill_cl_);
    if (rc != ZE_RESULT_SUCCESS) {
      return Result<void>::Err(ErrorCode::GPU_ERROR, "zeCommandListReset(keeper_fill) failed");
    }
    const uint8_t zero = 0u;
    rc = zeCommandListAppendMemoryFill(fill_cl_, dst_dev, &zero, sizeof(zero),
                                       static_cast<size_t>(bytes), nullptr, 0u, nullptr);
    if (rc == ZE_RESULT_ERROR_UNSUPPORTED_FEATURE || rc == ZE_RESULT_ERROR_UNSUPPORTED_SIZE) {
      constexpr size_t kChunk = 4ULL * 1024 * 1024;
      std::vector<uint8_t> zeros(std::min<size_t>(static_cast<size_t>(bytes), kChunk), 0u);
      auto* dst = static_cast<uint8_t*>(dst_dev);
      size_t off = 0u;
      while (off < static_cast<size_t>(bytes)) {
        const size_t n = std::min(static_cast<size_t>(bytes) - off, zeros.size());
        auto cr = ctx_.copy_sync(dst + off, zeros.data(), n);
        if (!cr.ok()) return cr;
        off += n;
      }
      return Result<void>::Ok();
    }
    if (rc != ZE_RESULT_SUCCESS) {
      return Result<void>::Err(ErrorCode::GPU_ERROR,
                               "zeCommandListAppendMemoryFill(keeper_fill) failed");
    }
    rc = zeCommandListClose(fill_cl_);
    if (rc != ZE_RESULT_SUCCESS) {
      return Result<void>::Err(ErrorCode::GPU_ERROR, "zeCommandListClose(keeper_fill) failed");
    }
    rc = zeFenceReset(fill_fence_);
    if (rc != ZE_RESULT_SUCCESS) {
      return Result<void>::Err(ErrorCode::GPU_ERROR, "zeFenceReset(keeper_fill) failed");
    }
    rc = zeCommandQueueExecuteCommandLists(ctx_.compute_queue(), 1u, &fill_cl_, fill_fence_);
    if (rc != ZE_RESULT_SUCCESS) {
      return Result<void>::Err(ErrorCode::GPU_ERROR,
                               "zeCommandQueueExecuteCommandLists(keeper_fill) failed");
    }
    rc = zeFenceHostSynchronize(fill_fence_, UINT64_MAX);
    if (rc != ZE_RESULT_SUCCESS) {
      return Result<void>::Err(ErrorCode::GPU_ERROR,
                               "zeFenceHostSynchronize(keeper_fill) failed");
    }
    return Result<void>::Ok();
  }

  void handle_lease(const ArenaKeeperRequest& req, ArenaKeeperResponse* resp, int* out_fd) {
    *out_fd = -1;
    const std::string name(req.name, ::strnlen(req.name, sizeof(req.name)));
    if (!is_valid_slab_name(name)) {
      resp->status = static_cast<uint32_t>(ArenaKeeperStatus::BadRequest);
      copy_msg_bounded(resp->message, sizeof(resp->message), "Invalid slab name");
      return;
    }
    if (req.size_bytes == 0u || req.size_bytes > kArcjetMaxArenaBytes ||
        (req.size_bytes % kGpuPageSize2M) != 0u) {
      resp->status = static_cast<uint32_t>(ArenaKeeperStatus::BadRequest);
      copy_msg_bounded(resp->message, sizeof(resp->message),
                       "Slab size must be 2 MiB-aligned and <= 2 GiB (ADR-0002)");
      return;
    }

    auto it = slabs_.find(name);
    if (it != slabs_.end()) {
      const PinnedSlab& s = it->second;
      if (s.size_bytes != req.size_bytes) {
        resp->status = static_cast<uint32_t>(ArenaKeeperStatus::SizeMismatch);
        std::ostringstream oss;
        oss << "Existing slab '" << name << "' has size " << s.size_bytes << " != requested "
            << req.size_bytes;
        copy_msg_bounded(resp->message, sizeof(resp->message), oss.str());
        return;
      }
      ++lease_hits_;
      resp->status = static_cast<uint32_t>(ArenaKeeperStatus::Ok);
      resp->keeper_hit = 1u;
      resp->size_bytes = s.size_bytes;
      resp->page_size_bytes = s.page_size_bytes;
      resp->shmem_huge_bytes = s.shmem_huge_bytes;
      resp->lease_hits = lease_hits_;
      resp->lease_misses = lease_misses_;
      copy_msg_bounded(resp->message, sizeof(resp->message), "hit");
      *out_fd = s.dmabuf_fd;
      return;
    }

    const uint64_t avail = query_host_mem_available_bytes();
    if (avail > 0u) {
      auto hr = validate_mem_headroom(avail, req.size_bytes, min_headroom_bytes_);
      if (!hr.ok()) {
        resp->status = static_cast<uint32_t>(ArenaKeeperStatus::HeadroomGuard);
        copy_msg_bounded(resp->message, sizeof(resp->message), hr.message());
        std::fprintf(stderr, "[arena-keeper] REJECTED '%s' (%.1f MiB): %s\n", name.c_str(),
                     static_cast<double>(req.size_bytes) / (1024.0 * 1024.0),
                     hr.message().c_str());
        return;
      }
    }

    const uint64_t shmem_before = query_host_shmem_huge_bytes();

    ze_external_memory_export_desc_t export_desc{};
    export_desc.stype = ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_DESC;
    export_desc.pNext = nullptr;
    export_desc.flags = ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF;

    ze_device_mem_alloc_desc_t alloc_desc{};
    alloc_desc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
    alloc_desc.pNext = &export_desc;
    alloc_desc.flags = static_cast<ze_device_mem_alloc_flags_t>(ZE_DEVICE_MEM_ALLOC_FLAG_BIAS_CACHED);
    alloc_desc.ordinal = 0u;

    void* ptr = nullptr;
    ze_result_t rc = zeMemAllocDevice(ctx_.context(), &alloc_desc,
                                      static_cast<size_t>(req.size_bytes),
                                      static_cast<size_t>(kGpuPageSize2M), ctx_.device(), &ptr);
    if (rc != ZE_RESULT_SUCCESS || ptr == nullptr) {
      resp->status = static_cast<uint32_t>(ArenaKeeperStatus::OutOfMemory);
      std::ostringstream oss;
      oss << "zeMemAllocDevice(DMA_BUF export) failed rc=0x" << std::hex
          << static_cast<uint32_t>(rc);
      copy_msg_bounded(resp->message, sizeof(resp->message), oss.str());
      return;
    }

    bool resident = false;
    if (zeContextMakeMemoryResident(ctx_.context(), ctx_.device(), ptr,
                                    static_cast<size_t>(req.size_bytes)) == ZE_RESULT_SUCCESS) {
      resident = true;
    }

    auto zf = gpu_zero_fill(ptr, req.size_bytes);
    if (!zf.ok()) {
      if (resident) {
        (void)zeContextEvictMemory(ctx_.context(), ctx_.device(), ptr,
                                   static_cast<size_t>(req.size_bytes));
      }
      (void)zeMemFree(ctx_.context(), ptr);
      resp->status = static_cast<uint32_t>(ArenaKeeperStatus::InternalError);
      copy_msg_bounded(resp->message, sizeof(resp->message), zf.message());
      return;
    }

    ze_external_memory_export_fd_t export_fd{};
    export_fd.stype = ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_FD;
    export_fd.pNext = nullptr;
    export_fd.flags = ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF;
    export_fd.fd = -1;

    ze_memory_allocation_properties_t props{};
    props.stype = ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES;
    props.pNext = &export_fd;

    rc = zeMemGetAllocProperties(ctx_.context(), ptr, &props, nullptr);
    if (rc != ZE_RESULT_SUCCESS || export_fd.fd < 0) {
      if (resident) {
        (void)zeContextEvictMemory(ctx_.context(), ctx_.device(), ptr,
                                   static_cast<size_t>(req.size_bytes));
      }
      (void)zeMemFree(ctx_.context(), ptr);
      resp->status = static_cast<uint32_t>(ArenaKeeperStatus::InternalError);
      std::ostringstream oss;
      oss << "zeMemGetAllocProperties(EXPORT_FD) failed rc=0x" << std::hex
          << static_cast<uint32_t>(rc) << " fd=" << export_fd.fd;
      copy_msg_bounded(resp->message, sizeof(resp->message), oss.str());
      return;
    }

    const uint64_t shmem_after = query_host_shmem_huge_bytes();
    const uint64_t shmem_delta =
        (shmem_after > shmem_before) ? (shmem_after - shmem_before) : 0ULL;
    uint64_t page_sz = (props.pageSize > 0u) ? static_cast<uint64_t>(props.pageSize) : kGpuPageSize2M;
    if (shmem_delta >= kGpuPageSize2M && page_sz < kGpuPageSize2M) {
      page_sz = kGpuPageSize2M;
    }

    PinnedSlab slab{};
    slab.name = name;
    slab.ptr = ptr;
    slab.size_bytes = req.size_bytes;
    slab.page_size_bytes = page_sz;
    slab.shmem_huge_bytes = shmem_delta;
    slab.dmabuf_fd = export_fd.fd;
    slab.resident = resident;

    slabs_.emplace(name, slab);
    total_pinned_bytes_ += req.size_bytes;
    total_shmem_huge_bytes_ += shmem_delta;
    ++lease_misses_;

    std::fprintf(stderr,
                 "[arena-keeper] Pinned new DMA_BUF slab '%s': %.2f MiB (page=%llu KiB, "
                 "shmem_2M=+%.1f MiB, fd=%d, total_pinned=%.2f GiB, drm=%s)\n",
                 name.c_str(), static_cast<double>(req.size_bytes) / (1024.0 * 1024.0),
                 static_cast<unsigned long long>(page_sz / 1024ULL),
                 static_cast<double>(shmem_delta) / (1024.0 * 1024.0), export_fd.fd,
                 static_cast<double>(total_pinned_bytes_) / (1024.0 * 1024.0 * 1024.0),
                 drm_driver_.c_str());

    resp->status = static_cast<uint32_t>(ArenaKeeperStatus::Ok);
    resp->keeper_hit = 0u;
    resp->size_bytes = slab.size_bytes;
    resp->page_size_bytes = slab.page_size_bytes;
    resp->shmem_huge_bytes = slab.shmem_huge_bytes;
    resp->lease_hits = lease_hits_;
    resp->lease_misses = lease_misses_;
    copy_msg_bounded(resp->message, sizeof(resp->message), "allocated");
    *out_fd = slab.dmabuf_fd;
  }

  void handle_status(ArenaKeeperResponse* resp) const {
    resp->status = static_cast<uint32_t>(ArenaKeeperStatus::Ok);
    resp->size_bytes = total_pinned_bytes_;
    resp->page_size_bytes = static_cast<uint64_t>(slabs_.size());
    resp->shmem_huge_bytes = total_shmem_huge_bytes_;
    resp->lease_hits = lease_hits_;
    resp->lease_misses = lease_misses_;
    std::ostringstream oss;
    oss << "drm=" << drm_driver_ << " device=" << ctx_.device_info().name
        << " buddy_2m_gib="
        << (static_cast<double>(query_host_buddy_order9_equiv_bytes()) /
            (1024.0 * 1024.0 * 1024.0));
    copy_msg_bounded(resp->message, sizeof(resp->message), oss.str());
  }

  void handle_release(ArenaKeeperResponse* resp) {
    const uint64_t freed = release_all();
    std::fprintf(stderr, "[arena-keeper] Released all slabs (freed %.2f MiB)\n",
                 static_cast<double>(freed) / (1024.0 * 1024.0));
    resp->status = static_cast<uint32_t>(ArenaKeeperStatus::Ok);
    resp->size_bytes = freed;
    resp->lease_hits = lease_hits_;
    resp->lease_misses = lease_misses_;
    copy_msg_bounded(resp->message, sizeof(resp->message), "released");
  }

  const DeviceInfo& device_info() const noexcept { return ctx_.device_info(); }
  const std::string& drm_driver() const noexcept { return drm_driver_; }

 private:
  uint64_t min_headroom_bytes_ = kDefaultMinHostHeadroomBytes;
  ZeContext ctx_;
  std::string drm_driver_ = "unknown";
  ze_command_list_handle_t fill_cl_ = nullptr;
  ze_fence_handle_t fill_fence_ = nullptr;
  std::unordered_map<std::string, PinnedSlab> slabs_;
  uint64_t total_pinned_bytes_ = 0u;
  uint64_t total_shmem_huge_bytes_ = 0u;
  uint64_t lease_hits_ = 0u;
  uint64_t lease_misses_ = 0u;
};

double measure_d2d_64m_gbps(ze_context_handle_t ctx,
                            ze_device_handle_t dev,
                            uint32_t compute_ordinal,
                            void* dst_dev,
                            const void* src_dev,
                            size_t bytes) {
  ze_command_queue_desc_t qdesc{};
  qdesc.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
  qdesc.ordinal = compute_ordinal;
  qdesc.index = 0u;
  qdesc.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
  qdesc.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
  ze_command_queue_handle_t q = nullptr;
  if (zeCommandQueueCreate(ctx, dev, &qdesc, &q) != ZE_RESULT_SUCCESS || !q) return 0.0;

  ze_command_list_desc_t cl_desc{};
  cl_desc.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
  cl_desc.commandQueueGroupOrdinal = compute_ordinal;
  ze_command_list_handle_t cl = nullptr;
  if (zeCommandListCreate(ctx, dev, &cl_desc, &cl) != ZE_RESULT_SUCCESS || !cl) {
    zeCommandQueueDestroy(q);
    return 0.0;
  }

  ze_fence_desc_t fdesc{};
  fdesc.stype = ZE_STRUCTURE_TYPE_FENCE_DESC;
  ze_fence_handle_t fence = nullptr;
  if (zeFenceCreate(q, &fdesc, &fence) != ZE_RESULT_SUCCESS || !fence) {
    zeCommandListDestroy(cl);
    zeCommandQueueDestroy(q);
    return 0.0;
  }

  double gbps = 0.0;
  if (zeCommandListAppendMemoryCopy(cl, dst_dev, src_dev, bytes, nullptr, 0u, nullptr) ==
          ZE_RESULT_SUCCESS &&
      zeCommandListClose(cl) == ZE_RESULT_SUCCESS) {
    // 2 untimed warmup passes
    bool ok = true;
    for (int w = 0; w < 2; ++w) {
      if (zeFenceReset(fence) != ZE_RESULT_SUCCESS ||
          zeCommandQueueExecuteCommandLists(q, 1u, &cl, fence) != ZE_RESULT_SUCCESS ||
          zeFenceHostSynchronize(fence, UINT64_MAX) != ZE_RESULT_SUCCESS) {
        ok = false;
        break;
      }
    }
    if (ok) {
      std::vector<double> samples;
      samples.reserve(7u);
      for (int it = 0; it < 7; ++it) {
        const auto t0 = std::chrono::steady_clock::now();
        if (zeFenceReset(fence) != ZE_RESULT_SUCCESS ||
            zeCommandQueueExecuteCommandLists(q, 1u, &cl, fence) != ZE_RESULT_SUCCESS ||
            zeFenceHostSynchronize(fence, UINT64_MAX) != ZE_RESULT_SUCCESS) {
          ok = false;
          break;
        }
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (sec > 0.0) {
          samples.push_back((2.0 * static_cast<double>(bytes)) / (sec * 1.0e9));
        }
      }
      if (ok && !samples.empty()) {
        std::sort(samples.begin(), samples.end());
        gbps = samples[samples.size() / 2u];
      }
    }
  }

  zeFenceDestroy(fence);
  zeCommandListDestroy(cl);
  zeCommandQueueDestroy(q);
  return gbps;
}

#endif  // ARCJET_ENABLE_GPU

int run_self_test_dmabuf() {
#ifndef ARCJET_ENABLE_GPU
  std::fprintf(stderr, "[arena-keeper] --self-test-dmabuf skipped: ARCJET_ENABLE_GPU=0 build\n");
  return 77;
#else
  constexpr size_t kProbeBytes = 64ULL * 1024 * 1024;  // 64 MiB
  apply_keeper_default_neo_env();

  const std::string drm = detect_drm_driver();
  const uint64_t avail_before = query_host_mem_available_bytes();
  const uint64_t shmem_before = query_host_shmem_huge_bytes();
  const uint64_t buddy_before = query_host_buddy_order9_equiv_bytes();

  if (avail_before > 0u) {
    auto hr = validate_mem_headroom(avail_before, 3ULL * kProbeBytes, kDefaultMinHostHeadroomBytes);
    if (!hr.ok()) {
      std::fprintf(stderr, "[arena-keeper] SELF_TEST_DMABUF FAIL headroom: %s\n",
                   hr.message().c_str());
      return 1;
    }
  }

  ZeContext exp_ctx;
  auto ir = exp_ctx.init();
  if (!ir.ok()) {
    std::fprintf(stderr, "[arena-keeper] SELF_TEST_DMABUF FAIL ZeContext::init: %s\n",
                 ir.message().c_str());
    return 1;
  }

  std::printf(
      "[arena-keeper] self-test-dmabuf device='%s' (0x%04x:0x%04x) drm_driver=%s "
      "mem_avail_mib=%.1f shmem_huge_mib=%.1f buddy_order9_gib=%.2f xe_gt=[%s]\n",
      exp_ctx.device_info().name.c_str(), exp_ctx.device_info().vendor_id,
      exp_ctx.device_info().device_id, drm.c_str(),
      static_cast<double>(avail_before) / (1024.0 * 1024.0),
      static_cast<double>(shmem_before) / (1024.0 * 1024.0),
      static_cast<double>(buddy_before) / (1024.0 * 1024.0 * 1024.0),
      sample_xe_gt_sysfs_summary().c_str());

  // 1. Exportable 64 MiB USM_Device(BIAS_CACHED) slab in exporter context.
  ze_external_memory_export_desc_t export_desc{};
  export_desc.stype = ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_DESC;
  export_desc.pNext = nullptr;
  export_desc.flags = ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF;

  ze_device_mem_alloc_desc_t exp_alloc_desc{};
  exp_alloc_desc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
  exp_alloc_desc.pNext = &export_desc;
  exp_alloc_desc.flags =
      static_cast<ze_device_mem_alloc_flags_t>(ZE_DEVICE_MEM_ALLOC_FLAG_BIAS_CACHED);
  exp_alloc_desc.ordinal = 0u;

  void* exp_ptr = nullptr;
  ze_result_t rc = zeMemAllocDevice(exp_ctx.context(), &exp_alloc_desc, kProbeBytes,
                                    static_cast<size_t>(kGpuPageSize2M), exp_ctx.device(), &exp_ptr);
  if (rc != ZE_RESULT_SUCCESS || !exp_ptr) {
    std::fprintf(stderr, "[arena-keeper] SELF_TEST_DMABUF FAIL export zeMemAllocDevice rc=0x%x\n",
                 static_cast<unsigned>(rc));
    return 1;
  }
  (void)zeContextMakeMemoryResident(exp_ctx.context(), exp_ctx.device(), exp_ptr, kProbeBytes);

  // Fault & populate exporter slab with a deterministic pattern on first/last 4 KiB + zero body.
  std::vector<uint8_t> pattern_4k(4096u, 0u);
  for (size_t i = 0u; i < pattern_4k.size(); ++i) {
    pattern_4k[i] = static_cast<uint8_t>((i * 131u + 0x5Au) & 0xFFu);
  }
  {
    ze_command_list_handle_t cl = exp_ctx.ze_primary_cmd_list();
    (void)exp_ctx.reset_cmd_list();
    const uint8_t fill_val = 0x3Cu;
    if (zeCommandListAppendMemoryFill(cl, exp_ptr, &fill_val, sizeof(fill_val), kProbeBytes,
                                      nullptr, 0u, nullptr) != ZE_RESULT_SUCCESS ||
        !exp_ctx.submit_and_sync().ok() ||
        !exp_ctx.copy_sync(exp_ptr, pattern_4k.data(), pattern_4k.size()).ok() ||
        !exp_ctx
             .copy_sync(static_cast<uint8_t*>(exp_ptr) + kProbeBytes - pattern_4k.size(),
                        pattern_4k.data(), pattern_4k.size())
             .ok()) {
      std::fprintf(stderr, "[arena-keeper] SELF_TEST_DMABUF FAIL exporter pattern init\n");
      (void)zeMemFree(exp_ctx.context(), exp_ptr);
      return 1;
    }
  }

  ze_external_memory_export_fd_t export_fd{};
  export_fd.stype = ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_FD;
  export_fd.pNext = nullptr;
  export_fd.flags = ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF;
  export_fd.fd = -1;

  ze_memory_allocation_properties_t exp_props{};
  exp_props.stype = ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES;
  exp_props.pNext = &export_fd;
  rc = zeMemGetAllocProperties(exp_ctx.context(), exp_ptr, &exp_props, nullptr);
  if (rc != ZE_RESULT_SUCCESS || export_fd.fd < 0) {
    std::fprintf(stderr,
                 "[arena-keeper] SELF_TEST_DMABUF FAIL zeMemGetAllocProperties(EXPORT_FD) "
                 "rc=0x%x fd=%d\n",
                 static_cast<unsigned>(rc), export_fd.fd);
    (void)zeMemFree(exp_ctx.context(), exp_ptr);
    return 1;
  }
  const uint64_t shmem_after_exp = query_host_shmem_huge_bytes();
  const uint64_t exp_shmem_delta =
      (shmem_after_exp > shmem_before) ? (shmem_after_exp - shmem_before) : 0ULL;

  // 2. Pass export_fd.fd across a real AF_UNIX SCM_RIGHTS socketpair into an independent
  //    ze_context_handle_t, measure direct vs imported 64 MiB D2D bandwidth, then tear down the
  //    importer context and repeat to prove survival across client restarts!
  double direct_gbps = 0.0;
  double dmabuf_gbps = 0.0;
  double reimport_gbps = 0.0;

  for (int pass = 0; pass < 2; ++pass) {
    int sv[2] = {-1, -1};
    if (::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) {
      std::fprintf(stderr, "[arena-keeper] SELF_TEST_DMABUF FAIL socketpair\n");
      (void)zeMemFree(exp_ctx.context(), exp_ptr);
      return 1;
    }
    ArenaKeeperResponse wire_resp{};
    wire_resp.status = static_cast<uint32_t>(ArenaKeeperStatus::Ok);
    wire_resp.keeper_hit = (pass > 0) ? 1u : 0u;
    wire_resp.size_bytes = kProbeBytes;
    wire_resp.page_size_bytes = exp_props.pageSize;
    wire_resp.shmem_huge_bytes = exp_shmem_delta;
    const bool sent_ok = send_keeper_response_packet(sv[0], wire_resp, export_fd.fd, 5000u);
    ::close(sv[0]);

    ArenaKeeperResponse got_resp{};
    int passed_fd = -1;
    const bool recv_ok = recv_keeper_response_packet(sv[1], &got_resp, &passed_fd, 5000u);
    ::close(sv[1]);
    if (!sent_ok || !recv_ok || passed_fd < 0) {
      if (passed_fd >= 0) ::close(passed_fd);
      std::fprintf(stderr, "[arena-keeper] SELF_TEST_DMABUF FAIL SCM_RIGHTS FD pass\n");
      (void)zeMemFree(exp_ctx.context(), exp_ptr);
      return 1;
    }

    ze_context_desc_t cdesc{};
    cdesc.stype = ZE_STRUCTURE_TYPE_CONTEXT_DESC;
    ze_context_handle_t imp_ctx = nullptr;
    if (zeContextCreate(exp_ctx.driver(), &cdesc, &imp_ctx) != ZE_RESULT_SUCCESS || !imp_ctx) {
      ::close(passed_fd);
      std::fprintf(stderr, "[arena-keeper] SELF_TEST_DMABUF FAIL zeContextCreate(importer)\n");
      (void)zeMemFree(exp_ctx.context(), exp_ptr);
      return 1;
    }

    ze_external_memory_import_fd_t import_fd{};
    import_fd.stype = ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMPORT_FD;
    import_fd.pNext = nullptr;
    import_fd.flags = ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF;
    import_fd.fd = passed_fd;

    ze_device_mem_alloc_desc_t imp_desc{};
    imp_desc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
    imp_desc.pNext = &import_fd;
    imp_desc.flags =
        static_cast<ze_device_mem_alloc_flags_t>(ZE_DEVICE_MEM_ALLOC_FLAG_BIAS_CACHED);
    imp_desc.ordinal = 0u;

    void* imp_ptr = nullptr;
    rc = zeMemAllocDevice(imp_ctx, &imp_desc, kProbeBytes, static_cast<size_t>(kGpuPageSize2M),
                          exp_ctx.device(), &imp_ptr);
    ::close(passed_fd);
    if (rc != ZE_RESULT_SUCCESS || !imp_ptr) {
      std::fprintf(stderr,
                   "[arena-keeper] SELF_TEST_DMABUF FAIL import zeMemAllocDevice(pass=%d) rc=0x%x\n",
                   pass, static_cast<unsigned>(rc));
      zeContextDestroy(imp_ctx);
      (void)zeMemFree(exp_ctx.context(), exp_ptr);
      return 1;
    }
    (void)zeContextMakeMemoryResident(imp_ctx, exp_ctx.device(), imp_ptr, kProbeBytes);

    // Allocate direct 64 MiB buffers in imp_ctx for baseline D2D + verify canary readback.
    ze_device_mem_alloc_desc_t plain_desc{};
    plain_desc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
    plain_desc.flags =
        static_cast<ze_device_mem_alloc_flags_t>(ZE_DEVICE_MEM_ALLOC_FLAG_BIAS_CACHED);
    plain_desc.ordinal = 0u;
    void* direct_dst = nullptr;
    void* direct_src = nullptr;
    if (zeMemAllocDevice(imp_ctx, &plain_desc, kProbeBytes, static_cast<size_t>(kGpuPageSize2M),
                         exp_ctx.device(), &direct_dst) != ZE_RESULT_SUCCESS ||
        (pass == 0 &&
         zeMemAllocDevice(imp_ctx, &plain_desc, kProbeBytes, static_cast<size_t>(kGpuPageSize2M),
                          exp_ctx.device(), &direct_src) != ZE_RESULT_SUCCESS)) {
      if (direct_src) (void)zeMemFree(imp_ctx, direct_src);
      if (direct_dst) (void)zeMemFree(imp_ctx, direct_dst);
      (void)zeMemFree(imp_ctx, imp_ptr);
      zeContextDestroy(imp_ctx);
      (void)zeMemFree(exp_ctx.context(), exp_ptr);
      std::fprintf(stderr, "[arena-keeper] SELF_TEST_DMABUF FAIL direct scratch alloc\n");
      return 1;
    }
    (void)zeContextMakeMemoryResident(imp_ctx, exp_ctx.device(), direct_dst, kProbeBytes);
    if (direct_src) {
      (void)zeContextMakeMemoryResident(imp_ctx, exp_ctx.device(), direct_src, kProbeBytes);
    }

    // Fault direct buffers & verify imported canary bytes match exporter bit-for-bit!
    {
      ze_command_queue_desc_t qd{};
      qd.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
      qd.ordinal = exp_ctx.device_info().compute_queue_ordinal;
      qd.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
      ze_command_queue_handle_t q = nullptr;
      ze_command_list_desc_t cd{};
      cd.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
      cd.commandQueueGroupOrdinal = qd.ordinal;
      ze_command_list_handle_t cl = nullptr;
      ze_fence_desc_t fd{};
      fd.stype = ZE_STRUCTURE_TYPE_FENCE_DESC;
      ze_fence_handle_t f = nullptr;
      std::vector<uint8_t> head_chk(4096u, 0u);
      std::vector<uint8_t> tail_chk(4096u, 0u);
      const uint8_t z = 0u;
      bool verify_ok =
          (zeCommandQueueCreate(imp_ctx, exp_ctx.device(), &qd, &q) == ZE_RESULT_SUCCESS &&
           zeCommandListCreate(imp_ctx, exp_ctx.device(), &cd, &cl) == ZE_RESULT_SUCCESS &&
           zeFenceCreate(q, &fd, &f) == ZE_RESULT_SUCCESS);
      if (verify_ok) {
        (void)zeCommandListAppendMemoryFill(cl, direct_dst, &z, 1u, kProbeBytes, nullptr, 0u,
                                            nullptr);
        if (direct_src) {
          (void)zeCommandListAppendMemoryFill(cl, direct_src, &z, 1u, kProbeBytes, nullptr, 0u,
                                              nullptr);
        }
        (void)zeCommandListAppendBarrier(cl, nullptr, 0u, nullptr);
        (void)zeCommandListAppendMemoryCopy(cl, head_chk.data(), imp_ptr, head_chk.size(), nullptr,
                                            0u, nullptr);
        (void)zeCommandListAppendMemoryCopy(
            cl, tail_chk.data(), static_cast<const uint8_t*>(imp_ptr) + kProbeBytes - tail_chk.size(),
            tail_chk.size(), nullptr, 0u, nullptr);
        verify_ok = (zeCommandListClose(cl) == ZE_RESULT_SUCCESS &&
                     zeCommandQueueExecuteCommandLists(q, 1u, &cl, f) == ZE_RESULT_SUCCESS &&
                     zeFenceHostSynchronize(f, UINT64_MAX) == ZE_RESULT_SUCCESS &&
                     std::memcmp(head_chk.data(), pattern_4k.data(), pattern_4k.size()) == 0 &&
                     std::memcmp(tail_chk.data(), pattern_4k.data(), pattern_4k.size()) == 0);
      }
      if (f) zeFenceDestroy(f);
      if (cl) zeCommandListDestroy(cl);
      if (q) zeCommandQueueDestroy(q);
      if (!verify_ok) {
        if (direct_src) (void)zeMemFree(imp_ctx, direct_src);
        (void)zeMemFree(imp_ctx, direct_dst);
        (void)zeMemFree(imp_ctx, imp_ptr);
        zeContextDestroy(imp_ctx);
        (void)zeMemFree(exp_ctx.context(), exp_ptr);
        std::fprintf(stderr, "[arena-keeper] SELF_TEST_DMABUF FAIL canary mismatch (pass=%d)\n",
                     pass);
        return 1;
      }
    }

    const uint32_t comp_ord = exp_ctx.device_info().compute_queue_ordinal;
    if (pass == 0) {
      direct_gbps = measure_d2d_64m_gbps(imp_ctx, exp_ctx.device(), comp_ord, direct_dst,
                                         direct_src, kProbeBytes);
      dmabuf_gbps = measure_d2d_64m_gbps(imp_ctx, exp_ctx.device(), comp_ord, direct_dst, imp_ptr,
                                         kProbeBytes);
    } else {
      reimport_gbps = measure_d2d_64m_gbps(imp_ctx, exp_ctx.device(), comp_ord, direct_dst, imp_ptr,
                                           kProbeBytes);
    }

    if (direct_src) (void)zeMemFree(imp_ctx, direct_src);
    (void)zeMemFree(imp_ctx, direct_dst);
    (void)zeMemFree(imp_ctx, imp_ptr);
    zeContextDestroy(imp_ctx);
  }

  (void)zeContextEvictMemory(exp_ctx.context(), exp_ctx.device(), exp_ptr, kProbeBytes);
  (void)zeMemFree(exp_ctx.context(), exp_ptr);

  const double ratio = (direct_gbps > 0.0) ? (dmabuf_gbps / direct_gbps) : 0.0;
  std::printf(
      "SELF_TEST_DMABUF PASS drm_driver=%s page_kib=%llu shmem_2m_delta_mib=%.1f "
      "direct_gbps=%.2f dmabuf_gbps=%.2f reimport_gbps=%.2f ratio=%.3f xe_gt=[%s]\n",
      drm.c_str(), static_cast<unsigned long long>(exp_props.pageSize / 1024ULL),
      static_cast<double>(exp_shmem_delta) / (1024.0 * 1024.0), direct_gbps, dmabuf_gbps,
      reimport_gbps, ratio, sample_xe_gt_sysfs_summary().c_str());

  if (direct_gbps <= 0.0 || dmabuf_gbps <= 0.0 || reimport_gbps <= 0.0 || ratio < 0.85) {
    std::fprintf(stderr,
                 "[arena-keeper] SELF_TEST_DMABUF FAIL bandwidth ratio %.3f (< 0.85 threshold)\n",
                 ratio);
    return 1;
  }
  return 0;
#endif
}

int run_daemon(const std::string& sock_path, uint64_t min_headroom_bytes) {
  if (sock_path.empty()) {
    std::fprintf(stderr, "[arena-keeper] ERROR: --sock <path> is required\n");
    return 2;
  }
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  if (sock_path.size() >= sizeof(addr.sun_path)) {
    std::fprintf(stderr, "[arena-keeper] ERROR: socket path too long: %s\n", sock_path.c_str());
    return 2;
  }

  // Acquire an exclusive non-blocking lockfile (`<sock_path>.lock`) BEFORE probing or unlinking
  // `sock_path` so a second daemon invocation can never unlink a live busy daemon's socket.
  const std::string lock_path = sock_path + ".lock";
  const int lock_fd = ::open(lock_path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0660);
  if (lock_fd < 0) {
    std::fprintf(stderr, "[arena-keeper] ERROR: open(%s) failed: %s\n", lock_path.c_str(),
                 std::strerror(errno));
    return 1;
  }
  if (::flock(lock_fd, LOCK_EX | LOCK_NB) != 0) {
    std::fprintf(stderr,
                 "[arena-keeper] ERROR: another arcjet-arena-keeper holds lock %s (%s)\n",
                 lock_path.c_str(), std::strerror(errno));
    ::close(lock_fd);
    return 1;
  }

  // Also refuse if an external peer is already answering on `sock_path`.
  auto pre_st = ArenaKeeperClient::query_status(sock_path, 500u);
  if (pre_st.ok() || pre_st.error() != ErrorCode::UNAVAILABLE) {
    std::fprintf(stderr,
                 "[arena-keeper] ERROR: another arcjet-arena-keeper is already active on %s\n",
                 sock_path.c_str());
    (void)::flock(lock_fd, LOCK_UN);
    ::close(lock_fd);
    return 1;
  }

#ifndef ARCJET_ENABLE_GPU
  (void)min_headroom_bytes;
  (void)::flock(lock_fd, LOCK_UN);
  ::close(lock_fd);
  std::fprintf(stderr,
               "[arena-keeper] ERROR: daemon mode requires ARCJET_ENABLE_GPU=1 Level Zero build\n");
  return 77;
#else
  KeeperGpuState gpu(min_headroom_bytes);
  auto ir = gpu.init();
  if (!ir.ok()) {
    std::fprintf(stderr, "[arena-keeper] ERROR: GPU init failed: %s\n", ir.message().c_str());
    (void)::flock(lock_fd, LOCK_UN);
    ::close(lock_fd);
    return 1;
  }

  (void)::unlink(sock_path.c_str());
  int listen_type = SOCK_STREAM;
#ifdef SOCK_CLOEXEC
  listen_type |= SOCK_CLOEXEC;
#endif
  const int listen_fd = ::socket(AF_UNIX, listen_type, 0);
  if (listen_fd < 0) {
    std::fprintf(stderr, "[arena-keeper] ERROR: socket(AF_UNIX) failed: %s\n",
                 std::strerror(errno));
    (void)::flock(lock_fd, LOCK_UN);
    ::close(lock_fd);
    return 1;
  }

  std::memcpy(addr.sun_path, sock_path.data(), sock_path.size());
  addr.sun_path[sock_path.size()] = '\0';
  const mode_t old_umask = ::umask(0077);
  const int brc = ::bind(listen_fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr));
  (void)::umask(old_umask);
  if (brc < 0) {
    std::fprintf(stderr, "[arena-keeper] ERROR: bind(%s) failed: %s\n", sock_path.c_str(),
                 std::strerror(errno));
    ::close(listen_fd);
    (void)::flock(lock_fd, LOCK_UN);
    ::close(lock_fd);
    return 1;
  }
  (void)::chmod(sock_path.c_str(), 0660);

  if (::listen(listen_fd, 32) < 0) {
    std::fprintf(stderr, "[arena-keeper] ERROR: listen(%s) failed: %s\n", sock_path.c_str(),
                 std::strerror(errno));
    ::close(listen_fd);
    (void)::unlink(sock_path.c_str());
    (void)::flock(lock_fd, LOCK_UN);
    ::close(lock_fd);
    return 1;
  }

  std::signal(SIGPIPE, SIG_IGN);
  std::signal(SIGINT, handle_stop_signal);
  std::signal(SIGTERM, handle_stop_signal);

  std::fprintf(stderr,
               "[arena-keeper] Listening on %s (device='%s', drm=%s, min_headroom=%.2f GiB, "
               "buddy_2m=%.2f GiB)\n",
               sock_path.c_str(), gpu.device_info().name.c_str(), gpu.drm_driver().c_str(),
               static_cast<double>(min_headroom_bytes) / (1024.0 * 1024.0 * 1024.0),
               static_cast<double>(query_host_buddy_order9_equiv_bytes()) /
                   (1024.0 * 1024.0 * 1024.0));

  while (!g_stop_signal) {
    pollfd pfd{};
    pfd.fd = listen_fd;
    pfd.events = POLLIN;
    const int prc = ::poll(&pfd, 1u, 250);
    if (prc <= 0) {
      if (prc < 0 && errno != EINTR) break;
      continue;
    }
    if ((pfd.revents & POLLIN) == 0) continue;

#if defined(__linux__) && defined(SOCK_CLOEXEC)
    const int conn_fd = ::accept4(listen_fd, nullptr, nullptr, SOCK_CLOEXEC);
#else
    const int conn_fd = ::accept(listen_fd, nullptr, nullptr);
#endif
    if (conn_fd < 0) {
      if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
      break;
    }
    const int cfl = ::fcntl(conn_fd, F_GETFD, 0);
    if (cfl >= 0 && (cfl & FD_CLOEXEC) == 0) {
      (void)::fcntl(conn_fd, F_SETFD, cfl | FD_CLOEXEC);
    }

    ArenaKeeperRequest req{};
    if (recv_keeper_request_packet(conn_fd, &req, 5000u)) {
      ArenaKeeperResponse resp{};
      int attach_fd = -1;
      switch (static_cast<ArenaKeeperOp>(req.op)) {
        case ArenaKeeperOp::Lease:
          gpu.handle_lease(req, &resp, &attach_fd);
          break;
        case ArenaKeeperOp::Status:
          gpu.handle_status(&resp);
          break;
        case ArenaKeeperOp::Release:
          gpu.handle_release(&resp);
          break;
        default:
          resp.status = static_cast<uint32_t>(ArenaKeeperStatus::BadRequest);
          copy_msg_bounded(resp.message, sizeof(resp.message), "Unknown ArenaKeeperOp");
          break;
      }
      (void)send_keeper_response_packet(conn_fd, resp, attach_fd, 5000u);
    }
    ::close(conn_fd);
  }

  std::fprintf(stderr, "[arena-keeper] Shutting down and freeing pinned slabs...\n");
  ::close(listen_fd);
  (void)::unlink(sock_path.c_str());
  gpu.shutdown();
  (void)::flock(lock_fd, LOCK_UN);
  ::close(lock_fd);
  return 0;
#endif
}

void print_usage(const char* argv0) {
  std::fprintf(stderr,
               "Usage:\n"
               "  %s --sock <path> [--min-headroom-gib <float>]\n"
               "  %s --status --sock <path>\n"
               "  %s --release --sock <path>\n"
               "  %s --self-test-dmabuf\n",
               argv0, argv0, argv0, argv0);
}

}  // namespace

int main(int argc, char** argv) {
  std::string sock_path = ArenaKeeperClient::configured_socket_path();
  bool mode_status = false;
  bool mode_release = false;
  bool mode_selftest = false;
  uint64_t min_headroom_bytes = kDefaultMinHostHeadroomBytes;

  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "--sock" && i + 1 < argc) {
      sock_path = argv[++i];
    } else if (arg == "--status") {
      mode_status = true;
    } else if (arg == "--release") {
      mode_release = true;
    } else if (arg == "--self-test-dmabuf") {
      mode_selftest = true;
    } else if (arg == "--min-headroom-gib" && i + 1 < argc) {
      const char* val = argv[++i];
      char* end = nullptr;
      const double gib = std::strtod(val, &end);
      if (val[0] == '\0' || end == val || !end || *end != '\0' || !(gib >= 0.0 && gib <= 64.0)) {
        std::fprintf(stderr, "[arena-keeper] Invalid --min-headroom-gib\n");
        return 2;
      }
      min_headroom_bytes = static_cast<uint64_t>(gib * 1024.0 * 1024.0 * 1024.0);
    } else if (arg == "--help" || arg == "-h") {
      print_usage(argv[0]);
      return 0;
    } else {
      std::fprintf(stderr, "[arena-keeper] Unknown argument: %s\n", argv[i]);
      print_usage(argv[0]);
      return 2;
    }
  }

  if (mode_selftest) {
    return run_self_test_dmabuf();
  }
  if (mode_status) {
    auto sr = ArenaKeeperClient::query_status(sock_path);
    if (!sr.ok()) {
      std::fprintf(stderr, "[arena-keeper] STATUS error (%s): %s\n", sock_path.c_str(),
                   sr.message().c_str());
      return 1;
    }
    const auto& st = sr.value();
    std::printf(
        "status=ok slabs=%llu pinned_mib=%.2f shmem_huge_mib=%.2f hits=%llu misses=%llu %s\n",
        static_cast<unsigned long long>(st.slab_count),
        static_cast<double>(st.total_pinned_bytes) / (1024.0 * 1024.0),
        static_cast<double>(st.total_shmem_huge_bytes) / (1024.0 * 1024.0),
        static_cast<unsigned long long>(st.lease_hits),
        static_cast<unsigned long long>(st.lease_misses), st.summary.c_str());
    return 0;
  }
  if (mode_release) {
    auto rr = ArenaKeeperClient::release_all(sock_path);
    if (!rr.ok()) {
      std::fprintf(stderr, "[arena-keeper] RELEASE error (%s): %s\n", sock_path.c_str(),
                   rr.message().c_str());
      return 1;
    }
    std::printf("status=released freed_mib=%.2f\n",
                static_cast<double>(rr.value()) / (1024.0 * 1024.0));
    return 0;
  }

  return run_daemon(sock_path, min_headroom_bytes);
}
