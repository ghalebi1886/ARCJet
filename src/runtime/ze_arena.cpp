#include "ze_arena.h"

#include <unistd.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#endif

#include "arena_keeper_client.h"

namespace arcjet::runtime {

namespace {

uint64_t read_meminfo_key_bytes(const char* key_with_colon) noexcept {
#if defined(__linux__)
  std::ifstream ifs("/proc/meminfo");
  if (!ifs.is_open()) return 0;
  std::string line;
  const size_t klen = std::strlen(key_with_colon);
  while (std::getline(ifs, line)) {
    if (line.compare(0, klen, key_with_colon) == 0) {
      unsigned long long kib = 0;
      if (std::sscanf(line.c_str() + klen, "%llu kB", &kib) == 1) {
        return static_cast<uint64_t>(kib) * 1024ULL;
      }
    }
  }
#else
  (void)key_with_colon;
#endif
  return 0;
}

#ifdef ARCJET_ENABLE_GPU
/// Production GPU adapter for `PhysicalSegmentBackend` using `32 MiB`-segmented
/// `zePhysicalMemCreate(ZE_PHYSICAL_MEM_FLAG_ALLOCATE_ON_DEVICE)` + `zeVirtualMemMap`.
class LevelZeroSegmentedVmemAdapter final : public PhysicalSegmentBackend {
 public:
  explicit LevelZeroSegmentedVmemAdapter(ZeContext* ctx) noexcept : ctx_(ctx) {}

  Result<void*> reserve_va(uint64_t total_bytes, uint64_t align_bytes) override {
    if (!ctx_ || !ctx_->context()) {
      return Result<void*>::Err(ErrorCode::GPU_ERROR, "ZeContext not initialized");
    }
    void* va = nullptr;
    const ze_result_t rc =
        zeVirtualMemReserve(ctx_->context(), nullptr, static_cast<size_t>(total_bytes), &va);
    if (rc != ZE_RESULT_SUCCESS || va == nullptr) {
      return Result<void*>::Err(
          ErrorCode::GPU_ERROR,
          format_ze_error("zeVirtualMemReserve", static_cast<ZeResultCode>(rc)));
    }
    if (align_bytes > 0ULL && (reinterpret_cast<uintptr_t>(va) % align_bytes) != 0u) {
      (void)zeVirtualMemFree(ctx_->context(), va, static_cast<size_t>(total_bytes));
      return Result<void*>::Err(ErrorCode::GPU_ERROR,
                                "zeVirtualMemReserve returned unaligned address");
    }
    return Result<void*>::Ok(va);
  }

  void free_va(void* base_va, uint64_t total_bytes) noexcept override {
    if (ctx_ && ctx_->context() && base_va != nullptr) {
      (void)zeVirtualMemFree(ctx_->context(), base_va, static_cast<size_t>(total_bytes));
    }
  }

  Result<PhysicalSegmentHandle> create_physical(uint64_t seg_bytes) override {
    if (!ctx_ || !ctx_->context() || !ctx_->device()) {
      return Result<PhysicalSegmentHandle>::Err(ErrorCode::GPU_ERROR, "ZeContext not initialized");
    }
    ze_physical_mem_desc_t pdesc{};
    pdesc.stype = ZE_STRUCTURE_TYPE_PHYSICAL_MEM_DESC;
#ifdef ZE_PHYSICAL_MEM_FLAG_ALLOCATE_ON_DEVICE
    pdesc.flags = ZE_PHYSICAL_MEM_FLAG_ALLOCATE_ON_DEVICE;
#else
    pdesc.flags = 1u;  // ZE_PHYSICAL_MEM_FLAG_ALLOCATE_ON_DEVICE = ZE_BIT(0)
#endif
    pdesc.size = static_cast<size_t>(seg_bytes);
    ze_physical_mem_handle_t pmem = nullptr;
    const ze_result_t rc = zePhysicalMemCreate(ctx_->context(), ctx_->device(), &pdesc, &pmem);
    if (rc != ZE_RESULT_SUCCESS || pmem == nullptr) {
      return Result<PhysicalSegmentHandle>::Err(
          classify_ze_alloc_error(static_cast<ZeResultCode>(rc)),
          format_ze_error("zePhysicalMemCreate", static_cast<ZeResultCode>(rc)));
    }
    return Result<PhysicalSegmentHandle>::Ok(
        PhysicalSegmentHandle{static_cast<void*>(pmem), seg_bytes});
  }

  void destroy_physical(PhysicalSegmentHandle phys) noexcept override {
    if (ctx_ && ctx_->context() && phys.handle != nullptr) {
      (void)zePhysicalMemDestroy(ctx_->context(),
                                 static_cast<ze_physical_mem_handle_t>(phys.handle));
    }
  }

  Result<void> map_segment(void* va_at_offset,
                           uint64_t seg_bytes,
                           PhysicalSegmentHandle phys) override {
    if (!ctx_ || !ctx_->context()) {
      return Result<void>::Err(ErrorCode::GPU_ERROR, "ZeContext not initialized");
    }
    const ze_result_t rc = zeVirtualMemMap(
        ctx_->context(), va_at_offset, static_cast<size_t>(seg_bytes),
        static_cast<ze_physical_mem_handle_t>(phys.handle), 0u,
        ZE_MEMORY_ACCESS_ATTRIBUTE_READWRITE);
    if (rc != ZE_RESULT_SUCCESS) {
      return Result<void>::Err(
          ErrorCode::GPU_ERROR,
          format_ze_error("zeVirtualMemMap", static_cast<ZeResultCode>(rc)));
    }
    return Result<void>::Ok();
  }

  void unmap_segment(void* va_at_offset, uint64_t seg_bytes) noexcept override {
    if (ctx_ && ctx_->context() && va_at_offset != nullptr) {
      (void)zeVirtualMemUnmap(ctx_->context(), va_at_offset, static_cast<size_t>(seg_bytes));
    }
  }

  Result<void> make_resident(void* va_at_offset, uint64_t seg_bytes) override {
    if (!ctx_ || !ctx_->context() || !ctx_->device()) {
      return Result<void>::Err(ErrorCode::GPU_ERROR, "ZeContext not initialized");
    }
    const ze_result_t rc = zeContextMakeMemoryResident(ctx_->context(), ctx_->device(),
                                                       va_at_offset, static_cast<size_t>(seg_bytes));
    if (rc != ZE_RESULT_SUCCESS) {
      return Result<void>::Err(
          classify_ze_alloc_error(static_cast<ZeResultCode>(rc)),
          format_ze_error("zeContextMakeMemoryResident", static_cast<ZeResultCode>(rc)));
    }
    return Result<void>::Ok();
  }

  void evict_resident(void* va_at_offset, uint64_t seg_bytes) noexcept override {
    if (ctx_ && ctx_->context() && ctx_->device() && va_at_offset != nullptr) {
      (void)zeContextEvictMemory(ctx_->context(), ctx_->device(), va_at_offset,
                                 static_cast<size_t>(seg_bytes));
    }
  }

  Result<void> copy_d2d(void* dst_va, const void* src_va, uint64_t bytes) override {
    if (!ctx_) return Result<void>::Err(ErrorCode::GPU_ERROR, "Null ZeContext");
    return ctx_->copy_sync_on_compute(dst_va, src_va, static_cast<size_t>(bytes));
  }

 private:
  ZeContext* ctx_ = nullptr;
};

void warn_vmem_fallback_once(const std::string& reason) noexcept {
  static std::mutex warn_mu;
  static bool warned = false;
  {
    std::lock_guard<std::mutex> lk(warn_mu);
    if (warned) return;
    warned = true;
  }
  std::fprintf(stderr,
               "[arcjet-arena] WARNING: 32 MiB segmented zeVirtualMemMap unavailable (%s); "
               "falling back to zeMemAllocDevice(BIAS_CACHED)\n",
               reason.c_str());
}

bool arena_hugepages_enabled() noexcept {
  const char* env = std::getenv("ARCJET_ARENA_HUGEPAGES");
  if (!env || env[0] == '\0') return true;
  return std::strcmp(env, "0") != 0 && std::strcmp(env, "false") != 0;
}

bool arena_prefault_enabled() noexcept {
  const char* env = std::getenv("ARCJET_ARENA_PREFAULT");
  if (!env || env[0] == '\0') return true;
  return std::strcmp(env, "0") != 0 && std::strcmp(env, "false") != 0;
}

bool arena_stream_probe_enabled() noexcept {
  return ZeContext::parse_bool_env("ARCJET_ARENA_STREAM_PROBE",
                                   std::getenv("ARCJET_ARENA_STREAM_PROBE"), true);
}
#endif

struct LiveAllocatorTelemetry {
  ZeArenaAllocator* alloc = nullptr;
  uint64_t total_device_bytes = 0;
  uint64_t large_persistent_bytes = 0;
  uint64_t total_huge_bytes = 0;
  uint64_t keeper_imports = 0;
  uint64_t keeper_hits = 0;
  uint64_t idle_touch_runs = 0;
  uint64_t vmem_segment_count = 0;
  uint64_t vmem_repaired_segments = 0;
  uint64_t pde_2m_regions_2m = 0;
  uint64_t pde_2m_regions_total = 0;
  double arena_read_gbps = 0.0;
  double min_arena_read_gbps = 0.0;
  double pde_2m_coverage_ratio = 0.0;
  bool copy_demoted_to_compute = false;
};

// Strict global lock hierarchy (never invert):
//   1. `GlobalArenaRegistry::touch_mu` (serializes `run_active_arena_idle_touch()` vs `shutdown()`)
//   2. `ZeArenaAllocator::alloc_mu_`   (serializes per-allocator `device_allocs_` / `idle_touch_*`)
//   3. `GlobalArenaRegistry::mu`       (leaf mutex protecting `live`, `active_keeper_names`, `cached_drm`)
struct GlobalArenaRegistry {
  std::mutex touch_mu;
  std::mutex mu;
  std::vector<LiveAllocatorTelemetry> live;
  std::vector<std::pair<const ZeArenaAllocator*, std::string>> active_keeper_names;
  double last_measured_gbps = 0.0;
  bool cached_drm_ready = false;
  std::string cached_drm = "unknown";
};

GlobalArenaRegistry& global_arena_registry() {
  static GlobalArenaRegistry reg;
  return reg;
}

const std::string& cached_drm_driver() {
  auto& reg = global_arena_registry();
  std::lock_guard<std::mutex> lk(reg.mu);
  if (!reg.cached_drm_ready) {
    reg.cached_drm = detect_drm_driver();
    reg.cached_drm_ready = true;
  }
  return reg.cached_drm;
}

#ifdef ARCJET_ENABLE_GPU
std::string claim_keeper_slab_name(const ZeArenaAllocator* owner,
                                   uint64_t mapped_bytes,
                                   const char* explicit_name) {
  auto& reg = global_arena_registry();
  std::lock_guard<std::mutex> lk(reg.mu);
  auto is_taken = [&](std::string_view cand) noexcept {
    for (const auto& entry : reg.active_keeper_names) {
      if (entry.second == cand) return true;
    }
    return false;
  };

  if (explicit_name != nullptr && explicit_name[0] != '\0') {
    std::string chosen(explicit_name);
    if (chosen.size() >= kArenaKeeperMaxNameLen || is_taken(chosen)) {
      return {};
    }
    reg.active_keeper_names.emplace_back(owner, chosen);
    return chosen;
  }

  for (uint32_t ord = 0u; ord < 256u; ++ord) {
    std::string cand = "arena_" + std::to_string(mapped_bytes) + "_" + std::to_string(ord);
    if (!is_taken(cand)) {
      reg.active_keeper_names.emplace_back(owner, cand);
      return cand;
    }
  }
  return {};
}

void release_keeper_slab_name(const ZeArenaAllocator* owner, const std::string& name) noexcept {
  if (name.empty()) return;
  auto& reg = global_arena_registry();
  std::lock_guard<std::mutex> lk(reg.mu);
  reg.active_keeper_names.erase(
      std::remove_if(reg.active_keeper_names.begin(), reg.active_keeper_names.end(),
                     [&](const auto& p) { return p.first == owner && p.second == name; }),
      reg.active_keeper_names.end());
}

void warn_keeper_fallback_once(const std::string& reason) noexcept {
  static std::mutex warn_mu;
  static bool warned = false;
  {
    std::lock_guard<std::mutex> lk(warn_mu);
    if (warned) return;
    warned = true;
  }
  std::fprintf(stderr,
               "[arcjet-arena] WARNING: arena-keeper fallback to direct zeMemAllocDevice (%s)\n",
               reason.c_str());
}
#endif

void release_all_keeper_names_for(const ZeArenaAllocator* owner) noexcept {
  auto& reg = global_arena_registry();
  std::lock_guard<std::mutex> lk(reg.mu);
  reg.active_keeper_names.erase(
      std::remove_if(reg.active_keeper_names.begin(), reg.active_keeper_names.end(),
                     [&](const auto& p) { return p.first == owner; }),
      reg.active_keeper_names.end());
}

}  // namespace

uint64_t query_host_mem_available_bytes() noexcept {
  return read_meminfo_key_bytes("MemAvailable:");
}

uint64_t query_host_shmem_huge_bytes() noexcept {
  return read_meminfo_key_bytes("ShmemHugePages:");
}

uint64_t parse_buddyinfo_order9_equiv_bytes(std::string_view buddyinfo_text,
                                            uint64_t host_page_size_bytes) noexcept {
  if (buddyinfo_text.empty() || host_page_size_bytes == 0ULL) return 0ULL;
  uint64_t total_bytes = 0ULL;

  size_t line_begin = 0u;
  while (line_begin < buddyinfo_text.size()) {
    size_t line_end = buddyinfo_text.find('\n', line_begin);
    if (line_end == std::string_view::npos) line_end = buddyinfo_text.size();
    const std::string_view line = buddyinfo_text.substr(line_begin, line_end - line_begin);
    line_begin = (line_end < buddyinfo_text.size()) ? (line_end + 1u) : buddyinfo_text.size();

    const size_t zone_kw = line.find("zone");
    if (zone_kw == std::string_view::npos) continue;

    size_t pos = zone_kw + 4u;
    const auto skip_ws = [&](size_t p) noexcept {
      while (p < line.size() && (line[p] == ' ' || line[p] == '\t' || line[p] == '\r')) ++p;
      return p;
    };
    const auto skip_tok = [&](size_t p) noexcept {
      while (p < line.size() && line[p] != ' ' && line[p] != '\t' && line[p] != '\r') ++p;
      return p;
    };

    pos = skip_ws(pos);
    if (pos >= line.size()) continue;
    pos = skip_tok(pos);  // skip zone name (e.g. "DMA", "DMA32", "Normal")

    uint32_t order = 0u;
    while (pos < line.size() && order <= 30u) {
      pos = skip_ws(pos);
      if (pos >= line.size()) break;
      const size_t tok_end = skip_tok(pos);
      const std::string_view tok = line.substr(pos, tok_end - pos);
      pos = tok_end;

      uint64_t blocks = 0ULL;
      const auto [ptr, ec] = std::from_chars(tok.data(), tok.data() + tok.size(), blocks);
      if (ec != std::errc() || ptr != tok.data() + tok.size()) break;

      if (order >= 9u && blocks > 0ULL) {
        const uint64_t pages_per_block = 1ULL << order;
        if (host_page_size_bytes <= std::numeric_limits<uint64_t>::max() / pages_per_block) {
          const uint64_t block_bytes = host_page_size_bytes * pages_per_block;
          if (blocks <= (std::numeric_limits<uint64_t>::max() - total_bytes) / block_bytes) {
            total_bytes += blocks * block_bytes;
          } else {
            return std::numeric_limits<uint64_t>::max();
          }
        } else {
          return std::numeric_limits<uint64_t>::max();
        }
      }
      ++order;
    }
  }
  return total_bytes;
}

uint64_t query_host_buddy_order9_equiv_bytes() noexcept {
#if defined(__linux__)
  std::ifstream ifs("/proc/buddyinfo");
  if (!ifs.is_open()) return 0ULL;
  std::ostringstream oss;
  oss << ifs.rdbuf();
  const long ps = ::sysconf(_SC_PAGESIZE);
  const uint64_t page_bytes = (ps > 0) ? static_cast<uint64_t>(ps) : 4096ULL;
  return parse_buddyinfo_order9_equiv_bytes(oss.str(), page_bytes);
#else
  return 0ULL;
#endif
}

std::string classify_drm_driver_link(std::string_view link_target) {
  while (!link_target.empty() &&
         (link_target.back() == '/' || link_target.back() == '\n' || link_target.back() == '\r' ||
          link_target.back() == ' ' || link_target.back() == '\t')) {
    link_target.remove_suffix(1u);
  }
  if (link_target.empty()) return "unknown";
  const size_t slash = link_target.rfind('/');
  const std::string_view base =
      (slash == std::string_view::npos) ? link_target : link_target.substr(slash + 1u);
  if (base == "xe") return "xe";
  if (base == "i915") return "i915";
  return "unknown";
}

std::string detect_drm_driver() {
#if defined(__linux__)
  namespace fs = std::filesystem;
  std::error_code ec;
  std::string fallback = "unknown";

  for (int card = 0; card < 16; ++card) {
    const fs::path card_dir = "/sys/class/drm/card" + std::to_string(card) + "/device";
    const fs::path drv_link = card_dir / "driver";
    const fs::path target = fs::read_symlink(drv_link, ec);
    if (ec) {
      ec.clear();
      continue;
    }
    const std::string drv = classify_drm_driver_link(target.string());
    if (drv == "unknown") continue;

    std::ifstream v_ifs(card_dir / "vendor");
    std::string vendor;
    if (v_ifs.is_open() && (v_ifs >> vendor)) {
      if (vendor == "0x8086" || vendor == "0x8086\n") {
        return drv;
      }
    }
    if (fallback == "unknown") {
      fallback = drv;
    }
  }
  return fallback;
#else
  return "unknown";
#endif
}

uint64_t round_up_arena_size_for_page(uint64_t requested_bytes, uint64_t page_size_bytes) noexcept {
  if (requested_bytes == 0 || page_size_bytes <= 1ULL) {
    return requested_bytes;
  }
  if (requested_bytes > std::numeric_limits<uint64_t>::max() - (page_size_bytes - 1ULL)) {
    return requested_bytes;
  }
  const uint64_t rounded = ((requested_bytes + page_size_bytes - 1ULL) / page_size_bytes) *
                           page_size_bytes;
  if (rounded > kArcjetMaxArenaBytes && requested_bytes <= kArcjetMaxArenaBytes) {
    return kArcjetMaxArenaBytes;
  }
  return rounded;
}

uint64_t resolve_keeper_auto_min_bytes(const char* env_val, bool* is_valid_out) noexcept {
  if (is_valid_out) *is_valid_out = true;
  if (!env_val || env_val[0] == '\0') return kDefaultKeeperAutoMinBytes;
  std::string_view sv(env_val);
  while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t')) sv.remove_prefix(1u);
  while (!sv.empty() &&
         (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
    sv.remove_suffix(1u);
  }
  if (sv.empty()) return kDefaultKeeperAutoMinBytes;
  uint64_t mib = 0ULL;
  const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), mib);
  if (ec != std::errc() || ptr != sv.data() + sv.size() || mib == 0ULL) {
    if (is_valid_out) *is_valid_out = false;
    return kDefaultKeeperAutoMinBytes;
  }
  const uint64_t clamped_mib = std::clamp<uint64_t>(mib, 2ULL, 2048ULL);
  const uint64_t bytes = clamped_mib * 1024ULL * 1024ULL;
  return round_up_arena_size_for_page(bytes, kGpuPageSize2M);
}

uint64_t query_keeper_auto_min_bytes() noexcept {
  return resolve_keeper_auto_min_bytes(std::getenv("ARCJET_ARENA_KEEPER_MIN_MIB"), nullptr);
}

bool should_lease_from_keeper(uint64_t mapped_bytes,
                              const char* slab_name,
                              uint64_t keeper_auto_min_bytes) noexcept {
  if (mapped_bytes < kGpuPageSize2M || mapped_bytes > kArcjetMaxArenaBytes ||
      (mapped_bytes % kGpuPageSize2M) != 0ULL) {
    return false;
  }
  if (slab_name != nullptr && slab_name[0] != '\0') {
    return true;
  }
  const uint64_t floor_bytes = std::max<uint64_t>(keeper_auto_min_bytes, kGpuPageSize2M);
  return mapped_bytes >= floor_bytes;
}

bool should_lease_from_keeper(uint64_t mapped_bytes,
                              const ArenaAllocOptions& opts,
                              uint64_t keeper_auto_min_bytes) noexcept {
  if (!opts.allow_keeper) return false;
  return should_lease_from_keeper(mapped_bytes, opts.slab_name, keeper_auto_min_bytes);
}

bool arena_hugepage_import_enabled() {
  return ZeContext::parse_bool_env("ARCJET_HUGEPAGE_IMPORT",
                                   std::getenv("ARCJET_HUGEPAGE_IMPORT"), false);
}

bool arena_thp_collapse_enabled() {
  return ZeContext::parse_bool_env("ARCJET_ARENA_THP_COLLAPSE",
                                   std::getenv("ARCJET_ARENA_THP_COLLAPSE"), false);
}

bool arena_idle_touch_enabled() {
  return ZeContext::parse_bool_env("ARCJET_IDLE_TOUCH", std::getenv("ARCJET_IDLE_TOUCH"), false);
}

ArenaHealthTelemetry query_arena_health_telemetry() {
  ArenaHealthTelemetry out{};
  out.drm_driver = cached_drm_driver();
  out.buddy_order9_equiv_gib =
      static_cast<double>(query_host_buddy_order9_equiv_bytes()) /
      (1024.0 * 1024.0 * 1024.0);
  out.keeper_enabled = !ArenaKeeperClient::configured_socket_path().empty();

  auto& reg = global_arena_registry();
  std::lock_guard<std::mutex> lk(reg.mu);
  uint64_t best_bytes_with_stream = 0ULL;
  double best_gbps = 0.0;
  double worst_gbps = 0.0;
  uint64_t total_huge = 0ULL;
  uint64_t total_pde_2m = 0ULL;
  uint64_t total_pde_regions = 0ULL;

  for (const auto& r : reg.live) {
    out.total_device_bytes += r.total_device_bytes;
    total_huge += r.total_huge_bytes;
    out.keeper_imports += r.keeper_imports;
    out.keeper_hits += r.keeper_hits;
    out.idle_touch_runs += r.idle_touch_runs;
    out.vmem_segment_count += r.vmem_segment_count;
    out.vmem_repaired_segments += r.vmem_repaired_segments;
    if (r.copy_demoted_to_compute) out.copy_demoted_to_compute = true;
    if (r.arena_read_gbps > 0.0 && r.total_device_bytes >= best_bytes_with_stream) {
      best_bytes_with_stream = r.total_device_bytes;
      best_gbps = r.arena_read_gbps;
    }
    if (r.min_arena_read_gbps > 0.0) {
      worst_gbps =
          (worst_gbps <= 0.0) ? r.min_arena_read_gbps : std::min(worst_gbps, r.min_arena_read_gbps);
    }
    total_pde_2m += r.pde_2m_regions_2m;
    total_pde_regions += r.pde_2m_regions_total;
  }

  out.total_shmem_huge_bytes = total_huge;
  if (out.total_device_bytes > 0ULL) {
    out.shmem_huge_coverage_ratio =
        std::min(1.0, static_cast<double>(total_huge) / static_cast<double>(out.total_device_bytes));
  }
  if (total_pde_regions > 0ULL) {
    out.pde_2m_coverage_ratio = std::clamp(
        static_cast<double>(total_pde_2m) / static_cast<double>(total_pde_regions), 0.0, 1.0);
  }
  out.arena_read_gbps = (best_gbps > 0.0) ? best_gbps : reg.last_measured_gbps;
  out.min_arena_read_gbps = (worst_gbps > 0.0) ? worst_gbps : out.arena_read_gbps;
  out.keeper_hit = (out.keeper_hits > 0ULL);
  return out;
}

Result<uint64_t> run_active_arena_idle_touch() {
  auto& reg = global_arena_registry();
  // Lock order: `touch_mu` (1) -> `reg.mu` (3) to snapshot live persistent allocators, then
  // `touch_mu` (1) -> `alloc_mu_` (2) -> `reg.mu` (3) during each `run_idle_touch()`. Holding
  // `touch_mu` guarantees `ZeArenaAllocator::shutdown()` cannot destroy any target mid-touch.
  std::lock_guard<std::mutex> touch_lk(reg.touch_mu);
  std::vector<ZeArenaAllocator*> targets;
  {
    std::lock_guard<std::mutex> lk(reg.mu);
    targets.reserve(reg.live.size());
    for (const auto& r : reg.live) {
      if (r.alloc != nullptr && r.large_persistent_bytes > 0ULL) {
        targets.push_back(r.alloc);
      }
    }
  }
  uint64_t touched_arenas = 0ULL;
  for (ZeArenaAllocator* alloc : targets) {
    auto r = alloc->run_idle_touch();
    if (!r.ok()) return r;
    touched_arenas += r.value();
  }
  return Result<uint64_t>::Ok(touched_arenas);
}

double compute_hugepage_coverage_ratio(const std::vector<ArenaPageInfo>& arenas) noexcept {
  uint64_t total_mapped = 0;
  uint64_t total_huge = 0;
  for (const auto& a : arenas) {
    total_mapped += a.mapped_bytes;
    total_huge += a.used_hugepage_import ? a.mapped_bytes : a.shmem_huge_delta_bytes;
  }
  if (total_mapped == 0) {
    return 0.0;
  }
  return std::min(1.0, static_cast<double>(total_huge) / static_cast<double>(total_mapped));
}

double estimate_expected_distinct_pages(const std::vector<StridedSliceRegion>& regions,
                                        uint32_t num_items,
                                        uint32_t num_active,
                                        uint64_t page_size_bytes) noexcept {
  if (regions.empty() || num_items == 0 || num_active == 0 || page_size_bytes == 0) {
    return 0.0;
  }
  const uint32_t k = std::min(num_active, num_items);
  std::unordered_map<uint64_t, uint32_t> page_item_count;
  std::vector<uint64_t> item_pages;

  for (uint32_t item = 0; item < num_items; ++item) {
    item_pages.clear();
    for (const auto& r : regions) {
      if (r.slice_bytes == 0) continue;
      const uint64_t lo = r.base_addr + static_cast<uint64_t>(item) * r.stride_bytes;
      const uint64_t hi = lo + (r.slice_bytes - 1ULL);
      const uint64_t p_lo = lo / page_size_bytes;
      const uint64_t p_hi = hi / page_size_bytes;
      for (uint64_t p = p_lo; p <= p_hi; ++p) {
        item_pages.push_back(p);
      }
    }
    std::sort(item_pages.begin(), item_pages.end());
    item_pages.erase(std::unique(item_pages.begin(), item_pages.end()), item_pages.end());
    for (uint64_t p : item_pages) {
      page_item_count[p] += 1u;
    }
  }

  double expected = 0.0;
  for (const auto& kv : page_item_count) {
    const uint32_t c = kv.second;
    if (c >= num_items || c > num_items - k) {
      expected += 1.0;
    } else {
      double p_miss = 1.0;
      for (uint32_t j = 0; j < k; ++j) {
        p_miss *= static_cast<double>(num_items - c - j) / static_cast<double>(num_items - j);
      }
      expected += (1.0 - p_miss);
    }
  }
  return expected;
}

ErrorCode classify_ze_alloc_error(ZeResultCode rc) noexcept {
  if (rc == kZeResultErrorOutOfHostMemory || rc == kZeResultErrorOutOfDeviceMemory) {
    return ErrorCode::OUT_OF_MEMORY;
  }
  return ErrorCode::GPU_ERROR;
}

Result<void> validate_arena_request_bytes(uint64_t byte_size) {
  if (byte_size == 0) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "USM_Device arena allocation size must be > 0");
  }
  if (byte_size > kArcjetMaxArenaBytes) {
    std::ostringstream oss;
    oss << "USM_Device arena size " << byte_size << " exceeds ADR-0002 2 GiB cap ("
        << kArcjetMaxArenaBytes << " bytes)";
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, oss.str());
  }
  return Result<void>::Ok();
}

Result<void> validate_host_handoff_bytes(uint64_t current_total_bytes, uint64_t request_bytes) {
  if (request_bytes == 0) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "USM_Host handoff allocation size must be > 0");
  }
  if (request_bytes > kMaxHostHandoffTotalBytes ||
      current_total_bytes > kMaxHostHandoffTotalBytes - request_bytes) {
    std::ostringstream oss;
    oss << "USM_Host handoff pool (" << (current_total_bytes + request_bytes)
        << " B) exceeds ADR-0003 16 MiB cap; model weights must reside in USM_Device";
    return Result<void>::Err(ErrorCode::OUT_OF_MEMORY, oss.str());
  }
  return Result<void>::Ok();
}

Result<void> validate_mem_headroom(uint64_t mem_available_bytes,
                                   uint64_t request_bytes,
                                   uint64_t min_headroom_bytes) {
  if (min_headroom_bytes == 0) {
    return Result<void>::Ok();
  }
  if (mem_available_bytes < min_headroom_bytes ||
      request_bytes > mem_available_bytes - min_headroom_bytes) {
    std::ostringstream oss;
    oss << "Insufficient host MemAvailable headroom (ADR-0003): avail="
        << (mem_available_bytes / (1024ULL * 1024)) << " MiB, request="
        << (request_bytes / (1024ULL * 1024)) << " MiB, required_headroom="
        << (min_headroom_bytes / (1024ULL * 1024)) << " MiB";
    return Result<void>::Err(ErrorCode::OUT_OF_MEMORY, oss.str());
  }
  return Result<void>::Ok();
}

ZeArenaAllocator::~ZeArenaAllocator() {
  shutdown();
}

uint64_t ZeArenaAllocator::total_shmem_huge_bytes_locked() const noexcept {
  uint64_t total = 0;
  for (const auto& kv : device_allocs_) {
    total += kv.second.info.shmem_huge_delta_bytes;
  }
  return total;
}

uint64_t ZeArenaAllocator::imported_hugepage_bytes_locked() const noexcept {
  uint64_t total = 0;
  for (const auto& kv : device_allocs_) {
    if (kv.second.info.used_hugepage_import) {
      total += kv.second.info.mapped_bytes;
    }
  }
  return total;
}

uint64_t ZeArenaAllocator::large_persistent_bytes_locked(uint64_t min_persistent_bytes) const
    noexcept {
  uint64_t total = 0;
  for (const auto& kv : device_allocs_) {
    if (!kv.second.info.persistent) continue;
    if (kv.second.info.used_keeper_dmabuf || kv.second.info.mapped_bytes >= min_persistent_bytes) {
      total += kv.second.info.mapped_bytes;
    }
  }
  return total;
}

uint64_t ZeArenaAllocator::vmem_segment_count_locked() const noexcept {
  uint64_t count = 0;
  for (const auto& kv : device_allocs_) {
    count += kv.second.vmem_segments.size();
  }
  return count;
}

double ZeArenaAllocator::hugepage_coverage_ratio_locked() const noexcept {
  if (total_device_bytes_ == 0) {
    return 0.0;
  }
  const uint64_t total_huge = total_shmem_huge_bytes_locked() + imported_hugepage_bytes_locked();
  return std::min(1.0,
                  static_cast<double>(total_huge) / static_cast<double>(total_device_bytes_));
}

void ZeArenaAllocator::count_pde_regions_locked(uint64_t* out_2m, uint64_t* out_total) const
    noexcept {
  uint64_t total_regions = 0ULL;
  uint64_t count_2m = 0ULL;
  for (const auto& kv : device_allocs_) {
    const auto& e = kv.second;
    if (e.info.mapped_bytes < kGpuPageSize2M) continue;
    const uint64_t n2m = e.info.mapped_bytes / kGpuPageSize2M;
    total_regions += n2m;
    const size_t limit = std::min<size_t>(e.pde_leaves.size(), static_cast<size_t>(n2m));
    for (size_t i = 0; i < limit; ++i) {
      if (e.pde_leaves[i] == PdeLeafKind::Page2M) ++count_2m;
    }
  }
  if (out_2m) *out_2m = count_2m;
  if (out_total) *out_total = total_regions;
}

double ZeArenaAllocator::pde_2m_coverage_ratio_locked() const noexcept {
  uint64_t count_2m = 0ULL;
  uint64_t total_regions = 0ULL;
  count_pde_regions_locked(&count_2m, &total_regions);
  if (total_regions == 0ULL) return 0.0;
  return static_cast<double>(count_2m) / static_cast<double>(total_regions);
}

void ZeArenaAllocator::record_arena_bandwidth_locked(void* arena_ptr,
                                                     uint64_t probed_bytes,
                                                     double measured_gbps) noexcept {
  if (!(measured_gbps > 0.0)) return;
  auto it = device_allocs_.find(arena_ptr);
  if (it != device_allocs_.end()) {
    it->second.last_read_gbps = measured_gbps;
    if (it->second.info.mapped_bytes >= kGpuPageSize2M && probed_bytes >= kGpuPageSize2M) {
      const size_t total_2m = static_cast<size_t>(it->second.info.mapped_bytes / kGpuPageSize2M);
      if (it->second.pde_leaves.size() != total_2m) {
        it->second.pde_leaves.assign(total_2m, PdeLeafKind::Unknown);
      }
      const uint64_t clamped_probe = std::min<uint64_t>(probed_bytes, it->second.info.mapped_bytes);
      const size_t probed_2m =
          std::min<size_t>(total_2m, static_cast<size_t>(clamped_probe / kGpuPageSize2M));
      if (probed_2m > 0u) {
        // Classify ONLY the prefix regions actually copied by the probe; leave unprobed regions
        // untouched (`Unknown` or prior measured status) instead of blindly stamping Page2M.
        const double ref_gbps = std::max(std::max(arena_read_gbps_, measured_gbps), 90.0);
        const auto prefix = classify_segment_bandwidths(
            {measured_gbps}, {static_cast<uint64_t>(probed_2m) * kGpuPageSize2M}, ref_gbps,
            kArenaStreamWarnThresholdGbps);
        for (size_t i = 0; i < probed_2m && i < prefix.size(); ++i) {
          it->second.pde_leaves[i] = prefix[i];
        }
      }
    }
  }

  // Aggregate bandwidth honestly across ALL probed live arenas (never clobber with only last).
  double weighted_sum = 0.0;
  double total_weight = 0.0;
  double live_min = 0.0;
  for (const auto& kv : device_allocs_) {
    const double g = kv.second.last_read_gbps;
    if (g > 0.0) {
      const double w = static_cast<double>(std::max<uint64_t>(1ULL, kv.second.info.mapped_bytes));
      weighted_sum += g * w;
      total_weight += w;
      live_min = (live_min <= 0.0) ? g : std::min(live_min, g);
    }
  }
  if (total_weight > 0.0) {
    arena_read_gbps_ = weighted_sum / total_weight;
    min_arena_read_gbps_ = live_min;
  } else {
    arena_read_gbps_ = measured_gbps;
    min_arena_read_gbps_ =
        (min_arena_read_gbps_ <= 0.0) ? measured_gbps : std::min(min_arena_read_gbps_, measured_gbps);
  }
}

void ZeArenaAllocator::invalidate_idle_touch_cl_locked() noexcept {
#ifdef ARCJET_ENABLE_GPU
  if (idle_touch_fence_) {
    zeFenceDestroy(idle_touch_fence_);
    idle_touch_fence_ = nullptr;
  }
  if (idle_touch_cl_) {
    zeCommandListDestroy(idle_touch_cl_);
    idle_touch_cl_ = nullptr;
  }
#endif
  idle_touch_dirty_ = true;
}

void ZeArenaAllocator::publish_telemetry_snapshot_locked() noexcept {
  const uint64_t huge = total_shmem_huge_bytes_locked() + imported_hugepage_bytes_locked();
  const uint64_t persistent = large_persistent_bytes_locked(query_keeper_auto_min_bytes());
  const uint64_t seg_count = vmem_segment_count_locked();
  uint64_t pde_2m = 0ULL;
  uint64_t pde_total = 0ULL;
  count_pde_regions_locked(&pde_2m, &pde_total);
  const double pde_cov =
      (pde_total == 0ULL) ? 0.0 : (static_cast<double>(pde_2m) / static_cast<double>(pde_total));
  double live_min_gbps = 0.0;
  for (const auto& kv : device_allocs_) {
    const double g = kv.second.last_read_gbps;
    if (g > 0.0) {
      live_min_gbps = (live_min_gbps <= 0.0) ? g : std::min(live_min_gbps, g);
    }
  }
  const double effective_min_gbps = (live_min_gbps > 0.0) ? live_min_gbps : min_arena_read_gbps_;
  const bool demoted = (ctx_ != nullptr) && ctx_->copy_demoted_to_compute();
  auto& reg = global_arena_registry();
  std::lock_guard<std::mutex> lk(reg.mu);
  if (arena_read_gbps_ > 0.0) {
    reg.last_measured_gbps = arena_read_gbps_;
  }
  for (auto& r : reg.live) {
    if (r.alloc == this) {
      r.total_device_bytes = total_device_bytes_;
      r.large_persistent_bytes = persistent;
      r.total_huge_bytes = huge;
      r.keeper_imports = keeper_import_count_;
      r.keeper_hits = keeper_hit_count_;
      r.idle_touch_runs = idle_touch_runs_;
      r.vmem_segment_count = seg_count;
      r.vmem_repaired_segments = vmem_repaired_segments_;
      r.pde_2m_regions_2m = pde_2m;
      r.pde_2m_regions_total = pde_total;
      r.arena_read_gbps = arena_read_gbps_;
      r.min_arena_read_gbps = effective_min_gbps;
      r.pde_2m_coverage_ratio = pde_cov;
      r.copy_demoted_to_compute = demoted;
      return;
    }
  }
  LiveAllocatorTelemetry rec{};
  rec.alloc = this;
  rec.total_device_bytes = total_device_bytes_;
  rec.large_persistent_bytes = persistent;
  rec.total_huge_bytes = huge;
  rec.keeper_imports = keeper_import_count_;
  rec.keeper_hits = keeper_hit_count_;
  rec.idle_touch_runs = idle_touch_runs_;
  rec.vmem_segment_count = seg_count;
  rec.vmem_repaired_segments = vmem_repaired_segments_;
  rec.pde_2m_regions_2m = pde_2m;
  rec.pde_2m_regions_total = pde_total;
  rec.arena_read_gbps = arena_read_gbps_;
  rec.min_arena_read_gbps = effective_min_gbps;
  rec.pde_2m_coverage_ratio = pde_cov;
  rec.copy_demoted_to_compute = demoted;
  reg.live.push_back(rec);
}

bool ZeArenaAllocator::is_initialized() const noexcept {
  std::lock_guard<std::mutex> alloc_lk(alloc_mu_);
  return ctx_ != nullptr;
}

Result<void> ZeArenaAllocator::init(ZeContext* ctx, uint64_t min_host_headroom_bytes) {
  if (!ctx) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "ZeArenaAllocator: null ZeContext");
  }
  (void)cached_drm_driver();
  std::lock_guard<std::mutex> alloc_lk(alloc_mu_);
  ctx_ = ctx;
  min_headroom_bytes_ = min_host_headroom_bytes;
  publish_telemetry_snapshot_locked();
  return Result<void>::Ok();
}

void ZeArenaAllocator::shutdown() noexcept {
  auto& reg = global_arena_registry();
  // Lock order: `touch_mu` (1) -> `alloc_mu_` (2) -> `reg.mu` (3).
  std::lock_guard<std::mutex> touch_lk(reg.touch_mu);
  std::lock_guard<std::mutex> alloc_lk(alloc_mu_);
  if (test_segment_backend_ != nullptr) {
    for (const auto& kv : device_allocs_) {
      const auto& e = kv.second;
      if (e.info.used_virtual_mem && !e.vmem_segments.empty()) {
        free_segmented_vmem(*test_segment_backend_, kv.first, e.info.mapped_bytes, e.vmem_segments,
                            e.info.resident);
      }
    }
  }
  if (ctx_ && ctx_->command_ops() && ctx_->command_ops()->free_device) {
    const ZeCommandOps* ops = ctx_->command_ops();
    void* ud = ctx_->command_ops_ud();
    for (const auto& kv : device_allocs_) {
      if (kv.second.used_ops_alloc) {
        (void)ops->free_device(ud, kv.first);
      }
    }
  }
#ifdef ARCJET_ENABLE_GPU
  if (ctx_ && ctx_->context()) {
    LevelZeroSegmentedVmemAdapter l0_vmem(ctx_);
    for (const auto& kv : device_allocs_) {
      const auto& e = kv.second;
      if (e.info.used_virtual_mem && !e.vmem_segments.empty()) {
        if (test_segment_backend_ == nullptr) {
          free_segmented_vmem(l0_vmem, kv.first, e.info.mapped_bytes, e.vmem_segments,
                              e.info.resident);
        }
        continue;
      }
      // Do NOT evict shared master BOs imported from arcjet-arena-keeper via DMA_BUF.
      if (e.info.resident && !e.info.used_keeper_dmabuf && ctx_->device()) {
        zeContextEvictMemory(ctx_->context(), ctx_->device(), kv.first,
                             static_cast<size_t>(e.info.mapped_bytes));
      }
      if (e.info.used_hugepage_import) {
        (void)ctx_->release_imported_pointer(kv.first);
#if defined(__linux__)
        (void)::munmap(kv.first, static_cast<size_t>(e.info.mapped_bytes));
#endif
      } else {
        zeMemFree(ctx_->context(), kv.first);
      }
    }
    for (const auto& kv : host_allocs_) {
      zeMemFree(ctx_->context(), kv.first);
    }
    if (idle_touch_fence_) {
      zeFenceDestroy(idle_touch_fence_);
      idle_touch_fence_ = nullptr;
    }
    if (idle_touch_cl_) {
      zeCommandListDestroy(idle_touch_cl_);
      idle_touch_cl_ = nullptr;
    }
    if (idle_touch_sink_dev_) {
      zeMemFree(ctx_->context(), idle_touch_sink_dev_);
      idle_touch_sink_dev_ = nullptr;
    }
  }
#endif
  if (ctx_ && ctx_->command_ops()) {
    const ZeCommandOps* ops = ctx_->command_ops();
    void* ud = ctx_->command_ops_ud();
    if (prefault_fence_opaque_) {
      if (ops->destroy_fence) (void)ops->destroy_fence(ud, prefault_fence_opaque_);
      prefault_fence_opaque_ = nullptr;
    }
    if (prefault_cl_opaque_) {
      if (ops->destroy_cmd_list) (void)ops->destroy_cmd_list(ud, prefault_cl_opaque_);
      prefault_cl_opaque_ = nullptr;
    }
  } else {
    prefault_fence_opaque_ = nullptr;
    prefault_cl_opaque_ = nullptr;
  }
  release_all_keeper_names_for(this);
  {
    std::lock_guard<std::mutex> lk(reg.mu);
    reg.live.erase(std::remove_if(reg.live.begin(), reg.live.end(),
                                  [this](const LiveAllocatorTelemetry& r) { return r.alloc == this; }),
                   reg.live.end());
  }
  device_allocs_.clear();
  host_allocs_.clear();
  total_device_bytes_ = 0;
  total_host_bytes_ = 0;
  keeper_import_count_ = 0;
  keeper_hit_count_ = 0;
  idle_touch_runs_ = 0;
  vmem_repaired_segments_ = 0;
  large_arena_uploads_ = 0;
  stream_probed_arena1_ = false;
  arena_read_gbps_ = 0.0;
  min_arena_read_gbps_ = 0.0;
  idle_touch_dirty_ = true;
  ctx_ = nullptr;
}

Result<void> ZeArenaAllocator::check_host_headroom(uint64_t total_additional_bytes) const {
  uint64_t min_hr = kDefaultMinHostHeadroomBytes;
  {
    std::lock_guard<std::mutex> alloc_lk(alloc_mu_);
    min_hr = min_headroom_bytes_;
  }
  const uint64_t avail = query_host_mem_available_bytes();
  if (avail == 0) {
    return Result<void>::Ok();  // Non-Linux host where /proc/meminfo does not exist
  }
  return validate_mem_headroom(avail, total_additional_bytes, min_hr);
}

uint64_t ZeArenaAllocator::query_largest_device_page_size(uint64_t byte_size) const noexcept {
#ifndef ARCJET_ENABLE_GPU
  return (byte_size >= kGpuPageSize2M) ? kGpuPageSize2M : kGpuPageSize64K;
#else
  std::lock_guard<std::mutex> alloc_lk(alloc_mu_);
  if (!ctx_ || !ctx_->is_initialized()) {
    return (byte_size >= kGpuPageSize2M) ? kGpuPageSize2M : kGpuPageSize64K;
  }
  const uint64_t probe_sz =
      (byte_size >= kGpuPageSize2M)
          ? round_up_arena_size_for_page(byte_size, kGpuPageSize2M)
          : std::max<uint64_t>(byte_size, kGpuPageSize64K);
  size_t ps = 0;
  if (zeVirtualMemQueryPageSize(ctx_->context(), ctx_->device(), static_cast<size_t>(probe_sz),
                                &ps) == ZE_RESULT_SUCCESS &&
      ps >= 4096u) {
    return static_cast<uint64_t>(ps);
  }
  return (byte_size >= kGpuPageSize2M) ? kGpuPageSize2M : kGpuPageSize64K;
#endif
}

Result<void*> ZeArenaAllocator::alloc_device_arena(uint64_t byte_size, bool zero_fill) {
  ArenaAllocOptions opts{};
  opts.zero_fill = zero_fill;
  return allocate_arena(byte_size, opts);
}

Result<void*> ZeArenaAllocator::allocate_arena(uint64_t byte_size,
                                               bool zero_fill,
                                               const char* slab_name) {
  ArenaAllocOptions opts{};
  opts.zero_fill = zero_fill;
  opts.slab_name = slab_name;
  return allocate_arena(byte_size, opts);
}

Result<void*> ZeArenaAllocator::allocate_arena(uint64_t byte_size,
                                               const ArenaAllocOptions& opts) {
  // Host/GPU unit-test seam exercising segmented 32 MiB virtual-memory allocation, telemetry,
  // and in-place repair directly through `ZeArenaAllocator` without requiring Level Zero hardware.
  {
    std::lock_guard<std::mutex> alloc_lk(alloc_mu_);
    if (test_segment_backend_ != nullptr) {
      auto vr = validate_arena_request_bytes(byte_size);
      if (!vr.ok()) return Result<void*>::Err(vr.error(), vr.message());
      const uint64_t mapped_bytes =
          (byte_size >= kGpuPageSize2M) ? round_up_arena_size_for_page(byte_size, kGpuPageSize2M)
                                        : byte_size;
      vr = validate_arena_request_bytes(mapped_bytes);
      if (!vr.ok()) return Result<void*>::Err(vr.error(), vr.message());
      const uint64_t avail = query_host_mem_available_bytes();
      if (avail > 0) {
        auto hr = validate_mem_headroom(avail, mapped_bytes, min_headroom_bytes_);
        if (!hr.ok()) return Result<void*>::Err(hr.error(), hr.message());
      }
      const uint64_t seg_sz = std::min<uint64_t>(kVmemSegmentBytes, mapped_bytes);
      void* vptr = nullptr;
      std::vector<PhysicalSegmentHandle> segs;
      auto ar = allocate_segmented_vmem(*test_segment_backend_, mapped_bytes, seg_sz, &vptr, &segs);
      if (!ar.ok()) return Result<void*>::Err(ar.error(), ar.message());
      auto res = test_segment_backend_->make_resident(vptr, mapped_bytes);
      if (!res.ok()) {
        free_segmented_vmem(*test_segment_backend_, vptr, mapped_bytes, segs,
                            /*evict_resident=*/false);
        return Result<void*>::Err(res.error(), res.message());
      }
      DeviceAllocEntry entry{};
      entry.info.base_ptr = vptr;
      entry.info.requested_bytes = byte_size;
      entry.info.mapped_bytes = mapped_bytes;
      entry.info.page_size_bytes = (mapped_bytes >= kGpuPageSize2M) ? kGpuPageSize2M : kGpuPageSize64K;
      entry.info.resident = true;
      entry.info.prefaulted = opts.zero_fill;
      entry.info.persistent = opts.persistent;
      entry.info.used_virtual_mem = true;
      entry.vmem_segments = std::move(segs);
      entry.vmem_segment_bytes = seg_sz;
      entry.pde_leaves = test_segment_backend_->inspect_leaves(vptr, mapped_bytes);
      if (entry.pde_leaves.empty() && mapped_bytes >= kGpuPageSize2M) {
        entry.pde_leaves.assign(static_cast<size_t>(mapped_bytes / kGpuPageSize2M),
                                PdeLeafKind::Unknown);
      }
      device_allocs_[vptr] = std::move(entry);
      total_device_bytes_ += mapped_bytes;
      idle_touch_dirty_ = true;
      publish_telemetry_snapshot_locked();
      return Result<void*>::Ok(vptr);
    }
    if (ctx_ && ctx_->is_initialized() && ctx_->command_ops() &&
        ctx_->command_ops()->alloc_device != nullptr) {
      auto vr = validate_arena_request_bytes(byte_size);
      if (!vr.ok()) return Result<void*>::Err(vr.error(), vr.message());
      const uint64_t mapped_bytes =
          (byte_size >= kGpuPageSize2M) ? round_up_arena_size_for_page(byte_size, kGpuPageSize2M)
                                        : byte_size;
      vr = validate_arena_request_bytes(mapped_bytes);
      if (!vr.ok()) return Result<void*>::Err(vr.error(), vr.message());
      const size_t alignment =
          (mapped_bytes >= kGpuPageSize2M) ? static_cast<size_t>(kGpuPageSize2M) : 4096u;
      void* dptr = nullptr;
      const ZeResultCode rc = ctx_->command_ops()->alloc_device(
          ctx_->command_ops_ud(), static_cast<size_t>(mapped_bytes), alignment, &dptr);
      if (rc != kZeResultSuccess || dptr == nullptr) {
        std::ostringstream oss;
        oss << "zeMemAllocDevice(" << mapped_bytes << " B) failed rc=0x" << std::hex << rc;
        return Result<void*>::Err(classify_ze_alloc_error(rc), oss.str());
      }
      DeviceAllocEntry entry{};
      entry.info.base_ptr = dptr;
      entry.info.requested_bytes = byte_size;
      entry.info.mapped_bytes = mapped_bytes;
      entry.info.page_size_bytes =
          (mapped_bytes >= kGpuPageSize2M) ? kGpuPageSize2M : kGpuPageSize64K;
      entry.info.resident = true;
      entry.info.prefaulted = opts.zero_fill;
      entry.info.persistent = opts.persistent;
      entry.used_ops_alloc = true;
      if (mapped_bytes >= kGpuPageSize2M) {
        entry.pde_leaves.assign(static_cast<size_t>(mapped_bytes / kGpuPageSize2M),
                                PdeLeafKind::Unknown);
      }
      device_allocs_[dptr] = std::move(entry);
      total_device_bytes_ += mapped_bytes;
      idle_touch_dirty_ = true;
      publish_telemetry_snapshot_locked();
      return Result<void*>::Ok(dptr);
    }
  }
#ifndef ARCJET_ENABLE_GPU
  (void)byte_size;
  (void)opts;
  return Result<void*>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  const bool zero_fill = opts.zero_fill;
  const char* slab_name = opts.slab_name;
  std::lock_guard<std::mutex> alloc_lk(alloc_mu_);
  if (!ctx_ || !ctx_->is_initialized()) {
    return Result<void*>::Err(ErrorCode::GPU_ERROR, "ZeArenaAllocator: ZeContext not initialized");
  }
  auto vr = validate_arena_request_bytes(byte_size);
  if (!vr.ok()) return Result<void*>::Err(vr.error(), vr.message());

  const bool use_hugepages = arena_hugepages_enabled();
  uint64_t page_size = (byte_size >= kGpuPageSize2M) ? kGpuPageSize2M : kGpuPageSize64K;
  if (use_hugepages) {
    const uint64_t probe_sz =
        (byte_size >= kGpuPageSize2M)
            ? round_up_arena_size_for_page(byte_size, kGpuPageSize2M)
            : std::max<uint64_t>(byte_size, kGpuPageSize64K);
    size_t ps = 0;
    if (zeVirtualMemQueryPageSize(ctx_->context(), ctx_->device(), static_cast<size_t>(probe_sz),
                                  &ps) == ZE_RESULT_SUCCESS &&
        ps >= 4096u) {
      page_size = static_cast<uint64_t>(ps);
    }
  } else {
    page_size = kGpuPageSize64K;
  }

  uint64_t mapped_bytes = byte_size;
  if (use_hugepages && byte_size >= kGpuPageSize2M) {
    const uint64_t round_gran = std::max<uint64_t>(page_size, kGpuPageSize2M);
    mapped_bytes = round_up_arena_size_for_page(byte_size, round_gran);
  }

  vr = validate_arena_request_bytes(mapped_bytes);
  if (!vr.ok()) return Result<void*>::Err(vr.error(), vr.message());

  const uint64_t shmem_before = query_host_shmem_huge_bytes();
  void* ptr = nullptr;
  std::vector<PhysicalSegmentHandle> vmem_segments;
  uint64_t vmem_seg_bytes = 0ULL;
  bool used_vmem = false;
  bool used_hugepage_import = false;
  bool used_keeper_dmabuf = false;
  bool keeper_hit = false;
  bool keeper_already_zeroed = false;
  uint64_t keeper_shmem_huge_bytes = 0ULL;
  std::string keeper_claimed_name;

  // 1. Primary Persistent 2 MiB Path (`ARCJET_ARENA_KEEPER_SOCK`):
  // Restrict unnamed auto-leasing (`slab_name == nullptr`) to large persistent arenas
  // (`>= query_keeper_auto_min_bytes()`, default `128 MiB`) so transient Vision/scratch buffers
  // never pin permanent slabs in `arcjet-arena-keeper`, while explicit named slabs can lease any
  // `2 MiB`-aligned `<= 2 GiB` slab.
  const std::string keeper_sock = ArenaKeeperClient::configured_socket_path();
  const uint64_t keeper_min_bytes = query_keeper_auto_min_bytes();
  const char* vmem_env = std::getenv("ARCJET_ARENA_USE_VMEM");
  if (!keeper_sock.empty() &&
      should_lease_from_keeper(mapped_bytes, opts, keeper_min_bytes) &&
      !arena_hugepage_import_enabled() && !is_segmented_vmem_explicitly_forced(vmem_env)) {
    keeper_claimed_name = claim_keeper_slab_name(this, mapped_bytes, slab_name);
    if (!keeper_claimed_name.empty()) {
      auto lease_res =
          ArenaKeeperClient::lease_slab(keeper_sock, keeper_claimed_name, mapped_bytes);
      if (lease_res.ok()) {
        ArenaKeeperLease lease = lease_res.value();
        ze_external_memory_import_fd_t import_fd{};
        import_fd.stype = ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMPORT_FD;
        import_fd.pNext = nullptr;
        import_fd.flags = ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF;
        import_fd.fd = lease.dmabuf_fd;

        ze_device_mem_alloc_desc_t imp_desc{};
        imp_desc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
        imp_desc.pNext = &import_fd;
        imp_desc.flags =
            static_cast<ze_device_mem_alloc_flags_t>(ZE_DEVICE_MEM_ALLOC_FLAG_BIAS_CACHED);
        imp_desc.ordinal = 0u;

        const size_t alignment = static_cast<size_t>(std::max<uint64_t>(page_size, kGpuPageSize2M));
        const ze_result_t rc_imp = zeMemAllocDevice(ctx_->context(), &imp_desc,
                                                    static_cast<size_t>(mapped_bytes), alignment,
                                                    ctx_->device(), &ptr);
        ::close(lease.dmabuf_fd);
        lease.dmabuf_fd = -1;

        if (rc_imp == ZE_RESULT_SUCCESS && ptr != nullptr) {
          used_keeper_dmabuf = true;
          keeper_hit = lease.keeper_hit;
          keeper_already_zeroed = !lease.keeper_hit;
          keeper_shmem_huge_bytes = lease.shmem_huge_bytes;
          if (lease.page_size_bytes > page_size) {
            page_size = lease.page_size_bytes;
          }
        } else {
          ptr = nullptr;
          release_keeper_slab_name(this, keeper_claimed_name);
          keeper_claimed_name.clear();
          std::ostringstream oss;
          oss << "zeMemAllocDevice(IMPORT_FD) rc=0x" << std::hex << static_cast<uint32_t>(rc_imp);
          warn_keeper_fallback_once(oss.str());
        }
      } else {
        release_keeper_slab_name(this, keeper_claimed_name);
        keeper_claimed_name.clear();
        // Propagate hard ADR-0003 OOM headroom refusal directly rather than bypassing via fallback.
        if (lease_res.error() == ErrorCode::OUT_OF_MEMORY) {
          return Result<void*>::Err(lease_res.error(), lease_res.message());
        }
        warn_keeper_fallback_once(lease_res.message());
      }
    }
  }

  // All non-keeper local allocations MUST pass ADR-0003 host MemAvailable >= 6 GiB headroom guard.
  if (ptr == nullptr) {
    const uint64_t avail = query_host_mem_available_bytes();
    if (avail > 0) {
      auto hr = validate_mem_headroom(avail, mapped_bytes, min_headroom_bytes_);
      if (!hr.ok()) return Result<void*>::Err(hr.error(), hr.message());
    }
  }

#if defined(__linux__) && defined(MAP_HUGETLB)
  // Opt-in Zero-Reboot 2 MiB Hugepage Arena Import (`ARCJET_HUGEPAGE_IMPORT=1`).
  if (ptr == nullptr && arena_hugepage_import_enabled() && mapped_bytes >= kGpuPageSize2M &&
      (mapped_bytes % kGpuPageSize2M) == 0 && ctx_->has_external_pointer_import()) {
#if defined(MAP_HUGE_2MB)
    constexpr int kMapHuge2MB = MAP_HUGE_2MB;
#elif defined(MAP_HUGE_SHIFT)
    constexpr int kMapHuge2MB = (21 << MAP_HUGE_SHIFT);
#else
    constexpr int kMapHuge2MB = (21 << 26);
#endif
    void* hp = ::mmap(nullptr, static_cast<size_t>(mapped_bytes), PROT_READ | PROT_WRITE,
                      MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | kMapHuge2MB, -1, 0);
    if (hp != MAP_FAILED) {
      if (ctx_->import_external_pointer(hp, static_cast<size_t>(mapped_bytes))) {
        ptr = hp;
        used_hugepage_import = true;
        page_size = kGpuPageSize2M;
      } else {
        (void)::munmap(hp, static_cast<size_t>(mapped_bytes));
      }
    }
  }
#endif

  bool resident = false;

  // 32 MiB segmented zeVirtualMemMap path (default ON on `xe` for arenas >= 32 MiB; live silicon
  // proven 93.8 GB/s with ZE_PHYSICAL_MEM_FLAG_ALLOCATE_ON_DEVICE, defeating __ttm_pool_alloc's
  // 2 GiB page-order ratchet, with automatic fallback to zeMemAllocDevice(BIAS_CACHED)).
  if (ptr == nullptr && use_hugepages &&
      should_use_segmented_vmem(mapped_bytes, cached_drm_driver(), vmem_env)) {
    LevelZeroSegmentedVmemAdapter l0_vmem(ctx_);
    void* vptr = nullptr;
    std::vector<PhysicalSegmentHandle> segs;
    const uint64_t seg_sz = std::min<uint64_t>(kVmemSegmentBytes, mapped_bytes);
    auto vres = allocate_segmented_vmem(l0_vmem, mapped_bytes, seg_sz, &vptr, &segs);
    if (vres.ok() && vptr != nullptr) {
      // VMM ranges lack USM auto-residency: make resident NOW and clean up + fall back on failure!
      auto rres = l0_vmem.make_resident(vptr, mapped_bytes);
      if (rres.ok()) {
        ptr = vptr;
        vmem_segments = std::move(segs);
        vmem_seg_bytes = seg_sz;
        used_vmem = true;
        resident = true;
        page_size = std::max<uint64_t>(page_size, kGpuPageSize2M);
      } else {
        free_segmented_vmem(l0_vmem, vptr, mapped_bytes, segs, /*evict_resident=*/false);
        if (rres.error() == ErrorCode::OUT_OF_MEMORY) {
          return Result<void*>::Err(rres.error(), rres.message());
        }
        warn_vmem_fallback_once(rres.message());
      }
    } else {
      if (vres.error() == ErrorCode::OUT_OF_MEMORY) {
        return Result<void*>::Err(vres.error(), vres.message());
      }
      warn_vmem_fallback_once(vres.message());
    }
  }

  if (ptr == nullptr) {
    ze_device_mem_alloc_desc_t desc{};
    desc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
    desc.flags = (use_hugepages || mapped_bytes >= kGpuPageSize2M)
                     ? static_cast<ze_device_mem_alloc_flags_t>(ZE_DEVICE_MEM_ALLOC_FLAG_BIAS_CACHED)
                     : static_cast<ze_device_mem_alloc_flags_t>(0u);
    desc.ordinal = 0;

    const size_t alignment =
        (mapped_bytes >= kGpuPageSize2M)
            ? static_cast<size_t>(std::max<uint64_t>(page_size, kGpuPageSize2M))
            : 4096u;
    const ze_result_t rc = zeMemAllocDevice(ctx_->context(), &desc,
                                            static_cast<size_t>(mapped_bytes), alignment,
                                            ctx_->device(), &ptr);
    if (rc != ZE_RESULT_SUCCESS || ptr == nullptr) {
      std::ostringstream oss;
      oss << "zeMemAllocDevice(" << mapped_bytes << " B) failed rc=0x" << std::hex
          << static_cast<uint32_t>(rc);
      return Result<void*>::Err(classify_ze_alloc_error(static_cast<ZeResultCode>(rc)), oss.str());
    }
    ze_memory_allocation_properties_t props{};
    props.stype = ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES;
    if (zeMemGetAllocProperties(ctx_->context(), ptr, &props, nullptr) == ZE_RESULT_SUCCESS &&
        props.pageSize > 0) {
      page_size = static_cast<uint64_t>(props.pageSize);
    }
  }

  const bool auto_prefault = arena_prefault_enabled();
  if (!resident && mapped_bytes > 0) {
    const ze_result_t rc_res = zeContextMakeMemoryResident(
        ctx_->context(), ctx_->device(), ptr, static_cast<size_t>(mapped_bytes));
    if (rc_res == ZE_RESULT_SUCCESS) {
      resident = true;
    } else if (used_vmem || rc_res == ZE_RESULT_ERROR_DEVICE_LOST ||
               rc_res == ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY ||
               rc_res == ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY) {
      if (used_keeper_dmabuf) {
        release_keeper_slab_name(this, keeper_claimed_name);
      }
      if (used_hugepage_import) {
        (void)ctx_->release_imported_pointer(ptr);
#if defined(__linux__)
        (void)::munmap(ptr, static_cast<size_t>(mapped_bytes));
#endif
      } else if (used_vmem) {
        LevelZeroSegmentedVmemAdapter l0_vmem(ctx_);
        free_segmented_vmem(l0_vmem, ptr, mapped_bytes, vmem_segments, /*evict_resident=*/false);
      } else {
        zeMemFree(ctx_->context(), ptr);
      }
      return Result<void*>::Err(
          classify_ze_alloc_error(static_cast<ZeResultCode>(rc_res)),
          format_ze_error("zeContextMakeMemoryResident", static_cast<ZeResultCode>(rc_res)));
    } else {
      static std::mutex res_warn_mu;
      static bool res_warned = false;
      bool should_warn = false;
      {
        std::lock_guard<std::mutex> lk(res_warn_mu);
        if (!res_warned) {
          res_warned = true;
          should_warn = true;
        }
      }
      if (should_warn) {
        std::fprintf(stderr,
                     "[arcjet-arena] WARNING: zeContextMakeMemoryResident(%llu B) returned "
                     "rc=0x%x (continuing non-resident)\n",
                     static_cast<unsigned long long>(mapped_bytes),
                     static_cast<unsigned>(rc_res));
      }
    }
  }

  bool prefaulted = keeper_already_zeroed;
  // Always zero-fill dirty reused `keeper_hit` slabs when caller requested `zero_fill == true`
  // (e.g. `mtp_kv_arena_` / `SlotPool`), even if `ARCJET_ARENA_PREFAULT=0`.
  const bool need_gpu_zero =
      zero_fill && mapped_bytes > 0 && (keeper_hit || (auto_prefault && !keeper_already_zeroed));
  if (need_gpu_zero) {
    auto pf_res = gpu_fill_zero_locked(ptr, static_cast<size_t>(mapped_bytes));
    if (!pf_res.ok()) {
      if (resident && !used_keeper_dmabuf) {
        zeContextEvictMemory(ctx_->context(), ctx_->device(), ptr,
                             static_cast<size_t>(mapped_bytes));
      }
      if (used_keeper_dmabuf) {
        release_keeper_slab_name(this, keeper_claimed_name);
      }
      if (used_hugepage_import) {
        (void)ctx_->release_imported_pointer(ptr);
#if defined(__linux__)
        (void)::munmap(ptr, static_cast<size_t>(mapped_bytes));
#endif
      } else if (used_vmem) {
        LevelZeroSegmentedVmemAdapter l0_vmem(ctx_);
        free_segmented_vmem(l0_vmem, ptr, mapped_bytes, vmem_segments, /*evict_resident=*/false);
      } else {
        zeMemFree(ctx_->context(), ptr);
      }
      return Result<void*>::Err(pf_res.error(), pf_res.message());
    }
    prefaulted = true;
  }

  const uint64_t shmem_after = query_host_shmem_huge_bytes();
  const uint64_t local_shmem_delta =
      (shmem_after > shmem_before) ? (shmem_after - shmem_before) : 0ULL;
  const uint64_t shmem_delta = std::max(local_shmem_delta, keeper_shmem_huge_bytes);
  if (use_hugepages && shmem_delta >= kGpuPageSize2M && page_size < kGpuPageSize2M) {
    page_size = kGpuPageSize2M;
  }

  if (used_keeper_dmabuf) {
    ++keeper_import_count_;
    if (keeper_hit) ++keeper_hit_count_;
  }

  DeviceAllocEntry entry{};
  entry.info.base_ptr = ptr;
  entry.info.requested_bytes = byte_size;
  entry.info.mapped_bytes = mapped_bytes;
  entry.info.page_size_bytes = page_size;
  entry.info.shmem_huge_delta_bytes = shmem_delta;
  entry.info.resident = resident;
  entry.info.prefaulted = prefaulted;
  entry.info.persistent = opts.persistent;
  entry.info.used_virtual_mem = used_vmem;
  entry.info.used_hugepage_import = used_hugepage_import;
  entry.info.used_keeper_dmabuf = used_keeper_dmabuf;
  entry.info.keeper_hit = keeper_hit;
  entry.vmem_segments = std::move(vmem_segments);
  entry.vmem_segment_bytes = vmem_seg_bytes;
  if (mapped_bytes >= kGpuPageSize2M) {
    // Only explicit Linux 2 MiB hugetlb imports are kernel-guaranteed Page2M at allocation time;
    // all other arenas stay Unknown until measured or inspected (never blindly stamped 100%).
    entry.pde_leaves.assign(
        static_cast<size_t>(mapped_bytes / kGpuPageSize2M),
        used_hugepage_import ? PdeLeafKind::Page2M : PdeLeafKind::Unknown);
  }
  entry.shmem_before_bytes = shmem_before;
  entry.keeper_slab_name = std::move(keeper_claimed_name);

  device_allocs_[ptr] = std::move(entry);
  total_device_bytes_ += mapped_bytes;
  idle_touch_dirty_ = true;
  publish_telemetry_snapshot_locked();
  return Result<void*>::Ok(ptr);
#endif
}

Result<double> ZeArenaAllocator::measure_arena_read_gbps(const void* arena_ptr,
                                                         uint64_t arena_bytes) {
  std::lock_guard<std::mutex> alloc_lk(alloc_mu_);
  return measure_arena_read_gbps_locked(arena_ptr, arena_bytes);
}

Result<double> ZeArenaAllocator::measure_arena_read_gbps_locked(const void* arena_ptr,
                                                                uint64_t arena_bytes) {
  if (arena_ptr == nullptr) {
    return Result<double>::Err(ErrorCode::INVALID_ARGUMENT, "measure_arena_read_gbps: null ptr");
  }
  if (arena_bytes == 0ULL) {
    auto it = device_allocs_.find(const_cast<void*>(arena_ptr));
    if (it != device_allocs_.end()) arena_bytes = it->second.info.mapped_bytes;
  }
  constexpr uint64_t kMinProbeBytes = 4ULL * 1024 * 1024;
  if (arena_bytes < kMinProbeBytes) {
    return Result<double>::Err(ErrorCode::INVALID_ARGUMENT,
                               "measure_arena_read_gbps: arena smaller than 4 MiB");
  }
#ifndef ARCJET_ENABLE_GPU
  return Result<double>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  constexpr uint64_t kTargetProbeBytes = 64ULL * 1024 * 1024;
  if (!ctx_ || !ctx_->is_initialized()) {
    return Result<double>::Err(ErrorCode::GPU_ERROR, "ZeArenaAllocator: ZeContext not initialized");
  }
  const size_t copy_bytes =
      static_cast<size_t>((std::min<uint64_t>(arena_bytes, kTargetProbeBytes) / 4096ULL) * 4096ULL);
  const uint64_t avail = query_host_mem_available_bytes();
  if (avail > 0) {
    auto hr = validate_mem_headroom(avail, copy_bytes, min_headroom_bytes_);
    if (!hr.ok()) {
      return Result<double>::Err(hr.error(), hr.message());
    }
  }

  ze_device_mem_alloc_desc_t desc{};
  desc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
  desc.flags = static_cast<ze_device_mem_alloc_flags_t>(ZE_DEVICE_MEM_ALLOC_FLAG_BIAS_CACHED);
  desc.ordinal = 0u;

  void* scratch_dst = nullptr;
  ze_result_t rc = zeMemAllocDevice(ctx_->context(), &desc, copy_bytes,
                                    static_cast<size_t>(kGpuPageSize2M), ctx_->device(),
                                    &scratch_dst);
  if (rc != ZE_RESULT_SUCCESS || scratch_dst == nullptr) {
    return Result<double>::Err(
        classify_ze_alloc_error(static_cast<ZeResultCode>(rc)),
        format_ze_error("measure_arena_read_gbps: scratch zeMemAllocDevice",
                        static_cast<ZeResultCode>(rc)));
  }

  const ze_result_t rc_dst_res =
      zeContextMakeMemoryResident(ctx_->context(), ctx_->device(), scratch_dst, copy_bytes);
  if (rc_dst_res != ZE_RESULT_SUCCESS) {
    (void)zeMemFree(ctx_->context(), scratch_dst);
    return Result<double>::Err(
        classify_ze_alloc_error(static_cast<ZeResultCode>(rc_dst_res)),
        format_ze_error("measure_arena_read_gbps: scratch zeContextMakeMemoryResident",
                        static_cast<ZeResultCode>(rc_dst_res)));
  }
  const bool dst_res = true;
  auto zf = gpu_fill_zero_locked(scratch_dst, copy_bytes);
  if (!zf.ok()) {
    if (dst_res) (void)zeContextEvictMemory(ctx_->context(), ctx_->device(), scratch_dst, copy_bytes);
    (void)zeMemFree(ctx_->context(), scratch_dst);
    return Result<double>::Err(zf.error(), zf.message());
  }

  // Record a Regular Compute Command List (ADR-0001: NEVER Immediate CLs) executing NEO's
  // 8-Xe-core SIMD D2D copy from read-only `arena_ptr` into `scratch_dst`.
  ze_command_list_desc_t cl_desc{};
  cl_desc.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
  cl_desc.commandQueueGroupOrdinal = ctx_->device_info().compute_queue_ordinal;
  ze_command_list_handle_t probe_cl = nullptr;
  rc = zeCommandListCreate(ctx_->context(), ctx_->device(), &cl_desc, &probe_cl);
  if (rc != ZE_RESULT_SUCCESS || !probe_cl) {
    if (dst_res) (void)zeContextEvictMemory(ctx_->context(), ctx_->device(), scratch_dst, copy_bytes);
    (void)zeMemFree(ctx_->context(), scratch_dst);
    return Result<double>::Err(
        ErrorCode::GPU_ERROR,
        format_ze_error("measure_arena_read_gbps: zeCommandListCreate",
                        static_cast<ZeResultCode>(rc)));
  }

  ze_fence_desc_t fdesc{};
  fdesc.stype = ZE_STRUCTURE_TYPE_FENCE_DESC;
  ze_fence_handle_t probe_fence = nullptr;
  rc = zeFenceCreate(ctx_->compute_queue(), &fdesc, &probe_fence);
  if (rc != ZE_RESULT_SUCCESS || !probe_fence) {
    zeCommandListDestroy(probe_cl);
    if (dst_res) (void)zeContextEvictMemory(ctx_->context(), ctx_->device(), scratch_dst, copy_bytes);
    (void)zeMemFree(ctx_->context(), scratch_dst);
    return Result<double>::Err(
        ErrorCode::GPU_ERROR,
        format_ze_error("measure_arena_read_gbps: zeFenceCreate", static_cast<ZeResultCode>(rc)));
  }

  double best_gbps = 0.0;
  std::string probe_err;
  bool ok = true;
  rc = zeCommandListAppendMemoryCopy(probe_cl, scratch_dst, arena_ptr, copy_bytes, nullptr, 0u,
                                     nullptr);
  if (rc != ZE_RESULT_SUCCESS) {
    ok = false;
    probe_err = format_ze_error("measure_arena_read_gbps: zeCommandListAppendMemoryCopy",
                                static_cast<ZeResultCode>(rc));
  }
  if (ok) {
    rc = zeCommandListClose(probe_cl);
    if (rc != ZE_RESULT_SUCCESS) {
      ok = false;
      probe_err = format_ze_error("measure_arena_read_gbps: zeCommandListClose",
                                  static_cast<ZeResultCode>(rc));
    }
  }
  if (ok) {
    // 1 untimed warmup replay + 2 timed replays (~1.4 ms each on 64 MiB @ ~90 GB/s).
    for (int pass = 0; pass < 3; ++pass) {
      const auto t0 = std::chrono::steady_clock::now();
      rc = zeFenceReset(probe_fence);
      if (rc != ZE_RESULT_SUCCESS) {
        ok = false;
        probe_err = format_ze_error("measure_arena_read_gbps: zeFenceReset",
                                    static_cast<ZeResultCode>(rc));
        break;
      }
      rc = zeCommandQueueExecuteCommandLists(ctx_->compute_queue(), 1u, &probe_cl, probe_fence);
      if (rc != ZE_RESULT_SUCCESS) {
        ok = false;
        probe_err = format_ze_error("measure_arena_read_gbps: zeCommandQueueExecuteCommandLists",
                                    static_cast<ZeResultCode>(rc));
        break;
      }
      rc = zeFenceHostSynchronize(probe_fence, UINT64_MAX);
      if (rc != ZE_RESULT_SUCCESS) {
        ok = false;
        probe_err = format_ze_error("measure_arena_read_gbps: zeFenceHostSynchronize",
                                    static_cast<ZeResultCode>(rc));
        break;
      }
      if (pass > 0) {
        const double sec =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (sec > 0.0) {
          const double gbps = (2.0 * static_cast<double>(copy_bytes)) / (sec * 1.0e9);
          best_gbps = std::max(best_gbps, gbps);
        }
      }
    }
  }

  zeFenceDestroy(probe_fence);
  zeCommandListDestroy(probe_cl);
  if (dst_res) (void)zeContextEvictMemory(ctx_->context(), ctx_->device(), scratch_dst, copy_bytes);
  (void)zeMemFree(ctx_->context(), scratch_dst);

  if (!ok || best_gbps <= 0.0) {
    return Result<double>::Err(
        ErrorCode::GPU_ERROR,
        probe_err.empty() ? "measure_arena_read_gbps: D2D probe failed" : probe_err);
  }

  record_arena_bandwidth_locked(const_cast<void*>(arena_ptr), copy_bytes, best_gbps);
  publish_telemetry_snapshot_locked();

  const double cov_pct = hugepage_coverage_ratio_locked() * 100.0;
  const double buddy_gib =
      static_cast<double>(query_host_buddy_order9_equiv_bytes()) / (1024.0 * 1024.0 * 1024.0);
  if (best_gbps < kArenaStreamWarnThresholdGbps) {
    std::fprintf(stderr,
                 "[arcjet-arena] [WARN] Degraded GPU arena STREAM bandwidth %.2f GB/s (< %.1f GB/s "
                 "threshold; drm=%s, shmem_huge_cov=%.1f%%, buddy_2m=%.2f GiB, keeper_hit=%d)\n",
                 best_gbps, kArenaStreamWarnThresholdGbps, cached_drm_driver().c_str(), cov_pct,
                 buddy_gib, keeper_hit_count_ > 0u ? 1 : 0);
  }
  return Result<double>::Ok(best_gbps);
#endif
}

void ZeArenaAllocator::record_arena_upload_complete(void* ptr) noexcept {
  if (!ptr) return;
  std::lock_guard<std::mutex> alloc_lk(alloc_mu_);
  auto it = device_allocs_.find(ptr);
  if (it == device_allocs_.end()) return;

  const uint64_t now = query_host_shmem_huge_bytes();
  if (now > it->second.shmem_before_bytes) {
    const uint64_t local_delta = now - it->second.shmem_before_bytes;
    if (local_delta > it->second.info.shmem_huge_delta_bytes) {
      it->second.info.shmem_huge_delta_bytes = local_delta;
    }
    if (it->second.info.shmem_huge_delta_bytes >= kGpuPageSize2M &&
        it->second.info.page_size_bytes < kGpuPageSize2M) {
      it->second.info.page_size_bytes = kGpuPageSize2M;
    }
  }

#ifdef ARCJET_ENABLE_GPU
  if (!it->second.upload_recorded) {
    it->second.upload_recorded = true;
    constexpr uint64_t kProbeMinArenaBytes = 64ULL * 1024 * 1024;
    if (arena_stream_probe_enabled() && !stream_probed_arena1_ &&
        it->second.info.mapped_bytes >= kProbeMinArenaBytes) {
      const uint32_t ord = ++large_arena_uploads_;
      // Probe once on Arena 1 (ord == 2, dense-hot weights) or ord == 1 for single-arena loads;
      // avoids 13x redundant 64 MiB scratch-BO alloc/zero/copy/free cycles at model load.
      if (ord == 2u || (ord == 1u && arena_read_gbps_ <= 0.0)) {
        auto pr = measure_arena_read_gbps_locked(ptr, it->second.info.mapped_bytes);
        if (pr.ok() && ord == 2u) {
          stream_probed_arena1_ = true;
          std::fprintf(stderr,
                       "[arcjet-arena] Startup Arena 1 STREAM probe (64 MiB D2D): %.2f GB/s "
                       "(min=%.2f GB/s, pde_2m_cov=%.1f%%, drm=%s, shmem_huge_cov=%.1f%%, "
                       "buddy_2m=%.2f GiB, keeper_hit=%d)\n",
                       pr.value(), min_arena_read_gbps_, pde_2m_coverage_ratio_locked() * 100.0,
                       cached_drm_driver().c_str(), hugepage_coverage_ratio_locked() * 100.0,
                       static_cast<double>(query_host_buddy_order9_equiv_bytes()) /
                           (1024.0 * 1024.0 * 1024.0),
                       keeper_hit_count_ > 0u ? 1 : 0);
        }
      }
    }
  }
#endif
  publish_telemetry_snapshot_locked();
}

Result<uint64_t> ZeArenaAllocator::run_idle_touch() {
  std::lock_guard<std::mutex> alloc_lk(alloc_mu_);
  auto try_idle_repairs = [&]() {
    // Opportunistically repair known degraded 32 MiB VMM segments ONLY when an
    // `on_vmem_remapped_` closed-CL invalidation callback is registered (NEO 26.44 UAF guard).
    if (!on_vmem_remapped_) return;
    std::vector<void*> vmem_ptrs;
    for (const auto& kv : device_allocs_) {
      if (kv.first != nullptr && kv.second.info.persistent && kv.second.info.used_virtual_mem &&
          !kv.second.vmem_segments.empty()) {
        vmem_ptrs.push_back(kv.first);
      }
    }
    for (void* p : vmem_ptrs) {
      auto rr = repair_degraded_segments_locked(p, {}, 0ULL, 0ULL, /*max_segments_per_pass=*/4u);
      (void)rr;
    }
  };

  if (test_segment_backend_ != nullptr) {
    uint64_t count = 0ULL;
    for (const auto& kv : device_allocs_) {
      if (kv.first != nullptr && kv.second.info.persistent) ++count;
    }
    try_idle_repairs();
    ++idle_touch_runs_;
    publish_telemetry_snapshot_locked();
    return Result<uint64_t>::Ok(count);
  }
#ifndef ARCJET_ENABLE_GPU
  return Result<uint64_t>::Ok(0ULL);
#else
  if (!ctx_ || !ctx_->is_initialized()) {
    return Result<uint64_t>::Err(ErrorCode::GPU_ERROR, "ZeArenaAllocator: ZeContext not initialized");
  }

  const uint64_t min_persistent_bytes = query_keeper_auto_min_bytes();
  std::vector<std::pair<const uint8_t*, uint64_t>> targets;
  targets.reserve(device_allocs_.size());
  for (const auto& kv : device_allocs_) {
    if (kv.first != nullptr && kv.second.info.persistent &&
        (kv.second.info.used_keeper_dmabuf ||
         kv.second.info.mapped_bytes >= min_persistent_bytes)) {
      targets.emplace_back(static_cast<const uint8_t*>(kv.first), kv.second.info.mapped_bytes);
    }
  }
  if (targets.empty()) {
    return Result<uint64_t>::Ok(0ULL);
  }

  constexpr size_t kTouchBytes = 64u;
  constexpr size_t kSinkSlots = 256u;  // 16 KiB = 256 distinct 64B slots + wrap barrier
  constexpr size_t kSinkBufBytes = kSinkSlots * kTouchBytes;

  if (idle_touch_sink_dev_ == nullptr) {
    ze_device_mem_alloc_desc_t sdesc{};
    sdesc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
    sdesc.flags = static_cast<ze_device_mem_alloc_flags_t>(ZE_DEVICE_MEM_ALLOC_FLAG_BIAS_CACHED);
    sdesc.ordinal = 0u;
    const ze_result_t rc = zeMemAllocDevice(ctx_->context(), &sdesc, kSinkBufBytes, 4096u,
                                            ctx_->device(), &idle_touch_sink_dev_);
    if (rc != ZE_RESULT_SUCCESS || idle_touch_sink_dev_ == nullptr) {
      idle_touch_sink_dev_ = nullptr;
      return Result<uint64_t>::Err(
          classify_ze_alloc_error(static_cast<ZeResultCode>(rc)),
          format_ze_error("zeMemAllocDevice(idle_touch)", static_cast<ZeResultCode>(rc)));
    }
  }
  auto destroy_idle_touch_handles = [&]() noexcept {
    if (idle_touch_fence_) {
      zeFenceDestroy(idle_touch_fence_);
      idle_touch_fence_ = nullptr;
    }
    if (idle_touch_cl_) {
      zeCommandListDestroy(idle_touch_cl_);
      idle_touch_cl_ = nullptr;
    }
    idle_touch_dirty_ = true;
  };
  if (idle_touch_cl_ == nullptr) {
    // Regular Compute Command List ONLY (ADR-0001: NEVER zeCommandListCreateImmediate!).
    ze_command_list_desc_t cl_desc{};
    cl_desc.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
    cl_desc.commandQueueGroupOrdinal = ctx_->device_info().compute_queue_ordinal;
    const ze_result_t rc =
        zeCommandListCreate(ctx_->context(), ctx_->device(), &cl_desc, &idle_touch_cl_);
    if (rc != ZE_RESULT_SUCCESS || idle_touch_cl_ == nullptr) {
      idle_touch_cl_ = nullptr;
      return Result<uint64_t>::Err(
          ErrorCode::GPU_ERROR,
          format_ze_error("zeCommandListCreate(idle_touch)", static_cast<ZeResultCode>(rc)));
    }
    idle_touch_dirty_ = true;
  }
  if (idle_touch_fence_ == nullptr) {
    ze_fence_desc_t fdesc{};
    fdesc.stype = ZE_STRUCTURE_TYPE_FENCE_DESC;
    const ze_result_t rc = zeFenceCreate(ctx_->compute_queue(), &fdesc, &idle_touch_fence_);
    if (rc != ZE_RESULT_SUCCESS || idle_touch_fence_ == nullptr) {
      idle_touch_fence_ = nullptr;
      destroy_idle_touch_handles();
      return Result<uint64_t>::Err(
          ErrorCode::GPU_ERROR,
          format_ze_error("zeFenceCreate(idle_touch)", static_cast<ZeResultCode>(rc)));
    }
  }

  if (idle_touch_dirty_) {
    std::sort(targets.begin(), targets.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    ze_result_t rc = zeCommandListReset(idle_touch_cl_);
    if (rc != ZE_RESULT_SUCCESS) {
      destroy_idle_touch_handles();
      return Result<uint64_t>::Err(
          ErrorCode::GPU_ERROR,
          format_ze_error("zeCommandListReset(idle_touch)", static_cast<ZeResultCode>(rc)));
    }
    size_t sink_slot = 0u;
    for (const auto& t : targets) {
      const uint64_t num_2m = t.second / kGpuPageSize2M;
      const uint64_t idxs[4] = {0ULL, num_2m / 3ULL, (2ULL * num_2m) / 3ULL,
                                (num_2m > 0ULL) ? (num_2m - 1ULL) : 0ULL};
      uint64_t prev_idx = std::numeric_limits<uint64_t>::max();
      for (uint64_t idx : idxs) {
        if (idx == prev_idx) continue;
        prev_idx = idx;
        const uint64_t byte_off = idx * kGpuPageSize2M;
        if (byte_off + kTouchBytes > t.second) continue;
        if (sink_slot > 0u && (sink_slot & (kSinkSlots - 1u)) == 0u) {
          rc = zeCommandListAppendBarrier(idle_touch_cl_, nullptr, 0u, nullptr);
          if (rc != ZE_RESULT_SUCCESS) {
            destroy_idle_touch_handles();
            return Result<uint64_t>::Err(
                ErrorCode::GPU_ERROR,
                format_ze_error("zeCommandListAppendBarrier(idle_touch)",
                                static_cast<ZeResultCode>(rc)));
          }
        }
        void* dst_slot = static_cast<uint8_t*>(idle_touch_sink_dev_) +
                         ((sink_slot++ & (kSinkSlots - 1u)) * kTouchBytes);
        rc = zeCommandListAppendMemoryCopy(idle_touch_cl_, dst_slot, t.first + byte_off,
                                           kTouchBytes, nullptr, 0u, nullptr);
        if (rc != ZE_RESULT_SUCCESS) {
          destroy_idle_touch_handles();
          return Result<uint64_t>::Err(
              ErrorCode::GPU_ERROR,
              format_ze_error("zeCommandListAppendMemoryCopy(idle_touch)",
                              static_cast<ZeResultCode>(rc)));
        }
      }
    }
    rc = zeCommandListClose(idle_touch_cl_);
    if (rc != ZE_RESULT_SUCCESS) {
      destroy_idle_touch_handles();
      return Result<uint64_t>::Err(
          ErrorCode::GPU_ERROR,
          format_ze_error("zeCommandListClose(idle_touch)", static_cast<ZeResultCode>(rc)));
    }
    idle_touch_dirty_ = false;
  }

  ze_result_t rc = zeFenceReset(idle_touch_fence_);
  if (rc != ZE_RESULT_SUCCESS) {
    destroy_idle_touch_handles();
    return Result<uint64_t>::Err(
        ErrorCode::GPU_ERROR,
        format_ze_error("zeFenceReset(idle_touch)", static_cast<ZeResultCode>(rc)));
  }
  rc = zeCommandQueueExecuteCommandLists(ctx_->compute_queue(), 1u, &idle_touch_cl_,
                                         idle_touch_fence_);
  if (rc != ZE_RESULT_SUCCESS) {
    destroy_idle_touch_handles();
    return Result<uint64_t>::Err(
        ErrorCode::GPU_ERROR,
        format_ze_error("zeCommandQueueExecuteCommandLists(idle_touch)",
                        static_cast<ZeResultCode>(rc)));
  }
  rc = zeFenceHostSynchronize(idle_touch_fence_, UINT64_MAX);
  if (rc != ZE_RESULT_SUCCESS) {
    destroy_idle_touch_handles();
    return Result<uint64_t>::Err(
        ErrorCode::GPU_ERROR,
        format_ze_error("zeFenceHostSynchronize(idle_touch)", static_cast<ZeResultCode>(rc)));
  }

  ++idle_touch_runs_;
  try_idle_repairs();
  publish_telemetry_snapshot_locked();
  return Result<uint64_t>::Ok(static_cast<uint64_t>(targets.size()));
#endif
}

const ArenaPageInfo* ZeArenaAllocator::get_arena_info(const void* ptr) const noexcept {
  if (!ptr) return nullptr;
  std::lock_guard<std::mutex> alloc_lk(alloc_mu_);
  auto it = device_allocs_.find(const_cast<void*>(ptr));
  if (it == device_allocs_.end()) return nullptr;
  return &it->second.info;
}

std::vector<ArenaPageInfo> ZeArenaAllocator::list_arena_infos() const {
  std::lock_guard<std::mutex> alloc_lk(alloc_mu_);
  std::vector<ArenaPageInfo> out;
  out.reserve(device_allocs_.size());
  for (const auto& kv : device_allocs_) {
    out.push_back(kv.second.info);
  }
  return out;
}

uint64_t ZeArenaAllocator::total_device_bytes() const noexcept {
  std::lock_guard<std::mutex> alloc_lk(alloc_mu_);
  return total_device_bytes_;
}

uint64_t ZeArenaAllocator::total_persistent_device_bytes() const noexcept {
  std::lock_guard<std::mutex> alloc_lk(alloc_mu_);
  uint64_t total = 0ULL;
  for (const auto& kv : device_allocs_) {
    if (kv.second.info.persistent) {
      total += kv.second.info.mapped_bytes;
    }
  }
  return total;
}

uint64_t ZeArenaAllocator::total_shmem_huge_bytes() const noexcept {
  std::lock_guard<std::mutex> alloc_lk(alloc_mu_);
  return total_shmem_huge_bytes_locked();
}

uint64_t ZeArenaAllocator::imported_hugepage_bytes() const noexcept {
  std::lock_guard<std::mutex> alloc_lk(alloc_mu_);
  return imported_hugepage_bytes_locked();
}

double ZeArenaAllocator::hugepage_coverage_ratio() const noexcept {
  std::lock_guard<std::mutex> alloc_lk(alloc_mu_);
  return hugepage_coverage_ratio_locked();
}

double ZeArenaAllocator::pde_2m_coverage_ratio() const noexcept {
  std::lock_guard<std::mutex> alloc_lk(alloc_mu_);
  return pde_2m_coverage_ratio_locked();
}

double ZeArenaAllocator::arena_read_gbps() const noexcept {
  std::lock_guard<std::mutex> alloc_lk(alloc_mu_);
  return arena_read_gbps_;
}

double ZeArenaAllocator::min_arena_read_gbps() const noexcept {
  std::lock_guard<std::mutex> alloc_lk(alloc_mu_);
  return min_arena_read_gbps_;
}

uint64_t ZeArenaAllocator::vmem_repaired_segments() const noexcept {
  std::lock_guard<std::mutex> alloc_lk(alloc_mu_);
  return vmem_repaired_segments_;
}

void ZeArenaAllocator::set_segment_backend_for_test(PhysicalSegmentBackend* backend) noexcept {
  std::lock_guard<std::mutex> alloc_lk(alloc_mu_);
  test_segment_backend_ = backend;
}

void ZeArenaAllocator::set_vmem_remap_callback(VmemRemapCallback cb) noexcept {
  std::lock_guard<std::mutex> alloc_lk(alloc_mu_);
  on_vmem_remapped_ = std::move(cb);
}

void ZeArenaAllocator::record_arena_bandwidth_for_test(void* arena_ptr,
                                                       uint64_t probed_bytes,
                                                       double measured_gbps) noexcept {
  std::lock_guard<std::mutex> alloc_lk(alloc_mu_);
  record_arena_bandwidth_locked(arena_ptr, probed_bytes, measured_gbps);
  publish_telemetry_snapshot_locked();
}

Result<uint32_t> ZeArenaAllocator::repair_degraded_segments(
    void* arena_ptr,
    const std::vector<PdeLeafKind>& observed_leaves,
    uint64_t mem_available_bytes_override,
    uint64_t buddy_2m_bytes_override,
    uint32_t max_segments_per_pass) {
  std::lock_guard<std::mutex> alloc_lk(alloc_mu_);
  return repair_degraded_segments_locked(arena_ptr, observed_leaves, mem_available_bytes_override,
                                         buddy_2m_bytes_override, max_segments_per_pass);
}

Result<uint32_t> ZeArenaAllocator::repair_degraded_segments_locked(
    void* arena_ptr,
    const std::vector<PdeLeafKind>& observed_leaves,
    uint64_t mem_available_bytes_override,
    uint64_t buddy_2m_bytes_override,
    uint32_t max_segments_per_pass) {
  auto it = device_allocs_.find(arena_ptr);
  if (it == device_allocs_.end()) {
    return Result<uint32_t>::Err(ErrorCode::INVALID_ARGUMENT,
                                 "repair_degraded_segments: unknown arena pointer");
  }
  auto& entry = it->second;
  if (!observed_leaves.empty()) {
    entry.pde_leaves = observed_leaves;
  }
  if (!entry.info.used_virtual_mem || entry.vmem_segments.empty() ||
      entry.vmem_segment_bytes == 0ULL) {
    publish_telemetry_snapshot_locked();
    return Result<uint32_t>::Ok(0u);
  }

  const uint64_t avail = (mem_available_bytes_override > 0ULL) ? mem_available_bytes_override
                                                               : query_host_mem_available_bytes();
  const uint64_t buddy = (buddy_2m_bytes_override > 0ULL) ? buddy_2m_bytes_override
                                                          : query_host_buddy_order9_equiv_bytes();
  const SegmentRepairPlan plan = plan_segment_repairs(
      entry.pde_leaves, entry.vmem_segment_bytes, avail, min_headroom_bytes_, buddy,
      max_segments_per_pass);
  if (plan.skipped_for_headroom) {
    publish_telemetry_snapshot_locked();
    return Result<uint32_t>::Err(
        ErrorCode::OUT_OF_MEMORY,
        "repair_degraded_segments: skipped to preserve ADR-0003 >= 6 GiB headroom");
  }
  if (plan.skipped_for_buddy || plan.segments_to_repair.empty()) {
    publish_telemetry_snapshot_locked();
    return Result<uint32_t>::Ok(0u);
  }

  // NEO 26.44 closed-CL UAF guard: NEVER destroy `old_phys` on a live arena unless the caller
  // registered an `on_vmem_remapped` callback that drains queues and invalidates all cached closed
  // command lists referencing `old_phys`! Without a callback, report degraded telemetry honestly.
  if (!on_vmem_remapped_) {
    static std::mutex warn_mu;
    static bool warned = false;
    bool should_warn = false;
    {
      std::lock_guard<std::mutex> lk(warn_mu);
      if (!warned) {
        warned = true;
        should_warn = true;
      }
    }
    if (should_warn) {
      std::fprintf(stderr,
                   "[arcjet-arena] NOTE: %zu degraded 32 MiB VMM segment(s) detected, but "
                   "on_vmem_remapped callback is not registered; skipping old_phys destruction "
                   "to guard against NEO 26.44 closed-CL UAF\n",
                   plan.segments_to_repair.size());
    }
    publish_telemetry_snapshot_locked();
    return Result<uint32_t>::Ok(0u);
  }

  PhysicalSegmentBackend* backend = test_segment_backend_;
#ifdef ARCJET_ENABLE_GPU
  LevelZeroSegmentedVmemAdapter l0_vmem(ctx_);
  if (backend == nullptr) {
    if (!ctx_ || !ctx_->is_initialized()) {
      return Result<uint32_t>::Err(ErrorCode::GPU_ERROR, "ZeContext not initialized");
    }
    backend = &l0_vmem;
  }
#else
  if (backend == nullptr) {
    return Result<uint32_t>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
  }
#endif

  const VmemRemapCallback combined_cb = [&](void* base_va, uint64_t seg_offset,
                                            uint64_t seg_bytes) -> Result<void> {
    // Invalidate ZeArenaAllocator's own cached closed idle-touch CL before caller invalidation.
    invalidate_idle_touch_cl_locked();
    return on_vmem_remapped_(base_va, seg_offset, seg_bytes);
  };

  uint32_t repaired = 0u;
  const size_t regs_per_seg = static_cast<size_t>(entry.vmem_segment_bytes / kPdeRegionBytes);
  for (uint32_t seg_idx : plan.segments_to_repair) {
    if (seg_idx >= entry.vmem_segments.size()) continue;
    uint64_t seg_offset = 0ULL;
    for (uint32_t i = 0; i < seg_idx; ++i) seg_offset += entry.vmem_segments[i].bytes;
    auto rr = repair_vmem_segment_inplace(*backend, arena_ptr, seg_offset,
                                          &entry.vmem_segments[seg_idx], entry.info.resident,
                                          avail, min_headroom_bytes_, combined_cb);
    if (!rr.ok()) {
      publish_telemetry_snapshot_locked();
      if (repaired > 0u) return Result<uint32_t>::Ok(repaired);
      return Result<uint32_t>::Err(rr.error(), rr.message());
    }
    ++repaired;
    ++vmem_repaired_segments_;
    const size_t start_reg = static_cast<size_t>(seg_idx) * regs_per_seg;
    for (size_t r = 0; r < regs_per_seg && start_reg + r < entry.pde_leaves.size(); ++r) {
      entry.pde_leaves[start_reg + r] = PdeLeafKind::Page2M;
    }
  }
  const auto refreshed = backend->inspect_leaves(arena_ptr, entry.info.mapped_bytes);
  if (!refreshed.empty()) {
    entry.pde_leaves = refreshed;
  }
  publish_telemetry_snapshot_locked();
  return Result<uint32_t>::Ok(repaired);
}

bool ZeArenaAllocator::keeper_hit() const noexcept {
  std::lock_guard<std::mutex> alloc_lk(alloc_mu_);
  return keeper_hit_count_ > 0u;
}

uint64_t ZeArenaAllocator::keeper_hits() const noexcept {
  std::lock_guard<std::mutex> alloc_lk(alloc_mu_);
  return keeper_hit_count_;
}

uint64_t ZeArenaAllocator::keeper_imports() const noexcept {
  std::lock_guard<std::mutex> alloc_lk(alloc_mu_);
  return keeper_import_count_;
}

uint64_t ZeArenaAllocator::idle_touch_runs() const noexcept {
  std::lock_guard<std::mutex> alloc_lk(alloc_mu_);
  return idle_touch_runs_;
}

uint64_t ZeArenaAllocator::total_host_handoff_bytes() const noexcept {
  std::lock_guard<std::mutex> alloc_lk(alloc_mu_);
  return total_host_bytes_;
}

uint64_t ZeArenaAllocator::min_host_headroom_bytes() const noexcept {
  std::lock_guard<std::mutex> alloc_lk(alloc_mu_);
  return min_headroom_bytes_;
}

Result<void*> ZeArenaAllocator::alloc_host_handoff(uint64_t byte_size) {
#ifndef ARCJET_ENABLE_GPU
  (void)byte_size;
  return Result<void*>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  std::lock_guard<std::mutex> alloc_lk(alloc_mu_);
  if (!ctx_ || !ctx_->is_initialized()) {
    return Result<void*>::Err(ErrorCode::GPU_ERROR, "ZeArenaAllocator: ZeContext not initialized");
  }
  auto vr = validate_host_handoff_bytes(total_host_bytes_, byte_size);
  if (!vr.ok()) return Result<void*>::Err(vr.error(), vr.message());

  ze_host_mem_alloc_desc_t desc{};
  desc.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC;
  desc.flags = 0;

  void* ptr = nullptr;
  const size_t alignment = (byte_size >= 4096u) ? 4096u : 64u;
  const ze_result_t rc =
      zeMemAllocHost(ctx_->context(), &desc, static_cast<size_t>(byte_size), alignment, &ptr);
  if (rc != ZE_RESULT_SUCCESS || ptr == nullptr) {
    std::ostringstream oss;
    oss << "zeMemAllocHost(" << byte_size << " B) failed rc=0x" << std::hex
        << static_cast<uint32_t>(rc);
    return Result<void*>::Err(classify_ze_alloc_error(static_cast<ZeResultCode>(rc)), oss.str());
  }

  host_allocs_[ptr] = byte_size;
  total_host_bytes_ += byte_size;
  return Result<void*>::Ok(ptr);
#endif
}

void ZeArenaAllocator::free_device_arena(void* ptr) noexcept {
  if (!ptr) return;
  std::lock_guard<std::mutex> alloc_lk(alloc_mu_);
  auto it = device_allocs_.find(ptr);
  if (it == device_allocs_.end()) return;
  const auto& e = it->second;
  if (e.used_ops_alloc) {
    if (ctx_ && ctx_->command_ops() && ctx_->command_ops()->free_device) {
      (void)ctx_->command_ops()->free_device(ctx_->command_ops_ud(), ptr);
    }
  } else if (test_segment_backend_ != nullptr && e.info.used_virtual_mem && !e.vmem_segments.empty()) {
    free_segmented_vmem(*test_segment_backend_, ptr, e.info.mapped_bytes, e.vmem_segments,
                        e.info.resident);
  }
#ifdef ARCJET_ENABLE_GPU
  if (!e.used_ops_alloc && ctx_ && ctx_->context()) {
    if (e.info.used_virtual_mem && !e.vmem_segments.empty()) {
      if (test_segment_backend_ == nullptr) {
        LevelZeroSegmentedVmemAdapter l0_vmem(ctx_);
        free_segmented_vmem(l0_vmem, ptr, e.info.mapped_bytes, e.vmem_segments, e.info.resident);
      }
    } else {
      if (e.info.resident && !e.info.used_keeper_dmabuf && ctx_->device()) {
        zeContextEvictMemory(ctx_->context(), ctx_->device(), ptr,
                             static_cast<size_t>(e.info.mapped_bytes));
      }
      if (e.info.used_hugepage_import) {
        (void)ctx_->release_imported_pointer(ptr);
#if defined(__linux__)
        (void)::munmap(ptr, static_cast<size_t>(e.info.mapped_bytes));
#endif
      } else {
        zeMemFree(ctx_->context(), ptr);
      }
    }
  }
  if (!e.keeper_slab_name.empty()) {
    release_keeper_slab_name(this, e.keeper_slab_name);
  }
#endif
  total_device_bytes_ -= e.info.mapped_bytes;
  device_allocs_.erase(it);
  idle_touch_dirty_ = true;
  publish_telemetry_snapshot_locked();
}

void ZeArenaAllocator::free_persistent_arenas() noexcept {
  std::vector<void*> to_free_dev;
  std::vector<void*> to_free_host;
  {
    std::lock_guard<std::mutex> alloc_lk(alloc_mu_);
    for (const auto& kv : device_allocs_) {
      if (kv.second.info.persistent) to_free_dev.push_back(kv.first);
    }
    for (const auto& kv : host_allocs_) {
      to_free_host.push_back(kv.first);
    }
  }
  for (void* p : to_free_dev) free_device_arena(p);
  for (void* p : to_free_host) free_host_handoff(p);
}

void ZeArenaAllocator::free_host_handoff(void* ptr) noexcept {
  if (!ptr) return;
  std::lock_guard<std::mutex> alloc_lk(alloc_mu_);
  auto it = host_allocs_.find(ptr);
  if (it == host_allocs_.end()) return;
#ifdef ARCJET_ENABLE_GPU
  if (ctx_ && ctx_->context()) {
    zeMemFree(ctx_->context(), ptr);
  }
#endif
  total_host_bytes_ -= it->second;
  host_allocs_.erase(it);
}

Result<void> ZeArenaAllocator::upload_to_device(void* dst_dev, const void* src_host, size_t bytes) {
  ZeContext* ctx = nullptr;
  {
    std::lock_guard<std::mutex> alloc_lk(alloc_mu_);
    ctx = ctx_;
  }
  if (!ctx) return Result<void>::Err(ErrorCode::GPU_ERROR, "Null ZeContext");
  return ctx->copy_sync(dst_dev, src_host, bytes);
}

Result<void> ZeArenaAllocator::download_from_device(void* dst_host, const void* src_dev,
                                                    size_t bytes) {
  ZeContext* ctx = nullptr;
  {
    std::lock_guard<std::mutex> alloc_lk(alloc_mu_);
    ctx = ctx_;
  }
  if (!ctx) return Result<void>::Err(ErrorCode::GPU_ERROR, "Null ZeContext");
  return ctx->copy_sync(dst_host, src_dev, bytes);
}

Result<void> ZeArenaAllocator::upload_to_device_on_compute(void* dst_dev,
                                                           const void* src_host,
                                                           size_t bytes) {
  ZeContext* ctx = nullptr;
  {
    std::lock_guard<std::mutex> alloc_lk(alloc_mu_);
    ctx = ctx_;
  }
  if (!ctx) return Result<void>::Err(ErrorCode::GPU_ERROR, "Null ZeContext");
  return ctx->copy_sync_on_compute(dst_dev, src_host, bytes);
}

Result<void> ZeArenaAllocator::download_from_device_on_compute(void* dst_host,
                                                               const void* src_dev,
                                                               size_t bytes) {
  ZeContext* ctx = nullptr;
  {
    std::lock_guard<std::mutex> alloc_lk(alloc_mu_);
    ctx = ctx_;
  }
  if (!ctx) return Result<void>::Err(ErrorCode::GPU_ERROR, "Null ZeContext");
  return ctx->copy_sync_on_compute(dst_host, src_dev, bytes);
}

Result<void> ZeArenaAllocator::copy_device(void* dst_dev, const void* src_dev, size_t bytes) {
  ZeContext* ctx = nullptr;
  {
    std::lock_guard<std::mutex> alloc_lk(alloc_mu_);
    ctx = ctx_;
  }
  if (!ctx) return Result<void>::Err(ErrorCode::GPU_ERROR, "Null ZeContext");
  if (bytes == 0) return Result<void>::Ok();
  return ctx->copy_sync(dst_dev, src_dev, bytes);
}

Result<void> ZeArenaAllocator::copy_zero_fallback_locked(void* dst_dev, size_t bytes) {
  if (!ctx_) return Result<void>::Err(ErrorCode::GPU_ERROR, "Null ZeContext");
  if (bytes == 0) return Result<void>::Ok();
  constexpr size_t kChunk = 4ULL * 1024 * 1024;
  std::vector<uint8_t> zeros(std::min(bytes, kChunk), 0);
  auto* dst_bytes = static_cast<uint8_t*>(dst_dev);
  size_t off = 0;
  while (off < bytes) {
    const size_t n = std::min(bytes - off, zeros.size());
    auto r = ctx_->copy_sync_on_compute(dst_bytes + off, zeros.data(), n);
    if (!r.ok()) return r;
    off += n;
  }
  return Result<void>::Ok();
}

Result<void> ZeArenaAllocator::gpu_fill_zero_locked(void* dst_dev, size_t bytes) {
  if (!ctx_ || !ctx_->is_initialized()) {
    return Result<void>::Err(ErrorCode::GPU_ERROR, "ZeArenaAllocator: ZeContext not initialized");
  }
  const ZeCommandOps* ops = ctx_->command_ops();
  if (ops == nullptr) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
  }
  void* ud = ctx_->command_ops_ud();
  if (bytes == 0) return Result<void>::Ok();

  auto destroy_prefault_handles = [&]() noexcept {
    if (prefault_fence_opaque_ != nullptr) {
      if (ops->destroy_fence) (void)ops->destroy_fence(ud, prefault_fence_opaque_);
      prefault_fence_opaque_ = nullptr;
    }
    if (prefault_cl_opaque_ != nullptr) {
      if (ops->destroy_cmd_list) (void)ops->destroy_cmd_list(ud, prefault_cl_opaque_);
      prefault_cl_opaque_ = nullptr;
    }
  };

  auto fail_and_fallback = [&](const char* call, ZeResultCode rc) -> Result<void> {
    destroy_prefault_handles();
    const std::string primary = format_ze_error(call, rc);
    std::fprintf(stderr,
                 "[arcjet-arena] WARNING: %s; tearing down prefault handles and falling back to "
                 "compute_queue chunked zero copy\n",
                 primary.c_str());
    auto fb = copy_zero_fallback_locked(dst_dev, bytes);
    if (fb.ok()) return Result<void>::Ok();
    return Result<void>::Err(ErrorCode::GPU_ERROR, primary + "; fallback: " + fb.message());
  };

  // Unconditionally execute synchronous prefault / zero-fill on `compute_queue` (`CCS0`),
  // never on `copy_queue` (`BCS0`).
  if (!prefault_cl_opaque_) {
    const ZeResultCode rc =
        ops->create_cmd_list(ud, ctx_->device_info().compute_queue_ordinal, &prefault_cl_opaque_);
    if (rc != kZeResultSuccess || !prefault_cl_opaque_) {
      prefault_cl_opaque_ = nullptr;
      return fail_and_fallback("zeCommandListCreate(prefault)", rc);
    }
  }
  if (!prefault_fence_opaque_) {
    const ZeResultCode rc =
        ops->create_fence(ud, ctx_->compute_queue_opaque(), &prefault_fence_opaque_);
    if (rc != kZeResultSuccess || !prefault_fence_opaque_) {
      prefault_fence_opaque_ = nullptr;
      return fail_and_fallback("zeFenceCreate(prefault)", rc);
    }
  }

  ZeResultCode rc = ops->reset_cmd_list(ud, prefault_cl_opaque_);
  if (rc != kZeResultSuccess) {
    return fail_and_fallback("zeCommandListReset(prefault)", rc);
  }
  const uint8_t zero_byte = 0u;
  rc = ops->append_memory_fill(ud, prefault_cl_opaque_, dst_dev, &zero_byte, sizeof(zero_byte),
                               bytes);
  if (rc == kZeResultErrorUnsupportedFeature || rc == kZeResultErrorUnsupportedSize) {
    destroy_prefault_handles();
    return copy_zero_fallback_locked(dst_dev, bytes);
  }
  if (rc != kZeResultSuccess) {
    return fail_and_fallback("zeCommandListAppendMemoryFill(prefault)", rc);
  }
  rc = ops->close_cmd_list(ud, prefault_cl_opaque_);
  if (rc != kZeResultSuccess) {
    return fail_and_fallback("zeCommandListClose(prefault)", rc);
  }
  rc = ops->reset_fence(ud, prefault_fence_opaque_);
  if (rc != kZeResultSuccess) {
    return fail_and_fallback("zeFenceReset(prefault)", rc);
  }
  rc = ops->execute_cmd_lists(ud, ctx_->compute_queue_opaque(), prefault_cl_opaque_,
                              prefault_fence_opaque_);
  if (rc != kZeResultSuccess) {
    return fail_and_fallback("zeCommandQueueExecuteCommandLists(prefault)", rc);
  }
  rc = ops->fence_host_sync(ud, prefault_fence_opaque_, UINT64_MAX);
  if (rc != kZeResultSuccess) {
    return fail_and_fallback("zeFenceHostSynchronize(prefault)", rc);
  }
  return Result<void>::Ok();
}

Result<void> ZeArenaAllocator::zero_device(void* dst_dev, size_t bytes) {
  std::lock_guard<std::mutex> alloc_lk(alloc_mu_);
  if (!ctx_) return Result<void>::Err(ErrorCode::GPU_ERROR, "Null ZeContext");
  if (bytes == 0) return Result<void>::Ok();
  if (ctx_->command_ops() != nullptr) {
    return gpu_fill_zero_locked(dst_dev, bytes);
  }
  return copy_zero_fallback_locked(dst_dev, bytes);
}

}  // namespace arcjet::runtime
