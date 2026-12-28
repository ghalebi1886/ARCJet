#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string_view>
#include <thread>
#include <vector>

#include "arcjet/types.h"
#include "hetero_sync.h"
#include "ze_arena.h"

namespace arcjet::runtime {

/// Standard 2 MiB Transparent Hugepage alignment for CPU partial-expert weight slabs.
inline constexpr size_t kCpuMoeThpAlignBytes = 2ULL * 1024 * 1024;

/// Default maximum P-core worker threads on Arrow Lake-H (`cpu0..5`, excluding L3-less `cpu14..15`).
inline constexpr uint32_t kCpuMoeDefaultMaxPCores = 6;

/// Runtime SIMD instruction set selection for `CpuMoeWorker`.
enum class CpuMoeIsa : uint8_t {
  kAuto = 0,
  kScalar = 1,
  kAvx2 = 2,
  kAvxVnni = 3,
};

/// Detect highest supported SIMD ISA on the running CPU (`AVX-VNNI` -> `AVX2` -> `Scalar`).
CpuMoeIsa detect_best_cpu_moe_isa() noexcept;

/// Return true if the running CPU hardware and OS support `isa`.
bool cpu_supports_moe_isa(CpuMoeIsa isa) noexcept;

/// Human-readable name for `isa`.
const char* cpu_moe_isa_name(CpuMoeIsa isa) noexcept;

/// Parse a Linux sysfs CPU list (e.g. `"0-5"`, `"0-3,8-9\n"`) into sorted unique CPU IDs.
std::vector<uint32_t> parse_linux_cpulist(std::string_view text);

/// Filter candidate CPUs strictly to P-cores (`<= max_pcores`), explicitly excluding Arrow Lake-H
/// L3-less SoC LPE cores (`cpu14..15` on 16-CPU topologies).
std::vector<uint32_t> filter_pcore_cpus(const std::vector<uint32_t>& candidate_cpus,
                                        uint32_t total_logical_cpus,
                                        uint32_t max_pcores = kCpuMoeDefaultMaxPCores);

/// Discover P-core CPU IDs on the running host (`/sys/devices/cpu_core/cpus` on Linux,
/// intersected with process affinity mask, strictly excluding `cpu14..15`).
std::vector<uint32_t> discover_host_pcore_cpus(uint32_t max_pcores = kCpuMoeDefaultMaxPCores);

/// RAII 2 MiB-aligned THP host weight slab guarded by ADR-0003 `>= 6 GiB` `MemAvailable` check.
class ThpWeightSlab {
 public:
  ThpWeightSlab() noexcept = default;
  ~ThpWeightSlab() noexcept { release(); }

  ThpWeightSlab(const ThpWeightSlab&) = delete;
  ThpWeightSlab& operator=(const ThpWeightSlab&) = delete;

  ThpWeightSlab(ThpWeightSlab&& other) noexcept;
  ThpWeightSlab& operator=(ThpWeightSlab&& other) noexcept;

  /// Allocate `bytes` rounded up to `2 MiB` alignment. If `simulated_mem_available_bytes > 0`,
  /// validates headroom against that value; otherwise queries live `/proc/meminfo` `MemAvailable`.
  Result<void> allocate(size_t bytes,
                        uint64_t min_host_headroom_bytes = kDefaultMinHostHeadroomBytes,
                        uint64_t simulated_mem_available_bytes = 0);
  void release() noexcept;

  uint8_t* data() noexcept { return static_cast<uint8_t*>(ptr_); }
  const uint8_t* data() const noexcept { return static_cast<const uint8_t*>(ptr_); }
  size_t size() const noexcept { return requested_bytes_; }
  size_t mapped_bytes() const noexcept { return mapped_bytes_; }
  bool is_thp_advised() const noexcept { return thp_advised_; }

 private:
  void* ptr_ = nullptr;
  size_t requested_bytes_ = 0;
  size_t mapped_bytes_ = 0;
  bool thp_advised_ = false;
};

/// Model-agnostic view of packed `.arcjet` 3D routed expert weights (`gate`, `up`, `down`).
/// Supports both contiguous per-tensor `[num_experts, ...]` storage (`expert_stride_bytes == 0`
/// or `per_expert_bytes`) and interleaved per-expert `[gate_e, up_e, down_e]` joint-stride storage.
struct PackedExpertTripletView {
  const void* gate_data = nullptr;        ///< `[num_experts, total_inter, hidden_size]`
  const void* up_data = nullptr;          ///< `[num_experts, total_inter, hidden_size]`
  const void* down_data = nullptr;        ///< `[num_experts, hidden_size, total_inter]`
  uint64_t gate_expert_stride_bytes = 0;  ///< `0` = contiguous `per_expert_bytes`
  uint64_t up_expert_stride_bytes = 0;
  uint64_t down_expert_stride_bytes = 0;
  ArcjetDType gate_up_dtype = ArcjetDType::W4_XE;
  ArcjetDType down_dtype = ArcjetDType::W4_XE;
  uint16_t gate_up_group_size = 32;
  uint16_t down_group_size = 32;
  bool gate_up_has_zero_point = false;
  bool down_has_zero_point = false;
  uint32_t num_experts = 0;
  uint32_t hidden_size = 0;
  uint32_t total_intermediate_size = 0;
};

/// Model-agnostic view of an optional shared expert (`[shared_inter, hidden_size]` + optional
/// FP32 scalar sigmoid gate vector `[hidden_size]`).
struct PackedSharedExpertView {
  const float* gate_scalar_f32 = nullptr;  ///< Optional `[hidden_size]`; if null, gate = 1.0f
  const void* gate_data = nullptr;         ///< `[shared_inter, hidden_size]`
  const void* up_data = nullptr;           ///< `[shared_inter, hidden_size]`
  const void* down_data = nullptr;         ///< `[hidden_size, shared_inter]`
  ArcjetDType gate_up_dtype = ArcjetDType::W4_XE;
  ArcjetDType down_dtype = ArcjetDType::W4_XE;
  uint16_t gate_up_group_size = 32;
  uint16_t down_group_size = 32;
  bool gate_up_has_zero_point = false;
  bool down_has_zero_point = false;
  uint32_t hidden_size = 0;
  uint32_t shared_intermediate_size = 0;
};

/// Output buffers produced by `split_expert_weights_for_cpu` when standalone byte slices are
/// needed (e.g., uploading `[0 .. gpu_inter)` to `USM_Device` and `[gpu_inter .. total_inter)`
/// to CPU THP memory with zero duplication).
struct SplitExpertWeightsResult {
  uint32_t gpu_intermediate_size = 0;
  uint32_t cpu_intermediate_size = 0;
  uint64_t gpu_gate_per_expert_bytes = 0;
  uint64_t gpu_up_per_expert_bytes = 0;
  uint64_t gpu_down_per_expert_bytes = 0;
  uint64_t cpu_gate_per_expert_bytes = 0;
  uint64_t cpu_up_per_expert_bytes = 0;
  uint64_t cpu_down_per_expert_bytes = 0;
  std::vector<uint8_t> gpu_gate;
  std::vector<uint8_t> gpu_up;
  std::vector<uint8_t> gpu_down;
  std::vector<uint8_t> cpu_gate;
  std::vector<uint8_t> cpu_up;
  std::vector<uint8_t> cpu_down;
};

/// Return the zero-duplication GPU intermediate slice width for `total_intermediate_size`:
/// - `W4_XE(g32)` (`I = 512` -> `I_gpu = 320, I_cpu = 192`, `62.5% / 37.5%`, zero padding)
/// - `IQ4_XS_XE`  (`I = 512` -> `I_gpu = 256, I_cpu = 256`, `50% / 50%` 256-col super-block
///   aligned so `gpu_bytes + cpu_bytes == monolithic_bytes` with zero RAM duplication).
uint32_t recommended_gpu_intermediate_size(ArcjetDType down_dtype,
                                           uint32_t total_intermediate_size,
                                           uint16_t down_group_size = 32) noexcept;

/// Extract `[0 .. gpu_intermediate_size)` (optional, when `extract_gpu_slice == true`) and
/// `[gpu_intermediate_size .. total_intermediate_size)` slices in canonical Xe-Tile layout
/// (`W4_XE` or `IQ4_XS_XE`) directly from packed `.arcjet` expert tensors with zero re-quantization.
/// Passing `gpu_intermediate_size == 0` selects `recommended_gpu_intermediate_size(...)`.
Result<SplitExpertWeightsResult> split_expert_weights_for_cpu(
    const PackedExpertTripletView& src,
    uint32_t gpu_intermediate_size,
    bool extract_gpu_slice = true);

/// Configuration for `CpuMoeWorker`.
struct CpuMoeConfig {
  uint32_t num_layers = 1;
  uint32_t num_experts = 0;
  uint32_t hidden_size = 0;
  uint32_t total_intermediate_size = 512;
  uint32_t gpu_intermediate_size = 320;      ///< `I_cpu = total - gpu` (e.g., `512 - 320 = 192`)
  uint32_t shared_intermediate_size = 0;     ///< `0` if shared expert stays on GPU / absent
  uint32_t max_tokens = kHeteroMaxTokens;    ///< `1 .. 16`
  uint32_t max_top_k = 8;                    ///< `1 .. 16`
  ArcjetDType gate_up_dtype = ArcjetDType::W4_XE;
  ArcjetDType down_dtype = ArcjetDType::W4_XE;
  uint16_t gate_up_group_size = 32;
  uint16_t down_group_size = 32;
  bool gate_up_has_zero_point = false;
  bool down_has_zero_point = false;
  bool has_shared_expert = false;
  ArcjetDType shared_gate_up_dtype = ArcjetDType::W4_XE;
  ArcjetDType shared_down_dtype = ArcjetDType::W4_XE;
  uint16_t shared_gate_up_group_size = 32;
  uint16_t shared_down_group_size = 32;
  bool shared_gate_up_has_zero_point = false;
  bool shared_down_has_zero_point = false;
  uint32_t num_threads = 0;                  ///< `0` = auto (`<= 6` P-cores)
  CpuMoeIsa isa = CpuMoeIsa::kAuto;
  uint64_t min_host_headroom_bytes = kDefaultMinHostHeadroomBytes;
  uint64_t simulated_mem_available_bytes = 0;
};

/// Dedicated P-core (`cpu0..5`, never `cpu14..15`) partial-expert + shared-expert SwiGLU worker
/// backed by `2 MiB` THP host memory and synchronized via lock-free `HeteroSyncMailbox`.
class CpuMoeWorker {
 public:
  CpuMoeWorker() noexcept;
  ~CpuMoeWorker() noexcept;

  CpuMoeWorker(const CpuMoeWorker&) = delete;
  CpuMoeWorker& operator=(const CpuMoeWorker&) = delete;

  /// Allocate the `2 MiB` THP host weight slab (enforcing ADR-0003 `>= 6 GiB` headroom),
  /// pre-size all steady-state thread scratch buffers (zero steady-state heap allocations),
  /// and spawn P-core pinned worker threads. If `mailbox != nullptr`, worker threads also listen
  /// asynchronously on `mailbox` epochs `1, 2, ...`.
  Result<void> init(const CpuMoeConfig& cfg, HeteroSyncMailbox* mailbox = nullptr);

  /// Split `[gpu_intermediate_size .. total_intermediate_size)` from packed `.arcjet` routed
  /// expert weights (plus optional shared expert) directly into this worker's THP slab for
  /// `layer_idx` (`0 .. num_layers - 1`).
  Result<void> load_layer_from_packed(uint32_t layer_idx,
                                      const PackedExpertTripletView& routed,
                                      const PackedSharedExpertView* shared = nullptr);

  /// Execute a single layer synchronously on the worker pool (valid when `mailbox == nullptr`).
  Result<void> execute_layer_sync(const HeteroLayerRequest& req) noexcept;

  /// Cleanly stop and join all background P-core worker threads and release the THP weight slab.
  void shutdown() noexcept;

  bool is_initialized() const noexcept { return initialized_.load(std::memory_order_acquire); }
  CpuMoeIsa active_isa() const noexcept { return active_isa_; }
  uint32_t num_threads() const noexcept { return num_threads_; }
  uint32_t gpu_intermediate_size() const noexcept { return gpu_inter_; }
  uint32_t cpu_intermediate_size() const noexcept { return cpu_inter_; }
  const std::vector<uint32_t>& pinned_cpus() const noexcept { return pinned_cpus_; }
  size_t thp_slab_mapped_bytes() const noexcept { return weight_slab_.mapped_bytes(); }
  const uint8_t* thp_slab_data() const noexcept { return weight_slab_.data(); }

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  ThpWeightSlab weight_slab_;
  CpuMoeConfig cfg_{};
  CpuMoeIsa active_isa_ = CpuMoeIsa::kScalar;
  uint32_t gpu_inter_ = 0;
  uint32_t cpu_inter_ = 0;
  uint32_t num_threads_ = 0;
  std::vector<uint32_t> pinned_cpus_;
  std::atomic<bool> initialized_{false};
};

}  // namespace arcjet::runtime
