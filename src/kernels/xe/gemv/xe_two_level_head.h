#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "arcjet/types.h"
#include "arcjet/xe_dispatch.h"

namespace arcjet::runtime {
class ZeArenaAllocator;
}  // namespace arcjet::runtime

namespace arcjet::xe::gemv {

// ============================================================================
// ARCJet v1.8 — Model-Agnostic Two-Level Screened LM Head
//   Stage 1: 1-bit sign weights (T-MAC LUT8 / SG=8 coalesced) + top-32 outlier
//            sign masks -> 2,048-bin histogram selects ~K1 candidates (zero sort).
//   Stage 2: 2-bit asymmetric g128 + exact per-row INT8 on top-32 outliers
//            (sparsely gathered only for K1 rows) -> selects top K2 candidates.
//   Stage 3: Exact W8_XE / Q8_0_XE / W4_XE dot product on K2 survivors (+ optional
//            forced row ID for sampled speculative verification).
//
// Parameterized strictly by (V, H, K1, K2, top_outl); zero model-specific symbols.
// ============================================================================

inline constexpr uint32_t kTwoLevelMaxM = 16u;
inline constexpr uint32_t kTwoLevelGpuMaxM = 16u;
inline constexpr uint32_t kTwoLevelGpuStage1MaxChunk = 8u;
inline constexpr uint32_t kTwoLevelMaxOutliers = 32u;
inline constexpr uint32_t kTwoLevelDefaultK1 = 4096u;
inline constexpr uint32_t kTwoLevelDefaultK2Greedy = 64u;
inline constexpr uint32_t kTwoLevelDefaultK2Sampled = 128u;
inline constexpr uint32_t kTwoLevelMaxK2 = 128u;
inline constexpr uint32_t kTwoLevelHistBins = 2048u;
inline constexpr uint32_t kTwoLevelS1Slack = 4096u;
inline constexpr uint32_t kTwoLevelTopKGroups = 32u;
inline constexpr uint32_t kTwoLevelDraftScreenV = 16384u;
inline constexpr uint32_t kTwoLevelDraftK1 = 512u;
inline constexpr uint32_t kTwoLevelDraftK2 = 32u;
inline constexpr uint32_t kTwoLevelInvalidTokenId = 0xFFFFFFFFu;
inline constexpr uint64_t kTwoLevelDefaultMinHeadroomBytes = 6ULL * 1024 * 1024 * 1024;

/// Execution backend selector controlled by `ARCJET_LM_HEAD_2LVL=1|cpu|gpu|0`.
enum class TwoLevelHeadBackend : uint8_t {
  Disabled = 0,
  Auto = 1,
  CpuTmac = 2,
  GpuXe = 3,
};

/// Parse `ARCJET_LM_HEAD_2LVL` (`1|true|on|auto` -> Auto, `cpu|tmac` -> CpuTmac,
/// `gpu|xe` -> GpuXe, `0|false|off` -> Disabled).
TwoLevelHeadBackend lm_head_two_level_backend(
    TwoLevelHeadBackend default_backend = TwoLevelHeadBackend::Auto) noexcept;

/// Resolve a requested backend mode (`Auto`, `CpuTmac`, `GpuXe`, `Disabled`) against
/// initialized CPU/GPU table availability.
TwoLevelHeadBackend resolve_two_level_backend(TwoLevelHeadBackend requested,
                                              bool cpu_ready,
                                              bool gpu_ready) noexcept;

/// Returns true iff the running host CPU supports AVX2 + FMA + F16C for vectorized T-MAC scoring.
bool two_level_head_host_has_avx2() noexcept;

/// Plan which Two-Level Screened LM Head backend to build and upload at weight load time.
/// Under `Auto`, prefers `CpuTmac` whenever AVX2/FMA/F16C is available (or in CPU-only builds)
/// so callers skip building/uploading unused GPU sidecar device buffers, falling back cleanly to
/// `GpuXe` only on non-AVX2 GPU hosts. Explicit `CpuTmac`, `GpuXe`, and `Disabled` are preserved.
TwoLevelHeadBackend plan_two_level_load_backend(TwoLevelHeadBackend requested,
                                                bool host_has_avx2,
                                                bool gpu_available) noexcept;

/// Pure ring-core CPU selection helper: keeps `p_cpus` plus `atom_cpus` sharing L3 cache
/// with `p_cpus`, explicitly excluding L3-less SoC LPE cores (e.g., `cpu14-15` on Arrow Lake).
std::vector<int> select_ring_core_cpus(const std::vector<int>& p_cpus,
                                       const std::vector<int>& atom_cpus,
                                       const std::vector<int>& l3_shared_cpus);

/// Detect live host ring-core CPUs (`6P+8E` excluding LPE cores on Linux Arrow Lake;
/// portable worker core list on macOS/non-Linux).
std::vector<int> detect_ring_core_cpus();

/// Empirical outlier channel calibration from activation samples `h_samples[num_samples, H]`:
/// computes per-channel RMS across samples and returns the top `top_outl` channel indices in
/// ascending order.
Result<std::vector<uint32_t>> calibrate_outlier_channels(
    const float* h_samples,
    uint32_t num_samples,
    uint32_t H,
    uint32_t top_outl = kTwoLevelMaxOutliers);

/// Configuration for building a `TwoLevelScreenedHead` (full vocab or draft subset head).
struct TwoLevelHeadConfig {
  uint32_t V = 0u;
  uint32_t H = 0u;
  uint32_t K1 = kTwoLevelDefaultK1;
  uint32_t K2 = kTwoLevelDefaultK2Greedy;
  uint32_t max_k2 = kTwoLevelDefaultK2Sampled;
  uint32_t top_outl = kTwoLevelMaxOutliers;
  uint32_t max_m = kTwoLevelMaxM;
  uint32_t num_threads = 0u;  // 0 = auto ring-core pool (6P+8E, excluding LPE cores)
  bool build_gpu_plane = true;
  uint64_t min_host_headroom_bytes = kTwoLevelDefaultMinHeadroomBytes;
  uint64_t mem_available_override_bytes = 0ULL;  // 0 = query /proc/meminfo on Linux
};

/// Single scored candidate `(token_id, exact_logit)` emitted by Stage 3.
struct TwoLevelHeadCandidate {
  uint32_t token_id = kTwoLevelInvalidTokenId;
  float logit = -std::numeric_limits<float>::infinity();
};

/// Caller-owned output buffers for `score_cpu_tmac` (zero allocations during decode).
struct TwoLevelHeadCpuOutput {
  uint32_t* argmax_ids = nullptr;          // [M], remapped via subset_ids when present
  float* argmax_logits = nullptr;          // [M]
  TwoLevelHeadCandidate* topk = nullptr;   // [M * topk_stride], sorted desc by (logit, -id)
  uint32_t* topk_counts = nullptr;         // [M], actual candidate count per row
  uint32_t topk_stride = 0u;               // >= effective K2 when topk != nullptr
  float* full_logits_scatter = nullptr;    // [M * scatter_vocab_stride], -INF outside K2
  uint32_t scatter_vocab_stride = 0u;      // required when full_logits_scatter != nullptr
};

/// Per-call runtime scoring options.
struct TwoLevelHeadRunOptions {
  uint32_t k1_override = 0u;               // 0 = use config.K1 (clamped to [1, V])
  uint32_t k2_override = 0u;               // 0 = use config.K2 (clamped to [1, min(K1, max_k2)])
  const uint32_t* forced_row_ids = nullptr;// [M] logical rows in [0, V) to force into Stage 3
  bool force_scalar = false;               // bypass AVX2 T-MAC and run portable scalar oracle
};

/// Host-side packed Stage-1 & Stage-2 tables for CPU T-MAC and/or GPU `USM_Device` upload.
struct TwoLevelHeadPackedHost {
  uint32_t V = 0u;
  uint32_t H = 0u;
  uint32_t H_pad = 0u;
  uint32_t num_groups_128 = 0u;
  uint32_t top_outl = 0u;
  float h1_alpha_mean = 0.0f;

  std::vector<uint32_t> outlier_cols;  // [top_outl], ascending
  std::vector<uint32_t> subset_ids;    // empty (identity) or [V] remapped vocab IDs

  // Stage 1
  std::vector<uint8_t> h1_lut_cpu;     // T-MAC LUT8 layout: [V_pad64/64, H_pad128/8, 64]
  std::vector<uint32_t> h1_gpu_bits;   // SG=8 coalesced 1-bit: [nb_cnt, H_pad128/32, 8]
  std::vector<uint32_t> h1_out_masks;  // [V] 32-bit outlier sign masks
  std::vector<float> h1_alpha;         // [V] per-row mean(|w|)

  // Stage 2 (608 B/row for H=2048, top_outl=32 + 4 B/row FP32 outlier scale)
  std::vector<uint8_t> h2_q;           // [V, H_pad128 / 4] 2-bit asymmetric codes
  std::vector<uint16_t> h2_sm;         // [V, 2 * num_groups_128] FP16 (scale, min)
  std::vector<int8_t> h2_out_w;        // [V, top_outl] per-row INT8 outlier weights
  std::vector<float> h2_out_scale;     // [V] per-row FP32 outlier dequant scale
};

/// Model-agnostic Two-Level Screened LM Head engine (CPU AVX2 T-MAC + portable scalar).
class TwoLevelScreenedHead {
 public:
  TwoLevelScreenedHead();
  ~TwoLevelScreenedHead();

  TwoLevelScreenedHead(const TwoLevelScreenedHead&) = delete;
  TwoLevelScreenedHead& operator=(const TwoLevelScreenedHead&) = delete;

  /// Build Stage-1 and Stage-2 tables from host-resident `W8_XE` or `Q8_0_XE` (`group_size` in
  /// `{0, 32, 128}`). `w8_xe_host_data` is borrowed non-owningly for Stage-3 exact scoring and
  /// must remain valid for the lifetime of `score_cpu_tmac()` / `recalibrate_outliers()` calls.
  Result<void> build_from_w8_xe(const uint8_t* w8_xe_host_data,
                                uint16_t group_size,
                                const TwoLevelHeadConfig& cfg,
                                const uint32_t* outlier_cols = nullptr,
                                uint32_t num_outlier_cols = 0u,
                                const float* channel_importance = nullptr,
                                const uint32_t* subset_ids = nullptr,
                                uint32_t num_subset_ids = 0u);

  /// Build Stage-1 and Stage-2 tables from host-resident `W4_XE` (`group_size` in `{0, 32, 128}`,
  /// `has_zero_point` false or true). `w4_xe_host_data` is borrowed non-owningly for Stage-3.
  Result<void> build_from_w4_xe(const uint8_t* w4_xe_host_data,
                                uint16_t group_size,
                                bool has_zero_point,
                                const TwoLevelHeadConfig& cfg,
                                const uint32_t* outlier_cols = nullptr,
                                uint32_t num_outlier_cols = 0u,
                                const float* channel_importance = nullptr,
                                const uint32_t* subset_ids = nullptr,
                                uint32_t num_subset_ids = 0u);

  /// Rebuild Stage-1 & Stage-2 outlier tables in-place using newly calibrated outlier channels.
  Result<void> recalibrate_outliers(const uint32_t* new_outlier_cols, uint32_t num_outlier_cols);

  /// Score `M` rows (`0 <= M <= cfg.max_m`, `M == 0` is a clean no-op) with zero steady-state
  /// heap allocations using the 3-stage CPU T-MAC pipeline.
  Result<void> score_cpu_tmac(const float* X,
                              uint32_t M,
                              TwoLevelHeadCpuOutput& out,
                              const TwoLevelHeadRunOptions& opts = {}) const;

  /// Compute Stage-1 raw scores `[M, V]` for diagnostics and bit-exactness verification.
  Result<void> debug_stage1_scores(const float* X,
                                   uint32_t M,
                                   float* scores_out,
                                   bool force_scalar = false) const;

  bool is_initialized() const noexcept;
  const TwoLevelHeadConfig& config() const noexcept;
  const TwoLevelHeadPackedHost& packed_host() const noexcept;
  ArcjetDType source_dtype() const noexcept;
  uint16_t source_group_size() const noexcept;
  bool source_has_zero_point() const noexcept;
  uint32_t num_worker_threads() const noexcept;
  const std::vector<int>& pinned_cpus() const noexcept;
  uint64_t total_host_bytes() const noexcept;
  bool cpu_avx2_available() const noexcept;
  bool cpu_avx_vnni_available() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// ----------------------------------------------------------------------------
// GPU Xe `USM_Device` Sidecar, Pre-Allocated Scratchpad & Dispatcher (`M = 1..16`)
// ----------------------------------------------------------------------------

/// Device view for GPU Two-Level Screened LM Head (`M = 1..16`, `1 <= K2 <= 128`).
struct TwoLevelHeadMatrixView {
  const uint32_t* h1_gpu_bits_dev = nullptr;
  const uint32_t* h1_out_masks_dev = nullptr;
  const float* h1_alpha_dev = nullptr;
  const uint8_t* h2_q_dev = nullptr;
  const uint16_t* h2_sm_dev = nullptr;
  const int8_t* h2_out_w_dev = nullptr;
  const float* h2_out_scale_dev = nullptr;
  const uint32_t* outlier_cols_dev = nullptr;
  const uint32_t* subset_ids_dev = nullptr;
  QuantMatrixView w_full{};
  uint32_t V = 0u;
  uint32_t H = 0u;
  uint32_t H_pad = 0u;
  uint32_t num_groups_128 = 0u;
  uint32_t top_outl = 0u;
  float h1_alpha_mean = 0.0f;
};

/// Owned `ZeArenaAllocator`-backed `USM_Device` sidecar arena (`<= 2 GiB`, ADR-0003 guarded).
struct TwoLevelHeadDeviceBuffer {
  void* arena_buf = nullptr;
  size_t arena_bytes = 0u;
  TwoLevelHeadMatrixView view{};
};

/// Pre-allocated caller-owned `USM_Device` scratchpad for zero-allocation steady-state GPU
/// Two-Level Screened LM Head execution (`1 <= M <= max_m`).
struct TwoLevelHeadGpuScratch {
  void* device_buf = nullptr;
  size_t device_bytes = 0u;
  uint32_t max_rows = 0u;
  uint32_t max_cols = 0u;
  uint32_t max_m = 0u;
  uint32_t max_k1_cap = 0u;
  uint32_t max_k2 = 0u;

  int8_t* x_q_dev = nullptr;           // [max_m, H_pad]
  float* x_s_dev = nullptr;            // [max_m]
  float* x_g_dev = nullptr;            // [max_m, num_groups_128]
  int16_t* x_o_dev = nullptr;          // [max_m, 32]
  float* x_os_dev = nullptr;           // [max_m]
  int16_t* lut_i16_dev = nullptr;      // [max_m, (H_pad / 4) * 16]
  float* out_lut_dev = nullptr;        // [max_m, 8 * 16]
  float* s1_scores_dev = nullptr;      // [max_m, V]
  uint32_t* s1_minmax_dev = nullptr;   // [max_m * 2]
  uint32_t* s1_hist_dev = nullptr;     // [max_m, 2048]
  uint32_t* s1_cut_bin_dev = nullptr;  // [max_m]
  uint32_t* s1_eq_budget_dev = nullptr;// [max_m]
  uint32_t* s1_eq_used_dev = nullptr;  // [max_m]
  uint32_t* s1_cand_ids_dev = nullptr; // [max_m, max_k1_cap]
  uint32_t* s1_count_dev = nullptr;    // [max_m]
  float* s2_scores_dev = nullptr;      // [max_m, max_k1_cap]
  float* topk_part_val_dev = nullptr;  // [max_m, kTwoLevelTopKGroups * max_k2]
  uint32_t* topk_part_id_dev = nullptr;// [max_m, kTwoLevelTopKGroups * max_k2]
  uint32_t* cand_ids_dev = nullptr;    // [max_m, max_k2] internal Stage-2b/3 staging
  float* cand_logits_dev = nullptr;    // [max_m, max_k2] internal Stage-3 staging
};

/// Single `<= 8`-row Stage-1 kernel slice (reuses proven zero-spill `bm1..bm8` kernels).
struct TwoLevelGpuStage1Slice {
  uint32_t row_offset = 0u;
  uint32_t row_count = 0u;
  const char* kernel_name = nullptr;
};

/// Pure host dispatch plan for `lm_head_two_level_gpu_f32` (`M = 1..16`).
struct TwoLevelGpuDispatchPlan {
  uint32_t M = 0u;
  uint32_t k1_eff = 0u;
  uint32_t k2_eff = 0u;
  uint32_t max_k1_cap = 0u;
  uint32_t num_stage1_slices = 0u;  // 1 for M <= 8, 2 for M = 9..16
  TwoLevelGpuStage1Slice stage1_slices[2]{};
  uint32_t gx_s1 = 0u;
  uint32_t gx_hist = 0u;
  uint32_t gx_s2 = 0u;
  uint32_t topk_groups = 0u;
  uint32_t gx_s3 = 0u;
};

/// Compute Stage-1 slice plan and grid dimensions for `M = 1..16` (returns false on invalid args).
bool plan_two_level_gpu_dispatch(uint32_t V,
                                 uint32_t M,
                                 uint32_t K1,
                                 uint32_t K2,
                                 uint32_t scratch_max_m,
                                 uint32_t scratch_max_k1_cap,
                                 uint32_t scratch_max_k2,
                                 TwoLevelGpuDispatchPlan& plan) noexcept;

/// Caller-owned device output buffers for `two_level_head_gpu_screen_and_refine` (`M = 1..16`).
/// `cand_ids_dev` / `cand_logits_dev` may be null for greedy-only callers (uses pre-allocated
/// `scratch.cand_*_dev` staging with zero steady-state allocations).
struct TwoLevelHeadGpuOutput {
  uint32_t* argmax_ids_dev = nullptr;   // [M] optional per-row greedy argmax token IDs
  uint32_t* cand_ids_dev = nullptr;     // [M * k2_eff] optional sorted top-K2 token IDs
  float* cand_logits_dev = nullptr;     // [M * k2_eff] optional sorted exact top-K2 logits
  float* scatter_logits_dev = nullptr;  // [M * scatter_vocab_stride] optional sparse logits (-INF)
  uint32_t scatter_vocab_stride = 0u;   // 0 -> view.V when scatter_logits_dev != nullptr
};

/// Compute contiguous 256B-aligned `USM_Device` arena bytes for uploading `packed` (0 on invalid).
size_t two_level_head_packed_device_bytes(const TwoLevelHeadPackedHost& packed) noexcept;

/// Upload Stage-1 & Stage-2 tables into `USM_Device` via `ZeArenaAllocator` (ADR-0002/0003).
Result<void> upload_two_level_head_to_device(runtime::ZeArenaAllocator* alloc,
                                             const TwoLevelHeadPackedHost& packed,
                                             const QuantMatrixView& w_full,
                                             TwoLevelHeadDeviceBuffer& out);

/// Free `USM_Device` sidecar arena (call ONLY after GPU sync / in shutdown).
void free_two_level_head_device_buffer(runtime::ZeArenaAllocator* alloc,
                                       TwoLevelHeadDeviceBuffer& buf) noexcept;

/// Compute total `USM_Device` scratch bytes required for `TwoLevelHeadGpuScratch` (0 on invalid).
size_t two_level_head_gpu_scratch_bytes(uint32_t V,
                                        uint32_t H,
                                        uint32_t max_m = kTwoLevelGpuMaxM,
                                        uint32_t max_k1_cap = kTwoLevelDefaultK1 + kTwoLevelS1Slack,
                                        uint32_t max_k2 = kTwoLevelMaxK2) noexcept;

/// Allocate `USM_Device` scratchpad once in `init()` via `ZeArenaAllocator` (ADR-0002/0003).
Result<void> alloc_two_level_head_gpu_scratch(runtime::ZeArenaAllocator* alloc,
                                              uint32_t V,
                                              uint32_t H,
                                              uint32_t max_m,
                                              uint32_t max_k1_cap,
                                              uint32_t max_k2,
                                              TwoLevelHeadGpuScratch& scratch);

/// Free `USM_Device` scratchpad (call ONLY after GPU sync / in shutdown).
void free_two_level_head_gpu_scratch(runtime::ZeArenaAllocator* alloc,
                                     TwoLevelHeadGpuScratch& scratch) noexcept;

/// End-to-end GPU Two-Level Screened LM Head (`M = 1..16`, `1 <= K2 <= 128`, exact W8_XE/W4_XE
/// Stage-3 rescore). Forces `auto_barrier = true` on all intermediate launches and honors caller's
/// `exec.auto_barrier` ONLY on the final launch (`CODING_STANDARDS.md §2.3`).
/// `cand_ids_out_dev` and `cand_logits_out_dev` hold `[M, k2_eff]` sorted descending by
/// `(logit, -id)`, where `k2_eff = min({K2, min(K1, view.V), scratch.max_k2})`. When null,
/// internal `scratch.cand_ids_dev` / `scratch.cand_logits_dev` staging buffers are used.
Result<void> lm_head_two_level_gpu_f32(const XeExecContext& exec,
                                       const TwoLevelHeadMatrixView& view,
                                       const float* X_dev,
                                       uint32_t M,
                                       uint32_t K1,
                                       uint32_t K2,
                                       const TwoLevelHeadGpuScratch& scratch,
                                       uint32_t* cand_ids_out_dev,
                                       float* cand_logits_out_dev,
                                       uint32_t* argmax_out_dev = nullptr,
                                       const uint32_t* forced_row_ids_dev = nullptr,
                                       float* scatter_logits_out_dev = nullptr,
                                       uint32_t scatter_vocab_stride = 0u);

/// Batched (`M = 1..16`) GPU Two-Level Screened LM Head readout seam for `record_batched_graph`
/// and speculative verify chains. Supports full-batch `scratch.max_m >= M` (single-pass Stages
/// 0/1b..3b + `<= 8`-row Stage-1 slices) and gracefully waves `scratch.max_m < M` with zero
/// steady-state allocations and exact `CODING_STANDARDS.md §2.3` barrier discipline.
Result<void> two_level_head_gpu_screen_and_refine(const XeExecContext& exec,
                                                  const TwoLevelHeadMatrixView& view,
                                                  const float* X_dev,
                                                  uint32_t M,
                                                  uint32_t K1,
                                                  uint32_t K2,
                                                  const TwoLevelHeadGpuScratch& scratch,
                                                  const TwoLevelHeadGpuOutput& out,
                                                  const uint32_t* forced_row_ids_dev = nullptr);

}  // namespace arcjet::xe::gemv
