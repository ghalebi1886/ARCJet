#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "arcjet/format.h"
#include "arcjet/types.h"
#include "arcjet/xe_decode_v14.h"
#include "arcjet/xe_dispatch.h"
#include "cpu_moe_worker.h"
#include "hetero_sync.h"
#include "xe_screened_lm_head.h"
#include "xe_two_level_head.h"
#include "ze_arena.h"

namespace arcjet::pack {
class ArcjetReader;
}

namespace arcjet::models::qwen4 {

namespace detail {
struct WeightLoadPlan;
}

struct HcLayerWeights {
  const float* w_norm = nullptr;            // [hc_count * hidden_size]
  bool fused_down_inject = true;
  xe::QuantMatrixView w_down_inject{};      // [hc_lowrank + hc_count, flat] if fused
  xe::QuantMatrixView w_down{};             // [hc_lowrank, flat] if split or head
  xe::QuantMatrixView w_inject{};           // [hc_count, flat] if split
  xe::QuantMatrixView w_up{};               // [flat, hc_lowrank]
};

struct DeltaNetLayerWeights {
  bool fused_qkvz = true;
  xe::QuantMatrixView w_qkvz{};             // [conv_ch + v_dim, hidden_size]
  xe::QuantMatrixView w_qkv{};              // [conv_ch, hidden_size] if split
  xe::QuantMatrixView w_z{};                // [v_dim, hidden_size] if split

  bool fused_ba = true;
  xe::QuantMatrixView w_beta_alpha{};       // [2 * num_v_heads, hidden_size] ([beta | alpha])
  xe::QuantMatrixView w_beta{};             // [num_v_heads, hidden_size] if split
  xe::QuantMatrixView w_alpha{};            // [num_v_heads, hidden_size] if split

  const float* dt_bias = nullptr;           // [num_v_heads]
  const float* ssm_a = nullptr;             // [num_v_heads]
  const float* w_conv = nullptr;            // [conv_ch, 4]
  const float* ssm_norm = nullptr;          // [head_v_dim] or [num_v_heads * head_v_dim] when untied
  bool ssm_norm_untied = false;             // true when .arcjet ssm_norm.weight shape is [V_dim]
  xe::QuantMatrixView w_out{};              // [hidden_size, v_dim]
};

struct QsaLayerWeights {
  xe::QuantMatrixView wq{};                 // [num_q_heads * head_dim * 2, hidden_size]
  xe::QuantMatrixView wk{};                 // [num_kv_heads * head_dim, hidden_size]
  xe::QuantMatrixView wv{};                 // [num_kv_heads * head_dim, hidden_size]
  xe::QuantMatrixView wo{};                 // [hidden_size, num_q_heads * head_dim]
  const float* q_norm = nullptr;            // [head_dim]
  const float* k_norm = nullptr;            // [head_dim]
  xe::QuantMatrixView idx_q_proj{};         // [idx_n_heads * idx_head_dim, hidden_size]
  xe::QuantMatrixView idx_k_proj{};         // [idx_head_dim, hidden_size]
  const float* idx_q_norm = nullptr;        // [idx_head_dim]
  const float* idx_k_norm = nullptr;        // [idx_head_dim]
};

struct MoeLayerWeights {
  xe::QuantMatrixView w_router{};           // [num_experts, hidden_size]
  xe::QuantMatrixView w_exp_gate{};         // 3D [num_experts, moe_inter, hidden_size]
  xe::QuantMatrixView w_exp_up{};           // 3D [num_experts, moe_inter, hidden_size]
  xe::QuantMatrixView w_exp_down{};         // 3D [num_experts, hidden_size, moe_inter]
  const float* w_sh_gate_scalar = nullptr;  // [hidden_size]
  xe::QuantMatrixView w_sh_gate{};          // [shared_inter, hidden_size]
  xe::QuantMatrixView w_sh_up{};            // [shared_inter, hidden_size]
  xe::QuantMatrixView w_sh_down{};          // [hidden_size, shared_inter]
};

struct PleLayerWeights {
  bool present = false;
  xe::QuantMatrixView w_key{};              // [hc_count * hidden_size, ple_embed_dim]
  xe::QuantMatrixView w_value{};            // [hidden_size, ple_embed_dim]
  const float* w_norm_key = nullptr;        // [hc_count * hidden_size]
  const float* w_norm_query = nullptr;      // [hc_count * hidden_size]
  const float* w_norm_conv = nullptr;       // [hc_count * hidden_size]
  const float* w_conv = nullptr;            // [hc_count * hidden_size, 4]
};

struct BackboneLayerWeights {
  bool is_qsa = false;
  HcLayerWeights hc_attn;
  DeltaNetLayerWeights deltanet;
  QsaLayerWeights qsa;
  HcLayerWeights hc_ffn;
  MoeLayerWeights moe;
};

struct MtpLayerWeights {
  bool present = false;
  const float* w_e_norm = nullptr;       // [hidden_size]
  const float* w_h_norm = nullptr;       // [hc_count * hidden_size]
  xe::QuantMatrixView w_eh_proj{};       // [hidden_size, 2 * hidden_size]
  HcLayerWeights hc_attn;
  QsaLayerWeights qsa;
  HcLayerWeights hc_ffn;
  MoeLayerWeights moe;
  HcLayerWeights hc_head;                // fused_down_inject = false (no inject)
};

/// Per-arena verified page-size & residency telemetry captured when loading Qwen4 weights.
struct WeightArenaEntryTelemetry {
  uint32_t arena_index = 0;
  std::string role;  // "globals", "dense-hot", "moe-experts", "mtp", "legacy"
  uint16_t layer_start = 0;
  uint16_t layer_end = 0;
  uint64_t requested_bytes = 0;
  uint64_t mapped_bytes = 0;
  uint64_t page_size_bytes = 0;
  uint64_t shmem_huge_delta_bytes = 0;
  bool resident = false;
  bool used_virtual_mem = false;
};

/// Aggregate locality & page-size telemetry across all loaded weight arenas.
struct WeightArenaTelemetry {
  bool valid = false;
  std::string layout_mode;  // "packed-locality", "load-repacked-locality", "legacy-scattered"
  bool container_locality_ordered = false;
  bool container_moe_interleaved = false;
  uint64_t host_hugetlb_1g_free_pages = 0;
  uint64_t min_arena_page_size_bytes = 0;
  uint64_t max_arena_page_size_bytes = 0;
  uint64_t total_mapped_bytes = 0;
  uint64_t total_shmem_huge_delta_bytes = 0;
  uint64_t dense_hot_va_span_bytes = 0;
  uint32_t dense_hot_arena_count = 0;
  double moe_routed_pages_per_token = 0.0;
  double moe_shared_router_pages_per_token = 0.0;
  double moe_total_pages_per_token = 0.0;
  uint64_t moe_page_size_bytes = 0;
  bool used_direct_io = false;
  bool loaded_in_place = false;
  uint32_t io_worker_threads = 1;
  double load_wall_ms = 0.0;
  double load_gbps = 0.0;
  std::vector<WeightArenaEntryTelemetry> arenas;
};

/// Report returned by `Qwen4Weights::reload_in_place` for fast same-shape model switches.
struct WeightReloadReport {
  bool tensor_views_identical = false;
  bool lm_head_changed = true;
  bool used_direct_io = false;
  uint32_t arenas_skipped = 0;
  uint64_t bytes_skipped = 0;
  uint64_t bytes_streamed = 0;
  double wall_ms = 0.0;
  double effective_gbps = 0.0;
};

/// Compute load-time zero-FLOP `q_norm`/`k_norm` smoothing factors `s_out[0..head_dim-1]`.
/// For NeoX RoPE pairs `(j, j + rotary_dim/2)` (`j < rotary_dim/2`), enforces pair-symmetric
/// scale `s[j] == s[j + rotary_dim/2]` so `RoPE(s * q) · RoPE(k / s) == RoPE(q) · RoPE(k)`
/// holds to `< 1e-6`. If `rotary_dim == 0`, defaults to `head_dim`.
void compute_qk_smooth_factors(const float* q_norm,
                               const float* k_norm,
                               uint32_t head_dim,
                               float* s_out,
                               uint32_t rotary_dim = 0) noexcept;

/// Coarse load-time memory backend seam wrapped over `runtime::ZeArenaAllocator` in production
/// and over host buffers in CPU unit tests (never invoked in per-token inference loops).
class WeightArenaBackend {
 public:
  virtual ~WeightArenaBackend() = default;
  virtual Result<void> check_host_headroom(uint64_t total_additional_bytes) const = 0;
  virtual uint64_t query_largest_device_page_size(uint64_t byte_size) const noexcept = 0;
  virtual Result<void*> alloc_device_arena(uint64_t byte_size, bool zero_fill) = 0;
  virtual void free_device_arena(void* ptr) noexcept = 0;
  virtual Result<void> upload_to_device(void* dst_dev, const void* src_host, size_t bytes) = 0;
  virtual Result<void> zero_device(void* dst_dev, size_t bytes) = 0;
  virtual void record_arena_upload_complete(void* ptr) noexcept = 0;
  virtual const runtime::ArenaPageInfo* get_arena_info(const void* ptr) const noexcept = 0;

  // Optional v1.4 fast-swap hooks (ExternalPointerGuard + AsyncCopyPipeline); safe sync defaults.
  virtual runtime::ZeContext* ze_context() noexcept { return nullptr; }
  virtual bool import_staging_buffer(void* /*ptr*/, size_t /*bytes*/) noexcept { return false; }
  virtual void release_staging_buffer(void* /*ptr*/) noexcept {}
  virtual bool supports_async_copy() const noexcept { return false; }
  virtual Result<void> submit_async_copy(uint32_t /*slot*/,
                                         void* dst_dev,
                                         const void* src_host,
                                         size_t bytes) {
    return upload_to_device(dst_dev, src_host, bytes);
  }
  virtual Result<void> wait_async_slot(uint32_t /*slot*/) { return Result<void>::Ok(); }
  virtual Result<void> wait_async_all() { return Result<void>::Ok(); }
};

/// v1.6 Ticket 07 cold-review fix: exact Screened LM Head sidecar device sizes and host packing
/// peak bytes (used to check `>= 6 GiB` host-RAM headroom BEFORE allocating the ~1 GiB temporary
/// host vectors). Returns 0 on invalid dimensions / overflow.
uint64_t qwen4_hi6_sidecar_device_bytes(uint32_t rows, uint32_t cols, uint16_t group_size) noexcept;
uint64_t qwen4_hi6_pack_peak_host_bytes(uint32_t rows, uint32_t cols, uint16_t group_size) noexcept;
uint64_t qwen4_proxy3_sidecar_device_bytes(uint32_t rows, uint32_t cols) noexcept;
uint64_t qwen4_proxy3_pack_peak_host_bytes(uint32_t rows, uint32_t cols) noexcept;
uint64_t qwen4_screened_lm_head_host_peak_bytes(uint32_t rows,
                                                uint32_t cols,
                                                uint16_t group_size,
                                                uint64_t raw_bytes,
                                                bool want_hi6,
                                                bool want_proxy3) noexcept;

/// v1.8 Ticket 08 (Req 5): Pure host planner for `ARCJET_HETERO_MOE` CPU+GPU split.
/// Splits `W4_XE(g32)` `I=512` -> `320/192` and `IQ4_XS_XE` `I=512` -> `256/256` with ZERO RAM
/// duplication; falls back cleanly to 100% GPU (`enabled=false, gpu_inter=total_inter, cpu_inter=0`)
/// when disabled, missing AVX-VNNI, unsupported dtype, or ADR-0003 headroom guard fails.
struct HeteroMoePlan {
  bool enabled = false;
  bool requested = false;
  uint32_t total_inter = 0u;
  uint32_t gpu_inter = 0u;
  uint32_t cpu_inter = 0u;
  runtime::CpuMoeIsa isa = runtime::CpuMoeIsa::kScalar;
  const char* disable_reason = "";
};

bool parse_hetero_moe_env(const char* raw, bool default_val = false) noexcept;

HeteroMoePlan resolve_hetero_moe_plan(const char* env_raw,
                                      ArcjetDType gate_up_dtype,
                                      ArcjetDType down_dtype,
                                      uint16_t down_group_size,
                                      uint32_t total_inter,
                                      bool host_has_avx_vnni,
                                      bool headroom_ok = true) noexcept;

/// Owns all `<= 2 GiB` `USM_Device` weight arenas loaded from an `.arcjet` v1 container
/// and exposes typed zero-overhead weight pointers for the hardcoded 40-layer runner.
class Qwen4Weights {
 public:
  Qwen4Weights() = default;
  ~Qwen4Weights();

  Qwen4Weights(const Qwen4Weights&) = delete;
  Qwen4Weights& operator=(const Qwen4Weights&) = delete;

  Result<void> load(const std::string& arcjet_path,
                    runtime::ZeArenaAllocator* allocator,
                    bool load_mtp = false,
                    runtime::ZeContext* ctx = nullptr);

  Result<void> load(const std::string& arcjet_path,
                    WeightArenaBackend* backend,
                    bool load_mtp = false);

  bool is_loaded() const noexcept { return backend_ != nullptr && !device_arenas_.empty(); }
  Result<void> can_reload_in_place(const std::string& arcjet_path, bool load_mtp = false) const;
  Result<WeightReloadReport> reload_in_place(const std::string& arcjet_path, bool load_mtp = false);

  void unload() noexcept;

  const ArcjetModelConfig& config() const noexcept { return config_; }
  uint32_t indexer_n_heads() const noexcept { return indexer_n_heads_; }
  uint32_t indexer_head_dim() const noexcept { return indexer_head_dim_; }
  uint32_t ple_embed_dim() const noexcept { return ple_embed_dim_; }
  uint64_t total_weight_bytes() const noexcept { return total_weight_bytes_; }
  const std::string& dtype_summary() const noexcept { return dtype_summary_; }
  const WeightArenaTelemetry& arena_telemetry() const noexcept { return arena_telemetry_; }

  /// Snapshot of the most recently loaded `Qwen4Weights` arena telemetry for roofline reporting.
  static WeightArenaTelemetry last_loaded_arena_telemetry();

  const xe::QuantMatrixView& tok_embd() const noexcept { return tok_embd_; }
  const HcLayerWeights& hc_head() const noexcept { return hc_head_; }
  const xe::QuantMatrixView& lm_head() const noexcept { return lm_head_; }
  const PleLayerWeights& ple() const noexcept { return ple_; }
  const std::vector<BackboneLayerWeights>& layers() const noexcept { return layers_; }
  bool has_mtp() const noexcept { return mtp_.present; }
  const MtpLayerWeights& mtp() const noexcept { return mtp_; }
  bool has_hi4_lo4_lm_head() const noexcept { return has_hi4_lo4_lm_head_; }
  const xe::gemv::Hi4Lo4MatrixView& hi4_lo4_lm_head() const noexcept { return hi4_lo4_lm_head_; }
  bool has_hi6_lm_head() const noexcept { return has_hi6_lm_head_; }
  const xe::gemv::Hi6MatrixView& hi6_lm_head() const noexcept { return hi6_lm_head_; }
  bool has_proxy3_lm_head() const noexcept { return has_proxy3_lm_head_; }
  const xe::gemv::Proxy3MatrixView& proxy3_lm_head() const noexcept { return proxy3_lm_head_; }
  bool has_two_level_lm_head() const noexcept {
    return has_two_level_lm_head_cpu_ || has_two_level_lm_head_gpu_;
  }
  bool has_two_level_lm_head_cpu() const noexcept {
    return has_two_level_lm_head_cpu_ && two_level_lm_head_ != nullptr &&
           two_level_lm_head_->is_initialized();
  }
  bool has_two_level_lm_head_gpu() const noexcept {
    return has_two_level_lm_head_gpu_ && two_level_lm_head_dev_.arena_buf != nullptr;
  }
  xe::gemv::TwoLevelHeadBackend two_level_lm_head_backend() const noexcept {
    return two_level_lm_head_backend_;
  }
  const xe::gemv::TwoLevelScreenedHead* two_level_lm_head() const noexcept {
    return has_two_level_lm_head_cpu() ? two_level_lm_head_.get() : nullptr;
  }
  const xe::gemv::TwoLevelHeadMatrixView& two_level_lm_head_gpu() const noexcept {
    return two_level_lm_head_dev_.view;
  }
  /// v1.8 T08: Empirical top-32 outlier channel recalibration from backbone activation samples
  /// `h_samples[num_samples, hidden_size]`; updates CPU T-MAC tables and re-uploads GPU plane.
  Result<void> recalibrate_two_level_lm_head_outliers(const float* h_samples,
                                                      uint32_t num_samples);
  /// v1.8 T08 (Req 4): On-demand host FP32 embedding lookup for `Eagle3CpuDrafter` (direct `pread`
  /// of single W8_XE/Q8_0_XE/FP16_XE/FP32 row-block + lazy 4096-entry FP16 cache; zero full-table
  /// host RAM duplication).
  Result<void> read_tok_embd_row(uint32_t token_id, float* out_row) const;
  bool has_hadamard_w4() const noexcept { return has_hadamard_w4_; }
  bool has_qk_smooth_fold() const noexcept { return qk_smooth_folded_; }
  bool has_any_untied_ssm_norm() const noexcept {
    for (const auto& l : layers_) {
      if (!l.is_qsa && l.deltanet.ssm_norm_untied) return true;
    }
    return false;
  }
  bool has_any_tensor_rotation() const noexcept {
    for (const auto& l : layers_) {
      const auto hc_rot = [](const HcLayerWeights& hc) noexcept {
        return hc.w_down_inject.rotation.enabled() || hc.w_down.rotation.enabled() ||
               hc.w_inject.rotation.enabled() || hc.w_up.rotation.enabled();
      };
      if (hc_rot(l.hc_attn) || hc_rot(l.hc_ffn)) return true;
      if (l.is_qsa) {
        if (l.qsa.wq.rotation.enabled() || l.qsa.wk.rotation.enabled() ||
            l.qsa.wv.rotation.enabled() || l.qsa.wo.rotation.enabled() ||
            l.qsa.idx_q_proj.rotation.enabled() || l.qsa.idx_k_proj.rotation.enabled()) {
          return true;
        }
      } else {
        if (l.deltanet.w_qkvz.rotation.enabled() || l.deltanet.w_qkv.rotation.enabled() ||
            l.deltanet.w_z.rotation.enabled() || l.deltanet.w_beta_alpha.rotation.enabled() ||
            l.deltanet.w_beta.rotation.enabled() || l.deltanet.w_alpha.rotation.enabled() ||
            l.deltanet.w_out.rotation.enabled()) {
          return true;
        }
      }
      if (l.moe.w_router.rotation.enabled() || l.moe.w_exp_gate.rotation.enabled() ||
          l.moe.w_exp_up.rotation.enabled() || l.moe.w_exp_down.rotation.enabled() ||
          l.moe.w_sh_gate.rotation.enabled() || l.moe.w_sh_up.rotation.enabled() ||
          l.moe.w_sh_down.rotation.enabled()) {
        return true;
      }
    }
    return false;
  }

  // v1.8 T08 (Req 5): Heterogeneous CPU+GPU partial MoE split accessors.
  void set_hetero_moe_test_overrides(runtime::CpuMoeIsa isa,
                                     uint64_t simulated_mem_avail = 0ULL) noexcept {
    hetero_test_override_ = true;
    hetero_test_isa_ = isa;
    hetero_test_sim_mem_avail_ = simulated_mem_avail;
  }
  bool has_hetero_moe() const noexcept {
    return hetero_moe_active_ && cpu_moe_worker_ != nullptr && cpu_moe_worker_->is_initialized() &&
           hetero_mailbox_owner_.get() != nullptr;
  }
  uint32_t hetero_gpu_intermediate_size() const noexcept { return hetero_gpu_inter_; }
  uint32_t hetero_cpu_intermediate_size() const noexcept { return hetero_cpu_inter_; }
  uint64_t hetero_gpu_routed_bytes() const noexcept { return hetero_gpu_routed_bytes_; }
  uint64_t hetero_cpu_routed_bytes() const noexcept { return hetero_cpu_routed_bytes_; }
  runtime::CpuMoeWorker* cpu_moe_worker() const noexcept { return cpu_moe_worker_.get(); }
  runtime::HeteroSyncMailbox* hetero_mailbox() const noexcept {
    return const_cast<runtime::HeteroSyncMailbox*>(hetero_mailbox_owner_.get());
  }

 private:
  struct LoadedArenaRecord {
    uint32_t crc32c = 0;
    uint64_t byte_size = 0;
    uint64_t content_offset = 0;
    uint32_t layout_hash = 0;
    bool has_qsa_norms = false;
    bool qk_smooth_folded = false;
    bool valid = false;
  };

  Result<void> validate_reload_plan(const pack::ArcjetReader& reader,
                                    const detail::WeightLoadPlan& plan,
                                    bool load_mtp) const;
  Result<void> rebuild_hi4_lo4_lm_head(const pack::ArcjetReader& reader);
  Result<void> rebuild_screened_lm_head(const pack::ArcjetReader& reader);
  Result<void> rebuild_two_level_lm_head(const pack::ArcjetReader& reader);
  Result<void> upload_two_level_packed_to_backend(const xe::gemv::TwoLevelHeadPackedHost& packed);
  Result<void> load_hetero_moe_split_experts(const pack::ArcjetReader& reader,
                                             const HeteroMoePlan& plan);

  runtime::ZeArenaAllocator* allocator_ = nullptr;
  std::unique_ptr<WeightArenaBackend> owned_backend_;
  WeightArenaBackend* backend_ = nullptr;
  bool loaded_mtp_ = false;
  bool has_hadamard_w4_ = false;
  bool qk_smooth_folded_ = false;
  ArcjetModelConfig config_{};
  uint32_t indexer_n_heads_ = Qwen4Config::indexer_n_heads;
  uint32_t indexer_head_dim_ = Qwen4Config::indexer_head_dim;
  uint32_t ple_embed_dim_ = Qwen4Config::ple_embed_dim;
  uint64_t total_weight_bytes_ = 0;
  std::string dtype_summary_;
  WeightArenaTelemetry arena_telemetry_{};

  std::vector<void*> device_arenas_;
  std::vector<uint64_t> loaded_arena_capacities_;
  std::vector<LoadedArenaRecord> loaded_arena_records_;
  void* hi4_lo4_lm_head_arena_ = nullptr;
  uint64_t hi4_lo4_lm_head_arena_cap_ = 0;
  bool has_hi4_lo4_lm_head_ = false;
  xe::gemv::Hi4Lo4MatrixView hi4_lo4_lm_head_{};
  void* hi6_lm_head_arena_ = nullptr;
  uint64_t hi6_lm_head_arena_cap_ = 0;
  bool has_hi6_lm_head_ = false;
  xe::gemv::Hi6MatrixView hi6_lm_head_{};
  void* proxy3_lm_head_arena_ = nullptr;
  uint64_t proxy3_lm_head_arena_cap_ = 0;
  bool has_proxy3_lm_head_ = false;
  xe::gemv::Proxy3MatrixView proxy3_lm_head_{};
  xe::gemv::TwoLevelHeadBackend two_level_lm_head_backend_ =
      xe::gemv::TwoLevelHeadBackend::Disabled;
  bool has_two_level_lm_head_cpu_ = false;
  bool has_two_level_lm_head_gpu_ = false;
  std::vector<uint8_t> two_level_lm_head_raw_;
  std::unique_ptr<xe::gemv::TwoLevelScreenedHead> two_level_lm_head_;
  xe::gemv::TwoLevelHeadDeviceBuffer two_level_lm_head_dev_{};
  uint64_t two_level_lm_head_arena_cap_ = 0;
  ArcjetTensorDesc loaded_lm_head_desc_{};
  bool has_loaded_lm_head_desc_ = false;
  xe::QuantMatrixView tok_embd_{};
  HcLayerWeights hc_head_{};
  xe::QuantMatrixView lm_head_{};
  PleLayerWeights ple_{};
  std::vector<BackboneLayerWeights> layers_;
  MtpLayerWeights mtp_{};

  // v1.8 T08: Lazy on-demand host token embedding cache (0 B until first `read_tok_embd_row` call).
  std::string loaded_arcjet_path_;
  uint64_t tok_embd_file_offset_ = 0ULL;
  uint64_t tok_embd_byte_size_ = 0ULL;
  mutable std::mutex tok_embd_cache_mu_;
  mutable int tok_embd_fd_ = -1;
  mutable std::vector<uint32_t> tok_embd_cache_tags_;
  mutable std::vector<float> tok_embd_cache_f32_;
  mutable std::vector<uint8_t> tok_embd_blk_scratch_;
  mutable std::vector<float> tok_embd_deq_scratch_;

  // v1.8 T08 (Req 5): Heterogeneous CPU+GPU partial MoE state (0 B overhead when disabled).
  bool hetero_test_override_ = false;
  runtime::CpuMoeIsa hetero_test_isa_ = runtime::CpuMoeIsa::kAuto;
  uint64_t hetero_test_sim_mem_avail_ = 0ULL;
  bool hetero_moe_active_ = false;
  uint32_t hetero_gpu_inter_ = 0u;
  uint32_t hetero_cpu_inter_ = 0u;
  uint64_t hetero_gpu_routed_bytes_ = 0ULL;
  uint64_t hetero_cpu_routed_bytes_ = 0ULL;
  std::vector<void*> hetero_gpu_moe_arenas_;
  runtime::HeteroMailboxOwner hetero_mailbox_owner_{};
  std::unique_ptr<runtime::CpuMoeWorker> cpu_moe_worker_;
};

}  // namespace arcjet::models::qwen4
