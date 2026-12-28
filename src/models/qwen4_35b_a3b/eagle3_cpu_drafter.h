#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "arcjet/types.h"
#include "ngram_cascade.h"

namespace arcjet::models::qwen4 {

/// Runtime CPU ISA selection for `Eagle3CpuDrafter`.
enum class Eagle3Isa : uint8_t {
  kAuto = 0,
  kScalar = 1,
  kAvx2 = 2,
  kAvxVnni = 3,
};

/// CPU core-pinning policy for Arrow Lake-P hybrid topologies (`6P+8E` vs `6P`, NEVER `cpu14-15` LPE).
enum class Eagle3PinPolicy : uint8_t {
  kRingPE = 0,    ///< On-ring P + L3-sharing E cores (e.g. `cpu0-13` on Core Ultra 7 255H)
  kPOnly = 1,     ///< Physical P-cores only (e.g. `cpu0-5` on Core Ultra 7 255H)
  kUnpinned = 2,  ///< Do not set thread affinity
};

/// KV cache storage mode for `Eagle3CpuDrafter`.
enum class Eagle3KvMode : uint8_t {
  kInt8Windowed = 0,   ///< Production 200K-safe per-group INT8 + FP16 scale with sink+recent ring
  kFp32Reference = 1,  ///< Reference FP32 KV for parity validation
};

/// Per-layer geometry parsed from an `E3L4` v2 header.
struct Eagle3LayerConfig {
  uint32_t num_heads = 0u;
  uint32_t num_kv_heads = 0u;
  uint32_t head_dim = 0u;
  uint32_t intermediate_size = 0u;
};

/// Parsed metadata from an `E3L4` v2 `.e3` binary header.
struct Eagle3HeaderInfo {
  static constexpr uint32_t kMaxLayers = 4u;

  uint32_t version = 2u;
  uint32_t hdr_u32 = 32u;
  uint32_t n_entries = 0u;
  uint32_t hidden_size = 0u;
  uint32_t d_draft = 0u;
  uint32_t n_layers = 0u;
  std::array<uint32_t, 3> aux_layers_1based{};
  uint32_t vocab_size = 0u;
  uint32_t head_kind = 0u;  // 0 = dense lm_head, 1 = low-rank lm_a/lm_b
  uint32_t head_rank = 0u;
  uint32_t flags = 0u;
  bool has_d2t = false;
  bool has_stop_head = false;
  uint32_t stop_hid = 0u;
  uint32_t stop_k = 0u;
  float rope_theta = 1e6f;
  float eps = 1e-6f;
  std::array<Eagle3LayerConfig, kMaxLayers> layers{};

  /// 0-indexed backbone tap layers (e.g. `{1, 19, 37}` for Qwen4-35B-A3B).
  std::array<uint32_t, 3> aux_layers_0based() const noexcept {
    return {
        aux_layers_1based[0] > 0u ? (aux_layers_1based[0] - 1u) : 0u,
        aux_layers_1based[1] > 0u ? (aux_layers_1based[1] - 1u) : 0u,
        aux_layers_1based[2] > 0u ? (aux_layers_1based[2] - 1u) : 0u,
    };
  }
};

/// Best-first `Q4_TREE` hybrid tree builder parameters.
struct Q4TreeConfig {
  uint32_t kmax = 4u;             ///< Max draft nodes (`4..6` -> `M = 5..7` total verify nodes)
  uint32_t rbr = 2u;              ///< Max root branches when fused root runs
  uint32_t max_depth = 5u;        ///< Max tree depth
  float fast_root_thresh = 0.65f; ///< If MTP top-1 >= this, skip EAGLE-3 root lm_head
  float root_thresh = 0.40f;      ///< Min fused root score to seed a depth-1 branch
  float child_thresh = 0.43f;     ///< Min reach probability for depth >= 2 primary child
  float sib_min_prob = 0.33f;     ///< Min conditional prob for depth >= 2 sibling
  float sib_ratio = 0.85f;        ///< Sibling reach threshold multiplier (`child_thresh * sib_ratio`)
  float w_mtp = 0.90f;            ///< MTP weight during root candidate fusion
  float w_e3 = 0.85f;             ///< EAGLE-3 weight during root candidate fusion
  bool agree_mode = true;         ///< Boost agreeing MTP + EAGLE-3 root candidates
  float agree_boost = 0.15f;      ///< `min(0.98, max(pm, pe) + agree_boost * min(pm, pe))`
  bool use_stop_head = false;     ///< Default OFF (`Q4_TREE_SH=0`)
  bool sampled_mode = false;      ///< false = deterministic top-k (`node_has_neural_draft=false`, exact point-mass TV==0); true = Philox sampled without replacement (`node_has_neural_draft=true`, exact multi-candidate TV==0)
  uint64_t sample_seed = 0ULL;    ///< Philox 64-bit seed when `sampled_mode == true`
  uint32_t sample_pos0 = 0u;      ///< Logical base sequence position for Philox when `sampled_mode == true`
};

/// Runtime configuration for `Eagle3CpuDrafter`.
struct Eagle3Config {
  Eagle3Isa isa = Eagle3Isa::kAuto;
  Eagle3PinPolicy pin_policy = Eagle3PinPolicy::kRingPE;
  uint32_t num_threads = 0u;        ///< 0 = auto from ring cores (`cpu0-13` / `cpu0-5`)
  uint32_t screen_top_n = 512u;     ///< `EAGLE_SCREEN=512`; `0` = full dense 32K head
  Eagle3KvMode kv_mode = Eagle3KvMode::kInt8Windowed;
  uint32_t kv_sink_tokens = 64u;    ///< Pinned attention sink tokens
  uint32_t kv_recent_tokens = 2048u;///< Sliding window size (2048/4096 via `ARCJET_EAGLE3_KV_WINDOW`)
  Q4TreeConfig tree{};
};

/// Optional 1-step `blk.40` native MTP root predictions fused into `propose_tree`.
struct MtpRootCandidates {
  bool valid = false;
  uint32_t count = 0u;  ///< 0..3
  std::array<uint32_t, 3> ids{};
  std::array<float, 3> probs{};
};

/// Target embedding lookup callback provided by the host runner/test.
struct Eagle3HostCallbacks {
  uint32_t expected_hidden_size = 0u;  ///< 0 = accept any valid header hidden_size
  using EmbedFn = void (*)(void* user_data, uint32_t token_id, float* out_hidden);
  EmbedFn embed_fn = nullptr;
  void* embed_user_data = nullptr;
  std::function<void(uint32_t, float*)> embed_cb;
};

/// Runtime CPUID/XGETBV detection utilities.
Eagle3Isa detect_best_eagle3_isa() noexcept;
bool eagle3_isa_available(Eagle3Isa isa) noexcept;
const char* eagle3_isa_name(Eagle3Isa isa) noexcept;

/// Parse `ARCJET_EAGLE3_KV_WINDOW` (`256..65536`; unset/empty -> `default_recent`).
uint32_t parse_eagle3_kv_window_env(const char* env_value,
                                    uint32_t default_recent = 2048u) noexcept;

/// Resolve on-ring CPUs from Linux sysfs (`/sys/devices/cpu_{core,atom}/cpus` + L3 `shared_cpu_list`),
/// strictly excluding off-L3 SoC LPE cores (`cpu14-15` on Arrow Lake-P Core Ultra 7 255H).
std::vector<int> resolve_ring_core_cpus(const std::string& sys_root,
                                        Eagle3PinPolicy policy,
                                        const std::vector<int>* allowed_cpus = nullptr);

/// Compute the exact EAGLE-3 v5 backbone tap `[3 * H]` from three post-MLP-HC-inject 4-stream
/// residual buffers (`[4, H]` row-major each at 0-indexed layers `{1, 19, 37}`):
/// `aux_a[i] = 0.25 * sum_{c=0..3} hc_a[c * H + i]`.
void compute_backbone_aux_tap(const float* hc_l1,
                              const float* hc_l19,
                              const float* hc_l37,
                              uint32_t hidden_size,
                              float* out_aux_3h) noexcept;

/// Portable IEEE-754 binary16 round-to-nearest-even conversion helpers.
uint16_t eagle3_f32_to_f16(float x) noexcept;
float eagle3_f16_to_f32(uint16_t h) noexcept;

/// CPU VEX 256-bit AVX-VNNI / AVX2 / scalar EAGLE-3 `E3L4` v2 speculative drafter with:
///   - Overflow-safe `E3L4` v2 binary loader
///   - Built-in 1-bit FastScan `DraftScreen` (`EAGLE_SCREEN=512`) + exact `.n4` rerank
///   - Lock-free 64-byte-padded spin-wait pool pinned to on-ring cores (excluding `cpu14-15` LPE)
///   - 200K-safe windowed per-group INT8 KV cache (`sink + recent`) with Split-K attention
///   - Best-first `Q4_TREE` hybrid (`blk.40` MTP + EAGLE-3) proposal builder
///   - Async `fc.q8` overlap seam (`submit_fc_async` / `wait_fc`)
class Eagle3CpuDrafter {
 public:
  static constexpr uint32_t kBatch = 8u;
  static constexpr uint32_t kKvGroupSize = 32u;
  static constexpr uint32_t kMaxAsyncFcRows = 16u;
  static constexpr uint32_t kRopeCachePositions = 4096u;
  static constexpr uint64_t kMaxFileBytes = 1ULL << 30;  // 1 GiB hard cap

  Eagle3CpuDrafter();
  ~Eagle3CpuDrafter();

  Eagle3CpuDrafter(const Eagle3CpuDrafter&) = delete;
  Eagle3CpuDrafter& operator=(const Eagle3CpuDrafter&) = delete;

  Result<void> load(const std::string& path,
                    const Eagle3HostCallbacks& host,
                    const Eagle3Config& cfg = {});

  Result<void> load_from_memory(const uint8_t* data,
                                size_t size,
                                const Eagle3HostCallbacks& host,
                                const Eagle3Config& cfg = {});

  bool is_loaded() const noexcept { return loaded_; }
  const Eagle3HeaderInfo& header() const noexcept { return hdr_; }
  const Eagle3Config& config() const noexcept { return cfg_; }
  Eagle3Isa active_isa() const noexcept { return active_isa_; }

  /// Override ISA on a loaded drafter for unit testing (`Scalar` vs `AVX2` vs `AVX-VNNI`).
  bool set_isa_for_test(Eagle3Isa isa) noexcept;
  void set_screen_top_n(uint32_t top_n) noexcept;
  void set_tree_config(const Q4TreeConfig& tcfg) noexcept { cfg_.tree = tcfg; }

  size_t weight_bytes() const noexcept { return store_bytes_; }
  size_t screen_bytes() const noexcept;
  size_t kv_memory_bytes() const noexcept;
  uint32_t kv_capacity() const noexcept { return kv_cap_; }
  uint32_t kv_valid_real_slots() const noexcept;
  uint32_t real_positions() const noexcept { return real_pos_; }
  uint32_t aux_positions() const noexcept;
  bool has_stop_head() const noexcept { return stop_ok_; }

  uint32_t map_draft_to_target(uint32_t draft_idx) const noexcept;
  bool in_draft_vocab(uint32_t target_id) const noexcept;

  /// Reset sequence KV cache, pending aux rows, and draft tree state with zero heap allocations.
  void reset() noexcept;

  /// Rewind to prefix length `reuse_pos` (returns `INVALID_ARGUMENT` if `reuse_pos` was evicted
  /// from the sliding window or exceeds `aux_positions()`).
  Result<void> rewind(uint32_t reuse_pos) noexcept;

  /// Append `count` committed backbone tap rows (`[count, 3 * H]`) to the pending aux queue.
  Result<void> push_aux(const float* aux_rows_3h, uint32_t count);

  /// Async `fc.q8` overlap seam: launch `fc.q8(aux_rows_3h[0..count))` for logical positions
  /// `[base_pos, base_pos + count)` on the worker pool while the GPU finishes `blk.38..39 + head`.
  Result<void> submit_fc_async(const float* aux_rows_3h,
                               uint32_t count,
                               uint32_t base_pos) noexcept;

  /// Wait for any in-flight `submit_fc_async` job to finish. Safe to call repeatedly.
  Result<void> wait_fc() noexcept;
  bool has_pending_async_fc() const noexcept;

  /// Advance real KV pairs up to `upto_pos` (exclusive) using `ctx_tokens[0..ctx_len)`.
  Result<void> catch_up(const uint32_t* ctx_tokens,
                        uint32_t ctx_len,
                        uint32_t upto_pos) noexcept;

  /// Linear drafting helpers (first step from real pair `m - 1`, subsequent steps recursive).
  Result<uint32_t> draft_first(const uint32_t* ctx_tokens,
                               uint32_t ctx_len,
                               float* out_prob = nullptr) noexcept;
  Result<uint32_t> draft_next(uint32_t prev_token, float* out_prob = nullptr) noexcept;

  /// Low-level tree drafting primitives (zero steady-state heap allocation).
  Result<void> tree_begin(const uint32_t* ctx_tokens,
                          uint32_t ctx_len,
                          bool run_head,
                          uint32_t top_k,
                          uint32_t* out_ids,
                          float* out_probs,
                          uint32_t* out_count = nullptr,
                          float* out_stop_p = nullptr) noexcept;

  Result<uint32_t> tree_expand(uint32_t parent_idx,
                               uint32_t token_id,
                               uint32_t top_k,
                               uint32_t* out_ids,
                               float* out_probs,
                               uint32_t* out_count = nullptr,
                               float* out_stop_p = nullptr) noexcept;

  /// Best-first `Q4_TREE` proposal builder supporting both pure EAGLE-3 and hybrid `blk.40` MTP
  /// (`fast_root_thresh = 0.65`, `agree_boost = 0.15`, `RBR = 2`, `KMAX = 4..6`).
  Result<void> propose_tree(const uint32_t* ctx_tokens,
                            uint32_t ctx_len,
                            const MtpRootCandidates* mtp_root,
                            uint32_t max_draft_tokens,
                            DraftTreeProposal& out) noexcept;

  /// Direct matrix-vector test seam (`"fc"`, `"L0.q"`, `"L1.down"`, `"lm_head"`, etc.).
  Result<uint32_t> test_matvec(const std::string& tensor_base_name,
                               const float* x,
                               float* y_out) noexcept;

  /// Direct `DraftScreen` test seam: scores `x_d` (`[d_draft]`), reranks top `top_n` rows with
  /// exact `.n4` arithmetic, and writes winning draft vocab index + exact logit.
  Result<void> test_screen_head(const float* x_d,
                                uint32_t top_n,
                                uint32_t* out_best_idx,
                                float* out_best_logit) noexcept;

  /// Last evaluated full/reranked logits & hidden vectors (introspection / parity testing).
  const std::vector<float>& last_hidden() const noexcept { return h2_; }
  const std::vector<float>& last_logits() const noexcept { return lg_; }
  uint64_t root_head_eval_count() const noexcept { return root_head_evals_; }
  uint64_t async_fc_reuse_count() const noexcept { return async_fc_reuses_; }
  const std::vector<int>& pinned_cpus() const noexcept { return pinned_cpus_; }

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;

  bool loaded_ = false;
  Eagle3HeaderInfo hdr_{};
  Eagle3Config cfg_{};
  Eagle3Isa active_isa_ = Eagle3Isa::kScalar;
  size_t store_bytes_ = 0u;
  uint32_t kv_cap_ = 0u;
  uint32_t real_pos_ = 0u;
  bool stop_ok_ = false;
  uint64_t root_head_evals_ = 0ULL;
  uint64_t async_fc_reuses_ = 0ULL;
  std::vector<int> pinned_cpus_;
  std::vector<float> h2_;
  std::vector<float> lg_;
};

/// RAII guard ensuring `wait_fc()` completes on every exit path after `submit_fc_async()`.
class FcWaitGuard {
 public:
  explicit FcWaitGuard(Eagle3CpuDrafter& drafter) noexcept : drafter_(&drafter), armed_(true) {}
  ~FcWaitGuard() {
    if (armed_ && drafter_ != nullptr) {
      (void)drafter_->wait_fc();
    }
  }
  FcWaitGuard(const FcWaitGuard&) = delete;
  FcWaitGuard& operator=(const FcWaitGuard&) = delete;

  Result<void> wait_now() noexcept {
    armed_ = false;
    return (drafter_ != nullptr) ? drafter_->wait_fc() : Result<void>::Ok();
  }

 private:
  Eagle3CpuDrafter* drafter_ = nullptr;
  bool armed_ = false;
};

}  // namespace arcjet::models::qwen4
