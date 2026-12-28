// Ticket 32a (ADR-0005): conversation slots in the one KV row pool. Placement, reuse, fork, move and
// eviction for Qwen4Runner. The pure decisions live in slot_pool.h (unit-tested); this file applies
// them to the device state.
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <concepts>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

#include "arcjet/depth_allocator.h"
#include "arcjet/v21_spec_policy.h"
#include "cache_reuse_plan.h"
#include "copy_block.h"
#include "paged_radix.h"
#include "runner.h"
#include "slot_pool.h"
#include "xe_seq_mrope.h"
#include "xe_seq_v16.h"

namespace arcjet::models::qwen4 {

namespace {

const char* action_name(SlotReuseAction a) noexcept {
  switch (a) {
    case SlotReuseAction::InPlace:
      return "in_place";
    case SlotReuseAction::Fork:
      return "fork";
    case SlotReuseAction::NewSlot:
    default:
      return "new";
  }
}

/// Ticket 54: C++20 concept seam for sibling T53's `47.76 MB W4_XE` `sub4` draft head.
/// Compiles cleanly standalone before T53 merges and automatically activates once T53 merges.
template <typename T>
concept HasSub4DraftHead = requires(const T& m) {
  { m.has_sub4_draft_head() } -> std::convertible_to<bool>;
  { m.draft_head() } -> std::convertible_to<xe::QuantMatrixView>;
  { m.draft_vocab_map_dev() } -> std::convertible_to<const uint32_t*>;
};

/// Ticket 54: Strict case-insensitive boolean env parser with per-variable one-time warning guard
/// so per-step reads never spam `stderr` on invalid operator strings.
inline bool parse_t54_bool_env_once(const char* name,
                                    const char* raw,
                                    bool default_val,
                                    std::atomic<bool>& warned) noexcept {
  if (raw == nullptr || raw[0] == '\0') return default_val;
  auto eq_ci = [](std::string_view a, std::string_view lower_b) noexcept {
    if (a.size() != lower_b.size()) return false;
    for (size_t i = 0u; i < a.size(); ++i) {
      const unsigned char c = static_cast<unsigned char>(a[i]);
      const char lc =
          (c >= 'A' && c <= 'Z') ? static_cast<char>(c + ('a' - 'A')) : static_cast<char>(c);
      if (lc != lower_b[i]) return false;
    }
    return true;
  };
  const std::string_view sv(raw);
  if (eq_ci(sv, "1") || eq_ci(sv, "true") || eq_ci(sv, "on")) return true;
  if (eq_ci(sv, "0") || eq_ci(sv, "false") || eq_ci(sv, "off")) return false;
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr,
                 "[arcjet-slots] WARNING: invalid %s='%s' (expected 1/true/on or 0/false/off); "
                 "using default %d\n",
                 name ? name : "ENV", raw, default_val ? 1 : 0);
  }
  return default_val;
}

inline bool sampled_copy_block_enabled() noexcept {
  if (const char* v = std::getenv("ARCJET_COPY_BLOCK_SAMPLED"); v != nullptr && v[0] != '\0') {
    static std::atomic<bool> warned{false};
    return parse_t54_bool_env_once("ARCJET_COPY_BLOCK_SAMPLED", v, true, warned);
  }
  return parse_sampled_copy_block_env(std::getenv("ARCJET_SAMPLED_COPY_BLOCK"), true);
}

#ifdef ARCJET_ENABLE_GPU
[[maybe_unused]] inline bool batched_sub4_draft_enabled() noexcept {
  static std::atomic<bool> warned{false};
  return parse_t54_bool_env_once("ARCJET_BATCHED_SUB4_DRAFT",
                                 std::getenv("ARCJET_BATCHED_SUB4_DRAFT"), true, warned);
}

inline bool batched_mutable_graph_enabled() noexcept {
  static std::atomic<bool> warned{false};
  return parse_t54_bool_env_once("ARCJET_BATCHED_MUTABLE_GRAPH",
                                 std::getenv("ARCJET_BATCHED_MUTABLE_GRAPH"), true, warned);
}

inline bool batched_deltanet_tape_enabled() noexcept {
  static std::atomic<bool> warned{false};
  return parse_t54_bool_env_once("ARCJET_BATCHED_DELTANET_TAPE",
                                 std::getenv("ARCJET_BATCHED_DELTANET_TAPE"), true, warned);
}

inline bool batched_stochastic_draft_enabled() noexcept {
  static std::atomic<bool> warned{false};
  return parse_t54_bool_env_once("ARCJET_BATCH_STOCHASTIC_DRAFT",
                                 std::getenv("ARCJET_BATCH_STOCHASTIC_DRAFT"), false, warned);
}

inline bool batched_fast_spec_enabled() noexcept {
  static std::atomic<bool> warned{false};
  return parse_t54_bool_env_once("ARCJET_FAST_BATCH_SPEC",
                                 std::getenv("ARCJET_FAST_BATCH_SPEC"), true, warned);
}

inline bool v21_batch_spec_enabled() noexcept {
  static std::atomic<bool> warned{false};
  return parse_t54_bool_env_once("ARCJET_V21_BATCH_SPEC",
                                 std::getenv("ARCJET_V21_BATCH_SPEC"), false, warned);
}

// `ARCJET_BATCH_SPEC_TRACE=1`: one stderr line per batched speculative step with its time breakdown.
// `=2`: also re-records every second verify graph that could be replayed, so the full cost of a
// re-recorded pass (GPU side included) can be compared at equal rows and text.
inline int batched_spec_trace_level() noexcept {
  static const int level = [] {
    const char* v = std::getenv("ARCJET_BATCH_SPEC_TRACE");
    return (v != nullptr && (v[0] == '1' || v[0] == '2') && v[1] == '\0') ? v[0] - '0' : 0;
  }();
  return level;
}

inline double ms_since(std::chrono::steady_clock::time_point t0) noexcept {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

struct BatchedSpecTrace {
  uint32_t draft_rounds = 0u;
  uint32_t draft_records = 0u;
  double draft_host_ms = 0.0;  // graph lookup, recording and host sampling
  double draft_exec_ms = 0.0;  // submit + GPU + sync
  double verify_host_ms = 0.0;  // everything between drafting and submit (recording included)
  double verify_exec_ms = 0.0;  // submit + Engram gathers + GPU + sync
};

inline uint32_t resolve_depth_alloc_neural_kmax(const MtpConfig& cfg) noexcept {
  const uint32_t base_k =
      cfg.adaptive_k ? std::max<uint32_t>(cfg.clamped_k(), 4u) : cfg.clamped_k();
  return std::clamp<uint32_t>(base_k, 1u, static_cast<uint32_t>(v21::KMAX));
}

template <typename MtpT>
inline bool try_get_sub4_draft_head(const MtpT& mtp,
                                    xe::QuantMatrixView* head_out,
                                    const uint32_t** map_out) noexcept {
  if constexpr (HasSub4DraftHead<MtpT>) {
    if (batched_sub4_draft_enabled() && mtp.has_sub4_draft_head()) {
      const xe::QuantMatrixView h = mtp.draft_head();
      const uint32_t* m = mtp.draft_vocab_map_dev();
      if (h.data != nullptr && h.rows > 0u && m != nullptr) {
        if (head_out) *head_out = h;
        if (map_out) *map_out = m;
        return true;
      }
    }
  } else {
    (void)mtp;
    (void)head_out;
    (void)map_out;
  }
  return false;
}
#endif

/// Ticket 54 + v1.4.1: Structural key for cached pre-recorded mutable batched graphs in
/// `BatchSpecExtState`. Hashing the full position-independent structural signature into the LRU
/// key allows concurrent `step == 0` vs `step >= 1` draft graphs and differing Twig `draft_k`
/// layouts to coexist in the cache instead of evicting each other.
struct BatchedGraphKey {
  uint64_t sig = 0ULL;

  bool operator==(const BatchedGraphKey&) const noexcept = default;
};

struct CachedBatchedGraph {
  BatchedGraphKey key{};
  uint64_t last_use = 0ULL;
  runtime::PreRecordedCmdList cl;
  bool initialized = false;
  bool recorded = false;
  uint64_t recorded_sig = 0ULL;
  // v1.4.2: USM_Device `ParkedSequence::dev` pointers baked into `cl`'s Level Zero residency list.
  // Destroy `cl` BEFORE `zeMemFree(dev)` in `free_parked()` so NEO never holds a dangling handle.
  std::array<const void*, Qwen4MtpRunner::kMaxBatchRows> baked_parked_devs{};
  uint32_t baked_parked_count = 0u;

  // Stable heap-owned mutable scalar argument backing storage for `register_mutable_u32_arg`.
  std::array<uint32_t, Qwen4MtpRunner::kMaxBatchRows> patched_pos0{};
  std::array<uint32_t, Qwen4MtpRunner::kMaxBatchRows> patched_first_pool{};
  std::array<uint32_t, Qwen4MtpRunner::kMaxBatchRows> patched_num_new_pools{};
  std::array<uint32_t, Qwen4MtpRunner::kMaxBatchRows> patched_engram_conv_pos{};
  std::array<uint32_t, Qwen4MtpRunner::kMaxBatchRows> patched_draft_pos{};
  std::vector<uint32_t> patched_dn_conv_pos;
  std::array<uint32_t, TwigBatchPlanner::kMaxTotalRows> patched_sample_pos{};
  std::array<uint32_t, Qwen4MtpRunner::kMaxBatchRows> patched_inv_temp_bits{};
  std::array<uint32_t, Qwen4MtpRunner::kMaxBatchRows> patched_top_p_bits{};
  std::array<uint32_t, Qwen4MtpRunner::kMaxBatchRows> patched_min_p_bits{};
  std::array<uint32_t, Qwen4MtpRunner::kMaxBatchRows> patched_top_k{};
  std::array<uint32_t, Qwen4MtpRunner::kMaxBatchRows> patched_seed_lo{};
  std::array<uint32_t, Qwen4MtpRunner::kMaxBatchRows> patched_seed_hi{};

  ~CachedBatchedGraph() { cl.shutdown(); }
};

/// v2.1 SPEC-1: Cached mutable multi-agent `commit_cl` entry keyed by `v19::BatchSpecCommitKey`.
/// Replays all 30*M DeltaNet tape rewinds + 30*M conv1d advances + M Engram/MTP commits with
/// mutable u32 args (`commit_n`, `accepted_k`, `conv_pos`, `zero_flag`, `skipped_pos`).
struct CachedCommitGraph {
  v19::BatchSpecCommitKey key{};
  runtime::PreRecordedCmdList cl;
  bool initialized = false;
  bool recorded = false;
  std::array<const void*, Qwen4MtpRunner::kMaxBatchRows> baked_parked_devs{};
  uint32_t baked_parked_count = 0u;

  std::array<uint32_t, Qwen4MtpRunner::kMaxBatchRows> patched_commit_n{};
  std::array<uint32_t, Qwen4MtpRunner::kMaxBatchRows> patched_accepted_k{};
  std::array<uint32_t, Qwen4MtpRunner::kMaxBatchRows> patched_zero_flag{};
  std::array<uint32_t, Qwen4MtpRunner::kMaxBatchRows> patched_skipped_pos{};
  std::array<uint32_t, Qwen4MtpRunner::kMaxBatchRows> patched_engram_conv_pos{};
  std::vector<uint32_t> patched_dn_conv_pos;

  ~CachedCommitGraph() { cl.shutdown(); }
};

/// Ticket 54 + v2.1: Extra per-workspace runtime state stored in a mutex-protected file-local map
/// and cleaned up cleanly in `BatchSpecWorkspace::shutdown()`.
struct BatchSpecExtState {
  [[maybe_unused]] static constexpr size_t kMaxCachedGraphs = 16u;
  static_assert(v21::StaticBucketVerifyPlanner::kCapacity == kMaxCachedGraphs);
  static_assert(v19::BatchSpecCommitLruPolicy::kCapacity == kMaxCachedGraphs);

  struct V21SlotState {
    v21::Calibrator cal{};
    v21::Forecast forecast{};
  };

  runtime::ZeArenaAllocator* allocator = nullptr;
  void* dn_qkv_arena_dev = nullptr;
  uint64_t dn_qkv_arena_bytes = 0ULL;
  void* tape_arena_dev = nullptr;
  uint64_t tape_arena_bytes = 0ULL;
  std::vector<float*> tape_delta_dev;
  std::vector<float*> tape_decay_dev;

  // v2.1 SPEC-2: Lazy GPU 2LVL scratch + compact K2=128 candidate device buffer (`1 KB/row`)
  // for fast T > 0 batched stochastic verification without 1-row 248K matvec_f32 traps.
  xe::gemv::TwoLevelHeadGpuScratch two_level_scratch{};
  void* two_level_cand_arena_dev = nullptr;
  uint64_t two_level_cand_arena_bytes = 0ULL;
  uint32_t* two_level_cand_ids_dev = nullptr;
  float* two_level_cand_logits_dev = nullptr;
  uint32_t two_level_cand_k2 = 0u;
  bool two_level_init_attempted = false;

  std::vector<std::unique_ptr<CachedBatchedGraph>> verify_graphs;
  std::vector<std::unique_ptr<CachedBatchedGraph>> draft_graphs;
  v21::StaticBucketVerifyPlanner verify_bucket_planner{};
  v19::BatchSpecCommitLruPolicy commit_lru{};
  std::array<std::unique_ptr<CachedCommitGraph>, v19::BatchSpecCommitLruPolicy::kCapacity>
      commit_graphs{};
  uint64_t graph_clock = 0ULL;
  StableTwigPlanTracker twig_tracker;

  // v2.1 SPEC-2 online state (zero heap per step; bounded by max_slots <= 64).
  v21::Cost v21_cost = v21::Cost::arcjet_multiagent_default();
  std::array<v21::Rate, v21::BMAX + 1> v21_batch_rate{};
  std::array<bool, v21::BMAX + 1> v21_batch_rate_init{};
  std::unordered_map<int, V21SlotState> v21_slot_state;
  v21::FairnessTracker v21_fairness{};

  // v3.5 Multi-stream heterogeneous draft depth allocator online state (TV == 0.000, zero heap).
  arcjet::CostTable v35_cost = arcjet::CostTable::from_env();
  arcjet::PriceBook v35_prices{v35_cost};

  PagedRadixPool paged_radix;
  std::unordered_map<int, int> slot_to_paged_id;

  ~BatchSpecExtState() {
    // Destroy EVERY recorded command list BEFORE freeing any device arena!
    verify_graphs.clear();
    draft_graphs.clear();
    for (auto& cg : commit_graphs) cg.reset();
    if (allocator != nullptr) {
      xe::gemv::free_two_level_head_gpu_scratch(allocator, two_level_scratch);
      if (two_level_cand_arena_dev != nullptr) {
        allocator->free_device_arena(two_level_cand_arena_dev);
      }
      if (dn_qkv_arena_dev != nullptr) {
        allocator->free_device_arena(dn_qkv_arena_dev);
      }
      if (tape_arena_dev != nullptr) {
        allocator->free_device_arena(tape_arena_dev);
      }
    }
    two_level_cand_arena_dev = nullptr;
    two_level_cand_arena_bytes = 0ULL;
    two_level_cand_ids_dev = nullptr;
    two_level_cand_logits_dev = nullptr;
    two_level_cand_k2 = 0u;
    dn_qkv_arena_dev = nullptr;
    dn_qkv_arena_bytes = 0ULL;
    tape_arena_dev = nullptr;
    tape_arena_bytes = 0ULL;
    allocator = nullptr;
  }
};

std::mutex g_batch_spec_ext_mu;
std::unordered_map<const void*, std::unique_ptr<BatchSpecExtState>> g_batch_spec_ext;

BatchSpecExtState* get_or_create_ext(const void* key) {
  std::lock_guard<std::mutex> lk(g_batch_spec_ext_mu);
  auto& slot = g_batch_spec_ext[key];
  if (!slot) slot = std::make_unique<BatchSpecExtState>();
  return slot.get();
}

BatchSpecExtState* find_ext(const void* key) {
  std::lock_guard<std::mutex> lk(g_batch_spec_ext_mu);
  auto it = g_batch_spec_ext.find(key);
  return (it != g_batch_spec_ext.end()) ? it->second.get() : nullptr;
}

void erase_ext(const void* key) noexcept {
  std::lock_guard<std::mutex> lk(g_batch_spec_ext_mu);
  g_batch_spec_ext.erase(key);
}

void invalidate_cached_graph_entry(CachedBatchedGraph& g) noexcept {
  g.cl.shutdown();
  g.initialized = false;
  g.recorded = false;
  g.recorded_sig = 0ULL;
  g.baked_parked_count = 0u;
}

void invalidate_cached_commit_entry(CachedCommitGraph& g) noexcept {
  g.cl.shutdown();
  g.initialized = false;
  g.recorded = false;
  g.baked_parked_count = 0u;
}

void invalidate_graphs_for_parked_dev(BatchSpecExtState* ext, const void* dev) noexcept {
  if (ext == nullptr || dev == nullptr) return;
  for (size_t idx = 0u; idx < ext->verify_graphs.size(); ++idx) {
    auto& g = ext->verify_graphs[idx];
    if (!g) continue;
    bool uses_dev = false;
    for (uint32_t k = 0u; k < g->baked_parked_count; ++k) {
      if (g->baked_parked_devs[k] == dev) {
        uses_dev = true;
        break;
      }
    }
    if (uses_dev) {
      invalidate_cached_graph_entry(*g);
      ext->verify_bucket_planner.invalidate_slot(static_cast<uint32_t>(idx));
    }
  }
  for (auto& g : ext->draft_graphs) {
    if (!g) continue;
    bool uses_dev = false;
    for (uint32_t k = 0u; k < g->baked_parked_count; ++k) {
      if (g->baked_parked_devs[k] == dev) {
        uses_dev = true;
        break;
      }
    }
    if (uses_dev) invalidate_cached_graph_entry(*g);
  }
  // Scrub cached commit_cl entries referencing `dev` BEFORE `zeMemFree(dev)`.
  std::array<uint32_t, v19::BatchSpecCommitLruPolicy::kCapacity> victim_ids{};
  const uint32_t n_victims = ext->commit_lru.invalidate_for_dev(
      dev, victim_ids.data(), static_cast<uint32_t>(victim_ids.size()));
  for (uint32_t v = 0u; v < n_victims; ++v) {
    const uint32_t idx = victim_ids[v];
    if (idx < ext->commit_graphs.size() && ext->commit_graphs[idx]) {
      invalidate_cached_commit_entry(*ext->commit_graphs[idx]);
    }
  }
  for (size_t idx = 0u; idx < ext->commit_graphs.size(); ++idx) {
    auto& cg = ext->commit_graphs[idx];
    if (!cg) continue;
    bool uses_dev = false;
    for (uint32_t k = 0u; k < cg->baked_parked_count; ++k) {
      if (cg->baked_parked_devs[k] == dev) {
        uses_dev = true;
        break;
      }
    }
    if (uses_dev) {
      invalidate_cached_commit_entry(*cg);
      ext->commit_lru.mark_invalid(static_cast<uint32_t>(idx));
    }
  }
}

#ifdef ARCJET_ENABLE_GPU
inline void t54_hash_mix(uint64_t& h, uint64_t v) noexcept {
  h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6u) + (h >> 2u);
}

inline Result<uint64_t> t54_patcher_next_cmd_id(void* user) {
  return static_cast<runtime::PreRecordedCmdList*>(user)->next_mutable_command_id();
}

inline Result<void> t54_patcher_register_u32(void* user,
                                             uint64_t cmd_id,
                                             uint32_t arg_index,
                                             const uint32_t* value_ptr) {
  return static_cast<runtime::PreRecordedCmdList*>(user)->register_mutable_u32_arg(
      cmd_id, arg_index, value_ptr);
}

CachedBatchedGraph* acquire_cached_graph(std::vector<std::unique_ptr<CachedBatchedGraph>>& cache,
                                         uint64_t& clock,
                                         runtime::ZeContext* ctx,
                                         const BatchedGraphKey& key) {
  for (auto& g : cache) {
    if (g && g->initialized && g->key == key) {
      g->last_use = ++clock;
      return g.get();
    }
  }
  CachedBatchedGraph* target = nullptr;
  for (auto& g : cache) {
    if (g && !g->initialized) {
      target = g.get();
      break;
    }
  }
  if (target == nullptr) {
    if (cache.size() < BatchSpecExtState::kMaxCachedGraphs) {
      cache.push_back(std::make_unique<CachedBatchedGraph>());
      target = cache.back().get();
    } else {
      size_t lru_i = 0u;
      for (size_t i = 1u; i < cache.size(); ++i) {
        if (cache[i]->last_use < cache[lru_i]->last_use) lru_i = i;
      }
      target = cache[lru_i].get();
      target->cl.shutdown();
      target->initialized = false;
      target->recorded = false;
      target->recorded_sig = 0ULL;
      target->baked_parked_count = 0u;
    }
  }
  auto ir = target->cl.init(ctx, /*request_mutable=*/true);
  if (!ir.ok()) {
    target->initialized = false;
    target->recorded = false;
    target->recorded_sig = 0ULL;
    return nullptr;
  }
  // Only store `key` and mark `initialized` AFTER `cl.init(...)` succeeds (no init-failure poisoning).
  target->key = key;
  target->last_use = ++clock;
  target->initialized = true;
  target->recorded = false;
  target->recorded_sig = 0ULL;
  return target;
}
#endif

}  // namespace

bool resolve_v21_batch_spec_env(const char* env_val, bool default_val) noexcept {
  return parse_runner_bool_env("ARCJET_V21_BATCH_SPEC", env_val, default_val);
}

bool resolve_batch_spec_allocator_env(const char* env_val, bool default_val) noexcept {
  return parse_runner_bool_env("ARCJET_BATCH_SPEC_ALLOCATOR", env_val, default_val);
}

void Qwen4Runner::enable_conversation_slots(uint32_t max_slots) {
  max_slots_ = std::max<uint32_t>(1u, std::min<uint32_t>(max_slots, 64u));
  if (const char* env_cp = std::getenv("ARCJET_PREFIX_CHECKPOINTS");
      env_cp != nullptr && env_cp[0] != '\0') {
    prefix_cache_.set_capacity(configured_prefix_checkpoints());
  }
  slots_.clear();
  bound_slot_ = -1;
  reset_all_dflash2_rings();
  recurrent_live_ = true;
  slot_stats_ = SlotStats{};
  slot_stats_.enabled = (max_slots_ > 1u);
  slot_stats_.binding =
      (max_slots_ > 1u) ? (xe::seq::paged_kv_enabled() ? "paged_mutable" : "rerecord") : "none";
  slot_stats_.max_slots = max_slots_;
  if (BatchSpecExtState* ext = get_or_create_ext(&batch_spec_); ext != nullptr) {
    // Destroy cached batched graphs on slot reset / in-place model swap so Level Zero command
    // lists are torn down BEFORE any weight / sub4 draft-head / parked arena deallocation.
    for (auto& g : ext->verify_graphs) {
      if (g) invalidate_cached_graph_entry(*g);
    }
    for (auto& g : ext->draft_graphs) {
      if (g) invalidate_cached_graph_entry(*g);
    }
    for (auto& cg : ext->commit_graphs) {
      if (cg) invalidate_cached_commit_entry(*cg);
    }
    ext->verify_bucket_planner.reset();
    ext->commit_lru.invalidate_all();
    ext->v21_slot_state.clear();
    ext->v21_fairness.reset();
    ext->v21_batch_rate_init.fill(false);
    ext->v35_cost = arcjet::CostTable::from_env();
    ext->v35_prices.reset(ext->v35_cost);
    ext->slot_to_paged_id.clear();
    if (xe::seq::paged_kv_enabled() && state_.arena_rows() >= kPagedKvPageTokens) {
      ext->paged_radix.reset(state_.arena_rows() / kPagedKvPageTokens);
    } else {
      ext->paged_radix.reset(0u);
    }
  }
  sync_batched_spec_ready_published();
}

int Qwen4Runner::slot_index(int id) const noexcept {
  for (size_t i = 0; i < slots_.size(); ++i) {
    if (slots_[i].id == id) return static_cast<int>(i);
  }
  return -1;
}

void Qwen4Runner::reset_all_dflash2_rings() noexcept {
  dflash2_ring_owner_.fill(-1);
  for (auto& s : slots_) s.dflash2_ring_slot = -1;
  if (mtp_runner_.dflash2_attached()) {
    for (uint32_t r = 0u; r < kDflash2MaxConversationSlots; ++r) {
      mtp_runner_.dflash2_reset_slot(r);
    }
    mtp_runner_.dflash2_select_slot(0u);
  }
}

void Qwen4Runner::release_dflash2_ring_slot(int slot_id) noexcept {
  if (slot_id < 0) return;
  for (uint32_t r = 0u; r < kDflash2MaxConversationSlots; ++r) {
    if (dflash2_ring_owner_[r] == slot_id) {
      dflash2_ring_owner_[r] = -1;
      if (mtp_runner_.dflash2_attached()) {
        mtp_runner_.dflash2_reset_slot(r);
      }
    }
  }
}

uint32_t Qwen4Runner::dflash2_ring_for_slot(int slot_id) noexcept {
  if (max_slots_ <= 1u || slot_id < 0) return 0u;
  const int idx = slot_index(slot_id);
  if (idx < 0) return 0u;
  ConversationSlot& s = slots_[static_cast<size_t>(idx)];
  if (s.dflash2_ring_slot >= 0 &&
      static_cast<uint32_t>(s.dflash2_ring_slot) < kDflash2MaxConversationSlots &&
      dflash2_ring_owner_[static_cast<size_t>(s.dflash2_ring_slot)] == slot_id) {
    return static_cast<uint32_t>(s.dflash2_ring_slot);
  }
  // 1. Prefer an unowned ring slot (zero collisions even after unbounded evictions).
  int chosen = -1;
  for (uint32_t r = 0u; r < kDflash2MaxConversationSlots; ++r) {
    if (dflash2_ring_owner_[r] < 0) {
      chosen = static_cast<int>(r);
      break;
    }
  }
  // 2. Otherwise steal the LRU idle (non-busy) owner's ring slot cleanly.
  if (chosen < 0) {
    uint64_t oldest = ~0ULL;
    for (uint32_t r = 0u; r < kDflash2MaxConversationSlots; ++r) {
      const int oi = slot_index(dflash2_ring_owner_[r]);
      if (oi < 0) {
        chosen = static_cast<int>(r);
        break;
      }
      const ConversationSlot& owner = slots_[static_cast<size_t>(oi)];
      if (!owner.busy && owner.last_use < oldest) {
        oldest = owner.last_use;
        chosen = static_cast<int>(r);
      }
    }
  }
  if (chosen < 0) chosen = 0;  // >8 concurrent busy slots fallback
  const int prev_owner = dflash2_ring_owner_[static_cast<size_t>(chosen)];
  if (prev_owner >= 0 && prev_owner != slot_id) {
    const int pi = slot_index(prev_owner);
    if (pi >= 0) slots_[static_cast<size_t>(pi)].dflash2_ring_slot = -1;
  }
  dflash2_ring_owner_[static_cast<size_t>(chosen)] = slot_id;
  s.dflash2_ring_slot = chosen;
  if (mtp_runner_.dflash2_attached()) {
    mtp_runner_.dflash2_reset_slot(static_cast<uint32_t>(chosen));
  }
  return static_cast<uint32_t>(chosen);
}

uint32_t Qwen4Runner::dflash2_ring_for_bound_slot() noexcept {
  return (max_slots_ > 1u && bound_slot_ >= 0) ? dflash2_ring_for_slot(bound_slot_) : 0u;
}

void Qwen4Runner::reuse_limits(uint32_t total_len, uint32_t* max_reuse, uint32_t* align_mod) const {
  // Mirrors restore_best_prefix_checkpoint(): `aligned_max_reuse` preserves 64-aligned chunk
  // parity for aligned checkpoints; `plan_slot_reuse` separately allows `total_len - 1` for
  // zero-copy exact live hits and exact unaligned turn-boundary / pre-<think> checkpoints.
  const SlotReuseLimits lim =
      compute_slot_reuse_limits(total_len, state_.max_chunk(), uses_chunk64_prefill_align());
  *max_reuse = lim.aligned_max_reuse;
  *align_mod = lim.align_mod;
}

void Qwen4Runner::sync_bound_slot() {
  const int idx = slot_index(bound_slot_);
  if (idx < 0) return;
  ConversationSlot& s = slots_[static_cast<size_t>(idx)];
  s.history = state_.token_history();
  s.vision = live_vision_;  // V08: the slot's rows are the live conversation's rows
  s.rope = state_.rope();
  s.seq_len = std::min<uint32_t>(state_.seq_len(), static_cast<uint32_t>(s.history.size()));
  s.mtp = mtp_runner_.save_slot_state();
  s.qsa_i8_built_pools = state_.qsa_i8_built_pools();
  s.qsa_hisa_built_super = state_.qsa_hisa_built_super();
}

void Qwen4Runner::gc_checkpoints() {
  std::vector<PrefixLineage> lineages;
  for (const auto& s : slots_) {
    if (s.id == bound_slot_) continue;
    // V08: a slot pairs with a checkpoint only when its pictures agree too.
    lineages.push_back(PrefixLineage{&s.history, s.seq_len, s.vision});
  }
  lineages.push_back(PrefixLineage{
      &state_.token_history(),
      std::min<uint32_t>(state_.seq_len(), static_cast<uint32_t>(state_.token_history().size())),
      live_vision_});
  prefix_cache_.retain_pairable(lineages);
}

Result<void> Qwen4Runner::reset_bound_slot() {
  last_verify_.slot_id = -1;
  last_verify_.commit_n = 0;
  // Everything Qwen4Runner::reset() does for the live conversation, except forgetting the other
  // resident conversations and their checkpoints. The MTP reset zeroes only the bound slot's rows.
  if (bound_slot_ >= 0) {
    if (BatchSpecExtState* ext = find_ext(&batch_spec_); ext != nullptr) {
      ext->v21_slot_state.erase(bound_slot_);
      ext->v21_fairness.clear_slot(bound_slot_);
    }
  }
  if (xe::seq::paged_kv_enabled() && bound_slot_ >= 0) {
    if (BatchSpecExtState* ext = find_ext(&batch_spec_); ext != nullptr) {
      auto pit = ext->slot_to_paged_id.find(bound_slot_);
      if (pit != ext->slot_to_paged_id.end()) {
        ext->paged_radix.release_slot(pit->second);
        ext->slot_to_paged_id.erase(pit);
      }
    }
  }
  mtp_runner_.discard_shadow_authority();
  mtp_runner_.reset();
  if (mtp_runner_.dflash2_attached()) {
    const uint32_t dslot = dflash2_ring_for_bound_slot();
    mtp_runner_.dflash2_select_slot(dslot);
    mtp_runner_.dflash2_reset_slot(dslot);
  }
  bound_disk_chain().clear();
  live_vision_ = arcjet::vision::SpanQuery{};  // V08: nothing left in the rows
  auto r = state_.reset();
  if (!r.ok()) return r;
  sync_bound_slot();  // persist the zeroed INT8/HISA watermarks + reset MTP slot bookkeeping
  gc_checkpoints();
  return Result<void>::Ok();
}

Result<void> Qwen4Runner::bind_slot_index(size_t idx) {
  last_verify_.slot_id = -1;
  last_verify_.commit_n = 0;
  ConversationSlot& s = slots_[idx];
  const bool switching = (s.id != bound_slot_);
  const bool base_moves = (s.base != state_.slot_base());
  if (switching) {
    // v1.8 T08 + Review 1 (#8): materialize any pending HCW_LAZY DeltaNet commit BEFORE leaving
    // the active slot, propagating any GPU error cleanly!
    if (recurrent_live_) {
      auto fl = mtp_runner_.flush_lazy_deltanet_commit();
      if (!fl.ok()) return fl;
    }
    // The state arena keeps the previous conversation's recurrent state; it is not this one's.
    recurrent_live_ = false;
    mtp_runner_.discard_shadow_authority();
    // v1.8 Review 1 (#15): single-slot Eagle3CpuDrafter KV belongs to the outgoing conversation;
    // reset it cleanly on slot switch so the incoming slot never drafts from stale aux KV!
    mtp_runner_.sync_eagle3_to_pos(0u);
    // v2.0 S4: Clear outgoing slot's lookup + AgSpec shadow state on non-parked slot switches
    // (O(1) no-op when already swapped/cleared by `park_sequence` before `unpark_sequence`).
    mtp_runner_.clear_lookup_proposer();
    // Ticket 32b: a deferred capture is owed by a slot, not by "whatever is bound": it follows its slot.
    const int bi = slot_index(bound_slot_);
    if (bi >= 0 && ssd_capture_pending_) {
      slots_[static_cast<size_t>(bi)].capture_owed = true;
      ssd_capture_pending_ = false;
    }
    if (s.capture_owed) {
      ssd_capture_pending_ = true;
      s.capture_owed = false;
    }
  }
  auto r = state_.bind_kv_rows(s.base, s.rows);
  if (!r.ok()) return r;
  r = mtp_runner_.bind_kv_rows(s.base, s.rows);
  if (!r.ok()) return r;
  if (base_moves) decode_graph_.invalidate_recorded();
  state_.token_history() = s.history;
  state_.set_seq_len(s.seq_len);
  state_.set_rope(s.rope);
  live_vision_ = s.vision;  // V08: what the bound rows contain
  if (switching) {
    // v1.6 T07: restore this conversation's own INT8/HISA watermarks (fresh slots hold none).
    state_.restore_qsa_indexer_aux_watermarks(s.qsa_i8_built_pools, s.qsa_hisa_built_super,
                                             s.seq_len);
  } else {
    state_.clamp_qsa_indexer_aux_watermarks(state_.seq_len());
  }
  mtp_runner_.load_slot_state(s.mtp);
  bound_slot_ = s.id;
  if (mtp_runner_.dflash2_attached()) {
    mtp_runner_.dflash2_select_slot(dflash2_ring_for_slot(s.id));
  }
  return Result<void>::Ok();
}

Result<void> Qwen4Runner::plan_and_bind_slot(const std::vector<uint32_t>& tokens,
                                             uint32_t max_new_tokens,
                                             uint32_t max_slot_rows) {
  const auto t0 = std::chrono::steady_clock::now();
  // Ticket 02 (v1.6): invalidate any previous request's verify-tail metadata. The exact
  // prompt-end checkpoint flag is armed on the bound ConversationSlot below (per-slot so a peer
  // request cannot steal or clear it).
  last_verify_.slot_id = -1;
  last_verify_.commit_n = 0;
  const uint32_t pool = state_.arena_rows();
  const uint32_t ctx_cap = effective_request_context_cap(max_slot_rows, state_.max_context_rows());
  const uint32_t total = static_cast<uint32_t>(tokens.size());
  // Unknown budget (tools, older callers): reserve up to the per-request context cap (NOT the whole
  // decoupled pool, so 4x200K requests in an 800K pool admit simultaneously with zero room waits).
  const uint32_t budget =
      (max_new_tokens > 0u) ? max_new_tokens : (ctx_cap > total ? ctx_cap - total : 0u);
  const uint32_t need = slot_reservation_rows(total, budget, pool, ctx_cap);
  if (total > ctx_cap) {
    return Result<void>::Err(ErrorCode::OUT_OF_MEMORY, "Sequence length exceeds allocated context");
  }
  sync_bound_slot();
  const uint32_t i8_kpool =
      (weights_.config().indexer_compress_ratio > 0u) ? weights_.config().indexer_compress_ratio : 4u;
  auto clamp_slot_watermarks = [&](ConversationSlot& c, uint32_t cap_pos) {
    for (auto& b : c.qsa_i8_built_pools) b = std::min(b, cap_pos / i8_kpool);
    for (auto& s : c.qsa_hisa_built_super) s = std::min(s, cap_pos / (i8_kpool * 16u));
    c.mtp.i8_built_pools = std::min(c.mtp.i8_built_pools, c.mtp.seq_len / i8_kpool);
  };

  uint32_t max_reuse = 0u, align_mod = 1u;
  reuse_limits(total, &max_reuse, &align_mod);
  // V08: the request's images, and every slot's.
  const arcjet::vision::SpanQuery req_vision =
      arcjet::vision::make_span_query(tokens.data(), tokens.size(), request_spans_);
  auto decide = [&]() {
    std::vector<SlotReuseView> views;
    views.reserve(slots_.size());
    for (const auto& s : slots_) {
      SlotReuseView v{s.id, &s.history, s.seq_len, s.own_from,
                      s.id == bound_slot_ && recurrent_live_ && !s.busy, s.last_use,
                      /*busy=*/s.busy,  // ticket 32b: a request in flight: fork only, never in place
                      /*vision=*/s.vision};
      views.push_back(v);
    }
    return plan_slot_reuse(views, tokens, max_reuse, align_mod,
                           [&](uint32_t lcp) {
                             return prefix_cache_.peek_best_pos(tokens, lcp, align_mod, req_vision);
                           },
                           [&](uint32_t lcp) {
                             return prefix_cache_.peek_best_pos(tokens, lcp, 1u, req_vision);
                           },
                           req_vision);
  };
  SlotReuseDecision d = decide();
  // A large capture deferred to idle, but the server was not idle. Unless this request continues that
  // same conversation in place (its own capture will cover the prefix), write it now while its rows and
  // checkpoints are still resident: below it may be moved or evicted, and a later idle capture would
  // only see the new conversation. Ticket 32b: owed captures follow their slot (several can be owed
  // when requests overlap); slots with a request in flight are left alone (their own end covers it).
  if (any_capture_owed()) {
    const int keep = (d.action == SlotReuseAction::InPlace) ? d.slot : -1;
    const int before = bound_slot_;
    auto rc = run_owed_captures_except(keep);
    if (!rc.ok()) return rc;
    if (bound_slot_ != before) d = decide();  // a capture rebound the engine: live states changed
  }

  auto extents = [&](int pinned_id) {
    std::vector<SlotExtent> e;
    e.reserve(slots_.size());
    for (const auto& s : slots_) {
      SlotExtent x{s.id, s.base, s.rows, s.last_use, s.id == pinned_id};
      x.fixed = s.busy;  // ticket 32b: in flight: never evicted or moved
      e.push_back(x);
    }
    return e;
  };
  auto evict = [&](const std::vector<int>& ids) {
    BatchSpecExtState* ext = find_ext(&batch_spec_);
    const bool paged_on = xe::seq::paged_kv_enabled();
    for (int id : ids) {
      const int i = slot_index(id);
      if (i < 0) continue;
      if (ext != nullptr) {
        ext->v21_slot_state.erase(id);
        ext->v21_fairness.clear_slot(id);
        if (paged_on) {
          auto pit = ext->slot_to_paged_id.find(id);
          if (pit != ext->slot_to_paged_id.end()) {
            ext->paged_radix.release_slot(pit->second);
            ext->slot_to_paged_id.erase(pit);
          }
        }
      }
      if (id == bound_slot_) {
        bound_slot_ = -1;
        recurrent_live_ = false;
      }
      release_dflash2_ring_slot(id);
      slots_.erase(slots_.begin() + i);
      ++slot_stats_.evictions;
    }
  };
  uint64_t copied = 0u;
  // Compaction (plan_slot_placement): slide resident slots down; their rows, MTP rows and bookkeeping
  // move with them (contents unchanged, so their SSD chains stay valid).
  auto apply_moves = [&](const std::vector<SlotMove>& moves) -> Result<void> {
    for (const auto& m : moves) {
      const int i = slot_index(m.id);
      if (i < 0) continue;
      ConversationSlot& s = slots_[static_cast<size_t>(i)];
      if (s.base == m.new_base) continue;
      auto r = state_.copy_kv_rows(s.base, m.new_base, s.seq_len);
      if (r.ok()) r = mtp_runner_.copy_kv_rows(s.base, m.new_base, s.seq_len);
      if (!r.ok()) return r;
      s.mtp.dirty_end = std::max(s.mtp.dirty_end, s.rows);  // rows past seq_len hold old data
      s.base = m.new_base;
      copied += s.seq_len;
      ++slot_stats_.moves;
      ++slot_stats_.compactions;
    }
    return Result<void>::Ok();
  };
  // At the slot-count limit a new conversation first drops the least recently used one (not `keep`).
  auto make_room_for_one = [&](int keep) {
    if (slots_.size() < max_slots_) return;
    int victim = -1;
    uint64_t oldest = ~0ULL;
    for (const auto& s : slots_) {
      if (s.id != keep && !s.busy && s.last_use < oldest) {
        oldest = s.last_use;
        victim = s.id;
      }
    }
    if (victim >= 0) evict({victim});
  };

  // Ticket 32b: no room now, but requests in flight will give rows back: the caller retries later.
  const bool any_busy = std::any_of(slots_.begin(), slots_.end(), [](const ConversationSlot& c) { return c.busy; });
  auto no_room = [&]() {
    if (any_busy) {
      return Result<void>::Err(ErrorCode::UNAVAILABLE,
                               "conversation slot: no room while other requests are in flight");
    }
    return Result<void>::Err(ErrorCode::OUT_OF_MEMORY, "conversation slot: no room");
  };
  int target_id = -1;
  bool pushed_new_slot = false;
  SlotReuseAction action = d.action;
  if (action == SlotReuseAction::Fork) {
    make_room_for_one(d.slot);
    const int src_i0 = slot_index(d.slot);
    const bool src_busy = src_i0 >= 0 && slots_[static_cast<size_t>(src_i0)].busy;
    if (slots_.size() >= max_slots_) {
      action = src_busy ? SlotReuseAction::NewSlot : SlotReuseAction::InPlace;
    } else {
      const SlotPlacement pl = plan_slot_placement(pool, extents(d.slot), need, -1);
      if (!pl.ok) {
        // No room beside the source: continue it in place instead; never a slot with a request in flight
        // (ticket 32b): then a new slot, which waits for room like any other.
        action = src_busy ? SlotReuseAction::NewSlot : SlotReuseAction::InPlace;
      } else {
        evict(pl.evict);
        if (auto rm = apply_moves(pl.moves); !rm.ok()) return rm;
        const int src_i = slot_index(d.slot);
        ConversationSlot n;
        n.id = next_slot_id_++;
        n.base = pl.base;
        n.rows = need;
        const ConversationSlot& src = slots_[static_cast<size_t>(src_i)];
        const uint32_t p = std::min(d.reuse_pos, src.seq_len);
        auto r = state_.copy_kv_rows(src.base, n.base, p);
        if (r.ok()) r = mtp_runner_.copy_kv_rows(src.base, n.base, p);
        if (!r.ok()) return r;
        copied += p;
        n.history.assign(src.history.begin(), src.history.begin() + p);
        n.seq_len = p;
        n.vision = req_vision;  // V08: rows [0, p) agree with the request by construction
        {
          std::vector<arcjet::vision::VisionSpan> kept_spans;
          for (const auto& sp : src.rope.spans) {
            if (sp.tok_begin < p) kept_spans.push_back(sp);
          }
          n.rope.set(std::move(kept_spans));
        }
        n.mtp = src.mtp;
        n.mtp.seq_len = std::min(n.mtp.seq_len, p);
        n.qsa_i8_built_pools = src.qsa_i8_built_pools;
        n.qsa_hisa_built_super = src.qsa_hisa_built_super;
        clamp_slot_watermarks(n, p);
        n.mtp.dirty_end = need;  // rows past the copied prefix hold whatever was there before
        n.last_use = ++slot_clock_;
        slots_.push_back(std::move(n));
        target_id = slots_.back().id;
        ++slot_stats_.forks;
      }
    }
  }
  if (action == SlotReuseAction::InPlace) {
    const int i = slot_index(d.slot);
    const SlotPlacement pl = plan_slot_placement(pool, extents(-1), need, d.slot);
    if (!pl.ok) return no_room();
    evict(pl.evict);
    if (auto rm = apply_moves(pl.moves); !rm.ok()) return rm;
    ConversationSlot& s = slots_[static_cast<size_t>(slot_index(d.slot))];
    (void)i;
    // Cutting the slot's history back to `keep` (below) leaves the shared state arena at the OLD length:
    // it must not be taken for a zero-copy live hit at `keep` (deploy #6 review: a bound conversation
    // that moved to grow, with a prompt that leaves its last answer early, resumed on that stale state).
    auto cut_history = [&](ConversationSlot& c, uint32_t keep) {
      if (keep >= c.seq_len) return;
      if (c.id == bound_slot_) recurrent_live_ = false;
      c.history.resize(std::min<size_t>(c.history.size(), keep));
      c.seq_len = keep;
      // V08: spans starting at or after the kept length are no longer in the slot.
      c.vision.spans.erase(std::remove_if(c.vision.spans.begin(), c.vision.spans.end(),
                                          [keep](const arcjet::vision::KeySpan& sp) {
                                            return sp.tok_begin >= keep;
                                          }),
                           c.vision.spans.end());
      if (c.vision.unknown_from >= keep) c.vision.unknown_from = arcjet::vision::kNoSpanLimit;
      if (!c.rope.spans.empty()) {
        std::vector<arcjet::vision::VisionSpan> kept_spans;
        for (const auto& sp : c.rope.spans) {
          if (sp.tok_begin < keep) kept_spans.push_back(sp);
        }
        c.rope.set(std::move(kept_spans));
      }
      c.mtp.seq_len = std::min(c.mtp.seq_len, keep);
      clamp_slot_watermarks(c, keep);
    };
    if (pl.base != s.base) {
      // Grow by moving: keep only the rows the restore will reuse.
      const uint32_t keep = std::min(d.reuse_pos, s.seq_len);
      auto r = state_.copy_kv_rows(s.base, pl.base, keep);
      if (r.ok()) r = mtp_runner_.copy_kv_rows(s.base, pl.base, keep);
      if (!r.ok()) return r;
      // MTP rows move with it (as for a fork): valid up to `keep`, the rest of the new range is dirty.
      cut_history(s, keep);
      s.mtp.dirty_end = need;
      copied += keep;
      ++slot_stats_.moves;
    } else if (need > s.rows) {
      s.mtp.dirty_end = std::max(s.mtp.dirty_end, need);  // grown rows may hold stale data
    } else if (s.seq_len > need) {
      // A smaller reservation than the rows it holds (e.g. a regenerate with a smaller max_tokens): the
      // rows past `need` go back to the pool, so the slot must not claim them even if the restore below
      // fails before it truncates (a later move / relocation copies `seq_len` rows).
      cut_history(s, std::min(d.reuse_pos, need));
    }
    s.base = pl.base;
    s.rows = need;
    s.last_use = ++slot_clock_;
    target_id = s.id;
    ++slot_stats_.in_place;
  } else if (action == SlotReuseAction::NewSlot) {
    // Sticky base: only relocate a tiny idle conversation (`seq_len <= kStickyRelocateMaxSeqLen == 2048`)
    // when a free gap fits it without eviction or compaction; never copy 10K-200K KV rows across DRAM.
    int bi = slot_index(bound_slot_);
    if (sticky_new_slots_ && bi >= 0 && !slots_[static_cast<size_t>(bi)].busy &&
        slots_[static_cast<size_t>(bi)].base == state_.slot_base() &&
        slots_[static_cast<size_t>(bi)].seq_len <= kStickyRelocateMaxSeqLen) {
      make_room_for_one(bound_slot_);
      bi = slot_index(bound_slot_);
    } else {
      make_room_for_one(-1);
      bi = -1;
    }
    if (slots_.size() >= max_slots_) {
      return no_room();
    }
    uint32_t sticky_base = 0u;
    bool sticky = false;
    if (bi >= 0) {
      ConversationSlot& b = slots_[static_cast<size_t>(bi)];
      const StickyRelocationPlan sr = plan_sticky_new_slot_relocation(
          pool, extents(-1), b.id, b.seq_len, state_.slot_base(), need, sticky_new_slots_);
      if (sr.relocate) {
        if (b.seq_len > 0u) {
          auto r = state_.copy_kv_rows(sr.new_slot_base, sr.moved_bound_base, b.seq_len);
          if (r.ok()) r = mtp_runner_.copy_kv_rows(sr.new_slot_base, sr.moved_bound_base, b.seq_len);
          if (!r.ok()) return r;
        }
        b.mtp.dirty_end = std::max(b.mtp.dirty_end, b.rows);
        b.base = sr.moved_bound_base;
        copied += b.seq_len;
        ++slot_stats_.moves;
        ++slot_stats_.sticky_relocations;
        sticky_base = sr.new_slot_base;
        sticky = true;
      }
    }
    SlotPlacement pl;
    if (sticky) {
      pl.ok = true;
      pl.base = sticky_base;
    } else {
      pl = plan_slot_placement(pool, extents(-1), need, -1);
    }
    if (!pl.ok) return no_room();
    evict(pl.evict);
    if (auto rm = apply_moves(pl.moves); !rm.ok()) return rm;
    ConversationSlot n;
    n.id = next_slot_id_++;
    n.base = pl.base;
    n.rows = need;
    n.vision = req_vision;  // V08
    n.last_use = ++slot_clock_;
    slots_.push_back(std::move(n));
    target_id = slots_.back().id;
    pushed_new_slot = true;
    ++slot_stats_.new_slots;
  }
  const int prev_bound = bound_slot_;
  const int ti = slot_index(target_id);
  if (ti < 0) return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "conversation slot: lost target");
  auto r = bind_slot_index(static_cast<size_t>(ti));
  if (!r.ok()) {
    if (pushed_new_slot) {
      const int cleanup_i = slot_index(target_id);
      if (cleanup_i >= 0) slots_.erase(slots_.begin() + cleanup_i);
    }
    return r;
  }
  if (prev_bound != target_id) ++slot_stats_.switches;
  slots_[static_cast<size_t>(ti)].prompt_end_cp_pending = true;
  gc_checkpoints();

  slot_stats_.copied_rows += copied;
  slot_stats_.last_slot = target_id;
  slot_stats_.last_action = action_name(action);
  slot_stats_.last_reuse_tokens = d.reuse_pos;
  slot_stats_.last_bind_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  uint64_t used = 0u;
  for (const auto& s : slots_) used += s.rows;
  const ConversationSlot& b = slots_[static_cast<size_t>(ti)];
  std::fprintf(stderr,
               "[arcjet-slot] action=%s slot=%d src=%d base=%u rows=%u reuse=%u lcp=%u copied=%llu "
               "switch=%d resident=%zu rows_used=%llu/%u bind_ms=%.1f\n",
               slot_stats_.last_action, target_id, d.slot, b.base, b.rows, d.reuse_pos, d.lcp,
               static_cast<unsigned long long>(copied), prev_bound != target_id ? 1 : 0, slots_.size(),
               static_cast<unsigned long long>(used), pool, slot_stats_.last_bind_ms);
  return Result<void>::Ok();
}

void Qwen4Runner::finish_request_slot() {
  // v1.8 T08: guarantee any pending HCW_LAZY DeltaNet commit is flushed at turn end even when
  // slots=1 (or before turn-boundary checkpoint capture).
  if (mtp_runner_.is_ready()) {
    (void)mtp_runner_.flush_lazy_deltanet_commit();
  }
  if (max_slots_ <= 1u) return;
  const int idx = slot_index(bound_slot_);
  if (idx < 0) return;
  ConversationSlot& s = slots_[static_cast<size_t>(idx)];
  const uint32_t used = std::min<uint32_t>(state_.seq_len(), static_cast<uint32_t>(state_.token_history().size()));

  // Ticket 02 (v1.6): exact turn-boundary checkpoint at the emitted-token boundary (aligned or
  // unaligned) whenever the live recurrent state is exact at `used`. The next turn can restore
  // prev_prompt + prev_generated with zero re-prefill; the prompt-end variant saved at first decode
  // covers <think>-stripped continuations.
  // V05: a picture conversation writes no turn-boundary checkpoint and no SSD entry. V08's keys
  // would make both safe, but that capture path has never run with pictures, so the block stays
  // and is now stated through the key: only a conversation whose rows hold no picture is captured.
  if (recurrent_live_ && used > 0u && state_.seq_len() == used && live_vision_.trivial()) {
    const uint32_t last_cp =
        prefix_cache_.peek_best_pos(state_.token_history(), used, 1u, live_vision_);
    const uint32_t target_cp = plan_turn_boundary_checkpoint_pos(used, last_cp, 1u);
    if (target_cp > 0u) {
      (void)save_prefix_checkpoint(/*pinned=*/false, /*allow_unaligned_turn_boundary=*/true);
      if (has_disk_cache()) (void)capture_turn_boundary_to_disk();
    }
  }

  // Ticket 54 (Roadmap #8): grow and publish completed 64-token pages into opt-in PagedRadixPool.
  if (xe::seq::paged_kv_enabled()) {
    if (BatchSpecExtState* ext = find_ext(&batch_spec_);
        ext != nullptr && ext->paged_radix.total_pages() > 0u) {
      auto it = ext->slot_to_paged_id.find(s.id);
      if (it == ext->slot_to_paged_id.end()) {
        const auto acq = ext->paged_radix.acquire_slot(state_.token_history(), used, live_vision_);
        if (acq.ok) {
          ext->slot_to_paged_id[s.id] = acq.slot_id;
          (void)ext->paged_radix.commit_slot_tokens(acq.slot_id, state_.token_history(),
                                                    live_vision_);
        }
      } else {
        if (ext->paged_radix.grow_slot(it->second, used)) {
          (void)ext->paged_radix.commit_slot_tokens(it->second, state_.token_history(),
                                                    live_vision_);
        }
      }
    }
  }

  const uint32_t trimmed =
      slot_trimmed_rows(used, s.rows, slot_idle_headroom_rows(state_.arena_rows()));
  if (trimmed >= s.rows) return;
  // Same base: the recorded graphs stay valid; only the capacity (every write bound) shrinks.
  if (!state_.bind_kv_rows(s.base, trimmed).ok()) return;
  if (!mtp_runner_.bind_kv_rows(s.base, trimmed).ok()) {
    (void)state_.bind_kv_rows(s.base, s.rows);
    return;
  }
  s.rows = trimmed;
  sync_bound_slot();
  const int i2 = slot_index(bound_slot_);
  if (i2 >= 0) slots_[static_cast<size_t>(i2)].mtp.dirty_end =
      std::min(slots_[static_cast<size_t>(i2)].mtp.dirty_end, trimmed);
}

SlotStats Qwen4Runner::slot_stats() const {
  SlotStats st = slot_stats_;
  st.pool_rows = state_.arena_rows();
  st.resident = static_cast<uint32_t>(slots_.size());
  uint64_t used = 0u;
  for (const auto& s : slots_) used += s.rows;
  st.rows_used = (max_slots_ > 1u) ? used : state_.max_seq_len();
  const auto& ms = mtp_runner_.stats();
  st.batched_graph_lru_hits = ms.batched_graph_lru_hits;
  st.batched_graph_lru_misses = ms.batched_graph_lru_misses;
  st.batched_graph_lru_evictions = ms.batched_graph_lru_evictions;
  st.batched_graph_dev_invalidations = ms.batched_graph_dev_invalidations;
  return st;
}

std::vector<ConversationSlot> Qwen4Runner::resident_slots() {
  sync_bound_slot();
  return slots_;
}

std::vector<uint64_t>& Qwen4Runner::bound_disk_chain() {
  if (max_slots_ > 1u && bound_slot_ >= 0) {
    const int i = slot_index(bound_slot_);
    if (i >= 0) return slots_[static_cast<size_t>(i)].disk_chain;
  }
  return legacy_disk_chain_;
}

uint32_t Qwen4Runner::bound_disk_chain_sections() const {
  if (max_slots_ > 1u && bound_slot_ >= 0) {
    const int i = slot_index(bound_slot_);
    if (i >= 0) return slots_[static_cast<size_t>(i)].disk_chain_sections;
  }
  return legacy_disk_chain_sections_;
}

void Qwen4Runner::set_bound_disk_chain_sections(uint32_t n) {
  if (max_slots_ > 1u && bound_slot_ >= 0) {
    const int i = slot_index(bound_slot_);
    if (i >= 0) {
      slots_[static_cast<size_t>(i)].disk_chain_sections = n;
      return;
    }
  }
  legacy_disk_chain_sections_ = n;
}

void Qwen4Runner::trim_bound_disk_chain(uint32_t pos) {
  std::vector<uint64_t>& chain = bound_disk_chain();
  if (!has_disk_cache() || chain.empty()) return;
  const uint64_t BT = disk_cache_->config().block_tokens;
  size_t keep = 0;
  while (keep < chain.size() && (static_cast<uint64_t>(keep) + 1u) * BT + kDiskChainMarginRows <= pos) ++keep;
  chain.resize(keep);
}

// ---- Ticket 32b: several requests in flight (parking between scheduler turns) ----

void Qwen4Runner::mark_bound_busy() noexcept {
  const int idx = slot_index(bound_slot_);
  if (idx >= 0) slots_[static_cast<size_t>(idx)].busy = true;
}

uint32_t Qwen4Runner::busy_slots() const noexcept {
  uint32_t n = 0u;
  for (const auto& s : slots_) n += s.busy ? 1u : 0u;
  return n;
}

bool Qwen4Runner::any_capture_owed() const noexcept {
  if (ssd_capture_pending_) return true;
  for (const auto& s : slots_) {
    if (s.capture_owed) return true;
  }
  return false;
}

Result<void> Qwen4Runner::run_owed_captures_except(int keep) {
  auto log_early = [&](const Result<void>& rc) {
    ++slot_stats_.early_captures;
    std::fprintf(stderr,
                 "[arcjet-ssd-cache] pending capture ran before leaving the conversation (%s) in %.1f ms\n",
                 rc.ok() ? "ok" : rc.message().c_str(), last_ssd_capture_ms());
  };
  const int bi = slot_index(bound_slot_);
  const bool bound_busy = bi >= 0 && slots_[static_cast<size_t>(bi)].busy;
  if (ssd_capture_pending_ && bound_slot_ != keep && !bound_busy) {
    log_early(spill_prefix_to_disk(/*allow_streamed=*/true));
    sync_bound_slot();
  }
  for (size_t i = 0; i < slots_.size(); ++i) {
    if (!slots_[i].capture_owed || slots_[i].busy || slots_[i].id == keep) continue;
    // Bind the slot that owes the capture (its flag becomes the runner's pending flag), write it.
    sync_bound_slot();
    auto r = bind_slot_index(i);
    if (!r.ok()) return r;
    log_early(spill_prefix_to_disk(/*allow_streamed=*/true));
    sync_bound_slot();
  }
  return Result<void>::Ok();
}

Result<void> Qwen4Runner::run_owed_captures() {
  if (!has_disk_cache()) {
    ssd_capture_pending_ = false;
    for (auto& s : slots_) s.capture_owed = false;
    return Result<void>::Ok();
  }
  if (max_slots_ <= 1u) {
    if (!ssd_capture_pending_) return Result<void>::Ok();
    return spill_prefix_to_disk(/*allow_streamed=*/true);
  }
  if (ssd_capture_pending_) {
    auto r = spill_prefix_to_disk(/*allow_streamed=*/true);
    sync_bound_slot();
    if (!r.ok()) return r;
  }
  for (size_t i = 0; i < slots_.size(); ++i) {
    if (!slots_[i].capture_owed || slots_[i].busy) continue;
    sync_bound_slot();
    auto r = bind_slot_index(i);
    if (!r.ok()) return r;
    r = spill_prefix_to_disk(/*allow_streamed=*/true);
    sync_bound_slot();
    if (!r.ok()) return r;
  }
  return Result<void>::Ok();
}

void Qwen4Runner::free_parked(ParkedSequence& p) noexcept {
  if (p.dev != nullptr) {
    // v1.9: Destroy EVERY command list that may have baked `p.dev` BEFORE `zeMemFree(p.dev)`
    // so Intel Level Zero never retains a freed `NEO::GraphicsAllocation*` across VA reuse (ABA)
    // or crashes inside `zeCommandListReset`!
    (void)mtp_runner_.invalidate_batched_graphs_for_dev(p.dev);
    if (BatchSpecExtState* ext = find_ext(&batch_spec_); ext != nullptr) {
      invalidate_graphs_for_parked_dev(ext, p.dev);
    }
    if (batch_spec_.draft_cl.is_initialized()) {
      batch_spec_.draft_cl.shutdown();
    }
    if (batch_spec_.commit_cl.is_initialized()) {
      batch_spec_.commit_cl.shutdown();
    }
    if (prefill_cl_has_parked_dev_) {
      prefill_cl_.shutdown();
      prefill_cl_has_parked_dev_ = false;
    }
    if (park_cl_.is_initialized()) {
      park_cl_.shutdown();
    }
    parked_gen_.on_free(p.dev);
    allocator_.free_device_arena(p.dev);
  }
  p.dev = nullptr;
  p.dev_bytes = 0u;
  p.parked = false;
  p.recurrent_trimmed = false;
}

Result<void> Qwen4Runner::park_sequence(ParkedSequence* out,
                                        void** partial_res_hc_dev_io,
                                        uint64_t* partial_res_hc_cap_io,
                                        uint64_t* partial_res_hc_valid_out) {
  if (out == nullptr) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "park_sequence: null out");
  }
  const int idx = slot_index(bound_slot_);
  if (max_slots_ <= 1u || idx < 0) {
    return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "park_sequence: no bound conversation slot");
  }
  const bool want_partial =
      (partial_res_hc_dev_io != nullptr && partial_res_hc_cap_io != nullptr &&
       partial_res_hc_valid_out != nullptr);
  uint64_t partial_need = 0u;
  if (want_partial) {
    *partial_res_hc_valid_out = 0u;
    if (has_partial_layer_group() && prefill_.chunk_len > 0u) {
      const auto& pcfg = weights_.config();
      const uint64_t flat = static_cast<uint64_t>(pcfg.hc_count) * pcfg.hidden_size;
      partial_need = static_cast<uint64_t>(prefill_.chunk_len) * flat * sizeof(float);
    }
  }

  sync_bound_slot();
  const uint64_t arena = state_.recurrent_arena_bytes();
  const uint64_t hb = mtp_runner_.is_ready() ? mtp_runner_.h_backbone_last_bytes() : 0u;
  const uint64_t need = arena + hb;
  if (out->dev == nullptr || out->dev_bytes < need) {
    free_parked(*out);
    // Ticket 44: every byte [0, need) is immediately overwritten by the copy below; skip the
    // synchronous 63+ MiB gpu_fill_zero on first park while keeping ParkedSequence::dev pooled
    // across all park/unpark cycles of the sequence.
    auto a = allocator_.alloc_device_arena(std::max<uint64_t>(need, 4096u), /*zero_fill=*/false);
    if (!a.ok()) return Result<void>::Err(a.error(), a.message());
    out->dev = a.value();
    out->dev_bytes = need;
    (void)parked_gen_.on_alloc(out->dev);
  }
  if (partial_need > 0u &&
      (*partial_res_hc_dev_io == nullptr || *partial_res_hc_cap_io < partial_need)) {
    if (*partial_res_hc_dev_io != nullptr) {
      if (park_cl_.is_initialized()) park_cl_.shutdown();
      allocator_.free_device_arena(*partial_res_hc_dev_io);
      *partial_res_hc_dev_io = nullptr;
      *partial_res_hc_cap_io = 0u;
    }
    const uint64_t alloc_sz = std::max<uint64_t>(partial_need, 4096u);
    auto pa = allocator_.alloc_device_arena(alloc_sz, /*zero_fill=*/false);
    if (!pa.ok()) return Result<void>::Err(pa.error(), pa.message());
    *partial_res_hc_dev_io = pa.value();
    *partial_res_hc_cap_io = alloc_sz;
  }

  auto* d = static_cast<uint8_t*>(out->dev);
  bool used_batched_park_cl = false;
#ifdef ARCJET_ENABLE_GPU
  if (ctx_.is_initialized()) {
    // v2.0 Speed Track S4: Batch pending lazy DeltaNet flush + direct-from-shadow (or contiguous
    // recurrent_arena) + h_backbone_last + optional partial_res_hc into ONE single command-list
    // submission + 1 sync using high-bandwidth `xe::mtp::copy_f4`.
    if (!park_cl_.is_initialized()) {
      auto ir = park_cl_.init(&ctx_, /*request_mutable=*/false);
      if (!ir.ok()) return ir;
    }
    auto r = park_cl_.reset();
    if (!r.ok()) return r;

    xe::XeExecContext p_exec_nb{};
    p_exec_nb.ctx = &ctx_;
    p_exec_nb.modules = &modules_;
    p_exec_nb.cmd_list = park_cl_.raw_cmd_list();
    p_exec_nb.auto_barrier = false;

    auto append_fast_copy = [&](void* dst_dev, const void* src_dev, uint64_t bytes) -> Result<void> {
      if (bytes == 0u) return Result<void>::Ok();
      if (((reinterpret_cast<uintptr_t>(dst_dev) | reinterpret_cast<uintptr_t>(src_dev) | bytes) &
           15ULL) == 0ULL) {
        return xe::mtp::copy_f4(p_exec_nb, dst_dev, src_dev, bytes);
      }
      return park_cl_.append_memcpy(dst_dev, src_dev, static_cast<size_t>(bytes));
    };

    if (mtp_runner_.is_ready()) {
      r = mtp_runner_.append_park_recurrent_copies(park_cl_, d, arena);
    } else {
      r = append_fast_copy(d, state_.recurrent_arena_dev(), arena);
    }
    if (!r.ok()) return r;
    if (hb > 0u) {
      r = append_fast_copy(d + arena, mtp_runner_.h_backbone_last_dev(), hb);
      if (!r.ok()) return r;
    }
    if (partial_need > 0u) {
      r = append_fast_copy(*partial_res_hc_dev_io, state_.res_hc_dev, partial_need);
      if (!r.ok()) return r;
    }
    r = park_cl_.append_barrier();
    if (!r.ok()) return r;
    r = park_cl_.close();
    if (!r.ok()) return r;
    r = park_cl_.execute_sync();
    if (!r.ok()) return r;

    if (mtp_runner_.is_ready()) {
      mtp_runner_.discard_shadow_authority();
    }
    used_batched_park_cl = true;
  }
#endif
  if (!used_batched_park_cl) {
    // Non-GPU / uninitialized-context fallback: normalize and copy synchronously.
    auto nr = mtp_runner_.normalize_recurrent_state();
    if (!nr.ok()) return nr;
    auto r = allocator_.copy_device(d, state_.recurrent_arena_dev(), static_cast<size_t>(arena));
    if (r.ok() && hb > 0u) {
      r = allocator_.copy_device(d + arena, mtp_runner_.h_backbone_last_dev(),
                                 static_cast<size_t>(hb));
    }
    if (r.ok() && partial_need > 0u) {
      r = allocator_.copy_device(*partial_res_hc_dev_io, state_.res_hc_dev,
                                 static_cast<size_t>(partial_need));
    }
    if (!r.ok()) return r;
  }
  if (want_partial) {
    *partial_res_hc_valid_out = partial_need;
  }

  const uint32_t L = weights_.config().num_hidden_layers;
  out->dn_conv_pos.assign(L, 0u);
  for (uint32_t l = 0; l < L && l < state_.deltanet_states().size(); ++l) {
    out->dn_conv_pos[l] = state_.deltanet_states()[l].conv_pos;
  }
  out->engram_conv_pos = state_.engram_conv_pos();
  mtp_runner_.park_host_state(&out->mtp);
  out->prefill = std::move(prefill_);
  prefill_ = PrefillCursor{};
  out->rope = state_.rope();
  out->slot_id = bound_slot_;
  out->parked = true;
  out->recurrent_trimmed = !recurrent_live_;
  ConversationSlot& s = slots_[static_cast<size_t>(idx)];
  s.busy = true;
  if (ssd_capture_pending_) {
    s.capture_owed = true;
    ssd_capture_pending_ = false;
  }
  // The arena still holds this request's state, but it now belongs to whoever binds next.
  last_verify_.slot_id = -1;
  last_verify_.commit_n = 0;
  recurrent_live_ = false;
  ++slot_stats_.parks;
  return Result<void>::Ok();
}

Result<void> Qwen4Runner::unpark_sequence(ParkedSequence& in,
                                          const void* partial_res_hc_src,
                                          uint64_t partial_res_hc_valid_bytes) {
  last_verify_.slot_id = -1;
  last_verify_.commit_n = 0;
  if (!in.parked || in.dev == nullptr) {
    return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "unpark_sequence: nothing parked");
  }
  const int idx = slot_index(in.slot_id);
  if (idx < 0) {
    return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "unpark_sequence: the parked request's slot is gone");
  }
  if (partial_res_hc_valid_bytes > 0u) {
    if (partial_res_hc_src == nullptr || state_.res_hc_dev == nullptr) {
      return Result<void>::Err(ErrorCode::INTERNAL_ERROR,
                               "unpark_sequence: missing partial res_hc buffer");
    }
    const auto& pcfg = weights_.config();
    const uint64_t max_bytes = static_cast<uint64_t>(state_.max_chunk()) * pcfg.hc_count *
                               pcfg.hidden_size * sizeof(float);
    if (partial_res_hc_valid_bytes > max_bytes) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "unpark_sequence: partial res_hc exceeds scratch");
    }
  }
  sync_bound_slot();
  auto r = bind_slot_index(static_cast<size_t>(idx));
  if (!r.ok()) return r;
  // The upload overwrites the whole state arena: a ping-pong shadow is dead (no copy back needed).
  mtp_runner_.discard_shadow_authority();
  const uint64_t arena = state_.recurrent_arena_bytes();
  const uint64_t hb = mtp_runner_.is_ready() ? mtp_runner_.h_backbone_last_bytes() : 0u;
  const auto* d = static_cast<const uint8_t*>(in.dev);

  bool used_batched_unpark_cl = false;
#ifdef ARCJET_ENABLE_GPU
  if (ctx_.is_initialized()) {
    // v2.0 Speed Track S4: Single command-list submission + 1 sync batching recurrent_arena +
    // h_backbone_last + optional partial_res_hc restore via high-bandwidth `xe::mtp::copy_f4`.
    if (!park_cl_.is_initialized()) {
      auto ir = park_cl_.init(&ctx_, /*request_mutable=*/false);
      if (!ir.ok()) return ir;
    }
    r = park_cl_.reset();
    if (!r.ok()) return r;

    xe::XeExecContext u_exec_nb{};
    u_exec_nb.ctx = &ctx_;
    u_exec_nb.modules = &modules_;
    u_exec_nb.cmd_list = park_cl_.raw_cmd_list();
    u_exec_nb.auto_barrier = false;

    auto append_fast_copy = [&](void* dst_dev, const void* src_dev, uint64_t bytes) -> Result<void> {
      if (bytes == 0u) return Result<void>::Ok();
      if (((reinterpret_cast<uintptr_t>(dst_dev) | reinterpret_cast<uintptr_t>(src_dev) | bytes) &
           15ULL) == 0ULL) {
        return xe::mtp::copy_f4(u_exec_nb, dst_dev, src_dev, bytes);
      }
      return park_cl_.append_memcpy(dst_dev, src_dev, static_cast<size_t>(bytes));
    };

    r = append_fast_copy(state_.recurrent_arena_dev(), d, arena);
    if (!r.ok()) return r;
    if (hb > 0u) {
      r = append_fast_copy(mtp_runner_.h_backbone_last_dev(), d + arena, hb);
      if (!r.ok()) return r;
    }
    if (partial_res_hc_valid_bytes > 0u) {
      r = append_fast_copy(state_.res_hc_dev, partial_res_hc_src, partial_res_hc_valid_bytes);
      if (!r.ok()) return r;
    }
    r = park_cl_.append_barrier();
    if (!r.ok()) return r;
    r = park_cl_.close();
    if (!r.ok()) return r;
    r = park_cl_.execute_sync();
    if (!r.ok()) return r;
    used_batched_unpark_cl = true;
  }
#endif
  if (!used_batched_unpark_cl) {
    r = allocator_.copy_device(state_.recurrent_arena_dev(), d, static_cast<size_t>(arena));
    if (r.ok() && hb > 0u) {
      r = allocator_.copy_device(mtp_runner_.h_backbone_last_dev(), d + arena,
                                 static_cast<size_t>(hb));
    }
    if (r.ok() && partial_res_hc_valid_bytes > 0u) {
      r = allocator_.copy_device(state_.res_hc_dev, partial_res_hc_src,
                                 static_cast<size_t>(partial_res_hc_valid_bytes));
    }
    if (!r.ok()) return r;
  }

  for (uint32_t l = 0; l < in.dn_conv_pos.size() && l < state_.deltanet_states().size(); ++l) {
    state_.deltanet_states()[l].conv_pos = in.dn_conv_pos[l];
  }
  state_.engram_conv_pos() = in.engram_conv_pos;
  mtp_runner_.unpark_host_state(in.mtp);
  mtp_runner_.sync_eagle3_to_pos(state_.seq_len());
  prefill_ = std::move(in.prefill);
  in.prefill = PrefillCursor{};
  state_.set_rope(in.rope);
  recurrent_live_ = !in.recurrent_trimmed;
  in.recurrent_trimmed = false;
  in.parked = false;
  ++slot_stats_.unparks;
  return Result<void>::Ok();
}

Result<void> Qwen4Runner::batched_decode_step(ParkedSequence* const* seqs,
                                              const uint32_t* tokens,
                                              uint32_t M,
                                              uint32_t* next_out,
                                              Qwen4MtpRunner::BatchedProfile* prof,
                                              bool need_logits,
                                              bool allow_screened_logits) {
  if (seqs == nullptr || tokens == nullptr || next_out == nullptr || M == 0u ||
      M > Qwen4MtpRunner::kMaxBatchRows) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "batched_decode_step: bad arguments");
  }
  // v1.8 Review 1 (#8): flush any pending HCW_LAZY DeltaNet commit before batched decode!
  if (recurrent_live_ && mtp_runner_.is_ready()) {
    auto fl = mtp_runner_.flush_lazy_deltanet_commit();
    if (!fl.ok()) return fl;
  }
  // The bound slot's history / length live in Qwen4State: make its table entry current first.
  sync_bound_slot();
  const auto& cfg = weights_.config();
  const uint32_t L = cfg.num_hidden_layers;
  const uint32_t kpool = (cfg.indexer_compress_ratio > 0u) ? cfg.indexer_compress_ratio : 4u;
  Qwen4MtpRunner::BatchedRow rows[Qwen4MtpRunner::kMaxBatchRows];
  ConversationSlot* slot_of[Qwen4MtpRunner::kMaxBatchRows] = {};
  for (uint32_t i = 0; i < M; ++i) {
    ParkedSequence* p = seqs[i];
    const int idx = (p != nullptr && p->parked && p->dev != nullptr) ? slot_index(p->slot_id) : -1;
    if (idx < 0 || p->dn_conv_pos.size() < L || p->prefill.active) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "batched_decode_step: a row is not a parked decoder");
    }
    ConversationSlot& s = slots_[static_cast<size_t>(idx)];
    if (s.seq_len + 1u > s.rows || s.history.size() < s.seq_len) {
      return Result<void>::Err(ErrorCode::OUT_OF_MEMORY, "batched_decode_step: a row's slot is full");
    }
    slot_of[i] = &s;
  }
  const bool batched_i8_active = Qwen4MtpRunner::batched_qsa_i8_active(
      state_.qsa_indexer_i8_enabled(), mtp_runner_.qsa_i8_verify_enabled(),
      weights_.indexer_n_heads(), weights_.indexer_head_dim(), kpool);
  if (batched_i8_active) {
    for (uint32_t i = 0u; i < M; ++i) {
      ConversationSlot& s = *slot_of[i];
      auto ebb = mtp_runner_.ensure_backbone_i8_pools_at(s.base, s.qsa_i8_built_pools,
                                                         s.seq_len / kpool);
      if (!ebb.ok()) return ebb;
    }
  }
  const uint64_t arena = state_.recurrent_arena_bytes();
  const uint64_t hb = mtp_runner_.is_ready() ? mtp_runner_.h_backbone_last_bytes() : 0u;
  for (uint32_t i = 0; i < M; ++i) {
    ConversationSlot& s = *slot_of[i];
    s.history.resize(s.seq_len);
    s.history.push_back(tokens[i]);
    Qwen4MtpRunner::BatchedRow& row = rows[i];
    row.token = tokens[i];
    row.pos = s.seq_len;
    row.slot_base = s.base;
    row.recurrent = static_cast<uint8_t*>(seqs[i]->dev);
    row.rec_gen = parked_gen_.generation(seqs[i]->dev);
    row.dn_conv_pos = seqs[i]->dn_conv_pos.data();
    row.engram_conv_pos = seqs[i]->engram_conv_pos;
    row.history = s.history.data();
    row.h_backbone = (hb > 0u) ? reinterpret_cast<float*>(row.recurrent + arena) : nullptr;
    row.mtp_pos = s.mtp.seq_len;
    row.update_mtp_kv = (hb > 0u && s.mtp.valid && s.mtp.seq_len < s.rows && s.seq_len > 0u);
    row.rope = s.rope.active() ? &s.rope : nullptr;
  }
  auto r = mtp_runner_.run_batched_decode(rows, M, next_out, prof, need_logits,
                                          allow_screened_logits);
  if (!r.ok()) {
    for (uint32_t i = 0; i < M; ++i) slot_of[i]->history.resize(slot_of[i]->seq_len);
    return r;
  }
  const uint32_t ple_ring = (Qwen4Config::ple_conv_kernel_size - 1u) * Qwen4Config::ple_dilation;
  for (uint32_t i = 0; i < M; ++i) {
    ConversationSlot& s = *slot_of[i];
    ParkedSequence* p = seqs[i];
    s.seq_len += 1u;
    if (batched_i8_active) {
      const uint32_t new_pools = s.seq_len / kpool;
      if (s.qsa_i8_built_pools.size() < L) s.qsa_i8_built_pools.assign(L, 0u);
      for (uint32_t l = 0u; l < L; ++l) {
        if (weights_.layers()[l].is_qsa && s.qsa_i8_built_pools[l] < new_pools) {
          s.qsa_i8_built_pools[l] = new_pools;
        }
      }
    }
    if (rows[i].update_mtp_kv) {
      s.mtp.seq_len += 1u;
      s.mtp.dirty_end = std::max(s.mtp.dirty_end, s.mtp.seq_len);
    }
    for (uint32_t l = 0; l < L; ++l) {
      if (!weights_.layers()[l].is_qsa) p->dn_conv_pos[l] = (p->dn_conv_pos[l] + 1u) % 3u;
    }
    p->engram_conv_pos = (p->engram_conv_pos + 1u) % ple_ring;
    if (s.id == bound_slot_) {
      // Still bound (parked without anyone binding since): keep Qwen4State / MTP runner authoritative.
      state_.token_history() = s.history;
      state_.set_seq_len(s.seq_len);
      if (batched_i8_active &&
          state_.qsa_i8_built_pools().size() == s.qsa_i8_built_pools.size()) {
        state_.qsa_i8_built_pools() = s.qsa_i8_built_pools;
      }
      if (rows[i].update_mtp_kv) mtp_runner_.load_slot_state(s.mtp);
    }
  }
  ++slot_stats_.batched_steps;
  return Result<void>::Ok();
}

double Qwen4Runner::sequence_copy_hot_rate(ParkedSequence* parked,
                                           uint32_t cur_token,
                                           const GenerationRequest& req) {
  if (!loaded_ || !mtp_runner_.is_ready() || !mtp_runner_.copy_block_active()) return 0.0;
  // Ticket 54: allow temp > 0 when sampled copy-block is enabled (`ARCJET_COPY_BLOCK_SAMPLED`,
  // default ON) and allow active `TokenConstraint` (lazy 1-row constrained redraw).
  if (req.temperature > 0.0f && req.top_k != 1u && !sampled_copy_block_enabled()) return 0.0;

  const uint32_t V = weights_.config().vocab_size;
  if (parked != nullptr && parked->parked) {
    const int idx = slot_index(parked->slot_id);
    if (idx < 0 || !parked->mtp.valid || parked->mtp.copy_policy.cooldown() > 0u) return 0.0;
    const ConversationSlot& s = slots_[static_cast<size_t>(idx)];
    const uint32_t cap = std::min(parked->mtp.copy_policy.config().max_len, kCopyMaxLen);
    if (s.seq_len + copy_rows_for_len(kCopyLadderLen[0]) > s.rows) return 0.0;
    uint32_t drafts[kCopyMaxLen] = {};
    uint32_t extension = 0u;
    uint32_t matched_n = 0u;
    parked->mtp.lookup.sync_to_history(s.history.data(), s.history.size());
    const uint32_t avail = parked->mtp.lookup.propose_long(cur_token, cap, drafts, &extension, &matched_n);
    if (avail < kCopyLadderLen[0]) return 0.0;
    for (uint32_t j = 0u; j < avail; ++j) {
      if (drafts[j] >= V) return 0.0;
    }
    const CopyBlockPolicy::Decision dec = parked->mtp.copy_policy.decide(extension, avail);
    if (dec.len == 0u) return 0.0;
    const double cost_ms = parked->mtp.copy_policy.rung_cost_ms(dec.len);
    return (cost_ms > 0.0) ? (parked->mtp.copy_policy.expected_emitted(dec.len) / cost_ms) : 0.0;
  }

  // Bound (unparked) sequence.
  const auto& policy = mtp_runner_.copy_policy();
  if (policy.cooldown() > 0u) return 0.0;
  if (state_.seq_len() + copy_rows_for_len(kCopyLadderLen[0]) > state_.max_seq_len()) return 0.0;
  // Use a const-safe snapshot of the lookup proposer via park_host_state? No, just check if bound slot
  // has enough history; wait: lookup_proposer_ is private in mtp_runner_. For a bound sequence, we only
  // need this when deciding among >= 2 decoders (usually parked or just finished a solo step).
  const double narrow_ms = policy.narrow_ms_per_token();
  if (policy.wide_steps() > 0u && narrow_ms > 0.0) {
    const double cost_ms = policy.rung_cost_ms(policy.cap_len());
    if (cost_ms > 0.0) {
      const double rate = policy.expected_emitted(policy.cap_len()) / cost_ms;
      if (rate > 1.0 / narrow_ms) return rate;
    }
  }
  return 0.0;
}

void Qwen4Runner::end_bound_sequence() {
  if (mtp_runner_.is_ready()) {
    (void)mtp_runner_.flush_lazy_deltanet_commit();
  }
  // v2.0 S4: Clear finished request's lookup + AgSpec shadow buffers so stale shadows never leak
  // into a subsequent non-parked request reusing the runner (O(1) when already clean).
  mtp_runner_.clear_lookup_proposer();
  const int idx = slot_index(bound_slot_);
  if (prefill_.active) {
    // Cancelled between chunks: the state arena and rows [0, seq_len) are consistent at the last chunk
    // read, so the partial prompt stays reusable (e.g. by the client's retry).
    prefill_ = PrefillCursor{};
    recurrent_live_ = true;
  }
  if (idx >= 0) slots_[static_cast<size_t>(idx)].busy = false;
}

void Qwen4Runner::end_parked_sequence(ParkedSequence& p) {
  const int idx = slot_index(p.slot_id);
  if (idx >= 0) {
    ConversationSlot& s = slots_[static_cast<size_t>(idx)];
    s.busy = false;
    if (s.id == bound_slot_) {
      // Still bound (nobody used the engine since it was parked), but its state is not known to be in
      // the arena any more: drop the live flag and trim through the normal path.
      recurrent_live_ = false;
      finish_request_slot();
    } else {
      const uint32_t trimmed =
          slot_trimmed_rows(s.seq_len, s.rows, slot_idle_headroom_rows(state_.arena_rows()));
      if (trimmed < s.rows) {
        s.rows = trimmed;
        s.mtp.dirty_end = std::min(s.mtp.dirty_end, trimmed);
      }
    }
  }
  if (p.slot_id >= 0) {
    if (BatchSpecExtState* ext = find_ext(&batch_spec_); ext != nullptr) {
      ext->v21_slot_state.erase(p.slot_id);
      ext->v21_fairness.clear_slot(p.slot_id);
    }
  }
  free_parked(p);
  p.prefill = PrefillCursor{};
}

// ============================================================================
// Ticket 45b: Batched M = 2..4 XMX m16 Speculative Decoding (`Twig` N_tot in {8, 12, 16})
// ============================================================================

namespace {

inline uint64_t align_up_256(uint64_t x) noexcept { return (x + 255ULL) & ~255ULL; }

#ifdef ARCJET_ENABLE_GPU
inline Result<void> batch_spec_linear_op(const xe::XeExecContext& exec,
                                         const xe::QuantMatrixView& W,
                                         const float* x_dev,
                                         float* y_dev,
                                         uint32_t rows_m) {
  if (rows_m == 0u) return Result<void>::Ok();
  if (rows_m == 1u) return xe::gemv::matvec_f32(exec, W, x_dev, y_dev);
  if (rows_m <= 5u) return xe::mtp::small_m_matmul_f32(exec, W, x_dev, y_dev, rows_m);
  if (rows_m < 8u) return xe::mtp::small_m_matmul_wide_f32(exec, W, x_dev, y_dev, rows_m);
  return xe::gemm::matmul_f32(exec, W, x_dev, y_dev, rows_m);
}
#endif

}  // namespace

uint64_t Qwen4Runner::batch_spec_workspace_bytes(const ArcjetModelConfig& cfg,
                                                 uint32_t num_deltanet_layers) noexcept {
  const uint32_t D = cfg.hidden_size;
  const uint32_t HC = cfg.hc_count;
  const uint32_t FLAT = HC * D;
  const uint32_t V = cfg.vocab_size;
  const uint32_t dn_kdim = cfg.deltanet_num_k_heads * cfg.deltanet_head_k_dim;
  const uint32_t dn_vdim = cfg.deltanet_num_v_heads * cfg.deltanet_head_v_dim;
  const uint32_t dn_cch = 2u * dn_kdim + dn_vdim;
  const uint32_t nvh = cfg.deltanet_num_v_heads;
  const uint32_t ple_hist = (Qwen4Config::ple_conv_kernel_size - 1u) * Qwen4Config::ple_dilation;

  // Primary `BatchSpecWorkspace::arena_dev` stays < 64 MiB even at `kMaxRows = 32` (~58.9 MiB on
  // Qwen4-35B-A3B); `saved_dn_qkv_dev` + 1-pass DeltaNet tape live in `BatchSpecExtState` arenas
  // (`batch_spec_ext_workspace_bytes`), each strictly << 2 GiB per ADR-0003.
  uint64_t off = 0ULL;
  auto reserve = [&](uint64_t bytes) noexcept {
    off = align_up_256(off + std::max<uint64_t>(bytes, 16ULL));
  };
  reserve(static_cast<uint64_t>(nvh) * cfg.deltanet_head_k_dim * cfg.deltanet_head_v_dim *
          sizeof(float));
  reserve(3ULL * dn_cch * sizeof(float));
  reserve(static_cast<uint64_t>(ple_hist) * FLAT * sizeof(float));
  reserve(static_cast<uint64_t>(BatchSpecWorkspace::kMaxSeqs) * FLAT * sizeof(float));
  reserve(static_cast<uint64_t>(BatchSpecWorkspace::kMaxSeqs) * FLAT * sizeof(float));
  reserve(static_cast<uint64_t>(BatchSpecWorkspace::kMaxSeqs) * HC * 2ULL * D * sizeof(float));
  reserve(static_cast<uint64_t>(BatchSpecWorkspace::kMaxRows) * FLAT * sizeof(float));
  reserve(static_cast<uint64_t>(BatchSpecWorkspace::kMaxRows) * FLAT * sizeof(float));
  for (uint32_t l = 0u; l < num_deltanet_layers; ++l) {
    reserve(static_cast<uint64_t>(BatchSpecWorkspace::kMaxRows) * dn_kdim * sizeof(float));
    reserve(static_cast<uint64_t>(BatchSpecWorkspace::kMaxRows) * dn_vdim * sizeof(float));
    reserve(static_cast<uint64_t>(BatchSpecWorkspace::kMaxRows) * nvh * sizeof(float));
    reserve(static_cast<uint64_t>(BatchSpecWorkspace::kMaxRows) * nvh * sizeof(float));
  }
  reserve(static_cast<uint64_t>(BatchSpecWorkspace::kMaxRows) * V * sizeof(float));
  reserve(static_cast<uint64_t>(BatchSpecWorkspace::kMaxRows) * sizeof(uint32_t));
  return std::max<uint64_t>(off, 4096ULL);
}

uint64_t Qwen4Runner::batch_spec_ext_workspace_bytes(const ArcjetModelConfig& cfg,
                                                     uint32_t num_deltanet_layers) noexcept {
  const uint32_t dn_kdim = cfg.deltanet_num_k_heads * cfg.deltanet_head_k_dim;
  const uint32_t dn_vdim = cfg.deltanet_num_v_heads * cfg.deltanet_head_v_dim;
  const uint32_t dn_cch = 2u * dn_kdim + dn_vdim;
  const uint32_t nvh = cfg.deltanet_num_v_heads;
  const uint32_t qkv_max = dn_cch + dn_vdim;

  uint64_t qkv_off = 0ULL;
  uint64_t tape_off = 0ULL;
  for (uint32_t l = 0u; l < num_deltanet_layers; ++l) {
    qkv_off = align_up_256(
        qkv_off + static_cast<uint64_t>(BatchSpecWorkspace::kMaxRows) * qkv_max * sizeof(float));
    tape_off = align_up_256(
        tape_off + static_cast<uint64_t>(BatchSpecWorkspace::kMaxRows) * dn_vdim * sizeof(float));
    tape_off = align_up_256(
        tape_off + static_cast<uint64_t>(BatchSpecWorkspace::kMaxRows) * nvh * sizeof(float));
  }
  const uint64_t cand_bytes = align_up_256(
      static_cast<uint64_t>(BatchSpecWorkspace::kMaxRows) * xe::gemv::kTwoLevelMaxK2 *
      (sizeof(uint32_t) + sizeof(float)));
  return std::max<uint64_t>(qkv_off, 4096ULL) + std::max<uint64_t>(tape_off, 4096ULL) +
         std::max<uint64_t>(cand_bytes, 4096ULL);
}

Result<void> Qwen4Runner::BatchSpecWorkspace::init(runtime::ZeContext* ze_ctx,
                                                   runtime::ZeArenaAllocator* ze_alloc,
                                                   const Qwen4Weights& weights) {
  shutdown();
#ifndef ARCJET_ENABLE_GPU
  (void)ze_ctx;
  (void)ze_alloc;
  (void)weights;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (ze_ctx == nullptr || ze_alloc == nullptr) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "BatchSpecWorkspace::init: null context");
  }
  const auto& cfg = weights.config();
  const uint32_t D = cfg.hidden_size;
  const uint32_t HC = cfg.hc_count;
  const uint32_t FLAT = HC * D;
  const uint32_t L = cfg.num_hidden_layers;
  const uint32_t V = cfg.vocab_size;
  const uint32_t dn_kdim = cfg.deltanet_num_k_heads * cfg.deltanet_head_k_dim;
  const uint32_t dn_vdim = cfg.deltanet_num_v_heads * cfg.deltanet_head_v_dim;
  const uint32_t dn_cch = 2u * dn_kdim + dn_vdim;
  const uint32_t nvh = cfg.deltanet_num_v_heads;
  const uint32_t ple_hist = (Qwen4Config::ple_conv_kernel_size - 1u) * Qwen4Config::ple_dilation;
  if (D == 0u || HC == 0u || L == 0u || V == 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "BatchSpecWorkspace::init: zero dims");
  }

  uint64_t off = 0ULL;
  auto reserve = [&](uint64_t bytes) noexcept -> uint64_t {
    const uint64_t cur = off;
    off = align_up_256(off + std::max<uint64_t>(bytes, 16ULL));
    return cur;
  };

  const uint64_t off_tmp_ssm =
      reserve(static_cast<uint64_t>(nvh) * cfg.deltanet_head_k_dim * cfg.deltanet_head_v_dim *
              sizeof(float));
  const uint64_t off_tmp_dn_conv = reserve(3ULL * dn_cch * sizeof(float));
  const uint64_t off_tmp_ple_conv = reserve(static_cast<uint64_t>(ple_hist) * FLAT * sizeof(float));
  const uint64_t off_mtp_h_seq = reserve(static_cast<uint64_t>(kMaxSeqs) * FLAT * sizeof(float));
  const uint64_t off_mtp_h_batch = reserve(static_cast<uint64_t>(kMaxSeqs) * FLAT * sizeof(float));
  const uint64_t off_mtp_eh_cat =
      reserve(static_cast<uint64_t>(kMaxSeqs) * HC * 2ULL * D * sizeof(float));
  const uint32_t alloc_rows =
      (arcjet::batch_spec_allocator_enabled() || v21_batch_spec_enabled())
          ? kMaxRows
          : std::clamp<uint32_t>(TwigBatchPlanner::batch_max_rows(),
                                 TwigBatchPlanner::kDefaultMaxTotalRows, kMaxRows);
  const uint64_t off_saved_res_hc = reserve(static_cast<uint64_t>(alloc_rows) * FLAT * sizeof(float));
  const uint64_t off_saved_ple = reserve(static_cast<uint64_t>(alloc_rows) * FLAT * sizeof(float));

  dn_qkv_max_stride = dn_cch + dn_vdim;
  std::vector<uint64_t> off_dn_qkv(L, 0ULL);
  std::vector<uint64_t> off_dn_k(L, 0ULL);
  std::vector<uint64_t> off_dn_v(L, 0ULL);
  std::vector<uint64_t> off_dn_gd(L, 0ULL);
  std::vector<uint64_t> off_dn_beta(L, 0ULL);
  uint64_t qkv_arena_off = 0ULL;
  for (uint32_t l = 0u; l < L; ++l) {
    if (!weights.layers()[l].is_qsa) {
      off_dn_qkv[l] = qkv_arena_off;
      qkv_arena_off = align_up_256(
          qkv_arena_off + static_cast<uint64_t>(alloc_rows) * dn_qkv_max_stride * sizeof(float));
      off_dn_k[l] = reserve(static_cast<uint64_t>(alloc_rows) * dn_kdim * sizeof(float));
      off_dn_v[l] = reserve(static_cast<uint64_t>(alloc_rows) * dn_vdim * sizeof(float));
      off_dn_gd[l] = reserve(static_cast<uint64_t>(alloc_rows) * nvh * sizeof(float));
      off_dn_beta[l] = reserve(static_cast<uint64_t>(alloc_rows) * nvh * sizeof(float));
    }
  }
  const uint64_t off_verify_logits = reserve(static_cast<uint64_t>(alloc_rows) * V * sizeof(float));
  const uint64_t off_selected_tokens = reserve(static_cast<uint64_t>(alloc_rows) * sizeof(uint32_t));
  const uint64_t total_bytes = std::max<uint64_t>(off, 4096ULL);
  if (total_bytes > (2ULL << 30)) {
    return Result<void>::Err(ErrorCode::OUT_OF_MEMORY,
                             "BatchSpecWorkspace exceeds 2 GiB single-arena cap");
  }

  auto ar = ze_alloc->alloc_device_arena(total_bytes, /*zero_fill=*/false);
  if (!ar.ok()) return Result<void>::Err(ar.error(), ar.message());

  ctx = ze_ctx;
  allocator = ze_alloc;
  arena_dev = ar.value();
  arena_bytes = total_bytes;

  auto* base = static_cast<uint8_t*>(arena_dev);
  auto ptr_f32 = [&](uint64_t byte_off) noexcept -> float* {
    return reinterpret_cast<float*>(base + byte_off);
  };
  tmp_ssm_dev = ptr_f32(off_tmp_ssm);
  tmp_dn_conv_dev = ptr_f32(off_tmp_dn_conv);
  tmp_ple_conv_dev = ptr_f32(off_tmp_ple_conv);
  mtp_h_seq_dev = ptr_f32(off_mtp_h_seq);
  mtp_h_batch_dev = ptr_f32(off_mtp_h_batch);
  mtp_eh_cat_dev = ptr_f32(off_mtp_eh_cat);
  saved_res_hc_final_dev = ptr_f32(off_saved_res_hc);
  saved_ple_normed_dev = ptr_f32(off_saved_ple);

  saved_dn_qkv_dev.assign(L, nullptr);
  saved_dn_k_dev.assign(L, nullptr);
  saved_dn_v_dev.assign(L, nullptr);
  saved_dn_gd_dev.assign(L, nullptr);
  saved_dn_beta_dev.assign(L, nullptr);
  for (uint32_t l = 0u; l < L; ++l) {
    if (!weights.layers()[l].is_qsa) {
      saved_dn_k_dev[l] = ptr_f32(off_dn_k[l]);
      saved_dn_v_dev[l] = ptr_f32(off_dn_v[l]);
      saved_dn_gd_dev[l] = ptr_f32(off_dn_gd[l]);
      saved_dn_beta_dev[l] = ptr_f32(off_dn_beta[l]);
    }
  }
  verify_logits_dev = ptr_f32(off_verify_logits);
  selected_tokens_dev = reinterpret_cast<uint32_t*>(base + off_selected_tokens);

  auto sr = xe::gemv::token_select_alloc_scratch(ctx, select_scratch);
  if (!sr.ok()) {
    shutdown();
    return sr;
  }
  sr = draft_cl.init(ctx, /*request_mutable=*/false);
  if (!sr.ok()) {
    shutdown();
    return sr;
  }
  sr = commit_cl.init(ctx, /*request_mutable=*/false);
  if (!sr.ok()) {
    shutdown();
    return sr;
  }

  // Ticket 54 + v2.1: allocate per-workspace QKV (`kMaxRows = 32`) + DeltaNet 1-pass tape arenas
  // in `BatchSpecExtState`, cleaned up in `shutdown()`.
  BatchSpecExtState* ext = get_or_create_ext(this);
  if (ext == nullptr) {
    shutdown();
    return Result<void>::Err(ErrorCode::OUT_OF_MEMORY, "BatchSpecWorkspace: ext state alloc failed");
  }
  ext->allocator = ze_alloc;
  if (qkv_arena_off > 0ULL) {
    if (qkv_arena_off > (2ULL << 30)) {
      shutdown();
      return Result<void>::Err(ErrorCode::OUT_OF_MEMORY,
                               "BatchSpecWorkspace: dn_qkv arena exceeds 2 GiB cap");
    }
    auto qar = ze_alloc->alloc_device_arena(std::max<uint64_t>(qkv_arena_off, 4096ULL),
                                            /*zero_fill=*/false);
    if (!qar.ok()) {
      shutdown();
      return Result<void>::Err(qar.error(), qar.message());
    }
    ext->dn_qkv_arena_dev = qar.value();
    ext->dn_qkv_arena_bytes = std::max<uint64_t>(qkv_arena_off, 4096ULL);
    auto* qbase = static_cast<uint8_t*>(ext->dn_qkv_arena_dev);
    for (uint32_t l = 0u; l < L; ++l) {
      if (!weights.layers()[l].is_qsa) {
        saved_dn_qkv_dev[l] = reinterpret_cast<float*>(qbase + off_dn_qkv[l]);
      }
    }
  }
  ext->tape_delta_dev.assign(L, nullptr);
  ext->tape_decay_dev.assign(L, nullptr);
  uint64_t tape_off = 0ULL;
  std::vector<uint64_t> off_td(L, 0ULL);
  std::vector<uint64_t> off_tc(L, 0ULL);
  for (uint32_t l = 0u; l < L; ++l) {
    if (!weights.layers()[l].is_qsa) {
      off_td[l] = tape_off;
      tape_off = align_up_256(tape_off + static_cast<uint64_t>(alloc_rows) * dn_vdim * sizeof(float));
      off_tc[l] = tape_off;
      tape_off = align_up_256(tape_off + static_cast<uint64_t>(alloc_rows) * nvh * sizeof(float));
    }
  }
  if (tape_off > 0ULL && tape_off <= (2ULL << 30)) {
    auto tar = ze_alloc->alloc_device_arena(tape_off, /*zero_fill=*/false);
    if (tar.ok()) {
      ext->tape_arena_dev = tar.value();
      ext->tape_arena_bytes = tape_off;
      auto* tbase = static_cast<uint8_t*>(ext->tape_arena_dev);
      for (uint32_t l = 0u; l < L; ++l) {
        if (!weights.layers()[l].is_qsa) {
          ext->tape_delta_dev[l] = reinterpret_cast<float*>(tbase + off_td[l]);
          ext->tape_decay_dev[l] = reinterpret_cast<float*>(tbase + off_tc[l]);
        }
      }
    }
  }

  allocated_rows = alloc_rows;
  ready = true;
  return Result<void>::Ok();
#endif
}

void Qwen4Runner::BatchSpecWorkspace::shutdown() noexcept {
  erase_ext(this);
  draft_cl.shutdown();
  commit_cl.shutdown();
  if (ctx != nullptr) {
    xe::gemv::token_select_free_scratch(ctx, select_scratch);
  }
  if (allocator != nullptr && arena_dev != nullptr) {
    allocator->free_device_arena(arena_dev);
  }
  arena_dev = nullptr;
  arena_bytes = 0ULL;
  allocated_rows = 0u;
  ready = false;
  tmp_ssm_dev = nullptr;
  tmp_dn_conv_dev = nullptr;
  tmp_ple_conv_dev = nullptr;
  mtp_h_seq_dev = nullptr;
  mtp_h_batch_dev = nullptr;
  mtp_eh_cat_dev = nullptr;
  saved_res_hc_final_dev = nullptr;
  saved_ple_normed_dev = nullptr;
  dn_qkv_max_stride = 0u;
  saved_dn_qkv_dev.clear();
  saved_dn_k_dev.clear();
  saved_dn_v_dev.clear();
  saved_dn_gd_dev.clear();
  saved_dn_beta_dev.clear();
  verify_logits_dev = nullptr;
  selected_tokens_dev = nullptr;
  ctx = nullptr;
  allocator = nullptr;
}

void Qwen4Runner::trim_unconsumed_slot_tail(ParkedSequence* parked,
                                            uint32_t rollback_tokens) noexcept {
  if (rollback_tokens == 0u || !loaded_) return;
  const uint32_t im_end = Qwen4Config::im_end_token_id;
  const uint32_t eos = Qwen4Config::eos_token_id;
  if (parked != nullptr && parked->parked) {
    const int idx = slot_index(parked->slot_id);
    if (idx < 0) return;
    ConversationSlot& s = slots_[static_cast<size_t>(idx)];
    // Ticket 02: retain a stop token at the kept boundary (one-token off-by-one fix).
    const TailTrimPlan plan =
        plan_unconsumed_tail_trim(s.history, s.seq_len, rollback_tokens, im_end, eos);
    const uint32_t drop = std::min<uint32_t>(plan.drop, s.seq_len);
    if (drop > 0u) {
      parked->recurrent_trimmed = true;
      if (mtp_runner_.dflash2_attached() && s.dflash2_ring_slot >= 0) {
        mtp_runner_.dflash2_rollback_slot(static_cast<uint32_t>(s.dflash2_ring_slot), drop);
      }
    }
    s.seq_len = std::min<uint32_t>(s.seq_len, plan.keep_len);
    if (s.history.size() > s.seq_len) s.history.resize(s.seq_len);
    const uint32_t max_mtp = (s.seq_len > 0u) ? (s.seq_len - 1u) : 0u;
    if (s.mtp.seq_len > max_mtp) s.mtp.seq_len = max_mtp;
    {
      const uint32_t trim_kpool = (weights_.config().indexer_compress_ratio > 0u)
                                      ? weights_.config().indexer_compress_ratio
                                      : 4u;
      for (auto& b : s.qsa_i8_built_pools) b = std::min(b, s.seq_len / trim_kpool);
      for (auto& hs : s.qsa_hisa_built_super) hs = std::min(hs, s.seq_len / (trim_kpool * 16u));
      s.mtp.i8_built_pools = std::min(s.mtp.i8_built_pools, s.mtp.seq_len / trim_kpool);
      if (s.id == bound_slot_) {
        state_.clamp_qsa_indexer_aux_watermarks(s.seq_len);
        if (mtp_runner_.is_ready()) mtp_runner_.clamp_mtp_i8_built_pools(s.mtp.seq_len);
      }
    }
    if (parked->mtp.valid) {
      parked->mtp.lookup.sync_to_history(s.history.data(), s.seq_len);
    }
    if (s.id == bound_slot_) {
      recurrent_live_ = false;  // parked state lives in parked->dev, not the bound state arena
      state_.set_seq_len(s.seq_len);
      if (state_.token_history().size() > s.seq_len) {
        state_.token_history().resize(s.seq_len);
      }
      mtp_runner_.load_slot_state(s.mtp);
    }
    return;
  }

  const uint32_t cur_len = state_.seq_len();
  const TailTrimPlan plan =
      plan_unconsumed_tail_trim(state_.token_history(), cur_len, rollback_tokens, im_end, eos);
  const uint32_t new_len = static_cast<uint32_t>(std::min<uint32_t>(plan.keep_len, cur_len));
  if (new_len == cur_len) return;  // only the already-aligned trailing stop token was in view
  const uint32_t drop = cur_len - new_len;
  bool rewound = false;
  if (recurrent_live_ && mtp_runner_.is_ready() && last_verify_.slot_id == bound_slot_ &&
      last_verify_.commit_n > 0u && cur_len == last_verify_.pos0 + last_verify_.commit_n &&
      new_len > last_verify_.pos0) {
    if (last_verify_.used_tree) {
      // v1.8 Review 1 (#8): TreeWY steps use HCW_LAZY instead of flipped ssm_parity_; flush any
      // pending lazy commit and let recurrent_live_=false trigger exact checkpoint restore.
      (void)mtp_runner_.flush_lazy_deltanet_commit();
    } else {
      const uint32_t keep_n = new_len - last_verify_.pos0;
      if (keep_n >= 1u && keep_n < last_verify_.commit_n) {
        auto rr = mtp_runner_.rewind_committed_tail(last_verify_.pos0, last_verify_.commit_n,
                                                    keep_n, last_verify_.used_tape);
        if (rr.ok()) {
          rewound = true;
        } else {
          std::fprintf(stderr,
                       "[arcjet-slot] tail rewind failed (pos0=%u commit_n=%u keep_n=%u tape=%d): "
                       "%s; recurrent_live_=false\n",
                       last_verify_.pos0, last_verify_.commit_n, keep_n,
                       last_verify_.used_tape ? 1 : 0, rr.message().c_str());
        }
      }
    }
  }
  if (rewound) {
    // The MTP runner's rollback already restored the exact kept-boundary recurrent arena
    // (DeltaNet S + conv rings + Engram conv), MTP KV bookkeeping and h_backbone_last.
    state_.set_seq_len(new_len);
    if (state_.token_history().size() > new_len) state_.token_history().resize(new_len);
    recurrent_live_ = true;
  } else {
    if (drop > 0u) {
      (void)mtp_runner_.flush_lazy_deltanet_commit();
      recurrent_live_ = false;
    }
    state_.set_seq_len(new_len);
    if (state_.token_history().size() > new_len) state_.token_history().resize(new_len);
  }
  mtp_runner_.sync_eagle3_to_pos(new_len);
  if (drop > 0u && mtp_runner_.dflash2_attached()) {
    mtp_runner_.dflash2_rollback_slot(dflash2_ring_for_bound_slot(), drop);
  }
  const uint32_t max_mtp = (new_len > 0u) ? (new_len - 1u) : 0u;
  if (mtp_runner_.is_ready() && mtp_runner_.mtp_seq_len() > max_mtp) {
    mtp_runner_.set_mtp_seq_len(max_mtp);
  }
  // v1.6 T07: preserve already-built INT8/HISA pools below the new position (no full rebuild).
  state_.clamp_qsa_indexer_aux_watermarks(new_len);
  if (mtp_runner_.is_ready()) mtp_runner_.clamp_mtp_i8_built_pools(max_mtp);
  last_verify_.slot_id = -1;
  last_verify_.commit_n = 0;
  sync_bound_slot();
}

Result<void> Qwen4Runner::batched_speculative_decode_step(const BatchedSpecRequest* caller_reqs,
                                                          uint32_t M,
                                                          BatchedSpecOutput* caller_outs) {
  if (caller_reqs == nullptr || caller_outs == nullptr || M < TwigBatchPlanner::kMinM ||
      M > Qwen4MtpRunner::kMaxBatchRows) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "batched_speculative_decode_step: bad arguments");
  }
  if (!loaded_) {
    return Result<void>::Err(ErrorCode::INTERNAL_ERROR,
                             "batched_speculative_decode_step: runner not loaded");
  }
  if (!batched_spec_decode_ready()) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "batched_speculative_decode_step: workspace not ready");
  }
  // v1.8 Review 1 (#8): flush any pending HCW_LAZY DeltaNet commit before batched speculative step!
  if (recurrent_live_ && mtp_runner_.is_ready()) {
    auto fl = mtp_runner_.flush_lazy_deltanet_commit();
    if (!fl.ok()) return fl;
  }
#ifndef ARCJET_ENABLE_GPU
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (state_.max_chunk() < 2u * TwigBatchPlanner::kMaxTotalRows) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "batched_speculative_decode_step: scratch max_chunk < 64");
  }
  const bool use_ple = weights_.ple().present && engram_.is_open();
  if (use_ple && state_.engram_host_rows() < TwigBatchPlanner::kMaxTotalRows) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "batched_speculative_decode_step: engram_host_rows < 32");
  }

  sync_bound_slot();

  const auto& cfg = weights_.config();
  const uint32_t D = cfg.hidden_size;
  const uint32_t HC = cfg.hc_count;
  const uint32_t LR = cfg.hc_lowrank;
  const uint32_t FLAT = HC * D;
  const uint32_t L = cfg.num_hidden_layers;
  const uint32_t V = cfg.vocab_size;
  const uint32_t dn_kdim = cfg.deltanet_num_k_heads * cfg.deltanet_head_k_dim;
  const uint32_t dn_vdim = cfg.deltanet_num_v_heads * cfg.deltanet_head_v_dim;
  const uint32_t dn_cch = 2u * dn_kdim + dn_vdim;
  const uint32_t nvh = cfg.deltanet_num_v_heads;
  const uint32_t qsa_qdim = cfg.qsa_num_attention_heads * cfg.qsa_head_dim;
  const uint32_t qsa_kvdim = cfg.qsa_num_kv_heads * cfg.qsa_head_dim;
  const uint32_t idx_nh = weights_.indexer_n_heads();
  const uint32_t idx_hd = weights_.indexer_head_dim();
  const uint32_t kpool = (cfg.indexer_compress_ratio > 0u) ? cfg.indexer_compress_ratio : 4u;
  const uint32_t ple_dim = weights_.ple_embed_dim();
  const uint32_t ple_hist = (Qwen4Config::ple_conv_kernel_size - 1u) * Qwen4Config::ple_dilation;
  const uint64_t rec_arena_bytes = state_.recurrent_arena_bytes();
  const uint64_t hb_bytes = mtp_runner_.is_ready() ? mtp_runner_.h_backbone_last_bytes() : 0ULL;
  const uint64_t ssm_bytes = static_cast<uint64_t>(nvh) * cfg.deltanet_head_k_dim *
                             cfg.deltanet_head_v_dim * sizeof(float);

  // v1.9: Canonicalize incoming M = 2..12 streams by `(slot_base, rec_gen, rec_ptr)` so
  // permutations of the same active agent set hit the identical cached verify command list!
  std::array<v19::BatchedRowKeyInput, Qwen4MtpRunner::kMaxBatchRows> spec_key_in{};
  for (uint32_t i = 0u; i < M; ++i) {
    caller_outs[i] = BatchedSpecOutput{};
    ParkedSequence* p = caller_reqs[i].parked;
    const int idx =
        (p != nullptr && p->parked && p->dev != nullptr && p->dev_bytes >= rec_arena_bytes)
            ? slot_index(p->slot_id)
            : -1;
    if (idx < 0 || p->dn_conv_pos.size() < L || p->prefill.active) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "batched_speculative_decode_step: row is not a parked decoder");
    }
    const ConversationSlot& s = slots_[static_cast<size_t>(idx)];
    spec_key_in[i].slot_base = s.base;
    spec_key_in[i].rec = p->dev;
    spec_key_in[i].rec_gen = parked_gen_.generation(p->dev);
    spec_key_in[i].h_backbone =
        (hb_bytes > 0ULL && p->dev_bytes >= rec_arena_bytes + hb_bytes)
            ? reinterpret_cast<const void*>(static_cast<const uint8_t*>(p->dev) + rec_arena_bytes)
            : nullptr;
    spec_key_in[i].mrope = s.rope.active() ? 1u : 0u;
  }
  const v19::CanonicalBatchMap spec_canon =
      v19::canonicalize_batch_rows(spec_key_in.data(), M);
  if (!spec_canon.valid) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "batched_speculative_decode_step: canonicalization failed");
  }
  BatchedSpecRequest reqs_canon[Qwen4MtpRunner::kMaxBatchRows];
  BatchedSpecOutput outs_canon[Qwen4MtpRunner::kMaxBatchRows];
  for (uint32_t c = 0u; c < M; ++c) {
    reqs_canon[c] = caller_reqs[spec_canon.canon_to_orig[c]];
  }
  const BatchedSpecRequest* reqs = reqs_canon;
  BatchedSpecOutput* outs = outs_canon;

  ConversationSlot* slot_of[Qwen4MtpRunner::kMaxBatchRows] = {};
  uint32_t pos0[Qwen4MtpRunner::kMaxBatchRows] = {};
  float* seq_h_backbone_dev[Qwen4MtpRunner::kMaxBatchRows] = {};
  int32_t seq_vis_ord[Qwen4MtpRunner::kMaxBatchRows];
  uint32_t batch_vis_count = 0u;

  for (uint32_t i = 0u; i < M; ++i) {
    outs[i] = BatchedSpecOutput{};
    ParkedSequence* p = reqs[i].parked;
    const int idx = slot_index(p->slot_id);
    ConversationSlot& s = slots_[static_cast<size_t>(idx)];
    if (s.seq_len + 1u > s.rows || s.history.size() < s.seq_len) {
      return Result<void>::Err(ErrorCode::OUT_OF_MEMORY,
                               "batched_speculative_decode_step: row slot is full");
    }
    const uint32_t safe_rem = safe_speculative_verify_budget(
        s.base, s.rows, s.seq_len, state_.arena_rows(), s.rows - s.seq_len);
    if (safe_rem < 1u || s.seq_len == 0u) {
      return Result<void>::Err(
          ErrorCode::UNSUPPORTED,
          "batched_speculative_decode_step: slot needs >= 1 free row in pool and seq_len >= 1");
    }
    slot_of[i] = &s;
    pos0[i] = s.seq_len;
    seq_h_backbone_dev[i] =
        (hb_bytes > 0ULL && p->dev_bytes >= rec_arena_bytes + hb_bytes)
            ? reinterpret_cast<float*>(static_cast<uint8_t*>(p->dev) + rec_arena_bytes)
            : nullptr;
    if (s.rope.active()) {
      seq_vis_ord[i] = static_cast<int32_t>(batch_vis_count++);
    } else {
      seq_vis_ord[i] = -1;
    }
  }
  const uint32_t mrope_sec_h = Qwen4Config::qsa_mrope_section[1];
  const uint32_t mrope_sec_w = Qwen4Config::qsa_mrope_section[2];
  if (batch_vis_count > 0u) {
    if (state_.kv_quant_mode() != KvQuantMode::Q8G32 || kv_smooth_fwht_ ||
        batch_vis_count > max_batched_vision_rows()) {
      return Result<void>::Err(
          ErrorCode::UNSUPPORTED,
          "batched_speculative_decode_step: vision M-RoPE requires Q8G32 KV within pool budget");
    }
    auto eb = state_.ensure_batch_vision_rope_buffers(
        batch_vis_count, TwigBatchPlanner::kMaxTotalRows, state_.max_context_rows() / kpool + 2u);
    if (!eb.ok()) return eb;
  }

  // 1. Zero-cost CPU drafting (`pick_grammar_forced_drafts` + `PromptLookupProposer`).
  const auto t_draft0 = std::chrono::steady_clock::now();
  uint32_t lookup_drafts[Qwen4MtpRunner::kMaxBatchRows][TwigBatchPlanner::kMaxK] = {};
  uint32_t drafts[Qwen4MtpRunner::kMaxBatchRows][TwigBatchPlanner::kMaxK] = {};
  uint32_t lookup_avail[Qwen4MtpRunner::kMaxBatchRows] = {};
  uint32_t lookup_ext[Qwen4MtpRunner::kMaxBatchRows] = {};
  uint32_t matched_n[Qwen4MtpRunner::kMaxBatchRows] = {};
  uint32_t safe_rem_arr[Qwen4MtpRunner::kMaxBatchRows] = {};
  bool forced[Qwen4MtpRunner::kMaxBatchRows] = {};
  TwigBatchPlanner::SeqInput twig_in[Qwen4MtpRunner::kMaxBatchRows] = {};

  const bool prompt_lookup_on = mtp_runner_.config().prompt_lookup;
  for (uint32_t i = 0u; i < M; ++i) {
    ParkedSequence* p = reqs[i].parked;
    ConversationSlot& s = *slot_of[i];
    TokenConstraint* constraint = (reqs[i].req != nullptr) ? reqs[i].req->constraint : nullptr;

    uint32_t avail = 0u;
    if (constraint != nullptr && constraint->active()) {
      avail = pick_grammar_forced_drafts(*constraint, V, lookup_drafts[i], TwigBatchPlanner::kMaxK,
                                         &forced[i]);
      if (avail > 0u) lookup_ext[i] = 8u;
    }
    if (avail == 0u && prompt_lookup_on) {
      p->mtp.lookup.sync_to_history(s.history.data(), s.seq_len);
      avail = p->mtp.lookup.propose_long(reqs[i].cur_token, TwigBatchPlanner::kMaxK,
                                         lookup_drafts[i], &lookup_ext[i], &matched_n[i]);
      if (avail == 0u) {
        avail = p->mtp.lookup.propose(reqs[i].cur_token, 4u, lookup_drafts[i], &matched_n[i]);
      }
      for (uint32_t j = 0u; j < avail; ++j) {
        if (lookup_drafts[i][j] >= V) {
          avail = j;
          break;
        }
      }
      if (constraint != nullptr && avail > 0u) {
        avail = constraint->allowed_prefix(lookup_drafts[i], avail);
      }
    }
    lookup_avail[i] = avail;
    safe_rem_arr[i] = safe_speculative_verify_budget(
        s.base, s.rows, s.seq_len, state_.arena_rows(), s.rows - s.seq_len);
    twig_in[i].lookup_match_len = avail;
    twig_in[i].lookup_extension = lookup_ext[i];
    twig_in[i].ema_accept_rate = p->mtp.valid ? p->mtp.adaptive.ema_accept() : 0.70;
    twig_in[i].max_rem_rows = safe_rem_arr[i];
  }

  BatchSpecExtState* ext = get_or_create_ext(&batch_spec_);
  uint32_t mtp_base_pos[Qwen4MtpRunner::kMaxBatchRows] = {};
  for (uint32_t i = 0u; i < M; ++i) {
    mtp_base_pos[i] = pos0[i] - 1u;
  }

  auto run_batch_hc_mix = [&](const xe::XeExecContext& ex,
                              const HcLayerWeights& hc,
                              const float* res_hc_in,
                              uint32_t rows_m,
                              bool with_inject) -> Result<void> {
    auto rc = xe::seq::grouped_rms_norm(ex, res_hc_in, hc.w_norm, state_.x_norm_dev, rows_m, HC, D,
                                        cfg.rms_norm_eps);
    if (!rc.ok()) return rc;

    const ArcjetDType dn_dt = hc.fused_down_inject ? hc.w_down_inject.dtype : hc.w_down.dtype;
    const bool can_fuse_down =
        (rows_m >= 1u && rows_m <= 5u) && (hc.fused_down_inject || !with_inject) &&
        dn_dt != ArcjetDType::FP32 && dn_dt != ArcjetDType::W6_XE && dn_dt != ArcjetDType::W5_XE;
    if (can_fuse_down) {
      const auto& w_dn = hc.fused_down_inject ? hc.w_down_inject : hc.w_down;
      rc = xe::mtp::hc_down_silu_split_small_m(
          ex, w_dn, state_.x_norm_dev, state_.lo_dev, with_inject ? state_.inject_dev : nullptr,
          rows_m, LR, HC);
      if (!rc.ok()) return rc;
    } else if (hc.fused_down_inject) {
      rc = batch_spec_linear_op(ex, hc.w_down_inject, state_.x_norm_dev, state_.down_inject_dev,
                                rows_m);
      if (!rc.ok()) return rc;
      rc = xe::seq::hc_down_silu_split(ex, state_.down_inject_dev, state_.lo_dev,
                                       with_inject ? state_.inject_dev : nullptr, rows_m, LR, HC,
                                       hc.w_down_inject.rows);
      if (!rc.ok()) return rc;
    } else {
      rc = batch_spec_linear_op(ex, hc.w_down, state_.x_norm_dev, state_.down_inject_dev, rows_m);
      if (!rc.ok()) return rc;
      rc = xe::seq::hc_down_silu_split(ex, state_.down_inject_dev, state_.lo_dev, nullptr, rows_m,
                                       LR, HC, LR);
      if (!rc.ok()) return rc;
      if (with_inject) {
        rc = batch_spec_linear_op(ex, hc.w_inject, state_.x_norm_dev, state_.inject_dev, rows_m);
        if (!rc.ok()) return rc;
        rc = xe::seq::hc_down_silu_split(ex, state_.inject_dev, state_.lo_dev, state_.inject_dev,
                                         rows_m, 0u, HC, HC);
        if (!rc.ok()) return rc;
      }
    }

    const bool can_fuse_up = (rows_m >= 1u && rows_m <= 5u) &&
                             hc.w_up.dtype != ArcjetDType::FP32 &&
                             hc.w_up.dtype != ArcjetDType::W6_XE &&
                             hc.w_up.dtype != ArcjetDType::W5_XE && ((D & 7u) == 0u) &&
                             (HC >= 1u && HC <= 8u) && (hc.w_up.rows == HC * D);
    if (can_fuse_up) {
      return xe::mtp::hc_up_mix_collapse_small_m(ex, hc.w_up, state_.lo_dev, state_.x_norm_dev,
                                                 state_.mixed_dev, rows_m, HC, D);
    }
    rc = batch_spec_linear_op(ex, hc.w_up, state_.lo_dev, state_.gate_hc_dev, rows_m);
    if (!rc.ok()) return rc;
    return xe::seq::hc_mix_collapse(ex, state_.x_norm_dev, state_.gate_hc_dev, state_.mixed_dev,
                                    rows_m, HC, D);
  };

  auto run_qsa_slice = [&](const xe::XeExecContext& ex,
                           const QsaLayerWeights& q,
                           const QsaLayerState& qv,
                           uint32_t row_off,
                           uint32_t slice_pos0,
                           uint32_t slice_T,
                           runtime::PreRecordedCmdList* mut_cl = nullptr,
                           const uint32_t* mut_pos0_ptr = nullptr,
                           const uint32_t* mut_first_pool_ptr = nullptr,
                           const uint32_t* mut_num_new_pools_ptr = nullptr,
                           const uint32_t* mrope_pos3 = nullptr,
                           const uint32_t* mrope_pool_pos3 = nullptr) -> Result<void> {
    const float* qg_in = state_.qsa_qg_raw_dev + static_cast<size_t>(row_off) * 2u * qsa_qdim;
    const float* k_in = state_.qsa_k_raw_dev + static_cast<size_t>(row_off) * qsa_kvdim;
    const float* v_in = state_.qsa_v_raw_dev + static_cast<size_t>(row_off) * qsa_kvdim;
    float* q_out = state_.qsa_q_dev + static_cast<size_t>(row_off) * qsa_qdim;
    float* gate_out = state_.qsa_gate_dev + static_cast<size_t>(row_off) * qsa_qdim;
    const float* iq_in = state_.qsa_idx_q_raw_dev + static_cast<size_t>(row_off) * idx_nh * idx_hd;
    const float* ik_in = state_.qsa_idx_k_raw_dev + static_cast<size_t>(row_off) * idx_hd;
    float* iq_out = state_.qsa_idx_q_dev + static_cast<size_t>(row_off) * idx_nh * idx_hd;
    float* attn_out = state_.qsa_attn_gated_dev + static_cast<size_t>(row_off) * qsa_qdim;

    const bool reg_mut = (mut_cl != nullptr && mut_cl->is_mutable() && mut_pos0_ptr != nullptr);
    xe::XeMutableU32Patcher pos_patcher{};
    xe::XeMutableU32Patcher fp_patcher{};
    xe::XeMutableU32Patcher np_patcher{};
    if (reg_mut) {
      pos_patcher.user = mut_cl;
      pos_patcher.next_cmd_id = t54_patcher_next_cmd_id;
      pos_patcher.register_u32 = t54_patcher_register_u32;
      pos_patcher.value_ptr = mut_pos0_ptr;
      if (mut_first_pool_ptr != nullptr && mut_num_new_pools_ptr != nullptr) {
        fp_patcher = pos_patcher;
        fp_patcher.value_ptr = mut_first_pool_ptr;
        np_patcher = pos_patcher;
        np_patcher.value_ptr = mut_num_new_pools_ptr;
      }
    }
    const xe::XeMutableU32Patcher* pos_p = reg_mut ? &pos_patcher : nullptr;
    const xe::XeMutableU32Patcher* fp_p =
        (reg_mut && mut_first_pool_ptr != nullptr && mut_num_new_pools_ptr != nullptr) ? &fp_patcher
                                                                                       : nullptr;
    const xe::XeMutableU32Patcher* np_p =
        (reg_mut && mut_first_pool_ptr != nullptr && mut_num_new_pools_ptr != nullptr) ? &np_patcher
                                                                                       : nullptr;

    uint64_t qkv_cid = 0ULL;
    if (reg_mut) {
      auto cid = mut_cl->next_mutable_command_id();
      if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
      qkv_cid = cid.value();
    }

    Result<void> rc = Result<void>::Ok();
    const bool slice_mrope = (mrope_pos3 != nullptr && mrope_pool_pos3 != nullptr);
    if (slice_mrope) {
      rc = xe::seq::qsa_prepare_qkv_q8g32_mrope(
          ex, qg_in, k_in, v_in, q.q_norm, q.k_norm, q_out, gate_out,
          reinterpret_cast<uint8_t*>(qv.k_cache), reinterpret_cast<uint8_t*>(qv.v_cache), nullptr,
          nullptr, slice_pos0, slice_T, cfg.qsa_num_attention_heads, cfg.qsa_num_kv_heads,
          cfg.qsa_head_dim, cfg.qsa_rotary_dim, cfg.qsa_rope_theta, cfg.rms_norm_eps, mrope_pos3,
          mrope_sec_h, mrope_sec_w);
    } else if (state_.kv_quant_mode() == KvQuantMode::Q8G32) {
      rc = xe::seq::qsa_prepare_qkv_q8g32(
          ex, qg_in, k_in, v_in, q.q_norm, q.k_norm, q_out, gate_out,
          reinterpret_cast<uint8_t*>(qv.k_cache), reinterpret_cast<uint8_t*>(qv.v_cache), nullptr,
          nullptr, slice_pos0, slice_T, cfg.qsa_num_attention_heads, cfg.qsa_num_kv_heads,
          cfg.qsa_head_dim, cfg.qsa_rotary_dim, cfg.qsa_rope_theta, cfg.rms_norm_eps);
    } else {
      rc = xe::seq::qsa_prepare_qkv(
          ex, qg_in, k_in, v_in, q.q_norm, q.k_norm, q_out, gate_out, qv.k_cache, qv.v_cache,
          nullptr, nullptr, slice_pos0, slice_T, cfg.qsa_num_attention_heads, cfg.qsa_num_kv_heads,
          cfg.qsa_head_dim, cfg.qsa_rotary_dim, cfg.qsa_rope_theta, cfg.rms_norm_eps);
    }
    if (!rc.ok()) return rc;
    if (reg_mut) {
      rc = mut_cl->register_mutable_u32_arg(qkv_cid, 11u, mut_pos0_ptr);
      if (!rc.ok()) return rc;
    }

    if (slice_mrope) {
      rc = xe::seq::qsa_indexer_update_mrope(
          ex, iq_in, ik_in, q.idx_q_norm, q.idx_k_norm, iq_out, qv.idx_k_raw, qv.idx_k_pool,
          slice_pos0, slice_T, idx_nh, idx_hd, cfg.qsa_rotary_dim, cfg.qsa_rope_theta, kpool,
          cfg.rms_norm_eps, mrope_pos3, mrope_pool_pos3, mrope_sec_h, mrope_sec_w, pos_p, fp_p,
          np_p);
    } else {
      rc = xe::seq::qsa_indexer_update(ex, iq_in, ik_in, q.idx_q_norm, q.idx_k_norm, iq_out,
                                       qv.idx_k_raw, qv.idx_k_pool, slice_pos0, slice_T, idx_nh,
                                       idx_hd, cfg.qsa_rotary_dim, cfg.qsa_rope_theta, kpool,
                                       cfg.rms_norm_eps, pos_p, fp_p, np_p);
    }
    if (!rc.ok()) return rc;

    if (state_.qsa_compact_scratch()) {
      if (state_.kv_quant_mode() == KvQuantMode::Q8G32) {
        if (slice_T >= 1u && slice_T <= 8u && cfg.qsa_head_dim == 256u && kpool == 4u &&
            cfg.indexer_budget >= kpool && cfg.qsa_num_kv_heads > 0u &&
            cfg.qsa_num_attention_heads >= cfg.qsa_num_kv_heads &&
            (cfg.qsa_num_attention_heads % cfg.qsa_num_kv_heads) == 0u) {
          const bool use_mask =
              ((slice_pos0 + slice_T) / kpool) > (cfg.indexer_budget / kpool);
          if (use_mask || pos_p != nullptr) {
            // CODING_STANDARDS §2.3: force internal_exec.auto_barrier = true on intermediate
            // indexer stages; honor caller `ex.auto_barrier` only on the final Split-S launch.
            xe::XeExecContext internal_exec = ex;
            internal_exec.auto_barrier = true;
            rc = xe::seq::qsa_indexer_scores(
                internal_exec, iq_out, qv.idx_k_pool, state_.qsa_idx_scores_dev, slice_pos0,
                slice_T, idx_nh, idx_hd, kpool, cfg.indexer_budget, pos_p);
            if (!rc.ok()) return rc;
            rc = xe::seq::qsa_indexer_select_compact_partitioned(
                internal_exec, state_.qsa_idx_scores_dev, state_.qsa_selected_blocks_dev,
                state_.qsa_selected_counts_dev, slice_pos0, slice_T, kpool, cfg.indexer_budget,
                /*forced_partitions=*/0u, pos_p);
            if (!rc.ok()) return rc;
          }
          return xe::seq::qsa_flash_compact_gqa8_split_q8g32(
              ex, q_out, gate_out, reinterpret_cast<const uint8_t*>(qv.k_cache),
              reinterpret_cast<const uint8_t*>(qv.v_cache), state_.qsa_selected_blocks_dev,
              state_.qsa_selected_counts_dev, /*attn_pregate_out_dev=*/nullptr, attn_out,
              slice_pos0, slice_T, cfg.qsa_num_attention_heads, cfg.qsa_num_kv_heads,
              cfg.qsa_head_dim, kpool, cfg.indexer_budget, xe::seq::PagedKvDesc{}, pos_p);
        }
        return xe::seq::qsa_sparse_attention_compact_q8g32(
            ex, q_out, gate_out, reinterpret_cast<const uint8_t*>(qv.k_cache),
            reinterpret_cast<const uint8_t*>(qv.v_cache), iq_out, qv.idx_k_pool, nullptr, attn_out,
            state_.qsa_idx_scores_dev, state_.qsa_selected_blocks_dev,
            state_.qsa_selected_counts_dev, slice_pos0, slice_T, cfg.qsa_num_attention_heads,
            cfg.qsa_num_kv_heads, cfg.qsa_head_dim, idx_nh, idx_hd, kpool, cfg.indexer_budget,
            pos_p);
      }
      return xe::seq::qsa_sparse_attention_compact(
          ex, q_out, gate_out, qv.k_cache, qv.v_cache, iq_out, qv.idx_k_pool, nullptr, attn_out,
          state_.qsa_idx_scores_dev, state_.qsa_selected_blocks_dev, state_.qsa_selected_counts_dev,
          slice_pos0, slice_T, cfg.qsa_num_attention_heads, cfg.qsa_num_kv_heads, cfg.qsa_head_dim,
          idx_nh, idx_hd, kpool, cfg.indexer_budget, pos_p);
    }

    if (state_.kv_quant_mode() == KvQuantMode::Q8G32) {
      return xe::seq::qsa_sparse_attention_q8g32(
          ex, q_out, gate_out, reinterpret_cast<const uint8_t*>(qv.k_cache),
          reinterpret_cast<const uint8_t*>(qv.v_cache), iq_out, qv.idx_k_pool, nullptr, attn_out,
          state_.qsa_idx_scores_dev, state_.qsa_visible_mask_dev, slice_pos0, slice_T,
          cfg.qsa_num_attention_heads, cfg.qsa_num_kv_heads, cfg.qsa_head_dim, idx_nh, idx_hd,
          kpool, cfg.indexer_budget);
    }
    return xe::seq::qsa_sparse_attention(
        ex, q_out, gate_out, qv.k_cache, qv.v_cache, iq_out, qv.idx_k_pool, nullptr, attn_out,
        state_.qsa_idx_scores_dev, state_.qsa_visible_mask_dev, slice_pos0, slice_T,
        cfg.qsa_num_attention_heads, cfg.qsa_num_kv_heads, cfg.qsa_head_dim, idx_nh, idx_hd, kpool,
        cfg.indexer_budget);
  };

  // Pre-classify greedy vs stochastic sequences and latch per-sequence Philox seeds BEFORE
  // neural drafting so `temp > 0` neural drafts sample stochastically from `q` for exact
  // Leviathan-Chen rejection verification.
  GenerationRequest default_greedy_req{};
  default_greedy_req.temperature = 0.0f;
  bool is_greedy_seq[Qwen4MtpRunner::kMaxBatchRows] = {};
  bool all_greedy = true;
  for (uint32_t i = 0u; i < M; ++i) {
    const GenerationRequest& req_i =
        (reqs[i].req != nullptr) ? *reqs[i].req : default_greedy_req;
    is_greedy_seq[i] = (req_i.temperature <= 0.0f || req_i.top_k == 1u);
    if (!is_greedy_seq[i]) {
      all_greedy = false;
      ParkedSequence* p = reqs[i].parked;
      if (!p->mtp.seed_latched) {
        p->mtp.latched_seed64 =
            (reqs[i].rng != nullptr) ? (*reqs[i].rng)() : (req_i.seed != 0u ? req_i.seed : 42ULL);
        p->mtp.seed_latched = true;
      }
    }
  }

  // 2. Batched `blk.40` neural draft across active neural-draft sequences (`step = 0 .. max_neural_steps - 1`).
  // Ticket 54: detect sibling T53's `47.76 MB W4_XE` `sub4` draft head via C++20 `HasSub4DraftHead`
  // concept so batched drafting avoids streaming the `540 MB` full `lm_head` on every draft step!
  xe::QuantMatrixView sub4_head{};
  const uint32_t* sub4_map_dev = nullptr;
  const bool use_sub4_draft = try_get_sub4_draft_head(mtp_runner_, &sub4_head, &sub4_map_dev);
  const bool use_mutable_cache = batched_mutable_graph_enabled() && ext != nullptr;
  // v1.4.1: Default OFF (deterministic greedy sub4 neural draft + zero-download GPU Dual-Pivot
  // Philox verification, TV == 0.0 exact — eliminates ~120-160 ms/step of synchronous FP32 logit
  // D2H + CPU full-vocab sorting on sampled M=2..4 batches!). Opt-in =1 keeps Leviathan-Chen.
  const bool use_stochastic_draft = batched_stochastic_draft_enabled();
  const bool can_replay_qsa = state_.qsa_compact_scratch() && (idx_hd <= 256u);

  // Per-step stochastic draft distributions `q(x)` (only populated when ARCJET_BATCH_STOCHASTIC_DRAFT=1).
  std::vector<SparseTokenProb> draft_q_probs[Qwen4MtpRunner::kMaxBatchRows][TwigBatchPlanner::kMaxK];
  bool draft_is_stochastic[Qwen4MtpRunner::kMaxBatchRows][TwigBatchPlanner::kMaxK] = {};
  std::vector<uint32_t> sub4_map_host;

  // Reusable single-round batched `blk.40` neural drafter (`B_s` active sequences at `step`).
  // When `capture_pmax` is true (v2.1 `draft_batch`), emits exact pre-sample `max-softmax` into
  // `pmax_out[0..B_s-1]` (greedy rows via `token_select_topk(top_k=1, compute_z_all=true)`;
  // stochastic rows via `draft_q_probs[i][step][0].prob`, strictly pre-sample -> TV == 0.0!).
  BatchedSpecTrace trace{};
  auto run_batched_neural_draft_round = [&](const uint32_t* act_seq,
                                            uint32_t B_s,
                                            uint32_t step,
                                            bool capture_pmax,
                                            float* pmax_out) -> Result<void> {
    if (B_s == 0u) return Result<void>::Ok();
    const auto t_round0 = std::chrono::steady_clock::now();
    double round_exec_ms = 0.0;
    const auto& mtp = weights_.mtp();

    for (uint32_t b = 0u; b < B_s; ++b) {
      const uint32_t i = act_seq[b];
      state_.token_ids_host()[b] = (step == 0u) ? reqs[i].cur_token : drafts[i][step - 1u];
    }

    uint64_t draft_sig = 0x54D00003ULL;
    t54_hash_mix(draft_sig, B_s);
    t54_hash_mix(draft_sig, step == 0u ? 1ULL : 0ULL);
    t54_hash_mix(draft_sig, static_cast<uint64_t>(state_.kv_quant_mode()));
    t54_hash_mix(draft_sig, use_sub4_draft ? 1ULL : 0ULL);
    t54_hash_mix(draft_sig, use_stochastic_draft ? 1ULL : 0ULL);
    t54_hash_mix(draft_sig, capture_pmax ? 1ULL : 0ULL);
    t54_hash_mix(draft_sig, state_.qsa_compact_scratch() ? 1ULL : 0ULL);
    for (uint32_t b = 0u; b < B_s; ++b) {
      const uint32_t i = act_seq[b];
      const uint32_t dpos = mtp_base_pos[i] + step;
      const bool use_mask_b = ((dpos + 1u) / kpool) > (cfg.indexer_budget / kpool);
      t54_hash_mix(draft_sig, i);
      t54_hash_mix(draft_sig, slot_of[i]->base);
      t54_hash_mix(draft_sig, reinterpret_cast<uintptr_t>(reqs[i].parked->dev));
      t54_hash_mix(draft_sig, parked_gen_.generation(reqs[i].parked->dev));
      t54_hash_mix(draft_sig, reinterpret_cast<uintptr_t>(seq_h_backbone_dev[i]));
      t54_hash_mix(draft_sig, use_mask_b ? 1ULL : 0ULL);
      t54_hash_mix(draft_sig, static_cast<uint64_t>(seq_vis_ord[i] + 1));
      if (use_stochastic_draft) {
        const GenerationRequest& req_i =
            (reqs[i].req != nullptr) ? *reqs[i].req : default_greedy_req;
        const bool wide_v = (req_i.top_k == 0u || req_i.top_k > xe::gemv::kTokenSelectMaxTopK);
        const bool dual_p = (req_i.min_p > 0.0f) || xe::gemv::token_select_dual_pivot_enabled();
        t54_hash_mix(draft_sig, is_greedy_seq[i] ? 1ULL : 0ULL);
        t54_hash_mix(draft_sig, wide_v ? 1ULL : 0ULL);
        t54_hash_mix(draft_sig, dual_p ? 1ULL : 0ULL);
      }
      if (!can_replay_qsa) {
        t54_hash_mix(draft_sig, dpos);
      }
    }

    CachedBatchedGraph* cg = nullptr;
    runtime::PreRecordedCmdList* active_draft_cl = &batch_spec_.draft_cl;
    if (use_mutable_cache) {
      const BatchedGraphKey dkey{draft_sig};
      cg = acquire_cached_graph(ext->draft_graphs, ext->graph_clock, &ctx_, dkey);
      if (cg != nullptr) active_draft_cl = &cg->cl;
    }

    if (cg != nullptr) {
      for (uint32_t b = 0u; b < B_s; ++b) {
        const uint32_t i = act_seq[b];
        cg->patched_draft_pos[b] = mtp_base_pos[i] + step;
        if (use_stochastic_draft) {
          const GenerationRequest& req_i =
              (reqs[i].req != nullptr) ? *reqs[i].req : default_greedy_req;
          cg->patched_sample_pos[b] = pos0[i] + step;
          cg->patched_inv_temp_bits[b] =
              std::bit_cast<uint32_t>(req_i.temperature > 0.0f ? (1.0f / req_i.temperature) : 1.0f);
          cg->patched_top_p_bits[b] = std::bit_cast<uint32_t>(req_i.top_p);
          cg->patched_min_p_bits[b] = std::bit_cast<uint32_t>(req_i.min_p);
          cg->patched_top_k[b] = req_i.top_k;
          cg->patched_seed_lo[b] = static_cast<uint32_t>(reqs[i].parked->mtp.latched_seed64);
          cg->patched_seed_hi[b] =
              static_cast<uint32_t>(reqs[i].parked->mtp.latched_seed64 >> 32u);
        }
      }
    }

    if (batch_vis_count > 0u) {
      for (uint32_t b = 0u; b < B_s; ++b) {
        const uint32_t i = act_seq[b];
        if (seq_vis_ord[i] < 0) continue;
        const uint32_t dpos = mtp_base_pos[i] + step;
        uint32_t* pool_buf = state_.batch_vision_pool_pos3(static_cast<uint32_t>(seq_vis_ord[i]));
        vision::fill_rope_pos3(slot_of[i]->rope, dpos, 1u, state_.batch_vision_pos3() + 3u * b);
        vision::write_pool_pos3(slot_of[i]->rope, dpos / kpool, (dpos + 1u) / kpool, kpool,
                                pool_buf);
      }
    }

    const bool replay_draft =
        (cg != nullptr && cg->recorded && cg->cl.is_mutable() && cg->recorded_sig == draft_sig);
    Result<void> r = Result<void>::Ok();
    if (replay_draft) {
      r = cg->cl.commit_mutable_updates();
      if (!r.ok()) return r;
      ++slot_stats_.batched_draft_replays;
      const auto t_exec0 = std::chrono::steady_clock::now();
      r = cg->cl.execute_sync();
      if (!r.ok()) return r;
      round_exec_ms = ms_since(t_exec0);
    } else {
      ++trace.draft_records;
      ++slot_stats_.batched_draft_rebuilds;
      if (cg != nullptr) {
        // Record baked parked dev pointers BEFORE reset/record so even a mid-record failure gets
        // scrubbed by `free_parked(p)` before `zeMemFree(p.dev)`!
        cg->baked_parked_count = B_s;
        for (uint32_t b = 0u; b < B_s; ++b) {
          cg->baked_parked_devs[b] = reqs[act_seq[b]].parked->dev;
        }
      }
      if (!active_draft_cl->is_initialized()) {
        r = active_draft_cl->init(&ctx_, /*request_mutable=*/false);
        if (!r.ok()) return r;
      }
      r = active_draft_cl->reset();
      if (!r.ok()) return r;
      xe::XeExecContext d_exec{};
      d_exec.ctx = &ctx_;
      d_exec.modules = &modules_;
      d_exec.cmd_list = active_draft_cl->raw_cmd_list();
      d_exec.auto_barrier = true;

      r = active_draft_cl->append_memcpy(state_.token_ids_dev, state_.token_ids_host(),
                                         static_cast<size_t>(B_s) * sizeof(uint32_t));
      if (!r.ok()) return r;
      for (uint32_t b = 0u; b < B_s; ++b) {
        const uint32_t i = act_seq[b];
        const float* src_h =
            (step == 0u) ? seq_h_backbone_dev[i]
                         : (batch_spec_.mtp_h_seq_dev + static_cast<size_t>(i) * FLAT);
        r = active_draft_cl->append_memcpy(
            batch_spec_.mtp_h_batch_dev + static_cast<size_t>(b) * FLAT, src_h,
            static_cast<size_t>(FLAT) * sizeof(float));
        if (!r.ok()) return r;
      }
      r = active_draft_cl->append_barrier();
      if (!r.ok()) return r;

      r = xe::gemv::embed_lookup_f32(d_exec, weights_.tok_embd(), state_.token_ids_dev, B_s,
                                     state_.tok_emb_dev);
      if (!r.ok()) return r;
      r = xe::mtp::eh_fuse_concat(d_exec, state_.tok_emb_dev, batch_spec_.mtp_h_batch_dev,
                                  mtp.w_e_norm, mtp.w_h_norm, batch_spec_.mtp_eh_cat_dev, B_s, HC,
                                  D, cfg.rms_norm_eps);
      if (!r.ok()) return r;
      r = batch_spec_linear_op(d_exec, mtp.w_eh_proj, batch_spec_.mtp_eh_cat_dev,
                               batch_spec_.mtp_h_batch_dev, B_s * HC);
      if (!r.ok()) return r;

      r = run_batch_hc_mix(d_exec, mtp.hc_attn, batch_spec_.mtp_h_batch_dev, B_s,
                           /*with_inject=*/true);
      if (!r.ok()) return r;

      const auto& mq = mtp.qsa;
      r = batch_spec_linear_op(d_exec, mq.wq, state_.mixed_dev, state_.qsa_qg_raw_dev, B_s);
      if (!r.ok()) return r;
      r = batch_spec_linear_op(d_exec, mq.wk, state_.mixed_dev, state_.qsa_k_raw_dev, B_s);
      if (!r.ok()) return r;
      r = batch_spec_linear_op(d_exec, mq.wv, state_.mixed_dev, state_.qsa_v_raw_dev, B_s);
      if (!r.ok()) return r;
      r = batch_spec_linear_op(d_exec, mq.idx_q_proj, state_.mixed_dev, state_.qsa_idx_q_raw_dev,
                               B_s);
      if (!r.ok()) return r;
      r = batch_spec_linear_op(d_exec, mq.idx_k_proj, state_.mixed_dev, state_.qsa_idx_k_raw_dev,
                               B_s);
      if (!r.ok()) return r;

      for (uint32_t b = 0u; b < B_s; ++b) {
        const uint32_t i = act_seq[b];
        const QsaLayerState mv = mtp_runner_.mtp_qsa_view_at(slot_of[i]->base);
        const bool mrope_b = (seq_vis_ord[i] >= 0);
        const uint32_t* pos3_b = mrope_b ? (state_.batch_vision_pos3() + 3u * b) : nullptr;
        const uint32_t* pool_pos3_b =
            mrope_b ? state_.batch_vision_pool_pos3(static_cast<uint32_t>(seq_vis_ord[i]))
                    : nullptr;
        r = run_qsa_slice(d_exec, mq, mv, b, mtp_base_pos[i] + step, 1u,
                          (cg != nullptr && cg->cl.is_mutable()) ? &cg->cl : nullptr,
                          (cg != nullptr) ? &cg->patched_draft_pos[b] : nullptr,
                          nullptr, nullptr, pos3_b, pool_pos3_b);
        if (!r.ok()) return r;
      }

      r = batch_spec_linear_op(d_exec, mq.wo, state_.qsa_attn_gated_dev, state_.y_sub_dev, B_s);
      if (!r.ok()) return r;
      r = xe::seq::hc_combine(d_exec, batch_spec_.mtp_h_batch_dev, state_.y_sub_dev,
                              state_.inject_dev, B_s, HC, D);
      if (!r.ok()) return r;

      r = run_batch_hc_mix(d_exec, mtp.hc_ffn, batch_spec_.mtp_h_batch_dev, B_s,
                           /*with_inject=*/true);
      if (!r.ok()) return r;

      const auto& mmoe = mtp.moe;
      r = batch_spec_linear_op(d_exec, mmoe.w_router, state_.mixed_dev, state_.moe_router_logits_dev,
                               B_s);
      if (!r.ok()) return r;
      r = xe::seq::moe_router_topk_softmax(d_exec, state_.moe_router_logits_dev,
                                           state_.moe_expert_ids_dev, state_.moe_expert_weights_dev,
                                           B_s, cfg.num_experts, cfg.num_experts_per_tok);
      if (!r.ok()) return r;
      if (B_s == 1u) {
        r = xe::gemv::moe_swiglu_decode(d_exec, mmoe.w_exp_gate, mmoe.w_exp_up, mmoe.w_exp_down,
                                        state_.moe_expert_ids_dev, state_.moe_expert_weights_dev,
                                        cfg.num_experts_per_tok, state_.mixed_dev,
                                        state_.moe_gate_dev, state_.moe_up_dev, state_.moe_out_dev,
                                        state_.y_sub_dev);
      } else {
        r = xe::gemm::moe_swiglu_prefill(d_exec, mmoe.w_exp_gate, mmoe.w_exp_up, mmoe.w_exp_down,
                                         state_.moe_expert_ids_dev, state_.moe_expert_weights_dev,
                                         B_s, cfg.num_experts_per_tok, state_.mixed_dev,
                                         state_.moe_gate_dev, state_.moe_up_dev, state_.moe_out_dev,
                                         state_.y_sub_dev);
      }
      if (!r.ok()) return r;

      r = batch_spec_linear_op(d_exec, mmoe.w_sh_gate, state_.mixed_dev, state_.moe_gate_dev, B_s);
      if (!r.ok()) return r;
      r = batch_spec_linear_op(d_exec, mmoe.w_sh_up, state_.mixed_dev, state_.moe_up_dev, B_s);
      if (!r.ok()) return r;
      r = xe::seq::swiglu_mul(d_exec, state_.moe_gate_dev, state_.moe_up_dev, state_.moe_gate_dev,
                              B_s * cfg.shared_expert_intermediate_size);
      if (!r.ok()) return r;
      r = batch_spec_linear_op(d_exec, mmoe.w_sh_down, state_.moe_gate_dev, state_.moe_out_dev,
                               B_s);
      if (!r.ok()) return r;
      r = xe::seq::shared_expert_gate_add(d_exec, state_.mixed_dev, mmoe.w_sh_gate_scalar,
                                          state_.moe_out_dev, state_.y_sub_dev, B_s, D);
      if (!r.ok()) return r;
      r = xe::seq::hc_combine(d_exec, batch_spec_.mtp_h_batch_dev, state_.y_sub_dev,
                              state_.inject_dev, B_s, HC, D);
      if (!r.ok()) return r;

      for (uint32_t b = 0u; b < B_s; ++b) {
        const uint32_t i = act_seq[b];
        r = active_draft_cl->append_memcpy(
            batch_spec_.mtp_h_seq_dev + static_cast<size_t>(i) * FLAT,
            batch_spec_.mtp_h_batch_dev + static_cast<size_t>(b) * FLAT,
            static_cast<size_t>(FLAT) * sizeof(float));
        if (!r.ok()) return r;
      }
      r = active_draft_cl->append_barrier();
      if (!r.ok()) return r;

      r = run_batch_hc_mix(d_exec, mtp.hc_head, batch_spec_.mtp_h_batch_dev, B_s,
                           /*with_inject=*/false);
      if (!r.ok()) return r;
      const uint32_t V_draft = use_sub4_draft ? sub4_head.rows : V;
      r = batch_spec_linear_op(d_exec, use_sub4_draft ? sub4_head : weights_.lm_head(),
                               state_.mixed_dev, batch_spec_.verify_logits_dev, B_s);
      if (!r.ok()) return r;

      const bool all_draft_greedy = all_greedy || !use_stochastic_draft;
      if (all_draft_greedy && !use_sub4_draft && !capture_pmax) {
        r = xe::mtp::argmax_f32(d_exec, batch_spec_.verify_logits_dev,
                                batch_spec_.selected_tokens_dev, B_s, V);
        if (!r.ok()) return r;
      } else {
        for (uint32_t b = 0u; b < B_s; ++b) {
          const uint32_t i = act_seq[b];
          const float* logits_b =
              batch_spec_.verify_logits_dev + static_cast<size_t>(b) * V_draft;
          if (!use_stochastic_draft || is_greedy_seq[i]) {
            if (capture_pmax) {
              // Exact pre-sample max-softmax (`1 / (z_all_hi + z_all_lo)`) + greedy argmax via
              // `token_select_topk(top_k=1, compute_z_all=true)`, staging 24 B into `logits_host`
              // (zero extra USM_Host allocations, 100% mutable-graph compatible).
              r = xe::gemv::token_select_topk(d_exec, logits_b, V_draft, /*top_k=*/1u,
                                              batch_spec_.select_scratch, /*compute_z_all=*/true,
                                              /*inv_temperature=*/1.0f,
                                              use_sub4_draft ? sub4_map_dev : nullptr);
              if (!r.ok()) return r;
              r = active_draft_cl->append_memcpy(
                  reinterpret_cast<uint8_t*>(state_.logits_host()) + static_cast<size_t>(b) * 32u,
                  batch_spec_.select_scratch.topk_out_dev,
                  xe::gemv::token_select_topk_copy_bytes(1u));
              if (!r.ok()) return r;
              if (use_sub4_draft) {
                r = xe::gemv::token_select_remap(
                    d_exec, batch_spec_.select_scratch, sub4_map_dev, V_draft,
                    batch_spec_.selected_tokens_dev + b,
                    &batch_spec_.select_scratch.topk_out_dev->candidates[0].id);
                if (!r.ok()) return r;
              } else {
                r = active_draft_cl->append_memcpy(
                    batch_spec_.selected_tokens_dev + b,
                    &batch_spec_.select_scratch.topk_out_dev->candidates[0].id, sizeof(uint32_t));
                if (!r.ok()) return r;
                r = active_draft_cl->append_barrier();
                if (!r.ok()) return r;
              }
            } else if (use_sub4_draft) {
              r = xe::gemv::token_select_argmax(d_exec, logits_b, V_draft,
                                                batch_spec_.select_scratch, sub4_map_dev);
              if (!r.ok()) return r;
              r = xe::gemv::token_select_remap(d_exec, batch_spec_.select_scratch, sub4_map_dev,
                                               V_draft, batch_spec_.selected_tokens_dev + b);
              if (!r.ok()) return r;
            } else {
              r = xe::mtp::argmax_f32(d_exec, logits_b, batch_spec_.selected_tokens_dev + b, 1u, V);
              if (!r.ok()) return r;
            }
          } else {
            // Ticket 54: Stochastic neural draft sampling from `q` (`subseq=0x10u`, with `min_p`).
            const GenerationRequest& req_i =
                (reqs[i].req != nullptr) ? *reqs[i].req : default_greedy_req;
            const uint32_t seed_lo = static_cast<uint32_t>(reqs[i].parked->mtp.latched_seed64);
            const uint32_t seed_hi =
                static_cast<uint32_t>(reqs[i].parked->mtp.latched_seed64 >> 32u);
            const bool wide_v =
                (req_i.top_k == 0u || req_i.top_k > xe::gemv::kTokenSelectMaxTopK);
            const bool dual_p =
                (req_i.min_p > 0.0f) || xe::gemv::token_select_dual_pivot_enabled();
            xe::gemv::TokenSelectMutablePatcher dp{};
            const xe::gemv::TokenSelectMutablePatcher* dp_ptr = nullptr;
            if (cg != nullptr && cg->cl.is_mutable()) {
              dp.user = &cg->cl;
              dp.next_cmd_id = t54_patcher_next_cmd_id;
              dp.register_u32 = t54_patcher_register_u32;
              dp.inv_temp_bits = &cg->patched_inv_temp_bits[b];
              dp.top_p_bits = &cg->patched_top_p_bits[b];
              dp.min_p_bits = &cg->patched_min_p_bits[b];
              dp.top_k = &cg->patched_top_k[b];
              dp.seed_lo = &cg->patched_seed_lo[b];
              dp.seed_hi = &cg->patched_seed_hi[b];
              dp.seq_pos = &cg->patched_sample_pos[b];
              dp_ptr = &dp;
            }
            r = xe::gemv::token_select_sample(
                d_exec, logits_b, V_draft, req_i.temperature, req_i.top_k, req_i.top_p, seed_lo,
                seed_hi, pos0[i] + step, /*subseq=*/0x10u, batch_spec_.select_scratch,
                batch_spec_.selected_tokens_dev + b, wide_v,
                use_sub4_draft ? sub4_map_dev : nullptr, /*out_active_probs_dev=*/nullptr, dp_ptr,
                req_i.min_p, dual_p);
            if (!r.ok()) return r;
            if (use_sub4_draft) {
              r = xe::gemv::token_select_remap(d_exec, batch_spec_.select_scratch, sub4_map_dev,
                                               V_draft, batch_spec_.selected_tokens_dev + b,
                                               batch_spec_.selected_tokens_dev + b);
              if (!r.ok()) return r;
            }
          }
        }
      }
      r = active_draft_cl->append_memcpy(
          state_.token_ids_host() + TwigBatchPlanner::kMaxTotalRows,
          batch_spec_.selected_tokens_dev, static_cast<size_t>(B_s) * sizeof(uint32_t));
      if (!r.ok()) return r;

      r = active_draft_cl->close();
      if (!r.ok()) return r;
      if (cg != nullptr && cg->cl.is_mutable()) {
        cg->recorded = true;
        cg->recorded_sig = draft_sig;
        cg->baked_parked_count = B_s;
        for (uint32_t b = 0u; b < B_s; ++b) {
          cg->baked_parked_devs[b] = reqs[act_seq[b]].parked->dev;
        }
      }
      const auto t_exec0 = std::chrono::steady_clock::now();
      r = active_draft_cl->execute_sync();
      if (!r.ok()) return r;
      round_exec_ms = ms_since(t_exec0);
    }  // end record-vs-replay

    // Read greedy `pmax` from `logits_host` FIRST (before any stochastic row overwrites `logits_host`).
    if (capture_pmax && pmax_out != nullptr) {
      for (uint32_t b = 0u; b < B_s; ++b) {
        const uint32_t i = act_seq[b];
        if (!use_stochastic_draft || is_greedy_seq[i]) {
          const auto* hdr = reinterpret_cast<const xe::gemv::TokenSelectTopKHeader*>(
              reinterpret_cast<const uint8_t*>(state_.logits_host()) +
              static_cast<size_t>(b) * 32u);
          const double z = static_cast<double>(hdr->z_all_hi) + static_cast<double>(hdr->z_all_lo);
          pmax_out[b] = (hdr->count > 0u && std::isfinite(z) && z >= 1.0)
                            ? std::clamp(static_cast<float>(1.0 / z), 1e-4f, 1.0f)
                            : 0.5f;
        } else {
          pmax_out[b] = 0.5f;
        }
      }
    }

    for (uint32_t b = 0u; b < B_s; ++b) {
      const uint32_t i = act_seq[b];
      if (step >= lookup_avail[i]) {
        const uint32_t dtok = state_.token_ids_host()[TwigBatchPlanner::kMaxTotalRows + b];
        drafts[i][step] = (dtok < V) ? dtok : 0u;
        if (use_stochastic_draft && !is_greedy_seq[i]) {
          const uint32_t V_draft = use_sub4_draft ? sub4_head.rows : V;
          const GenerationRequest& req_i =
              (reqs[i].req != nullptr) ? *reqs[i].req : default_greedy_req;
          if (allocator_
                  .download_from_device(
                      state_.logits_host(),
                      batch_spec_.verify_logits_dev + static_cast<size_t>(b) * V_draft,
                      static_cast<size_t>(V_draft) * sizeof(float))
                  .ok()) {
            if (use_sub4_draft) {
              if (sub4_map_host.size() != V_draft) {
                sub4_map_host.resize(V_draft, 0xFFFFFFFFu);
                (void)allocator_.download_from_device(
                    sub4_map_host.data(), sub4_map_dev,
                    static_cast<size_t>(V_draft) * sizeof(uint32_t));
              }
              // Unused ring rows hold stale weights; the GPU sampler masks them, so q must too.
              for (uint32_t row = 0u; row < V_draft; ++row) {
                if (sub4_map_host[row] == kDraftVocabMaskedId) {
                  state_.logits_host()[row] = -std::numeric_limits<float>::infinity();
                }
              }
            }
            build_filtered_probs_min_p(state_.logits_host(), V_draft, req_i.temperature,
                                       req_i.top_k, req_i.top_p, req_i.min_p, nullptr,
                                       draft_q_probs[i][step]);
            if (use_sub4_draft) {
              for (auto& sp : draft_q_probs[i][step]) {
                if (sp.id < sub4_map_host.size() && sub4_map_host[sp.id] < V) {
                  sp.id = sub4_map_host[sp.id];
                }
              }
            }
            draft_is_stochastic[i][step] = !draft_q_probs[i][step].empty();
            if (capture_pmax && pmax_out != nullptr && !draft_q_probs[i][step].empty()) {
              // Strict pre-sample max_v q(v) (sorted descending -> index 0), preserving TV == 0.0.
              pmax_out[b] = std::clamp(draft_q_probs[i][step][0].prob, 1e-4f, 1.0f);
            }
          }
        }
      }
    }
    ++trace.draft_rounds;
    trace.draft_exec_ms += round_exec_ms;
    trace.draft_host_ms += ms_since(t_round0) - round_exec_ms;
    return Result<void>::Ok();
  };

  // 2. Plan & run multi-agent drafting:
  //    - `ARCJET_BATCH_SPEC_ALLOCATOR=1` (v3.5, opt-in): exact `TV == 0.000` round-by-round
  //      heterogeneous `arcjet::DepthAllocator` with per-B Dinkelbach `lambda`, lookup priority
  //      (`accept = 1.0`), and row-less leaf tracking (`emit_bonus = false`) for non-granted streams.
  //    - `ARCJET_BATCH_SPEC_ALLOCATOR=0` + `ARCJET_V21_BATCH_SPEC=1`: legacy `v21::draft_batch`.
  //    - `ARCJET_BATCH_SPEC_ALLOCATOR=0` + `ARCJET_V21_BATCH_SPEC=0`: exact v1.9 suffix-only fallback.
  const bool use_depth_alloc = arcjet::batch_spec_allocator_enabled() && ext != nullptr;
  const bool use_v21 = !use_depth_alloc && v21_batch_spec_enabled() && ext != nullptr;
  TwigBatchPlanner::Plan plan{};
  bool needs_neural[Qwen4MtpRunner::kMaxBatchRows] = {};
  uint32_t neural_drafted_n[Qwen4MtpRunner::kMaxBatchRows] = {};
  uint32_t stream_tested_k[Qwen4MtpRunner::kMaxBatchRows] = {};
  bool stream_emit_bonus[Qwen4MtpRunner::kMaxBatchRows] = {};
  for (uint32_t i = 0u; i < M; ++i) {
    stream_emit_bonus[i] = true;
  }
  float draft_pmax[Qwen4MtpRunner::kMaxBatchRows][TwigBatchPlanner::kMaxK] = {};
  int v21_slot_ids[Qwen4MtpRunner::kMaxBatchRows] = {};
  const uint32_t alloc_rows_cap =
      (batch_spec_.allocated_rows > 0u) ? batch_spec_.allocated_rows
                                        : TwigBatchPlanner::kDefaultMaxTotalRows;
  const uint32_t v21_max_rows_cap =
      std::min<uint32_t>(TwigBatchPlanner::v21_batch_max_rows(), alloc_rows_cap);

  if (use_depth_alloc) {
    const int B_int = static_cast<int>(M);
    const int max_draft_rows =
        (v21_max_rows_cap > M) ? static_cast<int>(v21_max_rows_cap - M) : 0;
    if (max_draft_rows <= 0) {
      return Result<void>::Err(ErrorCode::UNSUPPORTED,
                               "batched_speculative_decode_step: no draft row budget");
    }
    const uint32_t neural_k_cap = resolve_depth_alloc_neural_kmax(mtp_runner_.config());
    BatchSpecExtState::V21SlotState* vslot_ptrs[Qwen4MtpRunner::kMaxBatchRows] = {};
    uint32_t stream_k_limit[Qwen4MtpRunner::kMaxBatchRows] = {};
    std::array<uint8_t, arcjet::kMaxStreams> active_ids{};
    int n_act = 0;

    for (uint32_t i = 0u; i < M; ++i) {
      vslot_ptrs[i] = &ext->v21_slot_state[slot_of[i]->id];
      const uint32_t kv_lim =
          (safe_rem_arr[i] > 1u)
              ? std::min<uint32_t>(TwigBatchPlanner::kMaxK, safe_rem_arr[i] - 1u)
              : 0u;
      const uint32_t bud_lim =
          (reqs[i].max_remaining_tokens > 0ULL)
              ? static_cast<uint32_t>(std::min<uint64_t>(
                    static_cast<uint64_t>(TwigBatchPlanner::kMaxK),
                    reqs[i].max_remaining_tokens - 1ULL))
              : TwigBatchPlanner::kMaxK;
      const uint32_t common_lim = std::min(kv_lim, bud_lim);
      if (lookup_avail[i] > 0u) {
        stream_k_limit[i] = std::min(common_lim, lookup_avail[i]);
      } else {
        const QsaLayerState mv = mtp_runner_.mtp_qsa_view_at(slot_of[i]->base);
        const uint32_t mtp_kv_lim =
            (seq_h_backbone_dev[i] != nullptr && mv.k_cache != nullptr &&
             slot_of[i]->rows > mtp_base_pos[i])
                ? std::min<uint32_t>(neural_k_cap, slot_of[i]->rows - mtp_base_pos[i])
                : 0u;
        stream_k_limit[i] = std::min(common_lim, mtp_kv_lim);
      }
      if (stream_k_limit[i] > 0u && n_act < arcjet::kMaxStreams) {
        active_ids[static_cast<size_t>(n_act++)] = static_cast<uint8_t>(i);
      }
    }
    if (n_act == 0) {
      return Result<void>::Err(ErrorCode::UNSUPPORTED,
                               "batched_speculative_decode_step: no eligible draft streams");
    }

    arcjet::DepthAllocator alloc(ext->v35_cost);
    alloc.begin(B_int, ext->v35_prices.lambda(B_int), max_draft_rows,
                static_cast<int>(TwigBatchPlanner::kMaxK));

    for (uint32_t round_step = 0u; round_step < TwigBatchPlanner::kMaxK && n_act > 0;
         ++round_step) {
      int cur_n = 0;
      for (int a = 0; a < n_act; ++a) {
        const uint8_t id = active_ids[static_cast<size_t>(a)];
        if (round_step < stream_k_limit[id]) {
          active_ids[static_cast<size_t>(cur_n++)] = id;
        }
      }
      if (cur_n == 0) break;

      uint32_t neural_seq[Qwen4MtpRunner::kMaxBatchRows] = {};
      int neural_pos[Qwen4MtpRunner::kMaxBatchRows] = {};
      uint32_t neural_n = 0u;
      std::array<float, arcjet::kMaxStreams> round_accept{};

      for (int a = 0; a < cur_n; ++a) {
        const uint32_t id = active_ids[static_cast<size_t>(a)];
        if (lookup_avail[id] > 0u) {
          drafts[id][round_step] = lookup_drafts[id][round_step];
          round_accept[static_cast<size_t>(a)] = 1.0f;
        } else {
          neural_pos[neural_n] = a;
          neural_seq[neural_n] = id;
          ++neural_n;
        }
      }

      if (neural_n > 0u) {
        float pmax_round[Qwen4MtpRunner::kMaxBatchRows] = {};
        for (uint32_t b = 0u; b < neural_n; ++b) {
          const uint32_t id = neural_seq[b];
          slot_of[id]->mtp.dirty_end =
              std::max(slot_of[id]->mtp.dirty_end, mtp_base_pos[id] + round_step + 1u);
        }
        auto dr = run_batched_neural_draft_round(neural_seq, neural_n, round_step,
                                                 /*capture_pmax=*/true, pmax_round);
        if (!dr.ok()) return dr;
        for (uint32_t b = 0u; b < neural_n; ++b) {
          const uint32_t id = neural_seq[b];
          const int a = neural_pos[b];
          neural_drafted_n[id] = round_step + 1u;
          draft_pmax[id][round_step] = pmax_round[b];
          round_accept[static_cast<size_t>(a)] = vslot_ptrs[id]->cal.q(pmax_round[b]);
        }
      }

      n_act = alloc.grant(
          std::span<uint8_t>(active_ids.data(), static_cast<size_t>(cur_n)),
          std::span<const float>(round_accept.data(), static_cast<size_t>(cur_n)));
    }

    // Theorem 1 (TV == 0.000): NEVER abort here even if `alloc.draft_rows() == 0` (`total_rows == M`),
    // because Round 0 already drew tokens that MUST be tested on base rows `0..M-1` as row-less leaves!
    plan.valid = true;
    plan.num_seqs = M;
    uint32_t cursor = 0u;
    for (uint32_t i = 0u; i < M; ++i) {
      const uint32_t verify_k_i =
          static_cast<uint32_t>(std::max(0, alloc.rows(static_cast<int>(i))));
      const uint32_t drawn_k_i =
          static_cast<uint32_t>(std::max(0, alloc.drawn(static_cast<int>(i))));
      plan.draft_k[i] = verify_k_i;
      plan.row_offset[i] = cursor;
      cursor += (1u + verify_k_i);
      stream_tested_k[i] = drawn_k_i;
      stream_emit_bonus[i] = alloc.emit_bonus(static_cast<int>(i));
      if (neural_drafted_n[i] > 0u) {
        needs_neural[i] = true;
      }
    }
    plan.total_rows = cursor;
  } else if (use_v21) {
    const int B_int = static_cast<int>(M);
    if (!ext->v21_batch_rate_init[M]) {
      ext->v21_batch_rate[M].reset(static_cast<float>(M), ext->v21_cost.V[M]);
      ext->v21_batch_rate_init[M] = true;
    }
    for (uint32_t i = 0u; i < M; ++i) {
      v21_slot_ids[i] = slot_of[i]->id;
    }
    float fair_weights[Qwen4MtpRunner::kMaxBatchRows] = {};
    const int fair_max_m = ext->v21_fairness.prepare_batch(
        ext->v21_cost, v21_slot_ids, B_int, static_cast<int>(v21_max_rows_cap), fair_weights);

    v21::Seq vseqs[v21::BMAX] = {};
    v21::Forecast vforecasts[v21::BMAX] = {};
    BatchSpecExtState::V21SlotState* vslot_ptrs[Qwen4MtpRunner::kMaxBatchRows] = {};

    for (uint32_t i = 0u; i < M; ++i) {
      auto& st = ext->v21_slot_state[slot_of[i]->id];
      vslot_ptrs[i] = &st;
      vforecasts[i] = st.forecast;
      vseqs[i].fairness_weight = fair_weights[i];

      const uint32_t kv_lim =
          (safe_rem_arr[i] > 1u) ? std::min<uint32_t>(static_cast<uint32_t>(v21::KMAX),
                                                      safe_rem_arr[i] - 1u)
                                 : 0u;
      const uint32_t bud_lim =
          (reqs[i].max_remaining_tokens > 0ULL)
              ? static_cast<uint32_t>(std::min<uint64_t>(
                    static_cast<uint64_t>(v21::KMAX), reqs[i].max_remaining_tokens - 1ULL))
              : static_cast<uint32_t>(v21::KMAX);
      const uint32_t common_lim = std::min(kv_lim, bud_lim);

      if (lookup_avail[i] > 0u) {
        vseqs[i].lookup = true;
        const uint32_t lim_i = std::min(common_lim, lookup_avail[i]);
        vseqs[i].limit = static_cast<int>(lim_i);
        const float q_base =
            forced[i]
                ? 0.995f
                : std::clamp(0.84f + 0.02f * static_cast<float>(std::min(lookup_avail[i], 4u)) +
                                 0.01f * static_cast<float>(std::min(lookup_ext[i], 4u)),
                             0.84f, 0.96f);
        float surv = 1.0f;
        for (int j = 0; j < v21::KMAX; ++j) {
          const float qj =
              forced[i] ? 0.995f : std::clamp(q_base * std::pow(0.98f, static_cast<float>(j)),
                                              0.50f, 0.99f);
          surv *= qj;
          vseqs[i].Q[j] = surv;
        }
      } else {
        vseqs[i].lookup = false;
        const QsaLayerState mv = mtp_runner_.mtp_qsa_view_at(slot_of[i]->base);
        const uint32_t mtp_kv_lim =
            (seq_h_backbone_dev[i] != nullptr && mv.k_cache != nullptr &&
             slot_of[i]->rows > mtp_base_pos[i])
                ? std::min<uint32_t>(static_cast<uint32_t>(v21::KMAX),
                                     slot_of[i]->rows - mtp_base_pos[i])
                : 0u;
        vseqs[i].limit = static_cast<int>(std::min(common_lim, mtp_kv_lim));
      }
    }

    Result<void> draft_err = Result<void>::Ok();
    const float cur_tau = ext->v21_batch_rate[M].tau();
    const v21::Plan vplan = v21::draft_batch(
        ext->v21_cost, vseqs, vforecasts, B_int, cur_tau,
        [&](const int* ids, int n, int round, float* qhat) {
          if (!draft_err.ok() || n <= 0) {
            for (int a = 0; a < n; ++a) qhat[a] = 0.0f;
            return;
          }
          uint32_t act_seq[Qwen4MtpRunner::kMaxBatchRows] = {};
          float pmax_round[Qwen4MtpRunner::kMaxBatchRows] = {};
          for (int a = 0; a < n; ++a) {
            act_seq[a] = static_cast<uint32_t>(ids[a]);
          }
          const uint32_t step = static_cast<uint32_t>(round - 1);
          draft_err = run_batched_neural_draft_round(act_seq, static_cast<uint32_t>(n), step,
                                                     /*capture_pmax=*/true, pmax_round);
          if (!draft_err.ok()) {
            for (int a = 0; a < n; ++a) qhat[a] = 0.0f;
            return;
          }
          for (int a = 0; a < n; ++a) {
            const uint32_t i = act_seq[a];
            draft_pmax[i][step] = pmax_round[a];
            const float q_est = vslot_ptrs[i]->cal.q(pmax_round[a]);
            qhat[a] = q_est;
            vforecasts[i].update(round - 1, q_est);
            neural_drafted_n[i] = static_cast<uint32_t>(round);
          }
        },
        fair_max_m);

    for (uint32_t i = 0u; i < M; ++i) {
      vslot_ptrs[i]->forecast = vforecasts[i];
      if (neural_drafted_n[i] > 0u) {
        slot_of[i]->mtp.dirty_end =
            std::max(slot_of[i]->mtp.dirty_end, mtp_base_pos[i] + neural_drafted_n[i]);
      }
    }
    if (!draft_err.ok()) return draft_err;

    plan.valid = true;
    plan.num_seqs = M;
    uint32_t cursor = 0u;
    for (uint32_t i = 0u; i < M; ++i) {
      const uint32_t Ki = static_cast<uint32_t>(std::clamp(vplan.K[i], 0, v21::KMAX));
      plan.draft_k[i] = Ki;
      plan.row_offset[i] = cursor;
      cursor += (1u + Ki);
      stream_tested_k[i] = Ki;
      stream_emit_bonus[i] = true;
      if (vseqs[i].lookup) {
        const uint32_t copy_n = std::min(Ki, lookup_avail[i]);
        for (uint32_t j = 0u; j < copy_n; ++j) drafts[i][j] = lookup_drafts[i][j];
      } else if (neural_drafted_n[i] > 0u) {
        needs_neural[i] = true;
      }
    }
    plan.total_rows = cursor;
    if (!twig_plan_eligible_for_batch_spec(plan, M)) {
      return Result<void>::Err(ErrorCode::UNSUPPORTED,
                               "batched_speculative_decode_step: v21 planner chose K=0");
    }
  } else {
    // Legacy v1.9 zero-neural suffix-only fallback (`ARCJET_V21_BATCH_SPEC=0`).
    plan = TwigBatchPlanner::plan_suffix_heterogeneous(twig_in, M, TwigBatchPlanner::batch_max_rows());
    if (!twig_plan_eligible_for_batch_spec(plan, M)) {
      return Result<void>::Err(ErrorCode::UNSUPPORTED,
                               "batched_speculative_decode_step: no heterogeneous suffix hit");
    }
    uint32_t max_neural_steps = 0u;
    for (uint32_t i = 0u; i < M; ++i) {
      const uint32_t Ki = plan.draft_k[i];
      stream_tested_k[i] = Ki;
      stream_emit_bonus[i] = true;
      const uint32_t copy_n = std::min(Ki, lookup_avail[i]);
      for (uint32_t j = 0u; j < copy_n; ++j) {
        drafts[i][j] = lookup_drafts[i][j];
      }
      if (Ki > lookup_avail[i]) {
        const QsaLayerState mv = mtp_runner_.mtp_qsa_view_at(slot_of[i]->base);
        if (seq_h_backbone_dev[i] == nullptr || mv.k_cache == nullptr ||
            mtp_base_pos[i] + Ki > slot_of[i]->rows) {
          return Result<void>::Err(ErrorCode::UNSUPPORTED,
                                   "batched_speculative_decode_step: neural MTP KV unavailable");
        }
        needs_neural[i] = true;
        neural_drafted_n[i] = Ki;
        max_neural_steps = std::max(max_neural_steps, Ki);
      }
    }
    if (max_neural_steps > 0u) {
      for (uint32_t step = 0u; step < max_neural_steps; ++step) {
        uint32_t act_seq[Qwen4MtpRunner::kMaxBatchRows] = {};
        uint32_t B_s = 0u;
        for (uint32_t i = 0u; i < M; ++i) {
          if (needs_neural[i] && step < plan.draft_k[i]) {
            act_seq[B_s++] = i;
          }
        }
        if (B_s == 0u) break;
        auto dr = run_batched_neural_draft_round(act_seq, B_s, step, /*capture_pmax=*/false, nullptr);
        if (!dr.ok()) return dr;
      }
      for (uint32_t i = 0u; i < M; ++i) {
        if (needs_neural[i]) {
          slot_of[i]->mtp.dirty_end =
              std::max(slot_of[i]->mtp.dirty_end, mtp_base_pos[i] + plan.draft_k[i]);
        }
      }
    }
  }
  const auto t_draft1 = std::chrono::steady_clock::now();

  // 3. Single-Pass Static-Bucket Ragged Backbone Verify (`N_verify in {4, 8, 12, 16, 24, 32}`).
  const uint32_t N_actual = plan.total_rows;
  struct HistoryRollbackGuard {
    ConversationSlot* const* slots = nullptr;
    const uint32_t* saved_len = nullptr;
    uint32_t count = 0u;
    bool committed = false;
    ~HistoryRollbackGuard() {
      if (!committed && slots && saved_len) {
        for (uint32_t i = 0u; i < count; ++i) {
          slots[i]->history.resize(saved_len[i]);
        }
      }
    }
  } hist_guard{slot_of, pos0, M, false};

  if (use_ple) {
    auto er = prefill_engram_event_.reset_from_host();
    if (!er.ok()) return er;
  }

  const auto* arena0 = static_cast<const uint8_t*>(state_.recurrent_arena_dev());
  auto row_rec = [&](uint32_t seq_idx, const float* state_ptr) -> float* {
    return reinterpret_cast<float*>(static_cast<uint8_t*>(reqs[seq_idx].parked->dev) +
                                    (reinterpret_cast<const uint8_t*>(state_ptr) - arena0));
  };
  auto row_rec_u16 = [&](uint32_t seq_idx, const uint16_t* state_ptr) -> uint16_t* {
    return reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(reqs[seq_idx].parked->dev) +
                                       (reinterpret_cast<const uint8_t*>(state_ptr) - arena0));
  };

  // Resolve effective LM head mode BEFORE verify graph acquisition (supports N_verify up to 32
  // via <= 16-row chunking + compact K2=128 candidate download for T > 0 stochastic draft verify).
  const bool can_replay_verify =
      can_replay_qsa &&
      (!use_ple || (Qwen4Config::ple_conv_kernel_size == 4u && Qwen4Config::ple_dilation == 3u));
  bool all_screened_sampled_ok = true;
  for (uint32_t i = 0u; i < M; ++i) {
    const GenerationRequest& req_i =
        (reqs[i].req != nullptr) ? *reqs[i].req : default_greedy_req;
    if (!batch_row_allows_screened_logits(req_i)) {
      all_screened_sampled_ok = false;
    }
  }
  const xe::gemv::TwoLevelHeadBackend tl_backend = xe::gemv::resolve_two_level_backend(
      weights_.two_level_lm_head_backend(),
      mtp_runner_.has_two_level_lm_head_cpu_ready(),
      mtp_runner_.has_two_level_lm_head_gpu_ready());
  const bool fast_spec_on = batched_fast_spec_enabled();
  FastBatchSpecPlan fast_plan = plan_fast_batch_spec(
      fast_spec_on, std::min<uint32_t>(N_actual, xe::gemv::kTwoLevelGpuMaxM), D, all_greedy,
      all_screened_sampled_ok, use_stochastic_draft, tl_backend);

  // Lazy allocation of compact K2=128 screened candidate buffers (`1 KB/row`) for T > 0 stochastic
  // draft verify so we never fall into the 1-row 248K `matvec_f32` + sync trap!
  // Strictly gated on `use_v21` so `ARCJET_V21_BATCH_SPEC=0` is a 100% pure v1.9 A/B baseline.
  bool use_screened_cand_download = false;
  if ((use_v21 || use_depth_alloc) && fast_plan.fast_enabled &&
      tl_backend == xe::gemv::TwoLevelHeadBackend::GpuXe &&
      !all_greedy && all_screened_sampled_ok && ext != nullptr &&
      weights_.has_two_level_lm_head_gpu()) {
    if (use_stochastic_draft) {
      if (!ext->two_level_init_attempted && ext->allocator != nullptr) {
        ext->two_level_init_attempted = true;
        const uint32_t k1_cap =
            std::min<uint32_t>(V, xe::gemv::kTwoLevelDefaultK1) + xe::gemv::kTwoLevelS1Slack;
        if (xe::gemv::alloc_two_level_head_gpu_scratch(
                ext->allocator, V, D, xe::gemv::kTwoLevelGpuMaxM, k1_cap, xe::gemv::kTwoLevelMaxK2,
                ext->two_level_scratch)
                .ok()) {
          const uint64_t ids_bytes = static_cast<uint64_t>(TwigBatchPlanner::kMaxTotalRows) *
                                     xe::gemv::kTwoLevelMaxK2 * sizeof(uint32_t);
          const uint64_t log_bytes = static_cast<uint64_t>(TwigBatchPlanner::kMaxTotalRows) *
                                     xe::gemv::kTwoLevelMaxK2 * sizeof(float);
          const uint64_t cbytes = std::max<uint64_t>(align_up_256(ids_bytes) + log_bytes, 4096ULL);
          auto ca = ext->allocator->alloc_device_arena(cbytes, /*zero_fill=*/true);
          if (ca.ok()) {
            ext->two_level_cand_arena_dev = ca.value();
            ext->two_level_cand_arena_bytes = cbytes;
            auto* cb = static_cast<uint8_t*>(ext->two_level_cand_arena_dev);
            ext->two_level_cand_ids_dev = reinterpret_cast<uint32_t*>(cb);
            ext->two_level_cand_logits_dev = reinterpret_cast<float*>(cb + align_up_256(ids_bytes));
            ext->two_level_cand_k2 = xe::gemv::kTwoLevelDefaultK2Sampled;
          } else {
            xe::gemv::free_two_level_head_gpu_scratch(ext->allocator, ext->two_level_scratch);
          }
        }
      }
      if (ext->two_level_scratch.device_buf != nullptr && ext->two_level_cand_ids_dev != nullptr &&
          ext->two_level_cand_logits_dev != nullptr) {
        fast_plan.head_mode = Qwen4MtpRunner::BatchedHeadMode::kGpuTwoLevelSampled;
        fast_plan.head_k2 = xe::gemv::kTwoLevelDefaultK2Sampled;
        use_screened_cand_download = true;
      }
    }
  }
  if (fast_plan.fast_enabled && tl_backend == xe::gemv::TwoLevelHeadBackend::GpuXe &&
      mtp_runner_.has_two_level_lm_head_gpu_ready()) {
    if (all_greedy) {
      fast_plan.head_mode = Qwen4MtpRunner::BatchedHeadMode::kGpuTwoLevelGreedy;
      fast_plan.head_k2 = xe::gemv::kTwoLevelDefaultK2Greedy;
    } else if (all_screened_sampled_ok && !use_stochastic_draft) {
      fast_plan.head_mode = Qwen4MtpRunner::BatchedHeadMode::kGpuTwoLevelSampled;
      fast_plan.head_k2 = xe::gemv::kTwoLevelDefaultK2Sampled;
    }
  }

  uint32_t max_verify_rows =
      (use_v21 || use_depth_alloc)
          ? v21_max_rows_cap
          : std::min<uint32_t>(TwigBatchPlanner::batch_max_rows(), alloc_rows_cap);
  if (fast_plan.head_mode == Qwen4MtpRunner::BatchedHeadMode::kCpuTwoLevelGreedy &&
      N_actual > xe::gemv::kTwoLevelMaxM) {
    fast_plan.head_mode = Qwen4MtpRunner::BatchedHeadMode::kFullUnscreened;
    fast_plan.head_k2 = 0u;
  } else if (fast_plan.head_mode == Qwen4MtpRunner::BatchedHeadMode::kCpuTwoLevelGreedy) {
    max_verify_rows = std::min<uint32_t>(max_verify_rows, xe::gemv::kTwoLevelMaxM);
  }
  max_verify_rows = std::max<uint32_t>(max_verify_rows, N_actual);

  const uint32_t moe_verify_rows_need = use_v21 ? max_verify_rows : N_actual;
  const auto& eu_sc = mtp_runner_.expert_union_scratch();
  const bool use_dual_tier_moe =
      xe::mtp::moe_dual_tier_enabled() && mtp_runner_.is_ready() &&
      moe_verify_rows_need <= mtp_runner_.verify_rows_cap() &&
      eu_sc.unique_expert_ids_dev != nullptr &&
      eu_sc.sparse_expert_ids_dev != nullptr &&
      eu_sc.dense_expert_ids_dev != nullptr;

  const bool dn_tape_ready =
      batched_deltanet_tape_enabled() && ext != nullptr && ext->tape_arena_dev != nullptr;
  const bool dn_tape_shape_ok =
      state_.deltanet_state_bf16()
          ? xe::seq::deltanet_bf16_supported(1u, cfg.deltanet_head_k_dim, cfg.deltanet_head_v_dim)
          : (xe::seq::deltanet_recurrent_pingpong_supported(1u, cfg.deltanet_head_k_dim,
                                                            cfg.deltanet_head_v_dim) &&
             xe::seq::deltanet_tape_supported(1u, cfg.deltanet_head_k_dim,
                                              cfg.deltanet_head_v_dim));

  // SPEC-1: Build `row_set_sig` WITHOUT per-sequence `(plan.draft_k[i], plan.row_offset[i])` so
  // `StaticBucketVerifyPlanner` reuses static-bucket verify graphs across arbitrary K churn!
  uint64_t row_set_sig = 0x54F10003ULL;
  t54_hash_mix(row_set_sig, M);
  t54_hash_mix(row_set_sig, static_cast<uint64_t>(state_.kv_quant_mode()));
  t54_hash_mix(row_set_sig, use_ple ? 1ULL : 0ULL);
  t54_hash_mix(row_set_sig, all_greedy ? 1ULL : 0ULL);
  t54_hash_mix(row_set_sig, state_.qsa_compact_scratch() ? 1ULL : 0ULL);
  t54_hash_mix(row_set_sig, use_dual_tier_moe ? 1ULL : 0ULL);
  t54_hash_mix(row_set_sig, use_screened_cand_download ? 1ULL : 0ULL);
  t54_hash_mix(row_set_sig, fast_plan.signature_bits());
  for (uint32_t i = 0u; i < M; ++i) {
    const GenerationRequest& req_i =
        (reqs[i].req != nullptr) ? *reqs[i].req : default_greedy_req;
    const bool wide_v = (req_i.top_k == 0u || req_i.top_k > xe::gemv::kTokenSelectMaxTopK);
    const bool dual_p = (req_i.min_p > 0.0f) || xe::gemv::token_select_dual_pivot_enabled();
    // CRIT-1 fix: unconditionally mix the QSA sparse-indexer regime bit (`> indexer_budget`) into
    // `row_set_sig` so short-context graphs recorded without `qsa_indexer_scores` NEVER replay
    // after crossing `indexer_budget` (2048), even when `can_replay_verify == true`!
    const bool req_mask_i =
        v19::qsa_verify_uses_indexer_mask(pos0[i], 1u + plan.draft_k[i], kpool, cfg.indexer_budget);
    t54_hash_mix(row_set_sig, slot_of[i]->base);
    t54_hash_mix(row_set_sig, reinterpret_cast<uintptr_t>(reqs[i].parked->dev));
    t54_hash_mix(row_set_sig, parked_gen_.generation(reqs[i].parked->dev));
    t54_hash_mix(row_set_sig, reinterpret_cast<uintptr_t>(seq_h_backbone_dev[i]));
    t54_hash_mix(row_set_sig, is_greedy_seq[i] ? 1ULL : 0ULL);
    t54_hash_mix(row_set_sig, wide_v ? 1ULL : 0ULL);
    t54_hash_mix(row_set_sig, dual_p ? 1ULL : 0ULL);
    t54_hash_mix(row_set_sig, (dn_tape_ready && dn_tape_shape_ok) ? 1ULL : 0ULL);
    t54_hash_mix(row_set_sig, req_mask_i ? 1ULL : 0ULL);
    t54_hash_mix(row_set_sig, static_cast<uint64_t>(seq_vis_ord[i] + 1));
    if (!can_replay_verify) {
      t54_hash_mix(row_set_sig, pos0[i]);
      if (use_ple) t54_hash_mix(row_set_sig, reqs[i].parked->engram_conv_pos);
    }
  }

  // Acquire static-bucket shape `(verify_T[0..M-1], verify_off[0..M-1], N_verify)` and cache slot.
  // Strictly gated on `use_v21` so `ARCJET_V21_BATCH_SPEC=0` preserves exact v1.9 verify caching.
  uint32_t verify_T[Qwen4MtpRunner::kMaxBatchRows] = {};
  uint32_t verify_off[Qwen4MtpRunner::kMaxBatchRows] = {};
  uint32_t N_verify = N_actual;
  CachedBatchedGraph* vg = nullptr;
  runtime::PreRecordedCmdList* verify_cl_ptr = &prefill_cl_;
  uint64_t verify_sig = row_set_sig;

  if (use_v21 && use_mutable_cache && can_replay_verify) {
    const auto bres = ext->verify_bucket_planner.acquire(
        row_set_sig, M, plan.draft_k.data(), safe_rem_arr, max_verify_rows);
    N_verify = bres.shape.bucket_rows;
    for (uint32_t i = 0u; i < M; ++i) {
      verify_T[i] = bres.shape.slot_T[i];
      verify_off[i] = bres.shape.row_offset[i];
      // CRIT-1 fix: mix the EXACT recorded QSA regime bit for `pos0[i] + verify_T[i]` (closing
      // the boundary gap where `actual_T <= budget` but padded `verify_T` crosses `budget`!).
      const bool verify_mask_i =
          v19::qsa_verify_uses_indexer_mask(pos0[i], verify_T[i], kpool, cfg.indexer_budget);
      t54_hash_mix(verify_sig, verify_T[i]);
      t54_hash_mix(verify_sig, verify_off[i]);
      t54_hash_mix(verify_sig, verify_mask_i ? 1ULL : 0ULL);
    }
    t54_hash_mix(verify_sig, N_verify);

    if (ext->verify_graphs.size() < v21::StaticBucketVerifyPlanner::kCapacity) {
      ext->verify_graphs.resize(v21::StaticBucketVerifyPlanner::kCapacity);
    }
    auto& slot_ptr = ext->verify_graphs[bres.cache_slot];
    if (!slot_ptr) slot_ptr = std::make_unique<CachedBatchedGraph>();
    if (!bres.hit || !slot_ptr->initialized || !slot_ptr->recorded || !slot_ptr->cl.is_mutable() ||
        slot_ptr->recorded_sig != verify_sig) {
      if (slot_ptr->initialized) {
        invalidate_cached_graph_entry(*slot_ptr);
      }
      auto ir = slot_ptr->cl.init(&ctx_, /*request_mutable=*/true);
      if (ir.ok()) {
        slot_ptr->key = BatchedGraphKey{verify_sig};
        slot_ptr->initialized = true;
        slot_ptr->recorded = false;
        slot_ptr->recorded_sig = 0ULL;
        vg = slot_ptr.get();
        verify_cl_ptr = &vg->cl;
      } else {
        ext->verify_bucket_planner.invalidate_slot(bres.cache_slot);
      }
    } else {
      vg = slot_ptr.get();
      verify_cl_ptr = &vg->cl;
    }
  } else {
    for (uint32_t i = 0u; i < M; ++i) {
      verify_T[i] = 1u + plan.draft_k[i];
      verify_off[i] = plan.row_offset[i];
      const bool verify_mask_i =
          v19::qsa_verify_uses_indexer_mask(pos0[i], verify_T[i], kpool, cfg.indexer_budget);
      t54_hash_mix(verify_sig, verify_T[i]);
      t54_hash_mix(verify_sig, verify_off[i]);
      t54_hash_mix(verify_sig, verify_mask_i ? 1ULL : 0ULL);
    }
    t54_hash_mix(verify_sig, N_verify);
    if (use_mutable_cache) {
      const BatchedGraphKey vkey{verify_sig};
      vg = acquire_cached_graph(ext->verify_graphs, ext->graph_clock, &ctx_, vkey);
      if (vg != nullptr) verify_cl_ptr = &vg->cl;
    }
  }

  // Populate real token rows `[verify_off[i] .. verify_off[i] + Ki]` and causal dummy padding rows
  // `[verify_off[i] + 1 + Ki .. verify_off[i] + verify_T[i] - 1]`. Dummy rows reuse `cur_token`
  // (always valid `< V`, never added to `s.history`, never verified, never committed!).
  for (uint32_t i = 0u; i < M; ++i) {
    ConversationSlot& s = *slot_of[i];
    const uint32_t off_i = verify_off[i];
    const uint32_t Ki = plan.draft_k[i];
    const uint32_t actual_T_i = 1u + Ki;
    const uint32_t slot_T_i = verify_T[i];
    s.history.resize(pos0[i]);
    s.history.push_back(reqs[i].cur_token);
    state_.token_ids_host()[off_i] = reqs[i].cur_token;
    for (uint32_t j = 0u; j < Ki; ++j) {
      s.history.push_back(drafts[i][j]);
      state_.token_ids_host()[off_i + 1u + j] = drafts[i][j];
    }
    for (uint32_t pad = actual_T_i; pad < slot_T_i; ++pad) {
      state_.token_ids_host()[off_i + pad] = reqs[i].cur_token;
    }
  }

  bool seq_used_dn_tape[Qwen4MtpRunner::kMaxBatchRows] = {};
  for (uint32_t i = 0u; i < M; ++i) {
    const uint32_t T_i = verify_T[i];
    if (state_.deltanet_state_bf16()) {
      seq_used_dn_tape[i] =
          dn_tape_ready &&
          xe::seq::deltanet_bf16_supported(T_i, cfg.deltanet_head_k_dim, cfg.deltanet_head_v_dim);
    } else {
      seq_used_dn_tape[i] =
          dn_tape_ready &&
          xe::seq::deltanet_recurrent_pingpong_supported(T_i, cfg.deltanet_head_k_dim,
                                                         cfg.deltanet_head_v_dim) &&
          xe::seq::deltanet_tape_supported(T_i, cfg.deltanet_head_k_dim, cfg.deltanet_head_v_dim);
    }
  }

  const uint32_t N_tot = N_verify;
  const uint32_t tl_k1 = std::min<uint32_t>(V, xe::gemv::kTwoLevelDefaultK1);
  const uint32_t tl_k2 = std::min<uint32_t>(
      V, std::min<uint32_t>(tl_k1, std::min<uint32_t>(xe::gemv::kTwoLevelMaxK2,
                                                      std::max<uint32_t>(1u, fast_plan.head_k2))));
  if (vg != nullptr) {
    const size_t dn_sz = static_cast<size_t>(M) * L;
    if (vg->patched_dn_conv_pos.size() != dn_sz) {
      vg->patched_dn_conv_pos.assign(dn_sz, 0u);
    }
    for (uint32_t i = 0u; i < M; ++i) {
      const GenerationRequest& req_i =
          (reqs[i].req != nullptr) ? *reqs[i].req : default_greedy_req;
      const uint32_t off_i = verify_off[i];
      const uint32_t T_i = verify_T[i];
      const uint32_t old_pools = pos0[i] / kpool;
      const uint32_t new_pools = (pos0[i] + T_i) / kpool;
      vg->patched_pos0[i] = pos0[i];
      vg->patched_first_pool[i] = old_pools;
      vg->patched_num_new_pools[i] = new_pools - old_pools;
      vg->patched_engram_conv_pos[i] = reqs[i].parked->engram_conv_pos;
      vg->patched_inv_temp_bits[i] =
          std::bit_cast<uint32_t>(req_i.temperature > 0.0f ? (1.0f / req_i.temperature) : 1.0f);
      vg->patched_top_p_bits[i] = std::bit_cast<uint32_t>(req_i.top_p);
      vg->patched_min_p_bits[i] = std::bit_cast<uint32_t>(req_i.min_p);
      vg->patched_top_k[i] = req_i.top_k;
      vg->patched_seed_lo[i] = static_cast<uint32_t>(reqs[i].parked->mtp.latched_seed64);
      vg->patched_seed_hi[i] = static_cast<uint32_t>(reqs[i].parked->mtp.latched_seed64 >> 32u);
      for (uint32_t row_r = 0u; row_r < T_i; ++row_r) {
        vg->patched_sample_pos[off_i + row_r] = pos0[i] + row_r;
      }
      for (uint32_t l = 0u; l < L; ++l) {
        vg->patched_dn_conv_pos[static_cast<size_t>(i) * L + l] = reqs[i].parked->dn_conv_pos[l];
      }
    }
  }
  if (batch_vis_count > 0u) {
    for (uint32_t i = 0u; i < M; ++i) {
      if (seq_vis_ord[i] < 0) continue;
      const uint32_t off_i = verify_off[i];
      const uint32_t T_i = verify_T[i];
      uint32_t* pool_buf = state_.batch_vision_pool_pos3(static_cast<uint32_t>(seq_vis_ord[i]));
      vision::fill_rope_pos3(slot_of[i]->rope, pos0[i], T_i,
                             state_.batch_vision_pos3() + 3u * off_i);
      vision::write_pool_pos3(slot_of[i]->rope, pos0[i] / kpool, (pos0[i] + T_i) / kpool, kpool,
                              pool_buf);
    }
  }

  runtime::PreRecordedCmdList& verify_cl = *verify_cl_ptr;
  bool replay_verify =
      (vg != nullptr && vg->recorded && vg->cl.is_mutable() && vg->recorded_sig == verify_sig);
  bool forced_record = false;
  if (replay_verify && batched_spec_trace_level() == 2) {
    static uint32_t replayable = 0u;
    if ((++replayable & 1u) != 0u) {
      vg->cl.shutdown();
      vg->recorded = false;
      auto ir = vg->cl.init(&ctx_, /*request_mutable=*/true);
      if (!ir.ok()) {
        invalidate_cached_graph_entry(*vg);
        return ir;
      }
      replay_verify = false;
      forced_record = true;
    }
  }

  Result<void> r = Result<void>::Ok();
  if (replay_verify) {
    r = vg->cl.commit_mutable_updates();
    if (!r.ok()) return r;
    ++slot_stats_.batched_verify_replays;
  } else {
  ++slot_stats_.batched_verify_rebuilds;
  if (vg != nullptr) {
    // Record baked parked dev pointers BEFORE reset/record so even a mid-record failure gets
    // scrubbed by `free_parked(p)` before `zeMemFree(p.dev)`!
    vg->baked_parked_count = M;
    for (uint32_t i = 0u; i < M; ++i) {
      vg->baked_parked_devs[i] = reqs[i].parked->dev;
    }
  } else if (verify_cl_ptr == &prefill_cl_) {
    prefill_cl_has_parked_dev_ = true;
  }
  if (!verify_cl.is_initialized()) {
    r = verify_cl.init(&ctx_, /*request_mutable=*/false);
    if (!r.ok()) return r;
  }
  r = verify_cl.reset();
  if (!r.ok()) return r;
  xe::XeExecContext v_exec{};
  v_exec.ctx = &ctx_;
  v_exec.modules = &modules_;
  v_exec.cmd_list = verify_cl.raw_cmd_list();
  v_exec.auto_barrier = true;
  xe::XeExecContext v_exec_nb = v_exec;
  v_exec_nb.auto_barrier = false;

  const auto& v_dispatch_opts = mtp_runner_.verify_dispatch_options();
  auto verify_lin = [&](const xe::XeExecContext& ex,
                        const xe::QuantMatrixView& W,
                        const float* x_dev,
                        float* y_dev,
                        uint32_t rows_m,
                        bool is_router = false) -> Result<void> {
    if (!fast_plan.use_fast_linear) {
      if (is_router) {
        return xe::mtp::dispatch_verify_linear(ex, W, x_dev, y_dev, rows_m, /*is_router=*/true,
                                               v_dispatch_opts);
      }
      return xe::gemm::matmul_f32(ex, W, x_dev, y_dev, rows_m);
    }
    const xe::mtp::VerifyLinearRoute route =
        xe::mtp::plan_verify_linear_route(W, rows_m, is_router, v_dispatch_opts);
    // GemmWorkspace::a_buf / a_scale is shared singleton scratch across matmul_f32 calls, so
    // ALWAYS force auto_barrier = true on kGemmPrefill even when caller passed v_exec_nb!
    xe::XeExecContext ex_eff = ex;
    if (route == xe::mtp::VerifyLinearRoute::kGemmPrefill) {
      ex_eff.auto_barrier = true;
    }
    return xe::mtp::dispatch_verify_linear(ex_eff, W, x_dev, y_dev, rows_m, is_router,
                                           v_dispatch_opts);
  };

  r = verify_cl.append_memcpy(state_.token_ids_dev, state_.token_ids_host(),
                              static_cast<size_t>(N_tot) * sizeof(uint32_t));
  if (!r.ok()) return r;
  r = verify_cl.append_barrier();
  if (!r.ok()) return r;

  r = xe::gemv::embed_lookup_f32(v_exec, weights_.tok_embd(), state_.token_ids_dev, N_tot,
                                 state_.tok_emb_dev);
  if (!r.ok()) return r;
  r = xe::seq::hc_init(v_exec, state_.tok_emb_dev, state_.res_hc_dev, N_tot, HC, D);
  if (!r.ok()) return r;

  bool prev_fused_next_norm = false;
  for (uint32_t l = 0u; l < L; ++l) {
    const auto& lw = weights_.layers()[l];

    if (use_ple && l == cfg.ple_layer_id) {
      r = verify_cl.append_wait_event(prefill_engram_event_);
      if (!r.ok()) return r;
      r = verify_cl.append_memcpy(state_.ple_emb_dev, state_.engram_emb_host(),
                                  static_cast<size_t>(N_tot) * ple_dim * sizeof(float));
      if (!r.ok()) return r;
      r = verify_cl.append_barrier();
      if (!r.ok()) return r;

      const auto& pw = weights_.ple();
      if (fast_plan.use_fast_linear) {
        r = verify_lin(v_exec_nb, pw.w_key, state_.ple_emb_dev, state_.ple_key_dev, N_tot);
        if (!r.ok()) return r;
        r = verify_lin(v_exec_nb, pw.w_value, state_.ple_emb_dev, state_.ple_val_dev, N_tot);
        if (!r.ok()) return r;
        r = verify_cl.append_barrier();
        if (!r.ok()) return r;
      } else {
        r = xe::gemm::matmul_f32(v_exec, pw.w_key, state_.ple_emb_dev, state_.ple_key_dev, N_tot);
        if (!r.ok()) return r;
        r = xe::gemm::matmul_f32(v_exec, pw.w_value, state_.ple_emb_dev, state_.ple_val_dev, N_tot);
        if (!r.ok()) return r;
      }

      for (uint32_t i = 0u; i < M; ++i) {
        const uint32_t off_i = verify_off[i];
        const uint32_t T_i = verify_T[i];
        r = verify_cl.append_memcpy(batch_spec_.tmp_ple_conv_dev,
                                    row_rec(i, state_.engram_conv_state()),
                                    static_cast<size_t>(ple_hist) * FLAT * sizeof(float));
        if (!r.ok()) return r;
        r = verify_cl.append_barrier();
        if (!r.ok()) return r;

        xe::XeMutableU32Patcher engram_patcher{};
        const xe::XeMutableU32Patcher* engram_p = nullptr;
        if (vg != nullptr && vg->cl.is_mutable()) {
          engram_patcher.user = &vg->cl;
          engram_patcher.next_cmd_id = t54_patcher_next_cmd_id;
          engram_patcher.register_u32 = t54_patcher_register_u32;
          engram_patcher.value_ptr = &vg->patched_engram_conv_pos[i];
          engram_p = &engram_patcher;
        }
        r = xe::seq::engram_gate_and_dilated_conv1d(
            v_exec, state_.res_hc_dev + static_cast<size_t>(off_i) * FLAT,
            state_.ple_key_dev + static_cast<size_t>(off_i) * FLAT,
            state_.ple_val_dev + static_cast<size_t>(off_i) * D, pw.w_norm_key, pw.w_norm_query,
            pw.w_norm_conv, pw.w_conv, batch_spec_.tmp_ple_conv_dev,
            reqs[i].parked->engram_conv_pos, state_.ple_scratch_dev, nullptr, nullptr, nullptr, T_i,
            HC, D, Qwen4Config::ple_conv_kernel_size, Qwen4Config::ple_dilation, cfg.rms_norm_eps,
            engram_p);
        if (!r.ok()) return r;

        r = verify_cl.append_memcpy(
            batch_spec_.saved_ple_normed_dev + static_cast<size_t>(off_i) * FLAT,
            state_.ple_scratch_dev, static_cast<size_t>(T_i) * FLAT * sizeof(float));
        if (!r.ok()) return r;
        r = verify_cl.append_barrier();
        if (!r.ok()) return r;
      }
      prev_fused_next_norm = false;
    }

    if (fast_plan.use_fast_linear) {
      r = mtp_runner_.record_hc_mix_small_m(
          verify_cl, v_exec_nb, lw.hc_attn, state_.res_hc_dev, N_tot, /*with_inject=*/true,
          /*skip_norm=*/prev_fused_next_norm, /*use_xmx_wide=*/false, &v_dispatch_opts);
    } else {
      r = run_batch_hc_mix(v_exec, lw.hc_attn, state_.res_hc_dev, N_tot, /*with_inject=*/true);
    }
    if (!r.ok()) return r;
    prev_fused_next_norm = false;

    if (!lw.is_qsa) {
      const auto& dn = lw.deltanet;
      auto& dns = state_.deltanet_states()[l];
      if (!dn.fused_ba) {
        return Result<void>::Err(ErrorCode::UNSUPPORTED, "split ssm_beta/ssm_alpha not wired");
      }
      float* dn_qkv_buf = fast_plan.eliminate_redundant_dn_copies
                              ? batch_spec_.saved_dn_qkv_dev[l]
                              : state_.dn_qkvz_dev;
      float* dn_k_buf = fast_plan.eliminate_redundant_dn_copies
                            ? batch_spec_.saved_dn_k_dev[l]
                            : state_.dn_k_dev;
      float* dn_v_buf = fast_plan.eliminate_redundant_dn_copies
                            ? batch_spec_.saved_dn_v_dev[l]
                            : state_.dn_v_dev;
      float* dn_gd_buf = fast_plan.eliminate_redundant_dn_copies
                             ? batch_spec_.saved_dn_gd_dev[l]
                             : state_.dn_gd_dev;
      float* dn_beta_buf = fast_plan.eliminate_redundant_dn_copies
                               ? batch_spec_.saved_dn_beta_dev[l]
                               : state_.dn_beta_dev;

      uint32_t qkv_stride = dn_cch;
      const float* z_ptr = dn_qkv_buf;
      uint32_t z_off = dn_cch;
      uint32_t z_stride = dn_cch + dn_vdim;

      if (dn.fused_qkvz) {
        qkv_stride = dn_cch + dn_vdim;
        z_ptr = dn_qkv_buf;
        z_off = dn_cch;
        z_stride = qkv_stride;
        if (fast_plan.use_fast_linear) {
          r = verify_lin(v_exec_nb, dn.w_qkvz, state_.mixed_dev, dn_qkv_buf, N_tot);
          if (!r.ok()) return r;
          r = verify_lin(v_exec_nb, dn.w_beta_alpha, state_.mixed_dev, state_.dn_ba_dev, N_tot);
          if (!r.ok()) return r;
          r = verify_cl.append_barrier();
          if (!r.ok()) return r;
        } else {
          r = xe::gemm::matmul_f32(v_exec, dn.w_qkvz, state_.mixed_dev, dn_qkv_buf, N_tot);
          if (!r.ok()) return r;
          r = xe::gemm::matmul_f32(v_exec, dn.w_beta_alpha, state_.mixed_dev, state_.dn_ba_dev,
                                   N_tot);
          if (!r.ok()) return r;
        }
      } else {
        float* z_dst = fast_plan.eliminate_redundant_dn_copies
                           ? state_.dn_qkvz_dev
                           : (state_.dn_qkvz_dev + static_cast<size_t>(N_tot) * dn_cch);
        qkv_stride = dn_cch;
        z_ptr = z_dst;
        z_off = 0u;
        z_stride = dn_vdim;
        if (fast_plan.use_fast_linear) {
          r = verify_lin(v_exec_nb, dn.w_qkv, state_.mixed_dev, dn_qkv_buf, N_tot);
          if (!r.ok()) return r;
          r = verify_lin(v_exec_nb, dn.w_z, state_.mixed_dev, z_dst, N_tot);
          if (!r.ok()) return r;
          r = verify_lin(v_exec_nb, dn.w_beta_alpha, state_.mixed_dev, state_.dn_ba_dev, N_tot);
          if (!r.ok()) return r;
          r = verify_cl.append_barrier();
          if (!r.ok()) return r;
        } else {
          r = xe::gemm::matmul_f32(v_exec, dn.w_qkv, state_.mixed_dev, dn_qkv_buf, N_tot);
          if (!r.ok()) return r;
          r = xe::gemm::matmul_f32(v_exec, dn.w_z, state_.mixed_dev, z_dst, N_tot);
          if (!r.ok()) return r;
          r = xe::gemm::matmul_f32(v_exec, dn.w_beta_alpha, state_.mixed_dev, state_.dn_ba_dev,
                                   N_tot);
          if (!r.ok()) return r;
        }
      }

      if (!fast_plan.eliminate_redundant_dn_copies) {
        r = verify_cl.append_memcpy(batch_spec_.saved_dn_qkv_dev[l], state_.dn_qkvz_dev,
                                    static_cast<size_t>(N_tot) * qkv_stride * sizeof(float));
        if (!r.ok()) return r;
        r = verify_cl.append_barrier();
        if (!r.ok()) return r;
      }

      // Overlaps cleanly with `i = 0` `tmp_dn_conv_dev` memcpy + barrier right below (`M >= 2`).
      r = xe::seq::deltanet_prep_gates(fast_plan.use_fast_linear ? v_exec_nb : v_exec,
                                       state_.dn_ba_dev, dn.dt_bias, dn.ssm_a, dn_gd_buf,
                                       dn_beta_buf, nullptr, N_tot, nvh, 0u, nvh, 2u * nvh);
      if (!r.ok()) return r;

      for (uint32_t i = 0u; i < M; ++i) {
        const uint32_t off_i = verify_off[i];
        const uint32_t T_i = verify_T[i];
        r = verify_cl.append_memcpy(batch_spec_.tmp_dn_conv_dev, row_rec(i, dns.conv_state),
                                    3ULL * dn_cch * sizeof(float));
        if (!r.ok()) return r;
        r = verify_cl.append_barrier();
        if (!r.ok()) return r;

        uint64_t conv_cid = 0ULL;
        const bool reg_conv_mut = (vg != nullptr && vg->cl.is_mutable());
        if (reg_conv_mut) {
          auto cid = vg->cl.next_mutable_command_id();
          if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
          conv_cid = cid.value();
        }
        r = xe::seq::causal_conv1d_silu(
            v_exec, dn_qkv_buf + static_cast<size_t>(off_i) * qkv_stride, qkv_stride,
            dn.w_conv, nullptr, state_.dn_conv_silu_dev + static_cast<size_t>(off_i) * dn_cch,
            batch_spec_.tmp_dn_conv_dev, reqs[i].parked->dn_conv_pos[l], T_i, dn_cch, 4u);
        if (!r.ok()) return r;
        if (reg_conv_mut) {
          r = vg->cl.register_mutable_u32_arg(
              conv_cid, 6u, &vg->patched_dn_conv_pos[static_cast<size_t>(i) * L + l]);
          if (!r.ok()) return r;
        }
      }

      r = xe::seq::deltanet_split_l2_norm(v_exec, state_.dn_conv_silu_dev, state_.dn_q_dev,
                                          dn_k_buf, dn_v_buf, N_tot, cfg.deltanet_num_k_heads,
                                          cfg.deltanet_head_k_dim, nvh, cfg.deltanet_head_v_dim,
                                          cfg.rms_norm_eps);
      if (!r.ok()) return r;

      if (!fast_plan.eliminate_redundant_dn_copies) {
        r = verify_cl.append_memcpy(batch_spec_.saved_dn_k_dev[l], state_.dn_k_dev,
                                    static_cast<size_t>(N_tot) * dn_kdim * sizeof(float));
        if (!r.ok()) return r;
        r = verify_cl.append_memcpy(batch_spec_.saved_dn_v_dev[l], state_.dn_v_dev,
                                    static_cast<size_t>(N_tot) * dn_vdim * sizeof(float));
        if (!r.ok()) return r;
        r = verify_cl.append_memcpy(batch_spec_.saved_dn_gd_dev[l], state_.dn_gd_dev,
                                    static_cast<size_t>(N_tot) * nvh * sizeof(float));
        if (!r.ok()) return r;
        r = verify_cl.append_memcpy(batch_spec_.saved_dn_beta_dev[l], state_.dn_beta_dev,
                                    static_cast<size_t>(N_tot) * nvh * sizeof(float));
        if (!r.ok()) return r;
        r = verify_cl.append_barrier();
        if (!r.ok()) return r;
      }

      // Sequential-in-L3 read-only DeltaNet ping-pong + 1-pass delta tape recording:
      // only ONE 2.0 MiB `S` matrix sits in 8 MiB GPU L3 at a time, and `seqs[i]->dev`
      // `S_pre[i, l]` stays 100% untouched until post-verify 1-pass `deltanet_tape_rewind`!
      for (uint32_t i = 0u; i < M; ++i) {
        const uint32_t off_i = verify_off[i];
        const uint32_t T_i = verify_T[i];
        if (state_.deltanet_state_bf16()) {
          uint16_t* s_pre_bf16 = row_rec_u16(i, dns.ssm_state_bf16);
          if (xe::seq::deltanet_bf16_supported(T_i, cfg.deltanet_head_k_dim,
                                               cfg.deltanet_head_v_dim)) {
            float* td_i = seq_used_dn_tape[i]
                              ? (ext->tape_delta_dev[l] + static_cast<size_t>(off_i) * dn_vdim)
                              : nullptr;
            float* tc_i = seq_used_dn_tape[i]
                              ? (ext->tape_decay_dev[l] + static_cast<size_t>(off_i) * nvh)
                              : nullptr;
            r = xe::seq::deltanet_bf16_verify_pingpong(
                v_exec, state_.dn_q_dev + static_cast<size_t>(off_i) * dn_kdim,
                dn_k_buf + static_cast<size_t>(off_i) * dn_kdim,
                dn_v_buf + static_cast<size_t>(off_i) * dn_vdim,
                dn_gd_buf + static_cast<size_t>(off_i) * nvh,
                dn_beta_buf + static_cast<size_t>(off_i) * nvh, s_pre_bf16,
                reinterpret_cast<uint16_t*>(batch_spec_.tmp_ssm_dev), /*swap=*/0u,
                state_.dn_o_dev + static_cast<size_t>(off_i) * dn_vdim, T_i,
                cfg.deltanet_num_k_heads, cfg.deltanet_head_k_dim, nvh, cfg.deltanet_head_v_dim,
                td_i, tc_i, seq_used_dn_tape[i] ? T_i : 0u);
            if (!r.ok()) return r;
          } else {
            const uint32_t ssm_elems = nvh * cfg.deltanet_head_k_dim * cfg.deltanet_head_v_dim;
            r = xe::seq::deltanet_bf16_convert_to_f32(v_exec, s_pre_bf16, batch_spec_.tmp_ssm_dev,
                                                      ssm_elems);
            if (!r.ok()) return r;
            r = xe::seq::deltanet_recurrent(
                v_exec, state_.dn_q_dev + static_cast<size_t>(off_i) * dn_kdim,
                dn_k_buf + static_cast<size_t>(off_i) * dn_kdim,
                dn_v_buf + static_cast<size_t>(off_i) * dn_vdim,
                dn_gd_buf + static_cast<size_t>(off_i) * nvh,
                dn_beta_buf + static_cast<size_t>(off_i) * nvh, batch_spec_.tmp_ssm_dev,
                state_.dn_o_dev + static_cast<size_t>(off_i) * dn_vdim, T_i,
                cfg.deltanet_num_k_heads, cfg.deltanet_head_k_dim, nvh, cfg.deltanet_head_v_dim,
                /*allow_chunkwise=*/false);
            if (!r.ok()) return r;
          }
          continue;
        }
        float* s_pre_i = row_rec(i, dns.ssm_state);
        if (xe::seq::deltanet_recurrent_pingpong_supported(T_i, cfg.deltanet_head_k_dim,
                                                           cfg.deltanet_head_v_dim)) {
          float* td_i = seq_used_dn_tape[i]
                            ? (ext->tape_delta_dev[l] + static_cast<size_t>(off_i) * dn_vdim)
                            : nullptr;
          float* tc_i = seq_used_dn_tape[i]
                            ? (ext->tape_decay_dev[l] + static_cast<size_t>(off_i) * nvh)
                            : nullptr;
          r = xe::seq::deltanet_recurrent_pingpong(
              v_exec, state_.dn_q_dev + static_cast<size_t>(off_i) * dn_kdim,
              dn_k_buf + static_cast<size_t>(off_i) * dn_kdim,
              dn_v_buf + static_cast<size_t>(off_i) * dn_vdim,
              dn_gd_buf + static_cast<size_t>(off_i) * nvh,
              dn_beta_buf + static_cast<size_t>(off_i) * nvh, s_pre_i,
              batch_spec_.tmp_ssm_dev, /*swap=*/0u,
              state_.dn_o_dev + static_cast<size_t>(off_i) * dn_vdim, T_i,
              cfg.deltanet_num_k_heads, cfg.deltanet_head_k_dim, nvh, cfg.deltanet_head_v_dim,
              td_i, tc_i, seq_used_dn_tape[i] ? T_i : 0u);
          if (!r.ok()) return r;
        } else {
          r = verify_cl.append_memcpy(batch_spec_.tmp_ssm_dev, s_pre_i,
                                      static_cast<size_t>(ssm_bytes));
          if (!r.ok()) return r;
          r = verify_cl.append_barrier();
          if (!r.ok()) return r;
          r = xe::seq::deltanet_recurrent(
              v_exec, state_.dn_q_dev + static_cast<size_t>(off_i) * dn_kdim,
              dn_k_buf + static_cast<size_t>(off_i) * dn_kdim,
              dn_v_buf + static_cast<size_t>(off_i) * dn_vdim,
              dn_gd_buf + static_cast<size_t>(off_i) * nvh,
              dn_beta_buf + static_cast<size_t>(off_i) * nvh, batch_spec_.tmp_ssm_dev,
              state_.dn_o_dev + static_cast<size_t>(off_i) * dn_vdim, T_i,
              cfg.deltanet_num_k_heads, cfg.deltanet_head_k_dim, nvh, cfg.deltanet_head_v_dim,
              /*allow_chunkwise=*/false);
          if (!r.ok()) return r;
        }
      }

      r = xe::seq::deltanet_norm_gated(v_exec, state_.dn_o_dev, dn.ssm_norm, z_ptr, z_off, z_stride,
                                       state_.dn_onorm_dev, N_tot, nvh, cfg.deltanet_head_v_dim,
                                       cfg.rms_norm_eps, deltanet_sigmoid_gate_,
                                       dn.ssm_norm_untied);
      if (!r.ok()) return r;
      r = verify_lin(v_exec, dn.w_out, state_.dn_onorm_dev, state_.y_sub_dev, N_tot);
      if (!r.ok()) return r;
    } else {
      const auto& q = lw.qsa;
      if (fast_plan.use_fast_linear) {
        r = verify_lin(v_exec_nb, q.wq, state_.mixed_dev, state_.qsa_qg_raw_dev, N_tot);
        if (!r.ok()) return r;
        r = verify_lin(v_exec_nb, q.wk, state_.mixed_dev, state_.qsa_k_raw_dev, N_tot);
        if (!r.ok()) return r;
        r = verify_lin(v_exec_nb, q.wv, state_.mixed_dev, state_.qsa_v_raw_dev, N_tot);
        if (!r.ok()) return r;
        r = verify_lin(v_exec_nb, q.idx_q_proj, state_.mixed_dev, state_.qsa_idx_q_raw_dev, N_tot);
        if (!r.ok()) return r;
        r = verify_lin(v_exec_nb, q.idx_k_proj, state_.mixed_dev, state_.qsa_idx_k_raw_dev, N_tot);
        if (!r.ok()) return r;
        r = verify_cl.append_barrier();
        if (!r.ok()) return r;
      } else {
        r = xe::gemm::matmul_f32(v_exec, q.wq, state_.mixed_dev, state_.qsa_qg_raw_dev, N_tot);
        if (!r.ok()) return r;
        r = xe::gemm::matmul_f32(v_exec, q.wk, state_.mixed_dev, state_.qsa_k_raw_dev, N_tot);
        if (!r.ok()) return r;
        r = xe::gemm::matmul_f32(v_exec, q.wv, state_.mixed_dev, state_.qsa_v_raw_dev, N_tot);
        if (!r.ok()) return r;
        r = xe::gemm::matmul_f32(v_exec, q.idx_q_proj, state_.mixed_dev, state_.qsa_idx_q_raw_dev,
                                 N_tot);
        if (!r.ok()) return r;
        r = xe::gemm::matmul_f32(v_exec, q.idx_k_proj, state_.mixed_dev, state_.qsa_idx_k_raw_dev,
                                 N_tot);
        if (!r.ok()) return r;
      }

      for (uint32_t i = 0u; i < M; ++i) {
        const uint32_t off_i = verify_off[i];
        const uint32_t T_i = verify_T[i];
        const QsaLayerState qv = state_.qsa_view_at(l, slot_of[i]->base);
        const bool mrope_i = (seq_vis_ord[i] >= 0);
        const uint32_t* pos3_i = mrope_i ? (state_.batch_vision_pos3() + 3u * off_i) : nullptr;
        const uint32_t* pool_pos3_i =
            mrope_i ? state_.batch_vision_pool_pos3(static_cast<uint32_t>(seq_vis_ord[i]))
                    : nullptr;
        r = run_qsa_slice(v_exec, q, qv, off_i, pos0[i], T_i,
                          (vg != nullptr && vg->cl.is_mutable()) ? &vg->cl : nullptr,
                          (vg != nullptr) ? &vg->patched_pos0[i] : nullptr,
                          (vg != nullptr) ? &vg->patched_first_pool[i] : nullptr,
                          (vg != nullptr) ? &vg->patched_num_new_pools[i] : nullptr,
                          pos3_i, pool_pos3_i);
        if (!r.ok()) return r;
      }

      r = verify_lin(v_exec, q.wo, state_.qsa_attn_gated_dev, state_.y_sub_dev, N_tot);
      if (!r.ok()) return r;
    }

    if (fast_plan.use_fused_hc_norm) {
      r = mtp_runner_.append_hc_combine_rms_norm_f4(
          v_exec_nb, state_.res_hc_dev, state_.y_sub_dev, state_.inject_dev, lw.hc_ffn.w_norm,
          state_.x_norm_dev, N_tot, HC, D, cfg.rms_norm_eps);
      if (!r.ok()) return r;
      r = verify_cl.append_barrier();
      if (!r.ok()) return r;
      r = mtp_runner_.record_hc_mix_small_m(
          verify_cl, v_exec_nb, lw.hc_ffn, state_.res_hc_dev, N_tot, /*with_inject=*/true,
          /*skip_norm=*/true, /*use_xmx_wide=*/false, &v_dispatch_opts);
      if (!r.ok()) return r;
    } else if (fast_plan.use_fast_linear) {
      r = xe::seq::hc_combine(v_exec, state_.res_hc_dev, state_.y_sub_dev, state_.inject_dev, N_tot,
                              HC, D);
      if (!r.ok()) return r;
      r = mtp_runner_.record_hc_mix_small_m(
          verify_cl, v_exec_nb, lw.hc_ffn, state_.res_hc_dev, N_tot, /*with_inject=*/true,
          /*skip_norm=*/false, /*use_xmx_wide=*/false, &v_dispatch_opts);
      if (!r.ok()) return r;
    } else {
      r = xe::seq::hc_combine(v_exec, state_.res_hc_dev, state_.y_sub_dev, state_.inject_dev, N_tot,
                              HC, D);
      if (!r.ok()) return r;
      r = run_batch_hc_mix(v_exec, lw.hc_ffn, state_.res_hc_dev, N_tot, /*with_inject=*/true);
      if (!r.ok()) return r;
    }

    const auto& moe = lw.moe;
    if (fast_plan.use_fast_linear && use_dual_tier_moe) {
      // Overlap router + shared-expert gate/up (disjoint outputs; `moe_swiglu_expert_union_dual_tier`
      // uses `eu_scratch_`, NEVER `state_.moe_gate_dev`/`moe_up_dev`/`moe_out_dev`, matching `record_batched_graph`).
      r = verify_lin(v_exec_nb, moe.w_router, state_.mixed_dev, state_.moe_router_logits_dev, N_tot,
                     /*is_router=*/true);
      if (!r.ok()) return r;
      r = verify_lin(v_exec_nb, moe.w_sh_gate, state_.mixed_dev, state_.moe_gate_dev, N_tot);
      if (!r.ok()) return r;
      r = verify_lin(v_exec_nb, moe.w_sh_up, state_.mixed_dev, state_.moe_up_dev, N_tot);
      if (!r.ok()) return r;
      r = verify_cl.append_barrier();
      if (!r.ok()) return r;

      r = xe::seq::moe_router_topk_softmax(v_exec_nb, state_.moe_router_logits_dev,
                                           state_.moe_expert_ids_dev, state_.moe_expert_weights_dev,
                                           N_tot, cfg.num_experts, cfg.num_experts_per_tok);
      if (!r.ok()) return r;
      r = xe::seq::swiglu_mul(v_exec_nb, state_.moe_gate_dev, state_.moe_up_dev,
                              state_.moe_gate_dev, N_tot * cfg.shared_expert_intermediate_size);
      if (!r.ok()) return r;
      r = verify_cl.append_barrier();
      if (!r.ok()) return r;

      r = xe::mtp::moe_swiglu_expert_union_dual_tier(
          v_exec_nb, moe.w_exp_gate, moe.w_exp_up, moe.w_exp_down, state_.moe_expert_ids_dev,
          state_.moe_expert_weights_dev, N_tot, cfg.num_experts_per_tok, cfg.num_experts,
          state_.mixed_dev, mtp_runner_.expert_union_scratch(), state_.y_sub_dev,
          /*max_unique_experts=*/0u);
      if (!r.ok()) return r;
      r = verify_lin(v_exec_nb, moe.w_sh_down, state_.moe_gate_dev, state_.moe_out_dev, N_tot);
      if (!r.ok()) return r;
      r = verify_cl.append_barrier();
      if (!r.ok()) return r;

      r = xe::seq::shared_expert_gate_add(v_exec, state_.mixed_dev, moe.w_sh_gate_scalar,
                                          state_.moe_out_dev, state_.y_sub_dev, N_tot, D);
      if (!r.ok()) return r;
    } else {
      r = verify_lin(v_exec, moe.w_router, state_.mixed_dev, state_.moe_router_logits_dev, N_tot,
                     /*is_router=*/true);
      if (!r.ok()) return r;
      r = xe::seq::moe_router_topk_softmax(v_exec, state_.moe_router_logits_dev,
                                           state_.moe_expert_ids_dev, state_.moe_expert_weights_dev,
                                           N_tot, cfg.num_experts, cfg.num_experts_per_tok);
      if (!r.ok()) return r;
      if (use_dual_tier_moe) {
        r = xe::mtp::moe_swiglu_expert_union_dual_tier(
            v_exec, moe.w_exp_gate, moe.w_exp_up, moe.w_exp_down, state_.moe_expert_ids_dev,
            state_.moe_expert_weights_dev, N_tot, cfg.num_experts_per_tok, cfg.num_experts,
            state_.mixed_dev, mtp_runner_.expert_union_scratch(), state_.y_sub_dev,
            /*max_unique_experts=*/0u);
      } else {
        r = xe::gemm::moe_swiglu_prefill(v_exec, moe.w_exp_gate, moe.w_exp_up, moe.w_exp_down,
                                         state_.moe_expert_ids_dev, state_.moe_expert_weights_dev,
                                         N_tot, cfg.num_experts_per_tok, state_.mixed_dev,
                                         state_.moe_gate_dev, state_.moe_up_dev, state_.moe_out_dev,
                                         state_.y_sub_dev);
      }
      if (!r.ok()) return r;

      r = verify_lin(v_exec, moe.w_sh_gate, state_.mixed_dev, state_.moe_gate_dev, N_tot);
      if (!r.ok()) return r;
      r = verify_lin(v_exec, moe.w_sh_up, state_.mixed_dev, state_.moe_up_dev, N_tot);
      if (!r.ok()) return r;
      r = xe::seq::swiglu_mul(v_exec, state_.moe_gate_dev, state_.moe_up_dev, state_.moe_gate_dev,
                              N_tot * cfg.shared_expert_intermediate_size);
      if (!r.ok()) return r;
      r = verify_lin(v_exec, moe.w_sh_down, state_.moe_gate_dev, state_.moe_out_dev, N_tot);
      if (!r.ok()) return r;
      r = xe::seq::shared_expert_gate_add(v_exec, state_.mixed_dev, moe.w_sh_gate_scalar,
                                          state_.moe_out_dev, state_.y_sub_dev, N_tot, D);
      if (!r.ok()) return r;
    }

    const bool fuse_post_ffn_norm =
        fast_plan.use_fused_hc_norm && !(use_ple && (l + 1u) == cfg.ple_layer_id);
    if (fuse_post_ffn_norm) {
      const float* next_w_norm =
          (l + 1u < L) ? weights_.layers()[l + 1u].hc_attn.w_norm : weights_.hc_head().w_norm;
      r = mtp_runner_.append_hc_combine_rms_norm_f4(
          v_exec_nb, state_.res_hc_dev, state_.y_sub_dev, state_.inject_dev, next_w_norm,
          state_.x_norm_dev, N_tot, HC, D, cfg.rms_norm_eps);
      if (!r.ok()) return r;
      r = verify_cl.append_barrier();
      if (!r.ok()) return r;
      prev_fused_next_norm = true;
    } else {
      r = xe::seq::hc_combine(v_exec, state_.res_hc_dev, state_.y_sub_dev, state_.inject_dev, N_tot,
                              HC, D);
      if (!r.ok()) return r;
      prev_fused_next_norm = false;
    }
  }

  const uint64_t save_res_bytes = static_cast<uint64_t>(N_tot) * FLAT * sizeof(float);
  if (fast_plan.use_fast_linear && ((save_res_bytes & 15ULL) == 0ULL)) {
    r = xe::mtp::copy_f4(v_exec_nb, batch_spec_.saved_res_hc_final_dev, state_.res_hc_dev,
                         save_res_bytes);
    if (!r.ok()) return r;
  } else {
    r = verify_cl.append_memcpy(batch_spec_.saved_res_hc_final_dev, state_.res_hc_dev,
                                static_cast<size_t>(save_res_bytes));
    if (!r.ok()) return r;
    r = verify_cl.append_barrier();
    if (!r.ok()) return r;
  }

  if (fast_plan.use_fast_linear) {
    r = mtp_runner_.record_hc_mix_small_m(
        verify_cl, v_exec_nb, weights_.hc_head(), state_.res_hc_dev, N_tot, /*with_inject=*/false,
        /*skip_norm=*/prev_fused_next_norm, /*use_xmx_wide=*/false, &v_dispatch_opts);
  } else {
    r = run_batch_hc_mix(v_exec, weights_.hc_head(), state_.res_hc_dev, N_tot,
                         /*with_inject=*/false);
  }
  if (!r.ok()) return r;

  // Helper for on-device position-keyed Philox sampling of one non-greedy sequence `i`.
  auto append_sampled_seq_select = [&](uint32_t i) -> Result<void> {
    const uint32_t off_i = verify_off[i];
    const uint32_t T_i = verify_T[i];
    const GenerationRequest& req_i =
        (reqs[i].req != nullptr) ? *reqs[i].req : default_greedy_req;
    ParkedSequence* p = reqs[i].parked;
    const uint32_t seed_lo = static_cast<uint32_t>(p->mtp.latched_seed64);
    const uint32_t seed_hi = static_cast<uint32_t>(p->mtp.latched_seed64 >> 32u);
    const bool wide_vocab =
        (req_i.top_k == 0u || req_i.top_k > xe::gemv::kTokenSelectMaxTopK);
    const bool use_dual_pivot =
        (req_i.min_p > 0.0f) || xe::gemv::token_select_dual_pivot_enabled();
    for (uint32_t row_r = 0u; row_r < T_i; ++row_r) {
      xe::gemv::TokenSelectMutablePatcher vp{};
      const xe::gemv::TokenSelectMutablePatcher* vp_ptr = nullptr;
      if (vg != nullptr && vg->cl.is_mutable()) {
        vp.user = &vg->cl;
        vp.next_cmd_id = t54_patcher_next_cmd_id;
        vp.register_u32 = t54_patcher_register_u32;
        vp.inv_temp_bits = &vg->patched_inv_temp_bits[i];
        vp.top_p_bits = &vg->patched_top_p_bits[i];
        vp.min_p_bits = &vg->patched_min_p_bits[i];
        vp.top_k = &vg->patched_top_k[i];
        vp.seed_lo = &vg->patched_seed_lo[i];
        vp.seed_hi = &vg->patched_seed_hi[i];
        vp.seq_pos = &vg->patched_sample_pos[off_i + row_r];
        vp_ptr = &vp;
      }
      auto sr = xe::gemv::token_select_sample(
          v_exec,
          batch_spec_.verify_logits_dev + static_cast<size_t>(off_i + row_r) * V, V,
          req_i.temperature, req_i.top_k, req_i.top_p, seed_lo, seed_hi, pos0[i] + row_r,
          /*subseq=*/0u, batch_spec_.select_scratch,
          batch_spec_.selected_tokens_dev + (off_i + row_r), wide_vocab,
          /*vocab_map_dev=*/nullptr, /*out_active_probs_dev=*/nullptr,
          vp_ptr, req_i.min_p, use_dual_pivot);
      if (!sr.ok()) return sr;
    }
    return Result<void>::Ok();
  };

  if (fast_plan.head_mode == Qwen4MtpRunner::BatchedHeadMode::kCpuTwoLevelGreedy) {
    r = verify_cl.append_memcpy(mtp_runner_.verify_mixed_host(), state_.mixed_dev,
                                static_cast<size_t>(N_tot) * D * sizeof(float));
    if (!r.ok()) return r;
  } else if (fast_plan.head_mode == Qwen4MtpRunner::BatchedHeadMode::kGpuTwoLevelGreedy) {
    // Chunk in `<= kTwoLevelGpuMaxM` (16-row) waves so `N_tot` in {24, 32} stays fast & safe!
    for (uint32_t row_off = 0u; row_off < N_tot; row_off += xe::gemv::kTwoLevelGpuMaxM) {
      const uint32_t chunk = std::min<uint32_t>(xe::gemv::kTwoLevelGpuMaxM, N_tot - row_off);
      r = mtp_runner_.append_two_level_lm_head_gpu(
          v_exec_nb, state_.mixed_dev + static_cast<size_t>(row_off) * D, chunk, fast_plan.head_k2,
          batch_spec_.selected_tokens_dev + row_off, /*scatter_logits_dev=*/nullptr, 0u);
      if (!r.ok()) return r;
      r = verify_cl.append_barrier();
      if (!r.ok()) return r;
    }
    r = verify_cl.append_memcpy(state_.token_ids_host() + TwigBatchPlanner::kMaxTotalRows,
                                batch_spec_.selected_tokens_dev,
                                static_cast<size_t>(N_tot) * sizeof(uint32_t));
    if (!r.ok()) return r;
  } else if (fast_plan.head_mode == Qwen4MtpRunner::BatchedHeadMode::kGpuTwoLevelSampled) {
    // Chunk in `<= kTwoLevelGpuMaxM` (16-row) waves. When `use_screened_cand_download` is active,
    // also populate compact `K2=128` `(cand_ids, cand_logits)` (`1 KB/row`) so T > 0 stochastic
    // verification avoids the 1-row 248K `matvec_f32` + sync trap!
    for (uint32_t row_off = 0u; row_off < N_tot; row_off += xe::gemv::kTwoLevelGpuMaxM) {
      const uint32_t chunk = std::min<uint32_t>(xe::gemv::kTwoLevelGpuMaxM, N_tot - row_off);
      if (use_screened_cand_download && ext != nullptr) {
        xe::gemv::TwoLevelHeadGpuOutput tl_out{};
        tl_out.argmax_ids_dev = batch_spec_.selected_tokens_dev + row_off;
        tl_out.cand_ids_dev =
            ext->two_level_cand_ids_dev + static_cast<size_t>(row_off) * tl_k2;
        tl_out.cand_logits_dev =
            ext->two_level_cand_logits_dev + static_cast<size_t>(row_off) * tl_k2;
        tl_out.scatter_logits_dev =
            batch_spec_.verify_logits_dev + static_cast<size_t>(row_off) * V;
        tl_out.scatter_vocab_stride = V;
        // NOTE (MIN-1 / TV == 0.0 invariant): `forced_row_ids_dev` is intentionally nullptr here so
        // Stage-3 writes the exact unperturbed top-`K2=128` candidates to BOTH `cand_*_dev` and
        // `scatter_logits_dev` (`verify_logits_dev`), preserving exact `TV == 0.0` parity against
        // non-speculative `kGpuTwoLevelSampled` (forcing a draft token into slot `K2 - 1` when
        // `top_k == 128` would evict the true 128th token and break mutable verify graph replay).
        r = xe::gemv::two_level_head_gpu_screen_and_refine(
            v_exec_nb, weights_.two_level_lm_head_gpu(),
            state_.mixed_dev + static_cast<size_t>(row_off) * D, chunk, tl_k1, tl_k2,
            ext->two_level_scratch, tl_out, /*forced_row_ids_dev=*/nullptr);
      } else {
        r = mtp_runner_.append_two_level_lm_head_gpu(
            v_exec_nb, state_.mixed_dev + static_cast<size_t>(row_off) * D, chunk,
            fast_plan.head_k2, batch_spec_.selected_tokens_dev + row_off,
            batch_spec_.verify_logits_dev + static_cast<size_t>(row_off) * V, V);
      }
      if (!r.ok()) return r;
      r = verify_cl.append_barrier();
      if (!r.ok()) return r;
    }
    for (uint32_t i = 0u; i < M; ++i) {
      if (is_greedy_seq[i]) continue;  // Stage-3 argmax already in `selected_tokens_dev`
      r = append_sampled_seq_select(i);
      if (!r.ok()) return r;
    }
    r = verify_cl.append_memcpy(state_.token_ids_host() + TwigBatchPlanner::kMaxTotalRows,
                                batch_spec_.selected_tokens_dev,
                                static_cast<size_t>(N_tot) * sizeof(uint32_t));
    if (!r.ok()) return r;
  } else {
    r = verify_lin(v_exec, weights_.lm_head(), state_.mixed_dev, batch_spec_.verify_logits_dev,
                   N_tot);
    if (!r.ok()) return r;

    // Ticket 54: On-device greedy (`temp == 0`) & position-keyed Philox sampled (`temp > 0`, with
    // `min_p` & dual-pivot) token selection for ALL sequences, including constrained ones (lazy
    // 1-row constrained redraw runs on host ONLY if a sampled token is disallowed by `constraint`).
    if (all_greedy) {
      r = xe::mtp::argmax_f32(v_exec, batch_spec_.verify_logits_dev,
                              batch_spec_.selected_tokens_dev, N_tot, V);
      if (!r.ok()) return r;
    } else {
      for (uint32_t i = 0u; i < M; ++i) {
        const uint32_t off_i = verify_off[i];
        const uint32_t T_i = verify_T[i];
        if (is_greedy_seq[i]) {
          r = xe::mtp::argmax_f32(v_exec,
                                  batch_spec_.verify_logits_dev + static_cast<size_t>(off_i) * V,
                                  batch_spec_.selected_tokens_dev + off_i, T_i, V);
          if (!r.ok()) return r;
        } else {
          r = append_sampled_seq_select(i);
          if (!r.ok()) return r;
        }
      }
    }

    r = verify_cl.append_memcpy(state_.token_ids_host() + TwigBatchPlanner::kMaxTotalRows,
                                batch_spec_.selected_tokens_dev,
                                static_cast<size_t>(N_tot) * sizeof(uint32_t));
    if (!r.ok()) return r;
  }

  r = verify_cl.close();
  if (!r.ok()) return r;
  if (vg != nullptr && vg->cl.is_mutable()) {
    vg->recorded = true;
    vg->recorded_sig = verify_sig;
    vg->baked_parked_count = M;
    for (uint32_t i = 0u; i < M; ++i) {
      vg->baked_parked_devs[i] = reqs[i].parked->dev;
    }
  }
  }  // end verify record-vs-replay

  trace.verify_host_ms = ms_since(t_draft1);
  r = verify_cl.execute_async();
  if (!r.ok()) return r;

  if (use_ple) {
    for (uint32_t i = 0u; i < M; ++i) {
      const uint32_t off_i = verify_off[i];
      const uint32_t actual_T_i = 1u + plan.draft_k[i];
      const uint32_t slot_T_i = verify_T[i];
      float* dst_i = state_.engram_emb_host() + static_cast<size_t>(off_i) * ple_dim;
      auto er = engram_.gather_sync(slot_of[i]->history.data(), pos0[i], actual_T_i, dst_i);
      if (!er.ok()) {
        (void)prefill_engram_event_.signal_from_host();
        (void)verify_cl.wait_complete();
        return er;
      }
      // Copy last real row into causal padded dummy rows `[actual_T_i .. slot_T_i - 1]` so GPU
      // kernels never read uninitialized floats (dummy rows are never verified or committed).
      if (slot_T_i > actual_T_i && ple_dim > 0u) {
        const float* last_real = dst_i + static_cast<size_t>(actual_T_i - 1u) * ple_dim;
        for (uint32_t pad = actual_T_i; pad < slot_T_i; ++pad) {
          std::memcpy(dst_i + static_cast<size_t>(pad) * ple_dim, last_real,
                      static_cast<size_t>(ple_dim) * sizeof(float));
        }
      }
    }
    auto sr = prefill_engram_event_.signal_from_host();
    if (!sr.ok()) {
      (void)verify_cl.wait_complete();
      return sr;
    }
  }

  r = verify_cl.wait_complete();
  if (!r.ok()) return r;
  const auto t_verify1 = std::chrono::steady_clock::now();

  // 4. Per-sequence speculative verification + stop-token / max-budget truncation.
  uint32_t selected_host[TwigBatchPlanner::kMaxTotalRows] = {};
  if (fast_plan.head_mode == Qwen4MtpRunner::BatchedHeadMode::kCpuTwoLevelGreedy) {
    r = mtp_runner_.score_two_level_cpu_greedy(N_tot, selected_host);
    if (!r.ok()) return r;
    for (uint32_t t = 0u; t < N_tot; ++t) {
      if (selected_host[t] >= V) selected_host[t] = 0u;
    }
  } else {
    for (uint32_t t = 0u; t < N_tot; ++t) {
      const uint32_t tid = state_.token_ids_host()[TwigBatchPlanner::kMaxTotalRows + t];
      selected_host[t] = (tid < V) ? tid : 0u;
    }
  }

  auto fetch_single_verify_row = [&](uint32_t abs_row) -> const float* {
    if (fast_plan.head_mode != Qwen4MtpRunner::BatchedHeadMode::kFullUnscreened) {
      // Exact 1-row full-vocab fallback from intact `state_.mixed_dev` on rare grammar refusal
      // when 2LVL screened head ran (guarantees exact constrained redraw over all 248K tokens).
      auto cr = ctx_.reset_cmd_list();
      if (!cr.ok()) return nullptr;
      xe::XeExecContext ex1{};
      ex1.ctx = &ctx_;
      ex1.modules = &modules_;
      ex1.cmd_list = ctx_.primary_cmd_list();
      ex1.auto_barrier = true;
      cr = xe::gemv::matvec_f32(ex1, weights_.lm_head(),
                                state_.mixed_dev + static_cast<size_t>(abs_row) * D,
                                batch_spec_.verify_logits_dev);
      if (!cr.ok()) return nullptr;
      cr = ctx_.submit_and_sync();
      if (!cr.ok()) return nullptr;
      auto dr = allocator_.download_from_device(
          state_.logits_host(), batch_spec_.verify_logits_dev,
          static_cast<size_t>(V) * sizeof(float));
      return dr.ok() ? state_.logits_host() : nullptr;
    }
    auto dr = allocator_.download_from_device(
        state_.logits_host(),
        batch_spec_.verify_logits_dev + static_cast<size_t>(abs_row) * V,
        static_cast<size_t>(V) * sizeof(float));
    return dr.ok() ? state_.logits_host() : nullptr;
  };

  uint32_t cand_ids_host[xe::gemv::kTwoLevelMaxK2] = {};
  float cand_logits_host[xe::gemv::kTwoLevelMaxK2] = {};
  auto fetch_screened_target_probs = [&](uint32_t abs_row,
                                         const GenerationRequest& req_i,
                                         std::vector<SparseTokenProb>& out_probs) -> bool {
    if (fast_plan.head_mode != Qwen4MtpRunner::BatchedHeadMode::kGpuTwoLevelSampled ||
        !use_screened_cand_download || ext == nullptr ||
        ext->two_level_cand_ids_dev == nullptr || ext->two_level_cand_logits_dev == nullptr ||
        tl_k2 == 0u || tl_k2 > xe::gemv::kTwoLevelMaxK2) {
      return false;
    }
    if (!allocator_
             .download_from_device(
                 cand_ids_host, ext->two_level_cand_ids_dev + static_cast<size_t>(abs_row) * tl_k2,
                 static_cast<size_t>(tl_k2) * sizeof(uint32_t))
             .ok()) {
      return false;
    }
    if (!allocator_
             .download_from_device(
                 cand_logits_host,
                 ext->two_level_cand_logits_dev + static_cast<size_t>(abs_row) * tl_k2,
                 static_cast<size_t>(tl_k2) * sizeof(float))
             .ok()) {
      return false;
    }
    v19::build_filtered_probs_from_screened_candidates(
        cand_ids_host, cand_logits_host, tl_k2, V, req_i.temperature, req_i.top_k, req_i.top_p,
        req_i.min_p, out_probs);
    return !out_probs.empty();
  };

  auto lookup_sparse_prob = [](const std::vector<SparseTokenProb>& dist, uint32_t tok) noexcept
      -> float {
    for (const auto& sp : dist) {
      if (sp.id == tok) return sp.prob;
    }
    return 0.0f;
  };

  static const std::vector<uint32_t> kEmptyStopTokens;
  uint32_t commit_n[Qwen4MtpRunner::kMaxBatchRows] = {};
  float draft_pi[Qwen4MtpRunner::kMaxBatchRows][TwigBatchPlanner::kMaxK] = {};
  uint32_t draft_obs_n[Qwen4MtpRunner::kMaxBatchRows] = {};

  for (uint32_t i = 0u; i < M; ++i) {
    ParkedSequence* p = reqs[i].parked;
    const GenerationRequest& req_i =
        (reqs[i].req != nullptr) ? *reqs[i].req : default_greedy_req;
    TokenConstraint* constraint = req_i.constraint;
    const uint32_t off_i = verify_off[i];
    const uint32_t Ki = plan.draft_k[i];
    const uint32_t tested_k_i = stream_tested_k[i];
    const bool emit_bonus_i = stream_emit_bonus[i];
    const uint32_t* row_sel = selected_host + off_i;

    const auto& stops = (reqs[i].req != nullptr) ? reqs[i].req->stop_tokens : kEmptyStopTokens;
    const uint64_t max_rem = reqs[i].max_remaining_tokens;
    uint32_t raw_acc = 0u;
    outs[i].emitted.clear();
    if (is_greedy_seq[i]) {
      if (constraint != nullptr) {
        for (uint32_t rel_r = 0u; rel_r <= Ki; ++rel_r) {
          uint32_t drawn = row_sel[rel_r];
          if (constraint->active() && !constraint->allows(drawn)) {
            constraint->note_refused(drawn);
            const float* lrow = fetch_single_verify_row(off_i + rel_r);
            drawn = (lrow != nullptr) ? masked_argmax(lrow, V, *constraint)
                                      : constraint->fallback_token();
            ++p->mtp.stats.grammar_redraws;
            if (rel_r < tested_k_i && rel_r < TwigBatchPlanner::kMaxK) {
              draft_pi[i][rel_r] = (drawn == drafts[i][rel_r]) ? 1.0f : 0.0f;
              draft_obs_n[i] = rel_r + 1u;
            }
            if (!emit_bonus_i && rel_r == Ki && rel_r < tested_k_i && drawn == drafts[i][rel_r]) {
              ++raw_acc;
            }
            constraint->accept(drawn);
            outs[i].emitted.push_back(drawn);
            break;
          }
          const bool matched_draft = (rel_r < tested_k_i && drawn == drafts[i][rel_r]);
          if (rel_r < tested_k_i && rel_r < TwigBatchPlanner::kMaxK) {
            draft_pi[i][rel_r] = matched_draft ? 1.0f : 0.0f;
            draft_obs_n[i] = rel_r + 1u;
          }
          constraint->accept(drawn);
          outs[i].emitted.push_back(drawn);
          // Stop BEFORE accepting any post-stop or post-budget tokens into `constraint`!
          if (is_stop_token(drawn, stops) ||
              (max_rem > 0ULL && static_cast<uint64_t>(outs[i].emitted.size()) >= max_rem)) {
            if (!emit_bonus_i && rel_r == Ki && matched_draft) ++raw_acc;
            break;
          }
          if (!matched_draft) break;
          ++raw_acc;
          if (rel_r == Ki) break;
        }
      } else {
        uint32_t em_buf[TwigBatchPlanner::kMaxK + 1u] = {};
        uint32_t em_n = 0u;
        raw_acc = verify_copy_block_greedy(drafts[i], Ki, row_sel, em_buf, &em_n, nullptr);
        if (!emit_bonus_i && raw_acc == Ki && Ki < tested_k_i) {
          if (row_sel[Ki] == drafts[i][Ki]) {
            ++raw_acc;
          }
        }
        outs[i].emitted.assign(em_buf, em_buf + em_n);
        const uint32_t obs = std::min<uint32_t>(
            std::min<uint32_t>(tested_k_i, raw_acc + 1u), TwigBatchPlanner::kMaxK);
        draft_obs_n[i] = obs;
        for (uint32_t j = 0u; j < obs; ++j) {
          draft_pi[i][j] = (j < raw_acc) ? 1.0f : 0.0f;
        }
      }
    } else {
      // Ticket 54 + v2.1/v3.5: Exact Leviathan-Chen stochastic rejection (`min(1, p(d)/q(d))` +
      // normalized residual `max(0, p - q)` for `temp > 0` neural drafts; point-mass `q(d) = 1`
      // ONLY for deterministic drafts), testing all `rel_r < tested_k_i` including row-less leaves
      // (`emit_bonus_i == false`, where Row `Ki` tests `drafts[i][Ki]` with no Row `Ki + 1` bonus).
      std::vector<SparseTokenProb> target_p;
      for (uint32_t rel_r = 0u; rel_r <= Ki; ++rel_r) {
        uint32_t drawn = row_sel[rel_r];
        bool accepted = (rel_r < tested_k_i && drawn == drafts[i][rel_r]);
        float pi_r = accepted ? 1.0f : 0.0f;
        if (rel_r < tested_k_i && draft_is_stochastic[i][rel_r]) {
          bool have_target_p = fetch_screened_target_probs(off_i + rel_r, req_i, target_p);
          if (!have_target_p) {
            const float* lrow = fetch_single_verify_row(off_i + rel_r);
            if (lrow != nullptr) {
              build_filtered_probs_min_p(lrow, V, req_i.temperature, req_i.top_k, req_i.top_p,
                                         req_i.min_p, nullptr, target_p);
              have_target_p = !target_p.empty();
            }
          }
          if (have_target_p) {
            drawn = verify_leviathan_chen_step(drafts[i][rel_r], target_p, draft_q_probs[i][rel_r],
                                               /*point_mass_draft=*/false, p->mtp.latched_seed64,
                                               pos0[i] + rel_r, &accepted);
            const float q_d = lookup_sparse_prob(draft_q_probs[i][rel_r], drafts[i][rel_r]);
            const float p_d = lookup_sparse_prob(target_p, drafts[i][rel_r]);
            pi_r = (q_d > 1e-12f) ? std::clamp(p_d / q_d, 0.0f, 1.0f)
                                  : (accepted ? 1.0f : 0.0f);
          }
        }
        if (constraint != nullptr && constraint->active() && !constraint->allows(drawn)) {
          constraint->note_refused(drawn);
          const float* lrow = fetch_single_verify_row(off_i + rel_r);
          drawn = (lrow != nullptr)
                      ? sample_row_constrained_min_p(lrow, V, req_i.temperature, req_i.top_p,
                                                     req_i.top_k, req_i.min_p,
                                                     p->mtp.latched_seed64, pos0[i] + rel_r,
                                                     *constraint)
                      : constraint->fallback_token();
          ++p->mtp.stats.grammar_redraws;
          if (rel_r < tested_k_i && rel_r < TwigBatchPlanner::kMaxK) {
            draft_pi[i][rel_r] = (drawn == drafts[i][rel_r]) ? 1.0f : 0.0f;
            draft_obs_n[i] = rel_r + 1u;
          }
          if (!emit_bonus_i && rel_r == Ki && rel_r < tested_k_i && drawn == drafts[i][rel_r]) {
            ++raw_acc;
          }
          constraint->accept(drawn);
          outs[i].emitted.push_back(drawn);
          // Truncate accepted burst cleanly at `rel_r + 1` on first lazy constrained redraw.
          break;
        }
        if (rel_r < tested_k_i && rel_r < TwigBatchPlanner::kMaxK) {
          draft_pi[i][rel_r] = pi_r;
          draft_obs_n[i] = rel_r + 1u;
        }
        outs[i].emitted.push_back(drawn);
        if (constraint != nullptr) constraint->accept(drawn);
        // Stop BEFORE accepting any post-stop or post-budget tokens into `constraint`!
        if (is_stop_token(drawn, stops) ||
            (max_rem > 0ULL && static_cast<uint64_t>(outs[i].emitted.size()) >= max_rem)) {
          if (!emit_bonus_i && rel_r == Ki && accepted) ++raw_acc;
          break;
        }
        if (!accepted) break;
        ++raw_acc;
        if (rel_r == Ki) break;
      }
    }

    const SpeculativeTruncateResult trunc =
        truncate_speculative_emitted(outs[i].emitted, raw_acc, stops, max_rem);
    const bool leaf_accepted_kept =
        !emit_bonus_i && (tested_k_i == Ki + 1u) && (raw_acc == tested_k_i) &&
        (trunc.emitted_count == tested_k_i);
    outs[i].drafted_k = tested_k_i;
    outs[i].raw_accepted_k = raw_acc;
    outs[i].accepted_k = leaf_accepted_kept ? tested_k_i : trunc.accepted_drafts;
    outs[i].used_lookup = (lookup_avail[i] > 0u && !forced[i]);
    outs[i].hit_stop_token = trunc.hit_stop_token;
    commit_n[i] = std::max<uint32_t>(1u, trunc.emitted_count);
  }

  const double sample_ms = ms_since(t_verify1);

  // 5. Post-verify accepted-prefix commit (`commit_cl`): commit ONLY `c_i = 1 + a_i` accepted rows
  // onto `seqs[i]->dev` in-place (DeltaNet `S` + `conv_state` + `engram_conv` + `h_backbone_last` +
  // MTP KV cleanup).
  // v2.1 SPEC-1: Cache and mutate `commit_cl` via `ext->commit_lru` + `ext->commit_graphs` so all
  // 30*M DeltaNet tape rewinds + conv1d advances + MTP commits replay in-place without resetting/
  // re-recording every step! Falls back cleanly to uncached `batch_spec_.commit_cl` when any
  // sequence needs > 1 MTP KV gap slots zeroed or lacks DeltaNet tape support.
  const uint32_t mtp_kv_u16 = static_cast<uint32_t>(state_.kv_row_bytes() / sizeof(uint16_t));
  std::array<std::vector<uint32_t>, Qwen4MtpRunner::kMaxBatchRows> seq_slots_to_zero{};
  bool all_slots_to_zero_le_1 = true;
  bool all_tape_commit_ok = true;
  for (uint32_t i = 0u; i < M; ++i) {
    const uint32_t c_i = commit_n[i];
    const uint32_t actual_T_i = 1u + plan.draft_k[i];
    ConversationSlot& s = *slot_of[i];
    if (seq_h_backbone_dev[i] != nullptr) {
      const QsaLayerState mv = mtp_runner_.mtp_qsa_view_at(s.base);
      const uint32_t old_mtp_seq = s.mtp.seq_len;
      const uint32_t new_mtp_seq = pos0[i] + c_i - 1u;
      if (mv.k_cache != nullptr) {
        if (needs_neural[i]) {
          // Zero any prior gap strictly below `mtp_base_pos[i]` plus bonus slot on REAL full accept
          // (`actual_T_i = 1 + plan.draft_k[i]`, NEVER padded `verify_T[i]`).
          const uint32_t gap_hi = std::min(mtp_base_pos[i], s.mtp.dirty_end);
          for (uint32_t sp = old_mtp_seq; sp < gap_hi; ++sp) seq_slots_to_zero[i].push_back(sp);
          if (c_i == actual_T_i && stream_emit_bonus[i] && actual_T_i > 1u && new_mtp_seq > 0u) {
            seq_slots_to_zero[i].push_back(new_mtp_seq - 1u);
          }
        } else {
          // Pure lookup/forced step skipped `blk.40`: zero any previously dirtied slots we advance over.
          const uint32_t dirty_hi = std::min(new_mtp_seq, s.mtp.dirty_end);
          for (uint32_t sp = old_mtp_seq; sp < dirty_hi; ++sp) seq_slots_to_zero[i].push_back(sp);
        }
      }
      if (seq_slots_to_zero[i].size() > 1u) {
        all_slots_to_zero_le_1 = false;
      }
    }
    const bool tape_i_ok =
        state_.deltanet_state_bf16()
            ? (seq_used_dn_tape[i] &&
               xe::seq::deltanet_bf16_supported(c_i, cfg.deltanet_head_k_dim,
                                                cfg.deltanet_head_v_dim))
            : (seq_used_dn_tape[i] &&
               xe::seq::deltanet_tape_supported(c_i, cfg.deltanet_head_k_dim,
                                                cfg.deltanet_head_v_dim));
    if (!tape_i_ok) all_tape_commit_ok = false;
  }

  bool commit_executed = false;
  // MAJ-1 fix: gate cached mutable commit_cl on `use_v21 || use_depth_alloc` for clean legacy A/B.
  if ((use_v21 || use_depth_alloc) && use_mutable_cache && ext != nullptr &&
      all_slots_to_zero_le_1 && all_tape_commit_ok) {
    v19::BatchSpecCommitKey ckey{};
    ckey.M = M;
    ckey.flags = (use_ple ? 1u : 0u) | (state_.deltanet_state_bf16() ? 2u : 0u);
    for (uint32_t i = 0u; i < M; ++i) {
      ckey.slot_base[i] = slot_of[i]->base;
      ckey.row_offset[i] = verify_off[i];
      ckey.rec[i] = reqs[i].parked->dev;
      ckey.rec_gen[i] = parked_gen_.generation(reqs[i].parked->dev);
      ckey.h_backbone[i] = seq_h_backbone_dev[i];
    }

    const auto clru = ext->commit_lru.lookup_or_allocate(ckey);
    auto& cg_ptr = ext->commit_graphs[clru.entry_idx];
    if (!cg_ptr) cg_ptr = std::make_unique<CachedCommitGraph>();
    CachedCommitGraph& cg = *cg_ptr;

    // Allocate fixed-capacity `kMaxBatchRows * L` backing vector once so pointer addresses registered
    // into mutable commands remain permanently stable across `M` changes.
    const size_t max_dn_sz = static_cast<size_t>(Qwen4MtpRunner::kMaxBatchRows) * L;
    if (cg.patched_dn_conv_pos.size() != max_dn_sz) {
      cg.patched_dn_conv_pos.assign(max_dn_sz, 0u);
    }
    for (uint32_t i = 0u; i < M; ++i) {
      cg.patched_commit_n[i] = commit_n[i];
      cg.patched_accepted_k[i] = commit_n[i] - 1u;
      cg.patched_zero_flag[i] = seq_slots_to_zero[i].empty() ? 0u : 1u;
      cg.patched_skipped_pos[i] = seq_slots_to_zero[i].empty() ? 0u : seq_slots_to_zero[i][0];
      cg.patched_engram_conv_pos[i] = reqs[i].parked->engram_conv_pos;
      for (uint32_t l = 0u; l < L; ++l) {
        cg.patched_dn_conv_pos[static_cast<size_t>(i) * L + l] = reqs[i].parked->dn_conv_pos[l];
      }
    }

    const bool replay_commit =
        (clru.hit && cg.initialized && cg.recorded && cg.cl.is_mutable() && cg.key == ckey);
    if (replay_commit) {
      r = cg.cl.commit_mutable_updates();
      if (!r.ok()) return r;
      r = cg.cl.execute_sync();
      if (!r.ok()) return r;
      commit_executed = true;
    } else {
      bool can_record_mut = true;
      if (!cg.initialized) {
        r = cg.cl.init(&ctx_, /*request_mutable=*/true);
        if (!r.ok() || !cg.cl.is_mutable()) {
          cg.cl.shutdown();
          cg.initialized = false;
          cg.recorded = false;
          ext->commit_lru.mark_invalid(clru.entry_idx);
          can_record_mut = false;
        } else {
          cg.initialized = true;
        }
      }
      if (can_record_mut) {
        cg.recorded = false;
        // Record baked parked dev pointers BEFORE reset/record so even a mid-record failure is
        // scrubbed by `free_parked(p)` before `zeMemFree(p.dev)`.
        cg.baked_parked_count = M;
        for (uint32_t i = 0u; i < M; ++i) {
          cg.baked_parked_devs[i] = reqs[i].parked->dev;
        }
        r = cg.cl.reset();
        if (!r.ok()) {
          ext->commit_lru.mark_invalid(clru.entry_idx);
          return r;
        }
        cg.cl.reserve_mutable_patches(static_cast<size_t>(M) * (3u * L + 5u));

        xe::XeExecContext mc_exec{};
        mc_exec.ctx = &ctx_;
        mc_exec.modules = &modules_;
        mc_exec.cmd_list = cg.cl.raw_cmd_list();
        mc_exec.auto_barrier = false;

        auto abort_mut_commit = [&](const Result<void>& err) -> Result<void> {
          ext->commit_lru.mark_invalid(clru.entry_idx);
          cg.recorded = false;
          return err;
        };

        for (uint32_t i = 0u; i < M; ++i) {
          const uint32_t off_i = verify_off[i];
          const uint32_t c_i = commit_n[i];
          const uint32_t hc_row_i = c_i - 1u;
          ConversationSlot& s = *slot_of[i];

          for (uint32_t l = 0u; l < L; ++l) {
            if (!weights_.layers()[l].is_qsa) {
              const auto& dn = weights_.layers()[l].deltanet;
              const uint32_t qkv_stride = dn.fused_qkvz ? (dn_cch + dn_vdim) : dn_cch;
              auto& dns = state_.deltanet_states()[l];
              auto cid = cg.cl.next_mutable_command_id();
              if (!cid.ok()) return abort_mut_commit(Result<void>::Err(cid.error(), cid.message()));
              r = xe::mtp::conv1d_state_advance(
                  mc_exec,
                  batch_spec_.saved_dn_qkv_dev[l] + static_cast<size_t>(off_i) * qkv_stride,
                  qkv_stride, row_rec(i, dns.conv_state), reqs[i].parked->dn_conv_pos[l], 3u, c_i,
                  dn_cch);
              if (!r.ok()) return abort_mut_commit(r);
              r = cg.cl.register_mutable_u32_arg(
                  cid.value(), 3u, &cg.patched_dn_conv_pos[static_cast<size_t>(i) * L + l]);
              if (!r.ok()) return abort_mut_commit(r);
              r = cg.cl.register_mutable_u32_arg(cid.value(), 5u, &cg.patched_commit_n[i]);
              if (!r.ok()) return abort_mut_commit(r);
            }
          }
          if (use_ple) {
            auto cid = cg.cl.next_mutable_command_id();
            if (!cid.ok()) return abort_mut_commit(Result<void>::Err(cid.error(), cid.message()));
            r = xe::mtp::conv1d_state_advance(
                mc_exec, batch_spec_.saved_ple_normed_dev + static_cast<size_t>(off_i) * FLAT, FLAT,
                row_rec(i, state_.engram_conv_state()), reqs[i].parked->engram_conv_pos, ple_hist,
                c_i, FLAT);
            if (!r.ok()) return abort_mut_commit(r);
            r = cg.cl.register_mutable_u32_arg(cid.value(), 3u, &cg.patched_engram_conv_pos[i]);
            if (!r.ok()) return abort_mut_commit(r);
            r = cg.cl.register_mutable_u32_arg(cid.value(), 5u, &cg.patched_commit_n[i]);
            if (!r.ok()) return abort_mut_commit(r);
          }

          if (seq_h_backbone_dev[i] != nullptr) {
            const QsaLayerState mv = mtp_runner_.mtp_qsa_view_at(s.base);
            const float* seq_res_hc =
                batch_spec_.saved_res_hc_final_dev + static_cast<size_t>(off_i) * FLAT;
            auto cid = cg.cl.next_mutable_command_id();
            if (!cid.ok()) return abort_mut_commit(Result<void>::Err(cid.error(), cid.message()));
            r = xe::mtp::full_accept_commit(mc_exec, seq_res_hc, seq_h_backbone_dev[i], hc_row_i,
                                            FLAT, mv.k_cache, mv.v_cache, mv.idx_k_raw,
                                            mv.idx_k_pool, cg.patched_zero_flag[i],
                                            cg.patched_skipped_pos[i], mtp_kv_u16, idx_hd, kpool);
            if (!r.ok()) return abort_mut_commit(r);
            r = cg.cl.register_mutable_u32_arg(cid.value(), 2u, &cg.patched_accepted_k[i]);
            if (!r.ok()) return abort_mut_commit(r);
            r = cg.cl.register_mutable_u32_arg(cid.value(), 8u, &cg.patched_zero_flag[i]);
            if (!r.ok()) return abort_mut_commit(r);
            r = cg.cl.register_mutable_u32_arg(cid.value(), 9u, &cg.patched_skipped_pos[i]);
            if (!r.ok()) return abort_mut_commit(r);
          }
        }
        r = cg.cl.append_barrier();
        if (!r.ok()) return abort_mut_commit(r);

        for (uint32_t l = 0u; l < L; ++l) {
          if (!weights_.layers()[l].is_qsa) {
            auto& dns = state_.deltanet_states()[l];
            for (uint32_t i = 0u; i < M; ++i) {
              const uint32_t off_i = verify_off[i];
              const uint32_t c_i = commit_n[i];
              const float* k_slice =
                  batch_spec_.saved_dn_k_dev[l] + static_cast<size_t>(off_i) * dn_kdim;
              const float* td_slice =
                  ext->tape_delta_dev[l] + static_cast<size_t>(off_i) * dn_vdim;
              const float* tc_slice =
                  ext->tape_decay_dev[l] + static_cast<size_t>(off_i) * nvh;
              auto cid = cg.cl.next_mutable_command_id();
              if (!cid.ok()) return abort_mut_commit(Result<void>::Err(cid.error(), cid.message()));
              if (state_.deltanet_state_bf16()) {
                uint16_t* s_pre_bf16 = row_rec_u16(i, dns.ssm_state_bf16);
                r = xe::seq::deltanet_bf16_tape_replay_batch(
                    mc_exec, k_slice, td_slice, tc_slice, s_pre_bf16, s_pre_bf16, nullptr, 0ULL,
                    0ULL, 0ULL, 0ULL, /*swap=*/0u, /*in_place=*/1u, c_i, /*num_layers=*/1u,
                    cfg.deltanet_num_k_heads, cfg.deltanet_head_k_dim, nvh,
                    cfg.deltanet_head_v_dim);
                if (!r.ok()) return abort_mut_commit(r);
                r = cg.cl.register_mutable_u32_arg(cid.value(), 12u, &cg.patched_commit_n[i]);
                if (!r.ok()) return abort_mut_commit(r);
              } else {
                float* s_pre_i = row_rec(i, dns.ssm_state);
                r = xe::seq::deltanet_tape_rewind(
                    mc_exec, k_slice, td_slice, tc_slice, s_pre_i, s_pre_i, /*swap=*/0u, c_i,
                    cfg.deltanet_num_k_heads, cfg.deltanet_head_k_dim, nvh,
                    cfg.deltanet_head_v_dim);
                if (!r.ok()) return abort_mut_commit(r);
                r = cg.cl.register_mutable_u32_arg(cid.value(), 6u, &cg.patched_commit_n[i]);
                if (!r.ok()) return abort_mut_commit(r);
              }
            }
          }
        }
        r = cg.cl.append_barrier();
        if (!r.ok()) return abort_mut_commit(r);
        r = cg.cl.close();
        if (!r.ok()) return abort_mut_commit(r);

        cg.key = ckey;
        cg.recorded = true;
        r = cg.cl.execute_sync();
        if (!r.ok()) return r;
        commit_executed = true;
      }
    }
  }

  if (!commit_executed) {
    if (!batch_spec_.commit_cl.is_initialized()) {
      r = batch_spec_.commit_cl.init(&ctx_, /*request_mutable=*/false);
      if (!r.ok()) return r;
    }
    r = batch_spec_.commit_cl.reset();
    if (!r.ok()) return r;
    xe::XeExecContext c_exec{};
    c_exec.ctx = &ctx_;
    c_exec.modules = &modules_;
    c_exec.cmd_list = batch_spec_.commit_cl.raw_cmd_list();
    c_exec.auto_barrier = true;

    xe::XeExecContext c_exec_nb = c_exec;
    c_exec_nb.auto_barrier = false;

    for (uint32_t i = 0u; i < M; ++i) {
      const uint32_t off_i = verify_off[i];
      const uint32_t c_i = commit_n[i];
      const uint32_t hc_row_i = c_i - 1u;
      ConversationSlot& s = *slot_of[i];

      for (uint32_t l = 0u; l < L; ++l) {
        if (!weights_.layers()[l].is_qsa) {
          const auto& dn = weights_.layers()[l].deltanet;
          const uint32_t qkv_stride = dn.fused_qkvz ? (dn_cch + dn_vdim) : dn_cch;
          auto& dns = state_.deltanet_states()[l];
          r = xe::mtp::conv1d_state_advance(
              c_exec_nb, batch_spec_.saved_dn_qkv_dev[l] + static_cast<size_t>(off_i) * qkv_stride,
              qkv_stride, row_rec(i, dns.conv_state), reqs[i].parked->dn_conv_pos[l], 3u, c_i,
              dn_cch);
          if (!r.ok()) return r;
        }
      }
      if (use_ple) {
        r = xe::mtp::conv1d_state_advance(
            c_exec_nb, batch_spec_.saved_ple_normed_dev + static_cast<size_t>(off_i) * FLAT, FLAT,
            row_rec(i, state_.engram_conv_state()), reqs[i].parked->engram_conv_pos, ple_hist, c_i,
            FLAT);
        if (!r.ok()) return r;
      }

      if (seq_h_backbone_dev[i] != nullptr) {
        const QsaLayerState mv = mtp_runner_.mtp_qsa_view_at(s.base);
        const float* seq_res_hc =
            batch_spec_.saved_res_hc_final_dev + static_cast<size_t>(off_i) * FLAT;
        if (seq_slots_to_zero[i].empty()) {
          r = xe::mtp::full_accept_commit(c_exec_nb, seq_res_hc, seq_h_backbone_dev[i], hc_row_i,
                                          FLAT, mv.k_cache, mv.v_cache, mv.idx_k_raw, mv.idx_k_pool,
                                          0u, 0u, mtp_kv_u16, idx_hd, kpool);
          if (!r.ok()) return r;
        } else {
          for (uint32_t sp : seq_slots_to_zero[i]) {
            r = xe::mtp::full_accept_commit(c_exec_nb, seq_res_hc, seq_h_backbone_dev[i], hc_row_i,
                                            FLAT, mv.k_cache, mv.v_cache, mv.idx_k_raw,
                                            mv.idx_k_pool, 1u, sp, mtp_kv_u16, idx_hd, kpool);
            if (!r.ok()) return r;
          }
        }
      }
    }
    r = batch_spec_.commit_cl.append_barrier();
    if (!r.ok()) return r;

    // Ticket 54: 1-pass DeltaNet S commit via `deltanet_tape_rewind` (1 read + 1 write of S,
    // independent across layers & sequences under `c_exec_nb`), falling back cleanly to
    // `deltanet_recurrent` when tape recording was unavailable.
    bool any_tape_commit = false;
    for (uint32_t l = 0u; l < L; ++l) {
      if (!weights_.layers()[l].is_qsa) {
        auto& dns = state_.deltanet_states()[l];
        for (uint32_t i = 0u; i < M; ++i) {
          const uint32_t off_i = verify_off[i];
          const uint32_t c_i = commit_n[i];
          const float* k_slice =
              batch_spec_.saved_dn_k_dev[l] + static_cast<size_t>(off_i) * dn_kdim;
          if (state_.deltanet_state_bf16()) {
            uint16_t* s_pre_bf16 = row_rec_u16(i, dns.ssm_state_bf16);
            if (seq_used_dn_tape[i] &&
                xe::seq::deltanet_bf16_supported(c_i, cfg.deltanet_head_k_dim,
                                                 cfg.deltanet_head_v_dim)) {
              const float* td_slice =
                  ext->tape_delta_dev[l] + static_cast<size_t>(off_i) * dn_vdim;
              const float* tc_slice =
                  ext->tape_decay_dev[l] + static_cast<size_t>(off_i) * nvh;
              r = xe::seq::deltanet_bf16_tape_replay_batch(
                  c_exec_nb, k_slice, td_slice, tc_slice, s_pre_bf16, s_pre_bf16, nullptr, 0ULL,
                  0ULL, 0ULL, 0ULL, /*swap=*/0u, /*in_place=*/1u, c_i, /*num_layers=*/1u,
                  cfg.deltanet_num_k_heads, cfg.deltanet_head_k_dim, nvh, cfg.deltanet_head_v_dim);
              if (!r.ok()) return r;
              any_tape_commit = true;
            } else {
              const uint32_t ssm_elems = nvh * cfg.deltanet_head_k_dim * cfg.deltanet_head_v_dim;
              const float* v_slice =
                  batch_spec_.saved_dn_v_dev[l] + static_cast<size_t>(off_i) * dn_vdim;
              const float* gd_slice =
                  batch_spec_.saved_dn_gd_dev[l] + static_cast<size_t>(off_i) * nvh;
              const float* beta_slice =
                  batch_spec_.saved_dn_beta_dev[l] + static_cast<size_t>(off_i) * nvh;
              r = xe::seq::deltanet_bf16_convert_to_f32(c_exec, s_pre_bf16, batch_spec_.tmp_ssm_dev,
                                                        ssm_elems);
              if (!r.ok()) return r;
              r = xe::seq::deltanet_recurrent(
                  c_exec, k_slice, k_slice, v_slice, gd_slice, beta_slice, batch_spec_.tmp_ssm_dev,
                  state_.dn_o_dev + static_cast<size_t>(off_i) * dn_vdim, c_i,
                  cfg.deltanet_num_k_heads, cfg.deltanet_head_k_dim, nvh, cfg.deltanet_head_v_dim,
                  /*allow_chunkwise=*/false);
              if (!r.ok()) return r;
              r = xe::seq::deltanet_bf16_convert_from_f32(c_exec, batch_spec_.tmp_ssm_dev,
                                                          s_pre_bf16, ssm_elems);
              if (!r.ok()) return r;
            }
            continue;
          }
          float* s_pre_i = row_rec(i, dns.ssm_state);
          if (seq_used_dn_tape[i] &&
              xe::seq::deltanet_tape_supported(c_i, cfg.deltanet_head_k_dim,
                                               cfg.deltanet_head_v_dim)) {
            const float* td_slice =
                ext->tape_delta_dev[l] + static_cast<size_t>(off_i) * dn_vdim;
            const float* tc_slice =
                ext->tape_decay_dev[l] + static_cast<size_t>(off_i) * nvh;
            r = xe::seq::deltanet_tape_rewind(
                c_exec_nb, k_slice, td_slice, tc_slice, s_pre_i, s_pre_i, /*swap=*/0u, c_i,
                cfg.deltanet_num_k_heads, cfg.deltanet_head_k_dim, nvh, cfg.deltanet_head_v_dim);
            if (!r.ok()) return r;
            any_tape_commit = true;
          } else {
            const float* v_slice =
                batch_spec_.saved_dn_v_dev[l] + static_cast<size_t>(off_i) * dn_vdim;
            const float* gd_slice =
                batch_spec_.saved_dn_gd_dev[l] + static_cast<size_t>(off_i) * nvh;
            const float* beta_slice =
                batch_spec_.saved_dn_beta_dev[l] + static_cast<size_t>(off_i) * nvh;
            r = xe::seq::deltanet_recurrent(
                c_exec, k_slice, k_slice, v_slice, gd_slice, beta_slice, s_pre_i,
                state_.dn_o_dev + static_cast<size_t>(off_i) * dn_vdim, c_i,
                cfg.deltanet_num_k_heads, cfg.deltanet_head_k_dim, nvh, cfg.deltanet_head_v_dim,
                /*allow_chunkwise=*/false);
            if (!r.ok()) return r;
          }
        }
      }
    }
    if (any_tape_commit) {
      r = batch_spec_.commit_cl.append_barrier();
      if (!r.ok()) return r;
    }

    r = batch_spec_.commit_cl.close();
    if (!r.ok()) return r;
    r = batch_spec_.commit_cl.execute_sync();
    if (!r.ok()) return r;
  }
  const auto t_commit1 = std::chrono::steady_clock::now();

  // 6. Atomic host-side state, lookup proposer, AdaptiveKController, v2.1 policy & telemetry commit.
  const double total_step_ms_d =
      std::chrono::duration<double, std::milli>(t_commit1 - t_draft0).count();
  if (batched_spec_trace_level() > 0) {
    trace.verify_exec_ms =
        std::chrono::duration<double, std::milli>(t_verify1 - t_draft1).count() -
        trace.verify_host_ms;
    const double draft_all_ms =
        std::chrono::duration<double, std::milli>(t_draft1 - t_draft0).count();
    uint32_t lk_tested = 0u, lk_acc = 0u, nn_tested = 0u, nn_acc = 0u, emitted_n = 0u;
    for (uint32_t i = 0u; i < M; ++i) {
      (lookup_avail[i] > 0u ? lk_tested : nn_tested) += outs[i].drafted_k;
      (lookup_avail[i] > 0u ? lk_acc : nn_acc) += outs[i].accepted_k;
      emitted_n += static_cast<uint32_t>(outs[i].emitted.size());
    }
    std::fprintf(stderr,
                 "SPECTRACE mode=%s M=%u rows=%u padded=%u emitted=%u lk=%u/%u nn=%u/%u rounds=%u "
                 "drec=%u vrec=%d forced=%d step=%.2f plan=%.2f dhost=%.2f dexec=%.2f vhost=%.2f vexec=%.2f "
                 "sample=%.2f commit=%.2f K=",
                 use_depth_alloc ? "alloc" : (use_v21 ? "v21" : "legacy"), M, N_actual, N_tot,
                 emitted_n, lk_acc, lk_tested, nn_acc, nn_tested, trace.draft_rounds,
                 trace.draft_records, replay_verify ? 0 : 1, forced_record ? 1 : 0, total_step_ms_d,
                 draft_all_ms - trace.draft_host_ms - trace.draft_exec_ms, trace.draft_host_ms,
                 trace.draft_exec_ms, trace.verify_host_ms, trace.verify_exec_ms, sample_ms,
                 std::chrono::duration<double, std::milli>(t_commit1 - t_verify1).count() -
                     sample_ms);
    for (uint32_t i = 0u; i < M; ++i) {
      std::fprintf(stderr, "%u%s", plan.draft_k[i], lookup_avail[i] > 0u ? "L" : "N");
    }
    // Per stream: draft confidence (lookup: matched length) and whether it passed, up to the first miss.
    std::fputs(" Q=", stderr);
    for (uint32_t i = 0u; i < M; ++i) {
      for (uint32_t j = 0u; j < outs[i].drafted_k && j <= outs[i].raw_accepted_k; ++j) {
        const char ok = j < outs[i].raw_accepted_k ? '+' : '-';
        if (lookup_avail[i] > 0u) std::fprintf(stderr, "m%u%c", matched_n[i], ok);
        else std::fprintf(stderr, "%.3f%c", static_cast<double>(draft_pmax[i][j]), ok);
      }
      std::fputc(i + 1u < M ? '|' : ' ', stderr);
    }
    std::fputc('\n', stderr);
  }
  const double draft_ms_share =
      std::chrono::duration<double, std::milli>(t_draft1 - t_draft0).count() /
      static_cast<double>(M);
  const double verify_ms_share =
      std::chrono::duration<double, std::milli>(t_verify1 - t_draft1).count() /
      static_cast<double>(M);
  const double commit_ms_share =
      std::chrono::duration<double, std::milli>(t_commit1 - t_verify1).count() /
      static_cast<double>(M);

  for (uint32_t i = 0u; i < M; ++i) {
    ConversationSlot& s = *slot_of[i];
    ParkedSequence* p = reqs[i].parked;
    const uint32_t off_i = verify_off[i];
    const uint32_t verify_k_i = plan.draft_k[i];
    const uint32_t tested_k_i = outs[i].drafted_k;
    const uint32_t a_i = outs[i].accepted_k;
    const uint32_t c_i = commit_n[i];

    s.seq_len = pos0[i] + c_i;
    s.history.resize(s.seq_len);
    if (seq_h_backbone_dev[i] != nullptr) {
      const uint32_t new_mtp_seq = s.seq_len - 1u;
      const bool left_gap = (!needs_neural[i] && c_i > 2u) ||
                            (needs_neural[i] && s.mtp.seq_len + 1u < mtp_base_pos[i]);
      s.mtp.hist.on_restore_keep(left_gap);
      s.mtp.seq_len = new_mtp_seq;
      s.mtp.dirty_end = std::max(s.mtp.dirty_end, s.mtp.seq_len);
      s.mtp.valid = true;
    }

    for (uint32_t l = 0u; l < L; ++l) {
      if (!weights_.layers()[l].is_qsa) {
        p->dn_conv_pos[l] = (p->dn_conv_pos[l] + c_i) % 3u;
      }
    }
    if (use_ple) {
      p->engram_conv_pos = (p->engram_conv_pos + c_i) % ple_hist;
    }

    p->mtp.valid = true;
    if (prompt_lookup_on) {
      p->mtp.lookup.sync_to_history(s.history.data(), s.seq_len);
      const TokenConstraint* constraint =
          (reqs[i].req != nullptr) ? reqs[i].req->constraint : nullptr;
      const uint32_t verify_acc_i = std::min(a_i, verify_k_i);
      if (is_greedy_seq[i] && lookup_avail[i] > 0u && !forced[i] && !outs[i].hit_stop_token &&
          verify_acc_i < verify_k_i && !(constraint != nullptr && constraint->active())) {
        uint32_t tail_buf[PromptLookupProposer::kVerifiedTailCapacity] = {};
        const uint32_t tail_n =
            extract_verified_tail(drafts[i], verify_k_i, selected_host + off_i, verify_acc_i,
                                  tail_buf, PromptLookupProposer::kVerifiedTailCapacity);
        if (tail_n >= 2u) {
          p->mtp.lookup.record_verified_tail(tail_buf, tail_n);
        }
      }
    }

    MtpStats& mst = p->mtp.stats;
    mst.total_steps++;
    mst.total_drafted += tested_k_i;
    mst.total_accepted += a_i;
    mst.total_emitted += outs[i].emitted.size();
    if (a_i < tested_k_i) mst.total_rollbacks++;
    if (tested_k_i <= Qwen4MtpRunner::kMaxDraftK) mst.k_histogram[tested_k_i]++;
    if (tested_k_i > 0u) accumulate_mtp_depth_stats(mst, tested_k_i, a_i);
    mst.draft_ms += draft_ms_share;
    mst.verify_ms += verify_ms_share;
    mst.rollback_ms += commit_ms_share;
    if (tested_k_i > 0u && forced[i]) {
      mst.forced_steps++;
      mst.forced_proposals += tested_k_i;
      mst.forced_accepted += a_i;
    } else if (tested_k_i > 0u && lookup_avail[i] > 0u) {
      const uint32_t l_prop = std::min(tested_k_i, lookup_avail[i]);
      const uint32_t l_acc = std::min(a_i, l_prop);
      mst.lookup_steps++;
      mst.lookup_proposals += l_prop;
      mst.lookup_accepted += l_acc;
      p->mtp.lookup.observe_outcome(matched_n[i], l_prop, l_acc);
    } else if (prompt_lookup_on) {
      p->mtp.lookup.tick_fallback_step();
    }
    mst.lookup_index_bytes = p->mtp.lookup.memory_bytes();
    mst.lookup_work_ms = p->mtp.lookup.work_ms();

    if (tested_k_i > 0u && mtp_runner_.config().adaptive_k) {
      const uint32_t obs_k =
          outs[i].hit_stop_token
              ? std::max<uint32_t>(
                    1u, std::min<uint32_t>(tested_k_i,
                                           static_cast<uint32_t>(outs[i].emitted.size())))
              : tested_k_i;
      const uint32_t obs_acc = std::min(outs[i].raw_accepted_k, obs_k);
      mst.current_k = p->mtp.adaptive.observe(obs_k, obs_acc, s.seq_len);
    } else {
      mst.current_k = mtp_runner_.config().clamped_k();
    }

    if (s.id == bound_slot_) {
      recurrent_live_ = false;
      state_.token_history() = s.history;
      state_.set_seq_len(s.seq_len);
      mtp_runner_.load_slot_state(s.mtp);
    }
  }

  if (use_depth_alloc) {
    const float total_step_ms = std::max(1e-3f, static_cast<float>(total_step_ms_d));
    float total_emitted_f = 0.0f;
    for (uint32_t i = 0u; i < M; ++i) {
      total_emitted_f += static_cast<float>(outs[i].emitted.size());
      if (neural_drafted_n[i] > 0u && draft_obs_n[i] > 0u) {
        const uint32_t cal_n = std::min<uint32_t>(
            std::min(draft_obs_n[i], neural_drafted_n[i]), static_cast<uint32_t>(v21::KMAX));
        if (cal_n > 0u) {
          ext->v21_slot_state[slot_of[i]->id].cal.update(
              draft_pmax[i], draft_pi[i], static_cast<int>(cal_n));
        }
      }
    }
    ext->v35_prices.update(static_cast<int>(M), total_emitted_f, total_step_ms);
  } else if (use_v21) {
    const float total_step_ms = std::max(1e-3f, static_cast<float>(total_step_ms_d));
    float total_emitted_f = 0.0f;
    float emitted_per_seq[Qwen4MtpRunner::kMaxBatchRows] = {};
    for (uint32_t i = 0u; i < M; ++i) {
      const float em_i = static_cast<float>(outs[i].emitted.size());
      emitted_per_seq[i] = em_i;
      total_emitted_f += em_i;
      if (neural_drafted_n[i] > 0u && draft_obs_n[i] > 0u) {
        const uint32_t cal_n = std::min<uint32_t>(
            std::min(draft_obs_n[i], neural_drafted_n[i]), static_cast<uint32_t>(v21::KMAX));
        if (cal_n > 0u) {
          ext->v21_slot_state[slot_of[i]->id].cal.update(
              draft_pmax[i], draft_pi[i], static_cast<int>(cal_n));
        }
      }
    }
    ext->v21_batch_rate[M].update(total_emitted_f, total_step_ms);
    ext->v21_fairness.observe_batch(
        ext->v21_cost, v21_slot_ids, emitted_per_seq, static_cast<int>(M), total_step_ms);
  }

  for (uint32_t orig = 0u; orig < M; ++orig) {
    caller_outs[orig] = std::move(outs_canon[spec_canon.orig_to_canon[orig]]);
  }
  hist_guard.committed = true;
  ++slot_stats_.batched_steps;
  return Result<void>::Ok();
#endif
}

// ============================================================================
// Host RAM recurrent checkpoints & prefix restore
// ============================================================================

void PrefixCheckpointCache::clear() noexcept {
  entries_.clear();
  lru_clock_ = 0;
}

void PrefixCheckpointCache::set_capacity(size_t max_entries) {
  max_entries_ = max_entries > 0u ? max_entries : 1u;
  while (entries_.size() > max_entries_) {
    evict_one(nullptr);
  }
}

void PrefixCheckpointCache::evict_one(const PrefixCheckpoint* incoming) {
  if (entries_.empty()) return;

  struct NodeView {
    const std::vector<uint32_t>* tokens = nullptr;
    uint32_t pos = 0;
    bool interior = false;
    uint64_t recency = 0;
  };
  const size_t n = entries_.size();
  std::vector<NodeView> nodes;
  nodes.reserve(n + (incoming ? 1u : 0u));
  for (const auto& e : entries_) {
    nodes.push_back(NodeView{&e.tokens, e.pos, e.interior, e.last_used_seq});
  }
  if (incoming != nullptr && incoming->pos > 0u && incoming->tokens.size() == incoming->pos) {
    nodes.push_back(NodeView{&incoming->tokens, incoming->pos, incoming->interior, lru_clock_ + 1u});
  }
  const size_t m = nodes.size();

  // Sort node indices lexicographically once and compute adjacent LCPs (`adj_lcp[r]`) so leaf
  // detection, pairwise LCP queries, and ancestor chain extraction all run in O(M) integer ops
  // without O(M^2 * L) repeated scans over 180K-500K token histories.
  std::vector<size_t> order(m);
  for (size_t i = 0u; i < m; ++i) order[i] = i;
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) noexcept {
    const auto& ta = *nodes[a].tokens;
    const auto& tb = *nodes[b].tokens;
    const size_t lim = std::min(ta.size(), tb.size());
    size_t k = 0u;
    while (k < lim && ta[k] == tb[k]) ++k;
    if (k < lim) return ta[k] < tb[k];
    if (ta.size() != tb.size()) return ta.size() < tb.size();
    return a < b;
  });

  std::vector<uint32_t> adj_lcp(m > 1u ? m - 1u : 0u, 0u);
  for (size_t r = 0u; r + 1u < m; ++r) {
    const auto& ta = *nodes[order[r]].tokens;
    const auto& tb = *nodes[order[r + 1u]].tokens;
    const size_t lim = std::min(ta.size(), tb.size());
    size_t k = 0u;
    while (k < lim && ta[k] == tb[k]) ++k;
    adj_lcp[r] = static_cast<uint32_t>(k);
  }

  auto pair_lcp_by_rank = [&](size_t ra, size_t rb) noexcept -> uint32_t {
    if (ra == rb) return nodes[order[ra]].pos;
    if (ra > rb) std::swap(ra, rb);
    uint32_t mn = adj_lcp[ra];
    for (size_t k = ra + 1u; k < rb; ++k) {
      if (adj_lcp[k] < mn) mn = adj_lcp[k];
    }
    return mn;
  };

  // Identify leaves (maximal token-prefix chains) across `entries_ U {incoming}` in O(1) per rank:
  // in lexicographic order, any strict extension of `order[r]` must sit immediately at `r + 1`.
  std::vector<size_t> leaf_ranks;
  leaf_ranks.reserve(m);
  for (size_t r = 0u; r < m; ++r) {
    if (r + 1u == m || adj_lcp[r] < nodes[order[r]].pos) {
      leaf_ranks.push_back(r);
    }
  }

  // Subtree-fair Min-Max-LCP selection caps protected leaves at `max(1, max_entries_ / 3)` (16 for
  // capacity=48) so one chatty agent's abandoned `<think>` twigs never crowd out an idle sibling
  // conversation or fill 100% of slots with protected markers.
  const size_t max_lineages = std::max<size_t>(1u, max_entries_ / 3u);
  std::vector<size_t> active_leaf_ranks;
  if (leaf_ranks.size() <= max_lineages) {
    active_leaf_ranks = leaf_ranks;
  } else {
    active_leaf_ranks.reserve(max_lineages);
    std::vector<uint8_t> picked(leaf_ranks.size(), 0u);
    size_t first_idx = 0u;
    for (size_t i = 1u; i < leaf_ranks.size(); ++i) {
      if (nodes[order[leaf_ranks[i]]].recency > nodes[order[leaf_ranks[first_idx]]].recency) {
        first_idx = i;
      }
    }
    picked[first_idx] = 1u;
    active_leaf_ranks.push_back(leaf_ranks[first_idx]);
    std::vector<uint32_t> max_lcp(leaf_ranks.size(), 0u);
    for (size_t i = 0u; i < leaf_ranks.size(); ++i) {
      if (!picked[i]) max_lcp[i] = pair_lcp_by_rank(leaf_ranks[i], leaf_ranks[first_idx]);
    }
    while (active_leaf_ranks.size() < max_lineages) {
      size_t best_i = leaf_ranks.size();
      for (size_t i = 0u; i < leaf_ranks.size(); ++i) {
        if (picked[i]) continue;
        if (best_i == leaf_ranks.size() || max_lcp[i] < max_lcp[best_i] ||
            (max_lcp[i] == max_lcp[best_i] &&
             nodes[order[leaf_ranks[i]]].recency > nodes[order[leaf_ranks[best_i]]].recency)) {
          best_i = i;
        }
      }
      if (best_i == leaf_ranks.size()) break;
      picked[best_i] = 1u;
      active_leaf_ranks.push_back(leaf_ranks[best_i]);
      for (size_t i = 0u; i < leaf_ranks.size(); ++i) {
        if (!picked[i]) {
          max_lcp[i] = std::max(max_lcp[i], pair_lcp_by_rank(leaf_ranks[i], leaf_ranks[best_i]));
        }
      }
    }
  }

  // Along each active lineage, protect its deepest tip plus the 2 deepest non-interior turn
  // boundaries (`t` and `t-1`, falling back to the 2 deepest overall if < 2 turn boundaries exist).
  // Walking `j` down from `r - 1` to `0` with `running_lcp` yields the exact ancestor chain in
  // strictly descending `pos` order in O(M) integer ops.
  std::vector<uint8_t> protected_entry(n, 0u);
  std::vector<size_t> chain;
  chain.reserve(m);
  for (size_t r : active_leaf_ranks) {
    chain.clear();
    const size_t leaf_idx = order[r];
    chain.push_back(leaf_idx);
    uint32_t running_lcp = nodes[leaf_idx].pos;
    for (size_t j = r; j-- > 0u;) {
      running_lcp = std::min(running_lcp, adj_lcp[j]);
      const size_t cand = order[j];
      if (nodes[cand].pos < nodes[leaf_idx].pos && nodes[cand].pos <= running_lcp) {
        chain.push_back(cand);
      }
    }
    size_t protected_on_chain = 0u;
    if (chain[0] < n) protected_entry[chain[0]] = 1u;
    ++protected_on_chain;
    size_t turn_boundaries = 0u;
    for (size_t idx : chain) {
      if (!nodes[idx].interior) {
        if (idx < n) protected_entry[idx] = 1u;
        if (idx != chain[0]) ++protected_on_chain;
        if (++turn_boundaries >= 2u) break;
      }
    }
    for (size_t idx : chain) {
      if (protected_on_chain >= 2u) break;
      if (idx != chain[0]) {
        if (idx < n) protected_entry[idx] = 1u;
        ++protected_on_chain;
      }
    }
  }

  auto pick_lru = [&](bool require_unpinned, bool require_unprotected, int interior_filter) {
    size_t victim = n;
    for (size_t i = 0u; i < n; ++i) {
      if (require_unpinned && entries_[i].pinned) continue;
      if (require_unprotected && protected_entry[i]) continue;
      if (interior_filter == 1 && !entries_[i].interior) continue;
      if (interior_filter == 0 && entries_[i].interior) continue;
      if (victim == n || entries_[i].last_used_seq < entries_[victim].last_used_seq) {
        victim = i;
      }
    }
    return victim;
  };

  size_t victim = pick_lru(/*require_unpinned=*/true, /*require_unprotected=*/true, /*interior=*/1);
  if (victim == n) {
    victim = pick_lru(/*require_unpinned=*/true, /*require_unprotected=*/true, /*interior=*/0);
  }
  if (victim == n) {
    victim = pick_lru(/*require_unpinned=*/true, /*require_unprotected=*/false, /*interior=*/1);
  }
  if (victim == n) {
    victim = pick_lru(/*require_unpinned=*/true, /*require_unprotected=*/false, /*interior=*/0);
  }
  if (victim == n) {
    victim = pick_lru(/*require_unpinned=*/false, /*require_unprotected=*/false, /*interior=*/-1);
  }
  if (victim < n) {
    entries_.erase(entries_.begin() + static_cast<ptrdiff_t>(victim));
  }
}

void PrefixCheckpointCache::save(PrefixCheckpoint cp) {
  if (cp.pos == 0u || cp.tokens.size() != cp.pos) return;
  for (auto& existing : entries_) {
    // V08: same tokens and another image is another entry, never an overwrite.
    if (existing.pos == cp.pos && existing.tokens == cp.tokens &&
        arcjet::vision::same_span_query(existing.vision, cp.vision)) {
      if (cp.pinned) existing.pinned = true;
      if (!cp.interior) existing.interior = false;
      existing.last_used_seq = ++lru_clock_;
      if (!cp.recurrent_arena_host.empty()) {
        existing.recurrent_arena_host = std::move(cp.recurrent_arena_host);
        existing.dn_conv_pos = std::move(cp.dn_conv_pos);
        existing.engram_conv_pos = cp.engram_conv_pos;
        existing.dtype = cp.dtype;
        existing.fp32_arena_bytes = cp.fp32_arena_bytes;
        existing.bf16_spans = std::move(cp.bf16_spans);
      }
      return;
    }
  }
  while (entries_.size() >= max_entries_) {
    evict_one(&cp);
  }
  cp.last_used_seq = ++lru_clock_;
  entries_.push_back(std::move(cp));
}

const PrefixCheckpoint* PrefixCheckpointCache::find_best(const std::vector<uint32_t>& new_tokens,
                                                         uint32_t lcp, uint32_t align_mod,
                                                         const arcjet::vision::SpanQuery& req_vision) {
  const uint32_t clamped_lcp =
      std::min<uint32_t>(lcp, static_cast<uint32_t>(new_tokens.size()));
  const uint32_t mod = (align_mod > 1u) ? align_mod : 1u;
  PrefixCheckpoint* best = nullptr;
  for (auto& cp : entries_) {
    if (cp.pos > 0u && cp.pos <= clamped_lcp && (cp.pos % mod) == 0u &&
        cp.tokens.size() == cp.pos &&
        std::equal(cp.tokens.begin(), cp.tokens.end(), new_tokens.begin()) &&
        arcjet::vision::prefix_reusable(cp.vision, req_vision, cp.pos)) {
      if (!best || cp.pos > best->pos) {
        best = &cp;
      }
    }
  }
  if (best) {
    best->last_used_seq = ++lru_clock_;
  }
  return best;
}

bool PrefixCheckpointCache::touch_at(uint32_t pos,
                                     const std::vector<uint32_t>& tokens,
                                     bool pin_if_found,
                                     bool promote_turn_boundary,
                                     const arcjet::vision::SpanQuery& req_vision) {
  if (pos == 0u || tokens.size() < pos) return false;
  for (auto& cp : entries_) {
    if (cp.pos == pos && cp.tokens.size() == pos &&
        std::equal(cp.tokens.begin(), cp.tokens.end(), tokens.begin()) &&
        arcjet::vision::prefix_reusable(cp.vision, req_vision, pos)) {
      if (pin_if_found) cp.pinned = true;
      if (promote_turn_boundary || pin_if_found) cp.interior = false;
      cp.last_used_seq = ++lru_clock_;
      return true;
    }
  }
  return false;
}

void PrefixCheckpointCache::invalidate_after(uint32_t pos) {
  entries_.erase(std::remove_if(entries_.begin(), entries_.end(),
                                [pos](const PrefixCheckpoint& cp) { return cp.pos > pos; }),
                 entries_.end());
}

void PrefixCheckpointCache::retain_matching_prefix(const std::vector<uint32_t>& history,
                                                   uint32_t max_pos,
                                                   const arcjet::vision::SpanQuery& vision) {
  entries_.erase(std::remove_if(entries_.begin(), entries_.end(),
                                [&](const PrefixCheckpoint& cp) {
                                  return cp.pos > max_pos || cp.pos > history.size() ||
                                         cp.tokens.size() != cp.pos ||
                                         !std::equal(cp.tokens.begin(), cp.tokens.end(),
                                                     history.begin()) ||
                                         // V08: the rows now hold `vision`; an entry computed from
                                         // other pictures no longer describes them.
                                         !arcjet::vision::prefix_reusable(cp.vision, vision, cp.pos);
                                }),
                 entries_.end());
}

void PrefixCheckpointCache::retain_pairable(const std::vector<PrefixLineage>& lineages) {
  entries_.erase(std::remove_if(entries_.begin(), entries_.end(),
                                [&](const PrefixCheckpoint& cp) {
                                  if (cp.tokens.size() != cp.pos) return true;
                                  for (const auto& lin : lineages) {
                                    if (lin.history != nullptr && lin.seq_len >= cp.pos &&
                                        lin.history->size() >= cp.pos &&
                                        std::equal(cp.tokens.begin(), cp.tokens.end(),
                                                   lin.history->begin()) &&
                                        // V08: the lineage's rows were computed from its own
                                        // pictures; only an entry that agrees pairs with them.
                                        arcjet::vision::prefix_reusable(cp.vision, lin.vision,
                                                                        cp.pos)) {
                                      return false;
                                    }
                                  }
                                  return true;
                                }),
                 entries_.end());
}

uint32_t PrefixCheckpointCache::peek_best_pos(const std::vector<uint32_t>& new_tokens, uint32_t lcp,
                                              uint32_t align_mod,
                                              const arcjet::vision::SpanQuery& req_vision) const {
  const uint32_t clamped = std::min<uint32_t>(lcp, static_cast<uint32_t>(new_tokens.size()));
  const uint32_t mod = (align_mod > 1u) ? align_mod : 1u;
  uint32_t best = 0u;
  for (const auto& cp : entries_) {
    if (cp.pos > best && cp.pos <= clamped && (cp.pos % mod) == 0u && cp.tokens.size() == cp.pos &&
        std::equal(cp.tokens.begin(), cp.tokens.end(), new_tokens.begin()) &&
        arcjet::vision::prefix_reusable(cp.vision, req_vision, cp.pos)) {
      best = cp.pos;
    }
  }
  return best;
}

uint64_t PrefixCheckpointCache::total_host_bytes() const noexcept {
  uint64_t total = 0;
  for (const auto& cp : entries_) {
    total += cp.recurrent_arena_host.size();
  }
  return total;
}

void Qwen4Runner::maybe_save_prompt_end_checkpoint() {
  if (!loaded_ || prefill_.active) return;
  if (max_slots_ > 1u) {
    const int idx = slot_index(bound_slot_);
    if (idx < 0) return;
    ConversationSlot& s = slots_[static_cast<size_t>(idx)];
    if (!s.prompt_end_cp_pending) return;
    s.prompt_end_cp_pending = false;
  } else {
    if (!prompt_end_checkpoint_pending_) return;
    prompt_end_checkpoint_pending_ = false;
  }
  if (!recurrent_live_) return;
  const uint32_t pos = state_.seq_len();
  if (pos == 0u || state_.token_history().size() < pos) return;
  const uint32_t last_cp =
      prefix_cache_.peek_best_pos(state_.token_history(), pos, 1u, live_vision_);
  if (plan_turn_boundary_checkpoint_pos(pos, last_cp, 1u) == 0u) return;
  (void)save_prefix_checkpoint(/*pinned=*/false, /*allow_unaligned_turn_boundary=*/true);
}

Result<void> Qwen4Runner::save_prefix_checkpoint(bool pinned,
                                                 bool allow_unaligned_turn_boundary) {
  if (!loaded_) {
    return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "Qwen4Runner not loaded");
  }
  if (const char* env_cp = std::getenv("ARCJET_PREFIX_CHECKPOINTS");
      env_cp != nullptr && env_cp[0] != '\0') {
    prefix_cache_.set_capacity(configured_prefix_checkpoints());
  }
  const uint32_t pos = state_.seq_len();
  if (pos == 0u || state_.token_history().size() < pos) {
    return Result<void>::Ok();
  }
  if (!may_checkpoint_at(live_vision_, pos)) return Result<void>::Ok();  // V08: inside an image
  // When Qwen4 uses DeltaNet C=32 WY + Xe GEMM Split-K (M>=64), keep checkpoints on 64-token
  // boundaries so suffix prefill executes identical WY sub-chunks & Split-K paths to full
  // unsplit prefill (bit-exact parity across W4_XE / IQ4_XS / Q6_K without INT8 rounding drift).
  if (uses_chunk64_prefill_align() && pos >= kPrefixChunkAlign &&
      (pos % kPrefixChunkAlign) != 0u && !allow_unaligned_turn_boundary) {
    return Result<void>::Ok();
  }
  bool is_interior_stop = false;
  if (prefill_.active && !pinned && pos != prefill_.total) {
    const uint32_t end_cp =
        prefix_end_checkpoint(prefill_.total, state_.max_chunk(), prefill_.align64, kPrefixChunkAlign);
    const uint32_t stride = configured_interior_checkpoint_stride();
    if (stride >= kPrefixChunkAlign && pos != end_cp && (pos % stride) == 0u) {
      // Tag automatic 8K interior grid stops (no `<|im_end|>` chat boundary in the alignment window)
      // so eviction drops interior milestones ahead of active-lineage `t` / `t-1` turn boundaries.
      // Scan `prefill_.tokens` (which holds the full prompt during `prefill_continue`, whereas
      // `state_.token_history()` only holds `[0, pos)`), starting at `pos - 2` to catch `<|im_end|>\n`.
      const auto& toks = (prefill_.tokens.size() >= static_cast<size_t>(pos))
                             ? prefill_.tokens
                             : state_.token_history();
      const size_t lo = (pos >= 2u) ? static_cast<size_t>(pos - 2u) : 0u;
      const size_t hi =
          std::min<size_t>(toks.size(), static_cast<size_t>(pos) + kPrefixChunkAlign);
      bool has_turn_end = false;
      for (size_t k = lo; k < hi; ++k) {
        if (toks[k] == Qwen4Config::im_end_token_id) {
          has_turn_end = true;
          break;
        }
      }
      is_interior_stop = !has_turn_end;
    }
  }
  // Deduplicate without re-downloading the recurrent arena when already cached.
  if (prefix_cache_.touch_at(pos, state_.token_history(), /*pin_if_found=*/pinned,
                             /*promote_turn_boundary=*/!is_interior_stop, live_vision_)) {
    return Result<void>::Ok();
  }

  // ADR-0003 headroom guard before allocating a new host-RAM checkpoint buffer (~33 MiB BF16 /
  // ~63 MiB FP32, plus transient FP32 download staging when BF16 encoding is active).
  // When `state_.deltanet_state_bf16()` is already enabled on-device, the recurrent arena is
  // already compact (~33.2 MiB with BF16 SSM + FP32 conv states), so download and store verbatim.
  const CheckpointDType cp_dtype = configured_checkpoint_dtype();
  const bool need_host_bf16_encode =
      !state_.deltanet_state_bf16() && cp_dtype == CheckpointDType::Bf16;
  const uint64_t arena_bytes = state_.recurrent_arena_bytes();
  const uint64_t staging_headroom = need_host_bf16_encode ? (2u * arena_bytes) : arena_bytes;
  if (arena_bytes > 0u) {
    auto hr = allocator_.check_host_headroom(staging_headroom);
    if (!hr.ok()) {
      // Non-fatal: skip saving this checkpoint cleanly rather than risking host OOM.
      return Result<void>::Ok();
    }
  }

  // Ticket 14: MTP ping-pong may hold the authoritative DeltaNet S in its shadow arena; the
  // checkpoint must capture the state arena, so hand authority back before downloading.
  {
    auto nr = mtp_runner_.normalize_recurrent_state();
    if (!nr.ok()) return nr;
  }

  PrefixCheckpoint cp = start_ram_checkpoint(state_.token_history(), pos, live_vision_);
  cp.pinned = pinned;
  cp.interior = is_interior_stop;
  const uint32_t L = weights_.config().num_hidden_layers;
  if (need_host_bf16_encode && arena_bytes >= sizeof(float)) {
    std::vector<uint8_t> raw_fp32(static_cast<size_t>(arena_bytes));
    auto r = allocator_.download_from_device(raw_fp32.data(), state_.recurrent_arena_dev(),
                                             state_.recurrent_arena_bytes());
    if (!r.ok()) return r;
    const auto& cfg = weights_.config();
    const size_t ssm_layer_bytes = static_cast<size_t>(cfg.deltanet_num_v_heads) *
                                   cfg.deltanet_head_k_dim * cfg.deltanet_head_v_dim *
                                   sizeof(float);
    const auto* arena_base = static_cast<const uint8_t*>(state_.recurrent_arena_dev());
    std::vector<CheckpointBf16Span> ssm_spans;
    if (arena_base != nullptr && ssm_layer_bytes > 0u) {
      ssm_spans.reserve(L);
      for (uint32_t l = 0; l < L && l < state_.deltanet_states().size(); ++l) {
        if (weights_.layers()[l].is_qsa || state_.deltanet_states()[l].ssm_state == nullptr) {
          continue;
        }
        const auto* ssm_ptr = reinterpret_cast<const uint8_t*>(state_.deltanet_states()[l].ssm_state);
        if (ssm_ptr >= arena_base) {
          const size_t off = static_cast<size_t>(ssm_ptr - arena_base);
          if (off <= raw_fp32.size() && ssm_layer_bytes <= (raw_fp32.size() - off)) {
            ssm_spans.push_back(CheckpointBf16Span{off, ssm_layer_bytes});
          }
        }
      }
    }
    if (!ssm_spans.empty()) {
      cp.encode_fp32_spans(raw_fp32.data(), raw_fp32.size(), CheckpointDType::Bf16,
                           std::move(ssm_spans));
    } else {
      cp.encode_fp32(raw_fp32.data(), raw_fp32.size(), CheckpointDType::Bf16, 0u);
    }
  } else {
    cp.dtype = CheckpointDType::Fp32;
    cp.fp32_arena_bytes = static_cast<size_t>(arena_bytes);
    cp.recurrent_arena_host.resize(static_cast<size_t>(arena_bytes));
    auto r = allocator_.download_from_device(cp.recurrent_arena_host.data(),
                                             state_.recurrent_arena_dev(),
                                             state_.recurrent_arena_bytes());
    if (!r.ok()) return r;
  }

  cp.dn_conv_pos.resize(L, 0u);
  for (uint32_t l = 0; l < L; ++l) {
    if (!weights_.layers()[l].is_qsa) {
      cp.dn_conv_pos[l] = state_.deltanet_states()[l].conv_pos;
    }
  }
  cp.engram_conv_pos = state_.engram_conv_pos();
  prefix_cache_.save(std::move(cp));
  return Result<void>::Ok();
}

Result<uint32_t> Qwen4Runner::restore_best_prefix_checkpoint(
    const std::vector<uint32_t>& new_tokens) {
  if (!loaded_) {
    return Result<uint32_t>::Err(ErrorCode::INTERNAL_ERROR, "Qwen4Runner not loaded");
  }
  last_verify_.slot_id = -1;
  last_verify_.commit_n = 0;
  last_ssd_restored_tokens_ = 0u;
  last_ssd_restore_ms_ = 0.0;
  last_ssd_restore_bytes_ = 0u;
  last_ssd_mtp_slots_restored_ = 0u;
  // V08: the request's images. `live_vision_` describes what the bound rows hold right now; the
  // shared prefix stops where the two disagree and never inside an image.
  const arcjet::vision::SpanQuery req_vision =
      arcjet::vision::make_span_query(new_tokens.data(), new_tokens.size(), request_spans_);
  auto reset_miss = [&]() -> Result<uint32_t> {
    // Ticket 32a: with conversation slots a miss resets only the bound slot (other conversations and
    // their checkpoints stay); with slots off this is exactly the old full reset.
    auto r = (max_slots_ > 1u) ? reset_bound_slot() : reset();
    if (!r.ok()) return Result<uint32_t>::Err(r.error(), r.message());
    live_vision_ = req_vision;  // V08: the rows are about to be this request's
    return Result<uint32_t>::Ok(0u);
  };
  if (new_tokens.size() > static_cast<size_t>(state_.max_seq_len())) {
    return Result<uint32_t>::Err(ErrorCode::OUT_OF_MEMORY, "Sequence length exceeds allocated context");
  }
  if (new_tokens.size() <= 1u) return reset_miss();

  const uint32_t total_len = static_cast<uint32_t>(new_tokens.size());
  // Always leave at least 1 uncached suffix token so forward_chunk computes fresh logits and
  // initializes MTP's h_backbone_last_dev_ & mtp_seq_len_. Keep `aligned_max_reuse` for 64-aligned
  // checkpoints (chunk parity), while allowing `unaligned_max_reuse = total_len - 1` strictly for
  // zero-copy exact live hits and exact unaligned turn-boundary / pre-<think> checkpoints.
  const SlotReuseLimits lim =
      compute_slot_reuse_limits(total_len, state_.max_chunk(), uses_chunk64_prefill_align());
  if (lim.unaligned_max_reuse == 0u) return reset_miss();

  // RAM tier candidate: live GPU state (zero-copy) or a host recurrent checkpoint <= lcp.
  const RamRestorePlan ram = plan_ram_restore(
      prefix_cache_, PrefixLineage{&state_.token_history(), state_.seq_len(), live_vision_},
      recurrent_live_, new_tokens, req_vision, lim);

  // Case 3 (SSD Cold-Tier Hit): only when it reuses strictly more tokens than RAM.
  if (has_disk_cache()) {
    const SsdRestorePlan ssd = plan_ssd_restore(*disk_cache_, new_tokens, request_spans_, lim, ram);
    if (ssd.restore) {
      live_vision_ = req_vision;  // V08: the entry was matched against the request's images
      auto rs = ssd.turn_boundary ? restore_from_disk_turn_boundary(ssd.match, new_tokens)
                                  : restore_from_disk(ssd.match, new_tokens);
      if (rs.ok()) return rs;
      // Device KV/recurrent state may be partially overwritten: never reuse it. Full recompute.
      std::fprintf(stderr, "[arcjet-ssd-cache] restore failed (miss, full prefill): %s\n",
                   rs.message().c_str());
      return reset_miss();
    }
  }

  if (ram.live_hit) {
    // V08: the entry is touched for the request's pictures, not for whatever the bound rows held.
    (void)touch_live_hit_checkpoint(prefix_cache_, ram.pos, state_.token_history(), req_vision);
    {
      auto nr = mtp_runner_.normalize_recurrent_state();
      if (!nr.ok()) return Result<uint32_t>::Err(nr.error(), nr.message());
    }
    mtp_runner_.restore_prompt_kv(ram.pos, ram.lcp_unaligned);
    mtp_runner_.sync_eagle3_to_pos(ram.pos);
    live_vision_ = req_vision;  // V08
    return Result<uint32_t>::Ok(ram.pos);
  }
  const PrefixCheckpoint* ram_best = ram.checkpoint;
  if (!ram_best) return reset_miss();

  const uint32_t restore_pos = ram_best->pos;
  const std::vector<uint8_t> fp32_blob = ram_best->materialize_fp32();
  if (fp32_blob.size() != static_cast<size_t>(state_.recurrent_arena_bytes())) {
    return Result<uint32_t>::Err(ErrorCode::INTERNAL_ERROR,
                                 "PrefixCheckpoint materialized FP32 size mismatch");
  }
  mtp_runner_.discard_shadow_authority();
  auto r = allocator_.upload_to_device(state_.recurrent_arena_dev(), fp32_blob.data(),
                                       fp32_blob.size());
  if (!r.ok()) return Result<uint32_t>::Err(r.error(), r.message());

  const uint32_t L = weights_.config().num_hidden_layers;
  for (uint32_t l = 0; l < L; ++l) {
    if (!weights_.layers()[l].is_qsa && l < ram_best->dn_conv_pos.size()) {
      state_.deltanet_states()[l].conv_pos = ram_best->dn_conv_pos[l];
    }
  }
  state_.engram_conv_pos() = ram_best->engram_conv_pos;
  state_.set_seq_len(restore_pos);
  state_.token_history().resize(restore_pos);
  // V08: the rows are this request's from here on (the restored checkpoint matched its pictures),
  // so the pairing check below sees the right pictures.
  live_vision_ = req_vision;

  if (max_slots_ > 1u) {
    gc_checkpoints();
  } else {
    prefix_cache_.invalidate_after(restore_pos);
  }

  mtp_runner_.restore_prompt_kv(restore_pos, ram.lcp_unaligned);
  mtp_runner_.sync_eagle3_to_pos(restore_pos);
  return Result<uint32_t>::Ok(restore_pos);
}

Result<uint32_t> Qwen4Runner::restore_from_disk_turn_boundary(
    const runtime::PrefixDiskMatch& m,
    const std::vector<uint32_t>& new_tokens) {
  ensure_disk_cache_ready();
  const auto t0 = std::chrono::steady_clock::now();
  const uint32_t p = m.pos;
  bound_disk_chain().clear();  // rows [0, p) are replaced by the restored blocks
  // Ticket 02 (v1.6): exact turn-boundary snapshots may be unaligned (not 64-multiple).
  const uint32_t L = weights_.config().num_hidden_layers;
  const uint32_t kpool_r = (weights_.config().indexer_compress_ratio > 0u)
                               ? weights_.config().indexer_compress_ratio
                               : 4u;
  std::vector<runtime::PrefixDiskSection> secs;
  std::vector<uint8_t*> bases;
  disk_sections(p, &secs, &bases);

  // An entry stores the Backbone's QSA sections and, when it was written with the MTP prompt
  // pass on and a complete MTP history, four more (the MTP layer's K, V, Indexer raw-K, pooled
  // Indexer-K). `restore()` needs the exact section count, so the request is shaped by what the
  // entry stores; anything else is refused before the first device write (a miss).
  const size_t n_main = secs.size();
  if (m.sections != n_main && m.sections != n_main + kMtpPromptKvDiskSections) {
    return Result<uint32_t>::Err(ErrorCode::CORRUPT_FORMAT,
                                 "SSD entry section count does not match this engine");
  }
  const bool entry_has_mtp = (m.sections == n_main + kMtpPromptKvDiskSections);
  const bool mtp_wanted = ssd_mtp_rows_ && mtp_runner_.is_ready() && mtp_runner_.prompt_kv_enabled();
  const MtpPromptKvDiskRestorePlan mtp_plan =
      plan_mtp_prompt_kv_disk_restore(mtp_wanted, entry_has_mtp, p, kpool_r);
  MtpPromptKvDiskView mtp_views[kMtpPromptKvDiskSections];
  const bool restore_mtp = mtp_plan.restore && mtp_runner_.prompt_kv_disk_views(mtp_views);
  if (entry_has_mtp) {
    // Slot p-1 pairs with the token AT p, which the lookup never compared: rows [0, p-1) only.
    mtp_disk_sections(restore_mtp ? mtp_plan.rows.slots : 0u,
                      restore_mtp ? mtp_plan.rows.pool_rows : 0u, &secs);
    for (uint32_t k = 0; k < kMtpPromptKvDiskSections; ++k) {
      bases.push_back(restore_mtp ? mtp_views[k].base : nullptr);
    }
  }
  std::vector<uint64_t> rows(secs.size());
  for (size_t i = 0; i < secs.size(); ++i) rows[i] = secs[i].rows;

  auto batch_sink = [&](const runtime::PrefixDiskCopySlice* slices, size_t count) -> Result<void> {
    if (count == 0u) return Result<void>::Ok();
    std::vector<runtime::CopyRegion> regions;
    regions.reserve(count);
    for (size_t i = 0u; i < count; ++i) {
      const uint32_t sec = slices[i].section;
      const uint64_t off = slices[i].byte_offset;
      const size_t len = slices[i].len;
      if (sec >= bases.size() || bases[sec] == nullptr ||
          off + len > secs[sec].rows * secs[sec].row_bytes) {
        return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "SSD restore section out of range");
      }
      if (len > 0u) {
        regions.push_back(runtime::CopyRegion{bases[sec] + off, slices[i].data, len});
      }
    }
    if (regions.empty()) return Result<void>::Ok();
    if (ctx_.is_initialized()) {
      return ctx_.copy_regions_sync(regions);
    }
    for (const auto& reg : regions) {
      auto ur = allocator_.upload_to_device(reg.dst, reg.src, reg.bytes);
      if (!ur.ok()) return ur;
    }
    return Result<void>::Ok();
  };
  // The MTP arena is zeroed BEFORE its rows are uploaded (it is all zero beyond the restored
  // slots, which is the state `finish_disk_restore` records). A failed restore falls back to
  // reset_miss() in the caller, which zeroes it again.
  mtp_runner_.reset();
  // Ticket 14: the recurrent arena is overwritten from the SSD snapshot below; the ping-pong shadow
  // (if authoritative) is dead, exactly as in the RAM rewind path.
  mtp_runner_.discard_shadow_authority();
  runtime::PrefixDiskSnapshot snap{};
  auto r = disk_cache_->restore_batched(m, rows, batch_sink, snap);
  if (!r.ok()) return Result<uint32_t>::Err(r.error(), r.message());
  if (snap.pos != p || snap.blob.size() != state_.recurrent_arena_bytes() ||
      snap.meta.size() != static_cast<size_t>(L) + 1u) {
    return Result<uint32_t>::Err(ErrorCode::CORRUPT_FORMAT, "SSD snapshot geometry mismatch");
  }
  r = allocator_.upload_to_device(state_.recurrent_arena_dev(), snap.blob.data(), snap.blob.size());
  if (!r.ok()) return Result<uint32_t>::Err(r.error(), r.message());
  for (uint32_t l = 0; l < L; ++l) {
    if (!weights_.layers()[l].is_qsa) state_.deltanet_states()[l].conv_pos = snap.meta[l];
  }
  state_.engram_conv_pos() = snap.meta[L];
  state_.set_seq_len(p);
  state_.token_history().assign(new_tokens.begin(),
                                new_tokens.begin() + static_cast<ptrdiff_t>(p));
  // Ticket 52 (v1.4): Rebuild optional INT8 indexer & HISA superpool auxiliary caches for [0, p)
  // after SSD restore so prefill turns never read uninitialized VRAM.
  const uint32_t restored_pools = p / kpool_r;
  const uint32_t restored_super = restored_pools / 16u;
  state_.reset_qsa_indexer_aux_watermarks(0u, 0u);
  if (ctx_.is_initialized() && (qsa_indexer_i8_ || qsa_hisa_) && restored_pools > 0u) {
    const uint32_t idx_hd = weights_.indexer_head_dim();
    auto cr = ctx_.reset_cmd_list();
    if (!cr.ok()) return Result<uint32_t>::Err(cr.error(), cr.message());
    xe::XeExecContext aux_exec = exec_;
    aux_exec.cmd_list = ctx_.primary_cmd_list();
    aux_exec.auto_barrier = true;
    bool launched_any = false;
    for (uint32_t l = 0u; l < L; ++l) {
      if (!weights_.layers()[l].is_qsa) continue;
      auto& qs = state_.qsa_states()[l];
      if (qsa_indexer_i8_ && qs.idx_k_pool_i8 != nullptr && qs.idx_k_pool != nullptr) {
        cr = xe::seq::qsa_indexer_k_pool_i8(aux_exec, qs.idx_k_pool, qs.idx_k_pool_i8,
                                            qs.idx_k_pool_scale_fp16, 0u, restored_pools, idx_hd);
        if (!cr.ok()) return Result<uint32_t>::Err(cr.error(), cr.message());
        launched_any = true;
      }
      if (qsa_hisa_ && qs.super_k_fp16 != nullptr && qs.idx_k_pool != nullptr &&
          restored_super > 0u) {
        cr = xe::seq::qsa_hisa_build_superpool(aux_exec, qs.idx_k_pool, qs.super_k_fp16,
                                               qs.super_rmax, 0u, restored_super, idx_hd);
        if (!cr.ok()) return Result<uint32_t>::Err(cr.error(), cr.message());
        launched_any = true;
      }
    }
    if (launched_any) {
      cr = ctx_.submit_and_sync();
      if (!cr.ok()) return Result<uint32_t>::Err(cr.error(), cr.message());
      state_.reset_qsa_indexer_aux_watermarks(qsa_indexer_i8_ ? restored_pools : 0u,
                                              qsa_hisa_ ? restored_super : 0u);
    }
  }
  // RAM checkpoints that disagree with the restored KV rows are no longer valid (ticket 32a: unless
  // another resident conversation still holds their rows).
  if (max_slots_ > 1u) {
    gc_checkpoints();
  } else {
    prefix_cache_.retain_matching_prefix(state_.token_history(), p, live_vision_);
  }
  // Keep the restored snapshot in RAM so later rewinds in this conversation stay in RAM.
  if (allocator_.check_host_headroom(snap.blob.size()).ok()) {
    prefix_cache_.save(make_restored_ram_checkpoint(state_.token_history(), p,
                                                    std::move(snap.blob), snap.meta, L,
                                                    live_vision_));
  }
  const uint32_t mtp_slots = restore_mtp ? mtp_plan.rows.slots : 0u;
  mtp_runner_.finish_disk_restore(p, mtp_slots);
  mtp_runner_.sync_eagle3_to_pos(p);
  last_ssd_mtp_slots_restored_ = mtp_slots;
  if (!restore_mtp && mtp_runner_.is_ready() && ssd_mtp_rows_ && mtp_runner_.prompt_kv_enabled()) {
    std::fprintf(stderr,
                 "[arcjet-ssd-cache] MTP rows not restored (%s): main KV restored to %u tokens, "
                 "the MTP layer's history for that prefix stays empty\n",
                 mtp_plan.restore ? "MTP arena unavailable" : mtp_plan.reason, p);
  }
  last_ssd_restored_tokens_ = p;
  last_ssd_restore_bytes_ = disk_cache_->stats().last_restore_bytes;
  last_ssd_restore_ms_ =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return Result<uint32_t>::Ok(p);
}


Result<void> Qwen4Runner::capture_turn_boundary_to_disk() {
  if (!loaded_ || !has_disk_cache() || !disk_cache_) return Result<void>::Ok();
  ensure_disk_cache_ready();
  const auto& hist = state_.token_history();
  const uint32_t live = std::min<uint32_t>(state_.seq_len(), static_cast<uint32_t>(hist.size()));
  if (live == 0u) return Result<void>::Ok();
  const uint32_t kpool_c = (weights_.config().indexer_compress_ratio > 0u)
                               ? weights_.config().indexer_compress_ratio
                               : 4u;
  // V08: one host function owns the capture decision (candidate rule, pictures, "already
  // covered"). This path writes exact turn boundaries, which need not be kpool-aligned.
  const DiskCapturePlan plan = plan_disk_capture(
      prefix_cache_.entries(), hist, live, live_vision_, state_.recurrent_arena_bytes(), kpool_c,
      /*require_kpool_aligned=*/false, kMaxDiskSnapshotsPerEntry, disk_cache_.get());
  if (plan.empty() || plan.covered) return Result<void>::Ok();
  const std::vector<const PrefixCheckpoint*>& chosen = plan.chosen;
  const uint32_t P = plan.pos;
  runtime::PrefixDiskWriteJob job{};
  key_disk_job(plan, hist, &job);
  CaptureLayout lay{};
  disk_sections(P, &job.sections, &lay.bases);
  const size_t n_main_sections = job.sections.size();
  uint32_t mtp_valid_slots = 0u;
  uint32_t mtp_valid_pool = 0u;
  if (mtp_runner_.is_ready() && ssd_mtp_rows_) {
    const MtpPromptKvDiskCapturePlan cap = plan_mtp_prompt_kv_disk_capture(
        mtp_runner_.prompt_kv_enabled(), mtp_runner_.prompt_hist_ok(), P,
        mtp_runner_.mtp_seq_len());
    MtpPromptKvDiskView views[kMtpPromptKvDiskSections];
    if (cap.include && mtp_runner_.prompt_kv_disk_views(views)) {
      mtp_disk_sections(P, (P + kpool_c - 1u) / kpool_c, &job.sections);
      for (uint32_t k = 0; k < kMtpPromptKvDiskSections; ++k) lay.bases.push_back(views[k].base);
      mtp_valid_slots = cap.valid_slots;
      mtp_valid_pool = mtp_prompt_kv_disk_zero_ranges(cap.valid_slots, kpool_c).pool_lo;
    }
  }
  lay.n_main = n_main_sections;
  lay.n_sections = static_cast<uint32_t>(job.sections.size());
  lay.mtp_valid_slots = mtp_valid_slots;
  lay.mtp_valid_pool = mtp_valid_pool;
  lay.capture_pos = P;
  uint64_t kv_bytes = 0;
  for (const auto& sct : job.sections) kv_bytes += sct.row_bytes * sct.rows;
  // Ticket 02 (v1.6) cold-review fix: check host RAM headroom BEFORE materializing the fp32
  // recurrent snapshots (up to 4 x ~63 MiB), and remove the arbitrary 256 MiB KV bail-out so
  // long-context (100K-300K) unaligned turn boundaries still reach the SSD Cold Tier. The single
  // guard covers the KV host staging buffer + all snapshot FP32 copies (CODING_STANDARDS §1.3).
  const uint64_t snap_bytes =
      static_cast<uint64_t>(chosen.size()) * state_.recurrent_arena_bytes();
  if (snap_bytes > std::numeric_limits<uint64_t>::max() - kv_bytes) return Result<void>::Ok();
  if (!allocator_.check_host_headroom(kv_bytes + snap_bytes).ok()) {
    std::fprintf(stderr,
                 "[arcjet-ssd-cache] turn-boundary capture skipped: host RAM headroom (%llu MiB)\n",
                 static_cast<unsigned long long>((kv_bytes + snap_bytes) >> 20));
    return Result<void>::Ok();
  }
  const uint32_t L = weights_.config().num_hidden_layers;
  for (const auto* cp : chosen) {
    runtime::PrefixDiskSnapshot snap{};
    snap.pos = cp->pos;
    snap.meta.assign(static_cast<size_t>(L) + 1u, 0u);
    for (uint32_t l = 0u; l < L && l < cp->dn_conv_pos.size(); ++l) snap.meta[l] = cp->dn_conv_pos[l];
    snap.meta[L] = cp->engram_conv_pos;
    snap.blob = cp->materialize_fp32();
    if (snap.blob.size() != state_.recurrent_arena_bytes()) return Result<void>::Ok();
    job.snapshots.push_back(std::move(snap));
  }
  auto dl = download_capture_data(lay, &job);
  if (!dl.ok()) return dl;
  if (job.tokens.empty()) return Result<void>::Ok();
  // Unaligned P may end inside an incomplete Indexer-K pool row (P % kpool != 0): only complete
  // P / kpool pooled rows depend on tokens < P. Zero the trailing incomplete-row bytes (stale
  // VRAM) in the host staging copy so the content-addressed block hash is deterministic and
  // restore only relies on complete pooled blocks (tail < 4 tokens is not pooled yet).
  if ((P % kpool_c) != 0u && !job.section_data.empty()) {
    uint64_t off = 0u;
    for (const auto& sct : job.sections) {
      const uint64_t n = sct.row_bytes * sct.rows;
      uint64_t zoff = 0u, zlen = 0u;
      if (turn_boundary_incomplete_pool_row(P, sct.row_bytes, sct.rows, sct.tokens_per_row,
                                            &zoff, &zlen) &&
          zoff + zlen <= n && off + n <= job.section_data.size()) {
        std::memset(job.section_data.data() + static_cast<ptrdiff_t>(off + zoff), 0,
                    static_cast<size_t>(zlen));
      }
      off += n;
    }
  }
  (void)disk_cache_->submit(std::move(job));
  return Result<void>::Ok();
}

}  // namespace arcjet::models::qwen4
