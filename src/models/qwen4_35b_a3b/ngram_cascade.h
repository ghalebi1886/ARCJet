#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "arcjet/xe_dispatch.h"
#include "xe_token_select.h"

namespace arcjet::models::qwen4 {

/// Hard node cap matching `TreeWY` (`kMaxTreeNodes = 16`, `kDeltaNetTapeMaxRows = 16`).
inline constexpr uint32_t kDraftTreeMaxNodes = xe::seq::kDeltaNetTapeMaxRows;

/// Provenance of each node in a proposed speculative tree.
enum class DraftNodeSource : uint8_t {
  kRoot = 0,
  kMtpPrimary = 1,
  kEaglePrimary = 2,
  kEagleSecondary = 3,
  kNgramGraft = 4,
};

/// Which stage of the 3-stage N-gram cascade fired for a proposal.
enum class NgramStage : uint8_t {
  kNone = 0,
  kStage0PreMtp = 1,
  kStage15PostMtp = 2,
  kStage3LeafGraft = 3,
};

/// Zero-allocation `B <= 16` topological candidate tree proposal emitted by `Eagle3CpuDrafter`
/// and/or `NgramCascade`, directly consumable by ARCJet's `TreeWY` verifier and exact `TV == 0.0`
/// `verify_tree_stochastic_multicandidate`.
struct DraftTreeProposal {
  uint32_t active_b = 0u;
  std::array<uint32_t, kDraftTreeMaxNodes> tokens{};
  std::array<int8_t, kDraftTreeMaxNodes> parent{};
  std::array<uint8_t, kDraftTreeMaxNodes> depth{};
  std::array<uint16_t, kDraftTreeMaxNodes> ancestor_mask{};
  std::array<float, kDraftTreeMaxNodes> node_probs{};
  std::array<float, kDraftTreeMaxNodes> node_reach{};
  std::array<uint8_t, kDraftTreeMaxNodes> num_children{};
  std::array<std::array<uint8_t, 4>, kDraftTreeMaxNodes> children{};
  std::array<DraftNodeSource, kDraftTreeMaxNodes> source{};
  std::array<uint8_t, kDraftTreeMaxNodes> is_ngram{};

  /// Optional per-parent sparse neural draft distributions for `temp > 0` stochastic tree verify.
  std::array<xe::gemv::TokenSelectTopKOutput, kDraftTreeMaxNodes> node_draft_probs{};
  std::array<bool, kDraftTreeMaxNodes> node_has_neural_draft{};

  /// Packed `uint32_t` topology bitmasks compatible with `PreRecordedCmdList` mutable args.
  xe::seq::TreeTopologyPacked packed_topo{};

  bool is_tree = false;
  bool fast_root_used = false;
  uint32_t neural_nodes = 0u;
  uint32_t ngram_nodes = 0u;
  NgramStage cascade_stage = NgramStage::kNone;

  /// Reset to a single root node (`tokens[0] = root_token, parent[0] = -1, depth[0] = 0, mask = 1`).
  void reset_with_root(uint32_t root_token) noexcept;

  /// Append a child under `parent_idx` maintaining topological order, sibling uniqueness,
  /// `depth`, `ancestor_mask`, and `children`. Returns new node index or `-1` if full/duplicate.
  int add_node(uint32_t parent_idx,
               uint32_t token,
               float step_prob,
               float reach,
               DraftNodeSource src,
               bool ngram_flag) noexcept;

  /// Zero inactive tail masks/parents, pack `packed_topo`, and update `is_tree` / node counters.
  void finalize_topology() noexcept;
};

/// Configuration for the 3-stage hybrid N-gram cascade (Veltra `v5_lossless` thresholds).
struct NgramCascadeConfig {
  bool enabled = true;

  // EMA tracker (v1.8: start at 0.72 >= stage0_min_ema so cold-start code copies trigger Stage 0
  // immediately without false prose hits; 2 consecutive misses drop 0.72 -> 0.504 -> 0.3528 < 0.40).
  double initial_ema = 0.72;
  double hit_decay = 0.70;
  double miss_decay = 0.70;
  uint32_t recovery_cooldown_steps = 8u;
  double recovery_step_delta = 0.05;

  // Stage 0 (Pre-MTP Long Copy): ema >= 0.70, match >= 8 -> up to 14 verbatim tokens.
  double stage0_min_ema = 0.70;
  uint32_t stage0_min_match = 8u;
  uint32_t stage0_min_draft = 4u;
  uint32_t stage0_max_draft = 14u;

  // Stage 1.5 (Post-MTP Copy): mtp_p1 >= 0.45, ema >= 0.50, match >= 6, len >= 4 -> 1 + <=13 tok.
  float stage15_min_mtp_p1 = 0.45f;
  double stage15_min_ema = 0.50;
  uint32_t stage15_min_match = 6u;
  uint32_t stage15_min_ng_len = 4u;
  uint32_t stage15_max_total = 14u;
  uint32_t stage15_short_cap = 8u;

  // Stage 3 (Post-Tree Leaf Grafting): match >= 3, ema >= 0.40 -> +2..6 tokens onto deepest leaf.
  double stage3_min_ema = 0.40;
  uint32_t stage3_min_match = 3u;
  uint32_t stage3_min_graft = 2u;
  uint32_t stage3_max_graft = 6u;
  float stage3_min_reach = 0.0f;
};

/// Stack-allocated linear N-gram proposal emitted by Stage 0 or Stage 1.5 (zero heap allocations).
struct NgramProposal {
  std::array<uint32_t, kDraftTreeMaxNodes> tokens{};
  uint32_t len = 0u;
  uint32_t ngram_count = 0u;
  uint32_t match_len = 0u;
  uint32_t period = 0u;
  NgramStage stage = NgramStage::kNone;
};

/// Zero-steady-state-allocation 3-stage hybrid N-gram suffix index & EMA controller.
///
/// Pre-allocates a fixed circular token ring (`524,288` tokens = `2.0 MiB`) and 8-way MRU
/// generation-stamped 4-gram and 3-gram hash tables (`2 x 16,384 x 8 x 24 B = 6.0 MiB`) once at
/// construction. All hot-path operations (`feed_*`, `sync_history`, `propose_stage0`,
/// `propose_stage15`, `graft_tree_leaf`, `observe_ngram_outcome`, `tick_non_ngram_step`,
/// `on_phase_exit_think`, `reset`) allocate zero heap bytes.
class NgramCascade {
 public:
  static constexpr uint32_t kRingCapacity = 524288u;  // Power of 2 (covers 200K-524K context)
  static constexpr uint32_t kRingMask = kRingCapacity - 1u;
  static constexpr uint32_t kNumBuckets = 16384u;     // Power of 2
  static constexpr uint32_t kBucketMask = kNumBuckets - 1u;
  static constexpr uint32_t kWays = 8u;
  static constexpr uint32_t kMaxMatchLen = 64u;

  explicit NgramCascade(const NgramCascadeConfig& cfg = {});

  void set_config(const NgramCascadeConfig& cfg) noexcept { cfg_ = cfg; }
  const NgramCascadeConfig& config() const noexcept { return cfg_; }

  /// Reset token history, index visibility, and EMA to `cfg_.initial_ema` with zero heap allocs.
  void reset() noexcept;

  /// Append one committed token into the circular ring and update the 3-gram/4-gram MRU index.
  void feed_token(uint32_t token) noexcept;

  /// Append `count` committed tokens into the circular ring and index.
  void feed_tokens(const uint32_t* tokens, size_t count) noexcept;

  /// Synchronize the circular ring with committed history `history[0..len)` (incremental delta
  /// append when extending, clean O(1) reset + refill on divergence/rewind). Zero heap allocs.
  void sync_history(const uint32_t* history, size_t len) noexcept;

  /// Synchronize the circular ring with logical history `[prefix[0..prefix_len), tail_token]`
  /// without copying or mutating `prefix`. Bit-exact with `sync_history` over the concatenated
  /// sequence and guaranteed zero heap allocations at any context length (up to 524K+).
  void sync_history_with_tail(const uint32_t* prefix,
                              size_t prefix_len,
                              uint32_t tail_token) noexcept;

  uint64_t total_tokens() const noexcept { return total_tokens_; }
  double ema() const noexcept { return ema_; }
  void set_ema(double value) noexcept;
  uint64_t static_memory_bytes() const noexcept;

  /// Stage 0 (Pre-MTP Long Copy): returns up to `min(14, max_draft)` verbatim continuation tokens
  /// when `ema >= 0.70` and backward suffix match `>= 8`. Returns `len == 0` when not triggered.
  NgramProposal propose_stage0(uint32_t max_draft = 14u) const noexcept;

  /// Stage 1.5 (Post-MTP Copy): given `mtp_token` with confidence `mtp_p1 >= 0.45`, returns
  /// `[mtp_token, ng_0, ...]` (1 MTP + up to 13 N-gram tokens, total <= `min(14, max_draft)`) when
  /// `ema >= 0.50`, backward suffix match of `(history + mtp_token) >= 6`, and `ng_len >= 4`.
  NgramProposal propose_stage15(uint32_t mtp_token,
                                float mtp_p1,
                                uint32_t max_draft = 14u) const noexcept;

  /// Stage 3 (Post-Tree Leaf N-Gram Grafting): selects the deepest highest-reach leaf in `tree`
  /// and grafts `+2..6` suffix-matched linear tail tokens onto it when `ema >= 0.40` and
  /// `match >= 3`, respecting `tree.active_b <= min(kDraftTreeMaxNodes, max_total_nodes)`.
  /// Updates `parent`, `depth`, `ancestor_mask`, `children`, `num_children`, `is_ngram`, and
  /// `packed_topo` consistently. Returns the number of grafted tokens (`0` if not triggered).
  uint32_t graft_tree_leaf(DraftTreeProposal& tree,
                           uint32_t max_total_nodes = kDraftTreeMaxNodes) const noexcept;

  /// Update the online N-gram acceptance EMA after target verification.
  void observe_ngram_outcome(uint32_t ngram_drafted, uint32_t ngram_accepted) noexcept;

  /// Advance non-N-gram neural step counter so EMA recovers gently after `recovery_cooldown_steps`
  /// instead of remaining permanently frozen below `stage3_min_ema` after an early `<think>` miss.
  void tick_non_ngram_step() noexcept;

  /// Immediately restore EMA to `cfg_.initial_ema` when exiting a `<think>` reasoning block
  /// (`</think>`) so prose misses during thinking never block post-think code/tool copies.
  void on_phase_exit_think() noexcept;

  /// Build a valid linear `DraftTreeProposal` from a Stage 0 or Stage 1.5 `NgramProposal`.
  static void build_linear_proposal_tree(uint32_t root_token,
                                         const NgramProposal& prop,
                                         DraftTreeProposal& out) noexcept;

 private:
  struct BucketEntry {
    uint64_t tag = 0ULL;
    uint64_t end_pos = 0ULL;  // 1-indexed end position in token stream (continuation starts here)
    uint32_t gen = 0u;
    uint32_t pad = 0u;
  };

  struct MatchResult {
    uint64_t end_pos = 0ULL;
    uint32_t match_len = 0u;
    uint32_t period = 0u;
    bool found = false;
  };

  uint64_t ring_start() const noexcept {
    return (total_tokens_ > kRingCapacity) ? (total_tokens_ - kRingCapacity) : 0ULL;
  }

  uint32_t ring_at(uint64_t abs_pos) const noexcept {
    return ring_[static_cast<size_t>(abs_pos & kRingMask)];
  }

  void index_end_pos(uint64_t end_pos) noexcept;
  void insert_bucket(std::vector<BucketEntry>& table, uint64_t hash, uint64_t end_pos) noexcept;

  MatchResult find_best_match(const uint32_t* extra,
                              uint32_t extra_len,
                              uint32_t min_match,
                              bool allow_3gram,
                              uint32_t target_draft_len = 14u) const noexcept;

  uint32_t extract_continuation(const MatchResult& m,
                                const uint32_t* extra,
                                uint32_t extra_len,
                                uint32_t max_len,
                                uint32_t* out_tokens) const noexcept;

  NgramCascadeConfig cfg_{};
  double ema_ = 0.72;
  uint32_t non_ngram_steps_ = 0u;
  uint64_t total_tokens_ = 0ULL;
  uint32_t generation_ = 1u;
  std::vector<uint32_t> ring_;
  std::vector<BucketEntry> table3_;
  std::vector<BucketEntry> table4_;
};

}  // namespace arcjet::models::qwen4
