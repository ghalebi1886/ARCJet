#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace arcjet::models::qwen4 {

/// Parse `ARCJET_GLOBAL_SUFFIX_RING` (`1/true/on` -> true, `0/false/off` -> false,
/// unset/empty -> `default_val`, unrecognized -> one-time warning + `default_val`).
bool parse_global_suffix_env(bool default_val = false) noexcept;

/// Ticket 50 (v1.4): Parse `ARCJET_AGSPEC_SUFFIX` (`1/true/on` -> true [default], `0/false/off` -> false).
bool parse_agspec_suffix_env(bool default_val = true) noexcept;

/// v2.1 SPEC-4A: Parse `ARCJET_LOOKUP_8GRAM` (`1/true/on` -> true [default], `0/false/off` -> false).
bool parse_lookup_8gram_env(bool default_val = true) noexcept;

/// Runtime configuration for the zero-draft-cost CPU SuffixDecoding prompt-lookup proposer.
struct PromptLookupConfig {
  bool enabled = true;
  uint32_t min_ngram = 3u;  // Clamped to [2, 4]; default matches MtpConfig::lookup_min_ngram
  uint32_t max_ngram = 4u;  // Clamped to [min_ngram, 4]
  uint32_t min_draft = 1u;  // Minimum continuation tokens required to trigger a proposal
  /// Ticket 40: opt into the cross-request 1M-token `GlobalSuffixCorpus`. Defaults to `false` on
  /// raw struct construction so isolated unit tests never see cross-test pollution; enabled
  /// automatically when `ARCJET_GLOBAL_SUFFIX_RING=1` (default ON in `arcjet-server`).
  bool use_global_corpus = false;
  /// Ticket 50 (v1.4): `AgSpec` dual JSON-escaped / unified-diff shadow suffix indexing.
  bool agspec_shadow = true;
  uint32_t max_draft_len = 24u;
  /// v2.1 SPEC-4A: Long-context activation floor (tokens fed) for probing the 8-gram anchor table
  /// ahead of 4/3/2-gram lookup (default 8192 covers 8K-200K+ long-file contexts while preserving
  /// short-context 4-gram + cursor calibration; table8_ always indexes from token 8 onward).
  uint32_t anchor8_min_context = 8192u;

  uint32_t clamped_min_ngram() const noexcept {
    if (min_ngram < 2u) return 2u;
    if (min_ngram > 4u) return 4u;
    return min_ngram;
  }

  uint32_t clamped_max_ngram() const noexcept {
    const uint32_t lo = clamped_min_ngram();
    uint32_t hi = max_ngram;
    if (hi > 4u) hi = 4u;
    if (hi < lo) hi = lo;
    return hi;
  }

  uint32_t clamped_min_draft() const noexcept {
    return (min_draft < 1u) ? 1u : min_draft;
  }
};

/// Ticket 40: Thread-safe 1M-token cross-request circular response/prompt corpus (`4.0 MiB` ring +
/// `512 KiB` 4-gram 8-way index). Span boundaries are fenced with `kBoundaryToken` so concurrent
/// requests never form cross-span n-grams or bleed continuations across unrelated sessions.
class GlobalSuffixCorpus {
 public:
  static constexpr uint32_t kNgram = 4u;
  static constexpr uint32_t kCorpusCapacity = 1048576u;  // 1M tokens (4.0 MiB)
  static constexpr uint32_t kCorpusMask = kCorpusCapacity - 1u;
  static constexpr uint32_t kNumBuckets = 16384u;
  static constexpr uint32_t kBucketMask = kNumBuckets - 1u;
  static constexpr uint32_t kWays = 8u;
  static constexpr uint32_t kEmptySlot = ~0U;
  static constexpr uint32_t kBoundaryToken = ~0U;
  static constexpr uint32_t kMinCrossRequestExtension = 6u;

  struct MatchCandidate {
    uint32_t strict_ext = 0u;
    uint32_t tol_ext = 0u;
    uint32_t avail = 0u;
    uint32_t first_tok = 0u;
    uint32_t second_tok = ~0U;
    uint64_t recency = 0ULL;
    std::array<uint32_t, 32> preview{};
    uint32_t preview_len = 0u;
  };

  static GlobalSuffixCorpus& instance();

  void clear() noexcept;

  /// Publish a contiguous token span (`count > 4`) into the global circular corpus.
  /// Optional `index_from` skips indexing leading lookback-context 4-grams (`i < index_from`) while
  /// still writing them to the ring so backward extensions across batch boundaries stay intact
  /// without duplicating earlier 4-gram index entries.
  void publish(const uint32_t* tokens, size_t count, size_t index_from = 0u) noexcept;

  uint64_t total_published() const noexcept;

  /// Query up to `kWays` matching candidates for 4-gram `query[0..3]` whose backward extension
  /// against `local_tail` (`local_tail_len` tokens immediately preceding `query[3]`, ordered oldest
  /// to newest, ending with `query[0..2]`) is at least `min_strict_ext`. Copies up to `max_out_toks`
  /// (capped at 32) continuation tokens per candidate under the lock so callers need no second lock.
  uint32_t query(const uint32_t* query4,
                 const uint32_t* local_tail,
                 uint32_t local_tail_len,
                 uint32_t max_extension,
                 uint32_t min_strict_ext,
                 uint32_t max_out_toks,
                 MatchCandidate (&out_cands)[kWays]) const noexcept;

  /// Ticket 50 (v1.4): atomic persistence (magic + version + CRC32C, bounded <= 8 MiB).
  bool save(const std::string& path) const;
  bool load(const std::string& path);
  void snapshot(std::vector<uint32_t>& out, size_t max_tokens) const;

  /// Queries for an arbitrary token prefix `prefix[0..prefix_len)` inside the global ring.
  uint32_t query_prefix(const uint32_t* prefix,
                        size_t prefix_len,
                        uint32_t max_out_toks,
                        uint32_t* out_tokens,
                        uint32_t* match_len_out = nullptr) const noexcept;

 private:
  GlobalSuffixCorpus();

  mutable std::mutex mu_;
  std::vector<uint32_t> ring_;
  std::vector<uint32_t> tables_;
  uint64_t total_len_ = 0ULL;
};

/// Ticket 45a: Confidence-scored SuffixDecoding continuation proposal for hybrid `TreeWY`
/// candidate tree construction (`Branch B`, zero GPU draft cost).
struct SuffixBranchProposal {
  std::array<uint32_t, 8> tokens{};
  uint32_t len = 0u;        ///< Continuation length (0 = no match)
  uint32_t matched_n = 0u;  ///< Matched n-gram order (2..4)
  uint32_t extension = 0u;  ///< Strict backward extension length (>= matched_n)
  float score = 0.0f;       ///< Confidence score in [0, 1] (1.0 for Ouroboros; vote * min(1, ext/6))
};

/// v17 Ticket 03 (C1): per-call accounting for prefix-delta prompt ingestion.
struct PromptIngestStats {
  uint64_t tokens_seen = 0ULL;      ///< tokens in the prompt passed to this call
  uint64_t tokens_verified = 0ULL;  ///< leading tokens already indexed and confirmed identical
  uint64_t tokens_indexed = 0ULL;   ///< tokens actually fed into the ring + n-gram index
  uint64_t shadow_spans = 0ULL;     ///< AgSpec shadow spans synthesized from the delta
  uint64_t shadow_tokens = 0ULL;    ///< shadow tokens indexed from the delta
  bool rewound = false;             ///< true when indexed tokens had to be dropped first
  uint64_t rewind_tokens = 0ULL;    ///< indexed tokens dropped by that rewind
};

/// v1.9 Ticket 03: per-document accounting for workspace ingestion with AgSpec shadow views.
struct WorkspaceShadowStats {
  uint64_t raw_tokens = 0ULL;     ///< raw source tokens indexed
  uint64_t shadow_spans = 0ULL;   ///< AgSpec shadow spans synthesized (JSON, '+', '-', ' ', diff)
  uint64_t shadow_tokens = 0ULL;  ///< shadow tokens indexed across all synthesized spans
};

/// Strictly bounded-memory, zero-steady-state-allocation SuffixDecoding prompt-lookup proposer.
///
/// Maintains a fixed 524,288-token circular ring buffer (`2.0 MiB`) and 8-way MRU set-associative
/// hash tables for n-gram orders n = 2, 3, 4 (`3 x 16,384 x 8 x 4 B = 1.5 MiB`), totaling
/// `3,670,016` bytes (`3.50 MiB`) pre-allocated once at construction and never resized.
///
/// Scores candidates via backward extension (`up to kMaxExtension = 64`) + empirical continuation
/// frequency voting (`SuffixDecoding` / vLLM MRV2), optionally consults `GlobalSuffixCorpus`, and
/// prioritizes *Ouroboros* post-rejection verified tails (`record_verified_tail`).
class PromptLookupProposer {
 public:
  static constexpr uint32_t kMinNgram = 2u;
  static constexpr uint32_t kMaxNgram = 4u;
  static constexpr uint32_t kNumOrders = kMaxNgram - kMinNgram + 1u;  // 3 (n = 2, 3, 4)
  static constexpr uint32_t kRingCapacity = 524288u;                  // Power of 2 (2.0 MiB)
  static constexpr uint32_t kRingMask = kRingCapacity - 1u;
  static constexpr uint32_t kNumBuckets = 16384u;                     // Power of 2
  static constexpr uint32_t kBucketMask = kNumBuckets - 1u;
  static constexpr uint32_t kWays = 8u;
  static constexpr uint32_t kEmptySlot = ~0U;
  static constexpr uint64_t kEmptyPos = ~0ULL;
  static constexpr uint32_t kMaxExtension = 64u;
  static constexpr uint32_t kVerifiedTailCapacity = 64u;
  static constexpr uint32_t kMaxVerifiedEntries = 4u;
  static constexpr uint64_t kPublishBatchTokens = 256ULL;

  /// Ticket 50 (v1.4) + v17 Ticket 03 (C1): bounded `6.0 MiB` total AgSpec dual-format shadow memory
  /// (`4.0 MiB` shadow ring + `2.0 MiB` 64K-bucket 8-way 4-gram index, pre-allocated once on first
  /// shadow use; public so callers and tests can assert the memory ceiling).
  static constexpr uint32_t kShadowRingCapacity = 1048576u;  // 4.0 MiB shadow ring
  static constexpr uint32_t kShadowRingMask = kShadowRingCapacity - 1u;
  /// v17 Ticket 03 (C1): the shadow stream carries up to three projections (JSON-escaped, `+` and
  /// `-` diff) of the same prompt, so it holds ~3x the tokens the primary ring does. Its 4-gram
  /// table is widened to 4x the primary bucket count (`65,536 x 8 x 4 B = 2.0 MiB`, bringing total
  /// shadow memory to `6.0 MiB` vs the original `4.0 MiB` ring + `512 KiB` table) so a long agent
  /// session keeps roughly the same per-token retention the primary ring has, instead of evicting
  /// every older projection out of an 8-way bucket.
  static constexpr uint32_t kShadowNumBuckets = 65536u;
  static constexpr uint32_t kShadowBucketMask = kShadowNumBuckets - 1u;

  /// v2.1 SPEC-4A: 8-gram long-context anchor table (`32,768 x 4 x 4 B = 512 KiB`) queried ahead
  /// of 4/3/2-gram lookup so common 4-gram indentation collisions never evict unique long-file
  /// anchors in 32K-200K contexts (`total static RAM = 2.00 + 1.50 + 0.50 = 4.00 MiB`).
  static constexpr uint32_t kAnchor8Ngram = 8u;
  static constexpr uint32_t kAnchor8NumBuckets = 32768u;
  static constexpr uint32_t kAnchor8BucketMask = kAnchor8NumBuckets - 1u;
  static constexpr uint32_t kAnchor8Ways = 4u;
  static constexpr uint64_t kAnchor8TableBytes =
      static_cast<uint64_t>(kAnchor8NumBuckets) * kAnchor8Ways * sizeof(uint32_t);

  static constexpr uint64_t kStaticMemoryBytes =
      static_cast<uint64_t>(kRingCapacity) * sizeof(uint32_t) +
      static_cast<uint64_t>(kNumOrders) * kNumBuckets * kWays * sizeof(uint32_t) +
      static_cast<uint64_t>(kAnchor8NumBuckets) * kAnchor8Ways * sizeof(uint32_t);

  PromptLookupProposer();
  explicit PromptLookupProposer(const PromptLookupConfig& cfg);
  PromptLookupProposer(const PromptLookupProposer& other);
  PromptLookupProposer& operator=(const PromptLookupProposer& other) noexcept;
  PromptLookupProposer(PromptLookupProposer&& other) noexcept = default;
  PromptLookupProposer& operator=(PromptLookupProposer&& other) noexcept = default;

  /// v2.0 Speed Track S4: O(1) zero-copy swap for `park_host_state` / `unpark_host_state`
  /// (swaps 3.5+ MiB primary ring/tables and 6.0 MiB AgSpec shadow buffers by pointer with zero
  /// heap allocations and zero CPU memcpy).
  void swap(PromptLookupProposer& other) noexcept;

  /// Copy only lightweight runtime configuration and shadow piece-table hooks from `other`
  /// (used after `swap` during slot park so the runner's spare buffer retains its config/hooks).
  void copy_runtime_hooks_from(const PromptLookupProposer& other) noexcept;

  /// Populate missing shadow piece-table/encode hooks from `other` without altering `cfg_`
  /// (used on unpark if hooks were installed after the slot was originally parked).
  void inherit_missing_shadow_hooks_from(const PromptLookupProposer& other) noexcept;

  /// True iff the ring, hash tables, shadow ring, or prompt-delta anchor contain live state.
  bool has_indexed_data() const noexcept {
    return tables_dirty_ || table8_dirty_ || shadow_dirty_ || total_len_ > 0ULL ||
           shadow_len_ > 0ULL || prompt_synced_len_ > 0ULL;
  }

  const uint32_t* ring_data() const noexcept { return ring_.empty() ? nullptr : ring_.data(); }
  const uint32_t* tables_data() const noexcept {
    return tables_.empty() ? nullptr : tables_.data();
  }
  const uint32_t* anchor8_table_data() const noexcept {
    return table8_.empty() ? nullptr : table8_.data();
  }
  uint32_t last_matched_order() const noexcept { return last_matched_order_; }
  uint64_t anchor8_hits() const noexcept { return anchor8_hits_; }
  const std::vector<std::string>* shadow_piece_table() const noexcept {
    return shadow_id_to_piece_;
  }

  void set_config(const PromptLookupConfig& cfg) noexcept;
  const PromptLookupConfig& config() const noexcept { return cfg_; }

  /// Reset indexed positions, verified tails, cooldowns, and work counters without reallocating.
  void clear() noexcept;

  /// Append one committed token into the ring and update n = 2, 3, 4 MRU index buckets.
  void feed_token(uint32_t token) noexcept;

  /// Append a contiguous span of committed tokens into the ring and MRU index buckets.
  void feed_tokens(const uint32_t* tokens, size_t count) noexcept;

  /// Incrementally synchronize the ring with a committed token history buffer.
  /// Handles cold fill, incremental delta append, and rollback/rewind with zero heap allocs.
  void sync_to_history(const uint32_t* history, size_t len) noexcept;

  /// Ticket 50 (v1.4): Attach optional piece vocabulary + encoder callback for dual JSON/diff
  /// shadow suffix indexing (`0 GB/s` GPU DRAM, bounded `6.0 MiB` shadow ring + 4-gram index).
  using ShadowEncodeFn = std::function<bool(std::string_view, std::vector<uint32_t>*)>;
  void set_shadow_piece_table(const std::vector<std::string>* id_to_piece,
                              ShadowEncodeFn encode_fn);

  /// Ticket 50 (v1.4): Ingest a prompt/workspace token block into primary ring and, when
  /// `is_code_or_tool` + `agspec_shadow` are enabled, populate JSON-escaped & diff shadow rings.
  ///
  /// v17 Ticket 03 (C1): now prefix-delta aware. A growing multi-turn prompt only indexes the
  /// tokens that are not already in the ring; a prompt that diverges rewinds to the divergence
  /// point instead of re-indexing everything. See `ingest_prompt_prefix_delta` for the accounting.
  void ingest_prompt(const uint32_t* tokens, size_t count, bool is_code_or_tool = true);

  /// v1.9 Ticket 03: Ingest a raw workspace document (source file or unified diff) into the
  /// primary ring, synthesize AgSpec shadow views (JSON-escaped, '+', '-', ' ' unified-diff
  /// context lines, plus stripped-diff clean code when applicable), and optionally publish all
  /// spans to `GlobalSuffixCorpus`. Falls back to `shadow_encode_fn_` when `encode_fn` is empty.
  WorkspaceShadowStats add_workspace_document_with_shadows(
      std::string_view raw_text,
      const ShadowEncodeFn& encode_fn = {},
      bool publish_global = true);

  /// v17 Ticket 03 (C1): prefix-delta prompt ingestion with per-call accounting.
  ///
  /// The new prompt is compared against the stream the ring already holds, starting at the
  /// position where the previously ingested prompt began. Every leading token that matches is
  /// already indexed and is skipped; the first mismatch (or the end of the prompt) decides where
  /// indexing resumes. Tokens appended after the previous ingest (a generated answer fed through
  /// `feed_token`/`feed_tokens`) are part of that stream, so a next-turn prompt that contains the
  /// answer is recognized as a pure extension and indexes only its new tail.
  ///
  /// Cost: the common prefix is confirmed with a bounded sequential compare (no hashing, no
  /// re-index) and the indexing work is O(delta). Shadow (JSON-escaped / diff) synthesis covers
  /// the whole delta in <= 256 KiB fenced chunks, using reusable scratch buffers, so repeated turns
  /// allocate nothing once capacity is reserved.
  PromptIngestStats ingest_prompt_prefix_delta(const uint32_t* tokens,
                                               size_t count,
                                               bool is_code_or_tool = true);

  /// Accounting of the most recent `ingest_prompt_prefix_delta` / `ingest_prompt` call.
  const PromptIngestStats& last_ingest() const noexcept { return last_ingest_; }

  /// Leading tokens of the last ingested prompt that are currently indexed and verifiable.
  uint64_t indexed_prompt_len() const noexcept { return prompt_synced_len_; }

  /// Bytes held by the bounded AgSpec shadow ring + its 4-gram table (0 before first shadow use).
  uint64_t shadow_memory_bytes() const noexcept {
    return static_cast<uint64_t>(shadow_ring_.capacity()) * sizeof(uint32_t) +
           static_cast<uint64_t>(shadow_table_.capacity()) * sizeof(uint32_t);
  }

  /// Ticket 50 (v1.4): Prefix-based lookup checking local, shadow, and global corpora.
  uint32_t propose(const uint32_t* prefix,
                   size_t prefix_len,
                   uint32_t* out_tokens,
                   uint32_t* match_len_out = nullptr,
                   uint32_t max_draft = 24u) noexcept;

  /// Ticket 50 (v1.4): Atomic temp+rename corpus persistence (<= 8 MiB, magic+version+CRC32C).
  bool save_global_corpus(const std::string& path) const;
  bool load_global_corpus(const std::string& path);

  /// Ticket 40: Publish a contiguous span of tokens into the thread-safe `GlobalSuffixCorpus`.
  static void publish_to_global_corpus(const uint32_t* toks, size_t n) noexcept;

  /// Ticket 40 (*Ouroboros*): Cache a post-rejection target-verified token phrase (`[head, c0, ...]`,
  /// bounded to 64 tokens, zero heap allocations). Checked first by `propose()` and `propose_long()`
  /// when `cur_token` matches the phrase head (or an aligned interior position).
  void record_verified_tail(const uint32_t* verified_tokens, uint32_t count) noexcept;

  /// Query longest-match-first (`max_ngram .. min_ngram`) for the suffix ending with `cur_token`,
  /// ranking exact n-gram matches by projected usable draft length
  /// (`min(take, floor(4 * ext / 3))`), then take, backward extension (`up to kMaxExtension = 64`),
  /// empirical continuation frequency vote, locality, and recency. Ticket 23: prevents a newer
  /// max-extension occurrence with tiny `avail` from shadowing an older full-draft occurrence.
  uint32_t propose(uint32_t cur_token,
                   uint32_t max_draft,
                   uint32_t* out_tokens,
                   uint32_t* matched_n_out = nullptr) noexcept;

  /// Wide copy-block query: scores candidates across the 8-way bucket, `follow_cont_` continuation
  /// anchor, and optional `GlobalSuffixCorpus` by projected usable continuation length
  /// `min(take, floor(4 * strict / 3))` (the largest rung that `copy_min_extension(L) = ceil(3L/4)`
  /// accepts), tie-breaking by take, strict/tol backward extension, continuation frequency, local
  /// origin, and recency. Ticket 23: unlocks wide copy-block from short/medium repetitive history.
  uint32_t propose_long(uint32_t cur_token,
                        uint32_t max_len,
                        uint32_t* out_tokens,
                        uint32_t* extension_out = nullptr,
                        uint32_t* matched_n_out = nullptr) noexcept;

  /// Ticket 45a: Side-effect-free confidence-scored SuffixDecoding branch query for hybrid
  /// `MTP Subtree + Suffix Branch` construction (`max_len` clamped to `<= 8`).
  SuffixBranchProposal propose_branch(uint32_t cur_token, uint32_t max_len = 5u) noexcept;

  /// Update per-order reject backoff from a verified lookup proposal.
  void observe_outcome(uint32_t matched_n, uint32_t proposed, uint32_t accepted) noexcept;

  /// Advance cooldown timers on neural MTP fallback steps so cooled orders can recover later.
  void tick_fallback_step() noexcept;

  uint64_t total_fed() const noexcept { return total_len_; }
  uint64_t window_start() const noexcept {
    const uint64_t ring_floor = (total_len_ > kRingCapacity) ? (total_len_ - kRingCapacity) : 0ULL;
    return std::max(ring_valid_floor_, ring_floor);
  }
  uint64_t memory_bytes() const noexcept {
    return static_cast<uint64_t>(ring_.capacity()) * sizeof(uint32_t) +
           static_cast<uint64_t>(tables_.capacity()) * sizeof(uint32_t) +
           static_cast<uint64_t>(table8_.capacity()) * sizeof(uint32_t);
  }
  uint64_t anchor8_memory_bytes() const noexcept {
    return static_cast<uint64_t>(table8_.capacity()) * sizeof(uint32_t);
  }
  double work_ms() const noexcept { return static_cast<double>(work_ns_) * 1e-6; }
  uint64_t work_ns() const noexcept { return work_ns_; }
  void reset_work_counters() noexcept { work_ns_ = 0ULL; }

  static inline uint64_t mix64(uint64_t x) noexcept {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
  }

  static inline uint64_t hash_ngram(const uint32_t* toks, uint32_t n) noexcept {
    uint64_t h = 0x9e3779b97f4a7c15ULL ^ static_cast<uint64_t>(n);
    for (uint32_t i = 0u; i < n; ++i) {
      h = mix64(h ^ (static_cast<uint64_t>(toks[i]) + 0x9e3779b97f4a7c15ULL));
    }
    return h;
  }

  static inline uint64_t hash_ngram8(const uint32_t* toks) noexcept {
    uint64_t h = 0x9e3779b97f4a7c15ULL ^ 8ULL;
    for (uint32_t i = 0u; i < 4u; ++i) {
      const uint64_t pair64 = static_cast<uint64_t>(toks[2u * i]) |
                              (static_cast<uint64_t>(toks[2u * i + 1u]) << 32u);
      h = mix64(h ^ (pair64 + 0x9e3779b97f4a7c15ULL));
    }
    return h;
  }

 private:
  struct VerifiedTailEntry {
    std::array<uint32_t, kVerifiedTailCapacity> toks{};
    uint64_t origin_len = 0ULL;
    uint32_t len = 0u;
    bool valid = false;
  };

  inline uint32_t* bucket_ptr(uint32_t order_idx, uint32_t bucket) noexcept {
    return tables_.data() +
           (static_cast<size_t>(order_idx) * kNumBuckets + bucket) * kWays;
  }

  inline const uint32_t* bucket_ptr(uint32_t order_idx, uint32_t bucket) const noexcept {
    return tables_.data() +
           (static_cast<size_t>(order_idx) * kNumBuckets + bucket) * kWays;
  }

  inline uint32_t* anchor8_bucket_ptr(uint32_t bucket) noexcept {
    return table8_.data() + static_cast<size_t>(bucket) * kAnchor8Ways;
  }

  inline const uint32_t* anchor8_bucket_ptr(uint32_t bucket) const noexcept {
    return table8_.data() + static_cast<size_t>(bucket) * kAnchor8Ways;
  }

  inline bool anchor8_probe_active() const noexcept {
    const uint64_t min_ctx =
        static_cast<uint64_t>(cfg_.anchor8_min_context > (kAnchor8Ngram - 1u)
                                  ? cfg_.anchor8_min_context
                                  : (kAnchor8Ngram - 1u));
    return anchor8_enabled_ && !table8_.empty() && total_len_ >= min_ctx;
  }

  static inline uint64_t decode_slot(uint32_t slot,
                                     uint64_t total_len,
                                     uint64_t win_start,
                                     uint32_t capacity) noexcept {
    if (slot == kEmptySlot || total_len == 0ULL) return kEmptyPos;
    if (total_len <= 0xFFFFFFFFULL) {
      const uint64_t m = static_cast<uint64_t>(slot);
      return (m >= win_start && m < total_len) ? m : kEmptyPos;
    }
    const uint32_t delta = static_cast<uint32_t>(total_len) - slot;
    if (delta == 0u || delta > capacity) return kEmptyPos;
    const uint64_t m = total_len - static_cast<uint64_t>(delta);
    return (m >= win_start) ? m : kEmptyPos;
  }

  bool global_corpus_active() const noexcept;
  void maybe_publish_batched(bool force_flush) noexcept;
  /// v17 Ticket 03 (C1): drop every index entry whose n-gram ends at or after `pos` and cut the
  /// stream back to `pos`. Per bucket the MRU shift keeps positions descending, so the purge is a
  /// front-pop plus a stable compaction and most buckets exit after one `decode_slot`.
  void truncate_index_from(uint64_t pos) noexcept;
  /// v17 Ticket 03 (C1): synthesize the AgSpec shadow spans for an ingested delta, in bounded
  /// chunks, into reusable scratch buffers (zero steady-state allocation).
  void ingest_shadow_delta(const uint32_t* tokens, size_t count, PromptIngestStats& st);
  void reset_prompt_tracking() noexcept {
    prompt_base_ = 0ULL;
    prompt_token_offset_ = 0ULL;
    prompt_synced_len_ = 0ULL;
  }
  uint32_t try_propose_verified_tail(uint32_t cur_token,
                                     uint32_t min_avail,
                                     uint32_t max_out,
                                     uint32_t* out_tokens,
                                     uint32_t* ext_out) noexcept;
  void feed_token_unchecked(uint32_t token) noexcept;

  // V05: the unfiltered proposers. Every public entry point cuts the draft at the first media
  // placeholder id (ADR-0010 section 3), so no caller can ever receive one.
  uint32_t propose_prefix_impl(const uint32_t* prefix,
                               size_t prefix_len,
                               uint32_t* out_tokens,
                               uint32_t* match_len_out,
                               uint32_t max_draft) noexcept;
  uint32_t propose_impl(uint32_t cur_token,
                        uint32_t max_draft,
                        uint32_t* out_tokens,
                        uint32_t* matched_n_out) noexcept;
  uint32_t propose_long_impl(uint32_t cur_token,
                             uint32_t max_len,
                             uint32_t* out_tokens,
                             uint32_t* extension_out,
                             uint32_t* matched_n_out) noexcept;
  SuffixBranchProposal propose_branch_impl(uint32_t cur_token, uint32_t max_len) noexcept;

  PromptLookupConfig cfg_{};
  std::vector<uint32_t> ring_;
  std::vector<uint32_t> tables_;
  std::vector<uint32_t> table8_;
  uint64_t total_len_ = 0ULL;
  uint64_t ring_valid_floor_ = 0ULL;
  uint64_t published_len_ = 0ULL;
  uint64_t work_ns_ = 0ULL;
  std::array<uint32_t, kNumOrders> cooldown_{};
  std::array<uint32_t, kNumOrders> consecutive_rejects_{};
  bool follow_valid_ = false;
  uint64_t follow_cont_ = 0ULL;
  uint64_t follow_e_ = 0ULL;
  std::array<VerifiedTailEntry, kMaxVerifiedEntries> verified_tails_{};
  uint32_t verified_tail_head_ = 0u;
  int32_t last_verified_slot_ = -1;
  uint32_t last_verified_off_ = 0u;
  bool last_step_was_verified_tail_ = false;
  bool last_step_was_anchor8_ = false;
  uint32_t last_matched_order_ = 0u;
  uint64_t anchor8_hits_ = 0ULL;

  // Ticket 50 (v1.4) + v17 Ticket 03: Bounded 6.0 MiB AgSpec dual-format shadow ring + table.
  const std::vector<std::string>* shadow_id_to_piece_ = nullptr;
  std::shared_ptr<const ShadowEncodeFn> shadow_encode_fn_;
  std::vector<uint32_t> shadow_ring_;
  std::vector<uint32_t> shadow_table_;  // 4-gram index: kShadowNumBuckets * kWays (2.0 MiB)
  uint64_t shadow_len_ = 0ULL;
  /// v17 Ticket 03 (C1): reusable shadow scratch (capacity retained across turns, never resized in
  /// steady state) and prefix-delta prompt bookkeeping.
  std::string shadow_raw_scratch_;
  std::string shadow_text_scratch_;
  std::vector<uint32_t> shadow_tok_scratch_;
  uint64_t prompt_base_ = 0ULL;          ///< stream position where the last ingested prompt began
  uint64_t prompt_token_offset_ = 0ULL;  ///< caller prompt index corresponding to `prompt_base_`
  uint64_t prompt_synced_len_ = 0ULL;    ///< leading prompt tokens indexed at `prompt_base_`
  PromptIngestStats last_ingest_{};
  bool tables_dirty_ = false;
  bool table8_dirty_ = false;
  bool shadow_dirty_ = false;
  bool anchor8_enabled_ = true;
  void ensure_shadow_alloc();
  void feed_shadow_span(const uint32_t* toks, size_t n);
  uint32_t query_shadow_prefix(const uint32_t* prefix,
                               size_t prefix_len,
                               uint32_t max_draft,
                               uint32_t* out_tokens,
                               uint32_t* match_len_out) const noexcept;
  uint32_t query_shadow_candidates(const uint32_t* query4,
                                   const uint32_t* local_tail,
                                   uint32_t local_tail_len,
                                   uint32_t max_extension,
                                   uint32_t max_out_toks,
                                   GlobalSuffixCorpus::MatchCandidate (&out_cands)[kWays]) const noexcept;
};

/// v1.9 Ticket 03: Standalone workspace document shadow indexer for `/admin/index-workspace`.
/// Encodes `raw_text` plus AgSpec shadow projections (JSON-escaped, '+', '-', ' ' unified-diff
/// context lines, plus stripped-diff clean code when applicable) in bounded <= 256 KiB chunks and
/// delivers each span to `sink` (defaults to `GlobalSuffixCorpus::instance().publish(...)`).
WorkspaceShadowStats add_workspace_document_with_shadows(
    std::string_view raw_text,
    const PromptLookupProposer::ShadowEncodeFn& encode_fn,
    const std::function<void(const uint32_t*, size_t)>& sink = {});

}  // namespace arcjet::models::qwen4
