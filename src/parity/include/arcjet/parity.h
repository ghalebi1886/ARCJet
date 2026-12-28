#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "arcjet/types.h"

namespace arcjet::parity {

/// Magic header for `.ajdump` v1 binary activation/logit dump files.
inline constexpr char kAjdumpMagic[8] = {'A', 'J', 'D', 'P', '\0', '\0', '\0', '\1'};
inline constexpr uint32_t kAjdumpVersion = 1;

/// Numerical comparison metrics for a single tensor pair.
struct TensorMetrics {
  double cosine_similarity = 0.0;
  double max_abs_err = 0.0;
  double rmse = 0.0;
  double l2_rel_err = 0.0;
  uint64_t ref_nan_count = 0;
  uint64_t ref_inf_count = 0;
  uint64_t cand_nan_count = 0;
  uint64_t cand_inf_count = 0;
  bool zero_norm_ref = false;
  bool zero_norm_cand = false;
  bool top1_agree = true;
  double top5_overlap = 1.0;
  bool size_mismatch = false;
  size_t num_elements = 0;

  bool has_nan_or_inf() const noexcept {
    return (ref_nan_count + ref_inf_count + cand_nan_count + cand_inf_count) > 0;
  }

  bool has_zero_norm() const noexcept { return zero_norm_ref || zero_norm_cand; }
};

/// Per-tensor parity evaluation result.
struct TensorComparison {
  int32_t step = 0;
  std::string name;
  std::array<uint64_t, 4> shape{1, 1, 1, 1};
  TensorMetrics metrics;
  bool passed = false;
  std::string fail_reason;
};

/// Greedy token sequence comparison result.
struct TokenSeqComparison {
  size_t ref_count = 0;
  size_t cand_count = 0;
  size_t compared_count = 0;
  size_t exact_matches = 0;
  double match_rate = 0.0;
  int64_t first_divergence_index = -1;
  int32_t ref_token_at_divergence = 0;
  int32_t cand_token_at_divergence = 0;
  bool passed = false;
  std::string fail_reason;
};

/// Gate thresholds for Parity Gate (G1).
struct ParityThresholds {
  double min_cosine = 0.999;
  double min_top1_rate = 0.98;
  bool reject_zero_norm = true;
};

/// Full parity comparison report across all tensors and greedy token sequences.
struct ParityReport {
  std::string ref_source;
  std::string cand_source;
  ParityThresholds thresholds;
  std::vector<TensorComparison> tensors;
  TokenSeqComparison tokens;
  bool has_tokens = false;
  double min_observed_cosine = 1.0;
  double max_observed_abs_err = 0.0;
  uint64_t total_nan_inf = 0;
  bool passed = false;
  std::string summary_reason;
};

/// Named FP32 tensor in an activation/logit dump.
struct ParityTensor {
  int32_t step = 0;
  std::string name;
  std::array<uint64_t, 4> shape{1, 1, 1, 1};
  std::vector<float> data;
};

/// In-memory representation of an activation/logit dump (`.ajdump` or `manifest.json` dir).
struct ParityDump {
  std::vector<int32_t> prompt_tokens;
  std::vector<int32_t> generated_tokens;
  std::vector<ParityTensor> tensors;
};

/// Computes IEEE/Castagnoli CRC32C checksum over a byte buffer.
uint32_t crc32c(const void* data, size_t len) noexcept;

/// Computes double-precision numerical parity metrics between two FP32 buffers.
Result<TensorMetrics> compute_tensor_metrics(const float* ref, const float* cand, size_t n);

/// Compares two greedy token sequences against `min_top1_rate`.
TokenSeqComparison compare_token_sequences(const std::vector<int32_t>& ref_tokens,
                                           const std::vector<int32_t>& cand_tokens,
                                           double min_top1_rate = 0.98);

/// Evaluates full Parity Gate (G1) across all matching tensors and token sequences.
ParityReport evaluate_parity(const ParityDump& ref,
                             const ParityDump& cand,
                             const ParityThresholds& thresholds = {});

/// Writes a `ParityDump` to a checksummed `.ajdump` v1 binary file.
Result<void> write_ajdump(const std::string& path, const ParityDump& dump);

/// Reads and checksum-verifies a `.ajdump` v1 binary file.
Result<ParityDump> read_ajdump(const std::string& path);

/// Loads either an `.ajdump` file or an `arcjet-ref-dump` directory (`manifest.json` + `.bin`).
Result<ParityDump> load_dump(const std::string& path);

/// Formats a `ParityReport` as a human-readable Markdown table and summary.
std::string format_markdown_report(const ParityReport& report);

/// Formats a `ParityReport` as machine-readable JSON.
std::string format_json_report(const ParityReport& report);

/// Writes a UTF-8 text string to a file.
Result<void> write_text_file(const std::string& path, const std::string& content);

// -----------------------------------------------------------------------------
// Ticket 45c: Teacher-Forced FP64 KLD / NLL / Perplexity / Top-1 Scoring & .ajref
// -----------------------------------------------------------------------------

/// Magic header for `.ajref` v1 binary teacher-forced score reference files.
inline constexpr char kAjrefMagic[8] = {'A', 'J', 'R', 'F', '\0', '\0', '\0', '\1'};
inline constexpr uint32_t kAjrefVersion = 1;
inline constexpr double kDefaultConfidentMargin = 0.5;

/// Encoding of a single scored position's reference distribution.
enum class ScoreRefEncoding : uint8_t {
  SparseTopKLogProbs = 0,
  DenseLogits = 1,
};

/// One `(token_id, logprob)` entry in a sparse top-K reference distribution.
struct ScoreTopKEntry {
  uint32_t token_id = 0;
  double logprob = 0.0;  // Normalized ln P_ref(token_id) over full vocab_size (<= 0.0)
};

/// Reference predictive distribution at one teacher-forced target token position.
struct ScoreRefPosition {
  ScoreRefEncoding encoding = ScoreRefEncoding::SparseTopKLogProbs;
  uint32_t target_token = 0;
  uint32_t ref_top1_token = 0;
  double target_logprob = 0.0;        // ln P_ref(target_token)
  double top1_top2_margin = 0.0;      // z_top1 - z_top2 == ln P_ref(top1) - ln P_ref(top2) >= 0
  double log_tail_prob = -std::numeric_limits<double>::infinity();  // ln P_ref(V \ top_k)
  std::vector<ScoreTopKEntry> top_k;  // Used when encoding == SparseTopKLogProbs
  std::vector<float> dense_logits;    // Used when encoding == DenseLogits (size == vocab_size)
};

/// Unscored prompt prefix + scored completion tokens (and optional stored reference distributions).
struct ScorePromptSpec {
  std::string id;
  std::vector<uint32_t> prompt_tokens;
  std::vector<uint32_t> target_tokens;
};

/// One scored sequence inside a `ScoreReferenceSet`.
struct ScoreRefSequence {
  std::string id;
  std::vector<uint32_t> prompt_tokens;
  std::vector<uint32_t> target_tokens;
  std::vector<ScoreRefPosition> positions;  // size == target_tokens.size()
};

/// Collection of teacher-forced reference sequences (loaded from `.ajref` or `.jsonl`).
struct ScoreReferenceSet {
  uint32_t vocab_size = Qwen4Config::vocab_size;
  uint32_t top_k_hint = 256;  // 0 = full dense FP32 logits
  std::string model_label;
  std::vector<ScoreRefSequence> sequences;
};

/// Per-token FP64 teacher-forced comparison metrics between `P_ref` and `Q_test`.
struct TokenScoreMetrics {
  double kld_nats = 0.0;
  double kld_bits = 0.0;
  double cand_nll = 0.0;
  double ref_nll = 0.0;
  double ref_top1_top2_margin = 0.0;
  uint32_t target_token = 0;
  uint32_t ref_top1_token = 0;
  uint32_t cand_top1_token = 0;
  bool top1_agree = false;
  bool is_confident = false;
  bool near_tie_disagree = false;
  bool confident_disagree = false;
};

/// Dataset-level aggregated teacher-forced KLD, NLL/PPL, and Top-1 metrics.
struct ScoreSummary {
  std::string ref_source;
  std::string cand_model;
  uint32_t vocab_size = 0;
  double confident_margin_threshold = kDefaultConfidentMargin;

  size_t num_sequences = 0;
  size_t num_tokens = 0;

  double mean_kld_nats = 0.0;
  double median_kld_nats = 0.0;
  double p95_kld_nats = 0.0;
  double p99_kld_nats = 0.0;
  double max_kld_nats = 0.0;

  double mean_kld_bits = 0.0;
  double p95_kld_bits = 0.0;
  double p99_kld_bits = 0.0;
  double max_kld_bits = 0.0;

  double mean_nll = 0.0;
  double ppl = 1.0;
  double ref_mean_nll = 0.0;
  double ref_ppl = 1.0;
  double delta_ppl = 0.0;

  size_t top1_agree_count = 0;
  double top1_agreement = 1.0;
  double top1_agree_pct = 100.0;

  size_t confident_count = 0;
  size_t confident_agree_count = 0;
  double confident_top1_agreement = 1.0;
  double confident_top1_agree_pct = 100.0;

  size_t near_tie_count = 0;
  size_t near_tie_disagree_count = 0;
  double near_tie_disagreement = 0.0;        // near_tie_disagree_count / max(1, near_tie_count)
  double near_tie_disagreement_pct = 0.0;
  double near_tie_disagree_of_total = 0.0;   // near_tie_disagree_count / max(1, num_tokens)

  uint64_t nan_inf_count = 0;

  // Optional runtime throughput telemetry populated by `arcjet-run --score`
  uint64_t prefill_tokens = 0;
  uint64_t cached_prefix_tokens = 0;
  double prefill_seconds = 0.0;
  double decode_seconds = 0.0;
  double total_seconds = 0.0;
  double tok_per_s = 0.0;
};

/// Streaming FP64 accumulator for `TokenScoreMetrics` across sequences.
class ScoreAccumulator {
 public:
  explicit ScoreAccumulator(double confident_margin = kDefaultConfidentMargin) noexcept;

  void add_token(const TokenScoreMetrics& m);
  void add_sequence() noexcept { ++num_sequences_; }
  void add_nan_inf(uint64_t count = 1) noexcept { nan_inf_count_ += count; }

  size_t num_tokens() const noexcept { return klds_nats_.size(); }
  size_t num_sequences() const noexcept { return num_sequences_; }

  ScoreSummary finalize() const;

 private:
  double confident_margin_ = kDefaultConfidentMargin;
  size_t num_sequences_ = 0;
  std::vector<double> klds_nats_;
  double nll_sum_ = 0.0;
  double nll_comp_ = 0.0;
  double ref_nll_sum_ = 0.0;
  double ref_nll_comp_ = 0.0;
  size_t top1_agree_count_ = 0;
  size_t confident_count_ = 0;
  size_t confident_agree_count_ = 0;
  size_t near_tie_count_ = 0;
  size_t near_tie_disagree_count_ = 0;
  uint64_t nan_inf_count_ = 0;
};

/// Builds a `ScoreRefPosition` from full FP32 reference logits (`vocab_size` elements).
/// If `top_k == 0` or `top_k >= vocab_size`, stores full `DenseLogits`; otherwise extracts
/// normalized FP64 `top_k` logprobs plus exact shifted-LSE `log_tail_prob` without `1 - sum`
/// cancellation.
Result<ScoreRefPosition> build_ref_position_from_logits(const float* ref_logits,
                                                        size_t vocab_size,
                                                        uint32_t target_token,
                                                        uint32_t top_k = 256);

/// Builds a `ScoreRefPosition` from external sparse `(token_id, value)` pairs (either already
/// normalized log-probabilities when `values_are_logits == false`, or raw top-K logits with
/// optional `full_log_z` when `values_are_logits == true`) and an optional explicit `tail_prob`
/// (`< 0.0` = infer `max(0, 1 - sum exp(logprob))`).
Result<ScoreRefPosition> build_ref_position_from_sparse(
    const std::vector<std::pair<uint32_t, double>>& pairs,
    size_t vocab_size,
    uint32_t target_token,
    bool values_are_logits = false,
    double explicit_tail_prob = -1.0,
    double full_log_z = std::numeric_limits<double>::quiet_NaN());

/// Scores candidate FP32 logits (`[vocab_size]`) at one teacher-forced position against `ref_pos`
/// using shifted FP64 log-sum-exp over the full vocabulary.
Result<TokenScoreMetrics> score_token_distribution(
    const ScoreRefPosition& ref_pos,
    const float* cand_logits,
    size_t vocab_size,
    double confident_margin = kDefaultConfidentMargin);

/// Writes a `ScoreReferenceSet` to a CRC32C-checksummed `.ajref` v1 binary file.
Result<void> write_ajref(const std::string& path, const ScoreReferenceSet& ref);

/// Reads and CRC32C-verifies a `.ajref` v1 binary file (overflow-safe).
Result<ScoreReferenceSet> read_ajref(const std::string& path);

/// Auto-detects and loads either a `.ajref` binary reference file or a `.jsonl` sparse/dense
/// score reference file (`basalt-quality-v2` / external JSONL compatible).
Result<ScoreReferenceSet> load_score_reference(const std::string& path);

/// Loads teacher-forced prompt + target token sequences from a `.jsonl` or `.txt` file.
Result<std::vector<ScorePromptSpec>> load_score_prompts(const std::string& path);

/// Formats a `ScoreSummary` as clean machine-readable JSON.
std::string format_score_json(const ScoreSummary& summary);

/// Formats a `ScoreSummary` as a concise human-readable ASCII/Markdown summary table.
std::string format_score_table(const ScoreSummary& summary);

/// One per-token scoring record emitted by `arcjet-run --score --score-per-token <out.tsv>`.
struct TokenScoreRow {
  std::string seq_id;
  uint32_t pos = 0;
  uint32_t teacher_top1 = 0;
  double teacher_margin = 0.0;
  uint32_t cand_top1 = 0;
  double cand_kld = 0.0;
};

/// Formats per-token scoring rows as a TSV with header
/// `seq_id\tpos\tteacher_top1\tteacher_margin\tcand_top1\tcand_kld` at full FP64 precision.
std::string format_score_per_token_tsv(const std::vector<TokenScoreRow>& rows);

/// Parses a TSV emitted by `format_score_per_token_tsv` back into `TokenScoreRow` entries.
Result<std::vector<TokenScoreRow>> parse_score_per_token_tsv(const std::string& tsv_text);

}  // namespace arcjet::parity
