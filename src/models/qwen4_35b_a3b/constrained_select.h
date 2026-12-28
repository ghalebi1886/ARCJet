#pragma once

#include <cstdint>
#include <vector>

#include "arcjet/token_constraint.h"

namespace arcjet::models::qwen4 {

/// One vocabulary entry ranked by logit (higher first, lower id first on ties).
struct RankedLogit {
  float val = 0.0f;
  uint32_t id = 0u;
};

inline bool ranked_better(const RankedLogit& a, const RankedLogit& b) noexcept {
  if (a.val != b.val) return a.val > b.val;
  return a.id < b.id;
}

/// Ticket 19 mask (applied before temperature / top-k / top-p): writes the tokens the constraint
/// allows whose logits are finite and `>= floor`, best first, at most `limit` (0 = all) into `out`.
/// Only called after a refusal, so its O(V) scan never runs on valid output.
void collect_allowed_desc(const float* logits,
                          uint32_t vocab_size,
                          const TokenConstraint& constraint,
                          uint32_t limit,
                          float floor,
                          std::vector<RankedLogit>& out);

/// Highest-logit allowed token (lowest id on ties); `constraint.fallback_token()` when no allowed
/// token has a finite logit, so the masked vocabulary is never empty.
uint32_t masked_argmax(const float* logits, uint32_t vocab_size, const TokenConstraint& constraint);

/// Ticket 53 (v1.4): Sample a single replacement token from `[vocab_size]` FP32 logits under
/// `constraint.allows(id)` honoring `temperature`, `top_k`, `top_p`, and `min_p` via position-keyed
/// Philox-4x32-10 `(seed64, seq_pos, subseq)`. Falls back to `constraint.fallback_token()` if no
/// allowed token has a finite logit. Called ONLY on a lazy single-row grammar refusal.
uint32_t sample_logits_host_masked(const float* logits,
                                   uint32_t vocab_size,
                                   float temperature,
                                   float top_p,
                                   uint32_t top_k,
                                   float min_p,
                                   uint64_t seed64,
                                   uint32_t seq_pos,
                                   const TokenConstraint& constraint,
                                   uint32_t subseq = 0xC1u);

/// v17 Ticket 03 (C4): one grammar-forced multi-token burst, extracted without touching the live
/// constraint state.
struct GrammarBurst {
  uint32_t len = 0u;      ///< forced tokens written into the caller's buffer (0 = no burst)
  bool certain = false;   ///< true only when the constraint proves the span is a point mass
};

/// Extract every certain grammar-forced continuation token (up to `max_k`) in ONE call, without
/// mutating `constraint`.
///
/// A burst is returned only when all of these hold:
///   1. the constraint is active and `drafts_are_forced()` (a merely grammar-legal continuation is
///      a guess, not a drafter: it displaced a 61.2%-accurate drafter on the NAS, 2026-12-10);
///   2. `propose_drafts()` returns 1..`min(max_k, 64)` tokens, all below `vocab_size`;
///   3. `allowed_prefix()` confirms the whole chain is legal in sequence from the current state.
/// Anything else leaves `out` untouched and reports `{0, false}`, so a speculative lookahead can
/// never advance, corrupt or partially consume the live grammar. Zero heap allocations.
GrammarBurst extract_grammar_forced_burst(const TokenConstraint& constraint,
                                          uint32_t vocab_size,
                                          uint32_t* out,
                                          uint32_t max_k);

/// Commit `n` tokens the verify already confirmed, in order, stopping before the first token the
/// constraint refuses. Returns how many were accepted. This is the ONLY mutating half of the C4
/// pair: extraction never advances the grammar, so a rejected burst costs nothing to undo.
uint32_t commit_grammar_burst(TokenConstraint& constraint,
                              const uint32_t* tokens,
                              uint32_t n) noexcept;

}  // namespace arcjet::models::qwen4
