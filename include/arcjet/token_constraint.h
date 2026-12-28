#pragma once

#include <cstdint>

namespace arcjet {

/// Per-request token constraint (ticket 19: grammar-guarded tool calls).
///
/// Request-boundary contract between `arcjet-server` (which knows the grammar, e.g. the declared
/// tools) and the engine (which decides tokens). The engine samples exactly as it would without a
/// constraint, then asks `allows()`; only a refused token is redrawn under the mask, so valid output
/// costs one check per emitted token and is bit-identical. Called on the host a few times per decode
/// step (never inside GPU/layer loops), the same boundary class as `InferenceEngine::decode_step`.
///
/// The engine owns state advancement: it calls `accept()` once for every token it emits, in order,
/// including tokens it emits ahead of the server (speculative verify windows).
class TokenConstraint {
 public:
  virtual ~TokenConstraint() = default;

  /// False while the constraint is dormant (e.g. outside a tool call): then every token is allowed.
  virtual bool active() const noexcept = 0;

  /// True when `token` may follow the tokens accepted so far. Cost: O(bytes of the token).
  virtual bool allows(uint32_t token) const noexcept = 0;

  /// Advances the state past `token` (which the caller decided to emit).
  virtual void accept(uint32_t token) noexcept = 0;

  /// True while a speculative block drafter (DFlash2) must not run a step under this constraint.
  /// Defaults to `active()`. A constraint that stays active only to ban a few tokens may return
  /// false: every token the engine emits is still checked with `allows()`, so a banned draft is
  /// refused and redrawn under the mask.
  virtual bool blocks_speculative_block_drafter() const noexcept { return active(); }

  /// Number of leading tokens of `tokens[0..n)` allowed in sequence from the current state.
  /// Does not mutate the state (used to prune drafts before verification).
  virtual uint32_t allowed_prefix(const uint32_t* tokens, uint32_t n) const noexcept = 0;

  /// Writes up to `max_tokens` grammar-forced continuation tokens (drafts only; the target model
  /// still verifies them) and returns how many were written. Returns 0 while dormant.
  virtual uint32_t propose_drafts(uint32_t* out, uint32_t max_tokens) const = 0;

  /// True when the constraint admits exactly one continuation token from the current state, so a
  /// `propose_drafts()` continuation is a point mass the verify cannot refuse. Only then may the
  /// engine prefer it over its own drafters; while this is false the engine keeps prompt lookup /
  /// neural drafting, because a canonical continuation that is merely grammar-legal is a guess, not
  /// a drafter. Defaults to false: a constraint claims uniqueness only when it can prove it.
  virtual bool drafts_are_forced() const noexcept { return false; }

  /// Diagnostic hook, never a decision: the engine calls it when it refuses `token` (before it
  /// calls `accept()` with the replacement), so a constraint can record what the model wanted.
  /// Default: ignored. Must be cheap and must not change what `allows()` / `accept()` answer.
  virtual void note_refused(uint32_t token) const noexcept { (void)token; }

  /// A token that is allowed now and moves toward closing the open structure. Used only when every
  /// allowed token has a non-finite logit, so the vocabulary under the mask is never empty.
  virtual uint32_t fallback_token() const noexcept = 0;
};

}  // namespace arcjet
