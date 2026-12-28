#include "dflash2_seam.h"

namespace arcjet::models::qwen4 {

Dflash2StepPlan plan_dflash2_step(bool provider_ready,
                                  bool provider_wants_taps,
                                  bool lookup_hit,
                                  bool constrained,
                                  bool wide_verify_available,
                                  uint32_t max_remaining_tokens,
                                  uint32_t runner_max_drafts,
                                  uint32_t requested_drafts) noexcept {
  Dflash2StepPlan plan{};
  if (!provider_ready) {
    plan.reason = "provider_not_ready";
    return plan;
  }
  // Grammar-constrained / deterministic drafts always win: a DFlash2 proposal cannot honor an
  // active token constraint (that would require constrained redraw per row) and prompt lookup is
  // free of draft cost.
  if (constrained) {
    plan.reason = "constrained";
    return plan;
  }
  if (lookup_hit) {
    plan.reason = "lookup_hit";
    return plan;
  }
  if (!provider_wants_taps) {
    // Seam v2 needs the five target-layer taps; a provider that does not advertise them can only
    // use the legacy v1 propose_block path (K <= 4, no context KV update).
    plan.reason = "missing_taps";
    return plan;
  }
  if (max_remaining_tokens <= 1u) {
    plan.reason = "no_remaining_tokens";
    return plan;
  }
  const uint32_t remaining_drafts = max_remaining_tokens - 1u;
  uint32_t capacity = requested_drafts;
  if (capacity > kDflash2MaxBlockDrafts) capacity = kDflash2MaxBlockDrafts;
  if (capacity > runner_max_drafts) capacity = runner_max_drafts;
  // The narrow (batched) verify path holds M <= kMaxVerifyM = 5 rows, i.e. at most 4 drafts.
  // Only the wide copy-block path (rungs 4..8, greedy only) can verify M = 8 rows.
  const uint32_t wide_cap = wide_verify_available ? kDflash2MaxBlockDrafts : kDflash2NarrowMaxDrafts;
  if (capacity > wide_cap) capacity = wide_cap;
  if (capacity > remaining_drafts) capacity = remaining_drafts;
  if (capacity == 0u) {
    plan.reason = "no_drafts";
    return plan;
  }
  plan.use_v2 = true;
  plan.drafts = capacity;
  plan.reason = wide_verify_available ? "ok_wide" : "ok_narrow";
  return plan;
}

}  // namespace arcjet::models::qwen4
