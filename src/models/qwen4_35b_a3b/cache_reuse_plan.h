#pragma once

// V08 (ADR-0010 section 4): what the RAM checkpoint tier and the SSD tier may capture for the live
// conversation and restore for a request, decided on the host. `Qwen4Runner` only moves the bytes.
//
// Tokens alone never identify cached state: the same placeholder tokens stand for any picture. Each
// function here therefore takes the pictures of both sides, without a default value, and is unit
// tested in tests/runtime_cmdlist/test_vision_cache_keys.cpp with the real caches.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "../../runtime/kvdisk/prefix_disk_cache.h"
#include "../../vision/vision_cache_key.h"
#include "prefix_plan.h"
#include "slot_pool.h"

namespace arcjet::models::qwen4 {

// ----------------------------------------------------------------------------------------------
// Capture
// ----------------------------------------------------------------------------------------------

/// A snapshot strictly inside an image could only be resumed by continuing inside it, which the
/// engine cannot do; past a picture nobody described it could not be keyed. Never store either.
inline bool may_checkpoint_at(const arcjet::vision::SpanQuery& live_vision, uint32_t pos) noexcept {
  return arcjet::vision::prefix_reusable(live_vision, live_vision, pos);
}

/// The key half of a RAM checkpoint at `pos` (`<= history.size()`): its tokens and the images among
/// them. Images after `pos` are left out: they did not influence the state, and an entry that names
/// them would be stored once per later picture instead of once.
inline PrefixCheckpoint start_ram_checkpoint(const std::vector<uint32_t>& history, uint32_t pos,
                                             const arcjet::vision::SpanQuery& live_vision) {
  PrefixCheckpoint cp{};
  cp.pos = pos;
  cp.tokens.assign(history.begin(), history.begin() + static_cast<std::ptrdiff_t>(pos));
  if (!live_vision.trivial()) {
    cp.vision = arcjet::vision::sub_span_query(cp.tokens.data(), cp.tokens.size(), 0u,
                                               live_vision.spans.data(), live_vision.spans.size());
  }
  return cp;
}

/// The RAM checkpoint an SSD restore keeps so later rewinds in the same conversation stay in RAM.
/// `history` holds the restored tokens and `vision` the pictures of the restored rows; `blob` and
/// `meta` (`num_layers` conv positions, then the Engram one) are the SSD snapshot's.
inline PrefixCheckpoint make_restored_ram_checkpoint(const std::vector<uint32_t>& history,
                                                     uint32_t pos, std::vector<uint8_t> blob,
                                                     const std::vector<uint32_t>& meta,
                                                     uint32_t num_layers,
                                                     const arcjet::vision::SpanQuery& vision) {
  PrefixCheckpoint cp = start_ram_checkpoint(history, pos, vision);
  cp.recurrent_arena_host = std::move(blob);
  cp.dn_conv_pos.assign(meta.begin(), meta.begin() + static_cast<std::ptrdiff_t>(num_layers));
  cp.engram_conv_pos = meta[num_layers];
  return cp;
}

/// Which RAM checkpoints an SSD capture of the live conversation writes, and under which key.
struct DiskCapturePlan {
  /// Ascending, one per position. Pointers into `entries`: valid until the checkpoint cache changes.
  std::vector<const PrefixCheckpoint*> chosen;
  std::vector<uint32_t> positions;             ///< the positions of `chosen`
  std::vector<arcjet::vision::KeySpan> spans;  ///< the live conversation's images: the entry's key
  uint32_t pos = 0u;                           ///< deepest position: the entry holds `[0, pos)`
  bool covered = false;                        ///< the SSD already holds exactly this capture

  bool empty() const noexcept { return chosen.empty(); }
};

/// Choose the checkpoints for an SSD capture of `history[0, live)`, whose rows hold `live_vision`.
///
/// A checkpoint qualifies when its tokens are a prefix of the live history, its recurrent state has
/// this engine's size (`arena_bytes`), it sits on an Indexer pool boundary if
/// `require_kpool_aligned`, and its pictures are the live ones up to its position. At most
/// `max_snapshots` are kept: the deepest always, then pinned ones, then the next deepest.
/// `covered_by` is the cache to ask whether the capture is redundant; null skips the question.
inline DiskCapturePlan plan_disk_capture(const std::vector<PrefixCheckpoint>& entries,
                                         const std::vector<uint32_t>& history, uint32_t live,
                                         const arcjet::vision::SpanQuery& live_vision,
                                         uint64_t arena_bytes, uint32_t kpool_c,
                                         bool require_kpool_aligned, size_t max_snapshots,
                                         const runtime::PrefixDiskCache* covered_by) {
  DiskCapturePlan plan;
  plan.spans = live_vision.spans;
  const uint32_t rows = std::min<uint32_t>(live, static_cast<uint32_t>(history.size()));
  std::vector<const PrefixCheckpoint*> cands;
  for (const auto& cp : entries) {
    if (cp.pos == 0u || cp.pos > rows || cp.tokens.size() != cp.pos) continue;
    if (require_kpool_aligned && kpool_c > 1u && (cp.pos % kpool_c) != 0u) continue;
    if (cp.materialized_fp32_bytes() != arena_bytes) continue;
    if (!std::equal(cp.tokens.begin(), cp.tokens.end(), history.begin())) continue;
    if (!arcjet::vision::prefix_reusable(cp.vision, live_vision, cp.pos)) continue;
    // An SSD entry stores each position once. Two qualifying checkpoints at one position describe
    // the same state (same tokens, same pictures); keep the pinned one, it outranks in the choice.
    const auto same_pos = std::find_if(cands.begin(), cands.end(),
                                       [&](const PrefixCheckpoint* c) { return c->pos == cp.pos; });
    if (same_pos == cands.end()) {
      cands.push_back(&cp);
    } else if (cp.pinned) {
      *same_pos = &cp;
    }
  }
  if (cands.empty()) return plan;
  const auto by_pos = [](const PrefixCheckpoint* a, const PrefixCheckpoint* b) {
    return a->pos < b->pos;
  };
  std::sort(cands.begin(), cands.end(), by_pos);
  plan.chosen.push_back(cands.back());
  for (const auto* cp : cands) {
    if (plan.chosen.size() < max_snapshots && cp->pinned && cp != cands.back()) {
      plan.chosen.push_back(cp);
    }
  }
  for (auto it = cands.rbegin(); it != cands.rend(); ++it) {
    if (plan.chosen.size() >= max_snapshots) break;
    if (std::find(plan.chosen.begin(), plan.chosen.end(), *it) == plan.chosen.end()) {
      plan.chosen.push_back(*it);
    }
  }
  std::sort(plan.chosen.begin(), plan.chosen.end(), by_pos);
  for (const auto* cp : plan.chosen) plan.positions.push_back(cp->pos);
  plan.pos = plan.positions.back();
  if (covered_by != nullptr) {
    const std::vector<uint32_t> tokens(history.begin(),
                                       history.begin() + static_cast<std::ptrdiff_t>(plan.pos));
    plan.covered = covered_by->covers(tokens, plan.positions, plan.spans);
  }
  return plan;
}

/// Key an SSD write job: the tokens it holds and the pictures among them.
inline void key_disk_job(const DiskCapturePlan& plan, const std::vector<uint32_t>& history,
                         runtime::PrefixDiskWriteJob* job) {
  job->tokens.assign(history.begin(), history.begin() + static_cast<std::ptrdiff_t>(plan.pos));
  job->spans = plan.spans;
}

// ----------------------------------------------------------------------------------------------
// Restore
// ----------------------------------------------------------------------------------------------

/// What RAM offers a request. At most one of `live_hit` and `checkpoint` is set; neither is a miss.
struct RamRestorePlan {
  bool live_hit = false;                         ///< continue the bound rows as they are
  const PrefixCheckpoint* checkpoint = nullptr;  ///< valid until the checkpoint cache changes
  uint32_t pos = 0u;                             ///< tokens reused (0 = miss)
  uint32_t lcp_unaligned = 0u;  ///< shared prefix with the bound rows, up to `total_len - 1`
};

/// `bound` describes the rows of the bound slot and `recurrent_live` whether the recurrent state on
/// the device belongs to their end. `cache` is not const: a lookup refreshes the LRU order.
inline RamRestorePlan plan_ram_restore(PrefixCheckpointCache& cache, const PrefixLineage& bound,
                                       bool recurrent_live, const std::vector<uint32_t>& new_tokens,
                                       const arcjet::vision::SpanQuery& req_vision,
                                       const SlotReuseLimits& lim) {
  RamRestorePlan plan;
  const std::vector<uint32_t>& history = *bound.history;
  const uint32_t active_len =
      std::min<uint32_t>(bound.seq_len, static_cast<uint32_t>(history.size()));
  const uint32_t tok_lcp =
      slot_common_prefix(history, active_len, new_tokens, lim.unaligned_max_reuse);
  // V08: the shared prefix stops where the pictures disagree and never inside an image.
  plan.lcp_unaligned = arcjet::vision::clip_cut(bound.vision, req_vision, tok_lcp);
  const uint32_t lcp_aligned = arcjet::vision::clip_cut(bound.vision, req_vision,
                                                        std::min(tok_lcp, lim.aligned_max_reuse));
  if (plan.lcp_unaligned == 0u) return plan;

  // Case 1 (Zero-Copy Live Hit): the bound state is exact at ANY kept boundary (aligned or an
  // unaligned rewound emitted-token boundary from Ticket 02), including <64-token follow-ups.
  if (recurrent_live && plan.lcp_unaligned == active_len && bound.seq_len == active_len &&
      history.size() == active_len) {
    plan.live_hit = true;
    plan.pos = active_len;
    return plan;
  }
  // Case 2 (Checkpoint Rewind Hit): highest valid host checkpoint with cp.pos <= lcp_aligned.
  if (lcp_aligned > 0u) {
    plan.checkpoint = cache.find_best(new_tokens, lcp_aligned, lim.align_mod, req_vision);
    if (plan.checkpoint != nullptr) plan.pos = plan.checkpoint->pos;
  }
  // Ticket 02 + v1.7 Stage A5: unaligned end-of-decode / pre-<think> checkpoints are valid
  // RAM restore points up to `unaligned_max_reuse = total_len - 1`.
  if (lim.align_mod > 1u) {
    const PrefixCheckpoint* eod = cache.find_best(new_tokens, plan.lcp_unaligned, 1u, req_vision);
    if (eod != nullptr && prefer_unaligned_checkpoint(eod->pos, plan.pos, lcp_aligned,
                                                      plan.lcp_unaligned, lim.align_mod)) {
      plan.checkpoint = eod;
      plan.pos = eod->pos;
    }
  }
  return plan;
}

/// The SSD entry to restore instead of what RAM offers, if one is worth reading.
struct SsdRestorePlan {
  bool restore = false;
  bool turn_boundary = false;  ///< an exact turn boundary: may sit off the 64-token grid
  runtime::PrefixDiskMatch match{};
};

inline SsdRestorePlan plan_ssd_restore(runtime::PrefixDiskCache& disk,
                                       const std::vector<uint32_t>& new_tokens,
                                       const std::vector<arcjet::vision::KeySpan>& req_spans,
                                       const SlotReuseLimits& lim, const RamRestorePlan& ram) {
  SsdRestorePlan plan;
  if (lim.aligned_max_reuse > 0u) {
    plan.match = disk.find_best(new_tokens, lim.aligned_max_reuse, lim.align_mod, 1u, req_spans);
  }
  if (lim.align_mod > 1u) {
    const runtime::PrefixDiskMatch mu =
        disk.find_best(new_tokens, lim.unaligned_max_reuse, 1u, 1u, req_spans);
    const bool is_turn_boundary = (mu.pos <= lim.aligned_max_reuse) ||
                                  ((mu.pos % lim.align_mod) != 0u) ||
                                  (ram.lcp_unaligned > 0u && mu.pos == ram.lcp_unaligned);
    if (mu.found && mu.pos > plan.match.pos && is_turn_boundary &&
        ssd_restore_worth_it(mu.pos, ram.pos) &&
        (mu.pos == ram.lcp_unaligned || plan.match.pos == 0u ||
         mu.pos >= plan.match.pos + kSlotRowAlign)) {
      plan.match = mu;
      plan.turn_boundary = true;
    }
  }
  plan.restore = plan.match.found && ssd_restore_worth_it(plan.match.pos, ram.pos);
  return plan;
}

/// Refresh the checkpoint at the end of a live hit, for the request's pictures.
inline bool touch_live_hit_checkpoint(PrefixCheckpointCache& cache, uint32_t pos,
                                      const std::vector<uint32_t>& tokens,
                                      const arcjet::vision::SpanQuery& req_vision) {
  return cache.touch_at(pos, tokens, /*pin_if_found=*/false, /*promote_turn_boundary=*/false,
                        req_vision);
}

}  // namespace arcjet::models::qwen4
