#pragma once

// Ticket 32a (ADR-0005): conversation slots inside the one KV row pool. Pure host arithmetic (no GPU,
// header-only) so every placement / reuse decision is unit-tested on macOS.
//
// A slot is a contiguous, 64-row-aligned range [base, base + rows) used identically in every QSA
// KV / Indexer arena (pooled Indexer rows at row / kpool). Kernels address rows by logical position,
// so a slot is only a base pointer plus a capacity.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "arcjet/engine_iface.h"
#include "arcjet/token_constraint.h"
#include "../../vision/vision_cache_key.h"

namespace arcjet::models::qwen4 {

inline constexpr uint32_t kSlotRowAlign = 64u;
/// Rows past `prompt + max_tokens` a request reserves: a speculative verify writes up to 5 rows (33 on
/// the wide copy path) past the committed length, and those rows must stay inside the slot.
inline constexpr uint32_t kSlotSlackRows = 64u;
/// Ticket 44: maximum idle-slot sequence length eligible for sticky base-0 relocation. Never copy
/// large (`> 2,048` row) conversations across DRAM just to keep a new conversation at `slot_base`.
inline constexpr uint32_t kStickyRelocateMaxSeqLen = 2048u;

using ::arcjet::effective_request_context_cap;
using ::arcjet::kContextCap200k;
using ::arcjet::kContextCap500k;
using ::arcjet::parse_model_context_suffix;

inline uint64_t slot_align_up(uint64_t rows) noexcept {
  constexpr uint64_t kMaxAligned =
      (std::numeric_limits<uint64_t>::max() / kSlotRowAlign) * kSlotRowAlign;
  if (rows >= kMaxAligned) return kMaxAligned;
  return (rows + kSlotRowAlign - 1u) / kSlotRowAlign * kSlotRowAlign;
}

/// Rows a request reserves: prompt + answer budget + slack, 64-aligned, capped at
/// `min(pool_rows, max_slot_rows)` (floored to a 64-row multiple when `>= 64`; default `max_slot_rows = 0`
/// caps at `pool_rows` so decoupled pools with `pool_rows > max_context_rows` still admit
/// `pool_rows / max_slot_rows` concurrent full-context conversations simultaneously with zero room waits).
inline uint32_t slot_reservation_rows(uint32_t prompt_tokens, uint32_t max_new_tokens,
                                      uint32_t pool_rows, uint32_t max_slot_rows = 0u) noexcept {
  const uint64_t raw_cap = (max_slot_rows > 0u) ? std::min<uint64_t>(pool_rows, max_slot_rows)
                                                : static_cast<uint64_t>(pool_rows);
  const uint64_t cap =
      (raw_cap >= kSlotRowAlign) ? ((raw_cap / kSlotRowAlign) * kSlotRowAlign) : raw_cap;
  const uint64_t want =
      slot_align_up(static_cast<uint64_t>(prompt_tokens) + max_new_tokens + kSlotSlackRows);
  return static_cast<uint32_t>(std::min<uint64_t>(want, cap));
}

/// Extra rows retained when trimming an idle slot after a request so short multi-turn follow-ups
/// grow in place instead of copying 64K+ rows and leaving slightly-too-small fragments.
inline constexpr uint32_t kSlotIdleHeadroomRows = 1024u;

/// Bounded next-turn idle headroom scaled to the pool (`min(1024, floor((pool/64)/64)*64)`).
inline uint32_t slot_idle_headroom_rows(uint32_t pool_rows) noexcept {
  const uint32_t scaled = (pool_rows / 64u / kSlotRowAlign) * kSlotRowAlign;
  return std::min<uint32_t>(kSlotIdleHeadroomRows, scaled);
}

/// Rows an idle slot keeps after its request: used rows + slack (+ optional next-turn headroom),
/// 64-aligned, never more than it had. Default `headroom_rows = 0` keeps tight `used + 64` trim.
inline uint32_t slot_trimmed_rows(uint32_t used_rows, uint32_t current_rows,
                                  uint32_t headroom_rows = 0u) noexcept {
  const uint64_t keep =
      slot_align_up(static_cast<uint64_t>(used_rows) + kSlotSlackRows + headroom_rows);
  return static_cast<uint32_t>(std::min<uint64_t>(keep, current_rows));
}

struct SlotExtent {
  int id = -1;
  uint32_t base = 0;
  uint32_t rows = 0;
  uint64_t last_use = 0;
  bool pinned = false;  // never evicted by a placement (e.g. the fork source while it is copied)
  /// Ticket 32b: a request is in flight on this slot (prefilling, decoding, or parked between turns).
  /// Never evicted and never moved: compaction is skipped while any slot is fixed.
  bool fixed = false;
};

struct SlotMove {
  int id = -1;
  uint32_t new_base = 0;
};

struct SlotPlacement {
  bool ok = false;
  uint32_t base = 0;
  std::vector<int> evict;       // slot ids to evict, in this order, first
  std::vector<SlotMove> moves;  // then compaction moves, in this order (each only moves down)
};

namespace detail {

inline bool validate_slot_placement(uint32_t pool_rows,
                                    std::vector<SlotExtent> sim_slots,
                                    const SlotPlacement& pl,
                                    uint32_t need,
                                    int self) noexcept {
  if (!pl.ok || need == 0u || need > pool_rows) return false;
  if ((pl.base % kSlotRowAlign) != 0u || static_cast<uint64_t>(pl.base) + need > pool_rows) {
    return false;
  }
  uint32_t orig_self_base = 0u;
  uint32_t orig_self_rows = 0u;
  bool have_orig_self = false;
  if (self != -1) {
    for (const auto& s : sim_slots) {
      if (s.id == self) {
        orig_self_base = s.base;
        orig_self_rows = s.rows;
        have_orig_self = true;
        break;
      }
    }
  }
  for (int eid : pl.evict) {
    auto it = std::find_if(sim_slots.begin(), sim_slots.end(),
                           [eid](const SlotExtent& x) { return x.id == eid; });
    if (it == sim_slots.end()) return false;
    if (it->fixed || it->pinned || (self != -1 && it->id == self)) return false;
    sim_slots.erase(it);
  }
  for (const auto& mv : pl.moves) {
    auto it = std::find_if(sim_slots.begin(), sim_slots.end(),
                           [&mv](const SlotExtent& x) { return x.id == mv.id; });
    if (it == sim_slots.end()) return false;
    if (it->fixed || it->pinned) return false;
    if ((mv.new_base % kSlotRowAlign) != 0u ||
        static_cast<uint64_t>(mv.new_base) + it->rows > pool_rows) {
      return false;
    }
    for (const auto& other : sim_slots) {
      if (other.id == it->id || other.rows == 0u) continue;
      if (static_cast<uint64_t>(mv.new_base) < static_cast<uint64_t>(other.base) + other.rows &&
          static_cast<uint64_t>(other.base) < static_cast<uint64_t>(mv.new_base) + it->rows) {
        return false;
      }
    }
    it->base = mv.new_base;
  }
  for (const auto& other : sim_slots) {
    if (self != -1 && other.id == self) {
      if ((other.fixed || other.pinned) && pl.base != other.base) return false;
      // Preserve runner_slots.cpp's deploy #6 invariant: when a 64-aligned `self` relocates to
      // grow (`need > orig_self_rows` and `pl.base != orig_self_base`), `pl.moves` must leave
      // `self.base != pl.base` so `if (pl.base != s.base)` always fires (`cut_history(s, keep)`).
      if (have_orig_self && orig_self_rows > 0u && (orig_self_base % kSlotRowAlign) == 0u &&
          need > orig_self_rows && pl.base != orig_self_base && other.base == pl.base) {
        return false;
      }
      continue;
    }
    if (other.rows == 0u) continue;
    if (static_cast<uint64_t>(pl.base) < static_cast<uint64_t>(other.base) + other.rows &&
        static_cast<uint64_t>(other.base) < static_cast<uint64_t>(pl.base) + need) {
      return false;
    }
  }
  return true;
}

inline bool plan_in_segment_with_self(uint64_t seg_lo,
                                      uint64_t seg_hi,
                                      const std::vector<SlotExtent>& mov_list,
                                      size_t self_idx,
                                      bool self_immovable,
                                      uint32_t need,
                                      uint32_t* place_out,
                                      std::vector<SlotMove>* moves_out,
                                      uint64_t* moved_rows_out) {
  if (self_idx >= mov_list.size()) return false;
  const SlotExtent& self_ext = mov_list[self_idx];
  std::vector<SlotMove> cand_moves;
  uint64_t moved_rows = 0u;
  uint64_t self_new = 0u;

  if (self_immovable) {
    self_new = self_ext.base;
    if ((self_new % kSlotRowAlign) != 0u || self_new < seg_lo || self_new + need > seg_hi) {
      return false;
    }
    for (size_t i = 0; i < self_idx; ++i) {
      if (static_cast<uint64_t>(mov_list[i].base) + mov_list[i].rows > self_new) {
        return false;
      }
    }
  } else {
    uint64_t cur = seg_lo;
    for (size_t i = 0; i < self_idx; ++i) {
      const uint64_t nb = slot_align_up(cur);
      if (nb != mov_list[i].base) {
        cand_moves.push_back(SlotMove{mov_list[i].id, static_cast<uint32_t>(nb)});
        moved_rows += mov_list[i].rows;
      }
      cur = nb + mov_list[i].rows;
    }
    self_new = slot_align_up(cur);
    if (self_new + need > seg_hi) return false;
  }

  const uint64_t after_start =
      slot_align_up(self_new + std::max<uint64_t>(need, self_ext.rows));
  const size_t n_after = mov_list.size() - (self_idx + 1u);
  std::vector<uint64_t> targets(n_after, 0u);
  if (n_after > 0u) {
    uint64_t up_cur = after_start;
    bool min_ok = true;
    for (size_t j = 0; j < n_after; ++j) {
      const auto& a = mov_list[self_idx + 1u + j];
      const uint64_t tb = std::max<uint64_t>(slot_align_up(a.base), slot_align_up(up_cur));
      if (tb + a.rows > seg_hi) {
        min_ok = false;
        break;
      }
      targets[j] = tb;
      up_cur = tb + a.rows;
    }
    if (!min_ok) {
      up_cur = after_start;
      for (size_t j = 0; j < n_after; ++j) {
        const auto& a = mov_list[self_idx + 1u + j];
        const uint64_t tb = slot_align_up(up_cur);
        if (tb + a.rows > seg_hi) return false;
        targets[j] = tb;
        up_cur = tb + a.rows;
      }
    }
    // Only step `self` down inside `cand_moves` if a trailing slot's `targets[0]` overlaps
    // `self`'s old extent `[self_ext.base, self_ext.base + self_ext.rows)`; otherwise leave
    // `self` stationary during `pl.moves` so the caller moves `self` directly to `pl.base` once!
    if (!self_immovable && self_ext.rows > 0u &&
        targets[0] < static_cast<uint64_t>(self_ext.base) + self_ext.rows) {
      const uint64_t park_base =
          (self_new + kSlotRowAlign + self_ext.rows <= targets[0]) ? (self_new + kSlotRowAlign)
                                                                   : self_new;
      if (park_base != self_ext.base) {
        cand_moves.push_back(SlotMove{self_ext.id, static_cast<uint32_t>(park_base)});
        moved_rows += self_ext.rows;
      }
    }
    // Downward moves execute in ascending order; upward moves execute in descending order.
    // Because both `a` and `targets` are disjoint and strictly ordered above `self_new + self.rows`,
    // downward and upward runs never overlap each other's live extents.
    for (size_t j = 0; j < n_after; ++j) {
      const auto& a = mov_list[self_idx + 1u + j];
      if (targets[j] < a.base) {
        cand_moves.push_back(SlotMove{a.id, static_cast<uint32_t>(targets[j])});
        moved_rows += a.rows;
      }
    }
    for (size_t j = n_after; j-- > 0u;) {
      const auto& a = mov_list[self_idx + 1u + j];
      if (targets[j] > a.base) {
        cand_moves.push_back(SlotMove{a.id, static_cast<uint32_t>(targets[j])});
        moved_rows += a.rows;
      }
    }
  }

  if (place_out) *place_out = static_cast<uint32_t>(self_new);
  if (moves_out) *moves_out = std::move(cand_moves);
  if (moved_rows_out) *moved_rows_out = moved_rows;
  return true;
}

inline SlotPlacement try_place_without_eviction(uint32_t pool_rows,
                                                const std::vector<SlotExtent>& slots,
                                                uint32_t need,
                                                int self) {
  SlotPlacement out;
  if (need == 0u || need > pool_rows) return out;

  std::vector<SlotExtent> occ;
  occ.reserve(slots.size());
  uint32_t self_base = 0u;
  uint32_t self_rows = 0u;
  bool self_immovable = false;
  bool have_self = false;
  for (const auto& s : slots) {
    if (self != -1 && s.id == self) {
      self_base = s.base;
      self_rows = s.rows;
      self_immovable = (s.fixed || s.pinned);
      have_self = true;
    } else if (s.rows > 0u) {
      occ.push_back(s);
    }
  }
  std::sort(occ.begin(), occ.end(),
            [](const SlotExtent& a, const SlotExtent& b) { return a.base < b.base; });

  auto gap_end_after = [&](uint32_t start) -> uint64_t {
    uint64_t end = pool_rows;
    for (const auto& o : occ) {
      if (o.base >= start) {
        end = std::min<uint64_t>(end, o.base);
        break;
      }
    }
    return end;
  };
  auto overlaps = [&](uint32_t start) {
    for (const auto& o : occ) {
      if (static_cast<uint64_t>(start) < static_cast<uint64_t>(o.base) + o.rows &&
          static_cast<uint64_t>(o.base) < static_cast<uint64_t>(start) + need) {
        return true;
      }
    }
    return false;
  };

  // 1. In-place growth of `self` with zero moves.
  if (have_self && (self_base % kSlotRowAlign) == 0u && !overlaps(self_base) &&
      gap_end_after(self_base) >= static_cast<uint64_t>(self_base) + need) {
    out.ok = true;
    out.base = self_base;
    if (validate_slot_placement(pool_rows, slots, out, need, self)) return out;
    out = SlotPlacement{};
  }

  // 2. Best-fit gap selection (smallest fitting 64-aligned gap, lowest base breaks ties).
  //    Never relocate `self` if `self` is marked `fixed` or `pinned`.
  if (!(have_self && self_immovable)) {
    bool found_gap = false;
    uint64_t best_gap_start = 0u;
    uint64_t best_gap_len = std::numeric_limits<uint64_t>::max();
    uint64_t cursor = 0u;
    for (size_t i = 0; i <= occ.size(); ++i) {
      const uint64_t start = slot_align_up(cursor);
      const uint64_t end = (i < occ.size()) ? occ[i].base : pool_rows;
      if (end >= start && end - start >= need) {
        const uint64_t gap_len = end - start;
        if (!found_gap || gap_len < best_gap_len) {
          found_gap = true;
          best_gap_start = start;
          best_gap_len = gap_len;
        }
      }
      if (i < occ.size()) {
        cursor = std::max<uint64_t>(cursor, static_cast<uint64_t>(occ[i].base) + occ[i].rows);
      }
    }
    if (found_gap) {
      out.ok = true;
      out.base = static_cast<uint32_t>(best_gap_start);
      if (validate_slot_placement(pool_rows, slots, out, need, self)) return out;
      out = SlotPlacement{};
    }
  }

  // 3. Segment-aware compaction around immovable (`fixed` / `pinned`) obstacles.
  //    When no non-`self` obstacle exists, `segs` contains a single `[0, pool_rows)` segment.
  struct FreeSeg {
    uint64_t raw_lo = 0u;
    uint64_t lo = 0u;
    uint64_t hi = 0u;
    std::vector<SlotExtent> mov;
  };
  std::vector<SlotExtent> obstacles;
  std::vector<SlotExtent> movables;
  for (const auto& x : slots) {
    if (x.rows == 0u) continue;
    const bool is_self = (have_self && x.id == self);
    if (!is_self && (x.fixed || x.pinned)) {
      obstacles.push_back(x);
    } else {
      movables.push_back(x);
    }
  }
  std::sort(obstacles.begin(), obstacles.end(),
            [](const SlotExtent& a, const SlotExtent& b) { return a.base < b.base; });

  std::vector<FreeSeg> segs;
  uint64_t seg_cur = 0u;
  for (size_t i = 0; i <= obstacles.size(); ++i) {
    const uint64_t raw_lo = seg_cur;
    const uint64_t lo = slot_align_up(seg_cur);
    const uint64_t hi = (i < obstacles.size()) ? obstacles[i].base : pool_rows;
    if (hi > lo) segs.push_back(FreeSeg{raw_lo, lo, hi, {}});
    if (i < obstacles.size()) {
      seg_cur = std::max<uint64_t>(
          seg_cur, static_cast<uint64_t>(obstacles[i].base) + obstacles[i].rows);
    }
  }

  size_t self_seg_idx = segs.size();
  size_t self_mov_idx = 0u;
  for (const auto& m : movables) {
    bool placed = false;
    for (size_t si = 0; si < segs.size(); ++si) {
      if (m.base >= segs[si].raw_lo && static_cast<uint64_t>(m.base) + m.rows <= segs[si].hi) {
        segs[si].mov.push_back(m);
        placed = true;
        break;
      }
    }
    // Never drop a live movable slot from `segs` (malformed/overlapping caller extents).
    if (!placed) return SlotPlacement{};
  }
  for (size_t si = 0; si < segs.size(); ++si) {
    std::sort(segs[si].mov.begin(), segs[si].mov.end(),
              [](const SlotExtent& a, const SlotExtent& b) { return a.base < b.base; });
    if (have_self) {
      for (size_t mi = 0; mi < segs[si].mov.size(); ++mi) {
        if (segs[si].mov[mi].id == self) {
          self_seg_idx = si;
          self_mov_idx = mi;
          break;
        }
      }
    }
  }
  if (have_self && self_rows > 0u && self_seg_idx == segs.size()) {
    return SlotPlacement{};
  }

  // Pass 3a: grow `self` inside its own segment (before-self down, after-self shifted).
  if (have_self && self_seg_idx < segs.size()) {
    const auto& seg = segs[self_seg_idx];
    uint32_t place = 0u;
    std::vector<SlotMove> cand_moves;
    if (plan_in_segment_with_self(seg.lo, seg.hi, seg.mov, self_mov_idx, self_immovable, need,
                                  &place, &cand_moves, nullptr)) {
      out.ok = true;
      out.base = place;
      out.moves = std::move(cand_moves);
      if (validate_slot_placement(pool_rows, slots, out, need, self)) return out;
      out = SlotPlacement{};
    }
  }

  // Pass 3b: single-segment downward compaction for segments NOT containing `self`
  //          (when `self` IS in a segment, Pass 3a already achieved exact minimum aligned span).
  if (!(have_self && self_immovable)) {
    bool best_ok = false;
    uint64_t best_moved_rows = std::numeric_limits<uint64_t>::max();
    uint64_t best_seg_len = std::numeric_limits<uint64_t>::max();
    uint32_t best_place = 0u;
    std::vector<SlotMove> best_moves;
    for (size_t si = 0; si < segs.size(); ++si) {
      if (have_self && si == self_seg_idx) continue;
      const auto& seg = segs[si];
      if (seg.hi - seg.lo < need) continue;
      std::vector<SlotMove> seg_moves;
      uint64_t cur = seg.lo;
      uint64_t moved_rows = 0u;
      for (const auto& m : seg.mov) {
        const uint64_t nb = slot_align_up(cur);
        if (nb != m.base) {
          seg_moves.push_back(SlotMove{m.id, static_cast<uint32_t>(nb)});
          moved_rows += m.rows;
        }
        cur = nb + m.rows;
      }
      const uint64_t tail = slot_align_up(cur);
      if (tail + need <= seg.hi) {
        const uint64_t seg_len = seg.hi - seg.lo;
        if (!best_ok || moved_rows < best_moved_rows ||
            (moved_rows == best_moved_rows && seg_len < best_seg_len)) {
          SlotPlacement cand;
          cand.ok = true;
          cand.base = static_cast<uint32_t>(tail);
          cand.moves = std::move(seg_moves);
          if (validate_slot_placement(pool_rows, slots, cand, need, self)) {
            best_ok = true;
            best_moved_rows = moved_rows;
            best_seg_len = seg_len;
            best_place = cand.base;
            best_moves = std::move(cand.moves);
          }
        }
      }
    }
    if (best_ok) {
      out.ok = true;
      out.base = best_place;
      out.moves = std::move(best_moves);
      return out;
    }
  }

  // Pass 3c: cross-segment relocation of movable non-`self` slots around `fixed`/`pinned` obstacles.
  if (segs.size() >= 2u) {
    // Precompute downward-packed tails for destination segments `d`.
    // When `d == self_seg_idx` (and `t != d`), `self` stays stationary at `self_base` during Step 1
    // so `self` is never spuriously moved inside `d` before relocating to `t`.
    std::vector<uint64_t> packed_tail(segs.size(), 0u);
    std::vector<std::vector<SlotMove>> pack_moves(segs.size());
    std::vector<uint64_t> pack_cost(segs.size(), 0u);
    for (size_t d = 0; d < segs.size(); ++d) {
      if (have_self && d == self_seg_idx) {
        uint64_t cur = segs[d].lo;
        bool ok_around_self = true;
        for (size_t i = 0; i < segs[d].mov.size(); ++i) {
          const auto& m = segs[d].mov[i];
          if (i < self_mov_idx) {
            const uint64_t nb = slot_align_up(cur);
            if (nb + m.rows > self_base) {
              ok_around_self = false;
              break;
            }
            if (nb != m.base) {
              pack_moves[d].push_back(SlotMove{m.id, static_cast<uint32_t>(nb)});
              pack_cost[d] += m.rows;
            }
            cur = nb + m.rows;
          } else if (i == self_mov_idx) {
            cur = static_cast<uint64_t>(self_base) + self_rows;
          } else {
            const uint64_t nb = slot_align_up(cur);
            if (nb != m.base) {
              pack_moves[d].push_back(SlotMove{m.id, static_cast<uint32_t>(nb)});
              pack_cost[d] += m.rows;
            }
            cur = nb + m.rows;
          }
        }
        packed_tail[d] = ok_around_self ? slot_align_up(cur) : segs[d].hi;
      } else {
        uint64_t cur = segs[d].lo;
        for (const auto& m : segs[d].mov) {
          const uint64_t nb = slot_align_up(cur);
          if (nb != m.base) {
            pack_moves[d].push_back(SlotMove{m.id, static_cast<uint32_t>(nb)});
            pack_cost[d] += m.rows;
          }
          cur = nb + m.rows;
        }
        packed_tail[d] = slot_align_up(cur);
      }
    }

    bool best_ok = false;
    uint64_t best_cost = std::numeric_limits<uint64_t>::max();
    uint32_t best_place = 0u;
    std::vector<SlotMove> best_moves;

    for (size_t t = 0; t < segs.size(); ++t) {
      if (segs[t].hi - segs[t].lo < need) continue;
      if (have_self && self_immovable && t != self_seg_idx) continue;

      std::vector<uint64_t> dst_tail = packed_tail;
      std::vector<bool> used_dst(segs.size(), false);
      std::vector<bool> evacuated(segs[t].mov.size(), false);
      std::vector<SlotMove> evac_moves;
      uint64_t evac_cost = 0u;

      auto check_t = [&](uint32_t* place_out,
                         std::vector<SlotMove>* t_pack_out,
                         uint64_t* t_pack_cost_out) -> bool {
        if (have_self && t == self_seg_idx) {
          std::vector<SlotExtent> rem;
          rem.reserve(segs[t].mov.size());
          size_t rem_self_idx = 0u;
          for (size_t i = 0; i < segs[t].mov.size(); ++i) {
            if (evacuated[i]) continue;
            if (segs[t].mov[i].id == self) rem_self_idx = rem.size();
            rem.push_back(segs[t].mov[i]);
          }
          return plan_in_segment_with_self(segs[t].lo, segs[t].hi, rem, rem_self_idx,
                                           self_immovable, need, place_out, t_pack_out,
                                           t_pack_cost_out);
        }
        uint64_t cur = segs[t].lo;
        uint64_t cost = 0u;
        if (t_pack_out) t_pack_out->clear();
        for (size_t i = 0; i < segs[t].mov.size(); ++i) {
          if (evacuated[i]) continue;
          const auto& m = segs[t].mov[i];
          const uint64_t nb = slot_align_up(cur);
          if (nb != m.base) {
            if (t_pack_out) t_pack_out->push_back(SlotMove{m.id, static_cast<uint32_t>(nb)});
            cost += m.rows;
          }
          cur = nb + m.rows;
        }
        const uint64_t tail = slot_align_up(cur);
        if (t_pack_cost_out) *t_pack_cost_out = cost;
        if (tail + need <= segs[t].hi) {
          if (place_out) *place_out = static_cast<uint32_t>(tail);
          return true;
        }
        return false;
      };

      bool t_fits = false;
      uint32_t t_place = 0u;
      std::vector<SlotMove> t_pack_moves;
      uint64_t t_pack_cost = 0u;

      for (size_t i = segs[t].mov.size(); i-- > 0u;) {
        const auto& m = segs[t].mov[i];
        if (have_self && m.id == self) continue;
        size_t best_d = segs.size();
        uint64_t best_d_free = std::numeric_limits<uint64_t>::max();
        for (size_t d = 0; d < segs.size(); ++d) {
          if (d == t) continue;
          const uint64_t start_d = slot_align_up(dst_tail[d]);
          if (segs[d].hi >= start_d && segs[d].hi - start_d >= m.rows) {
            const uint64_t free_d = segs[d].hi - start_d;
            if (best_d == segs.size() || free_d < best_d_free) {
              best_d = d;
              best_d_free = free_d;
            }
          }
        }
        if (best_d == segs.size()) continue;
        const uint64_t dst_base = slot_align_up(dst_tail[best_d]);
        used_dst[best_d] = true;
        dst_tail[best_d] = dst_base + m.rows;
        evacuated[i] = true;
        evac_moves.push_back(SlotMove{m.id, static_cast<uint32_t>(dst_base)});
        evac_cost += m.rows;

        if (check_t(&t_place, &t_pack_moves, &t_pack_cost)) {
          t_fits = true;
          break;
        }
      }

      if (t_fits) {
        uint64_t total_cost = evac_cost + t_pack_cost;
        std::vector<SlotMove> combined;
        for (size_t d = 0; d < segs.size(); ++d) {
          if (!used_dst[d]) continue;
          total_cost += pack_cost[d];
          combined.insert(combined.end(), pack_moves[d].begin(), pack_moves[d].end());
        }
        combined.insert(combined.end(), evac_moves.begin(), evac_moves.end());
        combined.insert(combined.end(), t_pack_moves.begin(), t_pack_moves.end());
        if (!best_ok || total_cost < best_cost) {
          SlotPlacement cand;
          cand.ok = true;
          cand.base = t_place;
          cand.moves = std::move(combined);
          if (validate_slot_placement(pool_rows, slots, cand, need, self)) {
            best_ok = true;
            best_cost = total_cost;
            best_place = cand.base;
            best_moves = std::move(cand.moves);
          }
        }
      } else if (have_self && !self_immovable && self_seg_idx < segs.size() &&
                 t != self_seg_idx && self_rows > 0u) {
        // Sub-pass 3c-2: 3-step swap via temporary free tail in `segs[t]`.
        // If `segs[t]` packed downward leaves `>= self_rows` at `[temp_self_base, segs[t].hi)`,
        // park `self` at `temp_self_base` first so `self_seg_idx` opens its full non-`self` capacity
        // to receive evacuated slots from `segs[t]`.
        std::vector<SlotMove> t_init_moves;
        std::vector<SlotExtent> t_packed = segs[t].mov;
        uint64_t cur_t = segs[t].lo;
        uint64_t swap_cost = 0u;
        for (auto& m : t_packed) {
          const uint64_t nb = slot_align_up(cur_t);
          if (nb != m.base) {
            t_init_moves.push_back(SlotMove{m.id, static_cast<uint32_t>(nb)});
            swap_cost += m.rows;
            m.base = static_cast<uint32_t>(nb);
          }
          cur_t = nb + m.rows;
        }
        const uint64_t t_packed_end = slot_align_up(cur_t);
        if (segs[t].hi >= self_rows) {
          const uint64_t temp_self_base =
              ((segs[t].hi - self_rows) / kSlotRowAlign) * kSlotRowAlign;
          if (temp_self_base >= t_packed_end) {
            // Recompute `self_seg_idx` downward pack now that `self` has vacated `self_seg_idx`.
            std::vector<uint64_t> swap_dst_tail = packed_tail;
            std::vector<std::vector<SlotMove>> swap_pack_moves = pack_moves;
            std::vector<uint64_t> swap_pack_cost = pack_cost;
            {
              swap_pack_moves[self_seg_idx].clear();
              swap_pack_cost[self_seg_idx] = 0u;
              uint64_t cur_s = segs[self_seg_idx].lo;
              for (const auto& m : segs[self_seg_idx].mov) {
                if (m.id == self) continue;
                const uint64_t nb = slot_align_up(cur_s);
                if (nb != m.base) {
                  swap_pack_moves[self_seg_idx].push_back(
                      SlotMove{m.id, static_cast<uint32_t>(nb)});
                  swap_pack_cost[self_seg_idx] += m.rows;
                }
                cur_s = nb + m.rows;
              }
              swap_dst_tail[self_seg_idx] = slot_align_up(cur_s);
            }

            std::vector<bool> swap_used_dst(segs.size(), false);
            std::vector<bool> swap_evac(t_packed.size(), false);
            std::vector<SlotMove> swap_evac_moves;
            uint64_t swap_evac_cost = 0u;
            bool swap_fits = false;
            uint32_t swap_place = 0u;
            std::vector<SlotMove> swap_t_repack;
            uint64_t swap_t_repack_cost = 0u;

            for (size_t i = t_packed.size(); i-- > 0u;) {
              const auto& m = t_packed[i];
              size_t best_d = segs.size();
              uint64_t best_d_free = std::numeric_limits<uint64_t>::max();
              for (size_t d = 0; d < segs.size(); ++d) {
                if (d == t) continue;
                const uint64_t start_d = slot_align_up(swap_dst_tail[d]);
                if (segs[d].hi >= start_d && segs[d].hi - start_d >= m.rows) {
                  const uint64_t free_d = segs[d].hi - start_d;
                  if (best_d == segs.size() || free_d < best_d_free) {
                    best_d = d;
                    best_d_free = free_d;
                  }
                }
              }
              if (best_d == segs.size()) continue;
              const uint64_t dst_base = slot_align_up(swap_dst_tail[best_d]);
              swap_used_dst[best_d] = true;
              swap_dst_tail[best_d] = dst_base + m.rows;
              swap_evac[i] = true;
              swap_evac_moves.push_back(SlotMove{m.id, static_cast<uint32_t>(dst_base)});
              swap_evac_cost += m.rows;

              uint64_t rem_cur = segs[t].lo;
              uint64_t rcost = 0u;
              swap_t_repack.clear();
              for (size_t k = 0; k < t_packed.size(); ++k) {
                if (swap_evac[k]) continue;
                const uint64_t nb = slot_align_up(rem_cur);
                if (nb != t_packed[k].base) {
                  swap_t_repack.push_back(SlotMove{t_packed[k].id, static_cast<uint32_t>(nb)});
                  rcost += t_packed[k].rows;
                }
                rem_cur = nb + t_packed[k].rows;
              }
              const uint64_t rem_tail = slot_align_up(rem_cur);
              if (rem_tail + need <= segs[t].hi) {
                swap_fits = true;
                swap_place = static_cast<uint32_t>(rem_tail);
                swap_t_repack_cost = rcost;
                break;
              }
            }

            if (swap_fits) {
              uint64_t total_cost =
                  swap_cost + self_rows + swap_evac_cost + swap_t_repack_cost;
              std::vector<SlotMove> combined = std::move(t_init_moves);
              combined.push_back(SlotMove{self, static_cast<uint32_t>(temp_self_base)});
              for (size_t d = 0; d < segs.size(); ++d) {
                if (!swap_used_dst[d]) continue;
                total_cost += swap_pack_cost[d];
                combined.insert(combined.end(), swap_pack_moves[d].begin(),
                                swap_pack_moves[d].end());
              }
              combined.insert(combined.end(), swap_evac_moves.begin(), swap_evac_moves.end());
              combined.insert(combined.end(), swap_t_repack.begin(), swap_t_repack.end());
              if (!best_ok || total_cost < best_cost) {
                SlotPlacement cand;
                cand.ok = true;
                cand.base = swap_place;
                cand.moves = std::move(combined);
                if (validate_slot_placement(pool_rows, slots, cand, need, self)) {
                  best_ok = true;
                  best_cost = total_cost;
                  best_place = cand.base;
                  best_moves = std::move(cand.moves);
                }
              }
            }
          }
        }
      }
    }
    if (best_ok) {
      out.ok = true;
      out.base = best_place;
      out.moves = std::move(best_moves);
      return out;
    }
  }

  return out;
}

}  // namespace detail

/// Room for `need` rows in a pool of `pool_rows`. `self` (or -1) is an existing slot that is being
/// grown or moved: its own range counts as free and keeping its base (in place) is preferred. Otherwise
/// the smallest fitting 64-aligned gap wins (lowest base breaks ties). If no gap is big enough, movable
/// slots are compacted/relocated around `fixed` and `pinned` obstacles without ever moving or evicting
/// `fixed`/`pinned` extents or double-counting `self`. Only when compaction cannot satisfy `need` are
/// least-recently-used movable slots (never `self`, `fixed`, or `pinned`) evicted, with reverse pruning
/// so older slots trapped in `< need` obstacle segments are never needlessly evicted.
inline SlotPlacement plan_slot_placement(uint32_t pool_rows, std::vector<SlotExtent> slots,
                                         uint32_t need, int self) {
  SlotPlacement out;
  if (need == 0u || need > pool_rows) return out;

  const std::vector<SlotExtent> orig_slots = slots;
  std::vector<SlotExtent> evicted_extents;
  for (;;) {
    SlotPlacement cand = detail::try_place_without_eviction(pool_rows, slots, need, self);
    if (cand.ok) {
      if (!evicted_extents.empty()) {
        // Reverse-prune any evicted slot (newest to oldest) that was not needed for placement
        // (e.g., an older tiny slot trapped behind a `fixed` obstacle in a `< need` segment).
        for (size_t k = evicted_extents.size(); k-- > 0u;) {
          std::vector<SlotExtent> probe = slots;
          probe.push_back(evicted_extents[k]);
          SlotPlacement probe_pl =
              detail::try_place_without_eviction(pool_rows, probe, need, self);
          if (probe_pl.ok) {
            slots = std::move(probe);
            cand = std::move(probe_pl);
            evicted_extents.erase(evicted_extents.begin() + static_cast<ptrdiff_t>(k));
          }
        }
        cand.evict.clear();
        cand.evict.reserve(evicted_extents.size());
        for (const auto& ev : evicted_extents) cand.evict.push_back(ev.id);
      }
      if (detail::validate_slot_placement(pool_rows, orig_slots, cand, need, self)) {
        return cand;
      }
      return SlotPlacement{};
    }

    // Evict the least recently used movable slot.
    auto victim = slots.end();
    for (auto it = slots.begin(); it != slots.end(); ++it) {
      if ((self != -1 && it->id == self) || it->pinned || it->fixed || it->rows == 0u) continue;
      if (victim == slots.end() || it->last_use < victim->last_use) victim = it;
    }
    if (victim == slots.end()) {
      return SlotPlacement{};
    }
    evicted_extents.push_back(*victim);
    slots.erase(victim);
  }
}

// ============================================================================
// v1.8 Ticket 07: Near-Capacity (809,088..819,200) Speculative Headroom Guard
// & ID-Safe Stateful SlotPool Manager
// ============================================================================

inline constexpr uint32_t kDefaultSpecLookaheadRows = 16u;

enum class SlotPoolStatus : uint8_t {
  Ok = 0,
  WaitForActiveSlots = 1,  // Active `fixed` slots hold capacity; caller waits/retries (`UNAVAILABLE`)
  ContextOverflow = 2,     // Request exceeds per-slot or pool ceiling (`OUT_OF_MEMORY`)
  InvalidSlot = 3,         // Unknown `slot_id` or illegal speculative step bounds
};

/// Clamps requested speculative verify batch size `requested_m` (e.g. M <= 16 for TreeWY/EAGLE-3 or
/// M <= 33 for copy-block) against BOTH `[slot_base, slot_base + slot_rows)` and `pool_rows`
/// (`819,200`), preventing speculative scratch writes from ever crossing `slot_rows` or `pool_rows`.
inline uint32_t clamp_speculative_verify_rows(uint32_t slot_base,
                                              uint32_t slot_rows,
                                              uint32_t seq_len,
                                              uint32_t pool_rows,
                                              uint32_t requested_m) noexcept {
  if (requested_m == 0u || slot_rows == 0u || pool_rows == 0u) return 0u;
  if (seq_len >= slot_rows || slot_base >= pool_rows) return 0u;
  if (static_cast<uint64_t>(slot_base) + slot_rows > pool_rows) return 0u;
  if (static_cast<uint64_t>(slot_base) + seq_len >= pool_rows) return 0u;
  const uint32_t rem_slot = slot_rows - seq_len;
  const uint32_t rem_pool = pool_rows - (slot_base + seq_len);
  return std::min({requested_m, rem_slot, rem_pool});
}

/// Stateful, ID-addressed KV-row `SlotPool` manager guarding `809,088..819,200` (`>= 98%`) near-capacity
/// multi-agent allocations, speculative `M <= 16` lookahead headroom, compactions, relocations, forks,
/// and LRU evictions without ever exposing raw vector pointers across mutations.
class SlotPool {
 public:
  struct Entry {
    int id = -1;
    uint32_t base = 0u;
    uint32_t rows = 0u;
    uint32_t seq_len = 0u;
    uint64_t last_use = 0ULL;
    bool pinned = false;
    bool fixed = false;
  };

  struct AcquireOutcome {
    SlotPoolStatus status = SlotPoolStatus::ContextOverflow;
    int slot_id = -1;
    uint32_t base = 0u;
    uint32_t rows = 0u;
    std::vector<int> evicted;
    std::vector<SlotMove> moves;
  };

  explicit SlotPool(uint32_t pool_rows,
                    uint32_t max_slots = 12u,
                    uint32_t max_slot_rows = 0u,
                    uint32_t spec_lookahead_rows = kDefaultSpecLookaheadRows) noexcept
      : pool_rows_((pool_rows >= kSlotRowAlign) ? ((pool_rows / kSlotRowAlign) * kSlotRowAlign)
                                                : 0u),
        max_slots_(std::max<uint32_t>(1u, std::min<uint32_t>(max_slots, 64u))),
        max_slot_rows_(max_slot_rows),
        spec_lookahead_rows_(std::max<uint32_t>(1u, spec_lookahead_rows)) {}

  uint32_t pool_rows() const noexcept { return pool_rows_; }
  uint32_t max_slots() const noexcept { return max_slots_; }
  uint32_t spec_lookahead_rows() const noexcept { return spec_lookahead_rows_; }
  size_t resident_count() const noexcept { return entries_.size(); }

  uint64_t rows_used() const noexcept {
    uint64_t total = 0ULL;
    for (const auto& e : entries_) total += e.rows;
    return total;
  }

  uint32_t free_rows() const noexcept {
    const uint64_t used = rows_used();
    return (used < pool_rows_) ? static_cast<uint32_t>(pool_rows_ - used) : 0u;
  }

  std::optional<Entry> find_slot(int slot_id) const noexcept {
    const int idx = index_of(slot_id);
    if (idx < 0) return std::nullopt;
    return entries_[static_cast<size_t>(idx)];
  }

  const std::vector<Entry>& entries() const noexcept { return entries_; }

  uint32_t effective_slot_cap(uint32_t req_context_cap = 0u) const noexcept {
    if (pool_rows_ == 0u) return 0u;
    uint32_t cap = (max_slot_rows_ > 0u) ? std::min(pool_rows_, max_slot_rows_) : pool_rows_;
    if (req_context_cap > 0u) cap = std::min(cap, req_context_cap);
    return (cap >= kSlotRowAlign) ? ((cap / kSlotRowAlign) * kSlotRowAlign) : 0u;
  }

  uint32_t compute_needed_rows(uint32_t prompt_tokens,
                               uint32_t max_new_tokens,
                               uint32_t slot_cap) const noexcept {
    if (slot_cap == 0u || prompt_tokens > slot_cap) return 0u;
    const uint32_t slack = std::max<uint32_t>(kSlotSlackRows, spec_lookahead_rows_);
    const uint64_t want =
        slot_align_up(static_cast<uint64_t>(prompt_tokens) + max_new_tokens + slack);
    return static_cast<uint32_t>(std::min<uint64_t>(want, slot_cap));
  }

  AcquireOutcome admit_new(uint32_t prompt_tokens,
                           uint32_t max_new_tokens,
                           bool mark_fixed = true,
                           uint32_t req_context_cap = 0u) {
    AcquireOutcome out{};
    const uint32_t cap = effective_slot_cap(req_context_cap);
    if (cap == 0u || prompt_tokens == 0u || prompt_tokens > cap) {
      out.status = SlotPoolStatus::ContextOverflow;
      return out;
    }
    // Require at least 1 decode row (or prompt-only when max_new_tokens == 0) inside `cap`.
    if (max_new_tokens > 0u && prompt_tokens >= cap) {
      out.status = SlotPoolStatus::ContextOverflow;
      return out;
    }
    const uint32_t need = compute_needed_rows(prompt_tokens, max_new_tokens, cap);
    if (need == 0u || need > pool_rows_) {
      out.status = SlotPoolStatus::ContextOverflow;
      return out;
    }

    // Enforce `max_slots_` ceiling BEFORE placement without mutating state if all slots are fixed/pinned.
    std::vector<Entry> sim = entries_;
    std::vector<int> pre_evicted;
    while (sim.size() >= max_slots_) {
      int victim_idx = -1;
      uint64_t oldest = std::numeric_limits<uint64_t>::max();
      for (size_t i = 0; i < sim.size(); ++i) {
        if (!sim[i].fixed && !sim[i].pinned && sim[i].last_use < oldest) {
          oldest = sim[i].last_use;
          victim_idx = static_cast<int>(i);
        }
      }
      if (victim_idx < 0) {
        out.status = any_immovable(sim, -1) ? SlotPoolStatus::WaitForActiveSlots
                                            : SlotPoolStatus::ContextOverflow;
        return out;
      }
      pre_evicted.push_back(sim[static_cast<size_t>(victim_idx)].id);
      sim.erase(sim.begin() + victim_idx);
    }

    const SlotPlacement pl = plan_slot_placement(pool_rows_, to_extents(sim, -1), need, -1);
    if (!pl.ok) {
      out.status = any_immovable(sim, -1) ? SlotPoolStatus::WaitForActiveSlots
                                          : SlotPoolStatus::ContextOverflow;
      return out;
    }

    apply_evictions(sim, pl.evict);
    if (!apply_moves(sim, pl.moves)) {
      out.status = SlotPoolStatus::ContextOverflow;
      return out;
    }

    Entry n{};
    n.id = next_id_++;
    n.base = pl.base;
    n.rows = need;
    n.seq_len = prompt_tokens;
    n.last_use = ++clock_;
    n.fixed = mark_fixed;
    sim.push_back(n);
    entries_ = std::move(sim);

    out.status = SlotPoolStatus::Ok;
    out.slot_id = n.id;
    out.base = n.base;
    out.rows = n.rows;
    out.evicted = std::move(pre_evicted);
    out.evicted.insert(out.evicted.end(), pl.evict.begin(), pl.evict.end());
    out.moves = pl.moves;
    return out;
  }

  AcquireOutcome grow_slot(int slot_id,
                           uint32_t prompt_tokens,
                           uint32_t max_new_tokens,
                           bool mark_fixed = true,
                           uint32_t req_context_cap = 0u) {
    AcquireOutcome out{};
    const int idx0 = index_of(slot_id);
    if (idx0 < 0) {
      out.status = SlotPoolStatus::InvalidSlot;
      return out;
    }
    const uint32_t cap = effective_slot_cap(req_context_cap);
    if (cap == 0u || prompt_tokens == 0u || prompt_tokens > cap ||
        (max_new_tokens > 0u && prompt_tokens >= cap)) {
      out.status = SlotPoolStatus::ContextOverflow;
      return out;
    }
    const uint32_t need = compute_needed_rows(prompt_tokens, max_new_tokens, cap);
    if (need == 0u || need > pool_rows_) {
      out.status = SlotPoolStatus::ContextOverflow;
      return out;
    }

    std::vector<Entry> sim = entries_;
    // An idle/resuming turn on `slot_id` is movable during placement unless externally pinned.
    const int sim_idx0 = index_in(sim, slot_id);
    if (sim_idx0 < 0) {
      out.status = SlotPoolStatus::InvalidSlot;
      return out;
    }

    const SlotPlacement pl = plan_slot_placement(pool_rows_, to_extents(sim, -1), need, slot_id);
    if (!pl.ok) {
      out.status = any_immovable(sim, slot_id) ? SlotPoolStatus::WaitForActiveSlots
                                               : SlotPoolStatus::ContextOverflow;
      return out;
    }

    apply_evictions(sim, pl.evict);
    if (!apply_moves(sim, pl.moves)) {
      out.status = SlotPoolStatus::ContextOverflow;
      return out;
    }
    const int target_idx = index_in(sim, slot_id);
    if (target_idx < 0) {
      out.status = SlotPoolStatus::InvalidSlot;
      return out;
    }
    Entry& target = sim[static_cast<size_t>(target_idx)];
    target.base = pl.base;
    target.rows = need;
    target.seq_len = prompt_tokens;
    target.last_use = ++clock_;
    target.fixed = mark_fixed;
    entries_ = std::move(sim);

    out.status = SlotPoolStatus::Ok;
    out.slot_id = slot_id;
    out.base = pl.base;
    out.rows = need;
    out.evicted = pl.evict;
    out.moves = pl.moves;
    return out;
  }

  AcquireOutcome fork_slot(int src_slot_id,
                           uint32_t reuse_tokens,
                           uint32_t total_prompt_tokens,
                           uint32_t max_new_tokens,
                           bool mark_fixed = true,
                           uint32_t req_context_cap = 0u) {
    AcquireOutcome out{};
    const int src_idx0 = index_of(src_slot_id);
    if (src_idx0 < 0) {
      out.status = SlotPoolStatus::InvalidSlot;
      return out;
    }
    if (reuse_tokens > entries_[static_cast<size_t>(src_idx0)].seq_len ||
        total_prompt_tokens < reuse_tokens || total_prompt_tokens == 0u) {
      out.status = SlotPoolStatus::InvalidSlot;
      return out;
    }
    const uint32_t cap = effective_slot_cap(req_context_cap);
    if (cap == 0u || total_prompt_tokens > cap ||
        (max_new_tokens > 0u && total_prompt_tokens >= cap)) {
      out.status = SlotPoolStatus::ContextOverflow;
      return out;
    }
    const uint32_t need = compute_needed_rows(total_prompt_tokens, max_new_tokens, cap);
    if (need == 0u || need > pool_rows_) {
      out.status = SlotPoolStatus::ContextOverflow;
      return out;
    }

    std::vector<Entry> sim = entries_;
    std::vector<int> pre_evicted;
    while (sim.size() >= max_slots_) {
      int victim_idx = -1;
      uint64_t oldest = std::numeric_limits<uint64_t>::max();
      for (size_t i = 0; i < sim.size(); ++i) {
        if (sim[i].id != src_slot_id && !sim[i].fixed && !sim[i].pinned &&
            sim[i].last_use < oldest) {
          oldest = sim[i].last_use;
          victim_idx = static_cast<int>(i);
        }
      }
      if (victim_idx < 0) {
        out.status = any_immovable(sim, -1) ? SlotPoolStatus::WaitForActiveSlots
                                            : SlotPoolStatus::ContextOverflow;
        return out;
      }
      pre_evicted.push_back(sim[static_cast<size_t>(victim_idx)].id);
      sim.erase(sim.begin() + victim_idx);
    }

    // Pin `src_slot_id` during placement so it is neither moved nor evicted before prefix copy.
    const SlotPlacement pl =
        plan_slot_placement(pool_rows_, to_extents(sim, src_slot_id), need, -1);
    if (!pl.ok) {
      out.status = any_immovable(sim, -1) ? SlotPoolStatus::WaitForActiveSlots
                                          : SlotPoolStatus::ContextOverflow;
      return out;
    }

    apply_evictions(sim, pl.evict);
    if (!apply_moves(sim, pl.moves) || index_in(sim, src_slot_id) < 0) {
      out.status = SlotPoolStatus::ContextOverflow;
      return out;
    }

    Entry n{};
    n.id = next_id_++;
    n.base = pl.base;
    n.rows = need;
    n.seq_len = total_prompt_tokens;
    n.last_use = ++clock_;
    n.fixed = mark_fixed;
    sim.push_back(n);
    entries_ = std::move(sim);

    out.status = SlotPoolStatus::Ok;
    out.slot_id = n.id;
    out.base = n.base;
    out.rows = n.rows;
    out.evicted = std::move(pre_evicted);
    out.evicted.insert(out.evicted.end(), pl.evict.begin(), pl.evict.end());
    out.moves = pl.moves;
    return out;
  }

  uint32_t allowed_speculative_rows(int slot_id, uint32_t requested_m) const noexcept {
    const int idx = index_of(slot_id);
    if (idx < 0) return 0u;
    const Entry& e = entries_[static_cast<size_t>(idx)];
    return clamp_speculative_verify_rows(e.base, e.rows, e.seq_len, pool_rows_, requested_m);
  }

  /// Validates a speculative verify step of `speculative_m_used` scratch rows (asserting zero OOB
  /// write past `slot.rows` or `pool_rows_`) and commits `accepted_tokens` (`1 .. speculative_m_used`).
  SlotPoolStatus commit_tokens(int slot_id,
                               uint32_t accepted_tokens,
                               uint32_t speculative_m_used = 1u) noexcept {
    const int idx = index_of(slot_id);
    if (idx < 0) return SlotPoolStatus::InvalidSlot;
    if (accepted_tokens == 0u || speculative_m_used < accepted_tokens) {
      return SlotPoolStatus::InvalidSlot;
    }
    Entry& e = entries_[static_cast<size_t>(idx)];
    const uint32_t allowed_m =
        clamp_speculative_verify_rows(e.base, e.rows, e.seq_len, pool_rows_, speculative_m_used);
    if (allowed_m < speculative_m_used) {
      return SlotPoolStatus::ContextOverflow;
    }
    e.seq_len += accepted_tokens;
    e.last_use = ++clock_;
    return SlotPoolStatus::Ok;
  }

  bool finish_turn_and_trim(int slot_id, bool keep_idle_headroom = true) noexcept {
    const int idx = index_of(slot_id);
    if (idx < 0) return false;
    Entry& e = entries_[static_cast<size_t>(idx)];
    e.fixed = false;
    const uint32_t extra_headroom =
        keep_idle_headroom ? slot_idle_headroom_rows(pool_rows_) : 0u;
    const uint32_t min_lookahead_extra =
        (spec_lookahead_rows_ > kSlotSlackRows) ? (spec_lookahead_rows_ - kSlotSlackRows) : 0u;
    e.rows = slot_trimmed_rows(e.seq_len, e.rows,
                               std::max<uint32_t>(extra_headroom, min_lookahead_extra));
    e.last_use = ++clock_;
    return true;
  }

  bool set_fixed(int slot_id, bool fixed) noexcept {
    const int idx = index_of(slot_id);
    if (idx < 0) return false;
    entries_[static_cast<size_t>(idx)].fixed = fixed;
    return true;
  }

  bool set_pinned(int slot_id, bool pinned) noexcept {
    const int idx = index_of(slot_id);
    if (idx < 0) return false;
    entries_[static_cast<size_t>(idx)].pinned = pinned;
    return true;
  }

  bool evict_slot(int slot_id) noexcept {
    const int idx = index_of(slot_id);
    if (idx < 0) return false;
    if (entries_[static_cast<size_t>(idx)].fixed || entries_[static_cast<size_t>(idx)].pinned) {
      return false;
    }
    entries_.erase(entries_.begin() + idx);
    return true;
  }

  bool verify_invariants() const noexcept {
    if (entries_.size() > max_slots_) return false;
    uint64_t sum_rows = 0ULL;
    for (size_t i = 0; i < entries_.size(); ++i) {
      const auto& a = entries_[i];
      if (a.id < 0 || a.rows == 0u || (a.base % kSlotRowAlign) != 0u ||
          (a.rows % kSlotRowAlign) != 0u) {
        return false;
      }
      if (a.seq_len > a.rows) return false;
      if (static_cast<uint64_t>(a.base) + a.rows > pool_rows_) return false;
      sum_rows += a.rows;
      for (size_t j = i + 1u; j < entries_.size(); ++j) {
        const auto& b = entries_[j];
        if (a.id == b.id) return false;
        if (static_cast<uint64_t>(a.base) < static_cast<uint64_t>(b.base) + b.rows &&
            static_cast<uint64_t>(b.base) < static_cast<uint64_t>(a.base) + a.rows) {
          return false;
        }
      }
    }
    return sum_rows <= pool_rows_;
  }

 private:
  static int index_in(const std::vector<Entry>& vec, int slot_id) noexcept {
    for (size_t i = 0; i < vec.size(); ++i) {
      if (vec[i].id == slot_id) return static_cast<int>(i);
    }
    return -1;
  }

  int index_of(int slot_id) const noexcept { return index_in(entries_, slot_id); }

  static bool any_immovable(const std::vector<Entry>& vec, int exclude_id) noexcept {
    for (const auto& e : vec) {
      if (e.id == exclude_id) continue;
      if (e.fixed || e.pinned) return true;
    }
    return false;
  }

  static std::vector<SlotExtent> to_extents(const std::vector<Entry>& vec, int pin_id) {
    std::vector<SlotExtent> out;
    out.reserve(vec.size());
    for (const auto& e : vec) {
      out.push_back(SlotExtent{e.id, e.base, e.rows, e.last_use,
                               e.pinned || (pin_id != -1 && e.id == pin_id), e.fixed});
    }
    return out;
  }

  static void apply_evictions(std::vector<Entry>& vec, const std::vector<int>& evict_ids) {
    for (int eid : evict_ids) {
      const int idx = index_in(vec, eid);
      if (idx >= 0) vec.erase(vec.begin() + idx);
    }
  }

  bool apply_moves(std::vector<Entry>& vec, const std::vector<SlotMove>& moves) const noexcept {
    for (const auto& mv : moves) {
      const int idx = index_in(vec, mv.id);
      if (idx < 0) return false;
      Entry& e = vec[static_cast<size_t>(idx)];
      if (e.fixed || e.pinned) return false;
      if ((mv.new_base % kSlotRowAlign) != 0u ||
          static_cast<uint64_t>(mv.new_base) + e.rows > pool_rows_) {
        return false;
      }
      for (const auto& other : vec) {
        if (other.id == e.id) continue;
        if (static_cast<uint64_t>(mv.new_base) < static_cast<uint64_t>(other.base) + other.rows &&
            static_cast<uint64_t>(other.base) < static_cast<uint64_t>(mv.new_base) + e.rows) {
          return false;
        }
      }
      e.base = mv.new_base;
    }
    return true;
  }

  uint32_t pool_rows_ = 0u;
  uint32_t max_slots_ = 8u;
  uint32_t max_slot_rows_ = 0u;
  uint32_t spec_lookahead_rows_ = kDefaultSpecLookaheadRows;
  int next_id_ = 1;
  uint64_t clock_ = 0ULL;
  std::vector<Entry> entries_;
};

struct StickyRelocationPlan {
  bool relocate = false;
  uint32_t new_slot_base = 0;
  uint32_t moved_bound_base = 0;
};

/// Ticket 44: decide whether an idle bound slot (`bound_id`) currently sitting at `active_slot_base`
/// should relocate to a free gap so a new unrelated conversation can reuse `active_slot_base`.
/// Only small idle conversations (`bound_seq_len <= kStickyRelocateMaxSeqLen == 2048`) that fit into
/// an existing free gap without eviction or compaction are relocated; `10K-200K` conversations stay
/// put (`relocate = false`, zero KV rows copied).
inline StickyRelocationPlan plan_sticky_new_slot_relocation(
    uint32_t pool_rows,
    const std::vector<SlotExtent>& slots,
    int bound_id,
    uint32_t bound_seq_len,
    uint32_t active_slot_base,
    uint32_t need,
    bool sticky_enabled) {
  StickyRelocationPlan out;
  if (!sticky_enabled || bound_id < 0 || need == 0u || need > pool_rows ||
      bound_seq_len > kStickyRelocateMaxSeqLen) {
    return out;
  }
  const SlotExtent* bound = nullptr;
  for (const auto& s : slots) {
    if (s.id == bound_id) {
      bound = &s;
      break;
    }
  }
  if (bound == nullptr || bound->fixed || bound->pinned || bound->rows == 0u ||
      bound->base != active_slot_base) {
    return out;
  }
  const uint32_t bb = bound->base;
  if (static_cast<uint64_t>(bb) + need > pool_rows) return out;
  std::vector<SlotExtent> e;
  e.reserve(slots.size());
  for (const auto& o : slots) {
    if (o.id == bound->id || o.rows == 0u) continue;
    if (static_cast<uint64_t>(o.base) < static_cast<uint64_t>(bb) + need &&
        static_cast<uint64_t>(bb) < static_cast<uint64_t>(o.base) + o.rows) {
      return out;
    }
    SlotExtent x = o;
    x.pinned = false;
    e.push_back(x);
  }
  e.push_back(SlotExtent{-2, bb, need, ~0ULL, /*pinned=*/true, /*fixed=*/false});
  const SlotPlacement bp = plan_slot_placement(pool_rows, std::move(e), bound->rows, -1);
  if (bp.ok && bp.evict.empty() && bp.moves.empty()) {
    out.relocate = true;
    out.new_slot_base = bb;
    out.moved_bound_base = bp.base;
  }
  return out;
}

/// One resident conversation as the reuse planner sees it.
struct SlotReuseView {
  int id = -1;
  const std::vector<uint32_t>* history = nullptr;  // tokens whose KV rows are valid: [0, seq_len)
  uint32_t seq_len = 0;
  /// Where the slot's own last message ends in its last prompt (`slot_own_from`; 0 = none). A prompt
  /// that repeats at least this much continues the slot's own conversation (clients resend earlier
  /// messages verbatim; only the generation prompt after it may change); one that diverges earlier,
  /// e.g. inside the last user message, is another agent sharing a start, and is forked.
  uint32_t own_from = 0;
  bool recurrent_live = false;  // the shared state arena holds this slot's state at seq_len
  uint64_t last_use = 0;
  /// Ticket 32b: a request is in flight on this slot. Its rows [0, seq_len) are stable and may be
  /// forked, but it is never reused in place (a client retry of a running prompt, or a second agent
  /// whose prompt covers a mid-request slot's `own_from` of 0, would otherwise write into it).
  bool busy = false;
  /// V08 (ADR-0010 section 4): the images in this slot's rows. A prompt may reuse a prefix of
  /// `history` only up to where its spans agree with these.
  arcjet::vision::SpanQuery vision{};
};

enum class SlotReuseAction : uint8_t { NewSlot = 0, InPlace = 1, Fork = 2 };

struct SlotReuseDecision {
  SlotReuseAction action = SlotReuseAction::NewSlot;
  int slot = -1;           // InPlace: the slot to reuse; Fork: the source slot
  uint32_t reuse_pos = 0;  // tokens the chosen slot can reuse (live length or a checkpoint position)
  uint32_t lcp = 0;        // shared prefix with that slot's history
  bool live = false;       // reuse_pos is the zero-copy live state (no checkpoint upload)
};

/// Longest common prefix of `a[0, a_len)` and `b`, at most `cap`.
inline uint32_t slot_common_prefix(const std::vector<uint32_t>& a, uint32_t a_len,
                                   const std::vector<uint32_t>& b, uint32_t cap) noexcept {
  const uint32_t lim = std::min<uint32_t>(
      {cap, a_len, static_cast<uint32_t>(a.size()), static_cast<uint32_t>(b.size())});
  uint32_t n = 0u;
  while (n < lim && a[n] == b[n]) ++n;
  return n;
}

/// Ticket 32a: is an SSD restore to `disk_pos` worth it when RAM can resume at `ram_pos`? Reading the
/// prefix back costs about 28 us per token (42 KB/token at ~1.5 GB/s, NAS 32_*: 1.2-5.6 s for 40K),
/// re-prefilling costs about 2 ms per token, so the SSD must save at least disk_pos/64 tokens. With
/// nothing in RAM any SSD hit wins. (NAS soak: SSD restores of 1.2-5.6 s were chosen to save 64 tokens.)
inline bool ssd_restore_worth_it(uint32_t disk_pos, uint32_t ram_pos) noexcept {
  if (disk_pos <= ram_pos) return false;
  if (ram_pos == 0u) return true;
  return (disk_pos - ram_pos) >= std::max<uint32_t>(64u, disk_pos / 64u);
}

/// End of the last complete chat message in `prompt` (just past `<|im_end|>` and its newline), i.e. where
/// the trailing generation prompt starts; `prompt.size()` when the prompt has no chat markup.
inline uint32_t slot_own_from(const std::vector<uint32_t>& prompt, uint32_t im_start_id,
                              uint32_t im_end_id) noexcept {
  for (size_t i = prompt.size(); i-- > 0u;) {
    if (prompt[i] != im_end_id) continue;
    size_t end = i + 1u;
    if (end < prompt.size() && prompt[end] != im_start_id) ++end;  // the newline after <|im_end|>
    return static_cast<uint32_t>(end);
  }
  return static_cast<uint32_t>(prompt.size());
}

/// Ticket 32a: a large SSD capture of the live conversation (`history[0, seq_len)`, last prompt's own
/// part ending at `own_from`) was deferred to idle. Must it be written before `tokens` is prefilled?
/// Not when the prompt continues that conversation (it repeats it at least through `own_from`): the
/// request's own capture then covers the prefix. Otherwise the rows are about to be overwritten
/// (slots off: the one conversation is replaced) and the capture would be lost.
inline bool pending_capture_must_run_first(const std::vector<uint32_t>& history, uint32_t seq_len,
                                           uint32_t own_from, const std::vector<uint32_t>& tokens) noexcept {
  if (seq_len == 0u) return false;
  if (own_from == 0u) return true;
  return slot_common_prefix(history, seq_len, tokens, ~0u) < own_from;
}

/// v1.7 Ticket 06 (Stage A5 fix): unified prefix-reuse caps shared by `plan_slot_reuse`,
/// `Qwen4Runner::reuse_limits`, and `Qwen4Runner::restore_best_prefix_checkpoint`.
/// - `aligned_max_reuse`: preserves 64-aligned chunk parity for 64-aligned checkpoints.
/// - `unaligned_max_reuse`: `total_len - 1` (always >= 1 suffix token recomputed), used strictly for
///   zero-copy exact live hits and exact unaligned turn-boundary / pre-`<think>` checkpoints.
struct SlotReuseLimits {
  uint32_t aligned_max_reuse = 0u;
  uint32_t unaligned_max_reuse = 0u;
  uint32_t align_mod = 1u;
};

inline SlotReuseLimits compute_slot_reuse_limits(uint32_t total_len,
                                                 uint32_t max_chunk,
                                                 bool use_align64) noexcept {
  SlotReuseLimits lim{};
  if (total_len <= 1u) return lim;
  const bool align64 = use_align64 && total_len >= kSlotRowAlign;
  const uint32_t rem_chunk = (max_chunk > 0u) ? (total_len % max_chunk) : 0u;
  uint32_t min_suffix = 1u;
  if (align64) {
    min_suffix = (rem_chunk > 0u && rem_chunk < kSlotRowAlign) ? rem_chunk : kSlotRowAlign;
  }
  lim.aligned_max_reuse = (total_len > min_suffix) ? (total_len - min_suffix) : 0u;
  lim.unaligned_max_reuse = total_len - 1u;
  lim.align_mod = align64 ? kSlotRowAlign : 1u;
  return lim;
}

/// Decides whether an unaligned turn-boundary / pre-`<think>` checkpoint `eod_pos` beats the best
/// 64-aligned checkpoint `aligned_pos` while preserving 64-aligned parity for interior checkpoints.
inline bool prefer_unaligned_checkpoint(uint32_t eod_pos,
                                        uint32_t aligned_pos,
                                        uint32_t lcp_aligned,
                                        uint32_t lcp_unaligned,
                                        uint32_t align_mod) noexcept {
  if (eod_pos == 0u || eod_pos > lcp_unaligned || eod_pos <= aligned_pos) return false;
  if (eod_pos > lcp_aligned && eod_pos != lcp_unaligned &&
      (align_mod <= 1u || (eod_pos % align_mod) == 0u)) {
    return false;
  }
  return (eod_pos == lcp_unaligned || aligned_pos == 0u || (eod_pos - aligned_pos) >= kSlotRowAlign);
}

/// Pick the resident slot that lets `tokens` reuse the most, and whether to reuse it in place or fork
/// its shared prefix into a new slot. `max_reuse` and `align_mod` are the engine's 64-aligned limits
/// (`aligned_max_reuse`); zero-copy exact live hits and exact unaligned turn-boundary / pre-`<think>`
/// checkpoints additionally allow `unaligned_max_reuse = tokens.size() - 1` so `<64`-token follow-up
/// turns never fall back to a stale 64-aligned checkpoint. `checkpoint_at` returns the deepest host
/// checkpoint position `<= lcp_aligned` (multiple of `align_mod`) matching `tokens`, or 0. At the
/// same depth, an idle `InPlace` continuation wins over `Fork`; among `Fork` candidates, the smallest
/// `seq_len` covering `reuse_pos` wins (minimizing slot contention), then idle over busy, then most
/// recently used.
inline SlotReuseDecision plan_slot_reuse(const std::vector<SlotReuseView>& slots,
                                         const std::vector<uint32_t>& tokens, uint32_t max_reuse,
                                         uint32_t align_mod,
                                         const std::function<uint32_t(uint32_t lcp)>& checkpoint_at,
                                         const std::function<uint32_t(uint32_t lcp)>&
                                             checkpoint_at_unaligned = {},
                                         const arcjet::vision::SpanQuery& req_vision = {}) {
  const uint32_t unaligned_max_reuse =
      (tokens.size() > 1u) ? static_cast<uint32_t>(tokens.size() - 1u) : 0u;
  SlotReuseDecision best;
  uint64_t best_use = 0u;
  uint32_t best_seq_len = ~0u;
  bool best_busy = true;
  for (const auto& s : slots) {
    if (s.history == nullptr || s.seq_len == 0u) continue;
    // V08: the shared prefix stops where the slot's images and the request's disagree (and
    // never inside an image). Two text-only sides cost one branch.
    const uint32_t lcp_aligned = arcjet::vision::clip_cut(
        s.vision, req_vision, slot_common_prefix(*s.history, s.seq_len, tokens, max_reuse));
    const uint32_t lcp_unaligned = arcjet::vision::clip_cut(
        s.vision, req_vision, slot_common_prefix(*s.history, s.seq_len, tokens, unaligned_max_reuse));
    if (lcp_aligned == 0u && lcp_unaligned == 0u) continue;
    uint32_t pos = 0u;
    uint32_t chosen_lcp = lcp_aligned;
    bool live = false;
    // Ticket 02 (v1.6) + Ticket 06 (v1.7 Stage A5): the live recurrent state is exact at any kept
    // boundary (aligned or the rewound emitted-token boundary), including <64-token follow-up turns.
    if (s.recurrent_live && !s.busy && lcp_unaligned == s.seq_len &&
        s.history->size() == s.seq_len) {
      pos = s.seq_len;
      chosen_lcp = lcp_unaligned;
      live = true;
    } else {
      pos = (checkpoint_at && lcp_aligned > 0u) ? checkpoint_at(lcp_aligned) : 0u;
      if (pos > lcp_aligned) pos = 0u;  // defensive: a checkpoint past the shared prefix has no KV rows here
      // Ticket 02 + Ticket 06 (Stage A5): exact unaligned end-of-decode / pre-<think> checkpoints
      // are queryable up to `unaligned_max_reuse = total_len - 1`.
      if (checkpoint_at_unaligned && lcp_unaligned > 0u) {
        const uint32_t eod = checkpoint_at_unaligned(lcp_unaligned);
        if (prefer_unaligned_checkpoint(eod, pos, lcp_aligned, lcp_unaligned, align_mod)) {
          pos = eod;
          chosen_lcp = lcp_unaligned;
        }
      }
      // Ticket 54: zero-copy live_hit rescue when decode ended at a non-64-aligned length and
      // either no checkpoint exists or live state is >= 64 tokens ahead of the deepest checkpoint.
      if (s.recurrent_live && !s.busy && lcp_unaligned == s.seq_len &&
          s.history->size() == s.seq_len &&
          (pos == 0u || (lcp_unaligned > pos && (lcp_unaligned - pos) >= kSlotRowAlign))) {
        pos = s.seq_len;
        chosen_lcp = lcp_unaligned;
        live = true;
      }
    }
    if (pos == 0u) continue;
    // The decision uses the uncapped shared prefix: `lcp` stops at `max_reuse` (a suffix is always
    // recomputed), which says nothing about whose conversation this is. V08: the same tokens with
    // another picture is another conversation, so it is forked, never continued in place.
    const uint32_t full = slot_common_prefix(*s.history, s.seq_len, tokens, ~0u);
    const bool same_pictures = arcjet::vision::same_pictures_before(s.vision, req_vision, full);
    const SlotReuseAction action = (!s.busy && full >= s.own_from && same_pictures)
                                       ? SlotReuseAction::InPlace
                                       : SlotReuseAction::Fork;
    const bool own = action == SlotReuseAction::InPlace;
    const bool best_own = best.slot >= 0 && best.action == SlotReuseAction::InPlace;
    bool better = false;
    if (pos != best.reuse_pos) {
      better = (pos > best.reuse_pos);
    } else if (best.slot < 0) {
      better = true;
    } else if (own != best_own) {
      better = own;
    } else if (own) {
      better = (live != best.live) ? live : (s.last_use > best_use);
    } else {
      if (s.seq_len != best_seq_len) {
        better = (s.seq_len < best_seq_len);
      } else if (s.busy != best_busy) {
        better = !s.busy;
      } else {
        better = (s.last_use > best_use);
      }
    }
    if (better) {
      best.slot = s.id;
      best.reuse_pos = pos;
      best.lcp = chosen_lcp;
      best.live = live;
      best.action = action;
      best_use = s.last_use;
      best_seq_len = s.seq_len;
      best_busy = s.busy;
    }
  }
  if (best.slot < 0) return SlotReuseDecision{};
  return best;
}

/// Ticket 54 (v1.4 Roadmap #8): `USM_Device` KV pool-size trimming recommendation for
/// `ARCJET_KV_POOL_ROWS` headroom across FP16 (`bytes_per_kv_elem_x2 == 4`), Q8g32 (`== 2`), and
/// NVFP4 (`== 1`), including FP16 Indexer rows (`idx_k_raw + idx_k_pool / kpool`) and optional
/// MTP QSA layer (matching `qwen4_kv_quant.h`: Q8g32 = 288 B/head = 1,152 B K+V + 320 B Indexer =
/// 1,472 B/layer -> 16,192 B/tok across 11 QSA layers). Pure host arithmetic.
struct KvPoolTrimRecommendation {
  uint64_t bytes_per_row = 0ULL;       // Total QSA K+V + scale + Indexer bytes per logical row
  uint32_t recommended_rows = 0u;      // 64-aligned recommended `ARCJET_KV_POOL_ROWS` fitting budget
  uint32_t recommended_pages = 0u;     // `recommended_rows / 64` physical pages
  uint64_t estimated_pool_bytes = 0ULL;
};

inline KvPoolTrimRecommendation recommend_kv_pool_rows(uint32_t qsa_layers,
                                                       uint32_t num_kv_heads,
                                                       uint32_t head_dim,
                                                       uint32_t bytes_per_kv_elem_x2,
                                                       uint64_t budget_bytes,
                                                       uint32_t indexer_head_dim = 128u,
                                                       uint32_t kpool = 4u,
                                                       bool include_mtp_layer = true) noexcept {
  KvPoolTrimRecommendation rec{};
  if (qsa_layers == 0u || num_kv_heads == 0u || head_dim == 0u || bytes_per_kv_elem_x2 == 0u) {
    return rec;
  }
  const uint64_t kv_elems_per_layer = 2ULL * static_cast<uint64_t>(num_kv_heads) * head_dim;
  const uint64_t data_bytes_per_layer = (kv_elems_per_layer * bytes_per_kv_elem_x2) / 2ULL;
  // Exact group-scale metadata overhead matching `qwen4_kv_quant.h`:
  //   - Q8g32 (`elem_x2 == 2`): `half2(scale, min)` = 4 B per 32 elems (288 B/head, 1,152 B/layer)
  //   - NVFP4 (`elem_x2 == 1`): FP8 E4M3 scale = 1 B per 16 elems (144 B/head, 576 B/layer)
  //   - FP16  (`elem_x2 == 4`): 0 B scale (512 B/head, 2,048 B/layer)
  uint64_t scale_bytes_per_layer = 0ULL;
  if (bytes_per_kv_elem_x2 == 2u) {
    scale_bytes_per_layer = (kv_elems_per_layer / 32ULL) * 4ULL;
  } else if (bytes_per_kv_elem_x2 == 1u) {
    scale_bytes_per_layer = (kv_elems_per_layer / 16ULL);
  }
  const uint64_t idx_raw_bytes = static_cast<uint64_t>(indexer_head_dim) * sizeof(uint16_t);
  const uint64_t idx_pool_bytes = (kpool > 0u) ? (idx_raw_bytes / kpool) : 0ULL;
  const uint64_t eff_layers = static_cast<uint64_t>(qsa_layers) + (include_mtp_layer ? 1ULL : 0ULL);
  rec.bytes_per_row =
      eff_layers * (data_bytes_per_layer + scale_bytes_per_layer + idx_raw_bytes + idx_pool_bytes);
  if (rec.bytes_per_row == 0ULL) return rec;
  const uint64_t raw_rows = budget_bytes / rec.bytes_per_row;
  const uint64_t aligned_rows = (raw_rows / kSlotRowAlign) * kSlotRowAlign;
  rec.recommended_rows = static_cast<uint32_t>(std::min<uint64_t>(aligned_rows, 0xFFFFFFC0ULL));
  rec.recommended_pages = rec.recommended_rows / kSlotRowAlign;
  rec.estimated_pool_bytes = static_cast<uint64_t>(rec.recommended_rows) * rec.bytes_per_row;
  return rec;
}

// ============================================================================
// Ticket 54: Pure-Host Stochastic Leviathan-Chen, `min_p`, & Constrained Redraw
// (compiled on both macOS host and Linux GPU builds; unit-tested in test_slot_pool)
// ============================================================================

inline constexpr uint32_t t54_philox4x32_10_word0(uint32_t seed_lo,
                                                  uint32_t seed_hi,
                                                  uint32_t c0,
                                                  uint32_t c1,
                                                  uint32_t c2 = 0u,
                                                  uint32_t c3 = 0u) noexcept {
  constexpr uint32_t kM0 = 0xD2511F53u;
  constexpr uint32_t kM1 = 0xCD9E8D57u;
  constexpr uint32_t kW0 = 0x9E3779B9u;
  constexpr uint32_t kW1 = 0xBB67AE85u;
  uint32_t k0 = seed_lo, k1 = seed_hi;
  uint32_t x0 = c0, x1 = c1, x2 = c2, x3 = c3;
  for (uint32_t r = 0u; r < 10u; ++r) {
    const uint64_t p0 = static_cast<uint64_t>(kM0) * static_cast<uint64_t>(x0);
    const uint64_t p1 = static_cast<uint64_t>(kM1) * static_cast<uint64_t>(x2);
    const uint32_t nx0 = static_cast<uint32_t>(p1 >> 32u) ^ x1 ^ k0;
    const uint32_t nx1 = static_cast<uint32_t>(p1);
    const uint32_t nx2 = static_cast<uint32_t>(p0 >> 32u) ^ x3 ^ k1;
    const uint32_t nx3 = static_cast<uint32_t>(p0);
    x0 = nx0; x1 = nx1; x2 = nx2; x3 = nx3;
    k0 += kW0; k1 += kW1;
  }
  return x0;
}

inline constexpr float t54_philox_uniform_01(uint32_t r) noexcept {
  return static_cast<float>(r >> 9u) * (1.0f / 8388608.0f) + (0.5f / 8388608.0f);
}

struct SparseTokenProb {
  uint32_t id = 0u;
  float prob = 0.0f;
};

/// Build normalized active probability distribution from logits applying:
///   1. optional active `constraint->allows(id)` mask,
///   2. descending `(logit, -id)` sort + optional `top_k` cap,
///   3. `min_p` filter BEFORE `top_p` (`logit >= max_logit + temperature * log(min_p)`),
///   4. `top_p` nucleus truncation (`top_p <= 0.0f` returns top-1 only, matching `token_select_sample_cpu_ref`),
///   5. exact normalization (`sum(prob) == 1.0`).
inline void build_filtered_probs_min_p(const float* logits,
                                       uint32_t vocab_size,
                                       float temperature,
                                       uint32_t top_k,
                                       float top_p,
                                       float min_p,
                                       const TokenConstraint* constraint,
                                       std::vector<SparseTokenProb>& out) {
  out.clear();
  if (logits == nullptr || vocab_size == 0u) return;
  const bool use_mask = (constraint != nullptr && constraint->active());

  struct Cand {
    float val;
    uint32_t id;
  };
  std::vector<Cand> cands;
  cands.reserve(top_k > 0u ? std::min<uint32_t>(top_k, vocab_size) : std::min<uint32_t>(vocab_size, 256u));
  for (uint32_t i = 0u; i < vocab_size; ++i) {
    const float v = logits[i];
    if (!std::isfinite(v)) continue;
    if (use_mask && !constraint->allows(i)) continue;
    cands.push_back(Cand{v, i});
  }
  if (cands.empty()) return;

  auto cmp = [](const Cand& a, const Cand& b) noexcept {
    return (a.val != b.val) ? (a.val > b.val) : (a.id < b.id);
  };
  if (top_k > 0u && top_k < cands.size()) {
    std::partial_sort(cands.begin(), cands.begin() + static_cast<ptrdiff_t>(top_k), cands.end(), cmp);
    cands.resize(top_k);
  } else {
    std::sort(cands.begin(), cands.end(), cmp);
  }

  // Greedy, top_k == 1, or top_p <= 0.0f collapses cleanly to top-1 (matching `token_select_sample_cpu_ref`).
  if (temperature <= 0.0f || top_k == 1u || top_p <= 0.0f || cands.size() == 1u) {
    out.push_back(SparseTokenProb{cands[0].id, 1.0f});
    return;
  }

  const float max_logit = cands[0].val;
  const float inv_t = 1.0f / temperature;
  const float min_p_clamped = std::clamp(min_p, 0.0f, 1.0f);
  const float min_p_thresh =
      (min_p_clamped > 0.0f) ? (max_logit + temperature * std::log(min_p_clamped))
                             : -std::numeric_limits<float>::infinity();

  std::vector<double> weights;
  weights.reserve(cands.size());
  double total_w = 0.0;
  for (size_t i = 0u; i < cands.size(); ++i) {
    if (i > 0u && cands[i].val < min_p_thresh) break;
    const double w = std::exp(static_cast<double>((cands[i].val - max_logit) * inv_t));
    weights.push_back(w);
    total_w += w;
  }
  if (weights.empty() || !(total_w > 0.0)) {
    out.push_back(SparseTokenProb{cands[0].id, 1.0f});
    return;
  }

  const double eff_top_p = (top_p < 1.0f) ? static_cast<double>(top_p) : 1.0;
  double keep_w = 0.0;
  size_t keep_n = 0u;
  for (size_t i = 0u; i < weights.size(); ++i) {
    keep_w += weights[i];
    keep_n = i + 1u;
    if (eff_top_p < 1.0 && (keep_w / total_w) >= eff_top_p) break;
  }

  out.reserve(keep_n);
  for (size_t i = 0u; i < keep_n; ++i) {
    out.push_back(SparseTokenProb{cands[i].id, static_cast<float>(weights[i] / keep_w)});
  }
}

/// Pure-host deterministic Philox-keyed constrained 1-row sampler with `temperature`, `top_k`,
/// `top_p` (`top_p <= 0.0f` -> top-1), and `min_p` (applied before `top_p`).
inline uint32_t sample_row_constrained_min_p(const float* logits,
                                             uint32_t vocab_size,
                                             float temperature,
                                             float top_p,
                                             uint32_t top_k,
                                             float min_p,
                                             uint64_t seed64,
                                             uint32_t seq_pos,
                                             const TokenConstraint& constraint) {
  std::vector<SparseTokenProb> probs;
  build_filtered_probs_min_p(logits, vocab_size, temperature, top_k, top_p, min_p, &constraint,
                             probs);
  if (probs.empty()) return constraint.fallback_token();
  if (probs.size() == 1u) return probs[0].id;
  const uint32_t seed_lo = static_cast<uint32_t>(seed64);
  const uint32_t seed_hi = static_cast<uint32_t>(seed64 >> 32u);
  const double u = static_cast<double>(
      t54_philox_uniform_01(t54_philox4x32_10_word0(seed_lo, seed_hi, seq_pos, /*subseq=*/1u)));
  double acc = 0.0;
  for (const auto& sp : probs) {
    acc += static_cast<double>(sp.prob);
    if (u <= acc) return sp.id;
  }
  return probs.back().id;
}

/// Exact single-position Leviathan-Chen speculative rejection + normalized residual `max(0, p - q)`
/// draw using deterministic position-keyed Philox counters.
/// When `point_mass_draft` is true (deterministic lookup / forced draft, `q(d) = 1`), draws from
/// `target_p` and accepts iff `drawn == draft_tok`.
inline uint32_t verify_leviathan_chen_step(uint32_t draft_tok,
                                           const std::vector<SparseTokenProb>& target_p,
                                           const std::vector<SparseTokenProb>& draft_q,
                                           bool point_mass_draft,
                                           uint64_t seed64,
                                           uint32_t seq_pos,
                                           bool* accepted_out) {
  if (accepted_out) *accepted_out = false;
  if (target_p.empty()) return draft_tok;

  const uint32_t seed_lo = static_cast<uint32_t>(seed64);
  const uint32_t seed_hi = static_cast<uint32_t>(seed64 >> 32u);

  auto sample_from = [](const std::vector<SparseTokenProb>& dist, double u) noexcept -> uint32_t {
    double acc = 0.0;
    for (const auto& sp : dist) {
      acc += static_cast<double>(sp.prob);
      if (u <= acc) return sp.id;
    }
    return dist.back().id;
  };
  auto prob_of = [](const std::vector<SparseTokenProb>& dist, uint32_t tok) noexcept -> double {
    for (const auto& sp : dist) {
      if (sp.id == tok) return static_cast<double>(sp.prob);
    }
    return 0.0;
  };

  if (point_mass_draft) {
    const double u = static_cast<double>(
        t54_philox_uniform_01(t54_philox4x32_10_word0(seed_lo, seed_hi, seq_pos, /*subseq=*/0u)));
    const uint32_t drawn = sample_from(target_p, u);
    if (accepted_out) *accepted_out = (drawn == draft_tok);
    return drawn;
  }

  const double p_d = prob_of(target_p, draft_tok);
  const double q_d = prob_of(draft_q, draft_tok);
  const double accept_p = (q_d > 0.0) ? std::min(1.0, p_d / q_d) : 0.0;
  const double u_acc = static_cast<double>(
      t54_philox_uniform_01(t54_philox4x32_10_word0(seed_lo, seed_hi, seq_pos, /*subseq=*/0x20u)));
  if (u_acc <= accept_p) {
    if (accepted_out) *accepted_out = true;
    return draft_tok;
  }

  // Residual distribution: r(x) = max(0, p(x) - q(x)) / Z_res.
  double z_res = 0.0;
  std::vector<SparseTokenProb> residual;
  residual.reserve(target_p.size());
  for (const auto& sp : target_p) {
    const double diff = static_cast<double>(sp.prob) - prob_of(draft_q, sp.id);
    if (diff > 0.0) {
      residual.push_back(SparseTokenProb{sp.id, static_cast<float>(diff)});
      z_res += diff;
    }
  }
  const double u_res = static_cast<double>(
      t54_philox_uniform_01(t54_philox4x32_10_word0(seed_lo, seed_hi, seq_pos, /*subseq=*/0x21u)));
  if (z_res > 0.0 && !residual.empty()) {
    const double target_u = u_res * z_res;
    double acc = 0.0;
    for (const auto& sp : residual) {
      acc += static_cast<double>(sp.prob);
      if (target_u <= acc) return sp.id;
    }
    return residual.back().id;
  }
  return sample_from(target_p, u_res);
}

/// v1.4.2: Monotonic USM_Device allocation generation tracker for `ParkedSequence::dev`.
/// Intel Level Zero regular command lists capture internal `NEO::GraphicsAllocation*` handles at
/// record time. When `free_parked()` calls `zeMemFree(dev)` and a later `park_sequence()` receives
/// the same recycled virtual address (ABA reuse), hashing only `uintptr_t(dev)` causes a stale
/// command list replay and SIGSEGV inside `libze_intel_gpu.so.1`. Tracking a monotonic generation
/// per live allocation and destroying any cached graph referencing `dev` before `zeMemFree`
/// eliminates ABA collisions completely.
class ParkedDevGenerationTracker {
 public:
  uint64_t on_alloc(const void* dev) {
    if (dev == nullptr) return 0ULL;
    const uint64_t gen = ++next_gen_;
    dev_gen_[dev] = gen;
    return gen;
  }

  uint64_t generation(const void* dev) const noexcept {
    if (dev == nullptr) return 0ULL;
    const auto it = dev_gen_.find(dev);
    return (it != dev_gen_.end()) ? it->second : 0ULL;
  }

  void on_free(const void* dev) noexcept {
    if (dev != nullptr) dev_gen_.erase(dev);
  }

  void clear() noexcept { dev_gen_.clear(); }

  size_t live_count() const noexcept { return dev_gen_.size(); }

 private:
  uint64_t next_gen_ = 0ULL;
  std::unordered_map<const void*, uint64_t> dev_gen_;
};

// ============================================================================
// v1.7 Ticket 06: Multi-Agent Batch Speculation Gating & Stable Twig Tracker
// ============================================================================

/// Returns true iff every GPU-bound item in a `decode_batch` call permits speculative batching.
/// When the scheduler picks `BatchedNoDraft` (K=0), `allow_speculation == false` bypasses
/// `batched_speculative_decode_step` directly and runs fast 1-token `batched_decode_step`.
inline bool batch_items_allow_speculation(const InferenceEngine::BatchDecodeItem* items,
                                          const uint32_t* gpu_orig_indices,
                                          uint32_t gpu_count) noexcept {
  if (items == nullptr || gpu_orig_indices == nullptr || gpu_count == 0u) return false;
  for (uint32_t j = 0u; j < gpu_count; ++j) {
    if (!items[gpu_orig_indices[j]].allow_speculation) return false;
  }
  return true;
}

/// Returns true iff a `TwigBatchPlanner::Plan` has at least one draft token (`total_rows > M`)
/// within `kMaxTotalRows`, admitting canonical `M=2 K=1 (N_tot=4)` and `M=3 K=1 (N_tot=6)` buckets
/// while signalling `K=0 (total_rows == M)` to fall back to `batched_decode_step`.
inline bool twig_plan_eligible_for_batch_spec(const TwigBatchPlanner::Plan& plan,
                                              uint32_t M) noexcept {
  return plan.valid && plan.num_seqs == M && plan.total_rows > M &&
         plan.total_rows <= TwigBatchPlanner::kMaxTotalRows;
}

/// Tracks the last valid canonical `TwigBatchPlanner::Plan` per concurrency `M in {2, 3, 4}` so
/// `TwigBatchPlanner::plan_stable(...)` hysteresis holds across consecutive steps without verify
/// graph thrash.
class StableTwigPlanTracker {
 public:
  TwigBatchPlanner::Plan next(const TwigBatchPlanner::SeqInput* seqs,
                              uint32_t M,
                              uint32_t max_rows = TwigBatchPlanner::kDefaultMaxTotalRows) noexcept {
    if (M < TwigBatchPlanner::kMinM || M > TwigBatchPlanner::kMaxM) {
      return TwigBatchPlanner::Plan{};
    }
    const TwigBatchPlanner::Plan* prev = last_plan_[M].valid ? &last_plan_[M] : nullptr;
    const TwigBatchPlanner::Plan plan = TwigBatchPlanner::plan_stable(seqs, M, prev, max_rows);
    if (plan.valid) {
      last_plan_[M] = plan;
    }
    return plan;
  }

  void reset() noexcept { last_plan_.fill(TwigBatchPlanner::Plan{}); }

 private:
  std::array<TwigBatchPlanner::Plan, TwigBatchPlanner::kMaxM + 1u> last_plan_{};
};

// ============================================================================
// v1.8 Ticket 07: Deterministic Repetition-Loop Detector (<think> & Content)
// ============================================================================

struct RepetitionLoopMatch {
  bool has_loop = false;
  size_t start_offset = 0u;
  size_t period = 0u;
  size_t repeat_count = 0u;
};

namespace loop_detail {

inline size_t smallest_primitive_period_tokens(const uint32_t* span, size_t n) noexcept {
  if (n <= 1u) return n;
  for (size_t p = 1u; p <= n / 2u; ++p) {
    if ((n % p) != 0u) continue;
    bool match = true;
    for (size_t i = p; i < n; ++i) {
      if (span[i] != span[i % p]) {
        match = false;
        break;
      }
    }
    if (match) return p;
  }
  return n;
}

inline size_t smallest_primitive_period_chars(std::string_view span) noexcept {
  const size_t n = span.size();
  if (n <= 1u) return n;
  for (size_t p = 1u; p <= n / 2u; ++p) {
    if ((n % p) != 0u) continue;
    bool match = true;
    for (size_t i = p; i < n; ++i) {
      if (span[i] != span[i % p]) {
        match = false;
        break;
      }
    }
    if (match) return p;
  }
  return n;
}

inline bool is_ascii_alpha(char c) noexcept {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

inline bool is_ascii_alnum(char c) noexcept {
  return is_ascii_alpha(c) || (c >= '0' && c <= '9') || c == '_';
}

inline bool is_hex_digit(char c) noexcept {
  return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

/// Decodes one UTF-8 codepoint starting at `span[i]` and advances `i` (always advancing by >= 1
/// byte even on malformed UTF-8).
inline uint32_t decode_utf8_codepoint(std::string_view span, size_t& i) noexcept {
  const unsigned char b0 = static_cast<unsigned char>(span[i]);
  if (b0 < 0x80u) {
    ++i;
    return b0;
  }
  if ((b0 & 0xE0u) == 0xC0u && i + 1u < span.size()) {
    const unsigned char b1 = static_cast<unsigned char>(span[i + 1u]);
    if ((b1 & 0xC0u) == 0x80u) {
      i += 2u;
      return (static_cast<uint32_t>(b0 & 0x1Fu) << 6u) | static_cast<uint32_t>(b1 & 0x3Fu);
    }
  } else if ((b0 & 0xF0u) == 0xE0u && i + 2u < span.size()) {
    const unsigned char b1 = static_cast<unsigned char>(span[i + 1u]);
    const unsigned char b2 = static_cast<unsigned char>(span[i + 2u]);
    if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
      i += 3u;
      return (static_cast<uint32_t>(b0 & 0x0Fu) << 12u) |
             (static_cast<uint32_t>(b1 & 0x3Fu) << 6u) | static_cast<uint32_t>(b2 & 0x3Fu);
    }
  } else if ((b0 & 0xF8u) == 0xF0u && i + 3u < span.size()) {
    const unsigned char b1 = static_cast<unsigned char>(span[i + 1u]);
    const unsigned char b2 = static_cast<unsigned char>(span[i + 2u]);
    const unsigned char b3 = static_cast<unsigned char>(span[i + 3u]);
    if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
      i += 4u;
      return (static_cast<uint32_t>(b0 & 0x07u) << 18u) |
             (static_cast<uint32_t>(b1 & 0x3Fu) << 12u) |
             (static_cast<uint32_t>(b2 & 0x3Fu) << 6u) | static_cast<uint32_t>(b3 & 0x3Fu);
    }
  }
  ++i;
  return 0xFFFDu;
}

inline bool is_unicode_non_box_letter(uint32_t cp) noexcept {
  if (cp < 0x80u || cp == 0x00A0u || cp == 0xFFFDu) return false;
  // Exclude General Punctuation, Arrows, Math Operators, Box Drawing (U+2500..U+257F),
  // Block Elements, Geometric Shapes, Misc Symbols & Dingbats (U+2000..U+2BFF),
  // CJK Symbols/Punctuation (U+3000..U+303F), and Fullwidth ASCII digits/punctuation.
  if (cp >= 0x2000u && cp <= 0x2BFFu) return false;
  if (cp >= 0x3000u && cp <= 0x303Fu) return false;
  if ((cp >= 0xFF01u && cp <= 0xFF20u) || (cp >= 0xFF3Bu && cp <= 0xFF40u) ||
      (cp >= 0xFF5Bu && cp <= 0xFF65u)) {
    return false;
  }
  return true;
}

/// Returns true iff `span` contains fewer than 3 natural-language/identifier letters (ASCII or
/// non-ASCII UTF-8/CJK letters) once C/C++ numeric/hex/literal table tokens (`0x...`, `nullptr`,
/// `true`, `false`, `NULL`) and ASCII/UTF-8 box-drawing borders are excluded.
inline bool is_numeric_or_table_literal_span(std::string_view span) noexcept {
  size_t alpha_count = 0u;
  size_t i = 0u;
  while (i < span.size()) {
    // Skip hex literals `0x[0-9a-fA-F]+` / `0X[0-9a-fA-F]+`
    if (span[i] == '0' && i + 2u < span.size() && (span[i + 1u] == 'x' || span[i + 1u] == 'X') &&
        is_hex_digit(span[i + 2u])) {
      i += 2u;
      while (i < span.size() && (is_hex_digit(span[i]) || span[i] == 'u' || span[i] == 'U' ||
                                 span[i] == 'l' || span[i] == 'L')) {
        ++i;
      }
      continue;
    }
    if (is_ascii_alpha(span[i])) {
      const size_t start = i;
      while (i < span.size() && is_ascii_alnum(span[i])) ++i;
      const std::string_view word = span.substr(start, i - start);
      if (word == "nullptr" || word == "true" || word == "false" || word == "NULL") {
        continue;
      }
      for (char ch : word) {
        if (is_ascii_alpha(ch)) ++alpha_count;
      }
      if (alpha_count >= 3u) return false;
      continue;
    }
    if (static_cast<unsigned char>(span[i]) >= 0x80u) {
      const uint32_t cp = decode_utf8_codepoint(span, i);
      if (is_unicode_non_box_letter(cp)) {
        ++alpha_count;
        if (alpha_count >= 3u) return false;
      }
      continue;
    }
    ++i;
  }
  return alpha_count < 3u;
}

}  // namespace loop_detail

inline RepetitionLoopMatch detect_repetition_loop_tokens(const uint32_t* tokens,
                                                         size_t count,
                                                         size_t min_span_tokens = 8u,
                                                         size_t min_repeats = 4u,
                                                         size_t max_span_tokens = 128u) noexcept {
  RepetitionLoopMatch out{};
  if (tokens == nullptr || min_span_tokens == 0u || min_repeats < 2u) return out;
  if (count < min_span_tokens * min_repeats) return out;

  const size_t max_p = std::min(max_span_tokens, count / min_repeats);
  for (size_t p = min_span_tokens; p <= max_p; ++p) {
    const size_t max_i = count - p * min_repeats;
    for (size_t i = 0u; i <= max_i; ++i) {
      if (tokens[i] != tokens[i + p] || tokens[i + p - 1u] != tokens[i + 2u * p - 1u]) {
        continue;
      }
      bool min_ok = true;
      for (size_t r = 1u; r < min_repeats && min_ok; ++r) {
        const size_t base_r = i + r * p;
        for (size_t j = 0u; j < p; ++j) {
          if (tokens[base_r + j] != tokens[i + j]) {
            min_ok = false;
            break;
          }
        }
      }
      if (!min_ok) continue;
      if (loop_detail::smallest_primitive_period_tokens(tokens + i, p) < min_span_tokens) {
        continue;
      }
      size_t reps = min_repeats;
      while (i + (reps + 1u) * p <= count) {
        const size_t base_r = i + reps * p;
        bool eq = true;
        for (size_t j = 0u; j < p; ++j) {
          if (tokens[base_r + j] != tokens[i + j]) {
            eq = false;
            break;
          }
        }
        if (!eq) break;
        ++reps;
      }
      out.has_loop = true;
      out.start_offset = i;
      out.period = p;
      out.repeat_count = reps;
      return out;
    }
  }
  return out;
}

inline RepetitionLoopMatch detect_repetition_loop_text(std::string_view text,
                                                       size_t min_span_chars = 16u,
                                                       size_t min_repeats = 4u,
                                                       size_t max_span_chars = 384u) {
  RepetitionLoopMatch out{};
  if (text.empty() || min_span_chars == 0u || min_repeats < 2u) return out;

  // Normalize `\r\n` -> `\n` so Windows/Unix line endings produce identical cycle detection.
  std::string norm;
  norm.reserve(text.size());
  for (size_t i = 0u; i < text.size(); ++i) {
    if (text[i] == '\r' && i + 1u < text.size() && text[i + 1u] == '\n') continue;
    norm.push_back(text[i]);
  }
  const std::string_view sv(norm);
  const size_t n = sv.size();
  if (n < min_span_chars * min_repeats) return out;

  const size_t max_p = std::min(max_span_chars, n / min_repeats);
  for (size_t p = min_span_chars; p <= max_p; ++p) {
    const size_t max_i = n - p * min_repeats;
    for (size_t i = 0u; i <= max_i;) {
      if (sv[i] != sv[i + p] || sv[i + p - 1u] != sv[i + 2u * p - 1u]) {
        ++i;
        continue;
      }
      const std::string_view unit = sv.substr(i, p);
      bool min_ok = true;
      for (size_t r = 1u; r < min_repeats; ++r) {
        if (sv.substr(i + r * p, p) != unit) {
          min_ok = false;
          break;
        }
      }
      if (!min_ok) {
        ++i;
        continue;
      }
      if (loop_detail::smallest_primitive_period_chars(unit) < min_span_chars) {
        ++i;
        continue;
      }
      size_t reps = min_repeats;
      while (i + (reps + 1u) * p <= n && sv.substr(i + reps * p, p) == unit) {
        ++reps;
      }
      if (loop_detail::is_numeric_or_table_literal_span(unit) && reps < 16u) {
        i += reps * p;
        continue;
      }
      out.has_loop = true;
      out.start_offset = i;
      out.period = p;
      out.repeat_count = reps;
      return out;
    }
  }
  return out;
}

}  // namespace arcjet::models::qwen4
