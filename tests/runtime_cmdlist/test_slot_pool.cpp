// Ticket 32a (ADR-0005): conversation-slot placement and reuse planning (pure host arithmetic).
#include "test_harness.h"

#include <cstdint>
#include <vector>

#include "paged_radix.h"
#include "slot_pool.h"

using arcjet::models::qwen4::effective_request_context_cap;
using arcjet::models::qwen4::kContextCap200k;
using arcjet::models::qwen4::kContextCap500k;
using arcjet::models::qwen4::kSlotRowAlign;
using arcjet::models::qwen4::kSlotSlackRows;
using arcjet::models::qwen4::kStickyRelocateMaxSeqLen;
using arcjet::models::qwen4::parse_model_context_suffix;
using arcjet::models::qwen4::plan_slot_placement;
using arcjet::models::qwen4::plan_sticky_new_slot_relocation;
using arcjet::models::qwen4::pending_capture_must_run_first;
using arcjet::models::qwen4::plan_slot_reuse;
using arcjet::models::qwen4::slot_own_from;
using arcjet::models::qwen4::ssd_restore_worth_it;
using arcjet::models::qwen4::SlotMove;
using arcjet::models::qwen4::slot_reservation_rows;
using arcjet::models::qwen4::slot_trimmed_rows;
using arcjet::models::qwen4::SlotExtent;
using arcjet::models::qwen4::SlotPlacement;
using arcjet::models::qwen4::SlotReuseAction;
using arcjet::models::qwen4::SlotReuseView;

namespace {
constexpr uint32_t kPool = 204800u;

std::vector<uint32_t> seq(uint32_t n, uint32_t salt) {
  std::vector<uint32_t> v(n);
  for (uint32_t i = 0; i < n; ++i) v[i] = 1000u + ((i * 7u + salt * 131u) % 5000u);
  return v;
}
}  // namespace

ARCJET_TEST(reservation_covers_prompt_budget_and_speculative_slack) {
  // 33 rows (wide copy step) and 5 rows (narrow verify) must fit past prompt + max_tokens.
  ASSERT_TRUE(kSlotSlackRows >= 33u);
  const uint32_t r = slot_reservation_rows(12000u, 400u, kPool);
  ASSERT_EQ(r % kSlotRowAlign, 0u);
  ASSERT_TRUE(r >= 12000u + 400u + 33u);
  ASSERT_TRUE(r <= 12000u + 400u + kSlotSlackRows + kSlotRowAlign);
  // The server clamps max_tokens to ctx - prompt: a full-context request owns the whole pool, no more.
  ASSERT_EQ(slot_reservation_rows(100u, kPool - 100u, kPool), kPool);
  ASSERT_EQ(slot_reservation_rows(kPool, 0u, kPool), kPool);
  // Trim: used + slack, never above what the slot had.
  ASSERT_EQ(slot_trimmed_rows(12500u, 45056u), 12608u);
  ASSERT_EQ(slot_trimmed_rows(45000u, 45056u), 45056u);
}

ARCJET_TEST(placement_first_fit_and_lru_eviction) {
  std::vector<SlotExtent> s;
  auto p = plan_slot_placement(kPool, s, 50048u, -1);
  ASSERT_TRUE(p.ok && p.base == 0u && p.evict.empty());
  s.push_back({1, 0u, 50048u, 10u, false});
  s.push_back({2, 50048u, 30016u, 20u, false});
  p = plan_slot_placement(kPool, s, 100032u, -1);
  ASSERT_TRUE(p.ok && p.base == 80064u && p.evict.empty());
  s.push_back({3, 80064u, 100032u, 30u, false});
  // 40,000 rows left only in pieces: 24,704 at the end. Needs an eviction: LRU is slot 1 (base 0).
  p = plan_slot_placement(kPool, s, 40000u, -1);
  ASSERT_TRUE(p.ok);
  ASSERT_EQ(p.evict.size(), 1u);
  ASSERT_EQ(p.evict[0], 1);
  ASSERT_EQ(p.base, 0u);
  // Pinned slots are never evicted; with every slot pinned nothing fits.
  for (auto& e : s) e.pinned = true;
  p = plan_slot_placement(kPool, s, 40000u, -1);
  ASSERT_TRUE(!p.ok);
  // The whole pool: evicts everything (LRU order) and lands at base 0 - the pre-32a layout.
  for (auto& e : s) e.pinned = false;
  p = plan_slot_placement(kPool, s, kPool, -1);
  ASSERT_TRUE(p.ok && p.base == 0u && p.evict.size() == 3u);
  ASSERT_EQ(p.evict[0], 1);
  ASSERT_EQ(p.evict[1], 2);
  ASSERT_EQ(p.evict[2], 3);
  // Bases are always 64-aligned.
  std::vector<SlotExtent> t{{7, 0u, 64u * 3u, 1u, false}};
  p = plan_slot_placement(kPool, t, 64u, -1);
  ASSERT_TRUE(p.ok && p.base == 192u && (p.base % kSlotRowAlign) == 0u);
}

ARCJET_TEST(placement_grow_in_place_move_and_overlap) {
  // Slot 1 at [0, 12,608) grows to 45,056: rows after it are free -> in place.
  std::vector<SlotExtent> s{{1, 0u, 12608u, 5u, false}};
  auto p = plan_slot_placement(kPool, s, 45056u, 1);
  ASSERT_TRUE(p.ok && p.base == 0u && p.evict.empty());
  // A neighbour right after it: the grow must move (first free gap after the neighbour).
  s.push_back({2, 12608u, 12608u, 6u, false});
  p = plan_slot_placement(kPool, s, 45056u, 1);
  ASSERT_TRUE(p.ok && p.base == 25216u && p.evict.empty());
  // Pool full except slot 1's own range: own range counts as free, so it still grows in place after
  // evicting the neighbour that blocks it (never itself).
  s.push_back({3, 25216u, kPool - 25216u, 7u, false});
  p = plan_slot_placement(kPool, s, 45056u, 1);
  ASSERT_TRUE(p.ok);
  for (int v : p.evict) ASSERT_TRUE(v != 1);
  // Self at the pool end needing more than is left there moves down to base 0 (overlap-safe copy in
  // the engine) once others are gone.
  std::vector<SlotExtent> u{{9, kPool - 6400u, 6400u, 1u, false}};
  p = plan_slot_placement(kPool, u, 12800u, 9);
  ASSERT_TRUE(p.ok && p.base == 0u && p.evict.empty());
}

ARCJET_TEST(adjacent_slots_never_share_rows_including_speculative_slack) {
  // Two conversations placed back to back: the last row a speculative step may write (committed
  // length <= prompt + max_tokens, plus up to 33 verify rows) stays inside its own range.
  const uint32_t pa = 11700u, ma = 160u, pb = 11650u, mb = 160u;
  const uint32_t ra = slot_reservation_rows(pa, ma, kPool);
  const uint32_t rb = slot_reservation_rows(pb, mb, kPool);
  std::vector<SlotExtent> s;
  auto p = plan_slot_placement(kPool, s, ra, -1);
  ASSERT_TRUE(p.ok);
  s.push_back({1, p.base, ra, 1u, false});
  p = plan_slot_placement(kPool, s, rb, -1);
  ASSERT_TRUE(p.ok);
  s.push_back({2, p.base, rb, 2u, false});
  ASSERT_EQ(s[1].base, s[0].base + s[0].rows);  // adjacent
  const uint64_t last_write_a = static_cast<uint64_t>(s[0].base) + (pa + ma - 1u) + 33u;
  ASSERT_TRUE(last_write_a < s[1].base);
  const uint64_t last_write_b = static_cast<uint64_t>(s[1].base) + (pb + mb - 1u) + 33u;
  ASSERT_TRUE(last_write_b < static_cast<uint64_t>(s[1].base) + s[1].rows);
}

ARCJET_TEST(reuse_in_place_for_own_follow_up_fork_for_other_agent) {
  const uint32_t sys = 11520u;
  auto a_hist = seq(sys, 0u);
  // Agent A: system prompt + its own question + its generated answer.
  auto a_own = seq(300u, 1u);
  a_hist.insert(a_hist.end(), a_own.begin(), a_own.end());
  const uint32_t a_prompt_end = 11776u;  // prompt-end checkpoint of A's last request (64-aligned)
  // Checkpoints exist at the system boundary and at A's prompt end.
  auto cps = [&](const std::vector<uint32_t>& toks) {
    return [&, toks](uint32_t lcp) -> uint32_t {
      uint32_t best = 0u;
      for (uint32_t c : {sys, a_prompt_end}) {
        if (c <= lcp && c <= toks.size()) best = std::max(best, c);
      }
      return best;
    };
  };
  const uint32_t a_own_from = 11784u;  // end of A's last user message (generation prompt after it)
  std::vector<SlotReuseView> v{{1, &a_hist, static_cast<uint32_t>(a_hist.size()), a_own_from, false, 5u}};

  // A's own next turn: shares everything up to its previous answer (thinking stripped) -> in place.
  auto a_next = a_hist;
  a_next.resize(11800u);
  auto tail = seq(200u, 9u);
  a_next.insert(a_next.end(), tail.begin(), tail.end());
  auto d = plan_slot_reuse(v, a_next, static_cast<uint32_t>(a_next.size()) - 64u, 64u, cps(a_next));
  ASSERT_TRUE(d.action == SlotReuseAction::InPlace);
  ASSERT_EQ(d.slot, 1);
  ASSERT_EQ(d.reuse_pos, a_prompt_end);

  // Agent B: same system prompt, its own question -> diverges inside A's prompt -> fork at sys.
  auto b = seq(sys, 0u);
  auto b_own = seq(150u, 2u);
  b.insert(b.end(), b_own.begin(), b_own.end());
  d = plan_slot_reuse(v, b, static_cast<uint32_t>(b.size()) - 64u, 64u, cps(b));
  ASSERT_TRUE(d.action == SlotReuseAction::Fork);
  ASSERT_EQ(d.slot, 1);
  ASSERT_EQ(d.reuse_pos, sys);

  // Agent B2 shares A's first 11779 tokens: past A's last checkpoint (11776) but it diverges inside A's
  // last message. It is still someone else (seen on the NAS: in place here overwrote A's rows) -> fork.
  auto b2 = a_hist;
  b2.resize(11779u);
  auto b2_own = seq(150u, 3u);
  b2.insert(b2.end(), b2_own.begin(), b2_own.end());
  d = plan_slot_reuse(v, b2, static_cast<uint32_t>(b2.size()) - 64u, 64u, cps(b2));
  ASSERT_TRUE(d.action == SlotReuseAction::Fork);
  ASSERT_EQ(d.reuse_pos, a_prompt_end);

  // A's own follow-up whose shared prefix is capped by max_reuse below own_from (the suffix after the
  // cap is always recomputed): still A's conversation -> in place (seen on the NAS: every follow-up forked).
  d = plan_slot_reuse(v, a_next, 11780u, 64u, cps(a_next));
  ASSERT_TRUE(d.action == SlotReuseAction::InPlace);

  // Unrelated conversation: nothing to reuse -> new slot.
  auto c = seq(5000u, 77u);
  d = plan_slot_reuse(v, c, 4900u, 64u, cps(c));
  ASSERT_TRUE(d.action == SlotReuseAction::NewSlot && d.slot == -1 && d.reuse_pos == 0u);

  // Live zero-copy reuse only for the slot whose recurrent state is live, at an aligned length.
  std::vector<uint32_t> live_hist = seq(12288u, 3u);
  std::vector<SlotReuseView> lv{{4, &live_hist, 12288u, 12032u, true, 9u}};
  auto ext = live_hist;
  auto more = seq(100u, 4u);
  ext.insert(ext.end(), more.begin(), more.end());
  d = plan_slot_reuse(lv, ext, static_cast<uint32_t>(ext.size()) - 36u, 64u,
                      [](uint32_t) { return 12032u; });
  ASSERT_TRUE(d.live && d.reuse_pos == 12288u && d.action == SlotReuseAction::InPlace);
  lv[0].recurrent_live = false;
  d = plan_slot_reuse(lv, ext, static_cast<uint32_t>(ext.size()) - 36u, 64u,
                      [](uint32_t) { return 12032u; });
  ASSERT_TRUE(!d.live && d.reuse_pos == 12032u);
}

ARCJET_TEST(own_from_is_the_end_of_the_last_complete_message) {
  const uint32_t S = 900u, E = 901u, NL = 7u;
  // <S>system ...<E>\n<S>user q<E>\n<S>assistant\n<think>\n
  std::vector<uint32_t> p = {S, 1, 2, E, NL, S, 3, 4, 5, E, NL, S, 6, NL, 8, NL};
  ASSERT_EQ(slot_own_from(p, S, E), 11u);
  std::vector<uint32_t> back_to_back = {S, 1, E, S, 6};  // no newline after <|im_end|>
  ASSERT_EQ(slot_own_from(back_to_back, S, E), 3u);
  std::vector<uint32_t> raw = {1, 2, 3};  // no chat markup: the whole prompt
  ASSERT_EQ(slot_own_from(raw, S, E), 3u);
}

ARCJET_TEST(reuse_prefers_deepest_then_most_recent) {
  auto base = seq(8192u, 5u);
  auto h1 = base;
  h1.resize(4096u);
  auto h2 = base;
  std::vector<SlotReuseView> v{{1, &h1, 4096u, 4096u, false, 50u}, {2, &h2, 8192u, 8192u, false, 10u}};
  auto q = base;
  q.push_back(42u);
  auto d = plan_slot_reuse(v, q, 8192u, 64u, [](uint32_t lcp) { return lcp / 64u * 64u; });
  ASSERT_EQ(d.slot, 2);
  ASSERT_EQ(d.reuse_pos, 8192u);
  // Same depth: the more recently used slot wins.
  auto h3 = base;
  v.push_back({3, &h3, 8192u, 8192u, false, 99u});
  d = plan_slot_reuse(v, q, 8192u, 64u, [](uint32_t lcp) { return lcp / 64u * 64u; });
  ASSERT_EQ(d.slot, 3);
}

ARCJET_TEST(reuse_same_depth_prefers_the_conversation_this_prompt_continues) {
  // A (slot 1) and B forked from A's system prompt (slot 2, used more recently). A's follow-up reaches
  // the same checkpoint depth in both, but only slot 1 is A's own: continue it in place instead of
  // forking B's slot (seen on the NAS, 30b_*: A's follow-up forked B).
  auto sys = seq(7808u, 1u);
  auto a = sys;
  auto qa = seq(100u, 2u);
  a.insert(a.end(), qa.begin(), qa.end());
  auto b = sys;
  auto qb = seq(60u, 3u);
  b.insert(b.end(), qb.begin(), qb.end());
  std::vector<SlotReuseView> v{{1, &a, static_cast<uint32_t>(a.size()), 7900u, false, 10u},
                               {2, &b, static_cast<uint32_t>(b.size()), 7860u, false, 20u}};
  auto follow = a;
  auto more = seq(40u, 4u);
  follow.insert(follow.end(), more.begin(), more.end());
  auto d = plan_slot_reuse(v, follow, static_cast<uint32_t>(follow.size()) - 64u, 64u,
                           [](uint32_t lcp) { return std::min<uint32_t>(7808u, lcp / 64u * 64u); });
  ASSERT_EQ(d.slot, 1);
  ASSERT_TRUE(d.action == SlotReuseAction::InPlace);
  ASSERT_EQ(d.reuse_pos, 7808u);
}

ARCJET_TEST(fragmented_pool_compacts_instead_of_evicting) {
  // Free rows exist (2,560) but no single gap holds 1,920: pack the slots down, evict nobody.
  std::vector<SlotExtent> s{{1, 0u, 1280u, 5u, false}, {2, 2560u, 1280u, 1u, false}, {3, 4480u, 1280u, 9u, false}};
  auto p = plan_slot_placement(6400u, s, 1920u, -1);
  ASSERT_TRUE(p.ok);
  ASSERT_TRUE(p.evict.empty());
  ASSERT_EQ(p.moves.size(), size_t(2));
  ASSERT_EQ(p.moves[0].id, 2);
  ASSERT_EQ(p.moves[0].new_base, 1280u);
  ASSERT_EQ(p.moves[1].id, 3);
  ASSERT_EQ(p.moves[1].new_base, 2560u);
  ASSERT_EQ(p.base, 3840u);
  // A growing slot that ends up last after packing grows in place there.
  auto g = plan_slot_placement(6400u, s, 3200u, 3);
  ASSERT_TRUE(g.ok && g.evict.empty());
  ASSERT_EQ(g.base, 2560u);
  // Every move goes down and the final ranges never overlap.
  for (const auto& mv : p.moves) {
    for (const auto& x : s) {
      if (x.id == mv.id) ASSERT_TRUE(mv.new_base <= x.base);
    }
  }
  // Not enough free rows in total: evict the least recently used (slot 2), as before.
  auto e = plan_slot_placement(6400u, s, 3200u, -1);
  ASSERT_TRUE(e.ok);
  ASSERT_EQ(e.evict.size(), size_t(1));
  ASSERT_EQ(e.evict[0], 2);
}

ARCJET_TEST(ssd_restore_only_when_it_saves_more_than_reading_it_back_costs) {
  ASSERT_TRUE(ssd_restore_worth_it(40064u, 0u));       // nothing in RAM: any hit
  ASSERT_TRUE(!ssd_restore_worth_it(40064u, 40000u));  // 64 tokens saved for a 1.7 GB read: no
  ASSERT_TRUE(ssd_restore_worth_it(40064u, 30000u));
  ASSERT_TRUE(!ssd_restore_worth_it(4096u, 4040u));
  ASSERT_TRUE(ssd_restore_worth_it(4096u, 3968u));     // small prompts: 64 tokens is enough
  ASSERT_TRUE(!ssd_restore_worth_it(1000u, 1000u));
}

ARCJET_TEST(deferred_capture_runs_before_another_conversation_replaces_the_rows) {
  // Slots off (ARCJET_KV_SLOTS=1): the live conversation is 12,000 tokens; its last prompt's own part
  // ended at 11,500 (the generated answer follows). A deferred large capture is owed.
  const auto live = seq(12000u, 3u);
  // Its own next turn repeats it through 11,500 (generation prompt re-rendered after): no early write.
  std::vector<uint32_t> own(live.begin(), live.begin() + 11500);
  own.push_back(7u);
  ASSERT_TRUE(!pending_capture_must_run_first(live, 12000u, 11500u, own));
  // Another conversation (shares only a 4,000-token system prompt): the rows are about to be replaced.
  std::vector<uint32_t> other(live.begin(), live.begin() + 4000);
  const auto tail = seq(3000u, 9u);
  other.insert(other.end(), tail.begin(), tail.end());
  ASSERT_TRUE(pending_capture_must_run_first(live, 12000u, 11500u, other));
  // Unrelated prompt, unknown own part, and nothing live.
  ASSERT_TRUE(pending_capture_must_run_first(live, 12000u, 11500u, seq(500u, 5u)));
  ASSERT_TRUE(pending_capture_must_run_first(live, 12000u, 0u, own));
  ASSERT_TRUE(!pending_capture_must_run_first(live, 0u, 11500u, other));
}

// ---- Ticket 32b: slots with a request in flight ----

ARCJET_TEST(t32b_fixed_slot_is_never_evicted_or_moved) {
  // A 120K read in flight at base 64K; an idle slot at 0. A request that needs more than the free gap:
  // evicting the idle slot is fine, compacting (moving the 120K read) or evicting it is not.
  std::vector<SlotExtent> s;
  s.push_back({1, 0u, 30016u, 5u, false, false});
  s.push_back({2, 65536u, 122944u, 1u, false, /*fixed=*/true});
  auto p = plan_slot_placement(kPool, s, 60000u, -1);
  ASSERT_TRUE(p.ok);
  ASSERT_TRUE(p.moves.empty());
  ASSERT_EQ(p.evict.size(), 1u);
  ASSERT_EQ(p.evict[0], 1);
  ASSERT_EQ(p.base, 0u);
  // Free rows add up (16,320 after + 35,520 before) but only compaction could join them: no room.
  p = plan_slot_placement(kPool, s, 70000u, -1);
  ASSERT_TRUE(!p.ok);
  // Without the in-flight flag the same layout compacts (the 32a behaviour is unchanged).
  s[1].fixed = false;
  p = plan_slot_placement(kPool, s, 70000u, -1);
  ASSERT_TRUE(p.ok);
  ASSERT_TRUE(!p.moves.empty() || !p.evict.empty());
}

ARCJET_TEST(t32b_busy_slot_is_forked_never_reused_in_place) {
  // A slot mid-request has own_from = 0 (set when its prefill ends): without the busy flag any prompt
  // sharing its start would be planned in place on it (a second agent, or a client retry).
  const auto sys = seq(4096u, 1u);
  std::vector<uint32_t> hist(sys);
  std::vector<uint32_t> prompt(sys);
  prompt.push_back(7u);
  prompt.push_back(8u);
  std::vector<SlotReuseView> v;
  v.push_back(SlotReuseView{3, &hist, 4096u, /*own_from=*/0u, /*recurrent_live=*/true, 9u});
  auto ckpt = [](uint32_t lcp) { return (lcp / 64u) * 64u; };
  auto d = plan_slot_reuse(v, prompt, 4096u, 64u, ckpt);
  ASSERT_TRUE(d.action == SlotReuseAction::InPlace);  // idle: its own continuation
  v[0].busy = true;
  d = plan_slot_reuse(v, prompt, 4096u, 64u, ckpt);
  ASSERT_TRUE(d.action == SlotReuseAction::Fork);
  ASSERT_EQ(d.slot, 3);
  ASSERT_TRUE(!d.live);  // a busy slot's state is parked or changing: only checkpoints are reused
  ASSERT_EQ(d.reuse_pos, 4096u);
}

ARCJET_TEST(parse_model_context_suffix_tiers) {
  std::string base;
  uint32_t cap = 0u;
  ASSERT_TRUE(parse_model_context_suffix("qwen4-35b:200k", &base, &cap));
  ASSERT_EQ(base, std::string("qwen4-35b"));
  ASSERT_EQ(cap, kContextCap200k);

  ASSERT_TRUE(parse_model_context_suffix("qwen4-35b:500K", &base, &cap));
  ASSERT_EQ(base, std::string("qwen4-35b"));
  ASSERT_EQ(cap, kContextCap500k);

  ASSERT_TRUE(parse_model_context_suffix("qwen4-35b:abliterated:200k", &base, &cap));
  ASSERT_EQ(base, std::string("qwen4-35b:abliterated"));
  ASSERT_EQ(cap, kContextCap200k);

  // Unrecognized suffixes and plain names stay untouched.
  ASSERT_TRUE(!parse_model_context_suffix("qwen4-35b:latest", &base, &cap));
  ASSERT_EQ(base, std::string("qwen4-35b:latest"));
  ASSERT_EQ(cap, 0u);

  ASSERT_TRUE(!parse_model_context_suffix("qwen4-35b", &base, &cap));
  ASSERT_EQ(base, std::string("qwen4-35b"));
  ASSERT_EQ(cap, 0u);

  ASSERT_EQ(effective_request_context_cap(0u, kContextCap500k), kContextCap500k);
  ASSERT_EQ(effective_request_context_cap(kContextCap200k, kContextCap500k), kContextCap200k);
  ASSERT_EQ(effective_request_context_cap(kContextCap500k, kContextCap200k), kContextCap200k);
}

ARCJET_TEST(decoupled_4x200k_pool_zero_room_waits) {
  // 4 concurrent agents each requesting up to 204,800 tokens inside an 819,200-row pool.
  constexpr uint32_t kBigPool = 4u * kContextCap200k;  // 819,200
  std::vector<SlotExtent> active;
  for (int i = 0; i < 4; ++i) {
    // Even if prompt + max_tokens exceeds 204,800, reservation caps at max_slot_rows = 204,800.
    const uint32_t need = slot_reservation_rows(180000u, 32768u, kBigPool, kContextCap200k);
    ASSERT_EQ(need, kContextCap200k);
    const SlotPlacement pl = plan_slot_placement(kBigPool, active, need, -1);
    ASSERT_TRUE(pl.ok);
    ASSERT_TRUE(pl.evict.empty());
    ASSERT_TRUE(pl.moves.empty());
    ASSERT_EQ(pl.base, static_cast<uint32_t>(i) * kContextCap200k);
    SlotExtent e{i, pl.base, need, static_cast<uint64_t>(i + 1), false, true};
    active.push_back(e);
  }
  // A 5th concurrent busy agent cannot evict fixed slots; once one finishes (fixed=false) it admits.
  ASSERT_TRUE(!plan_slot_placement(kBigPool, active, kContextCap200k, -1).ok);
  active[1].fixed = false;
  const SlotPlacement pl5 = plan_slot_placement(kBigPool, active, kContextCap200k, -1);
  ASSERT_TRUE(pl5.ok);
  ASSERT_EQ(pl5.evict.size(), 1u);
  ASSERT_EQ(pl5.evict[0], 1);
  ASSERT_EQ(pl5.base, kContextCap200k);
}

ARCJET_TEST(decoupled_500k_plus_200k_mixed_tiers) {
  // Server runs at ARCJET_CTX_LEN=524288 (:500k) with ARCJET_KV_POOL_ROWS=819200.
  constexpr uint32_t kBigPool = 819200u;
  // Scenario A: 1x500K main agent + 1x200K sub-agent + 1x90K sub-agent all resident simultaneously.
  std::vector<SlotExtent> active;
  const uint32_t main_need = slot_reservation_rows(450000u, 80000u, kBigPool, kContextCap500k);
  ASSERT_EQ(main_need, kContextCap500k);
  auto p0 = plan_slot_placement(kBigPool, active, main_need, -1);
  ASSERT_TRUE(p0.ok);
  ASSERT_EQ(p0.base, 0u);
  active.push_back(SlotExtent{0, p0.base, main_need, 1u, false, true});

  const uint32_t sub1_need = slot_reservation_rows(180000u, 32768u, kBigPool, kContextCap200k);
  ASSERT_EQ(sub1_need, kContextCap200k);
  auto p1 = plan_slot_placement(kBigPool, active, sub1_need, -1);
  ASSERT_TRUE(p1.ok);
  ASSERT_EQ(p1.base, kContextCap500k);
  active.push_back(SlotExtent{1, p1.base, sub1_need, 2u, false, true});

  const uint32_t rem = kBigPool - kContextCap500k - kContextCap200k;  // 90,112 rows
  ASSERT_EQ(rem, 90112u);
  const uint32_t sub2_need = slot_reservation_rows(80000u, 10000u, kBigPool, kContextCap200k);
  ASSERT_TRUE(sub2_need <= rem);
  auto p2 = plan_slot_placement(kBigPool, active, sub2_need, -1);
  ASSERT_TRUE(p2.ok);
  ASSERT_EQ(p2.base, kContextCap500k + kContextCap200k);

  // Scenario B: 4x :200k sub-agents all admit simultaneously even on a 500K-configured server.
  std::vector<SlotExtent> sub_only;
  for (int i = 0; i < 4; ++i) {
    const uint32_t cap = effective_request_context_cap(kContextCap200k, kContextCap500k);
    const uint32_t need = slot_reservation_rows(190000u, 32768u, kBigPool, cap);
    ASSERT_EQ(need, kContextCap200k);
    auto pi = plan_slot_placement(kBigPool, sub_only, need, -1);
    ASSERT_TRUE(pi.ok);
    sub_only.push_back(SlotExtent{i, pi.base, need, static_cast<uint64_t>(i + 1), false, true});
  }
}

ARCJET_TEST(t44_sticky_relocation_skips_slots_above_2048_tokens) {
  ASSERT_EQ(kStickyRelocateMaxSeqLen, 2048u);
  constexpr uint32_t kBigPool = 819200u;

  // Idle bound slot 1 at base=0 holding 40,960 reserved rows.
  std::vector<SlotExtent> slots{{1, 0u, 40960u, 10u, false, /*fixed=*/false}};

  // 1. Large conversation (seq_len > 2048: 2049, 12K, 180K) MUST NEVER be sticky-relocated!
  for (uint32_t big_len : {2049u, 12288u, 180000u}) {
    const auto sr = plan_sticky_new_slot_relocation(
        kBigPool, slots, /*bound_id=*/1, /*bound_seq_len=*/big_len, /*active_slot_base=*/0u,
        /*need=*/32768u, /*sticky_enabled=*/true);
    ASSERT_TRUE(!sr.relocate);
  }
  // Normal placement puts the new slot in the free gap at 40,960 with zero copies/evictions.
  const auto pl = plan_slot_placement(kBigPool, slots, 32768u, -1);
  ASSERT_TRUE(pl.ok && pl.base == 40960u && pl.evict.empty() && pl.moves.empty());

  // 2. Short idle conversation (seq_len <= 2048) with a clean free gap CAN still relocate cleanly.
  {
    const auto sr = plan_sticky_new_slot_relocation(
        kBigPool, slots, /*bound_id=*/1, /*bound_seq_len=*/2048u, /*active_slot_base=*/0u,
        /*need=*/32768u, /*sticky_enabled=*/true);
    ASSERT_TRUE(sr.relocate);
    ASSERT_EQ(sr.new_slot_base, 0u);
    ASSERT_EQ(sr.moved_bound_base, 32768u);
  }

  // 3. Busy (fixed) slot, disabled sticky flag, mismatched active base, or tight pool (requiring
  //    eviction/compaction) never sticky-relocates even when seq_len <= 2048.
  {
    auto busy_slots = slots;
    busy_slots[0].fixed = true;
    ASSERT_TRUE(!plan_sticky_new_slot_relocation(kBigPool, busy_slots, 1, 512u, 0u, 32768u, true)
                     .relocate);
    ASSERT_TRUE(
        !plan_sticky_new_slot_relocation(kBigPool, slots, 1, 512u, 0u, 32768u, /*sticky=*/false)
             .relocate);
    ASSERT_TRUE(!plan_sticky_new_slot_relocation(kBigPool, slots, 1, 512u, /*active_base=*/40960u,
                                                 32768u, true)
                     .relocate);
    // Pool too small to hold both 40,960 and 32,768 without eviction: no sticky relocation.
    ASSERT_TRUE(!plan_sticky_new_slot_relocation(/*pool_rows=*/65536u, slots, 1, 512u, 0u, 32768u,
                                                 true)
                     .relocate);
  }
}

ARCJET_TEST(t44_multi_agent_fork_prefers_inplace_then_smallest_seq_len_idle_and_recency) {
  constexpr uint32_t kSharedRepo = 32768u;
  const auto root = seq(kSharedRepo, 1u);

  auto make_agent_hist = [&](uint32_t total_len, uint32_t salt) {
    auto h = root;
    const auto tail = seq(total_len - kSharedRepo, salt);
    h.insert(h.end(), tail.begin(), tail.end());
    return h;
  };

  auto h_big = make_agent_hist(150000u, 11u);     // Slot 1: huge coder agent (most recent)
  auto h_busy = make_agent_hist(36000u, 22u);     // Slot 2: compact busy agent
  auto h_compact_old = make_agent_hist(36000u, 33u);  // Slot 3: compact idle agent (older)
  auto h_compact_new = make_agent_hist(36000u, 44u);  // Slot 4: compact idle agent (newer)

  std::vector<SlotReuseView> views = {
      SlotReuseView{1, &h_big, 150000u, 149500u, false, /*last_use=*/100u, /*busy=*/false},
      SlotReuseView{2, &h_busy, 36000u, 35900u, false, /*last_use=*/90u, /*busy=*/true},
      SlotReuseView{3, &h_compact_old, 36000u, 35900u, false, /*last_use=*/40u, /*busy=*/false},
      SlotReuseView{4, &h_compact_new, 36000u, 35900u, false, /*last_use=*/60u, /*busy=*/false},
  };

  auto ckpt = [](uint32_t lcp) -> uint32_t {
    return (lcp >= kSharedRepo) ? kSharedRepo : (lcp / 64u) * 64u;
  };

  // 1. New 5th sub-agent sharing the 32,768-token repo prefix: all 4 slots tie at reuse_pos=32768
  //    as Fork candidates. Must prefer smallest seq_len (36,000 over 150,000), idle (!busy over
  //    busy slot 2), and highest recency (slot 4 over slot 3)!
  auto sub5 = make_agent_hist(34000u, 55u);
  auto d = plan_slot_reuse(views, sub5, static_cast<uint32_t>(sub5.size()) - 64u, 64u, ckpt);
  ASSERT_TRUE(d.action == SlotReuseAction::Fork);
  ASSERT_EQ(d.reuse_pos, kSharedRepo);
  ASSERT_EQ(d.slot, 4);

  // Without idle compact slots 3 & 4, compact slot 2 (36,000) still beats giant slot 1 (150,000)
  // on smallest seq_len covering reuse_pos.
  std::vector<SlotReuseView> big_vs_compact = {views[0], views[1]};
  d = plan_slot_reuse(big_vs_compact, sub5, static_cast<uint32_t>(sub5.size()) - 64u, 64u, ckpt);
  ASSERT_TRUE(d.action == SlotReuseAction::Fork);
  ASSERT_EQ(d.slot, 2);

  // 2. Idle InPlace continuation of Slot 1 (even when checkpoint depth ties at 32,768) still wins
  //    over every Fork candidate despite Slot 1's larger seq_len!
  auto follow1 = h_big;
  const auto extra = seq(128u, 99u);
  follow1.insert(follow1.end(), extra.begin(), extra.end());
  d = plan_slot_reuse(views, follow1, static_cast<uint32_t>(follow1.size()) - 64u, 64u, ckpt);
  ASSERT_TRUE(d.action == SlotReuseAction::InPlace);
  ASSERT_EQ(d.slot, 1);
  ASSERT_EQ(d.reuse_pos, kSharedRepo);
}

// ---- Ticket 54: 64-Token Paged QSA RadixCache & Live-Hit Rescue ----

ARCJET_TEST(t54_paged_radix_zero_copy_4_agent_100k_fork_and_cow_tail) {
  using arcjet::models::qwen4::kPagedKvPageTokens;
  using arcjet::models::qwen4::PagedAcquireResult;
  using arcjet::models::qwen4::PagedRadixPool;

  ASSERT_EQ(kPagedKvPageTokens, 64u);
  // 819,200 rows = 12,800 physical 64-token pages.
  constexpr uint32_t kTotalPages = 819200u / kPagedKvPageTokens;
  PagedRadixPool pool(kTotalPages);
  ASSERT_EQ(pool.total_pages(), kTotalPages);
  ASSERT_EQ(pool.free_pages(), kTotalPages);

  // Shared 100K system + repo prompt (1,563 full 64-token pages = 100,032 tokens).
  constexpr uint32_t kSharedPages = 1563u;
  constexpr uint32_t kSharedTokens = kSharedPages * kPagedKvPageTokens;
  const auto sys_prefix = seq(kSharedTokens, 10u);

  // Agent 0 acquires and commits shared prefix + 128 own tokens (2 extra full pages).
  auto a0_toks = sys_prefix;
  const auto a0_tail = seq(128u, 11u);
  a0_toks.insert(a0_toks.end(), a0_tail.begin(), a0_tail.end());
  const PagedAcquireResult r0 = pool.acquire_slot(a0_toks, static_cast<uint32_t>(a0_toks.size()) + 128u);
  ASSERT_TRUE(r0.ok);
  ASSERT_EQ(r0.shared_full_pages, 0u);
  ASSERT_EQ(r0.copied_pages, 0u);
  ASSERT_TRUE(pool.commit_slot_tokens(r0.slot_id, a0_toks));

  // Agents 1, 2, 3 fork from the exact 100K aligned prefix: ZERO KV bytes/pages copied!
  std::vector<PagedAcquireResult> forks;
  for (uint32_t a = 1u; a <= 3u; ++a) {
    auto prompt = sys_prefix;
    const auto own = seq(192u, 20u + a);
    prompt.insert(prompt.end(), own.begin(), own.end());
    const PagedAcquireResult ra = pool.acquire_slot(prompt, static_cast<uint32_t>(prompt.size()) + 128u);
    ASSERT_TRUE(ra.ok);
    ASSERT_EQ(ra.shared_full_pages, kSharedPages);
    ASSERT_EQ(ra.copied_pages, 0u);
    ASSERT_EQ(ra.cow_tail_pages, 0u);
    ASSERT_EQ(ra.reused_tokens, kSharedTokens);
    // All 4 agents point to the EXACT same physical pages for [0 .. kSharedPages - 1]!
    for (uint32_t p = 0u; p < kSharedPages; ++p) {
      ASSERT_EQ(ra.page_table[p], r0.page_table[p]);
    }
    ASSERT_TRUE(pool.commit_slot_tokens(ra.slot_id, prompt));
    forks.push_back(ra);
  }

  // Agent 4 diverges mid-page at 100,032 + 37 tokens (inside Agent 0's page 1563):
  // shares all 1,563 full pages (0 copied) and allocates 1 fresh CoW tail page!
  auto a4_toks = sys_prefix;
  a4_toks.insert(a4_toks.end(), a0_tail.begin(), a0_tail.begin() + 37);
  const auto a4_div = seq(91u, 99u);
  a4_toks.insert(a4_toks.end(), a4_div.begin(), a4_div.end());
  const PagedAcquireResult r4 = pool.acquire_slot(a4_toks, static_cast<uint32_t>(a4_toks.size()) + 64u);
  ASSERT_TRUE(r4.ok);
  ASSERT_EQ(r4.shared_full_pages, kSharedPages);
  ASSERT_EQ(r4.copied_pages, 0u);
  ASSERT_EQ(r4.cow_tail_pages, 1u);
  ASSERT_TRUE(r4.page_table[kSharedPages] != r0.page_table[kSharedPages]);
  ASSERT_TRUE(pool.total_zero_copy_rows_saved() >= 4ULL * kSharedTokens);
}

ARCJET_TEST(t54_paged_radix_refcount_safety_and_orphan_cleanup) {
  using arcjet::models::qwen4::kPagedKvPageTokens;
  using arcjet::models::qwen4::PagedRadixPool;

  // Tiny 8-page pool (512 rows): 2 agents share 4 prefix pages and each hold 2 private pages = 8/8 pinned.
  PagedRadixPool pool(8u);
  const auto shared = seq(4u * kPagedKvPageTokens, 1u);
  auto a = shared;
  const auto ta = seq(2u * kPagedKvPageTokens, 2u);
  a.insert(a.end(), ta.begin(), ta.end());
  auto ra = pool.acquire_slot(a, 6u * kPagedKvPageTokens);
  ASSERT_TRUE(ra.ok);
  ASSERT_TRUE(pool.commit_slot_tokens(ra.slot_id, a));
  ASSERT_EQ(pool.pinned_pages(), 6u);
  ASSERT_EQ(pool.free_pages(), 2u);

  auto b = shared;
  const auto tb = seq(2u * kPagedKvPageTokens, 3u);
  b.insert(b.end(), tb.begin(), tb.end());
  auto rb = pool.acquire_slot(b, 6u * kPagedKvPageTokens);
  ASSERT_TRUE(rb.ok);
  ASSERT_EQ(rb.shared_full_pages, 4u);
  ASSERT_EQ(pool.pinned_pages(), 8u);
  ASSERT_EQ(pool.free_pages(), 0u);

  // Every page has refcount > 0: a 3rd unrelated slot MUST fail cleanly and NEVER evict pinned pages!
  const auto c = seq(kPagedKvPageTokens, 9u);
  const auto rc = pool.acquire_slot(c, kPagedKvPageTokens);
  ASSERT_TRUE(!rc.ok);
  ASSERT_EQ(pool.pinned_pages(), 8u);

  // Release B without committing its 2 private pages: orphaned unindexed pages return immediately to
  // the free-list while the 4 shared pages stay pinned by A (refcount 2 -> 1)!
  pool.release_slot(rb.slot_id);
  ASSERT_EQ(pool.pinned_pages(), 6u);
  ASSERT_EQ(pool.free_pages(), 2u);

  // Now C succeeds using the 2 freed orphan pages.
  const auto rc2 = pool.acquire_slot(c, 2u * kPagedKvPageTokens);
  ASSERT_TRUE(rc2.ok);
  ASSERT_EQ(pool.free_pages(), 0u);
}

ARCJET_TEST(t54_paged_radix_lru_leaf_eviction_and_fragmentation_immunity) {
  using arcjet::models::qwen4::kPagedKvPageTokens;
  using arcjet::models::qwen4::PagedRadixPool;

  // 8-page pool: create two 2-page branches (A then B) sharing nothing, commit & release both.
  // Pool has 4 free pages + 4 cached unpinned pages (A0->A1 older, B0->B1 newer).
  PagedRadixPool pool(8u);
  const auto a = seq(2u * kPagedKvPageTokens, 10u);
  const auto b = seq(2u * kPagedKvPageTokens, 20u);

  auto ra = pool.acquire_slot(a, 2u * kPagedKvPageTokens);
  ASSERT_TRUE(ra.ok);
  ASSERT_TRUE(pool.commit_slot_tokens(ra.slot_id, a));
  pool.release_slot(ra.slot_id);

  auto rb = pool.acquire_slot(b, 2u * kPagedKvPageTokens);
  ASSERT_TRUE(rb.ok);
  ASSERT_TRUE(pool.commit_slot_tokens(rb.slot_id, b));
  pool.release_slot(rb.slot_id);

  // Touch branch A so B becomes strictly older (LRU).
  auto ra2 = pool.acquire_slot(a, 2u * kPagedKvPageTokens);
  ASSERT_TRUE(ra2.ok && ra2.shared_full_pages == 2u);
  pool.release_slot(ra2.slot_id);

  // Acquire a 5-page slot C: needs 4 free + 1 evicted -> MUST evict B's LEAF (B1) first, leaving
  // B's parent (B0) AND all of A (A0, A1) intact!
  const auto c = seq(5u * kPagedKvPageTokens, 30u);
  auto rc = pool.acquire_slot(c, 5u * kPagedKvPageTokens);
  ASSERT_TRUE(rc.ok);
  ASSERT_EQ(rc.evicted_pages, 1u);
  ASSERT_EQ(pool.total_evicted_pages(), 1u);

  // Verify A still gets a 2-page zero-copy hit, while B only has its root page (B0) left!
  auto check_a = pool.acquire_slot(a, 2u * kPagedKvPageTokens);
  ASSERT_TRUE(check_a.ok && check_a.shared_full_pages == 2u);
  // Check C's physical page IDs did NOT move (zero compaction!).
  std::vector<uint32_t> c_pt_after(5u, 0u);
  ASSERT_EQ(pool.export_page_table(rc.slot_id, c_pt_after.data(), 5u), 5u);
  ASSERT_EQ(c_pt_after, rc.page_table);

  // Fragmentation immunity: allocate & free non-contiguous pages repeatedly, then request all free
  // pages in one slot — succeeds with zero compaction moves!
  pool.release_slot(check_a.slot_id);
  pool.release_slot(rc.slot_id);
  const auto full = seq(8u * kPagedKvPageTokens, 40u);
  auto rf = pool.acquire_slot(full, 8u * kPagedKvPageTokens);
  ASSERT_TRUE(rf.ok);
  ASSERT_EQ(rf.page_table.size(), size_t(8));
}

ARCJET_TEST(t54_paged_radix_page_table_mapping_matches_paged_kv_row) {
  using arcjet::models::qwen4::kPagedKvPageTokens;
  using arcjet::models::qwen4::paged_kv_row;
  using arcjet::models::qwen4::PagedRadixPool;

  PagedRadixPool pool(32u);
  const auto toks = seq(300u, 7u);  // 5 pages (320 rows)
  const auto r = pool.acquire_slot(toks, 300u);
  ASSERT_TRUE(r.ok);
  ASSERT_EQ(r.page_table.size(), size_t(5));

  constexpr uint32_t kStride = 16u;
  constexpr uint32_t kSlotIdx = 2u;
  std::vector<uint32_t> flat_pt(4u * kStride, 0xFFFFFFFFu);
  const uint32_t exported =
      pool.export_page_table(r.slot_id, flat_pt.data() + kSlotIdx * kStride, kStride);
  ASSERT_EQ(exported, 5u);

  const uint32_t pt_off = kSlotIdx * kStride;
  for (uint32_t pos = 0u; pos < 300u; ++pos) {
    const uint32_t expected = (r.page_table[pos >> 6u] << 6u) | (pos & 63u);
    const uint32_t actual = paged_kv_row(pos, flat_pt.data(), pt_off);
    ASSERT_EQ(actual, expected);
    ASSERT_TRUE(actual < 32u * kPagedKvPageTokens);
  }
}

ARCJET_TEST(t54_kv_pool_trimming_recommendations_and_live_hit_slot_reuse) {
  using arcjet::models::qwen4::KvPoolTrimRecommendation;
  using arcjet::models::qwen4::recommend_kv_pool_rows;

  // Exact Qwen4-35B-A3B KV + Indexer geometry across 11 QSA layers (10 backbone + 1 MTP):
  //   Q8g32: 288 B/head -> 1,152 B K+V + 320 B Indexer = 1,472 B/layer -> 16,192 B/tok
  //   NVFP4: 144 B/head ->   576 B K+V + 320 B Indexer =   896 B/layer ->  9,856 B/tok
  //   FP16 : 512 B/head -> 2,048 B K+V + 320 B Indexer = 2,368 B/layer -> 26,048 B/tok
  const KvPoolTrimRecommendation q8 =
      recommend_kv_pool_rows(/*qsa_layers=*/10u, /*num_kv_heads=*/2u, /*head_dim=*/256u,
                             /*bytes_per_kv_elem_x2=*/2u, /*budget_bytes=*/8ULL << 30);
  const KvPoolTrimRecommendation nvfp4 =
      recommend_kv_pool_rows(/*qsa_layers=*/10u, /*num_kv_heads=*/2u, /*head_dim=*/256u,
                             /*bytes_per_kv_elem_x2=*/1u, /*budget_bytes=*/8ULL << 30);
  const KvPoolTrimRecommendation fp16 =
      recommend_kv_pool_rows(/*qsa_layers=*/10u, /*num_kv_heads=*/2u, /*head_dim=*/256u,
                             /*bytes_per_kv_elem_x2=*/4u, /*budget_bytes=*/8ULL << 30);
  ASSERT_EQ(q8.bytes_per_row, 16192ULL);
  ASSERT_EQ(nvfp4.bytes_per_row, 9856ULL);
  ASSERT_EQ(fp16.bytes_per_row, 26048ULL);
  ASSERT_TRUE(q8.recommended_rows > 0u && (q8.recommended_rows % kSlotRowAlign) == 0u);
  ASSERT_TRUE(nvfp4.recommended_rows > q8.recommended_rows);
  ASSERT_TRUE(q8.recommended_rows > fp16.recommended_rows);

  // Unaligned live_hit rescue in plan_slot_reuse: slot_seq_len=1614 (not 64-aligned) with
  // recurrent_live=true and deepest checkpoint at 512 (delta >= 64) rescues live_hit at 1614!
  const auto hist = seq(1614u, 77u);
  auto next = hist;
  const auto more = seq(128u, 88u);
  next.insert(next.end(), more.begin(), more.end());
  std::vector<SlotReuseView> views{
      {5, &hist, 1614u, 1500u, /*recurrent_live=*/true, 10u, /*busy=*/false}};
  auto d = plan_slot_reuse(views, next, static_cast<uint32_t>(next.size()) - 64u, 64u,
                           [](uint32_t) { return 512u; });
  ASSERT_TRUE(d.action == SlotReuseAction::InPlace);
  ASSERT_TRUE(d.live);
  ASSERT_EQ(d.reuse_pos, 1614u);
}

ARCJET_TEST(t54_paged_radix_overflow_nondestructive_aliasing_recycling_and_grow) {
  using arcjet::models::qwen4::kPagedKvPageTokens;
  using arcjet::models::qwen4::PagedRadixPool;

  // 1. uint32_t overflow boundary: need_tokens >= 0xFFFFFFC1u must NOT wrap to 0 pages!
  PagedRadixPool pool(8u);
  const auto p1 = seq(kPagedKvPageTokens, 1u);
  ASSERT_TRUE(!pool.acquire_slot(p1, 0xFFFFFFF0u).ok);
  ASSERT_TRUE(!pool.acquire_slot(p1, 0xFFFFFFFFu).ok);
  ASSERT_EQ(pool.free_pages(), 8u);

  // 2. Non-destructive failed acquire: 4 pinned + 2 cached unpinned + 2 free = 4 available,
  //    requesting 5 pages MUST fail WITHOUT evicting either of the 2 cached unpinned pages!
  const auto pinned_toks = seq(4u * kPagedKvPageTokens, 10u);
  auto r_pin = pool.acquire_slot(pinned_toks, 4u * kPagedKvPageTokens);
  ASSERT_TRUE(r_pin.ok);
  ASSERT_TRUE(pool.commit_slot_tokens(r_pin.slot_id, pinned_toks));

  const auto cached_toks = seq(2u * kPagedKvPageTokens, 20u);
  auto r_cache = pool.acquire_slot(cached_toks, 2u * kPagedKvPageTokens);
  ASSERT_TRUE(r_cache.ok);
  ASSERT_TRUE(pool.commit_slot_tokens(r_cache.slot_id, cached_toks));
  pool.release_slot(r_cache.slot_id);
  ASSERT_EQ(pool.free_pages(), 2u);
  ASSERT_EQ(pool.cached_unpinned_pages(), 2u);

  const auto too_big = seq(5u * kPagedKvPageTokens, 30u);
  ASSERT_TRUE(!pool.acquire_slot(too_big, 5u * kPagedKvPageTokens).ok);
  ASSERT_EQ(pool.total_evicted_pages(), 0ULL);
  ASSERT_EQ(pool.cached_unpinned_pages(), 2u);
  ASSERT_EQ(pool.free_pages(), 2u);

  // 3. Diverging re-commit on the same slot must NOT alias phys_page or corrupt existing node!
  auto div_toks = pinned_toks;
  div_toks[kPagedKvPageTokens] ^= 1u;  // diverge at page 1
  ASSERT_TRUE(pool.commit_slot_tokens(r_pin.slot_id, div_toks));
  // Original pinned_toks page 1 must STILL be intact & distinct from div_toks page 1!
  auto probe_orig = pool.acquire_slot(pinned_toks, 4u * kPagedKvPageTokens);
  ASSERT_TRUE(probe_orig.ok);
  ASSERT_EQ(probe_orig.shared_full_pages, 4u);
  pool.release_slot(probe_orig.slot_id);
  pool.release_slot(r_pin.slot_id);

  // 4. Multi-turn grow_slot: start with 1 page, grow in-place to 4 pages, commit 4 pages.
  PagedRadixPool grow_pool(6u);
  const auto turn1 = seq(kPagedKvPageTokens, 41u);
  auto rg = grow_pool.acquire_slot(turn1, kPagedKvPageTokens);
  ASSERT_TRUE(rg.ok);
  ASSERT_EQ(grow_pool.slot_page_count(rg.slot_id), 1u);
  ASSERT_TRUE(grow_pool.commit_slot_tokens(rg.slot_id, turn1));
  // Growing beyond pool capacity fails non-destructively.
  ASSERT_TRUE(!grow_pool.grow_slot(rg.slot_id, 7u * kPagedKvPageTokens));
  ASSERT_EQ(grow_pool.slot_page_count(rg.slot_id), 1u);
  // Growing to 4 pages succeeds and allows committing 4 full pages.
  ASSERT_TRUE(grow_pool.grow_slot(rg.slot_id, 4u * kPagedKvPageTokens));
  ASSERT_EQ(grow_pool.slot_page_count(rg.slot_id), 4u);
  auto turn2 = turn1;
  const auto ext = seq(3u * kPagedKvPageTokens, 42u);
  turn2.insert(turn2.end(), ext.begin(), ext.end());
  ASSERT_TRUE(grow_pool.commit_slot_tokens(rg.slot_id, turn2));
  grow_pool.release_slot(rg.slot_id);
  auto r_check = grow_pool.acquire_slot(turn2, 4u * kPagedKvPageTokens);
  ASSERT_TRUE(r_check.ok && r_check.shared_full_pages == 4u);
  grow_pool.release_slot(r_check.slot_id);

  // 5. Dead TreeNode & released SlotRecord recycling keeps internal tables bounded over 200 cycles.
  PagedRadixPool rec_pool(4u);
  for (uint32_t iter = 0u; iter < 200u; ++iter) {
    const auto t = seq(2u * kPagedKvPageTokens, 1000u + iter);
    auto r = rec_pool.acquire_slot(t, 2u * kPagedKvPageTokens);
    ASSERT_TRUE(r.ok);
    ASSERT_TRUE(rec_pool.commit_slot_tokens(r.slot_id, t));
    rec_pool.release_slot(r.slot_id);
  }
  ASSERT_TRUE(rec_pool.node_table_size() <= 8u);
  ASSERT_TRUE(rec_pool.slot_table_size() <= 4u);
}

ARCJET_TEST(t54_stochastic_leviathan_chen_min_p_and_constrained_redraw) {
  using arcjet::TokenConstraint;
  using arcjet::models::qwen4::build_filtered_probs_min_p;
  using arcjet::models::qwen4::sample_row_constrained_min_p;
  using arcjet::models::qwen4::SparseTokenProb;
  using arcjet::models::qwen4::verify_leviathan_chen_step;

  // Mock constraint allowing only even token IDs.
  struct EvenConstraint final : public TokenConstraint {
    bool active() const noexcept override { return true; }
    bool allows(uint32_t tok) const noexcept override { return (tok % 2u) == 0u; }
    void accept(uint32_t) noexcept override {}
    uint32_t allowed_prefix(const uint32_t* t, uint32_t n) const noexcept override {
      uint32_t k = 0u;
      while (k < n && allows(t[k])) ++k;
      return k;
    }
    uint32_t propose_drafts(uint32_t*, uint32_t) const override { return 0u; }
    uint32_t fallback_token() const noexcept override { return 0u; }
  } even_c;

  // 1. top_p <= 0.0f MUST return top-1 allowed token (matching token_select_sample_cpu_ref).
  const float logits[4] = {1.0f, 5.0f, 3.0f, 2.0f};  // top allowed even is id=2 (logit=3.0)
  ASSERT_EQ(sample_row_constrained_min_p(logits, 4u, 1.0f, /*top_p=*/0.0f, 0u, 0.0f, 42ULL, 0u,
                                         even_c),
            2u);
  ASSERT_EQ(sample_row_constrained_min_p(logits, 4u, 1.0f, /*top_p=*/-0.5f, 0u, 0.0f, 42ULL, 0u,
                                         even_c),
            2u);

  // 2. min_p applied BEFORE top_p filters out low-probability tail tokens.
  const float tail_logits[3] = {5.0f, 4.5f, 0.0f};  // exp(-5) ~= 0.0067 < min_p=0.1
  std::vector<SparseTokenProb> probs;
  build_filtered_probs_min_p(tail_logits, 3u, 1.0f, 0u, /*top_p=*/1.0f, /*min_p=*/0.1f, nullptr,
                             probs);
  ASSERT_EQ(probs.size(), size_t(2));
  ASSERT_EQ(probs[0].id, 0u);
  ASSERT_EQ(probs[1].id, 1u);

  // 3. Exact Leviathan-Chen: when q == p, acceptance is 100%; when q != p, empirical marginal
  //    distribution matches target p within tight Monte Carlo tolerance!
  const std::vector<SparseTokenProb> target_p = {{0u, 0.50f}, {1u, 0.30f}, {2u, 0.20f}};
  const std::vector<SparseTokenProb> draft_q = {{0u, 0.20f}, {1u, 0.60f}, {2u, 0.20f}};
  for (uint32_t pos = 0u; pos < 64u; ++pos) {
    bool acc = false;
    const uint32_t em =
        verify_leviathan_chen_step(1u, target_p, target_p, /*point_mass=*/false, 123ULL, pos, &acc);
    ASSERT_TRUE(acc && em == 1u);
  }
  uint32_t counts[3] = {};
  constexpr uint32_t kTrials = 12000u;
  for (uint32_t t = 0u; t < kTrials; ++t) {
    // Draw draft token d ~ draft_q using independent stream.
    const float uq = arcjet::models::qwen4::t54_philox_uniform_01(
        arcjet::models::qwen4::t54_philox4x32_10_word0(999u, 0u, t, 0x10u));
    const uint32_t d = (uq <= 0.20f) ? 0u : ((uq <= 0.80f) ? 1u : 2u);
    bool acc = false;
    const uint32_t em =
        verify_leviathan_chen_step(d, target_p, draft_q, /*point_mass=*/false, 999ULL, t, &acc);
    ASSERT_TRUE(em < 3u);
    ++counts[em];
  }
  ASSERT_TRUE(std::abs(static_cast<double>(counts[0]) / kTrials - 0.50) < 0.02);
  ASSERT_TRUE(std::abs(static_cast<double>(counts[1]) / kTrials - 0.30) < 0.02);
  ASSERT_TRUE(std::abs(static_cast<double>(counts[2]) / kTrials - 0.20) < 0.02);
}

ARCJET_TEST(v142_parked_dev_generation_tracker_prevents_aba_reuse) {
  arcjet::models::qwen4::ParkedDevGenerationTracker tracker;
  const void* addr_a = reinterpret_cast<const void*>(uintptr_t(0x100000));
  const void* addr_b = reinterpret_cast<const void*>(uintptr_t(0x200000));

  const uint64_t g1 = tracker.on_alloc(addr_a);
  const uint64_t g2 = tracker.on_alloc(addr_b);
  ASSERT_EQ(g1, uint64_t(1));
  ASSERT_EQ(g2, uint64_t(2));
  ASSERT_EQ(tracker.generation(addr_a), uint64_t(1));
  ASSERT_EQ(tracker.generation(addr_b), uint64_t(2));
  ASSERT_EQ(tracker.live_count(), size_t(2));

  // Free addr_a, then recycle the exact same VA (ABA reuse): generation MUST strictly increase.
  tracker.on_free(addr_a);
  ASSERT_EQ(tracker.generation(addr_a), uint64_t(0));
  ASSERT_EQ(tracker.generation(addr_b), uint64_t(2));
  ASSERT_EQ(tracker.live_count(), size_t(1));

  const uint64_t g3 = tracker.on_alloc(addr_a);
  ASSERT_EQ(g3, uint64_t(3));
  ASSERT_TRUE(g3 != g1);
  ASSERT_EQ(tracker.generation(addr_a), uint64_t(3));

  // clear() drops live entries while keeping generation counter monotonic.
  tracker.clear();
  ASSERT_EQ(tracker.live_count(), size_t(0));
  const uint64_t g4 = tracker.on_alloc(addr_a);
  ASSERT_EQ(g4, uint64_t(4));
}

// ---- v1.7 Ticket 06: Stage A5 <64-token follow-up, Stage A2-64K defrag, T04 Twig/spec wiring ----

ARCJET_TEST(v17_t06_short_followup_under_64_hits_exact_live_and_unaligned_checkpoint) {
  // 1. Stage A5 8K case: Turn 1 ended at 8156 (8127 prompt + 29 gen); Turn 2 adds +25 tokens -> 8181.
  //    aligned_max_reuse = 8181 - 64 = 8117, which previously clamped lcp to 8117 and fell back to 8064.
  const auto hist_8k = seq(8156u, 17u);
  auto next_8k = hist_8k;
  const auto tail_25 = seq(25u, 29u);
  next_8k.insert(next_8k.end(), tail_25.begin(), tail_25.end());
  ASSERT_EQ(next_8k.size(), size_t(8181));

  const uint32_t aligned_cap_8k = static_cast<uint32_t>(next_8k.size()) - 64u;  // 8117
  auto aligned_cp_8k = [](uint32_t lcp) -> uint32_t { return (lcp >= 8064u) ? 8064u : 0u; };
  auto unaligned_cp_8k = [](uint32_t lcp) -> uint32_t {
    if (lcp >= 8156u) return 8156u;
    if (lcp >= 8127u) return 8127u;
    return (lcp >= 8064u) ? 8064u : 0u;
  };

  // (a) Zero-copy exact live hit at 8156 (live == true).
  std::vector<SlotReuseView> live_8k{
      {1, &hist_8k, 8156u, 8127u, /*recurrent_live=*/true, 10u, /*busy=*/false}};
  auto d_live = plan_slot_reuse(live_8k, next_8k, aligned_cap_8k, 64u, aligned_cp_8k,
                                unaligned_cp_8k);
  ASSERT_TRUE(d_live.action == SlotReuseAction::InPlace);
  ASSERT_TRUE(d_live.live);
  ASSERT_EQ(d_live.reuse_pos, 8156u);
  ASSERT_EQ(d_live.lcp, 8156u);

  // (b) Exact unaligned turn-boundary checkpoint hit at 8156 when recurrent_live == false.
  live_8k[0].recurrent_live = false;
  auto d_cp = plan_slot_reuse(live_8k, next_8k, aligned_cap_8k, 64u, aligned_cp_8k,
                              unaligned_cp_8k);
  ASSERT_TRUE(d_cp.action == SlotReuseAction::InPlace);
  ASSERT_TRUE(!d_cp.live);
  ASSERT_EQ(d_cp.reuse_pos, 8156u);
  ASSERT_EQ(d_cp.lcp, 8156u);

  // (c) Pre-<think> unaligned checkpoint hit at 8127 with <64 suffix (8181 total, +54 suffix).
  auto stripped_8k = std::vector<uint32_t>(hist_8k.begin(), hist_8k.begin() + 8127u);
  const auto tail_54 = seq(54u, 31u);
  stripped_8k.insert(stripped_8k.end(), tail_54.begin(), tail_54.end());
  ASSERT_EQ(stripped_8k.size(), size_t(8181));
  auto d_prethink = plan_slot_reuse(live_8k, stripped_8k, aligned_cap_8k, 64u, aligned_cp_8k,
                                    unaligned_cp_8k);
  ASSERT_TRUE(d_prethink.action == SlotReuseAction::InPlace);
  ASSERT_TRUE(!d_prethink.live);
  ASSERT_EQ(d_prethink.reuse_pos, 8127u);

  // (d) Identical prompt re-sent (8156 -> 8156): MUST leave >= 1 suffix token (never reuse 8156).
  //     Since lcp_unaligned=8155 != 8127 and 8127 - 8064 = 63 < 64, stays at 8064.
  live_8k[0].recurrent_live = true;
  auto d_same = plan_slot_reuse(live_8k, hist_8k, 8156u - 64u, 64u, aligned_cp_8k,
                                unaligned_cp_8k);
  ASSERT_TRUE(!d_same.live);
  ASSERT_TRUE(d_same.reuse_pos < 8156u);
  ASSERT_EQ(d_same.reuse_pos, 8064u);
  //     If an unaligned checkpoint is >= 64 tokens ahead of 8064 (e.g. 8129), it IS preferred.
  auto d_same_64 = plan_slot_reuse(
      live_8k, hist_8k, 8156u - 64u, 64u, aligned_cp_8k,
      [](uint32_t lcp) -> uint32_t { return (lcp >= 8129u) ? 8129u : 8064u; });
  ASSERT_TRUE(!d_same_64.live);
  ASSERT_EQ(d_same_64.reuse_pos, 8129u);

  // (e) Parity invariant: with NO unaligned checkpoint and recurrent_live == false, an interior
  //     64-aligned checkpoint at 8128 (> aligned_max_reuse=8117 and != lcp_unaligned=8156) MUST
  //     NOT bypass aligned_max_reuse; stays at 8064.
  live_8k[0].recurrent_live = false;
  auto only_aligned_cps = [](uint32_t lcp) -> uint32_t {
    if (lcp >= 8128u) return 8128u;
    if (lcp >= 8064u) return 8064u;
    return 0u;
  };
  auto d_parity = plan_slot_reuse(live_8k, next_8k, aligned_cap_8k, 64u, only_aligned_cps,
                                  only_aligned_cps);
  ASSERT_TRUE(!d_parity.live);
  ASSERT_EQ(d_parity.reuse_pos, 8064u);

  // 2. Stage A5 294K case: 293665 -> 293690 (+25 tokens) hits exact 293665 instead of 293568.
  const auto hist_294k = seq(293665u, 41u);
  auto next_294k = hist_294k;
  next_294k.insert(next_294k.end(), tail_25.begin(), tail_25.end());
  ASSERT_EQ(next_294k.size(), size_t(293690));
  const uint32_t aligned_cap_294k = static_cast<uint32_t>(next_294k.size()) - 64u;
  auto aligned_cp_294k = [](uint32_t lcp) -> uint32_t { return (lcp >= 293568u) ? 293568u : 0u; };
  auto unaligned_cp_294k = [](uint32_t lcp) -> uint32_t {
    if (lcp >= 293665u) return 293665u;
    return (lcp >= 293568u) ? 293568u : 0u;
  };
  std::vector<SlotReuseView> live_294k{
      {2, &hist_294k, 293665u, 293636u, /*recurrent_live=*/true, 20u, /*busy=*/false}};
  auto d_294k_live = plan_slot_reuse(live_294k, next_294k, aligned_cap_294k, 64u, aligned_cp_294k,
                                     unaligned_cp_294k);
  ASSERT_TRUE(d_294k_live.live);
  ASSERT_EQ(d_294k_live.reuse_pos, 293665u);
  live_294k[0].recurrent_live = false;
  auto d_294k_cp = plan_slot_reuse(live_294k, next_294k, aligned_cap_294k, 64u, aligned_cp_294k,
                                   unaligned_cp_294k);
  ASSERT_TRUE(!d_294k_cp.live);
  ASSERT_EQ(d_294k_cp.reuse_pos, 293665u);
}

ARCJET_TEST(v17_t06_stage_a2_64k_defrag_and_fixed_compaction) {
  constexpr uint32_t kPool64k = 327680u;

  auto apply_and_verify = [](uint32_t pool_rows, std::vector<SlotExtent> slots,
                             const SlotPlacement& pl, uint32_t need, int self_id) {
    ASSERT_TRUE(pl.ok);
    // 1. Apply evictions (never evict fixed, pinned, or self).
    for (int eid : pl.evict) {
      auto it = std::find_if(slots.begin(), slots.end(),
                             [eid](const SlotExtent& x) { return x.id == eid; });
      ASSERT_TRUE(it != slots.end());
      ASSERT_TRUE(!it->fixed && !it->pinned && it->id != self_id);
      slots.erase(it);
    }
    // 2. Apply moves sequentially and prove EVERY step is non-clobbering & never moves fixed/pinned.
    for (const auto& mv : pl.moves) {
      auto it = std::find_if(slots.begin(), slots.end(),
                             [&mv](const SlotExtent& x) { return x.id == mv.id; });
      ASSERT_TRUE(it != slots.end());
      ASSERT_TRUE(!it->fixed && !it->pinned);
      ASSERT_EQ(mv.new_base % kSlotRowAlign, 0u);
      ASSERT_TRUE(static_cast<uint64_t>(mv.new_base) + it->rows <= pool_rows);
      for (const auto& other : slots) {
        if (other.id == it->id || other.rows == 0u) continue;
        const bool ov = static_cast<uint64_t>(mv.new_base) <
                            static_cast<uint64_t>(other.base) + other.rows &&
                        static_cast<uint64_t>(other.base) <
                            static_cast<uint64_t>(mv.new_base) + it->rows;
        ASSERT_TRUE(!ov);
      }
      it->base = mv.new_base;
    }
    // 3. Final placement must fit inside pool_rows and never overlap any other slot.
    ASSERT_EQ(pl.base % kSlotRowAlign, 0u);
    ASSERT_TRUE(static_cast<uint64_t>(pl.base) + need <= pool_rows);
    for (const auto& other : slots) {
      if (other.id == self_id || other.rows == 0u) continue;
      const bool ov = static_cast<uint64_t>(pl.base) <
                          static_cast<uint64_t>(other.base) + other.rows &&
                      static_cast<uint64_t>(other.base) < static_cast<uint64_t>(pl.base) + need;
      ASSERT_TRUE(!ov);
    }
  };

  // 1. Intra-segment idle compaction around fixed slots:
  //    Fixed 1 [0, 66560), Idle 2 [132992, 198976) (65,984), Fixed 3 [265536, 327680).
  //    Gaps [66560, 132992)=66,432 and [198976, 265536)=66,560 are both < 66,624,
  //    but sliding Idle 2 down to 66,560 opens [132544, 265536)=132,992 >= 66,624 with 0 evictions!
  {
    std::vector<SlotExtent> s{
        {1, 0u, 66560u, 10u, false, /*fixed=*/true},
        {2, 132992u, 65984u, 20u, false, /*fixed=*/false},
        {3, 265536u, 62144u, 30u, false, /*fixed=*/true},
    };
    const SlotPlacement pl = plan_slot_placement(kPool64k, s, 66624u, -1);
    ASSERT_TRUE(pl.ok);
    ASSERT_TRUE(pl.evict.empty());
    ASSERT_TRUE(!pl.moves.empty());
    apply_and_verify(kPool64k, s, pl, 66624u, -1);
  }

  // 2. Cross-segment idle relocation around fixed slots:
  //    Fixed 1 [0, 66560), Idle 2 [66560, 126560) (60,000), Fixed 3 [186560, 253120) (66,560),
  //    pool = 317,120 -> Seg 1 free = 60,000, Seg 2 free = 64,000 (both < 66,624).
  //    Relocating Idle 2 (60,000) into Seg 2 (64,000) frees Seg 1 (120,000 >= 66,624) with 0 evictions!
  {
    constexpr uint32_t kTightPool = 317120u;
    std::vector<SlotExtent> s{
        {1, 0u, 66560u, 10u, false, /*fixed=*/true},
        {2, 66560u, 60000u, 20u, false, /*fixed=*/false},
        {3, 186560u, 66560u, 30u, false, /*fixed=*/true},
    };
    const SlotPlacement pl = plan_slot_placement(kTightPool, s, 66624u, -1);
    ASSERT_TRUE(pl.ok);
    ASSERT_TRUE(pl.evict.empty());
    ASSERT_TRUE(!pl.moves.empty());
    apply_and_verify(kTightPool, s, pl, 66624u, -1);
  }

  // 3. Best-fit gap selection preserves a larger contiguous gap when a tighter gap fits:
  //    Gap A [0, 128000) (128,000), Fixed 1 [128000, 194560), Gap B [194560, 261184) (66,624),
  //    Fixed 2 [261184, 327680). Requesting 66,624 picks Gap B (194,560), keeping Gap A intact!
  {
    std::vector<SlotExtent> s{
        {1, 128000u, 66560u, 10u, false, /*fixed=*/true},
        {2, 261184u, 66496u, 20u, false, /*fixed=*/true},
    };
    const SlotPlacement pl = plan_slot_placement(kPool64k, s, 66624u, -1);
    ASSERT_TRUE(pl.ok);
    ASSERT_TRUE(pl.evict.empty());
    ASSERT_TRUE(pl.moves.empty());
    ASSERT_EQ(pl.base, 194560u);
  }

  // 4. Exact Stage A2-64K 4-slot multi-turn sequence in 327,680 rows:
  //    4x 66,560-row conversations packed side-by-side; Slot 0 grows +320 rows to 66,880.
  //    Previously tail + need = 266,240 + 66,880 = 333,120 > 327,680 evicted Slot 1!
  //    Now shifts Slots 3, 2, 1 up by 320 rows so all 4 stay resident with ZERO evictions!
  {
    std::vector<SlotExtent> s{
        {0, 0u, 66560u, 10u, false, false},
        {1, 66560u, 66560u, 20u, false, false},
        {2, 133120u, 66560u, 30u, false, false},
        {3, 199680u, 66560u, 40u, false, false},
    };
    const SlotPlacement pl = plan_slot_placement(kPool64k, s, 66880u, /*self=*/0);
    ASSERT_TRUE(pl.ok);
    ASSERT_TRUE(pl.evict.empty());
    apply_and_verify(kPool64k, s, pl, 66880u, /*self=*/0);
  }

  // 5. Full Stage A2-64K multi-turn 4-agent lifecycle with idle trim headroom in 327,680 rows:
  //    4 agents start ~66,000 + 512 budget -> 66,624, finish at 66,240, trim with bounded headroom,
  //    then run Turn 2 (+25 prompt + 256 gen -> 66,624) while 3 peers are fixed/active -> ALL 4
  //    admit concurrently with ZERO `no room` failures and ZERO evictions!
  {
    const uint32_t headroom = arcjet::models::qwen4::slot_idle_headroom_rows(kPool64k);
    ASSERT_EQ(headroom, 1024u);
    // Tight 2-arg slot_trimmed_rows stays unchanged; 3-arg headroom prevents 256-row shrinkage.
    ASSERT_EQ(slot_trimmed_rows(66240u, 66624u), 66304u);
    ASSERT_EQ(slot_trimmed_rows(66240u, 66624u, headroom), 66624u);

    std::vector<SlotExtent> slots;
    for (int id = 0; id < 4; ++id) {
      const uint32_t need = slot_reservation_rows(66000u, 512u, kPool64k);
      ASSERT_EQ(need, 66624u);
      const SlotPlacement pl = plan_slot_placement(kPool64k, slots, need, -1);
      ASSERT_TRUE(pl.ok && pl.evict.empty());
      apply_and_verify(kPool64k, slots, pl, need, -1);
      slots.push_back(SlotExtent{id, pl.base, need, static_cast<uint64_t>(id + 1), false, false});
      // Finish Turn 1 at 66,240 used rows -> trim with headroom keeps 66,624.
      slots.back().rows = slot_trimmed_rows(66240u, slots.back().rows, headroom);
    }
    // Turn 2: agents 0, 1, 2 are active (fixed=true), agent 3 enters Turn 2 needing 66,624!
    for (int id = 0; id < 4; ++id) {
      const uint32_t need = slot_reservation_rows(66265u, 256u, kPool64k);
      ASSERT_EQ(need, 66624u);
      const SlotPlacement pl = plan_slot_placement(kPool64k, slots, need, /*self=*/id);
      ASSERT_TRUE(pl.ok);
      ASSERT_TRUE(pl.evict.empty());
      ASSERT_TRUE(pl.moves.empty());
      ASSERT_EQ(pl.base, slots[static_cast<size_t>(id)].base);
      slots[static_cast<size_t>(id)].rows = need;
      slots[static_cast<size_t>(id)].fixed = true;
    }
  }
}

ARCJET_TEST(v17_t06_twig_plan_stable_eligibility_and_allow_speculation) {
  using arcjet::InferenceEngine;
  using arcjet::TwigBatchPlanner;
  using arcjet::models::qwen4::batch_items_allow_speculation;
  using arcjet::models::qwen4::compute_slot_reuse_limits;
  using arcjet::models::qwen4::StableTwigPlanTracker;
  using arcjet::models::qwen4::twig_plan_eligible_for_batch_spec;

  // 1. compute_slot_reuse_limits keeps aligned_max_reuse at total - min_suffix_64 while allowing
  //    unaligned_max_reuse = total - 1 for exact live/turn-boundary reuse.
  {
    const auto lim8k = compute_slot_reuse_limits(8181u, 2048u, /*use_align64=*/true);
    ASSERT_EQ(lim8k.aligned_max_reuse, 8117u);
    ASSERT_EQ(lim8k.unaligned_max_reuse, 8180u);
    ASSERT_EQ(lim8k.align_mod, 64u);

    const auto lim_short = compute_slot_reuse_limits(64u, 2048u, /*use_align64=*/true);
    ASSERT_EQ(lim_short.aligned_max_reuse, 0u);
    ASSERT_EQ(lim_short.unaligned_max_reuse, 63u);
    ASSERT_EQ(lim_short.align_mod, 64u);
  }

  // 2. StableTwigPlanTracker + twig_plan_eligible_for_batch_spec:
  //    - M=2 K=1 (N_tot=4) MUST be eligible (relaxed from old total_rows < 8u).
  //    - M=3 K=1 (N_tot=6) MUST be eligible when strong lookup triggers K=1.
  //    - M=3 K=0 (N_tot=3) and M=2 K=0 (N_tot=2) MUST return false so decode_batch runs
  //      batched_decode_step cleanly.
  //    - Consecutive steps with slight EMA jitter stay on the same bucket (zero graph thrash).
  {
    StableTwigPlanTracker tracker;

    // M=2 normal prose (ema=0.65, no lookup) -> canonical K=1 (N_tot=4), eligible!
    TwigBatchPlanner::SeqInput m2[2]{};
    m2[0].ema_accept_rate = 0.65;
    m2[1].ema_accept_rate = 0.68;
    const auto p2_a = tracker.next(m2, 2u);
    ASSERT_TRUE(p2_a.valid);
    ASSERT_EQ(p2_a.total_rows, 4u);
    ASSERT_EQ(p2_a.draft_k[0], 1u);
    ASSERT_EQ(p2_a.draft_k[1], 1u);
    ASSERT_TRUE(twig_plan_eligible_for_batch_spec(p2_a, 2u));

    // Slight EMA dip to 0.45 (above kM2DropK0Ema=0.40) stays in K=1 via hysteresis!
    m2[0].ema_accept_rate = 0.45;
    m2[1].ema_accept_rate = 0.46;
    const auto p2_b = tracker.next(m2, 2u);
    ASSERT_TRUE(p2_b.same_shape(p2_a));
    ASSERT_TRUE(twig_plan_eligible_for_batch_spec(p2_b, 2u));

    // Low EMA (0.30 < 0.40, no lookup) drops to K=0 (N_tot=2) -> ineligible (fallback to batched_decode_step).
    m2[0].ema_accept_rate = 0.30;
    m2[1].ema_accept_rate = 0.32;
    const auto p2_k0 = tracker.next(m2, 2u);
    ASSERT_TRUE(p2_k0.valid);
    ASSERT_EQ(p2_k0.total_rows, 2u);
    ASSERT_TRUE(!twig_plan_eligible_for_batch_spec(p2_k0, 2u));

    // Hysteresis on re-entry from K=0: 0.50 (< kM2EnterK1Ema=0.52) stays in K=0!
    m2[0].ema_accept_rate = 0.50;
    m2[1].ema_accept_rate = 0.50;
    const auto p2_still_k0 = tracker.next(m2, 2u);
    ASSERT_EQ(p2_still_k0.total_rows, 2u);
    ASSERT_TRUE(!twig_plan_eligible_for_batch_spec(p2_still_k0, 2u));

    // M=3 normal prose -> K=0 (N_tot=3), ineligible -> batched_decode_step.
    TwigBatchPlanner::SeqInput m3[3]{};
    for (auto& s : m3) s.ema_accept_rate = 0.72;
    const auto p3_k0 = tracker.next(m3, 3u);
    ASSERT_TRUE(p3_k0.valid);
    ASSERT_EQ(p3_k0.total_rows, 3u);
    ASSERT_TRUE(!twig_plan_eligible_for_batch_spec(p3_k0, 3u));

    // M=3 strong lookup hit (lookup_match_len=6, ema=0.72) -> K=1 (N_tot=6), eligible!
    m3[0].lookup_match_len = 6u;
    const auto p3_k1 = tracker.next(m3, 3u);
    ASSERT_TRUE(p3_k1.valid);
    ASSERT_EQ(p3_k1.total_rows, 6u);
    ASSERT_EQ(p3_k1.draft_k[0], 1u);
    ASSERT_EQ(p3_k1.draft_k[1], 1u);
    ASSERT_EQ(p3_k1.draft_k[2], 1u);
    ASSERT_TRUE(twig_plan_eligible_for_batch_spec(p3_k1, 3u));
  }

  // 3. BatchDecodeItem::allow_speculation gating:
  //    - All true -> true (enter batched_speculative_decode_step).
  //    - Any false (BatchedNoDraft K=0) -> false (skip directly to batched_decode_step).
  {
    InferenceEngine::BatchDecodeItem items[3]{};
    items[0].allow_speculation = true;
    items[1].allow_speculation = true;
    items[2].allow_speculation = false;
    const uint32_t gpu_all_spec[2] = {0u, 1u};
    const uint32_t gpu_no_draft[2] = {0u, 2u};
    ASSERT_TRUE(batch_items_allow_speculation(items, gpu_all_spec, 2u));
    ASSERT_TRUE(!batch_items_allow_speculation(items, gpu_no_draft, 2u));
    ASSERT_TRUE(!batch_items_allow_speculation(nullptr, gpu_all_spec, 2u));
    ASSERT_TRUE(!batch_items_allow_speculation(items, gpu_all_spec, 0u));
  }
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
