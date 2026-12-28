// Ticket 07 (v1.8): KV-pool 98.8% (809,088 / 819,200) boundary crash guard, M=16 speculative
// headroom invariants, <think>/<tool_call> SSE burst + StopStringFilter stability, and
// deterministic anti-loop detector tests.

#include "arcjet/engine_iface.h"
#include "arcjet/types.h"
#include "chat_template.h"
#include "http_server.h"
#include "json.h"
#include "slot_pool.h"
#include "test_harness.h"
#include "tokenizer.h"
#include "tool_parser.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using arcjet::ErrorCode;
using arcjet::GenerationRequest;
using arcjet::InferenceEngine;
using arcjet::LoadOptions;
using arcjet::Qwen4Config;
using arcjet::Result;
using arcjet::models::qwen4::clamp_speculative_verify_rows;
using arcjet::models::qwen4::detect_repetition_loop_text;
using arcjet::models::qwen4::detect_repetition_loop_tokens;
using arcjet::models::qwen4::kContextCap200k;
using arcjet::models::qwen4::kSlotRowAlign;
using arcjet::models::qwen4::plan_slot_placement;
using arcjet::models::qwen4::plan_sticky_new_slot_relocation;
using arcjet::models::qwen4::RepetitionLoopMatch;
using arcjet::models::qwen4::slot_align_up;
using arcjet::models::qwen4::slot_reservation_rows;
using arcjet::models::qwen4::SlotExtent;
using arcjet::models::qwen4::SlotMove;
using arcjet::models::qwen4::SlotPlacement;
using arcjet::models::qwen4::SlotPool;
using arcjet::models::qwen4::SlotPoolStatus;
using arcjet::server::BpeTokenizer;
using arcjet::server::HttpServer;
using arcjet::server::JsonValue;
using arcjet::server::ServerConfig;
using arcjet::server::StreamingDetokenizer;

namespace {

constexpr uint32_t kPool819k = 819200u;

void verify_placement_step_by_step(uint32_t pool_rows,
                                   std::vector<SlotExtent> slots,
                                   const SlotPlacement& pl,
                                   uint32_t need,
                                   int self_id) {
  ASSERT_TRUE(pl.ok);
  uint32_t orig_self_base = 0u;
  uint32_t orig_self_rows = 0u;
  bool have_orig_self = false;
  for (const auto& s : slots) {
    if (self_id != -1 && s.id == self_id) {
      orig_self_base = s.base;
      orig_self_rows = s.rows;
      have_orig_self = true;
      break;
    }
  }
  for (int eid : pl.evict) {
    auto it = std::find_if(slots.begin(), slots.end(),
                           [eid](const SlotExtent& x) { return x.id == eid; });
    ASSERT_TRUE(it != slots.end());
    ASSERT_TRUE(!it->fixed && !it->pinned && it->id != self_id);
    slots.erase(it);
  }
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
  ASSERT_EQ(pl.base % kSlotRowAlign, 0u);
  ASSERT_TRUE(static_cast<uint64_t>(pl.base) + need <= pool_rows);
  for (const auto& other : slots) {
    if (other.id == self_id) {
      if (other.fixed || other.pinned) {
        ASSERT_EQ(pl.base, other.base);
      } else if (have_orig_self && orig_self_rows > 0u &&
                 (orig_self_base % kSlotRowAlign) == 0u && need > orig_self_rows &&
                 pl.base != orig_self_base) {
        // Deploy #6 / runner_slots.cpp:625 invariant: `apply_moves(pl.moves)` must leave
        // `s.base != pl.base` whenever `self` relocated to grow, so `if (pl.base != s.base)`
        // always executes `cut_history(s, keep)` and copies only `keep` rows.
        ASSERT_TRUE(other.base != pl.base);
      }
      continue;
    }
    if (other.rows == 0u) continue;
    const bool ov = static_cast<uint64_t>(pl.base) <
                        static_cast<uint64_t>(other.base) + other.rows &&
                    static_cast<uint64_t>(other.base) <
                        static_cast<uint64_t>(pl.base) + need;
    ASSERT_TRUE(!ov);
  }
}

struct HttpResp {
  int status = 0;
  std::string headers;
  std::string body;
};

HttpResp local_http_post(uint16_t port,
                         const std::string& path,
                         const std::string& body,
                         bool anthropic = false) {
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return {};
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
    ::close(fd);
    return {};
  }

  std::ostringstream req;
  req << "POST " << path << " HTTP/1.1\r\n"
      << "Host: 127.0.0.1:" << port << "\r\n"
      << "Connection: close\r\n"
      << "Content-Type: application/json\r\n";
  if (anthropic) {
    req << "anthropic-version: 2023-06-01\r\n";
  }
  req << "Content-Length: " << body.size() << "\r\n\r\n" << body;
  const std::string raw = req.str();
  size_t sent = 0;
  while (sent < raw.size()) {
    const ssize_t n = ::send(fd, raw.data() + sent, raw.size() - sent, 0);
    if (n <= 0) break;
    sent += static_cast<size_t>(n);
  }

  std::string resp_raw;
  char buf[4096];
  for (;;) {
    const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n <= 0) break;
    resp_raw.append(buf, static_cast<size_t>(n));
  }
  ::close(fd);

  HttpResp out;
  const size_t hend = resp_raw.find("\r\n\r\n");
  if (hend == std::string::npos) return out;
  out.headers = resp_raw.substr(0, hend);
  out.body = resp_raw.substr(hend + 4);
  const size_t sp = out.headers.find(' ');
  if (sp != std::string::npos) {
    out.status = std::atoi(out.headers.c_str() + sp + 1);
  }
  return out;
}

/// Deterministic mock engine delivering scripted tokens in configurable `1..16`-token speculative
/// bursts (`pending_burst_tokens` > 0 mid-burst) to exercise `HttpServer`'s atomic MTP burst drain,
/// `StreamingDetokenizer`, `ToolCallStreamParser`, `StopStringFilter`, and mid-burst tail trim!
class SpeculativeBurstMockEngine final : public InferenceEngine {
 public:
  void configure_script(std::vector<uint32_t> tokens, uint32_t burst_size) {
    std::lock_guard<std::mutex> lk(mu_);
    script_ = std::move(tokens);
    burst_size_ = std::max<uint32_t>(1u, burst_size);
    cursor_ = 0u;
    burst_q_.clear();
    mid_burst_trims_ = 0u;
    completed_calls_ = 0u;
  }

  Result<void> load(const LoadOptions&) override { return Result<void>::Ok(); }

  Result<void> prefill(const std::vector<uint32_t>& tokens) override {
    std::lock_guard<std::mutex> lk(mu_);
    prompt_tokens_ = tokens.size();
    cursor_ = 0u;
    burst_q_.clear();
    return Result<void>::Ok();
  }

  uint32_t pending_burst_tokens(uint64_t) const override {
    std::lock_guard<std::mutex> lk(mu_);
    return static_cast<uint32_t>(burst_q_.size());
  }

  Result<uint32_t> decode_step(const GenerationRequest&) override {
    std::lock_guard<std::mutex> lk(mu_);
    if (burst_q_.empty()) {
      for (uint32_t k = 0u; k < burst_size_; ++k) {
        if (cursor_ < script_.size()) {
          burst_q_.push_back(script_[cursor_++]);
        } else {
          burst_q_.push_back(Qwen4Config::im_end_token_id);
          break;
        }
      }
    }
    const uint32_t tok = burst_q_.front();
    burst_q_.pop_front();
    ++emitted_tokens_;
    return Result<uint32_t>::Ok(tok);
  }

  void on_request_complete() override {
    std::lock_guard<std::mutex> lk(mu_);
    ++completed_calls_;
    if (!burst_q_.empty()) {
      ++mid_burst_trims_;
      burst_q_.clear();
    }
  }

  void reset() override {
    std::lock_guard<std::mutex> lk(mu_);
    cursor_ = 0u;
    burst_q_.clear();
  }

  arcjet::EngineStats stats() const override {
    std::lock_guard<std::mutex> lk(mu_);
    arcjet::EngineStats st{};
    st.prompt_tokens = prompt_tokens_;
    st.completion_tokens = emitted_tokens_;
    st.pp_tok_s = 300.0;
    st.tg_tok_s = 70.0;
    return st;
  }

  uint32_t mid_burst_trims() const {
    std::lock_guard<std::mutex> lk(mu_);
    return mid_burst_trims_;
  }

 private:
  mutable std::mutex mu_;
  std::vector<uint32_t> script_;
  uint32_t burst_size_ = 1u;
  size_t cursor_ = 0u;
  std::deque<uint32_t> burst_q_;
  uint64_t prompt_tokens_ = 0u;
  uint64_t emitted_tokens_ = 0u;
  uint32_t mid_burst_trims_ = 0u;
  uint32_t completed_calls_ = 0u;
};

}  // namespace

// ============================================================================
// Seam 1: SlotPool 809,088..819,200 Boundary + M=16 Speculative Headroom
// ============================================================================

ARCJET_TEST(v18_t07_slot_align_and_reservation_overflow_and_alignment_guard) {
  ASSERT_TRUE(slot_align_up(std::numeric_limits<uint64_t>::max()) > 0ULL);
  const uint32_t unaligned_res = slot_reservation_rows(1000u, 200u, /*pool_rows=*/1050u);
  ASSERT_EQ(unaligned_res % kSlotRowAlign, 0u);
  ASSERT_TRUE(unaligned_res <= 1050u);
}

ARCJET_TEST(v18_t07_pinned_fork_source_never_moved_by_compaction) {
  std::vector<SlotExtent> s{
      {1, 102400u, 204800u, 10u, /*pinned=*/true, /*fixed=*/false},
      {2, 358400u, 204800u, 20u, /*pinned=*/false, /*fixed=*/false},
      {3, 614400u, 102400u, 30u, /*pinned=*/false, /*fixed=*/false},
  };
  const SlotPlacement pl = plan_slot_placement(kPool819k, s, 204800u, -1);
  ASSERT_TRUE(pl.ok);
  ASSERT_TRUE(pl.evict.empty());
  verify_placement_step_by_step(kPool819k, s, pl, 204800u, -1);

  // Pinned bound slot at `active_slot_base` MUST NEVER be moved by sticky relocation either!
  {
    std::vector<SlotExtent> s_sticky{
        {1, 0u, 2048u, 10u, /*pinned=*/true, /*fixed=*/false},
    };
    const auto sr_pinned = plan_sticky_new_slot_relocation(
        kPool819k, s_sticky, /*bound_id=*/1, /*bound_seq_len=*/1024u,
        /*active_slot_base=*/0u, /*need=*/4096u, /*sticky_enabled=*/true);
    ASSERT_TRUE(!sr_pinned.relocate);

    s_sticky[0].pinned = false;
    const auto sr_unpinned = plan_sticky_new_slot_relocation(
        kPool819k, s_sticky, /*bound_id=*/1, /*bound_seq_len=*/1024u,
        /*active_slot_base=*/0u, /*need=*/4096u, /*sticky_enabled=*/true);
    ASSERT_TRUE(sr_unpinned.relocate);
  }
}

ARCJET_TEST(v18_t07_immovable_fixed_self_never_relocated_away_from_base) {
  std::vector<SlotExtent> s_blocked{
      {1, 0u, 194688u, 10u, false, /*fixed=*/true},
      {2, 194688u, 204800u, 20u, false, /*fixed=*/true},
  };
  const SlotPlacement pl_blocked = plan_slot_placement(kPool819k, s_blocked, 204800u, /*self=*/1);
  ASSERT_TRUE(!pl_blocked.ok);

  std::vector<SlotExtent> s_shiftable{
      {1, 0u, 194688u, 10u, false, /*fixed=*/true},
      {2, 194688u, 204800u, 20u, false, /*fixed=*/false},
  };
  const SlotPlacement pl_shift = plan_slot_placement(kPool819k, s_shiftable, 204800u, /*self=*/1);
  ASSERT_TRUE(pl_shift.ok);
  ASSERT_EQ(pl_shift.base, 0u);
  verify_placement_step_by_step(kPool819k, s_shiftable, pl_shift, 204800u, /*self=*/1);
}

ARCJET_TEST(v18_t07_exact_809088_of_819200_cross_segment_growth_no_double_count_or_eviction) {
  // Case A: Pass 3c `t == s_self` at exact 809,088 / 819,200 rows -> 819,200 / 819,200 (0 evictions).
  {
    std::vector<SlotExtent> s{
        {1, 0u, 194688u, 10u, false, false},       // self: 194,688 -> grows +10,112 to 204,800
        {2, 194688u, 10112u, 20u, false, false},   // Idle X: 10,112 -> evacuates to [809088, 819200)
        {3, 204800u, 204800u, 30u, false, false},  // Idle Y: 204,800 -> stays in Seg 0 after self
        {4, 409600u, 204800u, 40u, false, true},   // Fixed peer: 204,800
        {5, 614400u, 194688u, 50u, false, false},  // Idle Z: 194,688 -> [809088, 819200) free (10,112)
    };
    uint64_t rows_used = 0;
    for (const auto& e : s) rows_used += e.rows;
    ASSERT_EQ(rows_used, uint64_t(809088));

    const SlotPlacement pl = plan_slot_placement(kPool819k, s, 204800u, /*self=*/1);
    ASSERT_TRUE(pl.ok);
    ASSERT_TRUE(pl.evict.empty());
    verify_placement_step_by_step(kPool819k, s, pl, 204800u, /*self=*/1);
  }

  // Case B: 3-step cross-segment swap (`t != s_self`) when `self` outgrows `Seg 0` `[0, 194688)`,
  // parks temporarily in `Seg 1`'s tail, evacuates an idle slot into `Seg 0`, and grows to 204,800!
  {
    std::vector<SlotExtent> s{
        {1, 0u, 130048u, 10u, false, false},       // self in Seg 0 [0, 194688), wants 204,800
        {2, 194688u, 204800u, 20u, false, true},   // Fixed obstacle [194688, 399488)
        {3, 399488u, 140032u, 30u, false, false},  // Idle A in Seg 1
        {4, 539520u, 140032u, 40u, false, false},  // Idle B in Seg 1 -> evacuates to Seg 0!
    };
    const SlotPlacement pl = plan_slot_placement(kPool819k, s, 204800u, /*self=*/1);
    ASSERT_TRUE(pl.ok);
    ASSERT_TRUE(pl.evict.empty());
    verify_placement_step_by_step(kPool819k, s, pl, 204800u, /*self=*/1);
  }

  // Case C: Middle-of-segment `self` shifting down at 809,088 / 819,200 rows -> 819,200 / 819,200
  // while preserving runner_slots.cpp's deploy #6 invariant (`s.base != pl.base` after `pl.moves`,
  // including when a trailing slot shifts down into `self`'s vacated upper range).
  {
    std::vector<SlotExtent> s{
        {10, 10112u, 204800u, 10u, false, false},   // before self (10,112-row hole at [0, 10112))
        {11, 214912u, 194688u, 20u, false, false},  // self: grows +10,112 to 204,800 at pl.base=204800
        {12, 409600u, 204800u, 30u, false, false},  // after self
        {13, 614400u, 204800u, 40u, false, true},   // fixed obstacle at [614400, 819200)
    };
    uint64_t rows_used = 0;
    for (const auto& e : s) rows_used += e.rows;
    ASSERT_EQ(rows_used, uint64_t(809088));

    const SlotPlacement pl = plan_slot_placement(kPool819k, s, 204800u, /*self=*/11);
    ASSERT_TRUE(pl.ok);
    ASSERT_TRUE(pl.evict.empty());
    ASSERT_EQ(pl.base, 204800u);
    verify_placement_step_by_step(kPool819k, s, pl, 204800u, /*self=*/11);
  }

  // Case D: Strictly disjoint 5-slot layout where neither in-place (Step 1) nor best-fit gap (Step 2)
  // can fit `need = 256,000`, forcing `plan_in_segment_with_self` (Pass 3a) to move `s0` DOWN before
  // `self` AND shift `a0` UP after `self` right to 819,200 / 819,200 while preserving `s.base != pl.base`.
  {
    std::vector<SlotExtent> s{
        {20, 102400u, 51200u, 10u, false, false},   // before self -> compacts down to [0, 51200)
        {21, 153600u, 64000u, 20u, false, false},   // self -> grows to 256,000 at [51200, 307200)
        {22, 217600u, 57600u, 30u, false, false},   // after self -> shifts up to [307200, 364800)
        {23, 364800u, 44800u, 40u, false, false},   // after a0 -> stays at [364800, 409600)
        {24, 409600u, 409600u, 50u, false, true},   // fixed obstacle [409600, 819200)
    };
    for (size_t i = 0; i + 1 < s.size(); ++i) {
      ASSERT_TRUE(static_cast<uint64_t>(s[i].base) + s[i].rows <= s[i + 1].base);
    }
    const SlotPlacement pl = plan_slot_placement(kPool819k, s, 256000u, /*self=*/21);
    ASSERT_TRUE(pl.ok);
    ASSERT_TRUE(pl.evict.empty());
    ASSERT_TRUE(pl.moves.size() >= size_t(2));  // s0 down + a0 up (not Step 1 or Step 2!)
    ASSERT_EQ(pl.base, 51200u);
    verify_placement_step_by_step(kPool819k, s, pl, 256000u, /*self=*/21);
  }
}

ARCJET_TEST(v18_t07_reverse_eviction_pruning_preserves_trapped_idle_slot) {
  std::vector<SlotExtent> s{
      {1, 0u, 104832u, /*last_use=*/1u, false, false},
      {2, 104832u, 104832u, /*last_use=*/100u, false, false},
      {3, 209664u, 599424u, /*last_use=*/50u, false, /*fixed=*/true},  // ends at 809,088
      {4, 809088u, 10112u, /*last_use=*/5u, false, false},             // trapped in 10,112-row tail
  };
  const SlotPlacement pl = plan_slot_placement(kPool819k, s, 204800u, -1);
  ASSERT_TRUE(pl.ok);
  ASSERT_EQ(pl.evict.size(), size_t(2));
  for (int eid : pl.evict) ASSERT_TRUE(eid != 4);
  verify_placement_step_by_step(kPool819k, s, pl, 204800u, -1);
}

ARCJET_TEST(v18_t07_slot_pool_809k_to_819k_m16_speculative_headroom_and_adversarial_fuzz) {
  // 1. Direct M=16 speculative verify clamping right at 809,088..819,200 and 204,800 ceilings:
  ASSERT_EQ(clamp_speculative_verify_rows(/*base=*/614400u, /*rows=*/204800u, /*seq_len=*/204790u,
                                          kPool819k, /*requested_m=*/16u),
            10u);
  ASSERT_EQ(clamp_speculative_verify_rows(/*base=*/614400u, /*rows=*/204800u, /*seq_len=*/204799u,
                                          kPool819k, /*requested_m=*/16u),
            1u);
  ASSERT_EQ(clamp_speculative_verify_rows(/*base=*/614400u, /*rows=*/204800u, /*seq_len=*/204800u,
                                          kPool819k, /*requested_m=*/16u),
            0u);
  ASSERT_EQ(clamp_speculative_verify_rows(/*base=*/809088u, /*rows=*/10112u, /*seq_len=*/10104u,
                                          kPool819k, /*requested_m=*/16u),
            8u);

  // 2. 4x200K + 5th slot saturation at 809,088 / 819,200 with M=16 speculative steps:
  {
    SlotPool pool(kPool819k, /*max_slots=*/8u, /*max_slot_rows=*/kContextCap200k,
                  /*spec_lookahead_rows=*/16u);
    auto a0 = pool.admit_new(200000u, 4736u, /*mark_fixed=*/true);  // 204,800
    auto a1 = pool.admit_new(190000u, 4624u, /*mark_fixed=*/true);  // 194,688
    auto a2 = pool.admit_new(200000u, 4736u, /*mark_fixed=*/true);  // 204,800
    auto a3 = pool.admit_new(200000u, 4736u, /*mark_fixed=*/true);  // 204,800
    ASSERT_TRUE(a0.status == SlotPoolStatus::Ok && a1.status == SlotPoolStatus::Ok &&
                a2.status == SlotPoolStatus::Ok && a3.status == SlotPoolStatus::Ok);
    ASSERT_EQ(pool.rows_used(), uint64_t(809088));
    ASSERT_EQ(pool.free_rows(), 10112u);
    ASSERT_TRUE(pool.verify_invariants());

    // While all 4 active slots are fixed, a 5th 64K agent cleanly gets WaitForActiveSlots (never crashes/evicts).
    auto wait_out = pool.admit_new(64000u, 512u, /*mark_fixed=*/true);
    ASSERT_TRUE(wait_out.status == SlotPoolStatus::WaitForActiveSlots);
    ASSERT_EQ(pool.rows_used(), uint64_t(809088));

    // Over-cap prompt (> 204,800) gets ContextOverflow immediately.
    auto ovf_out = pool.admit_new(kContextCap200k + 1u, 16u, /*mark_fixed=*/true);
    ASSERT_TRUE(ovf_out.status == SlotPoolStatus::ContextOverflow);

    // Advance Slot a3 right up to 204,792 and verify M=16 clamps to 8 (zero OOB write past 819,200!).
    ASSERT_TRUE(pool.commit_tokens(a3.slot_id, 4792u, 4792u) == SlotPoolStatus::Ok);
    ASSERT_EQ(pool.allowed_speculative_rows(a3.slot_id, 16u), 8u);
    // Attempting an un-clamped M=16 step when only 8 rows remain returns ContextOverflow without mutating seq_len!
    ASSERT_TRUE(pool.commit_tokens(a3.slot_id, 8u, /*speculative_m_used=*/16u) ==
                SlotPoolStatus::ContextOverflow);
    // Clamped M=8 step commits cleanly right to 204,800 (`base + seq_len == 819,200`).
    ASSERT_TRUE(pool.commit_tokens(a3.slot_id, 8u, /*speculative_m_used=*/8u) ==
                SlotPoolStatus::Ok);
    ASSERT_EQ(pool.allowed_speculative_rows(a3.slot_id, 16u), 0u);

    // Finish a0 & a1 -> now a 5th agent can admit via LRU eviction / compaction cleanly!
    ASSERT_TRUE(pool.finish_turn_and_trim(a0.slot_id));
    ASSERT_TRUE(pool.finish_turn_and_trim(a1.slot_id));
    auto a4 = pool.admit_new(64000u, 1024u, /*mark_fixed=*/true);
    ASSERT_TRUE(a4.status == SlotPoolStatus::Ok);
    ASSERT_TRUE(pool.verify_invariants());
  }

  // 3. 600-step deterministic adversarial fuzz across 8 concurrent slots in 819,200-row pool
  //    with M=16 speculative lookahead, forks, growths, trims, fixed/pinned obstacles, and evictions.
  {
    SlotPool pool(kPool819k, /*max_slots=*/8u, /*max_slot_rows=*/kContextCap200k,
                  /*spec_lookahead_rows=*/16u);
    std::mt19937 rng(0x188607ULL);
    std::vector<int> known_ids;

    for (uint32_t step = 0u; step < 600u; ++step) {
      // Prune stale evicted IDs from our test tracking list (ID-safe lookup via find_slot).
      known_ids.erase(std::remove_if(known_ids.begin(), known_ids.end(),
                                     [&](int id) { return !pool.find_slot(id).has_value(); }),
                      known_ids.end());

      const uint32_t op = rng() % 6u;
      if (op == 0u || known_ids.empty()) {
        // Admit a new 16K..200K slot pushing pool toward 809,088..819,200.
        const uint32_t prompt = 16000u + static_cast<uint32_t>(rng() % 186000u);
        const uint32_t budget = 64u + static_cast<uint32_t>(rng() % 4096u);
        const bool fixed = (rng() % 3u) != 0u;
        const auto res = pool.admit_new(prompt, budget, fixed);
        if (res.status == SlotPoolStatus::Ok) {
          known_ids.push_back(res.slot_id);
        } else {
          ASSERT_TRUE(res.status == SlotPoolStatus::WaitForActiveSlots ||
                      res.status == SlotPoolStatus::ContextOverflow);
        }
      } else if (op == 1u) {
        // Grow an existing idle slot for a follow-up turn.
        const int id = known_ids[rng() % known_ids.size()];
        const auto cur = pool.find_slot(id);
        ASSERT_TRUE(cur.has_value());
        if (!cur->fixed && !cur->pinned) {
          const uint32_t next_prompt = cur->seq_len + 32u + static_cast<uint32_t>(rng() % 8192u);
          const uint32_t budget = 128u + static_cast<uint32_t>(rng() % 2048u);
          const auto res = pool.grow_slot(id, next_prompt, budget, /*mark_fixed=*/(rng() & 1u) != 0u);
          ASSERT_TRUE(res.status == SlotPoolStatus::Ok ||
                      res.status == SlotPoolStatus::WaitForActiveSlots ||
                      res.status == SlotPoolStatus::ContextOverflow);
        }
      } else if (op == 2u) {
        // Fork from an existing slot (pins source during placement!).
        const int src_id = known_ids[rng() % known_ids.size()];
        const auto src = pool.find_slot(src_id);
        ASSERT_TRUE(src.has_value());
        if (src->seq_len >= 128u) {
          const uint32_t reuse = (src->seq_len / 2u / 64u) * 64u;
          const uint32_t total = std::min<uint32_t>(kContextCap200k - 64u, reuse + 512u);
          if (total >= reuse && total > 0u) {
            const auto res = pool.fork_slot(src_id, reuse, total, 512u, /*mark_fixed=*/false);
            if (res.status == SlotPoolStatus::Ok) {
              known_ids.push_back(res.slot_id);
              // Source slot MUST still be resident at its exact original base!
              const auto src_after = pool.find_slot(src_id);
              ASSERT_TRUE(src_after.has_value());
              ASSERT_EQ(src_after->base, src->base);
            }
          }
        }
      } else if (op == 3u) {
        // Speculative M=16 verify & commit step.
        const int id = known_ids[rng() % known_ids.size()];
        const uint32_t allowed = pool.allowed_speculative_rows(id, 16u);
        const auto cur = pool.find_slot(id);
        ASSERT_TRUE(cur.has_value());
        ASSERT_TRUE(static_cast<uint64_t>(cur->base) + cur->seq_len + allowed <= kPool819k);
        ASSERT_TRUE(cur->seq_len + allowed <= cur->rows);
        if (allowed > 0u) {
          const uint32_t accept = 1u + static_cast<uint32_t>(rng() % allowed);
          ASSERT_TRUE(pool.commit_tokens(id, accept, allowed) == SlotPoolStatus::Ok);
        }
      } else if (op == 4u) {
        // Finish turn & trim to idle with bounded headroom.
        const int id = known_ids[rng() % known_ids.size()];
        ASSERT_TRUE(pool.finish_turn_and_trim(id, /*keep_idle_headroom=*/(rng() & 1u) != 0u));
      } else {
        // Toggle fixed / pinned flags to create adversarial obstacle interleavings.
        const int id = known_ids[rng() % known_ids.size()];
        (void)pool.set_fixed(id, (rng() % 3u) == 0u);
        (void)pool.set_pinned(id, (rng() % 5u) == 0u);
      }

      ASSERT_TRUE(pool.verify_invariants());
      ASSERT_TRUE(pool.rows_used() <= kPool819k);
    }
  }
}

// ============================================================================
// Seam 2: Structural Tokens 248058..248069 + <think>/<tool_call> SSE Bursts
// ============================================================================

ARCJET_TEST(v18_t07_qwen4_structural_tokens_248058_248069_and_streaming_detokenizer) {
  const auto tok = BpeTokenizer::create_qwen4_byte_fallback();

  // CODING_STANDARDS.md §4.4: All 6 Qwen4 structural delimiters MUST be `is_added = true, is_special = false`
  // so `StreamingDetokenizer(..., skip_special_tokens=true)` preserves them verbatim, while control
  // tokens 248044..248046 stay `is_special = true` and are stripped.
  const std::pair<const char*, uint32_t> kStructuralTags[] = {
      {"<tool_call>", 248058u},
      {"</tool_call>", 248059u},
      {"<tool_response>", 248066u},
      {"</tool_response>", 248067u},
      {"<think>", 248068u},
      {"</think>", 248069u},
  };
  for (const auto& [tag_str, expected_id] : kStructuralTags) {
    const auto ids = tok.encode(tag_str, /*parse_special=*/true);
    ASSERT_EQ(ids.size(), size_t(1));
    ASSERT_EQ(ids[0], expected_id);
    ASSERT_TRUE(tok.is_added_token(expected_id));
    ASSERT_TRUE(!tok.is_special_token(expected_id));
    ASSERT_EQ(tok.decode({expected_id}, /*skip_special_tokens=*/true), std::string(tag_str));
  }
  for (uint32_t ctrl_id : {Qwen4Config::eos_token_id, Qwen4Config::im_start_token_id,
                           Qwen4Config::im_end_token_id}) {
    ASSERT_TRUE(tok.is_special_token(ctrl_id));
    ASSERT_EQ(tok.decode({ctrl_id}, /*skip_special_tokens=*/true), std::string(""));
  }

  // StreamingDetokenizer across split 4-byte UTF-8 emoji 🚀 (F0 9F 9A 80) + structural tags + control tokens.
  const auto rocket_bytes = tok.encode("\xF0\x9F\x9A\x80", /*parse_special=*/false);
  ASSERT_EQ(rocket_bytes.size(), size_t(4));
  StreamingDetokenizer detok(tok, /*skip_special_tokens=*/true);
  std::string out;
  out += detok.push_token(Qwen4Config::im_start_token_id);  // stripped
  out += detok.push_token(248068u);                         // <think> preserved
  out += detok.push_token(rocket_bytes[0]);                 // buffered
  out += detok.push_token(rocket_bytes[1]);                 // buffered
  ASSERT_EQ(out, std::string("<think>"));
  out += detok.push_token(rocket_bytes[2]);                 // buffered
  out += detok.push_token(rocket_bytes[3]);                 // emits 🚀
  out += detok.push_token(248069u);                         // </think> preserved
  out += detok.push_token(248058u);                         // <tool_call> preserved
  out += detok.push_token(248059u);                         // </tool_call> preserved
  out += detok.push_token(248066u);                         // <tool_response> preserved
  out += detok.push_token(248067u);                         // </tool_response> preserved
  out += detok.push_token(Qwen4Config::im_end_token_id);    // stripped
  out += detok.flush();
  ASSERT_EQ(out,
            std::string("<think>\xF0\x9F\x9A\x80</think><tool_call></tool_call>"
                        "<tool_response></tool_response>"));
}

ARCJET_TEST(v18_t07_sse_speculative_bursts_1_to_16_think_tool_and_mid_burst_stop_filter) {
  const auto tok = BpeTokenizer::create_qwen4_byte_fallback();
  auto engine = std::make_shared<SpeculativeBurstMockEngine>();

  ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.model_id = "Qwen4-35B-A3B";
  cfg.dtype = "mock-v18";
  cfg.context_len = 32768;
  cfg.split_thinking = true;
  cfg.tool_grammar_enabled = true;

  HttpServer srv(cfg, tok, engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();
  ASSERT_TRUE(port > 0u);

  // Build scripted model output containing reasoning + UTF-8 + tricky XML tool call quoting
  // `</function>` and `</tool_call>` as literal text tokens inside `<parameter=new_string>`,
  // matching what `ToolCallGuard` produces in token-tag mode (`248069`, `248058`, `248059` as tags).
  std::vector<uint32_t> reply_ids;
  auto append_lit = [&](std::string_view s) {
    const auto ids = tok.encode(s, /*parse_special=*/false);
    reply_ids.insert(reply_ids.end(), ids.begin(), ids.end());
  };
  append_lit("Verify UTF-8 \xF0\x9F\x9A\x80 & boundary offset.");
  reply_ids.push_back(248069u);  // </think>
  append_lit("Applying minimal patch.\n");
  reply_ids.push_back(248058u);  // <tool_call>
  append_lit(
      "\n<function=Edit>\n"
      "<parameter=file_path>\n"
      "src/models/qwen4_35b_a3b/slot_pool.h\n"
      "</parameter>\n"
      "<parameter=old_string>\n"
      "kSlotSlackRows = 32u;\n"
      "</parameter>\n"
      "<parameter=new_string>\n"
      "const char* note = \"quoted </function> & </tool_call>\";\nkSlotSlackRows = 64u;\n"
      "</parameter>\n"
      "<parameter=replace_all>\n"
      "true\n"
      "</parameter>\n"
      "</function>\n");
  reply_ids.push_back(248059u);  // </tool_call>
  reply_ids.push_back(Qwen4Config::im_end_token_id);

  const std::string oai_req_body = R"({
    "model": "Qwen4-35B-A3B",
    "stream": true,
    "max_tokens": 512,
    "messages": [{"role": "user", "content": "Update kSlotSlackRows to 64u."}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "Edit",
        "parameters": {
          "type": "object",
          "properties": {
            "file_path": {"type": "string"},
            "old_string": {"type": "string"},
            "new_string": {"type": "string"},
            "replace_all": {"type": "boolean"}
          },
          "required": ["file_path", "old_string", "new_string"]
        }
      }
    }]
  })";

  // 1. Test every speculative burst width B in {1, 2, 3, 5, 8, 16} over live OpenAI SSE!
  for (uint32_t burst_m : {1u, 2u, 3u, 5u, 8u, 16u}) {
    engine->configure_script(reply_ids, burst_m);
    const HttpResp resp = local_http_post(port, "/v1/chat/completions", oai_req_body);
    ASSERT_EQ(resp.status, 200);

    std::string acc_reasoning;
    std::string acc_content;
    std::string acc_tool_name;
    std::string acc_tool_args;
    std::string finish_reason;
    bool saw_done = false;

    std::istringstream iss(resp.body);
    std::string line;
    while (std::getline(iss, line)) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (line.rfind("data: ", 0) != 0) continue;
      const std::string payload = line.substr(6);
      if (payload == "[DONE]") {
        saw_done = true;
        break;
      }
      auto parsed = JsonValue::parse(payload);
      ASSERT_TRUE(parsed.ok());
      const auto* choices = parsed.value().find("choices");
      if (!choices || !choices->is_array() || choices->as_array().empty()) continue;
      const auto& c0 = choices->as_array()[0];
      if (const auto* fr = c0.find("finish_reason"); fr && fr->is_string()) {
        finish_reason = fr->as_string();
      }
      const auto* delta = c0.find("delta");
      if (!delta || !delta->is_object()) continue;
      if (const auto* rc = delta->find("reasoning_content"); rc && rc->is_string()) {
        acc_reasoning += rc->as_string();
      }
      if (const auto* ct = delta->find("content"); ct && ct->is_string()) {
        acc_content += ct->as_string();
      }
      if (const auto* tcs = delta->find("tool_calls");
          tcs && tcs->is_array() && !tcs->as_array().empty()) {
        const auto& tc0 = tcs->as_array()[0];
        if (const auto* fn = tc0.find("function"); fn && fn->is_object()) {
          if (const auto* nm = fn->find("name"); nm && nm->is_string()) {
            acc_tool_name += nm->as_string();
          }
          if (const auto* ar = fn->find("arguments"); ar && ar->is_string()) {
            acc_tool_args += ar->as_string();
          }
        }
      }
    }

    ASSERT_TRUE(saw_done);
    ASSERT_EQ(finish_reason, std::string("tool_calls"));
    ASSERT_EQ(acc_reasoning, std::string("Verify UTF-8 \xF0\x9F\x9A\x80 & boundary offset."));
    ASSERT_EQ(acc_content, std::string("Applying minimal patch.\n"));
    ASSERT_TRUE(acc_content.find("<tool_call>") == std::string::npos);
    ASSERT_TRUE(acc_content.find("</think>") == std::string::npos);
    ASSERT_EQ(acc_tool_name, std::string("Edit"));

    auto args_json = JsonValue::parse(acc_tool_args);
    ASSERT_TRUE(args_json.ok());
    ASSERT_EQ(args_json.value().find("file_path")->as_string(),
              std::string("src/models/qwen4_35b_a3b/slot_pool.h"));
    ASSERT_EQ(args_json.value().find("old_string")->as_string(),
              std::string("kSlotSlackRows = 32u;"));
    ASSERT_EQ(args_json.value().find("new_string")->as_string(),
              std::string("const char* note = \"quoted </function> & </tool_call>\";\nkSlotSlackRows = 64u;"));
    ASSERT_TRUE(args_json.value().find("replace_all")->is_bool());
    ASSERT_TRUE(args_json.value().find("replace_all")->as_bool());
  }

  // 2. Multi-token `StopStringFilter` straddling two M=16 speculative bursts + mid-burst stop!
  //    Stop string `"</obs_end>"` splits across burst 1 (`"... </obs"`) and burst 2 (`"_end>LEAK..."`),
  //    with trailing unconsumed burst tokens + a post-stop `<tool_call>`.
  //    Assert: zero bytes of `"</obs_end>"` or `"LEAK"` or post-stop tool calls leak, finish_reason=="stop",
  //    and `on_request_complete()` runs mid-burst to trim the unconsumed tail!
  {
    // Prefix inside thinking + close think + visible `"Result ready: "` (14 bytes) + `"</obs"` in burst 1,
    // then `"_end>LEAKED_TAIL<tool_call>\n<function=Edit>\n</function>\n</tool_call>"` in burst 2!
    const std::string stop_stream =
        "plan</think>Result: </obs_end>LEAKED_TAIL"
        "<tool_call>\n<function=Edit>\n<parameter=file_path>\nbad\n</parameter>\n"
        "<parameter=old_string>\na\n</parameter>\n<parameter=new_string>\nb\n</parameter>\n"
        "</function>\n</tool_call>";
    std::vector<uint32_t> stop_ids = tok.encode(stop_stream, /*parse_special=*/true);
    stop_ids.push_back(Qwen4Config::im_end_token_id);

    // Notice `"plan"` = 4 byte tokens, `</think>` = 1 tag token, `"Result: </obs"` = 13 byte tokens ->
    // 4 + 1 + 11 = 16 tokens in Burst 1 (`"plan"`, `</think>`, `"Result: </o"`), and `"bs_end>LEAKED..."`
    // in Burst 2 (`M = 16`), so `"</obs_end>"` straddles the exact M=16 burst boundary AND leaves
    // unconsumed verified tokens in Burst 2 when `>` triggers stop!
    engine->configure_script(stop_ids, /*burst_size=*/16u);
    const std::string stop_req_body = R"({
      "model": "Qwen4-35B-A3B",
      "stream": true,
      "max_tokens": 256,
      "stop": ["</obs_end>", "<<UNUSED_STOP>>"],
      "messages": [{"role": "user", "content": "Emit result until stop sequence."}]
    })";
    const HttpResp resp = local_http_post(port, "/v1/chat/completions", stop_req_body);
    ASSERT_EQ(resp.status, 200);

    std::string acc_content;
    std::string finish_reason;
    bool any_tool_delta = false;
    std::istringstream iss(resp.body);
    std::string line;
    while (std::getline(iss, line)) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (line.rfind("data: ", 0) != 0) continue;
      const std::string payload = line.substr(6);
      if (payload == "[DONE]") break;
      auto parsed = JsonValue::parse(payload);
      ASSERT_TRUE(parsed.ok());
      const auto& c0 = parsed.value().find("choices")->as_array()[0];
      if (const auto* fr = c0.find("finish_reason"); fr && fr->is_string()) {
        finish_reason = fr->as_string();
      }
      if (const auto* d = c0.find("delta"); d && d->is_object()) {
        if (const auto* ct = d->find("content"); ct && ct->is_string()) {
          acc_content += ct->as_string();
        }
        if (const auto* tcs = d->find("tool_calls"); tcs && tcs->is_array() && !tcs->as_array().empty()) {
          any_tool_delta = true;
        }
      }
    }
    ASSERT_EQ(finish_reason, std::string("stop"));
    ASSERT_EQ(acc_content, std::string("Result: "));
    ASSERT_TRUE(acc_content.find("</obs") == std::string::npos);
    ASSERT_TRUE(acc_content.find("LEAKED") == std::string::npos);
    ASSERT_TRUE(!any_tool_delta);
    ASSERT_TRUE(engine->mid_burst_trims() >= 1u);
  }

  // 3. Truncated / malformed tool call hitting `max_tokens` mid-XML in M=8 bursts terminates cleanly
  //    with `finish_reason == "length"`, zero emitted malformed `tool_calls`, and zero raw tag leak.
  {
    std::vector<uint32_t> trunc_ids;
    auto push_lit = [&](std::string_view s) {
      const auto ids = tok.encode(s, /*parse_special=*/false);
      trunc_ids.insert(trunc_ids.end(), ids.begin(), ids.end());
    };
    push_lit("short");
    trunc_ids.push_back(248069u);  // </think>
    push_lit("Starting call");
    trunc_ids.push_back(248058u);  // <tool_call>
    push_lit("\n<function=Edit>\n<parameter=file_path>\nsrc/x_very_long_unfinished_parameter.cpp");

    engine->configure_script(trunc_ids, /*burst_size=*/8u);
    const std::string trunc_req = R"({
      "model": "Qwen4-35B-A3B",
      "stream": true,
      "max_tokens": 24,
      "messages": [{"role": "user", "content": "Try truncated call."}],
      "tools": [{
        "type": "function",
        "function": {
          "name": "Edit",
          "parameters": {"type": "object", "properties": {"file_path": {"type": "string"}}}
        }
      }]
    })";
    const HttpResp resp = local_http_post(port, "/v1/chat/completions", trunc_req);
    ASSERT_EQ(resp.status, 200);
    std::string trunc_content;
    std::string trunc_finish;
    bool trunc_tool_emitted = false;
    bool trunc_saw_done = false;
    std::istringstream iss(resp.body);
    std::string line;
    while (std::getline(iss, line)) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (line.rfind("data: ", 0) != 0) continue;
      const std::string payload = line.substr(6);
      if (payload == "[DONE]") {
        trunc_saw_done = true;
        break;
      }
      auto parsed = JsonValue::parse(payload);
      ASSERT_TRUE(parsed.ok());
      const auto* choices = parsed.value().find("choices");
      if (!choices || !choices->is_array() || choices->as_array().empty()) continue;
      const auto& c0 = choices->as_array()[0];
      if (const auto* fr = c0.find("finish_reason"); fr && fr->is_string()) {
        trunc_finish = fr->as_string();
      }
      if (const auto* d = c0.find("delta"); d && d->is_object()) {
        if (const auto* ct = d->find("content"); ct && ct->is_string()) {
          trunc_content += ct->as_string();
        }
        if (const auto* tcs = d->find("tool_calls");
            tcs && tcs->is_array() && !tcs->as_array().empty()) {
          trunc_tool_emitted = true;
        }
      }
    }
    ASSERT_TRUE(trunc_saw_done);
    ASSERT_EQ(trunc_finish, std::string("length"));
    ASSERT_TRUE(!trunc_tool_emitted);
    ASSERT_EQ(trunc_content, std::string("Starting call"));
    ASSERT_TRUE(trunc_content.find("<tool_call>") == std::string::npos);
    ASSERT_TRUE(trunc_content.find("</think>") == std::string::npos);
  }

  // 4. Anthropic `/v1/messages` SSE streaming across M=16 bursts:
  //    (a) thinking -> text -> tool_use (`Edit` with quoted `</function> & </tool_call>`)
  //    (b) multi-token `stop_sequences: ["</obs_end>"]` straddling M=16 bursts with mid-burst trim!
  {
    engine->configure_script(reply_ids, /*burst_size=*/16u);
    const std::string anth_req = R"({
      "model": "Qwen4-35B-A3B",
      "stream": true,
      "max_tokens": 512,
      "messages": [{"role": "user", "content": "Update kSlotSlackRows via Anthropic Messages API."}],
      "tools": [{
        "name": "Edit",
        "input_schema": {
          "type": "object",
          "properties": {
            "file_path": {"type": "string"},
            "old_string": {"type": "string"},
            "new_string": {"type": "string"},
            "replace_all": {"type": "boolean"}
          },
          "required": ["file_path", "old_string", "new_string"]
        }
      }]
    })";
    const HttpResp resp = local_http_post(port, "/v1/messages", anth_req, /*anthropic=*/true);
    ASSERT_EQ(resp.status, 200);

    std::string anth_think;
    std::string anth_text;
    std::string anth_tool_name;
    std::string anth_tool_json;
    std::string anth_stop_reason;
    int open_blocks = 0;
    int closed_blocks = 0;
    bool saw_msg_stop = false;

    std::istringstream iss(resp.body);
    std::string line;
    while (std::getline(iss, line)) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (line.rfind("data: ", 0) != 0) continue;
      auto parsed = JsonValue::parse(line.substr(6));
      ASSERT_TRUE(parsed.ok());
      const auto& ev = parsed.value();
      const auto* tp = ev.find("type");
      if (!tp || !tp->is_string()) continue;
      const std::string et = tp->as_string();
      if (et == "content_block_start") {
        ++open_blocks;
        if (const auto* cb = ev.find("content_block"); cb && cb->is_object()) {
          if (const auto* cbt = cb->find("type"); cbt && cbt->is_string() && cbt->as_string() == "tool_use") {
            if (const auto* nm = cb->find("name"); nm && nm->is_string()) {
              anth_tool_name = nm->as_string();
            }
          }
        }
      } else if (et == "content_block_delta") {
        if (const auto* d = ev.find("delta"); d && d->is_object()) {
          const std::string dt = d->find("type") ? d->find("type")->as_string() : "";
          if (dt == "thinking_delta" && d->find("thinking")) {
            anth_think += d->find("thinking")->as_string();
          } else if (dt == "text_delta" && d->find("text")) {
            anth_text += d->find("text")->as_string();
          } else if (dt == "input_json_delta" && d->find("partial_json")) {
            anth_tool_json += d->find("partial_json")->as_string();
          }
        }
      } else if (et == "content_block_stop") {
        ++closed_blocks;
      } else if (et == "message_delta") {
        if (const auto* d = ev.find("delta"); d && d->is_object()) {
          if (const auto* sr = d->find("stop_reason"); sr && sr->is_string()) {
            anth_stop_reason = sr->as_string();
          }
        }
      } else if (et == "message_stop") {
        saw_msg_stop = true;
        break;
      }
    }
    ASSERT_TRUE(saw_msg_stop);
    ASSERT_TRUE(open_blocks >= 3 && open_blocks == closed_blocks);
    ASSERT_EQ(anth_stop_reason, std::string("tool_use"));
    ASSERT_EQ(anth_think, std::string("Verify UTF-8 \xF0\x9F\x9A\x80 & boundary offset."));
    ASSERT_EQ(anth_text, std::string("Applying minimal patch.\n"));
    ASSERT_TRUE(anth_text.find("<tool_call>") == std::string::npos);
    ASSERT_EQ(anth_tool_name, std::string("Edit"));
    auto anth_args = JsonValue::parse(anth_tool_json);
    ASSERT_TRUE(anth_args.ok());
    ASSERT_EQ(anth_args.value().find("new_string")->as_string(),
              std::string("const char* note = \"quoted </function> & </tool_call>\";\nkSlotSlackRows = 64u;"));

    // (b) Anthropic `stop_sequences` straddling M=16 bursts:
    const std::string stop_stream =
        "plan</think>Result: </obs_end>LEAKED_TAIL"
        "<tool_call>\n<function=Edit>\n<parameter=file_path>\nbad\n</parameter>\n"
        "<parameter=old_string>\na\n</parameter>\n<parameter=new_string>\nb\n</parameter>\n"
        "</function>\n</tool_call>";
    std::vector<uint32_t> stop_ids = tok.encode(stop_stream, /*parse_special=*/true);
    stop_ids.push_back(Qwen4Config::im_end_token_id);
    engine->configure_script(stop_ids, /*burst_size=*/16u);
    const std::string anth_stop_req = R"({
      "model": "Qwen4-35B-A3B",
      "stream": true,
      "max_tokens": 256,
      "stop_sequences": ["</obs_end>"],
      "messages": [{"role": "user", "content": "Emit result until Anthropic stop_sequence."}]
    })";
    const HttpResp sresp = local_http_post(port, "/v1/messages", anth_stop_req, /*anthropic=*/true);
    ASSERT_EQ(sresp.status, 200);
    std::string s_text;
    std::string s_reason;
    std::string s_seq;
    bool s_any_tool = false;
    std::istringstream siss(sresp.body);
    while (std::getline(siss, line)) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (line.rfind("data: ", 0) != 0) continue;
      auto parsed = JsonValue::parse(line.substr(6));
      ASSERT_TRUE(parsed.ok());
      const auto& ev = parsed.value();
      const std::string et = ev.find("type") ? ev.find("type")->as_string() : "";
      if (et == "content_block_start") {
        if (const auto* cb = ev.find("content_block"); cb && cb->is_object()) {
          if (cb->find("type") && cb->find("type")->as_string() == "tool_use") s_any_tool = true;
        }
      } else if (et == "content_block_delta") {
        if (const auto* d = ev.find("delta"); d && d->is_object()) {
          if (d->find("type") && d->find("type")->as_string() == "text_delta" && d->find("text")) {
            s_text += d->find("text")->as_string();
          }
        }
      } else if (et == "message_delta") {
        if (const auto* d = ev.find("delta"); d && d->is_object()) {
          if (const auto* sr = d->find("stop_reason"); sr && sr->is_string()) s_reason = sr->as_string();
          if (const auto* sq = d->find("stop_sequence"); sq && sq->is_string()) s_seq = sq->as_string();
        }
      }
    }
    ASSERT_EQ(s_reason, std::string("stop_sequence"));
    ASSERT_EQ(s_seq, std::string("</obs_end>"));
    ASSERT_EQ(s_text, std::string("Result: "));
    ASSERT_TRUE(!s_any_tool);
    ASSERT_TRUE(engine->mid_burst_trims() >= 1u);
  }

  srv.stop();
}

// ============================================================================
// Seam 3: Deterministic Repetition-Loop Detector (RED -> GREEN)
// ============================================================================

ARCJET_TEST(v18_t07_repetition_loop_detector_catches_loops_and_ignores_code_tables) {
  // 1. Genuine <think> reasoning sentence loop (4 consecutive repeats of >= 16-char span):
  const std::string think_loop =
      "First inspect slot_pool.h line 167.\n"
      "Wait, let me re-check the 64-row alignment offset.\n"
      "Wait, let me re-check the 64-row alignment offset.\n"
      "Wait, let me re-check the 64-row alignment offset.\n"
      "Wait, let me re-check the 64-row alignment offset.\n";
  const RepetitionLoopMatch m_think = detect_repetition_loop_text(think_loop);
  ASSERT_TRUE(m_think.has_loop);
  ASSERT_TRUE(m_think.period >= 16u);
  ASSERT_TRUE(m_think.repeat_count >= 4u);

  // 2. Genuine token-ID cycle (>= 4 consecutive repeats of primitive >= 8-token span):
  std::vector<uint32_t> tok_stream = {10u, 20u, 30u};
  const uint32_t cycle8[8] = {501u, 502u, 503u, 504u, 505u, 506u, 507u, 508u};
  for (int r = 0; r < 4; ++r) {
    tok_stream.insert(tok_stream.end(), std::begin(cycle8), std::end(cycle8));
  }
  const RepetitionLoopMatch m_tok =
      detect_repetition_loop_tokens(tok_stream.data(), tok_stream.size());
  ASSERT_TRUE(m_tok.has_loop);
  ASSERT_EQ(m_tok.period, size_t(8));
  ASSERT_EQ(m_tok.repeat_count, size_t(4));

  // 3. Only 3 repeats (< 4 threshold) MUST NOT trigger:
  const std::string three_x =
      "Wait, let me re-check the 64-row alignment offset.\n"
      "Wait, let me re-check the 64-row alignment offset.\n"
      "Wait, let me re-check the 64-row alignment offset.\n";
  ASSERT_TRUE(!detect_repetition_loop_text(three_x).has_loop);

  // 4. Short primitive token period (period 2 repeated 16 times = 32 tokens) MUST NOT false-positive
  //    as an 8-token cycle (e.g. indentation or `0, ` array padding tokens):
  std::vector<uint32_t> pad_toks;
  for (int r = 0; r < 16; ++r) {
    pad_toks.push_back(48u);
    pad_toks.push_back(44u);
  }
  ASSERT_TRUE(!detect_repetition_loop_tokens(pad_toks.data(), pad_toks.size()).has_loop);

  // 5. Valid repetitive C++ hex/zero LUT arrays, Markdown tables, ASCII dividers, and indexed code
  //    MUST have 0 false positives!
  const std::string cpp_lut =
      "static constexpr uint8_t kZeroTable[32] = {\n"
      "    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,\n"
      "    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,\n"
      "    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,\n"
      "    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,\n"
      "};\n";
  ASSERT_TRUE(!detect_repetition_loop_text(cpp_lut).has_loop);

  const std::string md_table =
      "+--------------------+--------------------+\n"
      "| 0.0000             | 0.0000             |\n"
      "| 0.0000             | 0.0000             |\n"
      "| 0.0000             | 0.0000             |\n"
      "| 0.0000             | 0.0000             |\n"
      "+--------------------+--------------------+\n";
  ASSERT_TRUE(!detect_repetition_loop_text(md_table).has_loop);

  const std::string switch_code =
      "switch (slot_id) {\n"
      "  case 0: return slots_[0].base + offset;\n"
      "  case 1: return slots_[1].base + offset;\n"
      "  case 2: return slots_[2].base + offset;\n"
      "  case 3: return slots_[3].base + offset;\n"
      "  case 4: return slots_[4].base + offset;\n"
      "}\n";
  ASSERT_TRUE(!detect_repetition_loop_text(switch_code).has_loop);

  // 6. Multilingual / CJK Qwen4 `<think>` reasoning loops MUST be caught (never ignored as
  //    non-ASCII numeric/table literals!), while UTF-8 box-drawing tables stay false-positive-free!
  const std::string cjk_think_loop =
      "先检查一下槽位池边界。\n"
      "等等，让我重新验证一下64行对齐的偏移量计算。\n"
      "等等，让我重新验证一下64行对齐的偏移量计算。\n"
      "等等，让我重新验证一下64行对齐的偏移量计算。\n"
      "等等，让我重新验证一下64行对齐的偏移量计算。\n";
  ASSERT_TRUE(detect_repetition_loop_text(cjk_think_loop).has_loop);

  const std::string utf8_box_table =
      "┌──────────────────┬──────────────────┐\n"
      "│ 0.0000           │ 0.0000           │\n"
      "│ 0.0000           │ 0.0000           │\n"
      "│ 0.0000           │ 0.0000           │\n"
      "│ 0.0000           │ 0.0000           │\n"
      "└──────────────────┴──────────────────┘\n";
  ASSERT_TRUE(!detect_repetition_loop_text(utf8_box_table).has_loop);
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
