// Ticket 32b: the engine scheduler (who uses the engine next when several requests are in flight).
#include "engine_scheduler.h"
#include "test_harness.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

using arcjet::server::EngineScheduler;
using Work = EngineScheduler::Work;
using namespace std::chrono_literals;

namespace {

EngineScheduler::Config cfg(uint32_t slice_ms = 30u) {
  EngineScheduler::Config c;
  c.max_active = 4u;
  c.prefill_share = 0.5;
  c.short_prompt_tokens = 2048u;
  c.decode_slice_ms = slice_ms;
  c.aging_skips = 2u;
  return c;
}

uint64_t admit(EngineScheduler& s) {
  s.enter_gate();
  if (!s.wait_for_capacity(nullptr, 5ms)) return 0u;
  return s.enter();
}

void wait_until(const std::function<bool()>& f) {
  for (int i = 0; i < 2000 && !f(); ++i) std::this_thread::sleep_for(1ms);
}

// A request thread that waits for the turn with work `w` and records when it got it.
struct Waiter {
  std::thread t;
  std::atomic<bool> got{false};
  void start(EngineScheduler& s, uint64_t id, Work w, uint32_t remaining) {
    t = std::thread([&s, id, w, remaining, this] {
      if (s.acquire(id, w, remaining, nullptr, 5ms)) got = true;
    });
  }
  void join() {
    if (t.joinable()) t.join();
  }
};

}  // namespace

ARCJET_TEST(t32b_single_request_never_yields) {
  EngineScheduler s(cfg(1u));
  const uint64_t a = admit(s);
  ASSERT_TRUE(a != 0u);
  ASSERT_TRUE(s.acquire(a, Work::Admit, 0u, nullptr, 5ms));
  s.note(a, Work::Prefill, 200000u);
  for (int i = 0; i < 5; ++i) {
    std::this_thread::sleep_for(2ms);  // past the 1 ms slice: nobody waits, so no reason to yield
    ASSERT_TRUE(!s.should_yield(a));
  }
  s.note(a, Work::Decode, 0u);
  std::this_thread::sleep_for(3ms);
  ASSERT_TRUE(!s.should_yield(a));
  s.release(a);
  s.leave(a);
  const auto st = s.stats();
  ASSERT_EQ(st.active, 0u);
  ASSERT_EQ(st.yields, uint64_t(0));
  ASSERT_EQ(st.switches, uint64_t(0));
  // A second request after the first left is not an interleave either.
  const uint64_t b = admit(s);
  ASSERT_TRUE(s.acquire(b, Work::Admit, 0u, nullptr, 5ms));
  s.release(b);
  s.leave(b);
  ASSERT_EQ(s.stats().switches, uint64_t(0));
  ASSERT_EQ(s.stats().turns, st.turns + 1u);
}

ARCJET_TEST(t32b_short_prompt_runs_between_chunks_of_a_long_read) {
  EngineScheduler s(cfg());
  const uint64_t a = admit(s);
  ASSERT_TRUE(s.acquire(a, Work::Prefill, 120000u, nullptr, 5ms));
  const uint64_t b = admit(s);
  Waiter wb;
  wb.start(s, b, Work::Admit, 0u);
  wait_until([&] { return s.stats().waiting_turn == 1u; });
  ASSERT_TRUE(s.should_yield(a));  // admission first
  s.release(a);
  wait_until([&] { return wb.got.load(); });
  wb.join();
  ASSERT_EQ(s.holder(), b);
  // B's prompt is short: it keeps the engine through its prefill and its first decode steps even
  // though the long read waits (A waits as a long prefill).
  Waiter wa;
  wa.start(s, a, Work::Prefill, 118976u);
  wait_until([&] { return s.stats().waiting_turn == 1u; });
  s.note(b, Work::Prefill, 1500u);
  ASSERT_TRUE(!s.should_yield(b));
  s.note(b, Work::Decode, 0u);
  ASSERT_TRUE(!s.should_yield(b));  // first decode step right after the prefill (no debt yet)
  // B decodes for a while; then the long read is owed its share and B yields.
  std::this_thread::sleep_for(40ms);
  ASSERT_TRUE(s.should_yield(b));
  s.release(b);
  wait_until([&] { return wa.got.load(); });
  wa.join();
  ASSERT_EQ(s.holder(), a);
  s.release(a);
  s.leave(a);
  s.leave(b);
}

ARCJET_TEST(t32b_decoders_round_robin_with_a_slice) {
  EngineScheduler s(cfg(30u));
  const uint64_t a = admit(s);
  const uint64_t b = admit(s);
  ASSERT_TRUE(s.acquire(a, Work::Decode, 0u, nullptr, 5ms));
  Waiter wb;
  wb.start(s, b, Work::Decode, 0u);
  wait_until([&] { return s.stats().waiting_turn == 1u; });
  ASSERT_TRUE(!s.should_yield(a));  // inside its slice
  std::this_thread::sleep_for(40ms);
  ASSERT_TRUE(s.should_yield(a));   // slice used up, B waits
  s.release(a);
  wait_until([&] { return wb.got.load(); });
  wb.join();
  ASSERT_EQ(s.holder(), b);
  // A comes back to the queue; B keeps its own slice first.
  Waiter wa;
  wa.start(s, a, Work::Decode, 0u);
  wait_until([&] { return s.stats().waiting_turn == 1u; });
  ASSERT_TRUE(!s.should_yield(b));
  std::this_thread::sleep_for(40ms);
  ASSERT_TRUE(s.should_yield(b));
  s.release(b);
  wait_until([&] { return wa.got.load(); });
  wa.join();
  ASSERT_EQ(s.holder(), a);
  s.release(a);
  s.leave(a);
  s.leave(b);
  ASSERT_TRUE(s.stats().switches >= 2u);
}

ARCJET_TEST(t32b_long_reads_share_with_decoding_and_shortest_first_with_aging) {
  EngineScheduler s(cfg(5u));
  const uint64_t big = admit(s);
  const uint64_t mid = admit(s);
  const uint64_t small = admit(s);
  ASSERT_TRUE(s.acquire(big, Work::Prefill, 100000u, nullptr, 5ms));
  Waiter wm, ws;
  wm.start(s, mid, Work::Prefill, 30000u);
  ws.start(s, small, Work::Prefill, 9000u);
  wait_until([&] { return s.stats().waiting_turn == 2u; });
  ASSERT_TRUE(s.should_yield(big));  // shortest remaining first
  s.release(big);
  wait_until([&] { return ws.got.load(); });
  ws.join();
  ASSERT_EQ(s.holder(), small);
  // Big and mid wait; small keeps being shorter, but big (passed over twice) must get a turn.
  Waiter wb;
  wb.start(s, big, Work::Prefill, 99000u);
  wait_until([&] { return s.stats().waiting_turn == 2u; });
  s.note(small, Work::Prefill, 8000u);
  ASSERT_TRUE(!s.should_yield(small));  // smallest remaining keeps going (big and mid passed over)
  s.release(small);
  wait_until([&] { return wm.got.load(); });
  wm.join();
  ASSERT_EQ(s.holder(), mid);  // passed over twice (small's grant + small's kept chunk): aged first
  Waiter ws2;
  ws2.start(s, small, Work::Prefill, 7000u);
  wait_until([&] { return s.stats().waiting_turn == 2u; });
  ASSERT_TRUE(s.should_yield(mid));  // big has now been passed over twice: aging, although small is shorter
  s.release(mid);
  wait_until([&] { return wb.got.load(); });
  wb.join();
  ASSERT_EQ(s.holder(), big);
  Waiter wm2;
  wm2.start(s, mid, Work::Prefill, 29000u);
  wait_until([&] { return s.stats().waiting_turn == 2u; });
  ASSERT_TRUE(s.should_yield(big));  // small is shortest again
  s.release(big);
  wait_until([&] { return ws2.got.load(); });
  ws2.join();
  ASSERT_EQ(s.holder(), small);
  s.release(small);
  wait_until([&] { return wm2.got.load(); });
  wm2.join();
  s.release(mid);
  s.leave(big);
  s.leave(mid);
  s.leave(small);
}

// Review fix: the real handler loop never releases the turn while `should_yield` says no, so the
// prefill holding the turn chunk after chunk must still age the long read that waits (spec: a long
// read keeps at least a third of the prefill turns, even against a stream of shorter prompts).
ARCJET_TEST(t32b_long_read_ages_while_a_shorter_prefill_keeps_the_turn) {
  EngineScheduler s(cfg());
  const uint64_t mid = admit(s);
  const uint64_t big = admit(s);
  ASSERT_TRUE(s.acquire(mid, Work::Prefill, 20000u, nullptr, 5ms));
  Waiter wb;
  wb.start(s, big, Work::Prefill, 120000u);
  wait_until([&] { return s.stats().waiting_turn == 1u; });
  // Chunk loop of the holder, exactly as EngineSeq::prefill: note, then should_yield between chunks.
  uint32_t left = 20000u;
  int chunks_before_yield = 0;
  bool yielded = false;
  for (int i = 0; i < 10; ++i) {
    s.note(mid, Work::Prefill, left);
    if (s.should_yield(mid)) {
      yielded = true;
      break;
    }
    ++chunks_before_yield;
    left -= 1024u;
  }
  ASSERT_TRUE(yielded);
  ASSERT_EQ(chunks_before_yield, 2);  // aging_skips = 2: the long read runs on the third chunk
  s.release(mid);
  wait_until([&] { return wb.got.load(); });
  wb.join();
  ASSERT_EQ(s.holder(), big);
  // The long read got its chunk; the shorter one is first again on the next boundary.
  Waiter wm;
  wm.start(s, mid, Work::Prefill, left);
  wait_until([&] { return s.stats().waiting_turn == 1u; });
  s.note(big, Work::Prefill, 118976u);
  ASSERT_TRUE(s.should_yield(big));
  s.release(big);
  wait_until([&] { return wm.got.load(); });
  wm.join();
  ASSERT_EQ(s.holder(), mid);
  s.release(mid);
  s.leave(big);
  s.leave(mid);
}

ARCJET_TEST(t32b_exclusive_drains_and_later_requests_queue_behind_it) {
  EngineScheduler s(cfg());
  const uint64_t a = admit(s);
  ASSERT_TRUE(s.acquire(a, Work::Decode, 0u, nullptr, 5ms));
  std::atomic<int> order{0};
  std::atomic<int> excl_at{-1}, late_at{-1};
  std::thread ex([&] {
    std::lock_guard<EngineScheduler> lk(s);  // a model swap
    excl_at = order++;
  });
  wait_until([&] { return s.stats().queued >= 1u; });
  std::thread late([&] {
    const uint64_t c = admit(s);
    late_at = order++;
    s.leave(c);
  });
  std::this_thread::sleep_for(20ms);
  ASSERT_EQ(excl_at.load(), -1);  // A still in flight: the swap waits (drain)
  ASSERT_EQ(late_at.load(), -1);  // and the later request queues behind the swap
  ASSERT_TRUE(!s.try_lock());     // idle work never runs while anything is in flight or queued
  s.release(a);
  s.leave(a);
  ex.join();
  late.join();
  ASSERT_EQ(excl_at.load(), 0);
  ASSERT_EQ(late_at.load(), 1);
  ASSERT_TRUE(s.try_lock());
  s.unlock();
}

ARCJET_TEST(t32b_max_active_and_giving_up_while_waiting) {
  EngineScheduler::Config c = cfg();
  c.max_active = 2u;
  EngineScheduler s(c);
  const uint64_t a = admit(s);
  const uint64_t b = admit(s);
  std::atomic<bool> gave_up{false};
  std::thread t([&] {
    s.enter_gate();
    int ticks = 0;
    if (!s.wait_for_capacity([&] { return ++ticks < 3; }, 2ms)) {
      gave_up = true;
      s.leave_gate();
      return;
    }
    s.leave(s.enter());
  });
  t.join();
  ASSERT_TRUE(gave_up.load());  // the client went away while it waited for a place
  // A waiter for the turn can give up too, and the turn is still handed on correctly.
  ASSERT_TRUE(s.acquire(a, Work::Decode, 0u, nullptr, 5ms));
  int ticks = 0;
  ASSERT_TRUE(!s.acquire(b, Work::Decode, 0u, [&] { return ++ticks < 2; }, 2ms));
  s.release(a);
  ASSERT_TRUE(s.acquire(b, Work::Decode, 0u, nullptr, 5ms));
  s.release(b);
  s.leave(a);
  s.leave(b);
  // Capacity freed: the next request gets in at once.
  const uint64_t d = admit(s);
  ASSERT_TRUE(d != 0u);
  s.leave(d);
}

ARCJET_TEST(t32b_turn_is_exclusive_under_contention) {
  EngineScheduler s(cfg(1u));
  std::vector<uint64_t> ids;
  for (int i = 0; i < 4; ++i) ids.push_back(admit(s));
  std::atomic<int> inside{0};
  std::atomic<int> overlap{0};
  std::vector<std::thread> ts;
  for (int i = 0; i < 4; ++i) {
    ts.emplace_back([&, i] {
      const uint64_t id = ids[static_cast<size_t>(i)];
      ASSERT_TRUE(s.acquire(id, i % 2 ? Work::Decode : Work::Prefill, i % 2 ? 0u : 50000u, nullptr, 2ms));
      for (int step = 0; step < 200; ++step) {
        if (inside.fetch_add(1) != 0) ++overlap;
        std::this_thread::sleep_for(std::chrono::microseconds(200));
        inside.fetch_sub(1);
        if (s.should_yield(id)) {
          s.release(id);
          ASSERT_TRUE(s.acquire(id, i % 2 ? Work::Decode : Work::Prefill, i % 2 ? 0u : 50000u, nullptr, 2ms));
        }
      }
      s.release(id);
      s.leave(id);
    });
  }
  for (auto& t : ts) t.join();
  ASSERT_EQ(overlap.load(), 0);
  const auto st = s.stats();
  ASSERT_EQ(st.active, 0u);
  ASSERT_TRUE(st.switches > 4u);  // everyone progressed in turns
}

// ---- Ticket 32d: BatchDecodePolicy + EngineScheduler batched decode rendezvous ----

ARCJET_TEST(t32d_policy_switches_on_measured_rates_and_respects_copy_fairness) {
  using Policy = arcjet::server::BatchDecodePolicy;
  Policy::Config pcfg;
  pcfg.probe_interval = 4u;
  pcfg.max_consecutive_copy = 1u;
  Policy p(pcfg);

  // M=1 never batches.
  ASSERT_EQ(static_cast<int>(p.choose(1u, 0.0)), static_cast<int>(Policy::Mode::Solo));
  // Unmeasured M=2 probes Batched first.
  ASSERT_EQ(static_cast<int>(p.choose(2u, 0.0)), static_cast<int>(Policy::Mode::Batched));

  // Measure solo MTP burst: 1 GPU verify step (75 ms) + 2 buffered 0.05 ms tokens = 3 tok / 75.1 ms (~40 tok/s)
  // vs slower solo (1 tok / 35.7 ms x 4 = 28 tok/s) and M=2 batch at 34 tok/s (2 tok / 58.8 ms).
  for (int i = 0; i < 4; ++i) p.observe_solo(1u, 35.7, 1u);
  ASSERT_TRUE(p.stats().solo_tok_s > 27.0 && p.stats().solo_tok_s < 29.0);
  p.observe_batch(2u, 58.8);
  ASSERT_EQ(static_cast<int>(p.choose(2u, 0.0)), static_cast<int>(Policy::Mode::Batched));

  // Copy-block hot sequence at 80 tok/s (0.080 tok/ms) beats 34 tok/s batch -> SoloCopy.
  ASSERT_EQ(static_cast<int>(p.choose(2u, 0.080)), static_cast<int>(Policy::Mode::SoloCopy));
  p.observe_solo_copy(16u, 200.0);
  // Fairness bound: after 1 SoloCopy, must run Batched before another SoloCopy.
  ASSERT_EQ(static_cast<int>(p.choose(2u, 0.080)), static_cast<int>(Policy::Mode::Batched));
  p.observe_batch(2u, 58.8);
  ASSERT_EQ(static_cast<int>(p.choose(2u, 0.080)), static_cast<int>(Policy::Mode::SoloCopy));

  // If M=2 batch slows down below solo (e.g. 22 tok/s < 28 tok/s), switch to Solo.
  for (int i = 0; i < 8; ++i) p.observe_batch(2u, 90.0);
  ASSERT_EQ(static_cast<int>(p.choose(2u, 0.0)), static_cast<int>(Policy::Mode::Solo));

  // After `probe_interval` solo steps while M=2, re-probe Batched.
  for (uint32_t i = 0; i < pcfg.probe_interval; ++i) p.observe_solo(1u, 35.7, 2u);
  ASSERT_EQ(static_cast<int>(p.choose(2u, 0.0)), static_cast<int>(Policy::Mode::Batched));

  // Disabled policy always chooses Solo.
  p.set_enabled(false);
  ASSERT_EQ(static_cast<int>(p.choose(4u, 0.0)), static_cast<int>(Policy::Mode::Solo));
}

ARCJET_TEST(t32d_scheduler_single_decoder_never_batches) {
  auto c = cfg(20u);
  c.max_batch = 4u;
  c.batch_enabled = true;
  EngineScheduler s(c);
  const uint64_t a = admit(s);
  ASSERT_TRUE(s.acquire(a, Work::Decode, 0u, nullptr, 5ms));
  arcjet::GenerationRequest req;
  for (int i = 0; i < 10; ++i) {
    auto g = s.decode_step_acquire(a, &req, 0.0, nullptr, 5ms);
    ASSERT_EQ(static_cast<int>(g.role), static_cast<int>(EngineScheduler::DecodeRole::Solo));
    ASSERT_TRUE(g.holding_turn);
    s.observe_solo_decode(1u, 35.0, false, g.contended_decoders);
  }
  s.release(a);
  s.leave(a);
  const auto st = s.stats();
  ASSERT_EQ(st.batched_steps, uint64_t(0));
  ASSERT_EQ(st.solo_steps, uint64_t(10));
}

ARCJET_TEST(t32d_scheduler_batched_rendezvous_3_decoders) {
  auto c = cfg(20u);
  c.max_batch = 4u;
  c.batch_enabled = true;
  c.batch_coalesce_ms = 20u;
  EngineScheduler s(c);
  const uint64_t ids[3] = {admit(s), admit(s), admit(s)};
  std::atomic<int> total_tokens{0};
  std::vector<std::thread> ts;
  for (int k = 0; k < 3; ++k) {
    ts.emplace_back([&, k] {
      const uint64_t id = ids[k];
      arcjet::GenerationRequest req;
      for (int step = 0; step < 12; ++step) {
        auto g = s.decode_step_acquire(id, &req, 0.0, nullptr, 5ms);
        ASSERT_TRUE(g.role != EngineScheduler::DecodeRole::Cancelled);
        if (g.role == EngineScheduler::DecodeRole::BatchLeader) {
          const uint32_t M = static_cast<uint32_t>(g.batch_items.size());
          std::vector<arcjet::InferenceEngine::BatchDecodeResult> res(M);
          std::vector<double> rates(M, 0.0);
          std::this_thread::sleep_for(2ms);
          for (uint32_t i = 0; i < M; ++i) {
            res[i].token = arcjet::Result<uint32_t>::Ok(static_cast<uint32_t>(g.batch_items[i].seq_id * 100u + step));
            res[i].ran_gpu_batch = (M >= 2u);
          }
          s.finish_batch(id, g.batch_items.data(), res.data(), rates.data(), M, 50.0);
          ++total_tokens;
        } else if (g.role == EngineScheduler::DecodeRole::BatchFollower) {
          ASSERT_TRUE(g.follower_result.ok());
          ASSERT_EQ(g.follower_result.value() / 100u, static_cast<uint32_t>(id));
          ++total_tokens;
        } else {
          std::this_thread::sleep_for(2ms);
          s.observe_solo_decode(1u, 35.0, false, g.contended_decoders);
          ++total_tokens;
        }
      }
      s.release(id);
      s.leave(id);
    });
  }
  for (auto& t : ts) t.join();
  ASSERT_EQ(total_tokens.load(), 36);
  const auto st = s.stats();
  ASSERT_EQ(st.active, 0u);
  ASSERT_TRUE(st.batched_steps >= 6u);
  ASSERT_TRUE(st.avg_batch_size >= 2.0);
}

ARCJET_TEST(t33_policy_reset_ema_clears_measured_rates_and_reprobes) {
  using Policy = arcjet::server::BatchDecodePolicy;
  Policy::Config pcfg;
  pcfg.probe_interval = 48u;
  Policy p(pcfg);

  // Measure solo ~40 tok/s and batch M=2 ~20 tok/s so policy selects Solo.
  for (int i = 0; i < 6; ++i) p.observe_solo(1u, 25.0, 1u);
  for (int i = 0; i < 4; ++i) p.observe_batch(2u, 100.0);
  ASSERT_TRUE(p.stats().solo_tok_s > 30.0);
  ASSERT_TRUE(p.stats().batch_tok_s[2] > 0.0);
  ASSERT_EQ(static_cast<int>(p.choose(2u, 0.0)), static_cast<int>(Policy::Mode::Solo));

  // Resetting EMAs clears measured rates and forces re-probing Batched, while keeping cumulative counts.
  p.reset_ema();
  const auto ps = p.stats();
  ASSERT_EQ(ps.solo_tok_s, 0.0);
  ASSERT_EQ(ps.batch_tok_s[2], 0.0);
  ASSERT_EQ(ps.batch_tok_s[3], 0.0);
  ASSERT_EQ(ps.batch_tok_s[4], 0.0);
  ASSERT_EQ(ps.solo_steps, uint64_t(6));
  ASSERT_EQ(ps.batched_steps, uint64_t(4));
  ASSERT_EQ(static_cast<int>(p.choose(2u, 0.0)), static_cast<int>(Policy::Mode::Batched));

  // Verify EngineScheduler::reset_policy() resets scheduler policy EMAs under lock.
  auto c = cfg(20u);
  c.max_batch = 4u;
  c.batch_enabled = true;
  EngineScheduler s(c);
  for (int i = 0; i < 6; ++i) s.observe_solo_decode(1u, 25.0, false, 1u);
  const auto st_before = s.stats();
  ASSERT_TRUE(st_before.policy_solo_tok_s > 0.0);
  s.reset_policy();
  const auto st_after = s.stats();
  ASSERT_EQ(st_after.policy_solo_tok_s, 0.0);
  ASSERT_EQ(st_after.policy_batch_tok_s[2], 0.0);
  ASSERT_EQ(st_after.solo_steps, uint64_t(6));
}

ARCJET_TEST(t33_scheduler_rapid_cancel_batched_stress) {
  auto c = cfg(5u);
  c.max_active = 4u;
  c.max_batch = 4u;
  c.batch_enabled = true;
  c.batch_coalesce_ms = 2u;
  EngineScheduler s(c);

  std::atomic<int> inside{0};
  std::atomic<int> overlap{0};
  std::atomic<bool> stop_poll{false};
  std::atomic<uint64_t> completed{0};
  std::atomic<uint64_t> cancelled{0};
  std::atomic<uint64_t> worker_failures{0};

  // Concurrent /health-equivalent stats/config poller.
  std::thread poller([&] {
    while (!stop_poll.load(std::memory_order_acquire)) {
      const auto st = s.stats();
      const auto sc = s.config();
      if (st.active > sc.max_active) ++worker_failures;
      std::this_thread::sleep_for(1ms);
    }
  });

  std::vector<std::thread> workers;
  for (int w = 0; w < 4; ++w) {
    workers.emplace_back([&, w] {
      std::mt19937 rng(static_cast<uint32_t>(3300 + w));
      for (int req_i = 0; req_i < 40; ++req_i) {
        const bool cancel_admit = (rng() % 20u) == 0u;
        const bool cancel_prefill = !cancel_admit && ((rng() % 15u) == 0u);
        const bool cancel_decode = !cancel_admit && !cancel_prefill && ((rng() % 7u) == 0u);

        s.enter_gate();
        if (cancel_admit) {
          std::atomic<int> ticks{0};
          const bool ok = s.wait_for_capacity([&] { return ++ticks < 1; }, 1ms);
          if (!ok) {
            s.leave_gate();
            ++cancelled;
            continue;
          }
        } else {
          if (!s.wait_for_capacity(nullptr, 2ms)) ++worker_failures;
        }
        const uint64_t id = s.enter();
        if (id == 0u) ++worker_failures;

        auto release_and_leave = [&] {
          s.acquire(id, Work::Finish, 0u, nullptr, 1ms);
          if (inside.fetch_add(1) != 0) ++overlap;
          inside.fetch_sub(1);
          s.release(id);
          s.leave(id);
        };

        // Prefill phase (1-4 chunks).
        uint32_t rem = 512u * (1u + (rng() % 4u));
        bool alive = true;
        if (!s.acquire(id, Work::Admit, 0u,
                       [&] { return !cancel_prefill; }, 1ms)) {
          alive = false;
        }
        while (alive && rem > 0u) {
          if (inside.fetch_add(1) != 0) ++overlap;
          std::this_thread::sleep_for(std::chrono::microseconds(150));
          inside.fetch_sub(1);
          rem = (rem > 512u) ? (rem - 512u) : 0u;
          s.note(id, Work::Prefill, rem);
          if (cancel_prefill && (rng() % 2u == 0u)) {
            alive = false;
            break;
          }
          if (rem > 0u && s.should_yield(id)) {
            s.release(id);
            if (!s.acquire(id, Work::Prefill, rem,
                           [&] { return !cancel_prefill; }, 1ms)) {
              alive = false;
            }
          }
        }
        if (!alive) {
          release_and_leave();
          ++cancelled;
          continue;
        }
        s.note(id, Work::Decode, 0u);

        // Decode phase (4-12 steps, some BatchLeader, some BatchFollower, some Solo, some cancelled).
        arcjet::GenerationRequest gen_req;
        const int steps = 4 + static_cast<int>(rng() % 9u);
        int cancel_at = cancel_decode ? static_cast<int>(rng() % static_cast<uint32_t>(steps)) : -1;
        bool aborted = false;
        for (int step = 0; step < steps; ++step) {
          std::atomic<int> dticks{0};
          auto tick = [&] {
            if (cancel_at >= 0 && step >= cancel_at && ++dticks >= 1) return false;
            return true;
          };
          auto g = s.decode_step_acquire(id, &gen_req, 0.0, tick, 1ms);
          if (g.role == EngineScheduler::DecodeRole::Cancelled) {
            aborted = true;
            break;
          }
          if (g.role == EngineScheduler::DecodeRole::BatchLeader) {
            const uint32_t M = static_cast<uint32_t>(g.batch_items.size());
            if (inside.fetch_add(1) != 0) ++overlap;
            std::this_thread::sleep_for(std::chrono::microseconds(250));
            std::vector<arcjet::InferenceEngine::BatchDecodeResult> res(M);
            std::vector<double> rates(M, 0.0);
            for (uint32_t i = 0; i < M; ++i) {
              if (g.batch_items[i].req == nullptr) ++worker_failures;
              res[i].token = arcjet::Result<uint32_t>::Ok(100u + static_cast<uint32_t>(step));
              res[i].ran_gpu_batch = (M >= 2u);
            }
            inside.fetch_sub(1);
            s.finish_batch(id, g.batch_items.data(), res.data(), rates.data(), M, 30.0);
          } else if (g.role == EngineScheduler::DecodeRole::BatchFollower) {
            if (!g.follower_result.ok()) ++worker_failures;
          } else {
            if (inside.fetch_add(1) != 0) ++overlap;
            std::this_thread::sleep_for(std::chrono::microseconds(200));
            inside.fetch_sub(1);
            s.observe_solo_decode(1u, 25.0, false, g.contended_decoders);
          }
          if (cancel_at >= 0 && step >= cancel_at) {
            aborted = true;
            break;
          }
        }
        release_and_leave();
        if (aborted) {
          ++cancelled;
        } else {
          ++completed;
        }
      }
    });
  }
  for (auto& w : workers) w.join();
  stop_poll.store(true, std::memory_order_release);
  poller.join();

  ASSERT_EQ(worker_failures.load(), uint64_t(0));
  ASSERT_EQ(overlap.load(), 0);
  ASSERT_EQ(completed.load() + cancelled.load(), uint64_t(160));
  ASSERT_TRUE(cancelled.load() >= 10u);
  const auto st = s.stats();
  ASSERT_EQ(st.active, 0u);
  ASSERT_EQ(st.waiting_turn, 0u);
  ASSERT_EQ(st.queued, 0u);
  ASSERT_EQ(s.holder(), uint64_t(0));
}

ARCJET_TEST(t45b_scheduler_finish_batch_aggregates_emitted_tokens_and_skips_zero_ms_drain) {
  auto c = cfg(20u);
  c.max_batch = 4u;
  c.batch_enabled = true;
  c.batch_coalesce_ms = 20u;
  EngineScheduler s(c);

  // Establish solo baseline at 36.0 tok/s.
  s.observe_solo_decode(3u, 83.333333, false, 1u);
  s.observe_solo_decode(3u, 83.333333, false, 1u);
  ASSERT_TRUE(s.stats().policy_solo_tok_s > 35.8 && s.stats().policy_solo_tok_s < 36.2);

  const uint64_t a = admit(s);
  const uint64_t b = admit(s);
  ASSERT_TRUE(s.acquire(a, Work::Decode, 0u, nullptr, 5ms));
  s.release(a);
  ASSERT_TRUE(s.acquire(b, Work::Decode, 0u, nullptr, 5ms));
  s.release(b);
  arcjet::GenerationRequest req_a, req_b;

  auto run_round = [&](uint32_t emit_0, uint32_t emit_1, bool gpu_batch, double wall_ms,
                       bool* out_was_batched) {
    std::atomic<bool> leader_ran{false};
    std::thread tb([&] {
      auto gb = s.decode_step_acquire(b, &req_b, 0.0, nullptr, 5ms);
      if (gb.role == EngineScheduler::DecodeRole::BatchLeader) {
        leader_ran = true;
        const uint32_t M = static_cast<uint32_t>(gb.batch_items.size());
        std::vector<arcjet::InferenceEngine::BatchDecodeResult> res(M);
        std::vector<double> rates(M, 0.0);
        for (uint32_t i = 0u; i < M; ++i) {
          res[i].token = arcjet::Result<uint32_t>::Ok(200u + i);
          res[i].ran_gpu_batch = gpu_batch;
          res[i].emitted_tokens = (i == 0u) ? emit_0 : emit_1;
        }
        s.finish_batch(b, gb.batch_items.data(), res.data(), rates.data(), M, wall_ms);
      } else if (gb.role != EngineScheduler::DecodeRole::BatchFollower) {
        s.release(b);
      }
    });
    auto ga = s.decode_step_acquire(a, &req_a, 0.0, nullptr, 5ms);
    if (ga.role == EngineScheduler::DecodeRole::BatchLeader) {
      leader_ran = true;
      const uint32_t M = static_cast<uint32_t>(ga.batch_items.size());
      std::vector<arcjet::InferenceEngine::BatchDecodeResult> res(M);
      std::vector<double> rates(M, 0.0);
      for (uint32_t i = 0u; i < M; ++i) {
        res[i].token = arcjet::Result<uint32_t>::Ok(100u + i);
        res[i].ran_gpu_batch = gpu_batch;
        res[i].emitted_tokens = (i == 0u) ? emit_0 : emit_1;
      }
      s.finish_batch(a, ga.batch_items.data(), res.data(), rates.data(), M, wall_ms);
    } else if (ga.role != EngineScheduler::DecodeRole::BatchFollower) {
      s.release(a);
    }
    tb.join();
    *out_was_batched = leader_ran.load();
  };

  // Round 1: GPU batched speculative verify emits 3 + 2 = 5 tokens in 85 ms (58.82 tok/s).
  bool was_batched = false;
  run_round(3u, 2u, /*gpu_batch=*/true, 85.0, &was_batched);
  ASSERT_TRUE(was_batched);
  const auto st1 = s.stats();
  ASSERT_TRUE(st1.policy_batch_tok_s[2] > 58.7 && st1.policy_batch_tok_s[2] < 59.0);
  ASSERT_EQ(st1.batched_steps, uint64_t(1));
  ASSERT_EQ(st1.batched_tokens, uint64_t(5));
  ASSERT_EQ(st1.avg_batch_size, 2.0);

  // Round 2: 0.02 ms host drain of buffered pending_mtp_tokens (ran_gpu_batch=false, emitted_tokens=0)
  // must NOT inflate policy_solo_tok_s or knock the scheduler out of Batched mode!
  run_round(0u, 0u, /*gpu_batch=*/false, 0.02, &was_batched);
  ASSERT_TRUE(was_batched);
  ASSERT_TRUE(s.stats().policy_solo_tok_s > 35.8 && s.stats().policy_solo_tok_s < 36.2);

  // Round 3: scheduler still chooses Batched (58.82 tok/s > 36.0 * 1.03 tok/s)!
  run_round(3u, 2u, /*gpu_batch=*/true, 85.0, &was_batched);
  ASSERT_TRUE(was_batched);
  ASSERT_EQ(s.stats().batched_steps, uint64_t(2));
  ASSERT_EQ(s.stats().batched_tokens, uint64_t(10));

  s.leave(a);
  s.leave(b);
}

ARCJET_TEST(t50_finish_batch_holds_turn_until_yield_or_membership_change) {
  auto c = cfg(20u);
  c.max_batch = 4u;
  c.batch_enabled = true;
  c.batch_coalesce_ms = 20u;
  EngineScheduler s(c);
  // Warm solo rate so Batched wins consistently across M=2 rounds.
  s.observe_solo_decode(3u, 83.333333, false, 1u);
  s.observe_solo_decode(3u, 83.333333, false, 1u);

  const uint64_t a = admit(s);
  const uint64_t b = admit(s);
  ASSERT_TRUE(a != 0u && b != 0u);
  ASSERT_TRUE(s.acquire(a, EngineScheduler::Work::Decode, 0u, nullptr, 5ms));
  s.release(a);
  ASSERT_TRUE(s.acquire(b, EngineScheduler::Work::Decode, 0u, nullptr, 5ms));
  s.release(b);

  arcjet::GenerationRequest req;
  std::atomic<bool> holder_kept_between_steps{false};
  std::atomic<bool> b_ok{true};

  std::thread tb([&] {
    for (int step = 0; step < 3; ++step) {
      auto g = s.decode_step_acquire(b, &req, 0.0, nullptr, 5ms);
      if (g.role == EngineScheduler::DecodeRole::Cancelled) {
        b_ok.store(false);
        break;
      }
      if (g.role == EngineScheduler::DecodeRole::BatchLeader) {
        const uint32_t M = static_cast<uint32_t>(g.batch_items.size());
        std::vector<arcjet::InferenceEngine::BatchDecodeResult> res(M);
        std::vector<double> rates(M, 0.0);
        for (uint32_t i = 0; i < M; ++i) {
          res[i].token = arcjet::Result<uint32_t>::Ok(200u + i);
          res[i].ran_gpu_batch = true;
          res[i].emitted_tokens = 1u;
        }
        const bool kept = s.finish_batch(b, g.batch_items.data(), res.data(), rates.data(), M, 20.0);
        if (kept && s.holder() == b) holder_kept_between_steps.store(true);
      } else if (g.role != EngineScheduler::DecodeRole::BatchFollower) {
        s.release(b);
      }
    }
    s.release(b);
    s.leave(b);
  });

  bool a_ok = true;
  for (int step = 0; step < 3; ++step) {
    auto g = s.decode_step_acquire(a, &req, 0.0, nullptr, 5ms);
    if (g.role == EngineScheduler::DecodeRole::Cancelled) {
      a_ok = false;
      break;
    }
    if (g.role == EngineScheduler::DecodeRole::BatchLeader) {
      const uint32_t M = static_cast<uint32_t>(g.batch_items.size());
      std::vector<arcjet::InferenceEngine::BatchDecodeResult> res(M);
      std::vector<double> rates(M, 0.0);
      for (uint32_t i = 0; i < M; ++i) {
        res[i].token = arcjet::Result<uint32_t>::Ok(100u + i);
        res[i].ran_gpu_batch = true;
        res[i].emitted_tokens = 1u;
      }
      const bool kept = s.finish_batch(a, g.batch_items.data(), res.data(), rates.data(), M, 20.0);
      if (kept && s.holder() == a) holder_kept_between_steps.store(true);
    } else if (g.role != EngineScheduler::DecodeRole::BatchFollower) {
      s.release(a);
    }
  }
  s.release(a);
  s.leave(a);
  tb.join();

  ASSERT_TRUE(a_ok && b_ok.load());
  ASSERT_TRUE(holder_kept_between_steps.load());
  ASSERT_EQ(s.holder(), uint64_t(0));
}

ARCJET_TEST(t50_finish_batch_delivers_full_burst_to_followers) {
  auto c = cfg(20u);
  c.max_batch = 4u;
  c.batch_enabled = true;
  c.batch_coalesce_ms = 25u;
  EngineScheduler s(c);
  s.observe_solo_decode(3u, 83.333333, false, 1u);
  s.observe_solo_decode(3u, 83.333333, false, 1u);

  const uint64_t a = admit(s);
  const uint64_t b = admit(s);
  ASSERT_TRUE(s.acquire(a, EngineScheduler::Work::Decode, 0u, nullptr, 5ms));
  s.release(a);
  ASSERT_TRUE(s.acquire(b, EngineScheduler::Work::Decode, 0u, nullptr, 5ms));
  s.release(b);

  arcjet::GenerationRequest req;
  std::vector<uint32_t> follower_got;
  std::thread tb([&] {
    for (int step = 0; step < 3; ++step) {
      auto g = s.decode_step_acquire(b, &req, 0.0, nullptr, 5ms);
      if (g.role == EngineScheduler::DecodeRole::BatchFollower) {
        follower_got = g.follower_burst_tokens;
        break;
      }
      if (g.role == EngineScheduler::DecodeRole::BatchLeader) {
        const uint32_t M = static_cast<uint32_t>(g.batch_items.size());
        std::vector<arcjet::InferenceEngine::BatchDecodeResult> res(M);
        std::vector<double> rates(M, 0.0);
        for (uint32_t i = 0; i < M; ++i) {
          res[i].ran_gpu_batch = true;
          res[i].emitted_tokens = 4u;
          res[i].token = arcjet::Result<uint32_t>::Ok(100u * i + 1u);
          res[i].burst_tokens = {100u * i + 1u, 100u * i + 2u, 100u * i + 3u, 100u * i + 4u};
        }
        s.finish_batch(b, g.batch_items.data(), res.data(), rates.data(), M, 20.0);
        s.release(b);
        break;
      }
      if (g.holding_turn) s.release(b);
    }
    s.leave(b);
  });

  for (int step = 0; step < 3; ++step) {
    auto g = s.decode_step_acquire(a, &req, 0.0, nullptr, 5ms);
    if (g.role == EngineScheduler::DecodeRole::BatchFollower) {
      follower_got = g.follower_burst_tokens;
      break;
    }
    if (g.role == EngineScheduler::DecodeRole::BatchLeader) {
      const uint32_t M = static_cast<uint32_t>(g.batch_items.size());
      std::vector<arcjet::InferenceEngine::BatchDecodeResult> res(M);
      std::vector<double> rates(M, 0.0);
      for (uint32_t i = 0; i < M; ++i) {
        res[i].ran_gpu_batch = true;
        res[i].emitted_tokens = 4u;
        res[i].token = arcjet::Result<uint32_t>::Ok(200u * i + 1u);
        res[i].burst_tokens = {200u * i + 1u, 200u * i + 2u, 200u * i + 3u, 200u * i + 4u};
      }
      s.finish_batch(a, g.batch_items.data(), res.data(), rates.data(), M, 20.0);
      s.release(a);
      break;
    }
    if (g.holding_turn) s.release(a);
  }
  s.leave(a);
  tb.join();

  ASSERT_EQ(follower_got.size(), size_t(4));
  ASSERT_EQ(follower_got[0] + 1u, follower_got[1]);
  ASSERT_EQ(follower_got[2] + 1u, follower_got[3]);
}

ARCJET_TEST(v19_b12_policy_priors_and_m5_to_12_nodraft_preference) {
  using Policy = arcjet::server::BatchDecodePolicy;
  using Mode = Policy::MultiAgentMode;

  ASSERT_EQ(Policy::kMaxM, 12u);
  const EngineScheduler::Config def_cfg{};
  ASSERT_EQ(def_cfg.max_active, 12u);
  ASSERT_EQ(def_cfg.max_batch, 12u);

  Policy::Config pcfg;
  ASSERT_EQ(pcfg.nodraft_prior_tok_per_ms.size(), size_t(13));
  ASSERT_EQ(pcfg.spec_prior_tok_per_ms.size(), size_t(13));
  // Gate A2 M=2..4 anchors preserved verbatim.
  ASSERT_NEAR(pcfg.nodraft_prior_tok_per_ms[2], 0.04044, 1e-6);
  ASSERT_NEAR(pcfg.nodraft_prior_tok_per_ms[3], 0.04982, 1e-6);
  ASSERT_NEAR(pcfg.nodraft_prior_tok_per_ms[4], 0.05542, 1e-6);
  ASSERT_NEAR(pcfg.spec_prior_tok_per_ms[2], 0.04341, 1e-6);
  ASSERT_NEAR(pcfg.spec_prior_tok_per_ms[3], 0.04419, 1e-6);
  ASSERT_NEAR(pcfg.spec_prior_tok_per_ms[4], 0.04928, 1e-6);
  // Strictly monotonic M=2..12 priors reaching ~0.125 tok/ms for BatchedNoDraft.
  for (uint32_t m = 3u; m <= 12u; ++m) {
    ASSERT_TRUE(pcfg.nodraft_prior_tok_per_ms[m] > pcfg.nodraft_prior_tok_per_ms[m - 1u]);
    ASSERT_TRUE(pcfg.spec_prior_tok_per_ms[m] > pcfg.spec_prior_tok_per_ms[m - 1u]);
    ASSERT_TRUE(pcfg.nodraft_prior_tok_per_ms[m] > pcfg.spec_prior_tok_per_ms[m]);
  }
  ASSERT_TRUE(pcfg.nodraft_prior_tok_per_ms[12] >= 0.120 &&
              pcfg.nodraft_prior_tok_per_ms[12] <= 0.135);

  pcfg.probe_interval = 16u;
  Policy p(pcfg);
  // M=5..12 default cleanly to BatchedNoDraft.
  for (uint32_t m = 5u; m <= 12u; ++m) {
    ASSERT_EQ(static_cast<int>(p.choose_multiagent(m)), static_cast<int>(Mode::BatchedNoDraft));
  }

  // Even after a fast prior solo burst (135 tok/s) and a transient contended solo fallback,
  // M >= 5 MUST NOT regress to SoloMtp before BatchedNoDraft at M has been empirically measured!
  p.observe_solo(5u, 37.0, 1u, /*burst_complete=*/true);  // ~135.1 tok/s solo
  p.observe_solo(5u, 37.0, 9u, /*burst_complete=*/true);
  ASSERT_TRUE(p.stats().solo_tok_s > 130.0);
  for (uint32_t m = 5u; m <= 12u; ++m) {
    ASSERT_EQ(static_cast<int>(p.choose_multiagent(m)), static_cast<int>(Mode::BatchedNoDraft));
  }

  // Uncontended M=1 solo rate (90 tok/s, zero park/unpark switching cost) MUST NOT demote
  // measured M=9 BatchedNoDraft (65 tok/s) to time-sliced SoloMtp!
  Policy p_uncontended(pcfg);
  for (int i = 0; i < 4; ++i) {
    p_uncontended.observe_solo(4u, 44.444, /*contended_M=*/1u, /*burst_complete=*/true);  // 90 tok/s
  }
  for (int i = 0; i < 4; ++i) {
    p_uncontended.observe_batch_mode(Mode::BatchedNoDraft, 9u, 138.462, 9u);  // 65 tok/s
  }
  ASSERT_TRUE(p_uncontended.stats().solo_tok_s > 89.0);
  ASSERT_TRUE(p_uncontended.stats().nodraft_tok_s[9] > 64.0 &&
              p_uncontended.stats().nodraft_tok_s[9] < 66.0);
  ASSERT_EQ(static_cast<int>(p_uncontended.choose_multiagent(9u)),
            static_cast<int>(Mode::BatchedNoDraft));

  // Once BatchedNoDraft IS measured at M=9 (85 tok/s) and contended SoloMtp is measured at 87 tok/s
  // (within 1.05 hysteresis: 87 <= 85 * 1.05 = 89.25), M=9 stays locked on BatchedNoDraft.
  Policy p2(pcfg);
  p2.observe_solo(4u, 45.977, /*contended_M=*/9u, /*burst_complete=*/true);  // 87.0 tok/s contended
  for (int i = 0; i < 4; ++i) {
    p2.observe_batch_mode(Mode::BatchedNoDraft, 9u, 105.882, 9u);  // 85.0 tok/s
  }
  ASSERT_TRUE(p2.stats().nodraft_tok_s[9] > 84.0 && p2.stats().nodraft_tok_s[9] < 86.0);
  ASSERT_EQ(static_cast<int>(p2.choose_multiagent(9u)), static_cast<int>(Mode::BatchedNoDraft));

  // Only when contended SoloMtp (contended_M >= 2) empirically beats measured BatchedNoDraft by
  // hysteresis (100 > 85 * 1.05) does M=9 switch to SoloMtp, and after probe_interval solo steps
  // it re-probes BatchedNoDraft.
  Policy p3(pcfg);
  p3.observe_solo(4u, 40.0, /*contended_M=*/9u, /*burst_complete=*/true);  // 100.0 tok/s contended
  for (int i = 0; i < 4; ++i) {
    p3.observe_batch_mode(Mode::BatchedNoDraft, 9u, 105.882, 9u);  // 85.0 tok/s
  }
  ASSERT_EQ(static_cast<int>(p3.choose_multiagent(9u)), static_cast<int>(Mode::SoloMtp));
  for (uint32_t i = 0u; i < pcfg.probe_interval; ++i) {
    p3.observe_solo(4u, 40.0, /*contended_M=*/9u, /*burst_complete=*/true);
  }
  ASSERT_EQ(static_cast<int>(p3.choose_multiagent(9u)), static_cast<int>(Mode::BatchedNoDraft));

  // M=12 EMA tracking and reset_ema clear all indices 2..12.
  p2.observe_batch_mode(Mode::BatchedNoDraft, 12u, 100.0, 12u);  // 120.0 tok/s
  p2.observe_batch_mode(Mode::BatchedSpec, 12u, 90.0, 15u);      // 166.7 tok/s
  const auto st_before = p2.stats();
  ASSERT_TRUE(st_before.nodraft_tok_s[12] > 119.0 && st_before.nodraft_tok_s[12] < 121.0);
  ASSERT_TRUE(st_before.spec_tok_s[12] > 165.0 && st_before.spec_tok_s[12] < 168.0);
  ASSERT_EQ(static_cast<int>(st_before.mode_by_m[12]), static_cast<int>(Mode::BatchedSpec));
  p2.reset_ema();
  const auto st_after = p2.stats();
  for (uint32_t m = 2u; m <= 12u; ++m) {
    ASSERT_EQ(st_after.batch_tok_s[m], 0.0);
    ASSERT_EQ(st_after.nodraft_tok_s[m], 0.0);
    ASSERT_EQ(st_after.spec_tok_s[m], 0.0);
  }
}

ARCJET_TEST(v19_scheduler_b12_admits_9_to_12_agents_and_forms_large_batches) {
  // Uses default max_active (12) and max_batch (12).
  EngineScheduler::Config c;
  c.batch_coalesce_ms = 25u;
  EngineScheduler s(c);
  ASSERT_EQ(s.config().max_active, 12u);
  ASSERT_EQ(s.config().max_batch, 12u);

  constexpr int kAgents = 12;
  constexpr int kSteps = 10;
  std::vector<uint64_t> ids;
  ids.reserve(kAgents);
  for (int i = 0; i < kAgents; ++i) {
    const uint64_t id = admit(s);
    ASSERT_TRUE(id != 0u);
    ids.push_back(id);
  }
  const auto st_admitted = s.stats();
  ASSERT_EQ(st_admitted.active, 12u);
  ASSERT_EQ(st_admitted.queued, 0u);

  // Move all 12 into Decode state before starting concurrent batch steps.
  for (uint64_t id : ids) {
    ASSERT_TRUE(s.acquire(id, Work::Decode, 0u, nullptr, 5ms));
    s.release(id);
  }

  std::atomic<uint32_t> max_batch_seen{0};
  std::atomic<uint32_t> completed_agents{0};
  std::vector<std::atomic<uint32_t>> per_agent_tokens(kAgents);
  for (auto& x : per_agent_tokens) x.store(0u);

  std::vector<std::thread> ts;
  ts.reserve(kAgents);
  for (int k = 0; k < kAgents; ++k) {
    ts.emplace_back([&, k] {
      const uint64_t id = ids[static_cast<size_t>(k)];
      arcjet::GenerationRequest req;
      for (int step = 0; step < kSteps; ++step) {
        auto g = s.decode_step_acquire(id, &req, 0.0, nullptr, 5ms);
        ASSERT_TRUE(g.role != EngineScheduler::DecodeRole::Cancelled);
        if (g.role == EngineScheduler::DecodeRole::BatchLeader) {
          const uint32_t M = static_cast<uint32_t>(g.batch_items.size());
          uint32_t prev_max = max_batch_seen.load(std::memory_order_relaxed);
          while (M > prev_max && !max_batch_seen.compare_exchange_weak(prev_max, M)) {}
          std::vector<arcjet::InferenceEngine::BatchDecodeResult> res(M);
          std::vector<double> rates(M, 0.0);
          std::this_thread::sleep_for(2ms);
          for (uint32_t i = 0u; i < M; ++i) {
            res[i].token = arcjet::Result<uint32_t>::Ok(
                static_cast<uint32_t>(g.batch_items[i].seq_id * 100u + step));
            res[i].ran_gpu_batch = (M >= 2u);
            res[i].emitted_tokens = 1u;
          }
          s.finish_batch(id, g.batch_items.data(), res.data(), rates.data(), M, 95.0);
          per_agent_tokens[static_cast<size_t>(k)].fetch_add(1u);
        } else if (g.role == EngineScheduler::DecodeRole::BatchFollower) {
          ASSERT_TRUE(g.follower_result.ok());
          ASSERT_EQ(g.follower_result.value() / 100u, static_cast<uint32_t>(id));
          per_agent_tokens[static_cast<size_t>(k)].fetch_add(1u);
        } else {
          std::this_thread::sleep_for(2ms);
          s.observe_solo_decode(1u, 30.0, false, g.contended_decoders);
          per_agent_tokens[static_cast<size_t>(k)].fetch_add(1u);
        }
      }
      s.release(id);
      s.leave(id);
      completed_agents.fetch_add(1u);
    });
  }
  for (auto& t : ts) t.join();

  ASSERT_EQ(completed_agents.load(), uint32_t(kAgents));
  for (int k = 0; k < kAgents; ++k) {
    ASSERT_EQ(per_agent_tokens[static_cast<size_t>(k)].load(), uint32_t(kSteps));
  }
  ASSERT_TRUE(max_batch_seen.load() >= 9u);
  ASSERT_TRUE(max_batch_seen.load() <= 12u);
  const auto st = s.stats();
  ASSERT_EQ(st.active, 0u);
  ASSERT_TRUE(st.batched_nodraft_steps >= 4u);
}

ARCJET_TEST(v19_contended_prefill_chunk_budget_and_solo_passthrough) {
  const EngineScheduler::Config def_cfg{};
  ASSERT_EQ(def_cfg.contended_decode_slice_ms, 80u);
  ASSERT_EQ(def_cfg.contended_prefill_chunk_tokens, 512u);
  ASSERT_EQ(def_cfg.piggyback_prefill_max_tokens, 64u);
  ASSERT_EQ(def_cfg.max_consecutive_short_prefills, 2u);

  EngineScheduler s(def_cfg);
  // 0 active / solo prefill: full default chunk size (zero cap).
  ASSERT_EQ(s.recommended_prefill_chunk(2048u), 2048u);
  ASSERT_EQ(s.recommended_prefill_chunk(0u), 0u);

  const uint64_t p = admit(s);
  ASSERT_TRUE(s.acquire(p, Work::Prefill, 32768u, nullptr, 5ms));
  ASSERT_EQ(s.recommended_prefill_chunk(2048u), 2048u);
  ASSERT_EQ(s.recommended_prefill_chunk(1024u), 1024u);

  // 1 waiting decoder: still uncontended (< 2 waiting decoders) -> full chunk.
  const uint64_t d1 = admit(s);
  Waiter w1;
  w1.start(s, d1, Work::Decode, 0u);
  wait_until([&] { return s.stats().waiting_turn == 1u; });
  ASSERT_EQ(s.recommended_prefill_chunk(2048u), 2048u);

  // 2 waiting decoders: contended -> capped to 512 (never inflates smaller default_chunk).
  const uint64_t d2 = admit(s);
  Waiter w2;
  w2.start(s, d2, Work::Decode, 0u);
  wait_until([&] { return s.stats().waiting_turn == 2u; });
  ASSERT_EQ(s.recommended_prefill_chunk(2048u), 512u);
  ASSERT_EQ(s.recommended_prefill_chunk(1024u), 512u);
  ASSERT_EQ(s.recommended_prefill_chunk(256u), 256u);

  // 8 waiting decoders: still 512.
  std::vector<uint64_t> extra_ids;
  std::vector<std::unique_ptr<Waiter>> extra_waiters;
  for (int i = 0; i < 6; ++i) {
    const uint64_t did = admit(s);
    extra_ids.push_back(did);
    auto wt = std::make_unique<Waiter>();
    wt->start(s, did, Work::Decode, 0u);
    extra_waiters.push_back(std::move(wt));
  }
  wait_until([&] { return s.stats().waiting_turn == 8u; });
  ASSERT_EQ(s.recommended_prefill_chunk(4096u), 512u);

  // Release prefill and drain all decoders cleanly.
  s.release(p);
  s.leave(p);
  auto drain_waiter = [&](Waiter& wt, uint64_t id) {
    wait_until([&] { return wt.got.load(); });
    wt.join();
    s.release(id);
    s.leave(id);
  };
  // Drain in whichever order the scheduler grants them.
  std::vector<std::pair<Waiter*, uint64_t>> all_w = {{&w1, d1}, {&w2, d2}};
  for (size_t i = 0; i < extra_ids.size(); ++i) {
    all_w.emplace_back(extra_waiters[i].get(), extra_ids[i]);
  }
  while (!all_w.empty()) {
    bool progressed = false;
    for (size_t i = 0; i < all_w.size(); ++i) {
      if (all_w[i].first->got.load()) {
        drain_waiter(*all_w[i].first, all_w[i].second);
        all_w.erase(all_w.begin() + static_cast<ptrdiff_t>(i));
        progressed = true;
        break;
      }
    }
    if (!progressed) std::this_thread::sleep_for(1ms);
  }
  ASSERT_EQ(s.recommended_prefill_chunk(2048u), 2048u);

  // Disabled cap (contended_prefill_chunk_tokens == 0) always returns default_chunk.
  EngineScheduler::Config uncapped = def_cfg;
  uncapped.contended_prefill_chunk_tokens = 0u;
  EngineScheduler su(uncapped);
  const uint64_t pu = admit(su);
  ASSERT_TRUE(su.acquire(pu, Work::Prefill, 32768u, nullptr, 5ms));
  const uint64_t u1 = admit(su);
  const uint64_t u2 = admit(su);
  Waiter wu1, wu2;
  wu1.start(su, u1, Work::Decode, 0u);
  wu2.start(su, u2, Work::Decode, 0u);
  wait_until([&] { return su.stats().waiting_turn == 2u; });
  ASSERT_EQ(su.recommended_prefill_chunk(2048u), 2048u);
  su.release(pu);
  su.leave(pu);
  while (!(wu1.got.load() && wu2.got.load())) {
    if (wu1.got.load() && su.holder() == u1) su.release(u1);
    if (wu2.got.load() && su.holder() == u2) su.release(u2);
    std::this_thread::sleep_for(1ms);
  }
  wu1.join();
  wu2.join();
  su.release(u1);
  su.release(u2);
  su.leave(u1);
  su.leave(u2);
}

ARCJET_TEST(v19_contended_decode_slice_yields_at_80ms_not_400ms_and_solo_never_yields) {
  EngineScheduler::Config c;
  c.decode_slice_ms = 400u;
  c.contended_decode_slice_ms = 80u;
  c.prefill_share = 0.5;
  EngineScheduler s(c);

  // 1. Solo decoder: never yields even past contended_decode_slice_ms.
  const uint64_t d1 = admit(s);
  ASSERT_TRUE(s.acquire(d1, Work::Decode, 0u, nullptr, 5ms));
  std::this_thread::sleep_for(95ms);
  ASSERT_TRUE(!s.should_yield(d1));

  // 2. Two decoders with NO waiting prefill: keeps full decode_slice_ms (400ms) past 110ms.
  s.release(d1);
  ASSERT_TRUE(s.acquire(d1, Work::Decode, 0u, nullptr, 5ms));
  const uint64_t d2 = admit(s);
  Waiter wd2;
  wd2.start(s, d2, Work::Decode, 0u);
  wait_until([&] { return s.stats().waiting_turn == 1u; });
  std::this_thread::sleep_for(110ms);
  ASSERT_TRUE(!s.should_yield(d1));  // no prefill waiting -> full 400ms slice intact
  s.release(d1);
  wait_until([&] { return wd2.got.load(); });
  wd2.join();
  s.release(d2);
  s.leave(d2);

  // 3. Active decoder with a waiting long prefill: yields once >= contended_decode_slice_ms (80ms),
  //    far below the uncontended 400ms decode slice!
  ASSERT_TRUE(s.acquire(d1, Work::Decode, 0u, nullptr, 5ms));
  const uint64_t p_long = admit(s);
  Waiter wp;
  wp.start(s, p_long, Work::Prefill, 32768u);
  wait_until([&] { return s.stats().waiting_turn == 1u; });
  std::this_thread::sleep_for(20ms);
  ASSERT_TRUE(!s.should_yield(d1));  // still inside 80ms contended slice
  std::this_thread::sleep_for(85ms);  // total ~105ms > 80ms, well below 400ms!
  ASSERT_TRUE(s.should_yield(d1));
  s.release(d1);
  wait_until([&] { return wp.got.load(); });
  wp.join();
  ASSERT_EQ(s.holder(), p_long);
  s.release(p_long);
  s.leave(p_long);
  s.leave(d1);
}

ARCJET_TEST(v19_piggyback_prefill_zero_debt_and_bounded_short_burst_cap) {
  // 1. Piggyback <= 64 tokens gets immediate short-prompt boost with zero debt penalty even when
  //    short_prompt_tokens == 0.
  {
    EngineScheduler::Config c;
    c.short_prompt_tokens = 0u;
    c.piggyback_prefill_max_tokens = 64u;
    c.max_consecutive_short_prefills = 2u;
    EngineScheduler s(c);
    ASSERT_TRUE(s.short_prefill_boost(64u));
    ASSERT_TRUE(!s.short_prefill_boost(65u));

    const uint64_t d = admit(s);
    ASSERT_TRUE(s.acquire(d, Work::Decode, 0u, nullptr, 5ms));
    const uint64_t p_tiny = admit(s);
    Waiter wp;
    wp.start(s, p_tiny, Work::Prefill, 48u);
    wait_until([&] { return s.stats().waiting_turn == 1u; });
    ASSERT_TRUE(s.should_yield(d));  // immediate piggyback preemption!
    s.release(d);
    wait_until([&] { return wp.got.load(); });
    wp.join();
    ASSERT_EQ(s.holder(), p_tiny);
    std::this_thread::sleep_for(15ms);
    s.release(p_tiny);
    // Zero debt penalty charged against prefill_ms for piggyback prefill.
    ASSERT_EQ(s.stats().prefill_ms, 0.0);
    s.leave(p_tiny);
    s.leave(d);
  }

  // 2. Piggyback (<= 64 tok) takes priority ahead of larger short prefill (1500 tok).
  {
    EngineScheduler::Config c;
    c.short_prompt_tokens = 2048u;
    c.piggyback_prefill_max_tokens = 64u;
    EngineScheduler s(c);
    const uint64_t h = admit(s);
    ASSERT_TRUE(s.acquire(h, Work::Decode, 0u, nullptr, 5ms));
    const uint64_t p_med = admit(s);
    const uint64_t p_tiny = admit(s);
    Waiter w_med, w_tiny;
    w_med.start(s, p_med, Work::Prefill, 1500u);
    wait_until([&] { return s.stats().waiting_turn == 1u; });
    w_tiny.start(s, p_tiny, Work::Prefill, 32u);
    wait_until([&] { return s.stats().waiting_turn == 2u; });
    s.release(h);
    wait_until([&] { return w_tiny.got.load(); });
    w_tiny.join();
    ASSERT_EQ(s.holder(), p_tiny);  // tiny piggyback jumped ahead of 1500-tok short prefill!
    s.release(p_tiny);
    wait_until([&] { return w_med.got.load(); });
    w_med.join();
    ASSERT_EQ(s.holder(), p_med);
    s.release(p_med);
    s.leave(p_tiny);
    s.leave(p_med);
    s.leave(h);
  }

  // 3. Bounded short-prefill burst cap (max 2 consecutive short prefills while decoders wait ->
  //    guaranteed decoder progress even under large decode_ms debt and via decode_step_acquire!).
  {
    EngineScheduler::Config c;
    c.short_prompt_tokens = 2048u;
    c.piggyback_prefill_max_tokens = 64u;
    c.max_consecutive_short_prefills = 2u;
    c.decode_slice_ms = 400u;
    c.contended_decode_slice_ms = 80u;
    c.batch_enabled = true;
    EngineScheduler s(c);

    // Accumulate real decode_ms debt against a long prefill first so Step 3 would favor prefill
    // if the burst cap didn't explicitly force a decoder step!
    const uint64_t d = admit(s);
    const uint64_t p_long = admit(s);
    ASSERT_TRUE(s.acquire(d, Work::Decode, 0u, nullptr, 5ms));
    Waiter w_long;
    w_long.start(s, p_long, Work::Prefill, 65536u);
    wait_until([&] { return s.stats().waiting_turn == 1u; });
    std::this_thread::sleep_for(120ms);  // builds decode_ms_ > 100ms while p_long waits
    ASSERT_TRUE(s.should_yield(d));
    s.release(d);
    wait_until([&] { return w_long.got.load(); });
    w_long.join();
    ASSERT_TRUE(s.stats().decode_ms >= 90.0);
    s.release(p_long);
    s.leave(p_long);

    // Now hold the turn with a helper while D (via decode_step_acquire) and 4 tiny prefills queue.
    const uint64_t gate_holder = admit(s);
    ASSERT_TRUE(s.acquire(gate_holder, Work::Admit, 0u, nullptr, 5ms));

    arcjet::GenerationRequest req;
    std::atomic<bool> d_got_grant{false};
    std::atomic<int> d_grant_order{-1};
    std::atomic<int> order{0};
    std::thread td([&] {
      auto g = s.decode_step_acquire(d, &req, 0.0, nullptr, 5ms);
      ASSERT_TRUE(g.role == EngineScheduler::DecodeRole::Solo ||
                  g.role == EngineScheduler::DecodeRole::BatchLeader);
      ASSERT_TRUE(g.holding_turn);
      d_grant_order.store(order.fetch_add(1));
      d_got_grant.store(true);
      s.observe_solo_decode(1u, 25.0, false, g.contended_decoders);
      s.release(d);
    });
    wait_until([&] { return s.stats().waiting_turn == 1u; });

    uint64_t pids[4] = {admit(s), admit(s), admit(s), admit(s)};
    int prefill_orders[4] = {-1, -1, -1, -1};
    std::vector<std::thread> pthreads;
    for (int i = 0; i < 4; ++i) {
      pthreads.emplace_back([&, i] {
        ASSERT_TRUE(s.acquire(pids[i], Work::Prefill, 32u, nullptr, 5ms));
        prefill_orders[i] = order.fetch_add(1);
        std::this_thread::sleep_for(2ms);
        s.release(pids[i]);
      });
    }
    wait_until([&] { return s.stats().waiting_turn == 5u; });
    ASSERT_TRUE(s.short_prefill_boost(32u));

    // Release gate_holder: at most 2 short prefills may run before decoder D gets its decode grant!
    s.release(gate_holder);
    s.leave(gate_holder);

    td.join();
    for (auto& pt : pthreads) pt.join();
    for (uint64_t pid : pids) s.leave(pid);
    s.leave(d);

    ASSERT_TRUE(d_got_grant.load());
    // Decoder D MUST run no later than index 2 (after at most 2 consecutive short prefills: 0, 1)!
    ASSERT_TRUE(d_grant_order.load() >= 0 && d_grant_order.load() <= 2);
    int before_d = 0;
    for (int i = 0; i < 4; ++i) {
      ASSERT_TRUE(prefill_orders[i] >= 0);
      if (prefill_orders[i] < d_grant_order.load()) ++before_d;
    }
    ASSERT_TRUE(before_d <= 2);
  }
}

ARCJET_TEST(v19_review_short_prefill_http_lifecycle_and_multichunk_no_double_count) {
  // Reproduces Cold Review Finding #1:
  // 1) HttpServer::EngineSeq::prefill() runs:
  //      acquire(Admit) -> note(Prefill, rem) -> should_yield() -> [chunks] -> note(Decode, 0) -> release()
  //    Calling note(Decode, 0) + release() with ZERO decode steps executed MUST NOT reset
  //    consecutive_short_prefills_!
  // 2) A single multi-chunk short prefill (4 x 512 = 2048 tokens) MUST count ONCE and MUST NOT
  //    self-preempt mid-prefill.
  EngineScheduler::Config c;
  c.short_prompt_tokens = 2048u;
  c.piggyback_prefill_max_tokens = 64u;
  c.max_consecutive_short_prefills = 2u;
  EngineScheduler s(c);

  const uint64_t d1 = admit(s);
  const uint64_t d2 = admit(s);
  ASSERT_TRUE(s.acquire(d1, Work::Decode, 0u, nullptr, 5ms));
  s.release(d1);
  ASSERT_TRUE(s.acquire(d2, Work::Decode, 0u, nullptr, 5ms));
  s.release(d2);

  // Park d1 and d2 as waiting decoders while short prefills arrive.
  arcjet::GenerationRequest req;
  std::atomic<bool> d1_ran{false};
  std::atomic<bool> d2_ran{false};
  const uint64_t p1 = admit(s);
  ASSERT_TRUE(s.acquire(p1, Work::Admit, 0u, nullptr, 5ms));

  std::atomic<bool> abort_test{false};
  auto tick_alive = [&] { return !abort_test.load(); };
  std::thread td1([&] {
    auto g = s.decode_step_acquire(d1, &req, 0.0, tick_alive, 5ms);
    if (g.role == EngineScheduler::DecodeRole::Cancelled) return;
    if (g.role == EngineScheduler::DecodeRole::BatchLeader) {
      const uint32_t M = static_cast<uint32_t>(g.batch_items.size());
      std::vector<arcjet::InferenceEngine::BatchDecodeResult> res(M);
      for (uint32_t i = 0u; i < M; ++i) {
        res[i].token = arcjet::Result<uint32_t>::Ok(10u + i);
        res[i].ran_gpu_batch = (M >= 2u);
        res[i].emitted_tokens = 1u;
      }
      s.finish_batch(d1, g.batch_items.data(), res.data(), nullptr, M, 20.0);
    } else if (g.holding_turn) {
      s.observe_solo_decode(1u, 20.0, false, g.contended_decoders);
    }
    d1_ran.store(true);
    s.release(d1);
  });
  std::thread td2([&] {
    auto g = s.decode_step_acquire(d2, &req, 0.0, tick_alive, 5ms);
    if (g.role == EngineScheduler::DecodeRole::Cancelled) return;
    if (g.role == EngineScheduler::DecodeRole::BatchLeader) {
      const uint32_t M = static_cast<uint32_t>(g.batch_items.size());
      std::vector<arcjet::InferenceEngine::BatchDecodeResult> res(M);
      for (uint32_t i = 0u; i < M; ++i) {
        res[i].token = arcjet::Result<uint32_t>::Ok(20u + i);
        res[i].ran_gpu_batch = (M >= 2u);
        res[i].emitted_tokens = 1u;
      }
      s.finish_batch(d2, g.batch_items.data(), res.data(), nullptr, M, 20.0);
    } else if (g.holding_turn) {
      s.observe_solo_decode(1u, 20.0, false, g.contended_decoders);
    }
    d2_ran.store(true);
    s.release(d2);
  });
  struct ThreadGuard {
    std::atomic<bool>& abort_flag;
    std::thread& a;
    std::thread& b;
    ~ThreadGuard() {
      abort_flag.store(true);
      if (a.joinable()) a.join();
      if (b.joinable()) b.join();
    }
  } tg{abort_test, td1, td2};
  wait_until([&] { return s.stats().waiting_turn == 2u; });

  // Short prefill #1 (Admit -> Prefill 32 -> 1 chunk -> note(Decode, 0) -> release):
  s.note(p1, Work::Prefill, 32u);
  ASSERT_TRUE(!s.should_yield(p1));
  s.note(p1, Work::Decode, 0u);  // transitions to Decode WITHOUT running a decode step!
  s.release(p1);
  // Leave p1 immediately so it doesn't interfere with d1/d2; still 0 decode steps executed!
  s.leave(p1);
  // Count is now 1 (< 2), so short_prefill_boost is still true.
  ASSERT_TRUE(s.short_prefill_boost(32u));

  // Short prefill #2 (multi-chunk 2048 tok = 4 x 512 chunks via exact EngineSeq::prefill loop):
  // Admit jumps ahead of waiting decoders; note(Prefill, 2048) counts ONCE (count=2) and all 4
  // chunks MUST run without self-preempting mid-prefill!
  const uint64_t p2 = admit(s);
  ASSERT_TRUE(s.acquire(p2, Work::Admit, 0u, nullptr, 5ms));
  for (uint32_t left = 2048u; left > 0u; left -= 512u) {
    s.note(p2, Work::Prefill, left);
    ASSERT_TRUE(!s.should_yield(p2));  // MUST NOT double-count or self-preempt mid-prefill!
  }
  s.note(p2, Work::Decode, 0u);  // 0 decode steps executed!
  s.release(p2);
  s.leave(p2);

  // Count MUST still be 2 (NOT reset by note(Decode, 0) + release()/leave()!) -> capped!
  ASSERT_TRUE(!s.short_prefill_boost(32u));

  // Short prefill #3 arrives via Admit -> note(Prefill, 32): MUST yield on should_yield(p3)
  // BEFORE running its prefill chunk so waiting decoders d1 & d2 make decode progress!
  const uint64_t p3 = admit(s);
  ASSERT_TRUE(s.acquire(p3, Work::Admit, 0u, nullptr, 5ms));
  s.note(p3, Work::Prefill, 32u);
  ASSERT_TRUE(s.should_yield(p3));  // capped at 2 -> MUST yield to decoders!
  ASSERT_TRUE(!d1_ran.load() && !d2_ran.load());
  s.release(p3);

  // Waiting decoders now run their real decode step, clearing the burst cap!
  td1.join();
  td2.join();
  ASSERT_TRUE(d1_ran.load() && d2_ran.load());
  ASSERT_TRUE(s.short_prefill_boost(32u));

  // Now p3 acquires and completes cleanly.
  ASSERT_TRUE(s.acquire(p3, Work::Prefill, 32u, nullptr, 5ms));
  s.release(p3);
  s.leave(p3);
  s.leave(d1);
  s.leave(d2);
}

ARCJET_TEST(v19_review_recommended_prefill_chunk_post_finish_batch_sse_flush) {
  // Reproduces Cold Review Finding #2:
  // Right after finish_batch() completes a batch of 3 decoders and hands the turn to a waiting
  // prefill, followers have waiting == false (flushing SSE on their handler threads) and the
  // leader has waiting == false too. recommended_prefill_chunk(2048u) MUST still see >= 2 active
  // peer decoders and return 512u (NOT uncapped 2048u)!
  EngineScheduler::Config c;
  c.batch_enabled = true;
  c.batch_coalesce_ms = 25u;
  c.contended_prefill_chunk_tokens = 512u;
  EngineScheduler s(c);

  const uint64_t d1 = admit(s);
  const uint64_t d2 = admit(s);
  const uint64_t d3 = admit(s);
  for (uint64_t id : {d1, d2, d3}) {
    ASSERT_TRUE(s.acquire(id, Work::Decode, 0u, nullptr, 5ms));
    s.release(id);
  }

  arcjet::GenerationRequest req;
  std::atomic<bool> hold_sse_flush{true};
  std::atomic<bool> batch_started{false};
  std::atomic<bool> leader_finished{false};
  std::atomic<uint32_t> followers_flushing{0u};
  std::atomic<uint32_t> batch_size_seen{0u};

  auto run_decoder = [&](uint64_t id) {
    auto g = s.decode_step_acquire(id, &req, 0.0, nullptr, 5ms);
    ASSERT_TRUE(g.role == EngineScheduler::DecodeRole::BatchLeader ||
                g.role == EngineScheduler::DecodeRole::BatchFollower);
    if (g.role == EngineScheduler::DecodeRole::BatchLeader) {
      const uint32_t M = static_cast<uint32_t>(g.batch_items.size());
      batch_size_seen.store(M);
      batch_started.store(true);
      // Wait for cold prefill P to queue before calling finish_batch().
      wait_until([&] { return s.stats().waiting_turn >= 1u; });
      std::vector<arcjet::InferenceEngine::BatchDecodeResult> res(M);
      for (uint32_t i = 0u; i < M; ++i) {
        res[i].token = arcjet::Result<uint32_t>::Ok(100u + i);
        res[i].ran_gpu_batch = true;
        res[i].emitted_tokens = 1u;
      }
      const bool kept = s.finish_batch(id, g.batch_items.data(), res.data(), nullptr, M, 20.0);
      if (kept) s.release(id);
      leader_finished.store(true);
    }
    // Simulate SSE flush: decoder is active in Work::Decode with waiting == false!
    followers_flushing.fetch_add(1u);
    while (hold_sse_flush.load()) std::this_thread::sleep_for(1ms);
  };

  std::thread t1(run_decoder, d1);
  std::thread t2(run_decoder, d2);
  std::thread t3(run_decoder, d3);
  struct FlushGuard {
    std::atomic<bool>& hold;
    std::thread& a;
    std::thread& b;
    std::thread& c;
    ~FlushGuard() {
      hold.store(false);
      if (a.joinable()) a.join();
      if (b.joinable()) b.join();
      if (c.joinable()) c.join();
    }
  } fg{hold_sse_flush, t1, t2, t3};
  wait_until([&] { return batch_started.load(); });
  ASSERT_EQ(batch_size_seen.load(), 3u);

  // Cold prefill arrives while the M=3 batch is executing on GPU; once finish_batch() releases,
  // P takes the turn while all 3 decoders are flushing SSE (waiting == false)!
  const uint64_t p = admit(s);
  ASSERT_TRUE(s.acquire(p, Work::Prefill, 32768u, nullptr, 5ms));
  wait_until([&] { return leader_finished.load() && followers_flushing.load() == 3u; });
  ASSERT_EQ(s.stats().waiting_turn, 0u);  // NONE of the 3 decoders have waiting == true!
  ASSERT_EQ(s.recommended_prefill_chunk(2048u), 512u);  // STILL capped at 512!

  hold_sse_flush.store(false);
  t1.join();
  t2.join();
  t3.join();
  s.release(p);
  s.leave(p);
  s.leave(d1);
  s.leave(d2);
  s.leave(d3);
  ASSERT_EQ(s.recommended_prefill_chunk(2048u), 2048u);
}

// ---- V07: picture encoding takes turns ----

ARCJET_TEST(v07_vision_alone_gets_the_turn_and_keeps_it) {
  EngineScheduler s(cfg());
  const uint64_t a = admit(s);
  int ticks = 0;
  // Gives up after a while, so a policy that never picks Vision fails instead of hanging.
  ASSERT_TRUE(s.acquire(a, Work::Vision, 0u, [&] { return ++ticks < 100; }, 5ms));
  std::this_thread::sleep_for(130ms);
  ASSERT_TRUE(!s.should_yield(a));  // nobody waits: no reason to stop encoding
  s.release(a);
  s.leave(a);
}

ARCJET_TEST(v07_vision_gives_way_to_a_writer_after_one_slice_and_gets_the_turn_back) {
  auto c = cfg();
  c.vision_slice_ms = 40u;
  EngineScheduler s(c);
  const uint64_t pic = admit(s);
  const uint64_t chat = admit(s);
  int ticks = 0;
  ASSERT_TRUE(s.acquire(pic, Work::Vision, 0u, [&] { return ++ticks < 100; }, 5ms));
  Waiter w;
  w.start(s, chat, Work::Decode, 0u);
  wait_until([&] { return s.stats().waiting_turn == 1u; });
  const auto t0 = EngineScheduler::Clock::now();
  while (!s.should_yield(pic)) {
    ASSERT_TRUE(EngineScheduler::Clock::now() - t0 < 2s);
    std::this_thread::sleep_for(1ms);
  }
  s.release(pic);
  w.join();
  ASSERT_EQ(s.holder(), chat);
  // The picture waits again: the writer hands the turn back within its own slice, not at the end.
  Waiter wp;
  wp.start(s, pic, Work::Vision, 0u);
  wait_until([&] { return s.stats().waiting_turn == 1u; });
  const auto t1 = EngineScheduler::Clock::now();
  while (!s.should_yield(chat)) {
    ASSERT_TRUE(EngineScheduler::Clock::now() - t1 < 2s);
    std::this_thread::sleep_for(1ms);
  }
  s.release(chat);
  wp.join();
  ASSERT_EQ(s.holder(), pic);
  s.release(pic);
  s.leave(pic);
  s.leave(chat);
}

ARCJET_TEST(v07_vision_never_runs_two_slices_in_a_row_even_with_a_large_time_credit) {
  auto c = cfg();
  c.vision_slice_ms = 20u;
  EngineScheduler s(c);
  const uint64_t pic = admit(s);
  const uint64_t chat = admit(s);
  // The writer runs alone for a while with the picture waiting: the picture is owed much time.
  ASSERT_TRUE(s.acquire(chat, Work::Decode, 0u, nullptr, 5ms));
  Waiter wp;
  wp.start(s, pic, Work::Vision, 0u);
  wait_until([&] { return s.stats().waiting_turn == 1u; });
  std::this_thread::sleep_for(200ms);
  ASSERT_TRUE(s.should_yield(chat));
  s.release(chat);
  wp.join();
  Waiter wc;
  wc.start(s, chat, Work::Decode, 0u);
  wait_until([&] { return s.stats().waiting_turn == 1u; });
  std::this_thread::sleep_for(30ms);
  ASSERT_TRUE(s.should_yield(pic));
  s.release(pic);
  wc.join();
  ASSERT_EQ(s.holder(), chat);
  s.release(chat);
  s.leave(chat);
  s.leave(pic);
}

ARCJET_TEST(v07_vision_and_a_long_read_both_advance) {
  auto c = cfg();
  c.vision_slice_ms = 5u;
  EngineScheduler s(c);
  const uint64_t pic = admit(s);
  const uint64_t read = admit(s);
  std::atomic<bool> stop{false};
  std::atomic<int> pic_turns{0}, read_turns{0};
  auto loop = [&](uint64_t id, Work w, uint32_t rem, std::atomic<int>& turns) {
    const EngineScheduler::Tick go = [&] { return !stop.load(); };
    while (!stop) {
      if (!s.acquire(id, w, rem, go, 5ms)) return;
      ++turns;
      do {
        std::this_thread::sleep_for(2ms);
        s.note(id, w, rem);
      } while (!stop && !s.should_yield(id));
      s.release(id);
    }
  };
  std::thread tp([&] { loop(pic, Work::Vision, 0u, pic_turns); });
  std::thread tr([&] { loop(read, Work::Prefill, 100000u, read_turns); });
  wait_until([&] { return pic_turns >= 5 && read_turns >= 5; });
  const int p = pic_turns, r = read_turns;
  stop = true;
  tp.join();
  tr.join();
  ASSERT_TRUE(p >= 5 && r >= 5);
}

ARCJET_TEST(v07_vision_yields_to_a_short_prompt_and_to_admission_after_its_slice) {
  for (Work w : {Work::Admit, Work::Prefill, Work::Finish}) {
    auto c = cfg();
    c.vision_slice_ms = 10u;
    EngineScheduler s(c);
    const uint64_t pic = admit(s);
    const uint64_t other = admit(s);
    int ticks = 0;
    ASSERT_TRUE(s.acquire(pic, Work::Vision, 0u, [&] { return ++ticks < 100; }, 5ms));
    Waiter x;
    x.start(s, other, w, 50u);
    wait_until([&] { return s.stats().waiting_turn == 1u; });
    std::this_thread::sleep_for(15ms);
    ASSERT_TRUE(s.should_yield(pic));
    s.release(pic);
    x.join();
    ASSERT_EQ(s.holder(), other);
    s.release(other);
    s.leave(other);
    s.leave(pic);
  }
}

ARCJET_TEST(v07_vision_and_a_writer_alternate_launch_by_launch) {
  // A writer gives the turn away after every burst, so more than one launch per turn would take more
  // than half of the engine from it.
  EngineScheduler s(EngineScheduler::Config{});
  const uint64_t pic = admit(s), chat = admit(s);
  std::atomic<bool> stop{false};
  int bursts = 0;
  std::thread writer([&] {
    while (!stop && s.acquire(chat, Work::Decode, 0u, [&] { return !stop.load(); }, 5ms)) {
      std::this_thread::sleep_for(30ms);
      ++bursts;
      s.release(chat);
      std::this_thread::sleep_for(2ms);  // writes to its client: the picture has the turn by then
    }
  });
  ASSERT_TRUE(s.acquire(pic, Work::Vision, 0u, nullptr, 5ms));
  const int launches = 12;
  for (int i = 0; i < launches; ++i) {
    std::this_thread::sleep_for(45ms);
    if (s.should_yield(pic)) {
      s.release(pic);
      ASSERT_TRUE(s.acquire(pic, Work::Vision, 0u, nullptr, 5ms));
    }
  }
  s.release(pic);
  stop = true;
  writer.join();
  s.leave(pic);
  s.leave(chat);
  ASSERT_TRUE(bursts >= 9);  // 12 on a quiet machine; turns of 100 ms would give 6
}

ARCJET_TEST(v07_a_picture_prompt_never_keeps_the_turn_from_a_writer) {
  // 1,038 tokens left of a Full HD picture's prompt: as text they run in one go, as a picture they
  // give way after every step, in chunks of the contended size.
  for (const bool pictures : {false, true}) {
    EngineScheduler s(cfg());
    const uint64_t read = admit(s), chat = admit(s);
    if (pictures) s.mark_picture_prompt(read);
    ASSERT_TRUE(s.acquire(chat, Work::Decode, 0u, nullptr, 5ms));
    s.release(chat);
    ASSERT_TRUE(s.acquire(read, Work::Prefill, 1038u, nullptr, 5ms));
    Waiter w;
    w.start(s, chat, Work::Decode, 0u);
    wait_until([&] { return s.stats().waiting_turn == 1u; });
    std::this_thread::sleep_for(20ms);
    s.note(read, Work::Prefill, 1038u);
    ASSERT_EQ(s.should_yield(read), pictures);
    ASSERT_EQ(s.recommended_prefill_chunk(1024u), pictures ? 512u : 1024u);
    s.note(read, Work::Prefill, 200u);  // the last few hundred tokens finish
    ASSERT_TRUE(!s.should_yield(read));
    s.release(read);
    w.join();
    s.release(chat);
    s.leave(chat);
    s.leave(read);
  }
}

namespace {

struct HermeticSchedEnvGuard {
  struct Saved {
    const char* name;
    bool present = false;
    std::string val;
  };
  Saved vars[3] = {
      {"ARCJET_SCHED_CHUNK_STICKY", false, {}},
      {"ARCJET_SCHED_AGING_SKIPS", false, {}},
      {"ARCJET_SCHED_TTFT_BOOST", false, {}},
  };
  HermeticSchedEnvGuard() {
    for (auto& v : vars) {
      if (const char* raw = std::getenv(v.name)) {
        v.present = true;
        v.val = raw;
      }
      unsetenv(v.name);
    }
  }
  ~HermeticSchedEnvGuard() {
    for (const auto& v : vars) {
      if (v.present) {
        setenv(v.name, v.val.c_str(), 1);
      } else {
        unsetenv(v.name);
      }
    }
  }
};

struct ChurnWaveSimMetrics {
  uint64_t prefiller_switches = 0;
  uint64_t mid_chunk_prefiller_preemptions = 0;
  uint64_t decode_steps_during_long_prefill = 0;
  uint64_t max_long_slices_without_decode = 0;
  uint64_t long_slices_before_all_mediums_done = 0;
  double short_prefill_done_ms[3] = {0.0, 0.0, 0.0};
  double short_ttft_ms[3] = {0.0, 0.0, 0.0};
  double med_ttft_ms[3] = {0.0, 0.0, 0.0};
  double long_ttft_ms[3] = {0.0, 0.0, 0.0};
  double median_ttft_ms = 0.0;
};

ChurnWaveSimMetrics run_9agent_churn_wave_sim(EngineScheduler::Config c) {
  HermeticSchedEnvGuard env_guard;
  // 1:100 scaled wall clock of NAS churn-soak wave (9 agents: 3 short 390 tok, 3 medium 2145 tok,
  // 3 long 8420 tok; 512-tok chunks executed as 5 layer-group slices of 8 layers each).
  c.max_active = 12u;
  c.max_batch = 12u;
  c.batch_enabled = true;
  c.batch_coalesce_ms = 1u;
  c.prefill_share = 0.5;
  c.short_prompt_tokens = 2048u;
  c.decode_slice_ms = 8u;
  c.contended_decode_slice_ms = 2u;
  c.contended_prefill_chunk_tokens = 512u;

  EngineScheduler s(c);

  // Interleaved (short, medium, long) x 3 arrival order matching churn-soak Wave 0..7.
  constexpr int kAgents = 9;
  const uint32_t prompt_tokens[kAgents] = {
      390u, 2145u, 8420u,
      390u, 2145u, 8420u,
      390u, 2145u, 8420u,
  };
  const int tier_of[kAgents] = {0, 1, 2, 0, 1, 2, 0, 1, 2};  // 0=short, 1=med, 2=long
  const int idx_in_tier[kAgents] = {0, 0, 0, 1, 1, 1, 2, 2, 2};

  uint64_t ids[kAgents] = {};
  for (int k = 0; k < kAgents; ++k) {
    ids[k] = admit(s);
  }

  // Hold the turn with a gatekeeper until all 9 agents have entered Work::Admit and queued for
  // Work::Prefill so the wave start is 100% deterministic across runs.
  const uint64_t starter = admit(s);
  (void)s.acquire(starter, Work::Admit, 0u, nullptr, 2ms);

  std::mutex sim_mu;
  uint64_t last_prefill_agent = 0u;
  uint32_t agent_layer_slice[kAgents] = {};
  uint32_t agent_left[kAgents] = {};
  for (int k = 0; k < kAgents; ++k) agent_left[k] = prompt_tokens[k];
  int mediums_prefill_done = 0;
  int longs_prefill_done = 0;
  bool any_long_started_nonshort = false;
  uint64_t cur_long_slices_since_decode = 0u;

  ChurnWaveSimMetrics m{};
  std::atomic<int> ready_admit{0};
  std::atomic<bool> all_ttft_done{false};
  std::atomic<int> ttft_count{0};
  const auto t0 = EngineScheduler::Clock::now();
  auto now_ms = [&]() {
    return std::chrono::duration<double, std::milli>(EngineScheduler::Clock::now() - t0).count();
  };

  std::vector<std::thread> threads;
  threads.reserve(kAgents);
  for (int k = 0; k < kAgents; ++k) {
    threads.emplace_back([&, k] {
      const uint64_t id = ids[k];
      ready_admit.fetch_add(1);
      // 1. Admit + prefill_begin
      (void)s.acquire(id, Work::Admit, 0u, nullptr, 2ms);
      // 2. Exact HttpServer::EngineSeq::prefill loop with 5 x 8-layer slices per 512-tok chunk.
      uint32_t left = prompt_tokens[k];
      uint32_t layer_slice = 0u;
      while (left > 0u) {
        s.note(id, Work::Prefill, left);
        if (s.should_yield(id)) {
          s.release(id);
          (void)s.acquire(id, Work::Prefill, left, nullptr, 2ms);
        }
        {
          std::lock_guard<std::mutex> lk(sim_mu);
          if (last_prefill_agent != 0u && last_prefill_agent != static_cast<uint64_t>(k + 1)) {
            const size_t prev_k = static_cast<size_t>(last_prefill_agent - 1u);
            if (agent_left[prev_k] > 0u) {
              ++m.prefiller_switches;
              if (agent_layer_slice[prev_k] > 0u) {
                ++m.mid_chunk_prefiller_preemptions;
              }
            }
          }
          last_prefill_agent = static_cast<uint64_t>(k + 1);
          if (tier_of[k] == 2 && mediums_prefill_done < 3) {
            ++m.long_slices_before_all_mediums_done;
          }
          if (tier_of[k] == 2 && left > c.short_prompt_tokens) {
            any_long_started_nonshort = true;
            ++cur_long_slices_since_decode;
            m.max_long_slices_without_decode =
                std::max(m.max_long_slices_without_decode, cur_long_slices_since_decode);
          }
        }
        std::this_thread::sleep_for(3ms);  // ~280-300 ms NAS 8-layer prefill slice at 1:100 scale
        ++layer_slice;
        if (layer_slice == 5u) {
          layer_slice = 0u;
          const uint32_t chunk = std::min<uint32_t>(left, s.recommended_prefill_chunk(512u));
          left -= chunk;
        }
        {
          std::lock_guard<std::mutex> lk(sim_mu);
          agent_layer_slice[k] = layer_slice;
          agent_left[k] = left;
          if (left == 0u) {
            if (tier_of[k] == 0) m.short_prefill_done_ms[idx_in_tier[k]] = now_ms();
            if (tier_of[k] == 1) ++mediums_prefill_done;
            if (tier_of[k] == 2) ++longs_prefill_done;
          }
        }
      }

      // Transition to Decode and release turn before SSE response head write
      // (exact HttpServer::handle_chat_completions lines 3504 & 4754).
      s.note(id, Work::Decode, 0u);
      s.release(id);
      std::this_thread::sleep_for(std::chrono::microseconds(50));

      // 3. Decode loop: emit token 0 (TTFT) and keep decoding while remaining agents finish prefill
      //    so contended prefill/decode interleaving is exercised across the entire wave.
      arcjet::GenerationRequest req;
      uint32_t emitted_total = 0u;
      while (!all_ttft_done.load(std::memory_order_acquire) || emitted_total < 6u) {
        auto g = s.decode_step_acquire(id, &req, 0.0, nullptr, 2ms);
        if (g.role == EngineScheduler::DecodeRole::Cancelled) break;
        if (g.role == EngineScheduler::DecodeRole::BatchLeader) {
          const uint32_t M = static_cast<uint32_t>(g.batch_items.size());
          std::this_thread::sleep_for(1ms);
          {
            std::lock_guard<std::mutex> lk(sim_mu);
            if (any_long_started_nonshort && longs_prefill_done < 3) {
              ++m.decode_steps_during_long_prefill;
              cur_long_slices_since_decode = 0u;
            }
          }
          std::vector<arcjet::InferenceEngine::BatchDecodeResult> res(M);
          for (uint32_t i = 0u; i < M; ++i) {
            res[i].token = arcjet::Result<uint32_t>::Ok(100u + i);
            res[i].ran_gpu_batch = (M >= 2u);
            res[i].emitted_tokens = 1u;
          }
          const bool kept = s.finish_batch(id, g.batch_items.data(), res.data(), nullptr, M, 90.0);
          if (kept) s.release(id);
        } else if (g.role == EngineScheduler::DecodeRole::BatchFollower) {
          // Delivered by BatchLeader.
        } else {
          if (emitted_total == 0u) {
            std::this_thread::sleep_for(std::chrono::microseconds(100));  // ~3 ms prefill logits sample
          } else {
            std::this_thread::sleep_for(1ms);
          }
          {
            std::lock_guard<std::mutex> lk(sim_mu);
            if (any_long_started_nonshort && longs_prefill_done < 3) {
              ++m.decode_steps_during_long_prefill;
              cur_long_slices_since_decode = 0u;
            }
          }
          s.observe_solo_decode(1u, 35.0, g.role == EngineScheduler::DecodeRole::SoloCopy,
                                g.contended_decoders);
          s.release(id);
        }
        if (emitted_total == 0u) {
          const double t_tok0 = now_ms();
          {
            std::lock_guard<std::mutex> lk(sim_mu);
            if (tier_of[k] == 0) m.short_ttft_ms[idx_in_tier[k]] = t_tok0;
            if (tier_of[k] == 1) m.med_ttft_ms[idx_in_tier[k]] = t_tok0;
            if (tier_of[k] == 2) m.long_ttft_ms[idx_in_tier[k]] = t_tok0;
          }
          if (ttft_count.fetch_add(1) + 1 == kAgents) {
            all_ttft_done.store(true, std::memory_order_release);
          }
        }
        ++emitted_total;
        std::this_thread::sleep_for(std::chrono::microseconds(100));  // SSE flush outside turn
      }

      (void)s.acquire(id, Work::Finish, 0u, nullptr, 2ms);
      s.release(id);
      s.leave(id);
    });
  }

  wait_until([&] { return ready_admit.load() == kAgents && s.stats().waiting_turn == 9u; });
  s.release(starter);
  s.leave(starter);

  for (auto& t : threads) t.join();

  std::vector<double> all_ttfts;
  for (int i = 0; i < 3; ++i) {
    all_ttfts.push_back(m.short_ttft_ms[i]);
    all_ttfts.push_back(m.med_ttft_ms[i]);
    all_ttfts.push_back(m.long_ttft_ms[i]);
  }
  std::sort(all_ttfts.begin(), all_ttfts.end());
  m.median_ttft_ms = all_ttfts[4];
  return m;
}

}  // namespace

ARCJET_TEST(v20_s2_churn_soak_9agent_wave_no_mid_chunk_thrash_or_ttft_convoy) {
  EngineScheduler::Config old_cfg{};
  old_cfg.chunk_sticky = false;
  old_cfg.aging_skips = 2u;
  old_cfg.ttft_first_token_boost = false;
  const ChurnWaveSimMetrics old_m = run_9agent_churn_wave_sim(old_cfg);

  const ChurnWaveSimMetrics cur = run_9agent_churn_wave_sim(EngineScheduler::Config{});
  std::printf(
      "[v20-s2-sim OLD] prefiller_switches=%llu mid_chunk_preemptions=%llu "
      "long_slices_before_meds=%llu decode_steps_during_longs=%llu max_long_slices_no_decode=%llu\n"
      "  short_prefill_done=[%.1f, %.1f, %.1f] short_ttft=[%.1f, %.1f, %.1f]\n"
      "  med_ttft=[%.1f, %.1f, %.1f] long_ttft=[%.1f, %.1f, %.1f] median_ttft=%.1f\n",
      static_cast<unsigned long long>(old_m.prefiller_switches),
      static_cast<unsigned long long>(old_m.mid_chunk_prefiller_preemptions),
      static_cast<unsigned long long>(old_m.long_slices_before_all_mediums_done),
      static_cast<unsigned long long>(old_m.decode_steps_during_long_prefill),
      static_cast<unsigned long long>(old_m.max_long_slices_without_decode),
      old_m.short_prefill_done_ms[0], old_m.short_prefill_done_ms[1], old_m.short_prefill_done_ms[2],
      old_m.short_ttft_ms[0], old_m.short_ttft_ms[1], old_m.short_ttft_ms[2],
      old_m.med_ttft_ms[0], old_m.med_ttft_ms[1], old_m.med_ttft_ms[2],
      old_m.long_ttft_ms[0], old_m.long_ttft_ms[1], old_m.long_ttft_ms[2],
      old_m.median_ttft_ms);
  std::printf(
      "[v20-s2-sim NEW] prefiller_switches=%llu mid_chunk_preemptions=%llu "
      "long_slices_before_meds=%llu decode_steps_during_longs=%llu max_long_slices_no_decode=%llu\n"
      "  short_prefill_done=[%.1f, %.1f, %.1f] short_ttft=[%.1f, %.1f, %.1f]\n"
      "  med_ttft=[%.1f, %.1f, %.1f] long_ttft=[%.1f, %.1f, %.1f] median_ttft=%.1f\n",
      static_cast<unsigned long long>(cur.prefiller_switches),
      static_cast<unsigned long long>(cur.mid_chunk_prefiller_preemptions),
      static_cast<unsigned long long>(cur.long_slices_before_all_mediums_done),
      static_cast<unsigned long long>(cur.decode_steps_during_long_prefill),
      static_cast<unsigned long long>(cur.max_long_slices_without_decode),
      cur.short_prefill_done_ms[0], cur.short_prefill_done_ms[1], cur.short_prefill_done_ms[2],
      cur.short_ttft_ms[0], cur.short_ttft_ms[1], cur.short_ttft_ms[2],
      cur.med_ttft_ms[0], cur.med_ttft_ms[1], cur.med_ttft_ms[2],
      cur.long_ttft_ms[0], cur.long_ttft_ms[1], cur.long_ttft_ms[2],
      cur.median_ttft_ms);

  // Sanity-check OLD baseline reproduced both bugs (mid-chunk thrashing + 3-way short TTFT convoy).
  ASSERT_TRUE(old_m.mid_chunk_prefiller_preemptions >= 50u);
  ASSERT_TRUE(old_m.long_slices_before_all_mediums_done > 0u);

  // 1. Zero mid-chunk prefiller-to-prefiller preemptions and all 3 medium prompts finish before longs!
  ASSERT_EQ(cur.mid_chunk_prefiller_preemptions, uint64_t(0));
  ASSERT_EQ(cur.long_slices_before_all_mediums_done, uint64_t(0));

  // 2. Break the 3-way short-prompt TTFT convoy: Short #1 emits token 0 well before Short #2/#3
  //    finish prefill, and Short #2 emits token 0 before Short #3 finishes prefill!
  std::vector<double> s_done = {cur.short_prefill_done_ms[0], cur.short_prefill_done_ms[1],
                                cur.short_prefill_done_ms[2]};
  std::vector<double> s_ttft = {cur.short_ttft_ms[0], cur.short_ttft_ms[1], cur.short_ttft_ms[2]};
  std::sort(s_done.begin(), s_done.end());
  std::sort(s_ttft.begin(), s_ttft.end());
  ASSERT_TRUE(s_ttft[0] < s_done[1]);
  ASSERT_TRUE(s_ttft[1] < s_done[2]);

  // 3. Total prefiller switches drop dramatically (> 60% reduction) and median TTFT drops sharply.
  ASSERT_TRUE(cur.prefiller_switches * 100u < old_m.prefiller_switches * 40u);
  ASSERT_TRUE(cur.prefiller_switches <= 25u);
  ASSERT_TRUE(cur.median_ttft_ms < old_m.median_ttft_ms * 0.85);

  // 4. Decode steps interleave smoothly between 8-layer slices during long prefills (zero starvation).
  ASSERT_TRUE(cur.decode_steps_during_long_prefill >= 25u);
  ASSERT_TRUE(cur.max_long_slices_without_decode <= 4u);
}

ARCJET_TEST(v20_s2_long_prompt_ages_cleanly_under_sustained_medium_arrivals) {
  HermeticSchedEnvGuard env_guard;
  // Continuous waves of medium prompts (3072 tok = 6 chunks x 5 slices; 2 non-short chunks each)
  // arrive while a long prompt (8420 tok) waits. The long prompt MUST age at clean 512-tok chunk
  // boundaries (zero mid-chunk prefiller preemptions) and make steady forward chunk progress
  // BEFORE the medium arrival stream finishes!
  EngineScheduler::Config c{};
  c.max_active = 12u;
  c.short_prompt_tokens = 2048u;
  c.aging_skips = 6u;
  c.chunk_sticky = true;
  EngineScheduler s(c);

  std::mutex mu;
  uint64_t last_prefiller = 0u;
  std::map<uint64_t, uint32_t> slice_pos;
  std::map<uint64_t, uint32_t> rem_tok;
  uint64_t mid_chunk_preemptions = 0u;
  uint32_t long_chunks_completed_during_mediums = 0u;
  std::atomic<int> active_mediums{0};

  auto run_prefill = [&](uint64_t id, uint32_t total_tokens, bool is_long) {
    (void)s.acquire(id, Work::Admit, 0u, nullptr, 2ms);
    {
      std::lock_guard<std::mutex> lk(mu);
      rem_tok[id] = total_tokens;
      slice_pos[id] = 0u;
    }
    uint32_t left = total_tokens;
    uint32_t layer_slice = 0u;
    while (left > 0u) {
      s.note(id, Work::Prefill, left);
      if (s.should_yield(id)) {
        s.release(id);
        (void)s.acquire(id, Work::Prefill, left, nullptr, 2ms);
      }
      {
        std::lock_guard<std::mutex> lk(mu);
        if (last_prefiller != 0u && last_prefiller != id && rem_tok[last_prefiller] > 0u &&
            slice_pos[last_prefiller] > 0u) {
          ++mid_chunk_preemptions;
        }
        last_prefiller = id;
      }
      std::this_thread::sleep_for(std::chrono::microseconds(600));
      ++layer_slice;
      if (layer_slice == 5u) {
        layer_slice = 0u;
        const uint32_t chunk = std::min<uint32_t>(left, 512u);
        left -= chunk;
        if (is_long && active_mediums.load(std::memory_order_acquire) > 0) {
          std::lock_guard<std::mutex> lk(mu);
          ++long_chunks_completed_during_mediums;
        }
      }
      {
        std::lock_guard<std::mutex> lk(mu);
        slice_pos[id] = layer_slice;
        rem_tok[id] = left;
      }
    }
    s.note(id, Work::Decode, 0u);
    s.release(id);
    s.leave(id);
  };

  const uint64_t long_id = admit(s);
  constexpr int kMediums = 10;
  active_mediums.store(kMediums, std::memory_order_release);

  std::thread t_long([&] { run_prefill(long_id, 8420u, /*is_long=*/true); });

  // Maintain 2 concurrent medium prefillers arriving continuously across 10 medium requests.
  std::atomic<int> next_med{0};
  std::vector<std::thread> med_workers;
  for (int w = 0; w < 2; ++w) {
    med_workers.emplace_back([&] {
      for (;;) {
        const int idx = next_med.fetch_add(1);
        if (idx >= kMediums) break;
        const uint64_t mid = admit(s);
        run_prefill(mid, 3072u, /*is_long=*/false);
        active_mediums.fetch_sub(1, std::memory_order_acq_rel);
      }
    });
  }
  for (auto& mw : med_workers) mw.join();
  t_long.join();

  ASSERT_EQ(mid_chunk_preemptions, uint64_t(0));
  // 10 mediums x 2 non-short chunks = 20 non-short chunks; with aging_skips = 6, the long prompt
  // MUST age in and complete >= 2 full 512-tok chunks while mediums are still active!
  ASSERT_TRUE(long_chunks_completed_during_mediums >= 2u);
}

ARCJET_TEST(v20_s2_continuous_short_arrivals_with_ttft_boost_never_starve_existing_decoder) {
  HermeticSchedEnvGuard env_guard;
  // Even with batching disabled (SoloMtp), a continuous stream of short prompts that each use
  // their one-shot ttft_pending token-0 boost MUST NOT reset consecutive_short_prefills_ or starve
  // an already-decoding background stream D0!
  EngineScheduler::Config c{};
  c.batch_enabled = false;
  c.short_prompt_tokens = 2048u;
  c.max_consecutive_short_prefills = 2u;
  EngineScheduler s(c);

  const uint64_t d_bg = admit(s);
  ASSERT_TRUE(s.acquire(d_bg, Work::Decode, 0u, nullptr, 2ms));
  s.observe_solo_decode(1u, 25.0, false, 1u);
  s.release(d_bg);

  const uint64_t hold = admit(s);
  ASSERT_TRUE(s.acquire(hold, Work::Admit, 0u, nullptr, 2ms));

  arcjet::GenerationRequest req;
  std::atomic<int> seq_ev{0};
  std::atomic<int> bg_ran_at{-1};
  std::thread t_bg([&] {
    auto g = s.decode_step_acquire(d_bg, &req, 0.0, nullptr, 2ms);
    ASSERT_TRUE(g.holding_turn);
    bg_ran_at.store(seq_ev.fetch_add(1));
    s.observe_solo_decode(1u, 25.0, false, g.contended_decoders);
    s.release(d_bg);
  });
  wait_until([&] { return s.stats().waiting_turn == 1u; });

  uint64_t sids[4] = {admit(s), admit(s), admit(s), admit(s)};
  std::atomic<int> prefill_ev[4];
  for (int i = 0; i < 4; ++i) prefill_ev[i].store(-1);
  std::vector<std::thread> sthreads;
  for (int i = 0; i < 4; ++i) {
    sthreads.emplace_back([&, i] {
      const uint64_t id = sids[i];
      // Start directly in Prefill (already past Admit) so all 4 short prefills compete with d_bg.
      ASSERT_TRUE(s.acquire(id, Work::Prefill, 390u, nullptr, 2ms));
      prefill_ev[i].store(seq_ev.fetch_add(1));
      s.note(id, Work::Decode, 0u);
      // Emit token 0 under ttft_pending boost WITHOUT releasing turn first!
      auto g = s.decode_step_acquire(id, &req, 0.0, nullptr, 2ms);
      ASSERT_TRUE(g.holding_turn);
      s.observe_solo_decode(1u, 3.0, false, g.contended_decoders);
      s.release(id);
      s.leave(id);
    });
  }
  wait_until([&] { return s.stats().waiting_turn == 5u; });

  s.release(hold);
  s.leave(hold);

  t_bg.join();
  for (auto& t : sthreads) t.join();
  s.leave(d_bg);

  // At most 2 short prefills (plus their solo token-0 boosts) could run before d_bg got its turn!
  int shorts_before_bg = 0;
  for (int i = 0; i < 4; ++i) {
    ASSERT_TRUE(prefill_ev[i].load() >= 0);
    if (prefill_ev[i].load() < bg_ran_at.load()) ++shorts_before_bg;
  }
  ASSERT_EQ(shorts_before_bg, 2);
}

ARCJET_TEST(v20_s2_env_kill_switches_toggle_old_and_new_modes_for_nas_ab) {
  struct EnvGuard {
    ~EnvGuard() {
      unsetenv("ARCJET_SCHED_CHUNK_STICKY");
      unsetenv("ARCJET_SCHED_AGING_SKIPS");
      unsetenv("ARCJET_SCHED_TTFT_BOOST");
    }
  } guard;

  unsetenv("ARCJET_SCHED_CHUNK_STICKY");
  unsetenv("ARCJET_SCHED_AGING_SKIPS");
  unsetenv("ARCJET_SCHED_TTFT_BOOST");
  {
    EngineScheduler def_sched(EngineScheduler::Config{});
    const auto c = def_sched.config();
    ASSERT_TRUE(c.chunk_sticky);
    ASSERT_TRUE(c.ttft_first_token_boost);
    ASSERT_EQ(c.aging_skips, 8u);
  }

  // NAS 'O' arm override: disable sticky chunk + TTFT boost, restore aging_skips=2.
  setenv("ARCJET_SCHED_CHUNK_STICKY", "0", 1);
  setenv("ARCJET_SCHED_AGING_SKIPS", "2", 1);
  setenv("ARCJET_SCHED_TTFT_BOOST", "false", 1);
  {
    EngineScheduler old_sched(EngineScheduler::Config{});
    const auto c = old_sched.config();
    ASSERT_TRUE(!c.chunk_sticky);
    ASSERT_TRUE(!c.ttft_first_token_boost);
    ASSERT_EQ(c.aging_skips, 2u);
  }

  // Out-of-range / invalid values clamp or preserve defaults cleanly without crashing.
  setenv("ARCJET_SCHED_CHUNK_STICKY", "bogus", 1);
  setenv("ARCJET_SCHED_AGING_SKIPS", "0", 1);
  setenv("ARCJET_SCHED_TTFT_BOOST", "on", 1);
  {
    EngineScheduler clamped_sched(EngineScheduler::Config{});
    const auto c = clamped_sched.config();
    ASSERT_TRUE(c.chunk_sticky);
    ASSERT_TRUE(c.ttft_first_token_boost);
    ASSERT_EQ(c.aging_skips, 1u);
  }

  // Programmatic Config{aging_skips = 0, vision_aging_skips = 0} also clamps safely to >= 1.
  unsetenv("ARCJET_SCHED_CHUNK_STICKY");
  unsetenv("ARCJET_SCHED_AGING_SKIPS");
  unsetenv("ARCJET_SCHED_TTFT_BOOST");
  {
    EngineScheduler::Config zero_cfg{};
    zero_cfg.aging_skips = 0u;
    zero_cfg.vision_aging_skips = 0u;
    EngineScheduler zero_sched(zero_cfg);
    ASSERT_EQ(zero_sched.config().aging_skips, 1u);
    ASSERT_EQ(zero_sched.config().vision_aging_skips, 1u);
  }
}

ARCJET_TEST(v20_s2_vision_gets_launch_every_chunk_against_32k_prefill_zero_mid_chunk_preempt) {
  // Regression test for [MAJ-1]: under default EngineScheduler::Config{} (aging_skips = 8,
  // vision_aging_skips = 1, chunk_sticky = true), Work::Vision MUST receive an encoder turn
  // every 1-2 completed 512-tok chunks (NOT every 8 chunks = 40 slices!) against a 32K prefiller,
  // while causing ZERO mid-chunk prefiller preemptions!
  HermeticSchedEnvGuard env_guard;
  EngineScheduler::Config c{};
  c.vision_slice_ms = 2u;
  EngineScheduler s(c);
  ASSERT_EQ(s.config().aging_skips, 8u);
  ASSERT_EQ(s.config().vision_aging_skips, 1u);
  ASSERT_TRUE(s.config().chunk_sticky);

  const uint64_t p_long = admit(s);
  const uint64_t pic = admit(s);
  ASSERT_TRUE(s.acquire(p_long, Work::Admit, 0u, nullptr, 2ms));

  std::mutex mu;
  uint32_t cur_layer_slice = 0u;
  uint32_t chunks_since_vision = 0u;
  uint32_t max_chunks_between_vision = 0u;
  uint32_t mid_chunk_vision_preemptions = 0u;
  std::atomic<uint32_t> vision_launches{0u};
  std::atomic<bool> vision_waiting_started{false};
  std::atomic<bool> done{false};

  std::thread t_pic([&] {
    while (!done.load(std::memory_order_acquire) && vision_launches.load() < 6u) {
      vision_waiting_started.store(true, std::memory_order_release);
      if (!s.acquire(pic, Work::Vision, 0u, [&] { return !done.load(); }, 2ms)) break;
      {
        std::lock_guard<std::mutex> lk(mu);
        if (cur_layer_slice > 0u) ++mid_chunk_vision_preemptions;
        max_chunks_between_vision = std::max(max_chunks_between_vision, chunks_since_vision);
        chunks_since_vision = 0u;
      }
      vision_launches.fetch_add(1u);
      std::this_thread::sleep_for(3ms);  // >= vision_slice_ms (2 ms): one encoder launch
      (void)s.should_yield(pic);
      s.release(pic);
    }
    s.leave(pic);
  });

  wait_until([&] { return vision_waiting_started.load() && s.stats().waiting_turn == 1u; });

  uint32_t left = 32768u;
  uint32_t layer_slice = 0u;
  // Run 8 chunks (40 slices) of the 32K prefiller while Work::Vision competes for launches.
  for (uint32_t total_slices = 0u; total_slices < 40u && left > 0u; ++total_slices) {
    s.note(p_long, Work::Prefill, left);
    if (s.should_yield(p_long)) {
      s.release(p_long);
      ASSERT_TRUE(s.acquire(p_long, Work::Prefill, left, nullptr, 2ms));
    }
    std::this_thread::sleep_for(1ms);
    ++layer_slice;
    if (layer_slice == 5u) {
      layer_slice = 0u;
      left -= 512u;
      std::lock_guard<std::mutex> lk(mu);
      cur_layer_slice = 0u;
      if (vision_launches.load() < 6u) ++chunks_since_vision;
    } else {
      std::lock_guard<std::mutex> lk(mu);
      cur_layer_slice = layer_slice;
    }
  }
  done.store(true, std::memory_order_release);
  s.release(p_long);
  s.leave(p_long);
  t_pic.join();

  // Zero mid-chunk preemptions, >= 6 Vision launches across 8 chunks (every 1-2 chunks, NEVER 8!).
  ASSERT_EQ(mid_chunk_vision_preemptions, 0u);
  ASSERT_TRUE(vision_launches.load() >= 6u);
  ASSERT_TRUE(max_chunks_between_vision <= 2u);
}

ARCJET_TEST(v20_s2_continuous_100pct_cached_ttft_boosts_never_starve_existing_decoder) {
  // Regression test for [MAJ-3]: 100%-prefix-cached requests transition directly from
  // Work::Admit -> note(Work::Decode, 0) without ever entering Work::Prefill (so
  // consecutive_short_prefills_ stays 0). Both Solo and M=2 Batched streams of 100%-cached
  // requests MUST be bounded by consecutive_ttft_boosts_ <= max_consecutive_short_prefills (2)
  // so an already-decoding background stream D_bg is NEVER starved!
  HermeticSchedEnvGuard env_guard;

  // 1. Solo mode (batch_enabled = false): 5 concurrent 100%-cached requests vs waiting D_bg.
  {
    EngineScheduler::Config c{};
    c.batch_enabled = false;
    c.max_consecutive_short_prefills = 2u;
    EngineScheduler s(c);

    const uint64_t d_bg = admit(s);
    ASSERT_TRUE(s.acquire(d_bg, Work::Decode, 0u, nullptr, 2ms));
    s.observe_solo_decode(1u, 25.0, false, 1u);
    s.release(d_bg);

    // Pre-stage 5 100%-cached requests through Admit -> note(Decode, 0) -> release so all 5
    // have ttft_pending == true and race directly against d_bg in decode_step_acquire!
    uint64_t cids[5] = {};
    for (int i = 0; i < 5; ++i) {
      cids[i] = admit(s);
      ASSERT_TRUE(s.acquire(cids[i], Work::Admit, 0u, nullptr, 2ms));
      s.note(cids[i], Work::Decode, 0u);  // left == 0 (100% cache hit -> skips Work::Prefill!)
      s.release(cids[i]);
    }

    const uint64_t hold = admit(s);
    ASSERT_TRUE(s.acquire(hold, Work::Admit, 0u, nullptr, 2ms));

    arcjet::GenerationRequest req;
    std::atomic<int> step_order{0};
    std::atomic<int> bg_order{-1};
    std::thread t_bg([&] {
      auto g = s.decode_step_acquire(d_bg, &req, 0.0, nullptr, 2ms);
      ASSERT_TRUE(g.holding_turn);
      bg_order.store(step_order.fetch_add(1));
      s.observe_solo_decode(1u, 25.0, false, g.contended_decoders);
      s.release(d_bg);
    });
    wait_until([&] { return s.stats().waiting_turn == 1u; });

    std::atomic<int> cached_order[5];
    for (int i = 0; i < 5; ++i) cached_order[i].store(-1);
    std::vector<std::thread> cthreads;
    for (int i = 0; i < 5; ++i) {
      cthreads.emplace_back([&, i] {
        auto g = s.decode_step_acquire(cids[i], &req, 0.0, nullptr, 2ms);
        ASSERT_TRUE(g.holding_turn);
        cached_order[i].store(step_order.fetch_add(1));
        s.observe_solo_decode(1u, 3.0, false, g.contended_decoders);
        s.release(cids[i]);
        s.leave(cids[i]);
      });
    }
    wait_until([&] { return s.stats().waiting_turn == 6u; });

    s.release(hold);
    s.leave(hold);

    t_bg.join();
    for (auto& ct : cthreads) ct.join();
    s.leave(d_bg);

    int boosts_before_bg = 0;
    for (int i = 0; i < 5; ++i) {
      ASSERT_TRUE(cached_order[i].load() >= 0);
      if (cached_order[i].load() < bg_order.load()) ++boosts_before_bg;
    }
    // At most max_consecutive_short_prefills (2) 100%-cached token-0 boosts before D_bg runs!
    ASSERT_EQ(boosts_before_bg, 2);
  }

  // 2. Direct Admit -> note(Decode, 0) -> decode_step_acquire WITHOUT releasing turn:
  //    Once consecutive_ttft_boosts_ hits 2, the 3rd 100%-cached holder MUST yield in
  //    decode_step_acquire to waiting D_bg rather than keeping a 400 ms decode slice!
  {
    EngineScheduler::Config c{};
    c.batch_enabled = false;
    c.max_consecutive_short_prefills = 2u;
    EngineScheduler s(c);

    const uint64_t d_bg = admit(s);
    ASSERT_TRUE(s.acquire(d_bg, Work::Decode, 0u, nullptr, 2ms));
    s.observe_solo_decode(1u, 25.0, false, 1u);
    s.release(d_bg);

    const uint64_t hold = admit(s);
    ASSERT_TRUE(s.acquire(hold, Work::Admit, 0u, nullptr, 2ms));

    arcjet::GenerationRequest req;
    std::atomic<bool> bg_done{false};
    std::thread t_bg([&] {
      auto g = s.decode_step_acquire(d_bg, &req, 0.0, nullptr, 2ms);
      ASSERT_TRUE(g.holding_turn);
      s.observe_solo_decode(1u, 25.0, false, g.contended_decoders);
      bg_done.store(true, std::memory_order_release);
      s.release(d_bg);
    });
    wait_until([&] { return s.stats().waiting_turn == 1u; });
    s.release(hold);
    s.leave(hold);

    // Wait: D_bg is waking up; run 2 pre-staged cached boosts while D_bg waits behind a gate,
    // then verify a 3rd cached request holding Admit->note(Decode,0) yields to D_bg!
    t_bg.join();
    ASSERT_TRUE(bg_done.load());

    const uint64_t c1 = admit(s), c2 = admit(s), c3 = admit(s);
    ASSERT_TRUE(s.acquire(c1, Work::Admit, 0u, nullptr, 2ms));
    std::atomic<int> order{0};
    std::atomic<int> d_at{-1}, c3_at{-1};
    std::thread td2([&] {
      auto g = s.decode_step_acquire(d_bg, &req, 0.0, nullptr, 2ms);
      ASSERT_TRUE(g.holding_turn);
      d_at.store(order.fetch_add(1));
      s.observe_solo_decode(1u, 25.0, false, g.contended_decoders);
      s.release(d_bg);
    });
    wait_until([&] { return s.stats().waiting_turn == 1u; });

    // Boost #1 (c1 holds turn from Admit -> note(Decode,0) -> decode_step_acquire):
    s.note(c1, Work::Decode, 0u);
    {
      auto g1 = s.decode_step_acquire(c1, &req, 0.0, nullptr, 2ms);
      ASSERT_TRUE(g1.holding_turn);
      s.observe_solo_decode(1u, 3.0, false, g1.contended_decoders);
    }
    // Queue c2 (Admit) BEFORE releasing c1 so c2 grabs Priority-1 Admit ahead of d_bg:
    std::thread tc2([&] {
      ASSERT_TRUE(s.acquire(c2, Work::Admit, 0u, nullptr, 2ms));
      s.note(c2, Work::Decode, 0u);
      auto g2 = s.decode_step_acquire(c2, &req, 0.0, nullptr, 2ms);
      ASSERT_TRUE(g2.holding_turn);
      s.observe_solo_decode(1u, 3.0, false, g2.contended_decoders);
    });
    wait_until([&] { return s.stats().waiting_turn == 2u; });
    s.release(c1);
    s.leave(c1);
    // Join tc2 while it still holds c2's turn so Boost #2 is guaranteed recorded (boosts == 2)
    // before c3 queues Priority-1 Admit!
    tc2.join();
    ASSERT_EQ(s.holder(), c2);

    // Queue c3 (Admit) BEFORE releasing c2: c3 grabs Priority-1 Admit, calls note(Decode, 0),
    // and enters decode_step_acquire STILL HOLDING THE TURN — at consecutive_ttft_boosts_ == 2,
    // c3 MUST yield to d_bg before emitting token 0!
    std::thread tc3([&] {
      ASSERT_TRUE(s.acquire(c3, Work::Admit, 0u, nullptr, 2ms));
      s.note(c3, Work::Decode, 0u);
      auto g3 = s.decode_step_acquire(c3, &req, 0.0, nullptr, 2ms);
      ASSERT_TRUE(g3.holding_turn);
      c3_at.store(order.fetch_add(1));
      s.observe_solo_decode(1u, 3.0, false, g3.contended_decoders);
      s.release(c3);
      s.leave(c3);
    });
    wait_until([&] { return s.stats().waiting_turn == 2u; });
    s.release(c2);
    s.leave(c2);

    td2.join();
    tc3.join();
    s.leave(d_bg);

    ASSERT_EQ(d_at.load(), 0);
    ASSERT_EQ(c3_at.load(), 1);
  }

  // 3. Batched M=2 mode (max_batch = 2): pairs of ttft_pending requests batching together WITHOUT
  //    waiting D_bg MUST increment consecutive_ttft_boosts_ (and MUST NOT reset
  //    consecutive_short_prefills_), forcing D_bg into a batch/step after 2 pure-ttft_pending batches!
  {
    EngineScheduler::Config c{};
    c.batch_enabled = true;
    c.max_batch = 2u;
    c.batch_coalesce_ms = 5u;
    c.max_consecutive_short_prefills = 2u;
    EngineScheduler s(c);

    const uint64_t d_bg = admit(s);
    ASSERT_TRUE(s.acquire(d_bg, Work::Decode, 0u, nullptr, 2ms));
    s.observe_solo_decode(1u, 25.0, false, 1u);
    s.release(d_bg);

    // Pre-stage 6 100%-cached requests (3 M=2 pairs) with ttft_pending == true.
    uint64_t cids[6] = {};
    for (int i = 0; i < 6; ++i) {
      cids[i] = admit(s);
      ASSERT_TRUE(s.acquire(cids[i], Work::Admit, 0u, nullptr, 2ms));
      s.note(cids[i], Work::Decode, 0u);
      s.release(cids[i]);
    }

    const uint64_t hold = admit(s);
    ASSERT_TRUE(s.acquire(hold, Work::Admit, 0u, nullptr, 2ms));

    arcjet::GenerationRequest req;
    std::atomic<int> batch_or_step_seq{0};
    std::atomic<int> bg_done_at{-1};
    std::thread t_bg([&] {
      auto g = s.decode_step_acquire(d_bg, &req, 0.0, nullptr, 2ms);
      ASSERT_TRUE(g.role != EngineScheduler::DecodeRole::Cancelled);
      if (g.role == EngineScheduler::DecodeRole::BatchLeader) {
        const uint32_t M = static_cast<uint32_t>(g.batch_items.size());
        std::vector<arcjet::InferenceEngine::BatchDecodeResult> res(M);
        for (uint32_t k = 0; k < M; ++k) {
          res[k].token = arcjet::Result<uint32_t>::Ok(50u + k);
          res[k].ran_gpu_batch = (M >= 2u);
          res[k].emitted_tokens = 1u;
        }
        const bool kept = s.finish_batch(d_bg, g.batch_items.data(), res.data(), nullptr, M, 20.0);
        bg_done_at.store(batch_or_step_seq.fetch_add(1));
        if (kept) s.release(d_bg);
      } else if (g.role == EngineScheduler::DecodeRole::BatchFollower) {
        bg_done_at.store(batch_or_step_seq.load(std::memory_order_acquire));
      } else {
        s.observe_solo_decode(1u, 20.0, false, g.contended_decoders);
        bg_done_at.store(batch_or_step_seq.fetch_add(1));
        s.release(d_bg);
      }
    });
    wait_until([&] { return s.stats().waiting_turn == 1u; });

    std::vector<std::thread> cthreads;
    for (int i = 0; i < 6; ++i) {
      cthreads.emplace_back([&, i] {
        const uint64_t id = cids[i];
        auto g = s.decode_step_acquire(id, &req, 0.0, nullptr, 2ms);
        ASSERT_TRUE(g.role != EngineScheduler::DecodeRole::Cancelled);
        if (g.role == EngineScheduler::DecodeRole::BatchLeader) {
          const uint32_t M = static_cast<uint32_t>(g.batch_items.size());
          std::vector<arcjet::InferenceEngine::BatchDecodeResult> res(M);
          for (uint32_t k = 0; k < M; ++k) {
            res[k].token = arcjet::Result<uint32_t>::Ok(80u + k);
            res[k].ran_gpu_batch = (M >= 2u);
            res[k].emitted_tokens = 1u;
          }
          batch_or_step_seq.fetch_add(1);
          const bool kept = s.finish_batch(id, g.batch_items.data(), res.data(), nullptr, M, 20.0);
          if (kept) s.release(id);
        } else if (g.holding_turn) {
          batch_or_step_seq.fetch_add(1);
          s.observe_solo_decode(1u, 10.0, false, g.contended_decoders);
          s.release(id);
        }
        s.leave(id);
      });
    }
    wait_until([&] { return s.stats().waiting_turn == 7u; });

    s.release(hold);
    s.leave(hold);

    t_bg.join();
    for (auto& ct : cthreads) ct.join();
    s.leave(d_bg);

    // At most 2 pure-ttft_pending M=2 batches (steps 0 and 1) can complete before D_bg runs at <= 2!
    ASSERT_TRUE(bg_done_at.load() >= 0 && bg_done_at.load() <= 2);
  }
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
