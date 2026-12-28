// Ticket 31: the bounded wait for "memory given back by the driver" after a model is unloaded.
#include <cstdint>
#include <vector>

#include "mem_settle.h"
#include "test_harness.h"

using arcjet::runtime::MemSettleOptions;
using arcjet::runtime::MemSettleReason;
using arcjet::runtime::MemSettleResult;
using arcjet::runtime::wait_for_mem_available_to_settle;

namespace {

constexpr uint64_t kMiB = 1ULL << 20;
constexpr uint64_t kGiB = 1ULL << 30;

// A scripted MemAvailable: the i-th probe returns values[min(i, last)]; sleeping is recorded.
struct Script {
  std::vector<uint64_t> values;
  size_t next = 0;
  uint64_t slept_ms = 0;
  uint64_t probe() {
    const size_t i = next < values.size() ? next : values.size() - 1;
    ++next;
    return values[i];
  }
  MemSettleResult run(const MemSettleOptions& o) {
    return wait_for_mem_available_to_settle(
        o, [this] { return probe(); }, [this](uint32_t ms) { slept_ms += ms; });
  }
};

}  // namespace

ARCJET_TEST(settle_returns_at_once_when_the_memory_is_already_back) {
  Script s{{30 * kGiB}};
  MemSettleOptions o;
  o.baseline_bytes = 9 * kGiB;
  o.expected_gain_bytes = 20 * kGiB;
  auto r = s.run(o);
  ASSERT_TRUE(r.reason == MemSettleReason::kTargetReached);
  ASSERT_EQ(r.polls, 0u);
  ASSERT_EQ(s.slept_ms, uint64_t(0));
  ASSERT_EQ(r.gain_bytes, 21 * kGiB);
}

ARCJET_TEST(settle_waits_while_the_driver_hands_memory_back_lazily) {
  Script s{{9 * kGiB, 12 * kGiB, 16 * kGiB, 20 * kGiB, 26 * kGiB, 28 * kGiB}};
  MemSettleOptions o;
  o.baseline_bytes = 9 * kGiB;
  o.expected_gain_bytes = 20 * kGiB;  // 90% = 18 GiB gain -> 27 GiB available
  auto r = s.run(o);
  ASSERT_TRUE(r.reason == MemSettleReason::kTargetReached);
  ASSERT_EQ(r.polls, 5u);          // reached on the 28 GiB reading
  ASSERT_EQ(s.slept_ms, uint64_t(5 * 250));
  ASSERT_EQ(r.end_bytes, 28 * kGiB);
}

ARCJET_TEST(settle_gives_up_once_memory_has_stopped_rising_and_says_it_fell_short) {
  Script s{{9 * kGiB, 9 * kGiB + 100 * kMiB, 9 * kGiB + 100 * kMiB}};  // only 100 MiB ever came back
  MemSettleOptions o;
  o.baseline_bytes = 9 * kGiB;
  o.expected_gain_bytes = 20 * kGiB;
  auto r = s.run(o);
  ASSERT_TRUE(r.reason == MemSettleReason::kCalm);
  ASSERT_TRUE(r.gain_bytes < 18 * kGiB);
  // One poll that still gained 100 MiB, then eight calm polls: 2.25 s, not the 20 s timeout.
  ASSERT_EQ(s.slept_ms, uint64_t(9 * 250));
  ASSERT_EQ(r.polls, 9u);
}

ARCJET_TEST(settle_a_pause_in_the_middle_does_not_end_the_wait_early) {
  std::vector<uint64_t> v = {9 * kGiB};
  for (int i = 0; i < 5; ++i) v.push_back(9 * kGiB + 10 * kMiB);   // 5 calm polls (< 8)
  v.push_back(20 * kGiB);                                          // then a big release
  v.push_back(29 * kGiB);
  Script s{v};
  MemSettleOptions o;
  o.baseline_bytes = 9 * kGiB;
  o.expected_gain_bytes = 20 * kGiB;
  auto r = s.run(o);
  ASSERT_TRUE(r.reason == MemSettleReason::kTargetReached);
}

ARCJET_TEST(settle_never_waits_longer_than_the_timeout) {
  std::vector<uint64_t> v;
  for (uint64_t i = 0; i < 1000; ++i) v.push_back(9 * kGiB + i * 100 * kMiB);  // keeps creeping up
  Script s{v};
  MemSettleOptions o;
  o.baseline_bytes = 9 * kGiB;
  o.expected_gain_bytes = 900 * kGiB;  // unreachable
  o.timeout_ms = 1000;
  o.poll_ms = 300;
  auto r = s.run(o);
  ASSERT_TRUE(r.reason == MemSettleReason::kTimedOut);
  ASSERT_EQ(r.waited_ms, 1000u);        // 300 + 300 + 300 + 100: the last sleep is clipped
  ASSERT_EQ(s.slept_ms, uint64_t(1000));
}

ARCJET_TEST(settle_without_an_expected_gain_only_waits_for_calm) {
  Script s{{9 * kGiB, 10 * kGiB, 11 * kGiB, 11 * kGiB}};
  MemSettleOptions o;
  o.baseline_bytes = 9 * kGiB;
  o.expected_gain_bytes = 0;
  auto r = s.run(o);
  ASSERT_TRUE(r.reason == MemSettleReason::kCalm);
  ASSERT_EQ(r.end_bytes, 11 * kGiB);
  ASSERT_EQ(r.polls, 2u + 8u);  // two rises, then eight calm polls
}

ARCJET_TEST(settle_reports_unavailable_when_the_host_has_no_meminfo) {
  Script s{{0}};
  auto r = s.run(MemSettleOptions{});
  ASSERT_TRUE(r.reason == MemSettleReason::kUnavailable);
  ASSERT_EQ(s.slept_ms, uint64_t(0));
  Script t{{5 * kGiB, 0}};  // probe starts failing midway
  auto q = t.run(MemSettleOptions{});
  ASSERT_TRUE(q.reason == MemSettleReason::kUnavailable);
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
