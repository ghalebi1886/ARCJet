// Ticket 24: PrefillKeepalive, the helper thread that keeps a streaming response alive while the
// request queues and the engine reads the prompt. Deterministic: every wait polls a condition with a
// generous deadline instead of assuming how fast the machine is.
#include "prefill_keepalive.h"
#include "test_harness.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

using arcjet::server::PrefillKeepalive;
using namespace std::chrono_literals;

namespace {

// A writer that records every write; the test thread reads it only through the lock.
struct RecordingWriter {
  std::mutex mu;
  std::vector<std::string> writes;
  std::atomic<int> fail_after{-1};  // -1: never fail; n: the (n+1)-th write and later fail

  bool operator()(std::string_view s) {
    std::lock_guard<std::mutex> lk(mu);
    if (fail_after.load() >= 0 && static_cast<int>(writes.size()) >= fail_after.load()) return false;
    writes.emplace_back(s);
    return true;
  }
  size_t count() {
    std::lock_guard<std::mutex> lk(mu);
    return writes.size();
  }
  std::vector<std::string> snapshot() {
    std::lock_guard<std::mutex> lk(mu);
    return writes;
  }
};

bool wait_for_count(RecordingWriter& w, size_t n, std::chrono::milliseconds limit = 20s) {
  const auto deadline = std::chrono::steady_clock::now() + limit;
  while (std::chrono::steady_clock::now() < deadline) {
    if (w.count() >= n) return true;
    std::this_thread::sleep_for(2ms);
  }
  return false;
}

}  // namespace

ARCJET_TEST(a_request_that_finishes_within_the_first_interval_sends_nothing_from_the_helper) {
  RecordingWriter w;
  PrefillKeepalive ka([&w](std::string_view s) { return w(s); }, 60s, "HEAD", "BEAT");
  std::this_thread::sleep_for(20ms);
  ASSERT_TRUE(!ka.stop());          // head was not sent, so the handler writes its own head
  ASSERT_EQ(w.count(), size_t(0));  // exact old bytes for every fast request
  ASSERT_EQ(ka.beats_sent(), uint64_t(0));
  ASSERT_TRUE(!ka.head_sent());
}

ARCJET_TEST(after_the_first_interval_it_writes_the_head_once_then_a_beat_every_interval) {
  RecordingWriter w;
  PrefillKeepalive ka([&w](std::string_view s) { return w(s); }, 10ms, "HEAD", "BEAT");
  ASSERT_TRUE(wait_for_count(w, 4));  // head + 3 beats
  ASSERT_TRUE(ka.stop());
  const auto got = w.snapshot();
  ASSERT_TRUE(got.size() >= 4);
  ASSERT_EQ(got[0], std::string("HEAD"));
  size_t heads = 0;
  for (const auto& s : got) heads += (s == "HEAD") ? 1u : 0u;
  ASSERT_EQ(heads, size_t(1));
  for (size_t i = 1; i < got.size(); ++i) ASSERT_EQ(got[i], std::string("BEAT"));
  ASSERT_EQ(ka.beats_sent(), static_cast<uint64_t>(got.size() - 1));
  ASSERT_TRUE(ka.head_sent());
}

ARCJET_TEST(stop_returns_promptly_even_with_a_very_long_interval_and_is_idempotent) {
  RecordingWriter w;
  PrefillKeepalive ka([&w](std::string_view s) { return w(s); }, 1h, "HEAD", "BEAT");
  const auto t0 = std::chrono::steady_clock::now();
  ASSERT_TRUE(!ka.stop());
  ASSERT_TRUE(!ka.stop());
  ASSERT_TRUE(std::chrono::steady_clock::now() - t0 < 10s);  // woken by the condition variable, not slept out
}

ARCJET_TEST(no_write_happens_after_stop_returns) {
  RecordingWriter w;
  PrefillKeepalive ka([&w](std::string_view s) { return w(s); }, 5ms, "HEAD", "BEAT");
  ASSERT_TRUE(wait_for_count(w, 3));
  ka.stop();
  const size_t at_stop = w.count();
  std::this_thread::sleep_for(80ms);  // 16 intervals: a thread that was still running would have written
  ASSERT_EQ(w.count(), at_stop);
}

ARCJET_TEST(a_failed_write_ends_the_helper_and_stop_still_returns) {
  RecordingWriter w;
  w.fail_after = 2;  // head + one beat go through, then the peer is "gone"
  PrefillKeepalive ka([&w](std::string_view s) { return w(s); }, 5ms, "HEAD", "BEAT");
  ASSERT_TRUE(wait_for_count(w, 2));
  std::this_thread::sleep_for(60ms);
  ASSERT_EQ(w.count(), size_t(2));  // it did not keep writing into a dead socket
  ASSERT_TRUE(ka.stop());           // the head did go out
  ASSERT_EQ(ka.beats_sent(), uint64_t(1));
}

ARCJET_TEST(a_failed_head_write_means_the_handler_still_owns_the_head) {
  RecordingWriter w;
  w.fail_after = 0;
  PrefillKeepalive ka([&w](std::string_view s) { return w(s); }, 5ms, "HEAD", "BEAT");
  std::this_thread::sleep_for(60ms);
  ASSERT_TRUE(!ka.stop());
  ASSERT_EQ(w.count(), size_t(0));
}

ARCJET_TEST(an_interval_of_zero_disables_it) {
  RecordingWriter w;
  PrefillKeepalive ka([&w](std::string_view s) { return w(s); }, 0ms, "HEAD", "BEAT");
  std::this_thread::sleep_for(30ms);
  ASSERT_TRUE(!ka.stop());
  ASSERT_EQ(w.count(), size_t(0));
}

ARCJET_TEST(a_throwing_writer_cannot_take_the_server_down) {
  std::atomic<int> calls{0};
  PrefillKeepalive ka(
      [&calls](std::string_view) -> bool {
        ++calls;
        throw std::runtime_error("boom");
      },
      5ms, "HEAD", "BEAT");
  const auto deadline = std::chrono::steady_clock::now() + 20s;
  while (calls.load() == 0 && std::chrono::steady_clock::now() < deadline) std::this_thread::sleep_for(2ms);
  ASSERT_TRUE(calls.load() >= 1);
  ASSERT_TRUE(!ka.stop());  // no std::terminate; the head never counted as sent
}

ARCJET_TEST(the_destructor_stops_the_thread) {
  RecordingWriter w;
  {
    PrefillKeepalive ka([&w](std::string_view s) { return w(s); }, 5ms, "HEAD", "BEAT");
    ASSERT_TRUE(wait_for_count(w, 2));
  }  // no explicit stop(): an early return in the handler must not leave a thread writing to a closed fd
  const size_t at_end = w.count();
  std::this_thread::sleep_for(60ms);
  ASSERT_EQ(w.count(), at_end);
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
