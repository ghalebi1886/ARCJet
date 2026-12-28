// Ticket 31: the engine lock hands the engine to waiting requests in arrival order.
#include "fifo_mutex.h"
#include "test_harness.h"

#include <atomic>
#include <chrono>
#include <mutex>
#include <thread>
#include <vector>

using arcjet::server::FifoMutex;

#ifndef ASSERT_FALSE
#define ASSERT_FALSE(cond) ASSERT_TRUE(!(cond))
#endif

ARCJET_TEST(fifo_mutex_excludes_and_counts_waiters) {
  FifoMutex m;
  int counter = 0;
  std::vector<std::thread> ts;
  for (int t = 0; t < 8; ++t) {
    ts.emplace_back([&] {
      for (int i = 0; i < 2000; ++i) {
        std::lock_guard<FifoMutex> lk(m);
        ++counter;  // plain int: a broken lock shows up as a lost update (and under TSan as a race)
      }
    });
  }
  for (auto& t : ts) t.join();
  ASSERT_EQ(counter, 16000);
  ASSERT_EQ(m.waiting(), size_t(0));
}

namespace {

// True once `n` threads are queued on `m`; false after 5 s (so a broken FifoMutex fails the test
// instead of hanging the suite).
bool wait_until_queued(FifoMutex& m, size_t n) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (m.waiting() < n) {
    if (std::chrono::steady_clock::now() >= deadline) return false;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return true;
}

}  // namespace

ARCJET_TEST(fifo_mutex_serves_waiters_in_arrival_order) {
  FifoMutex m;
  std::vector<int> order;
  std::unique_lock<FifoMutex> holder(m);  // the "in-flight request"
  std::vector<std::thread> ts;
  bool all_queued = true;
  for (int id = 0; id < 6; ++id) {
    ts.emplace_back([&, id] {
      std::lock_guard<FifoMutex> lk(m);
      order.push_back(id);
    });
    // Wait until this thread is queued before starting the next one, so arrival order is known.
    if (!wait_until_queued(m, static_cast<size_t>(id + 1))) {
      all_queued = false;
      break;
    }
  }
  holder.unlock();  // always release and join before asserting: a failed assertion must not leave threads behind
  for (auto& t : ts) t.join();
  ASSERT_TRUE(all_queued);
  ASSERT_EQ(order.size(), size_t(6));
  for (int i = 0; i < 6; ++i) ASSERT_EQ(order[i], i);
}

ARCJET_TEST(fifo_mutex_late_arrival_does_not_overtake_a_queued_waiter) {
  // The starvation case behind the design: requests for the loaded model keep arriving while one
  // request for another model waits. With an unfair mutex the newcomers can win again and again.
  FifoMutex m;
  std::atomic<int> served_first{-1};
  std::unique_lock<FifoMutex> holder(m);
  std::thread waiter([&] {
    std::lock_guard<FifoMutex> lk(m);
    int expected = -1;
    served_first.compare_exchange_strong(expected, 0);
  });
  const bool waiter_queued = wait_until_queued(m, 1);
  std::thread newcomer([&] {
    std::lock_guard<FifoMutex> lk(m);
    int expected = -1;
    served_first.compare_exchange_strong(expected, 1);
  });
  const bool both_queued = waiter_queued && wait_until_queued(m, 2);
  holder.unlock();
  waiter.join();
  newcomer.join();
  ASSERT_TRUE(waiter_queued);
  ASSERT_TRUE(both_queued);
  ASSERT_EQ(served_first.load(), 0);
}

ARCJET_TEST(fifo_mutex_try_lock_only_when_free_and_nobody_queued) {
  // Ticket 32a: the server's idle work must never get ahead of a request.
  FifoMutex m;
  ASSERT_TRUE(m.try_lock());
  ASSERT_TRUE(!m.try_lock());
  std::thread waiter([&] { std::lock_guard<FifoMutex> lk(m); });
  const bool queued = wait_until_queued(m, 1);
  m.unlock();  // hands the lock to the waiter
  waiter.join();
  ASSERT_TRUE(queued);
  ASSERT_TRUE(m.try_lock());
  m.unlock();
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
