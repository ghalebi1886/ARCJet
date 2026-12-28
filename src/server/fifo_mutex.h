#pragma once

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace arcjet::server {

/// Ticket 31: a mutex that hands the lock to waiters strictly in arrival order (a ticket lock).
///
/// `engine_mutex_` serializes every request on the one engine. With `std::mutex` the waiter that gets
/// the lock after an unlock is whichever thread the OS wakes, and a request that arrived later can win
/// again and again. That is harmless with one model, but with switchable models it can starve the one
/// request that needs a swap while requests for the loaded model keep arriving. FIFO bounds its wait by
/// the requests that queued before it.
///
/// Satisfies BasicLockable (use with `std::lock_guard` / `std::unique_lock`).
class FifoMutex {
 public:
  FifoMutex() = default;
  FifoMutex(const FifoMutex&) = delete;
  FifoMutex& operator=(const FifoMutex&) = delete;

  void lock() {
    std::unique_lock<std::mutex> lk(m_);
    const uint64_t my_ticket = next_ticket_++;
    cv_.wait(lk, [&] { return my_ticket == now_serving_; });
  }

  /// Takes the lock only if it is free and nobody is queued (never jumps the FIFO).
  bool try_lock() {
    std::lock_guard<std::mutex> lk(m_);
    if (next_ticket_ != now_serving_) return false;
    ++next_ticket_;
    return true;
  }

  void unlock() {
    {
      std::lock_guard<std::mutex> lk(m_);
      ++now_serving_;
    }
    cv_.notify_all();
  }

  /// Threads currently queued behind the holder (diagnostics and tests).
  size_t waiting() const {
    std::lock_guard<std::mutex> lk(m_);
    const uint64_t outstanding = next_ticket_ - now_serving_;  // holder + waiters
    return outstanding > 0 ? static_cast<size_t>(outstanding - 1) : 0u;
  }

 private:
  mutable std::mutex m_;
  std::condition_variable cv_;
  uint64_t next_ticket_ = 0;
  uint64_t now_serving_ = 0;
};

}  // namespace arcjet::server
