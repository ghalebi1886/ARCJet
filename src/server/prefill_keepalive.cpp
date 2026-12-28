#include "prefill_keepalive.h"

#include <utility>

namespace arcjet::server {

PrefillKeepalive::PrefillKeepalive(Writer write, std::chrono::milliseconds interval,
                                   std::string head, std::string beat)
    : write_(std::move(write)),
      interval_(interval),
      head_(std::move(head)),
      beat_(std::move(beat)) {
  if (interval_.count() <= 0 || !write_) return;
  try {
    thread_ = std::thread([this] { run(); });
  } catch (...) {
    // No thread (resource limit): the request just goes without keepalives, as it did before.
  }
}

PrefillKeepalive::~PrefillKeepalive() { stop(); }

bool PrefillKeepalive::stop() noexcept {
  try {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
  } catch (...) {
    // join() can only throw on a programming error (self-join / not joinable); stay noexcept.
  }
  return head_sent();
}

void PrefillKeepalive::run() noexcept {
  try {
    std::unique_lock<std::mutex> lk(mu_);
    // Still waiting after one interval: commit the response. A request that is done before that
    // never reaches the write below, so it sends exactly the bytes it always sent.
    if (cv_.wait_for(lk, interval_, [this] { return stop_; })) return;
    lk.unlock();
    if (!write_(head_)) return;
    head_sent_.store(true, std::memory_order_release);
    for (;;) {
      if (!write_(beat_)) return;
      beats_.fetch_add(1, std::memory_order_release);
      lk.lock();
      if (cv_.wait_for(lk, interval_, [this] { return stop_; })) return;
      lk.unlock();
    }
  } catch (...) {
    // A throwing writer must never reach std::terminate: keepalive is best effort.
  }
}

}  // namespace arcjet::server
