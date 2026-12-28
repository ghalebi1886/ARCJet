#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>

namespace arcjet::server {

/// Ticket 24: keeps a STREAMING response alive while the request waits for the engine and while the
/// engine reads the prompt (prefill). A cold 200 000-token prompt takes about 12 minutes to read, and
/// until now the server sent not one byte before the first generated token; a client that gives up
/// after a few minutes of silence (Claude Code's byte watchdog, proxies, tunnels) then retried and
/// queued the same prompt a second time.
///
/// It lives in the HTTP layer and never touches the engine: one helper thread per streaming request.
///  - If the request is still waiting after `interval`, the thread writes `head` (the HTTP response head,
///    plus whatever the API sends before its first content, e.g. the OpenAI role chunk), then `beat`
///    (a keepalive frame) and `beat` again every `interval`.
///  - A request that finishes within the first `interval` never sends anything from here, so its bytes
///    are exactly what they were before this class existed.
///
/// Locking: there is no lock around the socket. The owner calls `stop()` right after prefill returns;
/// `stop()` joins the thread, so the socket has exactly one writer at any time (this thread before
/// `stop()` returns, the handler after it). `stop()` also publishes `head_sent()`, so the handler knows
/// whether it still has to write the head itself.
class PrefillKeepalive {
 public:
  using Writer = std::function<bool(std::string_view)>;  // false = the peer is gone

  /// `interval` of zero disables the keepalive (no thread is started). If the thread cannot be
  /// created the request simply goes without keepalives; it is never an error.
  PrefillKeepalive(Writer write, std::chrono::milliseconds interval, std::string head,
                   std::string beat);
  ~PrefillKeepalive();

  PrefillKeepalive(const PrefillKeepalive&) = delete;
  PrefillKeepalive& operator=(const PrefillKeepalive&) = delete;

  /// Stops the helper thread and waits for it. Idempotent; never throws. Returns `head_sent()`.
  bool stop() noexcept;

  /// True once the thread has written `head`. After `stop()` the answer is final.
  bool head_sent() const noexcept { return head_sent_.load(std::memory_order_acquire); }
  /// Keepalive frames written (not counting `head`).
  uint64_t beats_sent() const noexcept { return beats_.load(std::memory_order_acquire); }

 private:
  void run() noexcept;

  Writer write_;
  const std::chrono::milliseconds interval_;
  const std::string head_;
  const std::string beat_;

  std::mutex mu_;
  std::condition_variable cv_;
  bool stop_ = false;  // guarded by mu_

  std::atomic<bool> head_sent_{false};
  std::atomic<uint64_t> beats_{0};
  std::thread thread_;
};

}  // namespace arcjet::server
