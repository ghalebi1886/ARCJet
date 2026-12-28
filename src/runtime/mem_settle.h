#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>

namespace arcjet::runtime {

/// Ticket 31: after a model's device memory is freed, the kernel driver (i915) may hand the pages
/// back to the system lazily, so `MemAvailable` keeps rising for a while. The next model's loader
/// checks `MemAvailable` before it allocates; loading too early would fail a switch that has room.
/// This waits (bounded) until the memory has come back, or has visibly stopped coming back.
///
/// Pure (probe and sleep are injected) so the policy is unit-testable on any host.
struct MemSettleOptions {
  uint64_t baseline_bytes = 0;        // MemAvailable measured before the memory was released
  uint64_t expected_gain_bytes = 0;   // what the release should give back (0: only wait for calm)
  uint32_t timeout_ms = 20000;        // never wait longer than this
  uint32_t poll_ms = 250;
  uint64_t calm_delta_bytes = 32ULL << 20;  // a poll that gains less than this counts as calm
  uint32_t calm_polls = 8;                  // this many calm polls in a row = it has stopped
};

enum class MemSettleReason {
  kTargetReached,  // at least 90% of the expected gain is back
  kCalm,           // memory stopped rising (the expected gain, if any, was not fully observed)
  kTimedOut,
  kUnavailable,    // the probe returned 0 (no /proc/meminfo on this host)
};

struct MemSettleResult {
  MemSettleReason reason = MemSettleReason::kUnavailable;
  uint64_t start_bytes = 0;  // first probe
  uint64_t end_bytes = 0;    // last probe
  uint64_t gain_bytes = 0;   // end - baseline (0 if negative)
  uint32_t polls = 0;
  uint32_t waited_ms = 0;
};

inline const char* to_string(MemSettleReason r) noexcept {
  switch (r) {
    case MemSettleReason::kTargetReached: return "target_reached";
    case MemSettleReason::kCalm: return "calm";
    case MemSettleReason::kTimedOut: return "timed_out";
    case MemSettleReason::kUnavailable: return "unavailable";
  }
  return "unknown";
}

inline MemSettleResult wait_for_mem_available_to_settle(
    const MemSettleOptions& o, const std::function<uint64_t()>& probe,
    const std::function<void(uint32_t /*ms*/)>& sleep_ms) {
  MemSettleResult r;
  uint64_t cur = probe();
  r.start_bytes = r.end_bytes = cur;
  if (cur == 0) {
    r.reason = MemSettleReason::kUnavailable;
    return r;
  }
  const uint64_t target = o.expected_gain_bytes - o.expected_gain_bytes / 10;  // 90%
  uint32_t calm = 0;
  for (;;) {
    r.end_bytes = cur;
    r.gain_bytes = cur > o.baseline_bytes ? cur - o.baseline_bytes : 0;
    if (o.expected_gain_bytes > 0 && r.gain_bytes >= target) {
      r.reason = MemSettleReason::kTargetReached;
      return r;
    }
    if (calm >= o.calm_polls) {
      r.reason = MemSettleReason::kCalm;
      return r;
    }
    if (r.waited_ms >= o.timeout_ms) {
      r.reason = MemSettleReason::kTimedOut;
      return r;
    }
    const uint32_t step = std::min<uint32_t>(o.poll_ms, o.timeout_ms - r.waited_ms);
    sleep_ms(step);
    r.waited_ms += step;
    ++r.polls;
    const uint64_t next = probe();
    if (next == 0) {
      r.reason = MemSettleReason::kUnavailable;
      return r;
    }
    calm = (next < cur + o.calm_delta_bytes) ? calm + 1 : 0;
    cur = next;
  }
}

}  // namespace arcjet::runtime
