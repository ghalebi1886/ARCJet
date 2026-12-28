#pragma once

#include <atomic>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "ze_context.h"

namespace arcjet::runtime {

/// Per-launch GPU timing for benchmarks. While installed, every kernel launch that goes through the
/// shared launch helpers is bracketed by two global timestamps and booked under
/// "<stage>/<kernel>". Off (`installed() == nullptr`) it costs one relaxed load per launch.
/// Not for concurrent recording: one engine thread records at a time.
class LaunchProfiler {
 public:
  struct Row {
    uint32_t launches = 0;
    double us = 0.0;
  };
  struct Launch {
    const char* stage;
    std::string kernel;
    bool stamped;  // both timestamp commands were recorded
  };

  LaunchProfiler() = default;
  ~LaunchProfiler();
  LaunchProfiler(const LaunchProfiler&) = delete;
  LaunchProfiler& operator=(const LaunchProfiler&) = delete;

  Result<void> init(ZeContext* ctx, uint32_t max_launches);
  void install() noexcept;
  void uninstall() noexcept;
  static LaunchProfiler* installed() noexcept { return current_.load(std::memory_order_relaxed); }

  /// `name` must outlive the profiler (string literals).
  void set_stage(const char* name) noexcept { stage_ = name; }

#ifdef ARCJET_ENABLE_GPU
  /// The end stamp waits for all earlier work of the list, so call `end` after the launch's barrier.
  void begin(ze_command_list_handle_t cl);
  void end(ze_command_list_handle_t cl, ze_kernel_handle_t kern);
#endif

  /// Call only when no recorded list is still running. Adds up the finished launches and forgets them.
  std::map<std::string, Row> collect();
  uint32_t dropped() const noexcept { return dropped_; }
  /// Launches whose timestamps could not be recorded; they are in no row.
  uint32_t unstamped() const noexcept { return unstamped_; }

  /// Sum per "<stage>/<kernel>"; launch i has its begin and end ticks in slots[2i] and slots[2i + 1].
  /// Launches without both stamps are left out and counted in `unstamped`.
  static std::map<std::string, Row> add_up(const std::vector<Launch>& launches, const uint64_t* slots,
                                           uint64_t mask, double tick_ns, uint32_t& unstamped);

 private:
  static std::atomic<LaunchProfiler*> current_;
  [[maybe_unused]] ZeContext* ctx_ = nullptr;
  uint64_t* slots_ = nullptr;
  [[maybe_unused]] uint32_t cap_ = 0;
  uint32_t dropped_ = 0;
  uint32_t unstamped_ = 0;
  [[maybe_unused]] bool begin_ok_ = false;
  double tick_ns_ = 1.0;
  uint64_t mask_ = UINT64_MAX;
  const char* stage_ = "other";
  std::vector<Launch> launches_;
};

/// Book the following launches under `name` (no-op when no profiler is installed).
inline void profile_stage(const char* name) noexcept {
  if (auto* p = LaunchProfiler::installed()) p->set_stage(name);
}

}  // namespace arcjet::runtime
