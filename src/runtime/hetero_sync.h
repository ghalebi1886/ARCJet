#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <thread>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include "arcjet/types.h"
#include "ze_arena.h"

namespace arcjet::runtime {

/// Hardware cache-line alignment for cross-thread / CPU-GPU atomics.
inline constexpr size_t kHeteroCacheLineBytes = 64;

/// Hard footprint ceiling for the entire `HeteroSyncMailbox` in `USM_Host` (`2 MiB`, strictly
/// below ADR-0003's `16 MiB` cumulative `USM_Host` handoff limit).
inline constexpr size_t kHeteroMaxMailboxBytes = 2ULL * 1024 * 1024;

/// Maximum batch / tree verification width (`M = 1..16`) per heterogeneous MoE dispatch.
inline constexpr uint32_t kHeteroMaxTokens = 16;

/// Maximum active routed experts per token supported in mailbox descriptors (`top_k <= 16`).
inline constexpr uint32_t kHeteroMaxTopK = 16;

/// Maximum hidden dimension accommodated by built-in `USM_Host` slot staging buffers.
/// Callers with larger hidden sizes may bind external `input_act_ptr` / `cpu_out_fp16_ptr`.
inline constexpr uint32_t kHeteroMaxStagingHidden = 4096;

/// Number of pipelined ring slots inside `HeteroSyncMailbox`.
inline constexpr uint32_t kHeteroRingSlots = 4;

/// Default bounded spin-wait iterations before parking on condition variable.
inline constexpr uint32_t kHeteroDefaultSpinIters = 131072;

/// Activation element encoding passed via `input_act_ptr`.
enum class HeteroActDType : uint32_t {
  FP32 = 0,
  FP16 = 1,
};

inline void hetero_cpu_pause() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
  _mm_pause();
#elif defined(__aarch64__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  std::this_thread::yield();
#endif
}

/// Per-layer dispatch payload exchanged between GPU runner (producer) and `CpuMoeWorker`.
struct HeteroLayerRequest {
  uint32_t layer_idx = 0;
  uint32_t M = 0;
  uint32_t hidden_size = 0;
  uint32_t top_k = 0;
  HeteroActDType input_dtype = HeteroActDType::FP32;
  bool include_shared_expert = false;
  uint64_t epoch = 0;
  const void* input_act_ptr = nullptr;     ///< `[M, hidden_size]` FP32 or FP16
  uint16_t* cpu_out_fp16_ptr = nullptr;    ///< `[M, hidden_size]` IEEE FP16 CPU partial sum
  float* cpu_out_f32_ptr = nullptr;        ///< Optional `[M, hidden_size]` FP32 CPU partial sum
  uint32_t active_expert_ids[kHeteroMaxTokens * kHeteroMaxTopK] = {};
  float expert_weights[kHeteroMaxTokens * kHeteroMaxTopK] = {};
};

/// One cache-line-isolated ring slot inside `HeteroSyncMailbox`, including built-in staging.
struct alignas(kHeteroCacheLineBytes) HeteroMailboxSlot {
  alignas(kHeteroCacheLineBytes) std::atomic<uint64_t> ready_epoch{0};
  alignas(kHeteroCacheLineBytes) std::atomic<uint64_t> done_epoch{0};
  std::atomic<int32_t> status_code{static_cast<int32_t>(ErrorCode::OK)};

  alignas(kHeteroCacheLineBytes) HeteroLayerRequest request{};

  alignas(kHeteroCacheLineBytes) float staging_input_f32[kHeteroMaxTokens * kHeteroMaxStagingHidden] = {};
  alignas(kHeteroCacheLineBytes) uint16_t staging_out_fp16[kHeteroMaxTokens * kHeteroMaxStagingHidden] = {};
};

class HeteroLayerWaitGuard;

/// Model-agnostic, fixed-size (`<= 2 MiB`), cache-line-padded lock-free mailbox for per-layer
/// CPU/GPU MoE synchronization in `USM_Host` staging memory.
class alignas(kHeteroCacheLineBytes) HeteroSyncMailbox {
 public:
  HeteroSyncMailbox() noexcept = default;
  ~HeteroSyncMailbox() noexcept { request_shutdown(); }

  HeteroSyncMailbox(const HeteroSyncMailbox&) = delete;
  HeteroSyncMailbox& operator=(const HeteroSyncMailbox&) = delete;

  /// Reset all ring epochs and clear abort/shutdown flags (call only when no workers are active).
  void reset() noexcept;

  /// Acquire built-in `USM_Host` input staging pointer for `epoch` (`epoch >= 1`).
  float* slot_input_f32(uint64_t epoch) noexcept {
    return slots_[(epoch - 1ULL) % kHeteroRingSlots].staging_input_f32;
  }
  uint16_t* slot_input_fp16(uint64_t epoch) noexcept {
    return reinterpret_cast<uint16_t*>(slots_[(epoch - 1ULL) % kHeteroRingSlots].staging_input_f32);
  }
  uint16_t* slot_output_fp16(uint64_t epoch) noexcept {
    return slots_[(epoch - 1ULL) % kHeteroRingSlots].staging_out_fp16;
  }

  /// Reserve the next monotonic epoch (`1, 2, ...`).
  uint64_t allocate_epoch() noexcept {
    return next_submit_epoch_.fetch_add(1ULL, std::memory_order_relaxed);
  }

  /// Publish a layer request for `req.epoch` (if `req.epoch == 0`, assigns the next monotonic
  /// epoch and writes it back to `req.epoch`). Blocks with bounded spin-wait if the target ring
  /// slot is still occupied by an older unretired epoch (`epoch - kHeteroRingSlots`).
  Result<uint64_t> publish_layer(HeteroLayerRequest& req,
                                 uint32_t spin_iters = kHeteroDefaultSpinIters,
                                 uint32_t timeout_ms = 5000) noexcept;

  /// Wait for `epoch` to be completed by `CpuMoeWorker` (or aborted/shut down).
  Result<void> wait_layer_done(uint64_t epoch,
                               uint32_t spin_iters = kHeteroDefaultSpinIters,
                               uint32_t timeout_ms = 5000) noexcept;

  /// Consumer-side: wait until `target_epoch` is published (or abort/shutdown is requested).
  /// Returns `true` when `slots[(target_epoch - 1) % kHeteroRingSlots]` is ready to execute,
  /// or `false` if shutdown/abort terminated the wait.
  bool consumer_wait_ready(uint64_t target_epoch,
                           uint32_t spin_iters = kHeteroDefaultSpinIters) noexcept;

  /// Access slot for `epoch` (`1`-indexed).
  HeteroMailboxSlot& slot_for_epoch(uint64_t epoch) noexcept {
    return slots_[(epoch - 1ULL) % kHeteroRingSlots];
  }
  const HeteroMailboxSlot& slot_for_epoch(uint64_t epoch) const noexcept {
    return slots_[(epoch - 1ULL) % kHeteroRingSlots];
  }

  /// Consumer-side: mark `epoch` complete with `status` and wake any parked producer.
  void consumer_complete_epoch(uint64_t epoch, ErrorCode status = ErrorCode::OK) noexcept;

  /// Signal an error abort to both producer and consumer loops.
  void request_abort(ErrorCode err = ErrorCode::INTERNAL_ERROR) noexcept;

  /// Signal clean shutdown to all waiting producer/consumer threads.
  void request_shutdown() noexcept;

  bool is_shutdown_requested() const noexcept {
    return shutdown_requested_.load(std::memory_order_acquire);
  }
  bool is_aborted() const noexcept {
    return abort_requested_.load(std::memory_order_acquire);
  }
  ErrorCode abort_error() const noexcept {
    return static_cast<ErrorCode>(abort_error_code_.load(std::memory_order_acquire));
  }
  uint64_t published_epoch() const noexcept {
    return published_epoch_.load(std::memory_order_acquire);
  }
  uint64_t completed_epoch() const noexcept {
    return completed_epoch_.load(std::memory_order_acquire);
  }

 private:
  static constexpr uint64_t kStoppedClaimBit = 1ULL << 63;

  alignas(kHeteroCacheLineBytes) std::atomic<uint64_t> next_submit_epoch_{1};
  std::atomic<uint64_t> published_epoch_{0};

  alignas(kHeteroCacheLineBytes) std::atomic<uint64_t> claim_state_{0};
  std::atomic<uint64_t> completed_epoch_{0};

  alignas(kHeteroCacheLineBytes) std::atomic<bool> shutdown_requested_{false};
  std::atomic<bool> abort_requested_{false};
  std::atomic<int32_t> abort_error_code_{static_cast<int32_t>(ErrorCode::OK)};
  std::atomic<uint32_t> parked_consumers_{0};
  std::atomic<uint32_t> parked_producers_{0};

  alignas(kHeteroCacheLineBytes) std::mutex park_mu_;
  std::condition_variable consumer_cv_;
  std::condition_variable producer_cv_;

  alignas(kHeteroCacheLineBytes) HeteroMailboxSlot slots_[kHeteroRingSlots];
};

static_assert((kHeteroRingSlots & (kHeteroRingSlots - 1u)) == 0u,
              "kHeteroRingSlots must be a power of two");
static_assert(sizeof(HeteroSyncMailbox) <= kHeteroMaxMailboxBytes,
              "HeteroSyncMailbox must fit within <= 2 MiB USM_Host budget (ADR-0003)");
static_assert(alignof(HeteroSyncMailbox) == kHeteroCacheLineBytes,
              "HeteroSyncMailbox must be 64-byte cache-line aligned");

/// RAII cross-thread guard (`CODING_STANDARDS.md` §2.5) guaranteeing that an in-flight submitted
/// layer epoch is either explicitly awaited via `wait()` or safely aborted & drained on scope exit
/// (preventing use-after-free of caller staging buffers on early error return).
class HeteroLayerWaitGuard {
 public:
  HeteroLayerWaitGuard() noexcept = default;
  HeteroLayerWaitGuard(HeteroSyncMailbox* mailbox, uint64_t epoch) noexcept
      : mailbox_(mailbox), epoch_(epoch), active_(mailbox != nullptr && epoch > 0) {}

  HeteroLayerWaitGuard(const HeteroLayerWaitGuard&) = delete;
  HeteroLayerWaitGuard& operator=(const HeteroLayerWaitGuard&) = delete;

  HeteroLayerWaitGuard(HeteroLayerWaitGuard&& other) noexcept
      : mailbox_(other.mailbox_), epoch_(other.epoch_), active_(other.active_) {
    other.mailbox_ = nullptr;
    other.epoch_ = 0;
    other.active_ = false;
  }

  HeteroLayerWaitGuard& operator=(HeteroLayerWaitGuard&& other) noexcept {
    if (this != &other) {
      drain_on_abort();
      mailbox_ = other.mailbox_;
      epoch_ = other.epoch_;
      active_ = other.active_;
      other.mailbox_ = nullptr;
      other.epoch_ = 0;
      other.active_ = false;
    }
    return *this;
  }

  ~HeteroLayerWaitGuard() noexcept { drain_on_abort(); }

  Result<void> wait(uint32_t spin_iters = kHeteroDefaultSpinIters,
                    uint32_t timeout_ms = 5000) noexcept {
    if (!active_ || !mailbox_) return Result<void>::Ok();
    active_ = false;
    return mailbox_->wait_layer_done(epoch_, spin_iters, timeout_ms);
  }

  uint64_t epoch() const noexcept { return epoch_; }
  bool is_active() const noexcept { return active_; }

 private:
  void drain_on_abort() noexcept {
    if (!active_ || !mailbox_) return;
    active_ = false;
    mailbox_->request_abort(ErrorCode::INTERNAL_ERROR);
    (void)mailbox_->wait_layer_done(epoch_, kHeteroDefaultSpinIters, 2000);
  }

  HeteroSyncMailbox* mailbox_ = nullptr;
  uint64_t epoch_ = 0;
  bool active_ = false;
};

/// RAII shutdown guard ensuring `mailbox->request_shutdown()` runs on scope exit.
class HeteroMailboxShutdownGuard {
 public:
  explicit HeteroMailboxShutdownGuard(HeteroSyncMailbox* mailbox) noexcept : mailbox_(mailbox) {}
  ~HeteroMailboxShutdownGuard() noexcept {
    if (mailbox_) mailbox_->request_shutdown();
  }

  HeteroMailboxShutdownGuard(const HeteroMailboxShutdownGuard&) = delete;
  HeteroMailboxShutdownGuard& operator=(const HeteroMailboxShutdownGuard&) = delete;

  void release() noexcept { mailbox_ = nullptr; }

 private:
  HeteroSyncMailbox* mailbox_ = nullptr;
};

/// RAII owner placing `HeteroSyncMailbox` either inside `ZeArenaAllocator::alloc_host_handoff`
/// (`USM_Host`, `<= 2 MiB`) or 64-byte aligned host memory for standalone CPU tests.
class HeteroMailboxOwner {
 public:
  HeteroMailboxOwner() noexcept = default;
  ~HeteroMailboxOwner() noexcept { reset(); }

  HeteroMailboxOwner(const HeteroMailboxOwner&) = delete;
  HeteroMailboxOwner& operator=(const HeteroMailboxOwner&) = delete;

  HeteroMailboxOwner(HeteroMailboxOwner&& other) noexcept;
  HeteroMailboxOwner& operator=(HeteroMailboxOwner&& other) noexcept;

  /// Allocate in `USM_Host` when `arena != nullptr`, or 64-byte aligned host memory when `nullptr`.
  Result<void> init(ZeArenaAllocator* arena = nullptr);
  void reset() noexcept;

  HeteroSyncMailbox* get() noexcept { return mailbox_; }
  const HeteroSyncMailbox* get() const noexcept { return mailbox_; }
  HeteroSyncMailbox& operator*() noexcept { return *mailbox_; }
  HeteroSyncMailbox* operator->() noexcept { return mailbox_; }
  size_t allocated_bytes() const noexcept { return mailbox_ ? sizeof(HeteroSyncMailbox) : 0; }

 private:
  ZeArenaAllocator* arena_ = nullptr;
  void* raw_mem_ = nullptr;
  HeteroSyncMailbox* mailbox_ = nullptr;
};

}  // namespace arcjet::runtime
