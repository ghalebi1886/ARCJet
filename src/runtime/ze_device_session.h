#pragma once

#include <cstdint>
#include <string>

#include "arcjet/types.h"
#include "ze_arena.h"
#include "ze_context.h"
#include "ze_module.h"

namespace arcjet::runtime {

/// Ticket 31: the part of the GPU setup that lives as long as the process and is shared by every
/// model loaded into it one after another: the Level Zero context/queues, the loaded kernel
/// modules, and the device memory allocator.
///
/// Why it is separate from the model: several kernel dispatch layers keep device scratch buffers in
/// process-wide caches keyed by the `ze_context_handle_t` (`xe::seq`, `xe::gemv`, `xe::gemm`,
/// `xe::mtp`) and cache kernel handles that belong to `modules`. They never free those buffers
/// (they are small and reused). Destroying and re-creating the context for a model switch would
/// either leak those buffers on every switch or leave a re-created context whose handle may equal
/// the old one pointing at freed memory. Keeping one session for the whole process and swapping only
/// the per-model objects (weights, KV/state, graphs, Engram) avoids both.
///
/// Destruction order: `shutdown()` drains GPU queues FIRST so all in-flight command lists finish
/// before `allocator` unmaps/frees arenas, `modules` destroys kernels/modules, and `ctx` destroys
/// queues and context.
struct ZeDeviceSession {
  ZeContext ctx;
  ZeModuleCache modules;
  ZeArenaAllocator allocator;

  ZeDeviceSession() = default;
  ~ZeDeviceSession() { shutdown(); }

  ZeDeviceSession(const ZeDeviceSession&) = delete;
  ZeDeviceSession& operator=(const ZeDeviceSession&) = delete;

  /// Idempotent. First call brings up the context and module cache; every call (re)applies the host
  /// headroom guard to the allocator.
  Result<void> init(uint64_t min_host_headroom_bytes,
                    const std::string& device_suffix = ARCJET_OCLOC_DEVICE_STR) {
    auto r = ctx.init();
    if (!r.ok()) return r;
    if (!modules_ready_) {
      r = modules.init(&ctx, device_suffix);
      if (!r.ok()) return r;
      modules_ready_ = true;
    }
    return allocator.init(&ctx, min_host_headroom_bytes);
  }

  /// Explicit ordered teardown: drain queues -> free arenas -> destroy modules -> destroy context.
  /// Safe to call multiple times (idempotent).
  void shutdown() noexcept {
    ctx.drain_queues();
    allocator.shutdown();
    modules.shutdown();
    modules_ready_ = false;
    ctx.shutdown();
  }

 private:
  bool modules_ready_ = false;
};

}  // namespace arcjet::runtime
