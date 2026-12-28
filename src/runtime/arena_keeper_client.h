#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include "arcjet/types.h"

namespace arcjet::runtime {

/// Wire protocol constants for `arcjet-arena-keeper` (`AF_UNIX` `SOCK_STREAM` + `SCM_RIGHTS`).
inline constexpr uint32_t kArenaKeeperMagic = 0x414A4B50u;  // "AJKP"
inline constexpr uint32_t kArenaKeeperVersion = 1u;
inline constexpr size_t kArenaKeeperMaxNameLen = 64u;
inline constexpr size_t kArenaKeeperMaxMsgLen = 128u;

enum class ArenaKeeperOp : uint32_t {
  Lease = 1u,
  Status = 2u,
  Release = 3u,
};

enum class ArenaKeeperStatus : uint32_t {
  Ok = 0u,
  BadRequest = 1u,
  SizeMismatch = 2u,
  OutOfMemory = 3u,
  HeadroomGuard = 4u,
  GpuUnsupported = 5u,
  InternalError = 6u,
};

/// Fixed-size client->daemon RPC packet (`88` bytes).
struct ArenaKeeperRequest {
  uint32_t magic = kArenaKeeperMagic;
  uint32_t version = kArenaKeeperVersion;
  uint32_t op = 0u;          // ArenaKeeperOp
  uint32_t reserved = 0u;
  uint64_t size_bytes = 0u;  // 2 MiB-aligned, <= 2 GiB (for Lease)
  char name[kArenaKeeperMaxNameLen] = {};
};
static_assert(sizeof(ArenaKeeperRequest) == 88u, "ArenaKeeperRequest wire size must be 88 bytes");

/// Fixed-size daemon->client RPC packet (`184` bytes), accompanied by 1 `SCM_RIGHTS` FD on `Lease`
/// success.
struct ArenaKeeperResponse {
  uint32_t magic = kArenaKeeperMagic;
  uint32_t version = kArenaKeeperVersion;
  uint32_t status = 0u;       // ArenaKeeperStatus
  uint32_t keeper_hit = 0u;   // 1 when pre-existing slab reused without reallocation
  uint64_t size_bytes = 0u;   // leased slab bytes (or total_pinned_bytes for Status / freed for Release)
  uint64_t page_size_bytes = 0u;   // GPU page size in bytes (or slab_count for Status)
  uint64_t shmem_huge_bytes = 0u;  // 2 MiB ShmemHugePages delta captured at fault time
  uint64_t lease_hits = 0u;        // cumulative daemon lease hits (Status)
  uint64_t lease_misses = 0u;      // cumulative daemon new slab allocations (Status)
  char message[kArenaKeeperMaxMsgLen] = {};
};
static_assert(sizeof(ArenaKeeperResponse) == 184u,
              "ArenaKeeperResponse wire size must be 184 bytes");

/// Result of a `LEASE(name, size_bytes)` call.
/// Ownership: `dmabuf_fd` is a fresh OS file descriptor received via `SCM_RIGHTS`; the caller MUST
/// `::close(dmabuf_fd)` once imported via `ze_external_memory_import_fd_t` (or when discarded).
struct ArenaKeeperLease {
  int dmabuf_fd = -1;
  uint64_t size_bytes = 0u;
  uint64_t page_size_bytes = 0u;
  uint64_t shmem_huge_bytes = 0u;
  bool keeper_hit = false;
};

/// Result of a `STATUS` query against a running `arcjet-arena-keeper` daemon.
struct ArenaKeeperDaemonStatus {
  uint64_t total_pinned_bytes = 0u;
  uint64_t slab_count = 0u;
  uint64_t total_shmem_huge_bytes = 0u;
  uint64_t lease_hits = 0u;
  uint64_t lease_misses = 0u;
  std::string summary;
};

/// Low-level framing helpers shared by `ArenaKeeperClient`, `arcjet-arena-keeper`, and unit tests.
bool send_keeper_request_packet(int conn_fd,
                                const ArenaKeeperRequest& req,
                                uint32_t timeout_ms = 5000u) noexcept;

bool recv_keeper_request_packet(int conn_fd,
                                ArenaKeeperRequest* out_req,
                                uint32_t timeout_ms = 5000u) noexcept;

bool send_keeper_response_packet(int conn_fd,
                                 const ArenaKeeperResponse& resp,
                                 int attach_fd = -1,
                                 uint32_t timeout_ms = 5000u) noexcept;

bool recv_keeper_response_packet(int conn_fd,
                                 ArenaKeeperResponse* out_resp,
                                 int* out_fd,
                                 uint32_t timeout_ms = 5000u) noexcept;

/// Client for communicating with `arcjet-arena-keeper` over an `AF_UNIX` socket.
class ArenaKeeperClient {
 public:
  /// Read trimmed `ARCJET_ARENA_KEEPER_SOCK` environment variable (empty when unset).
  static std::string configured_socket_path();

  /// Lease (or reuse) a persistent `2 MiB`-aligned `DMA_BUF` slab `name` of `size_bytes`.
  static Result<ArenaKeeperLease> lease_slab(const std::string& sock_path,
                                             std::string_view name,
                                             uint64_t size_bytes,
                                             uint32_t timeout_ms = 5000u);

  /// Query live slab and hit/miss counters from `arcjet-arena-keeper`.
  static Result<ArenaKeeperDaemonStatus> query_status(const std::string& sock_path,
                                                      uint32_t timeout_ms = 5000u);

  /// Instruct `arcjet-arena-keeper` to evict and `zeMemFree` all pinned slabs, returning total
  /// bytes released.
  static Result<uint64_t> release_all(const std::string& sock_path,
                                      uint32_t timeout_ms = 10000u);
};

}  // namespace arcjet::runtime
