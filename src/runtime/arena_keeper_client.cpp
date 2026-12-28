#include "arena_keeper_client.h"

#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <sstream>

#include "arcjet/format.h"
#include "ze_arena.h"

namespace arcjet::runtime {

namespace {

int send_no_sigpipe_flags() noexcept {
#ifdef MSG_NOSIGNAL
  return MSG_NOSIGNAL;
#else
  return 0;
#endif
}

void apply_socket_nosigpipe(int fd) noexcept {
#ifdef SO_NOSIGPIPE
  int one = 1;
  (void)::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#else
  (void)fd;
#endif
}

void set_fd_cloexec(int fd) noexcept {
  if (fd < 0) return;
  const int flags = ::fcntl(fd, F_GETFD, 0);
  if (flags >= 0 && (flags & FD_CLOEXEC) == 0) {
    (void)::fcntl(fd, F_SETFD, flags | FD_CLOEXEC);
  }
}

bool wait_fd_ready(int fd, short events, int remaining_ms) noexcept {
  if (fd < 0) return false;
  while (true) {
    pollfd pfd{};
    pfd.fd = fd;
    pfd.events = events;
    const auto t0 = std::chrono::steady_clock::now();
    const int rc = ::poll(&pfd, 1u, remaining_ms);
    if (rc > 0) {
      if ((pfd.revents & events) != 0) return true;
      if ((pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) return true;
      return false;
    }
    if (rc == 0) return false;
    if (errno != EINTR) return false;
    if (remaining_ms > 0) {
      const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::steady_clock::now() - t0)
                               .count();
      remaining_ms = std::max<int>(1, remaining_ms - static_cast<int>(elapsed));
    }
  }
}

bool write_all_with_timeout(int fd, const uint8_t* buf, size_t len, uint32_t timeout_ms) noexcept {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  size_t off = 0u;
  while (off < len) {
    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) return false;
    const int rem = static_cast<int>(
        std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
    if (!wait_fd_ready(fd, POLLOUT, std::max(1, rem))) return false;
    const ssize_t n = ::send(fd, buf + off, len - off, send_no_sigpipe_flags());
    if (n > 0) {
      off += static_cast<size_t>(n);
    } else if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) {
      continue;
    } else {
      return false;
    }
  }
  return true;
}

bool read_all_with_timeout(int fd, uint8_t* buf, size_t len, uint32_t timeout_ms) noexcept {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  size_t off = 0u;
  while (off < len) {
    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) return false;
    const int rem = static_cast<int>(
        std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
    if (!wait_fd_ready(fd, POLLIN, std::max(1, rem))) return false;
    const ssize_t n = ::recv(fd, buf + off, len - off, 0);
    if (n > 0) {
      off += static_cast<size_t>(n);
    } else if (n == 0) {
      return false;
    } else if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) {
      continue;
    } else {
      return false;
    }
  }
  return true;
}

class ScopedFd {
 public:
  explicit ScopedFd(int fd = -1) noexcept : fd_(fd) {}
  ~ScopedFd() { reset(); }
  ScopedFd(const ScopedFd&) = delete;
  ScopedFd& operator=(const ScopedFd&) = delete;

  int get() const noexcept { return fd_; }
  void reset(int new_fd = -1) noexcept {
    if (fd_ >= 0) ::close(fd_);
    fd_ = new_fd;
  }

 private:
  int fd_ = -1;
};

Result<int> connect_unix_socket(const std::string& sock_path, uint32_t timeout_ms) {
  if (sock_path.empty()) {
    return Result<int>::Err(ErrorCode::INVALID_ARGUMENT, "Empty arena-keeper socket path");
  }
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  if (sock_path.size() >= sizeof(addr.sun_path)) {
    return Result<int>::Err(ErrorCode::INVALID_ARGUMENT,
                            "arena-keeper socket path exceeds sockaddr_un::sun_path limit");
  }
  std::memcpy(addr.sun_path, sock_path.data(), sock_path.size());
  addr.sun_path[sock_path.size()] = '\0';

  int type = SOCK_STREAM;
#ifdef SOCK_CLOEXEC
  type |= SOCK_CLOEXEC;
#endif
  const int fd = ::socket(AF_UNIX, type, 0);
  if (fd < 0) {
    return Result<int>::Err(ErrorCode::IO_ERROR,
                            std::string("socket(AF_UNIX) failed: ") + std::strerror(errno));
  }
  set_fd_cloexec(fd);
  apply_socket_nosigpipe(fd);

  const int old_fl = ::fcntl(fd, F_GETFL, 0);
  if (old_fl >= 0) {
    (void)::fcntl(fd, F_SETFL, old_fl | O_NONBLOCK);
  }

  int rc = ::connect(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr));
  if (rc < 0) {
    if (errno == EINPROGRESS || errno == EAGAIN) {
      if (!wait_fd_ready(fd, POLLOUT, static_cast<int>(timeout_ms))) {
        ::close(fd);
        return Result<int>::Err(ErrorCode::UNAVAILABLE, "Timed out connecting to arena-keeper");
      }
      int so_err = 0;
      socklen_t slen = sizeof(so_err);
      if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &slen) < 0 || so_err != 0) {
        ::close(fd);
        return Result<int>::Err(
            ErrorCode::UNAVAILABLE,
            std::string("connect(arena-keeper) failed: ") + std::strerror(so_err ? so_err : errno));
      }
    } else {
      const int saved = errno;
      ::close(fd);
      return Result<int>::Err(ErrorCode::UNAVAILABLE,
                              std::string("connect(arena-keeper) failed: ") + std::strerror(saved));
    }
  }

  if (old_fl >= 0) {
    (void)::fcntl(fd, F_SETFL, old_fl);
  }
  return Result<int>::Ok(fd);
}

ErrorCode map_keeper_status(uint32_t st) noexcept {
  switch (static_cast<ArenaKeeperStatus>(st)) {
    case ArenaKeeperStatus::Ok:
      return ErrorCode::OK;
    case ArenaKeeperStatus::BadRequest:
    case ArenaKeeperStatus::SizeMismatch:
      return ErrorCode::INVALID_ARGUMENT;
    case ArenaKeeperStatus::OutOfMemory:
    case ArenaKeeperStatus::HeadroomGuard:
      return ErrorCode::OUT_OF_MEMORY;
    case ArenaKeeperStatus::GpuUnsupported:
      return ErrorCode::UNSUPPORTED;
    case ArenaKeeperStatus::InternalError:
    default:
      return ErrorCode::GPU_ERROR;
  }
}

void copy_cstr_bounded(char* dst, size_t dst_cap, std::string_view src) noexcept {
  if (!dst || dst_cap == 0u) return;
  const size_t n = std::min(src.size(), dst_cap - 1u);
  if (n > 0u) std::memcpy(dst, src.data(), n);
  dst[n] = '\0';
}

std::string safe_cstr_view(const char* buf, size_t cap) {
  size_t len = 0u;
  while (len < cap && buf[len] != '\0') ++len;
  return std::string(buf, len);
}

}  // namespace

bool send_keeper_request_packet(int conn_fd,
                                const ArenaKeeperRequest& req,
                                uint32_t timeout_ms) noexcept {
  if (conn_fd < 0) return false;
  apply_socket_nosigpipe(conn_fd);
  return write_all_with_timeout(conn_fd, reinterpret_cast<const uint8_t*>(&req), sizeof(req),
                                timeout_ms);
}

bool recv_keeper_request_packet(int conn_fd,
                                ArenaKeeperRequest* out_req,
                                uint32_t timeout_ms) noexcept {
  if (conn_fd < 0 || out_req == nullptr) return false;
  ArenaKeeperRequest tmp{};
  if (!read_all_with_timeout(conn_fd, reinterpret_cast<uint8_t*>(&tmp), sizeof(tmp), timeout_ms)) {
    return false;
  }
  tmp.name[kArenaKeeperMaxNameLen - 1u] = '\0';
  if (tmp.magic != kArenaKeeperMagic || tmp.version != kArenaKeeperVersion) {
    return false;
  }
  *out_req = tmp;
  return true;
}

bool send_keeper_response_packet(int conn_fd,
                                 const ArenaKeeperResponse& resp,
                                 int attach_fd,
                                 uint32_t timeout_ms) noexcept {
  if (conn_fd < 0) return false;
  apply_socket_nosigpipe(conn_fd);

  if (attach_fd < 0) {
    return write_all_with_timeout(conn_fd, reinterpret_cast<const uint8_t*>(&resp), sizeof(resp),
                                  timeout_ms);
  }

  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  alignas(struct cmsghdr) char cmsg_buf[CMSG_SPACE(sizeof(int))] = {};
  iovec iov{};
  iov.iov_base = const_cast<ArenaKeeperResponse*>(&resp);
  iov.iov_len = sizeof(resp);

  msghdr msg{};
  msg.msg_iov = &iov;
  msg.msg_iovlen = 1;
  msg.msg_control = cmsg_buf;
  msg.msg_controllen = static_cast<decltype(msg.msg_controllen)>(sizeof(cmsg_buf));

  cmsghdr* cmsg = CMSG_FIRSTHDR(&msg);
  if (!cmsg) return false;
  cmsg->cmsg_level = SOL_SOCKET;
  cmsg->cmsg_type = SCM_RIGHTS;
  cmsg->cmsg_len = CMSG_LEN(sizeof(int));
  std::memcpy(CMSG_DATA(cmsg), &attach_fd, sizeof(int));

  ssize_t sent = -1;
  while (true) {
    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) return false;
    const int rem = static_cast<int>(
        std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
    if (!wait_fd_ready(conn_fd, POLLOUT, std::max(1, rem))) return false;
    sent = ::sendmsg(conn_fd, &msg, send_no_sigpipe_flags());
    if (sent > 0) break;
    if (sent < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
    return false;
  }

  const size_t done = static_cast<size_t>(sent);
  if (done >= sizeof(resp)) return true;

  const auto now = std::chrono::steady_clock::now();
  if (now >= deadline) return false;
  const uint32_t rem_ms = static_cast<uint32_t>(
      std::max<int64_t>(1, std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count()));
  return write_all_with_timeout(conn_fd, reinterpret_cast<const uint8_t*>(&resp) + done,
                                sizeof(resp) - done, rem_ms);
}

bool recv_keeper_response_packet(int conn_fd,
                                 ArenaKeeperResponse* out_resp,
                                 int* out_fd,
                                 uint32_t timeout_ms) noexcept {
  if (out_fd) *out_fd = -1;
  if (conn_fd < 0 || out_resp == nullptr) return false;

  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  ArenaKeeperResponse tmp{};
  alignas(struct cmsghdr) char cmsg_buf[CMSG_SPACE(sizeof(int) * 4u)] = {};

  iovec iov{};
  iov.iov_base = &tmp;
  iov.iov_len = sizeof(tmp);

  msghdr msg{};
  msg.msg_iov = &iov;
  msg.msg_iovlen = 1;
  msg.msg_control = cmsg_buf;
  msg.msg_controllen = static_cast<decltype(msg.msg_controllen)>(sizeof(cmsg_buf));

  int recv_flags = 0;
#ifdef MSG_CMSG_CLOEXEC
  recv_flags |= MSG_CMSG_CLOEXEC;
#endif

  ssize_t got = -1;
  while (true) {
    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) return false;
    const int rem = static_cast<int>(
        std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
    if (!wait_fd_ready(conn_fd, POLLIN, std::max(1, rem))) return false;
    msg.msg_controllen = static_cast<decltype(msg.msg_controllen)>(sizeof(cmsg_buf));
    got = ::recvmsg(conn_fd, &msg, recv_flags);
    if (got > 0) break;
    if (got == 0) return false;
    if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
    return false;
  }

  int received_fd = -1;
  const auto* ctrl_begin = reinterpret_cast<const unsigned char*>(cmsg_buf);
  const auto* ctrl_end = ctrl_begin + sizeof(cmsg_buf);
  for (cmsghdr* cmsg = CMSG_FIRSTHDR(&msg); cmsg != nullptr; cmsg = CMSG_NXTHDR(&msg, cmsg)) {
    if (cmsg->cmsg_level == SOL_SOCKET && cmsg->cmsg_type == SCM_RIGHTS &&
        cmsg->cmsg_len >= CMSG_LEN(sizeof(int))) {
      const auto* fds_raw = reinterpret_cast<const unsigned char*>(CMSG_DATA(cmsg));
      if (fds_raw < ctrl_begin || fds_raw >= ctrl_end) break;
      const size_t max_buf_bytes = static_cast<size_t>(ctrl_end - fds_raw);
      const size_t cmsg_payload =
          static_cast<size_t>(cmsg->cmsg_len) - static_cast<size_t>(CMSG_LEN(0));
      const size_t payload_bytes = std::min(cmsg_payload, max_buf_bytes);
      const size_t num_fds = payload_bytes / sizeof(int);
      for (size_t i = 0u; i < num_fds; ++i) {
        int fd_val = -1;
        std::memcpy(&fd_val, fds_raw + i * sizeof(int), sizeof(int));
        if (fd_val >= 0) {
          set_fd_cloexec(fd_val);
          if (received_fd < 0 && out_fd != nullptr) {
            received_fd = fd_val;
          } else {
            ::close(fd_val);
          }
        }
      }
    }
  }
  if ((msg.msg_flags & MSG_CTRUNC) != 0) {
    if (received_fd >= 0) ::close(received_fd);
    return false;
  }

  const size_t first_bytes = static_cast<size_t>(got);
  if (first_bytes < sizeof(tmp)) {
    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) {
      if (received_fd >= 0) ::close(received_fd);
      return false;
    }
    const uint32_t rem_ms = static_cast<uint32_t>(
        std::max<int64_t>(1, std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count()));
    if (!read_all_with_timeout(conn_fd, reinterpret_cast<uint8_t*>(&tmp) + first_bytes,
                               sizeof(tmp) - first_bytes, rem_ms)) {
      if (received_fd >= 0) ::close(received_fd);
      return false;
    }
  }

  tmp.message[kArenaKeeperMaxMsgLen - 1u] = '\0';
  if (tmp.magic != kArenaKeeperMagic || tmp.version != kArenaKeeperVersion) {
    if (received_fd >= 0) ::close(received_fd);
    return false;
  }

  *out_resp = tmp;
  if (out_fd) {
    *out_fd = received_fd;
  } else if (received_fd >= 0) {
    ::close(received_fd);
  }
  return true;
}

std::string ArenaKeeperClient::configured_socket_path() {
  const char* raw = std::getenv("ARCJET_ARENA_KEEPER_SOCK");
  if (!raw || raw[0] == '\0') return {};
  std::string_view sv(raw);
  while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' ||
                         sv.front() == '\n')) {
    sv.remove_prefix(1u);
  }
  while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' ||
                         sv.back() == '\n')) {
    sv.remove_suffix(1u);
  }
  return std::string(sv);
}

Result<ArenaKeeperLease> ArenaKeeperClient::lease_slab(const std::string& sock_path,
                                                       std::string_view name,
                                                       uint64_t size_bytes,
                                                       uint32_t timeout_ms) {
  if (name.empty() || name.size() >= kArenaKeeperMaxNameLen) {
    return Result<ArenaKeeperLease>::Err(ErrorCode::INVALID_ARGUMENT,
                                         "Invalid arena-keeper slab name length");
  }
  if (size_bytes == 0u || size_bytes > kArcjetMaxArenaBytes ||
      (size_bytes % kGpuPageSize2M) != 0u) {
    return Result<ArenaKeeperLease>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "arena-keeper LEASE requires 2 MiB-aligned size in (0, 2 GiB]");
  }

  auto conn_res = connect_unix_socket(sock_path, timeout_ms);
  if (!conn_res.ok()) {
    return Result<ArenaKeeperLease>::Err(conn_res.error(), conn_res.message());
  }
  ScopedFd sock(conn_res.value());

  ArenaKeeperRequest req{};
  req.op = static_cast<uint32_t>(ArenaKeeperOp::Lease);
  req.size_bytes = size_bytes;
  copy_cstr_bounded(req.name, sizeof(req.name), name);

  if (!send_keeper_request_packet(sock.get(), req, timeout_ms)) {
    return Result<ArenaKeeperLease>::Err(ErrorCode::IO_ERROR,
                                         "Failed sending LEASE request to arena-keeper");
  }

  ArenaKeeperResponse resp{};
  int recv_fd = -1;
  if (!recv_keeper_response_packet(sock.get(), &resp, &recv_fd, timeout_ms)) {
    if (recv_fd >= 0) ::close(recv_fd);
    return Result<ArenaKeeperLease>::Err(ErrorCode::IO_ERROR,
                                         "Failed receiving LEASE response from arena-keeper");
  }

  if (resp.status != static_cast<uint32_t>(ArenaKeeperStatus::Ok)) {
    if (recv_fd >= 0) ::close(recv_fd);
    std::string msg = safe_cstr_view(resp.message, sizeof(resp.message));
    if (msg.empty()) msg = "arena-keeper LEASE rejected";
    return Result<ArenaKeeperLease>::Err(map_keeper_status(resp.status), std::move(msg));
  }

  if (recv_fd < 0) {
    return Result<ArenaKeeperLease>::Err(ErrorCode::IO_ERROR,
                                         "arena-keeper returned OK without SCM_RIGHTS DMA_BUF FD");
  }
  if (resp.size_bytes != size_bytes) {
    ::close(recv_fd);
    return Result<ArenaKeeperLease>::Err(ErrorCode::INVALID_ARGUMENT,
                                         "arena-keeper LEASE returned mismatched slab size");
  }

  ArenaKeeperLease lease{};
  lease.dmabuf_fd = recv_fd;
  lease.size_bytes = resp.size_bytes;
  lease.page_size_bytes = resp.page_size_bytes;
  lease.shmem_huge_bytes = resp.shmem_huge_bytes;
  lease.keeper_hit = (resp.keeper_hit != 0u);
  return Result<ArenaKeeperLease>::Ok(lease);
}

Result<ArenaKeeperDaemonStatus> ArenaKeeperClient::query_status(const std::string& sock_path,
                                                                uint32_t timeout_ms) {
  auto conn_res = connect_unix_socket(sock_path, timeout_ms);
  if (!conn_res.ok()) {
    return Result<ArenaKeeperDaemonStatus>::Err(conn_res.error(), conn_res.message());
  }
  ScopedFd sock(conn_res.value());

  ArenaKeeperRequest req{};
  req.op = static_cast<uint32_t>(ArenaKeeperOp::Status);
  if (!send_keeper_request_packet(sock.get(), req, timeout_ms)) {
    return Result<ArenaKeeperDaemonStatus>::Err(ErrorCode::IO_ERROR,
                                                "Failed sending STATUS request to arena-keeper");
  }

  ArenaKeeperResponse resp{};
  if (!recv_keeper_response_packet(sock.get(), &resp, nullptr, timeout_ms)) {
    return Result<ArenaKeeperDaemonStatus>::Err(ErrorCode::IO_ERROR,
                                                "Failed receiving STATUS response from arena-keeper");
  }
  if (resp.status != static_cast<uint32_t>(ArenaKeeperStatus::Ok)) {
    return Result<ArenaKeeperDaemonStatus>::Err(
        map_keeper_status(resp.status), safe_cstr_view(resp.message, sizeof(resp.message)));
  }

  ArenaKeeperDaemonStatus st{};
  st.total_pinned_bytes = resp.size_bytes;
  st.slab_count = resp.page_size_bytes;
  st.total_shmem_huge_bytes = resp.shmem_huge_bytes;
  st.lease_hits = resp.lease_hits;
  st.lease_misses = resp.lease_misses;
  st.summary = safe_cstr_view(resp.message, sizeof(resp.message));
  return Result<ArenaKeeperDaemonStatus>::Ok(std::move(st));
}

Result<uint64_t> ArenaKeeperClient::release_all(const std::string& sock_path,
                                                uint32_t timeout_ms) {
  auto conn_res = connect_unix_socket(sock_path, timeout_ms);
  if (!conn_res.ok()) {
    return Result<uint64_t>::Err(conn_res.error(), conn_res.message());
  }
  ScopedFd sock(conn_res.value());

  ArenaKeeperRequest req{};
  req.op = static_cast<uint32_t>(ArenaKeeperOp::Release);
  if (!send_keeper_request_packet(sock.get(), req, timeout_ms)) {
    return Result<uint64_t>::Err(ErrorCode::IO_ERROR,
                                 "Failed sending RELEASE request to arena-keeper");
  }

  ArenaKeeperResponse resp{};
  if (!recv_keeper_response_packet(sock.get(), &resp, nullptr, timeout_ms)) {
    return Result<uint64_t>::Err(ErrorCode::IO_ERROR,
                                 "Failed receiving RELEASE response from arena-keeper");
  }
  if (resp.status != static_cast<uint32_t>(ArenaKeeperStatus::Ok)) {
    return Result<uint64_t>::Err(map_keeper_status(resp.status),
                                 safe_cstr_view(resp.message, sizeof(resp.message)));
  }
  return Result<uint64_t>::Ok(resp.size_bytes);
}

}  // namespace arcjet::runtime
